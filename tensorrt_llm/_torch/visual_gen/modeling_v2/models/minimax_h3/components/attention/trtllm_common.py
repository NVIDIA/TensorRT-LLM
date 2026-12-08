# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared TRTLLM attention base class and forward helpers for MiniMax-H3."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.nn import functional as F

from .fmha_registry import H3FmhaRegistry


@torch.compile
def pack_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Pack separate ``[B, S, H, D]`` Q/K/V tensors into flattened ``[B * S, (H_q + 2 H_kv) * D]``."""
    return torch.cat((q.flatten(2), k.flatten(2), v.flatten(2)), dim=-1).flatten(0, 1)


@torch.compile
def compact_qkv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return contiguous views of separate Q, K and V tensors."""
    return q.contiguous(), k.contiguous(), v.contiguous()


def validate_trtllm_self_attention(
    *,
    seq_len: int,
    seq_len_kv: int | None,
    attention_mask: str,
    discard_padded_queries: bool = False,
    valid_seq_len: int | None = None,
    key_padding_mask: torch.Tensor | None = None,
    allow_padding: bool = False,
    routes: object = None,
    allow_routes: bool = False,
) -> None:
    """Validate common TRTLLM self-attention call preconditions.

    Args:
        seq_len: Query sequence length.
        seq_len_kv: Key/value sequence length, or None when equal to ``seq_len``.
        attention_mask: Attention mask mode; only ``"full"`` is accepted.
        discard_padded_queries: Whether the caller discards padded trailing query rows.
        valid_seq_len: Optional host count of leading valid tokens.
        key_padding_mask: Optional device padding mask tensor.
        allow_padding: Whether this adapter accepts host-prefix padded inputs.
        routes: Optional block-sparse routes passed by the caller.
        allow_routes: Whether this adapter consumes block-sparse routes.
    """
    if seq_len_kv not in (None, seq_len) or attention_mask != "full":
        raise ValueError("H3 TRTLLM attention requires full self-attention.")
    if not allow_routes and routes is not None:
        raise ValueError("This H3 TRTLLM attention adapter does not support block-sparse routes.")
    if (
        not allow_padding
        and discard_padded_queries
        and (valid_seq_len is not None or key_padding_mask is not None)
    ):
        raise ValueError(
            "TRTLLM padding requires dense self-attention with discarded padded queries."
        )


def require_separate_qkv(
    q: torch.Tensor, k: torch.Tensor | None, v: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Require separate Q, K and V tensors and return contiguous copies."""
    if k is None or v is None:
        raise ValueError("Quantized and sparse H3 attention require separate Q, K and V.")
    return compact_qkv(q, k, v)


def trim_host_prefix(
    q: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    *,
    batch_size: int,
    seq_len: int,
    valid_seq_len: int | None,
    out_dim: int,
    run_trimmed: Callable[
        [torch.Tensor, torch.Tensor | None, torch.Tensor | None, int], torch.Tensor
    ],
) -> torch.Tensor | None:
    """Trim trailing padding using a host ``valid_seq_len`` and pad output back to ``seq_len``.

    Args:
        q: Query tensor of shape ``[B, S, ...]``.
        k: Optional key tensor of shape ``[B, S, ...]``.
        v: Optional value tensor of shape ``[B, S, ...]``.
        batch_size: Batch size ``B``.
        seq_len: Full padded sequence length ``S``.
        valid_seq_len: Host integer prefix length in ``[0, seq_len]``.
        out_dim: Flattened per-token output width ``num_heads * head_dim``.
        run_trimmed: Callback ``(q_trim, k_trim, v_trim, valid_seq_len) -> [B, valid_seq_len, out_dim]``
            invoked on contiguous prefix slices when ``0 < valid_seq_len < seq_len``.

    Returns:
        Zero-padded output ``[B, seq_len, out_dim]`` when trimming occurred, or ``None`` when
        ``valid_seq_len == seq_len`` and the caller should proceed untrimmed.
    """
    if type(valid_seq_len) is not int or not 0 <= valid_seq_len <= seq_len:
        raise ValueError("valid_seq_len must be a host integer in [0, sequence length].")
    if valid_seq_len == seq_len:
        return None
    if valid_seq_len == 0:
        return q.new_zeros((batch_size, seq_len, out_dim))
    out = run_trimmed(
        q[:, :valid_seq_len].contiguous(),
        k[:, :valid_seq_len].contiguous() if k is not None else None,
        v[:, :valid_seq_len].contiguous() if v is not None else None,
        valid_seq_len,
    )
    return F.pad(out, (0, 0, 0, seq_len - valid_seq_len))


class H3TrtllmAttentionBase:
    """Shared head geometry, metadata state and FMHA registry state for TRTLLM adapters."""

    heads_first = False
    takes_token_tags = False

    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        attention_metadata_state: dict,
        layer_idx: int = 0,
        num_kv_heads: int | None = None,
    ) -> None:
        """Initialize shared TRTLLM attention geometry and provider state.

        Args:
            num_heads: Local query head count.
            head_dim: Per-head channel width.
            attention_metadata_state: Model-scoped mutable cache dictionary.
            layer_idx: Transformer block index.
            num_kv_heads: Local KV head count, defaulting to ``num_heads``.
        """
        if attention_metadata_state is None:
            raise ValueError("TRTLLM attention requires model-scoped attention metadata state.")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = head_dim
        self.layer_idx = layer_idx
        self.metadata_state = attention_metadata_state
        self.fmha = H3FmhaRegistry()

    def support_fused_qkv(self) -> bool:
        return False
