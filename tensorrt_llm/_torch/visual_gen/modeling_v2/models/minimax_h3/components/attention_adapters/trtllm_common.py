# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared TRTLLM attention base class and forward helpers for MiniMax-H3."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.nn import functional as F

from tensorrt_llm.visual_gen.args import AttentionConfig

from .....catalog.attention import KeyPadding
from .base import H3AdapterBase, H3PaddingDelivery
from .runtime import H3AttentionRuntime


@torch.compile
def pack_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Pack separate ``[B, S, H, D]`` Q/K/V tensors into flattened ``[B * S, (H_q + 2 H_kv) * D]``."""
    return torch.cat((q.flatten(2), k.flatten(2), v.flatten(2)), dim=-1).flatten(0, 1)


def _compact_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim >= 2 and tensor.shape[0] == 1 and tensor.stride(0) != tensor.numel():
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor.contiguous()


@torch.compile
def compact_qkv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return contiguous views with compact outer strides for separate Q, K and V tensors."""
    return _compact_tensor(q), _compact_tensor(k), _compact_tensor(v)


def validate_trtllm_self_attention(
    *,
    seq_len: int,
    seq_len_kv: int | None,
    attention_mask: str,
    discard_padded_queries: bool = False,
    valid_seq_len: int | None = None,
    allow_padding: bool = False,
) -> None:
    """Validate common TRTLLM self-attention call preconditions.

    Args:
        seq_len: Query sequence length.
        seq_len_kv: Key/value sequence length, or None when equal to ``seq_len``.
        attention_mask: Attention mask mode; only ``"full"`` is accepted.
        discard_padded_queries: Whether the caller discards padded trailing query rows.
        valid_seq_len: Optional host count of leading valid tokens.
        allow_padding: Whether this adapter accepts host-prefix padded inputs.
    """
    if seq_len_kv not in (None, seq_len) or attention_mask != "full":
        raise ValueError("H3 TRTLLM attention requires full self-attention.")
    if not allow_padding and discard_padded_queries and valid_seq_len is not None:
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
        _compact_tensor(q[:, :valid_seq_len]),
        _compact_tensor(k[:, :valid_seq_len]) if k is not None else None,
        _compact_tensor(v[:, :valid_seq_len]) if v is not None else None,
        valid_seq_len,
    )
    return F.pad(out, (0, 0, 0, seq_len - valid_seq_len))


class H3TrtllmAttentionBase(H3AdapterBase):
    """Shared head geometry, owned runtime resources, and host-prefix padding delivery for TRTLLM adapters."""

    @classmethod
    def padding_delivery(cls, attention_config: AttentionConfig) -> H3PaddingDelivery:
        if cls.key_padding(attention_config) is KeyPadding.NONE:
            return H3PaddingDelivery.NONE
        return H3PaddingDelivery.HOST_PREFIX

    @staticmethod
    def check_device_support(device: torch.device | str) -> None:
        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            return
        if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3)):
            raise NotImplementedError(
                "MiniMax-H3 currently restricts TRTLLM attention to SM100 or SM103. "
                "Other architectures need model-specific numerical validation; "
                "use VANILLA for MiniMax-H3 or CUTEDSL for FastH3."
            )

    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        runtime: H3AttentionRuntime | None = None,
        attention_metadata_state: dict | None = None,
        layer_idx: int = 0,
        num_kv_heads: int | None = None,
    ) -> None:
        """Initialize shared TRTLLM attention geometry and runtime resource handle.

        Args:
            num_heads: Local query head count.
            head_dim: Per-head channel width.
            runtime: Model-owned ``H3AttentionRuntime`` holding workspaces and plan caches.
            attention_metadata_state: Optional legacy state dict used only as a read-only
                ``denoise_step`` fallback when direct callers do not pass a runtime step.
            layer_idx: Transformer block index.
            num_kv_heads: Local KV head count, defaulting to ``num_heads``.
        """
        super().__init__(num_heads=num_heads, head_dim=head_dim)
        self.num_kv_heads = num_kv_heads or num_heads
        self.layer_idx = layer_idx
        self.runtime = runtime if runtime is not None else H3AttentionRuntime()
        self.metadata_state = attention_metadata_state
