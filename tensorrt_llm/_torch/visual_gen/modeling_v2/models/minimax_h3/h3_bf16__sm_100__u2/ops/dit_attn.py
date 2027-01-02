# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 Blackwell SM100 CuTe-DSL BF16 DiT dense self-attention op wrapper."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..kernels.dit_attn_cute import (
    MIN_SEQ_LEN,
    SCALE,
    SUPPORTED_HEADS,
    D,
    dit_attn_cute,
    dit_attn_cute_available,
    is_supported_heads,
)

_DIT_ATTN_CUTE_AVAILABLE = bool(dit_attn_cute_available())


class H3DitAttnCute(OpWrapper):
    """Lossless SM100 2-CTA CuTe-DSL BF16 dense self-attention for MiniMax-H3 2-GPU DiT."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            "MiniMax-H3 2-GPU DiT BF16 dense self-attention (prefix-padded S_pad=512)",
            dict(tokens=511, pad=1, heads=SUPPORTED_HEADS, dim=D),
        ),
        Cell(
            "MiniMax-H3 2-GPU DiT BF16 dense self-attention (unpadded S=512)",
            dict(tokens=512, pad=0, heads=SUPPORTED_HEADS, dim=D),
        ),
    )

    def available(self) -> bool:
        return dit_attn_cute_available()

    def can_use(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        enabled: bool = True,
        scale: float = SCALE,
        causal: bool = False,
        key_padding_mask: torch.Tensor | None = None,
        valid_seq_len: int | None = None,
        discard_padded_queries: bool = True,
    ) -> bool:
        if not enabled or causal or not _DIT_ATTN_CUTE_AVAILABLE:
            return False
        if abs(float(scale) - SCALE) > 1e-7:
            return False
        if (
            not q.is_cuda
            or q.dtype != torch.bfloat16
            or k.dtype != torch.bfloat16
            or v.dtype != torch.bfloat16
            or k.device != q.device
            or v.device != q.device
            or q.ndim != 4
            or k.shape != q.shape
            or v.shape != q.shape
            or q.shape[0] != 1
            or q.shape[1] < MIN_SEQ_LEN
            or not is_supported_heads(q.shape[2])
            or q.shape[3] != D
            or not q.is_contiguous()
            or not k.is_contiguous()
            or not v.is_contiguous()
        ):
            return False
        if key_padding_mask is not None:
            if (
                not discard_padded_queries
                or not key_padding_mask.is_cuda
                or key_padding_mask.device != q.device
                or key_padding_mask.dtype != torch.bool
                or key_padding_mask.shape != (1, q.shape[1])
            ):
                return False
        if valid_seq_len is not None:
            if valid_seq_len < MIN_SEQ_LEN or valid_seq_len > q.shape[1]:
                return False
            if not discard_padded_queries and valid_seq_len < q.shape[1]:
                return False
        if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
            return False
        return True

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        valid_seq_len: int | None = None,
        precomputed_qk_max: torch.Tensor | None = None,
    ) -> torch.Tensor:
        vlen = -1 if valid_seq_len is None else valid_seq_len
        return dit_attn_cute(q, k, v, key_padding_mask, vlen, precomputed_qk_max)

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        valid_seq_len: int | None = None,
    ) -> torch.Tensor:
        mask = None
        if key_padding_mask is not None:
            mask = key_padding_mask[:, None, None, :]
        elif valid_seq_len is not None and valid_seq_len < k.shape[1]:
            pos = torch.arange(k.shape[1], device=k.device)
            mask = (pos < valid_seq_len)[None, None, None, :]
        out = (
            F.scaled_dot_product_attention(
                q.transpose(1, 2).float(),
                k.transpose(1, 2).float(),
                v.transpose(1, 2).float(),
                attn_mask=mask,
                scale=SCALE,
            )
            .transpose(1, 2)
            .to(q.dtype)
        )
        if valid_seq_len is not None and valid_seq_len < q.shape[1]:
            out = out.clone()
            out[:, valid_seq_len:].zero_()
        return out

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        valid_seq_len: int | None = None,
        precomputed_qk_max: torch.Tensor | None = None,
    ) -> None:
        del precomputed_qk_max
        assert q.is_cuda and q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert q.ndim == 4 and q.shape == k.shape == v.shape
        assert q.shape[0] == 1 and is_supported_heads(q.shape[2]) and q.shape[3] == D
        if key_padding_mask is not None:
            assert (
                key_padding_mask.shape == (1, q.shape[1]) and key_padding_mask.dtype == torch.bool
            )
        if valid_seq_len is not None:
            assert 0 < valid_seq_len <= q.shape[1]


h3_dit_attn_cute = H3DitAttnCute()
