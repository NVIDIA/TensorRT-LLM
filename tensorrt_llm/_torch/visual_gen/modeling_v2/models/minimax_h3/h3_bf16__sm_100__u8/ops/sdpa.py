# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for MiniMax-H3 SM100 FlashInfer CuTe-DSL NHD FMHA."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..kernels.sdpa_flashinfer_cute import (
    FLASHINFER_CUTE_HEAD_DIM,
    FLASHINFER_CUTE_MIN_SEQ_LEN,
    cleanup_flashinfer_cute_caches,
    flashinfer_cute_dsl_sdpa,
    flashinfer_cute_dsl_sdpa_available,
)


def cleanup_flashinfer_cute_sdpa_caches() -> None:
    """Release cached FlashInfer CuTe-DSL FMHA plans, 2-CTA DiT attn workspaces, and CE streams."""
    cleanup_flashinfer_cute_caches()
    try:
        from .dit_attn_cute import cleanup_dit_attn_cute_caches

        cleanup_dit_attn_cute_caches()
    except Exception:  # noqa: BLE001
        pass
    try:
        from ..kernels.dit_attn_ce_scatter import cleanup_ce_scatter_states

        cleanup_ce_scatter_states()
    except Exception:  # noqa: BLE001
        pass


class H3FlashInferCuteDslSdpa(OpWrapper):
    """SM100 FlashInfer CuTe-DSL FMHA on zero-copy NHD ``[B, S, H, D]`` tensors.

    Centralizes SM100, dtype, head-dim, minimum sequence-length, and availability
    checks in ``can_use(...)`` while keeping ``forward`` free of Dynamo graph breaks.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            why="Ulysses-8 BF16 NHD DiT self-attention (S=37757, H=7, D=128)",
            spec=dict(
                batch=1,
                seq_len=37757,
                heads=7,
                dim=FLASHINFER_CUTE_HEAD_DIM,
                dtype=torch.bfloat16,
            ),
        ),
        Cell(
            why="Short sequence below minimum length falls back to PyTorch SDPA",
            spec=dict(
                batch=1,
                seq_len=47,
                heads=7,
                dim=FLASHINFER_CUTE_HEAD_DIM,
                dtype=torch.bfloat16,
                fused=False,
            ),
        ),
    )

    def can_use(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
        """Check dynamic preconditions for SM100 FlashInfer CuTe-DSL NHD FMHA."""
        if (
            not flashinfer_cute_dsl_sdpa_available()
            or not q.is_cuda
            or k.device != q.device
            or v.device != q.device
            or q.dtype not in (torch.bfloat16, torch.float16)
            or k.dtype != q.dtype
            or v.dtype != q.dtype
            or q.ndim != 4
            or q.shape != k.shape
            or q.shape != v.shape
            or q.shape[3] != FLASHINFER_CUTE_HEAD_DIM
            or q.shape[1] < FLASHINFER_CUTE_MIN_SEQ_LEN
        ):
            return False
        if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
            return False
        return True

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        return flashinfer_cute_dsl_sdpa(q, k, v, scale)

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        """FP32 reference attention on NHD ``[B, S, H, D]`` inputs cast back to ``q.dtype``."""
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
            scale=scale,
        )
        return out.transpose(1, 2).to(q.dtype).contiguous()

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
    ) -> None:
        assert scale > 0.0
        assert q.ndim == 4 and q.shape == k.shape == v.shape
        assert q.device == k.device == v.device
        assert q.dtype == k.dtype == v.dtype
        assert q.dtype in (torch.bfloat16, torch.float16)
        assert q.shape[3] == FLASHINFER_CUTE_HEAD_DIM


h3_flashinfer_cute_dsl_sdpa = H3FlashInferCuteDslSdpa()
