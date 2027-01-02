# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Low-M FP8 block-scale SwiGLU shared-expert op for Mistral Large 4 (12 <= M <= 32)."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.kernels.blackwell import fp8_block_scale_low_m_gemm
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.activation.flashinfer_silu_and_mul import (
    flashinfer_silu_and_mul,
)

MIN_ROWS = 12
MAX_ROWS = 32
_ML4_TP4_SHARED = dict(hidden=6144, inter=1536)


def _dequant_fp8_ue8m0_block(w: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """Dequantize an FP8 E4M3 ``[N, K]`` weight with DeepGEMM-packed UE8M0 int32 block scales."""
    n, k = w.shape
    kb = k // fp8_block_scale_low_m_gemm.CTA_K
    # w_scale is int32 [N, ceil(kb / 4)] with MN-major strides (1, N); extract bytes row-major.
    packed_u8 = w_scale.contiguous().view(torch.uint8)[:, :kb].to(torch.int32)
    scales = torch.pow(2.0, (packed_u8 - 127).to(torch.float32))
    scales_full = scales.repeat_interleave(fp8_block_scale_low_m_gemm.CTA_K, dim=1)
    return w.to(torch.float32) * scales_full


def precompile_fused_fp8_shared_expert_low_m(
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    rows: Iterable[int],
    *,
    use_pdl: bool = True,
) -> None:
    """Precompile low-M tcgen05 FP8 GEMM tactics for the gate-up and down shared projections."""
    pdl = bool(use_pdl)
    row_list = list(rows)
    for w in (w_gu, w_dn):
        n, k = w.shape
        max_m = fp8_block_scale_low_m_gemm.max_m_for(n, k)
        for tactic in {
            fp8_block_scale_low_m_gemm._bf16_tactic(m, n, k) for m in row_list if 1 <= m <= max_m
        }:
            fp8_block_scale_low_m_gemm._bf16_kernels(n, k, tactic, pdl)


class FusedFp8SharedExpertLowMOp(OpWrapper):
    """Run ``gate_up -> flashinfer_silu_and_mul -> down`` via split-K tcgen05 FP8 GEMMs."""

    ARCHS: frozenset[Arch] = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="lower bound of TP4 shared-expert low-M FP8 crossover (C3 DSpark verify)",
            spec=dict(**_ML4_TP4_SHARED, rows=12),
        ),
        Cell(
            why="C4 DSpark verify batch (16 tokens)",
            spec=dict(**_ML4_TP4_SHARED, rows=16),
        ),
        Cell(
            why="C6 DSpark verify batch (24 tokens)",
            spec=dict(**_ML4_TP4_SHARED, rows=24),
        ),
        Cell(
            why="upper bound of TP4 shared-expert low-M FP8 crossover (C8 DSpark verify)",
            spec=dict(**_ML4_TP4_SHARED, rows=32),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        w_gu: torch.Tensor,
        ws_gu: torch.Tensor,
        w_dn: torch.Tensor,
        ws_dn: torch.Tensor,
        *,
        use_pdl: bool = True,
    ) -> torch.Tensor:
        m = x.shape[0]
        gu_out = torch.empty((m, w_gu.shape[0]), dtype=torch.bfloat16, device=x.device)
        fp8_block_scale_low_m_gemm.run_low_m_gemm(x, w_gu, ws_gu, gu_out, use_pdl=use_pdl)
        act = flashinfer_silu_and_mul(gu_out)
        dn_out = torch.empty((m, w_dn.shape[0]), dtype=torch.bfloat16, device=x.device)
        fp8_block_scale_low_m_gemm.run_low_m_gemm(act, w_dn, ws_dn, dn_out, use_pdl=use_pdl)
        return dn_out

    def is_valid(
        self,
        x: torch.Tensor,
        w_gu: torch.Tensor,
        ws_gu: torch.Tensor,
        w_dn: torch.Tensor,
        ws_dn: torch.Tensor,
        *,
        use_pdl: bool = True,
    ) -> bool:
        del use_pdl
        for t in (x, w_gu, ws_gu, w_dn, ws_dn):
            if not isinstance(t, torch.Tensor) or not t.is_cuda:
                return False
        if x.dim() != 2 or w_gu.dim() != 2 or w_dn.dim() != 2:
            return False
        m, k = x.shape
        if not 1 <= m <= fp8_block_scale_low_m_gemm.MAX_M:
            return False
        if w_gu.shape[0] % 2 != 0:
            return False
        inter = w_gu.shape[0] // 2
        if w_dn.shape != (k, inter):
            return False
        if m > fp8_block_scale_low_m_gemm.max_m_for(w_gu.shape[0], k):
            return False
        if m > fp8_block_scale_low_m_gemm.max_m_for(w_dn.shape[0], inter):
            return False
        try:
            fp8_block_scale_low_m_gemm.check_inputs(x, w_gu, ws_gu)
            fp8_block_scale_low_m_gemm._check_weight(w_dn, ws_dn, inter)
        except ValueError:
            return False
        return True

    def reference(
        self,
        x: torch.Tensor,
        w_gu: torch.Tensor,
        ws_gu: torch.Tensor,
        w_dn: torch.Tensor,
        ws_dn: torch.Tensor,
        *,
        use_pdl: bool = True,
    ) -> torch.Tensor:
        del use_pdl
        inter = w_gu.shape[0] // 2
        gu_w = _dequant_fp8_ue8m0_block(w_gu, ws_gu)
        dn_w = _dequant_fp8_ue8m0_block(w_dn, ws_dn)
        gu = x.to(torch.float32) @ gu_w.t()
        act = F.silu(gu[:, :inter]) * gu[:, inter:]
        return (act @ dn_w.t()).to(torch.bfloat16)


fused_fp8_shared_expert_low_m = FusedFp8SharedExpertLowMOp()
