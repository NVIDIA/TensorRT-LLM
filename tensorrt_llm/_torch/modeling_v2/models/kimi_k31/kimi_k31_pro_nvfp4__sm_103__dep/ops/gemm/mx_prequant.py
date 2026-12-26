# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in MXFP8 activation quantization folded into its producer on the DEP generation step.

On SM103 a BF16-input MXFP8 GEMM at 33-256 rows (``mxfp8_lowm_gemm.run_mxfp8_lowm_gemm``'s mid-M
tactics) runs as two PDL-chained launches: ``Mxfp8MidQuantKernel`` writes the E4M3 codes and UE8M0
scales (``[K/128][sf_blocks][512 B]``), then ``Mxfp8MidMGemmKernel`` reads them. With
``TRTLLM_K31_NV_MXFP8_FUSED_QUANT=1`` the KDA ``[q | k | v | g]`` projection takes its activation
codes from the pre-attention attn_res mix (``kernels/norm/attn_res`` ``mx_out``), which quantizes its
output with the quant kernel's instructions, so the quant launch leaves the step and the GEMM (the
same kernel and tactic) gets the same bytes: the same bits.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

#: Opt-in switch (default off): fold MXFP8 activation quantization into its producer (attn_res mix
#: for qkvg, KDA verify kernel for o_proj). Read at layer construction; set to ``1`` or a comma list
#: of ``qkvg,oproj`` to enable on SM103 DEP generation workers.
ENV = "TRTLLM_K31_NV_MXFP8_FUSED_QUANT"


def enabled(part: str = "qkvg") -> bool:
    """``1``: both producers (the attn_res mix for [q|k|v|g], the KDA verify kernel for o_proj); or a
    comma list of ``qkvg`` / ``oproj``."""
    value = os.environ.get(ENV, "").strip().lower()
    return value == "1" or part in {v.strip() for v in value.split(",")}


def mid_layout(rows: int, n: int, k: int) -> Optional[int]:
    """``sf_blocks`` of the mid-M tactic ``run_mxfp8_lowm_gemm`` takes for ``[rows, k] @ [n, k]^T``,
    or None where it takes the low-M kernel (which quantizes inside the GEMM)."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import mxfp8_lowm_gemm as g

    if not 1 <= rows <= g.MAX_M or k % g.CTA_K:
        return None
    tactic = g.select_lowm_tactic(rows, n, k)
    if not isinstance(tactic, g.Mxfp8MidMTactic):
        return None
    return g._sf_blocks(tactic.mma_n) * tactic.m_tiles


def alloc(rows: int, k: int, sf_blocks: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(codes [rows, k] float8_e4m3fn, scales uint8)`` buffers of the mid-M layout."""
    codes = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=device)
    scales = torch.empty((k // 128) * sf_blocks * 512, dtype=torch.uint8, device=device)
    return codes, scales


def run_mid(
    codes: torch.Tensor,
    scales: torch.Tensor,
    sf_blocks: int,
    w: torch.Tensor,
    w_sf: torch.Tensor,
    x: Optional[torch.Tensor] = None,
    *,
    use_pdl: bool,
) -> Optional[torch.Tensor]:
    """``run_mxfp8_lowm_gemm(x, w, w_sf)`` from the codes and scales of ``x``: its mid-M GEMM launch
    (the same compiled kernel, tactic and PDL flag), or None where ``mxfp8_project(x, w, w_sf)`` would
    not run that kernel (given ``x``, its BF16 rows, the same ``can_run_mxfp8_lowm`` test)."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import mxfp8_lowm_gemm as g

    rows, k = codes.shape
    n = w.shape[0]
    if mid_layout(rows, n, k) != sf_blocks:
        return None
    if x is not None and (torch.compiler.is_compiling() or not g.can_run_mxfp8_lowm(x, w, w_sf)):
        return None
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass import Int32

    tactic = g.select_lowm_tactic(rows, n, k, device_index=codes.get_device())
    if g.is_weight_panels(w):
        tactic = g.panel_tactic(tactic, n, k)
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=codes.device)
    stream = cuda.CUstream(torch.cuda.current_stream(codes.device).cuda_stream)
    g._compiled_mid_kernel(n, k, tactic, use_pdl, False)(
        g._gmem_ptr(cutlass.Float8E4M3FN, w),
        g._gmem_ptr(cutlass.Float8E4M3FN, codes),
        g._gmem_ptr(cutlass.Uint8, scales),
        g._gmem_ptr(cutlass.Uint8, w_sf),
        g._gmem_ptr(cutlass.BFloat16, out),
        Int32(rows),
        stream,
    )
    return out


__all__ = ["ENV", "alloc", "enabled", "mid_layout", "run_mid"]
