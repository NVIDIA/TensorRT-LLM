# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Low-M NVFP4 projection GEMM consuming pre-quantized NVFP4 codes and swizzled E4M3 scales."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm

from ...kernels.dense.act_quant import padded_scale_cols
from ...kernels.gemm.nvfp4_low_m import (
    MAX_PREQ_ROWS,
    TILE_K,
    nvfp4_preq_low_m,
    supported,
    tuned_nvfp4_preq_low_m,
    validate_act_table,
    validate_weight_and_scales,
)
from .nvfp4_low_m_gemm import _apply_table

__all__ = [
    "MAX_PREQ_ROWS",
    "Nvfp4PreqLowMGemm",
    "nvfp4_preq_low_m_gemm",
]


class Nvfp4PreqLowMGemm(OpWrapper):
    """Project pre-quantized NVFP4 activations ``(x_q, x_sf)`` through an NVFP4 weight.

    When ``tactic is None``, returns ``None`` if the caller should fall back to cuBLASLt NVFP4
    GEMM:
    - ``rows > MAX_PREQ_ROWS``, or ``rows > 32`` with ``not allow_high_m`` and ``k < 16384``
    - ``k % TILE_K != 0``, non-contiguous or unaligned ``x_q``/``x_sf``, or unsupported shape
    - the AutoTuner selected the cuBLASLt fallback runner for this shape bucket
    - the tuned kernel is not yet compiled during CUDA graph capture
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode batch M=8 with pre-quantized NVFP4 activations",
            spec=dict(rows=8, n=256, k=512, with_act=False, tactic=(8, 1, 2)),
        ),
        Cell(
            why="medium batch M=48 (tile_n=64) with ksplit=4 and activation LUT",
            spec=dict(rows=48, n=256, k=2048, with_act=True, tactic=(64, 4, 2)),
        ),
        Cell(
            why="small batch M=4 automatic tuned dispatch across both runners",
            spec=dict(rows=4, n=256, k=4096, with_act=False, allow_high_m=True, tactic=None),
        ),
    )

    def __call__(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        act_table: Optional[torch.Tensor] = None,
        allow_high_m: bool = False,
        tactic: Optional[tuple[int, int, int]] = None,
        *,
        out_features: Optional[int] = None,
        enable_pdl: Optional[bool] = None,
        use_fi_gemm: bool = True,
    ) -> Optional[torch.Tensor]:
        if x_q.shape[0] == 0:
            return torch.empty((0, weight.shape[0]), dtype=torch.bfloat16, device=x_q.device)
        if weight.shape[0] <= 0 or x_q.shape[1] <= 0:
            return None
        if tactic is not None:
            return nvfp4_preq_low_m(
                x_q,
                x_sf,
                weight,
                weight_scale,
                alpha,
                tactic=tactic,
                act_table=act_table,
            )
        return tuned_nvfp4_preq_low_m(
            x_q,
            x_sf,
            weight,
            weight_scale,
            alpha,
            act_table=act_table,
            allow_high_m=allow_high_m,
            out_features=out_features,
            enable_pdl=enable_pdl,
            use_fi_gemm=use_fi_gemm,
        )

    def reference(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        act_table: Optional[torch.Tensor] = None,
        allow_high_m: bool = False,
        tactic: Optional[tuple[int, int, int]] = None,
        *,
        out_features: Optional[int] = None,
        enable_pdl: Optional[bool] = None,
        use_fi_gemm: bool = True,
    ) -> torch.Tensor:
        """Compute reference NVFP4 matmul from packed codes/scales; ignores allow_high_m and tactic."""
        del allow_high_m, tactic, out_features, enable_pdl, use_fi_gemm
        act = nvfp4_gemm._dequantize(x_q, x_sf)
        mat = nvfp4_gemm._dequantize(weight, weight_scale)
        with true_fp32_matmul():
            out = ((act @ mat.T) * alpha.float().reshape(())).to(torch.bfloat16)
        return _apply_table(out, act_table)

    def is_valid(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        act_table: Optional[torch.Tensor] = None,
        allow_high_m: bool = False,
        tactic: Optional[tuple[int, int, int]] = None,
        *,
        out_features: Optional[int] = None,
        enable_pdl: Optional[bool] = None,
        use_fi_gemm: bool = True,
    ) -> None:
        del out_features, enable_pdl, use_fi_gemm
        assert x_q.ndim == 2 and x_q.dtype == torch.uint8 and x_q.is_cuda and x_q.is_contiguous(), (
            "x_q must be a contiguous 2-D CUDA uint8 tensor"
        )
        k = x_q.shape[1] * 2
        assert k % TILE_K == 0, f"K={k} must be a multiple of {TILE_K}"
        assert (
            x_sf.is_cuda
            and x_sf.device == x_q.device
            and x_sf.dtype in (torch.uint8, torch.float8_e4m3fn)
            and x_sf.is_contiguous()
            and x_sf.numel() >= 128 * padded_scale_cols(k)
        ), (
            "x_sf must be contiguous CUDA uint8/e4m3 on x_q device with at least 128 padded scale rows"
        )
        assert (x_q.data_ptr() | x_sf.data_ptr()) % 16 == 0, "x_q and x_sf must be 16-byte aligned"
        validate_weight_and_scales(weight, weight_scale, alpha, x_q.device, k)
        validate_act_table(act_table, x_q.device)
        assert supported(weight.shape[0], k, x_q.shape[0]), (
            f"unsupported NVFP4 prequant low-M shape {(weight.shape[0], k, x_q.shape[0])}"
        )


nvfp4_preq_low_m_gemm = Nvfp4PreqLowMGemm()
