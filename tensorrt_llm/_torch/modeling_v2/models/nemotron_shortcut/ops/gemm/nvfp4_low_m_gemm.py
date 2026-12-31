# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Low-M NVFP4 projection GEMM with inline activation quantization."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm

from ...kernels.gemm.nvfp4_low_m import (
    MAX_ROWS,
    build_activation_table,
    nvfp4_low_m,
    supported,
    tuned_nvfp4_low_m,
    validate_act_table,
    validate_weight_and_scales,
)
from .block_scaled import nvfp4_roundtrip

__all__ = [
    "MAX_ROWS",
    "Nvfp4LowMGemm",
    "build_activation_table",
    "nvfp4_low_m_gemm",
]


def _apply_table(out: torch.Tensor, act_table: Optional[torch.Tensor]) -> torch.Tensor:
    if act_table is None:
        return out
    idx = out.view(torch.int16).to(torch.int32) & 0xFFFF
    return act_table[idx].view(torch.bfloat16)


class Nvfp4LowMGemm(OpWrapper):
    """Project BF16 rows through an NVFP4 weight with inline quantization and optional BF16 LUT.

    When ``tactic is None``, returns ``None`` if the caller should fall back to separate
    quantization + cuBLASLt GEMM:
    - ``rows > MAX_ROWS`` or ``not supported(n_pad, k, rows)``
    - the AutoTuner selected the cuBLASLt fallback runner for this shape bucket
    - the tuned kernel is not yet compiled during CUDA graph capture
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="single decode token M=1 with K=512 (no K-split)",
            spec=dict(rows=1, n=256, k=512, with_act=False, tactic=None),
        ),
        Cell(
            why="decode batch M=4 with partial K tile (K=320, K % 256 != 0)",
            spec=dict(rows=4, n=256, k=320, with_act=False, tactic=(8, 1, 2)),
        ),
        Cell(
            why="decode batch M=8 with K=1024 and fused activation LUT",
            spec=dict(rows=8, n=256, k=1024, with_act=True, tactic=(8, 2, 2)),
        ),
        Cell(
            why="decode batch M=17 spanning tile_n=32 with ksplit=4 cluster reduction",
            spec=dict(rows=17, n=256, k=2048, with_act=False, tactic=(32, 4, 2)),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        inverse_input_scale: torch.Tensor,
        alpha: torch.Tensor,
        act_table: Optional[torch.Tensor] = None,
        tactic: Optional[tuple[int, int, int]] = None,
        *,
        out_features: Optional[int] = None,
        enable_pdl: Optional[bool] = None,
        use_fi_gemm: bool = True,
    ) -> Optional[torch.Tensor]:
        if tactic is not None:
            return nvfp4_low_m(
                x,
                weight,
                weight_scale,
                inverse_input_scale,
                alpha,
                tactic=tactic,
                act_table=act_table,
            )
        return tuned_nvfp4_low_m(
            x,
            weight,
            weight_scale,
            inverse_input_scale,
            alpha,
            act_table=act_table,
            out_features=out_features,
            enable_pdl=enable_pdl,
            use_fi_gemm=use_fi_gemm,
        )

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        inverse_input_scale: torch.Tensor,
        alpha: torch.Tensor,
        act_table: Optional[torch.Tensor] = None,
        tactic: Optional[tuple[int, int, int]] = None,
        *,
        out_features: Optional[int] = None,
        enable_pdl: Optional[bool] = None,
        use_fi_gemm: bool = True,
    ) -> torch.Tensor:
        """Compute reference NVFP4 matmul in true FP32 with optional BF16 activation table; ignores tactic."""
        del tactic, out_features, enable_pdl, use_fi_gemm
        act = nvfp4_roundtrip(x, inverse_input_scale)
        mat = nvfp4_gemm._dequantize(weight, weight_scale)
        with true_fp32_matmul():
            out = ((act @ mat.T) * alpha.float().reshape(())).to(torch.bfloat16)
        return _apply_table(out, act_table)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        inverse_input_scale: torch.Tensor,
        alpha: torch.Tensor,
        act_table: Optional[torch.Tensor] = None,
        tactic: Optional[tuple[int, int, int]] = None,
        *,
        out_features: Optional[int] = None,
        enable_pdl: Optional[bool] = None,
        use_fi_gemm: bool = True,
    ) -> None:
        del out_features, enable_pdl, use_fi_gemm
        assert x.ndim == 2 and x.dtype == torch.bfloat16 and x.is_cuda, (
            "x must be a 2-D CUDA BF16 tensor"
        )
        assert (
            x.stride(1) == 1
            and x.stride(0) >= 0
            and x.stride(0) % 8 == 0
            and x.data_ptr() % 16 == 0
        ), "x must have unit inner stride, non-negative stride(0) % 8 == 0, and 16-byte alignment"
        validate_weight_and_scales(
            weight,
            weight_scale,
            alpha,
            x.device,
            x.shape[1],
            inverse_input_scale=inverse_input_scale,
        )
        validate_act_table(act_table, x.device)
        assert supported(weight.shape[0], x.shape[1], x.shape[0]), (
            f"unsupported NVFP4 low-M shape {(weight.shape[0], x.shape[1], x.shape[0])}"
        )


nvfp4_low_m_gemm = Nvfp4LowMGemm()
