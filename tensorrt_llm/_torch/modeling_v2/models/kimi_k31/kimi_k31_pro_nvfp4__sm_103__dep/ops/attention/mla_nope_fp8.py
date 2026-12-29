# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the unit-scale FP8 query for SM103 NVFP4 DEP generation."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class Dep24MlaNopeFp8(OpWrapper):
    """Write the no-PE columns of `quant_q` and return the padded rotary input and its unit scale."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="single-request k5 graph", spec=dict(rows=6)),
        Cell(why="narrow k5 graph", spec=dict(rows=138)),
        Cell(why="wide k5 graph", spec=dict(rows=180)),
        Cell(why="full wide graph", spec=dict(rows=192)),
        Cell(why="wide DEP24 verification", spec=dict(rows=204)),
        Cell(why="35-request DEP24 verification", spec=dict(rows=210)),
        Cell(why="36-request DEP24 verification", spec=dict(rows=216)),
    )

    def __call__(
        self, fused: torch.Tensor, q_pe: torch.Tensor, quant_q: torch.Tensor, *, use_pdl: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from ...kernels.attention.mla_nope_fp8 import quantize_nope

        return quantize_nope(fused, q_pe, quant_q, use_pdl=use_pdl)

    def reference(
        self, fused: torch.Tensor, q_pe: torch.Tensor, quant_q: torch.Tensor, *, use_pdl: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del use_pdl
        quant_q[:, :96, :512].copy_(
            fused[:, :96, :512].float().clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
        )
        quant_q[:, 96:, :512].zero_()
        padded = q_pe.new_zeros(q_pe.shape[0], 128, 64)
        padded[:, :96].copy_(q_pe)
        return padded, torch.ones(1, device=q_pe.device, dtype=torch.float32)

    def is_valid(
        self, fused: torch.Tensor, q_pe: torch.Tensor, quant_q: torch.Tensor, *, use_pdl: bool
    ) -> None:
        del use_pdl
        assert q_pe.ndim == 3 and q_pe.shape[0] >= 1 and q_pe.shape[1:] == (96, 64)
        assert q_pe.stride(-1) == 1
        assert fused.shape == quant_q.shape == (q_pe.shape[0], 128, 576)
        assert fused.is_contiguous() and quant_q.is_contiguous()
        assert q_pe.is_cuda and q_pe.device == fused.device == quant_q.device
        assert q_pe.dtype == fused.dtype == torch.bfloat16 and quant_q.dtype == torch.uint8


dep24_mla_nope_fp8 = Dep24MlaNopeFp8()
