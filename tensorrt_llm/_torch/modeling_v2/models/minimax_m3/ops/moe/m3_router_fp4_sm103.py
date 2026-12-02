# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused router of the MiniMax-M3 sm_103 tp4 and tp8 targets' MoE layers (the router is not sharded by TP: E=128,
K=6144 on every rank, so both certify the same ``CELLS``): router logits and the routed experts' NVFP4 activation from
one kernel, the kernel picked by the row count."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .m3_router_gemv_fp4_sm103 import m3_router_gemv_fp4
from .m3_router_tc_sm103 import m3_router_tc

#: Rows the fp32 router GEMV takes; from here on the tensor-core router (GB300 tp4, behind a PDL producer, with the
#: NVFP4 activation: 2.90 / 2.93 / 3.20 / 3.82 / 7.36 us at 1 / 4 / 8 / 12 / 48 tokens against the GEMV's
#: 2.85 / 3.96 / 4.88 / 6.01 / - us).
GEMV_MAX_ROWS = 1  # capacity: fixed: measured router crossover
#: Rows the tensor-core router is built for: a wider step routes with the fp32 linear and lets the experts quantize.
MAX_ROWS = 48  # capacity: fixed: the tensor-core router's built rows

# M3's router (every TP width): 128 experts over hidden 6144; the experts' NVFP4 input scale is 448 * 6 / 8.
_M3 = dict(e=128, k=6144, sf_scale=448.0 * 6.0 / 8.0)


class M3RouterFp4(OpWrapper):
    """``(logits fp32 [M, E], x_fp4 [M, K / 2] uint8, x_sf [M * K / 16] uint8)`` for ``M`` in 1..48 rows.

    One row: the fp32 router GEMV (``m3_router_gemv_fp4``, exact fp32 FMA); 2..48 rows: the tensor-core router
    (``m3_router_tc``, TF32 products like the native GEMM the router replaces). Both also write the routed experts'
    NVFP4 activation (``fp4_quantize(x, sf_scale, 16, False, False)``: 16-element blocks, E4M3 scales in the linear
    layout). The logits' precision is part of the contract and follows the row count: fp32 products at one row, TF32
    products from two.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(why="one decode token: the fp32 GEMV", spec=dict(m=1, **_M3)),
        Cell(
            why="two rows: the first the tensor-core router takes (two requests, or a mixed step)",
            spec=dict(m=2, **_M3),
        ),
        Cell(
            why="eight rows: two Eagle3 verifies, the MoE engine's last row count",
            spec=dict(m=8, **_M3),
        ),
        Cell(
            why="48 rows: the tensor-core router's last (twelve Eagle3 verifies)",
            spec=dict(m=48, **_M3),
        ),
    )

    note = """
    The e2m1 codes are exact except within a rounding tie of an e2m1 midpoint, where the kernels' approximate
    reciprocals choose the side (by one code); the block scales are exact. Against a true fp32 product the
    tensor-core logits sit 2200+ / 1700 ulp away (the family's router test): the reference rounds to TF32 where the
    op does.
    """

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, sf_scale: torch.Tensor, use_pdl: bool
    ) -> tuple:
        if x.shape[0] <= GEMV_MAX_ROWS:
            return tuple(m3_router_gemv_fp4(x, weight, sf_scale.reshape(1), use_pdl))
        return tuple(m3_router_tc(x, weight, sf_scale.reshape(1), use_pdl))

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, sf_scale: torch.Tensor, use_pdl: bool
    ) -> tuple:
        """The logits at the contract's precision (true fp32 products at one row, ``m3_router_gemv_fp4.reference``;
        TF32 products from two, ``m3_router_tc.reference``) and the NVFP4 recipe; ``use_pdl`` does not enter the
        arithmetic."""
        if x.shape[0] <= GEMV_MAX_ROWS:
            return tuple(m3_router_gemv_fp4.reference(x, weight, sf_scale.reshape(1), use_pdl))
        return tuple(m3_router_tc.reference(x, weight, sf_scale.reshape(1), use_pdl))

    def is_valid(
        self, x: torch.Tensor, weight: torch.Tensor, sf_scale: torch.Tensor, use_pdl: bool
    ) -> None:
        assert 1 <= x.shape[0] <= MAX_ROWS, (
            f"the fused router takes 1..{MAX_ROWS} rows, got {x.shape[0]}"
        )
        assert x.data_ptr() % 16 == 0, "x must start 16-byte aligned (cp.async.bulk source)"
        value = float(sf_scale.reshape(()))
        assert value > 0.0 and value != float("inf"), (
            f"sf_scale must be positive and finite, got {value}"
        )


m3_router_fp4 = M3RouterFp4()
