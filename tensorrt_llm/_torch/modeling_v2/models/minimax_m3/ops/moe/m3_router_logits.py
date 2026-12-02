# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The router logits of a pure generation step whose MoE runs unfused, the kernel picked by the row count (and, decided
once at load, whether the device co-schedules the tensor-core router's 16-CTA clusters): the built-in gate's choice on
SM 10.7. Shared by the M3 sm_107 TP4 and TP8 ModelCores (the router is not sharded by TP); their copies differed only
in one cell."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_fp32_linear import m3_fp32_linear
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.m3_router_tc import m3_router_tc

#: The rows the TF32 tensor-core router takes on a generation step: past the MoE engine's 8 rows, up to the built-in
#: gate's router_tc range (9..13 rows when the MoE16 engine does not run, 14..16 always).
TC_MIN_ROWS = 9  # capacity: fixed: past the MoE engine's 8 rows
TC_MAX_ROWS = 16  # capacity: fixed: the built-in gate's router_tc range

# M3's router: 128 experts over hidden 6144 (replicated on every rank).
_M3 = dict(e=128, k=6144)


class M3RouterLogits(OpWrapper):
    """The fp32 router logits [M, E] of ``x`` (bf16 [M, K]) under ``weight`` (fp32 [E, K]).

    With ``tc`` (the device co-schedules 16-CTA clusters; decided at load) on ``TC_MIN_ROWS..TC_MAX_ROWS`` rows of the
    built-in gate's operands (bf16, unit column stride, 16-byte aligned rows): the TF32 tensor-core router
    (``m3_router_tc``, one reduction order, no fused activation). Otherwise the fp32 router (``m3_fp32_linear``:
    ``F.linear(float(x), w)``, the built-in gate's arithmetic outside its tensor-core rows). The routed experts quantize
    their bf16 input themselves either way.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why=(
                "M3 sm_107 TP4 and TP8: the tensor-core router at 9 rows: the first generation step past the MoE "
                "engine"
            ),
            spec=dict(m=9, tc=True, **_M3),
        ),
        Cell(
            why="M3 sm_107 TP4 and TP8: the tensor-core router's last row count: four requests verifying 1 + 3 rows",
            spec=dict(m=16, tc=True, **_M3),
        ),
        Cell(
            why="M3 sm_107 TP4 and TP8: the fp32 linear at 17 rows: the first past the tensor-core router",
            spec=dict(m=17, tc=True, **_M3),
        ),
        Cell(
            why="M3 sm_107 TP8: the fp32 linear on a wide decode step: eight requests verifying 1 + 3 rows",
            spec=dict(m=32, tc=True, **_M3),
        ),
        Cell(
            why="M3 sm_107 TP4: the fp32 linear at the decode kernels' last row count (twelve Eagle3 verifies)",
            spec=dict(m=48, tc=True, **_M3),
        ),
        Cell(
            why="M3 sm_107 TP4 and TP8: the fp32 linear at 16 rows on a device without 16-CTA clusters",
            spec=dict(m=16, tc=False, **_M3),
        ),
    )

    note = """
    On the tensor-core rows the logits are held to the TF32-rounded reference (`m3_router_tc.reference`); on the
    linear to a true fp32 product within the band of torch's default (TF32) matmul precision, as the `m3_fp32_linear`
    entry's test does.
    """

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, use_pdl: bool, tc: bool
    ) -> torch.Tensor:
        if (
            tc
            and TC_MIN_ROWS <= x.shape[0] <= TC_MAX_ROWS
            and x.dtype == torch.bfloat16
            and x.stride(1) == 1
            and (x.stride(0) * 2) % 16 == 0
        ):
            return m3_router_tc(x, weight, None, use_pdl)[0]
        return m3_fp32_linear(x, weight)

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, use_pdl: bool, tc: bool
    ) -> torch.Tensor:
        """``m3_router_tc.reference`` (fp32 products of the TF32-rounded weight) on the tensor-core rows, else
        ``m3_fp32_linear.reference``; ``use_pdl`` does not enter the arithmetic."""
        if tc and TC_MIN_ROWS <= x.shape[0] <= TC_MAX_ROWS:
            return m3_router_tc.reference(x, weight, None, use_pdl)[0]
        return m3_fp32_linear.reference(x, weight)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor, use_pdl: bool, tc: bool) -> None:
        assert x.dim() == 2 and weight.dim() == 2 and x.shape[1] == weight.shape[1], (
            "x: [M, K], weight: [E, K]"
        )
        assert x.data_ptr() % 16 == 0, "x must start 16-byte aligned (cp.async.bulk source)"


m3_router_logits = M3RouterLogits()
