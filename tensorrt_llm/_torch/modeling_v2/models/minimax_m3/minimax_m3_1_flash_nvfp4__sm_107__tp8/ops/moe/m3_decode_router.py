# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Kept separate: differs from the M3.1 TP4 op in the tensor-core rows' upper bound (an argument fixed at load: 48
# rows here, 16 with ROUTER_TF32_48_ROWS off, 0 without 16-CTA clusters, where TP4 takes a bool and hard-codes 16) and
# calls this ModelCore's own ``m3_router_tc`` entry, which differs from the family ``m31_router_tc`` TP4 calls.
"""The router logits of this target's unfused MoE on a pure generation step, the kernel picked by the row count: the
TF32 tensor-core router at ``TC_MIN_ROWS``..``tc_max_rows`` rows (the bound decided once at load: whether the device
co-schedules the router's 16-CTA clusters, and the ROUTER_TF32_48_ROWS switch), the fp32 linear at every other row
count."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ....kernels import m3_report
from ....ops.gemm.m3_fp32_linear import m3_fp32_linear
from .m3_router_tc import m3_router_tc

#: The first row count the tensor-core router takes on a generation step: past the MoE engine's 8 rows.
TC_MIN_ROWS = 9  # capacity: fixed: past the MoE engine's 8 rows
#: The engagement line the tensor-core rows report (the target's ROUTER_TC_GEN path).
TC_PATH = "m3_router_tc"

# The router at tp8: 128 experts over hidden 6144, an fp32 weight (the checkpoint's router, loaded as fp32).
_M31 = dict(e=128, k=6144)


def takes_tc(h: torch.Tensor, tc_max_rows: int) -> bool:
    """Whether ``h``'s rows take the tensor-core router: ``TC_MIN_ROWS``..``tc_max_rows`` rows (0: no 16-CTA clusters on
    this device, decided at load) and the built-in gate's operand layout (2-D bf16, unit column stride, 16-byte aligned
    rows)."""
    rows = h.shape[0] if h.dim() == 2 else 0
    return (
        TC_MIN_ROWS <= rows <= tc_max_rows
        and h.dtype == torch.bfloat16
        and h.stride(1) == 1
        and (h.stride(0) * 2) % 16 == 0
    )


class M3DecodeRouter(OpWrapper):
    """fp32 router logits [M, E] of a pure generation step's MoE input ``h`` (bf16 [M, K]) and the fp32 router weight
    [E, K].

    On the rows ``takes_tc`` admits: the TF32 tensor-core router (``m3_router_tc``, logits only), the arithmetic the
    built-in gate takes on SM107. Every other step (rows outside ``TC_MIN_ROWS``..``tc_max_rows``, an operand outside
    the built-in gate's layout): the fp32 linear (``m3_fp32_linear``: ``F.linear(float(h), w)``). ``tc_max_rows`` is
    the target's ROUTER_TC_GEN_MAX_ROWS when the device co-schedules 16-CTA clusters, else 0, fixed at load. The
    target's MoE engines route in-kernel on 1..8 rows; generic layers route on the fp32 linear.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the fp32 linear at one row (a generic decode layer)", spec=dict(m=1, tc=48, **_M31)
        ),
        Cell(
            why="the fp32 linear at 8 rows: the MoE engine's last row count, below the tensor-core router",
            spec=dict(m=8, tc=48, **_M31),
        ),
        Cell(
            why="the tensor-core router's first row count: the first decode step past the MoE engine",
            spec=dict(m=9, tc=48, **_M31),
        ),
        Cell(
            why="the tensor-core router at 16 rows (two DSpark verifies)",
            spec=dict(m=16, tc=48, **_M31),
        ),
        Cell(
            why="the tensor-core router at 32 rows (four DSpark verifies)",
            spec=dict(m=32, tc=48, **_M31),
        ),
        Cell(why="the tensor-core router's last row count", spec=dict(m=48, tc=48, **_M31)),
        Cell(
            why="the fp32 linear at 64 rows: eight DSpark verifies (the widest decode step)",
            spec=dict(m=64, tc=48, **_M31),
        ),
        Cell(
            why="the fp32 linear at 17 rows with ROUTER_TF32_48_ROWS off (bound 16)",
            spec=dict(m=17, tc=16, **_M31),
        ),
        Cell(
            why="the fp32 linear at 16 rows on a device without 16-CTA clusters (bound 0)",
            spec=dict(m=16, tc=0, **_M31),
        ),
    )

    note = """
    On the tensor-core rows the logits are held to `m3_router_tc.reference` (the fp32 product of the bf16 input and the
    TF32-rounded weight) within the family router test's band; on the linear they are held to a true fp32 product
    within the band of torch's default (TF32) matmul precision, as the `m3_fp32_linear` entry's test does. `use_pdl`
    only says how the tensor-core kernel launches.
    """

    def __call__(
        self, h: torch.Tensor, weight: torch.Tensor, use_pdl: bool, tc_max_rows: int
    ) -> torch.Tensor:
        if takes_tc(h, tc_max_rows):
            m3_report.taken(TC_PATH, int(h.shape[0]))
            return m3_router_tc(h, weight, None, use_pdl)[0]
        return m3_fp32_linear(h, weight)

    def reference(
        self, h: torch.Tensor, weight: torch.Tensor, use_pdl: bool, tc_max_rows: int
    ) -> torch.Tensor:
        """``m3_router_tc.reference`` (TF32-rounded weight, fp32 accumulate) on the tensor-core rows, else
        ``m3_fp32_linear.reference`` (true fp32); ``use_pdl`` does not enter the arithmetic."""
        if takes_tc(h, tc_max_rows):
            return m3_router_tc.reference(h, weight, None, use_pdl)[0]
        return m3_fp32_linear.reference(h, weight)

    def is_valid(
        self, h: torch.Tensor, weight: torch.Tensor, use_pdl: bool, tc_max_rows: int
    ) -> None:
        assert h.dim() == 2 and h.dtype == torch.bfloat16, "h: bf16 [M, K]"
        assert weight.dim() == 2 and weight.dtype == torch.float32, "weight: the fp32 router [E, K]"
        assert h.shape[1] == weight.shape[1], "h and the router weight disagree on K"
        if takes_tc(h, tc_max_rows):
            assert h.data_ptr() % 16 == 0, "h must start 16-byte aligned (cp.async.bulk source)"


m3_decode_router = M3DecodeRouter()
