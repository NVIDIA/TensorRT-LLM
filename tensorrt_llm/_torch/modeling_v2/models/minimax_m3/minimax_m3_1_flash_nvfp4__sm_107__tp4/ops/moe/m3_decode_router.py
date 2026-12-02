# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The router logits of this target's unfused MoE on a pure generation step, the kernel picked by the row count (and,
decided once at load, whether the device co-schedules the tensor-core router's 16-CTA clusters): the TF32 tensor-core
router at 9..16 rows, the fp32 linear at every other row count."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ....kernels import m3_report
from ....ops.gemm.m3_fp32_linear import m3_fp32_linear
from ....ops.moe.m31_router_tc import m3_router_tc

#: The rows the tensor-core router takes on a generation step: past the MoE engine's 8 rows, up to the built-in gate's
#: router_tc range (the target's ROUTER_TC_GEN rows).
TC_MIN_ROWS = 9  # capacity: fixed: past the MoE engine's 8 rows
TC_MAX_ROWS = 16  # capacity: fixed: the built-in gate's router_tc range
#: The engagement line the tensor-core rows report (the target's ROUTER_TC_GEN path).
TC_PATH = "m3_router_tc"

# The router at tp4: 128 experts over hidden 6144, an fp32 weight (the checkpoint's router, loaded as fp32).
_M31 = dict(e=128, k=6144)


def takes_tc(h: torch.Tensor, tc: bool) -> bool:
    """Whether ``h``'s rows take the tensor-core router: 9..16 rows, 16-CTA clusters on this device (``tc``, decided at
    load), and the built-in gate's operand layout (2-D bf16, unit column stride, 16-byte aligned rows)."""
    rows = h.shape[0] if h.dim() == 2 else 0
    return (
        TC_MIN_ROWS <= rows <= TC_MAX_ROWS
        and tc
        and h.dtype == torch.bfloat16
        and h.stride(1) == 1
        and (h.stride(0) * 2) % 16 == 0
    )


class M3DecodeRouter(OpWrapper):
    """fp32 router logits [M, E] of a pure generation step's MoE input ``h`` (bf16 [M, K]) and the fp32 router weight
    [E, K].

    On the rows ``takes_tc`` admits (9..16 rows; ``tc``: the device co-schedules 16-CTA clusters, decided once at load
    from ``minimax_m3_router_tc_cluster16``): the TF32 tensor-core router (``m3_router_tc``, logits only), the
    arithmetic the built-in gate takes on SM107 at these rows. Every other step (a step past 16 rows, a device without
    16-CTA clusters, an operand outside the built-in gate's layout): the fp32 linear (``m3_fp32_linear``:
    ``F.linear(float(h), w)``). The target's MoE engines route in-kernel on 1..8 rows; generic layers (prefill, mixed
    and wide steps) route on the fp32 linear through the target's own ``_router_logits``.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the fp32 linear at one row (a generic decode layer's smallest step)",
            spec=dict(m=1, tc=True, **_M31),
        ),
        Cell(
            why="the fp32 linear at 8 rows: the MoE engine's last row count, below the tensor-core router",
            spec=dict(m=8, tc=True, **_M31),
        ),
        Cell(
            why="the tensor-core router's first row count: the first decode step past the MoE engine",
            spec=dict(m=9, tc=True, **_M31),
        ),
        Cell(
            why="the tensor-core router's last row count (two DSpark K7 verifies, 2 x 8 rows)",
            spec=dict(m=16, tc=True, **_M31),
        ),
        Cell(
            why="the fp32 linear at 17 rows: the first past the tensor-core router",
            spec=dict(m=17, tc=True, **_M31),
        ),
        Cell(
            why="the fp32 linear at 64 rows: eight DSpark K7 verifies (the widest decode step)",
            spec=dict(m=64, tc=True, **_M31),
        ),
        Cell(
            why="the fp32 linear at 16 rows on a device without 16-CTA clusters",
            spec=dict(m=16, tc=False, **_M31),
        ),
    )

    note = """
    On the tensor-core rows the logits are held to `m3_router_tc.reference` (the fp32 product of the bf16 input and the
    TF32-rounded weight) within the family router test's band; on the linear they are held to a true fp32 product
    within the band of torch's default (TF32) matmul precision, as the `m3_fp32_linear` entry's test does. `use_pdl`
    only says how the tensor-core kernel launches.
    """

    def __call__(
        self, h: torch.Tensor, weight: torch.Tensor, use_pdl: bool, tc: bool
    ) -> torch.Tensor:
        if takes_tc(h, tc):
            m3_report.taken(TC_PATH, int(h.shape[0]))
            return m3_router_tc(h, weight, None, use_pdl)[0]
        return m3_fp32_linear(h, weight)

    def reference(
        self, h: torch.Tensor, weight: torch.Tensor, use_pdl: bool, tc: bool
    ) -> torch.Tensor:
        """``m3_router_tc.reference`` (TF32-rounded weight, fp32 accumulate) on the tensor-core rows, else
        ``m3_fp32_linear.reference`` (true fp32); ``use_pdl`` does not enter the arithmetic."""
        if takes_tc(h, tc):
            return m3_router_tc.reference(h, weight, None, use_pdl)[0]
        return m3_fp32_linear.reference(h, weight)

    def is_valid(self, h: torch.Tensor, weight: torch.Tensor, use_pdl: bool, tc: bool) -> None:
        assert h.dim() == 2 and h.dtype == torch.bfloat16, "h: bf16 [M, K]"
        assert weight.dim() == 2 and weight.dtype == torch.float32, "weight: the fp32 router [E, K]"
        assert h.shape[1] == weight.shape[1], "h and the router weight disagree on K"
        if takes_tc(h, tc):
            assert h.data_ptr() % 16 == 0, "h must start 16-byte aligned (cp.async.bulk source)"


m3_decode_router = M3DecodeRouter()
