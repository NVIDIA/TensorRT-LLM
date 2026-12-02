# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The router of this target's unfused MoE: the router logits and the activation the routed experts take, the kernel
picked by the row count (and, decided once at load, whether the device co-schedules the tensor-core router's 16-CTA
clusters)."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ....ops.gemm.m3_fp32_linear import m3_fp32_linear
from ....ops.moe.m3_router_tc import m3_router_tc

#: The most rows the tensor-core router is built for; a wider step routes on the fp32 linear.
TC_MAX_ROWS = 48  # capacity: fixed: the router kernel's widest build

# M3's router at tp2: 128 experts over hidden 6144; an NVFP4 input scale of the experts' magnitude (448 * 6 / 8).
_M3 = dict(e=128, k=6144, sf_scale=336.0)


class M3RouterFp4(OpWrapper):
    """``(logits fp32 [M, E], x, x_sf)``: the router logits and the routed experts' activation.

    With ``tc`` (the device co-schedules 16-CTA clusters; decided at load) and up to ``TC_MAX_ROWS`` rows: the TF32
    tensor-core router with the experts' NVFP4 activation fused in (``m3_router_tc``, one launch): ``x`` the packed
    e2m1 [M, K / 2], ``x_sf`` its E4M3 block scales (linear layout, ``fp4_quantize(x, sf_scale, 16, False, False)``'s
    recipe). Otherwise the fp32 router (``m3_fp32_linear``: ``F.linear(float(x), w)``, the built-in gate's
    generation-step arithmetic) and ``x`` the bf16 input itself with ``x_sf`` None: the experts quantize it (per chunk
    where they run in chunks). The target keeps the MoE engine's 1..8 rows away from it on eager steps (the engine
    routes in-kernel); a compiled prefill trace routes those rows here.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the tensor-core router at one row (a compiled prefill's smallest bucket)",
            spec=dict(m=1, tc=True, **_M3),
        ),
        Cell(
            why="the tensor-core router at 9 rows: the first decode step past the MoE engine",
            spec=dict(m=9, tc=True, **_M3),
        ),
        Cell(
            why="the tensor-core router's last row count (twelve Eagle3 verifies)",
            spec=dict(m=48, tc=True, **_M3),
        ),
        Cell(
            why="the fp32 linear at 49 rows: the first past the tensor-core router",
            spec=dict(m=49, tc=True, **_M3),
        ),
        Cell(
            why="the fp32 linear at 16 rows on a device without 16-CTA clusters",
            spec=dict(m=16, tc=False, **_M3),
        ),
    )

    note = """
    On the tensor-core rows the e2m1 codes are exact except within a rounding tie of an e2m1 midpoint, where the
    kernel's approximate reciprocals choose the side (by one code), the block scales exact, and the logits held to the
    TF32-rounded reference; on the linear the logits are held to a true fp32 product within the band of torch's
    default (TF32) matmul precision, as the `m3_fp32_linear` entry's test does.
    """

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, sf_scale: torch.Tensor, use_pdl: bool, tc: bool
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if tc and x.shape[0] <= TC_MAX_ROWS:
            logits, x_fp4, x_sf = m3_router_tc(x, weight, sf_scale.reshape(1), use_pdl)
            return logits, x_fp4, x_sf
        return m3_fp32_linear(x, weight), x, None

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, sf_scale: torch.Tensor, use_pdl: bool, tc: bool
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """``m3_router_tc.reference`` on the tensor-core rows (TF32 logits and the NVFP4 recipe), else
        ``m3_fp32_linear.reference`` and the input; ``use_pdl`` does not enter the arithmetic."""
        if tc and x.shape[0] <= TC_MAX_ROWS:
            logits, packed, sf = m3_router_tc.reference(x, weight, sf_scale.reshape(1), use_pdl)
            return logits, packed, sf
        return m3_fp32_linear.reference(x, weight), x, None

    def is_valid(
        self, x: torch.Tensor, weight: torch.Tensor, sf_scale: torch.Tensor, use_pdl: bool, tc: bool
    ) -> None:
        assert x.dtype == torch.bfloat16 and x.dim() == 2, "x: bf16 [M, K]"
        assert x.data_ptr() % 16 == 0, "x must start 16-byte aligned (cp.async.bulk source)"
        value = float(sf_scale.reshape(()))
        assert value > 0.0 and value != float("inf"), (
            f"sf_scale must be positive and finite, got {value}"
        )


m3_router_fp4 = M3RouterFp4()
