# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``router_bf16x3_large`` at context rows on the same CuTe kernel with a per-call token tile and pipeline depth (the
ctx lever ``router_tiles``).

The served large router is the image's ``Sm100BF16x3RouterGemm`` (``bf16x3_router_gemm(x, w, min_split_k=4) * scale``)
built at a 128-token tile and 2 pipeline stages. Each CTA holds the whole tensor memory (``router_tcgen05.alloc``: 512
columns), so one CTA runs per SM. Its k-loop is bound by the TMA round trip at 2 stages and, deeper, by the in-kernel
FP32 -> 3 x BF16 weight decomposition of its 4 prep warps (ncu: L2 17.5 %, DRAM 13.6 % of peak,
8.95 warps / SM). The class takes the token tile ``BN`` (the MMA N) and ``num_stages`` as construction parameters. With
a smaller tile and one more stage (TMEM 2 BN + 96 S <= 512 columns), the ring hides more of the round trip, and the CTA
count lands in fewer, fuller waves.

Same bits: every output element is the same chain -- the same split-K partition of the 128 K tiles (``range(bid_k,
k_tiles, split_k)``, ``split_k`` computed exactly as ``bf16x3_router_gemm`` does at its 128-token tile), per K tile the
same 4 x (main, residual, residual) tcgen05 MMAs into the same two TMEM accumulators, the same ``main + res`` epilogue,
the same ``splitk_reduce_triton`` and the same ``* scale``. Only which CTA computes which token rows, and how many
stages are in flight, change. Every arm is bitwise the served build at every T (random + special-value
operands, deterministic).

The arm per call is the one ``COST`` predicts fastest:

    waves(arm, T) x (k_steps(T) x c_arm + f_arm), with waves = ceil(CTAs / SMs) at one CTA per SM.

The (c, f) values are fitted on measured 8,192-row and 1,024-row cells; the model picks the measured fastest arm at
all 8 row counts. Below ``MIN_ROWS`` the call is
``router_bf16x3_large`` itself. Every arm is compiled when the lever installs, so no compile happens inside a step."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, Tuple

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .router_bf16x3_large import EXPERTS, HIDDEN, MIN_SPLIT_K, router_bf16x3_large

#: (token tile BN, pipeline stages); the first is the served build. Each fits TMEM (2 BN + 96 stages <= 512) and SMEM.
ARMS: Tuple[Tuple[int, int], ...] = ((128, 2), (112, 3), (96, 3))
#: Per arm: (us per k-step, us per CTA fixed), GB300 (fitted on the 8,192- and
#: 1,024-row cells).
COST: Dict[Tuple[int, int], Tuple[float, float]] = {
    (128, 2): (0.776, 11.2),
    (112, 3): (0.659, 5.6),
    (96, 3): (0.585, 6.0),
}
#: The lever takes calls of at least this many rows (the labs' measured range starts at 1,024; below 2,048 the served
#: arm is the fastest or within the noise).
MIN_ROWS = 2048
#: The GPU the costs were measured on.
SM = 103
#: The served build's token tile (``bf16x3_router_gemm``: min(max(next_pow2(rows), 8), 128) = 128 above 128 rows).
SERVED_BN = 128
K_TILES = HIDDEN // 64
#: The device's SM count, read once when the lever installs (``set_sms``): a call adds no device-property query.
SMS = None


def set_sms(sms: int) -> None:
    global SMS
    SMS = int(sms)


def served_split(rows: int, sms: int) -> int:
    """``bf16x3_router_gemm``'s split-K count at ``rows`` (its 128-row tile): min(K tiles, max(4, SMs // base CTAs))."""
    base = math.ceil(EXPERTS / 128) * math.ceil(rows / SERVED_BN)
    return min(K_TILES, max(MIN_SPLIT_K, sms // base))


def predicted_us(arm: Tuple[int, int], rows: int, sms: int) -> float:
    bn, _ = arm
    c, f = COST[arm]
    split = served_split(rows, sms)
    ctas = math.ceil(EXPERTS / 128) * math.ceil(rows / bn) * split
    return math.ceil(ctas / sms) * (math.ceil(K_TILES / split) * c + f)


def pick(rows: int, sms: int) -> Tuple[int, int]:
    """The arm ``COST`` predicts fastest at ``rows`` (ties: the earlier arm, i.e. the served one first)."""
    return min(ARMS, key=lambda arm: (predicted_us(arm, rows, sms), ARMS.index(arm)))


@lru_cache(maxsize=None)
def compiled(bn: int, stages: int):
    """The image kernel class built at token tile ``bn`` and ``stages`` stages (the served build at (128, 2))."""
    from tensorrt_llm._torch.cute_dsl_kernels.blackwell import bf16x3_router_gemm as R

    if (bn, stages) == (SERVED_BN, 2):
        return R.Sm100BF16x3RouterGemm.compile(SERVED_BN, HIDDEN)

    class _Tiles(R.Sm100BF16x3RouterGemm):
        def __init__(self) -> None:
            super().__init__(bn)
            self.num_stages = stages

    cute = R.cute
    n, m, s = cute.sym_int(), cute.sym_int(), cute.sym_int()
    x = cute.runtime.make_fake_compact_tensor(
        R.BFloat16, (n, HIDDEN), stride_order=(1, 0), assumed_align=16
    )
    w = cute.runtime.make_fake_compact_tensor(
        R.Float32, (m, HIDDEN), stride_order=(1, 0), assumed_align=16
    )
    out = cute.runtime.make_fake_compact_tensor(
        R.Float32, (s, n, m), stride_order=(2, 1, 0), assumed_align=4
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(_Tiles(), x, w, out, R.Int32(1), stream, options="--enable-tvm-ffi")


class RouterBf16x3Tiles(OpWrapper):
    """``router_bf16x3_large`` (same arguments, same bits) with the CTA tiling chosen per call at ``MIN_ROWS`` and
    above.

    Fusion boundary: the pre-FFN norm producing ``x`` is before; the split-K sum and the top-8 routing are after (both
    unchanged).
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = tuple(
        Cell(why=f"a {rows}-token context step ({note})", spec=dict(rows=rows))
        for rows, note in (
            (2047, "below the band: router_bf16x3_large itself"),
            (2048, "the band's first row count"),
            (3072, "lab cell"),
            (4096, "lab cell"),
            (4608, "between lab cells"),
            (5120, "lab cell"),
            (6144, "lab cell"),
            (7168, "lab cell"),
            (7311, "the nsys window's mean rank tokens"),
            (8000, "the eager 8,000-token step"),
            (8192, "the full step"),
        )
    )

    note = """
    Bitwise router_bf16x3_large (the reference of its test is that op itself): the same CuTe kernel class at another
    token tile / stage count, the same split-K partition, reduction and scale. The FP64 contract is the large op's.
    """

    def __call__(
        self, hidden_states: torch.Tensor, weight: torch.Tensor, scale: float
    ) -> torch.Tensor:
        rows = hidden_states.shape[0]
        if rows < MIN_ROWS:
            return router_bf16x3_large(hidden_states, weight, scale)
        from tensorrt_llm._torch.cute_dsl_kernels.blackwell.bf16x3_router_gemm import (
            splitk_reduce_triton,
        )

        sms = SMS
        if sms is None:  # not installed through the lever (tests): read once, then cached
            set_sms(torch.cuda.get_device_properties(hidden_states.device).multi_processor_count)
            sms = SMS
        split = served_split(rows, sms)
        partials = hidden_states.new_empty(split, rows, EXPERTS, dtype=torch.float32)
        compiled(*pick(rows, sms))(hidden_states, weight, partials, split)
        out = hidden_states.new_empty(rows, EXPERTS, dtype=torch.float32)
        splitk_reduce_triton(
            partials, out
        )  # split >= MIN_SPLIT_K > 1: the served path always reduces
        return out * scale

    def partials(
        self, hidden_states: torch.Tensor, weight: torch.Tensor, tiled: bool
    ) -> torch.Tensor:
        """The GEMM's FP32 split-K partials ``[split, T, 256]`` (before the reduce and the scale) at the served split:
        the arm ``pick`` names when ``tiled`` (``router_tiles`` installed) and rows >= ``MIN_ROWS``, else the served
        (128, 2) build -- the same build ``bf16x3_router_gemm`` runs (the image class's cached compile). For the ctx
        lever ``router_tail_ctx``, which sums them itself."""
        rows = hidden_states.shape[0]
        sms = SMS
        if sms is None:
            set_sms(torch.cuda.get_device_properties(hidden_states.device).multi_processor_count)
            sms = SMS
        split = served_split(rows, sms)
        arm = pick(rows, sms) if (tiled and rows >= MIN_ROWS) else (SERVED_BN, 2)
        out = hidden_states.new_empty(split, rows, EXPERTS, dtype=torch.float32)
        compiled(*arm)(hidden_states, weight, out, split)
        return out

    def reference(
        self, hidden_states: torch.Tensor, weight: torch.Tensor, scale: float
    ) -> torch.Tensor:
        return router_bf16x3_large.reference(hidden_states, weight, scale)

    def is_valid(self, hidden_states: torch.Tensor, weight: torch.Tensor, scale: float) -> None:
        router_bf16x3_large.is_valid(hidden_states, weight, scale)


router_bf16x3_tiles = RouterBf16x3Tiles()
