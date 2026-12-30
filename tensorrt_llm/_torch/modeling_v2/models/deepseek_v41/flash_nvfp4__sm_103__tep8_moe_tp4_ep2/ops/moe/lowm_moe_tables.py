# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode-sized routed experts of the tep8 target on SM107: the CuTe DSL FC1/FC2 pair on tile-8 routing tables, bit
for bit the TRTLLM-Gen runner's tile-8 cubins on another schedule; rows stay unfinalized."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

TILE = 8  # the runner's token tile whose cubins the pair reproduces
MAX_ROWS = 8  # the route launch's routing tables (`ROUTING_TABLES_MAX_TOKENS`)
# Fewest rows the pair serves: at one row (no drafts) the runner's cubins are faster
MIN_ROWS = 2
_MMA_K = 128  # the SM107 2x-K NVFP4 MMA of the `..._m128x8x128_..._sm107a` cubins
_FC1 = dict(tile_k=512, num_stages=5, ctas_per_sm=1)
# Decode FC1 schedule of the TP16 fold over 4 ranks, and the SMs it leaves to the side streams.
_FC1_TP16 = dict(num_stages=7, release_kt=5, last_wave_pdl=False)
_FC1_TP16_SIZE, _FC1_TP16_RESERVE_SMS = 4, 100
_FC2_CUBIN_TILE_K = 256  # the qualified K128 FC2 cubin's tile K (`t128x8x256`)
_FC2 = dict(
    skip_tail=True, batch_b_scales=True, wide_prefetch=-1, bounded_epilogue=True, num_stages=4
)


def _max_tiles(rows: int, top_k: int, experts: int) -> int:
    """The runner's `getMaxNumCtasInBatchDim` at tile 8: one CTA per used expert, plus one per further full tile."""
    picks = rows * top_k
    filled = min(experts, picks)
    return filled + (picks - filled) // TILE


def lowm_lamport_buffer(top_k: int, experts: int, hidden: int, device) -> torch.Tensor:
    """All-0xFFFFFFFF bf16 Lamport FC2 buffer `[rows, hidden]` for the most FC2 rows of a `MAX_ROWS` call."""
    rows = _max_tiles(MAX_ROWS, top_k, experts) * TILE
    return torch.full((rows, hidden), -1, dtype=torch.int16, device=device).view(torch.bfloat16)


@dataclass
class _Fold:
    """What the folded FC1 reads and writes (`moe_lowm_fc1(route_fold=...)`): router scores `sc`, ordered keys `hi`,
    the split's (rank, size), the tile-8 outputs and `flag` (int32 [2]: the writer's and the router's generation)."""

    hi: torch.Tensor
    sc: torch.Tensor
    tables: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor
    flag: torch.Tensor
    rows: int
    rank: int
    rsf: float
    size: int


_FOLD_SIZES = (2, 4)  # the fold's dynamic split sizes (a compile-time constant of the FC1 build)
_FOLD_EXPERTS, _FOLD_TOP_K = 384, 6


def lowm_fold_rows(sms: int, top_k: int, experts: int, inter: int, size: Optional[int]) -> int:
    """The most rows a folded call takes (0: none), fixed at load: one FC1 unit per CTA and the last CTA the writer, on
    `sms` SMs less the 28 the FC1 leaves to the side streams on 192 SMs or more."""
    if size not in _FOLD_SIZES or experts != _FOLD_EXPERTS or top_k != _FOLD_TOP_K:
        return 0
    grid = sms - (28 if sms >= 192 else 0)
    m_tiles = 2 * inter // 128
    rows = 0
    for n in range(1, MAX_ROWS + 1):
        if -(-min(n * top_k, experts) // size) * m_tiles <= grid - 1:
            rows = n
    return rows


def lowm_moe_serves(sm: int, hidden: int, inter: int, experts: int) -> bool:
    """Whether the pair computes this layer's expert geometry (setup-free; shapes and the device only): SM107 with the
    CuTe DSL, gated FC1 weights `[E, 2I, H/2]` and FC2 weights `[E, H, I/2]` the two kernels take."""
    if sm != 107 or not IS_CUTLASS_DSL_AVAILABLE:
        return False
    from tensorrt_llm._torch.kernels.blackwell.moe_lowm_fc1 import supports as fc1_supports
    from tensorrt_llm._torch.kernels.blackwell.moe_lowm_fc2_k128 import supports as fc2_supports

    return (
        experts > 0
        and fc1_supports((experts, 2 * inter, hidden // 2), _FC1["tile_k"])
        and fc2_supports((experts, hidden, inter // 2), _FC2_CUBIN_TILE_K)
    )


def _pair(
    hidden_states, hidden_states_scale, gemm1_weights, gemm1_weights_scale, gemm1_clamp_limit, gemm2_weights,
    gemm2_weights_scale, output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar, top_k, routing_tables,
    routing_max_ctas, fold, weights, lamport_out, fc2_reserve_sms,
) -> List[torch.Tensor]:  # fmt: skip
    """FC1 on `moe_lowm_fc1` then FC2 on `moe_lowm_fc2_k128` on the tile-8 tables (`fold`: routing in the FC1 prologue);
    with `lamport_out` the FC2 rows are the head of that buffer."""
    from tensorrt_llm._torch.kernels.blackwell.moe_lowm_fc1 import TILE_M, moe_lowm_fc1, num_sms
    from tensorrt_llm._torch.kernels.blackwell.moe_lowm_fc2_k128 import moe_lowm_fc2

    n = hidden_states.shape[0]
    t = routing_tables[0]
    p2t, batch, limit, nct = t[1], t[2], t[3], t[4, 0:1]
    tiles = _max_tiles(n, top_k, gemm1_weights.shape[0])
    if routing_max_ctas > 0:
        tiles = min(tiles, routing_max_ctas)
    batch, limit = batch[:tiles], limit[:tiles]
    cap = tiles * TILE
    inter, hidden = gemm1_weights.shape[1] // 2, gemm2_weights.shape[1]
    dev = hidden_states.device
    h = torch.empty((cap, inter // 2), dtype=torch.uint8, device=dev)
    h_sf = torch.empty((cap * inter // 16,), dtype=torch.uint8, device=dev)
    if lamport_out is None:
        out = torch.empty((cap, hidden), dtype=torch.bfloat16, device=dev)
    else:
        out = lamport_out[:cap]
    fc1 = _FC1
    if fold is not None and fold.size == _FC1_TP16_SIZE:
        # one FC1 unit per CTA and an idle writer CTA bound the reserve
        units = tiles * (gemm1_weights.shape[1] // TILE_M)
        reserve = min(_FC1_TP16_RESERVE_SMS, num_sms(dev) - units - 1)
        fc1 = dict(_FC1, **_FC1_TP16, reserve_sms=reserve)
    moe_lowm_fc1(
        hidden_states.view(torch.uint8),
        hidden_states_scale.view(torch.uint8).reshape(n, -1),
        p2t,
        gemm1_weights.view(torch.uint8),
        gemm1_weights_scale.view(torch.uint8),
        output1_scale_gate_scalar,
        output1_scale_scalar,
        gemm1_clamp_limit,
        batch,
        limit,
        nct,
        h,
        h_sf,
        mma_k=_MMA_K,
        route_fold=fold,
        **fc1,
    )
    moe_lowm_fc2(
        h,
        h_sf,
        gemm2_weights.view(torch.uint8),
        gemm2_weights_scale.view(torch.uint8),
        output2_scale_scalar,
        batch,
        limit,
        nct.view(-1),
        out,
        cubin_k_tile=_FC2_CUBIN_TILE_K,
        mma_k=_MMA_K,
        fold_flag=None if fold is None else fold.flag,
        reserve_sms=fc2_reserve_sms,
        **_FC2,
    )
    if weights is None:  # the runner's FC1-only call on tables returns unwritten expert weights
        weights = torch.empty((n, top_k), dtype=torch.bfloat16, device=dev)
    return [out, weights, torch.empty((0, TILE), dtype=torch.int32, device=dev)]


class Nvfp4LowmMoeTables(OpWrapper):
    """`[rows [cap, H] bf16, expert weights placeholder [n, k], permutation [0, 8] int32]`: the runner's unfinalized
    outputs on tile-8 tables (`fp4_moe_runner_tables`, `do_finalize=False`), rows at `table_permutation`."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="TP16 LL decode: six rows (k5), dynamic EP rank 2 of 4, 384 held experts at MoE TP4",
            spec=dict(n=6, dynamic=(2, 4)),
        ),
        Cell(why="TP16 LL decode, dynamic EP rank 0 of 4", spec=dict(n=6, dynamic=(0, 4))),
        Cell(why="one row (no drafts), dynamic EP rank 3 of 4", spec=dict(n=1, dynamic=(3, 4))),
        Cell(
            why="eight rows: the tables' limit, dynamic EP rank 1 of 4",
            spec=dict(n=8, dynamic=(1, 4)),
        ),
        Cell(
            why="tep8 LL decode: six rows, dynamic EP rank 1 of 2", spec=dict(n=6, dynamic=(1, 2))
        ),
        Cell(why="six rows on a static window of 96 of 384 experts", spec=dict(n=6, dynamic=None)),
        Cell(
            why="TP16 LL decode into the Lamport FC2 buffer, 30 SMs left to the boundary polling it",
            spec=dict(n=6, dynamic=(3, 4), lamport=True, reserve=30),
        ),
    )
    note = "Bit for bit the runner's tile-8 cubins of the qualified K128 FC2 tactic; the test gates every such tactic."

    def __call__(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm1_clamp_limit,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        output1_scale_scalar: torch.Tensor,
        output1_scale_gate_scalar: torch.Tensor,
        output2_scale_scalar: torch.Tensor,
        top_k: int,
        routing_tables: torch.Tensor,
        routing_max_ctas: int,
        lamport_out: Optional[torch.Tensor] = None,
        fc2_reserve_sms: int = 0,
    ) -> List[torch.Tensor]:
        return _pair(
            hidden_states, hidden_states_scale, gemm1_weights, gemm1_weights_scale, gemm1_clamp_limit,
            gemm2_weights, gemm2_weights_scale, output1_scale_scalar, output1_scale_gate_scalar,
            output2_scale_scalar, top_k, routing_tables, routing_max_ctas, None, None, lamport_out, fc2_reserve_sms,
        )  # fmt: skip

    def reference(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm1_clamp_limit,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        output1_scale_scalar: torch.Tensor,
        output1_scale_gate_scalar: torch.Tensor,
        output2_scale_scalar: torch.Tensor,
        top_k: int,
        routing_tables: torch.Tensor,
        routing_max_ctas: int,
        lamport_out: Optional[torch.Tensor] = None,
        fc2_reserve_sms: int = 0,
    ) -> List[torch.Tensor]:
        raise NotImplementedError(
            "the test compares bit for bit with the runner's tile-8 cubins of every qualified K128 FC2 tactic on the "
            "same tables (`fp4_moe_runner_tables`), whose entry test holds the plain-torch reference"
        )

    def is_valid(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm1_clamp_limit,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        output1_scale_scalar: torch.Tensor,
        output1_scale_gate_scalar: torch.Tensor,
        output2_scale_scalar: torch.Tensor,
        top_k: int,
        routing_tables: torch.Tensor,
        routing_max_ctas: int,
        lamport_out: Optional[torch.Tensor] = None,
        fc2_reserve_sms: int = 0,
    ) -> None:
        n = hidden_states.shape[0]
        experts, m2, half_h = gemm1_weights.shape
        assert 0 < n <= MAX_ROWS, "the routing tables hold at most 8 rows"
        assert hidden_states.shape[1] == half_h and hidden_states.is_contiguous()
        assert hidden_states_scale.numel() >= n * 2 * half_h // 16, (
            "linear [n, H / 16] activation scales"
        )
        assert gemm2_weights.shape == (experts, 2 * half_h, m2 // 4), (
            "FC2 operand of the same experts"
        )
        assert (
            routing_tables.dtype == torch.int32
            and routing_tables.dim() == 3
            and routing_tables.shape[:2] == (1, 5)
            and routing_tables.shape[2] >= n * top_k
        ), "the tile-8 tables of this call (one tile)"
        for s in (output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar):
            assert s.dtype == torch.float32 and s.shape == (experts,) and s.is_contiguous()
        if gemm1_clamp_limit is not None:
            assert gemm1_clamp_limit.dtype == torch.float32 and gemm1_clamp_limit.is_contiguous()
        assert routing_max_ctas >= 0
        if lamport_out is not None:
            assert (
                lamport_out.dtype == torch.bfloat16
                and lamport_out.is_contiguous()
                and lamport_out.shape[1] == 2 * half_h
                and lamport_out.shape[0] >= _max_tiles(n, top_k, experts) * TILE
            ), "a Lamport FC2 buffer that holds every FC2 row of the call (`lowm_lamport_buffer`)"
        assert fc2_reserve_sms >= 0


def lowm_moe_prime(
    gemm1_weights: torch.Tensor,
    gemm1_weights_scale: torch.Tensor,
    gemm1_clamp_limit,
    gemm2_weights: torch.Tensor,
    gemm2_weights_scale: torch.Tensor,
    output1_scale_scalar: torch.Tensor,
    output1_scale_gate_scalar: torch.Tensor,
    output2_scale_scalar: torch.Tensor,
    top_k: int,
) -> None:
    """Compile and launch the pair once at load on tables that assign no CTA (no work), so a CUDA-graph capture finds
    the kernels compiled (their launchers refuse to compile under capture). One build serves 1..8 rows."""
    dev = gemm1_weights.device
    hidden = gemm2_weights.shape[1]
    x = torch.zeros((1, hidden // 2), dtype=torch.uint8, device=dev)
    x_sf = torch.zeros((hidden // 16,), dtype=torch.uint8, device=dev)
    tables = torch.zeros((1, 5, 64), dtype=torch.int32, device=dev)
    nvfp4_lowm_moe_tables(
        x, x_sf, gemm1_weights, gemm1_weights_scale, gemm1_clamp_limit, gemm2_weights, gemm2_weights_scale,
        output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar, top_k, tables, 1,
    )  # fmt: skip


class Dsv4RouterKeys(OpWrapper):
    """`(logits, scores, keys)` [n, E] of bf16 rows `x` `[n <= 8, 5120]` and the gate `weight` in the engine's low-M
    summation order: scores `sqrt(softplus(logit))`, keys the ordered bits of `score + bias`; `gen` gets +1."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(why="LL decode: six rows, the 384-expert gate", spec=dict(n=6)),
        Cell(why="one row", spec=dict(n=1)),
        Cell(why="eight rows: the kernel's row limit", spec=dict(n=8)),
    )
    note = "The logits are fp32 sums in a fixed order (within 1e-5 relative of a float64 product)."

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, gen: torch.Tensor
    ) -> tuple:
        from tensorrt_llm._torch.kernels.blackwell.router_keys_sm107 import router_keys
        from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL

        return router_keys(x, weight, bias, gen, pdl=TRTLLM_ENABLE_PDL)

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, gen: torch.Tensor
    ) -> tuple:
        """float64 logits rounded to fp32, `sqrt(softplus)` in float64 (softplus = the logit past 20), and the
        selection key of the reference's score (fp32) + bias."""
        logits = (x.double() @ weight.double().t()).float()
        ld = logits.double()
        sp = torch.where(ld > 20.0, ld, torch.nn.functional.softplus(ld))
        scores = sp.sqrt().float()
        bits = (scores + bias).view(torch.int32)
        keys = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
        return logits, scores, keys

    def is_valid(
        self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, gen: torch.Tensor
    ) -> None:
        from tensorrt_llm._torch.kernels.blackwell.router_keys_sm107 import router_keys_fits

        assert router_keys_fits(x, weight), (
            "bf16 [1..8, 5120] rows, a [E % 8 == 0, 5120] gate, 32-byte aligned"
        )
        assert (
            bias.dtype == torch.float32 and bias.is_contiguous() and bias.numel() == weight.shape[0]
        )
        assert gen.dtype == torch.int32 and gen.numel() >= 1


class Nvfp4LowmMoeFolded(OpWrapper):
    """`Nvfp4LowmMoeTables` with the routing folded into the FC1's prologue (no route launch): FC1 CTAs derive their
    table entries from the router keys; the idle last CTA writes tables, ids and weights, then releases `flag`."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="TP16 LL decode: six rows, dynamic EP rank 2 of 4", spec=dict(n=6, size=4, rank=2)
        ),
        Cell(why="one row, dynamic EP rank 0 of 4", spec=dict(n=1, size=4, rank=0)),
        Cell(why="eight rows, dynamic EP rank 3 of 4", spec=dict(n=8, size=4, rank=3)),
        Cell(
            why="tep8 LL decode: six rows, dynamic EP rank 1 of 2", spec=dict(n=6, size=2, rank=1)
        ),
        Cell(
            why="TP16 LL decode into the Lamport FC2 buffer, 30 SMs left to the boundary polling it",
            spec=dict(n=6, size=4, rank=2, lamport=True, reserve=30),
        ),
    )
    note = "The ids, weights, table entries and FC2 rows are the route launch + pair's bits (the test gates them)."

    def __call__(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm1_clamp_limit,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        output1_scale_scalar: torch.Tensor,
        output1_scale_gate_scalar: torch.Tensor,
        output2_scale_scalar: torch.Tensor,
        top_k: int,
        routing_tables: torch.Tensor,
        routing_max_ctas: int,
        scores: torch.Tensor,
        keys: torch.Tensor,
        rank: int,
        size: int,
        routed_scaling_factor: float,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        flag: torch.Tensor,
        lamport_out: Optional[torch.Tensor] = None,
        fc2_reserve_sms: int = 0,
    ) -> List[torch.Tensor]:
        n = hidden_states.shape[0]
        fold = _Fold(
            keys,
            scores,
            routing_tables,
            topk_ids,
            topk_weights,
            flag,
            n,
            rank,
            routed_scaling_factor,
            size,
        )
        return _pair(
            hidden_states, hidden_states_scale, gemm1_weights, gemm1_weights_scale, gemm1_clamp_limit,
            gemm2_weights, gemm2_weights_scale, output1_scale_scalar, output1_scale_gate_scalar,
            output2_scale_scalar, top_k, routing_tables, routing_max_ctas, fold, topk_weights, lamport_out,
            fc2_reserve_sms,
        )  # fmt: skip

    def reference(self, *args, **kwargs) -> List[torch.Tensor]:
        raise NotImplementedError(
            "the test compares bit for bit with the route launch (`dsv4_route_tables` on the router keys' logits) "
            "followed by `nvfp4_lowm_moe_tables`, both entries with references of their own"
        )

    def is_valid(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        gemm1_weights: torch.Tensor,
        gemm1_weights_scale: torch.Tensor,
        gemm1_clamp_limit,
        gemm2_weights: torch.Tensor,
        gemm2_weights_scale: torch.Tensor,
        output1_scale_scalar: torch.Tensor,
        output1_scale_gate_scalar: torch.Tensor,
        output2_scale_scalar: torch.Tensor,
        top_k: int,
        routing_tables: torch.Tensor,
        routing_max_ctas: int,
        scores: torch.Tensor,
        keys: torch.Tensor,
        rank: int,
        size: int,
        routed_scaling_factor: float,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        flag: torch.Tensor,
        lamport_out: Optional[torch.Tensor] = None,
        fc2_reserve_sms: int = 0,
    ) -> None:
        n = hidden_states.shape[0]
        nvfp4_lowm_moe_tables.is_valid(
            hidden_states, hidden_states_scale, gemm1_weights, gemm1_weights_scale, gemm1_clamp_limit,
            gemm2_weights, gemm2_weights_scale, output1_scale_scalar, output1_scale_gate_scalar,
            output2_scale_scalar, top_k, routing_tables, routing_max_ctas, lamport_out, fc2_reserve_sms,
        )  # fmt: skip
        experts = gemm1_weights.shape[0]
        assert experts == _FOLD_EXPERTS and top_k == _FOLD_TOP_K, (
            "the fold routes 384 experts at top-6"
        )
        assert size in _FOLD_SIZES and 0 <= rank < size
        assert scores.shape == keys.shape == (n, experts) and keys.dtype == torch.int32
        assert (
            topk_ids.shape == topk_weights.shape == (n, top_k)
            and topk_weights.dtype == torch.bfloat16
        )
        assert flag.dtype == torch.int32 and flag.numel() == 2
        sms = torch.cuda.get_device_properties(hidden_states.device).multi_processor_count
        assert routing_max_ctas > 0 and n <= lowm_fold_rows(
            sms, top_k, experts, gemm1_weights.shape[1] // 2, size
        ), "one FC1 unit per CTA and an idle writer CTA (the fold's grid contract)"


nvfp4_lowm_moe_tables = Nvfp4LowmMoeTables()
nvfp4_lowm_moe_folded = Nvfp4LowmMoeFolded()
dsv4_router_keys = Dsv4RouterKeys()
