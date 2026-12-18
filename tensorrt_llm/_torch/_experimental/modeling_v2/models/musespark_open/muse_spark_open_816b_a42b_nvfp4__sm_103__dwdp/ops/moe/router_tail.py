# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode router's tail in one launch: split-K sum x metap scale, top-8 routing, BF16 scales.

What the flat chain runs after the router GEMM today, on the side stream, at 9..512 rows with the gen
levers ``router_fused_sum`` and ``route_fused`` (nsys, 192 rows: three kernels, ~8.5 us from
the GEMM's end to the last one's end, every microsecond of it on the dispatch's critical path):

1. ``_router_gemm_sum_kernel`` (the TEP target's ``ops/moe/router_gemm``): the GEMM's FP32 split-K
   partials ``[S, T, 256]`` summed as a ``tl.sum`` over a ``[next_pow2(S), BLOCK]`` tile per program,
   times the metap scale, stored as the FP32 logits;
2. the routing: above 128 rows the built-in ``_full_routing_kernel`` in its Torch-order mode
   (``route_fused``; one program per row, ``num_warps=4`` below 512 rows), at 1..128 rows this target's
   ``fast_route`` (pick order);
3. the MoE scheduler's cast of the FP32 routing weights to the expert runner's BF16 (``fast_route``
   stores BF16 itself).

This kernel is one program per row (``num_warps=4``): for each of the row's ``256 / BLOCK`` logit blocks
it loads the same ``[next_pow2(S), BLOCK]`` tile shape from the same address expression and reduces it
with the same ``tl.sum(axis=0)`` then ``* scale`` as (1), so each logit is the same FP32 tree; it stores
the row's logits (``logits``, the same values the sum kernel stores), waits for the CTA
(``tl.debug_barrier``: the row's own global stores visible to every thread of the program), reloads them
and runs (2)'s body verbatim -- the Torch-order body above 128 rows, ``fast_route``'s pick-order body at
1..128 -- with the weights stored as BF16 (Triton's FP32 -> BF16 conversion rounds to nearest even, as
``.to(torch.bfloat16)`` does). Every expression, tile shape and ``num_warps`` of (1) and (2) is kept, so
the bits are those of the three-kernel chain (the lab checks them bit for bit; ``fast_route``'s tree is
layout-free by construction).

Two launch-time variants keep the bits and cut the latency (both on by default, ``HOIST`` / ``PICK``):
``HOIST`` loads the row's four sum tiles (the 129..256-row band, 4 blocks of 64) before the first store, so
the four L2 round trips overlap (a load cannot pass a store to a pointer Triton cannot prove disjoint);
``PICK`` takes the Torch-order selection by 8 exact max-picks instead of two 256-key bitonic sorts: the
descending sort's first 8 keys are the 8 picks (keys are unique), the Torch order is the 8 ids keyed
``id + (score above the 8th pick's ? 0 : 256)`` and sorted (above = the keys' high words compare greater:
an order-preserving image of the biased score), and the weights' ``[8]`` tensor is gathered through
``tl.arange(0, 8)`` exactly as there, so its ``tl.sum`` runs on the same layout (the same tree).

Bitwise the served chain on every layer (CUDA graph over 62 layers of cold inputs); HOIST and PICK make the
tail shorter than the plain fusion does.

PDL: the bias, a constant parameter, is loaded before ``griddepcontrol.wait``; the partials after it. No
early trigger (dependents launch at completion), as ``fast_route``.

Served by the gen lever ``router_tail`` (``gen_levers.install_router_tail``; ``moe.Dep8MoE._d8_route``) in the band
where the served chain is exactly (1)-(3). The GEMM is the TEP ``router_gemm``'s, unchanged (``router_route`` below runs
it, then this kernel). (Measured: the same GEMM at fewer K splits does not run beside the pool GEMM any
faster -- prologue 36.9 us at the served 38 splits, 38.3 at 19, 40.5 at 12 -- and gives wrong logits at <= 8 splits.)
"""

from __future__ import annotations

import importlib
import os
from typing import Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

EXPERTS = 256
TOP_K = 8
#: Above this many rows the served routing is the Torch-order ``_full_routing_kernel`` (``route_fused``);
#: at 1..FAST_MAX_ROWS rows it is ``fast_route`` (pick order).
FAST_MAX_ROWS = 128
#: The TEP router GEMM's band (``router_gemm.MIN_ROWS`` .. ``MAX_ROWS``).
MIN_ROWS = 9
MAX_ROWS = 512
#: ``_router_gemm_sum_kernel``'s tile: partials per program (splits padded to a power of two x logits).
SUM_TILE = 4096

TEP_ROUTER_GEMM = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_103__tep.ops.moe.router_gemm"
)


def _tep():
    return importlib.import_module(TEP_ROUTER_GEMM)


@triton.jit
def _pick(keys):
    top = tl.max(keys, axis=0)
    return tl.where(keys == top, tl.zeros_like(keys), keys), 255 - (top & 0xFFFFFFFF).to(tl.int32)


@triton.jit
def _pick_key(keys):
    # _pick, also returning the picked key (its high word is the order-preserving image of the biased score).
    top = tl.max(keys, axis=0)
    return (
        tl.where(keys == top, tl.zeros_like(keys), keys),
        255 - (top & 0xFFFFFFFF).to(tl.int32),
        top >> 32,
    )


@triton.jit
def _of8(slot, a0, a1, a2, a3, a4, a5, a6, a7):
    # The [8] tensor (a0..a7) in slot order.
    return tl.where(
        slot < 4,
        tl.where(slot < 2, tl.where(slot == 0, a0, a1), tl.where(slot == 2, a2, a3)),
        tl.where(slot < 6, tl.where(slot == 4, a4, a5), tl.where(slot == 6, a6, a7)),
    )


@triton.jit
def _block_sum(
    partials,
    logits,
    scale,
    size,
    row,
    block: tl.constexpr,
    split,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    EXPERTS: tl.constexpr,
):
    offsets = row * EXPERTS + block * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(
        partials + split[:, None] * size + offsets[None, :],
        mask=(split[:, None] < SPLITS) & (offsets[None, :] < size),
        other=0.0,
    )
    return offsets, values


@triton.jit
def _router_tail_kernel(
    partials,
    logits,
    bias,
    selected,
    weights,
    scale,
    size,
    eps,
    SPLITS: tl.constexpr,
    SPLITS_POW2: tl.constexpr,
    BLOCK: tl.constexpr,
    EXPERTS: tl.constexpr,
    TORCH_ORDER: tl.constexpr,
    USE_PDL: tl.constexpr,
    HOIST: tl.constexpr,
    PICK: tl.constexpr,
):
    tl.static_assert(EXPERTS == 256)
    row = tl.program_id(0)
    expert = tl.arange(0, EXPERTS)
    b = tl.load(bias + expert)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    # (1) _router_gemm_sum_kernel, one of its programs per logit block of this row: the same tile, the same
    # tl.sum(axis=0) tree, then * scale. HOIST (4 blocks): the four tiles are loaded before the first store.
    split = tl.arange(0, SPLITS_POW2)
    if HOIST and EXPERTS // BLOCK == 4:
        o0, v0 = _block_sum(partials, logits, scale, size, row, 0, split, SPLITS, BLOCK, EXPERTS)
        o1, v1 = _block_sum(partials, logits, scale, size, row, 1, split, SPLITS, BLOCK, EXPERTS)
        o2, v2 = _block_sum(partials, logits, scale, size, row, 2, split, SPLITS, BLOCK, EXPERTS)
        o3, v3 = _block_sum(partials, logits, scale, size, row, 3, split, SPLITS, BLOCK, EXPERTS)
        tl.store(logits + o0, tl.sum(v0, axis=0) * scale, mask=o0 < size)
        tl.store(logits + o1, tl.sum(v1, axis=0) * scale, mask=o1 < size)
        tl.store(logits + o2, tl.sum(v2, axis=0) * scale, mask=o2 < size)
        tl.store(logits + o3, tl.sum(v3, axis=0) * scale, mask=o3 < size)
    else:
        for block in tl.static_range(EXPERTS // BLOCK):
            offsets, values = _block_sum(
                partials, logits, scale, size, row, block, split, SPLITS, BLOCK, EXPERTS
            )
            tl.store(logits + offsets, tl.sum(values, axis=0) * scale, mask=offsets < size)
    tl.debug_barrier()
    # (2) the routing of the row, on the logits just stored.
    scores = tl.sigmoid(tl.load(logits + row * EXPERTS + expert))
    ranked = scores + b
    ranked = tl.where(ranked == 0.0, 0.0, ranked)
    bits = ranked.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000).to(tl.uint32)
    keys = (ordered.to(tl.uint64) << 32) | (255 - expert).to(tl.uint64)
    if TORCH_ORDER and not PICK:
        # _full_routing_kernel, TORCH_ORDER=True, verbatim.
        sorted_keys = tl.sort(keys, descending=True)
        ids = 255 - (sorted_keys & 0xFFFFFFFF).to(tl.int32)
        ranked_picked = tl.gather(ranked, ids, axis=0)
        threshold = tl.sum(tl.where(expert == 7, ranked_picked, 0.0), axis=0)
        gather_order = tl.where(
            expert < 8, ids + tl.where(ranked_picked > threshold, 0, 256), 512 + ids
        )
        ids = tl.sort(gather_order, descending=False) % 256
        slots = tl.arange(0, 8)
        selected_ids = tl.gather(ids, slots, axis=0)
        picked = tl.gather(scores, selected_ids, axis=0)
        normalized = tl.div_rn(picked, tl.sum(picked, axis=0) + eps)
        tl.store(selected + row * 8 + slots, selected_ids)
        tl.store(weights + row * 8 + slots, normalized.to(tl.bfloat16))
    elif TORCH_ORDER:
        # The same selection and order without the two 256-key sorts. The descending sort's first 8 keys are
        # 8 exact max-picks (keys are unique). The Torch order puts the picks whose biased score exceeds the
        # 8th pick's first, then the ties, each by ascending id: the key id + (above ? 0 : 256) sorted over 8;
        # "above" compares the keys' high words (an order-preserving image of the score, -0 folded to +0
        # above). The weights' [8] tensor is gathered through tl.arange(0, 8) exactly as there, so its tl.sum
        # runs on the same layout (the same tree).
        keys, e0, h0 = _pick_key(keys)
        keys, e1, h1 = _pick_key(keys)
        keys, e2, h2 = _pick_key(keys)
        keys, e3, h3 = _pick_key(keys)
        keys, e4, h4 = _pick_key(keys)
        keys, e5, h5 = _pick_key(keys)
        keys, e6, h6 = _pick_key(keys)
        keys, e7, h7 = _pick_key(keys)
        slots = tl.arange(0, 8)
        ids8 = _of8(slots, e0, e1, e2, e3, e4, e5, e6, e7)
        high8 = _of8(slots, h0, h1, h2, h3, h4, h5, h6, h7)
        order8 = tl.sort(ids8 + tl.where(high8 > h7, 0, 256), descending=False) % 256
        selected_ids = tl.gather(order8, slots, axis=0)
        picked = tl.gather(scores, selected_ids, axis=0)
        normalized = tl.div_rn(picked, tl.sum(picked, axis=0) + eps)
        tl.store(selected + row * 8 + slots, selected_ids)
        tl.store(weights + row * 8 + slots, normalized.to(tl.bfloat16))
    else:
        # fast_route's pick-order body, verbatim (its 8-term tree is built from 2-term sums).
        keys, e0 = _pick(keys)
        keys, e1 = _pick(keys)
        keys, e2 = _pick(keys)
        keys, e3 = _pick(keys)
        keys, e4 = _pick(keys)
        keys, e5 = _pick(keys)
        keys, e6 = _pick(keys)
        keys, e7 = _pick(keys)
        slot = tl.arange(0, 8)
        ids = _of8(slot, e0, e1, e2, e3, e4, e5, e6, e7)
        picked = tl.gather(scores, ids, axis=0)
        pairs = tl.sum(tl.reshape(picked, (4, 2)), axis=1)
        halves = tl.sum(tl.reshape(pairs, (2, 2)), axis=0)
        denominator = tl.sum(halves, axis=0) + eps
        tl.store(selected + row * 8 + slot, ids)
        tl.store(weights + row * 8 + slot, tl.div_rn(picked, denominator).to(tl.bfloat16))


#: Kernel variants the op launches: HOIST the four sum tiles' loads; PICK the Torch-order
#: selection by 8 max-picks instead of two 256-key sorts. Both are bitwise the served chain (62-layer check + test).
HOIST = True
PICK = True
#: ``MUSESPARK_OPEN_DEP8_ROUTER_TAIL_CUDA=1`` (default off; read at import): the Torch-order tail of a call of
#: ``CUDA_SPLITS`` K splits (129..256 rows: the served ``[64, 64]`` sum tile) runs
#: ``_router_tail/router_tail.cu`` instead of ``_router_tail_kernel``: the served kernel's float operations one for one
#: (its PTX's split-K tree, sigmoid, weight sum tree, division and BF16 cast), the top 8 by an exact threshold-and-rank
#: selection instead of 8 block-wide maxima. The same logits, ids and BF16 weights bit for bit (test + lab).
CUDA_ENV = "MUSESPARK_OPEN_DEP8_ROUTER_TAIL_CUDA"
CUDA = os.environ.get(CUDA_ENV, "0") == "1"
CUDA_SPLITS = (33, 64)
#: The device the CUDA tail's bits were checked on against the served kernel's (GB300, Triton 3.8); elsewhere the
#: served kernel runs.
CUDA_CAPABILITY = (10, 3)
_CAPABILITY = {}


def cuda_takes(torch_order: bool, split_count: int, device: torch.device) -> bool:
    """Whether the CUDA tail reproduces this call: Torch order on the ``[64, 64]`` sum tile (33..64 splits) on a
    GB300."""
    if not (torch_order and CUDA_SPLITS[0] <= split_count <= CUDA_SPLITS[1]):
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    capability = _CAPABILITY.get(index)
    if capability is None:
        capability = _CAPABILITY[index] = tuple(torch.cuda.get_device_capability(index))
    return capability == CUDA_CAPABILITY


def cuda_library():
    """The CUDA tail's library, built and bound once per process (``_router_tail.library``)."""
    from ._router_tail.library import library

    return library()


def tile(split_count: int) -> Tuple[int, int]:
    """``(SPLITS_POW2, BLOCK)`` of ``_router_gemm_sum_kernel`` for ``split_count`` splits."""
    p2 = triton.next_power_of_2(split_count)
    return p2, SUM_TILE // p2


class RouterTail(OpWrapper):
    """``(ids [T, 8] int32, weights [T, 8] bf16, logits [T, 256] fp32)`` from the router GEMM's FP32 split-K
    partials ``[S, T, 256]``: logits = split-K sum x ``scale``; top-8 of ``sigmoid(logits) + bias`` (ties to
    the lowest id); weights = the picked unbiased scores over their sum plus ``eps``. ``torch_order``: the
    k order and sum tree of the Torch-order routing (the served band above 128 rows), else pick order
    (``fast_route``, 1..128 rows).

    Fusion boundary: the router GEMM writing the partials is before; the dispatch reading ids and weights
    after.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="24 requests per rank x 8 verify rows (a decode step)", spec=dict(rows=192)),
        Cell(
            why="31 requests per rank x 8 verify rows (the max-batch decode step)",
            spec=dict(rows=248),
        ),
        Cell(
            why="the Torch-order band's first row count (2 GEMM row tiles, 38 splits)",
            spec=dict(rows=129),
        ),
        Cell(why="40 requests per rank (3 GEMM row tiles, 25 splits)", spec=dict(rows=320)),
        Cell(
            why="64 requests per rank (the band's top, 19 splits; the built-in routes it at num_warps=1)",
            spec=dict(rows=512),
        ),
        Cell(why="pick order, 16 requests per rank (76 splits)", spec=dict(rows=128)),
        Cell(
            why="exact ties at the top-8 boundary and signed zeros", spec=dict(rows=192, ties=True)
        ),
    )

    note = """
    Bitwise the served three-kernel tail (``_router_gemm_sum_kernel``; ``_full_routing_kernel``
    TORCH_ORDER=True with ``num_warps=4`` above 128 rows, ``fast_route`` at 1..128; the cast to BF16):
    logits, ids and BF16 weights compared bit for bit by the test. The Torch-order
    normalization sum is a ``tl.sum`` over an ``[8]`` tensor whose tree follows the layout of
    ``num_warps=4``: this kernel keeps ``num_warps=4``. Above 511 rows the built-in launches the routing
    with ``num_warps=1``; the band stops at 512 (the test covers 512: the TEP router's top).
    """

    def __call__(
        self,
        partials: torch.Tensor,
        scale: float,
        bias: torch.Tensor,
        eps: float,
        torch_order: bool,
        pdl: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        split_count, rows, experts = partials.shape
        logits = torch.empty((rows, experts), device=partials.device, dtype=torch.float32)
        selected = torch.empty((rows, TOP_K), device=partials.device, dtype=torch.int32)
        weights = torch.empty((rows, TOP_K), device=partials.device, dtype=torch.bfloat16)
        if rows == 0:
            return selected, weights, logits
        if CUDA and cuda_takes(torch_order, split_count, partials.device):
            lib = cuda_library()
            rc = lib.lib.dep8_router_tail_t64(
                partials.data_ptr(),
                logits.data_ptr(),
                bias.data_ptr(),
                selected.data_ptr(),
                weights.data_ptr(),
                scale,
                rows,
                split_count,
                eps,
                1 if pdl else 0,
                torch.cuda.current_stream(partials.device).cuda_stream,
            )
            if rc:
                raise RuntimeError(f"router_tail (CUDA): launch failed ({rc}): {lib.error()}")
            return selected, weights, logits
        p2, block = tile(split_count)
        _router_tail_kernel[(rows,)](
            partials,
            logits,
            bias,
            selected,
            weights,
            scale,
            rows * experts,
            eps,
            SPLITS=split_count,
            SPLITS_POW2=p2,
            BLOCK=block,
            EXPERTS=EXPERTS,
            TORCH_ORDER=torch_order,
            USE_PDL=pdl,
            HOIST=HOIST,
            PICK=PICK,
            num_warps=4,
            launch_pdl=pdl,
        )
        return selected, weights, logits

    def reference(
        self,
        partials: torch.Tensor,
        scale: float,
        bias: torch.Tensor,
        eps: float,
        torch_order: bool,
        pdl: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Plain torch: the partials summed in float64 (rounded to FP32 once, then x scale in FP32); the
        biased top-8 by (rank descending, id ascending); ``torch_order``: the 8 ids reordered as the
        Torch-order routing does (above-threshold ids ascending, then threshold ties ascending); weights
        summed in float64 and rounded to BF16 once. ``pdl`` is ignored."""
        logits = partials.double().sum(0).float() * torch.tensor(
            scale, dtype=torch.float32, device=partials.device
        )
        scores = torch.sigmoid(logits)
        ranked = scores + bias.float()
        ranked = torch.where(ranked == 0.0, torch.zeros_like(ranked), ranked)
        order = torch.sort(ranked, dim=1, descending=True, stable=True).indices
        top = order[:, :TOP_K]
        if torch_order:
            picked_rank = ranked.gather(1, top)
            above = picked_rank > picked_rank[:, TOP_K - 1 : TOP_K]
            key = torch.where(above, top, top + 256)
            top = top.gather(1, torch.sort(key, dim=1).indices)
        picked = scores.gather(1, top).double()
        w = picked / (picked.sum(1, keepdim=True) + eps)
        return top.to(torch.int32), w.to(torch.bfloat16), logits

    def is_valid(
        self,
        partials: torch.Tensor,
        scale: float,
        bias: torch.Tensor,
        eps: float,
        torch_order: bool,
        pdl: bool,
    ) -> None:
        """Dense FP32 ``[S, T, 256]`` partials and FP32 ``[256]`` bias; the Torch-order body is the served
        one at 129..512 rows (``num_warps=4``), the pick-order body at 1..128."""
        if partials.dtype != torch.float32 or partials.ndim != 3 or partials.shape[2] != EXPERTS:
            raise ValueError(f"router_tail takes FP32 [S, T, {EXPERTS}] partials")
        if not partials.is_contiguous() or not bias.is_contiguous():
            raise ValueError("router_tail reads dense partials and bias")
        if bias.dtype != torch.float32 or tuple(bias.shape) != (EXPERTS,):
            raise ValueError(f"router_tail takes an FP32 [{EXPERTS}] expert bias")
        rows = partials.shape[1]
        if torch_order and not FAST_MAX_ROWS < rows <= MAX_ROWS:
            raise ValueError(
                f"the Torch-order band is {FAST_MAX_ROWS + 1}..{MAX_ROWS} rows, got {rows}"
            )
        if not torch_order and rows > FAST_MAX_ROWS:
            raise ValueError(f"the pick-order band is 1..{FAST_MAX_ROWS} rows, got {rows}")


router_tail = RouterTail()

#: gen lever ``router_staged``: the router GEMM calls of two 128-row tiles (``tep.splits`` K splits; at most the
#: staged kernel's ``W_SLOTS`` K tiles per CTA) run ``ops/moe/router_gemm_staged`` -- the served GEMM with its
#: partial tile written through shared memory, the same partials bit for bit -- in the build
#: ``(epilogue, weight loads before the dependency wait)`` the leader serves by default.
STAGED_MIN_ROWS = 129
STAGED_MAX_ROWS = 256
STAGED_BUILD = ("bulk", True)
#: The staged kernel's weight-prologue slots (``router_gemm_staged.W_SLOTS``; its test checks the two agree): a CTA
#: must own at most this many 64-wide K tiles.
STAGED_MAX_K_TILES = 4


def staged_takes(rows: int, split_count: int) -> bool:
    """Whether ``router_staged`` takes a router call of ``rows`` rows at ``split_count`` K splits."""
    k_tiles = _tep().HIDDEN // 64
    return (
        STAGED_MIN_ROWS <= rows <= STAGED_MAX_ROWS
        and -(-k_tiles // split_count) <= STAGED_MAX_K_TILES
    )


def _staged_gemm(tile: int):
    """The staged GEMM of ``STAGED_BUILD`` for row tile ``tile`` (compiled once per tile; the CuTe module is imported
    here, so the target imports without a GPU)."""
    from . import router_gemm_staged as _staged

    epi_mode, prologue = STAGED_BUILD
    return _staged.Sm100BF16x3RouterGemmStaged.compile(tile, _tep().HIDDEN, epi_mode, prologue)


def router_route(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    scale: float,
    bias: torch.Tensor,
    eps: float,
    pdl: bool,
    staged: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The TEP router GEMM (``router_gemm``'s CuTe BF16x3 GEMM at its split count), then ``router_tail``: the
    flat chain's router + routing + scale cast at 9..512 rows in two launches. Returns ``(ids, weights, logits)``.
    ``staged`` (gen lever ``router_staged``): in ``staged_takes``' band the GEMM is the staged build, the same
    partials bit for bit."""
    tep = _tep()
    rows = hidden_states.shape[0]
    split_count = tep.splits(rows, tep._sms_of(hidden_states.device.index))
    partials = torch.empty(
        (split_count, rows, EXPERTS), device=hidden_states.device, dtype=torch.float32
    )
    tile = tep.row_tile(rows)
    if staged and staged_takes(rows, split_count):
        gemm = _staged_gemm(tile)
        logger.info_once(
            f"[musespark_open] dep8 gen lever router_staged: first staged router GEMM call ({rows} "
            f"rows, {split_count} K "
            f"splits, build {STAGED_BUILD[0]}{' + weight prologue' if STAGED_BUILD[1] else ''})",
            key="dep8_router_staged_first",
        )
    else:
        gemm = tep._gemm(tile)
    gemm(hidden_states, weight, partials, split_count)
    return router_tail(partials, scale, bias, eps, rows > FAST_MAX_ROWS, pdl)
