# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402, E501
"""Per-step expert placement for ring-buddy replicated experts (``replicated_experts``).

Under expert parallelism over ``RANKS`` ranks (``RING_SIZES``: 8 ranks of 32-expert
blocks at tep8, 4 ranks of 64-expert blocks at tep4), block ``b`` (global experts
``[BLOCK*b, BLOCK*(b+1))``) lives on rank ``b``. With ring-buddy replication
rank ``b + 1`` (mod ``RANKS``) holds a second copy of block ``b``, so every
selected expert can run on its owner or on the owner's successor. This entry
decides, from the routing of one step, which of the two runs each expert and
rewrites the step's top-k ids into the id space of one rank's stacked expert
tensor ``[own block | predecessor's block]``:

* an expert this rank runs from its own block       -> local index ``i``
* an expert this rank runs for its predecessor      -> ``BLOCK + i``
* anything else                                     -> an id in
  ``[2*BLOCK, EXPERTS)``, i.e. outside the local window of a
  ``local_expert_offset=0, local_num_experts=2*BLOCK`` expert call.

The decision depends only on the set of selected experts, which every rank
computes identically, so every rank derives the same placement and the
``(token, slot)`` pairs are partitioned across ranks: each is executed by
exactly one rank.

Placement: let ``load[b]`` be the number of distinct selected experts in block
``b`` and ``x[b]`` how many of them move to rank ``b + 1``; rank ``r`` then runs
``load[r] - x[r] + x[r-1]`` experts. A target maximum ``T`` is feasible exactly
when every arc of ``n + 1`` consecutive ranks (``n < RANKS``) can absorb the
load of its first ``n`` blocks, ``sum <= (n + 1) * T``, and the whole ring
holds ``D <= RANKS * T`` (the cut conditions of the ring flow). The kernel
takes the smallest such ``T`` and the pointwise smallest flow,
``x[r] = max(0, max_n(sum of the n blocks ending at r) - n * T))``, which every
feasible flow dominates. Within a block the ``x[b]`` present experts with the
highest local index move.

The kernel is one program that sits on the decode step's MoE critical path
when the main stream is the longer branch, so it is kept to ``[slots, RANKS]``
work: the census is one presence word per block, as wide as the block (32 bits
at tep8, 64 bits at tep4), an OR-reduction of ``1 << i`` over the slots of that
block, which also counts a repeated expert once; a block's load is the word's
population count, and an expert's rank within its block is the population count
of the bits above its own.

With ``balance=False`` and ``static_from`` at the block size every expert stays on
its owner. Those ids address a one-window call as well: the rank's own block
alone (``local_num_experts = BLOCK``), the owner-only window
``ring_buddy.install(windows=1)`` gives ``persistent_experts`` and
``bf16_routed_experts`` without replication.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, OpWrapper

#: Model geometry: 256 experts over the 8 expert-parallel ranks of tep8 (the
#: defaults), or over the 4 of tep4 (``ranks=4``).
EXPERTS = 256
RANKS = 8
BLOCK = EXPERTS // RANKS
TOP_K = 8
#: The ring sizes the kernel serves: expert-parallel ranks -> experts per block.
RING_SIZES = {8: EXPERTS // 8, 4: EXPERTS // 4, 16: EXPERTS // 16}
#: 16 ranks of 16-expert blocks (16-bit presence words in the uint32 lanes); the same ring flow, count / tile rule and
#: prerouted tables over the 32-expert two-window stack. 8 / 4 unchanged.


#: The ``tep8_ring_buddy_pdl`` lever (``configure(rb_pdl=True)``): the 8-rank ring's
#: table-writing call (``meta_tile``, the TEP8 decode prologue's) launches as a PDL dependent of
#: the routing kernel before it: the kernel's first statement is ``griddepcontrol.wait`` (nothing
#: of its producer's is read before it), so its launch and prologue overlap the routing kernel's
#: tail instead of following it (the traced top-8 -> ring buddy gap is 0.7 us). Launch timing
#: only: values unchanged.
_RB_PDL = False
#: The ``tep8_ring_buddy_pdl`` lever's TRIGGER (``configure(rb_trigger=True)``): under ``_RB_PDL`` the
#: table-writing program releases its dependent (the expert call's FC1, a PDL launch whose kernels wait
#: for their prerequisite grid before reading the tables) right after its own dependency wait instead of
#: at its exit, so FC1's launch and prologue overlap the placement. FC1's wait still returns only once
#: this program completed: launch timing only, values unchanged. Off: the trigger at exit.
_RB_TRIGGER = False
#: The ``tep8_router_push`` lever's ``RB_CUDA`` (``configure(cuda_tables=True)``): the 8-rank balanced
#: two-window calls with tables (``meta_tile``; the count rule or ``tep8_tile_placement``'s) of at most
#: 128 rows run ``ring_buddy_cuda.rb_tables`` (one 1024-thread CUDA CTA, PDL) instead of this module's
#: Triton program: the same ids, BF16 weights, stats and CTA tables; an expert's rows in token order.
#: nsys (rank 0): the Triton program ends 3.4 / 4.1 / 3.9 / 4.3 us after the router push
#: at bs8 / 9 / 12 / 16 and FC1 waits for it.
_CUDA_TABLES = False
#: The ``tep8_ring_buddy_pdl`` lever's PAD (``configure(pad_spread=True)``): the Triton program's tabled
#: calls also write every expert's last tile's padding rows (``PAD_SPREAD``). FC1 gathers every row of a
#: tile, padding rows too, and never reads their results; left as the buffer held them (a fresh
#: ``torch.empty`` per call) they name arbitrary or identical rows. Off: left unwritten.
_PAD_SPREAD = False
#: ``MUSESPARK_OPEN_TEP16_ASSIGN_CUDA=1`` (or ``configure_cuda16(True)``): the 16-rank
#: balanced two-window calls with tables (count or tile rule) of at most 2048 slots (256 rows) run
#: ``ring_buddy_cuda16.rb16_tables`` (one CUDA CTA, PDL; the ``prerouted_p2t_spread_pad`` fill and the TRIGGER
#: included) instead of the Triton program: the same ids, BF16 weights, stats, CTA tables and padded p2t rows; an
#: expert's rows in token order. Off by default; 8 / 4 rings unchanged.
_CUDA16_TABLES = (
    __import__("os").environ.get("MUSESPARK_OPEN_TEP16_ASSIGN_CUDA", "0").strip() == "1"
)


def configure_cuda16(on: bool) -> None:
    """Arm (or disarm) ``rb16_tables`` for the 16-rank table-writing calls (``_CUDA16_TABLES``)."""
    global _CUDA16_TABLES
    _CUDA16_TABLES = bool(on)


#: The ``prerouted_p2t_spread_pad`` lever (``configure(p2t_spread_pad=True)``): the table-writing program
#: also writes the padded rows of every expert's last tile in ``p2t`` (permuted row -> token): padded
#: permuted row ``q`` names token ``q % tokens``, in range and distinct within the tile. Off: those rows
#: keep whatever the buffer held (the prerouted expert op allows any value there, and its FC1 still
#: gathers them). Stale padding that names one token for many rows makes FC1's gather a hot spot: one
#: rank's FC1 runs measurably longer than the others' and the decode step slows; with the fill every rank
#: is even. Valid rows, ``e2p``, every other table,
#: the ids and the BF16 weights are unchanged, and the padded rows' FC1 / FC2 outputs are never read (the
#: finalize reads ``e2p`` rows): bitwise. The CUDA program (``_CUDA_TABLES``) does not write them, so
#: ``configure`` refuses the two together (``levers`` refuses the knob with ``tep8_router_push__RB_CUDA=1``).
#: The first table-writing call with the fill logs ``P2T_SPREAD_ARMED_LINE`` once per process (the in-server
#: guard counts it on every rank).
_P2T_SPREAD = False
P2T_SPREAD_ARMED_LINE = "M_P2T_SPREAD_PAD_ARMED"
_P2T_SPREAD_ARMED = [False]
#: The ``tep8_ring_buddy_wide_meta`` lever (``configure(wide_meta_min_rows=R)``): a
#: balanced 8-rank table-writing call of at least R rows (and more than 256 slots) runs
#: ``_ring_buddy_assign_wide_meta_kernel``: the placement's census and movers per expert ([EXPERTS] work) instead of the
#: ``[SLOTS, RANKS]`` presence matrix and per-slot mover reductions, then this program's own table statements (and the
#: ``prerouted_p2t_spread_pad`` fill). Local ids, BF16 weights, stats, nnc / tnp / c2b / c2m and each expert's set of
#: rows are the same integer function of the ids as the narrow program's; only an expert's row order (CTA atomics)
#: may differ, which no expert output depends on. 0 (default): off. Not with ``cuda_tables`` (the CUDA table program
#: takes those calls first): ``configure`` refuses the two together and ``levers`` refuses the knob with
#: ``tep8_router_push__RB_CUDA=1``.
_WIDE_META_MIN_ROWS = 0
WIDE_META_ROWS_RANGE = (33, 512)
#: The first wide-META call logs ``WIDE_META_ARMED_LINE`` once per process (the in-server guard counts it on every rank).
WIDE_META_ARMED_LINE = "M_RB_WIDE_META_ARMED"
_WIDE_META_ARMED = [False]
#: (fusion SPARSE-FIN sf_v1) the wide-META table program also writes ``meta["srcmask"]`` (int32 per row: bit p when rank p
#: runs one of the row's slots), the sparse finalize's source mask; the placement it already computes, identical on every
#: rank. On when the sparse finalize is (MUSESPARK_OPEN_TEP8_FINALIZE_SPARSE on / shadow).
import os as _os

_SRCMASK = _os.environ.get("MUSESPARK_OPEN_TEP8_FINALIZE_SPARSE", "off").strip() in ("on", "shadow")
#: ``MUSESPARK_OPEN_LOWJUMP_DA_MODE`` = W8 | W16 | W32 | M8 | M16 (default off) and ``__MIN_ROWS`` (default 257): the
#: dense assign of the BF16 layers' no-table calls (see ``__call__``).
_DA_MODE = _os.environ.get("MUSESPARK_OPEN_LOWJUMP_DA_MODE", "").strip().upper()
if _DA_MODE and _DA_MODE not in ("W8", "W16", "W32", "M8", "M16"):
    raise ValueError(
        f"MUSESPARK_OPEN_LOWJUMP_DA_MODE is one of W8/W16/W32/M8/M16, got {_DA_MODE!r}"
    )
_DA_MIN_ROWS = int(_os.environ.get("MUSESPARK_OPEN_LOWJUMP_DA_MODE__MIN_ROWS", "257"))
DA_ARMED_LINE = "LOWJUMP_DENSE_ASSIGN_ARMED"
_DA_ARMED = [False]


def block_of(ranks: int) -> int:
    """Experts per block on a ring of ``ranks``.

    Raises:
        ValueError: for a ring size not in ``RING_SIZES``.
    """
    if ranks == 8:
        return RING_SIZES[8]
    elif ranks == 4:
        return RING_SIZES[4]
    elif ranks == 16:
        return RING_SIZES[16]
    raise ValueError(f"ring_buddy_assign serves rings of {sorted(RING_SIZES)} ranks, got {ranks}")


#: Largest ``M * TOP_K`` one program handles: 128 decode rows (sixteen requests' K = 7 verify
#: steps), so ring-buddy balance also places the 33..64-row TEP8 steps under the
#: ``tep8_ring_buddy_wide`` lever (``ring_buddy.configure(tep8_max_rows=64)``, a 512-slot tile)
#: and, with its MAX_ROWS raised to 128, the 65..128-row ones (a 1024-slot tile); the kernel is
#: the same [SLOTS, RANKS] program at every tile, and smaller calls keep their tile. (The GB300
#: port, ``sm_103__tep8``, serves 128 rows on this program: device gate kernel == reference.)
MAX_SLOTS = 4096
#: ``MAX_SLOTS`` was 1024 (128 rows); 2048 lets the same program place the 129..256-row TEP8 steps
#: (17..32 requests) when ``tep8_ring_buddy_wide``'s MAX_ROWS is raised past 128 (a 2048-slot tile). The
#: CUDA tables program (``ring_buddy_cuda``, one 1024-thread CTA) keeps its own 1024-slot bound.
#: 4096: the 257..512-row steps (33..64 requests) on a 4096-slot tile; a call's tile is
#: next_power_of_2(slots), so smaller calls keep theirs.
CUDA_MAX_SLOTS = 1024

#: The half window (``half_window_experts``, tep4): a block's upper half starts at this
#: local index, and the stack ``[own block | the predecessor's upper half]`` holds
#: this many local experts.
HALF_FROM = 32
HALF_SPAN = 96


#: Warps of the one program at every slot tile. The kernel is a chain of small
#: reductions, so more warps shorten each step's per-thread serial work more
#: than they add cross-warp exchanges up to four.
NUM_WARPS = 4

#: The ``prerouted_experts`` lever at TP8: a call with ``meta_tile`` also writes the routing
#: tables TRTLLM-gen's expert op reads for the two-window ``[own block | predecessor's block]``
#: call (``local_expert_offset=0``, ``local_num_experts=2*BLOCK``): expanded->permuted (``e2p``,
#: -1 where the slot is not this rank's), permuted->token (``p2t``), every CTA's expert and row
#: limit (``c2b`` / ``c2m``), the CTA count (``nnc``) and the padded row count (``tnp``), for
#: ``meta_tile``-token tiles. An expert's rows are ordered by token (the routing kernel orders
#: them by arrival); a row's top-k ids are distinct, so a 64-bit presence word per row gives
#: every expert's count and every slot's position. ``ring_buddy``
#: (``ring_buddy.configure(tep8_prerouted=True)``) then runs FC1 / FC2 on these tables without
#: the routing kernel.
META_FIELDS = ("e2p", "p2t", "c2b", "c2m", "nnc", "tnp")
#: Warps of the program when it also writes the tables (microbenchmark, cold chain at 64 / 48 /
#: 32 / 16 rows: 8 warps -3.09 / -2.86 / -2.54 / -1.73 us against the routing-kernel chain,
#: 4 warps -2.43 / -2.48 / -2.83 / -1.63).
_META_WARPS = 8
#: Warps of the table-writing program on its 1024-slot tile (65..128 rows; ``configure``'s
#: ``wide_warps``, the ``tep8_ring_buddy_wide`` lever's WIDE_WARPS). Default ``_META_WARPS`` (8),
#: the program served before. nsys (rank 0): the ring buddy ends 3.1-3.2 us after
#: the router push at 56..64 rows (512-slot tile) and 4.0-4.3 us at 72 / 96 / 128 rows (the
#: 1024-slot tile: 576 slots at bs9 are padded to it), on the router path's critical chain (FC1
#: starts when it ends). At 1024 slots 8 warps hold 4 slots a thread in every [SLOTS]- and
#: [SLOTS, RANKS]-shaped step. The placement is integer arithmetic on the step's ids, so the warp
#: count changes no id, table size or weight; only the order of an expert's rows inside its tiles
#: (``pos``: CTA-scope atomics, arrival order, as with any warp count) may differ, which the
#: row-independent expert GEMMs do not see.
_WIDE_WARPS = 8
#: The warp counts ``wide_warps`` accepts, and the tile from which it applies.
WIDE_WARPS_CHOICES = (4, 8, 16, 32)
WIDE_WARPS_FROM_SLOTS = 1024


#: The ``tep8_tile_placement`` lever (``configure(tile_placement=True, tile_min_rows=...)``):
#: places the TEP8 prerouted calls (``meta_tile``, balanced, two windows) of at least
#: ``tile_min_rows`` rows (default 33: bs5-8; the lever serves 41: bs6-8) by expert cost instead
#: of expert count. An expert's cost is ``A + B * (tiles - 1)`` (tiles of ``meta_tile`` tokens;
#: ``_TILE_COST`` = ``(A, B)`` in 0.1 us, 20 and 11: FP4 FC1 + FC2 stream an expert in ~2.0 us
#: and add ~1.1 us per extra tile). The ring flow is the count rule's on those costs; block ``b``
#: then moves its present experts in descending local index while the moved cost stays short of
#: its outflow, the last one only if it lands closer. Every rank derives the same placement
#: (integer arithmetic on the same ids), so each slot still runs on exactly one rank; only which
#: experts move changes, so it is accuracy-equivalent to the count rule, not bitwise (per-rank
#: finalize partials). Off: the count rule. ``tile_max_rows`` (the lever's MAX_ROWS, default 64:
#: the band it was measured on) bounds it from above: a prerouted call of more rows (65..128 under
#: ``prerouted_experts``' TEP8_MAX_ROWS, 16-token tiles) keeps the count rule unless it is raised.
#: ``tile_cost`` (the lever's COST_A / COST_B) sets ``_TILE_COST`` per deployment: (20, 11) are
#: GB300's costs; on sm107 the FP4 FC1 + FC2 of a bs8 (64-row) layer take ~39 us for ~28 experts a
#: rank (~1.4 us an expert, mostly one tile), and the finalize transport still waits 2.5-2.7 us a
#: layer at bs4-8 on the slowest rank's experts (8-rank nsys at bs12/16: the rank with the latest
#: FC2 end is the one with the longest FC1 + FC2 in 93 % of layers), so the sm107 costs are an A/B.
_TILE_PLACEMENT = False
#: ``MUSESPARK_OPEN_TEP8_TILE_FAST``: the narrow program's tile rule takes its per-expert token counts
#: from CTA-scope atomics on an [EXPERTS] scratch instead of the 2E-bin ``tl.histogram``: the same integer counts, so the same
#: placement and tables (bitwise). 0 (default): the histogram. 2: also a leaner exact count-rule comparison (see TILEF 2).
import os as _os_tf

_TILE_FAST = int(_os_tf.environ.get("MUSESPARK_OPEN_TEP8_TILE_FAST", "0").strip() or 0)
_TILE_MIN_ROWS = 33
_TILE_MAX_ROWS = 64
_TILE_COST = (20, 11)
#: The bounds ``configure`` accepts for ``tile_cost`` (0.1 us; the kernel adds them in int32 over
#: at most 64 local experts).
TILE_COST_A_RANGE = (1, 255)
TILE_COST_B_RANGE = (0, 255)
#: The tile placement on the two BF16 expert layers (``configure(bf16_tile_cost=(A, B), bf16_tile=...)``,
#: the lever's BF16_COST_A / BF16_COST_B / BF16_TILE): their stacked call has no prerouted tables (the
#: routing kernel builds its own at the BF16 op's tile, 8 tokens at 65..128 rows on sm107), so the rule
#: runs on the call's ids alone with these costs and tile, in the lever's MIN_ROWS..MAX_ROWS band.
#: A = 0 (default): the BF16 layers keep the count rule. 8-rank nsys (bs12 / bs16):
#: FC1 + FC2 of a BF16 layer 161 / 188 us, max - median over the ranks 20 / 23 us (3.1 / 3.7 on the
#: NVFP4 layers); a census-routing model fits ~80-85 + ~25-30 x (tiles - 1) (0.1 us) there.
_BF16_TILE_COST = (0, 0)
_BF16_TILE = 8
BF16_TILE_CHOICES = (8, 16, 32, 64)


def configure(
    *,
    rb_pdl: bool = False,
    rb_trigger: bool = False,
    tile_placement: bool = False,
    tile_min_rows: int = 33,
    tile_max_rows: int = 64,
    tile_cost: Tuple[int, int] = (20, 11),
    wide_warps: int = 8,
    cuda_tables: bool = False,
    bf16_tile_cost: Tuple[int, int] = (0, 0),
    bf16_tile: int = 8,
    pad_spread: bool = False,
    p2t_spread_pad: bool = False,
    wide_meta_min_rows: int = 0,
) -> None:
    """Set the settings this module reads when it launches the placement kernel.

    ``lever_settings.apply`` sets them from the model's plan before any install; the defaults
    are the stock path.

    Args:
        rb_pdl: the ``tep8_ring_buddy_pdl`` lever: the 8-rank ring's table-writing call
            launches as a PDL dependent of the routing kernel (``_RB_PDL``).
        tile_placement: the ``tep8_tile_placement`` lever: TEP8 prerouted calls of
            ``tile_min_rows``..``tile_max_rows`` rows place experts by tile cost
            (``_TILE_PLACEMENT``).
        tile_min_rows: the fewest rows a call places by tile cost (``_TILE_MIN_ROWS``).
        tile_max_rows: the most rows a call places by tile cost (``_TILE_MAX_ROWS``).
        tile_cost: ``(A, B)`` in 0.1 us: an expert's placement cost ``A + B * (tiles - 1)``
            (``_TILE_COST``; (20, 11) by default, GB300's).
        wide_warps: warps of the table-writing program on the ``WIDE_WARPS_FROM_SLOTS``-slot
            tile (``_WIDE_WARPS``; one of ``WIDE_WARPS_CHOICES``, 8 by default).
        cuda_tables: the ``tep8_router_push`` lever's ``RB_CUDA``: the 8-rank balanced two-window
            table-writing calls run ``ring_buddy_cuda``'s CUDA program (``_CUDA_TABLES``).
        bf16_tile_cost: ``(A, B)`` in 0.1 us for the BF16 layers' calls (``bf16=True``) in the
            ``tile_min_rows``..``tile_max_rows`` band while ``tile_placement`` is on
            (``_BF16_TILE_COST``); A = 0 (default) keeps their count rule.
        bf16_tile: the token tile those costs count in (``_BF16_TILE``; one of
            ``BF16_TILE_CHOICES``, 8 by default).
        pad_spread: the ``tep8_ring_buddy_pdl`` lever's PAD: the Triton program's tabled calls
            write their padding rows as position % rows (``_PAD_SPREAD``).
        p2t_spread_pad: the ``prerouted_p2t_spread_pad`` lever: the table-writing program fills
            the padded rows of every expert's last tile in ``p2t`` (``_P2T_SPREAD``); not with
            ``cuda_tables``.
        wide_meta_min_rows: the ``tep8_ring_buddy_wide_meta`` lever: balanced 8-rank table-writing
            calls of at least this many rows run the per-expert program (``_WIDE_META_MIN_ROWS``;
            0 = off, else in ``WIDE_META_ROWS_RANGE``); not with ``cuda_tables``.

    Raises:
        ValueError: if ``tile_cost`` is not two integers in ``TILE_COST_A_RANGE`` /
            ``TILE_COST_B_RANGE``, ``bf16_tile_cost`` not two integers in 0..255, ``bf16_tile``
            not one of ``BF16_TILE_CHOICES``, ``wide_warps`` not one of
            ``WIDE_WARPS_CHOICES``, or ``p2t_spread_pad`` with ``cuda_tables`` (nothing is set).
    """
    global \
        _RB_PDL, \
        _RB_TRIGGER, \
        _TILE_PLACEMENT, \
        _TILE_MIN_ROWS, \
        _TILE_MAX_ROWS, \
        _TILE_COST, \
        _WIDE_WARPS
    global _CUDA_TABLES, _PAD_SPREAD
    global _BF16_TILE_COST, _BF16_TILE
    global _P2T_SPREAD, _WIDE_META_MIN_ROWS
    if int(wide_warps) not in WIDE_WARPS_CHOICES:
        raise ValueError(f"wide_warps is one of {WIDE_WARPS_CHOICES}, got {wide_warps!r}")
    if int(wide_meta_min_rows) and not (
        WIDE_META_ROWS_RANGE[0] <= int(wide_meta_min_rows) <= WIDE_META_ROWS_RANGE[1]
    ):
        raise ValueError(
            f"wide_meta_min_rows is 0 or in {WIDE_META_ROWS_RANGE[0]}..{WIDE_META_ROWS_RANGE[1]}, "
            f"got {wide_meta_min_rows!r}"
        )
    if int(wide_meta_min_rows) and cuda_tables:
        raise ValueError(
            "wide_meta_min_rows with cuda_tables: the CUDA table program takes the table-writing calls"
        )
    if p2t_spread_pad and cuda_tables:
        raise ValueError(
            "p2t_spread_pad with cuda_tables: the CUDA table program leaves the padded p2t rows "
            "unwritten"
        )
    bf16_cost = tuple(int(c) for c in bf16_tile_cost)
    if (
        len(bf16_cost) != 2
        or not 0 <= bf16_cost[0] <= TILE_COST_A_RANGE[1]
        or not 0 <= bf16_cost[1] <= TILE_COST_B_RANGE[1]
    ):
        raise ValueError(
            f"bf16_tile_cost is (A, B) with A in 0..{TILE_COST_A_RANGE[1]} (0: off) and B in "
            f"0..{TILE_COST_B_RANGE[1]} (0.1 us), got {bf16_tile_cost!r}"
        )
    if int(bf16_tile) not in BF16_TILE_CHOICES:
        raise ValueError(f"bf16_tile is one of {BF16_TILE_CHOICES}, got {bf16_tile!r}")
    # A = 0 is off whatever B: one stored value for off
    if bf16_cost[0] == 0:
        bf16_cost = (0, 0)
    cost = tuple(int(c) for c in tile_cost)
    if (
        len(cost) != 2
        or not TILE_COST_A_RANGE[0] <= cost[0] <= TILE_COST_A_RANGE[1]
        or not TILE_COST_B_RANGE[0] <= cost[1] <= TILE_COST_B_RANGE[1]
    ):
        raise ValueError(
            f"tile_cost is (A, B) with A in {TILE_COST_A_RANGE[0]}..{TILE_COST_A_RANGE[1]} and B in "
            f"{TILE_COST_B_RANGE[0]}..{TILE_COST_B_RANGE[1]} (0.1 us), got {tile_cost!r}"
        )
    _TILE_COST = cost
    _WIDE_WARPS = int(wide_warps)
    _RB_PDL = bool(rb_pdl)
    _RB_TRIGGER = bool(rb_trigger)
    _CUDA_TABLES = bool(cuda_tables)
    _PAD_SPREAD = bool(pad_spread)
    _TILE_PLACEMENT = bool(tile_placement)
    _TILE_MIN_ROWS = int(tile_min_rows)
    _TILE_MAX_ROWS = int(tile_max_rows)
    _BF16_TILE_COST = bf16_cost
    _BF16_TILE = int(bf16_tile)
    _P2T_SPREAD = bool(p2t_spread_pad)
    _WIDE_META_MIN_ROWS = int(wide_meta_min_rows)
    if _WIDE_META_MIN_ROWS:
        try:
            from tensorrt_llm.logger import logger as _logger

            _logger.info(
                "[musespark_open] tep8_ring_buddy_wide_meta: balanced 8-rank table-writing calls of "
                f"{_WIDE_META_MIN_ROWS}+ rows run the per-expert placement program"
            )
        except Exception:  # noqa: BLE001 - logging only
            pass
    if _P2T_SPREAD:
        try:
            from tensorrt_llm.logger import logger as _logger

            _logger.info(
                "[musespark_open] prerouted_p2t_spread_pad: the ring-buddy table writer fills the "
                "padded rows of every expert's last tile in p2t with token (row % tokens)"
            )
        except Exception:  # noqa: BLE001 - logging only
            pass
    if _TILE_PLACEMENT:
        try:
            from tensorrt_llm.logger import logger as _logger

            _logger.info(
                f"[musespark_open] tep8_tile_placement: prerouted calls of {_TILE_MIN_ROWS}.."
                f"{_TILE_MAX_ROWS} rows place experts by cost {_TILE_COST[0]} + {_TILE_COST[1]} "
                "x (tiles - 1) (0.1 us) on the two-window ring"
                + (
                    f"; the BF16 layers' calls by {_BF16_TILE_COST[0]} + {_BF16_TILE_COST[1]} x "
                    f"({_BF16_TILE}-token tiles - 1)"
                    if _BF16_TILE_COST[0]
                    else ""
                )
            )
        except Exception:  # noqa: BLE001 - logging only
            pass
    if _WIDE_WARPS != _META_WARPS:
        try:
            from tensorrt_llm.logger import logger as _logger

            _logger.info(
                f"[musespark_open] ring_buddy_assign: the {WIDE_WARPS_FROM_SLOTS}-slot table-writing "
                f"program (65..128 rows) runs {_WIDE_WARPS} warps ({_META_WARPS} below)"
            )
        except Exception:  # noqa: BLE001 - logging only
            pass


def program_warps(slots: int, tables: bool) -> int:
    """Warps of the one program for a ``slots``-slot tile: ``_WIDE_WARPS`` on the table-writing
    calls of at least ``WIDE_WARPS_FROM_SLOTS`` slots, ``_META_WARPS`` on the other table-writing
    calls, ``NUM_WARPS`` without tables."""
    if not tables:
        return NUM_WARPS
    return _WIDE_WARPS if slots >= WIDE_WARPS_FROM_SLOTS else _META_WARPS


def cuda_tables_take(
    ranks: int, balance: bool, half: bool, slots: int, tile: Optional[int]
) -> bool:
    """Whether a table-writing call runs ``ring_buddy_cuda``'s CUDA program (``_CUDA_TABLES``, ``RB_CUDA``):
    8 ranks, the balanced two-window placement (by count or, ``_TILE_PLACEMENT``, by tile cost; not the half
    window), at most 1024 slots, a ``meta_tile`` of 8..64. Rank-uniform facts only."""
    return (
        _CUDA_TABLES
        and ranks == 8
        and bool(balance)
        and not half
        and 0 < slots <= CUDA_MAX_SLOTS
        and tile in (8, 16, 32, 64)
    )


def expert_cost(tokens: int, tile: int, cost=None) -> int:
    """The tile placement's cost of an expert (0.1 us) for ``tokens`` tokens in ``tile``-token
    tiles (0 when absent); ``cost`` defaults to the configured ``_TILE_COST``."""
    if tokens <= 0:
        return 0
    cost = _TILE_COST if cost is None else cost
    return cost[0] + cost[1] * ((tokens + tile - 1) // tile - 1)


def tile_rule(
    rows: int,
    meta_tile: Optional[int],
    balance: bool,
    half: bool,
    ranks: int,
    bf16: bool = False,
) -> Optional[Tuple[int, int, int]]:
    """``(A, B, tile)`` of the tile placement a ``rows``-row call takes, or None (the count rule).

    With the lever on, a balanced two-window TP8 call of ``_TILE_MIN_ROWS``..``_TILE_MAX_ROWS`` rows
    takes it: a call with prerouted tables (``meta_tile``) at ``_TILE_COST`` on the tables' tile, a
    BF16 layer's call without tables (``bf16``) at ``_BF16_TILE_COST`` on ``_BF16_TILE`` when its A
    is set; any other call keeps the count rule."""
    if (
        not _TILE_PLACEMENT
        or not balance
        or half
        or ranks not in (8, 16, 32)
        or not _TILE_MIN_ROWS <= rows <= _TILE_MAX_ROWS
    ):
        return None
    if meta_tile is not None:
        return (_TILE_COST[0], _TILE_COST[1], meta_tile)
    if bf16 and _BF16_TILE_COST[0] > 0:
        return (_BF16_TILE_COST[0], _BF16_TILE_COST[1], _BF16_TILE)
    return None


def meta_sizes(rows: int, window: int, tile: int) -> Dict[str, int]:
    """Element counts of the routing tables of a ``rows``-row call over ``window`` experts with ``tile``-token
    tiles (TRT-LLM's ``getMaxNumCtasInBatchDim``; the permuted rows stay below CTAs x tile)."""
    slots = rows * TOP_K
    filled = min(window, slots)
    ctas = filled + (slots - filled) // tile
    return dict(e2p=slots, p2t=ctas * tile + 1, c2b=ctas, c2m=ctas, nnc=1, tnp=1)


@triton.jit
def _bit_or(a, b):
    return a | b


@triton.jit
def _popc32(v):
    """Set bits of each uint32 lane (SWAR population count), as int32."""
    v = v - ((v >> 1) & 0x55555555)
    v = (v & 0x33333333) + ((v >> 2) & 0x33333333)
    v = (v + (v >> 4)) & 0x0F0F0F0F
    return ((v * 0x01010101) >> 24).to(tl.int32)


@triton.jit
def _popc(v, WIDE: tl.constexpr):
    """Set bits of each presence word (uint32, or uint64 when ``WIDE``), as int32."""
    if WIDE:
        return _popc32(v.to(tl.uint32)) + _popc32((v >> 32).to(tl.uint32))
    else:
        return _popc32(v)


@triton.jit
def _ring_buddy_assign_kernel(
    selected_ptr,  # [num_slots] int32 global expert ids
    weights_ptr,  # [num_slots] float32 routing weights
    local_ids_ptr,  # [num_slots] int32 out
    weights_bf16_ptr,  # [num_slots] bfloat16 out
    stats_ptr,  # [2 * RANKS] int32 out: per-rank loads before, after
    rank,
    num_slots,
    e2p_ptr,  # META: [num_slots] int32 out, expanded -> permuted row (-1: not this rank's)
    p2t_ptr,  # [CTAS_MAX * TILE + 1] int32 out, permuted row -> token
    c2b_ptr,  # [CTAS_MAX] int32 out, CTA -> local expert
    c2m_ptr,  # [CTAS_MAX] int32 out, CTA -> row limit (exclusive)
    nnc_ptr,  # [1] int32 out, CTAs with rows
    tnp_ptr,  # [1] int32 out, padded permuted rows
    scratch_ptr,  # [4 * BLOCK] int32, the per-expert counters (zeroed here)
    tcnt_ptr,  # (TILEF) [EXPERTS] int32 scratch, the tile rule's per-expert token counts (zeroed here)
    SLOTS: tl.constexpr,
    EXPERTS: tl.constexpr,
    RANKS: tl.constexpr,
    BLOCK: tl.constexpr,
    BALANCE: tl.constexpr,
    STATIC_FROM: tl.constexpr,
    HALF: tl.constexpr,
    META: tl.constexpr,
    TILE: tl.constexpr,
    CTAS: tl.constexpr,
    TILEW: tl.constexpr = False,
    COST_A: tl.constexpr = 20,
    COST_B: tl.constexpr = 11,
    PDL: tl.constexpr = False,
    TRIGGER: tl.constexpr = False,
    PAD_SPREAD: tl.constexpr = False,
    P2T_SPREAD: tl.constexpr = False,
    TILEF: tl.constexpr = 0,
):
    if PDL:
        # tep8_ring_buddy_pdl: wait for the routing kernel (a PDL predecessor) before reading
        # anything it wrote
        gdc_wait()
        if TRIGGER:
            # TRIGGER: let the expert call's FC1 launch now (it waits for this grid before reading)
            gdc_launch_dependents()
    tl.static_assert(
        BLOCK == 16 or BLOCK == 32 or BLOCK == 64, "one 16-, 32- or 64-bit presence word per block"
    )
    tl.static_assert(not HALF or (BLOCK == 64 and BALANCE), "the half window: tep4, balanced")
    WIDE: tl.constexpr = BLOCK == 64
    UPPER: tl.constexpr = BLOCK // 2  # HALF_FROM
    SPAN: tl.constexpr = BLOCK + BLOCK // 2  # HALF_SPAN
    s = tl.arange(0, SLOTS)
    smask = s < num_slots
    g = tl.load(selected_ptr + s, mask=smask, other=0)
    w = tl.load(weights_ptr + s, mask=smask, other=0.0)
    blk = g // BLOCK
    i = g % BLOCK
    ranks = tl.arange(0, RANKS)

    # Census: one presence word per block, bit i set when local expert i is
    # selected by any slot; a duplicate id sets the same bit.
    if WIDE:
        shift = i.to(tl.uint64)
        bit = tl.full([SLOTS], 1, tl.uint64) << shift
        no_bits = tl.zeros([SLOTS, RANKS], dtype=tl.uint64)
    else:
        shift = i.to(tl.uint32)
        bit = tl.full([SLOTS], 1, tl.uint32) << shift
        no_bits = tl.zeros([SLOTS, RANKS], dtype=tl.uint32)
    in_rank = (blk[:, None] == ranks[None, :]) & smask[:, None]  # [SLOTS, RANKS]
    word = tl.reduce(tl.where(in_rank, bit[:, None], no_bits), 0, _bit_or)  # [RANKS]
    load = _popc(word, WIDE)  # [RANKS]

    if BALANCE:
        # arc[r, n-1]: load of the n blocks ending at r (n = 1..RANKS).
        span = ranks + 1
        back = (ranks[:, None] - ranks[None, :] + RANKS) % RANKS  # [r, k]
        inarc = back[:, None, :] < span[None, :, None]  # [r, n, k]
        arc = tl.sum(tl.where(inarc, load[None, None, :], 0), axis=2)  # [r, n]
        need = tl.where(
            span[None, :] == RANKS,
            (arc + RANKS - 1) // RANKS,
            (arc + span[None, :]) // (span[None, :] + 1),
        )
        if HALF:
            # Only block r's upper half crosses the edge r -> r + 1, so every arc of n
            # blocks ending at r also needs T >= ceil((arc - movable[r]) / n)
            # (``ring_windows.half_smallest_max``); arc >= movable[r].
            movable = _popc(word >> UPPER, WIDE)  # [RANKS]
            need = tl.maximum(need, (arc - movable[:, None] + span[None, :] - 1) // span[None, :])
        t = tl.max(tl.max(need, axis=1), axis=0)
        x = tl.max(tl.maximum(arc - span[None, :] * t, 0), axis=1)  # [RANKS]
    elif STATIC_FROM < BLOCK:
        # Fixed placement: local experts STATIC_FROM.. of every block run on
        # the successor, whatever the step selects.
        x = _popc(word >> STATIC_FROM, WIDE)
    else:
        x = tl.zeros([RANKS], dtype=tl.int32)

    if TILEW:
        # The tile placement: the same ring flow on expert costs (A + B * (tiles - 1), 0.1 us)
        # and the movers of each block in descending local index while the moved cost stays
        # short of the block's outflow (the last one only if the outflow is then overshot by no
        # more than it was missed). Pure integer arithmetic on the step's ids.
        tl.static_assert(BALANCE and not HALF, "tile placement: the balanced two-window placement")
        if TILEF == 5:
            # attribution (inexact): presence-only counts, no histogram
            pw = tl.reshape(tl.broadcast_to(word[:, None], (RANKS, BLOCK)), (EXPERTS,))
            li = tl.arange(0, EXPERTS) % BLOCK
            cnt = ((pw >> li.to(pw.dtype)) & 1).to(tl.int32)
        elif TILEF == 1:
            # TILE_FAST: the same per-expert token counts from CTA-scope atomics (exact integers)
            ev_t = tl.arange(0, EXPERTS)
            tl.store(tcnt_ptr + ev_t, tl.zeros([EXPERTS], dtype=tl.int32))
            tl.debug_barrier()
            tl.atomic_add(tcnt_ptr + g, 1, mask=smask, sem="relaxed", scope="cta")
            tl.debug_barrier()
            cnt = tl.load(tcnt_ptr + ev_t)  # [EXPERTS] tokens per expert
        else:
            hist = tl.histogram(
                tl.where(smask, g, EXPERTS), 2 * EXPERTS
            )  # [2E]; bin E takes the masked slots
            cnt2 = tl.reshape(hist, (2, EXPERTS))
            first = tl.arange(0, 2)[:, None] == 0
            cnt = tl.sum(tl.where(first, cnt2, 0), axis=0)  # [EXPERTS] tokens per expert
        tiles_e = (cnt + TILE - 1) // TILE
        cost_e = tl.where(cnt > 0, COST_A + COST_B * (tiles_e - 1), 0)  # [EXPERTS]
        cost_rb = tl.reshape(cost_e, (RANKS, BLOCK))  # [block, local index]
        wload = tl.sum(cost_rb, axis=1)  # [RANKS]
        wspan = ranks + 1
        wback = (ranks[:, None] - ranks[None, :] + RANKS) % RANKS
        winarc = wback[:, None, :] < wspan[None, :, None]
        warc = tl.sum(tl.where(winarc, wload[None, None, :], 0), axis=2)  # [r, n]
        wneed = tl.where(
            wspan[None, :] == RANKS,
            (warc + RANKS - 1) // RANKS,
            (warc + wspan[None, :]) // (wspan[None, :] + 1),
        )
        wt = tl.max(tl.max(wneed, axis=1), axis=0)
        wx = tl.max(
            tl.maximum(warc - wspan[None, :] * wt, 0), axis=1
        )  # [RANKS] cost to move out of each block
        after_c = tl.cumsum(
            cost_rb, axis=1, reverse=True
        )  # cost of the experts at or above each local index
        before_c = after_c - cost_rb
        wxb = wx[:, None]
        move_t = (
            (cost_rb > 0) & (before_c < wxb) & (2 * wxb >= before_c + after_c)
        )  # [RANKS, BLOCK]
        # The count rule's movers on the same grid (present experts with fewer than x[b] present above them); the
        # step takes the tile rule only where its busiest rank costs less than the count rule's (ties: count).
        pres = (cost_rb > 0).to(tl.int32)  # codespell:ignore
        above_n = tl.cumsum(pres, axis=1, reverse=True) - pres  # codespell:ignore
        move_c = (pres > 0) & (above_n < x[:, None])  # codespell:ignore
        from_prev_r = ((ranks[:, None] + RANKS - 1) % RANKS) == ranks[
            None, :
        ]  # [r, b]: block b moves onto r
        if TILEF == 2:
            # TILE_FAST: the same two busiest-rank costs and moved counts from ONE [RANKS, BLOCK] reduction: per block
            # the moved cost of each rule and its mover count, packed in int64 fields (tile cost bits 0-19, count-rule cost
            # 20-39, tile movers 40-45, count movers 46-51; a block's moved cost < 2^17 and movers <= 32 for <= 128 rows), then
            # stay = wload - out (wload is the same row sum) and one [RANKS, RANKS] inflow sum for both rules. Integer-exact.
            c64 = cost_rb.to(tl.int64)
            pk = tl.where(move_t, c64 + (1 << 40), 0) + tl.where(move_c, (c64 << 20) + (1 << 46), 0)
            opk = tl.sum(pk, axis=1)  # [RANKS]
            out_t = opk & 0xFFFFF
            out_c = (opk >> 20) & 0xFFFFF
            x_t2 = ((opk >> 40) & 63).to(tl.int32)
            x_c2 = ((opk >> 46) & 63).to(tl.int32)
            inflow = tl.sum(
                tl.where(from_prev_r, (out_t + (out_c << 20))[None, :], 0), axis=1
            )  # [RANKS]
            w64 = wload.to(tl.int64)
            max_t = tl.max(w64 - out_t + (inflow & 0xFFFFF), axis=0)
            max_c = tl.max(w64 - out_c + (inflow >> 20), axis=0)
        else:
            stay_t = tl.sum(tl.where(move_t, 0, cost_rb), axis=1)
            out_t = tl.sum(tl.where(move_t, cost_rb, 0), axis=1)
            stay_c = tl.sum(tl.where(move_c, 0, cost_rb), axis=1)
            out_c = tl.sum(tl.where(move_c, cost_rb, 0), axis=1)
            max_t = tl.max(
                stay_t + tl.sum(tl.where(from_prev_r, out_t[None, :], 0), axis=1), axis=0
            )
            max_c = tl.max(
                stay_c + tl.sum(tl.where(from_prev_r, out_c[None, :], 0), axis=1), axis=0
            )
        if TILEF == 3:
            move = move_t  # attribution (inexact): no count-rule comparison
        elif TILEF == 4:
            move = move_c  # attribution: histogram + count movers on the grid, no tile flow (DCE)
        else:
            move = tl.where(max_t < max_c, move_t, move_c)
        moved_e = tl.reshape(move.to(tl.int32), (EXPERTS,))
        mv = tl.gather(moved_e, g, 0)  # [SLOTS]
        er = (blk + mv) % RANKS
        if TILEF == 2:
            x = tl.where(
                max_t < max_c, x_t2, x_c2
            )  # [RANKS] experts moved (for the stats), same integers
        else:
            x = tl.sum(move.to(tl.int32), axis=1)  # [RANKS] experts moved (for the stats)
    else:
        # The x[b] present experts of block b with the highest local index move:
        # a slot's expert moves when fewer than x[b] present experts of its block
        # sit above it.
        word_s = tl.reduce(tl.where(in_rank, word[None, :], no_bits), 1, _bit_or)  # [SLOTS]
        above = _popc((word_s >> shift) >> 1, WIDE)
        x_blk = tl.sum(tl.where(in_rank, x[None, :], 0), axis=1)  # [SLOTS]
        er = (blk + (above < x_blk).to(tl.int32)) % RANKS

    if HALF:
        # A moved expert lies in its block's upper half, whose copy sits at local ids
        # BLOCK..HALF_SPAN-1 (``ring_windows.place_half``).
        local = tl.where(
            er == rank,
            tl.where(blk == rank, i, BLOCK - UPPER + i),
            SPAN + g % (EXPERTS - SPAN),
        )
    else:
        local = tl.where(
            er == rank,
            tl.where(blk == rank, i, BLOCK + i),
            2 * BLOCK + g % (EXPERTS - 2 * BLOCK),
        )
    tl.store(local_ids_ptr + s, local, mask=smask)
    tl.store(weights_bf16_ptr + s, w.to(tl.bfloat16), mask=smask)

    if META:
        # The prerouted tables of the two-window call (WIN local experts), TILE-token tiles.
        # Counts by histogram; a slot's position within its expert from one counter per expert
        # (atomics, so an expert's rows are in arrival order, as the routing kernel orders them);
        # CTA tables by expert.
        WIN: tl.constexpr = 2 * BLOCK
        BINS: tl.constexpr = 2 * WIN  # bin WIN takes every slot that is not this rank's
        MAXT: tl.constexpr = (SLOTS // 8 + TILE - 1) // TILE  # tiles of an expert every row selects
        valid = smask & (local < WIN)
        eid = tl.where(valid, local, WIN)
        ev = tl.arange(0, BINS)
        cnt = tl.where(ev < WIN, tl.histogram(eid, BINS), 0)
        tiles = (cnt + TILE - 1) // TILE
        cta_end = tl.cumsum(tiles, axis=0)
        cta_off = cta_end - tiles
        nnc = tl.sum(tiles, axis=0)
        tl.store(scratch_ptr + ev, tl.zeros([BINS], dtype=tl.int32))
        tl.debug_barrier()
        pos = tl.atomic_add(scratch_ptr + eid, 1, mask=valid, sem="relaxed", scope="cta")
        e2p = tl.where(valid, tl.gather(cta_off, eid, 0) * TILE + pos, -1)
        tl.store(e2p_ptr + s, e2p, mask=smask)
        tl.store(p2t_ptr + e2p, s // 8, mask=valid)
        if P2T_SPREAD:
            # prerouted_p2t_spread_pad: the padded rows of each expert's last tile (its rows
            # cnt..tiles * TILE - 1, none of them a slot's) name token (permuted row % tokens)
            pr = tl.arange(0, TILE)
            last = cta_off + tiles - 1  # [BINS] each expert's last CTA
            pin = (tiles - 1)[:, None] * TILE + pr[None, :]  # [BINS, TILE] row within the expert
            pmask = (tiles > 0)[:, None] & (pin >= cnt[:, None])
            prow = last[:, None] * TILE + pr[None, :]
            tl.store(p2t_ptr + prow, prow % (num_slots // 8), mask=pmask)
        tt = tl.arange(0, MAXT)
        cta = cta_off[:, None] + tt[None, :]  # [BINS, MAXT]
        cmask = tt[None, :] < tiles[:, None]
        tl.store(c2b_ptr + cta, ev[:, None] + tt[None, :] * 0, mask=cmask)
        tl.store(
            c2m_ptr + cta, tl.minimum((cta + 1) * TILE, (cta_off * TILE + cnt)[:, None]), mask=cmask
        )
        tl.store(nnc_ptr, nnc)
        tl.store(tnp_ptr, nnc * TILE)
        if PAD_SPREAD:
            # Every expert's last tile's padding rows name rows spread over the call
            # (position % rows): FC1 gathers them too and never reads their results.
            jj = tl.arange(0, TILE)
            ppos = (cta_end - 1)[:, None] * TILE + jj[None, :]  # [BINS, TILE]
            pmask = (tiles[:, None] > 0) & (ppos >= (cta_off * TILE + cnt)[:, None])
            tl.store(p2t_ptr + ppos, ppos % (num_slots // 8), mask=pmask)

    from_prev = ((ranks[:, None] + RANKS - 1) % RANKS) == ranks[None, :]
    x_prev = tl.sum(tl.where(from_prev, x[None, :], 0), axis=1)
    tl.store(stats_ptr + ranks, load)
    tl.store(stats_ptr + RANKS + ranks, load - x + x_prev)


@triton.jit
def _ring_buddy_assign_wide_meta_kernel(
    selected_ptr,
    weights_ptr,
    local_ids_ptr,
    weights_bf16_ptr,
    stats_ptr,
    rank,
    num_slots,
    e2p_ptr,
    p2t_ptr,
    c2b_ptr,
    c2m_ptr,
    nnc_ptr,
    tnp_ptr,
    scratch_ptr,
    SLOTS: tl.constexpr,
    EXPERTS: tl.constexpr,
    RANKS: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
    TILEW: tl.constexpr = False,
    COST_A: tl.constexpr = 20,
    COST_B: tl.constexpr = 11,
    PDL: tl.constexpr = False,
    TRIGGER: tl.constexpr = False,
    P2T_SPREAD: tl.constexpr = False,
    srcmask_ptr=None,
    SRCMASK: tl.constexpr = False,
):
    """``tep8_ring_buddy_wide_meta``: the balanced 8-rank two-window placement of ``_ring_buddy_assign_kernel``
    (count rule, or ``TILEW``'s tile rule) with the census and movers computed per expert, then that program's
    table statements. Same integer outputs; an expert's row order may differ (CTA atomics)."""
    if PDL:
        gdc_wait()
        if TRIGGER:
            gdc_launch_dependents()
    tl.static_assert(BLOCK == 32 and RANKS * BLOCK == EXPERTS, "the tep8 ring of 32-expert blocks")
    s = tl.arange(0, SLOTS)
    smask = s < num_slots
    g = tl.load(selected_ptr + s, mask=smask, other=0)
    w = tl.load(weights_ptr + s, mask=smask, other=0.0)
    experts = tl.arange(0, EXPERTS)
    ranks = tl.arange(0, RANKS)
    # Census per expert (masked slots load id 0: removed from expert 0's count).
    counts = tl.histogram(g, EXPERTS) - tl.where(experts == 0, SLOTS - num_slots, 0)
    i_e = experts % BLOCK
    blk_e = experts // BLOCK
    bit_e = tl.where(
        counts > 0,
        tl.full([EXPERTS], 1, tl.uint32) << i_e.to(tl.uint32),
        tl.zeros([EXPERTS], dtype=tl.uint32),
    )
    word = tl.reduce(tl.reshape(bit_e, [RANKS, BLOCK]), 1, _bit_or)  # [RANKS] presence words
    load = _popc(word, False)
    span = ranks + 1
    back = (ranks[:, None] - ranks[None, :] + RANKS) % RANKS
    inarc = back[:, None, :] < span[None, :, None]
    arc = tl.sum(tl.where(inarc, load[None, None, :], 0), axis=2)
    need = tl.where(
        span[None, :] == RANKS,
        (arc + RANKS - 1) // RANKS,
        (arc + span[None, :]) // (span[None, :] + 1),
    )
    t = tl.max(tl.max(need, axis=1), axis=0)
    x = tl.max(tl.maximum(arc - span[None, :] * t, 0), axis=1)  # [RANKS]
    if TILEW:
        # The narrow program's tile rule, statement for statement (per expert there too).
        tiles_e = (counts + TILE - 1) // TILE
        cost_e = tl.where(counts > 0, COST_A + COST_B * (tiles_e - 1), 0)
        cost_rb = tl.reshape(cost_e, (RANKS, BLOCK))
        wload = tl.sum(cost_rb, axis=1)
        warc = tl.sum(tl.where(inarc, wload[None, None, :], 0), axis=2)
        wneed = tl.where(
            span[None, :] == RANKS,
            (warc + RANKS - 1) // RANKS,
            (warc + span[None, :]) // (span[None, :] + 1),
        )
        wt = tl.max(tl.max(wneed, axis=1), axis=0)
        wx = tl.max(tl.maximum(warc - span[None, :] * wt, 0), axis=1)
        after_c = tl.cumsum(cost_rb, axis=1, reverse=True)
        before_c = after_c - cost_rb
        wxb = wx[:, None]
        move_t = (cost_rb > 0) & (before_c < wxb) & (2 * wxb >= before_c + after_c)
        pres = (cost_rb > 0).to(tl.int32)  # codespell:ignore
        above_n = tl.cumsum(pres, axis=1, reverse=True) - pres  # codespell:ignore
        move_c = (pres > 0) & (above_n < x[:, None])  # codespell:ignore
        from_prev_r = ((ranks[:, None] + RANKS - 1) % RANKS) == ranks[None, :]
        stay_t = tl.sum(tl.where(move_t, 0, cost_rb), axis=1)
        out_t = tl.sum(tl.where(move_t, cost_rb, 0), axis=1)
        stay_c = tl.sum(tl.where(move_c, 0, cost_rb), axis=1)
        out_c = tl.sum(tl.where(move_c, cost_rb, 0), axis=1)
        max_t = tl.max(stay_t + tl.sum(tl.where(from_prev_r, out_t[None, :], 0), axis=1), axis=0)
        max_c = tl.max(stay_c + tl.sum(tl.where(from_prev_r, out_c[None, :], 0), axis=1), axis=0)
        move = tl.where(max_t < max_c, move_t, move_c)
        er_e = (blk_e + tl.reshape(move.to(tl.int32), (EXPERTS,))) % RANKS
        x = tl.sum(move.to(tl.int32), axis=1)
    else:
        # The x[b] present experts of block b with the highest local index move.
        word_e = tl.reshape(tl.broadcast_to(word[:, None], [RANKS, BLOCK]), [EXPERTS])
        x_e = tl.reshape(tl.broadcast_to(x[:, None], [RANKS, BLOCK]), [EXPERTS])
        above_e = _popc((word_e >> i_e.to(tl.uint32)) >> 1, False)
        er_e = (blk_e + (above_e < x_e).to(tl.int32)) % RANKS
    local_e = tl.where(
        er_e == rank,
        tl.where(blk_e == rank, i_e, BLOCK + i_e),
        2 * BLOCK + experts % (EXPERTS - 2 * BLOCK),
    )
    local = tl.gather(local_e, g, 0)
    tl.store(local_ids_ptr + s, local, mask=smask)
    tl.store(weights_bf16_ptr + s, w.to(tl.bfloat16), mask=smask)
    if SRCMASK:
        # sf_v1: the row's source mask, OR over its 8 slots of 1 << runner (rows are 8 consecutive slots).
        bit_s = tl.full([SLOTS], 1, tl.int32) << tl.gather(er_e, g, 0)
        row_bits = tl.reduce(tl.reshape(bit_s, [SLOTS // 8, 8]), 1, _bit_or)
        rows_i = tl.arange(0, SLOTS // 8)
        tl.store(srcmask_ptr + rows_i, row_bits, mask=rows_i < num_slots // 8)
    # The prerouted tables: _ring_buddy_assign_kernel's META statements.
    WIN: tl.constexpr = 2 * BLOCK
    BINS: tl.constexpr = 2 * WIN
    MAXT: tl.constexpr = (SLOTS // 8 + TILE - 1) // TILE
    valid = smask & (local < WIN)
    eid = tl.where(valid, local, WIN)
    ev = tl.arange(0, BINS)
    cnt = tl.where(ev < WIN, tl.histogram(eid, BINS), 0)
    tiles = (cnt + TILE - 1) // TILE
    cta_end = tl.cumsum(tiles, axis=0)
    cta_off = cta_end - tiles
    nnc = tl.sum(tiles, axis=0)
    tl.store(scratch_ptr + ev, tl.zeros([BINS], dtype=tl.int32))
    tl.debug_barrier()
    pos = tl.atomic_add(scratch_ptr + eid, 1, mask=valid, sem="relaxed", scope="cta")
    e2p = tl.where(valid, tl.gather(cta_off, eid, 0) * TILE + pos, -1)
    tl.store(e2p_ptr + s, e2p, mask=smask)
    tl.store(p2t_ptr + e2p, s // 8, mask=valid)
    if P2T_SPREAD:
        pr = tl.arange(0, TILE)
        last = cta_off + tiles - 1
        pin = (tiles - 1)[:, None] * TILE + pr[None, :]
        pmask = (tiles > 0)[:, None] & (pin >= cnt[:, None])
        prow = last[:, None] * TILE + pr[None, :]
        tl.store(p2t_ptr + prow, prow % (num_slots // 8), mask=pmask)
    tt = tl.arange(0, MAXT)
    cta = cta_off[:, None] + tt[None, :]
    cmask = tt[None, :] < tiles[:, None]
    tl.store(c2b_ptr + cta, ev[:, None] + tt[None, :] * 0, mask=cmask)
    tl.store(
        c2m_ptr + cta, tl.minimum((cta + 1) * TILE, (cta_off * TILE + cnt)[:, None]), mask=cmask
    )
    tl.store(nnc_ptr, nnc)
    tl.store(tnp_ptr, nnc * TILE)
    from_prev = ((ranks[:, None] + RANKS - 1) % RANKS) == ranks[None, :]
    x_prev = tl.sum(tl.where(from_prev, x[None, :], 0), axis=1)
    tl.store(stats_ptr + ranks, load)
    tl.store(stats_ptr + RANKS + ranks, load - x + x_prev)


def place_tile_reference(flat: List[int], ranks: int, tile: int, cost=None) -> List[int]:
    """The tile placement in plain Python: for each slot's expert, the rank that runs it (the
    kernel's integer rule; ``cost`` defaults to the configured ``_TILE_COST``)."""
    cost = _TILE_COST if cost is None else cost
    size = block_of(ranks)
    tokens = {}
    for e in flat:
        tokens[e] = tokens.get(e, 0) + 1
    cost_e = [expert_cost(tokens.get(e, 0), tile, cost) for e in range(EXPERTS)]
    wload = [sum(cost_e[b * size : (b + 1) * size]) for b in range(ranks)]
    arc = [
        [sum(wload[(r - k) % ranks] for k in range(n)) for n in range(1, ranks + 1)]
        for r in range(ranks)
    ]
    t = 0
    for r in range(ranks):
        for n in range(1, ranks + 1):
            need = -(-arc[r][n - 1] // ranks) if n == ranks else -(-arc[r][n - 1] // (n + 1))
            t = max(t, need)
    x = [max(0, max(arc[r][n - 1] - n * t for n in range(1, ranks + 1))) for r in range(ranks)]
    moved_t = set()
    for b in range(ranks):
        acc = 0
        for i in range(size - 1, -1, -1):
            e = b * size + i
            c = cost_e[e]
            if c == 0:
                continue
            before, after = acc, acc + c
            if before < x[b] and 2 * x[b] >= before + after:
                moved_t.add(e)
            acc = after
    # the count rule (balance_ring on distinct counts, highest local indexes move)
    load = [sum(1 for e in range(b * size, (b + 1) * size) if cost_e[e]) for b in range(ranks)]
    xc = balance_ring(load)[1]
    moved_c = set()
    for b in range(ranks):
        in_block = [e for e in range(b * size, (b + 1) * size) if cost_e[e]]
        moved_c.update(sorted(in_block, reverse=True)[: xc[b]])

    def busiest(moved):
        c = [0] * ranks
        for e in range(EXPERTS):
            if cost_e[e]:
                c[(e // size + (e in moved)) % ranks] += cost_e[e]
        return max(c)

    moved = moved_t if busiest(moved_t) < busiest(moved_c) else moved_c
    return [(e // size + (e in moved)) % ranks for e in flat]


def balance_ring(load: List[int]) -> Tuple[int, List[int]]:
    """The kernel's placement in plain Python: ``(max load, x)``.

    ``x[b]`` experts of block ``b`` move to rank ``b + 1``: the smallest
    feasible maximum and the smallest flow that reaches it.
    """
    ranks = len(load)
    arc = [
        [sum(load[(r - k) % ranks] for k in range(n)) for n in range(1, ranks + 1)]
        for r in range(ranks)
    ]
    t = -(-sum(load) // ranks)
    for r in range(ranks):
        for n in range(1, ranks):
            t = max(t, -(-arc[r][n - 1] // (n + 1)))
    x = [max(0, max(arc[r][n - 1] - n * t for n in range(1, ranks + 1))) for r in range(ranks)]
    return t, x


class RingBuddyAssign(OpWrapper):
    """Place one step's selected experts on owner or successor; rewrite ids for one rank.

    Takes the routing method's ``selected`` ids ``[M, 8]`` (int32, global) and
    its fp32 ``weights``, this rank's index and the ring size ``ranks`` (8, the
    default, or 4; the block is ``256 / ranks`` experts). Returns ``(local_ids
    [M, 8] int32, weights_bf16 [M, 8], stats [2 * ranks] int32)``: the ids in
    this rank's stacked expert space (see the module docstring), the weights
    cast to the BF16 the TRTLLM-gen expert op requires, and the per-rank
    distinct-expert loads before (``stats[:ranks]``) and after
    (``stats[ranks:]``) placement. ``balance=False`` places every expert on its
    owner, which reproduces plain expert parallelism through the stacked layout
    (or the owner-only window); with ``balance=False`` and ``static_from`` below
    the block size, local experts ``static_from..`` of every block run on the
    successor at every step instead (a routing-independent regrouping, the
    static placement). ``static_from`` defaults to the block size. ``half=True``
    (tep4, ``half_window_experts``) is the balanced placement onto the successor's
    copy of each block's upper half only (``ring_windows.place_half``): its ids
    address the 96-expert ``[own block | predecessor's experts 32..63]`` stack.
    ``bf16=True`` marks a BF16 expert layer's call (no tables): it takes the tile rule on the
    BF16 costs when ``tile_rule`` says so (``configure(bf16_tile_cost=...)``), else the count rule.
    """

    ARCHS = frozenset({Arch.SM_107})

    note = """
    Pure function of ``selected`` and ``rank``; one program, so it is meant for
    decode rows (``M * 8 <= MAX_SLOTS``). Duplicate ids within a row are not expected
    (top-k selection is distinct) and are counted once in the census.

    The rewritten ids are meaningful only for an expert call with
    ``local_expert_offset=0`` and ``local_num_experts=2*BLOCK`` over a stacked
    ``[own block | predecessor's block]`` weight tensor (64 experts at tep8, 128
    at tep4), or, for the owner-only placement, ``local_num_experts=BLOCK`` over
    the rank's own block; any other window would execute experts this rank was
    not assigned.
    """

    def __call__(
        self,
        selected: torch.Tensor,
        weights: torch.Tensor,
        rank: int,
        balance: bool = True,
        static_from: Optional[int] = None,
        ranks: int = RANKS,
        half: bool = False,
        meta_tile: Optional[int] = None,
        bf16: bool = False,
        ids_only: bool = False,
    ):
        block = block_of(ranks)
        static_from = block if static_from is None else static_from
        num_slots = selected.numel()
        local_ids = torch.empty_like(selected, dtype=torch.int32)
        weights_bf16 = torch.empty(selected.shape, dtype=torch.bfloat16, device=selected.device)
        stats = torch.empty(2 * ranks, dtype=torch.int32, device=selected.device)
        slots = max(16, triton.next_power_of_2(num_slots))
        meta = None
        ctas = 16
        if meta_tile is not None and not ids_only:
            # The two-window call's prerouted tables, written by the same program.
            rows = selected.shape[0]
            sizes = meta_sizes(rows, 2 * block, meta_tile)
            meta = {
                name: torch.empty(count, dtype=torch.int32, device=selected.device)
                for name, count in sizes.items()
            }
            scratch = torch.empty(4 * block, dtype=torch.int32, device=selected.device)
            meta["e2p"] = meta["e2p"].view(rows, TOP_K)
            meta["rows"] = rows
            meta["tile"] = meta_tile
            ctas = max(16, triton.next_power_of_2(sizes["c2b"]))
        dummy = stats
        tcnt = (
            torch.empty(EXPERTS, dtype=torch.int32, device=selected.device) if _TILE_FAST else stats
        )
        rule = tile_rule(selected.shape[0], meta_tile, balance, half, ranks, bf16)
        tilew = rule is not None
        cost_a, cost_b, tile = (
            rule if tilew else (*_TILE_COST, meta_tile if meta is not None else 8)
        )
        if (
            ids_only
            and ranks == 8
            and bool(balance or half)
            and not half
            and 0 < num_slots <= CUDA_MAX_SLOTS
        ):
            from . import ring_buddy_cuda as _rbc

            if _rbc.launch_ids(
                selected,
                weights,
                rank,
                local_ids,
                weights_bf16,
                stats,
                tile=tile,
                tilew=tilew,
                cost=(cost_a, cost_b),
            ):
                return local_ids, weights_bf16, stats
        pdl = _RB_PDL and meta is not None and ranks in (8, 16, 32)
        if _CUDA16_TABLES and meta is not None and ranks == 16 and balance and not half:
            from . import ring_buddy_cuda16 as _rbc16

            if _rbc16.takes(ranks, balance, half, num_slots, meta_tile) and _rbc16.launch(
                selected,
                weights,
                rank,
                meta_tile,
                local_ids,
                weights_bf16,
                stats,
                meta,
                tilew=tilew,
                cost=(cost_a, cost_b),
                spread=_P2T_SPREAD,
                trigger=pdl and _RB_TRIGGER,
            ):
                return local_ids, weights_bf16, stats, meta
        if (
            _CUDA_TABLES
            and meta is not None
            and cuda_tables_take(ranks, balance or half, half, num_slots, meta_tile)
        ):
            from . import ring_buddy_cuda as _rbc

            if _rbc.launch(
                selected,
                weights,
                rank,
                meta_tile,
                local_ids,
                weights_bf16,
                stats,
                meta,
                tilew=tilew,
                cost=_TILE_COST,
            ):
                return local_ids, weights_bf16, stats, meta
        if _P2T_SPREAD and meta is not None and not _P2T_SPREAD_ARMED[0]:
            _P2T_SPREAD_ARMED[0] = True
            try:
                from tensorrt_llm.logger import logger as _logger

                _logger.info(
                    f"[musespark_open] {P2T_SPREAD_ARMED_LINE} rank {rank}: the table writer fills "
                    f"the padded p2t rows (first call {selected.shape[0]} rows, tile {meta_tile})"
                )
            except Exception:  # noqa: BLE001 - logging only
                pass
        if (
            _WIDE_META_MIN_ROWS
            and meta is not None
            and ranks == 8
            and balance
            and not half
            and static_from == block
            and selected.shape[0] >= _WIDE_META_MIN_ROWS
            and slots > 256
        ):
            # tep8_ring_buddy_wide_meta: the same placement and tables on the per-expert program
            if _SRCMASK:
                meta["srcmask"] = torch.empty(
                    selected.shape[0], dtype=torch.int32, device=selected.device
                )
            if not _WIDE_META_ARMED[0]:
                _WIDE_META_ARMED[0] = True
                try:
                    from tensorrt_llm.logger import logger as _logger

                    _logger.info(
                        f"[musespark_open] {WIDE_META_ARMED_LINE} rank {rank}: the per-expert placement "
                        f"program writes the tables (first call {selected.shape[0]} rows, tile {tile})"
                    )
                except Exception:  # noqa: BLE001 - logging only
                    pass
            _ring_buddy_assign_wide_meta_kernel[(1,)](
                selected,
                weights,
                local_ids,
                weights_bf16,
                stats,
                rank,
                num_slots,
                *(meta[name] for name in META_FIELDS),
                scratch,
                SLOTS=slots,
                EXPERTS=EXPERTS,
                RANKS=ranks,
                BLOCK=block,
                TILE=tile,
                TILEW=tilew,
                COST_A=cost_a,
                COST_B=cost_b,
                PDL=pdl,
                **({"TRIGGER": True} if pdl and _RB_TRIGGER else {}),
                **({"P2T_SPREAD": True} if _P2T_SPREAD else {}),
                **({"srcmask_ptr": meta["srcmask"], "SRCMASK": True} if "srcmask" in meta else {}),
                num_warps=program_warps(slots, True),
                launch_pdl=pdl,
            )
            if "srcmask" in meta:
                from . import finalize_allreduce_transport as _fin

                _fin.register_srcmask(meta["e2p"], meta["srcmask"])
            return local_ids, weights_bf16, stats, meta
        # Dense assign (MUSESPARK_OPEN_LOWJUMP_DA_MODE): the BF16 layers' no-table call of >= _DA_MIN_ROWS rows runs a narrower program with the same
        # integer outputs (local_ids, weights_bf16, stats): "W<n>" = this narrow program at n warps (no META -> no atomics);
        # "M<n>" = the per-expert wide-META program at n warps with throw-away tables (tile 8). Default off = node-for-node served.
        if (
            _DA_MODE
            and meta is None
            and bf16
            and ranks == 8
            and not half
            and selected.shape[0] >= _DA_MIN_ROWS
            and slots > 256
        ):
            if not _DA_ARMED[0]:
                _DA_ARMED[0] = True
                try:
                    from tensorrt_llm.logger import logger as _logger

                    _logger.info(
                        f"[musespark_open] {DA_ARMED_LINE} rank {rank}: mode {_DA_MODE} from {_DA_MIN_ROWS} rows "
                        f"(first call {selected.shape[0]} rows)"
                    )
                except Exception:  # noqa: BLE001 - logging only
                    pass
            if _DA_MODE[0] == "M" and (balance or half) and static_from == block and not tilew:
                _rows = selected.shape[0]
                _sizes = meta_sizes(_rows, 2 * block, 8)
                _tmp = {
                    name: torch.empty(count, dtype=torch.int32, device=selected.device)
                    for name, count in _sizes.items()
                }
                _scr = torch.empty(4 * block, dtype=torch.int32, device=selected.device)
                _ring_buddy_assign_wide_meta_kernel[(1,)](
                    selected,
                    weights,
                    local_ids,
                    weights_bf16,
                    stats,
                    rank,
                    num_slots,
                    *(_tmp[name] for name in META_FIELDS),
                    _scr,
                    SLOTS=slots,
                    EXPERTS=EXPERTS,
                    RANKS=ranks,
                    BLOCK=block,
                    TILE=8,
                    TILEW=False,
                    COST_A=cost_a,
                    COST_B=cost_b,
                    PDL=False,
                    num_warps=int(_DA_MODE[1:]),
                )
                return local_ids, weights_bf16, stats
            if _DA_MODE[0] == "W":
                _da_warps = int(_DA_MODE[1:])
            else:
                _da_warps = None
        else:
            _da_warps = None
        _ring_buddy_assign_kernel[(1,)](
            selected,
            weights,
            local_ids,
            weights_bf16,
            stats,
            rank,
            num_slots,
            *(
                (meta[name] for name in META_FIELDS)
                if meta is not None
                else (dummy,) * len(META_FIELDS)
            ),
            scratch if meta is not None else dummy,
            tcnt,
            SLOTS=slots,
            EXPERTS=EXPERTS,
            RANKS=ranks,
            BLOCK=block,
            BALANCE=balance or half,
            STATIC_FROM=static_from,
            HALF=half,
            META=meta is not None,
            TILE=tile,
            CTAS=ctas,
            TILEW=tilew,
            COST_A=cost_a,
            COST_B=cost_b,
            PDL=pdl,
            **({"TRIGGER": True} if pdl and _RB_TRIGGER else {}),
            **({"PAD_SPREAD": True} if _PAD_SPREAD and meta is not None else {}),
            **({"P2T_SPREAD": True} if _P2T_SPREAD and meta is not None else {}),
            TILEF=_TILE_FAST if tilew else 0,
            num_warps=_da_warps or program_warps(slots, meta is not None),
            launch_pdl=pdl,
        )
        if meta is not None:
            return local_ids, weights_bf16, stats, meta
        return local_ids, weights_bf16, stats

    def reference(
        self,
        selected: torch.Tensor,
        weights: torch.Tensor,
        rank: int,
        balance: bool = True,
        static_from: Optional[int] = None,
        ranks: int = RANKS,
        half: bool = False,
        meta_tile: Optional[int] = None,
        bf16: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The placement in plain Python over the host copy of ``selected``
        (``ring_windows.place_half`` with ``half``; the count rule, as with the tile rule off:
        ``place_tile_reference`` is the tile rule's)."""
        if half:
            from ...kernels.replicated_experts import windows as _windows

            flat = [int(v) for v in selected.reshape(-1).tolist()]
            local, stats = _windows.place_half(flat, rank)
            device = selected.device
            return (
                torch.tensor(local, dtype=torch.int32, device=device).reshape(selected.shape),
                weights.to(torch.bfloat16),
                torch.tensor(stats, dtype=torch.int32, device=device),
            )
        size = block_of(ranks)
        static_from = size if static_from is None else static_from
        flat = [int(v) for v in selected.reshape(-1).tolist()]
        present = sorted(set(flat))
        load = [0] * ranks
        for expert in present:
            load[expert // size] += 1
        if balance:
            x = balance_ring(load)[1]
        else:
            x = [
                sum(1 for e in present if e // size == b and e % size >= static_from)
                for b in range(ranks)
            ]
        moved = set()
        for b in range(ranks):
            in_block = [e for e in present if e // size == b]
            moved.update(sorted(in_block, reverse=True)[: x[b]])
        local = []
        for expert in flat:
            owner, index = divmod(expert, size)
            runs_on = (owner + (expert in moved)) % ranks
            if runs_on != rank:
                local.append(2 * size + expert % (EXPERTS - 2 * size))
            elif owner == rank:
                local.append(index)
            else:
                local.append(size + index)
        after = [load[r] - x[r] + x[(r - 1) % ranks] for r in range(ranks)]
        device = selected.device
        return (
            torch.tensor(local, dtype=torch.int32, device=device).reshape(selected.shape),
            weights.to(torch.bfloat16),
            torch.tensor(load + after, dtype=torch.int32, device=device),
        )

    def is_valid(
        self,
        selected: torch.Tensor,
        weights: torch.Tensor,
        rank: int,
        balance: bool = True,
        static_from: Optional[int] = None,
        ranks: int = RANKS,
        half: bool = False,
        meta_tile: Optional[int] = None,
        bf16: bool = False,
    ) -> None:
        """Inputs the kernel would read past or misplace without an error."""
        assert meta_tile is None or (not half and meta_tile in (8, 16, 32, 64)), (
            "prerouted tables: the two-window call, 8..64-token tiles"
        )
        assert not half or ranks == 4, "the half window is a tep4 placement"
        assert ranks in RING_SIZES, f"ranks must be one of {sorted(RING_SIZES)}, got {ranks}"
        block = block_of(ranks)
        static_from = block if static_from is None else static_from
        assert selected.is_cuda and selected.dtype == torch.int32 and selected.is_contiguous(), (
            "selected must be contiguous int32 on the device; the kernel reads raw words"
        )
        assert selected.ndim == 2 and selected.shape[1] == TOP_K, (
            f"selected must be [M, {TOP_K}], got {tuple(selected.shape)}"
        )
        assert 0 < selected.numel() <= MAX_SLOTS, (
            f"one program covers at most {MAX_SLOTS} slots (M <= {MAX_SLOTS // TOP_K}), got {selected.numel()}"
        )
        assert weights.dtype == torch.float32 and weights.is_contiguous(), (
            "weights must be contiguous float32"
        )
        assert weights.shape == selected.shape, "weights and selected must have one shape"
        assert 0 <= static_from <= block, f"static_from must be in [0, {block}]"
        assert 0 <= rank < ranks, f"rank must be in [0, {ranks}), got {rank}"


ring_buddy_assign = RingBuddyAssign()
