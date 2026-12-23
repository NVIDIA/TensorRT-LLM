# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""The MoE router logits as each rank's expert columns plus a multicast all-gather, in one kernel.

Its one caller, ``kernels/router_gemm/router.py``, imports it on its first served call, never at
import: importing it at module level changed a TP4 context engine's first tokens (6 of 256
near-ties, deterministic) although no TP4 call reaches it. The kernel is NVRTC CUDA
(``extern "C" tp_router_push``), so its name does not depend on this path.

The kernel was written for TP16, where the ``router_gemm`` fast path runs the stock BF16x3 split-K
router GEMM over the whole replicated FP32 ``[256, 8192]`` weight on every rank, then its split-K
sum (8.9 + 3.9 us a layer at bs16 in a 16-rank trace); a 16-column shard per rank exchanged
through a zero-padded MNNVL FP32 all-reduce took 7.9 us. This target serves it at TP8 only (TEP16
is not a served composition; the TP8 notes are below). One kernel ``tp_router_push`` does all of
it:

* **Shard GEMM (CUDA cores, exact products).** Rank r computes experts [L r, L r + L)
  (L = 256 / ranks). The grid is one cluster of ``CL`` CTAs per 16-row block. CTA s of a cluster
  owns K range [s 8192/CL, (s+1) 8192/CL). Thread (row, expert group) accumulates
  ``fma(x, w, acc)`` (each product exact, one rounding per term) into 8 accumulators, 8
  consecutive K elements at a time (chains of 8192 / (CL * 8) terms), then adds them as a fixed
  tree.
* **Split reduction (cluster, deterministic).** Every CTA stores its partial into the cluster
  leader's shared memory (DSMEM); the leader adds the CL splits as a fixed pairwise tree and
  multiplies by the metap multiplier in FP32.
* **Exchange (Lamport, multicast).** The leader stores its ``[16, L]`` logits once to the
  multicast address of every rank's gather slot (buffer, row, L r + e), polls the block's full
  ``[16, 256]`` rows (stale-only, all loads in flight), writes the sentinel back and stores the
  logits. Sentinel: 0xFFFFFFFF (a NaN); published NaNs are canonicalized to 0x7FC00000. Buffer
  parity: a per-row-block call counter (each call adds 1 per row block, on every rank alike).
  Every wait is on the same-index cluster of another rank, and the grid is capped at the resident
  cluster capacity, so all clusters of a call are resident at once.

Values: not the stock op's bits (another K split and summation order); both accumulate exact
products in FP32, so routing can differ only where two ranked scores are within FP32 rounding:
numerics- and drift-gated. A row's logits do not depend on the call's other rows, every rank
holds the same bits, and a call is deterministic.

Armed by ``configure(tep8_push=True)`` (the ``tep8_router_push`` lever) on a TP8 mapping, for
calls of ``TEP8_MIN_ROWS`` (``tep8_min_rows``) to ``TEP8_MAX_ROWS`` rows
(``kernels/router_gemm/router.py`` asks ``logits``, or ``logits_routed`` with step A); the
transport is created at the first eager call (collective), and a call under CUDA graph capture
before that returns None (the caller runs the stock op).

Step A (the routing fold): with ``configure(tep8_route=True)`` as well, the leader of each 16-row
block also runs the routing method's ``_full_routing_kernel`` on the block's logits, bit for bit
(build ``ROUTE``): per row a warp takes 8 experts per lane, ``scores = sigmoid(logit)`` as Triton
lowers ``tl.sigmoid`` at FP32 (``ex2.approx.f32`` of ``-x * log2e``, ``1 + e``,
``div.full.f32``), ``ranked = scores + bias`` with signed zeros made equal, the top 8 of the key
``(ordered(ranked), 255 - expert)`` (largest first, ties to the lowest expert id) in eight warp
arg-max rounds, the picked unbiased scores summed in the routing kernel's order
``((p0+p1)+(p4+p5))+((p2+p3)+(p6+p7))`` (its tree for a [256] FP32 sum at two elements per
thread), and ``div.rn`` by ``sum + eps``. It writes the ``int32 [rows, 8]`` selected experts and
``FP32 [rows, 8]`` weights the routing memo then holds (``kernels/router_gemm/router.py``), so the
step's ``routing_method.apply`` calls return them without launching ``_full_routing_kernel``.
Without ``tep8_route`` the build has none of it (every addition sits under ``#if ROUTE``).

Step A v2: calls of at most ``ROUTE_ROW_MAX`` rows (64, bs8) route per row: the non-leader CTAs
of each cluster (15 at CL 16) stay past the cluster barrier, take the buffer parity from the
cluster's call counter, and every CTA polls its own row (64 threads, one vector each), computes
the row's 256 scores and ordered keys one per thread, and warp 0 runs the same selection rounds and
writes the row (v1 routed 16 rows per leader CTA, two per warp). Above the threshold the call is
v1's. The non-leaders' longer life holds their shared memory a few microseconds more, which is why
the larger calls (where the pool branch is co-critical) keep v1.

At TP8 (two trays of one NVLink domain):

* ``WORLD 8``: rank r computes experts [32 r, 32 r + 32) as NEG = 2 expert-group clusters per
  16-row block.
* Cluster size ``TEP8_CLUSTER`` (8: 1024 of K per CTA, 64 CTAs at 64 rows, so the pool GEMM's 128
  whole-SM CTAs start beside it). Every CTA still adds a contiguous power-of-two run of the same K
  tree, so the logits are the TP16 build's bits exactly (any CL, any WORLD).
* Step A v2 (per-row routing) whenever NEG x CL == 16: CTA (expert group g, cluster rank c) routes
  row 16 rb + g CL + c, so each row is routed once, by one CTA, with the same epilogue (TP16:
  g = 0, CL = 16, unchanged).
* The v1 routing tile needs [16][256] floats: ``red`` is sized max(CL x 256, 16 x 256) (unchanged
  at CL 16).
* CL16 band (``tep8_cl16_max_rows``, the ``tep8_router_push`` lever's ``CL16_MAX_ROWS``, 0 = off):
  calls of up to that many rows run 16-CTA clusters (512 of K per CTA, half the per-CTA GEMM and
  tiles); same K tree, so the same bits. NEG x CL is then 32, so step A v2 routes in expert group
  0's cluster only (CTA c: row 16 rb + c; ``#if CL == BM && NEG * CL != BM``), and expert group
  1's cluster only publishes. The CL 8 builds' source is unchanged (that branch is preprocessed
  out for them). Why (nsys, 8 ranks at bs12/16 and rank 0 at bs3/4/8): the push waits on its
  peers for ~0.2 us (its predecessor is itself a cross-rank hop); its ~8 us at 24..64 rows is
  its own latency chain, at 16 rows per CTA whatever the call's rows.
"""

from __future__ import annotations

import ctypes
import os
from typing import Dict, Optional, Tuple

import torch

EXPERTS = 256
HIDDEN = 8192
#: Rows the gather buffer and every build are laid out for (``-DMAX_ROWS``).
MAX_ROWS = 384
#: A build's default cluster size (CL 16, the TP16 layout's).
CLUSTER = 16
#: TP8: the most rows a call may carry (capped at ``MAX_ROWS``) and the cluster size.
TEP8_MAX_ROWS = 128
TEP8_CLUSTER = 8
#: The most ``configure``'s ``tep8_max_rows`` may set (``TEP8_MAX_ROWS``), and the v2 band's
#: cap (``tep8_route_row_max``: the 128 rows measured).
#: Not MAX_ROWS: above 256 rows no plain build keeps every cluster resident (clusters =
#: ceil(rows / bm) x expert groups exceed the resident limit), so a 384-row push fails at capture. Lifting it needs a narrower build.
TEP8_WIDE_LIMIT = 256
TEP8_V2_LIMIT = 128
#: (``configure``'s ``tep8_route_wide_v2``; the ``tep8_router_push`` lever's ROUTE_WIDE_V2) calls above
#: ``TEP8_V2_LIMIT`` rows take a v2-only routed build (``-DV2_ONLY``: every CTA routes its row; no v1 [BM][E] tile, so
#: 2 CTAs per SM like the plain build): the v1 routed build (1 CTA per SM at 120.8 KiB) cannot keep the
#: 24 / 32 clusters of 192 / 256 rows resident at once, so those calls ran the routing method's separate kernel
#: (3.2 / 5.0 us per layer on the critical path). Same bits (v2 = v1 = _full_routing_kernel).
TEP8_ROUTE_WIDE_V2 = False
#: (``configure``'s ``tep8_route_wide_v2_min_rows``; the lever's ROUTE_WIDE_V2_MIN_ROWS) the fewest rows the
#: v2-only wide build takes; 129..(this - 1)-row calls keep the v1 routed build (same bits). Default 129: all.
TEP8_ROUTE_WIDE_V2_MIN_ROWS = TEP8_V2_LIMIT + 1

#: Settings (``configure``): the push at TP8 (``_TEP8_PUSH``), the fewest rows it takes
#: (``TEP8_MIN_ROWS``), step A on top of it (``_TEP8_ROUTE``) and the CL16 band
#: (``TEP8_CL16_MAX_ROWS``).
_TEP8_PUSH = False
TEP8_MIN_ROWS = 9
_TEP8_ROUTE = False
#: TP8 CL16 band: calls of at most this many rows (0: none) run the 16-CTA-cluster builds
#: (``TEP8_CL16_CLUSTER``): 512 of K per CTA instead of 1024, so each CTA's FP32-FMA shard GEMM,
#: weight tile and activation tile halve, on twice the CTAs (64 at 32 rows, the CL 8 count at 64
#: rows). The K tree is the same (module docstring: any CL), so the logits, the routing and the
#: exchange protocol (gather layout, per-(row block, expert group) counters) are the CL 8 build's:
#: a rank may run either build on any call. With step A, per-row routing (v2) runs in expert group
#: 0's cluster (CTA c: row 16 rb + c); expert group 1's cluster only publishes. Capped at
#: ``ROUTE_ROW_MAX`` (v2's band). An nsys trace has the push on the router
#: critical path at 17..32 rows (pool branch ~4 us shorter) but co-critical with the pool GEMM +
#: publication at 64 rows (0.9 us slack, and 128 CL16 CTAs + the 128-CTA pool GEMM exceed the 212
#: SMs), hence a band from the bottom.
TEP8_CL16_MAX_ROWS = 0
#: TP8 CL16 band floor (``configure``'s ``tep8_cl16_min_rows``, the lever's ``CL16_MIN_ROWS``): calls of fewer rows keep
#: the CL 8 build (same bits). 1 (default): the band starts at the push's fewest rows. Why (max_batch_size 16,
#: CL16_MAX_ROWS 64): CL16 cost +0.041 ms per step at 32 rows (bs4, both pairs, null 0.001), so 33 keeps bs4 on CL 8.
TEP8_CL16_MIN_ROWS = 1
TEP8_CL16_CLUSTER = 16
#: TP8 v2 band (``configure``'s ``tep8_route_row_max``): routed calls of at most this many rows route
#: per row in every CTA (v2), larger ones in the row-block leader (v1). The routed build is compiled
#: with it (``-DROUTE_ROW_MAX``). Default ``ROUTE_ROW_MAX`` (64), the band served before; up to
#: ``TEP8_MAX_ROWS`` (128). Both epilogues are ``_full_routing_kernel`` bit for bit, so the band moves
#: only time. Why (nsys): the push is flat at ~8.0 us a layer up to 64 rows (v2) and
#: ~11.2 us from 65 rows (72: rank 0; 96 / 128: 8 ranks, own work 10.9 us): the
#: step is v1's epilogue (one CTA polls and routes its block's 16 rows) not the grid (64 -> 80
#: CTAs). v1 was kept above 64 rows because v2's non-leaders hold their shared memory a few
#: microseconds longer while the pool GEMM (160 / 192 / 256 CTAs at 72 / 96 / 128 rows) wants SMs:
#: the pool branch (pool GEMM + publication) ends 4.6 / 3.3 / 1.4 us before the ring buddy at
#: bs9 / 12 / 16, so v2's ~3 us is on the critical path at bs9-12 and capped at ~1.4 us at bs16.
TEP8_ROUTE_ROW_MAX = 64

#: RSEL: routed builds take -DRSEL=1 (the per-row epilogue's warp-0 route select: same keys, same order,
#: same weights; bitwise by construction). MUSESPARK_OPEN_TEP8_ROUTE_RSEL=1; default off = the served epilogue.
_RSEL = os.environ.get("MUSESPARK_OPEN_TEP8_ROUTE_RSEL", "0") == "1"
_RSEL_LOGGED = [False]
#: TP8 v2 rows per CTA (``configure``'s ``tep8_route_rows_per_cta``): 1 (default) routes one row in each
#: of a block's NEG x CL = 16 CTAs; 2 (the CL 8 routed build compiled with ``-DROW_PAIRS=1``) routes two
#: rows in each of expert group 0's 8 CTAs while expert group 1's non-leaders leave after the split
#: exchange: half the push's CTAs stay resident through the poll and the routing (40 / 48 / 64 at 72 /
#: 96 / 128 rows instead of 80 / 96 / 128), the hedge for v2 past 64 rows next to the 160..256-CTA
#: pool GEMM; each CTA polls and routes its second row after its first. Same per-row epilogue, so the
#: same bits. By GPU stage (32 rows, CL 8, plain build), the poll for the peers and v1's
#: 16-row epilogue, not the GEMM, are what 65..128 rows can lose.
TEP8_ROUTE_ROWS_PER_CTA = 1
#: TP8 early dependents trigger (``configure``'s ``tep8_early_trigger``, the ``tep8_router_push`` lever's
#: ``RB_CUDA``): the routed builds are compiled with ``-DEARLY_TRIGGER=1``, so every CTA executes
#: ``griddepcontrol.launch_dependents`` right after its dependency wait instead of at its end: the push's
#: PDL dependent, the ring-buddy placement (``ring_buddy_cuda.rb_tables``, whose first statement is
#: ``griddepcontrol.wait``), is launched while the push runs (all of the push's CTAs are resident by then:
#: the trigger fires once every CTA has executed it) and waits on-chip for the push's completion and
#: memory flush, so its launch and prologue leave the router path. Values unchanged (a dependent still
#: reads nothing before its wait; its loads of the push's outputs must not be read-only ones, e.g. through
#: ``const __restrict__`` pointers, which the compiler may issue as ``ld.global.nc`` above the wait: the
#: 8-rank gate caught rb_tables doing so). nsys (rank 0): today the ring buddy starts 0.7 us before
#: the push ends at 64 rows (v2: each routing CTA triggers after its row) and at its end from 65 rows (v1:
#: the leader triggers last).
TEP8_EARLY_TRIGGER = False
#: ``configure``'s ``tep8_early_trigger_min_rows`` (the lever's EARLY_TRIGGER_MIN_ROWS): the fewest rows of a routed call
#: that runs the early-trigger build; fewer rows run a second routed build compiled without it (the served trigger,
#: ``route_build_for``). 1 (default): every call. Same bits either way (the trigger moves launch timing only).
#: Measured (ms/step): EARLY at 64 rows -0.075, at 48 rows +0.025.
TEP8_EARLY_TRIGGER_MIN_ROWS = 1
#: In-server bits gate (default off; eager arms only, never under capture): MUSESPARK_OPEN_PUSH_SHADOW=1 runs
#: every routed call the CL16 band takes twice, the CL 8 routed build into scratch first and then the CL16 build into the
#: call's outputs, and compares logits, selection and weights bit for bit (``[push_shadow]`` log lines with per-rank
#: totals). Both runs use the exchange on every rank in the same order (rank-uniform: settings and the row count).
_PUSH_SHADOW = os.environ.get("MUSESPARK_OPEN_PUSH_SHADOW", "0") == "1"
#: The tcx build (BF16x3 tensor-core GEMV, W split in registers pre-wait, cp.async X; numerics: a reordered BF16x3
#: accumulation, validated at 9..224 rows) for routed TP8 CL 8 calls of
#: __MIN_ROWS..__MAX_ROWS rows.
_TCX_ON = os.environ.get("MUSESPARK_OPEN_ROUTER_TCX", "0") == "1"
_TCX_MIN_ROWS = int(os.environ.get("MUSESPARK_OPEN_ROUTER_TCX__MIN_ROWS", "9") or 9)
_TCX_MAX_ROWS = int(os.environ.get("MUSESPARK_OPEN_ROUTER_TCX__MAX_ROWS", "64") or 64)
_TCX_EXTRA = ("-DTC=1", "-DV2_ONLY=1", "-DTCR=1", "-DTCRX=1")
_SHADOW_TOTALS = {"calls": 0, "rows": 0, "diff_elems": 0, "diff_calls": 0}

#: Every TP8 build (plain, routed, v2-only wide, CL16 band, timed) computes its shard GEMM on the tensor cores with
#: bulk-copy staging (``-DTC=1``: BF16x3 ``mma.sync``, the FP32 weight split exactly into three BF16 terms, FP32
#: accumulation) at the TP8 K split (KC 1024 at CL 8, 512 at CL 16). The staging fits the FMA layout's shared memory,
#: so every build keeps its resident-cluster capacity. Other logit bits than the FMA K tree (the tensor cores'
#: summation order): numeric.
#: ``-DTC_PHASES=1``: the whole CTA K range staged and multiplied in one phase (warp w takes K [w KW, (w + 1) KW) of
#: KC), the TP8 builds' K order; the ``MUSESPARK_OPEN_ROUTER_TCX`` / two-phase builds keep ``TC_PHASES`` 2.
#: ``MUSESPARK_OPEN_TEP8_ROUTER_TC_DEFAULT=0`` (default 1): the TP8 builds keep the FMA K tree (no ``-DTC``); BF16x3
#: then runs only where ``MUSESPARK_OPEN_ROUTER_TCX`` / ``extra`` asks for it. Builds whose ``extra`` already
#: carries ``-DTC=`` take their own TC options only.
TEP8_TC_EXTRA: Tuple[str, ...] = ("-DTC=1", "-DTC_PHASES=1")
TEP8_TC_DEFAULT = os.environ.get("MUSESPARK_OPEN_TEP8_ROUTER_TC_DEFAULT", "1").strip() != "0"


def tep8_extra(world: int) -> Tuple[str, ...]:
    """The TP8 builds' extra NVRTC options (``TEP8_TC_EXTRA``); none at other worlds."""
    return TEP8_TC_EXTRA if world == 8 else ()


def configure(
    *,
    tep8_push: bool = False,
    tep8_min_rows: int = 9,
    tep8_route: bool = False,
    tep8_cl16_max_rows: int = 0,
    tep8_cl16_min_rows: int = 1,
    tep8_route_row_max: int = 64,
    tep8_route_rows_per_cta: int = 1,
    tep8_early_trigger: bool = False,
    tep8_early_trigger_min_rows: int = 1,
    tep8_max_rows: int = 128,
    tep8_route_wide_v2: bool = False,
    tep8_route_wide_v2_min_rows: int = TEP8_V2_LIMIT + 1,
) -> None:
    """Set whether and where the push serves TP8 router calls.

    ``lever_settings.apply`` sets them from the model's plan before any install; the defaults
    leave every call on the caller's op.

    Args:
        tep8_push: the ``tep8_router_push`` lever: TP8 router calls of ``tep8_min_rows`` to
            ``TEP8_MAX_ROWS`` rows run the push.
        tep8_min_rows: the fewest rows a call takes the push at.
        tep8_route: step A: the push also writes the routing method's selection and weights.
        tep8_cl16_max_rows: the push's calls of at most this many rows run the CL16 builds
            (``TEP8_CL16_MAX_ROWS``; 0, the default: none; at most ``ROUTE_ROW_MAX``).
        tep8_cl16_min_rows: the band's fewest rows (``TEP8_CL16_MIN_ROWS``; 1, the default .. ``ROUTE_ROW_MAX``).
        tep8_route_row_max: the routed build's v2 band (``TEP8_ROUTE_ROW_MAX``):
            ``ROUTE_ROW_MAX`` (64, the default) .. ``TEP8_MAX_ROWS`` (128).
        tep8_route_rows_per_cta: v2's rows per CTA (``TEP8_ROUTE_ROWS_PER_CTA``): 1 (default) or 2.
        tep8_early_trigger: the routed builds trigger their PDL dependents right after the dependency
            wait (``TEP8_EARLY_TRIGGER``; off by default).
        tep8_early_trigger_min_rows: with it, the fewest rows of a routed call that takes the early-trigger
            build (``TEP8_EARLY_TRIGGER_MIN_ROWS``; 1, the default .. ``TEP8_WIDE_LIMIT``).
        tep8_max_rows: the most rows a TP8 call takes the push at (``TEP8_MAX_ROWS``): 128
            (default, the band served before) .. ``TEP8_WIDE_LIMIT`` (256, 17..32 requests; the gather
            buffer and every build are laid out for ``MAX_ROWS`` = 384). 129.. rows route in the
            row-block leader (v1) unless ``tep8_route_row_max`` reaches them; a call whose clusters a
            build cannot keep resident stays on the caller's op (``build_for``).

    Raises:
        ValueError: if ``tep8_cl16_max_rows`` is outside 0..``ROUTE_ROW_MAX``, ``tep8_cl16_min_rows`` outside
            1..``ROUTE_ROW_MAX``, or
            ``tep8_route_row_max`` outside ``ROUTE_ROW_MAX``..``TEP8_MAX_ROWS``, or
            ``tep8_route_rows_per_cta`` not 1 or 2 (nothing is set).
    """
    global \
        _TEP8_PUSH, \
        TEP8_MIN_ROWS, \
        _TEP8_ROUTE, \
        TEP8_CL16_MAX_ROWS, \
        TEP8_CL16_MIN_ROWS, \
        TEP8_ROUTE_ROW_MAX
    global TEP8_ROUTE_ROWS_PER_CTA, TEP8_EARLY_TRIGGER, TEP8_MAX_ROWS, TEP8_EARLY_TRIGGER_MIN_ROWS
    if not 1 <= int(tep8_early_trigger_min_rows) <= TEP8_WIDE_LIMIT:
        raise ValueError(
            f"tep8_early_trigger_min_rows is 1..{TEP8_WIDE_LIMIT}, got {tep8_early_trigger_min_rows!r}"
        )
    if not 128 <= int(tep8_max_rows) <= TEP8_WIDE_LIMIT:
        raise ValueError(f"tep8_max_rows is 128..{TEP8_WIDE_LIMIT}, got {tep8_max_rows!r}")
    if not TEP8_V2_LIMIT < int(tep8_route_wide_v2_min_rows) <= TEP8_WIDE_LIMIT:
        raise ValueError(
            f"tep8_route_wide_v2_min_rows is {TEP8_V2_LIMIT + 1}..{TEP8_WIDE_LIMIT}, "
            f"got {tep8_route_wide_v2_min_rows!r}"
        )
    if int(tep8_route_rows_per_cta) not in (1, 2):
        raise ValueError(f"tep8_route_rows_per_cta is 1 or 2, got {tep8_route_rows_per_cta!r}")
    cl16 = int(tep8_cl16_max_rows)
    if not 0 <= cl16 <= ROUTE_ROW_MAX:
        raise ValueError(f"tep8_cl16_max_rows is 0..{ROUTE_ROW_MAX}, got {tep8_cl16_max_rows!r}")
    cl16_min = int(tep8_cl16_min_rows)
    if not 1 <= cl16_min <= ROUTE_ROW_MAX:
        raise ValueError(f"tep8_cl16_min_rows is 1..{ROUTE_ROW_MAX}, got {tep8_cl16_min_rows!r}")
    v2 = int(tep8_route_row_max)
    if not ROUTE_ROW_MAX <= v2 <= TEP8_V2_LIMIT:
        raise ValueError(
            f"tep8_route_row_max is {ROUTE_ROW_MAX}..{TEP8_V2_LIMIT}, got {tep8_route_row_max!r}"
        )
    TEP8_ROUTE_ROW_MAX = v2
    TEP8_ROUTE_ROWS_PER_CTA = int(tep8_route_rows_per_cta)
    TEP8_EARLY_TRIGGER = bool(tep8_early_trigger)
    TEP8_EARLY_TRIGGER_MIN_ROWS = int(tep8_early_trigger_min_rows)
    _TEP8_PUSH = bool(tep8_push)
    TEP8_MIN_ROWS = int(tep8_min_rows)
    _TEP8_ROUTE = bool(tep8_route)
    TEP8_CL16_MAX_ROWS = cl16
    TEP8_CL16_MIN_ROWS = cl16_min
    TEP8_MAX_ROWS = int(tep8_max_rows)
    global TEP8_ROUTE_WIDE_V2, TEP8_ROUTE_WIDE_V2_MIN_ROWS
    TEP8_ROUTE_WIDE_V2 = bool(tep8_route_wide_v2)
    TEP8_ROUTE_WIDE_V2_MIN_ROWS = int(tep8_route_wide_v2_min_rows)


def route_extra(world: int, cluster: int, early: bool = True) -> Tuple[str, ...]:
    """The routed build's extra NVRTC options: ``-DROW_PAIRS=1`` for v2 in row pairs (TP8 at CL 8 only),
    ``-DEARLY_TRIGGER=1`` for the early dependents trigger (TP8, any CL; ``early`` False: never, the
    build of the calls below ``TEP8_EARLY_TRIGGER_MIN_ROWS``)."""
    extra: Tuple[str, ...] = ()
    if TEP8_ROUTE_ROWS_PER_CTA == 2 and world == 8 and cluster == 8:
        extra += ("-DROW_PAIRS=1",)
    if early and TEP8_EARLY_TRIGGER and world == 8:
        extra += ("-DEARLY_TRIGGER=1",)
    return extra


def layout_extra(eg: int = 16, parts: int = 8) -> Tuple[str, ...]:
    """A build's tile-layout NVRTC options: none for the served layout (16 experts per cluster tile, 8 K parts per
    CTA, 4 x 2 logits per thread); an EG8 build (``eg`` 8) adds ``-DEGW=8`` and its part count and logit block
    (``parts`` 8: 4 x 1 logits per thread; 16: 4 x 2). Every layout adds each logit's products in the same K tree
    (module docstring), so every build computes the same bits."""
    if (int(eg), int(parts)) == (16, 8):
        return ()
    if int(eg) != 8 or int(parts) not in (8, 16):
        raise ValueError(
            f"tp_router_push: layouts are (16, 8), (8, 8) or (8, 16), got ({eg}, {parts})"
        )
    ebl = 16 * int(eg) * int(parts) // THREADS // 4
    return (f"-DEGW={int(eg)}", f"-DPARTS={int(parts)}", "-DRBLK=4", f"-DEBLK={ebl}")


def cl16_takes(rows: int) -> bool:
    """Whether a TP8 push call of ``rows`` rows runs the CL16 builds (when they are built and keep the call's
    clusters resident; else the CL 8 build runs it, with the same bits). Rank-uniform: settings and the row count."""
    return _TEP8_PUSH and max(1, TEP8_CL16_MIN_ROWS) <= rows <= TEP8_CL16_MAX_ROWS


BUFFERS = 2
THREADS = 256
SENTINEL_I32 = -1


TOP_K = 8
#: Step A v2: calls of at most this many rows route per row in every CTA of the cluster; v1 above
#: (the default of ``TEP8_ROUTE_ROW_MAX``, which the routed build compiles with, and the CL16 band's cap).
ROUTE_ROW_MAX = 64


def armed() -> bool:
    """Whether the push serves this process's router calls (TP8 calls; ``tep8_push``)."""
    return _TEP8_PUSH


def route_armed() -> bool:
    """Step A: the push also writes the routing method's selection and weights (``tep8_route``)."""
    return _TEP8_PUSH and _TEP8_ROUTE


def gather_bytes(max_rows: int = MAX_ROWS) -> int:
    return BUFFERS * max_rows * EXPERTS * 4


SRC = r"""
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#ifndef WORLD
#define WORLD 16
#endif
#ifndef CL
#define CL 16
#endif
#ifndef MAX_ROWS
#define MAX_ROWS 384
#endif
#ifndef SUB
#define SUB 4          // exact-product FMAs per leaf of the K tree
#endif
#define HID 8192
#define E 256
#define L (E / WORLD)  // experts of this rank
// (EP32_BENCH) WORLD 32: one 8-expert cluster tile per row block (EG 8), 2-row thread blocks (RB 2) so the 256 threads
// still cover the tile; the K tree of every logit is unchanged, so the logits are the other builds' bits
#ifndef EGW
#if L < 16
#define EGW L          // experts per cluster tile (WORLD 32)
#else
#define EGW 16         // (EG8 band builds: 8) experts per cluster tile
#endif
#endif
#define EG EGW         // experts per cluster tile
#define NEG (L / EG)   // expert groups (clusters) per row block: 1 at TP16 / WORLD 32, 4 at TP4
#define BM 16          // rows per cluster tile
#define NL (BM * EG)   // logits per cluster tile: 256 (128 at WORLD 32)
#define NT 256         // threads per CTA
#ifndef PARTS
#define PARTS 8        // (EG8 band builds: 8 or 16)
#endif
#define P PARTS        // contiguous K parts of a CTA (adjacent lanes), combined by shuffles
#ifndef RBLK
#if L < 16
#define RBLK 2         // (EP32_BENCH) WORLD 32
#else
#define RBLK 4
#endif
#endif
#ifndef EBLK
#define EBLK 2
#endif
#define RB RBLK        // rows of a thread's logit block
#define EB EBLK        // experts of a thread's logit block
#define KC (HID / CL)  // K per CTA
#define KP (KC / P)    // K per part
#define NCH (KP / 8)   // 8-element chunks per part
#define QW (KP + 4)    // padded weight part (floats): the 8 parts of an expert hit disjoint banks
#define QX (KP + 8)    // padded activation part (BF16): the 8 parts of a row hit disjoint banks
#define SENT 0xFFFFFFFFu
#ifndef TIMING
#define TIMING 0
#endif
#if TIMING
#define STAMP(i) do { if (t == 0) { u64 g_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g_)); tmv[i] = g_; } } while (0)
#define MFS_TP6 (&tmv[6])
#ifndef PSRING
#define PSRING 0
#endif
#if PSRING
#define PS_CAPR 384
#define FLUSH() do { if (t == 0 && blockIdx.x == 0 && timing) { \
    const u32 reg_ = (u32)(((rows + 7) / 8) & 31); \
    const u32 sl_ = atomicAdd(reinterpret_cast<unsigned int*>(timing) + reg_, 1u) % PS_CAPR; \
    u64* rec_ = timing + 16 + ((u64)reg_ * PS_CAPR + sl_) * 10; \
    u64 g9_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g9_)); \
    for (int i_ = 0; i_ < 8; ++i_) rec_[i_] = tmv[i_]; rec_[8] = (u64)rows; rec_[9] = g9_; } } while (0)
#else
#define FLUSH() do { if (t == 0 && timing) { for (int i_ = 0; i_ < 8; ++i_) timing[blockIdx.x * 8 + i_] = tmv[i_]; } } while (0)
#endif
#else
#define STAMP(i) do { } while (0)
#define MFS_TP6 ((u64*)nullptr)
#define FLUSH() do { } while (0)
#endif
static_assert(L % EG == 0 && (NCH & (NCH - 1)) == 0 && NT == (NL / (RB * EB)) * P && 8 % SUB == 0 && NL <= NT, "layout");
constexpr int ilog2(int n) { return n <= 1 ? 0 : 1 + ilog2(n / 2); }
static_assert(ilog2(NCH) < 6, "K tree depth");
#ifndef ROUTE
#define ROUTE 0
#endif
#ifndef ROUTE_LAB
#define ROUTE_LAB 0
#endif
#ifndef ROW_PAIRS
#define ROW_PAIRS 0
#endif
#ifndef KHALF
#define KHALF 0  // the CTA's K range staged in two halves (half the tiles' shared memory)
#endif
#if KHALF
#define KPH (KP / 2)   // K per part per phase
#define QXH (KPH + 8)  // padded activation part of one phase (BF16)
#define QWH (KPH + 4)  // padded weight part of one phase (floats)
#endif
#ifndef EARLY_TRIGGER
#define EARLY_TRIGGER 0
#endif
#if ROUTE
// The weight sum's shuffle partners (element xor distances), the routing kernel's tree for a [256] FP32 sum with 2
// elements per thread: ((p0+p1)+(p4+p5))+((p2+p3)+(p6+p7)). The lab build can try other orders.
#ifndef TREE_S0
#define TREE_S0 1
#endif
#ifndef TREE_S1
#define TREE_S1 4
#endif
#ifndef TREE_S2
#define TREE_S2 2
#endif
#define TOP_K 8
#define ROUTE_PARAMS , const float* bias, float eps, int* sel, float* wts
// tl.sigmoid at FP32, as Triton lowers it: 1 / (1 + exp(-x)), exp(y) = ex2.approx.f32(y * log2e), "/" = div.full.f32
__device__ __forceinline__ float sig_tri(float x) {
  const float y = __fmul_rn(-x, 1.44269504088896340736f);
  float e, s;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(y));
  const float d = __fadd_rn(1.0f, e);
  asm("div.full.f32 %0, %1, %2;" : "=f"(s) : "f"(1.0f), "f"(d));
  return s;
}
// _full_routing_kernel (EXPERTS 256, TORCH_ORDER off) on the [BM][E] logits tile lgb (shared), rows row0.. of the call.
// Warp w takes rows w and w + NW together (interleaved, independent chains); lane l holds experts l + 32 j. The top 8
// in 8 rounds of two warp reductions in hardware: the largest ordered ranked score (REDUX.MAX), then the lowest expert
// id among the lanes holding it (REDUX.MIN), which is the kernel's (score, 255 - id) order. Writes sel / wts rows
// [row0, min(row0 + BM, rows)).
#define NW (NT / 32)
#define RPW (BM / NW)  // rows per warp
static_assert(BM % NW == 0, "rows per warp");
__device__ __forceinline__ void route_block(const float* lgb, const float* bias_s, float eps, int row0, int rows,
                                            int* sel, float* wts, int t) {
  const int warp = t >> 5, lane = t & 31;
  if (row0 + warp >= rows) return;  // warp-uniform: the warp's first row is past the call (so are the others)
  u32 ord[RPW][8];
#pragma unroll
  for (int q = 0; q < RPW; ++q) {
    const float* rowp = lgb + (warp + q * NW) * E;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int e = lane + 32 * j;
      float r = __fadd_rn(sig_tri(rowp[e]), bias_s[e]);
      r = r == 0.0f ? 0.0f : r;  // signed zeros equal before the id tie-break
      const u32 b = __float_as_uint(r);
      ord[q][j] = (b >> 31) ? ~b : (b ^ 0x80000000u);
    }
  }
  u32 taken[RPW];
  int myid[RPW];
#pragma unroll
  for (int q = 0; q < RPW; ++q) { taken[q] = 0; myid[q] = 0; }
#pragma unroll
  for (int k = 0; k < TOP_K; ++k) {
    u32 lb[RPW], lj[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q) {  // this lane's best remaining: largest ord, the lowest j on a tie
      lb[q] = 0; lj[q] = 8;
#pragma unroll
      for (int j = 7; j >= 0; --j)
        if (!((taken[q] >> j) & 1u) && (lj[q] == 8 || ord[q][j] >= lb[q])) { lb[q] = ord[q][j]; lj[q] = j; }
    }
    u32 m[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q) m[q] = __reduce_max_sync(0xffffffffu, lb[q]);
    u32 id[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q)
      id[q] = __reduce_min_sync(0xffffffffu, lb[q] == m[q] ? (u32)(lane + 32 * (int)lj[q]) : 0xffffffffu);
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
      if ((int)(id[q] & 31u) == lane) taken[q] |= 1u << (id[q] >> 5);
      if (lane == k) myid[q] = (int)id[q];
    }
  }
#pragma unroll
  for (int q = 0; q < RPW; ++q) {
    const int rr = warp + q * NW, grow = row0 + rr;
    const float* rowp = lgb + rr * E;
    const float p = lane < TOP_K ? sig_tri(rowp[myid[q]]) : 0.0f;
    float a = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, TREE_S0));
    a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, TREE_S1));
    a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, TREE_S2));
    const float denom = __fadd_rn(a, eps);
    if (lane < TOP_K && grow < rows) {
      sel[(long long)grow * TOP_K + lane] = myid[q];
      wts[(long long)grow * TOP_K + lane] = __fdiv_rn(p, denom);
    }
  }
}
#else
#define ROUTE_PARAMS
#endif

__device__ __forceinline__ float bf_lo(u32 w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(u32 w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint4 ld_poll(const void* p) {
  uint4 q;
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
               : "l"(p) : "memory");
  return q; }
__device__ __forceinline__ void st_plain(void* p, uint4 q) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w)
               : "memory"); }
// 16-byte global -> shared copy (L2 only); src_bytes 0 zero-fills
__device__ __forceinline__ void cp16(void* sdst, const void* gsrc, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"((u32)__cvta_generic_to_shared(sdst)), "l"(gsrc), "r"(src_bytes) : "memory"); }
__device__ __forceinline__ bool stale4(uint4 q) { return (q.x == SENT) | (q.y == SENT) | (q.z == SENT) | (q.w == SENT); }
__device__ __forceinline__ u32 canon(float f) {
  const u32 b = __float_as_uint(f);
  return ((b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu)) ? 0x7fc00000u : b; }
__device__ __forceinline__ long long goff(u32 buf, int row, int col) {
  return (((long long)buf * MAX_ROWS + row) * E + col) * 4; }
#ifndef TC
#define TC 0
#endif
#if TC
// TC (TP4): the shard GEMM on the tensor cores as BF16x3 (mma.sync m16n8k16, FP32 accumulate). The FP32 weight
// splits exactly into three BF16 terms (truncations: hi = top 8 significant bits, mid = the next 8 of the remainder,
// lo = the rest, which has at most 8 significant bits), so every product x * w_part is exact and the logit is the
// tensor cores' FP32 sum of 3 x KC exact products per CTA: other bits than the FMA K tree. Staging: row-major
// [BM][XLD] BF16 activations and [EG][WLD] FP32 weights (row pads of 8 elements: the fragment loads of a warp hit
// disjoint banks); warp w takes K [w KW, (w + 1) KW) of the staged K range, then the 8 warp partials add as a fixed
// pairwise tree, logit index row x EG + expert (the FMA path's).
// The CTA's K range is staged and multiplied in TC_PHASES halves through one buffer of KH = KC / TC_PHASES (half
// the shared memory, so two CTAs fit an SM); the accumulators carry across phases. The tiles are staged by one
// thread with bulk copies (cp.async.bulk, one per weight / activation row, completing on an mbarrier).
#ifndef TC_PHASES
#define TC_PHASES 2
#endif
#define KH (KC / TC_PHASES)
// TC1P: the whole K range staged in ONE phase (W FP32 pre-wait, X post-wait); TCR: W never staged, each lane
// loads its B-fragment FP32 values pre-wait and keeps the BF16x3 split in registers. Both keep TCP's logical K order (phase 0's
// [w KW, (w+1) KW) then phase 1's), so the accumulation chains and the bits are TCP's.
#ifndef TC1P
#define TC1P 0
#endif
#ifndef TCR
#define TCR 0
#endif
// TCRX: TCR with X staged by cp.async (16 B, all threads, as the served push) instead of
// bulk copies on an mbarrier, and no mbarrier at all: tests whether the TC builds' longer cluster-sum phase comes from the async proxy.
#ifndef TCRX
#define TCRX 0
#endif
#if TC1P || TCR
#define KSTG KC
#else
#define KSTG KH
#endif
#define XLD (KSTG + 8)
#define WLD (KSTG + 8)
#define KW (KH / (NT / 32))
static_assert(KW % 16 == 0, "k16 steps per warp");
static_assert(BM == 16 && EG == 16, "one m16 tile, two n8 tiles");
__device__ __forceinline__ void mbar_init(u64* b) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"((u32)__cvta_generic_to_shared(b)) : "memory"); }
__device__ __forceinline__ void mbar_expect(u64* b, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :: "r"((u32)__cvta_generic_to_shared(b)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void bulk_g2s(void* sdst, const void* gsrc, u32 bytes, u64* b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"((u32)__cvta_generic_to_shared(sdst)), "l"(gsrc), "r"(bytes),
                  "r"((u32)__cvta_generic_to_shared(b)) : "memory"); }
__device__ __forceinline__ void mbar_wait(u64* b, u32 parity) {
  const u32 a = (u32)__cvta_generic_to_shared(b);
  u32 done = 0;
  while (!done)
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                 : "=r"(done) : "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void split3(float w, u32& h, u32& m, u32& l) {
  const u32 hb = __float_as_uint(w) & 0xffff0000u;
  const float r1 = __fsub_rn(w, __uint_as_float(hb));
  const u32 mb = __float_as_uint(r1) & 0xffff0000u;
  const float r2 = __fsub_rn(r1, __uint_as_float(mb));
  h = hb >> 16; m = mb >> 16; l = __float_as_uint(r2) >> 16;
}
__device__ __forceinline__ void mma_bf16(float* c, const u32* a, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// The staged [BM][KH] x [EG][KH] tiles into the warp's accumulators: one per (n8 tile, weight term), six independent
// MMA chains of KW / 16 steps per phase.
__device__ __forceinline__ void tc_mma(const u16* xs, const float* ws, float (&acc)[2][3][4], int t, int koff) {
  const int warp = t >> 5, lane = t & 31, g = lane >> 2, tg = lane & 3;
#pragma unroll 8
  for (int ks = 0; ks < KW; ks += 16) {
    const int k = koff + warp * KW + ks + 2 * tg;
    u32 a[4];
    a[0] = *reinterpret_cast<const u32*>(xs + g * XLD + k);
    a[1] = *reinterpret_cast<const u32*>(xs + (g + 8) * XLD + k);
    a[2] = *reinterpret_cast<const u32*>(xs + g * XLD + k + 8);
    a[3] = *reinterpret_cast<const u32*>(xs + (g + 8) * XLD + k + 8);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const float* wr = ws + (n * 8 + g) * WLD + k;
      const float2 w0 = *reinterpret_cast<const float2*>(wr), w1 = *reinterpret_cast<const float2*>(wr + 8);
      u32 h0, m0, l0, h1, m1, l1, h2, m2, l2, h3, m3, l3;
      split3(w0.x, h0, m0, l0); split3(w0.y, h1, m1, l1); split3(w1.x, h2, m2, l2); split3(w1.y, h3, m3, l3);
      mma_bf16(acc[n][0], a, l0 | (l1 << 16), l2 | (l3 << 16));
      mma_bf16(acc[n][1], a, m0 | (m1 << 16), m2 | (m3 << 16));
      mma_bf16(acc[n][2], a, h0 | (h1 << 16), h2 | (h3 << 16));
    }
  }
}
#if TCR
#define NKS (KW / 16)
// TCR: the lane's B fragments of every (phase, k16 step, n8 tile), split pre-wait: bw[ph][s][n][0..5] = lo pair, mid pair, hi pair
__device__ __forceinline__ void tcr_load(const float* w, int e0, int kb, u32 (&bw)[TC_PHASES][NKS][2][6], int t) {
  const int warp = t >> 5, lane = t & 31, g = lane >> 2, tg = lane & 3;
  float2 v0[TC_PHASES][NKS][2], v1[TC_PHASES][NKS][2];
#pragma unroll
  for (int ph = 0; ph < TC_PHASES; ++ph)
#pragma unroll
    for (int s = 0; s < NKS; ++s)
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const float* wr = w + (long long)(e0 + n * 8 + g) * HID + kb + ph * KH + warp * KW + s * 16 + 2 * tg;
        v0[ph][s][n] = *reinterpret_cast<const float2*>(wr);
        v1[ph][s][n] = *reinterpret_cast<const float2*>(wr + 8);
      }
#pragma unroll
  for (int ph = 0; ph < TC_PHASES; ++ph)
#pragma unroll
    for (int s = 0; s < NKS; ++s)
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        u32 h0, m0, l0, h1, m1, l1, h2, m2, l2, h3, m3, l3;
        split3(v0[ph][s][n].x, h0, m0, l0); split3(v0[ph][s][n].y, h1, m1, l1);
        split3(v1[ph][s][n].x, h2, m2, l2); split3(v1[ph][s][n].y, h3, m3, l3);
        bw[ph][s][n][0] = l0 | (l1 << 16); bw[ph][s][n][1] = l2 | (l3 << 16);
        bw[ph][s][n][2] = m0 | (m1 << 16); bw[ph][s][n][3] = m2 | (m3 << 16);
        bw[ph][s][n][4] = h0 | (h1 << 16); bw[ph][s][n][5] = h2 | (h3 << 16);
      }
}
// TCR MMAs: tc_mma's order (per k16 step: n 0 lo / mid / hi, n 1 lo / mid / hi), phases in order, A from the one-phase xs
__device__ __forceinline__ void tcr_mma(const u16* xs, const u32 (&bw)[TC_PHASES][NKS][2][6], float (&acc)[2][3][4], int t) {
  const int warp = t >> 5, lane = t & 31, g = lane >> 2, tg = lane & 3;
#pragma unroll
  for (int ph = 0; ph < TC_PHASES; ++ph)
#pragma unroll
    for (int s = 0; s < NKS; ++s) {
      const int k = ph * KH + warp * KW + s * 16 + 2 * tg;
      u32 a[4];
      a[0] = *reinterpret_cast<const u32*>(xs + g * XLD + k);
      a[1] = *reinterpret_cast<const u32*>(xs + (g + 8) * XLD + k);
      a[2] = *reinterpret_cast<const u32*>(xs + g * XLD + k + 8);
      a[3] = *reinterpret_cast<const u32*>(xs + (g + 8) * XLD + k + 8);
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        mma_bf16(acc[n][0], a, bw[ph][s][n][0], bw[ph][s][n][1]);
        mma_bf16(acc[n][1], a, bw[ph][s][n][2], bw[ph][s][n][3]);
        mma_bf16(acc[n][2], a, bw[ph][s][n][4], bw[ph][s][n][5]);
      }
    }
}
#endif
// This CTA's [BM][EG] partial from the warps' accumulators; returns logit t's partial (thread t).
// scratch: NT / 32 x NL floats, may alias xs / ws (written only after the barrier that ends the MMAs).
__device__ __forceinline__ float tc_finish(const float (&acc)[2][3][4], float* scratch, int t) {
  const int warp = t >> 5, lane = t & 31, g = lane >> 2, tg = lane & 3;
  __syncthreads();  // every warp is done with xs / ws before scratch (which may alias them) is written
  float* sw = scratch + warp * NL;
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int col = n * 8 + 2 * tg;
    float r[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) r[i] = __fadd_rn(acc[n][2][i], __fadd_rn(acc[n][1][i], acc[n][0][i]));  // hi + (mid + lo)
    sw[g * EG + col] = r[0];
    sw[g * EG + col + 1] = r[1];
    sw[(g + 8) * EG + col] = r[2];
    sw[(g + 8) * EG + col + 1] = r[3];
  }
  __syncthreads();
  float v[NT / 32];
#pragma unroll
  for (int w = 0; w < NT / 32; ++w) v[w] = scratch[w * NL + t];
#pragma unroll
  for (int span = 1; span < NT / 32; span *= 2)
#pragma unroll
    for (int w = 0; w < NT / 32; w += 2 * span) v[w] = __fadd_rn(v[w], v[w + span]);
  return v[0];
}
#endif
#ifndef CCX
#define CCX 0
#endif
#if CCX
// CCX: the exact CUDA-core K tree with an LDS-efficient layout. The CTA's K range is 16 parts of CPK = 64 (two per
// warp: lanes 0-15 part 2w, lanes 16-31 part 2w + 1); lane (rg = (lane & 15) >> 1, eg = lane & 1) holds rows rg, rg + 8 x experts
// eg + 2j (16 logits) over its part's 8 chunks (same SUB-FMA leaves, same 8-chunk binary counter = a balanced subtree), then
// parts 2w + 2w+1 by shfl xor 16 (= the served part w of 128) and the 8 warps by a fixed pairwise tree (= the served xor 1 / 2 / 4
// over parts): the balanced tree over the CTA's 128 chunks, hence the served bits. W rows are padded per part (CPP) and per expert
// (CWLD) so a warp's W vectors hit distinct 16-byte bank groups; X is row-major [BM][CXLD] (row pitch = 1 bank group mod 128 B).
#define CPK 64
#define NCX (CPK / 8)
#define CPP (CPK + 8)
#define CWLD (16 * CPP + 4)
#define CXLD (KC + 8)
static_assert(KC == 16 * CPK && TC == 0, "ccx: 16 parts of 64 (CL 8), CUDA cores");
#endif

#if ROUTE
// v2: calls of at most ROUTE_ROW_MAX rows route per row in each cluster CTA (CTA c: row 16 rb + c),
// v1's leader epilogue above. Poll by 64 threads (one 16-byte vector each), then one expert per thread (sigmoid, ranked,
// ordered key into shared memory), then warp 0 selects with the same REDUX rounds and writes the row.
#ifndef ROUTE_ROW_MAX
#define ROUTE_ROW_MAX 64
#endif
// V2_ONLY: every call of the build routes per row (v2; ROUTE_ROW_MAX >= the build's MAX_ROWS), so the v1 tile
// and its epilogue are compiled out: the routed build's shared memory stays the plain build's + the bias.
#ifndef V2_ONLY
#define V2_ONLY 0
#endif
// WBF16 (TP4): the v2 routing also stores each weight rounded to BF16 (round to nearest even, as
// torch's FP32 -> BF16 cast of a finite value) into the u16 array that follows the rows x TOP_K FP32 weights.
#ifndef WBF16
#define WBF16 0
#endif
#if WBF16
#define WBF16_PARAM , unsigned short* wtsb
#define WBF16_ARG , reinterpret_cast<unsigned short*>(wts + (long long)rows * TOP_K)
#else
#define WBF16_PARAM
#define WBF16_ARG
#endif
static_assert(NT == E, "one expert per thread in the per-row epilogue");
__device__ __forceinline__ u32 ld_relaxed_gpu(const u32* p) {
  u32 v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v; }
#ifndef RSEL
#define RSEL 0
#endif
#if RSEL
// RSEL: warp 0 polls and routes the row alone; the served keys, total order and weight arithmetic.
__device__ __forceinline__ void rsel_ce(unsigned long long& a, unsigned long long& b) {  // descending
  const unsigned long long x = a, y = b;
  const bool s = y > x;
  a = s ? y : x;
  b = s ? x : y;
}
__device__ __forceinline__ void route_row_cta(char* gather, u32 buf, int grow, float* out, float* scratch,
                                              const float* bias_s, float eps, int* sel, float* wts, int t, u64* tp6) {
  float* scs = scratch + 2 * E;                          // [E] unbiased scores (served slot)
  if (t >= 32) {
    asm volatile("bar.sync 1, %0;" :: "r"(NT) : "memory");  // leave at warp 0's poll done (served trigger point)
    return;
  }
  const int lane = t;
  char* gp0 = gather + goff(buf, grow, 8 * lane);
  char* gp1 = gp0 + 16;
  uint4 q0, q1;
  bool p0 = true, p1 = true;
  do {
    if (p0) { q0 = ld_poll(gp0); p0 = stale4(q0); }
    if (p1) { q1 = ld_poll(gp1); p1 = stale4(q1); }
  } while (p0 | p1);
  st_plain(gp0, make_uint4(SENT, SENT, SENT, SENT));
  st_plain(gp1, make_uint4(SENT, SENT, SENT, SENT));
  st_plain(out + (long long)grow * E + 8 * lane, q0);
  st_plain(out + (long long)grow * E + 8 * lane + 4, q1);
  __syncwarp();
  asm volatile("bar.arrive 1, %0;" :: "r"(NT) : "memory");
  if (t == 0 && tp6) { u64 g_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g_)); *tp6 = g_; }
  const u32 lw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
  const float4 b0 = *reinterpret_cast<const float4*>(bias_s + 8 * lane);
  const float4 b1 = *reinterpret_cast<const float4*>(bias_s + 8 * lane + 4);
  const float bb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  unsigned long long key[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int e = 8 * lane + j;
    const float s = sig_tri(__uint_as_float(lw[j]));
    float r = __fadd_rn(s, bb[j]);
    r = r == 0.0f ? 0.0f : r;  // signed zeros equal before the id tie-break
    const u32 b = __float_as_uint(r);
    const u32 o = (b >> 31) ? ~b : (b ^ 0x80000000u);
    key[j] = ((unsigned long long)o << 32) | (unsigned long long)(u32)(255 - e);
    scs[e] = s;
  }
  // Batcher odd-even merge sort, n = 8 (19 comparators), descending
  rsel_ce(key[0], key[1]); rsel_ce(key[2], key[3]); rsel_ce(key[4], key[5]); rsel_ce(key[6], key[7]);
  rsel_ce(key[0], key[2]); rsel_ce(key[1], key[3]); rsel_ce(key[4], key[6]); rsel_ce(key[5], key[7]);
  rsel_ce(key[1], key[2]); rsel_ce(key[5], key[6]); rsel_ce(key[0], key[4]); rsel_ce(key[3], key[7]);
  rsel_ce(key[1], key[5]); rsel_ce(key[2], key[6]);
  rsel_ce(key[1], key[4]); rsel_ce(key[3], key[6]);
  rsel_ce(key[2], key[4]); rsel_ce(key[3], key[5]);
  rsel_ce(key[3], key[4]);
  int myid = 0;
#pragma unroll
  for (int k = 0; k < TOP_K; ++k) {
    const u32 ho = (u32)(key[0] >> 32);
    const u32 he = 255u - (u32)(key[0] & 0xffffffffull);
    const u32 m = __reduce_max_sync(0xffffffffu, ho);
    const u32 id = __reduce_min_sync(0xffffffffu, ho == m ? he : 0xffffffffu);
    if (lane == k) myid = (int)id;
    if (he == id) {
#pragma unroll
      for (int j = 0; j < 7; ++j) key[j] = key[j + 1];
    }
  }
  __syncwarp();  // scs[] of every lane visible to the warp
  const float p = lane < TOP_K ? scs[myid] : 0.0f;
  float a = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, TREE_S0));
  a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, TREE_S1));
  a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, TREE_S2));
  const float denom = __fadd_rn(a, eps);
  if (lane < TOP_K) {
    sel[(long long)grow * TOP_K + lane] = myid;
    wts[(long long)grow * TOP_K + lane] = __fdiv_rn(p, denom);
  }
}
#else
__device__ __forceinline__ void route_row_cta(char* gather, u32 buf, int grow, float* out, float* scratch,
                                              const float* bias_s, float eps, int* sel, float* wts, int t, u64* tp6 WBF16_PARAM) {
  float* lgr = scratch;                                  // [E] logits
  u32* ords = reinterpret_cast<u32*>(scratch + E);       // [E] ordered ranked keys
  float* scs = scratch + 2 * E;                          // [E] unbiased scores
  if (t < E / 4) {
    char* gp = gather + goff(buf, grow, 4 * t);
    uint4 q;
    do { q = ld_poll(gp); } while (stale4(q));
    st_plain(gp, make_uint4(SENT, SENT, SENT, SENT));
    st_plain(out + (long long)grow * E + 4 * t, q);
    *reinterpret_cast<uint4*>(lgr + 4 * t) = q;
  }
  __syncthreads();
  if (t == 0 && tp6) { u64 g_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g_)); *tp6 = g_; }
  {
    const float s = sig_tri(lgr[t]);
    float r = __fadd_rn(s, bias_s[t]);
    r = r == 0.0f ? 0.0f : r;  // signed zeros equal before the id tie-break
    const u32 b = __float_as_uint(r);
    ords[t] = (b >> 31) ? ~b : (b ^ 0x80000000u);
    scs[t] = s;
  }
  __syncthreads();
  if (t >= 32) return;
  const int lane = t;
  u32 ord[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) ord[j] = ords[lane + 32 * j];
  u32 taken = 0;
  int myid = 0;
#pragma unroll
  for (int k = 0; k < TOP_K; ++k) {
    u32 lb = 0, lj = 8;
#pragma unroll
    for (int j = 7; j >= 0; --j)
      if (!((taken >> j) & 1u) && (lj == 8 || ord[j] >= lb)) { lb = ord[j]; lj = j; }
    const u32 m = __reduce_max_sync(0xffffffffu, lb);
    const u32 id = __reduce_min_sync(0xffffffffu, lb == m ? (u32)(lane + 32 * (int)lj) : 0xffffffffu);
    if ((int)(id & 31u) == lane) taken |= 1u << (id >> 5);
    if (lane == k) myid = (int)id;
  }
  const float p = lane < TOP_K ? scs[myid] : 0.0f;
  float a = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, TREE_S0));
  a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, TREE_S1));
  a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, TREE_S2));
  const float denom = __fadd_rn(a, eps);
  if (lane < TOP_K) {
    sel[(long long)grow * TOP_K + lane] = myid;
    wts[(long long)grow * TOP_K + lane] = __fdiv_rn(p, denom);
#if WBF16
    u32 wb = __float_as_uint(__fdiv_rn(p, denom));
    wb += 0x7fffu + ((wb >> 16) & 1u);
    wtsb[(long long)grow * TOP_K + lane] = (unsigned short)(wb >> 16);
#endif
  }
}
#endif  // RSEL
#endif
// A logit's K tree is one balanced binary tree over the 1024 8-element chunks of K (leaves: SUB exact-product FMAs
// from 0, the leaves of a chunk added in order; then chunks added pairwise): a thread adds its part's NCH contiguous
// chunks (binary-counter stack) for each logit of its RB x EB block, the P parts of a logit are added by shuffles
// (xor 1, 2, 4: adjacent lanes), the cluster leader adds the CL CTAs pairwise; then the multiplier. Any such split
// keeps the same tree, hence the same bits.
extern "C" __global__ void __launch_bounds__(NT)
tp_router_push(const u16* x, const float* w, float scale, float* out, u32* rbcnt, char* gather, char* gather_mc,
               int rows, int rank, u64* timing ROUTE_PARAMS) {
#if TIMING
  u64 tmv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#endif
  extern __shared__ __align__(16) unsigned char dyn[];
#if TC
  u16* xs = reinterpret_cast<u16*>(dyn);                          // [BM][XLD] BF16
  float* ws = reinterpret_cast<float*>(dyn + BM * XLD * 2);       // [EG][WLD] FP32
  static_assert(BM * XLD * 2 + EG * WLD * 4 <= BM * P * QX * 2 + EG * P * QW * 4, "TC staging fits the FMA layout");
  static_assert((XLD * 2) % 16 == 0 && (WLD * 4) % 16 == 0 && (BM * XLD * 2) % 16 == 0, "16-byte rows");
#elif CCX
  u16* xs = reinterpret_cast<u16*>(dyn);                          // [BM][CXLD] BF16
  float* ws = reinterpret_cast<float*>(dyn + BM * CXLD * 2);      // [EG][CWLD] FP32, parts at CPP pitch
#else
  u16* xs = reinterpret_cast<u16*>(dyn);                          // [BM][P][QX] BF16
#if KHALF
  float* ws = reinterpret_cast<float*>(dyn + BM * P * QXH * 2);   // [EG][P][QWH] FP32 (one phase)
#else
  float* ws = reinterpret_cast<float*>(dyn + BM * P * QX * 2);    // [EG][P][QW] FP32
#endif
#endif
#if ROUTE && V2_ONLY
  // v2-only build: no v1 routing tile; red holds the CL splits and route_row_cta's [3][E] scratch
  __shared__ __align__(16) float red[(CL * NL > 3 * E) ? CL * NL : 3 * E];
#elif ROUTE
  // the v1 routing tile ([BM][E] floats) reuses red, which CL < 16 (TP8) makes smaller than that
  __shared__ __align__(16) float red[(CL * NL > BM * E) ? CL * NL : BM * E];
#else
  __shared__ __align__(16) float red[CL * NL];
#endif
  __shared__ __align__(16) float lg[NL];
  __shared__ u32 s_buf;
#if ROUTE && !V2_ONLY
  static_assert(((CL * NL > BM * E) ? CL * NL : BM * E) >= BM * E, "the routing tile reuses red");
#endif
#if ROUTE
  __shared__ __align__(16) float bias_s[E];
#endif
  const int t = threadIdx.x, lane = t & 31;
  u32 crank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
  const int cid = blockIdx.x / CL;
  const int rb = cid / NEG, eg = cid % NEG;
  const int part = lane % P;
  const int blk = (t / 32) * (32 / P) + lane / P;     // logit block 0..31
  const int rg = blk / (EG / EB), eb = blk % (EG / EB);
  const int kb = (int)crank * KC;
  const int e0 = rank * L + eg * EG;  // first expert (row of w) of this cluster tile
  STAMP(0);
  // every CTA of the cluster is running before any DSMEM store (the matching wait comes right before them)
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#if TC
  __shared__ __align__(8) u64 tma_bar[2];
  if (!TCRX && t == 0) {
    mbar_init(&tma_bar[0]);
    mbar_init(&tma_bar[1]);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
#if TCR
  // W straight into the lane's B-fragment registers (BF16x3 split) before the dependency wait: no W tile in shared memory
  u32 bw[TC_PHASES][NKS][2][6];
  tcr_load(w, e0, kb, bw, t);
  (void)ws;
#else
  if (t == 0) {
    mbar_expect(&tma_bar[0], EG * KSTG * 4);
    for (int er = 0; er < EG; ++er) bulk_g2s(ws + er * WLD, w + (long long)(e0 + er) * HID + kb, KSTG * 4, &tma_bar[0]);
  }
#endif
#elif CCX
  // the weight tile (immutable) before the dependency wait, at the padded part pitch
  for (int i = t; i < EG * (KC / 4); i += NT) {
    const int er = i / (KC / 4), k = (i % (KC / 4)) * 4;
    cp16(ws + er * CWLD + (k / CPK) * CPP + k % CPK, w + (long long)(e0 + er) * HID + kb + k, 16);
  }
#elif KHALF
  // Two-phase build: phase 0 of the weight tile (each part's first KPH of K) before the dependency wait
  for (int i = t; i < EG * P * (KPH / 4); i += NT) {
    const int er = i / (P * (KPH / 4)), r2 = i % (P * (KPH / 4)), pp = r2 / (KPH / 4), kk = (r2 % (KPH / 4)) * 4;
    cp16(ws + (er * P + pp) * QWH + kk, w + (long long)(e0 + er) * HID + kb + pp * KP + kk, 16);
  }
#else
  // the weight tile is immutable: its copy may precede the dependency wait
#if TC
  __shared__ __align__(8) u64 tma_bar[2];
  if (t == 0) {
    mbar_init(&tma_bar[0]);
    mbar_init(&tma_bar[1]);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (t == 0) {
    mbar_expect(&tma_bar[0], EG * KC * 4);
    for (int er = 0; er < EG; ++er) bulk_g2s(ws + er * WLD, w + (long long)(e0 + er) * HID + kb, KC * 4, &tma_bar[0]);
  }
#else
  for (int i = t; i < EG * (KC / 4); i += NT) {
    const int er = i / (KC / 4), k = (i % (KC / 4)) * 4;
    cp16(ws + (er * P + k / KP) * QW + k % KP, w + (long long)(e0 + er) * HID + kb + k, 16);
  }
#endif
#endif
#if ROUTE
  // the expert bias is a parameter (immutable): the leader stages it before the dependency wait as well
  if (t < E / 4) cp16(bias_s + 4 * t, bias + 4 * t, 16);  // every CTA: the per-row epilogue (v2) reads it
#endif
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  STAMP(1);
#if EARLY_TRIGGER
  // the dependent (the ring-buddy placement) launches now and waits in its own griddepcontrol.wait for this
  // grid's completion; it fires once every CTA of the push has executed it (all resident by then)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  if (crank == 0 && t == 0) {
    const u32 old = atomicAdd(rbcnt + cid, 1u);
    s_buf = old & 1u;
  }
  // the activation tile, after the wait (the predecessor wrote it); rows past the call zero-filled
#if TC
  // (rows past the call copy row 0; their partials are never published)
#if TCRX
  for (int i = t; i < BM * (KC / 8); i += NT) {
    const int rr = i / (KC / 8), k = (i % (KC / 8)) * 8;
    const int grow = rb * BM + rr;
    cp16(xs + rr * XLD + k, x + (long long)(grow < rows ? grow : 0) * HID + kb + k, 16);
  }
  if (0) {
#else
  if (t == 0) {
#endif
    mbar_expect(&tma_bar[1], BM * KSTG * 2);
    for (int rr = 0; rr < BM; ++rr) {
      const int grow = rb * BM + rr;
      bulk_g2s(xs + rr * XLD, x + (long long)(grow < rows ? grow : 0) * HID + kb, KSTG * 2, &tma_bar[1]);
    }
  }
#elif CCX
  for (int i = t; i < BM * (KC / 8); i += NT) {
    const int rr = i / (KC / 8), k = (i % (KC / 8)) * 8;
    const int grow = rb * BM + rr;
    cp16(xs + rr * CXLD + k, x + (long long)(grow < rows ? grow : 0) * HID + kb + k, grow < rows ? 16 : 0);
  }
#elif KHALF
  for (int i = t; i < BM * P * (KPH / 8); i += NT) {
    const int rr = i / (P * (KPH / 8)), r2 = i % (P * (KPH / 8)), pp = r2 / (KPH / 8), kk = (r2 % (KPH / 8)) * 8;
    const int grow = rb * BM + rr;
    cp16(xs + (rr * P + pp) * QXH + kk, x + (long long)(grow < rows ? grow : 0) * HID + kb + pp * KP + kk,
         grow < rows ? 16 : 0);
  }
#else
  for (int i = t; i < BM * (KC / 8); i += NT) {
    const int rr = i / (KC / 8), k = (i % (KC / 8)) * 8;
    const int grow = rb * BM + rr;
    cp16(xs + (rr * P + k / KP) * QX + k % KP, x + (long long)(grow < rows ? grow : 0) * HID + kb + k,
         grow < rows ? 16 : 0);
  }
#endif
  asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
#if !TC || TCRX
  __syncthreads();
#endif
#if !(TC && (TC1P || TCR))
  STAMP(2);
#endif
#if TC
  float acc[2][3][4];
#pragma unroll
  for (int n = 0; n < 2; ++n)
#pragma unroll
    for (int q = 0; q < 3; ++q)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[n][q][i] = 0.0f;
#if TCR
#if !TCRX
  mbar_wait(&tma_bar[1], 0);
#endif
  STAMP(2);  // X landed
  tcr_mma(xs, bw, acc, t);
#elif TC1P
  mbar_wait(&tma_bar[0], 0);
  mbar_wait(&tma_bar[1], 0);
  STAMP(2);  // X landed
#pragma unroll 1
  for (int ph = 0; ph < TC_PHASES; ++ph) tc_mma(xs, ws, acc, t, ph * KH);
#else
#pragma unroll 1
  for (int ph = 0; ph < TC_PHASES; ++ph) {
    mbar_wait(&tma_bar[0], ph & 1);
    mbar_wait(&tma_bar[1], ph & 1);
    tc_mma(xs, ws, acc, t, 0);
    if (ph + 1 < TC_PHASES) {
      __syncthreads();  // every warp is done reading the buffer before the next phase's copies overwrite it
      if (t == 0) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        const int kn = kb + (ph + 1) * KH;
        mbar_expect(&tma_bar[0], EG * KH * 4);
        for (int er = 0; er < EG; ++er) bulk_g2s(ws + er * WLD, w + (long long)(e0 + er) * HID + kn, KH * 4, &tma_bar[0]);
        mbar_expect(&tma_bar[1], BM * KH * 2);
        for (int rr = 0; rr < BM; ++rr) {
          const int grow = rb * BM + rr;
          bulk_g2s(xs + rr * XLD, x + (long long)(grow < rows ? grow : 0) * HID + kn, KH * 2, &tma_bar[1]);
        }
      }
    }
  }
#endif
  const float pt = tc_finish(acc, reinterpret_cast<float*>(dyn), t);
  STAMP(3);
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  {
    const u32 local = (u32)__cvta_generic_to_shared(&red[(int)crank * NL + t]);
    u32 remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(remote) : "r"(local));
    asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(remote), "f"(pt) : "memory");
  }
  (void)part; (void)rg; (void)eb;
#elif CCX
  float pt;
  {
    const int warp = t >> 5, hh = lane >> 4, l16 = lane & 15, crg = l16 >> 1, ceg = l16 & 1;
    const int cpart = warp * 2 + hh;
    float lvl[2][8][ilog2(NCX) + 1];
#pragma unroll
    for (int c = 0; c < NCX; ++c) {
      float xv[2][8];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint4 q = *reinterpret_cast<const uint4*>(xs + (crg + 8 * i) * CXLD + cpart * CPK + 8 * c);
        xv[i][0] = bf_lo(q.x); xv[i][1] = bf_hi(q.x); xv[i][2] = bf_lo(q.y); xv[i][3] = bf_hi(q.y);
        xv[i][4] = bf_lo(q.z); xv[i][5] = bf_hi(q.z); xv[i][6] = bf_lo(q.w); xv[i][7] = bf_hi(q.w);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float* src = ws + (ceg + 2 * j) * CWLD + cpart * CPP + 8 * c;
        const float4 wa = *reinterpret_cast<const float4*>(src), wb = *reinterpret_cast<const float4*>(src + 4);
        const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          float v = 0.0f;
#pragma unroll
          for (int h = 0; h < 8 / SUB; ++h) {
            float leaf = 0.0f;
#pragma unroll
            for (int u = 0; u < SUB; ++u) leaf = __fmaf_rn(xv[i][h * SUB + u], wv[h * SUB + u], leaf);
            v = h == 0 ? leaf : __fadd_rn(v, leaf);
          }
#pragma unroll
          for (int b = 0; b <= ilog2(NCX); ++b) {
            if ((c >> b) & 1) {
              v = __fadd_rn(lvl[i][j][b], v);
            } else {
              lvl[i][j][b] = v;
              break;
            }
          }
        }
      }
    }
    float pv[2][8];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float v = lvl[i][j][ilog2(NCX)];
        pv[i][j] = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));  // parts 2w, 2w+1 = the served part w
      }
    float* scratch = reinterpret_cast<float*>(dyn);
    __syncthreads();  // every warp is done with xs / ws before the scratch (aliasing them) is written
    if (hh == 0) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) scratch[warp * NL + (crg + 8 * i) * EG + ceg + 2 * j] = pv[i][j];
    }
    __syncthreads();
    float v[NT / 32];
#pragma unroll
    for (int ww = 0; ww < NT / 32; ++ww) v[ww] = scratch[ww * NL + t];
#pragma unroll
    for (int span = 1; span < NT / 32; span *= 2)
#pragma unroll
      for (int ww = 0; ww < NT / 32; ww += 2 * span) v[ww] = __fadd_rn(v[ww], v[ww + span]);
    pt = v[0];
  }
  STAMP(3);
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  {
    const u32 local = (u32)__cvta_generic_to_shared(&red[(int)crank * NL + t]);
    u32 remote;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(remote) : "r"(local));
    asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(remote), "f"(pt) : "memory");
  }
  (void)part; (void)rg; (void)eb;
#else
  float lvl[RB][EB][ilog2(NCH) + 1];
#pragma unroll
  for (int c = 0; c < NCH; ++c) {
#if KHALF
    if (c == NCH / 2) {
      // Two-phase build, phase 1: every thread is done with phase 0's tiles; stage each part's second KPH of K into
      // the same buffers. The chunks keep their order (c continues), so the K tree and the bits are the one-phase build's.
      __syncthreads();
      for (int i = t; i < EG * P * (KPH / 4); i += NT) {
        const int er = i / (P * (KPH / 4)), r2 = i % (P * (KPH / 4)), pp = r2 / (KPH / 4), kk = (r2 % (KPH / 4)) * 4;
        cp16(ws + (er * P + pp) * QWH + kk, w + (long long)(e0 + er) * HID + kb + pp * KP + KPH + kk, 16);
      }
      for (int i = t; i < BM * P * (KPH / 8); i += NT) {
        const int rr = i / (P * (KPH / 8)), r2 = i % (P * (KPH / 8)), pp = r2 / (KPH / 8), kk = (r2 % (KPH / 8)) * 8;
        const int grow = rb * BM + rr;
        cp16(xs + (rr * P + pp) * QXH + kk, x + (long long)(grow < rows ? grow : 0) * HID + kb + pp * KP + KPH + kk,
             grow < rows ? 16 : 0);
      }
      asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory");
      __syncthreads();
    }
    const int cx = c % (NCH / 2);
#endif
    float xv[RB][8], wv[EB][8];
#pragma unroll
    for (int i = 0; i < RB; ++i) {
#if KHALF
      const uint4 q = *reinterpret_cast<const uint4*>(xs + ((rg * RB + i) * P + part) * QXH + 8 * cx);
#else
      const uint4 q = *reinterpret_cast<const uint4*>(xs + ((rg * RB + i) * P + part) * QX + 8 * c);
#endif
      xv[i][0] = bf_lo(q.x); xv[i][1] = bf_hi(q.x); xv[i][2] = bf_lo(q.y); xv[i][3] = bf_hi(q.y);
      xv[i][4] = bf_lo(q.z); xv[i][5] = bf_hi(q.z); xv[i][6] = bf_lo(q.w); xv[i][7] = bf_hi(q.w);
    }
#pragma unroll
    for (int j = 0; j < EB; ++j) {
#if KHALF
      const float* src = ws + ((eb * EB + j) * P + part) * QWH + 8 * cx;
#else
      const float* src = ws + ((eb * EB + j) * P + part) * QW + 8 * c;
#endif
      const float4 wa = *reinterpret_cast<const float4*>(src), wb = *reinterpret_cast<const float4*>(src + 4);
      wv[j][0] = wa.x; wv[j][1] = wa.y; wv[j][2] = wa.z; wv[j][3] = wa.w;
      wv[j][4] = wb.x; wv[j][5] = wb.y; wv[j][6] = wb.z; wv[j][7] = wb.w;
    }
#pragma unroll
    for (int i = 0; i < RB; ++i)
#pragma unroll
      for (int j = 0; j < EB; ++j) {
        float v = 0.0f;
#pragma unroll
        for (int h = 0; h < 8 / SUB; ++h) {
          float leaf = 0.0f;
#pragma unroll
          for (int u = 0; u < SUB; ++u) leaf = __fmaf_rn(xv[i][h * SUB + u], wv[j][h * SUB + u], leaf);
          v = h == 0 ? leaf : __fadd_rn(v, leaf);
        }
#pragma unroll
        for (int b = 0; b <= ilog2(NCH); ++b) {
          if ((c >> b) & 1) {
            v = __fadd_rn(lvl[i][j][b], v);
          } else {
            lvl[i][j][b] = v;
            break;
          }
        }
      }
  }
  float pv[RB][EB];
#pragma unroll
  for (int i = 0; i < RB; ++i)
#pragma unroll
    for (int j = 0; j < EB; ++j) {
      float v = lvl[i][j][ilog2(NCH)];
#pragma unroll
      for (int m = 1; m < P; m *= 2) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m));
      pv[i][j] = v;
    }
  STAMP(3);
  // this CTA's partials into slots [crank][logit] of the leader's shared memory
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (part == 0) {
#pragma unroll
    for (int i = 0; i < RB; ++i)
#pragma unroll
      for (int j = 0; j < EB; ++j) {
        const u32 local = (u32)__cvta_generic_to_shared(&red[(int)crank * NL + (rg * RB + i) * EG + eb * EB + j]);
        u32 remote;
        asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(remote) : "r"(local));
        asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(remote), "f"(pv[i][j]) : "memory");
      }
  }
#endif
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  STAMP(4);
#if ROUTE
#if CL == BM && NEG * CL != BM
  // v2 at CL 16 with NEG > 1 (TP8's CL16 band): expert group 0's cluster has BM CTAs, so its CTA crank routes row
  // 16 rb + crank and the other groups' non-leaders leave here (their leaders only publish, below)
  const bool per_row = rows <= ROUTE_ROW_MAX;
  if (crank != 0 && !(per_row && eg == 0)) { FLUSH(); return; }
#else
#if ROW_PAIRS
  // v2 in row pairs (TP8, CL 8): expert group 0's CL CTAs route the block's BM rows, two each (CTA c: rows
  // 16 rb + c and 16 rb + CL + c); the other groups' non-leaders leave here, so half the CTAs stay through the poll
  static_assert(CL * 2 == BM && NEG == 2, "row pairs: expert group 0's CL CTAs route the block's BM rows");
  const bool per_row = rows <= ROUTE_ROW_MAX;
  if (crank != 0 && !(per_row && eg == 0)) { FLUSH(); return; }
#elif NEG * CL > BM
  // v2 in an EG8 build (TP8, CL 8, NEG 4): the first BM / CL expert groups' CTAs route one row each (CTA (eg, crank):
  // row eg CL + crank); the other groups' non-leaders leave here (their leaders only publish, below)
  const bool per_row = rows <= ROUTE_ROW_MAX;
  if (crank != 0 && !(per_row && eg * CL < BM)) { FLUSH(); return; }
#else
  // v2: each CTA of the block's NEG clusters routes one row (CTA (eg, crank): row eg CL + crank)
  const bool per_row = NEG * CL == BM && rows <= ROUTE_ROW_MAX;
  if (crank != 0 && !per_row) { FLUSH(); return; }
#endif
#endif
  u32 buf = 0;
  if (crank == 0) {
#else
  if (crank != 0) { FLUSH(); return; }
#endif
  // ---- leader: the CL splits pairwise, the multiplier, publication; expert group 0 then takes the block's rows ----
#if NL < NT
  if (t < NL)  // EG8 builds: NL 128 logits per cluster tile
#endif
  {
    float v[CL];
#pragma unroll
    for (int s = 0; s < CL; ++s) v[s] = red[s * NL + t];
#pragma unroll
    for (int span = 1; span < CL; span *= 2)
#pragma unroll
      for (int s = 0; s < CL; s += 2 * span) v[s] = __fadd_rn(v[s], v[s + span]);
    lg[t] = __fmul_rn(v[0], scale);
  }
  __syncthreads();
#if ROUTE
  buf = s_buf;
#else
  const u32 buf = s_buf;
#endif
  if (t < NL / 4) {
    const int rr = t / (EG / 4), cc = (t % (EG / 4)) * 4;
    const int grow = rb * BM + rr;
    if (grow < rows) {
      const float* src = &lg[rr * EG + cc];
      st_plain(gather_mc + goff(buf, grow, e0 + cc),
               make_uint4(canon(src[0]), canon(src[1]), canon(src[2]), canon(src[3])));
    }
  }
#if ROUTE
  }
#endif
  STAMP(5);
#if ROUTE
  if (per_row) {
    // the buffer parity from the cluster's call counter: the leader's atomic precedes the cluster barrier (release /
    // acquire), and the next call's atomic waits for this grid (griddepcontrol.wait)
    if (crank != 0) buf = (ld_relaxed_gpu(rbcnt + cid) - 1u) & 1u;
#if CL == BM && NEG * CL != BM
    const int grow = eg == 0 ? rb * BM + (int)crank : rows;  // only expert group 0's CTAs route (one row each)
#else
#if ROW_PAIRS
    const int grow = eg == 0 ? rb * BM + (int)crank : rows;  // and row grow + CL, below
#elif NEG * CL > BM
    const int grow = eg * CL < BM ? rb * BM + eg * CL + (int)crank : rows;  // EG8: the first BM / CL groups route
#else
    const int grow = rb * BM + eg * CL + (int)crank;
#endif
#endif
    if (grow < rows) route_row_cta(gather, buf, grow, out, red, bias_s, eps, sel, wts, t, MFS_TP6 WBF16_ARG);
#if ROW_PAIRS && !(CL == BM && NEG * CL != BM)
    if (grow + CL < rows) {
      __syncthreads();  // warp 0's selection of the first row is done with the scratch the second row reuses
      route_row_cta(gather, buf, grow + CL, out, red, bias_s, eps, sel, wts, t, MFS_TP6 WBF16_ARG);
    }
#endif
    STAMP(7);
    FLUSH();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    return;
  }
#endif
  if (eg != 0) { FLUSH(); return; }
  // the block's rows: BM x 256 FP32 = 1024 vectors, 4 per thread, all polls in flight
  constexpr int PV = BM * E / 4 / NT;
  uint4 q[PV];
  char* gp[PV];
  u32 pend = 0;
#pragma unroll
  for (int i = 0; i < PV; ++i) {
    const int v = t + i * NT;
    const int grow = rb * BM + v / (E / 4);
    gp[i] = gather + goff(buf, grow < rows ? grow : 0, (v % (E / 4)) * 4);
    if (grow < rows) pend |= 1u << i;
  }
  const u32 on = pend;
  while (pend) {
#pragma unroll
    for (int i = 0; i < PV; ++i)
      if ((pend >> i) & 1u) q[i] = ld_poll(gp[i]);
    u32 next = 0;
#pragma unroll
    for (int i = 0; i < PV; ++i)
      if (((pend >> i) & 1u) && stale4(q[i])) next |= 1u << i;
    pend = next;
  }
  STAMP(6);
  const uint4 S4 = make_uint4(SENT, SENT, SENT, SENT);
#pragma unroll
  for (int i = 0; i < PV; ++i) {
    if (!((on >> i) & 1u)) continue;
    const int v = t + i * NT;
    st_plain(gp[i], S4);
    st_plain(out + (long long)(rb * BM + v / (E / 4)) * E + (v % (E / 4)) * 4, q[i]);
  }
  STAMP(7);
#if ROUTE && !V2_ONLY
  // step A: the block's rows into the (consumed) split-partial buffer, then the routing method's selection
  {
    float* lgb = red;
#pragma unroll
    for (int i = 0; i < PV; ++i) {
      if (!((on >> i) & 1u)) continue;
      const int v = t + i * NT;
      *reinterpret_cast<uint4*>(lgb + (v / (E / 4)) * E + (v % (E / 4)) * 4) = q[i];
    }
    __syncthreads();
    route_block(lgb, bias_s, eps, rb * BM, rows, sel, wts, t);
  }
#endif
  FLUSH();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

#if ROUTE_LAB
// Lab entry (one GPU, no exchange): the same routing on [rows, 256] FP32 logits from global memory, one CTA per 16-row
// block, the tile staged as the push's leader stages it.
extern "C" __global__ void __launch_bounds__(NT)
route_lab(const float* logits, const float* bias, float eps, int* sel, float* wts, int rows) {
  __shared__ __align__(16) float lgb[BM * E];
  __shared__ __align__(16) float bias_s[E];
  const int t = threadIdx.x, row0 = blockIdx.x * BM;
  if (t < E / 4) *reinterpret_cast<float4*>(bias_s + 4 * t) = *reinterpret_cast<const float4*>(bias + 4 * t);
  for (int v = t; v < BM * E / 4; v += NT) {
    const int grow = row0 + v / (E / 4);
    if (grow < rows)
      *reinterpret_cast<float4*>(lgb + 4 * v) = *reinterpret_cast<const float4*>(logits + (long long)row0 * E + 4 * v);
  }
  __syncthreads();
  route_block(lgb, bias_s, eps, row0, rows, sel, wts, t);
}
#endif
"""


def _chk(r):
    if int(r[0]) != 0:
        raise RuntimeError(f"tp_router_push: CUDA/NVRTC error {r!r}")
    return r[1] if len(r) == 2 else r[1:]


class Kernel:
    """One compiled build of ``tp_router_push`` on one device: ``tpl`` threads per logit (4, 2 or 1; every build
    computes the same bits), its resources and its resident-cluster capacity."""

    def __init__(
        self,
        device_index: int,
        world: int,
        cluster: int = CLUSTER,
        tpl: int = 4,
        max_rows: int = MAX_ROWS,
        extra: Tuple[str, ...] = (),
        timing: bool = False,
        route: bool = False,
        route_row_max: Optional[int] = None,
        eg: int = 16,
        parts: int = 8,
    ):
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        self.cu = cu
        self.route = bool(route)
        major, minor = torch.cuda.get_device_capability(device_index)
        if (major, minor) != (10, 7):
            raise RuntimeError("tp_router_push: built for sm_107 only")
        prog = _chk(nvrtc.nvrtcCreateProgram(SRC.encode(), b"tp_router_push.cu", 0, [], []))
        opts = (
            [
                f"--gpu-architecture=sm_{major}{minor}".encode(),
                b"-std=c++17",
                b"-default-device",
                f"-DWORLD={int(world)}".encode(),
                f"-DCL={int(cluster)}".encode(),
                f"-DMAX_ROWS={int(max_rows)}".encode(),
                f"-DTIMING={int(bool(timing))}".encode(),
            ]
            + (
                [b"-DROUTE=1", f"-DROUTE_ROW_MAX={route_row_max or TEP8_ROUTE_ROW_MAX}".encode()]
                if self.route
                else []
            )
            + [e.encode() for e in extra]
            + (
                []
                if (not TEP8_TC_DEFAULT or any(e.startswith("-DTC=") for e in extra))
                else [e.encode() for e in tep8_extra(world) if e not in extra]
            )
            + (
                [b"-DRSEL=1"]
                if (self.route and _RSEL and not any("RSEL" in e for e in extra))
                else []
            )
            + [e.encode() for e in layout_extra(eg, parts)]
        )
        if self.route and _RSEL and not _RSEL_LOGGED[0]:
            _RSEL_LOGGED[0] = True
            print(
                "[musespark_open] router push RSEL route select engaged (routed builds -DRSEL=1)",
                flush=True,
            )
        r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(r[0]) != 0:
            n = _chk(nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * n
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(
                "tp_router_push NVRTC compile failed:\n" + log.decode(errors="replace")
            )
        n = _chk(nvrtc.nvrtcGetCUBINSize(prog))
        self.cubin = b" " * n
        _chk(nvrtc.nvrtcGetCUBIN(prog, self.cubin))
        self.world, self.cluster, self.tpl, self.max_rows = world, cluster, tpl, max_rows
        self.eg, self.parts = int(eg), int(parts)
        self.threads = 256
        kp = HIDDEN // cluster // self.parts
        self.khalf = any("KHALF=1" in e for e in extra)
        if self.khalf:  # the two-phase build stages half of each part's K at a time
            self.dyn_smem = (
                16 * self.parts * (kp // 2 + 8) * 2 + self.eg * self.parts * (kp // 2 + 4) * 4
            )
        else:
            self.dyn_smem = 16 * self.parts * (kp + 8) * 2 + self.eg * self.parts * (kp + 4) * 4
        if "-DTC=1" in extra:  # (ROUTER) the TC builds' staging
            kc = HIDDEN // cluster
            self.dyn_smem = 16 * (kc // 2 + 8) * 2 + 16 * (kc // 2 + 8) * 4
            if "-DTCR=1" in extra:
                self.dyn_smem = max(16 * (kc + 8) * 2, 8 * 256 * 4)
        self.bm = 16
        self.neg = max(
            1, (EXPERTS // world) // self.eg
        )  # (EP32_BENCH) WORLD 32: one 8-expert tile per row block
        with torch.cuda.device(device_index):
            self.module = _chk(cu.cuModuleLoadData(self.cubin))
            self.fn = _chk(cu.cuModuleGetFunction(self.module, b"tp_router_push"))
            attr = cu.CUfunction_attribute
            if cluster > 8:
                _chk(
                    (
                        cu.cuFuncSetAttribute(
                            self.fn, attr.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1
                        )[0],
                        None,
                    )
                )
            _chk(
                (
                    cu.cuFuncSetAttribute(
                        self.fn, attr.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, self.dyn_smem
                    )[0],
                    None,
                )
            )
            self.regs = int(_chk(cu.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_NUM_REGS, self.fn)))
            self.local_bytes = int(
                _chk(cu.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.fn))
            )
            self.smem = (
                int(_chk(cu.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, self.fn)))
                + self.dyn_smem
            )
            cfg = self._make_config(
                cluster, cu.CUstream(torch.cuda.current_stream().cuda_stream), False
            )
            self.max_clusters = int(_chk(cu.cuOccupancyMaxActiveClusters(self.fn, cfg)))
        self._cfg: Dict[Tuple[int, int, bool], object] = {}

    def clusters(self, rows: int) -> int:
        return (rows + self.bm - 1) // self.bm * self.neg

    def fits(self, rows: int) -> bool:
        """Every cluster of a call resident at once (a leader waits on the same cluster of every rank)."""
        return 1 <= rows <= self.max_rows and self.clusters(rows) <= self.max_clusters

    def _make_config(self, grid: int, stream, pdl: bool):
        cu = self.cu
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = self.threads, 1, 1
        cfg.sharedMemBytes = self.dyn_smem
        cfg.hStream = stream
        a1 = cu.CUlaunchAttribute()
        a1.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        a1.value.clusterDim.x, a1.value.clusterDim.y, a1.value.clusterDim.z = self.cluster, 1, 1
        attrs = [a1]
        if pdl:
            a2 = cu.CUlaunchAttribute()
            a2.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            a2.value.programmaticStreamSerializationAllowed = 1
            attrs.append(a2)
        cfg.attrs = attrs
        cfg.numAttrs = len(attrs)
        return cfg

    def launch(
        self,
        rows: int,
        x: int,
        w: int,
        scale: float,
        out: int,
        rbcnt: int,
        gather: int,
        gather_mc: int,
        rank: int,
        stream: int,
        pdl: bool = True,
        timing: int = 0,
        route: Optional[Tuple[int, float, int, int]] = None,
    ):
        assert self.fits(rows), (rows, self.clusters(rows), self.max_clusters)
        assert (route is not None) == self.route, (
            "a ROUTE build takes (bias, eps, selected, weights), others none"
        )
        grid = self.clusters(rows) * self.cluster
        key = (grid, stream, pdl)
        cfg = self._cfg.get(key)
        if cfg is None:
            cfg = self._make_config(grid, self.cu.CUstream(stream), pdl)
            self._cfg[key] = cfg
        vp, fl, ii = ctypes.c_void_p, ctypes.c_float, ctypes.c_int
        vals = (x, w, float(scale), out, rbcnt, gather, gather_mc, int(rows), int(rank), timing)
        types = (vp, vp, fl, vp, vp, vp, vp, ii, ii, vp)
        if route is not None:
            bias, eps, sel, wts = route
            vals += (bias, float(eps), sel, wts)
            types += (vp, fl, vp, vp)
        _chk((self.cu.cuLaunchKernelEx(cfg, self.fn, (vals, types), 0)[0], None))


class RouteLab:
    """Lab build (one GPU, no exchange): ``route_lab`` runs the push's routing epilogue on ``[rows, 256]`` FP32
    logits from global memory. ``tree`` picks the weight sum's shuffle partners (the shipped order is (1, 4, 2))."""

    def __init__(self, device_index: int, tree: Tuple[int, int, int] = (1, 4, 2)):
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        self.cu = cu
        major, minor = torch.cuda.get_device_capability(device_index)
        if (major, minor) != (10, 7):
            raise RuntimeError("route_lab: built for sm_107 only")
        prog = _chk(nvrtc.nvrtcCreateProgram(SRC.encode(), b"route_lab.cu", 0, [], []))
        opts = [
            f"--gpu-architecture=sm_{major}{minor}".encode(),
            b"-std=c++17",
            b"-default-device",
            b"-DWORLD=16",
            b"-DROUTE=1",
            b"-DROUTE_LAB=1",
        ] + [f"-DTREE_S{i}={int(s)}".encode() for i, s in enumerate(tree)]
        r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(r[0]) != 0:
            n = _chk(nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * n
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("route_lab NVRTC compile failed:\n" + log.decode(errors="replace"))
        n = _chk(nvrtc.nvrtcGetCUBINSize(prog))
        self.cubin = b" " * n
        _chk(nvrtc.nvrtcGetCUBIN(prog, self.cubin))
        with torch.cuda.device(device_index):
            self.module = _chk(cu.cuModuleLoadData(self.cubin))
            self.fn = _chk(cu.cuModuleGetFunction(self.module, b"route_lab"))

    def __call__(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        eps: float,
        out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rows = logits.shape[0]
        assert (
            logits.dtype == torch.float32 and logits.is_contiguous() and logits.shape[1] == EXPERTS
        )
        if out is None:
            out = (
                torch.full((rows, TOP_K), -1, dtype=torch.int32, device=logits.device),
                torch.full((rows, TOP_K), float("nan"), dtype=torch.float32, device=logits.device),
            )
        sel, wts = out
        cu = self.cu
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (rows + 15) // 16, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = THREADS, 1, 1
        cfg.sharedMemBytes = 0
        cfg.hStream = cu.CUstream(torch.cuda.current_stream(logits.device).cuda_stream)
        cfg.attrs = []
        cfg.numAttrs = 0
        vp, fl, ii = ctypes.c_void_p, ctypes.c_float, ctypes.c_int
        args = (
            (
                logits.data_ptr(),
                bias.data_ptr(),
                float(eps),
                sel.data_ptr(),
                wts.data_ptr(),
                int(rows),
            ),
            (vp, vp, fl, vp, vp, ii),
        )
        _chk((cu.cuLaunchKernelEx(cfg, self.fn, args, 0)[0], None))
        return sel, wts


class RouterPush:
    """This rank's router shard + multicast exchange: the gather workspace, the cluster counters, the builds."""

    TPLS = (8,)  # one build: 8 K parts per CTA, 4 x 2 logits per thread

    def __init__(
        self,
        world: int,
        rank: int,
        device: torch.device,
        uc_ptr: int,
        mc_ptr: int,
        keepalive=None,
        cluster: int = CLUSTER,
        tpls: Tuple[int, ...] = TPLS,
    ):
        self.world, self.rank, self.device = world, rank, device
        self.gather, self.gather_mc = int(uc_ptr), int(mc_ptr)
        self.kernels = [Kernel(device.index, world, cluster, tpl) for tpl in tpls]
        self.kernel = self.kernels[0]
        self.cluster = cluster
        #: step A's build (``ROUTE``), compiled at the first routed call (eager: the first call is never captured)
        self.route_kernel: Optional[Kernel] = None
        #: EARLY_TRIGGER_MIN_ROWS > 1: the routed build without the early trigger, for the calls below the floor
        self.route_late_kernel: Optional[Kernel] = None
        #: (ROUTE_WIDE_V2) the v2-only routed build for calls above TEP8_V2_LIMIT rows (compiled with route_build)
        self.route_wide_kernel: Optional[Kernel] = None
        #: the CL16 band's builds (``prepare_cl16``, at the transport's eager creation): plain and routed
        self.cl16_kernel: Optional[Kernel] = None
        self.cl16_route_kernel: Optional[Kernel] = None
        self._cl16_tried = False
        # one counter per (row block, expert group) cluster: the same set at every CL
        self.rbcnt = torch.zeros(self.kernel.clusters(MAX_ROWS), dtype=torch.int32, device=device)
        self._timed: Dict[int, Kernel] = {}
        self._keepalive = keepalive
        #: (ROUTER) tcx builds (early / late trigger), compiled with route_build
        self.tcx_kernel: Optional[Kernel] = None
        self.tcx_late_kernel: Optional[Kernel] = None

    def route_build(self) -> Kernel:
        if self.route_kernel is None:
            self.route_kernel = Kernel(
                self.device.index,
                self.world,
                self.cluster,
                self.kernel.tpl,
                route=True,
                extra=route_extra(self.world, self.cluster),
            )
            if TEP8_EARLY_TRIGGER and TEP8_EARLY_TRIGGER_MIN_ROWS > 1 and self.world == 8:
                self.route_late_kernel = Kernel(
                    self.device.index,
                    self.world,
                    self.cluster,
                    self.kernel.tpl,
                    route=True,
                    extra=route_extra(self.world, self.cluster, early=False),
                )
            if TEP8_ROUTE_WIDE_V2 and self.world == 8 and self.cluster == TEP8_CLUSTER:
                self.route_wide_kernel = Kernel(
                    self.device.index,
                    self.world,
                    self.cluster,
                    self.kernel.tpl,
                    route=True,
                    extra=tuple(
                        e for e in route_extra(self.world, self.cluster) if "ROW_PAIRS" not in e
                    )
                    + ("-DV2_ONLY=1",),
                    route_row_max=MAX_ROWS,
                )
            if _TCX_ON and self.world == 8 and self.cluster == 8:
                from tensorrt_llm.logger import logger

                self.tcx_kernel = Kernel(
                    self.device.index,
                    8,
                    8,
                    self.kernel.tpl,
                    route=True,
                    route_row_max=MAX_ROWS,
                    extra=_TCX_EXTRA + (("-DEARLY_TRIGGER=1",) if TEP8_EARLY_TRIGGER else ()),
                )
                self.tcx_late_kernel = Kernel(
                    self.device.index,
                    8,
                    8,
                    self.kernel.tpl,
                    route=True,
                    route_row_max=MAX_ROWS,
                    extra=_TCX_EXTRA,
                )
                logger.warning(
                    f"[musespark_open] ROUTER tcx engaged: routed TP8 calls of {_TCX_MIN_ROWS}..{_TCX_MAX_ROWS} rows run the "
                    f"tcx build (smem {self.tcx_kernel.smem} regs {self.tcx_kernel.regs} resident clusters "
                    f"{self.tcx_kernel.max_clusters})"
                )
        return self.route_kernel

    def tcx_build(self, rows: int) -> Optional[Kernel]:
        """(ROUTER) the tcx build of a routed ``rows``-row call when the knob's band takes it, else None."""
        if not (_TCX_ON and _TCX_MIN_ROWS <= rows <= _TCX_MAX_ROWS):
            return None
        self.route_build()
        k = self.tcx_kernel
        if (
            k is not None
            and rows < TEP8_EARLY_TRIGGER_MIN_ROWS
            and self.tcx_late_kernel is not None
        ):
            k = self.tcx_late_kernel
        return k if k is not None and k.fits(rows) else None

    def route_build_for(self, rows: int) -> Kernel:
        """The routed build of a ``rows``-row call: the v2-only wide build above ``TEP8_V2_LIMIT`` rows when
        ROUTE_WIDE_V2 built it (the same bits: v2 and v1 are both ``_full_routing_kernel``'s), else ``route_build``."""
        k = self.route_build()
        if (
            rows > TEP8_V2_LIMIT
            and rows >= TEP8_ROUTE_WIDE_V2_MIN_ROWS
            and self.route_wide_kernel is not None
        ):
            return self.route_wide_kernel
        if rows < TEP8_EARLY_TRIGGER_MIN_ROWS and self.route_late_kernel is not None:
            return (
                self.route_late_kernel
            )  # EARLY_TRIGGER_MIN_ROWS: the served trigger below the floor (same bits)
        return k

    def prepare_cl16(self, route: bool) -> Optional[str]:
        """Compile the CL16 band's builds once (eager; never under capture): plain, and routed when ``route``.
        Returns a failure reason (the CL 8 builds then serve every call), else None."""
        if self._cl16_tried:
            return None
        self._cl16_tried = True
        if self.cluster == TEP8_CL16_CLUSTER:
            return f"the push is already built at CL {self.cluster}"
        try:
            plain = Kernel(self.device.index, self.world, TEP8_CL16_CLUSTER, self.kernel.tpl)
            routed = (
                Kernel(
                    self.device.index,
                    self.world,
                    TEP8_CL16_CLUSTER,
                    self.kernel.tpl,
                    route=True,
                    extra=route_extra(
                        self.world, TEP8_CL16_CLUSTER, early=TEP8_EARLY_TRIGGER_MIN_ROWS <= 1
                    ),
                )
                if route
                else None
            )
        except Exception as exc:  # noqa: BLE001 - a missing non-portable cluster size or build failure
            return f"{type(exc).__name__}: {exc}"
        if plain.clusters(1) != self.kernel.clusters(1) or plain.max_clusters < 1:
            return f"CL {TEP8_CL16_CLUSTER} keeps {plain.max_clusters} clusters resident"
        self.cl16_kernel, self.cl16_route_kernel = plain, routed
        return None

    def cl16_build(self, rows: int, route: bool) -> Optional[Kernel]:
        """The CL16 build for a call of ``rows`` rows when the band takes it and the build keeps its clusters
        resident, else None (the CL 8 build runs it, with the same bits)."""
        if not cl16_takes(rows):
            return None
        k = self.cl16_route_kernel if route else self.cl16_kernel
        return k if k is not None and k.fits(rows) else None

    def _shadow_cl8(self, rows, x, weight, scale, out, pdl, bias, eps, sel, wts) -> None:
        """MUSESPARK_OPEN_PUSH_SHADOW (eager): run the CL 8 routed build into scratch now; the caller's CL16 launch
        follows on the same stream, and the comparison is queued after it (``_shadow_compare``)."""
        k8 = self.route_build_for(rows)
        lg8, sel8, w8 = torch.empty_like(out), torch.empty_like(sel), torch.empty_like(wts)
        k8.launch(
            rows,
            x.data_ptr(),
            weight.data_ptr(),
            scale,
            lg8.data_ptr(),
            self.rbcnt.data_ptr(),
            self.gather,
            self.gather_mc,
            self.rank,
            torch.cuda.current_stream(x.device).cuda_stream,
            pdl=pdl,
            timing=0,
            route=(bias.data_ptr(), float(eps), sel8.data_ptr(), w8.data_ptr()),
        )
        self._shadow_pending = (rows, lg8, sel8, w8, out, sel, wts, k8.cluster)

    def _shadow_compare(self) -> None:
        pend, self._shadow_pending = getattr(self, "_shadow_pending", None), None
        if pend is None:
            return
        rows, lg8, sel8, w8, out, sel, wts, cl8 = pend
        d = (
            int((lg8.view(torch.int32) != out.view(torch.int32)).sum())
            + int((sel8 != sel).sum())
            + int((w8.view(torch.int32) != wts.view(torch.int32)).sum())
        )
        tot = _SHADOW_TOTALS
        tot["calls"] += 1
        tot["rows"] += rows
        tot["diff_elems"] += d
        tot["diff_calls"] += d > 0
        if d or tot["calls"] <= 4 or tot["calls"] % 256 == 0:
            from tensorrt_llm.logger import logger

            logger.warning(
                f"[push_shadow] rank {self.rank} call {tot['calls']} rows {rows} CL {cl8} vs CL {TEP8_CL16_CLUSTER} "
                f"diff {d} | totals calls {tot['calls']} rows {tot['rows']} diff_elems {tot['diff_elems']} "
                f"diff_calls {tot['diff_calls']}"
            )

    @classmethod
    def from_mapping(
        cls, mapping, device: torch.device, cluster: int = CLUSTER, tpls: Tuple[int, ...] = TPLS
    ) -> "RouterPush":
        """Collective over the TP group: the gather buffer (fabric handles), filled with the sentinel."""
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _make_mnnvl_mcast_buffer,
        )

        world, rank = mapping.tp_size, mapping.tp_rank
        size = gather_bytes()
        comm = _get_mnnvl_workspace_comm(mapping)
        handle = _make_mnnvl_mcast_buffer(comm, size, mapping, mapping.is_multi_node())
        words = size // 4
        uc = handle.get_uc_buffer(rank, (words,), torch.int32, 0)
        mc = handle.get_mc_buffer((words,), torch.int32, 0)
        uc.fill_(SENTINEL_I32)
        push = cls(
            world,
            rank,
            device,
            uc.data_ptr(),
            mc.data_ptr(),
            keepalive=(handle, uc, mc),
            cluster=cluster,
            tpls=tpls,
        )
        push.local_words = uc
        torch.cuda.synchronize(device)
        comm.Barrier()
        return push

    def build_for(self, rows: int, tpl: Optional[int] = None) -> Optional[Kernel]:
        """The widest build whose clusters for ``rows`` are all resident (the same on every rank), or None."""
        for k in self.kernels:
            if (tpl is None or k.tpl == tpl) and k.fits(rows):
                return k
        return None

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scale: float,
        out: Optional[torch.Tensor] = None,
        pdl: bool = True,
        timing: Optional[torch.Tensor] = None,
        tpl: Optional[int] = None,
        route: Optional[Tuple[torch.Tensor, float, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """``route`` (step A): ``(bias [256] FP32, eps, selected [rows, 8] int32, weights [rows, 8] FP32)``; the
        kernel then also writes ``selected`` and ``weights`` as ``_full_routing_kernel`` would."""
        rows = x.shape[0]
        if out is None:
            out = torch.empty((rows, EXPERTS), dtype=torch.float32, device=x.device)
        rargs = None
        kx = self.tcx_build(rows) if route is not None and tpl is None and timing is None else None
        if route is not None:
            bias, eps, sel, wts = route
            k16 = None if kx is not None else self.cl16_build(rows, route=True)
            k = kx or k16 or self.route_build_for(rows)
            if not k.fits(rows):
                raise RuntimeError(
                    f"tp_router_push: the routed build does not keep {rows} rows resident"
                )
            rargs = (bias.data_ptr(), float(eps), sel.data_ptr(), wts.data_ptr())
            if _PUSH_SHADOW and k16 is not None and not torch.cuda.is_current_stream_capturing():
                self._shadow_cl8(rows, x, weight, scale, out, pdl, bias, eps, sel, wts)
        else:
            k = (
                self.cl16_build(rows, route=False) if tpl is None and timing is None else None
            ) or (self.build_for(rows, tpl))
            if k is None:
                raise RuntimeError(f"tp_router_push: no build keeps {rows} rows resident")
            if timing is not None:
                if k.tpl not in self._timed:
                    self._timed[k.tpl] = Kernel(
                        self.device.index, self.world, k.cluster, k.tpl, timing=True
                    )
                k = self._timed[k.tpl]
        tptr = 0 if timing is None else timing.data_ptr()
        k.launch(
            rows,
            x.data_ptr(),
            weight.data_ptr(),
            scale,
            out.data_ptr(),
            self.rbcnt.data_ptr(),
            self.gather,
            self.gather_mc,
            self.rank,
            torch.cuda.current_stream(x.device).cuda_stream,
            pdl=pdl,
            timing=tptr,
            route=rargs,
        )
        if _PUSH_SHADOW and route is not None:
            self._shadow_compare()
        return out


_PUSH: Dict[int, RouterPush] = {}


def route_eligible(routing, rows: int) -> bool:
    """Whether ``routing.apply`` on this call's logits (FP32, contiguous, ``[rows, 256]``) would run
    ``_full_routing_kernel`` with ``TORCH_ORDER`` off and memoize its result: the same conditions, read from the
    routing method (rank-uniform). Anything else keeps the routing method's own computation."""
    if (
        routing is None
        or not getattr(routing, "_memo_enabled", False)
        or not hasattr(routing, "_routing_memo")
    ):
        return False
    bias = getattr(routing, "e_score_correction_bias", None)
    return (
        rows > 0
        and (rows <= 128 or bool(getattr(routing, "_full_routing_all_batches", False)))
        and not (bool(getattr(routing, "_full_routing_torch_order", False)) and rows > 128)
        and getattr(routing, "top_k", None) == TOP_K
        and getattr(routing, "output_dtype", None) == torch.float32
        and bias is not None
        and bias.is_cuda
        and bias.dtype == torch.float32
        and tuple(bias.shape) == (EXPERTS,)
        and bias.is_contiguous()
        and bias.data_ptr() % 16 == 0
        and isinstance(getattr(routing, "renorm_eps", None), (int, float))
    )


def _push_for(mapping, x: torch.Tensor, weight: torch.Tensor) -> Optional[RouterPush]:
    """This device's push for the call, or None (the caller's op runs). Decided on what every rank shares (row count,
    dtypes, shapes), never on an address; the transport is created at the first eager call (collective)."""
    world = getattr(mapping, "tp_size", None)
    if world not in (8, 16) or not armed():
        return None
    min_rows, max_rows, cluster = TEP8_MIN_ROWS, min(TEP8_MAX_ROWS, MAX_ROWS), TEP8_CLUSTER
    if world == 16:
        # TEP16: the kernel's TP16 layout (16 experts per rank: one 16-CTA cluster per 16-row block, step A v2)
        cluster = CLUSTER
    if (
        x.dim() != 2
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.shape[1] != HIDDEN
        or not min_rows <= x.shape[0] <= max_rows
        or weight.dtype != torch.float32
        or tuple(weight.shape) != (EXPERTS, HIDDEN)
        or not weight.is_contiguous()
        or torch.compiler.is_compiling()
    ):
        return None
    push = _PUSH.get(x.device.index)
    if push is not None and push.build_for(x.shape[0]) is None:
        return None
    if push is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        from tensorrt_llm.logger import logger

        push = RouterPush.from_mapping(mapping, x.device, cluster=cluster)
        _PUSH[x.device.index] = push
        k = push.kernel
        logger.info(
            f"[musespark_open] tep{world} router push: rank {mapping.tp_rank} computes experts "
            f"{mapping.tp_rank * (EXPERTS // mapping.tp_size)}..{(mapping.tp_rank + 1) * (EXPERTS // mapping.tp_size) - 1} "
            f"of {min_rows}..{max_rows}-row calls (BF16x3 tensor cores, {k.cluster} K splits per 16-row cluster, builds "
            f"{[(b.tpl, b.max_clusters) for b in push.kernels]} (threads per logit, resident clusters)) "
            f"and multicasts them ({gather_bytes() / 2**20:.2f} MiB gather per rank)"
        )
        if route_armed():
            r = push.route_build()
            logger.info(
                f"[musespark_open] tep{world} router push + routing: rank {mapping.tp_rank} also "
                "writes the routing "
                f"method's top-8 selection and weights (bit for bit _full_routing_kernel, TORCH_ORDER off, up to 128 "
                f"rows; per row in every cluster CTA up to {TEP8_ROUTE_ROW_MAX} rows, {TEP8_ROUTE_ROWS_PER_CTA} row(s) per CTA) into the routing memo; routed build {r.regs} regs, {r.local_bytes} B local, "
                f"{r.max_clusters} resident clusters; dependents trigger "
                + (
                    f"early (after the wait) from {TEP8_EARLY_TRIGGER_MIN_ROWS} rows"
                    + (
                        " (a served-trigger build below)"
                        if push.route_late_kernel is not None
                        else ""
                    )
                    if TEP8_EARLY_TRIGGER
                    else "served"
                )
            )
        if TEP8_CL16_MAX_ROWS > 0:
            why = push.prepare_cl16(route=route_armed())
            if why is None:
                c16 = push.cl16_route_kernel or push.cl16_kernel
                logger.info(
                    f"[musespark_open] tep{world} router push CL16: calls of {max(min_rows, TEP8_CL16_MIN_ROWS)}..{TEP8_CL16_MAX_ROWS} rows run "
                    f"{TEP8_CL16_CLUSTER}-CTA clusters ({HIDDEN // TEP8_CL16_CLUSTER} of K per CTA; per-row routing in "
                    f"expert group 0's cluster); {'routed' if push.cl16_route_kernel else 'plain'} build {c16.regs} regs, "
                    f"{c16.local_bytes} B local, {c16.max_clusters} resident clusters"
                )
            else:
                logger.warning(
                    f"[musespark_open] tep{world} router push CL16 inactive ({why}): calls of "
                    f"{max(min_rows, TEP8_CL16_MIN_ROWS)}..{TEP8_CL16_MAX_ROWS} rows keep the CL {cluster} build"
                )
        if push.build_for(x.shape[0]) is None:
            # A first call the build cannot keep resident (the wide band's 376 / 384 rows) keeps the
            # caller's op, as every later one does above, instead of raising in the launch
            return None
    return push


def logits(mapping, x: torch.Tensor, weight: torch.Tensor, scale: float) -> Optional[torch.Tensor]:
    """The full ``[rows, 256]`` FP32 router logits on the shard + multicast exchange, or None (the caller's op runs)."""
    push = _push_for(mapping, x, weight)
    if push is None or push.build_for(x.shape[0]) is None:
        return None
    return push(x, weight, scale)


def logits_routed(mapping, x: torch.Tensor, weight: torch.Tensor, scale: float, routing):
    """Step A: ``(logits, selected, weights)``, where ``selected`` / ``weights`` are what
    ``routing.apply`` would compute from these logits (``_full_routing_kernel``, bit for bit), or
    ``(logits, None, None)`` when the routing method would take another path here or the routed
    build is not compiled yet under capture; None when the push declines the call (the caller's op
    runs). Every decision reads rank-uniform facts only."""
    push = _push_for(mapping, x, weight)
    if push is None:
        return None
    rows = x.shape[0]
    capturing = torch.cuda.is_current_stream_capturing()
    if (
        route_eligible(routing, rows)
        and not (capturing and push.route_kernel is None)
        and push.route_build_for(rows).fits(rows)
    ):
        sel = torch.empty((rows, TOP_K), dtype=torch.int32, device=x.device)
        wts = torch.empty((rows, TOP_K), dtype=torch.float32, device=x.device)
        out = push(
            x,
            weight,
            scale,
            route=(routing.e_score_correction_bias, float(routing.renorm_eps), sel, wts),
        )
        return out, sel, wts
    if push.build_for(rows) is None:
        return None
    return push(x, weight, scale), None, None
