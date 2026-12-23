# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402, E501
"""Persistent NVFP4 expert kernel (CuTe DSL, SM100 family): ``_persistent_experts/kernel.py`` plus two
build options used by ``pex_experts`` (TEP8 two-window calls of 9..64 rows; default off):

* ``rows=1``: the slots are the prerouted tile-8 tables ``ring_buddy_assign`` writes for the TRTLLM-gen pair
  (``nnc`` tiles; tile ``s`` = expert ``c2b[s]``, permuted rows ``8 s .. c2m[s]``, token ``p2t[p]``) instead of
  window ids. Each FC1 tile's eight activation rows are gathered k-block by k-block with ``cp.async`` (rows past
  the tile's last: zero fill), behind per-k-block full / empty mbarriers, and FC2 row ``j`` of slot ``s`` goes to
  permuted row ``8 s + j`` (the unfinalized output the TRTLLM-gen pair writes). 128 slots.
* ``die_tab``: a die-local static schedule on die-alternating stacks (``die_locality.die_alternating_copy``; tile
  ``mt`` of an FC1 or FC2 weight is assigned to die ``(mt // 8) % 2``): each CTA runs its own die's tiles (FC1 tiles
  slot-major, then FC2 tiles), cyclically over the die's SMs (``die_tab[smid]`` = die << 16 | rank); die 1 also
  takes die 0's last FC2 tiles when die 0 would need more rounds than the full grid.

* ``rows=1, ntok=16``: the same on the prerouted tile-16 tables (65..128 rows): 16-row slots, MMA N = 16, each warp-6/7
  thread gathers two activation rows per k-block. ``xshare`` puts FC2 operand image buffer 0 in the activation stages
  (1: plus a second buffer; 2: that buffer only) so the weight ring keeps 6 / 8 stages at N = 16.
* ``fc2k=128``: FC2 on the SM107 K = 128 ``kind::mxf4nvf4`` instruction (the served sm107a tile-8 FC2 cubin's) instead of
  two K = 64 ones; FC1 stays K = 64 (as served). The two depths round FP32 partial sums differently (1 ulp on rare FC2
  elements on real data), so the matching depth makes the kernel bitwise to the served pair.
* ``claim=1``: RESIDENCY-INDEPENDENT schedule. The static lists (keyed on ``%smid`` with ``die_tab``,
  on the block index otherwise) assume every CTA of the grid is resident at once: a kernel on another stream that holds
  SMs while pex launches either leaves an ``%smid`` role unrun (a late CTA lands on an SM whose role already ran and runs
  it again; the missing role's FC1 tiles never publish, every FC2 tile reading them spins forever) or, if it waits on work
  ordered after pex, deadlocks outright. With ``claim`` every tile is CLAIMED from atomic queues in the workspace
  (an FC1 and an FC2 queue per ``die_tab`` group, slot-major): a CTA takes its own group's FC1 tiles, then the other
  group's, and only when both FC1 queues are empty takes FC2 tiles (own group first). So every FC1 tile
  is claimed before any FC2 tile and by a CTA that is running; within a CTA all FC1 tiles precede its FC2 tiles, and an
  FC1 tile waits on nothing. An FC2 tile therefore only waits on FC1 tiles held by resident CTAs that make progress:
  ANY number of resident CTAs >= 1 completes the launch (no grid barrier, no co-residency assumption). CTAs that arrive
  after the queues are empty exit. The weight TMA warp claims (one ``atom.add`` per tile, the first issued while the
  CTA routes) and hands each tile to the other warps through an 8-entry shared-memory ring (full / empty mbarriers).
  Queue counters (4 words per launch) sit in the epoch workspace at words ``CLAIM_WORD0 ..``, in 3 sets used by
  ``epoch % 3`` (the epoch cycles through 1 .. 2^32 - 1, a multiple of 3, so the residue never repeats across the wrap);
  launch ``e`` zeroes the set of the next epoch, which launch ``e - 2`` used and launch ``e + 1`` reads only after this
  launch completed (its dependency wait). Which CTA computes a tile never changes its arithmetic: bits unchanged.

The arithmetic is unchanged (one accumulator, K ascending, TRTLLM-gen's FC1 epilogue): every computed row is bitwise
the served pair's at the matching FC2 depth. The original module docstring follows.
"""

_ORIGINAL_DOC = """Persistent NVFP4 expert kernel for M <= 8 decode rows (CuTe DSL, SM100 family).

Wide builds (``ntok`` 16): the same kernel with ``ntok`` token columns -- MMA N, the B
operand stages, the compact SFB chunk, the FC1 staging tile and the tagged hand-off words
scale with it (``geometry``); everything below is written for the ``ntok = 8`` build,
whose constants are the module's ``NTOK`` ones.

One launch per MoE layer replaces TRTLLM-gen's routing-indices kernel, FC1
and FC2 for the rows of one expert-parallel window of ``L`` local experts
(32 = this rank's own block, 64 = the ring-buddy stack, 96 = the
three-window stack). The active local experts are a bit set of ``L / 32``
words (two words for ``L <= 64``); a step selects at most 64 distinct experts,
so the slot tables keep 64 slots for every window.

Work decomposition. Every CTA reads the ``[M, 8]`` window ids, builds the
sorted list of the ``E`` distinct local experts ("slots") and the same static
tile list::

    position p <  64 E : FC1 tile (slot p // 64, rows 128 (p % 64) ..)
    position p >= 64 E : FC2 tile (slot q // 32, rows 128 (q % 32) ..), q = p - 64 E

A slot is local when its id is in ``[0, L)`` and no earlier slot of the same
token names the same id (a repeated expert is routed once, through its first
slot, as TRTLLM-gen does). CTA ``c`` of a grid of ``G`` runs positions ``c, c +
G, c + 2 G, ...`` in that order. A tile is 128 weight rows by the whole K (4096): 16 k-blocks of 256
through a TMA ring into ``tcgen05`` block-scaled MMAs (M = 128 weight rows,
N = 8 token columns, K = 64 per instruction, one accumulator, K ascending; no
split-K, so each output is TRTLLM-gen's accumulation). All eight token
columns are computed for every active expert: a column depends only on its
own token, so the routed columns are the ones TRTLLM-gen computes, and no
permutation is needed.

FC1 -> FC2 hand-off. The FC1 epilogue of tile ``mt`` applies SwiGLU and the
NVFP4 quantization of the intermediate to its 64 intermediate columns
(TRTLLM-gen's arithmetic in its order, ``_swiglu_quant_to_stage``) and
stores them, for all 8 tokens, into the slot's
operand image in global memory -- the exact shared-memory image of the FC2 B
operand (16 KB FP4, swizzled) and its compact block scales (8 KB) -- then
publishes the tile with a per-tile flag holding the launch epoch. FC2 k-block
``kb`` reads intermediate columns ``[256 kb, 256 kb + 256)``, i.e. FC1 tiles
``4 kb .. 4 kb + 3`` of its slot only; the fetch warps poll the 64 flags
(one per lane) and bulk-copy each k-block's operand bytes into one of two
image buffers as soon as its own four flags are published, so an FC2 tile
streams its weights through the ring while the late intermediate columns are
still being produced.

Epochs. Every CTA keeps its own launch counter in the workspace; all CTAs of
a launch read the same value without synchronizing (each launch increments
every CTA's counter once), so flags never need clearing between launches or
graph replays. The grid size of a workspace is therefore fixed. A reader
accepts a word only when its tag equals the launch epoch, so a stale tag must
never equal it: the epoch skips 0 (the zero-initialized workspace's tag),
and every launch re-tags one inactive slot in rotation, so no tag is older
than 65 launches while the 32-bit counter repeats only every 2^32 - 1.

Warp roles: 0-3 epilogue (TMEM lanes 0-127), 4 MMA, 5 weight TMA, 6-7 load
the activation operand, then fetch the FC2 operand images (k-blocks 0-7 and
8-15).

Early ids (``early_expert_ids``, ``early_ids != 0``; compiled out otherwise). The
kernel's same-stream predecessor (``ops/comm/pool_gather_route``) publishes
the window ids as 64 single-copy-atomic 64-bit words ``(id, tag)`` at the
compile-time address ``early_ids``, the tag being the epoch this launch will
use (``ops/moe/early_expert_ids.py``), and triggers its dependents right after
its own dependency wait. This kernel then does not wait at entry: each CTA
reads its epoch, polls its ids until their tags equal it, routes, and the
weight TMA warp starts streaming at once and never waits; every other warp
executes ``griddepcontrol.wait`` after the routing, before its first access
to an activation, an output or the hand-off workspace. A word still stale at
the deadline makes its thread wait and read the plain ids (the same values)
and count a fallback.
"""

import os as _os

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.nvgpu import tcgen05
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, dsl_user_op

from .. import spin_timeout as _spin_timeout
from . import pex_ptx as ptx

# Streamed finalize: the served finalize's BF16 pack / unpack statements (``musespark_open_finalize_ar``), so the
# receive phase rounds exactly where the served one-shot finalize does.
try:
    from tensorrt_llm._torch.models.musespark_open_finalize_ar import _pack_bf16x2 as _fin_pack
    from tensorrt_llm._torch.models.musespark_open_finalize_ar import (
        _pack_publishable_bf16x2 as _fin_pack_publishable,
    )
    from tensorrt_llm._torch.models.musespark_open_finalize_ar import _unpack_bf16x2 as _fin_unpack
except ImportError:  # the stream builds need them; every other build runs without
    _fin_pack = _fin_pack_publishable = _fin_unpack = None

VEC = 8  # BF16 values per 16-byte column vector (the served finalize's thread map)

# Expert geometry (MuseSpark Open experts after the pool projection).
HIDDEN = 4096  # FC1 K, FC2 output rows
INTER = 4096  # FC2 K; FC1 has 2 * INTER gate/up rows
NTOK = 8  # MMA N: every token column of a decode step
TOP_K = 8
KTILE = 256  # K per ring stage (4 MMA instructions of K = 64)
FC1_KB = HIDDEN // KTILE  # 16
FC2_KB = INTER // KTILE  # 16
FC1_MT = 2 * INTER // 128  # 64 FC1 tiles per expert
FC2_MT = HIDDEN // 128  # 32 FC2 tiles per expert
TILES_PER_EXPERT = FC1_MT + FC2_MT
MAX_SLOTS = NTOK * TOP_K  # distinct experts a step can select

A_STAGE_BYTES = 128 * KTILE // 2
SFA_STAGE_BYTES = 128 * KTILE // 16
X_ROW_BYTES = HIDDEN // 2
X_SF_ROW_BYTES = HIDDEN // 16

# B operand stages of 8 rows x 128 FP4 bytes (one k-block each): 16 for the
# activations (FC1), then two FC2 image buffers of 16.
B_STAGE_BYTES = NTOK * KTILE // 2
X_STAGE0 = 0
IMG_STAGE0 = FC1_KB
IMG_BUFS = 2
B_STAGES = FC1_KB + IMG_BUFS * FC2_KB
# Compact SFB: only token rows 0..7 of each 128-row scale chunk are read by
# the N = 8 MMA, so consecutive 64-K chunks are stored 128 B apart
# (overlapping the unused rows) instead of 512 B.
SFB_CHUNK_STRIDE = 128
SFB_STAGE_STRIDE = 4 * SFB_CHUNK_STRIDE
SFB_BYTES = (B_STAGES - 1) * SFB_STAGE_STRIDE + 3 * SFB_CHUNK_STRIDE + 512

# One slot's FC2 operand image in global memory: B stages then compact SFB.
IMG_B_BYTES = FC2_KB * B_STAGE_BYTES
IMG_SF_BYTES = FC2_KB * SFB_STAGE_STRIDE
IMG_BYTES = IMG_B_BYTES + IMG_SF_BYTES
IMG_KB_TX = B_STAGE_BYTES + SFB_STAGE_STRIDE
# Tagged hand-off (``handoff=1``): each FC1 tile's 72 output words (64 code
# words, then 8 scale words) as 64-bit (payload, launch epoch) pairs.
TAG_TILE_WORDS = 72
TAG_TILE_BYTES = TAG_TILE_WORDS * 8
TAG_KB_BYTES = 4 * TAG_TILE_BYTES  # FC2 k-block kb reads FC1 tiles 4 kb .. 4 kb + 3
TAG_SLOT_BYTES = 64 * TAG_TILE_BYTES
TAG_LANE_WORDS = TAG_KB_BYTES // 8 // 32  # words per lane per k-block (9)
TAG_PASS_KB = 4  # k-blocks one fetch warp polls together
# FC1 tile output staged in shared memory: 8 rows x 32 FP4 bytes, then 8 x 4 scales.
HSTAGE_SF = NTOK * 32
HSTAGE_BYTES = HSTAGE_SF + NTOK * 4

#: Workspace bytes per slot, enough for either hand-off.
WS_SLOT_BYTES = max(IMG_BYTES, TAG_SLOT_BYTES)

#: Token columns a build is compiled for: the 8-row decode step, and the wide build of a
#: TP4 decode step of two requests.
NTOKS = (8, 16)


class Geometry:
    """The ``ntok``-dependent sizes of a build; ``Geometry(NTOK)`` is the module constants.

    B operand stages of ``ntok`` rows x 128 FP4 bytes; the compact SFB keeps token rows
    ``0 .. ntok - 1`` of each 128-row scale chunk (``16 ntok`` bytes apart); the FC1 tile's
    staged output is ``ntok`` rows x 32 code bytes then ``ntok`` x 4 scale bytes; a tagged
    tile is those ``9 ntok`` words.
    """

    def __init__(self, ntok: int):
        assert ntok in NTOKS, ntok
        self.ntok = ntok
        self.route = ntok * TOP_K  # (token, k) routing lanes
        self.b_stage_bytes = ntok * KTILE // 2
        self.sfb_chunk = 16 * ntok
        self.sfb_stage = 4 * self.sfb_chunk
        self.sfb_bytes = (B_STAGES - 1) * self.sfb_stage + 3 * self.sfb_chunk + 512
        self.img_b_bytes = FC2_KB * self.b_stage_bytes
        self.img_sf_bytes = FC2_KB * self.sfb_stage
        self.img_bytes = self.img_b_bytes + self.img_sf_bytes
        self.img_kb_tx = self.b_stage_bytes + self.sfb_stage
        self.tag_code_words = 8 * ntok
        self.tag_tile_words = 9 * ntok
        self.tag_tile_bytes = self.tag_tile_words * 8
        self.tag_kb_bytes = 4 * self.tag_tile_bytes
        self.tag_slot_bytes = 64 * self.tag_tile_bytes
        self.tag_lane_words = self.tag_kb_bytes // 8 // 32
        self.hstage_sf = ntok * 32
        self.hstage_bytes = self.hstage_sf + ntok * 4
        self.ws_slot_bytes = max(self.img_bytes, self.tag_slot_bytes)


_G8 = Geometry(NTOK)
assert (
    _G8.b_stage_bytes,
    _G8.sfb_chunk,
    _G8.sfb_stage,
    _G8.sfb_bytes,
    _G8.img_bytes,
    _G8.img_kb_tx,
    _G8.tag_tile_words,
    _G8.tag_lane_words,
    _G8.hstage_sf,
    _G8.hstage_bytes,
    _G8.ws_slot_bytes,
) == (
    B_STAGE_BYTES,
    SFB_CHUNK_STRIDE,
    SFB_STAGE_STRIDE,
    SFB_BYTES,
    IMG_BYTES,
    IMG_KB_TX,
    TAG_TILE_WORDS,
    TAG_LANE_WORDS,
    HSTAGE_SF,
    HSTAGE_BYTES,
    WS_SLOT_BYTES,
)

# Warp roles
EPI_WARPS = 4
MMA_WARP = 4
TMA_WARP = 5
FETCH_WARP0 = 6  # warps 6-7 fetch the FC2 operand images (k-blocks 0-7, 8-15)
X_WARP0 = 6  # warps 6-7 load the activation operand first
NUM_WARPS = 8
NUM_THREADS = 32 * NUM_WARPS
BAR_EPI = 1  # named barrier of the epilogue warps
BAR_X = 2  # named barrier of the activation loaders
BAR_ROUTE = 3  # named barrier of every warp but the weight TMA warp (routing)

# mbarriers (besides the ring and accumulator pipelines)
X_BAR = 0
IMG_FULL_BAR = 1  # IMG_BUFS x FC2_KB, one per (buffer, k-block)
IMG_EMPTY_BAR = IMG_FULL_BAR + IMG_BUFS * FC2_KB  # one per buffer
NUM_BAR = IMG_EMPTY_BAR + IMG_BUFS
# EXPERT_FIXED rows mode: per-k-block activation (FC1 B) barriers, the activation operand reloaded per FC1 tile
XF_BAR = NUM_BAR  # FC1_KB: slot's k-block kb landed (64 cp.async arrivals)
XE_BAR = (
    XF_BAR + FC1_KB
)  # FC1_KB: k-block kb's MMAs of the current FC1 tile completed (tcgen05.commit)
NUM_BAR_ALL = XE_BAR + FC1_KB
# PEXR claim mode: the tile hand-off ring of the claiming (weight TMA) warp
CLAIM_RING = 8
CF_BAR = NUM_BAR_ALL  # CLAIM_RING: entry written (1 arrival: the claimer)
CE_BAR = CF_BAR + CLAIM_RING  # CLAIM_RING: entry read by every consumer warp
NUM_BAR_CLAIM = CE_BAR + CLAIM_RING
CLAIM_CONSUMERS = 7  # MMA warp, warps 6 and 7, epilogue warps 0-3 (one arrival per warp)
CLAIM_EPOCHS = (
    3  # (2^32 - 1) % 3 == 0: epoch % 3 has no gap across the counter's wrap (epochs skip 0)
)
CLAIM_PHASES = 4  # FC1 own die, FC1 other die, FC2 own die, FC2 other die
CLAIM_KIND = 30  # code bit: FC2
CLAIM_DIE = 29  # code bit: die of the queue
CLAIM_IDX = (1 << CLAIM_DIE) - 1

TMEM_COLS = 128
TMEM_SFA_COL = 64
TMEM_SFB_COL = 80

# L2 policy of the weight stream (read once per launch): evict first, so the
# activations, operand images and flags stay in L2.
L2_EVICT_FIRST = 0x12F0000000000000

# FP32 constants of TRTLLM-gen's FC1 epilogue, exactly as its SASS holds them:
# log2(e) = 0x3FB8AA3B and 1/6 = 0x3E2AAAAB (a constant, not a runtime rcp).
LOG2E_F32 = 1.44269502162933349609375
RCP6_F32 = 0.16666667163372039794921875

# Workspace words per CTA (launch epochs)
MAX_CTAS = 1024
#: claim mode: the queue counters live in the epoch workspace from this word (grids up to CLAIM_WORD0 CTAs)
CLAIM_WORD0 = MAX_CTAS - 16

# Stress-test delay sites (``delay`` bits; compiled out when 0). A
# pseudo-random third of the CTAs, re-drawn every launch, spins 1..6 units of
# ``delay_ns`` on the global timer at each enabled site.
DELAY_ENTRY = 1  # whole CTA, right after the epoch is read
DELAY_PRODUCER = 2  # FC1 epilogue, before the tile's flag is published
DELAY_CONSUMER = 4  # fetch warp, before it polls a slot's flags

# Timeline mode (``trace``; compiled out when 0): per CTA, TRACE_WORDS global
# timer stamps (ns) in the workspace's trace buffer. ``trace >= 2`` also stamps
# TR_W0, for which the MMA warp waits for its first weight stage before the
# activation barrier (a different wait order from ``trace == 1`` and the
# untraced kernel).
TRACE_WORDS = 256
TR_ENTRY = 0  # before the dependency wait
TR_WAITED = 1  # after the wait and the epoch read
TR_ROUTED = 2  # slot tables built
TR_X = 3  # activation operand in shared memory
TR_EXIT = 4  # epilogue warps done
TR_TILES = 5  # (value) tiles of this CTA
TR_IDS = 6  # early ids: thread 0 saw its id word fresh (or fell back)
TR_W0 = 7  # (trace >= 2) the first weight stage of the CTA's first tile landed
TR_TILE0 = 8  # + 4 j: TMA starts tile j, MMA's first stage landed, MMA's last issue, epilogue done
TR_MAX_TILES = 24
TR_FETCH0 = TR_TILE0 + 4 * TR_MAX_TILES  # + j2: FC2 tile j2's operand image requested
TR_EPI0 = TR_FETCH0 + TR_MAX_TILES  # + 3 j: FC1 epilogue: accumulator ready, staged, stored
TR_FETCH1 = TR_EPI0 + 3 * TR_MAX_TILES  # + j2: as TR_FETCH0, for the second fetch warp
# (stream builds) per CTA: its last epilogue done, receive phase entered, every slot of its token arrived, output stored
TR_TEND = TR_FETCH1 + TR_MAX_TILES
TR_RX0 = TR_TEND + 1
TR_RXDATA = TR_TEND + 2
TR_RXDONE = TR_TEND + 3
TR_RXHDR = TR_TEND + 4  # thread 0's header word arrived
TR_RXFIRST = TR_TEND + 5  # warp 0's first complete slot
TR_RXSUM = TR_TEND + 6  # slot sums of squares reduced
TR_RXSCALE = TR_TEND + 7  # scales and sources loaded (combine starts)
TR_CEND = (
    TR_TEND + 8
)  # (pa1k, trace) every CTA: the very end of its work (after the receive phase if any)
assert TR_RXDONE < TRACE_WORDS
# PEX_EDGE stamp ring (``ps_base``): record word w of a CTA = trace word w (w < 56: ENTRY .. tile 11's
# stamps; word 5 = tiles | rows << 16 | smid << 32; word 6 = TR_WREL; word 7 = the launch epoch) or trace word w + 169
# (w >= 56: TR_RX0 .. TR_CEND).
TR_WREL = TR_IDS  # (rows-mode trace builds) griddepcontrol.wait returned (before any epoch read)
PS_REC = 64
PS_REGIONS = (
    9  # ring per row class: (rows // 8) % 9 (tile 8: b2..b8 -> 2..8; tile 16: b9..b16 -> 0..7)
)
PS_HI = TR_RX0 - 56
assert PS_HI + 63 == TR_CEND


@dsl_user_op
def _ld_u64(addr, *, loc=None, ip=None):
    """``ld.global.u64`` (stamp ring readback of this CTA's own trace words)."""
    return Int64(
        ptx._asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u64 $0, [$1];",
            "=l,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _prefetch_l2(addr, nbytes: int, *, loc=None, ip=None):
    """``cp.async.bulk.prefetch.L2.global``: ``nbytes`` (compile-time, multiple of 16) from ``addr`` into L2; no value read."""
    ptx._asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        f"cp.async.bulk.prefetch.L2.global [$0], {int(nbytes)};",
        "l",
        loc=loc,
        ip=ip,
    )


# Streamed finalize (``stream`` builds, S1). Every rank's FC2 epilogue stores each finished row
# (token t, selection k) of its slots, raw BF16, into slot (t, k) of every rank's receive area through one multicast
# address; a header word per (t, k) carries the source rank. Receive area per rank (identical layout behind the
# multicast and unicast addresses): 2 buffers x STREAM_MAX_TOKENS x 8 selections x HIDDEN BF16, then 2 buffers x
# STREAM_MAX_TOKENS x 8 header words. Filled with STREAM_SENTINEL: BF16 halves 0xFFFE are NaNs that no
# cvt.rn.satfinite.bf16 produces, so a half that still holds it has not landed (a 16-byte store may land in pieces).
# The buffer of a launch is its epoch's parity. One reader per slot: the CTA that finalizes token t, which writes the
# sentinel back after copying the words to shared memory (before its grid completes).
# PA1K16: 128 tokens per buffer, so the tile-16 band (65..128 rows) shares the area with the tile-8 band
# (the tile-8 builds only use the first 64 token slots of each buffer, at the new stride). Only with
# MUSESPARK_OPEN_TEP8_PEX16_EXPERTS__PA1K=1 (pex_experts validates the value); unset = 64 tokens, the tile-8
# P-A'1K receive layout (3 data buffers + headers) and its CTA-per-token claim bound, unchanged.
PA1K16_LAYOUT = _os.environ.get("MUSESPARK_OPEN_TEP8_PEX16_EXPERTS__PA1K", "").strip().lower() in (
    "1",
    "on",
)
STREAM_MAX_TOKENS = 128 if PA1K16_LAYOUT else 64
# H1 (DP2 x TP8 attention + EP16 MoE): an area of 192 / 256 tokens would enlarge the receive area (the
# 16-rank broadcast receive at 192-256 rows, and DP groups of 24-32 requests at mid). Empty (this build) = the layouts
# above, unchanged. Only the buffer stride changes: a call still receives at most one token per CTA of its grid.
_AREA_TOKENS = ""
if _AREA_TOKENS:
    STREAM_MAX_TOKENS = int(_AREA_TOKENS)
    assert STREAM_MAX_TOKENS in (64, 128, 192, 256), STREAM_MAX_TOKENS
#: (H1) rows-mode slot table: MUSESPARK_OPEN_PEX_ROWS_SLOTS (128 = served; 160 / 192 / 256 hold the tile-16 tables of 256
#: rows on 16 ranks, <= 32 + (2048 - 32) / 16 = 158 tiles, and of 192 rows on 8 ranks, <= 156).
ROWS_SLOTS = int(_os.environ.get("MUSESPARK_OPEN_PEX_ROWS_SLOTS", "128").strip() or "128")
assert ROWS_SLOTS in (128, 160, 192, 256), ROWS_SLOTS
STREAM_SENTINEL = 0xFFFEFFFE
STREAM_DBUF = STREAM_MAX_TOKENS * TOP_K * HIDDEN * 2
STREAM_HBUF = STREAM_MAX_TOKENS * TOP_K * 4
STREAM_NBUF = 3  # P-A'2K: three buffers (the receiver resets a buffer lazily, during the next call)
STREAM_BYTES = STREAM_NBUF * STREAM_DBUF + STREAM_NBUF * STREAM_HBUF
#: The receive phase's shared memory (the weight ring's, free once a CTA's tiles are done): the token's 8 x HIDDEN
#: BF16 words, then the 8 x 16 per-warp sums of squares, the 8 slot sums and the 8 source ranks.
RX_WORDS_BYTES = TOP_K * HIDDEN * 2
RX_WS = RX_WORDS_BYTES
RX_SUMS = RX_WS + TOP_K * 16 * 4
RX_SRC = RX_SUMS + TOP_K * 4
RX_BYTES = RX_SRC + TOP_K * 4
#: (pa1k) The receive area's own control workspace (``sx_ctl``, int32 [PA1K_CTL_WORDS], zero-initialized, one per receive
#: area, shared by every build that uses the area): words 0 .. MAX_CTAS - 1 = per-CTA receive epochs (the buffer of a launch is
#: its receive epoch % 3, so builds with separate tile workspaces can share one area and every rank agrees on the buffer as
#: long as every rank makes the same sequence of pa1k launches on it); PA1K_CTL0 + b = buffer b's last token count (the lazy
#: reset of the next launch); PA1K_RXQ0 + (e % 3) = the claimed receive-token queue of receive epoch e (claim builds).
PA1K_CTL0 = MAX_CTAS
PA1K_RXQ0 = MAX_CTAS + 4
PA1K_CTL_WORDS = MAX_CTAS + 8


class PersistentExpertsKernel:
    """CuTe DSL kernel object; one compiled instance per configuration."""

    def __init__(
        self,
        num_ctas: int,
        num_local: int,
        num_stages: int = 8,
        acc_stages: int = 4,
        delay: int = 0,
        delay_ns: int = 2000,
        trace: int = 0,
        balance: int = 0,
        order: int = 0,
        publish: int = 0,
        handoff: int = 0,
        fastroute: int = 0,
        early_ids: int = 0,
        early_fallbacks: int = 0,
        early_deadline_ns: int = 100_000,
        early_poll_ns: int = 32,
        ntok: int = NTOK,
        die_tab: int = 0,
        rows: int = 0,
        xshare: int = 0,
        fc2k: int = 64,
        claim: int = 0,
        stream: int = 0,
        sfence: int = 0,
        smode: int = 0,
        sbatch: int = 0,
        sback: int = 32,
        srx: int = 0,
        pa1k: int = 0,
        plz: int = 2,
        rxback: int = 0,
        rxsync: int = 0,
        prx: int = 0,
        entry: int = 0,
        tailpf: int = 0,
        rxf: int = 0,
        ps_base: int = 0,
        ps_capr: int = 0,
        gscat: int = 0,
        rxdev: int = 0,
        ngroups: int = 2,
    ):
        assert num_ctas <= MAX_CTAS
        # PEX_EDGE (default off; bitwise: control flow / load timing / L2 prefetch only):
        # entry 1: the launch prologue that reads only this grid's own workspace (epoch word, the P-A'1K area's receive
        #   epoch, the die table, the first claim and the next set's zeroing) runs BEFORE griddepcontrol.wait, and the
        #   prerouted tables (nnc, c2b, c2m, p2t) are read in ONE round after it (every table word below the call's table
        #   bound is loaded speculatively next to nnc; one CTA barrier) instead of nnc -> barrier -> tables -> barrier.
        #   Safe pre-wait: the predecessor (ring_buddy_assign, PDL TRIGGER after its own wait) releases this grid only
        #   after its own dependency wait returned, so every kernel before it on the stream, the previous pex launch of
        #   this workspace included, has completed (each executes griddepcontrol.wait before it completes).
        # tailpf N: (off by default) the weight TMA warp issues cp.async.bulk.prefetch.L2 of a claimed FC2 tile's weights + scales (288 KB)
        #   when the claim is among the last N of its die queue or a steal; the last round's tiles then stream at the
        #   L2-fill rate instead of the 8-stage ring's in-flight limit. A prefetch reads no value: bits unchanged.
        # ps_base / ps_capr (measurement, needs trace 1): at the end of every CTA, 64 words of its trace row (stamps,
        #   tiles, receive phase) are copied into a ring of ps_capr launches at the compile-time address ps_base.
        assert entry in (0, 1) and (entry == 0 or (rows != 0 and claim != 0)), (
            "entry: rows-mode claim builds"
        )
        assert tailpf >= 0 and (tailpf == 0 or claim != 0), "tailpf: claim builds"
        assert ps_base == 0 or (trace == 1 and ps_capr > 0), "ps ring: trace 1 builds"
        self.entry = entry
        self.tailpf = tailpf
        self.ps_base = ps_base
        self.ps_capr = ps_capr
        # Residency-independent schedule (module docstring): per-die atomic claim queues instead of static lists.
        assert claim in (0, 1), claim
        assert claim == 0 or (
            early_ids == 0
            and fastroute == 0
            and balance == 0
            and order == 0
            and trace < 2
            and num_ctas <= CLAIM_WORD0
        ), "claim mode: no early ids / fastroute / balance / order"
        self.claim = claim
        self.nd = (
            2 if die_tab != 0 else 1
        )  # claim mode: queues per kind (one per die with the die-local stacks)
        # Die-local schedule: address of an int32 table (0 = off, the served static queue): entry smid =
        # (die << 16) | rank of the SM among its die's SMs, entries 256 / 257 = SMs of die 0 / 1. Each CTA runs its
        # die's tiles (weights in a die-alternating stack; FC1 / FC2 tile mt is assigned to die (mt // 8) % 2)
        # cyclically; die 1 also takes die 0's last FC2 tiles when die 0 would need more
        # rounds than the full grid. Needs balance 0 and order 0.
        self.die_tab = die_tab
        # EXPERT_FIXED rows mode: prerouted tile-8 tables (the served TRTLLM-gen pair's contract) instead of window ids:
        # slot = 8-row tile s of nne (expert c2b[s], permuted rows 8 s .. c2m[s], token p2t[p]); the activation rows
        # are gathered per FC1 tile (cp.async, zero-filled past the slot's rows, k-block barriers); FC2 row j of
        # slot s goes to permuted row 8 s + j of the output. ids = p2t, index = c2b, plus lim = c2m, nne = nnc.
        self.rows = rows
        # slot capacity: the served window-id routing selects at most NTOK * TOP_K = 64 experts; rows mode holds the
        # prerouted table's tiles, <= 64 experts + (rows * 8 - 64) / 8 = 120 at 64 rows: 128 (workspace sized to match)
        # (16-row tables, 65..128 rows: <= 64 experts + (128 * 8 - 64) / 16 = 124 tiles)
        self.ms = ROWS_SLOTS if rows else MAX_SLOTS
        assert rows == 0 or (early_ids == 0 and fastroute == 0), (
            "rows mode: no early ids, no fastroute"
        )
        # xshare (rows mode): FC2 image buffer 0 aliases the FC1 activation stages (every CTA runs all of its FC1 tiles
        # before its first FC2 tile, and the first fetch into buffer 0 waits for the last FC1 tile's MMAs), so the B
        # operand needs FC1_KB + FC2_KB stages instead of FC1_KB + 2 FC2_KB: the freed shared memory goes to weight stages.
        # xshare 2: one FC2 image buffer only (the activation stages): the B operand is FC1_KB stages, and the next FC2
        # tile's image streams in only after the previous FC2 tile's MMAs; frees shared memory for weight stages.
        assert xshare == 0 or rows != 0, "xshare needs rows mode"
        assert xshare in (0, 1, 2), xshare
        self.xshare = xshare
        self.img_bufs = 1 if xshare == 2 else IMG_BUFS
        # FC2 MMA depth: 64 = the SM100-family kind::mxf4nvf4 instruction (FC1 always), 128 = the SM107 (Rubin) K = 128
        # instruction, the one the served sm107a tile-8 FC2 cubin (m128x8x128) issues: its FP32 partial sums round
        # differently from two K = 64 instructions, so only the matching depth reproduces the served FC2 bit for bit.
        assert fc2k in (64, 128), fc2k
        self.fc2k = fc2k
        # S1 streamed finalize (module constants STREAM_*): rows mode, 8-row tiles, at most STREAM_MAX_TOKENS tokens.
        # The FC2 epilogue multicasts raw rows instead of storing them locally; then the CTAs that own a token's
        # finalize poll, run the served finalize arithmetic of every rank and store the summed row
        # (``_stream_receive``).
        # PA1K16: the tile-16 tables (ntok 16, 65..128 rows) stream too, P-A'1K only, on the staged publish
        # (sbatch): each 16 x 128 FC2 tile is staged row-major (4 KiB) and published as two 8-row halves of 256-byte row
        # segments. With xshare the activation stages hold the FC2 operand image, so those builds stage in their own
        # shared-memory area (``pstage``) instead of the activation stages.
        assert stream == 0 or (
            rows != 0 and (ntok == NTOK or (pa1k != 0 and prx == 0 and sbatch in (1, 2, 4, 8)))
        ), (
            "stream needs rows mode on 8-row tiles (16-row tiles: P-A'1K q2 receive on the staged publish only)"
        )
        assert stream == 0 or _fin_unpack is not None, "stream needs the served finalize's helpers"
        assert stream == 0 or RX_BYTES <= num_stages * A_STAGE_BYTES, (
            "the receive phase lives in the weight ring"
        )
        self.stream = stream
        # (stream, diagnosis) 1: fence.acq_rel.sys after every FC2 tile's fabric stores; 2: once after the CTA's last tile;
        # 3: once at the receive phase's start
        self.sfence = sfence
        # (stream) the fabric store flavour (pex_ptx._FABRIC_ST_V4): 0 st.global, 1 st.global.wt, 2 multimem.st.relaxed.sys,
        # 3 st.relaxed.sys
        self.smode = smode
        # (stream) 0: each lane stores its 16 bytes from the FC2 epilogue (64-byte row segments); n > 0: FC2 tiles are
        # staged in shared memory (the activation stages, 8 tiles) and published n tiles at a time (1: every tile,
        # 8: at the CTA's end) as 256-byte row segments (16 threads per row)
        assert sbatch in (0, 1, 2, 4, 8), sbatch
        assert smode != 4 or sbatch != 0, "the unicast diagnosis runs on the staged publish only"
        self.sbatch = sbatch
        # (stream) the receive polls' back-off between passes (ns)
        self.sback = sback
        # (stream, diagnosis) 0: publish + receive in one launch; 1: publish only (no receive phase); 2: receive only
        # (the caller passes an empty table, so the launch has no tiles)
        self.srx = srx
        # P-A'1K: the receive inside pex with the P-A'2K numerics. After its last tile the
        # receiver CTA of token j polls the token's 8 raw rows (payload-as-flag, every stale vector's load in flight, no
        # store into a receive slot while polling), then ONE FP32 sum of the 8 slots in selection order (order only;
        # = pa2k_rx at cl 1, bit for bit) and stores the BF16 row locally. No header words (no per-rank partial).
        # plz: the lazy sentinel reset of the previous call's buffer (3 buffers): 1 by the receiver CTA just before it
        # polls; 2 by every CTA's epilogue warps before their first accumulator (grid-strided, far from any poll).
        # rxback: nanosleep (ns) between poll passes (0 = none). The receive epoch (the buffer), the previous call's token
        # count and the receive-token queue live in the receive area's control workspace ``sx_ctl`` (PA1K_CTL_WORDS).
        # Receivers: on the static schedules the SMs with the fewest tiles (``%smid`` with die_tab, else the last CTAs);
        # with ``claim`` (the default base) every CTA, once its tile ring is empty (so every tile of the launch
        # is claimed by a running CTA), claims ONE receive token from the atomic queue of its receive epoch: the grid has
        # >= STREAM_MAX_TOKENS CTAs and every CTA runs once, so each token is claimed exactly once by a running CTA, and its
        # local rows come from tiles held by running CTAs that never wait on a receiver (no %smid map: a late CTA on a
        # reused SM can neither repeat a token nor leave one unfinalized).
        assert pa1k == 0 or (stream != 0 and srx == 0), (
            "pa1k is a stream build with its receive phase"
        )
        assert stream == 0 or claim == 0 or pa1k != 0 or srx == 1, (
            "claim: the S1 receive map is %smid-keyed (use pa1k)"
        )
        # (H1) the bound is per call: receive tokens <= num_ctas, checked by the host (the area may be larger than the grid)
        assert pa1k == 0 or claim == 0 or num_ctas >= min(STREAM_MAX_TOKENS, 128), (
            "claimed receive needs a CTA per token"
        )
        assert plz in (1, 2), plz
        # (pa1k, AL diagnostic) prx 1: the receive keeps the SERVED finalize's arithmetic (S1's ``_stream_receive``: per-rank BF16
        # partials recomputed from the source-rank header words, summed in rank order; bit for bit the served one-shot finalize)
        # instead of P-A'1K's single FP32 8-slot sum. Same producer (plus header words), same claimed receive tokens, same area.
        assert prx in (0, 1) and (prx == 0 or pa1k != 0), prx
        self.prx = prx
        # H1 group scatter (DP2 x TP8 attention + EP16 MoE): each slot row goes only to its token's DP group
        # (8 ranks) instead of every rank's area through the world multicast. Tokens [0, gsplit) are group 0's, [gsplit,
        # num_tokens) group 1's; slot (t, k) lands at the group-local token t - g gsplit of each of the group's 8 receive
        # areas by 8 unicast fabric stores (256-byte row segments, the staged publish). Runtime contract of a gscat call:
        # sx_mc = int64[16] table of receive-area unicast bases (group 0's 8 ranks, then group 1's), sx_rank = gsplit,
        # sx_recv = this rank's own area, sx_rw / sx_out = its group's first token, sx_rxn = its group's token count.
        # Receive arithmetic = P-A'1K q2 (the group-local index changes where a row lands, not what is summed).
        # H1_SERVE group multicast (gscat 2): the same group-local index, but ONE store per row segment to the
        # token's group's multicast address (sx_mc = int64[2]: this rank's store address for group 0, then group 1: the
        # group's own 8-rank object for its own group, a {this rank} + 8-rank object for the other), so the NVLink switch
        # replicates it to the group's 8 receive areas only (half the broadcast's ingress, one egress store).
        assert gscat in (0, 1, 2) and (
            gscat == 0 or (pa1k != 0 and prx == 0 and sbatch != 0 and smode == 0)
        ), gscat
        # (EP32_BENCH) gscat 2 over ``ngroups`` DP groups (2: H1; 4: DP4 x TP8 attention + EP32 MoE): tokens [g gsplit,
        # (g + 1) gsplit) are group g's; sx_mc = int64[ngroups] store addresses (own group's object, then {this rank} +
        # group g's 8 ranks for every other g). The 2-group build is unchanged.
        assert ngroups in (2, 4) and (ngroups == 2 or gscat == 2), (gscat, ngroups)
        self.ngroups = ngroups
        # Bound of the cross-CTA / cross-rank waits, read when the kernel is built (ops/spin_timeout.py, the
        # ``spin_timeout`` lever; 0 = unbounded, the original code).
        self.spin_ns = int(_spin_timeout.SPIN_TIMEOUT_NS)
        self.gscat = gscat
        # (H1_SERVED_BUILD) rxdev 1 (gscat 2 only): the receive-token count is the int32 at sx_ctl word PA1K_CTL_WORDS
        # (this group's valid rows of the step, written in stream order before the launch) clamped to [0, sx_rxn] (sx_rxn =
        # the group's rows of the call), as the router push clamps the same word: a padded row of
        # the call layout is placed nowhere (selection -1), so no slot row of it lands and no CTA may wait for one. The
        # lazy reset records the same count, so it resets exactly the tokens the launch received.
        assert rxdev in (0, 1) and (rxdev == 0 or gscat == 2), rxdev
        self.rxdev = rxdev
        self.pa1k = pa1k
        self.plz = plz
        self.rxback = rxback
        # (diagnosis) CTA barriers the trace build has, without stamps: 1 after the poll, 2 after the row store,
        # 4 at every CTA's end (after the receive phase)
        self.rxsync = rxsync
        # PEX_RECV (default off; bitwise to the rxf 0 receive: the same statements, moved or spread):
        # rxf & 1: each thread's per-vector sum of squares is computed inside the poll loop as soon as that vector is fresh
        #   (only the warp / CTA reductions, the scales and the combine remain after the last arrival);
        # rxf & 2: the 16 (slot, half) warp sums of a thread run as ONE transposed butterfly (offsets 16, 8, 4, 2 halve the
        #   value set, 1 finishes; 16 shuffles instead of 80, each value's tree identical to warp_reduction_sum's);
        # rxf & 4: two CTAs per token while 2 * tokens <= grid (claim c -> token c >> 1, half c & 1): both poll and reduce the
        #   whole token, each combines and stores its half of the columns.
        # rxf & 8: as 1, software-pipelined: each pass issues its loads first, then computes the sums of squares of the vectors
        #   found fresh by the PREVIOUS pass (from register copies taken before the loads, so the math overlaps the load latency
        #   instead of delaying the detection); the last pass's vectors are summed after the loop (excludes 1).
        assert (
            rxf in range(16)
            and (rxf & 9) != 9
            and (rxf == 0 or (pa1k != 0 and prx == 0 and claim != 0))
        ), rxf
        assert (rxf & 4) == 0 or plz == 2, "rxf 4: the lazy reset must be grid-strided (plz 2)"
        self.rxf = rxf
        self.b_stages = FC1_KB + (self.img_bufs - 1) * FC2_KB if self.xshare else B_STAGES
        self.img_stage0 = 0 if self.xshare else IMG_STAGE0
        # (stream + sbatch) the FC2 staging area: the activation stages (idle during FC2 without xshare), else ``pstage``
        # Only under the PA1K16 knob (or a tile-16 stream build, which needs it); knob off = the tile-8 staging
        self.own_stage = int(
            stream != 0 and sbatch != 0 and xshare != 0 and (PA1K16_LAYOUT or ntok != NTOK)
        )
        self.pstage_bytes = max(sbatch, 1) * ntok * 128 * 2 if self.own_stage else 16
        # hstage words (9 ntok): staged selections at [0, sbatch ntok), the staged tiles' mt at [8 ntok, 8 ntok + sbatch)
        assert stream == 0 or (sbatch <= 8 and 8 * ntok + sbatch <= 9 * ntok)
        assert die_tab == 0 or (balance == 0 and order == 0 and fastroute == 0), (
            "die-local schedule replaces balance / order (and needs the routing through shared memory)"
        )
        assert num_local in (32, 64, 96)
        # fastroute's warp-local bit set is two words wide
        assert num_local <= 64 or fastroute == 0, "fastroute supports windows up to 64"
        self.g = Geometry(ntok)
        self.ntok = ntok
        # compact SFB bytes of this build's B stages (Geometry's sfb_bytes is for B_STAGES)
        self.sfb_bytes = (self.b_stages - 1) * self.g.sfb_stage + 3 * self.g.sfb_chunk + 512
        assert acc_stages * ntok <= TMEM_SFA_COL
        # A wide build's slot table keeps 64 slots: at most 64 distinct local experts.
        assert ntok == NTOK or (num_local <= 64 and early_ids == 0)
        if early_ids != 0 and (fastroute != 0 or early_fallbacks == 0):
            # The fast route reads the ids from global memory in the TMA warp,
            # which never waits in early mode.
            raise ValueError(
                "the persistent kernel's early-ids variant needs a fallback counter and the "
                "routing through shared memory (fastroute 0)"
            )
        self.num_ctas = num_ctas
        self.num_local = num_local
        # Words of the active-expert bit set and entries of the expert -> slot
        # table: 2 and 64 for every window up to 64 experts.
        self.bitmap_words = 3 if num_local > 64 else 2
        self.expert_slots = max(MAX_SLOTS, num_local)
        self.num_stages = num_stages
        self.acc_stages = acc_stages
        self.delay = delay
        self.delay_ns = delay_ns
        self.trace = trace
        self.balance = balance
        self.order = order
        self.publish = publish
        self.handoff = handoff
        self.fastroute = fastroute
        self.early_ids = early_ids
        self.early_fallbacks = early_fallbacks
        self.early_deadline_ns = early_deadline_ns
        self.early_poll_ns = early_poll_ns
        self.sf_vec_size = 16
        self.cta_group = tcgen05.CtaGroup.ONE
        self.mma_inst_mn = (128, ntok)
        self.mma_tiler = (128, ntok, KTILE)

    def _sw(self, r):
        """The 128-byte swizzle's XOR row of operand row ``r`` (rows 8 apart share one).

        A plain Python method: the ``ntok = 8`` build traces ``r`` itself.
        """
        if self.ntok == NTOK:
            return r
        return r % 8

    def _setup(self):
        if cutlass.const_expr(self.fc2k == 128):
            import cutlass.utils.rubin_helpers as sm107_utils

            self.tiled_mma2 = sm107_utils.make_blockscaled_trivial_tiled_mma(
                cutlass.Float4E2M1FN,
                cutlass.Float4E2M1FN,
                tcgen05.OperandMajorMode.K,
                tcgen05.OperandMajorMode.K,
                cutlass.Float8E4M3FN,
                self.sf_vec_size,
                self.cta_group,
                (128, self.ntok, 128),
            )
        self.tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            cutlass.Float4E2M1FN,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            cutlass.Float8E4M3FN,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_mn,
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (self.tiled_mma.thr_id.shape,)
        )
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, cutlass.Float4E2M1FN, self.num_stages
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            self.tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_stages
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, cutlass.Float4E2M1FN, self.b_stages
        )
        # Standard SFB layout (defines the TMEM layout) and the compact SMEM
        # layout actually used for storage (see SFB_CHUNK_STRIDE and ``Geometry``).
        self.sfb_smem_layout_std = blockscaled_utils.make_smem_layout_sfb(
            self.tiled_mma, self.mma_tiler, self.sf_vec_size, self.b_stages
        )
        self.sfb_smem_layout_staged = cute.make_layout(
            self.sfb_smem_layout_std.shape,
            stride=((((16, 4), 0), (0, 1)), 0, self.g.sfb_chunk, self.g.sfb_stage),
        )

    @cute.jit
    def run(
        self,
        w13_ptr: cute.Pointer,
        w13_sf_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        w2_sf_ptr: cute.Pointer,
        x_addr: Int64,
        xsf_addr: Int64,
        ids_addr: Int64,
        scale_c_addr: Int64,
        alpha1_addr: Int64,
        alpha2_addr: Int64,
        rows_addr: Int64,
        index_addr: Int64,
        epoch_addr: Int64,
        flag_addr: Int64,
        img_addr: Int64,
        trace_addr: Int64,
        lim_addr: Int64,
        nne_addr: Int64,
        num_tokens: Int32,
        sx_recv: Int64,
        sx_mc: Int64,
        sx_e2p: Int64,
        sx_rw: Int64,
        sx_norm: Int64,
        sx_out: Int64,
        sx_rank: Int32,
        sx_eps: Float32,
        sx_ctl: Int64,
        sx_rxn: Int32,
        stream,
    ):
        self._setup()
        w13 = cute.make_tensor(
            w13_ptr,
            cute.make_ordered_layout((2 * INTER, HIDDEN, self.num_local), order=(1, 0, 2)),
        )
        w2 = cute.make_tensor(
            w2_ptr, cute.make_ordered_layout((HIDDEN, INTER, self.num_local), order=(1, 0, 2))
        )
        w13_sf = cute.make_tensor(
            w13_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(w13.shape, self.sf_vec_size)
        )
        w2_sf = cute.make_tensor(
            w2_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(w2.shape, self.sf_vec_size)
        )
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), self.tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        tma_atom_a1, tma_a1 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, w13, a_smem_layout, self.mma_tiler, self.tiled_mma, self.cluster_layout_vmnk.shape
        )
        tma_atom_sfa1, tma_sfa1 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            w13_sf,
            sfa_smem_layout,
            self.mma_tiler,
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tma_atom_a2, tma_a2 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, w2, a_smem_layout, self.mma_tiler, self.tiled_mma, self.cluster_layout_vmnk.shape
        )
        tma_atom_sfa2, tma_sfa2 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            w2_sf,
            sfa_smem_layout,
            self.mma_tiler,
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )

        @cute.struct
        class SharedStorage:
            ring_mbar: cute.struct.MemRange[cutlass.Int64, 2 * self.num_stages]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2 * self.acc_stages]
            b_mbar: cute.struct.MemRange[
                cutlass.Int64, NUM_BAR_CLAIM if self.claim else NUM_BAR_ALL
            ]
            claim_q: cute.struct.MemRange[cutlass.Int32, CLAIM_RING if self.claim else 1]
            tmem_holding: cutlass.Int32
            hstage: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int64, self.g.hstage_bytes // 8], 16
            ]
            misc: cute.struct.MemRange[cutlass.Int32, 8]
            bitmap: cute.struct.MemRange[cutlass.Uint32, self.bitmap_words]
            slot_ids: cute.struct.MemRange[cutlass.Int32, self.g.route]
            slot_expert: cute.struct.MemRange[cutlass.Int32, self.ms]
            slot_mask: cute.struct.MemRange[cutlass.Uint32, self.ms]
            slot_k: cute.struct.MemRange[cutlass.Int32, self.ms * self.ntok]
            expert_slot: cute.struct.MemRange[cutlass.Int32, self.expert_slots]
            slot_scalars: cute.struct.MemRange[cutlass.Float32, 3 * self.ms]
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float4E2M1FN, cute.cosize(self.a_smem_layout_staged.outer)
                ],
                1024,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float8E4M3FN, cute.cosize(self.sfa_smem_layout_staged)
                ],
                1024,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float4E2M1FN, cute.cosize(self.b_smem_layout_staged.outer)
                ],
                1024,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, self.sfb_bytes], 1024
            ]
            # (PA1K16) the FC2 staging area of stream builds with xshare (16 bytes otherwise, never used)
            pstage: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int64, self.pstage_bytes // 8], 16
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            self.tiled_mma,
            self.tiled_mma2 if self.fc2k == 128 else self.tiled_mma,
            tma_atom_a1,
            tma_a1,
            tma_atom_sfa1,
            tma_sfa1,
            tma_atom_a2,
            tma_a2,
            tma_atom_sfa2,
            tma_sfa2,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.sfb_smem_layout_std,
            x_addr,
            xsf_addr,
            ids_addr,
            scale_c_addr,
            alpha1_addr,
            alpha2_addr,
            rows_addr,
            index_addr,
            epoch_addr,
            flag_addr,
            img_addr,
            trace_addr,
            lim_addr,
            nne_addr,
            num_tokens,
            sx_recv,
            sx_mc,
            sx_e2p,
            sx_rw,
            sx_norm,
            sx_out,
            sx_rank,
            sx_eps,
            sx_ctl,
            Int64(w2_ptr.toint()) if self.tailpf != 0 else Int64(0),
            Int64(w2_sf_ptr.toint()) if self.tailpf != 0 else Int64(0),
            sx_rxn,
        ).launch(
            grid=[self.num_ctas, 1, 1],
            block=[NUM_THREADS, 1, 1],
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=True,
        )

    # ------------------------------------------------------------------
    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma2: cute.TiledMma,
        tma_atom_a1: cute.CopyAtom,
        mA1: cute.Tensor,
        tma_atom_sfa1: cute.CopyAtom,
        mSFA1: cute.Tensor,
        tma_atom_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        tma_atom_sfa2: cute.CopyAtom,
        mSFA2: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfb_smem_layout_staged: cute.Layout,
        sfb_smem_layout_std: cute.Layout,
        x_addr: Int64,
        xsf_addr: Int64,
        ids_addr: Int64,
        scale_c_addr: Int64,
        alpha1_addr: Int64,
        alpha2_addr: Int64,
        rows_addr: Int64,
        index_addr: Int64,
        epoch_addr: Int64,
        flag_addr: Int64,
        img_addr: Int64,
        trace_addr: Int64,
        lim_addr: Int64,
        nne_addr: Int64,
        num_tokens: Int32,
        sx_recv: Int64,
        sx_mc: Int64,
        sx_e2p: Int64,
        sx_rw: Int64,
        sx_norm: Int64,
        sx_out: Int64,
        sx_rank: Int32,
        sx_eps: Float32,
        sx_ctl: Int64,
        w2_addr: Int64,
        w2sf_addr: Int64,
        sx_rxn: Int32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        # (H1) tokens this rank receives (its DP group's); 0 = every token of the call (the served contract)
        rx_n = num_tokens
        if sx_rxn > 0:
            rx_n = sx_rxn
        if cutlass.const_expr(self.rxdev != 0):
            # min(max(valid, 0), sx_rxn): the router push's clamp of the same word (shared_ep_router rows_dev), sx_rxn =
            # this group's rows of the call (the captured step's)
            rv = Int32(ptx.ld_relaxed_gpu_u32(sx_ctl + Int64(PA1K_CTL_WORDS * 4)))
            if rv < Int32(0):
                rv = Int32(0)
            if rv > sx_rxn:
                rv = sx_rxn
            rx_n = rv
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        cta, _, _ = cute.arch.block_idx()
        grid, _, _ = cute.arch.grid_dim()
        cta = Int32(cta)
        grid = Int32(grid)
        grid0 = grid

        if warp_idx == TMA_WARP:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a1)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_sfa1)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a2)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_sfa2)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        ring = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ring_mbar.data_ptr(),
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=A_STAGE_BYTES + SFA_STAGE_BYTES,
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=self.acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, EPI_WARPS),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        b_mbar = storage.b_mbar.data_ptr()
        if warp_idx == MMA_WARP:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(NUM_BAR):
                    cute.arch.mbarrier_init(b_mbar + i, 1)
                if cutlass.const_expr(self.rows != 0):
                    for i in cutlass.range_constexpr(FC1_KB):
                        cute.arch.mbarrier_init(b_mbar + XF_BAR + i, 64)
                        cute.arch.mbarrier_init(b_mbar + XE_BAR + i, 1)
                if cutlass.const_expr(self.claim != 0):
                    for i in cutlass.range_constexpr(CLAIM_RING):
                        cute.arch.mbarrier_init(b_mbar + CF_BAR + i, 1)
                        cute.arch.mbarrier_init(b_mbar + CE_BAR + i, CLAIM_CONSUMERS)
        cute.arch.mbarrier_init_fence()
        if warp_idx == 0:
            cute.arch.alloc_tmem(TMEM_COLS, storage.tmem_holding)

        s_misc = storage.misc.get_tensor(cute.make_layout(8))
        s_bitmap = storage.bitmap.get_tensor(cute.make_layout(self.bitmap_words))
        s_ids = storage.slot_ids.get_tensor(cute.make_layout(self.g.route))
        s_slot_expert = storage.slot_expert.get_tensor(cute.make_layout(self.ms))
        s_slot_mask = storage.slot_mask.get_tensor(cute.make_layout(self.ms))
        s_slot_k = storage.slot_k.get_tensor(cute.make_layout(self.ms * self.ntok))
        s_expert_slot = storage.expert_slot.get_tensor(cute.make_layout(self.expert_slots))
        if tidx < self.ms:
            s_slot_mask[tidx] = Uint32(0)
            s_expert_slot[tidx] = Int32(-1)
        if cutlass.const_expr(self.expert_slots > self.ms):
            if (tidx >= self.ms) & (tidx < self.expert_slots):
                s_expert_slot[tidx] = Int32(-1)
        for i in cutlass.range_constexpr(self.ms * self.ntok // NUM_THREADS):
            s_slot_k[tidx + i * NUM_THREADS] = Int32(TOP_K)  # above every slot index (atomic min)
        if tidx < self.bitmap_words:
            s_bitmap[tidx] = Uint32(0)
        cute.arch.sync_threads()
        epoch = Uint32(0)
        rxe = Uint32(0)
        cnt = Int64(0)
        die = Int32(0)
        pre = Uint32(0)
        num_slots = Int32(0)
        grid = grid0
        total = Int32(0)
        n_early = Int32(0)
        if cutlass.const_expr(self.entry == 0):
            if tidx == 0:
                self._stamp(trace_addr, cta, TR_ENTRY)

            # Everything below reads tensors written by earlier kernels or touches
            # the workspace shared with the previous launch. With early ids only the
            # epoch (this grid's own workspace word; the previous launch completed
            # before the predecessor's wait returned, and the predecessor triggers
            # after that wait) and the tagged ids are read before the wait below.
            if cutlass.const_expr(self.early_ids == 0):
                cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(self.rows != 0):
                    if tidx == 0:
                        self._stamp(trace_addr, cta, TR_WREL)
            # With ``fastroute`` the weight TMA warp routes on its own
            # (``_tma_producer``) and skips the CTA's routing barriers, so its first
            # loads go out one ids load after the wait.
            epoch = Uint32(0)
            if cutlass.const_expr(self.fastroute == 0):
                epoch = self._next_epoch(epoch_addr, cta)
            else:
                if warp_idx != TMA_WARP:
                    epoch = self._next_epoch(epoch_addr, cta)
            # The receive area's epoch (its buffer = rxe % 3): the area's own per-CTA counter when pa1k (one area may serve
            # several builds), else the launch epoch (the S1 / P-A'2K stream builds' contract).
            rxe = epoch
            if cutlass.const_expr(self.pa1k != 0):
                rxe = self._next_epoch(sx_ctl, cta)
            if cutlass.const_expr(self.early_ids == 0):
                if tidx == 0:
                    self._stamp(trace_addr, cta, TR_WAITED)
            if cutlass.const_expr(self.delay & DELAY_ENTRY):
                self._delay_spin(DELAY_ENTRY * 53, cta)

            # PEXR claim mode: this launch's queue counters (set epoch % 3); the weight TMA warp claims its first tile of its
            # die's FC1 queue now, so the claim's round trip overlaps the routing, and CTA 0 zeroes the next epoch's set.
            cnt = Int64(0)
            die = Int32(0)
            pre = Uint32(0)
            if cutlass.const_expr(self.claim != 0):
                cnt = epoch_addr + Int64(CLAIM_WORD0 * 4) + Int64(epoch % Uint32(CLAIM_EPOCHS)) * 16
                if warp_idx == TMA_WARP:
                    if cutlass.const_expr(self.die_tab != 0):
                        die = (
                            Int32(
                                ptx.ld_u32(Int64(self.die_tab) + Int64(Int32(ptx.smid_u32())) * 4)
                            )
                            >> 16
                        )
                    if lane == 0:
                        pre = ptx.atom_add_relaxed_gpu_u32(cnt + Int64(die) * 4, Uint32(1))
                if (cta == 0) & (tidx == 0):
                    nxt = epoch + Uint32(1)
                    if nxt == Uint32(0):
                        nxt = Uint32(1)
                    nb = (
                        epoch_addr + Int64(CLAIM_WORD0 * 4) + Int64(nxt % Uint32(CLAIM_EPOCHS)) * 16
                    )
                    for k in cutlass.range_constexpr(4):
                        ptx.st_relaxed_gpu_u32(nb + k * 4, Uint32(0))
                    if cutlass.const_expr(self.pa1k != 0):
                        # the receive-token queue of the next receive epoch (same reasoning: launch rxe - 2 used it, launch
                        # rxe + 1 on this area reads it only after its dependency wait, i.e. after this launch completed)
                        rn = rxe + Uint32(1)
                        if rn == Uint32(0):
                            rn = Uint32(1)
                        ptx.st_relaxed_gpu_u32(
                            sx_ctl + Int64(PA1K_RXQ0 * 4) + Int64(rn % Uint32(STREAM_NBUF)) * 4,
                            Uint32(0),
                        )

            if cutlass.const_expr(self.rows == 0):
                # -------- window ids -> sorted slots of the active local experts --------
                # Warps 0-1, one lane per (token, slot).
                if tidx < self.g.route:
                    t = tidx // TOP_K
                    gid = Int32(-1)
                    if t < num_tokens:
                        if cutlass.const_expr(self.early_ids != 0):
                            gid = self._early_id(tidx, ids_addr, epoch, trace_addr, cta)
                        else:
                            gid = Int32(ptx.ld_u32(ids_addr + tidx * 4))
                    local = (gid >= 0) & (gid < self.num_local)
                    lid = Int32(-1)
                    if local:
                        lid = gid
                        ptx.atom_or_shared_u32(
                            Int32(storage.bitmap.data_ptr().toint()) + (gid // 32) * 4,
                            Uint32(1) << Uint32(gid % 32),
                        )
                    s_ids[tidx] = lid
                self._route_barrier(warp_idx)
                # Every thread has read its epoch word: advance it for the next launch.
                if tidx == 0:
                    ptx.st_relaxed_gpu_u32(epoch_addr + cta * 4, epoch)
                    s_misc[0] = ptx.popc_u32(s_bitmap[0]) + ptx.popc_u32(s_bitmap[1])
                    if cutlass.const_expr(self.bitmap_words > 2):
                        s_misc[0] = s_misc[0] + ptx.popc_u32(s_bitmap[2])
                if tidx < self.num_local:
                    e = tidx
                    word = s_bitmap[e // 32]
                    if ((word >> Uint32(e % 32)) & Uint32(1)) != Uint32(0):
                        below = word & ((Uint32(1) << Uint32(e % 32)) - Uint32(1))
                        prefix = ptx.popc_u32(below)
                        if e >= 32:
                            prefix = prefix + ptx.popc_u32(s_bitmap[0])
                        if cutlass.const_expr(self.bitmap_words > 2):
                            if e >= 64:
                                prefix = prefix + ptx.popc_u32(s_bitmap[1])
                        s_slot_expert[prefix] = e
                        s_expert_slot[e] = prefix
                self._route_barrier(warp_idx)
                if tidx < self.g.route:
                    lid = s_ids[tidx]
                    if lid >= 0:
                        t = tidx // TOP_K
                        sl = s_expert_slot[lid]
                        # A token that names one local expert in several slots is routed
                        # to it once, through its first such slot (TRTLLM-gen's routing
                        # also lays out one row per (token, expert)): the smallest k wins.
                        ptx.atom_min_shared_s32(
                            Int32(storage.slot_k.data_ptr().toint()) + (sl * self.ntok + t) * 4,
                            tidx % TOP_K,
                        )
                        ptx.atom_or_shared_u32(
                            Int32(storage.slot_mask.data_ptr().toint()) + sl * 4,
                            Uint32(1) << Uint32(t),
                        )
                self._route_barrier(warp_idx)
            else:
                # EXPERT_FIXED rows mode: slots = the prerouted tile-8 tables (nne tiles; tokens kept in s_slot_k)
                cute.arch.sync_threads()
                if tidx == 0:
                    # every thread has read its epoch word: advance it for the next launch
                    ptx.st_relaxed_gpu_u32(epoch_addr + cta * 4, epoch)
                    if cutlass.const_expr(self.pa1k != 0):
                        ptx.st_relaxed_gpu_u32(sx_ctl + cta * 4, rxe)
                    nn = Int32(ptx.ld_u32(nne_addr))
                    if nn > self.ms:
                        nn = Int32(self.ms)
                    s_misc[0] = nn
                cute.arch.sync_threads()
                ns = s_misc[0]
                if tidx < ns:
                    s_slot_expert[tidx] = Int32(ptx.ld_u32(index_addr + tidx * 4))
                    nr = Int32(ptx.ld_u32(lim_addr + tidx * 4)) - tidx * self.ntok
                    s_slot_mask[tidx] = (Uint32(1) << Uint32(nr)) - Uint32(1)
                for i in cutlass.range_constexpr(self.ms * self.ntok // NUM_THREADS):
                    idx = tidx + i * NUM_THREADS
                    if idx < ns * self.ntok:
                        s_slot_k[idx] = Int32(ptx.ld_u32(ids_addr + idx * 4))
                cute.arch.sync_threads()
            # (with fastroute the TMA warp reads unsynchronized values here and
            # never uses them)
            num_slots = s_misc[0]
            grid, total, n_early = self._schedule(num_slots, cta, grid0)
            if cutlass.const_expr(self.die_tab != 0):
                grid, total, n_early = self._die_schedule(num_slots, grid0)
            if cutlass.const_expr(self.trace != 0):
                if tidx == 0:
                    self._stamp(trace_addr, cta, TR_ROUTED)
                    if cutlass.const_expr(self.claim == 0):
                        mine = Int32(0)
                        if self._p0(cta, n_early) < total:
                            mine = (total - self._p0(cta, n_early) + grid - 1) // grid
                        ptx.st_u64(
                            trace_addr + (Int64(cta) * TRACE_WORDS + TR_TILES) * 8, Int64(mine)
                        )
        else:
            # Entry (constructor note): this grid's own workspace before the wait, the tables in one round after it
            epoch = self._next_epoch(epoch_addr, cta)
            rxe = epoch
            if cutlass.const_expr(self.pa1k != 0):
                rxe = self._next_epoch(sx_ctl, cta)
            dent = Int32(0)
            dg0 = Int32(0)
            dg1 = Int32(0)
            if cutlass.const_expr(self.die_tab != 0):
                tab = Int64(self.die_tab)
                dent = Int32(ptx.ld_u32(tab + Int64(Int32(ptx.smid_u32())) * 4))
                dg0 = Int32(ptx.ld_u32(tab + Int64(256 * 4)))
                dg1 = Int32(ptx.ld_u32(tab + Int64(257 * 4)))
            cnt = epoch_addr + Int64(CLAIM_WORD0 * 4) + Int64(epoch % Uint32(CLAIM_EPOCHS)) * 16
            if warp_idx == TMA_WARP:
                if cutlass.const_expr(self.die_tab != 0):
                    die = dent >> 16
                if lane == 0:
                    pre = ptx.atom_add_relaxed_gpu_u32(cnt + Int64(die) * 4, Uint32(1))
            if (cta == 0) & (tidx == 0):
                nxt = epoch + Uint32(1)
                if nxt == Uint32(0):
                    nxt = Uint32(1)
                nb = epoch_addr + Int64(CLAIM_WORD0 * 4) + Int64(nxt % Uint32(CLAIM_EPOCHS)) * 16
                for k in cutlass.range_constexpr(4):
                    ptx.st_relaxed_gpu_u32(nb + k * 4, Uint32(0))
                if cutlass.const_expr(self.pa1k != 0):
                    rn = rxe + Uint32(1)
                    if rn == Uint32(0):
                        rn = Uint32(1)
                    ptx.st_relaxed_gpu_u32(
                        sx_ctl + Int64(PA1K_RXQ0 * 4) + Int64(rn % Uint32(STREAM_NBUF)) * 4,
                        Uint32(0),
                    )
            # every thread has read its epoch word(s): advance them for the next launch
            cute.arch.sync_threads()
            if tidx == 0:
                ptx.st_relaxed_gpu_u32(epoch_addr + cta * 4, epoch)
                if cutlass.const_expr(self.pa1k != 0):
                    ptx.st_relaxed_gpu_u32(sx_ctl + cta * 4, rxe)
                self._stamp(trace_addr, cta, TR_ENTRY)
            cute.arch.griddepcontrol_wait()
            if tidx == 0:
                self._stamp(trace_addr, cta, TR_WREL)
                self._stamp(trace_addr, cta, TR_WAITED)
            if cutlass.const_expr(self.delay & DELAY_ENTRY):
                self._delay_spin(DELAY_ENTRY * 53, cta)
            # one round: nnc next to every table word below the call's table bound (ring_buddy_assign.meta_sizes: c2b / c2m
            # hold `ctas` words, p2t ctas * tile + 1), so no load reads past a table
            nn = Int32(ptx.ld_u32(nne_addr))
            slots = num_tokens * TOP_K
            filled = slots
            if filled > 64:
                filled = Int32(64)
            bound = filled + (slots - filled) // self.ntok
            if bound > self.ms:
                bound = Int32(self.ms)
            ex = Int32(0)
            lm = Int32(0)
            if tidx < bound:
                ex = Int32(ptx.ld_u32(index_addr + tidx * 4))
                lm = Int32(ptx.ld_u32(lim_addr + tidx * 4))
            kv = []
            for i in cutlass.range_constexpr(self.ms * self.ntok // NUM_THREADS):
                idx = tidx + i * NUM_THREADS
                v = Int32(TOP_K)
                if idx < bound * self.ntok:
                    v = Int32(ptx.ld_u32(ids_addr + idx * 4))
                kv.append(v)
            if nn > self.ms:
                nn = Int32(self.ms)
            if tidx < nn:
                s_slot_expert[tidx] = ex
                s_slot_mask[tidx] = (Uint32(1) << Uint32(lm - tidx * self.ntok)) - Uint32(1)
            for i in cutlass.range_constexpr(self.ms * self.ntok // NUM_THREADS):
                idx = tidx + i * NUM_THREADS
                if idx < nn * self.ntok:
                    s_slot_k[idx] = kv[i]
            if tidx == 0:
                s_misc[0] = nn
            cute.arch.sync_threads()
            num_slots = nn
            grid, total, n_early = self._schedule(num_slots, cta, grid0)
            if cutlass.const_expr(self.die_tab != 0):
                grid, total, n_early = self._die_schedule_v(num_slots, grid0, dent, dg0, dg1)
            if cutlass.const_expr(self.trace != 0):
                if tidx == 0:
                    self._stamp(trace_addr, cta, TR_ROUTED)
        sq = Int32(storage.claim_q.data_ptr().toint())
        if cutlass.const_expr(self.early_ids != 0):
            # Early ids: the weight TMA warp streams now and never waits (it reads
            # only weights); every other warp waits for the predecessor here,
            # before any activation, output or hand-off access.
            if warp_idx != TMA_WARP:
                cute.arch.griddepcontrol_wait()
            if tidx == 0:
                self._stamp(trace_addr, cta, TR_WAITED)

        if warp_idx == TMA_WARP:
            self._tma_producer(
                tma_atom_a1,
                mA1,
                tma_atom_sfa1,
                mSFA1,
                tma_atom_a2,
                mA2,
                tma_atom_sfa2,
                mSFA2,
                a_smem_layout_staged,
                sfa_smem_layout_staged,
                tiled_mma,
                cluster_layout_vmnk,
                storage,
                ring,
                ids_addr,
                num_tokens,
                cta,
                grid0,
                s_slot_expert,
                num_slots,
                grid,
                n_early,
                total,
                trace_addr,
                b_mbar,
                sq,
                cnt,
                die,
                pre,
                w2_addr,
                w2sf_addr,
            )
        if warp_idx == MMA_WARP:
            self._mma_issuer(
                tiled_mma,
                tiled_mma2,
                storage,
                ring,
                acc_pipe,
                b_mbar,
                a_smem_layout_staged,
                sfa_smem_layout_staged,
                b_smem_layout_staged,
                sfb_smem_layout_staged,
                sfb_smem_layout_std,
                cta,
                grid,
                num_slots,
                n_early,
                total,
                trace_addr,
                sq,
            )
        if warp_idx >= X_WARP0:
            j0 = Int32(0)  # claim mode: the ring entry the fetch loop starts at, and its tile code
            c0 = Int32(-2)  # (-2: not read yet)
            if cutlass.const_expr(self.rows != 0):
                n_fc1, j0, c0 = self._load_x_rows(
                    tidx - 32 * X_WARP0,
                    x_addr,
                    xsf_addr,
                    storage,
                    b_mbar,
                    s_slot_mask,
                    s_slot_k,
                    cta,
                    grid,
                    num_slots,
                    n_early,
                    total,
                    sq,
                )
                if cutlass.const_expr(self.xshare != 0):
                    # FC2 image buffer 0 = the activation stages: the first fetch waits for the last FC1 tile's MMAs
                    if n_fc1 > 0:
                        for kb in cutlass.range_constexpr(FC1_KB):
                            cute.arch.mbarrier_wait(b_mbar + XE_BAR + kb, (n_fc1 - 1) % 2)
            else:
                self._load_x(tidx - 32 * X_WARP0, x_addr, xsf_addr, num_tokens, storage, b_mbar)
            if tidx == 32 * X_WARP0:
                self._stamp(trace_addr, cta, TR_X)
            if warp_idx >= FETCH_WARP0:
                if cutlass.const_expr(self.handoff == 0):
                    self._fetch_images(
                        warp_idx - FETCH_WARP0,
                        lane,
                        storage,
                        b_mbar,
                        flag_addr,
                        img_addr,
                        epoch,
                        cta,
                        grid,
                        num_slots,
                        n_early,
                        total,
                        trace_addr,
                        sq,
                        j0,
                        c0,
                    )
                else:
                    self._fetch_tagged(
                        warp_idx - FETCH_WARP0,
                        lane,
                        storage,
                        b_mbar,
                        img_addr,
                        epoch,
                        cta,
                        grid,
                        num_slots,
                        n_early,
                        total,
                        trace_addr,
                        sq,
                        j0,
                        c0,
                    )
        if warp_idx < EPI_WARPS:
            # off the critical path and the tail: the epilogue warps are idle
            # until the first accumulator
            if cutlass.const_expr(self.rows == 0):
                if cta == 0:
                    self._write_row_map(
                        tidx, index_addr, num_tokens, s_ids, s_expert_slot, s_slot_k
                    )
            self._retag_rotation_slot(tidx, flag_addr, img_addr, epoch, cta, grid0, num_slots)
            if cutlass.const_expr(self.pa1k != 0 and self.plz == 2):
                self._pa1k_reset_grid(tidx, cta, grid0, rxe, sx_ctl, rx_n, sx_recv)
            self._epilogue(
                tiled_mma,
                tidx,
                warp_idx,
                lane,
                storage,
                acc_pipe,
                s_slot_expert,
                s_slot_mask,
                s_slot_k,
                num_tokens,
                scale_c_addr,
                alpha1_addr,
                alpha2_addr,
                rows_addr,
                flag_addr,
                img_addr,
                epoch,
                cta,
                grid,
                num_slots,
                n_early,
                total,
                trace_addr,
                sx_mc,
                sx_e2p,
                sx_rank,
                b_mbar,
                sq,
                rxe,
            )
            if cutlass.const_expr(self.stream != 0 and self.sfence == 2):
                ptx.fence_acq_rel_sys()
            if cutlass.const_expr(self.pa1k != 0 and self.claim != 0):
                # this CTA's tile ring is empty, so every tile of the launch is claimed: claim one receive token
                # (published to the CTA by the barrier before the receive phase)
                if tidx == 0:
                    s_misc[1] = Int32(
                        ptx.atom_add_relaxed_gpu_u32(
                            sx_ctl + Int64(PA1K_RXQ0 * 4) + Int64(rxe % Uint32(STREAM_NBUF)) * 4,
                            Uint32(1),
                        )
                    )
            # the successor (the finalize all-reduce) may start launching
            cute.arch.griddepcontrol_launch_dependents()
            # every epilogue warp is done with TMEM before it is released
            ptx.bar_sync(BAR_EPI, 32 * EPI_WARPS)
            if tidx == 0:
                self._stamp(trace_addr, cta, TR_EXIT)
                if cutlass.const_expr(self.stream != 0):
                    self._stamp(trace_addr, cta, TR_TEND)
            if warp_idx == 0:
                tmem_ptr = cute.arch.retrieve_tmem_ptr(
                    Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding
                )
                cute.arch.dealloc_tmem(tmem_ptr, TMEM_COLS)
        if cutlass.const_expr(self.stream != 0 and self.srx != 1):
            # every warp's role is done: the ring and the activation stages are free for the receive phase
            cute.arch.sync_threads()
            if cutlass.const_expr(self.sfence == 3):
                # diagnosis: every CTA's fabric stores performed before any of its threads polls
                ptx.fence_acq_rel_sys()
            jc = Int32(-1)
            if cutlass.const_expr(self.pa1k != 0 and self.claim != 0):
                jc = s_misc[1]
            if cutlass.const_expr(self.pa1k != 0 and self.prx == 1):
                self._stream_receive(
                    tidx,
                    warp_idx,
                    lane,
                    cta,
                    grid0,
                    storage,
                    rxe,
                    num_tokens,
                    trace_addr,
                    sx_recv,
                    sx_e2p,
                    sx_rw,
                    sx_norm,
                    sx_out,
                    sx_eps,
                    jc,
                )
            elif cutlass.const_expr(self.pa1k != 0):
                self._pa1k_receive(
                    tidx,
                    warp_idx,
                    lane,
                    cta,
                    grid0,
                    storage,
                    rxe,
                    rx_n,
                    trace_addr,
                    sx_recv,
                    sx_rw,
                    sx_norm,
                    sx_out,
                    sx_eps,
                    sx_ctl,
                    jc,
                )
                if cutlass.const_expr(self.trace != 0):
                    cute.arch.sync_threads()
                    if tidx == 0:
                        self._stamp(trace_addr, cta, TR_CEND)
                elif cutlass.const_expr(self.rxsync & 4):
                    cute.arch.sync_threads()
            else:
                self._stream_receive(
                    tidx,
                    warp_idx,
                    lane,
                    cta,
                    grid0,
                    storage,
                    epoch,
                    num_tokens,
                    trace_addr,
                    sx_recv,
                    sx_e2p,
                    sx_rw,
                    sx_norm,
                    sx_out,
                    sx_eps,
                    jc,
                )
        if cutlass.const_expr(self.ps_base != 0):
            # Stamp ring (measurement): this CTA's trace row -> record (epoch % ps_capr, cta)
            cute.arch.sync_threads()
            if tidx < PS_REC:
                src = tidx
                if tidx >= 56:
                    src = tidx + PS_HI
                val = _ld_u64(trace_addr + (Int64(cta) * TRACE_WORDS + Int64(src)) * 8)
                if tidx == TR_TILES:
                    val = (
                        (val & Int64(0xFFFF))
                        | (Int64(num_tokens) << 16)
                        | (Int64(Int32(ptx.smid_u32())) << 32)
                    )
                if tidx == TR_W0:
                    val = Int64(epoch)
                slot = Int64((num_tokens // 8) % PS_REGIONS) * self.ps_capr + Int64(
                    epoch % Uint32(self.ps_capr)
                )
                ptx.st_u64(
                    Int64(self.ps_base)
                    + ((slot * Int64(grid0) + Int64(cta)) * PS_REC + Int64(tidx)) * 8,
                    val,
                )

    # ------------------------------------------------------------------
    @cute.jit
    def _next_epoch(self, epoch_addr, cta):
        """This launch's epoch: the CTA's stored counter plus one, never 0.

        Tag value 0 is what a zero-initialized workspace holds, so it is
        never a launch epoch; the counter goes ``0xFFFFFFFF -> 1``.
        """
        epoch = ptx.ld_relaxed_gpu_u32(epoch_addr + cta * 4) + Uint32(1)
        if epoch == Uint32(0):
            epoch = Uint32(1)
        return epoch

    @cute.jit
    def _early_id(self, tidx, ids_addr, epoch, trace_addr, cta):
        """Early ids: slot ``tidx``'s window id, from its tagged word once the tag is ``epoch``.

        The word is one 64-bit ``(id, tag)`` the predecessor stored with a
        single-copy-atomic relaxed store, so a fresh tag implies a fresh id. A
        word still stale after ``early_deadline_ns`` (the predecessor did not
        publish for this launch) makes this thread wait for the predecessor and
        read the plain ids instead, and counts one fallback.
        """
        word = Int64(self.early_ids) + Int64(tidx) * 8
        lo, hi = ptx.ld_relaxed_gpu_u64_pair(word)
        if hi != epoch:
            t0 = ptx.globaltimer_u64()
            t = t0
            while (hi != epoch) & (t - t0 < Int64(self.early_deadline_ns)):
                if cutlass.const_expr(self.early_poll_ns > 0):
                    ptx.nanosleep(self.early_poll_ns)
                lo, hi = ptx.ld_relaxed_gpu_u64_pair(word)
                t = ptx.globaltimer_u64()
        gid = Int32(lo)
        if hi != epoch:
            cute.arch.griddepcontrol_wait()
            gid = Int32(ptx.ld_u32(ids_addr + tidx * 4))
            ptx.red_add_relaxed_gpu_u32(Int64(self.early_fallbacks), Uint32(1))
        if tidx == 0:
            self._stamp(trace_addr, cta, TR_IDS)
        return gid

    @cute.jit
    def _write_row_map(self, tidx, index_addr, num_tokens, s_ids, s_expert_slot, s_slot_k):
        """CTA 0's epilogue warps: ``index[t, k] = t * 8 + k`` for a slot routed here, else -1.

        A slot is routed here when its id is local and it is the first slot of
        its token naming that expert, i.e. the ``k`` the slot table kept, so
        every valid entry names a row the FC2 epilogue writes. Runs after the
        routing barriers; the finalize reads the map only after this grid has
        completed.
        """
        if tidx < self.g.route:
            t = tidx // TOP_K
            if t < num_tokens:
                out = Int32(-1)
                lid = s_ids[tidx]
                if lid >= 0:
                    if s_slot_k[s_expert_slot[lid] * self.ntok + t] == tidx % TOP_K:
                        out = tidx
                ptx.st_u32(index_addr + tidx * 4, Uint32(out))

    @cute.jit
    def _retag_rotation_slot(self, tidx, flag_addr, img_addr, epoch, cta, grid0, num_slots):
        """Epilogue warps: stamp this launch's epoch on one inactive slot's hand-off words.

        The rotation slot is ``epoch % 64``. When it is not active in this
        launch, nothing reads it now, and the CTAs of the full grid together
        overwrite all of its tags (tagged words, or flags with ``handoff=0``)
        with the current epoch. Active slots are rewritten by their FC1
        producers. So every slot's tags are rewritten at least once every 65
        launches (64 residues plus the skipped epoch 0), a tag is never more
        than 65 launches old, and a stale tag can equal the current epoch only
        after a full trip of the 32-bit counter, which is impossible within
        65 launches.
        """
        r = Int32(epoch % Uint32(self.ms))
        if r >= num_slots:
            words = FC1_MT
            if cutlass.const_expr(self.handoff != 0):
                words = FC1_MT * self.g.tag_tile_words
            # word w of the slot goes to CTA w % grid0, epilogue thread (w // grid0) % 128
            i = Int32(tidx)
            while i * grid0 + cta < words:
                w = i * grid0 + cta
                if cutlass.const_expr(self.handoff != 0):
                    ptx.st_relaxed_gpu_u64_pair(
                        img_addr + Int64(r) * self.g.tag_slot_bytes + Int64(w) * 8,
                        Uint32(0),
                        epoch,
                    )
                else:
                    ptx.st_relaxed_gpu_u32(flag_addr + (r * FC1_MT + w) * 4, epoch)
                i = i + 32 * EPI_WARPS

    @cute.jit
    def _stamp(self, trace_addr, cta, word):
        """Timeline mode: the global timer into this CTA's trace word ``word``."""
        if cutlass.const_expr(self.trace != 0):
            ptx.st_u64(
                trace_addr + (Int64(cta) * TRACE_WORDS + Int64(word)) * 8, ptx.globaltimer_u64()
            )

    @cute.jit
    def _tile_stamp(self, trace_addr, cta, j, which):
        """Timeline mode: stamp ``which`` of this CTA's ``j``-th tile."""
        if cutlass.const_expr(self.trace != 0):
            if j < TR_MAX_TILES:
                self._stamp(trace_addr, cta, TR_TILE0 + 4 * j + which)

    # ------------------------------------------------------------------
    @cute.jit
    def _schedule(self, num_slots, cta, grid):
        """(working grid, this CTA's tile-list length, early slots) of a launch."""
        total = num_slots * TILES_PER_EXPERT
        if cutlass.const_expr(self.balance != 0):
            # Keep the number of rounds the full grid needs, on as few CTAs as
            # that allows, so every working CTA runs the same number of tiles.
            rounds = (total + grid - 1) // grid
            if rounds > 0:
                wgrid = (total + rounds - 1) // rounds
                if cta >= wgrid:
                    total = Int32(0)
                grid = wgrid
        n_early = Int32(0)
        if cutlass.const_expr(self.order != 0):
            n_early = self._early_slots(num_slots, grid)
        return grid, total, n_early

    @cute.jit
    def _die_schedule(self, num_slots, grid0):
        """Die-local schedule: (die grid, die list length, packed (die, die-0 kept, rank))."""
        tab = Int64(self.die_tab)
        sm = Int32(ptx.smid_u32())
        ent = Int32(ptx.ld_u32(tab + Int64(sm) * 4))
        g0 = Int32(ptx.ld_u32(tab + Int64(256 * 4)))
        g1 = Int32(ptx.ld_u32(tab + Int64(257 * 4)))
        d = ent >> 16
        r = ent & 0xFFFF
        half = num_slots * (TILES_PER_EXPERT // 2)
        rounds = (num_slots * TILES_PER_EXPERT + grid0 - 1) // grid0
        n0 = g0 * rounds
        if n0 > half:
            n0 = half
        grid = g0
        total = n0
        if d != 0:
            grid = g1
            total = half + (half - n0)
        return grid, total, (d << 28) | (n0 << 14) | r

    @cute.jit
    def _die_schedule_v(self, num_slots, grid0, ent, g0, g1):
        """``_die_schedule`` on die-table words read earlier (entry build)."""
        d = ent >> 16
        r = ent & 0xFFFF
        half = num_slots * (TILES_PER_EXPERT // 2)
        rounds = (num_slots * TILES_PER_EXPERT + grid0 - 1) // grid0
        n0 = g0 * rounds
        if n0 > half:
            n0 = half
        grid = g0
        total = n0
        if d != 0:
            grid = g1
            total = half + (half - n0)
        return grid, total, (d << 28) | (n0 << 14) | r

    @cute.jit
    def _p0(self, cta, n_early):
        """First list position of this CTA: its index (served queue) or its rank on its die (die-local)."""
        p0 = cta
        if cutlass.const_expr(self.die_tab != 0):
            p0 = n_early & 0x3FFF
        return p0

    @cute.jit
    def _ids_bitmap(self, lane, ids_addr, num_tokens):
        """One warp: the 64-bit set of active local experts (two words), on every lane.

        Both id loads go out before either is used (indices past the last
        row are clamped to a valid word and then ignored).
        """
        n_ids = num_tokens * TOP_K
        gids = []
        for i in cutlass.range_constexpr(self.g.route // 32):
            idx = lane + 32 * i
            src = idx
            if idx >= n_ids:
                src = n_ids - 1
            gids.append(Int32(ptx.ld_u32(ids_addr + src * 4)))
        lo = Uint32(0)
        hi = Uint32(0)
        for i in cutlass.range_constexpr(self.g.route // 32):
            gid = gids[i]
            if (lane + 32 * i < n_ids) & (gid >= 0) & (gid < self.num_local):
                if gid < 32:
                    lo = lo | (Uint32(1) << Uint32(gid))
                else:
                    hi = hi | (Uint32(1) << Uint32(gid - 32))
        return ptx.redux_or_u32(lo), ptx.redux_or_u32(hi)

    @cute.jit
    def _route_barrier(self, warp_idx):
        """A routing barrier: every warp, or every warp but the TMA warp (fastroute)."""
        if cutlass.const_expr(self.fastroute != 0):
            if warp_idx != TMA_WARP:
                ptx.bar_sync(BAR_ROUTE, NUM_THREADS - 32)
        else:
            cute.arch.sync_threads()

    @cute.jit
    def _nth_expert(self, lo, hi, slot):
        """The local expert of ``slot``: the ``slot``-th set bit of the 64-bit set."""
        c0 = ptx.popc_u32(lo)
        e = Int32(0)
        if slot < c0:
            e = ptx.fns_u32(lo, slot + 1)
        else:
            e = 32 + ptx.fns_u32(hi, slot - c0 + 1)
        return e

    @cute.jit
    def _early_slots(self, num_slots, grid):
        """Order 1: how many leading slots get all their FC1 tiles before the
        round that mixes FC1 and FC2 tiles.

        Those are the slots whose FC2 tiles fall into that mixed round; their
        FC1 tiles come first, slot-major. The other slots' FC1 tiles follow
        tile-row-major across slots, so the last FC1 round holds only the
        highest rows, which FC2 reads in its last k-blocks. When the mixed
        round is the last round (or there is none) every slot is row-major:
        then the FC2 tiles that wait do so only for their last k-blocks.
        """
        fc1_total = num_slots * FC1_MT
        rounds = (num_slots * TILES_PER_EXPERT + grid - 1) // grid
        early = Int32(0)
        if fc1_total > 0:
            r_mixed = fc1_total // grid
            in_mixed = grid * (r_mixed + 1) - fc1_total
            if (in_mixed < grid) & (r_mixed + 1 < rounds):
                early = (in_mixed + FC2_MT - 1) // FC2_MT
                if early > num_slots:
                    early = num_slots
                cap = (grid * r_mixed) // FC1_MT
                if early > cap:
                    early = cap
        return early

    @cute.jit
    def _decode(self, p, num_slots, n_early):
        """Tile position -> (is FC2, slot, 128-row tile index within the slot)."""
        if cutlass.const_expr(self.die_tab != 0):
            return self._decode_die(p, num_slots, n_early)
        fc1_total = num_slots * FC1_MT
        is_fc2 = Int32(0)
        slot = p // FC1_MT
        mt = p - slot * FC1_MT
        if cutlass.const_expr(self.order != 0):
            # early slots slot-major, then the rest tile-row-major
            if p >= n_early * FC1_MT:
                if p < fc1_total:
                    q = p - n_early * FC1_MT
                    rest = num_slots - n_early
                    mt = q // rest
                    slot = n_early + (q - mt * rest)
        if p >= fc1_total:
            q = p - fc1_total
            is_fc2 = Int32(1)
            slot = q // FC2_MT
            mt = q - slot * FC2_MT
        return is_fc2, slot, mt

    @cute.jit
    def _decode_die(self, p, num_slots, n_early):
        """Die-local list position -> tile: die d's list is its FC1 tiles slot-major (rows 128 mt, mt // 8 % 2 == d),
        then its FC2 tiles slot-major; die 1's list continues with die 0's list from position n0 (its last FC2 tiles)."""
        d = n_early >> 28
        n0 = (n_early >> 14) & 0x3FFF
        half = num_slots * (TILES_PER_EXPERT // 2)
        q = p
        dd = d
        if q >= half:
            q = n0 + (q - half)
            dd = Int32(0)
        f1 = num_slots * (FC1_MT // 2)
        is_fc2 = Int32(0)
        slot = q // (FC1_MT // 2)
        i = q - slot * (FC1_MT // 2)
        if q >= f1:
            is_fc2 = Int32(1)
            q2 = q - f1
            slot = q2 // (FC2_MT // 2)
            i = q2 - slot * (FC2_MT // 2)
        mt = (i // 8) * 16 + dd * 8 + (i % 8)
        return is_fc2, slot, mt

    # ------------------------------------------------------------------
    # PEXR claim mode (``claim=1``): per-die atomic tile queues, handed to the warps through a shared-memory ring
    @cute.jit
    def _decode_claim(self, code, num_slots):
        """Claimed tile code -> (is FC2, slot, 128-row tile index). Code = kind << 30 | die << 29 | queue index; a die's
        queue holds its tiles slot-major (die-local: tile ``mt`` with ``mt // 8 % 2 == die``; one queue per kind without
        a die table: every tile of the slot)."""
        kind = (code >> CLAIM_KIND) & 1
        dq = (code >> CLAIM_DIE) & 1
        i = code & CLAIM_IDX
        per = Int32(FC1_MT // self.nd)
        if kind != 0:
            per = Int32(FC2_MT // self.nd)
        slot = i // per
        ii = i - slot * per
        mt = ii
        if cutlass.const_expr(self.die_tab != 0):
            mt = (ii // 8) * 16 + dq * 8 + (ii % 8)
        return kind, slot, mt

    @cute.jit
    def _claim_next(self, cnt, phase, die, num_slots, lane, pre, use_pre):
        """Weight TMA warp (all lanes): the next tile code of this CTA, or -1 when every queue is empty, and the phase.

        Phases: 0 = own die's FC1 queue, 1 = the other die's FC1 queue (steal), 2 = own die's FC2 queue, 3 = the other
        die's FC2 queue (steal); without a die table, 0 and 2 only. A phase whose claim comes back past its queue's
        length is left for good (the counters only grow), so FC2 tiles are claimed only after both FC1 queues are
        empty. ``use_pre``: the phase-0 claim already issued at entry (``pre``, valid on every lane)."""
        code = Int32(-1)
        found = Int32(0)
        up = use_pre
        while (found == 0) & (phase < CLAIM_PHASES):
            kind = phase // 2
            dq = die
            if (phase % 2) != 0:
                dq = 1 - die
            n = num_slots * (FC1_MT // self.nd)
            if kind != 0:
                n = num_slots * (FC2_MT // self.nd)
            idx = Int32(0)
            if up != 0:
                idx = Int32(pre)
                up = Int32(0)
            else:
                v = Uint32(0)
                if lane == 0:
                    v = ptx.atom_add_relaxed_gpu_u32(cnt + Int64(kind * 2 + dq) * 4, Uint32(1))
                idx = Int32(ptx.shfl_idx0_u32(v))
            if (idx >= 0) & (idx < n):
                code = (kind << CLAIM_KIND) | (dq << CLAIM_DIE) | idx
                found = Int32(1)
            else:
                phase = phase + (3 - self.nd)
        return code, phase

    @cute.jit
    def _claim_put(self, b_mbar, sq, j, code, lane):
        """Claimer: tile code ``code`` into ring entry ``j % CLAIM_RING`` once every consumer warp read its previous use."""
        i = j % CLAIM_RING
        if j >= CLAIM_RING:
            cute.arch.mbarrier_wait(b_mbar + CE_BAR + i, (j // CLAIM_RING - 1) % 2)
        if lane == 0:
            ptx.sts_u32(sq + i * 4, Uint32(code))
            cute.arch.mbarrier_arrive(b_mbar + CF_BAR + i)
        cute.arch.sync_warp()

    @cute.jit
    def _claim_get(self, b_mbar, sq, j, lane):
        """Consumer warp: the ``j``-th tile code of this CTA (-1 = no more tiles); releases the entry (one arrival)."""
        i = j % CLAIM_RING
        cute.arch.mbarrier_wait(b_mbar + CF_BAR + i, (j // CLAIM_RING) % 2)
        code = Int32(ptx.lds_u32(sq + i * 4))
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(b_mbar + CE_BAR + i)
        return code

    @cute.jit
    def _tile_at(self, j, cta, n_early, grid, total, b_mbar, sq, lane):
        """The ``j``-th tile of this CTA as a code >= 0 (-1: done): its static list position (``p0 + j grid``), or in
        claim mode the ring's ``j``-th entry."""
        code = Int32(-1)
        if cutlass.const_expr(self.claim != 0):
            code = self._claim_get(b_mbar, sq, j, lane)
        else:
            p = self._p0(cta, n_early) + j * grid
            if p < total:
                code = p
        return code

    @cute.jit
    def _tile(self, code, num_slots, n_early):
        """Tile code (static position or claim code) -> (is FC2, slot, mt)."""
        if cutlass.const_expr(self.claim != 0):
            return self._decode_claim(code, num_slots)
        return self._decode(code, num_slots, n_early)

    # ------------------------------------------------------------------
    @cute.jit
    def _tma_producer(
        self,
        tma_atom_a1,
        mA1,
        tma_atom_sfa1,
        mSFA1,
        tma_atom_a2,
        mA2,
        tma_atom_sfa2,
        mSFA2,
        a_smem_layout_staged,
        sfa_smem_layout_staged,
        tiled_mma,
        cluster_layout_vmnk,
        storage,
        ring,
        ids_addr,
        num_tokens,
        cta,
        grid0,
        s_slot_expert,
        num_slots,
        grid,
        n_early,
        total,
        trace_addr,
        b_mbar,
        sq,
        cnt,
        die,
        pre,
        w2_addr,
        w2sf_addr,
    ):
        lane = cute.arch.lane_idx()
        lo = Uint32(0)
        hi = Uint32(0)
        if cutlass.const_expr(self.fastroute != 0):
            # this warp's own routing: the same slots and schedule the other
            # warps derive through shared memory
            lo, hi = self._ids_bitmap(lane, ids_addr, num_tokens)
            num_slots = ptx.popc_u32(lo) + ptx.popc_u32(hi)
            grid, total, n_early = self._schedule(num_slots, cta, grid0)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        thr_mma = tiled_mma.get_slice(0)
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        gA1 = cute.local_tile(mA1, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSFA1 = cute.local_tile(
            mSFA1, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gA2 = cute.local_tile(mA2, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSFA2 = cute.local_tile(
            mSFA2, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        tAsA, tAgA1 = cute.nvgpu.cpasync.tma_partition(
            tma_atom_a1,
            0,
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gA1), 0, 3),
        )
        tAsSFA, tAgSFA1 = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfa1,
            0,
            a_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gSFA1), 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA1 = cute.filter_zeros(tAgSFA1)
        _, tAgA2 = cute.nvgpu.cpasync.tma_partition(
            tma_atom_a2,
            0,
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gA2), 0, 3),
        )
        _, tAgSFA2 = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfa2,
            0,
            a_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gSFA2), 0, 3),
        )
        tAgSFA2 = cute.filter_zeros(tAgSFA2)

        state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_stages)
        # claim mode: this warp claims every tile of the CTA and hands it to the other warps (ring entry j)
        phase = Int32(0)
        code = Int32(-1)
        if cutlass.const_expr(self.claim != 0):
            code, phase = self._claim_next(
                cnt, phase, die, num_slots, lane, ptx.shfl_idx0_u32(pre), Int32(1)
            )
        else:
            code = self._tile_at(Int32(0), cta, n_early, grid, total, b_mbar, sq, lane)
        j = Int32(0)
        while code >= 0:
            if cutlass.const_expr(self.claim != 0):
                self._claim_put(b_mbar, sq, j, code, lane)
            is_fc2, slot, mt = self._tile(code, num_slots, n_early)
            expert = Int32(0)
            if cutlass.const_expr(self.fastroute != 0):
                expert = self._nth_expert(lo, hi, slot)
            else:
                expert = s_slot_expert[slot]
            if cutlass.const_expr(self.tailpf != 0):
                # Tail: a last-round FC2 tile (among the last tailpf of its die queue, or a steal) is
                # prefetched into L2 whole before its k-blocks enter the ring (each lane 8 KB of weights + 1 KB of scales)
                if is_fc2 != 0:
                    nq = num_slots * (FC2_MT // self.nd)
                    qi = code & CLAIM_IDX
                    if ((nq - qi) <= self.tailpf) | ((phase % 2) != 0):
                        wa = (
                            w2_addr
                            + (Int64(expert) * HIDDEN + Int64(mt) * 128) * (INTER // 2)
                            + Int64(lane) * 8192
                        )
                        _prefetch_l2(wa, 8192)
                        sa = (
                            w2sf_addr
                            + (Int64(expert) * (HIDDEN // 128) + Int64(mt)) * (128 * INTER // 16)
                            + Int64(lane) * 1024
                        )
                        _prefetch_l2(sa, 1024)
            kb = Int32(0)
            while kb < FC1_KB:
                ring.producer_acquire(state)
                if cutlass.const_expr(self.trace != 0):
                    if (kb == 0) & (lane == 0):
                        self._tile_stamp(trace_addr, cta, j, 0)
                bar = ring.producer_get_barrier(state)
                if is_fc2 != 0:
                    cute.copy(
                        tma_atom_a2,
                        tAgA2[(None, mt, kb, expert)],
                        tAsA[(None, state.index)],
                        tma_bar_ptr=bar,
                        cache_policy=Int64(L2_EVICT_FIRST),
                    )
                    cute.copy(
                        tma_atom_sfa2,
                        tAgSFA2[(None, mt, kb, expert)],
                        tAsSFA[(None, state.index)],
                        tma_bar_ptr=bar,
                        cache_policy=Int64(L2_EVICT_FIRST),
                    )
                else:
                    cute.copy(
                        tma_atom_a1,
                        tAgA1[(None, mt, kb, expert)],
                        tAsA[(None, state.index)],
                        tma_bar_ptr=bar,
                        cache_policy=Int64(L2_EVICT_FIRST),
                    )
                    cute.copy(
                        tma_atom_sfa1,
                        tAgSFA1[(None, mt, kb, expert)],
                        tAsSFA[(None, state.index)],
                        tma_bar_ptr=bar,
                        cache_policy=Int64(L2_EVICT_FIRST),
                    )
                state.advance()
                kb = kb + 1
            j = j + 1
            if cutlass.const_expr(self.claim != 0):
                code, phase = self._claim_next(
                    cnt, phase, die, num_slots, lane, Uint32(0), Int32(0)
                )
            else:
                code = self._tile_at(j, cta, n_early, grid, total, b_mbar, sq, lane)
        if cutlass.const_expr(self.claim != 0):
            self._claim_put(b_mbar, sq, j, Int32(-1), lane)  # the end of this CTA's tiles
            if cutlass.const_expr(self.ps_base != 0):
                if lane == 0:
                    ptx.st_u64(trace_addr + (Int64(cta) * TRACE_WORDS + TR_TILES) * 8, Int64(j))
        ring.producer_tail(state)

    # ------------------------------------------------------------------
    def _s2t_partition(self, sSF, tSF):
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(self.cta_group), cutlass.Float8E4M3FN
        )
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_compact_s2t_)
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t

    @cute.jit
    def _mma_issuer(
        self,
        tiled_mma,
        tiled_mma2,
        storage,
        ring,
        acc_pipe,
        b_mbar,
        a_smem_layout_staged,
        sfa_smem_layout_staged,
        b_smem_layout_staged,
        sfb_smem_layout_staged,
        sfb_smem_layout_std,
        cta,
        grid,
        num_slots,
        n_early,
        total,
        trace_addr,
        sq,
    ):
        lane = cute.arch.lane_idx()
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding
        )
        tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
        sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + TMEM_SFA_COL, dtype=cutlass.Float8E4M3FN)
        tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
        sfb_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + TMEM_SFB_COL, dtype=cutlass.Float8E4M3FN)
        tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            cute.slice_(sfb_smem_layout_std, (None, None, None, 0)),
        )
        tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
        copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self._s2t_partition(sSFA, tCtSFA)
        copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self._s2t_partition(sSFB, tCtSFB)
        # FC2 at K = 128 (fc2k 128): the SM107 instruction's views of the same shared-memory stages and TMEM columns.
        # Its operand smem layouts are the K = 64 ones regrouped (one K = 128 phase = two K = 64 phases, same 128-byte
        # swizzle), and its scale-factor TMEM layout puts phase j's eight scales where the K = 64 layout puts phases 2 j
        # and 2 j + 1, so the K = 64 shared-memory -> TMEM scale copies above serve both instructions.
        tCrA2 = tCrA
        tCrB2 = tCrB
        tCtSFA2 = tCtSFA
        tCtSFB2 = tCtSFB
        if cutlass.const_expr(self.fc2k == 128):
            a2 = sm100_utils.make_smem_layout_a(
                tiled_mma2, self.mma_tiler, cutlass.Float4E2M1FN, self.num_stages
            )
            b2 = sm100_utils.make_smem_layout_b(
                tiled_mma2, self.mma_tiler, cutlass.Float4E2M1FN, self.b_stages
            )
            sA2 = storage.sA.get_tensor(a2.outer, swizzle=a2.inner)
            sB2 = storage.sB.get_tensor(b2.outer, swizzle=b2.inner)
            tCrA2 = tiled_mma2.make_fragment_A(sA2)
            tCrB2 = tiled_mma2.make_fragment_B(sB2)
            sfa2 = blockscaled_utils.make_smem_layout_sfa(
                tiled_mma2, self.mma_tiler, self.sf_vec_size, self.num_stages
            )
            sfb2 = blockscaled_utils.make_smem_layout_sfb(
                tiled_mma2, self.mma_tiler, self.sf_vec_size, self.b_stages
            )
            tCtSFA2 = cute.make_tensor(
                sfa_tmem_ptr,
                blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma2,
                    self.mma_tiler,
                    self.sf_vec_size,
                    cute.slice_(sfa2, (None, None, None, 0)),
                ),
            )
            tCtSFB2 = cute.make_tensor(
                sfb_tmem_ptr,
                blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma2,
                    self.mma_tiler,
                    self.sf_vec_size,
                    cute.slice_(sfb2, (None, None, None, 0)),
                ),
            )
        num_kphases2 = cute.size(tCrA2, mode=[2])

        ring_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_stages
        )
        acc_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.acc_stages
        )
        num_kphases = cute.size(tCrA, mode=[2])

        if cutlass.const_expr(self.trace >= 2):
            # timeline: the first weight stage landed, whatever the activations do
            if self._p0(cta, n_early) < total:
                ring.consumer_wait(ring_state)
                if lane == 0:
                    self._stamp(trace_addr, cta, TR_W0)
        # the activation operand (FC1 B) is in shared memory
        if cutlass.const_expr(self.rows == 0):
            cute.arch.mbarrier_wait(b_mbar + X_BAR, 0)
        j2 = Int32(0)  # FC2 tiles of this CTA so far
        jx = Int32(0)  # rows mode: FC1 tiles of this CTA so far (activation k-block barrier phase)
        j = Int32(0)  # tiles of this CTA so far
        code = self._tile_at(j, cta, n_early, grid, total, b_mbar, sq, lane)
        while code >= 0:
            is_fc2, slot, mt = self._tile(code, num_slots, n_early)
            buf = j2 % self.img_bufs
            use_phase = (j2 // self.img_bufs) % 2
            b0 = Int32(X_STAGE0)
            if is_fc2 != 0:
                b0 = Int32(self.img_stage0) + buf * FC2_KB
            acc_pipe.producer_acquire(acc_state)
            tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            kb = Int32(0)
            while kb < FC1_KB:
                if is_fc2 != 0:
                    # this k-block's intermediate columns have landed
                    cute.arch.mbarrier_wait(b_mbar + IMG_FULL_BAR + buf * FC2_KB + kb, use_phase)
                if cutlass.const_expr(self.rows != 0):
                    if is_fc2 == 0:
                        # rows mode: this FC1 tile's slot activations (k-block kb) have landed
                        cute.arch.mbarrier_wait(b_mbar + XF_BAR + kb, jx % 2)
                        ptx.fence_proxy_async_shared()
                ring.consumer_wait(ring_state)
                if cutlass.const_expr(self.trace != 0):
                    if (kb == 0) & (lane == 0):
                        self._tile_stamp(trace_addr, cta, j, 1)
                if cutlass.const_expr(self.fc2k == 128):
                    # FC1: SM100-family K = 64 instructions; FC2: SM107 K = 128 instructions (the served sm107a FC2's);
                    # the accumulate flag is set per instruction (no state carried out of the branches)
                    cute.copy(
                        copy_s2t_sfa,
                        tCsSFA_s2t[(None, None, None, None, ring_state.index)],
                        tCtSFA_s2t,
                    )
                    cute.copy(
                        copy_s2t_sfb, tCsSFB_s2t[(None, None, None, None, b0 + kb)], tCtSFB_s2t
                    )
                    if is_fc2 != 0:
                        for kp in cutlass.range_constexpr(num_kphases2):
                            if cutlass.const_expr(kp == 0):
                                tiled_mma2.set(tcgen05.Field.ACCUMULATE, kb != 0)
                            else:
                                tiled_mma2.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(
                                tiled_mma2,
                                tCtAcc,
                                [
                                    tCrA2[(None, None, kp, ring_state.index)],
                                    tCtSFA2[(None, None, kp)],
                                ],
                                [tCrB2[(None, None, kp, b0 + kb)], tCtSFB2[(None, None, kp)]],
                                tCtAcc,
                            )
                    else:
                        for kp in cutlass.range_constexpr(num_kphases):
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                            if cutlass.const_expr(kp == 0):
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
                            else:
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[(None, None, kp, ring_state.index)],
                                tCrB[(None, None, kp, b0 + kb)],
                                tCtAcc,
                            )
                else:
                    cute.copy(
                        copy_s2t_sfa,
                        tCsSFA_s2t[(None, None, None, None, ring_state.index)],
                        tCtSFA_s2t,
                    )
                    cute.copy(
                        copy_s2t_sfb, tCsSFB_s2t[(None, None, None, None, b0 + kb)], tCtSFB_s2t
                    )
                    for kp in cutlass.range_constexpr(num_kphases):
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                        cute.gemm(
                            tiled_mma,
                            tCtAcc,
                            tCrA[(None, None, kp, ring_state.index)],
                            tCrB[(None, None, kp, b0 + kb)],
                            tCtAcc,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                if cutlass.const_expr(self.rows != 0):
                    if is_fc2 == 0:
                        # the activation stage kb is free once these MMAs completed
                        with cute.arch.elect_one():
                            tcgen05.commit(b_mbar + XE_BAR + kb)
                ring.consumer_release(ring_state)
                ring_state.advance()
                kb = kb + 1
            if cutlass.const_expr(self.trace != 0):
                if lane == 0:
                    self._tile_stamp(trace_addr, cta, j, 2)
            if is_fc2 != 0:
                # the image buffer is free once these MMAs have completed
                with cute.arch.elect_one():
                    tcgen05.commit(b_mbar + IMG_EMPTY_BAR + buf)
                j2 = j2 + 1
            else:
                jx = jx + 1
            acc_pipe.producer_commit(acc_state)
            acc_state.advance()
            j = j + 1
            code = self._tile_at(j, cta, n_early, grid, total, b_mbar, sq, lane)
        acc_pipe.producer_tail(acc_state)

    # ------------------------------------------------------------------
    @cute.jit
    def _load_x(self, q, x_addr, xsf_addr, num_tokens, storage, b_mbar):
        """Warps 6-7: the activation rows into the FC1 B stages and compact SFB.

        B stage ``kb`` holds row ``n``'s FP4 bytes ``[128 kb, 128 kb + 128)`` at
        ``kb * 1024 + n * 128``, 16-byte chunk ``c`` at ``(c ^ n) * 16`` (the
        128-byte swizzle of the MMA descriptor). Scale word ``j`` (64-K chunk)
        of row ``n`` goes to ``j * 128 + n * 16``. Rows at or beyond
        ``num_tokens`` get zero codes and zero scales.
        """
        sb = Int32(storage.sB.data_ptr().toint())
        ssfb = Int32(storage.sSFB.data_ptr().toint())
        # Every load goes out before the first store (rows past the last token
        # load a valid row and store zeros), so the operand lands in about one
        # L2 round trip instead of one per load.
        last = num_tokens - 1
        codes = []
        for i in cutlass.range_constexpr(X_ROW_BYTES * self.ntok // 16 // 64):
            c = q + 64 * i
            n = c // (X_ROW_BYTES // 16)
            cc = c - n * (X_ROW_BYTES // 16)
            nn = n
            if n > last:
                nn = last
            codes.append(ptx.ld_v4_u32(x_addr + nn * X_ROW_BYTES + cc * 16))
        scales = []
        for i in cutlass.range_constexpr(X_SF_ROW_BYTES * self.ntok // 4 // 64):
            w = q + 64 * i
            n = w // (X_SF_ROW_BYTES // 4)
            j = w - n * (X_SF_ROW_BYTES // 4)
            nn = n
            if n > last:
                nn = last
            scales.append(ptx.ld_u32(xsf_addr + nn * X_SF_ROW_BYTES + j * 4))
        for i in cutlass.range_constexpr(X_ROW_BYTES * self.ntok // 16 // 64):
            c = q + 64 * i
            n = c // (X_ROW_BYTES // 16)
            cc = c - n * (X_ROW_BYTES // 16)
            kb = cc // 8
            c16 = cc - kb * 8
            d = codes[i]
            d0 = d[0]
            d1 = d[1]
            d2 = d[2]
            d3 = d[3]
            if n > last:
                d0 = Uint32(0)
                d1 = Uint32(0)
                d2 = Uint32(0)
                d3 = Uint32(0)
            ptx.sts_v4_u32(
                sb + (X_STAGE0 + kb) * self.g.b_stage_bytes + n * 128 + ((c16 ^ self._sw(n)) * 16),
                d0,
                d1,
                d2,
                d3,
            )
        for i in cutlass.range_constexpr(X_SF_ROW_BYTES * self.ntok // 4 // 64):
            w = q + 64 * i
            n = w // (X_SF_ROW_BYTES // 4)
            j = w - n * (X_SF_ROW_BYTES // 4)
            v = scales[i]
            if n > last:
                v = Uint32(0)
            ptx.sts_u32(ssfb + X_STAGE0 * self.g.sfb_stage + j * self.g.sfb_chunk + n * 16, v)
        ptx.fence_proxy_async_shared()
        ptx.bar_sync(BAR_X, 64)
        if q == 0:
            cute.arch.mbarrier_arrive(b_mbar + X_BAR)

    # ------------------------------------------------------------------
    @cute.jit
    def _load_x_rows(
        self,
        q,
        x_addr,
        xsf_addr,
        storage,
        b_mbar,
        s_slot_mask,
        s_slot_k,
        cta,
        grid,
        num_slots,
        n_early,
        total,
        sq,
    ):
        """EXPERT_FIXED rows mode, warps 6-7: each FC1 tile's slot activations, k-block by k-block, into the single
        FC1 B buffer (stages X_STAGE0 ..) with cp.async (row n >= the slot's rows: zero fill), as soon as the previous
        FC1 tile's MMAs released that k-block (XE_BAR); completion arrives on XF_BAR (64 noinc arrivals). Thread q
        moves row q // 8 (+ 8 r, r < ntok / 8)'s 16-byte chunk q % 8 of the k-block, and threads 0 .. 4 ntok - 1 one
        scale word (row q // 4, word q % 4). Returns this CTA's FC1 tile count (the XE_BAR phase of its last tile) and,
        in claim mode, the ring entry and code of the CTA's first tile that is not FC1 (FC1 tiles come first)."""
        jx = Int32(0)
        j = Int32(0)
        code = Int32(-2)
        if cutlass.const_expr(self.claim != 0):
            lane = q % 32
            code = self._claim_get(b_mbar, sq, j, lane)
            while (code >= 0) & (((code >> CLAIM_KIND) & 1) == 0):
                is_fc2, slot, mt = self._decode_claim(code, num_slots)
                self._load_x_rows_tile(
                    q, x_addr, xsf_addr, storage, b_mbar, s_slot_mask, s_slot_k, slot, jx
                )
                jx = jx + 1
                j = j + 1
                code = self._claim_get(b_mbar, sq, j, lane)
        else:
            p = self._p0(cta, n_early)
            while p < total:
                is_fc2, slot, mt = self._decode(p, num_slots, n_early)
                if is_fc2 == 0:
                    self._load_x_rows_tile(
                        q, x_addr, xsf_addr, storage, b_mbar, s_slot_mask, s_slot_k, slot, jx
                    )
                    jx = jx + 1
                p = p + grid
        return jx, j, code

    @cute.jit
    def _load_x_rows_tile(
        self, q, x_addr, xsf_addr, storage, b_mbar, s_slot_mask, s_slot_k, slot, jx
    ):
        """One FC1 tile (slot ``slot``, the CTA's ``jx``-th FC1 tile) of ``_load_x_rows``."""
        sb = Int32(storage.sB.data_ptr().toint())
        ssfb = Int32(storage.sSFB.data_ptr().toint())
        nrep = self.ntok // 8
        n = q // 8
        c16 = q - n * 8
        n2 = q // 4
        jj = q - n2 * 4
        dst_c = sb + X_STAGE0 * self.g.b_stage_bytes + n * 128 + ((c16 ^ self._sw(n)) * 16)
        dst_s = ssfb + X_STAGE0 * self.g.sfb_stage + jj * self.g.sfb_chunk + n2 * 16
        msk = s_slot_mask[slot]
        base_k = slot * self.ntok
        ok_c = []
        src_c = []
        for r in cutlass.range_constexpr(nrep):
            ok = Int32(0)
            tok = s_slot_k[base_k]
            if ((msk >> Uint32(n + 8 * r)) & Uint32(1)) != Uint32(0):
                ok = Int32(16)
                tok = s_slot_k[base_k + n + 8 * r]
            ok_c.append(ok)
            src_c.append(x_addr + Int64(tok) * X_ROW_BYTES + c16 * 16)
        ok_s = Int32(0)
        tok_s = s_slot_k[base_k]
        if n2 < self.ntok:
            if ((msk >> Uint32(n2)) & Uint32(1)) != Uint32(0):
                ok_s = Int32(4)
                tok_s = s_slot_k[base_k + n2]
        src_s = xsf_addr + Int64(tok_s) * X_SF_ROW_BYTES + jj * 4
        for kb in cutlass.range_constexpr(FC1_KB):
            if jx > 0:
                cute.arch.mbarrier_wait(b_mbar + XE_BAR + kb, (jx - 1) % 2)
            for r in cutlass.range_constexpr(nrep):
                ptx.cp_async_16(
                    dst_c + kb * self.g.b_stage_bytes + r * 1024, src_c[r] + kb * 128, ok_c[r]
                )
            if cutlass.const_expr(4 * self.ntok < 64):
                if q < 4 * self.ntok:
                    ptx.cp_async_4(dst_s + kb * self.g.sfb_stage, src_s + kb * 16, ok_s)
            else:
                ptx.cp_async_4(dst_s + kb * self.g.sfb_stage, src_s + kb * 16, ok_s)
            ptx.cp_async_mbar_arrive_noinc(Int32((b_mbar + XF_BAR + kb).toint()))

    # ------------------------------------------------------------------
    @cute.jit
    def _fetch_images(
        self,
        half,
        lane,
        storage,
        b_mbar,
        flag_addr,
        img_addr,
        epoch,
        cta,
        grid,
        num_slots,
        n_early,
        total,
        trace_addr,
        sq,
        j0,
        c0,
    ):
        """Warps 6-7: the FC2 operand of each of this CTA's FC2 tiles, k-block by k-block.

        Warp ``half`` serves k-blocks ``8 half .. 8 half + 7``; lane ``l``
        acquires the flag of FC1 tile ``32 half + l`` of the slot (k-block
        ``kb`` reads the intermediate columns of FC1 tiles ``4 kb .. 4 kb + 3``).
        The warp polls in lockstep: every round each lane whose flag is not
        yet seen issues one ``ld.acquire``, a ballot tells which k-blocks
        have all four flags, and for each new one lane ``kb % 8`` bulk-copies
        the k-block's B stage and compact SFB stage from the slot's image into
        buffer ``j % 2``, completing on that (buffer, k-block) mbarrier. So a
        k-block is requested as soon as its own producers have published,
        independent of the others. A buffer is refilled only after the MMAs
        of its previous tile have completed.
        """
        sb = Int32(storage.sB.data_ptr().toint())
        ssfb = Int32(storage.sSFB.data_ptr().toint())
        full0 = Int32((b_mbar + IMG_FULL_BAR).toint())
        kb_base = half * (FC2_KB // 2)
        j2 = Int32(0)
        # the CTA's tiles from its j0-th on (claim mode: ring entry j0, code c0 if already read; -2: not read yet)
        j = j0
        code = c0
        if code == -2:
            code = self._tile_at(j, cta, n_early, grid, total, b_mbar, sq, lane)
        while code >= 0:
            is_fc2, slot, mt = self._tile(code, num_slots, n_early)
            if is_fc2 != 0:
                buf = j2 % self.img_bufs
                use = j2 // self.img_bufs
                if use > 0:
                    cute.arch.mbarrier_wait(b_mbar + IMG_EMPTY_BAR + buf, (use - 1) % 2)
                if cutlass.const_expr(self.delay & DELAY_CONSUMER):
                    self._delay_spin(DELAY_CONSUMER * 53, cta)
                fa = flag_addr + (slot * FC1_MT + 4 * kb_base + lane) * 4
                seen = Int32(0)
                issued = Uint32(0)
                if cutlass.const_expr(
                    self.spin_ns > 0
                ):  # bounded wait (ops/spin_timeout.py); off: no code
                    t_spin_flags = ptx.globaltimer_u64()
                while issued != Uint32(0xFF):
                    if cutlass.const_expr(self.spin_ns > 0):
                        ptx.trap_if_late(t_spin_flags, self.spin_ns)
                    if seen == 0:
                        if ptx.ld_acquire_gpu_u32(fa) == epoch:
                            seen = Int32(1)
                    votes = ptx.ballot_u32(seen)
                    # bit 4 j of `quad` is set when flags 4 j .. 4 j + 3 are all seen
                    quad = (
                        votes & (votes >> Uint32(1)) & (votes >> Uint32(2)) & (votes >> Uint32(3))
                    )
                    done = Uint32(0)
                    for j in cutlass.range_constexpr(FC2_KB // 2):
                        done = done | (((quad >> Uint32(4 * j)) & Uint32(1)) << Uint32(j))
                    new = done & (issued ^ Uint32(0xFFFFFFFF))
                    # the lanes' acquires happen-before the issuing lane's copy
                    cute.arch.sync_warp()
                    if lane < FC2_KB // 2:
                        if ((new >> Uint32(lane)) & Uint32(1)) != Uint32(0):
                            kb = kb_base + lane
                            # the image was written by generic stores of other
                            # CTAs; the bulk copy reads it through the async proxy
                            ptx.fence_proxy_async_global()
                            bar = full0 + (buf * FC2_KB + kb) * 8
                            ptx.mbar_arrive_expect_tx(bar, Int32(self.g.img_kb_tx))
                            stage = self.img_stage0 + buf * FC2_KB + kb
                            src = img_addr + Int64(slot) * self.g.img_bytes
                            ptx.bulk_g2s(
                                sb + stage * self.g.b_stage_bytes,
                                src + kb * self.g.b_stage_bytes,
                                Int32(self.g.b_stage_bytes),
                                bar,
                            )
                            ptx.bulk_g2s(
                                ssfb + stage * self.g.sfb_stage,
                                src + self.g.img_b_bytes + kb * self.g.sfb_stage,
                                Int32(self.g.sfb_stage),
                                bar,
                            )
                    issued = issued | new
                if cutlass.const_expr(self.trace != 0):
                    if (lane == 0) & (j2 < TR_MAX_TILES):
                        if half == 0:
                            self._stamp(trace_addr, cta, TR_FETCH0 + j2)
                        else:
                            self._stamp(trace_addr, cta, TR_FETCH1 + j2)
                j2 = j2 + 1
            j = j + 1
            code = self._tile_at(j, cta, n_early, grid, total, b_mbar, sq, lane)

    # ------------------------------------------------------------------
    @cute.jit
    def _fetch_tagged(
        self,
        half,
        lane,
        storage,
        b_mbar,
        img_addr,
        epoch,
        cta,
        grid,
        num_slots,
        n_early,
        total,
        trace_addr,
        sq,
        j0,
        c0,
    ):
        """Warps 6-7, tagged hand-off: the FC2 operand of each FC2 tile, k-block by k-block.

        Warp ``half`` serves k-blocks ``8 half .. 8 half + 7`` in two passes of
        four. A k-block is the 4 x 72 tagged words of FC1 tiles
        ``4 kb .. 4 kb + 3``; lane ``l`` reads words ``l + 32 i`` (``i < 9``)
        with ``ld.relaxed.gpu`` 64-bit loads (single-copy atomic, so a word
        whose tag is this launch's epoch carries this launch's payload). Each
        polling round reloads the pass's undelivered k-blocks; a k-block whose
        288 words all carry the epoch (warp ballot) is unpacked into the
        swizzled B stage and the compact SFB stage of buffer ``j % 2`` with
        shared stores, made visible to the tensor core
        (``fence.proxy.async.shared::cta``, warp barrier) and released to the
        MMA warp with one arrive on its (buffer, k-block) mbarrier.
        """
        sb = Int32(storage.sB.data_ptr().toint())
        ssfb = Int32(storage.sSFB.data_ptr().toint())
        # this lane's 9 words of a k-block: source offset and destination
        src_off = []
        dst_off = []
        is_sf = []
        for i in cutlass.range_constexpr(self.g.tag_lane_words):
            gw = lane + 32 * i
            t4 = gw // self.g.tag_tile_words
            w = gw - t4 * self.g.tag_tile_words
            r = w // 8
            wr = w - r * 8
            c16 = 2 * t4 + wr // 4
            off_b = r * 128 + ((c16 ^ self._sw(r)) * 16) + (wr % 4) * 4
            off_s = t4 * self.g.sfb_chunk + (w - self.g.tag_code_words) * 16
            sf = Int32(0)
            off = off_b
            if w >= self.g.tag_code_words:
                sf = Int32(1)
                off = off_s
            src_off.append(gw * 8)
            dst_off.append(off)
            is_sf.append(sf)
        j2 = Int32(0)
        # the CTA's tiles from its j0-th on (claim mode: ring entry j0, code c0 if already read; -2: not read yet)
        j = j0
        code = c0
        if code == -2:
            code = self._tile_at(j, cta, n_early, grid, total, b_mbar, sq, lane)
        while code >= 0:
            is_fc2, slot, mt = self._tile(code, num_slots, n_early)
            if is_fc2 != 0:
                buf = j2 % self.img_bufs
                use = j2 // self.img_bufs
                if use > 0:
                    cute.arch.mbarrier_wait(b_mbar + IMG_EMPTY_BAR + buf, (use - 1) % 2)
                if cutlass.const_expr(self.delay & DELAY_CONSUMER):
                    self._delay_spin(DELAY_CONSUMER * 53, cta)
                slot_base = img_addr + Int64(slot) * self.g.tag_slot_bytes
                for ps in cutlass.range_constexpr(FC2_KB // 2 // TAG_PASS_KB):
                    kb0 = half * (FC2_KB // 2) + ps * TAG_PASS_KB
                    delivered = Int32(0)
                    if cutlass.const_expr(
                        self.spin_ns > 0
                    ):  # bounded wait (ops/spin_timeout.py); off: no code
                        t_spin_tags = ptx.globaltimer_u64()
                    while delivered != Int32((1 << TAG_PASS_KB) - 1):
                        if cutlass.const_expr(self.spin_ns > 0):
                            ptx.trap_if_late(t_spin_tags, self.spin_ns)
                        payload = []
                        valid = []
                        for q in cutlass.range_constexpr(TAG_PASS_KB):
                            src = slot_base + Int64((kb0 + q) * self.g.tag_kb_bytes)
                            ok = Int32(1)
                            pl = []
                            for i in cutlass.range_constexpr(self.g.tag_lane_words):
                                lo, hi = ptx.ld_relaxed_gpu_u64_pair(src + Int64(src_off[i]))
                                pl.append(lo)
                                if hi != epoch:
                                    ok = Int32(0)
                            payload.append(pl)
                            valid.append(ok)
                        for q in cutlass.range_constexpr(TAG_PASS_KB):
                            if ((delivered >> q) & 1) == 0:
                                if ptx.ballot_u32(valid[q]) == Uint32(0xFFFFFFFF):
                                    stage = self.img_stage0 + buf * FC2_KB + kb0 + q
                                    for i in cutlass.range_constexpr(self.g.tag_lane_words):
                                        if is_sf[i] != 0:
                                            ptx.sts_u32(
                                                ssfb + stage * self.g.sfb_stage + dst_off[i],
                                                payload[q][i],
                                            )
                                        else:
                                            ptx.sts_u32(
                                                sb + stage * self.g.b_stage_bytes + dst_off[i],
                                                payload[q][i],
                                            )
                                    ptx.fence_proxy_async_shared()
                                    cute.arch.sync_warp()
                                    if lane == 0:
                                        cute.arch.mbarrier_arrive(
                                            b_mbar + IMG_FULL_BAR + buf * FC2_KB + kb0 + q
                                        )
                                    delivered = delivered | (1 << q)
                if cutlass.const_expr(self.trace != 0):
                    if (lane == 0) & (j2 < TR_MAX_TILES):
                        if half == 0:
                            self._stamp(trace_addr, cta, TR_FETCH0 + j2)
                        else:
                            self._stamp(trace_addr, cta, TR_FETCH1 + j2)
                j2 = j2 + 1
            j = j + 1
            code = self._tile_at(j, cta, n_early, grid, total, b_mbar, sq, lane)

    # ------------------------------------------------------------------
    @cute.jit
    def _epilogue(
        self,
        tiled_mma,
        tidx,
        warp_idx,
        lane,
        storage,
        acc_pipe,
        s_slot_expert,
        s_slot_mask,
        s_slot_k,
        num_tokens,
        scale_c_addr,
        alpha1_addr,
        alpha2_addr,
        rows_addr,
        flag_addr,
        img_addr,
        epoch,
        cta,
        grid,
        num_slots,
        n_early,
        total,
        trace_addr,
        sx_mc,
        sx_e2p,
        sx_rank,
        b_mbar,
        sq,
        rxe,
    ):
        hst = Int32(storage.hstage.data_ptr().toint())
        # per-slot scalars, loaded once per launch, long before the first
        # accumulator is ready: [alpha1 | scale_c | alpha2] x self.ms
        s_scal = storage.slot_scalars.get_tensor(cute.make_layout(3 * self.ms))
        if tidx < num_slots:
            e_t = s_slot_expert[tidx]
            s_scal[tidx] = ptx.ld_nc_f32(alpha1_addr + e_t * 4)
            s_scal[self.ms + tidx] = ptx.ld_nc_f32(scale_c_addr + e_t * 4)
            s_scal[2 * self.ms + tidx] = ptx.ld_nc_f32(alpha2_addr + e_t * 4)
        if cutlass.const_expr(self.ms > 32 * EPI_WARPS):
            # (H1) slot tables above 128 tiles: the epilogue threads take slots 128.. too
            s2 = tidx + 32 * EPI_WARPS
            if s2 < num_slots:
                e_2 = s_slot_expert[s2]
                s_scal[s2] = ptx.ld_nc_f32(alpha1_addr + e_2 * 4)
                s_scal[self.ms + s2] = ptx.ld_nc_f32(scale_c_addr + e_2 * 4)
                s_scal[2 * self.ms + s2] = ptx.ld_nc_f32(alpha2_addr + e_2 * 4)
        ptx.bar_sync(BAR_EPI, 32 * EPI_WARPS)
        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
        tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
        lane_off = (warp_idx * 32) << 16
        acc_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.acc_stages
        )
        v = cute.make_rmem_tensor((self.ntok,), Float32)
        # FC2: physical row 32 w + lane of a tile holds hidden index
        # 32 w + 4 (lane % 8) + lane // 8 (TRTLLM-gen's 32-row shuffle).
        hid_in_tile = warp_idx * 32 + (lane % 8) * 4 + lane // 8
        nst = Int32(0)
        j = Int32(0)  # tiles of this CTA so far
        code = self._tile_at(j, cta, n_early, grid, total, b_mbar, sq, lane)
        while code >= 0:
            is_fc2, slot, mt = self._tile(code, num_slots, n_early)
            mask = s_slot_mask[slot]
            dst_t = Int32(0)
            dst_k = Int32(TOP_K)
            if cutlass.const_expr(self.stream != 0):
                if is_fc2 != 0:
                    # (token, selection) of the row this lane will store (row lane // 4 of the slot), looked up in
                    # the row map before the accumulator wait so the loads are in flight under the tile's MMAs
                    dst_t, dst_k = self._stream_dst(
                        slot, lane, warp_idx, s_slot_k, sx_e2p, num_tokens
                    )
            acc_pipe.consumer_wait(acc_state)
            if cutlass.const_expr(self.trace != 0):
                if (tidx == 0) & (is_fc2 == 0):
                    jt = j
                    if jt < TR_MAX_TILES:
                        self._stamp(trace_addr, cta, TR_EPI0 + 3 * jt)
            taddr = (
                Int32(tCtAcc_base[(None, None, None, acc_state.index)].iterator.toint()) + lane_off
            )
            if cutlass.const_expr(self.ntok == NTOK):
                vals = ptx.tmem_ld_32x32b_x8(taddr)
            else:
                vals = ptx.tmem_ld_32x32b_xn(taddr, self.ntok)
            for n in cutlass.range_constexpr(self.ntok):
                v[n] = vals[n]
            cute.arch.fence_view_async_tmem_load()
            with cute.arch.elect_one():
                acc_pipe.consumer_release(acc_state)
            acc_state.advance()
            if is_fc2 != 0:
                # TRTLLM-gen's FC2 epilogue: FMUL2 (IEEE) then cvt.rn.satfinite.bf16
                a2 = s_scal[2 * self.ms + slot]
                col = mt * 128 + hid_in_tile
                if cutlass.const_expr(self.stream != 0 and self.sbatch != 0):
                    nst = self._stream_stage(
                        v,
                        a2,
                        mask,
                        mt,
                        warp_idx,
                        lane,
                        tidx,
                        storage,
                        nst,
                        dst_t,
                        dst_k,
                        sx_mc,
                        sx_rank,
                        rxe,
                    )
                elif cutlass.const_expr(self.stream != 0):
                    self._stream_tile(
                        v,
                        a2,
                        mask,
                        slot,
                        mt,
                        warp_idx,
                        lane,
                        storage,
                        s_slot_k,
                        sx_mc,
                        sx_e2p,
                        sx_rank,
                        rxe,
                        dst_t,
                        dst_k,
                    )
                else:
                    for n in cutlass.range_constexpr(self.ntok):
                        if ((mask >> Uint32(n)) & Uint32(1)) != Uint32(0):
                            row = n * TOP_K + s_slot_k[slot * self.ntok + n]
                            if cutlass.const_expr(self.rows != 0):
                                row = slot * self.ntok + n
                            ptx.st_u16(
                                rows_addr + (Int64(row) * HIDDEN + col) * 2,
                                ptx.bf16_bits(ptx.mul_rn(v[n], a2)),
                            )
            else:
                s_gate = s_scal[slot]
                s_c = s_scal[self.ms + slot]
                ntk = num_tokens
                if cutlass.const_expr(self.rows != 0):
                    ntk = Int32(self.ntok)
                self._swiglu_quant_to_stage(v, warp_idx, lane, mask, s_gate, s_c, ntk, hst)
                ptx.bar_sync(BAR_EPI, 32 * EPI_WARPS)
                if cutlass.const_expr(self.trace != 0):
                    if tidx == 0:
                        jt = j
                        if jt < TR_MAX_TILES:
                            self._stamp(trace_addr, cta, TR_EPI0 + 3 * jt + 1)
                if cutlass.const_expr(self.delay & DELAY_PRODUCER):
                    self._delay_spin(DELAY_PRODUCER * 53, cta)
                if cutlass.const_expr(self.handoff != 0):
                    # tagged words: a reader takes a word exactly when its tag
                    # is this launch's epoch, so there is no flag and no fence
                    if cutlass.const_expr(self.g.tag_tile_words <= 32 * EPI_WARPS):
                        if tidx < self.g.tag_tile_words:
                            word = ptx.lds_u32(hst + tidx * 4)
                            ptx.st_relaxed_gpu_u64_pair(
                                img_addr
                                + Int64(slot) * self.g.tag_slot_bytes
                                + Int64(mt * self.g.tag_tile_bytes + tidx * 8),
                                word,
                                epoch,
                            )
                    else:
                        for part in cutlass.range_constexpr(
                            (self.g.tag_tile_words + 32 * EPI_WARPS - 1) // (32 * EPI_WARPS)
                        ):
                            wi = tidx + part * 32 * EPI_WARPS
                            if wi < self.g.tag_tile_words:
                                word = ptx.lds_u32(hst + wi * 4)
                                ptx.st_relaxed_gpu_u64_pair(
                                    img_addr
                                    + Int64(slot) * self.g.tag_slot_bytes
                                    + Int64(mt * self.g.tag_tile_bytes + wi * 8),
                                    word,
                                    epoch,
                                )
                    # the staging buffer is free for the next tile
                    ptx.bar_sync(BAR_EPI, 32 * EPI_WARPS)
                    if cutlass.const_expr(self.trace != 0):
                        if tidx == 0:
                            jt = j
                            if jt < TR_MAX_TILES:
                                self._stamp(trace_addr, cta, TR_EPI0 + 3 * jt + 2)
                else:
                    img = img_addr + Int64(slot) * self.g.img_bytes
                    kb = mt // 4
                    if tidx < 2 * self.ntok:
                        # 16-byte chunk c16 = 2 (mt % 4) + half of row r, swizzled as in sB
                        r = tidx // 2
                        half = tidx - r * 2
                        c16 = 2 * (mt - kb * 4) + half
                        d = ptx.lds_v4_u32(hst + r * 32 + half * 16)
                        ptx.st_v4_u32(
                            img + kb * self.g.b_stage_bytes + r * 128 + ((c16 ^ self._sw(r)) * 16),
                            d[0],
                            d[1],
                            d[2],
                            d[3],
                        )
                        ptx.fence_proxy_async_global()
                    if (tidx >= 2 * self.ntok) & (tidx < 3 * self.ntok):
                        # the tile's four scale bytes of row r: compact SFB chunk mt
                        r = tidx - 2 * self.ntok
                        w1 = ptx.lds_u32(hst + self.g.hstage_sf + r * 4)
                        ptx.st_u32(img + self.g.img_b_bytes + mt * self.g.sfb_chunk + r * 16, w1)
                        ptx.fence_proxy_async_global()
                    # all image stores (and staging reads) precede the flag; the
                    # staging buffer is free for the next tile after this barrier
                    ptx.bar_sync(BAR_EPI, 32 * EPI_WARPS)
                    if tidx == 0:
                        if cutlass.const_expr(self.trace != 0):
                            jt = j
                            if jt < TR_MAX_TILES:
                                self._stamp(trace_addr, cta, TR_EPI0 + 3 * jt + 2)
                        if cutlass.const_expr(self.publish == 0):
                            ptx.fence_acq_rel_gpu()
                            ptx.st_relaxed_gpu_u32(flag_addr + (slot * FC1_MT + mt) * 4, epoch)
                        else:
                            ptx.st_release_gpu_u32(flag_addr + (slot * FC1_MT + mt) * 4, epoch)
            if cutlass.const_expr(self.trace != 0):
                if tidx == 0:
                    self._tile_stamp(trace_addr, cta, j, 3)
            j = j + 1
            code = self._tile_at(j, cta, n_early, grid, total, b_mbar, sq, lane)
        if cutlass.const_expr(self.stream != 0 and self.sbatch != 0):
            if nst > 0:
                ptx.bar_sync(BAR_EPI, 32 * EPI_WARPS)
                self._stream_flush(nst, tidx, storage, sx_mc, sx_rank, rxe)

    # ------------------------------------------------------------------
    # S1 streamed finalize (``stream`` builds)
    # ------------------------------------------------------------------
    def _stage_base(self, storage):
        """(sbatch) The FC2 staging area's shared address: ``pstage`` with xshare (the activation stages hold the FC2
        operand image there), else the activation stages (idle once the CTA's FC1 tiles are done). Plain Python: the
        choice is a build constant."""
        if self.own_stage:
            return Int32(storage.pstage.data_ptr().toint())
        return Int32(storage.sB.data_ptr().toint())

    @cute.jit
    def _stream_dst(self, slot, lane, warp_idx, s_slot_k, e2p, num_tokens):
        """(token, selection) of row ``lane // 4`` of ``slot`` (16-row tiles: row ``lane // 4 + 8 (warp_idx % 2)``, so
        epilogue warp 0 / 1 own rows 0..7 / 8..15): the token from the tables (``p2t``), the selection as the smallest
        ``k`` whose row-map entry ``e2p[t, k]`` names that permuted row (``TOP_K`` if none: a pad row)."""
        prow = slot * self.ntok + lane // 4
        if cutlass.const_expr(self.ntok != NTOK):
            prow = prow + 8 * (warp_idx % 2)
        t = s_slot_k[prow]
        if t < 0:
            t = Int32(0)
        if t >= num_tokens:
            t = num_tokens - 1
        k = Int32(TOP_K)
        for kk in cutlass.range_constexpr(TOP_K - 1, -1, -1):
            e = Int32(ptx.ld_u32(e2p + (Int64(t) * TOP_K + kk) * 4))
            if e == prow:
                k = Int32(kk)
        return t, k

    @cute.jit
    def _stream_tile(
        self,
        v,
        a2,
        mask,
        slot,
        mt,
        warp_idx,
        lane,
        storage,
        s_slot_k,
        mc,
        e2p,
        rank,
        epoch,
        dst_t,
        dst_k,
    ):
        """FC2 epilogue of one tile: the served rounding (``mul.rn`` then ``cvt.rn.satfinite.bf16``), transposed
        through shared memory (the activation stages, idle once the CTA's FC1 tiles are done) so each lane holds 8
        consecutive columns of one row, then one 16-byte store per lane to the row's slot behind the multicast
        address (every rank's receive area). The tile's first column block also stores the header word."""
        stg = Int32(storage.sB.data_ptr().toint()) + warp_idx * (NTOK * 32 * 2)
        c32 = (lane % 8) * 4 + lane // 8
        for n in cutlass.range_constexpr(NTOK):
            ptx.sts_u16(stg + (n * 32 + c32) * 2, ptx.bf16_bits(ptx.mul_rn(v[n], a2)))
        ptx.syncwarp()
        r = lane // 4
        q = lane % 4
        w = ptx.lds_v4_u32(stg + (r * 32 + q * 8) * 2)
        ptx.syncwarp()
        if (((mask >> Uint32(r)) & Uint32(1)) != Uint32(0)) & (dst_k < TOP_K):
            buf = Int64(epoch % Uint32(STREAM_NBUF))
            sel = Int64(dst_t) * TOP_K + Int64(dst_k)
            col = mt * 128 + warp_idx * 32 + q * 8
            ptx.st_fabric_v4(
                mc + buf * STREAM_DBUF + (sel * HIDDEN + Int64(col)) * 2,
                w[0],
                w[1],
                w[2],
                w[3],
                self.smode,
            )
            if cutlass.const_expr(self.pa1k == 0 or self.prx == 1):
                if (mt == 0) & (warp_idx == 0) & (q == 0):
                    ptx.st_fabric_u32(
                        mc + STREAM_NBUF * STREAM_DBUF + buf * STREAM_HBUF + sel * 4,
                        Uint32(rank),
                        self.smode,
                    )
        if cutlass.const_expr(self.sfence == 1):
            ptx.fence_acq_rel_sys()

    @cute.jit
    def _stream_stage(
        self, v, a2, mask, mt, warp_idx, lane, tidx, storage, nst, dst_t, dst_k, mc, rank, epoch
    ):
        """(sbatch) FC2 epilogue of one tile into staging slot ``nst`` (row-major 8 x 128 BF16, the served rounding)
        plus its row selections and tile index; publishes the staged tiles once ``sbatch`` of them are held. Returns
        the new staged count. (PA1K16) ``ntok`` rows per tile; epilogue warp ``w < ntok / 8`` writes the selections of
        rows ``8 w .. 8 w + 7``."""
        stg = self._stage_base(storage) + nst * (self.ntok * 128 * 2)
        hid = warp_idx * 32 + (lane % 8) * 4 + lane // 8
        for n in cutlass.range_constexpr(self.ntok):
            ptx.sts_u16(stg + (n * 128 + hid) * 2, ptx.bf16_bits(ptx.mul_rn(v[n], a2)))
        hst = Int32(storage.hstage.data_ptr().toint())
        if (warp_idx < self.ntok // 8) & (lane % 4 == 0):
            r = lane // 4 + 8 * warp_idx
            sel = Int32(-1)
            if (((mask >> Uint32(r)) & Uint32(1)) != Uint32(0)) & (dst_k < TOP_K):
                sel = dst_t * TOP_K + dst_k
            ptx.sts_u32(hst + (nst * self.ntok + r) * 4, Uint32(sel))
            if r == 0:
                ptx.sts_u32(hst + self.ntok * 8 * 4 + nst * 4, Uint32(mt))
        nst = nst + 1
        if nst == self.sbatch:
            ptx.bar_sync(BAR_EPI, 32 * EPI_WARPS)
            self._stream_flush(nst, tidx, storage, mc, rank, epoch)
            # the staging slots are free again once every epilogue thread has read its words
            ptx.bar_sync(BAR_EPI, 32 * EPI_WARPS)
            nst = Int32(0)
        return nst

    @cute.jit
    def _stream_flush(self, nst, tidx, storage, mc, rank, epoch):
        """(sbatch) Publish the staged tiles: thread ``i`` of the 128 epilogue threads stores 16 bytes of row
        ``i // 16`` (256-byte contiguous row segments) to the row's slot behind the multicast address. (PA1K16) 16-row
        tiles: two 8-row halves, thread ``i`` also stores row ``i // 16 + 8``."""
        stg = self._stage_base(storage)
        hst = Int32(storage.hstage.data_ptr().toint())
        buf = Int64(epoch % Uint32(STREAM_NBUF))
        r0 = tidx // 16
        c = tidx % 16
        if cutlass.const_expr(self.gscat == 1):
            # (H1) the 16 receive-area bases (group 0's 8 ranks, then group 1's), once per flush
            gb0 = []
            gb1 = []
            for pr in cutlass.range_constexpr(8):
                gb0.append(ptx.ld_u64(mc + pr * 8))
                gb1.append(ptx.ld_u64(mc + (8 + pr) * 8))
        if cutlass.const_expr(self.gscat == 2):
            # (H1_SERVE) the two group multicast store addresses, once per flush
            gm0 = ptx.ld_u64(mc)
            gm1 = ptx.ld_u64(mc + 8)
            if cutlass.const_expr(self.ngroups == 4):
                # (EP32_BENCH) groups 2 and 3
                gm2 = ptx.ld_u64(mc + 16)
                gm3 = ptx.ld_u64(mc + 24)
        for t in cutlass.range(nst):
            mt = Int32(ptx.lds_u32(hst + self.ntok * 8 * 4 + t * 4))
            for hh in cutlass.range_constexpr(self.ntok // 8):
                r = r0 + 8 * hh
                sel = Int32(ptx.lds_u32(hst + (t * self.ntok + r) * 4))
                w = ptx.lds_v4_u32(stg + t * (self.ntok * 128 * 2) + r * 256 + c * 16)
                if sel >= 0:
                    off = buf * STREAM_DBUF + (Int64(sel) * HIDDEN + Int64(mt * 128 + c * 8)) * 2
                    hoff = STREAM_NBUF * STREAM_DBUF + buf * STREAM_HBUF + Int64(sel) * 4
                    if cutlass.const_expr(self.gscat != 0):
                        # (H1) group scatter: the token's DP group only, at its group-local index (rank = gsplit)
                        tok = sel // TOP_K
                        grp = Int32(0)
                        if cutlass.const_expr(self.ngroups == 2):
                            if tok >= rank:
                                grp = Int32(1)
                                sel = sel - rank * TOP_K
                        else:
                            # (EP32_BENCH) group g = tok // gsplit, group-local slot index
                            grp = tok // rank
                            sel = sel - grp * rank * TOP_K
                        goff = (
                            buf * STREAM_DBUF + (Int64(sel) * HIDDEN + Int64(mt * 128 + c * 8)) * 2
                        )
                        if cutlass.const_expr(self.gscat == 2):
                            gbase = gm0
                            if grp == 1:
                                gbase = gm1
                            if cutlass.const_expr(self.ngroups == 4):
                                if grp == 2:
                                    gbase = gm2
                                if grp == 3:
                                    gbase = gm3
                            ptx.st_fabric_v4(gbase + goff, w[0], w[1], w[2], w[3], self.smode)
                        else:
                            for pr in cutlass.range_constexpr(8):
                                base = gb0[pr]
                                if grp == 1:
                                    base = gb1[pr]
                                ptx.st_fabric_v4(base + goff, w[0], w[1], w[2], w[3], self.smode)
                    elif cutlass.const_expr(self.smode == 4):
                        # diagnosis: unicast to each rank's copy (``mc`` = a table of the 8 ranks' receive areas)
                        for pr in cutlass.range_constexpr(8):
                            base = ptx.ld_u64(mc + pr * 8)
                            ptx.st_v4_u32(base + off, w[0], w[1], w[2], w[3])
                            if (mt == 0) & (c == 0):
                                ptx.st_u32(base + hoff, Uint32(rank))
                    else:
                        ptx.st_fabric_v4(mc + off, w[0], w[1], w[2], w[3], self.smode)
                        if cutlass.const_expr(self.pa1k == 0 or self.prx == 1):
                            if (mt == 0) & (c == 0):
                                ptx.st_fabric_u32(mc + hoff, Uint32(rank), self.smode)

    @cute.jit
    def _rx_square_sum(self, words, gains):
        """The served finalize's per-thread sum of squares of one 16-byte row vector (its statements)."""
        square_sum = Float32(0.0)
        for w in cutlass.range_constexpr(4):
            low, high = _fin_unpack(words[w])
            scaled_low = low * gains[2 * w]
            scaled_high = high * gains[2 * w + 1]
            square_sum = square_sum + scaled_low * scaled_low + scaled_high * scaled_high
        return square_sum

    @cute.jit
    def _rx_fma8(self, r, scale, xg):
        """One slot's term of a rank's partial: ``result + scale * (x * gain)`` (the served statement), 8 values."""
        out = []
        for i in cutlass.range_constexpr(VEC):
            out.append(r[i] + scale * xg[i])
        return tuple(out)

    @cute.jit
    def _rx_add_partial(self, t, r):
        """Add one rank's partial as the served sum does: rounded to publishable BF16 pairs, then FP32 in rank order."""
        out = []
        for w in cutlass.range_constexpr(4):
            pl, ph = _fin_unpack(_fin_pack_publishable(r[2 * w], r[2 * w + 1]))
            out.append(t[2 * w] + pl)
            out.append(t[2 * w + 1] + ph)
        return tuple(out)

    @cute.jit
    def _stream_receive(
        self,
        tidx,
        warp_idx,
        lane,
        cta,
        grid0,
        storage,
        epoch,
        num_tokens,
        trace_addr,
        recv,
        e2p,
        rw,
        norm,
        out,
        eps,
        jc,
    ):
        """Finalize one token per receiving CTA: poll its 8 rows (each from the rank that holds it), recompute every
        rank's BF16 partial with the served finalize's statements (per-slot RMS norm in the served reduction order,
        weighted FP32 sum of the rank's slots in selection order, publishable BF16 rounding), add the partials in rank
        order and store the row. Bit for bit the served one-shot finalize's output.

        Receiver of token ``j``: on the die-local schedule die ``j % 2``'s SM of rank ``G_d - 1 - j // 2`` (the SMs
        with the fewest tiles); else CTA ``grid - 1 - j``. 256 threads: thread ``i`` holds column vectors ``i`` and
        ``i + 256`` (8 BF16 each), i.e. served warp ``i // 32`` and ``i // 32 + 8`` at lane ``i % 32``."""
        j = Int32(-1)
        if cutlass.const_expr(self.claim != 0 and self.pa1k != 0):
            j = jc  # (prx 1) the claimed receive token
        elif cutlass.const_expr(self.die_tab != 0):
            tab = Int64(self.die_tab)
            ent = Int32(ptx.ld_u32(tab + Int64(Int32(ptx.smid_u32())) * 4))
            d = ent >> 16
            nd = Int32(ptx.ld_u32(tab + Int64(256 + d) * 4))
            j = (nd - 1 - (ent & 0xFFFF)) * 2 + d
        else:
            j = grid0 - 1 - cta
        if (j >= 0) & (j < num_tokens):
            smem = Int32(storage.sA.data_ptr().toint())
            buf = Int64(epoch % Uint32(STREAM_NBUF))
            dbase = recv + buf * STREAM_DBUF + Int64(j) * (TOP_K * HIDDEN * 2)
            hbase = recv + STREAM_NBUF * STREAM_DBUF + buf * STREAM_HBUF + Int64(j) * (TOP_K * 4)
            if tidx == 0:
                self._stamp(trace_addr, cta, TR_RX0)
            if tidx < TOP_K:
                hw = ptx.ld_relaxed_sys_u32(hbase + Int64(tidx) * 4)
                if cutlass.const_expr(
                    self.spin_ns > 0
                ):  # bounded wait (ops/spin_timeout.py); off: no code
                    t_spin_header = ptx.globaltimer_u64()
                while hw == Uint32(STREAM_SENTINEL):
                    if cutlass.const_expr(self.spin_ns > 0):
                        ptx.trap_if_late(t_spin_header, self.spin_ns)
                    ptx.nanosleep(self.sback)
                    hw = ptx.ld_relaxed_sys_u32(hbase + Int64(tidx) * 4)
                ptx.sts_u32(smem + RX_SRC + tidx * 4, hw)
                ptx.st_u32(hbase + Int64(tidx) * 4, Uint32(STREAM_SENTINEL))
                if tidx == 0:
                    self._stamp(trace_addr, cta, TR_RXHDR)
            # norm gains of the thread's two column vectors (an immutable weight: .nc)
            gains = []
            for h in cutlass.range_constexpr(2):
                nw = ptx.ld_nc_v4_u32(norm + Int64(8 * (tidx + 256 * h)) * 2)
                g = []
                for w in cutlass.range_constexpr(4):
                    low, high = _fin_unpack(nw[w])
                    g.append(low + Float32(1.0))
                    g.append(high + Float32(1.0))
                gains.append(g)
            # rows in arrival order: every pass loads all 16 vectors (in flight together), then each warp takes the
            # slots whose 32 lanes all see both of their vectors
            pending = Uint32(0xFF)
            if cutlass.const_expr(
                self.spin_ns > 0
            ):  # bounded wait (ops/spin_timeout.py); off: no code
                t_spin_rows = ptx.globaltimer_u64()
            while pending != Uint32(0):
                if cutlass.const_expr(self.spin_ns > 0):
                    ptx.trap_if_late(t_spin_rows, self.spin_ns)
                wa = []
                wb = []
                for k in cutlass.range_constexpr(TOP_K):
                    wa.append(ptx.ld_relaxed_sys_v4(dbase + Int64(k * HIDDEN + 8 * tidx) * 2))
                    wb.append(
                        ptx.ld_relaxed_sys_v4(dbase + Int64(k * HIDDEN + 8 * (tidx + 256)) * 2)
                    )
                for k in cutlass.range_constexpr(TOP_K):
                    if ((pending >> Uint32(k)) & Uint32(1)) != Uint32(0):
                        xa = wa[k]
                        xb = wb[k]
                        stale = ptx.half_stale_x4(xa[0], xa[1], xa[2], xa[3]) | ptx.half_stale_x4(
                            xb[0], xb[1], xb[2], xb[3]
                        )
                        if ptx.ballot_u32(Int32(stale)) == Uint32(0):
                            ptx.sts_v4_u32(
                                smem + k * (HIDDEN * 2) + tidx * 16, xa[0], xa[1], xa[2], xa[3]
                            )
                            ptx.sts_v4_u32(
                                smem + k * (HIDDEN * 2) + (tidx + 256) * 16,
                                xb[0],
                                xb[1],
                                xb[2],
                                xb[3],
                            )
                            sv = Uint32(STREAM_SENTINEL)
                            ptx.st_v4_u32(dbase + Int64(k * HIDDEN + 8 * tidx) * 2, sv, sv, sv, sv)
                            ptx.st_v4_u32(
                                dbase + Int64(k * HIDDEN + 8 * (tidx + 256)) * 2, sv, sv, sv, sv
                            )
                            pa = cute.arch.warp_reduction_sum(self._rx_square_sum(xa, gains[0]))
                            pb = cute.arch.warp_reduction_sum(self._rx_square_sum(xb, gains[1]))
                            if lane == 0:
                                ptx.sts_u32(
                                    smem + RX_WS + (k * 16 + warp_idx) * 4, ptx.f32_bits(pa)
                                )
                                ptx.sts_u32(
                                    smem + RX_WS + (k * 16 + warp_idx + 8) * 4, ptx.f32_bits(pb)
                                )
                            if cutlass.const_expr(self.trace != 0):
                                if (tidx == 0) & (pending == Uint32(0xFF)):
                                    self._stamp(trace_addr, cta, TR_RXFIRST)
                            pending = pending & Uint32(0xFF & ~(1 << k))
                if pending != Uint32(0):
                    ptx.nanosleep(self.sback)
            cute.arch.sync_threads()
            if tidx == 0:
                self._stamp(trace_addr, cta, TR_RXDATA)
            if tidx < TOP_K:
                total = Float32(0.0)
                if num_tokens > 16:
                    # the built-in TP8 one-CTA-per-token order (17.. tokens): 16 warp sums from +0
                    for gw in cutlass.range_constexpr(16):
                        total = total + ptx.f32_from_bits(
                            ptx.lds_u32(smem + RX_WS + (tidx * 16 + gw) * 4)
                        )
                else:
                    # the built-in TP8 cluster-8 order (1..16 tokens): per CTA its 2 warps from +0, then the CTAs
                    for c in cutlass.range_constexpr(8):
                        cta_total = Float32(0.0)
                        for w in cutlass.range_constexpr(2):
                            cta_total = cta_total + ptx.f32_from_bits(
                                ptx.lds_u32(smem + RX_WS + (tidx * 16 + 2 * c + w) * 4)
                            )
                        total = total + cta_total
                ptx.sts_u32(smem + RX_SUMS + tidx * 4, ptx.f32_bits(total))
            cute.arch.sync_threads()
            if tidx == 0:
                self._stamp(trace_addr, cta, TR_RXSUM)
            scales = []
            srcs = []
            for k in cutlass.range_constexpr(TOP_K):
                ssum = ptx.f32_from_bits(ptx.lds_u32(smem + RX_SUMS + k * 4))
                weight = ptx.ld_f32(rw + (Int64(j) * TOP_K + k) * 4)
                scales.append(weight * cute.math.rsqrt(ssum / Float32(HIDDEN) + eps))
                srcs.append(Int32(ptx.lds_u32(smem + RX_SRC + k * 4)))
            has = []
            for p in cutlass.range_constexpr(8):
                hp = Int32(0)
                for k in cutlass.range_constexpr(TOP_K):
                    hp = hp | Int32(srcs[k] == p)
                has.append(hp)
            if cutlass.const_expr(self.trace != 0):
                if tidx == 0:
                    # the stamp waits for the scales (a shared store that consumes one)
                    ptx.sts_u32(smem + RX_BYTES, Uint32(srcs[7]) + ptx.f32_bits(scales[7]))
                    self._stamp(trace_addr, cta, TR_RXSCALE)
            for h in cutlass.range_constexpr(2):
                vec = tidx + 256 * h
                # x * gain of every slot's 8 values (the served operand of the weighted sum)
                xg = []
                for k in cutlass.range_constexpr(TOP_K):
                    rwd = ptx.lds_v4_u32(smem + k * (HIDDEN * 2) + vec * 16)
                    row = []
                    for w in cutlass.range_constexpr(4):
                        xl, xh = _fin_unpack(rwd[w])
                        row.append(xl * gains[h][2 * w])
                        row.append(xh * gains[h][2 * w + 1])
                    xg.append(row)
                t0 = t1 = t2 = t3 = t4 = t5 = t6 = t7 = Float32(0.0)
                for p in cutlass.range_constexpr(8):
                    r0 = r1 = r2 = r3 = r4 = r5 = r6 = r7 = Float32(0.0)
                    for k in cutlass.range_constexpr(TOP_K):
                        if srcs[k] == p:
                            r0, r1, r2, r3, r4, r5, r6, r7 = self._rx_fma8(
                                (r0, r1, r2, r3, r4, r5, r6, r7), scales[k], xg[k]
                            )
                    if has[p] != 0:
                        # a rank without a slot of the token publishes +0, which adds nothing (no sum is -0)
                        t0, t1, t2, t3, t4, t5, t6, t7 = self._rx_add_partial(
                            (t0, t1, t2, t3, t4, t5, t6, t7), (r0, r1, r2, r3, r4, r5, r6, r7)
                        )
                ptx.st_v4_u32(
                    out + (Int64(j) * HIDDEN + Int64(8 * vec)) * 2,
                    _fin_pack(t0, t1),
                    _fin_pack(t2, t3),
                    _fin_pack(t4, t5),
                    _fin_pack(t6, t7),
                )
            if cutlass.const_expr(self.trace != 0):
                cute.arch.sync_threads()
                if tidx == 0:
                    self._stamp(trace_addr, cta, TR_RXDONE)

    # ------------------------------------------------------------------
    # P-A'1K: receive inside pex (``pa1k`` builds)
    # ------------------------------------------------------------------
    @cute.jit
    def _pa1k_prev(self, epoch, epoch_addr):
        """(previous call's buffer, its token count). Residues of consecutive epochs are consecutive mod 3 (the epoch
        wraps 0xFFFFFFFF -> 1 and (2^32 - 1) % 3 == 0), so the previous buffer is (e % 3 + 2) % 3."""
        cur = epoch % Uint32(STREAM_NBUF)
        prev = (cur + Uint32(STREAM_NBUF - 1)) % Uint32(STREAM_NBUF)
        tprev = Int32(ptx.ld_relaxed_gpu_u32(epoch_addr + Int64(PA1K_CTL0 + prev) * 4))
        return cur, prev, tprev

    @cute.jit
    def _pa1k_reset_grid(self, tidx, cta, grid0, epoch, epoch_addr, num_tokens, recv):
        """(plz 2) The previous call's buffer back to the sentinel, grid-strided over every CTA's 128 epilogue threads
        (consecutive threads, consecutive 16-byte vectors), before their first accumulator wait. Safe: a peer writes
        that buffer next in its call n + 2, which follows its call n + 1, whose receive needed this rank's rows of
        n + 1, published only after this call (n) completed (grid end: these stores performed)."""
        cur, prev, tprev = self._pa1k_prev(epoch, epoch_addr)
        if (cta == 0) & (tidx == 0):
            ptx.st_relaxed_gpu_u32(epoch_addr + Int64(PA1K_CTL0 + cur) * 4, Uint32(num_tokens))
        nvec = tprev * (TOP_K * HIDDEN // VEC)
        pbase = recv + Int64(prev) * STREAM_DBUF
        sv = Uint32(STREAM_SENTINEL)
        v = cta * (32 * EPI_WARPS) + tidx
        while v < nvec:
            ptx.st_v4_u32(pbase + Int64(v) * 16, sv, sv, sv, sv)
            v = v + grid0 * (32 * EPI_WARPS)

    @cute.jit
    def _pa1k_receive(
        self,
        tidx,
        warp_idx,
        lane,
        cta,
        grid0,
        storage,
        epoch,
        num_tokens,
        trace_addr,
        recv,
        rw,
        norm,
        out,
        eps,
        epoch_addr,
        jc,
    ):
        """Token ``j``'s MoE output (receiver map as ``_stream_receive``: the SMs with the fewest tiles). 256 threads:
        thread ``i`` holds column vectors ``i`` and ``i + 256`` of all 8 slots (16 loads in flight per pass, only the
        stale ones re-read, no stores into the receive area). Arithmetic = pa2k_rx at cl 1: per slot the served
        per-thread sum of squares of the gain-scaled row, warp sums, the 16 warp sums from +0 in warp order,
        ``w * rsqrt(ss / 4096 + eps)``; then one FP32 sum of all 8 slots in selection order from +0, one BF16 rounding."""
        j = Int32(-1)
        hh = Int32(-1)  # (rxf 4) the half of the columns this CTA combines; -1 = both
        if cutlass.const_expr(self.claim != 0):
            # the token this CTA claimed after its last tile (``jc``; every token claimed exactly once)
            j = jc
            if cutlass.const_expr(self.rxf & 4):
                # two CTAs per token while the grid holds 2 claims per token: claim c -> token c >> 1, half c & 1
                if num_tokens * 2 <= grid0:
                    j = Int32(-1)
                    if (jc >= 0) & (jc < num_tokens * 2):
                        j = jc >> 1
                        hh = jc & 1
        elif cutlass.const_expr(self.die_tab != 0):
            tab = Int64(self.die_tab)
            ent = Int32(ptx.ld_u32(tab + Int64(Int32(ptx.smid_u32())) * 4))
            d = ent >> 16
            nd = Int32(ptx.ld_u32(tab + Int64(256 + d) * 4))
            j = (nd - 1 - (ent & 0xFFFF)) * 2 + d
        else:
            j = grid0 - 1 - cta
        if (j >= 0) & (j < num_tokens):
            smem = Int32(storage.sA.data_ptr().toint())
            cur = epoch % Uint32(STREAM_NBUF)
            dbase = recv + Int64(cur) * STREAM_DBUF + Int64(j) * (TOP_K * HIDDEN * 2)
            if cutlass.const_expr(self.trace != 0):
                if tidx == 0:
                    self._stamp(trace_addr, cta, TR_RX0)
            if cutlass.const_expr(self.plz == 1):
                cur1, prev, tprev = self._pa1k_prev(epoch, epoch_addr)
                if j == 0:
                    if tidx == 0:
                        ptx.st_relaxed_gpu_u32(
                            epoch_addr + Int64(PA1K_CTL0 + cur1) * 4, Uint32(num_tokens)
                        )
                sv = Uint32(STREAM_SENTINEL)
                tt = j
                while tt < tprev:
                    pb = recv + Int64(prev) * STREAM_DBUF + Int64(tt) * (TOP_K * HIDDEN * 2)
                    for k in cutlass.range_constexpr(TOP_K):
                        for h in cutlass.range_constexpr(2):
                            ptx.st_v4_u32(
                                pb + Int64(k * HIDDEN + 8 * (tidx + 256 * h)) * 2, sv, sv, sv, sv
                            )
                    tt = tt + num_tokens
            # first pass: all 16 loads in flight
            vals = cute.make_rmem_tensor(cute.make_layout((2 * TOP_K, 4)), Uint32)
            pending = Uint32(0)
            for h0 in cutlass.range_constexpr(2):
                for k0 in cutlass.range_constexpr(TOP_K):
                    q4 = ptx.ld_relaxed_sys_v4(
                        dbase + Int64(k0 * HIDDEN + 8 * (tidx + 256 * h0)) * 2
                    )
                    for i in cutlass.range_constexpr(4):
                        vals[h0 * TOP_K + k0, i] = q4[i]
            for s0 in cutlass.range_constexpr(2 * TOP_K):
                pending = pending | (
                    ptx.half_stale_x4(vals[s0, 0], vals[s0, 1], vals[s0, 2], vals[s0, 3])
                    << Uint32(s0)
                )
            # weights and gains (inputs older than pex's dependency wait; the gain is a weight: .nc)
            weights = []
            for k in cutlass.range_constexpr(TOP_K):
                weights.append(ptx.ld_f32(rw + (Int64(j) * TOP_K + k) * 4))
            gains = []
            for h in cutlass.range_constexpr(2):
                nw = ptx.ld_nc_v4_u32(norm + Int64(8 * (tidx + 256 * h)) * 2)
                g = []
                for w in cutlass.range_constexpr(4):
                    low, high = _fin_unpack(nw[w])
                    g.append(low + Float32(1.0))
                    g.append(high + Float32(1.0))
                gains.append(g)
            done = Uint32(0)
            if cutlass.const_expr(self.rxf & 9):
                ssv = cute.make_rmem_tensor(cute.make_layout((2 * TOP_K,)), Float32)
                done = pending ^ Uint32(0xFFFF)
                # (rxf 1 / 8) per-vector sums of squares of the vectors already fresh after the first pass
                for s1 in cutlass.range_constexpr(2 * TOP_K):
                    ssv[s1] = Float32(0.0)
                    if ((pending >> Uint32(s1)) & Uint32(1)) == Uint32(0):
                        ssv[s1] = self._rx_square_sum(
                            [vals[s1, 0], vals[s1, 1], vals[s1, 2], vals[s1, 3]], gains[s1 // TOP_K]
                        )
            if cutlass.const_expr(
                self.spin_ns > 0
            ):  # bounded wait (ops/spin_timeout.py); off: no code
                t_spin_rows_rxf = ptx.globaltimer_u64()
            while pending != Uint32(0):
                if cutlass.const_expr(self.spin_ns > 0):
                    ptx.trap_if_late(t_spin_rows_rxf, self.spin_ns)
                if cutlass.const_expr(self.rxback != 0):
                    ptx.nanosleep(self.rxback)
                npend = Uint32(0)
                olds = []
                todo = Uint32(0)
                if cutlass.const_expr(self.rxf & 8):
                    # fresh (found by the previous pass) but not yet summed: copies taken before this pass's loads
                    todo = (pending | done) ^ Uint32(0xFFFF)
                    for s3 in cutlass.range_constexpr(2 * TOP_K):
                        olds.append([vals[s3, 0], vals[s3, 1], vals[s3, 2], vals[s3, 3]])
                for hp in cutlass.range_constexpr(2):
                    for kp in cutlass.range_constexpr(TOP_K):
                        en = (pending >> Uint32(hp * TOP_K + kp)) & Uint32(1)
                        p0, p1, p2, p3 = ptx.ld_relaxed_sys_v4_if(
                            dbase + Int64(kp * HIDDEN + 8 * (tidx + 256 * hp)) * 2,
                            en,
                            vals[hp * TOP_K + kp, 0],
                            vals[hp * TOP_K + kp, 1],
                            vals[hp * TOP_K + kp, 2],
                            vals[hp * TOP_K + kp, 3],
                        )
                        vals[hp * TOP_K + kp, 0] = p0
                        vals[hp * TOP_K + kp, 1] = p1
                        vals[hp * TOP_K + kp, 2] = p2
                        vals[hp * TOP_K + kp, 3] = p3
                        npend = npend | (
                            ptx.half_stale_x4(p0, p1, p2, p3) << Uint32(hp * TOP_K + kp)
                        )
                if cutlass.const_expr(self.rxf & 8):
                    for s4 in cutlass.range_constexpr(2 * TOP_K):
                        if ((todo >> Uint32(s4)) & Uint32(1)) != Uint32(0):
                            ssv[s4] = self._rx_square_sum(olds[s4], gains[s4 // TOP_K])
                    done = done | todo
                if cutlass.const_expr(self.rxf & 1):
                    # (rxf 1) the vectors that became fresh in this pass: their sums of squares now, under the wait
                    fresh = pending & (npend ^ Uint32(0xFFFFFFFF))
                    for s2 in cutlass.range_constexpr(2 * TOP_K):
                        if ((fresh >> Uint32(s2)) & Uint32(1)) != Uint32(0):
                            ssv[s2] = self._rx_square_sum(
                                [vals[s2, 0], vals[s2, 1], vals[s2, 2], vals[s2, 3]],
                                gains[s2 // TOP_K],
                            )
                pending = npend
            if cutlass.const_expr(self.rxf & 8):
                # the last pass's vectors
                todo2 = done ^ Uint32(0xFFFF)
                for s5 in cutlass.range_constexpr(2 * TOP_K):
                    if ((todo2 >> Uint32(s5)) & Uint32(1)) != Uint32(0):
                        ssv[s5] = self._rx_square_sum(
                            [vals[s5, 0], vals[s5, 1], vals[s5, 2], vals[s5, 3]], gains[s5 // TOP_K]
                        )
            if cutlass.const_expr(self.trace != 0):
                cute.arch.sync_threads()
                if tidx == 0:
                    self._stamp(trace_addr, cta, TR_RXDATA)
            elif cutlass.const_expr(self.rxsync & 1):
                cute.arch.sync_threads()
            # per slot: the served per-thread sum of squares, warp sums (vector i -> warp i // 32 of 16)
            if cutlass.const_expr(self.rxf & 2):
                # (rxf 2) all 16 (half, slot) values of the thread in one transposed butterfly: the round at offset o keeps
                # half of the value set (the half chosen by lane bit o) and adds the partner's copy of it, so value
                # i = 8 h + k ends on lanes 2 i, 2 i + 1 with warp_reduction_sum's tree (offsets 16, 8, 4, 2, 1; own + peer)
                xs = []
                for h in cutlass.range_constexpr(2):
                    for k in cutlass.range_constexpr(TOP_K):
                        if cutlass.const_expr(self.rxf & 9):
                            xs.append(ptx.f32_bits(ssv[h * TOP_K + k]))
                        else:
                            words = [
                                vals[h * TOP_K + k, 0],
                                vals[h * TOP_K + k, 1],
                                vals[h * TOP_K + k, 2],
                                vals[h * TOP_K + k, 3],
                            ]
                            xs.append(ptx.f32_bits(self._rx_square_sum(words, gains[h])))
                for rnd in cutlass.range_constexpr(4):
                    o = 16 >> rnd
                    nh = len(xs) // 2
                    bsel = (Uint32(lane) >> Uint32(4 - rnd)) & Uint32(1)
                    nx = []
                    for m in cutlass.range_constexpr(nh):
                        give = ptx.selp_u32(bsel, xs[m], xs[m + nh])
                        keep = ptx.selp_u32(bsel, xs[m + nh], xs[m])
                        peer = ptx.shfl_bfly_u32(give, o)
                        nx.append(ptx.f32_bits(ptx.f32_from_bits(keep) + ptx.f32_from_bits(peer)))
                    xs = nx
                red = ptx.f32_from_bits(xs[0]) + ptx.f32_from_bits(ptx.shfl_bfly_u32(xs[0], 1))
                if (lane & 1) == 0:
                    vi = lane >> 1
                    ptx.sts_u32(
                        smem + ((vi & 7) * 16 + warp_idx + 8 * (vi >> 3)) * 4, ptx.f32_bits(red)
                    )
            else:
                for k in cutlass.range_constexpr(TOP_K):
                    for h in cutlass.range_constexpr(2):
                        if cutlass.const_expr(self.rxf & 9):
                            red = cute.arch.warp_reduction_sum(ssv[h * TOP_K + k])
                        else:
                            words = [
                                vals[h * TOP_K + k, 0],
                                vals[h * TOP_K + k, 1],
                                vals[h * TOP_K + k, 2],
                                vals[h * TOP_K + k, 3],
                            ]
                            red = cute.arch.warp_reduction_sum(self._rx_square_sum(words, gains[h]))
                        if lane == 0:
                            ptx.sts_u32(smem + (k * 16 + warp_idx + 8 * h) * 4, ptx.f32_bits(red))
            cute.arch.sync_threads()
            if tidx < TOP_K:
                total = Float32(0.0)
                for gw in cutlass.range_constexpr(16):
                    total = total + ptx.f32_from_bits(ptx.lds_u32(smem + (tidx * 16 + gw) * 4))
                ptx.sts_u32(smem + (TOP_K * 16 + tidx) * 4, ptx.f32_bits(total))
            cute.arch.sync_threads()
            scales = []
            for k in cutlass.range_constexpr(TOP_K):
                ssum = ptx.f32_from_bits(ptx.lds_u32(smem + (TOP_K * 16 + k) * 4))
                scales.append(weights[k] * cute.math.rsqrt(ssum / Float32(HIDDEN) + eps))
            for h in cutlass.range_constexpr(2):
                cmb = Int32(1)
                if cutlass.const_expr(self.rxf & 4):
                    cmb = Int32(0)
                    if (hh < 0) | (hh == h):
                        cmb = Int32(1)
                if cmb != 0:
                    result = [Float32(0.0)] * VEC
                    for k in cutlass.range_constexpr(TOP_K):
                        for w in cutlass.range_constexpr(4):
                            low, high = _fin_unpack(vals[h * TOP_K + k, w])
                            result[2 * w] = result[2 * w] + scales[k] * (low * gains[h][2 * w])
                            result[2 * w + 1] = result[2 * w + 1] + scales[k] * (
                                high * gains[h][2 * w + 1]
                            )
                    ptx.st_v4_u32(
                        out + (Int64(j) * HIDDEN + Int64(8 * (tidx + 256 * h))) * 2,
                        _fin_pack(result[0], result[1]),
                        _fin_pack(result[2], result[3]),
                        _fin_pack(result[4], result[5]),
                        _fin_pack(result[6], result[7]),
                    )
            if cutlass.const_expr(self.trace != 0):
                cute.arch.sync_threads()
                if tidx == 0:
                    self._stamp(trace_addr, cta, TR_RXDONE)
            elif cutlass.const_expr(self.rxsync & 2):
                cute.arch.sync_threads()

    @cute.jit
    def _swiglu_quant_to_stage(self, v, warp_idx, lane, mask, s_gate, s_c, num_tokens, hst):
        """SwiGLU + NVFP4 quantization of one 128-row FC1 tile into the staging
        buffer: 8 rows x 32 FP4 bytes, then 8 rows x 4 scale bytes.

        Row ``32 w + q`` of the stock layout holds intermediate index
        ``64 mt + 16 w + j`` with ``j = 2 (q % 8) + q // 16`` as the up row
        when ``q % 16 < 8`` and its gate row at lane ``q + 8``
        (``reorder_rows_for_gated_act_gemm`` then the 32-row
        ``shuffle_matrix_a``), so one warp owns exactly one 16-element scale
        block of the intermediate. Tokens not routed to the expert get zero
        bytes and zero scales.

        The arithmetic is TRTLLM-gen's FC1 SwiGLU / NVFP4-output epilogue
        operation for operation, in its order and with its flush modes (read
        from the SASS of the ``Bmm_E2m1_E2m1E2m1_..._swiGlu_..._sm100f``
        cubins; FMUL.FTZ / MUFU are flushing, the packed FMUL2 / FADD2 /
        FFMA2 are IEEE). With ``sG = output1_scale_gate_scalar`` (alpha1),
        ``sC = output1_scale_scalar`` (scale_c), ``g`` / ``u`` the raw gate /
        up accumulators and no clamp, alpha or beta::

            t    = ftz(sG * log2 e)                    (negated here: g * -t == -(g * t))
            sig  = rcp.ftz(ex2.ftz(-(g * t)) + 1)
            h    = (u * sG + 0) * (g * sig)
            sf   = e4m3.rn.satfinite((amax|h| * sC) * f32(1/6))
            code = e2m1.rn.satfinite(ftz(h * rcp.ftz(sf)) * sC)    (0 when sf == 0)

        ``sC`` therefore enters after the block maximum and after the
        reciprocal of the scale, not into ``h``. Any other association is
        mathematically equal but moves some FP32 values by one ulp, which
        flips the FP4 code or block scale of values that sit on a rounding
        midpoint. Tokens go in pairs through the packed instructions where
        TRTLLM-gen uses them (``*_x2``: the same IEEE rounding per lane).
        """
        is_up = (lane % 16) < 8
        t_neg = ptx.mul_ftz(s_gate, Float32(-LOG2E_F32))
        one = Float32(1.0)
        rcp6 = Float32(RCP6_F32)
        for p in cutlass.range_constexpr(self.ntok // 2):
            n0 = 2 * p
            g0 = cute.arch.shuffle_sync_down(v[n0], 8)
            g1 = cute.arch.shuffle_sync_down(v[n0 + 1], 8)
            x = ptx.mul_rn_x2(g0, g1, t_neg, t_neg)
            d = ptx.add_rn_x2(ptx.ex2_approx(x[0]), ptx.ex2_approx(x[1]), one, one)
            gs = ptx.mul_rn_x2(g0, g1, ptx.rcp_approx_ftz(d[0]), ptx.rcp_approx_ftz(d[1]))
            u = ptx.fma_rn_zero_x2(v[n0], v[n0 + 1], s_gate, s_gate)
            hh = ptx.mul_rn_x2(u[0], u[1], gs[0], gs[1])
            h0 = Float32(0.0)
            h1 = Float32(0.0)
            if is_up:
                h0 = hh[0]
                h1 = hh[1]
            # (amax|h|) * sC == max(|h| * sC): rounding is monotone and sC > 0
            a = ptx.mul_rn_x2(self._block_amax(h0), self._block_amax(h1), s_c, s_c)
            q = ptx.mul_rn_x2(a[0], a[1], rcp6, rcp6)
            self._quant_store(h0, q[0], s_c, n0, mask, num_tokens, warp_idx, lane, hst)
            self._quant_store(h1, q[1], s_c, n0 + 1, mask, num_tokens, warp_idx, lane, hst)

    @cute.jit
    def _block_amax(self, h):
        """``max |h|`` over the 16 up lanes of a warp (one NVFP4 scale block)."""
        am = cute.math.absf(h)
        am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 1))
        am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 2))
        am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 4))
        am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 16))
        return am

    @cute.jit
    def _quant_store(self, h, q, s_c, n, mask, num_tokens, warp_idx, lane, hst):
        """Token ``n``: block scale ``e4m3(q)``, codes ``e2m1(ftz(h * rcp(sf)) * sC)``
        (0 when ``sf`` is 0), staged; zero bytes and scale when ``n`` is not routed."""
        sf = ptx.cvt_e4m3_rn_sat(q)
        sf_f = ptx.e4m3_to_f32(sf)
        osc = Float32(0.0)
        if sf_f != Float32(0.0):
            osc = ptx.rcp_approx_ftz(sf_f)
        partner = cute.arch.shuffle_sync_down(h, 16)
        c = ptx.mul_rn_x2(ptx.mul_ftz(h, osc), ptx.mul_ftz(partner, osc), s_c, s_c)
        byte = ptx.cvt_e2m1x2(c[0], c[1])
        routed = (((mask >> Uint32(n)) & Uint32(1)) != Uint32(0)) & (n < num_tokens)
        if not routed:
            byte = Uint32(0)
            sf = Uint32(0)
        if lane < 8:
            ptx.sts_u8(hst + n * 32 + warp_idx * 8 + lane, byte)
        if lane == 0:
            ptx.sts_u8(hst + self.g.hstage_sf + n * 4 + warp_idx, sf)

    @cute.jit
    def _delay_spin(self, salt, cta):
        """Stress testing: a pseudo-random third of the CTAs (re-drawn per
        launch from the global timer) spins 1..6 units of ``delay_ns``."""
        t0 = ptx.globaltimer_u64()
        seed = Uint32(Int32(t0 >> Int64(12)) & Int32(0xFFFF))
        h = (Uint32(cta) * Uint32(37) + seed * Uint32(101) + Uint32(salt)) % Uint32(17)
        if h < Uint32(6):
            d = Int64(h + Uint32(1)) * Int64(self.delay_ns)
            t = t0
            while t - t0 < d:
                t = ptx.globaltimer_u64()
