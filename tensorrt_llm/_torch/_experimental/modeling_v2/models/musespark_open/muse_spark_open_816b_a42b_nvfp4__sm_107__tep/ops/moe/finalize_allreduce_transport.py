# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402, E501
"""The fused expert finalize + all-reduce at TP8 or TP4, on the fused hop's transport.

The built-in ``FinalizeIpcWorkspace.finalize`` (``tensorrt_llm/_torch/models/
musespark_open_finalize_ar.py``) normalizes each selected expert row on its own
(weight-first RMSNorm with zero-centered gains), weights and adds a token's
rows in FP32, rounds this rank's partial to BF16 with ``-0`` cleared, and sums
the ranks' partials in FP32 in rank order before one more BF16 rounding.
This entry computes exactly that -- the same statements on the same thread map
(a cluster of 8 CTAs per token, 64 threads, one 16-byte column vector of all 8
slots per thread), so every rounding happens on the same operands in the same
order -- and changes only how the partials travel and when dependents start.

At TP8 the wrapped workspace is the fabric one over two trays, whose kernel runs
a cluster of 8 at up to 16 tokens and one 512-thread CTA per token above. At TP4
it is the single-tray IPC workspace, whose kernel runs one 512-thread CTA per
token (cluster 1): this entry keeps its cluster of 8 there and adds the sixteen
warp sums of a slot in the built-in's order, warp by warp from +0 with no
per-CTA subtotal (``flat_sum``), so the TP4 result is the built-in TP4 kernel's
bit for bit as well. A TP8 workspace laid out for more than 16 tokens
(``TP8_MAX_TOKENS``) builds this kernel twice: its calls of
1..16 tokens add in the cluster-8 order, its calls of 17..``TP8_MAX_TOKENS``
flat (``flat``), the built-in TP8 kernel's order at those counts (one CTA per
token, the same 16 warps and column map), so those are bit for bit the
built-in's too.


* **Publication.** One store per thread to the slot's multicast address: the
  fabric writes it into slot ``rank`` of every rank's receive buffer (the
  built-in issues seven unicast system-scope stores per thread). ``unicast``
  keeps the seven stores.
* **Polling.** Every peer slot is read once with all reads in flight, then only
  the slots that still hold a sentinel word are read again, all in flight, with
  one predicated load per slot and no per-slot branch (the built-in spins on
  one peer at a time, so each later peer costs a full fabric read after the
  previous one arrived). A slot is read until its four words are all valid and
  never again.
* **Buffer parity.** A free-running per-rank arrival counter that every call
  advances by exactly ``GRID_STEP`` with fire-and-forget ``red.add`` (CTA 0
  adds ``GRID_STEP + 1 - grid``, every other CTA one, each after its thread 0
  read the counter); ``(counter >> GRID_SHIFT) & 1`` is the call's buffer. The
  built-in reads a buffer index and arrives with ``atom.acq_rel.inc``, whose
  last arrival flips the index (``atom``).
* **Cluster reduction of the slot norms.** After its warp reductions, lane
  ``c`` of each warp sends that warp's eight slot sums into CTA ``c``'s shared
  memory with two ``st.async`` (``warp``); every CTA waits on its own mbarrier
  for all of them and adds them as the built-in does: per source CTA its warps
  in order, then the CTAs in cluster-rank order. No cluster barrier follows,
  at the end or in the middle, and no CTA barrier precedes the exchange.
  ``push`` sends the per-CTA totals instead (one ``st.async`` per slot and
  destination, after a CTA barrier); ``pull`` keeps the built-in's cluster
  barrier, its ``ld.shared::cluster`` reads and its exit cluster barrier.
* **Dependent launch.** ``late`` triggers dependents after the output store, the
  built-in's place. ``entry`` triggers them right after this kernel's own
  ``griddepcontrol.wait``, so a dependent that loads immutable weights before
  its own wait (the unpool's split-K GEMM) streams them while this kernel waits
  for its peers.

Protocol (one-shot Lamport; the slot layout is this workspace's own). Each rank
owns a receive area of ``2 buffers x ranks source ranks x max_tokens tokens x
4096`` BF16 (``max_tokens`` is the workspace's layout: ``MAX_TOKENS``,
``WIDE_MAX_TOKENS`` at TP4 or ``TP8_MAX_TOKENS`` at TP8) filled with the
sentinel word ``0x80000000``: a 32-bit
word that holds it has not arrived. Published words never equal it (``-0``
halves are cleared). In one call a slot ``(buffer, source, token, column vector)`` has one writer, the
source rank's thread with that token and column, and one reader, this rank's
thread with that token and column, which writes the sentinel back once it has
the value -- before its grid completes, hence before this rank publishes its
next call. A peer writes the same buffer again (call ``n + 2``) only after it
read this rank's call ``n + 1``, which this rank publishes only after call
``n`` completed. So a slot never holds two calls' words, and a word that is not
the sentinel is this call's. This rank's own slot is never read (its value is
in registers) and never reset; the multicast store writes it, unread.

The parity argument: a CTA of call ``n`` reads the counter after every earlier
call completed (its ``griddepcontrol.wait`` returned and every kernel between
two calls waits on its predecessor before completing) and before its own CTA
arrived, so it reads ``GRID_STEP * n + k`` with ``0 <= k < GRID_STEP``. The
grid is at most ``GRID_STEP`` CTAs. ``2**32`` is a multiple of
``2 * GRID_STEP``, so the parity survives the counter's wrap. ``GRID_STEP`` is
the layout's (``grid_step``): 128 for ``MAX_TOKENS``, 256 for
``WIDE_MAX_TOKENS`` (a 32-token call is 256 CTAs of 64 threads and 2 KiB of
shared memory, resident at once on the devices served), and 128, 256, 512 or
1024 for a TP8 layout of ``TP8_MAX_TOKENS`` = 16, 32, 64 or 128 tokens (a 64-token call
is 512 CTAs in 64 clusters of 8, a 128-token call 1024 CTAs in 128 clusters of 8 --
about five 64-thread CTAs per SM on Rubin's 212 -- which must all be resident at once
on the device served). The two builds of a TP8
workspace share its receive area and counter: a call of either advances the
counter by the layout's ``grid_step``, and both map a ``(token, column
vector)`` slot to the same thread, so the arguments above hold across builds.

Progress: every CTA publishes before it polls, and a publication waits for no
read, so every slot is written; a stale slot is read again every round with a
strong system-scope load, so the loop ends once every peer published. Every
CTA of the grid is resident before a dependent grid can launch (a dependent
launches only after every CTA of this grid triggered or exited), so an early
dependent never holds back this grid's CTAs.

The ``warp`` / ``push`` reductions' shared-memory lifetime: a CTA's ``recv``
slots and mbarrier are written by its cluster peers' ``st.async`` only, each
slot exactly once per launch, and the CTA waits on its mbarrier for all of
them (512 or 1024 bytes) before it reads any; no peer reads its shared memory
at all. A CTA therefore leaves the cluster with no access to its shared memory
pending, and every ``st.async`` it issued targets a CTA that waits for exactly
those bytes before it can exit. A sending CTA may exit while its own
``st.async`` to a peer is still in flight: the store's data are register
operands (no shared memory of the sender is read), and its completion is
counted by the receiver's mbarrier (``complete_tx`` against the receiver's
``expect_tx``), never by the sender, so the in-flight store depends only on
the receiver, which is still waiting for it. The mbarriers are initialized, fenced and made
visible with one relaxed cluster arrive / wait before the first ``st.async``,
ahead of the kernel's dependency wait.

Ordering contract (the built-in's and the fused hop's): calls on one workspace
are issued in the same order on every rank and serialized on one stream (graph
replays included); every kernel launched with programmatic dependent launch
between two calls waits on its predecessor before it completes.

``FinalizeTransportWorkspace.finalize`` has the built-in workspace's signature
and input contract (its validation is the built-in's): calls of 1..16 tokens
run this kernel, larger ones the built-in workspace it wraps. At TP4 a
workspace can also carry a second one laid out for ``WIDE_MAX_TOKENS`` (its own
receive area, arrival counter and kernel build; ``serve_wide_calls``), which
then runs the calls of 17..32 tokens; the 1..16-token calls keep the first
workspace's kernel, memory and counter. The built-in TP4 kernel runs one CTA
per token at every token count up to its 128, so the TP4 arithmetic above is
its arithmetic at 17..32 tokens too; at TP8 the built-in switches to one CTA
per token above 16 tokens, which the cluster-8 order is not, so the wide
layout is TP4-only. A TP8 workspace instead takes its calls of
17..``TP8_MAX_TOKENS`` itself, on its own layout of that many tokens and the
flat build (``TP8_MAX_TOKENS`` is ``configure``'s ``tep8_max_tokens``: 16, 32,
64 or 128, 16 by default; no TP4 workspace uses it). 128 is the built-in TP8
kernel's own bound (``_MAX_TOKENS``), whose 17..128-token calls all run one CTA
per token, the flat build's order (checked per token count at workspace build):
with it the 65..128-token TP8 calls (9..16 requests at K = 7) leave the built-in
kernel too (the GB300 port's ``MUSESPARK_OPEN_TEP8_FINALIZE_TRANSPORT_TOKENS=128``,
bitwise on 8 ranks incl. graph replays, bs16 -0.39 ms there).
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Optional, Sequence

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import OpWrapper
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

from ...kernels.persistent_experts import rows as _expert_rows

#: Expert (pooled) width the thread map is written for.
HIDDEN = 4096
#: Selected experts per token.
TOP_K = 8
#: Tokens per call this kernel serves: the built-in's cluster-8 range at TP8.
MAX_TOKENS = 16
#: Tokens per call of the wide layout (four requests at K = 7), TP4 only.
WIDE_MAX_TOKENS = 32
#: The layouts a workspace can have, and the group sizes each serves.
LAYOUT_RANK_COUNTS = {MAX_TOKENS: (4, 8), WIDE_MAX_TOKENS: (4,)}
#: The built-in TP8 kernel's cluster-8 range; above it the built-in runs one CTA per token.
CLUSTER8_TOKENS = 16
#: The layout of a TP8 workspace (``configure``'s ``tep8_max_tokens``: 16, 32, 64 or 128; the
#: ``tep8_finalize_transport_64`` lever sets its TOKENS, 64 by default), whose calls of 17..TP8_MAX_TOKENS tokens add
#: their
#: slot sums flat, in the built-in one-CTA-per-token order (``flat_sum``, as at TP4; the built-in
#: runs one CTA per token up to 128). TP4 workspaces ignore it (their 17..32-token calls are
#: ``serve_wide_calls``'). Kept out of ``LAYOUT_RANK_COUNTS`` (``has_layout``), so a 32-token TP8
#: layout never makes the TP4 wide layout's entry admit TP8.
TP8_MAX_TOKENS = 16
#: The TP8 layouts ``configure`` accepts (128: the built-in TP8 kernel's own bound; 256, whose
#: 129..256-token calls -- the built-in forward's ``finalize_chunked`` calls, ``TP8_CHUNKED`` -- run ONE
#: flat-build launch of 2048 CTAs in 256 clusters of 8 instead of 128-token chunks; every token keeps
#: the flat order, so each row is what a <= 128-token call of it returns. 32 MiB of fabric per rank).
TP8_LAYOUTS = (16, 32, 64, 128, 256)
#: The largest call the built-in TP8 kernel takes (its ``_MAX_TOKENS``); the per-token-count split
#: check at workspace build covers 1..min(layout, this).
BUILTIN_MAX_TOKENS = 128
#: CTAs per token (one cluster), threads per CTA, BF16 values per thread.
CLUSTER = 8
VECTOR = 8
THREADS = HIDDEN // (CLUSTER * VECTOR)
#: The tensor-parallel group sizes the transport is laid out for: TP4 on one tray,
#: TP8 over two. The kernel takes ``MAX_RANKS`` peer pointers whatever the size.
RANK_COUNTS = (4, 8)
MAX_RANKS = 8
SENTINEL = 0x80000000
BUFFERS = 2
SLAB_BYTES = MAX_TOKENS * HIDDEN * 2


def slab_bytes(max_tokens: int = MAX_TOKENS) -> int:
    """Bytes of one source rank's slab of one buffer in a ``max_tokens`` layout."""
    return max_tokens * HIDDEN * 2


def workspace_bytes(ranks: int, max_tokens: int = MAX_TOKENS) -> int:
    """Bytes of one rank's receive area for a group of ``ranks`` in a ``max_tokens`` layout."""
    return BUFFERS * ranks * slab_bytes(max_tokens)


#: Control words: 0 the buffer index and 1 the counter of the built-in-style
#: ``atom`` arrival, 2 the free-running counter of the ``red`` arrival.
CONTROL_WORDS = 4
#: What one call adds to the ``red`` counter, whatever its grid (at most 128 CTAs).
GRID_STEP = 128
GRID_SHIFT = 7
assert GRID_STEP == 1 << GRID_SHIFT and GRID_STEP >= MAX_TOKENS * CLUSTER


def grid_shift(max_tokens: int = MAX_TOKENS) -> int:
    """``log2`` of what one call adds to the ``red`` counter in a ``max_tokens`` layout.

    The smallest power of two of at least the layout's largest grid
    (``max_tokens * CLUSTER`` CTAs): ``GRID_SHIFT`` for ``MAX_TOKENS``.
    """
    return (max_tokens * CLUSTER - 1).bit_length()


assert grid_shift(MAX_TOKENS) == GRID_SHIFT


def has_layout(max_tokens: int, ranks: int) -> bool:
    """Whether a workspace of a group of ``ranks`` can have the ``max_tokens`` layout.

    ``LAYOUT_RANK_COUNTS``'s layouts, and at TP8 the ``TP8_MAX_TOKENS`` one.
    """
    return ranks in LAYOUT_RANK_COUNTS.get(max_tokens, ()) or (
        ranks == 8 and max_tokens == TP8_MAX_TOKENS
    )


def default_max_tokens(ranks: int) -> int:
    """The layout of a group of ``ranks`` unless one is asked for: ``TP8_MAX_TOKENS`` at TP8, else ``MAX_TOKENS``."""
    return TP8_MAX_TOKENS if ranks == 8 else MAX_TOKENS


def kernel_cluster(num_tokens: int, ranks: int) -> int:
    """CTAs per token of the built-in split whose summation order this kernel's build for a
    ``num_tokens``-token call reproduces: the cluster of 8 at TP8 up to ``CLUSTER8_TOKENS``
    tokens; one CTA per token above it (the ``flat`` build) and at TP4 (``flat_sum``)."""
    return CLUSTER if ranks == 8 and num_tokens <= CLUSTER8_TOKENS else 1


#: Bytes one ``push`` value occupies in a receiving CTA (one 16-byte ``st.async``).
_PUSH_BYTES = 16


@dataclasses.dataclass(frozen=True)
class Transport:
    """One combination of the transport choices (module docstring)."""

    publish: str = "multicast"
    arrival: str = "red"
    reduction: str = "warp"
    trigger: str = "late"
    #: ``index_prefetch`` (the ``tep8_finalize_transport_64`` lever's INDEX_PREFETCH): each thread
    #: loads its token's eight row-map entries before ``griddepcontrol.wait`` and issues the
    #: expert-row loads from them right after it, beside a second, post-wait load of the same
    #: entries; a slot whose entry changed (the pre-wait value was stale) has its row loaded again
    #: from the post-wait entry, so every value used is the post-wait one: bit for bit today's.
    #: It takes the row-map round trip off the chain wait -> row map -> rows -> norms -> publish.
    prefetch: bool = False
    #: ``norm_early`` (the ``tep8_finalize_transport_64`` lever's NORM_EARLY):
    #: the norm gain -- an immutable weight, already read with ``.nc`` -- is loaded before
    #: ``griddepcontrol.wait`` instead of after the expert rows, so its latency overlaps the dependency
    #: wait. Load placement only: the same values, the same bits.
    norm_early: bool = False
    #: ``skip_empty`` (the ``tep8_finalize_transport_64`` lever's SKIP_EMPTY):
    #: the warp reduction of a slot this rank does not hold is skipped. Such a slot's row words are
    #: zeros, so its sum of squares is +0 on every lane and its reduction is +0 either way; the branch
    #: is CTA-uniform (one token per CTA). The same bits.
    skip_empty: bool = False
    #: Timer stamps (measurement only; 0 = none): the device address of an int64 buffer of
    #: ``16 * grid`` entries; thread 0 of CTA ``b`` writes ``%globaltimer`` at stage ``i``
    #: (``STAMP_STAGES``) into entry ``16 b + 2 i`` (entry ``16 b + 2 i + 1`` holds a word the
    #: stage produced, which keeps the stamp behind it). A compile-time constant.
    stamps: int = 0
    #: ``sparse``: the call also takes ``srcmask`` (int32 per token, bit ``p``
    #: set when rank ``p`` holds one of the token's 8 slots; the step's ring-buddy placement, identical on every rank).
    #: A rank publishes a token's partial only when its own bit is set, polls only the set peers' slots (an absent
    #: peer's words are +0, the partial that peer would have published: a rank without a slot computes +0 and
    #: clears -0) and writes the sentinel back only into the slots it consumed; the rank-order FP32 sum still adds
    #: every rank's words, so the result is the served one bit for bit whenever the mask contains every rank that
    #: holds a slot. Sender and receiver read the SAME mask, so every polled slot is published and every published
    #: slot is consumed.
    sparse: bool = False

    def __post_init__(self):
        choices = {
            "publish": ("multicast", "unicast"),
            "arrival": ("red", "atom"),
            "reduction": ("warp", "push", "pull"),
            "trigger": ("late", "entry"),
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"Transport.{name} must be one of {allowed}")
        if not isinstance(self.prefetch, bool):
            raise ValueError("Transport.prefetch must be a bool")
        if not isinstance(self.norm_early, bool) or not isinstance(self.skip_empty, bool):
            raise ValueError("Transport.norm_early and Transport.skip_empty must be bools")
        if not isinstance(self.sparse, bool):
            raise ValueError("Transport.sparse must be a bool")
        if not isinstance(self.stamps, int) or self.stamps < 0 or self.stamps % 8:
            raise ValueError("Transport.stamps must be 0 or an 8-byte-aligned device address")

    def label(self) -> str:
        base = f"{self.publish}/{self.arrival}/{self.reduction}/{self.trigger}"
        return (
            base
            + ("/prefetch" if self.prefetch else "")
            + ("/norm_early" if self.norm_early else "")
            + ("/skip_empty" if self.skip_empty else "")
            + ("/sparse" if self.sparse else "")
            + ("/stamps" if self.stamps else "")
        )


#: The stages ``Transport.stamps`` records, in order (entry ``i`` of a CTA's eight).
STAMP_STAGES = (
    "entry",  # kernel start (before the cluster setup and the dependency wait)
    "dep wait",  # griddepcontrol.wait returned
    "rows",  # the row map and the eight expert rows arrived (the slot sums of squares computed)
    "norms",  # the cluster's slot norms exchanged and summed (after the CTA barrier)
    "publish",  # this rank's partial stored to the multicast slot
    "poll",  # every peer's words arrived
    "store",  # the sum stored
    "exit",  # after the late trigger / exit barrier
)


#: The transport ``finalize_transport`` installs. ``configure``'s ``trigger`` ``entry`` (the
#: ``finalize_entry_trigger`` lever) moves its dependent-launch trigger to right after this kernel's
#: own ``griddepcontrol.wait`` (module docstring), so the unpool's split-K GEMM launches and stages
#: its weight while this kernel waits for its peers; ``late``, the default, is the built-in's place.
#: Every value is the same either way: only where the dependents may launch moves.
DEFAULT = Transport()
#: The same transport with the trigger at kernel entry.
ENTRY_TRIGGER = Transport(trigger="entry")


#: ``configure``'s ``tep8_chunked`` (the ``tep8_finalize_transport_64`` lever's CHUNKED): a TP8
#: workspace also exposes ``finalize_chunked``, so the built-in MoE forward hands its calls of
#: 129..``_finalize_ar_max_tokens`` tokens (17..64 requests at K = 7; 512 under
#: ``MUSESPARK_OPEN_FUSED_FINALIZE_AR_CHUNKED``) to this transport as consecutive calls of at most
#: ``TP8_MAX_TOKENS`` tokens, evenly split, instead of the unfused FP32 combine + BF16 cast +
#: all-reduce it runs for a workspace without one. Off: no ``finalize_chunked`` attribute (the
#: built-in forward's unfused path above 128 tokens, as before). Same precision either way (BF16
#: partials, FP32 rank-order sum); the unfused path's cross-rank summation order is the all-reduce's,
#: so this is order-only against it.
TP8_CHUNKED = False
#: ``configure``'s ``tep8_two_phase_min_tokens`` (the lever's TWO_PHASE_MIN_TOKENS; 0 off): TP8 calls of that many
#: tokens up to ``finalize_two_phase.MAX_TOKENS`` (256) run the two-phase finalize (``finalize_two_phase``, ported from
#: the TEP16 target's B(ii)): each rank reduces its 512 columns of every token in rank order and multicasts the sums,
#: instead of every rank pulling all seven peers' partials. The same arithmetic as this transport's builds (cluster-8 up
#: to 16 tokens, flat above), so the same bits by another route (checked on 8 ranks).
TP8_TWO_PHASE_MIN_TOKENS = 0


def chunk_counts(num_tokens: int, max_tokens: int) -> list:
    """The token counts of ``finalize_chunked``'s consecutive calls: ``ceil(num_tokens / max_tokens)``
    calls, evenly split (the first ``num_tokens % calls`` one token larger), so a 129..144-token call
    is two flat-build calls rather than one of ``max_tokens`` and a 1..16-token cluster-8 remainder."""
    calls = -(-int(num_tokens) // int(max_tokens))
    base, extra = divmod(int(num_tokens), calls)
    return [base + 1] * extra + [base] * (calls - extra)


def configure(
    *,
    tep8_max_tokens: int = 16,
    trigger: str = "late",
    index_prefetch: bool = False,
    tep8_chunked: bool = False,
    tep8_two_phase_min_tokens: int = 0,
    norm_early: bool = False,
    skip_empty: bool = False,
) -> None:
    """Set the TP8 workspace layout and the trigger of the transport ``finalize_transport`` builds.

    ``lever_settings.apply`` sets them from the model's plan before any install; a workspace
    built afterwards takes them (``FinalizeTransportWorkspace``'s defaults).

    Args:
        tep8_max_tokens: the token layout of a TP8 workspace (``TP8_MAX_TOKENS``): one of
            ``TP8_LAYOUTS`` (16, 32, 64 or 128). Above 16 its calls of
            17..``tep8_max_tokens`` tokens run the flat build.
        trigger: the dependent-launch trigger of ``DEFAULT``: ``"late"`` or ``"entry"``
            (an empty value is ``"late"``).
        index_prefetch: ``DEFAULT``'s ``prefetch`` (``Transport.prefetch``): the row map read
            before the dependency wait, verified after it.
        tep8_chunked: ``TP8_CHUNKED``: TP8 workspaces built afterwards serve the built-in's
            chunked calls (129.. tokens) as consecutive calls on this transport.
        norm_early: ``DEFAULT``'s ``norm_early`` (the lever's NORM_EARLY; ``Transport.norm_early``).
        skip_empty: ``DEFAULT``'s ``skip_empty`` (the lever's SKIP_EMPTY; ``Transport.skip_empty``).

    Raises:
        ValueError: if ``tep8_max_tokens`` is not one of ``TP8_LAYOUTS``, or ``trigger`` is not
            a ``Transport`` trigger.
    """
    global TP8_MAX_TOKENS, DEFAULT, TP8_CHUNKED, TP8_TWO_PHASE_MIN_TOKENS
    if not 0 <= int(tep8_two_phase_min_tokens) <= 256:
        raise ValueError(f"tep8_two_phase_min_tokens is 0..256, got {tep8_two_phase_min_tokens}")
    tokens = int(tep8_max_tokens)
    if tokens not in TP8_LAYOUTS:
        raise ValueError(
            f"finalize transport token cap {tokens}: one of {', '.join(map(str, TP8_LAYOUTS))}"
        )
    transport = Transport(
        trigger=str(trigger).strip() or "late",
        prefetch=bool(index_prefetch),
        norm_early=bool(norm_early),
        skip_empty=bool(skip_empty),
    )
    TP8_MAX_TOKENS = tokens
    DEFAULT = transport
    TP8_CHUNKED = bool(tep8_chunked)
    TP8_TWO_PHASE_MIN_TOKENS = int(tep8_two_phase_min_tokens)


try:
    from tensorrt_llm._torch.models import musespark_open_finalize_ar as _legacy
except ImportError:
    _legacy = None

HAS_CUTE_DSL = _legacy is not None and _legacy.HAS_CUTEDSL


if HAS_CUTE_DSL:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as cutlass_utils
    from cutlass import BFloat16, Float32, Int32, Int64, Uint32
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.runtime import make_ptr
    from cutlass.cutlass_dsl import T, dsl_user_op

    from tensorrt_llm._torch.models.musespark_open_finalize_ar import (
        _FOUR_WORDS,
        _arrive,
        _asm,
        _i64,
        _load_cluster_peer_f32,
        _load_control,
        _load_input_x4,
        _pack_bf16x2,
        _pack_publishable_bf16x2,
        _split_words,
        _store_control,
        _store_x4,
        _u32,
        _unpack_bf16x2,
        _zero_unless,
    )

    # Like the built-in helpers, every global access is a side-effecting asm
    # statement, so none moves above griddepcontrol.wait or merges across polls.

    @dsl_user_op
    def _poll_x4(address, enabled, o0, o1, o2, o3, *, loc=None, ip=None):
        """Relaxed system-scope 16-byte load when ``enabled``; else the given words, no access."""
        result = _asm(
            ir.Type.parse(_FOUR_WORDS),
            [_i64(address, loc, ip), _u32(enabled, loc, ip)]
            + [_u32(w, loc, ip) for w in (o0, o1, o2, o3)],
            "{\n.reg .pred p;\n.reg .b32 a, b, c, d;\n"
            "mov.b32 a, $6;\nmov.b32 b, $7;\nmov.b32 c, $8;\nmov.b32 d, $9;\n"
            "setp.ne.u32 p, $5, 0;\n"
            "@p ld.relaxed.sys.global.v4.b32 {a, b, c, d}, [$4];\n"
            "mov.b32 $0, a;\nmov.b32 $1, b;\nmov.b32 $2, c;\nmov.b32 $3, d;\n}",
            "=r,=r,=r,=r,l,r,r,r,r,r",
            loc,
            ip,
        )
        return _split_words(result, loc, ip)

    @dsl_user_op
    def _stale_bit(w0, w1, w2, w3, bit, *, loc=None, ip=None):
        """``bit`` while any of the four words is the sentinel, else 0.

        Integer operations only (no predicate registers, no branch): a word
        XOR the sentinel is zero exactly when it is the sentinel, so the
        unsigned minimum of the four is zero exactly when the slot is stale.
        """
        result = _asm(
            T.i32(),
            [_u32(w, loc, ip) for w in (w0, w1, w2, w3, bit)],
            "{\n.reg .b32 a, b, c, d;\n"
            "xor.b32 a, $1, 0x80000000;\nxor.b32 b, $2, 0x80000000;\n"
            "xor.b32 c, $3, 0x80000000;\nxor.b32 d, $4, 0x80000000;\n"
            "min.u32 a, a, b;\nmin.u32 c, c, d;\nmin.u32 a, a, c;\n"
            "set.eq.u32.u32 a, a, 0;\nand.b32 $0, a, $5;\n}",
            "=r,r,r,r,r,r",
            loc,
            ip,
            side_effects=False,
        )
        return Uint32(result)

    # The predecessor grids' outputs (expert rows, row map, routing weights) are
    # read with coherent ``ld.global``, not ``ld.global.nc``: ``.nc`` promises the
    # data is read-only for the kernel's whole lifetime, which a programmatic
    # dependent launch breaks (the producer may still be writing until this
    # kernel's dependency wait), and ``ptxas`` takes the promise at its word and
    # may schedule such a load above ``griddepcontrol.wait``. Only the norm gain,
    # a weight, keeps ``.nc``.

    @dsl_user_op
    def _load_s32(address, *, loc=None, ip=None):
        result = _asm(T.i32(), [_i64(address, loc, ip)], "ld.global.b32 $0, [$1];", "=r,l", loc, ip)
        return Int32(result)

    @dsl_user_op
    def _load_f32(address, *, loc=None, ip=None):
        result = _asm(T.f32(), [_i64(address, loc, ip)], "ld.global.f32 $0, [$1];", "=f,l", loc, ip)
        return Float32(result)

    @dsl_user_op
    def _load_row_x4(address, enabled, *, loc=None, ip=None):
        """Coherent 16-byte row load; yields zeros without touching memory when disabled."""
        result = _asm(
            ir.Type.parse(_FOUR_WORDS),
            [_i64(address, loc, ip), _u32(enabled, loc, ip)],
            "{\n.reg .pred p;\n.reg .b32 a, b, c, d;\n"
            "mov.b32 a, 0;\nmov.b32 b, 0;\nmov.b32 c, 0;\nmov.b32 d, 0;\n"
            "setp.ne.u32 p, $5, 0;\n"
            "@p ld.global.v4.b32 {a, b, c, d}, [$4];\n"
            "mov.b32 $0, a;\nmov.b32 $1, b;\nmov.b32 $2, c;\nmov.b32 $3, d;\n}",
            "=r,=r,=r,=r,l,r",
            loc,
            ip,
        )
        return _split_words(result, loc, ip)

    @dsl_user_op
    def _reload_row_x4(address, load, replace, o0, o1, o2, o3, *, loc=None, ip=None):
        """``index_prefetch``'s correction: the given words unless ``replace``; then the coherent
        16-byte row load when ``load``, else zeros (the default path's words for that slot)."""
        result = _asm(
            ir.Type.parse(_FOUR_WORDS),
            [_i64(address, loc, ip), _u32(load, loc, ip), _u32(replace, loc, ip)]
            + [_u32(w, loc, ip) for w in (o0, o1, o2, o3)],
            "{\n.reg .pred p, q;\n.reg .b32 a, b, c, d;\n"
            "mov.b32 a, $7;\nmov.b32 b, $8;\nmov.b32 c, $9;\nmov.b32 d, $10;\n"
            "setp.ne.u32 q, $6, 0;\n"
            "@q mov.b32 a, 0;\n@q mov.b32 b, 0;\n@q mov.b32 c, 0;\n@q mov.b32 d, 0;\n"
            "setp.ne.u32 p, $5, 0;\n"
            "@p ld.global.v4.b32 {a, b, c, d}, [$4];\n"
            "mov.b32 $0, a;\nmov.b32 $1, b;\nmov.b32 $2, c;\nmov.b32 $3, d;\n}",
            "=r,=r,=r,=r,l,r,r,r,r,r,r",
            loc,
            ip,
        )
        return _split_words(result, loc, ip)

    @dsl_user_op
    def _stamp(address, after, *, loc=None, ip=None):
        """Measurement only: ``%globaltimer`` into the int64 at ``address`` and ``after`` (a
        word the stage produced, so the stamp is not taken before it exists) into the next."""
        _asm(
            None,
            [_i64(address, loc, ip), _u32(after, loc, ip)],
            "{\n.reg .b64 g;\n.reg .b32 x;\nmov.b32 x, $1;\n"
            "mov.u64 g, %globaltimer;\nst.global.u64 [$0], g;\nst.global.u32 [$0+8], x;\n}",
            "l,r",
            loc,
            ip,
        )

    @dsl_user_op
    def _reset_x4(address, enabled, *, loc=None, ip=None):
        """The built-in reset (the sentinel into a consumed slot, ``st.global``) when ``enabled``."""
        _asm(
            None,
            [_i64(address, loc, ip), _u32(enabled, loc, ip)],
            "{\n.reg .pred p;\n.reg .b32 s;\nmov.b32 s, 0x80000000;\n"
            "setp.ne.u32 p, $1, 0;\n"
            "@p st.global.v4.b32 [$0], {s, s, s, s};\n}",
            "l,r",
            loc,
            ip,
        )

    @dsl_user_op
    def _store_peer_x4_if(address, enabled, w0, w1, w2, w3, *, loc=None, ip=None):
        """The built-in unicast publication (``st.relaxed.sys.v4``) when ``enabled``."""
        _asm(
            None,
            [_i64(address, loc, ip), _u32(enabled, loc, ip)]
            + [_u32(w, loc, ip) for w in (w0, w1, w2, w3)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\n"
            "@p st.relaxed.sys.global.v4.b32 [$0], {$2, $3, $4, $5};\n}",
            "l,r,r,r,r,r",
            loc,
            ip,
        )

    @dsl_user_op
    def _store_multicast_x4(address, w0, w1, w2, w3, *, loc=None, ip=None):
        """16-byte store to a multicast address: the fabric writes it to every member."""
        _asm(
            None,
            [_i64(address, loc, ip)] + [_u32(w, loc, ip) for w in (w0, w1, w2, w3)],
            "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r",
            loc,
            ip,
        )

    @dsl_user_op
    def _store_multicast_x4_if(address, enabled, w0, w1, w2, w3, *, loc=None, ip=None):
        """``_store_multicast_x4`` when ``enabled`` (sparse: a token this rank holds no slot of publishes nothing)."""
        _asm(
            None,
            [_i64(address, loc, ip), _u32(enabled, loc, ip)]
            + [_u32(w, loc, ip) for w in (w0, w1, w2, w3)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\n"
            "@p st.global.v4.b32 [$0], {$2, $3, $4, $5};\n}",
            "l,r,r,r,r,r",
            loc,
            ip,
        )

    @dsl_user_op
    def _red_add(address, amount, *, loc=None, ip=None):
        """Add ``amount`` to an arrival counter; nothing waits for the result."""
        _asm(
            None,
            [_i64(address, loc, ip), _u32(amount, loc, ip)],
            "red.relaxed.gpu.global.add.u32 [$0], $1;",
            "l,r",
            loc,
            ip,
        )

    @dsl_user_op
    def _float_bits(value, *, loc=None, ip=None):
        """The int32 with the same bit pattern as an FP32 value."""
        bits = llvm.inline_asm(
            T.i32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
        return Int32(bits)

    class LamportExchange:
        """The publish / poll half of the transport, on one rank's 16-byte column vector.

        Kept apart from the finalize so that a producer that computes the BF16
        partial itself (an expert kernel's last epilogue) can publish into and
        poll the same workspace: it calls ``publish`` with its four sanitized
        words, then ``poll``, then ``retire``, and owns everything else. The
        caller supplies the call's buffer (``buffer_parity``) and keeps the
        module's ownership rules: one writer and one reader per slot per call.
        """

        ranks: int
        multicast: bool
        #: One source rank's slab of one buffer; a wider layout sets its own.
        slab_bytes: int = SLAB_BYTES

        def slot_offset(self, token, column):
            """Byte offset of ``(token, column vector)`` inside one source slab."""
            return (Int64(token) * HIDDEN + Int64(column)) * 2

        def slab_offset(self, buffer, source):
            """Byte offset of ``source``'s slab of ``buffer`` in a receive area."""
            return (Int64(buffer) * self.ranks + Int64(source)) * self.slab_bytes

        def publish(self, own, buffer, slot, rank, mcast, peers):
            """Store this rank's four words into slot ``rank`` of every rank's buffer."""
            # A plain method (unrolled while tracing): Python control flow only.
            own_slab = self.slab_offset(buffer, rank)
            if self.multicast:
                _store_multicast_x4(mcast.toint() + own_slab + slot, own[0], own[1], own[2], own[3])
            else:
                for p in range(self.ranks):
                    _store_peer_x4_if(
                        peers[p].toint() + own_slab + slot,
                        Uint32(rank != p),
                        own[0],
                        own[1],
                        own[2],
                        own[3],
                    )

        @cute.jit
        def poll(
            self,
            values: cute.Tensor,
            own0: Uint32,
            own1: Uint32,
            own2: Uint32,
            own3: Uint32,
            buffer: Int64,
            slot: Int64,
            rank: Int32,
            receive: Int64,
        ):
            """Fill ``values[p, 0..3]`` with every rank's words; this rank's are ``own``.

            Bit ``p`` of ``stale`` is set while rank ``p``'s slot may still hold a
            sentinel word: every peer's bit at first, never this rank's. Each
            round reads exactly the slots whose bit is set, all loads in flight
            (one predicated load per slot; a slot whose bit is clear keeps its
            words), then recomputes the bits from the words. The first round is
            the loop's first iteration, so its loads are scheduled like every
            other round's: all of them before any of their words is tested.
            """
            for p in cutlass.range_constexpr(self.ranks):
                values[p, 0] = own0
                values[p, 1] = own1
                values[p, 2] = own2
                values[p, 3] = own3
            stale = Uint32((1 << self.ranks) - 1) & ~(Uint32(1) << Uint32(rank))
            while stale != Uint32(0):
                polled = stale
                for p in cutlass.range_constexpr(self.ranks):
                    address = receive + (Int64(buffer) * self.ranks + p) * self.slab_bytes + slot
                    v0, v1, v2, v3 = _poll_x4(
                        address,
                        (polled >> Uint32(p)) & Uint32(1),
                        values[p, 0],
                        values[p, 1],
                        values[p, 2],
                        values[p, 3],
                    )
                    values[p, 0] = v0
                    values[p, 1] = v1
                    values[p, 2] = v2
                    values[p, 3] = v3
                stale = Uint32(0)
                for p in cutlass.range_constexpr(self.ranks):
                    stale = stale | _stale_bit(
                        values[p, 0], values[p, 1], values[p, 2], values[p, 3], Uint32(1 << p)
                    )

        def retire(self, buffer, slot, rank, receive):
            """Write the sentinel back into every peer slot this thread consumed."""
            for p in range(self.ranks):
                address = receive + (Int64(buffer) * self.ranks + p) * self.slab_bytes + slot
                _reset_x4(address, Uint32(rank != p))

        def publish_masked(self, own, buffer, slot, rank, mcast, peers, has):
            """``publish`` when ``has`` (this rank's bit of the token's source mask), else no store."""
            own_slab = self.slab_offset(buffer, rank)
            if self.multicast:
                _store_multicast_x4_if(
                    mcast.toint() + own_slab + slot, has, own[0], own[1], own[2], own[3]
                )
            else:
                for p in range(self.ranks):
                    _store_peer_x4_if(
                        peers[p].toint() + own_slab + slot,
                        Uint32(rank != p) & has,
                        own[0],
                        own[1],
                        own[2],
                        own[3],
                    )

        @cute.jit
        def poll_masked(
            self,
            values: cute.Tensor,
            own0: Uint32,
            own1: Uint32,
            own2: Uint32,
            own3: Uint32,
            buffer: Int64,
            slot: Int64,
            rank: Int32,
            receive: Int64,
            mask: Uint32,
        ):
            """``poll`` over the mask's peers only: ``values[p]`` is this rank's words at ``p == rank``, the
            polled words of a peer in the mask, and +0 words for a peer outside it (no access)."""
            for p in cutlass.range_constexpr(self.ranks):
                keep = ((mask >> Uint32(p)) & Uint32(1)) | Uint32(rank == p)
                select = Uint32(0) - keep
                values[p, 0] = own0 & select
                values[p, 1] = own1 & select
                values[p, 2] = own2 & select
                values[p, 3] = own3 & select
            stale = mask & Uint32((1 << self.ranks) - 1) & ~(Uint32(1) << Uint32(rank))
            while stale != Uint32(0):
                polled = stale
                for p in cutlass.range_constexpr(self.ranks):
                    address = receive + (Int64(buffer) * self.ranks + p) * self.slab_bytes + slot
                    v0, v1, v2, v3 = _poll_x4(
                        address,
                        (polled >> Uint32(p)) & Uint32(1),
                        values[p, 0],
                        values[p, 1],
                        values[p, 2],
                        values[p, 3],
                    )
                    values[p, 0] = v0
                    values[p, 1] = v1
                    values[p, 2] = v2
                    values[p, 3] = v3
                stale = Uint32(0)
                for p in cutlass.range_constexpr(self.ranks):
                    stale = stale | _stale_bit(
                        values[p, 0], values[p, 1], values[p, 2], values[p, 3], Uint32(1 << p)
                    )

        def retire_masked(self, buffer, slot, rank, receive, mask):
            """``retire`` of the slots ``poll_masked`` consumed (the mask's peers) only."""
            for p in range(self.ranks):
                address = receive + (Int64(buffer) * self.ranks + p) * self.slab_bytes + slot
                _reset_x4(address, Uint32(rank != p) & ((mask >> Uint32(p)) & Uint32(1)))

    class _FinalizeTransportKernel(LamportExchange):
        """The built-in cluster-8 finalize arithmetic on this module's transport.

        CTA ``b`` handles token ``b // 8`` and the ``b % 8``-th 512-column slice;
        each thread owns one 16-byte column vector of that slice for all 8
        slots -- the built-in kernel's map. ``ranks`` is the TP size; at TP4 the
        slot sums are added flat (``flat_sum``, the built-in cluster-1 order).
        ``max_tokens`` is the receive-area layout (the slab per source rank and
        the arrival counter's step); every statement on a token's values is the
        same in every layout. ``flat`` builds the TP8 kernel of the calls above
        ``CLUSTER8_TOKENS`` tokens, adding the slot sums flat as the built-in TP8
        kernel does at those counts.
        """

        def __init__(
            self,
            transport: Transport,
            pdl: bool,
            ranks: int = 8,
            max_tokens: int = MAX_TOKENS,
            flat: bool = False,
        ):
            if ranks not in RANK_COUNTS:
                raise ValueError(f"the finalize transport serves {RANK_COUNTS} ranks, got {ranks}")
            if not has_layout(max_tokens, ranks):
                raise ValueError(
                    f"the finalize transport has no {max_tokens}-token layout at {ranks} ranks"
                )
            self.ranks = ranks
            self.slab_bytes = slab_bytes(max_tokens)
            self.grid_shift = grid_shift(max_tokens)
            self.grid_step = 1 << self.grid_shift
            # The built-in TP4 kernel runs one CTA per token and adds its warps' sums
            # from +0 in warp order; TP8's cluster of 8 adds per-CTA totals. ``flat`` builds
            # the TP8 kernel of 17..max_tokens-token calls, where the built-in TP8 kernel also
            # runs one CTA per token (the same 16 warps, the same column map).
            self.flat_sum = ranks == 4 or flat
            self.cluster = CLUSTER
            self.threads = THREADS
            self.warps = THREADS // 32
            self.multicast = transport.publish == "multicast"
            self.atom = transport.arrival == "atom"
            self.push = transport.reduction == "push"
            self.warp_push = transport.reduction == "warp"
            self.entry_trigger = transport.trigger == "entry"
            self.prefetch = transport.prefetch
            self.norm_early = transport.norm_early
            self.skip_empty = transport.skip_empty
            self.sparse = transport.sparse
            self.stamps = int(transport.stamps)
            self.pdl = pdl

        def select_row(self, indices, rows, token, k):
            """The expert row of slot ``(token, k)`` and whether this rank holds it.

            The routing metadata contract of ``expert_rows``: ``indices`` is the
            ``[tokens, 8]`` int32 row map of the expert op (TRTLLM-gen's, or
            the persistent experts' slot map); a slot is this rank's when
            ``routed_row_valid`` (``0 <= index < rows``).
            """
            index = _load_s32(indices.toint() + (Int64(token) * TOP_K + k) * 4)
            return index, Uint32(_expert_rows.routed_row_valid(index, rows))

        @cute.jit
        def __call__(
            self,
            gemm: cute.Pointer,
            indices: cute.Pointer,
            weights: cute.Pointer,
            norm: cute.Pointer,
            out: cute.Pointer,
            srcmask: cute.Pointer,
            control: cute.Pointer,
            receive: cute.Pointer,
            mcast: cute.Pointer,
            peer0: cute.Pointer,
            peer1: cute.Pointer,
            peer2: cute.Pointer,
            peer3: cute.Pointer,
            peer4: cute.Pointer,
            peer5: cute.Pointer,
            peer6: cute.Pointer,
            peer7: cute.Pointer,
            rows: Int32,
            row_stride: Int32,
            tokens: Int32,
            rank: Int32,
            eps: Float32,
            dry: Int32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                gemm,
                indices,
                weights,
                norm,
                out,
                srcmask,
                control,
                receive,
                mcast,
                peer0,
                peer1,
                peer2,
                peer3,
                peer4,
                peer5,
                peer6,
                peer7,
                rows,
                row_stride,
                tokens,
                rank,
                eps,
                dry,
            ).launch(
                grid=[tokens * self.cluster, 1, 1],
                block=[self.threads, 1, 1],
                cluster=[self.cluster, 1, 1],
                smem=2048,
                stream=stream,
                use_pdl=self.pdl,
            )

        @cute.kernel
        def kernel(
            self,
            gemm: cute.Pointer,
            indices: cute.Pointer,
            weights: cute.Pointer,
            norm: cute.Pointer,
            out: cute.Pointer,
            srcmask: cute.Pointer,
            control: cute.Pointer,
            receive: cute.Pointer,
            mcast: cute.Pointer,
            peer0: cute.Pointer,
            peer1: cute.Pointer,
            peer2: cute.Pointer,
            peer3: cute.Pointer,
            peer4: cute.Pointer,
            peer5: cute.Pointer,
            peer6: cute.Pointer,
            peer7: cute.Pointer,
            rows: Int32,
            row_stride: Int32,
            tokens: Int32,
            rank: Int32,
            eps: Float32,
            dry: Int32,
        ):
            peers = (peer0, peer1, peer2, peer3, peer4, peer5, peer6, peer7)
            tid = cute.arch.thread_idx()[0]
            block = cute.arch.block_idx()[0]
            blocks = cute.arch.grid_dim()[0]
            token = block // self.cluster
            crank = block % self.cluster
            column = (crank * self.threads + tid) * VECTOR
            lane = tid % 32
            warp = tid // 32

            smem = cutlass_utils.SmemAllocator()
            snapshot = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
            warp_sums = smem.allocate_tensor(
                Float32, cute.make_layout((self.warps * TOP_K,)), byte_alignment=16
            )
            cta_sums = smem.allocate_tensor(Float32, cute.make_layout((TOP_K,)), byte_alignment=16)
            sums = smem.allocate_tensor(Float32, cute.make_layout((TOP_K,)), byte_alignment=16)
            recv = smem.allocate_tensor(
                Float32, cute.make_layout((CLUSTER * TOP_K * 4,)), byte_alignment=16
            )
            bar = smem.allocate_tensor(cutlass.Uint64, cute.make_layout((1,)), byte_alignment=8)

            # A dry launch only makes the driver load the module.
            if dry == 0:
                stamp_base = None
                if cutlass.const_expr(self.stamps != 0):
                    stamp_base = Int64(self.stamps) + Int64(block) * 128
                    if tid == 0:
                        _stamp(stamp_base, Uint32(block))
                if cutlass.const_expr(self.push or self.warp_push):
                    # The receive mbarrier, visible cluster-wide before any peer
                    # sends (no global memory is touched before the wait).
                    if tid == 0:
                        cute.arch.mbarrier_init(bar.iterator, 1)
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bar.iterator,
                            self.warps * CLUSTER * TOP_K * 4
                            if self.warp_push
                            else CLUSTER * TOP_K * _PUSH_BYTES,
                        )
                    cute.arch.mbarrier_init_fence()
                    cute.arch.barrier()
                    cute.arch.cluster_arrive_relaxed()
                    cute.arch.cluster_wait()
                # index_prefetch: the row map before the dependency wait (possibly stale: every
                # entry is read again after the wait and a changed one reloads its row).
                early_index = []
                if cutlass.const_expr(self.prefetch):
                    for k in cutlass.range_constexpr(TOP_K):
                        early_index.append(self.select_row(indices, rows, token, k)[0])
                # norm_early: the norm gain is an immutable weight (``.nc``), safe to read before the wait.
                norm_words = None
                if cutlass.const_expr(self.norm_early):
                    norm_words = _load_input_x4(norm.toint() + Int64(column) * 2, Uint32(1))
                if cutlass.const_expr(self.pdl):
                    cute.arch.griddepcontrol_wait()
                    if cutlass.const_expr(self.entry_trigger):
                        cute.arch.griddepcontrol_launch_dependents()
                if cutlass.const_expr(self.stamps != 0):
                    if tid == 0:
                        _stamp(stamp_base + 16, Uint32(block))
                # sparse: the token's source mask (the placement's, written before FC1 started; read after the
                # wait like the row map, issued first so it is in flight with the row loads).
                mask = Uint32(0)
                has = Uint32(0)
                if cutlass.const_expr(self.sparse):
                    mask = Uint32(_load_s32(srcmask.toint() + Int64(token) * 4))
                    has = (mask >> Uint32(rank)) & Uint32(1)

                # Selected rows and routing weights; invalid slots read nothing.
                selection = Int64(token) * TOP_K
                gemm_address = gemm.toint()
                row_index = []
                row_valid = []
                row_weight = []
                row_words = []
                if cutlass.const_expr(self.prefetch):
                    # The rows of the early entries first, then the entries again (all in flight
                    # together), then a slot whose entry changed reloads (or clears) its words.
                    for k in cutlass.range_constexpr(TOP_K):
                        early_valid = Uint32(_expert_rows.routed_row_valid(early_index[k], rows))
                        offset = _expert_rows.routed_row_offset(
                            Int64(early_index[k]), Int64(row_stride), Int64(column)
                        )
                        row_words.append(_load_row_x4(gemm_address + offset * 2, early_valid))
                    for k in cutlass.range_constexpr(TOP_K):
                        index, valid = self.select_row(indices, rows, token, k)
                        row_index.append(index)
                        row_valid.append(valid)
                        row_weight.append(_load_f32(weights.toint() + (selection + k) * 4))
                    for k in cutlass.range_constexpr(TOP_K):
                        changed = Uint32(row_index[k] != early_index[k])
                        offset = _expert_rows.routed_row_offset(
                            Int64(row_index[k]), Int64(row_stride), Int64(column)
                        )
                        w0, w1, w2, w3 = _reload_row_x4(
                            gemm_address + offset * 2,
                            row_valid[k] & changed,
                            changed,
                            row_words[k][0],
                            row_words[k][1],
                            row_words[k][2],
                            row_words[k][3],
                        )
                        row_words[k] = (w0, w1, w2, w3)
                else:
                    for k in cutlass.range_constexpr(TOP_K):
                        index, valid = self.select_row(indices, rows, token, k)
                        row_index.append(index)
                        row_valid.append(valid)
                        row_weight.append(_load_f32(weights.toint() + (selection + k) * 4))
                        offset = _expert_rows.routed_row_offset(
                            Int64(index), Int64(row_stride), Int64(column)
                        )
                        address = gemm_address + offset * 2
                        row_words.append(_load_row_x4(address, valid))
                if cutlass.const_expr(not self.norm_early):
                    norm_words = _load_input_x4(norm.toint() + Int64(column) * 2, Uint32(1))

                # This call's buffer, then this CTA's arrival.
                control_address = control.toint()
                if tid == 0:
                    if cutlass.const_expr(self.atom):
                        current = _load_control(control_address)
                        snapshot[0] = Int32(current)
                        previous = _arrive(control_address + 4, Uint32(blocks - 1))
                        if previous == Uint32(blocks - 1):
                            _store_control(control_address, current ^ Uint32(1))
                    else:
                        counter = _load_control(control_address + 8)
                        snapshot[0] = Int32((counter >> Uint32(self.grid_shift)) & Uint32(1))
                        amount = Uint32(1)
                        if block == 0:
                            amount = Uint32(self.grid_step + 1) - Uint32(blocks)
                        _red_add(control_address + 8, amount)

                gains = []
                for w in cutlass.range_constexpr(4):
                    low, high = _unpack_bf16x2(norm_words[w])
                    gains.append(low + Float32(1.0))
                    gains.append(high + Float32(1.0))

                # Sum of squares of the scaled row, per slot (the built-in's statements).
                partials = []
                for k in cutlass.range_constexpr(TOP_K):
                    square_sum = Float32(0.0)
                    for w in cutlass.range_constexpr(4):
                        low, high = _unpack_bf16x2(row_words[k][w])
                        scaled_low = low * gains[2 * w]
                        scaled_high = high * gains[2 * w + 1]
                        square_sum = (
                            square_sum + scaled_low * scaled_low + scaled_high * scaled_high
                        )
                    if cutlass.const_expr(self.skip_empty):
                        # skip_empty: an off-rank slot's words are zeros, so its sum is +0 on every
                        # lane and its reduction +0; row_valid is per token, i.e. CTA-uniform.
                        reduced_sum = Float32(0.0)
                        if row_valid[k] != Uint32(0):
                            reduced_sum = cute.arch.warp_reduction_sum(square_sum)
                        partials.append(reduced_sum)
                    else:
                        partials.append(cute.arch.warp_reduction_sum(square_sum))
                if cutlass.const_expr(self.stamps != 0):
                    if tid == 0:
                        _stamp(stamp_base + 32, _float_bits(partials[TOP_K - 1]))
                if cutlass.const_expr(self.warp_push):
                    # Each warp's 8 slot sums (lane 0's, as the built-in stores
                    # them) into row (crank, warp) of every cluster CTA, this one
                    # included: lane c sends to CTA c, slots 0-3 and 4-7.
                    sent = []
                    for k in cutlass.range_constexpr(TOP_K):
                        sent.append(_float_bits(cute.arch.shuffle_sync(partials[k], 0)))
                    if lane < self.cluster:
                        row = recv.iterator + (crank * self.warps + warp) * TOP_K
                        cute.arch.store_async_dsmem(
                            row.align(16), (sent[0], sent[1], sent[2], sent[3]), bar.iterator, lane
                        )
                        cute.arch.store_async_dsmem(
                            (row + 4).align(16),
                            (sent[4], sent[5], sent[6], sent[7]),
                            bar.iterator,
                            lane,
                        )
                    cute.arch.mbarrier_wait(bar.iterator, 0)
                    if tid < TOP_K:
                        total = Float32(0.0)
                        if cutlass.const_expr(self.flat_sum):
                            # The built-in TP4 order: one CTA's warps in order from +0.
                            for c in cutlass.range_constexpr(self.cluster):
                                for w in cutlass.range_constexpr(self.warps):
                                    total = total + recv[(c * self.warps + w) * TOP_K + tid]
                        else:
                            # The built-in TP8 order: per-CTA totals (warps in order
                            # from +0), then the cluster total (CTAs in order from +0).
                            for c in cutlass.range_constexpr(self.cluster):
                                cta_total = Float32(0.0)
                                for w in cutlass.range_constexpr(self.warps):
                                    cta_total = cta_total + recv[(c * self.warps + w) * TOP_K + tid]
                                total = total + cta_total
                        sums[tid] = total
                else:
                    if lane == 0:
                        for k in cutlass.range_constexpr(TOP_K):
                            warp_sums[warp * TOP_K + k] = partials[k]
                    cute.arch.barrier()
                    if tid < TOP_K:
                        total = Float32(0.0)
                        for w in cutlass.range_constexpr(self.warps):
                            total = total + warp_sums[w * TOP_K + tid]
                        if cutlass.const_expr(self.push):
                            # This CTA's total of slot `tid` into slot (crank, tid) of
                            # every cluster CTA, this one included.
                            target = recv.iterator + (crank * TOP_K + tid) * 4
                            for c in cutlass.range_constexpr(self.cluster):
                                cute.arch.store_async_dsmem(
                                    target.align(16),
                                    (_float_bits(total), Int32(0), Int32(0), Int32(0)),
                                    bar.iterator,
                                    c,
                                )
                        else:
                            cta_sums[tid] = total
                    if cutlass.const_expr(self.push):
                        cute.arch.mbarrier_wait(bar.iterator, 0)
                        if tid < TOP_K:
                            total = Float32(0.0)
                            for c in cutlass.range_constexpr(self.cluster):
                                total = total + recv[(c * TOP_K + tid) * 4]
                            sums[tid] = total
                    else:
                        # The built-in: release the totals to the cluster, then add
                        # all of them in cluster-rank order.
                        cute.arch.cluster_arrive()
                        cute.arch.cluster_wait()
                        if tid < TOP_K:
                            total = Float32(0.0)
                            for c in cutlass.range_constexpr(self.cluster):
                                total = total + _load_cluster_peer_f32(cta_sums.iterator + tid, c)
                            sums[tid] = total
                cute.arch.barrier()
                if cutlass.const_expr(self.stamps != 0):
                    if tid == 0:
                        _stamp(stamp_base + 48, _float_bits(sums[0]))

                # Normalize each slot, weight it, and accumulate in FP32.
                result = [Float32(0.0)] * VECTOR
                for k in cutlass.range_constexpr(TOP_K):
                    valid = Uint32(_expert_rows.routed_row_valid(row_index[k], rows))
                    scale = row_weight[k] * cute.math.rsqrt(sums[k] / Float32(HIDDEN) + eps)
                    scale = _zero_unless(scale, valid)
                    for w in cutlass.range_constexpr(4):
                        low, high = _unpack_bf16x2(row_words[k][w])
                        result[2 * w] = result[2 * w] + scale * (low * gains[2 * w])
                        result[2 * w + 1] = result[2 * w + 1] + scale * (high * gains[2 * w + 1])
                own = []
                for w in cutlass.range_constexpr(4):
                    own.append(_pack_publishable_bf16x2(result[2 * w], result[2 * w + 1]))

                # Publish, poll, retire.
                buffer = Int64(snapshot[0])
                slot = self.slot_offset(token, column)
                receive_address = receive.toint()
                if cutlass.const_expr(self.sparse):
                    self.publish_masked(own, buffer, slot, rank, mcast, peers, has)
                else:
                    self.publish(own, buffer, slot, rank, mcast, peers)
                if cutlass.const_expr(self.stamps != 0):
                    if tid == 0:
                        _stamp(stamp_base + 64, own[0])
                values = cute.make_rmem_tensor(cute.make_layout((self.ranks, 4)), Uint32)
                if cutlass.const_expr(self.sparse):
                    self.poll_masked(
                        values,
                        own[0],
                        own[1],
                        own[2],
                        own[3],
                        buffer,
                        slot,
                        rank,
                        receive_address,
                        mask,
                    )
                else:
                    self.poll(
                        values, own[0], own[1], own[2], own[3], buffer, slot, rank, receive_address
                    )
                if cutlass.const_expr(self.stamps != 0):
                    if tid == 0:
                        _stamp(stamp_base + 80, values[self.ranks - 1, 0])
                if cutlass.const_expr(self.sparse):
                    self.retire_masked(buffer, slot, rank, receive_address, mask)
                else:
                    self.retire(buffer, slot, rank, receive_address)

                # The built-in sum: every rank's partial in rank order, FP32 from +0.
                total_out = [Float32(0.0)] * VECTOR
                for p in cutlass.range_constexpr(self.ranks):
                    for w in cutlass.range_constexpr(4):
                        low, high = _unpack_bf16x2(values[p, w])
                        total_out[2 * w] = total_out[2 * w] + low
                        total_out[2 * w + 1] = total_out[2 * w + 1] + high
                packed = []
                for w in cutlass.range_constexpr(4):
                    packed.append(_pack_bf16x2(total_out[2 * w], total_out[2 * w + 1]))
                _store_x4(out.toint() + slot, packed[0], packed[1], packed[2], packed[3])
                if cutlass.const_expr(self.stamps != 0):
                    if tid == 0:
                        _stamp(stamp_base + 96, packed[0])

                if cutlass.const_expr(self.pdl and not self.entry_trigger):
                    cute.arch.griddepcontrol_launch_dependents()
                if cutlass.const_expr(not (self.push or self.warp_push)):
                    # Keep this CTA's shared memory alive until its cluster peers read it.
                    cute.arch.cluster_arrive()
                    cute.arch.cluster_wait()
                if cutlass.const_expr(self.stamps != 0):
                    if tid == 0:
                        _stamp(stamp_base + 112, packed[0])

    _POINTER_DTYPES = (
        BFloat16,  # gemm
        Int32,  # indices
        Float32,  # weights
        BFloat16,  # norm
        BFloat16,  # out
        Int32,  # srcmask (sparse only; any valid pointer otherwise)
        Uint32,  # control
        Uint32,  # receive
        Uint32,  # mcast
    ) + (Uint32,) * MAX_RANKS
    #: The built-in's assumptions: 4 bytes for the row map and the routing weights.
    _POINTER_ALIGNMENTS = (16, 4, 4, 16, 16, 4) + (16,) * (len(_POINTER_DTYPES) - 6)

    @functools.lru_cache(maxsize=32)
    def _compiled_kernel(
        device_index: int,
        transport: Transport,
        pdl: bool,
        ranks: int = 8,
        max_tokens: int = MAX_TOKENS,
        flat: bool = False,
    ):
        kernel = _FinalizeTransportKernel(transport, pdl, ranks, max_tokens, flat)
        with torch.cuda.device(device_index):
            stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            return cute.compile(
                kernel,
                *[
                    make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=align)
                    for dtype, align in zip(_POINTER_DTYPES, _POINTER_ALIGNMENTS)
                ],
                Int32(0),
                Int32(HIDDEN),
                Int32(1),
                Int32(0),
                Float32(1e-6),
                Int32(1),
                stream,
                options="--enable-tvm-ffi",
            )


#: ---- (fusion SPARSE-FIN R3, sf_v2) in-server sparse routing ----------------------------------------------------------
import collections as _collections
import os as _os
import threading as _threading
import time as _time

SPARSE_ENV = "MUSESPARK_OPEN_TEP8_FINALIZE_SPARSE"
SPARSE_MODE = _os.environ.get(SPARSE_ENV, "off").strip() or "off"
if SPARSE_MODE not in ("off", "on", "shadow"):
    raise ValueError(f"{SPARSE_ENV} must be off, on or shadow, got {SPARSE_MODE!r}")
SPARSE_MIN_ROWS = int(_os.environ.get(SPARSE_ENV + "_MIN_ROWS", "80"))
SPARSE_MAX_ROWS = int(_os.environ.get(SPARSE_ENV + "_MAX_ROWS", "128"))
#: e2p data_ptr -> (e2p tensor, srcmask tensor). The e2p tensor is held, so its address cannot be reused by another tensor while
#: it is registered: a lookup hit means ``indices`` is that table (or a view of it from its first element).
_SRCMASK_REG = _collections.OrderedDict()
_SRCMASK_REG_MAX = 8192
_ROUTES = _collections.Counter()


_LAST = [None]  # the latest registration not yet consumed by a finalize call: (e2p, srcmask, rows)


def register_srcmask(e2p, srcmask):
    """Called by the ring-buddy table program after it wrote ``e2p`` and ``srcmask`` for one call."""
    key = e2p.data_ptr()
    _SRCMASK_REG.pop(key, None)
    _SRCMASK_REG[key] = (e2p, srcmask)
    while len(_SRCMASK_REG) > _SRCMASK_REG_MAX:
        _SRCMASK_REG.popitem(last=False)
    _LAST[0] = (e2p, srcmask, e2p.numel() // TOP_K)


def _lookup_srcmask(indices, num_tokens):
    """(mask, how): the registered table ``indices`` is (``ptr``), else the latest unconsumed registration of the same row
    count (``seq``: the layer's table program runs right before its expert call and finalize, the expert op may hand the
    finalize its own row-map tensor); (None, reason) otherwise. Consumes the latest registration either way."""
    last, _LAST[0] = _LAST[0], None
    if indices.numel() != num_tokens * TOP_K:
        return None, "shape"
    e = _SRCMASK_REG.get(indices.data_ptr())
    if e is not None and e[1].numel() >= num_tokens:
        return e[1], "ptr"
    if last is not None and last[2] == num_tokens:
        return last[1], "seq"
    return None, "nomask"


def _route_log(rank, tokens, path):
    key = (int(tokens), path)
    _ROUTES[key] += 1
    if _ROUTES[key] == 1:
        print(
            f"SPARSEFIN_ROUTE rank {rank} tokens {tokens} path {path} first (mode {SPARSE_MODE}, rows "
            f"{SPARSE_MIN_ROWS}..{SPARSE_MAX_ROWS})",
            flush=True,
        )
    if sum(_ROUTES.values()) % 4096 == 0:
        print(
            f"SPARSEFIN_ROUTES rank {rank} "
            + " ".join(f"{t}:{p}:{n}" for (t, p), n in sorted(_ROUTES.items())),
            flush=True,
        )


def _shadow_reader(ws):
    s = torch.cuda.Stream(device=ws.device)
    last = None
    while True:
        _time.sleep(30)
        try:
            with torch.cuda.stream(s):
                v = torch.stack([ws._shadow_calls, ws._shadow_mism]).to("cpu", non_blocking=True)
            s.synchronize()
            cur = (int(v[0]), int(v[1]))
            if cur != last:
                print(
                    f"SPARSEFIN_SHADOW rank {ws.rank} calls {cur[0]} mismatched_elements {cur[1]}",
                    flush=True,
                )
                last = cur
        except Exception as exc:  # noqa: BLE001 - reader only
            print(f"SPARSEFIN_SHADOW_READER_ERROR rank {ws.rank} {exc!r}", flush=True)
            return


def _pdl_enabled() -> bool:
    return _legacy is not None and _legacy._pdl_enabled()


class FinalizeTransportWorkspace:
    """This transport's memory and state for one TP4 or TP8 group, in front of a built-in workspace.

    ``finalize`` has the built-in ``FinalizeIpcWorkspace.finalize`` signature and
    input contract: calls of 1..``max_tokens`` tokens run this module's kernel,
    calls of the wide workspace's range (``serve_wide_calls``, TP4) run its
    kernel, and every other call the wrapped built-in workspace (each has its
    own protocol state, so they interleave freely; every rank routes a call
    alike because the choice depends on ``num_tokens`` only). Construction is
    collective over the group (multicast allocation, sentinel fill, kernel
    compilation and a dry launch) and either succeeds on every rank or raises
    on every rank.

    The wrapped workspace is the TP8 fabric one (two trays) or the TP4 IPC one
    (one tray); the multicast transport uses fabric handles only when the group
    spans nodes, as the post-attention hop's does. ``max_tokens`` is the
    receive-area layout: ``MAX_TOKENS`` at TP8 or TP4, ``WIDE_MAX_TOKENS`` at
    TP4 only, ``TP8_MAX_TOKENS`` at TP8 only; by default ``default_max_tokens``
    (the TP8 one at TP8). A TP8 layout above ``CLUSTER8_TOKENS`` tokens also
    builds the ``flat`` kernel, which runs its calls of ``CLUSTER8_TOKENS + 1``
    ..``max_tokens`` tokens on the same receive area and counter. ``transport``
    is ``DEFAULT`` unless one is asked for.
    """

    def __init__(
        self,
        legacy,
        mapping: Mapping,
        transport: Optional[Transport] = None,
        max_tokens: Optional[int] = None,
    ):
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _make_mnnvl_mcast_buffer,
            _mnnvl_device_index,
            _mnnvl_workspace_all_succeeded,
        )

        if mapping.tp_size not in RANK_COUNTS:
            raise ValueError(
                f"the finalize transport serves TP{' or TP'.join(map(str, RANK_COUNTS))}, "
                f"got TP{mapping.tp_size}"
            )
        if transport is None:
            transport = DEFAULT
        if max_tokens is None:
            max_tokens = default_max_tokens(mapping.tp_size)
        if not has_layout(max_tokens, mapping.tp_size):
            raise ValueError(
                f"the finalize transport has no {max_tokens}-token layout at TP{mapping.tp_size}"
            )
        self.legacy = legacy
        self.transport = transport
        self.ranks = mapping.tp_size
        self.rank = mapping.tp_rank
        self.max_tokens = int(max_tokens)
        self.slab_bytes = slab_bytes(self.max_tokens)
        self.grid_step = 1 << grid_shift(self.max_tokens)
        #: The workspace of the calls above ``max_tokens`` (``serve_wide_calls``), or None.
        self.wide: Optional["FinalizeTransportWorkspace"] = None
        if self.ranks == 8 and TP8_CHUNKED:
            # ``TP8_CHUNKED``: the attribute the built-in MoE forward looks up for 129.. tokens.
            self.finalize_chunked = self._finalize_chunked
        self.pdl = _pdl_enabled()
        self.device = torch.device("cuda", _mnnvl_device_index(mapping))
        self._comm = _get_mnnvl_workspace_comm(mapping)
        error: Optional[BaseException] = None
        try:
            if not HAS_CUTE_DSL:
                raise RuntimeError("the CuTe DSL or the built-in finalize module is unavailable")
            if type(legacy) is not _legacy.FinalizeIpcWorkspace or legacy._closed:
                raise RuntimeError(f"expected an open FinalizeIpcWorkspace, got {type(legacy)!r}")
            if legacy._ranks != self.ranks:
                raise RuntimeError(
                    f"the wrapped workspace serves {legacy._ranks} ranks, the group {self.ranks}"
                )
            if self.ranks == 8 and not legacy._use_mnnvl:
                raise RuntimeError("the wrapped TP8 workspace is not the fabric one")
            if self.ranks == 4 and (legacy._use_mnnvl or mapping.is_multi_node()):
                raise RuntimeError("the wrapped TP4 workspace is not the single-tray IPC one")
            # Every call this workspace takes must be split by the built-in kernel the way the
            # build that runs it adds (``kernel_cluster``): checked at every token count, since a
            # TP8 layout above CLUSTER8_TOKENS spans both of the built-in's TP8 splits.
            for tokens in range(1, min(self.max_tokens, BUILTIN_MAX_TOKENS) + 1):
                if _legacy._cluster_for_tokens(tokens, self.ranks) != kernel_cluster(
                    tokens, self.ranks
                ):
                    raise RuntimeError(
                        f"the built-in TP{self.ranks} kernel does not split a {tokens}-token "
                        "call the way this kernel's order assumes"
                    )
            if torch.cuda.get_device_capability(self.device) != (10, 7):
                raise RuntimeError("the finalize transport runs on SM107 only")
            size = workspace_bytes(self.ranks, self.max_tokens)
            self._handle = _make_mnnvl_mcast_buffer(
                self._comm, size, mapping, mapping.is_multi_node()
            )
            words = size // 4
            self._uc = [
                self._handle.get_uc_buffer(peer, (words,), torch.int32, 0)
                for peer in range(self.ranks)
            ]
            self._mc = self._handle.get_mc_buffer((words,), torch.int32, 0)
            with torch.cuda.device(self.device):
                self._uc[self.rank].fill_(-(2**31))
                self.control = torch.zeros(CONTROL_WORDS, dtype=torch.int32, device=self.device)
                torch.cuda.synchronize(self.device)
        except Exception as exc:  # noqa: BLE001 - every failure must reach the agreement
            error = exc
        if not _mnnvl_workspace_all_succeeded(self._comm, error is None):
            raise RuntimeError(
                "finalize transport workspace failed on at least one rank"
                f"{f' (this rank: {error!r})' if error is not None else ''}"
            ) from error
        receive = self._uc[self.rank].data_ptr()
        peers = [t.data_ptr() for t in self._uc]
        self._fixed = (
            self.control.data_ptr(),
            receive,
            self._mc.data_ptr(),
            # Peer pointers past the group are never dereferenced.
            *(peers + [receive] * (MAX_RANKS - self.ranks)),
        )
        error = None
        try:
            self._compiled = _compiled_kernel(
                self.device.index, transport, self.pdl, self.ranks, self.max_tokens
            )
            # TP8 calls of 17..max_tokens tokens take the flat-sum build.
            self._compiled_flat = (
                _compiled_kernel(
                    self.device.index, transport, self.pdl, self.ranks, self.max_tokens, True
                )
                if self.ranks == 8 and self.max_tokens > CLUSTER8_TOKENS
                else self._compiled
            )
            # A dry launch loads the module now, not inside a capture.
            dummy = self.control.data_ptr()
            self._launch(dummy, dummy, dummy, dummy, dummy, 0, HIDDEN, 1, 1.0, 1)
            if self._compiled_flat is not self._compiled:
                self._launch(
                    dummy, dummy, dummy, dummy, dummy, 0, HIDDEN, CLUSTER8_TOKENS + 1, 1.0, 1
                )
            torch.cuda.synchronize(self.device)
        except Exception as exc:  # noqa: BLE001 - every failure must reach the agreement
            error = exc
        if not _mnnvl_workspace_all_succeeded(self._comm, error is None):
            raise RuntimeError(
                "finalize transport kernel compilation failed on at least one rank"
                f"{f' (this rank: {error!r})' if error is not None else ''}"
            ) from error
        #: The two-phase finalize of this workspace's TP8 calls of ``TP8_TWO_PHASE_MIN_TOKENS``.. tokens.
        self.two_phase = None
        self.two_phase_min_tokens = TP8_TWO_PHASE_MIN_TOKENS
        self.sparse_ws = None
        if self.ranks == 8 and self.two_phase_min_tokens > 0 and not transport.sparse:
            from . import finalize_two_phase as _two_phase

            self.two_phase = _two_phase.TwoPhaseWorkspace(
                mapping, self.device, self.pdl, transport.trigger
            )
            logger.info(
                f"[musespark_open] finalize_transport TWO_PHASE: TP8 calls of {self.two_phase_min_tokens}.."
                f"{_two_phase.MAX_TOKENS} tokens on the two-phase finalize (owner-reduce + multicast gather, "
                f"{self.two_phase.nbytes / 2**20:.1f} MiB fabric per rank; the transport's arithmetic)"
            )
        if self.ranks == 8 and SPARSE_MODE != "off" and not transport.sparse:
            # collective on every rank alike (the knob is the deployment's env)
            self.sparse_ws = FinalizeTransportWorkspace(
                legacy, mapping, dataclasses.replace(transport, sparse=True), self.max_tokens
            )
            self._shadow_calls = torch.zeros((), dtype=torch.int64, device=self.device)
            self._shadow_mism = torch.zeros((), dtype=torch.int64, device=self.device)
            self._shadow_thread = None
            print(
                f"SPARSEFIN_ARMED rank {self.rank} mode {SPARSE_MODE} rows {SPARSE_MIN_ROWS}..{SPARSE_MAX_ROWS} layout "
                f"{self.max_tokens} two_phase_min {self.two_phase_min_tokens}",
                flush=True,
            )

    def _launch(
        self, gemm, indices, weights, norm, out, rows, row_stride, tokens, eps, dry=0, srcmask=0
    ):
        compiled = self._compiled_flat if tokens > CLUSTER8_TOKENS else self._compiled
        compiled(
            gemm,
            indices,
            weights,
            norm,
            out,
            srcmask if srcmask else self._fixed[0],
            *self._fixed,
            rows,
            row_stride,
            tokens,
            self.rank,
            eps,
            dry,
            cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream),
        )

    def takes(self, num_tokens) -> bool:
        """Whether a call of ``num_tokens`` runs this workspace's own kernel."""
        return (
            isinstance(num_tokens, int)
            and not isinstance(num_tokens, bool)
            and 1 <= num_tokens <= self.max_tokens
        )

    def serves(self, num_tokens) -> bool:
        """Whether a call of ``num_tokens`` runs this kernel or the wide workspace's, not the built-in."""
        return self.takes(num_tokens) or (self.wide is not None and self.wide.takes(num_tokens))

    def serve_wide_calls(self, mapping: Mapping) -> "FinalizeTransportWorkspace":
        """Run calls of ``max_tokens + 1..WIDE_MAX_TOKENS`` tokens on a second workspace (collective).

        The second workspace has the ``WIDE_MAX_TOKENS`` layout, the same transport
        and the same wrapped built-in workspace, and its own receive area, arrival
        counter and kernel build; this workspace's calls of 1..``max_tokens``
        tokens keep its own. TP4 only (``LAYOUT_RANK_COUNTS``). Returns the
        second workspace.

        Raises:
            ValueError: at a group size without the wide layout, or when this
                workspace already serves its wide calls or already takes them.
            RuntimeError: if the second workspace could not be built on some rank
                (on every rank).
        """
        if self.wide is not None:
            raise ValueError("the finalize transport already serves its wide calls")
        if self.max_tokens >= WIDE_MAX_TOKENS:
            raise ValueError(f"the finalize transport already takes {self.max_tokens} tokens")
        if self.ranks not in LAYOUT_RANK_COUNTS[WIDE_MAX_TOKENS]:
            # Checked here, not only by the constructor: ``has_layout`` admits a TP8 workspace of
            # WIDE_MAX_TOKENS tokens when TP8_MAX_TOKENS is 32, which is not the wide layout.
            raise ValueError(
                f"the finalize transport has no {WIDE_MAX_TOKENS}-token wide layout at TP{self.ranks}"
            )
        self.wide = FinalizeTransportWorkspace(
            self.legacy, mapping, self.transport, WIDE_MAX_TOKENS
        )
        return self.wide

    def finalize(
        self,
        gemm2_output: torch.Tensor,
        indices: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        num_tokens: int,
    ) -> torch.Tensor:
        """``FinalizeIpcWorkspace.finalize``, with 1..``max_tokens`` tokens on this transport.

        Calls the wide workspace takes go to it, every other call to the built-in.
        """
        if self.sparse_ws is not None and SPARSE_MIN_ROWS <= num_tokens <= SPARSE_MAX_ROWS:
            mask, how = _lookup_srcmask(indices, num_tokens)
            if mask is None:
                _route_log(self.rank, num_tokens, "served_" + how)
            elif SPARSE_MODE == "on":
                _route_log(self.rank, num_tokens, "sparse_" + how)
                return self.sparse_ws.finalize_sparse(
                    gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens, mask
                )
            else:
                _route_log(self.rank, num_tokens, "shadow_" + how)
                out = self._finalize_served(
                    gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens
                )
                sp = self.sparse_ws.finalize_sparse(
                    gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens, mask
                )
                self._shadow_mism += (out.view(torch.int16) != sp.view(torch.int16)).sum()
                self._shadow_calls += 1
                if self._shadow_thread is None:
                    self._shadow_thread = _threading.Thread(
                        target=_shadow_reader, args=(self,), daemon=True
                    )
                    self._shadow_thread.start()
                return out
        return self._finalize_served(
            gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens
        )

    def _finalize_served(
        self,
        gemm2_output: torch.Tensor,
        indices: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        num_tokens: int,
    ) -> torch.Tensor:
        """The default ``finalize`` statements."""
        if self._two_phase_takes(num_tokens):
            return self._finalize_two_phase(
                gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens
            )
        if not self.takes(num_tokens):
            if self.wide is not None and self.wide.takes(num_tokens):
                return self.wide.finalize(
                    gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens
                )
            return self.legacy.finalize(
                gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens
            )
        if self.legacy._closed:
            raise RuntimeError("the wrapped MuseSparkOpen finalize workspace is closed")
        rows, row_stride = self.legacy._validate(
            gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens
        )
        out = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device)
        self._launch(
            gemm2_output.data_ptr() if rows > 0 else 0,
            indices.data_ptr(),
            routing_weights.data_ptr(),
            norm_weight.data_ptr(),
            out.data_ptr(),
            rows,
            row_stride,
            num_tokens,
            float(eps),
        )
        return out

    def finalize_sparse(
        self,
        gemm2_output: torch.Tensor,
        indices: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        num_tokens: int,
        srcmask: torch.Tensor,
    ) -> torch.Tensor:
        """``finalize`` of 1..``max_tokens`` tokens in ONE launch of this (``sparse``) transport with the
        tokens' source masks (``srcmask`` int32 [>= num_tokens]); validated in built-in-sized slices."""
        if not self.transport.sparse:
            raise ValueError("finalize_sparse needs a Transport(sparse=True) workspace")
        if not (isinstance(num_tokens, int) and 1 <= num_tokens <= self.max_tokens):
            raise ValueError(
                f"finalize_sparse takes 1..{self.max_tokens} tokens, got {num_tokens!r}"
            )
        if (
            srcmask.dtype != torch.int32
            or not srcmask.is_contiguous()
            or srcmask.device != self.device
            or srcmask.numel() < num_tokens
        ):
            raise ValueError(
                "srcmask must be a contiguous int32 device tensor of >= num_tokens entries"
            )
        if self.legacy._closed:
            raise RuntimeError("the wrapped MuseSparkOpen finalize workspace is closed")
        top_k = _legacy._TOP_K
        flat_indices = indices.reshape(-1)
        flat_weights = routing_weights.reshape(-1)
        rows = row_stride = None
        for begin in range(0, num_tokens, BUILTIN_MAX_TOKENS):
            count = min(BUILTIN_MAX_TOKENS, num_tokens - begin)
            slots = slice(begin * top_k, (begin + count) * top_k)
            rows, row_stride = self.legacy._validate(
                gemm2_output, flat_indices[slots], flat_weights[slots], norm_weight, eps, count
            )
        out = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device)
        self._launch(
            gemm2_output.data_ptr() if rows > 0 else 0,
            flat_indices.data_ptr(),
            flat_weights.data_ptr(),
            norm_weight.data_ptr(),
            out.data_ptr(),
            rows,
            row_stride,
            num_tokens,
            float(eps),
            0,
            srcmask.data_ptr(),
        )
        return out

    def finalize_dense_one(
        self,
        gemm2_output: torch.Tensor,
        indices: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        num_tokens: int,
    ) -> torch.Tensor:
        """The served one-shot kernel of 1..``max_tokens`` tokens in ONE launch (the bench's dense arm at 129..256
        tokens, where ``finalize`` would route to the built-in / chunked paths)."""
        if self.transport.sparse:
            raise ValueError("finalize_dense_one needs a dense transport")
        if not (isinstance(num_tokens, int) and 1 <= num_tokens <= self.max_tokens):
            raise ValueError(
                f"finalize_dense_one takes 1..{self.max_tokens} tokens, got {num_tokens!r}"
            )
        top_k = _legacy._TOP_K
        flat_indices = indices.reshape(-1)
        flat_weights = routing_weights.reshape(-1)
        rows = row_stride = None
        for begin in range(0, num_tokens, BUILTIN_MAX_TOKENS):
            count = min(BUILTIN_MAX_TOKENS, num_tokens - begin)
            slots = slice(begin * top_k, (begin + count) * top_k)
            rows, row_stride = self.legacy._validate(
                gemm2_output, flat_indices[slots], flat_weights[slots], norm_weight, eps, count
            )
        out = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device)
        self._launch(
            gemm2_output.data_ptr() if rows > 0 else 0,
            flat_indices.data_ptr(),
            flat_weights.data_ptr(),
            norm_weight.data_ptr(),
            out.data_ptr(),
            rows,
            row_stride,
            num_tokens,
            float(eps),
        )
        return out

    def _two_phase_takes(self, num_tokens) -> bool:
        return (
            self.two_phase is not None
            and isinstance(num_tokens, int)
            and not isinstance(num_tokens, bool)
            and self.two_phase_min_tokens <= num_tokens
            and self.two_phase.takes(num_tokens)
        )

    def _finalize_two_phase(
        self, gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens
    ):
        """One two-phase launch of 1..256 tokens, validated in built-in-sized slices first."""
        if self.legacy._closed:
            raise RuntimeError("the wrapped MuseSparkOpen finalize workspace is closed")
        top_k = _legacy._TOP_K
        flat_indices = indices.reshape(-1)
        flat_weights = routing_weights.reshape(-1)
        if flat_indices.numel() != num_tokens * top_k or flat_weights.numel() != num_tokens * top_k:
            raise ValueError(
                f"indices and routing_weights must hold {num_tokens * top_k} entries for {num_tokens} tokens"
            )
        rows = row_stride = None
        for begin in range(0, num_tokens, BUILTIN_MAX_TOKENS):
            count = min(BUILTIN_MAX_TOKENS, num_tokens - begin)
            slots = slice(begin * top_k, (begin + count) * top_k)
            rows, row_stride = self.legacy._validate(
                gemm2_output, flat_indices[slots], flat_weights[slots], norm_weight, eps, count
            )
        out = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device)
        self.two_phase.launch(
            gemm2_output.data_ptr() if rows > 0 else 0,
            flat_indices.data_ptr(),
            flat_weights.data_ptr(),
            norm_weight.data_ptr(),
            out.data_ptr(),
            rows,
            row_stride,
            num_tokens,
            float(eps),
        )
        return out

    def _finalize_chunked(
        self,
        gemm2_output: torch.Tensor,
        indices: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        num_tokens: int,
    ) -> torch.Tensor:
        """``FinalizeIpcWorkspace.finalize_chunked`` on this transport (``TP8_CHUNKED``): tokens
        ``[a, a + n)`` are one ``finalize`` call (this kernel; ``chunk_counts``' even split of at
        most ``max_tokens`` tokens) on the matching slices of ``indices`` and ``routing_weights``,
        written into rows ``[a, a + n)`` of one ``[num_tokens, 4096]`` BF16 result. A token's
        result depends only on its own slots and the build its call runs (flat above 16 tokens),
        so every row is what a single call covering it returns. Every chunk is validated before
        the first launch; each is one launch and one turn of the arrival counter, as consecutive
        ``finalize`` calls, so every rank must make the matching call."""
        if isinstance(num_tokens, bool) or not isinstance(num_tokens, int) or num_tokens < 1:
            raise ValueError(f"num_tokens must be a positive int, got {num_tokens!r}")
        logger.info_once(
            f"[musespark_open] finalize_transport CHUNKED: the built-in's 129.. -token MoE finalize calls "
            f"run on the TP8 transport ({self.max_tokens}-token layout: "
            + ("one launch up to 256 tokens" if self.max_tokens >= 256 else "evenly split calls")
            + ") instead of the unfused combine + all-reduce",
            key="musespark_open.finalize_transport_chunked",
        )
        if self._two_phase_takes(num_tokens):
            return self._finalize_two_phase(
                gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens
            )
        if num_tokens <= min(self.max_tokens, BUILTIN_MAX_TOKENS):
            return self.finalize(
                gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens
            )
        if self.legacy._closed:
            raise RuntimeError("the wrapped MuseSparkOpen finalize workspace is closed")
        top_k = _legacy._TOP_K
        flat_indices = indices.reshape(-1)
        flat_weights = routing_weights.reshape(-1)
        expected = num_tokens * top_k
        if flat_indices.numel() != expected or flat_weights.numel() != expected:
            raise ValueError(
                f"indices and routing_weights must hold {expected} entries for {num_tokens} tokens"
            )
        # The built-in validation takes at most BUILTIN_MAX_TOKENS tokens: check every such slice
        # (rows / row_stride are the expert output's, the same for every slice) before any launch.
        rows = row_stride = None
        for begin in range(0, num_tokens, BUILTIN_MAX_TOKENS):
            count = min(BUILTIN_MAX_TOKENS, num_tokens - begin)
            slots = slice(begin * top_k, (begin + count) * top_k)
            rows, row_stride = self.legacy._validate(
                gemm2_output, flat_indices[slots], flat_weights[slots], norm_weight, eps, count
            )
        # One launch per call of at most ``max_tokens`` tokens (one launch on the 256-token layout).
        chunks = []
        begin = 0
        for count in chunk_counts(num_tokens, self.max_tokens):
            slots = slice(begin * top_k, (begin + count) * top_k)
            chunks.append((begin, count, slots, rows, row_stride))
            begin += count
        out = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device)
        for begin, count, slots, rows, row_stride in chunks:
            self._launch(
                gemm2_output.data_ptr() if rows > 0 else 0,
                flat_indices[slots].data_ptr(),
                flat_weights[slots].data_ptr(),
                norm_weight.data_ptr(),
                out[begin : begin + count].data_ptr(),
                rows,
                row_stride,
                count,
                float(eps),
            )
        return out

    def _two_phase_takes(self, num_tokens) -> bool:
        return (
            self.two_phase is not None
            and isinstance(num_tokens, int)
            and not isinstance(num_tokens, bool)
            and self.two_phase_min_tokens <= num_tokens
            and self.two_phase.takes(num_tokens)
        )

    def _finalize_two_phase(
        self, gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens
    ):
        """One two-phase launch of 1..256 tokens, validated in built-in-sized slices first."""
        if self.legacy._closed:
            raise RuntimeError("the wrapped MuseSparkOpen finalize workspace is closed")
        top_k = _legacy._TOP_K
        flat_indices = indices.reshape(-1)
        flat_weights = routing_weights.reshape(-1)
        if flat_indices.numel() != num_tokens * top_k or flat_weights.numel() != num_tokens * top_k:
            raise ValueError(
                f"indices and routing_weights must hold {num_tokens * top_k} entries for {num_tokens} tokens"
            )
        rows = row_stride = None
        for begin in range(0, num_tokens, BUILTIN_MAX_TOKENS):
            count = min(BUILTIN_MAX_TOKENS, num_tokens - begin)
            slots = slice(begin * top_k, (begin + count) * top_k)
            rows, row_stride = self.legacy._validate(
                gemm2_output, flat_indices[slots], flat_weights[slots], norm_weight, eps, count
            )
        out = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device)
        self.two_phase.launch(
            gemm2_output.data_ptr() if rows > 0 else 0,
            flat_indices.data_ptr(),
            flat_weights.data_ptr(),
            norm_weight.data_ptr(),
            out.data_ptr(),
            rows,
            row_stride,
            num_tokens,
            float(eps),
        )
        return out

    def _finalize_chunked(
        self,
        gemm2_output: torch.Tensor,
        indices: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        num_tokens: int,
    ) -> torch.Tensor:
        """``FinalizeIpcWorkspace.finalize_chunked`` on this transport (``TP8_CHUNKED``): tokens
        ``[a, a + n)`` are one ``finalize`` call (this kernel; ``chunk_counts``' even split of at
        most ``max_tokens`` tokens) on the matching slices of ``indices`` and ``routing_weights``,
        written into rows ``[a, a + n)`` of one ``[num_tokens, 4096]`` BF16 result. A token's
        result depends only on its own slots and the build its call runs (flat above 16 tokens),
        so every row is what a single call covering it returns. Every chunk is validated before
        the first launch; each is one launch and one turn of the arrival counter, as consecutive
        ``finalize`` calls, so every rank must make the matching call."""
        if isinstance(num_tokens, bool) or not isinstance(num_tokens, int) or num_tokens < 1:
            raise ValueError(f"num_tokens must be a positive int, got {num_tokens!r}")
        logger.info_once(
            f"[musespark_open] finalize_transport CHUNKED: the built-in's 129.. -token MoE finalize calls "
            f"run on the TP8 transport ({self.max_tokens}-token layout: "
            + ("one launch up to 256 tokens" if self.max_tokens >= 256 else "evenly split calls")
            + ") instead of the unfused combine + all-reduce",
            key="musespark_open.finalize_transport_chunked",
        )
        if self._two_phase_takes(num_tokens):
            return self._finalize_two_phase(
                gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens
            )
        if num_tokens <= min(self.max_tokens, BUILTIN_MAX_TOKENS):
            return self.finalize(
                gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens
            )
        if self.legacy._closed:
            raise RuntimeError("the wrapped MuseSparkOpen finalize workspace is closed")
        top_k = _legacy._TOP_K
        flat_indices = indices.reshape(-1)
        flat_weights = routing_weights.reshape(-1)
        expected = num_tokens * top_k
        if flat_indices.numel() != expected or flat_weights.numel() != expected:
            raise ValueError(
                f"indices and routing_weights must hold {expected} entries for {num_tokens} tokens"
            )
        # The built-in validation takes at most BUILTIN_MAX_TOKENS tokens: check every such slice
        # (rows / row_stride are the expert output's, the same for every slice) before any launch.
        rows = row_stride = None
        for begin in range(0, num_tokens, BUILTIN_MAX_TOKENS):
            count = min(BUILTIN_MAX_TOKENS, num_tokens - begin)
            slots = slice(begin * top_k, (begin + count) * top_k)
            rows, row_stride = self.legacy._validate(
                gemm2_output, flat_indices[slots], flat_weights[slots], norm_weight, eps, count
            )
        # One launch per call of at most ``max_tokens`` tokens (one launch on the 256-token layout).
        chunks = []
        begin = 0
        for count in chunk_counts(num_tokens, self.max_tokens):
            slots = slice(begin * top_k, (begin + count) * top_k)
            chunks.append((begin, count, slots, rows, row_stride))
            begin += count
        out = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device)
        for begin, count, slots, rows, row_stride in chunks:
            self._launch(
                gemm2_output.data_ptr() if rows > 0 else 0,
                flat_indices[slots].data_ptr(),
                flat_weights[slots].data_ptr(),
                norm_weight.data_ptr(),
                out[begin : begin + count].data_ptr(),
                rows,
                row_stride,
                count,
                float(eps),
            )
        return out


class FinalizeAllReduceTransport(OpWrapper):
    """The fused expert finalize + all-reduce of a ``FinalizeTransportWorkspace``.

    Returns the ``[num_tokens, 4096]`` BF16 group sum of every rank's partial
    (calls of 1..16 tokens, of 17..32 on a TP4 workspace serving its wide
    calls, and of 17..``TP8_MAX_TOKENS`` on a TP8 workspace of that layout):
    per token, each valid expert row ``x`` (slot index in ``[0, R)``)
    scaled by ``w * rsqrt(mean((x * g)^2) + eps)`` times ``x * g`` with
    ``g = 1 + norm``, summed over the slots, rounded to BF16 with ``-0``
    cleared, then summed over the ranks in FP32 in rank order and rounded to BF16.
    """

    note = """
    Metadata consumed: ``indices`` (the expert op's ``[tokens, 8]`` row map,
    read through one function, ``select_row``) and the routing weights. Call
    site: the built-in MoE's ``workspace.finalize`` once per layer per step,
    unchanged; the feature puts a ``FinalizeTransportWorkspace`` in that
    attribute, which runs this kernel for 1..16 tokens (and, with
    ``wide_finalize_transport`` at TP4, the same kernel on a 32-token layout
    for 17..32 tokens; at TP8 with ``TP8_MAX_TOKENS`` above 16, its flat build
    for 17..``TP8_MAX_TOKENS`` tokens) and the built-in kernel otherwise.

    Certified bit for bit against the built-in kernel by its own multi-GPU test
    (8 ranks on two nodes; every transport variant, tokens 1..16, a
    delayed rank, CUDA-graph replays with changing inputs and token counts, a
    long burst, the arrival counter across its wrap, a producer that triggers
    its dependents before it writes their inputs) and against `reference`
    within a band; the alternation of the two receive buffers by the counter's
    parity is checked white-box; at TP4 (4 ranks on one tray) the same test
    against the built-in TP4 IPC kernel (cluster 1), and there the wide
    workspace for every token count 17..32 (graph replays and
    bursts mixing both workspaces, a delayed rank, its counter across the wrap,
    its buffer parity). Not certified: more than 32 tokens, or more than 16 at
    TP8 (served by the built-in kernel unless ``TP8_MAX_TOKENS`` is above 16:
    the TP8 flat build was checked bit for bit against the built-in TP8 kernel
    at 8..64 tokens on 8 ranks over two trays, every transport variant, by a
    standalone benchmark, not by this test, which covers TP8 only up
    to 16 tokens). The wide transport (``wide=True``) runs at TP4 only.
    """

    def __call__(
        self,
        gemm2_output: torch.Tensor,
        indices: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        num_tokens: int,
        workspace: FinalizeTransportWorkspace,
    ) -> torch.Tensor:
        if not workspace.serves(num_tokens):
            raise ValueError(
                f"finalize_allreduce_transport serves 1..{MAX_TOKENS} tokens "
                f"(1..{WIDE_MAX_TOKENS} on a TP4 workspace serving its wide calls, "
                f"1..{TP8_MAX_TOKENS} on a TP8 workspace of the TP8 layout)"
            )
        return workspace.finalize(
            gemm2_output, indices, routing_weights, norm_weight, eps, num_tokens
        )

    def reference(
        self,
        per_rank_gemm2_outputs: Sequence[torch.Tensor],
        per_rank_indices: Sequence[torch.Tensor],
        per_rank_routing_weights: Sequence[torch.Tensor],
        norm_weight: torch.Tensor,
        eps: float,
        num_tokens: int,
        workspace,
    ) -> torch.Tensor:
        """The op's rounding points (the BF16 partial, the BF16 sum), float64 in between.

        The collective exception to mirroring: takes every rank's expert rows,
        slot indices and routing weights in ascending rank order. ``workspace``
        is ignored.
        """
        gain = norm_weight.double() + 1.0
        summed = torch.zeros((num_tokens, HIDDEN), dtype=torch.float64, device=gain.device)
        for gemm, index, weight in zip(
            per_rank_gemm2_outputs, per_rank_indices, per_rank_routing_weights
        ):
            index = index.reshape(num_tokens, -1).long()
            weight = weight.reshape(num_tokens, -1).double()
            rows = gemm.shape[0]
            valid = (index >= 0) & (index < rows)
            picked = gemm[:, :HIDDEN].double()[index.clamp(0, max(rows - 1, 0))] * gain
            rstd = torch.rsqrt(picked.square().mean(-1) + eps)
            scale = torch.where(valid, weight * rstd, torch.zeros_like(rstd))
            partial = (scale[..., None] * picked).sum(1).to(torch.bfloat16)
            summed = summed + partial.double()
        return summed.to(torch.bfloat16)


finalize_allreduce_transport = FinalizeAllReduceTransport()


def log_once_enabled(
    layers: int, transport: Transport, wide: bool = False, max_tokens: int = MAX_TOKENS
) -> None:
    # ``max_tokens``: the installed workspace's layout (``TP8_MAX_TOKENS`` on a TP8 one).
    calls = f"1..{max_tokens} tokens"
    if wide:
        calls += f" and, on a second receive area, {max_tokens + 1}..{WIDE_MAX_TOKENS} tokens"
    logger.info(
        f"[musespark_open] finalize_transport: fused expert finalize + all-reduce of all {layers} layers on the "
        f"{transport.label()} transport (publish/arrival/reduction/trigger) for calls of "
        f"{calls}; the built-in kernel above that"
    )
