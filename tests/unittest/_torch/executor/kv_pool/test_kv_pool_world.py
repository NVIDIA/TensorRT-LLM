# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The integrated randomized world of the unified KV pool on CPU: the REAL context side
(ctx_side.CtxPool) of every context rank and the REAL generation side (gen_side.GenPool) of every generation rank,
the real in-process Directory, the real Mover of every machine over an anonymous arena carrying real bytes (the
context machines' movers pull generation HBM -- the ranks' Devices -- into the ranks' landing pads), copy streams
that run their copies only when an event after them is waited for, fake KV caches, and a network whose every link
(sender, receiver) delivers in order after a random delay -- so reports from different senders cross. A synchronous
call flushes its own link first (it never overtakes what its sender sent before).

Topologies: G1 (two context machines of four DEP ranks, one generation machine of four) and DEP16 (the same context
side, one generation instance of sixteen ranks on four machines); a generation machine's arena has two NUMA nodes,
its four GPUs split 2 + 2 over them (GPUs 0, 1 and 2, 3; every other DEP16 machine 0, 2 and 1, 3), which its
export's segment rows name as their forwarding GPUs, each rank's hello naming its GPU's node by them
(gen_side.gen_hello). Traffic: sessions of turns sharing a system prompt, sub-agent forks at random blocks, short
and long decodes; a session's next turn may come as soon as the decode ended, while the generation rank still holds
the chain (read from its HBM then: the bind's gen_reads, under read counts, I16); the arenas are small enough to
evict. Every block's KV bytes are a function of its chain hash (any writer of a block writes the same bytes), so
every page any rank loads and every page the host owns is checked against the truth. Faults, each at least twice a
seed (a plan) and at random besides: a context request cancelled, failing its send or timing out before its
hand-off, a load copy that fails (the request runs again), a host page one bit off, a NaN in a new block, a
generation request cancelled or never receiving its KV while the context's hand-off is late, a pre-copy that fails
and still writes later, a landing check that finds a bit off or answers after the directory gave it up, lookups the
directory does not answer for a while, slow movers; the generation ranks' steps differ a little. In the drain one
more client's NaN is refused only once its long pre-copy is planned, its rank paused from that plan until the
directory's answer to the refusal reached it (NAN_AFTER_PLAN_STEP).

Checked every few steps, from the bytes and the tables, independently of the components' own reasoning:
  bytes     every host-owned page is the truth of its block (I1, I3, I11, I12)
  finite    no host-owned page has a non-finite value (I10)
  owner     no grain is held by two objects, and none is held by nobody (I1)
  freed     no grain is on the free list while a queued copy, a mover's queued task or a load its bind granted (until
            its load_done) still reads or writes it (I3, I11)
  closed    every end unit has every segment of its path and its window (I7, I13, I17, I18)
  dangling  no segment is owned by a generation request the directory lost (I8)
  placement no context rank is handed a write on another machine (I15)
  tables    Directory.check_invariants()
Checked at the moment it happens:
  load      a load that passed its read-back is the truth; a read-back fails only on an injected fault (I3, I12)
  release   a generation rank never frees a page the directory still needs from it, read counts included (I2, I4,
            I16)
  copy      no CPU reads or writes bytes a queued copy still reads or writes (I3; a pull writes its pad)
  pad       no copy reads a landing pad page before its pull's check passed: a pad's bytes reach a KV page only
            after their verdict (the pad arms, pad_flips: PAD_FLIP_STEPS' pulls fail their check)
  pad_reuse no landing pad slice goes back to its pool while a read may still write it: a pull answered late (its
            loader gave up waiting) or answered unsafe (its read could not be stopped) -- the pad-fault arm,
            pad_faults: PAD_FAULT_STEPS'; their late bytes land PAD_LATE_STEPS later
  pad_ended an unsafe pad pull's read that ended is followed by its mover's `pull_ended`, which brings the slice back
  handout   no grain is handed out while a queued copy or check still reads or writes it (I3, I11)
  answer    a lookup's answer is the tables' (an oracle walk): nothing registered is answered absent (I5)
  lru       an evicted end unit was the oldest by last real use of all the units evictable then (I6); the world
            keeps its own ages, from every use the directory counts as one
  pin       a segment a bound request moves at its hand-off is never evicted before it (I14)
  supersede an end is deleted for its successor only once that one has landed whole (I13)
  quota     every rank of a generation instance gets the same per-step pre-copy quota for an epoch (I9)
  numa      every pre-copy lands on the NUMA node of its generation rank's GPU
  unsigned  a generation rank pre-copies as its request's own no block its writer did not give its mover to sign
            -- one it loaded, its save dedupe left out or found no ring grains for -- unless it moved there with
            its signatures; every block from a hand-off's signed_from on is one its writer signs (I22)
  drain     a generation rank says a task drained (`copied` drained, `lost` drained) only once nothing it queued for
            it can still write its grains -- else the directory frees grains a late D2H copy lands in (I11).
            Every seed has one failure that leaves a piece queued (GEN_UNDRAINED_STEP).
  loopback  (World(pull_source_rule="never")) no land pull lands on its source rank's own machine (a run's
            188 unexplained mismatching pages were all NIC loopback pulls)
  pull_bad  a land pull's pages are not their signatures only where the world broke them on their way (NicSource's
            flip): every other mismatch is a generation page that held other bytes than its row's signatures
            when it was read (I2, I16)
  gen_bytes (every few steps) every segment a generation request owns is, in the pages its rank still holds for
            it, the truth: the bytes its signatures name (e.g. a rank's own recompute under another writer's)
  local     a context rank's hand-off names as `local` exactly the blocks its rank's reuse tree served, and as `used`
            none of them
At the end (a drain without new turns): no request is stuck on either side, no generation rank holds pages,
nothing is quarantined, every landing pad slice is back -- one retired for an unsafe read too, once that read ended
(`stuck`) --, no grain is orphaned, nothing the host holds is unreachable or stranded (Directory.orphan_bytes,
reachability).

The pull_lazy arm (World(gen_writeback="pull_lazy"), both topologies): a finished chain stays on its generation rank
as the one copy -- the next turn reads it there -- until the rank is short of room; then the movers -- every
machine's, the generation machines' too, as the gate starts them (their exports say writeback) -- pull its oldest
held chains whole into their arenas (land pulls, the real Mover through the NIC source; a chain's room reserved whole
at its first pull), the rank releasing a chain once its pull landed. Each rank's KV cache manager has a
window pool group (LAZY_WIN_SLOTS) beside the full-attention one, its admission waits until both have its pages --
the headroom gate's refusal reported to its GenPool as need (report_deficit) --, and the real GenPool sends its
room. The write-back's NIC reads fail, cannot be stopped -- their late bytes go into grains the directory keeps
quarantined until the mover says the read ended --, end in an error while a request of theirs is still in flight
(the first land pull's at least, NicSource.err_in_flight: its late bytes land a few steps after its answer, which must
say unsafe -- mover.read_may_still_write -- for the directory to hold the grains), or break on their way now and then
(LAZY_NIC_FAULT). In the drain every admission needs every page: every held chain is pulled. Checked besides, at the
moment it happens:
  lazy_eager a land pull, or a rank's pre-copy, only of a chain the directory selected, and a chain selected only
            while its rank's room as the directory heard it is short in a pool group (I23)
  lazy_order no chain selected before an older held finished chain of its rank (by its first gen_end, I26)
  lazy_count under one room report no more chains selected than it asks for, whatever landed since (I30)
  lazy_drop a held finished chain never loses a block for room, an eviction or a lagging pull (I25)
  halfland  a chain that began landing never waits for room for the rest of it (I31; but a chain larger than every
            destination arena, or one an unsafe pull left short)
  sigwait   (every few steps) no held segment waits for its writer's signature longer than a pre-copy's check would:
            sig_wait_s after its decode ended -- one whose sig was refused, a shared prefix, would hold every reader
  release   (as above) a held chain's pages are never freed before its pull landed (I24)
and at the end, nothing held, nothing reserved.

The load-is-move arm (World(load_is_move=True), M4: both topologies, both write-backs): a continuing request's
context pages become the one copy of the private segments it moves once its load passed every read-back and a pass
of it ran (its CtxPool's `moved`), the host copies freed; the hand-off gives them to the generation rank. Each page-
freeing path is injected besides on requests owning what they moved (CANCEL_PATHS, twice each a seed).
Checked besides:
  m4_order  (at the moment) a host copy goes only once every read-back of the request's load passed -- as the
            movers answered them -- and a prefill pass of it ran (I32)
  m4_dangling (at the moment) once the directory heard a context rank's lost or hand-off, nothing stays owned by
            that request's pages (I33)
  m4_freed  (before reuse) a context rank reusing pages that are the one copy of what their request moved has said
            lost or handoff for it
  m4_owner, m4_bytes (every few steps) every segment a context request owns is in pages its rank still holds, and
            they hold its truth

The local-tree arm (World(local_tree=True); d2h, and M4 with d2h): every context rank keeps a reuse tree of
the prompts it handed off -- the bytes its pages held -- and a turn serves its longest prefix from it: below a pool
resume point above it, it binds [0, end) and loads [first, end) as the scheduler does (CtxPool.bind's `first`); at or
above it, it loads nothing. A block a rank computes that the pool already owns (below its lookup's fa_blocks: never
saved, its save dedupe) is that rank's own bitwise variant (Truth.variant) -- valid KV no signature names, as a
recompute on another rank, batch or chunking is in production. So a rank's tree can hold a variant under a later
turn's resume point: the directory may move (M4) or hand over only blocks the load wrote (`used`), never what the
tree served -- else the one copy of those blocks is bytes no signature names (m4_bytes, gen_bytes, pull_bad). From
LOCAL_PROBE_STEP its client replays the incident on every seed: turns on ranks c, c2, c (its lookup ignored: its tree
and a recompute over the pool's blocks; cancelled, it registers nothing: reason=none), c3, c2, c -- whose
tree holds the variant under the pool's resume point (local_probe_variants_bound; LOCAL_PROBE_RANKS).

The landed-after-H2D arm (World(landed_early=True), d2h, M4 and the local tree with M4): the context
ranks' LANDED_AFTER_H2D -- a load is ok once its H2D ran (the worker's after_readback and landed callbacks: landed
before the read-back's wait), and the executor's round asks take_bad_verdicts, whose requests' passes are void. Checked
besides:
  poison    no block a turn computed over a load whose verdict was bad (a corrupted host copy) is ever signed
What this world cannot reach: a pass before its load's verdict. Its movers answer read-backs in-line, and a rank's
check area -- ring 16, check 8, pad 8 grains: one 32-grain segment -- holds one slice of a read-back, so a verdict
answered later than the load leaves a larger read-back no slice ("no free check area"). The hold of what such a pass
would publish, and its ablation, are test_kv_pool_ctx_landed.py's (held until good, dropped when bad).

The partial-tail arm (World(partial_tail=True), d2h, M4, pull_lazy and the local tree with M4): every prompt ends in a
partial block (1 to TPB - 1 tokens past its last full block: Truth.partial) -- computed, handed to the generation rank
with the rest, never saved, no chain hash names it -- and every decode step writes its token's KV into the page after
the prompt (the partial block, then the next): output-token KV, which the pool never holds. The checks above judge it
(gen_bytes, pull_bad, bytes); with the decode's writes one block early -- into the prompt's last full block -- it fails
on every seed.

The partial-release arm (World(partial_release=True), d2h, M4, pull_lazy, pull_lazy with window release at holds, and
the local tree with M4): the generation ranks' caches are the C++ manager's (gen_fakes.ReleasingKvCache:
release_block_pages gives a block range's pages back and the next owner writes over them at once), so GenPool gives a
held request's landed blocks back while it holds the rest -- and, release_window, its window groups at the hold. The
checks above judge it (release: never a page the directory still needs; gen_read, gen_bytes, pull_bad); with a
release one block past the range it asked for, it fails on every seed.

The pad merge arms (World(pad_merge="interleaved" | "v2"), with the pad flips): every context machine's mover reads
generation HBM through the real NixlPullSource with its merge on (TRTLLM_KV_POOL_PAD_INFLIGHT in the mover's
environment) over a NIXL stand-in that moves the bytes (BytesAgent). "interleaved" (both topologies, two and four pieces
in flight): the generation ranks' full-attention regions next to each other in one pool (InterleavedDevice: a page one
span of HBM, VMM chunks of NIXL_CHUNK_PAGES pages), so a page's regions really go as one descriptor (a landing pad
page fills only the head of its grain: no two pages are neighbours there). "v2": a pool a region as the V2 manager
lays them out (Device) -- nothing has neighbours on both sides, the merge joins nothing (descs_merged 0: what it does
on Muse Spark's 32 regions). Checked besides:
  nixl_desc a descriptor inside one of the mover agent's own registrations and one VMM chunk of one of the generation
            rank's registrations, both sides the same length (else NIXL refuses the transfer, as here)
  pad_bytes a pad pull whose pages are not their signatures with no bit broken on its way (PAD_FLIP_STEPS) -- bytes a
            merge moved from the wrong place
With a merge that joins descriptors whose remote sides do not continue each other, or one across a VMM chunk, it fails
on every seed; with a piece copied whatever its check said, `pad` catches it as in the pad arms.

The rollback arm (World(tail=ROLLBACK_TAIL), both topologies, and with M4): every end's window snapshot holds its
window and the rewind tail below it, the context ranks' lookups carry the tail (CtxPool.set_rewind_tail), and
sessions rewrite the last blocks of their prompts (ROLLBACK_REWRITE, ROLLBACK_PLAN: the tail's edge and one past it
on every seed). Checked besides, at the moment it happens:
  answer    (as above) the oracle walks with the tail: where the chain leaves the tables inside a live deeper end's
            tail, the lookup resumes there
  rollback  an answer's tail end is live, shares the chain up to the point, and its tail holds the point
  rollback_move a bind inside a deeper end's tail moves nothing (M4: only exact ends move)
  load      (as above) a load inside a tail is that end's window pages, in the order the point reads them
Without the tail (TRTLLM_KV_POOL_REWIND_TAIL=0), with the range a snapshot covers one block too deep, or with the
window pages taken one block off, it fails on every seed.

Deterministic per seed: one random source, the world's clock everywhere (the directory's wall too -- its quiet
schedule; the movers' thread pools are waited for in-line). A failing world writes its trace -- every input of the
directory at its time, with a digest of each answer -- and `replay(path)` drives it through a fresh directory, every
answer again. With nothing ablated the world passes on 8 seeds, at a bind wait of 1 s and of 0.3 s, and its pull_lazy
arm on 8 seeds of each topology; with an invariant ablated it fails on all 8 (CAUGHT_EVERY_SEED: so far; pull_lazy's,
LAZY_INVARIANTS, in the pull_lazy arm). It found four directory bugs on its way (a decode that ended
before its hand-off kept every page held; a planned pre-copy's given-up grains stayed quarantined -- now I19 and I20;
a request answered `gone` while it still owed its rank a drain; a hand-off that made rows its writer never signs its
request's own -- blocks its save dedupe left out as owned at its lookup, whose rows went before the hand-off -- so
their pre-copies waited for signatures that never came, and every end built on them meanwhile went with them: I22)."""

__extra_import_path__ = ["."]

import ctypes
import gc
import hashlib
import heapq
import itertools
import json
import math
import os
import random
import sys
import tempfile
import threading
import time
import types
import weakref
from collections import OrderedDict
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

xxhash = pytest.importorskip("xxhash")
from ctx_fakes import (  # noqa: E402  # noqa: E402
    FA,
    SB,
    SEG,
    TPB,
    WIN,
    WINDOW_BLOCKS,
    Device,
    FakeGenSource,
    fake_cumem_export,
    mover_config,
    page_data,
    request_transfers,
    small_layout,
    snapshot_blocks,
)
from ctx_fakes import FA_REGIONS as FA_REGIONS_TRUE  # noqa: E402
from ctx_fakes import WIN_REGIONS as WIN_REGIONS_TRUE  # noqa: E402
from dataplane_fakes import StreamOrderedCopies, _libc, load_kv_pool  # noqa: E402
from gen_fakes import FA_PG, WIN_PG, FakeKvManager, gibps_for  # noqa: E402

pytestmark = pytest.mark.cpu_only

#: The worlds start and stop thousands of pool threads, and glibc gives each new thread a malloc arena of its own (64
#: MiB of address space, up to eight per core, never given back): under the suite's address-space cap (prlimit --as,
#: 6 GiB) late worlds found no room left for a thread's stack (RuntimeError: can't start new thread; VmSize 4.7 GiB
#: by the dep16 worlds, 1.4 with few arenas). At most this many arenas in the test process (mallopt
#: M_ARENA_MAX, from collection on).
MALLOC_ARENAS = 4
_libc.mallopt(-8, MALLOC_ARENAS)  # M_ARENA_MAX

#: Every world of this module, weakly: none may outlive its test (`no_world_outlives_its_test`).
LIVE_WORLDS: "weakref.WeakSet[World]" = weakref.WeakSet()
#: How long a test's end waits for its worlds to go, joining the threads the test started meanwhile (a mover thread
#: that just let go of one may still be finishing). It was 5 s: on a busy suite node a passed world now and then took
#: longer (one teardown ERROR, the test PASSED, on 7 commits among 187 full suites). A world that is really
#: kept (Mover._after_unsafe waits up to an hour) is still caught. Only a test whose world is still there waits.
WORLD_GONE_S = 30.0


#: The modules whose objects are the world's own parts (its ranks, movers, pools point back at it): a referrer of
#: theirs is counted, not named -- they are kept only because the world is.
WORLD_PART_MODULES = (
    "tensorrt_llm._torch.pyexecutor.kv_pool",
    __name__,
    "ctx_fakes",
    "gen_fakes",
    "dataplane_fakes",
    "stream_fakes",
    "directory_fakes",
)


def _holders(obj, own=(), limit: int = 12) -> List[str]:
    """What keeps `obj` from outside: each referrer by type (for an instance's __dict__ the instance, for a frame its
    function and line), the world's own parts only counted. (The failure below names these, so a real leak says what
    holds the world.)"""
    out, parts = [], 0
    for r in gc.get_referrers(obj):
        if r is LIVE_WORLDS or isinstance(r, weakref.ref) or any(r is x for x in own):
            continue  # this check's own
        owner = r
        if isinstance(r, dict):
            owner = next((o for o in gc.get_referrers(r) if getattr(o, "__dict__", None) is r), r)
        if type(owner).__module__.startswith(WORLD_PART_MODULES):
            parts += 1
        elif isinstance(r, types.FrameType):
            out.append(
                f"frame {r.f_code.co_name} ({os.path.basename(r.f_code.co_filename)}:{r.f_lineno})"
            )
        else:
            out.append(type(owner).__name__ + (" __dict__" if owner is not r else ""))
    named = OrderedDict()
    for what in out:
        named[what] = named.get(what, 0) + 1
    return [what if n == 1 else f"{what} x{n}" for what, n in list(named.items())[:limit]] + [
        f"{parts} of the world's own parts"
    ]


def _hidden_refs(obj) -> int:
    """References to `obj` that no gc-visible object accounts for: a C-level holder, a running frame, or a referrer in
    gc's permanent generation (gc.freeze), which gc.get_referrers does not walk. Measured against a probe held the
    same way (a local here, one tracked referrer), so the call's own references cancel; a container holding obj twice
    counts once (a lower bound)."""

    def raw(o) -> int:
        return sys.getrefcount(o) - len(gc.get_referrers(o))

    probe = types.SimpleNamespace()
    keep = [probe]  # noqa: F841 - its one tracked referrer, as `worlds` is the world's
    return raw(obj) - raw(probe)


def _is_frozen(obj) -> bool:
    """`obj` is tracked yet in none of the generations gc.collect() walks: gc.freeze() moved it to the permanent
    generation, where no collection frees its cycles and gc.get_referrers sees none of its referrers."""
    return gc.is_tracked(obj) and not any(o is obj for o in gc.get_objects())


def _thread_at(t: threading.Thread, frames: dict) -> str:
    """`t`'s name and where it is: the caller of a wait (selectors, threading), not the wait."""
    f = frames.get(t.ident)
    while (
        f is not None
        and f.f_back is not None
        and os.path.basename(f.f_code.co_filename) in ("selectors.py", "threading.py")
    ):
        f = f.f_back
    return t.name + (
        f" at {f.f_code.co_name} ({os.path.basename(f.f_code.co_filename)}:{f.f_lineno})"
        if f
        else ""
    )


@pytest.fixture(autouse=True)
def no_world_outlives_its_test():
    """A world is gone once its test ended. One that something outside it still keeps -- a daemon thread of one of
    its movers, say -- keeps its devices, arenas and pools (100-300 MiB of address space) for the rest of the run,
    until a later world's mmap fails with ENOMEM under the suite's address-space cap (prlimit --as, 6 GiB) and hides
    what failed first (22 rollback worlds, behind pull_lazy worlds failed before their unsafe reads ended). The
    test that leaves one fails here instead, naming the threads it started that are still alive and what holds the
    world. Also named: references gc cannot see, whether the world is in gc's permanent generation and how many objects
    were frozen during the test (a directory server leaked by an earlier test, its stop() unheard for an hour,
    froze a running world with gc.freeze), and where the threads alive before the test are. Only the freeze count is
    taken on every test (a walk of the frozen objects: none in a test process); the rest on a failure alone."""
    before = set(threading.enumerate())
    frozen_before = gc.get_freeze_count()
    yield
    for name in ("last_type", "last_value", "last_traceback", "last_exc"):
        if hasattr(
            sys, name
        ):  # a failure's own frames keep its world (pytest drops them at the next test anyway)
            delattr(sys, name)
    deadline = time.monotonic() + WORLD_GONE_S
    gc.collect()
    while len(LIVE_WORLDS) and time.monotonic() < deadline:
        started = [
            t
            for t in threading.enumerate()
            if t not in before and t is not threading.current_thread()
        ]
        if started:  # wait on what the test started (the likeliest holder), not a fixed nap
            started[0].join(min(0.2, max(0.0, deadline - time.monotonic())))
        else:
            time.sleep(0.05)
        gc.collect()
    worlds = list(LIVE_WORLDS)
    if worlds:
        left = [(w.seed, w.topology, sorted(w.ablate)) for w in worlds]
        held = _holders(worlds[0], own=(worlds,))
        hidden = _hidden_refs(worlds[0])
        frozen = _is_frozen(worlds[0])
        LIVE_WORLDS.clear()  # each reported once: a later test's check sees only its own
        del worlds
        froze = gc.get_freeze_count() - frozen_before
        started = sorted(t.name for t in threading.enumerate() if t not in before)
        frames = sys._current_frames()
        older = sorted(
            _thread_at(t, frames)
            for t in before
            if t is not threading.main_thread() and t.is_alive()
        )
        pytest.fail(
            f"{len(left)} world(s) outlived the test by {WORLD_GONE_S:.0f} s, kept by something outside it: "
            f"{left} (held by: {held}; references gc cannot see: {hidden}; in gc's permanent generation "
            f"(gc.freeze): {frozen}, objects frozen during this test: {froze}; threads this test started "
            f"still alive: {started}; other threads alive at its start: {older})",
            pytrace=False,
        )


load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import REWIND_TAIL_ENV  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import directory as kd  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import gen_side as gs  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import protocol as kp  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import remote as kr  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.layout import (  # noqa: E402
    GroupSpec,
    PoolLayout,
    RegionSpec,
)
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import GRAIN_BYTES, Grains  # noqa: E402

H = kp.HASH_BYTES
STEP = 0.01
PAGE = 64 << 10
SEGMENTS = (
    2  # a generation machine's arena per NUMA node; a context machine's has CTX_SEGMENTS (one node)
)
GEN_NUMAS = 2  # a generation machine's host NUMA nodes, its four GPUs split 2 + 2 (gen_gpus)
CTX_SEGMENTS = 6
PAD_GRAINS = 8  # a context rank's landing pad: two pulls of four pages in flight
#: the shuffled-answer arm: the world's flush of the pad pull answers its movers hold (World.flush_pad_answers), called
#: by a loader's every wait (`flushing_threading`: ctx_side's Event); None in every other arm
PAD_ANSWER_FLUSH: List[Optional[object]] = [
    None
]  # (a weakref.WeakMethod: the hook never keeps a world alive)
#: the pad merge arm: a generation rank's VMM chunks -- interleaved, a page and a half (every third boundary inside a
#: page's second region: a merged page is cut there); v2, three region pages a region's pool
NIXL_CHUNK_PAGES = 1.5
#: The pad arms (World pad_flips): the first landing-pad pull after each of these steps finds one bit off on its way
#: (FakeGenSource.flip): its check fails, and nothing of it may reach a KV page (the `pad` check) -- on every seed, by
#: construction. Off elsewhere: a failed pull restarts its load and would move every other arm's trajectory.
PAD_FLIP_STEPS = (30, 130, 230)
#: ... and, in those arms too (World pad_h2d_fails), the first H2D copy out of a landing pad after each of these steps
#: fails at its submit (an injected cudaMemcpyAsync failure): its checked piece's slice must come back all the same --
#: the drain's `stuck` check counts the slices still out.
PAD_H2D_FAIL_STEPS = (70, 150, 250)
#: The pad-fault arm (World pad_faults): the first landing-pad pull of a generation rank's HBM after each of these
#: steps is answered late -- PAD_LATE_STEPS after its loader gave up waiting, its bytes landing then -- or unsafe -- its
#: read cannot be stopped (mover.PadUnsafe), its late bytes landing PAD_LATE_STEPS later: neither slice may go back
#: to its pool before those bytes landed (`pad_reuse`).
PAD_FAULT_STEPS = ((50, "late"), (110, "unsafe"), (170, "late"), (230, "unsafe"))
PAD_LATE_STEPS = 30
SYS_BLOCKS = 3
CTX_SLOTS, GEN_SLOTS = 64, 96
TOPOLOGIES = {
    "g1": ((("c0", 4), ("c1", 4)), (("g0", 4),)),
    "dep16": ((("c0", 4), ("c1", 4)), (("g0", 4), ("g1", 4), ("g2", 4), ("g3", 4))),
}
#: The directory's timeouts at the world's scale; its quiet schedule too (production's 2 s of every 30 s as 0.2 s of
#: every 3 s: a quiet window is shorter than a planned copy's due time there as here), and its quota unit (a page:
#: the budget, gibps_for(4), is four pages a step -- whole units of 4 MiB would floor every rank's quota to one).
OPTS = dict(
    segment_blocks=SB,
    task_pages=8,
    plan_due_s=0.6,
    check_timeout_s=0.5,
    sig_wait_s=0.8,
    win_timeout_s=1.5,
    lookup_ttl_s=8.0,
    plan_eta_s=0.1,
    gen_eta_s=0.2,
    win_eta_s=0.03,
    plan_wait_s=0.05,
    max_attempts=3,
    quiet_period_s=3.0,
    quiet_s=0.2,
    quota_unit=64 << 10,
    record_events=True,
)
#: The pull_lazy arm (World(gen_writeback="pull_lazy")): the directory's options for it -- a held request asks for a
#: plan every 0.1 s, the held series every 0.1 s, the marks the pool's (lazy_low, lazy_band 0.10) --, and each
#: generation rank's window pool group, LAZY_WIN_SLOTS pages (2 a request) beside its GEN_SLOTS full-attention ones:
#: the window group binds when the requests are short, the full-attention one when they are long.
LAZY_OPTS = dict(gen_writeback="pull_lazy", lazy_recheck_s=0.1, lazy_series_s=0.1)
#: The keep arm (World(keep=True): pull_lazy with keep_on_gen): its FA low water half of GEN_SLOTS
#: and the early band a third (the marks it always ran with: the byte marks were 3 and 2 of the directory's default 1
#: MiB pages, 48 and 32 of the world's 64 KiB ones -- the pressure its ablations are caught by), pure LRU (no small-end
#: or early demotion), and only the first generation machine's mover landing pulls, into KEEP_SEGMENTS a NUMA node (its
#: arenas fill, so old held chains are dropped, not only demoted; the context machines' keep their windows and loads)
KEEP_LOW_PAGES, KEEP_BAND_PAGES = 48, 32
KEEP_OPTS = dict(
    keep_on_gen=True,
    keep_low_water_share=KEEP_LOW_PAGES / GEN_SLOTS,
    keep_early_band_share=KEEP_BAND_PAGES / GEN_SLOTS,
    demote_small_tokens=0,
    keep_max_age_s=0.0,
    keep_max_share=0.0,
)  # (backstops off: the watermark's own rules; the directory world runs them on too)
KEEP_SEGMENTS = 1
#: ... and its orphans: every KEEP_ORPHAN_EVERY steps from KEEP_ORPHAN_FROM a client of its own takes one turn of
#: KEEP_ORPHAN_BLOCKS on generation rank 0
#: (30 tokens; the arm's other clients go to the other ranks, so the orphans age there until the rank is short),
#: whose end nobody resumes; at its hand-off a sibling forks inside its blocks and turns KEEP_ORPHAN_TURNS
#: times at once on rank 1 (2 tokens and a block each), its ends -- younger than the orphan's once its decode ended --
#: on the orphan's held segments (I79's case on every seed)
KEEP_ORPHAN_FROM, KEEP_ORPHAN_EVERY = 20, 10
KEEP_STEPS = 480  # (the keep arm's runs: half again the default's steps, more orphans dropped while siblings turn)
KEEP_ORPHAN_BLOCKS, KEEP_ORPHAN_TURNS = (16, 24), 40
#: keep_on_gen's invariants (directory.KEEP_INVARIANTS), each by its own check in the keep arm
KEEP_CAUGHT_BY = {"I65": "stuck", "I68": "lruage", "I77": "release", "I79": "sibling"}
LAZY_WIN_SLOTS = 12
#: ... and the chance a step makes the next land pull's NIC read fail, unstoppable, or one bit off (each)
LAZY_NIC_FAULT = 0.02
#: ... and at this drain step clients take a turn at once, one more than generation rank 0's window pool group has
#: room for, each on a short chain of its own, no fault, every one handed off to rank 0 and decoding long enough that
#: the last one's admission comes while the others still decode: it waits (`admission_waits`) on every seed of either
#: topology, by construction (`_lazy_burst`).
LAZY_BURST_STEP = 80
LAZY_BURST_BLOCKS = 2
LAZY_BURST_DECODE = 30
#: pull_lazy's invariants: nothing of them runs in the d2h world, the lazy arm catches them (and runs I31, the
#: whole-chain reservation: its destinations roomy here, the directory world's tight one catches it on every seed)
LAZY_INVARIANTS = ("I23", "I24", "I25", "I26", "I30")
#: The page-freeing paths of a context request before its hand-off a "cancel" fault takes (the failed load's
#: restart is the "restart" fault), at random; the M4 arm also takes each twice on requests owning what they moved.
CANCEL_PATHS = ("cancelled", "send_failed", "timeout", "error")
M4_INVARIANTS = ("I32", "I33")
#: ... and the directory's gen moves' (a keeper a next turn's load takes along is let go by its old rank): pull_lazy
#: with M4 -- the stage-2 arm --, where keepers wait on their ranks for the next turn
KEEPER_INVARIANTS = ("I43",)  # (ablated in the dep16 topology: g1's seed 2 takes no keeper along)
#: ... and a move only of what a request's load wrote (I60): the local-tree arm's, where ranks serve from their trees
LOCAL_INVARIANTS = ("I60",)
#: The M4 arm with d2h (`_m4_probe_step`): from this drain step a client of its own -- on context ranks with no request
#: and a signing ring free for its chain, no fault, no M4 cancel -- turns twice: a short answer whose chain lands on
#: the host, then, once every block of it is the host's, a long one that continues it. Its bind moves the private
#: segments of the end it continues and its hand-off gives them to the generation rank: on every seed, by
#: construction (M4_EXERCISED). A second such client (`m4_cancel`) has its continuing turn cancelled at its verdict
#: once its moves are its own (M4_PROBE_CANCEL_WAIT_S at most): its context rank's lost then carries moved blocks on
#: every seed (I33, by construction).
M4_PROBE_STEP = 60
#: The eager-pull arm's gen-move probe (`_gen_move_probe_step`): from this step a chain of its own, its first turn
#: decoding at once and its chain not pulled meanwhile (the world holds it out of the directory's pullable rows until
#: the next turn ended), its next turn started the moment the first one's answer came -- its bind reads the first
#: one's segments from the rank still holding them and takes them along (the directory's gen move), and the new
#: request's rank's copy is then pulled (`pull_of_gen_moved_blocks`); tried again, GEN_MOVE_PROBE_TRIES times at
#: most, until one such pull went out
GEN_MOVE_PROBE_STEP = 40
GEN_MOVE_PROBE_BLOCKS = 2 * SB
GEN_MOVE_PROBE_TRIES = 6
M4_PROBE_BLOCKS = 2 * SB
M4_PROBE_CANCEL_WAIT_S = 0.5
#: The local-tree arm (World(local_tree=True)): a context rank's reuse tree holds at most this many FA pages (the
#: oldest go first). LOCAL_PROBE_STEP's client (`_local_probe_step`) starts at that drain step with a chain of
#: LOCAL_PROBE_BLOCKS that nobody else writes, each answered turn adding LOCAL_PROBE_GROW - 1 blocks; its turns, each
#: on its rank with no request once every block the turns before it registered is the host's, are short answers on
#: ranks LOCAL_PROBE_RANKS (indices into the context ranks): c computes the chain, c2 continues it, c ignores its
#: lookup -- its tree, and a recompute of c2's blocks: its variant -- and is cancelled after its prefill (it
#: registers nothing: reason=none), c3 and c2 continue the chain (each end superseding the
#: one it continued: every segment private to the last end), and c resumes there with its tree holding the variant
#: below the bind's `first` (a long decode).
LOCAL_TREE_PAGES = 4 * CTX_SLOTS
LOCAL_PROBE_STEP = 5
LOCAL_PROBE_BLOCKS = 2 * SB
LOCAL_PROBE_GROW = 2 * SB
LOCAL_PROBE_RANKS = (0, -1, 0, 1, -1, 0)
LOCAL_PROBE_TURNS = len(LOCAL_PROBE_RANKS)
LOCAL_PROBE_RECOMPUTE = 2  # (the index of c's turn that ignores its lookup)
#: (while it turns no random land flip, generation copy failure or NIC fault is drawn, `_probe_quiet`, and its
#: hand-offs go to the last generation rank, which the break probe never breaks nor GEN_UNDRAINED_STEP's client fails a
#: batch on; a chain that lost a block anyway -- an eviction -- is given up and the client starts again on a new one,
#: local_probe_restarts; no turn of it starts in the drain's last LOCAL_PROBE_MARGIN steps)
LOCAL_PROBE_MARGIN = 100
#: Where a failing world writes its trace (world-<topology>-<seed>-<ablated>.jsonl; default: the temp directory).
TRACE_DIR_ENV = "KVPOOL_WORLD_TRACE_DIR"
FAULTS = dict(
    cancel=0.06,
    restart=0.05,
    corrupt=0.07,
    nan=0.04,
    gen_cancel=0.05,
    not_received=0.04,
    gen_copy_fail=0.04,
    land_flip=0.05,
    lookup_down=0.04,
    late_handoff=0.04,
    slow_load=0.06,
    slow_check=0.06,
    fork=0.25,
)
TURN_FAULTS = (
    "cancel",
    "restart",
    "corrupt",
    "nan",
    "gen_cancel",
    "not_received",
    "gen_copy_fail",
    "lookup_down",
    "late_handoff",
    "slow_load",
)
#: Every seed sees each fault: every third turn takes the next one of a shuffled plan holding each turn fault twice
#: (and PLANNED_EXTRA), and the steps below force a landing one bit off and a generation copy that fails.
PLANNED_EACH = 2
#: And these once more: an early decode end before a late hand-off (I19), a NaN refused after its blocks' pre-copy was
#: planned (I20), a load behind its landing (I3).
PLANNED_EXTRA = ("late_handoff", "late_handoff", "slow_load", "nan", "nan")
FORCED_STEPS = {"land_flip": (60, 140, 220), "gen_copy_fail": (80, 160, 240)}
#: A drain step from which a client of its own turns once (a short decode on a chain nobody else writes, on a context
#: rank free for it); once its pre-copy is planned, its generation rank's next batch fails after its first piece reached
#: the stream, and the drain's own event cannot be made (as a real copy thread once could make none), so the piece stays
#: queued (`FlakyRecord`) -- the rank may say drained only once its copy_sync ran it (the drain check). On every seed,
#: by construction (`_undrained_step`); in the drain, so no live trajectory moves for it.
GEN_UNDRAINED_STEP = 10
#: The copy-path breaker and gen reads (`_break_probe_step`; the directory worker's release audit; d2h arms):
#: from this drain step a client of its own -- a short first turn, its chain exclusive (the instance's threshold held
#: at 0 meanwhile) and its landing checks held so it stays on its generation rank, readable there; its next turn
#: binding a read of it from that rank (gen_reads, its load_done late) -- and, with that read open, that rank's copy
#: path breaks. The check `gen_read`: no generation rank frees a page an open gen read still reads
#: (`gen_break_frees_named`, the breaker freeing such a held request at once, is caught on every seed).
BREAK_PROBE_STEP = 120
BREAK_PROBE_BLOCKS = 2 * SB
BREAK_PROBE_LOAD_DONE_STEPS = 25
#: ... and once that rank broke, a client of its own (a chain nobody else writes, its hand-off exclusive) is handed to
#: it: not pooled, given up at its receipt (`lost` at once, slowed BREAK_PROBE_LOST_STEPS on its way), it decodes
#: BREAK_PROBE_GIVEN_UP_DECODE steps -- past its hand-off reaching the directory, short of that `lost`. Freed at its
#: end before the directory heard (`gen_lost_frees_before_ack`), its pages are ones the directory counts as that
#: rank's: the `release` check catches it on every seed; with the lost ack (LOST_ACK_ENV, on in the world) they wait
#: for the directory's answer to that `lost` (`lost_ack_hit`).
BREAK_PROBE_GIVEN_UP_DECODE = 40
BREAK_PROBE_LOST_STEPS = 100
#: The generation ranks' bound on that wait (GenTunables.lost_hold_s): past the slowed `lost` and its answer.
WORLD_LOST_HOLD_S = 150 * STEP
#: The world's own ablations, beside the directory's invariants: `gen_unconfirmed_drain` -- the generation ranks'
#: pools' copy_sync claims the drain without running the stream, so a failed batch is reported drained with its piece
#: still queued (as every failed batch was in earlier code); gen_break_frees_named and gen_lost_frees_before_ack,
#: the generation ranks' (gen_side.GEN_ABLATIONS).
WORLD_ABLATIONS = (
    "gen_unconfirmed_drain",
    "gen_break_frees_named",
    "gen_lost_frees_before_ack",
    "pad_answer_fifo",
    "ctx_late_saves",
    "ctx_plan_reversed",
)
#: Steps a session with a long prompt starts: the arenas overflow and evict in every seed (I6, I7, I17, I18).
LONG_PROMPTS = (100, 150, 200, 250)
#: Steps a returning session starts: an earlier session's whole chain again, looked up long after its ends were made
#: (their ages refreshed, I6).
REVISITS = (120, 170, 230, 290)
#: Steps a client looks up the chain whose end was used longest ago and goes (a lookup alone: a real use of that end,
#: no bind), and a long prompt makes the arenas evict right after (I6: the end just used must not be the victim).
PEEKS = (130, 210, 300)
#: Steps sub-agents fork off a session whose turn is in flight, three at once at its whole chain: they read the end
#: its turn resumed from while that turn's new end lands and supersedes it (I3).
FORK_BURSTS = (110, 190, 270)
#: A drain step from which a client turns once more, on a chain of its own with a NaN in its last block, on a context
#: rank with no request and a signing ring free for the whole chain (every block signed: its hand-off has its pre-copy
#: planned; `_nan_after_plan_start`): the refusal reaches the directory only once that pre-copy is planned (NAN_WAIT_S
#: at most, below the directory's signature wait), and the rank takes no step from the plan answer that gave the
#: request tasks until the directory's answer to the refusal reached it (`_nan_plan_pause`; NAN_PAUSE_S at most) -- so
#: on every seed, by construction, it drops segments of planned tasks the rank never issued, and the rank drains them
#: once told which (I20).
NAN_AFTER_PLAN_STEP = 40
NAN_AFTER_PLAN_BLOCKS = 2 * SB
NAN_WAIT_S = 0.6
NAN_PAUSE_S = 0.5  # below the directory's plan_due_s: the pause never times the planned copies out
#: How long a sub-agent bound at its parent's end waits for that parent: past it, it loads all the same (its parent
#: may wait for the device pages its sub-agents hold on its context rank, in its gate or after a restart).
FORK_WAIT_S = 1.5
#: The rollback arm (World(tail=ROLLBACK_TAIL)): mainline's rewind tail (TRTLLM_MOONCAKE_STORE_WINDOW_REWIND_TAIL; 20
#: blocks of 32 tokens in the pool, here ROLLBACK_TAIL blocks of 4). Every end's window snapshot holds its window and
#: the tail below it -- the windows of every point in [end - tail, end] (`World.snap`) --, every context rank's lookups
#: carry the tail (CtxPool.set_rewind_tail), and a session's next turn rewrites the last k blocks of its prompt (with
#: ROLLBACK_REWRITE's odds; k from 1 to two past the tail), then adds 0 to tail + 4 blocks. A turn holds only the window
#: it loaded and what it computed, so its end's own tail is at most the blocks it computed past its resume point
#: (ctx_side.end_tail): a short turn's end registers with a shorter tail, its snapshot whole (nothing is given up:
#: `short_tail`, at the moment). Each seed's first rewrites of a registered end take ROLLBACK_PLAN's depths -- the
#: tail's edge and one past it, by construction --, then random ones; and about half the sessions start with
#: ROLLBACK_SHORT_RUN turns in a row that add fewer blocks than the tail.
ROLLBACK_TAIL = 3
ROLLBACK_REWRITE = 0.5
ROLLBACK_PLAN = (
    ROLLBACK_TAIL + 1,
    ROLLBACK_TAIL,
    1,
    ROLLBACK_TAIL + 1,
    ROLLBACK_TAIL + 2,
    ROLLBACK_TAIL,
    ROLLBACK_TAIL + 1,
)
ROLLBACK_SHORT_RUN = 3


class Violation(AssertionError):
    def __init__(self, check: str, detail: str):
        super().__init__(f"[{check}] {detail}")
        self.check = check


def _seed_of(h: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(h, digest_size=4).digest(), "little")


class Truth:
    """Every block's KV bytes, a function of its chain hash: what any writer of that block writes."""

    def __init__(self):
        self._cache: Dict[Tuple[int, bytes], bytes] = {}

    def page(self, group: int, h: bytes) -> bytes:
        key = (group, bytes(h))
        got = self._cache.get(key)
        if got is None:
            got = self._cache[key] = page_data(
                group, _seed_of(key[1]) ^ (0x5A5A if group == WIN else 0)
            )
        return got

    @staticmethod
    def with_nan(data: bytes) -> bytes:
        return data[:17] + b"\x7f" + data[18:]  # one e4m3 NaN in the first region

    def partial(self, h: bytes, tokens: int) -> bytes:
        """The partial block after the chain's last full block `h`, `tokens` of it: no chain hash names it, nothing
        saves it."""
        return page_data(FA, _seed_of(bytes(h) + b"tail" + bytes([tokens])))

    @staticmethod
    def variant(data: bytes, rank: int) -> bytes:
        """Context rank `rank`'s own recompute of a block: valid, finite KV, bitwise another than the truth (a finite
        e4m3 byte, < 0x7F, stays finite with its sign bit flipped) -- what no writer's signature names."""
        k = 33 + 2 * int(rank)
        return data[:k] + bytes([data[k] ^ 0x80]) + data[k + 1 :]


# ---------------------------------------------------------------------------------------------------------------
# the network


class Links:
    """Every (sender, receiver) link delivers in order, after a random delay of whole steps."""

    def __init__(self, world: "World"):
        self.w = world
        self.q: List[tuple] = []
        self.seq = itertools.count()
        self.last: Dict[Tuple[str, str], float] = {}

    def send(self, src: str, dst: str, msg: dict, payload: bytes = b"", extra: int = 0) -> None:
        rng = self.w.rng
        delay = rng.randint(0, 2) + (rng.randint(3, 10) if rng.random() < 0.08 else 0) + extra
        t = max(self.w.t + delay * STEP, self.last.get((src, dst), -1.0) + 1e-9)
        self.last[(src, dst)] = t
        heapq.heappush(self.q, (t, next(self.seq), src, dst, msg, payload))

    def flush(self, src: str, dst: str) -> None:
        """Every message queued on (src, dst), delivered now in order: a call after them never overtakes them."""
        mine = sorted(x for x in self.q if x[2] == src and x[3] == dst)
        if not mine:
            return
        self.q = [x for x in self.q if not (x[2] == src and x[3] == dst)]
        heapq.heapify(self.q)
        self.last.pop((src, dst), None)
        for _t, _s, s, d, msg, payload in mine:
            self.w.deliver(s, d, msg, payload)

    def due(self) -> None:
        while self.q and self.q[0][0] <= self.w.t + 1e-12:
            _t, _s, src, dst, msg, payload = heapq.heappop(self.q)
            self.w.deliver(src, dst, msg, payload)


class Client:
    """client.DirectoryClient's interface for one peer over the world's network: one hello at construction, `request`
    answered at once after the peer's earlier messages ("unknown" while the world mutes the op), `send` delayed."""

    def __init__(
        self, world: "World", peer: str, role: str, machine: str, on_message=None, **hello
    ):
        self.w, self.peer = world, peer
        self.on_message = on_message
        self._seq = itertools.count(1)
        self._async: Dict[
            int, object
        ] = {}  # seq -> the callback of a request_async not answered yet
        world.peers[peer] = self
        self.hello = self.request("hello", role=role, machine=machine, **hello)
        assert self.hello["status"] == "ok", self.hello

    def request(
        self,
        op: str,
        payload: bytes = b"",
        timeout: Optional[float] = None,
        timeout_s: Optional[float] = None,
        **fields,
    ) -> dict:
        if self.w.muted(self.peer, op):
            return {"status": "unknown", "why": "timeout"}
        self.w.links.flush(self.peer, "dir")
        seq = next(self._seq)
        got = self.w.dir_call(self.peer, dict(fields, op=op, seq=seq), payload)
        if got is None:
            return {"status": "unknown", "why": "timeout"}
        return dict(got[0], payload=got[1])

    def request_async(
        self,
        op: str,
        payload: bytes = b"",
        *,
        callback,
        timeout: Optional[float] = None,
        timeout_s: Optional[float] = None,
        **fields,
    ) -> int:
        """Over the links as a message (delayed, in order), answered when the directory's answer comes back; no
        timeout here (a muted op, or one the directory never answers, waits for good: its caller's bound applies)."""
        seq = next(self._seq)
        if self.w.muted(self.peer, op):
            return seq
        self._async[seq] = callback
        self.w.links.send(
            self.peer,
            "dir",
            dict(fields, op=op, seq=seq),
            payload,
            extra=self.w.extra_delay(self.peer, op, fields),
        )
        return seq

    def send(self, op: str, payload: bytes = b"", **fields) -> bool:
        if op in ("lost", "handoff") and self.peer.startswith("ctx:"):
            self.w.ctx_said.setdefault(str(fields.get("rid")), set()).add(op)
        self.w.links.send(
            self.peer,
            "dir",
            dict(fields, op=op),
            payload,
            extra=self.w.extra_delay(self.peer, op, fields),
        )
        return True

    def pushed(self, msg: dict, payload: bytes) -> None:
        callback = self._async.pop(msg["re"], None) if "re" in msg else None
        if callback is not None:
            callback(dict(msg, payload=payload))
        elif self.on_message is not None:
            self.on_message(msg, payload)

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------------------------------------------
# a machine's mover


class MoverSim:
    """A machine's mover over the real Mover of its arena: an engine's task (mover.MoverLink's `post`) and the
    directory's landing check (`copied`) run a few steps later; the answer goes to the engine, then to the directory
    over the mover's link. Before a task reads its grains, every copy stream of the world is asked whether a queued
    copy still writes them (a violation if so). `flip`: the next landing check finds one bit off in its first page
    (the bytes were corrupted on their way)."""

    def __init__(self, world: "World", arena, layout, gen_source=None, pull_areas=()):
        self.w, self.arena, self.machine = world, arena, arena.machine
        self.peer = f"mv:{self.machine}"
        self.mover = km.Mover(
            arena, layout, threads=1, gen_source=gen_source, pull_areas=pull_areas
        )
        self.lock = threading.Lock()  # (the mover's threads reply: `_land_reply`)
        self.answered: set = set()  # land pulls whose answer came (from `_run`)
        self.follow_ups: Dict[
            int, list
        ] = {}  # land pull -> the mover's later `landed`s (an unsafe one that ended;
        #                                         a multi-part pull's, one naming each unsafe part or several)
        self.unsafe_parts: Dict[
            int, set
        ] = {}  # a multi-part land pull -> the first blocks of its unsafe parts
        self.unsafe_events: Dict[
            int, list
        ] = {}  # a land pull -> its reads' `ended` events (early_follow_up)
        self.q: List[tuple] = []
        self._ids = itertools.count(1)
        self._seq = itertools.count()
        self.flip = 0
        world.peers[self.peer] = self

    def post(self, header, payload=b"", on_result=None, timeout=5.0):
        tid = next(self._ids)
        header = dict(header, task=tid, machine=self.machine)
        if (
            header.get("kind") == "sign" and header.get("group") == FA
        ):  # what this request's writer signs
            first = int(header["meta"]["first"])
            blocks = set(range(first, first + len(header["pages"])))
            self.w.signed.setdefault(str(header["rid"]), set()).update(blocks)
            bad = blocks & self.w.poisoned.get(str(header["rid"]), set())
            if bad and self.w.pad_violation is None:
                self.w.pad_violation = (
                    "poison",
                    f"t={self.w.t:.2f}: {header['rid']} signs blocks {sorted(bad)[:4]} "
                    "it computed over a load whose verdict was bad",
                )
        if header.get("kind") in (
            "readback",
            "pull",
        ):  # answered at once: a loader waits for them in-line
            self._run(header, payload, on_result)
        else:
            self._queue(header, payload, on_result)
        return tid

    def pushed(self, msg: dict, payload: bytes) -> None:
        if msg.get(
            "gen_sources"
        ):  # MoverServer.on_directory: the generation ranks' sources, for pulls
            self.mover.connect_gen_sources(msg["gen_sources"])
        if (
            msg.get("op") == "pull"
        ):  # pull_lazy's write-back, the directory's alone: a land pull into the arena
            task = {k: v for k, v in msg.items() if k != "op"}
            task.update(kind="pull", land=bool(task.get("land", True)))
            task.setdefault("machine", self.machine)
            self._queue(task, payload, None)
            return
        if msg.get("op") != "copied":
            return
        task = {k: v for k, v in msg.items() if k != "op"}
        task["kind"] = "land"
        task.setdefault("machine", self.machine)
        self._queue(task, payload, None)

    def _queue(self, header, payload, on_result) -> None:
        rng = self.w.rng
        delay = rng.randint(0, 2) + (rng.randint(3, 8) if rng.random() < 0.06 else 0)
        if header.get("kind") == "land" and rng.random() < FAULTS["slow_check"]:
            delay += rng.randint(
                55, 80
            )  # past check_timeout_s: answered after the directory gave the check up
            self.w.count("slow_checks")
        if header.get("kind") == "sign" and header.get("group") == FA and self._has_nan(header):
            delay += rng.randint(
                5, 10
            )  # its refusal comes after the blocks' pre-copy was planned (I20)
            if str(header.get("rid")) in self.w.hold_nan:
                header["_nan_until"] = self.w.t + NAN_WAIT_S
        heapq.heappush(
            self.q, (self.w.t + delay * STEP, next(self._seq), header, payload, on_result)
        )

    def _planned(self, rid: str) -> bool:
        """Whether the directory planned a pre-copy of `rid` that its generation rank has not reported yet."""
        req = self.w.d.reqs.get(str(rid))
        return req is not None and any(
            t.kind == "pre" and t.state == "planned" for t in req.tasks.values()
        )

    def _has_nan(self, header) -> bool:
        return any(
            b"\x7f"
            in ctypes.string_at(self.arena.address(Grains(self.machine, *page[0])), 24 << 10)
            for page in header.get("pages") or ()
        )

    def busy(self) -> List[Tuple[int, int]]:
        """(address, bytes) of every grain a queued task still reads."""
        out = []
        for _t, _s, header, _p, _cb in self.q:
            for page in header.get("pages") or ():
                for numa, seg, off, count in page:
                    out.append(
                        (
                            self.arena.address(Grains(self.machine, numa, seg, off, count)),
                            count * GRAIN_BYTES,
                        )
                    )
        return out

    def run_due(self) -> None:
        self.w.flush_pad_answers()  # (the shuffled-answer arm: none left over from a load that did not wait)
        later = []
        while self.q and self.q[0][0] <= self.w.t + 1e-12:
            t, s, header, payload, on_result = heapq.heappop(self.q)
            if header.get("kind") == "land" and str(header.get("rid")) in self.w.break_hold:
                later.append(
                    (t + STEP, s, header, payload, on_result)
                )  # the break probe: its chain stays on its rank
                continue
            until = header.get("_nan_until")
            if until is not None:
                if self.w.t < until and not self._planned(header["rid"]):
                    later.append(
                        (t + STEP, s, header, payload, on_result)
                    )  # until its pre-copy is planned
                    continue
                header = {k: v for k, v in header.items() if k != "_nan_until"}
                self.w.count(
                    "nan_refused_planned"
                    if self._planned(header["rid"])
                    else "nan_refused_unplanned"
                )
            self._run(header, payload, on_result)
        for item in later:
            heapq.heappush(self.q, item)

    def _run(self, header, payload, on_result, late: bool = False) -> None:
        pad = header["kind"] == "pull" and not header.get(
            "land"
        )  # a context rank's pull into its landing pad
        fault = None
        flipped = False
        if (
            pad
            and not late
            and self.w.pad_fault_due
            and self.w.step_no >= self.w.pad_fault_due[0][0]
            and "instance" in (header.get("source") or {})
            and "kind" not in header["source"]
        ):  # a gen rank's HBM
            fault = self.w.pad_fault_due.pop(0)[1]
            self.w.count(f"pad_{fault}")
        if (
            fault == "late"
        ):  # answered PAD_LATE_STEPS from now, its bytes landing then: its loader gives up first
            self.w.pad_late.append(
                (self.w.t + PAD_LATE_STEPS * STEP, self, header, payload, on_result)
            )
            return
        if fault == "unsafe":
            self.w.gen_source.pad_unsafe += 1
        if pad:
            for address, n in self.busy_of(header):
                self.w.pad_pages[address] = (n, "pending")
            if self.w.pad_flip_due and self.w.step_no >= self.w.pad_flip_due[0]:
                self.w.pad_flip_due.pop(0)
                self.w.gen_source.flip = (
                    1  # this pull's first page breaks a bit on its way: its check fails
                )
                self.w.count("pad_flips")
                flipped = True
        if True:
            for address, n in self.busy_of(
                header
            ):  # a pull writes its pad pages first, any other task reads
                (self.w.cpu_writes if header["kind"] == "pull" else self.w.cpu_reads)(address, n)
            if header["kind"] == "land" and self.flip:
                self.flip -= 1
                numa, seg, off, count = header["pages"][0][0]
                byte = ctypes.c_ubyte.from_address(
                    self.arena.address(Grains(self.machine, numa, seg, off, 1)) + 5
                )
                byte.value ^= 1
                self.w.count("land_flips")
            if header["kind"] == "pull" and header.get(
                "land"
            ):  # trusted: the directory's (MoverServer)
                src = self.w.gen_machine.get(int((header.get("source") or {}).get("rank", -1)))
                self.w.count("land_pulls_loopback" if src == self.machine else "land_pulls_remote")
                if src == self.machine and self.w.never_loopback and self.w.pad_violation is None:
                    self.w.pad_violation = (
                        "loopback",
                        f"t={self.w.t:.2f}: land pull {header.get('task')} of "
                        f"{header.get('rid')} lands on {self.machine}, its source rank's own "
                        "machine, under pull_source_rule never",
                    )
                self.w.gen_source.land = True
                flips = getattr(self.w.gen_source, "flips_drawn", 0)
                try:
                    task = self.mover.submit(
                        header, payload, replies=[self._land_reply], trusted=True
                    )
                    if not task.done.wait(30):
                        raise km.MoverError(
                            f"land pull {header.get('task')} did not finish in 30 s"
                        )
                finally:
                    self.w.gen_source.land = False
                op, fields, out = task.answer
                if (
                    int(fields.get("mismatch_pages") or 0)
                    and getattr(self.w.gen_source, "flips_drawn", 0) == flips
                    and self.w.pad_violation is None
                ):  # a mismatch no fault of the world's made
                    self.w.pad_violation = (
                        "pull_bad",
                        f"t={self.w.t:.2f}: land pull {header.get('task')} of "
                        f"{header.get('rid')} from {header['source'].get('instance')}/"
                        f"{header['source'].get('rank')}: {fields.get('mismatch_pages')} of "
                        f"{len(header['pages'])} pages not their signatures, no read broken on "
                        "its way: generation pages that held other bytes when read",
                    )
                if fields.get("pull") == "unsafe":
                    self.w.unsafe_rids.add(str(header.get("rid")))
                    with self.lock:  # (the parts whose follow-up the directory must hear)
                        self.unsafe_parts[int(header["task"])] = {
                            int(r[0]) for r in fields.get("parts") or () if str(r[2]) == "unsafe"
                        }
                if (
                    self.w.unsafe_reads
                ):  # its reads really end -- their late bytes land -- a few steps later (a
                    reads = []  # multi-part pull's every part's read that may still write, together)
                    while self.w.unsafe_reads:
                        reads.append(self.w.unsafe_reads.pop())
                    events = [e for e, _ in reads]
                    self.w.unsafe_ends.append(
                        (
                            self.w.t + self.w.rng.randint(2, 12) * STEP,
                            events,
                            [d for _, ds in reads for d in ds],
                            self,
                            int(header["task"]),
                            fields.get("pull") == "unsafe",
                        )
                    )
                    with (
                        self.lock
                    ):  # (a follow-up that came already, before its reads ended: early_follow_up)
                        self.unsafe_events[int(header["task"])] = events
                        if self.follow_ups.get(int(header["task"])) and not all(
                            e.is_set() for e in events
                        ):
                            self._early(int(header["task"]))
            else:
                op, fields, out = self.mover.run(
                    header, payload, timeout=30, replies=[self.w.pad_follow_up]
                )
                if (
                    pad and self.w.unsafe_reads
                ):  # the pad pull's unstoppable read: its late bytes land later
                    ended, dsts = self.w.unsafe_reads.pop()
                    self.w.pad_unsafe.append(
                        (
                            self.w.t + PAD_LATE_STEPS * STEP,
                            ended,
                            dsts,
                            int(header["task"]),
                            on_result,
                        )
                    )
            if pad:
                state = "passed" if fields.get("ok") and fields.get("pull") == "read" else "refused"
                for address, n in self.busy_of(header):
                    self.w.pad_pages[address] = (n, state)
                if (
                    self.w.pad_merge
                    and int(fields.get("mismatch_pages") or 0)
                    and not flipped
                    and self.w.pad_violation is None
                ):  # (the pad merge arm) no fault of the world's made it
                    self.w.pad_violation = (
                        "pad_bytes",
                        f"t={self.w.t:.2f}: pad pull {header.get('task')} of "
                        f"{header.get('rid')}: {fields.get('mismatch_pages')} of "
                        f"{len(header['pages'])} pages not their signatures, no bit broken on "
                        f"its way (first {fields.get('first')})",
                    )
            if header["kind"] == "readback":
                self.w.readbacks.setdefault(str(header.get("rid")), []).append(
                    bool(fields.get("ok"))
                )
            if header["kind"] == "sign" and fields.get("ok") is not None:
                self.w.check_scan(self, header, fields)
            if header["kind"] == "pull":
                self.w.count(
                    ("land_pulls_" if header.get("land") else "pulls_")
                    + str(fields["pull"])
                    + ("" if fields.get("ok") or fields["pull"] != "read" else "_bad")
                )
            if (
                on_result is not None and pad and self.w.pad_shuffle
            ):  # held: out at the loader's next wait
                self.w.held_answers.append((on_result, op, fields, out, int(header["task"])))
                self.w.pad_held_max = max(self.w.pad_held_max, len(self.w.held_answers))
            elif on_result is not None:
                on_result(op, fields, out)
            if fields.get("pull") in (None, "read") or fields.get(
                "land"
            ):  # MoverServer: a pull that checked
                self.w.links.send(
                    self.peer, "dir", dict(fields, op=op), out
                )  # nothing is the rank's alone

    def _land_reply(self, op: str, fields: dict, payload: bytes) -> None:
        """A land pull's replies, on the mover's threads: its answer (sent by `_run`), then -- an unsafe one, once its
        read really ended -- the mover's `landed` pull failed, held for the world's step (`follow_up`)."""
        tid = int(fields.get("task") or 0)
        with self.lock:
            if tid in self.answered:
                self.follow_ups.setdefault(tid, []).append((op, dict(fields), payload))
                events = self.unsafe_events.get(tid)
                if events is not None and not all(e.is_set() for e in events):
                    self._early(tid)
            else:
                self.answered.add(tid)

    def _early(self, tid: int) -> None:
        """The mover's follow-up of unsafe land pull `tid` came while a read of it may still write: failed at the
        world's next step (the directory would free grains a read still writes)."""
        if self.w.pad_violation is None:
            self.w.pad_violation = (
                "early_follow_up",
                f"t={self.w.t:.2f}: {self.peer} sent the follow-up of unsafe "
                f"land pull {tid} before its reads ended",
            )

    def follow_up(self, tid: int) -> None:
        """The mover's follow-up of unsafe land pull `tid`, whose read the world just let end: to the directory."""
        for _ in range(5000):
            with self.lock:
                got = list(self.follow_ups.get(tid) or ())
                want = self.unsafe_parts.get(tid) or set()
                named = set()
                for _op, f, _p in got:
                    rows = f.get("parts")
                    named |= {int(r[0]) for r in rows} if rows else set(want) | {None}
                if (
                    got and named >= want
                ):  # (every unsafe part's follow-up is in: a multi-part pull's may be several)
                    self.follow_ups.pop(tid, None)
                    self.unsafe_parts.pop(tid, None)
                    self.unsafe_events.pop(tid, None)
                    break
            time.sleep(0.001)
        else:
            self.w.fail(
                "stuck", f"{self.peer}: no follow-up of unsafe land pull {tid} after its read ended"
            )
        for op, fields, payload in got:
            self.w.count("unsafe_follow_ups")
            self.w.links.send(self.peer, "dir", dict(fields, op=op), payload)

    def busy_of(self, header) -> List[Tuple[int, int]]:
        return [
            (self.arena.address(Grains(self.machine, numa, seg, off, count)), count * GRAIN_BYTES)
            for page in header.get("pages") or ()
            for numa, seg, off, count in page
        ]

    def close(self) -> None:
        self.mover.close()


# ---------------------------------------------------------------------------------------------------------------
# sessions and requests


class Session:
    __slots__ = (
        "sid",
        "hashes",
        "turns",
        "next_at",
        "busy",
        "burst",
        "after",
        "peek",
        "nan_planned",
        "m4_probe",
        "m4_cancel",
        "lazy_burst",
        "undrained",
        "short_left",
        "break_probe",
        "given_up",
        "local_probe",
        "gen_move_probe",
        "keep_probe",
    )

    def __init__(self, sid: int, hashes: List[bytes], turns: int, at: float):
        self.sid, self.hashes, self.turns, self.next_at, self.busy = sid, hashes, turns, at, False
        self.burst = False  # a sub-agent of a fork burst: it loads once its parent's turn ended and landed (I3)
        self.after: Optional["Turn"] = None
        self.peek = False  # a client that looks its chain up and goes (no bind)
        self.nan_planned = (
            False  # NAN_AFTER_PLAN_STEP's client: a NaN refused once its pre-copy is planned (I20)
        )
        self.m4_probe: Optional[List[bytes]] = (
            None  # M4_PROBE_STEP's client: the chain its first turn computed
        )
        self.m4_cancel = (
            False  # ... the one whose continuing turn is cancelled at its verdict (I33)
        )
        self.short_left = (
            0  # the rollback arm: answered turns still to add fewer blocks than the tail (in a row)
        )
        self.lazy_burst = False  # LAZY_BURST_STEP's clients: handed off to generation rank 0
        self.undrained = (
            False  # GEN_UNDRAINED_STEP's client: its rank's batch after its plan fails, undrainable
        )
        self.break_probe = (
            False  # BREAK_PROBE_STEP's client: its chain read from its rank as its copy path breaks
        )
        self.given_up = (
            False  # ... and the one handed to that rank once it broke (given up at its receipt)
        )
        self.local_probe = False  # LOCAL_PROBE_STEP's client (the local-tree arm)
        self.gen_move_probe = False  # the eager-pull arm's gen-move probe (GEN_MOVE_PROBE_STEP)
        self.keep_probe = ""  # the keep arm's "orphan" or "sibling" (KEEP_ORPHAN_EVERY)


class Turn:
    """One request of a session, on a context rank and then a generation rank."""

    def __init__(self, rid: int, sess: Session, hashes: List[bytes], ctx: "CtxRank", max_new: int):
        self.rid, self.sess, self.hashes, self.n = rid, sess, hashes, len(hashes)
        self.drid = str(rid)
        self.ctx, self.max_new = ctx, max_new
        self.state = "gate"
        self.end = 0
        self.fa_slots: List[int] = []
        self.win_slots: List[int] = []
        self.cur = 0
        self.fa_known = 0  # its lookup's owned blocks: its save dedupe leaves them out (never signed by its writer)
        self.wrong_load = ""  # what the load brought that is not the truth (decided at the verdict)
        self.nan: set = set()  # blocks this turn computes with a NaN
        self.fault = ""
        self.gen: Optional["GenRank"] = None
        self.greq = None
        self.decode_left = 0
        self.done = False
        self.done_at = 0.0
        self.after: Optional["Turn"] = (
            sess.after
        )  # a fork burst's parent turn: loaded only after it landed
        self.passes = 0  # prefill passes it ran (M4: what it moved is its own only after the first)
        #: the rollback arm: the deeper end whose tail its resume is in (its id, its end block) and the own tail of the
        #: end it resumes at, from its lookup; its own end's tail (at most what it computes past its resume point)
        self.unit: Optional[int] = None
        self.unit_end = 0
        self.unit_tail: Optional[int] = None
        self.own_tail: Optional[int] = None
        #: the local-tree arm: the blocks [0, first) its rank's reuse tree served (its bind loads [first, end)), and
        #: whether its lookup's answer is ignored (LOCAL_PROBE_STEP's third turn: its tree and a recompute)
        self.first = 0
        self.local_only = False
        self.served = 0  # ... the blocks its rank's tree served this run (its hand-off's `local`)
        self.tail_tokens = (
            0  # the partial-tail arm: its prompt's tokens past its last full block (never saved)
        )


class PadCheckedCopies(StreamOrderedCopies):
    """A context rank's load stream: a copy that reads a landing pad page fails the world's `pad` check unless that
    page's pull passed its check (MoverSim records each pad pull's pages and verdict)."""

    def __init__(self, world: "World"):
        super().__init__()
        self.w = world

    def copy(self, dsts, srcs, sizes, stream):
        reads = self.w.check_pad_reads(srcs, sizes)
        due = self.w.pad_h2d_fail_due
        if reads and due and self.w.step_no >= due[0]:  # (World pad_h2d_fails: PAD_H2D_FAIL_STEPS)
            due.pop(0)
            self.w.count("pad_h2d_fails")
            raise RuntimeError("cudaMemcpyAsync failed: injected (a landing pad's H2D)")
        return super().copy(dsts, srcs, sizes, stream)


class CtxRank:
    """A context rank: its CtxPool (threads off, the world's clock), device pages, copy streams, slot lists."""

    def __init__(self, world: "World", machine: str, slot: int, rank: int):
        self.w, self.machine, self.slot, self.rank = world, machine, slot, rank
        self.peer = f"ctx:{machine}:{slot}"
        self.client = None

        def connect(address, role, machine_, on_message=None, **hello):
            self.client = Client(world, self.peer, role, machine_, on_message, **hello)
            return self.client

        directory = kc.DirectoryLink.connect(
            "world",
            machine=machine,
            connect=connect,
            fingerprint=world.fp,
            layout=world.doc,
            numa=0,
            rank=rank,
            name=self.peer,
        )
        ring, check = kc.rank_areas(directory.exports[machine], slot)
        pad = kc.rank_pad(directory.exports[machine], slot)
        self.device = Device(CTX_SLOTS)
        self.load_stream, self.save_stream = PadCheckedCopies(world), StreamOrderedCopies()
        self.limits = kc.ReaderLimits(machine, share=0.25)
        self.load_copier = kr.BatchCopier(
            100 + rank, engine=self.load_stream, events=self.load_stream, limits=self.limits
        )
        self.save_copier = kr.BatchCopier(
            200 + rank, engine=self.save_stream, events=self.save_stream
        )
        self.arenas = kr.RemoteArenas(
            machine, device=None, importer=lambda e: world.arenas[e["machine"]], start=False
        )
        self.arenas.set_local(world.arenas[machine])
        self.pool = kc.CtxPool(
            directory=directory,
            mover=world.movers[machine],
            layout=world.layout,
            machine=machine,
            rank=rank,
            local_arena=world.arenas[machine],
            arenas=self.arenas,
            device_regions=self.device.regions,
            load_copiers=[self.load_copier],
            save_copier=self.save_copier,
            ring=ring,
            check=check,
            mode="unique",
            readback=1.0,
            threads=False,
            clock=lambda: world.t,
            limits=self.limits,
            pad=pad,
            load_is_move=world.m4,
            landed_after_h2d=world.landed_early,
            save_async=world.save_async,
            plan_numpy=world.load_plan_numpy,
            tunables=kc.CtxTunables(
                admit_wait_s=0.0,
                write_wait_s=0.0,
                bind_timeout_s=0.5,
                check_take_s=0.05,
                bind_wait_s=world.bind_wait_s,
                verify_timeout_s=0.05 if world.pad_faults else 2.0,
                retry_s=STEP,
                retry_max_s=4 * STEP,
                answer_ttl_s=5.0,
                gen_piece_bytes=world.pad_piece_grains * GRAIN_BYTES,
                gen_read_timeout_s=0.05 if world.pad_faults else 1.0,
                pad_inflight=world.pad_inflight,
            ),
        )
        if (
            "ctx_plan_reversed" in world.ablate
        ):  # the ablation: every region table's regions in reverse order
            self.pool.region_tables = {
                g: tuple(a[::-1].copy() for a in t) for g, t in self.pool.region_tables.items()
            }
        real_release = (
            self.pool.pad.release
        )  # (the pad-fault arm's timeouts are short: a late pull's loader waits)

        def release(
            region,
        ):  # the `pad_reuse` check, as a slice goes back (then any take may hand it out)
            world.check_pad_release(self.peer, region)
            real_release(region)

        self.pool.pad.release = release
        if world.tail:  # the rollback arm: its lookups carry the tail (TRTLLM_KV_POOL_REWIND_TAIL=0 leaves it out)
            self.pool.set_rewind_tail(world.tail, WINDOW_BLOCKS)
        self.arenas.import_pending()
        self.free_fa, self.free_win = list(range(CTX_SLOTS)), list(range(CTX_SLOTS))
        self.freeing: List[Tuple[List[int], List[int]]] = []
        self.freed: List[
            str
        ] = []  # the requests whose pages `freeing` gives back (the M4 check, before their reuse)
        self.turns: List[Turn] = []
        #: the local-tree arm: its reuse tree -- block hash -> the FA bytes its pages held at a hand-off, oldest first
        self.tree: "OrderedDict[bytes, bytes]" = OrderedDict()
        self.late_saves: List[
            Tuple[float, list]
        ] = []  # the `ctx_late_saves` ablation's passes, by the step they ran

    def streams(self) -> List[StreamOrderedCopies]:
        return [self.load_stream, self.save_stream]


class NicSource(FakeGenSource):
    """The context machines' NIC reads of generation HBM in the pull_lazy arm (FakeGenSource). The faults a step
    plans (`land_faults`) go to the write-back's reads alone -- a land pull reads while `land` is set (MoverSim._run);
    a next turn's reads into its landing pad are the context side's business --: one fails, one breaks a bit on its
    way, one cannot be stopped -- its PadUnsafe carries the Event a source sets once the read has really ended
    (mover.PadUnsafe.ended); the world writes its late bytes over the read's destination and then sets it, a few
    steps later (World.unsafe_ends) --, and one ends in NIXL's ERR while a request of it is still in flight
    (`err_in_flight`): its late bytes land a few steps later whatever its answer, which comes from the mover's own
    classification (mover.read_may_still_write, NixlPullSource's): unsafe, or -- that classified as drained --
    failed, while the bytes are still to come."""

    def __init__(self, world: "World"):
        super().__init__()
        self.w = world
        self.land = False
        self.land_faults = {
            "fail": 0,
            "unsafe": 0,
            "flip": 0,
            "err_in_flight": 1,
        }  # the first land pull's: an error
        self.pad_unsafe = (
            0  # the pad-fault arm: the next pad reads cannot be stopped (MoverSim._run)
        )
        self.flips_drawn = (
            0  # land reads broken one bit on their way so far (the `pull_bad` check's)
        )

    def read(self, instance, rank, generation, pages, dsts, timeout_s):
        fault = next((f for f, n in self.land_faults.items() if n), None) if self.land else None
        if fault is None and not self.land and self.pad_unsafe:
            self.pad_unsafe -= 1
            fault = "unsafe"
        if fault is not None:
            self.land_faults[fault] -= 1
            self.w.count(f"nic_{fault}")
        if fault == "fail":
            self.reads.append((instance, int(rank), int(generation), list(pages)))
            raise RuntimeError("an injected NIC read failure")
        if fault == "unsafe":
            self.reads.append((instance, int(rank), int(generation), list(pages)))
            ended = threading.Event()
            self.w.unsafe_reads.append((ended, [list(spans) for spans in dsts]))
            raise km.PadUnsafe("an injected NIC read that could not be stopped", ended=ended)
        if fault == "err_in_flight":
            self.reads.append((instance, int(rank), int(generation), list(pages)))
            ended = threading.Event()
            self.w.unsafe_reads.append(
                (ended, [list(spans) for spans in dsts])
            )  # it lands later all the same
            if km.read_may_still_write("ERR"):
                raise km.PadUnsafe(
                    "an injected NIXL error, a request of the read still in flight", ended=ended
                )
            raise RuntimeError("an injected NIXL error (a request of the read still in flight)")
        if fault == "flip":
            self.flip += 1
            self.flips_drawn += 1
        return super().read(instance, rank, generation, pages, dsts, timeout_s)


class _FlushingEvent(threading.Event):
    """ctx_side's Event in the shuffled-answer arm: a wait first hands out the pad pull answers the movers hold, in the
    world's random order (World.flush_pad_answers) -- a loader with eight pieces out gets their answers out of order."""

    def wait(self, timeout=None):
        ref = PAD_ANSWER_FLUSH[0]
        hook = ref() if ref is not None else None
        if hook is not None and not self.is_set():
            hook()
        return super().wait(timeout)


def flushing_threading() -> types.ModuleType:
    """The threading module as ctx_side sees it in the shuffled-answer arm: _FlushingEvent for Event, the rest as is."""
    mod = types.ModuleType("threading_with_flushing_events")
    mod.__dict__.update(
        {k: getattr(threading, k) for k in dir(threading) if not k.startswith("__")}
    )
    mod.Event = _FlushingEvent
    return mod


class InterleavedDevice(Device):
    """A generation rank's device in the pad merge arm: a page's full-attention regions next to each other in one pool
    (region r of page p at base + p * page + offset_r: stride the page), so a page -- and a run of pages -- is one
    span of HBM; the window group as Device has it."""

    def __init__(self, slots: int = 64):
        super().__init__(slots)
        self.page = sum(n for n, _el in FA_REGIONS_TRUE)
        self._fa = (ctypes.c_ubyte * (self.page * slots))()

    def regions(self, group: int, page_index: int) -> List[Tuple[int, int]]:
        if group != FA:
            return super().regions(group, page_index)
        if not 0 <= page_index < self.slots:
            raise IndexError(f"page {page_index} of a {self.slots}-slot device")
        base = ctypes.addressof(self._fa) + page_index * self.page
        out, off = [], 0
        for n, _el in FA_REGIONS_TRUE:
            out.append((base + off, n))
            off += n
        return out

    def fa_layout(self) -> List[Tuple[int, int, int]]:
        """(base, stride, size) of each full-attention region: what the generation rank publishes."""
        return [(a, self.page, n) for a, n in self.regions(FA, 0)]

    def span(self) -> Tuple[int, int]:
        return ctypes.addressof(self._fa), self.page * self.slots


def agent_desc(blob: bytes, chunks) -> str:
    """tensorrt_llm's AgentDesc serialization, hex (mover.parse_agent_desc): the NIXL metadata, then the VMM chunks of
    the registrations, then an empty bounce handshake."""
    import struct

    out = struct.pack("<Q", len(blob)) + blob + struct.pack("<Q", len(chunks))
    for chunk in chunks:
        out += struct.pack("<QQQ", *chunk)
    return (out + struct.pack("<Q", 0)).hex()


class BytesAgent:
    """NIXL Python's nixl_agent for the pad merge arm: a READ moves the bytes (memmove, in this process) and -- as
    NIXL does -- a transfer one of whose descriptors is not inside one of this agent's own registrations, or not
    inside one VMM chunk of one of the peer's registrations, is refused at initialize_xfer (the `nixl_desc` check).
    `flip`: the next READ breaks a bit of its first page (the pad flips)."""

    def __init__(self, world: "World", name: str):
        self.w, self.name = world, name
        self.registered: List[Tuple[int, int]] = []
        self.flip = 0

    def register_memory(self, descs, mem):
        self.registered += [(int(d[0]), int(d[1])) for d in descs]

    def add_remote_agent(self, blob):
        return bytes(blob).decode()

    def make_connection(self, name):
        pass

    def remove_remote_agent(self, name):
        pass

    def get_xfer_descs(self, descs, mem):
        return mem, [(int(a), int(n), int(d)) for a, n, d in descs]

    def _refuse(self, why: str):
        if self.w.pad_violation is None:
            self.w.pad_violation = ("nixl_desc", f"t={self.w.t:.2f}: {why}")
        raise RuntimeError(f"NIXL_ERR_NOT_FOUND: {why}")

    def initialize_xfer(self, op, local, remote, name):
        spans, chunks = self.w.nixl_peers[name]
        (_lm, ld), (_rm, rd) = local, remote
        if len(ld) != len(rd):
            self._refuse(f"{len(ld)} local and {len(rd)} remote descriptors")
        for (la, ln, _x), (ra, rn, _y) in zip(ld, rd):
            if ln != rn:
                self._refuse(f"a descriptor pair of {ln} and {rn} B")
            if not any(b <= la and la + ln <= b + n for b, n in self.registered):
                self._refuse(
                    f"local [{la:#x}, +{ln}) is not inside one of {self.name}'s registrations"
                )
            if not any(b <= ra and ra + rn <= b + n for b, n, _d in spans):
                self._refuse(f"remote [{ra:#x}, +{rn}) is not inside one of {name}'s registrations")
            for b, total, chunk in chunks:
                if (
                    b <= ra < b + total
                    and 0 < chunk < total
                    and (ra - b) // chunk != (ra + rn - 1 - b) // chunk
                ):
                    self._refuse(
                        f"remote [{ra:#x}, +{rn}) crosses a VMM chunk of {name} ({chunk} B)"
                    )
        self.w.count("nixl_xfers")
        return SimpleNamespace(local=ld, remote=rd)

    def transfer(self, handle):
        for (la, ln, _x), (ra, _rn, _y) in zip(handle.local, handle.remote):
            ctypes.memmove(la, ra, ln)
        if self.flip and handle.local:
            self.flip -= 1
            byte = ctypes.c_ubyte.from_address(handle.local[0][0] + 7)
            byte.value ^= 1
        return "DONE"

    def check_xfer_state(self, handle):
        return "DONE"

    def release_xfer_handle(self, handle):
        pass


class MergingSource(km.NixlPullSource):
    """The pad merge arm's GenSource: the mover's real NixlPullSource with its merge on, over BytesAgent -- every
    context machine's landing pads registered (`pads`, as make_gen_source registers them), a generation rank's
    published source connected at its first read (here, not on the mover's connect thread: the world keeps its own
    order). Its merge is PAD_MERGE_ENV's and its numpy descriptors PAD_FAST_DESCS_ENV's, as make_gen_source's (the
    arms set them). `flip` as FakeGenSource's (MoverSim
    sets it at PAD_FLIP_STEPS); `hbm` as its, unused."""

    def __init__(self, world: "World", pads):
        nixl = SimpleNamespace(
            nixl_agent=lambda name, config: BytesAgent(world, name),
            nixl_agent_config=lambda **kw: kw,
        )
        super().__init__(
            "kvpool-mover-world",
            pads,
            fa_group=FA,
            nixl=nixl,
            remote_mem="DRAM",
            merge=km.pad_merge(),
            fast_descs=km.pad_fast_descs(),
        )
        self.w = world
        self.hbm: Dict[Tuple[str, int], Device] = {}

    @property
    def flip(self) -> int:
        return self.agent.flip

    @flip.setter
    def flip(self, value: int) -> None:
        self.agent.flip = int(value)

    def connect(self, sources) -> None:
        pass  # (the published sources are connected at their first read)

    def read(self, instance, rank, generation, pages, dsts, timeout_s):
        key = f"{instance}/{int(rank)}"
        if key not in self.peers:
            super().connect({key: self.w.published[key]})
        return super().read(instance, rank, generation, pages, dsts, timeout_s)


class Readable:
    """A generation rank's gen source as GenPool holds it (gen_side.NixlGenSource): its pages are readable where
    they are; the context machines' movers read them from the rank's Device (World.gen_source)."""

    kind = "fake"
    spans: List[List[int]] = []

    def close(self) -> None:
        pass


class GenRank:
    """A generation rank: its GenPool (threads off, the world's clock), device pages, KV cache manager, copy stream;
    GPU `gpu` of its machine's `gpus`, whose host NUMA node is `numa` (the world's truth: its pre-copies must land
    there). Its hello is gen_side.gen_hello's, from its machine's export."""

    def __init__(self, world: "World", machine: str, rank: int, gpu: int, gpus: int, numa: int):
        self.w, self.machine, self.rank, self.numa = world, machine, rank, int(numa)
        self.peer = f"gen:{machine}:{rank}"
        self.device = (
            InterleavedDevice(GEN_SLOTS) if world.pad_merge == "interleaved" else Device(GEN_SLOTS)
        )
        self.stream = StreamOrderedCopies()
        hello = gs.gen_hello(
            instance="g",
            rank=rank,
            fingerprint=world.fp,
            layout=world.doc,
            export=world.exports[machine],
            device=gpu,
            slots=gpus,
        )
        if not world.gen_hello_numa:
            del hello["numa"]
        source = {"kind": "fake", "name": self.peer}
        fa_layout = [
            (a, n, n) for a, n in self.device.regions(FA, 0)
        ]  # (base, stride, size) a region
        if (
            world.pad_merge
        ):  # its pool registered as NixlGenSource publishes it: its spans and their VMM chunks
            if world.pad_merge == "interleaved":
                fa_layout = self.device.fa_layout()
                spans = [self.device.span()]
                chunks = [(spans[0][0], spans[0][1], int(NIXL_CHUNK_PAGES * self.device.page))]
            else:
                spans = [(a, n * GEN_SLOTS) for a, _st, n in fa_layout]
                chunks = [(a, total, 3 * n) for (a, total), (_a, _st, n) in zip(spans, fa_layout)]
            source = {
                "kind": "nixl",
                "name": self.peer,
                "desc": agent_desc(self.peer.encode(), chunks),
                "spans": [[a, n, 0] for a, n in spans],
                "regions": {str(FA): [list(r) for r in fa_layout]},
                "page_bytes": sum(n for _a, _st, n in fa_layout),
            }
            world.published[f"g/{rank}"] = source
            world.nixl_peers[self.peer] = ([(a, n, 0) for a, n in spans], chunks)
        hello.update(name=self.peer, gen_source=source)
        self.client = Client(world, self.peer, "gen", machine, **hello)
        world.gen_source.hbm[("g", rank)] = self.device  # what the context machines' movers pull
        link = gs.GenDirectory(self.client, timeout_s=0.05)
        self.client.on_message = link.pushed
        self.events = FlakyRecord(self.stream)
        copier = kr.BatchCopier(
            300 + rank, engine=self.stream, events=self.events, batch_pages=64, max_inflight=4
        )
        arenas = kr.RemoteArenas(machine, device=None, start=False)
        arenas.set_local(world.arenas[machine])
        self.kvm = FakeKvManager(
            world,
            rank,
            self.device,
            window_release=world.release_window,
            **({"win_slots": LAZY_WIN_SLOTS} if world.lazy else {}),
        )
        regions = fa_layout
        lazy = dict(
            writeback="pull_lazy",
            groups=gs.PoolGroups(
                layers={FA: (FA_PG, False), WIN: (WIN_PG, True)},
                fa=FA_PG,
                win=(WIN_PG,),
                stats=self.kvm.stats,
            ),
        )
        self.pool = gs.GenPool(
            directory=link,
            layout=world.layout,
            fa_regions=regions,
            machine=machine,
            gen=("g", rank),
            arenas=arenas,
            copier=copier,
            quota_gibps=world.gibps,
            lead_s=0.05,
            tunables=gs.GenTunables(
                step_s=STEP * (1 + 0.1 * (rank % 4)),
                request_timeout_s=0.05,
                retry_s=STEP,
                retry_max_s=4 * STEP,
                lost_hold_s=WORLD_LOST_HOLD_S,
            ),
            threads=False,
            clock=lambda: world.t,
            wall=lambda: world.t,
            strict=False,
            pool_pages=GEN_SLOTS,
            source=Readable(),
            release_window=world.release_window,
            **(
                lazy
                if world.lazy
                else dict(lazy, writeback="pull")
                if world.pull and world.release_window
                else {"writeback": "pull"}
                if world.pull
                else {}
            ),
            copy_sync=self.claim_drain
            if "gen_unconfirmed_drain" in world.ablate
            else self.drain_stream,
            lost_ack=world.gen_lost_ack,
            ablate=world.ablate & {"gen_break_frees_named", "gen_lost_frees_before_ack"},
        )
        link.on_landed = self.pool.on_directory_message
        self.reqs: Dict[int, Turn] = {}
        self.every = (
            2 if rank % 3 == 2 else 1
        )  # a slower rank steps every other world step: the ranks' steps differ
        self.frozen_until = 0.0  # no step of this rank before then (`World._nan_plan_pause`)
        self.undrained_armed = False  # its next batch fails undrainable (`World._undrained_plan`)

    def drain_stream(self) -> None:
        """The pool's copy_sync: every copy queued on this rank's stream runs (cuStreamSynchronize)."""
        self.stream.wait(len(self.stream.issued))

    def claim_drain(self) -> None:
        """`gen_unconfirmed_drain`'s copy_sync: says drained, runs nothing."""


class FlakyRecord:
    """A generation rank's copy stream as its copier's events (StreamOrderedCopies), whose `record` raises while `fail`
    is set -- the event of BatchCopier's drain after a failed issue, as a real copy thread once could make none: the
    copier cannot drain, and what reached the stream stays queued until the stream next runs."""

    def __init__(self, stream: StreamOrderedCopies):
        self.stream, self.fail = stream, 0

    def record(self, stream):
        if self.fail:
            self.fail -= 1
            raise RuntimeError("cudaEventCreateWithFlags failed: 2")
        return self.stream.record(stream)

    def wait(self, mark):
        return self.stream.wait(mark)

    def query(self, mark):
        return self.stream.query(mark)

    def release(self, mark):
        return self.stream.release(mark)


# ---------------------------------------------------------------------------------------------------------------
# the world


class World:
    def __init__(
        self,
        seed: int,
        ablate=(),
        topology: str = "g1",
        steps: int = 320,
        drain: int = 400,
        sessions: int = 12,
        bind_wait_s: float = 1.0,
        gen_hello_numa: bool = True,
        gen_writeback: str = "d2h",
        load_is_move: bool = False,
        tail: int = 0,
        pad_inflight: int = 2,
        pad_flips: bool = False,
        pad_h2d_fails: bool = False,
        pad_faults: bool = False,
        pull_parts: bool = False,
        gen_lost_ack: Optional[bool] = None,
        local_tree: bool = False,
        early_demote: bool = False,
        partial_release: bool = False,
        release_window: bool = False,
        partial_tail: bool = False,
        landed_early: bool = False,
        save_async: bool = False,
        load_plan_numpy: bool = False,
        pull_source_rule: Optional[str] = None,
        pad_merge: Optional[str] = None,
        pad_shuffle: bool = False,
        keep: bool = False,
    ):
        """`pull_parts` (pull_lazy): every mover says pull_parts and the directory sends it pulls of
        several segments of one chain, the real Mover answering a verdict a part. `local_tree`: the local-tree arm
        (the module doc). `early_demote` (off by default in the pool: its own arm -- it moves what the LRU
        takes, and with it the other arms' exposure). `partial_release`: the generation ranks' KV caches take
        release_block_pages (the C++ manager's: GenPool gives back a held request's landed blocks while it holds the
        rest), `release_window` their
        window groups too, released at holds (RELEASE_WINDOW_ENV). `partial_tail`: the
        partial-tail arm, `landed_early` the landed-after-H2D arm (the module doc). `pull_source_rule`: the directory's
        (default its own, room); "never" also arms the `loopback` check. `keep`: the keep arm (pull_lazy; KEEP_OPTS)."""
        if gen_writeback not in ("d2h", "pull", "pull_lazy"):
            raise ValueError(f"gen_writeback {gen_writeback!r}: d2h, pull or pull_lazy")
        if keep and gen_writeback != "pull_lazy":
            raise ValueError("the keep arm is pull_lazy's")
        self.keep = bool(keep)
        self.lazy = (
            gen_writeback == "pull_lazy"
        )  # finished chains held on their ranks, pulled when a rank is short
        #: the movers pull from generation HBM: pull_lazy, or pull -- every finished chain at once (eager)
        self.pull = gen_writeback in ("pull", "pull_lazy")
        self.pull_parts = bool(pull_parts) and self.lazy
        #: the generation ranks' LOST_ACK_ENV: on in the d2h arms (the break probe's); the pull_lazy arms' exposure
        #: counters were tuned without it, so it is off there unless asked (the pull_lazy lost-ack arm) -- and in the
        #: eager-pull arm (lost ack off)
        self.gen_lost_ack = (not self.pull) if gen_lost_ack is None else bool(gen_lost_ack)
        self.m4 = bool(
            load_is_move
        )  # M4: a continuing request's verified pages are its moved segments' one copy
        self.local_tree = bool(
            local_tree
        )  # every context rank's reuse tree; a recompute of an owned block a variant
        self.local_probe: Optional[Session] = None  # LOCAL_PROBE_STEP's client
        self.gen_machine: Dict[
            int, str
        ] = {}  # generation rank -> its machine (the `loopback` check)
        self.local_had = 0  # ... the blocks of its chain the host held when its last turn started
        self.tail = int(
            tail
        )  # the rollback arm: the rewind tail of every end's window snapshot (blocks)
        self.pad_inflight = int(
            pad_inflight
        )  # a load's landing pad pieces in flight (TRTLLM_KV_POOL_PAD_INFLIGHT)
        #: the pad merge arm: pad reads through the real NixlPullSource, merged, over BytesAgent; the generation
        #: ranks' published sources ("g/<rank>") and, by agent name, their registrations' spans and VMM chunks
        self.pad_merge = pad_merge
        if pad_merge not in (None, "interleaved", "v2"):
            raise ValueError(f"pad_merge {pad_merge!r}: interleaved or v2")
        if self.pad_merge and (gen_writeback != "d2h" or pad_faults):
            raise ValueError("the pad merge arms read the landing pads alone: d2h, no pad faults")
        self.published: Dict[str, dict] = {}
        self.nixl_peers: Dict[str, tuple] = {}
        #: the shuffled-answer arm (ctx_side's threading as flushing_threading()): every pad pull's answer is held
        #: until its loader next waits, then all held ones go out in a random order (`flush_pad_answers`); the most
        #: held at once -- the pieces a loader really had out
        self.pad_shuffle = bool(pad_shuffle)
        self.held_answers: List[tuple] = []
        self.pad_held_max = 0
        PAD_ANSWER_FLUSH[0] = (
            weakref.WeakMethod(self.flush_pad_answers) if self.pad_shuffle else None
        )
        #: a piece's pages: 4 (a slice of PAD_GRAINS * depth / 2 grains); the shuffled-answer arm's 1 -- a load of 8
        #: pages has eight pieces out, its pad exactly eight slices
        self.pad_piece_grains = 1 if self.pad_shuffle else 4
        #: every landing pad page a pull wrote: its first byte's address -> (bytes, its pull's state: "pending" until
        #: the mover answered, then "passed" or "refused"), and the steps whose next pull breaks a bit (the `pad` check)
        self.pad_pages: Dict[int, Tuple[int, str]] = {}
        self.pad_flip_due = list(PAD_FLIP_STEPS) if pad_flips else []
        self.pad_h2d_fail_due = list(PAD_H2D_FAIL_STEPS) if pad_h2d_fails else []
        self.pad_faults = bool(pad_faults)
        self.pad_fault_due = list(PAD_FAULT_STEPS) if pad_faults else []
        #: pad pulls answered late (due t, its mover, header, payload, on_result) and unsafe reads' late bytes (due t,
        #: ended, destination spans): until they landed, no slice of theirs may go back (`pad_reuse`)
        self.pad_late: List[tuple] = []
        self.pad_unsafe: List[tuple] = []
        #: the movers' `pull_ended` of pad pulls answered unsafe, by task, until _pad_due hands each to its loader
        self.pad_ended: Dict[int, dict] = {}
        self.pad_ended_cv = threading.Condition()
        #: a `pad` or `pad_reuse` failure seen inside a copy or a loader: (check, detail), raised at the step's start
        self.pad_violation: Optional[Tuple[str, str]] = None
        self.rewrite_plan = list(ROLLBACK_PLAN) if self.tail else []
        # the rollback arm: each registered end's own tail, as its writer was told
        self.end_tails: Dict[bytes, int] = {}
        self.rng = random.Random(seed)
        self.seed, self.ablate, self.steps, self.drain = seed, frozenset(ablate), steps, drain
        LIVE_WORLDS.add(self)
        self.closing_quietly = bool(
            self.ablate
        )  # an ablated world may leave a component unable to close cleanly
        self.bind_wait_s = float(
            bind_wait_s
        )  # a context rank's bind waits this long for landing segments (prod: 2 s)
        self.gen_hello_numa = bool(
            gen_hello_numa
        )  # a generation rank says its GPU's NUMA node at hello
        self.topology = topology
        #: Every input of the directory in order -- each message (`_dir`) and each tick, at its world time -- and the
        #: digest of what it answered: written on any failure (`write_trace`), driven again by `replay`.
        self.trace: List[dict] = []
        self.t = 0.0
        self.layout = small_layout()
        self.fp = self.layout.fingerprint()
        self.doc = km.layout_doc(self.layout)
        self.truth = Truth()
        self.stats: Dict[str, int] = {}
        #: per context rank: its hand-offs' prompt tokens, tree and pool tokens (_check_token_ledger)
        self.token_truth: Dict[str, Dict[str, int]] = {}
        self.peers: Dict[str, object] = {}
        self.links = Links(self)
        self.gibps = gibps_for(4, STEP)
        self.d = kd.Directory(
            self.fp,
            clock=lambda: self.t,
            wall=lambda: self.t,
            ablate=self.ablate - frozenset(WORLD_ABLATIONS),
            precopy_gibps=self.gibps,
            load_is_move=self.m4,
            **OPTS,
            **(LAZY_OPTS if self.lazy else {"gen_writeback": "pull"} if self.pull else {}),
            **({"pull_parts": True} if self.pull_parts else {}),
            **({"pull_source_rule": pull_source_rule} if pull_source_rule else {}),
            **({"early_demote": True} if early_demote else {}),
            **(KEEP_OPTS if keep else {}),
        )
        if keep:
            self.d._keep_take = self._keep_order(
                self.d._keep_take
            )  # (lazy_order as it takes a chain)
        self.never_loopback = pull_source_rule == "never"  # (the `loopback` check)
        if self.pull:
            self._count_moved_pulls()
        self.readbacks: Dict[
            str, List[bool]
        ] = {}  # rid -> its read-backs' verdicts, as the movers answered them
        self.ctx_said: Dict[
            str, set
        ] = {}  # rid -> what its context rank sent of lost / handoff (M4's checks)
        #: the M4 arm: each page-freeing path twice more, on requests whose pages are the one copy of what they moved
        self.m4_cancels = [p for p in CANCEL_PATHS for _ in range(2)] if self.m4 else []
        self.lazy_selected: set = (
            set()
        )  # pull_lazy: the chains (directory rids) the directory selected to pull
        self.land_pulled: set = (
            set()
        )  # rids a land pull was ordered for (their chains began landing)
        self.unsafe_rids: set = (
            set()
        )  # rids an unsafe land pull of which left its reservation short (quarantine)
        self.lazy_ended: Dict[
            str, float
        ] = {}  # pull_lazy: rid -> when the directory took its first gen_end
        self.lazy_under: Dict[
            str, tuple
        ] = {}  # pull_lazy: gen "g/<rank>" -> (its room in hand, selections since)
        self.left_under: Dict[
            str, tuple
        ] = {}  # keep: gen -> (... , chains left on it for younger ends under it)
        self.keep_harmed: Dict[
            bytes, tuple
        ] = {}  # keep: an end key -> (its end, the drop): a younger end it voided
        self.keep_tail = None  # keep: (the host LRU's oldest place -- or the chain's, none --, the chain) at a drop
        self.keep_forked: set = set()  # keep: the orphans' sessions whose sibling forked
        self.use: Dict[bytes, float] = {}
        self.demoted_keys = (
            set()
        )  # ends demoted (early_demote), as the events say: their LRU order is earlier
        #: rid -> the segments a bind of it marked to move at its hand-off (key -> (start, blocks, grant)), until its
        #: hand-off or lost -- or, for one its grant's load did not write (outside the load_done's `used`), that
        #: load_done (I60: its mark and pin let go there)
        self.pinned: Dict[str, Dict[bytes, Tuple[int, int, int]]] = {}
        self.lost_seen: set = set()
        self.hold_nan: set = (
            set()
        )  # requests whose NaN refusal waits for their pre-copy to be planned (I20)
        self.nan_paused: Dict[
            str, "GenRank"
        ] = {}  # ... whose rank pauses until the refusal's answer reached it
        self.nan_waiting: Optional[Session] = (
            None  # NAN_AFTER_PLAN_STEP's client, until a context rank is free
        )
        self.undrained: Optional[Session] = None  # GEN_UNDRAINED_STEP's client, until it started
        self.undrained_rid: Optional[str] = None  # ... its request, once it started
        #: (rid, grant) -> the generation pages (rank, page slot) a bind gave a context rank to read where they are
        #: (gen_reads), until its load_done or its lost reached the directory: the `gen_read` check
        self.gen_reading: Dict[Tuple[str, int], set] = {}
        self.break_probe: Optional[Session] = None  # BREAK_PROBE_STEP's client
        self.gm_probe: Optional[Session] = None  # the eager-pull arm's gen-move probe, its try now
        self.gm_tries = 0
        self.gm_ended = 0  # ... the step its try's second turn was seen ended
        self.gm_hold: set = (
            set()
        )  # ... the directory rid of its first turn: not pulled until its next turn ended
        self.break_hold: set = (
            set()
        )  # its first turn's rid while its landing checks wait (its chain stays on its rank)
        self.break_rank: Optional["GenRank"] = (
            None  # its first turn's generation rank, once that turn was taken
        )
        self.break_target: Optional["GenRank"] = (
            None  # the rank that broke, until the given-up client is handed to it
        )
        self.given_up: Optional[Session] = None  # that client, until it started
        self.m4_probes: List[Session] = []  # M4_PROBE_STEP's clients (the M4 arm with d2h)
        self.nan_heard: set = set()  # ... whose refusal reached the directory
        #: (rid, grant) -> the host grains a bind gave a context rank to read, until its load_done (or its lost)
        self.reading: Dict[Tuple[str, int], set] = {}
        self.handed: set = set()  # requests whose hand-off the directory took
        self.moved: Dict[
            str, set
        ] = {}  # blocks of segments that moved to a request at its hand-off (with their sigs)
        self.signed: Dict[
            str, set
        ] = {}  # blocks each request's writer gave its mover to sign (the movers' sign tasks)
        self.lease_check = (
            True  # the release check; off, a pull's check in the landing pad is the only line left
        )
        self.quotas: Dict[int, int] = {}
        self.ended: set = (
            set()
        )  # generation request ids whose decode ended (FakeKvManager's ReleasingKvCache)
        self.gen_lost: set = (
            set()
        )  # requests a generation rank gave up (never received): nothing of them is held
        self.corrupted: set = set()  # block hashes whose host copy the world flipped a bit of
        self.partial_release = bool(
            partial_release
        )  # the generation ranks' caches take release_block_pages
        self.release_window = bool(
            release_window
        )  # ... window groups too, released at holds (RELEASE_WINDOW_ENV)
        self.partial_tail = bool(
            partial_tail
        )  # every prompt ends in a partial block its decode appends to
        #: the context ranks' LANDED_AFTER_H2D (the landed-after-H2D arm); `poisoned`: rid -> the blocks a turn
        #: computed over a load whose verdict turned bad (never to be signed: `poison`)
        self.landed_early = bool(landed_early)
        #: the asynchronous-save arm (SAVE_ASYNC_ENV): each context rank's `snapshot` only queues its pass, which runs
        #: at the rank's next step start -- the executor's join before its scheduler allocates pages -- or when the
        #: request ends here (`handoff` / `release` drain first). The `ctx_late_saves` ablation: a pass's copy-on-save
        #: issued only two steps later, after its request may have ended and its pages been reused (no join)
        self.save_async = bool(save_async)
        #: the numpy load plans' arm (LOAD_PLAN_NUMPY_ENV): every context rank's loads and read-backs planned from
        #: its region tables. The `ctx_plan_reversed` ablation: the tables' regions in reverse order (each region still
        #: gets its own size: a page's bytes land in the wrong regions)
        self.load_plan_numpy = bool(load_plan_numpy) or "ctx_plan_reversed" in self.ablate
        self.poisoned: Dict[str, set] = {}
        self.gen_source = (
            NicSource(self) if self.pull or self.pad_faults else FakeGenSource()
        )  # every context
        #                                                                    machine's mover pulls
        #                                                                    generation HBM through it
        self.unsafe_reads: List[
            tuple
        ] = []  # pull_lazy: (ended, destination spans) of the unstoppable read just made
        self.unsafe_ends: List[
            tuple
        ] = []  # ... (when it really ends, ended, spans, its mover, its land pull, whether
        #                                      its answer was unsafe: a follow-up comes then)
        self.mute: Dict[Tuple[str, str], float] = {}
        self.slow: Dict[Tuple[str, str], int] = {}
        ctx_side, gen_side = TOPOLOGIES[topology]
        self.arenas = {}
        self.exports = exports = {}
        #: each generation machine's GPUs by host NUMA node: 0, 1 and 2, 3 as on a GB300 tray; every other DEP16
        #: machine 0, 2 and 1, 3 -- a node's GPUs as its export's rows name them, not by the order of the GPUs
        self.gen_gpus = {
            m: {
                n: [
                    j
                    for j in range(ranks)
                    if (j % GEN_NUMAS if i % 2 else j * GEN_NUMAS // ranks) == n
                ]
                for n in range(GEN_NUMAS)
            }
            for i, (m, ranks) in enumerate(gen_side)
        }
        for machine, ranks in ctx_side:
            segs = CTX_SEGMENTS + (
                2 if self.pad_inflight > 4 else 0
            )  # eight slices a rank: as much room left
            a = self.arenas[machine] = ka.AnonArena.create(
                machine, {0: segs * SEG}, segment_bytes=SEG, lock=False
            )
            exports[machine] = dict(
                km.hello_export(
                    a,
                    mover_config(
                        ring_grains=16,
                        check_grains=8,
                        slots=ranks,
                        pad_grains=PAD_GRAINS * self.pad_inflight // 2 * self.pad_piece_grains // 4,
                    ),
                ),
                kind="cumem",
                pid=1,
            )
            if (
                self.pull and not keep
            ):  # its arena registered for the write-back: the directory's land pulls go here
                exports[machine]["writeback"] = (
                    True  # (the keep arm: the generation machines' alone)
                )
                exports[machine]["pull_parts"] = self.pull_parts
        for machine, _ranks in gen_side:
            segs = KEEP_SEGMENTS if keep else SEGMENTS
            self.arenas[machine] = ka.AnonArena.create(
                machine, {n: segs * SEG for n in range(GEN_NUMAS)}, segment_bytes=SEG, lock=False
            )
            exports[machine] = fake_cumem_export(
                machine, segs, role="gen", numas=GEN_NUMAS, devices_by_numa=self.gen_gpus[machine]
            )
            if self.pull and (
                not keep or machine == gen_side[0][0]
            ):  # ... and here: every mover the gate starts
                exports[machine]["writeback"] = True  # reads generation HBM (keep: g0's)
                exports[machine]["pull_parts"] = self.pull_parts
        ctx_machines = {m for m, _ in ctx_side}
        self.gen_machines = {m for m, _ in gen_side}
        if (
            self.pad_merge
        ):  # every context machine's pads registered with the one agent, as make_gen_source does
            pads = [
                span
                for m in sorted(ctx_machines)
                for span in self.arenas[m].spans(
                    [Grains(m, *(int(x) for x in run)) for run in km.pad_areas(exports[m])]
                )
            ]
            self.gen_source = MergingSource(self, pads)
        self.movers = {
            m: MoverSim(
                self,
                a,
                self.layout,
                self.gen_source if m in ctx_machines or self.pull else None,
                km.pad_areas(exports[m]),
            )
            for m, a in self.arenas.items()
        }
        for m in self.arenas:
            self.dir_call(
                f"mv:{m}",
                {
                    "op": "hello",
                    "seq": 0,
                    "role": "mover",
                    "machine": m,
                    "fingerprint": self.fp,
                    "export": exports[m],
                },
                b"",
            )
        self.ctx = [
            CtxRank(self, m, s, 8 * i + s)
            for i, (m, ranks) in enumerate(ctx_side)
            for s in range(ranks)
        ]
        self.gen: List[GenRank] = []
        for m, ranks in gen_side:
            for j in range(ranks):
                (numa,) = [n for n, gpus in self.gen_gpus[m].items() if j in gpus]
                self.gen_machine[len(self.gen)] = m
                self.gen.append(GenRank(self, m, len(self.gen), gpu=j, gpus=ranks, numa=numa))
        self.gen_by_peer = {g.peer: g for g in self.gen}
        self.sessions: List[Session] = []
        self.sys = self._chain(b"sys", SYS_BLOCKS)
        self.turns: Dict[int, Turn] = {}
        self._rids = itertools.count(1)
        self.fault_plan = [f for f in TURN_FAULTS for _ in range(PLANNED_EACH)] + list(
            PLANNED_EXTRA
        )
        self.rng.shuffle(self.fault_plan)
        self.rng.shuffle(self.m4_cancels)
        self.step_no = 0
        for _ in range(sessions):
            self._new_session(self.sys, 0.0)

    # ---- plumbing ----

    def count(self, key: str, n: int = 1) -> None:
        self.stats[key] = self.stats.get(key, 0) + n

    def flush_pad_answers(self) -> None:
        """The shuffled-answer arm: every held pad pull answer out, in a random order (counted when it is not the
        order of their posts: pad_answers_reordered). Ablated (pad_answer_fifo): each answer to the callback of the
        pull posted after its own (the last one's to the first's) -- a link that routes answers by their place, not by
        their task, whenever two or more are out."""
        held, self.held_answers = self.held_answers, []
        if not held:
            return
        posted = sorted(held, key=lambda h: h[4])
        self.rng.shuffle(held)
        if [h[4] for h in held] != [h[4] for h in posted]:
            self.count("pad_answers_reordered")
        if "pad_answer_fifo" in self.ablate:
            routed = [(posted[(i + 1) % len(posted)][0], h) for i, h in enumerate(posted)]
        else:
            routed = [(h[0], h) for h in held]
        for cb, (_own, op, fields, out, _task) in routed:
            cb(op, fields, out)

    def fail(self, check: str, detail: str) -> None:
        raise Violation(check, f"seed {self.seed} t={self.t:.2f} {sorted(self.ablate)}: {detail}")

    def muted(self, peer: str, op: str) -> bool:
        return self.mute.get((peer, op), -1.0) > self.t

    def extra_delay(self, peer: str, op: str, fields: dict) -> int:
        return self.slow.pop((op, str(fields.get("rid"))), 0)

    def needed(self, urid: str, block: int) -> bool:
        if int(urid) in self.gen_lost:
            return False  # its rank never had its KV: the directory loses those blocks on the rank's `lost`
        req = self.d.reqs.get(str(urid))
        if req is None:
            return False
        return any(s.start <= block < s.start + s.n for s in self.d._gen_owned(req)) or any(
            cp.readers and cp.first <= block < cp.first + len(cp.pages) for cp in req.gencopies
        )

    def streams(self) -> List[StreamOrderedCopies]:
        return [s for c in self.ctx for s in c.streams()] + [g.stream for g in self.gen]

    def cpu_reads(self, address: int, n: int) -> None:
        for st in self.streams():
            st.host_read(address, n)

    def check_scan(self, mv: "MoverSim", header: dict, fields: dict) -> None:
        """A sign task's non-finite count is the world's own, by the layout's true element widths: an e4m3 region
        by its NaN byte, a BF16 one by an all-ones exponent (`scan`: a width read wrong finds NaNs that are not)."""
        group = int(header["group"])
        regions = FA_REGIONS_TRUE if group == FA else WIN_REGIONS_TRUE
        want = 0
        for page in header["pages"]:
            data = b"".join(
                ctypes.string_at(mv.arena.address(Grains(mv.machine, *r)), r[3] * GRAIN_BYTES)
                for r in page
            )[:PAGE]
            at = 0
            for n, element in regions:
                chunk = np.frombuffer(
                    data[at : at + n], dtype=np.uint8 if element == "e4m3" else "<u2"
                )
                want += (
                    int(np.count_nonzero((chunk & 0x7F) == 0x7F))
                    if element == "e4m3"
                    else int(np.count_nonzero((chunk & 0x7F80) == 0x7F80))
                )
                at += n
        if int(fields.get("nonfinite") or 0) != want:
            self.fail(
                "scan",
                f"a sign of {len(header['pages'])} group {group} pages found {fields.get('nonfinite')} "
                f"non-finite elements, the true widths {want}",
            )

    def _count_moved_pulls(self) -> None:
        """The pull arms: each pull order's segments that last moved by a gen move (Directory._moved_at, "gen_move"),
        counted by blocks and by how long ago (`pull_of_gen_moved_blocks`, `_le1s` / `_le10s` / `_gt10s`): a segment
        queued for its pull, given another request by a next turn's gen move, pulled from the new rank's pages."""
        real, pullable = self.d._pull_task, self.d._pullable
        self.d._pullable = lambda x: x.rid not in self.gm_hold and pullable(
            x
        )  # (the gen-move probe's first chain)

        def pull_task(s, arena, runs, mover, now, more=()):
            for x in [s] + [y for y, _r in more]:
                moved = self.d._moved_at.get(x.key)
                if moved is not None and moved[1] == "gen_move":
                    ago = now - moved[0]
                    self.count("pull_of_gen_moved_blocks", x.n)
                    self.count(
                        "pull_of_gen_moved_blocks_"
                        + ("le1s" if ago <= 1 else "le10s" if ago <= 10 else "gt10s"),
                        x.n,
                    )
            return real(s, arena, runs, mover, now, more)

        self.d._pull_task = pull_task

    def check_pad_release(self, peer: str, region) -> None:
        """The `pad_reuse` check, as a rank gives a landing pad slice back: no pull answered late or unsafe may still
        write it (once back, any loader may take it). Seen inside the loader or a reader's callback: raised by the
        next step (pad_violation)."""
        lo, hi = int(region.address), int(region.address) + int(region.nbytes)
        pending = [
            ("late", h.get("rid"), [a for a, _n in mv.busy_of(h)])
            for _due, mv, h, _p, _cb in self.pad_late
        ]
        pending += [
            ("unsafe", None, [int(a) for spans in dsts for a, _n in spans])
            for _due, _e, dsts, _task, _cb in self.pad_unsafe
        ]
        for kind, rid, addresses in pending:
            if any(lo <= a < hi for a in addresses) and self.pad_violation is None:
                self.pad_violation = (
                    "pad_reuse",
                    f"t={self.t:.2f}: {peer} gives landing pad slice back "
                    f"{region.index} while a pull answered {kind} (of {rid}) may still write it",
                )

    def pad_follow_up(self, op: str, fields: dict, _payload: bytes) -> None:
        """A mover's reply to a pad pull besides its answer (MoverSim._run hands that over): its `pull_ended`."""
        if op == "pull_ended":
            with self.pad_ended_cv:
                self.pad_ended[int(fields["task"])] = fields
                self.pad_ended_cv.notify_all()

    def _pad_due(self) -> None:
        """The pad-fault arm: pulls answered late run now -- their bytes land, their answer reaches the loader that
        gave up on them --, unsafe reads' late bytes land; each then ends, and its mover's `pull_ended` reaches the
        loader now (as a rank's MoverLink would hand it over)."""
        for item in [x for x in self.pad_late if x[0] <= self.t + 1e-12]:
            self.pad_late.remove(item)
            _due, mv, header, payload, on_result = item
            mv._run(header, payload, on_result, late=True)
        for item in [x for x in self.pad_unsafe if x[0] <= self.t + 1e-12]:
            self.pad_unsafe.remove(item)
            _due, ended, dsts, task, on_result = item
            for spans in dsts:
                for address, n in spans:
                    self.cpu_writes(address, n)
                    ctypes.memset(address, 0xDD, n)
            ended.set()
            with self.pad_ended_cv:
                self.pad_ended_cv.wait_for(lambda: task in self.pad_ended, timeout=10)
                fields = self.pad_ended.pop(task, None)
            if fields is None:
                self.fail(
                    "pad_ended",
                    f"t={self.t:.2f}: no pull_ended of pad pull {task} 10 s after its read ended",
                )
            self.count("pad_ended")
            on_result("pull_ended", fields, b"")

    def check_pad_reads(self, srcs, sizes) -> bool:
        """The `pad` check: a copy out of a landing pad page only once that page's pull passed its check. Seen here,
        inside the copier's submit (whose callers count an exception as a failed load), and raised by the next step.
        Returns whether the copy reads a landing pad page."""
        reads = False
        for src, n in zip(srcs, sizes):
            src = int(src)
            for start, (length, state) in self.pad_pages.items():
                if start <= src < start + length:
                    if state != "passed" and self.pad_violation is None:
                        self.pad_violation = (
                            "pad",
                            f"t={self.t:.2f}: a copy of {int(n)} B reads landing pad page "
                            f"{start:#x}, whose pull is {state}: a pad's bytes reach a KV page "
                            "before their check passed",
                        )
                    self.count("pad_h2d")
                    reads = True
                    break
        return reads

    def cpu_writes(self, address: int, n: int) -> None:
        for st in self.streams():
            st.host_write(address, n)

    def _chain(self, name: bytes, n: int, base: List[bytes] = ()) -> List[bytes]:
        out = list(base)
        prev = out[-1] if out else name
        while len(out) < n:
            prev = hashlib.blake2b(
                prev + name + len(out).to_bytes(4, "little"), digest_size=16
            ).digest()
            out.append(prev)
        return out[:n]

    def snap(self, end: int, tail: Optional[int] = None) -> List[int]:
        """The blocks of end `end`'s window snapshot in snapshot order: its window and, in the rollback arm, the tail
        below it -- `tail`, the end's own, else the arm's (scheduler.endpoint_unit_blocks of this layout; no sinks)."""
        return list(range(max(0, end - WINDOW_BLOCKS - (self.tail if tail is None else tail)), end))

    def _new_session(self, base: List[bytes], at: float, extra: Optional[int] = None) -> Session:
        sid = len(self.sessions)
        name = f"s{self.seed}-{sid}".encode()
        n = len(base) + (self.rng.randint(2, 6) if extra is None else extra)
        s = Session(sid, self._chain(name, n, base), self.rng.randint(3, 6), at)
        if self.tail and self.rng.random() < 0.5:
            s.short_left = ROLLBACK_SHORT_RUN
        self.sessions.append(s)
        return s

    # ---- the directory ----

    def dir_call(self, src: str, msg: dict, payload: bytes):
        """A synchronous call into the directory: its answer, the rest queued on the links."""
        out = self._dir(src, msg, payload)
        answer = None
        for dest, m, p in out:
            if "re" in m and dest == src and m["re"] == msg.get("seq"):
                answer = (m, p)
            else:
                self.links.send("dir", dest, m, p)
        return answer

    def deliver(self, src: str, dst: str, msg: dict, payload: bytes) -> None:
        if dst == "dir":
            for dest, m, p in self._dir(src, msg, payload):
                self.links.send("dir", dest, m, p)
            self._nan_refusal_heard(msg)
            return
        peer = self.peers.get(dst)
        if peer is not None:
            peer.pushed(msg, payload)

    def _undrained_step(self) -> None:
        """GEN_UNDRAINED_STEP's client: made at that drain step, started at the first step a context rank is free for
        its chain (`_free_ctx`: none of its blocks unsigned, so its hand-off gives its rank a pre-copy)."""
        if self.step_no == self.steps + GEN_UNDRAINED_STEP:
            self.undrained = self._new_session([], self.t, extra=SB)  # a chain nobody else writes
            self.undrained.turns, self.undrained.undrained = 1, True
        if self.undrained is not None:
            c = self._free_ctx(SB)
            if c is not None:
                s, self.undrained = self.undrained, None
                self._start(s, ctx=c)

    def _undrained_plan(self, rid: str, out) -> None:
        """... and the plan answer that gives its request tasks arms its rank: the next batch it issues fails, with its
        first piece queued and no event for the drain."""
        r = self.turns.get(int(rid)) if rid == self.undrained_rid else None
        if (
            r is not None
            and r.gen is not None
            and any(m.get("tasks") for dest, m, _ in out if dest == r.gen.peer)
        ):
            r.gen.undrained_armed, self.undrained_rid = True, None

    def _nan_plan_pause(self, rid: str, out) -> None:
        """NAN_AFTER_PLAN_STEP's request (I20, by construction): the plan answer that gives it tasks pauses its rank --
        none of them can be issued -- until the directory's answer to its NaN refusal reached it (NAN_PAUSE_S at
        most)."""
        r = self.turns.get(int(rid)) if rid.isdigit() else None
        if (
            rid not in self.hold_nan
            or rid in self.nan_heard
            or rid in self.nan_paused
            or r is None
            or r.gen is None
        ):
            return
        if any(m.get("tasks") for dest, m, _ in out if dest == r.gen.peer):
            self.nan_paused[rid] = r.gen
            r.gen.frozen_until = max(r.gen.frozen_until, self.t + NAN_PAUSE_S)
            self.count("nan_plan_paused")

    def _nan_refusal_heard(self, msg: dict) -> None:
        """... and once the directory took the refusal, that rank steps again a step after the last message the
        directory queued for it by then (what it did about the refusal is there first)."""
        rid = str(msg.get("rid"))
        if msg.get("op") != "sig" or msg.get("ok", True) or rid not in self.hold_nan:
            return
        self.nan_heard.add(rid)
        g = self.nan_paused.pop(rid, None)
        if g is not None and g.frozen_until > self.t:
            g.frozen_until = min(
                g.frozen_until, max(self.t, self.links.last.get(("dir", g.peer), self.t)) + STEP
            )

    def _dir(self, src: str, msg: dict, payload: bytes):
        msg = dict(msg, peer=src)
        op, rid = msg["op"], str(msg.get("rid"))
        r = self.turns.get(int(rid)) if rid.isdigit() else None
        tomb = rid in self.d.tombs
        e = {
            "t": self.t,
            "kind": "msg",
            "msg": json.dumps(msg, default=str),
            "payload": bytes(payload).hex(),
        }
        landing = self._landing_parts(msg)  # a landing's objects, before the report changes them
        if landing and self.keep and self._keep_demote_landing(msg):
            landing = []  # keep_on_gen: a demote's landing is no use of its ends -- they keep their age
        if src.startswith("gen:") and op in ("copied", "lost") and msg.get("drained"):
            self._check_drained(src, msg)
        out = self.d.handle(msg, payload)
        e["out"] = out_digest(out)
        self.trace.append(e)
        if r is not None and op == "handoff" and src.startswith("ctx:"):
            want = [[0, r.served]] if r.served else []
            if msg.get("local") != want or any(f < r.served for f, _n in msg.get("used") or ()):
                self.fail(
                    "local",
                    f"{rid}'s hand-off says local {msg.get('local')} used {msg.get('used')}: its rank's "
                    f"tree served blocks [0, {r.served}), and nothing below that came from the pool",
                )
        if r is not None and op == "handoff":
            never = [
                b
                for b in range(int(msg.get("signed_from", -1)), r.n)
                if b not in self.signed.get(rid, ())
            ]
            if never:
                self.fail(
                    "unsigned",
                    f"{rid}'s hand-off says signed_from {msg.get('signed_from')}, its writer never "
                    f"signs blocks {never[:4]}",
                )
        reply = next(
            (m for dest, m, _p in out if dest == src and "re" in m and m["re"] == msg.get("seq")),
            None,
        )
        if op == "bind" and msg.get("unit") is not None and reply is not None:
            moving = [x[0] for x in reply.get("reads") or () if x[4]]
            if moving:  # a resume inside a deeper end's tail reads that end's pages, never makes them its own (M4)
                self.fail(
                    "rollback_move",
                    f"{rid}'s bind inside the tail of end {msg['unit']} moves the segments at "
                    f"{moving}",
                )
        if r is not None and not tomb:
            self._note_use(r, op, msg, reply)
            if op == "handoff":
                self.handed.add(rid)
                if self.tail:
                    self._check_short_tail(r, msg)
        self._note_landed(landing)
        if (
            self.m4
            and op in ("handoff", "lost")
            and src.startswith("ctx:")
            and self._moved_own(rid)
        ):
            scope = f" ({msg.get('scope')})" if msg.get("scope") else ""
            self.fail(
                "m4_dangling",
                f"after {rid}'s {op}{scope} the directory still has its pages own blocks "
                f"{self._moved_own(rid)[:4]}: the context rank frees them",
            )
        if op in ("handoff", "lost"):
            self.pinned.pop(rid, None)
        if op == "lost":
            self.lost_seen.add(rid)
            for key in [k for k in self.reading if k[0] == rid]:
                del self.reading[key]
            for key in [k for k in self.gen_reading if k[0] == rid]:
                del self.gen_reading[key]
        if op == "load_done" and isinstance(msg.get("used"), list) and rid in self.pinned:
            grant = int(msg.get("grant") or 0)
            used = [(int(f), int(f) + int(n)) for f, n in msg["used"]]
            pins = self.pinned[rid]
            for key in [
                k
                for k, (s, n, g) in pins.items()
                if g == grant and not any(lo <= s and s + n <= hi for lo, hi in used)
            ]:
                del pins[
                    key
                ]  # (I60: what its load did not write never moves: let go at its load_done)
        if op == "load_done":
            self.reading.pop((rid, int(msg.get("grant") or 0)), None)
            self.gen_reading.pop((rid, int(msg.get("grant") or 0)), None)
        if self.lazy and op == "gen_end":
            self.lazy_ended.setdefault(rid, self.t)
        if op == "precopy_plan":
            self._nan_plan_pause(rid, out)
            self._undrained_plan(rid, out)
        self._after(out)
        if self.lazy:
            self._check_pulls(out)
        return out

    def _check_drained(self, src: str, msg: dict) -> None:
        """drain (I11): a generation rank says tasks drained -- `copied` drained, `lost` drained -- only once nothing
        it queued for them can still write their grains (the directory frees them now)."""
        g = self.gen_by_peer.get(src)
        if g is None or not g.stream.pending:
            return
        if msg["op"] == "copied":
            tasks = [
                self.d.tasks.get(int(x)) or self.d.retired.get(int(x))
                for x in msg.get("drained") or ()
            ]
        else:
            rid = str(msg.get("rid"))
            tasks = [
                t
                for t in list(self.d.tasks.values()) + list(self.d.retired.values())
                if t.rid == rid
            ]
        ranges = [
            (
                self.arenas[h.machine].address(Grains(h.machine, h.arena.numa, seg, off, n)),
                n * GRAIN_BYTES,
                t.tid,
            )
            for t in tasks
            if t is not None and t.writer == src
            for h in [h for _, h in t.parts] + list(t.dropped)
            if h.state != kp.G_FREE  # (freed: not its now)
            for seg, off, n in h.runs
        ]
        for dst, _src, n in g.stream.pending:
            for a, m, tid in ranges:
                if dst < a + m and a < dst + n:
                    self.fail(
                        "drain",
                        f"{src} said task {tid} drained ({msg['op']}) while its copy into {dst:#x} is "
                        "still queued on its stream: the directory frees grains a late write lands in",
                    )

    def _landing_parts(self, msg: dict) -> list:
        """A mover's landing report (`landed` of a pre-copy, `win_landed` of a window write): the objects its task
        carries, read before the report is applied."""
        if msg.get("op") not in ("landed", "win_landed") or not msg.get("ok"):
            return []
        tid = msg.get("task") if msg["op"] == "landed" else (msg.get("meta") or {}).get("task")
        t = self.d.tasks.get(int(tid)) if tid is not None else None
        return [] if t is None else [(o, h) for o, h in t.parts]

    def _note_landed(self, parts: list) -> None:
        """A part landing is a real use of every end it belongs to (I6), once the report took: its grains now owned
        by the object."""
        for o, h in parts:
            if h.obj is not o or h.state != kp.G_OWNED:
                continue
            units = (
                [o.unit] if isinstance(o, kd._Win) else [self.d.units.get(uid) for uid in o.units]
            )
            for u in units:
                if u is not None and u.live:
                    self.use[u.key] = self.t

    def _note_use(self, r: Turn, op: str, msg: dict, reply: Optional[dict] = None) -> None:
        """The units a real use touches (I6's ages), as the directory world records them: a lookup's and a decode
        end's ends along the chain (and the deeper end whose tail a lookup's answer resumes in), the end a bind
        resumes from (or reads the tail of) and its load_done, the hand-off's new end."""
        chain = b"".join(r.hashes)
        if op == "lookup" or (
            op == "gen_end" and r.drid in self.handed
        ):  # a decode's end once its hand-off is in
            for e in range(1, r.n + 1):
                u = self.d.by_end.get(chain[(e - 1) * H : e * H])
                if u is not None and u.live and u.end == e:
                    self.use[u.key] = self.t
            u = (
                self.d.units.get(int(reply["unit"]))
                if op == "lookup" and reply and "unit" in reply
                else None
            )
            if u is not None and u.live:  # the deeper end whose tail the answer resumes in
                self.use[u.key] = self.t
        elif (op == "bind" and msg.get("unit") is not None) or (
            op == "load_done" and r.end and r.unit is not None
        ):
            u = self.d.units.get(int(msg["unit"] if op == "bind" else r.unit))
            req = self.d.reqs.get(r.drid)
            if u is not None and u.live and req is not None and req.resume is u:
                self.use[u.key] = self.t
        elif (op == "bind" and msg.get("hit")) or (op == "load_done" and r.end):
            e = int(msg["hit"]) if op == "bind" else r.end
            u = self.d.by_end.get(chain[(e - 1) * H : e * H])
            if u is not None and u.live and u.end == e:
                self.use[u.key] = self.t
        elif op == "handoff":
            u = self.d.by_end.get(chain[(r.n - 1) * H : r.n * H])
            if u is not None and u.live and u.rid == r.drid:
                self.use[u.key] = self.t

    def _after(self, out) -> None:
        for kind, e in self.d.events:
            self._event(kind, e)
        self.d.events.clear()
        busy: list = []  # the busy grains, computed once for every hand-out of this message
        for dest, m, _p in out:
            if "re" not in m:
                continue
            op = m["op"]
            r = self.turns.get(int(m["rid"])) if str(m.get("rid", "")).isdigit() else None
            if op == "lookup" and r is not None and m.get("status") == kp.OK:
                self._check_answer(r, m)
                if self.keep_harmed:
                    self._keep_resumed(r, int(m["resume"]))
            elif op == "bind" and m.get("status") in (kp.OK, kp.WAIT):
                if m.get("grant") and m.get(
                    "reads"
                ):  # read until its load_done: never on the free list meanwhile
                    gps = SEG // GRAIN_BYTES
                    self.reading[(str(m["rid"]), int(m["grant"]))] = {
                        (row[2], int(numa), sg * gps + o + i)
                        for row in m["reads"]
                        for numa, sg, o, n in row[5]
                        for i in range(n)
                    }
                keys = (
                    {
                        b"".join(r.hashes)[x[0] * H : (x[0] + 1) * H]: (
                            int(x[0]),
                            int(x[1]),
                            int(m.get("grant") or 0),
                        )
                        for x in m.get("reads") or ()
                        if x[4]
                    }
                    if r is not None
                    else {}
                )
                if keys:
                    self.pinned.setdefault(str(m["rid"]), {}).update(keys)
                if (
                    m.get("gen_reads") and self.rng.random() < 0.5
                ):  # read where it is; its load_done late (I16)
                    self.slow[("load_done", str(m["rid"]))] = self.rng.randint(4, 10)
                if m.get("gen_reads") and m.get("grant"):
                    self.gen_reading[(str(m["rid"]), int(m["grant"]))] = {
                        (int(row[3]), int(slot))
                        for row in m["gen_reads"]
                        for pages in row[5].values()
                        for slot in pages
                    }
                    self._break_probe_read(r, m)
                if m.get("write"):
                    self._check_handout(
                        m["write"]["machine"], m["write"]["runs"], "a window write", busy
                    )
                for row in m.get("fa_write") or ():
                    self._check_handout(row[4], row[6], f"full-attention write task {row[0]}", busy)
            elif op == "precopy_plan" and m.get("tasks"):
                epoch, quota = m.get("quota_epoch"), m.get("quota_bytes")
                if epoch:
                    seen = self.quotas.setdefault(int(epoch), int(quota))
                    if seen != int(quota):
                        self.fail(
                            "quota",
                            f"epoch {epoch}: quota {quota} and {seen} on ranks of one instance",
                        )
                g = self.gen_by_peer.get(dest)
                if self.lazy and r is not None and r.drid not in self.lazy_selected:
                    self.fail(
                        "lazy_eager",
                        f"{r.drid}'s rank was planned a pre-copy {m['tasks'][0][:4]} before its "
                        "chain was selected: pull_lazy holds it there, the one copy",
                    )
                signed = (
                    self.signed.get(r.drid, set()) | self.moved.get(r.drid, set())
                    if r is not None
                    else None
                )
                for t in m["tasks"]:
                    self._check_handout(t[4], t[6], f"pre-copy task {t[0]}", busy)
                    unsigned = [
                        b
                        for b in range(int(t[2]), int(t[2]) + int(t[3]))
                        if signed is not None and b not in signed
                    ]
                    if unsigned:
                        self.fail(
                            "unsigned",
                            f"pre-copy task {t[0]} of {r.drid} (blocks {t[2]}+{t[3]}) holds blocks "
                            f"{unsigned[:4]} its writer never signs and that did not move to it: "
                            "their check would wait for signatures that never come",
                        )
                    if g is not None and int(t[5]) != g.numa:
                        self.fail(
                            "numa",
                            f"pre-copy task {t[0]} of {dest} lands on NUMA {t[5]}: its GPU's node is "
                            f"{g.numa}",
                        )

    def _lru_age(self, key: bytes) -> float:
        """An end's place in the pool's LRU as this world sees it: its last use, demote_predecessor_s earlier while it
        is an early-demoted predecessor (early_demote: the demote / restore events)."""
        return self.use.get(key, -1.0) - (
            self.d.demote_predecessor_s if key in self.demoted_keys else 0.0
        )

    def _event(self, kind: str, e: dict) -> None:
        if (
            kind == "evict"
        ):  # (first: its place in the LRU is the one it had while it was evictable -- demoted or not)
            mine = self._lru_age(e["key"])
            others = [self._lru_age(k) for k in e["alts"]]
            if others and mine > min(others) + 1e-9:
                self.fail(
                    "lru",
                    f"evicted an end last used at {mine:.2f} while one last used at {min(others):.2f} "
                    f"was evictable ({e['how']})",
                )
        if kind in (
            "demote",
            "restore",
            "void",
            "evict",
            "supersede",
        ):  # (an end demoted, or not any more)
            (self.demoted_keys.add if kind == "demote" else self.demoted_keys.discard)(e["key"])
        if kind == "evict":
            for rid, keys in self.pinned.items():
                if keys.keys() & set(e["removed"]):
                    self.fail(
                        "pin", f"evicted a segment {rid} moves at its hand-off, before the hand-off"
                    )
            self.count("evictions")
        elif kind == "supersede":
            if (
                e["by_pending"] and "I53" not in self.ablate
            ):  # (early_demote: demoted then, superseded once landed)
                self.fail(
                    "supersede",
                    f"the end at {e['end']} was deleted for one with {e['by_pending']} parts "
                    "still landing",
                )
            self.count("supersedes")
        elif kind == "move":
            if not e["private"] and not e.get(
                "load_move"
            ):  # (M4's decision was taken while it was private)
                self.fail("move", f"{e['rid']} moved a segment another end uses too")
            self.moved.setdefault(str(e["rid"]), set()).update(
                range(e["start"], e["start"] + e["n"])
            )
            self.count("moves")
        elif kind == "load_move":
            self._load_moved(e)
        elif kind == "lazy_select":
            self._lazy_selected(e)
        elif kind == "keep_take":
            self._keep_taken(e)
        elif (
            kind == "keep_left"
        ):  # its own parts gone, the rest left for younger ends: it counts for no chain
            rep, last = self.d._room.get(str(e["gen"])), self.left_under.get(str(e["gen"]))
            self.left_under[str(e["gen"])] = (
                rep,
                last[1] + 1 if last is not None and last[0] is rep else 1,
            )
            self.count("keep_left")
        elif (
            kind == "keep_forced"
        ):  # every candidate tried and an admission still short: the room the rank reported
            rep = self.d._room.get(str(e["gen"])) or {}
            if rep.get("need_pages", 0) <= rep.get("free_pages", 0):
                self.fail(
                    "forced",
                    f"{e['rid']}'s chain was dropped with the younger ends' segments while its "
                    f"rank's admissions were not short: {rep}",
                )
            self.count("keep_forced")
        elif (
            kind == "void"
            and e["cause"] == "tail_keep_drop"
            and self.keep_tail is not None
            and str(e["rid"]) != self.keep_tail[1]
            and self._lru_age(e["key"]) > self.keep_tail[0]
        ):
            self.keep_harmed[e["key"]] = (
                int(e["end"]),
                self.keep_tail[1],
            )  # (I79's harm, if a next turn misses)
        elif (
            kind == "pull_no_room"
            and str(e["rid"]) in self.land_pulled
            and str(e["rid"]) not in self.unsafe_rids
            and not e["oversize"]
        ):
            self.fail(
                "halfland",
                f"{e['rid']}'s chain began landing and has no room for blocks [{e['start']}, "
                f"{e['start'] + e['n']}): its landed parts and its held rest wait for each other",
            )
        elif kind == "lazy_drop" and any(
            x in str(e["cause"]) for x in ("room", "evicted", "lazy_lag")
        ):
            self.fail(
                "lazy_drop",
                f"{e['rid']}'s held finished chain lost blocks [{e['start']}, "
                f"{e['start'] + e['n']}) for {e['cause']}: never dropped while held -- a pull "
                "waits for room instead",
            )

    def _moved_own(self, rid: str) -> List[int]:
        """M4: the blocks of `rid`'s segments its `moved` made its own -- their one copy its context pages -- as the
        directory's tables say now."""
        return sorted(
            b
            for x in self.d.segs.values()
            if x.owner == "ctx" and x.task is None and x.rid == str(rid)
            for b in range(x.start, x.start + x.n)
        )

    def _load_moved(self, e: dict) -> None:
        """M4 (I32, I14): a host copy goes for a request's move only once every read-back of its load passed -- as the
        movers answered them -- and a prefill pass of it ran; never at its bind, never for a load still waiting."""
        rid = str(e["rid"])
        r = self.turns.get(int(rid)) if rid.isdigit() else None
        checks = self.readbacks.get(rid, [])
        if r is None or not checks or not all(checks) or r.passes < 1:
            self.fail(
                "m4_order",
                f"{rid}'s host copy of blocks [{e['start']}, {e['start'] + e['n']}) went before its "
                f"load was verified ({len(checks)} read-backs, {sum(checks)} ok) and it computed "
                f"({r.passes if r is not None else '-'} passes): its pages were not the one copy",
            )
        self.count("load_moves")

    def _keep_over(self, rep: dict, key: str) -> float:
        """keep_max_share: the FA pages a rank's room says it keeps past keep_max_share of its pool (<=
        0: under it, or no cap)."""
        if self.d.keep_max_share <= 0 or rep["total_pages"] <= 0:
            return 0.0
        return rep["held_finished_pages"] - self.d.keep_max_share * rep["total_pages"]

    def _lazy_selected(self, e: dict) -> None:
        """pull_lazy: a chain is selected only while its rank's room as the directory heard it is short in a pool
        group, or (keep_on_gen) keeps past its cap (lazy_eager); never before an older held finished chain of its
        rank (lazy_order); under one room, at most as many chains as that room asks for (lazy_count)."""
        rid, key = str(e["rid"]), str(e["gen"])
        rep = self.d._room.get(key)
        low, band = self.d.lazy_low, self.d.lazy_band
        want, short = 0, False
        for g in ("", "win_"):
            total, free = (
                (rep[f"{g}total_pages"], rep[f"{g}free_pages"]) if rep is not None else (0, 0)
            )
            n, pages = (
                (rep["held_finished"], rep[f"{g}held_finished_pages"])
                if rep is not None
                else (0, 0)
            )
            if (
                self.keep and not g and total > 0
            ):  # keep_on_gen's FA marks: shares -- the low water, the band's top
                lo = max(self.d.keep_low_water_share * total, float(rep["need_pages"]))
                top = lo + self.d.keep_early_band_share * total
                over = self._keep_over(rep, key)  # (past the rank's keep cap)
                if free >= top and over <= 0:
                    continue
                short = True
                if over > 0:
                    want = max(want, math.ceil(over / (pages / n)) if n and pages else 1 << 30)
                if free < top:
                    want = max(
                        want,
                        math.ceil(((lo if free < lo else top) - free) / (pages / n))
                        if n and pages
                        else 1 << 30,
                    )
                continue
            mark = max(low, rep[f"{g}need_pages"] / total) if total > 0 else 0.0
            if total <= 0 or free >= mark * total:
                continue
            short = True
            want = max(
                want,
                math.ceil((min(1.0, mark + band) * total - free) / (pages / n))
                if n and pages
                else 1 << 30,
            )
        if not short:
            self.fail("lazy_eager", f"{rid} selected on {key} while its room was not short: {rep}")
        rank = int(key.rsplit("/", 1)[1])
        mine = (
            None if self.keep else self.lazy_ended.get(rid)
        )  # (keep: by the one LRU, `_keep_order`)
        for q, at in self.lazy_ended.items():
            if q == rid or q in self.lazy_selected or mine is None or at >= mine - 1e-9:
                continue
            req = self.d.reqs.get(q)
            if (
                req is not None
                and req.gen is not None
                and int(req.gen[1]) == rank
                and self.d._lazy_holds(q)
                and any(self.d._pull_only(x, True) for x in self.d._gen_owned(req))
            ):
                self.fail("lazy_order", f"{rid} selected on {key} before the older held chain {q}")
        last = self.lazy_under.get(key)
        n = last[1] + 1 if last is not None and last[0] is rep else 1
        self.lazy_under[key] = (rep, n)
        spared = self.left_under.get(
            key
        )  # (keep: chains left on the rank for younger ends count for none)
        spared = spared[1] if spared is not None and spared[0] is rep else 0
        if n > want + spared:
            self.fail(
                "lazy_count",
                f"{rid} is chain {n} selected on {key} under one room report, which asks for "
                f"{want}{f' (and {spared} left for younger ends)' if spared else ''}: {rep}",
            )
        self.lazy_selected.add(rid)
        self.count("lazy_selected")

    def _keep_order(self, take):
        """keep_on_gen's lazy_order, as the directory takes a chain (its orders then: a drop's voids change them): no
        held chain of the rank older by the pool's one LRU is left unselected -- but one left on it for younger ends."""

        def probe(key, rid, held, sel, freed, tail, now, again=False):
            if not again:
                mine = self.d._chain_order(rid, held)
                left = self.d._keep_left.get(key, {})
                older = [
                    x
                    for x in held
                    if x not in sel and x not in left and self.d._chain_order(x, held) < mine - 1e-9
                ]
                if older:
                    self.fail(
                        "lazy_order", f"{rid} taken on {key} before the older held chains {older}"
                    )
            return take(key, rid, held, sel, freed, tail, now, again)

        return probe

    def _keep_taken(self, e: dict) -> None:
        """keep_on_gen: a chain the watermark took is dropped only when older than the host LRU's oldest end and no
        puller's host arena had free room for it as it decided (lruage, I68); the ends a drop voids that are younger
        than that end -- or than the chain, no host end could give way -- are remembered (sibling, I79)."""
        if e["demote"]:
            self.count("keep_demotes")
            self.keep_tail = None
            return
        self.count("keep_drops")
        if e["tail"] is not None and e["order"] > e["tail"] + 1e-9:
            self.fail(
                "lruage",
                f"{e['rid']}'s held chain was dropped at LRU place {e['order']:.3f}, younger than the "
                f"host's oldest end ({e['tail']:.3f}): it is demoted",
            )
        room = sorted(k for k, free in e["free"].items() if free >= e["need"])
        if room:
            self.fail(
                "lruage",
                f"{e['rid']}'s held chain ({e['need']} grains) was dropped though {room} had free "
                f"room for it: {e['free']}",
            )
        self.keep_tail = (e["tail"] if e["tail"] is not None else e["order"], str(e["rid"]))

    def _keep_resumed(self, r: "Turn", resume: int) -> None:
        """I79's harm: a lookup that resumes short of an end a keep drop voided while it was younger than the host
        LRU's oldest -- its turn recomputes what the pool held."""
        chain = b"".join(r.hashes)
        for key, (end, by) in list(self.keep_harmed.items()):
            if r.n < end or chain[(end - 1) * H : end * H] != key:
                continue
            if resume < end:
                self.fail(
                    "sibling",
                    f"{r.drid}'s lookup resumed at {resume}, not at the end {end} that the drop of "
                    f"{by}'s held chain voided -- a younger end than the host LRU's oldest",
                )
            del self.keep_harmed[key]

    def _keep_demote_landing(self, msg: dict) -> bool:
        """keep_on_gen: `msg` reports a demoted chain's pull landing (no use of its ends)."""
        t = self.d.tasks.get(int(msg.get("task") or 0)) if msg.get("op") == "landed" else None
        return t is not None and t.kind == "pull" and self.d.keep_mark(t.rid) is not None

    def _unsafe_ended(self) -> None:
        """pull_lazy: a NIC read whose end is due -- unstoppable, or in flight when NIXL said ERR -- and whose answer
        the directory has heard writes its late bytes over its destination -- grains the directory keeps quarantined
        until the mover says it ended (until then they count as busy: check's `freed`) -- then ends; after an unsafe
        answer its mover's follow-up goes."""
        for item in [x for x in self.unsafe_ends if x[0] <= self.t + 1e-12]:
            _due, ended, dsts, mv, tid, follow = item
            ended = ended if isinstance(ended, list) else [ended]
            t = self.d.tasks.get(int(tid))
            if (
                t is not None and t.kind == "pull"
            ):  # its answer not heard yet: the rest lands after it (the hazard)
                continue
            self.unsafe_ends.remove(item)
            self._check_late_landing(dsts)
            for spans in dsts:
                for address, n in spans:
                    self.cpu_writes(address, n)  # no queued copy may read or write them now
                    ctypes.memset(address, 0xDD, n)
            for e in ended:
                e.set()
            if follow:
                mv.follow_up(tid)

    def _check_pulls(self, out) -> None:
        """pull_lazy: the directory orders a land pull of a chain only once it selected it (lazy_eager)."""
        for _dest, m, _p in out:
            if m.get("op") == "pull" and "re" not in m and m.get("land", True):
                self.land_pulled.add(str(m.get("rid")))
            if (
                m.get("op") == "pull"
                and "re" not in m
                and m.get("land", True)
                and str(m.get("rid")) not in self.lazy_selected
            ):
                self.fail(
                    "lazy_eager",
                    f"a pull of {m.get('rid')}, a chain never selected: pull_lazy pulls only a "
                    "short rank's held chains",
                )

    def _oracle(self, chain: bytes, n: int, max_end: int) -> Tuple[int, int]:
        """(fa, resume) of the tables, walked independently (the directory world's walk). The rollback arm: a point
        where the chain leaves the tables resumes when a live end whose path holds the chain's block before it is at
        most the tail deeper (its window snapshot holds that point's window)."""
        d = self.d
        b = fa = resume = 0
        walked = []
        while b < n:
            s = d.segs.get(chain[b * H : (b + 1) * H])
            if s is None or s.start != b:
                break
            k = 0
            while (
                k < s.n
                and b + k < n
                and s.hashes[k * H : (k + 1) * H] == chain[(b + k) * H : (b + k + 1) * H]
            ):
                k += 1
            walked.append(s)
            fa = b + k
            if k < s.n:
                break
            u = d.by_end.get(chain[(b + k - 1) * H : (b + k) * H])
            if (
                u is not None
                and u.live
                and u.end == b + k
                and u.win.state != kp.LEAVING
                and b + k <= max_end
            ):
                resume = b + k
            b += k
        point = min(fa, max_end)
        if self.tail and walked and point > resume:
            ends = [
                (u.end, self._own_tail(u)) for u in self._ends_through(walked[-1]) if u.end > point
            ]
            if any(e - tail <= point for e, tail in ends):
                resume = point
            elif any(e - tail - 1 == point for e, tail in ends):
                self.count(
                    "rollback_edge_lookups"
                )  # one past the tail's edge: the off-by-one's case
            if any(e - self.tail <= point < e - tail for e, tail in ends):
                self.count(
                    "short_tail_lookups"
                )  # inside the arm's tail of an end, below that end's own
        return fa, resume

    def _check_short_tail(self, r: Turn, msg: dict) -> None:
        """The rollback arm, at a hand-off: no end is given up for a short turn (its snapshot is its own tail's, all
        held), and an end it registers is held to the tail its writer was told (end_tails, for the oracle)."""
        if msg.get("short_tail"):
            self.fail(
                "short_tail",
                f"{r.drid}'s window was given up for a short tail: it computed {r.n - r.end} "
                f"blocks past its resume point {r.end}, its snapshot's tail is {r.own_tail}",
            )
        req = self.d.reqs.get(r.drid)
        if (
            req is not None
            and req.unit is not None
            and req.unit.rid == r.drid
            and r.own_tail is not None
        ):
            self.end_tails[req.unit.key] = r.own_tail
            if r.own_tail < self.tail:
                self.count("short_tail_registered")

    def _own_tail(self, u) -> int:
        """End `u`'s own tail as the world told its writer (World.end_tails: the blocks its turn computed past its
        resume point, at most the arm's), never the directory's record."""
        return self.end_tails.get(u.key, self.tail)

    def _ends_through(self, s) -> list:
        """The live ends (window not leaving) whose path holds segment `s`."""
        return [
            u
            for u in self.d.units.values()
            if u.live and u.win.state != kp.LEAVING and any(x is s for x in u.path)
        ]

    def _check_answer(self, r: Turn, m: dict) -> None:
        fa, resume = self._oracle(b"".join(r.hashes), r.n, r.n)
        if int(m["fa"]) != fa or int(m["resume"]) != resume:
            self.fail(
                "answer",
                f"{r.drid}: answered fa {m['fa']} resume {m['resume']}, the tables say {fa} / "
                f"{resume}",
            )
        if m.get("unit") is not None:
            point, u = int(m["resume"]), self.d.units.get(int(m["unit"]))
            shared = (
                u is not None
                and b"".join(x.hashes for x in u.path)[: point * H]
                == b"".join(r.hashes)[: point * H]
            )
            if (
                u is None
                or not u.live
                or not u.end - self._own_tail(u) <= point <= u.end
                or not shared
            ):
                self.fail(
                    "rollback",
                    f"{r.drid}: answered {point} inside the tail of end {m['unit']} "
                    f"({u.end if u is not None else 'gone'}), whose window snapshot does not hold "
                    "that point's window or whose chain is not this one's up to it",
                )
            self.count("rollback_answers")

    def _check_late_landing(self, dsts) -> None:
        """A NIC read's late bytes, landing after the directory heard its answer, land only in grains it still holds
        quarantined for the read (I11 for pulls): a grain of the destination in any other state was given back -- to
        the free list, or to its chain's reservation -- while the read could still write it."""
        quarantined = kd.CODE[kp.G_QUARANTINED]
        for machine, numa, x in sorted(
            self._grains_of([(int(a), int(n)) for page in dsts for a, n in page])
        ):
            a = self.d.arenas.get((machine, int(numa)))
            if a is not None and int(a.state[x]) != quarantined:
                self.fail(
                    "late_landing",
                    f"a NIC read's late bytes land in grain {x} of {machine} NUMA {numa} "
                    f"(state {int(a.state[x])}): given back while the read could still write it",
                )

    def _busy(self) -> set:
        """(machine, grain) of every grain a queued copy, a queued mover task or a NIC read still in flight (its late
        bytes still to come) reads or writes."""
        spans = []
        for st in self.streams():
            for dst, src, n in st.pending:
                spans += [(dst, n), (src, n)]
        for mv in self.movers.values():
            spans += mv.busy()
        for _due, _ended, dsts, *_rest in self.unsafe_ends:
            spans += [(int(a), int(n)) for page in dsts for a, n in page]
        return self._grains_of(spans)

    def _grains_of(self, spans) -> set:
        """(machine, NUMA node, grain) of every grain the (address, bytes) spans touch, in any arena."""
        out = set()
        for address, n in spans:
            for machine, a in self.arenas.items():
                for numa, bases in a._bases.items():
                    for seg, base in enumerate(bases):
                        if base <= address < base + SEG:
                            first = (address - base) // GRAIN_BYTES
                            last = (address + n - 1 - base) // GRAIN_BYTES
                            out.update(
                                (machine, numa, seg * (SEG // GRAIN_BYTES) + g)
                                for g in range(first, last + 1)
                            )
        return out

    def _check_handout(self, machine: str, runs, what: str, cache: list) -> None:
        if not cache:
            cache.append(self._busy())
        busy = cache[0]
        gps = SEG // GRAIN_BYTES
        for numa, s, o, n in runs:
            for g in range(s * gps + o, s * gps + o + n):
                if (machine, int(numa), g) in busy:
                    self.fail(
                        "handout",
                        f"{what} got grain {g} of {machine} NUMA {numa} while a queued copy or check "
                        "still reads or writes it",
                    )

    # ---- the context side ----

    def _start(self, s: Session, ctx: Optional["CtxRank"] = None) -> None:
        if self.rng.random() < FAULTS["fork"] and len(s.hashes) > SYS_BLOCKS + 1:
            cut = self.rng.randint(SYS_BLOCKS, len(s.hashes) - 1)
            fork = self._new_session(s.hashes[:cut], self.t)
            fork.turns = self.rng.randint(1, 3)
            self.count("forks")
        s.busy = True
        rid = next(self._rids)
        ctx = self.rng.choice(self.ctx) if ctx is None else ctx
        max_new = {"orphan": 30, "sibling": 2}.get(s.keep_probe) or self.rng.choice(
            (2, 4, 8, 30, 60)
        )  # (the keep
        #     arm's orphan decodes while its sibling turns quickly: ends younger than the orphan stand on its blocks)
        t = Turn(rid, s, list(s.hashes), ctx, max_new)
        self.turns[rid] = t
        ctx.turns.append(t)
        if s.peek:
            t.fault = "peek"
        elif s.nan_planned:
            t.fault = "nan"
            t.max_new = 2  # its decode ends at once: its pre-copy is due, and planned, right after its hand-off
            self.hold_nan.add(t.drid)
        elif s.burst:
            pass  # its load waits for its parent (`after`): no other fault
        elif s.m4_probe is not None:
            t.max_new = (
                2 if s.turns > 1 else 60
            )  # a short answer first; then a long decode: its chain exclusive
        elif s.local_probe:
            t.max_new = (
                2 if s.turns > 1 else 30
            )  # short answers; the last one decodes long (what it moved, held)
            if LOCAL_PROBE_TURNS - s.turns == LOCAL_PROBE_RECOMPUTE:
                t.local_only, t.fault = (
                    True,
                    "cancel",
                )  # its tree and a recompute; cancelled at its verdict
        elif s.lazy_burst:
            t.max_new = LAZY_BURST_DECODE
        elif s.undrained:
            t.max_new = (
                2  # its decode ends at once: its pre-copy is planned right after its hand-off
            )
            self.undrained_rid = t.drid
        elif s.given_up:
            t.max_new = BREAK_PROBE_GIVEN_UP_DECODE
        elif s.gen_move_probe:
            t.max_new = 2  # its decode ends at once: the next turn reads its chain from its rank, not pulled yet
        elif s.break_probe:
            t.max_new = 2  # its decode ends at once
            if s.turns == 2:
                self.break_hold.add(
                    t.drid
                )  # its landing checks wait: its chain stays its rank's, readable there
        elif len(self.turns) % 3 == 0 and self.fault_plan:
            t.fault = self.fault_plan.pop()
        else:
            roll = self.rng.random()
            for fault in TURN_FAULTS:
                roll -= FAULTS[fault]
                if roll < 0:
                    t.fault = fault
                    break
        if self.partial_tail:
            t.tail_tokens = self.rng.randint(1, TPB - 1)
        if t.fault == "corrupt":
            self._corrupt(t)
        if t.fault == "lookup_down":
            self.mute[(ctx.peer, "lookup")] = self.t + self.rng.randint(3, 12) * STEP
            self.count("lookups_muted")
        if t.fault == "nan" and t.n > s.turns:
            t.nan.add(t.n - 1)  # its last block: new in this turn
        ctx.pool.lookup_ahead(rid, rid, [bytes(h) for h in t.hashes], t.n)

    def _nan_after_plan_start(self) -> None:
        """NAN_AFTER_PLAN_STEP's client starts at the first step a context rank is free for its whole chain
        (`_free_ctx`): no block of it goes unsigned, so its hand-off makes its rows the generation rank's."""
        c = self._free_ctx(NAN_AFTER_PLAN_BLOCKS)
        if c is not None:
            s, self.nan_waiting = self.nan_waiting, None
            self._start(s, ctx=c)
            self.count("nan_after_plan")

    def _lazy_burst(self) -> None:
        """LAZY_BURST_STEP: as many clients as rank 0's window pool group has room for (two pages a request), and one
        more, take a turn."""
        for _ in range(LAZY_WIN_SLOTS // 2 + 1):
            s = self._new_session([], self.t, extra=LAZY_BURST_BLOCKS)  # a chain nobody else writes
            s.turns, s.lazy_burst = 1, True
            self._start(s)
        self.count("lazy_bursts")

    def _free_ctx(self, blocks: int) -> Optional["CtxRank"]:
        """A context rank with no request and a signing ring free for `blocks` new blocks (none of them unsigned)."""
        for c in self.ctx:
            if not c.turns and c.pool.ring.free_grains() >= blocks * c.pool._gpp[c.pool.fa_group]:
                return c
        return None

    def _gm_release(self) -> None:
        """The gen-move probe's held chain released: its rows pullable again, and queued again for their pulls (a
        queue head the directory found unpullable meanwhile was dropped from its queue)."""
        held, self.gm_hold = self.gm_hold, set()
        for x in list(self.d.segs.values()):
            if x.rid in held:
                self.d._repull(x)

    def _gen_move_probe_step(self) -> None:
        """The eager-pull arm's gen-move probe (GEN_MOVE_PROBE_STEP): a chain of its own on a free context rank,
        decoding at once; its next turn the moment its answer came, on a free context rank -- its bind reads the chain
        from the generation rank still holding it, not pulled yet, and takes it along (gen move), and the new
        request's rank's copy is pulled once its gen_end named it. Until such a pull went out
        (`pull_of_gen_moved_blocks`), tried again with a new chain, GEN_MOVE_PROBE_TRIES times at most."""
        if self.stats.get("pull_of_gen_moved_blocks"):
            return
        s = self.gm_probe
        if s is not None and (s.busy or (s.turns == 0 and self.step_no < self.gm_ended + 40)):
            return  # (a try's pull goes out once its rank's gen_end came: some steps after its hand-off)
        if s is not None and s.turns == 1:
            c = self._free_ctx(len(s.hashes) + 1)
            if c is not None:
                self._start(s, ctx=c)
                self.count("gen_move_probe_turn2")
            return
        if s is not None and s.turns == 0 and not self.gm_ended:
            self.gm_ended = self.step_no
            self._gm_release()  # (whatever the next turn did not take along is pulled now)
            return
        if self.step_no < GEN_MOVE_PROBE_STEP or self.gm_tries >= GEN_MOVE_PROBE_TRIES:
            return
        c = self._free_ctx(GEN_MOVE_PROBE_BLOCKS)
        if c is None:
            return
        s = self._new_session([], self.t, extra=GEN_MOVE_PROBE_BLOCKS)  # a chain nobody else writes
        s.turns, s.gen_move_probe = 2, True
        self.gm_probe, self.gm_ended = s, 0
        self.gm_tries += 1
        self._start(s, ctx=c)
        self.gm_hold.add(c.turns[-1].drid)
        self.count("gen_move_probe_turn1")

    def _break_probe_step(self) -> None:
        """BREAK_PROBE_STEP's client: its first turn at that drain step (once a context rank is free; the instance's
        threshold held at 0 until its hand-off, so its chain is exclusive -- its rank's -- and its landing checks
        held, `break_hold`), its second once the first one is held on its generation rank; once that rank broke, the
        given-up client (the threshold held at 0 until its hand-off)."""
        if self.step_no == self.steps + BREAK_PROBE_STEP:
            s = self._new_session(
                [], self.t, extra=BREAK_PROBE_BLOCKS
            )  # a chain nobody else writes
            s.turns, s.break_probe = 2, True
            self.break_probe = s
        s = self.break_probe
        if s is None:
            return
        if s.turns <= 0 and not s.busy and self.break_hold:
            # its second turn ended without a gen read of the first one's chain from that rank: no break -- the
            # landing checks it held run now (held for good, their grains would stay quarantined to the mover)
            self._break_probe_missed()
        if (self.break_hold and self.break_rank is None) or self.break_target is not None:
            self.d._state("g")["theta"] = (
                0.0  # (its binds and hand-offs: exclusive, whatever the load so far)
            )
        if self.given_up is not None:
            c = self._free_ctx(len(self.given_up.hashes))
            if c is not None:
                self._start(self.given_up, ctx=c)
                self.given_up = None
        if s.busy or s.turns <= 0 or (s.turns == 1 and self.break_rank is None):
            return
        c = self._free_ctx(len(s.hashes))
        if c is None:
            return
        if s.turns == 2:
            self.d._state("g")["theta"] = 0.0
        self._start(s, ctx=c)
        self.count(f"break_probe_turn{3 - s.turns}")

    def _break_probe_read(self, r: Optional["Turn"], m: dict) -> None:
        """A bind answer with gen_reads: the probe's second turn reading its first turn's chain from that turn's
        rank -- its load_done made late, and that rank's copy path breaks now, with the read open."""
        g = self.break_rank
        if r is None or not r.sess.break_probe or r.drid in self.break_hold or g is None:
            return
        if not any(int(row[3]) == g.rank for row in m["gen_reads"]):
            self._break_probe_missed()
            return
        self.slow[("load_done", str(m["rid"]))] = BREAK_PROBE_LOAD_DONE_STEPS
        with g.pool._lock:
            g.pool._break_copy_path_locked("the world's break probe")
            g.pool._cv.notify_all()
        self.break_hold.clear()  # (its checks may run now: stale, its unit void)
        self.break_rank = None
        self.break_target = g  # the given-up client's hand-off goes there
        self.given_up = self._new_session([], self.t, extra=SB)  # a chain nobody else writes
        self.given_up.turns, self.given_up.given_up = 1, True
        self.count("break_probe_breaks")

    def _break_probe_missed(self) -> None:
        self.break_hold.clear()
        self.break_rank = None
        self.count("break_probe_misses")

    def _tree_prefix(self, c: "CtxRank", t: Turn) -> int:
        """The local-tree arm: how many blocks of the turn's chain, from its first, its rank's reuse tree holds (at
        most all but its last block: a prefill computes at least one)."""
        n = 0
        while n < t.n - 1 and bytes(t.hashes[n]) in c.tree:
            n += 1
        return n

    def _serve_from_tree(self, c: "CtxRank", t: Turn, local: int, end: int) -> None:
        """Blocks [0, local) of the turn from its rank's reuse tree into its pages (its window pages are the truth);
        what of them is that rank's own variant and lies below the pool's resume point is bound and never loaded
        (the precondition: local_variants_bound)."""
        variants = 0
        for b in range(local):
            h = bytes(t.hashes[b])
            data = c.tree[h]
            c.tree.move_to_end(h)
            c.device.write(FA, t.fa_slots[b], data)
            c.device.write(WIN, t.win_slots[b], self.truth.page(WIN, h))
            variants += data != self.truth.page(FA, h)
        self.count("local_reuse_turns")
        self.count("local_reuse_blocks", local)
        if variants and end > local:
            self.count("local_variants_bound", variants)
            if t.sess.local_probe:
                self.count("local_probe_variants_bound", variants)

    def _into_tree(self, c: "CtxRank", t: Turn) -> None:
        """The local-tree arm: a handed-off prompt's FA pages -- what they hold -- into its rank's reuse tree (a NaN
        block, and all after it, stays out)."""
        for b in range(t.n):
            if b in t.nan:
                break
            h = bytes(t.hashes[b])
            c.tree[h] = c.device.read(FA, t.fa_slots[b])
            c.tree.move_to_end(h)
        while len(c.tree) > LOCAL_TREE_PAGES:
            c.tree.popitem(last=False)

    def _local_probe_step(self) -> None:
        """LOCAL_PROBE_STEP's client (LOCAL_PROBE_RANKS): each turn on its rank with no request, once every block the
        answered turns before it registered is the host's."""
        if self.step_no == self.steps + LOCAL_PROBE_STEP:
            self._local_probe_new()
        s = self.local_probe
        if s is None or s.busy or s.turns <= 0:
            return
        done = LOCAL_PROBE_TURNS - s.turns
        known = (
            len(s.hashes) - (LOCAL_PROBE_GROW - 1) if done else 0
        )  # what the answered turns registered
        if known:
            host = {
                x.hashes[i * H : (i + 1) * H]
                for x in self.d.segs.values()
                if x.owner == kp.HOST and x.host is not None
                for i in range(x.n)
            }
            if not {bytes(h) for h in s.hashes[:known]} <= host:
                had = {
                    bytes(h) for h in s.hashes[: self.local_had]
                }  # the host's when the last turn started
                if not had <= {
                    x.hashes[i * H : (i + 1) * H] for x in self.d.segs.values() for i in range(x.n)
                }:
                    s.turns = 0  # a block of it is gone (an eviction): again, on a new chain
                    self.count("local_probe_restarts")
                    self._local_probe_new()
                return
        if self.step_no > self.steps + self.drain - LOCAL_PROBE_MARGIN:
            return  # too late for a turn to end before the drain does (it would be `stuck`)
        c = self.ctx[LOCAL_PROBE_RANKS[done]]
        if (
            c.turns
            or c.pool.ring.free_grains() < (len(s.hashes) - known) * c.pool._gpp[c.pool.fa_group]
        ):
            return  # (its new blocks, every one signed)
        self.local_had = known
        self._start(s, ctx=c)
        self.count(f"local_probe_turn{done + 1}")

    def _local_probe_new(self) -> None:
        s = self._new_session([], self.t, extra=LOCAL_PROBE_BLOCKS)  # a chain nobody else writes
        s.turns, s.local_probe, s.short_left = LOCAL_PROBE_TURNS, True, 0
        self.local_probe, self.local_had = s, 0
        for mv in self.movers.values():
            mv.flip = (
                0  # (a land flip drawn before it, still to come, would break its chain's landing)
            )
        if isinstance(
            self.gen_source, NicSource
        ):  # ... nor a NIC fault drawn before it (pull write-backs)
            self.gen_source.land_faults.update(fail=0, unsafe=0, flip=0)

    def _probe_quiet(self) -> bool:
        """The local-tree arm: no random land flip or generation copy failure while LOCAL_PROBE_STEP's client turns
        (its chain stays the host's turn after turn; the live steps keep every fault)."""
        return self.local_probe is not None and self.local_probe.turns > 0

    def _m4_probe_step(self) -> None:
        """M4_PROBE_STEP's clients (the second one `m4_cancel`): each one's first turn at that drain step (once a
        context rank is free), its second once the first one's answer came and every block it computed is the host's
        (landed), again on a free context rank."""
        if self.step_no == self.steps + M4_PROBE_STEP:
            for cancel in (False, True):
                s = self._new_session(
                    [], self.t, extra=M4_PROBE_BLOCKS
                )  # a chain nobody else writes
                s.turns, s.m4_probe, s.m4_cancel = 2, [], cancel
                self.m4_probes.append(s)
        for s in self.m4_probes:
            self._m4_probe_turn(s)

    def _m4_probe_turn(self, s: Session) -> None:
        if s.busy or s.turns <= 0:
            return
        if s.turns == 1:
            host = {
                x.hashes[i * H : (i + 1) * H]
                for x in self.d.segs.values()
                if x.owner == kp.HOST and x.host is not None
                for i in range(x.n)
            }
            if not set(s.m4_probe) <= host:
                return
        c = self._free_ctx(len(s.hashes) - (len(s.m4_probe) if s.turns == 1 else 0))
        if c is None:
            return
        if s.turns == 2:
            s.m4_probe = [bytes(h) for h in s.hashes]
        self._start(s, ctx=c)
        self.count(f"m4_probe_turn{3 - s.turns}")

    def _peek(self) -> None:
        """A lookup alone of the leaf end used longest ago (its age refreshed by it), then a long prompt."""
        leaves = [u for u in self.d.units.values() if u.live and not u.kids and u.key in self.use]
        if not leaves:
            return
        u = min(leaves, key=lambda x: self.use[x.key])
        chain = [x.hashes[i * H : (i + 1) * H] for x in u.path for i in range(x.n)]
        s = self._new_session(chain, self.t, extra=0)
        s.turns, s.peek = 1, True
        self._start(s)
        self._new_session(self.sys, self.t, extra=self.rng.randint(18, 26))
        self.count("peeks")

    def _corrupt(self, t: Turn) -> None:
        """One bit off in a host page of the turn's chain (its latest end's segment), if the host owns one."""
        chain = b"".join(t.hashes)
        cands = [
            s
            for s in self.d.segs.values()
            if s.owner == kp.HOST
            and s.host is not None
            and chain[s.start * H : (s.start + 1) * H] == s.key
        ]
        if not cands:
            t.fault = ""
            return
        s = self.rng.choice(cands)
        i = self.rng.randrange(s.n)
        runs = kp.split_pages(s.host.wire(), s.n, s.host.gpp)[i]
        a = self.arenas[s.host.machine]
        byte = ctypes.c_ubyte.from_address(a.address(Grains(s.host.machine, *runs[0])) + 9)
        byte.value ^= 0x80  # the sign bit: a finite e4m3 byte (< 0x7F) stays finite, only its signature sees it
        self.corrupted.add(s.hashes[i * H : (i + 1) * H])
        self.count("corruptions")

    def _ctx_step(self, c: CtxRank) -> None:
        if (
            self.save_async
        ):  # the executor's join: the queued passes' copies issued before any page is reused
            c.pool.drain_saves()
        c.pool.complete_saves()  # the pass's copies ran before the next pass reuses its pages (stream order)
        while (
            c.freed
        ):  # M4: pages about to be reused that are the one copy of what their request moved
            rid = c.freed.pop()
            if self._moved_own(rid) and not self.ctx_said.get(rid):
                self.fail(
                    "m4_freed",
                    f"context rank {c.peer} reuses the pages of {rid}, the one copy of blocks "
                    f"{self._moved_own(rid)[:4]} it moved, and said neither lost nor handoff",
                )
        while c.freeing:
            fa, win = c.freeing.pop()
            c.free_fa += fa
            c.free_win += win
        saves = []
        for t in list(c.turns):
            if t.state == "gate":
                if c.pool.pending(
                    [(t.rid, t.rid, lambda t=t: ([bytes(h) for h in t.hashes], t.n))], wait_s=0.0
                ):
                    continue
                if t.fault == "peek":  # answered: the client goes without a bind
                    c.pool.release(t.rid, "cancelled")
                    self._ctx_end(c, t, "peek")
                    continue
                self._admit(c, t)
            elif t.state == "binding":
                st = c.pool._state(t.rid)
                if st is None or st.bind_answer is not None:
                    if t.fault == "slow_load" and not getattr(t, "load_at", 0):
                        t.load_at = (
                            self.t + self.rng.randint(6, 14) * STEP
                        )  # the loader is behind (I3)
                    if t.after is not None and not (
                        t.after.done and self.t >= t.after.done_at + 15 * STEP
                    ):
                        t.waits_from = getattr(t, "waits_from", self.t)
                        if self.t < t.waits_from + FORK_WAIT_S:
                            continue  # a sub-agent waits for its parent's new end to land (and supersede what it read)
                        t.after = None
                        self.count("fork_waits_given_up")
                    if self.t >= getattr(t, "load_at", 0):
                        self._load(c, t)
            elif t.state == "prefill":
                saves.append(self._compute(c, t))
                if t.cur >= t.n:
                    t.state = "verdict"
            elif t.state == "verdict":
                self._verdict(c, t)
        saves = [x for x in saves if x.pages]
        if (
            "ctx_late_saves" in self.ablate
        ):  # the ablation: each pass's copy-on-save two steps late, after reuse
            if saves:
                c.late_saves.append((self.t, saves))
            while c.late_saves and c.late_saves[0][0] <= self.t - 2 * STEP + 1e-9:
                c.pool.snapshot(c.late_saves.pop(0)[1])
        elif saves:
            c.pool.snapshot(saves)
        if (
            self.landed_early
        ):  # the executor's round: a bad verdict voids its request's pass (judged at `_verdict`)
            for rid in c.pool.take_bad_verdicts():
                t = self.turns.get(int(rid))
                if t is not None and t in c.turns and t.state == "prefill":
                    t.state = "verdict"
                    self.count("bad_verdicts_taken")
        c.pool.pump_lookups()
        c.pool.pump_outbox()

    def _admit(self, c: CtxRank, t: Turn) -> None:
        if len(c.free_fa) < t.n + (1 if t.tail_tokens else 0) or len(c.free_win) < t.n:
            return  # no pages for it yet: admitted later (its answer stays)
        answer = c.pool.answer(t.rid)
        t.fa_slots = [
            c.free_fa.pop() for _ in range(t.n + (1 if t.tail_tokens else 0))
        ]  # (and its partial block)
        t.win_slots = [c.free_win.pop() for _ in range(t.n)]
        t.fa_known = answer.fa_blocks
        end, _outcome = kc.pool_resume(
            answer, t.n, rewind_blocks=0, fallback=True, wait_budget_s=0.3
        )
        t.end = end
        # a point inside a deeper end's tail: that end's snapshot, the point's own window out of it (the connector's)
        t.unit, t.unit_end, t.unit_tail = answer.end_unit(end) if end else (None, end, None)
        # its own end's tail: at most what it computes past its resume point (the connector's, ctx_side.end_tail) --
        # a turn that runs again notes its own again (the connector's new request state)
        t.own_tail = kc.end_tail(self.tail, t.n, end) if self.tail else None
        local = self._tree_prefix(c, t) if self.local_tree else 0
        t.served, t.loaded_blocks = (
            local,
            0,
        )  # (the prompt-token ledger's tree and pool blocks of this run)
        if t.local_only:
            end, t.unit = (
                0,
                None,
            )  # its lookup's answer ignored: its tree and a recompute (fa_known stays the pool's)
        if (
            local >= end and self.tail
        ):  # it computes from its tree's prefix: its own tail is at most that far
            t.own_tail = kc.end_tail(self.tail, t.n, local)
        if local:
            self._serve_from_tree(c, t, local, end)
        if end > local:
            c.pool.note_unit(
                t.rid,
                t.n,
                self.snap(t.n, t.own_tail),
                bind=False,
                max_new=t.max_new,
                tail=t.own_tail,
            )
            t.first = local  # the scheduler's bind: [first, end) loaded, below `first` its tree's
            c.pool.bind(
                t.rid,
                local,
                end,
                {WIN: [b for b in snapshot_blocks(end) if b >= local]},
                snapshot=self.snap(t.unit_end, t.unit_tail),
                unit=t.unit,
                unit_end=t.unit_end if t.unit is not None else None,
            )
            t.state = "binding"
            if t.unit is not None:
                self.count("rollback_binds")
                if local:  # a point inside a deeper end's tail, below `first` its rank's own tree
                    self.count("local_rollback_binds")
        else:
            t.end, t.unit = (
                0,
                None,
            )  # nothing loaded: its tree's prefix (if any), then its own prefill
            c.pool.note_unit(
                t.rid,
                t.n,
                self.snap(t.n, t.own_tail),
                max_new=t.max_new,
                tail=t.own_tail,
                computed_from=local,
            )  # (the connector's computed position: the hand-off's `local`)
            t.state, t.cur = "prefill", local

    def _load(self, c: CtxRank, t: Turn) -> None:
        if t.fault == "restart" and not getattr(t, "restarted", False):
            c.load_stream.fail_on_call = c.load_stream.calls + 1
        win = [b for b in snapshot_blocks(t.end) if b >= t.first]
        pages = [(FA, t.hashes[b], t.fa_slots[b]) for b in range(t.first, t.end)] + [
            (WIN, t.hashes[b], t.win_slots[b]) for b in win
        ]
        if (
            self.landed_early
        ):  # the worker's two callbacks (its page-reuse wait and the in-pass landing)
            result = c.pool.load(
                t.rid,
                pages,
                c.load_copier,
                after_readback=lambda rid: self.count("readback_marks"),
                landed=lambda: self.count("landed_early"),
            )
        else:
            result = c.pool.load(t.rid, pages, c.load_copier)
        c.load_stream.fail_on_call = None
        if not result.ok:
            t.restarted = True
            self.count("restarts")
            c.pool.release(t.rid, "restart", keep=True)
            c.freeing.append((t.fa_slots, t.win_slots))
            c.freed.append(t.drid)
            t.fa_slots, t.win_slots = [], []
            t.state, t.first = "gate", 0
            return
        truth = self.truth.page
        wrong = [
            f"FA {b}"
            for b in range(t.first, t.end)
            if c.device.read(FA, t.fa_slots[b]) != truth(FA, t.hashes[b])
        ]
        wrong += [
            f"window {b}"
            for b in win
            if c.device.read(WIN, t.win_slots[b]) != truth(WIN, t.hashes[b])
        ]
        t.wrong_load = ", ".join(wrong)
        t.state, t.cur = "prefill", t.end
        t.loaded_blocks = t.end - t.first
        self.count("loads")
        if t.unit is not None and not wrong:
            self.count(
                "rollback_loads"
            )  # a load inside a deeper end's tail: the truth (its verdict fails otherwise)

    def _compute(self, c: CtxRank, t: Turn):
        """A chunk of the prefill: its blocks' truth into the device pages, and the pass's saves of them."""
        t.passes += 1
        chunk = self.rng.randint(2, 6)
        lo, hi = t.cur, min(t.n, t.cur + chunk)
        pages = []
        for b in range(lo, hi):
            fa = self.truth.page(FA, t.hashes[b])
            if (
                self.local_tree and b < t.fa_known
            ):  # the pool owns it, its save dedupe leaves it out: never signed
                fa = Truth.variant(fa, c.rank)
                self.count("local_variant_blocks")
            if b in t.nan:
                fa = Truth.with_nan(fa)
            c.device.write(FA, t.fa_slots[b], fa)
            c.device.write(WIN, t.win_slots[b], self.truth.page(WIN, t.hashes[b]))
            if b >= t.fa_known:  # owned blocks are never listed again (the save dedupe)
                pages.append((t.hashes[b], FA, t.fa_slots[b]))
        t.cur = hi
        if (
            hi >= t.n and t.tail_tokens
        ):  # its partial block: computed, never saved (no chain hash names it)
            c.device.write(FA, t.fa_slots[t.n], self.truth.partial(t.hashes[-1], t.tail_tokens))
        if (
            hi >= t.n
        ):  # its end's snapshot: of what it holds -- the window it loaded, and what it computed
            held = max(0, t.end - WINDOW_BLOCKS)
            pages += [
                (t.hashes[b], WIN, t.win_slots[b]) for b in self.snap(t.n, t.own_tail) if b >= held
            ]
        return request_transfers(t.rid, pages)

    def _verdict(self, c: CtxRank, t: Turn) -> None:
        path = None
        if (
            self.m4
            and not t.fault
            and self.m4_cancels
            and self._moved_own(t.drid)
            and t.sess.m4_probe is None
            and not t.sess.local_probe
        ):
            t.fault, path = (
                "cancel",
                self.m4_cancels.pop(),
            )  # its pages are the one copy of what it moved
        if t.sess.m4_cancel and t.sess.turns == 1 and not t.fault:
            if not self._moved_own(t.drid):
                t.verdict_from = getattr(t, "verdict_from", self.t)
                if self.t < t.verdict_from + M4_PROBE_CANCEL_WAIT_S:
                    return  # until its `moved` reached the directory: what it moved is its pages' then
                self.count("m4_probe_cancel_unmoved")
            else:
                t.fault, path = "cancel", "cancelled"
                self.count("m4_probe_cancelled")
        if t.fault == "cancel":
            path = path or ("cancelled" if t.local_only else self.rng.choice(CANCEL_PATHS))
            if (
                self.local_tree and t.cur >= t.n
            ):  # its prefill ran: its blocks stay in its rank's tree
                self._into_tree(c, t)
            if path in ("send_failed", "timeout"):
                c.pool.note_end(t.rid, path)
            if self.m4 and self._moved_own(t.drid):
                self.count(
                    f"m4_freed_{path}"
                )  # the one copy of what it moved goes: its units must go too
            c.pool.release(t.rid, "freed" if path == "error" else path)
            self._ctx_end(c, t, f"cancel_{path}")
            return
        v = c.pool.verdict(t.rid)
        if v is None:
            return
        if not v.ok:
            corrupt = self.corrupted & {bytes(h) for h in t.hashes[: t.end]}
            if not corrupt:
                self.fail(
                    "load",
                    f"request {t.drid}'s read-back failed with no fault injected: {v.reason}",
                )
            if (
                self.landed_early
            ):  # what it computed over that load: never published (held, then dropped)
                computed = set(range(t.end, t.cur))
                self.poisoned[t.drid] = computed
                bad = computed & self.signed.get(t.drid, set())
                if bad:
                    self.fail(
                        "poison",
                        f"{t.drid} signed blocks {sorted(bad)[:4]} it computed over a load whose "
                        "verdict was bad",
                    )
                if t.cur > t.end:
                    self.count("poison_held")
            c.pool.note_end(t.rid, "verify_failed")
            c.pool.release(t.rid, "freed")
            self.count("verify_caught")
            self._ctx_end(c, t, "verify_failed")
            return
        if t.wrong_load:
            self.fail(
                "load",
                f"request {t.drid} passed its read-back with bytes not the truth: {t.wrong_load}",
            )
        self._hand_off(c, t)

    def _ctx_end(self, c: CtxRank, t: Turn, why: str) -> None:
        c.turns.remove(t)
        c.freeing.append((t.fa_slots, t.win_slots))
        c.freed.append(t.drid)
        self._turn_done(t, answered=False)
        self.count(f"ctx_{why}")

    def _turn_done(self, t: Turn, answered: bool) -> None:
        """The client has the turn's outcome -- its answer once its decode ended (`answered`: the chain grows by
        it), or its failure: the session's next turn may come right away, while the generation rank may still
        hold the chain (it is read from there then: the bind's gen_reads)."""
        t.done, t.done_at = True, self.t
        t.sess.busy = False
        t.sess.turns -= 1
        if answered:  # (n - 1 new blocks: _chain counts the block it starts from)
            keep = t.sess.hashes[: len(t.sess.hashes) - self._rewrite(t)]
            if self.tail and t.sess.short_left > 0:  # a run of turns shorter than the tail
                t.sess.short_left -= 1
                n = self.rng.randint(2, self.tail)
                self.count("short_turns")
            elif t.sess.local_probe:
                n = LOCAL_PROBE_GROW
            elif (
                t.sess.keep_probe == "sibling"
            ):  # (a block a turn: it turns long within its rank's pages)
                n = 1
            else:
                n = self.rng.randint(1, self.tail + 5) if self.tail else self.rng.randint(1, 4)
            t.sess.hashes = (
                keep + self._chain(f"s{self.seed}-{t.sess.sid}-{t.rid}".encode(), n, keep[-1:])[1:]
            )
        t.sess.next_at = (
            self.t + self.rng.randint(0, 20) * STEP if t.sess.keep_probe != "sibling" else self.t
        )

    def _rewrite(self, t: Turn) -> int:
        """The rollback arm: how many blocks at the end of the turn's prompt its session's next turn rewrites (0: it
        continues the whole prompt) -- ROLLBACK_PLAN's depths first, while the turn's own end is registered, then at
        random; the system prompt and the session's first block stay."""
        if (
            not self.tail
            or self.rng.random() >= ROLLBACK_REWRITE
            or t.sess.break_probe
            or t.sess.local_probe
        ):
            return 0  # (the break probe's next turn reads its first turn's chain whole)
        u = self.d.by_end.get(bytes(t.hashes[-1]))
        if self.rewrite_plan and u is not None and u.live and u.end == t.n:
            k = self.rewrite_plan.pop(0)
            self.count("rollback_planned_rewrites")
        else:
            k = self.rng.randint(1, self.tail + 2)
        k = max(0, min(k, len(t.sess.hashes) - SYS_BLOCKS - 1))
        if k:
            self.count("rollback_rewrites")
        return k

    def _hand_off(self, c: CtxRank, t: Turn) -> None:
        g = (
            self.gen[0]
            if t.sess.lazy_burst
            else self.rng.choice(self.gen[1:] if self.keep else self.gen)
        )  # (keep:
        #                                                     rank 0 is its orphans' -- they age there, untouched)
        if (
            t.sess.keep_probe
        ):  # the keep arm's orphan on rank 0, its sibling on rank 1 -- forked at the orphan's
            g = self.gen[
                int(t.sess.keep_probe == "sibling") % len(self.gen)
            ]  # hand-off, inside its blocks
            if (
                t.sess.keep_probe == "orphan"
                and t.sess.sid not in self.keep_forked
                and len(t.hashes) > 2
            ):
                self.keep_forked.add(t.sess.sid)
                sib = self._new_session(
                    t.hashes[: len(t.hashes) - self.rng.randint(1, 2)],  # (inside its own blocks:
                    self.t + self.rng.randint(2, 10) * STEP,
                )  # the rank's, not its prefix's)
                sib.keep_probe, sib.turns = "sibling", KEEP_ORPHAN_TURNS
                self.count("keep_siblings")
        if (
            self.local_tree and len(self.gen) > 1
        ):  # LOCAL_PROBE_STEP's client on a rank the break probe never breaks
            if t.sess.local_probe:
                g = self.gen[-1]
            elif (t.sess.break_probe or t.sess.undrained) and g is self.gen[-1]:
                g = self.gen[0]  # (... nor the undrained client's failed batch)
        if t.sess.given_up and self.break_target is not None:
            g = self.break_target
        need = t.n + 2
        if (
            self.lazy
        ):  # the headroom gate over both pool groups: its refusal's need goes into the rank's room
            short = g.kvm.fits(need)
            if short:
                pg = min(short)
                want, free = short[pg]
                g.pool.report_deficit(pg, want - free, None, free=free)
                self.count("admission_waits")
                if t.sess.lazy_burst:
                    self.count("lazy_burst_waits")
                return
        elif len(g.kvm._free_slots) < need:
            return  # the generation rank has no pages for it yet: sent later
        cache = g.kvm.admit(t.rid, need)
        for b in range(len(t.fa_slots)):  # (its partial block too)
            g.device.write(FA, cache.pages[FA][b], c.device.read(FA, t.fa_slots[b]))
        t.gen, t.state = g, "sent"
        if t.fault == "not_received":
            self.slow[("handoff", t.drid)] = self.rng.randint(
                4, 12
            )  # the context's hand-off comes late
        if (
            t.fault == "late_handoff"
        ):  # a short answer whose decode ends before the hand-off is in (I19)
            t.max_new = t.decode_left = 2
            self.slow[("handoff", t.drid)] = self.rng.randint(3, 8)
        isl = t.n * TPB + (t.tail_tokens or 0)
        c.pool.handoff(t.rid, [("g", g.rank, t.rid)], max_new=t.max_new, isl=isl)
        truth = self.token_truth.setdefault(
            c.peer, dict.fromkeys(("requests", "prompt", "tree", "pool"), 0)
        )
        truth["requests"] += 1
        truth["prompt"] += isl
        truth["tree"] += t.served * TPB
        truth["pool"] += t.loaded_blocks * TPB
        if self.local_tree:
            self._into_tree(c, t)
        c.turns.remove(t)
        c.freeing.append((t.fa_slots, t.win_slots))
        c.freed.append(t.drid)
        t.greq = SimpleNamespace(
            py_request_id=t.rid,
            py_prompt_len=t.n * TPB + (t.tail_tokens or 1),
            py_max_new_tokens=t.max_new,
            py_decoding_iter=1,
            is_generation_only_request=True,
            py_disaggregated_params=SimpleNamespace(disagg_request_id=t.rid),
        )
        t.decode_left = t.max_new if t.fault != "late_handoff" else 2
        if t.sess.given_up and g is self.break_target:
            # the given-up client on the rank that broke: given up at its receipt, its `lost` slowed
            self.slow[("lost", str(t.rid))] = BREAK_PROBE_LOST_STEPS
            self.break_target = None
            self.count("break_probe_given_up_handoffs")
        if t.fault != "not_received":
            g.pool.on_received(t.greq, g.kvm)
        g.reqs[t.rid] = t
        self.count("handoffs")

    # ---- the generation side ----

    def _gen_step(self, g: GenRank) -> None:
        if self.step_no % g.every or self.t < g.frozen_until:
            return  # between this slower rank's steps, or while it pauses (`_nan_plan_pause`)
        for req in g.pool.release_ready():
            self._gen_free(g, int(req.py_request_id))
        for rid, t in list(g.reqs.items()):
            if t.greq is None or rid in self.ended:
                continue
            t.greq.py_decoding_iter += 1
            t.decode_left -= 1
            if self.partial_tail:
                self._decode_write(g, t)
            early = t.fault in ("gen_cancel", "not_received") and t.decode_left < t.max_new - 1
            if t.decode_left <= 0 or early:
                if t.fault == "gen_cancel":
                    t.greq.py_kv_pool_free_reason = (
                        "cancelled"  # the executor's tag: pre-copied all the same
                    )
                if t.fault == "not_received":
                    self.gen_lost.add(rid)
                self.ended.add(rid)
                self._turn_done(t, answered=t.fault not in ("gen_cancel", "not_received"))
                self.count("gen_done")
                if not g.pool.take(t.greq, g.kvm):
                    self._gen_free(g, rid)
                elif t.drid in self.break_hold and self.break_rank is None:
                    self.break_rank = (
                        g  # the probe's first turn is held there, readable: its next turn reads it
                    )
        if (
            self.rng.random() < FAULTS["gen_copy_fail"] / 4
            or (
                self.step_no in FORCED_STEPS["gen_copy_fail"]
                and g is self.gen[self.step_no % len(self.gen)]
            )
        ) and not self._probe_quiet():
            g.stream.fail_on_call = g.stream.calls + 1
        armed = g.undrained_armed
        calls = g.stream.calls
        if (
            armed
        ):  # the next copy fails with its first piece queued, and the drain's event cannot be made
            g.stream.fail_on_call, g.events.fail = calls + 1, 1
        g.pool.pump_copies(wait=False)
        g.pool.pump()
        g.pool.pump_copies(wait=True)
        g.pool.pump()
        g.stream.fail_on_call = None
        if armed:
            g.events.fail = 0
            if g.stream.calls > calls:  # a batch of this rank took it
                g.undrained_armed = False
                self.count("gen_undrained_faults")

    def _decode_block(self, t: Turn) -> int:
        """The partial-tail arm: the block the turn's next output token's KV goes into -- its partial block, then the
        ones after it (never one of its prompt's full blocks)."""
        return t.n + (t.tail_tokens + t.greq.py_decoding_iter - 2) // TPB

    def _decode_write(self, g: GenRank, t: Turn) -> None:
        """A decode step's KV: one token's bytes into the page of `_decode_block` (the first one after the prompt
        its partial block), on the generation rank -- output-token KV, which the pool never holds."""
        cache = g.kvm.kv_cache_map.get(t.rid)
        if cache is None or cache.closed:
            return
        b = min(self._decode_block(t), len(cache.pages[FA]) - 1)
        slot = cache.pages[FA][b] if b >= 0 else -1
        if slot < 0:
            return
        data = bytearray(g.device.read(FA, slot))
        k = (t.tail_tokens + t.greq.py_decoding_iter) % TPB * (PAGE // TPB)
        data[k] = (data[k] + 1) % 0x7F  # (a finite e4m3 byte)
        g.device.write(FA, slot, bytes(data))
        self.count("decode_writes")

    def _gen_free(self, g: GenRank, rid: int) -> None:
        """The generation rank frees the request's pages (the next owner writes over them at once)."""
        g.reqs.pop(rid, None)
        cache = g.kvm.kv_cache_map.get(rid)
        if cache is not None and self.gen_reading:
            read = {
                slot
                for reads in self.gen_reading.values()
                for rank, slot in reads
                if rank == g.rank
            }
            hit = sorted(read & {slot for slot in cache.pages[FA] if slot >= 0})
            if hit:
                self.fail(
                    "gen_read",
                    f"generation rank {g.rank} frees request {rid}'s pages {hit[:4]} while a gen "
                    "read of them is open (its load_done has not reached the directory)",
                )
        if rid in g.kvm.kv_cache_map:
            g.kvm.free(rid, str(rid))
            self.count("gen_freed")
        if g.kvm.early and self.lease_check:
            self.fail(
                "release",
                f"generation rank {g.rank} freed pages the directory still needed: {g.kvm.early[:4]}",
            )
        if g.kvm.early:
            self.count("early_freed_pages", len(g.kvm.early))
            g.kvm.early.clear()

    # ---- the checks ----

    def _check_lazy_sigs(self) -> None:
        """pull_lazy: no held segment waits for its writer's signature longer than a pre-copy's check would -- the
        directory's sig_wait_s after its decode ended, and a tick -- else every reader of it waits (sigwait)."""
        late = self.d.sig_wait_s + 0.15
        for x in self.d.segs.values():
            if x.owner != kp.GEN or x.full() or x.task is not None:
                continue
            req = self.d.reqs.get(x.rid)
            if req is not None and req.ended_at is not None and self.t - req.ended_at > late:
                self.fail(
                    "sigwait",
                    f"{x.rid}'s blocks [{x.start}, {x.start + x.n}) wait for their writer's "
                    f"signatures {self.t - req.ended_at:.2f} s after its decode ended",
                )

    def _check_gen_bytes(self, s) -> None:
        """gen_bytes: a segment a generation request owns is, in the pages its rank still holds for it, the truth --
        the bytes its signatures name -- but for a block the world broke (corrupt, nan)."""
        r = self.turns.get(int(s.rid)) if str(s.rid).isdigit() else None
        g = r.gen if r is not None else None
        cache = g.kvm.kv_cache_map.get(r.rid) if g is not None else None
        if cache is None or cache.closed:
            return
        for b in range(s.start, min(s.start + s.n, len(cache.pages[FA]), r.n)):
            slot = cache.pages[FA][b]
            h = bytes(r.hashes[b])
            if (
                slot < 0
                or b in r.nan
                or h in self.corrupted
                or bytes(s.hashes[(b - s.start) * H : (b - s.start + 1) * H]) != h
            ):
                continue
            if g.device.read(FA, slot) != self.truth.page(FA, h):
                self.fail(
                    "gen_bytes",
                    f"block {b} of {s.rid}, owned by generation rank {g.rank}'s pages, is not its "
                    "truth: bytes no signature of its row names",
                )

    def check(self) -> None:
        d = self.d
        held = {}
        gps = SEG // GRAIN_BYTES
        free = kd.CODE[kp.G_FREE]
        for m, numa, x in self._busy() | {g for grains in self.reading.values() for g in grains}:
            a = d.arenas.get((m, int(numa)))
            if a is not None and int(a.state[x]) == free:
                self.fail(
                    "freed",
                    f"grain {x} of {m} NUMA {numa} is on the free list while a queued copy, a mover's "
                    "task, a NIC read in flight or an unfinished load still reads or writes it",
                )

        def own(h, what):
            for numa, s, o, n in h.wire():
                for x in range(s * gps + o, s * gps + o + n):
                    key = (h.machine, int(numa), x)
                    if key in held:
                        self.fail(
                            "owner",
                            f"grain {x} of {h.machine} NUMA {numa} is held by {what} and {held[key]}",
                        )
                    held[key] = what

        def pages(h):
            a = self.arenas[h.machine]
            return [
                b"".join(
                    ctypes.string_at(a.address(Grains(h.machine, *r)), r[3] * GRAIN_BYTES)
                    for r in pg
                )[:PAGE]
                for pg in kp.split_pages(h.wire(), h.pages, h.gpp)
            ]

        for s in d.segs.values():
            if s.owner == kp.HOST and s.host is not None:
                own(s.host, f"segment at {s.start}")
                for i, data in enumerate(pages(s.host)):
                    h = s.hashes[i * H : (i + 1) * H]
                    if b"\x7f" in data[: 24 << 10]:
                        self.fail(
                            "finite", f"a host-owned FA page of block {s.start + i} holds a NaN"
                        )
                    if data != self.truth.page(FA, h) and h not in self.corrupted:
                        self.fail(
                            "bytes", f"block {s.start + i} owned by the host is not its truth"
                        )
            elif s.owner == kp.GEN and str(s.rid) in self.lost_seen:
                self.fail(
                    "dangling",
                    f"segment at {s.start} is owned by {s.rid}, whose loss the directory processed",
                )
            elif s.owner == kp.GEN:
                self._check_gen_bytes(s)
            elif (
                s.owner == kp.CTX and s.task is None and self.m4
            ):  # M4: the context pages are its one copy
                r = self.turns.get(int(s.rid)) if str(s.rid).isdigit() else None
                if r is None or r not in r.ctx.turns:
                    if r is None or not self.ctx_said.get(str(s.rid)):
                        self.fail(
                            "m4_owner",
                            f"segment at {s.start} is owned by {s.rid}'s context pages, which its "
                            "rank gave up without a word",
                        )
                elif len(r.fa_slots) < s.start + s.n:
                    self.fail(
                        "m4_owner",
                        f"segment at {s.start} is owned by {s.rid}'s context pages, which it no "
                        "longer holds",
                    )
                else:
                    for b in range(s.start, s.start + s.n):
                        if r.ctx.device.read(FA, r.fa_slots[b]) != self.truth.page(FA, r.hashes[b]):
                            self.fail(
                                "m4_bytes",
                                f"block {b} of {s.rid}, its one copy in its context pages, is not "
                                "its truth",
                            )
        for u in d.units.values():
            b = 0
            for s in u.path:
                if d.segs.get(s.key) is not s or s.start != b:
                    self.fail(
                        "closed", f"the end at {u.end} lists a segment at {s.start} that is gone"
                    )
                b += s.n
            if b != u.end or u.win.state == kp.LEAVING:
                self.fail(
                    "closed", f"the end at {u.end} has {b} blocks of path, window {u.win.state}"
                )
            w = u.win
            if w.state == kp.OWNED and w.host is not None:
                own(w.host, f"window at {w.end}")
                chain = [s.hashes[i * H : (i + 1) * H] for s in u.path for i in range(s.n)]
                for i, data in enumerate(pages(w.host)):
                    block = self.snap(u.end, u.win.tail)[i]
                    if data != self.truth.page(WIN, chain[block]):
                        self.fail(
                            "bytes",
                            f"window page {i} at {u.end} owned by the host is not its truth",
                        )
        for q in d.reqs.values():
            if (
                q.win is not None
                and q.win.unit is None
                and q.win.state == kp.OWNED
                and q.win.host is not None
            ):
                own(q.win.host, f"the window {q.rid} writes")
        for (m, numa), a in d.arenas.items():
            for x in np.flatnonzero(
                (a.state == kd.CODE[kp.G_OWNED]) | (a.state == kd.CODE[kp.G_READ])
            ).tolist():
                if (m, int(numa), x) not in held:
                    self.fail("owner", f"grain {x} of {m} NUMA {numa} is owned by no object")
        for st in self.streams():
            if st.violations:
                self.fail(
                    "copy",
                    f"a CPU touched bytes a queued copy still reads or writes: {st.violations[:2]}",
                )
        for c in self.ctx:
            if c.pool.counts["remote_task_refused"]:
                self.fail(
                    "placement",
                    f"{c.peer} was handed a write on another machine (I15: writes stay local)",
                )
        try:
            d.check_invariants()
        except AssertionError as exc:
            self.fail("tables", str(exc))

    # ---- the loop ----

    def step(self, live: bool) -> None:
        if self.pad_violation is not None:
            self.fail(*self.pad_violation)
        self.step_no += 1
        if self.step_no in LONG_PROMPTS:
            self._new_session(self.sys, self.t, extra=self.rng.randint(18, 26))
            self.count("long_prompts")
        if self.step_no in FORK_BURSTS:
            busy = [
                x
                for x in self.turns.values()
                if not x.done and x.sess.busy and x.n > SYS_BLOCKS + 1
            ]
            if busy:
                parent = self.rng.choice(busy)
                for _ in range(3):
                    child = self._new_session(
                        list(parent.hashes), self.t, extra=self.rng.randint(1, 3)
                    )
                    child.turns, child.burst, child.after = 1, True, parent
                self.count("fork_bursts")
        if self.step_no in PEEKS:
            self._peek()
        if self.step_no == self.steps + NAN_AFTER_PLAN_STEP:
            nan = self._new_session(
                [], self.t, extra=NAN_AFTER_PLAN_BLOCKS
            )  # a chain nobody else writes
            nan.turns, nan.nan_planned = 1, True
            self.nan_waiting = nan
        if self.nan_waiting is not None:
            self._nan_after_plan_start()
        self._undrained_step()
        if not self.pull:  # (the break probe breaks a rank's pre-copy path: d2h's)
            self._break_probe_step()
        if self.m4 and not self.lazy:
            self._m4_probe_step()
        if self.local_tree:
            self._local_probe_step()
        if self.pull and not self.lazy and live:
            self._gen_move_probe_step()
        elif self.gm_hold:  # (the drain: a try left mid-way lets its chain be pulled)
            self._gm_release()
        if self.lazy and self.step_no == self.steps + LAZY_BURST_STEP:
            self._lazy_burst()
        if (
            self.keep
            and live
            and self.step_no >= KEEP_ORPHAN_FROM
            and self.step_no % KEEP_ORPHAN_EVERY == 0
        ):
            s = self._new_session(
                [], self.t, extra=self.rng.randint(*KEEP_ORPHAN_BLOCKS)
            )  # a chain nobody else writes
            s.keep_probe, s.turns = "orphan", 1
            self.count("keep_orphans")
        if self.step_no in REVISITS:
            old = self.rng.choice(self.sessions[: max(1, len(self.sessions) // 2)])
            back = self._new_session(list(old.hashes), self.t, extra=self.rng.randint(1, 3))
            back.turns = self.rng.randint(1, 2)
            self.count("revisits")
        if live:
            for s in self.sessions:
                if not s.busy and s.turns > 0 and s.next_at <= self.t and not s.gen_move_probe:
                    self._start(s)
        self.links.due()
        if self.pull:
            self._unsafe_ended()
        self._pad_due()  # (the pad-fault arm's late and unsafe pad pulls; nothing otherwise)
        for mv in self.movers.values():
            mv.run_due()
        if self.rng.random() < FAULTS["land_flip"] / 4 and not self._probe_quiet():
            self.rng.choice(list(self.movers.values())).flip += 1
        if (
            self.step_no in FORCED_STEPS["land_flip"]
        ):  # a generation machine's: it checks pre-copies all the time
            self.rng.choice(
                [mv for m, mv in self.movers.items() if m in self.gen_machines]
            ).flip += 1
        for c in self.ctx:
            self._ctx_step(c)
        if (
            self.pull
        ):  # the write-back's NIC reads fail, cannot be stopped, or break on their way now and then
            for fault in ("fail", "unsafe", "flip"):
                if self.rng.random() < LAZY_NIC_FAULT and not self._probe_quiet():
                    self.gen_source.land_faults[fault] += 1
        if (
            self.lazy and not live
        ):  # the drain: an admission would need every page -- every held chain is pulled
            for g in self.gen:
                g.pool.report_deficit(FA_PG, GEN_SLOTS, None, free=len(g.kvm._free_slots))
        for g in self.gen:
            self._gen_step(g)
        out = self.d.tick()
        self.trace.append({"t": self.t, "kind": "tick", "out": out_digest(out)})
        for dest, m, p in out:
            self.links.send("dir", dest, m, p)
        self._after([])
        if self.lazy:
            self._check_pulls(out)

    def write_trace(self, why: str) -> str:
        """The trace as JSONL: a header (what made the directory: seed, topology, ablation, fingerprint, budget,
        options; and why the world failed), then every input in order. Returns its path."""
        name = f"world-{self.topology}-{self.seed}-{'+'.join(sorted(self.ablate)) or 'clean'}.jsonl"
        path = os.path.join(os.environ.get(TRACE_DIR_ENV) or tempfile.gettempdir(), name)
        with open(path, "w") as f:
            f.write(
                json.dumps(
                    {
                        "kind": "world",
                        "seed": self.seed,
                        "topology": self.topology,
                        "ablate": sorted(self.ablate - frozenset(WORLD_ABLATIONS)),
                        "fingerprint": self.fp,
                        "gibps": self.gibps,
                        "opts": OPTS,
                        "why": why,
                    }
                )
                + "\n"
            )
            for e in self.trace:
                f.write(json.dumps(e, default=str) + "\n")
        return path

    def run(self) -> "World":
        try:
            self._run()
        except BaseException as exc:
            exc.trace = self.write_trace(f"{type(exc).__name__}: {exc}")
            if isinstance(exc, Violation):
                exc.args = (f"{exc.args[0]} (trace: {exc.trace})",)
            raise
        finally:
            self.close()
        return self

    def _run(self) -> None:
        if True:
            for i in range(self.steps + self.drain):
                self.t = (i + 1) * STEP
                self.step(i < self.steps)
                if i % 5 == 0:
                    self.check()
                    if self.lazy:
                        self._check_lazy_sigs()
            if self.pad_violation is not None:
                self.fail(*self.pad_violation)
            self.check()
            stuck = [t.drid for t in self.turns.values() if not t.done]
            if stuck:
                self.fail("stuck", f"{len(stuck)} requests never finished: {stuck[:6]}")
            held = [g.rank for g in self.gen if g.pool.holds_pages()]
            if held:
                self.fail("stuck", f"generation ranks {held} still hold pages after the drain")
            if self.d._resv:
                self.fail(
                    "stuck", f"pull reservations left after the drain: {sorted(self.d._resv)[:5]}"
                )
            if self.lazy and self.d.lazy_held_bytes():
                self.fail(
                    "stuck", f"held finished chains after the drain: {self.d.lazy_held_bytes()}"
                )
            if any(self.d.quarantine.values()):
                self.fail(
                    "stuck", f"grains still quarantined after the drain: {list(self.d.quarantine)}"
                )
            orphans = self.d.orphan_bytes()
            if orphans:
                self.fail(
                    "orphans",
                    f"{orphans} B of grains no object, task, grant or quarantine references",
                )
            reach = self.d.reachability()
            if any(reach.values()):
                self.fail("reach", f"after the drain: {reach}")
            for mv in (
                self.movers.values()
            ):  # reads that may still write, answered unsafe, by path (Mover.stats)
                for key, n in mv.mover.stats()["unsafe"].items():
                    self.count(f"mover_unsafe_{key}", n)
            for g in self.gen:
                for key in (
                    "lost_asked",
                    "lost_answered",
                    "gen_lost_held",
                    "gen_lost_held_timeout",
                ):
                    self.count(key, g.pool.counts.get(key, 0))
            for c in self.ctx:
                self._check_token_ledger(c)
                for key in (
                    "gen_read_pieces",
                    "gen_read_bad",
                    "pad_retired",
                    "pad_retired_bytes",
                    "pad_late_answers",
                    "pad_ended_kept",
                    "pad_stale_answers",
                    "remote_task_refused",
                    "rollback_resumes",
                    "rollback_blocks",
                    "short_tail_ends",
                    "short_tail_noted",
                    "saves_queued",
                ):
                    self.count(f"ctx_{key}", c.pool.counts[key])
                retired = (
                    c.pool._retired_slices()
                )  # (out for good: a GET of theirs may have landed late)
                if c.pool.pad.in_use() != retired:  # every other slice is back by now (`stuck`)
                    self.fail(
                        "stuck",
                        f"{c.peer}: {c.pool.pad.in_use()} landing pad slices still out, {retired} "
                        "of them retired for good",
                    )

    def _check_token_ledger(self, c: "CtxRank") -> None:
        """The context rank's prompt-token ledger (its stats line's tokens_*) against the world's, over its hand-offs:
        each one's prompt tokens, its tree prefix (`served`), the FA blocks its run's load wrote and the rest computed;
        the pool's sources (gen / host_local / host_remote / ...) add up to the load total."""
        k = c.pool.counts
        pool = sum(k[f"tokens_pool_{where}"] for where in kc.POOL_TOKEN_SOURCES)
        truth = dict(
            self.token_truth.get(c.peer) or dict.fromkeys(("requests", "prompt", "tree", "pool"), 0)
        )
        truth["computed"] = truth["prompt"] - truth["tree"] - truth["pool"]
        got = {
            "requests": k["tokens_requests"],
            "prompt": k["tokens_prompt"],
            "tree": k["tokens_tree"],
            "pool": pool,
            "computed": k["tokens_computed"],
        }
        if got != truth or k["tokens_unbalanced"]:
            self.fail(
                "token_ledger",
                f"{c.peer}: the pool's ledger {got} (unbalanced {k['tokens_unbalanced']}) vs "
                f"the world's {truth}",
            )
        for where in kc.POOL_TOKEN_SOURCES:
            self.count(f"ctx_tokens_pool_{where}", k[f"tokens_pool_{where}"])
        self.count(
            "ctx_tokens_pool_host", k["tokens_pool_host_local"] + k["tokens_pool_host_remote"]
        )
        self.count("ctx_tokens_tree", k["tokens_tree"])

    def close(self) -> None:
        """Everything closed, whatever state a failure (or an ablation) left a component in: first what may still copy
        into an arena (the generation ranks' pre-copies, the context ranks' saves), then the movers, the mappings,
        and the arenas last."""
        # The NIC reads this world made unstoppable end with it. Its steps set each one's `ended` a few steps after
        # the read (`_unsafe_ended`); a world that failed first never would, and the mover's follow-up waiter
        # (Mover._after_unsafe: a daemon thread waiting up to an hour on it) would go on holding the task's replies --
        # and through them this world, its devices, arenas and pools -- past its test.
        for ended in [e for e, _dsts in self.unsafe_reads] + [
            e
            for item in self.unsafe_ends
            for e in (item[1] if isinstance(item[1], list) else [item[1]])
        ]:
            ended.set()  # (a land pull's item holds its reads' events: a multi-part pull's, several)
        closers = [lambda g=g: g.pool.close(timeout_s=1.0) for g in self.gen] + [
            c.pool.close for c in self.ctx
        ]
        closers += [mv.close for mv in self.movers.values()] + [c.arenas.close for c in self.ctx]
        closers += [a.close for a in self.arenas.values()]
        errors = []
        for close in closers:
            try:
                close()
            except Exception as exc:  # noqa: BLE001 - the next one is closed all the same
                errors.append(exc)
        # The ranks, movers and devices point back at the world: let their memory go now, not at some later
        # collection (a failure's traceback keeps the world itself).
        self.ctx, self.gen, self.movers, self.peers, self.trace = [], [], {}, {}, []
        gc.collect()
        if errors and not self.closing_quietly:
            raise errors[0]


def out_digest(out) -> str:
    """What the directory answered to one input, as a digest: every (destination, message, payload) in order."""
    h = hashlib.blake2b(digest_size=8)
    for dest, m, p in out:
        h.update(json.dumps([dest, m], sort_keys=True, default=str).encode())
        h.update(bytes(p))
    return h.hexdigest()


def replay(path: str, check: bool = True):
    """A failing world's directory again: a fresh Directory made as the trace's header says, every recorded input
    driven through it in order at its recorded time (debug: its invariants checked after every message). Raises if
    an answer differs from the recorded one; returns (the directory, the inputs replayed)."""
    with open(path) as f:
        header, *events = [json.loads(line) for line in f]
    clock = [0.0]
    d = kd.Directory(
        header["fingerprint"],
        clock=lambda: clock[0],
        wall=lambda: clock[0],
        ablate=header["ablate"],
        precopy_gibps=header["gibps"],
        debug=check,
        **header["opts"],
    )
    for i, e in enumerate(events):
        clock[0] = e["t"]
        msg = json.loads(e["msg"]) if e["kind"] == "msg" else None
        out = d.handle(msg, bytes.fromhex(e["payload"])) if msg is not None else d.tick()
        if out_digest(out) != e["out"]:
            raise AssertionError(
                f"input {i} at t={e['t']:.2f} ({(msg or {}).get('op', 'tick')}) answered "
                "otherwise than recorded"
            )
    return d, len(events)


SEEDS = range(8)
#: Ablations the world catches on every seed so far; the others need more exposure -- a fault or a workload shape
#: that exercises them, never a relaxed check.
CAUGHT_EVERY_SEED = (
    (
        "I1",
        "I2",
        "I3",
        "I4",
        "I5",
        "I6",
        "I7",
        "I8",
        "I9",
        "I10",
        "I11",
        "I12",
        "I13",
        "I14",
        "I15",
        "I16",
        "I17",
        "I18",
        "I19",
        "I20",
        "I21",
        "I22",
    )
    + LAZY_INVARIANTS
    + M4_INVARIANTS
    + KEEPER_INVARIANTS
    + LOCAL_INVARIANTS
)  # (their arms)
#: What a clean run of the eight seeds exercises, at least once in all of them together (stats of the world).
EXERCISED = (
    "loads",
    "handoffs",
    "gen_done",
    "pulls_read",
    "moves",
    "supersedes",
    "restarts",
    "forks",
    "evictions",
    "corruptions",
    "verify_caught",
    "land_flips",
    "slow_checks",
    "lookups_muted",
    "long_prompts",
    "revisits",
    "fork_bursts",
    "ctx_peek",
    "nan_refused_planned",
    "ctx_verify_failed",
    "ctx_cancel_cancelled",
    "ctx_cancel_send_failed",
    "ctx_cancel_timeout",
    "ctx_cancel_error",  # the last five: every path a context request's pages are freed by
    "pad_h2d",
    "ctx_tokens_pool_host",
    "ctx_tokens_pool_gen",
)  # the prompt-token ledger's (_check_token_ledger)


def nan_after_plan_hit(w: "World") -> bool:
    """NAN_AFTER_PLAN_STEP's construction held: its rank paused at its plan, its refusal came while it was planned;
    and GEN_UNDRAINED_STEP's undrainable failure was taken."""
    return (
        w.stats.get("nan_plan_paused") == 1
        and w.stats.get("nan_refused_planned") == 1
        and w.stats.get("gen_undrained_faults") == 1
    )


def lost_ack_hit(w: "World") -> bool:
    """BREAK_PROBE_GIVEN_UP_DECODE's construction held: the given-up client was handed to the rank that broke, and its
    pages waited there for the directory's answer to its `lost` -- the answer came, never the timeout."""
    return (
        w.stats.get("break_probe_given_up_handoffs") == 1
        and w.stats.get("gen_lost_held", 0) >= 1
        and w.stats.get("lost_answered", 0) >= 1
        and not w.stats.get("gen_lost_held_timeout")
    )


#: The early-demotion arms: d2h, and pull_lazy with M4 (its keepers' gen moves: the stale-queue case)
DEMOTE_ARMS = {"d2h": {}, "lazy-m4": {"gen_writeback": "pull_lazy", "load_is_move": True}}


@pytest.mark.parametrize("arm", sorted(DEMOTE_ARMS))
@pytest.mark.parametrize("topology", ("g1", "dep16"))
@pytest.mark.parametrize("seed", SEEDS)
def test_the_early_demote_world_keeps_every_invariant(seed, topology, arm):
    """Early demotion on, d2h and pull_lazy with M4: every check holds -- among them `lru` (a demoted
    predecessor ordered demote_predecessor_s earlier, as the directory's demote / restore events say) and
    `supersede` (an end goes only for a successor landed whole) --, and ends were demoted."""
    w = World(seed, topology=topology, early_demote=True, **DEMOTE_ARMS[arm]).run()
    assert w.d.counts.get("early_demoted"), dict(sorted(w.d.counts.items()))


@pytest.mark.parametrize("seed", SEEDS)
def test_the_g1_world_keeps_every_invariant(seed):
    w = World(seed).run()
    print(f"\n[world g1 {seed}] {w.stats}\n[directory] {dict(sorted(w.d.counts.items()))}")
    assert all(w.stats.get(k) for k in ("loads", "handoffs", "gen_done", "pulls_read")), w.stats
    assert nan_after_plan_hit(w), w.stats
    assert lost_ack_hit(w), w.stats


@pytest.mark.parametrize("arm", ("d2h", "multi3"))
@pytest.mark.parametrize("seed", SEEDS)
def test_the_async_save_world_keeps_every_invariant(seed, arm):
    """SAVE_ASYNC_ENV: every context rank's passes queued and run at its next step start (the executor's join) or at
    the request's end here: every check holds -- d2h, and the pool arm (pull, M4, landed-after-H2D)."""
    kw = dict(gen_writeback="pull", load_is_move=True, landed_early=True) if arm == "multi3" else {}
    w = World(seed, save_async=True, **kw).run()
    assert all(w.stats.get(k) for k in ("ctx_saves_queued", "loads", "handoffs", "gen_done")), (
        w.stats
    )


@pytest.mark.parametrize("arm", ("d2h", "multi3"))
@pytest.mark.parametrize("seed", SEEDS)
def test_the_numpy_load_plan_world_keeps_every_invariant(seed, arm):
    """LOAD_PLAN_NUMPY_ENV: every context rank's loads and read-backs planned from its region tables: every check
    holds -- d2h, and the pool arm (pull, M4, landed-after-H2D)."""
    kw = dict(gen_writeback="pull", load_is_move=True, landed_early=True) if arm == "multi3" else {}
    w = World(seed, load_plan_numpy=True, **kw).run()
    assert all(w.stats.get(k) for k in ("loads", "handoffs", "gen_done")), w.stats


@pytest.mark.parametrize("plan_numpy", (False, True), ids=("per_page", "numpy"))
def test_the_gen_load_cpu_split_measures_every_part(monkeypatch, plan_numpy):
    """GEN_LOAD_CPU_ENV (a measurement): the pull arm's generation-sourced loads split their loader time by part --
    pieces, post, answer, check, plan, submit -- and every check holds with it on."""
    monkeypatch.setenv(kc.GEN_LOAD_CPU_ENV, "1")
    w = World(0, gen_writeback="pull", load_plan_numpy=plan_numpy)
    pools = [c.pool for c in w.ctx]
    w.run()
    parts = {}
    for pool in pools:
        for k, v in (pool.gen_load_cpu or {}).items():
            parts[k] = parts.get(k, 0) + v[2]
    if w.stats.get(
        "ctx_gen_read_pieces"
    ):  # (the seed's generation-sourced loads: every part of them measured)
        assert all(parts.get(k) for k in ("pieces", "post", "answer", "check", "plan", "submit")), (
            parts,
            w.stats,
        )
    else:
        assert not parts, parts


@pytest.mark.parametrize("seed", SEEDS)
def test_numpy_plans_from_reversed_region_tables_are_caught(seed):
    """The numpy load plans' ablation: the region tables' regions in reverse order -- every loaded page's bytes land
    in the wrong regions. Every seed must fail a check."""
    with pytest.raises(Violation) as err:
        World(seed, ablate=("ctx_plan_reversed",)).run()
    print(f"\n[world plan reversed {seed}] {str(err.value)[:300]}")


@pytest.mark.parametrize("seed", SEEDS)
def test_late_saves_issued_after_their_pages_were_reused_are_caught(seed):
    """The asynchronous saves' ablation: each pass's copy-on-save issued two steps late, with no join -- after its
    request may have handed off and its pages gone to another request. Every seed must fail a check."""
    with pytest.raises(Violation) as err:
        World(seed, ablate=("ctx_late_saves",)).run()
    print(f"\n[world late saves {seed}] {str(err.value)[:300]}")


@pytest.mark.parametrize("seed", SEEDS)
def test_the_dep16_world_keeps_every_invariant(seed):
    w = World(seed, topology="dep16").run()
    print(f"\n[world dep16 {seed}] {w.stats}\n[directory] {dict(sorted(w.d.counts.items()))}")
    assert all(w.stats.get(k) for k in ("loads", "handoffs", "gen_done", "pulls_read")), w.stats
    assert nan_after_plan_hit(w), w.stats


@pytest.mark.parametrize("topology,inflight", (("g1", 2), ("g1", 4), ("dep16", 4), ("g1", 8)))
@pytest.mark.parametrize("seed", SEEDS)
def test_with_failed_pad_pulls_the_world_keeps_every_invariant(seed, topology, inflight):
    """The pad arms: PAD_FLIP_STEPS' pulls fail their check, two pieces in flight (as before) and
    TRTLLM_KV_POOL_PAD_INFLIGHT=4 (each loader keeps four pulls out, its pad twice as big): every check holds -- the
    `pad` check too, the failed pulls among the pieces in flight."""
    w = World(
        seed, topology=topology, pad_inflight=inflight, pad_flips=True, pad_h2d_fails=True
    ).run()
    print(f"\n[world {topology} pad x{inflight} {seed}] {w.stats}")
    assert all(
        w.stats.get(k)
        for k in (
            "loads",
            "handoffs",
            "gen_done",
            "pulls_read",
            "pad_h2d",
            "pad_flips",
            "pad_h2d_fails",
        )
    ), w.stats


@pytest.mark.parametrize("topology", ("g1", "dep16"))
@pytest.mark.parametrize("seed", SEEDS)
def test_with_eight_pad_pieces_answered_out_of_order_the_world_keeps_every_invariant(
    monkeypatch, seed, topology
):
    """TRTLLM_KV_POOL_PAD_INFLIGHT=8, its answers out of order: pieces of one page (a pad of eight
    slices), every pad pull's answer held until its loader next waits, then all held ones in a random order
    (flushing_threading), PAD_FLIP_STEPS' pulls broken and PAD_H2D_FAIL_STEPS' H2D submits failed among them: every
    check holds -- `pad` (a piece copied only on its own pull's passed check), `pad_reuse` (a slice back only once
    nothing writes it), `copy`, `stuck` (every slice back at the drain) --, answers came out of order, and eight
    pieces were out at once (held max 8)."""
    monkeypatch.setattr(kc, "threading", flushing_threading())
    w = World(
        seed,
        topology=topology,
        pad_inflight=8,
        pad_flips=True,
        pad_h2d_fails=True,
        pad_shuffle=True,
    ).run()
    print(f"\n[world {topology} pad x8 shuffled {seed}] held max {w.pad_held_max} {w.stats}")
    assert all(
        w.stats.get(k)
        for k in (
            "loads",
            "handoffs",
            "gen_done",
            "pad_h2d",
            "pad_flips",
            "pad_h2d_fails",
            "pad_answers_reordered",
        )
    ), w.stats
    assert w.pad_held_max == 8, w.pad_held_max


@pytest.mark.parametrize("seed", SEEDS[:2])
def test_pad_answers_handed_out_by_order_are_refused_by_the_reservation_they_name(
    monkeypatch, seed
):
    """The answers' routing ablated (pad_answer_fifo: each answer to the callback of the pull posted after its own, as
    a link routing by place would), broken pieces every 20 steps: every answer names its own slice reservation (meta
    slice, gen), so the piece it reaches refuses it (pad_stale_answers) -- that piece times out and its slice is
    retired -- and no broken piece's bytes go ahead: the world keeps every invariant."""
    monkeypatch.setattr(kc, "threading", flushing_threading())
    monkeypatch.setitem(globals(), "PAD_FLIP_STEPS", tuple(range(20, 300, 20)))
    w = World(
        seed, ablate={"pad_answer_fifo"}, pad_inflight=8, pad_flips=True, pad_shuffle=True
    ).run()
    assert w.stats["ctx_pad_stale_answers"] > 0 and w.stats["ctx_pad_retired"] > 0, w.stats


def test_eight_pad_answers_handed_out_by_order_not_by_task_are_caught_on_every_seed(monkeypatch):
    """The ablation of the answers' routing (pad_answer_fifo: each answer to the callback of the pull posted after its
    own, as a link routing by place would) and of the reservation check that refuses them (ctx_side.CtxPool.
    _pad_answer_for: every answer taken), broken pieces every 20 steps: a broken piece's refusal reaches another piece
    and its own copy goes ahead on another's pass -- `pad` (or the bytes it loaded, `load`) catches it on all eight
    seeds."""
    monkeypatch.setattr(kc, "threading", flushing_threading())
    monkeypatch.setattr(kc.CtxPool, "_pad_answer_for", staticmethod(lambda region, fields: True))
    monkeypatch.setitem(
        globals(), "PAD_FLIP_STEPS", tuple(range(20, 300, 20))
    )  # more broken pieces to mis-route
    missed = []
    for seed in SEEDS:
        try:
            World(
                seed, ablate={"pad_answer_fifo"}, pad_inflight=8, pad_flips=True, pad_shuffle=True
            ).run()
            missed.append(seed)
        except Violation as v:
            assert v.check in ("pad", "load", "copy"), v
    assert not missed, f"pad answers routed by order went uncaught on seeds {missed}"


def test_a_pad_slice_whose_h2d_submit_failed_left_out_is_caught_on_every_seed(monkeypatch):
    """The ablation (ctx_side.CtxPool._pad_back_after_failed_h2d: nothing -- the slice of a checked piece whose H2D
    submit raised stays out, as before the fix): PAD_H2D_FAIL_STEPS' failed submits leak their slices, and the drain's
    `stuck` check catches it on all eight seeds."""
    monkeypatch.setattr(kc.CtxPool, "_pad_back_after_failed_h2d", lambda self, region: None)
    missed = []
    for seed in SEEDS:
        try:
            World(seed, pad_flips=True, pad_h2d_fails=True).run()
            missed.append(seed)
        except Violation as v:
            assert v.check == "stuck" and "landing pad slices still out" in str(v), v
    assert not missed, (
        f"a pad slice left out after its failed H2D submit went uncaught on seeds {missed}"
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_with_late_and_unsafe_pad_pulls_the_world_keeps_every_invariant(seed):
    """The pad-fault arm (four pieces in flight): PAD_FAULT_STEPS' pulls answered late or unsafe -- no slice of theirs
    goes back while their bytes may still land (`pad_reuse`): each is retired for good -- neither the late answer nor
    the mover's `pull_ended` brings it back (M4: no fence proves their GETs ended) -- and every other slice is back
    at the drain (`stuck`)."""
    w = World(seed, pad_inflight=4, pad_faults=True).run()
    print(f"\n[world pad faults {seed}] {w.stats}")
    assert all(
        w.stats.get(k) for k in ("loads", "handoffs", "pad_late", "pad_unsafe", "ctx_pad_retired")
    ), w.stats
    assert w.stats["ctx_pad_retired"] == w.stats["pad_late"] + w.stats["pad_unsafe"], w.stats
    assert w.stats["ctx_pad_ended_kept"] == w.stats["pad_ended"], w.stats


def test_a_pad_slice_given_back_while_its_read_may_still_write_it_is_caught_on_every_seed(
    monkeypatch,
):
    """The ablation (ctx_side.CtxPool._pad_may_still_write: never -- a slice whose pull is unanswered goes back when its
    loader gives up, one answered unsafe goes back too): the pad-fault arm's late and unsafe reads may still write
    slices given back -- `pad_reuse` catches it on all eight seeds."""
    monkeypatch.setattr(
        kc.CtxPool, "_pad_may_still_write", staticmethod(lambda answered, fields: False)
    )
    missed = []
    for seed in SEEDS:
        try:
            World(seed, pad_inflight=4, pad_faults=True).run()
            missed.append(seed)
        except Violation as v:
            assert v.check == "pad_reuse", v
    assert not missed, (
        f"a pad slice given back while its read could still write it went uncaught on seeds {missed}"
    )


def test_a_pad_slice_reused_while_its_h2d_copies_are_queued_is_caught_on_every_seed(monkeypatch):
    """The ablation of both guards of a checked piece's slice: its H2D copies' `then` (ctx_side.CtxPool._pad_after_h2d:
    back at once) and the pad's own wait for its queued copies at release (RegionPool.release's guard): the load's
    next pull writes the slice while those copies still read it -- the `copy` check, or the read-back of those bytes
    (`load`), catches it on all eight seeds.
    (Either guard alone keeps the world clean.)"""
    monkeypatch.setattr(kc.CtxPool, "_pad_after_h2d", lambda self, region: self.pad.release(region))
    real = World.__init__

    def unguarded(self, *a, **kw):
        real(self, *a, **kw)
        for c in self.ctx:
            c.pool.pad._copiers = []

    monkeypatch.setattr(World, "__init__", unguarded)
    missed = []
    for seed in SEEDS:
        try:
            World(seed).run()
            missed.append(seed)
        except Violation as v:  # the next pull's write over queued copies (`copy`), or their bytes then wrong (`load`)
            assert v.check in ("copy", "load"), v
    assert not missed, (
        f"a pad slice reused under its queued H2D copies went uncaught on seeds {missed}"
    )


def test_a_pad_piece_copied_whatever_its_check_said_is_caught_on_every_seed(monkeypatch):
    """The ablation (ctx_side.CtxPool._pad_checked: every answered pull counts as checked -- the H2D does not wait for
    the verdict): PAD_FLIP_STEPS' broken pieces reach KV pages, and the `pad` check catches it on all eight seeds."""
    monkeypatch.setattr(kc.CtxPool, "_pad_checked", staticmethod(lambda fields: True))
    missed = []
    for seed in SEEDS:
        try:
            World(seed, pad_flips=True).run()
            missed.append(seed)
        except Violation as v:
            assert v.check == "pad", v
    assert not missed, f"a pad piece copied before its verdict went uncaught on seeds {missed}"


@pytest.mark.parametrize(
    "layout,topology,inflight",
    (
        ("interleaved", "g1", 2),
        ("interleaved", "g1", 4),
        ("interleaved", "dep16", 4),
        ("v2", "g1", 4),
    ),
)
@pytest.mark.parametrize("seed", SEEDS)
def test_with_merged_pad_descriptors_the_world_keeps_every_invariant(
    monkeypatch, seed, layout, topology, inflight
):
    """The pad merge arms: every pad read through the real NixlPullSource with its merge on, PAD_FLIP_STEPS' pulls
    broken on their way: every check holds -- `nixl_desc` (every descriptor inside one registration and one VMM chunk
    on both sides) and `pad_bytes` (no page off its signature but the broken ones) too. Interleaved, the merge really
    joined descriptors; v2 (a pool a region), it joined none."""
    monkeypatch.setenv(km.PAD_MERGE_ENV, "1")
    w = World(
        seed, topology=topology, pad_inflight=inflight, pad_flips=True, pad_merge=layout
    ).run()
    c = w.gen_source.counts
    print(f"\n[world {topology} pad merge {layout} x{inflight} {seed}] {w.stats}\n[nixl] {c}")
    assert all(
        w.stats.get(k) for k in ("loads", "handoffs", "gen_done", "pad_flips", "nixl_xfers")
    ), w.stats
    assert c["descs"] > 0 and c["reads"] == w.stats["nixl_xfers"], c
    assert (c["descs_merged"] > 0) if layout == "interleaved" else (c["descs_merged"] == 0), c


@pytest.mark.parametrize("seed", SEEDS[:2])
def test_with_the_merge_switch_off_the_interleaved_world_sends_every_region_apart(
    monkeypatch, seed
):
    """PAD_MERGE_ENV unset -- TRTLLM_KV_POOL_PAD_INFLIGHT set, the depth alone since the split --: the same arm joins
    nothing (descs_merged 0) and keeps every invariant."""
    monkeypatch.delenv(km.PAD_MERGE_ENV, raising=False)
    monkeypatch.setenv(kc.PAD_INFLIGHT_ENV, "4")
    w = World(seed, pad_inflight=4, pad_flips=True, pad_merge="interleaved").run()
    assert (
        not w.gen_source.merge
        and w.gen_source.counts["descs_merged"] == 0
        and w.stats.get("nixl_xfers")
    ), w.stats


@pytest.mark.parametrize("layout,merge", (("interleaved", "1"), ("v2", "0"), ("v2", "1")))
@pytest.mark.parametrize("seed", SEEDS)
def test_with_numpy_pull_descriptors_the_world_keeps_every_invariant(
    monkeypatch, seed, layout, merge
):
    """TRTLLM_KV_POOL_PAD_FAST_DESCS=1 (mover._fast_descs, the descriptors handed to NIXL as arrays) in the pad merge
    arms, four pieces in flight, the pad flips: every check holds (`nixl_desc` on every row the arrays carry,
    `pad_bytes`, `pad`); the reads went the numpy way (descs_fast), interleaved with the merge joining descriptors,
    v2 joining none."""
    monkeypatch.setenv(km.PAD_FAST_DESCS_ENV, "1")
    monkeypatch.setenv(km.PAD_MERGE_ENV, merge)
    w = World(seed, pad_inflight=4, pad_flips=True, pad_merge=layout).run()
    c = w.gen_source.counts
    print(f"\n[world pad fast descs {layout} merge {merge} {seed}] {w.stats}\n[nixl] {c}")
    assert all(w.stats.get(k) for k in ("loads", "handoffs", "pad_flips", "nixl_xfers")), w.stats
    assert c.get("descs_fast", 0) > 0 and not c.get("descs_array_refused"), c
    assert (c["descs_merged"] > 0) if layout == "interleaved" else (c["descs_merged"] == 0), c


def _merged_any_gap(local, remote, regions, local_regs):
    """The ablation of km._merged's remote side: neighbours joined wherever the local side continues -- a remote gap
    (pages that are not neighbours in HBM) read as if it were none."""
    out_l, out_r = [], []
    for (la, ln, ld), (ra, rn, rd) in zip(local, remote):
        if out_l and out_l[-1][0] + out_l[-1][1] == la and out_r[-1][2] == rd:
            out_l[-1] = (out_l[-1][0], out_l[-1][1] + ln, ld)
            out_r[-1] = (out_r[-1][0], out_r[-1][1] + rn, rd)
            continue
        out_l.append((la, ln, ld))
        out_r.append((ra, rn, rd))
    return out_l, out_r


def _merged_any_chunk(local, remote, regions, local_regs):
    """The ablation of km._merged's VMM chunk rule: neighbours on both sides joined across a chunk boundary."""
    out_l, out_r = [], []
    for (la, ln, ld), (ra, rn, rd) in zip(local, remote):
        if (
            out_l
            and out_l[-1][0] + out_l[-1][1] == la
            and out_r[-1][0] + out_r[-1][1] == ra
            and out_r[-1][2] == rd
        ):
            out_l[-1] = (out_l[-1][0], out_l[-1][1] + ln, ld)
            out_r[-1] = (out_r[-1][0], out_r[-1][1] + rn, rd)
            continue
        out_l.append((la, ln, ld))
        out_r.append((ra, rn, rd))
    return out_l, out_r


@pytest.mark.parametrize(
    "ablation,layout,caught",
    (
        (_merged_any_gap, "v2", ("pad_bytes", "nixl_desc")),
        (_merged_any_chunk, "interleaved", ("nixl_desc",)),
    ),
    ids=["remote_gap", "vmm_chunk"],
)
def test_a_merge_that_joins_what_it_must_not_is_caught_on_every_seed(
    monkeypatch, ablation, layout, caught
):
    """The ablations of the merge (km._merged): joined across a remote gap (v2: a page's next region read from its
    first region's pool -- the mover's signature check refuses the piece and `pad_bytes` says no fault of the world's
    made it; past the end of a pool, `nixl_desc`) or across a VMM chunk (interleaved: `nixl_desc`, NIXL's refusal), on
    all eight seeds, two pieces in flight."""
    monkeypatch.setenv(km.PAD_MERGE_ENV, "1")
    monkeypatch.setattr(km, "_merged", ablation)
    missed = []
    for seed in SEEDS:
        try:
            World(seed, pad_flips=True, pad_merge=layout).run()
            missed.append(seed)
        except Violation as v:
            assert v.check in caught, v
    assert not missed, f"a merge by {ablation.__name__} went uncaught on seeds {missed}"


def test_with_merged_descriptors_a_pad_piece_copied_whatever_its_check_said_is_caught_on_every_seed(
    monkeypatch,
):
    """The pad check's ablation (ctx_side.CtxPool._pad_checked: every answered pull counts as checked) in the pad merge
    arm, four pieces in flight: PAD_FLIP_STEPS' broken pieces reach KV pages -- `pad` catches it on all eight seeds."""
    monkeypatch.setenv(km.PAD_MERGE_ENV, "1")
    monkeypatch.setattr(kc.CtxPool, "_pad_checked", staticmethod(lambda fields: True))
    missed = []
    for seed in SEEDS:
        try:
            World(seed, pad_inflight=4, pad_flips=True, pad_merge="interleaved").run()
            missed.append(seed)
        except Violation as v:
            assert v.check == "pad", v
    assert not missed, (
        f"a merged pad piece copied before its verdict went uncaught on seeds {missed}"
    )


def test_the_clean_world_exercises_every_rule():
    """Over the eight G1 seeds: every rule this world is there to test happened (a check that never fires on a clean
    run proves nothing)."""
    total: Dict[str, int] = {}
    for seed in SEEDS:
        w = World(seed).run()
        for k, v in w.stats.items():
            total[k] = total.get(k, 0) + v
    missing = [k for k in EXERCISED if not total.get(k)]
    assert not missing, (missing, total)


#: What the pull_lazy arm exercises on every seed of each topology (the directory's counters).
LAZY_EXERCISED = (
    "lazy_pull_chains",
    "lazy_chains_landed",
    "lazy_short_episodes",
    "lazy_read_blocks",
    "room_reports",
    "pull_landed",
    "lazy_pull_binding_fa",
    "lazy_pull_binding_win",
)


@pytest.mark.parametrize("topology", ("g1", "dep16"))
@pytest.mark.parametrize("seed", SEEDS)
def test_the_pull_lazy_world_with_the_lost_ack_keeps_every_invariant(seed, topology):
    """LOST_ACK_ENV in the pull_lazy arm (its exposure arms below run without it): every check holds, and every
    `lost` the ranks asked was answered -- none of their pages went on the timeout."""
    w = World(seed, topology=topology, gen_writeback="pull_lazy", gen_lost_ack=True).run()
    print(f"\n[world {topology} pull_lazy lost ack {seed}] {w.stats}")
    assert w.stats.get("lost_asked", 0) == w.stats.get("lost_answered", 0) > 0, w.stats
    assert not w.stats.get("gen_lost_held_timeout"), w.stats


@pytest.mark.parametrize("topology", ("g1", "dep16"))
@pytest.mark.parametrize("seed", SEEDS)
def test_the_pull_lazy_world_keeps_every_invariant(seed, topology):
    """pull_lazy on both topologies: every check holds -- no pull or pre-copy of a chain never selected, a chain
    selected only while its rank is short and oldest first, never more than the room asks for, never released before
    its pull landed nor dropped while held --, chains are held, read there by next turns, selected in shortness
    episodes of either pool group and pulled through faulty NIC reads, and nothing is held after the drain. Its
    exposure counters (LAZY_EXERCISED and the stats below) were tuned with the generation ranks' lost ack off (the
    pull_lazy default of World's gen_lost_ack): on, the answers' extra link traffic moves the trajectories ([6-dep16]
    no longer exercised lazy_pull_binding_win) -- the lost-ack arm above runs it on."""
    w = World(seed, topology=topology, gen_writeback="pull_lazy").run()
    print(
        f"\n[world {topology} pull_lazy {seed}] {w.stats}\n[directory] {dict(sorted(w.d.counts.items()))}"
    )
    missing = [k for k in LAZY_EXERCISED if not w.d.counts.get(k)]
    assert not missing, f"{topology} seed {seed} did not exercise {missing}: {w.d.counts}"
    exercised = (
        "loads",
        "handoffs",
        "gen_done",
        "admission_waits",
        "lazy_burst_waits",  # (LAZY_BURST_STEP)
        "nic_err_in_flight",
        "unsafe_follow_ups",
    )  # (NicSource.err_in_flight: the first land pull's)
    assert all(w.stats.get(k) for k in exercised), w.stats
    unsafe = w.stats.get(
        "mover_unsafe_land", 0
    )  # every land read that may still write, answered so
    assert unsafe == w.stats.get("nic_unsafe", 0) + w.stats["nic_err_in_flight"], w.stats


@pytest.mark.parametrize("topology", ("g1", "dep16"))
@pytest.mark.parametrize("seed", SEEDS)
def test_the_keep_world_keeps_every_invariant(seed, topology):
    """The keep arm (keep_on_gen) on both topologies: every check holds -- among them lruage (a
    drop only of a chain older than the host's oldest end with no free room for it), sibling (a younger end's next
    lookup resumes it), forced, lazy_order by the one LRU as each chain is taken, lazy_eager / lazy_count by the byte
    marks and the band, and the drain's stuck --, and the watermark demoted and dropped chains under its low water
    and kept segments for younger ends."""
    w = World(seed, topology=topology, gen_writeback="pull_lazy", keep=True, steps=KEEP_STEPS).run()
    st = w.d.keep_stats()
    print(f"\n[world {topology} keep {seed}] {st}")
    assert all(st[k] for k in ("demoted_chains", "dropped_chains", "low_chains", "episodes")), st
    assert st["kept_segments"] + st["left_segments"] and w.stats.get("keep_siblings"), (st, w.stats)


@pytest.mark.parametrize("topology", ("g1", "dep16"))
@pytest.mark.parametrize("inv", sorted(KEEP_CAUGHT_BY))
def test_with_a_keep_invariant_ablated_the_keep_world_fails_on_every_seed(inv, topology):
    """keep_on_gen's invariants ablated in the keep arm, each caught on all eight seeds by its own check: I65 (a
    demote's landing never tells its rank) by stuck, I68 (every chain taken dropped) by lruage, I77 (a drop's
    segments left standing) by release, I79 (a younger end's segments dropped too) by sibling -- real harm."""
    seen = {}
    for seed in SEEDS:
        try:
            World(
                seed,
                ablate={inv},
                topology=topology,
                gen_writeback="pull_lazy",
                keep=True,
                steps=KEEP_STEPS,
            ).run()
        except Violation as v:
            seen[seed] = v.check
    print(f"\n[ablation {topology}] {inv}: caught on {len(seen)} of {len(SEEDS)} seeds: {seen}")
    assert len(seen) == len(SEEDS) and set(seen.values()) == {KEEP_CAUGHT_BY[inv]}, seen


@pytest.mark.parametrize("topology", sorted(TOPOLOGIES))
@pytest.mark.parametrize("seed", SEEDS)
def test_the_pull_lazy_world_with_multi_part_pulls_keeps_every_invariant(seed, topology):
    """pull_lazy with every mover saying pull_parts -- the directory sends a chain's consecutive
    segments in one land pull, the real Mover reads them part by part and answers a verdict a part (an unsafe part's
    follow-up naming only it). Every check holds as in the pull_lazy world, multi-part pulls went out, and every land
    read that may still write was answered so (per part)."""
    w = World(seed, topology=topology, gen_writeback="pull_lazy", pull_parts=True).run()
    print(
        f"\n[world {topology} pull_lazy parts {seed}] {w.stats}\n[directory] {dict(sorted(w.d.counts.items()))}"
    )
    missing = [k for k in LAZY_EXERCISED if not w.d.counts.get(k)]
    assert not missing, f"{topology} seed {seed} did not exercise {missing}: {w.d.counts}"
    assert w.d.counts.get("pull_parts_tasks", 0) > 0, w.d.counts
    unsafe = w.stats.get("mover_unsafe_land", 0)
    assert unsafe == w.stats.get("nic_unsafe", 0) + w.stats.get("nic_err_in_flight", 0), w.stats


@pytest.mark.parametrize("parts", [True, False])
def test_with_a_follow_up_before_its_reads_ended_the_world_fails_on_every_seed(monkeypatch, parts):
    """The mover's follow-up of an unsafe land pull frees its quarantined grains: it must wait until every read of the
    pull that may still write has ended. Ablated -- `_after_unsafe` given an `ended` already set, so the follow-up goes
    straight after the answer --, the world sees it come early on every seed (early_follow_up), with and without
    multi-part pulls."""
    real = km.Mover._after_unsafe

    def early(self, task, ended, *args, **kwargs):
        done = threading.Event()
        done.set()
        return real(self, task, done, *args, **kwargs)

    monkeypatch.setattr(km.Mover, "_after_unsafe", early)
    seen = {}
    for seed in SEEDS:
        try:
            World(seed, gen_writeback="pull_lazy", pull_parts=parts).run()
        except Violation as exc:
            seen[seed] = exc.check
    assert set(seen) == set(SEEDS) and set(seen.values()) == {"early_follow_up"}, seen


def test_with_an_errored_pull_answered_drained_while_its_read_is_in_flight_the_world_fails_on_every_seed(
    monkeypatch,
):
    """The mover's earlier classification of NIXL's ERR put back (mover.read_may_still_write: only a still-running read
    may write): a land pull whose read errored with a request still in flight is answered failed, the directory gives
    its grains back -- to the free list or its chain's reservation -- and the late bytes land in them (`late_landing`,
    `freed`) -- the pull_lazy arm, on every seed (the first land pull's read, NicSource.err_in_flight)."""
    monkeypatch.setattr(km, "read_may_still_write", lambda state: state == "PROC")
    missed = []
    for seed in SEEDS:
        try:
            World(seed, gen_writeback="pull_lazy").run()
            missed.append(seed)
        except Violation:
            pass
    assert not missed, f"an errored pull answered drained, the world passed seeds {missed}"


def test_a_read_that_may_still_write_answered_failed_is_caught_on_every_seed(monkeypatch):
    """The ablation of the mover's one classification of a read's error (mover.Mover._pull_state: every error
    "failed" -- a PadUnsafe swallowed into a plain failure): a land pull whose read may still write -- unstoppable, or
    an error with a request of it in flight -- is answered failed, the directory gives its grains back, and its late
    bytes land in them (`late_landing`) or they sit on the free list while it is in flight (`freed`): the pull_lazy
    arm, on every seed. Without it the same reads are answered unsafe, counted per path (Mover.stats unsafe)."""
    monkeypatch.setattr(km.Mover, "_pull_state", staticmethod(lambda exc: "failed"))
    missed = []
    for seed in SEEDS:
        try:
            World(seed, gen_writeback="pull_lazy").run()
            missed.append(seed)
        except Violation as v:
            assert v.check in ("freed", "late_landing"), v
    assert not missed, (
        f"a read that may still write answered failed went uncaught on seeds {missed}"
    )


#: What the load-is-move arm exercises on every seed (the world's and the directory's counters).
M4_EXERCISED = ("load_moves", "load_move_handed_blocks", "loads", "handoffs", "gen_done")


@pytest.mark.parametrize("writeback", ("d2h", "pull_lazy"))
@pytest.mark.parametrize("topology", ("g1", "dep16"))
@pytest.mark.parametrize("seed", SEEDS)
def test_the_load_is_move_world_keeps_every_invariant(seed, topology, writeback):
    """M4 on both topologies and both write-backs: every check holds -- a host copy goes only once its request's load
    passed every read-back and a pass of it ran (m4_order), its context pages hold the truth while they are the one
    copy (m4_bytes), a context rank that frees them has said lost or handoff (m4_freed, m4_owner), and once the
    directory heard it nothing stays theirs (m4_dangling) --, continuing requests move what they load, and the hand-off
    gives it to the generation rank."""
    w = World(seed, topology=topology, gen_writeback=writeback, load_is_move=True).run()
    c = w.d.counts
    print(
        f"\n[world {topology} {writeback} m4 {seed}] {w.stats}\n[directory] {dict(sorted(c.items()))}"
    )
    assert (
        w.d.stats()["load_move"]["bytes_now"] == 0
    )  # nothing a context request owns after the drain
    if (
        writeback == "d2h"
    ):  # (pull_lazy's next turns mostly read held chains on their generation ranks: no move)
        missing = [k for k in M4_EXERCISED if not (w.stats.get(k) or c.get(k))]
        assert not missing, f"{topology} {writeback} seed {seed} did not exercise {missing}"
        assert w.d.stats()["load_move"]["bytes_peak"] > 0
        assert w.stats.get("m4_probe_turn2") == 2 and w.stats.get("m4_probe_cancelled") == 1, (
            w.stats
        )  # M4_PROBE_STEP's


@pytest.mark.parametrize("topology", ("g1", "dep16"))
@pytest.mark.parametrize("seed", SEEDS)
def test_the_pull_world_with_the_dirty_byte_budget_moves_at_the_hand_off(seed, topology):
    """Eager pull with M4 and the dirty-byte budget (keep_budget): every check holds while a
    `moved` moves nothing -- the host keeps the prefix (and a keeper stays on its rank) till the hand-off decides with
    the rank it went to --, continuing requests' prefixes move at their hand-offs, nothing ever becomes a context
    request's (load_move bytes 0 at their peak), and the directory's audit holds every book to its requests."""
    w = World(seed, topology=topology, gen_writeback="pull", load_is_move=True)
    w.d.keep_budget = True
    w.run()
    c = w.d.counts
    print(
        f"\n[world {topology} pull m4 budget {seed}] {w.stats}\n[directory] {dict(sorted(c.items()))}"
    )
    assert c.get("kb_moves_deferred") and c.get("moved_segments") and c.get("pull_landed"), c
    assert w.d.stats()["load_move"]["bytes_peak"] == 0 and not c.get("load_move_handed_blocks"), c
    assert not w.d._kb_ctx and all(not b.live for b in w.d._kb.values())


@pytest.mark.parametrize("topology", ("g1", "dep16"))
@pytest.mark.parametrize("seed", SEEDS)
def test_the_eager_pull_world_with_gen_moves_and_load_is_move_keeps_every_invariant(seed, topology):
    """Eager pull (gen_writeback pull: the movers pull every finished chain from generation HBM at once) with the
    directory's gen moves and M4: every check holds -- among the paths, a segment queued for its pull that a next
    turn's gen move gives another request, pulled from the new rank's pages once that request's gen_end named them
    (the directory helper's path) -- and nothing a context request owns or a generation rank holds is left."""
    w = World(seed, topology=topology, gen_writeback="pull", load_is_move=True).run()
    c = w.d.counts
    print(f"\n[world {topology} pull m4 {seed}] {w.stats}\n[directory] {dict(sorted(c.items()))}")
    assert w.d.stats()["load_move"]["bytes_now"] == 0
    exercised = (
        "pull_landed",
        "load_move_handed_blocks",
        "gen_moved_segments",
    )  # pulls, M4 and gen moves
    missing = [k for k in exercised if not c.get(k)] + [
        k for k in ("unsafe_follow_ups", "pull_of_gen_moved_blocks") if not w.stats.get(k)
    ]  # (the latter: the gen-move probe's)
    assert not missing, f"{topology} seed {seed} did not exercise {missing}"
    assert w.stats.get("mover_unsafe_land", 0) == w.stats.get("nic_unsafe", 0) + w.stats.get(
        "nic_err_in_flight", 0
    )
    assert not c.get("pull_queue_unwanted")  # (eager pull wants every queued segment)


def test_a_mismatch_evidence_read_into_the_tasks_own_pages_is_caught_on_every_seed(monkeypatch):
    """The ablation (an earlier same-place re-read put back: Mover.mismatch_evidence reads a mismatching pull's pages
    again into the task's own pages, a NIC read the unsafe-read protocol does not track -- an error with a request of
    it in flight, or one that cannot be stopped, still writes them later): the task's answer gives those grains back
    -- `freed` while the read is in flight, `late_landing` once its late bytes land -- caught on all eight seeds (the
    first pull_lazy arm of the seed that draws it; on main: dep16, then M4 on dep16, then g1). Its exposure was
    tuned with the generation ranks' lost ack off (the pull_lazy default of World's gen_lost_ack): on, seed 5 went
    uncaught (the answers' extra link traffic moves the trajectory). Since the move bridge (a taken chain's old
    pages held until its new copy is readable: fewer pulls of released pages, fewer mismatches) seed 0 draws it only
    in a busier g1 arm (16 sessions), the fifth."""
    real = km.Mover.mismatch_evidence

    def reread_in_place(self, task, sigs, mismatch):
        if task.source and task.source[0] != "victim" and self.gen_source is not None:
            instance, rank, generation, pages = task.source
            try:  # (evidence only, as it was: whatever it raised, the answer went out a mismatch)
                self.gen_source.read(
                    instance,
                    rank,
                    generation,
                    [pages[i] for i in mismatch],
                    [task.pieces[i] for i in mismatch],
                    float(task.header.get("timeout_s") or km.PULL_TIMEOUT_S),
                )
            except Exception:  # noqa: BLE001
                pass
        return real(self, task, sigs, mismatch)

    monkeypatch.setattr(km.Mover, "mismatch_evidence", reread_in_place)
    missed = []
    for seed in SEEDS:
        for arm in (
            dict(topology="dep16"),
            dict(topology="dep16", load_is_move=True),
            dict(topology="g1"),
            dict(topology="g1", load_is_move=True),
            dict(topology="g1", sessions=16),
        ):
            try:
                World(seed, gen_writeback="pull_lazy", **arm).run()
            except Violation as v:
                assert v.check in ("freed", "late_landing"), v
                break
        else:
            missed.append(seed)
    assert not missed, (
        f"a mismatch's re-read into the task's own pages went uncaught on seeds {missed}"
    )


#: The local-tree arm's, on every seed: turns served from their ranks' trees, variants computed and bound under a
#: pool resume point, and LOCAL_PROBE_STEP's five turns, its last one's tree holding variants under its bind.
LOCAL_EXERCISED = (
    "local_reuse_turns",
    "local_variant_blocks",
    "local_variants_bound",
    "local_probe_turn6",
    "local_probe_variants_bound",
    "loads",
    "handoffs",
    "gen_done",
    "ctx_tokens_tree",
)
#: (pull_lazy is not one: its held chains stay on their ranks and are voided by its NIC faults now and then, so the
#: probe's chain is seldom the host's turn after turn; the eager pull is the eager-pull arm's)
LOCAL_ARMS = {"d2h": {}, "m4": {"load_is_move": True}}
#: What catches a tree's variant made the one copy: the context pages M4 moved (m4_bytes), the generation pages a
#: hand-off gave it to (gen_bytes), a land pull of them (pull_bad), a next turn's read-back of them (load) -- and,
#: first, the hand-off's own `used` naming blocks its tree served (local).
LOCAL_CAUGHT_BY = ("local", "m4_bytes", "gen_bytes", "pull_bad", "load")


@pytest.mark.parametrize("arm", sorted(LOCAL_ARMS))
@pytest.mark.parametrize("seed", SEEDS)
def test_the_local_tree_world_keeps_every_invariant(seed, arm):
    """The local-tree path: context ranks serve prefixes from their own reuse trees, binding [first, end) below a
    deeper pool resume point, and recompute blocks the pool owns as bitwise variants; the directory moves and hands
    over only what a load wrote (`used`), so every check holds -- gen_bytes, m4_bytes, pull_bad among them -- with the
    incident's precondition met on every seed (LOCAL_EXERCISED)."""
    w = World(seed, local_tree=True, **LOCAL_ARMS[arm]).run()
    print(
        f"\n[world g1 local-tree {arm} {seed}] {w.stats}\n[directory] {dict(sorted(w.d.counts.items()))}"
    )
    missing = [k for k in LOCAL_EXERCISED if not w.stats.get(k)]
    assert not missing, f"local-tree {arm} seed {seed} did not exercise {missing}"


def test_a_ledger_that_counts_window_pages_as_prompt_tokens_is_caught_on_every_seed(monkeypatch):
    """The prompt-token ledger's check has teeth: a source split that also counts each load's window pages (no
    prompt tokens of their own: the resumed end's snapshot) as pool tokens fails `token_ledger` on all eight seeds."""

    def every_page(self, loaded, answer):
        return [(bound.block, "host_local") for _group, _page, bound in loaded]

    monkeypatch.setattr(kc.CtxPool, "_pool_kinds", every_page)
    missed = []
    for seed in SEEDS:
        try:
            World(seed).run()
            missed.append(seed)
        except Violation as v:
            assert v.check == "token_ledger", v
    assert not missed, f"window pages counted as prompt tokens went uncaught on seeds {missed}"


@pytest.mark.parametrize("arm", sorted(LOCAL_ARMS))
def test_a_context_rank_that_names_its_whole_bind_used_is_caught_on_every_seed(monkeypatch, arm):
    """The ablation: `used` names the whole bind, [0, end) -- what the directory assumed before it had `used` (when
    `moved` and the hand-off moved every segment of the grant). A rank's tree variant below `first` becomes the one
    copy under another writer's signatures, caught on all eight seeds."""
    monkeypatch.setattr(kc, "block_runs", lambda blocks: ((0, max(blocks, default=-1) + 1),))
    missed = []
    for seed in SEEDS:
        try:
            World(seed, local_tree=True, **LOCAL_ARMS[arm]).run()
            missed.append(seed)
        except Violation as v:
            assert v.check in LOCAL_CAUGHT_BY, v
    assert not missed, f"local-tree {arm}: a whole bind named used went uncaught on seeds {missed}"


def test_the_load_is_move_world_frees_moved_pages_on_every_path():
    """Over the eight G1 seeds: each page-freeing path (a cancel fault's four, the M4 arm taking each
    twice a seed on requests owning what they moved) freed a request whose pages were the one copy of what it moved,
    and the directory voided what it held -- the lost blocks counted by cause; none of it is ever served stale (the
    world's bytes checks); and pull_lazy's arm moves too, over its seeds."""
    freed: Dict[str, int] = {}
    lost: Dict[str, int] = {}
    for seed in SEEDS:
        w = World(seed, load_is_move=True).run()
        for path in CANCEL_PATHS:
            freed[path] = freed.get(path, 0) + w.stats.get(f"m4_freed_{path}", 0)
        for k, v in w.d.counts.items():
            if k.startswith("load_move_lost_blocks_"):
                lost[k] = lost.get(k, 0) + v
    assert all(freed.values()), freed
    assert {
        "load_move_lost_blocks_" + ("freed" if p == "error" else p) for p in CANCEL_PATHS
    } <= set(lost), lost
    lazy = sum(
        World(seed, gen_writeback="pull_lazy", load_is_move=True).run().stats.get("load_moves", 0)
        for seed in SEEDS
    )
    assert lazy > 0, "pull_lazy's arm never moved over its eight seeds"


@pytest.mark.parametrize("seed", SEEDS)
def test_with_a_short_bind_wait_the_world_keeps_every_invariant(seed):
    """The same world with a context rank's bind waiting only 0.3 s for landing segments: more loads give up on a
    landing and run again with a fresh lookup."""
    w = World(seed, bind_wait_s=0.3).run()
    assert all(w.stats.get(k) for k in ("loads", "handoffs", "gen_done", "pulls_read")), w.stats


def test_a_generation_rank_whose_hello_drops_its_numa_is_caught(tmp_path, monkeypatch):
    """The generation ranks' hellos without their GPUs' NUMA nodes: the directory refuses such a hello (the world's
    client asserts its hello answered ok), or places their pre-copies on node 0 -- where half of the ranks' GPUs are
    not (the numa check). Either way it fails."""
    monkeypatch.setenv(TRACE_DIR_ENV, str(tmp_path))  # the failing world's trace
    with pytest.raises(AssertionError) as info:
        World(0, gen_hello_numa=False).run()
    v = info.value
    if isinstance(v, Violation):
        assert v.check == "numa", v
    else:  # the hello's answer: refused, saying why
        assert f"'status': '{kp.REFUSED}'" in str(v) and "numa" in str(v).lower(), v


def test_a_generation_hello_that_ignores_the_export_s_forwarding_gpus_is_caught(
    tmp_path, monkeypatch
):
    """A generation rank naming its node by the order of the GPUs alone (the even spread, not its export's forwarding
    GPUs): on the DEP16 machines whose GPUs are 0, 2 and 1, 3 by node, GPUs 1 and 2 name the other node (numa)."""
    monkeypatch.setenv(TRACE_DIR_ENV, str(tmp_path))  # the failing world's trace
    monkeypatch.setattr(
        gs, "slot_numa", lambda export, slot, slots: int(slot) * len(export["numa"]) // int(slots)
    )
    with pytest.raises(Violation, match=r"^\[numa\]"):
        World(0, topology="dep16").run()


def test_a_failing_world_leaves_a_trace_its_directory_replays_through(tmp_path, monkeypatch):
    """A world that fails (absent answers, I5, ablated: caught by the answer oracle) writes every input of its
    directory with the digest of each answer; `replay` drives them through a fresh directory, every answer again."""
    monkeypatch.setenv(TRACE_DIR_ENV, str(tmp_path))
    with pytest.raises(Violation) as info:
        World(0, ablate={"I5"}).run()
    v = info.value
    assert v.check == "answer" and os.path.dirname(v.trace) == str(tmp_path) and v.trace in str(v)
    d, n = replay(v.trace)  # raises at the first answer that differs from the recorded one
    assert n > 10 and d.reqs


@pytest.mark.parametrize("seed", (0, 1, 2))
def test_a_generation_rank_that_frees_early_is_caught_by_the_lease_check_and_then_by_the_pad_check(
    seed, monkeypatch
):
    """A generation rank that frees an ended request's pages while the pool still holds them (its gen_end named
    them readable; pre-copies and pulls may still read them; the next owner writes over them at once): the lease
    check catches it at the first such free; with that check off, the pulls that read the overwritten pages fail
    their check in the landing pad (xxh3 against the writer) and nothing of them reaches a KV page -- no load check
    fails."""
    real = gs.GenPool.release_ready

    def release_ready(self):
        out = real(self)
        with (
            self._lock
        ):  # the rank frees what the pool still holds: before the pool lets the pages go
            return out + [st.request for st in self._held.values() if st.request not in out]

    monkeypatch.setattr(gs.GenPool, "release_ready", release_ready)
    with pytest.raises(Violation, match=r"^\[release\]"):
        World(seed).run()
    w = World(seed)
    w.lease_check = False
    try:
        w.run()
    except Violation as v:
        assert v.check not in ("load", "bytes", "finite"), (
            v
        )  # whatever else breaks, no wrong byte was used
    assert w.stats.get("early_freed_pages") and w.stats.get("pulls_read_bad"), w.stats


def test_a_mover_that_scans_bf16_as_e4m3_is_caught():
    """The mover's layout with the window group's BF16 region declared e4m3: its scans find NaNs in finite BF16 bytes
    (0x7F / 0xFF halves) and refuse the windows -- the world's own count by the true widths catches the first one."""
    wrong = PoolLayout(
        TPB,
        tuple(
            GroupSpec(
                g.group_id, g.window, tuple(RegionSpec(r.size, r.stride, "e4m3") for r in g.regions)
            )
            if g.window is not None
            else g
            for g in small_layout().groups
        ),
    ).check()
    real = km.Mover

    def mover(arena, layout, **kw):
        return real(arena, wrong, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(km, "Mover", mover)
        with pytest.raises(Violation, match=r"^\[scan\]"):
            World(0).run()


def test_a_context_rank_that_saves_another_page_than_its_block_is_caught():
    """The copy-on-save's page table mixed up for window saves (each window page of a pass saved from the page of the
    next one, the last from the first's): the host then owns snapshot bytes that are not the blocks', signed as they
    are -- the bytes check catches them. (Full-attention blocks so mixed never land: the generation rank's pre-copy
    of the true bytes fails its landing check against such a signature.)"""
    real = kc.CtxPool.snapshot

    def snapshot(self, saves, **kw):
        mixed = []
        for entry in saves:
            fa = [p for p in entry.pages if p.layer_group_id == WIN]
            slots = [p.page_index for p in fa]
            pages = dict(zip(map(id, fa), slots[1:] + slots[:1]))
            mixed.append(
                SimpleNamespace(
                    request_id=entry.request_id,
                    pages=[
                        SimpleNamespace(
                            block_hash=p.block_hash,
                            layer_group_id=p.layer_group_id,
                            page_index=pages.get(id(p), p.page_index),
                        )
                        for p in entry.pages
                    ],
                )
            )
        return real(self, mixed, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(kc.CtxPool, "snapshot", snapshot)
        with pytest.raises(Violation, match=r"^\[(bytes|load)\] .*window"):
            World(0).run()


def test_a_signing_ring_range_reused_before_the_mover_read_it_is_caught():
    """The copy-on-save's staging -- the signing ring -- given back when the sign task is posted instead of when the
    mover answered: the next pass copies into the range while the mover still has to read it -- the copy check
    catches the mover's read of bytes a queued copy writes."""
    real_done = kc.CtxPool._sign_done
    early = set()

    def posted(self, task):
        if task.ring:  # back at once: no event says the mover read it
            real_done(self, task, True)
            early.add(id(task))

    def done(self, task, ok):
        if id(task) not in early:
            real_done(self, task, ok)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(kc.CtxPool, "_sign_posted", posted)
        mp.setattr(kc.CtxPool, "_sign_done", done)
        with pytest.raises(Violation, match=r"^\[copy\]"):
            World(0).run()


#: Why an ablation this world does not catch on every seed is expected to pass some (the default: more exposure).
NOT_EVERY_SEED = {
    "I31": "the pull_lazy arm's destinations are roomy (every mover pulls): chains seldom half land; the "
    "directory world's tight world catches it on every seed",
    "I37": "no device arena here (the device arena's data side is not wired into this world yet): the directory "
    "world's device world catches it on every seed",
    "I40": "few allocations here choose among arenas (a context machine's one NUMA node, pre-copies on "
    "their GPU's): the directory world's LRU world catches it on every seed",
    "I41": "the d2h arms pull nothing: the directory world's LRU world catches it on every seed",
    "I51": "an end and the one it continued seldom complete on one landing here, and this world has no "
    "check of its own for it: the directory world's chase world catches it on every seed",
    "I52": "no prefill here outlasts the write deadline: the directory world's long-prefill world "
    "catches it on every seed",
    "I53": "this world has no check of its own for a lost successor's predecessor: the directory "
    "world's recover world catches it on every seed",
    "I54": "no device arena here: the unit test and the device arm's cancel-during-read-back cases "
    "catch it",
    "I56": "this world has no check of its own for a context rank's write that found no room: the "
    "directory world's ctxroom catches it on every seed",
}


def test_a_gen_rank_that_reports_a_drain_it_did_not_confirm_is_caught_on_every_seed():
    """The earlier failure path (`gen_unconfirmed_drain`: the drain claimed, the stream not run):
    GEN_UNDRAINED_STEP's failed batch, whose drain could make no event, is reported drained while its piece is still
    queued on the rank's stream -- the drain check catches it on all eight seeds (with a real copy_sync the world is
    clean: the g1 / dep16 tests)."""
    missed = []
    for seed in SEEDS:
        try:
            World(seed, ablate={"gen_unconfirmed_drain"}).run()
            missed.append(seed)
        except Violation as v:
            assert v.check == "drain", v
    assert not missed, f"a drain reported unconfirmed went uncaught on seeds {missed}"


def test_a_gen_rank_whose_copy_path_breaks_frees_no_page_an_open_gen_read_still_reads_on_every_seed():
    """The directory worker's release audit: `gen_break_frees_named` -- the copy-path breaker freeing a held
    request whose pages its first gen_end named, at once -- is caught by the `gen_read` check on all eight seeds
    (BREAK_PROBE_STEP's client reads such a chain from its rank as that rank breaks); with the fix the request waits
    for the directory's release rows (the g1 / dep16 tests run it clean)."""
    missed = []
    for seed in SEEDS:
        try:
            w = World(seed, ablate={"gen_break_frees_named"})
            w.run()
            missed.append((seed, w.stats.get("break_probe_breaks", 0)))
        except Violation as v:
            assert v.check == "gen_read", v
    assert not missed, f"a breaker freeing named pages went uncaught on seeds {missed}"


def test_a_rank_freeing_a_given_up_request_before_the_directory_answered_its_lost_is_caught_on_every_seed():
    """`gen_lost_frees_before_ack` -- a request the rank gave up freed at its end, the directory's answer to its
    `lost` not come (as without LOST_ACK_ENV) -- is caught by the `release` check on all eight seeds: the given-up
    client, handed to the rank that broke, its `lost` slowed (BREAK_PROBE_GIVEN_UP_DECODE); with the ack its pages
    wait for the answer (the g1 test's lost_ack_hit)."""
    missed = []
    for seed in SEEDS:
        try:
            w = World(seed, ablate={"gen_lost_frees_before_ack"})
            w.run()
            missed.append((seed, w.stats.get("break_probe_given_up_handoffs", 0)))
        except Violation as v:
            assert v.check == "release", v
    assert not missed, (
        f"a given-up request freed before the directory's answer went uncaught on seeds {missed}"
    )


@pytest.mark.parametrize(
    "inv",
    [
        pytest.param(
            i,
            marks=()
            if i in CAUGHT_EVERY_SEED
            else pytest.mark.xfail(
                strict=False,
                reason=NOT_EVERY_SEED.get(i, "not caught on every seed yet: more exposure"),
            ),
        )
        for i in kd.INVARIANTS
    ],
)
def test_with_one_invariant_ablated_the_world_fails_on_every_seed(inv):
    """Each invariant ablated in the directory (directory.INVARIANTS): the world catches it on all eight seeds --
    pull_lazy's (LAZY_INVARIANTS) in the pull_lazy arm, I60 (LOCAL_INVARIANTS) in the local-tree arm."""
    missed = []
    for seed in SEEDS:
        try:
            World(
                seed,
                ablate={inv},
                **(
                    {"gen_writeback": "pull_lazy"}
                    if inv in LAZY_INVARIANTS + ("I31",) + KEEPER_INVARIANTS
                    else {}
                ),
                **({"load_is_move": True} if inv in M4_INVARIANTS + KEEPER_INVARIANTS else {}),
                **({"topology": "dep16"} if inv in KEEPER_INVARIANTS else {}),
                **({"local_tree": True} if inv in LOCAL_INVARIANTS else {}),
            ).run()
            missed.append(seed)
        except Violation:
            pass
    assert not missed, f"{inv} ablated, the world passed seeds {missed}"


# ---------------------------------------------------------------------------------------------------------------
# the rollback arm (mainline's rewind tail: a resume inside a deeper end's tail)

#: What the rollback arm exercises on every seed (the world's counters): rewrites of a registered end at the tail's
#: edge and past it (ROLLBACK_PLAN), resumes inside a deeper end's tail whose loads were the truth, and a lookup one
#: block past an end's tail (the off-by-one's case: by construction).
ROLLBACK_EXERCISED = (
    "rollback_planned_rewrites",
    "rollback_binds",
    "rollback_loads",
    "rollback_answers",
    "rollback_edge_lookups",
    "short_turns",
    "short_tail_registered",
    "loads",
    "handoffs",
    "gen_done",
)


def rollback_world(seed: int, **kw) -> "World":
    w = World(seed, tail=ROLLBACK_TAIL, **kw).run()
    print(
        f"\n[world rollback {seed} {kw}] {w.stats}\n[directory] {dict(sorted(w.d.counts.items()))}"
    )
    missing = [k for k in ROLLBACK_EXERCISED if not w.stats.get(k)]
    assert not missing, f"seed {seed} {kw} did not exercise {missing}: {w.stats}"
    # the context ranks' stats line counts each bind inside a tail; the directory took them as such
    assert 0 < w.stats.get("ctx_rollback_resumes", 0) <= w.stats["rollback_binds"], w.stats
    assert w.d.counts.get("rollback_binds", 0) > 0 and w.d.counts.get("rollback_lookups", 0) > 0, (
        w.d.counts
    )
    # turns shorter than the tail past their resume point register their ends with their own tails: none given up
    assert w.stats.get("ctx_short_tail_ends", 0) == 0 == w.d.counts.get("short_tail_ends", 0), (
        w.stats,
        w.d.counts,
    )
    assert 0 < w.stats.get("short_tail_registered", 0) <= w.stats.get("ctx_short_tail_noted", 0), (
        w.stats
    )
    return w


@pytest.mark.parametrize("topology", ("g1", "dep16"))
@pytest.mark.parametrize("seed", SEEDS)
def test_the_rollback_world_keeps_every_invariant(seed, topology):
    """Sessions that rewrite the last blocks of their prompts (up to two past the tail): every check holds, every
    lookup resumes where the answer oracle -- the tables, walked with the tail -- says (a point inside a live deeper
    end's tail; an exact end otherwise), every load inside a deeper end's tail is the truth (that end's window pages
    the point reads, in its snapshot's order), and that deeper end stays (no supersede: the chain leaves its path)."""
    rollback_world(seed, topology=topology)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_rollback_world_with_load_is_move_moves_only_at_exact_ends(seed):
    """M4 with the rollback traffic: a bind inside a deeper end's tail reads that end's segments and moves none of
    them (rollback_move, at every such bind), while binds at exact ends still move theirs."""
    w = rollback_world(seed, load_is_move=True)
    assert w.d.counts.get("bind_moves", 0) > 0, (
        w.d.counts
    )  # (and none of them at a bind inside a tail)


def rollback_fails_on_every_seed(tmp_path, monkeypatch, **kw) -> Dict[int, str]:
    """{seed: the check that caught it} over the eight seeds of the rollback arm; a seed it passes fails the test."""
    monkeypatch.setenv(
        TRACE_DIR_ENV, str(tmp_path)
    )  # a failing world's trace: removed below (/tmp is memory)
    caught, missed = {}, []
    for seed in SEEDS:
        try:
            World(seed, tail=ROLLBACK_TAIL, **kw).run()
            missed.append(seed)
        except Violation as exc:
            caught[seed] = exc.check
            if getattr(exc, "trace", None) and os.path.exists(exc.trace):
                os.remove(exc.trace)
    assert not missed, f"the rollback world passed seeds {missed}"
    return caught


def test_without_the_rewind_tail_the_rollback_world_fails_on_every_seed(tmp_path, monkeypatch):
    """The ablation TRTLLM_KV_POOL_REWIND_TAIL=0 (exact ends only): a rewrite inside a live end's tail resumes at an
    end further back -- the answer oracle catches it on every seed."""
    monkeypatch.setenv(REWIND_TAIL_ENV, "0")
    caught = rollback_fails_on_every_seed(tmp_path, monkeypatch)
    assert set(caught.values()) == {"answer"}, caught


def test_with_the_tail_s_range_one_block_too_deep_the_rollback_world_fails_on_every_seed(
    tmp_path, monkeypatch
):
    """An off-by-one in the points a snapshot covers (the directory's Directory._tail_holds taking end - tail - 1 as
    well): the rewrite one block past the tail's edge resumes in an end whose snapshot lacks the bottom block of that
    point's window -- caught on every seed (the answer oracle first; the load would find the block not in the bind)."""
    monkeypatch.setattr(
        kd.Directory,
        "_tail_holds",
        staticmethod(lambda end, point, tail: end - tail - 1 <= point <= end),
    )
    caught = rollback_fails_on_every_seed(tmp_path, monkeypatch)
    assert set(caught.values()) <= {"answer", "rollback"}, caught


def test_with_the_window_pages_taken_one_block_off_the_rollback_world_fails_on_every_seed(
    tmp_path, monkeypatch
):
    """An off-by-one in the window pages a resume takes out of the deeper end's snapshot (the end block the answer
    names one short: the snapshot's order shifted by a block, so every window page loaded is its neighbour's) --
    the read-back passes (each page is the one granted), the truth does not (`load`); an end close enough to the
    chain's start that the shift changes its snapshot's length is refused by the loader's length check instead, and
    this world, asking again, gets the same answer (`stuck`): caught on every seed."""
    real = kc.LookupAnswer.end_unit

    def end_unit(self, point):
        unit, unit_end, tail = real(self, point)
        return unit, (unit_end - 1 if unit is not None else unit_end), tail

    monkeypatch.setattr(kc.LookupAnswer, "end_unit", end_unit)
    caught = rollback_fails_on_every_seed(tmp_path, monkeypatch)
    assert set(caught.values()) <= {"load", "stuck"} and "load" in caught.values(), caught


def test_with_every_end_s_tail_forced_back_to_the_full_tail_the_rollback_world_fails_on_every_seed(
    tmp_path, monkeypatch
):
    """The ablation of the per-end tail (ctx_side.end_tail returning the connector's whole tail, as before): a short
    turn's snapshot asks for tail blocks it never held, so its window is given up -- no end, its blocks lost -- and
    the world catches it at the hand-off (`short_tail`) on every seed (ROLLBACK_SHORT_RUN's turns)."""
    monkeypatch.setattr(kc, "end_tail", lambda tail, end_block, computed_from: tail)
    caught = rollback_fails_on_every_seed(tmp_path, monkeypatch)
    assert set(caught.values()) == {"short_tail"}, caught


#: The rollback arm with the local trees: what it exercises on every seed -- binds at a point inside a
#: deeper end's tail with blocks below `first` from the rank's own tree among them. Not the edge lookup: a turn its
#: tree served computes fewer blocks, so its end's own tail is shorter and ROLLBACK_PLAN's rewrite one past the edge
#: falls elsewhere on some seeds (the edge's off-by-one is caught without the trees, on every seed).
LOCAL_ROLLBACK_EXERCISED = tuple(k for k in ROLLBACK_EXERCISED if k != "rollback_edge_lookups") + (
    "local_rollback_binds",
    "local_variants_bound",
    "local_probe_turn6",
)


@pytest.mark.parametrize("m4", (False, True))
@pytest.mark.parametrize("seed", SEEDS)
def test_the_rollback_world_with_local_trees_keeps_every_invariant(seed, m4):
    """Rollback decides where a turn resumes from the pool's answer while its rank may hold its own, bitwise other
    bytes below it (the local tree, Truth.variant for its recomputes): every check holds, binds inside a deeper end's
    tail take blocks below `first` from the tree on every seed, and none of them moves anything (rollback_move)."""
    w = World(seed, tail=ROLLBACK_TAIL, local_tree=True, load_is_move=m4).run()
    print(f"\n[world rollback+local {seed} m4={m4}] {w.stats}")
    missing = [k for k in LOCAL_ROLLBACK_EXERCISED if not w.stats.get(k)]
    assert not missing, f"seed {seed} m4={m4} did not exercise {missing}"
    assert 0 < w.stats.get("ctx_rollback_resumes", 0) <= w.stats["rollback_binds"], w.stats


#: The ablations the rollback world with the local trees catches on all eight seeds: I60's (a resume's tree variant
#: moved: gen_bytes) and the rewind tail off (exact ends only: answer). The rollback arm's other three stay its own
#: (caught there without the trees on every seed): the tail one block too deep needs the edge lookup the trees move off
#: some seeds, and with the trees a turn may serve the point's window -- or a whole short turn -- itself, so the window
#: pages one block off and the full-tail forcing went uncaught on one seed each (5 and 4).
ROLLBACK_ABLATIONS = {"no_tail": lambda mp: mp.setenv(REWIND_TAIL_ENV, "0"), "I60": None}


@pytest.mark.parametrize("ablation", sorted(ROLLBACK_ABLATIONS))
def test_with_the_local_trees_each_rollback_ablation_is_still_caught_on_every_seed(
    tmp_path, monkeypatch, ablation
):
    """The rewind tail off, and I60 ablated, in the rollback world with the local trees: caught on all eight seeds
    (ROLLBACK_ABLATIONS)."""
    if ROLLBACK_ABLATIONS[ablation] is not None:
        ROLLBACK_ABLATIONS[ablation](monkeypatch)
    caught = rollback_fails_on_every_seed(
        tmp_path, monkeypatch, local_tree=True, **({"ablate": {"I60"}} if ablation == "I60" else {})
    )
    print(f"\n[rollback+local ablated {ablation}] {caught}")


PARTIAL_ARMS = {
    "d2h": {},
    "m4": {"load_is_move": True},
    "pull_lazy": {"gen_writeback": "pull_lazy"},
    "pull_lazy_window": {"gen_writeback": "pull_lazy", "release_window": True},
    "local_m4": {"load_is_move": True, "local_tree": True},
}


def _partial_counts(gens) -> dict:
    out = {
        k: sum(g.pool.counts.get(k, 0) for g in gens)
        for k in (
            "partial_release_calls",
            "partial_release_pages",
            "partial_release_errors",
            "partial_release_unsupported",
        )
    }
    out["window_pages"] = sum(sum(g.pool._window_released.values()) for g in gens)
    return out


@pytest.mark.parametrize("arm", sorted(PARTIAL_ARMS))
@pytest.mark.parametrize("seed", SEEDS)
def test_the_partial_release_world_keeps_every_invariant(seed, arm):
    """release_block_pages as the C++ manager has it: every check holds, partial releases ran on
    every seed and never failed, and with release_window the window groups went back at holds."""
    w = World(seed, partial_release=True, **PARTIAL_ARMS[arm])
    gens = list(w.gen)
    w.run()
    got = _partial_counts(gens)
    print(f"\n[world partial {arm} {seed}] {got}")
    assert got["partial_release_calls"] > 0 and not got["partial_release_errors"], got
    assert not got["partial_release_unsupported"], got
    assert bool(got["window_pages"]) == bool(PARTIAL_ARMS[arm].get("release_window")), got


@pytest.mark.parametrize("arm", ("d2h", "pull_lazy_window"))
def test_a_partial_release_one_block_past_its_range_is_caught_on_every_seed(monkeypatch, arm):
    """The ablation (a suspected off-by-one in the partial release): release_block_pages gives back one
    block more than it was asked for -- a page the directory still needs from that rank, or another pull's still to
    read -- caught on all eight seeds."""
    import gen_fakes

    real = gen_fakes.ReleasingKvCache.release_block_pages

    def one_past(self, group, begin, end):
        return real(self, group, begin, min(int(end) + 1, len(self.pages[group])))

    monkeypatch.setattr(gen_fakes.ReleasingKvCache, "release_block_pages", one_past)
    missed = []
    for seed in SEEDS:
        try:
            World(seed, partial_release=True, **PARTIAL_ARMS[arm]).run()
            missed.append(seed)
        except Violation:
            pass
    assert not missed, (
        f"partial release {arm}: one block past the range went uncaught on seeds {missed}"
    )


TAIL_ARMS = {
    "d2h": {},
    "m4": {"load_is_move": True},
    "pull_lazy": {"gen_writeback": "pull_lazy"},
    "local_m4": {"load_is_move": True, "local_tree": True},
}


@pytest.mark.parametrize("arm", sorted(TAIL_ARMS))
@pytest.mark.parametrize("seed", SEEDS)
def test_the_partial_tail_world_keeps_every_invariant(seed, arm):
    """Prompts that are not whole blocks, and decode steps that write their KV after them (as every real request does):
    every check holds, and the decode wrote on every seed."""
    w = World(seed, partial_tail=True, **TAIL_ARMS[arm]).run()
    print(f"\n[world partial-tail {arm} {seed}] {w.stats}")
    assert w.stats.get("decode_writes", 0) > 0 and w.stats.get("handoffs", 0) > 0, w.stats


@pytest.mark.parametrize("arm", ("d2h", "pull_lazy"))
def test_a_decode_writing_into_the_prompt_s_last_full_block_is_caught_on_every_seed(
    monkeypatch, arm
):
    """The ablation: the decode's KV one block early -- into the prompt's last full block, a page the pool holds as
    that block's copy (an off-by-one between the prompt's tokens and its blocks) -- caught on all eight seeds."""
    monkeypatch.setattr(World, "_decode_block", lambda self, t: t.n - 1)
    caught, missed = {}, []
    for seed in SEEDS:
        try:
            World(seed, partial_tail=True, **TAIL_ARMS[arm]).run()
            missed.append(seed)
        except Violation as v:
            caught[seed] = v.check
    print(f"\n[partial-tail ablated {arm}] {caught}")
    assert not missed, (
        f"partial tail {arm}: a decode into the last full block went uncaught on seeds {missed}"
    )


EARLY_ARMS = {
    "d2h": {},
    "m4": {"load_is_move": True},
    "local_m4": {"load_is_move": True, "local_tree": True},
}


@pytest.mark.parametrize("arm", sorted(EARLY_ARMS))
@pytest.mark.parametrize("seed", SEEDS)
def test_the_landed_after_h2d_world_keeps_every_invariant(seed, arm):
    """The load path landed after the H2D (the module doc: what this world cannot reach): every check holds,
    poison among them, and every seed's loads landed early and called the worker's callbacks."""
    w = World(seed, landed_early=True, **EARLY_ARMS[arm])
    ctx = list(w.ctx)
    w.run()
    got = {
        k: sum(c.pool.counts.get(k, 0) for c in ctx)
        for k in (
            "landed_early",
            "bad_verdicts",
            "good_verdicts",
            "guard_poisoned_signs",
            "guard_published_before_verdict",
        )
    }
    print(f"\n[world landed-early {arm} {seed}] {got} {w.stats}")
    assert got["landed_early"] > 0 and w.stats.get("landed_early", 0) == got["landed_early"], (
        got,
        w.stats,
    )
    assert got["guard_poisoned_signs"] == 0 == got["guard_published_before_verdict"], (
        got
    )  # (hard zeros)
    assert w.stats.get("readback_marks", 0) > 0, w.stats


#: The pool arms' write-back -- eager pull with M4 -- with the paths of the arms above: the local trees, partial
#: releases with window release at holds (the generation pool's groups: its post-hold path, as real ranks run it),
#: all three together, and the rollback traffic with the trees.
EAGER_ARMS = {
    "local": dict(local_tree=True),
    "partial_window": dict(partial_release=True, release_window=True),
    "multi3": dict(local_tree=True, partial_release=True, release_window=True),
    "rollback_local": dict(local_tree=True, tail=ROLLBACK_TAIL),
}


def eager_world(seed: int, arm: str, **kw) -> "World":
    return World(seed, gen_writeback="pull", load_is_move=True, **EAGER_ARMS[arm], **kw)


@pytest.mark.parametrize("arm", sorted(EAGER_ARMS))
@pytest.mark.parametrize("seed", SEEDS)
def test_the_eager_pull_world_with_multi3_s_paths_keeps_every_invariant(seed, arm):
    """Eager pull with M4 and each of the local trees, partial releases with window release at holds, both, and the
    rollback traffic with the trees: every check holds, and each path ran on every seed."""
    w = eager_world(seed, arm)
    gens = list(w.gen)
    w.run()
    got = _partial_counts(gens)
    print(f"\n[world eager {arm} {seed}] {got} {w.stats}")
    if EAGER_ARMS[arm].get("local_tree"):
        missing = [
            k
            for k in ("local_reuse_turns", "local_variants_bound", "local_probe_turn6")
            if not w.stats.get(k)
        ]
        assert not missing, f"eager {arm} seed {seed} did not exercise {missing}"
    if EAGER_ARMS[arm].get("partial_release"):
        assert got["partial_release_calls"] > 0 and not got["partial_release_errors"], got
        assert got["window_pages"] > 0, got
    if EAGER_ARMS[arm].get("tail"):
        assert w.stats.get("local_rollback_binds", 0) > 0, w.stats
    assert w.d.counts.get("pull_landed", 0) > 0, w.d.counts


def eager_caught_on_every_seed(arm: str, **kw) -> Dict[int, str]:
    caught, missed = {}, []
    for seed in SEEDS:
        try:
            eager_world(seed, arm, **kw).run()
            missed.append(seed)
        except Violation as v:
            caught[seed] = v.check
    assert not missed, f"eager {arm} {kw}: passed seeds {missed}"
    return caught


def test_in_the_eager_pull_world_i60_ablated_is_caught_on_every_seed():
    """I60 ablated (a move takes every segment its grant marked) with the local trees, in the eager write-back."""
    print(f"\n[eager ablated I60] {eager_caught_on_every_seed('local', ablate={'I60'})}")


def test_in_the_eager_pull_world_a_partial_release_one_block_past_its_range_is_caught_on_every_seed(
    monkeypatch,
):
    import gen_fakes

    real = gen_fakes.ReleasingKvCache.release_block_pages
    monkeypatch.setattr(
        gen_fakes.ReleasingKvCache,
        "release_block_pages",
        lambda self, group, begin, end: real(
            self, group, begin, min(int(end) + 1, len(self.pages[group]))
        ),
    )
    print(f"\n[eager ablated release+1] {eager_caught_on_every_seed('partial_window')}")


def test_in_the_eager_pull_world_without_the_rewind_tail_the_rollback_traffic_is_caught_on_every_seed(
    monkeypatch,
):
    monkeypatch.setenv(REWIND_TAIL_ENV, "0")
    print(f"\n[eager ablated rewind tail] {eager_caught_on_every_seed('rollback_local')}")


@pytest.mark.parametrize("writeback", ("pull", "pull_lazy"))
@pytest.mark.parametrize("topology", ("g1", "dep16"))
@pytest.mark.parametrize("seed", SEEDS)
def test_with_pull_source_rule_never_no_land_pull_lands_on_its_source_machine(
    seed, topology, writeback
):
    """The directory with pull_source_rule never (a run's 188 unexplained bad pages were all NIC loopback pulls):
    every check holds -- `loopback` among them: no land pull on its source rank's own machine -- and pulls landed."""
    w = World(
        seed,
        topology=topology,
        gen_writeback=writeback,
        load_is_move=writeback == "pull",
        pull_source_rule="never",
    ).run()
    print(f"\n[world never {topology} {writeback} {seed}] {w.stats}")
    assert w.stats.get("land_pulls_remote", 0) > 0 and not w.stats.get("land_pulls_loopback"), (
        w.stats
    )


def test_under_the_room_rule_land_pulls_do_land_on_their_source_machine():
    """The `loopback` check is not vacuous: under the directory's default (room) the same worlds land pulls on their
    source rank's own machine (its last resort)."""
    loopback = {}
    for seed in SEEDS:
        for topology in ("g1", "dep16"):
            w = World(seed, topology=topology, gen_writeback="pull_lazy").run()
            loopback[(seed, topology)] = w.stats.get("land_pulls_loopback", 0)
    print(f"\n[room loopback] {loopback}")
    assert sum(loopback.values()) > 0, loopback
