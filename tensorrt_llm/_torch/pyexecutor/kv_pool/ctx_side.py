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
"""The context rank's side of the unified KV pool.

`CtxPool` is one object per context rank between the Mooncake store connector's mainline hooks (scheduler.py and
worker.py call it only with TRTLLM_KV_POOL != off), the directory (through `DirectoryLink`, the one adapter to the
directory client; the messages are protocol.FIELDS, their meaning directory.py's), this machine's mover
(`mover.MoverLink`) and the copy engine (`remote.BatchCopier`). A request is keyed here by the connector's request id
and at the directory by the disaggregated request id, a string (`rid` on the wire).

A request, stage by stage (spec 2.6):
1. Lookup-ahead. The first time the connector sees a request (the V2 scheduler's gate, an estimate, a reservation)
   `lookup_ahead` queues one `lookup` with the prompt's chain (16 B per full block, from block 0) and `max_end`, the
   deepest end the request may resume at, and the connector's rewind tail (`set_rewind_tail`); the lookup thread
   sends it and caches the answer: `fa` (leading blocks with an owner), `resume` (the deepest end unit whose prefix
   and window are registered -- or the point where the chain leaves the tables, inside the rewind tail of a deeper
   end that shares it up to there: `unit`, whose window snapshot holds that point's window), `ready` (the deepest one
   loadable now), `wait_s`. The directory refreshes ages and takes no read count. An unanswered lookup (the client's
   "unknown") or "wait" leaves the request pending and is asked again: never "absent" (I5); "gone" and "refused"
   are the directory's definitive "nothing for this request id".
2. Admission. The V2 scheduler leaves a first chunk whose answer is not in out of the pass (`pending`: a bounded,
   counted wait, then one round later); the executor thread only reads the cached answer (`pool_resume`: which end
   unit to resume at) and queues the bind (I9: it never calls the directory itself, it only fills queues). Every
   request binds: a load's bind (`bind`, hit = the end it resumes at) or, without a load, a bind with hit 0 at its
   first listing (`note_unit`); each bind carries the request's max_new. The answer carries `write`, where the new
   end's window snapshot goes, and `fa_write`, where its new full-attention blocks go -- always in copy mode, in
   unique mode when the directory predicts the chain stays inclusive.
3. Load (a loader thread, `load`). The bind answer: per segment the grains to read and whether the hand-off moves
   it (2.2 rule 3), the resumed end's window snapshot, the writers' signatures. A segment still landing is waited for
   (`wait`: bound again from its first block, bounded, counted), never "absent"; a granted end below the asked one is
   the load-failure path. The copy engine copies straight from arena addresses -- this machine's arena over C2C,
   another machine's imported arena over NVLink (`remote.RemoteArenas`; a generation machine's read at most
   GEN_READ_BPS, `ReaderLimits`) -- into the request's pages, after the pages' release event, in batches with an
   event each. Blocks a generation rank's HBM holds (the bind's `gen_reads`) are pulled by this machine's mover into
   the rank's landing pad and checked there; only checked pieces are copied H2D (`_gen_load`). Once those copies
   ran: `load_done` per grant (I3), with `used`. Then the loaded pages (all, or TRTLLM_KV_POOL_READBACK's share) are
   copied into this rank's check area and, once those copies ran, `readback` tasks go to the mover with the writers'
   signatures (I12); its `verified` goes to the directory as well.
4. Prefill (`snapshot`, the executor thread's `wait_for_save`). A pass's pages are copied, in the pass, into this
   machine's arena: full-attention pages into the rank's signing ring (signed, the ring range reused once the mover
   answered, I3; given `fa_write`, also into those grains, reported `copied` once a task's pages all ran), and
   window pages into their place in the request's `write` target. No write leaves this machine: a write target the
   directory placed elsewhere is refused (failed, then drained). Once the copies ran, `sign` tasks go to the mover:
   one per contiguous full-attention block range (`sig`, meta first) and one for the whole window snapshot when its
   last page is in (`win_landed`, meta task). The mover answers the directory and this rank.
5. Hand-off. `send_completed_context` holds a request until its read-back verdict (`SendGate`, `verdict`); a bad
   verdict fails the request: `verified` (every object of the load's grants is suspect: the mover's page indices
   are its task's, so the whole load is voided -- conservative; a later refinement is the directory's meta.offset
   for exact attribution) and `lost` go out.
   `release_transfer` success sends `handoff` (gen: the generation peer `_add_req_info` copied, `handoff_table`;
   blocks; loaded; used; max_new): the directory registers the new end unit and moves resumed private segments
   (I14) -- only those inside `used`.
The hand-off's `local` (same form; left out when the connector told neither): the blocks below where this run's
prefill started -- its bind's `first`, else note_unit's `computed_from` -- that its loads did not write: what its rank's
own reuse tree served (the directory counts only what is in neither as recomputed).
`used` ([[first block, count], ...], on every `load_done`, `moved` and `handoff`; [] when nothing came from the pool):
the full-attention blocks this request's loads wrote from the pool -- a load_done the blocks of its load (every grant
of one load carries the same), moved and handoff the union over its loads since it last ran again. A bind grants
[0, hit) while the scheduler loads only [first, hit): what it served from the rank's own reuse tree below `first` is
not in it (bound_unloaded_blocks counts it), so the directory never moves a host copy whose bytes this rank did not
load (seen: a rank's own recompute under another writer's signatures, every pull of it a mismatch).
Every page-freeing path before the hand-off -- send failure, cancel, error, timeout (2.7) -- ends in `release`: the
grants still out go back (`load_done`), then `lost` (side ctx; drained when no copy or signing of this rank for the
request can still touch the arena, else `copied` names its write tasks drained once they ran). The directory drops
what only the request held -- its unregistered window and writes -- and tombstones the id, so a later hand-off is
void (I8); a host copy the request resumed from is never freed by it. A failed load's restart sends only
`load_done`: the request runs again under the same id.

Load-is-move (M4, TRTLLM_KV_POOL_LOAD_IS_MOVE, off by default; spec 2.2 rule 4, I14). In M1 the host copies of the
private segments a continuing request moves stay pinned until its hand-off. With M4 the rank sends `moved` (its
grants) once both hold: its load passed a read-back of every page (every `verified` ok; at a read-back share below 1
nothing moves early, counted load_move_skipped_readback) and a prefill pass of it ran (the scheduler admitted it, or
a pass saved its pages) -- never at bind, never for a load still waiting to compute (X9). The directory then releases
those host copies: this rank's pages are the one copy until the hand-off, which hands them to the generation rank as
usual. From `moved` on, each page-freeing path above loses them: its `lost` voids their units (moved_lost), and a
restart's `release(keep=True)` sends `lost` with scope `moved` first (moved_lost_restart; the executor restarts only
requests that ran no forward, so it is a defence). All of it is O(1) per request in the executor thread: what a load
moves is counted when it ran, on the loader thread.

Per-request timeline (TIMELINE_ENV, off by default; a load-path diagnostic). While on, each
request's state carries a Timeline: the executor thread notes a few times into it (its admission, its passes, the
send gate's question, its hand-off), the lookup, directory and loader threads theirs (lookup, bind, load, verdict), and
once its life here ends -- hand-off, release, its state dropped -- the directory thread writes one line,
`timeline {json}`: times in seconds from its arrival, its loads with their bytes by source, why the scheduler held it.
No line is formatted on the executor thread. Off: no Timeline, no line, the stats line unchanged.

The prompt-token ledger and the load-latency histograms (always on, measurement only; counted since the start, so two
stats lines' difference is a window's): every hand-off adds its request's prompt tokens to the stats line's counts
tokens_prompt (tokens_requests: the requests), split into tokens_tree (the blocks of its hand-off's `local`: its rank's
own reuse tree), tokens_pool_<source> (the full-attention blocks its loads of this run wrote, by where they were read:
host_local / host_remote -- this machine's or another machine's host arena --, hbm -- a device arena --, gen -- a
generation rank's HBM --, lent -- a lender's lent KV pages) and tokens_computed (the rest; tokens_unbalanced counts a
hand-off whose tree and pool blocks exceed its prompt, 0 by construction). A request released before its hand-off is in
none of them; a run thrown away after it computed (a restart: a bad verdict, a pause for recompute, an in-pass failure)
is in tokens_computed_discarded (and tokens_computed_discarded_<cause>, `note_discarded`): what its passes computed and
the next run computes again -- every context token computed is in tokens_computed or there. load_hist_ms holds the load
copy / read-back / check latencies as fixed log buckets (HIST_EDGES_MS: a factor sqrt 2 apart, 0.125 ms .. 65.5 s, and
one bucket above) with their sums; hist_quantile reads a quantile off one (or off two lines' difference).

The duplicate counter (always on with the pool, read-only): the stats line's
tree_bytes / tree_win_bytes are the GPU pool groups' evictable pages -- this rank's reuse tree -- at the last
note_iteration; tree_host_dup_bytes / tree_gen_dup_bytes / tree_victim_dup_bytes / tree_private_only_bytes /
tree_inflight_bytes split the full-attention tree by who else holds each block -- a host arena, a generation rank, a
victim lender's lent pages, no one (the only real loss), or something on its way to the host -- and
tree_win_host_dup_bytes / tree_win_gen_dup_bytes /
tree_win_private_only_bytes / tree_win_inflight_bytes the window tree (the window at the deepest point each sampled
chain reuses), from a sample: every DUP_EVERY_S up to DUP_CHAINS chain
keys of the hand-offs just before (`chain_key`, copied at the hand-off -- and only while the coming window still
needs one: every other hand-off copies nothing) are walked in the tree, one in the gap after each launch
(`after_launch`: the C++ image's drop_committed_blocks with no range only walks; probe_reuse gives the point whose
window it holds), and who holds their tree prefixes asked of the directory (`host_prefix`) from the directory
thread.

CUDA is never imported here: the worker passes the stream orderings (`order_after`, `order_before`, `wait_ready`) as
callables.
"""

import bisect
import ctypes
import dataclasses
import functools
import heapq
import itertools
import json
import os
import sys
import threading
import time
import weakref
from collections import OrderedDict, deque
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from . import (
    CTX_COPY_ENV,
    LANDED_AFTER_H2D_ENV,
    LOAD_LIVENESS_ENV,
    PAD_INFLIGHT_ENV,
    REWIND_TAIL_ENV,
    TIMELINE_ENV,
    check_pool_only,
    note_d2h,
    prefer_pinned,
    victim_lender,
)
from . import settings as pool_settings
from .arena import ArenaError, cumem_calls, cumem_since, is_device_location
from .keep_check import keep_on
from .layout import PoolLayout
from .protocol import (
    GONE,
    GRAIN_BYTES,
    HASH_BYTES,
    HOST_PREFIX_BLOCKS,
    HOST_PREFIX_CHAINS,
    OK,
    REFUSED,
    SEGMENT_BLOCKS,
    UNKNOWN,
    WAIT,
    Grains,
    grains_for,
    pack_u64,
    split_pages,
    unpack_u64,
)
from .remote import (
    NotReady,
    SourceLimits,
    bps_from_env,
    check_slot,
    cuda_uuid,
    fabric_of,
    plan_copies,
    plan_rows_table,
    region_table,
    slot_numa,
    source_bps,
)

__all__ = [
    "BindAnswer",
    "BoundPage",
    "CtxPool",
    "CtxTunables",
    "DirectoryLink",
    "GrainAllocator",
    "HandoffTable",
    "LoadResult",
    "LookupAnswer",
    "ReaderLimits",
    "SendGate",
    "Verdict",
    "WriteTarget",
    "active",
    "carve_rank_areas",
    "chain_key",
    "gates_holding",
    "handoff_table",
    "pool_resume",
    "rank_areas",
    "rank_pad",
    "slot_numa",
]

#: Tunables, read once per process and only with the pool on (none of them is a switch).
ADMIT_WAIT_MS_ENV = (
    "TRTLLM_KV_POOL_ADMIT_WAIT_MS"  # the gate's wait for pending lookups, per pass (5 ms)
)
ANSWER_TTL_S_ENV = (
    "TRTLLM_KV_POOL_ANSWER_TTL_S"  # an answer older than this is asked again at the gate (10 s)
)
REQUEST_TIMEOUT_S_ENV = "TRTLLM_KV_POOL_REQUEST_TIMEOUT_S"  # one directory request (1 s)
BIND_TIMEOUT_S_ENV = (
    "TRTLLM_KV_POOL_BIND_TIMEOUT_S"  # a bind the directory does not answer, at most (10 s)
)
BIND_WAIT_S_ENV = "TRTLLM_KV_POOL_BIND_WAIT_S"  # segments still landing, waited for at most (2 s)
#: Set to 1 (default off) for the bind answer's egress schedule: a bind waits as long as the directory's
#: `eta_s` says while that is below the request's recompute cost (EGRESS_WAIT_MAX_S_ENV only a liveness guard), and the
#: reads of a generation rank's HBM follow the answer's `gen_read_at` rows (each row's pulls spread over [at_s,
#: done_s]).
EGRESS_SCHEDULE_ENV = "TRTLLM_KV_POOL_EGRESS_SCHEDULE"
# a liveness guard on a bind's wait (60 s: the load deadline)
EGRESS_WAIT_MAX_S_ENV = "TRTLLM_KV_POOL_EGRESS_WAIT_MAX_S"
EGRESS_WAIT_MARGIN_S_ENV = "TRTLLM_KV_POOL_EGRESS_WAIT_MARGIN_S"  # on top of eta_s (0.5 s)
#: Set to 1 (default off; with EGRESS_SCHEDULE_ENV) for re-binding a waiting bind at the answer's eta_s instead of
#: after its wait_s (`rebind_delay`; no eta_s: wait_s): at least retry_s (20 ms), at most the wait budget left. The
#: directory says eta_s == wait_s on a pure wait, and on a partial grant eta_s = max(wait_s, the gen
#: reads' done_s): no re-bind before the granted reads can end. Counted as bind_rebind_at_eta.
REBIND_AT_ETA_ENV = "TRTLLM_KV_POOL_EGRESS_REBIND_AT_ETA"
#: The context's compute per prompt token, to price a recompute against a wait (measured: a 680 k-token prompt in
#: ~46 s on one DEP4 rank: 6.8e-5 s per token). A measured constant of one shape, not derived: it is that rank's
#: throughput -- it changes with the DEP degree, the model and the prompt's length (attention is quadratic) -- and
#: the default (CtxTunables.recompute_s_per_token) is that one measurement (set the variable to override it).
RECOMPUTE_S_PER_TOKEN_ENV = "TRTLLM_KV_POOL_RECOMPUTE_S_PER_TOKEN"  # nosec B105
#: Set to 1 (default off) for the cost rule on what a bind waits for:
#: a bind waits for a state with an ETA (the answer's eta_s, else -- the wait's fourth element no_eta false -- its
#: wait_s) while that ETA is below the recompute of the blocks past the waited one; for a state without one (no_eta
#: true, or no eta_s from a directory that does not say) at most as long as recomputing them would take, and at most
#: NONETA_WAIT_S_ENV (bind_nonEta_wait: a shallow cut waits up to the cap, a deep one briefly, a trivial one not at
#: all); once that ran out, a miss (bind_nonEta_miss): the request resumes below the block and computes the rest (a
#: `cut`, never the whole request), its lookups resuming at most there (max_end) so the directory's answer ends at
#: the cut. Short grants are cuts too, held there after CUT_RESTART_MAX restarts (no endless re-binding). The lookup's
#: resume / ready choice follows the same rule (`CtxPool.resume_wait_budget`).
CUT_BY_COST_ENV = "TRTLLM_KV_POOL_CUT_BY_COST"
#: The cap on a wait without an ETA (2 s, the bind budget: in one run 98.5 % of the binds that
#: waited and loaded waited less, p50 0.12 s; 0: a miss at once)
NONETA_WAIT_S_ENV = "TRTLLM_KV_POOL_NONETA_WAIT_S"
#: A recompute's weight against a wait (1.0): above 1 prices the context capacity a recompute takes from every request
#: (the context is the bottleneck), not only this request's time -- every wait rule here (the ETA's and the no-ETA one)
RECOMPUTE_WEIGHT_ENV = "TRTLLM_KV_POOL_RECOMPUTE_WEIGHT"
#: Restarts on short grants before the request's lookups are held below its last cut (max_end).
CUT_RESTART_MAX = 2
#: Set to 1 (default off) for the signature-cross fix (KVCM rebase): the blocks a commit rebased onto
#: another page of this rank's reuse tree after the pool's books named theirs (`note_rebased`, from the connector's
#: page views) leave the hand-off's `used` and are named in its `rebased` [[first, count], ...] -- the pool keeps its
#: host copy, the generation rank's copy (another byte version) is released as a duplicate, never pulled or attached
#: under the pool's signature. Counted either way: loaded_but_rebased, saved_but_rebased.
REBASED_HANDOFF_ENV = "TRTLLM_KV_POOL_REBASED_HANDOFF"
#: K > 0 (default 0, off): FA write ahead. A chain the directory predicts inclusive has its
#: context rank write its new FA blocks into host grains; off, the bind plans all of them at once -- held from the bind
#: through the whole prefill (a run: 0.8-1.05 TiB, bind to written p50 32 s, p99 21 min, by segment). On, the bind plans
#: the first K segments (the bind's `fa_ahead`) and, as the passes write, the directory thread asks for the next ones
#: (`fa_more`: up to K segments past the first block not written yet) -- off the executor thread, one round trip per
#: pass of such a request. A segment without room, an answer that never comes (timeout, a lost link) or one that comes
#: after its blocks were computed: those blocks are not written to the host (nothing waits for them), and from the
#: first row not written the chain's new blocks are its generation rank's at the hand-off, pulled after the decode.
#: Unset: off (as before). `auto`: K covers one pass, from the engine (`fa_ahead_segments`: max_num_tokens 8192 at 32
#: tokens a block and SEGMENT_BLOCKS 32 a segment: 8; off (0) where the engine's max_num_tokens is not known). A number:
#: K (0: off).
FA_AHEAD_ENV = "TRTLLM_KV_POOL_FA_AHEAD"
#: 1 (default off): with FA_AHEAD_ENV, a `fa_more` is sent without waiting -- the directory
#: thread goes on with its queue (hand-offs, load_done) and the answer is taken on the client's receiver thread (the
#: same handling: new targets join, an answer after the hand-off gives them back, anything but ok stops the asks).
#: Off: the directory thread waits for each answer (one round trip ahead of whatever it queued after it).
FA_MORE_ASYNC_ENV = "TRTLLM_KV_POOL_FA_MORE_ASYNC"
#: Lost windows: N > 0 (default 0, off) -- a first bind answer without the new end's window write target is
#: asked again (a write-only bind, hit 0) up to N times, TRTLLM_KV_POOL_RETRY_MAX-spaced, and a window that is not
#: whole at the hand-off is named there (`win_abandoned`: its cause), so the directory registers no end it cannot
#: resume. The causes are counted either way (win_given_up_<cause>, win_abandoned_<cause>).
WIN_REASK_ENV = "TRTLLM_KV_POOL_WIN_REASK"
#: Set to 1 (default off; read by the executor -- an attention-DP context server with late binding): a request's one
#: lookup is issued when it enters the shared waiting queue, by the rank predicted to bind it
#: (adp_router.predict_bind_ranks), so the directory's reply latency hides behind the queue wait (`early_lookup`). At
#: the bound rank's gate the early chain is checked against the bound request's own (early_hash_mismatch, must stay 0)
#: and the 5 ms gate hold is left only to answers still outstanding there (gate_hold_outstanding_unanswered) and to
#: requests bound to another rank than predicted, which ask as before (gate_hold_outstanding_misbound).
EARLY_LOOKUP_ENV = "TRTLLM_KV_POOL_EARLY_LOOKUP"
VERIFY_TIMEOUT_S_ENV = (
    "TRTLLM_KV_POOL_VERIFY_TIMEOUT_S"  # read-back verdicts, waited for at most (30 s)
)
WRITE_WAIT_MS_ENV = (
    "TRTLLM_KV_POOL_WRITE_WAIT_MS"  # a window page whose write target is not in yet (20 ms)
)
CHECK_REGION_MIB_ENV = (
    "TRTLLM_KV_POOL_CHECK_REGION_MIB"  # one read-back task's slice of the check area (64 MiB)
)
#: LOAD_LIVENESS_ENV's limits: a request's prefix loads re-offered at most this long after its first one (60 s); a
#: source's pulls left unanswered in a row before a load recomputes (2); the landing pad's usable slices below which
#: the rank's pad loads recompute (unset: PAD_INFLIGHT, two -- a load keeps that many pieces in flight)
LOAD_DEADLINE_S_ENV = "TRTLLM_KV_POOL_LOAD_DEADLINE_S"
UNANSWERED_MAX_ENV = "TRTLLM_KV_POOL_UNANSWERED_MAX"
PAD_FLOOR_SLICES_ENV = "TRTLLM_KV_POOL_PAD_FLOOR_SLICES"
#: Reserved, off unless 1 (and never on until the mover answers it): once one source's retired slices reach
#: RETIRED_FENCE_SLICES, ask the mover to fence that source (a `fence_source` task naming those pieces' pull tasks;
#: the data-plane design: a pad pull agent of its own per source, destroyed synchronously -- its QPs with it -- and
#: made again). Its answer `fenced` {"ok", "unsafe_tasks"}: with ok, a retired slice whose task is not in
#: unsafe_tasks comes back. A mover without the task answers an error: the slices stay retired.
PAD_FENCE_ENV = "TRTLLM_KV_POOL_PAD_FENCE"
RETIRED_FENCE_SLICES = 2
MOVER_SOCKET_ENV = (
    "TRTLLM_KV_POOL_MOVER_SOCKET"  # this machine's mover socket (attached before the hello)
)
#: Read here only for the startup line's effective JSON (their readers: mover.GEN_WRITEBACK_ENV and the directory, the
#: directory's P, py_executor.CTX_NO_REUSE_ENV): what this rank's environment says, for the gates to compare.
GEN_WRITEBACK_ENV = "TRTLLM_KV_POOL_GEN_WRITEBACK"
PULL_GIBPS_FIXED_ENV = "TRTLLM_KV_POOL_PULL_GIBPS_FIXED"
CTX_NO_REUSE_ENV = "TRTLLM_KV_POOL_CTX_NO_REUSE"


def _float_env(name: str) -> float:
    try:
        return float(os.environ.get(name, "") or 0.0)
    except ValueError:
        return 0.0


GEN_PIECE_MIB_ENV = (
    "TRTLLM_KV_POOL_GEN_PIECE_MIB"  # one pull of a gen rank's HBM into the landing pad (32 MiB)
)
#: "1" (default off; set it alike on every ctx rank): the loader threads' copies go through the driver's batch copy
#: (gen_side.DriverBatchCopy: cuMemcpyBatchAsync through ctypes.CDLL, the copy plan three numpy arrays, the call
#: without the GIL) instead of the CUDA runtime's list API (l1_peer CopyEngine, whose call also runs without the GIL
#: but which builds three Python lists and converts them element by element on the loader thread, holding the GIL, for
#: every batch). Its host-to-device self-test runs on the rank's GPU at start-up; a failed one stops the pool's start.
LOAD_DRIVER_COPY_ENV = "TRTLLM_KV_POOL_LOAD_DRIVER_COPY"
#: Milliseconds (default 0: off): a loader thread's submit gives the GIL away (a zero sleep) between two of its batches
#: once it has held the submit that long since the last time, so a long load's issue loop does not keep the executor
#: thread from the interpreter for the whole load.
LOAD_YIELD_MS_ENV = "TRTLLM_KV_POOL_LOAD_YIELD_MS"
#: "1" (default off; set it alike on every ctx rank): asynchronous saves. The executor thread's `snapshot` only queues
#: the pass (the worker records the pass's event on its stream first); a planner thread runs the pass's copy-on-save
#: -- the per-page bookkeeping, the write-target wait, the copy plan and its issue on the save stream after that
#: event, through the driver's batch copy (gen_side.DriverBatchCopy: the call without the GIL) -- and the worker
#: records each pass's copy event. Before the executor next frees, slides or allocates pages (the scheduler's pass,
#: a context update, a release) it joins them (`drain_saves`, then its streams wait for the copy events), and every
#: call that ends a request here (`handoff`, `release`, `note_end`, `close`) drains the queue first, so no state a
#: pass sets is read before the pass ran.
SAVE_ASYNC_ENV = "TRTLLM_KV_POOL_SAVE_ASYNC"
#: "1" (default off): the loader threads plan a load's host-to-device copies and its read-back's device-to-host
#: copies as numpy arrays (remote.plan_rows_table) from each layer group's region table (page p's region r at
#: base + stride x p: remote.region_table, derived from `device_regions` at the pool's start and checked against it on
#: three pages; a group whose regions are not affine refuses the start) instead of a Python tuple per region and
#: page (a V2 page has a region per layer and buffer: ~1,000 per block, all of it under the GIL). The copies are the
#: same, in the same order; a page whose host bytes are split over several pieces is planned as before.
LOAD_PLAN_NUMPY_ENV = "TRTLLM_KV_POOL_LOAD_PLAN_NUMPY"
#: "1" (default off; a measurement): a generation-sourced load's loader-thread time split by part -- pieces (grouping
#: the pages by source into pad-slice pieces), post (each pull's header and its post to the mover), answer (waiting for
#: the mover's answer), check (reading it), plan (the H2D copy plan), submit (issuing the copies), slice_wait (waiting
#: on an earlier piece's copies for a free slice) -- as [thread CPU s, wall s, calls] in `gen_load_cpu` (and on the
#: stats line), so a bed (pad_bench) can say where the loader's GIL time goes.
GEN_LOAD_CPU_ENV = "TRTLLM_KV_POOL_GEN_LOAD_CPU"
#: PAD_INFLIGHT_ENV's largest value (a load of 4 GiB in 32 MiB pieces waited on two at a time took about 0.27 s)
PAD_INFLIGHT_MAX = 64
#: Measured: the next turn's pull from a generation node's arena over NVLink cost the generation step -0.03 /
#: +0.10 / +0.21 % at 6 / 12 / 24 GB/s per node; reads from a generation machine are capped at the top of that range
#: (times the reader's share). GEN_READ_BPS_ENV sets it (bytes per second, e.g. 48e9; unset or empty: GEN_READ_BPS).
GEN_READ_BPS = 24e9
GEN_READ_BPS_ENV = "TRTLLM_KV_POOL_GEN_READ_BPS"
REPORT_INTERVAL_S = 60.0
#: The duplicate counter: every DUP_EVERY_S the reuse-tree prefixes of up to
#: DUP_CHAINS chains handed off just before are walked -- one a gap after a launch (`after_launch`) -- and their
#: host-owned prefixes asked of the directory (`host_prefix`, one request, off the executor thread):
#: tree_host_dup_bytes is the share of their tree blocks the host holds too, times the tree's full-attention bytes.
#: A hand-off copies its chain's key only while the coming window has room for one: at most DUP_CHAINS copies a
#: window, from about DUP_CHAINS hand-offs before it at the last window's rate.
DUP_EVERY_S = 60.0
DUP_CHAINS = 32
#: CTX_COPY_ENV (increment 8): the reuse-tree priority of a hand-off's FA pages while they are a readable copy (above
#: the victim pages' 80 and the tree's 35: evicted last), the tree's own one they go back to, and how long at most
CTX_COPY_HIGH, CTX_COPY_LOW = 90, 35
#: LANDED_AFTER_H2D_ENV: the verdict guards' violation counters, 0 unless a guard let one through -- a publication of
#: a request whose verdict (or in-pass landing) is pending (guard 1), a block commit of a request without its verdict
#: hold (the executor's, guard 2), `moved` before a good verdict (guard 3), a hand-off of a request whose load's
#: verdict is pending or bad (guard 4) -- and the executor's restarts for a bad verdict and its joins of a read-back
#: still running before it frees or slides pages (activity: the page-reuse guard, 5, working)
GUARD_COUNTERS = (
    "guard_published_before_verdict",
    "guard_commit_unheld",
    "guard_moved_before_verdict",
    "guard_handoff_before_verdict",
    "verdict_restarts",
    "page_read_joins",
    "guard_poisoned_signs",
)
#: what the executor may add to (note_executor)
EXECUTOR_COUNTERS = ("guard_commit_unheld", "verdict_restarts", "page_read_joins")
CTX_COPY_S = 20.0  # the directory's ctx_copy_s: a copy is lowered at its copy_done, or this long after its hand-off
CTX_COPY_PER_GAP = 16  # copies lowered in one gap after a launch at most (one manager call each)
CTX_COPY_OPEN = 256  # copies raised at once at most (each keeps its chain's tokens): past it the oldest goes early
#: The rewind's resumes on the stats line (rollback_depth): how many blocks below the deeper end whose window they
#: read, bucketed (0: at that end's own block, e.g. a prompt whose end is stored resumed one block short)
ROLLBACK_BUCKETS = (0, 2, 4, 8, 12, 16, 20)
#: The executor-thread hooks whose time per call the stats line reports (hook_ms); a call over SLOW_HOOK_MS is counted
#: (slow_hooks) and warned about with its time.
HOOKS = (
    "pending",
    "answer_now",
    "note_unit",
    "bind",
    "snapshot",
    "verdict",
    "handoff",
    "release",
    "note_iteration",
    "note_admission",
    "dup",
)
SLOW_HOOK_MS = 50.0
LOG_FIRST = 20  # rate-limited warnings: the first ones, then every LOG_EVERY-th
LOG_EVERY = 1000


def fa_ahead_segments(max_num_tokens: Optional[int], tokens_per_block: int) -> int:
    """FA_AHEAD_ENV's default: the segments one pass writes at most, ceil(ceil(max_num_tokens / tokens_per_block) /
    SEGMENT_BLOCKS) -- 0 (off) without the engine's max_num_tokens."""
    if not max_num_tokens or tokens_per_block <= 0:
        return 0
    blocks = -(-int(max_num_tokens) // int(tokens_per_block))
    return -(-blocks // SEGMENT_BLOCKS)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else float(default)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} is not a number") from exc


def rebind_delay(
    tun: "CtxTunables", wait_s: float, eta_s: Optional[float], remaining_s: float
) -> float:
    """When a waiting bind asks again: after the answer's wait_s -- with REBIND_AT_ETA_ENV under the egress schedule,
    at the waited state's ETA when it has one -- at least retry_s (a remainder smaller than that, a float's rounding,
    would spin; past the deadline, the next answer ends the wait), at most the wait budget left."""
    step = (
        float(eta_s)
        if tun.rebind_at_eta and tun.egress_schedule and eta_s is not None
        else float(wait_s)
    )
    return max(tun.retry_s, min(step, float(remaining_s)))


def bind_wait_limit(
    tun: "CtxTunables", waited_s: float, eta_s: Optional[float], blocks: int, tokens_per_block: int
) -> float:
    """How long in all a bind may wait for its segments (EGRESS_SCHEDULE_ENV): without the schedule or an
    answer's `eta_s`, the fixed budget (bind_wait_s); with them (or CUT_BY_COST_ENV and an ETA), by cost (the
    coordinator's rule): as long as the
    directory says -- waited so far + eta_s + the margin -- while waiting is cheaper than recomputing the bound prefix
    (blocks x tokens_per_block x recompute_s_per_token, itself proportional to the TTFT it would cost); an eta past
    that cost stops the wait now. egress_wait_max_s (60 s, the load deadline) is only a liveness guard (the caller
    counts egress_wait_capped when it binds). Never below the fixed budget otherwise. CUT_BY_COST_ENV, no eta_s: at
    most as long as the recompute would take, and at most noneta_wait_s (no ETA to weigh: a wait never costs more than
    the recompute it spares, nor more than the cap); shorter than one re-ask (retry_s), none -- a miss at once.
    `blocks`: what giving the wait up recomputes (the bound prefix past the waited block); the recompute is weighted
    by recompute_weight."""
    recompute_s = (
        max(0, int(blocks))
        * max(1, int(tokens_per_block))
        * tun.recompute_s_per_token
        * tun.recompute_weight
    )
    if eta_s is None and tun.cut_by_cost:
        limit = min(tun.noneta_wait_s, recompute_s)
        return limit if limit >= tun.retry_s else 0.0
    if eta_s is None or not (tun.egress_schedule or tun.cut_by_cost):
        return tun.bind_wait_s
    if float(eta_s) > recompute_s:
        return min(
            tun.bind_wait_s, max(0.0, float(waited_s))
        )  # recomputing is faster: give the wait up now
    return min(
        tun.egress_wait_max_s,
        max(tun.bind_wait_s, float(waited_s) + float(eta_s) + tun.egress_wait_margin_s),
    )


def wait_until(
    due: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Sleep until `due` (on `clock`); True if it slept. The clock is read once: a due that passes between a check and
    the sleep never makes a negative sleep (once "sleep length must be non-negative" failed a load, its
    request restarted with a fresh lookup)."""
    left = due - clock()
    if left <= 0:
        return False
    sleep(left)
    return True


def paced_start(row: "GenRead", k: int, now: float) -> float:
    """When block k of a paced `gen_reads` row may be pulled: its share of the row's span [start, end] (the row's
    bytes spread evenly, never faster); `now` for an unpaced row."""
    if row.end <= 0.0 or row.count <= 0:
        return now
    return max(now, row.start + (row.end - row.start) * (int(k) / int(row.count)))


@dataclasses.dataclass(frozen=True)
class CtxTunables:
    admit_wait_s: float = 0.005
    answer_ttl_s: float = 10.0
    request_timeout_s: float = 1.0
    bind_timeout_s: float = 10.0
    bind_wait_s: float = 2.0
    egress_schedule: bool = False  # EGRESS_SCHEDULE_ENV
    egress_wait_max_s: float = 60.0
    egress_wait_margin_s: float = 0.5
    rebind_at_eta: bool = False  # REBIND_AT_ETA_ENV
    recompute_s_per_token: float = 6.8e-5  # RECOMPUTE_S_PER_TOKEN_ENV: one DEP4 rank's measurement
    cut_by_cost: bool = False  # CUT_BY_COST_ENV
    noneta_wait_s: float = 2.0  # NONETA_WAIT_S_ENV
    recompute_weight: float = 1.0  # RECOMPUTE_WEIGHT_ENV
    rebased_handoff: bool = False  # REBASED_HANDOFF_ENV
    fa_ahead: int = (
        0  # FA_AHEAD_ENV (segments; unset: 0, off; `auto`: `fa_ahead_segments` of the engine)
    )
    fa_more_async: bool = False  # FA_MORE_ASYNC_ENV
    win_reask: int = 0  # WIN_REASK_ENV
    verify_timeout_s: float = 30.0
    write_wait_s: float = 0.02
    retry_s: float = 0.02  # first retry delay of an unanswered request; doubled up to retry_max_s
    retry_max_s: float = 0.5
    arena_wait_s: float = 5.0  # another machine's arena not imported yet
    check_take_s: float = 30.0  # a free slice of the check area
    check_region_bytes: int = 64 << 20
    gen_piece_bytes: int = (
        32 << 20
    )  # one read of a gen rank's HBM: p99 <= 20 ms at 10.7 GB/s per GPU
    gen_read_timeout_s: float = 10.0
    pad_inflight: int = 2  # landing pad pieces in flight per load (PAD_INFLIGHT_ENV)
    load_deadline_s: float = (
        60.0  # LOAD_LIVENESS_ENV: LOAD_DEADLINE_S_ENV, UNANSWERED_MAX_ENV, PAD_FLOOR_SLICES_ENV
    )
    unanswered_max: int = 2
    pad_floor_slices: int = 0  # 0: pad_inflight
    max_requests: int = 8192  # request states kept at most (oldest released first, counted)
    max_kept: int = 1024  # states kept for a request that runs again (`release(keep=True)`), oldest dropped first
    tombstones: int = 65536

    @classmethod
    def from_env(cls, fa_ahead_auto: int = 0) -> "CtxTunables":
        """The environment's tunables; `fa_ahead_auto`: FA_AHEAD_ENV's value when it says `auto` (the engine's
        `fa_ahead_segments`); unset it is 0 (off)."""
        raw = os.environ.get(FA_AHEAD_ENV, "").strip()
        fa_ahead = (
            max(0, int(fa_ahead_auto))
            if raw.lower() == "auto"
            else max(0, int(float(raw)))
            if raw
            else 0
        )
        return cls(
            admit_wait_s=_env_float(ADMIT_WAIT_MS_ENV, 5.0) / 1e3,
            answer_ttl_s=_env_float(ANSWER_TTL_S_ENV, 10.0),
            request_timeout_s=_env_float(REQUEST_TIMEOUT_S_ENV, 1.0),
            bind_timeout_s=_env_float(BIND_TIMEOUT_S_ENV, 10.0),
            bind_wait_s=_env_float(BIND_WAIT_S_ENV, 2.0),
            egress_schedule=os.environ.get(EGRESS_SCHEDULE_ENV, "0").strip() == "1",
            egress_wait_max_s=_env_float(EGRESS_WAIT_MAX_S_ENV, 60.0),
            egress_wait_margin_s=_env_float(EGRESS_WAIT_MARGIN_S_ENV, 0.5),
            rebind_at_eta=os.environ.get(REBIND_AT_ETA_ENV, "0").strip() == "1",
            recompute_s_per_token=_env_float(RECOMPUTE_S_PER_TOKEN_ENV, 6.8e-5),
            cut_by_cost=os.environ.get(CUT_BY_COST_ENV, "0").strip() == "1",
            noneta_wait_s=max(0.0, _env_float(NONETA_WAIT_S_ENV, 2.0)),
            recompute_weight=max(0.0, _env_float(RECOMPUTE_WEIGHT_ENV, 1.0)),
            rebased_handoff=os.environ.get(REBASED_HANDOFF_ENV, "0").strip() == "1",
            fa_ahead=fa_ahead,
            fa_more_async=os.environ.get(FA_MORE_ASYNC_ENV, "0").strip() == "1",
            win_reask=max(0, int(_env_float(WIN_REASK_ENV, 0.0))),
            verify_timeout_s=_env_float(VERIFY_TIMEOUT_S_ENV, 30.0),
            write_wait_s=_env_float(WRITE_WAIT_MS_ENV, 20.0) / 1e3,
            check_region_bytes=int(_env_float(CHECK_REGION_MIB_ENV, 64.0) * (1 << 20)),
            gen_piece_bytes=int(_env_float(GEN_PIECE_MIB_ENV, 32.0) * (1 << 20)),
            pad_inflight=pad_inflight(),
            load_deadline_s=_env_float(LOAD_DEADLINE_S_ENV, 60.0),
            unanswered_max=max(1, int(_env_float(UNANSWERED_MAX_ENV, 2.0))),
            pad_floor_slices=max(0, int(_env_float(PAD_FLOOR_SLICES_ENV, 0.0))),
        )


def pad_inflight() -> int:
    """PAD_INFLIGHT_ENV: the landing pad's pieces in flight per load, 2 to PAD_INFLIGHT_MAX (unset: 2)."""
    raw = os.environ.get(PAD_INFLIGHT_ENV, "").strip()
    if not raw:
        return 2
    if not raw.isdigit() or not 2 <= int(raw) <= PAD_INFLIGHT_MAX:
        raise ValueError(f"{PAD_INFLIGHT_ENV}={raw!r}: pieces in flight, 2 to {PAD_INFLIGHT_MAX}")
    return int(raw)


def _log(level: str, text: str) -> None:
    """Through tensorrt_llm's logger in an engine process, else stderr (this package also loads without it)."""
    try:
        from tensorrt_llm.logger import logger

        getattr(logger, level)(f"[kv-pool ctx] {text}")
    except Exception:  # noqa: BLE001
        print(f"[kv-pool ctx] {text}", file=sys.stderr, flush=True)


#: The stats line's load-latency histograms (load_hist_ms): bucket k < HIST_BUCKETS - 1 counts the values in
#: (HIST_EDGES_MS[k - 1], HIST_EDGES_MS[k]] (bucket 0: up to HIST_EDGES_MS[0]), the last bucket the values above
#: HIST_EDGES_MS[-1]; the edges a factor sqrt 2 apart, 0.125 ms .. 65.5 s. Cumulative since the start.
HIST_BUCKETS = 40
HIST_EDGES_MS = tuple(0.125 * 2 ** (k / 2) for k in range(HIST_BUCKETS - 1))
HIST_SPEC = "bucket k < 39: up to 0.125 * 2 ** (k / 2) ms (above bucket k - 1's edge); bucket 39: above 65536 ms"
#: Where a load read a full-attention block (the prompt-token ledger's tokens_pool_<source>).
POOL_TOKEN_SOURCES = ("host_local", "host_remote", "hbm", "gen", "lent")
#: The latencies with a histogram on the stats line: CtxPool.ms key -> its load_hist_ms name (the *_ms names).
HIST_LATENCIES = {
    "load_copy": "load_copy",
    "load_readback": "load_readback",
    "load_verdict": "load_check",
}


def hist_quantile(counts: Sequence[int], q: float) -> Optional[float]:
    """The q-quantile (0..1, ms) of a HIST_EDGES_MS histogram -- a load_hist_ms entry's `n`, or two lines' difference:
    geometric within its bucket (bucket 0 from HIST_EDGES_MS[0] / sqrt 2); a quantile in the last bucket reads as its
    lower edge (a lower bound). None for an empty one."""
    total = sum(counts)
    if total <= 0:
        return None
    rank = min(max(float(q), 0.0), 1.0) * total
    below = 0
    for k, n in enumerate(counts):
        if n and below + n >= rank:
            if k >= len(HIST_EDGES_MS):
                return HIST_EDGES_MS[-1]
            hi = HIST_EDGES_MS[k]
            lo = HIST_EDGES_MS[k - 1] if k else hi / 2**0.5
            return lo * (hi / lo) ** ((rank - below) / n)
        below += n
    return HIST_EDGES_MS[-1]


class Samples:
    """The last `cap` values of one latency (ms), for its p50 / p99 in the stats -- O(1) per value; `hist`: also a
    HIST_EDGES_MS histogram of every value since the start, with their sum (`histogram`)."""

    def __init__(self, cap: int = 4096, hist: bool = False):
        self._values: Deque[float] = deque(maxlen=int(cap))
        self.count = 0
        self._hist: Optional[List[int]] = [0] * HIST_BUCKETS if hist else None
        self._sum = 0.0

    def add(self, ms: float) -> None:
        ms = float(ms)
        self._values.append(ms)
        self.count += 1
        if self._hist is not None:
            self._hist[bisect.bisect_left(HIST_EDGES_MS, ms)] += 1
            self._sum += ms

    def histogram(self) -> Optional[Dict[str, Any]]:
        """{"n": the HIST_EDGES_MS bucket counts, "sum_ms"} since the start; None without `hist`."""
        if self._hist is None:
            return None
        return {"n": list(self._hist), "sum_ms": round(self._sum, 3)}

    def quantiles(self) -> Dict[str, float]:
        values = sorted(self._values)
        if not values:
            return {"n": 0}
        pick = lambda q: values[min(len(values) - 1, int(q * len(values)))]  # noqa: E731
        return {
            "n": self.count,
            "p50": round(pick(0.5), 3),
            "p99": round(pick(0.99), 3),
            "max": round(values[-1], 3),
        }


#: A load's full-attention blocks, bucketed (the loads past 992 blocks above all).
LOAD_BUCKETS = (32, 128, 512, 992)


def _warn(counter: int, text: str) -> None:
    """A warning, rate-limited by its counter (the first LOG_FIRST, then every LOG_EVERY-th)."""
    if counter <= LOG_FIRST or counter % LOG_EVERY == 0:
        _log("warning", f"{text} ({counter} so far)")


def _hook(name: str):
    """An executor-thread hook of CtxPool, timed: ms per call into `hook_ms[name]` (`_hook_done`)."""

    def wrap(fn):
        @functools.wraps(fn)
        def timed(self, *args, **kwargs):
            started = time.perf_counter()
            try:
                return fn(self, *args, **kwargs)
            finally:
                self._hook_done(name, started)

        return timed

    return wrap


# ---------------------------------------------------------------------------------------------------------------
# answers


@dataclasses.dataclass(frozen=True)
class LookupAnswer:
    """The directory's lookup answer for one request's chain, from block 0 (protocol.FIELDS["lookup"])."""

    fa_blocks: int  # leading blocks with a registered owner (host grains, or a generation rank landing them)
    host_blocks: int = 0  # leading blocks the host owns
    resume: int = 0  # the deepest point (prefix and window registered) at most max_end: an end or a tail point
    ready: int = 0  # the deepest point loadable now (prefix and window host-owned)
    wait_s: float = 0.0  # until resume's landing parts are due (0 when ready == resume)
    status: str = OK  # ok; gone / refused: the directory's definitive "nothing for this request id"
    at: float = 0.0  # when it arrived (this process's monotonic clock)
    segs: Tuple[
        Tuple[int, int, str], ...
    ] = ()  # (first, count, kind host | gen | ctx) up to resume
    #: `resume` a point inside a deeper end's rewind tail: that end (its id, its end block), whose window snapshot
    #: holds the point's window (the bind names it); None / 0 at an exact end
    unit: Optional[int] = None
    unit_end: int = 0
    #: the own rewind tails of the ends whose windows a resume at `resume` / `ready` reads (their snapshots are their
    #: endpoint units with that tail); None: not declared -- the connector's
    resume_tail: Optional[int] = None
    ready_tail: Optional[int] = None
    #: whether resume's parts past ready have no ETA (the answer's no_eta; None: the directory did not say)
    wait_no_eta: Optional[bool] = None

    def end_unit(self, point: int) -> Tuple[Optional[int], int, Optional[int]]:
        """(the end whose window a resume at `point` reads, its end block, its own tail): the deeper end's when
        `point` is this answer's tail point (`resume`, or `ready` at it), else (None, point, ...) -- an exact end."""
        tail = (
            self.resume_tail
            if point == self.resume
            else self.ready_tail
            if point == self.ready
            else None
        )
        if self.unit is not None and point == self.resume:
            return self.unit, self.unit_end, tail
        return None, point, tail

    def on_gen(self, lo: int, hi: int) -> int:
        """Blocks of [lo, hi) the answer places on a generation rank (its HBM)."""
        return sum(max(0, min(hi, f + c) - max(lo, f)) for f, c, kind in self.segs if kind == "gen")


def end_tail(tail: int, end_block: int, computed_from: int) -> int:
    """A new end's own rewind tail: how many blocks below `end_block` its window snapshot can hold every point's
    window -- the connector's `tail`, but at most the blocks the request computes past `computed_from` (its resume
    point): it holds the window it resumed with and what it computes, never the windows below them."""
    return max(0, min(int(tail), int(end_block) - int(computed_from)))


def pool_resume(
    answer: LookupAnswer,
    last_block: int,
    *,
    rewind_blocks: int,
    fallback: bool = True,
    wait_budget_s: float = 2.0,
) -> Tuple[int, str]:
    """(end block, outcome): the point a request resumes at, from the directory's answer: `resume`, or `ready` when the
    parts of `resume` still landing are due later than the bind would wait for them -- an exact end unit, or a point
    inside a deeper end's rewind tail (`LookupAnswer.end_unit`). Mainline's rule on the window (`_find_prefix_hit`):
    an end at most `rewind_blocks` below the full-attention reach is "full" / "rewound"; an earlier one is taken only
    with `fallback` ("recovered")."""
    fa_end = min(int(answer.fa_blocks), int(last_block))
    end = int(answer.resume)
    if int(answer.ready) < end and (
        float(answer.wait_s) > float(wait_budget_s) or float(wait_budget_s) <= 0.0
    ):
        end = int(answer.ready)  # (a budget of 0: no wait at all -- CUT_BY_COST_ENV's miss)
    if end <= 0 or end > int(last_block):
        return 0, ("fa_miss" if fa_end <= 0 else "window_miss")
    if end >= fa_end - int(rewind_blocks):
        return end, ("full" if end >= fa_end else "rewound")
    if not fallback:
        return 0, "window_miss"
    return end, "recovered"


def block_runs(blocks) -> Tuple[Tuple[int, int], ...]:
    """Sorted, disjoint (first block, count) runs of a set of block ordinals -- the `used` field's form."""
    out: List[List[int]] = []
    for b in sorted({int(x) for x in blocks}):
        if out and out[-1][0] + out[-1][1] == b:
            out[-1][1] += 1
        else:
            out.append([b, 1])
    return tuple((first, count) for first, count in out)


def merge_runs(*runs: Sequence[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
    """The union of (first, count) runs, sorted and disjoint (touching runs join)."""
    out: List[List[int]] = []
    for first, count in sorted((int(f), int(c)) for rs in runs for f, c in rs if int(c) > 0):
        if out and first <= out[-1][0] + out[-1][1]:
            out[-1][1] = max(out[-1][1], first + count - out[-1][0])
        else:
            out.append([first, count])
    return tuple((first, count) for first, count in out)


def used_field(runs: Sequence[Tuple[int, int]]) -> List[List[int]]:
    """The wire form of `used`: [[first block, count], ...] ([] -- nothing came from the pool)."""
    return [[int(first), int(count)] for first, count in runs]


@dataclasses.dataclass(frozen=True)
class BoundPage:
    """One page a bind granted: its host grains, the writer's signature, moved or copied (2.2 rule 3). `block` is the
    chain block of a full-attention page and the page's index in the resumed end's window snapshot."""

    group: int
    block: int
    runs: Tuple[Grains, ...]
    sig: int
    move: bool = False


@dataclasses.dataclass(frozen=True)
class GenRead:
    """One `gen_reads` row of a bind answer: blocks [first, first + count) where the generation rank (instance, rank)
    holds them in its HBM, as its gen_end named them -- page index `pages[k]` of its full-attention pool for block
    first + k, of `generation` -- with their writers' signatures, under the bind's `grant` (a read count holds the
    pages until load_done)."""

    first: int
    count: int
    instance: str
    rank: int
    generation: int
    pages: Tuple[int, ...]
    sigs: Tuple[int, ...]
    grant: int = 0
    #: the answer's `gen_read_at` row (EGRESS_SCHEDULE_ENV): its pulls not before `start`, spread to end no earlier
    #: than `end` (this process's monotonic clock, from the answer's arrival); 0 / 0: unpaced
    start: float = 0.0
    end: float = 0.0


@dataclasses.dataclass(frozen=True)
class VictimRead:
    """Victim pages of a bind answer (victim.py): a `victim_reads` row -- full-attention blocks [first, first + count)
    -- or the `victim_win` -- the resumed end's window snapshot, page k at k (first 0) -- in lent KV pages of the
    context rank (instance, rank): page k in slot slots[k][0] of its layer group `group`, landed at generation
    slots[k][1]. Pulled through the landing pad like a GenRead; the mover reads every slot's generation word before and
    after the pages and keeps them only if both equal the answered one (I29): a slot its lender took back is a miss."""

    group: int
    first: int
    count: int
    instance: str
    rank: int
    slots: Tuple[Tuple[int, int], ...]
    sigs: Tuple[int, ...]
    grant: int = 0


@dataclasses.dataclass(frozen=True)
class WriteTarget:
    """Where something new of the request goes (the bind answer's `write` / `fa_write`): the directory's task and
    version, the end (window) or first block (full attention), and per page its grains."""

    task: int
    version: int
    first: int
    machine: str
    numa: int
    pages: Tuple[Tuple[Grains, ...], ...]

    @classmethod
    def of_window(cls, doc: Mapping[str, Any], grains_per_page: int) -> "WriteTarget":
        machine = str(doc["machine"])
        return cls(
            int(doc["task"]),
            int(doc["version"]),
            int(doc["end"]),
            machine,
            int(doc["numa"]),
            _pages(machine, doc["runs"], int(doc["pages"]), grains_per_page),
        )

    @classmethod
    def of_blocks(cls, row: Sequence[Any], grains_per_page: int) -> "WriteTarget":
        task, version, first, count, machine, numa, runs = row
        return cls(
            int(task),
            int(version),
            int(first),
            str(machine),
            int(numa),
            _pages(str(machine), runs, int(count), grains_per_page),
        )


def _pages(machine: str, runs, pages: int, grains_per_page: int) -> Tuple[Tuple[Grains, ...], ...]:
    """Per page its grain runs, of an object whose runs cover its pages back to back (protocol.split_pages)."""
    return tuple(
        tuple(Grains(machine, *(int(x) for x in r)) for r in page)
        for page in split_pages(runs, pages, grains_per_page)
    )


@dataclasses.dataclass
class BindAnswer:
    """What the loader takes from a bind: `status` ok (everything granted), short (a granted end below the asked one:
    some segment went since the lookup), wait_timeout (a segment did not land in time), gone / refused (the
    directory's definitive answer) or unknown (no answer in time)."""

    bind: int
    status: str
    fa: Dict[int, BoundPage] = dataclasses.field(default_factory=dict)  # by block
    win: Tuple[BoundPage, ...] = ()  # the resumed end's window snapshot, by page
    grants: Tuple[int, ...] = ()
    detail: str = ""
    waited_s: float = 0.0
    gen: Dict[int, Tuple[Any, int]] = dataclasses.field(
        default_factory=dict
    )  # block -> (GenRead | VictimRead, k)
    vwin: Optional[VictimRead] = None  # the window snapshot in a lender's lent pages


@dataclasses.dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: str = ""


@dataclasses.dataclass(frozen=True)
class LoadResult:
    ok: bool
    reoffer: bool = (
        False  # the request may be offered a prefix again (a fresh lookup may well serve it)
    )
    reason: str = ""
    pages: int = 0
    nbytes: int = 0
    readback_pages: int = 0


@dataclasses.dataclass(frozen=True)
class _BindReply:
    grant: int
    hit: int
    fa: Dict[int, BoundPage]
    win: Tuple[BoundPage, ...]
    wait: Optional[Tuple[int, float]]
    write: Optional[WriteTarget]
    fa_write: Tuple[WriteTarget, ...]
    gen: Tuple[GenRead, ...] = ()
    victim: Tuple[VictimRead, ...] = ()
    vwin: Optional[VictimRead] = None
    eta_s: Optional[float] = (
        None  # the directory's: every gen read of the grant covered (or the waited segment's)
    )
    eta_bytes: int = 0
    gen_at: Tuple[
        Tuple[float, float], ...
    ] = ()  # `gen_read_at`, aligned with `gen` (relative s from the answer)
    wait_reason: str = (
        ""  # what `wait`'s block waits for (its third element; "unknown" from an older directory)
    )
    #: `wait`'s fourth element: true -- the state has no ETA; false -- wait_s is its ETA; None: not said (older)
    wait_no_eta: Optional[bool] = None


# ---------------------------------------------------------------------------------------------------------------
# the directory


class DirectoryLink:
    """The one adapter between a context rank and the directory client (client.py: `request(op, payload, timeout_s=,
    **fields)` answers a dict with `status` and the payload under "payload" -- "unknown" when the directory did not
    answer in time, never "absent" -- and `send(op, payload, **fields)` never blocks). Every message shape this side
    sends or reads is here; protocol.FIELDS is the contract.

    - hello (one, at connect): role ctx, machine, numa, rank, fingerprint, layout (mover.layout_doc), name. Answer:
      exports {machine: arena export} (this machine's carries the rank areas, `rank_areas`), fa_group, win_group,
      fa_grains, win_grains. Pushed later: hello with the exports of a mover that joined. (The generation ranks'
      gen_sources go to the movers: a mover pulls their HBM for this rank, mover.NixlPullSource.)
    - lookup: rid, max_end; payload the chain. Answer: fa, host, resume, ready, wait_s (`parse_lookup`).
    - bind: rid, hit, from, win_pages, mode, blocks, max_new; payload the chain only when the directory forgot the
      request.
      Answer: grant, hit, reads, wait, win, write, fa_write; payload the writers' signatures (`parse_bind`).
    - load_done {rid, grant, used}; lost {rid, why, side ctx, drained}; copied {rid, tasks | failed | drained}
      (copy-mode FA writes, a window write given up -- failed first, drained in a message of its own: the directory
      reads drained before failed); verified {rid, ok false, error, meta {grants}} (a read-back that failed here:
      every object of those grants is suspect); handoff {rid, gen [instance, rank, unique_rid], blocks, loaded,
      signed_from, used, local, max_new} (whether the chain stays inclusive is the directory's: its bind prediction;
      `signed_from`, the block from which this writer signs every block: what it loaded, what its save dedupe left
      out and a save that found no ring grains are below it; `used`, the blocks its loads wrote, module doc).
    The mover's `sig` / `win_landed` / `verified` reach the directory from the mover itself."""

    def __init__(self, link, *, timeout_s: float = 1.0, hello: Optional[Mapping[str, Any]] = None):
        self._link = link
        self.timeout_s = float(timeout_s)
        self.hello: Dict[str, Any] = dict(
            hello if hello is not None else (getattr(link, "hello", None) or {})
        )
        self.exports: Dict[str, dict] = {}
        self.on_exports: Optional[Callable[[Mapping[str, dict]], None]] = None
        #: victim pages (TRTLLM_KV_POOL_VICTIM): the lender's messages, victim_move / victim_free (VictimLender.pushed)
        self.on_victim: Optional[Callable[[Mapping[str, Any]], bool]] = None
        #: CTX_COPY_ENV: the directory's `copy_done` (CtxPool._on_copy_done)
        self.on_copy_done: Optional[Callable[[Mapping[str, Any]], None]] = None
        self.counts = dict.fromkeys(
            ("requests", UNKNOWN, WAIT, GONE, REFUSED, "sent", "send_failed", "pushed"), 0
        )
        self._take_exports(self.hello)

    @classmethod
    def connect(
        cls, address: str, *, machine: str, timeout_s: float = 1.0, connect=None, **hello
    ) -> "DirectoryLink":
        """One connection with one hello (client.connect sends it with `hello`'s fields: fingerprint, layout, numa,
        rank, name; a refused hello raises client.DirectoryRefused). `connect`: a stand-in with client.connect's
        signature."""
        if connect is None:
            from . import client  # the directory client, written with the directory

            connect = client.connect
        lock = threading.Lock()
        box: List["DirectoryLink"] = []
        early: List[Tuple[dict, bytes]] = []

        def on_message(msg, payload=b""):
            with lock:
                target = box[0] if box else None
                if target is None:
                    early.append((dict(msg), payload))
                    return
            target.pushed(msg, payload)

        link = connect(address, "ctx", machine, on_message, **hello)
        out = cls(link, timeout_s=timeout_s)
        with lock:
            box.append(out)
            pending, early[:] = list(early), []
        for msg, payload in pending:
            out.pushed(msg, payload)
        return out

    def _take_exports(self, msg: Mapping[str, Any]) -> None:
        exports = {str(m): e for m, e in (msg.get("exports") or {}).items() if e}
        if exports:
            self.exports.update(exports)
            if self.on_exports is not None:
                self.on_exports(exports)

    def pushed(self, msg: Mapping[str, Any], payload: bytes = b"") -> None:
        """A message the directory sent on its own: the exports of a mover that joined, and with victim pages on the
        lender's victim_move / victim_free."""
        self.counts["pushed"] += 1
        if self.on_victim is not None and self.on_victim(msg):
            return
        if msg.get("op") == "copy_done" and self.on_copy_done is not None:
            self.on_copy_done(msg)
            return
        self._take_exports(msg)

    def request(self, op: str, payload: bytes = b"", **fields) -> Tuple[dict, bytes]:
        """(answer fields, answer payload); an answer without a known status is "unknown" (never "ok")."""
        self.counts["requests"] += 1
        reply = dict(self._link.request(op, payload, timeout_s=self.timeout_s, **fields) or {})
        body = bytes(reply.pop("payload", b"") or b"")
        status = reply.get("status")
        if status not in (OK, WAIT, GONE, REFUSED):
            reply["status"] = status = UNKNOWN
        if status != OK:
            self.counts[status] += 1
        return reply, body

    def request_async(
        self, op: str, callback: Callable[[dict, bytes], None], payload: bytes = b"", **fields
    ) -> None:
        """`request` without waiting: `callback(answer fields, answer payload)` -- the same shapes, "unknown" after
        timeout_s -- on the client's receiver thread. A link without request_async (a stand-in) is asked in place."""
        self.counts["requests"] += 1

        def done(answer) -> None:
            reply = dict(answer or {})
            body = bytes(reply.pop("payload", b"") or b"")
            status = reply.get("status")
            if status not in (OK, WAIT, GONE, REFUSED):
                reply["status"] = status = UNKNOWN
            if status != OK:
                self.counts[status] += 1
            callback(reply, body)

        ask = getattr(self._link, "request_async", None)
        if ask is None:
            done(self._link.request(op, payload, timeout_s=self.timeout_s, **fields))
        else:
            ask(op, payload, callback=done, timeout_s=self.timeout_s, **fields)

    def send(self, op: str, payload: bytes = b"", **fields) -> bool:
        self.counts["sent"] += 1
        if self._link.send(op, payload, **fields) is False:
            self.counts["send_failed"] += 1
            return False
        return True

    @staticmethod
    def parse_lookup(reply: Mapping[str, Any], now: float) -> LookupAnswer:
        segs = tuple((int(x[0]), int(x[1]), str(x[2])) for x in reply.get("segs") or ())
        opt = lambda k: None if reply.get(k) is None else int(reply[k])  # noqa: E731
        return LookupAnswer(
            max(0, int(reply.get("fa") or 0)),
            max(0, int(reply.get("host") or 0)),
            max(0, int(reply.get("resume") or 0)),
            max(0, int(reply.get("ready") or 0)),
            max(0.0, float(reply.get("wait_s") or 0.0)),
            OK,
            now,
            segs,
            opt("unit"),
            int(reply.get("unit_end") or 0),
            opt("resume_tail"),
            opt("ready_tail"),
            wait_no_eta=None if reply.get("no_eta") is None else bool(reply["no_eta"]),
        )

    @staticmethod
    def parse_bind(
        reply: Mapping[str, Any],
        payload: bytes,
        groups: Tuple[int, int],
        grains_per_page: Tuple[int, int],
    ) -> _BindReply:
        """The bind answer: per full-attention block its BoundPage (`reads` [[first, count, machine, numa, move,
        runs], ...], the runs covering the segment's pages back to back), the window snapshot's pages (`win` [end,
        machine, numa, pages, runs]), the blocks a generation rank's HBM holds (`gen_reads` [[first, count, instance,
        rank, generation, pages], ...], pages {group: page indices} as its gen_end named them: the full-attention
        group's are read), with victim pages on the blocks and window in lenders' lent pages (`victim_reads` [[first,
        count, instance, rank, [[slot, generation], ...]], ...], `victim_win` [end, instance, rank, [[slot,
        generation], ...]]), the signatures payload (8 B per granted FA block in `reads` order, then one per window
        page, then one per FA block in `gen_reads` order, then the victims': FA blocks, window pages), the write
        targets. `groups` / `grains_per_page`: (full
        attention, window). Raises ValueError on an answer that does not add up."""
        (fa_group, win_group), (fa_gpp, win_gpp) = groups, grains_per_page
        sigs = unpack_u64(payload)
        fa: Dict[int, BoundPage] = {}
        i = 0
        for first, count, machine, _numa, move, runs in reply.get("reads") or ():
            first, count = int(first), int(count)
            for k, page in enumerate(_pages(str(machine), runs, count, fa_gpp)):
                fa[first + k] = BoundPage(fa_group, first + k, page, sigs[i + k], bool(move))
            i += count
        win: Tuple[BoundPage, ...] = ()
        if reply.get("win"):
            _end, machine, _numa, pages, runs = reply["win"]
            win = tuple(
                BoundPage(win_group, k, page, sigs[i + k])
                for k, page in enumerate(_pages(str(machine), runs, int(pages), win_gpp))
            )
            i += int(pages)
        gen = []
        grant = int(reply.get("grant") or 0)
        for first, count, instance, rank, generation, by_group in reply.get("gen_reads") or ():
            first, count = int(first), int(count)
            pages = (by_group or {}).get(str(fa_group)) or ()
            if len(pages) != count:
                raise ValueError(
                    f"a gen_reads row of {count} blocks names {len(pages)} full-attention pages"
                )
            gen.append(
                GenRead(
                    first,
                    count,
                    str(instance),
                    int(rank),
                    int(generation),
                    tuple(int(x) for x in pages),
                    tuple(sigs[i : i + count]),
                    grant,
                )
            )
            i += count
        victim = []
        for first, count, instance, rank, slots in reply.get("victim_reads") or ():
            first, count = int(first), int(count)
            if len(slots) != count:
                raise ValueError(f"a victim_reads row of {count} blocks names {len(slots)} slots")
            victim.append(
                VictimRead(
                    fa_group,
                    first,
                    count,
                    str(instance),
                    int(rank),
                    tuple((int(a), int(b)) for a, b in slots),
                    tuple(sigs[i : i + count]),
                    grant,
                )
            )
            i += count
        vwin = None
        if reply.get("victim_win"):
            _end, instance, rank, slots = reply["victim_win"]
            n = len(slots)
            vwin = VictimRead(
                win_group,
                0,
                n,
                str(instance),
                int(rank),
                tuple((int(a), int(b)) for a, b in slots),
                tuple(sigs[i : i + n]),
                grant,
            )
            i += n
        if i != len(sigs):
            raise ValueError(f"{len(sigs)} signatures for {i} granted pages")
        wait = reply.get("wait")
        write = WriteTarget.of_window(reply["write"], win_gpp) if reply.get("write") else None
        fa_write = tuple(WriteTarget.of_blocks(row, fa_gpp) for row in reply.get("fa_write") or ())
        at = reply.get("gen_read_at") or ()
        if at and len(at) != len(gen):
            raise ValueError(f"gen_read_at has {len(at)} rows for {len(gen)} gen_reads rows")
        eta = reply.get("eta_s")
        return _BindReply(
            grant,
            int(reply.get("hit") or 0),
            fa,
            win,
            (int(wait[0]), float(wait[1])) if wait else None,
            write,
            fa_write,
            tuple(gen),
            tuple(victim),
            vwin,
            eta_s=None if eta is None else float(eta),
            eta_bytes=int(reply.get("eta_bytes") or 0),
            gen_at=tuple((float(a), float(d)) for a, d in at),
            wait_reason=(str(wait[2]) if len(wait) > 2 else "unknown") if wait else "",
            wait_no_eta=bool(wait[3]) if wait and len(wait) > 3 else None,
        )


# ---------------------------------------------------------------------------------------------------------------
# a rank's own grains: its signing ring and read-back check area (the mover's carve-out)


def carve_rank_areas(
    export: Mapping[str, Any],
    *,
    slots: int,
    ring_grains: int,
    check_grains: int,
    pad_grains: int = 0,
) -> dict:
    """The carve-out of the mover's export (mover.hello_export): per local rank slot (the rank's device index on its
    machine) a signing ring, a read-back check area and, with `pad_grains`, a landing pad for reads of a generation
    rank's HBM -- at the top of a NUMA node's last segments, slot s on node nodes[s * len(nodes) // slots]; the ring
    and the check area each inside one segment, the pad over as many as it takes. Returns {"reserved": runs,
    "rank_areas": {str(slot): {"ring": runs, "check": runs, "pad": runs}}} ([numa, segment, offset, count] runs) to
    merge into the export the mover sends at hello: the directory keeps `reserved` out of its free lists, and each
    rank finds its own areas in its machine's export (`rank_areas`, `rank_pad`)."""
    nodes = sorted(int(n) for n in export["numa"])
    gps = int(export["segment_bytes"]) // GRAIN_BYTES
    for name, count in (("ring", ring_grains), ("check", check_grains)):
        if not 0 < int(count) <= gps:
            raise ValueError(f"a {name} of {count} grains in segments of {gps}")
    top = {
        n: (len(export["numa"][str(n)]) - 1, gps) for n in nodes
    }  # (segment, first grain above the free part)
    reserved: List[List[int]] = []
    areas: Dict[str, Dict[str, List[List[int]]]] = {}

    def take(node: int, count: int, whole: bool, what: str) -> List[List[int]]:
        runs, left = [], count
        while left:
            seg, high = top[node]
            if high == 0 or (whole and high < left):
                seg, high = seg - 1, gps
            if seg < 0:
                raise ValueError(f"NUMA node {node} has no room for {what} of {count} grains")
            n = min(left, high)
            runs.append([node, seg, high - n, n])
            top[node] = (seg, high - n)
            left -= n
        return runs

    for slot in range(int(slots)):
        node = nodes[slot * len(nodes) // int(slots)]
        mine: Dict[str, List[List[int]]] = {}
        for name, count, whole in (
            ("ring", int(ring_grains), True),
            ("check", int(check_grains), True),
            ("pad", int(pad_grains), False),
        ):
            if count:
                mine[name] = take(node, count, whole, f"slot {slot}'s {name}")
                reserved += mine[name]
        areas[str(slot)] = mine
    return {"reserved": reserved, "rank_areas": areas}


def _slot_runs(export: Mapping[str, Any], slot: int, name: str) -> List[List[int]]:
    areas = (export.get("rank_areas") or {}).get(str(int(slot)))
    if not areas:
        raise ValueError(
            f"the arena export of {export.get('machine')} names no rank areas for slot {slot}: the "
            "mover's export needs its carve-out (ctx_side.carve_rank_areas)"
        )
    reserved = [[int(x) for x in r] for r in export.get("reserved") or ()]
    runs = [[int(x) for x in r] for r in areas.get(name) or ()]
    for numa, seg, off, count in runs:
        if not any(
            n == numa and s == seg and o <= off and off + count <= o + c for n, s, o, c in reserved
        ):
            raise ValueError(
                f"slot {slot}'s {name} run {[numa, seg, off, count]} is not reserved: the directory "
                "could hand those grains to another writer"
            )
    return runs


def rank_areas(export: Mapping[str, Any], slot: int) -> Tuple[List[List[int]], List[List[int]]]:
    """(ring runs, check runs) of local slot `slot`: `rank_areas[str(slot)]` of its machine's arena export, every run
    inside one of the export's `reserved` runs (the grains the directory never hands out, I1)."""
    return _slot_runs(export, slot, "ring"), _slot_runs(export, slot, "check")


def rank_pad(export: Mapping[str, Any], slot: int) -> List[List[int]]:
    """The landing pad runs of local slot `slot` (where reads of a generation rank's HBM land before the mover checks
    them); [] when the mover carved none."""
    return _slot_runs(export, slot, "pad")


class ReaderLimits(SourceLimits):
    """remote.SourceLimits for a context rank's loads: a generation machine's arena is read at most `gen_bps`
    (GEN_READ_BPS) times this process's share, any other machine's at the default machine budget. A machine is a
    generation machine when its arena export says machine_role "gen" (`note_exports`, fed with the hello reply's
    exports and the directory's later pushes -- always before anything is read from that machine)."""

    def __init__(self, local_machine: str, *, gen_bps: float = GEN_READ_BPS, **kw):
        super().__init__(local_machine, **kw)
        self.gen_bps = float(gen_bps)
        self.gen_machines: Set[str] = set()

    def note_exports(self, exports: Mapping[str, Mapping[str, Any]]) -> None:
        for machine, export in exports.items():
            machine = str(machine)
            if (
                machine != self.local_machine
                and (export or {}).get("machine_role") == "gen"
                and machine not in self.gen_machines
            ):
                self.gen_machines.add(machine)
                self.set_machine_bps(machine, self.gen_bps)

    def snapshot(self, top: int = 8) -> dict:
        """SourceLimits.snapshot, plus what the generation machines' reads booked and waited, summed (gen_bps each)."""
        snap = super().snapshot(top)
        with self._lock:
            rows = [r for m, r in self._by_machine.items() if m in self.gen_machines]
        snap["gen"] = {
            "machines": len(self.gen_machines),
            "bytes": int(sum(r[0] for r in rows)),
            "waits": int(sum(r[1] for r in rows)),
            "wait_s": round(sum(r[2] for r in rows), 3),
            "bps": self.gen_bps * self._share,
        }
        return snap


class GrainAllocator:
    """Grains of this machine's arena a rank writes on its own: its signing ring. `take(count)` prefers one
    contiguous run (2 grains for a full-attention page) and cuts a page across runs only when none is long enough;
    `give_back` returns runs (merged). Thread-safe."""

    def __init__(self, machine: str, runs: Sequence[Sequence[int]] = ()):
        self.machine = str(machine)
        self._lock = threading.Lock()
        self._free: List[List[int]] = []  # sorted [numa, segment, offset, count]
        self.grains = 0
        self.add(runs)

    def add(self, runs: Sequence[Sequence[int]]) -> None:
        rows = [[int(r[0]), int(r[1]), int(r[2]), int(r[3])] for r in runs if int(r[3]) > 0]
        if not rows:
            return
        with self._lock:
            merged: List[List[int]] = []
            for row in sorted(self._free + rows):
                last = merged[-1] if merged else None
                if (
                    last is not None
                    and last[0] == row[0]
                    and last[1] == row[1]
                    and last[2] + last[3] >= row[2]
                ):
                    if last[2] + last[3] > row[2]:
                        raise ValueError(f"grains {row} overlap free grains {last}")
                    last[3] += row[3]
                else:
                    merged.append(list(row))
            self._free = merged
            self.grains = sum(r[3] for r in merged)

    def give_back(self, runs: Sequence[Grains]) -> None:
        self.add([[g.numa, g.segment, g.offset, g.count] for g in runs])

    def take(self, count: int) -> Optional[Tuple[Grains, ...]]:
        count = int(count)
        with self._lock:
            if count <= 0 or self.grains < count:
                return None
            for row in self._free:
                if row[3] >= count:
                    got = (Grains(self.machine, row[0], row[1], row[2], count),)
                    row[2] += count
                    row[3] -= count
                    break
            else:  # fragmented: the page takes several runs (the mover and the copies stream over them in order)
                got, left = [], count
                for row in self._free:
                    n = min(left, row[3])
                    got.append(Grains(self.machine, row[0], row[1], row[2], n))
                    row[2] += n
                    row[3] -= n
                    left -= n
                    if not left:
                        break
                got = tuple(got)
            self._free = [r for r in self._free if r[3] > 0]
            self.grains -= count
            return got

    def free_grains(self) -> int:
        with self._lock:
            return self.grains


# ---------------------------------------------------------------------------------------------------------------
# the hand-off table


class HandoffTable:
    """The generation peers of the requests this process sends (spec A.5): `_add_req_info` (transfer.py) copies
    `instance_name / instance_rank / unique_rid` here before `TxSession.close` -> `clear_session` deletes them;
    `release_transfer` takes them for `handoff`. Bounded: past `cap` requests the oldest is forgotten (counted; a
    generation-first broadcast leaves entries on ranks that never send)."""

    def __init__(self, cap: int = 65536):
        self.cap = int(cap)
        self._lock = threading.Lock()
        self._peers: "OrderedDict[int, Dict[int, Tuple[str, int, int]]]" = OrderedDict()
        self.counts = {"noted": 0, "taken": 0, "dropped": 0}

    def note(
        self,
        unique_rid: int,
        instance_name: str,
        instance_rank: int,
        peer_rid: Optional[int] = None,
    ) -> None:
        with self._lock:
            row = self._peers.get(int(unique_rid))
            if row is None:
                row = self._peers[int(unique_rid)] = {}
                while len(self._peers) > self.cap:
                    self._peers.popitem(last=False)
                    self.counts["dropped"] += 1
            row[int(instance_rank)] = (
                str(instance_name),
                int(instance_rank),
                int(unique_rid if peer_rid is None else peer_rid),
            )
            self.counts["noted"] += 1

    def take(self, unique_rid: Optional[int]) -> List[Tuple[str, int, int]]:
        if unique_rid is None:
            return []
        with self._lock:
            row = self._peers.pop(int(unique_rid), None)
        if row is None:
            return []
        self.counts["taken"] += 1
        return [row[k] for k in sorted(row)]

    def forget(self, unique_rid: Optional[int]) -> None:
        if unique_rid is not None:
            with self._lock:
                self._peers.pop(int(unique_rid), None)

    def __len__(self) -> int:
        with self._lock:
            return len(self._peers)


_HANDOFF = HandoffTable()
_ACTIVE: Optional["CtxPool"] = None
_GATES: "weakref.WeakSet" = weakref.WeakSet()


def handoff_table() -> HandoffTable:
    """The process's hand-off table (exists before the pool does: a peer's request info can arrive first)."""
    return _HANDOFF


def chain_key(kv_cache_manager, request) -> Optional[Tuple[Any, Any, int]]:
    """(reuse scope, prompt tokens, full blocks) of a context request's chain as KVCacheManagerV2 committed it
    (try_commit_blocks: the request's ReuseScope -- lora task, the salt of its cache_salt -- and its augmented prompt
    tokens), to walk the reuse tree with once the request is gone (increment 2's tree sample): the tokens are copied
    (the manager's view dies with the request). None while the manager commits nothing (block reuse off, a manager
    that does not publish reuse, a dummy request), for a prompt without a full block, or a manager without those
    helpers. Executor thread, at the hand-off."""
    if (
        not getattr(kv_cache_manager, "enable_block_reuse", False)
        or not getattr(kv_cache_manager, "_can_publish_block_reuse", True)
        or getattr(request, "is_dummy_request", False)
    ):
        return None
    source = getattr(kv_cache_manager, "_reuse_token_source", None)
    augment = getattr(kv_cache_manager, "_augment_tokens_for_block_reuse", None)
    salt = getattr(kv_cache_manager, "_derive_reuse_salt", None)
    tokens_per_block = int(getattr(kv_cache_manager, "tokens_per_block", 0) or 0)
    if not (callable(source) and callable(augment) and callable(salt)) or tokens_per_block <= 0:
        return None
    prompt = int(getattr(request, "prompt_len", 0) or 0)
    whole = source(request)
    tokens = augment(whole, request, start=0, end=prompt)
    blocks = len(tokens) // tokens_per_block
    if blocks <= 0:
        return None
    if isinstance(
        tokens, (list, tuple)
    ):  # a list's slice is a copy already; the whole list, or a tuple, is not
        tokens = tokens if isinstance(tokens, list) and tokens is not whole else list(tokens)
    else:  # the C++ backend's numpy view (its slice is a view too)
        tokens = tokens.copy()
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        ReuseScope,
    )  # the scope type create_kv_cache took

    return (
        ReuseScope(
            lora_id=getattr(request, "lora_task_id", None),
            salt=salt(getattr(request, "cache_salt", None)),
        ),
        tokens,
        blocks,
    )


def host_prefix_batches(lengths: Sequence[int]) -> List[List[int]]:
    """The sample's chains (their lengths, each at most HOST_PREFIX_BLOCKS) as host_prefix queries, in order: indices
    of at most HOST_PREFIX_CHAINS chains and HOST_PREFIX_BLOCKS blocks together each -- the directory answers each on
    its one serving thread, so a query's walk stays bounded (2a: one query of ~45k blocks took 2.7 ms there)."""
    out: List[List[int]] = []
    blocks = 0
    for i, n in enumerate(lengths):
        if not out or len(out[-1]) >= HOST_PREFIX_CHAINS or blocks + n > HOST_PREFIX_BLOCKS:
            out.append([])
            blocks = 0
        out[-1].append(i)
        blocks += n
    return out


def copy_key(kv_cache_manager, request, fa_group: int) -> Optional[Tuple[Any, Any, int, Any]]:
    """CTX_COPY_ENV (increment 8), at the hand-off on the executor thread: (reuse scope, prompt tokens, full blocks,
    the FA group's base pages of those blocks -- a copy, -1 where a block has none) of a context request's chain,
    what the readable copy's payload and its reuse-tree priority need; None as `chain_key`, or once the request's
    cache is gone. A base page is the slot of the FA pool group's generation words."""
    key = chain_key(kv_cache_manager, request)
    if key is None:
        return None
    kv_cache_map = getattr(kv_cache_manager, "kv_cache_map", None)
    cache = kv_cache_map.get(request.py_request_id) if kv_cache_map is not None else None
    if cache is None:
        return None
    pages = np.array(cache.get_base_page_indices(int(fa_group)), dtype=np.int64)[: key[2]]
    return key[0], key[1], key[2], pages


def active() -> Optional["CtxPool"]:
    """This process's context pool once its worker registered the layout, else None."""
    return _ACTIVE


def gates_holding() -> int:
    """Requests this process's send gates hold for their verdict: their pages come back when it does (bounded by
    the verify timeout), which the V2 scheduler's deadlock detector counts as pages on their way back."""
    return sum(gate.holding() for gate in list(_GATES))


def held_rids() -> Set[int]:
    """The pool request ids every send gate of the process holds now (take_bad_verdicts leaves them to the gate)."""
    out: Set[int] = set()
    for gate in list(_GATES):
        out.update(gate.held_rids())
    return out


# ---------------------------------------------------------------------------------------------------------------
# the context rank's pool


class Timeline:
    """TIMELINE_ENV: one request's pool life on this rank, in the pool's clock (monotonic) from its arrival here --
    the first lookup the scheduler's gate or the connector queued (`t0`; `wall`: the epoch then, to line ranks up).
    The executor thread only notes times (`mark`, a float into a dict) and counts; the pool's directory thread writes
    the line (`line`) once the request's life here ended -- its hand-off, its release, its state dropped. Marks, in a
    life's order: lookup_sent, lookup_answer (the lookup thread), admission (its first note_unit or bind: the
    connector saw its allocation), bind_sent, bind_wait (the first `wait`: its end still landing), bind_reply (the
    final answer; the directory thread), first_scheduled (the scheduler's admission note), first_pass / last_pass
    (its passes' copy-on-save), verdict (its load's read-back verdict), ctx_done (the send gate's first question:
    its context finished), handoff (executor), handoff_sent (the directory thread sent it), schedulable (the
    connector resumed it after its load), end. `loads`: each load (the loader thread) with its start, bind_ready,
    issue (its copies submitted), copied (seen done), done (its read-back's copies ran too), schedulable, and with
    the loader's GPU stamps gpu_wait_ms (issue to the first byte: the wait for the pages' previous owner) and
    gpu_copy_ms; gen_s, its pages and bytes by source -- local (this machine's host arena), remote (another
    machine's), gen (a generation rank's HBM through the landing pad) -- ok and why not. `held`: passes the
    scheduler held it, by its reason (page_refused, started_bound, token_budget, ...), and when first and last.
    `cuts` (CUT_BY_COST_ENV, in the line only when any): each failed load's cut, [block, reason] -- where its restart
    resumes at most."""

    __slots__ = (
        "t0",
        "wall",
        "marks",
        "loads",
        "held",
        "held_first",
        "held_last",
        "binds",
        "bind_waits",
        "bind_status",
        "passes",
        "restarts",
        "end",
        "isl",
        "cuts",
    )

    def __init__(self, t0: float, wall: float):
        self.t0, self.wall = t0, wall
        self.marks: Dict[str, float] = {}
        self.loads: List[dict] = []
        self.held: Dict[str, int] = {}
        self.held_first = self.held_last = None
        self.binds = self.bind_waits = self.passes = self.restarts = 0
        self.bind_status = ""
        self.end = ""
        self.isl: Optional[int] = None
        self.cuts: List[List[Any]] = []

    def mark(self, name: str, now: float, first: bool = True) -> None:
        if not (first and name in self.marks):
            self.marks[name] = now - self.t0

    def line(self, st: "_Req", rank: int, machine: str, tokens_per_block: int) -> dict:
        r = lambda x: None if x is None else round(float(x), 4)  # noqa: E731
        return {
            "rid": st.rid,
            "drid": st.drid,
            "rank": rank,
            "machine": machine,
            "wall": round(self.wall, 3),
            "isl": self.isl,
            "isl_blocks": st.blocks,
            "tpb": tokens_per_block,
            "end": self.end,
            "t": {k: r(v) for k, v in sorted(self.marks.items(), key=lambda kv: kv[1])},
            "binds": self.binds,
            "bind_waits": self.bind_waits,
            "bind_status": self.bind_status,
            "loads": [
                {k: (r(v) if isinstance(v, float) else v) for k, v in load.items()}
                for load in self.loads
            ],
            "held": dict(self.held),
            "held_first": r(self.held_first),
            "held_last": r(self.held_last),
            "passes": self.passes,
            "restarts": self.restarts,
            **({"cuts": self.cuts} if self.cuts else {}),
        }


@dataclasses.dataclass(eq=False)
class _Req:
    rid: int  # the connector's request id (this rank's key)
    urid: Optional[int]  # the disaggregated request id
    drid: str  # the directory's request id (`rid` on the wire)
    chain: bytes  # the prompt's chain hashes, HASH_BYTES each, from block 0 (the lookup's payload)
    max_end: int
    max_new: Optional[int] = None  # the request's maximum new tokens (every bind carries it)
    index: Optional[Dict[bytes, int]] = None
    answer: Optional[LookupAnswer] = None
    queued: bool = False  # a lookup is queued or in flight
    asked_at: float = 0.0
    early: bool = False  # EARLY_LOOKUP_ENV: looked up from the waiting queue, before it was bound (`early_lookup`)
    early_checked: bool = (
        False  # the bound request's chain was checked against the early one (its first gate)
    )
    unknown: int = 0  # consecutive unanswered lookups
    #: CUT_BY_COST_ENV (and the egress schedule's give-up): the current bind's cut (block, reason, held: this rank gave
    #: the wait up -- its lookups resume at most at the block at once), taken by its failed load; the restarts after
    #: cuts (kept across restarts, like max_end); `cut_last`: the last failed load was a cut (its restart progresses)
    cut: Optional[Tuple[int, str, bool]] = None
    cut_restarts: int = 0
    cut_last: bool = False
    noneta_waited: bool = False  # the current bind waited for a state without an ETA (counted once)
    #: the full-attention blocks a commit rebased after the pool's books named their page (`note_rebased`; this run)
    rebased: Set[int] = dataclasses.field(default_factory=set)
    #: FA_AHEAD_ENV: the end of the FA write targets it has (planned), an ask for more in flight, and no more asks
    #: (the directory said done, or an ask failed: the rest is its generation rank's)
    fa_planned_end: int = 0
    fa_more_inflight: bool = False
    fa_more_stop: bool = False
    win_reasks: int = (
        0  # WIN_REASK_ENV: write-only binds sent for a missing window target (this run)
    )
    win_cause: str = (
        ""  # why its window is not whole: the first give-up's cause (win_given_up_<cause>)
    )
    # the new end (the chain's last block) and its window snapshot's blocks, in snapshot order (note_unit)
    end_block: Optional[int] = None
    win_blocks: Tuple[int, ...] = ()
    win_tail: Optional[int] = (
        None  # that snapshot's own rewind tail (note_unit's `tail`; the bind's win_tail)
    )
    win_slot: Dict[int, int] = dataclasses.field(default_factory=dict)
    # the current bind: a load's (hit > 0) or the write-only one of a request without a load (hit 0)
    bind_id: int = 0
    bind_job: Optional[dict] = None
    bind_load: bool = False
    bind_answer: Optional[BindAnswer] = None
    bind_event: threading.Event = dataclasses.field(default_factory=threading.Event)
    bind_started: float = 0.0
    fa_pages: Dict[int, BoundPage] = dataclasses.field(default_factory=dict)
    win_pages: Tuple[BoundPage, ...] = ()
    gen_reads: List[Any] = dataclasses.field(
        default_factory=list
    )  # GenRead and full-attention VictimRead rows
    #: LOAD_LIVENESS_ENV (kept across its restarts): when its first load started, its pulls left unanswered by source,
    #: and per grant the sources its load could not read ((kind, source) -> [why, [[first, count], ...]]), sent once
    #: with that grant's load_done
    load_first_at: float = 0.0
    unanswered: Dict[str, int] = dataclasses.field(default_factory=dict)
    #: `keep_loaded_sigs` (the reference arm's evidence): its last load's page signatures, (group, page) -> signature
    loaded_sigs: Optional[Dict[Tuple[int, int], int]] = None
    unreadable: Dict[int, Dict[Tuple[str, str], list]] = dataclasses.field(default_factory=dict)
    vwin: Optional[VictimRead] = None  # the window snapshot in a lender's lent pages (victim pages)
    snapshot: Tuple[int, ...] = ()  # the resumed end's window snapshot blocks, in snapshot order
    snapshot_slot: Dict[int, int] = dataclasses.field(default_factory=dict)
    grants: List[int] = dataclasses.field(
        default_factory=list
    )  # each goes back once, with load_done
    grants_done: Set[int] = dataclasses.field(default_factory=set)
    load_started: bool = False
    loaded: bool = False
    loaded_end: int = 0  # the hand-off's `loaded`: blocks [0, loaded_end) loaded and used
    readbacks: int = 0  # posted and unanswered
    readback_posting: bool = False  # the loader is still posting this load's read-backs
    readback_at: float = 0.0  # when its read-back started (perf_counter), until its verdict
    verify_deadline: float = 0.0
    verdict: Optional[Verdict] = None
    verdict_told: bool = False  # LANDED_AFTER_H2D_ENV: its final verdict is in take_bad_verdicts / take_good_verdicts
    #: LANDED_AFTER_H2D_ENV: what its save passes would publish -- ring sign tasks, its whole window, its FA write
    #: tasks -- held until its verdict is good and its in-pass landing (`landing`: the ticket's outcome, True landed /
    #: False failed / None pending) landed; dropped if either went bad
    deferred: Optional["_Pass"] = None
    landing: Optional[Callable[[], Optional[bool]]] = None
    # where the new end's window snapshot and (copy mode) new full-attention blocks go, and how far they are
    write: Optional[WriteTarget] = None
    write_final: bool = False  # the binds are over and no write target came: none will
    write_event: threading.Event = dataclasses.field(default_factory=threading.Event)
    win_written: Set[int] = dataclasses.field(
        default_factory=set
    )  # snapshot pages whose copies are queued
    win_done: bool = False  # the window's sign task went out, or the window was given up
    win_given_up: bool = False
    fa_writes: Tuple[WriteTarget, ...] = ()
    fa_slot: Dict[int, Tuple[int, int]] = dataclasses.field(
        default_factory=dict
    )  # block -> (target, page)
    fa_written: Dict[int, Set[int]] = dataclasses.field(
        default_factory=dict
    )  # target -> pages queued
    fa_reported: Set[int] = dataclasses.field(default_factory=set)
    # this rank's copies and signings that may still touch the request's directory grains (drained = both 0)
    writes_inflight: int = 0
    signs_inflight: int = 0
    drain: Set[int] = dataclasses.field(
        default_factory=set
    )  # tasks to report drained once nothing is in flight
    end_reason: str = ""
    lost_sent: bool = False
    handed: bool = False
    #: the lowest full-attention block a pass of this request gave this writer to sign (None: none) -- what its
    #: save dedupe left out (owned at its lookup) and what it loaded are below it -- and the highest one whose save
    #: found no ring grains this run (never signed): the hand-off's `signed_from` is above both
    signed_low: Optional[int] = None
    unsigned_top: Optional[int] = None
    #: load-is-move (M4): the `move` pages its loads wrote (a bound page it served from its own reuse tree is not
    #: one), whether a prefill pass of it ran, and whether its `moved` went (its pages are the one copy of those
    #: blocks from then on)
    move_blocks: int = 0
    computed: bool = False
    moved_sent: bool = False
    #: the full-attention blocks its loads wrote from the pool (host, generation and device reads), as (first, count)
    #: runs -- the last load's (`load_done`'s `used`) and every load's of this run (`moved`'s and the hand-off's):
    #: never a block it served from its own reuse tree or computed, so the directory moves or hands over only these
    #: (a bind grants [0, hit), the scheduler loads only [first, hit))
    used_pass: Tuple[Tuple[int, int], ...] = ()
    used: Tuple[Tuple[int, int], ...] = ()
    #: where this run's prefill starts, below it the rank's own reuse tree: its first bind's `first` (the scheduler's
    #: load start), else the first `computed_from` note_unit was told (a request without a load) -- None: not told
    #: (the hand-off's `local` is then left out)
    local_first: Optional[int] = None
    computed_from: Optional[int] = None
    #: the full-attention blocks this run's loads wrote, by where they were read (POOL_TOKEN_SOURCES; each block
    #: once): its hand-off's tokens_pool_<source>
    pool_blocks: Dict[str, int] = dataclasses.field(default_factory=dict)
    #: LANDED_AFTER_H2D_ENV: what its passes published while its verdict was pending (guard 1's tripwire, per request):
    #: a bad verdict after it makes them guard_poisoned_signs -- computed over pages that were not the truth, signed
    early_published: int = 0
    tl: Optional[Timeline] = None  # TIMELINE_ENV: its timeline (None while off)

    @property
    def blocks(self) -> int:
        return len(self.chain) // HASH_BYTES

    def ordinal(self, block_hash: bytes) -> Optional[int]:
        if self.index is None:
            c, n = self.chain, HASH_BYTES
            self.index = {c[i * n : (i + 1) * n]: i for i in range(len(c) // n)}
        return self.index.get(bytes(block_hash))

    def tasks(self) -> List[int]:
        """The directory's write tasks of this request (its window, its copy-mode FA blocks)."""
        return ([self.write.task] if self.write is not None else []) + [
            t.task for t in self.fa_writes
        ]


@dataclasses.dataclass(eq=False)
class _SignTask:
    st: _Req
    group: int
    pages: List[Tuple[Grains, ...]]
    meta: dict
    version: int = 0
    ring: bool = (
        True  # the rank's own ring (given back once signed) or the request's window write target
    )


@dataclasses.dataclass(eq=False)
class _Pass:
    """One snapshot's copies and what follows once they ran."""

    signs: List[
        _SignTask
    ]  # full-attention ring ranges, one per contiguous block range of a request
    holders: List[
        _Req
    ]  # requests the pass wrote for: one write in flight each until the copies ran
    windows: List[_Req]  # requests whose window snapshot is whole with this pass: it is signed next
    fa_tasks: List[
        Tuple[_Req, int]
    ]  # copy mode: (request, fa_write task) whose pages are all in with this pass
    touched: List[
        Tuple[_Req, List[int]]
    ]  # (request, its fa_write targets) the pass wrote window or FA pages of
    write_deadline: Optional[float] = None  # until when the pass waits for write targets not in yet
    poisoned: bool = (
        False  # its ordering failed: its copies may read reused pages, nothing of it is used
    )
    nbytes: int = 0  # what its copies move
    queued_at: float = (
        0.0  # when they were queued (perf_counter): its in-pass save time ends when they ran
    )


class CtxPool:
    """A context rank's pool (see the module doc). The executor thread calls `pending`, `answer`, `bind`,
    `note_unit`, `snapshot`, `release`, `handoff`, `verdict` (none of them talks to the directory: they fill queues,
    `snapshot` waits a bounded moment for a write target); loader threads call `load`; the lookup, directory and
    save-completer threads (`threads=True`) or a test's `pump_*` / `complete_saves` calls do the rest.

    `layout`: this rank's PoolLayout (one full-attention and one window group, the directory's). `device_regions(group,
    page_index)`: the page's device byte ranges in region order. `local_arena`: this machine's arena as this process
    maps it (copy-engine access); `arenas`: `remote.RemoteArenas` (this machine's set_local). `mover`: has
    `post(header, payload, on_result)` (`mover.MoverLink`). `load_copiers`: one `remote.BatchCopier` per loader
    thread; `save_copier`: the copy-on-save stream's. `ring` / `check`: this rank's grain runs of this machine
    (`rank_areas`). `limits`: the load copiers' ReaderLimits (told each machine's role from its export), if any.
    `pad`: this rank's landing pad runs (`rank_pad`): this machine's mover pulls a bind's gen_reads (a generation
    rank's HBM) into it and checks them there (`pull` tasks); without a pad, or a mover that pulls, such a load fails
    and the request recomputes."""

    def __init__(
        self,
        *,
        directory: DirectoryLink,
        mover,
        layout: PoolLayout,
        machine: str,
        rank: int,
        local_arena,
        arenas,
        device_regions: Callable[[int, int], Sequence[Tuple[int, int]]],
        load_copiers: Sequence[Any],
        save_copier,
        ring: Sequence[Sequence[int]] = (),
        check: Sequence[Sequence[int]] = (),
        mode: str = "unique",
        readback: float = 1.0,
        tunables: Optional[CtxTunables] = None,
        threads: bool = True,
        clock: Callable[[], float] = time.monotonic,
        limits: Optional[ReaderLimits] = None,
        pad: Sequence[Sequence[int]] = (),
        load_is_move: bool = False,
        timeline: bool = False,
        lender=None,
        landed_after_h2d: Optional[bool] = None,
        ctx_copy: Optional[bool] = None,
        load_liveness: Optional[bool] = None,
        save_async: bool = False,
        save_thread_init: Optional[Callable[[], None]] = None,
        plan_numpy: bool = False,
    ):
        from .remote import RegionPool

        if mode not in ("copy", "unique"):
            raise ValueError(f"pool mode {mode!r}: copy | unique")
        if not 0.0 <= float(readback) <= 1.0:
            raise ValueError(f"read-back share {readback}: in [0, 1]")
        if len(layout.fa_groups) != 1 or len(layout.window_groups) != 1:
            raise ValueError(
                f"the pool's end units need one full-attention and one window layer group, not "
                f"{layout.fa_groups} / {layout.window_groups}"
            )
        self.directory = directory
        self.mover = mover
        self.layout = layout
        self.machine = str(machine)
        self.rank = int(rank)
        self.local_arena = local_arena
        self.arenas = arenas
        self.device_regions = device_regions
        self.load_copiers = list(load_copiers)
        self.save_copier = save_copier
        self.mode = mode
        self.readback = float(readback)
        self.load_is_move = (
            bool(load_is_move) and mode == "unique"
        )  # M4 (LOAD_IS_MOVE_ENV): `moved`, see the doc
        self.timeline = bool(timeline)  # TIMELINE_ENV: each request's Timeline, its line at its end
        #: LANDED_AFTER_H2D_ENV (the worker reads it: in-pass loads need it): a load lands once its H2D ran, its
        #: read-back goes on behind it, and the verdict's guards hold (see the env's doc)
        self.landed_after_h2d = (
            os.environ.get(LANDED_AFTER_H2D_ENV, "0").strip() == "1"
            if landed_after_h2d is None
            else bool(landed_after_h2d)
        )
        self._bad_verdicts: List[
            int
        ] = []  # LANDED_AFTER_H2D_ENV: final verdicts not taken yet (take_*_verdicts)
        self._good_verdicts: List[int] = []
        self._parked: Set[int] = (
            set()
        )  # requests whose deferred publication waits for its landing's outcome
        self._timeout_scan_at = (
            0.0  # take_bad_verdicts' next look for read-backs past the verify timeout
        )
        #: CTX_COPY_ENV (increment 8): the hand-off's readable copy -- "new" until `start_copy` published its source,
        #: then "on" (or "off": no source, no copy); see `start_copy`
        self.ctx_copy = (
            os.environ.get(CTX_COPY_ENV, "0").strip() == "1" if ctx_copy is None else bool(ctx_copy)
        )
        #: LOAD_LIVENESS_ENV: a load through the landing pad never loops (see the env's doc)
        self.load_liveness = (
            os.environ.get(LOAD_LIVENESS_ENV, "0").strip() == "1"
            if load_liveness is None
            else bool(load_liveness)
        )
        self._src_unanswered: Dict[
            str, int
        ] = {}  # source -> its pulls left unanswered in a row (this rank)
        self._retired: Dict[
            str, List[dict]
        ] = {}  # source -> its pieces whose pad slices are retired
        self.pad_fence = os.environ.get(PAD_FENCE_ENV, "0").strip() == "1"  # reserved (see the env)
        self._fence_pending: Set[str] = set()  # sources a fence_source is out for
        self._below_floor = (
            False  # the pad's usable slices are below its floor (logged once each time)
        )
        #: pad slices back in use after carrying a read that was answered late or unsafe (its late write could land in
        #: the next owner's bytes): a pad check mismatch on one is counted false_mismatch_void (suspected) -- a good
        #: object the directory may void for it; with LOAD_LIVENESS_ENV's retirement it should stay ~0
        self._pad_once_retired: Set[int] = set()
        #: the reference arm's evidence (mooncake_store worker): each load keeps the signatures its read-back checks
        #: the landed pages against, for the comparison's classes (`loaded_sigs`)
        self.keep_loaded_sigs = False
        self.copy_state = "new" if self.ctx_copy else "off"
        self.copy_source: Optional[dict] = None
        self.copy_source_factory: Optional[Callable[..., Any]] = (
            None  # start_ctx_pool's (a NixlGenSource)
        )
        self._copy_manager = None
        self._copy_words = (
            None  # the FA pool group's generation words (a numpy view of the manager's)
        )
        #: rid -> (lower at, reuse scope, tokens, blocks): copies raised to CTX_COPY_HIGH, not lowered yet
        self._copies: "OrderedDict[int, Tuple[float, Any, Any, int]]" = OrderedDict()
        self._copy_done: Deque[str] = (
            deque()
        )  # the directory's copy_done rids (its thread), for the executor's gap
        #: the rewind tail its lookups carry and the window below a point (blocks; `set_rewind_tail`, from the
        #: connector), 0 with REWIND_TAIL_ENV=0; binds of a point inside a deeper end's tail, by how far below that end
        self.rewind_tail = self.rewind_window = self._connector_tail = 0
        self._rewind_tail_on = os.environ.get(REWIND_TAIL_ENV, "1").strip() != "0"
        self._rollback_depth = dict.fromkeys(
            [f"le_{b}" for b in ROLLBACK_BUCKETS] + [f"over_{ROLLBACK_BUCKETS[-1]}"], 0
        )
        self.tun = tunables or CtxTunables()
        self._clock = clock
        self.tokens_per_block = int(layout.tokens_per_block)
        self.fa_group = int(layout.fa_groups[0])
        self.win_group = int(layout.window_groups[0])
        #: the blocks below a point its window reads (the tree sample's window split)
        self._win_reach = int(layout.group(self.win_group).window or 0) // max(
            1, int(layout.tokens_per_block)
        )
        self._gpp = {g.group_id: grains_for(g.page_bytes) for g in layout.groups}
        self._page_bytes = {g.group_id: int(g.page_bytes) for g in layout.groups}
        hello = directory.hello
        theirs = (
            hello.get("fa_group", self.fa_group),
            hello.get("win_group", self.win_group),
            hello.get("fa_grains", self._gpp[self.fa_group]),
            hello.get("win_grains", self._gpp[self.win_group]),
        )
        ours = (self.fa_group, self.win_group, self._gpp[self.fa_group], self._gpp[self.win_group])
        if tuple(int(x) for x in theirs) != ours:
            raise ValueError(
                f"the directory's (fa group, window group, fa grains, window grains) {theirs} are not "
                f"this layout's {ours}"
            )
        self.ring = GrainAllocator(self.machine, ring)
        self.limits = limits
        self.lender = lender  # victim pages (victim_lender.VictimLender), ticked by note_iteration; None: lends nothing
        if lender is not None:
            directory.on_victim = lender.pushed
        self._remote_logged = False
        directory.on_exports = self._on_exports
        self._on_exports(dict(directory.exports))
        self._check_rows: Dict[
            int, Tuple[int, int, int]
        ] = {}  # region index -> (numa, segment, first grain)
        regions = []
        page_grains = max(self._gpp.values())  # a slice holds at least one page of every group
        per = max(page_grains, int(self.tun.check_region_bytes) // GRAIN_BYTES)
        self.check_grains_unused = 0
        for numa, seg, off, count in check:
            for first in range(int(off), int(off) + int(count), per):
                n = min(per, int(off) + int(count) - first)
                if (
                    n < page_grains
                ):  # the run's tail: no page fits, a read-back there would overrun the slice
                    self.check_grains_unused += n
                    continue
                g = Grains(self.machine, int(numa), int(seg), first, n)
                self._check_rows[len(regions)] = (int(numa), int(seg), first)
                regions.append((local_arena.address(g), n * GRAIN_BYTES))
        if self.readback > 0 and not regions:
            raise ValueError(
                f"read-back share {self.readback} with no check area slice of {page_grains} grains"
            )
        self.check = RegionPool(regions, self.load_copiers)
        # the landing pad: pulls of a gen rank's HBM land in slices of one piece each, checked there before any H2D
        self._pad_rows: Dict[int, Tuple[int, int, int]] = {}
        pad_regions = []
        fa_gpp = self._gpp[self.fa_group]
        per = max(fa_gpp, int(self.tun.gen_piece_bytes) // GRAIN_BYTES)
        for numa, seg, off, count in pad:
            for first in range(int(off), int(off) + int(count), per):
                n = min(per, int(off) + int(count) - first)
                if n >= fa_gpp:
                    self._pad_rows[len(pad_regions)] = (int(numa), int(seg), first)
                    pad_regions.append(
                        (
                            local_arena.address(
                                Grains(self.machine, int(numa), int(seg), first, n)
                            ),
                            n * GRAIN_BYTES,
                        )
                    )
        self.pad = RegionPool(pad_regions, self.load_copiers)
        self._pad_bytes = min(
            (n for _a, n in pad_regions), default=0
        )  # the smallest slice: what a piece may hold
        self._lock = threading.Condition()
        self._req: "OrderedDict[int, _Req]" = OrderedDict()
        self._tombstones: "OrderedDict[int, None]" = OrderedDict()
        self._kept: "OrderedDict[int, None]" = (
            OrderedDict()
        )  # states kept by `release(keep=True)`, oldest first
        self._lookups: List[Tuple[float, int, int]] = []  # heap of (due, seq, rid)
        self._outbox: Deque[Tuple[str, Optional[int], dict, bytes]] = deque()
        self._timed: List[
            Tuple[float, int, str, Optional[int], dict, bytes]
        ] = []  # heap of deferred outbox jobs
        self._seq = itertools.count()
        self._binds = itertools.count(1)
        self._saves: Deque[Tuple[Any, _Pass]] = deque()  # (save ticket, what follows its copies)
        self._sign_ready: Deque[_Pass] = deque()
        self._save_cv = threading.Condition()
        self._closed = False
        self.counts = dict.fromkeys(
            (
                "lookups",
                "lookup_unknown",
                "lookup_wait",
                "lookup_gone",
                "lookup_refused",
                "answers",
                "answer_expired",
                "deferred",
                "gate_waits",
                "admit_unanswered",
                "binds",
                "write_binds",
                "bind_unknown",
                "bind_waits",
                "bind_wait_timeout",
                "bind_short",
                "bind_gone",
                "bind_refused",
                "bind_unreadable",
                "bind_chain_again",
                "grants",
                "grants_returned",
                "stale_grants",
                "loads",
                "load_failed",
                "load_pages",
                "load_bytes",
                "load_moved_pages",
                "arena_waits",
                "readback_pages",
                "readback_tasks",
                "readback_bad",
                "suspect_grants",
                "verify_timeouts",
                "lost",
                "save_pages",
                "save_dropped",
                "save_after_lost",
                "saves_queued",
                "sign_tasks",
                "sign_refused",
                "win_pages",
                "win_signed",
                "win_refused",
                "win_given_up",
                "win_unlisted",
                "short_tail_ends",
                "short_tail_noted",
                "win_renoted",
                "write_waits",
                "write_mismatch",
                "fa_write_pages",
                "fa_write_missing",
                "fa_tasks_copied",
                "drained_late",
                "handoffs",
                "handoff_void",
                "handoff_no_peer",
                "handoff_extra_peers",
                "released",
                "kept",
                "kept_dropped",
                "evicted_states",
                "over_cap",
                "end_mismatch",
                "remote_task_refused",
                "targets_returned",
                "gen_read_loads",
                "gen_read_pages",
                "gen_read_bytes",
                "gen_read_pieces",
                "gen_read_bad",
                "gen_read_errors",
                "gen_reads_unreadable",
                "pad_retired",
                "pad_retired_bytes",
                "pad_ended_kept",
                "pad_late_answers",
                "pad_stale_answers",
                "pad_gen_mismatch",
                "reference_compared",
                "reference_bad",
                "reference_missing",
                "lookup_errors",
                "directory_errors",
                "save_errors",
                "kv_readout_errors",
                "admission_stall_fa_full",
                "admission_stall_dropped",
                "slow_hooks",
                "save_bytes",
                "moved_sent",
                "moved_blocks",
                "bound_unloaded_blocks",
                "load_move_skipped_readback",
                "moved_lost",
                "moved_lost_restart",
                "load_unmappable",
                "rollback_resumes",
                "rollback_blocks",
                "dup_samples",
                "dup_queries",
                "dup_key_errors",
                "dup_walk_errors",
                "dup_query_failed",
                "dup_unsupported",
                "tokens_requests",
                "tokens_prompt",
                "tokens_tree",
                "tokens_computed",
                "tokens_computed_discarded",
                "tokens_unbalanced",
                "loaded_but_rebased",
                "saved_but_rebased",
                "rebased_after_handoff",
                *(f"tokens_pool_{where}" for where in POOL_TOKEN_SOURCES),
            ),
            0,
        )
        if self.landed_after_h2d:  # LANDED_AFTER_H2D_ENV: its counters only with it
            self.counts.update(
                landed_early=0,
                landed_slice_waits=0,
                readback_cancelled=0,
                landing_hook_errors=0,
                deferred_publications=0,
                deferred_released=0,
                deferred_dropped=0,
                bad_verdicts=0,
                good_verdicts=0,
                gate_bad_verdict_restarts=0,
                readback_mismatch=0,
            )
            #: the guards' tripwires (stage 2b judges each 0): what a guard would have let through -- ctx's own, and
            #: the executor's (note_executor: guard_commit_unheld, verdict_restarts, page_read_joins)
            self.counts.update({k: 0 for k in GUARD_COUNTERS})
        if self.ctx_copy:  # CTX_COPY_ENV: its counters only with it
            self.counts.update(
                copy_handoffs=0,
                copy_blocks=0,
                copy_absent_pages=0,
                copy_no_key=0,
                copy_raised=0,
                copy_lowered_done=0,
                copy_lowered_timeout=0,
                copy_lowered_early=0,
                copy_lowered_gone=0,
                copy_done_unknown=0,
                copy_prio_errors=0,
                copy_source_errors=0,
            )
            directory.on_copy_done = self._on_copy_done
        if (
            self.tun.egress_schedule
        ):  # EGRESS_SCHEDULE_ENV: pulls held back to the answer's schedule
            self.counts.update(egress_paced=0, egress_wait_capped=0, egress_gave_up=0)
        if (
            self.tun.egress_schedule or self.tun.cut_by_cost
        ):  # a failed load's cut (CUT_BY_COST_ENV, the give-up)
            self.counts.update(cut_restarts=0, cut_blocks=0, cut_held=0)
        if self.tun.cut_by_cost:  # CUT_BY_COST_ENV: by reason too (bind_nonEta_miss_<reason>)
            self.counts.update(bind_nonEta_wait=0, bind_nonEta_miss=0)
        if self.load_liveness:  # LOAD_LIVENESS_ENV: its counters only with it
            self.counts.update(
                load_deadline_recompute=0,
                load_deadline_recompute_blocks=0,
                load_deadline_recompute_tokens=0,
                load_deadline_age=0,
                load_deadline_unanswered=0,
                unreadable_reported=0,
                slices_retired=0,
                pad_floor_recompute=0,
                fences=0,
                fence_failed=0,
                slices_recovered_fence=0,
            )
        if self.timeline:
            self.counts.update(timelines=0, timeline_errors=0)
            self._tl_page_bytes = {g.group_id: int(g.page_bytes) for g in layout.groups}
        self.wait_s = {
            "gate": 0.0,
            "bind": 0.0,
            "arena": 0.0,
            "write": 0.0,
            "gen_read": 0.0,
            "gen_pull": 0.0,
            "admission_stall_fa_full": 0.0,
            "save": 0.0,
        }
        self._unmappable_seen: Set[Tuple[str, int]] = (
            set()
        )  # arenas a load could never map (logged once each)
        #: G1 readouts: latencies (ms) and why blocks the pool owned were recomputed anyway.
        self.ms = {
            k: Samples(hist=k in HIST_LATENCIES)
            for k in (
                "lookup",
                "bind",
                "load_copy",
                "load_readback",
                "load_verdict",
                "save_pass",
                "save_plan",
            )
        }
        # (lookup, bind: a request's round trip, queueing included; save_plan: an asynchronous pass on its thread)
        #: SAVE_ASYNC_ENV: the passes `snapshot` queued and not run yet (FIFO), how many there are, and the planner
        #: thread (threads=True) -- without threads, `drain_saves` runs them on its caller (the CPU tests' world)
        self.save_async = bool(save_async)
        #: LOAD_PLAN_NUMPY_ENV: each pool group's region table (and a page's device bytes), or None (per-page plans)
        self.region_tables: Optional[Dict[int, Any]] = None
        #: GEN_LOAD_CPU_ENV: part -> [thread CPU s, wall s, calls], or None (off)
        self.gen_load_cpu: Optional[Dict[str, List[float]]] = (
            {} if (os.environ.get(GEN_LOAD_CPU_ENV, "0") or "0").strip() == "1" else None
        )
        self._gen_cpu_lock = threading.Lock()
        if plan_numpy:
            tables = {g: region_table(device_regions, g) for g in (self.fa_group, self.win_group)}
            bad = [g for g, t in tables.items() if t is None]
            if bad:
                raise ValueError(
                    f"{LOAD_PLAN_NUMPY_ENV}=1: layer groups {bad}' page regions are not base + stride x "
                    "page (the per-page plans must run)"
                )
            self.region_tables = tables
            self._table_bytes = {g: int(t[2].sum()) for g, t in tables.items()}
        self._snap_q: Deque[tuple] = deque()
        self._snap_cv = threading.Condition()
        self._snap_running = 0
        self._save_thread_init = save_thread_init
        self.hook_ms = {k: Samples() for k in HOOKS}  # executor-thread time per hook call
        self._final_logged = False
        self.load_blocks = dict.fromkeys(
            [f"le_{b}" for b in LOAD_BUCKETS] + [f"over_{LOAD_BUCKETS[-1]}"], 0
        )
        self.recomputed_owned: Dict[str, int] = {}  # by reason
        self.recomputed_on_gen = 0
        self._reported = clock()
        #: Readouts of the GPU pools (note_iteration, note_admission): per pool group page counts and peaks, the
        #: requests holding KV, and the requests whose first chunk waited for room in the full-attention pool.
        self._kv_groups: Optional[Dict[int, str]] = None  # pool group -> fa | window | pg<k>
        self._kv_now: Dict[str, Dict[str, float]] = {}
        self._kv_peak: Dict[
            str, float
        ] = {}  # unavailable GiB, max over the iterations since the last line
        self._kv_peak_all: Dict[str, float] = {}
        self._kv_used: Dict[
            str, Samples
        ] = {}  # unavailable GiB per iteration (the last 4096): p99 / max
        self._holding = {"now": 0, "peak": 0, "peak_all": 0}
        self._holding_samples = Samples()
        self._kv_iterations = 0
        self._kv_line_at = clock()
        self._stalled: "OrderedDict[int, float]" = (
            OrderedDict()
        )  # request -> first pass that held it
        #: increment 2's tree sample (DUP_EVERY_S): the coming window's keys -- (scope, tokens, blocks, chain), at most
        #: DUP_CHAINS, taken from `_dup_from` on -- this window's chains still to walk and their tree prefixes, the
        #: hand-offs since the last window (its rate), and the last sample: {chains, tree_blocks, dup_blocks, at}
        self._dup_keys: List[Tuple[Any, Any, int, bytes]] = []
        self._dup_walk: List[Tuple[Any, Any, int, bytes]] = []
        self._dup_got: List[Tuple[bytes, int]] = []
        self._dup_at = clock()
        self._dup_from = self._dup_at  # the first window takes the first hand-offs (no rate yet)
        self._dup_handoffs = 0
        self._dup_result: Optional[Dict[str, Any]] = None
        self._stall_waits = Samples()
        self._threads: List[threading.Thread] = []
        if threads:
            loops = [
                ("lookup", self._lookup_loop),
                ("directory", self._outbox_loop),
                ("save", self._save_loop),
            ]
            if self.save_async:
                loops.append(("saveplan", self._save_plan_loop))
            for name, target in loops:
                t = threading.Thread(target=target, name=f"kvpool-ctx-{name}-{rank}", daemon=True)
                t.start()
                self._threads.append(t)

    def set_rewind_tail(self, blocks: int, window: int = 0) -> None:
        """The connector's rewind tail (its endpoint units hold the window of every point up to `blocks` below their
        end) and its window (the blocks below a point it reads, sinks aside): every lookup from now on carries them,
        so the directory may resume a request inside a deeper end's tail (and counts the points two ends' snapshots
        would cover together, rollback_union_needed). REWIND_TAIL_ENV=0 keeps the tail 0 (exact ends only, the
        ablation)."""
        self._connector_tail = max(0, int(blocks))
        self.rewind_tail = self._connector_tail if self._rewind_tail_on else 0
        self.rewind_window = max(0, int(window)) if self.rewind_tail else 0

    def _rewind_fields(self) -> dict:
        """A lookup's rewind fields (protocol.FIELDS lookup): none with the tail off."""
        if not self.rewind_tail:
            return {}
        return {
            "tail": self.rewind_tail,
            **({"window": self.rewind_window} if self.rewind_window else {}),
        }

    def _on_exports(self, exports: Mapping[str, dict]) -> None:
        """Machines' arena exports (the hello reply, the directory's pushes): their roles first, then their arenas."""
        if self.limits is not None:
            self.limits.note_exports(exports)
        self.arenas.offer(exports)

    # ---- request state ----

    def _state(self, rid: int) -> Optional[_Req]:
        return self._req.get(int(rid))

    def _new_state(
        self, rid: int, urid: Optional[int], hashes: Sequence[bytes], max_end: Optional[int]
    ) -> _Req:
        chain = b"".join(bytes(h) for h in hashes)
        n = len(chain) // HASH_BYTES
        drid = str(int(urid)) if urid is not None else f"{self.machine}/{self.rank}/{int(rid)}"
        st = _Req(
            int(rid),
            None if urid is None else int(urid),
            drid,
            chain,
            max(0, n - 1 if max_end is None else min(int(max_end), n)),
        )
        if self.timeline:
            st.tl = Timeline(self._clock(), time.time())
            st.tl.marks["arrival"] = 0.0
        self._req[st.rid] = st
        self._tombstones.pop(
            st.rid, None
        )  # a new incarnation (a restarted request) is no longer released
        while len(self._req) > self.tun.max_requests:
            old = next(
                (r for r in self._req.values() if r is not st and not self._busy_locked(r)), None
            )
            if old is None:  # every older state has work in flight: over the cap for now (counted)
                self.counts["over_cap"] += 1
                break
            del self._req[old.rid]
            self._kept.pop(old.rid, None)
            self.counts["evicted_states"] += 1
            if old.early and not old.early_checked:
                self.counts["early_evicted"] = self.counts.get("early_evicted", 0) + 1
            self._tombstone_locked(old.rid)
            self._end_locked(old, "evicted")
        return st

    @staticmethod
    def _busy_locked(st: _Req) -> bool:
        """A state that must not be dropped: its load bound, running or not verified yet (its grants and its verdict
        are still to come), or copies and signings of it in flight."""
        return (
            (st.bind_load and st.verdict is None) or st.writes_inflight > 0 or st.signs_inflight > 0
        )

    def _send_locked(self, key: Optional[int], op: str, payload: bytes = b"", **fields) -> None:
        """Under self._lock: a fire-and-forget message behind the same request's earlier ones (`key`: its rid)."""
        if (
            op == "moved" and self.landed_after_h2d
        ):  # guard 3's tripwire: host copies freed before a good verdict
            st = self._state(key) if key is not None else None
            if st is not None and (st.verdict is None or not st.verdict.ok):
                self.counts["guard_moved_before_verdict"] += 1
        self._outbox.append(("send", key, dict(fields, op=op), payload))
        self._lock.notify_all()

    # ---- 1. lookup-ahead ----

    def lookup_ahead(
        self, rid: int, urid: Optional[int], hashes: Sequence[bytes], max_end: Optional[int] = None
    ) -> None:
        """Queue the request's one lookup (any thread; never blocks on the directory). `max_end`: the deepest end it
        may resume at (its last block before the last token; default the chain's blocks - 1)."""
        with self._lock:
            st = self._state(rid)
            if st is None:
                st = self._new_state(rid, urid, hashes, max_end)
            self._kept.pop(st.rid, None)
            if st.answer is not None or st.queued:
                return
            st.queued = True
            st.asked_at = self._clock()
            heapq.heappush(self._lookups, (st.asked_at, next(self._seq), st.rid))
            self._lock.notify_all()

    def early_lookup(
        self, rid: int, urid: Optional[int], hashes: Sequence[bytes], max_end: Optional[int]
    ) -> bool:
        """EARLY_LOOKUP_ENV (the executor thread, from the waiting queue): queue the lookup of a request not bound yet
        that this rank is predicted to bind, from the chain its queue item hashes to. Nothing for a request this rank
        knows already. Returns whether it was queued."""
        with self._lock:
            if self._state(rid) is not None:
                return False
            st = self._new_state(rid, urid, hashes, max_end)
            st.early = True
            self.counts["early_lookups"] = self.counts.get("early_lookups", 0) + 1
        self.lookup_ahead(rid, urid, ())
        return True

    def drop_early(self, rid: int) -> bool:
        """EARLY_LOOKUP_ENV: the request was bound to another rank than predicted: its early state here goes (only a
        lookup's: nothing bound, granted or written). Returns whether one went."""
        with self._lock:
            st = self._state(rid)
            if st is None or not st.early or st.early_checked or st.bind_id or st.grants:
                return False
            del self._req[st.rid]
            self._kept.pop(st.rid, None)
            self.counts["early_dropped_misbound"] = self.counts.get("early_dropped_misbound", 0) + 1
            return True

    def note_early_skipped(self, n: int = 1) -> None:
        """EARLY_LOOKUP_ENV: queue items this rank was predicted to bind but could not hash (LoRA, multimodal, no tokens
        here): their gate asks as without the switch."""
        with self._lock:
            self.counts["early_skipped"] = self.counts.get("early_skipped", 0) + n

    def note_early_misbound(self, n: int = 1) -> None:
        """EARLY_LOOKUP_ENV: requests bound here that another rank was predicted to bind (and looked up): their gate
        asks as without the switch."""
        with self._lock:
            self.counts["gate_hold_outstanding_misbound"] = (
                self.counts.get("gate_hold_outstanding_misbound", 0) + n
            )

    def _check_early(
        self,
        st: _Req,
        rid: int,
        urid: Optional[int],
        ask: Callable[[], Tuple[Sequence[bytes], int]],
    ) -> Optional[_Req]:
        """The first gate of an early-looked-up request: its own chain (the connector's `ask`) against the early one.
        Equal: the state goes on (early_answer_used when its answer is in, gate_hold_outstanding_unanswered when not).
        Different: the early state goes and the request is asked again from its own chain (early_hash_mismatch: the
        queue item hashed to another chain than the request -- a bug to fix, never a wrong offer). Returns the state
        to go on with, None when it went."""
        hashes, max_end = ask()
        chain = b"".join(bytes(h) for h in hashes)
        n = len(chain) // HASH_BYTES
        end = max(0, n - 1 if max_end is None else min(int(max_end), n))
        with self._lock:
            if self._state(rid) is not st:
                return self._state(rid)
            st.early_checked = True
            if chain != st.chain or end != st.max_end:
                self.counts["early_hash_mismatch"] = self.counts.get("early_hash_mismatch", 0) + 1
                _warn(
                    self.counts["early_hash_mismatch"],
                    f"rank {self.rank}: request {rid}: its queue item hashed to "
                    f"another chain than the bound request ({len(st.chain) // HASH_BYTES} blocks, max_end "
                    f"{st.max_end} early; {n}, {end} bound): asked again from its own",
                )
                del self._req[st.rid]
                self._kept.pop(st.rid, None)
                stale = None
            else:
                stale = st
                key = (
                    "early_answer_used"
                    if st.answer is not None
                    else "gate_hold_outstanding_unanswered"
                )
                self.counts[key] = self.counts.get(key, 0) + 1
        if stale is None:
            self.lookup_ahead(rid, urid, hashes, max_end)
            return self._state(rid)
        return stale

    def answer(self, rid: int) -> Optional[LookupAnswer]:
        with self._lock:
            st = self._state(rid)
            return None if st is None else st.answer

    @_hook("pending")
    def pending(
        self,
        items: Sequence[Tuple[int, Optional[int], Callable[[], Tuple[Sequence[bytes], int]]]],
        wait_s: Optional[float] = None,
    ) -> Set[int]:
        """The V2 scheduler's gate, once per pass for the first chunks without an allocation: (rid, urid, ask) each,
        `ask()` giving the chain hashes and max_end (called only for a request not asked yet). Queues the lookup of
        every request not asked yet (or whose answer is older than the TTL), waits at most `wait_s` (default the
        admit wait) for all of them together, and returns the rids still unanswered: those are admitted one round
        later (counted), never as "no hit" (I5)."""
        now = self._clock()
        waiting: List[int] = []
        for rid, urid, ask in items:
            with self._lock:
                st = self._state(rid)
                early = st is not None and st.early and not st.early_checked
            if early:
                st = self._check_early(st, rid, urid, ask)  # EARLY_LOOKUP_ENV: its first gate
                if st is not None and st.queued and st.answer is None and not st.early:
                    waiting.append(int(rid))  # asked again from its own chain just now
                    continue
            with self._lock:
                st = self._state(rid)
                if st is not None:
                    self._kept.pop(st.rid, None)  # it came back
                if st is not None and st.answer is not None:
                    if st.bind_id or now - st.answer.at <= self.tun.answer_ttl_s:
                        continue
                    st.answer = None  # stale: ask again before it is admitted
                    self.counts["answer_expired"] += 1
                    if st.early:
                        self.counts["early_answer_expired"] = (
                            self.counts.get("early_answer_expired", 0) + 1
                        )
            if st is None:
                hashes, max_end = ask()
                self.lookup_ahead(rid, urid, hashes, max_end)
            else:
                self.lookup_ahead(rid, urid, ())
            waiting.append(int(rid))
        if not waiting:
            return set()
        budget = self.tun.admit_wait_s if wait_s is None else float(wait_s)
        if budget > 0:
            started = self._clock()
            deadline = started + budget
            with self._lock:
                self.counts["gate_waits"] += 1
                while True:
                    left = deadline - self._clock()
                    if left <= 0 or all(self._answered(r) for r in waiting):
                        break
                    self._lock.wait(left)
            self.wait_s["gate"] += self._clock() - started
        with self._lock:
            still = {r for r in waiting if not self._answered(r)}
            self.counts["deferred"] += len(still)
        return still

    def _answered(self, rid: int) -> bool:
        st = self._state(rid)
        return st is not None and st.answer is not None

    @_hook("answer_now")
    def answer_now(self, rid: int) -> Optional[LookupAnswer]:
        """A reservation that found no answer (an admission path that skipped the gate): the bounded wait of the
        gate, then None -- counted `admit_unanswered`, which must stay 0."""
        with self._lock:
            st = self._state(rid)
        if st is None:
            return None
        if st.answer is None:
            self.pending([(st.rid, st.urid, lambda: ((), st.max_end))])
        with self._lock:
            if st.answer is None:
                self.counts["admit_unanswered"] += 1
                _warn(
                    self.counts["admit_unanswered"],
                    f"request {rid} reached its reservation without a directory "
                    "answer (the V2 scheduler's gate is not active): no prefix offered",
                )
            return st.answer

    def pump_lookups(self, block: bool = False) -> int:
        """Send the due lookups (the lookup thread's work); how many were sent."""
        sent = 0
        while True:
            with self._lock:
                while not self._closed:
                    now = self._clock()
                    if self._lookups and self._lookups[0][0] <= now:
                        break
                    if not block or sent:
                        return sent
                    self._lock.wait(
                        None if not self._lookups else max(0.0, self._lookups[0][0] - now)
                    )
                if self._closed:
                    return sent
                _, _, rid = heapq.heappop(self._lookups)
                st = self._state(rid)
                if st is None or not st.queued:
                    continue
                chain, drid, max_end = st.chain, st.drid, st.max_end
                if st.tl is not None:
                    st.tl.mark("lookup_sent", self._clock())
            self.counts["lookups"] += 1
            started = time.perf_counter()
            reply, _ = self.directory.request(
                "lookup", chain, rid=drid, max_end=max_end, **self._rewind_fields()
            )
            self.ms["lookup"].add((time.perf_counter() - started) * 1e3)
            sent += 1
            status = reply.get("status")
            with self._lock:
                st = self._state(rid)
                if st is None or not st.queued:
                    continue
                if status in (OK, GONE, REFUSED):
                    if st.tl is not None:
                        st.tl.mark("lookup_answer", self._clock())
                    if status == OK:
                        st.answer = DirectoryLink.parse_lookup(reply, self._clock())
                        self.counts["answers"] += 1
                    else:  # the directory knows: a released id, a handed-off or rebound request -- nothing to resume
                        st.answer = LookupAnswer(0, status=status, at=self._clock())
                        self.counts[f"lookup_{status}"] += 1
                        _warn(
                            self.counts[f"lookup_{status}"],
                            f"request {st.drid}: lookup {status} "
                            f"({reply.get('error', '')}): it runs without the pool's prefix",
                        )
                    st.queued, st.unknown = False, 0
                else:  # not an answer: the request stays pending and is asked again (I5)
                    st.unknown += 1
                    self.counts["lookup_wait" if status == WAIT else "lookup_unknown"] += 1
                    delay = min(
                        self.tun.retry_max_s, self.tun.retry_s * (1 << min(st.unknown - 1, 8))
                    )
                    if status == WAIT:
                        delay = max(delay, float(reply.get("wait_s") or 0.0))
                    heapq.heappush(self._lookups, (self._clock() + delay, next(self._seq), rid))
                self._lock.notify_all()

    def _lookup_loop(self) -> None:
        while not self._closed:
            try:
                self.pump_lookups(block=True)
            except Exception as exc:  # noqa: BLE001 - counted; the requests stay pending and are asked again
                self.counts["lookup_errors"] += 1
                _warn(self.counts["lookup_errors"], f"lookup thread: {type(exc).__name__}: {exc}")
                time.sleep(self.tun.retry_s)

    # ---- 2. binds (queued by the executor thread, answered to the loader thread and the snapshot) ----

    @_hook("note_unit")
    def note_unit(
        self,
        rid: int,
        end_block: int,
        win_blocks: Sequence[int] = (),
        *,
        bind: bool = True,
        max_new: Optional[int] = None,
        tail: Optional[int] = None,
        computed_from: Optional[int] = None,
    ) -> None:
        """Where the request's prompt ends -- its new end unit, the chain's blocks -- and the blocks of that end's
        window snapshot in snapshot order (sinks, then the run ending at the end: scheduler.endpoint_unit_blocks);
        `max_new`: its maximum new tokens; `tail`: that snapshot's own rewind tail (`end_tail`: no more than the
        blocks the request computes past its resume point, so the snapshot is whole) -- the directory holds the end
        to it (counted short_tail_noted when below the connector's); `computed_from`: the first block it computes
        (the first one told in a run counts: below it a request without a load used its rank's own reuse tree, the
        hand-off's `local`). A run again (a restart, the state kept) from
        another resume point notes its own snapshot: one not whole yet replaces the first (its write target given up
        -- failed, then drained -- the next bind asks for one of the new snapshot's; counted win_renoted). With
        `bind`, a request without a bind binds now (hit 0) for its write targets."""
        with self._lock:
            st = self._state(rid)
            if st is None:
                return
            self._kept.pop(st.rid, None)
            if st.tl is not None:
                st.tl.mark("admission", self._clock())
            if max_new is not None:
                st.max_new = int(max_new)
            if computed_from is not None and st.computed_from is None:
                st.computed_from = max(0, int(computed_from))
            if st.end_block is None:
                st.end_block = int(end_block)
                if st.end_block == st.blocks:
                    st.win_blocks = tuple(int(b) for b in win_blocks)
                    st.win_slot = {b: i for i, b in enumerate(st.win_blocks)}
                    st.win_tail = None if tail is None else int(tail)
                    if st.win_tail is not None and st.win_tail < self._connector_tail:
                        self.counts["short_tail_noted"] += 1
                else:  # the directory's end is the chain's: a window for another end would be misread there
                    self.counts["end_mismatch"] += 1
                    _warn(
                        self.counts["end_mismatch"],
                        f"request {st.drid}: its prompt ends at block {end_block}, its "
                        f"chain at {st.blocks}: no window is saved",
                    )
            elif (
                st.end_block == st.blocks
                and not st.win_done
                and not st.lost_sent
                and (tuple(int(b) for b in win_blocks), None if tail is None else int(tail))
                != (st.win_blocks, st.win_tail)
            ):
                self._renote_window_locked(st, win_blocks, tail)
            if (
                bind
                and not st.bind_id
                and st.write is None
                and not st.write_final
                and not st.lost_sent
                and not self._refused_locked(st)
            ):
                self._queue_bind_locked(st, 0)

    def _renote_window_locked(
        self, st: _Req, win_blocks: Sequence[int], tail: Optional[int]
    ) -> None:
        """Under self._lock: a run again's own snapshot replaces the first one (note_unit): the first's write target,
        sized for it, is given up -- failed, then drained once nothing of this rank writes it --, so the next bind asks
        for a new one."""
        if st.write is not None:
            self._fail_window_locked(st)
            st.write, st.write_final = None, False
            st.write_event.clear()
        st.win_given_up = False
        st.win_written = set()
        st.win_blocks = tuple(int(b) for b in win_blocks)
        st.win_slot = {b: i for i, b in enumerate(st.win_blocks)}
        st.win_tail = None if tail is None else int(tail)
        self.counts["win_renoted"] += 1

    @staticmethod
    def _refused_locked(st: _Req) -> bool:
        """The directory answered the request's lookup gone or refused: a released id, or this id bound to another
        chain. Nothing of it is bound or signed (a signature under this id would land on that other chain)."""
        return st.answer is not None and st.answer.status != OK

    @_hook("bind")
    def bind(
        self,
        rid: int,
        first: int,
        end: int,
        windows: Optional[Mapping[int, Sequence[int]]] = None,
        *,
        snapshot: Sequence[int] = (),
        max_new: Optional[int] = None,
        unit: Optional[int] = None,
        unit_end: Optional[int] = None,
    ) -> int:
        """Queue the bind of a confirmed reservation: resume at end unit `end`, loading full-attention blocks [first,
        end) and the window blocks `windows` reads; `snapshot`: that end's window snapshot blocks in snapshot order;
        `max_new`: the request's maximum new tokens. `unit` / `unit_end` (the lookup's, LookupAnswer.end_unit): `end`
        is a point inside that deeper end's rewind tail -- `snapshot` is that end's, `windows` the point's own window,
        a subset of it (counted on the stats line's rollback_*). Returns the bind id (0: the request is unknown here,
        nothing is bound)."""
        key = (
            int(first),
            int(end),
            {str(int(g)): sorted(int(b) for b in blocks) for g, blocks in (windows or {}).items()},
            unit,
        )
        with self._lock:
            st = self._state(rid)
            if st is None:
                return 0
            if max_new is not None:
                st.max_new = int(max_new)
            self._kept.pop(st.rid, None)
            if st.tl is not None:
                st.tl.mark("admission", self._clock())
            if (
                st.bind_id
                and st.bind_load
                and st.bind_job is not None
                and st.bind_job["key"] == key
            ):
                return (
                    st.bind_id
                )  # the same reservation listed again (a metadata rebuild): one bind
            if st.local_first is None and int(end) > 0:
                st.local_first = max(
                    0, int(first)
                )  # below it this run used its rank's own reuse tree
            if st.bind_id and st.bind_load:
                self._return_grants_locked(
                    st
                )  # another range: the old bind's load never ran, its grants go back
            st.snapshot = tuple(int(b) for b in snapshot)
            st.snapshot_slot = {b: i for i, b in enumerate(st.snapshot)}
            bind_id = self._queue_bind_locked(st, int(end), key, unit)
            if unit is not None:
                depth = max(0, int(unit_end if unit_end is not None else end) - int(end))
                self.counts["rollback_resumes"] += 1
                self.counts["rollback_blocks"] += depth
                self._rollback_depth[
                    next(
                        (f"le_{b}" for b in ROLLBACK_BUCKETS if depth <= b),
                        f"over_{ROLLBACK_BUCKETS[-1]}",
                    )
                ] += 1
            return bind_id

    def _queue_bind_locked(self, st: _Req, hit: int, key=None, unit: Optional[int] = None) -> int:
        st.bind_id = next(self._binds)
        if st.tl is not None:
            st.tl.binds += 1
        st.bind_load = hit > 0
        st.bind_answer = None
        st.bind_event.clear()
        st.fa_pages, st.win_pages, st.gen_reads, st.vwin = {}, (), [], None
        st.load_started = st.loaded = False
        st.loaded_end, st.verdict, st.readbacks = 0, None, 0
        st.used_pass = ()
        st.cut, st.cut_last, st.noneta_waited = None, False, False
        st.bind_started = self._clock()
        if st.write is None:
            st.write_final = False
            st.write_event.clear()
        st.bind_job = {
            "bind": st.bind_id,
            "key": key,
            "rid": st.drid,
            "hit": int(hit),
            "from": 0,
            "win_pages": len(st.win_blocks),
            "mode": self.mode,
            "blocks": st.blocks,
            "chain": False,
            "max_new": st.max_new,
            "unit": None if unit is None else int(unit),
            "win_tail": st.win_tail,
        }
        self.counts["binds" if hit > 0 else "write_binds"] += 1
        self._outbox.append(("bind", st.rid, dict(st.bind_job), b""))
        self._lock.notify_all()
        return st.bind_id

    def pump_outbox(self, block: bool = False) -> int:
        """Run the queued directory jobs in order (the directory thread's work); how many ran."""
        ran = 0
        while True:
            with self._lock:
                while not self._closed:
                    now = self._clock()
                    while self._timed and self._timed[0][0] <= now:
                        _, _, kind, rid, job, payload = heapq.heappop(self._timed)
                        self._outbox.append((kind, rid, job, payload))
                    if self._outbox:
                        break
                    if not block or ran:
                        return ran
                    self._lock.wait(None if not self._timed else max(0.0, self._timed[0][0] - now))
                if self._closed:
                    return ran
                kind, rid, job, payload = self._outbox.popleft()
            ran += 1
            if kind == "send":
                fields = dict(job)
                op = fields.pop("op")
                self.directory.send(op, payload, **fields)
            elif kind == "timeline":
                self._write_timeline(job["st"])
            elif kind == "host_prefix":
                self._run_host_prefix(job)
            elif kind == "rewrite":
                self._run_rewrite(rid, job)
            elif kind == "fa_more":
                self._run_fa_more(rid, job)
            else:
                self._run_bind(rid, job)

    def _outbox_loop(self) -> None:
        while not self._closed:
            try:
                self.pump_outbox(block=True)
            except Exception as exc:  # noqa: BLE001 - counted; a lost bind is answered "unknown" by its deadline
                self.counts["directory_errors"] += 1
                _warn(
                    self.counts["directory_errors"],
                    f"directory thread: {type(exc).__name__}: {exc}",
                )
                time.sleep(self.tun.retry_s)

    def _run_bind(self, rid: int, job: dict) -> None:
        with self._lock:
            st = self._state(rid)
            if st is None or st.bind_id != job["bind"] or st.bind_answer is not None:
                return  # released (or bound again) meanwhile
            payload = st.chain if job["chain"] else b""
            if st.tl is not None:
                st.tl.mark("bind_sent", self._clock())
        fields = {k: job[k] for k in ("rid", "hit", "from", "win_pages", "mode", "blocks")}
        if job["max_new"] is not None:
            fields["max_new"] = job["max_new"]
        if job.get("unit") is not None:
            fields["unit"] = job["unit"]
        if job.get("win_tail") is not None and job["win_pages"]:
            fields["win_tail"] = job["win_tail"]
        if self.tun.fa_ahead > 0:
            fields["fa_ahead"] = (
                self.tun.fa_ahead
            )  # (FA_AHEAD_ENV: a chain predicted inclusive -- K segments now)
        started = time.perf_counter()
        reply, body = self.directory.request("bind", payload, **fields)
        self.ms["bind"].add(
            (time.perf_counter() - started) * 1e3
        )  # (send to answer: the bind round trip)
        status = reply.get("status")
        now = self._clock()
        got, unreadable = None, ""
        if status in (OK, WAIT):
            try:
                got = DirectoryLink.parse_bind(
                    reply,
                    body,
                    (self.fa_group, self.win_group),
                    (self._gpp[self.fa_group], self._gpp[self.win_group]),
                )
            except (ValueError, TypeError, IndexError, KeyError) as exc:
                unreadable = f"unreadable bind answer: {type(exc).__name__}: {exc}"
        with self._lock:
            st = self._state(rid)
            if got is not None:
                self._take_targets_locked(st, got, job, rid)
            current = st is not None and st.bind_id == job["bind"] and st.bind_answer is None
            grant = int(reply.get("grant") or 0) if status in (OK, WAIT) else 0
            if grant and not (current and st.bind_load and got is not None):
                # A grant nobody loads (released or bound again meanwhile, or unreadable): back at once.
                self.counts["stale_grants"] += 1
                self._send_locked(rid, "load_done", rid=job["rid"], grant=grant, used=[])
                grant = 0
            if not current:
                return
            if grant:
                st.grants.append(grant)
                self.counts["grants"] += 1
            if unreadable:
                self.counts["bind_unreadable"] += 1
                self._finish_bind_locked(st, UNKNOWN, unreadable)
                return
            if status in (OK, WAIT):
                if not st.bind_load:
                    self._finish_bind_locked(st, OK)
                    return
                st.fa_pages.update(got.fa)
                gen_rows = got.gen
                if (
                    self.tun.egress_schedule and got.gen_at
                ):  # the rows' egress schedule, on this clock
                    gen_rows = tuple(
                        dataclasses.replace(r, start=now + a, end=now + d)
                        for r, (a, d) in zip(got.gen, got.gen_at)
                    )
                st.gen_reads.extend(gen_rows + got.victim)
                if got.win:
                    st.win_pages = got.win
                if got.vwin is not None:
                    st.vwin = got.vwin
                if got.hit < job["hit"]:
                    self.counts["bind_short"] += 1
                    if self.tun.cut_by_cost:
                        st.cut = (int(got.hit), "short", False)
                    self._finish_bind_locked(
                        st,
                        "short",
                        f"granted end {got.hit} below {job['hit']}: gone since the lookup",
                    )
                    return
                if got.wait is None:
                    self._finish_bind_locked(st, OK)
                    return
                first, wait_s = got.wait
                reason = got.wait_reason or "unknown"
                blocks = max(
                    0, int(job["hit"]) - int(first)
                )  # what giving the wait up recomputes: [first, hit)
                eta = got.eta_s  # the waited state's ETA: the wait's own when it says it has one, none when it says not
                if got.wait_no_eta is not None and self.tun.cut_by_cost:
                    eta = None if got.wait_no_eta else (eta if eta is not None else float(wait_s))
                limit = bind_wait_limit(
                    self.tun, now - st.bind_started, eta, blocks, self.tokens_per_block
                )
                noneta = self.tun.cut_by_cost and eta is None
                if now - st.bind_started >= limit:
                    if noneta:  # no ETA: a miss now, or once a shallow cut's bounded wait ran out
                        self._count_noneta_miss_locked(reason)
                        st.cut = (int(first), reason, True)
                        self._finish_bind_locked(
                            st,
                            "miss",
                            f"block {first} has no ETA ({reason}): not readable "
                            f"after {now - st.bind_started:.2f} s",
                        )
                        return
                    self.counts["bind_wait_timeout"] += 1
                    key = f"bind_wait_timeout_{reason}"  # a measurement: by what it waited for
                    self.counts[key] = self.counts.get(key, 0) + 1
                    if self.tun.egress_schedule and limit >= self.tun.egress_wait_max_s:
                        self.counts["egress_wait_capped"] += (
                            1  # the liveness guard, not the cost, ended the wait
                        )
                    gave_up = (
                        eta is not None
                        and (self.tun.egress_schedule or self.tun.cut_by_cost)
                        and float(eta)
                        > blocks
                        * self.tokens_per_block
                        * self.tun.recompute_s_per_token
                        * self.tun.recompute_weight
                    )
                    if gave_up:  # recomputing [first, hit) is faster: the same answer must not come back next time
                        self.counts["egress_gave_up"] = self.counts.get("egress_gave_up", 0) + 1
                    if gave_up or self.tun.cut_by_cost:
                        st.cut = (int(first), "eta_over_recompute" if gave_up else reason, True)
                    self._finish_bind_locked(
                        st,
                        "wait_timeout",
                        f"block {first} still landing after "
                        f"{now - st.bind_started:.2f} s ({reason})",
                    )
                    return
                if noneta and not st.noneta_waited:
                    st.noneta_waited = True
                    self.counts["bind_nonEta_wait"] += (
                        1  # no ETA, but its cut costs more than a wait so far
                    )
                self.counts["bind_waits"] += 1
                if st.tl is not None:
                    st.tl.bind_waits += 1
                    st.tl.mark("bind_wait", now)
                delay = rebind_delay(self.tun, wait_s, eta, st.bind_started + limit - now)
                if self.tun.rebind_at_eta and self.tun.egress_schedule and eta is not None:
                    self.counts["bind_rebind_at_eta"] = self.counts.get("bind_rebind_at_eta", 0) + 1
                again = dict(job, **{"from": first})
            elif status == GONE and not job["chain"] and "chain" in str(reply.get("error", "")):
                self.counts["bind_chain_again"] += (
                    1  # the directory forgot the request: bind again with its chain
                )
                delay, again = 0.0, dict(job, chain=True)
            elif status in (GONE, REFUSED):
                self.counts[f"bind_{status}"] += 1
                self._finish_bind_locked(st, status, str(reply.get("error", "")))
                return
            else:  # unknown: asked again until the bind deadline, never "absent" (I5)
                if now - st.bind_started >= self.tun.bind_timeout_s:
                    self.counts["bind_unknown"] += 1
                    self._finish_bind_locked(
                        st, UNKNOWN, f"no answer in {now - st.bind_started:.2f} s"
                    )
                    return
                delay, again = self.tun.retry_s, dict(job)
            heapq.heappush(
                self._timed, (now + max(delay, 0.0), next(self._seq), "bind", rid, again, b"")
            )
            self._lock.notify_all()

    def _run_rewrite(self, rid: int, job: dict) -> None:
        """WIN_REASK_ENV (the directory thread): a write-only bind (hit 0, from 0) for the new end's window target its
        first bind answer did not carry -- no reads, the request's targets as the directory has them now (a grant
        nobody asked for goes back at once). A target that comes is the request's (`_take_targets_locked`); none, and
        it is asked again while re-asks are left."""
        with self._lock:
            st = self._state(rid)
            if st is None or st.write is not None or st.win_done or st.lost_sent:
                return  # gone, or it has one (or its window is over) meanwhile
        fields = {
            "rid": job["rid"],
            "hit": 0,
            "from": 0,
            "win_pages": job["win_pages"],
            "mode": job["mode"],
            "blocks": job["blocks"],
        }
        if job.get("max_new") is not None:
            fields["max_new"] = job["max_new"]
        if job.get("win_tail") is not None:
            fields["win_tail"] = job["win_tail"]
        reply, body = self.directory.request("bind", b"", **fields)
        status = reply.get("status")
        got = None
        if status in (OK, WAIT):
            try:
                got = DirectoryLink.parse_bind(
                    reply,
                    body,
                    (self.fa_group, self.win_group),
                    (self._gpp[self.fa_group], self._gpp[self.win_group]),
                )
            except (ValueError, TypeError, IndexError, KeyError):
                got = None
        with self._lock:
            st = self._state(rid)
            grant = int(reply.get("grant") or 0) if status in (OK, WAIT) else 0
            if grant:  # a write-only bind reads nothing: back at once
                self.counts["stale_grants"] += 1
                self._send_locked(rid, "load_done", rid=job["rid"], grant=grant, used=[])
            if st is None or got is None:
                return
            had = st.write
            self._take_targets_locked(st, got, dict(job, **{"from": 0}), rid)
            if had is None and st.write is not None:
                self.counts["win_reask_got"] = self.counts.get("win_reask_got", 0) + 1

    def _take_targets_locked(
        self, st: Optional[_Req], got: _BindReply, job: dict, rid: int
    ) -> None:
        """Under self._lock: the write targets of a bind answer -- the request's, not the bind's (a bind asked again
        returns the same ones). A target this rank will not write -- its request gone, lost or refused, another
        machine's (no write leaves this machine), the wrong shape, another than the one it writes into -- fails at
        once and is drained in a message of its own (the directory reads drained first): nothing of this rank wrote
        its grains, so they go back."""
        unused: List[WriteTarget] = []
        dead = st is None or st.lost_sent or self._refused_locked(st)
        w = got.write
        if w is not None:
            if dead:
                unused.append(w)
            elif st.write is not None and st.write.task == w.task:
                pass  # the same target, answered again
            elif w.machine != self.machine:
                self._remote_refused_locked(st, w, "window write")
                unused.append(w)
            elif w.first != st.blocks or len(w.pages) != len(st.win_blocks):
                self.counts["write_mismatch"] += 1
                _warn(
                    self.counts["write_mismatch"],
                    f"request {st.drid}: a window write for end {w.first} of "
                    f"{len(w.pages)} pages, this rank's is end {st.blocks} of {len(st.win_blocks)}",
                )
                unused.append(w)
            elif st.write is None:
                st.write = w
                if st.win_given_up:  # given up before its target came: the directory hears it now
                    self._fail_window_locked(st)
            elif not st.win_written and not st.win_done:
                unused.append(
                    st.write
                )  # the old one went at the directory (nothing written into it): the new one
                st.write = w
            else:
                unused.append(w)  # this rank writes the one it has
        known = {t.task for t in st.fa_writes} if st is not None else set()
        fresh = []
        for t in got.fa_write:
            if t.task in known:
                continue
            if dead or st.fa_writes:  # gone, or this rank writes the ones it got first
                unused.append(t)
            elif t.machine != self.machine:
                self._remote_refused_locked(st, t, "full-attention write")
                unused.append(t)
            else:
                fresh.append(t)
        if fresh:
            st.fa_writes = tuple(fresh)
            st.fa_slot = {
                t.first + k: (i, k) for i, t in enumerate(st.fa_writes) for k in range(len(t.pages))
            }
            st.fa_planned_end = max(t.first + len(t.pages) for t in st.fa_writes)
        for t in unused:
            self.counts["targets_returned"] += 1
            self._send_locked(rid, "copied", rid=job["rid"], failed=[t.task])
            self._send_locked(rid, "copied", rid=job["rid"], drained=[t.task])
        if not dead and (st.write is not None or (job["from"] == 0 and job["win_pages"] > 0)):
            st.write_final = (
                st.write is None
            )  # a first-round answer without one: the directory had no room
            st.write_event.set()
            if st.write is None and job["win_pages"] > 0 and st.win_reasks < self.tun.win_reask:
                st.win_reasks += (
                    1  # WIN_REASK_ENV: ask again for the target, a write-only bind, a little later
                )
                self.counts["win_reasks"] = self.counts.get("win_reasks", 0) + 1
                again = {
                    "rid": st.drid,
                    "win_pages": job["win_pages"],
                    "mode": job.get("mode", self.mode),
                    "blocks": st.blocks,
                    "max_new": st.max_new,
                    "win_tail": st.win_tail,
                }
                heapq.heappush(
                    self._timed,
                    (
                        self._clock() + self.tun.retry_max_s,
                        next(self._seq),
                        "rewrite",
                        st.rid,
                        again,
                        b"",
                    ),
                )
                self._lock.notify_all()

    @staticmethod
    def _local_runs(st: _Req) -> Optional[Tuple[Tuple[int, int], ...]]:
        """The hand-off's `local`: the full-attention blocks this run served from its rank's own reuse tree -- below
        its bind's `first`, else below its first `computed_from` -- never one its loads wrote (`used`); None when
        neither was told."""
        start = st.local_first if st.local_first is not None else st.computed_from
        if start is None:
            return None
        start = min(int(start), st.blocks)
        out: List[Tuple[int, int]] = []
        at = 0  # [0, start) less `used` (sorted, disjoint): O(its runs) on the executor thread
        for first, count in st.used:
            if first >= start:
                break
            if first > at:
                out.append((at, first - at))
            at = max(at, first + count)
        if at < start:
            out.append((at, start - at))
        return tuple(out)

    def _remote_refused_locked(self, st: _Req, target: WriteTarget, what: str) -> None:
        """Under self._lock: a write target on another machine is refused -- no write leaves this machine (the
        directory places every write task on its writer's machine, this is the second line); counted, logged
        once."""
        self.counts["remote_task_refused"] += 1
        if not self._remote_logged:
            self._remote_logged = True
            _log(
                "error",
                f"request {st.drid}: the directory placed its {what} (task {target.task}) on "
                f"{target.machine}, not on this machine {self.machine}: refused, no write leaves a machine "
                "(counted remote_task_refused; logged once)",
            )

    def _finish_bind_locked(self, st: _Req, status: str, detail: str = "") -> None:
        """Under self._lock: the bind's answer is final (the loader's, and the write target's)."""
        gen = {row.first + k: (row, k) for row in st.gen_reads for k in range(row.count)}
        st.bind_answer = BindAnswer(
            st.bind_id,
            status,
            dict(st.fa_pages),
            tuple(st.win_pages),
            tuple(st.grants),
            detail,
            self._clock() - st.bind_started,
            gen,
            st.vwin,
        )
        st.bind_event.set()
        if st.write is None:
            st.write_final = True
            st.write_event.set()
        if st.tl is not None:
            st.tl.mark("bind_reply", self._clock(), first=False)
            st.tl.bind_status = str(status)

    def take_bind(self, rid: int, timeout_s: Optional[float] = None) -> BindAnswer:
        """The loader's side: the final bind answer (waits, bounded; "unknown" past the bind deadline)."""
        with self._lock:
            st = self._state(rid)
            if st is None or not st.bind_id:
                return BindAnswer(0, UNKNOWN, detail="no bind for this request")
        timeout = (
            self.tun.bind_timeout_s + self.tun.bind_wait_s + 1.0 if timeout_s is None else timeout_s
        )
        started = self._clock()
        if not st.bind_event.wait(timeout):
            with self._lock:
                if st.bind_answer is None:
                    self.counts["bind_unknown"] += 1
                    self._finish_bind_locked(
                        st, UNKNOWN, f"no final bind answer in {timeout:.1f} s"
                    )
        self.wait_s["bind"] += self._clock() - started
        with self._lock:
            got = st.bind_answer
        return (
            got
            if got is not None
            else BindAnswer(st.bind_id, UNKNOWN, detail="released while binding")
        )

    def _return_grants_locked(self, st: _Req) -> int:
        """Under self._lock: `load_done` for every grant of the request not given back yet (its copies ran, or never
        will: the copier drains its stream before it raises)."""
        n = 0
        for gid in st.grants:
            if gid not in st.grants_done:
                st.grants_done.add(gid)
                rows = st.unreadable.pop(
                    gid, None
                )  # LOAD_LIVENESS_ENV: the sources this grant could not read
                if rows:
                    self.counts["unreadable_reported"] += len(rows)
                    self._send_locked(
                        st.rid,
                        "load_done",
                        rid=st.drid,
                        grant=gid,
                        used=used_field(st.used_pass),
                        unreadable=[
                            [kind, source, why, ranges]
                            for (kind, source), (why, ranges) in sorted(rows.items())
                        ],
                    )
                else:
                    self._send_locked(
                        st.rid, "load_done", rid=st.drid, grant=gid, used=used_field(st.used_pass)
                    )
                n += 1
        self.counts["grants_returned"] += n
        return n

    # ---- 3. load (a loader thread) ----

    def _submit(self, copier, plan, *, source=None, then=None):
        """One `BatchCopier.submit` of `plan_copies` output: `then` runs once every copy of it ran (I3's gate for
        `load_done`, the read-back and sign tasks; the CPU tests' ablations patch this)."""
        dsts, srcs, sizes, ends = plan
        return copier.submit(dsts, srcs, sizes, page_ends=ends, source=source, then=then)

    def _spans(self, runs: Sequence[Grains]) -> List[Tuple[int, int]]:
        """(address, bytes) of grain runs of any machine, waiting (bounded, counted) for an arena not imported yet."""
        try:
            return self.arenas.spans(runs)
        except NotReady:
            machines = sorted({g.machine for g in runs})
            started = self._clock()
            self.counts["arena_waits"] += 1
            self.arenas.wait(machines, self.tun.arena_wait_s)
            self.wait_s["arena"] += self._clock() - started
            return self.arenas.spans(
                runs
            )  # NotReady again: the load fails (re-offerable), never "absent"

    def load(
        self,
        rid: int,
        pages: Sequence[Tuple[int, bytes, int]],
        copier,
        *,
        wait_ready: Optional[Callable[[], None]] = None,
        stamps=None,
        queued_at: Optional[float] = None,
        claim: Optional[Callable[[], bool]] = None,
        issued: Optional[Callable[[], None]] = None,
        after_readback: Optional[Callable[[Optional[int]], None]] = None,
        landed: Optional[Callable[[], None]] = None,
    ) -> LoadResult:
        """Load a confirmed reservation's pages ((group, block hash, page index) each) on `copier`'s stream: the bind
        answer, the copies, `load_done`, the read-back (see the module doc). Never raises: a failure gives the grants
        back and returns ok=False, re-offerable when a fresh lookup may serve the request. `stamps` (TIMELINE_ENV, the
        worker's loader): GPU timing marks on the copier's stream -- `mark(name)` for "issue" (before the wait for
        the pages' previous owner), "start" (after it) and "end" (after the copies), `read()` their intervals once the
        copies ran -- into the request's timeline (only a request with one); `queued_at`: when the executor queued the
        load (the pool's clock: its loader-queue wait). An in-pass load (its landing ticket, connectors/landing_gate.py;
        the worker passes both): `claim()` once the copies are planned, before the first write to a device page --
        False (the gate already failed the ticket) and nothing is written, the load fails re-offerable; `issued()`
        once every copy is queued on the copier's stream and none has failed (after the "end" mark, before the host
        waits for them): the gate records there the event the pass's forward waits for.

        Landed after the H2D (LANDED_AFTER_H2D_ENV, `landed_after_h2d`; the worker passes both callbacks then): the
        read-back's copies are queued on the same stream right behind the H2D, the host waiting for neither, and
        `after_readback(rid)` is told once they are queued (the worker's page-reuse wait: a page this load wrote is
        not given to a new owner before they read it); `after_readback(None)`: no read-back of this load reads its
        pages after load returns (none chosen, or the load failed first) -- told exactly once, on every path, before
        load returns. `landed()` once the host saw the H2D run (the pool's copies and the checked generation reads'),
        before it waits for the read-back: from there on the load is ok (ok=True) -- a bad read-back after it reaches
        the executor through take_bad_verdicts (and the send gate), not as a failed load. A load that fails before
        it calls no `landed()`. Without the switch (or without `after_readback`) neither is called but
        after_readback(None), and the load is as before."""
        told: List[Optional[int]] = []

        def tell(value: Optional[int]) -> None:
            if after_readback is None or told:
                return
            told.append(value)
            try:
                after_readback(value)
            except Exception as exc:  # noqa: BLE001 - the worker's hook: counted, the load goes on
                self.counts["landing_hook_errors"] += 1
                _warn(
                    self.counts["landing_hook_errors"],
                    f"request {rid}: after_readback raised {exc!r}",
                )

        early = self.landed_after_h2d and after_readback is not None
        try:
            return self._load(
                rid,
                pages,
                copier,
                wait_ready=wait_ready,
                stamps=stamps,
                queued_at=queued_at,
                claim=claim,
                issued=issued,
                tell=tell if early else None,
                landed=landed if early else None,
            )
        finally:
            tell(None)

    def _load(
        self,
        rid: int,
        pages: Sequence[Tuple[int, bytes, int]],
        copier,
        *,
        wait_ready,
        stamps,
        queued_at,
        claim,
        issued,
        tell: Optional[Callable[[Optional[int]], None]],
        landed: Optional[Callable[[], None]],
    ) -> LoadResult:
        """`load`'s body; `tell` (LANDED_AFTER_H2D_ENV): the read-back queued behind the H2D, `landed` once it ran."""
        self.counts["loads"] += 1
        with self._lock:
            st = self._state(rid)
            if st is not None and st.bind_load:
                st.load_started = True
                if self.load_liveness and not st.load_first_at:
                    st.load_first_at = self._clock()
            tl = st.tl if st is not None else None
            if tl is not None:
                tl.loads.append(
                    {"start": self._clock() - tl.t0}
                    if queued_at is None
                    else {"queued": float(queued_at) - tl.t0, "start": self._clock() - tl.t0}
                )
        if st is None or not st.bind_load:
            return self._load_failed(st, "no bind for this request", reoffer=True)
        answer = self.take_bind(rid)
        bind_ready = self._clock() if tl is not None else 0.0
        if answer.status != OK:
            return self._load_failed(
                st, f"bind {answer.status}: {answer.detail}", reoffer=answer.status != REFUSED
            )
        win_pages = (
            len(answer.win) if answer.win else answer.vwin.count if answer.vwin is not None else 0
        )
        if st.snapshot and win_pages and win_pages != len(st.snapshot):
            return self._load_failed(
                st,
                f"the end's window snapshot has {win_pages} pages, this rank reads "
                f"{len(st.snapshot)} (another rewind tail?)",
                reoffer=False,
            )
        planned: Dict[Any, List[Tuple[Sequence[Tuple[int, int]], List[Tuple[int, int]]]]] = {}
        #: LOAD_PLAN_NUMPY_ENV: per source, (group, page index, host pieces) rows planned from the region tables
        planned_np: Dict[Any, List[Tuple[int, int, List[Tuple[int, int]]]]] = {}
        tables = self.region_tables
        loaded: List[Tuple[int, int, BoundPage]] = []  # (group, page index, bound page)
        gen_items: List[
            Tuple[Any, int, List[Tuple[int, int]]]
        ] = []  # (GenRead | VictimRead, k, device regions)
        nbytes = 0
        bound = None
        try:
            for group, block_hash, page_index in pages:
                group = int(group)
                block = st.ordinal(block_hash)
                bound = None
                if block is not None and group == self.fa_group:
                    bound = answer.fa.get(block)
                    if (
                        bound is None and block in answer.gen
                    ):  # in a generation rank's HBM: read, checked, then H2D
                        row, k = answer.gen[block]
                        if (
                            tables is not None and group in tables
                        ):  # LOAD_PLAN_NUMPY_ENV: the page index alone
                            gen_items.append((row, k, int(page_index)))
                            nbytes += self._table_bytes[group]
                        else:
                            regions = [
                                (int(a), int(n))
                                for a, n in self.device_regions(group, int(page_index))
                            ]
                            gen_items.append((row, k, regions))
                            nbytes += sum(n for _, n in regions)
                        loaded.append(
                            (group, int(page_index), BoundPage(group, block, (), row.sigs[k]))
                        )
                        continue
                elif block is not None and group == self.win_group:
                    slot = st.snapshot_slot.get(block)
                    bound = (
                        answer.win[slot] if slot is not None and slot < len(answer.win) else None
                    )
                    vw = answer.vwin
                    if (
                        bound is None and vw is not None and slot is not None and slot < vw.count
                    ):  # a lent window
                        if (
                            tables is not None and group in tables
                        ):  # LOAD_PLAN_NUMPY_ENV: the page index alone
                            gen_items.append((vw, slot, int(page_index)))
                            nbytes += self._table_bytes[group]
                        else:
                            regions = [
                                (int(a), int(n))
                                for a, n in self.device_regions(group, int(page_index))
                            ]
                            gen_items.append((vw, slot, regions))
                            nbytes += sum(n for _, n in regions)
                        loaded.append(
                            (group, int(page_index), BoundPage(group, slot, (), vw.sigs[slot]))
                        )
                        continue
                if bound is None:
                    self.counts["bind_short"] += 1
                    return self._load_failed(
                        st, f"layer group {group} block {block} is not in the bind", True
                    )
                if (
                    tables is not None and group in tables
                ):  # LOAD_PLAN_NUMPY_ENV: no tuple per region here
                    spans = self._spans(bound.runs)
                    planned_np.setdefault(self.arenas.source(bound.runs[0]), []).append(
                        (group, int(page_index), spans)
                    )
                    loaded.append((group, int(page_index), bound))
                    nbytes += self._table_bytes[group]
                    continue
                regions = [(int(a), int(n)) for a, n in self.device_regions(group, int(page_index))]
                spans = self._spans(bound.runs)
                source = self.arenas.source(bound.runs[0])
                planned.setdefault(source, []).append((regions, spans))
                loaded.append((group, int(page_index), bound))
                nbytes += sum(n for _, n in regions)
        except Exception as exc:  # noqa: BLE001 - an arena that cannot be reached: the request restarts
            if isinstance(exc, ArenaError) and not isinstance(exc, NotReady):
                # an arena this process can never map (its import failed, it came after the start's imports, it was
                # given back): a fresh lookup would bind the same rows again -- this load recomputes instead
                self._note_unmappable(exc, bound)
                return self._load_failed(st, f"unmappable: {exc}", reoffer=False)
            return self._load_failed(st, f"{type(exc).__name__}: {exc}", reoffer=True)
        failure = None
        copy_started = time.perf_counter()
        stamps = stamps if tl is not None else None
        issue = gen_s = 0.0
        rb: Optional[dict] = None
        if (
            claim is not None and not claim()
        ):  # nothing queued yet: the grants go back, no page was written
            return self._load_failed(st, "the landing gate refused the claim", reoffer=True)
        try:
            if stamps is not None:
                stamps.mark("issue")
            if wait_ready is not None:
                wait_ready()  # the copies go after the pages' previous owner released them
            if stamps is not None:
                stamps.mark("start")
            tickets = [
                self._submit(copier, plan_copies(rows, to_host=False), source=source)
                for source, rows in planned.items()
            ]
            tickets += [
                self._submit(copier, plan_rows_table(tables, rows, to_host=False), source=source)
                for source, rows in planned_np.items()
            ]
            if tl is not None:
                issue = self._clock()
            gen_tickets, failure = self._gen_load(st, gen_items, copier)
            if tl is not None:
                gen_s = self._clock() - issue
            if stamps is not None:
                stamps.mark("end")
            if issued is not None and failure is None:
                issued()
            if (
                tell is not None and failure is None
            ):  # behind the H2D on this stream: it reads what landed
                rb = self._queue_read_back(st, loaded, copier, early=True)
                tell(rid if rb["queued"] else None)
            self._wait_copies(copier, tickets + gen_tickets)
        except Exception as exc:  # noqa: BLE001 - the copier drained the stream before it raised (I3)
            if rb is not None:
                self._cancel_read_back(st, rb, copier)
            return self._load_failed(st, f"copy failed: {type(exc).__name__}: {exc}", reoffer=True)
        if failure is not None:  # nothing pulled from a generation rank went H2D unchecked
            reason, reoffer = (
                failure  # a bad check reached the directory from the mover (meta stage "pad")
            )
            return self._load_failed(st, reason, reoffer=reoffer)
        self.ms["load_copy"].add((time.perf_counter() - copy_started) * 1e3)
        copied = self._clock() if tl is not None else 0.0
        gpu: Dict[str, float] = {}
        if stamps is not None:
            try:
                gpu = dict(stamps.read())
            except Exception:  # noqa: BLE001 - a readout only
                gpu = {}
        fa_blocks = sum(1 for g, _i, _b in loaded if g == self.fa_group)
        bucket = next(
            (f"le_{b}" for b in LOAD_BUCKETS if fa_blocks <= b), f"over_{LOAD_BUCKETS[-1]}"
        )
        kinds = self._pool_kinds(loaded, answer)
        with self._lock:
            st.loaded = True
            st.loaded_end = int(st.bind_job["hit"]) if st.bind_job is not None else 0
            fa_loaded = [bound for g, _i, bound in loaded if g == self.fa_group]
            self._add_pool_blocks_locked(st, kinds)  # (before `used` takes this load's blocks)
            st.used_pass = block_runs(bound.block for bound in fa_loaded)
            st.used = merge_runs(st.used, st.used_pass)
            # what the bind granted and this load did not write: served from the rank's own reuse tree (the
            # scheduler loads [first, hit) of a bind over [0, hit)) -- never moved nor handed over as this request's
            self.counts["bound_unloaded_blocks"] += max(
                0, len(answer.fa) - sum(1 for b in fa_loaded if b.block in answer.fa)
            )
            if self.load_is_move:  # (off: nothing of M4 runs, not even this count)
                st.move_blocks += sum(1 for bound in fa_loaded if bound.move)
            self.counts["load_pages"] += len(loaded)
            self.counts["load_bytes"] += nbytes
            if self.keep_loaded_sigs:
                st.loaded_sigs = {(int(g), int(i)): int(bound.sig) for g, i, bound in loaded}
            self.counts["load_moved_pages"] += sum(1 for _g, _i, bound in loaded if bound.move)
            self.load_blocks[bucket] += 1
            self._return_grants_locked(
                st
            )  # the copies reading the grains ran: the read counts go back (I3)
        if (
            rb is not None
        ):  # LANDED_AFTER_H2D_ENV: the pages are in, the pass may compute over them from here on
            self.counts["landed_early"] += 1
            if landed is not None:
                try:
                    landed()
                except Exception as exc:  # noqa: BLE001 - the worker's hook: counted, the verdict still comes
                    self.counts["landing_hook_errors"] += 1
                    _warn(
                        self.counts["landing_hook_errors"],
                        f"request {st.drid}: landed raised {exc!r}",
                    )
        readback_started = time.perf_counter()
        posted = (
            self._read_back(st, loaded, copier)
            if rb is None
            else self._finish_read_back(st, rb, copier)
        )
        self.ms["load_readback"].add((time.perf_counter() - readback_started) * 1e3)
        with self._lock:
            st.readback_at = readback_started
            self._settle_locked(st)
            if tl is not None and tl.loads:
                tl.loads[-1] = self._timeline_load(
                    tl, bind_ready, copied, loaded, answer, issue=issue, gen_s=gen_s, gpu=gpu
                )
        self._maybe_report()
        return LoadResult(True, pages=len(loaded), nbytes=nbytes, readback_pages=posted)

    def _pool_kinds(self, loaded, answer) -> List[Tuple[int, str]]:
        """(block, source) of a load's full-attention pages (POOL_TOKEN_SOURCES; the loader thread, no lock)."""
        out = []
        for group, _page, bound in loaded:
            if group != self.fa_group:
                continue
            if bound.runs:
                grains = bound.runs[0]
                where = (
                    "hbm"
                    if is_device_location(grains.numa)
                    else "host_local"
                    if grains.machine == self.machine
                    else "host_remote"
                )
            else:  # read through the landing pad: a generation rank's HBM, or a lender's lent pages
                row = answer.gen.get(bound.block)
                where = "lent" if row is not None and isinstance(row[0], VictimRead) else "gen"
            out.append((bound.block, where))
        return out

    @staticmethod
    def _add_pool_blocks_locked(st: _Req, kinds: Sequence[Tuple[int, str]]) -> None:
        """A load's (block, source) into its request's run (`pool_blocks`), the blocks an earlier load of the run
        wrote (`used`) left out."""
        if st.used:
            seen = {b for first, count in st.used for b in range(first, first + count)}
            kinds = [(b, where) for b, where in kinds if b not in seen]
        blocks = st.pool_blocks
        for _b, where in kinds:
            blocks[where] = blocks.get(where, 0) + 1

    def _note_tokens_locked(self, st: _Req, isl: Optional[int], local) -> None:
        """The hand-off's prompt-token ledger (tokens_*): its prompt tokens (`isl`, else its full blocks'), those its
        rank's own reuse tree served (`local`), those its loads brought from the pool by source, the rest computed."""
        tpb = self.tokens_per_block
        prompt = int(isl) if isl is not None else st.blocks * tpb
        tree = sum(int(count) for _first, count in local) * tpb if local else 0
        pool = 0
        counts = self.counts
        for where, blocks in st.pool_blocks.items():
            counts[f"tokens_pool_{where}"] += blocks * tpb
            pool += blocks * tpb
        counts["tokens_requests"] += 1
        counts["tokens_prompt"] += prompt
        counts["tokens_tree"] += tree
        counts["tokens_computed"] += max(0, prompt - tree - pool)
        if tree + pool > prompt:
            counts["tokens_unbalanced"] += 1

    def _timeline_load(
        self,
        tl: Timeline,
        bind_ready: float,
        copied: float,
        loaded,
        answer,
        *,
        issue: float = 0.0,
        gen_s: float = 0.0,
        gpu: Optional[Mapping[str, float]] = None,
    ) -> dict:
        """Under self._lock (the loader thread, TIMELINE_ENV): a load's timeline entry -- bind_ready, issue (its copies
        submitted), copied (seen done), done (its read-back's copies ran too); gen_s, the host's time in the
        generation reads; the GPU's gpu_wait_ms (issue to the first byte: the wait for the pages' previous owner)
        and gpu_copy_ms (the copies), with `stamps` -- and its bytes by source."""
        by = {"local": 0, "remote": 0, "gen": 0}
        for group, _page, bound in loaded:
            where = (
                "gen"
                if not bound.runs
                else ("local" if bound.runs[0].machine == self.machine else "remote")
            )
            by[where] += self._tl_page_bytes.get(group, 0)
        extra = {k: round(float(v), 3) for k, v in (gpu or {}).items()}
        return dict(
            tl.loads[-1],
            bind_ready=bind_ready - tl.t0,
            issue=(issue or bind_ready) - tl.t0,
            copied=copied - tl.t0,
            done=self._clock() - tl.t0,
            ok=True,
            pages=len(loaded),
            bind_s=round(float(answer.waited_s), 4),
            gen_s=round(gen_s, 4),
            **extra,
            **by,
        )

    def note_schedulable(self, rid: int) -> None:
        """The connector resumed the request after its load (TIMELINE_ENV; executor thread, O(1)): its timeline's
        `schedulable`, and its last load's."""
        if not self.timeline:
            return
        with self._lock:
            st = self._state(rid)
            tl = st.tl if st is not None else None
            if tl is None:
                return
            now = self._clock()
            tl.mark("schedulable", now, first=False)
            if tl.loads:
                tl.loads[-1] = dict(tl.loads[-1], schedulable=now - tl.t0)

    def _gen_cpu_snapshot(self) -> Dict[str, List[float]]:
        """GEN_LOAD_CPU_ENV's parts so far: {part: [thread CPU ms, wall ms, calls]}."""
        with self._gen_cpu_lock:
            return {
                k: [round(v[0] * 1e3, 3), round(v[1] * 1e3, 3), int(v[2])]
                for k, v in sorted(self.gen_load_cpu.items())
            }

    def _gen_cpu_add(self, part: str, cpu0: float, wall0: float) -> None:
        """GEN_LOAD_CPU_ENV: the time since (cpu0, wall0) -- time.thread_time(), time.perf_counter() -- into `part`."""
        cpu, wall = time.thread_time() - cpu0, time.perf_counter() - wall0
        with self._gen_cpu_lock:
            rec = self.gen_load_cpu.setdefault(part, [0.0, 0.0, 0])
            rec[0] += cpu
            rec[1] += wall
            rec[2] += 1

    def _gen_load(self, st: _Req, items: List[Tuple[GenRead, int, List[Tuple[int, int]]]], copier):
        """A load's pages held in generation ranks' HBM: pulled by this machine's mover into slices of the landing pad,
        one `pull` task a piece of at most gen_piece_bytes (the mover reads it over the NIC, then checks it against
        the writers' signatures, and only then answers), `pad_inflight` in flight (2: one read while the one before
        is checked; PAD_INFLIGHT_ENV); only a piece whose check passed (`_pad_checked`) is copied H2D into its pages,
        its slice free again once those copies ran -- later pieces are read and checked while it is copied. Returns (the
        H2D tickets, None) or (the tickets, (reason, reoffer)) -- nothing unchecked was copied; a bad check reached
        the directory from the mover itself (its `verified`, meta stage "pad": the source's objects are voided there,
        this request's new end stays acceptable). Each slice is taken under a reservation generation (RegionPool): the
        pull's answer names it (meta slice, gen) and is taken only for that reservation, and its bytes are copied H2D
        only while the slice is still out under it. A slice the mover may still write is never reused: one whose pull
        went unanswered in time, was answered `unsafe`, or ran past its timeout (`timed_out`) is retired for good
        (`_retire_slice`, pad_retired and its bytes counted) -- no late answer and no `pull_ended` brings it back,
        neither proves the read's GETs ended (NIXL's release is not a fence); only a fence of its source would
        (reserved, PAD_FENCE_ENV)."""
        if not items:
            return [], None
        self.counts["gen_read_loads"] += 1
        if self.load_liveness:
            below = self._pad_below_floor()
            if below is not None:
                return [], below
        if not self._pad_rows:
            self.counts["gen_reads_unreadable"] += 1
            return [], ("no landing pad on this rank for pulls of generation HBM", False)
        wait_s = float(self.tun.gen_read_timeout_s) + float(self.tun.verify_timeout_s)
        prof = self.gen_load_cpu is not None
        if prof:
            c0, w0 = time.thread_time(), time.perf_counter()
        pieces: List[Tuple[tuple, list]] = []
        # one source per piece (a generation rank, or a lender's layer group), at most a slice's pages
        for item in items:
            row = item[0]
            victim = isinstance(row, VictimRead)
            group = row.group if victim else self.fa_group
            key = (
                ("victim", row.instance, row.rank, group)
                if victim
                else (row.instance, row.rank, row.generation)
            )
            fits = self._pad_bytes // (self._gpp[group] * GRAIN_BYTES)
            if fits < 1:
                self.counts["gen_reads_unreadable"] += 1
                return [], (f"no landing pad slice holds a page of layer group {group}", False)
            if pieces and pieces[-1][0] == key and len(pieces[-1][1]) < fits:
                pieces[-1][1].append(item)
            else:
                pieces.append((key, [item]))
        if prof:
            self._gen_cpu_add("pieces", c0, w0)
        tickets: List[Any] = []
        unseen: Deque[Any] = (
            deque()
        )  # H2D tickets nobody waited for yet: their slices come back once seen done
        pending: Deque[dict] = deque()
        failure = None

        def free(p: dict, abandon: bool = False) -> None:
            """The piece's slice back, once -- when the mover answered that its read wrote all it ever will (read,
            failed, void, refused) and within its timeout; otherwise (`abandon` with no answer yet, an answer unsafe or
            timed out) retired for good."""
            with p["lock"]:
                if p["freed"] or p["retired"]:
                    return
                retire = self._pad_may_still_write(p["done"].is_set(), p["fields"])
                if retire:
                    p["retired"] = True
                    p["abandoned"] = abandon and not p["done"].is_set()
                else:
                    p["freed"] = True
            if retire:
                self._retire_slice(p)
            else:
                self.pad.release(p["region"])

        def ended(p: dict) -> None:
            """The mover's `pull_ended`: the read answered unsafe has ended as far as the mover can tell -- counted
            (pad_ended_kept); its slice stays retired (closing endpoints and letting the transfer go stop no GET the
            NIC posted)."""
            with p["lock"]:
                p["ended"] = True
            with self._lock:
                self.counts["pad_ended_kept"] += 1

        def finish(p: dict) -> Optional[tuple]:
            started = self._clock()
            if prof:
                c1, w1 = time.thread_time(), time.perf_counter()
            answered = p["done"].wait(wait_s)
            self.wait_s["gen_pull"] += self._clock() - started
            if prof:
                self._gen_cpu_add("answer", c1, w1)
                c1, w1 = time.thread_time(), time.perf_counter()
            source, group = p["source"], p["group"]
            gpp, page_bytes = self._gpp[group], self._page_bytes[group]
            victim = p["key"][0] == "victim"
            if not answered:
                free(
                    p, abandon=True
                )  # the mover may still write the slice: freed by its late answer
                self.counts["gen_read_errors"] += 1
                if self.load_liveness:
                    self._note_unreadable(st, p, "timeout")
                return f"the mover did not answer a pull of {source}'s HBM in time", True
            fields = p["fields"]
            how = fields.get("pull")
            self.wait_s["gen_read"] += float(fields.get("read_s") or 0.0)
            if self.load_liveness:
                self._src_answered(source)
            if (
                how != "read"
            ):  # nothing was checked, nothing of it is used; the source's bytes are not suspect
                free(p)
                if (
                    how == "void"
                ):  # a lent slot taken back (or re-lent) since the answer: a miss (I29)
                    self.counts["victim_read_void"] = self.counts.get("victim_read_void", 0) + 1
                    return (
                        f"victim_read_void: {source}'s lender took slots back: {fields.get('error')}",
                        True,
                    )
                if how == "refused":
                    self.counts["gen_reads_unreadable"] += 1
                    return (
                        f"the mover refused a pull of {source}'s HBM: {fields.get('error')}",
                        False,
                    )
                self.counts["gen_read_errors"] += 1
                if self.load_liveness:
                    self._note_unreadable(st, p, "unsafe" if how == "unsafe" else "failed")
                return f"a read of {source}'s HBM failed: {fields.get('error')}", True
            kind = (
                "victim_read" if victim else "gen_read"
            )  # victim counters only once there are victim reads
            for k, n in (
                ("pieces", 1),
                ("pages", len(p["piece"])),
                ("bytes", len(p["piece"]) * page_bytes),
            ):
                self.counts[f"{kind}_{k}"] = self.counts.get(f"{kind}_{k}", 0) + n
            if not self._pad_checked(fields):
                free(p)
                bad = bool(fields.get("mismatch_pages") or fields.get("bad_pages"))
                if fields.get("mismatch_pages") and p["region"].index in self._pad_once_retired:
                    with (
                        self._lock
                    ):  # (a late write of the read the slice carried before may be what differs)
                        self.counts["false_mismatch_void"] = (
                            self.counts.get("false_mismatch_void", 0) + 1
                        )
                self.counts["gen_read_bad"] += int(bad)
                self.counts["gen_read_errors"] += int(not bad)
                why = (
                    "gen_read_mismatch"
                    if fields.get("mismatch_pages")
                    else "gen_read_nonfinite"
                    if fields.get("bad_pages")
                    else "gen read check refused"
                )
                return f"{why}: {fields.get('first') or fields.get('error') or fields}", False
            region = p["region"]
            if not self.pad.holds(
                region
            ):  # (never: the slice is this piece's until its H2D copies ran)
                with self._lock:
                    self.counts["pad_gen_mismatch"] += 1
                return (
                    f"landing pad slice {region.index} is no longer out under reservation {region.gen}: its bytes "
                    "are not this piece's",
                    True,
                )
            if prof:
                self._gen_cpu_add("check", c1, w1)
                c1, w1 = time.thread_time(), time.perf_counter()
            if all(
                isinstance(target, int) for _row, _k, target in p["piece"]
            ):  # LOAD_PLAN_NUMPY_ENV: page indices
                plan = plan_rows_table(
                    self.region_tables,
                    [
                        (group, target, [(region.address + j * gpp * GRAIN_BYTES, page_bytes)])
                        for j, (_row, _k, target) in enumerate(p["piece"])
                    ],
                    to_host=False,
                )
            else:
                plan = plan_copies(
                    [
                        (regions, [(region.address + j * gpp * GRAIN_BYTES, page_bytes)])
                        for j, (_row, _k, regions) in enumerate(p["piece"])
                    ],
                    to_host=False,
                )
            if prof:
                self._gen_cpu_add("plan", c1, w1)
                c1, w1 = time.thread_time(), time.perf_counter()
            with p["lock"]:
                p["freed"] = True  # by the H2D copies' end, below
            try:
                ticket = self._submit(copier, plan, then=self._pad_after_h2d(region))
            except (
                BaseException
            ):  # its `then` is dropped: the slice back here (load() fails the load)
                self._pad_back_after_failed_h2d(region)
                raise
            if prof:
                self._gen_cpu_add("submit", c1, w1)
            tickets.append(ticket)
            unseen.append(ticket)
            return None

        def slice_free():
            """A free pad slice: this loader's own oldest piece first (its answer, then its H2D copies), only then a
            bounded wait on another loader's."""
            nonlocal failure
            while True:
                region = self.pad.take(timeout=0)
                if region is not None or failure is not None:
                    return region
                if pending:
                    failure = finish(pending.popleft())
                elif unseen:
                    if prof:
                        c2, w2 = time.thread_time(), time.perf_counter()
                    copier.wait(unseen.popleft())
                    if prof:
                        self._gen_cpu_add("slice_wait", c2, w2)
                else:
                    return self.pad.take(timeout=self.tun.check_take_s)

        try:
            for key, piece in pieces:
                region = slice_free()
                if failure is not None:
                    if region is not None:
                        self.pad.release(region)
                    break
                if region is None:
                    failure = ("no free landing pad slice", True)
                    break
                if prof:
                    c3, w3 = time.thread_time(), time.perf_counter()
                numa, seg, first = self._pad_rows[region.index]
                victim = key[0] == "victim"
                if (
                    not victim and self.tun.egress_schedule
                ):  # the answer's egress schedule: never ahead of it
                    due = max(paced_start(row, k, time.monotonic()) for row, k, _r in piece)
                    if wait_until(due):
                        self.counts["egress_paced"] += 1
                group = key[3] if victim else self.fa_group
                source = f"{key[1]}/{key[2]}" if victim else f"{key[0]}/{key[1]}"
                p = {
                    "piece": piece,
                    "key": key,
                    "region": region,
                    "done": threading.Event(),
                    "fields": None,
                    "abandoned": False,
                    "freed": False,
                    "retired": False,
                    "ended": False,
                    "lock": threading.Lock(),
                    "group": group,
                    "source": source,
                }

                def on_result(op, fields, _payload, p=p):
                    if op == "pull_ended":  # after an answer with `ends`: its read has ended
                        ended(p)
                        return
                    if not self._pad_answer_for(
                        p["region"], fields
                    ):  # another reservation's: never taken
                        with self._lock:
                            self.counts["pad_stale_answers"] += 1
                        return
                    with p["lock"]:
                        p["fields"] = fields
                        p["done"].set()
                        late = p["retired"]
                    if late:  # answered after its loader gave up: the slice stays retired
                        with self._lock:
                            self.counts["pad_late_answers"] += 1

                gpp = self._gpp[group]
                if victim:  # a lender's lent slots, each with the generation it landed at (I29: checked by the mover)
                    src = {
                        "kind": "victim",
                        "instance": key[1],
                        "rank": key[2],
                        "group": group,
                        "slots": [list(row.slots[k]) for row, k, _r in piece],
                    }
                else:
                    src = {
                        "instance": key[0],
                        "rank": key[1],
                        "generation": key[2],
                        "pages": [int(row.pages[k]) for row, k, _r in piece],
                    }
                header = {
                    "kind": "pull",
                    "group": group,
                    "rid": st.drid,
                    "version": 0,
                    "pages": [[[numa, seg, first + j * gpp, gpp]] for j in range(len(piece))],
                    "source": src,
                    "timeout_s": float(self.tun.gen_read_timeout_s),
                    "meta": {
                        "grants": sorted({row.grant for row, _k, _r in piece}),
                        "stage": "pad",
                        "slice": region.index,
                        "gen": region.gen,
                    },
                }
                try:
                    p["task"] = self.mover.post(
                        header, pack_u64([row.sigs[k] for row, k, _r in piece]), on_result
                    )
                except Exception as exc:  # noqa: BLE001 - never read, never used
                    self.pad.release(region)
                    failure = (f"a pull of {source}'s HBM could not be posted: {exc}", True)
                    break
                if prof:
                    self._gen_cpu_add("post", c3, w3)
                pending.append(p)
                if (
                    len(pending) >= self.tun.pad_inflight
                ):  # the oldest checked while the later ones are read
                    failure = finish(pending.popleft())
                    if failure is not None:
                        break
            while pending and failure is None:
                failure = finish(pending.popleft())
        finally:
            for p in (
                pending
            ):  # after a failure: the slices still being pulled come back with their answers
                p["done"].wait(wait_s)
                free(p, abandon=True)
        return tickets, failure

    # ---- LOAD_LIVENESS_ENV: a load through the landing pad never loops ----

    @staticmethod
    def _piece_source(key: tuple) -> Tuple[str, str, int]:
        """A pad piece's source as the directory names it: (kind, instance, rank) -- "gen" or "victim"."""
        if key[0] == "victim":
            return "victim", str(key[1]), int(key[2])
        return "gen", str(key[0]), int(key[1])

    def _note_unreadable(self, st: _Req, p: dict, why: str) -> None:
        """A pull of piece `p`'s source failed for the request (`why`: timeout -- unanswered, counted for its source in
        a row --, unsafe, failed): every grant of the request with rows of that source names it, with those rows'
        blocks, on its load_done (`unreadable`; the directory quarantines the source)."""
        kind, instance, rank = self._piece_source(p["key"])
        source = f"{instance}/{rank}"
        victim = kind == "victim"
        with self._lock:
            if why == "timeout":
                st.unanswered[source] = st.unanswered.get(source, 0) + 1
                self._src_unanswered[source] = self._src_unanswered.get(source, 0) + 1
            rows = [
                r
                for r in st.gen_reads
                if isinstance(r, VictimRead) == victim
                and str(r.instance) == instance
                and int(r.rank) == rank
            ]
            grants = {int(r.grant) for r in rows}
            vw = st.vwin
            if victim and vw is not None and str(vw.instance) == instance and int(vw.rank) == rank:
                grants.add(int(vw.grant))  # its window: the source, no full-attention blocks
            for g in grants:
                entry = st.unreadable.setdefault(g, {}).setdefault((kind, source), [why, []])
                have = {(a, b) for a, b in entry[1]}
                have |= {(int(r.first), int(r.count)) for r in rows if int(r.grant) == g}
                entry[1] = [[a, b] for a, b in sorted(have)]

    def _src_answered(self, source: str) -> None:
        """The mover answered a pull of `source` (whatever it says): its unanswered pulls in a row start again."""
        with self._lock:
            self._src_unanswered.pop(source, None)

    def _load_deadline(self, st: _Req, reason: str) -> bool:
        """Whether a load that failed re-offerable may be offered again: not once the request's first load is
        load_deadline_s old, nor once one of the sources it could not read left unanswered_max pulls unanswered in a
        row (the request's, or this rank's): it recomputes then -- counted load_deadline_recompute (its blocks and
        tokens; load_deadline_age / load_deadline_unanswered: which limit)."""
        age = self._clock() - st.load_first_at if st.load_first_at else 0.0
        with self._lock:
            streak = max(
                [*st.unanswered.values(), *(self._src_unanswered.get(s, 0) for s in st.unanswered)],
                default=0,
            )
        over_age, over_streak = age >= self.tun.load_deadline_s, streak >= self.tun.unanswered_max
        if not (over_age or over_streak):
            return True
        hit = int(st.bind_job["hit"]) if st.bind_job is not None else 0
        with self._lock:
            self.counts["load_deadline_recompute"] += 1
            self.counts["load_deadline_recompute_blocks"] += hit
            self.counts["load_deadline_recompute_tokens"] += hit * int(self.tokens_per_block)
            self.counts["load_deadline_age" if over_age else "load_deadline_unanswered"] += 1
            n = self.counts["load_deadline_recompute"]
        limit = (
            f"{age:.1f} s after its first load"
            if over_age
            else f"{streak} pulls of one source unanswered in a row"
        )
        _warn(
            n,
            f"rank {self.rank}: load deadline: request {st.drid} ({limit}; {reason}) recomputes {hit} blocks "
            f"instead of being offered again ({n} so far)",
        )
        return False

    def _retire_slice(self, p: dict) -> None:
        """Piece `p`'s pad slice is retired for good -- its pull unanswered when its loader gave up, answered unsafe,
        or past its timeout: a GET of it may still land -- counted (pad_retired, pad_retired_bytes, disclosed on the
        stats line) and listed for its source; back only with a fence of the source (reserved, PAD_FENCE_ENV:
        `_on_fence`)."""
        source = p["source"]
        with self._lock:
            self.counts["pad_retired"] += 1
            self.counts["pad_retired_bytes"] += int(p["region"].nbytes)
            if self.load_liveness:
                self.counts["slices_retired"] += 1
            listed = self._retired.setdefault(source, [])
            listed.append(p)
            ask = (
                self.pad_fence
                and len(listed) >= RETIRED_FENCE_SLICES
                and source not in self._fence_pending
            )
            if ask:
                self._fence_pending.add(source)
                covered = list(listed)
            n = self.counts["pad_retired"]
        why = (
            "unanswered"
            if p.get("abandoned")
            else "answered timed out"
            if (p["fields"] or {}).get("timed_out")
            else "answered unsafe"
        )
        _warn(
            n,
            f"rank {self.rank}: a landing pad slice is retired for good (a pull of {source}'s HBM {why}: a GET "
            f"of it may still land); {self._retired_slices()} of {len(self._pad_rows)} retired",
        )
        if ask:
            self._ask_fence(p["key"], source, covered)

    def _retired_slices(self) -> int:
        with self._lock:
            return sum(len(v) for v in self._retired.values())

    def _pad_floor(self) -> int:
        """The landing pad's usable slices below which this rank's pad loads recompute (PAD_FLOOR_SLICES_ENV)."""
        return int(self.tun.pad_floor_slices or self.tun.pad_inflight)

    def _pad_below_floor(self) -> Optional[Tuple[str, bool]]:
        """The failure of a pad load once the pad's usable slices (all but the retired ones) are below its floor --
        it recomputes (not re-offerable; counted pad_floor_recompute) -- or None. Logged once each time it falls
        below, and once when it is back above (a fence of a source brought slices back)."""
        total, retired, floor = len(self._pad_rows), self._retired_slices(), self._pad_floor()
        below = total > 0 and total - retired < floor
        with self._lock:
            crossed, self._below_floor = below != self._below_floor, below
            if below:
                self.counts["pad_floor_recompute"] += 1
        if crossed:
            _log(
                "warning" if below else "info",
                f"rank {self.rank}: landing pad "
                + (
                    f"below its floor: {total - retired} of {total} slices usable ({retired} retired for good, floor "
                    f"{floor}): this rank's pulls of generation / lender HBM recompute from here on"
                    if below
                    else f"back above its floor ({total - retired} of {total} slices usable, floor {floor})"
                ),
            )
        if not below:
            return None
        return (
            f"the landing pad is below its floor ({total - retired} of {total} slices usable, {retired} retired "
            f"for good; floor {floor})",
            False,
        )

    def _ask_fence(self, key: tuple, source: str, covered: List[dict]) -> None:
        """Reserved (PAD_FENCE_ENV): ask this machine's mover to fence `source` -- posted behind every pull of
        `covered` -- naming their pull tasks. Not posted: the slices stay retired."""
        kind, instance, rank = self._piece_source(key)
        header = {
            "kind": "fence_source",
            "source": {"kind": kind, "instance": instance, "rank": rank},
            "tasks": sorted(int(p["task"]) for p in covered if p.get("task") is not None),
        }
        try:
            self.mover.post(
                header, b"", lambda op, fields, _payload: self._on_fence(source, covered, fields)
            )
        except Exception as exc:  # noqa: BLE001 - not posted: the slices stay retired, asked again later
            with self._lock:
                self._fence_pending.discard(source)
                self.counts["fence_failed"] += 1
                n = self.counts["fence_failed"]
            _warn(n, f"rank {self.rank}: a fence of source {source} could not be posted: {exc}")

    def _on_fence(self, source: str, covered: List[dict], fields: Mapping[str, Any]) -> None:
        """Reserved (PAD_FENCE_ENV): the mover's answer to `_ask_fence` -- op `fenced` with `ok` (no pull of `source`
        posted before it writes any more, but those it lists in `unsafe_tasks`). With ok, the slices of `covered`
        whose task is not listed (and no late answer freed meanwhile) come back; otherwise they stay retired."""
        ok = bool(fields.get("ok")) and "error" not in fields
        unsafe = {int(t) for t in fields.get("unsafe_tasks") or ()}
        freed: List[dict] = []
        if ok:
            for p in covered:
                if p.get("task") is None or int(p["task"]) in unsafe:
                    continue
                with p["lock"]:
                    if (
                        p["done"].is_set() and not p["retired"] and p["freed"]
                    ):  # its late answer freed it
                        continue
                    p["freed"], p["retired"] = True, False
                freed.append(p)
        with self._lock:
            self._fence_pending.discard(source)
            self.counts["fences" if ok else "fence_failed"] += 1
            self.counts["slices_recovered_fence"] += len(freed)
            listed = self._retired.get(source)
            if listed is not None:
                listed[:] = [q for q in listed if not any(q is p for p in freed)]
                if not listed:
                    self._retired.pop(source, None)
        for p in freed:
            self._pad_once_retired.add(p["region"].index)
            self.pad.release(p["region"])
        _log(
            "info" if ok else "warning",
            f"rank {self.rank}: source {source} "
            + (
                f"fenced by the mover: {len(freed)} retired pad slices back"
                if ok
                else f"not fenced ({fields.get('error') or 'not ok'}): its slices stay retired"
            ),
        )

    @staticmethod
    def _pad_answer_for(region: Any, fields: Mapping[str, Any]) -> bool:
        """Whether a pull's answer is for the reservation of pad slice `region` the piece was posted under (its meta
        slice, gen): another's is never taken -- a link handing answers to the wrong piece is refused here (counted
        pad_stale_answers; that piece times out and its slice is retired). The CPU world's ablation patches this: every
        answer taken."""
        meta = fields.get("meta") or {}
        return meta.get("slice") == region.index and meta.get("gen") == region.gen

    @staticmethod
    def _pad_may_still_write(answered: bool, fields: Optional[Mapping[str, Any]]) -> bool:
        """Whether a GET of a pull may still land in its pad slice: no answer yet, or an answer saying its read may
        still write (`pull` "unsafe") or ran past its timeout (`timed_out`: NIXL said DONE late -- its status is the
        transfer's last request's, an earlier one may still be in flight). The CPU world's ablation patches this:
        such a slice goes back at once."""
        f = fields or {}
        return not answered or f.get("pull") == "unsafe" or bool(f.get("timed_out"))

    def _pad_after_h2d(self, region: Any) -> Callable[[Any], None]:
        """The `then` of a checked piece's H2D copies: its pad slice back once they ran. The CPU world's ablation
        patches this: the slice back at once, its copies still queued (returning None)."""
        return lambda _t: self.pad.release(region)

    def _pad_back_after_failed_h2d(self, region: Any) -> None:
        """A checked piece whose H2D submit raised: the copier drops a failed ticket's `then`, so its slice goes back
        here -- after the copier drained the stream, RegionPool.release still waiting for anything queued over it --;
        a stream nothing shows drained keeps it out, retired (counted). (The device world, g1 seed 0: an injected
        cudaMemcpyAsync failure left a slice of ctx:c0:3 out for good.)"""
        try:
            self.pad.release(region)
        except Exception as exc:  # noqa: BLE001 - its copies cannot be shown run: never reused
            with self._lock:
                self.counts["pad_retired"] += 1
                self.counts["pad_retired_bytes"] += int(region.nbytes)
            _warn(
                self.counts["pad_retired"],
                f"rank {self.rank}: a landing pad slice whose H2D copies failed "
                f"cannot be shown free ({type(exc).__name__}: {exc}): that slice is retired",
            )

    @staticmethod
    def _pad_checked(fields: Mapping[str, Any]) -> bool:
        """Whether a read piece's check passed -- the mover's answer to its `pull`: only then is it copied H2D (the
        CPU world's ablation patches this: a piece copied whatever its check said)."""
        return bool(fields.get("ok"))

    @staticmethod
    def _wait_copies(copier, tickets) -> None:
        """Every copy of `tickets` ran: only now may `load_done` give the source grains back (I3)."""
        for ticket in tickets:
            copier.wait(ticket)

    def note_reference(
        self,
        compared: int,
        bad: int,
        missing: int,
        first_bad: Optional[str] = None,
        classes: Optional[Mapping[str, int]] = None,
        first_unexplained: Optional[str] = None,
    ) -> None:
        """The reference arm's comparison of one load with the Mooncake store's copy (worker._reference_compare).
        With its evidence (`classes`, reference_evidence.classify_bad): its bad pages counted by why on the stats line
        -- ref_after_release_pages, ref_multi_writer_pages, ref_unsigned_window_pages, ref_unexplained_pages -- and
        only the unexplained ones warned of; without it, every bad page as before."""
        with self._lock:
            self.counts["reference_compared"] += int(compared)
            self.counts["reference_bad"] += int(bad)
            self.counts["reference_missing"] += int(missing)
            for why, n in (classes or {}).items():
                self.counts[why] = self.counts.get(why, 0) + int(n)
            unexplained = self.counts.get("ref_unexplained_pages", 0)
        if classes is None:
            if bad:
                _warn(
                    self.counts["reference_bad"],
                    f"rank {self.rank}: {bad} loaded pages differ from the reference "
                    f"store's copy (first {first_bad})",
                )
        elif classes.get("ref_unexplained_pages"):
            _warn(
                unexplained,
                f"rank {self.rank}: {int(classes['ref_unexplained_pages'])} loaded pages differ from "
                f"the reference store's copy, unexplained (first {first_unexplained})",
            )

    def loaded_sigs(self, rid: int) -> Optional[Dict[Tuple[int, int], int]]:
        """The request's last load's page signatures ((group, page) -> the writer's signature its read-back checks),
        taken once (`keep_loaded_sigs`; the reference comparison's classes), or None."""
        with self._lock:
            st = self._state(rid)
            if st is None:
                return None
            out, st.loaded_sigs = st.loaded_sigs, None
            return out

    def note_rebased(self, rid: int, blocks: Sequence[int]) -> None:
        """The connector saw a commit rebase `blocks` (full attention) onto another page after the pool's books named
        theirs -- KVCM's own reuse tree swapped in another byte version of the same tokens (the pool's
        loaded or signed version is then not what goes to the generation rank). Kept for the hand-off
        (REBASED_HANDOFF_ENV: out of `used`, into `rebased`; counted either way); one after the hand-off is only
        counted."""
        with self._lock:
            st = self._state(rid)
            if st is None:
                self.counts["rebased_after_handoff"] += len(blocks)
                return
            st.rebased.update(int(b) for b in blocks)

    def note_discarded(self, tokens: int, cause: str) -> None:
        """A run of a request thrown away after it computed `tokens` context tokens (the connector's request_reset:
        `cause` verdict / paused / in_pass / restart): tokens_computed_discarded and tokens_computed_discarded_<cause>
        -- context work no hand-off's tokens_computed holds (the run again computes them once more)."""
        if tokens > 0:
            with self._lock:
                self.counts["tokens_computed_discarded"] += int(tokens)
                key = f"tokens_computed_discarded_{cause}"
                self.counts[key] = self.counts.get(key, 0) + int(tokens)

    def note_recomputed(self, blocks: int, reason: str, on_gen: int = 0) -> None:
        """Blocks the pool owned (host grains, or a generation rank's HBM: on gen and not landed counts) that a request
        computes anyway, and why -- the readout's `recomputed_owned_blocks` by reason; `on_gen` of them were in a
        generation rank's HBM (`recomputed_on_gen_blocks`: expected 0)."""
        if blocks > 0:
            with self._lock:
                self.recomputed_owned[reason] = self.recomputed_owned.get(reason, 0) + int(blocks)
                self.recomputed_on_gen += int(on_gen)

    # ---- Readouts: the GPU pools, read-only ----

    @staticmethod
    def _kv_group_names(
        metadata: Mapping[Any, Any], fa_group: int, win_group: int
    ) -> Dict[int, str]:
        """{pool group: name} from the KV cache manager's {life cycle: (pool group, window, kind)} -- a life cycle is a
        layer group: "fa" for the pool group of the pool layout's full-attention layer group (`fa_group`), "window"
        for its window layer group's (`win_group`), pg<k> for any other. By layer group, never by the manager's window
        sizes: on Muse Spark the full-attention life cycle carries a window too (both groups would be windows)."""
        groups: Dict[int, Set[int]] = {}
        for life_cycle, (pool_group, _window, _kind) in metadata.items():
            groups.setdefault(int(pool_group), set()).add(int(life_cycle))
        return {
            pg: ("fa" if fa_group in lcs else "window" if win_group in lcs else f"pg{pg}")
            for pg, lcs in sorted(groups.items())
        }

    @_hook("note_iteration")
    def note_iteration(self, kv_cache_manager, level, holding: int) -> None:
        """One executor iteration once scheduling allocated its pages (PyExecutor._prepare_and_schedule_batch): the GPU
        pools' readout (`_note_kv`), the victim lender's tick if this rank lends (victim_lender.py), then the stats line
        on every executor's schedule, whether the rank loads or not -- also when the readout failed."""
        try:
            self._note_kv(kv_cache_manager, level, holding)
        finally:
            if self.lender is not None:
                self.lender.tick(kv_cache_manager, level)
            self._maybe_report()

    def _note_kv(self, kv_cache_manager, level, holding: int) -> None:
        """Each GPU pool group's unavailable / evictable / free pages
        (`kv_cache_manager._get_storage_statistics(level)`, times the group's slot bytes, in GiB) and `holding`, the
        requests holding KV (active plus in transfer). The peaks are the max over every iteration since the last line --
        a prefill chunk's transient window pages included, held at this point. Read-only: nothing is drained from the
        manager; a failure is counted, never raised."""
        try:
            if self._kv_groups is None:
                self._kv_groups = self._kv_group_names(
                    kv_cache_manager._stats_life_cycle_metadata(), self.fa_group, self.win_group
                )
            stats = kv_cache_manager._get_storage_statistics(level)
            now = {}
            for pg, name in self._kv_groups.items():
                st = stats[pg]
                gib = sum(int(x) for x in st.slot_sizes) / float(1 << 30)
                now[name] = {
                    "unavailable_gib": int(st.unavailable) * gib,
                    "evictable_gib": int(st.evictable) * gib,
                    "free_gib": int(st.free) * gib,
                }
        except Exception as exc:  # noqa: BLE001 - a readout must never cost the executor
            self.counts["kv_readout_errors"] += 1
            _warn(
                self.counts["kv_readout_errors"],
                f"rank {self.rank}: the GPU pool readout failed: {exc!r}",
            )
            return
        line = None
        with self._lock:
            self._kv_iterations += 1
            self._kv_now = now
            for name, values in now.items():
                used = values["unavailable_gib"]
                self._kv_peak[name] = max(self._kv_peak.get(name, 0.0), used)
                self._kv_peak_all[name] = max(self._kv_peak_all.get(name, 0.0), used)
                self._kv_used.setdefault(name, Samples()).add(used)
            h = self._holding
            h["now"] = int(holding)
            h["peak"], h["peak_all"] = max(h["peak"], h["now"]), max(h["peak_all"], h["now"])
            self._holding_samples.add(h["now"])
            clock = self._clock()
            if clock - self._kv_line_at >= REPORT_INTERVAL_S:
                line = self._kv_stats_locked()
                self._kv_line_at = clock
                self._kv_peak = {}
                h["peak"] = h["now"]
        if line is not None:
            _log("info", f"rank {self.rank}: kv_pools {line}")

    @_hook("note_admission")
    def note_admission(
        self,
        held: Sequence[int],
        admitted: Sequence[int],
        reasons: Optional[Mapping[int, str]] = None,
    ) -> None:
        """The V2 scheduler's pass (`_schedule_loop`): `held`, the first chunks it held because the GPU pool of
        prompt-length KV -- the full-attention pool -- had no room for them ("page_refused"); `admitted`, the context
        requests it scheduled. A request's stall runs from the first pass that held it to the pass that admitted it:
        admission_stall_fa_full (requests), its _s (their waits summed) and _p99_s (per request). `reasons`: every
        request the pass held, with why (the timeline's `held`; read only while TIMELINE_ENV is on)."""
        now = self._clock()
        with self._lock:
            if self.timeline:
                self._timeline_admission_locked(held, admitted, reasons, now)
            for rid in held:
                if int(rid) not in self._stalled:
                    self._stalled[int(rid)] = now
                    while len(self._stalled) > self.tun.max_requests:
                        self._stalled.popitem(last=False)
                        self.counts["admission_stall_dropped"] += 1
            for rid in admitted:
                if self.load_is_move:  # scheduled to compute: its first prefill pass (I14)
                    st = self._state(rid)
                    if st is not None and not st.computed:
                        st.computed = True
                        if st.move_blocks and not st.moved_sent:
                            self._maybe_moved_locked(st)
                since = self._stalled.pop(int(rid), None)
                if since is not None:
                    self.counts["admission_stall_fa_full"] += 1
                    self.wait_s["admission_stall_fa_full"] += now - since
                    self._stall_waits.add(now - since)

    def _timeline_admission_locked(self, held, admitted, reasons, now: float) -> None:
        """Under self._lock (TIMELINE_ENV): a pass's first scheduled and held requests into their timelines."""
        for rid in admitted:
            st = self._state(rid)
            if st is not None and st.tl is not None:
                st.tl.mark("first_scheduled", now)
        for rid, why in (
            reasons.items() if reasons is not None else ((r, "page_refused") for r in held)
        ):
            st = self._state(rid)
            if st is not None and st.tl is not None:
                tl = st.tl
                tl.held[str(why)] = tl.held.get(str(why), 0) + 1
                tl.held_last = now - tl.t0
                if tl.held_first is None:
                    tl.held_first = tl.held_last

    def _kv_stats_locked(self) -> dict:
        r = lambda x: round(float(x), 3)  # noqa: E731
        pools = {}
        for name, values in self._kv_now.items():
            used = self._kv_used[name].quantiles()
            pools[name] = {k: r(v) for k, v in values.items()}
            pools[name].update(
                peak_unavailable_gib=r(self._kv_peak.get(name, values["unavailable_gib"])),
                peak_unavailable_all_gib=r(self._kv_peak_all.get(name, 0.0)),
                unavailable_p99_gib=used.get("p99"),
                unavailable_max_gib=used.get("max"),
            )
        waits = self._stall_waits.quantiles()
        return {
            "pools": pools,
            "iterations": self._kv_iterations,
            "holding_kv": self._holding["now"],
            "holding_kv_peak": self._holding["peak"],
            "holding_kv_peak_all": self._holding["peak_all"],
            "holding_kv_p99": self._holding_samples.quantiles().get("p99"),
            "admission_stall_fa_full": self.counts["admission_stall_fa_full"],
            "admission_stall_fa_full_s": r(self.wait_s["admission_stall_fa_full"]),
            "admission_stall_fa_full_p99_s": waits.get("p99"),
            "admission_stall_fa_full_waiting": len(self._stalled),
        }

    def _note_unmappable(self, exc: Exception, bound: Optional[BoundPage]) -> None:
        """A load whose rows are in an arena this process can never map: counted (load_unmappable), logged once per
        arena -- every load reading it recomputes from then on, none restarts into the same rows."""
        self.counts["load_unmappable"] += 1
        run = bound.runs[0] if bound is not None and bound.runs else None
        where = (run.machine, int(run.numa)) if run is not None else ("?", -1)
        if where not in self._unmappable_seen:
            self._unmappable_seen.add(where)
            _log(
                "warning",
                f"rank {self.rank}: {where[0]} location {where[1]} cannot be mapped here ({exc}): each "
                "load reading it recomputes instead of restarting (counted load_unmappable; logged once per arena)",
            )

    def _load_failed(self, st: Optional[_Req], reason: str, reoffer: bool) -> LoadResult:
        self.counts["load_failed"] += 1
        if reoffer and self.load_liveness and st is not None:
            reoffer = self._load_deadline(st, reason)
        cut = st.cut if st is not None else None
        if st is not None and st.bind_job is not None:
            hit = int(st.bind_job["hit"])
            if (
                cut is not None and self.tun.cut_by_cost
            ):  # only past the cut: the restart loads [0, cut) again
                gen = st.answer.on_gen(cut[0], hit) if st.answer is not None else 0
                self.note_recomputed(max(0, hit - cut[0]), "cut:" + cut[1][:40], gen)
            else:
                gen = st.answer.on_gen(0, hit) if st.answer is not None else 0
                self.note_recomputed(
                    hit, "load_failed:" + reason.split(":")[0].split(" (")[0][:40], gen
                )
        _warn(
            self.counts["load_failed"],
            f"request {None if st is None else st.drid}: load failed ({reason}); the "
            "request restarts"
            + (" with a fresh lookup" if reoffer else " without the pool's prefix"),
        )
        if st is not None:
            with self._lock:
                if st.tl is not None and st.tl.loads and "done" not in st.tl.loads[-1]:
                    st.tl.loads[-1] = dict(
                        st.tl.loads[-1], done=self._clock() - st.tl.t0, ok=False, why=reason[:120]
                    )
                st.end_reason = st.end_reason or "load_failed"
                if cut is not None:
                    self._take_cut_locked(st, cut)
                if self._state(st.rid) is st:
                    self._return_grants_locked(st)
                    st.answer = None  # the restart asks again (the old answer was too optimistic)
                    st.queued = False
        return LoadResult(False, reoffer=reoffer, reason=reason)

    def _take_cut_locked(self, st: _Req, cut: Tuple[int, str, bool]) -> None:
        """Under self._lock: a failed load's cut (CUT_BY_COST_ENV; the egress schedule's give-up) -- its restart resumes
        below `block` and computes the rest: its lookups resume at most there (max_end) at once when this rank gave the
        wait up (`held`; the directory would answer the same again), else after CUT_RESTART_MAX restarts on cuts (the
        directory's misses and short grants: a fresh lookup is its current word -- a bound on re-binding all the same).
        Every later cut is below the one before, so the restarts end."""
        block, why, held = cut
        st.cut, st.cut_last = None, True
        st.cut_restarts += 1
        hit = int(st.bind_job["hit"]) if st.bind_job is not None else block
        self.counts["cut_restarts"] = self.counts.get("cut_restarts", 0) + 1
        self.counts["cut_blocks"] = self.counts.get("cut_blocks", 0) + max(0, hit - int(block))
        if (held or st.cut_restarts > CUT_RESTART_MAX) and int(block) < st.max_end:
            st.max_end = max(0, int(block))
            self.counts["cut_held"] = self.counts.get("cut_held", 0) + 1
        if st.tl is not None:
            st.tl.cuts.append([int(block), str(why)])

    def _count_noneta_miss_locked(self, why: str) -> None:
        """Under self._lock: a bind that ended in a miss for a state without an ETA (CUT_BY_COST_ENV), by what the state
        was (bind_nonEta_miss_<reason>)."""
        self.counts["bind_nonEta_miss"] = self.counts.get("bind_nonEta_miss", 0) + 1
        key = f"bind_nonEta_miss_{why}"
        self.counts[key] = self.counts.get(key, 0) + 1

    def resume_wait_budget(self, answer: LookupAnswer) -> float:
        """The lookup's side of the bind's wait rule (pool_resume's wait_budget_s, the scheduler's `_pool_hit`): with
        neither CUT_BY_COST_ENV nor the egress schedule the fixed budget (bind_wait_s); with them bind_wait_limit for
        resume's part past ready -- its wait_s an ETA only when the answer says it has one (no_eta false; not said: no
        ETA under the cost rule, the fixed budget under the schedule alone) -- so a lookup never resumes where its
        bind would give the wait up."""
        if not (self.tun.cut_by_cost or self.tun.egress_schedule):
            return self.tun.bind_wait_s
        eta = float(answer.wait_s) if answer.wait_no_eta is False else None
        blocks = max(0, int(answer.resume) - int(answer.ready))
        return bind_wait_limit(self.tun, 0.0, eta, blocks, self.tokens_per_block)

    def restart_makes_progress(self, rid: int) -> bool:
        """CUT_BY_COST_ENV: whether `rid`'s last failed load was a cut -- its restart resumes below the block it could
        not use, and every later cut is lower still -- so the executor keeps the pool for it past
        INPASS_RESTART_REUSE_MAX (py_executor._restart_failed_landings) instead of recomputing the whole prompt."""
        with self._lock:
            st = self._state(rid)
            return bool(self.tun.cut_by_cost and st is not None and st.cut_last)

    def _selected(self, n: int) -> List[int]:
        """Which of a load's n pages are read back: all at 1.0, evenly spaced at a share, none at 0."""
        if self.readback >= 1.0:
            return list(range(n))
        return [i for i in range(n) if int((i + 1) * self.readback) > int(i * self.readback)]

    def _read_back(self, st: _Req, loaded: List[Tuple[int, int, BoundPage]], copier) -> int:
        """Copy the selected loaded pages into the check area, a slice at a time, and once a slice's copies ran post
        its `readback` task (the writers' signatures as payload); returns the pages read back, and only after every
        read-back copy ran. A slice is free again only once the mover answered for it (`_check_done`)."""
        return self._finish_read_back(st, self._queue_read_back(st, loaded, copier), copier)

    def _queue_read_back(
        self, st: _Req, loaded: List[Tuple[int, int, BoundPage]], copier, early: bool = False
    ) -> dict:
        """The read-back's copies queued on `copier`'s stream -- behind what the stream has queued already (the H2D,
        with LANDED_AFTER_H2D_ENV), nothing waited for but check slices --, each slice's task posted once its copies
        ran (`_post_readback`). What `_finish_read_back` needs: the pages chosen, the tickets, the bind, an error."""
        chosen = [loaded[i] for i in self._selected(len(loaded))]
        rb = {
            "chosen": chosen,
            "outstanding": deque(),
            "bind_id": st.bind_id,
            "error": None,
            "queued": 0,
            "cancelled": False,
        }
        if not chosen:  # (its verdict once the load is done: `_finish_read_back`)
            return rb
        with self._lock:
            st.readback_posting = True
            st.verify_deadline = self._clock() + self.tun.verify_timeout_s
            bind_id, grants = st.bind_id, list(st.grants)
        outstanding: Deque[Any] = rb["outstanding"]
        try:
            by_group: Dict[int, List[Tuple[int, BoundPage]]] = {}
            for group, page_index, bound in chosen:
                by_group.setdefault(group, []).append((page_index, bound))
            for group, rows in by_group.items():
                gpp = self._gpp[group]
                start = 0
                while start < len(rows):
                    region = self._take_check(copier, outstanding, early)
                    counted = False
                    try:
                        numa, seg, first = self._check_rows[region.index]
                        fits = region.nbytes // (gpp * GRAIN_BYTES)
                        assert fits >= 1, f"a {region.nbytes} B check slice for {gpp}-grain pages"
                        chunk = rows[start : start + fits]
                        pages = [[[numa, seg, first + j * gpp, gpp]] for j in range(len(chunk))]
                        if (
                            self.region_tables is not None and group in self.region_tables
                        ):  # LOAD_PLAN_NUMPY_ENV
                            plan = plan_rows_table(
                                self.region_tables,
                                [
                                    (
                                        group,
                                        page_index,
                                        [
                                            (
                                                region.address + j * gpp * GRAIN_BYTES,
                                                gpp * GRAIN_BYTES,
                                            )
                                        ],
                                    )
                                    for j, (page_index, _bound) in enumerate(chunk)
                                ],
                                to_host=True,
                            )
                        else:
                            plan = plan_copies(
                                [
                                    (
                                        [
                                            (int(a), int(n))
                                            for a, n in self.device_regions(group, page_index)
                                        ],
                                        [
                                            (
                                                region.address + j * gpp * GRAIN_BYTES,
                                                gpp * GRAIN_BYTES,
                                            )
                                        ],
                                    )
                                    for j, (page_index, _bound) in enumerate(chunk)
                                ],
                                to_host=True,
                            )
                        header = {
                            "kind": "readback",
                            "group": group,
                            "pages": pages,
                            "rid": st.drid,
                            "version": 0,
                            "meta": {"grants": grants},
                        }
                        sigs = pack_u64([bound.sig for _, bound in chunk])
                        with self._lock:
                            st.readbacks += 1
                        counted = True
                        outstanding.append(
                            self._submit(
                                copier,
                                plan,
                                then=lambda _t, h=header, sg=sigs, r=region: self._readback_ran(
                                    rb, st, h, sg, r, bind_id
                                ),
                            )
                        )
                        rb["queued"] += 1
                        note_d2h("readback", int(sum(plan[2])))
                    except BaseException:
                        # No task will answer for this slice (the copier drained the stream before it raised, and a
                        # failed ticket runs no `then`): it is free again here, and not awaited.
                        if counted:
                            with self._lock:
                                st.readbacks -= 1
                        self.check.release(region)
                        raise
                    start += len(chunk)
                    self.counts["readback_tasks"] += 1
                    self.counts["readback_pages"] += len(chunk)
        except Exception as exc:  # noqa: BLE001 - unverifiable: the request fails at the send gate
            rb["error"] = exc
        return rb

    def _readback_ran(
        self, rb: dict, st: _Req, header: dict, sigs: bytes, region, bind_id: int
    ) -> None:
        """A read-back slice's copies ran: checked by the mover (`_post_readback`) -- unless the load failed after
        they were queued (`_cancel_read_back`): then the slice is free again, nothing of it is checked."""
        if not rb["cancelled"]:
            self._post_readback(st, header, sigs, region, bind_id)
            return
        with self._lock:
            if self._state(st.rid) is st and st.bind_id == bind_id:
                st.readbacks -= 1
        self._check_done(region)

    def _cancel_read_back(self, st: _Req, rb: dict, copier) -> None:
        """LANDED_AFTER_H2D_ENV: the load failed after its read-back was queued (an H2D that did not run whole): none
        of it is checked -- pages that never landed would read as bad and give up sound sources' objects --, its
        slices come back once their copies ran, and nothing queued still reads the pages once the load is reported."""
        rb["cancelled"] = True
        self.counts["readback_cancelled"] += int(rb["queued"] > 0)
        for ticket in rb["outstanding"]:
            try:
                copier.wait(ticket)
            except Exception:  # noqa: BLE001 - drained by the copier before it raised
                pass
        with self._lock:
            st.readback_posting = False

    def _finish_read_back(self, st: _Req, rb: dict, copier) -> int:
        """Wait for the read-back's queued copies (`_queue_read_back`): an error on the way -- queueing or the copies
        -- makes the verdict bad (`readback_refused`, `lost`), and nothing queued may still read the pages once the
        load is reported. Returns the pages read back (none chosen: the verdict is "not read back")."""
        if not rb["chosen"]:
            with self._lock:
                st.verdict = st.verdict or Verdict(True, "not read back")
            return 0
        outstanding, bind_id, exc = rb["outstanding"], rb["bind_id"], rb["error"]
        try:
            if exc is None:
                try:
                    self._wait_copies(copier, outstanding)
                except Exception as err:  # noqa: BLE001
                    exc = err
            if exc is not None:
                with self._lock:
                    if (
                        self._state(st.rid) is st
                        and st.bind_id == bind_id
                        and (st.verdict is None or st.verdict.ok)
                    ):
                        st.verdict = Verdict(
                            False, f"readback_refused: not done: {type(exc).__name__}: {exc}"
                        )
                        self._lost_locked(st, "readback_refused")
                for ticket in (
                    outstanding
                ):  # nothing queued may still read the pages once the load is reported
                    try:
                        copier.wait(ticket)
                    except Exception:  # noqa: BLE001 - drained by the copier before it raised
                        pass
        finally:
            with self._lock:
                st.readback_posting = False
                self._settle_locked(st)
        return len(rb["chosen"])

    def _take_check(self, copier, outstanding: Deque[Any], early: bool = False):
        """A free slice of the check area. Slices come free when the mover answers, and a slice's task goes to the
        mover only once someone saw its copies run: this loader's own earlier slices are waited for first, oldest
        first, before it blocks (bounded) on another thread's answer. `early` (LANDED_AFTER_H2D_ENV, queued before
        the load lands): a wait here delays its landing (counted landed_slice_waits)."""
        waited = False
        while True:
            region = self.check.take(timeout=0)
            if region is not None:
                return region
            if early and not waited:
                waited = True
                self.counts["landed_slice_waits"] += 1
            if outstanding:
                copier.wait(outstanding.popleft())
                continue
            region = self.check.take(timeout=self.tun.check_take_s)
            if region is None:
                raise TimeoutError(f"no free check area in {self.tun.check_take_s:.0f} s")
            return region

    def _post_readback(self, st: _Req, header: dict, sigs: bytes, region, bind_id: int) -> None:
        """After the read-back copies into `region` ran: the mover checks them against the writers' signatures."""

        def on_result(op: str, fields: dict, _payload: bytes) -> None:
            self._on_verified(st, region, fields, bind_id, header["meta"]["grants"])

        try:
            self.mover.post(header, sigs, on_result)
        except Exception as exc:  # noqa: BLE001 - a check the mover cannot take is a failed check
            self._on_verified(
                st,
                region,
                {"ok": False, "error": f"post failed: {type(exc).__name__}: {exc}"},
                bind_id,
                header["meta"]["grants"],
            )
            return
        self._check_posted(region)

    def _check_posted(self, region) -> None:
        """A slice's task is with the mover: the slice stays out until the mover answered (`_check_done`)."""

    def _check_done(self, region) -> None:
        """The mover answered for a slice: free again (after its copies, which `RegionPool.release` also guards)."""
        self.check.release(region)

    def _on_verified(
        self, st: _Req, region, fields: dict, bind_id: int, grants: Sequence[int]
    ) -> None:
        """The mover's `verified` (its reader thread) for a read-back of bind `bind_id`. A bad one makes every object
        of the load's grants suspect: `verified` from here too, since the mover's page indices are its task's, not the
        grants' order the directory reads them in. An answer for a bind that is no longer the request's (released and
        bound again) says nothing about the current bind's verdict."""
        self._check_done(region)
        bad = not fields.get("ok")
        why = (
            "readback_refused"
            if fields.get("error")
            else "readback_mismatch"
            if fields.get("mismatch_pages")
            else "readback_nonfinite"
            if fields.get("bad_pages")
            else "readback_failed"
        )
        with self._lock:
            current = self._state(st.rid) is st and st.bind_id == bind_id
            if current:
                st.readbacks -= 1
                if bad and (st.verdict is None or st.verdict.ok):
                    st.verdict = Verdict(
                        False, f"{why}: {fields.get('error') or fields.get('first') or fields}"
                    )
                self._settle_locked(st)
            if bad:
                self.counts["readback_bad"] += 1
                if (
                    why == "readback_mismatch" and self.landed_after_h2d
                ):  # (guard 5's end-to-end signal)
                    self.counts["readback_mismatch"] += 1
                _warn(
                    self.counts["readback_bad"],
                    f"request {st.drid}: {why}; the objects of its grants "
                    f"{list(grants)} are given up",
                )
                if grants and why != "readback_refused":
                    self.counts["suspect_grants"] += len(grants)
                    self._send_locked(
                        st.rid,
                        "verified",
                        rid=st.drid,
                        ok=False,
                        error=f"context read-back: {why}",
                        meta={"grants": list(grants)},
                        mismatch=[],
                        mismatch_pages=0,
                    )
                if current:
                    self._lost_locked(st, why)

    def _settle_locked(self, st: _Req) -> None:
        if st.verdict is None and st.loaded and not st.readback_posting and st.readbacks <= 0:
            st.verdict = Verdict(True, "read back")
        if st.verdict is not None:
            self._verdict_final_locked(st)
        if st.verdict is not None and st.tl is not None:
            st.tl.mark("verdict", self._clock())
        if st.verdict is not None and st.readback_at:
            self.ms["load_verdict"].add((time.perf_counter() - st.readback_at) * 1e3)
            st.readback_at = 0.0
        if st.move_blocks and not st.moved_sent:
            self._maybe_moved_locked(st)
        self._lock.notify_all()

    def _maybe_moved_locked(self, st: _Req) -> None:
        """Load-is-move (M4, spec 2.2 rule 4, I14): once the request's load passed a read-back of every page (every
        `verified` ok) and a prefill pass of it ran -- never at bind: a load still waiting to compute keeps its host
        copy (X9) -- `moved` names its grants and `used` (the blocks its loads wrote), and the directory may release
        the host copies of the private segments they move inside `used`: from then on this rank's pages are their one
        copy until the hand-off, and every page-freeing path before it reports `lost` (`release`). O(1): what the load
        moves was counted when it ran."""
        if (
            not self.load_is_move
            or st.moved_sent
            or st.lost_sent
            or st.handed
            or not st.move_blocks
        ):
            return
        if st.verdict is None or not st.verdict.ok or not st.computed:
            return
        if self.readback < 1.0 or st.verdict.reason != "read back":
            st.move_blocks = (
                0  # decided: nothing of it moves early, its host copy stays to the hand-off (M1)
            )
            self.counts["load_move_skipped_readback"] += 1  # the switch is on, inert at this share
            return
        st.moved_sent = True
        self.counts["moved_sent"] += 1
        self.counts["moved_blocks"] += st.move_blocks
        self._send_locked(
            st.rid, "moved", rid=st.drid, grants=list(st.grants), used=used_field(st.used)
        )

    # ---- the send gate's question ----

    @_hook("verdict")
    def verdict(self, rid: int) -> Optional[Verdict]:
        """None while a load's read-back is unanswered; ok for a request without a load (or not in the pool); a
        verdict past the verify timeout is bad (counted, `lost`)."""
        with self._lock:
            st = self._state(rid)
            if st is not None and st.tl is not None:
                st.tl.mark("ctx_done", self._clock())
            if st is None or not st.bind_load:
                return Verdict(True, "no load")
            if st.verdict is not None:
                return st.verdict
            if not (st.loaded and st.verify_deadline and self._clock() > st.verify_deadline):
                return None
            st.verdict = Verdict(
                False, f"verify_timeout: no verdict in {self.tun.verify_timeout_s:.0f} s"
            )
            self.counts["verify_timeouts"] += 1
            self._lost_locked(st, "verify_timeout")
            self._verdict_final_locked(st)
            return st.verdict

    # ---- landed after the H2D (LANDED_AFTER_H2D_ENV): the verdict's guards ----

    def _verdict_final_locked(self, st: _Req) -> None:
        """Under self._lock: the load's verdict is final. With LANDED_AFTER_H2D_ENV the request may have computed
        already: it goes into take_bad_verdicts / take_good_verdicts (once), and what its passes publish is released
        or dropped (`_deferred_locked`)."""
        if not self.landed_after_h2d or st.verdict_told or not st.bind_load:
            return
        st.verdict_told = True
        (self._good_verdicts if st.verdict.ok else self._bad_verdicts).append(st.rid)
        self.counts["good_verdicts" if st.verdict.ok else "bad_verdicts"] += 1
        if (
            not st.verdict.ok and st.early_published
        ):  # published over this load before its bad verdict (guard 1)
            self.counts["guard_poisoned_signs"] += st.early_published
        self._deferred_locked(st)

    def _settle_deferred_locked(self, st: _Req, why: str) -> None:
        """Under self._lock: the request's life here ends, or it runs again (a release, its hand-off, an eviction):
        what it holds back goes out if it may now, else is dropped -- never left behind (its ring ranges, its FA write
        tasks' drain)."""
        self._parked.discard(st.rid)
        if st.deferred is None:
            return
        step, st.deferred = st.deferred, None
        if self._publish_state_locked(st) == "post":
            self.counts["deferred_released"] += 1
            with self._save_cv:
                self._sign_ready.append(step)
                self._save_cv.notify_all()
            return
        self.counts["deferred_dropped"] += 1
        self._drop_step_locked(step, why)

    def take_bad_verdicts(self) -> List[int]:
        """LANDED_AFTER_H2D_ENV, the executor thread once a round: the requests whose load's verdict turned bad since
        the last call -- their pass computed over pages that are not the truth: the executor voids it and the request
        recomputes (no pool load; its grants' objects were given up, `lost` went). Each bad verdict reaches one
        handler once: a request a send gate holds (its context computed) is the gate's (`SendGate(restart=)`; it is
        left out here, the gate takes it with `take_bad_verdict`). A load's read-back past the verify timeout is bad
        here too (looked for once a second). O(new verdicts + held requests), O(states) once a second."""
        if not self.landed_after_h2d:
            return []
        held = held_rids()
        with self._lock:
            now = self._clock()
            if now >= self._timeout_scan_at:
                self._timeout_scan_at = now + 1.0
                for st in list(self._req.values()):
                    if (
                        st.bind_load
                        and st.loaded
                        and st.verdict is None
                        and st.verify_deadline
                        and now > st.verify_deadline
                    ):
                        st.verdict = Verdict(
                            False,
                            f"verify_timeout: no verdict in {self.tun.verify_timeout_s:.0f} s",
                        )
                        self.counts["verify_timeouts"] += 1
                        self._lost_locked(st, "verify_timeout")
                        self._verdict_final_locked(st)
            out = [rid for rid in self._bad_verdicts if rid not in held]
            self._bad_verdicts = [rid for rid in self._bad_verdicts if rid in held]
        return out

    def take_bad_verdict(self, rid: int) -> None:
        """LANDED_AFTER_H2D_ENV (the send gate, for a request it holds): its bad verdict is handled there, not by
        take_bad_verdicts."""
        with self._lock:
            if int(rid) in self._bad_verdicts:
                self._bad_verdicts.remove(int(rid))

    def note_gate_restart(self) -> None:
        """A send gate restarted a request it held for its bad verdict (SendGate(restart=))."""
        with self._lock:
            self.counts["gate_bad_verdict_restarts"] += 1

    def take_good_verdicts(self) -> List[int]:
        """LANDED_AFTER_H2D_ENV, the executor thread once a round: the requests whose load's verdict came in good since
        the last call -- the reuse tree may commit their blocks now (the executor's commit hold)."""
        with self._lock:
            out, self._good_verdicts = self._good_verdicts, []
        return out

    def _publish_state_locked(self, st: _Req) -> str:
        """Under self._lock: what becomes of the request's save publications now -- "post" (no load, or its verdict
        good and its in-pass landing, if any, landed), "drop" (its verdict bad, or its landing failed), "hold"."""
        if not self.landed_after_h2d:
            return "post"
        if st.lost_sent or (st.verdict is not None and not st.verdict.ok):
            return "drop"
        landing = None
        if st.landing is not None:
            try:
                landing = st.landing()
            except Exception:  # noqa: BLE001 - an outcome that cannot be read is not a landing
                landing = False
        if landing is False:
            return "drop"
        if (st.bind_load and st.verdict is None) or (st.landing is not None and landing is None):
            return "hold"
        return "post"

    def _deferred_locked(self, st: _Req) -> None:
        """Under self._lock: the request's held publications go out (to the save completer, its next round) or are
        dropped, as `_publish_state_locked` says; held still, the request stays parked."""
        if st.deferred is None:
            self._parked.discard(st.rid)
            return
        state = self._publish_state_locked(st)
        if state == "hold":
            self._parked.add(st.rid)
            return
        self._parked.discard(st.rid)
        step, st.deferred = st.deferred, None
        if state == "post":
            self.counts["deferred_released"] += 1
            with self._save_cv:
                self._sign_ready.append(step)
                self._save_cv.notify_all()
            return
        self.counts["deferred_dropped"] += 1
        self._drop_step_locked(
            step,
            "its load's verdict was bad or its landing failed: what it computed is not published",
        )

    def _drop_step_locked(self, step: "_Pass", why: str) -> None:
        """Under self._lock: a held step's publications are dropped -- its ring ranges back (never signed: the
        hand-off's signed_from goes above them), its windows given up, its FA write tasks failed and drained."""
        for task in step.signs:
            self.ring.give_back([g for runs in task.pages for g in runs])
            top = int(task.meta["first"]) + len(task.pages) - 1
            if task.st.unsigned_top is None or top > task.st.unsigned_top:
                task.st.unsigned_top = top
        for st in step.windows:
            self._give_up_window_locked(st, why, force=True, cause="dropped_step")
        for st, task in step.fa_tasks:
            if not st.lost_sent:
                self._send_locked(st.rid, "copied", rid=st.drid, failed=[task])
                st.drain.add(task)
                self._drained_locked(st)

    # ---- 4. saves (the executor thread's wait_for_save; the save completer) ----

    def _write_for(self, st: _Req, step: "_Pass") -> Optional[WriteTarget]:
        """The request's window write target; not in yet, waited for within the pass's one write-wait budget
        (executor thread, no lock: a slow directory delays a pass by that budget at most, however many requests)."""
        if st.write is not None or st.write_final:
            return st.write
        now = time.monotonic()
        if step.write_deadline is None:
            step.write_deadline = now + self.tun.write_wait_s
        self.counts["write_waits"] += 1
        st.write_event.wait(max(0.0, step.write_deadline - now))
        self.wait_s["write"] += time.monotonic() - now
        return st.write

    @_hook("snapshot")
    def snapshot(
        self,
        saves: Sequence[Any],
        *,
        order_after: Optional[Callable[[], None]] = None,
        order_before: Optional[Callable[[], None]] = None,
        landing: Optional[Mapping[int, Callable[[], Optional[bool]]]] = None,
    ) -> int:
        """The pass's copy-on-save (`_snapshot_now`); with SAVE_ASYNC_ENV only queued for the planner thread (FIFO:
        passes run in their order), returning the pages queued -- `order_after` / `order_before` then run there, so
        the caller's orderings must not depend on the moment they run (the worker's wait on the pass's recorded event,
        and a copy event the executor joins)."""
        if not self.save_async:
            return self._snapshot_now(
                saves, order_after=order_after, order_before=order_before, landing=landing
            )
        with self._snap_cv:
            self._snap_q.append((list(saves), order_after, order_before, landing))
            self._snap_cv.notify_all()
        self.counts["saves_queued"] += 1
        return sum(len(getattr(entry, "pages", ()) or ()) for entry in saves)

    def drain_saves(self, timeout_s: Optional[float] = None) -> bool:
        """SAVE_ASYNC_ENV: every pass queued so far has run (its copies issued, its orderings called); without the
        planner thread (threads=False) they run here. Whether it finished within `timeout_s` (None: no limit). Nothing
        to do without the switch."""
        if not self.save_async:
            return True
        if not self._threads:
            while True:
                with self._snap_cv:
                    if not self._snap_q:
                        return True
                    item = self._snap_q.popleft()
                self._run_queued_pass(item)
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        with self._snap_cv:
            while self._snap_q or self._snap_running:
                if self._closed:
                    return False
                left = None if deadline is None else deadline - time.monotonic()
                if left is not None and left <= 0:
                    return False
                self._snap_cv.wait(left if left is not None else 0.5)
        return True

    def _run_queued_pass(self, item) -> None:
        saves, order_after, order_before, landing = item
        started = time.perf_counter()
        try:
            self._snapshot_now(
                saves, order_after=order_after, order_before=order_before, landing=landing
            )
        except Exception as exc:  # noqa: BLE001 - _snapshot_now never raises; a broken ordering callable is logged
            self.counts["save_errors"] += 1
            _warn(
                self.counts["save_errors"], f"rank {self.rank}: a queued save pass failed: {exc!r}"
            )
        self.ms["save_plan"].add((time.perf_counter() - started) * 1e3)

    def _save_plan_loop(self) -> None:
        """SAVE_ASYNC_ENV's planner thread: the queued passes in order (`save_thread_init` first: the device)."""
        if self._save_thread_init is not None:
            self._save_thread_init()
        while True:
            with self._snap_cv:
                while not self._snap_q and not self._closed:
                    self._snap_cv.wait(0.5)
                if not self._snap_q:
                    return  # closed and drained
                item = self._snap_q.popleft()
                self._snap_running += 1
            try:
                self._run_queued_pass(item)
            finally:
                with self._snap_cv:
                    self._snap_running -= 1
                    self._snap_cv.notify_all()

    def _snapshot_now(
        self,
        saves: Sequence[Any],
        *,
        order_after: Optional[Callable[[], None]] = None,
        order_before: Optional[Callable[[], None]] = None,
        landing: Optional[Mapping[int, Callable[[], Optional[bool]]]] = None,
    ) -> int:
        """Copy-on-save into the arena, in the pass (executor thread): `saves` are RequestTransfers (request_id,
        pages of PageTransfer(block_hash, layer_group_id, page_index)). `order_after()` makes the copy stream wait
        for the pass; `order_before()` makes the pass's stream wait for the copies (nothing reuses a page before its
        copy read it). A full-attention page no ring grain is free for is dropped (counted: its block has no writer
        signature, so the new end is not registered); a window page without its write target gives the window up.
        Never raises: a pass that fails part way gives back its ring grains and gives up every window and FA write
        it touched (counted save_errors). Returns the pages copied. `landing` (LANDED_AFTER_H2D_ENV, the worker):
        {request id: its in-pass load's landing outcome -- a callable, True landed / False failed / None pending}
        for the requests this pass computed over a load still in flight: what their saves publish waits for that and
        for their verdict (as every request's does whose load's verdict is pending), and is dropped if either goes
        bad."""
        if landing and self.landed_after_h2d:
            with self._lock:
                for rid, outcome in landing.items():
                    st = self._state(rid)
                    if st is not None:
                        st.landing = outcome
        rows: List[Tuple[Sequence[Tuple[int, int]], List[Tuple[int, int]]]] = []
        step = _Pass([], [], [], [], [])
        taken: List[Tuple[Grains, ...]] = []  # every ring range this pass took
        try:
            for entry in saves:
                self._snapshot_entry(entry, step, rows, taken)
            if not rows:
                self._passed(step)  # nothing was queued: what the pass held is let go at once
                return 0
            if order_after is not None:
                order_after()
            plan = plan_copies(rows, to_host=True)
            step.nbytes, step.queued_at = sum(plan[2]), time.perf_counter()
            ticket = self._submit(self.save_copier, plan, then=lambda _t, s=step: self._saved(s))
            note_d2h("save", step.nbytes)
        except Exception as exc:  # noqa: BLE001 - the pass's saves are lost, never half-registered
            # Nothing of the pass was queued, or the copier drained the stream before it raised: no sign task of the
            # pass goes out, and every window and FA write it touched is given up (signed later, a snapshot would
            # register bytes nobody wrote).
            self.ring.give_back([g for runs in taken for g in runs])
            step.signs, step.windows, step.fa_tasks = [], [], []
            with self._lock:
                self._abandon_locked(step, f"the snapshot failed: {type(exc).__name__}: {exc}")
            self._passed(step)
            self.counts["save_errors"] += 1
            _warn(
                self.counts["save_errors"],
                f"rank {self.rank}: a save pass failed: {type(exc).__name__}: {exc}",
            )
            return 0
        try:
            if order_before is not None:
                order_before()
        except Exception as exc:  # noqa: BLE001 - the pass may reuse its pages before the copies read them
            step.poisoned = (
                True  # its copies may read reused pages: nothing of it is signed or reported
            )
            self.counts["save_errors"] += 1
            _warn(
                self.counts["save_errors"],
                f"rank {self.rank}: a save pass's ordering failed: {exc}",
            )
        self.counts["save_pages"] += len(rows)
        with self._save_cv:
            self._saves.append((ticket, step))
            self._save_cv.notify_all()
        return len(rows)

    def _snapshot_entry(
        self, entry, step: "_Pass", rows: list, taken: List[Tuple[Grains, ...]]
    ) -> None:
        """One request's pages of a pass: the copies queued into `rows`, the ring ranges into `taken`, what follows
        them into `step`."""
        with self._lock:
            st = self._state(entry.request_id)
            if st is None:
                return  # not in the pool (it bypassed the lookup): nothing of it is signed
            self._kept.pop(st.rid, None)
            if st.lost_sent or self._refused_locked(st):
                self.counts["save_after_lost"] += len(entry.pages)
                return
            st.writes_inflight += 1  # nothing of this pass may land unseen past a `lost` (drained)
            step.holders.append(st)
            if st.tl is not None:
                now = self._clock()
                st.tl.passes += 1
                st.tl.mark("first_pass", now)
                st.tl.mark("last_pass", now, first=False)
            if not st.computed:
                st.computed = (
                    True  # a prefill pass of it ran (load-is-move's second condition, I14)
                )
                if st.move_blocks and not st.moved_sent:
                    self._maybe_moved_locked(st)
        ring: List[Tuple[int, Tuple[Grains, ...]]] = []
        dropped: List[int] = []
        win_pages: Set[int] = set()
        fa_pages: Dict[int, Set[int]] = {}
        try:
            for page in entry.pages:
                group = int(page.layer_group_id)
                block = st.ordinal(page.block_hash)
                if block is None:
                    continue
                device = [
                    (int(a), int(n)) for a, n in self.device_regions(group, int(page.page_index))
                ]
                if group == self.fa_group:
                    runs = self.ring.take(self._gpp[group])
                    if runs is None:
                        self.counts["save_dropped"] += 1
                        _warn(
                            self.counts["save_dropped"],
                            f"no ring grains for block {block} of request {st.drid}: not signed",
                        )
                        dropped.append(block)
                        continue
                    taken.append(runs)
                    rows.append((device, self.local_arena.spans(runs)))
                    ring.append((block, runs))
                    where = st.fa_slot.get(
                        block
                    )  # copy mode always; unique mode when predicted inclusive
                    if where is None:
                        self.counts["fa_write_missing"] += int(self.mode == "copy")
                    elif (
                        where[0] not in st.fa_reported
                    ):  # reported: the directory checks or owns those grains
                        try:
                            rows.append(
                                (device, self._spans(st.fa_writes[where[0]].pages[where[1]]))
                            )
                            fa_pages.setdefault(where[0], set()).add(where[1])
                        except Exception:  # noqa: BLE001 - its arena is not reachable: that task never lands
                            self.counts["fa_write_missing"] += 1
                elif group == self.win_group:
                    slot = st.win_slot.get(block)
                    if slot is None or st.win_done:
                        self.counts["win_unlisted"] += int(slot is None)
                        continue
                    write = self._write_for(st, step)
                    try:
                        if write is None:
                            raise LookupError("no window write target")
                        rows.append((device, self._spans(write.pages[slot])))
                        win_pages.add(slot)
                    except Exception as exc:  # noqa: BLE001 - the window cannot be whole: given up, never wrong
                        with self._lock:
                            self._give_up_window_locked(
                                st,
                                f"{type(exc).__name__}: {exc}",
                                cause="no_target" if write is None else "save_error",
                            )
        finally:
            ring.sort(key=lambda x: x[0])
            for block, runs in ring:  # one sign task per contiguous block range (`sig` meta first)
                last = step.signs[-1] if step.signs and step.signs[-1].st is st else None
                if last is not None and last.meta["first"] + len(last.pages) == block:
                    last.pages.append(runs)
                else:
                    step.signs.append(_SignTask(st, self.fa_group, [runs], {"first": block}))
            if win_pages or fa_pages:
                step.touched.append((st, sorted(fa_pages)))
            with self._lock:
                if ring and (st.signed_low is None or ring[0][0] < st.signed_low):
                    st.signed_low = ring[0][0]
                if dropped and (st.unsigned_top is None or max(dropped) > st.unsigned_top):
                    st.unsigned_top = max(dropped)
                if win_pages and not st.win_done:
                    st.win_written |= win_pages
                    self.counts["win_pages"] += len(win_pages)
                    if st.write is not None and len(st.win_written) == len(st.write.pages):
                        st.win_done = True  # whole with this pass: signed once its copies ran
                        step.windows.append(st)
                for target, done in fa_pages.items():
                    have = st.fa_written.setdefault(target, set())
                    have |= done
                    self.counts["fa_write_pages"] += len(done)
                    if (
                        len(have) == len(st.fa_writes[target].pages)
                        and target not in st.fa_reported
                    ):
                        st.fa_reported.add(target)
                        step.fa_tasks.append((st, st.fa_writes[target].task))
                if self.tun.fa_ahead > 0 and st.fa_writes and (ring or dropped):
                    self._fa_ask_locked(st, max([b for b, _ in ring] + dropped) + 1)

    def _abandon_locked(self, step: "_Pass", why: str) -> None:
        """Under self._lock: a pass whose pages were not all written (or may be wrong): every window and FA write it
        touched is given up -- failed now, drained once nothing of this rank writes them."""
        for st, targets in step.touched:
            self._give_up_window_locked(st, why, force=True, cause="pass_abandoned")
            for target in targets:
                st.fa_reported.add(target)
                if not st.lost_sent:
                    self._send_locked(
                        st.rid, "copied", rid=st.drid, failed=[st.fa_writes[target].task]
                    )
                    st.drain.add(st.fa_writes[target].task)

    def _saved(self, step: _Pass) -> None:
        """A save ticket's copies ran (any thread): what follows goes out from the completer. The pass's in-pass save
        (save_bytes, save_pass_ms: from its snapshot to its copies run, the copy stream's wait for the forward
        included) is counted here."""
        took = time.perf_counter() - step.queued_at
        with self._save_cv:
            self.counts["save_bytes"] += step.nbytes
            self.wait_s["save"] += took
            self.ms["save_pass"].add(took * 1e3)
            self._sign_ready.append(step)
            self._save_cv.notify_all()

    def complete_saves(self, block: bool = False) -> int:
        """Post what follows the saves whose copies ran, then wait for the oldest save ticket (the completer's work);
        returns the sign tasks posted."""
        posted = 0
        while True:
            self._check_parked()
            with self._save_cv:
                ready = list(self._sign_ready)
                self._sign_ready.clear()
            for step in ready:
                posted += self._passed(step)
            with self._save_cv:
                while not self._saves and not self._sign_ready and block and not self._closed:
                    self._save_cv.wait(0.5)
                    if (
                        self._parked
                    ):  # LANDED_AFTER_H2D_ENV: a held landing's outcome is looked at again
                        break
                if self._sign_ready:
                    continue
                if not self._saves:
                    return posted
                ticket, _step = self._saves.popleft()
            self.save_copier.wait(
                ticket
            )  # its `then` queues what follows, posted on the next round

    def _save_loop(self) -> None:
        while not self._closed:
            try:
                self.complete_saves(block=True)
            except Exception as exc:  # noqa: BLE001 - counted; the pages of that pass are not signed
                self.counts["save_errors"] += 1
                _warn(self.counts["save_errors"], f"save completer: {type(exc).__name__}: {exc}")

    def _passed(self, step: _Pass) -> int:
        """A pass's copies ran: its full-attention sign tasks, the window snapshots it made whole, the FA write tasks
        it finished; then its writes are no longer in flight. With LANDED_AFTER_H2D_ENV, what a request whose verdict
        (or in-pass landing) is still pending would publish is held on it (`deferred`), what a bad one would is
        dropped. Returns the sign tasks posted."""
        if self.landed_after_h2d and not step.poisoned:
            self._hold_back(step)
        posted = 0
        if step.poisoned:
            for task in step.signs:
                self.ring.give_back([g for runs in task.pages for g in runs])
                with self._lock:  # never signed: the hand-off's signed_from goes above them
                    top = int(task.meta["first"]) + len(task.pages) - 1
                    if task.st.unsigned_top is None or top > task.st.unsigned_top:
                        task.st.unsigned_top = top
            step.signs, step.windows, step.fa_tasks = [], [], []
            with self._lock:
                self._abandon_locked(step, "the save pass's ordering failed")
        if self.landed_after_h2d:
            self._check_published(step)
        for task in step.signs:
            if (
                task.st.lost_sent
            ):  # nothing of the request is registered any more: the ring range is free again
                self.ring.give_back([g for runs in task.pages for g in runs])
                continue
            self._post_sign(task)
            posted += 1
        for st in step.windows:
            with self._lock:
                write = None if st.lost_sent else st.write
                if write is not None:
                    st.signs_inflight += 1
            if write is not None:
                self._post_sign(
                    _SignTask(
                        st,
                        self.win_group,
                        list(write.pages),
                        {"task": write.task},
                        write.version,
                        ring=False,
                    )
                )
                posted += 1
        with self._lock:
            for st, task in step.fa_tasks:
                if not st.lost_sent:
                    self.counts["fa_tasks_copied"] += 1
                    self._send_locked(st.rid, "copied", rid=st.drid, tasks=[task])
            for st in step.holders:
                st.writes_inflight -= 1
                self._drained_locked(st)
        return posted

    def _check_published(self, step: _Pass) -> None:
        """LANDED_AFTER_H2D_ENV, guard 1's tripwire: what `step` is about to publish whose request's verdict (or
        in-pass landing) is still pending -- 0 unless the hold-back let it through (guard_published_before_verdict)."""
        with self._lock:
            early = poisoned = 0
            for st in (
                [t.st for t in step.signs] + list(step.windows) + [x[0] for x in step.fa_tasks]
            ):
                state = "drop" if st.lost_sent else self._publish_state_locked(st)
                if state == "hold":
                    early += 1
                    st.early_published += (
                        1  # (poisoned if its verdict turns bad: _verdict_final_locked)
                    )
                elif (
                    state == "drop"
                    and not st.lost_sent
                    and st.verdict is not None
                    and not st.verdict.ok
                ):
                    poisoned += 1  # published after its verdict turned bad
            if early:
                self.counts["guard_published_before_verdict"] += early
            if poisoned:
                self.counts["guard_poisoned_signs"] += poisoned

    def note_executor(self, key: str, n: int = 1) -> None:
        """LANDED_AFTER_H2D_ENV: the executor's part of the guards' counters on this rank's stats line
        (EXECUTOR_COUNTERS: guard_commit_unheld, verdict_restarts, page_read_joins). Any thread."""
        if key not in EXECUTOR_COUNTERS:
            raise KeyError(f"{key!r}: not an executor counter ({', '.join(EXECUTOR_COUNTERS)})")
        if not self.landed_after_h2d or not n:
            return
        with self._lock:
            self.counts[key] += int(n)

    def _hold_back(self, step: _Pass) -> None:
        """LANDED_AFTER_H2D_ENV: the step keeps only what may be published now; a request's held part goes on its
        `deferred` step (released or dropped with its verdict and landing), a dropped part is dropped here."""
        with self._lock:
            keep_signs, keep_windows, keep_fa = [], [], []
            for item, st, keep, kind in (
                [(t, t.st, keep_signs, "signs") for t in step.signs]
                + [(s, s, keep_windows, "windows") for s in step.windows]
                + [(x, x[0], keep_fa, "fa_tasks") for x in step.fa_tasks]
            ):
                state = self._publish_state_locked(st)
                if state == "post":
                    keep.append(item)
                    continue
                if st.deferred is None:
                    st.deferred = _Pass([], [], [], [], [])
                getattr(st.deferred, kind).append(item)
                self.counts["deferred_publications"] += 1
                if state == "drop":
                    self._deferred_locked(st)
                else:
                    self._parked.add(st.rid)
            step.signs, step.windows, step.fa_tasks = keep_signs, keep_windows, keep_fa

    def _check_parked(self) -> None:
        """LANDED_AFTER_H2D_ENV (the save completer, each round): held publications whose landing's outcome came."""
        if not self._parked:
            return
        with self._lock:
            for rid in list(self._parked):
                st = self._state(rid)
                if st is None:
                    self._parked.discard(rid)
                    continue
                self._deferred_locked(st)

    def _post_sign(self, task: _SignTask) -> None:
        pages = [[g.as_list()[1:] for g in runs] for runs in task.pages]
        header = {
            "kind": "sign",
            "group": task.group,
            "pages": pages,
            "rid": task.st.drid,
            "version": task.version,
            "meta": dict(task.meta),
        }
        self.counts["sign_tasks"] += 1

        def on_result(op: str, fields: dict, _payload: bytes) -> None:
            self._on_signed(task, fields)

        try:
            self.mover.post(header, b"", on_result)
        except Exception as exc:  # noqa: BLE001 - not signed: the blocks have no writer signature
            self._on_signed(
                task,
                {"ok": False, "error": f"post failed: {type(exc).__name__}: {exc}"},
                posted=False,
            )
            return
        self._sign_posted(task)

    def _sign_posted(self, task: _SignTask) -> None:
        """A sign task is with the mover: a ring range stays out until it answered (`_sign_done`)."""

    def _sign_done(self, task: _SignTask, ok: bool) -> None:
        """A ring range is reused only once the mover read it (I3)."""
        if task.ring:
            self.ring.give_back([g for runs in task.pages for g in runs])

    def _on_signed(self, task: _SignTask, fields: dict, posted: bool = True) -> None:
        """The mover's `sig` / `win_landed` (its reader thread; the directory has its own copy), or a post that never
        reached the mover (`posted` False: for a window, the directory would wait for it until its timeout)."""
        ok = bool(fields.get("ok"))
        if not ok:
            self.counts["sign_refused" if task.ring else "win_refused"] += 1
            _warn(
                self.counts["sign_refused"] + self.counts["win_refused"],
                f"request {task.st.drid}: the mover "
                f"refused to sign {len(task.pages)} pages of group {task.group}: "
                f"{fields.get('error') or fields.get('regions')}",
            )
        self._sign_done(task, ok)
        if not task.ring:
            with self._lock:
                task.st.signs_inflight -= 1
                self.counts["win_signed"] += int(ok)
                if not posted:
                    task.st.win_given_up = True
                    task.st.win_cause = task.st.win_cause or "sign_refused"
                    self.counts["win_given_up_sign_refused"] = (
                        self.counts.get("win_given_up_sign_refused", 0) + 1
                    )
                    self._fail_window_locked(task.st)
                self._drained_locked(task.st)

    @staticmethod
    def _short_tail(st: _Req) -> bool:
        """Whether the new end's snapshot lacks exactly the bottom of its rewind tail: one run of unwritten slots right
        above its sinks, every slot above it written -- blocks this request never held, as it computed fewer blocks
        past its resume point than the tail (it holds the window it loaded and what it computed)."""
        written = [i in st.win_written for i in range(len(st.win_blocks))]
        if all(written):
            return False
        first = written.index(False)
        above = first
        while above < len(written) and not written[above]:
            above += 1
        return 0 < above < len(written) and all(written[above:])

    def _give_up_window_locked(
        self, st: _Req, why: str, force: bool = False, cause: str = "other"
    ) -> None:
        """Under self._lock: the new end's window snapshot cannot be whole -- the directory fails its write task now
        (`copied` failed) and gets its grains back once nothing of this rank writes them (`copied` drained, a
        message of its own: the directory reads drained before failed). The new end is then not registered.
        `force`: also a window marked whole whose sign task has not gone out (its last pass failed). `cause`:
        win_given_up_<cause> (no_target, save_error, short_tail, not_whole, dropped_step, pass_abandoned)."""
        if st.win_done and not force:
            return
        st.win_done = st.win_given_up = True
        st.win_cause = st.win_cause or cause
        self.counts["win_given_up"] += 1
        self.counts[f"win_given_up_{cause}"] = self.counts.get(f"win_given_up_{cause}", 0) + 1
        _warn(
            self.counts["win_given_up"], f"request {st.drid}: {why}; its new end is not registered"
        )
        if st.write is not None:
            self._fail_window_locked(st)

    def _fail_window_locked(self, st: _Req) -> None:
        if not st.lost_sent:
            self._send_locked(st.rid, "copied", rid=st.drid, failed=[st.write.task])
            st.drain.add(st.write.task)
            self._drained_locked(st)

    def _drained_locked(self, st: _Req) -> None:
        """Under self._lock: once nothing of this rank can still write or sign the request's grains, the tasks
        waiting for that are reported drained."""
        if st.drain and st.writes_inflight <= 0 and st.signs_inflight <= 0:
            tasks, st.drain = sorted(st.drain), set()
            self.counts["drained_late"] += 1
            self._send_locked(st.rid, "copied", rid=st.drid, drained=tasks)

    # ---- FA_AHEAD_ENV: the write targets of a chain predicted inclusive, as its passes write ----

    def _fa_ask_locked(self, st: _Req, frontier: int) -> None:
        """Under self._lock (a pass's snapshot, any thread): the request wrote up to `frontier`; if its targets end
        less than fa_ahead segments past it, the directory thread asks for the next ones (one ask at a time; none
        once the directory said done or an ask failed). O(1); the executor thread never waits for the answer."""
        if (
            st.fa_more_stop
            or st.fa_more_inflight
            or st.lost_sent
            or st.handed
            or st.fa_planned_end >= st.blocks
        ):
            return
        sb = SEGMENT_BLOCKS
        if st.fa_planned_end >= min(st.blocks, (frontier // sb + self.tun.fa_ahead) * sb):
            return
        st.fa_more_inflight = True
        self.counts["fa_more_asked"] = self.counts.get("fa_more_asked", 0) + 1
        self._outbox.append(("fa_more", st.rid, {"st": st, "frontier": int(frontier)}, b""))
        self._lock.notify_all()

    def _run_fa_more(self, rid: int, job: dict) -> None:
        """The directory thread: one `fa_more` round trip. New targets join the request's (its later passes write
        them); for a request gone or handed off meanwhile they are given up and drained at once (nothing of this
        rank writes them). Any answer but ok -- gone, refused, unknown (a timeout, a lost link) -- stops the asks: the
        blocks past its targets are not written, its generation rank's at the hand-off."""
        st: _Req = job["st"]
        started = time.perf_counter()
        if (
            self.tun.fa_more_async
        ):  # FA_MORE_ASYNC_ENV: the answer on the receiver thread, this thread goes on
            self.counts["fa_more_async"] = self.counts.get("fa_more_async", 0) + 1
            try:
                self.directory.request_async(
                    "fa_more",
                    lambda reply, _body: self._fa_more_answer(rid, st, reply, started),
                    rid=st.drid,
                    frontier=job["frontier"],
                )
            except Exception as exc:  # noqa: BLE001 - the asks stop; nothing waits for them
                self._fa_more_answer(
                    rid, st, {"status": UNKNOWN, "error": f"{type(exc).__name__}: {exc}"}, started
                )
            return
        try:
            reply, _body = self.directory.request("fa_more", rid=st.drid, frontier=job["frontier"])
        except Exception as exc:  # noqa: BLE001 - the asks stop; nothing waits for them
            reply = {"status": UNKNOWN, "error": f"{type(exc).__name__}: {exc}"}
        self._fa_more_answer(rid, st, reply, started)

    def _fa_more_answer(self, rid: int, st: "_Req", reply: dict, started: float) -> None:
        """A `fa_more` answer (the directory thread, or with FA_MORE_ASYNC_ENV the client's receiver thread)."""
        self.ms.setdefault("fa_more", Samples()).add((time.perf_counter() - started) * 1e3)
        rows = []
        if reply.get("status") == OK:
            try:
                rows = [
                    WriteTarget.of_blocks(row, self._gpp[self.fa_group])
                    for row in reply.get("fa_write") or ()
                ]
            except (ValueError, TypeError, IndexError, KeyError):
                reply = {"status": UNKNOWN, "error": "unreadable fa_more answer"}
                rows = []
        with self._lock:
            st.fa_more_inflight = False
            dead = (
                st.lost_sent or st.handed or self._refused_locked(st) or self._state(rid) is not st
            )
            unused = []
            if reply.get("status") != OK:
                st.fa_more_stop = True
                self.counts["fa_more_failed"] = self.counts.get("fa_more_failed", 0) + 1
            elif reply.get("done"):
                st.fa_more_stop = True
            fresh = []
            known = {t.task for t in st.fa_writes}
            for t in rows:
                if t.task in known:
                    continue
                if dead or t.machine != self.machine:
                    unused.append(t)
                else:
                    fresh.append(t)
            if fresh:
                base = len(st.fa_writes)
                st.fa_writes = tuple(st.fa_writes) + tuple(fresh)
                for i, t in enumerate(fresh):
                    for k in range(len(t.pages)):
                        st.fa_slot[t.first + k] = (base + i, k)
                st.fa_planned_end = max(
                    st.fa_planned_end, max(t.first + len(t.pages) for t in fresh)
                )
                self.counts["fa_more_targets"] = self.counts.get("fa_more_targets", 0) + len(fresh)
            for t in unused:
                self.counts["targets_returned"] += 1
                self._send_locked(rid, "copied", rid=st.drid, failed=[t.task])
                self._send_locked(rid, "copied", rid=st.drid, drained=[t.task])

    # ---- 5. hand-off, and the page-freeing paths ----

    @_hook("handoff")
    def handoff(
        self,
        rid: int,
        peers: Sequence[Tuple[str, int, int]],
        max_new: Optional[int] = None,
        isl: Optional[int] = None,
        chain_key: Optional[Callable[[], Optional[Tuple[Any, Any, int]]]] = None,
        copy: Optional[Callable[[], Optional[Tuple[Any, Any, int, Any]]]] = None,
    ) -> bool:
        """`release_transfer` succeeded (executor thread): the generation rank owns the request's blocks. Void after the
        request was released or lost (I8): nothing is sent. `max_new`: the request's maximum new tokens (the
        directory's short-decode valve, 2.2 rule 5); `isl`: its prompt tokens (the timeline's). `chain_key`: what
        builds the request's chain key (module `chain_key`, while its tokens are still there): the chain joins
        increment 2's tree sample -- called (its tokens copied) only while the coming window still needs a key.
        `copy` (CTX_COPY_ENV, increment 8): what builds the readable copy's key -- (reuse scope, tokens, blocks, the
        FA group's base pages: module `copy_key`) -- called only with the copy on: the hand-off then carries `copy`
        {blocks: n} and a payload of n int32 pages (-1: no page) and n u64 generation words read now, and the n
        blocks are raised to CTX_COPY_HIGH in the reuse tree until `copy_done` (or CTX_COPY_S). Returns whether it
        was sent."""
        self.drain_saves()  # SAVE_ASYNC_ENV: the request's last pass registered its writes first
        key = None
        made = None
        if copy is not None and self.copy_state == "on":
            try:
                made = copy()
            except Exception as exc:  # noqa: BLE001 - no copy for this hand-off, counted
                _warn(
                    self.counts["copy_no_key"] + 1,
                    f"rank {self.rank}: the readable copy's key failed: {exc!r}",
                )
            if made is None:
                self.counts["copy_no_key"] += 1
        raised = None
        self._dup_handoffs += 1
        if (
            chain_key is not None
            and len(self._dup_keys) < DUP_CHAINS
            and self._clock() >= self._dup_from
        ):
            try:
                key = chain_key()
            except Exception:  # noqa: BLE001 - a readout: one chain less in the sample, counted
                self.counts["dup_key_errors"] += 1
        with self._lock:
            st = self._state(rid)
            if st is None or st.lost_sent:
                if st is not None or int(rid) in self._tombstones:
                    self.counts["handoff_void"] += 1
                return False
            if not peers:
                self.counts["handoff_no_peer"] += 1
            self.counts["handoff_extra_peers"] += max(
                0, len(peers) - 1
            )  # one generation rank owns the request
            short = st.write is not None and not st.win_done and self._short_tail(st)
            if short:  # (the directory counts it and what later turns recompute for it)
                self.counts["short_tail_ends"] += 1
                self._give_up_window_locked(
                    st,
                    "the bottom of its window snapshot's rewind tail was never this "
                    "request's (fewer new blocks than the tail past its resume point)",
                    cause="short_tail",
                )
            elif st.write is not None and not st.win_done:
                self._give_up_window_locked(
                    st, "its window snapshot was not whole at the hand-off", cause="not_whole"
                )
            abandoned = ""  # why its new end's window is not whole here: the directory must not register that end
            if st.win_blocks and (st.win_given_up or (st.write is None and not st.win_done)):
                abandoned = st.win_cause or "no_target"
                name = (
                    f"win_abandoned_{abandoned}"  # (not `key`: that is the chain key built above)
                )
                self.counts[name] = self.counts.get(name, 0) + 1
            self._settle_deferred_locked(
                st, "held back at the hand-off with its verdict or landing still pending"
            )
            for i, target in enumerate(
                st.fa_writes
            ):  # FA writes it did not write whole fail, then drain
                if i not in st.fa_reported:
                    st.fa_reported.add(i)
                    self._send_locked(st.rid, "copied", rid=st.drid, failed=[target.task])
                    st.drain.add(target.task)
            self._drained_locked(st)
            del self._req[st.rid]
            self._kept.pop(st.rid, None)
            self._tombstone_locked(st.rid)
            st.handed = True
            self._return_grants_locked(st)
            name, rank, peer_rid = peers[0] if peers else ("", -1, "")
            loaded = st.loaded_end if st.loaded else 0
            signed = max(
                st.blocks if st.signed_low is None else st.signed_low,
                0 if st.unsigned_top is None else st.unsigned_top + 1,
            )  # every block from it on is signed
            used = st.used
            if st.rebased:  # a commit rebased them after the books named their page: another byte version goes to gen
                used_blocks = {b for first, count in st.used for b in range(first, first + count)}
                self.counts["loaded_but_rebased"] += len(st.rebased & used_blocks)
                self.counts["saved_but_rebased"] += sum(
                    1 for b in st.rebased if max(loaded, signed) <= b < st.blocks
                )
                if self.tun.rebased_handoff:
                    used = block_runs(used_blocks - st.rebased)
            fields = {
                "rid": st.drid,
                "gen": [str(name), int(rank), str(peer_rid)],
                "blocks": st.blocks,
                "loaded": loaded,
                "signed_from": max(loaded, signed),
                "used": used_field(used),
                **({"short_tail": True} if short else {}),
            }
            if (
                self.tun.fa_ahead > 0
            ):  # FA_AHEAD_ENV: the end of the targets it had (0: none) -- past it they go
                fields["fa_end"] = int(st.fa_planned_end)
            if st.rebased and self.tun.rebased_handoff:
                fields["rebased"] = used_field(block_runs(st.rebased))
            if abandoned and self.tun.win_reask > 0:
                fields["win_abandoned"] = abandoned
            local = self._local_runs(st)
            if local is not None:
                fields["local"] = used_field(local)
            self._note_tokens_locked(st, isl, local)
            if max_new is not None:
                fields["max_new"] = int(max_new)
            payload = b""
            if made is not None:
                payload, raised = self._copy_payload_locked(st, made)
                if raised is not None:
                    fields["copy"] = {"blocks": raised[2]}
            self.counts["handoffs"] += 1
            if (
                self.landed_after_h2d
                and st.bind_load
                and st.loaded
                and (st.verdict is None or not st.verdict.ok)
            ):
                self.counts["guard_handoff_before_verdict"] += (
                    1  # guard 4's tripwire (the send gate holds them)
                )
            self._send_locked(st.rid, "handoff", payload, **fields)
            if (
                st.tl is not None
            ):  # its line goes right behind the hand-off, from the directory thread
                st.tl.mark("handoff", self._clock())
                st.tl.end, st.tl.isl = "handoff", None if isl is None else int(isl)
                self._outbox.append(("timeline", st.rid, {"st": st}, b""))
            if key is not None and len(self._dup_keys) < DUP_CHAINS:
                self._dup_keys.append((key[0], key[1], int(key[2]), st.chain))
        if (
            raised is not None
        ):  # (executor thread, the manager's lock: after the hand-off went to the outbox)
            self._reprioritize(raised[0], raised[1], raised[2], CTX_COPY_HIGH, "copy_raised")
        return True

    # ---- increment 8: the readable ctx copy (CTX_COPY_ENV) ----

    def start_copy(self, kv_cache_manager, timeout_s: float = 600.0) -> None:
        """CTX_COPY_ENV, PyExecutor at the pool's start, after the victim lender's and before serving
        (`start_ctx_copy`): the FA pool group's generation words (the manager's `external_page_generations`: from here
        on a slot's word moves before the slot holds anything else) and this rank's source for the readers of its
        copies -- the victim lender's when it lends (one NIXL agent, one registration: the KV pool's spans, both groups'
        slot regions and words), else one of the same shape (`copy_source_factory`) -- told the directory once
        (`ctx_source`). Never raises: a failure turns the copy off on this rank (its hand-offs carry none)."""
        if self.copy_state != "new":
            return
        try:
            impl = getattr(kv_cache_manager, "impl", kv_cache_manager)
            address, count = (int(x) for x in impl.external_page_generations(self.fa_group))
            self._copy_words = np.ctypeslib.as_array(
                (ctypes.c_uint64 * count).from_address(address)
            )
            lent = getattr(self.lender, "source", None) if self.lender is not None else None
            source = (
                dict(lent)
                if lent is not None
                else self._own_copy_source(kv_cache_manager, address, count, timeout_s)
            )
            if (
                str(self.fa_group) not in (source.get("gens") or {})
                or str(self.fa_group) not in source["regions"]
            ):
                raise ValueError(
                    f"the source has no words or regions of layer group {self.fa_group}"
                )
        except Exception as exc:  # noqa: BLE001 - the copy is optional: the rank serves without it
            self.copy_state = "off"
            self.counts["copy_source_errors"] += 1
            _log(
                "error",
                f"rank {self.rank}: the readable copy's source failed ({type(exc).__name__}: {exc}); "
                "its hand-offs carry no copy",
            )
            return
        self._copy_manager, self.copy_source, self.copy_state = kv_cache_manager, source, "on"
        with self._lock:
            self._send_locked(None, "ctx_source", ctx_source=source)
        _log(
            "info",
            f"rank {self.rank}: hand-offs carry a readable copy (FA pages at priority {CTX_COPY_HIGH} until "
            f"copy_done or {CTX_COPY_S:g} s); source {'the victim lender' if lent is not None else 'its own'}, "
            f"{len(source.get('spans') or ())} spans, {count} words",
        )

    def _own_copy_source(
        self, kv_cache_manager, address: int, count: int, timeout_s: float
    ) -> dict:
        """The copy's source without a lender: `copy_source_factory` (start_ctx_pool's NixlGenSource) over the KV
        pool's spans with the FA words as DRAM, registered now; its description with the FA slot regions (page p of
        region r at base + stride x p), page bytes and words, keyed by layer group as the lender's victim_source."""
        if self.copy_source_factory is None:
            raise RuntimeError("no source factory (start_ctx_pool makes it)")
        fa = self.fa_group
        first, second = list(self.device_regions(fa, 0)), list(self.device_regions(fa, 1))
        regions = {
            str(fa): [
                [int(a0), int(a1) - int(a0), int(n)] for (a0, n), (a1, _) in zip(first, second)
            ]
        }
        if any(stride < n for _, stride, n in regions[str(fa)]):
            raise ValueError(
                f"layer group {fa}: slot regions {regions[str(fa)]} overlap from one slot to the next"
            )
        made = self.copy_source_factory(
            kv_cache_manager, regions=regions, dram=[(address, 8 * count)]
        )
        deadline = time.monotonic() + float(timeout_s)
        while not made.ready():
            if time.monotonic() > deadline:
                raise TimeoutError(f"the source was not registered in {float(timeout_s):g} s")
            time.sleep(0.05)
        desc = made.describe(0.0)
        if desc is None:
            raise RuntimeError(f"its registration failed: {getattr(made, 'error', None)}")
        self._copy_agent = made  # its agent (and the registrations) live with the pool
        return dict(
            desc,
            regions=regions,
            page_bytes={str(fa): self._page_bytes[fa]},
            gens={str(fa): [address, count]},
        )

    def _copy_payload_locked(self, st: _Req, made) -> Tuple[bytes, Optional[Tuple[Any, Any, int]]]:
        """Under self._lock, at the hand-off: the copy's payload -- blocks [0, n) of the request's chain (n: its
        blocks, as far as the key and its pages reach): n int32 base pages (-1: none) then n u64 generation words
        as they are now (0 where no page) -- and (scope, tokens, n) to raise, tracked until it is lowered."""
        scope, tokens, blocks, pages = made
        pages = np.asarray(pages, dtype=np.int64).ravel()
        n = min(int(st.blocks), int(blocks), int(pages.size))
        if n <= 0:
            self.counts["copy_no_key"] += 1
            return b"", None
        pages = pages[:n]
        present = (pages >= 0) & (pages < self._copy_words.size)
        words = np.zeros(n, dtype=np.uint64)
        words[present] = self._copy_words[pages[present]]
        pages = np.where(present, pages, -1).astype(np.int32)
        self.counts["copy_handoffs"] += 1
        self.counts["copy_blocks"] += n
        self.counts["copy_absent_pages"] += int(n - int(present.sum()))
        self._copies.pop(st.drid, None)
        self._copies[st.drid] = (self._clock() + CTX_COPY_S, scope, tokens, n)
        return pages.tobytes() + words.tobytes(), (scope, tokens, n)

    def _on_copy_done(self, msg: Mapping[str, Any]) -> None:
        """The directory's `copy_done` {rid} (its thread): lowered in the executor's next gap (`_copy_step`)."""
        self._copy_done.append(str(msg.get("rid")))

    def _copy_step(self) -> None:
        """The gap after a launch (CTX_COPY_ENV): copies the directory is done with (`copy_done`), then those past
        CTX_COPY_S (or the oldest while more than CTX_COPY_OPEN are open), go back to the tree's priority --
        CTX_COPY_PER_GAP at most a gap, oldest first."""
        todo = []
        while self._copy_done and len(todo) < CTX_COPY_PER_GAP:
            drid = self._copy_done.popleft()
            entry = self._copies.pop(drid, None)
            if entry is None:  # lowered already (past CTX_COPY_S), or not this rank's
                self.counts["copy_done_unknown"] += 1
                continue
            todo.append((entry, "copy_lowered_done"))
        now = self._clock()
        while self._copies and len(todo) < CTX_COPY_PER_GAP:
            drid, entry = next(iter(self._copies.items()))
            if entry[0] > now and len(self._copies) <= CTX_COPY_OPEN:
                break
            del self._copies[drid]
            todo.append(
                (entry, "copy_lowered_timeout" if entry[0] <= now else "copy_lowered_early")
            )
        for (_at, scope, tokens, n), counter in todo:
            self._reprioritize(scope, tokens, n, CTX_COPY_LOW, counter)

    def _reprioritize(self, scope, tokens, n: int, priority: int, counter: str) -> None:
        """Executor thread: the committed FA pages of blocks [0, n) along the chain's tokens at `priority` (the
        manager's reprioritize_committed_blocks: queued ones requeued, held ones keep it for their release); none
        of them in the tree any more is counted copy_lowered_gone. Never raises."""
        impl = getattr(self._copy_manager, "impl", self._copy_manager)
        try:
            got = impl.reprioritize_committed_blocks(scope, tokens, [0, int(n)], int(priority))
        except Exception as exc:  # noqa: BLE001 - its pages keep the priority they had, counted
            self.counts["copy_prio_errors"] += 1
            _warn(
                self.counts["copy_prio_errors"],
                f"rank {self.rank}: reprioritize to {priority} failed: {exc!r}",
            )
            return
        self.counts[counter] += 1
        if priority == CTX_COPY_LOW and not int((got or {}).get("matched_blocks", 1)):
            self.counts["copy_lowered_gone"] += 1

    # ---- increment 2: the reuse tree's bytes the host holds too ----

    def after_launch(self, kv_cache_manager, level=None) -> None:
        """The gap after a launch (PyExecutor._kv_pool_after_launch, executor thread): every DUP_EVERY_S, increment 2's
        tree sample -- the keys the window took, one chain walked a gap (`_dup_step`); nothing otherwise. A window's
        start sets when the next one's keys start to be taken: about DUP_CHAINS hand-offs before it, at this
        window's hand-off rate (every hand-off before that copies nothing). With CTX_COPY_ENV, first the readable
        copies to lower (`_copy_step`)."""
        if self.copy_state == "on" and (self._copy_done or self._copies):
            self._copy_step()
        if not self._dup_walk:
            now = self._clock()
            if now - self._dup_at < DUP_EVERY_S:
                return
            rate = self._dup_handoffs / max(now - self._dup_at, 1e-9)
            lead = DUP_EVERY_S if rate <= 0 else min(DUP_EVERY_S, DUP_CHAINS / rate)
            self._dup_at, self._dup_from, self._dup_handoffs = now, now + DUP_EVERY_S - lead, 0
            with self._lock:
                self._dup_walk, self._dup_got, self._dup_keys = self._dup_keys, [], []
            if not self._dup_walk:
                return
        self._dup_step(kv_cache_manager)

    @_hook("dup")
    def _dup_step(self, kv_cache_manager) -> None:
        """One chain of the sample walked in the reuse tree: its full blocks still there along its token path -- the C++
        image's drop_committed_blocks with no range, which only walks (nothing is dropped), else probe_reuse's match.
        The last walk of a window queues the directory's `host_prefix` question for those prefixes."""
        scope, tokens, blocks, chain = self._dup_walk.pop()
        impl = getattr(kv_cache_manager, "impl", kv_cache_manager)
        walk, probe = (
            getattr(impl, "drop_committed_blocks", None),
            getattr(impl, "probe_reuse", None),
        )
        matched = window = (
            0  # the full-attention blocks the tree holds, the deepest point it holds the window of
        )
        try:
            if callable(walk):
                matched = int(walk(scope, tokens, [])["matched_blocks"])
                if callable(
                    probe
                ):  # the reuse point: there every pool group, the window's too, has its pages
                    window = int(probe(scope, tokens)) // self.tokens_per_block
            elif callable(probe):
                matched = window = int(probe(scope, tokens)) // self.tokens_per_block
            else:  # a manager that cannot say: no sample this window (nothing to scale)
                self.counts["dup_unsupported"] += 1
                self._dup_walk, self._dup_got = [], []
                return
        except Exception as exc:  # noqa: BLE001 - a readout: that chain counts as gone from the tree
            self.counts["dup_walk_errors"] += 1
            _warn(
                self.counts["dup_walk_errors"],
                f"rank {self.rank}: the tree sample's walk failed: {exc!r}",
            )
        matched = min(matched, int(blocks), len(chain) // HASH_BYTES)
        if matched > 0:
            self._dup_got.append(
                (chain[: matched * HASH_BYTES], matched, max(0, min(window, matched)))
            )
        if self._dup_walk:
            return
        got, self._dup_got = self._dup_got, []
        with self._lock:
            if got:
                self._outbox.append(("host_prefix", None, {"got": got}, b""))
                self._lock.notify_all()
            else:  # nothing of the sample is in the tree: nothing of it is a duplicate
                self._dup_result = dict(self._empty_dup(), at=self._clock())
                self.counts["dup_samples"] += 1

    @staticmethod
    def _empty_dup() -> dict:
        return {
            "chains": 0,
            "tree_blocks": 0,
            "dup_blocks": 0,
            "gen_blocks": 0,
            "victim_blocks": 0,
            "inflight_blocks": 0,
            "none_blocks": 0,
            "none_by": {},
            "gen_ranks": {},
            "win_chains": 0,
            "win_blocks": 0,
            "win_host_blocks": 0,
            "win_gen_blocks": 0,
            "win_victim_blocks": 0,
            "win_inflight_blocks": 0,
            "win_none_blocks": 0,
        }

    def _run_host_prefix(self, job: dict) -> None:
        """The directory thread: who else holds the sample's tree blocks (`host_prefix`): per block the host, a
        generation rank, something on its way to the host (in flight) or no one -- and who holds the window at the
        deepest point the tree holds one; its result. A directory that answers only `host` (no owners) gives the
        host split alone."""
        got = [
            (
                c[: min(n, HOST_PREFIX_BLOCKS) * HASH_BYTES],
                min(n, HOST_PREFIX_BLOCKS),
                min(w, HOST_PREFIX_BLOCKS),
            )
            for c, n, w in job["got"]
        ]  # (a chain past one query's blocks: its first HOST_PREFIX_BLOCKS)
        lengths, windows = [n for _, n, _ in got], [w for _, _, w in got]
        host, owners, win = [], [], []
        for batch in host_prefix_batches(
            lengths
        ):  # each one query: the directory walks HOST_PREFIX_BLOCKS at most
            part = [got[i] for i in batch]
            reply, _ = self.directory.request(
                "host_prefix",
                b"".join(c for c, _, _ in part),
                lengths=[n for _, n, _ in part],
                windows=[w for _, _, w in part],
                **({"tail": self.rewind_tail} if self.rewind_tail else {}),
            )
            h = reply.get("host") if reply.get("status") == OK else None
            if not isinstance(h, list) or len(h) != len(part):
                self.counts["dup_query_failed"] += 1
                _warn(
                    self.counts["dup_query_failed"],
                    f"rank {self.rank}: host_prefix answered "
                    f"{reply.get('status')} {reply.get('error', '')}: no tree duplicate sample this window",
                )
                return
            self.counts["dup_queries"] += 1
            host += h
            o, x = reply.get("owners"), reply.get("win")
            owners = (
                owners + o
                if owners is not None and isinstance(o, list) and len(o) == len(part)
                else None
            )
            win = (
                win + x if win is not None and isinstance(x, list) and len(x) == len(part) else None
            )
        res = dict(self._empty_dup(), chains=len(lengths), tree_blocks=sum(lengths))
        res["dup_blocks"] = sum(min(max(int(h), 0), n) for h, n in zip(host, lengths))
        if isinstance(owners, list) and len(owners) == len(lengths):
            for rows in owners:
                for count, kind, where in rows:
                    if kind in ("gen", "victim", "inflight", "none"):
                        res[f"{kind}_blocks"] += int(count)
                    if (
                        kind == "none"
                    ):  # why the tables do not hold it (a newer directory's `where`)
                        why = str(where) or "unknown"
                        res["none_by"][why] = res["none_by"].get(why, 0) + int(count)
                    if kind == "gen":
                        res["gen_ranks"][str(where)] = res["gen_ranks"].get(str(where), 0) + int(
                            count
                        )
        else:  # an older directory: the host split alone
            res.update(
                gen_blocks=None,
                victim_blocks=None,
                inflight_blocks=None,
                none_blocks=None,
                gen_ranks=None,
                none_by=None,
            )
        if isinstance(win, list) and len(win) == len(lengths):
            for kind, point in zip(win, windows):
                blocks = min(self._win_reach, point) if point else 0
                if blocks:
                    res["win_chains"] += 1
                    res["win_blocks"] += blocks
                    res[
                        f"win_{kind if kind in ('host', 'gen', 'victim', 'inflight') else 'none'}_blocks"
                    ] += blocks
        else:
            res.update(
                win_chains=None,
                win_blocks=None,
                win_host_blocks=None,
                win_gen_blocks=None,
                win_victim_blocks=None,
                win_inflight_blocks=None,
                win_none_blocks=None,
            )
        with self._lock:
            self._dup_result = dict(res, at=self._clock())
            self.counts["dup_samples"] += 1

    def _dup_fields(self) -> dict:
        """The stats line's increment-2 fields (the ledger's owner split, "stored once"): tree_bytes / tree_win_bytes
        (the GPU pool groups' evictable pages at the last note_iteration); of the full-attention tree, the share the
        last sample found a host arena also holds (tree_host_dup_bytes), a generation rank owns (tree_gen_dup_bytes),
        a victim lender holds in lent pages (tree_victim_dup_bytes), held only in this rank's HBM
        (tree_private_only_bytes, ~0; tree_private_only_by_reason: why the pool's tables do not hold them --
        `pool_eviction` / `stale_delete`, the pool let go of rows the tree still holds; `not_landed` / `failed_load` /
        `other_unsigned` / `other`, lost on the way; `unregistered`, never registered and not remembered gone;
        `leaving`, on their way out) or on its way to the host (tree_inflight_bytes) -- the five add up to
        tree_bytes; of the window tree -- the windows at the deepest points
        its sampled chains reuse -- the same split (tree_win_*); each times its tree's bytes (None before a sample, or
        when the directory cannot say), and the sample behind them."""
        with self._lock:
            res = None if self._dup_result is None else dict(self._dup_result)
            gib = {
                name: (values or {}).get("evictable_gib") for name, values in self._kv_now.items()
            }
        as_bytes = lambda g: None if g is None else int(round(float(g) * (1 << 30)))  # noqa: E731
        tree, tree_win = as_bytes(gib.get("fa")), as_bytes(gib.get("window"))

        def share(part: str, whole: str, of) -> Optional[int]:
            if res is None or of is None or res.get(part) is None or res.get(whole) is None:
                return None
            return int(of * res[part] / res[whole]) if res[whole] else 0

        sample = None
        if res is not None:
            sample = {k: v for k, v in res.items() if k != "at"}
            sample["age_s"] = round(self._clock() - res["at"], 1)
        return {
            "tree_bytes": tree,
            "tree_win_bytes": tree_win,
            "tree_host_dup_bytes": share("dup_blocks", "tree_blocks", tree),
            "tree_gen_dup_bytes": share("gen_blocks", "tree_blocks", tree),
            "tree_victim_dup_bytes": share("victim_blocks", "tree_blocks", tree),
            "tree_private_only_bytes": share("none_blocks", "tree_blocks", tree),
            "tree_private_only_by_reason": (
                None
                if res is None or res.get("none_by") is None or tree is None
                else {
                    why: int(tree * n / res["tree_blocks"]) if res["tree_blocks"] else 0
                    for why, n in sorted(res["none_by"].items())
                }
            ),
            "tree_inflight_bytes": share("inflight_blocks", "tree_blocks", tree),
            "tree_win_host_dup_bytes": share("win_host_blocks", "win_blocks", tree_win),
            "tree_win_gen_dup_bytes": share("win_gen_blocks", "win_blocks", tree_win),
            "tree_win_victim_dup_bytes": share("win_victim_blocks", "win_blocks", tree_win),
            "tree_win_private_only_bytes": share("win_none_blocks", "win_blocks", tree_win),
            "tree_win_inflight_bytes": share("win_inflight_blocks", "win_blocks", tree_win),
            "tree_host_dup_sample": sample,
        }

    def note_end(self, rid: int, reason: str) -> None:
        """Why a request is about to free its pages (send_failed, timeout, cancelled, error, ...), for `release`."""
        self.drain_saves()
        with self._lock:
            st = self._state(rid)
            if st is not None and not st.end_reason:
                st.end_reason = str(reason)

    @_hook("release")
    def release(self, rid: int, reason: str = "", keep: bool = False) -> bool:
        """The request's pages are being freed (the connector's request_reset) before its hand-off: send failure,
        cancel, error, timeout (2.7) -- its grants go back, then `lost`; a host copy it resumed from is not freed by it.
        `keep`: the request runs again under the same id (a claim that did not fit the pass, a failed load's
        restart): only its grants go back, its write target and lookup answer stay (a failed load dropped the answer
        already), and it is not tombstoned. Returns whether the request was known here."""
        self.drain_saves()  # SAVE_ASYNC_ENV: what the request's queued passes set is in place first
        with self._lock:
            if not keep:
                self._stalled.pop(
                    int(rid), None
                )  # never admitted: its stall is not a wait for room any more
            st = self._state(rid)
            if st is None:
                return False
            self.counts["released"] += 1
            st.bind_event.set()
            if not keep:
                del self._req[st.rid]
                self._kept.pop(st.rid, None)
                self._tombstone_locked(st.rid)
                # A reason noted by who saw the failure (the coordinator: send_failed, timeout) beats the request's.
                self._end_locked(st, st.end_reason or reason or "freed")
                return True
            self.counts["kept"] += 1
            self._return_grants_locked(st)
            self._settle_deferred_locked(
                st, "the request runs again: what it held back is not published"
            )
            st.verdict_told, st.landing = False, None
            if st.tl is not None:
                st.tl.restarts += 1
                st.tl.mark("restart", self._clock(), first=False)
            if st.moved_sent:  # its pages were the one copy of what it moved: gone with them, the run again recomputes
                self.counts["moved_lost_restart"] += 1
                self._send_locked(
                    st.rid,
                    "lost",
                    rid=st.drid,
                    why=str(reason or "restart"),
                    side="ctx",
                    drained=st.writes_inflight <= 0 and st.signs_inflight <= 0,
                    scope="moved",
                )
            st.move_blocks, st.computed, st.moved_sent = 0, False, False
            st.rebased, st.win_reasks, st.win_cause = set(), 0, ""
            st.used_pass, st.used, st.local_first, st.computed_from = (), (), None, None
            st.pool_blocks = {}
            st.early_published = 0
            st.bind_id, st.bind_job, st.bind_answer, st.bind_load = 0, None, None, False
            st.fa_pages, st.win_pages, st.snapshot, st.snapshot_slot, st.gen_reads = (
                {},
                (),
                (),
                {},
                [],
            )
            st.vwin = None
            st.grants, st.grants_done = [], set()
            st.load_started = st.loaded = False
            st.loaded_end, st.verdict, st.readbacks, st.end_reason = 0, None, 0, ""
            st.unsigned_top = (
                None  # the run again saves what it computes again (what it signed stays signed)
            )
            if (
                st.win_given_up
            ):  # the directory dropped that target: the run again binds for a new one
                st.write, st.write_final, st.win_done, st.win_given_up = None, False, False, False
                st.write_event.clear()
                st.win_written = set()
            elif not st.win_done:
                st.win_written = (
                    set()
                )  # the run again writes the whole snapshot into the same target
            st.index = None
            self._kept[st.rid] = None
            while (
                len(self._kept) > self.tun.max_kept
            ):  # kept for a request that never came back: let it go
                old_rid, _ = self._kept.popitem(last=False)
                old = self._req.pop(old_rid, None)
                if old is not None:
                    self.counts["kept_dropped"] += 1
                    self._tombstone_locked(old_rid)
                    self._end_locked(old, "kept_dropped")
            return True

    def _end_locked(self, st: _Req, why: str) -> None:
        """Under self._lock: the request is gone here before its hand-off (released, evicted)."""
        st.queued = False
        st.bind_event.set()
        self._return_grants_locked(st)
        self._lost_locked(st, why)
        self._settle_deferred_locked(
            st, f"the request ended here ({why}): what it held back is not published"
        )
        if (
            st.tl is not None and not st.tl.end
        ):  # its line, from the directory thread (behind its `lost`)
            st.tl.mark("end", self._clock())
            st.tl.end = str(why)
            self._outbox.append(("timeline", st.rid, {"st": st}, b""))

    def _write_timeline(self, st: _Req) -> None:
        """The directory thread (TIMELINE_ENV): the request's timeline line, once its life here ended."""
        tl = st.tl
        if tl is None:
            return
        try:
            with (
                self._lock
            ):  # a copy (a late read-back's verdict may still note a time): the dumps runs outside
                if tl.end == "handoff":
                    tl.mark("handoff_sent", self._clock())  # the hand-off ran just before this job
                rec = tl.line(st, self.rank, self.machine, self.tokens_per_block)
            text = json.dumps(rec, separators=(",", ":"))
        except Exception as exc:  # noqa: BLE001 - a readout: counted, never raised
            self.counts["timeline_errors"] += 1
            _warn(
                self.counts["timeline_errors"],
                f"rank {self.rank}: request {st.drid}'s timeline: {exc!r}",
            )
            return
        self.counts["timelines"] += 1
        _log("info", f"rank {self.rank}: timeline {text}")

    def _lost_locked(self, st: _Req, why: str) -> None:
        """Under self._lock: `lost` once (side ctx): the directory drops what only the request held and tombstones
        it. `drained` when no copy or signing of this rank can still touch its grains, else its write tasks are
        reported drained once they ran."""
        if st.lost_sent or st.handed:
            return
        st.lost_sent = True
        self.counts["lost"] += 1
        if (
            st.moved_sent
        ):  # the one copy of what it moved goes with it (the directory voids those units)
            self.counts["moved_lost"] += 1
        drained = st.writes_inflight <= 0 and st.signs_inflight <= 0
        self._send_locked(st.rid, "lost", rid=st.drid, why=str(why), side="ctx", drained=drained)
        if not drained:
            st.drain.update(st.tasks())

    def _tombstone_locked(self, rid: int) -> None:
        self._tombstones[int(rid)] = None
        while len(self._tombstones) > self.tun.tombstones:
            self._tombstones.popitem(last=False)

    # ---- reporting and lifecycle ----

    def stats(self) -> dict:
        with self._lock:
            live = len(self._req)
            kv_pools = self._kv_stats_locked()
        ms = {k: v.quantiles() for k, v in self.ms.items()}
        return {
            "counts": dict(self.counts),
            "wait_s": {k: round(v, 3) for k, v in self.wait_s.items()},
            "requests": live,
            "ring_free": self.ring.free_grains(),
            "check_out": self.check.in_use(),
            "directory": dict(self.directory.counts),
            "ms": ms,
            "lookup_p99_ms": ms["lookup"].get("p99"),
            "bind_p99_ms": ms["bind"].get("p99"),
            "load_blocks": dict(self.load_blocks),
            "loads_over_992_blocks": self.load_blocks[f"over_{LOAD_BUCKETS[-1]}"],
            "load_copy_ms": ms["load_copy"],
            "load_readback_ms": ms["load_readback"],
            "load_check_ms": ms["load_verdict"],
            "gen_read_bytes": self.counts["gen_read_bytes"],
            "load_hist_ms": {
                "spec": HIST_SPEC,
                **{name: self.ms[k].histogram() for k, name in HIST_LATENCIES.items()},
            },
            "gen_read_pad_s": round(self.wait_s["gen_read"], 3),
            "gen_read_bad": self.counts["gen_read_bad"],
            "source_limits": self.limits.snapshot() if self.limits is not None else None,
            "gen_read_loads": self.counts["gen_read_loads"],
            "pad_retired": self.counts["pad_retired"],
            "pad_retired_bytes": self.counts["pad_retired_bytes"],
            "pad_retired_now": self._retired_slices(),
            "pad_late_answers": self.counts["pad_late_answers"],
            "reference_compared": self.counts["reference_compared"],
            "reference_bad": self.counts["reference_bad"],
            "recomputed_owned_blocks": sum(self.recomputed_owned.values()),
            "recomputed_owned_by_reason": dict(self.recomputed_owned),
            "recomputed_on_gen_blocks": self.recomputed_on_gen,
            "kv_pools": kv_pools,
            "hook_ms": {k: v.quantiles() for k, v in self.hook_ms.items()},
            "save_bytes": self.counts["save_bytes"],
            "save_pass_ms": ms["save_pass"],
            "save_gbps": round(self.counts["save_bytes"] / max(self.wait_s["save"], 1e-9) / 1e9, 3),
            "events": self._event_counts(),
            "cumem_serving": self.cumem_serving(),
            "rollback_on": self._rewind_tail_on,
            "rollback_tail_blocks": self.rewind_tail,
            "rollback_window_blocks": self.rewind_window,
            "rollback_depth": dict(self._rollback_depth),
            **self._dup_fields(),
            **(
                {"ctx_copy": self.copy_state, "copies_open": len(self._copies)}
                if self.ctx_copy
                else {}
            ),
            **(
                {
                    "slices_retired_now": {k: len(v) for k, v in list(self._retired.items()) if v},
                    "pad_slices": len(self._pad_rows),
                    "pad_floor": self._pad_floor(),
                }
                if self.load_liveness
                else {}
            ),
            **({"gen_load_cpu": self._gen_cpu_snapshot()} if self.gen_load_cpu is not None else {}),
            **({"victim_lender": self.lender.stats()} if self.lender is not None else {}),
        }

    def _event_counts(self) -> dict:
        """The save and load copiers' CUDA events (remote.CudaEvents) by flag set: created, reused, destroyed, free,
        waits and polls. While serving `created` stops growing and `destroyed` stays 0."""
        out: Dict[str, Dict[str, int]] = {}
        lender = getattr(self, "lender", None)  # a stand-in pool (the device guard's test) has none
        lender = (lender.copier,) if lender is not None else ()
        for copier in (self.save_copier, *self.load_copiers, *lender):
            stats = getattr(getattr(copier, "_events", None), "stats", None)
            if not callable(stats):
                continue  # a stand-in's events (the CPU tests' streams)
            row = dict(stats())
            flags = row.pop("flags", "?")
            mine = out.setdefault(flags, {})
            for k, v in row.items():
                mine[k] = mine.get(k, 0) + int(v)
        return out

    def cumem_serving(self) -> Optional[Dict[str, int]]:
        """This process's cuMem calls through its arenas since its pool started serving (arena.cumem_calls; the smoke
        wants none with TRTLLM_KV_POOL_IMPORT_AT_START); None before `start_ctx_pool` took the start's counts."""
        return cumem_since(getattr(self, "cumem_at_start", None))

    def _hook_done(self, name: str, started: float) -> None:
        """An executor-thread hook's time (`_hook`): into hook_ms; one over SLOW_HOOK_MS is counted and warned about."""
        ms = (time.perf_counter() - started) * 1e3
        self.hook_ms[name].add(ms)
        if ms > SLOW_HOOK_MS:
            self.counts["slow_hooks"] += 1
            _warn(
                self.counts["slow_hooks"],
                f"rank {self.rank}: {name} took {ms:.1f} ms on the executor thread",
            )

    def _maybe_report(self) -> None:
        """The stats line, every REPORT_INTERVAL_S: from each executor iteration (note_iteration) and each load."""
        now = self._clock()
        if now - self._reported >= REPORT_INTERVAL_S:
            self._reported = now
            _log("info", f"rank {self.rank}: {self.stats()}")

    def close(self) -> None:
        global _ACTIVE
        self.drain_saves(
            timeout_s=30.0
        )  # SAVE_ASYNC_ENV: the queued passes issue before the save thread stops
        with self._lock:
            self._closed = True
            self._lock.notify_all()
        with self._save_cv:
            self._save_cv.notify_all()
        with self._snap_cv:
            self._snap_cv.notify_all()
        for t in self._threads:
            t.join(timeout=5.0)
        if (
            self.timeline
        ):  # the lines the directory thread did not write, and those of requests still here
            with self._lock:
                left = [job["st"] for kind, _rid, job, _p in self._outbox if kind == "timeline"]
                for st in self._req.values():
                    if st.tl is not None and not st.tl.end:
                        st.tl.end = "open_at_close"
                        left.append(st)
            for st in left:
                self._write_timeline(st)
        if (
            not self._final_logged
        ):  # the last stats line, `final`: a run that did nothing says so too
            self._final_logged = True
            _log("info", f"rank {self.rank}: {dict(self.stats(), final=True)}")
        if _ACTIVE is self:
            _ACTIVE = None

    def register(self) -> "CtxPool":
        """Make this the process's pool (`active()`, what the coordinator's gate and hand-off use)."""
        global _ACTIVE
        _ACTIVE = self
        return self


# ---------------------------------------------------------------------------------------------------------------
# the send gate (coordinator.send_completed_context)


class SendGate:
    """Holds a finished context-only request at `send_completed_context` until its read-back verdict (spec 2.8): no
    first token and no hand-off before it. A request without a verdict is held (`hold(request)` takes it out of
    every executor path -- out of the batch, no response -- and returns what `unhold` needs to put it back) and
    offered again at every later round; an ok verdict puts it back and lets it through (unless `unhold` says False:
    the request was cancelled or failed while held, and its own path ends it); a bad one (after `lost` went
    out) leaves it held and hands it to `fail(request, reason)`, the coordinator's rank-synchronized error path, which
    fails it from there -- a held request is never put back into a finished state that a response pass would answer.

    `pool()`: the process's CtxPool or None (no pool yet: nothing was loaded, nothing to verify); `finished(req)`:
    the coordinator's "this request is sent now" condition; `rid_of(req)`: the pool's request id (the connector's);
    `key_of(req)`: the coordinator's (what `forget` is called with).

    `restart(request, reason)` (LANDED_AFTER_H2D_ENV, the executor's restart for a bad verdict): with the pool's
    `landed_after_h2d` a bad verdict does not fail the request -- it is let out of the gate (no longer held, its
    hold state left for the restart to replace) and runs again from its prompt without the pool's prefix; its
    grants' objects were given up already (`lost`). Without the switch, or without `restart`, it fails as before."""

    def __init__(
        self,
        pool: Callable[[], Optional[CtxPool]],
        *,
        finished: Callable[[Any], bool],
        hold: Callable[[Any], Any],
        unhold: Callable[[Any, Any], None],
        fail: Callable[[Any, str], None],
        rid_of: Callable[[Any], int] = lambda r: r.request_id,
        key_of: Optional[Callable[[Any], int]] = None,
        restart: Optional[Callable[[Any, str], None]] = None,
    ):
        self._pool = pool
        self._finished = finished
        self._hold, self._unhold, self._fail, self._restart = hold, unhold, fail, restart
        self._rid_of = rid_of
        self._key_of = key_of or rid_of
        self._held: "OrderedDict[int, Tuple[Any, Any]]" = (
            OrderedDict()
        )  # key -> (request, what unhold restores)
        self._failing: Set[int] = set()  # held, handed to `fail`, waiting for the error pass
        self.counts = {
            "held": 0,
            "released": 0,
            "failed": 0,
            "passed": 0,
            "rounds_held": 0,
            "stale": 0,
        }
        if restart is not None:
            self.counts["restarted"] = 0
        _GATES.add(self)

    def admit(self, requests: Sequence[Any]) -> List[Any]:
        """The requests to send now: held ones whose verdict came in ok, then `requests` minus those held now."""
        pool = self._pool()
        out: List[Any] = []
        if self._held:
            self.counts["rounds_held"] += 1
            for key, (req, state) in list(self._held.items()):
                if key in self._failing:
                    continue
                verdict = pool.verdict(self._rid_of(req)) if pool is not None else Verdict(True)
                if verdict is None:
                    continue
                if verdict.ok:
                    del self._held[key]
                    if self._unhold(req, state) is False:
                        self.counts["stale"] += (
                            1  # cancelled or failed while held: its own path ends it
                        )
                        continue
                    self.counts["released"] += 1
                    out.append(req)
                else:
                    self._failed(key, req, verdict)
        for req in requests:
            if pool is None or not self._finished(req):
                out.append(req)
                continue
            key = self._key_of(req)
            if key in self._held:
                continue
            verdict = pool.verdict(self._rid_of(req))
            if verdict is not None and verdict.ok:
                self.counts["passed"] += 1
                out.append(req)
                continue
            self._held[key] = (req, self._hold(req))
            if verdict is None:
                self.counts["held"] += 1
            else:
                self._failed(key, req, verdict)
        return out

    def _failed(self, key: int, req: Any, verdict: Verdict) -> None:
        pool = self._pool()
        if pool is not None and pool.landed_after_h2d:
            pool.take_bad_verdict(self._rid_of(req))  # this gate handles it, not take_bad_verdicts
            if self._restart is not None:
                self._held.pop(key, None)
                self.counts["restarted"] += 1
                pool.note_gate_restart()
                self._restart(req, verdict.reason)
                return
        self._failing.add(key)
        self.counts["failed"] += 1
        self._fail(req, verdict.reason)

    def held_rids(self) -> Set[int]:
        """The pool request ids this gate holds now."""
        return {int(self._rid_of(req)) for req, _state in list(self._held.values())}

    def forget(self, key: int) -> None:
        """The request was freed (cancelled, failed) while held."""
        self._held.pop(int(key), None)
        self._failing.discard(int(key))

    def holding(self) -> int:
        return len(self._held)


# ---------------------------------------------------------------------------------------------------------------
# production wiring (the worker calls this at layout registration; GPU and the real links)


def _driver_copy_h2d_self_test(engine, device_index: int) -> Optional[str]:
    """Pinned host pieces -> scattered device pieces through `engine` (the loads' direction), compared byte for byte
    on the rank's GPU; None = ok, else why."""
    import torch

    try:
        host = torch.empty(1 << 20, dtype=torch.uint8, pin_memory=prefer_pinned())
        host.copy_(torch.randint(0, 256, (1 << 20,), dtype=torch.uint8))
        dev = torch.zeros(1 << 20, dtype=torch.uint8, device=f"cuda:{device_index}")
        stream = torch.cuda.Stream(device=device_index)
        torch.cuda.synchronize(device_index)
        piece = 32 << 10
        # reversed: a real scatter
        order = np.arange(0, 1 << 20, piece, dtype=np.int64)[::-1].copy()
        engine.copy(
            int(dev.data_ptr()) + order,
            int(host.data_ptr()) + np.arange(len(order), dtype=np.int64) * piece,
            np.full(len(order), piece, dtype=np.int64),
            int(stream.cuda_stream),
        )
        stream.synchronize()
        if not torch.equal(dev.cpu(), host.view(-1, piece).flip(0).reshape(-1)):
            return "bytes differ after the copy"
        return None
    except Exception as exc:  # noqa: BLE001 - reported, the caller refuses to start
        return f"{type(exc).__name__}: {exc}"


def load_copy_engine(device_index: Optional[int], environ=os.environ):
    """The loader copiers' engine: gen_side.DriverBatchCopy with LOAD_DRIVER_COPY_ENV=1 (its host-to-device self-test
    passed on `device_index`; raises otherwise), else None (BatchCopier's default engine)."""
    raw = (environ.get(LOAD_DRIVER_COPY_ENV, "0") or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{LOAD_DRIVER_COPY_ENV} must be 0 or 1, got {raw!r}")
    if raw == "0":
        return None
    from .gen_side import DriverBatchCopy  # (gen_side imports this module: not at the top)

    engine = DriverBatchCopy()
    why = _driver_copy_h2d_self_test(engine, 0 if device_index is None else int(device_index))
    if why is not None:
        raise RuntimeError(
            f"{LOAD_DRIVER_COPY_ENV}=1: the driver batch copy failed its "
            f"host-to-device self-test: {why}"
        )
    return engine


def early_lookup_on(environ=os.environ) -> bool:
    """EARLY_LOOKUP_ENV: 0 (default) or 1."""
    raw = (environ.get(EARLY_LOOKUP_ENV, "0") or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{EARLY_LOOKUP_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


def load_plan_numpy_on(environ=os.environ) -> bool:
    """LOAD_PLAN_NUMPY_ENV: 0 (default) or 1."""
    raw = (environ.get(LOAD_PLAN_NUMPY_ENV, "0") or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{LOAD_PLAN_NUMPY_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


def save_async_on(environ=os.environ) -> bool:
    """SAVE_ASYNC_ENV: 0 (default) or 1."""
    raw = (environ.get(SAVE_ASYNC_ENV, "0") or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{SAVE_ASYNC_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


def save_copy_engine(device_index: Optional[int]):
    """SAVE_ASYNC_ENV's save copier engine: gen_side.DriverBatchCopy (the call without the GIL), its device-to-host
    self-test passed on `device_index` (raises otherwise)."""
    from .gen_side import DriverBatchCopy  # (gen_side imports this module: not at the top)

    engine = DriverBatchCopy()
    why = engine.self_test(0 if device_index is None else int(device_index))
    if why is not None:
        raise RuntimeError(
            f"{SAVE_ASYNC_ENV}=1: the driver batch copy failed its device-to-host self-test: {why}"
        )
    return engine


def _set_device(device_index: Optional[int]) -> None:
    """The planner thread's CUDA device (its copies' driver calls need the device's context current)."""
    import torch

    torch.cuda.set_device(0 if device_index is None else int(device_index))


def load_yield_s(environ=os.environ) -> float:
    """LOAD_YIELD_MS_ENV in seconds (0: off)."""
    raw = (environ.get(LOAD_YIELD_MS_ENV, "") or "").strip()
    try:
        ms = float(raw) if raw else 0.0
    except ValueError as exc:
        raise ValueError(
            f"{LOAD_YIELD_MS_ENV} must be a number of milliseconds, got {raw!r}"
        ) from exc
    if ms < 0:
        raise ValueError(f"{LOAD_YIELD_MS_ENV} must not be negative, got {raw!r}")
    return ms / 1e3


def start_ctx_pool(
    *,
    kv_layout,
    device_regions: Callable[[int, int], Sequence[Tuple[int, int]]],
    rank: int,
    device_index: Optional[int],
    load_streams: Sequence[Any],
    save_stream: Any,
    max_num_tokens: Optional[int] = None,
) -> CtxPool:
    """Attach to this machine's mover, check this rank's GPU against its machine's export (remote.check_slot: the
    pool does not start on a mismatch), map the arenas, say hello to the directory (once, with the layout), take this
    rank's ring and check area from its machine's export, and start the pool's threads. `load_streams` /
    `save_stream`: CUDA streams (torch) the worker created on this rank's device, one per loader thread and the
    copy-on-save one; `max_num_tokens`: the engine's tokens a pass at most (FA_AHEAD_ENV's default)."""
    import torch

    from .layout import from_kv_layout
    from .mover import MoverLink, layout_doc
    from .remote import (
        IMPORT_AT_START_ENV,
        IMPORT_WAIT_S,
        IMPORT_WAIT_S_ENV,
        BatchCopier,
        RemoteArenas,
    )

    s = pool_settings()
    if not s.on:
        raise RuntimeError("start_ctx_pool with TRTLLM_KV_POOL=off")
    pool_only = check_pool_only(
        "ctx", rank
    )  # pool-only: no Mooncake client made, no master address read; or raises
    if pool_only:
        _log("warning", pool_only)
    layout = from_kv_layout(kv_layout)
    tun = CtxTunables.from_env(
        fa_ahead_auto=fa_ahead_segments(max_num_tokens, int(layout.tokens_per_block))
    )
    socket_path = os.environ.get(MOVER_SOCKET_ENV, "").strip()
    if not socket_path:
        raise ValueError(f"the context side needs this machine's mover socket ({MOVER_SOCKET_ENV})")
    fingerprint = layout.fingerprint()
    mover = MoverLink(socket_path, fingerprint=fingerprint, rank=rank, role="ctx")
    machine = mover.machine
    slot = int(
        torch.cuda.current_device() if device_index is None else device_index
    )  # its device index: its slot
    slots = int(torch.cuda.device_count())
    numa = check_slot(
        mover.export, slot, slots
    )  # its GPU as its export numbers it, or the pool does not start
    local = mover.import_arena(device=device_index)
    at_start = int(
        _env_float(IMPORT_AT_START_ENV, 0)
    )  # the arenas imported at the start, none later (off: 0)
    arenas = RemoteArenas(
        machine, device=device_index, start=not at_start
    )  # with it: no import thread at all
    arenas.set_local(local)
    fabric = fabric_of(cuda_uuid(slot))  # its NVLink domain, or unknown
    directory = DirectoryLink.connect(
        s.directory,
        machine=machine,
        timeout_s=tun.request_timeout_s,
        fingerprint=fingerprint,
        layout=layout_doc(layout),
        numa=numa,
        rank=rank,
        name=f"ctx:{machine}:{rank}",
        **({"fabric": fabric} if fabric else {}),
    )
    export = directory.exports.get(machine)
    if not export:
        raise RuntimeError(
            f"the directory has no arena export of {machine}: its mover said hello without one"
        )
    check_slot(
        export, slot, slots
    )  # the export this rank's areas come from: one per GPU, on its GPU's node
    ring, check = rank_areas(export, slot)
    pad = rank_pad(export, slot)
    card_bps, machine_bps = source_bps()
    gen_read_bps = bps_from_env(GEN_READ_BPS_ENV, GEN_READ_BPS)
    limits = ReaderLimits(
        machine, gen_bps=gen_read_bps, card_bps=card_bps, machine_bps=machine_bps, share=1.0 / slots
    )
    yield_s = load_yield_s()
    load_copiers = [
        BatchCopier(
            int(st.cuda_stream),
            limits=limits,
            engine=load_copy_engine(device_index),
            yield_after_s=yield_s,
        )
        for st in load_streams
    ]
    save_async = save_async_on()
    save_copier = BatchCopier(
        int(save_stream.cuda_stream),
        max_inflight=64,
        engine=save_copy_engine(device_index) if save_async else None,
    )
    lender = (
        _make_lender(directory, layout, machine, rank, slot, slots, device_regions)
        if victim_lender.enabled()
        else None
    )
    pool = CtxPool(
        directory=directory,
        mover=mover,
        layout=layout,
        machine=machine,
        rank=rank,
        local_arena=local,
        arenas=arenas,
        device_regions=device_regions,
        load_copiers=load_copiers,
        save_copier=save_copier,
        ring=ring,
        check=check,
        mode=s.mode,
        readback=s.readback,
        tunables=tun,
        limits=limits,
        pad=pad,
        load_is_move=s.load_is_move,
        timeline=s.timeline,
        lender=lender,
        save_async=save_async,
        save_thread_init=(lambda: _set_device(device_index)) if save_async else None,
        plan_numpy=load_plan_numpy_on(),
    )
    if lender is not None:
        lender.host_spans = lambda runs: pool._spans(
            [Grains(machine, *(int(x) for x in r)) for r in runs]
        )
    if (
        pool.ctx_copy and lender is None
    ):  # with a lender its source is the copy's too (CtxPool.start_copy)
        pool.copy_source_factory = _copy_source_factory(
            machine, rank, slot, slots, pool._page_bytes[pool.fa_group]
        )
    if at_start:  # every arena this rank reads, mapped here, before it serves; the pool does not start otherwise
        try:
            summary = arenas.import_at_start(
                at_start,
                timeout_s=_env_float(IMPORT_WAIT_S_ENV, IMPORT_WAIT_S),
                slots=slots,
                local_segments=sum(len(rows) for rows in (mover.export.get("numa") or {}).values()),
            )
        except BaseException:
            pool.close()
            raise
        for key, cost in summary["per_arena"].items():
            _log(
                "info", f"rank {rank}: imported {json.dumps(dict(cost, arena=key), sort_keys=True)}"
            )
        line = {k: v for k, v in summary.items() if k != "per_arena"}
        _log(
            "info",
            f"rank {rank}: arenas_at_start {json.dumps(dict(line, machine=machine), sort_keys=True)}",
        )
    pool.cumem_at_start = (
        cumem_calls()
    )  # what it maps from now on is counted on its stats line (cumem_serving)
    _log(
        "info",
        f"rank {rank} (slot {slot}) on {machine}: mode {s.mode}, read-back {s.readback:g}, fingerprint "
        f"{fingerprint}, ring {pool.ring.free_grains()} grains / check {len(pool._check_rows)} slices, "
        f"{len(load_copiers)} loaders, load-is-move {'on' if pool.load_is_move else 'off'}, write-back "
        f"{os.environ.get(GEN_WRITEBACK_ENV, '').strip() or 'unset'} (directory: "
        f"{(getattr(directory, 'hello', None) or {}).get('gen_writeback', '?')}), no reuse "
        f"{'on' if os.environ.get(CTX_NO_REUSE_ENV, '').strip() == '1' else 'off'}, keep "
        f"{'on' if keep_on() else 'off'}, saves "
        f"{'asynchronous (' + SAVE_ASYNC_ENV + '=1)' if save_async else 'in the pass'}, load plans "
        f"{'numpy (' + LOAD_PLAN_NUMPY_ENV + '=1)' if pool.region_tables is not None else 'per page'}"
        + (
            " (inert: a read-back share below 1 moves nothing)"
            if pool.load_is_move and s.readback < 1.0
            else ""
        )
        + (f", request timelines on ({TIMELINE_ENV})" if pool.timeline else "")
        + (
            f", lends its free KV pages (victim pages, "
            f"{victim_lender.DEFAULTS['step_bytes'] >> 20} MiB a step at most by "
            "default)"
            if lender is not None
            else ""
        ),
    )
    _log(
        "info",
        f"rank {rank}: effective "
        + json.dumps(
            {
                "component": "ctx",
                "rank": int(rank),
                "writeback": os.environ.get(GEN_WRITEBACK_ENV, "").strip() or "d2h",
                "keep_on_gen": keep_on(),
                "pull_gibps_fixed": _float_env(PULL_GIBPS_FIXED_ENV) or None,
                "pool": os.environ.get("TRTLLM_KV_POOL", ""),
                "load_is_move": bool(pool.load_is_move),
                "load_liveness": bool(pool.load_liveness),
                "card_bps": card_bps,
                "machine_bps": machine_bps,
                "gen_read_bps": gen_read_bps,
                "reader_share": 1.0 / slots,
                "fa_ahead": tun.fa_ahead,
                "no_reuse": os.environ.get(CTX_NO_REUSE_ENV, "").strip() == "1",
                "readback": float(s.readback),
                "directory_writeback": (getattr(directory, "hello", None) or {}).get(
                    "gen_writeback"
                ),
            },
            sort_keys=True,
        ),
    )
    return pool.register()


def start_victim_lender(kv_cache_manager) -> None:
    """PyExecutor, once the KV cache layout is registered (the pool has started) and before serving: the victim
    lender's readers' source, made and registered now -- never while serving. Nothing without a lender."""
    pool = active()
    if pool is not None and pool.lender is not None:
        pool.lender.start(kv_cache_manager)


def start_ctx_copy(kv_cache_manager) -> None:
    """PyExecutor, after `start_victim_lender` and before serving (CTX_COPY_ENV): the readable copy's source made,
    registered and told the directory (CtxPool.start_copy). Nothing without the switch."""
    pool = active()
    if pool is not None and pool.ctx_copy:
        pool.start_copy(kv_cache_manager)


def _copy_source_factory(machine: str, rank: int, slot: int, slots: int, page_bytes: int):
    """CTX_COPY_ENV without a victim lender: what makes the copy's own source at CtxPool.start_copy -- a
    NixlGenSource over this rank's KV pool spans, the FA words as DRAM, registered on the calling thread (before
    serving), on the NIC's rails as the gen and lender sources."""
    from .gen_side import (
        GEN_SOURCE_DEVICES_ENV,
        GEN_SOURCE_GID_ENV,
        VF_RAILS,
        NixlGenSource,
        pool_spans,
    )

    def source(kv_cache_manager, *, regions, dram):
        return NixlGenSource(
            name=f"kvpool-copy-{machine}-{rank}",
            rank=rank,
            world=max(slots, rank + 1),
            spans=pool_spans(kv_cache_manager, slot),
            regions=regions,
            page_bytes=page_bytes,
            dram=dram,
            threads=False,
            net_devices=os.environ.get(GEN_SOURCE_DEVICES_ENV, "").strip() or VF_RAILS,
            gid_index=os.environ.get(GEN_SOURCE_GID_ENV, "").strip() or "3",
        )

    return source


def _make_lender(
    directory: DirectoryLink,
    layout: PoolLayout,
    machine: str,
    rank: int,
    slot: int,
    slots: int,
    device_regions: Callable[[int, int], Sequence[Tuple[int, int]]],
):
    """TRTLLM_KV_POOL_VICTIM=1: this rank's victim lender (victim_lender.py) -- its own copy stream and copier on this
    rank's GPU (never the compute stream, pooled events as every copier's), the readers' NIXL source made and
    registered by `start_victim_lender` before serving. Its `host_spans` is the pool's, set once the pool exists."""
    import torch

    from .gen_side import (
        GEN_SOURCE_DEVICES_ENV,
        GEN_SOURCE_GID_ENV,
        VF_RAILS,
        NixlGenSource,
        pool_spans,
    )
    from .remote import BatchCopier

    stream = torch.cuda.Stream(device=slot)
    gpp = {g.group_id: grains_for(g.page_bytes) for g in layout.groups}
    page_bytes = {g.group_id: int(g.page_bytes) for g in layout.groups}
    fa = int(layout.fa_groups[0])

    def source(
        kv_cache_manager, *, regions, dram
    ):  # at the pool's start (VictimLender.start): registered here
        return NixlGenSource(
            name=f"kvpool-lend-{machine}-{rank}",
            rank=rank,
            world=max(slots, rank + 1),
            spans=pool_spans(kv_cache_manager, slot),
            regions=regions,
            page_bytes=page_bytes[fa],
            dram=dram,
            threads=False,
            net_devices=os.environ.get(GEN_SOURCE_DEVICES_ENV, "").strip() or VF_RAILS,
            gid_index=os.environ.get(GEN_SOURCE_GID_ENV, "").strip() or "3",
        )

    def no_pool(runs):
        raise RuntimeError("the lender's host spans before its pool exists")

    opts = victim_lender.options_from_env()
    step_pages = int(opts.get("step_bytes", victim_lender.DEFAULTS["step_bytes"])) // min(
        page_bytes.values()
    )
    copier = BatchCopier(
        int(stream.cuda_stream), batch_pages=max(1024, step_pages + 1), max_inflight=64
    )

    def device_spans():  # the device arena of this rank, once it lends one (CtxPool.device_spans)
        pool = active()
        spans = getattr(pool, "device_spans", None) if pool is not None else None
        return spans() if callable(spans) else ()

    return victim_lender.VictimLender(
        send=lambda op, **fields: directory.send(op, **fields),
        rank=rank,
        groups=(fa, int(layout.window_groups[0])),
        grains_per_page=gpp,
        page_bytes=page_bytes,
        copier=copier,
        stream=int(stream.cuda_stream),
        host_spans=no_pool,
        slot_regions=device_regions,
        source=source,
        exclude=device_spans,
        **opts,
    )
