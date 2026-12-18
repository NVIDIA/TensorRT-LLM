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
"""The generation rank's side of the unified KV pool (TRTLLM_KV_POOL=unique|copy).

While a request decodes, its prompt's full-attention pages on this rank are the one copy the pool counts of the
blocks the directory made this rank's at the context rank's hand-off. Before the decode ends they are pre-copied by
the copy engine straight into the grains the directory names in this machine's own arena (`precopy_plan`; D2H over
C2C into the mover's cuMem arena, imported by POSIX FD); this machine's mover checks every page against its writer's
signature and the directory confirms (`landed`). Only then are those pages freed (I2, I4). No write crosses machines
(measured: a gen GPU writing over NVLink into another machine's memory costs +1.4 % of its step at 3 GiB/s and
+6.3 % at 6 GiB/s; other machines reading this machine's arena cost it <= +0.2 %): readers pull. A task that names
another machine is refused (`remote_task_refused`, failed and drained; its blocks are asked again, never dropped).

Which blocks are this rank's is the directory's decision:
`unique` (the default) is selective exclusivity by the threshold alone -- a chain whose private bytes
times its expected decode (max_new / tokens per step x the instance's step) reach the instance's threshold theta is
exclusive (the host copies go, the whole chain is this rank's to pre-copy, at the strict per-step quota and past the
decode's end if need be: no deadline, its unlanded blocks readable here meanwhile); a chain the bind predicts below
theta is written by its context rank (fa_write) and owes this rank nothing; a candidate that falls below theta at the
hand-off is inclusive and only its delta (the turn's new blocks) is this rank's. `copy` makes every chain inclusive
(the context rank writes the new blocks). Both modes run this side, the same way: the plans say which blocks to copy,
the hold lists which to keep. The new end's window snapshot is always the context rank's write at bind (`bind.write`,
`win_landed`). Every task this rank ever had for a request ends in exactly one `landed` or drained report: retired
by a refusal or a give-up while its copies ran, owed until they ran; left unretired when the request goes; or
retired by a `gone` (something else killed the request after its hand-off) -- drained once no copy of it is in
flight. This rank's hello names its GPU's NUMA node (`gen_hello`): its pre-copies land in that node's arena, on its
own socket.

What runs where (a design rule from earlier measurements, whose gen step p99 was +7.9-9.3 %
with 82 % of the slow steps host-bound: the engine process does O(1) Python per decode step -- no hashing, no
scanning, no per-chain planning loop, at most one driver batch copy call):
- the executor thread
  - `on_received` (py_executor, right after `try_finish_gen_receive`): the request's prompt full blocks
    (`py_prompt_len // tokens_per_block`) and their page slots in this rank's own page table, one numpy slice
    (gen_relay.GenRelay._fa_pages); queued for the pool thread;
  - `release_ready` (once per iteration, `_gen_relay_release`): the step's tick; hands at most one step's quota of
    due copies to the copy thread (a few heap pops); returns the requests whose holds ended (with RELEASE_BUDGET_ENV
    at most a step's close budget of them; `note_close_work` hears how long their termination took); the free-path
    audit once a second; in pull_lazy the room's sample, at most every ROOM_GAP_S (one native call);
  - `take` (first in `_terminate_request`, as `relay.take`): a request ends. Every block the pool needs from it
    landed: its pages are freed as usual (False). Otherwise it is held (True) and `release_ready` returns it once
    every such block landed -- only `landed` ends a hold, never a timer, never an admission;
  - `report_deficit` (`_GenInitHeadroom.refusal`), `holds_pages` (the scheduler's page holder), `stall_summary`;
    `update_batch` (`_process_previous_batch`, before every update_resources: O(1) unless pages of a held request went
    back);
- the pool thread ("kvpool-gen"): every directory request and message, the pre-copy schedule, the copy arrays.
- the data path's copy thread ("kvpool-gen-copy", `D2HPush`): one `BatchCopier.submit` per step's batch (one
  driver batch call, the copy arrays handed over as numpy, `DriverBatchCopy.takes_arrays`), then waits for the
  batch's event; `copied` goes out only after it (`then=`).
- the directory client's receiver thread: `landed` (a short update under the pool's lock).
No GPU kernel runs for the pool on this rank (I9) and no byte is copied by a CPU: the copies are copy-engine D2H into
the arena grains, no staging ring.

The pre-copy schedule:
a request is predicted to finish after max_new_tokens over the measured tokens per step, times the measured step
time (max_new_tokens is the longest its decode can run: the prediction is exact only for a request that runs to it);
its pre-copy starts at that finish less its bytes over the quota less TRTLLM_KV_POOL_PRECOPY_LEAD_S. Phase 1
re-sorted every live chain on every pass; here each request is checked when its start is near, else again halfway
there with the rate measured by then (a few checks per request, none per step). A decode too short for its bytes
(`short_decode`) starts at once and is counted (whether such a chain is exclusive at all is
the directory's theta). A request has at most one `precopy_plan` ask due, the earliest one asked for: its end, the
gen_end answer, a re-plan or a check that comes due later fold into it (`plan_asks_folded`), so it never runs two
chains of asks. Copies go earliest predicted finish first; ended requests' tails before them (oldest end first;
after a refused admission, earliest landing first).

The per-step quota (I9) is the directory's, one value per instance epoch: `precopy_plan` answers
carry `quota_bytes` / `quota_epoch` (the instance's budget x the shortest step its ranks reported, in 4 MiB units);
this rank keeps the highest epoch it was answered, ignores older or equal ones (answers to different requests can
come in any order) and 0 / 0, and applies a new one at its next `release_ready`, never within a step. Before the first
it uses TRTLLM_KV_POOL_PRECOPY_GIBPS x TRTLLM_KV_POOL_PRECOPY_STEP_MS, the same on every rank. It never derives the
quota from what it measures, holds, owes or is refused: its measured step and tokens per step go to the directory
with every `precopy_plan` (`step_s`, `tok_per_step`) and time its own schedule only. A step hands no batch while the
previous one has not run.

Quiet windows (the budget's baseline; measured: D2H into the own arena costs +0.76 % of the step at 4 GiB/s): an
epoch's answer also carries `quiet` [period_s, quiet_s, t0], and at every tick where (time.time() - t0) mod period_s
< quiet_s the step quota is 0 -- on every rank of the instance at once, by the wall clock, whatever is queued or held
(a refused admission waits out the quiet part too, at most quiet_s). Each step's measured time goes into its window
(int((time.time() - t0) / period_s), as of the tick that started the step), split by whether that step was quiet; a
window is complete when the next one's first step was measured, and the completed windows go with the next
`precopy_plan` as `step_windows` [[window, active_median_s, active_n, quiet_median_s, quiet_n], ...] (the directory
takes the tax as active over quiet medians and adapts the budget, 2.5 GiB/s per GPU to start), with `pooled`
{quiet_p99_s, active_p99_s, quiet_n, active_n, windows}: the p99s over the steps of the last POOLED_WINDOWS completed
windows (one window has about 55 quiet steps: its own p99 would be noise; the directory caps the p99 tax).

The per-step log (TRTLLM_KV_POOL_GEN_STEP_LOG, gates only, off unless set: a path, {instance} / {rank} filled in, a
file per rank, never the main log): one TSV line per step that handed pre-copy work -- the executor's iteration, the
wall time, the bytes and slices handed, the largest slice's bytes, the quiet flag, this rank's D2H rate over the last
1 s and 10 s, and that iteration's host and device step times as the executor measured them (host one iteration
later, device two: its ping-pong events) -- so a readout can regress the step-time tail on burst size and on rate.
Written in blocks at most once a second, at most STEP_LOG_MAX_LINES lines a file.

The free-path audit (I4): finished, cancelled and errored requests go through the hold
(their prompt KV arrived whole and decode never writes the prompt's full pages; the landing check guards it); a
request whose KV did not arrive whole (transfer timeout, incomplete) is not pre-copied and reports `lost`; one whose
KV cache was freed or replaced without passing `take` (scheduler preemption, a direct free_resources) is found by
the audit within a second, reports `lost` and counts `freed_untaken`; dummies (attention-DP and CUDA-graph padding,
the pad reserve) are never registered; speculative rollback only touches pages past the prompt's full blocks;
shutdown reports what did not land as `lost`.

Partial release (the C++ `KvCache.release_block_pages(layer_group_id, begin, end) -> pages`;
detected per cache with hasattr -- without it a held request keeps all of its pages
until its last block landed): while a request is held after its decode ended, the full-attention pages of its blocks
the pool no longer needs -- landed, given up, or never this rank's (inclusive) -- are released as they come, one call
per contiguous range on the executor thread, at most MAX_RELEASES calls a step, never while a batch reading the
request's pages is in flight; only the not-landed blocks and the window groups stay held (the binding refuses window
groups). Never before the decode ended or after the request's close: after the first call a cache may only be closed
(never resumed, suspended or grown) -- so never before its last resize either: the overlap executor ends a request
inside `_process_previous_batch`, before that batch's update_resources resizes it (finished requests too), and the
batch launched meanwhile may hold it once more; every release of a held request waits until no launched,
unprocessed batch holds it and at least RELEASE_AFTER_TICKS of the pool's ticks after its `take` (once: a
window release at `take` killed every executor), and py_executor hands update_resources the pool's `update_batch`,
which leaves out (counted) a request some of whose pages went back -- KVCacheManagerV2 itself is not changed. The
binding takes the manager's exclusive lock and releases the GIL.

The close budget (RELEASE_BUDGET_ENV; off unless set). A released request's KVCacheManagerV2 close
costs this rank's executor thread ~0.65 us a block at the start of a run and ~0.85 at its plateau (3.5 ms for 4,100
blocks, 8-20 ms at 10-23k), at the iteration's end: under DEP16 lockstep one rank's burst of them -- many pulls
landing together, a watermark crossing's pulls of many keepers, M4 moves of keepers -- stalls all 16 ranks. With a
budget, `release_ready` hands back the requests whose holds ended, whatever ended them, oldest first while their
predicted close (the cache's blocks x this rank's close time a block: the median of its measured steps, never under
CLOSE_S_PER_BLOCK, the plateau) fits the step's budget with what the step's other release work took, at least one a
step; partial releases stop at the budget too (a range is cut to what the budget still covers, at least
PARTIAL_MIN_BLOCKS blocks; at least one call a step), and so do post-hold releases (a held request's window pages
and IndexMapper slot; at least one a step).
What waits stays held -- its pages count as coming back -- and goes at a later step, counted
(release_budget_deferred: request-steps; _requests, _steps; release_budget_partial_cut / _deferred;
release_budget_post_hold_deferred). Budget on or off, the partial and post-hold release calls are timed and the
executor times how long terminating what was handed back took (`note_close_work`): the stats line's `release_close`
has every step's release work (its closes, partial and post-hold releases) as a histogram of 0.1 ms bins with its
p50 / p99 / most -- steps without any included --, the blocks closed (in all, the most a step), the most deferred a
step, the closing steps' most / mean ms, and each inline step's close time a block goes into the prediction (the
median of the last CLOSE_SAMPLES steps; TRTLLM_KV_DEFER_CLOSE moves closes past the next launch: not measured). One
request above the budget still closes in its step (release_close_over_budget). The admission side: a
deferred request's blocks all landed or were given up (`_ready` holds releasable requests only), so the directory
holds none of them, but its pages are not free to an admission until its close. So a generation-init admission
refused this step takes, past the budget, the deferred pages of its short pool group it needs
(release_budget_admission_override), and while the recent refused need (free + missing, halved every
NEED_HALF_LIFE_S) is not free a deferral yields to it as well (release_budget_need_override). Counted:
admission_deferred_first (a refusal the pages deferred at the time would have covered: the one step a reactive
override cannot save), admission_deferred_steps (a refusal whose pages were still deferred after its own step: 0 with
the override) and the deferred pages now and at most a step. pull_lazy's room reports count the pages of requests whose
holds ended as free soon, never as held finished chains the watermark would pull for.

Reads from this rank's HBM (in one run the inter-turn gap p50 was 2.5 s and
17.5 % of the pre-copied bytes had not landed at decode end, so next turns recomputed KV that was intact here). A
chain on this rank and not landed is a readable location: the first `gen_end` (at `take`) carries the unit's
`generation` (its pages are immutable from then on) and `pages` {group: [page index of block k, ...]}, this rank's
KV cache page of every prompt block it still holds (-1: landed or never this rank's, not readable here). A reader's
gen source lands them in its own host landing pad and its mover checks them against the writer signatures before
use; this rank runs nothing for it. Its pages stay until the directory's `landed` ok, which comes only once the
blocks landed and no reader holds them; a partial release takes only blocks the directory released that way. The
pre-copy has no decode-end deadline: past the decode's end it goes on at the strict per-step quota (decode-finished
chains first, oldest end first, then the live ones by when they are due), never more than quota_bytes a step
(checked: quota_exceeded), never a burst, nothing dropped; refused admissions while holding are counted.

Write-back by lazy pull (TRTLLM_KV_POOL_GEN_WRITEBACK=pull_lazy;
d2h stays the default). As in pull (M1b) the movers pull this rank's blocks from its HBM through its gen
source and it pre-copies none of them while they can; but a finished chain stays here, held and readable, as the
pool's one copy until this rank needs the room. It says when in `room` reports (protocol.FIELDS room; `Room`):
per GPU pool group -- the full-attention one and the window one that binds most -- its pages, the
free ones, the need (the free pages a refused admission needed in all: the largest since the last report in full, else
halved every 10 s) and what its held finished requests keep; while a group is below its need the directory pulls this
rank's oldest held finished chains whole. Both groups: a held finished request keeps its window pages until it is
released whole, so on Muse Spark (2,611 window pages a rank, 68 a request) the window group binds first. The need
comes from the V2 scheduler, the gen-init headroom gate's refusals and (pull_lazy only) an allocation that failed
(`_kv_pool_gen_short`: the gate admits when no live request holds KV). Such an admission waits, as it does whenever
pages are not free: nothing is dropped, and no path frees a held page without a `landed` row (a pull that landed and
that no reader holds, or the chain given up) or a `gone`. The steps it waited while the held finished requests' pages
would have covered it are counted (lazy_admission_held_steps; per streak lazy_admission_waits and the seconds,
lazy_admission_wait_s); the hold alarm is such a wait past TRTLLM_KV_POOL_GEN_HOLD_ALARM_S, and until it rings every
held request counts as pages coming back (`holds_pages`). A held request gives its IndexMapper slot back once its
last resize is past (RELEASE_AFTER_TICKS ticks after its `take`; KVCacheManagerV2.release_index_slot, counted
held_index_slots_released) -- every one due at that step, however many: outside MAX_RELEASES and the close budget,
which pace only the window releases -- it is never scheduled again, and its readers
-- gen_reads, pulls -- take the pages its first gen_end named, not that row of the batched page table, so many held
chains do not fill the mapper (2 x max_num_sequences rows in disaggregated serving). With
TRTLLM_KV_POOL_GEN_RELEASE_WINDOW=1 (off by default) its window layer groups' pages --
the layout's window groups, target and drafter, never a full-attention group's -- go back too, its commits stopped
first, through a release_block_pages that takes window groups: they are never the pool's, the next turn's window is
the context rank's bind write. The first refusal turns it off for the process. A separate draft KV cache manager is
not supported (a held request is held in the target manager only: its draft cache would keep its pages and its slot
unaccounted while it is held): the pool refuses to start with one (`lazy_refusal`); Muse Spark's drafter layers are
in the target's manager. The stats line's lazy block has `util_pct`: each GPU pool group's used share over the room
samples (p50, p99, histogram). A task-0 `landed` row may carry why the blocks go (the directory's: a pull landed, a
next turn's load took them along -- gen moves, M4 --, or the pool gave them up): counted released_blocks_<cause>,
`released_blocks_by_cause` on the stats line.

Two seams keep how bytes move apart from the schedule, the quota, the holds and the landings:
- the push (`D2HPush`, the only one written): `prepare` a planned task, `submit` a step's pieces, `report` what is in
  place, `pump`, `close`, and the pool's callbacks when a batch ran, failed or was never issued;
- the gen source (`NixlGenSource`, the hello's `gen_source`): what other machines need to read this rank's KV pool.
  The NIC first: a NIXL agent of this process's own -- the cache
  transceiver's runs UCX without rc, so a NIC has nothing to read through -- made at start-up with UCX rc on the
  machine's VF rails only (UCX_TLS / UCX_IB_GID_INDEX / UCX_NET_DEVICES set for its creation alone, the server's
  values put back), the KV pool's spans (`impl.pool_group_descs`) registered as VRAM on its own thread, and its
  description published with the span map (the full-attention regions' base / stride / size: page p of region r at
  base + stride x p) so a reader turns (group, pages) into (address, length). A fabric copy-engine source (NVLink)
  would sit behind the same seam; it is not written (its cost on the generation GPU is unmeasured, and its reads would
  cross the all-to-all links). The registration has a hard deadline (TRTLLM_KV_POOL_GEN_SOURCE_WAIT_S) and fails
  loudly -- an error line, `gen_source_failed`, and this rank's pages are not readable -- and its time goes in the
  hello and the stats line.
  The pool's pieces and the two registrations of them (the cache transceiver's, this agent's memory regions): a KV
  cache manager v2 pool is one VA reservation whose physical pieces (cuMem chunks, e.g. 512 MiB) are mapped
  when the manager is built and unmapped when it is destroyed; nothing in between re-maps them except
  `KvCacheManager.adjust()` (pool ratios, with every cache suspended: it shrinks / extends pools at their ends and
  defragments pages), which PyExecutor calls only with kv_cache_config.enable_kv_pool_rebalance (default off), and
  the C++-only `KvCacheManager.resize(level, quota)` (not bound to Python). So the pieces are pinned for the pool's
  life (rule a): the NIC source is refused when enable_kv_pool_rebalance is on, and the pool's piece map is compared
  with the registered one every second (the audit) -- a change makes this rank's pages unreadable at once
  (`gen_source_remapped`, an error line; strict raises), and gen_ends name nothing readable from then on.

The directory protocol this side relies on is `GenDirectory`'s doc. CUDA is touched only by `create_for_executor`
and `DriverBatchCopy`.
"""

import dataclasses
import heapq
import importlib
import itertools
import json
import math
import os
import queue
import re
import sys
import threading
import time
from collections import OrderedDict, deque
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import check_pool_only, note_d2h, prefer_pinned
from . import settings as pool_settings
from .arena import ArenaError, cumem_calls, cumem_since
from .ctx_side import MOVER_SOCKET_ENV, REQUEST_TIMEOUT_S_ENV
from .keep_check import CHECKED_CPP, KEEP_ENV, keep_on
from .keep_check import check as check_keep_semantics
from .layout import PoolLayout
from .protocol import GRAIN_BYTES, Grains, grains_for
from .remote import (
    MIN_BATCH_PAGES,
    BatchCopier,
    NotReady,
    check_slot,
    cuda_uuid,
    fabric_of,
    slot_numa,
)

__all__ = [
    "CopyTemplate",
    "DecodeModel",
    "DriverBatchCopy",
    "GenDirectory",
    "GenPool",
    "GenTunables",
    "PoolGroups",
    "Room",
    "active",
    "create_for_executor",
    "fit_eta_s",
    "fit_need_on",
    "free_reason",
    "idle_reserve",
    "is_dummy",
    "lazy_refusal",
    "keep_budget_on",
    "keep_flow_on",
    "keep_pad_release_on",
    "lost_ack_on",
    "pool_groups",
    "pool_rid",
    "precopy_start",
    "release_budget_s",
    "short_decode",
    "step_pages",
    "writeback_mode",
]

#: Tunables, read once per process and only with the pool on (none of them is a switch).
STEP_MS_ENV = (
    "TRTLLM_KV_POOL_PRECOPY_STEP_MS"  # the nominal decode step of the per-step quota (50 ms)
)
#: The attention-DP router's switch counting this rank's held pages (scheduler/adp_router.ROUTE_HELD_POOL_ENV; read
#: here only for the startup line).
ROUTE_HELD_POOL_ENV = "TLLM_ADP_ROUTE_HELD_POOL"
#: The directory's fixed pull rate P (GiB/s per generation GPU; read here only for the startup line's effective JSON).
PULL_GIBPS_FIXED_ENV = "TRTLLM_KV_POOL_PULL_GIBPS_FIXED"
HOLD_ALARM_S_ENV = (
    "TRTLLM_KV_POOL_GEN_HOLD_ALARM_S"  # a hold this old is an alarm (60 s); it is never released
)
RELAY_ENV = "TRTLLM_MOONCAKE_STORE_GEN_RELAY"
#: Gates only (off unless set; read in every PyExecutor, the pool on or off): this rank's pool layout document goes
#: into this file ({role} and {rank} filled in) when the executor starts -- movers can be started from such a
#: document (a mover refuses an attach whose fingerprint is not its own).
LAYOUT_OUT_ENV = "TRTLLM_KV_POOL_LAYOUT_OUT"
AUDIT_PERIOD_S = 1.0
REPORT_INTERVAL_S = 60.0
MAX_PIECES = 8  # task slices one step's batch is cut from: bounded executor work per step
MAX_STALE_POPS = 64  # outdated heap entries dropped per step at most
RECHECK_S = 0.25  # a live request's pre-copy start is re-checked at least this far apart
MAX_WINDOWS = 64  # completed step windows kept for the next `precopy_plan` at most (the directory uses the last 10)
MAX_RELEASES = 8  # release_block_pages calls one step makes at most (one per landed range)
#: A held request's pages and slot go back (partial releases, its window pages, its IndexMapper slot) at the earliest
#: this many of the pool's ticks (executor iterations) after its `take`. The overlap executor ends a request inside
#: `_process_previous_batch`, BEFORE that batch's update_resources resizes its cache (KVCacheManagerV2 resizes
#: finished generation requests too), and the batch launched meanwhile may hold it as well: one more update_resources
#: the next iteration. release_block_pages leaves a cache that may only be closed -- a resize after it raises
#: (once: every generation rank's executor died) -- and a detached slot has no row for those resizes. So a
#: release waits until the request is in no batch the executor launched and has not processed yet (`in_flight`), and
#: at least this many ticks; the guard behind it is `update_batch` (py_executor hands update_resources a batch without
#: a request whose pages this pool gave back, counted): never a crash, and no change to KVCacheManagerV2.
RELEASE_AFTER_TICKS = 3
#: The copy path's breaker. A failed batch's request is planned again after a back-off (retry_s,
#: doubling to retry_max_s), never at once; after this many failed batches in a row -- or one failure that says the
#: CUDA context of the copy thread cannot copy (`fatal_copy_error`) -- the path is broken for good: no batch is issued
#: again, every request this rank pre-copies is given up (`lost`: the directory voids its unit, the rank frees its
#: pages) and none is held from then on. Counted: issue_failed, issue_failed_fatal, issue_failed_undrained,
#: copy_path_broken (on the stats line), not_pooled_copy_path_broken.
ISSUE_FAIL_MAX = 3
#: Driver errors after which the copy thread's context cannot be trusted again: out of memory (no context or event for
#: it), an invalid or destroyed context, an illegal address, a launch failure, unknown.
FATAL_DRIVER_CODES = frozenset((2, 201, 700, 709, 719, 999))
POOLED_WINDOWS = 10  # completed step windows whose steps the pooled p99s cover
#: At most this many copies in one step's driver batch call (measured: ~5k copies a step cost +0.08 % with the GIL
#: released in the call, ~20k +1.0 %): a step whose quota would need more takes fewer pages, the rest waits.
MAX_STEP_COPIES = 4096
STEP_LOG_ENV = "TRTLLM_KV_POOL_GEN_STEP_LOG"
STEP_LOG_MAX_LINES = 2_000_000
#: The gen source (see the module doc): nixl (the default in unique mode) | none (the default in copy mode, where this
#: rank owns nothing). The NIC settings of its agent alone, and how long the hello waits for its registration.
GEN_SOURCE_ENV = "TRTLLM_KV_POOL_GEN_SOURCE"
GEN_SOURCE_DEVICES_ENV = "TRTLLM_KV_POOL_GEN_SOURCE_UCX_NET_DEVICES"
#: 0: the gen source's agent makes no NIXL progress thread (default 1: it does, as before). The source is the passive
#: side of the movers' one-sided READs: nothing to progress. With it on, every gen rank process had a third
#: thread busy at ~1 core on the engine cores; with it off the source's
#: process used 0.00 cores idle and 0.01 read, the reads byte-exact and no slower.
GEN_SOURCE_PROG_THREAD_ENV = "TRTLLM_KV_POOL_GEN_SOURCE_PROG_THREAD"
GEN_SOURCE_GID_ENV = "TRTLLM_KV_POOL_GEN_SOURCE_GID_INDEX"
GEN_SOURCE_WAIT_ENV = "TRTLLM_KV_POOL_GEN_SOURCE_WAIT_S"
GEN_SOURCE_WAIT_S = 300.0
VF_RAILS = "rdma_vf_rail0:1,rdma_vf_rail1:1,rdma_vf_rail2:1,rdma_vf_rail3:1"
#: How this rank's blocks get to the host (the directory's `gen_writeback`, read once at the start; the same env on
#: every machine, mover.GEN_WRITEBACK_ENV): d2h (the default: this rank pre-copies them), pull (M1b: the movers pull
#: them from its HBM), pull_lazy (pull, but a finished chain stays here as the one copy until this rank needs the room:
#: its `room` reports say when; see the module doc).
WRITEBACK_ENV = "TRTLLM_KV_POOL_GEN_WRITEBACK"
WRITEBACKS = ("d2h", "pull", "pull_lazy")
#: The write-backs that hold a finished request for its pull: its IndexMapper slot goes back at its hold
#: (and, with RELEASE_WINDOW_ENV, its window pages); the executor frees every other resource of it then too
#: (py_executor._free_held_request_extras). Only the full-attention pages the directory's hold list names stay.
HOLDING_WRITEBACKS = ("pull", "pull_lazy")
#: pull and pull_lazy, on unless 0: when a finished
#: request is held, its window layer groups' pages go back through release_block_pages -- they are never the pool's (a
#: pull lands only the prompt chain's full-attention blocks; the next turn's window is the context rank's bind write,
#: and this client never reuses a decode tail) -- while its full-attention pages stay held. d2h never releases them.
#: Needs a KV cache whose release_block_pages takes window groups; the first refusal turns it off for the process
#: (counted, logged once).
RELEASE_WINDOW_ENV = "TRTLLM_KV_POOL_GEN_RELEASE_WINDOW"
#: The close budget (see the module doc): the executor thread's ms a step for terminating requests
#: whose holds ended (their KVCacheManagerV2 closes) and for partial releases. Off unless set (0: every such request
#: goes in its step, as before).
RELEASE_BUDGET_ENV = "TRTLLM_KV_POOL_GEN_RELEASE_BUDGET_MS"
#: pull_lazy only, off unless 1: a request fit-aware late binding (TLLM_ADP_GEN_FIT_BIND) leaves
#: unbound -- it fits on no rank -- never reaches the gen-init gate, so it reports no need, and pull_lazy's watermark
#: (10 % free) never pulls the keepers it waits behind. With this, the rank GenFitRound.reserve's rule picks runs its
#: gate's refusal for the oldest unbound request each round (py_executor `_kv_pool_fit_need`): its missing pages go to
#: `report_deficit` as a refused admission's (counted fit_need_reports).
FIT_NEED_ENV = "TRTLLM_KV_POOL_GEN_FIT_NEED"
#: Off unless 1: a request this rank gives up -- `lost`: refused at its receipt (the copy path broken,
#: no pages), given up live or held at the copy path's break (unless break-kept), or at its take -- keeps its pages
#: until the directory answered that `lost` (asked as a request: answered ok once the directory gave the request up;
#: `unknown` -- no answer, the link broke -- is never that answer), or LOST_HOLD_S_ENV passed (counted
#: gen_lost_held_timeout). Freed before, a page the directory still counts as this rank's may be another request's by
#: the time it orders a pull, a gen move or a gen read of it.
LOST_ACK_ENV = "TRTLLM_KV_POOL_GEN_LOST_ACK"
#: KEEP_ENV (keep_check's TRTLLM_KV_POOL_KEEP_ON_GEN), off unless 1 (the directory's
#: keep_on_gen, the same switch): pull / pull_lazy keep
#: finished chains on this rank until the directory's release rows (task-0 [rid, first block, count]: pull, lost, moved
#: -- the cause does not matter here) say the pool no longer needs them, and then every due row goes at the next step
#: boundary, on the executor thread (KV2's one exclusive API lock): a chain whose full-attention blocks all have rows is
#: handed back whole (one close), else each contiguous range with rows goes through release_block_pages, the chain
#: closed once its last row came -- outside MAX_RELEASES and the close budget, which keep pacing the window releases.
#: The stats line's keep_release says, a step, the chains closed, the ranges released, their ms (p50 / p99) and how
#: many steps a row waited, and whether an admission waited on pages a release left undone.
KEEP_SAMPLES = 4096
#: KEEP_ENV with pull_lazy: the keep's flow balance (the directory's keep_flow), on unless
#: KEEP_FLOW_ENV is 0. Each `room` report carries admit_bps -- D, the full-attention bytes this rank's admissions took
#: a second (each request's prompt full blocks as `on_received` registers them: this rank's own, never a share of
#: the instance's), an EWMA of KEEP_FLOW_TAU_S_ENV (KEEP_FLOW_TAU_S, the directory's measured egress uses the same)
#: over the room samples' intervals -- and grow_bps: its live decodes (registered, not held) x the decode model's
#: tokens a second x the FA bytes of a token. The directory keeps H seconds of both free on this rank and pauses its
#: keep while D > rho x E; its precopy_plan answers say E and the pause (`keep_flow`), shown on the stats lines.
KEEP_FLOW_ENV = "TRTLLM_KV_POOL_KEEP_FLOW"
#: KEEP_ENV with pull_lazy: the pad dummy's backstop (once: 25,273 "Cannot allocate ADP pad dummy"
#: while kept chains filled the ranks), on unless KEEP_PAD_RELEASE_ENV is 0 (the directory reads it too). A room sample
#: of a rank with no live request (registered, not held) and held finished chains, where some pool group has fewer
#: free pages (and pages back soon) than the pad dummy's (`idle_reserve`), notes the dummy's pages as that group's
#: need (Room.need, as a refused admission's) and its report says pad_short: the directory releases the rank's oldest
#: kept chain by the pool's LRU at once (counted pad_short_samples, pad_short_reports here).
KEEP_PAD_RELEASE_ENV = "TRTLLM_KV_POOL_KEEP_PAD_RELEASE"
KEEP_FLOW_TAU_S_ENV = "TRTLLM_KV_POOL_KEEP_FLOW_TAU_S"
#: The directory's dirty-byte budget (its keep_budget, the same switch), off unless 1: in pull
#: mode too this rank sends `room` reports (pull_lazy always does), and every one is answered `room_eta` -- this
#: rank's pulls in flight and when each is expected to land. `fit_reclaim_pages(horizon_s)` reads what comes back by
#: then -- the pages of requests whose holds ended, still to close, and of the pulls expected to land within the
#: horizon (each lands, then its rows release it) -- for py_executor's fit check; FIT_NEED_ENV works in pull mode too.
KEEP_BUDGET_ENV = "TRTLLM_KV_POOL_KEEP_BUDGET"
#: ... and the horizon its fit check counts pages coming back within (`fit_eta_s`): a request bound to a rank waits at
#: most about this long there for pages the rank's pulls and closes give back
FIT_ETA_S_ENV = "TRTLLM_KV_POOL_FIT_ETA_S"
FIT_ETA_S = 1.0
KEEP_FLOW_TAU_S = 45.0
LOST_HOLD_S_ENV = "TRTLLM_KV_POOL_GEN_LOST_HOLD_S"  # (5 s) the longest such a request's pages wait for that answer
#: A close's time a block the budget predicts with at least: the measured plateau on gen (one run,
#: ~0.65 us a block at the start, ~0.85 after 20-30 min; 3.5 ms for a 4,100-block request). A rank's
#: cheaper early closes do not loosen the budget; its measured median above it tightens it.
CLOSE_S_PER_BLOCK = 0.85e-6
CLOSE_SAMPLES = 16  # the measured steps whose median close time a block the budget predicts with (above the floor)
#: The per-step release work histogram: bin 0 the steps without any, bin k in 1..STEP_MS_BINS - 1 [(k - 1) / 10,
#: k / 10) ms, bin STEP_MS_BINS the steps of 25.5 ms or more.
STEP_MS_BINS = 256
#: The cause a task-0 `landed` row may carry (its 6th element, the directory's): a pull of the blocks landed, a next
#: turn's load took them along (gen moves, M4), or the pool gave them up -- counted released_blocks_<cause>.
RELEASE_CAUSES = {"pull": "pull", "moved": "moved", "lost": "lost"}
#: With the close budget, a partial release call takes what the step's budget still covers of its range, at least this
#: many blocks (or the whole range): a range the budget does not cover is cut, the rest goes at the next steps.
PARTIAL_MIN_BLOCKS = 64
#: The release lag's readout (always on, readout only): a held request's page is freeable once the
#: pool has it elsewhere -- its landing (an ok `landed` row, or a task-0 one whose cause is pull) or its move (cause
#: moved) -- and not before the request's take; from then to its release (a partial release while held, or the
#: request's own) it is held twice. landed_release_ms {landed, moved}: page-weighted, in LAG_BINS bins (0: under
#: 1 ms; k: up to 2^k ms), p50 / p99 their bins' upper edges; landed_unreleased_pages: such pages held now, and over
#: the last UNRELEASED_SAMPLES iterations (p50, p99, max).
LAG_BINS = 20
LAG_KINDS = ("landed", "moved")
UNRELEASED_SAMPLES = 4096
#: Tests only (GenPool's `ablate`): the close budget's admission side switched off -- admission_override_off: a
#: deferral never yields to a refused admission or to the recent need; room_deferred_held: the room reports count the
#: requests whose holds ended and whose closes wait as held finished chains, their pages as not free;
#: gen_break_frees_named: the copy-path breaker frees a held request's pages at once though its first gen_end named
#: them readable (a gen read may still read them); gen_lost_frees_before_ack: with LOST_ACK_ENV, a request given up is
#: freed as before, without waiting for the directory's answer to its `lost` (still asked).
GEN_ABLATIONS = (
    "admission_override_off",
    "room_deferred_held",
    "gen_break_frees_named",
    "gen_lost_frees_before_ack",
)
#: The idle reserve's readout (pull and pull_lazy, readout only). A rank whose batch is empty runs the
#: attention-DP pad dummy: 1 + the executor's max_total_draft_tokens tokens in every pool group (DFlash's device check
#: aborts the generation server when the drafter's block falls outside its pages, as once on a rank its held pages had
#: filled). The executor's pad reserve (TRTLLM_ADP_PAD_RESERVE: on by default where this pool holds pages) carries such
#: a pad; this counts the takes that leave a rank without a live request while a pool group has fewer free pages (and
#: pages back soon) than the dummy's -- ceil(tokens / tokens per block) + 1 full-attention pages,
#: IDLE_RESERVE_WINDOW_PAGES a window group (idle_reserve_short) -- beside the executor's count of pads the reserve
#: carried. Holding pages is never refused for it: in pull_lazy the pool runs at its limit by design.
IDLE_RESERVE_TOKENS = 8
IDLE_RESERVE_WINDOW_PAGES = 2
#: pull_lazy's `room` reports:
#: a refused admission's need halves every NEED_HALF_LIFE_S; a report goes out when a group's free share or need moved
#: by ROOM_STEP of its total (or its shortness flipped), at the latest after ROOM_EVERY_S, never two within ROOM_GAP_S.
#: TRTLLM_KV_POOL_NEED_HALF_LIFE_S overrides it (> 0).
NEED_HALF_LIFE_S = float(os.environ.get("TRTLLM_KV_POOL_NEED_HALF_LIFE_S", "").strip() or 10.0)
if not NEED_HALF_LIFE_S > 0:
    raise ValueError(f"TRTLLM_KV_POOL_NEED_HALF_LIFE_S {NEED_HALF_LIFE_S!r}: > 0")
ROOM_STEP = 0.01
ROOM_EVERY_S = 1.0
ROOM_GAP_S = 0.1
LOG_FIRST = 20
LOG_EVERY = 1000
# block states: whether the pool needs this rank to keep a block's pages
UNKNOWN, NEED, DONE = 0, 1, 2
#: Ends whose blocks are pre-copied as usual; the others did not receive their KV whole.
PRECOPY_REASONS = ("finished", "cancelled", "error")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else float(default)
    except ValueError as exc:
        raise ValueError(f"{name}={raw!r} is not a number") from exc


def _log(level: str, text: str) -> None:
    """Through tensorrt_llm's logger in an engine process, else stderr (this package also loads without it)."""
    try:
        from tensorrt_llm.logger import logger

        getattr(logger, level)(f"[kv-pool gen] {text}")
    except Exception:  # noqa: BLE001
        print(f"[kv-pool gen] {text}", file=sys.stderr, flush=True)


def _warn(counter: int, text: str, level: str = "warning") -> None:
    """A message rate-limited by its counter (the first LOG_FIRST, then every LOG_EVERY-th)."""
    if counter <= LOG_FIRST or counter % LOG_EVERY == 0:
        _log(level, f"{text} ({counter} so far)")


@dataclasses.dataclass(frozen=True)
class GenTunables:
    step_s: float = 0.05
    request_timeout_s: float = 1.0
    retry_s: float = 0.02  # first retry of an unanswered request; doubled up to retry_max_s
    retry_max_s: float = 0.5
    arena_retry_s: float = (
        0.05  # a task whose machine's arena is not imported yet is built again after this
    )
    plan_wait_s: float = 0.05  # a `wait` answer without its own wait_s
    hold_alarm_s: float = 60.0
    tombstones: int = 65536
    lost_hold_s: float = 5.0  # LOST_ACK_ENV: a given-up request's pages wait this long at most for its `lost`'s answer

    @classmethod
    def from_env(cls) -> "GenTunables":
        return cls(
            step_s=_env_float(STEP_MS_ENV, 50.0) / 1e3,
            request_timeout_s=_env_float(REQUEST_TIMEOUT_S_ENV, 1.0),
            hold_alarm_s=_env_float(HOLD_ALARM_S_ENV, 60.0),
            lost_hold_s=_env_float(LOST_HOLD_S_ENV, 5.0),
        )


# ---------------------------------------------------------------------------------------------------------------
# requests: what ended them, who they are to the directory


def is_dummy(request) -> bool:
    """Attention-DP and CUDA-graph padding, the pad reserve: never handed off, never pre-copied."""
    return any(
        getattr(request, name, False) is True
        for name in (
            "is_attention_dp_dummy",
            "is_cuda_graph_dummy",
            "is_dummy_request",
            "py_from_adp_pad_reserve",
        )
    )


def free_reason(request) -> str:
    """Why a generation request's KV is freed (phase 1's audit classes): dummy, what the executor tagged
    (`py_kv_pool_free_reason`: cancelled -- client abort included -- or error), transfer_timeout, not_received (its
    KV never fully arrived) or finished."""
    if is_dummy(request):
        return "dummy"
    tagged = getattr(request, "py_kv_pool_free_reason", None)
    if isinstance(tagged, str) and tagged:
        return tagged
    if getattr(request, "py_kv_transfer_timed_out", False) is True:
        return "transfer_timeout"
    if (
        getattr(request, "is_disagg_generation_transmission_in_progress", False) is True
        or int(getattr(request, "py_decoding_iter", 0) or 0) < 1
    ):
        return "not_received"
    return "finished"


def pool_rid(request) -> str:
    """The directory's id of a request: the disaggregated request id the context and the generation side share
    (`get_unique_rid`; the executor uses it as both sides' request id), as a string."""
    params = getattr(request, "py_disaggregated_params", None)
    rid = getattr(params, "disagg_request_id", None) if params else None
    return str(rid if rid is not None else request.py_request_id)


def writeback_mode() -> str:
    """WRITEBACK_ENV: d2h (unset), pull or pull_lazy."""
    value = os.environ.get(WRITEBACK_ENV, "").strip().lower() or WRITEBACKS[0]
    if value not in WRITEBACKS:
        raise ValueError(f"{WRITEBACK_ENV}={value!r}: one of {' | '.join(WRITEBACKS)}")
    return value


def release_window_on(writeback: str) -> bool:
    """RELEASE_WINDOW_ENV for `writeback`: on unless 0 in pull and pull_lazy (HOLDING_WRITEBACKS), off unless 1 in d2h
    (which never releases a window at a hold anyway)."""
    default = "1" if writeback in HOLDING_WRITEBACKS else "0"
    return os.environ.get(RELEASE_WINDOW_ENV, default).strip() == "1"


def fit_need_on(writeback: str) -> bool:
    """FIT_NEED_ENV for `writeback`: on iff 1, in pull_lazy, and in pull with KEEP_BUDGET_ENV (pull alone pulls every
    keeper anyway)."""
    if os.environ.get(FIT_NEED_ENV, "0").strip() != "1":
        return False
    return writeback == "pull_lazy" or writeback == "pull" and keep_budget_on()


def keep_budget_on() -> bool:
    """KEEP_BUDGET_ENV: on iff 1 (it takes effect in pull and pull_lazy)."""
    return os.environ.get(KEEP_BUDGET_ENV, "0").strip() == "1"


def fit_eta_s() -> float:
    """FIT_ETA_S_ENV: the horizon of py_executor's fit check with KEEP_BUDGET_ENV, s (FIT_ETA_S: 1 s; >= 0)."""
    value = _env_float(FIT_ETA_S_ENV, FIT_ETA_S)
    if value < 0:
        raise ValueError(f"{FIT_ETA_S_ENV}={value:g}: seconds, >= 0")
    return value


def idle_reserve(groups: "PoolGroups", tokens_per_block: int, tokens: int) -> Dict[int, int]:
    """The pad dummy's pages per pool group (the idle reserve's readout): its `tokens` in the full-attention group,
    plus one; IDLE_RESERVE_WINDOW_PAGES in every window group."""
    out = {int(groups.fa): -(-max(1, int(tokens)) // max(1, int(tokens_per_block))) + 1}
    for pg in groups.win:
        out[int(pg)] = IDLE_RESERVE_WINDOW_PAGES
    return out


def keep_pad_release_on() -> bool:
    """KEEP_PAD_RELEASE_ENV: on unless 0 (it takes effect with KEEP_ENV and pull_lazy only)."""
    return os.environ.get(KEEP_PAD_RELEASE_ENV, "").strip() != "0"


def keep_flow_on() -> bool:
    """KEEP_FLOW_ENV: on unless 0 (it takes effect with KEEP_ENV and pull_lazy only)."""
    return os.environ.get(KEEP_FLOW_ENV, "").strip() != "0"


def lost_ack_on() -> bool:
    """LOST_ACK_ENV: on iff 1."""
    return os.environ.get(LOST_ACK_ENV, "0").strip() == "1"


def release_budget_s() -> float:
    """RELEASE_BUDGET_ENV in seconds (unset or 0: off)."""
    ms = _env_float(RELEASE_BUDGET_ENV, 0.0)
    if ms < 0:
        raise ValueError(
            f"{RELEASE_BUDGET_ENV}={ms:g}: the executor thread's ms a step, >= 0 (0: off)"
        )
    return ms / 1e3


# ---------------------------------------------------------------------------------------------------------------
# pull_lazy: this rank's room


@dataclasses.dataclass(frozen=True)
class PoolGroups:
    """This rank's GPU pool groups as pull_lazy's room sees them, from its KV cache manager's layer-group life cycles
    (`pool_groups`; never a hard-coded id): `layers` {layer group: (pool group, window)} of every attention layer
    group -- target and drafter alike -- window True for a sliding-window one; `fa` the pool group of the pool's
    full-attention layer group; `win` the other pool groups with window layer groups (none: a model without);
    `stats()` {pool group: (total pages, pages an allocation can take now)}."""

    layers: Mapping[int, Tuple[int, bool]]
    fa: int
    win: Tuple[int, ...]
    stats: Callable[[], Mapping[int, Tuple[int, int]]]

    @property
    def window_layers(self) -> Tuple[int, ...]:
        return tuple(sorted(lg for lg, (_, window) in self.layers.items() if window))


def pool_groups(kv_cache_manager, fa_layer_group: int) -> PoolGroups:
    """PoolGroups of a KVCacheManagerV2: its life cycles (one per layer group) and their pool groups, a window life
    cycle being one shorter than max_seq_len (as the V2 scheduler's headroom gate tells them); `stats` reads its GPU
    level's storage statistics (one native call)."""
    from ..kv_cache.kv_cache_manager_v2 import GPU_LEVEL

    max_seq_len = int(kv_cache_manager.max_seq_len)
    layers: Dict[int, Tuple[int, bool]] = {}
    for life_cycle, (
        pool_group,
        window,
        kind,
    ) in kv_cache_manager._stats_life_cycle_metadata().items():
        if kind != "attention":
            raise ValueError(
                f"{WRITEBACK_ENV}=pull_lazy: layer group {life_cycle} is {kind}, not attention"
            )
        layers[int(life_cycle)] = (
            int(pool_group),
            window is not None and int(window) < max_seq_len,
        )
    if int(fa_layer_group) not in layers or layers[int(fa_layer_group)][1]:
        raise ValueError(
            f"{WRITEBACK_ENV}=pull_lazy: the full-attention layer group {fa_layer_group} is not one of "
            f"the KV cache manager's full-attention life cycles {layers}"
        )
    fa = layers[int(fa_layer_group)][0]
    win = tuple(sorted({pg for pg, window in layers.values() if window and pg != fa}))

    def stats() -> Dict[int, Tuple[int, int]]:
        got = kv_cache_manager._get_storage_statistics(GPU_LEVEL)
        return {pg: (int(got[pg].total), int(got[pg].available)) for pg in (fa,) + win}

    return PoolGroups(layers=layers, fa=fa, win=win, stats=stats)


class Room:
    """pull_lazy's `room` reports (protocol.FIELDS room). Per pool
    group, a refused admission's need -- the free pages it needed in all: free at the refusal plus its shortfall --
    counts in full until the next report and, as the largest one seen, halved every NEED_HALF_LIFE_S after that, so
    the directory keeps free >= need and a request that waits is not starved by a need that faded below its
    shortfall. Each report names the full-attention group and the window group that binds most (the largest need over
    free, as a share of its total). Besides FIELDS' cadence a report also goes when the number of held finished
    requests changed (within the 0.1 s gap): the directory counts a chain at its rank's average per held request.
    Executor thread only."""

    def __init__(self, groups: PoolGroups):
        self.groups = groups
        self._need: Dict[
            int, Tuple[float, float]
        ] = {}  # pool group -> (pages, when): the largest need, decaying
        self._live: Dict[int, int] = {}  # pool group -> the largest need since the last report
        self._sent: Optional[Tuple[float, Dict[str, Tuple[float, float, bool]], int]] = None
        self.last: Optional[dict] = None  # the last report's fields

    def need(self, pool_group: int, pages: int, now: float) -> None:
        pg, pages = int(pool_group), max(0, int(pages))
        if pages >= self._decayed(pg, now):
            self._need[pg] = (float(pages), now)
        self._live[pg] = max(self._live.get(pg, 0), pages)

    def _decayed(self, pool_group: int, now: float) -> float:
        pages, at = self._need.get(pool_group, (0.0, now))
        return pages * 0.5 ** (max(0.0, now - at) / NEED_HALF_LIFE_S) if pages else 0.0

    def need_now(self, pool_group: int, now: float) -> int:
        return max(self._live.get(pool_group, 0), int(self._decayed(pool_group, now)))

    def rows(
        self, now: float, stats: Mapping[int, Tuple[int, int]], held: Mapping[int, int]
    ) -> Dict[str, Tuple[int, int, int, int]]:
        """{"fa" | "win": (total, free, need, held)} now; the window row is the window pool group that binds most
        (0s without one)."""
        out = {}
        for kind, groups in (("fa", (self.groups.fa,)), ("win", self.groups.win)):
            best = None
            for pg in groups:
                total, free = (int(x) for x in stats.get(pg, (0, 0)))
                need = self.need_now(pg, now)
                key = (need - free) / max(1, total)
                if best is None or key > best[0]:
                    best = (key, (total, free, need, int(held.get(pg, 0))))
            out[kind] = best[1] if best is not None else (0, 0, 0, 0)
        return out

    def report(
        self,
        now: float,
        stats: Mapping[int, Tuple[int, int]],
        held: Mapping[int, int],
        held_finished: int,
    ) -> Optional[dict]:
        """`stats` {pool group: (total, free)} now and `held` {pool group: pages this rank's held finished requests
        keep}: the `room` fields when the directory should hear them, else None."""
        rows = self.rows(now, stats, held)
        shares = {
            k: (free / max(1, total), need / max(1, total), free < need)
            for k, (total, free, need, _) in rows.items()
        }
        if self._sent is not None:
            age, before, finished = now - self._sent[0], self._sent[1], self._sent[2]
            changed = int(held_finished) != finished or any(
                abs(a[0] - before[k][0]) >= ROOM_STEP
                or abs(a[1] - before[k][1]) >= ROOM_STEP
                or a[2] != before[k][2]
                for k, a in shares.items()
            )
            if age < ROOM_GAP_S or (age < ROOM_EVERY_S and not changed):
                return None
        self._sent = (now, shares, int(held_finished))
        self._live.clear()
        (total, free, need, held_fa), (wtotal, wfree, wneed, held_win) = rows["fa"], rows["win"]
        self.last = {
            "total_pages": total,
            "free_pages": free,
            "need_pages": need,
            "held_finished_pages": held_fa,
            "win_total_pages": wtotal,
            "win_free_pages": wfree,
            "win_need_pages": wneed,
            "win_held_finished_pages": held_win,
            "held_finished": int(held_finished),
        }
        return dict(self.last)


# ---------------------------------------------------------------------------------------------------------------
# when to pre-copy, and how much per step


class DecodeModel:
    """The measured decode rate: tokens per step (from finished requests:
    max_new_tokens over the steps they took, at most 64 -- exact for a request that ran to max_new_tokens, high for one
    that stopped earlier) and seconds per step, from the executor's ticks: the nominal step
    (TRTLLM_KV_POOL_PRECOPY_STEP_MS) until the first is measured, the mean of the first
    WARM_STEPS, then an EMA. It times this rank's pre-copy and goes to the directory with every `precopy_plan`
    (`step_s`, `tok_per_step`); the per-step quota is the directory's, never derived from it."""

    WARM_STEPS = 16

    def __init__(self, step_s: float = 0.05, tok_per_step: float = 1.0):
        self.nominal_s = float(step_s)
        self.step_s = float(step_s)
        self.measured = 0
        self.tok_per_step = float(tok_per_step)
        self._last: Optional[float] = None

    def tick(self, now: float) -> Optional[float]:
        """Executor thread, once per iteration (an idle gap of a second or more is not a step). Returns the step it
        measured (seconds since the last tick), None if none."""
        dt = None
        if self._last is not None and now - self._last < 1.0:
            dt = now - self._last
            self.measured += 1
            if self.measured <= self.WARM_STEPS:
                self.step_s = (
                    dt if self.measured == 1 else self.step_s + (dt - self.step_s) / self.measured
                )
            else:
                self.step_s += 0.02 * (dt - self.step_s)
        self._last = now
        return dt

    def note_finish(self, request) -> None:
        iters = int(getattr(request, "py_decoding_iter", 0) or 0)
        max_new = int(getattr(request, "py_max_new_tokens", 0) or 0)
        if iters > 0 and max_new > 0:
            self.tok_per_step += 0.05 * (min(64.0, max_new / iters) - self.tok_per_step)

    def expected_decode_s(self, request) -> float:
        """The request's whole decode: max_new_tokens over the tokens per step, times the step."""
        return (
            int(getattr(request, "py_max_new_tokens", 0) or 0)
            / max(1e-3, self.tok_per_step)
            * self.step_s
        )

    def finish_eta(self, request) -> float:
        """Seconds until the request is predicted to finish: its steps left times the step."""
        steps = int(getattr(request, "py_max_new_tokens", 0) or 0) / max(
            1e-3, self.tok_per_step
        ) - int(getattr(request, "py_decoding_iter", 0) or 0)
        return max(0.0, steps) * self.step_s


def precopy_start(
    now: float, finish_in_s: float, nbytes: int, quota_bps: float, lead_s: float
) -> float:
    """When a request's pre-copy starts: its predicted finish, less its bytes over the quota,
    less the lead."""
    return float(now) + float(finish_in_s) - float(nbytes) / float(quota_bps) - float(lead_s)


def short_decode(expect_s: float, nbytes: int, quota_bps: float, lead_s: float) -> bool:
    """A decode too short to pre-copy `nbytes` within the quota before it ends (lead
    included). Its pre-copy starts at once; the directory, which decides at the hand-off, keeps the host copies of
    what such a request resumed (copy, not move) so that only its new blocks are this rank's to pre-copy."""
    return float(expect_s) - float(lead_s) < float(nbytes) / float(quota_bps)


def step_pages(quota_bytes: float, page_bytes: int, cap: int) -> int:
    """Pages one decode step may pre-copy for a step quota of `quota_bytes`: whole pages, at least 1, at most `cap`
    (what one driver batch call takes)."""
    return max(1, min(int(cap), int(float(quota_bytes) + 0.5) // int(page_bytes)))


# ---------------------------------------------------------------------------------------------------------------
# the copies of a page, vectorized over pages


@dataclasses.dataclass(frozen=True)
class CopyTemplate:
    """The copies of one full-attention page from its device regions (region r of slot i at base[r] + stride[r] * i,
    the KV cache layout's regions) into its host grains (the page's bytes are its regions back to back),
    the same for every page: piece k copies size[k] bytes from offset region_off[k] of region region[k] to offset
    grain_off[k] of the page's grain grain[k]. A region that straddles a grain boundary is two pieces, so a page whose
    grains are not adjacent is copied right. `plan` turns a task's pages into copy arrays without a per-page loop."""

    base: np.ndarray
    stride: np.ndarray
    region: np.ndarray
    region_off: np.ndarray
    grain: np.ndarray
    grain_off: np.ndarray
    size: np.ndarray
    page_bytes: int
    grains_per_page: int

    @classmethod
    def of(
        cls, regions: Sequence[Tuple[int, int, int]], grain_bytes: int = GRAIN_BYTES
    ) -> "CopyTemplate":
        """`regions`: (base, stride, size) of each region of the full-attention group, in region order."""
        rows, offset = [], 0
        for r, (_base, _stride, size) in enumerate(regions):
            pos = 0
            while pos < int(size):
                g = (offset + pos) // grain_bytes
                n = min(int(size) - pos, (g + 1) * grain_bytes - (offset + pos))
                rows.append((r, pos, g, offset + pos - g * grain_bytes, n))
                pos += n
            offset += int(size)
        if not rows:
            raise ValueError("the full-attention group has no regions")
        # A piece that continues the one before it on both sides for every slot -- the same grain, right after it
        # there, and on the device right after it with the same stride -- is one copy with it.
        merged = [list(rows[0])]
        for r, pos, g, goff, n in rows[1:]:
            pr, ppos, pg, pgoff, pn = merged[-1]
            if (
                g == pg
                and goff == pgoff + pn
                and int(regions[r][1]) == int(regions[pr][1])
                and int(regions[r][0]) + pos == int(regions[pr][0]) + ppos + pn
            ):
                merged[-1][4] += n
            else:
                merged.append([r, pos, g, goff, n])
        cols = np.asarray(merged, dtype=np.int64)
        return cls(
            np.asarray([int(b) for b, _, _ in regions], np.int64),
            np.asarray([int(t) for _, t, _ in regions], np.int64),
            cols[:, 0].copy(),
            cols[:, 1].copy(),
            cols[:, 2].copy(),
            cols[:, 3].copy(),
            cols[:, 4].copy(),
            offset,
            grains_for(offset, grain_bytes),
        )

    @property
    def copies_per_page(self) -> int:
        return int(self.size.size)

    @property
    def grain_bytes(self) -> np.ndarray:
        """The bytes each grain of a page receives (int64, grains_per_page)."""
        return np.bincount(self.grain, weights=self.size, minlength=self.grains_per_page).astype(
            np.int64
        )

    def plan(
        self, slots: np.ndarray, grain_addresses: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(dsts, srcs, sizes), int64, copies_per_page per page in page order: pages `slots` into the grains at
        `grain_addresses` (grains_per_page per page, in page order)."""
        slots = np.asarray(slots, dtype=np.int64).reshape(-1, 1)
        ga = np.asarray(grain_addresses, dtype=np.int64).reshape(
            slots.shape[0], self.grains_per_page
        )
        dst = ga[:, self.grain] + self.grain_off
        src = self.base[self.region] + self.stride[self.region] * slots + self.region_off
        size = np.broadcast_to(self.size, dst.shape)
        return dst.ravel(), src.ravel(), np.ascontiguousarray(size).ravel()


def merge_copies(
    d: np.ndarray, s: np.ndarray, z: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Copies in order; each one that starts where the one before it ended, on both sides, joins it (vectorized)."""
    if z.size < 2:
        return d, s, z
    joins = (d[:-1] + z[:-1] == d[1:]) & (s[:-1] + z[:-1] == s[1:])
    if not joins.any():
        return d, s, z
    starts = np.flatnonzero(np.concatenate(([True], ~joins)))
    return d[starts], s[starts], np.add.reduceat(z, starts)


# ---------------------------------------------------------------------------------------------------------------
# the copy engine


class CudaDriverError(RuntimeError):
    """A CUDA driver call of the copy path failed: `code` is its CUresult (FATAL_DRIVER_CODES: the path is broken)."""

    def __init__(self, code: int, what: str):
        super().__init__(f"{what} returned {int(code)}")
        self.code = int(code)


def copy_retry_s(run: int, tun: "GenTunables") -> float:
    """How long a request whose batch failed waits before it is planned again: retry_s after the first failed batch
    in a row, doubling with each one after it, at most retry_max_s (a batch that runs ends the run)."""
    return min(tun.retry_max_s, tun.retry_s * 2.0 ** max(0, int(run) - 1))


def fatal_copy_error(exc: BaseException) -> bool:
    """Whether a failed batch says the copy thread's CUDA context cannot copy any more: a driver error in
    FATAL_DRIVER_CODES, or any failure of its CUDA events (none can be made or recorded on that thread: nothing it
    issues could ever be confirmed run) -- as once on ranks 1-3, whose copy thread ran on device 0."""
    code = getattr(exc, "code", None)
    if code is not None:
        return int(code) in FATAL_DRIVER_CODES
    return "cudaEvent" in str(exc)


class DriverBatchCopy:
    """`cuMemcpyBatchAsync` of the CUDA 13 driver (the `_v2` symbol) through ctypes: the
    copy plan stays three numpy arrays and the call runs without the GIL -- always: the function comes from
    `ctypes.CDLL`, whose foreign calls release it (measured: ~20k copies a step cost +1.0 % released, +21.5 % and p99
    +70 % held, as `ctypes.PyDLL` would). Source order: the stream; flag: prefer the copy engines over SM copies (the
    decode's kernels keep every SM). `self_test(device)` must pass before use. `synchronize(stream)`
    (cuStreamSynchronize) is what BatchCopier's drain after a failed issue falls back to, and how the copy path
    confirms nothing of a failed batch still writes. A failed call raises CudaDriverError. `fn`, `sync_fn`: stand-ins
    with the calls' shapes (tests; `sync_fn` is looked up at the first synchronize)."""

    takes_arrays = True

    def __init__(self, fn=None, sync_fn=None):
        import ctypes

        class _Loc(ctypes.Structure):  # CUmemLocation: type + union {int id; ...} (8 bytes)
            _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]

        class _Attr(ctypes.Structure):  # CUmemcpyAttributes (24 bytes)
            _fields_ = [
                ("srcAccessOrder", ctypes.c_int),
                ("srcLocHint", _Loc),
                ("dstLocHint", _Loc),
                ("flags", ctypes.c_uint),
            ]

        if fn is None:
            fn = ctypes.CDLL(
                "libcuda.so.1"
            ).cuMemcpyBatchAsync_v2  # CDLL: the GIL is released in the call
        if getattr(fn, "_flags_", 0) & ctypes._FUNCFLAG_PYTHONAPI:
            raise ValueError(
                "the driver batch copy must not hold the GIL in its call (a PyDLL function)"
            )
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        self._ctypes = ctypes
        self._fn = fn
        self._sync = sync_fn
        self._attr = _Attr(1, _Loc(0, 0), _Loc(0, 0), 1)
        self._idx = (ctypes.c_size_t * 1)(0)

    def copy(self, dsts, srcs, sizes, stream: int) -> str:
        d = np.ascontiguousarray(dsts, dtype=np.int64).view(np.uint64)
        s = np.ascontiguousarray(srcs, dtype=np.int64).view(np.uint64)
        z = np.ascontiguousarray(sizes, dtype=np.int64).view(np.uint64)
        if not (len(d) == len(s) == len(z)):
            raise ValueError("copy plan arrays differ in length")
        if len(z) == 0:
            return "none"
        rc = int(
            self._fn(
                d.ctypes.data,
                s.ctypes.data,
                z.ctypes.data,
                len(z),
                self._ctypes.byref(self._attr),
                self._idx,
                1,
                int(stream),
            )
        )
        if rc != 0:
            raise CudaDriverError(rc, "cuMemcpyBatchAsync_v2")
        return "driver"

    def synchronize(self, stream: int) -> None:
        """Every copy queued on `stream` ran (cuStreamSynchronize, without the GIL); raises CudaDriverError."""
        if self._sync is None:
            fn = self._ctypes.CDLL("libcuda.so.1").cuStreamSynchronize
            fn.restype = self._ctypes.c_int
            fn.argtypes = [self._ctypes.c_void_p]
            self._sync = fn
        rc = int(self._sync(int(stream)))
        if rc != 0:
            raise CudaDriverError(rc, "cuStreamSynchronize")

    def self_test(self, device_index: int) -> Optional[str]:
        """Scattered device pieces -> pinned host through this path, compared byte for byte; None = ok, else why."""
        import torch

        try:
            src = torch.randint(
                0, 256, (1 << 20,), dtype=torch.uint8, device=f"cuda:{device_index}"
            )
            host = torch.zeros(1 << 20, dtype=torch.uint8, pin_memory=prefer_pinned())
            stream = torch.cuda.Stream(device=device_index)
            torch.cuda.synchronize(device_index)
            # reversed: a real scatter
            pieces = np.arange(0, 1 << 20, 32 << 10, dtype=np.int64)[::-1].copy()
            dsts = int(host.data_ptr()) + np.arange(len(pieces), dtype=np.int64) * (32 << 10)
            self.copy(
                dsts,
                int(src.data_ptr()) + pieces,
                np.full(len(pieces), 32 << 10, dtype=np.int64),
                int(stream.cuda_stream),
            )
            stream.synchronize()
            if not torch.equal(host, src.view(-1, 32 << 10).flip(0).reshape(-1).cpu()):
                return "bytes differ after the copy"
            return None
        except Exception as exc:  # noqa: BLE001
            return f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------------------------------------------
# the directory


class GenDirectory:
    """The generation rank's link to the directory: the directory client (client.py: `connect(address, role,
    machine, on_message, **hello)`, `request(op, payload, timeout_s=, **fields)`, `send(op, payload, **fields)`)
    with this side's calls. Fields are protocol.FIELDS', no others.

    - hello (said by the client at connect): role="gen", machine, instance, rank (this rank in its instance), numa
      (its GPU's NUMA node: `gen_hello`), fingerprint, layout (mover.layout_doc), name, gen_source (the gen source's
      description once it registered: kind, name, desc, spans, regions, page_bytes). Answer (`hello`): exports
      {arena_id: arena export}, fa_grains.
    - precopy_plan (request): rid, gen [instance, rank, unique_rid], pages. Answer: status ok | wait (the hand-off is
      not registered yet, or no room: ask after wait_s) | gone; quota_bps, due_s, left, wait_s, tasks [[task,
      version, first, count, machine, numa, runs], ...]. Asked when the pre-copy comes due, again after its copies
      ran while `left` > 0, and after a `retry`.
    - gen_end (request, may be asked again): rid, gen; until an answer heard them also generation and pages
      {group: [page of block k, or -1 where not held here]}. Answer: status ok | gone (release everything); hold
      [[first, count], ...] (keep these pages until `landed` and until no reader holds them; all of them while the
      hand-off is not registered).
    - copied (message): rid, and tasks [task, ...] (every copy of them ran), failed [task, ...] (issuing failed:
      their grains are quarantined, I11) or drained [task, ...] (no copy of this rank's can still write them). The
      directory reads drained before failed: they go in separate messages, failed first.
    - lost (message): rid, why, side="gen", drained (no copy of this rank's for the request can still write).
    - landed (pushed): rid, tasks [[task, first, count, ok, retry], ...]: ok -- the host owns these blocks; not ok,
      retry -- refused, keep the pages and plan again; not ok, no retry -- given up (task 0: outside a landing).
    - hello (pushed): exports of a mover that joined later -- ignored: this rank writes only into its own machine's
      arena, mapped from the mover by POSIX FD.
    `unknown` (no answer in time, the link broke) comes from the client only and is never read as "absent" (I5)."""

    def __init__(self, client, *, timeout_s: float = 1.0):
        self._client = client
        self.timeout_s = float(timeout_s)
        self.on_landed: Optional[Callable[[Mapping[str, Any]], None]] = None
        self.counts = {"requests": 0, "unknown": 0, "sent": 0, "send_failed": 0, "pushed": 0}

    @classmethod
    def connect(
        cls,
        address: str,
        *,
        machine: str,
        hello: Mapping[str, Any],
        timeout_s: float = 1.0,
        connect=None,
    ) -> "GenDirectory":
        """Connect through client.py (or `connect`, a stand-in with its signature); the hello goes with it."""
        if connect is None:
            from . import client  # the directory client

            connect = client.connect
        box: List["GenDirectory"] = []

        def on_message(msg, payload=b""):
            if box:
                box[0].pushed(msg, payload)

        out = cls(connect(address, "gen", machine, on_message, **dict(hello)), timeout_s=timeout_s)
        box.append(out)
        return out

    @property
    def hello(self) -> dict:
        """The directory's answer to this rank's hello."""
        return dict(getattr(self._client, "hello", None) or {})

    def request(self, op: str, **fields) -> dict:
        self.counts["requests"] += 1
        answer = dict(self._client.request(op, b"", timeout_s=self.timeout_s, **fields) or {})
        if answer.setdefault("status", "unknown") == "unknown":
            self.counts["unknown"] += 1
        return answer

    def request_async(
        self, op: str, callback: Callable[[Mapping[str, Any]], None], **fields
    ) -> None:
        """`request` without waiting: `callback(answer)` -- the answer, or `unknown` after timeout_s -- on the client's
        receiver thread. A client without request_async (a stand-in) is asked in place."""
        self.counts["requests"] += 1

        def done(answer) -> None:
            answer = dict(answer or {})
            if answer.setdefault("status", "unknown") == "unknown":
                self.counts["unknown"] += 1
            callback(answer)

        ask = getattr(self._client, "request_async", None)
        if ask is None:
            done(self._client.request(op, b"", timeout_s=self.timeout_s, **fields))
        else:
            ask(op, b"", callback=done, timeout_s=self.timeout_s, **fields)

    def send(self, op: str, **fields) -> bool:
        ok = self._client.send(op, b"", **fields) is not False
        self.counts["sent" if ok else "send_failed"] += 1
        return ok

    def pushed(self, msg: Mapping[str, Any], payload: bytes = b"") -> None:
        """A message the directory sent on its own (the client's receiver thread)."""
        self.counts["pushed"] += 1
        if (
            msg.get("op") in ("landed", "room_eta") and self.on_landed is not None
        ):  # (room_eta: KEEP_BUDGET_ENV)
            self.on_landed(msg)

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if close is not None:
            close()


# ---------------------------------------------------------------------------------------------------------------
# the per-step log (gates only)


class StepLog:
    """STEP_LOG_ENV's file (see the module doc). `handed` (the executor thread, once per step with pre-copy work)
    keeps a line until its iteration's host and device times are in; `tick` (every step) passes the executor's latest
    times -- host of iteration it - 1, device of it - 2 -- and writes what is complete, a block at most once a
    second."""

    COLUMNS = (
        "iter",
        "wall",
        "bytes",
        "slices",
        "max_slice_bytes",
        "quiet",
        "d2h_1s_bps",
        "d2h_10s_bps",
        "host_ms",
        "device_ms",
    )

    def __init__(
        self,
        path: str,
        *,
        max_lines: int = STEP_LOG_MAX_LINES,
        clock: Callable[[], float] = time.time,
    ):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self._f = open(path, "w")
        self._f.write("\t".join(self.COLUMNS) + "\n")
        self._clock = clock
        self._max = int(max_lines)
        self._pending: Deque[list] = deque()
        self._out: List[str] = []
        self._flushed = clock()
        self.lines = self.dropped = 0

    def handed(
        self,
        it: int,
        wall: float,
        nbytes: int,
        slices: int,
        max_slice: int,
        quiet: bool,
        rate_1s: float,
        rate_10s: float,
    ) -> None:
        self._pending.append(
            [
                int(it),
                round(wall, 4),
                int(nbytes),
                int(slices),
                int(max_slice),
                int(quiet),
                int(rate_1s),
                int(rate_10s),
                None,
                None,
            ]
        )

    def tick(self, it: int, host_ms: Optional[float], device_ms: Optional[float]) -> None:
        for row in self._pending:
            if row[0] == it - 1 and host_ms is not None:
                row[8] = round(float(host_ms), 3)
            elif row[0] == it - 2 and device_ms is not None:
                row[9] = round(float(device_ms), 3)
        while self._pending and self._pending[0][0] <= it - 2:
            self._emit(self._pending.popleft())
        if self._out and self._clock() - self._flushed >= 1.0:
            self.flush()

    def _emit(self, row: list) -> None:
        if self.lines >= self._max:
            self.dropped += 1
            return
        self.lines += 1
        self._out.append("\t".join("" if v is None else str(v) for v in row))

    def flush(self) -> None:
        if self._out:
            self._f.write("\n".join(self._out) + "\n")
            self._f.flush()
            self._out = []
        self._flushed = self._clock()

    def close(self) -> None:
        while self._pending:
            self._emit(self._pending.popleft())
        self.flush()
        self._f.close()


# ---------------------------------------------------------------------------------------------------------------
# the data path: how a step's pieces reach the host (the seam between the schedule and the bytes)


class _Once:
    """A batch's one outcome: its `then` (every copy ran) or its failure (a failed issue, a failed wait), whichever
    claims it first -- never both (they may come on different threads)."""

    __slots__ = ("_lock", "_done")

    def __init__(self):
        self._lock = threading.Lock()
        self._done = False

    def claim(self) -> bool:
        with self._lock:
            if self._done:
                return False
            self._done = True
            return True


class D2HPush:
    """The pre-copy's data path: this rank's copy engine pushes D2H into this machine's arena (C2C), one
    `BatchCopier.submit` per step's batch on the copy thread, `copied` only after the batch's event (`then=`). The
    pool -- schedule, quota, holds, landings -- sees only these calls (the module doc says what a NIC pull would put
    behind them):
    - `start(pool)`: bind to the pool (its callbacks `_pieces_ran`, `_pieces_failed`, `_pieces_unissued`) and start
      the copy thread;
    - `prepare(task)` (pool thread): what a planned task needs before its pages are handed over -- here its copy
      arrays (its grains' addresses in this process, its pages' regions); raises NotReady (not yet, never "absent",
      I5) or ArenaError / ValueError (it cannot be copied: failed);
    - `submit(pieces)` (executor thread, never blocks): one step's pieces [(task, first page, end page)];
    - `report(rid, tids)`: the message telling the directory those tasks' bytes are in place;
    - `batch_pages`: the most pages one step may hand over; `pump(wait)` (threads off: the tests); `close(deadline)`:
      nothing is issued any more and everything issued ran.
    `on_thread` runs first on the copy thread: it makes the engine's CUDA device current there (a new thread's is
    device 0: on any other rank its first event would make a context on another rank's GPU); failing, the
    thread issues nothing. `sync()` waits for every copy on the stream: after a failed issue, nothing of it still
    writes only once it returned (without it -- stand-in engines -- only once the copier's own drain showed the
    stream drained: BatchCopier counts the drains it could not show as unconfirmed_drains)."""

    kind = "d2h"

    def __init__(
        self,
        copier: BatchCopier,
        arenas,
        template: "CopyTemplate",
        *,
        name: str = "kvpool-gen-copy",
        threads: bool = True,
        on_thread: Optional[Callable[[], None]] = None,
        sync: Optional[Callable[[], None]] = None,
    ):
        self.copier = copier
        self.arenas = arenas
        self._on_thread = on_thread
        self._sync = sync
        self.thread_error: Optional[str] = (
            None  # `on_thread` failed: nothing is issued from the copy thread
        )
        self.template = template
        self.batch_pages = max(
            MIN_BATCH_PAGES, int(getattr(copier, "batch_pages", MIN_BATCH_PAGES))
        )
        self._name = name
        self._threads = bool(threads)
        self._queue: "queue.Queue[Optional[list]]" = queue.Queue()
        self._issued: Deque[Any] = (
            deque()
        )  # (ticket, pieces, outcome) submitted and not waited for (threads off)
        self._closed = False
        self._pool: Optional["GenPool"] = None
        self._thread: Optional[threading.Thread] = None
        self.copies_last = self.copies_total = self.copies_max = (
            0  # driver copies per step's batch (after merging)
        )

    def start(self, pool: "GenPool") -> None:
        self._pool = pool
        if self._threads:
            self._thread = threading.Thread(target=self._loop, name=self._name, daemon=True)
            self._thread.start()

    # ---- what the pool calls ----

    def prepare(self, t: "_Task") -> None:
        grains = self._grain_addresses(t)
        t.dsts, t.srcs, t.sizes = self.template.plan(
            t.req.pages[t.first : t.first + t.count], grains
        )

    def submit(self, pieces: List[Tuple["_Task", int, int]]) -> None:
        self._queue.put(pieces)

    @staticmethod
    def report(rid: str, tids: List[int]) -> Tuple[str, dict]:
        return "copied", {"rid": rid, "tasks": tids}

    def pump(self, wait: bool = True) -> int:
        """The copy thread's work: issue every queued step batch; with `wait`, wait for every issued one (their
        `then` runs). Returns the batches issued."""
        issued = 0
        while True:
            try:
                pieces = self._queue.get_nowait()
            except queue.Empty:
                break
            if pieces is None:
                continue
            ticket = self._issue(pieces)
            issued += 1
            if ticket is not None:
                self._issued.append(ticket)
        while wait and self._issued:
            self._wait_issued(self._issued.popleft())
        return issued

    def pending(self) -> Optional[list]:
        """The last step batch handed over and not issued yet (tests)."""
        return self._queue.queue[-1] if self._queue.queue else None

    def close(self, deadline: float) -> None:
        self._closed = True
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=max(0.0, deadline - time.monotonic()))
        else:
            self.pump(wait=True)
        try:
            self.copier.drain()
        except Exception as exc:  # noqa: BLE001 - a broken stream: the requests are lost all the same
            _log("error", f"{self._name}: draining the pre-copy stream failed: {exc}")

    # ---- the copy thread ----

    def _loop(self) -> None:
        if self._on_thread is not None:
            try:
                self._on_thread()
            except Exception as exc:  # noqa: BLE001 - no CUDA device here: every batch fails, unissued
                self.thread_error = f"{type(exc).__name__}: {exc}"
        while True:
            pieces = self._queue.get()
            if pieces is None:
                return
            issued = self._issue(pieces)
            if issued is not None:
                self._wait_issued(issued)

    def _issue(self, pieces: List[Tuple["_Task", int, int]]):
        """One step's batch: one `BatchCopier.submit` (one driver batch call); `then` only after every copy ran.
        After `close` nothing is issued any more: the pieces go back unread."""
        pool = self._pool
        if self._closed:
            pool._pieces_unissued(pieces)
            return None
        if self.thread_error is not None:
            pool._pieces_failed(
                pieces,
                RuntimeError(f"the copy thread has no CUDA device: {self.thread_error}"),
                drained=True,
                fatal=True,
            )
            return None
        unconfirmed = self._unconfirmed()
        try:
            k = self.template.copies_per_page
            if len(pieces) == 1:
                t, lo, hi = pieces[0]
                d, s, z = t.dsts[lo * k : hi * k], t.srcs[lo * k : hi * k], t.sizes[lo * k : hi * k]
            else:
                d = np.concatenate([t.dsts[lo * k : hi * k] for t, lo, hi in pieces])
                s = np.concatenate([t.srcs[lo * k : hi * k] for t, lo, hi in pieces])
                z = np.concatenate([t.sizes[lo * k : hi * k] for t, lo, hi in pieces])
            d, s, z = merge_copies(
                d, s, z
            )  # consecutive pages whose bytes follow on both sides: one copy
            self.copies_last = int(z.size)
            self.copies_total += int(z.size)
            self.copies_max = max(self.copies_max, int(z.size))
            ends = np.asarray([z.size], dtype=np.int64)  # one batch: one driver call for the step
            once = _Once()
            ticket = self._submit(
                self.copier,
                (d, s, z, ends),
                then=lambda ticket: once.claim() and pool._pieces_ran(pieces),
            )
            note_d2h("precopy", int(z.sum()))
        except Exception as exc:  # noqa: BLE001 - whether the copier could drain the stream: `_drained_after`
            pool._pieces_failed(pieces, exc, drained=self._drained_after(exc, unconfirmed))
            return None
        return ticket, pieces, once

    def _unconfirmed(self) -> int:
        return int(getattr(self.copier, "stats", {}).get("unconfirmed_drains", 0))

    def _drained_after(self, exc: BaseException, unconfirmed: Optional[int] = None) -> bool:
        """After a failed issue (`unconfirmed`: the copier's unconfirmed_drains before it) or wait (None): True once
        nothing of the batch can still write. `sync` decides when there is one (a copy thread whose events fail
        leaves no event to drain by); without it, only a failed issue whose drain the copier showed done -- its
        unconfirmed_drains did not move -- is drained. False: the stream was not shown drained."""
        if self._sync is None:
            return unconfirmed is not None and self._unconfirmed() == unconfirmed
        try:
            self._sync()
            return True
        except Exception as sync_exc:  # noqa: BLE001 - counted by the pool: its grains stay quarantined
            _log(
                "error",
                f"{self._name}: the stream could not be drained after a failed batch ({exc}): "
                f"{type(sync_exc).__name__}: {sync_exc}",
            )
            return False
            return None

    def _submit(self, copier, plan, *, then):
        """One `BatchCopier.submit`: `then` runs once every copy of it ran (the gate of `copied`; the CPU tests'
        ablation patches this)."""
        dsts, srcs, sizes, ends = plan
        return copier.submit(dsts, srcs, sizes, page_ends=ends, then=then)

    def _wait_issued(self, issued) -> None:
        ticket, pieces, once = issued
        try:
            self.copier.wait(ticket)
        except Exception as exc:  # noqa: BLE001 - issued, and its wait failed: the context broke under it
            if once.claim():
                self._pool._pieces_failed(pieces, exc, drained=self._drained_after(exc), fatal=True)

    def _grain_addresses(self, t: "_Task") -> np.ndarray:
        """This process's address of every grain of the task, in page order."""
        parts = []
        for numa, seg, off, cnt in t.runs:
            base = self.arenas.address(Grains(t.machine, int(numa), int(seg), int(off), int(cnt)))
            parts.append(base + np.arange(int(cnt), dtype=np.int64) * GRAIN_BYTES)
        out = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        if out.size != t.count * self.template.grains_per_page:
            raise ValueError(
                f"{out.size} grains for {t.count} pages of {self.template.grains_per_page}"
            )
        return out


def pool_spans(kv_cache_manager, device: int) -> List[List[int]]:
    """[[base, bytes, device], ...] of the KV cache manager's pools (`impl.pool_group_descs`: each pool's slots)."""
    impl = getattr(kv_cache_manager, "impl", kv_cache_manager)
    return [
        [int(p.base_address), int(p.slot_bytes) * int(g.num_slots), int(device)]
        for g in impl.pool_group_descs
        for p in g.pools
    ]


class NixlGenSource:
    """The gen source of the NIC (see the module doc): this process's own NIXL agent, made by `__init__` on the
    calling thread with the NIC's UCX settings for its creation alone (the server's values put back at once), the
    KV pool's spans registered as VRAM on a thread of its own (seconds for a large pool), and `describe(timeout_s)`,
    the hello's `gen_source` once the registration is done (None if it failed or did not finish in time: this rank's
    pages are then not readable, the pre-copy is unchanged). `binding`: tensorrt_llm's transfer-agent binding (or a
    stand-in with its names); `on_thread`: run first on the registering thread (the engine's CUDA device made current
    there, as the probes did before registering GPU memory). `dram`: host ranges (address, bytes) registered after the
    spans with the same agent (a victim lender's generation words, victim_lender.py); none for a generation rank."""

    kind = "nixl"

    def __init__(
        self,
        *,
        name: str,
        rank: int,
        world: int,
        spans: Sequence[Sequence[int]],
        regions: Mapping[int, Sequence[Sequence[int]]],
        page_bytes: int,
        binding=None,
        net_devices: str = VF_RAILS,
        gid_index: str = "3",
        threads: bool = True,
        on_thread: Optional[Callable[[], None]] = None,
        dram: Sequence[Sequence[int]] = (),
        prog_thread: Optional[bool] = None,
    ):
        self.name, self.spans = str(name), [[int(x) for x in sp] for sp in spans]
        if prog_thread is None:  # GEN_SOURCE_PROG_THREAD_ENV (default on, as before)
            raw = os.environ.get(GEN_SOURCE_PROG_THREAD_ENV, "1").strip() or "1"
            if raw not in ("0", "1"):
                raise ValueError(f"{GEN_SOURCE_PROG_THREAD_ENV} must be 0 or 1, got {raw!r}")
            prog_thread = raw == "1"
        self.prog_thread = bool(prog_thread)
        self.dram = [(int(a), int(n)) for a, n in dram]
        self.regions = {str(g): [[int(x) for x in r] for r in rs] for g, rs in regions.items()}
        self.page_bytes = int(page_bytes)
        self.env = {
            "UCX_TLS": "rc,cuda_copy,self",
            "UCX_IB_GID_INDEX": str(gid_index),
            "UCX_NET_DEVICES": net_devices,
        }
        self.error: Optional[str] = None
        self.register_s: Optional[float] = None
        self._done = threading.Event()
        self._desc: Optional[dict] = None
        self._agent = None
        self._on_thread = on_thread
        try:
            self._b = binding or importlib.import_module(
                "tensorrt_llm.tensorrt_llm_transfer_agent_binding"
            )
            saved = {k: os.environ.get(k) for k in self.env}
            os.environ.update(self.env)
            try:
                self._agent = self._b.NixlTransferAgent(
                    self._b.BaseAgentConfig(
                        self.name,
                        self.prog_thread,
                        multi_thread=False,
                        use_listen_thread=False,
                        enable_telemetry=False,
                        backend_params={"num_threads": "4", "ucx_error_handling_mode": "none"},
                        rank=int(rank),
                        world_size=int(world),
                    )
                )
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        except Exception as exc:  # noqa: BLE001 - no source: this rank's pages are not readable, nothing else changes
            self._fail(exc)
            return
        if threads:
            threading.Thread(
                target=self._register, name=f"{self.name}-register", daemon=True
            ).start()
        else:
            self._register()

    def _fail(self, exc: BaseException) -> None:
        self.error = f"{type(exc).__name__}: {exc}"
        _log(
            "error",
            f"{self.name}: the NIC gen source failed ({self.error}); this rank's pages are not readable",
        )
        self._done.set()

    def _register(self) -> None:
        try:
            if self._on_thread is not None:
                self._on_thread()
            started = time.perf_counter()
            self._agent.register_memory(
                self._b.MemoryDescs(self._b.MemoryType.VRAM, [tuple(sp) for sp in self.spans])
            )
            if self.dram:
                self._agent.register_memory(
                    self._b.MemoryDescs(self._b.MemoryType.DRAM, [(a, n, 0) for a, n in self.dram])
                )
            self.register_s = round(time.perf_counter() - started, 3)
            self._desc = {
                "kind": self.kind,
                "name": self.name,
                "desc": bytes(self._agent.get_local_agent_desc().serialize()).hex(),
                "spans": self.spans,
                "regions": self.regions,
                "page_bytes": self.page_bytes,
                "register_s": self.register_s,
            }
            _log(
                "info",
                f"{self.name}: KV pool readable by the NIC, {len(self.spans)} spans of "
                f"{sum(sp[1] for sp in self.spans) / (1 << 30):.1f} GiB registered in {self.register_s:.1f} s",
            )
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)
        finally:
            self._done.set()

    def ready(self) -> bool:
        """Whether the registration ended (done or failed): `describe` answers at once then."""
        return self._done.is_set()

    def describe(self, timeout_s: float = GEN_SOURCE_WAIT_S) -> Optional[dict]:
        if not self._done.wait(timeout_s):
            self.error = self.error or f"the registration did not finish in {timeout_s:g} s"
            _log("error", f"{self.name}: {self.error}; this rank's pages are not readable")
            return None
        return self._desc

    def close(self) -> None:
        self._agent = None  # the agent and its registrations go with the process


# ---------------------------------------------------------------------------------------------------------------
# the generation rank's pool

_ACTIVE: Optional["GenPool"] = None


def active() -> Optional["GenPool"]:
    """This process's generation pool, else None (the V2 scheduler's deficit report and stall summary use it)."""
    return _ACTIVE


@dataclasses.dataclass(eq=False)
class _Task:
    """One `precopy_plan` task: blocks [first, first + count) into a grain run list of this machine's arena."""

    tid: int
    version: int
    req: "_Req"
    first: int
    count: int
    machine: str
    numa: int
    runs: List[List[int]]
    dsts: Optional[np.ndarray] = None
    srcs: Optional[np.ndarray] = None
    sizes: Optional[np.ndarray] = None
    #: planned (no copy arrays yet) | queued | issued (every page handed to a batch) | copied (every copy ran,
    #: `copied` queued) | done (landed) | dead (retired: refused, failed, the request lost)
    state: str = "planned"
    next_page: int = 0  # pages handed to batches
    ran_pages: int = 0  # pages whose batch ran
    inflight: int = 0  # batch pieces of it not run yet
    qver: int = 0  # the current heap entry
    owe_drained: bool = False  # retired with copies in flight: `drained` once they ran


@dataclasses.dataclass(eq=False)
class _Req:
    rid: int
    urid: str
    request: Any
    kvm: Any
    cache: Any  # the KV cache object of the hand-off (the audit compares identity)
    blocks: int
    pages: (
        np.ndarray
    )  # page slot of each prompt full block, full-attention group (this rank's page table)
    gen: List[Any]
    handed_at: float
    finish_at: float = 0.0
    short: bool = False
    #: live (decoding) | held (ended, pages kept) | lost (the pool gave it up / it gave the pool up) | released
    state: str = "live"
    blocks_state: Optional[np.ndarray] = None
    tasks: Dict[int, _Task] = dataclasses.field(default_factory=dict)
    planned_all: bool = (
        False  # a plan answer had nothing left: blocks in no task are not this rank's
    )
    started: bool = False  # its first `precopy_plan` went out (the schedule is no longer consulted)
    more: bool = False  # the last plan left pages: asked again once its copies ran
    asking: bool = False
    ask_at: Optional[float] = (
        None  # when its one due `precopy_plan` ask is (None: none is due; `_ask_locked`)
    )
    ask_token: int = (
        0  # that ask's number: a queued ask with another one was replaced by an earlier ask
    )
    backoff: float = 0.0
    inflight: int = 0  # batch pieces reading its pages, not run yet
    taken: bool = False
    ended_at: Optional[float] = None
    ended_tick: int = -1  # the pool's tick count at its `take` (RELEASE_AFTER_TICKS)
    reason: str = ""
    queued_release: bool = False
    alarmed: bool = False
    owe_drained: List[int] = dataclasses.field(
        default_factory=list
    )  # lost with copies in flight: tasks to drain
    lost_sent: bool = False
    held_now: int = 0  # its pages counted as held (its blocks, less those released while held)
    landed: int = 0  # blocks whose landing this rank was told (ok)
    landed_at_end: int = -1  # `landed` when its decode ended (-1: not ended / not counted)
    released: Optional[np.ndarray] = (
        None  # blocks whose pages were released while held (release_block_pages)
    )
    release_queued: bool = False
    release_failed: bool = False
    partial: bool = False  # some of its pages were released while held
    generation: int = (
        0  # the unit's number on this rank, from `take` (its pages are immutable from then on)
    )
    named: Optional[dict] = None  # the pages the first gen_end names, until an answer heard them
    named_pages: int = 0  # how many of them are readable here (counted once, in numpy, at `take`)
    #: pull_lazy, while held: {pool group: pages} its cache keeps besides its prompt blocks (its decode's own
    #: full-attention pages, its window pages unless given back): they all go only when it is released whole
    extra: Optional[Dict[int, int]] = None
    windows: Optional[List[Tuple[int, int, int]]] = (
        None  # pull_lazy: its window groups to give back (post hold)
    )
    slot_released: bool = (
        False  # its IndexMapper slot went back (post hold: `_post_hold_slots`, once)
    )
    row_tick: Optional[int] = (
        None  # KEEP_ENV: the tick its oldest release row not acted on yet came
    )
    budget_deferred: bool = (
        False  # its hold ended and the close budget left it for a later step at least once
    )
    #: the copy path broke while it was held with named (readable) pages: given up (`lost` sent) but kept until the
    #: directory's release rows come (they wait for its gen readers, I16) -- when, by this rank's clock
    break_kept_at: Optional[float] = None
    #: per block, when the pool came to have it elsewhere (NaN: not yet) and how: 1 landed, 2 moved (LAG_KINDS)
    freeable_at: Optional[np.ndarray] = None
    freeable_kind: Optional[np.ndarray] = None

    def pending(self) -> int:
        """Blocks the pool may still need from this rank."""
        return int(np.count_nonzero(self.blocks_state != DONE))


@dataclasses.dataclass
class _LostWait:
    """LOST_ACK_ENV: a request this rank gave up, its `lost` not answered yet. Its pages stay until the answer, or
    until `at` + lost_hold_s: registered and taken, through `_releasable_locked`; else held at its `take` (`request`)
    and handed back by `release_ready`."""

    urid: str
    at: float  # when it was given up (this rank's clock)
    request: Any = None


class GenPool:
    """A generation rank's pool (see the module doc). Executor thread: `on_received`, `take`, `release_ready`,
    `report_deficit`, `holds_pages`, `stall_summary`, `close`. With `threads=False` a test runs the pool thread's
    work (`pump`) and the data path's (`pump_copies`) itself.

    `directory`: GenDirectory (over the directory client or a stand-in); `layout`: this rank's PoolLayout; `fa_regions`:
    (base, stride, size) of each device region of the full-attention group; `arenas`: remote.RemoteArenas with this
    machine's arena set (the only one written); `copier`: remote.BatchCopier on this rank's pre-copy stream (no
    `limits`: it must never sleep), under the default data path, D2HPush; `path`: another data path with D2HPush's
    calls; `gen`: (instance name, instance rank) as the context side's hand-off names this rank; `copy_thread_init`
    (the copy thread's first call: its CUDA device) and `copy_sync` (waits for the copy stream: a failed batch's
    drain) go to D2HPush; `release_budget_s`: RELEASE_BUDGET_ENV (0: off), `close_s_per_block` its prediction until
    measured; `ablate` (tests only): GEN_ABLATIONS switched off; `fit_need`: FIT_NEED_ENV (pull_lazy only);
    `lost_ack`: LOST_ACK_ENV; `keep_flow`, `keep_flow_tau_s`: KEEP_FLOW_ENV and KEEP_FLOW_TAU_S_ENV (with
    `keep_on_gen` in pull_lazy only: the room reports' D and G); `pad_release`: KEEP_PAD_RELEASE_ENV (the same)."""

    def __init__(
        self,
        *,
        directory,
        layout: PoolLayout,
        fa_regions: Sequence[Tuple[int, int, int]],
        machine: str,
        gen: Tuple[str, int],
        arenas,
        copier: BatchCopier,
        quota_gibps: float = 2.5,
        lead_s: float = 1.5,
        tunables: Optional[GenTunables] = None,
        threads: bool = True,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        strict: bool = False,
        on_close: Optional[Callable[[], None]] = None,
        path=None,
        pool_pages: int = 0,
        source=None,
        source_error: Optional[str] = None,
        spans_now: Optional[Callable[[], List[List[int]]]] = None,
        step_log: Optional[StepLog] = None,
        step_times: Optional[Callable[[], Tuple[int, Optional[float], Optional[float]]]] = None,
        writeback: str = "d2h",
        groups: Optional[PoolGroups] = None,
        release_window: bool = False,
        in_flight: Optional[Callable[[], Any]] = None,
        copy_thread_init: Optional[Callable[[], None]] = None,
        copy_sync: Optional[Callable[[], None]] = None,
        release_budget_s: float = 0.0,
        close_s_per_block: float = CLOSE_S_PER_BLOCK,
        ablate: Sequence[str] = (),
        fit_need: bool = False,
        lost_ack: bool = False,
        idle_reserve_tokens: int = IDLE_RESERVE_TOKENS,
        pad_takeovers: Optional[Callable[[], int]] = None,
        keep_on_gen: bool = False,
        keep_flow: bool = False,
        keep_flow_tau_s: float = KEEP_FLOW_TAU_S,
        pad_release: bool = False,
        keep_budget: bool = False,
    ):
        self.directory = directory
        self.layout = layout
        self.machine = str(machine)
        self.gen = (str(gen[0]), int(gen[1]))
        self.arenas = arenas
        self.tun = tunables or GenTunables()
        self.lead_s = float(lead_s)
        self.strict = bool(strict)
        self._clock = clock
        self._wall = wall  # the quiet windows' clock: the same on every rank of an instance
        self._on_close = on_close
        self.tokens_per_block = int(layout.tokens_per_block)
        self.fa_group = int(layout.fa_groups[0])
        self.template = CopyTemplate.of(fa_regions)
        page_bytes = layout.group(self.fa_group).page_bytes
        if self.template.page_bytes != page_bytes:
            raise ValueError(
                f"the full-attention regions add up to {self.template.page_bytes} B, the layout's page "
                f"is {page_bytes} B"
            )
        self.page_bytes = page_bytes
        self.model = DecodeModel(step_s=self.tun.step_s)
        self.path = (
            path
            if path is not None
            else D2HPush(
                copier,
                arenas,
                self.template,
                name=f"kvpool-gen-copy-{self.gen[1]}",
                threads=threads,
                on_thread=copy_thread_init,
                sync=copy_sync,
            )
        )
        self._copy_broken: Optional[str] = (
            None  # why the copy path is broken (ISSUE_FAIL_MAX); None: it copies
        )
        self._issue_fail_run = 0  # failed batches since the last one that ran
        self._undrained = (
            False  # a failed batch's stream could not be drained: no drain is reported from now on
        )
        self._batch_cap = int(self.path.batch_pages)
        # The per-step quota: the fallback (the same on every rank) until a plan answer brings an epoch.
        self._quota_bps = float(quota_gibps) * (
            1 << 30
        )  # the rate: the schedule and the short-decode check only
        self._quota_epoch = 0
        self._quota_bytes = self._quota_bps * self.tun.step_s
        self._quota_next: Optional[Tuple[int, int, Optional[Tuple[float, float, float]]]] = (
            None  # (epoch, bytes,
        )
        #: quiet) answered, applied at the next tick
        self._quiet: Optional[Tuple[float, float, float]] = (
            None  # (period_s, quiet_s, t0) of the epoch held
        )
        self._step_quiet = False  # this step's quota is 0
        self._prev_window: Optional[Tuple[int, bool]] = (
            None  # (window, quiet) of the step now running
        )
        self._window: Optional[list] = None  # [window, active steps, quiet steps] being measured
        self._windows: Deque[list] = deque(
            maxlen=MAX_WINDOWS
        )  # completed, not reported yet (under the lock)
        self._step_pages = step_pages(self._quota_bytes, page_bytes, self._batch_cap)
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._reqs: Dict[int, _Req] = {}
        self._by_urid: Dict[str, _Req] = {}
        self._held: Dict[int, _Req] = {}
        self._ready: Deque[_Req] = deque()
        self._done_rids: "OrderedDict[int, None]" = (
            OrderedDict()
        )  # ended here: `take` frees them as usual
        self._lost_sent: "OrderedDict[str, None]" = OrderedDict()
        #: LOST_ACK_ENV: rid -> its unanswered `lost` (oldest first), and rids by urid (the answer names the urid);
        #: the requests held at their take whose wait ended, for `release_ready`
        self._lost_wait: "OrderedDict[int, _LostWait]" = OrderedDict()
        self._lost_rid: Dict[str, int] = {}
        self._lost_ready: List[Any] = []
        self._heap: List[tuple] = []  # (prio, seq, qver, task): queued copies
        self._due: List[tuple] = []  # (time, seq, kind, object): the pool thread's schedule
        self._seq = itertools.count()
        self._inbox: Deque[tuple] = deque()
        self._outbox: Deque[Tuple[str, dict]] = deque()
        self._batch_open = False  # a step's batch is with the copy thread and has not run yet
        self._held_blocks = 0
        # What the gates read (the stats line): per step, held pages per mille of this rank's full-attention pool
        # (`pool_pages`, its slots; 0: unknown) and the share of the step quota handed over (non-quiet steps, %);
        # per refused-admission streak while pages were held, its steps.
        self.pool_pages = int(pool_pages)
        self._held_hist = np.zeros(1001, dtype=np.int64)
        self._use_hist = np.zeros(101, dtype=np.int64)
        self._wait_hist = np.zeros(257, dtype=np.int64)
        self._streak_held = False
        self._streak_quiet = (
            0  # quiet steps of the current refused-admission streak while pages were held
        )
        self._windows_log: Deque[list] = deque(
            maxlen=20
        )  # the last completed step windows (reported)
        self.source = source  # the gen source (NixlGenSource) or None
        # whether readers can read this rank's pages: a source whose registration is described in the hello, pieces
        # unchanged since (`spans_now`: the pool's piece map now, compared once a second)
        self.source_error = source_error or (
            getattr(source, "error", None) if source is not None else None
        )
        self.readable = source is not None and not self.source_error
        self._spans_now = spans_now
        self.step_log = step_log
        # (the executor's iteration, its latest host step ms, its latest device step ms); without it: this pool's tick
        # count and the step it measured
        self._step_times = step_times
        self._ticks = 0
        self._last_dt: Optional[float] = None
        self._d2h_1s: Deque[Tuple[float, int]] = deque()
        self._d2h_10s: Deque[Tuple[float, int]] = deque()
        self._d2h_sums = [0, 0]
        self._pool_windows: Deque[Tuple[List[float], List[float]]] = deque(maxlen=POOLED_WINDOWS)
        self._pooled: Optional[dict] = None  # the pooled p99s, sent with each step_windows report
        self._generations = itertools.count(1)
        self._release_q: Deque[_Req] = (
            deque()
        )  # held requests with blocks the pool no longer needs (under the lock)
        self._partial_ok = True  # until a cache without release_block_pages is seen
        # the close budget (RELEASE_BUDGET_ENV): the executor thread's seconds a step for closes and partial releases
        # (0: off), the close time a block it predicts with (the median of the measured steps once there are some),
        # what this step's partial releases took, and the blocks the last `release_ready` handed back
        self.release_budget_s = max(0.0, float(release_budget_s))
        self._close_floor = max(
            1e-9, float(close_s_per_block)
        )  # (never 0: a partial release's fit divides by it)
        self._close_s_per_block = self._close_floor
        self._step_close_s = (
            0.0  # the step's closes, as the executor measured them (`note_close_work`)
        )
        self._step_open = (
            False  # a step's release work is being counted (recorded at the next tick)
        )
        self._work_hist = np.zeros(
            STEP_MS_BINS + 1, dtype=np.int64
        )  # steps by their release work (0.1 ms bins)
        self._work_ms_max = 0.0
        self._blocks_closed = 0  # blocks handed back for their closes, in all and the most a step
        self._blocks_closed_step_max = 0
        self._partial_pages_step_max = 0
        self._deferred_step_max = 0
        self.ablate = frozenset(ablate)
        #: KEEP_BUDGET_ENV (pull / pull_lazy): room reports in pull mode too, answered with this rank's pulls in flight
        self.keep_budget = bool(keep_budget) and writeback in HOLDING_WRITEBACKS
        self._eta: List[
            Tuple[int, float]
        ] = []  # ... their (pages, expected landing by this clock), the last answer's
        self._eta_at: Optional[float] = None
        #: FIT_NEED_ENV: py_executor's `_kv_pool_fit_need`
        self.fit_need = bool(fit_need) and (writeback == "pull_lazy" or self.keep_budget)
        self.lost_ack = bool(lost_ack)  # LOST_ACK_ENV
        #: KEEP_ENV (pull / pull_lazy): every due release row at the next step, whole chains closed at once;
        #: what each step released (chains, ranges, ms), each row's wait in steps, the steps an admission waited
        self.keep_on_gen = bool(keep_on_gen) and writeback in HOLDING_WRITEBACKS
        self._keep_steps: Deque[Tuple[int, int, float]] = deque(maxlen=KEEP_SAMPLES)
        self._keep_delays: Deque[int] = deque(maxlen=KEEP_SAMPLES)
        self._keep_pending: Optional[List[float]] = (
            None  # this step's [chains, ranges, seconds], its closes to come
        )
        self._keep_ranges = 0  # ... this step's so far
        self._keep_s = 0.0
        #: the idle reserve's readout: the pad dummy's pages per pool group (pull and pull_lazy: none without groups),
        #: and the executor's count of pads its pad reserve carried
        self.idle_reserve: Dict[int, int] = (
            {}
            if groups is None
            else idle_reserve(groups, int(layout.tokens_per_block), int(idle_reserve_tokens))
        )
        self._pad_takeovers = pad_takeovers
        unknown = self.ablate - set(GEN_ABLATIONS)
        if unknown:
            raise ValueError(f"unknown gen ablations {sorted(unknown)}: {GEN_ABLATIONS}")
        # the admission side of the close budget: the pages (per pool group) of the requests it left for later, the
        # most such pages a step, this step's refused admissions' missing pages and the largest recent need
        self._deferred_pg: Dict[int, int] = {}
        self._deferred_pages_max = 0
        self._deficit_pg_step: Dict[
            int, int
        ] = {}  # refused this step (report_deficit): pool group -> pages missing
        self._step_deficit: Dict[
            int, int
        ] = {}  # ... of the step that ended (`_tick`), what release_ready covers
        self._need_pg: Dict[
            int, Tuple[float, float]
        ] = {}  # pool group -> (free + missing, when): halves in 10 s
        self._close_samples: Deque[float] = deque(maxlen=CLOSE_SAMPLES)
        self._step_spent_s = 0.0
        self._handed_blocks = 0
        self._close_ms_max = 0.0
        self._close_ms_sum = 0.0
        self._close_hist = np.zeros(
            65, dtype=np.int64
        )  # steps by their measured close ms (1 ms bins, 64: more)
        self._partial_s = 0.0  # the partial release calls' time, and their pages, in all
        self._partial_pages = 0
        #: the release lag's readout: page-weighted histograms per kind; the freeable pages held now, and samples
        self._lag_hist = {kind: np.zeros(LAG_BINS, dtype=np.int64) for kind in LAG_KINDS}
        self._unreleased = 0
        self._unreleased_max = 0
        self._unreleased_samples: Deque[int] = deque(maxlen=UNRELEASED_SAMPLES)
        self._partial_ms_max = 0.0  # one step's partial release calls, the most
        self._perf = time.perf_counter  # what times the partial releases (a test's fake)
        self._held_samples: Deque[int] = deque(maxlen=8192)
        self._deficit_step = 0
        self._deficit_streak = 0
        self._deficit_mode = False
        self._deficit_last = 0
        # pull_lazy (WRITEBACK_ENV): a finished chain stays held here as the one copy until the directory pulls it,
        # which it does when this rank's `room` reports say a pool group is below its need (see the module doc)
        if writeback not in WRITEBACKS:
            raise ValueError(f"write-back {writeback!r}: one of {WRITEBACKS}")
        self.writeback = writeback
        self.lazy = writeback == "pull_lazy"
        if self.lazy and groups is None:
            raise ValueError("pull_lazy needs this rank's GPU pool groups (its room reports)")
        self.groups = groups
        self.room = Room(groups) if self.lazy or self.keep_budget else None
        self._room_at = float("-inf")
        #: KEEP_FLOW_ENV: this rank's admitted FA bytes since the last room sample (under the lock), D and G (bytes/s)
        #: at the last one, and the directory's (E bytes/s, paused) from its last precopy_plan answer
        self.keep_flow = bool(keep_flow) and self.keep_on_gen and self.lazy
        self.keep_flow_tau_s = max(1e-3, float(keep_flow_tau_s))
        self._admit_new = 0
        self._admit_at = clock()  # (D's first interval starts with the pool)
        self._admit_bps = 0.0
        self._grow_bps = 0.0
        self._live_n = 0
        self._flow_dir: Optional[Tuple[int, bool, float]] = None
        self.pad_release = (
            bool(pad_release) and self.keep_on_gen and self.lazy
        )  # KEEP_PAD_RELEASE_ENV
        self._room_free: Dict[int, int] = {}  # pool group -> free pages at the last sample
        self._util_hist: Dict[
            int, np.ndarray
        ] = {}  # pool group -> room samples by its used share (%, 101 bins)
        self._held_extra: Dict[
            int, int
        ] = {}  # pool group -> what held requests keep besides prompt blocks (_Req)
        self._held_win_max = 0
        self._held_peak = 0  # held requests at once, the most seen
        #: HOLDING_WRITEBACKS: a held request's window pages (RELEASE_WINDOW_ENV) and IndexMapper slot go back
        self._post_hold_on = groups is not None and writeback in HOLDING_WRITEBACKS
        self.release_window = bool(release_window) and self._post_hold_on
        self._window_release_ok = self.release_window
        self._window_released: Dict[int, int] = {}  # layer group -> pages given back at holds
        self._post_hold: Deque[_Req] = (
            deque()
        )  # held, their window pages and slot not given back yet (oldest first)
        self._slot_q: Deque[_Req] = (
            deque()
        )  # ... their IndexMapper slots: every due one goes at the next step
        #: the request ids of the batch the executor launched and has not processed yet (its update_resources still
        #: resizes them); None: none to ask (tests), the lag alone
        self._in_flight = in_flight
        self._released_rids: set = (
            set()
        )  # held requests some of whose pages went back (`update_batch` leaves them out)
        # what RELEASE_WINDOW_ENV releases: the layout's window groups (target and drafter), each one the KV cache
        # manager's life cycles call a window too -- never a full-attention group
        self._window_layers: Tuple[int, ...] = ()
        odd = None
        if self._post_hold_on:
            self._window_layers = tuple(
                sorted(lg for lg in layout.window_groups if groups.layers.get(lg, (0, 0))[1])
            )
            if set(layout.window_groups) != set(groups.window_layers):
                odd = (
                    f"the layout's window groups {sorted(layout.window_groups)} are not the KV cache manager's "
                    f"{list(groups.window_layers)}"
                )
        self._slot_release_ok = True  # until a manager without release_index_slot is seen
        self._lazy_step = (
            False  # this step refused an admission the held finished requests' pages would cover
        )
        self._lazy_since: Optional[float] = None  # when the current streak of such steps began
        self._lazy_wait_s = 0.0
        self._lazy_alarmed = False
        self._closed = False
        self._stopping = False
        now = clock()
        self._audit_at = now
        self._reported = now
        self.timer: Dict[str, List[float]] = {
            k: [0, 0.0, 0.0] for k in ("on_received", "take", "release_ready")
        }
        self.counts: Dict[str, int] = {}  # what happened, by name (`report_line`, the tests)
        self._count_lock = (
            threading.Lock()
        )  # every thread counts; taken after `_lock`, never before it
        if odd is not None and self.release_window:
            self._window_release_off(odd)  # (never a group only one of them calls a window)
        if self.source_error:
            self._count("gen_source_failed")
            _log(
                "error",
                f"rank {self.gen[1]}: the gen source failed ({self.source_error}); this rank's pages are "
                "not readable by other machines",
            )
        self._pool_thread: Optional[threading.Thread] = None
        self.path.start(self)
        if threads:
            self._pool_thread = threading.Thread(
                target=self._pool_loop, name=f"kvpool-gen-{self.gen[1]}", daemon=True
            )
            self._pool_thread.start()

    @property
    def step_pages_now(self) -> int:
        """Pages one decode step may pre-copy now: the per-step quota, the same on every rank of an instance."""
        return self._step_pages

    @property
    def quota_epoch(self) -> int:
        """The directory's quota epoch this rank applies now (0: the fallback)."""
        return self._quota_epoch

    # ---- small helpers ----

    def _count(self, key: str, n: int = 1) -> int:
        with self._count_lock:
            value = self.counts[key] = self.counts.get(key, 0) + n
        return value

    def _time(self, name: str, started: float) -> None:
        us = (time.perf_counter() - started) * 1e6
        t = self.timer[name]
        t[0] += 1
        t[1] += us
        t[2] = max(t[2], us)

    def _schedule_locked(self, at: float, kind: str, obj) -> None:
        heapq.heappush(self._due, (float(at), next(self._seq), kind, obj))
        self._cv.notify_all()

    def _ask_locked(self, st: _Req, at: float) -> None:
        """A `precopy_plan` ask for `st` at `at`. A request has at most one ask due, the earliest one asked for: an
        ask's answer schedules whatever has to follow it (the next check; a re-ask after wait, backoff or its copies),
        so a later one besides it would only start a second chain of asks. The one not kept is counted as folded;
        a queued one an earlier ask replaced is skipped when it comes due."""
        at = float(at)
        if st.ask_at is not None:
            self._count("plan_asks_folded")
            if st.ask_at <= at:
                return
        st.ask_token += 1
        st.ask_at = at
        self._schedule_locked(at, "ask", (st, st.ask_token))

    def _violation(self, what: str) -> None:
        n = self._count("audit_violations")
        if self.strict:
            raise AssertionError(f"kv-pool gen free-path audit: {what}")
        _warn(n, f"rank {self.gen[1]} free-path audit: {what}", "error")

    @staticmethod
    def _kv_cache(kv_cache_manager, rid: int):
        kv_cache_map = getattr(kv_cache_manager, "kv_cache_map", None)
        return kv_cache_map.get(rid) if kv_cache_map is not None else None

    def _fa_pages(self, cache, blocks: int) -> Optional[np.ndarray]:
        """Page slots of blocks [0, blocks) of the full-attention group (a copy: the view dies with the cache), or
        None if the cache has fewer or unset ones."""
        if cache is None:
            return None
        view = np.asarray(cache.get_base_page_indices(self.fa_group))
        if view.shape[0] < blocks:
            return None
        pages = view[:blocks].astype(np.int64)
        return None if blocks and pages.min() < 0 else pages

    # ---- the executor thread ----

    def on_received(self, request, kv_cache_manager) -> None:
        """A generation request's prompt KV arrived: its full blocks' page slots are registered for the pre-copy."""
        started = time.perf_counter()
        try:
            if self._closed:
                return
            if is_dummy(request):
                self._count("received_dummy")
                return
            if getattr(request, "is_generation_only_request", False) is not True:
                return
            rid = int(request.py_request_id)
            if rid in self._reqs:
                return
            if (
                self._copy_broken is not None
            ):  # nothing would pre-copy it: the directory voids its unit now
                self._count("not_pooled_copy_path_broken")
                with self._lock:
                    self._note_done_locked(rid)
                    self._lost_wait_locked(rid, pool_rid(request))
                self._queue_lost(pool_rid(request), "copy_path_broken")
                return
            blocks = int(getattr(request, "py_prompt_len", 0) or 0) // self.tokens_per_block
            if blocks <= 0:
                self._count("empty_prompt")
                return
            cache = self._kv_cache(kv_cache_manager, rid)
            pages = self._fa_pages(cache, blocks)
            urid = pool_rid(request)
            if pages is None:
                # Nothing of it can be pre-copied: the directory hears now, not at the end (its unit is void).
                self._count("no_pages")
                with self._lock:
                    self._note_done_locked(rid)
                    self._lost_wait_locked(rid, urid)
                self._queue_lost(urid, "no_pages")
                return
            st = _Req(
                rid,
                urid,
                request,
                kv_cache_manager,
                cache,
                blocks,
                pages,
                [self.gen[0], self.gen[1], int(urid) if urid.lstrip("-").isdigit() else urid],
                self._clock(),
                blocks_state=np.zeros(blocks, dtype=np.uint8),
            )
            with self._lock:
                self._reqs[rid] = st
                self._by_urid[urid] = st
                if self.keep_flow:
                    self._admit_new += (
                        blocks * self.page_bytes
                    )  # (D: what this rank itself admitted)
                self._inbox.append(("register", st))
                self._count("received")
                self._cv.notify_all()
        finally:
            self._time("on_received", started)

    def take(self, request, kv_cache_manager) -> bool:
        """A request is being freed (`_terminate_request`). False: free its pages as usual. True: they are held
        until every block the pool needs from them landed; `release_ready` hands the request back then."""
        started = time.perf_counter()
        try:
            return self._take(request, kv_cache_manager)
        finally:
            self._time("take", started)

    def _take(self, request, kv_cache_manager) -> bool:
        rid = int(request.py_request_id)
        with self._lock:
            if rid in self._done_rids:
                w = self._lost_wait.get(rid)
                if w is None:
                    return False  # released by `release_ready`, freed at its end, or lost: freed as usual
                if (
                    w.request is None
                ):  # given up, its `lost` not answered yet: its pages wait (LOST_ACK_ENV)
                    w.request = request
                    self._count("gen_lost_held")
                return True
            st = self._reqs.get(rid)
            if st is not None and st.taken:
                return True  # still held
        reason = free_reason(request)
        if st is None:
            if reason == "dummy":
                self._count("free_dummy")
            elif getattr(request, "is_generation_only_request", False) is True:
                # Its KV never arrived whole: nothing is pre-copied; the directory must not wait for
                # it (and a hand-off that comes later is void, I8).
                self._count("free_not_received")
                with self._lock:
                    self._note_done_locked(rid)
                self._queue_lost(
                    pool_rid(request), reason if reason not in PRECOPY_REASONS else "not_received"
                )
            return False
        self._count(f"free_{reason}")
        lost = None
        if reason == "dummy":
            self._violation(f"request {rid} is a dummy but was registered")
            lost = "dummy"
        elif reason not in PRECOPY_REASONS:
            lost = reason
        else:
            current = self._fa_pages(self._kv_cache(kv_cache_manager, rid), st.blocks)
            if current is None or not np.array_equal(current, st.pages):
                self._count("pages_moved")
                lost = "pages_moved"  # what was copied from the old slots cannot be trusted to be this request's
            if reason == "finished":
                self.model.note_finish(request)
        if self.idle_reserve:
            self._idle_reserve_check(st)
        with self._lock:
            st.taken = True
            st.ended_at = self._clock()
            st.ended_tick = self._ticks
            self._unreleased += self._freeable_unreleased(
                st
            )  # (landed while it decoded: freeable from now)
            st.landed_at_end = st.landed if lost is None else -1
            st.generation = next(self._generations)
            self._count("taken")
            if lost is not None:
                self._lose_locked(st, lost)
                if not st.lost_sent:
                    self._lost_wait_locked(st.rid, st.urid)
                    if st.rid in self._lost_wait:
                        self._count("gen_lost_held")
            else:
                st.state = "held"
                self._rekey_locked(st)
            self._inbox.append(("end", st))
            self._cv.notify_all()
            if self._releasable_locked(st):
                st.named = {}  # freed now: nothing of it is readable here
                self._forget_locked(st)
                return False
            self._held[rid] = st
            self._held_peak = max(self._held_peak, len(self._held))
            st.held_now = st.blocks
            self._held_blocks += st.blocks
            self._count("held")
            # what the first gen_end names: this rank's page of every block it still holds (-1: not held here);
            # nothing while no reader can read them
            readable = st.blocks_state != DONE
            st.named = (
                {str(self.fa_group): np.where(readable, st.pages, -1).tolist()}
                if self.readable
                else {}
            )
            st.named_pages = int(np.count_nonzero(readable)) if self.readable else 0
            self._queue_release_locked(st)  # what landed during the decode goes at once
        if self._post_hold_on:
            self._after_hold(st)
        return True

    def note_fit_need(self) -> None:
        """py_executor's `_kv_pool_fit_need` (FIT_NEED_ENV): this rank reported the missing pages of a request
        fit-aware late binding left unbound (its gate's refusal went to `report_deficit`)."""
        self._count("fit_need_reports")

    def note_gen_init_hold(self, why: str) -> None:
        """The V2 scheduler's gen-init headroom gate held a request (executor thread; `why`: its refusal, which names
        the pool group short). Counted -- gen_init_holds, and gen_init_holds_held_windows / gen_init_holds_held_fa when
        held finished requests kept pages of that group then (a window group's: what pull mode once starved on)."""
        self._count("gen_init_holds")
        m = re.search(r"pool group (\d+)", str(why))
        if m is None or self.groups is None:
            return
        pg = int(m.group(1))
        with self._lock:
            held_windows = pg in self.groups.win and self._held_extra.get(pg, 0) > 0
            held_fa = pg == self.groups.fa and self._held_blocks > 0
        if held_windows:
            self._count("gen_init_holds_held_windows")
        if held_fa:
            self._count("gen_init_holds_held_fa")

    def _after_hold(self, st: _Req) -> None:
        """pull / pull_lazy, a finished request just held (executor thread): what its cache keeps besides its prompt
        blocks, per pool group -- its decode's own full-attention pages and its window pages, which all go only when
        it is released whole -- and, with RELEASE_WINDOW_ENV, the pages of every window layer group (target and
        drafter) given back now; its full-attention pages stay held. Then its IndexMapper slot (its row of the batched
        page table, KVCacheManagerV2.release_index_slot) goes back: a held cache is never scheduled again, its page
        indices stay its own (get_base_page_indices) and every reader of its pages -- the gen_reads, the pulls --
        takes the pages the first gen_end named, never that row."""
        extra: Dict[int, int] = {}
        windows: List[Tuple[int, int, int]] = []
        for lg, (pg, _window) in sorted(self.groups.layers.items()):
            try:
                view = np.asarray(st.cache.get_base_page_indices(lg))
            except Exception:  # noqa: BLE001 - a layer group this cache does not have keeps nothing
                continue
            pages = int(np.count_nonzero(view >= 0)) - (st.blocks if lg == self.fa_group else 0)
            if pages > 0:
                extra[pg] = extra.get(pg, 0) + pages
                if lg in self._window_layers:
                    windows.append((lg, pg, int(view.shape[0])))
        with self._lock:
            if self._held.get(st.rid) is not st:
                return
            st.extra = extra
            st.windows = windows
            for pg, n in extra.items():
                self._held_extra[pg] = self._held_extra.get(pg, 0) + n
            self._held_win_max = max(
                self._held_win_max, sum(self._held_extra.get(pg, 0) for pg in self.groups.win)
            )
            self._post_hold.append(
                st
            )  # its window pages and its slot, once its cache's last resize is past
            self._slot_q.append(st)

    def _busy_rids(self) -> Any:
        """The request ids the executor's launched, unprocessed batch holds (its update_resources resizes them)."""
        if self._in_flight is None:
            return ()
        try:
            return self._in_flight()
        except Exception as exc:  # noqa: BLE001 - unknown: nothing is released this step
            n = self._count("in_flight_errors")
            _warn(n, f"rank {self.gen[1]}: the executor's batch in flight could not be read: {exc}")
            return None

    def _post_hold_releases(self) -> None:
        """pull / pull_lazy, every step (executor thread): the held requests whose take is RELEASE_AFTER_TICKS ticks
        old and that no unprocessed batch holds -- their caches' last update_resources is past. First their IndexMapper
        slots, every one due (`_post_hold_slots`); then their window pages (RELEASE_WINDOW_ENV), oldest first, at most
        MAX_RELEASES requests a step -- with the close budget at least one, then only while the step's release work is
        under it (each one timed)."""
        with self._lock:
            due = any(
                q and self._ticks - q[0].ended_tick >= RELEASE_AFTER_TICKS
                for q in (self._slot_q, self._post_hold)
            )
        if not due:
            return
        busy = self._busy_rids()
        if busy is None:
            return
        self._post_hold_slots(busy)
        done, budget = 0, self.release_budget_s
        while done < MAX_RELEASES:
            if budget and done and self._step_spent_s >= budget:
                self._count(
                    "release_budget_post_hold_deferred"
                )  # the step's budget is used: the rest next step
                return
            with self._lock:
                if (
                    not self._post_hold
                    or self._ticks - self._post_hold[0].ended_tick < RELEASE_AFTER_TICKS
                ):
                    return
                if (
                    self._post_hold[0].rid in busy
                ):  # a batch still resizes it: next step (the queue keeps its order)
                    self._count("release_deferred_in_flight")
                    return
                st = self._post_hold.popleft()
                if self._held.get(st.rid) is not st or st.state != "held":
                    continue  # released or lost meanwhile: its cache is closed, or about to be
                windows, st.windows = st.windows, None
            done += 1
            extra = dict(st.extra or {})
            started = self._perf()
            if windows and self._window_release_ok:
                self._release_windows(st, windows, extra)
            if (
                not st.slot_released
            ):  # (`_post_hold_slots` gave it back already, unless it was not there)
                self._release_slot(st)
            self._step_spent_s += self._perf() - started
            with self._lock:
                if self._held.get(st.rid) is st and st.extra is not None:
                    for pg, n in st.extra.items():
                        self._held_extra[pg] = self._held_extra.get(pg, 0) - n + extra.get(pg, 0)
                    st.extra = extra

    def _post_hold_slots(self, busy) -> None:
        """The IndexMapper slots of every held request due this step (RELEASE_AFTER_TICKS ticks past its take, no
        unprocessed batch holding it), oldest first -- all of them, outside MAX_RELEASES and the close budget: each is
        O(pools) (KVCacheManagerV2.release_index_slot), and a burst of finished chains held at once must not keep the
        rows a receive needs (the mapper has 2 x max_num_sequences: a full one makes _create_kv_cache refuse, the
        receive waits). One that a batch still resizes waits for the next step, in its place; one released or lost
        meanwhile is passed by."""
        later: List[_Req] = []
        while True:
            with self._lock:
                if (
                    not self._slot_q
                    or self._ticks - self._slot_q[0].ended_tick < RELEASE_AFTER_TICKS
                ):
                    break
                st = self._slot_q.popleft()
                if st.slot_released or self._held.get(st.rid) is not st or st.state != "held":
                    continue
                if st.rid in busy:
                    later.append(st)
                    continue
            self._release_slot(st)
        if later:
            with self._lock:
                self._slot_q.extendleft(reversed(later))

    def _release_windows(
        self, st: _Req, windows: List[Tuple[int, int, int]], extra: Dict[int, int]
    ) -> None:
        """RELEASE_WINDOW_ENV: release_block_pages(window layer group, 0, its blocks) for each of `windows` ((layer
        group, pool group, blocks)); never a full-attention group. Its commits are stopped first (the binding refuses
        a window release before: no later commit may publish a block without its window page; on a generation rank
        they were stopped at admission already, so this changes nothing). A cache without the calls, or one that
        refuses -- an older binding, or a group whose scratch slots are in use -- turns it
        off for the process."""
        release, stop = (
            getattr(st.cache, name, None) for name in ("release_block_pages", "stop_committing")
        )
        if release is None or stop is None:
            self._window_release_off("the KV cache has no release_block_pages / stop_committing")
            return
        try:
            stop()
        except Exception as exc:  # noqa: BLE001 - its window pages stay held until its release, as without it
            self._window_release_off(
                f"stop_committing() of request {st.rid} failed: {type(exc).__name__}: {exc}"
            )
            return
        for lg, pg, blocks in windows:
            try:
                pages = int(release(lg, 0, blocks))
            except Exception as exc:  # noqa: BLE001 - its window pages stay held until its release, as without it
                self._window_release_off(
                    f"release_block_pages({lg}, 0, {blocks}) of request {st.rid} refused: "
                    f"{type(exc).__name__}: {exc}"
                )
                return
            extra[pg] = max(0, extra.get(pg, 0) - pages)
            self._window_released[lg] = self._window_released.get(lg, 0) + pages
            with self._lock:
                self._released_rids.add(st.rid)
            self._count("window_release_pages", pages)
        self._count("window_release_requests")

    def _release_slot(self, st: _Req) -> None:
        """pull / pull_lazy: a held request's IndexMapper slot back to its manager (see `_after_hold`), counted
        (held_index_slots_released); a manager without the call keeps it, said once. Tried once a request."""
        st.slot_released = True
        if not self._slot_release_ok:
            return
        release = getattr(st.kvm, "release_index_slot", None)
        if release is None:
            self._slot_release_ok = False
            self._count("index_slot_release_unsupported")
            _log(
                "info",
                f"rank {self.gen[1]}: the KV cache manager has no release_index_slot: a held request keeps "
                "its row of the batched page table until it is released",
            )
            return
        try:
            release(st.rid)
        except Exception as exc:  # noqa: BLE001 - it keeps its row until its release, counted
            n = self._count("index_slot_release_errors")
            _warn(
                n,
                f"rank {self.gen[1]}: release_index_slot({st.rid}) failed: {type(exc).__name__}: {exc}",
            )
            return
        self._count("held_index_slots_released")

    def _window_release_off(self, why: str) -> None:
        self._window_release_ok = False
        self._count("window_release_refused")
        _log(
            "warning",
            f"rank {self.gen[1]}: {RELEASE_WINDOW_ENV}=1 but {why}: held finished requests keep their "
            "window pages until they are released whole (counted as window_release_refused, logged once)",
        )

    def release_ready(self) -> List[Any]:
        """Once per iteration: the step's tick, at most one step's quota of copies handed to the copy thread, and the
        requests whose holds ended (terminate each: `take` declines it once; then `note_close_work`) -- with the close
        budget, oldest first while their predicted closes fit the step's budget, at least one."""
        started = time.perf_counter()
        now = self._clock()
        self._tick(now)
        self._end_step()
        if self.keep_on_gen:
            self._keep_flush()
        if self._release_q:
            self._partial_releases()
        if self._post_hold or self._slot_q:
            self._post_hold_releases()
        if self.room is not None and now - self._room_at >= ROOM_GAP_S:
            self._room_at = now
            self._room_tick(now)
        out = []
        pieces = None
        with self._lock:
            if self._lost_wait:
                self._expire_lost_waits_locked(now)
            if self._lost_ready:
                out.extend(self._lost_ready)
                self._count("gen_lost_released", len(self._lost_ready))
                self._lost_ready = []
            if (
                not self._batch_open
                and not self._closed
                and not self._step_quiet
                and self._copy_broken is None
            ):
                pieces = self._take_pieces_locked()
                if pieces:
                    self._batch_open = True
            budget, spent, handed = (
                (0.0 if self.keep_on_gen else self.release_budget_s),
                self._step_spent_s,
                0,
            )
            chains = 0
            need = {
                pg: n for pg, n in self._step_deficit.items() if n > 0
            }  # this step's refusals, not covered yet
            refused = bool(need)
            short: Optional[Dict[int, int]] = (
                None  # the recent admission need not free now (when a deferral looms)
            )
            given: Dict[int, int] = {}  # what this step handed back so far, per pool group
            while self._ready:
                st = self._ready[0]
                if st.state == "released":
                    self._ready.popleft()
                    continue
                blocks = self._close_blocks(st)
                cost = blocks * self._close_s_per_block
                gives = self._frees_locked(st)
                if budget and out and spent + cost > budget:
                    # the step's close budget is used: the rest go at the next steps, oldest first -- unless an
                    # admission waits for pages this one gives back (refused this step, or the recent need is not
                    # free): then it goes now, as far as that need, never a deferral that keeps an admission waiting
                    if "admission_override_off" in self.ablate:
                        break
                    if need and self._covers(gives, need):
                        self._count("release_budget_admission_override")
                    else:
                        if short is None:
                            short = self._short_of_need(given)
                        if not (short and self._covers(gives, short)):
                            break
                        self._count("release_budget_need_override")
                self._ready.popleft()
                spent += cost
                handed += blocks
                for pg, n in gives.items():
                    given[pg] = given.get(pg, 0) + n
                    for left in (need, short or {}):
                        if pg in left:
                            left[pg] -= n
                        elif pg == -1:
                            for k in left:
                                left[k] -= n
                if self.keep_on_gen:
                    chains += 1
                    if st.row_tick is not None:
                        self._keep_delays.append(self._ticks - st.row_tick)
                        st.row_tick = None
                self._forget_locked(st)
                self._count("released")
                out.append(st.request)
            if self.keep_on_gen:
                if chains or self._keep_ranges:
                    self._keep_pending = [chains, self._keep_ranges, self._keep_s]
                if refused:
                    self._count("keep_need_steps")  # an admission was refused this step
                    if any(n > 0 for n in need.values()) and (
                        self._ready
                        or any(
                            self._ticks - q.ended_tick >= RELEASE_AFTER_TICKS and not q.inflight
                            for q in self._release_q
                        )
                    ):
                        self._count(
                            "keep_need_deferred_steps"
                        )  # ... uncovered, a due release waiting: never so
                self._keep_ranges, self._keep_s = 0, 0.0
            self._handed_blocks = handed
            self._blocks_closed += handed
            self._blocks_closed_step_max = max(self._blocks_closed_step_max, handed)
            self._deferred_pg = {}
            if self._ready:
                self._defer_ready_locked()
                if (
                    need
                    and self._deferred_pg
                    and self._covers(self._deferred_pg, {pg: n for pg, n in need.items() if n > 0})
                ):
                    self._count(
                        "admission_deferred_steps"
                    )  # an admission refused and its pages still deferred
            self._held_samples.append(self._held_blocks)
            self._unreleased_samples.append(self._unreleased)
            if self.pool_pages > 0:
                self._held_hist[min(1000, self._held_blocks * 1000 // self.pool_pages)] += 1
            if not self._step_quiet:
                handed = sum(hi - lo for _, lo, hi in pieces) if pieces else 0
                self._use_hist[min(100, handed * 100 // max(1, self._step_pages))] += 1
        if pieces:
            self.path.submit(pieces)
        if self.step_log is not None:
            self._log_step(now, pieces)
        if now - self._audit_at >= AUDIT_PERIOD_S:
            self._audit_at = now
            self._audit(now)
        if now - self._reported >= REPORT_INTERVAL_S:
            self._reported = now
            self._report()
        self._time("release_ready", started)
        return out

    @staticmethod
    def _close_blocks(st: _Req) -> int:
        """The blocks a release of `st` closes: a held request's cache's (prompt and decode; its cache is open), else
        -- lost (its cache may be another one by now), or a cache without the property -- its prompt's full blocks."""
        if st.state == "held":
            try:
                return max(1, int(st.cache.num_blocks))
            except Exception:  # noqa: BLE001 - a cache without the property (a stand-in): its prompt's blocks
                pass
        return max(1, int(st.blocks))

    def _defer_ready_locked(self) -> None:
        """The requests whose holds ended and that the close budget left for later (still held, oldest first)."""
        waiting = [st for st in self._ready if st.state != "released"]
        if not waiting:
            return
        self._count("release_budget_steps")
        self._count("release_budget_deferred", len(waiting))
        self._deferred_step_max = max(self._deferred_step_max, len(waiting))
        self._deferred_pg, _ = self._ready_frees_locked(waiting)
        self._deferred_pages_max = max(self._deferred_pages_max, self._deferred_fa())
        first = [st for st in waiting if not st.budget_deferred]
        for st in first:
            st.budget_deferred = True
        if first:
            self._count("release_budget_deferred_requests", len(first))

    def _frees_locked(self, st: _Req) -> Dict[int, int]:
        """The pages per GPU pool group a release of `st` gives back: its full-attention pages the pool held (its
        prompt blocks not released early) and what its cache keeps besides them (its decode's pages, its window pages
        unless given back at its hold); without pool groups (d2h) its held pages, as pool group -1 (any group)."""
        if self.groups is None:
            return {-1: max(1, int(st.held_now or st.blocks))}
        out = {self.groups.fa: int(st.held_now)}
        for pg, n in (st.extra or {}).items():
            out[pg] = out.get(pg, 0) + int(n)
        return {pg: n for pg, n in out.items() if n > 0}

    def _ready_frees_locked(self, sts=None) -> Tuple[Dict[int, int], int]:
        """What the requests whose holds ended (all of `_ready`, or `sts`) give back, per pool group, and how many."""
        out: Dict[int, int] = {}
        n = 0
        for st in self._ready if sts is None else sts:
            if st.state == "released":
                continue
            n += 1
            for pg, k in self._frees_locked(st).items():
                out[pg] = out.get(pg, 0) + k
        return out, n

    @staticmethod
    def _covers(gives: Mapping[int, int], need: Mapping[int, int]) -> bool:
        """Whether pages of `gives` go to a pool group `need` still misses (-1: any group)."""
        return any(
            n > 0 and (need.get(pg, 0) > 0 or (pg == -1 and any(v > 0 for v in need.values())))
            for pg, n in gives.items()
        )

    def _need_now(self, pg: int, now: float) -> float:
        pages, at = self._need_pg.get(pg, (0.0, now))
        return pages * 0.5 ** (max(0.0, now - at) / NEED_HALF_LIFE_S) if pages else 0.0

    def _short_of_need(self, given: Mapping[int, int]) -> Dict[int, int]:
        """Per pool group, how many pages the recent refused admissions' need (free + missing, halved every
        NEED_HALF_LIFE_S) exceeds the free pages now and what this step handed back (`given`; one native call; only
        when the budget would defer and some admission was refused lately; {} without pool groups)."""
        now = self._clock()
        need = {pg: self._need_now(pg, now) for pg in self._need_pg}
        need = {pg: v for pg, v in need.items() if v >= 1.0}
        if not need or self.groups is None:
            return {}
        try:
            stats = self.groups.stats()
        except Exception:  # noqa: BLE001 - unknown: no override for it (the refusals' own override still holds)
            return {}
        out = {}
        for pg, v in need.items():
            free = int(stats.get(pg, (0, 0))[1]) + int(given.get(pg, 0)) + int(given.get(-1, 0))
            if v > free:
                out[pg] = int(math.ceil(v - free))
        return out

    def _held_split_locked(self) -> Tuple[int, int]:
        """The held prompt pages (`_held_blocks`) split: (those of requests whose holds go on -- blocks the pool still
        needs from this rank, awaiting their pulls or pre-copies --, those of requests whose holds ended and that wait
        for their close: the close budget deferred them, or this step has not released them yet)."""
        closing = sum(
            st.held_now
            for st in self._ready
            if st.state != "released" and self._held.get(st.rid) is st
        )
        return self._held_blocks - closing, closing

    def held_kv_tokens(self) -> int:
        """The full-attention KV this rank's held finished requests keep (their prompt blocks not released yet,
        `_held_blocks`, and their decode's own pages, `_held_extra` of the FA group -- the room report's
        held_finished_pages), x tokens_per_block: pages no decode can use until they go -- in pull mode awaiting their
        pulls, in pull_lazy kept (keep_on_gen: until the watermark takes them or a next turn takes them over), in
        either awaiting their close. The attention-DP router's held-KV key counts them (adp_router
        TLLM_ADP_ROUTE_HELD_POOL). O(1), no lock (two reads)."""
        extra = self._held_extra.get(self.groups.fa, 0) if self.groups is not None else 0
        return (self._held_blocks + extra) * self.tokens_per_block

    def _deferred_fa(self) -> int:
        """The full-attention pages (any group without pool groups) of the releases deferred now."""
        key = self.groups.fa if self.groups is not None else -1
        return int(self._deferred_pg.get(key, 0))

    def _end_step(self) -> None:
        """At a tick: the step that ended's release work -- its partial and post-hold releases and its closes as the
        executor measured them -- into the per-step histogram (steps without any too); the new step starts at 0."""
        if self._step_open:
            work = self._step_spent_s + self._step_close_s
            self._work_hist[0 if work <= 0 else min(STEP_MS_BINS, 1 + int(work * 1e4))] += 1
            self._work_ms_max = max(self._work_ms_max, work * 1e3)
        self._step_open = True
        self._step_spent_s = self._step_close_s = 0.0

    def _work_pct(self, q: float) -> float:
        """The q-th share of the steps' release work, ms: 0 for a step without any, else its 0.1 ms bin's upper edge
        (the most measured past the last bin; 0 before a step ended)."""
        n = int(self._work_hist.sum())
        if not n:
            return 0.0
        b = int(np.searchsorted(np.cumsum(self._work_hist), max(1, math.ceil(q * n))))
        return round(b / 10, 1) if b < STEP_MS_BINS else round(self._work_ms_max, 3)

    def note_close_work(self, seconds: float, deferred: bool = False) -> None:
        """py_executor's `_gen_relay_release` (executor thread): how long terminating the requests the last
        `release_ready` handed back took, `deferred` if TRTLLM_KV_DEFER_CLOSE queued their closes past the next
        launch. An inline step counts (release_close_steps; its ms into the most, the mean and the histogram on the
        stats line; release_close_over_budget past the budget) and its time a block goes into the budget's
        prediction (the median of the last CLOSE_SAMPLES); a deferred one only counts (release_close_deferred_steps):
        its closes are not in its time."""
        blocks, self._handed_blocks = self._handed_blocks, 0
        if self._keep_pending is not None and not deferred:
            self._keep_pending[2] += max(0.0, float(seconds))  # (KEEP_ENV: the step's closes)
        if blocks <= 0:
            return
        if deferred:
            self._count("release_close_deferred_steps")
            return
        seconds = max(0.0, float(seconds))
        ms = seconds * 1e3
        self._step_close_s += seconds
        self._count("release_close_steps")
        self._close_ms_sum += ms
        self._close_ms_max = max(self._close_ms_max, ms)
        self._close_hist[min(64, int(ms))] += 1
        if self.release_budget_s and seconds + self._step_spent_s > self.release_budget_s:
            self._count(
                "release_close_over_budget"
            )  # the step's closes and partial releases took more
        self._close_samples.append(seconds / blocks)
        self._close_s_per_block = max(self._close_floor, float(np.median(self._close_samples)))

    def _tick(self, now: float) -> None:
        was_quiet = self._step_quiet  # the step that just ended
        dt = self.model.tick(now)
        self._ticks += 1
        self._last_dt = dt
        if dt is not None and self._prev_window is not None:
            self._note_step(dt, *self._prev_window)
        answered = self._quota_next
        if (
            answered is not None and answered[0] > self._quota_epoch
        ):  # a new epoch: from this step on
            self._quota_epoch, self._quota_bytes, quiet = answered
            self._step_pages = step_pages(self._quota_bytes, self.page_bytes, self._batch_cap)
            self._count("quota_epochs")
            if quiet != self._quiet:
                self._close_window()  # the window of the old schedule ends here
                self._quiet = quiet
        if self._quiet is None:
            self._step_quiet, self._prev_window = False, None
        else:
            period, quiet_s, t0 = self._quiet
            since = self._wall() - t0
            window = int(since // period)
            self._step_quiet = since - window * period < quiet_s
            self._prev_window = (window, self._step_quiet)
            if self._step_quiet:
                self._count("quiet_steps")
        if self.lazy:
            self._lazy_tick(now)
        self._step_deficit, self._deficit_pg_step = self._deficit_pg_step, {}
        if (
            self._step_deficit
            and self._deferred_pg
            and self._covers(self._deferred_pg, self._step_deficit)
        ):
            self._count(
                "admission_deferred_first"
            )  # refused while pages the budget left for later would have done
        if self._deficit_step:
            self._deficit_last = self._deficit_step
            self._deficit_step = 0
            self._deficit_streak += 1
            self._count("deficit_steps")
            if self._held:
                self._streak_held = True
                self._count(
                    "admission_held_steps"
                )  # a refused admission while ended requests held pages
                if was_quiet:
                    self._streak_quiet += 1
                    self._count(
                        "admission_held_quiet_steps"
                    )  # ... in a quiet step: no copy could shorten it
            if self._deficit_streak > 1 and self._held:
                n = self._count("deficit_over_1_step")
                _warn(
                    n,
                    f"rank {self.gen[1]}: admission waited {self._deficit_streak} steps while "
                    f"{len(self._held)} ended request(s) hold {self._held_blocks} pages",
                )
        elif self._deficit_streak:
            if self._streak_held:
                self._wait_hist[min(256, self._deficit_streak)] += 1
                self._count("admission_waits")
                if self._streak_quiet:  # what the quiet windows cost while holding
                    self._count("admission_waits_in_quiet")
                    self._count("admission_waits_in_quiet_steps", self._streak_quiet)
            self._deficit_streak, self._streak_held, self._streak_quiet = 0, False, 0
            if self._deficit_mode:
                self._deficit_mode = False
                with self._lock:
                    self._inbox.append(("deficit_end",))

    def _lazy_tick(self, now: float) -> None:
        """pull_lazy: the step that just ended refused an admission the held finished requests' pages would have
        covered (`report_deficit`): it waited for their pulls, as an admission waits whenever pages are not free --
        counted (lazy_admission_held_steps; per streak lazy_admission_waits, its seconds lazy_admission_wait_s)."""
        if self._lazy_step:
            self._lazy_step = False
            self._count("lazy_admission_held_steps")
            if self._lazy_since is None:
                self._lazy_since = now
        elif self._lazy_since is not None:
            self._count("lazy_admission_waits")
            self._lazy_wait_s += now - self._lazy_since
            self._lazy_since = None
            self._lazy_alarmed = False

    def _idle_reserve_check(self, st: _Req) -> None:
        """The idle reserve's readout at `st`'s take: when no other live request is left on this rank, the pool groups
        with fewer free pages (and pages back soon) than the pad dummy's (idle_reserve_short, per group too)."""
        with self._lock:
            if any(x is not st and x.state == "live" and not x.taken for x in self._reqs.values()):
                return
            soon, _ = self._ready_frees_locked()
        try:
            stats = self.groups.stats()
        except Exception as exc:  # noqa: BLE001 - a readout never fails a take
            n = self._count("idle_reserve_stats_errors")
            _warn(
                n,
                f"rank {self.gen[1]}: the idle reserve's storage statistics failed: {type(exc).__name__}: {exc}",
            )
            return
        short = [
            pg
            for pg, want in sorted(self.idle_reserve.items())
            if pg in stats and int(stats[pg][1]) + int(soon.get(pg, 0)) < want
        ]
        if short:
            n = self._count("idle_reserve_short")
            for pg in short:
                self._count(f"idle_reserve_short_pg{pg}")
            _warn(
                n,
                f"rank {self.gen[1]}: request {st.rid} was this rank's last live request and pool group(s) "
                f"{short} have fewer free pages than the pad dummy's {self.idle_reserve} (its pad reserve carries "
                "the pad)",
            )

    def _room_tick(self, now: float) -> None:
        """pull_lazy, at most every ROOM_GAP_S (executor thread): this rank's room now (one native call), and a `room`
        report for the pool thread to send when one is due (Room.report)."""
        try:
            stats = self.groups.stats()
        except Exception as exc:  # noqa: BLE001 - the report waits for the next sample; the executor goes on
            n = self._count("room_stats_errors")
            _warn(
                n,
                f"rank {self.gen[1]}: the KV cache manager's GPU storage statistics failed: "
                f"{type(exc).__name__}: {exc}",
            )
            return
        self._room_free = {int(pg): int(free) for pg, (_, free) in stats.items()}
        for pg, (total, free) in stats.items():
            if int(total) > 0:
                hist = self._util_hist.get(int(pg))
                if hist is None:
                    hist = self._util_hist[int(pg)] = np.zeros(101, dtype=np.int64)
                hist[min(100, max(0, (int(total) - int(free)) * 100 // int(total)))] += 1
        with self._lock:
            held = dict(self._held_extra)
            held[self.groups.fa] = held.get(self.groups.fa, 0) + self._held_blocks
            finished = len(self._held)
            live = max(0, len(self._reqs) - finished)  # (registered, not held)
            if self.keep_flow:
                admitted, self._admit_new = self._admit_new, 0
                self._live_n = live
            if "room_deferred_held" not in self.ablate:
                # requests whose holds ended -- landed or given up, their closes this step or later (the close
                # budget): their pages come back by themselves, so they are free soon, never held finished chains
                # the watermark would pull for
                soon, n = self._ready_frees_locked()
                if n:
                    stats = {
                        pg: (total, min(int(total), int(free) + soon.get(pg, 0)))
                        for pg, (total, free) in stats.items()
                    }
                    for pg, k in soon.items():
                        if pg in held:
                            held[pg] = max(0, held[pg] - k)
                    finished = max(0, finished - n)
        if self.keep_flow:
            self._flow_sample(now, admitted)
        pad = self.pad_release and live == 0 and finished > 0 and self._pad_short(now, stats)
        fields = self.room.report(now, stats, held, finished)
        if fields is None:
            return
        if pad:
            fields["pad_short"] = 1
            self._count("pad_short_reports")
        if self.keep_flow:
            flow = {"admit_bps": int(self._admit_bps), "grow_bps": int(self._grow_bps)}
            fields.update(flow)
            self.room.last.update(flow)
        self._count("room_reports")
        fa_short = fields["free_pages"] < fields["need_pages"]
        if fields["win_free_pages"] < fields["win_need_pages"]:
            self._count("room_short_window" if fa_short else "room_short_window_only")
        elif fa_short:
            self._count("room_short_fa_only")
        with self._lock:
            self._outbox.append(("room", fields))
            self._cv.notify_all()

    def _pad_short(self, now: float, stats: Mapping[int, Tuple[int, int]]) -> bool:
        """KEEP_PAD_RELEASE_ENV, at a room sample of a rank with no live request and held finished chains: the pool
        groups where the pad dummy does not fit (`stats`: free pages with those back soon) take its pages as their
        need -- the room report says so (pad_short)."""
        short = False
        for pg, want in self.idle_reserve.items():
            if pg in stats and int(stats[pg][1]) < want:
                self.room.need(pg, want, now)
                short = True
        if short:
            self._count("pad_short_samples")
        return short

    def _flow_sample(self, now: float, admitted: int) -> None:
        """KEEP_FLOW_ENV, at a room sample (executor thread): D, the EWMA of this rank's admitted FA bytes a second
        over the samples' intervals (weight 1 - exp(-dt / tau)), and G, its live decodes' growth now."""
        dt = now - self._admit_at
        if dt <= 0:
            with self._lock:
                self._admit_new += admitted  # (the same instant: counted at the next sample)
            return
        self._admit_bps += (1.0 - math.exp(-dt / self.keep_flow_tau_s)) * (
            admitted / dt - self._admit_bps
        )
        self._admit_at = now
        step = max(1e-6, float(self.model.step_s))
        self._grow_bps = (
            self._live_n
            * float(self.model.tok_per_step)
            / step
            * self.page_bytes
            / max(1, self.tokens_per_block)
        )

    def _log_step(self, now: float, pieces) -> None:
        """The per-step log's line for this step (the executor thread: a few appends, a block write a second)."""
        if self._step_times is not None:
            it, host_ms, device_ms = self._step_times()
        else:
            it, host_ms, device_ms = (
                self._ticks,
                None if self._last_dt is None else 1e3 * self._last_dt,
                None,
            )
        self.step_log.tick(int(it), host_ms, device_ms)
        if not pieces:
            return
        sizes = [hi - lo for _, lo, hi in pieces]
        nbytes = sum(sizes) * self.page_bytes
        for q, span, k in ((self._d2h_1s, 1.0, 0), (self._d2h_10s, 10.0, 1)):
            q.append((now, nbytes))
            self._d2h_sums[k] += nbytes
            while q and q[0][0] <= now - span:
                self._d2h_sums[k] -= q.popleft()[1]
        self.step_log.handed(
            int(it),
            self._wall(),
            nbytes,
            len(sizes),
            max(sizes) * self.page_bytes,
            self._step_quiet,
            self._d2h_sums[0] / 1.0,
            self._d2h_sums[1] / 10.0,
        )

    def _note_step(self, dt: float, window: int, quiet: bool) -> None:
        """A measured step into its window (executor thread)."""
        if self._window is None or self._window[0] != window:
            self._close_window()
            self._window = [window, [], []]
        self._window[2 if quiet else 1].append(dt)

    def _close_window(self) -> None:
        """The window being measured is complete: its medians wait for the next `precopy_plan`."""
        w, self._window = self._window, None
        if w is None or not (w[1] or w[2]):
            return
        row = [
            int(w[0]),
            round(float(np.median(w[1])), 6) if w[1] else 0.0,
            len(w[1]),
            round(float(np.median(w[2])), 6) if w[2] else 0.0,
            len(w[2]),
        ]
        self._pool_windows.append((w[1], w[2]))
        active = [x for a, _ in self._pool_windows for x in a]
        quiet = [x for _, q in self._pool_windows for x in q]
        pooled = {
            "quiet_p99_s": round(float(np.percentile(quiet, 99)), 6) if quiet else 0.0,
            "active_p99_s": round(float(np.percentile(active, 99)), 6) if active else 0.0,
            "quiet_n": len(quiet),
            "active_n": len(active),
            "windows": len(self._pool_windows),
        }
        with self._lock:
            self._windows.append(row)
            self._windows_log.append(row)
            self._pooled = pooled
        self._count("step_windows")

    def report_deficit(
        self, pool_group: int, pages: int, request=None, free: Optional[int] = None
    ) -> None:
        """The V2 scheduler refused a generation-init admission for `pages` missing pages of `pool_group`
        (`_GenInitHeadroom.refusal`; in pull_lazy also an allocation that failed), `free` of them free then. Nothing is
        dropped for it and the quota does not change (I9): the ended requests' tails are copied first, earliest
        landing first; the wait is counted (its bound is one step). In pull_lazy its need -- free plus missing -- goes
        into the room (Room.need), and when the held finished requests keep at least the missing pages of that group
        the step counts as an admission waiting for their pulls."""
        self._count("deficit_reports")
        self._deficit_step = max(self._deficit_step, int(pages))
        pg = int(pool_group)
        if int(pages) > 0:
            self._deficit_pg_step[pg] = max(self._deficit_pg_step.get(pg, 0), int(pages))
            if free is not None:
                now = self._clock()
                need = int(free) + int(pages)
                if need >= self._need_now(pg, now):
                    self._need_pg[pg] = (float(need), now)
        if self.lazy and int(pages) > 0:
            if free is None:
                free = self._room_free.get(pg, 0)  # the last sample's
            self.room.need(pg, int(free) + int(pages), self._clock())
            with self._lock:
                held = self._held_extra.get(pg, 0) + (
                    self._held_blocks if pg == self.groups.fa else 0
                )
                if (
                    "room_deferred_held" not in self.ablate
                ):  # landed, their closes deferred: not a wait for pulls
                    held -= self._ready_frees_locked()[0].get(pg, 0)
            if held >= int(pages):
                self._lazy_step = True
        if not self._deficit_mode:
            self._deficit_mode = True
            with self._lock:
                self._inbox.append(("deficit",))
                self._cv.notify_all()

    def update_batch(self, scheduled):
        """py_executor's `_process_previous_batch`, just before update_resources (executor thread): the batch it may
        resize, without the generation requests some of whose pages this pool gave back -- such a cache may only be
        closed, a resize of it raises. Never the case when the release waited (`in_flight`,
        RELEASE_AFTER_TICKS): each one is counted, resizes_skipped_after_release on the stats line, and never a crash.
        The same batch when nothing of it was released (O(batch), and O(1) while nothing is released at all)."""
        if not self._released_rids:
            return scheduled
        gen = getattr(scheduled, "generation_requests", None) or ()
        with self._lock:
            hit = [r for r in gen if int(getattr(r, "py_request_id", -1)) in self._released_rids]
        if not hit:
            return scheduled
        import copy

        n = self._count("resizes_skipped_after_release", len(hit))
        _warn(
            n,
            f"rank {self.gen[1]}: requests {[int(r.py_request_id) for r in hit][:4]} gave pages back and are "
            "still in a batch update_resources resizes: left out of it (the release lag was not enough)",
            "error",
        )
        out = copy.copy(scheduled)
        out.generation_requests = [r for r in gen if all(r is not x for x in hit)]
        return out

    def holds_pages(self) -> bool:
        """Whether ended requests' pages are held and will come back by themselves (their pre-copies land). A hold
        past the alarm no longer counts (it is reported; the deadlock detector may see the stall). In pull_lazy every
        held request counts -- its pages come back once this rank needs them, through its room reports -- until an
        admission waited past the alarm for pulls that would cover it."""
        with self._lock:
            if any(w.request is not None for w in self._lost_wait.values()) or self._lost_ready:
                return True  # given up, waiting for the answer to its `lost` (lost_hold_s at most)
            if self.lazy:
                return bool(self._held) and not self._lazy_alarmed
            return any(not st.alarmed for st in self._held.values())

    def stall_summary(self) -> str:
        """The pool's part of the V2 scheduler's stall line: the held requests and their pages."""
        now = self._clock()
        with self._lock:
            held = sorted(self._held.values(), key=lambda s: s.ended_at or 0.0)
            rows = [
                f"{st.rid}: {st.blocks} pages, {st.pending()} not landed, {now - (st.ended_at or now):.1f}s"
                for st in held[:8]
            ]
            queued = sum(
                t.count - t.next_page
                for _, _, q, t in self._heap
                if q == t.qver and t.state == "queued"
            )
            live = sum(1 for st in self._reqs.values() if st.state == "live")
            return (
                f"kv_pool_gen=held {len(held)} request(s) / {self._held_blocks} prompt pages"
                + (f" [{'; '.join(rows)}]" if rows else "")
                + f", live {live}, queued pre-copy pages {queued}, last deficit {self._deficit_last} pages"
            )

    # ---- holds (under the lock) ----

    def _releasable_locked(self, st: _Req) -> bool:
        return (
            st.inflight == 0
            and (st.state == "lost" or not st.pending())
            and st.rid not in self._lost_wait
        )

    def _settle_locked(self, st: _Req) -> None:
        """After any change: an ended request that may go now is queued for `release_ready`; a lost one that was
        never taken (its KV went another way) is forgotten once no copy reads its pages."""
        if st.state == "released" or st.queued_release:
            return
        if st.taken and self._releasable_locked(st):
            st.queued_release = True
            if self.keep_on_gen and st.row_tick is None:
                st.row_tick = self._ticks
            self._ready.append(st)
        elif st.state == "lost" and not st.taken and st.inflight == 0:
            self._forget_locked(st)

    def _mark_freeable_locked(self, st: _Req, lo: int, hi: int, kind: int) -> None:
        """Blocks [lo, hi) of `st` the pool has elsewhere now (kind 1 landed, 2 moved): freeable from now -- from its
        take, if it still decodes -- until their release (the release lag's readout)."""
        if hi <= lo:
            return
        if st.freeable_at is None:
            st.freeable_at = np.full(st.blocks, np.nan)
            st.freeable_kind = np.zeros(st.blocks, dtype=np.int8)
        new = np.isnan(st.freeable_at[lo:hi])
        if st.released is not None:
            new &= ~st.released[lo:hi]
        if not new.any():
            return
        idx = np.flatnonzero(new) + lo
        st.freeable_at[idx] = self._clock()
        st.freeable_kind[idx] = kind
        if st.taken and st.state != "released":
            self._unreleased += len(idx)
            self._unreleased_max = max(self._unreleased_max, self._unreleased)

    @staticmethod
    def _freeable_unreleased(st: _Req, lo: int = 0, hi: Optional[int] = None) -> int:
        if st.freeable_at is None:
            return 0
        sel = ~np.isnan(st.freeable_at[lo:hi])
        if st.released is not None:
            sel &= ~st.released[lo:hi]
        return int(np.count_nonzero(sel))

    def _note_released_locked(self, st: _Req, lo: int, hi: int) -> None:
        """Blocks [lo, hi) of taken request `st` are released now: the freeable ones' lag, page-weighted, from when
        they became freeable (not before its take) to now; and they leave landed_unreleased_pages."""
        if getattr(st, "freeable_at", None) is None or not st.taken:
            return  # (a stand-in without the readout's fields: nothing to note)
        at = st.freeable_at[lo:hi]
        sel = ~np.isnan(at)
        if st.released is not None:
            sel &= ~st.released[lo:hi]
        if not sel.any():
            return
        start = np.maximum(at[sel], float(st.ended_at if st.ended_at is not None else 0.0))
        lag_ms = np.maximum((self._clock() - start) * 1e3, 0.0)
        bins = np.clip(np.ceil(np.log2(np.maximum(lag_ms, 1e-9))), 0, LAG_BINS - 1).astype(np.int64)
        kinds = st.freeable_kind[lo:hi][sel]
        for k, kind in enumerate(LAG_KINDS, start=1):
            mine = kinds == k
            if mine.any():
                np.add.at(self._lag_hist[kind], bins[mine], 1)
        self._unreleased = max(0, self._unreleased - int(np.count_nonzero(sel)))
        st.freeable_at[lo:hi][sel] = np.nan

    def _lag_stats(self) -> dict:
        def edge(hist: np.ndarray, q: float) -> Optional[int]:
            n = int(hist.sum())
            if not n:
                return None
            return 1 << int(np.searchsorted(np.cumsum(hist), q * n))

        out = {}
        for kind in LAG_KINDS:
            hist = self._lag_hist[kind]
            out[kind] = {
                "p50": edge(hist, 0.5),
                "p99": edge(hist, 0.99),
                "n": int(hist.sum()),
                "hist": [[int(i), int(hist[i])] for i in np.flatnonzero(hist)],
            }
        return out

    def _forget_locked(self, st: _Req) -> None:
        """The request leaves this rank (released, freed at its end, lost, shut down). Its tasks that were never
        retired -- planned and never issued, partly issued, copied and never landed (e.g. every block given up by
        tid-0 rows: the directory would time such a task out and quarantine its grains to this rank for good) --
        are reported drained: nothing of them can still write (no batch reads the request's pages any more). A lost
        request's `lost` carries its drained already."""
        if st.taken and getattr(st, "freeable_at", None) is not None and st.state != "released":
            self._note_released_locked(
                st, 0, st.blocks
            )  # its pages go now: what was freeable, its lag
        if st.state != "lost":
            undrained = [t.tid for t in st.tasks.values() if t.state not in ("done", "dead")]
            if undrained:
                self._outbox.append(("copied", {"rid": st.urid, "drained": undrained}))
                self._count("drained_at_forget", len(undrained))
        self._released_rids.discard(st.rid)
        if self._held.pop(st.rid, None) is not None:
            self._held_blocks -= st.held_now
            st.held_now = 0
            for pg, n in (st.extra or {}).items():
                self._held_extra[pg] = self._held_extra.get(pg, 0) - n
            st.extra = None
        if self._reqs.get(st.rid) is st:
            del self._reqs[st.rid]
        if self._by_urid.get(st.urid) is st:
            del self._by_urid[st.urid]
        self._note_done_locked(st.rid)
        st.state = "released" if st.state != "lost" else st.state
        st.queued_release = True
        for t in st.tasks.values():
            if t.state not in ("done", "dead"):
                t.state = "dead"

    def _note_done_locked(self, rid: int) -> None:
        self._done_rids[int(rid)] = None
        while len(self._done_rids) > self.tun.tombstones:
            self._done_rids.popitem(last=False)

    def _drain_unretired_locked(self, st: _Req) -> None:
        """The directory says it has nothing of the request any more (`gone`: something else killed it after the
        hand-off). Its tasks this rank still has -- planned, issued, copied -- were settled there by quarantining
        their grains to this rank, so each is owed one drained report: now, or once no copy of the request is in
        flight (`_flush_drains_locked`); `gone` never sends `lost`, and these tasks are retired here."""
        tids = [t.tid for t in st.tasks.values() if t.state not in ("done", "dead")]
        for t in st.tasks.values():
            if t.state not in ("done", "dead"):
                t.state = "dead"
        if not tids:
            return
        self._count("drained_after_gone", len(tids))
        if st.inflight:
            st.owe_drained = sorted(set(st.owe_drained) | set(tids))
        else:
            self._outbox.append(("copied", {"rid": st.urid, "drained": tids}))

    def _lose_locked(self, st: _Req, why: str) -> None:
        """The request leaves the pool: nothing of it is kept for the pool any more (its unit is void)."""
        st.state = "lost"
        st.reason = why
        st.blocks_state[:] = DONE
        for t in st.tasks.values():
            if t.state not in ("done", "dead"):
                t.state = "dead"

    def _queue_lost(self, urid: str, why: str) -> None:
        with self._lock:
            if urid in self._lost_sent:
                return
            self._lost_sent[urid] = None
            while len(self._lost_sent) > self.tun.tombstones:
                self._lost_sent.popitem(last=False)
            self._inbox.append(("lost", urid, why, True))
            self._cv.notify_all()

    # ---- partial release of a held request's pages (the executor thread) ----

    def _queue_release_locked(self, st: _Req) -> None:
        if (
            self._partial_ok
            and st.state == "held"
            and not st.queued_release
            and not st.release_queued
            and not st.release_failed
        ):
            st.release_queued = True
            if self.keep_on_gen and st.row_tick is None:
                st.row_tick = self._ticks
            self._release_q.append(st)

    def _keep_flush(self) -> None:
        """KEEP_ENV, at a step's start: the last step's releases -- chains closed, ranges released, the seconds
        of both (its closes as py_executor timed them) -- into the samples."""
        if self._keep_pending is not None:
            chains, ranges, secs = self._keep_pending
            self._keep_pending = None
            self._keep_steps.append((int(chains), int(ranges), float(secs)))
            self._count("keep_release_steps")
            self._count("keep_release_chains", int(chains))
            self._count("keep_release_ranges", int(ranges))

    def keep_release_stats(self) -> dict:
        """KEEP_ENV's readout: per step with a release, the chains closed and ranges released (max), their ms
        (p50 / p99 / max), each row's wait until its release in steps (p50 / p99 / max), and the steps an admission was
        refused (need) and of those any with a due release left waiting (need_deferred: 0 with the switch)."""
        steps = list(self._keep_steps)
        delays = sorted(self._keep_delays)
        ms = sorted(x[2] * 1e3 for x in steps)

        def q(v, f):
            return v[min(len(v) - 1, int(f * len(v)))] if v else 0

        return {
            "on": self.keep_on_gen,
            "steps": len(steps),
            "chains_max": max((x[0] for x in steps), default=0),
            "ranges_max": max((x[1] for x in steps), default=0),
            "ms_p50": round(q(ms, 0.5), 3),
            "ms_p99": round(q(ms, 0.99), 3),
            "ms_max": round(ms[-1], 3) if ms else 0.0,
            "delay_steps_p50": q(delays, 0.5),
            "delay_steps_p99": q(delays, 0.99),
            "delay_steps_max": delays[-1] if delays else 0,
            "need_steps": self.counts.get("keep_need_steps", 0),
            "need_deferred_steps": self.counts.get("keep_need_deferred_steps", 0),
        }

    def _partial_releases(self) -> None:
        """Release the full-attention pages of held requests' blocks the pool no longer needs (see the module doc):
        at most MAX_RELEASES calls; with the close budget at least one, each cut to what the step's budget still
        covers (predicted as a close of its blocks, at least PARTIAL_MIN_BLOCKS or the whole range; each call's time
        is the step's), the rest at the next steps; a request with copies in flight waits for the next step."""
        calls, later, spent_out, step_pages = 0, [], False, 0
        busy = self._busy_rids()
        keep = self.keep_on_gen  # KEEP_ENV: every due range this step, no cap, no budget (counted)
        budget = 0.0 if keep else self.release_budget_s
        cap = None if keep else MAX_RELEASES
        while (cap is None or calls < cap) and not spent_out:
            with self._lock:
                if self._closed or not self._release_q:
                    break
                st = self._release_q.popleft()
                st.release_queued = False
                if (
                    st.state != "held"
                    or st.queued_release
                    or st.release_failed
                    or self._held.get(st.rid) is not st
                ):
                    continue  # released, lost or going whole now
                if (
                    st.inflight
                    or self._ticks - st.ended_tick < RELEASE_AFTER_TICKS
                    or busy is None
                    or st.rid in busy
                ):
                    later.append(
                        st
                    )  # a copy still reads its pages, or a resize of its cache may come yet
                    continue
                if st.released is None:
                    st.released = np.zeros(st.blocks, dtype=bool)
                todo = (st.blocks_state == DONE) & ~st.released
                if not todo.any():
                    continue
                edges = np.flatnonzero(np.diff(np.concatenate(([0], todo.astype(np.int8), [0]))))
                ranges = list(zip(edges[0::2].tolist(), edges[1::2].tolist()))
                if cap is not None:
                    ranges = ranges[: cap - calls]
                if len(ranges) < len(edges) // 2:
                    later.append(st)  # the rest next step
            release = getattr(st.cache, "release_block_pages", None)
            if release is None:
                self._partial_ok = False
                self._count("partial_release_unsupported")
                _log(
                    "info",
                    f"rank {self.gen[1]}: the KV cache has no release_block_pages: a held request keeps "
                    "all of its pages until its last block landed",
                )
                break
            for lo, hi in ranges:
                if budget:
                    fit = int(max(0.0, budget - self._step_spent_s) / self._close_s_per_block)
                    if calls and fit < min(hi - lo, PARTIAL_MIN_BLOCKS):
                        spent_out = (
                            True  # the step's budget is used: this range and the rest next step
                        )
                        self._count("release_budget_partial_deferred")
                        later.append(st)
                        break
                    if hi - lo > max(fit, PARTIAL_MIN_BLOCKS):
                        hi = lo + max(
                            fit, PARTIAL_MIN_BLOCKS
                        )  # what the budget covers now: the rest next step
                        spent_out = True
                        self._count("release_budget_partial_cut")
                        later.append(st)
                calls += 1
                started = self._perf()
                try:
                    pages = int(release(self.fa_group, lo, hi))
                except Exception as exc:  # noqa: BLE001 - its pages stay held until its close, counted
                    n = self._count("partial_release_errors")
                    _warn(
                        n,
                        f"rank {self.gen[1]}: release_block_pages({self.fa_group}, {lo}, {hi}) of request "
                        f"{st.rid} failed: {type(exc).__name__}: {exc}",
                    )
                    with self._lock:
                        st.release_failed = True
                    break
                finally:
                    took = self._perf() - started
                    self._step_spent_s += took
                    self._partial_s += took
                self._count("partial_release_calls")
                self._count("partial_release_pages", pages)
                self._partial_pages += pages
                step_pages += pages
                if keep:
                    self._keep_ranges += 1
                    self._keep_s += took
                with self._lock:
                    self._released_rids.add(st.rid)
                    if keep and st.row_tick is not None:  # its rows waited this many steps
                        self._keep_delays.append(self._ticks - st.row_tick)
                        st.row_tick = None
                    if not st.partial:
                        st.partial = True
                        self._count("partial_release_requests")
                    self._note_released_locked(st, lo, hi)
                    st.released[lo:hi] = True
                    if self._held.get(st.rid) is st:
                        st.held_now -= hi - lo
                        self._held_blocks -= hi - lo
                if spent_out:
                    break
        if calls:
            self._partial_ms_max = max(self._partial_ms_max, self._step_spent_s * 1e3)
            self._partial_pages_step_max = max(self._partial_pages_step_max, step_pages)
        if later:
            with self._lock:
                for st in later:
                    self._queue_release_locked(st)

    # ---- the copy queue (under the lock) ----

    def _prio_locked(self, st: _Req) -> tuple:
        if st.state == "held":
            return (0, st.pending() if self._deficit_mode else 0, st.ended_at or 0.0)
        return (1, st.finish_at, st.handed_at)

    def _push_locked(self, t: _Task) -> None:
        t.qver += 1
        heapq.heappush(self._heap, (self._prio_locked(t.req), next(self._seq), t.qver, t))

    def _rekey_locked(self, st: _Req) -> None:
        for t in st.tasks.values():
            if t.state == "queued":
                self._push_locked(t)

    def _take_pieces_locked(self) -> List[Tuple[_Task, int, int]]:
        """At most `_step_pages` pages of queued copies, best first, in at most MAX_PIECES slices, and never more
        pages than MAX_STEP_COPIES copies take (the step's driver call; the rest waits for the next step)."""
        cap = max(1, MAX_STEP_COPIES // self.template.copies_per_page)
        budget = min(self._step_pages, cap)
        left, pieces, stale = budget, [], 0
        while self._heap and left > 0 and len(pieces) < MAX_PIECES and stale < MAX_STALE_POPS:
            _, _, qver, t = self._heap[0]
            if qver != t.qver or t.state != "queued":
                heapq.heappop(self._heap)
                stale += 1
                continue
            n = min(left, t.count - t.next_page)
            pieces.append((t, t.next_page, t.next_page + n))
            t.next_page += n
            t.inflight += 1
            t.req.inflight += 1
            left -= n
            if t.next_page >= t.count:
                heapq.heappop(self._heap)
                t.state = "issued"
        if stale:
            self._count("stale_pops", stale)
        handed = budget - left
        if (
            budget < self._step_pages
            and left == 0
            and any(q == t.qver and t.state == "queued" for _, _, q, t in self._heap[:MAX_PIECES])
        ):
            self._count(
                "copies_capped"
            )  # the quota had room for more pages than MAX_STEP_COPIES copies take
            self._count("copies_capped_pages", self._step_pages - budget)
        if handed * self.page_bytes > max(
            self._quota_bytes + 0.5, self.page_bytes
        ):  # never more than the quota
            self._count("quota_exceeded")
            self._violation(
                f"a step handed {handed} pages, the step quota is {self._quota_bytes:.0f} B"
            )
        return pieces

    # ---- the data path's callbacks (its thread; short) ----

    def pump_copies(self, wait: bool = True) -> int:
        """The data path's work, for tests (threads off)."""
        return self.path.pump(wait)

    def _flush_drains_locked(self, pieces: List[Tuple[_Task, int, int]]) -> None:
        """After a batch's pieces ran, failed or were never issued: the drains owed once no copy of them is in flight
        -- a task retired while in flight (`t.owe_drained`), a request given up while its copies ran
        (`st.owe_drained`: lost, gone) -- one `copied` drained a request."""
        owed: Dict[_Req, List[int]] = {}
        for t, _, _ in pieces:
            if t.state == "dead" and t.owe_drained and t.inflight == 0:
                t.owe_drained = False
                owed.setdefault(t.req, []).append(t.tid)
        for st in {id(t.req): t.req for t, _, _ in pieces}.values():
            if st.inflight == 0 and st.owe_drained:
                owed.setdefault(st, []).extend(st.owe_drained)
                st.owe_drained = []
        for st, tids in owed.items():
            self._outbox.append(("copied", {"rid": st.urid, "drained": sorted(set(tids))}))

    def _pieces_unissued(self, pieces: List[Tuple[_Task, int, int]]) -> None:
        """Pieces that were never issued (shutdown): nothing of them reads a page or writes a grain."""
        with self._lock:
            for t, _, _ in pieces:
                t.inflight -= 1
                t.req.inflight -= 1
            self._flush_drains_locked(pieces)
            for t, _, _ in pieces:
                self._settle_locked(t.req)
            self._batch_open = False
            self._cv.notify_all()

    def _pieces_ran(self, pieces: List[Tuple[_Task, int, int]]) -> None:
        """Every copy of a step's batch ran: tasks whose last pages these were are reported (the path's `copied`)."""
        with self._lock:
            self._issue_fail_run = 0
            done: Dict[_Req, List[int]] = {}
            for t, lo, hi in pieces:
                st = t.req
                t.inflight -= 1
                st.inflight -= 1
                t.ran_pages += hi - lo
                self._count("pages_copied", hi - lo)
                if t.state == "issued" and t.ran_pages >= t.count:
                    t.state = "copied"
                    done.setdefault(st, []).append(t.tid)
            self._flush_drains_locked(pieces)
            for st, tids in done.items():
                if st.state in ("live", "held"):
                    self._outbox.append(self.path.report(st.urid, tids))
                    self._count("copied_sent", len(tids))
            for t, _, _ in pieces:
                st = t.req
                if (
                    st.more
                    and st.state in ("live", "held")
                    and not st.asking
                    and not any(
                        x.state in ("planned", "queued", "issued") for x in st.tasks.values()
                    )
                ):
                    st.more = False
                    self._ask_locked(st, self._clock())  # `left` > 0: the next part, now
                self._settle_locked(st)
            self._count("batches")
            self._batch_open = False
            self._cv.notify_all()

    def _pieces_failed(
        self,
        pieces: List[Tuple[_Task, int, int]],
        exc: BaseException,
        drained: bool = True,
        fatal: Optional[bool] = None,
    ) -> None:
        """Issuing a batch failed part way. Its tasks are failed -- grains quarantined, their blocks planned again
        after a back-off, never at once (I11) -- and drained only if nothing of the batch can still write
        (`drained`: the stream was drained); else no drain is reported from this rank again, and its grains stay
        quarantined. ISSUE_FAIL_MAX failed batches in a row, or one fatal failure (`fatal_copy_error`, or a stream
        that could not be drained), break the copy path (`_break_copy_path_locked`)."""
        fatal = (fatal_copy_error(exc) if fatal is None else bool(fatal)) or not drained
        n = self._count("issue_failed")
        if fatal:
            self._count("issue_failed_fatal")
        if not drained:
            self._count("issue_failed_undrained")
        _warn(
            n, f"rank {self.gen[1]}: a pre-copy batch failed: {type(exc).__name__}: {exc}", "error"
        )
        with self._lock:
            if not drained:
                self._undrained = True
            failed: Dict[_Req, List[int]] = {}
            for t, _, _ in pieces:
                t.inflight -= 1
                t.req.inflight -= 1
                if t.state != "dead":
                    t.state = "dead"
                    failed.setdefault(t.req, []).append(t.tid)
                    t.req.blocks_state[t.first : t.first + t.count] = NEED
                    t.req.tasks.pop(t.tid, None)
            self._issue_fail_run += 1
            retry_at = self._clock() + copy_retry_s(self._issue_fail_run, self.tun)
            for st, tids in failed.items():
                self._outbox.append(("copied", {"rid": st.urid, "failed": tids}))
                self._outbox.append(
                    ("copied", {"rid": st.urid, "drained": tids})
                )  # (withheld once undrained)
                if st.state in ("live", "held"):
                    self._ask_locked(st, retry_at)
            if fatal or self._issue_fail_run >= ISSUE_FAIL_MAX:
                self._break_copy_path_locked(
                    f"{type(exc).__name__}: {exc}"
                    + ("" if fatal else f" ({self._issue_fail_run} failed batches in a row)")
                )
            self._flush_drains_locked(
                pieces
            )  # tasks retired while in flight, requests given up meanwhile
            for t, _, _ in pieces:
                self._settle_locked(t.req)
            self._batch_open = False
            self._cv.notify_all()

    def _break_copy_path_locked(self, why: str) -> None:
        """The copy path cannot copy any more: no batch is issued again; every request this rank pre-copies is given
        up -- `lost`, so the directory voids its unit; a held one goes back to the executor at once (but one whose
        first gen_end named its pages readable only once the directory's release rows came: a gen read may hold
        them, I16), a live one is freed at its end as usual -- and none is pooled from now on (`on_received`)."""
        if self._copy_broken is not None:
            return
        self._copy_broken = why
        self._count("copy_path_broken")
        _log(
            "error",
            f"rank {self.gen[1]}: the pre-copy path is broken ({why}): no batch is issued any more; every "
            "request this rank pre-copies is given up (lost) and its pages freed, and none is held from now on",
        )
        for st in list(self._reqs.values()):
            if st.state not in ("live", "held"):
                continue
            if (
                st.state == "held"
                and st.named_pages > 0
                and "gen_break_frees_named" not in self.ablate
            ):
                # Its first gen_end named its pages readable: a gen read may hold them. Given up like any (`lost`:
                # the directory voids its unit), but its pages stay until the directory's release rows, which wait
                # for its readers (I16); never freed by this rank's own loss.
                for t in st.tasks.values():
                    if t.state not in ("done", "dead"):
                        t.state = "dead"
                st.break_kept_at = self._clock()
                self._count("break_kept_named")
            else:
                at_once = (
                    st.state == "held" and st.named_pages > 0
                )  # (gen_break_frees_named: freed at once)
                self._lose_locked(st, "copy_path_broken")
                if not st.lost_sent and not at_once:
                    self._lost_wait_locked(st.rid, st.urid)
            self._count("lost_copy_path_broken")
            if not st.lost_sent:
                st.lost_sent = True
                drained = st.inflight == 0
                if not drained:
                    st.owe_drained = [t.tid for t in st.tasks.values()]
                self._outbox.append(
                    (
                        "lost",
                        {
                            "rid": st.urid,
                            "why": "copy_path_broken",
                            "side": "gen",
                            "drained": drained,
                        },
                    )
                )
            self._settle_locked(st)
        self._heap.clear()
        self._cv.notify_all()

    # ---- the directory's pushes (its client's receiver thread) ----

    def on_directory_message(self, msg: Mapping[str, Any], payload: bytes = b"") -> None:
        op = msg.get("op")
        if op == "landed":
            self._on_landed(msg)
        elif op == "room_eta":
            self._on_room_eta(msg)

    def _on_room_eta(self, msg: Mapping[str, Any]) -> None:
        """KEEP_BUDGET_ENV: the directory's answer to a room -- this rank's pulls in flight, [rid, first block, pages,
        seconds to its expected landing, negative once overdue] each: the table `fit_reclaim_pages` reads, replaced
        whole by every answer."""
        now = self._clock()
        rows = []
        for row in msg.get("eta") or ():
            try:
                rows.append((int(row[2]), now + float(row[3])))
            except (TypeError, ValueError, IndexError):
                self._count("room_eta_bad")
        with self._lock:
            self._eta, self._eta_at = rows, now
        self._count("room_etas")

    def fit_reclaim_pages(self, horizon_s: float) -> int:
        """KEEP_BUDGET_ENV (0 off): the full-attention pages that come back to this rank within `horizon_s` without
        any admission or pull of its own -- the requests whose holds ended, still to close (clean: the host has
        them), and the pulls in flight the directory expects to land from now to then (its last `room_eta`; a pull's
        pages go at its landing rows) -- for py_executor's fit check (TLLM_ADP_GEN_FIT_BIND). A pull past its expected
        landing counts no more: late or failed, its pages are not promised. The directory expects a rank's pulls one
        after the other at its P x (1 - quiet share), so what counts is at most that x `horizon_s` and one pull task
        more, besides the pages already closing. O(pulls in flight)."""
        if not self.keep_budget or self.groups is None:
            return 0
        now = self._clock()
        until = now + max(0.0, float(horizon_s))
        with self._lock:
            soon, _ = self._ready_frees_locked()
            flying = sum(pages for pages, at in self._eta if now <= at <= until)
        return int(soon.get(self.groups.fa, 0)) + int(flying)

    def _on_landed(self, msg: Mapping[str, Any]) -> None:
        """The landing checks of the slot machines' movers, per task part. Only an ok row ends a block's hold; a row
        about a task this rank does not have now (an earlier plan's, retired after a refusal: a stale version of
        those blocks' plan) changes nothing (I1)."""
        replan = False
        with self._lock:
            st = self._by_urid.get(str(msg.get("rid")))
            if st is None:
                self._count("landed_unknown")
                return
            retired: List[_Task] = []
            for row in msg.get("tasks") or ():
                self._count("landed_rows")
                tid, first, count, ok, retry = (
                    int(row[0]),
                    int(row[1]),
                    int(row[2]),
                    bool(row[3]),
                    bool(row[4]),
                )
                lo, hi = max(0, first), min(st.blocks, first + count)
                if (
                    tid == 0
                ):  # the pool dropped blocks outside any task: they are not needed from this rank
                    if ok or retry:
                        self._count("landed_stale")
                        continue
                    st.blocks_state[lo:hi] = DONE
                    # why (protocol.FIELDS landed): pull | moved (a next turn's load) | lost; none: a row without one
                    cause = RELEASE_CAUSES.get(str(row[5]), "other") if len(row) > 5 else "none"
                    self._count(
                        "task0_released_blocks", max(0, hi - lo)
                    )  # every task-0 row, each block once
                    self._count(f"released_blocks_{cause}", max(0, hi - lo))
                    if cause in ("pull", "moved"):
                        self._mark_freeable_locked(st, lo, hi, 1 if cause == "pull" else 2)
                    else:  # (given up: the pool has them nowhere from this rank -- never a landed pull or a move)
                        self._count("given_up_blocks", max(0, hi - lo))
                    continue
                t = st.tasks.get(tid)
                if (
                    t is not None
                    and t.state == "dead"
                    and st.break_kept_at is not None
                    and not retry
                ):
                    # A task the copy path's break ended, on a request kept for these rows: its landing (ok) or its
                    # giving up frees its blocks all the same -- the directory sends either only once no gen read
                    # holds them (I16). Taken as stale, the request would wait for the hold alarm.
                    lo, hi = max(lo, t.first), min(hi, t.first + t.count)
                    st.blocks_state[lo:hi] = DONE
                    self._count("break_kept_row_blocks", max(0, hi - lo))
                    continue
                if t is None or t.state == "dead":
                    self._count("landed_stale")
                    continue
                lo, hi = max(lo, t.first), min(hi, t.first + t.count)
                if ok:
                    if t.state != "copied":
                        self._count("landed_early")  # a landing cannot come before its copies ran
                        continue
                    st.landed += int(np.count_nonzero(st.blocks_state[lo:hi] != DONE))
                    st.blocks_state[lo:hi] = DONE
                    self._count("landed_ok_blocks", max(0, hi - lo))
                    self._mark_freeable_locked(st, lo, hi, 1)
                    if (st.blocks_state[t.first : t.first + t.count] == DONE).all():
                        t.state = "done"
                        st.tasks.pop(t.tid, None)
                    continue
                if retry:  # refused: these pages stay, a new plan copies them again
                    st.blocks_state[lo:hi] = NEED
                    self._count("landed_retry")
                    if (
                        st.partial
                    ):  # the gates' hard check: nothing refused once pages were released early
                        self._count("landed_retry_partial")
                    replan = True
                else:  # given up by the pool: not needed from this rank any more
                    st.blocks_state[lo:hi] = DONE
                    self._count("landed_given_up")
                    if st.partial:
                        self._count("landed_given_up_partial")
                retired.append(t)
            for t in retired:
                if t.state == "dead":
                    continue
                if t.state in ("queued", "issued", "planned"):
                    # Retired by the directory before its copies were reported (its plan's due time): whatever
                    # still writes its grains must have run before they are free again (I11).
                    if t.inflight:
                        t.owe_drained = True
                    else:
                        self._outbox.append(("copied", {"rid": st.urid, "drained": [t.tid]}))
                t.state = "dead"
                st.tasks.pop(t.tid, None)
            if replan and st.state in ("live", "held"):
                self._count("replans")
                self._ask_locked(st, self._clock())
            self._settle_locked(st)
            self._queue_release_locked(st)
            self._cv.notify_all()

    # ---- the pool thread ----

    def _pool_loop(self) -> None:
        while True:
            wait = self.pump()
            with self._cv:
                if self._stopping and not self._inbox and not self._outbox:
                    return
                if not self._inbox and not self._outbox:
                    self._cv.wait(min(0.5, wait))

    def pump(self, now: Optional[float] = None) -> float:
        """The pool thread's work due now (tests call it directly): the inbox, the due schedule, the outbox. Returns
        the seconds until something else is due (0: more is waiting)."""
        now = self._clock() if now is None else now
        while True:
            with self._lock:
                if not self._inbox:
                    break
                item = self._inbox.popleft()
            self._handle(item, now)
            self._flush_outbox()
        while True:
            self._flush_outbox()  # what is queued goes first: a re-ask follows the `copied` of the plan before it
            with self._lock:
                if not self._due or self._due[0][0] > now:
                    break
                _, _, kind, obj = heapq.heappop(self._due)
            if kind == "ask":
                self._ask_plan(obj[0], obj[1], now)
            elif kind == "build":
                self._build(obj, now)
            elif kind == "end":
                self._send_end(obj, now)
            self._flush_outbox()
        self._flush_outbox()
        with self._lock:
            if self._inbox or self._outbox:
                return 0.0
            return max(0.0, self._due[0][0] - now) if self._due else float("inf")

    def _flush_outbox(self) -> None:
        while True:
            with self._lock:
                if not self._outbox:
                    return
                op, fields = self._outbox.popleft()
                if self._undrained and fields.get("drained"):
                    fields = self._withhold_drain_locked(op, fields)
            if fields is not None and op == "lost":
                self._send_lost_msg(
                    str(fields["rid"]),
                    str(fields.get("why") or "lost"),
                    bool(fields.get("drained")),
                )
            elif fields is not None:
                self.directory.send(op, **fields)

    def _withhold_drain_locked(self, op: str, fields: dict) -> Optional[dict]:
        """A failed batch's stream could not be drained: whatever it wrote may still land, so this rank says drained
        of nothing again -- the directory keeps those grains quarantined (until this rank's link closes)."""
        if op == "lost":
            self._count("drains_withheld")
            return dict(fields, drained=False)
        if op == "copied":
            self._count("drains_withheld", len(fields.get("drained") or ()))
            rest = {k: v for k, v in fields.items() if k != "drained"}
            return rest if set(rest) - {"rid"} else None
        return fields

    def _handle(self, item: tuple, now: float) -> None:
        kind = item[0]
        if kind == "register":
            st = item[1]
            with self._lock:
                st.short = short_decode(
                    self.model.expected_decode_s(st.request),
                    st.blocks * self.page_bytes,
                    self._quota_bps,
                    self.lead_s,
                )
                if st.short:
                    self._count("short")
                self._ask_locked(st, self._next_check_locked(st, now))
        elif kind == "end":
            st = item[1]
            if st.state == "lost":
                self._send_lost(st)
                return
            with self._lock:
                if st.state == "held" and not st.planned_all and not st.asking and not st.more:
                    self._ask_locked(st, now)  # an ended request's pre-copy is due at once
            self._send_end(st, now)
        elif kind == "lost":
            _, urid, why, drained = item
            self._count("lost_sent")
            self._send_lost_msg(urid, why, bool(drained) and not self._undrained)
        elif kind == "deficit":
            with self._lock:
                tails = [st for st in self._held.values() if st.state == "held"]
                if not any(
                    t.state in ("planned", "queued") for st in tails for t in st.tasks.values()
                ):
                    self._count(
                        "deficit_no_tail"
                    )  # nothing of the held tails is waiting for this rank's copy
                for st in tails:
                    self._rekey_locked(st)  # earliest landing first from now on
        elif kind == "deficit_end":
            with self._lock:
                for st in self._held.values():
                    self._rekey_locked(st)

    def _next_check_locked(self, st: _Req, now: float) -> float:
        """Phase 1's `_precopy_due` without its per-pass loop over every chain: when this live request's start
        (`precopy_start` from its `finish_eta`) is near, now; else halfway there -- re-checked then with the rate
        measured by then, either way (a few checks per request, none per step). Also its copy priority."""
        eta = self.model.finish_eta(st.request)
        st.finish_at = now + eta
        start = precopy_start(now, eta, st.blocks * self.page_bytes, self._quota_bps, self.lead_s)
        return now if start <= now + RECHECK_S else now + max(RECHECK_S, (start - now) / 2)

    def _send_lost(self, st: _Req) -> None:
        with self._lock:
            if st.lost_sent:
                return
            st.lost_sent = True
            drained = st.inflight == 0
            if not drained:
                st.owe_drained = [t.tid for t in st.tasks.values()]
        self._count("lost_sent")
        self._send_lost_msg(st.urid, st.reason or "lost", drained and not self._undrained)

    def _send_lost_msg(self, urid: str, why: str, drained: bool) -> None:
        """`lost` to the directory: a message; with LOST_ACK_ENV a request, its answer ending the wait of the request's
        pages (`_lost_answer`)."""
        fields = {"rid": urid, "why": why, "side": "gen", "drained": bool(drained)}
        if not self.lost_ack:
            self.directory.send("lost", **fields)
            return
        self._count("lost_asked")
        self.directory.request_async(
            "lost", lambda answer: self._lost_answer(urid, answer), **fields
        )

    def _lost_answer(self, urid: str, answer: Mapping[str, Any]) -> None:
        """The directory's answer to a `lost` (the client's receiver thread): ok or gone -- it voided or tombstoned
        the unit -- ends the wait of the request's pages; anything else (unknown, refused) is never that answer: they
        wait on, for lost_hold_s at most."""
        status = str(answer.get("status"))
        if status not in ("ok", "gone"):
            self._count(f"lost_answer_{status}")
            return
        self._count("lost_answered")
        with self._lock:
            rid = self._lost_rid.get(urid)
            if rid is not None:
                self._end_lost_wait_locked(rid)
                self._cv.notify_all()

    def _lost_wait_locked(self, rid: int, urid: str) -> None:
        """LOST_ACK_ENV: request `rid` is given up now: its pages wait for its `lost`'s answer (not ablated)."""
        if (
            not self.lost_ack
            or "gen_lost_frees_before_ack" in self.ablate
            or rid in self._lost_wait
        ):
            return
        self._lost_wait[rid] = _LostWait(str(urid), self._clock())
        self._lost_rid[str(urid)] = rid
        while len(self._lost_wait) > self.tun.tombstones:
            self._count("gen_lost_held_dropped")
            self._end_lost_wait_locked(next(iter(self._lost_wait)))

    def _end_lost_wait_locked(self, rid: int) -> None:
        """The wait of given-up request `rid` ended (answered, timed out): what it held goes -- a request held at its
        take to `release_ready`, a registered one through `_settle_locked`; one still decoding is freed at its end."""
        w = self._lost_wait.pop(rid, None)
        if w is None:
            return
        self._lost_rid.pop(w.urid, None)
        if w.request is not None:
            self._lost_ready.append(w.request)
        st = self._reqs.get(rid)
        if st is not None and st.taken:
            self._settle_locked(st)

    def _expire_lost_waits_locked(self, now: float) -> None:
        """Waits older than lost_hold_s end unanswered (counted): the pages go without the directory's answer."""
        while self._lost_wait:
            rid, w = next(iter(self._lost_wait.items()))
            if now - w.at <= self.tun.lost_hold_s:
                return
            self._count("gen_lost_held_timeout")
            self._end_lost_wait_locked(rid)

    def _send_end(self, st: _Req, now: float) -> None:
        """`gen_end`: the request ended. The answer's `hold` is what the pool needs from this rank at this moment:
        blocks outside it that no task of this rank copies are not this rank's to keep; blocks in it that no task
        covers yet are planned now."""
        with self._lock:
            if st.state == "lost":
                return
        self._count("gen_end")
        with self._lock:
            named = st.named
        fields = (
            {} if named is None else {"generation": st.generation, "pages": named}
        )  # the first one only
        if named:
            self._count(
                "gen_end_named_pages", st.named_pages
            )  # (no per-block Python on the pool thread)
        reply = self.directory.request("gen_end", rid=st.urid, gen=list(st.gen), **fields)
        status = reply.get("status")
        with self._lock:
            if status in ("ok", "gone"):
                st.named = None  # heard: later gen_ends name nothing
            if status == "ok" and st.landed_at_end >= 0:
                # The gates' "landed by the end (bytes)": what had landed when the decode ended, over that plus what
                # the pool still held for this rank in the end's answer (a landing racing the answer counts as held).
                hold = sum(
                    max(0, min(st.blocks, int(f) + int(c)) - max(0, int(f)))
                    for f, c in reply.get("hold") or ()
                )
                self._count("end_landed_pages", st.landed_at_end)
                self._count("end_needed_pages", st.landed_at_end + hold)
                st.landed_at_end = -1
            if status == "ok":
                st.backoff = 0.0
                if st.state != "held":
                    return
                want = np.zeros(st.blocks, dtype=bool)
                for first, count in reply.get("hold") or ():
                    want[max(0, int(first)) : min(st.blocks, int(first) + int(count))] = True
                in_task = np.zeros(st.blocks, dtype=bool)
                for t in st.tasks.values():
                    in_task[t.first : t.first + t.count] = True
                st.blocks_state[~want & ~in_task & (st.blocks_state == UNKNOWN)] = DONE
                st.blocks_state[want & (st.blocks_state == UNKNOWN)] = NEED
                if (
                    (want & (st.blocks_state == NEED) & ~in_task).any()
                    and not st.asking
                    and not st.more
                ):
                    self._ask_locked(st, now)  # (with `more`: asked once the plan's copies ran)
                self._settle_locked(st)
            elif (
                status == "gone"
            ):  # the directory has nothing of it: release everything, drain every task
                self._count("gen_end_gone")
                self._drain_unretired_locked(st)
                if (
                    st.state == "held" and st.break_kept_at is None
                ):  # (a break-kept one waits for its rows)
                    self._lose_locked(st, "gone")
                    self._settle_locked(st)
            else:  # unknown or refused: asked again, never read as "absent"
                self._count("gen_end_unknown")
                st.backoff = min(self.tun.retry_max_s, max(self.tun.retry_s, 2 * st.backoff))
                if st.state == "held":
                    self._schedule_locked(now + st.backoff, "end", st)

    def _ask_plan(self, st: _Req, token: int, now: float) -> None:
        with self._lock:
            if token != st.ask_token:
                return  # an earlier ask replaced this one (`_ask_locked`; counted then)
            st.ask_at = None
            if st.state not in ("live", "held") or st.asking:
                return
            if st.state == "live" and not st.started:
                at = self._next_check_locked(st, now)
                if at > now:
                    self._ask_locked(st, at)
                    return
            st.asking = True
            st.started = True
            st.more = False
            windows = list(self._windows)
            self._windows.clear()
            pooled = dict(self._pooled) if windows and self._pooled else None
        self._count("plans")
        extra = {} if pooled is None else {"pooled": pooled}
        reply = self.directory.request(
            "precopy_plan",
            rid=st.urid,
            gen=list(st.gen),
            pages=st.blocks,
            step_s=round(self.model.step_s, 6),
            tok_per_step=round(self.model.tok_per_step, 4),
            step_windows=windows,
            **extra,
        )
        status = str(reply.get("status"))
        self._count(
            f"plan_{status}" if status in ("ok", "wait", "gone", "refused") else "plan_unknown"
        )
        with self._lock:
            st.asking = False
            if status == "unknown" and windows:  # not heard: they go with the next one
                self._windows.extendleft(reversed(windows))
            self._note_quota_locked(reply)
            if st.state not in ("live", "held"):
                return  # ended or lost meanwhile: the directory retires its tasks with the request
            if status == "ok":
                st.backoff = 0.0
                self._on_plan_locked(st, reply, now)
            elif status == "wait":  # the hand-off is not registered yet, or no room
                self._ask_locked(st, now + float(reply.get("wait_s") or self.tun.plan_wait_s))
            elif (
                status == "gone"
            ):  # the directory has nothing of it: nothing to keep, every task owed its drain
                self._drain_unretired_locked(st)
                if st.break_kept_at is not None:
                    pass  # given up after the copy path broke: its pages wait for the directory's release rows
                elif st.state == "held":
                    self._lose_locked(st, "gone")
                else:
                    st.blocks_state[:] = DONE
                    st.planned_all = True
                self._settle_locked(st)
            else:  # unknown (no answer in time / the link broke) or refused: asked again, never "absent"
                st.backoff = min(self.tun.retry_max_s, max(self.tun.retry_s, 2 * st.backoff))
                self._ask_locked(st, now + st.backoff)

    def _note_quota_locked(self, reply: Mapping[str, Any]) -> None:
        """An answer's quota epoch and its quiet schedule: kept if newer than every one seen (answers to different
        requests come in any order), applied at the next tick; 0 / 0 (wait, gone) carries none."""
        epoch, nbytes = int(reply.get("quota_epoch") or 0), int(reply.get("quota_bytes") or 0)
        seen = max(self._quota_epoch, self._quota_next[0] if self._quota_next else 0)
        if epoch <= 0 or nbytes <= 0:
            return
        if epoch <= seen:
            self._count("quota_stale_answers")
            return
        quiet = None
        raw = reply.get("quiet")
        if raw:
            try:
                period, quiet_s, t0 = (float(x) for x in raw[:3])
            except (TypeError, ValueError):
                period = quiet_s = t0 = 0.0
            if period > 0 and 0 <= quiet_s < period:
                quiet = (period, quiet_s, t0)
            else:
                self._count("quiet_bad")
        self._quota_next = (epoch, nbytes, quiet)

    def _on_plan_locked(self, st: _Req, reply: Mapping[str, Any], now: float) -> None:
        quota = float(reply.get("quota_bps") or 0.0)
        if quota > 0:
            self._quota_bps = quota  # the schedule's rate
        flow = reply.get("keep_flow")
        if self.keep_flow and isinstance(flow, (list, tuple)) and len(flow) >= 2:
            try:
                self._flow_dir = (
                    int(flow[0]),
                    bool(flow[1]),  # (the directory's E, pause and paused seconds:
                    float(flow[2]) if len(flow) > 2 else 0.0,
                )  # the stats lines')
            except (TypeError, ValueError):
                self._count("keep_flow_bad")
        for row in reply.get("tasks") or ():
            tid, version, first, count, machine, numa, runs = row
            t = _Task(
                int(tid),
                int(version),
                st,
                int(first),
                int(count),
                str(machine),
                int(numa),
                [[int(x) for x in r] for r in runs],
            )
            if t.count <= 0 or t.first < 0 or t.first + t.count > st.blocks or t.tid in st.tasks:
                self._count("plan_bad_task")
                self._outbox.append(("copied", {"rid": st.urid, "failed": [t.tid]}))
                self._outbox.append(("copied", {"rid": st.urid, "drained": [t.tid]}))
                continue
            if t.machine != self.machine:
                # No write crosses machines: refused, never copied; its blocks stay this rank's and
                # are asked again (failed: the directory quarantines the grains; drained: nothing of ours writes them).
                if self._count("remote_task_refused") == 1:
                    _log(
                        "error",
                        f"rank {self.gen[1]}: the directory planned task {t.tid} of request {st.urid} into "
                        f"{t.machine}'s arena; this rank writes only into {self.machine}'s (counted as "
                        f"remote_task_refused, logged once)",
                    )
                self._outbox.append(("copied", {"rid": st.urid, "failed": [t.tid]}))
                self._outbox.append(("copied", {"rid": st.urid, "drained": [t.tid]}))
                st.blocks_state[t.first : t.first + t.count] = NEED
                continue
            st.tasks[t.tid] = t
            st.blocks_state[t.first : t.first + t.count] = NEED
            self._count("tasks")
            self._count("pages_planned", t.count)
            self._schedule_locked(now, "build", t)
        if int(reply.get("left") or 0):
            st.more = True  # asked again once these copies ran (`_pieces_ran`)
            if not st.tasks:
                self._ask_locked(st, now + float(reply.get("wait_s") or self.tun.plan_wait_s))
            return
        st.planned_all = True
        st.blocks_state[st.blocks_state == UNKNOWN] = (
            DONE  # in no task: the host keeps them, they are not ours
        )
        covered = np.zeros(st.blocks, dtype=bool)
        for t in st.tasks.values():
            covered[t.first : t.first + t.count] = True
        if ((st.blocks_state == NEED) & ~covered).any():
            # Refused earlier and in no task of this answer: asked again until a plan covers them (never dropped).
            self._count("plan_missing_blocks")
            self._ask_locked(st, now + float(reply.get("wait_s") or self.tun.plan_wait_s))
        self._settle_locked(st)

    def _build(self, t: _Task, now: float) -> None:
        """What the data path needs of a planned task (pool thread); then it waits for the steps."""
        if t.state != "planned":
            return
        try:
            self.path.prepare(t)
        except NotReady:
            self._count("arena_waits")  # not imported yet: never "absent" (I5)
            with self._lock:
                self._schedule_locked(now + self.tun.arena_retry_s, "build", t)
            return
        except (ArenaError, ValueError, KeyError) as exc:
            n = self._count("build_failed")
            _warn(
                n,
                f"rank {self.gen[1]}: task {t.tid} of request {t.req.rid} cannot be copied: {exc}",
            )
            with self._lock:
                if t.state == "planned":
                    t.state = "dead"
                    t.req.tasks.pop(t.tid, None)
                    t.req.blocks_state[t.first : t.first + t.count] = NEED
                    self._outbox.append(("copied", {"rid": t.req.urid, "failed": [t.tid]}))
                    self._outbox.append(("copied", {"rid": t.req.urid, "drained": [t.tid]}))
                    if t.req.state in ("live", "held"):
                        self._ask_locked(t.req, now + self.tun.arena_retry_s)
            return
        with self._lock:
            if t.state != "planned":
                return
            t.state = "queued"
            self._push_locked(t)

    # ---- the free-path audit (the executor thread, once a second) ----

    def _audit(self, now: float) -> None:
        """A registered request whose KV cache object is gone or replaced without `take` was freed by another path
        (scheduler preemption, a direct free_resources): it reports `lost` now (I4) and counts. And the pool's pieces
        must still be the ones the gen source registered (rule a, see the module doc)."""
        if self.readable and self._spans_now is not None and self.source is not None:
            spans = self._spans_now()
            if spans != self.source.spans:
                self.readable = False
                self._count("gen_source_remapped")
                self._violation(
                    f"the KV pool's pieces changed since the NIC registration ({len(self.source.spans)} "
                    f"spans then, {len(spans)} now): this rank's pages are not readable any more"
                )
        with self._lock:
            # break-kept requests whose release rows never came (the directory gone, a row lost): given up after the
            # hold alarm's time, counted -- the only case a named page goes without a row
            for st in [
                x
                for x in self._held.values()
                if x.break_kept_at is not None
                and x.state == "held"
                and now - x.break_kept_at > self.tun.hold_alarm_s
            ]:
                self._count("break_kept_timeout")
                self._lose_locked(st, "break_kept_timeout")
                self._settle_locked(st)
            live = [st for st in self._reqs.values() if st.state == "live" and not st.taken]
        for st in live:
            if self._kv_cache(st.kvm, st.rid) is st.cache:
                continue
            self._count("freed_untaken")
            with self._lock:
                self._lose_locked(st, "freed_untaken")
                self._inbox.append(("end", st))
                self._settle_locked(st)
                self._cv.notify_all()
            self._violation(
                f"request {st.rid}'s KV was freed without passing take (its pre-copy is lost)"
            )
        if self.lazy:
            # Held requests wait for this rank's need by design; the alarm is an admission that waited this long for
            # pulls the held finished requests' pages would cover.
            if (
                self._lazy_since is not None
                and not self._lazy_alarmed
                and now - self._lazy_since > self.tun.hold_alarm_s
            ):
                self._lazy_alarmed = True
                n = self._count("lazy_wait_alarms")
                with self._lock:
                    held, pages = len(self._held), self._held_blocks
                _warn(
                    n,
                    f"rank {self.gen[1]}: an admission waited {now - self._lazy_since:.0f} s for pulls while "
                    f"{held} finished request(s) hold {pages} prompt pages (room {self.room.last}; never released "
                    "without landed)",
                    "error",
                )
            return
        with self._lock:
            for st in self._held.values():
                if (
                    not st.alarmed
                    and st.ended_at is not None
                    and now - st.ended_at > self.tun.hold_alarm_s
                ):
                    st.alarmed = True
                    n = self._count("hold_alarms")
                    _warn(
                        n,
                        f"rank {self.gen[1]}: request {st.rid} held {now - st.ended_at:.0f} s, {st.pending()} "
                        f"blocks not landed (never released without landed)",
                        "error",
                    )

    def audit_counts(self) -> Dict[str, int]:
        """Registered requests not freed yet and the free-path counters (tests, reports)."""
        with self._lock:
            watching = sum(1 for st in self._reqs.values() if st.state == "live")
        with self._count_lock:
            counts = dict(self.counts)
        return {
            "watching": watching,
            **{
                k: v
                for k, v in counts.items()
                if v
                and (
                    k.startswith("free_")
                    or k in ("freed_untaken", "audit_violations", "closed_untaken", "closed_held")
                )
            },
        }

    # ---- life cycle ----

    def register(self) -> "GenPool":
        """Make this the process's pool (`active()`)."""
        global _ACTIVE
        _ACTIVE = self
        return self

    def close(self, timeout_s: float = 10.0) -> None:
        """Shutdown: no batch is issued any more and every issued one ran (nothing of this rank still writes the
        arena); what did not land is `lost`."""
        global _ACTIVE
        with self._lock:
            if self._closed:
                return
            self._closed = True
        deadline = time.monotonic() + timeout_s
        self.path.close(deadline)
        with self._lock:
            for st in list(self._reqs.values()):
                if st.state == "live":
                    self._count("closed_untaken")
                elif st.state == "held" and st.pending():
                    self._count("closed_held")
                else:
                    continue
                self._lose_locked(st, "shutdown")
                self._inbox.append(("end", st))
            self._stopping = True
            self._cv.notify_all()
        if self._pool_thread is not None:
            self._pool_thread.join(timeout=max(0.0, deadline - time.monotonic()))
        else:
            self.pump()
        self._report(final=True)
        if self.step_log is not None:
            self.step_log.close()
        if self.source is not None:
            self.source.close()
        if _ACTIVE is self:
            _ACTIVE = None
        if self._on_close is not None:
            try:
                self._on_close()
            except Exception as exc:  # noqa: BLE001
                _log("warning", f"rank {self.gen[1]}: close: {type(exc).__name__}: {exc}")

    def cumem_serving(self) -> Optional[Dict[str, int]]:
        """This process's cuMem calls through its arenas since its pool started serving (arena.cumem_calls: a gen rank
        maps its own machine's arena at the start, nothing after); None before `create_for_executor` took the
        counts."""
        return cumem_since(getattr(self, "cumem_at_start", None))

    def stats(self) -> dict:
        """Cumulative, for the gates' readout (the JSON stats line): counts, the held-pages and quota-use histograms
        (sparse [bin, steps]: held per mille of the full-attention pool, quota use in % of the step quota), the
        refused-admission waits while pages were held ([steps, waits]), the quota and quiet schedule now, the last
        completed step windows, the decode model and the executor thread's calls."""

        def sparse(hist):
            nz = np.flatnonzero(hist)
            return [[int(i), int(hist[i])] for i in nz]

        with self._count_lock:
            counts = dict(sorted(self.counts.items()))
        with self._lock:
            held_now, held_reqs, windows = (
                self._held_blocks,
                len(self._held),
                list(self._windows_log),
            )
            held_split = self._held_split_locked()
            lazy = self._lazy_stats_locked() if self.lazy else None
            budget = (
                {
                    "on": True,
                    "pulls_in_flight": len(self._eta),
                    "room_etas": counts.get("room_etas", 0),
                    "eta_age_s": None
                    if self._eta_at is None
                    else round(self._clock() - self._eta_at, 3),
                    "room": self.room.last,
                }
                if self.keep_budget
                else None
            )
            ready_now = sum(1 for st in self._ready if st.state != "released")
            lost_waiting = len(self._lost_wait)
            try:
                takeovers = None if self._pad_takeovers is None else int(self._pad_takeovers())
            except Exception:  # noqa: BLE001 - a readout
                takeovers = None
            lost_held = sum(1 for w in self._lost_wait.values() if w.request is not None)
            lag = self._lag_stats()
            u = sorted(self._unreleased_samples)
            unreleased = {
                "now": self._unreleased,
                "max": self._unreleased_max,
                "p50": u[min(len(u) - 1, int(0.5 * len(u)))] if u else 0,
                "p99": u[min(len(u) - 1, int(0.99 * len(u)))] if u else 0,
            }
        closes = counts.get("release_close_steps", 0)
        return {
            "rank": self.gen[1],
            "instance": self.gen[0],
            "machine": self.machine,
            "wall": round(self._wall(), 3),
            "ticks": self._ticks,
            "writeback": self.writeback,
            "lazy": lazy,
            **({"keep_budget": budget} if budget is not None else {}),
            "resizes_skipped_after_release": counts.get("resizes_skipped_after_release", 0),
            "copy_path_broken": self._copy_broken,
            "idle_reserve": {
                "pages": {str(pg): n for pg, n in sorted(self.idle_reserve.items())},
                "short": counts.get("idle_reserve_short", 0),
                "pad_reserve_takeovers": takeovers,
            },
            "lost_ack": {
                "on": self.lost_ack,
                "waiting": lost_waiting,
                "held": lost_held,
                "asked": counts.get("lost_asked", 0),
                "answered": counts.get("lost_answered", 0),
                "timeouts": counts.get("gen_lost_held_timeout", 0),
            },
            "window_release": {
                "on": self.release_window,
                "ok": self._window_release_ok,
                "pages": {str(lg): n for lg, n in sorted(self._window_released.items())},
            },
            "released_blocks_by_cause": {
                c: counts.get(f"released_blocks_{c}", 0) for c in (*RELEASE_CAUSES, "other", "none")
            },
            "held_split_pages": dict(zip(("awaiting_pull", "awaiting_close"), held_split)),
            "release_close": {
                "budget_ms": round(self.release_budget_s * 1e3, 3),
                "us_per_block": round(self._close_s_per_block * 1e6, 4),
                "steps": closes,
                "ms_max": round(self._close_ms_max, 3),
                "ms_mean": round(self._close_ms_sum / max(1, closes), 3),
                "ms_hist": sparse(self._close_hist),
                "ready_now": ready_now,
                "deferred": counts.get("release_budget_deferred", 0),
                "deferred_requests": counts.get("release_budget_deferred_requests", 0),
                "step_ms_p50": self._work_pct(0.5),
                "step_ms_p99": self._work_pct(0.99),
                "step_ms_max": round(self._work_ms_max, 3),
                "step_ms_hist": [
                    [int(i), int(self._work_hist[i])] for i in np.flatnonzero(self._work_hist)
                ],
                "blocks_closed": self._blocks_closed,
                "blocks_closed_step_max": self._blocks_closed_step_max,
                "deferred_step_max": self._deferred_step_max,
                "deferred_pages_now": self._deferred_fa(),
                "deferred_pages_max": self._deferred_pages_max,
                "deferred_pages_by_group": {
                    str(pg): n for pg, n in sorted(self._deferred_pg.items())
                },
                "admission_deferred_steps": counts.get("admission_deferred_steps", 0),
                "admission_deferred_first": counts.get("admission_deferred_first", 0),
                "admission_override": counts.get("release_budget_admission_override", 0),
                "need_override": counts.get("release_budget_need_override", 0),
                "partial_pages_step_max": self._partial_pages_step_max,
                "partial_ms_max": round(self._partial_ms_max, 3),
                "partial_us_per_page": round(
                    self._partial_s * 1e6 / max(1, self._partial_pages), 4
                ),
            },
            "counts": counts,
            "pool_pages": self.pool_pages,
            "page_bytes": self.page_bytes,
            "held": {
                "now_pages": held_now,
                "requests": held_reqs,
                "requests_peak": self._held_peak,
                "permille_hist": sparse(self._held_hist),
            },
            "landed_release_ms": lag,
            "landed_unreleased_pages": unreleased,
            "quota": {
                "epoch": self._quota_epoch,
                "bytes": int(self._quota_bytes),
                "pages": self._step_pages,
                "bps": round(self._quota_bps),
                "quiet": list(self._quiet) if self._quiet else None,
                "use_pct_hist": sparse(self._use_hist),
            },
            "admission_waits_steps_hist": sparse(self._wait_hist),
            "step_windows": windows,
            "pooled": self._pooled,
            "step_log": None
            if self.step_log is None
            else {
                "path": self.step_log.path,
                "lines": self.step_log.lines,
                "dropped": self.step_log.dropped,
            },
            "keep_release": self.keep_release_stats(),
            "model": {
                "step_s": round(self.model.step_s, 6),
                "tok_per_step": round(self.model.tok_per_step, 4),
                "measured": self.model.measured,
            },
            "path": getattr(self.path, "kind", "?"),
            "cumem_serving": self.cumem_serving(),
            "gen_source": None
            if self.source is None and not self.source_error
            else {
                "kind": getattr(self.source, "kind", None),
                "readable": self.readable,
                "register_s": getattr(self.source, "register_s", None),
                "error": self.source_error,
                "spans": len(getattr(self.source, "spans", ()) or ()),
                "bytes": sum(sp[1] for sp in getattr(self.source, "spans", ()) or ()),
            },
            "copies": {
                "per_page": self.template.copies_per_page,
                "batches": counts.get("batches", 0),
                "total": getattr(self.path, "copies_total", 0),
                "max": getattr(self.path, "copies_max", 0),
            },
            "events": self._event_counts(),
            "timer_us": {
                k: [int(v[0]), round(v[1] / max(1, v[0]), 1), round(v[2], 1)]
                for k, v in self.timer.items()
            },
        }

    def _event_counts(self) -> Optional[dict]:
        """The pre-copy copier's CUDA events (remote.CudaEvents): flags, created, reused, destroyed, free, waits and
        polls -- `created` stops growing and `destroyed` stays 0 while serving. None without one (a stand-in path)."""
        stats = getattr(getattr(getattr(self.path, "copier", None), "_events", None), "stats", None)
        return dict(stats()) if callable(stats) else None

    def _util_row(self, pg: int, hist: np.ndarray) -> dict:
        """A pool group's used share over the room samples (pull_lazy, every ROOM_GAP_S at most): the kind, the
        samples, p50 / p99 (%) and the sparse histogram [[%, samples], ...]."""
        n = int(hist.sum())
        cum = np.cumsum(hist)

        def pct(q: float) -> int:
            return int(np.searchsorted(cum, max(1, math.ceil(q * n)))) if n else 0

        kind = "fa" if pg == self.groups.fa else "win" if pg in self.groups.win else "other"
        return {
            "kind": kind,
            "samples": n,
            "p50": pct(0.5),
            "p99": pct(0.99),
            "hist": [[int(i), int(hist[i])] for i in np.flatnonzero(hist)],
        }

    def _lazy_stats_locked(self) -> dict:
        """pull_lazy's part of the stats line: the held finished requests (chains) and what they keep, the window
        pages among it (now and the most seen), the oldest hold, the admission waits for pulls (their seconds include
        a streak still running), the window release and the last room report."""
        now = self._clock()
        oldest = min(
            (st.ended_at for st in self._held.values() if st.ended_at is not None), default=None
        )
        waited = self._lazy_wait_s + (
            now - self._lazy_since if self._lazy_since is not None else 0.0
        )
        return {
            "held_chains": len(self._held),
            "held_prompt_pages": self._held_blocks,
            "held_extra_pages": {str(pg): n for pg, n in sorted(self._held_extra.items())},
            "held_window_pages": sum(self._held_extra.get(pg, 0) for pg in self.groups.win),
            "held_window_pages_max": self._held_win_max,
            "oldest_hold_s": None if oldest is None else round(now - oldest, 3),
            "lazy_admission_wait_s": round(waited, 3),
            "util_pct": {
                str(pg): self._util_row(pg, hist) for pg, hist in sorted(self._util_hist.items())
            },
            "window_release": {
                "on": self.release_window,
                "ok": self._window_release_ok,
                "pages": {str(lg): n for lg, n in sorted(self._window_released.items())},
            },
            "groups": {
                "fa": self.groups.fa,
                "win": list(self.groups.win),
                "window_layers": list(self.groups.window_layers),
            },
            "room": self.room.last,
            **({"keep_flow": self._flow_fields()} if self.keep_flow else {}),
        }

    def _flow_fields(self) -> dict:
        """KEEP_FLOW_ENV: D, G (GiB/s), the live decodes G counts, and the directory's E, pause and paused seconds in
        all (None before its first precopy_plan answer said them)."""
        gib = float(1 << 30)
        e = self._flow_dir
        return {
            "D_gibps": round(self._admit_bps / gib, 3),
            "grow_gibps": round(self._grow_bps / gib, 3),
            "live": self._live_n,
            "tau_s": self.keep_flow_tau_s,
            "E_gibps": None if e is None else round(e[0] / gib, 3),
            "keep_paused": None if e is None else e[1],
            "keep_paused_s": None if e is None else e[2],
        }

    def _report(self, final: bool = False) -> None:
        """Every REPORT_INTERVAL_S (and at close): the JSON stats line, then the readable line (which starts a new
        period for its p99 and call times)."""
        try:
            _log(
                "info",
                f"rank {self.gen[1]} stats{' final' if final else ''} "
                + json.dumps(self.stats(), separators=(",", ":")),
            )
        except Exception as exc:  # noqa: BLE001 - a report never breaks the executor
            _log("warning", f"rank {self.gen[1]}: stats line failed: {type(exc).__name__}: {exc}")
        _log("info", self.report_line())

    def report_line(self) -> str:
        samples = sorted(self._held_samples)
        self._held_samples.clear()
        p99 = samples[min(len(samples) - 1, int(0.99 * len(samples)))] if samples else 0
        calls = ", ".join(
            f"{k} {v[1] / max(1, v[0]):.0f} us mean / {v[2]:.0f} max over {int(v[0])}"
            for k, v in self.timer.items()
        )
        self.timer = {k: [0, 0.0, 0.0] for k in self.timer}
        with self._count_lock:
            counts = " ".join(f"{k} {v}" for k, v in sorted(self.counts.items()) if v)
        with self._lock:
            pull_wait, close_wait = self._held_split_locked()
        waiting = (
            "kept (pulled when the rank is short of room)" if self.lazy else "awaiting their pulls"
        )
        flow = ""
        if self.keep_flow:
            f = self._flow_fields()
            flow = (
                f"; keep flow: D {f['D_gibps']:.3f} GiB/s admitted (EWMA {self.keep_flow_tau_s:g} s), decode "
                f"growth {f['grow_gibps']:.3f} GiB/s ({f['live']} live), E "
                + (
                    "unknown"
                    if f["E_gibps"] is None
                    else f"{f['E_gibps']:.3f} GiB/s, keep {'paused' if f['keep_paused'] else 'on'}, paused "
                    f"{f['keep_paused_s']:.0f} s in all"
                )
                + " (the directory's)"
            )
        return (
            f"rank {self.gen[1]}: {counts or 'idle'}; held now {len(self._held)} ({self._held_blocks} pages = "
            f"{pull_wait} {waiting} + {close_wait} awaiting their close, p99 "
            f"{p99} over {len(samples)} steps); step quota epoch {self._quota_epoch}: {self._quota_bytes:.0f} B "
            f"= {self._step_pages} pages a step (rate {self._quota_bps / (1 << 30):.2f} GiB/s); decode model step "
            f"{self.model.step_s * 1e3:.1f} ms, {self.model.tok_per_step:.2f} tokens/step{flow}; executor thread "
            f"{calls}"
        )


# ---------------------------------------------------------------------------------------------------------------
# production wiring (PyExecutor, on a generation server, with TRTLLM_KV_POOL=unique|copy)


def write_layout(executor) -> Optional[str]:
    """LAYOUT_OUT_ENV (gates only): this rank's pool layout document, fingerprint and full-attention pool size into
    that file ({role}: ctx or gen, {rank}), written once at executor start whether the pool is on or off; returns
    the path. Never raises into the executor (a failure is logged)."""
    pattern = os.environ.get(LAYOUT_OUT_ENV, "").strip()
    if not pattern:
        return None
    rank = int(getattr(getattr(executor, "dist", None), "rank", 0) or 0)
    connector = getattr(executor, "kv_connector_manager", None)
    role = (
        "ctx" if connector is not None and not getattr(connector, "capacity_only", False) else "gen"
    )
    path = pattern.replace("{role}", role).replace("{rank}", str(rank))
    try:
        from ..connectors.kv_cache_layout import build_kv_cache_layout_v2
        from .layout import from_kv_layout
        from .mover import layout_doc

        kv_layout = build_kv_cache_layout_v2(executor.kv_cache_manager)
        layout = from_kv_layout(kv_layout)
        fa = kv_layout.group(layout.fa_groups[0])
        doc = {
            "role": role,
            "rank": rank,
            "fingerprint": layout.fingerprint(),
            "layout": layout_doc(layout),
            "fa_pool_pages": int(getattr(fa.regions[0], "num_slots", 0) or 0),
        }
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump(doc, f)
        os.replace(path + ".tmp", path)
        _log("info", f"rank {rank} ({role}): pool layout {layout.fingerprint()} written to {path}")
        return path
    except Exception as exc:  # noqa: BLE001
        _log(
            "warning",
            f"rank {rank} ({role}): the pool layout could not be written to {path}: "
            f"{type(exc).__name__}: {exc}",
        )
        return None


def bind_thread_device(device: int, *, torch_cuda=None, runtime=None) -> None:
    """Make `device` the calling thread's CUDA device: torch's (cudaSetDevice, which also makes its primary context
    current for the driver calls) and that of the CUDA runtime CudaEvents calls. A new thread's device is 0 -- on any
    other rank the copy thread's first event made a context on rank 0's GPU, out of memory there, and left the thread
    a destroyed context (once: 709 on every copy after it). `torch_cuda`, `runtime`: stand-ins (tests)."""
    if torch_cuda is None:
        import torch

        torch_cuda = torch.cuda
    torch_cuda.set_device(int(device))
    if runtime is None:
        try:
            from cuda.bindings import runtime
        except ImportError:
            from cuda import cudart as runtime
    err = runtime.cudaSetDevice(int(device))
    err = err[0] if isinstance(err, tuple) else err
    if err != runtime.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaSetDevice({device}) failed: {err}")


def create_for_executor(executor) -> Optional[GenPool]:
    """The generation pool of a disaggregated generation executor (TRTLLM_KV_POOL=unique or copy: the directory's
    plans decide what this rank copies in either), or None (logged) when this executor is not one. Attaches to this
    machine's mover, checks this rank's GPU against its machine's export (remote.check_slot: the pool does not start
    on a mismatch), maps its arena, says hello to the directory and starts the pool's threads."""
    s = pool_settings()
    if not s.on:
        return None
    rank = int(getattr(getattr(executor, "dist", None), "rank", 0) or 0)
    connector = getattr(executor, "kv_connector_manager", None)
    kv_cache_manager = getattr(executor, "kv_cache_manager", None)
    transceiver = getattr(executor, "kv_cache_transceiver", None)
    reason = None
    if connector is not None and not getattr(connector, "capacity_only", False):
        reason = "a KV connector that saves is attached (a context server)"
    elif transceiver is None:
        reason = "no KV cache transceiver (not a disaggregated generation server)"
    elif kv_cache_manager is None or not hasattr(kv_cache_manager, "kv_cache_map"):
        reason = "the KV cache manager is not KVCacheManagerV2"
    if reason is not None:
        _log("info", f"rank {rank}: generation side off: {reason}")
        return None
    if os.environ.get(RELAY_ENV, "0") == "1":
        raise ValueError(
            f"TRTLLM_KV_POOL={s.mode} replaces the gen relay on a generation server: unset {RELAY_ENV}"
        )
    instance = getattr(
        transceiver, "_instance_name", None
    )  # what RecvReqInfo carries to the context side
    if not instance:
        raise ValueError(
            f"TRTLLM_KV_POOL={s.mode}: the KV cache transceiver has no instance name to register under"
        )
    pool_only = check_pool_only(
        "gen", rank
    )  # pool-only: no Mooncake client made, no master address read; or raises
    if pool_only:
        _log("warning", pool_only)

    import torch

    from ..connectors.kv_cache_layout import build_kv_cache_layout_v2
    from .layout import from_kv_layout
    from .mover import MoverLink, layout_doc
    from .remote import CudaEvents, RemoteArenas

    tun = GenTunables.from_env()
    writeback = writeback_mode()
    refusal = lazy_refusal(executor) if writeback == "pull_lazy" else None
    if refusal is not None:
        raise ValueError(f"{WRITEBACK_ENV}=pull_lazy: {refusal}")
    kv_layout = build_kv_cache_layout_v2(kv_cache_manager)
    layout = from_kv_layout(kv_layout)
    groups = (
        pool_groups(kv_cache_manager, layout.fa_groups[0])
        if writeback in HOLDING_WRITEBACKS
        else None
    )
    release_window = release_window_on(writeback)
    budget_s = release_budget_s()
    fit_need = fit_need_on(writeback)
    lost_ack = lost_ack_on()
    keep_on_gen = keep_on()
    keep_flow = keep_flow_on() and keep_on_gen and writeback == "pull_lazy"
    pad_release = keep_pad_release_on() and keep_on_gen and writeback == "pull_lazy"
    keep_budget = keep_budget_on() and writeback in HOLDING_WRITEBACKS
    idle_tokens = 1 + int(
        getattr(executor, "max_total_draft_tokens", 0) or 0
    )  # the pad dummy's (idle reserve)
    if release_window and groups is None:
        _log(
            "info",
            f"rank {rank}: {RELEASE_WINDOW_ENV}=1 is pull and pull_lazy's only; ignored with write-back "
            f"{writeback}",
        )
    page_bytes = layout.group(layout.fa_groups[0]).page_bytes
    regions = [
        (int(r.base), int(r.stride), int(r.size))
        for r in kv_layout.group(layout.fa_groups[0]).regions
    ]
    socket_path = os.environ.get(MOVER_SOCKET_ENV, "").strip()
    if not socket_path:
        raise ValueError(
            f"the generation side needs this machine's mover socket ({MOVER_SOCKET_ENV})"
        )
    device_index = torch.cuda.current_device()
    source, source_error = None, gen_source_refusal(executor)
    if source_error is None:
        source = make_gen_source(
            s,
            kv_cache_manager,
            instance=str(instance),
            rank=rank,
            device=device_index,
            world=int(getattr(getattr(executor, "dist", None), "world_size", 1) or 1),
            regions={layout.fa_groups[0]: regions},
            page_bytes=page_bytes,
        )  # registers meanwhile
    engine = DriverBatchCopy()
    why = engine.self_test(device_index)
    if why is not None:
        raise RuntimeError(
            f"TRTLLM_KV_POOL={s.mode}: the driver batch copy failed its self-test ({why})"
        )
    if (
        keep_on()
    ):  # the KV cache manager v2 behaviour keeping chains on this rank relies on, or no start
        check_keep_semantics(device=device_index, kv_cache_manager=kv_cache_manager)
        _log(
            "info",
            f"rank {rank}: {KEEP_ENV}=1: the KV cache manager v2 passed the keep self-test ({CHECKED_CPP})",
        )
    mover = MoverLink(socket_path, fingerprint=layout.fingerprint(), rank=rank, role="gen")
    machine = mover.machine
    slots = int(torch.cuda.device_count())
    check_slot(
        mover.export, device_index, slots
    )  # its GPU as its export numbers it, or the pool does not start
    arenas = RemoteArenas(
        machine, device=device_index, start=False
    )  # this machine's arena only: no FABRIC import
    arenas.set_local(mover.import_arena(device=device_index))
    hello = gen_hello(
        instance=str(instance),
        rank=rank,
        fingerprint=layout.fingerprint(),
        layout=layout_doc(layout),
        export=mover.export,
        device=device_index,
        slots=slots,
    )
    fa_slots = int(getattr(kv_layout.group(layout.fa_groups[0]).regions[0], "num_slots", 0) or 0)
    if fa_slots > 0:
        hello["fa_pool_pages"] = (
            fa_slots  # the full-attention pool group's pages (one a block): the hold budget's
        )
    fabric = fabric_of(cuda_uuid(device_index))  # its NVLink domain, or unknown
    if fabric:
        hello["fabric"] = fabric
    described = (
        source.describe(_env_float(GEN_SOURCE_WAIT_ENV, GEN_SOURCE_WAIT_S))
        if source is not None
        else None
    )
    if described is not None:
        hello["gen_source"] = described
    directory = GenDirectory.connect(
        s.directory, machine=machine, timeout_s=tun.request_timeout_s, hello=hello
    )
    answer = directory.hello
    told = answer.get("gen_writeback")
    if told is not None and str(told) != writeback:
        directory.close()  # one switch on every machine: a pull_lazy directory waits for room reports never sent
        raise ValueError(
            f"{WRITEBACK_ENV}={writeback} on this rank, the directory runs gen_writeback {told}: the "
            "same switch on every machine"
        )
    if int(answer.get("fa_grains") or grains_for(page_bytes)) != grains_for(page_bytes):
        raise ValueError(
            f"the directory plans {answer.get('fa_grains')} grains per full-attention page, this "
            f"layout needs {grains_for(page_bytes)}"
        )
    stream = torch.cuda.Stream(device=device_index)
    cap = max(
        MIN_BATCH_PAGES, step_pages(32.0 * (1 << 30) * tun.step_s, page_bytes, 1 << 20)
    )  # one call a step

    def release() -> None:
        stream.synchronize()  # (the copier drained it; the stream lives as long as the pool)
        directory.close()
        arenas.close()
        mover.close()

    step_log = None
    pattern = os.environ.get(STEP_LOG_ENV, "").strip()
    if pattern:
        path = pattern.replace("{instance}", str(instance)).replace("{rank}", str(rank))
        step_log = StepLog(path if path != pattern else f"{pattern}.{instance}.{rank}.tsv")

    def step_times():
        return (
            int(getattr(executor, "iter_counter", 0) or 0),
            getattr(executor, "_latest_host_step_time_ms", None),
            getattr(executor, "_latest_prev_device_step_time_ms", None),
        )

    def in_flight():
        """The batch the executor launched and has not processed yet (`previous_batch` at the iteration's end): its
        update_resources resizes every generation request of it, finished ones too."""
        batch = getattr(executor, "previous_batch", None)
        sched = getattr(batch, "scheduled_requests", None) if batch is not None else None
        return {int(r.py_request_id) for r in (getattr(sched, "generation_requests", None) or ())}

    copy_stream = int(stream.cuda_stream)

    pool = GenPool(
        directory=directory,
        layout=layout,
        fa_regions=regions,
        machine=machine,
        gen=(str(instance), rank),
        arenas=arenas,
        copier=BatchCopier(
            int(stream.cuda_stream),
            engine=engine,
            events=CudaEvents(),
            batch_pages=cap,
            max_inflight=2,
        ),
        quota_gibps=s.precopy_gibps,
        lead_s=s.precopy_lead_s,
        tunables=tun,
        on_close=release,
        pool_pages=fa_slots,
        source=source if described is not None else None,
        source_error=source_error
        or (None if source is None or described is not None else source.error or "not described"),
        spans_now=lambda: pool_spans(kv_cache_manager, device_index),
        step_log=step_log,
        step_times=step_times,
        writeback=writeback,
        groups=groups,
        release_window=release_window,
        in_flight=in_flight,
        copy_thread_init=lambda: bind_thread_device(device_index),
        copy_sync=lambda: engine.synchronize(copy_stream),
        release_budget_s=budget_s,
        fit_need=fit_need,
        lost_ack=lost_ack,
        idle_reserve_tokens=idle_tokens,
        keep_on_gen=keep_on_gen,
        keep_flow=keep_flow,
        keep_flow_tau_s=_env_float(KEEP_FLOW_TAU_S_ENV, KEEP_FLOW_TAU_S),
        pad_release=pad_release,
        keep_budget=keep_budget,
        pad_takeovers=lambda: int(getattr(executor, "_adp_pad_reserve_takeovers", 0) or 0),
    )
    directory.on_landed = pool.on_directory_message
    budget = f"{budget_s * 1e3:g} ms a step" if budget_s else "off"
    _log(
        "info",
        f"rank {rank} on {machine} ({instance}): pre-copy quota {s.precopy_gibps:g} GiB/s = "
        f"{pool.step_pages_now} pages per {tun.step_s * 1e3:.0f} ms step, lead {s.precopy_lead_s:g} s, "
        f"{pool.template.copies_per_page} copies per page, fingerprint {layout.fingerprint()}, gen source "
        f"{described['kind'] if described else 'none'}, write-back {writeback}, close budget {budget}, fit need "
        f"{'on' if fit_need else 'off'}, lost ack {'on' if lost_ack else 'off'}, keep "
        f"{'on' if keep_on_gen else 'off'}, keep flow {'on' if keep_flow else 'off'}, keep budget "
        f"{'on' if keep_budget else 'off'}, pad release "
        f"{'on' if pad_release else 'off'}, route held pool "
        f"{'on' if os.environ.get(ROUTE_HELD_POOL_ENV, '').strip() == '1' else 'off'}"
        + (
            ""
            if groups is None
            else f" (pool groups: full attention {groups.fa}, window {list(groups.win)}; window "
            f"layer groups {list(groups.window_layers)} released at holds: "
            f"{'on' if release_window else 'off'})"
        ),
    )
    _log(
        "info",
        f"rank {rank}: effective "
        + json.dumps(
            {
                "component": "gen",
                "rank": int(rank),
                "writeback": writeback,
                "keep_on_gen": bool(keep_on_gen),
                "keep_flow": keep_flow,
                "keep_pad_release": pad_release,
                "keep_budget": keep_budget,
                "pull_gibps_fixed": _env_float(PULL_GIBPS_FIXED_ENV, 0.0) or None,
                "pool": os.environ.get("TRTLLM_KV_POOL", ""),
                "route_held_pool": os.environ.get(ROUTE_HELD_POOL_ENV, "").strip() == "1",
            },
            sort_keys=True,
        ),
    )
    if groups is not None and described is None:
        _log(
            "warning",
            f"rank {rank}: write-back pull_lazy without a readable gen source: no mover can pull this "
            "rank's blocks, the directory has it pre-copy them",
        )
    pool.cumem_at_start = (
        cumem_calls()
    )  # what it maps from now on is counted on its stats line (cumem_serving)
    return pool.register()


def gen_hello(
    *,
    instance: str,
    rank: int,
    fingerprint: str,
    layout: Mapping[str, Any],
    export: Mapping[str, Any],
    device: int,
    slots: int,
) -> dict:
    """This rank's hello to the directory (GenDirectory's doc): with `numa`, its GPU's NUMA node from its machine's
    arena export exactly as a context rank's (remote.slot_numa) -- the directory places this rank's pre-copies on
    that node's arena only, so a missing one would put every GPU of the machine on node 0's (and across the socket)."""
    return {
        "instance": str(instance),
        "rank": int(rank),
        "numa": slot_numa(export, int(device), int(slots)),
        "fingerprint": fingerprint,
        "layout": dict(layout),
        "name": f"gen:{instance}:{rank}",
    }


def lazy_refusal(executor) -> Optional[str]:
    """Why pull_lazy cannot run on this executor, else None: a separate draft KV cache manager
    (ResourceManagerType.DRAFT_KV_CACHE_MANAGER) is unsupported -- a held request is held in the target manager only,
    so its draft cache would keep its pages and its IndexMapper slot uncounted by the room for as long as it is held
    (minutes). Muse Spark keeps its drafter's layers in the target's manager (one manager, its drafter groups among
    the layer groups)."""
    draft = getattr(executor, "draft_kv_cache_manager", None)
    if draft is not None and draft is not getattr(executor, "kv_cache_manager", None):
        return (
            "a separate draft KV cache manager would keep every held request's draft pages and IndexMapper slot "
            "unaccounted for as long as it is held; keep the drafter's layers in the target's KV cache manager, "
            "or use write-back d2h or pull"
        )
    return None


def gen_source_refusal(executor) -> Optional[str]:
    """Why this executor's KV pool must not be registered for readers (its pieces are not pinned for its life, see
    the module doc), else None."""
    if getattr(executor, "enable_kv_pool_rebalance", False):
        return (
            "kv_cache_config.enable_kv_pool_rebalance re-maps the KV pool's pieces (KvCacheManager.adjust): the "
            "NIC source is refused"
        )
    return None


def make_gen_source(
    s,
    kv_cache_manager,
    *,
    instance: str,
    rank: int,
    device: int,
    world: int,
    regions: Mapping[int, Sequence[Sequence[int]]],
    page_bytes: int,
    binding=None,
):
    """The gen source GEN_SOURCE_ENV names (nixl by default in unique mode, none in copy mode: there this rank owns
    nothing), or None."""
    kind = os.environ.get(GEN_SOURCE_ENV, "").strip() or ("nixl" if s.unique else "none")
    if kind == "none":
        return None
    if kind != "nixl":
        raise ValueError(f"{GEN_SOURCE_ENV}={kind!r}: nixl or none")

    def current_device() -> None:
        import torch

        torch.cuda.set_device(device)

    return NixlGenSource(
        name=f"kvpool-gen-{instance}-{rank}",
        rank=rank,
        world=world,
        spans=pool_spans(kv_cache_manager, device),
        regions=regions,
        page_bytes=page_bytes,
        binding=binding,
        net_devices=os.environ.get(GEN_SOURCE_DEVICES_ENV, "").strip() or VF_RAILS,
        gid_index=os.environ.get(GEN_SOURCE_GID_ENV, "").strip() or "3",
        on_thread=current_device if binding is None else None,
    )
