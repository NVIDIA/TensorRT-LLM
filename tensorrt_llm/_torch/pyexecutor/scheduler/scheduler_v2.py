# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import enum
import os
import time
import zlib
from collections import Counter
from typing import Callable, Dict, Optional

from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextChunkingPolicy
from tensorrt_llm.logger import logger

from ..kv_cache.disagg_gen_fit_gate import DisaggGenFitGate
from ..llm_request import (
    LlmRequest,
    LlmRequestState,
    get_draft_token_length,
    rewind_context_after_cache_drop,
)
from ..pp_stage_agree import reserved_depth
from .scheduler import (
    RequestList,
    RequestScheduler,
    SchedulerOutput,
    _get_forced_context_chunk_size,
    _get_lora_task_id,
    _is_forced_context_chunk_boundary,
    drop_decoder_context_requests_waiting_for_encoder_output,
)

# MCB (local diagnostics / experiment): TRTLLM_MCB_DIAG=1 counts, per scheduling pass, why pending
# context requests were not scheduled (read by the executor's [MCB] pass line). TRTLLM_MCB_LOAD_AHEAD=1 starts
# asynchronous connector prefix loads without charging the token budget (_mcb_try_load_ahead).
_MCB_DIAG = os.environ.get("TRTLLM_MCB_DIAG", "0") == "1"
_MCB_LOAD_AHEAD = os.environ.get("TRTLLM_MCB_LOAD_AHEAD", "0") == "1"
# Diagnostic (default off): log per pass the store probes and reservations this rank entered ([SPFTRACE]).
_COLLECTIVE_TRACE = os.environ.get("TRTLLM_SCHED_COLLECTIVE_TRACE", "0") == "1"
MCB_LAST_PASS = {"c": None}

# ---- KVRG: out-of-pages context retry gate (M3.1 port, default off) ----------------------------
# With the KV pool full, phase 2 re-runs the reuse probe + claim (prepare_context, which under a
# Mooncake store connector also runs the store lookup and its prefix reservation) and
# resize_context for every waiting first-chunk context request on every pass, and each attempt
# fails again. The gate remembers such a failure together with the pools' page counts (available
# and evictable, every pool group, every cache level, target and draft pools) and replays the
# stock outcome without the prepare/resize work until a count rises, the token budget or chunk
# cap would give a smaller chunk than the failed one, or MAX_SKIP + (request id mod MAX_SKIP)
# passes have gone by. A replayed failure has the stock side effects: an out-of-pages one still
# calls preempt_for_pages exactly as stock does, and both kinds note the page refusal, so the
# ContextPageBackoff (at the prefill-decode interval) sees the same refusals and
# holds the same passes; a first chunk the backoff holds never reaches the gate. The gate
# stands aside once the deadlock detector has counted half its threshold, and the MCB
# load-ahead attempt (TRTLLM_MCB_LOAD_AHEAD) always runs for real. Chunked prefill only.
# Ported from an earlier version where it is on
# by default with the kill switch TRTLLM_M31_DISABLE_KVRG=1. Here:
#   default                     off (stock path)
#   TRTLLM_M31_KVRG=1           gate on
#   TRTLLM_M31_KVRG_SHADOW=1    stock decisions; the gate is only counted (implies tracking)
#   TRTLLM_M31_KVRG_MAX_SKIP    default 16
# Scheduling only; no numerics. Decisions use state identical on every TP rank.
# Log lines start with "[M31 KVRG]".
_KVRG_LOG_EVERY_S = 60.0


def _kvrg_mode_from_env() -> str:
    if os.environ.get("TRTLLM_M31_KVRG_SHADOW", "").strip() == "1":
        return "shadow"
    if os.environ.get("TRTLLM_M31_KVRG", "").strip() == "1":
        return "on"
    return "off"


def _kvrg_max_skip_from_env() -> int:
    try:
        return max(1, int(os.environ.get("TRTLLM_M31_KVRG_MAX_SKIP", "16")))
    except ValueError:
        return 16


class ScheduleAction(enum.Enum):
    """Result of a per-request scheduling attempt."""

    SCHEDULED = "scheduled"  # success — payload contains tokens etc.
    SKIP = "skip"  # skip this request, continue the loop
    STOP = "stop"  # stop the scheduling loop


class _RecomputePauseState:
    """Candidate frontier and exact victims for one scheduling iteration."""

    def __init__(self, frontier: int):
        self.frontier = frontier
        self.victim_indices: set[int] = set()


class BudgetTracker:
    """Tracks token, request, and PEFT budgets for one scheduling iteration.

    Centralizes the budget logic that was previously spread across the main
    scheduling loop.  Designed for future extensibility to multiple memory
    pools — callers interact through ``can_fit_tokens`` /
    ``remaining_tokens`` / ``commit`` / ``peft_pages_needed`` without knowing the underlying pool
    topology.
    """

    def __init__(
        self,
        max_num_tokens: Optional[int],
        max_num_requests: int,
        peft_cache_manager=None,
    ):
        self.max_num_tokens = max_num_tokens
        self.max_num_requests = max_num_requests
        self.num_tokens = 0
        self.num_requests = 0

        # PEFT accounting
        self._peft_cache_manager = peft_cache_manager
        self._max_peft_pages = (
            peft_cache_manager.max_device_pages if peft_cache_manager is not None else 0
        )
        self._claimed_peft_pages = 0
        self._seen_peft_task_ids: set[int] = set()

    # ---- Token / request budget ----

    @property
    def requests_full(self) -> bool:
        return self.num_requests >= self.max_num_requests

    def can_fit_tokens(self, num_tokens: int) -> bool:
        """Check if *num_tokens* fits within the remaining token budget."""
        if self.max_num_tokens is not None and (self.num_tokens + num_tokens > self.max_num_tokens):
            return False
        return True

    @property
    def remaining_tokens(self) -> Optional[int]:
        """Remaining token budget, or ``None`` if unlimited."""
        if self.max_num_tokens is None:
            return None
        return self.max_num_tokens - self.num_tokens

    def commit(self, req: LlmRequest, num_tokens: int, peft_pages: int) -> None:
        """Record a successfully scheduled request's token and PEFT consumption."""
        self.num_tokens += num_tokens
        self.num_requests += 1
        if peft_pages > 0:
            self.commit_peft(req, peft_pages)

    def commit_peft(self, req: LlmRequest, peft_pages: int) -> None:
        """Record only PEFT consumption without affecting token/request budgets.

        Used by disagg_gen_init requests which need PEFT accounting but don't
        participate in the forward pass.
        """
        lora_task_id = getattr(req, "lora_task_id", None)
        self._claimed_peft_pages += peft_pages
        self._seen_peft_task_ids.add(lora_task_id)

    # ---- PEFT budget ----

    def peft_pages_needed(self, req: LlmRequest) -> Optional[int]:
        """Return PEFT pages needed for *req*, or ``None`` if budget exceeded."""
        if self._peft_cache_manager is None:
            return 0
        lora_task_id = getattr(req, "lora_task_id", None)
        if lora_task_id is None or lora_task_id in self._seen_peft_task_ids:
            return 0
        required = self._peft_cache_manager.determine_num_pages(req)
        if self._claimed_peft_pages + required > self._max_peft_pages:
            return None
        return required

    def pre_claim_peft(self, req: LlmRequest) -> None:
        """Reserve PEFT pages for a non-scheduled request whose adapter is
        still loaded on device (e.g. GENERATION_TO_COMPLETE in the overlap
        executor — not yet terminated, so ensure_batch cannot evict it)."""
        if self._peft_cache_manager is None:
            return
        lora_task_id = getattr(req, "lora_task_id", None)
        if lora_task_id is None or lora_task_id in self._seen_peft_task_ids:
            return
        pages = self._peft_cache_manager.determine_num_pages(req)
        self._claimed_peft_pages += pages
        self._seen_peft_task_ids.add(lora_task_id)


#: ShortestPrefillFirstOrder's aging factor; read only with shortest prefill first on.
_AGING_FACTOR_ENV = "TRTLLM_SCHED_SHORTEST_PREFILL_AGING_FACTOR"

#: The settings of PassAgedShortestPrefillFirstOrder. With
#: TRTLLM_SCHED_SHORTEST_PREFILL_FIRST=1, setting any of them selects that
#: order instead of ShortestPrefillFirstOrder; see KVCacheV2Scheduler.__init__.
_PASS_AGED_SPF_ENVS = (
    "TRTLLM_SCHED_SPF_MAX_WAIT_PASSES",
    "TRTLLM_SCHED_SPF_MAX_AGE_PASSES",
    "TRTLLM_SCHED_SPF_AGED_LEAD_EVERY",
    "TRTLLM_SCHED_SPF_FIRST_CHUNK_MAX_WAIT_PASSES",
)

# Opt-in (default off): context requests that have started prefilling are tried
# ahead of every first chunk in phase 2, and a first chunk short of pages never
# preempts one of them. See KVCacheV2Scheduler._admissible_pending_ctx.
KEEP_STARTED_PREFILLS_ENV = "TRTLLM_PP_CTX_KEEP_STARTED"


def _read_non_negative_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as err:
        raise ValueError(f"{name} must be a non-negative integer, got {raw!r}") from err
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {raw!r}")
    return value


def _read_positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as err:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from err
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value


class PrefillDecodeInterval:
    """Cadence that keeps context work off most decode steps.

    Context chunks ride generation steps: every context token added to a step
    lengthens it for every request decoding in it. Under steady arrivals, and
    while a long uncached prompt is being chunked, that puts a context chunk
    into back-to-back steps and stretches the step time of every decoding
    request for as long as the burst lasts.

    With ``interval`` N, once a pass admits context work the next N passes that
    schedule generation requests admit none, so at most one context-carrying
    step runs per N + 1 steps while requests decode. A pass that admits context
    gets the whole remaining token budget, so arrivals that waited are merged
    into that one step. When nothing decodes, context work is admitted at once:
    there is no decoding request to protect, and holding it back would only
    idle the device.

    Executor filters that run after this scheduler (batch waiting, multimodal
    encoder budgets, the context attended-KV cap) can withhold the context
    requests a pass returned. The next pass detects that none of them ran and
    withdraws the admission (see ``withdraw_if_not_run``), so such a filter
    delays context work by its own rules only, not by an extra interval.

    The state is a pure function of the sequence of scheduling decisions and
    of the request states the executor leaves behind, so ranks that schedule
    the same requests stay in lockstep.
    """

    def __init__(self, interval: int):
        if interval <= 0:
            raise ValueError(f"interval must be positive, got {interval}")
        self.interval = interval
        self._remaining = 0
        # Context position of each request the last admitting pass returned,
        # kept until the next pass has checked that they ran.
        self._last_admitted: dict[int, int] = {}

    @property
    def remaining(self) -> int:
        """Generation passes left before context work may be admitted again."""
        return self._remaining

    def defers_context(self, has_generation: bool) -> bool:
        """Whether this pass must leave pending context work waiting."""
        return has_generation and self._remaining > 0

    def record_pass(self, scheduled_ctx: RequestList, has_generation: bool) -> None:
        """Advance the cadence by one scheduling pass that returned *scheduled_ctx*."""
        if scheduled_ctx:
            self._remaining = self.interval
            self._last_admitted = {
                req.py_request_id: req.context_current_position for req in scheduled_ctx
            }
        elif has_generation and self._remaining > 0:
            self._remaining -= 1

    def withdraw_if_not_run(
        self, active_requests: RequestList, context_init_state_value: int
    ) -> bool:
        """Undo the last admission if the executor ran none of its context requests.

        Called once per pass, before the pass decides on context work. A context
        request that ran has advanced its context position or left the context
        state by then; one that the executor withheld is still a context request
        at, or (after its admission was released) before, the position it was
        admitted at. Only when every request of the last admission is found in
        that state did no context step run, and the cadence is re-opened.
        Returns whether it was.
        """
        last_admitted, self._last_admitted = self._last_admitted, {}
        if not last_admitted:
            return False
        withheld = 0
        for req in active_requests:
            admitted_position = last_admitted.get(req.py_request_id)
            if admitted_position is None:
                continue
            if (
                req.state_value != context_init_state_value
                or req.context_current_position > admitted_position
            ):
                return False
            withheld += 1
        if withheld != len(last_admitted):
            return False
        self._remaining = 0
        return True


class ContextPageBackoff:
    """Stop retrying context admission that the KV pool keeps refusing.

    Admitting a first context chunk is not a cheap check. ``prepare_context``
    creates the request's cache and claims its reusable prefix, the resume
    brings that prefix onto the GPU (onboarding pages that live on a lower
    tier and evicting others to make room), and when the chunk's own pages
    then do not fit, the whole claim is rolled back and freed. The cost grows
    with the prompt, not with the chunk. With the pool near full, every
    pending request repeats this on every pass and is refused every time, so
    host time per step grows with the number of pending requests while no
    context work is admitted.

    With ``passes`` N, once a pass that schedules generation sees a context
    admission refused for pages, the rest of that pass tries no more first
    chunks, and the next N passes that schedule generation try none either.
    One pass in N + 1 then probes whether pages have come back. Chunk
    continuations of started prefills are always tried, and passes without
    generation are never held: with nothing decoding, nothing else can use
    the step. The scheduler sets N to its prefill-decode interval, so a
    refused context step costs its slot like an admitted one.

    The state is a pure function of the sequence of scheduling decisions, so
    ranks that schedule the same requests stay in lockstep.
    """

    def __init__(self, passes: int):
        if passes <= 0:
            raise ValueError(f"passes must be positive, got {passes}")
        self.passes = passes
        self._remaining = 0

    @property
    def remaining(self) -> int:
        """Generation passes left before first chunks are tried again."""
        return self._remaining

    def holds_first_chunks(self, has_generation: bool, refused_this_pass: bool) -> bool:
        """Whether this pass must skip first-chunk context admission."""
        return has_generation and (self._remaining > 0 or refused_this_pass)

    def record_pass(self, has_generation: bool, refused_this_pass: bool) -> None:
        """Advance the backoff by one scheduling pass."""
        if not has_generation:
            return
        if refused_this_pass:
            self._remaining = self.passes
        elif self._remaining > 0:
            self._remaining -= 1


class _AdmissionDiagnostics:
    """Opt-in host-time accounting of phase-2 context admission.

    Logs, every ``log_passes`` scheduling passes, how many context admissions
    were attempted and refused for pages, and where the host time of the
    admission phase went. A pass slower than ``slow_pass_ms`` is also logged
    on its own, at most ``max_slow_logs`` times per window.
    """

    _SECTIONS = ("prepare", "allocate", "release")

    def __init__(self, log_passes: int = 1024, slow_pass_ms: float = 100.0, max_slow_logs: int = 4):
        self.log_passes = log_passes
        self.slow_pass_ms = slow_pass_ms
        self.max_slow_logs = max_slow_logs
        self._window: Counter = Counter()
        self._pass: Counter = Counter()
        self._pass_start = 0.0
        self._slow_logged = 0

    def wrap(self, name: str, fn: Callable) -> Callable:
        """Return *fn* timed into section *name* of the current pass."""

        def timed(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                self._pass[f"{name}_ms"] += (time.perf_counter() - start) * 1e3
                self._pass[f"{name}_calls"] += 1

        return timed

    def begin_pass(self) -> None:
        self._pass.clear()
        self._pass_start = time.perf_counter()

    def count(self, key: str, n: int = 1) -> None:
        self._pass[key] += n

    def end_pass(self, num_pending: int, num_scheduled_ctx: int) -> None:
        pass_ms = (time.perf_counter() - self._pass_start) * 1e3
        stats = self._pass
        stats["phase2_ms"] = pass_ms
        window = self._window
        window["passes"] += 1
        window.update(stats)
        window["max_phase2_ms"] = max(window["max_phase2_ms"], pass_ms)
        if stats["page_refused"]:
            window["refused_passes"] += 1
            window["refused_pass_ms"] += pass_ms
        if pass_ms > self.slow_pass_ms:
            window["slow_passes"] += 1
            window["slow_pass_ms"] += pass_ms
            if self._slow_logged < self.max_slow_logs:
                self._slow_logged += 1
                logger.info(
                    f"[V2Scheduler] slow admission pass {pass_ms:.1f} ms: pending {num_pending}, "
                    f"attempts {stats['attempts']}, page refusals {stats['page_refused']}, "
                    f"admitted {num_scheduled_ctx}, held by backoff {stats['held']}, "
                    + ", ".join(
                        f"{s} {stats[s + '_calls']} calls {stats[s + '_ms']:.1f} ms"
                        for s in self._SECTIONS
                    )
                )
        if window["passes"] >= self.log_passes:
            logger.info(
                f"[V2Scheduler] admission diagnostics over {window['passes']} passes: "
                f"attempts {window['attempts']}, page refusals {window['page_refused']} "
                f"in {window['refused_passes']} passes ({window['refused_pass_ms']:.0f} ms), "
                f"held by backoff {window['held']}, phase-2 total {window['phase2_ms']:.0f} ms, "
                f"max {window['max_phase2_ms']:.1f} ms, passes > {self.slow_pass_ms:.0f} ms "
                f"{window['slow_passes']} ({window['slow_pass_ms']:.0f} ms), "
                + ", ".join(
                    f"{s} {window[s + '_calls']} calls {window[s + '_ms']:.0f} ms"
                    for s in self._SECTIONS
                )
            )
            window.clear()
            self._slow_logged = 0


class ShortestPrefillFirstOrder:
    """Order pending context requests shortest prefill first, aged by admitted context work.

    A request's work is the part of its prompt that is not cached yet: its prompt length
    minus the reusable prefix the KV cache manager reports, probed once; a request first seen
    after it started prefilling counts its remaining context instead. Its key is the context
    tokens the scheduler had admitted when the request reached the context state, plus the
    aging factor F times that work. Pending context requests are tried in key order, ties in
    arrival order.

    Requests that arrive between the same two context admissions share the clock reading, so
    the shortest goes first. An earlier request goes ahead of a later one once the context
    tokens admitted between their arrivals exceed F times the difference in their work. A long
    cold prompt that shorter ones keep crowding out therefore reaches the front once the
    scheduler has admitted F times as many context tokens as it needs itself: from then on no
    later arrival is tried ahead of it. The bound scales with each request's own work; F is the
    order's only setting (``TRTLLM_SCHED_SHORTEST_PREFILL_AGING_FACTOR``, default
    ``DEFAULT_AGING_FACTOR``). F = 0 tries pending context in arrival order and skips the
    prefix probe; a larger F stays closer to pure shortest first and lets a long prompt wait
    longer.

    The clock counts the context tokens of the requests the scheduler returned, a function
    of its decisions, so ranks that schedule the same requests order them alike.

    The order may try a request that has not started prefilling ahead of one that has. The
    scheduler therefore never lets the former preempt the latter for KV pages: arrival order
    would have scheduled, and protected, the started request first.

    The prefix probe is a radix walk over the prompt, so it runs at most once per request
    and only when there is something to reorder.
    """

    #: Default F: how many times its own prefill work the scheduler admits for other requests
    #: before a pending request stops being overtaken by later arrivals. 1 is the tightest
    #: nonzero bound; in a closed-loop replay of a multi-turn agentic trace (aggregated,
    #: interval 12) it raised p90 TTFT several-fold, because under load it degrades to arrival
    #: order. 16 and 32 were unstable across replay variants; 64 kept shortest-first latencies.
    DEFAULT_AGING_FACTOR = 64

    def __init__(self, aging_factor: int = DEFAULT_AGING_FACTOR, store_aware: bool = True):
        if aging_factor < 0:
            raise ValueError(f"aging_factor must be non-negative, got {aging_factor}")
        self._aging_factor = aging_factor
        # Also count the prefix the KV connector's store (Mooncake) can supply, so
        # a store hit is not ranked as a cold prompt.
        # TLLM_CTX_SRPT_STORE_AWARE=0 ranks on the local cache only.
        self.store_aware = store_aware
        self._work = 0
        self._arrival_work: dict[int, int] = {}
        self._key: dict[int, int] = {}
        # Uncached prefill work of each first chunk whose prefix was probed.
        self._uncached: dict[int, int] = {}
        # Requests prioritize() moved ahead: their work counts as zero.
        self._prioritized: set[int] = set()
        self._store_probe_counts = [0, 0, 0]  # probes, hits, store-only tokens
        self._store_probe_last_log = time.monotonic()
        # TRTLLM_SCHED_COLLECTIVE_TRACE=1 (diagnostic): request ids this pass asked the store probe for,
        # and the passes ``order`` accounted.
        self._trace_probes: list[int] = []
        self._pass = 0

    @property
    def aging_factor(self) -> int:
        """F: the multiple of its own uncached work after which a request is no longer overtaken."""
        return self._aging_factor

    @property
    def work(self) -> int:
        """Context tokens the scheduler has admitted so far: the order's clock."""
        return self._work

    def describe(self) -> str:
        """The order, for the scheduler's startup log."""
        return (
            f"shortest prefill first, aged by admitted context tokens (factor {self._aging_factor}), "
            f"store_aware={self.store_aware}"
        )

    def _uncached_tokens(self, req: LlmRequest, kv_cache_manager) -> int:
        if not req.is_first_context_chunk:
            return req.context_remaining_length
        if _MCB_LOAD_AHEAD and req.context_current_position > 0:
            return req.context_remaining_length
        reusable = kv_cache_manager.probe_context_reuse(req)
        if self.store_aware:
            store_end = self._store_prefix_end(req, reusable, kv_cache_manager)
            if store_end is not None and (reusable is None or store_end > reusable):
                reusable = store_end
        if reusable is None:
            return req.context_remaining_length
        return max(req.prompt_len - reusable, 1)

    def _key_of(self, req: LlmRequest, kv_cache_manager) -> int:
        request_id = req.py_request_id
        key = self._key.get(request_id)
        if key is None:
            key = self._arrival_work[request_id]
            if self._aging_factor and request_id not in self._prioritized:
                key += self._aging_factor * self.uncached_tokens(req, kv_cache_manager)
            self._key[request_id] = key
        return key

    def uncached_tokens(self, req: LlmRequest, kv_cache_manager) -> int:
        """The prefill work *req* is ranked by, its prefix probed at most once."""
        if not req.is_first_context_chunk:
            return req.context_remaining_length
        request_id = req.py_request_id
        work = self._uncached.get(request_id)
        if work is None:
            work = self._uncached[request_id] = self._uncached_tokens(req, kv_cache_manager)
        return work

    def _store_prefix_end(
        self, req: LlmRequest, local_reusable: Optional[int], kv_cache_manager
    ) -> Optional[int]:
        """End of the prompt prefix the KV connector's store can supply *req*, or None.

        Probed once per request (the estimate is cached), from the local depth.
        The probe is side-effect free; without attention DP it is a leader
        broadcast, which holds because every TP rank ranks the same pending
        requests in the same order. Blocks stored later leave the rank
        conservative, never ahead of what the allocation-time query will offer.
        """
        connector = getattr(kv_cache_manager, "kv_connector_manager", None)
        may_serve = getattr(kv_cache_manager, "_connector_may_serve", None)
        if (
            connector is None
            or may_serve is None
            or getattr(req, "py_connector_allocation_reported", False)
            or not may_serve(req)
        ):
            return None
        local_end = max(local_reusable or 0, req.context_current_position)
        if _COLLECTIVE_TRACE:
            self._trace_probes.append(req.py_request_id)
        offered = connector.probe_num_matched_tokens(req, local_end)
        counts = self._store_probe_counts
        counts[0] += 1
        store_end = None
        if offered:
            store_end = min(local_end + offered, req.prompt_len - 1)
            counts[1] += 1
            counts[2] += store_end - local_end
        now = time.monotonic()
        if now - self._store_probe_last_log >= 60.0:
            self._store_probe_last_log = now
            logger.info(
                f"ctx-srpt store probes: probed={counts[0]} with_hit={counts[1]} "
                f"store_tokens={counts[2]}"
            )
        return store_end

    def _trace_pass(self) -> None:
        """Log the store probes and reservations the pass that just ended entered on this rank (diagnostic).

        Every TP rank must log the same counts and checksums for the same pass; the first pass where they differ is
        where the ranks' leader collectives diverged.
        """
        from ..connectors import kv_cache_connector as _kvc

        probes, reserves = self._trace_probes, _kvc.TRACE_RESERVES
        if probes or reserves:
            logger.info(
                f"[SPFTRACE] pass={self._pass} probes={len(probes)} probe_crc={zlib.crc32(repr(probes).encode())} "
                f"reserves={len(reserves)} reserve_crc={zlib.crc32(repr(reserves).encode())} "
                f"probe_ids={probes[:6]} reserve_ids={reserves[:6]}"
            )
        self._trace_probes = []
        del _kvc.TRACE_RESERVES[:]

    def order(
        self,
        pending_ctx: RequestList,
        active_requests: RequestList,
        context_init_state_value: int,
        kv_cache_manager,
        reorder: bool,
    ) -> RequestList:
        """Account one scheduling pass and return *pending_ctx* in admission order.

        *pending_ctx* holds the requests this pass may try; *active_requests*
        all active requests, whose context requests take their clock reading on
        the first pass they are seen, even when this pass does not reach them.
        Requests in other states (encoder init) keep their relative order ahead
        of the context requests. With ``reorder`` False the list is returned as
        is and only the bookkeeping advances, which is all a pass that admits no
        context work needs.
        """
        if _COLLECTIVE_TRACE:
            self._trace_pass()
            self._pass += 1
        waiting_ids = {
            r.py_request_id for r in active_requests if r.state_value == context_init_state_value
        }
        for request_id in self._arrival_work.keys() - waiting_ids:
            del self._arrival_work[request_id]
            self._key.pop(request_id, None)
            self._uncached.pop(request_id, None)
            self._prioritized.discard(request_id)
        for request_id in waiting_ids - self._arrival_work.keys():
            self._arrival_work[request_id] = self._work
        context_reqs = [r for r in pending_ctx if r.state_value == context_init_state_value]
        if not reorder or len(context_reqs) < 2:
            return pending_ctx
        # sorted() is stable, so equal keys keep arrival order.
        ordered = sorted(context_reqs, key=lambda req: self._key_of(req, kv_cache_manager))
        others = [r for r in pending_ctx if r.state_value != context_init_state_value]
        return others + ordered

    def record_admitted(self, context_tokens: int) -> None:
        """Advance the clock by the context tokens of the requests this pass returned."""
        self._work += context_tokens

    def prioritize(self, request_id: int) -> None:
        """Count a not-yet-started request's prefill work as zero in its key.

        Its work counts as zero, so its key is the clock reading it arrived at:
        it goes ahead of every request that arrived with it or later (ties keep
        arrival order).
        """
        self._prioritized.add(request_id)
        self._key.pop(request_id, None)

    def is_estimated(self, req: LlmRequest) -> bool:
        """Whether ranking *req* needs no prefix probe (none, or one already made)."""
        return (
            not self._aging_factor
            or not req.is_first_context_chunk
            or req.py_request_id in self._uncached
        )

    def peek_order(self, context_reqs: RequestList, kv_cache_manager) -> RequestList:
        """The order the next reordering ``order`` call will give *context_reqs*.

        Advances no clock. A key depends on the clock only through the reading a
        request arrived at, which ``order`` takes the first pass it sees the
        request; one not seen yet takes the current reading here, as the next
        ``order`` call would. Its prefix is probed and memoized as ``order``
        would, so the pass reuses the estimate.
        """
        for req in context_reqs:
            self._arrival_work.setdefault(req.py_request_id, self._work)
        if len(context_reqs) < 2:
            return list(context_reqs)
        return sorted(context_reqs, key=lambda req: self._key_of(req, kv_cache_manager))


class PassAgedShortestPrefillFirstOrder:
    """Order pending context requests by the prefill work they still need, aged by passes.

    Selected instead of ``ShortestPrefillFirstOrder`` when
    ``TRTLLM_SCHED_SHORTEST_PREFILL_FIRST=1`` comes with any of the settings in
    ``_PASS_AGED_SPF_ENVS`` (``TRTLLM_SCHED_SPF_MAX_WAIT_PASSES`` and the
    others below); see ``KVCacheV2Scheduler.__init__``.

    A request's work is the part of its prompt that is not cached yet: the
    remaining context of a request that has started prefilling, or, for one
    that has not, its prompt length minus the reusable prefix the KV cache
    manager reports. Cheap follow-up turns then reach their first token ahead
    of a long cold prompt that arrived earlier, and the long prompt takes what
    is left of the chunk budget.

    Aging bounds the reordering: a request that has gone ``max_wait_passes``
    scheduling passes without being given any context tokens moves ahead of
    every request that has not, and aged requests keep arrival order among
    themselves. A long prompt that keeps receiving what is left of the budget
    therefore never ages, while one that shorter requests keep crowding out
    does. Ties keep arrival order. The clock runs for every active request in
    the context state, including passes in which the batch fills up before the
    scheduler reaches it. With ``TRTLLM_PP_CTX_KEEP_STARTED=1`` the scheduler
    then tries every started request ahead of every first chunk aged by this
    waiting clock (``KVCacheV2Scheduler._started_prefills_first``); the
    requests led by the two bounds below keep their lead (``bounded_leads``).

    ``max_age_passes`` N > 0 adds a bound the waiting clock cannot give: a
    request that reached the context state N or more passes ago counts as aged
    too, however much leftover budget it has been given since. A long cold
    prompt that shorter requests keep to a trickle of tokens therefore reaches
    its first token at most N passes plus its own prefill after it arrived.
    With ``aged_lead_every`` K > 1 such a request goes ahead only on every K-th
    pass and takes what is left of the budget on the others, so shorter
    requests keep most passes while it finishes.

    ``first_chunk_max_wait_passes`` M > 0 bounds how long a prompt that fits
    one context step waits for it. Under a long queue (a prefill-decode
    interval holds every context step back for N passes) shortest-first keeps
    serving the newest short prompts, and a mid-size prompt can wait many
    context steps. With M the aged requests split into three tiers, each in
    arrival order: first those aged by ``max_age_passes``, which keeps that
    bound on the oldest prompts; then requests that have not started
    prefilling, have waited M passes and whose uncached prompt fits
    ``first_chunk_max_tokens`` (the step's token budget); then those aged by
    ``max_wait_passes``. Without M every aged request shares one tier, as
    before. Started prompts and longer cold ones keep the ``max_wait_passes``
    and ``max_age_passes`` clocks, so a long prompt is not promoted into
    taking the whole budget pass after pass. The M tier applies on every pass;
    ``aged_lead_every`` paces only the ``max_age_passes`` lead. An M at or
    above ``max_wait_passes`` only orders such first chunks ahead of the other
    requests aged by waiting.

    The reordering may try a request that has not started prefilling ahead of
    one that has. The scheduler therefore never lets the former preempt the
    latter for KV pages: arrival order would have scheduled, and protected,
    the started request first.

    The prefix probe is a radix walk over the prompt, so it runs at most once
    per request and only when there is something to reorder.
    """

    def __init__(
        self,
        max_wait_passes: int,
        max_age_passes: int = 0,
        aged_lead_every: int = 1,
        first_chunk_max_wait_passes: int = 0,
        first_chunk_max_tokens: Optional[int] = None,
    ):
        self.max_wait_passes = max_wait_passes
        self.max_age_passes = max_age_passes
        self.aged_lead_every = max(aged_lead_every, 1)
        self.first_chunk_max_wait_passes = first_chunk_max_wait_passes
        self.first_chunk_max_tokens = first_chunk_max_tokens
        self._pass = 0
        self._waiting_since: dict[int, int] = {}
        self._arrived_at: dict[int, int] = {}
        self._uncached_estimate: dict[int, int] = {}
        # TRTLLM_SCHED_COLLECTIVE_TRACE=1 (diagnostic): request ids this pass asked the store probe for.
        self._trace_probes: list[int] = []
        # Requests in the first-chunk tier of the current pass's order; how many
        # of them were admitted since take_first_chunk_aged_admissions().
        self._first_chunk_aged: set[int] = set()
        # Requests the max_age_passes bound leads in the current pass's order.
        self._age_led: set[int] = set()
        self._first_chunk_aged_admissions = 0
        self._first_chunk_aged_logged = False

    def describe(self) -> str:
        """The settings, for the scheduler's startup log."""
        text = (
            f"max_wait_passes={self.max_wait_passes}, "
            f"max_age_passes={self.max_age_passes}, "
            f"aged_lead_every={self.aged_lead_every}"
        )
        if self.first_chunk_max_wait_passes > 0:
            text += (
                f", first_chunk_max_wait_passes={self.first_chunk_max_wait_passes}, "
                f"first_chunk_max_tokens={self.first_chunk_max_tokens}"
            )
        return text

    def _uncached_tokens(self, req: LlmRequest, kv_cache_manager) -> int:
        if not req.is_first_context_chunk:
            return req.context_remaining_length
        request_id = req.py_request_id
        estimate = self._uncached_estimate.get(request_id)
        if estimate is None:
            reusable = kv_cache_manager.probe_context_reuse(req)
            if reusable is None:
                estimate = req.context_remaining_length
            else:
                estimate = max(req.prompt_len - reusable, 1)
            self._uncached_estimate[request_id] = estimate
        return estimate

    def _trace_pass(self) -> None:
        """Log the store probes and reservations the pass that just ended entered on this rank (diagnostic).

        Every TP rank must log the same counts and checksums for the same pass; the first pass where they differ is
        where the ranks' leader collectives diverged.
        """
        from ..connectors import kv_cache_connector as _kvc

        probes, reserves = self._trace_probes, _kvc.TRACE_RESERVES
        if probes or reserves:
            logger.info(
                f"[SPFTRACE] pass={self._pass} probes={len(probes)} probe_crc={zlib.crc32(repr(probes).encode())} "
                f"reserves={len(reserves)} reserve_crc={zlib.crc32(repr(reserves).encode())} "
                f"probe_ids={probes[:6]} reserve_ids={reserves[:6]}"
            )
        self._trace_probes = []
        del _kvc.TRACE_RESERVES[:]

    def order(
        self,
        pending_ctx: RequestList,
        active_requests: RequestList,
        context_init_state_value: int,
        kv_cache_manager,
        reorder: bool,
    ) -> RequestList:
        """Account one scheduling pass and return *pending_ctx* in admission order.

        *pending_ctx* holds the requests this pass may try; *active_requests*
        all active requests, whose context requests keep their waiting clocks
        even when the pass does not reach them. Requests in other states
        (encoder init) keep their relative order ahead of the context requests.
        With ``reorder`` False the list is returned as is and only the waiting
        bookkeeping advances, which is all a pass that admits no context work
        needs.
        """
        if _COLLECTIVE_TRACE:
            self._trace_pass()
        self._pass += 1
        if self._first_chunk_aged:
            self._first_chunk_aged.clear()
        if self._age_led:
            self._age_led.clear()
        waiting_ids = {
            r.py_request_id for r in active_requests if r.state_value == context_init_state_value
        }
        for request_id in [rid for rid in self._waiting_since if rid not in waiting_ids]:
            del self._waiting_since[request_id]
            self._arrived_at.pop(request_id, None)
            self._uncached_estimate.pop(request_id, None)
        for request_id in waiting_ids:
            self._waiting_since.setdefault(request_id, self._pass)
            self._arrived_at.setdefault(request_id, self._pass)
        context_reqs = [r for r in pending_ctx if r.state_value == context_init_state_value]
        if not reorder or len(context_reqs) < 2:
            return pending_ctx
        age_leads = self.max_age_passes > 0 and self._pass % self.aged_lead_every == 0
        first_chunk_wait = self.first_chunk_max_wait_passes

        def admission_key(item):
            arrival, req = item
            request_id = req.py_request_id
            if age_leads and self._pass - self._arrived_at[request_id] >= self.max_age_passes:
                self._age_led.add(request_id)
                return (0, 0, arrival)
            waited = self._pass - self._waiting_since[request_id]
            if (
                first_chunk_wait > 0
                and waited >= first_chunk_wait
                and req.is_first_context_chunk
                and (
                    self.first_chunk_max_tokens is None
                    or self._uncached_tokens(req, kv_cache_manager) <= self.first_chunk_max_tokens
                )
            ):
                self._first_chunk_aged.add(request_id)
                return (0, 1, arrival)
            if waited >= self.max_wait_passes:
                # Without the first-chunk tier, every aged request shares one.
                return (0, 2 if first_chunk_wait > 0 else 0, arrival)
            return (1, self._uncached_tokens(req, kv_cache_manager), arrival)

        ordered = [req for _, req in sorted(enumerate(context_reqs), key=admission_key)]
        others = [r for r in pending_ctx if r.state_value != context_init_state_value]
        return others + ordered

    def bounded_leads(self) -> frozenset[int]:
        """Ids the current pass's order leads by ``max_age_passes`` or by the first-chunk tier.

        These bound how long a prompt waits for its first token, so a later reordering keeps
        them in front; the requests aged by ``max_wait_passes`` only are not among them.
        """
        return frozenset(self._age_led | self._first_chunk_aged)

    def record_admitted(self, scheduled_ctx: RequestList) -> None:
        """Restart the waiting clock of every request given context tokens this pass."""
        for req in scheduled_ctx:
            self._waiting_since[req.py_request_id] = self._pass
        if self._first_chunk_aged:
            admitted = [r for r in scheduled_ctx if r.py_request_id in self._first_chunk_aged]
            if admitted and not self._first_chunk_aged_logged:
                self._first_chunk_aged_logged = True
                logger.info(
                    "[V2Scheduler] shortest-prefill-first: first chunk of request "
                    f"{admitted[0].py_request_id} admitted ahead of shorter prefills after "
                    f"waiting {self.first_chunk_max_wait_passes} or more passes "
                    f"(first_chunk_max_wait_passes={self.first_chunk_max_wait_passes}); later "
                    "ones are counted in the prefill-decode interval summary, when that "
                    "interval is set"
                )
            self._first_chunk_aged_admissions += len(admitted)

    def take_first_chunk_aged_admissions(self) -> int:
        """First chunks admitted from the first-chunk tier since the last call."""
        count, self._first_chunk_aged_admissions = self._first_chunk_aged_admissions, 0
        return count


#: TRTLLM_SCHED_SPF_ORDER=v53_store_aged (opt-in, default unset): with
#: TRTLLM_SCHED_SHORTEST_PREFILL_FIRST=1, the store-aged shortest-prefill-first order
#: (V53StoreAgedShortestPrefillFirstOrder) instead of the two orders above, read from its own
#: settings (TRTLLM_SCHED_SPF_MAX_WAIT_PASSES, _MAX_AGE_PASSES, _AGED_LEAD_EVERY,
#: _FIRST_CHUNK_MAX_WAIT_PASSES, TLLM_CTX_SRPT_STORE_AWARE). Unset: no change.
SPF_ORDER_ENV = "TRTLLM_SCHED_SPF_ORDER"
SPF_ORDER_V53_STORE_AGED = "v53_store_aged"


# The class below is a ShortestPrefillFirstOrder variant: store-aware and aged by scheduling passes.
class V53StoreAgedShortestPrefillFirstOrder:
    """Order pending context requests by the prefill work they still need.

    A request's work is the part of its prompt that is not cached yet: the
    remaining context of a request that has started prefilling, or, for one
    that has not, its prompt length minus the reusable prefix the KV cache
    manager reports. Cheap follow-up turns then reach their first token ahead
    of a long cold prompt that arrived earlier, and the long prompt takes what
    is left of the chunk budget.

    Aging bounds the reordering: a request that has gone ``max_wait_passes``
    scheduling passes without being given any context tokens moves ahead of
    every request that has not, and aged requests keep arrival order among
    themselves. A long prompt that keeps receiving what is left of the budget
    therefore never ages, while one that shorter requests keep crowding out
    does. Ties keep arrival order. The clock runs for every active request in
    the context state, including passes in which the batch fills up before the
    scheduler reaches it.

    ``max_age_passes`` N > 0 adds a bound the waiting clock cannot give: a
    request that reached the context state N or more passes ago counts as aged
    too, however much leftover budget it has been given since. A long cold
    prompt that shorter requests keep to a trickle of tokens therefore reaches
    its first token at most N passes plus its own prefill after it arrived.
    With ``aged_lead_every`` K > 1 such a request goes ahead only on every K-th
    pass and takes what is left of the budget on the others, so shorter
    requests keep most passes while it finishes.

    ``first_chunk_max_wait_passes`` M > 0 bounds how long a prompt that fits
    one context step waits for it. Under a long queue (a prefill-decode
    interval holds every context step back for N passes) shortest-first keeps
    serving the newest short prompts, and a mid-size prompt can wait many
    context steps. With M the aged requests split into three tiers, each in
    arrival order: first those aged by ``max_age_passes``, which keeps that
    bound on the oldest prompts; then requests that have not started
    prefilling, have waited M passes and whose uncached prompt fits
    ``first_chunk_max_tokens`` (the step's token budget); then those aged by
    ``max_wait_passes``. Without M every aged request shares one tier, as
    before. Started prompts and longer cold ones keep the ``max_wait_passes``
    and ``max_age_passes`` clocks, so a long prompt is not promoted into
    taking the whole budget pass after pass. The M tier applies on every pass;
    ``aged_lead_every`` paces only the ``max_age_passes`` lead. An M at or
    above ``max_wait_passes`` only orders such first chunks ahead of the other
    requests aged by waiting.

    The reordering may try a request that has not started prefilling ahead of
    one that has. The scheduler therefore never lets the former preempt the
    latter for KV pages: arrival order would have scheduled, and protected,
    the started request first.

    The prefix probe is a radix walk over the prompt, so it runs at most once
    per request and only when there is something to reorder.
    """

    def __init__(
        self,
        max_wait_passes: int,
        store_aware: bool = True,
        max_age_passes: int = 0,
        aged_lead_every: int = 1,
        first_chunk_max_wait_passes: int = 0,
        first_chunk_max_tokens: Optional[int] = None,
    ):
        self.max_wait_passes = max_wait_passes
        # Also count the prefix the KV connector's store (Mooncake) can supply, so
        # a store hit is not ranked as a cold prompt.
        # TLLM_CTX_SRPT_STORE_AWARE=0 ranks on the local cache only.
        self.store_aware = store_aware
        self.max_age_passes = max_age_passes
        self.aged_lead_every = max(aged_lead_every, 1)
        self.first_chunk_max_wait_passes = first_chunk_max_wait_passes
        self.first_chunk_max_tokens = first_chunk_max_tokens
        self._pass = 0
        self._waiting_since: dict[int, int] = {}
        self._arrived_at: dict[int, int] = {}
        self._uncached_estimate: dict[int, int] = {}
        self._store_probe_counts = [0, 0, 0]  # probes, hits, store-only tokens
        # TRTLLM_SCHED_COLLECTIVE_TRACE=1 (diagnostic): request ids this pass asked the store probe for.
        self._trace_probes: list[int] = []
        self._store_probe_last_log = time.monotonic()
        # Requests in the first-chunk tier of the current pass's order; how many
        # of them were admitted since take_first_chunk_aged_admissions().
        self._first_chunk_aged: set[int] = set()
        self._first_chunk_aged_admissions = 0
        self._first_chunk_aged_logged = False

    def describe(self) -> str:
        """The settings, for the scheduler's startup log."""
        text = (
            f"max_wait_passes={self.max_wait_passes}, "
            f"store_aware={self.store_aware}, "
            f"max_age_passes={self.max_age_passes}, "
            f"aged_lead_every={self.aged_lead_every}"
        )
        if self.first_chunk_max_wait_passes > 0:
            text += (
                f", first_chunk_max_wait_passes={self.first_chunk_max_wait_passes}, "
                f"first_chunk_max_tokens={self.first_chunk_max_tokens}"
            )
        return text

    def _uncached_tokens(self, req: LlmRequest, kv_cache_manager) -> int:
        if not req.is_first_context_chunk:
            return req.context_remaining_length
        if _MCB_LOAD_AHEAD and req.context_current_position > 0:
            return req.context_remaining_length
        request_id = req.py_request_id
        estimate = self._uncached_estimate.get(request_id)
        if estimate is None:
            reusable = kv_cache_manager.probe_context_reuse(req)
            if self.store_aware:
                store_end = self._store_prefix_end(req, reusable, kv_cache_manager)
                if store_end is not None and (reusable is None or store_end > reusable):
                    reusable = store_end
            if reusable is None:
                estimate = req.context_remaining_length
            else:
                estimate = max(req.prompt_len - reusable, 1)
            self._uncached_estimate[request_id] = estimate
        return estimate

    def _store_prefix_end(
        self, req: LlmRequest, local_reusable: Optional[int], kv_cache_manager
    ) -> Optional[int]:
        """End of the prompt prefix the KV connector's store can supply *req*, or None.

        Probed once per request (the estimate is cached), from the local depth.
        The probe is side-effect free; without attention DP it is a leader
        broadcast, which holds because every TP rank ranks the same pending
        requests in the same order. Blocks stored later leave the rank
        conservative, never ahead of what the allocation-time query will offer.
        """
        connector = getattr(kv_cache_manager, "kv_connector_manager", None)
        may_serve = getattr(kv_cache_manager, "_connector_may_serve", None)
        if (
            connector is None
            or may_serve is None
            or getattr(req, "py_connector_allocation_reported", False)
            or not may_serve(req)
        ):
            return None
        local_end = max(local_reusable or 0, req.context_current_position)
        if _COLLECTIVE_TRACE:
            self._trace_probes.append(req.py_request_id)
        offered = connector.probe_num_matched_tokens(req, local_end)
        counts = self._store_probe_counts
        counts[0] += 1
        store_end = None
        if offered:
            store_end = min(local_end + offered, req.prompt_len - 1)
            counts[1] += 1
            counts[2] += store_end - local_end
        now = time.monotonic()
        if now - self._store_probe_last_log >= 60.0:
            self._store_probe_last_log = now
            logger.info(
                f"ctx-srpt store probes: probed={counts[0]} with_hit={counts[1]} "
                f"store_tokens={counts[2]}"
            )
        return store_end

    def _trace_pass(self) -> None:
        """Log the store probes and reservations the pass that just ended entered on this rank (diagnostic).

        Every TP rank must log the same counts and checksums for the same pass; the first pass where they differ is
        where the ranks' leader collectives diverged.
        """
        from ..connectors import kv_cache_connector as _kvc

        probes, reserves = self._trace_probes, _kvc.TRACE_RESERVES
        if probes or reserves:
            logger.info(
                f"[SPFTRACE] pass={self._pass} probes={len(probes)} probe_crc={zlib.crc32(repr(probes).encode())} "
                f"reserves={len(reserves)} reserve_crc={zlib.crc32(repr(reserves).encode())} "
                f"probe_ids={probes[:6]} reserve_ids={reserves[:6]}"
            )
        self._trace_probes = []
        del _kvc.TRACE_RESERVES[:]

    def order(
        self,
        pending_ctx: RequestList,
        active_requests: RequestList,
        context_init_state_value: int,
        kv_cache_manager,
        reorder: bool,
    ) -> RequestList:
        """Account one scheduling pass and return *pending_ctx* in admission order.

        *pending_ctx* holds the requests this pass may try; *active_requests*
        all active requests, whose context requests keep their waiting clocks
        even when the pass does not reach them. Requests in other states
        (encoder init) keep their relative order ahead of the context requests.
        With ``reorder`` False the list is returned as is and only the waiting
        bookkeeping advances, which is all a pass that admits no context work
        needs.
        """
        if _COLLECTIVE_TRACE:
            self._trace_pass()
        self._pass += 1
        if self._first_chunk_aged:
            self._first_chunk_aged.clear()
        waiting_ids = {
            r.py_request_id for r in active_requests if r.state_value == context_init_state_value
        }
        for request_id in [rid for rid in self._waiting_since if rid not in waiting_ids]:
            del self._waiting_since[request_id]
            self._arrived_at.pop(request_id, None)
            self._uncached_estimate.pop(request_id, None)
        for request_id in waiting_ids:
            self._waiting_since.setdefault(request_id, self._pass)
            self._arrived_at.setdefault(request_id, self._pass)
        context_reqs = [r for r in pending_ctx if r.state_value == context_init_state_value]
        if not reorder or len(context_reqs) < 2:
            return pending_ctx
        age_leads = self.max_age_passes > 0 and self._pass % self.aged_lead_every == 0
        first_chunk_wait = self.first_chunk_max_wait_passes

        def admission_key(item):
            arrival, req = item
            request_id = req.py_request_id
            if age_leads and self._pass - self._arrived_at[request_id] >= self.max_age_passes:
                return (0, 0, arrival)
            waited = self._pass - self._waiting_since[request_id]
            if (
                first_chunk_wait > 0
                and waited >= first_chunk_wait
                and req.is_first_context_chunk
                and (
                    self.first_chunk_max_tokens is None
                    or self._uncached_tokens(req, kv_cache_manager) <= self.first_chunk_max_tokens
                )
            ):
                self._first_chunk_aged.add(request_id)
                return (0, 1, arrival)
            if waited >= self.max_wait_passes:
                # Without the first-chunk tier, every aged request shares one.
                return (0, 2 if first_chunk_wait > 0 else 0, arrival)
            return (1, self._uncached_tokens(req, kv_cache_manager), arrival)

        ordered = [req for _, req in sorted(enumerate(context_reqs), key=admission_key)]
        others = [r for r in pending_ctx if r.state_value != context_init_state_value]
        return others + ordered

    def record_admitted(self, scheduled_ctx: RequestList) -> None:
        """Restart the waiting clock of every request given context tokens this pass."""
        for req in scheduled_ctx:
            self._waiting_since[req.py_request_id] = self._pass
        if self._first_chunk_aged:
            admitted = [r for r in scheduled_ctx if r.py_request_id in self._first_chunk_aged]
            if admitted and not self._first_chunk_aged_logged:
                self._first_chunk_aged_logged = True
                logger.info(
                    "[V2Scheduler] shortest-prefill-first: first chunk of request "
                    f"{admitted[0].py_request_id} admitted ahead of shorter prefills after "
                    f"waiting {self.first_chunk_max_wait_passes} or more passes "
                    f"(first_chunk_max_wait_passes={self.first_chunk_max_wait_passes}); later "
                    "ones are counted in the prefill-decode interval summary, when that "
                    "interval is set"
                )
            self._first_chunk_aged_admissions += len(admitted)

    def take_first_chunk_aged_admissions(self) -> int:
        """First chunks admitted from the first-chunk tier since the last call."""
        count, self._first_chunk_aged_admissions = self._first_chunk_aged_admissions, 0
        return count

    def prioritize(self, request_id: int) -> None:
        """Order a not-yet-started request ahead of every request with a nonzero estimate.

        Its uncached estimate becomes zero, so among requests that have not
        aged it is tried first (ties keep arrival order).
        """
        self._uncached_estimate[request_id] = 0


#: The orders aged by scheduling passes: ``record_admitted`` takes the scheduled requests.
_PASS_AGED_ORDERS = (PassAgedShortestPrefillFirstOrder, V53StoreAgedShortestPrefillFirstOrder)


class _LookaheadEntry:
    """A first context chunk whose admission lookahead has started."""

    __slots__ = ("req", "resumed", "on_side_stream")

    def __init__(self, req: LlmRequest):
        self.req = req
        # False while only the reuse claim is made (cache suspended).
        self.resumed = False
        # Resumed on the KV cache manager's side stream, not yet rejoined.
        self.on_side_stream = False


class ContextAdmissionLookahead:
    """Prepare a context pass's first chunks during the generation steps before it.

    Admitting a first context chunk is mostly host work that does not depend
    on the step it lands in: ``prepare_context`` matches the prompt against
    the radix tree and claims the reusable prefix, then resumes the claim onto
    the GPU (eviction, onboarding copies, a lock on every page). Its cost grows
    with the reused prefix rather than with the chunk. Under
    ``PrefillDecodeInterval`` it all falls on the one pass that admits context,
    while the generation steps before that pass leave the host waiting on the
    device.

    With ``passes`` N, in each of the N generation steps before a context pass
    the executor calls ``KVCacheV2Scheduler.lookahead_admit_context`` once the
    step's forward is queued. It predicts which first chunks the pass will
    admit (the pass's own order and token budget) and runs their
    ``prepare_context`` now, spending at most ``block_budget`` units per step:
    a claim costs the request's prompt blocks, a resume twice its claimed
    blocks, and a prefix probe the order needs its prompt blocks. A request
    whose claim and resume do not both fit is claimed in one step and resumed
    in a later one; the first piece of work in a step always runs, so a prompt
    larger than the budget still advances one half per step. At the pass,
    ``prepare_context`` finds the cache active and only settles the cursor.

    Lookahead decides nothing about admission. The pass admits by its own
    rules, and every prepared request it does not admit is released at the
    end of that pass, as a failed admission would be. Prepared requests also
    give way at once: a generation request short of pages, or a context
    request the pass refuses for pages, releases the prepared requests the
    pass has not reached yet and retries. No step prepares while the GPU pool
    is above ``max_util_for_resume``.

    A resume makes its cache's stream wait for the page copies it starts. On
    the execution stream that wait falls on the next generation step. With
    ``side_stream`` the resume runs on the KV cache manager's side stream
    instead, and the cache rejoins the execution stream when its context pass
    reaches it, so only that pass's forward waits for the copies.

    Every input is a pure function of the scheduling decisions, the request
    set and the KV cache manager's state, so ranks that schedule the same
    requests stay in lockstep. Wall time is read for the summary log only.
    """

    # Work units per resumed block: the resume walks the claimed blocks
    # several times (activate, migrate, lock), about twice the claim's walk.
    RESUME_COST_PER_BLOCK = 2

    def __init__(self, passes: int, block_budget: int, side_stream: bool = False):
        if passes <= 0:
            raise ValueError(f"passes must be positive, got {passes}")
        if block_budget <= 0:
            raise ValueError(f"block_budget must be positive, got {block_budget}")
        self.passes = passes
        self.block_budget = block_budget
        self.side_stream = side_stream
        # Request id -> entry, in the order lookahead started them.
        self.held: dict[int, _LookaheadEntry] = {}
        # Set when the KV pool refused a claim or resume ahead of the pass:
        # retrying every step would repeat the refused work, so lookahead
        # waits for the pass, which tries again by its own rules.
        self.refused = False
        self.stats: Counter = Counter()
        self.engaged_logged = False

    def in_window(self, remaining: int) -> bool:
        """Whether a step leaving *remaining* interval passes is among the ``passes`` before one."""
        return remaining < self.passes

    def prune(self, active_ids: set[int], kv_cache_map) -> None:
        """Forget requests that left, or whose cache something else released."""
        for request_id in [
            rid for rid in self.held if rid not in active_ids or rid not in kv_cache_map
        ]:
            del self.held[request_id]
            self.stats["dropped"] += 1


class KVCacheV2Scheduler(RequestScheduler):
    """Interleaved scheduler for KV Cache Manager V2.

    Merges capacity checking (KV cache allocation via resize()) and token budget
    assignment into one unified loop.
    """

    # KVRG defaults keep the stock path for an instance built without __init__.
    _kvrg_mode = "off"
    _kvrg_track = False
    _kvrg_bypass = False
    _kvrg_iter = 0

    # Per-request context chunk cap (TLLM_CTX_REQUEST_CHUNK_CAP); see __init__.
    _ctx_request_chunk_cap: Optional[int] = None
    _ctx_chunk_cap_eligible_share = False
    _ctx_chunk_cap_this_pass: Optional[int] = None

    # Context admission lookahead (TRTLLM_SCHED_LOOKAHEAD_ADMIT_PASSES); see __init__.
    _admission_lookahead: Optional["ContextAdmissionLookahead"] = None
    _lookahead_reached: "set[int] | frozenset[int]" = frozenset()

    # Scheduling passes between two summaries of the prefill-decode interval.
    _CONTEXT_ADMISSION_LOG_PASSES = 4096

    # Opt-in (TRTLLM_PP_CTX_KEEP_STARTED=1): started prefills go before first
    # chunks and are not preempted by them. Off unless __init__ reads the knob.
    _keep_started_prefills = False
    # Size above which the opt-in prefix-skip caches are pruned.
    _PREFIX_SKIP_STATE_MAX_ENTRIES = 4096

    def __init__(
        self,
        max_batch_size: int,
        max_num_tokens: Optional[int],
        kv_cache_manager: object,  # KVCacheManagerV2
        scheduler_policy: CapacitySchedulerPolicy,
        ctx_chunk_config: Optional[tuple] = None,
        peft_cache_manager: object | None = None,
        scheduler_capacity: Optional[int] = None,
        no_schedule_until_state: LlmRequestState = LlmRequestState.CONTEXT_INIT,
        no_schedule_after_state: LlmRequestState = LlmRequestState.GENERATION_TO_COMPLETE,
        draft_kv_cache_manager: object | None = None,  # KVCacheManagerV2 for MTP draft layers
        cross_kv_cache_manager: object | None = None,  # KVCacheManagerV2 for enc-dec cross-attn
        enable_prefix_aware_scheduling: bool = True,
        enable_recompute_pause: bool = True,
    ) -> None:
        self.max_num_tokens = max_num_tokens
        self._stalled_schedules = 0
        self.max_num_requests = (
            scheduler_capacity if scheduler_capacity is not None else max_batch_size
        )
        from ..kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        assert isinstance(kv_cache_manager, KVCacheManagerV2), (
            f"KVCacheV2Scheduler requires KVCacheManagerV2, got {type(kv_cache_manager).__name__}"
        )
        self.kv_cache_manager = kv_cache_manager
        self.draft_kv_cache_manager = draft_kv_cache_manager
        self.enable_joint_kv_cache_reuse = kv_cache_manager.enable_joint_kv_cache_reuse
        # The draft pool to keep in lockstep with the target, or None when
        # unpaired. Resolved once so the admission paths cannot disagree.
        self._joint_draft_manager = (
            draft_kv_cache_manager if self.enable_joint_kv_cache_reuse else None
        )
        self.cross_kv_cache_manager = cross_kv_cache_manager
        self.enable_prefix_aware_scheduling = enable_prefix_aware_scheduling
        self.enable_recompute_pause = enable_recompute_pause
        # Every input to the prefix-aware skip is fixed for this scheduler's
        # lifetime: the knob is a constructor argument, and both manager
        # attributes are assigned once in ``KVCacheManagerV2.__init__``. Resolve
        # the gate here rather than re-deriving it on every schedule_request.
        self._prefix_skip_enabled = (
            enable_prefix_aware_scheduling
            and kv_cache_manager.enable_block_reuse
            and self._skip_pays_off_under_reuse_policy()
        )
        if scheduler_policy != CapacitySchedulerPolicy.MAX_UTILIZATION:
            logger.warning(
                "KVCacheV2Scheduler only supports MAX_UTILIZATION for now, "
                f"got {scheduler_policy.name}, setting to MAX_UTILIZATION"
            )
            scheduler_policy = CapacitySchedulerPolicy.MAX_UTILIZATION
        self.policy = scheduler_policy
        self.peft_cache_manager = peft_cache_manager

        # Chunking config.
        self.chunking_enabled = False
        self.chunking_policy: Optional[ContextChunkingPolicy] = None
        self.chunk_unit_size = 0
        self.max_context_length = max_num_tokens
        self.tokens_per_block = kv_cache_manager.tokens_per_block
        self.has_cp_helix = kv_cache_manager._has_cp_helix
        draft_mgr_name = (
            type(draft_kv_cache_manager).__name__ if draft_kv_cache_manager is not None else "None"
        )
        cross_mgr_name = (
            type(cross_kv_cache_manager).__name__ if cross_kv_cache_manager is not None else "None"
        )
        logger.info(
            f"KVCacheV2Scheduler: tokens_per_block={self.tokens_per_block}, "
            f"max_num_tokens={max_num_tokens}, max_batch_size={max_batch_size}, "
            f"draft_mgr={draft_mgr_name}, cross_mgr={cross_mgr_name}, "
            f"enable_prefix_aware_scheduling={enable_prefix_aware_scheduling}, "
            f"prefix_skip_enabled={self._prefix_skip_enabled}, "
            f"enable_recompute_pause={enable_recompute_pause}"
        )
        if ctx_chunk_config is not None:
            self.chunking_enabled = True
            self.chunking_policy = ctx_chunk_config[0]
            self.chunk_unit_size = ctx_chunk_config[1]

        # State value caches for fast comparison.
        # Default range [CONTEXT_INIT, GENERATION_TO_COMPLETE) matches C++
        # MicroBatchScheduler. For encoder-decoder models, caller should pass
        # no_schedule_until_state=ENCODER_INIT to widen the range (same as
        # C++ trtEncoderModel which passes kENCODER_INIT).
        self.no_schedule_until_state = no_schedule_until_state
        self.no_schedule_after_state = no_schedule_after_state
        self._no_schedule_until_state_value = no_schedule_until_state.value
        self._no_schedule_after_state_value = no_schedule_after_state.value
        self._context_init_state_value = LlmRequestState.CONTEXT_INIT.value
        self._encoder_init_state_value = LlmRequestState.ENCODER_INIT.value
        self._disagg_gen_init_state_value = LlmRequestState.DISAGG_GENERATION_INIT.value
        self._gen_to_complete_state_value = LlmRequestState.GENERATION_TO_COMPLETE.value

        # Opt-in (default off): on the disagg generation server, schedule
        # just-arrived generation-only requests (first token not yet emitted)
        # ahead of older in-flight decodes to reduce TTFT under budget
        # pressure. See _schedule_loop.
        self._prioritize_first_token_gen = (
            os.environ.get("TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN", "0") == "1"
        )

        # Registered by PyExecutor; see set_async_transfer_manager.
        self._async_transfer_manager = None

        # Opt-in (default off, TLLM_KV_DISAGG_GEN_FIT_GATE): the manager's
        # size-aware generation-init fit gate. With it, generation-init
        # admission keeps arrival order within a pass; see _schedule_loop.
        fit_gate = getattr(kv_cache_manager, "disagg_gen_fit_gate", None)
        self._disagg_gen_fit_gate = fit_gate if isinstance(fit_gate, DisaggGenFitGate) else None

        # Opt-out escape hatch for the blocked-pending-context fast path (see
        # _pending_ctx_certainly_blocked). On by default: the skip is decision-
        # neutral by construction; the env var exists to measure it or rule it
        # out in the field.
        self._skip_blocked_pending_ctx = (
            os.environ.get("TLLM_SCHEDULER_DISABLE_BLOCKED_CTX_SKIP", "0") != "1"
        )

        # Opt-in (default off) extensions of the prefix-aware skip. With all
        # three unset, the skip behaves as described in
        # _collect_contributed_blocks.
        #
        # TRTLLM_SCHED_PREFIX_SKIP_PENDING=1: a started context request that is
        # not in flight this pass also registers the block it is about to
        # commit, so a first chunk sharing that prefix waits for it instead of
        # recomputing the shared prefix. Under the overlap executor a long
        # prefill is in flight only every other pass, and with an admission
        # order other than arrival order a duplicate can otherwise be tried
        # ahead of its contributor. A request is deferred at most
        # TRTLLM_SCHED_PREFIX_SKIP_MAX_DEFER_PASSES times before it is
        # admitted; the count restarts once it is scheduled.
        self._prefix_skip_pending = os.environ.get("TRTLLM_SCHED_PREFIX_SKIP_PENDING", "0") == "1"
        self._prefix_skip_max_defer_passes = _read_non_negative_int_env(
            "TRTLLM_SCHED_PREFIX_SKIP_MAX_DEFER_PASSES", 2048
        )
        self._prefix_skip_defer_passes: dict[int, int] = {}
        # TRTLLM_SCHED_PREFIX_SKIP_KEY_CACHE=1: cache a started context
        # request's first-new-block key on its committed token count. The key
        # moves only when the request commits blocks, so a pass re-probes only
        # the requests whose previous chunk landed. The key is advisory (it
        # only gates deferrals). A deferred first chunk also keeps its key:
        # while that key is still some contributor's next block, the first
        # chunk is deferred again without re-walking its prompt.
        self._prefix_skip_key_cache = (
            os.environ.get("TRTLLM_SCHED_PREFIX_SKIP_KEY_CACHE", "0") == "1"
        )
        self._continuation_key_cache: dict[int, tuple[int, bytes | None]] = {}
        self._deferred_first_block_key: dict[int, bytes] = {}
        # TRTLLM_SCHED_PREFIX_SKIP_PRIORITIZE=1 (with
        # TRTLLM_SCHED_SHORTEST_PREFILL_FIRST=1): once the skip defers a
        # request, its shortest-prefill-first work counts as zero, so its key
        # is its arrival clock reading alone. The estimate was
        # taken before the contributor computed the shared prefix, so it
        # overstates the work left and would queue the request behind short
        # ones while the contributor's sliding-window pages at the divergence
        # point age out.
        self._prefix_skip_prioritize = (
            os.environ.get("TRTLLM_SCHED_PREFIX_SKIP_PRIORITIZE", "0") == "1"
        )
        if self._prefix_skip_pending or self._prefix_skip_key_cache or self._prefix_skip_prioritize:
            logger.info(
                "KVCacheV2Scheduler prefix-aware skip: "
                f"pending_contributors={self._prefix_skip_pending} "
                f"(max_defer_passes={self._prefix_skip_max_defer_passes}), "
                f"key_cache={self._prefix_skip_key_cache}, "
                f"prioritize_deferred={self._prefix_skip_prioritize}"
            )

        # Context admission, off by default: PrefillDecodeInterval, with
        # ContextPageBackoff at the same interval, and ShortestPrefillFirstOrder
        # (arrival order without it).
        interval = _read_non_negative_int_env("TRTLLM_SCHED_PREFILL_DECODE_INTERVAL", 0)
        self._prefill_decode_interval = PrefillDecodeInterval(interval) if interval > 0 else None
        self._ctx_page_backoff = ContextPageBackoff(interval) if interval > 0 else None
        self._shortest_prefill_first = None
        # Two shortest-prefill-first orders. With any of _PASS_AGED_SPF_ENVS set,
        # PassAgedShortestPrefillFirstOrder (aged by scheduling passes);
        # otherwise ShortestPrefillFirstOrder (aged by admitted context tokens).
        pass_aged_envs = [name for name in _PASS_AGED_SPF_ENVS if os.environ.get(name, "").strip()]
        spf_order = os.environ.get(SPF_ORDER_ENV, "").strip()
        if spf_order not in ("", SPF_ORDER_V53_STORE_AGED):
            raise ValueError(
                f"{SPF_ORDER_ENV} must be unset or {SPF_ORDER_V53_STORE_AGED}, got {spf_order!r}"
            )
        if spf_order and os.environ.get("TRTLLM_SCHED_SHORTEST_PREFILL_FIRST", "0") == "1":
            if os.environ.get(_AGING_FACTOR_ENV, "").strip():
                raise ValueError(
                    f"{_AGING_FACTOR_ENV} and {SPF_ORDER_ENV}={spf_order} select two different "
                    "shortest-prefill-first orders; set only one of them"
                )
            # The store-aged order with its own settings and defaults.
            self._shortest_prefill_first = V53StoreAgedShortestPrefillFirstOrder(
                _read_non_negative_int_env("TRTLLM_SCHED_SPF_MAX_WAIT_PASSES", 128),
                store_aware=os.environ.get("TLLM_CTX_SRPT_STORE_AWARE", "1").strip() != "0",
                max_age_passes=_read_non_negative_int_env("TRTLLM_SCHED_SPF_MAX_AGE_PASSES", 0),
                aged_lead_every=_read_non_negative_int_env("TRTLLM_SCHED_SPF_AGED_LEAD_EVERY", 1),
                first_chunk_max_wait_passes=_read_non_negative_int_env(
                    "TRTLLM_SCHED_SPF_FIRST_CHUNK_MAX_WAIT_PASSES", 0
                ),
                first_chunk_max_tokens=max_num_tokens,
            )
        elif os.environ.get("TRTLLM_SCHED_SHORTEST_PREFILL_FIRST", "0") == "1":
            if pass_aged_envs:
                if os.environ.get(_AGING_FACTOR_ENV, "").strip():
                    raise ValueError(
                        f"{_AGING_FACTOR_ENV} and {', '.join(pass_aged_envs)} select two "
                        "different shortest-prefill-first orders; set only one of them"
                    )
                self._shortest_prefill_first = PassAgedShortestPrefillFirstOrder(
                    _read_non_negative_int_env("TRTLLM_SCHED_SPF_MAX_WAIT_PASSES", 128),
                    max_age_passes=_read_non_negative_int_env("TRTLLM_SCHED_SPF_MAX_AGE_PASSES", 0),
                    aged_lead_every=_read_non_negative_int_env(
                        "TRTLLM_SCHED_SPF_AGED_LEAD_EVERY", 1
                    ),
                    first_chunk_max_wait_passes=_read_non_negative_int_env(
                        "TRTLLM_SCHED_SPF_FIRST_CHUNK_MAX_WAIT_PASSES", 0
                    ),
                    first_chunk_max_tokens=max_num_tokens,
                )
                if os.environ.get("TLLM_CTX_SRPT_STORE_AWARE", "").strip():
                    logger.warning(
                        "TLLM_CTX_SRPT_STORE_AWARE is ignored: the pass-aged "
                        f"shortest-prefill-first order ({', '.join(pass_aged_envs)}) ranks on "
                        "the local cache only"
                    )
            else:
                self._shortest_prefill_first = ShortestPrefillFirstOrder(
                    _read_non_negative_int_env(
                        _AGING_FACTOR_ENV, ShortestPrefillFirstOrder.DEFAULT_AGING_FACTOR
                    ),
                    store_aware=os.environ.get("TLLM_CTX_SRPT_STORE_AWARE", "1").strip() != "0",
                )
        else:
            if os.environ.get(_AGING_FACTOR_ENV, "").strip():
                logger.warning(
                    f"{_AGING_FACTOR_ENV} is ignored: it applies only with "
                    "TRTLLM_SCHED_SHORTEST_PREFILL_FIRST=1"
                )
            if pass_aged_envs:
                logger.warning(
                    f"{', '.join(pass_aged_envs)} ignored: they apply only with "
                    "TRTLLM_SCHED_SHORTEST_PREFILL_FIRST=1"
                )
            if spf_order:
                logger.warning(
                    f"{SPF_ORDER_ENV} is ignored: it applies only with "
                    "TRTLLM_SCHED_SHORTEST_PREFILL_FIRST=1"
                )
        if os.environ.get("TRTLLM_SCHED_CTX_PAGE_BACKOFF_PASSES", "").strip():
            logger.warning(
                "TRTLLM_SCHED_CTX_PAGE_BACKOFF_PASSES is ignored: the context page backoff "
                "runs at TRTLLM_SCHED_PREFILL_DECODE_INTERVAL when that is set"
            )
        self._context_admission_stats: Counter = Counter()
        # Opt-in (default off): finish started prefills before starting new
        # ones; see _admissible_pending_ctx.
        self._keep_started_prefills = os.environ.get(KEEP_STARTED_PREFILLS_ENV, "0").strip() == "1"
        if self._keep_started_prefills:
            logger.info(
                "KVCacheV2Scheduler context admission: started prefills go ahead of "
                f"first chunks ({KEEP_STARTED_PREFILLS_ENV}=1)"
            )
        # Set by the context admission paths when the KV pool refused pages
        # during the current pass.
        self._ctx_page_refused = False
        # Store lookup prefetch target: None until resolved, False when off (TRTLLM_MOONCAKE_STORE_LOOKUP_PREFETCH).
        self._store_prefetch_worker = None
        # Opt-in two-phase admission (TRTLLM_MOONCAKE_STORE_ADMIT_DEFER_PASSES, default 0 = off; needs the lookup
        # prefetch): a first-chunk context request the store may serve is held for this many passes after it first
        # becomes a candidate, while the prefetch thread runs its store lookup, then admitted with the cached result.
        # Every decision reads scheduler state only (never whether a rank's prefetch finished), so TP ranks agree.
        # A pass that would otherwise admit no context work defers nothing (no idle step for a deferral).
        self._admit_defer_passes = _read_non_negative_int_env(
            "TRTLLM_MOONCAKE_STORE_ADMIT_DEFER_PASSES", 0
        )
        self._admit_seen: Dict[int, int] = {}
        self._admit_deferred: RequestList = []
        self._admit_defer_counts = [0, 0, 0]  # deferred, bypassed passes, admitted after deferral
        self._admit_defer_log_at = 0.0
        # Opt-in (default off) host-time accounting of context admission.
        self._admission_diag = None
        if os.environ.get("TRTLLM_SCHED_ADMISSION_DIAG", "0") == "1":
            diag = _AdmissionDiagnostics(
                log_passes=_read_non_negative_int_env("TRTLLM_SCHED_ADMISSION_DIAG_PASSES", 1024)
                or 1024
            )
            self._prepare_context_pair = diag.wrap("prepare", self._prepare_context_pair)
            self._try_allocate_context = diag.wrap("allocate", self._try_allocate_context)
            self.release_context_admission = diag.wrap("release", self.release_context_admission)
            self._admission_diag = diag
        if self._admission_diag is not None:
            logger.info("KVCacheV2Scheduler admission diagnostics on")
        if self._prefill_decode_interval is not None or self._shortest_prefill_first is not None:
            order = self._shortest_prefill_first
            logger.info(
                "KVCacheV2Scheduler context admission: "
                f"{order.describe() if order is not None else 'arrival order'}, "
                f"prefill_decode_interval={interval}"
            )
        # Opt-in (default off): prepare the caches of pending first context
        # chunks on the last N passes the prefill-decode interval defers; see
        # _prepare_context_ahead.
        self._prepare_ahead_passes = 0
        self._prepare_ahead_max_util = 0.0
        self._prepared_ahead: dict[int, LlmRequest] = {}
        self._prepared_ahead_tokens = 0
        self._ahead_stopped = False
        self._ahead_pass = 0
        self._ahead_seen: dict[int, int] = {}
        self._ahead_seeded: set[int] = set()
        self._ahead_release: RequestList = []
        self._ahead_stats: Counter = Counter()
        ahead = _read_non_negative_int_env("TRTLLM_SCHED_PREPARE_AHEAD_PASSES", 0)
        if ahead > 0:
            if self._prepare_ahead_supported():
                resume_gate = kv_cache_manager.impl.init_config.max_util_for_resume
                raw = os.environ.get("TRTLLM_SCHED_PREPARE_AHEAD_MAX_UTIL", "").strip()
                max_util = float(raw) if raw else 0.5 * resume_gate
                if not 0.0 < max_util <= resume_gate:
                    raise ValueError(
                        "TRTLLM_SCHED_PREPARE_AHEAD_MAX_UTIL must be in (0, "
                        f"max_util_for_resume={resume_gate}], got {raw!r}"
                    )
                self._prepare_ahead_passes = ahead
                self._prepare_ahead_max_util = max_util
                logger.info(
                    f"KVCacheV2Scheduler context prepare-ahead: passes={ahead}, "
                    f"max_util={max_util:.3f}"
                )
            else:
                logger.warning(
                    "TRTLLM_SCHED_PREPARE_AHEAD_PASSES is set but needs the prefill-decode "
                    "interval, chunked prefill, ALL_REUSABLE block reuse and no draft, cross "
                    "or connector KV manager; prepare-ahead stays off"
                )

        # Opt-in (default off): while several
        # context requests can take a chunk, cap each one's chunk at
        # max(TLLM_CTX_REQUEST_CHUNK_CAP, its even share of the budget still left among
        # the requests still able to take a chunk this pass), so long prompts interleave
        # with shorter ones instead of taking the whole step. A lone eligible request
        # keeps the full budget; forced (snapshot) chunking is not capped.
        # TLLM_CTX_CHUNK_CAP_ELIGIBLE_SHARE=0 divides the whole budget over every
        # candidate instead.
        self._ctx_request_chunk_cap = self._resolve_ctx_request_chunk_cap(
            os.environ.get("TLLM_CTX_REQUEST_CHUNK_CAP", "")
        )
        self._ctx_chunk_cap_eligible_share = (
            self._ctx_request_chunk_cap is not None
            and os.environ.get("TLLM_CTX_CHUNK_CAP_ELIGIBLE_SHARE", "1").strip() != "0"
        )
        self._ctx_chunk_cap_this_pass: Optional[int] = None

        # Opt-in (default off): the out-of-pages context retry gate; see KVRG above.
        self._kvrg_mode = _kvrg_mode_from_env()
        if self._kvrg_mode != "off":
            self._kvrg_init()

        # Opt-in (default off): prepare a context pass's first chunks during
        # the generation steps before it; see ContextAdmissionLookahead.
        self._admission_lookahead: Optional[ContextAdmissionLookahead] = None
        # Ids of the requests the current pass's phase 2 has tried so far.
        self._lookahead_reached: set[int] = set()
        lookahead_passes = _read_non_negative_int_env("TRTLLM_SCHED_LOOKAHEAD_ADMIT_PASSES", 0)
        if lookahead_passes > 0:
            unsupported = self._admission_lookahead_unsupported()
            if unsupported is not None:
                logger.warning(
                    f"KVCacheV2Scheduler context admission lookahead stays off: {unsupported}"
                )
            else:
                block_budget = _read_positive_int_env("TRTLLM_SCHED_LOOKAHEAD_ADMIT_BLOCKS", 8192)
                # The resumes run on the KV cache manager's side stream unless
                # TRTLLM_SCHED_LOOKAHEAD_ADMIT_SIDE_STREAM=0.
                self._admission_lookahead = ContextAdmissionLookahead(
                    min(lookahead_passes, self._prefill_decode_interval.interval),
                    block_budget,
                    side_stream=os.environ.get("TRTLLM_SCHED_LOOKAHEAD_ADMIT_SIDE_STREAM", "1")
                    != "0",
                )
                logger.info(
                    "KVCacheV2Scheduler context admission lookahead: "
                    f"passes={self._admission_lookahead.passes}, "
                    f"block_budget={block_budget}, "
                    f"side_stream={self._admission_lookahead.side_stream}"
                )
        if self._prepare_ahead_passes and self._admission_lookahead is not None:
            # Both claim first-chunk caches ahead of the admitting pass and release the
            # ones it does not use; run together they would hold the same requests twice.
            logger.warning(
                "TRTLLM_SCHED_PREPARE_AHEAD_PASSES and TRTLLM_SCHED_LOOKAHEAD_ADMIT_PASSES are "
                "both set; context admission lookahead is used and prepare-ahead stays off"
            )
            self._prepare_ahead_passes = 0
        if isinstance(self._shortest_prefill_first, V53StoreAgedShortestPrefillFirstOrder):
            # These read ShortestPrefillFirstOrder's token clock and estimates.
            incompatible = [
                name
                for name, on in (
                    ("TRTLLM_SCHED_PREPARE_AHEAD_PASSES", bool(self._prepare_ahead_passes)),
                    (
                        "TRTLLM_SCHED_LOOKAHEAD_ADMIT_PASSES",
                        self._admission_lookahead is not None,
                    ),
                )
                if on
            ]
            if incompatible:
                raise ValueError(
                    f"{', '.join(incompatible)} need the shortest-prefill-first order aged by "
                    f"admitted context tokens ({_AGING_FACTOR_ENV}); unset {SPF_ORDER_ENV}"
                )
        if isinstance(self._shortest_prefill_first, PassAgedShortestPrefillFirstOrder):
            # These read ShortestPrefillFirstOrder's token clock and estimates.
            incompatible = [
                name
                for name, on in (
                    ("TRTLLM_SCHED_PREFIX_SKIP_PRIORITIZE", self._prefix_skip_prioritize),
                    ("TRTLLM_SCHED_PREPARE_AHEAD_PASSES", bool(self._prepare_ahead_passes)),
                    (
                        "TRTLLM_SCHED_LOOKAHEAD_ADMIT_PASSES",
                        self._admission_lookahead is not None,
                    ),
                )
                if on
            ]
            if incompatible:
                raise ValueError(
                    f"{', '.join(incompatible)} need the shortest-prefill-first order aged by "
                    f"admitted context tokens ({_AGING_FACTOR_ENV}); unset "
                    f"{', '.join(n for n in _PASS_AGED_SPF_ENVS if os.environ.get(n, '').strip())}"
                )

    def _resolve_ctx_request_chunk_cap(self, raw: str) -> Optional[int]:
        try:
            cap = int(raw) if raw.strip() else 0
        except ValueError:
            raise ValueError(f"TLLM_CTX_REQUEST_CHUNK_CAP must be an integer, got {raw!r}")
        if cap <= 0:
            return None
        if not self.chunking_enabled:
            logger.warning("TLLM_CTX_REQUEST_CHUNK_CAP is ignored: chunked prefill is disabled")
            return None
        unit = max(self.chunk_unit_size, 1)
        cap = max(unit, cap // unit * unit)
        logger.info(
            f"KVCacheV2Scheduler: per-request context chunk cap {cap} tokens while other "
            "context requests are pending (TLLM_CTX_REQUEST_CHUNK_CAP)"
        )
        return cap

    def _ctx_chunk_cap_for_share(
        self, remaining_budget: Optional[int], num_eligible: int
    ) -> Optional[int]:
        """The chunk cap of the next request, given the budget it shares with *num_eligible*."""
        if self._ctx_request_chunk_cap is None or num_eligible <= 1:
            return None
        if remaining_budget is None:
            return self._ctx_request_chunk_cap
        unit = max(self.chunk_unit_size, 1)
        share = remaining_budget // num_eligible // unit * unit
        return max(self._ctx_request_chunk_cap, share)

    def _admission_lookahead_unsupported(self) -> Optional[str]:
        """Why context admission lookahead cannot run here, or None when it can."""
        mgr = self.kv_cache_manager
        if self._prefill_decode_interval is None:
            return "it needs TRTLLM_SCHED_PREFILL_DECODE_INTERVAL to place the context pass"
        if not self.chunking_enabled:
            return "it needs chunked prefill"
        if not mgr.enable_block_reuse:
            return "block reuse is off, so there is no claim to prepare"
        if not mgr.has_cache_tier_below_gpu:
            return (
                "without a cache tier below GPU, a pass short of pages preempts a started "
                "request before lookahead could give its pages back"
            )
        if self._joint_draft_manager is not None:
            return "joint target/draft KV reuse claims both pools at once"
        if self.cross_kv_cache_manager is not None:
            return "encoder-decoder cross KV is not supported"
        if getattr(mgr, "kv_connector_manager", None) is not None:
            return "a KV connector is attached"
        if self.has_cp_helix:
            return "helix context parallelism is not supported"
        if self._kvrg_mode != "off":
            return "the out-of-pages context retry gate (TRTLLM_M31_KVRG) replays refusals"
        if getattr(type(mgr), "prepare_expect_snapshot_points", None) is not None:
            return "recurrent-state snapshot points are not supported"
        return None

    @property
    def admission_lookahead_enabled(self) -> bool:
        """Whether the executor should call ``lookahead_admit_context``."""
        return self._admission_lookahead is not None

    def disable_admission_lookahead(self, reason: str) -> None:
        """Turn lookahead off before any scheduling, for an executor that cannot drive it."""
        if self._admission_lookahead is not None:
            logger.warning(f"KVCacheV2Scheduler context admission lookahead stays off: {reason}")
            self._admission_lookahead = None

    def set_async_transfer_manager(self, mgr) -> None:
        """Register the AsyncTransferManager the deadlock detector consults.

        A finished disaggregated context sender leaves active_requests once its
        response is emitted, but the transfer manager still owns its pinned KV
        pages until the send lands. Without this reference the detector cannot
        see those pages and reports a false deadlock.
        """
        self._async_transfer_manager = mgr

    @property
    def scheduling_state_range(
        self,
    ) -> tuple[LlmRequestState, LlmRequestState]:
        return self.no_schedule_until_state, self.no_schedule_after_state

    def schedule_request(
        self, active_requests: RequestList, inflight_request_ids: set[int]
    ) -> SchedulerOutput:
        active_requests = drop_decoder_context_requests_waiting_for_encoder_output(active_requests)
        if self._kvrg_track:
            self._kvrg_iter += 1
        # Main scheduling loop
        (
            scheduled_encoder,
            scheduled_ctx,
            scheduled_gen,
            evicted,
            recompute_paused,
            disagg_candidates,
            has_chunking,
        ) = self._schedule_loop(active_requests, inflight_request_ids)
        if self._kvrg_track and self._kvrg_cnt:
            self._kvrg_maybe_log()
        if self.record_context_admission_order:
            # Allocation order; the sort below reorders the batch.
            self.last_context_admission_order = [req.request_id for req in scheduled_ctx]

        # Sort by LoRA task ID
        scheduled_encoder.sort(key=_get_lora_task_id)
        self._sort_requests(scheduled_ctx, scheduled_gen, has_chunking)

        return SchedulerOutput(
            encoder_requests=scheduled_encoder,
            context_requests=scheduled_ctx,
            generation_requests=scheduled_gen,
            paused_requests=evicted,
            recompute_paused_requests=recompute_paused,
            fitting_disagg_gen_init_requests=disagg_candidates,
            num_fitting_requests=(len(scheduled_encoder) + len(scheduled_ctx) + len(scheduled_gen)),
        )

    # ---- Main scheduling loop ----

    def _schedule_loop(self, active_requests, inflight_request_ids):
        scheduled_ctx: RequestList = []
        scheduled_encoder: RequestList = []
        scheduled_gen: RequestList = []
        evicted: RequestList = []
        recompute_paused: RequestList = []
        disagg_candidates: RequestList = []
        scheduled_beam_width = 0
        has_chunking = False

        if self._ahead_release:
            # Before phase 1, so generation growth sees the pool it would
            # have seen without prepare-ahead.
            self._release_unadmitted_ahead()

        budget = BudgetTracker(
            self.max_num_tokens,
            self.max_num_requests,
            self.peft_cache_manager,
        )

        # Use indexed iteration (while + req_it_end) so that MAX_UTIL
        # eviction can shrink the range from the tail.
        requests_list = list(active_requests)

        # Opt-in: prioritize disagg-gen first-token requests (see __init__).
        # py_decoding_iter == 0 covers DISAGG_GENERATION_INIT /
        # TRANS_IN_PROGRESS / TRANS_COMPLETE. A stable sort keeps FIFO arrival
        # order within each class; no-op without generation-only requests.
        if self._prioritize_first_token_gen:
            requests_list.sort(
                key=lambda req: (
                    0 if (req.is_generation_only_request and req.py_decoding_iter == 0) else 1
                )
            )

        req_it_end = len(requests_list)
        recompute_pause_state = _RecomputePauseState(req_it_end)
        req_it = 0
        if self._admission_lookahead is not None:
            self._lookahead_reached.clear()

        # Context requests are always deferred to a second phase so that
        # generation requests are fully accounted for in the budget before
        # any context request competes for resources.  This mirrors the
        # two-phase approach of the old KVCacheV2DummyScheduler and
        # prevents PEFT adapter eviction failures when gen requests hold
        # adapters that can't be evicted mid-iteration.
        pending_ctx: RequestList = []

        # Pre-claim PEFT pages for GENERATION_TO_COMPLETE requests.
        # In the overlap executor these requests are no longer scheduled
        # (state outside schedulable range) but their adapters haven't
        # been released yet (mark_request_done runs after prepare_resources
        # in the next iteration).  Without this, the budget would appear
        # empty and context requests with a different adapter could be
        # admitted, causing ensure_batch to crash when it can't evict the
        # still-active adapter.
        for req in requests_list:
            if req.state_value == self._gen_to_complete_state_value:
                budget.pre_claim_peft(req)

        fit_gate = self._disagg_gen_fit_gate
        if fit_gate is not None:
            # Residents without an active cache get their pages back before any
            # generation-init of this pass takes them.
            fit_gate.begin_pass(self._residents_without_active_cache(requests_list))

        # --- Phase 1: generation / disagg only ---
        while req_it < req_it_end:
            req = requests_list[req_it]

            if req_it in recompute_pause_state.victim_indices:
                req_it += 1
                continue

            # --- Filter ---
            if req.request_id in inflight_request_ids:
                req_it += 1
                continue

            req_state_value = req.state_value

            # Disagg gen init bypasses both state gating and budget.requests_full
            # (same as C++ / V1 scheduler), but the V2 scheduler owns inline KV
            # allocation so we must allocate here. V1 defers allocation to
            # prepare_resources; V2 prepare_resources is a no-op for the primary
            # manager, so allocation must happen in the scheduling loop.
            #
            # Disagg does NOT count toward budget.num_requests because it
            # doesn't participate in the forward pass. Capacity is gated by
            # IndexMapper slot availability: prepare_context returns False when
            # no free slots remain, so the request is skipped and retried next
            # iteration. PEFT budget is still checked and committed.
            if req_state_value == self._disagg_gen_init_state_value:
                peft_pages = budget.peft_pages_needed(req)
                if peft_pages is None:
                    break

                # With the fit gate, a refused generation-init blocks every
                # later one of this pass: a size-aware check that let shorter
                # prompts past a refused one would favour short prompts.
                if fit_gate is not None and fit_gate.pass_blocked:
                    fit_gate.note_fifo_blocked()
                    req_it += 1
                    continue

                action, tokens = self._try_schedule_disagg_gen_init(req, budget)
                if action is ScheduleAction.STOP:
                    break
                if action is ScheduleAction.SKIP:
                    if fit_gate is not None:
                        fit_gate.note_refused(req.py_request_id)
                    req_it += 1
                    continue
                disagg_candidates.append(req)
                # Disagg requests only commit PEFT (not num_requests/num_tokens)
                # because they don't participate in the forward pass. Counting
                # them toward num_requests would steal batch slots from gen/ctx
                # and delay KV transfer initiation. IndexMapper slot availability
                # (via prepare_context) is the real capacity guard.
                if peft_pages > 0:
                    budget.commit_peft(req, peft_pages)
                req_it += 1
                continue

            # Budget check for non-disagg requests (disagg bypasses this
            # because it doesn't participate in the forward pass).
            if budget.requests_full:
                break

            if not (
                req_state_value >= self._no_schedule_until_state_value
                and req_state_value < self._no_schedule_after_state_value
            ):
                req_it += 1
                continue

            # --- Dispatch by request type ---
            if (
                req_state_value == self._encoder_init_state_value
                or req_state_value == self._context_init_state_value
            ):
                # Defer to phase 2 so gen PEFT budget is settled first.
                pending_ctx.append(req)
                req_it += 1
                continue

            else:
                peft_pages = budget.peft_pages_needed(req)
                if peft_pages is None:
                    break
                action, tokens, scheduled_beam_width, req_it_end = self._try_schedule_generation(
                    req,
                    budget,
                    requests_list,
                    req_it,
                    req_it_end,
                    recompute_pause_state,
                    evicted,
                    recompute_paused,
                    inflight_request_ids,
                    scheduled_beam_width,
                )
                if action is ScheduleAction.STOP:
                    break
                if action is ScheduleAction.SKIP:
                    req_it += 1
                    continue
                scheduled_gen.append(req)
                budget.commit(req, tokens, peft_pages)

            req_it += 1

        if fit_gate is not None:
            fit_gate.end_pass()

        # Requests whose pages were given up during this pass. A victim that is
        # itself a started context request still sits in pending_ctx, so
        # re-admitting it would spend the pages its own preemption released.
        preempted_ids: set[int] = set()

        def preempt_for_pages(req: LlmRequest) -> bool:
            """Free pages for `req` by giving up one started request.

            A success ends the phase 2 loop, reserving the pages for the
            request that paid a re-prefill for them. Letting a later context
            request take them instead would leave `req` preempting again every
            pass without ever being admitted.
            """
            protected = {r.py_request_id for r in scheduled_gen}
            protected.update(r.py_request_id for r in scheduled_ctx)
            protected.add(req.py_request_id)
            if (
                self._shortest_prefill_first is not None or self._keep_started_prefills
            ) and req.is_first_context_chunk:
                protected.update(self._started_context_ids(requests_list))
            return self._try_preempt_for_pages(
                requests_list, protected, inflight_request_ids, recompute_paused, preempted_ids
            )

        # --- Phase 2: schedule deferred context / encoder requests ---
        # Generation PEFT pages are now fully committed in the budget.
        #
        # The prefill-decode interval may hold context requests back this
        # pass; ShortestPrefillFirstOrder, when on, sets the order they are tried in.
        if self._prepared_ahead and not self._ahead_pool_has_headroom():
            # The pool rose past the prepare-ahead ceiling since these claims
            # were taken: give them back before context admission reads it.
            self._release_prepared_ahead()
        has_generation = bool(scheduled_gen)
        ctx_candidates, deferred_by_interval = self._admissible_pending_ctx(
            pending_ctx, requests_list, has_generation
        )
        self._ctx_page_refused = False
        backoff = self._ctx_page_backoff
        diag = self._admission_diag
        if self._kvrg_track:
            self._kvrg_begin_phase2(pending_ctx)
        if diag is not None:
            diag.begin_pass()

        # Prefix-aware skip: when several first-chunk context requests would
        # contribute the same not-yet-cached block, admitting them together
        # makes every one of them recompute that prefix. Admit one, defer the
        # rest by one iteration and let them reuse the block it commits.
        # `_collect_contributed_blocks` returns the blocks already promised by
        # context requests running this iteration, or None when the skip cannot
        # fire at all and every probe below can be avoided.
        contributed_blocks = self._collect_contributed_blocks(
            requests_list, ctx_candidates, inflight_request_ids
        )
        # A deferral behind an in-flight contributor leaves nothing on any of
        # the scheduled lists, so the deadlock detector below would read the
        # iteration as a stall even though the contributor is running. Deferring
        # is itself the progress in that case.
        deferred_behind_contributor = False

        # Per-request chunk cap (TLLM_CTX_REQUEST_CHUNK_CAP); None when unset.
        ctx_left = None
        if self._ctx_request_chunk_cap is not None:
            ctx_left = sum(
                req.state_value == self._context_init_state_value for req in ctx_candidates
            )
            if not self._ctx_chunk_cap_eligible_share:
                self._ctx_chunk_cap_this_pass = self._ctx_chunk_cap_for_share(
                    self.max_num_tokens, ctx_left
                )
                ctx_left = None

        mcb = Counter() if _MCB_DIAG else None
        self._mcb_pass = mcb
        MCB_LAST_PASS["c"] = mcb
        if mcb is not None:
            mcb["cand"] = len(ctx_candidates)
        deferred_ids = self._admission_deferrals(ctx_candidates)
        for _mcb_i, req in enumerate(ctx_candidates):
            if deferred_ids and req.py_request_id in deferred_ids:
                if mcb is not None:
                    mcb["c_defer"] += 1
                continue
            if budget.requests_full:
                if mcb is not None:
                    mcb["c_req_full"] += len(ctx_candidates) - _mcb_i
                break
            # A radix probe cannot affect admission once the chunk token budget
            # is exhausted. Keep scanning: an encoder request may still fit.
            # Checked before the admission-gate skip below because it is pure
            # budget arithmetic (no manager call).
            if (
                self.chunking_enabled
                and req.state_value == self._context_init_state_value
                and not self._has_context_chunk_budget(budget)
            ):
                if (
                    _MCB_LOAD_AHEAD
                    and req.py_request_id not in preempted_ids
                    and self._mcb_try_load_ahead(req, budget, scheduled_ctx)
                ):
                    has_chunking = has_chunking or not req.is_last_context_chunk
                    if mcb is not None:
                        mcb["la_sched"] += 1
                    continue
                if mcb is not None:
                    mcb["c_no_budget"] += 1
                continue
            if req.py_request_id in preempted_ids:
                if mcb is not None:
                    mcb["c_preempted"] += 1
                continue
            if (
                backoff is not None
                and req.state_value == self._context_init_state_value
                and req.is_first_context_chunk
                and backoff.holds_first_chunks(has_generation, self._ctx_page_refused)
            ):
                if diag is not None:
                    diag.count("held")
                if mcb is not None:
                    mcb["c_backoff"] += 1
                continue
            # Fast path: a pending context request whose draft-mirror admission
            # is certainly refused this iteration cannot be scheduled, so the
            # prefix-reuse probe below (two O(prompt_len / tokens_per_block)
            # radix walks) and the schedule attempt are pure overhead. Under a
            # pending-context pile this loop otherwise re-pays that cost for
            # every pending request every iteration (measured ~3.7 ms per
            # pending request, ~1.2 s host time per iteration at ~250 pending).
            # Decision-neutral by construction: see the helper's contract.
            if self._pending_ctx_certainly_blocked(req):
                if mcb is not None:
                    mcb["c_blocked"] += 1
                continue
            # Probe context requests before peft_pages_needed and before
            # _try_schedule_context so that a deferral costs nothing: KV pages
            # are allocated inline, so a skip decided after prepare_context
            # would pay a create/suspend cycle. Chunk continuations are probed
            # too -- they cannot be deferred, but they do contribute a block, so
            # they register once scheduled.
            first_new_block = None
            if contributed_blocks is not None and (
                req.state_value == self._context_init_state_value
            ):
                held_key = (
                    self._deferred_first_block_key.get(req.py_request_id)
                    if self._prefix_skip_key_cache and req.is_first_context_chunk
                    else None
                )
                if held_key is not None and held_key in contributed_blocks:
                    # Its next block is still a contributor's next block: no
                    # block it could match has been committed since it was
                    # last deferred.
                    first_new_block = held_key
                else:
                    first_new_block = self._continuation_block_key(req)
                if (
                    req.is_first_context_chunk
                    and first_new_block is not None
                    and first_new_block in contributed_blocks
                    and (
                        not self._prefix_skip_pending
                        or self._prefix_skip_defer_passes.get(req.py_request_id, 0)
                        < self._prefix_skip_max_defer_passes
                    )
                ):
                    logger.debug(
                        f"Deferring context request {req.py_request_id}: its first new "
                        "block is already contributed by a request that runs this iteration"
                    )
                    deferred_behind_contributor = True
                    request_id = req.py_request_id
                    if self._prefix_skip_pending:
                        self._prefix_skip_defer_passes[request_id] = (
                            self._prefix_skip_defer_passes.get(request_id, 0) + 1
                        )
                    if self._prefix_skip_prioritize and self._shortest_prefill_first is not None:
                        self._shortest_prefill_first.prioritize(request_id)
                    if self._prefix_skip_key_cache:
                        self._deferred_first_block_key[request_id] = first_new_block
                    if mcb is not None:
                        mcb["c_contrib"] += 1
                    continue
            peft_pages = budget.peft_pages_needed(req)
            if peft_pages is None:
                if mcb is not None:
                    mcb["c_peft"] += 1
                continue
            if req.state_value == self._encoder_init_state_value:
                action, tokens = self._try_schedule_encoder(req, budget)
                if action is ScheduleAction.STOP:
                    break
                scheduled_encoder.append(req)
                budget.commit(req, tokens, peft_pages)
            else:
                if diag is not None:
                    diag.count("attempts")
                if ctx_left is not None:
                    self._ctx_chunk_cap_this_pass = self._ctx_chunk_cap_for_share(
                        budget.remaining_tokens, ctx_left
                    )
                    ctx_left -= 1
                action, tokens, chunking_flag = self._try_schedule_context(
                    req, budget, preempt_for_pages
                )
                if action is ScheduleAction.STOP:
                    if mcb is not None:
                        mcb["c_stop"] += len(ctx_candidates) - _mcb_i
                    break
                if action is ScheduleAction.SKIP:
                    if mcb is not None:
                        mcb["c_skip"] += 1
                    continue
                has_chunking = has_chunking or chunking_flag
                scheduled_ctx.append(req)
                mcb_async = (mcb is not None or _MCB_LOAD_AHEAD) and self._mcb_async_reserved(req)
                if mcb is not None:
                    mcb["s_ctx"] += 1
                    mcb["s_tok"] += tokens
                    if mcb_async:
                        mcb["s_async"] += 1
                        mcb["s_async_tok"] += tokens
                # MCB load-ahead: a request whose prefix loads asynchronously is parked before the forward, so
                # its chunk does not run this pass; leave the token budget to the others.
                budget.commit(req, 0 if (_MCB_LOAD_AHEAD and mcb_async) else tokens, peft_pages)
                # Register the block only once the request has cleared its
                # budget and is committed. Registering earlier, inside the check
                # above, would let a request that then fails to schedule defer
                # its duplicates anyway -- and this loop `continue`s on every
                # ScheduleAction.SKIP, so failing to schedule is routine.
                #
                # Together with the in-flight-only pre-pass this gives the
                # invariant that keeps the deadlock detector below sound:
                # a request is only ever deferred behind a contributor that
                # actually runs this iteration, so a deferral always leaves
                # either inflight_request_ids or scheduled_ctx non-empty.
                # TRTLLM_SCHED_PREFIX_SKIP_PENDING relaxes this to pending
                # contributors and bounds each request's deferrals instead.
                if first_new_block is not None:
                    contributed_blocks.add(first_new_block)

        self._ctx_chunk_cap_this_pass = None
        if backoff is not None:
            backoff.record_pass(has_generation, self._ctx_page_refused)
        if self._admission_lookahead is not None:
            # Before the interval records this pass: it tells whether this
            # pass was the one lookahead prepared for.
            self._lookahead_after_pass(scheduled_ctx, has_generation)
        if diag is not None:
            diag.end_pass(len(ctx_candidates), len(scheduled_ctx))
        if self._prepare_ahead_passes:
            if deferred_by_interval:
                self._prepare_context_ahead(pending_ctx, inflight_request_ids, budget)
            else:
                self._close_ahead_window(pending_ctx, scheduled_ctx)
            self._log_ahead_stats()
        if self._prefix_skip_pending or self._prefix_skip_key_cache:
            self._forget_admitted_prefix_skip_state(scheduled_ctx, requests_list)
        if self._prefill_decode_interval is not None:
            self._record_context_admission(scheduled_ctx, has_generation, deferred_by_interval)
        if isinstance(self._shortest_prefill_first, _PASS_AGED_ORDERS):
            self._shortest_prefill_first.record_admitted(scheduled_ctx)
        elif self._shortest_prefill_first is not None:
            self._shortest_prefill_first.record_admitted(
                sum(
                    req.context_chunk_size
                    if self.chunking_enabled
                    else req.context_remaining_length
                    for req in scheduled_ctx
                )
            )
        self._prefetch_store_lookups(ctx_candidates, scheduled_ctx)
        if self._admit_defer_passes > 0:
            self._note_admitted_after_deferral(scheduled_ctx)

        self._detect_deadlock(
            active_requests,
            inflight_request_ids,
            pending_ctx,
            preempted_ids,
            made_progress=bool(
                scheduled_gen
                or scheduled_ctx
                or scheduled_encoder
                or disagg_candidates
                or evicted
                or recompute_paused
                or deferred_behind_contributor
            ),
        )

        return (
            scheduled_encoder,
            scheduled_ctx,
            scheduled_gen,
            evicted,
            recompute_paused,
            disagg_candidates,
            has_chunking,
        )

    def _prefetch_target(self):
        """The store worker when the lookup prefetch is on, else None (resolved once)."""
        worker = self._store_prefetch_worker
        if worker is None:
            connector = getattr(self.kv_cache_manager, "kv_connector_manager", None)
            worker = getattr(connector, "worker", None)
            count = getattr(worker, "lookup_prefetch_count", 0)
            # A worker without an int count (no store worker, or a test double) has the prefetch off.
            if worker is None or not isinstance(count, int) or count <= 0:
                worker = False
            self._store_prefetch_worker = worker
        return worker or None

    def _admission_deferrable(self, req: LlmRequest) -> bool:
        may_serve = getattr(self.kv_cache_manager, "_connector_may_serve", None)
        return bool(
            req.state_value == self._context_init_state_value
            and req.is_first_context_chunk
            and not getattr(req, "py_connector_allocation_reported", False)
            and (may_serve is None or may_serve(req))
        )

    def _admission_deferrals(self, ctx_candidates: RequestList) -> set:
        """Request ids held back this pass by two-phase admission (empty when off or bypassed)."""
        self._admit_deferred = []
        if self._admit_defer_passes <= 0:
            return set()
        if self._prefetch_target() is None:
            if self._admit_defer_counts[0] == 0 and self._admit_defer_counts[1] == 0:
                logger.warning(
                    "TRTLLM_MOONCAKE_STORE_ADMIT_DEFER_PASSES is set but the store lookup prefetch is off "
                    "(TRTLLM_MOONCAKE_STORE_LOOKUP_PREFETCH); two-phase admission stays off"
                )
            self._admit_defer_passes = 0
            return set()
        seen = self._admit_seen
        candidate_ids = {req.py_request_id for req in ctx_candidates}
        for request_id in [k for k in seen if k not in candidate_ids]:
            del seen[request_id]
        hold, other_work = [], False
        for req in ctx_candidates:
            if not self._admission_deferrable(req):
                other_work = True
                continue
            count = seen.get(req.py_request_id, 0)
            seen[req.py_request_id] = count + 1
            if count < self._admit_defer_passes:
                hold.append(req)
            else:
                other_work = True
        if not hold:
            return set()
        if not other_work:
            # Nothing else could run this pass: admit now rather than leave the step empty.
            self._admit_defer_counts[1] += 1
            return set()
        self._admit_defer_counts[0] += len(hold)
        self._admit_deferred = hold
        return {req.py_request_id for req in hold}

    def _note_admitted_after_deferral(self, scheduled_ctx: RequestList) -> None:
        seen = self._admit_seen
        for req in scheduled_ctx:
            if seen.pop(req.py_request_id, 0) > self._admit_defer_passes:
                self._admit_defer_counts[2] += 1
        now = time.monotonic()
        if now - self._admit_defer_log_at >= 60.0:
            self._admit_defer_log_at = now
            deferred, bypassed, admitted = self._admit_defer_counts
            logger.info(
                f"[admit-defer] two-phase admission ({self._admit_defer_passes} pass): deferred {deferred}, "
                f"bypassed passes {bypassed}, admitted after deferral {admitted}"
            )

    def _prefetch_store_lookups(
        self, ctx_candidates: RequestList, scheduled_ctx: RequestList
    ) -> None:
        """Hand the next first-chunk candidates this pass did not admit to the store's lookup prefetch.

        Opt-in (``TRTLLM_MOONCAKE_STORE_LOOKUP_PREFETCH``, read by the store worker; a no-op otherwise). Queuing only:
        the probes run on the worker's prefetch thread, rank-local, and change no scheduling decision.
        """
        worker = self._prefetch_target()
        if worker is None:
            return
        deferred = list(self._admit_deferred)
        limit = worker.lookup_prefetch_count + len(deferred)
        admitted = {req.py_request_id for req in scheduled_ctx}
        may_serve = getattr(self.kv_cache_manager, "_connector_may_serve", None)
        picked = list(deferred)
        deferred_ids = {req.py_request_id for req in deferred}
        for req in ctx_candidates:
            if req.py_request_id in deferred_ids:
                continue
            if len(picked) >= limit:
                break
            if (
                req.py_request_id in admitted
                or req.state_value != self._context_init_state_value
                or not req.is_first_context_chunk
                or getattr(req, "py_connector_allocation_reported", False)
                or (may_serve is not None and not may_serve(req))
            ):
                continue
            picked.append(req)
        if picked:
            worker.prefetch_lookups(picked, limit=limit)

    # ---- Context admission policies ----

    def _admissible_pending_ctx(
        self, pending_ctx: RequestList, active_requests: RequestList, has_generation: bool
    ) -> tuple[RequestList, bool]:
        """Pending requests phase 2 may try this pass, in the order to try them.

        Returns the candidates, in the shortest-prefill-first order when it is on
        and in arrival order otherwise, and whether the prefill-decode interval
        held context requests back.

        With ``TRTLLM_PP_CTX_KEEP_STARTED=1`` every context request that has
        started prefilling is tried before any first chunk, in the order the
        other policies left them (``_started_prefills_first``), except that the
        requests ``PassAgedShortestPrefillFirstOrder`` leads by its
        ``max_age_passes`` or first-chunk bound stay in front.
        """
        interval = self._prefill_decode_interval
        if interval is not None and interval.withdraw_if_not_run(
            active_requests, self._context_init_state_value
        ):
            self._context_admission_stats["withdrawn"] += 1
        defer = interval is not None and interval.defers_context(has_generation)
        candidates = pending_ctx
        if self._shortest_prefill_first is not None:
            candidates = self._shortest_prefill_first.order(
                pending_ctx,
                active_requests,
                self._context_init_state_value,
                self.kv_cache_manager,
                reorder=not defer,
            )
        if self._keep_started_prefills:
            bounded_leads = getattr(self._shortest_prefill_first, "bounded_leads", None)
            leads = bounded_leads() if bounded_leads is not None else frozenset()
            candidates = self._started_prefills_first(candidates, leads)
        if not defer:
            return candidates, False
        held = [r for r in candidates if r.state_value == self._context_init_state_value]
        if not held:
            return candidates, False
        return [r for r in candidates if r.state_value != self._context_init_state_value], True

    def _started_prefills_first(
        self, candidates: RequestList, leads: frozenset[int] = frozenset()
    ) -> RequestList:
        """Order the context requests that have started prefilling before the first chunks.

        ``TRTLLM_PP_CTX_KEEP_STARTED=1`` only. A started prompt then takes the
        chunk token budget before any first chunk does, so its chunks run back
        to back, and first chunks get what the started prompts leave over.
        Shortest prefill first would otherwise put every waiting prompt with
        fewer uncached tokens than a long prompt has left ahead of it: under a
        long admission queue the long prompt's prefill then stops for many
        passes while its pages stay held, and more prompts are mid-prefill at
        once.

        *leads* are the ids shortest prefill first put in front by its
        ``max_age_passes`` or first-chunk bound
        (``PassAgedShortestPrefillFirstOrder.bounded_leads``): those context
        requests, started or not, stay ahead of the others in their order, so
        the bound those knobs set on the wait for a first token still holds.

        Only the context requests move, and only relative to each other: the
        led ones keep their order, then the started ones keep theirs, then the
        first chunks keep theirs, and every other request keeps its position in
        *candidates*.
        """
        context_value = self._context_init_state_value
        context = [r for r in candidates if r.state_value == context_value]
        led = [r for r in context if r.py_request_id in leads]
        rest = [r for r in context if r.py_request_id not in leads]
        started = [r for r in rest if not r.is_first_context_chunk]
        if not started or len(started) == len(rest):
            return candidates
        reordered = iter(led + started + [r for r in rest if r.is_first_context_chunk])
        return [next(reordered) if r.state_value == context_value else r for r in candidates]

    def _record_context_admission(
        self, scheduled_ctx: RequestList, has_generation: bool, deferred: bool
    ) -> None:
        self._prefill_decode_interval.record_pass(scheduled_ctx, has_generation)
        stats = self._context_admission_stats
        stats["passes"] += 1
        stats["deferred"] += int(deferred)
        stats["context"] += int(bool(scheduled_ctx))
        if stats["passes"] >= self._CONTEXT_ADMISSION_LOG_PASSES:
            spf = self._shortest_prefill_first
            first_chunk_aged = ""
            if isinstance(spf, _PASS_AGED_ORDERS) and spf.first_chunk_max_wait_passes > 0:
                first_chunk_aged = (
                    f", {spf.take_first_chunk_aged_admissions()} first chunks admitted ahead after waiting "
                    f"{spf.first_chunk_max_wait_passes} passes"
                )
            logger.info(
                f"[V2Scheduler] prefill-decode interval "
                f"{self._prefill_decode_interval.interval}: over {stats['passes']} passes, "
                f"{stats['context']} admitted context work, "
                f"{stats['deferred']} held pending context back, "
                f"{stats['withdrawn']} admissions withdrawn because the executor did not "
                "run them" + first_chunk_aged
            )
            stats.clear()

    # ---- Opt-in context prepare-ahead ----

    def _prepare_ahead_supported(self) -> bool:
        """Whether prepare-ahead can move admission work without changing it.

        It runs on the passes the prefill-decode interval defers, and relies on
        chunked admission skipping, not stopping at, a refused request. It
        covers the target pool alone: draft, cross and connector admission have
        side effects of their own. Under ``ALL_REUSABLE`` reuse, blocks enter
        the radix tree as contexts run, and no context runs on a deferred pass.
        """
        from ..kv_cache.kv_cache_manager_v2 import BlockReusePolicy

        kv_cache_manager = self.kv_cache_manager
        return (
            self._prefill_decode_interval is not None
            and self.chunking_enabled
            and self.draft_kv_cache_manager is None
            and self.cross_kv_cache_manager is None
            and kv_cache_manager.kv_connector_manager is None
            and kv_cache_manager.enable_block_reuse
            and kv_cache_manager.block_reuse_policy == BlockReusePolicy.ALL_REUSABLE
            and not self.has_cp_helix
        )

    def _ahead_pool_has_headroom(self) -> bool:
        """Whether every GPU pool group is at or below the prepare-ahead ceiling.

        Held claims must not change which generation growth fits on the
        deferred passes, so the pool has to stay well below the resume gate
        (``TRTLLM_SCHED_PREPARE_AHEAD_MAX_UTIL``, default half of it). Pages a
        claim locks count as used, so this bounds the claims held ahead too.
        """
        from ..kv_cache.kv_cache_manager_v2 import GPU_LEVEL, _introspection

        utilization = _introspection.storage_utilization(self.kv_cache_manager.impl, GPU_LEVEL)
        peak = max(utilization, default=0.0)
        stats = self._ahead_stats
        stats["peak_util"] = max(stats["peak_util"], peak)
        return peak <= self._prepare_ahead_max_util

    def _release_prepared_ahead(self) -> None:
        """Give back every cache prepared ahead; prepare no more until the window closes."""
        self._ahead_stats["pressure_released"] += len(self._prepared_ahead)
        self._ahead_release = list(self._prepared_ahead.values())
        self._prepared_ahead = {}
        self._prepared_ahead_tokens = 0
        self._ahead_stopped = True
        self._release_unadmitted_ahead()

    def _prepare_context_ahead(
        self, pending_ctx: RequestList, inflight_request_ids: set[int], budget: BudgetTracker
    ) -> None:
        """On a deferred pass, prepare the caches the next admitting pass will try.

        ``_prepare_context_pair`` creates a first chunk's cache, claims its
        reusable prefix and resumes the matched pages on the GPU, at a cost that
        grows with the matched pages. On an admitting pass it runs for every
        admitted request, before the step that carries the context work. On the
        last ``_prepare_ahead_passes`` passes the interval defers, this runs it
        for the pending first chunks in the order the admitting pass will try
        them, a share per pass, until their uncached tokens fill this pass's
        token budget. The admitting pass then finds those caches active, and its
        own call claims nothing.

        The pages held ahead are bounded by the pool: no claim is taken while a
        GPU pool group is above ``_prepare_ahead_max_util``, and a claim that
        takes one above it is undone at once. Held claims are given back when a
        generation request does not fit, before anyone is evicted, and before
        context admission whenever the pool has since risen past the ceiling
        (``_release_prepared_ahead``).

        Only when the work runs changes. The admitting pass decides what runs
        exactly as before, and every cache it does not admit is released before
        the next pass (``_close_ahead_window``). The claim is the one the
        admitting pass would take: no context runs between the two passes, and
        a request is prepared only after it has waited two passes, once the
        cache of the turn it extends has closed. A shortest-prefill-first
        estimate is computed before the claim, as the admitting pass would.
        """
        start = time.perf_counter()
        passes_left = self._prefill_decode_interval.remaining
        if passes_left > self._prepare_ahead_passes or self._ahead_stopped:
            return
        stats = self._ahead_stats
        kv_cache_manager = self.kv_cache_manager
        context_state = self._context_init_state_value
        self._ahead_pass += 1
        candidates = [
            req
            for req in pending_ctx
            if req.state_value == context_state
            and req.is_first_context_chunk
            and not req.is_dummy
            and req.request_id not in inflight_request_ids
            and req.py_request_id not in kv_cache_manager.kv_cache_map
        ]
        seen = self._ahead_seen
        self._ahead_seen = {
            req.py_request_id: seen.get(req.py_request_id, self._ahead_pass) for req in candidates
        }
        candidates = [
            req for req in candidates if self._ahead_pass - self._ahead_seen[req.py_request_id] >= 2
        ]
        token_budget = budget.remaining_tokens
        slots = budget.max_num_requests - budget.num_requests - len(self._prepared_ahead)
        if (
            not candidates
            or slots <= 0
            or (token_budget is not None and self._prepared_ahead_tokens >= token_budget)
        ):
            stats["ahead_ms"] += (time.perf_counter() - start) * 1e3
            return
        if not self._ahead_pool_has_headroom():
            stats["ceiling_passes"] += 1
            stats["ahead_ms"] += (time.perf_counter() - start) * 1e3
            return

        spf = self._shortest_prefill_first
        if spf is not None:
            self._ahead_seeded.update(
                req.py_request_id for req in candidates if req.py_request_id not in spf._uncached
            )
            # The order's key depends on the admitted-work clock, which does not
            # advance between now and the admitting pass.
            candidates = spf.peek_order(candidates, kv_cache_manager)
        # Requests the admitting pass is expected to reach. Every one gets its
        # estimate here, before any claim below.
        predicted = 0
        tokens = self._prepared_ahead_tokens
        for req in candidates:
            if predicted >= slots or (token_budget is not None and tokens >= token_budget):
                break
            predicted += 1
            if spf is not None:
                tokens += spf.uncached_tokens(req, kv_cache_manager)
        quota = -(-predicted // passes_left)

        for req in candidates[:quota]:
            if token_budget is not None and self._prepared_ahead_tokens >= token_budget:
                break
            # The class methods: admission diagnostics time the admitting pass.
            if not type(self)._prepare_context_pair(self, req):
                type(self).release_context_admission(self, req)
                stats["refused"] += 1
                break
            if not self._ahead_pool_has_headroom():
                # This claim took a pool group past the ceiling: undo it and
                # leave the rest to the admitting pass.
                type(self).release_context_admission(self, req)
                stats["rolled_back"] += 1
                stats["ceiling_passes"] += 1
                self._ahead_stopped = True
                break
            self._prepared_ahead[req.py_request_id] = req
            self._prepared_ahead_tokens += req.context_remaining_length
            stats["prepared"] += 1
        stats["ahead_ms"] += (time.perf_counter() - start) * 1e3

    def _close_ahead_window(self, pending_ctx: RequestList, scheduled_ctx: RequestList) -> None:
        """After a pass that tried context work, undo what it did not use.

        Caches prepared ahead that the pass did not admit are released at the
        start of the next pass, before anything reads the pool. Estimates
        computed ahead are dropped when the pass did not reorder, so they are
        computed when the first pass that reorders reaches them.
        """
        self._ahead_stopped = False
        if not (self._prepared_ahead or self._ahead_seeded):
            return
        scheduled_ids = {req.py_request_id for req in scheduled_ctx}
        self._ahead_stats["admitted"] += len(scheduled_ids & self._prepared_ahead.keys())
        self._ahead_release = [
            req for rid, req in self._prepared_ahead.items() if rid not in scheduled_ids
        ]
        spf = self._shortest_prefill_first
        if spf is not None and self._ahead_seeded:
            context_state = self._context_init_state_value
            if sum(1 for req in pending_ctx if req.state_value == context_state) < 2:
                for request_id in self._ahead_seeded:
                    spf._uncached.pop(request_id, None)
                    spf._key.pop(request_id, None)
        self._prepared_ahead = {}
        self._prepared_ahead_tokens = 0
        self._ahead_seeded = set()
        self._ahead_seen = {}

    def _release_unadmitted_ahead(self) -> None:
        start = time.perf_counter()
        context_state = self._context_init_state_value
        kv_cache_map = self.kv_cache_manager.kv_cache_map
        for req in self._ahead_release:
            if (
                req.state_value == context_state
                and req.is_first_context_chunk
                and req.py_request_id in kv_cache_map
            ):
                type(self).release_context_admission(self, req)
                self._ahead_stats["released"] += 1
        self._ahead_release = []
        self._ahead_stats["release_ms"] += (time.perf_counter() - start) * 1e3

    def _log_ahead_stats(self) -> None:
        stats = self._ahead_stats
        stats["passes"] += 1
        if stats["passes"] < self._CONTEXT_ADMISSION_LOG_PASSES:
            return
        logger.info(
            f"[V2Scheduler] context prepare-ahead over {stats['passes']} passes: "
            f"{stats['prepared']} prepared ahead in {stats['ahead_ms']:.0f} ms on deferred "
            f"passes, {stats['admitted']} admitted, {stats['released']} released unadmitted "
            f"({stats['release_ms']:.0f} ms; {stats['pressure_released']} under pool "
            f"pressure), {stats['refused']} refused, {stats['rolled_back']} rolled back at "
            f"the ceiling; {stats['ceiling_passes']} passes stopped at the ceiling "
            f"{self._prepare_ahead_max_util:.3f}, peak pool util {stats['peak_util']:.3f}"
        )
        stats.clear()

    def _started_context_ids(self, requests: RequestList) -> set[int]:
        """Ids of the context requests in *requests* that have started prefilling."""
        return {
            r.py_request_id
            for r in requests
            if r.state_value == self._context_init_state_value and not r.is_first_context_chunk
        }

    # ---- Context admission lookahead ----

    def _prompt_blocks(self, req: LlmRequest) -> int:
        return -(-req.prompt_len // self.tokens_per_block)

    def lookahead_admit_context(
        self,
        active_requests: RequestList,
        inflight_request_ids: set[int],
        generation_requests: RequestList,
        before_first_change: Optional[Callable[[], None]] = None,
    ) -> None:
        """Prepare the next context pass's first chunks ahead of it; see ContextAdmissionLookahead.

        Called once per step after the step's forward is queued, with that
        step's scheduled *generation_requests*. *before_first_change* runs once,
        before the first call that changes KV cache state: admission rewrites
        host page-index rows that a queued step's input copy may still read.
        """
        lookahead = self._admission_lookahead
        if lookahead is None:
            return
        mgr = self.kv_cache_manager
        pending = [
            r
            for r in active_requests
            if r.state_value == self._context_init_state_value
            and r.request_id not in inflight_request_ids
        ]
        lookahead.prune({r.py_request_id for r in pending}, mgr.kv_cache_map)
        remaining = self._prefill_decode_interval.remaining
        if not generation_requests or not lookahead.in_window(remaining) or lookahead.refused:
            return
        backoff = self._ctx_page_backoff
        if backoff is not None and backoff.remaining > remaining:
            # The backoff will still hold first chunks back at the pass.
            return
        predicted, spent = self._lookahead_predict_pass(pending, generation_requests)
        held = lookahead.held
        todo = [
            r for r in predicted if r.py_request_id not in held or not held[r.py_request_id].resumed
        ]
        if not todo:
            return

        stats = lookahead.stats
        start = time.perf_counter()
        # A claim must leave a slot for every pending first chunk still
        # without a cache, so the pass never runs short of slots for a request
        # lookahead did not predict.
        uncached = sum(
            1
            for r in pending
            if r.is_first_context_chunk and r.py_request_id not in mgr.kv_cache_map
        )
        changed = False
        for req in todo:
            request_id = req.py_request_id
            entry = held.get(request_id)
            if entry is None:
                if request_id in mgr.kv_cache_map:
                    # A cache lookahead did not make (an admission the executor withheld).
                    continue
                cost = self._prompt_blocks(req)
                if spent and spent + cost > lookahead.block_budget:
                    break
                if mgr.index_mapper.num_free_slots() < uncached:
                    stats["slot_limited"] += 1
                    break
                if mgr._resume_gate_refuses():
                    stats["gated"] += 1
                    break
                if not changed:
                    changed = True
                    if before_first_change is not None:
                        before_first_change()
                spent += cost
                if not mgr.claim_context(req):
                    lookahead.refused = True
                    stats["claim_refused"] += 1
                    break
                uncached -= 1
                entry = held[request_id] = _LookaheadEntry(req)
                stats["claims"] += 1
                stats["claimed_blocks"] += cost
            committed = mgr.kv_cache_map[request_id].num_committed_tokens
            cost = ContextAdmissionLookahead.RESUME_COST_PER_BLOCK * (
                -(-committed // self.tokens_per_block)
            )
            if spent and spent + cost > lookahead.block_budget:
                stats["split"] += 1
                break
            if mgr._resume_gate_refuses():
                stats["gated"] += 1
                break
            if not changed:
                changed = True
                if before_first_change is not None:
                    before_first_change()
            spent += cost
            if not self._lookahead_resume(req):
                del held[request_id]
                # The class's own method: an instance attribute may be the
                # admission diagnostics' timed wrapper, which counts pass work.
                type(self).release_context_admission(self, req)
                lookahead.refused = True
                stats["resume_refused"] += 1
                break
            entry.resumed = True
            entry.on_side_stream = lookahead.side_stream
            stats["prepared"] += 1
            stats["prepared_tokens"] += committed
            if not lookahead.engaged_logged:
                lookahead.engaged_logged = True
                logger.info(
                    f"[V2Scheduler] context admission lookahead engaged: request {request_id} "
                    f"prepared with {committed} cached tokens {remaining + 1} step(s) before "
                    "its context pass"
                )
        if changed:
            elapsed_ms = (time.perf_counter() - start) * 1e3
            stats["steps"] += 1
            stats["host_ms"] += elapsed_ms
            stats["max_step_ms"] = max(stats["max_step_ms"], elapsed_ms)

    def _lookahead_resume(self, req: LlmRequest) -> bool:
        """Resume a claimed first chunk ahead of its pass, as the pass would."""
        if not self._admission_lookahead.side_stream:
            # The class's own method: an instance attribute may be the
            # admission diagnostics' timed wrapper, which counts pass work.
            return type(self)._prepare_context_pair(self, req)
        # Joint draft reuse is unsupported with lookahead, so this is what
        # _prepare_context_pair does: the target pool, then any unpaired mirror.
        mgr = self.kv_cache_manager
        if not mgr.prepare_context(req, resume_stream=mgr.side_stream()):
            return False
        return type(self)._admit_unpaired_draft(self, req)

    def _lookahead_rejoin(self, request_id: int) -> None:
        """Hand a cache resumed on the side stream back to the execution stream."""
        entry = self._admission_lookahead.held.get(request_id)
        if entry is not None and entry.on_side_stream:
            entry.on_side_stream = False
            self.kv_cache_manager.rejoin_execution_stream(entry.req)
            self._admission_lookahead.stats["rejoined"] += 1

    def _lookahead_predict_pass(
        self, pending: RequestList, generation_requests: RequestList
    ) -> tuple[RequestList, int]:
        """The first chunks the coming context pass is expected to admit, in its order.

        Replays the pass's order (shortest prefill first when enabled) and its
        token and request budgets, with the generation requests of the current
        step standing in for the pass's. Also returns the prompt blocks of the
        prefix probes the order needed. Only the probes touch the KV cache
        manager, and they are memoized for the pass as ``order`` would.
        """
        mgr = self.kv_cache_manager
        spf = self._shortest_prefill_first
        probe_blocks = 0
        if spf is not None:
            probe_blocks = sum(self._prompt_blocks(r) for r in pending if not spf.is_estimated(r))
            ordered = spf.peek_order(pending, mgr)
        else:
            ordered = pending
        tokens_left = self.max_num_tokens
        if tokens_left is not None:
            tokens_left -= sum(1 + get_draft_token_length(r) for r in generation_requests)
        slots_left = self.max_num_requests - len(generation_requests)
        force_chunk = self.chunking_policy == ContextChunkingPolicy.FORCE_CHUNK
        predicted: RequestList = []
        for req in ordered:
            if slots_left <= 0:
                break
            if tokens_left is not None and not (
                tokens_left > 0 and (force_chunk or tokens_left >= self.chunk_unit_size)
            ):
                break
            if spf is not None and spf.aging_factor:
                need = spf.uncached_tokens(req, mgr)
            else:
                need = req.context_remaining_length
            if tokens_left is not None:
                take = min(need, tokens_left)
                if take < need:
                    take = (take // self.chunk_unit_size) * self.chunk_unit_size
                tokens_left -= take
            slots_left -= 1
            if req.is_first_context_chunk:
                predicted.append(req)
        return predicted, probe_blocks

    def _release_lookahead_admissions(self, keep: set[int]) -> bool:
        """Release the resumed lookahead admissions outside *keep*.

        Each is released as a failed admission is, leaving it as it would be
        without lookahead. Claims that were not resumed hold no GPU pages and
        stay. Once pages were given back, lookahead waits for the context pass:
        preparing again would only take them back. Returns whether any GPU
        pages were given back.
        """
        lookahead = self._admission_lookahead
        if lookahead is None or not lookahead.held:
            return False
        released = False
        for request_id, entry in list(lookahead.held.items()):
            if request_id in keep or not entry.resumed:
                continue
            del lookahead.held[request_id]
            if request_id in self.kv_cache_manager.kv_cache_map:
                self.release_context_admission(entry.req)
                lookahead.stats["released_for_pages"] += 1
                released = True
        if released:
            lookahead.refused = True
        return released

    def _lookahead_after_pass(self, scheduled_ctx: RequestList, has_generation: bool) -> None:
        """Settle lookahead admissions once their context pass has run.

        A prepared request the pass admitted is done. One it did not admit is
        released, as the pass releases a failed admission, so the next
        lookahead starts it over against that pass's order.
        """
        lookahead = self._admission_lookahead
        stats = lookahead.stats
        stats["passes"] += 1
        context_pass = not self._prefill_decode_interval.defers_context(has_generation)
        if context_pass:
            lookahead.refused = False
        if context_pass and lookahead.held:
            stats["context_passes"] += 1
            scheduled_ids = {r.py_request_id for r in scheduled_ctx}
            for request_id, entry in list(lookahead.held.items()):
                if request_id in scheduled_ids:
                    # Rejoined when the pass reached it; kept as a safeguard.
                    self._lookahead_rejoin(request_id)
                    stats["admitted_prepared" if entry.resumed else "admitted_claimed"] += 1
                    del lookahead.held[request_id]
                    continue
                del lookahead.held[request_id]
                if request_id in self.kv_cache_manager.kv_cache_map:
                    self.release_context_admission(entry.req)
                    stats["released_unadmitted"] += 1
                else:
                    stats["gone_at_pass"] += 1
        if stats["passes"] >= self._CONTEXT_ADMISSION_LOG_PASSES:
            steps = stats["steps"]
            logger.info(
                f"[V2Scheduler] context admission lookahead over {stats['passes']} passes "
                f"({stats['context_passes']} with lookahead admissions): "
                f"{stats['claims']} claims ({stats['claimed_blocks']} prompt blocks), "
                f"{stats['prepared']} prepared ({stats['prepared_tokens']} cached tokens), "
                f"{stats['split']} resumes deferred to a later step, "
                f"{stats['rejoined']} rejoined from the side stream, "
                f"admitted at their pass {stats['admitted_prepared']} prepared and "
                f"{stats['admitted_claimed']} claimed only, "
                f"released {stats['released_unadmitted']} unadmitted and "
                f"{stats['released_for_pages']} for pages, "
                f"{stats['gone_at_pass']} gone by the pass (refused there or finished), "
                f"refused ahead {stats['claim_refused']} claims and "
                f"{stats['resume_refused']} resumes, held back by the resume gate "
                f"{stats['gated']} and by index slots {stats['slot_limited']}, dropped "
                f"{stats['dropped']}; host {stats['host_ms']:.0f} ms in {steps} steps "
                f"(mean {stats['host_ms'] / max(steps, 1):.1f} ms, "
                f"max {stats['max_step_ms']:.1f} ms)"
            )
            stats.clear()

    # ---- Prefix-aware skip ----

    def _is_prefix_skip_candidate(self, req: LlmRequest) -> bool:
        """Whether *req* may be deferred in favour of a duplicate prefix.

        Only first-chunk context requests: a request already mid-prefill cannot
        be skipped, and an encoder request contributes to the cross pool, which
        the skip deliberately leaves alone.
        """
        return req.state_value == self._context_init_state_value and req.is_first_context_chunk

    def _skip_pays_off_under_reuse_policy(self) -> bool:
        """Whether a one-iteration deferral can actually be repaid by a reuse hit.

        The skip trades TTFT for prefill FLOPs on the premise that the contributor
        commits its first new block promptly, so the deferred duplicate matches it
        on the next pass. That premise is a property of the block-reuse policy, not
        of the scheduler.

        Under ``ALL_REUSABLE`` it holds: blocks are committed per block as prefill
        advances (``should_commit = is_all_reusable or ...``,
        ``kv_cache/kv_cache_manager_v2.py:4112``), so the deferral is bounded by
        one iteration and always pays.

        Under every other policy it does not. The case that matters today is
        hybrid/SSM: any mamba layer downgrades ``ALL_REUSABLE`` to ``PER_REQUEST``
        (``kv_cache/mamba_cache_manager.py:3140-3146``), and
        ``MambaHybridCacheManagerV2.update_context_resources``
        (``kv_cache/mamba_cache_manager.py:4217-4218``) then commits only at an SSM
        snapshot boundary or at the end of the whole context. Snapshots are off by
        default (``MambaStateConfig.periodic_snapshot_interval`` defaults to 0,
        ``llm_args.py:3989``), so in the default configuration nothing is committed
        until the contributor's entire prefill finishes -- and the duplicate is
        re-deferred for all of it, because the contributor stays in flight and
        re-registers its key every iteration.

        Worse, a commit tags exactly one block with an SSM page, the ordinal
        holding ``num_committed_tokens - 1`` (``_core/_kv_cache.py:1078``), and
        ``_prune_match`` truncates a match to the last block carrying such a page,
        or to nothing when there is none (``_block_radix_tree.py:755-758``). A
        duplicate that shares a prefix but diverges before the contributor's end
        therefore waits out that whole prefill and then still reuses nothing. That
        is a TTFT regression with no compensating saving, so gate rather than
        defer.

        Keying this on the policy rather than on "is there an SSM life cycle"
        makes the gate self-lifting: configuring periodic snapshots does not by
        itself restore per-block commits, and any future policy that does commit
        eagerly can opt in here explicitly.

        Called once, from ``__init__``, to fold into ``_prefix_skip_enabled``.
        """
        from ..kv_cache.kv_cache_manager_v2 import BlockReusePolicy

        return self.kv_cache_manager.block_reuse_policy == BlockReusePolicy.ALL_REUSABLE

    def _collect_contributed_blocks(
        self, requests_list: RequestList, pending_ctx: RequestList, inflight_request_ids: set[int]
    ) -> Optional[set]:
        """Blocks already promised by context requests executing right now.

        A request that is mid-prefill cannot be skipped, so whatever it is about
        to commit is registered up front and later duplicates defer to it. This
        seeds the set that the phase-2 loop then extends as it schedules.

        Only chunk continuations that are actually in flight qualify. One that
        is merely pending registers through the normal post-``SCHEDULED`` path
        instead: it precedes its duplicates in arrival order, so coverage is the
        same in practice, and nothing is ever deferred behind a contributor that
        might not run. Deferring behind a request that does not run could
        produce an iteration scheduling nothing, which the deadlock detector
        would report as a hang.

        With ``TRTLLM_SCHED_PREFIX_SKIP_PENDING=1`` every started continuation
        qualifies, in flight or not, and each request's deferrals are bounded
        by ``TRTLLM_SCHED_PREFIX_SKIP_MAX_DEFER_PASSES`` instead.

        Returns None when the skip provably cannot fire this iteration, which
        lets the caller avoid every probe: nothing else consumes the radix walk,
        so a probe that cannot change a decision is pure overhead.
        """
        if not self._prefix_skip_enabled:
            return None
        num_candidates = sum(1 for req in pending_ctx if self._is_prefix_skip_candidate(req))
        if num_candidates == 0:
            return None
        in_flight = [
            req
            for req in requests_list
            if req.state_value == self._context_init_state_value
            and not req.is_first_context_chunk
            and (self._prefix_skip_pending or req.request_id in inflight_request_ids)
        ]
        if not in_flight and num_candidates < 2:
            # A lone candidate with nothing running can never be deferred: only
            # requests examined before it can register, and there are none.
            has_pending_continuation = any(
                req.state_value == self._context_init_state_value and not req.is_first_context_chunk
                for req in pending_ctx
            )
            if not has_pending_continuation:
                return None
        contributed = set()
        for req in in_flight:
            key = self._continuation_block_key(req)
            if key is not None:
                contributed.add(key)
        return contributed

    def _continuation_block_key(self, req: LlmRequest) -> bytes | None:
        """``probe_first_new_block_key`` of *req*, cached on a started request's commits.

        With ``TRTLLM_SCHED_PREFIX_SKIP_KEY_CACHE=1`` the key of a started
        context request is reused while its committed token count is unchanged.
        """
        manager = self.kv_cache_manager
        if not self._prefix_skip_key_cache or req.is_first_context_chunk:
            return manager.probe_first_new_block_key(req)
        request_id = req.py_request_id
        kv_cache = manager.kv_cache_map.get(request_id)
        stamp = None if kv_cache is None else kv_cache.num_committed_tokens
        cached = self._continuation_key_cache.get(request_id)
        if stamp is not None and cached is not None and cached[0] == stamp:
            return cached[1]
        key = manager.probe_first_new_block_key(req)
        if stamp is not None:
            if len(self._continuation_key_cache) > self._PREFIX_SKIP_STATE_MAX_ENTRIES:
                self._continuation_key_cache.clear()
            self._continuation_key_cache[request_id] = (stamp, key)
        return key

    def _forget_admitted_prefix_skip_state(
        self, scheduled_ctx: RequestList, requests_list: RequestList
    ) -> None:
        """Drop the prefix-skip bookkeeping of requests admitted this pass."""
        for req in scheduled_ctx:
            self._deferred_first_block_key.pop(req.py_request_id, None)
            self._prefix_skip_defer_passes.pop(req.py_request_id, None)
        if len(self._deferred_first_block_key) > self._PREFIX_SKIP_STATE_MAX_ENTRIES:
            self._deferred_first_block_key.clear()
        if len(self._prefix_skip_defer_passes) > self._PREFIX_SKIP_STATE_MAX_ENTRIES:
            live = {r.py_request_id for r in requests_list}
            self._prefix_skip_defer_passes = {
                k: v for k, v in self._prefix_skip_defer_passes.items() if k in live
            }

    # ---- Per-type scheduling methods ----

    def _try_schedule_encoder(
        self, req: LlmRequest, budget: BudgetTracker
    ) -> tuple[ScheduleAction, int]:
        """Try to schedule an encoder request.

        Encoder admission does not need KV blocks for decoder work. Decoder
        context is the first step that reserves self- and cross-KV blocks and
        writes K/V projections into the cross cache.

        Returns ``(action, tokens)`` where *tokens* is meaningful only
        when *action* is ``SCHEDULED``.
        """
        # Encoder-decoder runtime requires a cross pool for the later decoder
        # context step. If the runtime did not plumb one through, surface this
        # loudly rather than silently routing to the self pool, which would
        # corrupt the dual-pool contract.
        if self.cross_kv_cache_manager is None:
            raise RuntimeError(
                f"Encoder-init request {req.py_request_id} requires a cross_kv_cache_manager."
            )

        req_tokens = req.encoder_output_len
        if not budget.can_fit_tokens(req_tokens):
            return ScheduleAction.STOP, 0
        assert self.max_context_length is None or req_tokens <= self.max_context_length, (
            f"The number of encoder tokens ({req_tokens}) exceeds the limit value ({self.max_context_length})"
        )
        return ScheduleAction.SCHEDULED, req_tokens

    def _residents_without_active_cache(self, requests_list: RequestList) -> int:
        """Started generation requests whose KV cache is not active (fit gate only).

        Suspended (their pages evictable, so the fit gate counts them as free) or
        given up; either way they need pages back before newer requests take them.
        """
        is_active = self.kv_cache_manager.is_request_active
        return sum(
            1
            for req in requests_list
            if req.is_generation_in_progress_state
            and not req.is_generation_to_complete_state
            and not is_active(req.py_request_id)
        )

    def _try_schedule_disagg_gen_init(
        self, req: LlmRequest, budget: BudgetTracker
    ) -> tuple[ScheduleAction, int]:
        """Try to schedule a disagg generation init request.

        Disagg gen init requests bypass normal state gating but still need
        KV cache allocation inline. Aligned with C++ CapacityScheduler which
        treats disagg_gen_init identically to context_init for block/PEFT/
        maxNumRequests accounting.

        Returns ``(action, tokens)``.  *tokens* is 0 because disagg requests
        don't participate in the forward pass token budget.
        """
        # Only the target manager receives prompt KV. Drafters that need it
        # under disagg keep their layers in that manager (MTP/Eagle fold them
        # in; DFlash uses explicit draft layer specs). A separate draft manager
        # gets no transfer and no paired-reuse path here.
        if not self.kv_cache_manager.prepare_disagg_gen_init(req):
            logger.debug("prepare_disagg_gen_init failed for request %s", req.py_request_id)
            return ScheduleAction.SKIP, 0
        return ScheduleAction.SCHEDULED, 0

    def _try_schedule_context(
        self,
        req: LlmRequest,
        budget: BudgetTracker,
        preempt_for_pages: Callable[[LlmRequest], bool],
    ) -> tuple[ScheduleAction, int, bool]:
        """Try to schedule a context request (chunked or non-chunked).

        Returns ``(action, tokens, chunking_flag)``.  *tokens* and
        *chunking_flag* are meaningful only when *action* is ``SCHEDULED``.

        Source reservations advance the prefix before budget checks. Destination
        pages are allocated here; loads are accepted after the final batch trims.
        A loading request remains outside the schedulable state range.
        """
        first_chunk = req.is_first_context_chunk
        # A PP stage-agreement reservation (pp_stage_agree.py) records
        # whether its own admission was refused pages; nothing else does.
        stage_reserved = first_chunk and reserved_depth(req) is not None
        # KVRG replays a stock outcome that never holds a stage reservation, so a
        # reserved first chunk always takes the stock path.
        gate = (
            self._kvrg_track
            and self.chunking_enabled
            and not self._kvrg_bypass
            and not stage_reserved
        )
        if gate:
            # KVRG: replay a failed first chunk's stock outcome while nothing it needs changed.
            gated = self._kvrg_check(req, budget, preempt_for_pages)
            if gated is not None:
                return gated, 0, False
            self._kvrg_fail_kind = None
        if stage_reserved:
            refused_before, self._ctx_page_refused = self._ctx_page_refused, False
        if self._admission_lookahead is None:
            result = self._try_schedule_context_once(req, budget, preempt_for_pages)
        else:
            result = self._try_schedule_context_after_lookahead(req, budget, preempt_for_pages)

        if first_chunk and result[0] is not ScheduleAction.SCHEDULED:
            if stage_reserved:
                # The reservation is a hold on purpose: every stage holds the
                # agreed prefix until the chunk runs. Keep it, suspended, for a
                # later pass; the stage agreement gives it back under pressure.
                self._keep_stage_reservation(req, page_refused=self._ctx_page_refused)
            else:
                # Failed admission must not retain prefix-reuse holds. Suspension
                # alone cannot release them when the last cache tier is full.
                self.release_context_admission(req)
        if stage_reserved:
            self._ctx_page_refused = self._ctx_page_refused or refused_before

        if gate:
            self._kvrg_record(req, first_chunk, result[0])
        return result

    def context_pages_refused_last_pass(self) -> bool:
        """Whether the KV pool refused a context admission in the last pass."""
        return self._ctx_page_refused

    def _keep_stage_reservation(self, req: LlmRequest, page_refused: bool = False) -> None:
        """Put back a first chunk that failed admission but holds a stage reservation.

        PP stage agreement only. The caches stay (suspended: a resumed
        reservation gives its onboarded pages back to the eviction lists of the
        upper tiers but keeps holding them), and the cursor returns to the
        start, so a later pass resumes the reservation at the agreed depth.
        ``page_refused`` (the pool refused it pages, not the token budget) is
        left on the request for the stage agreement (``py_pp_page_refused``).
        """
        req.py_pp_page_refused = page_refused
        if self.ctx_diag is not None and req.py_request_id in self.kv_cache_manager.kv_cache_map:
            # Counted whether or not the cache is still active here: a resize
            # refused pages has already suspended a first chunk's cache.
            self.ctx_diag.reservation_suspended(page_refused)
        for manager in (self.kv_cache_manager, self.draft_kv_cache_manager):
            if manager is not None and req.py_request_id in manager.kv_cache_map:
                manager.suspend_request(req)
        self._clear_request_runtime_state(req)
        rewind_context_after_cache_drop(req, self.tokens_per_block)

    def _try_schedule_context_once(
        self,
        req: LlmRequest,
        budget: BudgetTracker,
        preempt_for_pages: Callable[[LlmRequest], bool],
    ) -> tuple[ScheduleAction, int, bool]:
        if self.chunking_enabled:
            return self._try_schedule_context_chunked(req, budget, preempt_for_pages)
        return self._try_schedule_context_full(req, budget, preempt_for_pages)

    def _try_schedule_context_after_lookahead(
        self,
        req: LlmRequest,
        budget: BudgetTracker,
        preempt_for_pages: Callable[[LlmRequest], bool],
    ) -> tuple[ScheduleAction, int, bool]:
        """``_try_schedule_context_once``, with the pages lookahead took early given back.

        Lookahead resumed some first chunks before this pass. If *req* is
        refused for pages while any of them that this pass has not reached yet
        still hold pages, those are released -- the state the pass would be in
        without lookahead -- and *req* is tried once more.
        """
        self._lookahead_reached.add(req.py_request_id)
        # From here on the pass treats a prepared cache as its own, on its stream.
        self._lookahead_rejoin(req.py_request_id)
        refused_before, self._ctx_page_refused = self._ctx_page_refused, False
        result = self._try_schedule_context_once(req, budget, preempt_for_pages)
        if (
            result[0] is not ScheduleAction.SCHEDULED
            and self._ctx_page_refused
            and self._release_lookahead_admissions(keep=self._lookahead_reached)
        ):
            if req.is_first_context_chunk:
                self.release_context_admission(req)
            # The retry alone decides whether this request was refused for
            # pages, for the backoff and the diagnostics alike.
            self._ctx_page_refused = False
            if self._admission_diag is not None:
                self._admission_diag.count("page_refused", -1)
            result = self._try_schedule_context_once(req, budget, preempt_for_pages)
        self._ctx_page_refused = self._ctx_page_refused or refused_before
        return result

    def release_context_admission(self, req: LlmRequest) -> None:
        """Free a first-chunk context's caches in every pool and rewind its cursor.

        Its next admission then starts from a fresh prefix match.
        """
        for manager in (
            self.kv_cache_manager,
            self.draft_kv_cache_manager,
            self.cross_kv_cache_manager,
        ):
            if manager is not None and req.py_request_id in manager.kv_cache_map:
                manager.free_resources(req)
        rewind_context_after_cache_drop(req, self.tokens_per_block)

    def adopt_context_chunk(self, req: LlmRequest, chunk_size: int) -> bool:
        """Size and allocate a context chunk another pipeline rank scheduled.

        Pages are allocated here rather than in ``prepare_resources``, so a chunk
        this rank's own pass refused (or sized differently) has no pages behind
        it until this runs. Same steps as ``_try_schedule_context_chunked``
        after its budget arithmetic: create or resume the cache, then grow it to
        cover the chunk (plus draft tokens on the last chunk).
        """
        if not self._prepare_context_pair(req):
            return False
        req.context_chunk_size = chunk_size
        num_tokens = chunk_size
        if req.is_last_context_chunk:
            num_tokens += get_draft_token_length(req)
        return self._try_allocate_context(req, num_tokens)

    def adopt_first_context_chunk(self, req: LlmRequest, position: int, chunk_size: int) -> bool:
        """Admit a first context chunk at the reuse depth another pipeline rank chose.

        PP stage agreement only (``pp_stage_agree.py``). The first rank
        admitted the chunk from ``position``, the depth every stage confirmed;
        this rank must resume the request at the same position or it would run
        its layers at other token positions than the hidden states it receives.
        The request normally holds this rank's reservation at exactly
        ``position`` (``reserve_first_context_chunk``), which is resumed here.
        Otherwise -- no reservation, or one at another depth -- the cache is
        dropped and the prefix claimed afresh, capped at ``position``. Then the
        chunk is sized and allocated as ``adopt_context_chunk`` does.

        Returns False when the cache or the chunk cannot be allocated.

        Raises:
            RuntimeError: this rank can reuse less than ``position`` tokens of
                the prompt, so it cannot run the chunk.
        """
        from ..pp_stage_agree import set_reserved_depth, set_reuse_cap

        if self.ctx_diag is not None:
            self.ctx_diag.first_chunk_adopted(reserved_depth(req), position)
        set_reuse_cap(req, position)
        if not self._prepare_context_pair(req):
            return False
        reached = req.context_current_position
        if reached != position:
            if self.ctx_diag is not None:
                self.ctx_diag.first_chunk_reclaimed()
            self.release_context_admission(req)
            set_reserved_depth(req, None)
            if not self._prepare_context_pair(req):
                return False
            reached = req.context_current_position
        if reached != position:
            self.release_context_admission(req)
            raise RuntimeError(
                f"PP stage agreement: this rank can resume context request "
                f"{req.py_request_id} at position {reached} only, but the first PP "
                f"rank admitted its first chunk at the {position}-token prefix "
                "every stage confirmed. This rank held no reservation at that "
                "depth; the chunk cannot run here."
            )
        set_reserved_depth(req, None)
        req.context_chunk_size = chunk_size
        num_tokens = chunk_size
        if req.is_last_context_chunk:
            num_tokens += get_draft_token_length(req)
        return self._try_allocate_context(req, num_tokens)

    def reserve_first_context_chunk(self, req: LlmRequest, cap: Optional[int]) -> Optional[int]:
        """Claim and hold the reusable prefix of a waiting first chunk, capped at ``cap``.

        PP stage agreement only (``pp_stage_agree.py``). Drops any cache
        the request holds, then creates its caches (target, and draft when
        paired) with the reuse match capped at ``cap`` (None: uncapped) but does
        not resume them: a created cache holds its matched prefix pages
        without onboarding them (a held page is never dropped, though it can
        still move to a lower cache tier), so the depth it returns stays
        claimable until the chunk is admitted, which resumes it. The request's
        cursor is left at its start.

        Returns:
            The depth the claim reached -- after the core pruned it to an
            endpoint every life cycle has pages for -- or None when no cache
            could be created now.
        """
        from ..pp_stage_agree import set_reserved_depth, set_reuse_cap

        set_reserved_depth(req, None)
        self.release_context_admission(req)
        set_reuse_cap(req, cap)
        if not self._prepare_context_pair(req, resume=False):
            self.release_context_admission(req)
            return None
        depth = self.kv_cache_manager.kv_cache_map[req.py_request_id].num_committed_tokens
        set_reserved_depth(req, depth)
        return depth

    def reservation_leaves_chunk_room(self, req: LlmRequest) -> bool:
        """Whether the pools could still allocate ``req``'s first chunk with every
        held page where it is.

        PP stage agreement only: a follower stage that already holds a
        reservation asks this after reserving ``req``'s prefix, and declines the
        reservation when it is False (``PPStageAgreement.answer_proposals``).
        The chunk is the largest one the request can get: the rest of its
        prompt after the reserved depth, at most ``max_num_tokens``.
        """
        depth = reserved_depth(req) or 0
        num_tokens = max(req.prompt_len - depth, 0)
        if self.max_num_tokens is not None:
            num_tokens = min(num_tokens, self.max_num_tokens)
        num_tokens += get_draft_token_length(req)
        for manager in (self.kv_cache_manager, self._joint_draft_manager):
            if manager is None:
                continue
            has_room = getattr(manager, "has_room_for_context_tokens", None)
            if has_room is not None and not has_room(num_tokens):
                return False
        return True

    def adopt_generation_step(self, req: LlmRequest) -> bool:
        """Grow a generation request's cache for a step another pipeline rank scheduled."""
        return self._try_allocate_generation(req)

    def _try_schedule_context_full(
        self,
        req: LlmRequest,
        budget: BudgetTracker,
        preempt_for_pages: Callable[[LlmRequest], bool],
    ) -> tuple[ScheduleAction, int, bool]:
        """Try to schedule a non-chunked context request.

        Returns ``(action, tokens, chunking_flag)``.
        """
        pre_prepare_context_tokens = req.context_remaining_length
        draft_len = get_draft_token_length(req)
        if not self.enable_prefix_aware_scheduling:
            req_tokens = pre_prepare_context_tokens + draft_len
            if not budget.can_fit_tokens(req_tokens):
                return ScheduleAction.STOP, 0, False
            assert (
                self.max_context_length is None
                or pre_prepare_context_tokens <= self.max_context_length
            ), (
                f"Context tokens ({pre_prepare_context_tokens}) exceeds limit ({self.max_context_length})"
            )

        # Prepare first so block reuse updates context_remaining_length
        # before budget check.
        if not self._prepare_context_pair(req):
            logger.debug(f"prepare_context failed for context request {req.py_request_id}")
            self._note_page_refusal()
            return ScheduleAction.STOP, 0, False

        context_tokens = req.context_remaining_length
        if self.enable_prefix_aware_scheduling:
            req_tokens = context_tokens + draft_len

            if not budget.can_fit_tokens(req_tokens):
                return ScheduleAction.STOP, 0, False

            assert self.max_context_length is None or context_tokens <= self.max_context_length, (
                f"Context tokens ({context_tokens}) exceeds limit ({self.max_context_length})"
            )

        # V2 resizes KV cache directly in the scheduler (no separate
        # prepareResources for main cache), so include draft tokens.
        if not self._try_allocate_context(req, context_tokens + draft_len):
            # Out of pages. Give up one started request so this one can
            # proceed, and retry next iteration: a failed resize leaves a
            # first chunk suspended, so the retry has to go back through
            # prepare_context to resume it.
            if preempt_for_pages(req):
                return ScheduleAction.STOP, 0, False
            self._note_page_refusal()
            return ScheduleAction.SKIP, 0, False

        cross_action = self._try_schedule_cross_context(req)
        if cross_action is not ScheduleAction.SCHEDULED:
            self._suspend_request(req)
            return cross_action, 0, False

        return ScheduleAction.SCHEDULED, req_tokens, False

    def _mcb_async_reserved(self, req: LlmRequest) -> bool:
        """MCB: whether *req* holds a connector prefix reservation that will load asynchronously (it is then
        parked before the forward and computes nothing this pass)."""
        connector = getattr(self.kv_cache_manager, "kv_connector_manager", None)
        if connector is None or not getattr(connector, "prefix_reservations_enabled", False):
            return False
        reservation = connector.get_prefix_reservation(req)
        return (
            reservation is not None and reservation.is_async and reservation.end > reservation.start
        )

    def _mcb_try_load_ahead(
        self, req: LlmRequest, budget: BudgetTracker, scheduled_ctx: RequestList
    ) -> bool:
        """MCB experiment (TRTLLM_MCB_LOAD_AHEAD=1): start the connector prefix load of a first-chunk request the
        token budget cannot fit this pass. It is admitted against a fresh budget (pages for its prefix and one
        chunk) and kept only when its prefix loads asynchronously, i.e. it is parked before the forward and
        computes nothing this pass; it is charged no tokens. Anything else is rolled back like a failed first-chunk
        admission (caches freed, cursor rewound), so the request stays pending exactly as before. Tried once per
        request, never preempts."""
        if (
            not req.is_first_context_chunk
            or getattr(req, "py_mcb_la_tried", False)
            or getattr(req, "py_connector_skip_store", False)
            or req.py_request_id in self.kv_cache_manager.kv_cache_map
        ):
            return False
        req.py_mcb_la_tried = True
        peft_pages = budget.peft_pages_needed(req)
        if peft_pages is None:
            return False
        shadow = BudgetTracker(self.max_num_tokens, self.max_num_requests, self.peft_cache_manager)
        # A load-ahead attempt is tried once per request, against a fresh budget: always for real (KVRG).
        self._kvrg_bypass = True
        try:
            action, _, _ = self._try_schedule_context(req, shadow, lambda _r: False)
        finally:
            self._kvrg_bypass = False
        if action is not ScheduleAction.SCHEDULED:
            return False
        if self._mcb_async_reserved(req):
            scheduled_ctx.append(req)
            budget.commit(req, 0, peft_pages)
            return True
        self.release_context_admission(req)
        mcb = getattr(self, "_mcb_pass", None)
        if mcb is not None:
            mcb["la_rollback"] += 1
        return False

    def _note_page_refusal(self) -> None:
        """Record that the KV pool refused a context admission this pass."""
        self._ctx_page_refused = True
        mcb = getattr(self, "_mcb_pass", None)
        if mcb is not None:
            mcb["page_refused"] += 1
        if self._admission_diag is not None:
            self._admission_diag.count("page_refused")

    def _has_context_chunk_budget(self, budget: BudgetTracker) -> bool:
        remaining = budget.remaining_tokens
        return remaining is None or (
            remaining > 0
            and (
                self.chunking_policy == ContextChunkingPolicy.FORCE_CHUNK
                or remaining >= self.chunk_unit_size
            )
        )

    def _try_schedule_context_chunked(
        self,
        req: LlmRequest,
        budget: BudgetTracker,
        preempt_for_pages: Callable[[LlmRequest], bool],
    ) -> tuple[ScheduleAction, int, bool]:
        """FCFS interleaved chunking for a single context request.

        Returns ``(action, chunk_tokens, chunking_flag)``.

        Chunking uses implicit skip on failure (not break): a ctx that can't
        be chunked small enough is skipped, allowing subsequent gen requests
        (needing only ~1 token) to still be scheduled.
        """
        remaining_budget = budget.remaining_tokens
        pre_prepare_context_remaining = req.context_remaining_length
        force_chunk = self.chunking_policy == ContextChunkingPolicy.FORCE_CHUNK

        if not self._has_context_chunk_budget(budget):
            return ScheduleAction.SKIP, 0, False

        # Prepare context (create _KVCache, block reuse, resume — no resize)
        if not self._prepare_context_pair(req):
            logger.debug(f"prepare_context failed for chunked context request {req.py_request_id}")
            self._note_page_refusal()
            self._kvrg_fail_kind = "prepare"
            self._kvrg_fail_chunk = 0
            return ScheduleAction.SKIP, 0, False

        # Calculate chunk size from remaining budget
        #    (context_remaining_length is now correct after block reuse)
        context_remaining = req.context_remaining_length
        if force_chunk:
            # Snapshot boundaries can be shorter than chunk_unit_size.
            assert isinstance(req.expect_snapshot_points, list)
            # With no remaining state to snapshot, avoid artificial boundaries.
            chunk_size = _get_forced_context_chunk_size(req)
            budget_context_remaining = context_remaining
        else:
            budget_context_remaining = (
                context_remaining
                if self.enable_prefix_aware_scheduling
                else pre_prepare_context_remaining
            )
            chunk_size = (
                min(remaining_budget, budget_context_remaining)
                if remaining_budget is not None
                else budget_context_remaining
            )
            if self._ctx_chunk_cap_this_pass is not None:
                chunk_size = min(chunk_size, self._ctx_chunk_cap_this_pass)

        if self.max_context_length is not None:
            chunk_size = min(chunk_size, self.max_context_length)

        chunk_size = min(
            chunk_size, remaining_budget if remaining_budget is not None else chunk_size
        )
        kvrg_budget_chunk = chunk_size

        # Round down to chunk_unit_size boundary only when not hitting the end
        # or a checkpoint.
        if chunk_size < budget_context_remaining and not (
            force_chunk and _is_forced_context_chunk_boundary(req, chunk_size)
        ):
            chunk_size = (chunk_size // self.chunk_unit_size) * self.chunk_unit_size

        if chunk_size <= 0:
            # Out of token budget rather than out of pages, so releasing pages
            # would not help; the next iteration gets a fresh budget. Not
            # suspended either, to avoid pathological suspend/resume cycles.
            return ScheduleAction.SKIP, 0, False

        chunk_size = self._align_chunk_to_mm_block(
            req, chunk_size, remaining_budget, context_remaining
        )
        # Alignment returns 0 when neither snap-up nor snap-down can preserve
        # bidirectional MM attention this iteration — defer the request rather
        # than schedule a chunk that would corrupt attention. Next iteration
        # gets a fresh budget; under steady-state load this resolves quickly.
        if chunk_size <= 0:
            return ScheduleAction.SKIP, 0, False

        budget_chunk_size = chunk_size
        req.context_chunk_size = min(chunk_size, context_remaining)

        # Draft tokens only matter for last chunk (budget + resize)
        chunk_tokens = budget_chunk_size
        resize_tokens = req.context_chunk_size
        if req.is_last_context_chunk:
            draft_len = get_draft_token_length(req)
            if draft_len > 0:
                chunk_tokens += draft_len
                resize_tokens += draft_len

        # V2 resizes KV cache directly in the scheduler, so include
        # draft tokens for last chunk.
        if not self._try_allocate_context(req, resize_tokens):
            # Out of pages, as in _try_schedule_context_full.
            if preempt_for_pages(req):
                return ScheduleAction.STOP, 0, False
            self._note_page_refusal()
            self._kvrg_fail_kind = "alloc"
            self._kvrg_fail_chunk = kvrg_budget_chunk
            return ScheduleAction.SKIP, 0, False

        cross_action = self._try_schedule_cross_context(req)
        if cross_action is not ScheduleAction.SCHEDULED:
            self._suspend_request(req)
            return cross_action, 0, False

        chunking_flag = req.context_chunk_size < req.context_remaining_length

        return ScheduleAction.SCHEDULED, chunk_tokens, chunking_flag

    def _reuse_claim_limit(self, req: LlmRequest) -> int | None:
        """Pair the two pools on one depth before either claims.

        Each probe matches through the D-token lookahead and applies its backoff
        in the same tree walk. Their minimum is therefore the common usable depth:
        ``min(max(m_t-D, 0), max(m_d-D, 0)) == max(min(m_t, m_d)-D, 0)``.

        Doing this up front rather than claim-then-reconcile keeps the mismatch
        path (free the draft pages and re-claim shallower) off the common case.
        """
        draft_manager = self._joint_draft_manager
        if draft_manager is None:
            return None
        # A cross-stage cap (PP stage agreement) bounds both pools' claim.
        cap = getattr(req, "py_pp_reuse_cap", None)
        draft_match = draft_manager.probe_context_reuse(req)
        target_match = self.kv_cache_manager.probe_context_reuse(req)
        if draft_match is None or target_match is None:
            return cap
        common = min(draft_match, target_match)
        return common if cap is None else min(common, cap)

    def _admit_unpaired_draft(self, req: LlmRequest) -> bool:
        """Create and resume an unpaired draft mirror as part of admitting *req*.

        ``_suspend_request`` suspends both pools whenever a draft manager
        exists, but only the joint pairing admits the draft pool through its
        own calls. An unpaired mirror is therefore suspended by eviction -- or
        simply born suspended, which a fresh ``_KVCache`` always is -- and
        nothing here brings it up, so it reaches the draft manager's
        ``prepare_resources`` still suspended. That method cannot defer: the
        target has already been prepared and the request is already in the
        scheduled batch, so it raises and takes the executor loop with it.
        Admitting here turns a refusal into an ordinary allocation failure the
        caller can roll back and retry.

        Returns True when there is nothing to do: no draft pool at all, or a
        joint one that admits itself.
        """
        draft_manager = self.draft_kv_cache_manager
        if draft_manager is None or self._joint_draft_manager is not None:
            return True
        return draft_manager.admit_mirror(req)

    def _pending_ctx_certainly_blocked(self, req: LlmRequest) -> bool:
        """Whether scheduling *req* this iteration is already known to fail.

        Contract: this is a pure fast path. It returns True only when the full
        phase-2 path for *req* would deterministically end in a SKIP with no
        persistent side effects, so skipping the prefix-reuse probe and the
        schedule attempt cannot change any scheduling decision or any state a
        later decision depends on. When in doubt it returns False and the full
        path runs.

        The case it targets: an unpaired draft mirror (DFlash-style hidden-
        state drafters) that reserves full prompt length per request pins the
        draft pool at its ``max_util_for_resume`` gate, so every context
        request beyond the admission ceiling stays pending with its
        ``admit_mirror`` resume refused — yet the loop above re-pays two
        O(prompt) radix walks and a doomed schedule attempt for each of them,
        every iteration. Host step time then scales linearly with the pending
        pile instead of with the scheduled batch.

        Preconditions, each required for decision-neutrality:

        * Chunked prefill only. On the non-chunked path a prepare failure
          returns STOP and ends the loop after a single probe, so there is no
          per-pending-request cost to save — and a ``continue`` here would
          wrongly let later requests be attempted.
        * Context request with an ACTIVE target cache. First-sight requests
          must run the full path: their ``prepare_context`` claims reuse pages
          (protecting them from eviction) and creates the mirror, both side
          effects the skip must preserve. A suspended target must likewise be
          given its resume attempt.
        * ``mirror_admission_certainly_blocked``: the mirror exists, is
          suspended, and the draft pool is above ``max_util_for_resume`` — the
          exact gate ``admit_mirror``'s resume checks first, previewed without
          side effects. Nothing between this check and where ``admit_mirror``
          would run for *this* request can lower draft-pool utilization
          (earlier pending requests have fully finished their attempts, and
          the target-pool calls in between do not touch the draft pool), so
          True here implies the refusal, and the full path's outcome — SKIP,
          request stays pending — is reproduced for free.
        """
        if not self._skip_blocked_pending_ctx or not self.chunking_enabled:
            return False
        draft_manager = self.draft_kv_cache_manager
        if draft_manager is None or self._joint_draft_manager is not None:
            return False
        if req.state_value != self._context_init_state_value:
            return False
        if not self.kv_cache_manager.has_active_cache(req):
            return False
        return draft_manager.mirror_admission_certainly_blocked(req)

    def _prepare_context_pair(self, req: LlmRequest, resume: bool = True) -> bool:
        """Prepare target/draft caches with one verified logical reuse depth.

        ``resume=False`` (``reserve_first_context_chunk``, first chunks only)
        creates the caches without resuming them and leaves the cursor and the
        unpaired draft mirror alone.
        """
        from ..kv_cache.kv_cache_manager_v2 import _settle_context_cursor

        if resume:
            claim = lambda manager, limit: manager.prepare_context_cache(req, limit)  # noqa: E731
        else:
            claim = lambda manager, limit: manager.prepare_context_cache(  # noqa: E731
                req, limit, resume=False
            )
        draft_manager = self._joint_draft_manager
        if draft_manager is None:
            if not resume:
                return self.kv_cache_manager.prepare_context(req, resume=False)
            if not self.kv_cache_manager.prepare_context(req):
                return False
            if self._admit_unpaired_draft(req):
                return True
            # Mirror the joint branch below: a non-first chunk reaches a
            # refused admission with an ACTIVE target cache (prepare_context
            # just resumed it), and leaving it active pins its pages while the
            # request waits on the draft pool -- under pressure, the very
            # requests whose completion would drain that pool can then no
            # longer grow their own target KV. First chunks are rolled back
            # (freed) by _try_schedule_context instead.
            if not req.is_first_context_chunk:
                self._suspend_request(req)
            return False

        if not req.is_first_context_chunk:
            if self.kv_cache_manager.prepare_context(req) and draft_manager.prepare_context(req):
                return True
            self._suspend_request(req)
            return False

        # Both pools claim the depth paired above, so they normally agree first
        # time; the target claim still caps to the draft's in case an eviction
        # landed between the probe and the claim.
        draft_reuse = claim(draft_manager, self._reuse_claim_limit(req))
        if draft_reuse is None:
            self._free_kv_caches(req)
            return False
        common_reuse = claim(self.kv_cache_manager, draft_reuse)
        if common_reuse is None:
            self._free_kv_caches(req)
            return False

        if draft_reuse != common_reuse:
            # The shorter re-claim can itself fall short, so drop straight to
            # no reuse rather than iterate against an eviction we do not own.
            draft_manager.free_resources(req)
            draft_reuse = claim(draft_manager, common_reuse)
            if draft_reuse != common_reuse:
                self._free_kv_caches(req)
                common_reuse = claim(self.kv_cache_manager, 0)
                draft_reuse = claim(draft_manager, 0)
                if common_reuse is None or draft_reuse is None:
                    self._free_kv_caches(req)
                    return False
                # An empty key stream cannot match; anything else means the
                # two page tables describe different prefixes.
                if common_reuse != 0 or draft_reuse != 0:
                    raise RuntimeError(
                        f"Could not establish a common no-reuse fallback for request "
                        f"{req.py_request_id}: target={common_reuse}, draft={draft_reuse}"
                    )

        if not resume:
            return True
        # No enable_block_reuse guard: reaching here means a paired draft pool
        # exists, and KvCacheCreator only pairs when block reuse is on.
        _settle_context_cursor(req, common_reuse, self.kv_cache_manager.tokens_per_block)
        return True

    def _try_allocate_context(self, req: LlmRequest, num_tokens: int) -> bool:
        """Admit one context chunk in both target and draft KV pools."""
        if not self.kv_cache_manager.resize_context(req, num_tokens):
            if self.enable_joint_kv_cache_reuse:
                self._suspend_request(req)
            return False

        draft_manager = self._joint_draft_manager
        if draft_manager is None or draft_manager.try_allocate_draft_context(req, num_tokens):
            return True

        if not self.kv_cache_manager.revert_allocate_context(req):
            # The target dropped its cache and rewound the shared cursor, so
            # drop the draft pool too or it still describes abandoned progress.
            draft_manager.free_resources(req)
        self._suspend_request(req)
        return False

    def _align_chunk_to_mm_block(
        self,
        req: LlmRequest,
        chunk_size: int,
        remaining_budget: Optional[int],
        context_remaining: int,
    ) -> int:
        """Adjust *chunk_size* so a boundary never lands inside a multimodal
        soft-token run that requires intact bidirectional attention.

        Returns the adjusted chunk size, or ``0`` to signal that the caller
        should SKIP this request this iteration (defer to next iteration with
        a fresh budget).

        Two-pronged strategy:
          1. snap-UP: extend the chunk to swallow the rest of the block
             (preferred — block lands wholly in this iteration).
          2. snap-DOWN fallback: if budget / max_context_length / context_remaining
             can't absorb snap-up, shrink the chunk to end *before* the block
             starts; the block lands wholly in the next iteration.

        Last-resort defer (return 0): if the block starts at the chunk's
        left boundary (snap-down would zero the chunk anyway), defer the
        request. We never let a bidirectional MM block straddle a chunk
        boundary — it would silently break attention correctness.

        Raises ``ValueError`` if the block itself exceeds max_context_length —
        no chunk size can fit it, deferring would livelock; surface the
        config error loudly rather than spin silently.

        Gated on ``mm_bidirectional_blocks`` written by the input processor —
        causal-MM models (Llava, Qwen-VL) skip this entirely.
        """
        # `getattr(..., None) or {}` is not enough: on a Mock req the attribute
        # exists as a Mock (truthy) and `.get` returns another Mock (also
        # truthy). Require an actual dict — that's also what the input
        # processor writes in inputs/registry.py.
        mm_data = getattr(req, "py_multimodal_data", None)
        if not isinstance(mm_data, dict):
            return chunk_size
        if not mm_data.get("mm_bidirectional_blocks", False):
            return chunk_size
        cumsum = mm_data.get("multimodal_embed_mask_cumsum")
        if cumsum is None:
            return chunk_size

        unit_size = self.chunk_unit_size
        lo = req.context_current_position
        end_abs = lo + chunk_size
        prompt_len = lo + context_remaining
        if end_abs >= prompt_len or end_abs <= 0:
            return chunk_size

        # Cumsum is INCLUSIVE [P] (length prompt_len) with
        # cumsum[i] = sum(mask[0..i]). So mask[i] = cumsum[i]-cumsum[i-1] for
        # i>=1, and mask[0] = cumsum[0]. Aligned with inputs/registry.py
        # (``embed_mask.cumsum(0)``) and MultimodalRuntimeData.
        #
        # Three-cumsum boundary-in-block detection: positions end_abs-1 and
        # end_abs are both MM iff mask[end_abs-1]==1 AND mask[end_abs]==1.
        # Gemma4's HF processor wraps every soft-token run with non-MM
        # specials (boi/eoi/boa/eoa, embed_mask=0), so two consecutive
        # embed_mask=1 positions always belong to the same block.
        cs_prev = int(cumsum[end_abs - 1].item())
        cs_cur = int(cumsum[end_abs].item())
        if (cs_cur - cs_prev) != 1:
            return chunk_size  # mask[end_abs] != 1
        if end_abs == 1:
            if cs_prev != 1:
                return chunk_size  # mask[0] != 1
        else:
            if (cs_prev - int(cumsum[end_abs - 2].item())) != 1:
                return chunk_size  # mask[end_abs - 1] != 1

        # --- compute block extent (forward + backward walks from end_abs) ---
        # Forward walk: advance while position block_end_abs is MM
        # (mask[block_end_abs] == cumsum[block_end_abs]-cumsum[block_end_abs-1]).
        # Final block_end_abs is the first non-MM position (exclusive end),
        # or prompt_len if the block extends through EOS.
        # Backward walk uses ``> 0`` (not ``> lo``) so block_size below
        # reflects the TRUE block size — important for the impossibility
        # check, which must not be undercounted if a prior iteration somehow
        # advanced into a block (would otherwise mask a real config error).
        block_end_abs = end_abs
        while block_end_abs < prompt_len:
            if (int(cumsum[block_end_abs].item()) - int(cumsum[block_end_abs - 1].item())) != 1:
                break
            block_end_abs += 1

        # Backward walk: decrement while position (block_start_abs - 1) is MM.
        # Final block_start_abs is the first MM position (inclusive start),
        # or 0 if the block extends to BOS.
        block_start_abs = end_abs
        while block_start_abs > 1:
            if (
                int(cumsum[block_start_abs - 1].item()) - int(cumsum[block_start_abs - 2].item())
            ) != 1:
                break
            block_start_abs -= 1
        # Position 0: mask[0] == cumsum[0]; no cumsum[-1] sentinel.
        if block_start_abs == 1 and int(cumsum[0].item()) == 1:
            block_start_abs = 0

        # --- impossibility check ---
        # If the block itself exceeds max_context_length, no chunk size can
        # ever fit it. Deferring would livelock the request. Raise a clear
        # config error rather than letting the scheduler thrash silently.
        block_size = block_end_abs - block_start_abs
        if self.max_context_length is not None and block_size > self.max_context_length:
            raise ValueError(
                f"req {req.py_request_id}: bidirectional multimodal block of "
                f"{block_size} tokens exceeds max_context_length="
                f"{self.max_context_length}. The block must fit in a single "
                f"chunk to preserve bidirectional attention; deferring would "
                f"livelock. Increase max_num_tokens to at least {block_size}."
            )

        # --- snap-up target ---
        # Round up to unit_size so setPrepopulatedPromptLen's downstream
        # floor() doesn't clip the extension back into the block.
        if unit_size > 0 and block_end_abs < prompt_len:
            up_block_end = ((block_end_abs + unit_size - 1) // unit_size) * unit_size
        else:
            up_block_end = block_end_abs
        up_block_end = min(up_block_end, prompt_len)
        up_chunk_size = up_block_end - lo

        up_fits_budget = remaining_budget is None or up_chunk_size <= remaining_budget
        up_fits_max_ctx = (
            self.max_context_length is None or up_chunk_size <= self.max_context_length
        )
        up_fits_remaining = up_chunk_size <= context_remaining

        if up_fits_budget and up_fits_max_ctx and up_fits_remaining and up_chunk_size > chunk_size:
            return up_chunk_size

        # --- snap-down fallback ---
        # Round down to unit_size so the next chunk starts on a kv-block boundary.
        if unit_size > 0:
            down_block_start = (block_start_abs // unit_size) * unit_size
        else:
            down_block_start = block_start_abs

        if down_block_start <= lo:
            logger.warning(
                "req %s: MM block at chunk left edge "
                "(lo=%s, block=[%s, %s)); snap-up does not fit "
                "(up_size=%s, budget=%s, max_ctx=%s, ctx_rem=%s) and "
                "snap-down would zero the chunk. Deferring request to next "
                "iteration to preserve bidirectional MM attention.",
                req.py_request_id,
                lo,
                block_start_abs,
                block_end_abs,
                up_chunk_size,
                remaining_budget,
                self.max_context_length,
                context_remaining,
            )
            return 0

        return down_block_start - lo

    @staticmethod
    def _get_optional_encoder_output_len(req: LlmRequest) -> Optional[int]:
        get_encoder_output_len = getattr(type(req), "try_get_encoder_output_len", None)
        encoder_output_len = (
            get_encoder_output_len(req)
            if get_encoder_output_len is not None
            else getattr(req, "encoder_output_len", None)
        )
        if encoder_output_len is None:
            return None
        return int(encoder_output_len)

    @classmethod
    def _needs_cross_context_allocation(cls, req: LlmRequest) -> bool:
        """Return whether decoder context must reserve cross-KV for *req*."""
        if cls._get_optional_encoder_output_len(req) is None:
            return False
        skip_projection = getattr(req, "py_skip_cross_kv_projection", False)
        return not (isinstance(skip_projection, bool) and skip_projection)

    def _try_schedule_cross_context(self, req: LlmRequest) -> ScheduleAction:
        """Reserve cross-KV blocks for the first decoder context step."""
        if not self._needs_cross_context_allocation(req):
            return ScheduleAction.SCHEDULED

        if self.cross_kv_cache_manager is None:
            logger.warning(
                "Decoder context request %s requires cross-KV cache but "
                "no cross_kv_cache_manager is configured. Skipping.",
                req.py_request_id,
            )
            return ScheduleAction.STOP

        req_tokens = self._get_optional_encoder_output_len(req)
        if req_tokens is None:
            return ScheduleAction.SCHEDULED
        if not self._try_allocate_cross_context(self.cross_kv_cache_manager, req, req_tokens):
            return ScheduleAction.SKIP
        return ScheduleAction.SCHEDULED

    @staticmethod
    def _try_allocate_cross_context(
        cross_kv_cache_manager, req: LlmRequest, req_tokens: int
    ) -> bool:
        """Reserve V2 cross-KV without mutating decoder context position."""
        kv_cache = cross_kv_cache_manager.kv_cache_map.get(req.py_request_id)
        if kv_cache is None:
            if not req.is_first_context_chunk:
                logger.debug(
                    "cross KV cache missing for non-first context chunk, request %s",
                    req.py_request_id,
                )
                return False
            input_tokens = (
                req.get_encoder_unique_tokens()
                if cross_kv_cache_manager.enable_block_reuse
                else None
            )
            kv_cache = cross_kv_cache_manager._create_kv_cache(
                req.py_request_id, req.lora_task_id, input_tokens
            )
            kv_cache.cuda_stream = cross_kv_cache_manager._stream.cuda_stream

        if not cross_kv_cache_manager.enable_block_reuse:
            kv_cache.stop_committing()

        if not cross_kv_cache_manager._resume_and_restore(req.py_request_id, kv_cache):
            return False

        target_capacity = req_tokens + cross_kv_cache_manager.num_extra_kv_tokens
        if not kv_cache.resize(max(kv_cache.capacity, target_capacity)):
            if req.is_first_context_chunk:
                kv_cache.suspend()
            return False

        return True

    def _try_schedule_generation(
        self,
        req: LlmRequest,
        budget: BudgetTracker,
        requests_list: list,
        req_it: int,
        req_it_end: int,
        recompute_pause_state: _RecomputePauseState,
        evicted: RequestList,
        recompute_paused: RequestList,
        inflight_request_ids: set[int],
        scheduled_beam_width: int,
    ) -> tuple[ScheduleAction, int, int, int]:
        """Try to schedule a generation request.

        Returns ``(action, tokens, scheduled_beam_width, req_it_end)``.
        *tokens* is meaningful only when *action* is ``SCHEDULED``.
        """
        beam_width = req.get_beam_width_by_iter(for_next_iteration=False)
        req_tokens = beam_width + get_draft_token_length(req)

        if not budget.can_fit_tokens(req_tokens):
            return ScheduleAction.STOP, 0, scheduled_beam_width, req_it_end

        if scheduled_beam_width == 0:
            scheduled_beam_width = beam_width
        elif scheduled_beam_width != beam_width:
            return ScheduleAction.SKIP, 0, scheduled_beam_width, req_it_end

        success = self._try_allocate_generation(req)
        # getattr: both are opt-in; stand-ins built without __init__ have neither.
        if not success and getattr(self, "_prepared_ahead", None):
            # Caches prepared ahead of admission give their pages back before
            # any running request is evicted for them.
            self._release_prepared_ahead()
            success = self._try_allocate_generation(req)

        # First chunks resumed ahead of their context pass give their pages
        # back before any started request is evicted for them.
        if (
            not success
            and getattr(self, "_admission_lookahead", None) is not None
            and self._release_lookahead_admissions(keep=self._lookahead_reached)
        ):
            success = self._try_allocate_generation(req)

        if not success:
            if self.has_cp_helix:
                # No-evict stance: every validated helix run used
                # GUARANTEED_NO_EVICT semantics; eviction stays off under
                # helix until a KV-pressure e2e validates it.
                raise RuntimeError(
                    f"[V2Scheduler] KV allocation failed for helix request "
                    f"{req.py_request_id}; eviction is disabled under helix "
                    f"CP pending end-to-end validation. Increase "
                    f"kv_cache_config.max_gpu_total_bytes (rank-local bytes) "
                    f"or max_tokens (GLOBAL tokens across CP ranks, not "
                    f"per-rank), or reduce concurrency."
                )
            req_it_end, success = self._try_evict_for_gen(
                req, requests_list, req_it, req_it_end, evicted, inflight_request_ids
            )

        if not success:
            req_it_end, success = self._try_recompute_pause_for_gen(
                req,
                requests_list,
                req_it,
                req_it_end,
                recompute_pause_state,
                evicted,
                recompute_paused,
                inflight_request_ids,
            )

        if success:
            return ScheduleAction.SCHEDULED, req_tokens, scheduled_beam_width, req_it_end

        # Self-eviction: suspend this gen request to free its
        # GPU pages so other requests can resume().
        # Skip if already suspended — suspending again is a no-op
        # that frees no pages.
        if self.kv_cache_manager.is_request_active(
            req.py_request_id
        ) and not self._has_pending_connector_load(req):
            logger.debug(
                f"[V2Scheduler] Self-evicting request {req.py_request_id} "
                f"(state={req.state.name}) to free GPU pages"
            )
            self._suspend_request(req)
            evicted.append(req)

        return ScheduleAction.STOP, 0, scheduled_beam_width, req_it_end

    def _try_allocate_generation(self, req: LlmRequest) -> bool:
        """Atomically admit one generation step in target and draft pools.

        The draft pool mirrors the target pool (same requests, same block
        boundaries, same ``tokens_per_block``), so a draft-side failure just
        means this request does not fit. Roll the target growth back and report
        a plain allocation failure, letting the caller run the same evict /
        recompute-pause / self-suspend ladder it uses for target-pool pressure.

        An unpaired draft pool sizes itself in ``prepare_resources`` rather than
        here, but its mirror still has to be admitted under this rollback: see
        ``_admit_unpaired_draft``.
        """
        if not self.kv_cache_manager.try_allocate_generation(req):
            return False

        draft_manager = self._joint_draft_manager
        if draft_manager is None:
            if self._admit_unpaired_draft(req):
                return True
        elif draft_manager.try_allocate_generation(req):
            return True

        self.kv_cache_manager.revert_allocate_generation(req)
        return False

    # ---- Eviction ----

    @staticmethod
    def _is_started_request(req: LlmRequest) -> bool:
        """A request that has begun execution and can be paused.
        Matches V1: (context_init && !first_chunk) || generation_in_progress.
        """
        return (
            req.is_context_init_state and not req.is_first_context_chunk
        ) or req.is_generation_in_progress_state

    def _suspend_request(self, req: LlmRequest, evicted: bool = False) -> None:
        """Suspend a request's KV cache in both main and draft managers.

        ``evicted`` marks a suspension that frees pages for a generation step;
        only the opt-in context-path counters (``ctx_diag``) read it.

        TODO: Also release PEFT resources (mark_request_done) for the
        suspended request so the C++ PeftCacheManager can evict its
        adapter pages.  Currently only KV cache is freed; the adapter
        remains "active" on device, which could cause ensure_batch to
        fail if it needs to load a different adapter into a full cache.
        """
        if (
            self.ctx_diag is not None
            and req.is_context_init_state
            and self.kv_cache_manager.is_request_active(req.py_request_id)
        ):
            self.ctx_diag.context_suspended(not req.is_first_context_chunk, evicted)
        self._clear_request_runtime_state(req)
        self.kv_cache_manager.suspend_request(req)
        if self.draft_kv_cache_manager is not None:
            self.draft_kv_cache_manager.suspend_request(req)

    def _clear_request_runtime_state(self, req: LlmRequest) -> None:
        req.py_batch_idx = None

    # ---- KVRG: out-of-pages context retry gate (see the module header) ----

    def _kvrg_init(self) -> None:
        self._kvrg_track = True
        self._kvrg_max_skip = _kvrg_max_skip_from_env()
        self._kvrg_iter = 0
        # py_request_id -> (page counts after the failure, budget chunk of the failed attempt
        # (0: prepare failure), "alloc" | "prepare", pass of the attempt)
        self._kvrg_fail: dict = {}
        self._kvrg_sig_cache = None
        self._kvrg_fail_kind = None
        self._kvrg_fail_chunk = 0
        self._kvrg_retry_reason: dict = {}
        self._kvrg_shadow_ids: set = set()
        self._kvrg_cnt = Counter()
        self._kvrg_tot = Counter()
        self._kvrg_last_log = time.monotonic()
        try:
            from tensorrt_llm._utils import mpi_rank

            self._kvrg_rank = int(mpi_rank())
        except Exception:  # noqa: BLE001
            self._kvrg_rank = -1
        sig_len = -1
        try:
            sig_len = len(self._kvrg_signature())
            why = None if sig_len > 0 else "no pool reports page counts"
        except Exception as exc:  # noqa: BLE001
            why = f"{type(exc).__name__}: {exc}"
        self._kvrg_sig_cache = None
        if why is not None:
            self._kvrg_track = False
            logger.warning(
                f"[M31 KVRG] disabled rank={self._kvrg_rank}: page counts unavailable ({why})"
            )
        if not self.chunking_enabled:
            logger.warning("[M31 KVRG] has no effect without chunked prefill")
        logger.info(
            f"[M31 KVRG] engaged rank={self._kvrg_rank} pid={os.getpid()} mode={self._kvrg_mode} "
            f"active={int(self._kvrg_track)} maxskip={self._kvrg_max_skip} "
            f"chunked={int(self.chunking_enabled)} "
            f"page_backoff={self._ctx_page_backoff.passes if self._ctx_page_backoff else 0} "
            f"draft={int(self.draft_kv_cache_manager is not None)} counts={sig_len} "
            f"stall_bypass={self._DEADLOCK_STALL_ITERS // 2}"
        )

    def _kvrg_signature(self) -> tuple:
        """(available, evictable) page counts of every pool group at every cache level, target
        then draft pool. Both, because a finished request's pages can turn into reusable cached
        pages (evictable) rather than free ones; a rise in either ends the gate for everyone."""
        sig = self._kvrg_sig_cache
        if sig is None:
            vals = []
            for mgr in (self.kv_cache_manager, self.draft_kv_cache_manager):
                impl = getattr(mgr, "impl", None) if mgr is not None else None
                if impl is None:
                    continue
                for level in range(len(impl.cache_tier_list)):
                    for st in impl.get_storage_statistics(level):
                        vals.append(int(st.available))
                        vals.append(int(st.evictable))
            sig = self._kvrg_sig_cache = tuple(vals)
        return sig

    def _kvrg_begin_phase2(self, pending_ctx: RequestList) -> None:
        self._kvrg_sig_cache = None  # phase 1 grew the generation requests
        self._kvrg_retry_reason.clear()
        self._kvrg_shadow_ids.clear()
        if self._kvrg_fail:
            live = {r.py_request_id for r in pending_ctx}
            for rid in [rid for rid in self._kvrg_fail if rid not in live]:
                del self._kvrg_fail[rid]
        if pending_ctx:
            self._kvrg_cnt["phase2_waiting"] += 1
            self._kvrg_cnt["pending_sum"] += len(pending_ctx)

    def _kvrg_holds_cache(self, rid: int) -> bool:
        for mgr in (self.kv_cache_manager, self.draft_kv_cache_manager):
            if mgr is not None and rid in getattr(mgr, "kv_cache_map", ()):
                return True
        return False

    def _kvrg_check(
        self,
        req: LlmRequest,
        budget: "BudgetTracker",
        preempt_for_pages: Callable[[LlmRequest], bool],
    ) -> Optional[ScheduleAction]:
        """The stock outcome to replay without the prepare/resize work, or None to attempt."""
        rid = req.py_request_id
        ent = self._kvrg_fail.get(rid)
        if ent is None:
            return None
        sig_rec, chunk_rec, kind_rec, it_rec = ent
        reason = None
        if not req.is_first_context_chunk or self._kvrg_holds_cache(rid):
            reason = "state"
        elif self._stalled_schedules >= self._DEADLOCK_STALL_ITERS // 2:
            # Near a deadlock declaration every pass is a real attempt, as in stock.
            reason = "stall"
        elif self._kvrg_iter - it_rec >= self._kvrg_max_skip + (rid % self._kvrg_max_skip):
            reason = "cap"
        else:
            if chunk_rec:
                limit = budget.remaining_tokens
                cap = self._ctx_chunk_cap_this_pass
                if cap is not None:
                    limit = cap if limit is None else min(limit, cap)
                if limit is not None and limit < chunk_rec:
                    reason = "chunk"
            if reason is None:
                try:
                    sig = self._kvrg_signature()
                except Exception:  # noqa: BLE001
                    sig = None
                if (
                    sig is None
                    or len(sig) != len(sig_rec)
                    or any(a > b for a, b in zip(sig, sig_rec))
                ):
                    reason = "rise"
        if reason is not None:
            self._kvrg_cnt["retry_" + reason] += 1
            self._kvrg_retry_reason[rid] = reason
            return None
        if self._kvrg_mode != "on":
            self._kvrg_cnt["shadow_gated"] += 1
            self._kvrg_shadow_ids.add(rid)
            return None
        self._kvrg_cnt["gated"] += 1
        self._kvrg_cnt["gated_" + kind_rec] += 1
        if kind_rec == "alloc" and preempt_for_pages(req):
            # Stock reaches the out-of-pages branch and preempts the same victim; it ends the
            # pass and the next pass attempts for real.
            self._kvrg_sig_cache = None
            self._kvrg_cnt["gated_preempt"] += 1
            del self._kvrg_fail[rid]
            return ScheduleAction.STOP
        # As the stock attempt would: the pool refused it (ContextPageBackoff, MCB, diagnostics).
        self._note_page_refusal()
        return ScheduleAction.SKIP

    def _kvrg_record(self, req: LlmRequest, first_chunk: bool, action: ScheduleAction) -> None:
        rid = req.py_request_id
        self._kvrg_sig_cache = None  # the attempt may have changed the pool
        kind, self._kvrg_fail_kind = self._kvrg_fail_kind, None
        cnt = self._kvrg_cnt
        cnt["attempts"] += 1
        shadow_hit = rid in self._kvrg_shadow_ids
        reason = self._kvrg_retry_reason.pop(rid, None)
        old = self._kvrg_fail.get(rid)
        if action is ScheduleAction.SCHEDULED:
            if old is not None:
                del self._kvrg_fail[rid]
                cnt["retry_ok"] += 1
                cnt["retry_ok_" + (reason or ("shadow" if shadow_hit else "none"))] += 1
            if shadow_hit:
                cnt["shadow_miss"] += 1
            return
        if not first_chunk or kind is None:
            self._kvrg_fail.pop(rid, None)
            return
        cnt["fails"] += 1
        cnt["fail_" + kind] += 1
        if shadow_hit and old is not None:
            return  # shadow: the gate would not have attempted; keep its last real record
        try:
            sig = self._kvrg_signature()
        except Exception:  # noqa: BLE001
            self._kvrg_fail.pop(rid, None)
            return
        self._kvrg_fail[rid] = (
            sig,
            self._kvrg_fail_chunk if kind == "alloc" else 0,
            kind,
            self._kvrg_iter,
        )

    def _kvrg_maybe_log(self) -> None:
        now = time.monotonic()
        elapsed = now - self._kvrg_last_log
        first = not self._kvrg_tot and self._kvrg_cnt["gated"] + self._kvrg_cnt["shadow_gated"] > 0
        if elapsed < _KVRG_LOG_EVERY_S and not first:
            return
        self._kvrg_last_log = now
        w = self._kvrg_cnt
        self._kvrg_tot.update(w)
        t = self._kvrg_tot
        keys = (
            "phase2_waiting",
            "attempts",
            "fails",
            "fail_alloc",
            "fail_prepare",
            "gated",
            "gated_alloc",
            "gated_prepare",
            "gated_preempt",
            "shadow_gated",
            "shadow_miss",
            "retry_rise",
            "retry_chunk",
            "retry_cap",
            "retry_stall",
            "retry_state",
            "retry_ok",
        )
        pw = max(1, w["phase2_waiting"])
        logger.info(
            f"[M31 KVRG] summary rank={self._kvrg_rank} mode={self._kvrg_mode} it={self._kvrg_iter} "
            f"window_s={elapsed:.0f} pending_mean={w['pending_sum'] / pw:.2f} "
            f"tracked={len(self._kvrg_fail)} "
            + " ".join(f"{k}={w[k]}" for k in keys)
            + " | total "
            + " ".join(
                f"{k}={t[k]}"
                for k in ("attempts", "fails", "gated", "shadow_gated", "shadow_miss", "retry_ok")
            )
        )
        self._kvrg_cnt = Counter()

    def _try_preempt_for_pages(
        self,
        requests_list: RequestList,
        protected_ids: set[int],
        inflight_request_ids: set[int],
        recompute_paused: RequestList,
        preempted_ids: set[int],
    ) -> bool:
        """Release one started request's KV cache so another can allocate.

        The fallback for a pool that suspension cannot drain; see
        `KVCacheManagerV2.preempt_request`. With a cache tier below GPU,
        suspension is cheaper and keeps the pages, so that path is left alone.

        The victim leaves on `recompute_paused`, the same channel the
        generation side uses, because a re-prefill needs more teardown than the
        KV cache: the executor frees the sequence slot and
        `reset_for_recompute` rewrites the prompt. Pausing the request here
        instead would leave the slot owned by SeqSlotManager while
        `py_seq_slot` is None, which asserts on the next schedule.

        Returns True when pages became available in this iteration.
        """
        if self.kv_cache_manager.has_cache_tier_below_gpu:
            return False
        # A disaggregated generation worker received its context KV rather
        # than computing it, so it cannot replay a prefill at all.
        if not self.enable_recompute_pause:
            return False

        # Newest first, so the requests closest to completing keep their
        # pages and the pool drains instead of thrashing.
        for i in range(len(requests_list) - 1, -1, -1):
            victim = requests_list[i]
            if victim.py_request_id in protected_ids:
                continue
            if not self._is_recompute_pause_candidate(victim, inflight_request_ids):
                continue
            if not self.kv_cache_manager.is_request_active(victim.py_request_id):
                continue

            if not self._preempt_or_defer(victim, recompute_paused):
                # Parked until its connector saves retire; it may still be ahead in this pass.
                preempted_ids.add(victim.py_request_id)
                return False
            logger.debug(
                f"[V2Scheduler] Preempting request {victim.py_request_id} "
                f"(state={victim.state.name})"
            )
            preempted_ids.add(victim.py_request_id)
            return True

        return False

    # Consecutive scheduling passes that reclaimed nothing before this counts
    # as a deadlock. A stalled pass costs ~2ms, so it trips within seconds,
    # while transient one-iteration deferrals (multimodal chunk alignment,
    # PEFT budget, IndexMapper slots) clear long before.
    _DEADLOCK_STALL_ITERS = 1000

    # First chunks the PP stage agreement (pp_stage_agree.py) held out of
    # this pass after a full sweep found none admissible alone; the deadlock
    # check counts them as context candidates. Set by the first PP rank only.
    stage_held_context_candidates = 0

    # Per-stage counters of the context path (disaggregated PP server,
    # pp_ctx_diag.py), set by the executor; None counts nothing.
    ctx_diag = None

    # With the PP stage agreement (pp_stage_agree.py): set on the first
    # PP rank, which then records the ids of the context requests of each pass
    # in the order their chunks were allocated (last_context_admission_order),
    # before the batch is sorted, for the other ranks to adopt in that order.
    record_context_admission_order = False
    last_context_admission_order: list[int] | None = None

    # States in which an in-flight KV transfer still owns pages it is about to
    # release: a context-only request sending its cache after prefill, one
    # whose send landed and which the executor has yet to reap, and a
    # generation request receiving a cache.
    _TRANSFER_HOLDING_STATE_VALUES = frozenset(
        {
            LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS.value,
            LlmRequestState.DISAGG_CONTEXT_COMPLETE.value,
            LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS.value,
        }
    )

    def pages_return_pending(self, active_requests: RequestList) -> bool:
        """Whether pages held now come back without a scheduling decision.

        A KV transfer in flight, a connector load in flight or a preemption
        awaiting the connector's saves: the cases in which ``_detect_deadlock``
        does not count a pass that reclaimed nothing. The PP stage agreement
        (``pp_stage_agree.py``) uses it the same way: such a pass is not
        a stalled one.
        """
        return (
            any(self._has_pending_connector_load(r) for r in active_requests)
            or self.kv_cache_manager.has_pending_preemption()
            or any(
                req.state_value in self._TRANSFER_HOLDING_STATE_VALUES for req in active_requests
            )
            or (
                self._async_transfer_manager is not None
                and self._async_transfer_manager.has_any_inflight_requests()
            )
        )

    def _detect_deadlock(
        self,
        active_requests: RequestList,
        inflight_request_ids: set[int],
        pending_ctx: RequestList,
        preempted_ids: set[int],
        made_progress: bool,
    ) -> None:
        """Fail loudly when no request can be scheduled or reclaimed.

        Unchecked, the executor spins at full speed while scheduling nothing,
        which looks healthy to the hang detector and to `/health`. Context
        candidates count alongside generation ones because a disaggregated
        prefill server has no generation requests at all.
        """
        if made_progress:
            if self._stalled_schedules:
                logger.debug(
                    f"[V2Scheduler] Stall cleared after {self._stalled_schedules} pass(es); "
                    "scheduling resumed."
                )
            self._stalled_schedules = 0
            return

        num_gen_candidates = sum(
            1
            for r in active_requests
            if r.is_generation_in_progress_state
            and not r.is_generation_to_complete_state
            and r.request_id not in inflight_request_ids
            and not self._has_pending_connector_load(r)
        )
        num_ctx_candidates = (
            sum(
                1
                for r in pending_ctx
                if r.py_request_id not in preempted_ids and r.request_id not in inflight_request_ids
            )
            + self.stage_held_context_candidates
        )
        if num_gen_candidates == 0 and num_ctx_candidates == 0:
            # Legitimately idle: nothing to schedule.
            if self._stalled_schedules:
                logger.debug(
                    f"[V2Scheduler] Stall cleared after {self._stalled_schedules} pass(es); "
                    "no candidates remain."
                )
            self._stalled_schedules = 0
            return

        # A connector load in flight releases its pages when it lands, so a
        # pass that reclaims nothing while one is outstanding is not a stall.
        # A preemption awaiting the connector's saves is the same case from
        # the other direction: those pages are already given up, but the
        # victim keeps its state until they land, so nothing above sees them.
        if (
            any(self._has_pending_connector_load(r) for r in active_requests)
            or self.kv_cache_manager.has_pending_preemption()
        ):
            self._stalled_schedules = 0
            return

        # Waiting on a transfer is not a deadlock: the pages come back when it
        # lands. None of those states are schedulable, so a context server
        # whose pool is full of pending sends shows no progress here at all. A
        # send that never lands is the transfer layer's timeout to report.
        #
        # The active_requests scan covers senders still on the list and the
        # generation-side receiver. The transfer manager covers finished
        # senders that have already left active_requests (see
        # set_async_transfer_manager).
        transfer_holding = any(
            req.state_value in self._TRANSFER_HOLDING_STATE_VALUES for req in active_requests
        ) or (
            self._async_transfer_manager is not None
            and self._async_transfer_manager.has_any_inflight_requests()
        )
        if transfer_holding:
            if self._stalled_schedules:
                logger.debug(
                    f"[V2Scheduler] {num_gen_candidates} generation and "
                    f"{num_ctx_candidates} context request(s) cannot allocate, but KV "
                    "transfers in flight will release pages; stall cleared."
                )
            self._stalled_schedules = 0
            return

        self._stalled_schedules += 1
        if self._stalled_schedules < self._DEADLOCK_STALL_ITERS:
            # Warn as the stall builds so the raise is not a surprise. A quarter
            # of the threshold keeps this to a handful of lines beforehand.
            if self._stalled_schedules == 1:
                logger.debug(
                    "[V2Scheduler] Scheduling stall started: "
                    f"{self._summarize_stall(active_requests, pending_ctx, inflight_request_ids, preempted_ids)}"
                )
            elif self._stalled_schedules % max(1, self._DEADLOCK_STALL_ITERS // 4) == 0:
                logger.warning(
                    f"[V2Scheduler] Stalled {self._stalled_schedules}/"
                    f"{self._DEADLOCK_STALL_ITERS} consecutive passes: "
                    f"{self._summarize_stall(active_requests, pending_ctx, inflight_request_ids, preempted_ids)}"
                )
            return

        # A connector rejects every tier below GPU at bring-up
        # (`PyExecutor._reject_non_gpu_cache_tiers`), so offering host_cache_size
        # there is advice the user cannot act on.
        if getattr(self.kv_cache_manager, "kv_connector_manager", None) is not None:
            remedy = (
                "A KV connector is attached, which requires a GPU-only cache, "
                "so no secondary tier can be configured. Increase "
                "kv_cache_config.max_tokens or "
                "kv_cache_config.free_gpu_memory_fraction, or lower "
                "max_num_tokens to hand memory back to the KV pool."
            )
        else:
            remedy = (
                "Configure kv_cache_config.host_cache_size, increase "
                "kv_cache_config.max_tokens, or lower max_batch_size."
            )
        # Logged before the raise so the diagnostic survives even if the
        # exception is caught or truncated upstream.
        logger.warning(
            f"[V2Scheduler] Declaring deadlock after {self._stalled_schedules} passes: "
            f"{self._summarize_stall(active_requests, pending_ctx, inflight_request_ids, preempted_ids)} "
            f"{remedy}"
        )
        raise RuntimeError(
            f"V2 scheduler deadlock: {num_gen_candidates} generation and "
            f"{num_ctx_candidates} context request(s) active but none could "
            f"be scheduled, suspended or preempted in "
            f"{self._stalled_schedules} consecutive attempts. The KV cache "
            f"pool is likely exhausted. {remedy}"
        )

    def _summarize_stall(
        self,
        active_requests: RequestList,
        pending_ctx: RequestList,
        inflight_request_ids: set[int],
        preempted_ids: set[int],
    ) -> str:
        """One-line breakdown of a stalled pass for the deadlock logs.

        Re-derives the blocked candidates so the per-pass detector stays
        cheap, this running only on the rare logging branches.
        """
        gen = [
            r
            for r in active_requests
            if r.is_generation_in_progress_state
            and not r.is_generation_to_complete_state
            and r.request_id not in inflight_request_ids
        ]
        ctx = [
            r
            for r in pending_ctx
            if r.py_request_id not in preempted_ids and r.request_id not in inflight_request_ids
        ]
        states = Counter(LlmRequestState(r.state_value).name for r in gen + ctx)
        sample_ids = [r.py_request_id for r in (gen + ctx)[:5]]
        has_connector = getattr(self.kv_cache_manager, "kv_connector_manager", None) is not None
        transfers_in_flight = (
            self._async_transfer_manager is not None
            and self._async_transfer_manager.has_any_inflight_requests()
        )
        return (
            f"{len(gen)} generation and {len(ctx)} context request(s) blocked; "
            f"states={dict(states)}; sample_ids={sample_ids}; "
            f"kv_connector={has_connector}; "
            f"cache_tier_below_gpu={self.kv_cache_manager.has_cache_tier_below_gpu}; "
            f"transfers_in_flight={transfers_in_flight}"
        )

    def _free_kv_caches(self, req: LlmRequest) -> None:
        self.kv_cache_manager.free_resources(req)
        if self.draft_kv_cache_manager is not None:
            self.draft_kv_cache_manager.free_resources(req)

    def _has_pending_connector_load(self, req: LlmRequest) -> bool:
        connector = self.kv_cache_manager.kv_connector_manager
        return connector is not None and connector.has_pending_load(req)

    def _is_evictable(self, req: LlmRequest, inflight_request_ids: set[int]) -> bool:
        """A started request whose KV cache is still active on GPU.

        Already-suspended requests are not useful eviction victims
        because suspending them again is a no-op that frees no pages.
        """
        if req.request_id in inflight_request_ids:
            return False
        if not self._is_started_request(req):
            return False
        if self._has_pending_connector_load(req):
            return False
        return self.kv_cache_manager.is_request_active(req.py_request_id)

    def _is_recompute_pause_candidate(
        self, req: LlmRequest, inflight_request_ids: set[int]
    ) -> bool:
        if req.request_id in inflight_request_ids:
            return False
        if self._has_pending_connector_load(req):
            return False
        # is_generation_in_progress_state also includes GENERATION_TO_COMPLETE,
        # which is outside the schedulable range and may still be finalizing.
        if req.state_value == self._gen_to_complete_state_value:
            return False
        # Completed multimodal prefill deliberately releases the inputs and
        # embedding needed for replay, leaving an empty or MRoPE-only dict as
        # the durable marker. Partial-context requests still retain replay data.
        if req.is_generation_in_progress_state and req.py_multimodal_data is not None:
            return False
        return self._is_started_request(req)

    def _preempt_or_defer(self, req: LlmRequest, recompute_paused: RequestList) -> bool:
        """Give up *req*'s pages for another request, if they are free to give.

        Every destructive release goes through here, because a page a connector
        save is still reading cannot be freed: a later request would allocate it
        and overwrite the bytes mid-transfer, and the store would publish one
        request's KV under another's hash. `KVCacheManagerV2.preempt_request`
        answers that question and parks the victim until the executor completes
        the release; see `PyExecutor._resume_preempted_request`.

        On success *req* lands on `recompute_paused`, the channel a re-prefill
        needs: the executor frees the sequence slot and `reset_for_recompute`
        rewrites the prompt. False means the pages are unavailable this
        iteration, and the caller stops looking rather than taking a second
        victim, so one drains at a time and the next pass finds those pages
        instead of a second request having given up its cache for nothing.
        """
        if not self.kv_cache_manager.preempt_request(req):
            logger.debug(
                f"[V2Scheduler] Preemption of request {req.py_request_id} "
                "deferred until its connector saves retire"
            )
            return False
        if self.ctx_diag is not None and req.is_context_init_state:
            self.ctx_diag.context_preempted(not req.is_first_context_chunk)
        self._clear_request_runtime_state(req)
        if self.draft_kv_cache_manager is not None:
            self.draft_kv_cache_manager.free_resources(req)
        recompute_paused.append(req)
        return True

    def _try_evict_for_gen(
        self, req, requests_list, req_it, req_it_end, evicted, inflight_request_ids
    ):
        """Evict started requests from active_requests tail to make room.

        Search backwards from req_it_end
        for evictable requests (started AND KV cache active on GPU),
        suspend them to free pages, then retry allocation.

        Victims are always at indices >= req_it (not yet processed by the
        main loop), so they are never in scheduled_ctx/scheduled_gen and
        no token budget reclaim is needed.

        Returns (new_req_it_end, success) tuple. new_req_it_end is always
        updated to reflect evicted victims (even on failure) so the caller
        can skip already-evicted requests.
        """
        while req_it_end > req_it:
            victim_idx = None
            for i in range(req_it_end - 1, req_it, -1):
                if self._is_evictable(requests_list[i], inflight_request_ids):
                    victim_idx = i
                    break

            if victim_idx is None:
                break

            victim = requests_list[victim_idx]
            logger.debug(
                f"[V2Scheduler] Evicting request {victim.py_request_id} "
                f"(state={victim.state.name}) to free pages for request {req.py_request_id}"
            )
            self._suspend_request(victim, evicted=True)
            evicted.append(victim)
            req_it_end = victim_idx

            if self._try_allocate_generation(req):
                return req_it_end, True

        return req_it_end, False

    def _try_recompute_pause_for_gen(
        self,
        req: LlmRequest,
        requests_list: RequestList,
        req_it: int,
        req_it_end: int,
        recompute_pause_state: _RecomputePauseState,
        evicted: RequestList,
        recompute_paused: RequestList,
        inflight_request_ids: set[int],
    ) -> tuple[int, bool]:
        """Use destructive recompute pause when ordinary suspend is insufficient.

        The recompute frontier is independent from the ordinary-eviction frontier.
        This keeps previously-suspended started requests visible even when ordinary
        eviction skips over them and shrinks its frontier to an earlier victim.
        Recompute pause does not shrink the ordinary scheduling frontier; exact
        victim indices prevent destructively-freed requests from being revisited.
        """
        if not self.enable_recompute_pause:
            return req_it_end, False

        while True:
            victim_idx = None
            for i in range(recompute_pause_state.frontier - 1, req_it, -1):
                if i in recompute_pause_state.victim_indices:
                    continue
                candidate = requests_list[i]
                was_evicted = any(evicted_req is candidate for evicted_req in evicted)
                if (
                    self.kv_cache_manager.can_evict or not was_evicted
                ) and self._is_recompute_pause_candidate(candidate, inflight_request_ids):
                    victim_idx = i
                    break

            if victim_idx is None and self.kv_cache_manager.can_evict:
                victim = next(
                    (
                        candidate
                        for candidate in evicted
                        if self._is_recompute_pause_candidate(candidate, inflight_request_ids)
                    ),
                    None,
                )
                if victim is None:
                    break
                victim_idx = next(
                    i for i, candidate in enumerate(requests_list) if candidate is victim
                )
            elif victim_idx is not None:
                victim = requests_list[victim_idx]
            else:
                break

            evicted_victim_pos = next(
                (i for i, candidate in enumerate(evicted) if candidate is victim), None
            )
            if evicted_victim_pos is not None:
                evicted.pop(evicted_victim_pos)
            logger.debug(
                f"[V2Scheduler] Recompute-pausing request {victim.py_request_id} "
                f"to free pages for request {req.py_request_id}"
            )
            if not self._preempt_or_defer(victim, recompute_paused):
                # Off `evicted` above and onto no list here: a parked victim
                # keeps its pages, and the `pause` an evicted request gets
                # would overwrite the state that holds it there.
                return req_it_end, False
            recompute_pause_state.victim_indices.add(victim_idx)
            recompute_pause_state.frontier = min(recompute_pause_state.frontier, victim_idx)

            # Retry immediately: full teardown can make the allocation fit even
            # for an already-suspended victim. If it still fails, use any
            # secondary-tier capacity just released to ordinary-suspend another
            # active victim.
            success = self._try_allocate_generation(req)
            if not success and self.kv_cache_manager.can_evict:
                req_it_end, success = self._try_evict_for_gen(
                    req, requests_list, req_it, req_it_end, evicted, inflight_request_ids
                )

            if success:
                return req_it_end, True

        return req_it_end, False

    # ---- Sorting ----

    @staticmethod
    def _lora_key(req: LlmRequest):
        return _get_lora_task_id(req)

    def _sort_requests(self, context_requests, generation_requests, has_chunks):
        """Sort by LoRA task ID. Non-last chunks before last chunks."""
        if has_chunks:
            not_last = [r for r in context_requests if not r.is_last_context_chunk]
            last = [r for r in context_requests if r.is_last_context_chunk]
            not_last.sort(key=self._lora_key)
            last.sort(key=self._lora_key)
            context_requests.clear()
            context_requests.extend(not_last)
            context_requests.extend(last)
        else:
            context_requests.sort(key=self._lora_key)
        generation_requests.sort(key=self._lora_key)

    # ---- can_schedule (PP dry-run) ----

    def can_schedule(self, requests: RequestList) -> bool:
        """Conservative heuristic for PP retry loop. Does NOT allocate.

        TODO: V2's try-and-see model lacks a free-blocks query API.
        Implementing this requires exposing storage statistics from the
        V2 runtime (e.g., free GPU slots per pool group). For now,
        always returns True — PP is not yet supported (asserted in
        KVCacheManagerV2 constructor via kv_connector_manager=None).
        """
        return True
