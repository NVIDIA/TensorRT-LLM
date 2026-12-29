# SPDX-FileCopyrightText: Copyright (c) 2022-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
from collections import Counter, deque
from typing import TYPE_CHECKING, Callable, Optional

from tensorrt_llm._utils import env_switch
from tensorrt_llm.llmapi.llm_args import (
    CapacitySchedulerPolicy,
    ContextChunkCapConfig,
    ContextChunkingPolicy,
    ContextSchedulingPolicy,
    KvCacheConnectorAdmissionConfig,
)
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import RemoteMemError

from ...disaggregation import diagnostics as disagg_diagnostics
from ..llm_request import (
    LlmRequest,
    LlmRequestState,
    get_draft_token_length,
    rewind_context_after_cache_drop,
)
from . import ctx_decoder_batch
from .context_demote_records import ConversationPromptRecords
from .prefix_wait_planner import PrefixWaitPlanner
from .scheduler import (
    RemoteTailPhase,
    RequestList,
    RequestScheduler,
    SchedulerOutput,
    _get_forced_context_chunk_size,
    _get_lora_task_id,
    _is_forced_context_chunk_boundary,
    drop_decoder_context_requests_waiting_for_encoder_output,
    request_lifetime,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.modules.fla.inforward_snapshot import InforwardSnapshotHost

    from ...disaggregation.orchestration.admission import DisaggTransferAdmissionGate
    from ..kv_cache.kv_cache_manager_v2 import _ContextPreflightSpec
    from ..runtime_hooks import ContextChunkCostPass, ContextChunkCostPolicy

# Prefetch candidate selection (scheduler_config.context_prefetch_hold): engaged passes between
# two log lines.
_PREFETCH_HOLD_LOG_EVERY = 200

# ---- Out-of-pages context retry gate ----
# With the KV pool full, every pass re-runs the reuse probe and claim (prepare_context) and the
# resize of each waiting first-chunk context request, and each attempt fails again. The gate
# remembers such a failure together with the pools' page counts (available and evictable, every
# pool group, every cache level, target and draft pools) and replays the outcome without the
# prepare/resize work until a count rises, a smaller allocation becomes possible, or
# MAX_SKIP + (request id mod MAX_SKIP) passes have gone by. A
# replayed out-of-pages failure still calls preempt_for_pages exactly as an attempt does, so
# preemption sees the same calls and picks the same victims; when a decoder-hold window could
# defer the attempt instead, it attempts for real. The
# gate stands aside once the deadlock detector has counted half its threshold, so it never
# pushes a pass to a deadlock declaration. Scheduling only; the decisions use state identical on every TP rank.
# Off by default; on by model opt-in (RuntimeHooks.ctx_oop_retry_gate);
# TRTLLM_CTX_OOP_RETRY_GATE=1 / 0 turns it on / off either way.
_OOP_GATE_MAX_SKIP = 16


class ScheduleAction(enum.Enum):
    """Result of a per-request scheduling attempt."""

    SCHEDULED = "scheduled"  # success — payload contains tokens etc.
    SKIP = "skip"  # skip this request, continue the loop
    STOP = "stop"  # stop the scheduling loop
    INSUFFICIENT_TOKENS = "insufficient_tokens"  # receive-only admissions can still run
    KV_BLOCKED = "kv_blocked"  # try existing requests, but do not admit new transfers
    DEFER = "defer"  # retry in arrival order among the demoted prefills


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

    # Both passes of an exclusive replay share only actual KV refusals.
    kv_refusals: RequestList | None = None
    peft_waiting: bool = False
    # Immediate and deferred receives spend the same regular seats in a pass.
    regular_attempts: int | None = None
    prefetch_closed: bool = False
    # Independent receivers can check local headroom. Lockstep workers
    # use the same logical capacity before selecting the forward batch.
    receiver_active: bool | None = None
    local_prefills: RequestList | None = None
    competing_prompts: RequestList | None = None
    shared_send_tokens: int | None = 0

    def __init__(
        self,
        max_num_tokens: Optional[int],
        max_num_requests: int,
        peft_cache_manager=None,
        ctx_cost_pass: Optional["ContextChunkCostPass"] = None,
    ):
        self.max_num_tokens = max_num_tokens
        self.max_num_requests = max_num_requests
        self.num_tokens = 0
        self.num_requests = 0
        self.ctx_cost_pass = ctx_cost_pass
        # Charged context chunks committed under ctx_cost_pass in this pass.
        self.ctx_cost_committed = 0
        # Requests admitted with a 0-token charge because the KV connector will
        # park them for an asynchronous load; they still count in num_requests.
        self.num_uncharged_parks = 0
        self.gen_admission_blocked = False
        self.demotion: _ContextDemotionPass | None = None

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

    def commit_generation_prefix(self, num_tokens: int, num_requests: int) -> None:
        """Charge a batch of single-beam generation requests without PEFT."""
        self.num_tokens += num_tokens
        self.num_requests += num_requests

    def hold(self, num_tokens: int, num_requests: int) -> None:
        """Set tokens and request slots aside for requests scheduled later in the iteration."""
        self.num_tokens += num_tokens
        self.num_requests += num_requests
        if self.ctx_cost_pass is not None:
            self.ctx_cost_pass.hold(num_tokens)

    def release(self, num_tokens: int, num_requests: int) -> None:
        """Return what ``hold`` set aside."""
        self.num_tokens -= num_tokens
        self.num_requests -= num_requests
        if self.ctx_cost_pass is not None:
            self.ctx_cost_pass.release(num_tokens)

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


def _uncached_remainder(remaining: int, position: int, reusable: int) -> int:
    """Discount only the reusable tokens after the current prompt position."""
    return remaining - min(max(reusable - position, 0), remaining)


def _env_switch(name: str, default: bool) -> bool:
    """An on/off knob: ``name`` set on or off (``env_switch``) decides, else ``default`` (a model's
    opt-in, for example)."""
    value = env_switch(name)
    return default if value is None else value


class _StoreLeaseTouch:
    """Keeps the stored prefix of queued first-chunk context requests leased.

    A store such as Mooncake grants a key a read lease when a lookup finds it,
    and once the pool is full it evicts unleased keys first. A first-chunk
    request waiting behind long prefills can outlive the lease its ranking
    probe granted, and then loses its own prefix and recomputes it. Every
    pass, each waiting request whose last probe is ``interval_s`` old is probed
    again through the connector's side-effect-free probe, at most
    ``max_per_pass`` of them, oldest first; a request never probed is first due
    after ``first_s``. The answers are dropped: ranking, admission and
    allocation stay as they are, only lookups are added.

    It only works when the connector's probe renews leases
    (``KvCacheConnectorScheduler.probe_num_matched_tokens``); with the base
    probe it is inert. ``interval_s`` should stay below the store's lease TTL.

    Attention DP only: without it the probe is a leader broadcast, and
    wall-clock due times could differ across ranks.
    On where the model opts in (RuntimeHooks.store_lease_touch);
    TLLM_STORE_LEASE_TOUCH=1 / 0 turns it on / off either way.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.interval_s = 20.0
        self.first_s = 1.0
        self.max_per_pass = 8
        self.clock = clock
        # Clock time of each waiting first-chunk request's last probe.
        self.last: dict[int, float] = {}

    @staticmethod
    def engages(connector) -> bool:
        """Whether *connector* can be touched: it loads, and runs under attention DP."""
        return (
            connector is not None
            and connector.capacity_only is not True
            and connector.enable_attention_dp is True
        )

    def note_probe(self, request_id: int) -> None:
        """A ranking probe just looked this request up, so its leases are fresh."""
        self.last[request_id] = self.clock()


def _in_other_locality_domain(victim, locality_domain_id) -> bool:
    # Pages are allocated per locality domain, so a victim in another
    # domain frees nothing for this request.
    victim_domain = getattr(victim, "py_locality_domain_id", None)
    return (
        isinstance(locality_domain_id, int)
        and isinstance(victim_domain, int)
        and victim_domain != locality_domain_id
    )


class _ContextDemotionPass:
    """Keep competing long first chunks from stranding a partly computed prompt."""

    def __init__(self, replay_tokens: Callable[[LlmRequest], int | None]) -> None:
        self.replay_tokens = replay_tokens
        self.holders: dict[int, LlmRequest] = {}
        self.unverified_short: set[int] = set()
        self.busy: Counter[int | None] = Counter()
        self.starters: set[int] = set()
        self.priority: set[int] = set()
        self.draining: set[int | None] = set()
        self.reservations: dict[int | None, int | None] = {}
        self.promoted: RequestList = []
        self.alternates: dict[int | None, LlmRequest] = {}
        self.checked_headroom = False
        self.shared_starter: int | None = None

    @staticmethod
    def domain(req: LlmRequest) -> int | None:
        domain = getattr(req, "py_locality_domain_id", None)
        return domain if isinstance(domain, int) else None

    def order_fcfs(self, pending: RequestList) -> RequestList:
        """Move a continuation only as far as the first waiter in its own domain."""
        if not self.priority or not self.holders:
            return pending
        waiters: dict[int | None, int] = {}
        before: dict[int, RequestList] = {}
        remaining = []
        for req in pending:
            rid = req.py_request_id
            if rid in self.priority:
                waiters.setdefault(self.domain(req), rid)
            if rid in self.holders and (waiter := waiters.get(self.domain(req))) is not None:
                before.setdefault(waiter, []).append(req)
            else:
                remaining.append(req)
        if not before:
            return pending
        ordered = []
        for req in remaining:
            ordered.extend(before.get(req.py_request_id, ()))
            ordered.append(req)
        return ordered

    def order_aged(
        self, pending: RequestList, starved: RequestList
    ) -> tuple[RequestList, RequestList]:
        """Give a blocked starter's turn to the continuations that can release its pages."""
        if not self.holders or not (starved or self.promoted):
            return pending, starved

        # Only new starters depend on other requests. Keep the shares
        # of runnable continuations and waiters in independent domains.
        by_domain: dict[int | None, RequestList] = {}
        for holder in self.holders.values():
            by_domain.setdefault(self.domain(holder), []).append(holder)
        front = []
        waiters = {req.py_request_id: req for req in (*starved, *self.promoted)}
        for req in waiters.values():
            rid = req.py_request_id
            if rid in self.holders:
                continue
            domain = self.domain(req)
            group = by_domain.get(domain)
            if group is None:
                continue
            self.draining.add(domain)
            self.priority.add(rid)
            if group:
                front.extend(sorted(group, key=lambda r: r.context_remaining_length))
                group.clear()
            front.append(req)
        if not front:
            return pending, starved

        moved = {req.py_request_id for req in front}
        if any(req.py_request_id not in moved for req in starved):
            # Other domains also have reservations. Preserve their order and
            # transfer only funded turns once the token shares are known.
            return pending, starved
        front.extend(req for req in pending if req.py_request_id not in moved)
        return front, []

    def can_finish(self, req: LlmRequest, tokens: int | None, limit: int | None) -> bool:
        """A final chunk needs no loan from another holder in its domain."""
        remaining = req.context_remaining_length
        return (
            req.py_request_id not in self.starters
            and (limit is None or remaining <= limit)
            and (
                tokens is None
                or remaining + get_draft_token_length(req) + (self.replay_tokens(req) or 0)
                <= tokens
            )
        )

    def transfer_turns(
        self,
        pending: RequestList,
        starved: RequestList,
        shares: list[int],
        fill_budget: BudgetTracker,
        limit: int | None,
        chunk_unit: int,
        pregrown_tokens: Callable[[LlmRequest], int],
    ) -> None:
        """Let a prerequisite use its waiter's seat, preserving independent shares."""
        by_domain: dict[int | None, deque[tuple[RequestList, int]]] = {}
        for queue in (starved, pending):
            for i, req in enumerate(queue):
                if req.py_request_id in self.holders and not pregrown_tokens(req):
                    by_domain.setdefault(self.domain(req), deque()).append((queue, i))
        for index, share in enumerate(shares):
            req = starved[index]
            if not share or req.py_request_id in self.holders or pregrown_tokens(req):
                continue
            group = by_domain.get(self.domain(req))
            if not group or self.can_finish(req, share, limit):
                continue
            for _ in range(len(group)):
                queue, pos = group.popleft()
                if queue is starved and pos <= index:
                    continue
                holder = queue[pos]
                # Let the first ordinary turn finish the holder without
                # spending the waiter's reservation or moving it ahead.
                if (
                    queue is pending
                    and pos == 0
                    and not fill_budget.requests_full
                    and self.can_finish(holder, fill_budget.remaining_tokens, limit)
                ):
                    break
                remaining = holder.context_remaining_length
                replay = self.replay_tokens(holder) or 0
                charge = replay + (
                    chunk_unit
                    if remaining + replay > share
                    else remaining + get_draft_token_length(holder)
                )
                if charge > share:
                    # A later, larger share may still fund this holder.
                    group.append((queue, pos))
                    continue
                # A funded holder may need its entire reservation for an
                # indivisible chunk. Move the larger share with it.
                if queue is starved and shares[pos] > share:
                    shares[index], shares[pos] = shares[pos], share
                starved[index], queue[pos] = holder, req
                break

    def reserve(self, req: LlmRequest, producer: int | None) -> None:
        """Allow only a producer shared by every funded waiter in the domain."""
        domain = self.domain(req)
        if self.reservations.setdefault(domain, producer) != producer:
            self.reservations[domain] = None

    def waits(self, req: LlmRequest) -> bool:
        return req.py_request_id in self.starters and self.busy[self.domain(req)] > 0

    def admitted(self, req: LlmRequest, chunked: bool) -> None:
        # A final chunk already has its pages. Its unused budget can start
        # another prefill, unless a different holder still needs to grow.
        rid = req.py_request_id
        if chunked and rid not in self.holders:
            # Even a short request can leave a continuation after a chunk cap.
            domain = self.domain(req)
            self.busy[domain] += 1
            self.holders[rid] = req
        elif not chunked and rid in self.holders:
            self.busy[self.domain(self.holders.pop(rid))] -= 1


class KVCacheV2Scheduler(RequestScheduler):
    """Interleaved scheduler for KV Cache Manager V2.

    Merges capacity checking (KV cache allocation via resize()) and token budget
    assignment into one unified loop.
    """

    # The RemoteMemError a resume raised because the request's KV pages were on a remote cache level that failed: set
    # by _try_allocate_generation and by the context and disagg generation-init admissions, consumed by
    # _on_lost_kv_cache.
    _lost_kv_error: Optional[RemoteMemError] = None
    # Active state of the target cache before the last refused generation admission.
    # Separates genuine self-eviction from rollback of a temporary resume.
    _failed_gen_was_active: bool = True
    # (request, error message) of requests to fail alone: those that lost KV pages and cannot recompute them, and
    # under GUARANTEED_NO_EVICT those that can never fit; take_lost_kv_requests.
    _lost_kv_requests: tuple = ()
    # Whether the scheduler runs GUARANTEED_NO_EVICT; see __init__.
    _guarantees_completion: bool = False
    # Managers whose remote cache level failing stops this rank (recover_lost_kv_per_rank=False); empty otherwise.
    _lockstep_remote_managers: tuple = ()
    _schedule_generation_prefix: Callable | None = None

    _block_aligned_context_chunks = False
    _ctx_decoder_held = False
    # A positive forward limit enables overlap prefetch.
    _prefetch_batch_size = 0
    _gen_init_pause_after_release = False
    _gen_release_pending = False
    _gen_init_paused = False
    _reclaimed_pages = False
    # scheduler_config.context_prefetch_hold / context_demote_no_walk (see __init__).
    _prefetch_hold = False
    _ctx_prompt_records: Optional[ConversationPromptRecords] = None
    # Holds since take_decision_counters (see RequestScheduler.take_decision_counters).
    _num_gen_init_cap_holds = 0
    _num_gen_init_transfer_budget_holds = 0
    _num_ctx_decoder_hold_passes = 0
    _num_ctx_decoder_held_requests = 0
    _gpu_resume_pressure: bool = False
    _phase2_gpu_can_resume: Optional[bool] = None
    _ctx_prepare_failed: bool = False
    # Out-of-pages retry gate defaults (set per instance by _oop_gate_init); an instance built
    # without __init__ attempts every pass.
    _oop_gate_track = False
    _oop_gate_enabled = False
    _oop_gate_iter = 0
    _adp_prefill_hold = False
    _adp_prefill_cap: Optional[int] = None
    _adp_cap_held_tokens = 0
    _ctx_srpt_hold_start_s: Optional[float] = None
    # Admission-time connector queries are off unless __init__ turns them on;
    # declared on the class so an instance built without __init__ schedules without
    # admission queries and reports no uncharged request.
    _connector_admission_query: bool = False
    _admission_pass_active: bool = False
    _uncharged_park_ids: frozenset[int] = frozenset()
    _ctx_chunk_cost_policy: Optional["ContextChunkCostPolicy"] = None
    _gen_paused_ids: frozenset[int] = frozenset()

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
        context_scheduling_policy: ContextSchedulingPolicy = ContextSchedulingPolicy.FCFS,
        context_starvation_iterations: Optional[int] = None,
        recover_lost_kv_per_rank: bool = True,
        max_gen_init_admissions_per_pass: Optional[int] = None,
        context_demote_uncached_tokens: Optional[int] = None,
        context_demote_max_iters: Optional[int] = None,
        exact_context_demotion: bool = False,
        context_chunk_cost_policy: Optional["ContextChunkCostPolicy"] = None,
        gen_handoff_seat: bool = False,
        gen_init_pause_after_release: bool = False,
        context_prefetch_hold: bool = False,
        context_demote_no_walk: bool = False,
        enable_context_only_preemption: Optional[bool] = None,
        preempt_least_prefill_progress: Optional[bool] = None,
        store_lease_touch: Optional[bool] = None,
        srpt_aging: Optional[bool] = None,
        ctx_oop_retry_gate: Optional[bool] = None,
        context_chunk_cap: Optional[ContextChunkCapConfig] = None,
        context_demotion_probe: bool = False,
        native_generation_admission: bool = False,
        connector_admission: Optional[KvCacheConnectorAdmissionConfig] = None,
        block_aligned_context_chunks: bool = False,
        lend_prefix_wait_budget: bool = False,
    ) -> None:
        """Build the scheduler.

        Args:
            max_batch_size: Maximum number of requests per batch.
            max_num_tokens: Token budget per iteration, or None for unlimited.
            kv_cache_manager: The KVCacheManagerV2 that allocates inline.
            scheduler_policy: MAX_UTILIZATION, or GUARANTEED_NO_EVICT when the
                manager reserves completion capacity; MAX_UTILIZATION runs
                otherwise. Other policies fall back to MAX_UTILIZATION with a
                warning.
            ctx_chunk_config: `(policy, chunk_unit_size)` to chunk context
                requests, or None.
            peft_cache_manager: PEFT cache manager, if any.
            scheduler_capacity: Request capacity; defaults to max_batch_size.
            no_schedule_until_state: First schedulable request state.
            no_schedule_after_state: First request state past the schedulable range.
            draft_kv_cache_manager: KVCacheManagerV2 for the draft layers, if any.
            cross_kv_cache_manager: KVCacheManagerV2 for cross attention, if any.
            enable_prefix_aware_scheduling: Defer requests behind a contributor
                of the same uncached block.
            enable_recompute_pause: Allow preempting a started request to free pages.
            context_scheduling_policy: Order of context requests: FCFS, or the
                fewest uncached prompt tokens first.
            context_starvation_iterations: With shortest-uncached-first, chunked
                context and a max_num_tokens budget, a context request pending
                for more than this many iterations takes up to a quarter of the
                budget ahead of that order, oldest first. None disables it.
            recover_lost_kv_per_rank: False is for ranks that schedule in lock step (TP without attention DP, CP,
                PP): a failed remote cache level then raises RemoteMemError out of `schedule_request` instead of
                re-matching, recomputing or failing the affected requests on this rank alone, which would
                desynchronize the group.
            max_gen_init_admissions_per_pass: Cap on disagg generation-init admissions per pass, or None.
            context_demote_uncached_tokens: With context chunking, schedule a
                request whose estimate exceeds this many uncached tokens after
                the other context requests. None reads
                TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS; 0 turns it off.
            context_demote_max_iters: Iterations the scheduler can demote one
                request before it keeps its arrival order. None reads
                TLLM_V2_CTX_DEMOTE_MAX_ITERS; 0 sets no limit.
            exact_context_demotion: Check a demotion estimate once against the
                prefix cache. Acts only when context_demote_uncached_tokens > 0.
            context_chunk_cost_policy: Optional per-iteration context chunk cost
                policy (``ContextChunkCostPolicy``). Active only when context
                chunking is enabled; None disables it.
            gen_handoff_seat: Reserve one receive-only slot on generation workers.
            gen_init_pause_after_release: Skip one generation admission pass after a release.
            context_prefetch_hold: Select waiting prompts likely to run on the next pass.
            context_demote_no_walk: Estimate short continuations from prior conversation prompts.
            enable_context_only_preemption: With recompute pause off and no
                pipeline parallelism, let a context-only request be a
                preemption victim. TLLM_V2_CTX_ONLY_PREEMPTION overrides it.
            preempt_least_prefill_progress: Preempt the request with the least
                prefill progress, not the newest.
                TLLM_V2_CTX_PREEMPT_LEAST_PROGRESS overrides it.
            store_lease_touch: Renew the store leases of waiting first chunks.
                TLLM_STORE_LEASE_TOUCH overrides it.
            srpt_aging: With shortest-uncached-first, age a context request
                after it waits 600 passes, or 120 s where each rank schedules
                its own requests. TLLM_CTX_SRPT_MAX_WAIT_PASSES overrides the
                pass bound, and 0 turns aging off.
            ctx_oop_retry_gate: Replay an out-of-pages context failure without
                the prepare and resize work until a page count rises.
                TRTLLM_CTX_OOP_RETRY_GATE overrides it.
            context_chunk_cap: `scheduler_config.context_chunk_cap`, or None.
                With context chunking, it caps each context request's chunk
                while enough context requests wait.
            context_demotion_probe: Probe the prefix cache for a request
                without a router estimate. Acts only when
                context_demote_uncached_tokens > 0.
            native_generation_admission: Admit a prefix of single-beam
                generation requests within the token and request budgets in
                native code. Requires the `gen_host` binding, single-beam
                requests and no PEFT; otherwise the scheduler uses Python.
                TLLM_V2_GEN_HOST_CPP overrides it.
            connector_admission: `kv_connector_config.admission_query`, or None
                to turn admission-time connector queries off. With it, the
                scheduler asks an admission-capable KV connector for a first
                chunk's prefix during admission and books the pages a shifting
                offer needs. Its `max_uncharged_parks` sets how many parking
                first chunks per pass the scheduler admits with a 0-token
                charge. Needs context chunking.
            block_aligned_context_chunks: Allow a partial chunk to end on a KV block
                boundary while keeping the minimum scheduling budget of one chunk unit.
            lend_prefix_wait_budget: Let other requests use the slot and tokens reserved
                for a starved request that must wait for a prefix throughout this pass.
        """
        self.remote_tail_phase: RemoteTailPhase | None = None
        self._remote_tail_context_ids: frozenset[int] = frozenset()
        self._remote_tail_generation_ids: frozenset[int] = frozenset()
        self.max_num_tokens = max_num_tokens
        self._stalled_schedules = 0
        self._retry_after_prefetch = False
        self.max_num_requests = (
            scheduler_capacity if scheduler_capacity is not None else max_batch_size
        )
        from ..kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        assert isinstance(kv_cache_manager, KVCacheManagerV2), (
            f"KVCacheV2Scheduler requires KVCacheManagerV2, got {type(kv_cache_manager).__name__}"
        )
        self.kv_cache_manager = kv_cache_manager
        if kv_cache_manager.dkv is not None:
            if (
                draft_kv_cache_manager is not None
                and draft_kv_cache_manager is not kv_cache_manager
            ):
                raise ValueError("DKV does not support a separate draft manager")
            # Losing one shard invalidates the logical block for every rank.
            recover_lost_kv_per_rank = False
        self.draft_kv_cache_manager = draft_kv_cache_manager
        self.enable_joint_kv_cache_reuse = kv_cache_manager.enable_joint_kv_cache_reuse
        # The draft pool to keep in lockstep with the target, or None when
        # unpaired. Resolved once so the admission paths cannot disagree.
        self._joint_draft_manager = (
            draft_kv_cache_manager if self.enable_joint_kv_cache_reuse else None
        )
        # The pool whose allocation refused last: recompute-pause asks it, not
        # the target, whether a teardown frees GPU memory.
        self._short_manager: KVCacheManagerV2 = kv_cache_manager
        self.cross_kv_cache_manager = cross_kv_cache_manager
        self.enable_prefix_aware_scheduling = enable_prefix_aware_scheduling
        self.enable_recompute_pause = enable_recompute_pause
        self.recover_lost_kv_per_rank = recover_lost_kv_per_rank
        if not recover_lost_kv_per_rank:
            self._lockstep_remote_managers = tuple(
                manager
                for manager in (kv_cache_manager, draft_kv_cache_manager, cross_kv_cache_manager)
                if manager is not None and manager.has_remote_cache_level
            )
        # Disaggregated generation-init requests admitted per pass (None: all that fit).
        self.max_gen_init_admissions_per_pass = max_gen_init_admissions_per_pass
        # Opt-in (the constructor argument, e.g. a model's RuntimeHooks.ctx_only_preemption;
        # TLLM_V2_CTX_PREEMPT_LEAST_PROGRESS=1 / 0 turns it on / off either way):
        # a context request out of pages preempts the eligible request with the
        # least prefill progress (ties: the newest), so the pass discards the
        # least finished prefill, instead of the newest eligible request. See
        # _try_preempt_for_pages.
        self._ctx_preempt_least_progress = _env_switch(
            "TLLM_V2_CTX_PREEMPT_LEAST_PROGRESS", bool(preempt_least_prefill_progress)
        )
        # Opt-in (the constructor argument; TLLM_V2_CTX_ONLY_PREEMPTION=1 / 0 turns it on / off
        # either way).
        # Disaggregated workers turn recompute pause off because a generation
        # worker cannot replay a prefill it received. A context-only request on a
        # context worker computed every page it holds, so with this opt-in it
        # stays a preemption victim there; without it, a context worker whose
        # pool fills with started prefills can only wait for them or declare a
        # deadlock. Pipeline parallelism keeps a chunk in its microbatch ring for
        # more passes than the in-flight window below covers, so it stays off
        # there.
        enable_context_only_preemption = _env_switch(
            "TLLM_V2_CTX_ONLY_PREEMPTION", bool(enable_context_only_preemption)
        )
        pp_size = getattr(getattr(kv_cache_manager, "mapping", None), "pp_size", 1)
        self._ctx_only_preempt = (
            enable_context_only_preemption
            and not enable_recompute_pause
            and not (isinstance(pp_size, int) and pp_size > 1)
        )
        # Context request ids scheduled in the last two passes. The overlap
        # executor schedules a pass while the previous pass's batch may still run
        # on the GPU (a batch that cannot queue under attention DP does not run
        # at all), so such a request may still have a chunk executing or a
        # connector save reading its pages. Two passes leave a margin and expire
        # on their own, so a chunk dropped or shortened after scheduling never
        # pins a request. Context-only preemption never takes one of them.
        self._ctx_scheduled_last: frozenset[int] = frozenset()
        self._ctx_scheduled_prev: frozenset[int] = frozenset()
        # The last batch known to have launched, and the positions of the last
        # pass's requests. The executor applies a batch's chunks
        # (move_to_next_context_chunk) only when it runs it, so a position that
        # moved since the last pass means that pass's batch launched. Under
        # attention DP a launched batch stays unprocessed, and may still run,
        # through passes that launch nothing, which the two-pass window alone
        # would outlast; it is replaced only when another batch launches, after
        # the executor has processed it.
        self._ctx_launched: frozenset[int] = frozenset()
        self._ctx_scheduled_pos: dict[int, int] = {}
        # Context requests of a batch the executor keeps unprocessed (see
        # set_unprocessed_context); never preempted until it is processed.
        self._ctx_unprocessed: frozenset[int] = frozenset()
        # Whether a KV transfer still reads a request's pages (set_transfer_probe).
        self._transfer_in_flight: Optional[Callable[[LlmRequest], bool]] = None
        # Every input to the prefix-aware skip is fixed for this scheduler's
        # lifetime: the knob is a constructor argument, and both manager
        # attributes are assigned once in ``KVCacheManagerV2.__init__``. Resolve
        # the gate here rather than re-deriving it on every schedule_request.
        self._prefix_skip_enabled = (
            enable_prefix_aware_scheduling
            and kv_cache_manager.enable_block_reuse
            and self._skip_pays_off_under_reuse_policy()
        )
        # Keeps new context requests queued behind a prefill of a prefix they
        # share, where the cache manager can make that prefix reusable.
        self._prefix_wait_planner = (
            PrefixWaitPlanner(kv_cache_manager)
            if kv_cache_manager.can_share_inflight_prefix
            else None
        )
        if scheduler_policy == CapacitySchedulerPolicy.GUARANTEED_NO_EVICT:
            # The manager reserves completion capacity only for an explicit setting it supports, and
            # logs why when it cannot; the field's default, also GUARANTEED_NO_EVICT, runs MAX_UTILIZATION.
            if not kv_cache_manager.reserves_completion:
                scheduler_policy = CapacitySchedulerPolicy.MAX_UTILIZATION
        elif scheduler_policy != CapacitySchedulerPolicy.MAX_UTILIZATION:
            logger.warning(
                "KVCacheV2Scheduler supports MAX_UTILIZATION and GUARANTEED_NO_EVICT, "
                f"got {scheduler_policy.name}, setting to MAX_UTILIZATION"
            )
            scheduler_policy = CapacitySchedulerPolicy.MAX_UTILIZATION
        self.policy = scheduler_policy
        # Only GUARANTEED_NO_EVICT consults the manager's completion ledger.
        self._guarantees_completion = (
            scheduler_policy == CapacitySchedulerPolicy.GUARANTEED_NO_EVICT
        )
        self.peft_cache_manager = peft_cache_manager

        # Chunking config.
        self.chunking_enabled = False
        self.chunking_policy: Optional[ContextChunkingPolicy] = None
        self.chunk_unit_size = 0
        self.max_context_length = max_num_tokens
        self.tokens_per_block = kv_cache_manager.tokens_per_block
        self.has_cp_helix = kv_cache_manager._has_cp_helix
        # Every request runs at exactly max_beam_width (checked on admission).
        self._single_beam = kv_cache_manager.max_beam_width == 1
        self._generation_in_progress_state_value = LlmRequestState.GENERATION_IN_PROGRESS.value
        self._schedule_generation_prefix = None
        if _env_switch("TLLM_V2_GEN_HOST_CPP", native_generation_admission):
            if type(self) is not KVCacheV2Scheduler:
                reason = "custom scheduler"
            elif not self._single_beam:
                reason = "beam search"
            elif self.peft_cache_manager is not None:
                reason = "PEFT"
            elif (
                not no_schedule_until_state.value
                <= self._generation_in_progress_state_value
                < no_schedule_after_state.value
            ):
                reason = "generation outside the scheduled state range"
            else:
                try:
                    from tensorrt_llm.bindings.internal import gen_host
                except ImportError:
                    reason = "missing gen_host binding"
                else:
                    self._schedule_generation_prefix = gen_host.schedule_generation_prefix
                    reason = None
            if reason is not None:
                logger.warning_once(
                    f"Native generation admission unavailable ({reason}). Using Python.",
                    key=f"native_generation_prefix_{reason}",
                )
            else:
                logger.info(
                    "KVCacheV2Scheduler enabled native generation admission for eligible batches."
                )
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
            f"enable_recompute_pause={enable_recompute_pause}, "
            f"max_gen_init_admissions_per_pass={max_gen_init_admissions_per_pass}"
        )
        if ctx_chunk_config is not None:
            self.chunking_enabled = True
            self.chunking_policy = ctx_chunk_config[0]
            self.chunk_unit_size = ctx_chunk_config[1]
            self._block_aligned_context_chunks = (
                block_aligned_context_chunks
                and self.chunking_policy != ContextChunkingPolicy.FORCE_CHUNK
                and 0 < self.tokens_per_block < self.chunk_unit_size
            )
        self._ctx_chunk_cost_policy: Optional["ContextChunkCostPolicy"] = None
        if context_chunk_cost_policy is not None:
            if not self.chunking_enabled:
                logger.info(
                    "KVCacheV2Scheduler: ignoring context_chunk_cost_policy because "
                    "context chunking is disabled."
                )
            elif self.chunking_policy == ContextChunkingPolicy.FORCE_CHUNK:
                logger.info(
                    "KVCacheV2Scheduler: ignoring context_chunk_cost_policy under FORCE_CHUNK."
                )
            else:
                self._ctx_chunk_cost_policy = context_chunk_cost_policy
                logger.info(
                    f"KVCacheV2Scheduler: context_chunk_cost_policy={self._ctx_chunk_cost_policy}"
                )
        self._ctx_cost_starved_share = False

        self._ctx_req_chunk_cap = (
            context_chunk_cap.max_tokens_per_request
            if context_chunk_cap is not None and self.chunking_enabled
            else 0
        )
        self._ctx_req_chunk_cap_min_waiting = (
            context_chunk_cap.min_waiting_requests if context_chunk_cap is not None else 0
        )
        self._ctx_req_chunk_cap_active = False
        if self._ctx_req_chunk_cap:
            logger.info(
                f"KVCacheV2Scheduler: context chunks capped at {self._ctx_req_chunk_cap} tokens "
                f"per request while {self._ctx_req_chunk_cap_min_waiting} or more context "
                f"requests wait"
            )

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
        # Prefix-aware skip bookkeeping: first-chunk contributors of the previous schedule
        # (block key -> request id), and keys whose deferral did not pay (see
        # ``_deferral_paid``).
        self._prev_first_chunk_contributors: dict = {}
        self._unpaid_prefix_keys: dict = {}
        self._encoder_init_state_value = LlmRequestState.ENCODER_INIT.value
        self._disagg_gen_init_state_value = LlmRequestState.DISAGG_GENERATION_INIT.value
        self._gen_to_complete_state_value = LlmRequestState.GENERATION_TO_COMPLETE.value

        # Opt-in (default off): on the disagg generation server, schedule
        # just-arrived generation-only requests (first token not yet emitted)
        # ahead of older in-flight decodes to reduce TTFT under budget
        # pressure. See _schedule_loop.
        self._kv_retries: dict[object, object] = {}
        self._prioritize_first_token_gen = (
            os.environ.get("TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN", "0") == "1"
        )

        # Handoff seat (scheduler_config.gen_handoff_seat, disaggregated
        # generation server): a forward runs at most max_batch_size - 1
        # requests. A generation-init request bypasses the request budget, so
        # the last seat only takes the next request's KV handoff, whose
        # transfer then runs beside the decoding requests instead of holding
        # one of their places. Decoding requests are walked first: transfers
        # land out of order, and one received earlier would otherwise take a
        # decoding request's place and leave it out of the forward.
        self._gen_handoff_seat = False
        self._decode_last_attempt: dict[object, int] = {}
        self._decode_untried: set[object] | None = None
        self._lockstep_head: object | None = None
        self._lockstep_offset = 0
        if gen_handoff_seat:
            if self.max_num_requests < 2:
                logger.warning(
                    "scheduler_config.gen_handoff_seat is ignored: it needs max_batch_size >= 2"
                )
            elif self._prioritize_first_token_gen:
                logger.warning(
                    "scheduler_config.gen_handoff_seat is ignored with "
                    "TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN=1, which puts received requests first"
                )
            else:
                kv_cache_manager.validate_gen_handoff_seat()
                self._gen_handoff_seat = True
                self.max_num_requests -= 1
                logger.info(
                    f"KVCacheV2Scheduler: generation handoff seat on, at most "
                    f"{self.max_num_requests} requests a forward"
                )

        # With scheduler_config.gen_init_pause_after_release, a pass right
        # after this rank released a finished generation request admits no
        # generation-init request (note_generation_release).
        self._gen_init_pause_after_release = gen_init_pause_after_release
        self._gen_release_pending = False
        self._gen_init_paused = False

        # Long-prefill demotion (opt-in). Context scheduling is FCFS, so a
        # multi-hundred-k-token prefill takes the whole token budget for as many
        # iterations as it needs while the short cached turns behind it wait. A
        # request whose uncached prefill the attention-DP router estimates above
        # this many tokens (py_uncached_prefill_tokens) goes to the tail of the
        # iteration's context order from its first chunk on, FCFS within each
        # class, and takes whatever budget the others leave: reordered, never
        # capped. Without an estimate a request is never demoted; mid-prefill
        # the exact remainder releases it once no more than the threshold is
        # left. Gating at the door (not from the second chunk on) keeps long
        # requests from parking mid-prefill with their KV blocks held.
        # The constructor arguments win; unset, the environment variables
        # (TLLM_V2_CTX_DEMOTE_*) apply.
        if context_demote_uncached_tokens is None:
            context_demote_uncached_tokens = int(
                os.environ.get("TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS", "0")
            )
        demote_uncached = max(0, context_demote_uncached_tokens)
        self._ctx_demote_uncached_tokens = demote_uncached if self.chunking_enabled else 0
        # A request demoted this many iterations is let through for good: it
        # runs in arrival order to the end of its prefill (0 = no bound).
        if context_demote_max_iters is None:
            context_demote_max_iters = int(os.environ.get("TLLM_V2_CTX_DEMOTE_MAX_ITERS", "0"))
        self._ctx_demote_max_iters = max(0, context_demote_max_iters)
        # A younger prefill can overtake a started one, then lose the budget
        # when the older request ages out. Without a way to free either
        # request's pages, the pool can fill before either prefill finishes.
        self._ctx_demote_before_start_only = not (
            self.enable_recompute_pause or self._ctx_only_preempt or self._guarantees_completion
        )
        self._ctx_demote_skips: dict[int, int] = {}
        self._ctx_demote_owners: dict[int, object] = {}
        self._demote_epoch = object()
        # Requests let through; they keep their estimate for plan_context_pass
        # and the router's least_prefill load.
        self._ctx_demote_released: set[int] = set()
        # Exact classification (RuntimeHooks.exact_context_demotion): by the
        # prefix cache, not by the router's estimate alone. The router only
        # knows the conversation's previous prompt length on this rank, so it
        # calls a forked sub-agent or a new conversation over a cached shared
        # prefix long, and a continuing turn whose prefix was evicted short
        # (which then takes the whole budget for every chunk). An estimate
        # above the threshold is checked once against the radix tree
        # (read-only probe, one walk per request), a request whose cache this
        # pool already holds is judged by its exact remainder, and a request
        # ordered as short whose first prepare shows a long remainder joins
        # the demoted requests in arrival order.
        self._ctx_demote_exact = self._ctx_demote_uncached_tokens > 0 and exact_context_demotion
        # First-chunk requests ordered as short on the estimate alone this iteration.
        # Probe (context_demotion_probe): a request without a router estimate is
        # measured once while waiting. Only exact demotion refreshes the probe
        # after a prefix wait. A started prefill
        # is always judged by its exact remainder.
        self._ctx_demote_probe = self._ctx_demote_uncached_tokens > 0 and bool(
            context_demotion_probe
        )
        if self._ctx_demote_uncached_tokens:
            logger.info(
                f"KVCacheV2Scheduler: context demotion requires an estimate above "
                f"{self._ctx_demote_uncached_tokens} uncached tokens "
                f"(max iterations demoted: {self._ctx_demote_max_iters or 'unbounded'}, "
                f"exact: {self._ctx_demote_exact}, probe: {self._ctx_demote_probe}, "
                f"before start only: {self._ctx_demote_before_start_only})"
            )
        elif demote_uncached:
            logger.warning(
                "Context demotion (scheduler_config.context_demote_uncached_tokens or "
                "TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS) requires chunked prefill."
            )

        # Shortest-uncached-first: context requests with the fewest uncached prompt
        # tokens go first. With a starvation limit, a request pending for more
        # scheduler iterations than that first takes up to a quarter of
        # max_num_tokens in whole chunks, oldest first (see _starved_ctx_shares).
        self._ctx_shortest_first = (
            context_scheduling_policy == ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST
        )
        self._ctx_starvation_iterations = context_starvation_iterations
        self._lend_prefix_wait_budget = lend_prefix_wait_budget
        if context_starvation_iterations is not None and not (
            self._ctx_shortest_first and self.chunking_enabled and max_num_tokens is not None
        ):
            logger.warning(
                "scheduler_config.context_starvation_iterations is ignored: it needs "
                "context_scheduling_policy='shortest_uncached_first', chunked context and a "
                "max_num_tokens budget"
            )
            self._ctx_starvation_iterations = None
        self._starved_ctx_tokens = (
            max_num_tokens // 4 if self._ctx_starvation_iterations is not None else 0
        )
        self._sched_iter = 0
        # Claimable reuse (probe results capped like the claim) of this scheduling
        # pass, by request id (_uncached_tokens).
        self._reuse_probes: dict[int, Optional[int]] = {}
        self._gpu_resume_pressure = False
        self._phase2_gpu_can_resume: Optional[bool] = None
        self._ctx_prepare_failed = False
        self._phase2_ctx_scheduled: bool = False
        self._init_context_prefetch_hold(context_prefetch_hold)
        self._init_demote_no_walk(context_demote_no_walk)
        # Opt-in (TLLM_CTX_SRPT_STORE_AWARE=1): shortest-uncached-first also counts the prefix a
        # KV connector can load, so a request its store holds is not ranked as a cold prompt.
        # Otherwise it ranks on the local cache only.
        self._ctx_store_aware = self._ctx_shortest_first and _env_switch(
            "TLLM_CTX_SRPT_STORE_AWARE", False
        )
        # End of the connector-served prefix of each ranked first-chunk request
        # (None: nothing to load), by request id. Probed once per request.
        self._store_probes: dict[int, Optional[int]] = {}
        # The local depth each store probe was measured from, which the lease touch re-probes from.
        self._store_probe_local_end: dict[int, int] = {}
        # Lease renewal for the stored prefixes of waiting first-chunk requests (opt-in: the
        # constructor argument; TLLM_STORE_LEASE_TOUCH=1 / 0 turns it on / off either way).
        self._lease_touch: Optional[_StoreLeaseTouch] = (
            _StoreLeaseTouch()
            if _env_switch("TLLM_STORE_LEASE_TOUCH", bool(store_lease_touch))
            else None
        )
        # Shortest-uncached-first aging, off by default; the constructor argument (a model's
        # RuntimeHooks.ctx_srpt_aging) turns it on, and TLLM_CTX_SRPT_MAX_WAIT_PASSES sets it
        # either way (0 disables). A context request that has waited that many scheduling passes
        # since it first waited in the context state, or 120 s where each rank schedules its own
        # requests (a clock is read per rank), is aged until its prefill completes: the oldest
        # aged request goes ahead of the shortest-first order, so a long cold prompt cannot be
        # crowded out indefinitely, and the rest follow it in arrival order. Aging also keeps
        # unstarted requests from preempting started ones (see preempt_for_pages).
        max_wait_passes = os.environ.get("TLLM_CTX_SRPT_MAX_WAIT_PASSES", "").strip()
        self._ctx_srpt_max_wait_passes = (
            max(int(max_wait_passes) if max_wait_passes else (600 if srpt_aging else 0), 0)
            if self._ctx_shortest_first
            else 0
        )
        ctx_srpt_aging = self._ctx_srpt_max_wait_passes > 0
        self._ctx_srpt_pass = 0
        # Pass at which each waiting context request started waiting.
        self._ctx_srpt_waiting_since: dict[int, int] = {}
        self._ctx_srpt_max_wait_s = (
            120.0
            if ctx_srpt_aging and self._ranks_schedule_independently(kv_cache_manager)
            else 0.0
        )
        self._ctx_srpt_arrival_s: dict[int, float] = {}
        self._ctx_srpt_now = 0.0
        self._ctx_srpt_hold_start_s: Optional[float] = None
        # An admitted request whose prefix a KV connector loads asynchronously leaves the
        # context state until the load lands (DISAGG_GENERATION_TRANS_IN_PROGRESS), then comes
        # back started. Its age is kept across that excursion.
        self._ctx_srpt_keep_state_value = (
            LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS.value if ctx_srpt_aging else None
        )
        # Aged requests that go ahead of the shortest-first order.
        self._ctx_srpt_aged_slots = 1 if ctx_srpt_aging else 0
        # Context fill: a first chunk whose store probe predicts a connector-served prefix is
        # charged only the tokens its forward pass can compute (see _ctx_fill_chunk). Without
        # it an asynchronously loaded store hit leaves the batch after scheduling and the
        # budget it was charged stays unused for that step.
        # TRTLLM_DISABLE_CTX_FILL=1 (alias TRTLLM_M31_DISABLE_CTXFILL=1) charges the full chunk.
        self._ctx_fill = self._ctx_store_aware and not any(
            env_switch(name) is True
            for name in ("TRTLLM_DISABLE_CTX_FILL", "TRTLLM_M31_DISABLE_CTXFILL")
        )

        # Opt-in (default off): while several context requests are pending, cap each one's
        # chunk at max(TLLM_CTX_REQUEST_CHUNK_CAP, its even share of the budget still left
        # among the context requests still able to take a chunk this pass), so long prompts
        # interleave with shorter ones instead of taking the whole step. A lone pending context
        # request keeps the full budget. Forced (snapshot) chunking is not capped.
        self._ctx_request_chunk_cap = self._resolve_ctx_request_chunk_cap(
            os.environ.get("TLLM_CTX_REQUEST_CHUNK_CAP", "")
        )
        self._ctx_chunk_cap_this_pass: Optional[int] = None
        # In-forward Mamba snapshots (the GDN cache manager's): staging rows
        # per batch, and those left in the batch being scheduled.
        self._inforward_snapshot_rows = kv_cache_manager.inforward_snapshot_rows
        self._inforward_snapshot_rows_left = 0

        # Admission-time connector queries (kv_connector_config.admission_query).
        # `_query_connector_and_waive_charge` asks a connector that declares
        # `supports_admission_query` for a first chunk's prefix once the
        # scheduler sizes and allocates the chunk. It books the pages a shifting
        # offer needs right away, except under SWA scratch reuse or with a
        # sliding-window layer group. The executor parks a first chunk that the
        # connector loads asynchronously before the forward pass. Up to
        # `max_uncharged_parks` such chunks per pass take no token charge, but
        # each still takes a request slot. Chunks under two blocks keep the
        # charge: they free little budget.
        self._connector_admission_query = connector_admission is not None and self.chunking_enabled
        self._max_uncharged_parks = (
            connector_admission.max_uncharged_parks if connector_admission is not None else 0
        )
        self._uncharged_park_min_tokens = 2 * self.tokens_per_block
        self._admission_pass_active = False
        self._uncharged_park_ids_pass: set[int] = set()
        self._uncharged_parks_logged = 0
        # Published by `uncharged_park_ids` once a pass ends.
        self._uncharged_park_ids = frozenset()
        if connector_admission is not None:
            if ctx_chunk_config is None:
                logger.warning(
                    "KVCacheV2Scheduler: kv_connector_config.admission_query has no "
                    "effect without context chunking"
                )
            else:
                # PyExecutor decides whether the connector can be asked and logs
                # the outcome; see `_check_admission_query_config`.
                logger.debug(
                    "KVCacheV2Scheduler: admission-time connector queries configured, up to "
                    f"{self._max_uncharged_parks} uncharged parks per pass (chunks >= "
                    f"{self._uncharged_park_min_tokens} tokens)"
                )

        # Registered by PyExecutor; see set_async_transfer_manager.
        self._async_transfer_manager = None
        self._retiring_gen_receives_probe: Callable[[], bool] = lambda: False
        # Registered by PyExecutor; see set_disagg_transfer_admission_controller.
        self._disagg_transfer_controller = None

        # Generation requests paused in place (GEN slot preemption).
        self._gen_paused_ids: frozenset[int] = frozenset()
        self._transfer_held_requests: RequestList = []
        self._gen_resumed_ids: frozenset[int] = frozenset()
        self._gen_preemption_enabled = False
        self._decode_turns: list[object] = []
        self._remote_source_turn = False
        self._shared_waiter: tuple[object, int] | None = None
        self._mixed_waiters: set[object] | None = None
        self._hidden_decodes: frozenset[object] = frozenset()
        self.retry_paused_decode = False

        # `is True`: a manager without the flag reads as off.
        self._swa_scratch_reuse = (
            getattr(kv_cache_manager, "enable_swa_scratch_reuse", False) is True
        )

        # Decoder window whose final-window chunks this pass holds (ctx_decoder_batch.py); 0: none.
        self._ctx_decoder_hold_window = 0
        self._ctx_decoder_held = False
        # Single-pass attention-DP prefill controls (adp_prefill_sync.py).
        self._adp_prefill_hold = False
        self._adp_prefill_cap: Optional[int] = None
        self._adp_cap_held_tokens = 0
        self._oop_gate_enabled = _env_switch("TRTLLM_CTX_OOP_RETRY_GATE", bool(ctx_oop_retry_gate))
        self._oop_gate_init()

    def _resolve_ctx_request_chunk_cap(self, raw: str) -> Optional[int]:
        try:
            cap = int(raw) if raw.strip() else 0
        except ValueError:
            raise ValueError(
                f"TLLM_CTX_REQUEST_CHUNK_CAP must be an integer, got {raw!r}"
            ) from None
        if cap <= 0 or not self.chunking_enabled:
            return None
        unit = max(self.chunk_unit_size, 1)
        return max(unit, cap // unit * unit)

    @staticmethod
    def _ranks_schedule_independently(kv_cache_manager) -> bool:
        """Whether no other rank must reach this rank's scheduling decisions.

        Ranks that share requests (tensor, pipeline or context parallelism without
        attention DP) schedule the same list and must agree on its order, which a
        per-rank clock cannot guarantee.
        """
        mapping = getattr(kv_cache_manager, "mapping", None)
        if mapping is None:
            return True

        def size(name: str) -> int:
            value = getattr(mapping, name, 1)
            return value if isinstance(value, int) else 1

        if size("pp_size") > 1 or size("cp_size") > 1:
            return False
        return getattr(mapping, "enable_attention_dp", False) is True or size("tp_size") <= 1

    def _ctx_chunk_cap_for_pass(self, num_pending_ctx: int) -> Optional[int]:
        """The per-request chunk cap for one scheduling pass, or None when uncapped."""
        if self._ctx_request_chunk_cap is None:
            return None
        return self._ctx_chunk_cap_for_share(self.max_num_tokens, num_pending_ctx)

    def _ctx_chunk_cap_for_share(
        self, remaining_budget: Optional[int], num_eligible_left: int
    ) -> Optional[int]:
        """The chunk cap of the next eligible request, given the budget still left."""
        if num_eligible_left <= 1:
            return None
        if remaining_budget is None:
            return self._ctx_request_chunk_cap
        unit = max(self.chunk_unit_size, 1)
        share = remaining_budget // num_eligible_left // unit * unit
        return max(self._ctx_request_chunk_cap, share)

    def _may_take_ctx_chunk(
        self, req: LlmRequest, defer_remote_tail_context: bool, exclusive_remote_mode
    ) -> bool:
        """The pass-invariant phase 2 filters a request must clear to be offered a chunk."""
        remote_mode = getattr(req, "py_csa2_remote_tail_mode", None)
        if defer_remote_tail_context:
            # Lockstep ranks only attempted the source. The received tail
            # may already own the pages a blocked source needs.
            return remote_mode is None or (
                remote_mode == "destination" and not self.recover_lost_kv_per_rank
            )
        return exclusive_remote_mode is None or remote_mode == exclusive_remote_mode

    @property
    def prioritizes_first_token_gen(self) -> bool:
        return self._prioritize_first_token_gen

    def set_prefetch_batch_size(self, batch_size: int) -> None:
        """Limit forward passes to the executor cap during prefetch."""
        self._prefetch_batch_size = min(batch_size, self.max_num_requests)
        # Map each rejected request to its free block count and next retry iteration.
        self._prefetch_floors: dict[int, tuple[int, int]] = {}

    def _free_prefetch_seats(self, active_requests: RequestList) -> int:
        """Count regular receive seats and discard retry limits for requests that left GEN_INIT."""
        seated = (
            self._generation_in_progress_state_value,
            LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS.value,
            LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE.value,
            self._context_init_state_value,
            self._encoder_init_state_value,
        )
        if self._prefetch_floors:
            waiting = {
                req.py_request_id
                for req in active_requests
                if req.state_value == self._disagg_gen_init_state_value
            }
            for rid in self._prefetch_floors.keys() - waiting:
                del self._prefetch_floors[rid]
        # Padding consumes KV and forward budget but has its own reserved slot.
        occupied = sum(
            req.state_value in seated and not req.is_attention_dp_dummy for req in active_requests
        )
        return max(0, self._prefetch_batch_size - occupied)

    def _try_prefetch(
        self, req: LlmRequest, budget: BudgetTracker, active_requests: RequestList
    ) -> ScheduleAction:
        """Keep one free GPU block for each seat before prefetch."""
        rid = req.py_request_id
        free = self.kv_cache_manager.num_free_gpu_blocks()
        floor = self._prefetch_floors.get(rid)
        if floor is not None:
            # Decode growth can fall even when the number of free blocks stays constant.
            blocks, retry_at = floor
            if free <= blocks and self._sched_iter < retry_at:
                return ScheduleAction.SKIP
            del self._prefetch_floors[rid]
        action, _ = self._try_schedule_disagg_gen_init(req, budget)
        if action is not ScheduleAction.SCHEDULED:
            return action
        remaining = self.kv_cache_manager.num_free_gpu_blocks()
        if remaining >= self._prefetch_batch_size and self.kv_cache_manager.prefetch_growth_fits(
            active_requests, remaining
        ):
            return action
        # A shrink can leave a remote-tail prefix pinned on a GPU-only worker.
        self.release_context_admission(req)
        self._prefetch_floors[rid] = (free, self._sched_iter + _OOP_GATE_MAX_SKIP)
        return ScheduleAction.SKIP

    @property
    def tracks_generation_releases(self) -> bool:
        return self._gen_init_pause_after_release

    @property
    def reserves_handoff_seat(self) -> bool:
        return self._gen_handoff_seat

    @property
    def tracks_completed_prefills(self) -> bool:
        return self._ctx_prompt_records is not None

    @property
    def caches_prefill_estimates(self) -> bool:
        return self.tracks_completed_prefills or getattr(self, "_ctx_demote_probe", False)

    @property
    def gen_init_paused(self) -> bool:
        """Whether a release actually deferred an admission in the last pass."""
        return self._gen_init_paused

    def note_generation_release(self) -> None:
        """The executor released a finished generation request: with
        gen_init_pause_after_release, the next pass admits no generation-init request."""
        if self._gen_init_pause_after_release:
            self._gen_release_pending = True

    def set_disagg_transfer_admission_controller(self, controller) -> None:
        """Register the executor's KV-transfer window (DisaggTransferAdmissionController).

        Each pass opens a DisaggTransferAdmissionGate on it. Once the gate closes, generation-init
        requests are skipped without KV allocation: the executor's FCFS transfer admission would
        defer them and revert the allocation.
        """
        self._disagg_transfer_controller = controller

    def _ctx_chunk_cap_applies(self, req: LlmRequest) -> bool:
        """Whether the per-request context chunk cap may shorten *req*'s next chunk.

        An atomic destination replay and a pre-grown SWA chunk must run at their
        exact size, so the fairness cap leaves them to the token budget alone.
        """
        if getattr(req, "py_csa2_remote_tail_mode", None) == "destination":
            return False
        return self._pregrown_context_tokens(req) == 0

    def _pregrown_context_tokens(self, req: LlmRequest) -> int:
        """KV capacity a context request holds past its position, left by a skipped forward.

        Under SWA scratch reuse, blocks of the grown chunk outside its end's
        window get no page; a shorter chunk would leave pages missing inside the
        next chunk's window (an invalid page index), so it must replay exactly.
        A suspended cache keeps its capacity, so it counts too.
        """
        if not self._swa_scratch_reuse:
            return 0
        kv_cache = self.kv_cache_manager.kv_cache_map.get(req.py_request_id)
        if kv_cache is None:
            return 0
        grown = (
            kv_cache.capacity
            - self.kv_cache_manager.num_extra_kv_tokens
            - req.context_current_position
        )
        return max(0, min(grown, req.context_remaining_length))

    def set_ctx_decoder_hold(self, window: int) -> None:
        """Hold every holdable final window of this pass (``window`` > 0), or nothing (0)."""
        self._num_ctx_decoder_hold_passes += self._ctx_decoder_held
        self._ctx_decoder_hold_window = int(window)
        self._ctx_decoder_held = False

    def set_adp_prefill_hold(self, hold: bool) -> None:
        """Hold Phase 2 context admission for this pass while keeping requests visible to Phase 1.

        A hold pass is not a context admission pass.
        All context aging clocks and Phase 2 tracking state stay frozen while held.
        """
        self._adp_prefill_hold = bool(hold)

    def set_adp_prefill_cap(self, max_tokens: Optional[int]) -> None:
        """Cap Phase 2 context tokens for this pass, or pass None to leave uncapped.

        Applies after Phase 1 commits generation requests against the real token budget.
        Passes with an indivisible context unit skip the cap.
        """
        self._adp_prefill_cap = None if max_tokens is None else int(max_tokens)

    @property
    def missing_context_wait_bound(self) -> Optional[str]:
        """Return the missing wait-bound setting when shorter context requests can delay longer ones indefinitely."""
        if self._ctx_starvation_iterations is not None or self._ctx_srpt_max_wait_passes > 0:
            return None
        if self._ctx_shortest_first:
            return "scheduler_config.context_starvation_iterations"
        if self._ctx_demote_uncached_tokens > 0 and self._ctx_demote_max_iters == 0:
            return "TLLM_V2_CTX_DEMOTE_MAX_ITERS"
        return None

    def _has_indivisible_context_unit(self, req: LlmRequest) -> bool:
        """Return whether *req* requires an atomic context unit that a pass cap can stall."""
        if req.state_value == self._encoder_init_state_value:
            return True
        if req.state_value != self._context_init_state_value:
            return False
        if not self._ctx_chunk_cap_applies(req):
            return True
        mm_data = getattr(req, "py_multimodal_data", None)
        if isinstance(mm_data, dict) and bool(mm_data.get("mm_bidirectional_blocks", False)):
            return True
        replay_rows = self.kv_cache_manager.context_replay_tokens(req)
        return (
            isinstance(replay_rows, int) and not isinstance(replay_rows, bool) and replay_rows > 0
        )

    def _release_adp_cap_if_held(self, budget: BudgetTracker) -> int:
        """Release any Phase 2 ADP cap held for this pass and return released tokens."""
        held = self._adp_cap_held_tokens
        if held > 0:
            budget.release(held, 0)
            self._adp_cap_held_tokens = 0
        return held

    def probe_uncached_prefill_tokens(self, req: LlmRequest) -> int:
        """Return prompt tokens *req* still computes, using a fresh local reuse probe.

        Does not read or write ``_reuse_probes`` and does not mutate *req*.
        """
        remaining = int(req.context_remaining_length)
        if not req.is_first_context_chunk:
            return remaining
        reusable = self._probe_claimable_reuse(req)
        if reusable is None:
            return remaining
        return _uncached_remainder(remaining, req.context_current_position, reusable)

    def _ctx_decoder_hold_chunk(self, req: LlmRequest, chunk_size: int) -> int:
        """The chunk of a hold pass: unchanged, cut back to the final window, or 0 (held whole)."""
        window = self._ctx_decoder_hold_window
        pos = req.context_current_position
        if ctx_decoder_batch.window_rows(
            pos, chunk_size, req.prompt_len, window
        ) == 0 or not ctx_decoder_batch.holdable(req):
            return chunk_size
        req.py_ctx_decoder_held = True
        self._ctx_decoder_held = True
        self._num_ctx_decoder_held_requests += 1
        return ctx_decoder_batch.hold_chunk(
            pos, chunk_size, req.prompt_len, window, self.chunk_unit_size
        )

    def plan_context_pass(
        self, active_requests: RequestList, inflight_ids, window: int
    ) -> ctx_decoder_batch.ContextPassPlan:
        """An estimate of this rank's context phase, without allocating anything: arrival order
        with long-prefill demotion, token budget, request cap and chunk unit; requests not started
        yet count their uncached-prefill estimate. The shortest-uncached-first and starvation
        orders, SWA scratch pre-growth and the pass's per-request skips are not modeled; a wrong
        estimate costs at most a deferred pass, since a request is held once. Holdable rows count
        only while the queue can refill the held tokens, youngest first, the order the scheduler
        reaches them."""
        candidates = [
            req
            for req in active_requests
            if not req.is_attention_dp_dummy
            and req.state_value == self._context_init_state_value
            and req.request_id not in inflight_ids
            and req.py_csa2_remote_tail_mode is None
        ]
        if self._ctx_demote_uncached_tokens:
            started, kept, demoted = [], [], []
            for req in candidates:
                if self._ctx_demote_before_start_only and self._started_context(req):
                    started.append(req)
                    continue
                demote = (
                    req.py_request_id not in self._ctx_demote_released
                    and self._is_long_context(req)
                    and not (
                        self._ctx_demote_max_iters
                        and self._ctx_demote_skips.get(req.py_request_id, 0)
                        >= self._ctx_demote_max_iters
                    )
                )
                (demoted if demote else kept).append(req)
            candidates = started + kept + demoted
        budget = self.max_num_tokens if self.max_num_tokens is not None else 1 << 62
        unit = self.chunk_unit_size
        plan = ctx_decoder_batch.ContextPassPlan()
        items = []  # (rows, holdable, held tokens)
        for req in candidates:
            remaining = int(req.context_remaining_length)
            estimate = req.py_uncached_prefill_tokens
            if req.is_first_context_chunk and isinstance(estimate, int) and estimate > 0:
                remaining = min(remaining, estimate)
            remaining = max(1, remaining)
            if budget < unit or len(items) >= self.max_num_requests:
                plan.backlog += remaining
                continue
            chunk = min(budget, remaining)
            if chunk < remaining:
                chunk = chunk // unit * unit
            if chunk <= 0:
                plan.backlog += remaining
                continue
            prompt_len = int(req.prompt_len)
            pos = prompt_len - remaining
            rows = ctx_decoder_batch.window_rows(pos, chunk, prompt_len, window)
            held_tokens = (
                chunk - ctx_decoder_batch.hold_chunk(pos, chunk, prompt_len, window, unit)
                if rows
                else 0
            )
            items.append((rows, ctx_decoder_batch.holdable(req), held_tokens))
            plan.rows += rows
            budget -= chunk
            plan.backlog += remaining - chunk
        refill = plan.backlog
        for rows, can_hold, held_tokens in reversed(items):
            if rows and can_hold and held_tokens <= refill:
                plan.holdable_rows += rows
                refill -= held_tokens
        return plan

    def set_async_transfer_manager(self, mgr) -> None:
        """Register the AsyncTransferManager the deadlock detector consults.

        A finished disaggregated context sender leaves active_requests once its
        response is emitted, but the transfer manager still owns its pinned KV
        pages until the send lands. Without this reference the detector cannot
        see those pages and reports a false deadlock.
        """
        self._async_transfer_manager = mgr

    def take_decision_counters(self) -> tuple[int, int, int, int]:
        counters = (
            self._num_gen_init_cap_holds,
            self._num_gen_init_transfer_budget_holds,
            self._num_ctx_decoder_hold_passes,
            self._num_ctx_decoder_held_requests,
        )
        self._num_gen_init_cap_holds = 0
        self._num_gen_init_transfer_budget_holds = 0
        self._num_ctx_decoder_hold_passes = 0
        self._num_ctx_decoder_held_requests = 0
        return counters

    def set_retiring_gen_receives_probe(self, probe: Callable[[], bool]) -> None:
        """Expose current rank-local receive ownership to the deadlock detector.

        Args:
            probe: Whether logically cancelled receives still retain local resources.
                Read current ownership, not the previous iteration's fleet-wide
                snapshot: remote retention cannot explain this rank's allocation stall.
                Retirement and its deadline remain the transfer layer's responsibility.
        """
        self._retiring_gen_receives_probe = probe

    @property
    def ctx_demote_uncached_tokens(self) -> int:
        """Effective long-prefill demotion threshold; 0 when off or unchunked."""
        return self._ctx_demote_uncached_tokens

    @property
    def uncharged_park_ids(self) -> frozenset[int]:
        """Request ids that the last pass admitted with a 0-token charge.

        The executor keeps them out of batch waiting and checks that each one
        parked.
        """
        return self._uncharged_park_ids

    @property
    def scheduling_state_range(
        self,
    ) -> tuple[LlmRequestState, LlmRequestState]:
        return self.no_schedule_until_state, self.no_schedule_after_state

    def schedule_request(
        self,
        active_requests: RequestList,
        inflight_request_ids: set[int],
        *,
        pending_multistep_request_id: int | None = None,
    ) -> SchedulerOutput:
        """Schedule the next batch. Only single-request decode can have a pending multi-step group."""
        # A new arrival can fit while a previous read still holds pages.
        # Try admission now, but require a read-free attempt before failure.
        if self._retry_after_prefetch or self._stalled_schedules == self._DEADLOCK_STALL_ITERS - 1:
            self._retry_after_prefetch = self.kv_cache_manager.hold_running_prefetch() is True
        hidden_decodes = self._hidden_decodes
        if hidden_decodes:
            self._hidden_decodes = frozenset()
        held_requests, self._transfer_held_requests = self._transfer_held_requests, []
        self.kv_cache_manager.begin_completion_admission(active_requests)
        if not self._adp_prefill_hold:
            self._sched_iter += 1
            self._oop_gate_iter += 1
        self._reuse_probes.clear()
        # A level that failed since the last pass (e.g. in an eviction WRITE during prepare_resources) has already
        # dropped pages from this rank's reuse tree only.
        self._raise_if_lockstep_remote_level_failed()
        self._failed_requests: RequestList = []
        if self._store_probes:
            self._prune_store_probes(active_requests)
        active_requests = drop_decoder_context_requests_waiting_for_encoder_output(active_requests)
        # gen_init_pause_after_release: consumed once per pass, so the loop's internal retry
        # (defer_remote_tail_context) keeps the pause the first attempt applied.
        pause_gen_init = self._gen_release_pending and not self._gen_init_paused
        self._gen_release_pending = False
        # Pages given back by deferred closes in this pass (carried across internal retries):
        # progress for the deadlock detector, as a preemption is.
        self._reclaimed_pages = False
        if self._ctx_demote_uncached_tokens:
            self._refresh_demotion_owners(active_requests)
        if self._ctx_srpt_max_wait_passes > 0:
            if self._adp_prefill_hold:
                if (
                    self._ctx_srpt_max_wait_s > 0
                    and self._ctx_srpt_hold_start_s is None
                    and self._ctx_srpt_arrival_s
                ):
                    self._ctx_srpt_hold_start_s = time.monotonic()
            else:
                self._advance_ctx_srpt_clock(active_requests)
        if self._ctx_only_preempt:
            self._track_launched_context(active_requests)
        # Checked per pass: the manager answers False under attention DP, for a
        # capacity-only role, with prefix reservations, or without an
        # admission-capable connector.
        self._admission_pass_active = (
            self._connector_admission_query
            and self.kv_cache_manager.connector_admission_query_enabled()
        )
        self._uncharged_park_ids_pass = set()
        if self._admission_pass_active:
            self.kv_cache_manager.begin_connector_admission_pass()
        # Main scheduling loop
        (
            scheduled_encoder,
            scheduled_ctx,
            scheduled_gen,
            evicted,
            recompute_paused,
            disagg_candidates,
            has_chunking,
            kv_blocked_ids,
            prefetch_candidates,
        ) = self._schedule_loop(
            active_requests,
            inflight_request_ids,
            transfer_held_requests=held_requests,
            hidden_decodes=hidden_decodes,
            pause_gen_init=pause_gen_init,
            pending_multistep_request_id=pending_multistep_request_id,
        )
        # One that failed in this pass, e.g. in an eviction WRITE that the C++ retried past it, before the batch runs.
        self._raise_if_lockstep_remote_level_failed()
        if self._ctx_only_preempt:
            self._ctx_scheduled_prev = self._ctx_scheduled_last
            self._ctx_scheduled_last = frozenset(r.py_request_id for r in scheduled_ctx)
            self._ctx_scheduled_pos = {
                r.py_request_id: r.context_current_position for r in scheduled_ctx
            }
        if self._lease_touch is not None:
            self._lease_touch_pass(active_requests, scheduled_ctx)

        self._uncharged_park_ids = frozenset(self._uncharged_park_ids_pass)

        # Sort by LoRA task ID
        scheduled_encoder.sort(key=_get_lora_task_id)
        self._sort_requests(scheduled_ctx, scheduled_gen, has_chunking)

        # A rank can skip a request before it reaches a cache claim.
        # Compare complete schedules once, including empty batches.
        dkv = self.kv_cache_manager.dkv
        if dkv is not None:
            decision = (
                [r.py_request_id for r in scheduled_encoder],
                [
                    (r.py_request_id, r.context_current_position, r.context_chunk_size)
                    for r in scheduled_ctx
                ],
                [r.py_request_id for r in scheduled_gen],
                [r.py_request_id for r in evicted],
                [r.py_request_id for r in recompute_paused],
                [r.py_request_id for r in self._failed_requests],
            )
            decisions = dkv.all_gather(decision)
            if any(other != decision for other in decisions):
                raise RuntimeError(f"DKV ranks disagree on the schedule: {decisions}")

        return SchedulerOutput(
            encoder_requests=scheduled_encoder,
            context_requests=scheduled_ctx,
            generation_requests=scheduled_gen,
            paused_requests=evicted,
            recompute_paused_requests=recompute_paused,
            failed_requests=self._failed_requests,
            kv_blocked_ids=kv_blocked_ids,
            context_prefetch_candidates=prefetch_candidates,
            fitting_disagg_gen_init_requests=disagg_candidates,
            num_fitting_requests=(len(scheduled_encoder) + len(scheduled_ctx) + len(scheduled_gen)),
        )

    def set_unprocessed_context(self, request_ids: frozenset[int]) -> None:
        """Record the context requests of the batch the executor keeps unprocessed.

        Under attention DP a rank whose batch cannot queue fleet-wide keeps the
        previous batch for a later pass, which may schedule no context work at
        all; context-only preemption must not free one of its requests before
        the executor processes that batch. The executor reports an empty set
        once no batch is held back.
        """
        self._ctx_unprocessed = request_ids

    def set_transfer_probe(self, probe: Optional[Callable[[LlmRequest], bool]]) -> None:
        """Record a callback telling whether a KV transfer still reads a request's pages.

        Context-only preemption skips those requests.
        """
        self._transfer_in_flight = probe

    def _track_launched_context(self, active_requests: RequestList) -> None:
        """Record which of the last pass's context requests may still run (context-only preemption)."""
        pos = self._ctx_scheduled_pos
        if not pos:
            # The last pass scheduled no context work here: its batch was empty,
            # and the executor processes the previous batch when this rank has
            # nothing, or held only an attention-DP dummy, which an idle rank gets
            # so the batch runs. A batch the executor keeps unprocessed instead
            # is protected through set_unprocessed_context.
            self._ctx_launched = frozenset()
        elif any(
            r.py_request_id in pos and r.context_current_position != pos[r.py_request_id]
            for r in active_requests
        ):
            self._ctx_launched = frozenset(pos)

    def set_remote_tail_phase(
        self,
        phase: RemoteTailPhase,
        context_request_ids: frozenset[int],
        generation_request_ids: frozenset[int],
    ) -> None:
        """Freeze this iteration's forward admission before any KV allocation.

        Transfers and newly fetched requests can progress after the ADP vote,
        but their forward work becomes eligible only in the next iteration.
        """
        self.remote_tail_phase = phase
        self._remote_tail_context_ids = context_request_ids
        self._remote_tail_generation_ids = generation_request_ids

    def set_transfer_held_requests(self, requests: RequestList) -> None:
        self._transfer_held_requests = requests

    def filter_lora_cleanup(self, requests: RequestList, cancelled: set[int]) -> RequestList:
        """Keep resident order across the first resume, even during adapter cleanup."""
        visible = []
        hidden = set()
        contenders = []
        sharing = self._gen_resumed_ids or self._decode_turns
        for req in requests:
            masked = req.lora_task_id is not None
            if not masked:
                visible.append(req)
                if not sharing:
                    continue
            if (
                not req.is_generation_in_progress_state
                or req.is_generation_to_complete_state
                or req.py_request_termination_requested
                or (req.parent_request_id if req.is_child else req.py_request_id) in cancelled
            ):
                continue
            if (
                sharing
                and req.state_value == self._generation_in_progress_state_value
                and req.py_request_id not in self._gen_paused_ids
            ):
                contenders.append(req)
            if masked:
                key = getattr(req, "py_scheduler_lifetime", None)
                if key is not None:
                    hidden.add(key)
        if len(contenders) > 1:
            order = dict.fromkeys(self._decode_turns)
            for req in contenders:
                token = request_lifetime(req)
                order[token] = None
                if req.lora_task_id is not None:
                    hidden.add(token)
            self._decode_turns = list(order)
        self._hidden_decodes = frozenset(hidden)
        return visible

    def set_gen_paused_ids(
        self, request_ids: frozenset[int], resumed_ids: frozenset[int] = frozenset()
    ) -> None:
        """Leave paused requests resident and give resumes priority this pass."""
        self._gen_preemption_enabled = True
        self._gen_paused_ids = request_ids
        self._gen_resumed_ids = resumed_ids

    def _filter_paused_requests(self, requests: RequestList) -> RequestList:
        paused = [req for req in requests if req.py_request_id in self._gen_paused_ids]
        for req in paused:
            # Resume from the host token, not a stale overlap tensor.
            self._clear_request_runtime_state(req)
        return [req for req in requests if req.py_request_id not in self._gen_paused_ids]

    def _filter_remote_tail_phase_requests(self, requests: RequestList) -> RequestList:
        phase = self.remote_tail_phase
        if phase is None:
            return requests
        eligible = []
        for req in requests:
            if req.state_value in (self._context_init_state_value, self._encoder_init_state_value):
                if (
                    phase in (RemoteTailPhase.CONTEXT, RemoteTailPhase.MIXED)
                    and req.request_id in self._remote_tail_context_ids
                ):
                    eligible.append(req)
            elif self.is_request_in_schedulable_state(req):
                if (
                    phase in (RemoteTailPhase.DECODE, RemoteTailPhase.MIXED)
                    and req.request_id in self._remote_tail_generation_ids
                ):
                    eligible.append(req)
                else:
                    # The previous sample is harvested while this request is
                    # deferred. Resume from its host token, not a stale overlap
                    # tensor that now belongs to another phase.
                    self._clear_request_runtime_state(req)
            else:
                # Keep transfer admission and terminal PEFT accounting alive.
                eligible.append(req)
        return eligible

    # ---- Main scheduling loop ----

    def _can_replay_in_place(self, req: LlmRequest) -> bool:
        """Check that an atomic replay can drain without acquiring more KV."""
        tokens = (
            req.context_remaining_length
            if req.py_csa2_remote_tail_mode == "destination"
            else self._pregrown_context_tokens(req)
        )
        if not tokens:
            return False
        end = req.context_current_position + tokens
        if tokens == req.context_remaining_length:
            end += get_draft_token_length(req)
        for manager in (self.kv_cache_manager, self.draft_kv_cache_manager):
            if manager is None:
                continue
            cache = manager.kv_cache_map.get(req.py_request_id)
            if (
                cache is None
                or not cache.is_active
                or cache.capacity < end + manager._kv_alloc_extra_tokens
            ):
                return False
        return True

    def _new_gen_init(self, req: LlmRequest) -> bool:
        """Check whether an INIT still needs its first cache page."""
        if req.state_value != self._disagg_gen_init_state_value:
            return False
        cache = self.kv_cache_manager.kv_cache_map.get(req.py_request_id)
        return cache is None or cache.capacity == 0

    def _retry_blocked_decode(self, req: LlmRequest, inflight_request_ids: set[int]) -> bool:
        # Check the lifetime before reading native state for a retry.
        pool = self._kv_retries.get(getattr(req, "py_scheduler_lifetime", None))
        if pool is None or (
            pool is not self.kv_cache_manager and pool is not self.draft_kv_cache_manager
        ):
            return False
        return (
            req.is_generation_in_progress_state
            and not req.is_generation_to_complete_state
            and req.request_id not in inflight_request_ids
            and not self._has_pending_connector_load(req)
        )

    @property
    def has_decode_turns(self) -> bool:
        return bool(self._decode_turns)

    def note_decode_forward(self, requests: RequestList) -> None:
        """Advance a displaced decode's turn only on an actual dispatch."""
        self._lockstep_head = None
        if self._decode_turns:
            # Advance only the requests actually dispatched, independently
            # of the LoRA order in the final batch.
            served = {request_lifetime(req) for req in requests}
            if served.issuperset(self._decode_turns):
                self._decode_turns.clear()
            else:
                self._decode_turns.sort(key=served.__contains__)

    def _share_decode_seats(self, requests: RequestList, hidden: frozenset[object]) -> None:
        # A forced resume can displace a decode that cannot voluntarily pause.
        # Keep its turn until dispatch, even if an overlap step is in flight
        # or the token budget binds before the request limit.
        seats = [
            i
            for i, req in enumerate(requests)
            if req.state_value == self._generation_in_progress_state_value
        ]
        # Include in-flight work in both capacity checks. Alternating
        # overlap steps need no persistent ordering if everyone fits.
        num_seats = len(seats)
        if hidden and num_seats < 2:
            num_seats += sum(key in hidden for key in self._decode_turns)
        if num_seats < 2 or (
            not hidden
            and len(requests) == len(seats) <= self.max_num_requests
            and self._single_beam
            and self.peft_cache_manager is None
            and (
                self.max_num_tokens is None
                or sum(1 + get_draft_token_length(r) for r in requests) <= self.max_num_tokens
            )
        ):
            self._decode_turns.clear()
            return
        visible = {request_lifetime(requests[i]): requests[i] for i in seats}
        # Keep the original position of a hidden decode. Only visible requests take seats.
        turns = {
            key: visible.get(key) for key in self._decode_turns if key in visible or key in hidden
        }
        turns.update(visible)
        self._decode_turns = list(turns)
        ordered = (req for req in turns.values() if req is not None)
        for i, req in zip(seats, ordered, strict=True):
            requests[i] = req

    def _lockstep_retry(
        self, requests: RequestList, inflight_request_ids: set[int]
    ) -> LlmRequest | None:
        """Try another resident if no decode entered the previous forward.

        A local admission verdict can differ across peers. Use only their
        shared request order and the executor's dispatch notification.
        """
        states = (
            self._generation_in_progress_state_value,
            LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE.value,
        )
        eligible = (
            r
            for r in requests
            if r.state_value in states and r.request_id not in inflight_request_ids
        )
        head = next(eligible, None)
        if head is None:
            self._lockstep_head = None
            return None
        key = request_lifetime(head)
        if self._lockstep_head is not key:
            self._lockstep_head = key
            self._lockstep_offset = 0
            return None
        # Append-only arrivals cannot overtake an untried resident.
        decodes = [head, *eligible]
        self._lockstep_offset = (self._lockstep_offset + 1) % len(decodes)
        return decodes[self._lockstep_offset] if self._lockstep_offset else None

    def _remote_chunk_holders(
        self, requests: RequestList, source_pass: bool, budget: BudgetTracker, inflight: set[int]
    ) -> tuple[bool, bool]:
        """Protect the requests that competed with a mixed source, including after its send."""
        has_receiver = resident = False
        receiving_blocks = 0
        block = self.kv_cache_manager.tokens_per_block
        waiters = set() if source_pass else None
        for req in requests:
            state = req.state_value
            if state == self._disagg_gen_init_state_value:
                if waiters is not None:
                    waiters.add(request_lifetime(req))
                continue
            if state == self._generation_in_progress_state_value:
                resident = True
            elif state not in (
                self._context_init_state_value,
                LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS.value,
                LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE.value,
            ):
                continue
            mode = req.py_csa2_remote_tail_mode
            if mode == "destination":
                has_receiver = True
                if state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS.value:
                    receiving_blocks += (req.prompt_len + block - 1) // block
                else:
                    resident = True
            elif state == self._context_init_state_value:
                if mode == "source":
                    resident |= not req.is_first_context_chunk
                    continue
                if not source_pass and req.request_id in inflight:
                    continue
                if req.is_first_context_chunk:
                    if waiters is not None:
                        waiters.add(request_lifetime(req))
                    continue
                resident = True
                if self.recover_lost_kv_per_rank:
                    if budget.local_prefills is None:
                        budget.local_prefills = []
                    budget.local_prefills.append(req)
        if source_pass:
            self._mixed_waiters = waiters or None
        if receiving_blocks and not resident and not self.recover_lost_kv_per_rank:
            # The peer may need our send to finish its transfer. Allow a
            # source only if its whole prefix fits alongside the receives.
            capacity = self.kv_cache_manager.synced_gpu_blocks
            budget.shared_send_tokens = (capacity - receiving_blocks) * block if capacity else None
        return has_receiver, resident

    def _receive_turn_before_source(
        self, requests: RequestList, inflight: set[int]
    ) -> LlmRequest | None:
        """Give older receives a turn without interrupting a source mid-prefill."""
        if self.recover_lost_kv_per_rank and self._stalled_schedules == 1:
            # A received tail already owns its prompt. It may be the only
            # runnable work when a source cannot allocate its next chunk.
            for req in requests:
                if (
                    req.state_value == self._context_init_state_value
                    and getattr(req, "py_csa2_remote_tail_mode", None) == "destination"
                    and req.request_id not in inflight
                ):
                    cache = self.kv_cache_manager.kv_cache_map.get(req.py_request_id)
                    if cache is not None and cache.capacity >= req.prompt_len:
                        return req
        if self.chunking_enabled and any(
            req.state_value == self._context_init_state_value
            and getattr(req, "py_csa2_remote_tail_mode", None) == "source"
            and not req.is_first_context_chunk
            and req.request_id not in inflight
            for req in requests
        ):
            return None
        waiting = None
        for req in requests:
            if req.request_id in inflight:
                continue
            if req.state_value == self._disagg_gen_init_state_value and waiting is None:
                waiting = req
            mode = getattr(req, "py_csa2_remote_tail_mode", None)
            if req.state_value == self._context_init_state_value:
                if mode == "source":
                    break
                if mode == "destination":
                    waiting = req
                    break
            if (
                mode == "destination"
                and req.state_value == self._generation_in_progress_state_value
            ):
                return req
        if waiting is not None:
            # An active decoder can own the last page even with a full lower tier.
            for req in requests:
                if (
                    req.state_value == self._generation_in_progress_state_value
                    and req.request_id not in inflight
                ):
                    return req
        return waiting

    def _schedule_loop(
        self,
        active_requests,
        inflight_request_ids,
        *,
        replay_refusals: RequestList | None = None,
        attempted_init: LlmRequest | None = None,
        lockstep_retry: LlmRequest | None = None,
        transfer_held_requests=(),
        hidden_decodes: frozenset[object] = frozenset(),
        pause_gen_init=False,
        pending_multistep_request_id: int | None = None,
    ):
        scheduled_ctx: RequestList = []
        scheduled_remote_mode = None
        scheduled_encoder: RequestList = []
        scheduled_gen: RequestList = []
        evicted: RequestList = []
        recompute_paused: RequestList = []
        disagg_candidates: RequestList = []
        blocked: dict[int, tuple[object, object]] = {}
        lockstep_cutoff = None
        gen_init_paused = False
        scheduled_beam_width = 0
        has_chunking = False

        ctx_cost_pass = (
            self._ctx_chunk_cost_policy.begin_pass(self.max_num_tokens)
            if self._ctx_chunk_cost_policy is not None
            else None
        )
        budget = BudgetTracker(
            self.max_num_tokens,
            self._prefetch_batch_size or self.max_num_requests,
            self.peft_cache_manager,
            ctx_cost_pass=ctx_cost_pass,
        )

        # Use indexed iteration (while + req_it_end) so that MAX_UTIL
        # eviction can shrink the range from the tail.
        requests_list = self._filter_remote_tail_phase_requests(list(active_requests))
        if self._gen_paused_ids:
            requests_list = self._filter_paused_requests(requests_list)
        exclusive_remote_mode = None
        defer_remote_tail_context = replay_refusals is not None
        budget.kv_refusals = replay_refusals
        if (
            not defer_remote_tail_context
            and not self._adp_prefill_hold
            and self.remote_tail_phase is not RemoteTailPhase.DECODE
        ):
            # Only context requests can carry an exclusive mode, so test the state
            # first: during decode every request fails it, one cheap compare each.
            context_init_state_value = self._context_init_state_value
            exclusive_remote_mode = next(
                (
                    getattr(req, "py_csa2_remote_tail_mode", None)
                    for req in requests_list
                    if req.state_value == context_init_state_value
                    and getattr(req, "py_csa2_remote_tail_mode", None) == "source"
                    and req.request_id not in inflight_request_ids
                ),
                None,
            )
        mixed_source = exclusive_remote_mode is not None and self.remote_tail_phase is None
        retry_exclusive = mixed_source
        if self._mixed_waiters and not mixed_source and not defer_remote_tail_context:
            # A receive owns its prompt through transfer and replay. A quiet
            # pass does not end that ownership, and new arrivals cannot extend it.
            self._mixed_waiters.intersection_update(
                request_lifetime(r)
                for r in requests_list
                if r.state_value != self._generation_in_progress_state_value
            )
        mixed_unreserved = (
            (mixed_source or defer_remote_tail_context or bool(self._mixed_waiters))
            and not self._guarantees_completion
            and not self.kv_cache_manager._reserves_disagg_completion
        )
        if (
            mixed_unreserved
            and not self.recover_lost_kv_per_rank
            and self._fits_shared_batch(requests_list)
        ):
            mixed_unreserved = False
        # A source forward is exclusive. Choose any older receive before
        # first-token and retry ordering can change the arrival order.
        early_init = replay = None
        competing_decode = False
        shared_waiter = None
        if mixed_source:
            older = self._receive_turn_before_source(requests_list, inflight_request_ids)
            if older is not None:
                if not self.recover_lost_kv_per_rank:
                    # Shared ranks alternate on common queue order alone.
                    # Reserve a receive turn before any rank tries to allocate.
                    key = (request_lifetime(older), older.state_value)
                    if self._shared_waiter == key:
                        self._shared_waiter = None
                        exclusive_remote_mode = "destination"
                        retry_exclusive = False
                    else:
                        shared_waiter = key
                elif older.state_value == self._disagg_gen_init_state_value:
                    early_init = older
                elif older.state_value == self._context_init_state_value:
                    if budget.can_fit_tokens(older.context_remaining_length):
                        exclusive_remote_mode = "destination"
                        replay = older
                else:
                    competing_decode = True
        try_decode_first = competing_decode and not self._remote_source_turn
        # On shared ranks choose the forward before spending any pages
        # on receives. Independent workers can honor an earlier receive.
        deferred_decodes: RequestList | None = (
            []
            if (exclusive_remote_mode == "source" and not try_decode_first) or replay is not None
            else None
        )
        deferred_inits: RequestList | None = None
        has_receiver = resident = False
        lockstep_drain = mixed_unreserved and not self.recover_lost_kv_per_rank
        after_send = lockstep_drain and not mixed_source and not defer_remote_tail_context
        if mixed_unreserved:
            has_receiver, resident = self._remote_chunk_holders(
                requests_list,
                mixed_source or defer_remote_tail_context,
                budget,
                inflight_request_ids,
            )
            if self.recover_lost_kv_per_rank:
                budget.receiver_active = has_receiver or resident
        drain_residents = False
        shared_init = None
        if lockstep_drain:
            # Pick the same request before any local allocation. Capping
            # successful allocations instead can yield disjoint votes forever.
            receivers = [
                r
                for r in requests_list
                if r.state_value == self._disagg_gen_init_state_value
                and r.request_id not in inflight_request_ids
            ]
            if receivers:
                # One extra turn lets local prefills run even when none
                # of the receives fits. An idle turn can still try the head.
                turn = (self._sched_iter - 1) % (len(receivers) + 1)
                shared_init = receivers[turn] if turn < len(receivers) else receivers[0]
                drain_residents = after_send and (resident or has_receiver or turn < len(receivers))
        if (
            mixed_source
            or lockstep_drain
            or (defer_remote_tail_context and (not self.recover_lost_kv_per_rank or resident))
        ):
            deferred_inits = []
        if retry_exclusive:
            budget.kv_refusals = []

        # Victims follow arrival order. Eviction uses the scan cursor and its own order.
        stall_order = requests_list
        track_decode_stalls = self._gen_handoff_seat or self._gen_preemption_enabled
        rotate_decodes = self._gen_handoff_seat or bool(self._decode_last_attempt)
        if (
            self._prioritize_first_token_gen
            or self._prefetch_batch_size
            or rotate_decodes
            or self._decode_turns
            or self._gen_resumed_ids
        ):
            requests_list = requests_list.copy()

        if self._gen_resumed_ids or self._decode_turns:
            self._share_decode_seats(requests_list, hidden_decodes)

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

        if self._prefetch_batch_size:
            # Keep running decodes first. Landed requests must grow before new receives allocate KV.
            priority = {
                LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE.value: 1,
                self._disagg_gen_init_state_value: 2,
            }
            requests_list.sort(key=lambda req: priority.get(req.state_value, 0))
            budget.regular_attempts = self._free_prefetch_seats(active_requests)

        if rotate_decodes:
            decoding = LlmRequestState.GENERATION_IN_PROGRESS.value
            if self._decode_last_attempt:
                # With both tiers full, a failed grow can suspend every later
                # candidate. Try untested requests first, then the least recently
                # tried, even when every candidate is in the same state.
                received = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE.value
                departed = self._decode_last_attempt.keys() - hidden_decodes

                def attempt_order(req: LlmRequest) -> tuple[bool, int, bool]:
                    key = request_lifetime(req)
                    departed.discard(key)
                    return (
                        req.state_value not in (decoding, received),
                        self._decode_last_attempt.get(key, 0),
                        req.state_value != received,
                    )

                requests_list.sort(key=attempt_order)
                for key in departed:
                    del self._decode_last_attempt[key]
            else:
                requests_list.sort(key=lambda req: req.state_value != decoding)

        if track_decode_stalls and not self.recover_lost_kv_per_rank:
            # Choose once per outer pass, after the normal running-first order.
            if not defer_remote_tail_context:
                lockstep_retry = self._lockstep_retry(requests_list, inflight_request_ids)
            if lockstep_retry is not None and exclusive_remote_mode is None:
                requests_list = [
                    lockstep_retry,
                    *(r for r in requests_list if r is not lockstep_retry),
                ]

        # Keep the order of residents. A retry must not take the last page
        # from an older INIT that already holds a matched prefix.
        if self._kv_retries:
            for idx in range(len(requests_list) - 1, 0, -1):
                if self._retry_blocked_decode(requests_list[idx], inflight_request_ids):
                    # Leave arrivals after the last live retry in place.
                    for start in range(idx):
                        if self._new_gen_init(requests_list[start]):
                            if requests_list is stall_order:
                                requests_list = requests_list.copy()
                            requests_list[start : idx + 1] = sorted(
                                requests_list[start : idx + 1], key=self._new_gen_init
                            )
                            break
                    break

        if self._gen_resumed_ids:
            requests_list.sort(key=lambda req: req.py_request_id not in self._gen_resumed_ids)

        req_it_end = len(requests_list)
        recompute_pause_state = _RecomputePauseState(req_it_end)
        req_it = 0
        disagg_gate = (
            self._disagg_transfer_controller.begin_gate(active_requests)
            if self._disagg_transfer_controller is not None
            else None
        )

        # Context requests are always deferred to a second phase so that
        # generation requests are fully accounted for in the budget before
        # any context request competes for resources.  This mirrors the
        # two-phase approach of the old KVCacheV2DummyScheduler and
        # prevents PEFT adapter eviction failures when gen requests hold
        # adapters that can't be evicted mid-iteration.
        pending_ctx: RequestList = []
        # Index of each pending context request in requests_list.
        pending_ctx_index: dict[int, int] = {}

        # Pre-claim PEFT pages for terminal requests and resident decodes
        # that can sit out this batch under preemption or KV pressure.
        # In the overlap executor these requests are no longer scheduled
        # (state outside schedulable range) but their adapters haven't
        # been released yet (mark_request_done runs after prepare_resources
        # in the next iteration).  Without this, the budget would appear
        # empty and context requests with a different adapter could be
        # admitted, causing ensure_batch to crash when it can't evict the
        # still-active adapter.
        if self.peft_cache_manager is not None:
            # Transfer-held requests still pin resident adapters but cannot contribute prefixes.
            for req in transfer_held_requests:
                if req.lora_task_id is not None and self.peft_cache_manager.is_task_cached_device(
                    req.lora_task_id
                ):
                    budget.pre_claim_peft(req)
            active_tasks: dict[int, bool] = {}
            for req in active_requests:
                task = req.lora_task_id
                if task is None:
                    continue
                decoding = req.state_value == self._generation_in_progress_state_value
                if req.state_value == self._gen_to_complete_state_value or (
                    self._gen_preemption_enabled and decoding
                ):
                    budget.pre_claim_peft(req)
                elif (
                    req.request_id in inflight_request_ids
                    and self.peft_cache_manager.is_task_cached_device(task)
                ):
                    budget.pre_claim_peft(req)
                elif decoding and not self.enable_recompute_pause:
                    # A resident but inactive adapter can yield its slot to an earlier request.
                    if task not in active_tasks:
                        active_tasks[task] = self.peft_cache_manager.has_active_device_ref(task)
                    if active_tasks[task]:
                        budget.pre_claim_peft(req)

        # --- Phase 1: generation / disagg only ---
        # Membership costs two binding calls per request; the set is usually empty.
        has_inflight = len(inflight_request_ids) > 0
        forward_stopped = False
        stalled_gen = None
        failed_allocation_tokens = None
        if (
            req_it_end > 2
            and self._schedule_generation_prefix is not None
            # Handoff must track the blocked request and keep scanning for transfers.
            and not self._gen_handoff_seat
            and not has_inflight
            and exclusive_remote_mode is None
            and budget.max_num_requests - budget.num_requests > 2
            and requests_list[0].state_value == self._generation_in_progress_state_value
        ):
            req = requests_list[0]
            head_tokens = 1 + get_draft_token_length(req)
            max_tokens = budget.remaining_tokens
            if max_tokens is not None and head_tokens > max_tokens:
                req_it = req_it_end
            else:
                # Handle head refusals without a binding call. Keep the single-beam
                # charge in sync with _try_schedule_generation and scheduleGenerationPrefix.
                self._lost_kv_error = None
                if self._try_allocate_prefix_generation(req):
                    req_it = 1
                    tokens = 0
                    remaining_tokens = None if max_tokens is None else max_tokens - head_tokens
                    remaining_requests = budget.max_num_requests - budget.num_requests - 1
                    if remaining_tokens != 0:
                        admitted, tokens, failed_allocation_tokens = (
                            self._schedule_generation_prefix(
                                requests_list,
                                remaining_requests,
                                remaining_tokens,
                                self._try_allocate_prefix_generation,
                                req_it,
                            )
                        )
                        req_it += admitted
                    scheduled_gen = requests_list[:req_it]
                    scheduled_beam_width = 1
                    budget.commit_generation_prefix(head_tokens + tokens, req_it)
                else:
                    failed_allocation_tokens = head_tokens

        # A refused prefix leaves req_it on the failed decode. Recover it in
        # the regular loop so all scheduling outcomes share the same handling.
        while req_it < req_it_end:
            req = requests_list[req_it]

            if req_it in recompute_pause_state.victim_indices:
                req_it += 1
                continue

            # --- Filter ---
            if has_inflight and req.request_id in inflight_request_ids:
                req_it += 1
                continue

            req_state_value = req.state_value

            # Receives need KV and PEFT pages, but no forward slot or input tokens.
            if req_state_value == self._disagg_gen_init_state_value:
                req_it += 1
                if blocked:
                    if self._new_gen_init(req):
                        continue
                    if not self.recover_lost_kv_per_rank and deferred_inits is None:
                        deferred_inits = []
                if pause_gen_init:
                    gen_init_paused = True
                elif req is attempted_init:
                    continue
                elif deferred_inits is not None and req is not early_init:
                    if shared_init is None or req is shared_init:
                        deferred_inits.append(req)
                else:
                    action = self._admit_gen_init(
                        req, budget, disagg_candidates, disagg_gate, active_requests
                    )
                    if action is ScheduleAction.STOP:
                        break
                continue

            # Budget check for non-disagg requests (disagg bypasses this
            # because it doesn't participate in the forward pass).
            if budget.requests_full or forward_stopped:
                if self._gen_handoff_seat or self._prefetch_batch_size:
                    # Later generation-init requests can still start a transfer.
                    req_it += 1
                    continue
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
                pending_ctx_index[req.py_request_id] = req_it
                req_it += 1
                continue

            else:
                if deferred_decodes is not None:
                    # A fallback may still consume the previous GPU sample in this pass.
                    deferred_decodes.append(req)
                    req_it += 1
                    continue
                if lockstep_cutoff is not None:
                    # Peers can have different free page counts after a refused grow.
                    # Only drain decodes that need no further allocation in either pool.
                    draft = self.draft_kv_cache_manager
                    if not self.kv_cache_manager.can_decode_in_place(req) or (
                        draft is not None and not draft.can_decode_in_place(req)
                    ):
                        blocked[req.py_request_id] = (request_lifetime(req), self._short_manager)
                        req_it += 1
                        continue
                peft_pages = budget.peft_pages_needed(req)
                if peft_pages is None:
                    # A paused decode can own the last adapter slot.
                    budget.gen_admission_blocked = True
                    if self.enable_recompute_pause:
                        break
                    # Let existing owners finish, but do not admit more users of the slot.
                    budget.peft_waiting = True
                    req_it += 1
                    continue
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
                    failed_allocation_tokens,
                    pending_multistep_request_id=pending_multistep_request_id,
                )
                failed_allocation_tokens = None
                if action is ScheduleAction.SCHEDULED:
                    scheduled_gen.append(req)
                    budget.commit(req, tokens, peft_pages)
                elif action is ScheduleAction.STOP:
                    stalled_gen = req
                    break
                elif action is ScheduleAction.INSUFFICIENT_TOKENS:
                    if not self._gen_handoff_seat or evicted:
                        break
                    # A receive-only INIT can still occupy the handoff seat.
                    forward_stopped = True
                elif action is ScheduleAction.KV_BLOCKED:
                    if not blocked and not self.recover_lost_kv_per_rank:
                        lockstep_cutoff = req_it
                    blocked[req.py_request_id] = (request_lifetime(req), self._short_manager)

            req_it += 1

        # Requests whose pages were given up during this pass. A victim that is
        # itself a started context request still sits in pending_ctx, so
        # re-admitting it would spend the pages its own preemption released.
        preempted_ids: set[int] = set()

        # Long-prefill demotion (see __init__). Reorder here rather than on
        # requests_list: phase 1 walks that list by index, pending_ctx is this
        # loop's own.
        all_pending_ctx = pending_ctx
        # On fallback finish existing work before a received
        # tail can turn into a decoder ahead of it. When a receive is
        # waiting, at most one new prompt can claim the remaining pages.
        drain_before_receive = (
            defer_remote_tail_context and not self.kv_cache_manager.has_cache_tier_below_gpu
        )
        if drain_before_receive or (defer_remote_tail_context and lockstep_drain):
            resident_ctx = [
                req
                for req in pending_ctx
                if not req.is_first_context_chunk and req.py_csa2_remote_tail_mode is None
            ]
            if scheduled_gen or resident_ctx:
                pending_ctx = resident_ctx
                drain_before_receive = True
            elif drain_before_receive and deferred_inits:
                tails = [
                    req for req in pending_ctx if req.py_csa2_remote_tail_mode == "destination"
                ]
                if not self.recover_lost_kv_per_rank:
                    # If no tail is resident, agree on a receive before a new
                    # prefill can spend pages available on just one peer.
                    pending_ctx = tails
                else:
                    budget.max_num_requests = 1
        elif drain_residents:
            pending_ctx = [
                r
                for r in pending_ctx
                if not r.is_first_context_chunk or r.py_csa2_remote_tail_mode == "destination"
            ]
        if try_decode_first and scheduled_gen:
            # Let the resident decoder release pages before a completed
            # receive turns into another decoder ahead of it.
            pending_ctx = []
        if mixed_unreserved and (
            has_receiver or disagg_candidates or (resident and not defer_remote_tail_context)
        ):
            budget.competing_prompts = scheduled_ctx
        if replay is not None:
            # The entire tail has to fit, even with context starvation shares enabled.
            pending_ctx = [replay]
        if self._adp_prefill_hold:
            # Retain all_pending_ctx for deadlock recovery victim selection.
            pending_ctx = [
                req for req in pending_ctx if req.state_value == self._encoder_init_state_value
            ]
        elif lockstep_cutoff is not None:
            # Keep earlier continuations. Looking past the refused grow is safe
            # for replay that already owns its pages, not for a new allocation.
            pending_ctx = [
                req
                for req in pending_ctx
                if req.state_value == self._encoder_init_state_value
                or (
                    pending_ctx_index[req.py_request_id] < lockstep_cutoff
                    and (
                        not req.is_first_context_chunk
                        or req.py_csa2_remote_tail_mode == "destination"
                    )
                )
                or self._can_replay_in_place(req)
            ]
        phase_skips = None
        filtered = (
            defer_remote_tail_context
            or exclusive_remote_mode is not None
            or drain_residents
            or lockstep_cutoff is not None
        )
        if filtered and (self._ctx_demote_uncached_tokens or self._prefix_wait_planner is not None):
            pending_ctx = [
                req
                for req in pending_ctx
                if self._may_take_ctx_chunk(req, defer_remote_tail_context, exclusive_remote_mode)
            ]
            # Replay and resident draining may already have narrowed pending_ctx.
            selected = {id(req) for req in pending_ctx}
            phase_skips = {}
            for req in all_pending_ctx:
                if id(req) in selected:
                    continue
                rid = req.py_request_id
                if rid in self._ctx_demote_skips:
                    phase_skips[rid] = self._ctx_demote_skips[rid]
                if (
                    self._ctx_starvation_iterations is not None
                    and req.py_ctx_sched_since_iter is None
                ):
                    req.py_ctx_sched_since_iter = self._sched_iter
        arrival_ctx = pending_ctx
        waiting_ctx_count = sum(
            1 for req in pending_ctx if req.state_value == self._context_init_state_value
        )
        self._ctx_req_chunk_cap_active = (
            self._ctx_req_chunk_cap > 0 and waiting_ctx_count >= self._ctx_req_chunk_cap_min_waiting
        )
        demoted_ids: set[int] = set()
        demotion = None
        if self._ctx_demote_uncached_tokens and not self._adp_prefill_hold:
            pending_ctx, demoted_ids, demotion = self._defer_long_context(pending_ctx)
            budget.demotion = demotion

        source_reclaimed = False

        def preempt_for_pages(req: LlmRequest) -> bool:
            """Free pages for `req` by giving up one started request.

            A success ends the phase 2 loop, reserving the pages for the
            request that paid a re-prefill for them. Letting a later context
            request take them instead would leave `req` preempting again every
            pass without ever being admitted.

            Under GUARANTEED_NO_EVICT, no request is given up: `req` waits.
            """
            # Pages held by deferred closes (defer_context_only_release) come back first; `req`
            # retries next pass, as after a preemption. Releasing already-closed pages does not
            # evict any running request, so it still runs under GUARANTEED_NO_EVICT.
            nonlocal source_reclaimed
            flush = getattr(self.kv_cache_manager, "flush_deferred_closes", None)
            if self._short_manager is self.kv_cache_manager and flush is not None and flush():
                self._reclaimed_pages = True
                # Preserve the source's retry without making a local close
                # change the choice of forward on lockstep peers.
                source_reclaimed = (
                    retry_exclusive
                    and self.recover_lost_kv_per_rank
                    and exclusive_remote_mode == "source"
                )
                return True
            if self._guarantees_completion:
                self._report_completion_shortfall(req, "its context chunk")
                return False
            protected = {r.py_request_id for r in scheduled_gen}
            protected.update(r.py_request_id for r in scheduled_ctx)
            protected.add(req.py_request_id)
            # A request this pass already suspended or recompute-paused has
            # given up what it can for now; taking it again would list it
            # twice and report pages that were never released.
            protected.update(r.py_request_id for r in evicted)
            protected.update(r.py_request_id for r in recompute_paused)
            # Demotion reorders compute, not page priority: a demoted request
            # that arrived before `req` would have been scheduled, and so
            # protected, ahead of it in FCFS order.
            if demoted_ids:
                for other in arrival_ctx:
                    if other is req:
                        break
                    if other.py_request_id in demoted_ids:
                        protected.add(other.py_request_id)
            return self._try_preempt_for_pages(
                requests_list,
                protected,
                inflight_request_ids,
                recompute_paused,
                preempted_ids,
                pending_ctx_index[req.py_request_id],
                locality_domain_id=getattr(req, "py_locality_domain_id", None),
                protect_started=self._ctx_srpt_max_wait_passes > 0 and req.is_first_context_chunk,
            )

        # --- Phase 2: schedule deferred context / encoder requests ---
        # Generation PEFT pages are now fully committed in the budget.
        #
        # Prefix-aware skip: when several first-chunk context requests would
        # contribute the same not-yet-cached block, admitting them together
        # makes every one of them recompute that prefix. Admit one, defer the
        # rest by one iteration and let them reuse the block it commits.
        # `_collect_contributed_blocks` returns the blocks already promised by
        # context requests running this iteration, or None when the skip cannot
        # fire at all and every probe below can be avoided.
        contributed_blocks = self._collect_contributed_blocks(
            requests_list, pending_ctx, inflight_request_ids
        )
        if self._oop_gate_track and not self._adp_prefill_hold:
            self._oop_gate_begin_phase2(active_requests)
        # A deferral behind an in-flight contributor leaves nothing on any of
        # the scheduled lists, so the deadlock detector below would read the
        # iteration as a stall even though the contributor is running. Deferring
        # is itself the progress in that case.
        deferred_behind_contributor = False
        # Only context-only batches take Mamba snapshots inside the forward.
        self._inforward_snapshot_rows_left = 0 if scheduled_gen else self._inforward_snapshot_rows
        first_chunk_contributors: dict = {}
        context_init_ids = (
            {
                r.py_request_id
                for r in requests_list
                if r.state_value == self._context_init_state_value
            }
            if contributed_blocks is not None and self._prev_first_chunk_contributors
            else frozenset()
        )

        if self._ctx_shortest_first or self._swa_scratch_reuse or demotion:
            pending_ctx, starved_ctx = self._order_context_passes(pending_ctx, budget)
        else:
            starved_ctx = []
        # Exclusive source replay and ordinary fallback have disjoint producers.
        # Each request spends at most one wait in its own phase.
        prefix_waits = {}
        if self._prefix_wait_planner is not None and not self._adp_prefill_hold:
            candidates = pending_ctx + starved_ctx
            deferred_prefix = None
            if filtered:
                # A stalled decode can end the scan before an ordinary waiter.
                # Preserve all live waits outside this plan, including sources.
                planned = {id(req) for req in candidates}
                deferred_prefix = [
                    req
                    for req in requests_list
                    if req.state_value == self._context_init_state_value
                    and req.is_first_context_chunk
                    and req.request_id not in inflight_request_ids
                    and id(req) not in planned
                ]
            if deferred_prefix:
                prefix_waits = self._prefix_wait_planner.plan(candidates, deferred=deferred_prefix)
            elif candidates:
                prefix_waits = self._prefix_wait_planner.plan(candidates)
            if prefix_waits:
                self.kv_cache_manager.count_prefix_waits(len(prefix_waits))
                if demotion and demotion.alternates:
                    # Moving a waiter ahead of its producer would prefill
                    # the same cold prefix twice in this batch.
                    demotion.alternates = {
                        domain: req
                        for domain, req in demotion.alternates.items()
                        if req.py_request_id not in prefix_waits
                    }
        if self._ctx_demote_exact and prefix_waits:
            # The probe of a waiting request predates the prefix it waits for;
            # it is probed again once it stops waiting.
            for req in pending_ctx + starved_ctx:
                if req.py_request_id in prefix_waits:
                    req.py_uncached_prefill_probed = False
        # Apply optional per-pass ADP prefill budget cap before sizing starved shares.
        self._adp_cap_held_tokens = 0
        if (
            self._adp_prefill_cap is not None
            and budget.remaining_tokens is not None
            and (pending_ctx or starved_ctx)
        ):
            effective_cap = (
                max(self._adp_prefill_cap, self.chunk_unit_size)
                if self.chunking_enabled
                else self._adp_prefill_cap
            )
            if budget.remaining_tokens > effective_cap and not any(
                self._has_indivisible_context_unit(req)
                for reqs in (pending_ctx, starved_ctx)
                for req in reqs
            ):
                held_cap = budget.remaining_tokens - effective_cap
                budget.hold(held_cap, 0)
                self._adp_cap_held_tokens = held_cap
        if demotion and demotion.holders:
            demotion.busy.update(
                demotion.domain(holder)
                for rid, holder in demotion.holders.items()
                if prefix_waits.get(rid, rid) is not None
            )
        # A request that waits for a prefix from an earlier pass cannot run in this pass.
        # Keep the reservation if the owner is new. Admission can still fail for that owner.
        prior_waiter_ids: set[int] = {
            req_id for req_id, owner_id in prefix_waits.items() if owner_id is None
        }
        starved_candidates = starved_ctx
        # Only lend the budget where an allocation failure cannot preempt the prefix owner.
        if (
            starved_ctx
            and prior_waiter_ids
            and self._lend_prefix_wait_budget
            and self.kv_cache_manager.has_cache_tier_below_gpu
            and not self.has_cp_helix
        ):
            starved_candidates = [
                req for req in starved_ctx if req.py_request_id not in prior_waiter_ids
            ]
        # Reserve each remaining share before filling the budget in shortest-first order.
        starved_shares = self._starved_ctx_shares(starved_candidates, budget)
        budget.hold(sum(starved_shares), len(starved_candidates))
        if starved_candidates and demotion and demotion.draining:
            demotion.transfer_turns(
                pending_ctx,
                starved_candidates,
                starved_shares,
                budget,
                self._context_chunk_limit(),
                self.chunk_unit_size,
                self._pregrown_context_tokens,
            )
            if starved_candidates is not starved_ctx:
                # A turn can swap a holder with the fill queue. Keep the full
                # queue in sync for stall detection without moving prefix waiters.
                funded = iter(starved_candidates)
                starved_ctx = [
                    req if req.py_request_id in prior_waiter_ids else next(funded)
                    for req in starved_ctx
                ]
        if (
            starved_candidates
            and demotion
            and self._ctx_demote_max_iters
            and (self._ctx_demote_before_start_only or self.kv_cache_manager.can_evict)
        ):
            # A token share is unusable if the fill pass creates a holder
            # that the reserved request must then wait for.
            for req, share in zip(starved_candidates, starved_shares, strict=True):
                rid = req.py_request_id
                if share and prefix_waits.get(rid, rid) is not None:
                    demotion.reserve(req, prefix_waits.get(rid))
        held = 0
        ctx_stopped = False
        num_ctx_candidates = len(pending_ctx) + len(starved_ctx)
        self._ctx_chunk_cap_this_pass = self._ctx_chunk_cap_for_pass(num_ctx_candidates)
        # Track requests already excluded from eligible_left. DEFER can revisit a request.
        uncounted_ids = prior_waiter_ids
        eligible_left = (
            sum(
                phase_skips is not None
                or self._may_take_ctx_chunk(req, defer_remote_tail_context, exclusive_remote_mode)
                for reqs in (pending_ctx, starved_ctx)
                for req in reqs
                if req.py_request_id not in uncounted_ids
            )
            if self._ctx_chunk_cap_this_pass is not None
            else None
        )

        def uncount(req: LlmRequest) -> None:
            """Take a counted request that gets no chunk this pass off eligible_left."""
            nonlocal eligible_left
            if (
                eligible_left is not None
                and req.py_request_id not in uncounted_ids
                and (
                    phase_skips is not None
                    or self._may_take_ctx_chunk(
                        req, defer_remote_tail_context, exclusive_remote_mode
                    )
                )
            ):
                uncounted_ids.add(req.py_request_id)
                eligible_left -= 1

        self._phase2_gpu_can_resume = None
        self._phase2_ctx_scheduled = False
        for starved_pass, ctx_requests in ((False, pending_ctx), (True, starved_candidates)):
            if starved_pass:
                if not ctx_requests:
                    break
                held = sum(starved_shares)
                budget.release(held, len(ctx_requests))
                if demotion:
                    demotion.reservations.clear()
                if ctx_stopped:
                    break
            # A DEFER reinserts its request later in this pass, so the pass
            # iterates over its own copy.
            ctx_requests = list(ctx_requests)
            for idx, req in enumerate(ctx_requests):
                token_cap = None
                starved_share = 0
                if starved_pass:
                    # Its own share plus what the shortest-first fill left,
                    # minus the shares still held for the starved requests after it.
                    starved_share = starved_shares[idx]
                    held -= starved_share
                    token_cap = budget.remaining_tokens - held
                self._ctx_cost_starved_share = starved_share > 0
                if budget.requests_full:
                    break
                if demotion and demotion.alternates and not starved_pass:
                    req = self._prefer_aged_partial(ctx_requests, idx, budget, eligible_left)
                if req.py_request_id in prefix_waits:
                    # A request new in this pass only prefills the prefix if it was
                    # admitted ahead of this one. A prefix wait is not progress; see
                    # the invariant below.
                    owner_id = prefix_waits[req.py_request_id]
                    if owner_id is None or any(r.py_request_id == owner_id for r in scheduled_ctx):
                        # A waiting request can still have a reservation for this pass.
                        uncount(req)
                        continue
                # A radix probe cannot affect admission once the chunk token budget
                # is exhausted. Keep scanning: an encoder request may still fit.
                if (
                    self.chunking_enabled
                    and req.state_value == self._context_init_state_value
                    and (
                        not self._has_context_chunk_budget(budget, req)
                        or not self._ctx_cost_pre_prepare_fits(req, budget, token_cap)
                    )
                ):
                    uncount(req)
                    continue
                if demotion and (not starved_pass or self.kv_cache_manager.can_evict):
                    if self._should_defer_prefill(demotion, req, demoted_ids):
                        uncount(req)
                        continue
                if scheduled_ctx and self._first_chunk_waits_for_budget(req, budget):
                    uncount(req)
                    continue
                if req.py_request_id in preempted_ids:
                    uncount(req)
                    continue
                remote_mode = getattr(req, "py_csa2_remote_tail_mode", None)
                if (
                    defer_remote_tail_context or exclusive_remote_mode is not None
                ) and not self._may_take_ctx_chunk(
                    req, defer_remote_tail_context, exclusive_remote_mode
                ):
                    continue
                if eligible_left is not None:
                    self._ctx_chunk_cap_this_pass = self._ctx_chunk_cap_for_share(
                        budget.remaining_tokens, eligible_left
                    )
                    uncounted_ids.add(req.py_request_id)
                    eligible_left -= 1
                # Destination replay is atomic; source prefix processing may be chunked.
                if remote_mode == "destination" and (
                    not budget.can_fit_tokens(req.context_remaining_length)
                    or (token_cap is not None and token_cap < req.context_remaining_length)
                ):
                    continue
                if (
                    scheduled_ctx
                    and remote_mode != scheduled_remote_mode
                    and (remote_mode == "source" or scheduled_remote_mode == "source")
                ):
                    continue
                # A new partial send can keep the receive waiting on every pass.
                if (
                    deferred_inits
                    and scheduled_remote_mode == "source"
                    and req.is_first_context_chunk
                    and self._chunk_exceeds_limits(
                        req, budget, token_cap, req.context_remaining_length
                    )
                ):
                    continue
                # Probe context requests before peft_pages_needed and before
                # _try_schedule_context so that a deferral costs nothing: KV pages
                # are allocated inline, so a skip decided after prepare_context
                # would pay a create/suspend cycle. Chunk continuations are probed
                # too -- they cannot be deferred, but they do contribute a block, so
                # they register once scheduled. Requests whose reuse claim is capped
                # to 0 (e.g. prompt logprobs) recompute from token 0, so
                # probe_first_new_block_key's uncached block may sit chunks ahead
                # and must not be probed or registered as a contributor.
                first_new_block = None
                if (
                    contributed_blocks is not None
                    and req.state_value == self._context_init_state_value
                    and self.kv_cache_manager.context_reuse_claim_limit(req) != 0
                ):
                    first_new_block = self.kv_cache_manager.probe_first_new_block_key(req)
                    if (
                        self._is_prefix_skip_candidate(req)
                        and first_new_block is not None
                        and first_new_block in contributed_blocks
                        and self._deferral_paid(first_new_block, context_init_ids)
                    ):
                        logger.debug(
                            f"Deferring context request {req.py_request_id}: its first new "
                            "block is already contributed by a request that runs this iteration"
                        )
                        deferred_behind_contributor = True
                        continue
                peft_pages = budget.peft_pages_needed(req)
                if peft_pages is None:
                    continue
                if req.state_value == self._encoder_init_state_value:
                    action, tokens = self._try_schedule_encoder(req, budget)
                    if action is ScheduleAction.STOP:
                        ctx_stopped = True
                        break
                    scheduled_encoder.append(req)
                    budget.commit(req, tokens, peft_pages)
                else:
                    try:
                        action, tokens, chunking_flag = self._try_schedule_context(
                            req, budget, preempt_for_pages, token_cap
                        )
                    except RemoteMemError as error:
                        # Raised by its cache's resume, before anything was taken for it.
                        self._phase2_gpu_can_resume = None
                        self._lost_kv_error = error
                        self._on_lost_kv_cache(req, inflight_request_ids, recompute_paused)
                        continue
                    if action is ScheduleAction.STOP:
                        ctx_stopped = True
                        break
                    if action is ScheduleAction.SKIP:
                        continue
                    if action is ScheduleAction.DEFER:
                        # Rejoin the demoted group in arrival order. Starting a younger
                        # long prefill first would reverse their order next pass and
                        # could strand both with their pages held in a tiered cache.
                        demoted_ids.add(req.py_request_id)
                        if eligible_left is not None and req.py_request_id in uncounted_ids:
                            # Its revisit is counted again.
                            uncounted_ids.discard(req.py_request_id)
                            eligible_left += 1
                        arrival = pending_ctx_index[req.py_request_id]
                        insert_at = len(ctx_requests)
                        for pos in range(idx + 1, len(ctx_requests)):
                            other_id = ctx_requests[pos].py_request_id
                            if other_id in demoted_ids and pending_ctx_index[other_id] > arrival:
                                insert_at = pos
                                break
                        ctx_requests.insert(insert_at, req)
                        continue
                    if demotion and self._ctx_demote_max_iters:
                        demotion.admitted(req, chunking_flag)
                        if req.py_request_id in demotion.priority:
                            self._ctx_demote_released.add(req.py_request_id)
                    has_chunking = has_chunking or chunking_flag
                    scheduled_ctx.append(req)
                    self._phase2_ctx_scheduled = True
                    if self._prefix_wait_planner is not None:
                        self._prefix_wait_planner.add_owner(req)
                    if len(scheduled_ctx) == 1:
                        scheduled_remote_mode = remote_mode
                    budget.commit(req, tokens, peft_pages)
                    cost_pass = self._cost_pass_for(req, budget)
                    if cost_pass is not None and tokens > 0:
                        cost_pass.commit(req.context_current_position, req.context_chunk_size)
                        budget.ctx_cost_committed += 1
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
                    #
                    # A prefix wait (PrefixWaitPlanner) is deliberately not
                    # progress. Its owner is either scheduled in this pass or a
                    # prefilling request that is itself a context candidate, and
                    # each request waits at most MAX_WAIT_PASSES (128) passes in
                    # total, well below _DEADLOCK_STALL_ITERS. A
                    # pass that only waits therefore counts as a stall but cannot
                    # trip the detector by itself, while counting it as progress
                    # would let a stalled owner plus new sibling arrivals hide a
                    # real deadlock.
                    if first_new_block is not None:
                        contributed_blocks.add(first_new_block)
                        if req.is_first_context_chunk:
                            first_chunk_contributors[first_new_block] = req.py_request_id

        self._phase2_gpu_can_resume = None
        if not self._adp_prefill_hold:
            self._prev_first_chunk_contributors = first_chunk_contributors
        self._ctx_chunk_cap_this_pass = None
        self._ctx_cost_starved_share = False
        self._adp_cap_held_tokens = 0

        phase_progress = bool(
            scheduled_gen
            or scheduled_ctx
            or scheduled_encoder
            # A full lower tier can let the same decode resume and suspend forever.
            or (evicted and not track_decode_stalls)
            or recompute_paused
            or deferred_behind_contributor
            # A decoder-batching hold defers a request by one pass on purpose.
            or self._ctx_decoder_held
        )
        # A receive already owns its allocation and transfer budget. Keep
        # that pass, and never charge a declined offer twice on fallback.
        if retry_exclusive and not (phase_progress or disagg_candidates or source_reclaimed):
            # A non-ADP replay that cannot acquire KV must let decode release
            # pages. Retry admission without replay; keep its forward isolated.
            # Pass every active request so the retry keeps the PEFT claims of
            # paused decodes, which requests_list has already dropped.
            return self._schedule_loop(
                active_requests,
                inflight_request_ids,
                replay_refusals=budget.kv_refusals,
                attempted_init=early_init,
                lockstep_retry=lockstep_retry,
                transfer_held_requests=transfer_held_requests,
                hidden_decodes=hidden_decodes,
                pause_gen_init=pause_gen_init,
                pending_multistep_request_id=pending_multistep_request_id,
            )

        # Only an actual forward with both sides in contention passes the turn.
        if shared_waiter is not None and scheduled_remote_mode == "source":
            self._shared_waiter = shared_waiter
        if competing_decode and (scheduled_gen or scheduled_remote_mode == "source"):
            self._remote_source_turn = bool(scheduled_gen)

        # A committed source pass harvests these decodes on the host.
        if deferred_decodes:
            for req in deferred_decodes:
                self._clear_request_runtime_state(req)

        # Only the selected pass can consume a release pause.
        self._gen_init_paused = gen_init_paused
        if deferred_inits and not source_reclaimed:
            # After a failed grow, a lockstep holder must not spend a page
            # before the peers select their forward. An idle pass still lets
            # that holder finish the receive rather than time out behind the grow.
            wait_for_idle = (
                drain_before_receive
                or competing_decode
                or after_send
                or has_receiver
                or (
                    scheduled_remote_mode == "source"
                    and has_chunking
                    and (mixed_unreserved or deferred_decodes)
                )
                or exclusive_remote_mode == "destination"
                or (blocked and not self.recover_lost_kv_per_rank)
            )
            receiving = after_send and has_receiver and not resident
            for req in deferred_inits:
                if wait_for_idle and (
                    scheduled_gen or scheduled_ctx or scheduled_encoder or receiving
                ):
                    break
                if blocked and self._new_gen_init(req):
                    continue
                action = self._admit_gen_init(
                    req, budget, disagg_candidates, disagg_gate, active_requests
                )
                if action is ScheduleAction.STOP:
                    break
        # Local admission and reclamation count for stall detection only.
        made_progress = phase_progress or bool(disagg_candidates) or self._reclaimed_pages

        prefetch_candidates = None
        if self._prefetch_hold:
            prefetch_candidates = self._pick_prefetch_candidates(
                pending_ctx, starved_ctx, scheduled_ctx, demoted_ids, prefix_waits
            )
        if self._ctx_demote_uncached_tokens:
            active_ids = {req.py_request_id for req in active_requests}
            if self._adp_prefill_hold:
                # Preserve demotion counters on hold passes while pruning departed requests.
                self._ctx_demote_skips = {
                    rid: cnt for rid, cnt in self._ctx_demote_skips.items() if rid in active_ids
                }
            else:
                # Iterations spent demoted. Rebuilt every iteration from the
                # requests demoted in it, so it cannot leak.
                # The holder can consume the entire budget before an expired
                # starter is visited. Preserve that starter's place for next time.
                assert demotion is not None
                demoted_ids.update(demotion.priority - self._ctx_demote_released)
                skips = self._ctx_demote_skips
                self._ctx_demote_skips = {rid: skips.get(rid, 0) + 1 for rid in demoted_ids}
                if phase_skips:
                    self._ctx_demote_skips.update(phase_skips)

        first_attempt = False
        if track_decode_stalls:
            first_attempt = self._record_decode_attempt(
                requests_list,
                stalled_gen,
                kv_blocked=bool(blocked) or budget.gen_admission_blocked,
                made_progress=made_progress,
            )

        # A fallback skips the sources that just failed. Count both passes
        # once, without failing a context that neither pass tried.
        if replay_refusals is not None:
            stall_ctx = replay_refusals
        else:
            stall_ctx = all_pending_ctx if self._adp_prefill_hold else pending_ctx + starved_ctx
        self._detect_deadlock(
            stall_order,
            inflight_request_ids,
            stall_ctx,
            preempted_ids,
            made_progress=made_progress,
            hold_ctx_admission=self._adp_prefill_hold,
            first_attempt=first_attempt,
        )
        if disagg_gate is not None and disagg_gate.num_skipped:
            logger.debug(
                f"Disagg transfer budget exhausted: skipped KV allocation for "
                f"{disagg_gate.num_skipped} generation-init requests"
            )

        if blocked:
            # A later preemption or stall failure supersedes a temporary KV block.
            for group in (evicted, recompute_paused, self._failed_requests):
                for req in group:
                    blocked.pop(req.py_request_id, None)
        if self.recover_lost_kv_per_rank and (blocked or self._kv_retries):
            retries = dict(blocked.values())
            if self._kv_retries:
                # Missing a turn does not settle a previous KV refusal.
                settled = {
                    req.py_request_id
                    for group in (scheduled_gen, evicted, recompute_paused, self._failed_requests)
                    for req in group
                }
                for req in requests_list:
                    key = getattr(req, "py_scheduler_lifetime", None)
                    if (
                        key in self._kv_retries
                        and req.py_request_id not in settled
                        and req.is_generation_in_progress_state
                        and not req.is_generation_to_complete_state
                    ):
                        retries.setdefault(key, self._kv_retries[key])
                for key in self._kv_retries.keys() & hidden_decodes:
                    retries[key] = self._kv_retries[key]
            self._kv_retries = retries
        return (
            scheduled_encoder,
            scheduled_ctx,
            scheduled_gen,
            evicted,
            recompute_paused,
            disagg_candidates,
            has_chunking,
            frozenset(blocked),
            prefetch_candidates,
        )

    def _record_decode_attempt(
        self,
        requests: RequestList,
        stalled_gen: LlmRequest | None,
        *,
        kv_blocked: bool,
        made_progress: bool,
    ) -> bool:
        """Return whether a new decode attempt merits deferring stall accounting.

        A tiered STOP can hide a runnable decode even with no policy pauses.
        Rotate the original residents. Paused requests need a separate retry
        because they were filtered out before admission.
        """
        first_attempt = False
        if made_progress:
            self._decode_last_attempt.clear()
            self._decode_untried = None
        elif stalled_gen is not None:
            # Bound the grace period to the original cohort. Arrivals cannot renew it.
            if self._decode_untried is None:
                self._decode_untried = {
                    request_lifetime(r) for r in requests if r.is_generation_in_progress_state
                }
            key = request_lifetime(stalled_gen)
            first_attempt = key in self._decode_untried
            self._decode_untried.discard(key)
            if self.recover_lost_kv_per_rank:
                self._decode_last_attempt[key] = self._sched_iter
        if self._gen_preemption_enabled:
            if not self.recover_lost_kv_per_rank:
                # Lockstep peers can disagree on local INIT capacity. Only the
                # shared clock or a free seat can resume a paused request.
                # Its deadline bounds the wait before we can declare a stall.
                return first_attempt or bool(self._gen_paused_ids)
            # Both handoff and GEN prefetch can fill admission without
            # filling the forward. A tiered STOP leaves the same opportunity
            # to resume a resident on its current page as a GPU-only refusal.
            retry = bool(
                self._gen_paused_ids
                and not made_progress
                and (kv_blocked or stalled_gen is not None)
            )
            # A retry resumes at least one holder and cannot pause another
            # until a forward runs. Only a shrinking queue earns another try.
            first_attempt |= retry and (not self.retry_paused_decode or bool(self._gen_resumed_ids))
            self.retry_paused_decode = retry
        return first_attempt

    # ---- Long-prefill demotion ----

    def _probe_uncached_prefill(self, req: LlmRequest) -> int:
        """Probe and cache the uncached-prefill estimate once for an unestimated request."""
        req.py_uncached_prefill_probed = True
        req.py_demote_epoch = self._demote_epoch
        estimate = self._demote_probe(req)
        req.py_uncached_prefill_tokens = estimate
        req.py_uncached_prefill_from_probe = True
        return estimate

    def _is_long_context(self, req: LlmRequest) -> bool:
        """Whether the router's uncached-prefill estimate exceeds the threshold
        and, once mid-prefill, more than the threshold is actually left. A
        request without an estimate is never long unless ``context_demotion_probe``
        is on. No other radix probe runs unless exact demotion is on."""
        if req.state_value == self._encoder_init_state_value:
            return False
        estimate = req.py_uncached_prefill_tokens
        threshold = self._ctx_demote_uncached_tokens
        if self._ctx_demote_probe and (estimate is None or req.py_uncached_prefill_from_probe):
            if self._started_context(req):
                return req.context_remaining_length > threshold
            if not req.py_uncached_prefill_probed:
                estimate = self._probe_uncached_prefill(req)
        if estimate is None:
            return False
        if self._ctx_demote_exact:
            if req.context_current_position > 0 or self._holds_context_cache(req):
                return req.context_remaining_length > threshold
            if estimate > threshold and not req.py_uncached_prefill_probed:
                req.py_uncached_prefill_probed = True
                reused = self._probe_claimable_reuse(req)
                if reused is not None:
                    estimate = max(req.prompt_len - reused, 0)
                    req.py_uncached_prefill_tokens = estimate
            return estimate > threshold
        if estimate <= threshold:
            return False
        return not (req.context_current_position > 0 and req.context_remaining_length <= threshold)

    def _demote_expired(self, rid: int) -> bool:
        return (
            self._ctx_demote_max_iters > 0
            and self._ctx_demote_skips.get(rid, 0) >= self._ctx_demote_max_iters
        )

    def _refresh_demotion_owners(self, active_requests: RequestList) -> None:
        # A replacement can be in flight or phase-filtered for an entire pass.
        # Check ownership before filtering, once across internal retries.
        owners = {}
        for req in active_requests:
            rid = req.py_request_id
            # Async connector transfers temporarily park a live prefill outside
            # CONTEXT_INIT. Preserve its place, but never inherit it on ID reuse.
            if (
                req.state_value != self._context_init_state_value
                and rid not in self._ctx_demote_released
            ):
                continue
            owners[rid] = request_lifetime(req)
            if self._ctx_demote_owners.get(rid) is not owners[rid]:
                self._ctx_demote_skips.pop(rid, None)
                self._ctx_demote_released.discard(rid)
        self._ctx_demote_owners = owners
        self._ctx_demote_released.intersection_update(owners)
        if self._ctx_prompt_records is not None:
            self._ctx_prompt_records.prune_proofs(owners.keys())

    def _should_defer_prefill(
        self,
        demotion: _ContextDemotionPass,
        req: LlmRequest,
        demoted_ids: set[int],
    ) -> bool:
        """Protect existing holders until their domain can admit a new first chunk."""
        if req.state_value != self._context_init_state_value:
            return False
        # FCFS keeps the queue behind the first blocked starter. Shortest
        # first can still fill the remaining budget with complete prompts.
        if (
            not self._ctx_shortest_first
            and demotion.draining
            and req.py_request_id not in demotion.holders
            and demotion.domain(req) in demotion.draining
        ):
            return True
        if not demotion.waits(req):
            return False
        rid = req.py_request_id
        if self._can_share_prefill(demotion, req):
            demotion.shared_starter = rid
            return False
        if rid in demotion.priority:
            demotion.draining.add(demotion.domain(req))
        demoted_ids.add(rid)
        return True

    def _partial_prefill_waits(self, demotion: _ContextDemotionPass, req: LlmRequest) -> bool:
        """A short estimate does not guarantee a one-chunk prefill.

        Check after reuse, chunk caps and alignment. A new holder competes
        for the same pages as a long starter, even before a waiter ages.
        """
        rid = req.py_request_id
        if rid in demotion.holders:
            return False
        domain = demotion.domain(req)
        if domain in demotion.reservations and demotion.reservations[domain] != rid:
            return True
        if domain in demotion.draining and rid not in demotion.priority:
            return True
        if not demotion.busy[domain]:
            return False
        if rid == demotion.shared_starter:
            return False
        must_fit = self._ctx_demote_before_start_only or (
            self._ctx_shortest_first and self.kv_cache_manager.can_evict
        )
        return must_fit and not self._can_share_prefill(demotion, req)

    def _can_share_prefill(
        self,
        demotion: _ContextDemotionPass,
        req: LlmRequest,
    ) -> bool:
        """Check headroom for at most one competing prefill per pass."""
        # A local capacity sample cannot decide admission for lockstep ranks.
        if (
            demotion.checked_headroom
            or not self._single_beam
            or not self.recover_lost_kv_per_rank
            or self.cross_kv_cache_manager is not None
            or self._guarantees_completion
        ):
            return False
        demotion.checked_headroom = True
        growing = [*demotion.holders.values(), req]
        if not all(r.is_context_only_request for r in growing):
            return False
        return self._context_prompts_fit(growing)

    def _fits_shared_batch(self, requests: RequestList) -> bool:
        """Estimate mixed pressure from common inputs, never rank-local free pages."""
        block = self.kv_cache_manager.tokens_per_block
        remaining = self.kv_cache_manager.synced_gpu_blocks
        if remaining <= 0:
            return False
        for req in requests:
            if req.py_csa2_remote_tail_mode == "source":
                end = req.context_current_position + req.context_remaining_length
            else:
                end = req.prompt_len + req.max_new_tokens
            remaining -= (end + block - 1) // block
            if remaining < 0:
                return False
        return True

    def _would_block_receiver(self, req: LlmRequest, budget: BudgetTracker) -> bool:
        """Keep room for a receiver before opening a competing prefill."""
        if not req.is_first_context_chunk:
            return False
        mode = req.py_csa2_remote_tail_mode
        if mode == "destination" or (
            mode == "source" and req.context_chunk_size >= req.context_remaining_length
        ):
            return False
        assert budget.competing_prompts is not None
        if not self.recover_lost_kv_per_rank:
            if mode == "source" and not budget.competing_prompts:
                limit = budget.shared_send_tokens
                return limit is not None and req.context_remaining_length > limit
            return True
        if self._context_prompts_fit([*budget.competing_prompts, req]):
            return False
        if budget.kv_refusals is not None:
            budget.kv_refusals.append(req)
        return True

    def _context_prompts_fit(self, growing: RequestList) -> bool:
        if not self.kv_cache_manager.can_fit_context_prompts(growing):
            return False
        draft = self.draft_kv_cache_manager
        return (
            draft is None
            or draft is self.kv_cache_manager
            or draft.can_fit_context_prompts(growing)
        )

    def _defer_long_context(
        self, pending_ctx: RequestList
    ) -> tuple[RequestList, set[int], _ContextDemotionPass]:
        """Move long requests to the tail of this iteration's context order,
        and hold requests without an estimate behind started demoted prefills.

        Returns the new order and the ids demoted. With exact demotion also
        records which requests were kept on the estimate alone (see
        _try_schedule_context_chunked).
        """
        protected: RequestList = []
        keep: RequestList = []
        deferred: RequestList = []
        demotion = _ContextDemotionPass(self.kv_cache_manager.context_replay_tokens)
        for req in pending_ctx:
            rid = req.py_request_id
            if (
                req.py_uncached_prefill_from_probe
                and getattr(req, "py_demote_epoch", self._demote_epoch) is not self._demote_epoch
                and self._ctx_demote_probe
            ):
                req.py_uncached_prefill_probed = False
            # Take the snapshot before prepare can give a first chunk temporary pages.
            started = req.state_value == self._context_init_state_value and self._started_context(
                req
            )
            if started and self._ctx_demote_max_iters:
                demotion.holders[rid] = req
            if self._ctx_demote_before_start_only and started:
                protected.append(req)
                continue
            if rid not in self._ctx_demote_released and self._is_long_context(req):
                if not started and self._ctx_demote_max_iters:
                    demotion.starters.add(rid)
                if not self._demote_expired(rid):
                    deferred.append(req)
                    continue
                if started:
                    self._ctx_demote_released.add(rid)
                else:
                    demotion.priority.add(rid)
            elif (
                rid not in self._ctx_demote_released
                and req.py_uncached_prefill_tokens is not None
                and req.context_current_position == 0
                and not self._holds_context_cache(req)
                and (
                    self._ctx_demote_exact
                    or (self._ctx_demote_probe and req.py_uncached_prefill_from_probe)
                )
            ):
                demotion.unverified_short.add(req.py_request_id)
            keep.append(req)
        demoted = {req.py_request_id for req in deferred}
        if self._ctx_demote_before_start_only:
            return protected + keep + deferred, demoted, demotion
        # A request without an estimate is of unknown length. Ahead of a
        # demoted prefill that has started, it could start a prefill of any
        # size; once the started one aged out and took the budget back, it
        # would be parked mid-prefill with its pages held, and with a cache
        # tier below the GPU neither can be preempted. So one that has not
        # started yet waits behind the started demoted prefills that arrived
        # before it, at most until they finish; requests known to be short
        # still go first. The demoted requests keep their arrival order and
        # the held ones go right after the last started one.
        started = [i for i, req in enumerate(deferred) if self._started_context(req)]
        if started:
            arrival = {req.py_request_id: i for i, req in enumerate(pending_ctx)}
            first = arrival[deferred[started[0]].py_request_id]
            # Verify cached short estimates after prepare_context claims the actual prefix.
            # Waiting requests need no extra radix walk on each pass.
            last = started[-1]
            held = [
                req
                for req in keep
                if req.py_uncached_prefill_tokens is None
                and arrival[req.py_request_id] > first
                and not self._started_context(req)
            ]
            if held:
                held_ids = {req.py_request_id for req in held}
                keep = [req for req in keep if req.py_request_id not in held_ids]
                return keep + deferred[: last + 1] + held + deferred[last + 1 :], demoted, demotion
        return keep + deferred, demoted, demotion

    def _started_context(self, req: LlmRequest) -> bool:
        """Whether *req* has begun its prefill, so that parking it would hold its pages."""
        return req.context_current_position > 0 or self._holds_context_cache(req)

    # ---- Prefetch candidate selection (scheduler_config.context_prefetch_hold) ----

    def _init_context_prefetch_hold(self, enabled: bool) -> None:
        """GPU-tier prefetches (kv_cache_config.context_prefetch_blocks) bring a waiting first
        chunk's reusable prefix onto the GPU off the executor thread, under a forward, while
        leaving its pages droppable. With candidate selection enabled, the scheduler picks what
        the host helper prefetches: the waiting first chunks the next pass is expected to admit
        (`_pick_prefetch_candidates`), rather than every waiting request in arrival order, which
        would waste prefetch budget on demoted long prefills."""
        self._prefetch_hold_counters: Counter = Counter()
        if not enabled:
            return
        if not self._ctx_demote_uncached_tokens:
            why = "long-prefill demotion (TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS > 0, chunked prefill)"
        elif self._ctx_shortest_first:
            why = "the FCFS context order (shortest_uncached_first re-sorts every pass)"
        else:
            self._prefetch_hold = True
            logger.info(
                "KVCacheV2Scheduler: selecting context prefetch candidates when GPU prefetch "
                "is available."
            )
            return
        logger.warning(f"scheduler_config.context_prefetch_hold is ignored: it needs {why}")

    def _prefetch_estimate(self, req: LlmRequest) -> int:
        """Charge the full remainder unless admission can discount a known prefix."""
        remaining = req.context_remaining_length
        if not self.enable_prefix_aware_scheduling or not req.is_first_context_chunk:
            return remaining
        rid = req.py_request_id
        reusable = self._reuse_probes.get(rid)
        if reusable is not None:
            return _uncached_remainder(remaining, req.context_current_position, reusable)
        estimate = req.py_uncached_prefill_tokens
        return estimate if estimate is not None else remaining

    def _pick_prefetch_candidates(
        self,
        pending_ctx: RequestList,
        starved_ctx: RequestList,
        scheduled_ctx: RequestList,
        demoted_ids: set[int],
        prefix_waits: dict,
    ) -> RequestList | None:
        """Return the waiting first chunks the next pass is expected to admit,
        within the helper's remaining prefetch block room.

        The next pass walks the same order with a fresh token budget. Requests that have
        started (or start in this pass) and are not demoted take their remainder first; a
        waiting first chunk is picked while budget and block room are left at its turn and then
        takes its own estimate. So a long prefill that owns the coming passes leaves no
        candidate: prefetching now would spend bandwidth before it finishes. Demoted requests
        and requests in or behind a prefix wait are not picked; one already prefetched takes
        token budget but no new block room."""
        manager = self.kv_cache_manager
        if not manager.context_prefetch_block_limit:
            return None
        counters = self._prefetch_hold_counters
        room = manager.context_prefetch_block_room()
        picked: RequestList = []
        left = self.max_num_tokens
        seats = self.max_num_requests
        scheduled = {req.py_request_id for req in scheduled_ctx}
        waits = prefix_waits or {}
        waited_for = {owner for owner in waits.values() if owner is not None}
        blocked_by_wait = False
        for reqs in (pending_ctx, starved_ctx):
            if blocked_by_wait or seats <= 0 or room <= 0 or (left is not None and left <= 0):
                break
            for req in reqs:
                if seats <= 0 or room <= 0 or (left is not None and left <= 0):
                    break
                if req.state_value != self._context_init_state_value or req.is_dummy_request:
                    continue
                rid = req.py_request_id
                if rid in waits or rid in waited_for:
                    blocked_by_wait = True
                    break
                if rid in demoted_ids:
                    counters["demoted"] += 1
                    continue
                if rid in scheduled or not req.is_first_context_chunk:
                    remaining = req.context_remaining_length - (
                        req.context_chunk_size if rid in scheduled else 0
                    )
                    if remaining > 0:
                        seats -= 1
                        if left is not None:
                            left -= remaining
                    continue
                seats -= 1
                if self._holds_context_cache(req):
                    if left is not None:
                        left -= req.context_remaining_length
                    continue
                if not manager.has_context_prefetch(rid):
                    req_blocks = manager.context_prefetch_blocks_for(req)
                    if req_blocks <= 0:
                        counters["unclaimable"] += 1
                    elif req_blocks > room:
                        counters["over_block_budget"] += 1
                    else:
                        picked.append(req)
                        room -= req_blocks
                if left is not None:
                    left -= self._prefetch_estimate(req)
        if not picked:
            if blocked_by_wait:
                counters["prefix_wait"] += 1
            elif room <= 0:
                counters["no_room"] += 1
            elif seats <= 0:
                counters["no_seats"] += 1
            elif left is not None and left <= 0:
                counters["no_tokens"] += 1
            else:
                counters["no_candidate"] += 1
        counters["passes"] += 1
        counters["picked"] += len(picked)
        if counters["passes"] % _PREFETCH_HOLD_LOG_EVERY == 0:
            logger.info(
                "KVCacheV2Scheduler: context prefetch candidates "
                + " ".join(f"{name}={value}" for name, value in sorted(counters.items()))
            )
        return picked

    # ---- Demotion probe from conversation records (scheduler_config.context_demote_no_walk) ----

    def _init_demote_no_walk(self, enabled: bool) -> None:
        """The demotion probe (context_demotion_probe) walks a waiting request's whole prompt in
        the radix tree. With no-walk, a request whose conversation's earlier prompt proves it
        short is classified without the walk (`ConversationPromptRecords`)."""
        if not enabled:
            return
        if not self._ctx_demote_probe or self._ctx_shortest_first:
            logger.warning(
                "scheduler_config.context_demote_no_walk is ignored: it needs "
                "a context worker with TP, CP and PP sizes of 1, no attention DP, "
                "FCFS order and chunked prefill with TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS > 0"
            )
            return
        if self.kv_cache_manager.committed_prompt_depth(64 * self.tokens_per_block) == 0:
            logger.warning(
                "scheduler_config.context_demote_no_walk is ignored: the cache manager "
                "cannot guarantee a reusable prompt depth. Using live probes."
            )
            return
        self._ctx_prompt_records = ConversationPromptRecords()
        logger.info(
            "KVCacheV2Scheduler: the demotion probe takes a waiting request's reuse from its "
            "conversation's earlier prompts where they prove it short (context_demote_no_walk)"
        )

    @staticmethod
    def _has_prompt_embeddings(req: LlmRequest) -> bool:
        """Whether *req* carries prompt embeddings whose rows are not determined by token IDs alone."""
        return (
            getattr(req, "py_prompt_embeds", None) is not None
            or getattr(req, "prompt_embedding_table", None) is not None
        )

    def clear_demote_prompt_records(self) -> None:
        """Clear saved conversation prompt records and probe caches after a prefix-cache reset."""
        if self._ctx_prompt_records is not None:
            self._ctx_prompt_records.clear()
        self._reuse_probes.clear()
        self._demote_epoch = object()

    def record_completed_prefills(self, context_requests: RequestList) -> None:
        """Record prompts of context requests whose final chunk has executed and committed KV."""
        if self._ctx_prompt_records is None:
            return
        for req in context_requests:
            if req.context_remaining_length == 0:
                self._record_prompt(req)

    def _demote_probe(self, req: LlmRequest) -> int:
        """Uncached tokens of a waiting request for its demotion class: from the conversation
        records where they prove it short, else the reuse probe (`_uncached_tokens`)."""
        records = self._ctx_prompt_records
        if (
            records is not None
            and req.is_first_context_chunk
            and req.multimodal_hashes is None
            and not self._has_prompt_embeddings(req)
            and not self._holds_context_cache(req)
        ):
            depth = records.proven_depth(
                req, req.get_tokens_view(0), self.kv_cache_manager.kv_cache_map.__contains__
            )
            if depth is not None:
                limit = self.kv_cache_manager.context_reuse_claim_limit(req)
                if limit is not None:
                    depth = min(depth, limit)
                remaining = req.context_remaining_length
                uncached = _uncached_remainder(remaining, req.context_current_position, depth)
                if uncached <= self._ctx_demote_uncached_tokens:
                    records.stats["no_walk"] += 1
                    return uncached
                # A record is a lower bound of the reuse; the tree decides.
                records.stats["record_long"] += 1
        return self._uncached_tokens(req)

    def _record_prompt(self, req: LlmRequest) -> None:
        """Remember the prompt of a context request whose final context chunk has executed,
        up to the complete dense blocks its prefill leaves reusable (`committed_prompt_depth`).

        A remote-tail source prefills only its local prefix, up to `py_csa2_remote_tail_start`
        (the generation worker replays the rest), so its record ends there; a start of 0 or a
        remote-tail destination records nothing. Prompts with multimodal items or prompt
        embeddings are not recorded because token IDs alone do not identify their KV."""
        if (
            req.multimodal_hashes is not None
            or self._has_prompt_embeddings(req)
            or getattr(req, "py_csa2_remote_tail_mode", None) == "destination"
        ):
            return
        prefilled = req.prompt_len
        if getattr(req, "py_csa2_remote_tail_mode", None) == "source":
            tail_start = getattr(req, "py_csa2_remote_tail_start", None)
            if tail_start is not None:
                if tail_start == 0:
                    return
                prefilled = min(prefilled, tail_start)
        manager = self.kv_cache_manager
        cache = manager.kv_cache_map.get(req.py_request_id)
        if cache is None or not cache.is_active:
            return
        tokens = req.get_tokens_view(0)
        depth = manager.committed_prompt_depth(
            min(prefilled, cache.num_committed_tokens, len(tokens))
        )
        if depth > 0:
            self._ctx_prompt_records.record(req, tokens, depth)

    # ---- Shortest-uncached-first context order ----

    def _uncached_tokens(self, req: LlmRequest, *, local_only: bool = False) -> int:
        """Prompt tokens *req* still has to compute, net of reusable cached blocks.

        A first-chunk request has not claimed its reusable prefix yet, so its
        remaining length still counts it; the prefix is probed once per
        scheduling pass, without claiming pages, and capped like the claim
        (``context_reuse_claim_limit``). With ``local_only`` the KV connector's
        store estimate is left out: it orders requests, but only the local
        prefix is known to be served before the chunk runs.
        """
        remaining = req.context_remaining_length
        if not req.is_first_context_chunk:
            return remaining
        if req.py_request_id not in self._reuse_probes:
            self._reuse_probes[req.py_request_id] = self._probe_claimable_reuse(req)
        reusable = self._reuse_probes[req.py_request_id]
        if self._ctx_store_aware and not local_only:
            store_end = self._store_prefix_end(req, reusable)
            if store_end is not None and (reusable is None or store_end > reusable):
                reusable = store_end
        if reusable is None:
            return remaining
        return _uncached_remainder(remaining, req.context_current_position, reusable)

    def _store_prefix_end(self, req: LlmRequest, local_reusable: Optional[int]) -> Optional[int]:
        """End of the prompt prefix the KV connector can load for *req*, or None.

        Probed once per request, from the local depth when it is first ranked: the
        query that loads a prefix runs once per allocation and may start the
        transfer, so ranking cannot reuse it. Blocks stored later leave the rank
        conservative, never ahead of what the query will offer.
        """
        request_id = req.py_request_id
        if request_id in self._store_probes:
            return self._store_probes[request_id]
        local_end = max(local_reusable or 0, req.context_current_position)
        self._store_probe_local_end[request_id] = local_end
        offered = self.kv_cache_manager.probe_connector_prefix(req, local_end)
        if self._lease_touch is not None:
            self._lease_touch.note_probe(request_id)
        store_end = min(local_end + offered, req.prompt_len - 1) if offered else None
        self._store_probes[request_id] = store_end
        return store_end

    def _lease_touch_pass(self, active_requests: RequestList, scheduled_ctx: RequestList) -> None:
        """Re-probe the waiting first-chunk context requests whose probe is due.

        See `_StoreLeaseTouch`. Fails open: an error turns the touch off for this
        scheduler and is logged once.
        """
        lease = self._lease_touch
        manager = self.kv_cache_manager
        connector = getattr(manager, "kv_connector_manager", None)
        if not lease.engages(connector):
            lease.last.clear()
            return
        try:
            now = lease.clock()
            admitted = {req.py_request_id for req in scheduled_ctx}
            waiting = []
            seen = set()
            for req in active_requests:
                if (
                    req.state_value != self._context_init_state_value
                    or not req.is_first_context_chunk
                    or req.py_connector_allocation_reported
                ):
                    continue
                request_id = req.py_request_id
                seen.add(request_id)
                if request_id in admitted:
                    # Its own lookup runs at allocation.
                    continue
                last = lease.last.get(request_id)
                if last is None:
                    # First seen unprobed: due once it has waited first_s.
                    last = now - lease.interval_s + lease.first_s
                    lease.last[request_id] = last
                if now - last >= lease.interval_s:
                    waiting.append((last, request_id, req))
            for request_id in [rid for rid in lease.last if rid not in seen]:
                del lease.last[request_id]
            waiting.sort(key=lambda item: item[0])
            for _, request_id, req in waiting[: lease.max_per_pass]:
                lease.last[request_id] = now
                # The ranking probe's depth (the reuse probes are cleared every pass); an
                # unranked request (aged, or the only one pending) probes its depth now.
                local_end = self._store_probe_local_end.get(request_id)
                if local_end is None:
                    reusable = (
                        self._reuse_probes[request_id]
                        if request_id in self._reuse_probes
                        else manager.probe_context_reuse(req)
                    )
                    local_end = max(reusable or 0, req.context_current_position)
                offered = manager.probe_connector_prefix(req, local_end)
                if offered is None:
                    # The renewal could not confirm the prefix: rank and fill from the local cache.
                    if request_id in self._store_probes:
                        self._store_probes[request_id] = None
                    continue
                # A stored prefix shorter than the ranking probe saw was lost while queued.
                ranked_end = self._store_probes.get(request_id)
                if ranked_end is not None:
                    now_end = min(local_end + offered, req.prompt_len - 1) if offered else local_end
                    if now_end < ranked_end:
                        # Rank and fill from the renewed offer, not the stale one.
                        self._store_probes[request_id] = now_end if offered else None
        except Exception as error:  # noqa: BLE001 - a lease renewal must never fail scheduling
            logger.warning(
                f"KVCacheV2Scheduler store lease touch off after an error: "
                f"{type(error).__name__}: {error}"
            )
            self._lease_touch = None

    def _prune_store_probes(self, active_requests: RequestList) -> None:
        """Forget the store probe of every request that is no longer ranked."""
        ranked = {
            req.py_request_id
            for req in active_requests
            if req.state_value == self._context_init_state_value and req.is_first_context_chunk
        }
        for request_id in [rid for rid in self._store_probes if rid not in ranked]:
            del self._store_probes[request_id]
        for request_id in [rid for rid in self._store_probe_local_end if rid not in ranked]:
            del self._store_probe_local_end[request_id]

    # ---- Context fill: size store-served first chunks by what they compute ----

    def _ctx_fill_chunk(self, req: LlmRequest, chunk_size: int) -> int:
        """Size a first chunk whose ranked store probe predicts a connector-served prefix.

        The connector is queried only after the batch is final, and the prefix it serves
        is never computed: an asynchronous load takes the request out of this step's
        forward pass, and a synchronous one shifts the chunk to start at the served end.
        Either way the forward pass computes at most ``context_chunk_size`` tokens, so a
        smaller chunk keeps the budget charge an upper bound even when the store answers
        less than the probe did. The chunk shrinks only when the probe puts the served end
        at or past the chunk's own end:

        * asynchronous loads: one chunk unit (at least one block), the smallest allocation
          that still lets the shifted window cover a block;
        * synchronous loads: the tokens past the probed end, rounded up to the chunk unit.

        Only the probe cached by the ranking pass is read, so no store query is added.
        Returns ``chunk_size`` unchanged when there is no usable probe or loading mode.
        """
        store_end = self._store_probes.get(req.py_request_id)
        if store_end is None:
            return chunk_size
        position = req.context_current_position
        loads_async = self.kv_cache_manager.connector_loads_prefix_async()
        if loads_async is not True and loads_async is not False:
            return chunk_size
        unit = max(self.chunk_unit_size, 1)
        if loads_async:
            block = max(self.tokens_per_block, 1)
            fill = -(-max(unit, block) // unit) * unit
        else:
            fill = -(-(req.prompt_len - store_end) // unit) * unit
        if fill >= chunk_size or store_end < position + fill:
            return chunk_size
        return fill

    # ---- Shortest-uncached-first aging ----

    def _advance_ctx_srpt_clock(self, active_requests: RequestList) -> None:
        """Start a scheduling pass of the aging clock.

        A request starts waiting when it is first seen in the context state and
        leaves the table once it is no longer there.
        """
        self._ctx_srpt_pass += 1
        waiting = self._ctx_srpt_waiting_since
        arrival = self._ctx_srpt_arrival_s if self._ctx_srpt_max_wait_s > 0 else None
        if arrival is not None:
            self._ctx_srpt_now = time.monotonic()
            if self._ctx_srpt_hold_start_s is not None:
                held_s = max(0.0, self._ctx_srpt_now - self._ctx_srpt_hold_start_s)
                for request_id in arrival:
                    arrival[request_id] += held_s
                self._ctx_srpt_hold_start_s = None
        seen = set()
        keep_state = self._ctx_srpt_keep_state_value
        for req in active_requests:
            state = req.state_value
            if state == self._context_init_state_value:
                seen.add(req.py_request_id)
                waiting.setdefault(req.py_request_id, self._ctx_srpt_pass)
                if arrival is not None:
                    arrival.setdefault(req.py_request_id, self._ctx_srpt_now)
            elif keep_state is not None and state == keep_state:
                seen.add(req.py_request_id)
        if len(waiting) > len(seen):
            for request_id in [rid for rid in waiting if rid not in seen]:
                del waiting[request_id]
        if arrival is not None and len(arrival) > len(seen):
            for request_id in [rid for rid in arrival if rid not in seen]:
                del arrival[request_id]

    def _is_ctx_srpt_aged(self, req: LlmRequest) -> bool:
        if self._ctx_srpt_max_wait_passes <= 0:
            return False
        since = self._ctx_srpt_waiting_since.get(req.py_request_id)
        if since is None:
            return False
        if self._ctx_srpt_pass - since >= self._ctx_srpt_max_wait_passes:
            return True
        if self._ctx_srpt_max_wait_s > 0:
            arrived = self._ctx_srpt_arrival_s.get(req.py_request_id)
            return arrived is not None and self._ctx_srpt_now - arrived >= self._ctx_srpt_max_wait_s
        return False

    def _started_context_ids(self, requests: RequestList) -> set[int]:
        """Ids of the context requests in *requests* that have started prefilling."""
        return {
            r.py_request_id
            for r in requests
            if r.state_value == self._context_init_state_value and not r.is_first_context_chunk
        }

    def _probe_claimable_reuse(self, req: LlmRequest) -> int | None:
        """Reusable prefix depth *req* could claim, capped like its claim
        (``context_reuse_claim_limit``); None when there is nothing to probe.

        A request whose claim is capped to 0 (one computing prompt logprobs)
        reuses nothing, so it skips ``probe_context_reuse``'s radix-tree walk.
        """
        limit = self.kv_cache_manager.context_reuse_claim_limit(req)
        if limit == 0:
            return 0
        reused = self.kv_cache_manager.probe_context_reuse(req)
        if reused is None or limit is None:
            return reused
        return min(reused, limit)

    def _order_context_passes(
        self, pending_ctx: RequestList, budget: BudgetTracker
    ) -> tuple[RequestList, RequestList]:
        """Resolve policy order and dependencies before prefix planning and budget holds."""
        demotion = budget.demotion
        if self._ctx_shortest_first:
            if len(pending_ctx) > 1:
                pending_ctx = self._order_ctx_shortest_first(pending_ctx, demotion)
        elif demotion and not self._ctx_demote_before_start_only:
            pending_ctx = demotion.order_fcfs(pending_ctx)
        starved_ctx: RequestList = []
        if self._ctx_starvation_iterations is not None:
            pending_ctx, starved_ctx = self._split_starved_ctx(pending_ctx)
        if demotion and self.kv_cache_manager.can_evict:
            pending_ctx, starved_ctx = demotion.order_aged(pending_ctx, starved_ctx)
            # A continuation can take its turn first only if its cap leaves
            # room for other work and no second waiter has a reserved share.
            limit = self._context_chunk_limit()
            if (
                len(starved_ctx) == 1
                and limit is not None
                and budget.remaining_tokens is not None
                and limit < budget.remaining_tokens
                and starved_ctx[0].py_request_id in self._ctx_demote_released
                and starved_ctx[0].py_request_id in demotion.holders
            ):
                pending_ctx = starved_ctx + pending_ctx
                starved_ctx = []
        # After any reordering: pre-grown requests go first in each pass so no
        # other request takes the budget their replay needs (stable sort).
        if self._swa_scratch_reuse:
            pending_ctx, starved_ctx = (
                sorted(
                    reqs,
                    key=lambda r: (
                        not (
                            r.state_value == self._context_init_state_value
                            and self._pregrown_context_tokens(r) > 0
                        )
                    ),
                )
                for reqs in (pending_ctx, starved_ctx)
            )
        if (
            demotion
            and demotion.holders
            and self._ctx_shortest_first
            and self.kv_cache_manager.can_evict
            and (self._ctx_srpt_aged_slots or self._ctx_starvation_iterations is not None)
            and any(r.state_value != self._context_init_state_value for r in pending_ctx)
        ):
            self._promote_mixed_prerequisite(pending_ctx, demotion, budget)
        return pending_ctx, starved_ctx

    def _promote_mixed_prerequisite(
        self, pending: RequestList, demotion: _ContextDemotionPass, budget: BudgetTracker
    ) -> None:
        """A mixed queue keeps encoder positions and the mandatory replay prefix."""
        holders = {demotion.domain(r): r for r in reversed(demotion.holders.values())}
        seats = budget.max_num_requests - budget.num_requests
        start = 0
        remaining = budget.remaining_tokens
        for pos, req in enumerate(pending):
            if (
                req.state_value == self._encoder_init_state_value
                and remaining is not None
                and not self._swa_scratch_reuse
                and req.lora_task_id is None
                and req.encoder_output_len <= remaining
            ):
                remaining -= req.encoder_output_len
            if req.state_value != self._context_init_state_value or not req.is_first_context_chunk:
                continue
            since = req.py_ctx_sched_since_iter
            if not self._is_ctx_srpt_aged(req) and not (
                self._ctx_starvation_iterations is not None
                and since is not None
                and self._sched_iter - since > self._ctx_starvation_iterations
            ):
                continue
            if self.kv_cache_manager.completion_admission_blocked(req):
                continue
            if pos < seats and demotion.can_finish(req, remaining, self._context_chunk_limit()):
                # Keep earlier finishers ahead of a borrowed turn. Later
                # arrivals cannot consume the blocked waiter's whole budget.
                start = pos + 1
                continue
            holder = holders.get(demotion.domain(req))
            if holder is None:
                continue
            demotion.reserve(req, req.py_request_id)
            end = next(i for i, other in enumerate(pending) if other is holder)
            replay = self._pregrown_context_tokens(holder) > 0
            carry = holder
            for i in range(start, end + 1):
                other = pending[i]
                if other.state_value != self._context_init_state_value:
                    continue
                if (self._pregrown_context_tokens(other) > 0) == replay:
                    pending[i], carry = carry, other
            return

    def _order_ctx_shortest_first(
        self, pending_ctx: RequestList, demotion: _ContextDemotionPass | None = None
    ) -> RequestList:
        """Order context requests by uncached prompt tokens, fewest first.

        The sort is stable, so requests with equal counts keep their arrival
        order. A list with encoder requests keeps arrival order.
        """
        if any(req.state_value != self._context_init_state_value for req in pending_ctx):
            return pending_ctx
        slots = self._ctx_srpt_aged_slots
        if slots > 0:
            # Aged requests (see _is_ctx_srpt_aged) are not probed. The first ``slots`` of them
            # go first, started ones before unstarted ones, then in arrival order; the others
            # follow every unaged one, so they take the budget the shortest-first requests leave.
            aged = []
            fresh = []
            for pos, req in enumerate(pending_ctx):
                if self._is_ctx_srpt_aged(req):
                    aged.append((0 if not req.is_first_context_chunk else 1, pos, req))
                else:
                    fresh.append(((self._uncached_tokens(req), pos), req))
            aged.sort(key=lambda item: item[:2])
            fresh.sort(key=lambda item: item[0])
            promoted = [req for _, _, req in aged[:slots]]
            tail = [req for _, _, req in aged[slots:]]
            if demotion and demotion.holders and aged and self.kv_cache_manager.can_evict:
                blocked = self.kv_cache_manager.completion_admission_blocked
                demotion.promoted = [req for req in promoted if not blocked(req)]
                # When a continuation uses the promotion, an aged starter
                # must not lose the released pages to a replacement partial.
                occupied = {demotion.domain(r) for r in demotion.holders.values()}
                for req in tail:
                    if not req.is_first_context_chunk or blocked(req):
                        continue
                    domain = demotion.domain(req)
                    if domain in occupied:
                        demotion.draining.add(domain)
                        demotion.priority.add(req.py_request_id)
                    else:
                        demotion.alternates.setdefault(domain, req)
            return promoted + [req for _, req in fresh] + tail
        keyed = sorted(
            ((self._uncached_tokens(req), pos, req) for pos, req in enumerate(pending_ctx)),
            key=lambda item: item[:2],
        )
        return [req for _, _, req in keyed]

    def _prefer_aged_partial(
        self, queue: RequestList, index: int, budget: BudgetTracker, eligible_left: int | None
    ) -> LlmRequest:
        """Offer a partial start to an older waiter only in the same idle domain."""
        req = queue[index]
        demotion = budget.demotion
        assert demotion is not None
        domain = demotion.domain(req)
        older = demotion.alternates.get(domain)
        if older is None or not req.is_first_context_chunk:
            return req
        if req is older:
            del demotion.alternates[domain]
            return req
        if any(req is winner for winner in demotion.promoted):
            return req
        if not self._has_context_chunk_budget(budget, older) or not self._ctx_chunk_cap_applies(
            older
        ):
            return req
        if not self._ctx_chunk_cap_applies(req):
            return req
        limit = self._context_chunk_limit()
        available = budget.remaining_tokens
        if budget.ctx_cost_pass is not None:
            cost_cap = self._ctx_cost_chunk_cap(req, budget, None)
            if cost_cap is not None:
                limit = min(limit, cost_cap) if limit is not None else cost_cap
        if eligible_left is not None:
            cap = self._ctx_chunk_cap_for_share(available, eligible_left)
            if cap is not None:
                limit = min(limit, cap) if limit else cap
        if limit is not None:
            available = min(available, limit) if available is not None else limit
        if available is None:
            return req
        uncached = self._uncached_tokens(req)
        if uncached <= available:
            return req
        # Keep a finishing image even if it spans the soft cap. A cut in
        # the text before that image still starts an ordinary partial.
        if budget.can_fit_tokens(uncached) and self._has_indivisible_context_unit(req):
            unit = max(self.chunk_unit_size, 1)
            position = req.context_current_position + req.context_remaining_length - uncached
            if (
                self._holds_context_cache(req)
                or self.kv_cache_manager.kv_connector_manager is not None
                or self.chunking_policy == ContextChunkingPolicy.FORCE_CHUNK
                or position % unit
            ):
                return req
            if (
                self._align_chunk_to_mm_block(
                    req,
                    available // unit * unit,
                    budget.remaining_tokens,
                    uncached,
                    limit=self._context_chunk_limit(),
                    position=position,
                )
                >= uncached
            ):
                return req
        # Only the pending pass can lend a seat. A funded waiter and a
        # mandatory replay keep their existing positions and budgets.
        # A reserved waiter is absent from this queue. Search only once.
        del demotion.alternates[domain]
        for pos in range(index + 1, len(queue)):
            other = queue[pos]
            if other is older:
                queue.insert(index, queue.pop(pos))
                return older
            if demotion.domain(other) == domain and any(other is r for r in demotion.promoted):
                break
        return req

    def _split_starved_ctx(self, pending_ctx: RequestList) -> tuple[RequestList, RequestList]:
        """Split off requests pending beyond the starvation limit: ``(others, starved)``, oldest first.

        Stamps each request with the scheduler iteration it was first seen. Nothing is split off
        with a single pending request or with encoder requests in the list.
        """
        now = self._sched_iter
        starved = []
        for req in pending_ctx:
            if req.py_ctx_sched_since_iter is None:
                req.py_ctx_sched_since_iter = now
            elif now - req.py_ctx_sched_since_iter > self._ctx_starvation_iterations:
                # Keep its age, but leave the admission waiter the slots, tokens
                # and prefill turn it needs to open the gate.
                if not self.kv_cache_manager.completion_admission_blocked(req):
                    starved.append(req)
        if (
            not starved
            or len(pending_ctx) < 2
            or any(req.state_value != self._context_init_state_value for req in pending_ctx)
        ):
            return pending_ctx, []
        starved.sort(key=lambda req: req.py_ctx_sched_since_iter)
        starved_ids = {id(req) for req in starved}
        return [req for req in pending_ctx if id(req) not in starved_ids], starved

    def _starved_ctx_shares(self, starved_ctx: RequestList, budget: BudgetTracker) -> list[int]:
        """First share of each starved request, oldest first, within the budget.

        Atomic replays need their entire chunk. A regular share is up to a quarter
        of max_num_tokens but at least one chunk unit, in whole chunk
        units unless it ends the prompt, so an older request is never left a share too small to
        run a chunk while a younger one runs.
        """
        if not starved_ctx:
            return []
        unit = self.chunk_unit_size
        cap = max(self._starved_ctx_tokens // unit * unit, unit)
        shares = []
        left = budget.remaining_tokens
        for req in starved_ctx:
            # A partial share cannot advance an atomic replay. Give the oldest
            # one its full charge or leave the budget for another request.
            replay = (
                req.context_remaining_length
                if req.py_csa2_remote_tail_mode == "destination"
                else self._pregrown_context_tokens(req)
            )
            if replay:
                if replay == req.context_remaining_length:
                    replay += get_draft_token_length(req)
                share = replay if replay <= left else 0
                shares.append(share)
                left -= share
                continue
            # The store estimate may cover all but a token, which would leave a share too
            # small to run a chunk.
            uncached = self._uncached_tokens(req, local_only=True)
            share = max(0, min(uncached, cap, left))
            # A capped continuation may not reach its draft-bearing final chunk.
            if (
                self._ctx_req_chunk_cap_active
                and not req.is_first_context_chunk
                and self.chunking_policy != ContextChunkingPolicy.FORCE_CHUNK
                and not isinstance(getattr(req, "py_multimodal_data", None), dict)
                and self._ctx_chunk_cap_applies(req)
                and self.kv_cache_manager.context_replay_tokens(req) is None
            ):
                limit = self._context_chunk_limit()
                if limit is not None:
                    share = min(share, limit)
            if share < uncached:
                share = share // unit * unit
            if (
                share
                and self._ctx_demote_max_iters
                and self._ctx_demote_uncached_tokens
                and not budget.requests_full
                and isinstance(getattr(req, "py_multimodal_data", None), dict)
            ):
                # A known cursor uses the same cap as admission. Keep enough
                # sizing budget to reproduce a snap-down, even if it dispatches
                # fewer tokens. A tentative prefix can still move the boundary.
                known_cursor = not req.is_first_context_chunk or (
                    self._reuse_probes.get(req.py_request_id) == 0
                    and self.draft_kv_cache_manager is None
                    and not self._ctx_store_aware
                )
                limit = (
                    self._context_chunk_limit()
                    if known_cursor and self._ctx_chunk_cap_applies(req)
                    else None
                )
                if limit is not None:
                    share = min(share, limit)
                    if share < uncached:
                        share = share // unit * unit
                share = max(
                    share,
                    self._align_chunk_to_mm_block(
                        req,
                        share,
                        left,
                        uncached,
                        limit=limit,
                        position=req.context_current_position
                        + req.context_remaining_length
                        - uncached,
                    ),
                )
            if share and share == uncached:
                # The final chunk also pays for the draft. Leave the budget
                # available to the next waiter if this chunk cannot fit.
                charge = share + get_draft_token_length(req)
                if charge <= left:
                    share = charge
                elif (
                    req.is_first_context_chunk
                    and self._joint_draft_manager is not None
                    and self._reuse_probes.get(req.py_request_id)
                    and self.max_num_tokens is not None
                    and charge <= self.max_num_tokens
                ):
                    # A shallower common match may leave a non-final chunk.
                    # Admission still enforces the actual draft charge.
                    share = share // unit * unit
                else:
                    share = 0
            shares.append(share)
            left -= share
        return shares

    # ---- Prefix-aware skip ----

    _MAX_UNPAID_PREFIX_KEYS = 4096

    def _deferral_paid(self, key, context_init_ids) -> bool:
        """Whether deferring behind the contributor of ``key`` can still be repaid by a reuse hit.

        The skip assumes the contributor commits ``key`` while it runs, so the deferred duplicate
        matches it on the next pass. When a request contributed ``key`` on the previous schedule,
        has since left the context phase, and ``key`` is still the first new block of a
        duplicate, the block was not committed by that context step (e.g. the block reaches into
        the tokens the request recomputes or reads ahead, so it is only filled during generation)
        and every further deferral is pure delay: with n samples of one prompt this admitted one
        sample per prompt per iteration. Such keys stop deferring.
        """
        if key in self._unpaid_prefix_keys:
            return False
        contributor = self._prev_first_chunk_contributors.get(key)
        if contributor is not None and contributor not in context_init_ids:
            if len(self._unpaid_prefix_keys) >= self._MAX_UNPAID_PREFIX_KEYS:
                self._unpaid_prefix_keys.pop(next(iter(self._unpaid_prefix_keys)))
            self._unpaid_prefix_keys[key] = None
            return False
        return True

    def _is_prefix_skip_candidate(self, req: LlmRequest) -> bool:
        """Whether *req* may be deferred in favour of a duplicate prefix.

        Only first-chunk context requests whose reuse claim is not capped to 0:
        a request already mid-prefill cannot be skipped, a request that cannot
        claim any prefix reuse (such as one computing prompt logprobs or a full
        re-prefill tail) cannot benefit from waiting for another request to
        commit a block, and an encoder request contributes to the cross pool,
        which the skip deliberately leaves alone.
        """
        return (
            req.state_value == self._context_init_state_value
            and req.is_first_context_chunk
            and self.kv_cache_manager.context_reuse_claim_limit(req) != 0
        )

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
            and req.request_id in inflight_request_ids
            and self.kv_cache_manager.context_reuse_claim_limit(req) != 0
        ]
        if not in_flight and num_candidates < 2:
            # A lone candidate with nothing running can still be deferred behind
            # a pending chunk continuation that cannot itself be skipped.
            has_pending_continuation = any(
                req.state_value == self._context_init_state_value
                and not req.is_first_context_chunk
                and self.kv_cache_manager.context_reuse_claim_limit(req) != 0
                for req in pending_ctx
            )
            if not has_pending_continuation:
                return None
        contributed = set()
        for req in in_flight:
            key = self.kv_cache_manager.probe_first_new_block_key(req)
            if key is not None:
                contributed.add(key)
        return contributed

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

    def _admit_gen_init(
        self,
        req: LlmRequest,
        budget: BudgetTracker,
        candidates: RequestList,
        gate: "DisaggTransferAdmissionGate | None",
        active_requests: RequestList,
    ) -> ScheduleAction:
        """Apply the receive limits once, after the scheduler selects the phase."""
        if budget.peft_waiting and req.lora_task_id is not None:
            return ScheduleAction.SKIP
        if (
            self.max_gen_init_admissions_per_pass is not None
            and len(candidates) >= self.max_gen_init_admissions_per_pass
        ):
            self._num_gen_init_cap_holds += 1
            return ScheduleAction.SKIP
        peft_pages = budget.peft_pages_needed(req)
        if peft_pages is None:
            budget.gen_admission_blocked = True
            if self.enable_recompute_pause:
                return ScheduleAction.STOP
            # Let adapter owners finish before admitting more users of the slot.
            budget.peft_waiting = True
            return ScheduleAction.SKIP

        if gate is not None and gate.closed:
            # FCFS would revert this allocation. Keep its PEFT charge for the rest of the pass.
            gate.num_skipped += 1
            self._num_gen_init_transfer_budget_holds += 1
            action = ScheduleAction.SKIP
        else:
            if (
                budget.receiver_active is not None
                and (budget.receiver_active or candidates)
                and self._new_gen_init(req)
                and not self._context_prompts_fit([*(budget.local_prefills or ()), req])
            ):
                return ScheduleAction.SKIP
            if budget.regular_attempts == 0:
                if budget.prefetch_closed:
                    return ScheduleAction.SKIP
                action = self._try_prefetch(req, budget, active_requests)
            else:
                # A failed regular attempt must not lend its seat to a surplus receive.
                if budget.regular_attempts is not None:
                    budget.regular_attempts -= 1
                action, _ = self._try_schedule_disagg_gen_init(req, budget)
            if action is not ScheduleAction.SCHEDULED:
                budget.prefetch_closed = True
                return action
            candidates.append(req)
            if gate is not None:
                gate.observe_candidate(req)
        if peft_pages > 0:
            budget.commit_peft(req, peft_pages)
        return action

    def _try_schedule_disagg_gen_init(
        self, req: LlmRequest, budget: BudgetTracker | None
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
        from ..kv_cache.kv_cache_manager_v2 import CompletionCapacityError

        try:
            prepared = self.kv_cache_manager.prepare_disagg_gen_init(req)
            flush = getattr(self.kv_cache_manager, "flush_deferred_closes", None)
            if not prepared and flush is not None and flush():
                self._reclaimed_pages = True
                prepared = self.kv_cache_manager.prepare_disagg_gen_init(req)
        except CompletionCapacityError as error:
            self._reject_request(req, str(error))
            return ScheduleAction.SKIP, 0
        except RemoteMemError as error:
            # Its prefix match resumed pages a failed remote cache level took with it: drop the match, and the next
            # pass matches again without them.
            self._lost_kv_error = error
            return self._on_lost_kv_cache(req, set(), []), 0
        if not prepared:
            # Waiting transfers can fill admission while a paused decode could run on its
            # current page. Keep trying other transfers and leave decode retry IDs alone.
            if budget is not None:
                budget.gen_admission_blocked = True
            if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
                disagg_diagnostics.emit_kv_admission_result(
                    req, self.kv_cache_manager, admitted=False
                )
            logger.debug("prepare_disagg_gen_init failed for request %s", req.py_request_id)
            # A failed resize can still own a matched prefix that running decodes need.
            if self._prefetch_batch_size and self._holds_context_cache(req):
                self.release_context_admission(req)
            return ScheduleAction.SKIP, 0
        return ScheduleAction.SCHEDULED, 0

    def _snapshot_gpu_can_resume(self) -> bool:
        """Return cached Phase-2 fresh-cache resume availability across target and draft pools.

        Keeps the cached answer within the current Phase-2 pass across skipped fresh first
        chunks and consecutive failed fresh first-chunk prepares; cleared when the pressure
        latch drops, on any other scheduling attempt, on ``RemoteMemError``, and at pass
        boundaries.
        """
        cached = self._phase2_gpu_can_resume
        if cached is not None:
            return cached
        can_resume = bool(self.kv_cache_manager.can_resume_fresh_cache())
        draft_mgr = self.draft_kv_cache_manager
        if can_resume and draft_mgr is not None and draft_mgr is not self.kv_cache_manager:
            can_resume = bool(draft_mgr.can_resume_fresh_cache())
        self._phase2_gpu_can_resume = can_resume
        return can_resume

    def _try_schedule_context(
        self,
        req: LlmRequest,
        budget: BudgetTracker,
        preempt_for_pages: Callable[[LlmRequest], bool],
        token_cap: Optional[int] = None,
    ) -> tuple[ScheduleAction, int, bool]:
        """Try to schedule a context request (chunked or non-chunked).

        Returns ``(action, tokens, chunking_flag)``.  *tokens* and
        *chunking_flag* are meaningful only when *action* is ``SCHEDULED``.
        *token_cap* limits the chunk below the budget left (chunked only).

        Source reservations advance the prefix before budget checks. Destination
        pages are allocated here; loads are accepted after the final batch trims.
        A loading request remains outside the schedulable state range.

        On a disaggregated server without an eviction tier whose connector
        declares `requires_completion_reservation`, or whose
        `kv_cache_config.enable_disagg_completion_reservation` is set, a
        connector first chunk can be deferred for completion headroom; the
        rollback below also drops its bound.

        After a fresh first chunk fails preparation above ``max_util_for_resume``,
        later fresh first chunks skip (chunked) or stop (non-chunked) until GPU
        utilization drops.
        """
        first_chunk = req.is_first_context_chunk
        fresh_first_chunk = (
            first_chunk
            and not self._holds_context_cache(req)
            and not self.has_cp_helix
            and self.kv_cache_manager.dkv is None
        )
        if fresh_first_chunk and self._gpu_resume_pressure:
            if self.kv_cache_manager.completion_admission_blocked(req):
                return ScheduleAction.SKIP, 0, False
            if not self._snapshot_gpu_can_resume():
                logger.debug(
                    "Context request %s waits for GPU room: utilization above max_util_for_resume",
                    req.py_request_id,
                )
                return (
                    ScheduleAction.SKIP if self.chunking_enabled else ScheduleAction.STOP,
                    0,
                    False,
                )
            self._gpu_resume_pressure = False
            self._phase2_gpu_can_resume = None
        self._ctx_prepare_failed = False
        self._oop_gate_fail_kind = None
        gate = False
        if self.chunking_enabled:
            if (
                self._ctx_shortest_first
                and first_chunk
                and not self._holds_context_cache(req)
                and not self._first_chunk_fits_budget(req, budget, token_cap)
            ):
                # Nothing is claimed yet, so there is nothing to release.
                return ScheduleAction.SKIP, 0, False
            gate = self._oop_gate_track
            if gate:
                # Replay a failed first chunk's outcome while nothing it needs changed.
                gated = self._oop_gate_check(req, budget, preempt_for_pages, token_cap)
                if gated is not None:
                    if budget.kv_refusals is not None:
                        budget.kv_refusals.append(req)
                    return gated, 0, False
                self._oop_gate_fail_kind = None
            result = self._try_schedule_context_chunked(
                req, budget, preempt_for_pages, token_cap, budget.demotion
            )
        else:
            result = self._try_schedule_context_full(req, budget, preempt_for_pages)

        # A failed fresh first chunk frees its caches below, so GPU utilization is no
        # higher after it: keep the answer read after the previous such failure, and
        # drop it after any other attempt.
        if not (fresh_first_chunk and self._ctx_prepare_failed):
            self._phase2_gpu_can_resume = None
        if first_chunk and result[0] is not ScheduleAction.SCHEDULED:
            # Failed admission must not retain prefix-reuse holds. Suspension
            # alone cannot release them when the last cache tier is full.
            self.release_context_admission(req)
            if fresh_first_chunk and self._ctx_prepare_failed:
                if not self._snapshot_gpu_can_resume():
                    self._gpu_resume_pressure = True

        if gate:
            # After the release: the recorded page counts include what it gave back.
            self._oop_gate_record(req, first_chunk, result[0], budget, token_cap)
        return result

    def _can_preempt_ctx_for_pages(self) -> bool:
        """Return True if a context resize failure can trigger preemption."""
        if self._guarantees_completion or self.has_cp_helix:
            return False
        if self.kv_cache_manager.has_cache_tier_below_gpu:
            return False
        return bool(self.enable_recompute_pause or self._ctx_only_preempt)

    def _effective_ctx_chunk_limit(
        self,
        req: LlmRequest,
        budget: BudgetTracker,
        token_cap: Optional[int] = None,
        *,
        replay_tokens: int = 0,
        position: Optional[int] = None,
    ) -> Optional[int]:
        """Return the active upper bound on *req*'s next chunk size, or None when uncapped."""
        limit = budget.remaining_tokens
        if token_cap is not None:
            limit = token_cap if limit is None else min(limit, token_cap)
        if limit is not None:
            limit -= replay_tokens
        if self.max_context_length is not None:
            max_new = self.max_context_length - replay_tokens
            limit = max_new if limit is None else min(limit, max_new)
        if self._ctx_chunk_cap_applies(req):
            req_cap = self._context_chunk_limit()
            if req_cap is not None:
                limit = req_cap if limit is None else min(limit, req_cap)
            if self._ctx_chunk_cap_this_pass is not None:
                limit = (
                    self._ctx_chunk_cap_this_pass
                    if limit is None
                    else min(limit, self._ctx_chunk_cap_this_pass)
                )
            cost_cap = self._ctx_cost_chunk_cap(req, budget, token_cap, position=position)
            if cost_cap is not None:
                limit = cost_cap if limit is None else min(limit, cost_cap)
        return limit

    def _build_context_preflight_spec(
        self,
        req: LlmRequest,
        budget: BudgetTracker,
        token_cap: Optional[int],
        *,
        remaining_budget: Optional[int],
        pre_prepare_remaining: int,
        force_chunk: bool,
        draft_len: int,
        demotion: _ContextDemotionPass | None = None,
    ) -> Optional["_ContextPreflightSpec"]:
        """Build a chunk-sizing spec for first-chunk cold-prefix preflight, or return None.

        Honors remaining token budget, ``token_cap``, ``max_context_length``, per-request
        and per-pass chunk caps, block alignment, and ``context_chunk_cost_policy``.
        Returns None when chunk size can change after prepare (``FORCE_CHUNK``, decoder
        hold, non-async context fill, unverified short, bidirectional MM, pre-grown SWA
        replay, or remote tail modes).
        """
        from ..kv_cache.kv_cache_manager_v2 import _ContextPreflightSpec

        if (
            not req.is_first_context_chunk
            or force_chunk
            or self._ctx_decoder_hold_window
            or (demotion is not None and req.py_request_id in demotion.unverified_short)
            or getattr(req, "py_csa2_remote_tail_mode", None) is not None
            or self._pregrown_context_tokens(req) > 0
        ):
            return None
        if self._ctx_fill and self.kv_cache_manager.connector_loads_prefix_async() is not True:
            return None
        mm_data = getattr(req, "py_multimodal_data", None)
        if isinstance(mm_data, dict) and mm_data.get("mm_bidirectional_blocks", False):
            return None

        budget_cap = remaining_budget
        if token_cap is not None:
            budget_cap = token_cap if budget_cap is None else min(budget_cap, token_cap)
        if self.max_context_length is not None:
            budget_cap = (
                self.max_context_length
                if budget_cap is None
                else min(budget_cap, self.max_context_length)
            )
        cost_cap_fn = None
        if self._ctx_chunk_cap_applies(req):
            req_cap = self._context_chunk_limit()
            if req_cap is not None:
                budget_cap = req_cap if budget_cap is None else min(budget_cap, req_cap)
            if self._ctx_chunk_cap_this_pass is not None:
                budget_cap = (
                    self._ctx_chunk_cap_this_pass
                    if budget_cap is None
                    else min(budget_cap, self._ctx_chunk_cap_this_pass)
                )
            if self._cost_pass_for(req, budget) is not None:

                def cost_cap_fn(pos: int) -> Optional[int]:
                    return self._ctx_cost_chunk_cap(req, budget, token_cap, position=pos)

        return _ContextPreflightSpec(
            budget_cap=budget_cap,
            chunk_unit_size=self.chunk_unit_size,
            draft_len=draft_len,
            block_aligned=self._block_aligned_context_chunks,
            pre_prepare_remaining=(
                None if self.enable_prefix_aware_scheduling else pre_prepare_remaining
            ),
            cost_cap_fn=cost_cap_fn,
            can_preempt_on_resize=self._can_preempt_ctx_for_pages(),
        )

    def _consume_preflight_failure(self) -> tuple[int, int]:
        """Read and clear chunk-dependent preflight failure info from the failing manager.

        Checks ``_short_manager`` first, then target and joint draft pools.
        Returns ``(failed_chunk_tokens, failed_position)``, or ``(0, 0)`` for
        unconditional prepare/resume failures.
        """
        from ..kv_cache.kv_cache_manager_v2 import _is_strict_int

        for mgr in (self._short_manager, self.kv_cache_manager, self._joint_draft_manager):
            if mgr is None:
                continue
            chunk = getattr(mgr, "_last_preflight_failed_chunk_tokens", None)
            pos = getattr(mgr, "_last_preflight_failed_position", None)
            if _is_strict_int(chunk) and chunk > 0:
                mgr._last_preflight_failed_chunk_tokens = None
                mgr._last_preflight_failed_position = None
                return chunk, pos if _is_strict_int(pos) and pos >= 0 else 0
        return 0, 0

    def _holds_context_cache(self, req: LlmRequest) -> bool:
        """Whether *req* holds a cache in any pool, which a failed first admission must release."""
        return any(
            manager is not None and req.py_request_id in manager.kv_cache_map
            for manager in (
                self.kv_cache_manager,
                self.draft_kv_cache_manager,
                self.cross_kv_cache_manager,
            )
        )

    def _first_chunk_fits_budget(
        self, req: LlmRequest, budget: BudgetTracker, token_cap: Optional[int]
    ) -> bool:
        """Whether a first chunk can come out non-empty, decided before preparation claims its prefix.

        No chunk comes out when a starved request's token_cap leaves no budget, or under FORCE_CHUNK
        when a leftover below chunk_unit_size reaches neither the next snapshot point nor the prompt
        end; the claim's end is estimated with the reuse probe (_uncached_tokens).
        """
        remaining = budget.remaining_tokens
        if remaining is None:
            return True
        if token_cap is not None:
            remaining = min(remaining, token_cap)
        if remaining <= 0:
            return False
        if (
            self.chunking_policy != ContextChunkingPolicy.FORCE_CHUNK
            or remaining >= self.chunk_unit_size
        ):
            return True
        pos = (
            req.context_current_position + req.context_remaining_length - self._uncached_tokens(req)
        )
        next_point = min(
            (point for point in req.expect_snapshot_points if point > pos),
            default=req.prompt_len,
        )
        return min(next_point, req.prompt_len) - pos <= remaining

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

    def _reject_request(self, req: LlmRequest, message: str) -> None:
        """Hand *req* to the executor to fail alone (``take_lost_kv_requests``); other requests keep scheduling.

        Lock-step peers reject the same request: its completion capacity follows from the GPU quota, which
        ``KVCacheManagerV2`` min-reduces across ranks at construction, and from padding allocations those peers make
        alike. A failed remote cache level, by contrast, is seen by one rank only (``_on_lost_kv_cache``).
        """
        logger.error(f"[V2Scheduler] Failing request {req.py_request_id}: {message}")
        if all(rejected is not req for rejected, _ in self._lost_kv_requests):
            self._lost_kv_requests = (*self._lost_kv_requests, (req, message))

    def _report_completion_shortfall(self, req: LlmRequest, allocation: str) -> None:
        """Log an allocation the completion ledger should have left room for."""
        logger.error_once(
            f"[V2Scheduler] GUARANTEED_NO_EVICT: request {req.py_request_id} could not "
            f"allocate {allocation} although the completion ledger admitted it "
            f"({self.kv_cache_manager.completion_shortfall(req)}); it waits instead of "
            "evicting a request",
            key=f"completion_shortfall:{req.py_request_id}",
        )

    def _defer_for_completion_headroom(self, req: LlmRequest) -> bool:
        """Whether a completion ledger holds `req` back, rejecting it if it can never fit.

        The manager decides whether a ledger applies: GUARANTEED_NO_EVICT's or
        the disaggregated completion reservation.
        """
        from ..kv_cache.kv_cache_manager_v2 import CompletionCapacityError

        try:
            if self.kv_cache_manager.reserve_context_completion(req):
                return False
        except CompletionCapacityError as error:
            # Padding allocations shrank the idle capacity below what the request needs: it can never be admitted.
            self._reject_request(req, str(error))
            return True
        logger.debug(
            "Deferring context request %s: admitted requests hold the completion headroom",
            req.py_request_id,
        )
        return True

    def _try_schedule_context_full(
        self,
        req: LlmRequest,
        budget: BudgetTracker,
        preempt_for_pages: Callable[[LlmRequest], bool],
    ) -> tuple[ScheduleAction, int, bool]:
        """Try to schedule a non-chunked context request.

        Returns ``(action, tokens, chunking_flag)``.
        """
        if self.kv_cache_manager.completion_admission_blocked(req):
            return ScheduleAction.SKIP, 0, False
        pre_prepare_context_tokens = req.context_remaining_length
        draft_len = get_draft_token_length(req)
        req_tokens = pre_prepare_context_tokens + draft_len
        if not self.enable_prefix_aware_scheduling:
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
        from ..kv_cache.kv_cache_manager_v2 import _ContextPreflightSpec

        preflight_spec = (
            _ContextPreflightSpec(
                budget_cap=None,
                chunk_unit_size=0,
                draft_len=draft_len,
                can_preempt_on_resize=self._can_preempt_ctx_for_pages(),
            )
            if req.is_first_context_chunk and getattr(req, "py_csa2_remote_tail_mode", None) is None
            else None
        )
        if not self._prepare_context_pair_with_preflight(req, preflight_spec, include_draft=False):
            preflight_chunk, _ = self._consume_preflight_failure()
            if preflight_chunk > 0 and self._snapshot_gpu_can_resume():
                if self.enable_prefix_aware_scheduling and not budget.can_fit_tokens(
                    preflight_chunk + draft_len
                ):
                    return ScheduleAction.STOP, 0, False
                logger.debug(
                    f"prepare_context preflight rejected resize for context request {req.py_request_id}"
                )
                return ScheduleAction.SKIP, 0, False
            self._ctx_prepare_failed = True
            if budget.kv_refusals is not None:
                budget.kv_refusals.append(req)
            logger.debug(f"prepare_context failed for context request {req.py_request_id}")
            self._preempt_for_resume(req, preempt_for_pages)
            return ScheduleAction.STOP, 0, False

        context_tokens = req.context_remaining_length
        recovery_rows = self.kv_cache_manager.context_replay_tokens(req)
        replay_tokens = recovery_rows or 0
        if replay_tokens > 0 and self._adp_cap_held_tokens > 0:
            self._release_adp_cap_if_held(budget)
        if self.enable_prefix_aware_scheduling or recovery_rows is not None:
            req_tokens = context_tokens + replay_tokens + draft_len

            if not budget.can_fit_tokens(req_tokens):
                return ScheduleAction.STOP, 0, False

            assert (
                self.max_context_length is None
                or context_tokens + replay_tokens <= self.max_context_length
            ), f"Context tokens ({context_tokens}) exceeds limit ({self.max_context_length})"

        # V2 resizes KV cache directly in the scheduler (no separate
        # prepareResources for main cache), so include draft tokens.
        req.context_chunk_size = context_tokens
        if self._defer_for_completion_headroom(req):
            return ScheduleAction.SKIP, 0, False
        if budget.competing_prompts is not None and self._would_block_receiver(req, budget):
            return ScheduleAction.SKIP, 0, False
        if not self._try_allocate_context(req, context_tokens + draft_len):
            if budget.kv_refusals is not None:
                budget.kv_refusals.append(req)
            # Out of pages. Give up one started request so this one can
            # proceed, and retry next iteration: a failed resize leaves a
            # first chunk suspended, so the retry has to go back through
            # prepare_context to resume it.
            if preempt_for_pages(req):
                return ScheduleAction.STOP, 0, False
            return ScheduleAction.SKIP, 0, False

        cross_action = self._try_schedule_cross_context(req)
        if cross_action is not ScheduleAction.SCHEDULED:
            self._suspend_request(req)
            return cross_action, 0, False

        return ScheduleAction.SCHEDULED, req_tokens, False

    def _context_chunk_limit(self) -> int | None:
        """Per-request prompt-token cap for this pass, or None when inactive."""
        if not self._ctx_req_chunk_cap_active:
            return None
        return max(self._ctx_req_chunk_cap, self.chunk_unit_size)

    def _chunk_exceeds_limits(
        self,
        req: LlmRequest,
        budget: BudgetTracker,
        token_cap: int | None,
        chunk: int,
        replay: int = 0,
    ) -> bool:
        """Replay consumes the batch budget, but only new tokens count toward chunk caps."""
        if not budget.can_fit_tokens(chunk + replay) or (
            token_cap is not None and token_cap < chunk + replay
        ):
            return True
        limit = self._context_chunk_limit()
        cap = self._ctx_chunk_cap_this_pass
        return (
            (limit is not None and limit < chunk) or (cap is not None and cap < chunk)
        ) and self._ctx_chunk_cap_applies(req)

    def _cost_pass_for(
        self, req: Optional[LlmRequest], budget: BudgetTracker
    ) -> Optional["ContextChunkCostPass"]:
        """Return the pass cost tracker when it prices *req* (context-only requests), else None."""
        cost_pass = budget.ctx_cost_pass
        if cost_pass is None:
            return None
        if req is not None and req.is_context_only_request is not True:
            return None
        return cost_pass

    def _ctx_cost_floor_applies(self, budget: BudgetTracker) -> bool:
        """Whether the scheduler's one-unit liveness floor overrides the cost policy."""
        return budget.ctx_cost_committed == 0 or self._ctx_cost_starved_share

    def _has_context_chunk_budget(
        self, budget: BudgetTracker, req: Optional[LlmRequest] = None
    ) -> bool:
        remaining = budget.remaining_tokens
        if remaining is not None and not (
            remaining > 0
            and (
                self.chunking_policy == ContextChunkingPolicy.FORCE_CHUNK
                or remaining >= self.chunk_unit_size
            )
        ):
            return False
        cost_pass = self._cost_pass_for(req, budget)
        if (
            cost_pass is not None
            and not self._ctx_cost_floor_applies(budget)
            and (req is None or self._ctx_chunk_cap_applies(req))
            and not cost_pass.has_budget(self.chunk_unit_size)
        ):
            return False
        return True

    def _ctx_cost_chunk_cap(
        self,
        req: LlmRequest,
        budget: BudgetTracker,
        token_cap: Optional[int],
        *,
        position: Optional[int] = None,
    ) -> Optional[int]:
        """Return the cost-policy chunk cap for *req*, or None when not applicable."""
        cost_pass = self._cost_pass_for(req, budget)
        if cost_pass is None or not self._ctx_chunk_cap_applies(req):
            return None
        reserved_tokens = (
            max(0, budget.remaining_tokens - token_cap)
            if token_cap is not None and budget.remaining_tokens is not None
            else 0
        )
        pos = req.context_current_position if position is None else position
        cap = cost_pass.max_chunk_tokens(pos, reserved_tokens=reserved_tokens)
        if self._ctx_cost_floor_applies(budget):
            cap = max(cap, self.chunk_unit_size)
        return cap

    def _ctx_cost_pre_prepare_fits(
        self, req: LlmRequest, budget: BudgetTracker, token_cap: Optional[int]
    ) -> bool:
        """Whether *req* can fit a non-empty cost-capped chunk before preparation claims its prefix."""
        if (
            self._cost_pass_for(req, budget) is None
            or self._ctx_cost_floor_applies(budget)
            or not self._ctx_chunk_cap_applies(req)
        ):
            return True
        remaining = req.context_remaining_length
        if remaining <= 0:
            return True
        if req.is_first_context_chunk and not self._holds_context_cache(req):
            end_pos = req.context_current_position + remaining
            pessimistic_cap = self._ctx_cost_chunk_cap(req, budget, token_cap, position=end_pos)
            if pessimistic_cap is None or pessimistic_cap >= min(self.chunk_unit_size, remaining):
                return True
            uncached = self._uncached_tokens(req, local_only=True)
            if uncached <= 0:
                return True
            pos = end_pos - uncached
        else:
            uncached = remaining
            pos = req.context_current_position
        cap = self._ctx_cost_chunk_cap(req, budget, token_cap, position=pos)
        return cap is None or cap >= min(self.chunk_unit_size, uncached)

    def _first_chunk_waits_for_budget(self, req: LlmRequest, budget: BudgetTracker) -> bool:
        """Whether a first chunk should wait for the next iteration's budget.

        FORCE_CHUNK admits a leftover below chunk_unit_size, because a started
        context can end at a snapshot point or at its end inside it. A first
        chunk learns its reuse only in prepare_context, which matches its prefix
        and resumes its pages, and a failed first chunk releases both again.
        Once another context chunk runs this iteration, the first chunk waits
        for a fresh budget unless its whole remaining prompt fits. Under
        shortest-uncached-first the uncached remainder from the reuse probe
        (_uncached_tokens) must fit instead, and a first chunk that already
        holds a cache does not wait here: only preparation releases that claim.
        """
        remaining = budget.remaining_tokens
        if not (
            self.chunking_policy == ContextChunkingPolicy.FORCE_CHUNK
            and req.state_value == self._context_init_state_value
            and req.is_first_context_chunk
            and remaining is not None
            and remaining < self.chunk_unit_size
        ):
            return False
        if not self._ctx_shortest_first:
            return req.context_remaining_length > remaining
        return self._uncached_tokens(req) > remaining and not self._holds_context_cache(req)

    def _preempt_for_resume(
        self, req: LlmRequest, preempt_for_pages: Callable[[LlmRequest], bool]
    ) -> bool:
        """Free GPU pages for a suspended mid-prefill request that could not resume.

        Under helix, bringing a suspended request's pages back can fail once
        newer requests have taken the GPU pages, for example after its pages
        moved to a tier below GPU. Like a failed resize, give up a newer
        started request so the older one is not left waiting behind it.
        """
        return self.has_cp_helix and not req.is_first_context_chunk and preempt_for_pages(req)

    def _try_schedule_context_chunked(
        self,
        req: LlmRequest,
        budget: BudgetTracker,
        preempt_for_pages: Callable[[LlmRequest], bool],
        token_cap: Optional[int] = None,
        demotion: _ContextDemotionPass | None = None,
    ) -> tuple[ScheduleAction, int, bool]:
        """FCFS interleaved chunking for a single context request.

        Returns ``(action, chunk_tokens, chunking_flag)``.

        Chunking uses implicit skip on failure (not break): a ctx that can't
        be chunked small enough is skipped, allowing subsequent gen requests
        (needing only ~1 token) to still be scheduled.
        """
        if self.kv_cache_manager.completion_admission_blocked(req):
            return ScheduleAction.SKIP, 0, False
        remaining_budget = budget.remaining_tokens
        pre_prepare_context_remaining = req.context_remaining_length
        force_chunk = self.chunking_policy == ContextChunkingPolicy.FORCE_CHUNK
        inforward_point = None
        if self._inforward_snapshot_rows:
            # A mark from an earlier pass whose batch did not run this request
            # must not outlive that pass.
            req.py_mamba_inforward_snapshot_point = None

        if not self._has_context_chunk_budget(budget, req):
            return ScheduleAction.SKIP, 0, False

        # Prepare context (create _KVCache, block reuse, resume — no resize)
        preflight_spec = self._build_context_preflight_spec(
            req,
            budget,
            token_cap,
            remaining_budget=remaining_budget,
            pre_prepare_remaining=pre_prepare_context_remaining,
            force_chunk=force_chunk,
            draft_len=get_draft_token_length(req),
            demotion=demotion,
        )
        if not self._prepare_context_pair_with_preflight(req, preflight_spec):
            self._ctx_prepare_failed = True
            if budget.kv_refusals is not None:
                budget.kv_refusals.append(req)
            logger.debug(f"prepare_context failed for chunked context request {req.py_request_id}")
            failed_chunk, failed_pos = self._consume_preflight_failure()
            if self._preempt_for_resume(req, preempt_for_pages):
                return ScheduleAction.STOP, 0, False
            # A first chunk never preempts here (_preempt_for_resume needs a started
            # request), so the retry gate replays this failure as a plain SKIP.
            # Chunk-dependent preflight rejections retain their attempted chunk size
            # and position so smaller-chunk retries are never suppressed.
            self._oop_gate_fail_kind = "prepare"
            self._oop_gate_preflight = (failed_chunk, failed_pos) if failed_chunk else None
            return ScheduleAction.SKIP, 0, False

        if demotion is not None and req.py_request_id in demotion.unverified_short:
            # Ordered as short on an estimate or cached probe. The reuse claimed
            # just now makes the remainder exact. Once per request per iteration.
            # A first chunk that is not scheduled releases its admission, so the
            # retry matches its prefix again. A starved request (token_cap set)
            # runs on the share it holds instead: deferring it would not move it,
            # and the next iteration would order it as short and defer it again.
            demotion.unverified_short.discard(req.py_request_id)
            if self._is_long_context(req):
                rid = req.py_request_id
                if self._ctx_demote_max_iters:
                    demotion.starters.add(rid)
                    if self._demote_expired(rid) or token_cap is not None:
                        demotion.priority.add(rid)
                if token_cap is None:
                    defer = demotion.waits(req) or not self._demote_expired(rid)
                else:
                    # A fixed share cannot be reinserted. A new holder on a
                    # lower tier could strand an existing one.
                    defer = self.kv_cache_manager.can_evict and demotion.waits(req)
                if defer:
                    # Keep the exact remainder across rollback so the next
                    # pass can reserve progress for the blocking holder.
                    req.py_uncached_prefill_tokens = req.context_remaining_length
                    req.py_uncached_prefill_probed = True
                    action = ScheduleAction.DEFER if token_cap is None else ScheduleAction.SKIP
                    return action, 0, False

        context_remaining = req.context_remaining_length
        # Recovery is fixed by prepare_context's normal resume, before chunk sizing.
        recovery_rows = self.kv_cache_manager.context_replay_tokens(req)
        has_recovery = recovery_rows is not None
        replay_tokens = recovery_rows or 0
        if replay_tokens > 0 and self._adp_cap_held_tokens > 0:
            released = self._release_adp_cap_if_held(budget)
            if token_cap is not None:
                token_cap += released
        remaining_budget = budget.remaining_tokens
        if token_cap is not None:
            # The chunk is sized as if only token_cap tokens were left.
            remaining_budget = (
                token_cap if remaining_budget is None else min(remaining_budget, token_cap)
            )
        if replay_tokens and self.max_context_length is not None:
            suffix_capacity = self.max_context_length - replay_tokens
            minimum_suffix = min(context_remaining, self.chunk_unit_size)
            if force_chunk:
                minimum_suffix = min(minimum_suffix, _get_forced_context_chunk_size(req))
            if suffix_capacity < minimum_suffix:
                raise ValueError(
                    "Encoder replay cannot make progress: max_num_tokens must fit "
                    f"{replay_tokens} replay tokens plus at least "
                    f"{minimum_suffix} new tokens for this suffix"
                )
        if remaining_budget is not None:
            remaining_budget -= replay_tokens
            if remaining_budget <= 0:
                return ScheduleAction.SKIP, 0, False
        hard_budget = remaining_budget
        if self.max_context_length is not None:
            max_new = self.max_context_length - replay_tokens
            hard_budget = max_new if hard_budget is None else min(hard_budget, max_new)
        # Run exactly the pre-grown chunk, or wait for a pass with enough budget;
        # a longer chunk would grow the capacity again before the history catches up.
        pregrown = self._pregrown_context_tokens(req)
        destination = req.py_csa2_remote_tail_mode == "destination"
        limit = None if pregrown > 0 or destination else self._context_chunk_limit()
        cost_position = req.context_current_position
        cost_cap = self._ctx_cost_chunk_cap(req, budget, token_cap, position=cost_position)
        if cost_cap is not None:
            if cost_cap <= 0:
                return ScheduleAction.SKIP, 0, False
            limit = cost_cap if limit is None else min(limit, cost_cap)
        sizing_budget = (
            hard_budget
            if limit is None
            else (limit if hard_budget is None else min(hard_budget, limit))
        )
        # KV tokens an asynchronously filled first chunk keeps allocated (see _ctx_fill_chunk).
        fill_alloc_tokens = 0
        if force_chunk:
            # Snapshot boundaries can be shorter than chunk_unit_size.
            assert isinstance(req.expect_snapshot_points, list)
            # With no remaining state to snapshot, avoid artificial boundaries.
            chunk_size = _get_forced_context_chunk_size(req)
            budget_context_remaining = context_remaining
            if self._inforward_snapshot_rows_left > 0 and not has_recovery:
                inforward_point = self._inforward_snapshot_point(req, chunk_size, sizing_budget)
                if inforward_point is not None:
                    chunk_size = context_remaining
        else:
            budget_context_remaining = (
                context_remaining
                if self.enable_prefix_aware_scheduling or has_recovery
                else pre_prepare_context_remaining
            )
            chunk_size = (
                min(sizing_budget, budget_context_remaining)
                if sizing_budget is not None
                else budget_context_remaining
            )
            if self._ctx_chunk_cap_this_pass is not None and self._ctx_chunk_cap_applies(req):
                chunk_size = min(chunk_size, self._ctx_chunk_cap_this_pass)
            if self._ctx_fill and req.is_first_context_chunk and not has_recovery:
                fill = self._ctx_fill_chunk(req, chunk_size)
                if (
                    fill < chunk_size
                    and self.kv_cache_manager.connector_loads_prefix_async() is True
                ):
                    # Only the budget charge shrinks: the connector resizes this allocation to
                    # fit its hit after scheduling, so the pages of the unshrunk chunk stay
                    # reserved for it and no later request can take them first.
                    fill_alloc_tokens = min(chunk_size, budget_context_remaining)
                chunk_size = fill

        if sizing_budget is not None:
            chunk_size = min(chunk_size, sizing_budget)

        # Preserve prompt ends and checkpoint boundaries. Models that support finer
        # splits still need a full chunk unit of budget to start a nonterminal chunk.
        if chunk_size < budget_context_remaining and not (
            force_chunk and _is_forced_context_chunk_boundary(req, chunk_size)
        ):
            unit = self.chunk_unit_size
            if self._block_aligned_context_chunks and chunk_size >= unit:
                unit = self.tokens_per_block
            chunk_size = (chunk_size // unit) * unit

        if pregrown > 0:
            if chunk_size < pregrown:
                return ScheduleAction.SKIP, 0, False
            chunk_size = pregrown

        if chunk_size <= 0:
            # Out of token budget rather than out of pages, so releasing pages
            # would not help; the next iteration gets a fresh budget. Not
            # suspended either, to avoid pathological suspend/resume cycles.
            return ScheduleAction.SKIP, 0, False

        # A pre-grown chunk was MM-aligned from this same position when it was
        # first sized, and either snap direction would break the exact replay.
        if pregrown == 0:
            chunk_size = self._align_chunk_to_mm_block(
                req, chunk_size, hard_budget, context_remaining, limit=limit
            )
        # Alignment returns 0 when neither snap-up nor snap-down can preserve
        # bidirectional MM attention this iteration — defer the request rather
        # than schedule a chunk that would corrupt attention. Next iteration
        # gets a fresh budget; under steady-state load this resolves quickly.
        if chunk_size <= 0:
            return ScheduleAction.SKIP, 0, False
        if destination and chunk_size < context_remaining:
            return ScheduleAction.SKIP, 0, False
        can_hold = (
            self._ctx_decoder_hold_window and not force_chunk and pregrown == 0 and not destination
        )
        if (
            demotion is not None
            and (demotion.holders or demotion.reservations or demotion.draining)
            and (chunk_size < context_remaining or (can_hold and ctx_decoder_batch.holdable(req)))
            and self._partial_prefill_waits(demotion, req)
        ):
            return ScheduleAction.SKIP, 0, False
        # Defer before the decoder hold: a held chunk is marked as held once and
        # counts as progress, neither of which a deferred request should leave.
        if self._defer_for_completion_headroom(req):
            return ScheduleAction.SKIP, 0, False
        # A pre-grown chunk replays exactly (see above), so it is never cut back.
        if can_hold:
            chunk_size = self._ctx_decoder_hold_chunk(req, chunk_size)
            if chunk_size <= 0:
                # Held whole for one pass: it keeps its prepared KV and its place in the queue,
                # as on an exhausted budget.
                return ScheduleAction.SKIP, 0, False
        budget_chunk_size = chunk_size
        # Decoder queries are a subset of these physical Encoder rows, including
        # recovery rows, so they fit the same iteration's input-token budget.
        req.context_chunk_size = min(chunk_size, context_remaining)

        # Draft tokens only matter for last chunk (budget + resize)
        chunk_tokens = budget_chunk_size + replay_tokens
        resize_tokens = req.context_chunk_size
        if pregrown == 0:
            resize_tokens = max(resize_tokens, min(fill_alloc_tokens, context_remaining))
        if req.is_last_context_chunk:
            draft_len = get_draft_token_length(req)
            if draft_len > 0:
                chunk_tokens += draft_len
                resize_tokens += draft_len

        if token_cap is not None and chunk_tokens > token_cap:
            # Last-chunk draft tokens must not consume a later reservation.
            return ScheduleAction.SKIP, 0, False

        if budget.competing_prompts is not None and self._would_block_receiver(req, budget):
            return ScheduleAction.SKIP, 0, False

        # V2 resizes KV cache directly in the scheduler, so include
        # draft tokens for last chunk.
        if not self._try_allocate_context(req, resize_tokens):
            if budget.kv_refusals is not None:
                budget.kv_refusals.append(req)
            # Out of pages, as in _try_schedule_context_full.
            if preempt_for_pages(req):
                return ScheduleAction.STOP, 0, False
            self._oop_gate_fail_kind = "alloc"
            if self._oop_gate_track:
                self._oop_gate_failed_cost = (
                    (cost_position, cost_cap) if cost_cap is not None else None
                )
                # A forced cut depends on the next checkpoint and any
                # available snapshot row, independently of the fair share.
                self._oop_gate_failed_grow = (
                    (max(budget_chunk_size, fill_alloc_tokens), replay_tokens)
                    if not force_chunk
                    else None
                )
            return ScheduleAction.SKIP, 0, False

        cross_action = self._try_schedule_cross_context(req)
        if cross_action is not ScheduleAction.SCHEDULED:
            self._suspend_request(req)
            return cross_action, 0, False

        chunking_flag = req.context_chunk_size < req.context_remaining_length

        # After the pre-grown clamp, MM alignment, allocation and cross context,
        # so a pre-grown replay is asked with its exact chunk. The query comes
        # before the in-forward snapshot point: an uncharged chunk parks and
        # skips this forward, so it must not use a staging row.
        if self._admission_pass_active and self._query_connector_and_waive_charge(
            req, budget, chunk_tokens
        ):
            return ScheduleAction.SCHEDULED, 0, chunking_flag

        if inforward_point is not None and req.context_chunk_size == context_remaining:
            req.py_mamba_inforward_snapshot_point = inforward_point
            self._inforward_snapshot_rows_left -= 1
        return ScheduleAction.SCHEDULED, chunk_tokens, chunking_flag

    def _inforward_snapshot_point(
        self, req: LlmRequest, chunk_size: int, remaining_budget: Optional[int]
    ) -> Optional[int]:
        """The snapshot point P a forced chunk ends at, if the chunk can run through the prompt end instead.

        The GDN layers then record the state at P inside the forward
        (the GDN cache manager's in-forward snapshots), which saves the extra
        context iteration of the short tail [P, prompt end).
        """
        manager: "InforwardSnapshotHost" = self.kv_cache_manager
        pos = req.context_current_position
        point = pos + chunk_size
        end = req.prompt_len
        points = req.expect_snapshot_points
        if not points or point != points[-1] or not point < end:
            return None
        if pos + req.context_remaining_length != end:
            return None
        if (
            end - point > manager.inforward_snapshot_max_tail
            or point - pos < manager.inforward_snapshot_min_main
        ):
            return None
        if remaining_budget is not None and end - pos > remaining_budget:
            return None
        if self.max_context_length is not None and end - pos > self.max_context_length:
            return None
        mm_data = getattr(req, "py_multimodal_data", None)
        if isinstance(mm_data, dict) and mm_data.get("mm_bidirectional_blocks", False):
            return None
        return point

    def _query_connector_and_waive_charge(
        self, req: LlmRequest, budget: BudgetTracker, chunk_tokens: int
    ) -> bool:
        """Ask the connector at admission, book the offer's pages and decide the chunk's charge.

        The scheduler asks every scheduled first chunk here, once it has sized
        the chunk and allocated its pages. It asks a request dropped before
        `prepare_resources` again on its next pass, as `supports_admission_query`
        allows. `KVCacheManagerV2.cover_admission_offer` books the pages for an
        offer that moves the chunk past its sized end. It does not book them
        under SWA scratch reuse or with a sliding-window layer group, where
        `prepare_resources` grows them. When the KV cache cannot cover them, the
        scheduler still admits the chunk in this pass. `prepare_resources` then
        tries the grow again and otherwise takes only the whole blocks that the
        chunk's pages hold.

        The executor removes a parked request from the batch before the forward
        pass, so the scheduler waives only its token charge. It admits at most
        `max_uncharged_parks` requests per pass uncharged, and only chunks of at
        least two blocks. A synchronous or miss answer does not count. Past the
        cap, a request that parks keeps the normal charge.

        Args:
            req: The context request just allocated.
            budget: This pass's budget tracker.
            chunk_tokens: The tokens the chunk would be charged.

        Returns:
            True to admit `req` with a 0-token charge. False to charge
            `chunk_tokens`.
        """
        parks = self.kv_cache_manager.query_connector_at_admission(req)
        if not self.kv_cache_manager.cover_admission_offer(req):
            logger.debug(
                f"[ctx-park] request {req.py_request_id}: no pages for its connector "
                "offer's window; prepare_resources falls back to the capped prefix"
            )
        if not (
            parks
            and budget.num_uncharged_parks < self._max_uncharged_parks
            and chunk_tokens >= self._uncharged_park_min_tokens
        ):
            return False
        budget.num_uncharged_parks += 1
        self._uncharged_park_ids_pass.add(req.py_request_id)
        if self._uncharged_parks_logged < 3:
            self._uncharged_parks_logged += 1
            logger.info(
                f"[ctx-park] request {req.py_request_id} admitted uncharged: its "
                f"{chunk_tokens}-token chunk waits for an asynchronous load"
            )
        return True

    def _reuse_claim_limit(self, req: LlmRequest) -> int | None:
        """Pair the two pools on one depth before either claims.

        Each probe matches through the D-token lookahead and applies its backoff
        in the same tree walk. Their minimum is therefore the common usable depth:
        ``min(max(m_t-D, 0), max(m_d-D, 0)) == max(min(m_t, m_d)-D, 0)``.

        Doing this up front rather than claim-then-reconcile keeps the mismatch
        path (free the draft pages and re-claim shallower) off the common case.

        The target's spec recompute tail (``context_reuse_claim_limit``) caps the
        common depth too: the unpaired path applies it in ``prepare_context``,
        which a paired first chunk does not go through.
        """
        draft_manager = self._joint_draft_manager
        if draft_manager is None:
            return None
        tail_limit = self.kv_cache_manager.context_reuse_claim_limit(req)
        if tail_limit == 0:
            return 0
        draft_match = draft_manager.probe_context_reuse(req)
        rid = req.py_request_id
        if not self._phase2_ctx_scheduled and rid in self._reuse_probes:
            target_match = self._reuse_probes[rid]
        else:
            target_match = self.kv_cache_manager.probe_context_reuse(req)
            if not self._phase2_ctx_scheduled:
                self._reuse_probes[rid] = (
                    min(target_match, tail_limit)
                    if target_match is not None and tail_limit is not None
                    else target_match
                )
        if draft_match is None or target_match is None:
            return tail_limit
        # Claiming the minimum stops the target's lookup there, hiding where the
        # prompt leaves the tree; the attention-only draft match still reaches it.
        self.kv_cache_manager.note_context_fork(req, draft_match)
        common = min(draft_match, target_match)
        return common if tail_limit is None else min(common, tail_limit)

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

    def _prepare_context_pair_with_preflight(
        self,
        req: LlmRequest,
        preflight_spec: Optional["_ContextPreflightSpec"],
        *,
        include_draft: bool = True,
    ) -> bool:
        """Prepare target/draft caches with an optional chunk spec for resume preflight.

        Non-chunked admission passes ``include_draft=False`` so the draft pool skips resize
        preflight while target resume feasibility is not yet known (draft still rejects
        unconditional resume failures before H2D migration). Under ``GUARANTEED_NO_EVICT``
        (``_guarantees_completion``), chunk-dependent preflight is skipped so an older
        cold-prefix request still reaches ``_defer_for_completion_headroom`` and becomes
        the completion waiter rather than being overtaken by newer requests.
        """
        if preflight_spec is None or not req.is_first_context_chunk or self._guarantees_completion:
            return self._prepare_context_pair_with_reclaim(req)
        self.kv_cache_manager._context_preflight_spec = preflight_spec
        draft_manager = self._joint_draft_manager
        apply_to_draft = (
            include_draft
            and draft_manager is not None
            and draft_manager.tokens_per_block == self.kv_cache_manager.tokens_per_block
        )
        if apply_to_draft:
            draft_manager._context_preflight_spec = preflight_spec
        try:
            return self._prepare_context_pair_with_reclaim(req)
        finally:
            self.kv_cache_manager._context_preflight_spec = None
            if apply_to_draft:
                draft_manager._context_preflight_spec = None

    def _prepare_context_pair_with_reclaim(self, req: LlmRequest) -> bool:
        """Prepare target/draft caches, flushing deferred closes non-destructively on
        target-pool refusal and retrying before failing."""
        if self._prepare_context_pair(req):
            return True
        if (
            self._short_manager is self.kv_cache_manager
            and self.kv_cache_manager.flush_deferred_closes()
        ):
            self._reclaimed_pages = True
            if self._prepare_context_pair(req):
                return True
        return False

    def _prepare_context_pair(self, req: LlmRequest) -> bool:
        """Prepare target/draft caches with one verified logical reuse depth."""
        from ..kv_cache.kv_cache_manager_v2 import _settle_context_cursor

        draft_manager = self._joint_draft_manager
        if draft_manager is None:
            if not self.kv_cache_manager.prepare_context(req):
                self._short_manager = self.kv_cache_manager
                return False
            if self._admit_unpaired_draft(req):
                return True
            self._short_manager = self.draft_kv_cache_manager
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
            if not self.kv_cache_manager.prepare_context(req):
                self._short_manager = self.kv_cache_manager
            elif not draft_manager.prepare_context(req):
                self._short_manager = draft_manager
            else:
                return True
            self._suspend_request(req)
            return False

        # Both pools claim the depth paired above, so they normally agree first
        # time; the target claim still caps to the draft's in case an eviction
        # landed between the probe and the claim.
        draft_reuse = draft_manager.prepare_context_cache(req, self._reuse_claim_limit(req))
        if draft_reuse is None:
            self._short_manager = draft_manager
            self._free_kv_caches(req)
            return False
        common_reuse = self.kv_cache_manager.prepare_context_cache(req, draft_reuse)
        if common_reuse is None:
            self._short_manager = self.kv_cache_manager
            self._free_kv_caches(req)
            return False

        # A served prefix is held in both pools even when their reuse policies
        # commit different depths. Compare the effective prefixes before freeing it.
        served_prefix = req.py_served_prefix_end
        if max(draft_reuse, served_prefix) != max(common_reuse, served_prefix):
            # The shorter re-claim can itself fall short, so drop straight to
            # no reuse rather than iterate against an eviction we do not own.
            draft_manager.free_resources(req)
            draft_reuse = draft_manager.prepare_context_cache(req, common_reuse)
            if draft_reuse != common_reuse:
                self._free_kv_caches(req)
                common_reuse = self.kv_cache_manager.prepare_context_cache(req, 0)
                draft_reuse = draft_manager.prepare_context_cache(req, 0)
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

        # No enable_block_reuse guard: reaching here means a paired draft pool
        # exists, and KvCacheCreator only pairs when block reuse is on.
        _settle_context_cursor(req, common_reuse, self.kv_cache_manager.tokens_per_block)
        return True

    def _try_allocate_context(self, req: LlmRequest, num_tokens: int) -> bool:
        """Admit one context chunk in both target and draft KV pools."""
        if not self.kv_cache_manager.resize_context(req, num_tokens):
            self._short_manager = self.kv_cache_manager
            if self.enable_joint_kv_cache_reuse:
                self._suspend_request(req)
            return False

        draft_manager = self._joint_draft_manager
        if draft_manager is None or draft_manager.try_allocate_draft_context(req, num_tokens):
            return True
        self._short_manager = draft_manager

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
        limit: Optional[int] = None,
        *,
        position: int | None = None,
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
        lo = req.context_current_position if position is None else position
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

        def _is_mm(pos: int) -> bool:
            return (
                int(cumsum[0].item()) == 1
                if pos == 0
                else (int(cumsum[pos].item()) - int(cumsum[pos - 1].item())) == 1
            )

        # --- snap-up target ---
        # Round up to unit_size so setPrepopulatedPromptLen's downstream
        # floor() doesn't clip the extension back into the block.
        if unit_size > 0 and block_end_abs < prompt_len:
            up_block_end = ((block_end_abs + unit_size - 1) // unit_size) * unit_size
        else:
            up_block_end = block_end_abs
        up_block_end = min(up_block_end, prompt_len)
        while 0 < up_block_end < prompt_len and _is_mm(up_block_end - 1) and _is_mm(up_block_end):
            while up_block_end < prompt_len and _is_mm(up_block_end):
                up_block_end += 1
            if unit_size > 0 and up_block_end < prompt_len:
                up_block_end = min(
                    ((up_block_end + unit_size - 1) // unit_size) * unit_size, prompt_len
                )
        up_chunk_size = up_block_end - lo

        up_fits_budget = remaining_budget is None or up_chunk_size <= remaining_budget
        up_fits_max_ctx = (
            self.max_context_length is None or up_chunk_size <= self.max_context_length
        )
        up_fits_remaining = up_chunk_size <= context_remaining

        # --- snap-down fallback ---
        # Round down to unit_size so the next chunk starts on a kv-block boundary.
        if unit_size > 0:
            down_block_start = (block_start_abs // unit_size) * unit_size
        else:
            down_block_start = block_start_abs
        while down_block_start > lo and _is_mm(down_block_start - 1) and _is_mm(down_block_start):
            while down_block_start > lo and _is_mm(down_block_start - 1):
                down_block_start -= 1
            if unit_size > 0:
                down_block_start = (down_block_start // unit_size) * unit_size

        # Allow snap-up past a per-request cap only when snap-down would zero the chunk.
        up_fits_limit = limit is None or up_chunk_size <= limit or down_block_start <= lo
        if (
            up_fits_budget
            and up_fits_max_ctx
            and up_fits_remaining
            and up_fits_limit
            and up_chunk_size > chunk_size
        ):
            return up_chunk_size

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
                req.py_request_id, req.lora_task_id, input_tokens, cache_salt=req.cache_salt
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
        failed_allocation_tokens: int | None = None,
        *,
        pending_multistep_request_id: int | None = None,
    ) -> tuple[ScheduleAction, int, int, int]:
        """Try to schedule a generation request.

        Returns ``(action, tokens, scheduled_beam_width, req_it_end)``.
        *tokens* is meaningful only when *action* is ``SCHEDULED``.
        """
        if self.kv_cache_manager.defers_generation_resume(req):
            return ScheduleAction.SKIP, 0, scheduled_beam_width, req_it_end

        if failed_allocation_tokens is not None:
            # Prefix admission already checked the budget and attempted allocation (or left
            # it to the deferral above).
            # Preserve the manager, prior active state, and any lost-KV error for recovery.
            beam_width = 1  # Native prefix admission is single-beam only.
            req_tokens = failed_allocation_tokens
            was_active = self._failed_gen_was_active
        else:
            beam_width = (
                1 if self._single_beam else req.get_beam_width_by_iter(for_next_iteration=False)
            )
            req_tokens = beam_width + get_draft_token_length(req)

            if not budget.can_fit_tokens(req_tokens):
                return ScheduleAction.INSUFFICIENT_TOKENS, 0, scheduled_beam_width, req_it_end

            if scheduled_beam_width and scheduled_beam_width != beam_width:
                return ScheduleAction.SKIP, 0, scheduled_beam_width, req_it_end

            self._lost_kv_error = None
            if self._try_allocate_generation(req):
                return ScheduleAction.SCHEDULED, req_tokens, beam_width, req_it_end
            was_active = self._failed_gen_was_active

        if self._lost_kv_error is not None:
            lost = self._on_lost_kv_cache(
                req,
                inflight_request_ids,
                recompute_paused,
                rollback_temporary_resume=not was_active,
            )
            return lost, 0, scheduled_beam_width, req_it_end

        success = False
        if (
            self._short_manager is self.kv_cache_manager
            and self.kv_cache_manager.flush_deferred_closes()
        ):
            self._reclaimed_pages = True
            # Finished requests whose close is deferred
            # (kv_cache_config.defer_generation_only_release) still hold pages.
            # Closing them now is never earlier than the immediate close they
            # replace, and costs no running request a suspend or a recompute.
            success = self._try_allocate_generation(req)
            if self._lost_kv_error is not None:
                lost = self._on_lost_kv_cache(
                    req,
                    inflight_request_ids,
                    recompute_paused,
                    rollback_temporary_resume=not was_active,
                )
                return lost, 0, scheduled_beam_width, req_it_end

        if not success and req.py_request_id == pending_multistep_request_id:
            # The executor must harvest the completed graph while its cache is active.
            # Retry ordinary allocation on the next pass, after it reclaims unused slots.
            return ScheduleAction.STOP, 0, scheduled_beam_width, req_it_end

        if not success and self._guarantees_completion:
            # The ledger left room for this step, so no request is suspended or
            # preempted for it; it waits for pages a finishing request frees.
            self._report_completion_shortfall(req, "its generation step")
            self._clear_request_runtime_state(req)
            return ScheduleAction.SKIP, 0, scheduled_beam_width, req_it_end

        if not success and self.has_cp_helix and not self.enable_recompute_pause:
            # Without recompute pause (e.g. a disaggregated generation server,
            # which cannot replay a prefill) and with the deferred closes above
            # flushed, no page is left to free. Suspending to a lower tier is
            # validated only under aggregated helix, so fail instead of
            # stalling.
            raise RuntimeError(
                f"[V2Scheduler] KV allocation failed for helix request "
                f"{req.py_request_id}; recompute pause is disabled "
                f"(e.g. on a disaggregated generation server, which "
                f"cannot replay the prefill), so the scheduler cannot "
                f"preempt a request. Increase "
                f"kv_cache_config.max_gpu_total_bytes (rank-local bytes) "
                f"or max_tokens (GLOBAL tokens across CP ranks, not "
                f"per-rank), or reduce concurrency."
            )

        if (
            not success
            and not self.enable_recompute_pause
            and not self._short_manager.has_cache_tier_below_gpu
        ):
            # Suspension cannot free held pages in a GPU-only pool. Keep scanning so a
            # request that fits its existing pages can finish and release them.
            # An ADP peer can veto this forward. Keep the device sample index
            # until the executor actually harvests the previous batch.
            return ScheduleAction.KV_BLOCKED, 0, scheduled_beam_width, req_it_end

        if not success:
            # Under helix without a tier below GPU, a suspended request's pages
            # have nowhere to go, so recompute-pause is the only way to make
            # room.
            if not self.has_cp_helix or self.kv_cache_manager.has_cache_tier_below_gpu:
                req_it_end, success = self._try_evict_for_gen(
                    req, requests_list, req_it, req_it_end, evicted, inflight_request_ids
                )

        if not success and self._lost_kv_error is None:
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

        if self._lost_kv_error is not None:
            # Lost only once a victim made room for its resume; the ladders stopped there.
            lost = self._on_lost_kv_cache(
                req,
                inflight_request_ids,
                recompute_paused,
                rollback_temporary_resume=not was_active,
            )
            return lost, 0, scheduled_beam_width, req_it_end

        if success:
            return ScheduleAction.SCHEDULED, req_tokens, beam_width, req_it_end

        # Self-eviction: suspend this gen request to free its
        # GPU pages so other requests can resume().
        # Skip if already suspended — suspending again is a no-op
        # that frees no pages.
        if self.has_cp_helix and not self.kv_cache_manager.has_cache_tier_below_gpu:
            # Suspending frees nothing under helix without a tier below GPU.
            # The request still sits out this step, so clear its stale batch
            # index.
            logger.debug(
                f"[V2Scheduler] Helix request {req.py_request_id} found no pages or victim; waiting"
            )
            self._clear_request_runtime_state(req)
        elif self.kv_cache_manager.is_request_active(
            req.py_request_id
        ) and not self._has_pending_connector_load(req):
            if was_active:
                logger.debug(
                    f"[V2Scheduler] Self-evicting request {req.py_request_id} "
                    f"(state={req.state.name}) to free GPU pages"
                )
                evicted.append(req)
            # Rollback of a temporary resume frees no net pages and must not clear a stall.
            self._suspend_request(req)

        return ScheduleAction.STOP, 0, scheduled_beam_width, req_it_end

    def _try_allocate_prefix_generation(self, req: LlmRequest) -> bool:
        """Admit one generation step from prefix admission.

        Refuses a request whose resume must wait, without touching its cache. The refusal
        reaches ``_try_schedule_generation``, which checks the deferral first and skips it.
        """
        if self.kv_cache_manager.defers_generation_resume(req):
            return False
        return self._try_allocate_generation(req)

    def _try_allocate_generation(self, req: LlmRequest) -> bool:
        """Atomically admit one generation step in target and draft pools.

        The draft pool mirrors the target pool's requests and token counts (a
        standalone drafter's pool may use its own ``tokens_per_block``). A
        target ``RemoteMemError`` records ``self._lost_kv_error`` and returns
        False. A draft refusal or draft ``RemoteMemError`` rolls the target
        growth back and leaves the target active for the scheduler retry ladder.
        ``_try_schedule_generation`` suspends both pools once it gives up on
        the request, or rolls back a temporary resume if lost-KV recovery fails
        the request alone.

        An unpaired draft pool sizes itself in ``prepare_resources`` rather than
        here, but its mirror still has to be admitted under this rollback: see
        ``_admit_unpaired_draft``.
        """
        draft_kv_manager = self.draft_kv_cache_manager
        target_was_active = (
            self.kv_cache_manager.is_request_active(req.py_request_id)
            if draft_kv_manager is not None
            else True
        )
        try:
            if not self.kv_cache_manager.try_allocate_generation(req):
                self._short_manager = self.kv_cache_manager
                self._failed_gen_was_active = (
                    target_was_active
                    if draft_kv_manager is not None
                    else self.kv_cache_manager._last_gen_alloc_was_active
                )
                return False
        except RemoteMemError as error:
            # Its resume read pages a failed remote cache level took with it: no room brings them back.
            self._lost_kv_error = error
            self._failed_gen_was_active = (
                target_was_active
                if draft_kv_manager is not None
                else self.kv_cache_manager.is_request_active(req.py_request_id)
            )
            return False

        if draft_kv_manager is None:
            return True

        draft_manager = self._joint_draft_manager
        try:
            ok = (
                self._admit_unpaired_draft(req)
                if draft_manager is None
                else draft_manager.try_allocate_generation(req)
            )
        except RemoteMemError as error:
            self._lost_kv_error = error
            ok = False
        if ok:
            return True

        self._short_manager = draft_kv_manager
        self._failed_gen_was_active = target_was_active
        # Shrink target capacity while the target cache is active.
        self.kv_cache_manager.revert_allocate_generation(req)
        return False

    def _on_lost_kv_cache(
        self,
        req: LlmRequest,
        inflight_request_ids: set[int],
        recompute_paused: RequestList,
        *,
        rollback_temporary_resume: bool = False,
    ) -> ScheduleAction:
        """Handle *req* after its cache's resume raised ``_lost_kv_error``: pages it needs were on a remote cache
        level that failed, which the manager retires and unlinks from the reuse tree.

        A request that computed nothing yet matches its prompt again next pass. A started one re-prefills through
        recompute pause where this executor can, and is failed (``take_lost_kv_requests``) where it cannot.

        Without ``recover_lost_kv_per_rank`` the error is re-raised: lock-step peers did not see it.
        """
        error, self._lost_kv_error = self._lost_kv_error, None
        if not self.recover_lost_kv_per_rank:
            raise RemoteMemError(
                f"Request {req.py_request_id} lost KV pages to a failed remote cache level on this rank, whose "
                f"TP/CP/PP peers schedule in lock step and did not see the failure; stopping the executor"
            ) from error
        if not self._is_started_request(req):
            logger.warning(
                f"[V2Scheduler] Request {req.py_request_id} matched KV pages on a failed remote cache level; "
                f"matching it again: {error}"
            )
            self.release_context_admission(req)
        elif self.enable_recompute_pause and self._is_recompute_pause_candidate(
            req, inflight_request_ids
        ):
            logger.warning(
                f"[V2Scheduler] Request {req.py_request_id} lost KV pages to a failed remote cache level; "
                f"recomputing it: {error}"
            )
            self._preempt_or_defer(req, recompute_paused)
        else:
            logger.error(
                f"[V2Scheduler] Request {req.py_request_id} lost KV pages to a failed remote cache level and "
                f"cannot recompute them here; failing it: {error}"
            )
            if (
                rollback_temporary_resume
                and self.kv_cache_manager.is_request_active(req.py_request_id)
                and not self._has_pending_connector_load(req)
            ):
                self._suspend_request(req)
            else:
                self._clear_request_runtime_state(req)
            if all(lost is not req for lost, _ in self._lost_kv_requests):
                message = f"KV cache pages lost with a failed remote cache level: {error}"
                self._lost_kv_requests = (*self._lost_kv_requests, (req, message))
        return ScheduleAction.SKIP

    def _raise_if_lockstep_remote_level_failed(self) -> None:
        """Stop a lock-step rank once any of its remote cache levels failed.

        The failure is rank-local (a donor this rank's chunks sat on, or this rank's transfer timeout), and the level's
        pages leave only this rank's reuse tree, so the group's matches, admissions and collectives would diverge.
        """
        for manager in self._lockstep_remote_managers:
            if manager.any_remote_level_failed:
                raise RemoteMemError(
                    "A remote KV cache level failed on this rank. Its TP/CP/PP peers schedule in lock step and cannot "
                    "drop the same pages or requests, so the executor stops instead of diverging from them."
                )

    def take_lost_kv_requests(self) -> list[tuple[LlmRequest, str]]:
        """Requests the last passes failed alone, with their error messages; the executor fails each of them alone.

        They could not be recomputed after a remote cache level failed, or their completion can never fit the KV cache.
        """
        lost, self._lost_kv_requests = self._lost_kv_requests, ()
        return list(lost)

    # ---- Eviction ----

    @staticmethod
    def _is_started_request(req: LlmRequest) -> bool:
        """A request that has begun execution and can be paused.
        Matches V1: (context_init && !first_chunk) || generation_in_progress.
        """
        return (
            req.is_context_init_state and not req.is_first_context_chunk
        ) or req.is_generation_in_progress_state

    def _suspend_request(self, req: LlmRequest) -> None:
        """Suspend a request's KV cache in both main and draft managers.

        TODO: Also release PEFT resources (mark_request_done) for the
        suspended request so the C++ PeftCacheManager can evict its
        adapter pages.  Currently only KV cache is freed; the adapter
        remains "active" on device, which could cause ensure_batch to
        fail if it needs to load a different adapter into a full cache.
        """
        self._clear_request_runtime_state(req)
        self.kv_cache_manager.suspend_request(req)
        if self.draft_kv_cache_manager is not None:
            self.draft_kv_cache_manager.suspend_request(req)

    def _clear_request_runtime_state(self, req: LlmRequest) -> None:
        req.py_batch_idx = None

    def _try_preempt_for_pages(
        self,
        requests_list: RequestList,
        protected_ids: set[int],
        inflight_request_ids: set[int],
        recompute_paused: RequestList,
        preempted_ids: set[int],
        requester_idx: int,
        locality_domain_id: int | None = None,
        protect_started: bool = False,
    ) -> bool:
        """Release one started request's KV cache so another can allocate.

        The fallback for a pool that suspension cannot drain; see
        `KVCacheManagerV2.preempt_request`. With a cache tier below GPU, this
        waits while an active decode request holds GPU pages; under helix it
        falls back to preemption once none does.

        The victim leaves on `recompute_paused`, the same channel the
        generation side uses, because a re-prefill needs more teardown than the
        KV cache: the executor frees the sequence slot and
        `reset_for_recompute` rewrites the prompt. Pausing the request here
        instead would leave the slot owned by SeqSlotManager while
        `py_seq_slot` is None, which asserts on the next schedule.

        Returns True when pages became available in this iteration.
        """
        if self.kv_cache_manager.has_cache_tier_below_gpu:
            # Wait while an active generation request holds GPU pages: they
            # come back when it finishes, or if a failing generation request
            # suspends it; a blocked context request never triggers that
            # suspend. Under helix, once no active generation request is left,
            # every started request is mid-prefill or suspended, and none gives
            # its pages back on its own, so fall through to recompute-pause.
            if not self.has_cp_helix or any(
                r.is_generation_in_progress_state
                and self.kv_cache_manager.is_request_active(r.py_request_id)
                for r in requests_list
            ):
                return False
        # A disaggregated generation worker received its context KV rather
        # than computing it, so it cannot replay a prefill at all.
        # Context-only preemption keeps context-only requests as victims (see __init__).
        ctx_only = not self.enable_recompute_pause
        if ctx_only and not self._ctx_only_preempt:
            return False

        if protect_started:
            # Unstarted requests never take a started request's pages.
            protected_ids = protected_ids | self._started_context_ids(requests_list)
        # Newest first, so the requests closest to completing keep their
        # pages and the pool drains instead of thrashing.
        stop = -1
        if self.has_cp_helix:
            # Only requests behind the requester, as the generation ladder
            # does: an older victim would retake the pages on the next pass
            # and preempt the requester in turn.
            stop = requester_idx
        candidates = [
            victim
            for victim in reversed(requests_list[stop + 1 :])
            if victim.py_request_id not in protected_ids
            and not _in_other_locality_domain(victim, locality_domain_id)
            and self._is_recompute_pause_candidate(victim, inflight_request_ids)
            and (not ctx_only or self._is_ctx_only_victim(victim))
        ]
        # An active request holds its pages on GPU, so preempting it always
        # frees GPU memory. Take a suspended request only when no active one is
        # left, only under Helix, where every candidate is behind the requester,
        # and only when a teardown may free GPU pages in the pool that refused
        # (see `_short_pool_may_free_gpu`, which the generation ladder also
        # asks). Without Helix the candidates include older requests, which
        # would retake the pages and preempt the requester in turn.
        active = [
            victim
            for victim in candidates
            if self.kv_cache_manager.is_request_active(victim.py_request_id)
        ]
        if active or not (self.has_cp_helix and self._short_pool_may_free_gpu()):
            candidates = active
        if self._ctx_preempt_least_progress and candidates:
            # The least prefill progress; min() keeps the first of equal values, the newest.
            candidates = [min(candidates, key=self._prefill_progress)]
        for victim in candidates:
            if not self._preempt_or_defer(victim, recompute_paused):
                # A connector save parks the victim; it may still be on this pass's
                # pending context list, and scheduling it there would size a chunk
                # for a request outside the context phase.
                preempted_ids.add(victim.py_request_id)
                return False
            logger.debug(
                f"[V2Scheduler] Preempting request {victim.py_request_id} "
                f"(state={victim.state.name})"
            )
            preempted_ids.add(victim.py_request_id)
            return True

        return False

    def _is_ctx_only_victim(self, req: LlmRequest) -> bool:
        """A context-only request still in its prefill and idle.

        Its own worker computed the pages it holds and can compute them again,
        none of them is being sent yet (a remote tail request may already be
        exchanging its prefix, so it is left alone, and no transfer session
        holds its pages: an earlier pipelined chunk may still be sending), and
        no chunk of it is still
        on the GPU (not scheduled in the last two passes, not in the last batch
        known to have launched).
        """
        rid = req.py_request_id
        return (
            req.is_context_only_request is True
            and req.is_context_init_state
            and getattr(req, "py_csa2_remote_tail_mode", None) is None
            and rid not in self._ctx_scheduled_last
            and rid not in self._ctx_scheduled_prev
            and rid not in self._ctx_launched
            and rid not in self._ctx_unprocessed
            and (self._transfer_in_flight is None or not self._transfer_in_flight(req))
        )

    @staticmethod
    def _prefill_progress(req: LlmRequest) -> int:
        """Tokens *req* has computed past the prefix it reused or loaded.

        This is the work a preemption discards (a decoding request recomputes its
        generated tokens too); the reused prefix can be matched again on
        re-admission.
        """
        if req.is_generation_in_progress_state:
            computed = req.get_num_tokens(0)  # prompt and generated tokens
        else:
            computed = req.context_current_position
        return max(computed - req.prepopulated_prompt_len, 0)

    # Consecutive scheduling passes that reclaimed nothing before this counts
    # as a deadlock. A stalled pass costs ~2ms, so it trips within seconds,
    # while transient one-iteration deferrals (multimodal chunk alignment,
    # PEFT budget, IndexMapper slots) clear long before.
    _DEADLOCK_STALL_ITERS = 1000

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

    def _detect_deadlock(
        self,
        active_requests: RequestList,
        inflight_request_ids: set[int],
        pending_ctx: RequestList,
        preempted_ids: set[int],
        made_progress: bool,
        *,
        hold_ctx_admission: bool = False,
        first_attempt: bool = False,
    ) -> None:
        """Record a stalled request in `_failed_requests` for request-scoped executor cleanup.

        After `_DEADLOCK_STALL_ITERS` passes in a row that schedule nothing while
        a candidate waits, the newest candidate that holds pages (or the newest
        candidate, if none does) is failed and the count starts over.
        Unchecked, the executor spins at full speed while scheduling nothing,
        which looks healthy to the hang detector and to `/health`. Context
        candidates count alongside generation ones because a disaggregated
        prefill server has no generation requests at all.
        """
        # A request queued to fail alone leaves the active list once the
        # executor takes it, so the pass must return for that to happen.
        if made_progress or self._lost_kv_requests:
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
        num_ctx_candidates = sum(
            1
            for r in pending_ctx
            if r.py_request_id not in preempted_ids and r.request_id not in inflight_request_ids
        )
        num_gen_init_candidates = sum(
            r.state_value == self._disagg_gen_init_state_value
            and r.request_id not in inflight_request_ids
            for r in active_requests
        )
        if num_gen_candidates == 0 and num_ctx_candidates == 0 and num_gen_init_candidates == 0:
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
        # set_async_transfer_manager). Logically cancelled receivers also leave
        # that list while the coordinator retains their physical ownership.
        transfer_holding = (
            any(req.state_value in self._TRANSFER_HOLDING_STATE_VALUES for req in active_requests)
            or (
                self._async_transfer_manager is not None
                and self._async_transfer_manager.has_any_inflight_requests()
            )
            or self._retiring_gen_receives_probe()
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

        if hold_ctx_admission and num_gen_candidates == 0:
            # Keep any prior stall count unchanged when only held context waits.
            return
        if (
            hold_ctx_admission
            and num_ctx_candidates > 0
            and self._stalled_schedules >= self._DEADLOCK_STALL_ITERS - 1
        ):
            # Defer terminal failure until a non-held pass tests Phase 2 admission.
            return
        if any(self.kv_cache_manager.is_request_active(rid) for rid in self._gen_paused_ids):
            # Paused GEN residents keep active GPU pages until their pause ends.
            return
        if (
            first_attempt
            or self._retry_after_prefetch
            or (self._gen_init_paused and not num_gen_candidates and not num_ctx_candidates)
        ):
            return

        self._stalled_schedules += 1
        if self._stalled_schedules < self._DEADLOCK_STALL_ITERS:
            # Warn as the stall builds so the failed request is not a surprise. A quarter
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

        if self.has_cp_helix:
            # Under helix, max_gpu_total_bytes is per rank but max_tokens
            # counts tokens across all CP ranks.
            gpu_remedy = (
                "increase kv_cache_config.max_gpu_total_bytes (rank-local bytes), "
                "max_tokens (GLOBAL tokens across CP ranks) or "
                "free_gpu_memory_fraction, or lower max_batch_size."
            )
            # Only aggregated helix (the side that can recompute-pause) can
            # suspend to a host tier.
            if not self.enable_recompute_pause:
                remedy = gpu_remedy[0].upper() + gpu_remedy[1:]
            elif self.kv_cache_manager.has_cache_tier_below_gpu:
                remedy = (
                    "The host tier may be full: increase "
                    f"kv_cache_config.host_cache_size, or {gpu_remedy}"
                )
            else:
                remedy = f"Configure kv_cache_config.host_cache_size, or {gpu_remedy}"
        elif getattr(self.kv_cache_manager, "kv_connector_manager", None) is not None:
            # A connector rejects every tier below GPU at bring-up
            # (`PyExecutor._reject_non_gpu_cache_tiers`), so host_cache_size is
            # not an option here.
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
        # Keep the capacity diagnostic separate from request error responses.
        logger.warning(
            f"[V2Scheduler] Failing stalled admissions after {self._stalled_schedules} passes: "
            f"{self._summarize_stall(active_requests, pending_ctx, inflight_request_ids, preempted_ids)} "
            f"{remedy}"
        )
        candidates = [
            req
            for req in active_requests
            if req.is_generation_in_progress_state
            and not req.is_generation_to_complete_state
            and req.request_id not in inflight_request_ids
            and not self._has_pending_connector_load(req)
        ]
        failed_ids = {req.py_request_id for req in candidates}
        for req in pending_ctx:
            if (
                req.py_request_id not in failed_ids
                and req.py_request_id not in preempted_ids
                and req.request_id not in inflight_request_ids
            ):
                candidates.append(req)
                failed_ids.add(req.py_request_id)
        # A disaggregated generation-init request that can never be admitted
        # stalls the pass too; fail it rather than spin.
        for req in active_requests:
            if (
                not self._gen_init_paused
                and req.state_value == self._disagg_gen_init_state_value
                and req.py_request_id not in failed_ids
                and req.request_id not in inflight_request_ids
            ):
                candidates.append(req)
                failed_ids.add(req.py_request_id)
        # Match preemption's newest-first ordering. Prefer a page holder so
        # freeing one request can admit the older work instead of rejecting
        # every arrival while a starved partial prefill keeps the pool pinned.
        holders = {
            req.py_request_id
            for req in candidates
            if req.is_generation_in_progress_state or req.context_current_position > 0
        }
        ordered = [
            req for req in reversed(active_requests) if req.py_request_id in (holders or failed_ids)
        ]
        self._failed_requests = ordered[:1]
        self._stalled_schedules = 0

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
        gen_init = [
            r
            for r in active_requests
            if r.state_value == self._disagg_gen_init_state_value
            and r.request_id not in inflight_request_ids
        ]
        states = Counter(LlmRequestState(r.state_value).name for r in gen + ctx + gen_init)
        sample_ids = [r.py_request_id for r in (gen + ctx + gen_init)[:5]]
        has_connector = getattr(self.kv_cache_manager, "kv_connector_manager", None) is not None
        transfers_in_flight = (
            self._async_transfer_manager is not None
            and self._async_transfer_manager.has_any_inflight_requests()
        )
        return (
            f"{len(gen)} generation, {len(ctx)} context and {len(gen_init)} "
            "generation-init request(s) blocked; "
            f"states={dict(states)}; sample_ids={sample_ids}; "
            f"kv_connector={has_connector}; "
            f"cache_tier_below_gpu={self.kv_cache_manager.has_cache_tier_below_gpu}; "
            f"transfers_in_flight={transfers_in_flight}; "
            f"local_retiring_gen_receives={self._retiring_gen_receives_probe()}; "
            f"gpu_resume_pressure={getattr(self, '_gpu_resume_pressure', False)}"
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
        # A context-only request in GENERATION_TO_COMPLETE has finished prefill
        # and is waiting for the previous-batch KV send to describe its active
        # cache; suspending it here would drop its active GPU state slot before
        # the transfer runs.
        if req.is_context_only_request and req.state_value == self._gen_to_complete_state_value:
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
        # A disaggregated generation request keeps only the identity of its prompt_embeds.
        prompt_embeds = req.py_prompt_embeds
        if prompt_embeds is not None and not prompt_embeds.prefillable:
            return False
        return self._is_started_request(req)

    def _short_pool_may_free_gpu(self) -> bool:
        """Whether tearing down a suspended request may free GPU pages in the pool that refused.

        Without a tier below GPU, suspended pages stay on GPU. With one, they
        move down while it has room, so a teardown can help only while some GPU
        page is still evictable. The check is pool-wide, not per victim.
        """
        manager = self._short_manager
        return not manager.has_cache_tier_below_gpu or manager.has_evictable_gpu_pages()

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
            self._suspend_request(victim)
            evicted.append(victim)
            req_it_end = victim_idx

            if self._try_allocate_generation(req):
                return req_it_end, True
            if self._lost_kv_error is not None:
                break  # no victim brings its pages back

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

        def may_free_gpu(candidate: LlmRequest) -> bool:
            nonlocal short_pool_may_free
            if self.kv_cache_manager.is_request_active(candidate.py_request_id):
                return True
            if short_pool_may_free is None:
                short_pool_may_free = self._short_pool_may_free_gpu()
            return short_pool_may_free

        while True:
            # The pool-wide answer is asked once per iteration, since the retry
            # at the end of one can change it.
            short_pool_may_free: bool | None = None
            victim_idx = None
            for i in range(recompute_pause_state.frontier - 1, req_it, -1):
                if i in recompute_pause_state.victim_indices:
                    continue
                candidate = requests_list[i]
                was_evicted = any(evicted_req is candidate for evicted_req in evicted)
                if (
                    (self.kv_cache_manager.can_evict or not was_evicted)
                    and self._is_recompute_pause_candidate(candidate, inflight_request_ids)
                    and may_free_gpu(candidate)
                ):
                    victim_idx = i
                    break

            if victim_idx is None and self.kv_cache_manager.can_evict:
                victim = next(
                    (
                        candidate
                        for candidate in evicted
                        if self._is_recompute_pause_candidate(candidate, inflight_request_ids)
                        and may_free_gpu(candidate)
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
            if self._lost_kv_error is not None:
                return req_it_end, False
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
        # Requests without a LoRA task share one key, which the stable sort keeps in place.
        if any(getattr(req, "lora_task_id", None) is not None for req in generation_requests):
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

    # ---- Out-of-pages context retry gate (see the module header) ----

    def _oop_gate_init(self) -> None:
        # The gate engages only on the chunked context path (_try_schedule_context), when
        # enabled (the model opt-in or TRTLLM_CTX_OOP_RETRY_GATE).
        self._oop_gate_track = self._oop_gate_enabled and self.chunking_enabled
        self._oop_gate_iter = 0
        # Retain the failed grow for ordinary chunks, exact limits for non-monotone sizing.
        self._oop_gate_failed_grow: tuple[int, int] | None = None
        self._oop_gate_preflight: tuple[int, int] | None = None
        self._oop_gate_fail: dict = {}
        self._oop_gate_sig_cache = None
        self._oop_gate_fail_kind = None
        self._oop_gate_failed_cost: tuple[int, int] | None = None
        if self._oop_gate_track:
            try:
                # The gate stays off where no pool reports page counts.
                self._oop_gate_track = len(self._oop_gate_signature()) > 0
            except Exception:  # noqa: BLE001 - any failure leaves the gate off
                self._oop_gate_track = False
            self._oop_gate_sig_cache = None

    def _oop_gate_signature(self) -> tuple:
        """(available, evictable) page counts of every pool group at every cache level, target
        then draft pool. Both, because a finished request's pages can turn into reusable cached
        pages (evictable) rather than free ones; a rise in either ends the gate for everyone."""
        sig = self._oop_gate_sig_cache
        if sig is None:
            vals = []
            for mgr in (self.kv_cache_manager, self.draft_kv_cache_manager):
                impl = getattr(mgr, "impl", None)
                if impl is None:
                    continue
                for level in range(len(impl.cache_tier_list)):
                    for st in impl.get_storage_statistics(level):
                        vals.append(int(st.available))
                        vals.append(int(st.evictable))
            sig = self._oop_gate_sig_cache = tuple(vals)
        return sig

    def _oop_gate_begin_phase2(self, active_requests: RequestList) -> None:
        self._oop_gate_sig_cache = None  # phase 1 grew the generation requests
        if self._oop_gate_fail:
            # A source skipped by ordinary fallback is still live. Reusing
            # its request ID for a new arrival must not reuse its refusal.
            live = {getattr(r, "py_scheduler_lifetime", None) for r in active_requests}
            for key in self._oop_gate_fail.keys() - live:
                del self._oop_gate_fail[key]

    def _oop_gate_limits(self, budget: BudgetTracker, token_cap: int | None) -> tuple:
        # A larger budget can move an image boundary or add a final draft.
        return (
            budget.remaining_tokens,
            token_cap,
            self._context_chunk_limit(),
            self._ctx_chunk_cap_this_pass,
            self._inforward_snapshot_rows_left > 0,
        )

    def _oop_gate_check(
        self,
        req: LlmRequest,
        budget: BudgetTracker,
        preempt_for_pages: Callable[[LlmRequest], bool],
        token_cap: Optional[int] = None,
    ) -> Optional[ScheduleAction]:
        """The outcome to replay without the prepare/resize work, or None to attempt."""
        rid = req.py_request_id
        key = getattr(req, "py_scheduler_lifetime", None)
        ent = self._oop_gate_fail.get(key)
        if ent is None:
            return None
        sig_rec, limits, grow, cost, kind_rec, it_rec, short_manager, preflight = ent
        reason = None
        if not req.is_first_context_chunk or self._holds_context_cache(req):
            reason = "state"
        elif self._stalled_schedules >= self._DEADLOCK_STALL_ITERS // 2:
            # Near a deadlock declaration every pass is a real attempt.
            reason = "stall"
        elif self._oop_gate_iter - it_rec >= _OOP_GATE_MAX_SKIP + (rid % _OOP_GATE_MAX_SKIP):
            reason = "cap"
        elif limits is not None and self._oop_gate_limits(budget, token_cap) != limits:
            reason = "chunk"
        elif grow is not None and self._chunk_exceeds_limits(req, budget, token_cap, *grow):
            reason = "chunk"
        elif cost is not None:
            # Preparation rewound the cursor. Reprice at the original prefix hit.
            # A larger cap cannot help a failed ordinary grow, but it can change
            # an image boundary or whether the final chunk needs draft tokens.
            cap = self._ctx_cost_chunk_cap(req, budget, token_cap, position=cost[0])
            if grow is None:
                if cap != cost[1]:
                    reason = "chunk"
            elif cap is not None and cap < grow[0]:
                reason = "chunk"
        elif preflight is not None:
            chunk, position = preflight
            limit = self._effective_ctx_chunk_limit(req, budget, token_cap, position=position)
            if limit is not None and limit < chunk:
                reason = "chunk"
        if reason is None:
            sig = self._oop_gate_signature()
            if len(sig) != len(sig_rec) or any(a > b for a, b in zip(sig, sig_rec)):
                reason = "rise"
        if (
            reason is None
            and (kind_rec == "alloc" or preflight is not None)
            and self._oop_gate_attempt_guards(req)
        ):
            # The attempt's own guard (the decoder hold window) could defer or shorten
            # the chunk instead of failing/preempting: let it attempt.
            reason = "guard"
        if reason is not None:
            return None
        self._short_manager = short_manager
        if kind_rec == "alloc" and preempt_for_pages(req):
            # An attempt reaches the out-of-pages branch and preempts the same victim; it ends
            # the pass and the next pass attempts for real.
            self._oop_gate_sig_cache = None
            del self._oop_gate_fail[key]
            return ScheduleAction.STOP
        return ScheduleAction.SKIP

    def _oop_gate_attempt_guards(self, req: LlmRequest) -> bool:
        """Whether a real attempt applies a per-pass guard before it would preempt."""
        return bool(self._ctx_decoder_hold_window)

    def _oop_gate_record(
        self,
        req: LlmRequest,
        first_chunk: bool,
        action: ScheduleAction,
        budget: BudgetTracker | None = None,
        token_cap: int | None = None,
    ) -> None:
        self._oop_gate_sig_cache = None  # the attempt may have changed the pool
        kind, self._oop_gate_fail_kind = self._oop_gate_fail_kind, None
        preflight, self._oop_gate_preflight = self._oop_gate_preflight, None
        if action is ScheduleAction.SCHEDULED or not first_chunk or kind is None:
            self._oop_gate_fail.pop(getattr(req, "py_scheduler_lifetime", None), None)
            return
        limits = grow = None
        if kind == "alloc":
            mm = getattr(req, "py_multimodal_data", None)
            if (
                self._oop_gate_failed_grow is None
                or (isinstance(mm, dict) and mm.get("mm_bidirectional_blocks"))
                or get_draft_token_length(req)
            ):
                if budget is None:
                    self._oop_gate_fail.pop(getattr(req, "py_scheduler_lifetime", None), None)
                    return
                limits = self._oop_gate_limits(budget, token_cap)
            else:
                grow = self._oop_gate_failed_grow
        self._oop_gate_fail[request_lifetime(req)] = (
            self._oop_gate_signature(),
            limits,
            grow,
            self._oop_gate_failed_cost if kind == "alloc" else None,
            kind,
            self._oop_gate_iter,
            self._short_manager,
            preflight if kind == "prepare" else None,
        )
