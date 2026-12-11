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
from collections import Counter
from typing import Callable, Optional

from tensorrt_llm.llmapi.llm_args import (
    CapacitySchedulerPolicy,
    ContextChunkingPolicy,
    ContextSchedulingPolicy,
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
)


class ScheduleAction(enum.Enum):
    """Result of a per-request scheduling attempt."""

    SCHEDULED = "scheduled"  # success — payload contains tokens etc.
    SKIP = "skip"  # skip this request, continue the loop
    STOP = "stop"  # stop the scheduling loop
    DEFER = "defer"  # retry this request after the rest of this iteration's context order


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

    def hold(self, num_tokens: int, num_requests: int) -> None:
        """Set tokens and request slots aside for requests scheduled later in the iteration."""
        self.num_tokens += num_tokens
        self.num_requests += num_requests

    def release(self, num_tokens: int, num_requests: int) -> None:
        """Return what ``hold`` set aside."""
        self.num_tokens -= num_tokens
        self.num_requests -= num_requests

    def commit_peft(self, req: LlmRequest, peft_pages: int) -> None:
        """Record only PEFT consumption without affecting token/request budgets.

        Used by disagg_gen_init requests which need PEFT accounting but don't
        participate in the forward pass.
        """
        lora_task_id = getattr(req, "lora_task_id", None)
        self._claimed_peft_pages += peft_pages
        self._seen_peft_task_ids.add(lora_task_id)

    def uncommit_peft(self, lora_task_id: int, peft_pages: int) -> None:
        """Release a tentative PEFT reservation that no scheduled request used."""
        if peft_pages > 0 and lora_task_id in self._seen_peft_task_ids:
            self._claimed_peft_pages -= peft_pages
            self._seen_peft_task_ids.discard(lora_task_id)

    # ---- PEFT budget ----

    @property
    def claimed_peft_pages(self) -> int:
        return self._claimed_peft_pages

    def has_seen_peft_task(self, lora_task_id: int) -> bool:
        return lora_task_id in self._seen_peft_task_ids

    def peft_pages_needed(self, req: LlmRequest) -> Optional[int]:
        """Return PEFT pages needed for *req*, or ``None`` if budget exceeded."""
        if self._peft_cache_manager is None:
            return 0
        lora_task_id = getattr(req, "lora_task_id", None)
        if lora_task_id is None:
            return 0
        if lora_task_id in self._seen_peft_task_ids:
            return None if self._claimed_peft_pages > self._max_peft_pages else 0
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


def _in_other_locality_domain(victim, locality_domain_id) -> bool:
    # Pages are allocated per locality domain, so a victim in another
    # domain frees nothing for this request.
    victim_domain = getattr(victim, "py_locality_domain_id", None)
    return (
        isinstance(locality_domain_id, int)
        and isinstance(victim_domain, int)
        and victim_domain != locality_domain_id
    )


class KVCacheV2Scheduler(RequestScheduler):
    """Interleaved scheduler for KV Cache Manager V2.

    Merges capacity checking (KV cache allocation via resize()) and token budget
    assignment into one unified loop.
    """

    # The RemoteMemError a resume raised because the request's KV pages were on a remote cache level that failed: set
    # by _try_allocate_generation and by the context and disagg generation-init admissions, consumed by
    # _on_lost_kv_cache.
    _lost_kv_error: Optional[RemoteMemError] = None
    # (request, error message) of requests that lost KV pages and cannot recompute them; take_lost_kv_requests.
    _lost_kv_requests: tuple = ()
    # Managers whose remote cache level failing stops this rank (recover_lost_kv_per_rank=False); empty otherwise.
    _lockstep_remote_managers: tuple = ()

    _ctx_decoder_held = False
    # Holds since take_decision_counters (see RequestScheduler.take_decision_counters).
    _num_gen_init_cap_holds = 0
    _num_gen_init_transfer_budget_holds = 0
    _num_ctx_decoder_hold_passes = 0
    _num_ctx_decoder_held_requests = 0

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
    ) -> None:
        """``recover_lost_kv_per_rank`` False is for ranks that schedule in lock step (TP without attention DP, CP,
        PP): a failed remote cache level then raises RemoteMemError out of ``schedule_request`` instead of re-matching,
        recomputing or failing the affected requests on this rank alone, which would desynchronize the group."""
        self.remote_tail_phase: RemoteTailPhase | None = None
        self._remote_tail_context_ids: frozenset[int] = frozenset()
        self._remote_tail_generation_ids: frozenset[int] = frozenset()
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
        # Every request runs at exactly max_beam_width (checked on admission).
        self._single_beam = kv_cache_manager.max_beam_width == 1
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
        self._prioritize_first_token_gen = (
            os.environ.get("TLLM_DISAGG_GEN_PRIORITIZE_FIRST_TOKEN", "0") == "1"
        )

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
        self._ctx_demote_skips: dict[int, int] = {}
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
        # ordered as short whose first prepare shows a long remainder goes
        # behind the rest of the iteration.
        self._ctx_demote_exact = self._ctx_demote_uncached_tokens > 0 and exact_context_demotion
        # First-chunk requests ordered as short on the estimate alone this iteration.
        self._ctx_unverified_short: set[int] = set()
        if self._ctx_demote_uncached_tokens:
            logger.info(
                f"KVCacheV2Scheduler: demoting context requests with more than "
                f"{self._ctx_demote_uncached_tokens} uncached tokens left "
                f"(max iterations demoted: {self._ctx_demote_max_iters or 'unbounded'}, "
                f"exact: {self._ctx_demote_exact})"
            )
        elif demote_uncached:
            logger.warning(
                "TLLM_V2_CTX_DEMOTE_UNCACHED_TOKENS needs chunked prefill; context demotion is off"
            )

        # Shortest-uncached-first: context requests with the fewest uncached prompt
        # tokens go first. With a starvation limit, a request pending for more
        # scheduler iterations than that first takes up to a quarter of
        # max_num_tokens in whole chunks, oldest first (see _starved_ctx_shares).
        self._ctx_shortest_first = (
            context_scheduling_policy == ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST
        )
        self._ctx_starvation_iterations = context_starvation_iterations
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
        # In-forward Mamba snapshots (the GDN cache manager's): staging rows
        # per batch, and those left in the batch being scheduled.
        self._inforward_snapshot_rows = kv_cache_manager.inforward_snapshot_rows
        self._inforward_snapshot_rows_left = 0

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

        # `is True`: a manager without the flag reads as off.
        self._swa_scratch_reuse = (
            getattr(kv_cache_manager, "enable_swa_scratch_reuse", False) is True
        )

        # Decoder window whose final-window chunks this pass holds (ctx_decoder_batch.py); 0: none.
        self._ctx_decoder_hold_window = 0
        self._ctx_decoder_held = False

    def set_disagg_transfer_admission_controller(self, controller) -> None:
        """Register the executor's KV-transfer window (DisaggTransferAdmissionController).

        Each pass opens a DisaggTransferAdmissionGate on it. Once the gate closes, generation-init
        requests are skipped without KV allocation: the executor's FCFS transfer admission would
        defer them and revert the allocation.
        """
        self._disagg_transfer_controller = controller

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
            kept, demoted = [], []
            for req in candidates:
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
            candidates = kept + demoted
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
    def scheduling_state_range(
        self,
    ) -> tuple[LlmRequestState, LlmRequestState]:
        return self.no_schedule_until_state, self.no_schedule_after_state

    def schedule_request(
        self, active_requests: RequestList, inflight_request_ids: set[int]
    ) -> SchedulerOutput:
        held_requests, self._transfer_held_requests = self._transfer_held_requests, []
        self._sched_iter += 1
        self._reuse_probes.clear()
        # A level that failed since the last pass (e.g. in an eviction WRITE during prepare_resources) has already
        # dropped pages from this rank's reuse tree only.
        self._raise_if_lockstep_remote_level_failed()
        self._failed_requests: RequestList = []
        active_requests = drop_decoder_context_requests_waiting_for_encoder_output(active_requests)
        # Main scheduling loop
        (
            scheduled_encoder,
            scheduled_ctx,
            scheduled_gen,
            evicted,
            recompute_paused,
            disagg_candidates,
            has_chunking,
        ) = self._schedule_loop(
            active_requests, inflight_request_ids, transfer_held_requests=held_requests
        )
        # One that failed in this pass, e.g. in an eviction WRITE that the C++ retried past it, before the batch runs.
        self._raise_if_lockstep_remote_level_failed()

        # Sort by LoRA task ID
        scheduled_encoder.sort(key=_get_lora_task_id)
        self._sort_requests(scheduled_ctx, scheduled_gen, has_chunking)

        return SchedulerOutput(
            encoder_requests=scheduled_encoder,
            context_requests=scheduled_ctx,
            generation_requests=scheduled_gen,
            paused_requests=evicted,
            recompute_paused_requests=recompute_paused,
            failed_requests=self._failed_requests,
            fitting_disagg_gen_init_requests=disagg_candidates,
            num_fitting_requests=(len(scheduled_encoder) + len(scheduled_ctx) + len(scheduled_gen)),
        )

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

    def _schedule_loop(
        self,
        active_requests,
        inflight_request_ids,
        *,
        defer_remote_tail_context=False,
        transfer_held_requests=(),
        prefix_waits=None,
    ):
        scheduled_ctx: RequestList = []
        scheduled_remote_mode = None
        scheduled_encoder: RequestList = []
        scheduled_gen: RequestList = []
        evicted: RequestList = []
        recompute_paused: RequestList = []
        disagg_candidates: RequestList = []
        scheduled_beam_width = 0
        has_chunking = False

        budget = BudgetTracker(
            self.max_num_tokens,
            self.max_num_requests,
            self.peft_cache_manager,
        )

        # Use indexed iteration (while + req_it_end) so that MAX_UTIL
        # eviction can shrink the range from the tail.
        requests_list = self._filter_remote_tail_phase_requests(list(active_requests))
        if self._gen_paused_ids:
            requests_list = self._filter_paused_requests(requests_list)
        exclusive_remote_mode = None
        if not defer_remote_tail_context and self.remote_tail_phase is not RemoteTailPhase.DECODE:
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

        # Resume deadlines take precedence over the first-token preference.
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
        # PEFT-paused started contexts that reserved PEFT pages, a request slot,
        # and minimum token budget in Phase 1 so Phase 2 can admit them ahead of
        # later requests. Maps py_request_id -> (held_tokens, reserved_peft_pages).
        reserved_paused_ctx: RequestList = []
        reserved_paused_ctx_meta: dict[int, tuple[int, int]] = {}
        # PEFT-paused started contexts skipped in Phase 1 or rejected in Phase 2a;
        # contexts blocked by an earlier reservation are reconsidered in Phase 1b,
        # and any still-unscheduled ones are reported to deadlock detection.
        stalled_paused_ctx: RequestList = []
        failed_reserved_ctx: RequestList = []
        failed_reserved_ids: set[int] = set()
        # Phase 1 indices skipped or unvisited after a paused-context reservation
        # (or held behind paused_peft_barrier), reconsidered in Phase 1b if a
        # reserved context fails.
        phase1_blocked_indices: list[int] = []
        phase1_barrier_blocked_indices: list[int] = []
        phase1_break_it: Optional[int] = None
        pre_reserve_peft_waiter_arrival: Optional[int] = None
        # Index of each pending context request in requests_list.
        pending_ctx_index: dict[int, int] = {}

        # Pre-claim PEFT pages for every request that currently holds an active
        # device adapter: terminal requests awaiting release in the overlap
        # executor, and started requests (decodes and started context chunks)
        # whose PEFT ownership has not been paused. Pre-claiming up front keeps
        # their adapters accounted for even when they are omitted from this
        # batch (GEN preemption, phase 2 context chunks checked after phase 1
        # resumes, KV-suspended requests awaiting post-batch PEFT pause, or
        # rebalance-suspended requests that still own PEFT).
        if self.peft_cache_manager is not None:
            # Transfer-held requests still pin resident adapters but cannot contribute prefixes.
            for req in transfer_held_requests:
                if req.lora_task_id is not None and self.peft_cache_manager.is_task_cached_device(
                    req.lora_task_id
                ):
                    budget.pre_claim_peft(req)
            for req in active_requests:
                tid = getattr(req, "lora_task_id", None)
                if tid is None or budget.has_seen_peft_task(tid):
                    continue
                if (
                    req.state_value == self._gen_to_complete_state_value
                    or (
                        self._is_started_request(req)
                        and not (req.is_generation_only_request and req.py_decoding_iter == 0)
                    )
                ) and not self.peft_cache_manager.is_paused(req):
                    budget.pre_claim_peft(req)
                elif (
                    req.request_id in inflight_request_ids
                    and req.lora_task_id is not None
                    and self.peft_cache_manager.is_task_cached_device(req.lora_task_id)
                ):
                    budget.pre_claim_peft(req)

        # --- Phase 1: generation / disagg only ---
        # Membership costs two binding calls per request; the set is usually empty.
        has_inflight = len(inflight_request_ids) > 0

        # Earliest arrival position in active_requests of a request that needs
        # to acquire a LoRA adapter this pass (PEFT-paused decode/started chunk,
        # DISAGG_GENERATION_INIT, or first-step gen-only decode) and cannot fit
        # in the device PEFT budget. Skipping it instead of breaking lets active
        # holders behind it run and drain the resident adapter, while holding
        # newer LoRA arrivals behind its arrival position preserves FCFS order
        # so steady traffic on the resident adapter cannot starve it.
        peft_waiter_arrival: Optional[int] = None
        paused_peft_barrier: Optional[int] = None
        arrival_pos: Optional[dict[int, int]] = None

        def record_peft_waiter(waiting_req: LlmRequest) -> None:
            nonlocal peft_waiter_arrival, arrival_pos
            if arrival_pos is None:
                arrival_pos = {id(r): idx for idx, r in enumerate(active_requests)}
            pos = arrival_pos.get(id(waiting_req))
            if pos is not None and (peft_waiter_arrival is None or pos < peft_waiter_arrival):
                peft_waiter_arrival = pos

        def is_held_behind_peft_waiter(
            candidate: LlmRequest, *, include_paused_barrier: bool = False
        ) -> bool:
            barrier = peft_waiter_arrival
            if include_paused_barrier and paused_peft_barrier is not None:
                barrier = (
                    paused_peft_barrier if barrier is None else min(barrier, paused_peft_barrier)
                )
            if barrier is None or getattr(candidate, "lora_task_id", None) is None:
                return False
            assert arrival_pos is not None
            pos = arrival_pos.get(id(candidate))
            return pos is not None and pos > barrier

        def compute_paused_peft_barrier(exclude_ids: set[int]) -> Optional[int]:
            nonlocal arrival_pos
            barrier: Optional[int] = None
            if self.peft_cache_manager is None or not self._prioritize_first_token_gen:
                return None
            # _prioritize_first_token_gen moves newer iter-0 requests ahead of
            # older paused requests in requests_list. Hold those reordered
            # newcomers behind any older un-inflight PEFT-paused request whose
            # adapter is not yet claimed so they cannot steal freed or partially
            # free PEFT capacity and starve it.
            for candidate in requests_list:
                if exclude_ids and candidate.py_request_id in exclude_ids:
                    continue
                if has_inflight and candidate.request_id in inflight_request_ids:
                    continue
                tid = getattr(candidate, "lora_task_id", None)
                if tid is None or budget.has_seen_peft_task(tid):
                    continue
                if not self.peft_cache_manager.is_paused(candidate):
                    continue
                cand_state = candidate.state_value
                if not (
                    cand_state >= self._no_schedule_until_state_value
                    and cand_state < self._no_schedule_after_state_value
                ):
                    continue
                if cand_state == self._encoder_init_state_value or (
                    cand_state == self._context_init_state_value
                    and candidate.is_first_context_chunk
                ):
                    continue
                if (
                    exclusive_remote_mode is not None
                    and cand_state != self._context_init_state_value
                ):
                    continue
                if arrival_pos is None:
                    arrival_pos = {id(r): idx for idx, r in enumerate(active_requests)}
                pos = arrival_pos.get(id(candidate))
                if pos is not None and (barrier is None or pos < barrier):
                    barrier = pos
            return barrier

        paused_peft_barrier = compute_paused_peft_barrier(failed_reserved_ids)

        def try_phase1_index(idx: int, *, is_retry: bool) -> bool:
            nonlocal req_it_end, scheduled_beam_width, phase1_break_it
            nonlocal pre_reserve_peft_waiter_arrival

            if idx >= req_it_end or idx in recompute_pause_state.victim_indices:
                return True

            req = requests_list[idx]

            # --- Filter ---
            if has_inflight and req.request_id in inflight_request_ids:
                return True
            if is_retry and (
                req.py_request_id in failed_reserved_ids
                or any(
                    r is req
                    for r in (
                        *scheduled_gen,
                        *scheduled_ctx,
                        *scheduled_encoder,
                        *disagg_candidates,
                    )
                )
            ):
                return True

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
                if (
                    self.max_gen_init_admissions_per_pass is not None
                    and len(disagg_candidates) >= self.max_gen_init_admissions_per_pass
                ):
                    # Admitted in a later pass, in order.
                    self._num_gen_init_cap_holds += 1
                    return True
                if is_held_behind_peft_waiter(req, include_paused_barrier=True):
                    if reserved_paused_ctx:
                        phase1_blocked_indices.append(idx)
                    elif paused_peft_barrier is not None:
                        phase1_barrier_blocked_indices.append(idx)
                    return True
                peft_pages = budget.peft_pages_needed(req)
                if peft_pages is None:
                    record_peft_waiter(req)
                    if reserved_paused_ctx:
                        phase1_blocked_indices.append(idx)
                    return True

                if disagg_gate is not None and disagg_gate.closed:
                    # The KV-transfer budget of this pass is exhausted: the executor's FCFS admission
                    # defers every candidate after the one that closed the gate and reverts its KV,
                    # so do not allocate it. PEFT is charged as for such a deferred candidate, so the
                    # rest of the pass sees the same budget as without the gate.
                    disagg_gate.num_skipped += 1
                    self._num_gen_init_transfer_budget_holds += 1
                    if peft_pages > 0:
                        budget.commit_peft(req, peft_pages)
                    return True

                action, tokens = self._try_schedule_disagg_gen_init(req, budget)
                if action is ScheduleAction.STOP:
                    return False
                if action is ScheduleAction.SKIP:
                    return True
                disagg_candidates.append(req)
                if disagg_gate is not None:
                    disagg_gate.observe_candidate(req)
                # Disagg requests only commit PEFT (not num_requests/num_tokens)
                # because they don't participate in the forward pass. Counting
                # them toward num_requests would steal batch slots from gen/ctx
                # and delay KV transfer initiation. IndexMapper slot availability
                # (via prepare_context) is the real capacity guard.
                if peft_pages > 0:
                    budget.commit_peft(req, peft_pages)
                return True

            # Budget check for non-disagg requests (disagg bypasses this
            # because it doesn't participate in the forward pass).
            if budget.requests_full:
                if reserved_paused_ctx:
                    phase1_break_it = idx
                return False

            if not (
                req_state_value >= self._no_schedule_until_state_value
                and req_state_value < self._no_schedule_after_state_value
            ):
                return True

            # --- Dispatch by request type ---
            if (
                req_state_value == self._encoder_init_state_value
                or req_state_value == self._context_init_state_value
            ):
                # A PEFT-paused started context chunk needs device PEFT capacity
                # in FCFS order just like a PEFT-paused decode. Reserve its
                # request slot and minimum token budget alongside its PEFT pages
                # so later Phase 1 requests cannot fill the batch and leave the
                # reserved PEFT pages unused in Phase 2.
                if (
                    self.peft_cache_manager is not None
                    and req_state_value == self._context_init_state_value
                    and not req.is_first_context_chunk
                    and getattr(req, "lora_task_id", None) is not None
                    and self.peft_cache_manager.is_paused(req)
                ):
                    if is_held_behind_peft_waiter(req):
                        stalled_paused_ctx.append(req)
                        if reserved_paused_ctx:
                            phase1_blocked_indices.append(idx)
                        return True
                    held_tokens = self._paused_ctx_reserve_tokens(
                        req, budget, defer_remote_tail_context, exclusive_remote_mode
                    )
                    if held_tokens is None:
                        # Cannot fit in Phase 2 this pass; do not hold PEFT
                        # capacity away from later requests.
                        remote_mode = getattr(req, "py_csa2_remote_tail_mode", None)
                        excluded_by_remote_mode = (
                            defer_remote_tail_context and remote_mode is not None
                        ) or (
                            exclusive_remote_mode is not None
                            and remote_mode != exclusive_remote_mode
                        )
                        if not excluded_by_remote_mode:
                            stalled_paused_ctx.append(req)
                        if reserved_paused_ctx:
                            phase1_blocked_indices.append(idx)
                        return True
                    peft_pages = budget.peft_pages_needed(req)
                    if peft_pages is None:
                        record_peft_waiter(req)
                        stalled_paused_ctx.append(req)
                        if reserved_paused_ctx:
                            phase1_blocked_indices.append(idx)
                        return True
                    if peft_pages > 0:
                        if not reserved_paused_ctx:
                            pre_reserve_peft_waiter_arrival = peft_waiter_arrival
                        budget.commit_peft(req, peft_pages)
                        budget.hold(held_tokens, 1)
                        reserved_paused_ctx.append(req)
                        reserved_paused_ctx_meta[req.py_request_id] = (held_tokens, peft_pages)
                        pending_ctx_index[req.py_request_id] = idx
                        return True
                # Defer to phase 2 so gen PEFT budget is settled first.
                if (
                    req.py_request_id not in pending_ctx_index
                    and req.py_request_id not in failed_reserved_ids
                ):
                    pending_ctx.append(req)
                    pending_ctx_index[req.py_request_id] = idx
                return True

            if exclusive_remote_mode is not None:
                # Source-only batches harvest the preceding decode on CPU
                # without launching its next step. On resume, use the host
                # token count rather than the one-step-behind overlap path.
                self._clear_request_runtime_state(req)
                return True
            is_first_step_gen_only = req.is_generation_only_request and req.py_decoding_iter == 0
            if is_first_step_gen_only and is_held_behind_peft_waiter(
                req, include_paused_barrier=True
            ):
                if reserved_paused_ctx:
                    phase1_blocked_indices.append(idx)
                elif paused_peft_barrier is not None:
                    phase1_barrier_blocked_indices.append(idx)
                return True
            if (
                peft_waiter_arrival is not None
                and self.peft_cache_manager is not None
                and is_held_behind_peft_waiter(req)
                and self.peft_cache_manager.is_paused(req)
            ):
                if reserved_paused_ctx:
                    phase1_blocked_indices.append(idx)
                return True
            peft_pages = budget.peft_pages_needed(req)
            if peft_pages is None:
                if self.peft_cache_manager is not None and (
                    is_first_step_gen_only or self.peft_cache_manager.is_paused(req)
                ):
                    record_peft_waiter(req)
                    if reserved_paused_ctx:
                        phase1_blocked_indices.append(idx)
                    return True
                if reserved_paused_ctx:
                    phase1_break_it = idx
                return False
            prev_evicted = len(evicted)
            prev_recompute = len(recompute_paused)
            # In Phase 1b, requests at indices > idx may already have been
            # admitted in Phase 1 or Phase 2a; protect them from eviction and
            # recompute pause.
            gen_protected_ids = (
                inflight_request_ids
                if not is_retry
                else inflight_request_ids
                | {r.request_id for r in scheduled_gen}
                | {r.request_id for r in scheduled_ctx}
                | {r.request_id for r in scheduled_encoder}
                | {r.request_id for r in disagg_candidates}
            )
            self._last_lost_kv_request_id = None
            action, tokens, scheduled_beam_width, req_it_end = self._try_schedule_generation(
                req,
                budget,
                requests_list,
                idx,
                req_it_end,
                recompute_pause_state,
                evicted,
                recompute_paused,
                gen_protected_ids,
                scheduled_beam_width,
            )
            if action is ScheduleAction.STOP:
                if (
                    reserved_paused_ctx
                    and len(evicted) == prev_evicted
                    and len(recompute_paused) == prev_recompute
                ):
                    phase1_break_it = idx
                return False
            if action is ScheduleAction.SKIP:
                if reserved_paused_ctx and self._last_lost_kv_request_id != req.py_request_id:
                    phase1_blocked_indices.append(idx)
                return True
            scheduled_gen.append(req)
            budget.commit(req, tokens, peft_pages)
            return True

        while req_it < req_it_end:
            if not try_phase1_index(req_it, is_retry=False):
                break
            req_it += 1

        # Requests whose pages were given up during this pass. A victim that is
        # itself a started context request still sits in pending_ctx, so
        # re-admitting it would spend the pages its own preemption released.
        preempted_ids: set[int] = set()
        arrival_ctx: RequestList = []
        demoted_ids: set[int] = set()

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
            )

        def release_unused_reserved_peft(failed_req: LlmRequest, reserved_peft: int) -> None:
            if reserved_peft <= 0:
                return
            tid = getattr(failed_req, "lora_task_id", None)
            if tid is not None and not any(
                getattr(r, "lora_task_id", None) == tid
                for r in (*scheduled_gen, *disagg_candidates, *scheduled_ctx, *scheduled_encoder)
            ):
                budget.uncommit_peft(tid, reserved_peft)

        ctx_stopped = False
        phase2a_snapshots_armed = False
        # --- Phase 2a / 1b: admit PEFT-paused started contexts that reserved
        # capacity in Phase 1; if any fails without preempting a victim, release
        # its reservation and retry blocked Phase 1 work (preserving FCFS
        # reservation for any subsequent paused started context). ---
        while reserved_paused_ctx:
            batch_reserved = reserved_paused_ctx
            reserved_paused_ctx = []
            round_failed = False
            # Avoid in-forward Mamba snapshots if a Phase 1b retry may still add
            # a generation request into this same batch.
            if not phase2a_snapshots_armed:
                phase2a_snapshots_armed = not (
                    scheduled_gen
                    or phase1_blocked_indices
                    or phase1_barrier_blocked_indices
                    or phase1_break_it is not None
                )
                self._inforward_snapshot_rows_left = (
                    self._inforward_snapshot_rows if phase2a_snapshots_armed else 0
                )
            for req in batch_reserved:
                reserved_peft = 0
                meta = reserved_paused_ctx_meta.pop(req.py_request_id, None)
                if meta is not None:
                    held_tokens, reserved_peft = meta
                    budget.release(held_tokens, 1)
                was_kv_active = self.kv_cache_manager.is_request_active(req.py_request_id)
                self._last_lost_kv_request_id = None
                admitted = False
                try:
                    if preempted_ids or budget.requests_full:
                        continue
                    if self.chunking_enabled and not self._has_context_chunk_budget(budget):
                        continue
                    if req.py_request_id in preempted_ids:
                        continue
                    remote_mode = getattr(req, "py_csa2_remote_tail_mode", None)
                    if defer_remote_tail_context and remote_mode is not None:
                        continue
                    if exclusive_remote_mode is not None and remote_mode != exclusive_remote_mode:
                        continue
                    if remote_mode == "destination" and not budget.can_fit_tokens(
                        req.context_remaining_length
                    ):
                        continue
                    if (
                        scheduled_ctx
                        and remote_mode != scheduled_remote_mode
                        and (remote_mode == "source" or scheduled_remote_mode == "source")
                    ):
                        continue
                    peft_pages = budget.peft_pages_needed(req)
                    if peft_pages is None:
                        continue
                    try:
                        action, tokens, chunking_flag = self._try_schedule_context(
                            req, budget, preempt_for_pages, None
                        )
                    except RemoteMemError as error:
                        self._lost_kv_error = error
                        action = self._on_lost_kv_cache(req, inflight_request_ids, recompute_paused)
                    if action is ScheduleAction.STOP:
                        ctx_stopped = True
                        continue
                    if action is ScheduleAction.SKIP:
                        continue
                    has_chunking = has_chunking or chunking_flag
                    scheduled_ctx.append(req)
                    if self._prefix_wait_planner is not None:
                        self._prefix_wait_planner.add_owner(req)
                    if len(scheduled_ctx) == 1:
                        scheduled_remote_mode = remote_mode
                    budget.commit(req, tokens, peft_pages)
                    admitted = True
                finally:
                    if not admitted:
                        if (
                            not was_kv_active
                            and self._last_lost_kv_request_id != req.py_request_id
                            and self.kv_cache_manager.is_request_active(req.py_request_id)
                        ):
                            self._suspend_request(req)
                        release_unused_reserved_peft(req, reserved_peft)
                        failed_reserved_ctx.append(req)
                        failed_reserved_ids.add(req.py_request_id)
                        round_failed = True

            # --- Phase 1b: retry Phase 1 work blocked by a failed reservation ---
            # Even if _try_schedule_context_full returned STOP (setting
            # ctx_stopped for Phase 2b contexts), retry Phase 1 candidates
            # whenever no victim was preempted for the failed context.
            if (
                round_failed
                and not preempted_ids
                and (
                    phase1_blocked_indices
                    or phase1_barrier_blocked_indices
                    or phase1_break_it is not None
                )
            ):
                retry_indices = sorted(
                    set(phase1_blocked_indices)
                    | set(phase1_barrier_blocked_indices)
                    | (
                        set(range(phase1_break_it, req_it_end))
                        if phase1_break_it is not None
                        else set()
                    )
                )
                phase1_blocked_indices = []
                phase1_barrier_blocked_indices = []
                phase1_break_it = None
                peft_waiter_arrival = pre_reserve_peft_waiter_arrival
                paused_peft_barrier = compute_paused_peft_barrier(failed_reserved_ids)
                for idx in retry_indices:
                    if idx >= req_it_end:
                        break
                    if not try_phase1_index(idx, is_retry=True):
                        break
                if pending_ctx and (evicted or recompute_paused):
                    dropped_ids = {r.py_request_id for r in evicted} | {
                        r.py_request_id for r in recompute_paused
                    }
                    pending_ctx = [r for r in pending_ctx if r.py_request_id not in dropped_ids]

        # Hold new LoRA arrivals (first-chunk context / encoder) behind any
        # earlier PEFT waiter before demotion aging or prefix-wait planning.
        # Non-LoRA requests and already-started context chunks keep running so
        # the resident adapter drains.
        if peft_waiter_arrival is not None and pending_ctx:
            pending_ctx = [
                req
                for req in pending_ctx
                if not (
                    (
                        req.state_value == self._encoder_init_state_value
                        or req.is_first_context_chunk
                    )
                    and is_held_behind_peft_waiter(req)
                )
            ]

        # Long-prefill demotion (see __init__). Reorder here rather than on
        # requests_list: phase 1 walks that list by index, pending_ctx is this
        # loop's own.
        arrival_ctx = pending_ctx
        if self._ctx_demote_uncached_tokens:
            pending_ctx, demoted_ids = self._defer_long_context(pending_ctx)

        # --- Phase 2b: schedule deferred context / encoder requests ---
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
            requests_list,
            scheduled_ctx + pending_ctx if scheduled_ctx else pending_ctx,
            inflight_request_ids,
        )
        if contributed_blocks is not None and scheduled_ctx:
            for req in scheduled_ctx:
                if self.kv_cache_manager.context_reuse_claim_limit(req) == 0:
                    continue
                block = self.kv_cache_manager.probe_first_new_block_key(req)
                if block is not None:
                    contributed_blocks.add(block)
        # A deferral behind an in-flight contributor leaves nothing on any of
        # the scheduled lists, so the deadlock detector below would read the
        # iteration as a stall even though the contributor is running. Deferring
        # is itself the progress in that case.
        deferred_behind_contributor = False
        # Only context-only batches take Mamba snapshots inside the forward.
        # Preserve any remaining allowance already decremented by Phase 2a.
        if not phase2a_snapshots_armed:
            self._inforward_snapshot_rows_left = (
                0 if scheduled_gen else self._inforward_snapshot_rows
            )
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

        if self._ctx_shortest_first and len(pending_ctx) > 1:
            pending_ctx = self._order_ctx_shortest_first(pending_ctx)
        starved_ctx: RequestList = []
        if self._ctx_starvation_iterations is not None:
            pending_ctx, starved_ctx = self._split_starved_ctx(pending_ctx)
        # After any reordering: pre-grown requests go first in each pass so no
        # other request takes the budget their replay needs (stable sort).
        if self._swa_scratch_reuse:
            pending_ctx, starved_ctx = (
                sorted(
                    reqs,
                    key=lambda r: not (
                        r.state_value == self._context_init_state_value
                        and self._pregrown_context_tokens(r) > 0
                    ),
                )
                for reqs in (pending_ctx, starved_ctx)
            )
        # New requests that wait for a prefix another request prefills, planned
        # in scheduling order. Planned once per schedule_request, so a retry
        # below spends no wait budget.
        all_phase2_ctx = (
            scheduled_ctx + pending_ctx + starved_ctx
            if scheduled_ctx
            else pending_ctx + starved_ctx
        )
        if prefix_waits is None:
            prefix_waits = (
                self._prefix_wait_planner.plan(all_phase2_ctx)
                if self._prefix_wait_planner is not None and all_phase2_ctx
                else {}
            )
            if prefix_waits:
                self.kv_cache_manager.count_prefix_waits(len(prefix_waits))
        if self._ctx_demote_exact and prefix_waits:
            # The probe of a waiting request predates the prefix it waits for;
            # it is probed again once it stops waiting.
            for req in all_phase2_ctx:
                if req.py_request_id in prefix_waits:
                    req.py_uncached_prefill_probed = False

        starved_shares: list[int] = []
        starved_held = False
        held = 0
        for pass_kind, ctx_requests in (("normal", pending_ctx), ("starved", starved_ctx)):
            if pass_kind == "normal":
                if ctx_stopped:
                    break
                # Starved requests are scheduled after the others, but their
                # first shares and request slots are held back while the others
                # fill the budget.
                if starved_ctx:
                    starved_shares = self._starved_ctx_shares(starved_ctx, budget)
                    budget.hold(sum(starved_shares), len(starved_ctx))
                    starved_held = True
            elif pass_kind == "starved":
                if not starved_ctx:
                    break
                if starved_held:
                    held = sum(starved_shares)
                    budget.release(held, len(starved_ctx))
                    starved_held = False
                if ctx_stopped:
                    break
            # A DEFER re-appends its request to the tail of this pass, so the
            # pass iterates over its own copy.
            ctx_requests = list(ctx_requests)
            for idx, req in enumerate(ctx_requests):
                token_cap = None
                if pass_kind == "starved":
                    # Its own share plus what the shortest-first fill left,
                    # minus the shares still held for the starved requests after it.
                    held -= starved_shares[idx]
                    token_cap = budget.remaining_tokens - held
                if budget.requests_full:
                    break
                if req.py_request_id in prefix_waits:
                    # A request new in this pass only prefills the prefix if it was
                    # admitted ahead of this one. A prefix wait is not progress; see
                    # the invariant below.
                    owner_id = prefix_waits[req.py_request_id]
                    if owner_id is None or any(r.py_request_id == owner_id for r in scheduled_ctx):
                        continue
                # A radix probe cannot affect admission once the chunk token budget
                # is exhausted. Keep scanning: an encoder request may still fit.
                if (
                    self.chunking_enabled
                    and req.state_value == self._context_init_state_value
                    and not self._has_context_chunk_budget(budget)
                ):
                    continue
                if scheduled_ctx and self._first_chunk_waits_for_budget(req, budget):
                    continue
                if req.py_request_id in preempted_ids:
                    continue
                remote_mode = getattr(req, "py_csa2_remote_tail_mode", None)
                if defer_remote_tail_context and remote_mode is not None:
                    continue
                if exclusive_remote_mode is not None and remote_mode != exclusive_remote_mode:
                    continue
                # Destination replay is atomic; source prefix processing may be chunked.
                if remote_mode == "destination" and not budget.can_fit_tokens(
                    req.context_remaining_length
                ):
                    continue
                if (
                    scheduled_ctx
                    and remote_mode != scheduled_remote_mode
                    and (remote_mode == "source" or scheduled_remote_mode == "source")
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
                        self._lost_kv_error = error
                        action = self._on_lost_kv_cache(req, inflight_request_ids, recompute_paused)
                    if action is ScheduleAction.STOP:
                        ctx_stopped = True
                        break
                    if action is ScheduleAction.SKIP:
                        continue
                    if action is ScheduleAction.DEFER:
                        # Ordered as short, prepared, found long: it goes behind
                        # the rest of this pass and counts as demoted for aging.
                        # Starved requests carry a token cap and are never deferred.
                        demoted_ids.add(req.py_request_id)
                        ctx_requests.append(req)
                        continue
                    has_chunking = has_chunking or chunking_flag
                    scheduled_ctx.append(req)
                    if self._prefix_wait_planner is not None:
                        self._prefix_wait_planner.add_owner(req)
                    if len(scheduled_ctx) == 1:
                        scheduled_remote_mode = remote_mode
                    budget.commit(req, tokens, peft_pages)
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

        self._prev_first_chunk_contributors = first_chunk_contributors

        made_progress = bool(
            scheduled_gen
            or scheduled_ctx
            or scheduled_encoder
            or disagg_candidates
            or evicted
            or recompute_paused
            or deferred_behind_contributor
            # A decoder-batching hold defers a request by one pass on purpose.
            or self._ctx_decoder_held
        )
        if (
            self.remote_tail_phase is None
            and exclusive_remote_mode is not None
            and not made_progress
        ):
            # A non-ADP replay that cannot acquire KV must let decode release
            # pages. Retry admission without replay; keep its forward isolated.
            # Pass every active request so the retry keeps the PEFT claims of
            # paused decodes, which requests_list has already dropped.
            return self._schedule_loop(
                active_requests,
                inflight_request_ids,
                defer_remote_tail_context=True,
                prefix_waits=prefix_waits,
            )

        if self._ctx_demote_uncached_tokens:
            # Iterations spent demoted. Rebuilt every iteration from the
            # requests demoted in it, so it cannot leak.
            self._ctx_demote_skips = {
                rid: self._ctx_demote_skips.get(rid, 0) + 1 for rid in demoted_ids
            }
            self._ctx_demote_released.intersection_update(
                req.py_request_id for req in active_requests
            )

        # A PEFT waiter whose resident holder is temporarily absent from this
        # pass (paused in place under GEN preemption, in flight, or finishing)
        # is not a KV deadlock, but does not suppress remote-tail fallback.
        deferred_for_peft_waiter = (
            not made_progress
            and peft_waiter_arrival is not None
            and budget.claimed_peft_pages > 0
            and (
                bool(self._gen_paused_ids)
                or has_inflight
                or any(r.state_value == self._gen_to_complete_state_value for r in active_requests)
            )
        )
        deadlock_ctx_candidates = pending_ctx
        if starved_ctx or failed_reserved_ctx or stalled_paused_ctx:
            seen_ctx_ids = {r.py_request_id for r in pending_ctx}
            seen_ctx_ids.update(r.py_request_id for r in scheduled_ctx)
            deadlock_ctx_candidates = list(pending_ctx)
            for req in (*starved_ctx, *failed_reserved_ctx, *stalled_paused_ctx):
                if req.py_request_id not in seen_ctx_ids:
                    deadlock_ctx_candidates.append(req)
                    seen_ctx_ids.add(req.py_request_id)
        # Phase and frozen-membership deferrals are not KV capacity stalls.
        self._detect_deadlock(
            requests_list,
            inflight_request_ids,
            deadlock_ctx_candidates,
            preempted_ids,
            made_progress=made_progress or deferred_for_peft_waiter,
        )
        if disagg_gate is not None and disagg_gate.num_skipped:
            logger.debug(
                f"Disagg transfer budget exhausted: skipped KV allocation for "
                f"{disagg_gate.num_skipped} generation-init requests"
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

    # ---- Long-prefill demotion ----

    def _is_long_context(self, req: LlmRequest) -> bool:
        """Whether the router's uncached-prefill estimate exceeds the threshold
        and, once mid-prefill, more than the threshold is actually left. A
        request without an estimate is never long. No radix probe here unless
        exact demotion is on (then at most one per request): it would walk the
        whole prompt for every request on every iteration."""
        if req.state_value == self._encoder_init_state_value:
            return False
        estimate = req.py_uncached_prefill_tokens
        if estimate is None:
            return False
        threshold = self._ctx_demote_uncached_tokens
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

    def _defer_long_context(self, pending_ctx: RequestList) -> tuple[RequestList, set[int]]:
        """Move long requests to the tail of this iteration's context order,
        and hold requests without an estimate behind started demoted prefills.

        Returns the new order and the ids demoted. With exact demotion also
        records which requests were kept on the estimate alone (see
        _try_schedule_context_chunked).
        """
        keep: RequestList = []
        deferred: RequestList = []
        self._ctx_unverified_short = set()
        for req in pending_ctx:
            rid = req.py_request_id
            if rid not in self._ctx_demote_released and self._is_long_context(req):
                aged_out = (
                    self._ctx_demote_max_iters > 0
                    and self._ctx_demote_skips.get(rid, 0) >= self._ctx_demote_max_iters
                )
                if not aged_out:
                    deferred.append(req)
                    continue
                # Let through for good: a released request keeps its arrival
                # order to the end of its prefill. Demoted again, a started
                # prefill would hold its KV blocks without progress; a chunk
                # that finds no pages is skipped, not suspended, so enough of
                # them fill the pool and no context request can allocate.
                self._ctx_demote_released.add(rid)
            elif (
                self._ctx_demote_exact
                and rid not in self._ctx_demote_released
                and req.py_uncached_prefill_tokens is not None
                and req.context_current_position == 0
                and not self._holds_context_cache(req)
            ):
                self._ctx_unverified_short.add(req.py_request_id)
            keep.append(req)
        demoted = {req.py_request_id for req in deferred}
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
                return keep + deferred[: last + 1] + held + deferred[last + 1 :], demoted
        return keep + deferred, demoted

    def _started_context(self, req: LlmRequest) -> bool:
        """Whether *req* has begun its prefill, so that parking it would hold its pages."""
        return req.context_current_position > 0 or self._holds_context_cache(req)

    # ---- Shortest-uncached-first context order ----

    def _uncached_tokens(self, req: LlmRequest) -> int:
        """Prompt tokens *req* still has to compute, net of reusable cached blocks.

        A first-chunk request has not claimed its reusable prefix yet, so its
        remaining length still counts it; the prefix is probed once per
        scheduling pass, without claiming pages, and capped like the claim
        (``context_reuse_claim_limit``).
        """
        remaining = req.context_remaining_length
        if not req.is_first_context_chunk:
            return remaining
        if req.py_request_id not in self._reuse_probes:
            self._reuse_probes[req.py_request_id] = self._probe_claimable_reuse(req)
        reusable = self._reuse_probes[req.py_request_id]
        if reusable is None:
            return remaining
        return remaining - min(max(reusable - req.context_current_position, 0), remaining)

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

    def _order_ctx_shortest_first(self, pending_ctx: RequestList) -> RequestList:
        """Order context requests by uncached prompt tokens, fewest first.

        The sort is stable, so requests with equal counts keep their arrival
        order. A list with encoder requests keeps arrival order.
        """
        if any(req.state_value != self._context_init_state_value for req in pending_ctx):
            return pending_ctx
        keyed = sorted(
            ((self._uncached_tokens(req), pos, req) for pos, req in enumerate(pending_ctx)),
            key=lambda item: item[:2],
        )
        return [req for _, _, req in keyed]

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

        A share is up to a quarter of max_num_tokens but at least one chunk unit, in whole chunk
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
            uncached = self._uncached_tokens(req)
            share = max(0, min(uncached, cap, left))
            if share < uncached:
                share = share // unit * unit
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
        try:
            prepared = self.kv_cache_manager.prepare_disagg_gen_init(req)
        except RemoteMemError as error:
            # Its prefix match resumed pages a failed remote cache level took with it: drop the match, and the next
            # pass matches again without them.
            self._lost_kv_error = error
            return self._on_lost_kv_cache(req, set(), []), 0
        if not prepared:
            if disagg_diagnostics.DISAGG_TRANSFER_DIAGNOSTICS_ENABLED:
                disagg_diagnostics.emit_kv_admission_result(
                    req, self.kv_cache_manager, admitted=False
                )
            logger.debug("prepare_disagg_gen_init failed for request %s", req.py_request_id)
            return ScheduleAction.SKIP, 0
        return ScheduleAction.SCHEDULED, 0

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
        """
        first_chunk = req.is_first_context_chunk
        if self.chunking_enabled:
            if (
                self._ctx_shortest_first
                and first_chunk
                and not self._holds_context_cache(req)
                and not self._first_chunk_fits_budget(req, budget, token_cap)
            ):
                # Nothing is claimed yet, so there is nothing to release.
                return ScheduleAction.SKIP, 0, False
            result = self._try_schedule_context_chunked(req, budget, preempt_for_pages, token_cap)
        else:
            result = self._try_schedule_context_full(req, budget, preempt_for_pages)

        if first_chunk and result[0] is not ScheduleAction.SCHEDULED:
            # Failed admission must not retain prefix-reuse holds. Suspension
            # alone cannot release them when the last cache tier is full.
            self.release_context_admission(req)

        return result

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
            self._preempt_for_resume(req, preempt_for_pages)
            return ScheduleAction.STOP, 0, False

        context_tokens = req.context_remaining_length
        recovery_rows = self.kv_cache_manager.context_replay_tokens(req)
        replay_tokens = recovery_rows or 0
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
        if not self._try_allocate_context(req, context_tokens + draft_len):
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

    def _has_context_chunk_budget(self, budget: BudgetTracker) -> bool:
        remaining = budget.remaining_tokens
        return remaining is None or (
            remaining > 0
            and (
                self.chunking_policy == ContextChunkingPolicy.FORCE_CHUNK
                or remaining >= self.chunk_unit_size
            )
        )

    def _paused_ctx_reserve_tokens(
        self,
        req: LlmRequest,
        budget: BudgetTracker,
        defer_remote_tail_context: bool,
        exclusive_remote_mode: Optional[str],
    ) -> Optional[int]:
        """Minimum tokens to hold in Phase 1 for a PEFT-paused started context,
        or ``None`` if Phase 2 cannot admit *req* under current pass filters or
        token budget."""
        remote_mode = getattr(req, "py_csa2_remote_tail_mode", None)
        if defer_remote_tail_context and remote_mode is not None:
            return None
        if exclusive_remote_mode is not None and remote_mode != exclusive_remote_mode:
            return None
        if remote_mode == "destination" and not budget.can_fit_tokens(req.context_remaining_length):
            return None
        if self.chunking_enabled:
            if not self._has_context_chunk_budget(budget):
                return None
            if budget.max_num_tokens is None:
                return 0
            if remote_mode == "destination":
                return req.context_remaining_length
            replay_tokens = self.kv_cache_manager.context_replay_tokens(req) or 0
            pregrown = self._pregrown_context_tokens(req)
            min_chunk = min(req.context_remaining_length, self.chunk_unit_size)
            if self.chunking_policy == ContextChunkingPolicy.FORCE_CHUNK:
                snapshot_points = getattr(req, "expect_snapshot_points", None)
                if isinstance(snapshot_points, list):
                    pos = req.context_current_position
                    next_point = min((p for p in snapshot_points if p > pos), default=None)
                    if next_point is not None:
                        min_chunk = min(min_chunk, next_point - pos)
                if pregrown > 0:
                    min_chunk = max(min_chunk, pregrown)
                min_tokens = replay_tokens + min_chunk
            else:
                if pregrown > 0:
                    min_chunk = max(min_chunk, pregrown)
                min_tokens = max(self.chunk_unit_size, replay_tokens + min_chunk)
            if not budget.can_fit_tokens(min_tokens):
                return None
            return min_tokens
        draft_len = get_draft_token_length(req)
        replay_tokens = self.kv_cache_manager.context_replay_tokens(req) or 0
        min_tokens = req.context_remaining_length + replay_tokens + draft_len
        if not budget.can_fit_tokens(min_tokens):
            return None
        return min_tokens if budget.max_num_tokens is not None else 0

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
        inforward_point = None
        if self._inforward_snapshot_rows:
            # A mark from an earlier pass whose batch did not run this request
            # must not outlive that pass.
            req.py_mamba_inforward_snapshot_point = None

        if not self._has_context_chunk_budget(budget):
            return ScheduleAction.SKIP, 0, False

        # Prepare context (create _KVCache, block reuse, resume — no resize)
        if not self._prepare_context_pair(req):
            logger.debug(f"prepare_context failed for chunked context request {req.py_request_id}")
            if self._preempt_for_resume(req, preempt_for_pages):
                return ScheduleAction.STOP, 0, False
            return ScheduleAction.SKIP, 0, False

        if req.py_request_id in self._ctx_unverified_short:
            # Ordered as short on the router's estimate alone; the reuse claimed
            # just now makes the remainder exact. Once per request per iteration.
            # A first chunk that is not scheduled releases its admission, so the
            # retry matches its prefix again. A starved request (token_cap set)
            # runs on the share it holds instead: deferring it would not move it,
            # and the next iteration would order it as short and defer it again.
            self._ctx_unverified_short.discard(req.py_request_id)
            if token_cap is None and self._is_long_context(req):
                if (
                    self._ctx_demote_max_iters > 0
                    and self._ctx_demote_skips.get(req.py_request_id, 0)
                    >= self._ctx_demote_max_iters
                ):
                    # Demoted as long as the bound allows: let through for good,
                    # as at the door (see _defer_long_context).
                    self._ctx_demote_released.add(req.py_request_id)
                else:
                    # The exact remainder replaces the estimate, so the next
                    # iteration demotes the request at the door, where the
                    # aging bound applies, without preparing it first.
                    req.py_uncached_prefill_tokens = req.context_remaining_length
                    req.py_uncached_prefill_probed = True
                    return ScheduleAction.DEFER, 0, False

        # Calculate chunk size from remaining budget
        #    (context_remaining_length is now correct after block reuse)
        context_remaining = req.context_remaining_length
        # Recovery is fixed by prepare_context's normal resume, before chunk sizing.
        recovery_rows = self.kv_cache_manager.context_replay_tokens(req)
        has_recovery = recovery_rows is not None
        replay_tokens = recovery_rows or 0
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
        if force_chunk:
            # Snapshot boundaries can be shorter than chunk_unit_size.
            assert isinstance(req.expect_snapshot_points, list)
            # With no remaining state to snapshot, avoid artificial boundaries.
            chunk_size = _get_forced_context_chunk_size(req)
            budget_context_remaining = context_remaining
            if self._inforward_snapshot_rows_left > 0 and not has_recovery:
                inforward_point = self._inforward_snapshot_point(req, chunk_size, remaining_budget)
                if inforward_point is not None:
                    chunk_size = context_remaining
        else:
            budget_context_remaining = (
                context_remaining
                if self.enable_prefix_aware_scheduling or has_recovery
                else pre_prepare_context_remaining
            )
            chunk_size = (
                min(remaining_budget, budget_context_remaining)
                if remaining_budget is not None
                else budget_context_remaining
            )

        if self.max_context_length is not None:
            chunk_size = min(chunk_size, self.max_context_length - replay_tokens)

        chunk_size = min(
            chunk_size, remaining_budget if remaining_budget is not None else chunk_size
        )

        # Round down to chunk_unit_size boundary only when not hitting the end
        # or a checkpoint.
        if chunk_size < budget_context_remaining and not (
            force_chunk and _is_forced_context_chunk_boundary(req, chunk_size)
        ):
            chunk_size = (chunk_size // self.chunk_unit_size) * self.chunk_unit_size

        # Run exactly the pre-grown chunk, or wait for a pass with enough budget;
        # a longer chunk would grow the capacity again before the history catches up.
        pregrown = self._pregrown_context_tokens(req)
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
                req, chunk_size, remaining_budget, context_remaining
            )
        # Alignment returns 0 when neither snap-up nor snap-down can preserve
        # bidirectional MM attention this iteration — defer the request rather
        # than schedule a chunk that would corrupt attention. Next iteration
        # gets a fresh budget; under steady-state load this resolves quickly.
        if chunk_size <= 0:
            return ScheduleAction.SKIP, 0, False
        # A pre-grown chunk replays exactly (see above), so it is never cut back.
        if self._ctx_decoder_hold_window and not force_chunk and pregrown == 0:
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
            return ScheduleAction.SKIP, 0, False

        cross_action = self._try_schedule_cross_context(req)
        if cross_action is not ScheduleAction.SCHEDULED:
            self._suspend_request(req)
            return cross_action, 0, False

        chunking_flag = req.context_chunk_size < req.context_remaining_length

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
        manager = self.kv_cache_manager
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
        target_match = self.kv_cache_manager.probe_context_reuse(req)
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
    ) -> tuple[ScheduleAction, int, int, int]:
        """Try to schedule a generation request.

        Returns ``(action, tokens, scheduled_beam_width, req_it_end)``.
        *tokens* is meaningful only when *action* is ``SCHEDULED``.
        """
        beam_width = (
            1 if self._single_beam else req.get_beam_width_by_iter(for_next_iteration=False)
        )
        req_tokens = beam_width + get_draft_token_length(req)

        if not budget.can_fit_tokens(req_tokens):
            return ScheduleAction.STOP, 0, scheduled_beam_width, req_it_end

        if scheduled_beam_width == 0:
            scheduled_beam_width = beam_width
        elif scheduled_beam_width != beam_width:
            return ScheduleAction.SKIP, 0, scheduled_beam_width, req_it_end

        self._lost_kv_error = None
        success = self._try_allocate_generation(req)
        if self._lost_kv_error is not None:
            lost = self._on_lost_kv_cache(req, inflight_request_ids, recompute_paused)
            return lost, 0, scheduled_beam_width, req_it_end

        if not success and self.kv_cache_manager.flush_deferred_closes():
            # Finished requests whose close is deferred
            # (kv_cache_config.defer_generation_only_release) still hold pages.
            # Closing them now is never earlier than the immediate close they
            # replace, and costs no running request a suspend or a recompute.
            success = self._try_allocate_generation(req)
            if self._lost_kv_error is not None:
                lost = self._on_lost_kv_cache(req, inflight_request_ids, recompute_paused)
                return lost, 0, scheduled_beam_width, req_it_end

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
            lost = self._on_lost_kv_cache(req, inflight_request_ids, recompute_paused)
            return lost, 0, scheduled_beam_width, req_it_end

        if success:
            return ScheduleAction.SCHEDULED, req_tokens, scheduled_beam_width, req_it_end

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
            logger.debug(
                f"[V2Scheduler] Self-evicting request {req.py_request_id} "
                f"(state={req.state.name}) to free GPU pages"
            )
            self._suspend_request(req)
            evicted.append(req)

        return ScheduleAction.STOP, 0, scheduled_beam_width, req_it_end

    def _try_allocate_generation(self, req: LlmRequest) -> bool:
        """Atomically admit one generation step in target and draft pools.

        The draft pool mirrors the target pool's requests and token counts (a
        standalone drafter's pool may use its own ``tokens_per_block``), so a
        draft-side failure just means this request does not fit. Roll the target growth back and report
        a plain allocation failure, letting the caller run the same evict /
        recompute-pause / self-suspend ladder it uses for target-pool pressure.

        An unpaired draft pool sizes itself in ``prepare_resources`` rather than
        here, but its mirror still has to be admitted under this rollback: see
        ``_admit_unpaired_draft``.
        """
        try:
            if not self.kv_cache_manager.try_allocate_generation(req):
                self._short_manager = self.kv_cache_manager
                return False
        except RemoteMemError as error:
            # Its resume read pages a failed remote cache level took with it: no room brings them back.
            self._lost_kv_error = error
            return False

        draft_manager = self._joint_draft_manager
        if draft_manager is None:
            if self._admit_unpaired_draft(req):
                return True
        elif draft_manager.try_allocate_generation(req):
            return True

        self._short_manager = self.draft_kv_cache_manager
        self.kv_cache_manager.revert_allocate_generation(req)
        return False

    def _on_lost_kv_cache(
        self, req: LlmRequest, inflight_request_ids: set[int], recompute_paused: RequestList
    ) -> ScheduleAction:
        """Handle *req* after its cache's resume raised ``_lost_kv_error``: pages it needs were on a remote cache
        level that failed, which the manager retires and unlinks from the reuse tree.

        A request that computed nothing yet matches its prompt again next pass. A started one re-prefills through
        recompute pause where this executor can, and is failed (``take_lost_kv_requests``) where it cannot.

        Without ``recover_lost_kv_per_rank`` the error is re-raised: lock-step peers did not see it.
        """
        error, self._lost_kv_error = self._lost_kv_error, None
        self._last_lost_kv_request_id = req.py_request_id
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
        """Requests the last passes could neither schedule nor recompute after a remote cache level failed, with their
        error messages; the executor fails them."""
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

        PEFT device ownership for evicted requests is paused by the executor
        once any in-flight forward that may still read the adapter has
        completed, and re-acquired in ``PeftCacheManager.prepare_resources``
        when the request resumes.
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
        if not self.enable_recompute_pause:
            return False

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
        for victim in candidates:
            if not self._preempt_or_defer(victim, recompute_paused):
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
        num_ctx_candidates = sum(
            1
            for r in pending_ctx
            if r.py_request_id not in preempted_ids and r.request_id not in inflight_request_ids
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
            f"transfers_in_flight={transfers_in_flight}; "
            f"local_retiring_gen_receives={self._retiring_gen_receives_probe()}"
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
