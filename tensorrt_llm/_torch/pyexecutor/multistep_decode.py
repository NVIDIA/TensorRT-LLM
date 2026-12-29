# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Admission, TP agreement and KV accounting for single-request multi-step decode."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import CorruptedError, poison_reason

from ..speculative.interface import OneModelSamplingParams
from ..speculative.spec_sampler_base import SampleStateSpec, SpecSampler
from .llm_request import LlmRequest, LlmRequestState
from .sampler import SampleState
from .sampler.sampler_features import max_token_room
from .scheduler import ScheduledRequests
from .scheduler.scheduler_v2 import KVCacheV2Scheduler

if TYPE_CHECKING:
    from .py_executor import BatchState, PyExecutor


def _eligible_request(request: LlmRequest) -> bool:
    """Only inspect immutable request fields shared by every TP rank."""
    return (
        not request.is_dummy
        and not request.streaming
        and request.py_end_id in (None, -1)
        and not request.py_stop_words_list
        and not request.py_return_generation_logits
        and not request.py_return_log_probs
        and not request.py_additional_outputs
        and OneModelSamplingParams.of_request(request).is_greedy
    )


def _cancelled(executor: PyExecutor, request: LlmRequest) -> bool:
    request_id = request.parent_request_id if request.is_child else request.py_request_id
    return request_id in executor.canceled_req_ids


def _raise_multistep_corrupted(
    votes_col: Any,
    fault_val: int,
    local_poison: str | None,
    local_corrupted_error: CorruptedError | None,
) -> None:
    if local_poison is not None:
        if local_corrupted_error is not None:
            raise CorruptedError(
                f"KV cache manager is poisoned: {local_poison}"
            ) from local_corrupted_error
        raise CorruptedError(f"KV cache manager is poisoned: {local_poison}")
    if local_corrupted_error is not None:
        raise local_corrupted_error
    poisoned_ranks = [rank for rank, val in enumerate(votes_col.tolist()) if val == fault_val]
    raise CorruptedError(
        f"KV cache manager is poisoned: disk KV cache poisoned on TP peer rank(s) {poisoned_ranks}"
    )


class MultistepDecode:
    """Keep the rank-symmetric retry state until all ranks resume ordinary decode."""

    FOLLOWUPS = 7

    def __init__(self) -> None:
        self.retry_pending = False

    @classmethod
    def configure(cls, executor: PyExecutor, requested: bool) -> MultistepDecode | None:
        """Agree once before warmup so graph retention and per-step collectives match."""
        dist = executor.dist
        graphs = executor.model_engine.cuda_graph_runner
        pure_tp = not executor.enable_attention_dp and dist.tp_size == dist.world_size
        reasons = []
        if requested:
            checks = (
                (pure_tp, "pure TP"),
                # The executor publishes max_batch_size only after warmup.
                (executor._execution_config.max_batch_size == 1, "max_batch_size=1"),
                (not executor.disable_overlap_scheduler, "overlap scheduling"),
                (isinstance(executor.scheduler, KVCacheV2Scheduler), "KV cache manager V2"),
                (executor.draft_kv_cache_manager is None, "shared target KV manager"),
                (executor.kv_cache_transceiver is None, "no disaggregation"),
                (executor.kv_connector_manager is None, "no KV connector"),
                (executor.guided_decoder is None, "no guided decoding"),
                (not executor.enable_kv_cache_events, "no KV cache events"),
                (executor.speculation_gate is None, "no speculation gate"),
                (
                    not getattr(
                        executor.model_engine.spec_config, "enable_confidence_scheduling", False
                    ),
                    "no confidence scheduling",
                ),
                (
                    isinstance(executor.sampler, SpecSampler)
                    and executor.sampler.spec_step_fold is None,
                    "one-model sampling without step folding",
                ),
                (not executor.enable_iter_perf_stats, "enable_iter_perf_stats=False"),
                (not executor.perf_manager.enabled, "return_perf_metrics=False"),
                (
                    graphs is not None
                    and graphs.enabled
                    and 1 in graphs.supported_batch_sizes
                    and not graphs.config.use_mrope,
                    "batch-one CUDA graphs without M-RoPE",
                ),
            )
            reasons = [reason for ok, reason in checks if not ok]
        enabled = requested and not reasons
        if pure_tp and dist.tp_size > 1:
            votes = dist.tp_allgather_int64([int(requested), int(enabled)], prefer_cpu=True)
            if (
                bool(votes[:, 0].any())
                and getattr(executor, "_check_kv_cache_disk_poison", False) is True
            ):
                raise ValueError(
                    "kv_cache_config.disk_cache_size > 0 with KV cache manager V2 "
                    "is not supported on multi-rank TP when "
                    "TRTLLM_DSPARK_MULTISTEP_GRAPH is set; set disk_cache_size=0 "
                    "or unset TRTLLM_DSPARK_MULTISTEP_GRAPH."
                )
            enabled = bool(votes[:, 1].all())
            if bool(votes[:, 0].any()) and not enabled and not reasons:
                reasons.append("the same opt-in and supported settings on all TP ranks")
        if reasons and dist.rank == 0:
            logger.warning_once(
                "Multi-step decode disabled. Requires " + ", ".join(reasons),
                key="multistep_decode_disabled",
            )
        if graphs is not None:
            graphs.multistep_enabled = enabled
        return cls() if enabled else None

    def admit(
        self, executor: PyExecutor, batch: ScheduledRequests, can_queue: bool
    ) -> tuple[bool, int]:
        """Align the batch and KV admission before any rank starts the forward."""
        # Pure TP shares the previous forward. Let the ordinary overlap path
        # publish the first token before adding a vote, unless disk-backed KV
        # cache sync is active and per-rank eviction/fault asymmetry can arise
        # on prefill or post-harvest resume steps too.
        previous = executor.previous_batch
        stage_disk_sync = getattr(executor, "_has_stage_disk_poison_sync", False) is True
        eligible_previous = (
            previous is not None
            and not previous.scheduled_requests.context_requests
            and (
                bool(previous.multistep_prefix)
                or (
                    previous.sample_state is not None
                    and bool(previous.sample_state.requests)
                    and _eligible_request(previous.sample_state.requests[0])
                )
            )
        )
        # Harvest clears previous_batch even when one rank could not schedule
        # the next step. Keep voting until all ranks can launch the retry.
        if not stage_disk_sync:
            if previous is None:
                if not self.retry_pending:
                    return can_queue, 0
            elif not eligible_previous:
                # Every rank ran the previous forward. Local scheduling can disagree.
                return can_queue, 0

        request = next(iter(batch.all_requests())) if can_queue else None
        reserved = 0
        local_corrupted_error: CorruptedError | None = None
        if request is not None and (eligible_previous or not stage_disk_sync):
            try:
                reserved = self.reserve(executor, batch)
            except CorruptedError as error:
                local_corrupted_error = error
            except RuntimeError as error:
                logger.warning(f"Could not reserve Multi-step KV space: {error}")
        local_poison = poison_reason() if stage_disk_sync else None
        vote_reserved = (
            -2 if (local_corrupted_error is not None or local_poison is not None) else reserved
        )
        context_tokens = (
            batch.context_requests[0].context_chunk_size if batch.context_requests else 0
        )
        vote_row = [
            int(can_queue),
            request.py_request_id if request is not None else -1,
            context_tokens,
        ]
        if stage_disk_sync:
            context_start_pos = (
                batch.context_requests[0].context_current_position if batch.context_requests else 0
            )
            vote_row.append(context_start_pos)
        vote_row.append(vote_reserved)
        votes = executor.dist.tp_allgather_int64(vote_row, prefer_cpu=True)
        if bool((votes[:, -1] == -2).any()):
            _raise_multistep_corrupted(votes[:, -1], -2, local_poison, local_corrupted_error)
        aligned = bool((votes[:, :-1] == votes[0, :-1]).all())
        # An ordinary idle pass after a completed request needs no retry.
        self.retry_pending = not aligned or (
            not can_queue and (previous is None or bool(previous.multistep_prefix))
        )
        if aligned and reserved and bool((votes[:, -1] == reserved).all()):
            logger.info_once(
                "Multi-step graph reserved the full KV window", key="multistep_kv_window_reserved"
            )
            return True, reserved
        release_error: CorruptedError | None = None
        if request is not None and reserved:
            try:
                self.release(executor, request, reserved)
            except CorruptedError as error:
                release_error = error
            logger.info_once(
                "Multi-step graph could not reserve the full KV window",
                key="multistep_kv_window_unavailable",
            )
        if stage_disk_sync and bool((votes[:, -1] > 0).any()):
            post_poison = poison_reason()
            post_fault = int(release_error is not None or post_poison is not None)
            post_votes = executor.dist.tp_allgather_int64([post_fault], prefer_cpu=True)
            if bool((post_votes[:, 0] != 0).any()):
                _raise_multistep_corrupted(post_votes[:, 0], 1, post_poison, release_error)
        elif release_error is not None:
            raise release_error
        return can_queue and aligned, 0

    @classmethod
    def reserve(cls, executor: PyExecutor, batch: ScheduledRequests) -> int:
        """Reserve only the follow-ups. The scheduler already reserved the first step."""
        if (
            executor.previous_batch is None
            or executor.previous_batch.sample_state is None
            or batch.context_requests
            or len(batch.generation_requests) != 1
            or executor.runtime_draft_len == 0
            or executor.runtime_draft_len != executor.max_draft_len
        ):
            return 0
        request = batch.generation_requests[0]
        width = executor.runtime_draft_len + 1
        # A pending group may advance by its full width before this graph runs.
        lookahead = (2 + cls.FOLLOWUPS + len(executor.previous_batch.multistep_prefix)) * width
        room = max_token_room(request, executor.max_seq_len)
        if (
            request.state != LlmRequestState.GENERATION_IN_PROGRESS
            or _cancelled(executor, request)
            or request.py_seq_slot != 0
            or request.py_batch_idx != 0
            or executor.previous_batch.sample_state.requests != [request]
            or room <= lookahead
        ):
            return 0
        graphs = executor.model_engine.cuda_graph_runner
        assert graphs is not None
        limit = graphs.short_seq_len_limit
        # The first overlap row includes the draft and one pending token.
        # The last row can also consume every pending and follow-up token.
        n = request.max_beam_num_tokens
        if limit is not None and n + width <= limit < n + lookahead:
            return 0

        extra = cls.FOLLOWUPS * width
        return extra if executor.kv_cache_manager.reserve_generation_tokens(request, extra) else 0

    @staticmethod
    def release(executor: PyExecutor, request: LlmRequest, unused: int) -> None:
        """Return unused slots after any queued metadata copy finishes."""
        executor._wait_for_model_engine_input_copy()
        executor.kv_cache_manager.release_generation_tokens(request, unused)

    @classmethod
    def launch(
        cls,
        executor: PyExecutor,
        request: LlmRequest,
        batch_outputs: dict[str, Any],
        sample_state: SampleState | None,
        reservation: int,
        *,
        local_corrupted_error: CorruptedError | None = None,
    ) -> list[SampleStateSpec]:
        """Launch only after every rank prepares its parent graph."""
        stage_disk_sync = getattr(executor, "_has_stage_disk_poison_sync", False) is True
        chain = None
        if (
            local_corrupted_error is None
            and isinstance(sample_state, SampleStateSpec)
            and request.state == LlmRequestState.GENERATION_IN_PROGRESS
            and not _cancelled(executor, request)
            and sample_state.runtime_draft_len == executor.max_draft_len
        ):
            try:
                chain = executor.model_engine.prepare_multistep_decode(
                    request, batch_outputs, cls.FOLLOWUPS
                )
            except CorruptedError as error:
                local_corrupted_error = error
            except Exception as error:
                # Even a rank-local compiler failure must reach the TP vote.
                # Replay itself is outside this recoverable preparation step.
                logger.warning(f"Could not prepare Multi-step replay: {error}")
        elif local_corrupted_error is None:
            logger.info_once(
                "Multi-step graph requires a uniform generation sample",
                key="multistep_requires_uniform_sample",
            )
        local_poison = poison_reason() if stage_disk_sync else None
        local_corrupted = local_corrupted_error is not None or local_poison is not None
        vote_val = -1 if local_corrupted else int(chain is not None)
        votes = executor.dist.tp_allgather_int64([vote_val], prefer_cpu=True)
        if bool((votes[:, 0] == -1).any()):
            _raise_multistep_corrupted(votes[:, 0], -1, local_poison, local_corrupted_error)
        if not bool((votes[:, 0] == 1).all()):
            release_error: CorruptedError | None = None
            try:
                cls.release(executor, request, reservation)
            except CorruptedError as error:
                release_error = error
            if stage_disk_sync:
                post_poison = poison_reason()
                post_fault = int(release_error is not None or post_poison is not None)
                post_votes = executor.dist.tp_allgather_int64([post_fault], prefer_cpu=True)
                if bool((post_votes[:, 0] != 0).any()):
                    _raise_multistep_corrupted(post_votes[:, 0], 1, post_poison, release_error)
            elif release_error is not None:
                raise release_error
            return []
        assert chain is not None
        assert isinstance(sample_state, SampleStateSpec)
        if sample_state.device.stores_ready is not None:
            # The sampler's side-stream scatter may still read the first replay's outputs.
            torch.cuda.current_stream().wait_event(sample_state.device.stores_ready)
        chain.replay()
        logger.info_once("Multi-step CUDA graph launched", key="multistep_graph_launched")
        assert isinstance(executor.sampler, SpecSampler)
        return executor.sampler.multistep_samples(
            sample_state, chain.rows, batch_outputs, chain.accepted_total
        )

    @classmethod
    def harvest(cls, executor: PyExecutor, batch: BatchState) -> None:
        """Commit the other group steps after staging the next forward."""
        first = batch.multistep_prefix[0]
        request = first.requests[0]
        width = first.runtime_draft_len + 1
        unused = 0
        for state in batch.multistep_prefix:
            executor._update_requests(state, defer_disk_poison_check=True)
            if getattr(executor, "_deferred_multistep_corrupted_error", None) is not None:
                return
            # Only the final sample reaches the overlap failure handler.
            if state.nonfinite_requests:
                assert batch.sample_state is not None
                batch.sample_state.nonfinite_requests.extend(state.nonfinite_requests)
            unused += width - int(state.host.new_tokens_lens[0])
        try:
            cls.release(executor, request, unused)
        except CorruptedError as error:
            executor._deferred_multistep_corrupted_error = error
            return
        batch.multistep_prefix = ()
