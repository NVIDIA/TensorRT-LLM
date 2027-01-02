# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Utility functions for request processing."""

import dataclasses
import os
import time
from collections.abc import Iterator
from typing import TYPE_CHECKING, Optional, cast

if TYPE_CHECKING:
    from .executor_request_queue import ExecutorRequestQueue, RequestQueueItem
    from .scheduler import WaitingQueue
    from .scheduler.adp_router import ADPRouter

import numpy as np

from tensorrt_llm._utils import nvtx_range
from tensorrt_llm.bindings import executor as tllm_executor
from tensorrt_llm.bindings.executor import Request
from tensorrt_llm.disaggregated_params import DisaggScheduleStyle
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import CpType

from ..distributed import Distributed
from .hang_detector import HangDetector
from .llm_request import ExecutorRequest, LlmRequest, executor_request_to_llm_request
from .sampler.penalties import has_occurrence_penalty


def queued_prompt_length(item: "RequestQueueItem") -> int:
    """Count all prompt tokens for queue statistics, including IDs omitted in transit."""
    request = item.request
    if request is None:
        raise ValueError("A queued request must have a payload to count its prompt tokens")
    count = item.num_input_tokens if item.num_input_tokens is not None else request.num_input_tokens
    return count + request.py_prompt_trimmed_prefix


def get_num_child_requests(request: ExecutorRequest) -> int:
    """Get the number of child requests for a given request.

    Args:
        request: The executor request to check.

    Returns:
        Number of child requests (0 if beam search, otherwise num_return_sequences - 1).
    """
    sampling_config = request.sampling_config
    return 0 if sampling_config.beam_width > 1 else (sampling_config.num_return_sequences or 1) - 1


def derive_attention_dp_per_rank_request_cap(
    base_cap: int,
    max_num_tokens: Optional[int],
    max_total_draft_tokens: int,
) -> int:
    """Cap per-rank requests at ``max_num_tokens // (1 + max_total_draft_tokens)``
    so gen-phase per-step token load cannot exceed ``max_num_tokens`` under
    attention DP, where no component otherwise enforces a per-rank token cap
    (nvbug-6133201). Each gen request occupies ``1 + max_total_draft_tokens``
    token slots per step. Mirrors the CUDA graph batch-size cap at
    ``engine.cuda_graph.filter_cuda_graph_batch_sizes``.

    Args:
        base_cap: Per-rank request cap from ``get_max_num_sequences()``.
        max_num_tokens: ``LlmArgs.max_num_tokens``; ``None`` disables tightening.
        max_total_draft_tokens: Draft tokens per gen request (0 without spec
            decoding); negative values are clamped to 0.

    Returns:
        The tighter of ``base_cap`` and ``max_num_tokens // step_tokens``.
    """
    if max_num_tokens is None:
        return base_cap
    step_tokens_per_req = 1 + max(max_total_draft_tokens, 0)
    return min(base_cap, max_num_tokens // step_tokens_per_req)


def can_process_attention_dp_request(
    req_item: "RequestQueueItem",
    all_ranks_num_active_requests: list[int],
    max_num_active_requests: int,
    router: Optional["ADPRouter"] = None,
) -> bool:
    """Check if a request can be processed immediately for attention DP.

    Args:
        req_item: The request queue item to check.
        all_ranks_num_active_requests: Number of active requests for each rank.
        max_num_active_requests: Maximum number of active requests per rank.
        router: ADP router whose admission rank, when it names one, wins over
            an explicit non-relaxed ``attention_dp_rank``.

    Returns:
        True if the request can be processed, False otherwise.
    """
    target_dp_rank = None if router is None else router.admission_rank(req_item)
    if target_dp_rank is None:
        scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
        if scheduling_params is None or scheduling_params.attention_dp_relax:
            return True
        target_dp_rank = scheduling_params.attention_dp_rank
        if target_dp_rank is None:
            return True

    if all_ranks_num_active_requests[target_dp_rank] < max_num_active_requests:
        all_ranks_num_active_requests[target_dp_rank] += 1
        return True

    return False


def get_from_waiting_queue(
    waiting_queue: "WaitingQueue",
    max_req_count: int,
    enable_attention_dp: bool,
    max_num_active_requests: int,
    all_ranks_num_active_requests: Optional[list[int]] = None,
    mark_admitted: bool = True,
    router: Optional["ADPRouter"] = None,
) -> list["RequestQueueItem"]:
    """Get requests from the waiting queue.

    Args:
        waiting_queue: The queue to pop items from.
        max_req_count: Maximum items to retrieve. Returns empty list if <=0.
        enable_attention_dp: Whether to enable attention DP scheduling.
        max_num_active_requests: Maximum number of active requests per rank.
        all_ranks_num_active_requests: Number of active requests for each rank.
        mark_admitted: Report the returned requests to ``WaitingQueue.mark_admitted``;
            False when the caller may still put some of them back.
        router: ADP router consulted for each request's admission rank.

    Returns:
        List of requests that can be processed.
    """
    if max_req_count <= 0:
        return []

    req_count = 0
    items = []
    pending_requests = []

    # Track the request with strict requirements
    scheduling_all_ranks_num_active_requests = (
        all_ranks_num_active_requests.copy() if enable_attention_dp else None
    )

    while req_count < max_req_count and waiting_queue:
        req_item = waiting_queue.peek_request()
        num_children = len(req_item.child_req_ids) if req_item.child_req_ids else 0
        if (req_count + 1 + num_children) > max_req_count:
            break
        req_item = waiting_queue.pop_request()

        can_process = (
            can_process_attention_dp_request(
                req_item,
                scheduling_all_ranks_num_active_requests,
                max_num_active_requests,
                router=router,
            )
            if enable_attention_dp
            else True
        )

        if can_process:
            items.append(req_item)
            req_count += 1 + num_children
        else:
            req_item.admission_wait_iters += 1
            pending_requests.append(req_item)

    # Put the pending requests back to the waiting queue
    # All ranks should have the same waiting queue
    waiting_queue.prepend_requests(pending_requests)
    if mark_admitted:
        waiting_queue.mark_admitted(items)

    return items


def drain_queued_items(
    waiting_queue: "WaitingQueue", request_queue: "ExecutorRequestQueue"
) -> Iterator["RequestQueueItem"]:
    """Yield waiting items, then incoming items other than the shutdown signal."""
    while waiting_queue:
        yield waiting_queue.pop_request()

    # Also drain executor_request_queue so items already queued
    # but not yet fetched by the main loop are not scheduled
    # after the CUDA context is corrupted. Safe to use empty()
    # here because is_shutdown is True and the queue's active
    # flag is about to be set False, so no new items arrive.
    raw_queue = request_queue.get_request_queue()
    while not raw_queue.empty():
        item = raw_queue.get_nowait()
        if item.is_shutdown_request:
            continue
        yield item


def partition_context_for_helix(
    input_token_ids: np.ndarray, cp_rank: int, cp_size: int, tokens_per_block: int
) -> tuple[list[int], list[int], int, int]:
    """Partition context for Helix CP.

    Only this rank's ~input_len / cp_size tokens are turned into Python ints.

    Args:
        input_token_ids: Input token IDs as a 1-D integer numpy array
            (``Request.get_input_token_ids_array()``).
        cp_rank: Current CP rank.
        cp_size: Total number of CP ranks.
        tokens_per_block: Number of tokens per block.

    Returns:
        Tuple of (input_ids_this_rank, position_ids_this_rank, input_len, padding_len).

        When num_total_blocks < cp_size, the highest-indexed CP ranks own no blocks
        for this sequence; those empty ranks return empty token and position lists.
        input_len still reflects the full prompt length so global position ids stay
        correct.

    Raises:
        ValueError: If the prompt is empty (no blocks to distribute).
    """
    tokens, positions, input_len, padding_len = _helix_context_arrays(
        input_token_ids, cp_rank, cp_size, tokens_per_block
    )
    return tokens.tolist(), positions.tolist(), input_len, padding_len


def _helix_context_positions(
    input_len: int, cp_rank: int, cp_size: int, tokens_per_block: int
) -> tuple[np.ndarray, int]:
    """Return this CP rank's global token positions and trailing block padding length."""
    num_total_blocks = (input_len + tokens_per_block - 1) // tokens_per_block
    if num_total_blocks == 0:
        raise ValueError("Cannot partition an empty prompt for Helix CP: num_total_blocks == 0.")
    # NOTE: When num_total_blocks < cp_size, CP ranks in [num_total_blocks, cp_size)
    # own zero blocks ("empty" ranks). This is supported: such ranks contribute a
    # no-op (-inf, 0) to the Helix attention combine and receive zero KV blocks
    # during cache transmission. Rank 0 always owns global block 0, so the combine
    # denominator is never zero.

    # The last (partial) block counts as padded to tokens_per_block; its padding
    # never reaches the outputs.
    padding_len = -input_len % tokens_per_block

    # Round-robin block assignment across CP ranks: rank r owns blocks {r, r+cp_size, r+2*cp_size, ...}.
    # This must agree with the C++ KV cache split kernels (cacheSplitConcat.cu) so that the input
    # tokens this rank processes correspond to the KV blocks it received from the context server.
    block_starts = np.arange(
        cp_rank * tokens_per_block, input_len, cp_size * tokens_per_block, dtype=np.int64
    )
    # Empty rank: this CP rank owns no blocks for this sequence (num_total_blocks < cp_size).
    if block_starts.size == 0:
        return np.empty(0, dtype=np.int64), padding_len

    positions = (block_starts[:, None] + np.arange(tokens_per_block, dtype=np.int64)).reshape(-1)
    positions = positions[positions < input_len]
    return positions, padding_len


def _helix_context_arrays(
    input_token_ids: np.ndarray, cp_rank: int, cp_size: int, tokens_per_block: int
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Return the local prompt and its global positions as numpy arrays before list conversion."""
    input_len = len(input_token_ids)
    positions, padding_len = _helix_context_positions(input_len, cp_rank, cp_size, tokens_per_block)
    return input_token_ids[positions], positions, input_len, padding_len


def merge_requests_to_llm_requests(
    new_requests: list["RequestQueueItem"],
    exclude_last_generation_logits: bool,
    track_unique_tokens: bool = True,
    *,
    vocab_size: int | None = None,
) -> list[LlmRequest]:
    """Merge RequestQueueItems to LlmRequests (basic case without CP).

    Args:
        new_requests: List of RequestQueueItem objects.
        exclude_last_generation_logits: Whether to exclude last generation logits.

    Returns:
        List of LlmRequest objects including child requests.
    """
    req_with_children = []
    for req_item in new_requests:
        req = executor_request_to_llm_request(
            req_item.id,
            req_item.request,
            req_item.child_req_ids,
            exclude_last_generation_logits,
            input_token_ids=req_item.prompt_token_ids,
            track_unique_tokens=track_unique_tokens,
            locality_domain_id=req_item.locality_domain_id,
            vocab_size=vocab_size,
        )
        req_with_children.append(req)
        if req.child_requests:
            req_with_children.extend(req.child_requests)
    return req_with_children


def merge_helix_requests(
    new_requests: list["RequestQueueItem"],
    cp_rank: int,
    cp_size: int,
    tokens_per_block: int,
    exclude_last_generation_logits: bool,
    *,
    vocab_size: int | None = None,
) -> list[LlmRequest]:
    """Merge requests for Helix CP.

    Called only for disaggregated Helix, on the generation server when a new
    request is initialized; it slices the prompt across CP ranks. Aggregated
    Helix keeps the full prompt on every rank (see ``merge_requests``).

    Args:
        new_requests: List of RequestQueueItem objects.
        cp_rank: Current CP rank.
        cp_size: Total number of CP ranks.
        tokens_per_block: Number of tokens per block.
        exclude_last_generation_logits: Whether to exclude last generation logits.

    Returns:
        List of LlmRequest objects including child requests.
    """
    req_with_children = []

    for req_item in new_requests:
        if req_item.gen_skip_prompt and req_item.num_input_tokens:
            input_len = req_item.num_input_tokens
            position_ids_this_rank, _ = _helix_context_positions(
                input_len, cp_rank, cp_size, tokens_per_block
            )
            input_ids_this_rank = np.zeros(len(position_ids_this_rank), dtype=np.int32)
            input_token_ids = None
        else:
            input_token_ids = (
                req_item.prompt_token_ids
                if req_item.prompt_token_ids is not None
                else req_item.request.get_input_token_ids_array()
            )
            input_ids_this_rank, position_ids_this_rank, input_len, _ = _helix_context_arrays(
                input_token_ids, cp_rank, cp_size, tokens_per_block
            )

        req = executor_request_to_llm_request(
            req_id=req_item.id,
            executor_request=req_item.request,
            child_req_ids=req_item.child_req_ids,
            exclude_last_generation_logits=exclude_last_generation_logits,
            input_token_ids=np.ascontiguousarray(input_ids_this_rank, dtype=np.int32),
            position_ids=position_ids_this_rank,
            locality_domain_id=req_item.locality_domain_id,
            vocab_size=vocab_size,
        )
        req.seqlen_this_rank_cp = len(input_ids_this_rank)
        # The prompt tokens a multi-token stop word ending at the first
        # generated token can span, which this rank's slice may not hold.
        tail_len = max((len(word) - 1 for word in req.py_stop_words_list or ()), default=0)
        if input_token_ids is None or tail_len == 0:
            prompt_tail: list[int] = []
        else:
            prompt_tail = input_token_ids[max(0, len(input_token_ids) - tail_len) :].tolist()
        # The children hold this rank's slice too; give them the whole length.
        for request in (req, *req.child_requests):
            request.total_input_len_cp = input_len
            request.py_helix_prompt_tail = prompt_tail
        req_with_children.append(req)
        if req.child_requests:
            req_with_children.extend(req.child_requests)

    return req_with_children


@nvtx_range("merge_requests")
def merge_requests(
    new_requests: list["RequestQueueItem"],
    cp_config: dict,
    cp_rank: int,
    cp_size: int,
    exclude_last_generation_logits: bool,
    is_disagg: bool,
    track_unique_tokens: bool = True,
    *,
    vocab_size: int | None = None,
) -> list[LlmRequest]:
    """Merge RequestQueueItems to LlmRequests based on CP configuration.

    This is a router function that dispatches to the appropriate merge function
    based on the CP (Context Parallelism) configuration. A cp_type other than
    HELIX takes effect only with context parallelism on (cp_size > 1); with a
    single CP rank, requests are merged as without CP.

    Args:
        new_requests: List of RequestQueueItem objects.
        cp_config: CP configuration dict. May contain 'cp_type' and
            'tokens_per_block'.
        cp_rank: Current CP rank.
        cp_size: Total number of CP ranks.
        exclude_last_generation_logits: Whether to exclude last generation logits.
        is_disagg: Whether this executor serves disaggregated generation. Only
            disaggregated Helix slices the prompt per rank; aggregated Helix
            keeps the full prompt on every rank.
        track_unique_tokens: Whether the requests keep the unique tokens block reuse keys on.

    Returns:
        List of LlmRequest objects.

    Raises:
        NotImplementedError: If cp_size > 1 and cp_type is not supported.
    """
    if "cp_type" in cp_config:
        cp_type = cp_config["cp_type"]
        if cp_type == CpType.HELIX:
            if is_disagg:
                return merge_helix_requests(
                    new_requests,
                    cp_rank=cp_rank,
                    cp_size=cp_size,
                    tokens_per_block=cp_config["tokens_per_block"],
                    exclude_last_generation_logits=exclude_last_generation_logits,
                    vocab_size=vocab_size,
                )
            return merge_requests_to_llm_requests(
                new_requests, exclude_last_generation_logits, vocab_size=vocab_size
            )
        elif cp_size > 1 and cp_type != CpType.ULYSSES:
            raise NotImplementedError(f"Unsupported cp type {cp_type.name}.")

    return merge_requests_to_llm_requests(
        new_requests, exclude_last_generation_logits, track_unique_tokens, vocab_size=vocab_size
    )


# A tag of its own: other point-to-point traffic (PP, autotuner) shares the world communicator.
_OWNER_PROMPT_TAG = 21000
# Bound combined int32 payloads and receive buffers to 4 MiB, not total in-flight memory.
# A single longer prompt is sent alone.
_PROMPT_BATCH_TOKEN_CAPACITY = 1 << 20
_PROMPT_PLACEHOLDER = np.zeros(1, dtype=np.int32).tobytes()


def _prompt_batch_slices(lengths: list[int]) -> Iterator[tuple[int, int, int]]:
    """Yield (start, stop, total_tokens) for consecutive prompts sent as one message.

    The sender and receiver must use the same lengths in the same order so
    message boundaries and receive-buffer sizes agree.
    """
    start = 0
    total_tokens = 0
    for index, num_tokens in enumerate(lengths):
        if index > start and total_tokens + num_tokens > _PROMPT_BATCH_TOKEN_CAPACITY:
            yield start, index, total_tokens
            start = index
            total_tokens = 0
        total_tokens += num_tokens
    if start < len(lengths):
        yield start, len(lengths), total_tokens


def _request_without_prompt(request: ExecutorRequest) -> ExecutorRequest:
    """A copy of ``request`` whose prompt is a one-token placeholder (see _check_prompt_splice)."""
    stripped = Request.__new__(Request)
    stripped.__setstate__((_PROMPT_PLACEHOLDER, *request.request.__getstate__()[1:]))
    return ExecutorRequest(stripped, request.inputs)


def _check_prompt_splice() -> None:
    """Raise unless the binding's pickled ``Request`` state leads with the prompt as int32 bytes."""
    prompt = [1, 2, 3]
    probe = ExecutorRequest.adapt(Request(input_token_ids=prompt, max_tokens=1))
    state = probe.request.__getstate__()
    if (
        not isinstance(state, tuple)
        or state[:1] != (np.asarray(prompt, dtype=np.int32).tobytes(),)
        or _request_without_prompt(probe).num_input_tokens != 1
    ):
        raise RuntimeError(
            "The pickled state of tensorrt_llm.bindings.executor.Request no longer leads with "
            "the prompt as int32 bytes. Both prompts_to_owners and "
            "TLLM_DISAGG_GEN_SKIP_PROMPT_TOKENS require this format."
        )


def _gen_prompt_skippable(item: "RequestQueueItem") -> bool:
    """Return whether a generation-only request can skip all prompt IDs."""
    req = item.request
    if not item.is_normal_request or item.child_req_ids or not isinstance(req, ExecutorRequest):
        return False
    raw, inputs = req.request, req.inputs
    if raw.request_type != tllm_executor.RequestType.REQUEST_TYPE_GENERATION_ONLY:
        return False
    if raw.context_phase_params is None or inputs.prompt_trimmed_prefix:
        return False
    params = inputs.disaggregated_params
    if params is not None and (
        params.schedule_style not in (None, DisaggScheduleStyle.CONTEXT_FIRST)
        or params.remote_tail_start is not None
        or params.prompt_embeds is not None
        or params.multimodal_positions is not None
        or params.multimodal_embedding_handles is not None
        or params.multimodal_hashes is not None
    ):
        return False
    output_cfg = raw.output_config
    if (
        output_cfg is None
        or not output_cfg.exclude_input_from_output
        or output_cfg.return_context_logits
    ):
        return False
    if (
        raw.multimodal_input is not None
        or raw.guided_decoding_params is not None
        or raw.mrope_config is not None
        or inputs.logits_post_processors is not None
        or inputs.multimodal_data is not None
        or inputs.prompt_embeds is not None
        or inputs.prompt_logprobs is not None
        or inputs.return_routed_experts
        or raw.encoder_input_token_ids is not None
        or raw.encoder_input_features is not None
    ):
        return False
    for words in (raw.stop_words, raw.bad_words):
        if words and any(len(word) > 1 for word in words):
            return False
    sc = raw.sampling_config
    return (
        sc is not None
        and sc.beam_width == 1
        and sc.num_return_sequences in (None, 1)
        and not has_occurrence_penalty(raw)
        and not sc.prompt_ignore_length
        and not sc.no_repeat_ngram_size
    )


def strip_for_gen_skip(items: list["RequestQueueItem"], threshold: int) -> list["RequestQueueItem"]:
    """Skip unused prompt IDs on rank zero before broadcasting generation requests."""
    out = []
    for item in items:
        # A control request can defer this item to the next broadcast.
        if item.gen_skip_prompt or not _gen_prompt_skippable(item):
            out.append(item)
            continue
        assert item.request is not None
        ntok = item.request.num_input_tokens
        if ntok * 4 < threshold or ntok <= 0:
            out.append(item)
        else:
            out.append(_without_prompt(item, gen_skip_prompt=True))
    return out


def _without_prompt(
    item: "RequestQueueItem", *, gen_skip_prompt: bool = False
) -> "RequestQueueItem":
    """A copy of a queued request whose prompt is a one-token placeholder."""
    if item.request is None:
        return item
    return dataclasses.replace(
        item,
        request=_request_without_prompt(item.request),
        num_input_tokens=item.request.num_input_tokens,
        gen_skip_prompt=gen_skip_prompt,
    )


def _without_prompt_embeds_rows(item: "RequestQueueItem") -> "RequestQueueItem":
    """A copy of a queued request whose prompt_embeds rows are left on rank 0.

    TP ranks of the first pipeline stage receive each context chunk's rows from
    TP rank 0 when it runs (``DecoderInputPreparer._ship_prompt_embeds``); later
    stages never read them.
    """
    request = item.request
    if not isinstance(request, ExecutorRequest):
        return item
    prompt_embeds = request.inputs.prompt_embeds
    if prompt_embeds is None or prompt_embeds.embeds is None:
        return item
    inputs = dataclasses.replace(request.inputs, prompt_embeds=prompt_embeds.for_peer_ranks())
    return dataclasses.replace(item, request=ExecutorRequest(request.request, inputs))


class RequestBroadcaster:
    """Broadcasts requests across distributed ranks (TP, PP, CP).

    Requests go out without their prompt_embeds rows (``_without_prompt_embeds_rows``).
    With ``prompts_to_owners`` the broadcast carries requests without their prompts, and
    ``deliver_prompts`` sends each prompt only to the rank the request is admitted on.
    With ``gen_skip_min_bytes``, eligible Helix generation requests skip prompt IDs on
    every rank, including rank zero. The threshold counts four bytes per ID.
    """

    def __init__(
        self,
        dist: Distributed,
        hang_detector: HangDetector,
        sync_clock: bool = False,
        prompts_to_owners: bool = False,
        gen_skip_min_bytes: int | None = None,
    ) -> None:
        self.dist = dist
        self.hang_detector = hang_detector
        self.send_requests_handler = None
        # sync_clock: rank 0's time.monotonic() and ``aux`` (>= 0) ride along
        # with the request count (or in the single-round header), read on
        # every rank as ``rank0_now`` and ``rank0_aux``. Must be the same on
        # all ranks: it changes the length.
        self.sync_clock = sync_clock
        self.rank0_now: Optional[float] = None
        self.aux: Optional[float] = None
        self.rank0_aux: Optional[float] = None
        if prompts_to_owners or gen_skip_min_bytes is not None:
            # Every rank fails here at startup, rather than rank 0 alone mid-broadcast.
            _check_prompt_splice()
        self.prompts_to_owners = prompts_to_owners
        self._gen_skip_min_bytes = gen_skip_min_bytes
        # The pipelined request-count probe (pipeline_count_probe): the probe the previous call
        # started, and on rank 0 the requests whose count it carries.
        self._pipelined = False
        self._pending_probe = None
        self._announced: list["RequestQueueItem"] = []

    def pipeline_count_probe(self) -> bool:
        """Arm the pipelined request-count probe at load; whether it is armed. A busy ``broadcast``
        completes the previous call's probe, an idle one (``prefer_cpu``) leaves none started."""
        reasons = []
        if self.dist.has_pp:
            reasons.append("pipeline parallelism")
        if self.sync_clock:
            reasons.append("a synchronized clock")
        if not self.dist.supports_nonblocking_int64_broadcast:
            reasons.append("no nonblocking int64 broadcast")
        if self.dist.supports_single_round_broadcast:
            reasons.append("the single-round broadcast")
        if self.dist.world_size == 1 or reasons:
            if reasons and self.dist.rank == 0:
                logger.info(f"Pipelined request-count probe not armed: {', '.join(reasons)}")
            return False
        self._pipelined = True
        if self.dist.rank == 0:
            logger.info(
                "Pipelined request-count probe armed: requests reaching a busy pass are admitted "
                "one pass later"
            )
        return True

    @property
    def holds_requests(self) -> bool:
        """On rank 0: the requests announced by the started probe are not delivered yet (the next
        ``broadcast`` delivers them, so the fetch before it must not wait for more)."""
        return bool(self._announced)

    def drain(self) -> list["RequestQueueItem"]:
        """Complete the started probe without delivering what it announced, on every rank at the
        same pass (the probe is a collective); return those requests (rank 0, empty elsewhere)."""
        if self._pending_probe is not None:
            with self.hang_detector.pause():
                self._pending_probe.wait()
        self._pending_probe = None
        announced, self._announced = self._announced, []
        return announced

    def take_announced(self) -> list["RequestQueueItem"]:
        """Rank-local: forget and return what the started probe announced (rank 0). The next
        ``broadcast`` still completes the probe on every rank, delivering none of it."""
        announced, self._announced = self._announced, []
        return announced

    def _deliver_announced(self) -> list["RequestQueueItem"]:
        """Complete the started probe and deliver the requests it announced.
        Every rank runs the same collectives in the same order."""
        count = 0
        if self._pending_probe is not None:
            with self.hang_detector.pause():
                count = int(self._pending_probe.wait()[0])
            self._pending_probe = None
        delivered = []
        if count:
            if self.dist.rank == 0:
                self._broadcast_requests(self._announced)
                delivered = self._announced
            else:
                with self.hang_detector.pause():
                    delivered = self._broadcast_requests([])
        self._announced = []
        return delivered

    def _broadcast_pipelined(
        self, new_requests: list["RequestQueueItem"]
    ) -> list["RequestQueueItem"]:
        """Deliver the requests the previous call announced; announce ``new_requests`` (rank 0)."""
        delivered = self._deliver_announced()
        self._announced = list(new_requests) if self.dist.rank == 0 else []
        self._pending_probe = self.dist.ibroadcast_int64([len(self._announced)], root=0)
        return delivered

    def broadcast(
        self,
        new_requests: list["RequestQueueItem"],
        *,
        known_nonempty: bool = False,
        prefer_cpu: bool = False,
    ) -> list["RequestQueueItem"]:
        """Broadcast self-contained request envelopes across ranks.

        All ranks receive the original length when Helix generation skips prompt IDs.

        Args:
            new_requests: Requests fetched on rank 0 (ignored on other ranks).
            prefer_cpu: Keep the request-count probe on the CPU transport.
                Pass True from the IDLE fetch path, where non-root ranks park
                in the probe while rank 0 blocks on the request queue (up to
                20 min): a GPU-staged probe holds a spinning NCCL kernel on
                the device for the whole park and puts the wait under the
                NCCL watchdog. With the pipelined probe, such a call first
                delivers what the started probe announced and then parks in
                the blocking probe. Must be rank-consistent, like known_nonempty.
            known_nonempty: All ranks already agree out-of-band (e.g. via the
                pending-count hint piggybacked on the ADP rank-state allgather)
                that rank 0 holds at least one request, so the request-count
                probe broadcast is skipped and every rank enters the payload
                broadcast directly. Must be passed with the same value on all
                ranks.
        """
        if self._gen_skip_min_bytes is not None and self.dist.rank == 0 and new_requests:
            new_requests = strip_for_gen_skip(new_requests, self._gen_skip_min_bytes)
        delivered = []
        if self._pipelined:
            if not prefer_cpu:
                return self._broadcast_pipelined(new_requests)
            # On an idle pass rank 0 can block in its fetch: wait for it in the paused probe below.
            delivered = self._deliver_announced()
        if not known_nonempty:
            if self._single_round(prefer_cpu):
                return self._broadcast_single_round(new_requests)
            request_count = len(new_requests) if self.dist.rank == 0 else 0
            # Idle non-root ranks can wait here while rank 0 blocks in the
            # pause-wrapped request queue fetch, so keep the probe pause-wrapped too.
            with self.hang_detector.pause():
                request_count = self._broadcast_request_count(request_count, prefer_cpu=prefer_cpu)

            if request_count == 0:
                return delivered

        if self.dist.rank == 0:
            self._broadcast_requests(new_requests)
        else:
            with self.hang_detector.pause():
                new_requests = self._broadcast_requests(new_requests)
        # Without an announced delivery, the caller's own list, as the plain broadcast returns it.
        return delivered + new_requests if delivered else new_requests

    def _single_round(self, prefer_cpu: bool) -> bool:
        """Whether the count probe + payload pair collapses into one collective.

        Rank-consistent: ``prefer_cpu`` is so by the caller's contract, the
        rest is static topology / transport state shared by every rank. The
        PP route keeps its probe + send/recv chain and the idle path
        (``prefer_cpu``) keeps the CPU-transport probe as its wake mechanism.
        ``sync_clock`` rides in the envelope (``_broadcast_single_round``).
        """
        return (
            not prefer_cpu
            and self.dist.world_size > 1
            and not self.dist.has_pp
            and bool(getattr(self.dist, "supports_single_round_broadcast", False))
        )

    @nvtx_range("broadcast_requests")
    def _broadcast_single_round(
        self, new_requests: list["RequestQueueItem"]
    ) -> list["RequestQueueItem"]:
        """One collective: rank 0 sends request envelopes or "nothing".

        Empty iterations cost one size exchange instead of the count probe's
        two collectives; iterations with new requests cost two collectives
        instead of four. Rank 0 stages the payload asynchronously and is not
        held on this call (``TorchDist._cuda_broadcast_object``: it can run
        one call ahead of the slowest peer, no further); non-root ranks wait
        here for rank 0 exactly as they did in the probe. The hang-detector
        pause covers both the non-root wait and the root's bounded fence.

        With ``sync_clock`` rank 0's clock and aux ride in a fixed-size header
        next to the size word (``broadcast_or_none_with_header``), so the
        collective counts stay one (empty) and two (requests).
        """
        payloads = None
        is_root = self.dist.rank == 0
        if is_root and new_requests:
            payloads = self._root_payloads(new_requests)
        if self.sync_clock:
            # Same microsecond encoding as the probe (_broadcast_request_count), so the clock never steps back
            # when consecutive iterations take different routes.
            header = [0, -1]
            if is_root:
                aux_us = int(self.aux * 1e6) if self.aux is not None else -1
                header = [int(time.monotonic() * 1e6), aux_us]
            with self.hang_detector.pause():
                (now_us, aux_us), received = self.dist.broadcast_or_none_with_header(
                    payloads, header, root=0
                )
            self.rank0_now = now_us / 1e6
            self.rank0_aux = None if aux_us < 0 else aux_us / 1e6
        else:
            with self.hang_detector.pause():
                received = self.dist.broadcast_or_none(payloads, root=0)
        if received is None:
            return []
        if self.dist.rank == 0:
            return new_requests
        return received

    def _broadcast_request_count(self, request_count: int, prefer_cpu: bool = False) -> int:
        """Broadcast rank 0's request count and, with ``sync_clock``, its clock and aux in us."""
        header = [request_count]
        if self.sync_clock:
            is_root = self.dist.rank == 0
            header.append(int(time.monotonic() * 1e6) if is_root else 0)
            header.append(int(self.aux * 1e6) if is_root and self.aux is not None else -1)
        header = self._broadcast_header(header, prefer_cpu=prefer_cpu)
        if self.sync_clock:
            self.rank0_now = header[1] / 1e6
            self.rank0_aux = None if header[2] < 0 else header[2] / 1e6
        return header[0]

    def _broadcast_header(self, header: list[int], prefer_cpu: bool = False) -> list[int]:
        """Broadcast rank 0's header using the same PP route as requests."""
        if self.dist.world_size == 1:
            return header

        if not self.dist.has_pp:
            return [
                int(v) for v in self.dist.broadcast_int64(header, root=0, prefer_cpu=prefer_cpu)
            ]

        if self.dist.is_first_pp_rank:
            with nvtx_range("tp_broadcast_request_count"):
                header = [int(v) for v in self.dist.tp_cp_broadcast_int64(header, root=0)]

        tag = self.dist.pp_size + 1  # Avoid the heavy request payload tag.

        if not self.dist.is_first_pp_rank:
            with nvtx_range("recv_request_count_from_prev_pp"):
                header = self.dist.recv_object(self.dist.prev_pp_rank, tag)

        if not self.dist.is_last_pp_rank:
            with nvtx_range("send_request_count_to_next_pp"):
                self.dist.send_object(header, self.dist.next_pp_rank, tag)

        return header

    @nvtx_range("broadcast_requests")
    def _broadcast_requests(
        self, new_requests: list["RequestQueueItem"]
    ) -> list["RequestQueueItem"]:
        """Broadcast request envelopes across pipeline stages."""
        if self.dist.world_size == 1:
            return new_requests
        payloads = self._root_payloads(new_requests) if self.dist.rank == 0 else new_requests

        if not self.dist.has_pp:
            return self.dist.broadcast(payloads, root=0)

        # Broadcast within first PP stage before send/recv chain to other PP stages.
        # This needs to cover both TP and CP ranks within the first PP stage.
        if self.dist.is_first_pp_rank:
            with nvtx_range("tp_broadcast_requests"):
                payloads = self.dist.tp_cp_broadcast(payloads, root=0)

        # Tag for communication
        tag = self.dist.pp_size  # Use pp_size as tag to avoid conflicts

        # Send payloads
        if not self.dist.is_first_pp_rank:
            with nvtx_range("recv_requests_from_prev_pp"):
                payloads = self.dist.recv_object(self.dist.prev_pp_rank, tag)

        # isend new requests may cause deadlock, when CUDA_LAUNCH_BLOCKING=1
        # or PP microbatches can't overlap, the deadlock will happen:
        # 1. rank1 will wait on nccl.send(rank2), without invoking mpi.wait(isend-handle)
        # 2. rank2 will wait on mpi.recv(rank1) but never receive the new requests.
        # 3. rank1 will hang on nccl.send because rank2 will never reach nccl.recv(rank1).
        pp_send_func = (
            self.dist.isend_object
            if os.environ.get("TRTLLM_PP_REQ_SEND_ASYNC", "0") == "1"
            else self.dist.send_object
        )

        if not self.dist.is_last_pp_rank:
            if self.send_requests_handler is not None:
                with nvtx_range("wait_prev_send_requests_handler"):
                    self.send_requests_handler.wait()
            with nvtx_range("send_requests_to_next_pp"):
                self.send_requests_handler = pp_send_func(payloads, self.dist.next_pp_rank, tag)

        return payloads

    def _root_payloads(self, new_requests: list["RequestQueueItem"]) -> list["RequestQueueItem"]:
        """Prepare peer payloads without changing the requests that rank zero keeps."""
        if self.prompts_to_owners:
            return [_without_prompt(_without_prompt_embeds_rows(item)) for item in new_requests]
        return [_without_prompt_embeds_rows(item) for item in new_requests]

    @nvtx_range("deliver_prompts")
    def deliver_prompts(self, all_ranks_new_requests: dict[int, list["RequestQueueItem"]]) -> None:
        """Send rank 0's prompts of the admitted requests to their owning ranks."""
        if not self.prompts_to_owners:
            return
        if self.dist.rank == 0:
            payloads, sends = [], []
            for rank, items in all_ranks_new_requests.items():
                if rank == 0 or not items:
                    continue
                lengths = [item.request.num_input_tokens for item in items]
                for start, stop, _ in _prompt_batch_slices(lengths):
                    batch = [item.request.get_input_token_ids_array() for item in items[start:stop]]
                    payloads.append(batch[0] if len(batch) == 1 else np.concatenate(batch))
                    sends.append(self.dist.isend(payloads[-1], rank, _OWNER_PROMPT_TAG))
            for send in sends:
                send.Wait()
            return
        items = all_ranks_new_requests[self.dist.rank]
        if not items:
            return
        lengths = [cast(int, item.num_input_tokens) for item in items]
        for start, stop, total_tokens in _prompt_batch_slices(lengths):
            payload = np.empty(total_tokens, dtype=np.int32)
            self.dist.recv(payload, 0, _OWNER_PROMPT_TAG)
            offset = 0
            for item, num_tokens in zip(items[start:stop], lengths[start:stop]):
                item.prompt_token_ids = payload[offset : offset + num_tokens]
                offset += num_tokens
