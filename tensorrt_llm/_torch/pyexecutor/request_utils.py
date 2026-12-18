# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Utility functions for request processing."""

import dataclasses
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from .scheduler import WaitingQueue

import torch

from tensorrt_llm._utils import nvtx_range
from tensorrt_llm.mapping import CpType

from ..distributed import Distributed
from .hang_detector import HangDetector
from .llm_request import ExecutorRequest, LlmRequest, executor_request_to_llm_request
from .pp_req_send_queue import PPRequestSendQueue, pp_req_send_async_enabled

# Type alias for request queue items (to avoid circular import)
# The actual RequestQueueItem class is defined in executor_request_queue.py


class LightDisaggregatedParams:
    """The disaggregated parameter that admission reads on every rank (light broadcast)."""

    __slots__ = ("schedule_style",)

    def __init__(self, schedule_style):
        self.schedule_style = schedule_style


class LightExecutorRequest:
    """The fields of a queued executor request that every attention-DP rank reads.

    With the light broadcast (``TLLM_ADP_LIGHT_BROADCAST=1``), every rank but rank 0 holds this view of each
    waiting request instead of the full executor request. Before placement, the ranks read only these fields
    of a waiting request:

    - ``priority``: the waiting-queue order;
    - ``num_input_tokens`` and ``py_scheduling_params``: the per-rank admission check and the attention-DP
      routers that place by token counts (``DefaultADPRouter``, ``ConversationAwareADPRouter``);
    - ``py_conversation_params``: the conversation router;
    - ``request_type`` and ``py_disaggregated_params.schedule_style``: the disaggregated request kind;
    - ``client_id``: the error responses of a waiting queue drained on a fatal error.

    ``__slots__`` makes any other read fail loudly instead of silently. The prompt token ids and every other
    field reach only the rank the request is placed on (``RequestBroadcaster.deliver_placed_requests``),
    before that rank builds its LlmRequest.
    """

    __slots__ = (
        "client_id",
        "priority",
        "request_type",
        "num_input_tokens",
        "py_scheduling_params",
        "py_conversation_params",
        "py_disaggregated_params",
    )

    def __init__(self, request: ExecutorRequest):
        self.client_id = request.client_id
        self.priority = request.priority
        self.request_type = request.request_type
        self.num_input_tokens = request.num_input_tokens
        self.py_scheduling_params = getattr(request, "py_scheduling_params", None)
        # Every request carries the attribute; the full broadcast requires it too.
        self.py_conversation_params = request.py_conversation_params
        disaggregated_params = getattr(request, "py_disaggregated_params", None)
        self.py_disaggregated_params = (
            None
            if disaggregated_params is None
            else LightDisaggregatedParams(disaggregated_params.schedule_style)
        )


def light_request_queue_item(item):
    """Copy of a RequestQueueItem whose executor request is a LightExecutorRequest.

    Items without an executor request (cancel, control, shutdown, prefix-load completion items) are returned
    unchanged.
    """
    if item.request is None:
        return item
    return dataclasses.replace(item, request=LightExecutorRequest(item.request))


def get_num_child_requests(request: ExecutorRequest) -> int:
    """Get the number of child requests for a given request.

    Args:
        request: The executor request to check.

    Returns:
        Number of child requests (0 if beam search, otherwise num_return_sequences - 1).
    """
    sampling_config = request.sampling_config
    return 0 if sampling_config.beam_width > 1 else (sampling_config.num_return_sequences or 1) - 1


def collect_py_objects_from_requests(
    requests: List, attribute_name: str, include_none: bool = False
) -> Optional[Tuple[str, Dict]]:
    """Collect Python-only objects from requests.

    Args:
        requests: List of RequestQueueItem objects.
        attribute_name: Name of the attribute to collect.
        include_none: Include requests whose attribute value is None. When
            enabled, the source request must have the attribute.

    Returns:
        Tuple of (attribute_name, dict mapping request_id to object) or None if empty.
    """
    req_id_to_obj = {}
    for item in requests:
        if not item.is_normal_request:
            continue
        if item.request:
            if include_none:
                req_id_to_obj[item.id] = getattr(item.request, attribute_name)
            else:
                obj = getattr(item.request, attribute_name, None)
                if obj is not None:
                    req_id_to_obj[item.id] = obj
    return None if not req_id_to_obj else (attribute_name, req_id_to_obj)


def attach_py_objects_to_requests(requests: List, py_request_objects: Tuple) -> None:
    """Attach Python-only objects to each request.

    Args:
        requests: List of RequestQueueItem objects.
        py_request_objects: Tuple of (attribute_name, dict) pairs.
    """
    for attr_name, req_obj_dict in py_request_objects:
        for item in requests:
            if item.request:
                if item.id in req_obj_dict:
                    setattr(item.request, attr_name, req_obj_dict[item.id])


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
    req_item, all_ranks_num_active_requests: List[int], max_num_active_requests: int
) -> bool:
    """Check if a request can be processed immediately for attention DP.

    Args:
        req_item: The request queue item to check.
        all_ranks_num_active_requests: Number of active requests for each rank.
        max_num_active_requests: Maximum number of active requests per rank.

    Returns:
        True if the request can be processed, False otherwise.
    """
    scheduling_params = getattr(req_item.request, "py_scheduling_params", None)
    if scheduling_params is None:
        return True

    target_dp_rank = scheduling_params.attention_dp_rank
    if target_dp_rank is None or scheduling_params.attention_dp_relax:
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
    all_ranks_num_active_requests: Optional[List[int]] = None,
) -> List:
    """Get requests from the waiting queue.

    Args:
        waiting_queue: The queue to pop items from.
        max_req_count: Maximum items to retrieve. Returns empty list if <=0.
        enable_attention_dp: Whether to enable attention DP scheduling.
        max_num_active_requests: Maximum number of active requests per rank.
        all_ranks_num_active_requests: Number of active requests for each rank.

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
                req_item, scheduling_all_ranks_num_active_requests, max_num_active_requests
            )
            if enable_attention_dp
            else True
        )

        if can_process:
            items.append(req_item)
            req_count += 1 + num_children
        else:
            pending_requests.append(req_item)

    # Put the pending requests back to the waiting queue
    # All ranks should have the same waiting queue
    waiting_queue.prepend_requests(pending_requests)

    return items


def partition_context_for_helix(
    input_token_ids: List[int], cp_rank: int, cp_size: int, tokens_per_block: int
) -> Tuple[List[int], List[int], int, int]:
    """Partition context for Helix CP.

    Args:
        input_token_ids: List of input token IDs.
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
    all_input_ids = torch.tensor(input_token_ids, dtype=torch.int64).unsqueeze(0)
    input_len = all_input_ids.shape[-1]

    num_total_blocks = (input_len + tokens_per_block - 1) // tokens_per_block
    if num_total_blocks == 0:
        raise ValueError("Cannot partition an empty prompt for Helix CP: num_total_blocks == 0.")
    # NOTE: When num_total_blocks < cp_size, CP ranks in [num_total_blocks, cp_size)
    # own zero blocks ("empty" ranks). This is supported: such ranks contribute a
    # no-op (-inf, 0) to the Helix attention combine and receive zero KV blocks
    # during cache transmission. Rank 0 always owns global block 0, so the combine
    # denominator is never zero.

    # Pad the last (partial) block so every block has exactly tokens_per_block tokens.
    padding_len = 0
    if input_len % tokens_per_block != 0:
        padding_len = tokens_per_block - (input_len % tokens_per_block)
        padding_ids = torch.zeros([1, padding_len], dtype=torch.int64)
        all_input_ids = torch.cat((all_input_ids, padding_ids), dim=-1)
    all_position_ids = torch.arange(0, input_len + padding_len, dtype=torch.int64).unsqueeze(0)

    # Round-robin block assignment across CP ranks: rank r owns blocks {r, r+cp_size, r+2*cp_size, ...}.
    # This must agree with the C++ KV cache split kernels (cacheSplitConcat.cu) so that the input
    # tokens this rank processes correspond to the KV blocks it received from the context server.
    input_id_blocks = list(all_input_ids.split(tokens_per_block, dim=-1))
    position_id_blocks = list(all_position_ids.split(tokens_per_block, dim=-1))

    curank_input_blocks = input_id_blocks[cp_rank::cp_size]
    curank_position_blocks = position_id_blocks[cp_rank::cp_size]
    # Empty rank: this CP rank owns no blocks for this sequence (num_total_blocks < cp_size).
    if len(curank_input_blocks) == 0:
        return [], [], input_len, padding_len

    input_ids_this_rank = torch.cat(curank_input_blocks, dim=-1).flatten().tolist()
    position_ids_this_rank = torch.cat(curank_position_blocks, dim=-1).flatten().tolist()

    # The (single) padded block is the global last block; under round-robin it is owned by rank
    # (num_total_blocks - 1) % cp_size, and is the last local block on that rank. Strip its padding.
    last_block_owner = (num_total_blocks - 1) % cp_size
    if cp_rank == last_block_owner and padding_len > 0:
        input_ids_this_rank = input_ids_this_rank[:-padding_len]
        position_ids_this_rank = position_ids_this_rank[:-padding_len]

    return input_ids_this_rank, position_ids_this_rank, input_len, padding_len


def merge_requests_to_llm_requests(
    new_requests: List, exclude_last_generation_logits: bool, fast_input_tokens: bool = False
) -> List[LlmRequest]:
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
            fast_input_tokens=fast_input_tokens,
        )
        req_with_children.append(req)
        if req.child_requests:
            req_with_children.extend(req.child_requests)
    return req_with_children


def merge_helix_requests(
    new_requests: List,
    cp_rank: int,
    cp_size: int,
    tokens_per_block: int,
    exclude_last_generation_logits: bool,
) -> List[LlmRequest]:
    """Merge requests for Helix CP.

    Note: Helix parallelism is a decode-only feature run with disaggregated serving.
    This function gets called on gen server during initialization of a new request.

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
        input_ids_this_rank, position_ids_this_rank, input_len, _ = partition_context_for_helix(
            req_item.request.input_token_ids, cp_rank, cp_size, tokens_per_block
        )

        req = executor_request_to_llm_request(
            req_id=req_item.id,
            executor_request=req_item.request,
            child_req_ids=req_item.child_req_ids,
            exclude_last_generation_logits=exclude_last_generation_logits,
            input_token_ids=input_ids_this_rank,
            position_ids=position_ids_this_rank,
        )
        req.total_input_len_cp = input_len
        req.seqlen_this_rank_cp = len(input_ids_this_rank)
        req_with_children.append(req)
        if req.child_requests:
            req_with_children.extend(req.child_requests)

    return req_with_children


@nvtx_range("merge_requests")
def merge_requests(
    new_requests: List,
    cp_config: dict,
    cp_rank: int,
    cp_size: int,
    exclude_last_generation_logits: bool,
    fast_input_tokens: bool = False,
) -> List[LlmRequest]:
    """Merge RequestQueueItems to LlmRequests based on CP configuration.

    This is a router function that dispatches to the appropriate merge function
    based on the CP (Context Parallelism) configuration.

    Args:
        new_requests: List of RequestQueueItem objects.
        cp_config: CP configuration dict. May contain 'cp_type' and
            'tokens_per_block'.
        cp_rank: Current CP rank.
        cp_size: Total number of CP ranks.
        exclude_last_generation_logits: Whether to exclude last generation logits.

    Returns:
        List of LlmRequest objects.

    Raises:
        NotImplementedError: If cp_type is not supported.
    """
    if "cp_type" in cp_config:
        cp_type = cp_config["cp_type"]
        if cp_type == CpType.HELIX:
            return merge_helix_requests(
                new_requests,
                cp_rank=cp_rank,
                cp_size=cp_size,
                tokens_per_block=cp_config["tokens_per_block"],
                exclude_last_generation_logits=exclude_last_generation_logits,
            )
        else:
            raise NotImplementedError(f"Unsupported cp type {cp_type.name}.")

    return merge_requests_to_llm_requests(
        new_requests, exclude_last_generation_logits, fast_input_tokens=fast_input_tokens
    )


class RequestBroadcaster:
    """Broadcasts requests across distributed ranks (TP, PP, CP).

    With ``light_broadcast`` (``TLLM_ADP_LIGHT_BROADCAST=1``: attention DP over MPI, without PP or CP, with a
    router that places by token counts), rank 0 broadcasts a LightExecutorRequest view of each new request and
    keeps the full requests; once the router has placed requests, ``deliver_placed_requests`` sends each full
    request and its Python-only objects only to the rank it is placed on.
    """

    def __init__(
        self, dist: Distributed, hang_detector: HangDetector, light_broadcast: bool = False
    ):
        self.dist = dist
        self.hang_detector = hang_detector
        # Request-payload sends to the next PP rank not yet waited on; at most
        # TRTLLM_PP_REQ_SEND_DEPTH of them (default 1) are in flight.
        self.send_requests_queue = PPRequestSendQueue.from_env(rank=getattr(dist, "rank", None))
        self.light_broadcast = light_broadcast

    def broadcast(self, new_requests: List) -> Tuple[List, Optional[Tuple]]:
        """Broadcast requests and Python objects across ranks."""
        request_count = len(new_requests) if self.dist.rank == 0 else 0
        # Idle non-root ranks can wait here while rank 0 blocks in the
        # pause-wrapped request queue fetch, so keep the probe pause-wrapped too.
        with self.hang_detector.pause():
            request_count = self._broadcast_request_count(request_count)

        if request_count == 0:
            return [], None

        if self.light_broadcast:
            # Rank 0 keeps the full requests; the other ranks get light views.
            if self.dist.rank == 0:
                self._broadcast_requests(
                    [light_request_queue_item(item) for item in new_requests], None
                )
                return new_requests, None
            with self.hang_detector.pause():
                new_requests, _ = self._broadcast_requests(new_requests, None)
            return new_requests, None

        if self.dist.rank == 0:
            py_request_objects = self._collect_py_objects(new_requests)
        else:
            py_request_objects = None

        if self.dist.rank == 0:
            # Preserve original `new_requests` on rank 0
            _ = self._broadcast_requests(new_requests, py_request_objects)
        else:
            with self.hang_detector.pause():
                new_requests, py_request_objects = self._broadcast_requests(
                    new_requests, py_request_objects
                )

        return new_requests, py_request_objects

    def deliver_placed_requests(self, all_ranks_new_requests: Dict[int, List]) -> None:
        """Put the full executor request on each placed item of its owner rank (light broadcast only).

        Every rank calls this with the same placement (TP rank -> RequestQueueItems, as the attention-DP router
        returns it). When a request is placed on a rank other than 0, rank 0 scatters to each such rank the full
        executor requests of its items and their Python-only objects, and that rank attaches them to its items
        as the full payload broadcast does. A rank that owns no such request receives nothing; when every
        request stays on rank 0, no rank enters the scatter.
        """
        placed = {
            rank: [item for item in items if item.request is not None]
            for rank, items in all_ranks_new_requests.items()
            if rank != 0
        }
        if not any(placed.values()):
            return

        if self.dist.tp_rank == 0:
            payloads = [None] * self.dist.tp_size
            for rank, items in placed.items():
                if items:
                    payloads[rank] = (
                        [item.id for item in items],
                        [item.request for item in items],
                        self._collect_py_objects(items),
                    )
            self.dist.tp_scatter(payloads, root=0)
            return

        with self.hang_detector.pause():
            payload = self.dist.tp_scatter(None, root=0)
        items = placed.get(self.dist.tp_rank, [])
        request_ids, requests, py_request_objects = payload if payload is not None else ([], [], ())
        if request_ids != [item.id for item in items]:
            raise RuntimeError(
                f"Rank {self.dist.tp_rank}: placed requests {[item.id for item in items]} "
                f"do not match the delivered requests {request_ids}"
            )
        for item, request in zip(items, requests):
            item.request = request
        if py_request_objects:
            attach_py_objects_to_requests(items, py_request_objects)

    def _broadcast_request_count(self, request_count: int) -> int:
        """Broadcast rank 0's request count using the same PP route as requests."""
        if self.dist.world_size == 1:
            return request_count

        if not self.dist.has_pp:
            return int(self.dist.broadcast_int64([request_count], root=0)[0])

        if self.dist.is_first_pp_rank:
            with nvtx_range("tp_broadcast_request_count"):
                request_count = int(self.dist.tp_cp_broadcast_int64([request_count], root=0)[0])

        tag = self.dist.pp_size + 1  # Avoid the heavy request payload tag.

        if not self.dist.is_first_pp_rank:
            with nvtx_range("recv_request_count_from_prev_pp"):
                request_count = self.dist.recv_object(self.dist.prev_pp_rank, tag)

        if not self.dist.is_last_pp_rank:
            with nvtx_range("send_request_count_to_next_pp"):
                self.dist.send_object(request_count, self.dist.next_pp_rank, tag)

        return request_count

    def _collect_py_objects(self, new_requests: List) -> Tuple:
        """Collect Python-only objects from requests."""
        py_logits_post_processors = collect_py_objects_from_requests(
            new_requests, "py_logits_post_processors"
        )
        py_multimodal_data = collect_py_objects_from_requests(new_requests, "py_multimodal_data")
        py_scheduling_params = collect_py_objects_from_requests(
            new_requests, "py_scheduling_params"
        )
        py_num_logprobs = collect_py_objects_from_requests(new_requests, "py_num_logprobs")
        py_disaggregated_params = collect_py_objects_from_requests(
            new_requests, "py_disaggregated_params"
        )
        py_conversation_params = collect_py_objects_from_requests(
            new_requests, "py_conversation_params", include_none=True
        )
        py_lora_path = collect_py_objects_from_requests(new_requests, "py_lora_path")

        return tuple(
            filter(
                None,
                [
                    py_logits_post_processors,
                    py_multimodal_data,
                    py_scheduling_params,
                    py_num_logprobs,
                    py_disaggregated_params,
                    py_conversation_params,
                    py_lora_path,
                ],
            )
        )

    @nvtx_range("broadcast_requests")
    def _broadcast_requests(
        self, new_requests: List, py_request_objects
    ) -> Tuple[List, Optional[Dict]]:
        """Broadcast requests across pipeline stages."""
        payloads = (new_requests, py_request_objects)

        if self.dist.world_size == 1:
            return payloads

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
            self.dist.isend_object if pp_req_send_async_enabled() else self.dist.send_object
        )

        if not self.dist.is_last_pp_rank:
            # Wait on the oldest request send only while the queue is full
            # (depth 1: the previous send, as without the knob). The payload
            # is pickled when the send is posted (large out-of-band pickle
            # buffers excepted, see pp_req_send_queue.py) and its buffers are
            # owned by the handle, which the queue keeps until the wait.
            while self.send_requests_queue.full():
                with nvtx_range("wait_prev_send_requests_handler"):
                    self.send_requests_queue.wait_oldest()
            with nvtx_range("send_requests_to_next_pp"):
                handle = pp_send_func(payloads, self.dist.next_pp_rank, tag)
            self.send_requests_queue.push(handle)

        return payloads

    def drain_pending_sends(self) -> int:
        """Wait on every request send still in flight (a no-op at depth 1).

        Called once the executor loop has ended: every rank received all
        payloads up to the shutdown request, so each send has its receive.

        Returns:
            The number of sends waited on.
        """
        return self.send_requests_queue.drain()
