# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import MethodType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor._util import (
    compute_max_num_sequences,
    should_enable_overlap_headroom,
)
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.kv_cache_load import KvLoadTracker
from tensorrt_llm._torch.pyexecutor.llm_request import ExecutorRequest, LlmRequest, LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor, _GenerationOnlyRun
from tensorrt_llm._torch.pyexecutor.scheduler import FCFSWaitingQueue, ScheduledRequests
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import (
    DefaultADPRouter,
    RankState,
    WorkAwareADPRouter,
)
from tensorrt_llm._torch.pyexecutor.seq_slot_manager import SeqSlotManager
from tensorrt_llm.bindings.executor import Request, RequestType
from tensorrt_llm.executor.request import DEFAULT_REQUEST_PRIORITY
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


def _admission_executor(
    rank: int, rank_count: int, batch_size: int, headroom: bool
) -> SimpleNamespace:
    dist = SimpleNamespace(
        rank=rank,
        tp_rank=rank,
        tp_size=rank_count,
        pp_size=1,
        cp_rank=0,
        cp_size=1,
        world_size=rank_count,
        cp_config={},
        has_cp_helix=False,
    )
    observed = []
    executor = SimpleNamespace(
        dist=dist,
        adp_router=DefaultADPRouter(dist=dist, has_seq_slot_headroom=headroom),
        enable_attention_dp=True,
        max_num_active_requests=batch_size,
        enable_iter_perf_stats=True,
        _adp_iter_stats=SimpleNamespace(payload_for_exchange=lambda: None),
        _with_pending_work_flag=lambda payload: payload,
        _publish_adp_iter_stats=lambda *args, **kwargs: None,
        _update_new_active_requests_queue_latency=lambda requests: None,
        _conversation_activity=SimpleNamespace(
            observe_admission=lambda request, now: observed.append(request)
        ),
        observed_conversation_admissions=observed,
        num_fetch_requests=0,
        num_fetch_requests_cur_rank=0,
        is_benchmark_disagg=False,
        is_warmup=False,
        _enable_non_overlap_adp_forward_intent=True,
        _fetch_hint_enabled=False,
        _kv_load_tracker=KvLoadTracker(None, rank=rank, enabled=False),
        _kv_cache_capacity={},
        _kv_connector_moves_kv=False,
        _kv_connector_deadlines={},
        kv_cache_transceiver=None,
        canceled_req_ids=[],
        _pending_request_id_releases=[],
        _cp_ready_request_id_releases=[],
        _overlap_request_id_holds={},
        _overlap_deferred_request_id_releases={},
        request_broadcaster=SimpleNamespace(deliver_prompts=lambda requests: None),
        track_unique_tokens=False,
        _should_exclude_last_generation_logits=lambda: False,
        observed_live_counts=[],
        _postlaunch_build=False,
        _num_embeddings=123,
    )
    executor._fetch_and_enqueue_requests = lambda queue, live, **_: (
        executor.observed_live_counts.append(live)
    )
    for name in (
        "_get_request_admission_capacity",
        "_pop_from_waiting_queue",
        "_cancel_queued_requests",
        "_exchange_cp_request_id_releases",
        "_stage_postlaunch_items",
    ):
        setattr(executor, name, MethodType(getattr(PyExecutor, name), executor))
    return executor


def _fetch_all_ranks(
    executors: list[SimpleNamespace],
    queues: list[FCFSWaitingQueue],
    residents: list[list[LlmRequest]],
) -> list[list[LlmRequest]]:
    # Produce peer payloads through the real router before simulating transport.
    payloads = []
    for executor, active in zip(executors, residents, strict=True):
        executor.dist.tp_allgather_int64 = lambda payload: [np.asarray(payload)]
        executor.dist.tp_allgather = lambda payload: [payload]
        state = executor.adp_router.gather_all_rank_states(active)[0]
        payloads.append(state.serialize())

    admitted = []
    for rank, (executor, queue, active) in enumerate(
        zip(executors, queues, residents, strict=True)
    ):
        executor.dist.tp_allgather = lambda payload, rank=rank: [
            payload if peer == rank else peer_payload for peer, peer_payload in enumerate(payloads)
        ]
        admitted.append(PyExecutor._fetch_new_requests(executor, queue, active))
    return admitted


def _seat(manager: SeqSlotManager, requests: list[LlmRequest]) -> None:
    batch = ScheduledRequests()
    batch.generation_requests = requests
    manager.prepare_resources(batch)


def _enqueue_cohort(queues: list[FCFSWaitingQueue], first_id: int, count: int) -> None:
    for queue in queues:
        queue.add_requests(
            RequestQueueItem(
                request_id,
                ExecutorRequest.adapt(Request(input_token_ids=[1, 2], max_tokens=1)),
            )
            for request_id in range(first_id, first_id + count)
        )


@pytest.mark.parametrize("disable_overlap", [False, True], ids=["overlap", "no-overlap"])
def test_adp_replacements_acquire_slots_before_retiring_requests_release_them(
    disable_overlap: bool,
) -> None:
    rank_count, batch_size = 2, 2
    mapping = Mapping(world_size=rank_count, tp_size=rank_count, enable_attention_dp=True)
    headroom = should_enable_overlap_headroom(mapping, disable_overlap, kv_cache_manager_is_v2=True)
    capacity = compute_max_num_sequences(
        mapping, batch_size, disable_overlap, enable_overlap_headroom=headroom
    )
    executors = [
        _admission_executor(rank, rank_count, batch_size, headroom) for rank in range(rank_count)
    ]
    queues = [FCFSWaitingQueue() for _ in executors]
    managers = [SeqSlotManager(capacity) for _ in executors]
    cohort_size = rank_count * batch_size
    _enqueue_cohort(queues, 1, cohort_size)
    resident = _fetch_all_ranks(executors, queues, [[] for _ in executors])
    for executor, manager, requests in zip(executors, managers, resident, strict=True):
        assert executor.observed_conversation_admissions == requests
        assert len(requests) == batch_size
        _seat(manager, requests)

    for iteration in range(3):
        first_id = 1 + (iteration + 1) * cohort_size
        _enqueue_cohort(queues, first_id, cohort_size)
        for requests in resident:
            for request in requests:
                request.state = LlmRequestState.GENERATION_TO_COMPLETE

        replacements = _fetch_all_ranks(executors, queues, resident)
        for executor, queue, manager, retiring, incoming in zip(
            executors, queues, managers, resident, replacements, strict=True
        ):
            assert executor.observed_live_counts[-1] == cohort_size
            assert len(incoming) == (0 if disable_overlap else batch_size)
            assert len(queue) == (cohort_size if disable_overlap else 0)
            assert len(manager.slot_manager.free_slots) >= len(incoming), (
                "admitted replacements must fit while retiring requests still own their slots"
            )
            _seat(manager, incoming)
            slots = [request.py_seq_slot for request in retiring + incoming]
            assert len(set(slots)) == len(slots)
            assert all(0 <= slot < capacity for slot in slots)
            for request in retiring:
                manager.free_resources(request)

        if disable_overlap:
            replacements = _fetch_all_ranks(executors, queues, [[] for _ in executors])
            for manager, incoming in zip(managers, replacements, strict=True):
                _seat(manager, incoming)
        admitted_ids = [request.request_id for requests in replacements for request in requests]
        assert sorted(admitted_ids) == list(range(first_id, first_id + cohort_size))
        assert all(len(requests) == batch_size for requests in replacements)
        assert all(len(queue) == 0 for queue in queues)
        resident = replacements

    for manager, requests in zip(managers, resident, strict=True):
        for request in requests:
            manager.free_resources(request)
        assert len(manager.slot_manager.free_slots) == capacity


def _generation_only_item(
    request_id: int, child_req_ids: list[int] | None = None
) -> RequestQueueItem:
    request = SimpleNamespace(
        request_type=RequestType.REQUEST_TYPE_GENERATION_ONLY,
        num_input_tokens=2,
        py_scheduling_params=None,
        priority=DEFAULT_REQUEST_PRIORITY,
    )
    return RequestQueueItem(request_id, request, child_req_ids=child_req_ids)


def test_receive_ahead_cancellation_updates_shared_queue_load() -> None:
    queue = FCFSWaitingQueue()
    queue.add_requests([_generation_only_item(i) for i in (101, 102, 103)])
    run = _GenerationOnlyRun(queue)
    run.remove_by_ids({102, 104})
    assert [item.id for item in run] == [101, 103]
    assert queue.queued_load.queued({101, 102, 103}) == {101, 103}
    assert run.pop_request().id == 101
    assert queue.queued_load.queued({101, 102, 103}) == {103}


@pytest.mark.parametrize("blocker", ["context", "child-bearing"])
def test_adp_receive_ahead_admits_only_the_leading_generation_only_run(blocker: str) -> None:
    # Under attention DP the executor gives batch 3 two slots, leaving the padding dummy a seat.
    rank_count, batch_size, slots = 2, 3, 2
    mapping = Mapping(world_size=rank_count, tp_size=rank_count, enable_attention_dp=True)
    headroom = should_enable_overlap_headroom(mapping, False, kv_cache_manager_is_v2=True)
    capacity = compute_max_num_sequences(
        mapping, batch_size, False, enable_overlap_headroom=headroom
    )
    executors = [
        _admission_executor(rank, rank_count, batch_size, headroom) for rank in range(rank_count)
    ]
    queues = [FCFSWaitingQueue() for _ in executors]
    _enqueue_cohort(queues, 1, rank_count * batch_size)
    resident = _fetch_all_ranks(executors, queues, [[] for _ in executors])
    for requests in resident:
        for request in requests:
            request.state = LlmRequestState.GENERATION_IN_PROGRESS
    # Both ranks have a full regular batch.

    for queue in queues:
        queue.add_requests(
            [
                _generation_only_item(101),
                _generation_only_item(102),
                RequestQueueItem(104, Request(input_token_ids=[1, 2], max_tokens=1))
                if blocker == "context"
                else _generation_only_item(104, child_req_ids=[1104]),
                _generation_only_item(105),
            ]
        )
    for executor in executors:
        executor.disagg_gen_prefetch_requests = slots
    with patch(
        "tensorrt_llm._torch.pyexecutor.py_executor.merge_requests",
        side_effect=lambda requests, **_: [
            SimpleNamespace(id=item.id, is_child=False) for item in requests
        ],
    ):
        incoming = _fetch_all_ranks(executors, queues, resident)

    # The prefetch slots can hold the whole queue. Stop at the first ineligible request.
    assert sorted(item.id for items in incoming for item in items) == [101, 102]
    assert all([item.id for item in queue] == [104, 105] for queue in queues)
    for active, items in zip(resident, incoming, strict=True):
        assert len(active) + len(items) <= min(batch_size + slots, capacity)


@pytest.mark.parametrize("kv_balanced", [False, True])
def test_prefetch_routes_only_the_leading_generation_run(kv_balanced: bool) -> None:
    executor = _admission_executor(0, 2, 2, True)
    executor.adp_router = DefaultADPRouter(
        executor.dist, has_seq_slot_headroom=True, kv_balanced_admission=kv_balanced
    )
    executor.disagg_gen_prefetch_requests = 1
    states = [RankState(rank=i, num_active_requests=2) for i in range(2)]
    queue = FCFSWaitingQueue()
    queue.add_requests(
        [
            _generation_only_item(1),
            RequestQueueItem(2, Request(input_token_ids=[1], max_tokens=1)),
            _generation_only_item(3),
        ]
    )
    admitted, routing = executor._pop_from_waiting_queue(queue, 4, states)
    assert [item.id for item in admitted] == [1]
    assert set(routing.placement) == ({1} if kv_balanced else set())
    assert [item.id for item in queue] == [2, 3]


@pytest.mark.parametrize("loads", [(5, 1), (4, 2)])
def test_prefetch_preserves_regular_capacity_on_other_ranks(loads: tuple[int, int]) -> None:
    executor = _admission_executor(0, 2, 3, True)
    executor.disagg_gen_prefetch_requests = 2
    states = [RankState(rank=i, num_active_requests=n) for i, n in enumerate(loads)]
    queue = FCFSWaitingQueue()
    item = _generation_only_item(7, [8] if loads[1] == 1 else None)
    item.request.py_scheduling_params = SimpleNamespace(
        attention_dp_rank=1, attention_dp_relax=False
    )
    queue.add_requests([item, RequestQueueItem(9, Request(input_token_ids=[1], max_tokens=1))])
    admitted, routing = executor._pop_from_waiting_queue(queue, sum(loads), states)
    assert [req.id for req in admitted] == [7]
    assert routing.rank_cap == 3
    assert queue.peek_request().id == 9


@pytest.mark.parametrize("router", [DefaultADPRouter, WorkAwareADPRouter])
def test_prefetch_fills_regular_seats_before_raising_the_rank_cap(
    router: type[DefaultADPRouter] | type[WorkAwareADPRouter],
) -> None:
    executor = _admission_executor(0, 4, 4, True)
    executor.adp_router = router(executor.dist, has_seq_slot_headroom=True)
    executor.disagg_gen_prefetch_requests = 3
    states = [
        RankState(
            rank=i,
            num_active_requests=4 if i < 3 else 2,
            num_active_tokens=4000 if i < 3 else 60000,
        )
        for i in range(4)
    ]
    queue = FCFSWaitingQueue()
    queue.add_requests([_generation_only_item(i) for i in range(3)])
    admitted, routing = executor._pop_from_waiting_queue(queue, 14, states)
    assert routing.rank_cap == 4
    placed, _ = executor.adp_router.route_requests(
        routing.rank_states, admitted, routing.rank_cap, placement=routing.placement
    )
    assert [item.id for item in placed[3]] == [0, 1]
    assert [item.id for item in queue] == [2]


def test_prefetch_charges_retiring_slots_on_the_owning_rank() -> None:
    executor = _admission_executor(0, 2, 3, True)
    executor.disagg_gen_prefetch_requests = 2
    states = [
        RankState(rank=0, num_active_requests=3),
        RankState(rank=1, num_active_requests=3, num_retiring_requests=1),
    ]
    queue = FCFSWaitingQueue()
    queue.add_requests([_generation_only_item(i) for i in range(5)])
    admitted, routing = executor._pop_from_waiting_queue(queue, 6, states)
    placed, _ = executor.adp_router.route_requests(
        routing.rank_states, admitted, routing.rank_cap, placement=routing.placement
    )
    assert [len(placed[rank]) for rank in range(2)] == [2, 1]
    assert [item.id for item in queue] == [3, 4]
