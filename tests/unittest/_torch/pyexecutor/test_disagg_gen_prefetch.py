# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Disaggregated generation KV prefetch (TRTLLM_DISAGG_GEN_PREFETCH_REQUESTS): leases and admission.
The forward batch is covered in kv_cache/test_kv_cache_v2_scheduler_opt_ins.py."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor.disagg_gen_prefetch import (
    DISABLE_ENV,
    DISAGG_GEN_PREFETCH_REQUESTS_ENV,
    PRIORITIZE_FIRST_TOKEN_ENV,
    disagg_gen_prefetch_leases,
    set_model_default,
)
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    _compute_index_mapper_capacity,
)
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import DefaultADPRouter
from tensorrt_llm._torch.pyexecutor.scheduler.rank_state import RankState
from tensorrt_llm._torch.pyexecutor.scheduler.waiting_queue import FCFSWaitingQueue
from tensorrt_llm.bindings.executor import RequestType
from tensorrt_llm.executor.request import DEFAULT_REQUEST_PRIORITY
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

GEN = RequestType.REQUEST_TYPE_GENERATION_ONLY


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (PRIORITIZE_FIRST_TOKEN_ENV, DISAGG_GEN_PREFETCH_REQUESTS_ENV, DISABLE_ENV):
        monkeypatch.delenv(name, raising=False)
    yield
    set_model_default(0)


def test_lease_pool_covers_the_seat_pool(monkeypatch):
    """IndexMapper leases (2 * mbs + N in disagg) cover the widened seat pool (mbs + N)."""
    mbs = 2
    monkeypatch.setenv(DISAGG_GEN_PREFETCH_REQUESTS_ENV, "1")
    tp2 = Mapping(world_size=2, tp_size=2, rank=0)
    prefetch = disagg_gen_prefetch_leases(is_disagg=True, mapping=tp2)
    seats = mbs + prefetch
    leases, capacity = _compute_index_mapper_capacity(
        mbs,
        tp2,
        is_disagg=True,
        disable_overlap_scheduler=False,
        num_reserved_index_slots=0,
        has_guard_page=False,
        prefetch_headroom=prefetch,
    )
    assert leases == capacity == 2 * mbs + 1
    assert leases >= seats + mbs  # the seated requests plus as many still receiving


def _executor(max_num_active_requests, prefetch):
    ex = object.__new__(PyExecutor)
    ex.enable_attention_dp = False
    ex.max_num_active_requests = max_num_active_requests
    ex.disagg_gen_prefetch_requests = prefetch
    ex.is_benchmark_disagg = False
    ex._benchmark_fill_phase_active = False
    ex.active_requests = []
    ex.dist = Mock()
    ex.dist.tp_size = 4
    return ex


def _item(rid, request_type):
    request = SimpleNamespace(
        request_type=request_type, priority=DEFAULT_REQUEST_PRIORITY, input_token_ids=[1]
    )
    return RequestQueueItem(rid, request)


def _pop(ex, items, num_active):
    queue = FCFSWaitingQueue()
    queue.add_requests(items)
    popped, placement = ex._pop_from_waiting_queue(queue, num_active)
    assert placement == {}
    return [i.id for i in popped], [i.id for i in queue]


def test_prefetch_admits_one_more_generation_request():
    mbs = 2
    ex = _executor(mbs, prefetch=1)
    # A full batch decoding: the next request is admitted to receive its KV.
    assert _pop(ex, [_item(1, GEN), _item(2, GEN)], mbs) == ([1], [2])
    # Idle: mbs regular slots and one prefetch slot.
    items = [_item(i, GEN) for i in range(1, mbs + 3)]
    assert _pop(ex, items, 0) == (list(range(1, mbs + 2)), [mbs + 2])
    # Full including the prefetch slot.
    assert _pop(ex, [_item(1, GEN)], mbs + 1) == ([], [1])


@pytest.mark.parametrize("explicit", [False, True])
def test_attention_dp_prefetches_only_when_requested_explicitly(monkeypatch, explicit):
    set_model_default(1)
    if explicit:
        monkeypatch.setenv(DISAGG_GEN_PREFETCH_REQUESTS_ENV, "1")
    adp = Mapping(world_size=2, tp_size=2, rank=0, enable_attention_dp=True)
    assert disagg_gen_prefetch_leases(is_disagg=True, mapping=adp) == int(explicit)


@pytest.mark.parametrize(
    ("head", "extra"),
    [((GEN, GEN), 1), ((GEN, None), 0), ((GEN, GEN, GEN, GEN, None), 0)],
)
def test_attention_dp_ranks_widen_their_cap_for_a_generation_only_head(head, extra):
    """Each rank takes one more request only while the whole queue is generation-only.

    The router can skip requests it cannot place and take later ones, so a
    request past the first pop's window counts too.
    """
    ex = _executor(1, prefetch=1)
    ex.enable_attention_dp, ex.is_warmup = True, False
    ex.dist.tp_size = 2
    ex.adp_router = Mock()
    ex.adp_router.pop_requests.return_value = ([], {})
    queue = FCFSWaitingQueue()
    queue.add_requests([_item(i, kind) for i, kind in enumerate(head)])
    ex._pop_from_waiting_queue(queue, 0, all_rank_states=[])
    args = ex.adp_router.pop_requests.call_args.args
    assert args[2:] == (2 + 2 * extra, 1 + extra)
    assert ex._adp_prefetch_extra == extra


def test_attention_dp_routes_the_prefetch_requests_with_the_widened_cap():
    """Two full ranks of capacity one, one prefetch slot each: the default router admits and
    places one more generation-only request on each rank."""
    ex = _executor(1, prefetch=1)
    ex.enable_attention_dp, ex.is_warmup = True, False
    ex.dist.tp_size = 2
    ex.adp_router = DefaultADPRouter(ex.dist)
    states = [RankState(rank=rank, num_active_requests=1, num_active_tokens=1) for rank in (0, 1)]
    queue = FCFSWaitingQueue()
    queue.add_requests([_item(1, GEN), _item(2, GEN)])
    popped, placement = ex._pop_from_waiting_queue(queue, 2, all_rank_states=states)
    routed, expected = ex._route_adp_requests(states, popped, placement)
    assert sorted(len(items) for items in routed.values()) == [1, 1] and expected == 2
    assert sorted(item.id for items in routed.values() for item in items) == [1, 2]
    assert len(queue) == 0
