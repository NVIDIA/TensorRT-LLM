# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Disaggregated generation KV prefetch (TRTLLM_DISAGG_GEN_PREFETCH_REQUESTS): leases and admission.
The forward batch is covered in kv_cache/test_kv_cache_v2_scheduler_opt_ins.py."""

from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import pytest

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.step_hooks import STEP_HOOKS
from tensorrt_llm._torch.pyexecutor.disagg_gen_prefetch import (
    DISABLE_ENV,
    DISAGG_GEN_PREFETCH_REQUESTS_ENV,
    PRIORITIZE_FIRST_TOKEN_ENV,
    disagg_gen_prefetch_leases,
    resolve_disagg_gen_prefetch_requests,
    set_model_default,
)
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheManagerV2,
    _compute_index_mapper_capacity,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm._torch.pyexecutor.scheduler.waiting_queue import FCFSWaitingQueue
from tensorrt_llm.bindings.executor import RequestType
from tensorrt_llm.executor.request import DEFAULT_REQUEST_PRIORITY
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, SchedulerConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

GEN = RequestType.REQUEST_TYPE_GENERATION_ONLY


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (
        PRIORITIZE_FIRST_TOKEN_ENV,
        DISAGG_GEN_PREFETCH_REQUESTS_ENV,
        DISABLE_ENV,
        "TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP",
    ):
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
    assert placement is None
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


def test_overlap_prefetch_never_widens_pools(monkeypatch: pytest.MonkeyPatch) -> None:
    mapping = Mapping(world_size=8, tp_size=8, moe_ep_size=2)
    engine = SimpleNamespace(
        mapping=mapping,
        batch_size=4,
        max_beam_width=1,
        model=SimpleNamespace(
            runtime_hooks=STEP_HOOKS,
            model_config=SimpleNamespace(pretrained_config=SimpleNamespace(architectures=[])),
        ),
        llm_args=SimpleNamespace(
            disable_overlap_scheduler=False,
            kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True),
            scheduler_config=SchedulerConfig(),
            cache_transceiver_config=SimpleNamespace(backend="NIXL"),
        ),
    )
    monkeypatch.setenv(DISAGG_GEN_PREFETCH_REQUESTS_ENV, "8")
    with patch(
        "tensorrt_llm._torch.pyexecutor.model_engine.declares_recurrent_state", return_value=False
    ):
        ModelEngine._init_seq_slots(engine)
    assert engine.disagg_gen_prefetch_requests == 0
    assert engine.max_num_seq_slots == 8
    assert disagg_gen_prefetch_leases(is_disagg=True, mapping=mapping) == 0

    # The next model uses the original dedicated prefetch slots.
    monkeypatch.delenv(DISAGG_GEN_PREFETCH_REQUESTS_ENV)
    set_model_default(1)
    assert disagg_gen_prefetch_leases(is_disagg=True, mapping=mapping) == 1
    assert (
        resolve_disagg_gen_prefetch_requests(is_disagg=True, enable_attention_dp=True, has_pp=False)
        == 0
    )


def _overlap_executor() -> PyExecutor:
    set_model_default(STEP_HOOKS.disagg_gen_prefetch_requests, use_overlap_headroom=True)
    ex = _executor(4, 0)
    ex.llm_args = None
    ex.dist.rank = 0
    ex.dist.tp_size = 8
    ex.kv_cache_manager = Mock(has_cache_tier_below_gpu=False)
    ex.max_beam_width = 1
    ex.scheduler = Mock(spec=KVCacheV2Scheduler)
    ex.scheduler.prioritizes_first_token_gen = False
    ex.dist.pp_size = ex.dist.cp_size = 1
    ex._gen_preemption = None
    ex.model_engine = Mock(
        enable_overlap_headroom=True, mapping=Mapping(world_size=8, tp_size=8, moe_ep_size=2)
    )
    ex.kv_cache_transceiver = Mock(consumes_transfer_buffer=False)
    ex._is_kv_manager_v2 = True
    return ex


@pytest.mark.parametrize(
    "batch,tp,ep,adp,override,expected",
    [
        (4, 8, 2, False, None, 4),
        (1, 8, 2, False, None, 0),
        (5, 8, 2, False, None, 0),
        (4, 8, 1, False, None, 0),
        (4, 4, 2, False, None, 0),
        (4, 8, 2, True, None, 0),
        (4, 8, 2, False, "0", 0),
        (4, 8, 2, False, "1", 1),
        (5, 8, 2, False, "4", 4),
        (4, 8, 8, True, "4", 3),
        (32, 32, 32, True, " ", 0),
        (32, 32, 32, True, "8", 4),
        (1, 8, 8, True, "4", 0),
    ],
)
def test_overlap_prefetch_default_and_override(
    batch: int,
    tp: int,
    ep: int,
    adp: bool,
    override: str | None,
    expected: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if override is not None:
        monkeypatch.setenv(DISAGG_GEN_PREFETCH_REQUESTS_ENV, override)
    ex = _overlap_executor()
    ex.max_num_active_requests = batch
    ex.dist.tp_size = tp
    ex.enable_attention_dp = adp
    ex.model_engine.mapping = Mapping(
        world_size=tp, tp_size=tp, moe_ep_size=ep, enable_attention_dp=adp
    )
    policy = STEP_HOOKS.disagg_gen_overlap_prefetch
    assert policy is not None
    ex._configure_overlap_prefetch(policy)
    assert ex.disagg_gen_prefetch_requests == expected
    assert ex._prefetch_in_headroom == bool(expected)
    assert ex._get_request_admission_capacity() == (batch * tp if adp else batch + expected)
    if expected:
        cast(Mock, ex.scheduler).set_prefetch_batch_size.assert_called_once_with(batch)
    else:
        cast(Mock, ex.scheduler).set_prefetch_batch_size.assert_not_called()


@pytest.mark.parametrize(
    "gate",
    [
        "scheduler",
        "first",
        "benchmark",
        "beam",
        "cp",
        "preemption",
        "headroom",
        "buffer",
        "sync",
        "tier",
        "kill",
    ],
)
def test_overlap_prefetch_gates(gate: str, monkeypatch: pytest.MonkeyPatch) -> None:
    ex = _overlap_executor()
    if gate == "scheduler":
        ex.scheduler = Mock()
    elif gate == "first":
        cast(Mock, ex.scheduler).prioritizes_first_token_gen = True
    elif gate == "benchmark":
        ex.is_benchmark_disagg = True
    elif gate == "beam":
        ex.max_beam_width = 2
    elif gate == "cp":
        ex.dist.cp_size = 2
    elif gate == "preemption":
        ex._gen_preemption = Mock()
    elif gate == "headroom":
        ex.model_engine.enable_overlap_headroom = False
    elif gate == "buffer":
        ex.kv_cache_transceiver.consumes_transfer_buffer = True
    elif gate == "tier":
        ex.kv_cache_manager.has_cache_tier_below_gpu = True
    elif gate == "sync":
        monkeypatch.setenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", "1")
    else:
        monkeypatch.setenv(DISABLE_ENV, "1")
    policy = STEP_HOOKS.disagg_gen_overlap_prefetch
    assert policy is not None
    ex._configure_overlap_prefetch(policy)
    assert ex._get_request_admission_capacity() == 4
    cast(Mock, ex.scheduler).set_prefetch_batch_size.assert_not_called()


@pytest.mark.parametrize("beam,expected", [(1, 4), (2, 0)])
def test_explicit_prefetch_reduction_warns(
    beam: int, expected: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex = _overlap_executor()
    ex.max_beam_width = beam
    monkeypatch.setenv(DISAGG_GEN_PREFETCH_REQUESTS_ENV, "8")
    policy = STEP_HOOKS.disagg_gen_overlap_prefetch
    assert policy is not None
    with patch("tensorrt_llm._torch.pyexecutor.disagg_gen_prefetch.logger.warning_once") as warn:
        ex._configure_overlap_prefetch(policy)
    assert ex.disagg_gen_prefetch_requests == expected
    assert f"=8 reduced to {expected}" in warn.call_args.args[0]


def test_overlap_charges_retiring_requests_once() -> None:
    ex = _overlap_executor()
    policy = STEP_HOOKS.disagg_gen_overlap_prefetch
    assert policy is not None
    ex._configure_overlap_prefetch(policy)
    ex.active_requests = [Mock() for _ in range(5)]
    assert _pop(ex, [_item(i, GEN) for i in range(5)], 4) == ([0, 1, 2], [3, 4])
    blocker = _item(2, GEN)
    blocker.child_req_ids = [12]
    assert _pop(ex, [_item(1, GEN), blocker, _item(3, GEN)], 4) == ([1], [2, 3])


def test_full_batch_poll_requires_resident_decodes_and_no_early_finish() -> None:
    ex = _overlap_executor()
    policy = STEP_HOOKS.disagg_gen_overlap_prefetch
    assert policy is not None
    ex._configure_overlap_prefetch(policy)
    ex.kv_cache_manager = Mock()
    ex.kv_cache_manager.is_request_active.return_value = True
    ex.active_requests = [
        SimpleNamespace(
            state_value=LlmRequestState.GENERATION_IN_PROGRESS.value,
            py_request_id=i,
            is_disagg_generation_transmission_in_progress=False,
        )
        for i in range(4)
    ]
    assert ex._gen_transfer_batch_full()
    ex.active_requests.append(SimpleNamespace(is_disagg_generation_transmission_in_progress=True))
    assert not ex._gen_transfer_batch_full()
    ex.active_requests.pop()
    ex.kv_cache_manager.is_request_active.return_value = False
    assert not ex._gen_transfer_batch_full()


def test_prefetch_counts_shared_gpu_pool_slots() -> None:
    manager = object.__new__(KVCacheManagerV2)
    manager.impl = Mock()
    manager.impl.get_life_cycle_pool_group_indices.return_value = [0, 0, 1]
    manager.impl.get_storage_statistics.side_effect = [
        [Mock(available=5), Mock(available=3)],
        [Mock(available=7), Mock(available=1)],
    ]
    assert manager.num_free_gpu_blocks() == 2
    assert manager.num_free_gpu_blocks() == 1
    manager.impl.get_life_cycle_pool_group_indices.assert_called_once()


def test_gpu_only_prefetch_protects_multi_block_growth_and_speculative_lead() -> None:
    manager = Mock(has_cache_tier_below_gpu=False, _reserves_completion=False, tokens_per_block=4)
    manager.kv_cache_map = {0: SimpleNamespace(num_blocks=1), 1: SimpleNamespace(num_blocks=3)}
    manager._completion_end.side_effect = lambda req: req.end
    manager._completion_lead.return_value = 1
    requests = [SimpleNamespace(py_request_id=0, end=8), SimpleNamespace(py_request_id=1, end=11)]
    assert not KVCacheManagerV2.prefetch_growth_fits(manager, requests, 1)
    assert KVCacheManagerV2.prefetch_growth_fits(manager, requests, 2)
    requests[1].end += 1
    assert not KVCacheManagerV2.prefetch_growth_fits(manager, requests, 2)
    manager.has_cache_tier_below_gpu = True
    assert KVCacheManagerV2.prefetch_growth_fits(manager, requests, 1)
