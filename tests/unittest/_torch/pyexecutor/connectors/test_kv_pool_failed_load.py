# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A KV-pool prefix load that fails is a prefix miss: the request recomputes, the server keeps running.

The transfer error is injected where the pool's NIXL mover raises it (``TransferFailed`` after
``NIXL_ERR_BACKEND``), and travels through the shipped load thread, connector worker, connector
manager, connector scheduler and executor.
"""

import collections
import itertools
import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from kv_pool.master.mirror import ON_GPU
from kv_pool.mover.nixl import TransferFailed
from tensorrt_llm._torch.pyexecutor import kv_pool_adapter
from tensorrt_llm._torch.pyexecutor.connectors import kv_pool as kv_pool_connector
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import KvCacheConnectorManager
from tensorrt_llm._torch.pyexecutor.connectors.kv_pool import (
    KvPoolConnectorScheduler,
    KvPoolConnectorWorker,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_pool_adapter import Grant, KvPoolAdapter
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm.bindings import LlmRequestState

pytestmark = pytest.mark.cpu_only

CONNECTOR_MODULE = "tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector"
NIXL_BACKEND_ERROR = (
    "kvpool-node-a-804340: read of 570 ranges with kvpool-node-b-772566 failed: "
    "RuntimeError('postXferReq: NIXL_ERR_BACKEND')"
)
TOKENS_PER_BLOCK = 4


class _FailingMover:
    """The pool's NIXL mover as it behaves when UCX cannot map the peer's memory."""

    def __init__(self) -> None:
        self.calls = 0

    def move(self, op, local, lslots, remote, rslots):
        self.calls += 1
        raise TransferFailed(NIXL_BACKEND_ERROR)


def _adapter(mover) -> KvPoolAdapter:
    """The state the load path of a context rank's adapter touches, without a master or GPU."""
    pool = object.__new__(KvPoolAdapter)
    pool._lock = threading.Lock()
    pool._load_q = queue.PriorityQueue()
    pool._load_seq = itertools.count()
    pool._loads_waiting = 0
    pool._load_pending = set()
    pool._load_done = {}
    pool._load_announced = set()
    pool._load_failed = set()
    pool._refused = collections.OrderedDict()
    pool._recomputed_total = 0
    pool._stats = kv_pool_adapter._Stats()
    pool._device = 0
    pool.check = False
    pool.gpu = SimpleNamespace(kind="gpu")
    pool.mover = mover
    pool.link = SimpleNamespace(rank=0, read_done=MagicMock())
    pool._peer = lambda rank, kind: SimpleNamespace(owner=rank, kind=kind)
    # Lookup, for the scheduler's offer: every request's prompt has four pool blocks.
    pool.manager = SimpleNamespace(_reuse_token_source=lambda request: list(range(16)))
    pool.chain = lambda request, tokens: [101, 102, 103, 104]
    pool.announce_chain = MagicMock()
    pool.acquire = MagicMock(
        side_effect=lambda keys: Grant(
            9,
            len(keys),
            np.ones(len(keys), np.int64),
            np.full(len(keys), ON_GPU),
            np.arange(len(keys), dtype=np.int64),
            time.monotonic() + 60.0,
        )
    )
    return pool


class _Ready:
    def synchronize(self) -> None:
        pass


def _run_load(pool: KvPoolAdapter, request_id: int) -> None:
    """Hand one granted load to a load thread and let it end."""
    grant = Grant(
        7,
        2,
        np.array([1, 1]),
        np.array([ON_GPU, ON_GPU]),
        np.array([3, 4]),
        time.monotonic() + 60.0,
    )
    pool.start_load(request_id, grant, np.array([10, 11], np.int64), ready=_Ready())
    with patch.object(kv_pool_adapter.torch.cuda, "set_device"):
        thread = threading.Thread(target=pool._drain_loads)
        thread.start()
        deadline = time.monotonic() + 10.0
        while request_id not in pool._load_done and time.monotonic() < deadline:
            time.sleep(0.001)
        pool._load_q.put((kv_pool_adapter._STOP, next(pool._load_seq), None))
        thread.join(timeout=10.0)
    assert not thread.is_alive()
    # The lease ends even though the read failed: the master can hand the blocks out again.
    pool.link.read_done.assert_called_once_with(7)


def _llm_args() -> SimpleNamespace:
    return SimpleNamespace(
        enable_attention_dp=True,
        tensor_parallel_size=1,
        kv_cache_config=SimpleNamespace(tokens_per_block=TOKENS_PER_BLOCK),
    )


def _connector():
    args = _llm_args()
    with patch(f"{CONNECTOR_MODULE}.mpi_rank", return_value=0):
        return KvCacheConnectorManager(
            KvPoolConnectorWorker(args), KvPoolConnectorScheduler(args), enable_attention_dp=True
        )


def _context_request(request_id: int = 5) -> SimpleNamespace:
    request = SimpleNamespace(
        request_id=request_id,
        py_request_id=request_id,
        prompt_len=16,
        is_child=False,
        parent_request_id=None,
        is_dummy_request=False,
        is_dummy=False,
        is_finished=False,
        state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
        py_num_connector_matched_tokens=8,
        py_connector_prefix_start=0,
        py_connector_prefix_end=8,
        py_connector_load_async=True,
        py_connector_delivered=False,
    )

    def reset_for_recompute(_max_input_len):
        request.state = LlmRequestState.CONTEXT_INIT

    request.reset_for_recompute = MagicMock(side_effect=reset_for_recompute)
    return request


def test_injected_nixl_backend_error_marks_the_load_failed_not_fatal() -> None:
    pool = _adapter(_FailingMover())
    _run_load(pool, 5)

    worker = KvPoolConnectorWorker(_llm_args())
    with patch.object(kv_pool_connector, "local_adapter", return_value=pool):
        # Reported finished like any load that ended, without raising...
        assert worker.get_finished([], [5]) == ([], [5])
        # ...and separately as failed, once.
        assert worker.get_failed_loads() == [5]
        assert worker.get_failed_loads() == []
    assert pool.mover.calls == 1
    assert pool._stats.load_failed == 1


def test_a_refused_request_is_offered_no_load_until_forgotten() -> None:
    pool = _adapter(_FailingMover())
    scheduler = KvPoolConnectorScheduler(_llm_args())
    failed, other = _context_request(5), _context_request(6)
    with patch.object(kv_pool_connector, "local_adapter", return_value=pool):
        scheduler.load_failed(failed)
        assert scheduler.get_num_new_matched_tokens(failed, 0) == (0, False)
        # Releasing the allocation for the recompute ends the allocation, not the refusal.
        assert scheduler.request_finished(failed, []) is False
        scheduler.request_reset(failed)
        assert scheduler.get_num_new_matched_tokens(failed, 0) == (0, False)
        pool.acquire.assert_not_called()
        # Other requests keep using the pool.
        assert scheduler.get_num_new_matched_tokens(other, 0) == (3 * TOKENS_PER_BLOCK, True)
        scheduler.forget_request(5)
        assert scheduler.get_num_new_matched_tokens(failed, 0) == (3 * TOKENS_PER_BLOCK, True)
    assert pool._stats.load_recomputed == 1
    assert pool._recomputed_total == 1


def test_refusals_are_bounded() -> None:
    pool = _adapter(_FailingMover())
    with patch.object(kv_pool_adapter, "_REFUSED_MAX", 3):
        for request_id in range(5):
            pool.refuse_loads(request_id)
    assert list(pool._refused) == [2, 3, 4]
    assert pool._recomputed_total == 5


def test_manager_hands_the_failed_request_to_the_executor(monkeypatch) -> None:
    monkeypatch.setattr(
        f"{CONNECTOR_MODULE}.mpi_allgather", MagicMock(side_effect=AssertionError("ADP allgather"))
    )
    pool = _adapter(_FailingMover())
    manager = _connector()
    request = _context_request(5)
    manager.new_async_requests.loading[5] = request
    _run_load(pool, 5)

    with patch.object(kv_pool_connector, "local_adapter", return_value=pool):
        assert manager.get_finished() == []
        assert not manager.has_pending_load(request)
        assert manager.has_pending_loads()
        # Not resumed as loaded: its pages hold no valid KV.
        assert request.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        assert manager.should_add_sequence(request)
        assert manager.take_failed_loads() == [request]
        assert manager.take_failed_loads() == []
        assert not manager.has_pending_loads()
        assert pool.loads_refused(5)


def test_a_cancelled_request_whose_load_failed_still_just_terminates(monkeypatch) -> None:
    monkeypatch.setattr(
        f"{CONNECTOR_MODULE}.mpi_allgather", MagicMock(side_effect=AssertionError("ADP allgather"))
    )
    pool = _adapter(_FailingMover())
    manager = _connector()
    request = _context_request(5)
    manager.new_async_requests.loading[5] = request
    assert manager.defer_load_termination(request)
    _run_load(pool, 5)

    with patch.object(kv_pool_connector, "local_adapter", return_value=pool):
        assert manager.get_finished() == []
        assert manager.take_failed_loads() == []
        assert manager.take_finished_load_terminations() == [request]
        assert not pool.loads_refused(5)


def test_tensor_parallel_failure_stays_fatal(monkeypatch) -> None:
    """Recomputing would need every shard to agree, and there is no such vote."""
    pool = _adapter(_FailingMover())
    args = _llm_args()
    with patch(f"{CONNECTOR_MODULE}.mpi_rank", return_value=0):
        manager = KvCacheConnectorManager(
            KvPoolConnectorWorker(args), KvPoolConnectorScheduler(args), enable_attention_dp=True
        )
    manager.enable_attention_dp = False
    monkeypatch.setattr(f"{CONNECTOR_MODULE}.mpi_world_size", lambda: 2)
    manager.new_async_requests.loading[5] = _context_request(5)
    _run_load(pool, 5)
    with patch.object(kv_pool_connector, "local_adapter", return_value=pool):
        with pytest.raises(RuntimeError, match=r"failed to load the prefix for requests \[5\]"):
            manager.get_finished()


class _V2Bookkeeping:
    """The parts of `KVCacheManagerV2` a recompute goes through, borrowing its shipped preemption methods."""

    preempt_request = KVCacheManagerV2.preempt_request
    try_complete_preemption = KVCacheManagerV2.try_complete_preemption
    is_preemption_pending = KVCacheManagerV2.is_preemption_pending
    has_pending_preemption = KVCacheManagerV2.has_pending_preemption
    _release_preempted = KVCacheManagerV2._release_preempted

    def __init__(self, connector_manager) -> None:
        self.kv_connector_manager = connector_manager
        self.is_draft = False
        self._pending_preemption = {}
        self.released = []

    def get_page_indices_by_layer_group(self, req):
        return [[10, 11, 12, 13]]

    def get_cache_indices(self, req):
        return [10, 11, 12, 13]

    def free_resources(self, req):
        self.released.append(req.py_request_id)


def _executor(manager) -> PyExecutor:
    executor = object.__new__(PyExecutor)
    executor.enable_attention_dp = True
    executor._is_kv_manager_v2 = True
    executor._kv_connector_failed = False
    executor.kv_connector_manager = manager
    executor.kv_cache_manager = _V2Bookkeeping(manager)
    executor.active_requests = []
    executor.canceled_req_ids = []
    executor._free_request_resources = MagicMock()
    executor._release_transfer = MagicMock()
    return executor


def test_executor_recomputes_a_failed_load_and_keeps_serving(monkeypatch) -> None:
    """Before this fix one failed prefix load ended the whole context server (seen in a DEP32 run)."""
    monkeypatch.setattr(
        f"{CONNECTOR_MODULE}.mpi_allgather", MagicMock(side_effect=AssertionError("ADP allgather"))
    )
    pool = _adapter(_FailingMover())
    manager = _connector()
    executor = _executor(manager)
    request = _context_request(5)
    executor.active_requests = [request]
    executor._kv_connector_recomputed_ids = set()
    manager.new_async_requests.loading[5] = request
    _run_load(pool, 5)

    with patch.object(kv_pool_connector, "local_adapter", return_value=pool):
        # Unsynchronised, as inside the attention-DP batch-start loop: an error would raise here.
        assert executor._kv_connector_terminate_requests(synchronize=False) is False
        assert not executor._kv_connector_failed
        # Released the way a preemption victim is, then reset to prefill from scratch.
        assert executor.kv_cache_manager.released == [5]
        executor._free_request_resources.assert_called_once_with(request)
        request.reset_for_recompute.assert_called_once()
        assert request.state == LlmRequestState.CONTEXT_INIT
        assert request.py_num_connector_matched_tokens == 0
        assert executor.active_requests == [request]
        assert executor._kv_connector_load_fallbacks == 1
        assert executor._kv_connector_recomputed_ids == {5}
        executor._release_transfer.assert_not_called()
        # On readmission the pool offers it nothing: it computes its prefix itself.
        assert manager.scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        pool.acquire.assert_not_called()
