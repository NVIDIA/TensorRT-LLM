# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
import itertools
import weakref
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from functools import partial
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import DEFAULT, MagicMock, patch

import numpy as np
import pytest
from pydantic import ValidationError
from test_common.interface_checks import mock_target
from utils.kv_connector import ConnectorAdapterMock as ADPAdapterMock
from utils.kv_connector import connector_mpi
from utils.kv_connector import connector_request as _request

from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    AsyncRequests,
    KvCacheConnectorManager,
    KvCacheConnectorScheduler,
    KvCacheConnectorSchedulerOutputManager,
    KvCacheConnectorWorker,
    SchedulerOutput,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache_load import KvLoadTracker
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.llmapi.llm_args import KvCacheConnectorConfig

pytestmark = pytest.mark.cpu_only
CONNECTOR_MODULE = "tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector"


@pytest.fixture(autouse=True)
def _isolate_failed_executor_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.pyexecutor import py_executor

    monkeypatch.setattr(py_executor, "_failed_kv_connector_executors", {})


def _manager(rank: int = 1) -> KvCacheConnectorManager:
    worker = ADPAdapterMock()
    worker.get_finished.return_value = ([], [])
    scheduler = ADPAdapterMock()
    scheduler.get_num_new_matched_tokens.return_value = (4, True)
    scheduler.request_finished.return_value = True
    with patch(f"{CONNECTOR_MODULE}.mpi_rank", return_value=rank):
        return KvCacheConnectorManager(worker, scheduler, enable_attention_dp=True)


def _failed_load_manager(
    rank: int = 1,
    *,
    adp: bool = True,
    offer: tuple[int, bool] = (4, False),
    stack: ExitStack | None = None,
    world_size: int = 1,
) -> KvCacheConnectorManager:
    """A manager whose worker reports failed loads.

    A non-ADP manager enters its MPI patches into `stack` for the whole test.
    """
    worker = ADPAdapterMock(reports_failed_loads=True)
    worker.get_finished.return_value = ([], [])
    worker.take_failed_load_requests.return_value = set()
    worker.take_failed_async_load_requests.return_value = set()
    scheduler = ADPAdapterMock()
    scheduler.get_num_new_matched_tokens.return_value = offer
    scheduler.request_finished.return_value = True
    if adp:
        with patch(f"{CONNECTOR_MODULE}.mpi_rank", return_value=rank):
            return KvCacheConnectorManager(worker, scheduler, enable_attention_dp=True)
    assert stack is not None, "a tensor-parallel manager needs MPI patches for the whole test"
    stack.enter_context(connector_mpi(world_size=world_size))
    return KvCacheConnectorManager(worker, scheduler)


def _release_transfer_mock() -> MagicMock:
    return MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._release_transfer", bound=True
        )(lambda request: DEFAULT)
    )


def _configure_recovery_controls(executor: "PyExecutor") -> None:
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue

    executor.execution_stream = MagicMock()
    executor._closed = False
    executor._resources_released = False
    executor.worker_started = True
    executor.dist = MagicMock(
        spec_set=Distributed,
        tp_size=1,
        cp_size=1,
        pp_size=1,
        tp_rank=0,
        rank=0,
        cp_rank=0,
        has_cp_helix=False,
        has_pp=False,
        cp_config={},
    )
    executor.dist.tp_cp_allgather_int64.side_effect = partial(
        Distributed.tp_cp_allgather_int64, executor.dist
    )
    executor.enable_attention_dp = True
    executor.enable_early_first_token_response = False
    executor.gather_all_responses = False
    executor.kv_connector_manager = None
    executor._fetch_hint_enabled = False
    executor._packed_sync_enabled = False
    executor._stage_timing = False
    executor.kv_cache_transceiver = None
    executor.model_engine = SimpleNamespace(cuda_graph_runner=None)
    executor.dwdp_manager = None
    executor._is_kv_manager_v2 = False
    executor._kv_load_tracker = KvLoadTracker(None, rank=0, enabled=False)
    executor._kv_cache_capacity = {}
    executor._kv_connector_failed = False
    executor._kv_connector_has_pending = False
    executor.active_requests = []
    executor.hang_detector = MagicMock()
    executor.hang_detector.detected.return_value = False
    executor._profile_manager = MagicMock()
    executor.model_engine = SimpleNamespace(cuda_graph_runner=None)
    executor.draft_model_engine = None
    executor.enable_joint_kv_cache_reuse = False
    executor.sampler = None
    executor.worker_thread = MagicMock()
    executor._shutdown_sleep_wakeup_listeners = MagicMock()
    executor._pending_transfer_responses = []
    executor._pending_response_terminations = []
    executor._enqueue_responses = MagicMock()
    executor._release_unused_connector_reservations = MagicMock()
    executor._maybe_record_hang_diagnostic_phase = MagicMock()
    executor._kv_connector_deadlines = {}
    executor._kv_connector_config = KvCacheConnectorConfig(
        connector_module=CONNECTOR_MODULE,
        connector_scheduler_class="KvCacheConnectorScheduler",
        connector_worker_class="KvCacheConnectorWorker",
    )
    executor.is_shutdown = False
    executor.canceled_req_ids = []
    # Set by PyExecutor.__init__; read by the loops, request fetch and ADP dummy padding.
    executor.previous_batch = None
    executor.track_unique_tokens = True
    executor._adp_dummy_is_gen = True
    executor.executor_request_queue = ExecutorRequestQueue(
        dist=executor.dist,
        max_batch_size=2,
        enable_iter_perf_stats=False,
        batch_wait_timeout_ms=0,
    )


@pytest.fixture
def forbid_connector_collectives() -> Iterator[None]:
    with (
        patch(f"{CONNECTOR_MODULE}.mpi_allgather", side_effect=AssertionError("ADP allgather")),
        patch(f"{CONNECTOR_MODULE}.mpi_broadcast", side_effect=AssertionError("ADP broadcast")),
    ):
        yield


@pytest.mark.parametrize("unsupported", [KvCacheConnectorWorker, KvCacheConnectorScheduler])
def test_adp_requires_explicit_backend_support(unsupported: type) -> None:
    with pytest.raises(NotImplementedError, match="supports_attention_dp=True"):
        KvCacheConnectorManager.validate_attention_dp(ADPAdapterMock, unsupported)


@pytest.mark.parametrize("pp_size,cp_size", [(2, 1), (1, 2)])
def test_adp_rejects_unsupported_topology(pp_size: int, cp_size: int) -> None:
    with pytest.raises(NotImplementedError, match="requires PP=1 and CP=1"):
        KvCacheConnectorManager.validate_attention_dp(
            ADPAdapterMock, ADPAdapterMock, pp_size=pp_size, cp_size=cp_size
        )


@pytest.mark.parametrize("rank", [0, 1])
def test_adp_requires_scheduler_on_every_owner(rank: int) -> None:
    with patch(f"{CONNECTOR_MODULE}.mpi_rank", return_value=rank):
        with pytest.raises(AssertionError, match="every attention-DP owner"):
            KvCacheConnectorManager(ADPAdapterMock(), None, enable_attention_dp=True)


def test_admission_query_is_off_under_attention_dp() -> None:
    """Owners schedule independently, so no owner is asked while it admits a request."""
    with patch(f"{CONNECTOR_MODULE}.mpi_rank", return_value=1):
        manager = KvCacheConnectorManager(
            ADPAdapterMock(),
            ADPAdapterMock(),
            enable_attention_dp=True,
            supports_admission_query=True,
        )
    assert manager.admission_query_capable is False


def test_admission_query_capability_under_tp() -> None:
    with patch(f"{CONNECTOR_MODULE}.mpi_rank", return_value=0):
        capable = KvCacheConnectorManager(
            ADPAdapterMock(), ADPAdapterMock(), supports_admission_query=True
        )
        default = KvCacheConnectorManager(ADPAdapterMock(), ADPAdapterMock())
        # Only an explicit True counts, like the worker's declarations.
        truthy = KvCacheConnectorManager(
            ADPAdapterMock(), ADPAdapterMock(), supports_admission_query=MagicMock()
        )
    assert capable.admission_query_capable is True
    assert default.admission_query_capable is False
    assert truthy.admission_query_capable is False


@pytest.mark.parametrize(
    "shares, capacity_only, expected",
    [(True, False, True), (False, False, False), (True, True, False), (None, False, False)],
    ids=["shared", "not_shared", "capacity_only", "unset"],
)
def test_prefix_sharing_is_read_from_the_worker(shares, capacity_only, expected) -> None:
    """Gates the work-aware attention-DP router; only an explicit True counts."""
    worker = ADPAdapterMock()
    worker.capacity_only = capacity_only
    if shares is not None:
        worker.shares_prefixes_across_ranks = shares
    with patch(f"{CONNECTOR_MODULE}.mpi_rank", return_value=0):
        manager = KvCacheConnectorManager(worker, ADPAdapterMock())
    assert manager.shares_prefixes_across_ranks is expected


@pytest.mark.parametrize("request_counts", [(2, 2), (3, 0), (0, 4)])
def test_disjoint_owner_callbacks_and_metadata(
    forbid_connector_collectives: None, request_counts: tuple[int, int]
) -> None:
    for rank, count in enumerate(request_counts):
        manager = _manager(rank)
        cache = MagicMock(spec=KVCacheManagerV2, tokens_per_block=4)
        cache.get_page_indices_by_layer_group.return_value = [[17 + rank]]
        batch = ScheduledRequests()
        manager.scheduler.get_num_new_matched_tokens.return_value = (4, False)
        for index in range(count):
            request = _request(rank * 100 + index)
            assert manager.get_num_new_matched_tokens(request, 0) == 4
            manager.update_state_after_alloc(request, [17 + rank])
            request.context_current_position = 4
            batch.context_requests_last_chunk.append(request)

        with patch(f"{CONNECTOR_MODULE}.mpi_rank", return_value=rank):
            manager.build_scheduler_output(batch, cache)
        manager.handle_metadata()
        output = manager.scheduler.build_connector_meta.call_args.args[0]
        assert output.attention_dp_rank == rank
        assert [req.request_id for req in output.new_requests] == [
            rank * 100 + index for index in range(count)
        ]
        assert all(req.new_block_ids == [17 + rank] for req in output.new_requests)
        assert all(req.computed_position == 0 for req in output.new_requests)
        manager.worker.bind_connector_meta.assert_called_once_with(
            manager.scheduler.build_connector_meta.return_value
        )
        assert manager.get_finished() == []


def test_owner_completion_does_not_wait_for_idle_peer(forbid_connector_collectives: None) -> None:
    manager = _manager()
    loading, saving = _request(10), _request(20)
    assert manager.get_num_new_matched_tokens(loading, 0) == 4
    manager.update_state_after_alloc(loading, [7, 8])
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [loading]
    manager.take_scheduled_requests_pending_load(batch)
    assert batch.batch_size == 0
    assert loading.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    assert manager.request_finished(saving, [9])
    assert manager.has_pending_transfers(10)
    assert manager.has_pending_transfers(20)

    assert manager.get_finished() == []
    manager.worker.get_finished.assert_called_once_with([20], [10])

    # The worker may report load/save completion on different iterations.
    manager.worker.get_finished.return_value = ([], [10])
    assert manager.get_finished() == []
    assert loading.state == LlmRequestState.CONTEXT_INIT
    assert not manager.should_add_sequence(loading)
    assert not manager.has_pending_transfers(10)
    assert manager.has_pending_transfers(20)
    manager.worker.get_finished.assert_called_with([], [])

    manager.worker.get_finished.return_value = ([20], [])
    assert manager.get_finished() == [saving]
    assert not manager.has_pending_transfers(20)
    assert not manager.local_finished_async_requests.saving
    assert not manager.pending_async_requests.loading


def test_dummy_requests_never_reach_storage(forbid_connector_collectives: None) -> None:
    manager = _manager()
    dummy = _request(999, dummy=True)
    assert manager.get_num_new_matched_tokens(dummy, 0) == 0
    manager.update_state_after_alloc(dummy, [5])
    assert not manager.request_finished(dummy, [5])
    manager.scheduler.get_num_new_matched_tokens.assert_not_called()
    manager.scheduler.update_state_after_alloc.assert_not_called()
    manager.scheduler.request_finished.assert_not_called()
    assert not manager.has_pending_transfers(999)

    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [dummy]
    batch.generation_requests = [dummy]
    cache = MagicMock(spec=KVCacheManagerV2, tokens_per_block=4)
    output_manager = KvCacheConnectorSchedulerOutputManager()
    output = output_manager.build_scheduler_output(batch, AsyncRequests({}, {}), cache)
    assert not output.new_requests and not output.cached_requests
    assert not output_manager.requests
    cache.get_page_indices_by_layer_group.assert_not_called()


@pytest.mark.parametrize(
    "is_dummy_request,is_attention_dp_dummy",
    [(True, False), (False, True)],
    ids=["is_dummy_request", "is_attention_dp_dummy"],
)
def test_tp_manager_skips_dummy_requests(
    is_dummy_request: bool, is_attention_dp_dummy: bool
) -> None:
    """Without attention DP, either dummy flag keeps a request from the connector.

    No rank enters the leader broadcast for it.
    """
    worker, scheduler = MagicMock(), MagicMock()
    dummy = _request(999)
    dummy.is_dummy_request = is_dummy_request
    dummy.is_attention_dp_dummy = is_attention_dp_dummy
    real = _request(7)
    real.is_attention_dp_dummy = False
    with connector_mpi() as broadcast:
        manager = KvCacheConnectorManager(worker, scheduler)
        assert not manager.enable_attention_dp
        assert manager.query_num_new_matched_tokens(dummy, 0) == (0, False)
        assert manager.get_num_new_matched_tokens(dummy, 0) == 0
        manager.commit_new_matched_tokens(dummy, 4, True)
        manager.update_state_after_alloc(dummy, [5])
        manager.update_state_after_alloc(dummy, [], [[3], [5]])
        assert not manager.request_finished(dummy, [5])
        manager.prefix_reservations_enabled = True
        assert manager.reserve_prefix(dummy, 0) is None
        manager.prefix_reservations_enabled = False
        broadcast.assert_not_called()

        # A request with neither flag set still reaches the leader.
        scheduler.get_num_new_matched_tokens.return_value = (0, False)
        assert manager.query_num_new_matched_tokens(real, 0) == (0, False)
        scheduler.get_num_new_matched_tokens.assert_called_once_with(real, 0)
        broadcast.assert_called_once()

    scheduler.update_state_after_alloc.assert_not_called()
    scheduler.update_state_after_alloc_by_layer_group.assert_not_called()
    scheduler.request_finished.assert_not_called()
    scheduler.request_finished_by_layer_group.assert_not_called()
    scheduler.reserve_prefix.assert_not_called()
    assert not manager.scheduler_output_manager.external_loads
    assert not manager.has_pending_transfers(999)

    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [dummy]
    batch.generation_requests = [dummy]
    cache = MagicMock(spec=KVCacheManagerV2, tokens_per_block=4)
    output_manager = KvCacheConnectorSchedulerOutputManager()
    output = output_manager.build_scheduler_output(batch, AsyncRequests({}, {}), cache)
    assert not output.new_requests and not output.cached_requests
    assert not output_manager.requests
    cache.get_page_indices_by_layer_group.assert_not_called()


def test_finished_request_releases_metadata_state(forbid_connector_collectives: None) -> None:
    manager = _manager()
    req = _request(42)
    manager.scheduler_output_manager.requests[42]
    manager.scheduler_output_manager.external_loads[42] = 4
    manager.finished_async_loading_requests[42] = req
    manager.scheduler.request_finished.return_value = False
    assert not manager.request_finished(req, [3])
    assert 42 not in manager.scheduler_output_manager.requests
    assert 42 not in manager.scheduler_output_manager.external_loads
    assert manager.should_add_sequence(req)


def test_tp_still_waits_for_all_shards() -> None:
    worker, scheduler = MagicMock(), MagicMock()
    scheduler.request_finished.return_value = True
    with (
        connector_mpi(world_size=2),
        patch(f"{CONNECTOR_MODULE}.mpi_allgather") as gather,
    ):
        manager = KvCacheConnectorManager(worker, scheduler)
        req = _request(42)
        manager.request_finished(req, [5])
        worker.get_finished.return_value = ([42], [])
        gather.return_value = [([42], [], False), ([], [], False)]
        assert manager.get_finished() == []
        assert manager.has_pending_transfers(42)
        worker.get_finished.return_value = ([], [])
        gather.return_value = [([42], [], False), ([42], [], False)]
        assert manager.get_finished() == [req]


def test_async_padding_preserves_connector_plan() -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager, ResourceManagerType

    manager = _manager()
    req = _request(7)
    manager.get_num_new_matched_tokens(req, 0)
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [req]
    plan = SchedulerOutput()
    manager.set_scheduler_output(plan)
    executor = object.__new__(PyExecutor)
    _configure_recovery_controls(executor)
    executor.kv_connector_manager = manager
    executor.enable_attention_dp = True
    cache = MagicMock(spec=KVCacheManagerV2, tokens_per_block=4)
    cache.report_batch_to_connector.side_effect = mock_target(
        "tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2:KVCacheManagerV2."
        "report_batch_to_connector",
        bound=True,
    )(
        lambda scheduled_batch, *, finalize_prefix_reservations=True: (
            manager.set_scheduler_output(SchedulerOutput())
        )
    )
    executor.resource_manager = ResourceManager({ResourceManagerType.KV_CACHE_MANAGER: cache})
    dummy = _request(999, dummy=True)

    @mock_target(
        "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._pad_empty_attention_dp_batch",
        bound=True,
    )
    def pad_batch(scheduled_batch: ScheduledRequests) -> None:
        assert scheduled_batch.batch_size == 0
        scheduled_batch.generation_requests.append(dummy)

    executor._pad_empty_attention_dp_batch = pad_batch
    with patch("torch.cuda.current_stream"):
        executor._kv_connector_start_batch(batch)
    assert batch.generation_requests == [dummy]
    cache.prepare_resources.assert_called_once_with(batch)
    cache.report_batch_to_connector.assert_not_called()
    manager.scheduler.build_connector_meta.assert_called_once_with(plan)
    manager.worker.start_load_kv.assert_called_once()


def test_cancel_waits_for_connector_dma(forbid_connector_collectives: None) -> None:
    manager = _manager()
    req = _request(8)
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = manager
    executor.kv_cache_manager = None
    executor.kv_cache_transceiver = None
    executor.enable_attention_dp = True
    manager.get_num_new_matched_tokens(req, 0)
    assert not executor._try_cancel_request(req)
    manager.worker.get_finished.return_value = ([], [8])
    manager.get_finished()
    assert executor._try_cancel_request(req)


@pytest.mark.parametrize("padding_failure", ["slot_cap", "kv_capacity"])
def test_async_without_dummy_keeps_prepared_batch(
    forbid_connector_collectives: None, padding_failure: str
) -> None:
    """Resume the first completed load without reallocation or waiting for all loads."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    manager = _manager()
    ready, pending = _request(10), _request(11)
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [ready, pending]
    cache = MagicMock(spec=KVCacheManagerV2, tokens_per_block=4)
    cache.get_page_indices_by_layer_group.return_value = [[5, 6]]
    for req in batch.context_requests:
        manager.get_num_new_matched_tokens(req, 0)
        req.context_current_position = 4
        req.context_remaining_length = 4
        req.context_chunk_size = 4
        manager.update_state_after_alloc(req, [5, 6])

    # Mirror the executor's already-prepared batch and initial load plan.
    manager.build_scheduler_output(batch, cache)
    manager.handle_metadata()
    executor = object.__new__(PyExecutor)
    _configure_recovery_controls(executor)
    executor.kv_connector_manager = manager
    executor.kv_cache_manager = cache
    executor.kv_cache_transceiver = None
    executor.enable_attention_dp = True
    executor.active_requests = [ready, pending]
    executor.expected_num_active_requests = 2
    executor.max_num_active_requests = 2 if padding_failure == "slot_cap" else 3
    executor._count_schedulable_active_requests = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._count_schedulable_active_requests",
            bound=True,
        )(lambda: DEFAULT),
        return_value=0,
    )
    executor._should_skip_dummy_for_benchmark_disagg = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._should_skip_dummy_for_benchmark_disagg",
            bound=True,
        )(lambda num_schedulable_requests: DEFAULT),
        return_value=False,
    )
    executor._has_adp_dummy_kv_capacity = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._has_adp_dummy_kv_capacity",
            bound=True,
        )(lambda token_nums, draft_reserve=None: DEFAULT),
        return_value=False,
    )
    executor.resource_manager = MagicMock()
    executor.resource_manager.prepare_resources.side_effect = AssertionError("double allocation")
    manager.worker.get_finished.side_effect = [([], []), ([], [10])]

    with (
        patch("torch.cuda.current_stream"),
        patch("tensorrt_llm._torch.pyexecutor.py_executor.time.sleep") as sleep,
    ):
        executor._kv_connector_start_batch(batch)

    assert batch.context_requests == [ready]
    assert not batch.generation_requests
    assert ready.state == LlmRequestState.CONTEXT_INIT
    assert pending.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    assert manager.has_pending_transfers(11)
    assert not manager.should_add_sequence(ready)
    executor.resource_manager.prepare_resources.assert_not_called()
    cache.add_dummy_requests.assert_not_called()
    sleep.assert_called_once_with(0.001)
    compute_plan = manager.scheduler.build_connector_meta.call_args.args[0]
    assert [req.request_id for req in compute_plan.new_requests] == [10]
    assert compute_plan.new_requests[0].computed_position == 4
    assert compute_plan.new_requests[0].new_block_ids == [5, 6]
    assert manager.worker.start_load_kv.call_count == 2


ConnectorVote = tuple[int, ...] | tuple[bool, set[int]] | str | None


class _OwnerCollective:
    """Run two owners in lockstep; fail promptly on divergent collective order."""

    def __init__(self) -> None:
        self.barrier = Barrier(2, timeout=5)
        self.values: list[ConnectorVote] = [None, None]

    def gather(self, rank: int, value: ConnectorVote) -> list[ConnectorVote]:
        self.values[rank] = value
        self.barrier.wait()
        result = self.values.copy()
        self.barrier.wait()
        return result

    def gather_int64(self, rank: int, values: list[int]) -> np.ndarray:
        return np.array(self.gather(rank, tuple(values)), dtype=np.int64)


@pytest.mark.parametrize("batch_sizes", [(1, 1), (1, 0), (0, 1), (0, 0)])
def test_batch_start_combines_readiness_with_status(batch_sizes: tuple[int, int]) -> None:
    """Use post-prepare sizes without a third allgather or an owner-local skip."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    collective = _OwnerCollective()
    executors = []
    for rank in range(2):
        executor = object.__new__(PyExecutor)
        _configure_recovery_controls(executor)
        executor.kv_connector_manager = _manager(rank)
        executor.dist.tp_size = 2
        executor.dist.tp_rank = executor.dist.rank = rank
        executor.dist.tp_allgather_int64.side_effect = partial(collective.gather_int64, rank)
        executors.append(executor)

    def run(rank: int) -> tuple[bool, bool]:
        executor = executors[rank]
        batch = ScheduledRequests()
        batch.generation_requests = [_request(10 + rank)]
        assert executor._can_queue(batch) == (True, True)

        def prepare(scheduled: ScheduledRequests) -> list["LlmRequest"]:
            if not batch_sizes[rank]:
                scheduled.generation_requests = []
            return []

        executor._kv_connector_prepare_batch = prepare
        return executor._kv_connector_start_batch(batch)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run, rank) for rank in range(2)]
        results = [future.result(timeout=10) for future in futures]

    assert results == [(all(batch_sizes), bool(size)) for size in batch_sizes]
    for executor in executors:
        assert executor.dist.tp_allgather_int64.call_count == 2
        executor.dist.tp_allgather.assert_not_called()


@pytest.mark.parametrize(
    "failure",
    [
        "timeout",
        "poll_error",
        "start_error",
        "shutdown",
        "cancel",
        "cancel_child",
        "complete",
        "cancel_completes",
    ],
)
def test_adp_recovery_failure_reaches_ready_peer_without_reallocation(
    forbid_connector_collectives: None, failure: str
) -> None:
    """A ready leader and a blocked owner advance or fail together, preserving allocations."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    collective = _OwnerCollective()
    executors = []
    batches = []
    for rank in range(2):
        manager = _manager(rank)
        req = _request(10 + rank)
        manager.scheduler.get_num_new_matched_tokens.return_value = (
            (4, True) if rank else (0, False)
        )
        manager.get_num_new_matched_tokens(req, 0)
        manager.update_state_after_alloc(req, [5, 6])
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [req]
        cache = MagicMock(spec=KVCacheManagerV2, tokens_per_block=4)
        cache.get_page_indices_by_layer_group.return_value = [[5, 6]]
        manager.build_scheduler_output(batch, cache)

        executor = object.__new__(PyExecutor)
        _configure_recovery_controls(executor)
        executor.dist.tp_size = 2
        executor.dist.tp_allgather.side_effect = partial(collective.gather, rank)
        executor.dist.tp_allgather_int64.side_effect = partial(collective.gather_int64, rank)
        executor.kv_connector_manager = manager
        executor.kv_cache_manager = cache
        executor.enable_attention_dp = True
        executor._pad_empty_attention_dp_batch = MagicMock(
            side_effect=mock_target(
                "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._pad_empty_attention_dp_batch",
                bound=True,
            )(lambda scheduled_batch: DEFAULT)
        )
        executor.resource_manager = MagicMock()
        executor.resource_manager.prepare_resources.side_effect = AssertionError(
            "double allocation"
        )
        executor._release_transfer = _release_transfer_mock()
        executors.append(executor)
        batches.append(batch)

    blocked_worker = executors[1].kv_connector_manager.worker

    polls = 0

    def poll(finished_ids: list[int], loading_ids: list[int]) -> tuple[list[int], list[int]]:
        nonlocal polls
        polls += 1
        if failure == "poll_error":
            raise OSError("backend unavailable")
        if failure == "shutdown":
            executors[0].executor_request_queue.enqueue_shutdown_request()
        elif failure in ("cancel", "cancel_child"):
            executors[0].executor_request_queue.enqueue_cancel_request(11)
        elif failure in ("complete", "cancel_completes"):
            # Leave cancellation sentinels queued for normal processing when
            # the transfer drains, whether they target this request or another.
            executors[0].executor_request_queue.enqueue_cancel_request(
                11 if failure == "cancel_completes" else 99
            )
            if polls == 2:
                return [], [11]
        return [], []

    blocked_worker.get_finished.side_effect = poll
    if failure == "cancel_child":
        blocked_request = batches[1].context_requests[0]
        blocked_request.is_child = True
        blocked_request.parent_request_id = 11
        blocked_request.py_request_id = 1011
    if failure == "start_error":
        blocked_worker.start_load_kv.side_effect = OSError("backend unavailable")

    def run(rank: int) -> str:
        if failure in ("complete", "cancel_completes"):
            executors[rank]._kv_connector_start_batch(batches[rank])
            return "complete"
        with pytest.raises(RuntimeError, match="KV connector failed") as exc:
            executors[rank]._kv_connector_start_batch(batches[rank])
        return str(exc.value)

    for executor in executors:
        executor._kv_connector_config.transfer_timeout_sec = 1.0
        executor._kv_connector_config.control_grace_sec = 0.03
    ticks = itertools.count(step=0.01)
    clock = SimpleNamespace(monotonic=lambda: next(ticks), sleep=MagicMock())
    with (
        patch("torch.cuda.current_stream"),
        patch("tensorrt_llm._torch.pyexecutor.py_executor.time", clock),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        futures = [pool.submit(run, rank) for rank in range(2)]
        errors = [future.result(timeout=10) for future in futures]

    if failure in ("complete", "cancel_completes"):
        assert errors == ["complete", "complete"]
        assert not executors[1].kv_connector_manager.has_pending_transfers(11)
        assert [req.py_request_id for req in batches[1].context_requests] == [11]
        assert executors[0].executor_request_queue.pending_cancellation_ids() == {
            11 if failure == "cancel_completes" else 99
        }
        for executor in executors:
            executor.resource_manager.prepare_resources.assert_not_called()
            executor.kv_connector_manager.scheduler.update_state_after_alloc.assert_called_once()
        return

    expected = {
        "timeout": "Timed out",
        "poll_error": "backend unavailable",
        "start_error": "backend unavailable",
        "shutdown": "Shutdown requested",
        "cancel": "Cancellation requested",
        "cancel_child": "Cancellation requested",
    }[failure]
    assert errors[0] == errors[1]
    assert expected in errors[0]
    if failure in ("shutdown", "cancel", "cancel_child"):
        assert polls < 10, "Control requests must shorten the load deadline"
    elif failure == "timeout":
        assert 10 < polls < 150, "A permanently incomplete load must reach its deadline"
    assert executors[1].kv_connector_manager.has_pending_transfers(11)
    for executor in executors:
        assert executor._kv_connector_failed
        executor.resource_manager.prepare_resources.assert_not_called()
        executor.resource_manager.free_resources.assert_not_called()
        executor._release_transfer.assert_not_called()
        executor.kv_connector_manager.scheduler.update_state_after_alloc.assert_called_once()
        executor.kv_connector_manager.worker.start_load_kv.assert_called_once()


def test_connector_failure_shutdown_retains_registered_pools() -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = object.__new__(PyExecutor)
    _configure_recovery_controls(executor)
    executor._kv_connector_failed = True
    executor.shutdown_event = MagicMock()
    executor.resource_manager = MagicMock()
    executor.model_engine = MagicMock()
    executor.shutdown()
    executor.shutdown_event.wait.assert_called_once()
    executor.resource_manager.shutdown.assert_not_called()
    executor.model_engine.release_executor_resources.assert_not_called()


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("outcome", ["complete", "timeout", "poll_error", "empty"])
@pytest.mark.parametrize("transfer_timeout", [0.05, 1.0])
def test_shutdown_drains_save_before_loop_exit(
    forbid_connector_collectives: None, overlap: bool, outcome: str, transfer_timeout: float
) -> None:
    """Both real loops drain a nonzero owner's save before normal teardown."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    collective = _OwnerCollective()
    executors: list[PyExecutor] = []
    engines: list[MagicMock] = []
    resources: list[MagicMock] = []
    request = _request(42)
    for rank in range(2):
        executor = object.__new__(PyExecutor)
        _configure_recovery_controls(executor)
        executor.dist.tp_size = 2
        executor.dist.pp_size = 1
        executor.dist.tp_allgather.side_effect = partial(collective.gather, rank)
        executor.dist.tp_allgather_int64.side_effect = partial(collective.gather_int64, rank)
        executor.kv_connector_manager = _manager(rank)
        executor._kv_connector_config.transfer_timeout_sec = transfer_timeout
        executor._kv_connector_config.control_grace_sec = 0.2
        executor.active_requests = []
        executor.waiting_queue = []
        executor.device_id = 0
        executor.is_benchmark_disagg = False
        executor.enable_iter_perf_stats = False
        executor._resource_governor_enabled = False
        executor._is_kv_manager_v2 = False
        executor._profiler = lambda: nullcontext(MagicMock())
        executor.hang_detector = MagicMock()
        executor.hang_detector.detected.return_value = False
        executor._poll_encoder_steps = MagicMock(
            side_effect=mock_target(
                "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._poll_encoder_steps",
                bound=True,
            )(lambda: DEFAULT)
        )
        executor._wait_for_model_engine_input_copy = MagicMock(
            side_effect=mock_target(
                "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._wait_for_model_engine_input_copy",
                bound=True,
            )(lambda: DEFAULT)
        )
        executor._flush_pending_transfer_responses = MagicMock(
            side_effect=mock_target(
                "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._flush_pending_transfer_responses",
                bound=True,
            )(lambda merge=False: DEFAULT)
        )
        executor._release_transfer = _release_transfer_mock()
        executor.shutdown_event = Event()
        executor.worker_thread = MagicMock()
        executor._profile_manager = MagicMock()
        executor._shutdown_sleep_wakeup_listeners = MagicMock(
            side_effect=mock_target(
                "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._shutdown_sleep_wakeup_listeners",
                bound=True,
            )(lambda: DEFAULT)
        )
        executor.model_engine = MagicMock()
        executor.draft_model_engine = None
        executor.virtual_memory_pools = {}
        executor.sampler = None
        executor.dwdp_manager = None
        executor.dense_dwdp_manager = None
        executor.resource_manager = MagicMock()
        resource = MagicMock()
        executor.resource_manager.resource_managers = {"kv": resource}
        engines.append(executor.model_engine)
        resources.append(resource)
        executors.append(executor)

    if outcome != "empty":
        executors[1].kv_connector_manager.request_finished(request, [3])
        assert request.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS

    polls = 0

    def poll(finished_ids: list[int], loading_ids: list[int]) -> tuple[list[int], list[int]]:
        nonlocal polls
        polls += 1
        if outcome == "poll_error":
            raise OSError("save poll failed")
        if outcome == "complete" and polls == 2:
            return [42], []
        return [], []

    executors[1].kv_connector_manager.worker.get_finished.side_effect = poll

    def run(executor: PyExecutor) -> str | None:
        # Model the broadcast shutdown sentinel, retaining the real scheduling
        # exit and both loop bodies. No compute or waiting requests remain.
        executor.executor_request_queue.enqueue_shutdown_request()

        @mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor."
            "_fetch_and_activate_new_requests",
            bound=True,
        )
        def fetch() -> list[MagicMock]:
            item = executor.executor_request_queue.request_queue.get_nowait()
            return executor._handle_special_queue_items([item])

        executor._fetch_and_activate_new_requests = fetch
        try:
            loop = executor._executor_loop_overlap if overlap else executor._executor_loop
            loop()
        except RuntimeError as exc:
            return str(exc)
        finally:
            executor.shutdown_event.set()
        return None

    ticks = itertools.count(step=0.005)
    clock = SimpleNamespace(monotonic=lambda: next(ticks), time=lambda: 0.0, sleep=MagicMock())
    with (
        patch("torch.cuda.set_device"),
        patch("torch.cuda.is_available", return_value=False),
        patch("tensorrt_llm._torch.pyexecutor.py_executor.cudart"),
        patch("tensorrt_llm._torch.pyexecutor.py_executor.CUASSERT"),
        patch("tensorrt_llm._torch.pyexecutor.py_executor.time", clock),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        results = [f.result(timeout=10) for f in [pool.submit(run, e) for e in executors]]
        for executor in executors:
            executor.shutdown()

    if outcome in ("complete", "empty"):
        assert results == [None, None]
        for executor, engine, resource in zip(executors, engines, resources):
            assert executor._event_loop_completed
            assert not executor._kv_connector_failed
            assert not executor.kv_connector_manager.get_pending_transfer_requests()
            assert not executor._kv_connector_deadlines
            executor.worker_thread.join.assert_called_once()
            engine.release_executor_resources.assert_called_once_with(
                release_model_owned_graphs=True
            )
            resource.shutdown.assert_called_once()
        if outcome == "complete":
            assert polls == 2
            executors[1]._release_transfer.assert_called_once_with(request)
    else:
        assert results[0] == results[1]
        reason = (
            "save poll failed"
            if outcome == "poll_error"
            else "Timed out"
            if transfer_timeout < 0.2
            else "Shutdown requested"
        )
        assert results[0] is not None and reason in results[0]
        assert executors[1].kv_connector_manager.has_pending_transfers(42)
        for executor, engine, resource in zip(executors, engines, resources):
            assert executor._kv_connector_failed
            executor._release_transfer.assert_not_called()
            executor.worker_thread.join.assert_called_once()
            engine.release_executor_resources.assert_not_called()
            resource.shutdown.assert_not_called()
    executors[0]._release_transfer.assert_not_called()
    assert executors[0].kv_connector_manager.worker.get_finished.call_count == polls


def test_cancellation_completes_normally_within_control_grace(
    forbid_connector_collectives: None,
) -> None:
    """A canceled load keeps its pages until completion, then cancels normally."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = object.__new__(PyExecutor)
    _configure_recovery_controls(executor)
    executor.kv_connector_manager = _manager()
    executor.waiting_queue = MagicMock()
    request = _request(8)
    executor.active_requests = [request]
    executor.canceled_req_ids = [8]
    executor._kv_connector_config.control_grace_sec = 1.0
    executor._terminate_request = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._terminate_request", bound=True
        )(lambda request, *, for_recompute=False: DEFAULT)
    )
    request.is_finished = False
    executor.kv_cache_transceiver = None
    executor.kv_connector_manager.get_num_new_matched_tokens(request, 0)
    with patch("tensorrt_llm._torch.pyexecutor.py_executor.time.monotonic", return_value=0.0):
        executor._kv_connector_terminate_requests()
    executor._handle_canceled_requests()
    request.finish_by_reason.assert_not_called()
    assert executor.canceled_req_ids == [8]
    assert executor._kv_connector_deadlines[8].expires_at == 1.0

    executor.kv_connector_manager.worker.get_finished.return_value = ([], [8])
    with patch("tensorrt_llm._torch.pyexecutor.py_executor.time.monotonic", return_value=0.5):
        executor._kv_connector_terminate_requests()
    executor._handle_canceled_requests()
    request.finish_by_reason.assert_called_once()
    assert not executor.canceled_req_ids
    assert not executor._kv_connector_failed
    assert not executor._kv_connector_deadlines


def test_adp_v2_query_commit_and_grouped_callbacks(forbid_connector_collectives: None) -> None:
    manager = _manager(rank=3)
    request = _request(17)
    manager.scheduler.get_num_new_matched_tokens.return_value = (8, False)
    assert manager.query_num_new_matched_tokens(request, 0) == (8, False)
    assert not manager.scheduler_output_manager.external_loads
    manager.commit_new_matched_tokens(request, 4, False)
    assert manager.scheduler_output_manager.external_loads[17] == 4
    groups = [[2, 4], [9, 3]]
    manager.update_state_after_alloc(request, [], groups)
    manager.scheduler.update_state_after_alloc_by_layer_group.assert_called_once_with(
        request, groups
    )
    manager.scheduler.update_state_after_alloc.assert_not_called()
    manager.scheduler.request_finished_by_layer_group.return_value = True
    assert manager.request_finished(request, [], groups)
    manager.scheduler.request_finished_by_layer_group.assert_called_once_with(request, groups)
    manager.scheduler.request_finished.assert_not_called()
    manager.worker.get_finished.return_value = ([17], [])
    assert manager.get_finished() == [request]


def test_dummy_v2_callbacks_do_not_publish_transfer_state(
    forbid_connector_collectives: None,
) -> None:
    manager = _manager()
    dummy = _request(999, dummy=True)
    assert manager.query_num_new_matched_tokens(dummy, 0) == (0, False)
    manager.commit_new_matched_tokens(dummy, 4, True)
    manager.update_state_after_alloc(dummy, [], [[3], [5]])
    assert not manager.request_finished(dummy, [], [[3], [5]])
    manager.scheduler.get_num_new_matched_tokens.assert_not_called()
    manager.scheduler.update_state_after_alloc_by_layer_group.assert_not_called()
    manager.scheduler.request_finished_by_layer_group.assert_not_called()
    assert not manager.scheduler_output_manager.external_loads
    assert not manager.has_pending_transfers(dummy.request_id)


def test_adp_rejects_a_resolved_v1_manager() -> None:
    """Automatic manager selection must not silently enable ADP on V1."""
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = _manager()
    executor.kv_cache_transceiver = None
    executor.dist = SimpleNamespace(pp_size=1, cp_size=1)
    executor.max_beam_width = 1
    executor.max_draft_len = 0
    executor.llm_args = SimpleNamespace(scheduler_config=None, kv_cache_config=None)
    executor.model_engine = SimpleNamespace(model=None)
    executor.enable_attention_dp = True
    executor.kv_cache_manager = object()

    with pytest.raises(NotImplementedError, match="requires KVCacheManagerV2"):
        executor._maybe_init_kv_connector_manager()


def test_non_adp_cancellation_keeps_existing_behavior() -> None:
    """The new DMA cancellation gate applies only to the V2 ADP path."""
    executor = object.__new__(PyExecutor)
    executor.enable_attention_dp = False
    executor.kv_connector_manager = MagicMock()
    executor.kv_connector_manager.defer_load_termination.return_value = False
    executor.kv_cache_manager = None
    executor.kv_cache_transceiver = None

    assert executor._try_cancel_request(_request(7))
    executor.kv_connector_manager.has_pending_transfers.assert_not_called()


@pytest.mark.parametrize(
    "transfer_timeout,control_grace", [(600.0, 60.0), (120.0, 5.0), (60.0, 120.0)]
)
@pytest.mark.parametrize("batch_kind", ["dummy", "mixed"])
@pytest.mark.parametrize(
    "outcome", ["timeout", "cancel", "cancel_child", "shutdown", "complete", "poll_error"]
)
def test_pending_transfer_deadline_across_iterations(
    forbid_connector_collectives: None,
    batch_kind: str,
    outcome: str,
    transfer_timeout: float,
    control_grace: float,
) -> None:
    """A ready peer must observe a stalled owner's failure even when compute can run."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    collective = _OwnerCollective()
    executors = []
    batches = []
    for rank in range(2):
        manager = _manager(rank)
        request = _request(10 + rank)
        if rank:
            manager.commit_new_matched_tokens(request, 4, True)
            if outcome == "cancel_child":
                request.is_child = True
                request.parent_request_id = 101
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [request]
        if rank and batch_kind == "mixed":
            batch.context_requests_last_chunk.append(_request(12))
        cache = MagicMock(spec=KVCacheManagerV2, tokens_per_block=4)
        cache.get_page_indices_by_layer_group.return_value = [[5, 6]]
        manager.build_scheduler_output(batch, cache)
        executor = object.__new__(PyExecutor)
        _configure_recovery_controls(executor)
        executor._kv_connector_config.transfer_timeout_sec = transfer_timeout
        executor._kv_connector_config.control_grace_sec = control_grace
        executor.kv_connector_manager = manager
        executor.kv_cache_manager = cache
        executor.kv_cache_transceiver = None
        executor.dist.tp_size = 2
        executor.dist.tp_allgather.side_effect = partial(collective.gather, rank)
        executor.dist.tp_allgather_int64.side_effect = partial(collective.gather_int64, rank)
        executor.resource_manager = MagicMock()
        executor._release_transfer = _release_transfer_mock()
        executor._pad_empty_attention_dp_batch = mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._pad_empty_attention_dp_batch",
            bound=True,
        )(
            lambda scheduled_batch: scheduled_batch.generation_requests.append(
                _request(999, dummy=True)
            )
        )
        executors.append(executor)
        batches.append(batch)

    now = [0.0]
    clock = SimpleNamespace(monotonic=lambda: now[0], sleep=MagicMock())
    with (
        patch("torch.cuda.current_stream"),
        patch("tensorrt_llm._torch.pyexecutor.py_executor.time", clock),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        futures = [pool.submit(e._kv_connector_start_batch, b) for e, b in zip(executors, batches)]
        for future in futures:
            future.result(timeout=10)

        def poll() -> list[str | None]:
            def run(executor: "PyExecutor") -> str | None:
                try:
                    executor._kv_connector_terminate_requests()
                except RuntimeError as exc:
                    return str(exc)
                return None

            return [f.result(timeout=10) for f in [pool.submit(run, e) for e in executors]]

        assert poll() == [None, None]
        owner = executors[1]
        deadline = owner._kv_connector_deadlines[11].expires_at
        assert deadline == transfer_timeout
        now[0] = 10.0
        futures = [pool.submit(e._kv_connector_start_batch, b) for e, b in zip(executors, batches)]
        for future in futures:
            future.result(timeout=10)
        assert owner._kv_connector_deadlines[11].expires_at == deadline
        if outcome in ("cancel", "cancel_child"):
            executors[0].executor_request_queue.enqueue_cancel_request(
                101 if outcome == "cancel_child" else 11
            )
        elif outcome == "shutdown":
            executors[0].executor_request_queue.enqueue_shutdown_request()
        assert poll() == [None, None]
        if outcome in ("cancel", "cancel_child", "shutdown"):
            deadline = owner._kv_connector_deadlines[11].expires_at
            assert deadline == min(transfer_timeout, 10.0 + control_grace)
        else:
            assert owner._kv_connector_deadlines[11].expires_at == deadline
        now[0] = deadline - 0.1 if outcome == "complete" else deadline + 0.1
        if outcome == "complete":
            owner.kv_connector_manager.worker.get_finished.return_value = ([], [11])
            assert poll() == [None, None]
            assert not owner._kv_connector_deadlines
            assert not owner.kv_connector_manager.has_pending_transfers(11)
            return
        if outcome == "poll_error":
            owner.kv_connector_manager.worker.get_finished.side_effect = OSError(
                "store poll failed"
            )
        errors = poll()
        assert errors[0] == errors[1]
        assert errors[0] is not None and "KV connector failed" in errors[0]
        assert owner.kv_connector_manager.has_pending_transfers(11)
        for executor in executors:
            assert executor._kv_connector_failed
            executor.resource_manager.free_resources.assert_not_called()
            executor._release_transfer.assert_not_called()


def test_async_save_has_a_deadline_and_completion_clears_it(
    forbid_connector_collectives: None,
) -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = object.__new__(PyExecutor)
    _configure_recovery_controls(executor)
    manager = _manager()
    executor.kv_connector_manager = manager
    executor._release_transfer = _release_transfer_mock()
    request = _request(42)
    manager.request_finished(request, [3])
    executor._kv_connector_terminate_requests()
    assert 42 in executor._kv_connector_deadlines
    manager.worker.get_finished.return_value = ([42], [])
    executor._kv_connector_terminate_requests()
    assert not executor._kv_connector_deadlines
    executor._release_transfer.assert_called_once_with(request)


@pytest.mark.parametrize("failure_source", ["save", "forward_hook"])
def test_forward_connector_failure_retains_pending_dma(failure_source: str) -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = object.__new__(PyExecutor)
    _configure_recovery_controls(executor)
    manager = _manager()
    manager.commit_new_matched_tokens(_request(7), 4, True)
    executor.kv_connector_manager = manager
    executor.iter_counter = 0
    executor._compute_adp_dummy_tokens = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._compute_adp_dummy_tokens"
        )(staticmethod(lambda scheduled_requests: DEFAULT)),
        return_value=(0, 0),
    )
    executor._iter_adp_dummy_ctx_tokens = executor._iter_adp_dummy_gen_tokens = 0
    executor.model_engine = MagicMock()
    executor.model_engine.route_capture = None
    executor.sampler = MagicMock()
    executor.execution_stream = MagicMock()
    executor.resource_manager = MagicMock()
    executor._attach_encoder_output_to_execution_stream = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._attach_encoder_output_to_execution_stream",
            bound=True,
        )(lambda scheduled_requests: DEFAULT)
    )
    executor._mark_cross_kv_projection_consumed = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._mark_cross_kv_projection_consumed",
            bound=True,
        )(lambda scheduled_requests: DEFAULT)
    )
    executor._handle_errors = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._handle_errors", bound=True
        )(
            lambda error_msg=None,
            *,
            requests=None,
            charge_budget=True,
            fatal_is_collective_aligned=False: DEFAULT
        )
    )
    executor._stream_ordering_events = [MagicMock(), MagicMock()]
    executor.enable_spec_decode = False
    executor.runtime_draft_len = 0
    executor._finish_inforward_snapshots = False
    failure = OSError("store save failed" if failure_source == "save" else "layer hook failed")
    if failure_source == "save":
        assert isinstance(manager.worker, ADPAdapterMock)
        manager.worker.wait_for_save.side_effect = failure
    else:
        executor.model_engine.forward.side_effect = failure
    batch = ScheduledRequests()
    batch.generation_requests = [_request(8)]
    with (
        patch("torch.cuda.current_stream"),
        patch("tensorrt_llm._torch.pyexecutor.py_executor.current_cuda_stream"),
        patch(
            "tensorrt_llm._torch.pyexecutor.py_executor.CudaStreamScope", return_value=nullcontext()
        ),
        pytest.raises(RuntimeError, match="KV connector failed") as raised,
    ):
        executor._forward_step(batch)
    assert raised.value.__context__ is failure
    assert executor._kv_connector_failed
    assert manager.has_pending_transfers(7)
    executor._handle_errors.assert_not_called()
    executor.resource_manager.free_resources.assert_not_called()


@pytest.mark.parametrize("cleanup", ["request_error", "global_error", "resource_release"])
def test_pending_dma_blocks_ordinary_request_cleanup(cleanup: str) -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = object.__new__(PyExecutor)
    _configure_recovery_controls(executor)
    manager = _manager()
    request = _request(7)
    manager.commit_new_matched_tokens(request, 4, True)
    executor.kv_connector_manager = manager
    executor.resource_manager = MagicMock()
    executor._error_budget = MagicMock()
    with pytest.raises(RuntimeError, match="KV connector failed"):
        if cleanup in ("request_error", "global_error"):
            executor._handle_errors(
                "request failed", requests=[request] if cleanup == "request_error" else None
            )
        else:
            executor._free_request_resources(request)
    assert executor._kv_connector_failed
    assert manager.has_pending_transfers(7)
    executor.resource_manager.free_resources.assert_not_called()
    executor._error_budget.consume.assert_not_called()


@pytest.mark.parametrize("with_connector", [False, True])
def test_callback_failure_marks_retention_before_loop_cleanup(with_connector: bool) -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = object.__new__(PyExecutor)
    _configure_recovery_controls(executor)
    executor.dist.world_size = 2
    executor.kv_connector_manager = _manager() if with_connector else None
    executor.garbage_collection_gen0_threshold = None
    executor._event_loop_error_delivered = MagicMock()
    executor.event_loop = MagicMock(side_effect=OSError("metadata callback failed"))

    @mock_target(
        "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._executor_loop_cleanup",
        bound=True,
    )
    def cleanup() -> None:
        assert executor._kv_connector_failed is with_connector

    executor._executor_loop_cleanup = MagicMock(side_effect=cleanup)
    module = "tensorrt_llm._torch.pyexecutor.py_executor"
    with (
        patch(f"{module}.host_profiler_context", side_effect=lambda **kwargs: nullcontext()),
        patch(f"{module}.customized_gc_thresholds", side_effect=lambda threshold: nullcontext()),
        patch(f"{module}.start_rank_crash_kill_watchdog", return_value=None),
        patch(f"{module}.hard_kill_on_rank_crash") as kill,
        patch.dict("os.environ", {"TLLM_LINE_PROFILER_PATH": ""}),
        pytest.raises(OSError, match="metadata callback failed"),
    ):
        executor._event_loop_wrapper()
    executor._executor_loop_cleanup.assert_called_once()
    kill.assert_called_once()


@pytest.mark.parametrize("field", ["transfer_timeout_sec", "control_grace_sec"])
@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("-inf"), float("nan")])
def test_connector_rejects_invalid_deadline(field: str, value: float) -> None:
    """Invalid budgets must fail before an executor or backend starts."""
    with pytest.raises(ValidationError, match=field):
        KvCacheConnectorConfig(
            connector_module=CONNECTOR_MODULE,
            connector_scheduler_class="KvCacheConnectorScheduler",
            connector_worker_class="KvCacheConnectorWorker",
            **{field: value},
        )


def test_connector_deadline_config_round_trip() -> None:
    """Worker configuration serialization preserves custom transfer budgets."""
    config = KvCacheConnectorConfig(
        connector_module=CONNECTOR_MODULE,
        connector_scheduler_class="KvCacheConnectorScheduler",
        connector_worker_class="KvCacheConnectorWorker",
    )
    assert config.transfer_timeout_sec == 600.0
    assert config.control_grace_sec == 60.0
    custom = config.model_dump()
    custom.update(transfer_timeout_sec=120.0, control_grace_sec=5.0)
    restored = KvCacheConnectorConfig.model_validate_json(
        KvCacheConnectorConfig.model_validate(custom).model_dump_json()
    )
    assert restored.transfer_timeout_sec == 120.0
    assert restored.control_grace_sec == 5.0


def test_failed_executor_survives_outer_worker_gc(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dropping the worker's engine must not collect DMA-owned allocations."""
    from tensorrt_llm._torch.pyexecutor import py_executor as module

    monkeypatch.setattr(module, "_failed_kv_connector_executors", {})
    executor = object.__new__(module.PyExecutor)
    _configure_recovery_controls(executor)
    executor.kv_connector_manager = _manager()
    executor.kv_connector_manager.request_finished(_request(42), [3])
    executor._kv_connector_config.transfer_timeout_sec = 0.01
    executor.shutdown_event = MagicMock()
    executor.model_engine = MagicMock()
    executor.resource_manager = MagicMock()
    executor.virtual_memory_pools = {"kv": MagicMock()}
    executor.encoder_launch_executor = MagicMock()
    engine_ref = weakref.ref(executor.model_engine)
    pool_ref = weakref.ref(executor.virtual_memory_pools["kv"])
    executor_ref = weakref.ref(executor)
    with patch("tensorrt_llm._torch.pyexecutor.py_executor.time.monotonic", side_effect=[0, 1]):
        executor._kv_connector_terminate_requests()
        with pytest.raises(RuntimeError, match="Process restart is required"):
            executor._kv_connector_terminate_requests()
    executor.shutdown()
    executor.worker_thread.join.assert_called_once()
    executor._shutdown_sleep_wakeup_listeners.assert_called_once()
    executor._profile_manager.cleanup.assert_called_once()
    assert executor.encoder_launch_executor is None
    worker = SimpleNamespace(engine=executor)
    del executor
    worker.engine = None
    gc.collect()
    assert executor_ref() is not None
    assert engine_ref() is not None
    assert pool_ref() is not None
    engine_ref().release_executor_resources.assert_not_called()
    executor_ref().resource_manager.shutdown.assert_not_called()


@pytest.mark.parametrize("cancel", [False, True])
def test_adp_prefix_completion_is_owner_local(
    forbid_connector_collectives: None, cancel: bool
) -> None:
    """Identical reservation IDs on different owners never wait for each other."""
    from tensorrt_llm._torch.pyexecutor.connectors.prefix_load_completion import (
        PrefixLoadCompletionTracker,
    )

    managers = [_manager(rank) for rank in (0, 1)]
    requests = [_request(7), _request(9)]
    for manager, request in zip(managers, requests):
        manager._prefix_capability = True
        manager.scheduler.reserve_prefix.return_value = (4, True)
        manager.worker.get_finished_prefix_loads.return_value = []
        # Verify configuration creates a local tracker even in an MPI world.
        with (
            patch(f"{CONNECTOR_MODULE}.mpi_world_size", return_value=2),
            patch(
                f"{CONNECTOR_MODULE}.mpi_comm",
                side_effect=AssertionError("ADP tracker communicator"),
            ),
        ):
            manager.configure_prefix_reservations(True)
        assert isinstance(manager._prefix_completion_tracker, PrefixLoadCompletionTracker)
        reservation = manager.reserve_prefix(request, 0)
        assert reservation.reservation_id == 1
        manager.accept_prefix_load(request, 0, 4, [[2]])
        batch = ScheduledRequests()
        batch.context_requests_last_chunk = [request]
        manager.build_scheduler_output(batch, None)
        manager.take_scheduled_requests_pending_load(batch)
        manager.handle_metadata()
        manager.mark_prefix_loads_dispatched()
        assert manager.has_pending_transfers(request.request_id)
        assert manager.get_pending_transfer_requests() == {request.request_id: request}
        if cancel:
            assert manager.defer_load_termination(request)
    managers[1].worker.get_finished_prefix_loads.return_value = [1]
    managers[1].get_finished()
    assert not managers[1].has_pending_transfers(9)
    assert managers[0].has_pending_transfers(7)
    managers[0].scheduler.release_prefix_reservation.assert_not_called()
    managers[1].scheduler.release_prefix_reservation.assert_called_once_with(requests[1], 1, 0, 4)
    if cancel:
        assert managers[1].take_finished_load_terminations() == [requests[1]]
    else:
        assert requests[1].state == LlmRequestState.CONTEXT_INIT


@pytest.mark.parametrize("outcome", ["complete", "timeout", "empty"])
def test_idle_fleet_polls_saves_without_new_traffic(outcome: str) -> None:
    """Use the real fetch/routing path after the final response on owner one."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import DefaultADPRouter

    collective = _OwnerCollective()
    executors = []
    for rank in (0, 1):
        executor = object.__new__(PyExecutor)
        _configure_recovery_controls(executor)
        executor.dist.tp_size = 2
        executor.dist.tp_rank = executor.dist.rank = rank
        executor.dist.tp_allgather.side_effect = partial(collective.gather, rank)
        executor.dist.tp_allgather_int64.side_effect = partial(collective.gather_int64, rank)
        executor.adp_router = DefaultADPRouter(executor.dist)
        executor.kv_connector_manager = _manager(rank)
        executor.enable_iter_perf_stats = False
        executor.control_requests = []
        executor.request_accumulated = []
        executor._disable_mpi = False
        executor.waiting_queue = MagicMock()
        executor.waiting_queue.__len__.return_value = 0
        executor.request_broadcaster = MagicMock()
        executor.request_broadcaster.broadcast.return_value = []
        executor._pop_from_waiting_queue = MagicMock(
            side_effect=mock_target(
                "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._pop_from_waiting_queue",
                bound=True,
            )(lambda waiting_queue, total_num_active_requests, all_rank_states=None: DEFAULT),
            return_value=([], None),
        )
        executor.executor_request_queue.get_from_request_queue = MagicMock(return_value=[])
        executor._enable_non_overlap_adp_forward_intent = True
        executor.disable_overlap_scheduler = False
        executor.previous_batch = None
        executor._should_exclude_last_generation_logits = MagicMock(
            side_effect=mock_target(
                "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._should_exclude_last_generation_logits",
                bound=True,
            )(lambda: DEFAULT),
            return_value=False,
        )
        executor.num_fetch_requests = executor.num_fetch_requests_cur_rank = 0
        executor.max_num_active_requests = 2
        executor._release_transfer = _release_transfer_mock()
        executor._kv_connector_config.transfer_timeout_sec = 0.05
        executor._num_embeddings = 1234
        executors.append(executor)
    if outcome != "empty":
        executors[1].kv_connector_manager.request_finished(_request(42), [3])
    polls = 0

    def poll(saving: list[int], loading: list[int]) -> tuple[list[int], list[int]]:
        nonlocal polls
        polls += 1
        return ([42], []) if outcome == "complete" and polls == 3 else ([], [])

    executors[1].kv_connector_manager.worker.get_finished.side_effect = poll

    def run(executor: PyExecutor) -> str | None:
        try:
            for _ in range(20 if outcome == "timeout" else 3):
                executor._fetch_new_requests(executor.waiting_queue, [])
        except RuntimeError as exc:
            return str(exc)
        return None

    with (
        patch(
            "tensorrt_llm._torch.pyexecutor.py_executor.merge_requests",
            return_value=[],
            create=True,
        ),
        patch(
            "tensorrt_llm._torch.pyexecutor.py_executor.time.monotonic",
            side_effect=itertools.count(step=0.01),
        ),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        results = [f.result(timeout=10) for f in [pool.submit(run, e) for e in executors]]
    timeouts = [
        c.args[0] for c in executors[0].executor_request_queue.get_from_request_queue.call_args_list
    ]
    if outcome == "timeout":
        assert results[0] == results[1]
        assert "Timed out" in results[0]
        assert all(t is not None and t.total_seconds() == 0 for t in timeouts)
        assert all(e._kv_connector_failed for e in executors)
    else:
        assert results == [None, None]
        assert timeouts[-1] is None
        if outcome == "complete":
            assert all(t.total_seconds() == 0 for t in timeouts[:-1])
            executors[1]._release_transfer.assert_called_once()
        else:
            # Only the existing routing allgather runs when no transfers exist.
            for executor in executors:
                executor.dist.tp_allgather.assert_not_called()
                assert executor.dist.tp_allgather_int64.call_count == 3


def test_ready_owner_polls_save_during_peer_recovery() -> None:
    """A ready batch must retire its old save while a peer has a slow load."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = object.__new__(PyExecutor)
    _configure_recovery_controls(executor)
    executor.kv_connector_manager = _manager()
    saved = _request(42)
    executor.kv_connector_manager.request_finished(saved, [3])
    executor.kv_connector_manager.worker.get_finished.side_effect = [([], []), ([42], []), ([], [])]
    executor._release_transfer = _release_transfer_mock()
    executor._kv_connector_config.transfer_timeout_sec = 600
    executor._kv_connector_sync_status = MagicMock(
        side_effect=[(True, False), (True, False), (False, True)]
    )
    ready = _request(7)
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [ready]
    with (
        patch("torch.cuda.current_stream"),
        patch("tensorrt_llm._torch.pyexecutor.py_executor.time.sleep"),
    ):
        executor._kv_connector_start_batch(batch)
    executor._release_transfer.assert_called_once_with(saved)
    assert batch.context_requests == [ready]
    assert executor.hang_detector.checkpoint.call_count == 2
    executor.kv_connector_manager.worker.start_load_kv.assert_called_once()


def test_rank_state_preserves_transfer_snapshot_and_old_payloads() -> None:
    from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import RankIterStatsPayload, RankState

    stats = RankIterStatsPayload(has_iter_stats=1, num_context_requests=3, num_gen_kv_tokens=123)
    state = RankState(
        rank=1,
        iter_stats=stats,
        num_context_requests=5,
        num_generation_requests=7,
        num_connector_transfers=2,
        connector_poll_failed=True,
    )
    assert RankState.deserialize(state.serialize()) == state
    old_state = RankState.deserialize(state.serialize()[:-2])
    assert old_state.iter_stats == stats
    assert old_state.num_connector_transfers == 0
    assert not old_state.connector_poll_failed


@pytest.mark.parametrize("loading_rank", [0, 1])
def test_control_drain_keeps_owner_collectives_aligned(loading_rank: int) -> None:
    from tensorrt_llm._torch.pyexecutor.connectors.prefix_load_completion import (
        PrefixLoadCompletionTracker,
    )
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm._torch.pyexecutor.request_utils import RequestBroadcaster
    from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import DefaultADPRouter

    collective = _OwnerCollective()
    executors = []
    for rank in (0, 1):
        executor = object.__new__(PyExecutor)
        _configure_recovery_controls(executor)
        executor.dist.tp_size = executor.dist.world_size = 2
        executor.dist.tp_rank = executor.dist.rank = rank
        executor.dist.has_pp = False
        executor.dist.tp_allgather.side_effect = partial(collective.gather, rank)
        executor.dist.tp_allgather_int64.side_effect = partial(collective.gather_int64, rank)
        executor.dist.broadcast_int64.side_effect = AssertionError(
            "Request broadcast must be skipped on every owner during control drain"
        )
        executor.adp_router = DefaultADPRouter(executor.dist)
        executor.request_broadcaster = RequestBroadcaster(executor.dist, executor.hang_detector)
        manager = executor.kv_connector_manager = _manager(rank)
        manager.prefix_reservations_enabled = True
        manager._prefix_completion_tracker = PrefixLoadCompletionTracker()
        manager.worker.get_finished_prefix_loads.return_value = []
        executor.control_requests = [SimpleNamespace(control_requires_drain=True)]
        executor.control_request_barrier = MagicMock()
        executor.control_action_done = MagicMock()
        executor.request_accumulated = []
        executor._disable_mpi = False
        executor.waiting_queue = MagicMock()
        executor.waiting_queue.__len__.return_value = 0
        executor.enable_iter_perf_stats = False
        executor._pop_from_waiting_queue = MagicMock(
            side_effect=mock_target(
                "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._pop_from_waiting_queue",
                bound=True,
            )(lambda waiting_queue, total_num_active_requests, all_rank_states=None: DEFAULT),
            return_value=([], None),
        )
        executor._enable_non_overlap_adp_forward_intent = True
        executor.disable_overlap_scheduler = False
        executor.previous_batch = None
        executor._should_exclude_last_generation_logits = MagicMock(
            side_effect=mock_target(
                "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._should_exclude_last_generation_logits",
                bound=True,
            )(lambda: DEFAULT),
            return_value=False,
        )
        executor.num_fetch_requests = executor.num_fetch_requests_cur_rank = 0
        executor.max_num_active_requests = 2
        executor._release_transfer = _release_transfer_mock()
        executor._terminate_request = MagicMock(
            side_effect=mock_target(
                "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._terminate_request",
                bound=True,
            )(lambda request, *, for_recompute=False: DEFAULT)
        )
        executor._num_embeddings = 1234
        executors.append(executor)

    owner = executors[loading_rank]
    manager = owner.kv_connector_manager
    request = _request(7)
    request.is_finished = True
    owner.active_requests = [request]
    manager.scheduler.reserve_prefix.return_value = (4, True)
    manager.reserve_prefix(request, 0)
    manager.accept_prefix_load(request, 0, 4, [[2]])
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [request]
    manager.build_scheduler_output(batch, None)
    manager.handle_metadata()
    manager.mark_prefix_loads_dispatched()
    assert manager.defer_load_termination(request)
    manager.worker.get_finished_prefix_loads.side_effect = [[], [], [1]]

    def run(executor: PyExecutor) -> None:
        for iteration in range(3):
            executor._fetch_new_requests(executor.waiting_queue, executor.active_requests)
            executor._handle_control_request()
            if iteration < 2:
                executor.control_request_barrier.set.assert_not_called()
            else:
                executor.control_request_barrier.set.assert_called_once_with()

    with (
        patch("torch.cuda.synchronize"),
        patch("tensorrt_llm._torch.pyexecutor.py_executor.merge_requests", return_value=[]),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        futures = [pool.submit(run, executor) for executor in executors]
        for future in futures:
            future.result(timeout=10)

    for executor in executors:
        executor.dist.broadcast_int64.assert_not_called()
        assert executor.control_requests == []
        assert not executor._kv_connector_has_pending
    owner._terminate_request.assert_called_once_with(request)


@pytest.mark.parametrize(
    "outcome,is_async,mixed_batch",
    [
        ("complete", True, False),
        ("cancel", True, False),
        ("timeout", True, False),
        ("shutdown", True, False),
        ("complete", False, False),
        ("cancel", False, False),
        ("cancel", True, True),
        ("cancel", False, True),
    ],
)
@pytest.mark.parametrize("overlap", [False, True])
def test_prefix_load_recovery_lifetime(
    outcome: str, is_async: bool, mixed_batch: bool, overlap: bool
) -> None:
    from tensorrt_llm._torch.pyexecutor.connectors.prefix_load_completion import (
        PrefixLoadCompletionTracker,
    )
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = object.__new__(PyExecutor)
    _configure_recovery_controls(executor)
    manager = executor.kv_connector_manager = _manager()
    manager.prefix_reservations_enabled = True
    manager._prefix_completion_tracker = PrefixLoadCompletionTracker()
    manager.scheduler.reserve_prefix.return_value = (4, is_async)
    request = _request(7)
    executor.active_requests = [request]
    executor.kv_cache_manager = MagicMock(spec=KVCacheManagerV2, tokens_per_block=4)
    executor.kv_cache_manager.get_page_indices_by_layer_group.return_value = [[2, 3]]
    executor.resource_manager = MagicMock()
    executor.resource_manager.get_resource_manager.return_value = None
    executor._terminate_request = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._terminate_request", bound=True
        )(lambda request, *, for_recompute=False: DEFAULT)
    )
    executor._release_transfer = _release_transfer_mock()
    executor._kv_connector_config.transfer_timeout_sec = 1.0
    executor._kv_connector_config.control_grace_sec = 0.02
    manager.reserve_prefix(request, 0)
    manager.accept_prefix_load(request, 0, 4, [[2, 3]])
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [request]
    context = generation = None
    if mixed_batch:
        context, generation = _request(8), _request(9)
        generation.state = LlmRequestState.GENERATION_IN_PROGRESS
        batch.context_requests_last_chunk.append(context)
        batch.generation_requests.append(generation)
        executor.active_requests.extend([context, generation])
    manager.build_scheduler_output(batch, executor.kv_cache_manager)
    manager.worker.get_finished_prefix_loads.side_effect = (
        lambda: [1] if outcome in ("complete", "cancel") else []
    )

    # In a single-request batch, the canceled load owns the sole slot until its
    # response is flushed. Mixed batches keep their surviving compute requests.
    executor.expected_num_active_requests = len(executor.active_requests)
    executor.max_num_active_requests = len(executor.active_requests)
    executor.max_total_draft_tokens = 0
    executor._should_skip_dummy_for_benchmark_disagg = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._should_skip_dummy_for_benchmark_disagg",
            bound=True,
        )(lambda num_schedulable_requests: DEFAULT),
        return_value=False,
    )
    executor._count_schedulable_active_requests = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._count_schedulable_active_requests",
            bound=True,
        )(lambda: DEFAULT),
        return_value=0,
    )

    @mock_target(
        "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._has_adp_dummy_kv_capacity",
        bound=True,
    )
    def has_dummy_capacity(token_nums: list[int] | None, draft_reserve: int | None = None) -> bool:
        return executor._terminate_request.called

    executor._has_adp_dummy_kv_capacity = has_dummy_capacity
    executor.kv_cache_manager.add_dummy_requests.return_value = [_request(999, dummy=True)]

    class RecoveryComplete(Exception):
        pass

    queue_checks = 0

    @mock_target("tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._can_queue", bound=True)
    def can_queue(scheduled_batch) -> tuple[bool, bool]:
        nonlocal queue_checks
        queue_checks += 1
        assert queue_checks == 1
        return True, True

    @mock_target(
        "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._finalize_adp_dummy_allocation",
        bound=True,
    )
    def finalize(can_queue: bool) -> None:
        assert can_queue
        assert batch.batch_size == (2 if mixed_batch else 1)
        assert all(not req.is_finished for req in batch.all_requests())
        assert queue_checks == 1
        raise RecoveryComplete

    executor.device_id = 0
    executor._profiler = lambda: nullcontext(MagicMock())
    executor._resource_governor_enabled = False
    executor._is_kv_manager_v2 = False
    executor._mm_encoder_item_scheduling_enabled = False
    executor.enable_iter_perf_stats = False
    executor._can_pause_for_rebalance = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._can_pause_for_rebalance",
            bound=True,
        )(lambda: DEFAULT),
        return_value=False,
    )
    executor._wait_for_model_engine_input_copy = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._wait_for_model_engine_input_copy",
            bound=True,
        )(lambda: DEFAULT)
    )
    executor._prepare_and_schedule_batch = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._prepare_and_schedule_batch",
            bound=True,
        )(lambda defer_gen_receives=False: DEFAULT),
        return_value=(batch, None),
    )
    executor.is_benchmark_disagg = False
    executor._check_benchmark_disagg_gate = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._check_benchmark_disagg_gate",
            bound=True,
        )(lambda scheduled_batch, can_forward: DEFAULT),
        return_value=(True, False),
    )
    executor._pause_requests = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._pause_requests", bound=True
        )(lambda requests_to_pause: DEFAULT)
    )
    executor._can_queue = can_queue
    executor._finalize_adp_dummy_allocation = finalize
    executor._prepare_disagg_gen_transmission_complete = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._prepare_disagg_gen_transmission_complete",
            bound=True,
        )(lambda scheduled_batch: DEFAULT)
    )
    executor._handle_dynamic_draft_len = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._handle_dynamic_draft_len",
            bound=True,
        )(lambda scheduled_batch: DEFAULT)
    )
    executor.kv_cache_transceiver = None
    executor.drafter = None
    executor.previous_batch = None
    executor.hang_detector.checkpoint.side_effect = [None] * 200 + [
        AssertionError("Recovery failed to exit after prefix completion")
    ]
    run = executor._executor_loop_overlap if overlap else executor._executor_loop

    def finish(reason: object) -> None:
        request.is_finished = True
        request.state = LlmRequestState.GENERATION_COMPLETE

    request.finish_by_reason.side_effect = finish
    if outcome == "cancel":
        executor.canceled_req_ids = [7]
    if outcome == "shutdown":
        executor.executor_request_queue.enqueue_shutdown_request()
    with (
        patch("torch.cuda.current_stream"),
        patch("torch.cuda.set_device"),
        patch("tensorrt_llm._torch.pyexecutor.py_executor.cudart"),
        patch("tensorrt_llm._torch.pyexecutor.py_executor.CUASSERT"),
        patch(
            "tensorrt_llm._torch.pyexecutor.py_executor.time.monotonic",
            side_effect=itertools.count(step=0.01),
        ),
        patch("tensorrt_llm._torch.pyexecutor.py_executor.time.sleep"),
    ):
        if outcome in ("timeout", "shutdown"):
            with pytest.raises(RuntimeError, match="Timed out|Shutdown requested"):
                run()
            assert manager.has_pending_transfers(7)
            executor._terminate_request.assert_not_called()
        else:
            with pytest.raises(RecoveryComplete):
                run()
            assert not manager.has_pending_transfers(7)
            if outcome == "cancel":
                executor._terminate_request.assert_called_once_with(request)
                output = manager.scheduler.build_connector_meta.call_args.args[0]
                if not is_async or not mixed_batch:
                    assert not output.prefix_loads
                if mixed_batch:
                    assert batch.context_requests == [context]
                    assert batch.generation_requests == [generation]
                    assert {
                        req.request_id for req in output.new_requests + output.cached_requests
                    } == {8, 9}
                    # Surviving pages were allocated before the completion poll.
                    executor.resource_manager.prepare_resources.assert_called_once_with(batch)
                else:
                    assert not batch.context_requests
                    assert not output.new_requests
                    assert not output.cached_requests
                    assert batch.generation_requests[0].is_dummy_request
                executor._enqueue_responses.assert_called_once()
                assert executor._enqueue_responses.call_args.args[0][0][0] == 7
                assert not executor._pending_response_terminations
            else:
                assert batch.context_requests == [request]
                executor.resource_manager.prepare_resources.assert_called_once_with(batch)


@pytest.mark.parametrize("peer_has_work", [False, True])
@pytest.mark.parametrize("missing_padding", [False, True])
def test_phase_idle_connector_owner_joins_ready_peer(
    peer_has_work: bool, missing_padding: bool
) -> None:
    """A phase-idle row can join compute, but an all-idle fleet cannot."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    collective = _OwnerCollective()
    executors = []
    batches = []
    for rank in range(2):
        executor = object.__new__(PyExecutor)
        _configure_recovery_controls(executor)
        executor._enable_remote_tail_adp = True
        executor.model_engine = SimpleNamespace(
            cuda_graph_runner=SimpleNamespace(padding_dummy_requests={0: object()})
        )
        if rank == 1 and missing_padding:
            executor.model_engine.cuda_graph_runner.padding_dummy_requests.clear()
        executor.kv_connector_manager = _manager(rank)
        executor.dist.tp_size = 2
        executor.dist.tp_allgather.side_effect = partial(collective.gather, rank)
        executor.dist.tp_allgather_int64.side_effect = partial(collective.gather_int64, rank)
        batch = ScheduledRequests()
        if rank == 0 and peer_has_work:
            batch.context_requests_last_chunk = [_request(10)]
        else:
            batch.is_attention_dp_phase_idle = True
        # The owner is restoring a request excluded from this iteration's phase.
        # It must not wait for the restore before joining a ready peer's forward.
        executor._kv_connector_prepare_batch = MagicMock(
            side_effect=mock_target(
                "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._kv_connector_prepare_batch",
                bound=True,
            )(lambda scheduled_batch: DEFAULT),
            return_value=[_request(20 + rank)],
        )
        executors.append(executor)
        batches.append(batch)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(e._kv_connector_start_batch, b) for e, b in zip(executors, batches)]
        if missing_padding:
            for future in futures:
                with pytest.raises(RuntimeError, match="ADP owner 1:.*reserved CUDA graph padding"):
                    future.result(timeout=10)
            assert all(executor._kv_connector_failed for executor in executors)
            return
        results = [future.result(timeout=10) for future in futures]
    assert results == [(peer_has_work, peer_has_work), (peer_has_work, False)]
    for executor in executors:
        executor.dist.tp_allgather_int64.assert_called_once()


# ---------------------------------------------------------------------------
# Failed prefix loads handed back for a restart (reports_failed_loads).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("adp", [True, False], ids=["adp", "single_rank"])
def test_failed_sync_load_restarts_the_request_and_pads_the_batch(
    exit_stack: ExitStack, adp: bool
) -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    manager = _failed_load_manager(adp=adp, stack=exit_stack)
    req = _request(7)
    assert manager.get_num_new_matched_tokens(req, 0) == 4
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [req]
    manager.set_scheduler_output(SchedulerOutput())
    manager.worker.take_failed_load_requests.return_value = {7}

    executor = object.__new__(PyExecutor)
    _configure_recovery_controls(executor)
    executor.kv_connector_manager = manager
    executor.kv_cache_manager = MagicMock(spec=KVCacheManagerV2, tokens_per_block=4)
    executor.resource_manager = MagicMock()
    executor.resource_manager.get_resource_manager.return_value = None
    padded = []
    executor._pad_empty_attention_dp_batch = mock_target(
        "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._pad_empty_attention_dp_batch",
        bound=True,
    )(lambda scheduled_batch: padded.append(scheduled_batch.batch_size))
    if not adp:
        executor.enable_attention_dp = False
        executor._can_queue = MagicMock(
            side_effect=mock_target(
                "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._can_queue", bound=True
            )(lambda scheduled_batch: DEFAULT),
            return_value=(False, False),
        )

    with patch("torch.cuda.current_stream"):
        assert executor._kv_connector_start_batch(batch) == (False, False)

    # The request leaves the batch, loses its saves and allocation, and is admitted again.
    assert batch.context_requests == []
    executor.kv_cache_manager.drop_context_allocation.assert_called_once_with(req)
    manager.worker.drop_bound_saves.assert_called_with([7])
    manager.worker.start_load_kv.assert_called_once()
    assert manager.should_add_sequence(req)
    assert not executor._kv_connector_failed
    # Under attention DP the emptied batch is padded so peers keep running.
    assert padded == ([0] if adp else [])


def test_failed_async_load_restarts_the_parked_request(
    forbid_connector_collectives: None,
) -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    manager = _failed_load_manager(offer=(4, True))
    req = _request(8)
    assert manager.get_num_new_matched_tokens(req, 0) == 4
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [req]
    manager.take_scheduled_requests_pending_load(batch)
    assert batch.batch_size == 0
    assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    manager.worker.get_finished.return_value = ([], [8])
    manager.worker.take_failed_async_load_requests.return_value = {8}

    executor = object.__new__(PyExecutor)
    _configure_recovery_controls(executor)
    executor.kv_connector_manager = manager
    executor.kv_cache_manager = MagicMock(spec=KVCacheManagerV2, tokens_per_block=4)
    spec_manager = MagicMock()
    executor.resource_manager = MagicMock()
    executor.resource_manager.get_resource_manager.return_value = spec_manager

    executor._kv_connector_terminate_requests(synchronize=False)

    executor.kv_cache_manager.drop_context_allocation.assert_called_once_with(req)
    spec_manager.free_resources.assert_called_once_with(req)
    manager.worker.drop_bound_saves.assert_called_once_with([8])
    assert req.state == LlmRequestState.CONTEXT_INIT
    # It is queried again, not treated as loaded.
    assert manager.should_add_sequence(req)
    assert not manager.has_pending_transfers(8)


def test_failed_async_load_in_adp_recovery_loop_is_not_resumed(
    forbid_connector_collectives: None,
) -> None:
    """A parked request restarted mid-recovery stays out of the batch it left."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    manager = _failed_load_manager(offer=(4, True))
    failed, ready = _request(10), _request(11)
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [failed, ready]
    cache = MagicMock(spec=KVCacheManagerV2, tokens_per_block=4)
    cache.get_page_indices_by_layer_group.return_value = [[5, 6]]
    for req in batch.context_requests:
        manager.get_num_new_matched_tokens(req, 0)
        req.context_current_position = 4
        req.context_remaining_length = 4
        req.context_chunk_size = 4
        manager.update_state_after_alloc(req, [5, 6])

    manager.build_scheduler_output(batch, cache)
    manager.handle_metadata()
    executor = object.__new__(PyExecutor)
    _configure_recovery_controls(executor)
    executor.kv_connector_manager = manager
    executor.kv_cache_manager = cache
    executor.kv_cache_transceiver = None
    executor.active_requests = [failed, ready]
    executor.expected_num_active_requests = 2
    # No sequence slot is left for a padding dummy.
    executor.max_num_active_requests = 2
    executor._count_schedulable_active_requests = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._count_schedulable_active_requests",
            bound=True,
        )(lambda: DEFAULT),
        return_value=0,
    )
    executor._should_skip_dummy_for_benchmark_disagg = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._should_skip_dummy_for_benchmark_disagg",
            bound=True,
        )(lambda num_schedulable_requests: DEFAULT),
        return_value=False,
    )
    executor._has_adp_dummy_kv_capacity = MagicMock(
        side_effect=mock_target(
            "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._has_adp_dummy_kv_capacity",
            bound=True,
        )(lambda token_nums, draft_reserve=None: DEFAULT),
        return_value=False,
    )
    executor.resource_manager = MagicMock()
    executor.resource_manager.get_resource_manager.return_value = None
    executor.resource_manager.prepare_resources.side_effect = AssertionError("double allocation")
    manager.worker.get_finished.side_effect = [([], []), ([], [10]), ([], [11])]
    manager.worker.take_failed_async_load_requests.side_effect = [set(), {10}, set()]

    with (
        patch("torch.cuda.current_stream"),
        patch("tensorrt_llm._torch.pyexecutor.py_executor.time.sleep") as sleep,
    ):
        executor._kv_connector_start_batch(batch)

    assert batch.context_requests == [ready]
    assert failed.state == LlmRequestState.CONTEXT_INIT
    assert manager.should_add_sequence(failed)
    assert not manager.should_add_sequence(ready)
    cache.drop_context_allocation.assert_called_once_with(failed)
    manager.worker.drop_bound_saves.assert_called_once_with([10])
    assert manager.worker.start_load_kv.call_count == 2
    executor.resource_manager.prepare_resources.assert_not_called()
    assert sleep.call_count == 2
    assert not executor._kv_connector_failed
    compute_plan = manager.scheduler.build_connector_meta.call_args.args[0]
    assert [req.request_id for req in compute_plan.new_requests] == [11]


@pytest.mark.parametrize("pad_ok", [False, True])
def test_restart_of_the_only_parked_request_ends_the_wait(
    forbid_connector_collectives: None, pad_ok: bool
) -> None:
    """Nothing is left to wait for once the only parked request restarts."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    manager = _failed_load_manager(offer=(4, True))
    req = _request(10)
    manager.get_num_new_matched_tokens(req, 0)
    manager.update_state_after_alloc(req, [5, 6])
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [req]
    cache = MagicMock(spec=KVCacheManagerV2, tokens_per_block=4)
    cache.get_page_indices_by_layer_group.return_value = [[5, 6]]
    manager.build_scheduler_output(batch, cache)

    executor = object.__new__(PyExecutor)
    _configure_recovery_controls(executor)
    executor.kv_connector_manager = manager
    executor.kv_cache_manager = cache
    executor.resource_manager = MagicMock()
    executor.resource_manager.get_resource_manager.return_value = None
    dummy = _request(999, dummy=True)
    pad_calls = 0

    @mock_target(
        "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._pad_empty_attention_dp_batch",
        bound=True,
    )
    def pad(scheduled_batch: ScheduledRequests) -> None:
        # Padding fails while the parked request holds its pages.
        nonlocal pad_calls
        pad_calls += 1
        assert scheduled_batch.batch_size == 0
        if pad_calls > 1 and pad_ok:
            scheduled_batch.generation_requests.append(dummy)

    executor._pad_empty_attention_dp_batch = pad
    manager.worker.get_finished.return_value = ([], [10])
    manager.worker.take_failed_async_load_requests.side_effect = [{10}]

    with (
        patch("torch.cuda.current_stream"),
        patch("tensorrt_llm._torch.pyexecutor.py_executor.time.sleep") as sleep,
    ):
        result = executor._kv_connector_start_batch(batch)

    assert result == (pad_ok, pad_ok)
    sleep.assert_not_called()
    assert pad_calls == 2
    assert batch.context_requests == []
    assert batch.generation_requests == ([dummy] if pad_ok else [])
    cache.drop_context_allocation.assert_called_once_with(req)
    assert req.state == LlmRequestState.CONTEXT_INIT
    assert manager.should_add_sequence(req)
    assert not executor._kv_connector_failed
    if pad_ok:
        executor.resource_manager.prepare_resources.assert_called_once_with(
            batch, publish_connector_output=False
        )
    else:
        executor.resource_manager.prepare_resources.assert_not_called()


def test_failed_load_report_under_tp_is_fatal(exit_stack: ExitStack) -> None:
    manager = _failed_load_manager(adp=False, stack=exit_stack, world_size=2)
    manager.worker.take_failed_load_requests.return_value = {7}
    with pytest.raises(RuntimeError, match="tensor-parallel"):
        manager.take_failed_load_requests()
    manager.worker.take_failed_async_load_requests.return_value = {8}
    with pytest.raises(RuntimeError, match="tensor-parallel"):
        manager.pop_failed_async_loads()


def test_failed_async_load_still_pending_is_fatal(forbid_connector_collectives: None) -> None:
    """The pages of a load the worker has not finished may still be written."""
    manager = _failed_load_manager(offer=(4, True))
    req = _request(8)
    manager.get_num_new_matched_tokens(req, 0)
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [req]
    manager.take_scheduled_requests_pending_load(batch)
    assert manager.get_finished() == []
    assert manager.has_pending_transfers(8)
    manager.worker.take_failed_async_load_requests.return_value = {8}

    with pytest.raises(RuntimeError, match="not reported finished"):
        manager.pop_failed_async_loads()
    assert manager.has_pending_transfers(8)


def test_failed_async_load_reported_after_its_finish_is_fatal(
    forbid_connector_collectives: None,
) -> None:
    """A failure reported after the finish is fatal: the request may already be scheduled."""
    manager = _failed_load_manager(offer=(4, True))
    req = _request(8)
    manager.get_num_new_matched_tokens(req, 0)
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [req]
    manager.take_scheduled_requests_pending_load(batch)
    manager.worker.get_finished.return_value = ([], [8])
    assert manager.get_finished() == []
    assert manager.pop_failed_async_loads() == []
    assert not manager.should_add_sequence(req)

    manager.worker.get_finished.return_value = ([], [])
    assert manager.get_finished() == []
    manager.worker.take_failed_async_load_requests.return_value = {8}
    with pytest.raises(RuntimeError, match="earlier get_finished returned them as finished"):
        manager.pop_failed_async_loads()
    assert 8 in manager.finished_async_loading_requests


def test_loads_of_a_skipped_forward_are_waited_on_every_layer() -> None:
    """A skipped forward still waits for every started layer load and then the stream.

    Otherwise a later skip could free pages the worker is still writing.
    """
    manager = _manager()
    manager.register_load_layers([0, 1, 2])
    stream = MagicMock()
    # One log for both checks the stream synchronizes after every layer.
    events: list[tuple] = []
    manager.worker.wait_for_layer_load.side_effect = lambda layer_idx, s: events.append(
        ("wait", layer_idx, s)
    )
    stream.synchronize.side_effect = lambda: events.append(("synchronize",))

    manager.finish_loads_of_skipped_forward(stream)
    assert events == []

    # A forward that ran already waited in its layer hooks.
    manager.mark_loads_started()
    manager.mark_loads_waited()
    manager.finish_loads_of_skipped_forward(stream)
    assert events == []

    manager.mark_loads_started()
    manager.finish_loads_of_skipped_forward(stream)
    expected = [("wait", 0, stream), ("wait", 1, stream), ("wait", 2, stream), ("synchronize",)]
    assert events == expected

    manager.finish_loads_of_skipped_forward(stream)
    assert events == expected
