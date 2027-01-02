# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cancelling a context-only request mid-prefill under a KV-moving connector.

The cancellation hands the partly filled pages to the connector, whose save
moves the request into a context transmission state. ``LlmRequest::createResult``
reads ``ContextPhaseParams`` in that state, and a request cancelled before its
KV transfer was set up has none. The cancel-path guard must turn that into a
CANCELLED response while the pages stay pinned until the save ends.
"""

from types import SimpleNamespace
from unittest.mock import ANY, Mock

import pytest

from tensorrt_llm._torch.disaggregation.orchestration.transfer_manager import AsyncTransferManager
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import KvCacheConnectorManager
from tensorrt_llm._torch.pyexecutor.llm_request import (
    LlmRequest,
    LlmRequestState,
    LlmResponse,
    SamplingConfig,
)
from tensorrt_llm._torch.pyexecutor.perf_metrics_manager import PerfMetricsManager
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.bindings.internal.batch_manager import LlmRequestType

pytestmark = pytest.mark.cpu_only

BLOCK_ID = 7
PY_EXECUTOR = "tensorrt_llm._torch.pyexecutor.py_executor"


def _ctx_only_request(streaming=False):
    """A real context-only request that has prefilled one of several chunks."""
    request = LlmRequest(
        request_id=11,
        max_new_tokens=8,
        input_tokens=list(range(64)),
        sampling_config=SamplingConfig(1),
        is_streaming=streaming,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
    )
    request.context_current_position = 16
    assert request.context_phase_params is None
    return request


def _executor():
    """A minimal context executor whose connector saves every finished request."""
    executor = object.__new__(PyExecutor)
    executor.enable_attention_dp = False
    executor.dist = SimpleNamespace(
        rank=0,
        world_size=1,
        tp_size=1,
        pp_size=1,
        cp_size=1,
        mapping=SimpleNamespace(tp_rank=0, enable_attention_dp=False),
    )
    connector = Mock(spec=KvCacheConnectorManager)
    connector.capacity_only = False
    connector.defer_load_termination.return_value = False
    connector.has_outstanding_save.return_value = False
    connector.has_pending_transfers.return_value = False
    connector.request_finished.return_value = True
    executor.kv_connector_manager = connector
    kv_cache_manager = Mock()
    kv_cache_manager.get_cache_indices.return_value = [1, 2, 3]
    kv_cache_manager.store_blocks_for_reuse.return_value = BLOCK_ID
    kv_cache_manager.is_preemption_pending.return_value = False
    executor.kv_cache_manager = kv_cache_manager
    executor._is_kv_manager_v2 = True
    executor.kv_cache_transceiver = None
    resource_manager = SimpleNamespace(
        resource_managers={
            ResourceManagerType.KV_CACHE_MANAGER: kv_cache_manager,
            ResourceManagerType.SEQ_SLOT_MANAGER: Mock(),
        }
    )
    executor.async_transfer_manager = AsyncTransferManager(resource_manager)
    executor.waiting_queue = Mock()
    executor.canceled_req_ids = []
    executor.active_requests = []
    executor._is_preemption_pending = lambda request: False
    # _handle_responses
    executor.perf_manager = PerfMetricsManager(enabled=False)
    executor.iter_counter = 0
    executor.stream_interval = 1
    executor.first_content_emit_iters = 0
    executor.disable_overlap_scheduler = False
    executor.force_terminate_ctx_for_partial_reuse = False
    executor._disagg_coordinator = SimpleNamespace(
        fail_timed_out=lambda requests: None,
        inflight_cancel_active=lambda: False,
        request_cancellation=lambda request: False,
    )
    enqueued: list[tuple[int, LlmResponse]] = []
    executor._enqueue_responses = enqueued.extend
    executor._disagg_pp_termination_handler = None
    executor._do_terminate_request = Mock()
    return executor, enqueued


@pytest.mark.parametrize(
    "case",
    [
        "local",
        "no_attention_dp",
        "cp",
        "pp",
        "group",
        "child",
        "device",
        "fatal",
        "pinned_send",
        "unpinned",
    ],
)
def test_a_response_that_cannot_be_built_fails_only_its_request(monkeypatch, case):
    executor, enqueued = _executor()
    request = _ctx_only_request()
    tokens = dict(max_new_tokens=8, input_tokens=[1], sampling_config=SamplingConfig(1))
    other = LlmRequest(request_id=12, is_streaming=True, **tokens)
    executor.active_requests = [request, other]
    executor.canceled_req_ids = [request.py_request_id]
    executor._handle_canceled_requests()

    def create(req, cache, **_):
        if req is request:
            raise RuntimeError("no result" + (": illegal memory access" if case == "fatal" else ""))
        return Mock()

    monkeypatch.setattr(executor, "_create_request_response", create)
    executor.enable_attention_dp = case != "no_attention_dp"
    executor.dist.cp_size, executor.dist.pp_size = int(case == "cp") + 1, int(case == "pp") + 1
    request.child_requests = [Mock()] if case == "group" else []
    monkeypatch.setattr(LlmRequest, "is_child", property(lambda req: case == "child"))
    if case == "device":
        monkeypatch.setattr(f"{PY_EXECUTOR}.torch.AcceleratorError", RuntimeError, raising=False)
    if case == "pinned_send":
        executor.kv_cache_transceiver = Mock()
        monkeypatch.setattr(executor, "_transfer_owns_request_blocks", lambda req: False)
    if case in ("no_attention_dp", "cp", "pp", "group", "child", "device", "fatal", "pinned_send"):
        # A request its peers share, one of a sequence group, a device error
        # (which poisons every later step), or a pinned context send still
        # waiting for its generation peer cannot be retired by one rank.
        with pytest.raises(RuntimeError, match="no result"):
            executor._handle_responses()
        assert enqueued == []
        return
    unpinned = case == "unpinned"
    monkeypatch.setattr(executor, "_transfer_owns_request_blocks", lambda req: unpinned)

    executor._handle_responses()

    assert [rid for rid, _ in enqueued] == ([] if unpinned else [request.py_request_id]) + [12]
    assert unpinned or enqueued[0][1].has_error()
    # Retired, or kept and parked, without a free: the save still reads the pages.
    assert executor.active_requests == ([request, other] if unpinned else [other])
    assert (id(request) in executor._held_transfer_failures()) is unpinned
    if unpinned:  # a later pass that could build the response still emits nothing for it
        monkeypatch.setattr(executor, "_create_request_response", lambda req, cache, **_: Mock())
        executor._handle_responses()
        assert {rid for rid, _ in enqueued} == {12} and executor.active_requests == [request, other]
    executor._do_terminate_request.assert_not_called()
    executor.kv_cache_manager.unpin_blocks_by_id.assert_not_called()
    assert executor.async_transfer_manager.end_transfer(request) is True
    executor.kv_cache_manager.unpin_blocks_by_id.assert_called_once_with(BLOCK_ID)
    if unpinned:  # once the transfer lets go, the sweep applies the parked failure
        monkeypatch.setattr(executor, "_transfer_owns_request_blocks", lambda req: False)
        monkeypatch.setattr(executor, "_handle_errors", handle := Mock())
        executor._sweep_transfer_held_failures()
        handle.assert_called_once_with(ANY, requests=[request], charge_budget=False)
        assert "no result" in handle.call_args.args[0] and not executor._held_transfer_failures()


@pytest.mark.parametrize(
    ("in_flight", "moves", "saves"),
    [(True, False, False), (True, True, False), (False, True, False), (False, True, True)],
)
def test_a_failed_response_of_an_unfinished_request(monkeypatch, in_flight, moves, saves):
    """With a send in flight, the send is cancelled and the failure parked with the state and
    pages untouched, unless a KV-moving connector is attached: a later retirement would skip its
    save handoff, so the error propagates. With none, the request completes with an error
    response and its pages go to the connector first: a save it takes holds them until it ends,
    else the request retires."""
    executor, enqueued = _executor()
    executor.enable_attention_dp = True
    connector = executor.kv_connector_manager
    connector.capacity_only = not moves
    connector.request_finished.return_value = saves
    request = _ctx_only_request(streaming=True)
    tokens = dict(max_new_tokens=8, input_tokens=[1], sampling_config=SamplingConfig(1))
    other = LlmRequest(request_id=12, is_streaming=True, **tokens)
    executor.active_requests = [request, other]
    cancelled = []
    executor._disagg_coordinator.request_cancellation = cancelled.append
    monkeypatch.setattr(executor, "_transfer_owns_request_blocks", lambda req: in_flight)
    if not saves:
        monkeypatch.setattr(executor, "_terminate_requests", terminate := Mock())

    def create(req, cache, **_):
        if req is request:
            raise RuntimeError("no result")
        return Mock()

    monkeypatch.setattr(executor, "_create_request_response", create)
    state = request.state

    if in_flight and moves:
        with pytest.raises(RuntimeError, match="no result"):
            executor._handle_responses()
        assert (cancelled, enqueued, request.state) == ([], [], state)
        connector.request_finished.assert_not_called()
        terminate.assert_not_called()
        return

    executor._handle_responses()

    assert cancelled == ([request] if in_flight else [])
    assert [rid for rid, _ in enqueued] == ([] if in_flight else [11]) + [12]
    assert executor.active_requests == ([request, other] if in_flight else [other])
    executor.kv_cache_manager.unpin_blocks_by_id.assert_not_called()
    assert connector.request_finished.called is not in_flight
    if saves:
        # Dropped from the active set without a free; the pages are released only when
        # the save ends.
        assert enqueued[0][1].has_error()
        assert request.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
        executor._do_terminate_request.assert_not_called()
        assert executor.async_transfer_manager.end_transfer(request) is True
        executor.kv_cache_manager.unpin_blocks_by_id.assert_called_once_with(BLOCK_ID)
        return
    terminate.assert_called_once_with([] if in_flight else [request])
    if not in_flight:
        assert request.state == LlmRequestState.GENERATION_COMPLETE and enqueued[0][1].has_error()
        return
    assert request.state == state
    monkeypatch.setattr(executor, "_transfer_owns_request_blocks", lambda req: False)
    monkeypatch.setattr(executor, "_handle_errors", handle := Mock())
    executor._sweep_transfer_held_failures()
    handle.assert_called_once_with(ANY, requests=[request], charge_budget=False)


def test_cancel_mid_prefill_emits_a_cancelled_response_and_holds_the_pages():
    executor, enqueued = _executor()
    request = _ctx_only_request()
    executor.active_requests = [request]
    executor.canceled_req_ids = [request.py_request_id]

    executor._handle_canceled_requests()
    assert request.is_finished and request.context_phase_params is not None
    assert request.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
    returned = executor._handle_responses()

    assert [req_id for req_id, _ in enqueued] == [request.py_request_id]
    response = enqueued[0][1]
    assert not response.has_error()
    assert response.result is not None
    result = response.result.get_result()
    assert result is not None
    assert result.is_final
    assert list(result.finish_reasons) == [FinishReason.CANCELLED]
    # Dropped from the active set without a free: the save still reads the pages.
    assert executor.active_requests == [] and request not in returned
    executor._do_terminate_request.assert_not_called()
    executor.kv_cache_manager.unpin_blocks_by_id.assert_not_called()
    # The connector's save ends; only now are the pages unpinned.
    assert executor.async_transfer_manager.end_transfer(request) is True
    executor.kv_cache_manager.unpin_blocks_by_id.assert_called_once_with(BLOCK_ID)
    assert request.state == LlmRequestState.DISAGG_CONTEXT_COMPLETE


@pytest.mark.parametrize(
    ("enabled", "attention_dp", "overlap", "fatal", "pp_size", "waits"),
    [
        (True, False, True, False, 1, True),
        (True, True, True, False, 1, False),
        (True, False, False, False, 1, False),
        (False, False, True, False, 1, False),
        (True, False, True, True, 1, False),  # a wedged device must not block the teardown
        (True, False, True, False, 2, False),  # pipeline parallelism runs its own loop
    ],
)
def test_release_waits_for_the_device_only_when_enabled_under_overlap_without_attention_dp(
    monkeypatch, enabled, attention_dp, overlap, fatal, pp_size, waits
):
    executor = object.__new__(PyExecutor)
    executor.dist = SimpleNamespace(pp_size=pp_size)
    executor._fatal_error = RuntimeError("fatal") if fatal else None
    executor._wait_device_on_release = enabled
    executor.enable_attention_dp = attention_dp
    executor.disable_overlap_scheduler = not overlap
    synchronize = Mock()
    cuda = "tensorrt_llm._torch.pyexecutor.py_executor.torch.cuda"
    monkeypatch.setattr(f"{cuda}.is_available", lambda: True)
    monkeypatch.setattr(f"{cuda}.is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(f"{cuda}.synchronize", synchronize)
    executor._wait_device_before_release(SimpleNamespace(is_dummy_request=False))
    assert synchronize.called is waits


@pytest.mark.parametrize("enabled", [True, False])
def test_release_waits_for_the_device_before_it_frees_the_request(monkeypatch, enabled):
    executor = object.__new__(PyExecutor)
    executor._fatal_error = None
    executor._wait_device_on_release = enabled
    executor.enable_attention_dp = False
    executor.disable_overlap_scheduler = False
    executor.kv_connector_manager = executor.model_engine = executor.draft_model_engine = None
    executor._prefetched_request_ids = set()
    executor._disagg_coordinator = Mock()
    order = []
    executor.sampler = Mock(release_request=lambda req: order.append("sampler"))
    executor.resource_manager = Mock(free_resources=lambda req: order.append("resources"))
    cuda = "tensorrt_llm._torch.pyexecutor.py_executor.torch.cuda"
    monkeypatch.setattr(f"{cuda}.is_available", lambda: True)
    monkeypatch.setattr(f"{cuda}.is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(f"{cuda}.synchronize", lambda: order.append("sync"))
    request = SimpleNamespace(
        py_request_resources_released=False,
        request_id=1,
        py_request_id=1,
        is_dummy_request=False,
        is_context_only_request=False,
    )
    executor._free_request_resources(request)
    assert order == (["sync"] if enabled else []) + ["sampler", "resources"]
    assert request.py_request_resources_released
