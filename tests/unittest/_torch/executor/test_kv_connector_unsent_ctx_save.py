# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A connector save of a context-only request the transceiver never sent keeps the request's state (crash guard).

Without the guard, ``start_transfer`` moves such a request (cancelled, or finished on a stop token during prefill,
so it has no context phase params) to DISAGG_CONTEXT_TRANS_IN_PROGRESS, and C++ ``createResult`` then fails on the
missing params when its response is built. The pages must stay pinned for the saves either way.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.disaggregation.orchestration.transfer_manager import AsyncTransferManager
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import KvCacheConnectorManager
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

pytestmark = pytest.mark.cpu_only


def _executor(transceiver=True, guard=True) -> PyExecutor:
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = Mock(spec=KvCacheConnectorManager)
    executor.kv_connector_manager.has_outstanding_save.return_value = False
    executor.kv_connector_manager.request_finished.return_value = (
        True  # saves emitted: pin the pages
    )
    executor.kv_cache_manager = Mock()
    executor.kv_cache_transceiver = Mock() if transceiver else None
    executor._unsent_ctx_save_guard = guard
    executor.async_transfer_manager = AsyncTransferManager(
        SimpleNamespace(resource_managers={}), should_store_blocks=False
    )
    return executor


def _request(
    request_id=7, *, context_only=True, params=None, state=LlmRequestState.GENERATION_COMPLETE
):
    return SimpleNamespace(
        request_id=request_id,
        py_request_id=request_id,
        is_context_only_request=context_only,
        context_phase_params=params,
        state=state,
    )


def test_unsent_context_only_request_keeps_its_state_and_stays_pinned():
    executor, req = _executor(), _request()
    executor._start_connector_async_save(req)
    assert req.state == LlmRequestState.GENERATION_COMPLETE
    assert (
        7 in executor.async_transfer_manager.requests_in_transfer()
    )  # pinned until the saves land
    # The last save landing releases it like any connector claim.
    assert executor.async_transfer_manager.end_transfer(req) is True
    assert 7 not in executor.async_transfer_manager.requests_in_transfer()


def test_sent_request_keeps_the_transfer_state():
    executor = _executor()
    sent = _request(params=SimpleNamespace(first_gen_tokens=[1]))
    executor._start_connector_async_save(sent)
    assert sent.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
    in_flight = _request(8, state=LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS)
    executor._start_connector_async_save(in_flight)
    assert in_flight.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS


@pytest.mark.parametrize(
    "transceiver, context_only, guard",
    [(False, True, True), (True, False, True), (True, True, False)],
)
def test_other_requests_and_guard_off_keep_the_old_behaviour(transceiver, context_only, guard):
    executor = _executor(transceiver=transceiver, guard=guard)
    req = _request(context_only=context_only)
    executor._start_connector_async_save(req)
    assert req.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
    assert 7 in executor.async_transfer_manager.requests_in_transfer()


def test_no_save_no_pin_no_state_change():
    executor = _executor()
    executor.kv_connector_manager.request_finished.return_value = False
    req = _request()
    executor._start_connector_async_save(req)
    assert req.state == LlmRequestState.GENERATION_COMPLETE
    assert executor.async_transfer_manager.requests_in_transfer() == {}
