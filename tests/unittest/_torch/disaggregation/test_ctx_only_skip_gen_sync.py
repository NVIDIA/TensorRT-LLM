# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for TLLM_DISAGG_CTX_ONLY_SKIP_GEN_SYNC on context-only servers."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.disaggregation.orchestration.coordinator import CTX_ONLY_SKIP_GEN_SYNC_ENV
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

pytestmark = pytest.mark.cpu_only


def _executor(monkeypatch, *, role="context", switch="1", tp=1):
    monkeypatch.delenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY", raising=False)
    monkeypatch.delenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", raising=False)
    for key, value in (("TRTLLM_DISAGG_ROLE", role), (CTX_ONLY_SKIP_GEN_SYNC_ENV, switch)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)

    executor = object.__new__(PyExecutor)
    executor.active_requests = []
    executor.canceled_req_ids = []
    executor._is_kv_manager_v2 = True
    executor.disable_overlap_scheduler = False
    executor.dist = Mock(rank=0, cp_size=2, tp_size=tp, pp_size=1, world_size=2 * tp)
    executor.dist.cp_allgather.return_value = [[], []]
    executor.dist.tp_cp_allgather.return_value = [[] for _ in range(2 * tp)]
    transceiver = Mock(can_admit_ctx_requests=True, kv_transfer_timeout_ms=None)
    transceiver.consumes_transfer_buffer = False
    transceiver.supports_idle_request_cancellation.return_value = False
    transceiver.has_pending_gen_receives.return_value = False
    transceiver.check_gen_transfer_status.return_value = SimpleNamespace(cancelled_requests=[])
    executor.kv_cache_transceiver = transceiver
    return executor


@pytest.mark.parametrize(
    "role, switch, tp, expected",
    [
        ("context", None, 1, "cp_allgather"),
        ("context", "0", 2, "tp_cp_allgather"),
        ("generation", "1", 1, "cp_allgather"),
        (None, "1", 1, "cp_allgather"),
        ("context", "1", 2, None),
    ],
)
def test_idle_generation_sync_depends_on_server_role_and_switch(
    monkeypatch, role, switch, tp, expected
):
    executor = _executor(monkeypatch, role=role, switch=switch, tp=tp)
    executor.disagg.poll_gen_transfers()
    assert executor.disagg.align_gen_admission_across_cp([]) == []
    assert executor.disagg.requires_gen_cancellation_consensus == (expected is not None)
    poll = executor.kv_cache_transceiver.check_gen_transfer_status
    if expected is None:
        poll.assert_not_called()
        assert not executor.dist.method_calls
    else:
        poll.assert_called_once_with(0)
        getattr(executor.dist, expected).assert_called_once_with([], small_payload=True)


def test_context_role_override_disables_idle_sync(monkeypatch):
    executor = _executor(monkeypatch, role="generation")
    executor.llm_args = SimpleNamespace(env_overrides={"TRTLLM_DISAGG_ROLE": "ctx0"})
    executor.disagg.poll_gen_transfers()
    executor.kv_cache_transceiver.check_gen_transfer_status.assert_not_called()
    assert not executor.dist.method_calls


def test_misrouted_generation_request_fails_without_stopping_context_work(monkeypatch):
    executor = _executor(monkeypatch)
    executor.model_engine = SimpleNamespace()
    executor.kv_cache_manager = SimpleNamespace(validate_completion_capacity=Mock())
    executor._handle_errors = Mock()
    executor._mm_encoder_item_scheduling_enabled = False
    executor._validate_token_id_range = Mock()
    executor._validate_embedding_bias = Mock()
    executor._validate_request_budget = Mock()
    executor.sampler = Mock()
    request = SimpleNamespace(
        raise_if_validation_failed=Mock(),
        is_generation_only_request=True,
        child_requests=[],
        kv_cache_retention_config=None,
        py_disaggregated_params=None,
        sampling_config=None,
    )
    assert executor._respond_if_invalid(request, set())
    message = executor._handle_errors.call_args.args[0]
    assert CTX_ONLY_SKIP_GEN_SYNC_ENV in message
    executor._handle_errors.assert_called_once_with(
        message, requests=[request], charge_budget=False
    )
    context = SimpleNamespace(**vars(request))
    context.is_generation_only_request = False
    context.is_context_only_request = True
    assert not executor._respond_if_invalid(context, set())
    executor.kv_cache_manager.validate_completion_capacity.assert_called_once_with(context)
    executor.sampler.validate_request.assert_called_once_with(context)
    assert not executor.dist.method_calls


def test_context_only_server_rejects_generation_admission(monkeypatch):
    executor = _executor(monkeypatch)
    with pytest.raises(RuntimeError, match=CTX_ONLY_SKIP_GEN_SYNC_ENV):
        executor.disagg.align_gen_admission_across_cp([SimpleNamespace(py_request_id=7)])
    with pytest.raises(RuntimeError, match=CTX_ONLY_SKIP_GEN_SYNC_ENV):
        executor.disagg.receive_gen_init([SimpleNamespace(py_request_id=7)])
    assert not executor.dist.method_calls


@pytest.mark.parametrize(
    "stage", ["registration", "start_failure", "session", "deferred", "cancellation", "unpublished"]
)
def test_context_only_server_rejects_pending_receives(monkeypatch, stage):
    executor = _executor(monkeypatch)
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._recv_reqs = {}
    transceiver._recv_sessions = {}
    transceiver._dist = executor.dist
    executor.kv_cache_transceiver = transceiver
    executor.disagg.poll_gen_transfers()
    if stage == "unpublished":
        executor.disagg._unpublished_gen_receives[3] = Mock()
    elif stage == "registration":
        transceiver._pending_rank_info_admissions = {3: (Mock(), None)}
    elif stage == "start_failure":
        transceiver._rank_info_start_failures = {3: Mock()}
    elif stage == "session":
        transceiver._recv_sessions = {3: Mock()}
    elif stage == "cancellation":
        transceiver._receive_cancellation_intents = {3: False}
    else:
        transceiver.set_gen_deferred_receives(1)
    with pytest.raises(RuntimeError, match="generation receive"):
        executor.disagg.poll_gen_transfers()
    assert not executor.dist.method_calls
