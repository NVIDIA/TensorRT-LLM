# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host scheduling invariants for high concurrency generation."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tensorrt_llm._torch.pyexecutor import request_delivery
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.request_delivery import RankZeroIOGate, ResponseChannel
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.llmapi.llm_args import ExecutorRuntimeConfig, TorchLlmArgs

pytestmark = pytest.mark.cpu_only


def test_executor_runtime_config() -> None:
    assert TorchLlmArgs.model_fields["executor_runtime_config"].default is None
    config = ExecutorRuntimeConfig()
    assert not any(config.model_dump().values())
    assert ExecutorRuntimeConfig(rank0_io_gate_ms=30).rank0_io_gate_ms == 30
    for invalid in ({"rank0_io_gate_ms": -1}, {"rank0_io_gate_ms": 31}, {"typo": True}):
        with pytest.raises(ValidationError):
            ExecutorRuntimeConfig.model_validate(invalid)


def test_stagger_strided_ids_and_first_content() -> None:
    executor = object.__new__(PyExecutor)
    executor.stream_interval = 20
    executor.first_content_emit_iters = 2
    executor._stagger_stream_interval = True
    request = SimpleNamespace(streaming=True, is_finished=False, py_decoding_iter=1)
    assert not executor._should_emit_response(request, emit_first_iter=False)
    request.py_decoding_iter = 2
    assert executor._should_emit_response(request)
    counts = [0] * 20
    for index in range(512):
        request.py_request_id = index * 16 + 3
        emitted = 0
        for step in range(20):
            request.py_decoding_iter = step + 3
            emit = executor._should_emit_response(request)
            emitted += emit
            counts[step] += emit
        assert emitted == 1
    assert sum(counts) == 512 and max(counts) < 40
    assert executor._should_emit_response(request, first_gen_emit=True)
    request.streaming = False
    request.py_decoding_iter = 20
    assert executor._should_emit_response(request)
    request.py_decoding_iter = 21
    assert not executor._should_emit_response(request)
    request.is_finished = True
    assert executor._should_emit_response(request)


def test_stage_without_intake_and_flush_on_idle() -> None:
    executor = object.__new__(PyExecutor)
    executor._stage_responses_enabled = True
    executor._response_channel = ResponseChannel()
    executor._staged_request_id_releases = []
    executor.active_requests = [object()]
    executor._start_response_staging_iteration()
    assert executor._stage_responses and not executor.client_io_during_gpu_wait
    response = object()
    executor._staged_responses = [(3, response, None)]
    executor._staged_at = executor._loop_iteration
    executor.active_requests.clear()
    executor._start_response_staging_iteration()
    assert executor._response_channel.responses == {3: [response]}
    assert not executor._staged_responses


@pytest.mark.parametrize(
    "reason", ["cancel", "client_cancel", "transfer_cancel", "shutdown", "loop_exit"]
)
def test_gate_wakes_all_waiters(monkeypatch: pytest.MonkeyPatch, reason: str) -> None:
    executor = object.__new__(PyExecutor)
    executor.active_requests = [object()]
    executor.previous_batch = object()
    executor.is_shutdown = False
    cancelled = []
    executor.executor_request_queue = SimpleNamespace(
        enqueue_cancel_request=cancelled.append,
        enqueue_context_transfer_cancel=cancelled.append,
        can_enqueue_cancellation=lambda: True,
    )
    gate = executor._r0_io_gate = RankZeroIOGate(30)
    monkeypatch.setattr(request_delivery, "time", SimpleNamespace(monotonic=lambda: 0.0))
    arrived = threading.Event()
    entered = []
    wait = gate._condition.wait

    def observe(timeout: float) -> bool:
        # The condition lock serializes arrivals. Use a long protective timeout
        # so the test distinguishes notification from a deadline.
        entered.append(timeout)
        if len(entered) == 4:
            arrived.set()
        return wait(5)

    monkeypatch.setattr(gate._condition, "wait", observe)
    with ThreadPoolExecutor(max_workers=4) as pool:
        gate.defer()
        futures = [pool.submit(executor.wait_for_r0_io_window) for _ in range(4)]
        try:
            assert arrived.wait(2)
            if reason == "loop_exit":
                # A loop that exits during a launch must open the gate even
                # before the rest of the cleanup runs.
                def exit_loop() -> None:
                    raise SystemExit

                executor.event_loop = exit_loop
                executor._uses_torch_compile = False
                executor.is_warmup = True
                executor.garbage_collection_gen0_threshold = None
                executor.enable_batch_waiting = False
                executor._executor_loop_cleanup = lambda: None
                executor._release_memory_monitor = lambda: None
                with pytest.raises(SystemExit):
                    executor._event_loop_wrapper()
            elif reason == "shutdown":
                request_delivery.mark_shutdown(executor, ResponseChannel())
                assert executor.is_shutdown
            elif reason == "transfer_cancel":
                executor._cancel_context_transfer(42)
                assert cancelled == [42]
            elif reason == "client_cancel":
                worker = BaseWorker()
                worker.engine = executor
                try:
                    worker._client_id_to_request_id[42] = 101
                    executor.executor_request_queue.enqueue_cancel_request = (
                        lambda request_id, *, expected_client_id: cancelled.append(
                            (request_id, expected_client_id)
                        )
                    )
                    worker.abort_request(42)
                    assert cancelled == [(101, 42)]
                finally:
                    worker.engine = None
            else:
                executor.cancel_request(42)
                assert cancelled == [42]
            for future in futures:
                future.result(timeout=1)
            if reason in ("shutdown", "loop_exit"):
                gate.defer()
                gate.wait()
            assert len(entered) == 4 and all(0 < value <= 0.030 for value in entered)
        finally:
            gate.resume(shutdown=True)
