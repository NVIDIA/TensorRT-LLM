# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the peer, leader and postprocessing ends of the streaming wire."""

import asyncio
import gc
import pickle
import struct
import weakref
from contextlib import nullcontext
from queue import Queue
from threading import Event, RLock
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult, PyResult
from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
from tensorrt_llm.executor import worker as worker_module
from tensorrt_llm.executor.base_worker import AwaitResponseHelper, BaseWorker
from tensorrt_llm.executor.packed_postproc import (
    PackedPostprocBucket,
    PackedPostprocDelivery,
    PythonStreamingClients,
    pack_postproc_responses,
    streaming_clients,
)
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.utils import PostprocWorkerConfig
from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocWorker
from tensorrt_llm.llmapi.engine_client.result import GenerationResult
from tensorrt_llm.llmapi.llm_args import ExecutorRuntimeConfig, TorchLlmArgs
from tensorrt_llm.llmapi.utils import ManagedThread
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


def _response(client: int, token: int, final: bool = False) -> LlmResponse:
    snapshot = PyResult(prompt_len=1, max_new_tokens=80, streaming=True, chunk_size=1)
    result = LlmResult(bytes([token]), snapshot.snapshot(beam_width=1), is_final=final)
    result.cached_tokens = 37
    result.spec_dec_totals = (3, 8)
    return LlmResponse(client + 1, client_id=client, result=result)


@pytest.mark.parametrize("native", [False, True])
def test_scan_is_atomic_and_checks_lane_and_length(native: bool) -> None:
    if native:
        from tensorrt_llm import _postproc

        clients = streaming_clients()
        assert isinstance(clients, _postproc.StreamingClients)
    else:
        clients = PythonStreamingClients()
    high = (1 << 64) - 1
    metadata = struct.pack("<QQ", 3, high)
    clients.add(3)
    assert not clients.accepts(metadata, 1, 2)
    clients.add(high)
    assert clients.accepts(metadata, 1, 2)
    assert not clients.accepts(metadata, 0, 2)
    clients.add(4)
    assert not clients.accepts(struct.pack("<QQ", 3, 4), 1, 2)
    assert not clients.accepts(struct.pack("<QQ", 4, 3), 1, 2)
    assert not clients.accepts(metadata[:-1], 1, 2)
    assert not clients.accepts(b"", 0, 1)
    assert not clients.accepts(metadata, 0, 0)
    clients.discard(3)
    assert not clients.accepts(metadata, 1, 2)


def test_large_native_scan_checks_the_last_client() -> None:
    from tensorrt_llm import _postproc

    clients = _postproc.StreamingClients()
    clients.add(3)
    metadata = struct.pack("<Q", 3) * 4095
    assert clients.accepts(metadata + struct.pack("<Q", 3), 1, 2)
    assert not clients.accepts(metadata + struct.pack("<Q", 5), 1, 2)


def test_missing_extension_uses_python_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    import tensorrt_llm

    monkeypatch.delattr(tensorrt_llm, "_postproc", raising=False)
    monkeypatch.setitem(sys.modules, "tensorrt_llm._postproc", None)
    assert isinstance(streaming_clients(), PythonStreamingClients)


def test_export_and_error_remain_visible() -> None:
    exported = _response(5, 1)
    exported.result._py_result._mm_embeddings = [{"handle": "owned"}]
    error = LlmResponse(6, error_msg="aborted", client_id=5)
    records = [(6, exported), (6, error), (8, _response(7, 1, final=True))]
    assert pack_postproc_responses(records, lanes=2) == records


_OUTPUT_STORAGE = {
    "context_logits": "_context_logits",
    "context_prompt_logprob_rows": "context_prompt_logprob_rows",
    "context_prompt_last_logprobs": "context_prompt_last_logprobs",
    "generation_logits": "_generation_logits",
    "log_probs": "_log_probs",
    "cum_log_probs": "_log_probs",
    "first_gen_log_probs": "_first_gen_log_probs",
    "mm_embedding_handles": "_mm_embeddings",
    "additional_context_outputs": "_additional_context_outputs",
    "additional_generation_outputs": "_additional_generation_outputs",
    "encoder_output": "_encoder_output",
    "mrope_position_ids_handle": "_mrope_position_ids",
    "mrope_position_deltas_handle": "_mrope_position_deltas",
}


@pytest.mark.parametrize("field", sorted(set(_OUTPUT_STORAGE.values())))
def test_special_outputs_stay_visible(field: str) -> None:
    assert _OUTPUT_STORAGE.keys() == LlmResult.py_result_properties
    response = _response(3, 1)
    assert response.result is not None
    setattr(response.result._py_result, field, object())
    assert pack_postproc_responses([(4, response)], lanes=2) == [(4, response)]


def test_final_flushes_only_pending_updates_for_its_client() -> None:
    first, other, last = _response(1, 1), _response(3, 2, True), _response(5, 3)
    records = [(2, first), (4, other), (6, last)]
    ordinary, (_, bucket) = pack_postproc_responses(records, lanes=2)
    assert ordinary == (4, other)
    assert isinstance(bucket, PackedPostprocBucket)
    assert [r.client_id for r in bucket.delivery.responses()] == [1, 5]
    final = _response(1, 4, True)
    (_, bucket), ordinary = pack_postproc_responses([(2, first), (2, final)], lanes=2)
    assert isinstance(bucket, PackedPostprocBucket)
    assert ordinary == (2, final)


def test_relay_uses_ordinary_routing() -> None:
    worker = _worker([3])
    worker.postproc_queues[0] = SimpleNamespace(relay=object())
    clients = PythonStreamingClients()
    clients.add(3)
    ((_, bucket),) = pack_postproc_responses([(4, _response(3, 1))], lanes=2)
    batches = [[], []]
    records = list(AwaitResponseHelper(worker)._forward_packed_updates([bucket], batches, clients))
    assert [record.client_id for record in records] == [3]
    assert batches == [[], []]


def test_group_error_inside_a_drain_suppresses_subsequent_packed_updates() -> None:
    channel = ResponseChannel()
    channel.ordered_postproc = True
    error = LlmResponse(6, error_msg="aborted", client_id=5, ends_sequence_group=True)
    records = [(6, error), (6, _response(5, 1)), (8, _response(7, 2))]
    channel.publish(pack_postproc_responses(records, lanes=2))
    actual = channel.await_any(0, is_shutdown=lambda: False)
    assert [item.client_id for item in actual] == [5, 7]
    assert actual[0] is error


def test_unrelated_buckets_stay_packed_after_remote_group_error() -> None:
    channel = ResponseChannel()
    channel.ordered_postproc = True
    error = LlmResponse(6, error_msg="aborted", client_id=5, ends_sequence_group=True)
    channel.publish([(6, error)])
    assert channel.await_any(0, is_shutdown=lambda: False) == [error]
    # Only the remote rank sees retirement. A closed key can persist on rank zero.
    update = _response(7, 1)
    channel.publish(pack_postproc_responses([(8, update)], lanes=2))
    (bucket,) = channel.await_any(0, is_shutdown=lambda: False)
    assert isinstance(bucket, PackedPostprocBucket)
    # A different client reusing the old parent key must reopen that key.
    update.request_id = 6
    channel.publish(pack_postproc_responses([(6, update)], lanes=2))
    (reused,) = channel.await_any(0, is_shutdown=lambda: False)
    assert reused.client_id == 7
    assert 6 not in channel._ended


def _worker(clients: list[int]) -> BaseWorker:
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker._results_lock = RLock()
    worker._refused_client_ids = set()
    worker._wire_request_origins = {}
    worker._client_id_to_request_id = {client: client + 1 for client in clients}
    worker._streaming_clients = streaming_clients()
    worker._results = {}
    for client in clients:
        request = GenerationRequest(
            prompt_token_ids=[1], sampling_params=SamplingParams(max_tokens=4), streaming=True
        )
        request.set_id(client)
        worker._results[client] = GenerationResult(request)
    worker._has_background_error = lambda: False
    worker.postproc_config = SimpleNamespace(num_postprocess_workers=2, enabled=True)
    worker.postproc_queues = [SimpleNamespace(put=Mock()), SimpleNamespace(put=Mock())]
    worker.frontend_result_queues = worker.result_queue = None
    return worker


def test_first_response_can_also_be_final() -> None:
    worker = _worker([3])
    helper = AwaitResponseHelper(worker)
    result = worker._results[3]
    final = _response(3, 1, final=True)
    helper.handle_for_ipc_batched([final])
    (item,) = worker.postproc_queues[1].put.call_args.args[0]
    assert item.rsp is final and item.sampling_params is result.sampling_params
    assert not worker._results and not worker._client_id_to_request_id
    assert not worker._streaming_clients.accepts(struct.pack("<Q", 3), 1, 2)


def test_refusal_drops_only_the_aborted_stream() -> None:
    worker = _worker([3, 5])
    helper = AwaitResponseHelper(worker)
    clients = worker._streaming_clients
    assert clients is not None
    for client in (3, 5):
        clients.add(client)
    worker._refused_client_ids.add(3)
    records = [(4, _response(3, 1)), (6, _response(5, 2))]
    packed = pack_postproc_responses(records, lanes=2)
    helper.handle_for_ipc_batched([response for _, response in packed])
    batch = worker.postproc_queues[1].put.call_args.args[0]
    assert [item.rsp.client_id for item in batch] == [5]


def test_mixed_stream_round_trip_and_retirement() -> None:
    worker = _worker([3, 5])
    helper = AwaitResponseHelper(worker)
    channel = ResponseChannel()
    channel.ordered_postproc = True
    # The ordinary record of client 3 comes first. Its final must not jump
    # ahead of the packed records when the consumer takes the entire drain.
    channel.publish([(4, _response(3, 1))])
    for step in (2, 3):
        records = [(4, _response(3, step)), (6, _response(5, step))]
        packed = pack_postproc_responses(records, lanes=2)
        assert len(packed) == 1 and isinstance(packed[0][1], PackedPostprocBucket)
        channel.publish(pickle.loads(pickle.dumps(packed)))
    channel.publish([(4, _response(3, 4, True)), (6, _response(5, 4, True))])
    helper.handle_for_ipc_batched(channel.await_any(0, is_shutdown=lambda: False))
    assert not worker._results and not worker._client_id_to_request_id
    assert not worker._streaming_clients.accepts(struct.pack("<Q", 3), 1, 2)
    worker.postproc_queues[0].put.assert_not_called()
    batch = worker.postproc_queues[1].put.call_args.args[0]
    assert [type(item) for item in batch] == [
        PostprocWorker.Input,
        PostprocWorker.Input,
        PostprocWorker.Input,
        PackedPostprocDelivery,
        PostprocWorker.Input,
        PostprocWorker.Input,
    ]

    proc = object.__new__(PostprocWorker)
    proc._to_stop = asyncio.Event()
    proc._pull_pipe = SimpleNamespace(get_async=AsyncMock(side_effect=[batch, None]))
    seen = []

    def capture(inp: PostprocWorker.Input, client_id: int) -> None:
        assert isinstance(inp.rsp, LlmResponse)
        result = inp.rsp.result
        assert result is not None
        assert inp.streaming and result.cached_tokens == 37 and result.spec_dec_totals == (3, 8)
        seen.append((client_id, result._result[0], inp.sampling_params is not None))

    proc.process = capture

    async def drain() -> None:
        async for _ in proc._mainloop():
            pass

    asyncio.run(drain())
    assert seen == [
        (3, 1, True),
        (3, 2, False),
        (5, 2, True),
        (3, 3, False),
        (5, 3, False),
        (3, 4, False),
        (5, 4, False),
    ]


@pytest.mark.parametrize("stalled", [False, True])
def test_shutdown_delivers_in_flight_batch_before_sentinel(
    monkeypatch: pytest.MonkeyPatch, stalled: bool
) -> None:
    release_lane = Event()
    entered = Event()
    resumed = Event()
    events = []
    errors = Queue()

    class Engine:
        def __init__(self) -> None:
            self._r0_io_gate = self
            self.peer_response_packer = None
            self.enable_attention_dp = True
            self._response_channel = ResponseChannel()
            self.wait_for_intake_window = Mock()

        def wait_for_r0_io_window(self) -> None:
            entered.set()
            assert resumed.wait(5)

        def resume(self, *, shutdown: bool) -> None:
            assert shutdown
            resumed.set()

        def shutdown(self) -> None:
            events.append("engine shutdown")

    # Keep the real context manager, shutdown and postprocessing queue setup.
    # Only the engine and sockets are stand-ins.
    worker: Any = object.__new__(worker_module.GenerationExecutorWorker)
    worker.doing_shutdown = False
    worker.rpc_server = None
    worker.rank = 0
    worker.engine = Engine()
    worker.result_queue = worker.frontend_result_queues = None
    worker._error_queue = errors
    worker._await_response_helper = SimpleNamespace(io_gate=None)

    def publish() -> bool:
        worker._await_response_helper.io_gate()
        if stalled and not release_lane.wait(5):
            # Bound a regression without turning it into a background error.
            return False
        worker.postproc_queues[0].put("last batch")
        return False

    worker.await_response_thread = ManagedThread(publish, errors)
    engine_ref = weakref.ref(worker.engine)
    output = SimpleNamespace(
        address=None,
        put=events.append,
        queue=SimpleNamespace(transfer_thread_ownership=lambda: events.append("handoff")),
    )

    def request_shutdown() -> None:
        assert intake.authenticated_parse_gate == worker.engine.wait_for_r0_io_window
        assert intake.parse_gate is None
        assert worker.engine._response_channel.ordered_postproc
        assert worker.engine.peer_response_packer.func is pack_postproc_responses
        assert worker._streaming_clients is not None
        worker.await_response_thread.start()
        assert entered.wait(5)
        return None

    intake = SimpleNamespace(
        get=request_shutdown, notify_with_retry=lambda _: True, parse_gate=None
    )
    monkeypatch.setattr(worker_module, "mpi_comm", Mock())
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: 0)
    monkeypatch.setattr(worker_module, "set_mpi_session_cpp", lambda _: None)
    monkeypatch.setattr(worker_module, "get_zmq_wire_mode", lambda: "off")
    monkeypatch.setattr(worker_module, "IpcQueue", lambda *args, **kwargs: intake)
    monkeypatch.setattr(worker_module, "FusedIpcQueue", lambda **kwargs: output)
    monkeypatch.setattr(worker_module, "ProcessPoolExecutor", Mock())
    monkeypatch.setattr(worker_module, "_AWAIT_RESPONSE_STOP_TIMEOUT_S", 0 if stalled else 2)
    args = TorchLlmArgs.model_construct(
        enable_client_io_during_gpu_wait=True,
        executor_runtime_config=ExecutorRuntimeConfig(rank0_io_gate_ms=10, packed_postproc=True),
    )
    worker.llm_args = args
    monkeypatch.setattr("torch.distributed.is_initialized", lambda: False)
    monkeypatch.setattr("torch.cuda.empty_cache", lambda: None)
    queues = Mock(frontend_result_queue_addrs=None, resource_governor_queue_addr=None)
    try:
        with (
            pytest.raises(RuntimeError, match="Response publisher is still running")
            if stalled
            else nullcontext()
        ) as failure:
            worker_module.worker_main(
                worker_queues=queues,
                log_level=worker_module.logger.level,
                worker_cls=Mock(return_value=worker),
                postproc_worker_config=PostprocWorkerConfig(num_postprocess_workers=1),
                llm_args=args,
            )
        if stalled:
            # Context exit must surface the timeout while the lane is still blocked.
            assert worker._publisher_stop_timed_out
            assert failure is not None
            assert "shutdown sentinels for all postprocessing and result queues" in str(
                failure.value.__context__
            )
            assert worker.await_response_thread.is_alive()
            assert events == []
            assert worker.engine is engine_ref()
    finally:
        resumed.set()
        release_lane.set()
        if worker.await_response_thread.is_alive():
            worker.await_response_thread.stop()
            worker.await_response_thread.join(timeout=5)
    assert errors.empty()
    assert events == (
        ["last batch"] if stalled else ["last batch", "handoff", None, "engine shutdown"]
    )
    assert intake.authenticated_parse_gate is None and worker._await_response_helper.io_gate is None
    if not stalled:
        gc.collect()
        assert engine_ref() is None
