# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for one-shot tensor exports and ordered RPC shutdown."""

import asyncio
import gc
import json
import os
import pickle
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.llm_request import LlmResponse, LlmResult
from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.executor.rpc.rpc_client import RPCClient, RPCNotSent, StreamEnd
from tensorrt_llm.executor.rpc.rpc_common import RPCResponse, get_unique_ipc_addr
from tensorrt_llm.executor.utils import EngineDeadError, ErrorResponse, RequestRejectedError
from tensorrt_llm.inputs.multimodal import MultimodalParams, release_unsubmitted_exports
from tensorrt_llm.llmapi.engine_client.postproc_worker import PostprocWorker
from tensorrt_llm.llmapi.engine_client.rpc_proxy import GenerationExecutorRpcProxy
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


def _proxy(cls: type = GenerationExecutorRpcProxy):
    proxy = object.__new__(cls)
    proxy._results = {}
    proxy._last_client_id = 0
    proxy._rpc_results_lock = threading.Lock()
    proxy._shutdown_event = threading.Event()
    proxy._stream_end = StreamEnd(proxy._discard_responses)
    proxy.doing_shutdown = False
    proxy._fatal_error = None
    proxy.rpc_client = Mock()
    if cls is not GenerationExecutorRpcProxy:
        proxy._memory_control_lock = threading.RLock()
        proxy._memory_control_failed = False
        proxy._memory_operation_active = None
        proxy._memory_parked_tags = set()
        proxy.has_start_local_cluser = False
        proxy.workers = [Mock()]
    return proxy


def _request():
    return GenerationRequest([1], SamplingParams(max_tokens=1))


@pytest.mark.parametrize("independent", [False, True])
@pytest.mark.parametrize("entry", ["frontend", "direct", "rpc", "RayExecutor"])
def test_unsent_cpu_exports_survive_descriptor_copies(
    monkeypatch, entry, independent, ray_executor_cls
):
    proxy = _proxy(ray_executor_cls) if entry == "RayExecutor" else _proxy()
    view = torch.zeros(1)
    first = SharedTensorContainer.from_tensor(view).dump_to_dict()
    assert "metadata" not in first
    first["metadata"] = {"retained_token_counts": [1]}
    other = (
        SharedTensorContainer.from_tensor(view).dump_to_dict()
        if independent
        else json.loads(json.dumps(first))
    )
    other["metadata"] = first["metadata"]
    request = _request()
    request.multimodal_params = MultimodalParams(
        multimodal_data={"multimodal_embedding": [first, dict(first)]}
    )
    handoff = DisaggregatedParams(multimodal_embedding_handles=[other, first])
    request.disaggregated_params = handoff
    release = Mock(wraps=SharedTensorContainer.release_dict)
    monkeypatch.setattr(SharedTensorContainer, "release_dict", release)
    if entry == "frontend":
        release_unsubmitted_exports(request.multimodal_params, handoff)
    elif entry == "direct":
        from tensorrt_llm.executor.grpc.direct_adapter import _release_request_handles

        _release_request_handles(request)
    else:
        proxy.rpc_client.submit.return_value.remote.side_effect = RPCNotSent("closed")
        with pytest.raises(RPCNotSent):
            proxy.submit(request)
    assert release.call_count == (2 if independent else 1)
    assert handoff.multimodal_embedding_handles is None
    assert request.multimodal_params.multimodal_data["multimodal_embedding"] == [None, None]
    assert not proxy._results


def test_retained_cpu_copy_keeps_its_reference_when_layout_changes(monkeypatch):
    from tensorrt_llm.llmapi.llm import _release_unused_exports

    tensor = torch.zeros(2)
    retained, spare = [SharedTensorContainer.from_tensor(tensor).dump_to_dict() for _ in range(2)]
    handed_off = json.loads(json.dumps(retained))
    handed_off["metadata"] = {"retained_token_counts": [1, 1]}
    release = Mock(wraps=SharedTensorContainer.release_dict)
    monkeypatch.setattr(SharedTensorContainer, "release_dict", release)
    _release_unused_exports([retained, spare, dict(spare)], [handed_off])
    release.assert_called_once_with(spare)
    torch.testing.assert_close(SharedTensorContainer.from_dict(handed_off).get_local_view(), tensor)


def test_legacy_cpu_views_do_not_authorize_a_second_release(monkeypatch):
    view = torch.ones(1)
    export = SharedTensorContainer.from_tensor(view).dump_to_dict()
    export.pop("trtllm_export_id")
    mm = MultimodalParams(multimodal_data={"multimodal_embedding": [export]})
    dp = DisaggregatedParams(multimodal_embedding_handles=[dict(export)])
    release = Mock(wraps=SharedTensorContainer.release_dict)
    monkeypatch.setattr(SharedTensorContainer, "release_dict", release)
    proxy = _proxy()
    request = _request()
    request.multimodal_params = mm
    request.disaggregated_params = dp
    with pytest.raises(ValueError, match="require trtllm_export_id"):
        proxy.submit(request)
    proxy.rpc_client.submit.assert_not_called()
    assert not proxy._results
    release.assert_called_once()
    assert release.call_args.args[0]["storage_handle"] == export["storage_handle"]


def _encoder_final():
    def handle(token):
        return {"method_key": 3, "producer_pid": os.getpid(), "local_token": token}

    result = SimpleNamespace(
        mm_embedding_handles=[handle(1)],
        mrope_position_ids_handle=handle(2),
        mrope_position_deltas_handle=handle(3),
        context_logits=None,
        generation_logits=None,
    )
    return LlmResponse(1, client_id=1, result=LlmResult(b"", result, is_final=True))


def test_ray_guard_interruption_preserves_sent_inputs(ray_executor_cls, monkeypatch):
    proxy = _proxy(ray_executor_cls)
    release = Mock()
    monkeypatch.setattr(SharedTensorContainer, "release_dict", release)
    request = _request()
    request.disaggregated_params = DisaggregatedParams(
        multimodal_embedding_handles=[{"name": "input"}]
    )

    @contextmanager
    def guard(**kwargs):
        yield
        proxy.handle_responses([_encoder_final()])
        raise KeyboardInterrupt

    proxy._memory_control = guard
    with pytest.raises(KeyboardInterrupt):
        proxy.submit(request)
    assert not proxy._results
    assert request.disaggregated_params.multimodal_embedding_handles == [{"name": "input"}]
    assert [c.args[0]["local_token"] for c in release.call_args_list] == [1, 2, 3]


@pytest.mark.parametrize("path", ["error", "stop", "pipe", "unread", "frontend", "read"])
def test_formatted_final_owns_only_fresh_exports(path, monkeypatch):
    from tensorrt_llm.llmapi.engine_client.frontend_postproc import FrontendPostprocPool

    release = Mock()
    monkeypatch.setattr(SharedTensorContainer, "release_dict", release)
    raw = _encoder_final()
    raw.result._py_result.mm_embedding_handles = None
    handoff = DisaggregatedParams(multimodal_embedding_handles=[{"name": "input"}])
    request = _request()
    request.disaggregated_params = handoff
    worker = object.__new__(PostprocWorker)
    worker._records = {}
    worker._to_stop = asyncio.Event()
    worker._post_processor_hook = None
    worker._pull_pipe = SimpleNamespace(
        get_async=AsyncMock(side_effect=[PostprocWorker.Input(raw), None])
    )
    worker._push_pipes = [SimpleNamespace(put_async=AsyncMock())]
    output_params = DisaggregatedParams(
        multimodal_embedding_handles=handoff.multimodal_embedding_handles,
        mrope_position_ids_handle=raw.result.mrope_position_ids_handle,
        mrope_position_deltas_handle=raw.result.mrope_position_deltas_handle,
    )
    worker._handle_record = Mock(return_value=("ok", None, None, output_params))
    if path == "stop":
        worker._locally_finished_client_ids = {1: None}
    if path == "error":
        worker._handle_record.side_effect = ValueError("formatter")
    send = worker._push_pipes[0].put_async
    if path == "pipe":
        send.side_effect = OSError("closed")
        with pytest.raises(OSError):
            asyncio.run(worker._batched_put())
    else:
        asyncio.run(worker._batched_put())
        if path == "error":
            assert isinstance(send.call_args_list[0].args[0][0], ErrorResponse)
        elif path != "stop":
            output = pickle.loads(pickle.dumps(send.call_args_list[0].args[0][0]))
            release.assert_not_called()
            if path == "frontend":
                failed_queue = SimpleNamespace(put=Mock(side_effect=OSError("closed")))
                with pytest.raises(OSError):
                    FrontendPostprocPool._put_output(SimpleNamespace(queue=failed_queue), output)
            else:
                proxy = _proxy()
                result = proxy.submit(request)
                proxy.handle_responses(
                    [
                        PostprocWorker.Output(1, "partial", False, disaggregated_params=handoff),
                        output,
                    ]
                )
                if path == "read":
                    result.result(timeout=0)
                    assert result.outputs[0].disaggregated_params == output_params
                    release.assert_not_called()
                    return
                del result
                gc.collect()
    assert [c.args[0]["local_token"] for c in release.call_args_list] == [2, 3]


@pytest.mark.parametrize("termination", ["stream", "memory", "shutdown"])
def test_ray_terminal_drains_received_finals_before_failing_unmatched(
    ray_executor_cls, monkeypatch, termination
):
    import atexit

    proxy = _proxy(ray_executor_cls)
    import ray

    kill = Mock()
    monkeypatch.setattr(ray, "kill", kill)
    monkeypatch.setattr(ray, "get", Mock())
    actor = proxy.workers[0]
    ready = threading.Event()
    resume = threading.Event()
    final = ErrorResponse(17, "worker rejection", 17)
    request = _request().set_id(17)
    accepted = proxy.submit(request)
    with pytest.raises(RequestRejectedError):
        proxy.submit(_request().set_id(17))
    assert proxy._results[17] is accepted
    unmatched = proxy.submit(_request())
    with RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key") as client:
        proxy.rpc_client = client

        async def send(request):
            def publish(status, result=None):
                client._handle_streaming_response(
                    RPCResponse(
                        request.request_id, result=result, is_streaming=True, stream_status=status
                    )
                )

            ready.set()
            assert resume.wait(5)
            publish("data", [final])
            if termination == "stream":
                publish("end")

        monkeypatch.setattr(client._client_socket, "put_async", send)
        proxy.setup_mainloop()
        atexit.unregister(proxy.shutdown)
        try:
            assert ready.wait(5)
            if termination == "shutdown":
                actor.shutdown.remote.side_effect = resume.set
                proxy.shutdown()
                actor.shutdown.remote.assert_called_once()
                assert not proxy.main_loop_thread.is_alive()
            else:
                if termination == "memory":
                    proxy._fail_memory_group()
                    kill.assert_called_once_with(actor, no_restart=True)
                else:
                    kill.assert_not_called()
                resume.set()
                proxy.main_loop_thread.join(5)
                assert not proxy.main_loop_thread.is_alive()
                assert not proxy._shutdown_event.is_set()
                actor.shutdown.remote.assert_not_called()

            assert not proxy._results
            assert accepted.queue.get_nowait() == final and accepted.queue.empty()
            with pytest.raises(EngineDeadError):
                unmatched.result(timeout=0)
            assert unmatched.queue.empty()
            error, message = {
                "stream": (EngineDeadError, "response stream ended unexpectedly"),
                "memory": (RuntimeError, "sleep/wakeup failed"),
                "shutdown": (EngineDeadError, "executor is shutting down"),
            }[termination]
            for operation in (
                lambda: proxy.submit(_request()),
                lambda: proxy.collective_rpc("run"),
            ):
                with pytest.raises(error, match=message):
                    operation()
        finally:
            resume.set()
            proxy.shutdown()
        assert proxy.workers is None


def test_ray_rejection_releases_only_unsent_inputs(ray_executor_cls, monkeypatch):
    proxy = _proxy(ray_executor_cls)
    release = Mock()
    monkeypatch.setattr(
        "tensorrt_llm.executor.zmq_wire.tensor_handles.release_external_tensor_handle", release
    )
    proxy._memory_parked_tags.add("kv_cache")
    for unsent in (True, False):
        request = _request()
        handle = {"name": "input"}
        request.disaggregated_params = DisaggregatedParams(multimodal_embedding_handles=[handle])
        proxy.rpc_client.submit.return_value.remote.side_effect = OSError("uncertain")
        with pytest.raises(RuntimeError if unsent else OSError):
            proxy.submit(request)
        if unsent:
            release.assert_called_once_with(handle)
            release.reset_mock()
            proxy._memory_parked_tags.clear()
        else:
            release.assert_not_called()
            assert request.disaggregated_params.multimodal_embedding_handles == [handle]


@pytest.mark.parametrize("backend", ["rpc", "RayExecutor"])
def test_ambiguous_send_survives_upstream_abandonment(backend, ray_executor_cls):
    proxy = _proxy(ray_executor_cls) if backend == "RayExecutor" else _proxy()
    original = torch.zeros(1)
    handle = SharedTensorContainer.from_tensor(original, local=True).dump_to_dict()
    params = MultimodalParams(multimodal_data={"multimodal_embedding": [handle]})
    request = _request()
    request.multimodal_params = params
    proxy.rpc_client.submit.return_value.remote.side_effect = OSError("uncertain")
    with pytest.raises(OSError):
        proxy.submit(request)
    # OpenEngine abandons unbound frontend work when generate_async raises.
    params.release_handles()
    sent = request.multimodal_params.multimodal_data["multimodal_embedding"][0]
    assert SharedTensorContainer.from_dict(sent).get_local_view() is original
    assert not proxy._results


def test_ray_close_retry_does_not_repeat_actor_cleanup(ray_executor_cls, monkeypatch):
    proxy = _proxy(ray_executor_cls)
    import ray

    actor = proxy.workers[0]
    group = proxy.placement_group = object()
    remove = Mock()
    monkeypatch.setattr(ray, "kill", Mock())
    monkeypatch.setattr(ray, "get", Mock())
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray.util, "remove_placement_group", remove)
    proxy.rpc_client.close.side_effect = [TimeoutError("reader"), None]
    with pytest.raises(TimeoutError, match="reader"):
        proxy.shutdown()
    assert proxy.workers is None
    remove.assert_called_once_with(group)
    proxy.shutdown()
    assert proxy.rpc_client.close.call_count == 2
    actor.shutdown.remote.assert_called_once()
    remove.assert_called_once_with(group)


def test_ray_duplicate_submission_cannot_reclaim_live_request(ray_executor_cls):
    proxy = _proxy(ray_executor_cls)
    request = _request().set_id(19)
    original = torch.zeros(1)
    handle = SharedTensorContainer.from_tensor(original, local=True).dump_to_dict()
    request.multimodal_params = MultimodalParams(multimodal_data={"multimodal_embedding": [handle]})
    accepted = proxy.submit(request)
    other = _request().set_id(19)
    spare = SharedTensorContainer.from_tensor(original, local=True).dump_to_dict()
    other.multimodal_params = MultimodalParams(multimodal_data={"multimodal_embedding": [spare]})
    with pytest.raises(RequestRejectedError):
        proxy.submit(other)
    assert proxy._results == {19: accepted}
    with pytest.raises(RuntimeError, match="missing"):
        SharedTensorContainer.from_dict(spare).get_local_view()

    lock = proxy._rpc_results_lock
    final = ErrorResponse(19, "complete", 19)

    @contextmanager
    def retire_on_unlock():
        try:
            with lock:
                yield
        finally:
            proxy._rpc_results_lock = lock
            proxy.handle_responses([final])

    proxy._rpc_results_lock = retire_on_unlock()
    with pytest.raises(RequestRejectedError):
        proxy.submit(request)
    assert not proxy._results
    assert accepted.queue.get_nowait() is final
    assert SharedTensorContainer.from_dict(handle).get_local_view() is original


@pytest.mark.parametrize("backend", ["rpc", "RayExecutor"])
def test_rpc_preparation_failure_releases_once_and_preserves_cause(
    backend, ray_executor_cls, monkeypatch
):
    proxy = _proxy(ray_executor_cls) if backend == "RayExecutor" else _proxy()
    request = _request()
    handle = SharedTensorContainer.from_tensor(torch.zeros(1)).dump_to_dict()
    request.multimodal_params = MultimodalParams(multimodal_data={"multimodal_embedding": [handle]})
    release = Mock(wraps=SharedTensorContainer.release_dict)
    monkeypatch.setattr(SharedTensorContainer, "release_dict", release)
    error = TypeError("serialization")
    prepare = Mock(side_effect=error)

    class Unpickleable:
        def __reduce__(self):
            prepare()

    request.extra = Unpickleable()
    with RPCClient(get_unique_ipc_addr(), hmac_key=b"test-key") as client:
        proxy.rpc_client = client
        with pytest.raises(RPCNotSent) as rejected:
            proxy.submit(request)
    assert rejected.value.__cause__ is error
    prepare.assert_called_once()
    release.assert_called_once()
    assert release.call_args.args[0]["storage_handle"] == handle["storage_handle"]
    assert not proxy._results


def test_failed_frontend_shard_enqueue_releases_raw_final(monkeypatch):
    from tensorrt_llm.llmapi.engine_client.frontend_postproc import FrontendPostprocPool

    pool = object.__new__(FrontendPostprocPool)
    pool._lock = threading.Lock()
    pool._pending = {}
    pool._pending_counts = {}
    pool._finished = {}
    pool._closed = False
    pool._shards = [SimpleNamespace(dead=False, queue=Mock())]
    pool._shards[0].queue.put.side_effect = OSError("closed")
    release = Mock()
    monkeypatch.setattr(SharedTensorContainer, "release_dict", release)
    result = _proxy().submit(_request())
    result.abort = Mock()
    retire = Mock()
    pool.submit(_encoder_final(), result, retire)
    assert [c.args[0]["local_token"] for c in release.call_args_list] == [1, 2, 3]
    retire.assert_called_once_with(1, result)
    assert not pool._pending and not pool._pending_counts
    with pytest.raises(EngineDeadError):
        result.result(timeout=0)


@pytest.mark.parametrize("reader", [False, True])
def test_ray_internal_shutdown_never_waits_on_submitter(ray_executor_cls, reader):
    proxy = _proxy(ray_executor_cls)
    finished = threading.Event()
    callers = []
    proxy._shutdown_workers = lambda: callers.append(threading.current_thread())
    proxy.rpc_client.close.side_effect = lambda **kwargs: finished.set()
    internal = threading.Thread(target=proxy.shutdown)
    if reader:
        proxy.rpc_client._loop_thread = internal
    else:
        proxy.main_loop_thread = internal
    with proxy._memory_control_lock:
        internal.start()
        internal.join(timeout=2)
        assert not internal.is_alive()
    assert finished.wait(5)
    assert len(callers) == 1 and callers[0] is not internal
    callers[0].join(timeout=2)
    assert not callers[0].is_alive()


def test_ray_partial_initialization_still_releases_local_cluster(ray_executor_cls, monkeypatch):
    proxy = _proxy(ray_executor_cls)
    import ray

    del proxy.rpc_client, proxy._shutdown_event, proxy.workers
    proxy.has_start_local_cluser = True
    proxy._wait_for_cluster_resource_release = Mock()
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    stop = Mock()
    monkeypatch.setattr(ray, "shutdown", stop)
    proxy.shutdown()
    stop.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("queued", [False, True])
async def test_frontend_interrupted_send_discards_only_unsubmitted_shards(monkeypatch, queued):
    import zmq

    from tensorrt_llm.executor.ipc import ZeroMqQueue
    from tensorrt_llm.llmapi.engine_client import postproc_worker as postproc

    async def batches():
        yield [1, 2, 3]

    release = Mock()
    monkeypatch.setattr(postproc, "release_undelivered_response", release)
    monkeypatch.setattr(
        postproc, "bucket_responses_by_frontend", lambda batch, n: [[x] for x in batch]
    )
    first = SimpleNamespace(put_async=AsyncMock())
    last = SimpleNamespace(put_async=AsyncMock())
    reader = ZeroMqQueue(is_async=True, is_server=True, socket_type=zmq.PULL)
    pipe = ZeroMqQueue(reader.address, is_async=True, is_server=False, socket_type=zmq.PUSH)
    try:
        send = pipe._send_data_async

        async def cancel_after_send(data, routing_id=None):
            await send(data, routing_id)
            raise asyncio.CancelledError

        if queued:
            monkeypatch.setattr(pipe, "_send_data_async", cancel_after_send)
        else:
            monkeypatch.setattr(pipe, "_prepare_data", Mock(side_effect=asyncio.CancelledError()))
        worker = object.__new__(PostprocWorker)
        monkeypatch.setattr(worker, "_mainloop", batches)
        worker._push_pipes = [first, pipe, last]
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(worker._batched_put(), 5)
        if queued:
            assert await asyncio.wait_for(reader.get_async(), 5) == [2]
        first.put_async.assert_awaited_once()
        last.put_async.assert_not_awaited()
        assert [c.args[0] for c in release.call_args_list] == ([3] if queued else [2, 3])
    finally:
        pipe.close()
        reader.close()
