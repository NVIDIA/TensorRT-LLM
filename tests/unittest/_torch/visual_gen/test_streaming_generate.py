# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Single-request output streaming with a CPU pipeline and the real response dispatcher."""

import asyncio
import inspect
import itertools
import queue
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.visual_gen.batching import request_batch_key
from tensorrt_llm._torch.visual_gen.executor import DiffusionResponse
from tensorrt_llm._torch.visual_gen.output import PipelineOutput
from tensorrt_llm._torch.visual_gen.output_stream import StreamRequest
from tensorrt_llm._torch.visual_gen.streaming_executor import (
    StreamingDiffusionExecutor,
    StreamingDiffusionRemoteClient,
)
from tensorrt_llm.visual_gen import EngineBusy, StreamingVisualGen, VisualGen

pytestmark = pytest.mark.cpu_only


def _generate(request):
    for index in range(3):
        video = torch.full((1, 2, 1, 1, 3), index, dtype=torch.uint8)
        request.partial_output_callback(PipelineOutput(video=video, frame_rate=24.0))
    return PipelineOutput(denoise=0.25)


@pytest.fixture
def stream_engine():
    worker = StreamingDiffusionExecutor.__new__(StreamingDiffusionExecutor)
    worker.rank = worker.device_id = 0
    worker.in_client_process = True
    worker.memory_monitor = Mock()
    worker.response_queue = queue.Queue()
    worker.pipeline = SimpleNamespace(
        default_generation_params={},
        extra_param_specs={},
        _warmed_up_shapes=set(),
        prepare_request=Mock(),
        request_warmup_cache_key=lambda _: (32, 32),
        classify_request_failure=lambda exc: "client",
        supports_streaming=True,
        run_inference=_generate,
    )
    client = StreamingDiffusionRemoteClient.__new__(StreamingDiffusionRemoteClient)
    client._sessions_lock = threading.Lock()
    client._sessions = {}
    client._output_streams = {}
    client._closed_reason = client._worker_failure = None
    client._ce_pending_response_ids = set()
    client._iter_stats = Mock()
    client.default_generation_params = {}
    client.ref_slot_specs = client.extra_param_specs = {}
    client.pending_requests = queue.Queue()
    client._request_to_send = None
    client.responses_ipc = SimpleNamespace(
        poll=lambda timeout: not worker.response_queue.empty(),
        get=worker.response_queue.get_nowait,
    )
    engine = StreamingVisualGen.__new__(StreamingVisualGen)
    engine.executor = client
    engine._req_counter = itertools.count()
    try:
        yield engine, worker, client
    finally:
        engine.executor = None


def test_streaming_output_uses_one_request_and_retains_metrics(stream_engine):
    engine, worker, client = stream_engine
    params = engine.default_params
    params.seed = 42
    handle = engine.generate_async("turn", params, streaming=True)
    params.seed = 43
    request = client.pending_requests.get_nowait()
    assert isinstance(request, StreamRequest)
    assert request.params.seed == 42
    assert request_batch_key(request) is None
    worker.process_request(request)
    assert request.partial_output_callback is None
    client._process_responses(1)
    assert not handle.done
    parts = iter(handle)
    first = next(parts)
    assert first.frame_rate == 24
    assert first.video.shape == (1, 2, 1, 1, 3)
    assert first.video.eq(0).all()
    client._iter_stats.record_request_completed.assert_not_called()
    client._process_responses(3)
    assert [part.video.flatten()[0].item() for part in parts] == [1, 2]
    assert handle.done
    assert handle.result().video is None
    assert handle.result().metrics.denoise == 0.25
    assert client._output_streams == {}
    client._iter_stats.record_request_completed.assert_called_once()


def test_async_interleaved_requests_and_await(stream_engine):
    engine, worker, client = stream_engine

    async def run():
        a = engine.generate_async("a", streaming=True)
        b = engine.generate_async("b", streaming=True)
        for value, handle in [(1, a), (2, b), (3, a)]:
            worker._send_chunk(handle.request_id, PipelineOutput(video=torch.tensor([value])))
        for handle in (b, a):
            worker.response_queue.put(DiffusionResponse(handle.request_id, PipelineOutput()))
        asyncio.get_running_loop().call_soon(client._process_responses, 5)
        assert [part.video.item() async for part in a] == [1, 3]
        assert [part.video.item() async for part in b] == [2]
        assert (await a).video is None
        assert await b.aresult() is b.result()

    asyncio.run(run())


def test_lost_middle_chunk_cannot_turn_into_success(stream_engine, monkeypatch):
    engine, worker, client = stream_engine
    handle = engine.generate_async("test", streaming=True)
    worker.process_request(client.pending_requests.get_nowait())
    original = PipelineOutput.to_tensor

    def fail_middle(output):
        original(output)
        if output.video is not None and output.video.eq(1).all():
            raise RuntimeError("lost chunk")

    monkeypatch.setattr(PipelineOutput, "to_tensor", fail_middle)
    client._process_responses(4)
    parts = iter(handle)
    assert next(parts).video.eq(0).all()
    with pytest.raises(RuntimeError, match="lost chunk"):
        next(parts)
    with pytest.raises(RuntimeError, match="lost chunk"):
        handle.result()
    assert not client._output_streams
    client._iter_stats.record_request_completed.assert_called_once()


def test_output_stream_is_opt_in_and_checks_busy(stream_engine):
    engine, worker, client = stream_engine
    assert "streaming" not in inspect.signature(VisualGen.generate_async).parameters
    engine.generate_async(["left", "right"])
    assert not isinstance(client.pending_requests.get_nowait(), StreamRequest)
    with pytest.raises(ValueError, match="single prompt"):
        engine.generate_async(["left", "right"], streaming=True)
    worker.pipeline.supports_streaming = False
    handle = engine.generate_async("test", streaming=True)
    worker.process_request(client.pending_requests.get_nowait())
    client._process_responses()
    with pytest.raises(ValueError, match="does not support"):
        list(handle)
    client._sessions[99] = object()
    with pytest.raises(EngineBusy):
        engine.generate_async("test", streaming=True)
    assert client.pending_requests.empty()
    assert not client._output_streams


@pytest.mark.parametrize("stop", ["cancel", "timeout", "close", "overflow", "async_cancel"])
def test_stopping_a_consumer_wakes_readers_and_discards_late_media(stream_engine, stop):
    engine, worker, client = stream_engine
    handle = engine.generate_async("test", streaming=True)
    if stop == "cancel":
        handle.cancel()
    elif stop == "timeout":
        with pytest.raises(RuntimeError, match="timed out"):
            handle.result(timeout=0)
    elif stop == "close":
        client._fail_open_sessions(RuntimeError("shutdown"))
    elif stop == "overflow":
        for _ in range(9):
            worker._send_chunk(handle.request_id, PipelineOutput(video=torch.tensor([1])))
        client._process_responses(9)
    else:

        async def cancel_waiter():
            task = asyncio.create_task(handle.aresult())
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(cancel_waiter())
    if stop != "close":
        worker.process_request(client.pending_requests.get_nowait())
        client._process_responses(4)
    with pytest.raises(RuntimeError, match="cancelled|timed out|shutdown|buffer is full"):
        handle.result(timeout=1)
    assert not client._output_streams


def test_stream_tracks_producer_until_final_response(stream_engine, monkeypatch):
    engine, worker, client = stream_engine
    handle = engine.generate_async("test", streaming=True)
    sync = Mock()
    monkeypatch.setattr(client, "_synchronize_ce_output_clones", sync)
    client._ce_pending_response_ids.add(handle.request_id)
    worker.process_request(client.pending_requests.get_nowait())
    client._process_responses(3)
    assert client._ce_pending_response_ids == {handle.request_id}
    assert sync.call_count == 3
    client._process_responses()
    assert not client._ce_pending_response_ids
    assert sync.call_count == 4
    assert asyncio.run(handle.aresult(timeout=0)).metrics.denoise == 0.25


def test_stream_reports_worker_busy_and_send_failure(stream_engine):
    engine, worker, client = stream_engine
    handle = engine.generate_async("test", streaming=True)
    assert worker._refuse_request(client.pending_requests.get_nowait(), "busy model")
    client._process_responses()
    with pytest.raises(EngineBusy, match="busy model"):
        handle.result(timeout=1)

    client.requests_ipc = Mock()
    client.requests_ipc.put_nowait.side_effect = ValueError("invalid request")
    handle = engine.generate_async("test", streaming=True)
    client._process_requests()
    with pytest.raises(RuntimeError, match="invalid request"):
        handle.result(timeout=1)
    assert not client._output_streams


def test_stream_yields_before_inference_finishes(stream_engine):
    engine, worker, client = stream_engine
    handle = engine.generate_async("test", streaming=True)
    consumed = threading.Event()
    published = threading.Event()

    def generate(request):
        request.partial_output_callback(PipelineOutput(video=torch.tensor([7])))
        published.set()
        assert consumed.wait(timeout=5)
        raise ValueError("failed after first frame")

    worker.pipeline.run_inference = generate
    thread = threading.Thread(
        target=worker.process_request, args=(client.pending_requests.get_nowait(),)
    )
    thread.start()
    try:
        assert published.wait(timeout=5)
        client._process_responses()
        parts = iter(handle)
        assert next(parts).video.item() == 7
        assert not handle.done
    finally:
        consumed.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    client._process_responses()
    with pytest.raises(ValueError, match="failed after first frame"):
        next(parts)
    with pytest.raises(ValueError, match="failed after first frame"):
        handle.result()


def test_empty_stream_cannot_report_success(stream_engine):
    engine, worker, client = stream_engine
    worker.pipeline.run_inference = lambda request: PipelineOutput()
    handle = engine.generate_async("test", streaming=True)
    worker.process_request(client.pending_requests.get_nowait())
    client._process_responses()
    with pytest.raises(RuntimeError, match="no output chunks"):
        list(handle)
    with pytest.raises(RuntimeError, match="no output chunks"):
        handle.result()
