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
"""Output slots: a worker process delivers media through fixed slots to a client process."""

import multiprocessing

import pytest
import torch

from tensorrt_llm._torch.visual_gen import output_slots
from tensorrt_llm._torch.visual_gen.executor import (
    DiffusionExecutor,
    DiffusionRemoteClient,
    DiffusionResponse,
)
from tensorrt_llm._torch.visual_gen.output import PipelineOutput

VIDEO = (1, 4, 64, 64, 3)
# Buffer sizes are multiples of 2 MiB. Each of these videos needs a larger buffer than the last.
BIG_VIDEO = (1, 16, 256, 256, 3)
BIGGER_VIDEO = (1, 32, 256, 256, 3)
AUDIO = (1, 2, 1000)
# The longest time in seconds that one process waits for a message of the other.
MESSAGE_TIMEOUT = 120


def _media(i, shape):
    video = torch.full(shape, i % 251, dtype=torch.uint8, device="cuda")
    audio = torch.full(AUDIO, float(i), dtype=torch.float32, device="cuda")
    return PipelineOutput(video=video, audio=audio, frame_rate=24.0)


def _receive(conn):
    assert conn.poll(MESSAGE_TIMEOUT), "the other process did not send a message"
    return conn.recv()


def _worker(conn):
    """The side of rank 0 of the worker group, with two output slots on device 0.

    Each round sends its responses in one message, so the client takes none of
    them before the worker delivered all of them.
    """
    torch.cuda.set_device(0)
    slots = output_slots.OutputSlotProducer(2, torch.device("cuda", 0))
    conn.send(slots.offer())
    assert _receive(conn) == "mapped"
    used = []

    def respond(requests):
        responses = []
        for i, shape in requests:
            out = _media(i, shape)
            used.append(slots.deliver(out, i) is not None)
            out.to_handle()
            responses.append((i, out))
        conn.send(responses)
        assert _receive(conn) == [i for i, _ in requests]

    # One at a time: each response uses slot 0 again. BIG_VIDEO needs a new buffer.
    for i, shape in enumerate((VIDEO, VIDEO, VIDEO, BIG_VIDEO, VIDEO)):
        respond([(i, shape)])
    # Three at once: slot 0, slot 1, then per-response handles.
    respond([(5, VIDEO), (6, VIDEO), (7, VIDEO)])
    # The worker undoes a delivery whose response it does not send. The new
    # buffer of that delivery then goes to the client with the next response.
    delivery = slots.deliver(_media(8, BIGGER_VIDEO), 8)
    assert delivery is not None and delivery.slot_id == 0
    slots.abandon(delivery)
    respond([(9, VIDEO)])
    conn.send(None)
    assert _receive(conn) == "released"
    conn.send({"used": used, "delivered": slots.delivered, "fallbacks": slots.fallbacks})
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="output slots need a CUDA device")
def test_client_maps_each_output_slot_buffer_once():
    torch.cuda.set_device(0)
    ctx = multiprocessing.get_context("spawn")
    conn, worker_conn = ctx.Pipe()
    worker = ctx.Process(target=_worker, args=(worker_conn,), daemon=True)
    worker.start()
    try:
        client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
        ready = {"status": "READY", output_slots.OFFER_KEY: _receive(conn)}
        client._materialize_response(DiffusionResponse(request_id=-1, output=ready))
        consumer = client._output_slot_consumer
        assert consumer is not None
        conn.send("mapped")
        received = []
        while (responses := _receive(conn)) is not None:
            for i, out in responses:
                client._materialize_response(DiffusionResponse(request_id=i, output=out))
                assert isinstance(out.video, torch.Tensor) and out.video.is_cuda
                assert bool((out.video == i % 251).all())
                assert bool((out.audio == float(i)).all())
                assert out.frame_rate == 24.0
                received.append(i)
            conn.send([i for i, _ in responses])
        # Slot 0: video, audio, the BIG_VIDEO buffer and the BIGGER_VIDEO buffer.
        # Slot 1: video and audio.
        assert (consumer.mapped, consumer.taken) == (6, 8)
        client._release_output_slots()
        assert client._output_slot_consumer is None
        conn.send("released")
        stats = _receive(conn)
        worker.join(timeout=MESSAGE_TIMEOUT)
        assert worker.exitcode == 0
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join()
    assert received == [0, 1, 2, 3, 4, 5, 6, 7, 9]
    assert stats["used"] == [True] * 7 + [False, True]
    assert stats["delivered"] == 8
    assert stats["fallbacks"] == {"not mapped": 0, "no free slot": 1}


@pytest.mark.cpu_only
def test_output_slot_count(monkeypatch):
    monkeypatch.delenv(output_slots.OUTPUT_SLOTS_ENV, raising=False)
    assert output_slots.output_slot_count() == 0
    monkeypatch.setenv(output_slots.OUTPUT_SLOTS_ENV, "3")
    assert output_slots.output_slot_count() == 3
    for value in ("x", "-1"):
        monkeypatch.setenv(output_slots.OUTPUT_SLOTS_ENV, value)
        with pytest.raises(ValueError, match=output_slots.OUTPUT_SLOTS_ENV):
            output_slots.output_slot_count()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "count, in_client_process", [("0", False), ("2", True)], ids=["off", "client-in-process"]
)
def test_worker_makes_no_output_slots(monkeypatch, count, in_client_process):
    monkeypatch.setenv(output_slots.OUTPUT_SLOTS_ENV, count)
    executor = DiffusionExecutor.__new__(DiffusionExecutor)
    executor.in_client_process = in_client_process
    executor.device_id = 0
    assert executor._make_output_slots() is None


@pytest.mark.cpu_only
def test_client_without_output_slots_takes_only_responses_without_slot_refs():
    assert output_slots.accept_output_slot_offer(None) is None
    # An offer that does not map leaves the worker on per-response handles.
    assert output_slots.accept_output_slot_offer({}) is None
    out = PipelineOutput(frame_rate=24.0)
    output_slots.take_output_slots(out, None)
    assert out.video is None and out.frame_rate == 24.0
    out = PipelineOutput(video={output_slots.SLOT_REF_KEY: {"slot": 0}})
    with pytest.raises(RuntimeError, match="did not map"):
        output_slots.take_output_slots(out, None)
