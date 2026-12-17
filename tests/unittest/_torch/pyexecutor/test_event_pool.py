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
"""Recycled CUDA events (pyexecutor/event_pool.py).

A pooled event behaves as ``torch.cuda.Event()`` for every holder; its CUDA event is reissued only
after the holder dropped it, and never while a stream capture is in progress.
"""

import gc
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor import event_pool
from tensorrt_llm._torch.pyexecutor.event_pool import PooledCudaEvent, pooled_event

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

# Long enough that the host observes the event before the GPU reaches it.
SLEEP_CYCLES = 200_000_000


@pytest.fixture(autouse=True)
def _fresh_pool():
    gc.collect()
    event_pool._reset_event_pool_for_tests()
    yield
    gc.collect()
    event_pool._reset_event_pool_for_tests()


def test_a_dropped_event_is_reissued_and_live_events_never_share_one():
    event = pooled_event()
    assert isinstance(event, torch.cuda.Event) and isinstance(event, PooledCudaEvent)
    event.record()
    event.synchronize()
    inner = event._inner
    del event
    assert pooled_event()._inner is inner
    live = [pooled_event() for _ in range(8)]
    for e in live:
        e.record()
    assert len({id(e._inner) for e in live}) == 8


def test_a_wait_enqueued_before_reuse_keeps_its_dependency():
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    src = torch.zeros(1 << 20, device="cuda")
    dst = torch.empty_like(src)
    torch.cuda.synchronize()
    with torch.cuda.stream(producer):
        torch.cuda._sleep(SLEEP_CYCLES)
        src.fill_(1.0)
    event = pooled_event()
    event.record(producer)
    assert event.query() is False
    consumer.wait_event(event)
    with torch.cuda.stream(consumer):
        dst.copy_(src)
    inner = event._inner
    del event
    # Reissued at once and recorded on an idle stream: the earlier wait is unaffected.
    reused = pooled_event()
    assert reused._inner is inner
    reused.record(torch.cuda.Stream())
    consumer.synchronize()
    assert bool((dst == 1.0).all())


def test_capture_gives_plain_events():
    x = torch.zeros(4, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x.add_(1)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    captured = []
    with torch.cuda.graph(graph):
        x.add_(1)
        captured.append(pooled_event())
    assert type(captured[0]) is torch.cuda.Event


def test_pooled_wait_stream_orders_like_wait_stream():
    producer, waiter = torch.cuda.Stream(), torch.cuda.Stream()
    src = torch.zeros(1 << 20, device="cuda")
    dst = torch.empty_like(src)
    torch.cuda.synchronize()
    with torch.cuda.stream(producer):
        torch.cuda._sleep(SLEEP_CYCLES)
        src.fill_(1.0)
    event_pool.wait_stream(waiter, producer)
    with torch.cuda.stream(waiter):
        dst.copy_(src)
    waiter.synchronize()
    assert bool((dst == 1.0).all())


def test_wait_stream_passes_non_cuda_streams_through():
    waiter, producer = Mock(), Mock()
    event_pool.wait_stream(waiter, producer)
    waiter.wait_stream.assert_called_once_with(producer)
