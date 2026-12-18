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
"""A context rank in pool mode for the load path's CPU tests (test_kv_pool_load_order.py,
test_kv_pool_landing_loader.py): the Mooncake store worker in pool mode with its real pool loader thread, CUDA streams
and events modelled (`FakeStream`: a thread running its queued work in order, a queued wait holding everything after
it), the device as page tags, and the pool's side of a load (`FakePool.load`) following CtxPool.load's order: claim,
the wait for the pages' previous users, the copies on the loader's stream, issued, the host's wait for them.
test_kv_pool_ctx_load_landing.py checks the real CtxPool.load keeps that order."""

import contextlib
import itertools
import queue
import threading
import time
from types import SimpleNamespace

import pytest

TPB = 32
GROUP = 0


class FakeStream:
    """Runs queued work in order on its own thread; a queued wait holds everything queued after it."""

    _handles = itertools.count(1)

    def __init__(self, *_args, **_kwargs):
        self.cuda_stream = next(self._handles)
        self._work = queue.Queue()
        self._thread = threading.Thread(
            target=self._run, name=f"fake-stream-{self.cuda_stream}", daemon=True
        )
        self._thread.start()
        STREAMS[self.cuda_stream] = self

    def _run(self):
        while True:
            item = self._work.get()
            if item is None:
                return
            item()

    def enqueue(self, fn):
        self._work.put(fn)

    def wait(self, done: threading.Event):
        self.enqueue(lambda: done.wait(timeout=30))

    def record(self) -> threading.Event:
        done = threading.Event()
        self.enqueue(done.set)
        return done

    def wait_event(self, event):
        if event._done is not None:
            self.wait(event._done)

    def wait_stream(self, stream):
        self.wait(stream.record())

    def drain(self):
        self.record().wait(timeout=30)

    def close(self):
        self._work.put(None)
        self._thread.join(timeout=5)


#: handle -> stream, for the snapshots' waits (KVCacheManagerV2 takes raw stream handles).
STREAMS = {}


class FakeCudaEvent:
    def __init__(self, *_args, **_kwargs):
        self._done = None

    def record(self, stream=None):
        self._done = stream.record()

    def query(self):
        return self._done is None or self._done.is_set()

    def synchronize(self):
        if self._done is not None:
            self._done.wait(timeout=30)


class Snapshot:
    """KVCacheManagerV2's page-storage snapshot of one request's layer group: its pages and their ready events."""

    def __init__(self, pages, ready):
        self.base_page_indices = list(pages)
        self._ready = [ready[p] for p in pages]

    def wait_ready(self, cuda_stream):
        stream = STREAMS[int(cuda_stream)]
        for done in self._ready:
            stream.wait(done)


class Device:
    """Page tags: who last wrote each page; `failed_before_issue` -- loads whose gate ticket failed before they were
    issued -- may never write (the gate's rule: the loader that lost enqueues nothing)."""

    def __init__(self, num_pages):
        self.tag = {p: ("init", None) for p in range(num_pages)}
        self.lock = threading.Lock()
        self.failed_before_issue = set()
        self.late_writes = []

    def write(self, page, rid):
        with self.lock:
            if rid in self.failed_before_issue:
                self.late_writes.append((rid, page))
            self.tag[page] = ("loaded", rid)

    def read(self, pages):
        with self.lock:
            return {p: self.tag[p] for p in pages}


class FakePool:
    """The pool's side of a load on the stream model, in CtxPool.load's order. `slow`: requests whose loader starts
    late (seconds before its claim); `bad`: requests whose load fails after its issue, before it lands (a copy
    error, a generation read's check); `copy_s`: each page's copy time on the loader's stream. With
    `landed_after_h2d` (the worker then passes `after_readback` and `landed`) the load keeps the order the ctx
    side's load does: copies, `issued`, the read-back of each page right behind them on the same stream
    (`readback_s` each, queued over `readback_queue_s`; what it read in `readback_seen`), `after_readback`, the
    host's wait for the copies alone, `landed`, then the wait for the read-back."""

    timeline = False

    def __init__(self, device, copy_s=0.0):
        self.device = device
        self.copy_s = copy_s
        self.counts = {}
        self.load_copiers = []
        self.loader_streams = []
        self.slow = {}
        self.bad = set()
        self.landed_after_h2d = False
        self.readback_s = 0.0
        self.readback_queue_s = 0.0
        self.readback_seen = {}
        self.ended = 0  # loads the pool has returned
        self._ended_lock = threading.Lock()

    def close(self):
        pass

    def load(self, rid, pages, copier, **kw):
        try:
            return self._load(rid, pages, copier, **kw)
        finally:
            with self._ended_lock:
                self.ended += 1

    def _load(
        self,
        rid,
        pages,
        copier,
        *,
        wait_ready=None,
        stamps=None,
        queued_at=None,
        claim=None,
        issued=None,
        after_readback=None,
        landed=None,
    ):
        stream = self.loader_streams[copier]
        time.sleep(self.slow.get(rid, 0.0))
        if claim is not None and not claim():
            if after_readback is not None:
                after_readback(None)
            return SimpleNamespace(ok=False, reoffer=True, pages=0)
        if wait_ready is not None:
            wait_ready()
        device, copy_s = self.device, self.copy_s

        def copy(page):
            time.sleep(copy_s)
            device.write(page, rid)

        for _group, _hash, page in pages:
            stream.enqueue(lambda page=page: copy(page))
        copied = stream.record()
        if issued is not None:
            issued()
        if after_readback is not None:
            seen = self.readback_seen.setdefault(rid, {})
            readback_s = self.readback_s

            def read_back(page):
                time.sleep(readback_s)
                seen[page] = device.read([page])[page]

            for _group, _hash, page in pages:
                stream.enqueue(lambda page=page: read_back(page))
            time.sleep(self.readback_queue_s)
            after_readback(rid)
        if rid in self.bad:
            stream.drain()
            return SimpleNamespace(ok=False, reoffer=False, pages=len(pages))
        if landed is not None:
            copied.wait(timeout=30)
            landed()
        stream.drain()
        return SimpleNamespace(ok=True, reoffer=False, pages=len(pages))


def _start_ctx_pool(pool):
    def start(**kw):
        pool.loader_streams = list(kw["load_streams"])
        pool.load_copiers = list(range(len(pool.loader_streams)))
        return pool

    return start


def _llm_args():
    return SimpleNamespace(
        model="/models/test-model",
        kv_cache_config=SimpleNamespace(
            tokens_per_block=TPB, block_reuse_config=SimpleNamespace(swa_endpoint_rewind_tokens=0)
        ),
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        sparse_attention_config=None,
        enable_attention_dp=True,
        kv_connector_config=SimpleNamespace(
            connector="mooncake-store", mooncake_store=SimpleNamespace(run_dir=None)
        ),
    )


def _layout(num_pages):
    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import (
        KvCacheBufferRef,
        KvCacheLayerGroupLayout,
        KvCacheLayout,
        KvCacheRegion,
    )

    region = KvCacheRegion(
        base=0x1000,
        size=64,
        stride=64,
        num_slots=num_pages,
        buffers=(KvCacheBufferRef(layer_id=0, role="key"),),
    )
    group = KvCacheLayerGroupLayout(
        layer_group_id=GROUP, layer_ids=(0,), window_size=None, regions=(region,)
    )
    return KvCacheLayout(tokens_per_block=TPB, groups=(group,))


@contextlib.contextmanager
def pool_rank(
    tmp_path, monkeypatch, *, wait_pages=True, victims=False, num_pages=24, copy_s=0.0, threads=1
):
    """The worker in pool mode with `threads` pool loader threads, on the stream model; yields the rank."""
    import torch

    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.store_health import SELFTEST_ENV
    from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc

    config = tmp_path / "mooncake.json"
    config.write_text(
        '{"metadata_server": "http://127.0.0.1:8080/metadata", "master_server_address": '
        '"127.0.0.1:50051", "protocol": "tcp", "device_name": "", "global_segment_size": "1GiB", '
        '"local_buffer_size": "256MiB", "model_key": "test-model"}'
    )
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(config))
    monkeypatch.setenv("TRTLLM_KV_POOL", "unique")
    monkeypatch.setenv(SELFTEST_ENV, "0")
    monkeypatch.setenv(worker_module.LOAD_THREADS_ENV, str(threads))
    for name, on in (
        (worker_module.LOAD_WAIT_PAGES_ENV, wait_pages),
        (worker_module.VICTIM_PAGES_ENV, victims),
    ):
        if on:
            monkeypatch.setenv(name, "1")
        else:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        worker_module, "_open_store", lambda _c: pytest.fail("a Mooncake client in pool mode")
    )
    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    monkeypatch.setattr(torch.cuda, "Event", FakeCudaEvent)
    monkeypatch.setattr(
        torch.cuda, "is_available", lambda: False
    )  # no device; `queue_load` claims one to queue
    device = Device(num_pages)
    pool = FakePool(device, copy_s=copy_s)
    monkeypatch.setattr(kc, "start_ctx_pool", _start_ctx_pool(pool))
    executor = FakeStream()
    worker = None
    try:
        worker = worker_module.MooncakeStoreConnectorWorker(_llm_args())
        worker.register_kv_cache_layout(_layout(num_pages))
        yield SimpleNamespace(
            worker=worker,
            pool=pool,
            device=device,
            executor=executor,
            num_pages=num_pages,
            worker_module=worker_module,
        )
    finally:
        if worker is not None:
            worker.shutdown()
        worker_module._LOCAL_WORKER = None
        worker_module._LOCAL_WORKER_READY.clear()
        for stream in list(STREAMS.values()):
            stream.close()
        STREAMS.clear()


def queue_load(r, rid, pages, reservation, landing=None):
    """Queue one pool load of `pages` the way start_load_kv does (the executor's thread, a device claimed)."""
    import torch

    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store.metadata import (
        PageTransfer,
        PrefixLoadTransfers,
        RequestTransfers,
    )

    transfers = RequestTransfers(rid, [PageTransfer(bytes([p]) * 16, GROUP, p) for p in pages])
    load = PrefixLoadTransfers(
        reservation_id=reservation, is_async=True, transfers=transfers, landing=landing
    )
    original = torch.cuda.is_available
    torch.cuda.is_available = lambda: True
    try:
        r.worker._queue_async_load(load, r.executor)
    finally:
        torch.cuda.is_available = original
