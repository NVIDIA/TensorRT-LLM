# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``aget_stats`` awaits the stats RPC instead of blocking the event loop, for a model that opts in.

IPC and RPC proxies; the opt-in is ``RuntimeHooks.async_stats_rpc``. Records match the blocking path.
"""

import asyncio
import concurrent.futures
import json
import threading
from types import SimpleNamespace

import pytest

from tensorrt_llm.executor import utils as stats_rpc_mod
from tensorrt_llm.executor.rpc_proxy import GenerationExecutorRpcProxy
from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy

pytestmark = pytest.mark.cpu_only

_RECORDS = [{"iter": i, "numActiveRequests": i % 3} for i in range(5)]


class _RpcGate:
    """Holds a fake RPC until the event loop releases it, or until ``timeout`` passes."""

    def __init__(self, timeout):
        self.timeout = timeout
        self.started = threading.Event()
        self.release = threading.Event()
        self.released_by_loop = None

    def hold(self):
        self.started.set()
        self.released_by_loop = self.release.wait(self.timeout)


class _FakeCall:
    def __init__(self, pool, gate):
        self._pool, self._gate = pool, gate

    def _run(self):
        self._gate.hold()
        return [json.dumps(r) for r in _RECORDS]

    def remote(self, timeout=None):
        return self._run()

    def remote_future(self, timeout=None):
        return self._pool.submit(self._run)


class _FakeRpcClient:
    def __init__(self, pool, gate, opted_in):
        self._pool, self._gate = pool, gate
        self.opted_in = opted_in

    def async_stats_rpc_opted_in(self):
        return SimpleNamespace(remote=lambda timeout=None: self.opted_in)

    def fetch_stats_wait_async(self, timeout=None):
        return _FakeCall(self._pool, self._gate)


@pytest.fixture
def pool():
    p = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    yield p
    p.shutdown(wait=True)


def _bare(cls, client):
    executor = cls.__new__(cls)
    executor._is_llm_executor = True
    executor._iter_stats_result = None
    executor._iter_kv_events_result = None
    executor.rpc_client = client
    return executor


@pytest.mark.parametrize("cls", [GenerationExecutorProxy, GenerationExecutorRpcProxy])
@pytest.mark.parametrize("async_rpc", [False, True], ids=["model_not_opted_in", "opted_in"])
def test_event_loop_runs_during_rpc(cls, async_rpc, pool, monkeypatch):
    """Only a model that opts in awaits the RPC; every other model keeps the blocking RPC."""
    monkeypatch.setattr(stats_rpc_mod, "_ASYNC_STATS_RPC", True)
    # The RPC returns only once an event-loop task releases it. A blocking RPC holds the loop, so
    # no task can release it and it runs out its (short) hold; the outcome does not depend on
    # timing. An awaited RPC is released as soon as the loop runs; the long bound only catches a
    # loop that never does.
    gate = _RpcGate(timeout=30.0 if async_rpc else 0.3)

    async def main():
        async def releaser():
            while not gate.started.is_set():
                await asyncio.sleep(0.001)
            gate.release.set()

        task = asyncio.create_task(releaser())
        executor = _bare(cls, _FakeRpcClient(pool, gate, opted_in=async_rpc))
        records = [stat async for stat in executor.aget_stats(timeout=0.05)]
        await task
        return records

    records = asyncio.run(main())
    assert records == _RECORDS
    assert gate.released_by_loop is async_rpc
