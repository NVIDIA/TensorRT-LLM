# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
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
"""A /select burst against a coordinator whose UNIX accept queue is small."""

import asyncio
import errno
import json
import os
import shutil
import socket
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import aiohttp
import pytest

from tensorrt_llm.llmapi.disagg_utils import (
    CtxGenServerConfig,
    DisaggServerConfig,
    RouterConfig,
    ServerRole,
)
from tensorrt_llm.serve import coordinator_server
from tensorrt_llm.serve import disagg_coordinator as coordinator_module
from tensorrt_llm.serve import router as router_module
from tensorrt_llm.serve.coordinator_server import CoordinatorServer
from tensorrt_llm.serve.disagg_coordinator import CoordinatorClient, DisaggCoordinatorService
from tensorrt_llm.serve.openai_protocol import CompletionRequest, DisaggregatedParams
from tensorrt_llm.serve.router import CoordinatorDelegatingRouter

pytestmark = pytest.mark.cpu_only

ACCEPT_QUEUE = 8
BURST = 64
REQUEST_STALL_S = 0.025
BURST_STALL_S = 0.6
REQUEST_AUTH_KEY = "burst-test-key"


def _clear_prometheus_registry() -> None:
    """Clear the default Prometheus registry, which every coordinator of a test fills."""
    from prometheus_client import REGISTRY

    for collector in list(REGISTRY._collector_to_names):
        try:
            REGISTRY.unregister(collector)
        except Exception:  # noqa: BLE001
            pass


@pytest.fixture(autouse=True)
def _reset_prometheus_registry():
    """Each test starts its own coordinator, so none may find the previous one's metrics."""
    yield
    _clear_prometheus_registry()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _FakeWorker:
    """An HTTP worker that answers ``/health`` and ``/server_info``."""

    def __init__(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                body = json.dumps({}).encode() if self.path == "/server_info" else b""
                self.send_response(200 if self.path in ("/health", "/server_info") else 404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self._httpd.shutdown()


def _config(ctx_url: str, gen_url: str, num_workers: int = 1, **gen_router_args):
    servers = [
        CtxGenServerConfig(type=kind, hostname=url.split(":")[0], port=int(url.split(":")[1]))
        for kind, url in (("ctx", ctx_url), ("gen", gen_url))
    ]
    return DisaggServerConfig(
        server_configs=servers,
        # Both roles delegate to the coordinator, as in a served fleet.
        ctx_router_config=RouterConfig(type="load_balancing", server_role=ServerRole.CONTEXT),
        gen_router_config=RouterConfig(
            type="load_balancing", server_role=ServerRole.GENERATION, args=gen_router_args
        ),
        num_workers=num_workers,
        internal_request_auth_key=REQUEST_AUTH_KEY,
    )


def _client_factory(router, role, max_retries=1):
    from tensorrt_llm.serve.openai_client import OpenAIHttpClient

    return OpenAIHttpClient(router, role, 30, max_retries)


def _stalling(app, stall_s: float):
    """``app`` behind a blocking pause per HTTP request, like a coordinator whose loop stalls."""

    async def stalled_app(scope, receive, send):
        if scope["type"] == "http" and scope["path"] == "/select":
            time.sleep(stall_s)
        await app(scope, receive, send)

    return stalled_app


class _UdsCoordinator:
    """The coordinator's UNIX and TCP listeners, run as the implicit coordinator runs them."""

    def __init__(self, config: DisaggServerConfig, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(coordinator_server, "COORDINATOR_UDS_BACKLOG", ACCEPT_QUEUE)
        self._dir = tempfile.mkdtemp(prefix="coord-burst-")
        self.uds = os.path.join(self._dir, "coordinator.sock")
        self.url = f"{coordinator_module.COORDINATOR_UDS_SCHEME}{self.uds}"
        self._server = CoordinatorServer(
            DisaggCoordinatorService(config, _client_factory), request_auth_key=REQUEST_AUTH_KEY
        )
        self._server.app = _stalling(self._server.app, REQUEST_STALL_S)
        self.loop = asyncio.new_event_loop()
        self._task = self.loop.create_task(
            self._server("127.0.0.1", _free_port(), uds=self.uds, keep_alive_timeout=5)
        )
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.error = None

    def _run(self):
        try:
            self.loop.run_until_complete(self._task)
        except BaseException as error:  # noqa: BLE001
            self.error = error

    def stall(self, seconds: float) -> None:
        """Block the coordinator's event loop for ``seconds``."""
        self.loop.call_soon_threadsafe(time.sleep, seconds)

    def __enter__(self):
        self._thread.start()
        deadline = time.monotonic() + 60
        while not os.path.exists(self.uds):
            assert self.error is None, f"coordinator failed to start: {self.error!r}"
            assert time.monotonic() < deadline, "coordinator never bound its UNIX socket"
            time.sleep(0.05)
        return self

    def __exit__(self, *exc_info):
        for server in getattr(self._server, "servers", []):
            server.should_exit = True
        self._thread.join(timeout=30)
        if not self._thread.is_alive():
            self.loop.close()
        shutil.rmtree(self._dir, ignore_errors=True)


async def _wait_ready(url: str, timeout_s: float = 60.0) -> None:
    base = coordinator_module.coordinator_base_url(url)
    deadline = time.monotonic() + timeout_s
    async with coordinator_module.make_coordinator_session(url, REQUEST_AUTH_KEY) as session:
        while time.monotonic() < deadline:
            try:
                async with session.get(f"{base}/health", timeout=1) as resp:
                    if resp.status == 200:
                        return
            except aiohttp.ClientError:
                pass
            await asyncio.sleep(0.1)
    raise AssertionError("coordinator never became healthy")


def _request(request_id: int) -> CompletionRequest:
    return CompletionRequest(
        model="m",
        prompt="hello",
        disaggregated_params=DisaggregatedParams(
            request_type="generation_only", ctx_request_id=request_id
        ),
    )


async def _burst(coordinator: _UdsCoordinator, config: DisaggServerConfig):
    """Send BURST concurrent selects while the coordinator stalls; return the router and errors."""
    await _wait_ready(coordinator.url)
    client = CoordinatorClient(coordinator.url, config)
    try:
        router = client.gen_router
        assert isinstance(router, CoordinatorDelegatingRouter)
        coordinator.stall(BURST_STALL_S)
        await asyncio.sleep(0.05)
        results = await asyncio.gather(
            *(router.get_next_server(_request(i)) for i in range(1, BURST + 1)),
            return_exceptions=True,
        )
        return router, [r for r in results if isinstance(r, BaseException)]
    finally:
        await client.stop()


@pytest.mark.parametrize(
    ("bounded", "budget"),
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["unbounded-fixed-attempts", "bounded", "retry-budget", "default"],
)
def test_select_burst_against_a_small_accept_queue(monkeypatch, bounded, budget):
    """Without the bound or the budget a burst fails selects with ENOTCONN; with either it does not."""
    # Lower the floor so that the bound fits the small queue: 8 * 0.75 // 2 = 3 selects.
    monkeypatch.setattr(coordinator_module, "COORDINATOR_MIN_INFLIGHT_SELECTS", 1)
    monkeypatch.setattr(coordinator_module, "coordinator_uds_backlog", lambda: ACCEPT_QUEUE)
    if not bounded:
        monkeypatch.setattr(coordinator_module, "coordinator_select_slots", lambda *args: 0)
    if not budget:
        monkeypatch.setattr(router_module, "COORDINATOR_SELECT_RETRY_BUDGET_S", 0.0)
    with _FakeWorker() as ctx0, _FakeWorker() as gen0:
        config = _config(ctx0.url, gen0.url)
        with _UdsCoordinator(config, monkeypatch) as coordinator:
            router, failures = asyncio.run(_burst(coordinator, config))
    assert router._max_inflight_selects == (3 if bounded else 0)
    if not bounded and not budget:
        assert failures, "the burst never filled the accept queue"
        assert all(isinstance(f, aiohttp.ClientConnectionError) for f in failures), failures
        assert errno.ENOTCONN in {getattr(f, "errno", None) for f in failures}
        return
    assert failures == []
    if bounded:
        # The bound keeps the fleet's connects within the queue, so none fails.
        assert router._select_retries == 0
    else:
        assert router._select_retries > 0


def _fill_accept_queue(uds: str) -> list:
    """Connect raw sockets to a stalled listener until its accept queue is full."""
    sockets = []
    for _ in range(4 * ACCEPT_QUEUE):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.setblocking(False)
        try:
            sock.connect(uds)
        except BlockingIOError:
            sock.close()
            break
        sockets.append(sock)
    return sockets


async def _refresh_through_a_full_queue(coordinator: _UdsCoordinator, config) -> tuple:
    """Poll the coordinator while its accept queue is full; return readiness and poll time."""
    await _wait_ready(coordinator.url)
    client = CoordinatorClient(coordinator.url, config)
    sockets = []
    try:
        await client.start()
        assert await client.is_ready()
        # The probe's pooled connection expires first, so the next poll opens a new one.
        await asyncio.sleep(coordinator_module.COORDINATOR_KEEPALIVE_TIMEOUT_S + 0.5)
        coordinator.stall(2.0)
        await asyncio.sleep(0.05)
        sockets = _fill_accept_queue(coordinator.uds)
        assert 0 < len(sockets) < 4 * ACCEPT_QUEUE, "the accept queue never filled"
        started = time.monotonic()
        ready = await client._refresh_coordinator_state()
        return ready, time.monotonic() - started
    finally:
        for sock in sockets:
            sock.close()
        await client.stop()


@pytest.mark.parametrize("grace", [True, False], ids=["recent-snapshot", "no-grace"])
def test_cluster_info_poll_through_a_full_accept_queue(monkeypatch, grace):
    """A poll that fails in transport keeps the last readiness while the snapshot is recent."""
    if not grace:
        monkeypatch.setattr(coordinator_module, "COORDINATOR_READINESS_GRACE_S", 0.0)
    with _FakeWorker() as ctx0, _FakeWorker() as gen0:
        config = _config(ctx0.url, gen0.url)
        with _UdsCoordinator(config, monkeypatch) as coordinator:
            ready, poll_s = asyncio.run(_refresh_through_a_full_queue(coordinator, config))
    # The poll failed at once instead of waiting out the stall.
    assert poll_s < 1.0
    assert ready is grace


async def _sign_with(client: CoordinatorClient, url: str, key: str) -> None:
    """Sign the client's next requests with ``key``."""
    await client.session.close()
    client._session = coordinator_module.make_coordinator_session(url, key)


async def _refresh_after_a_refusal(coordinator: _UdsCoordinator, config) -> list:
    """Readiness of a ready poll, a refused poll, then a poll that fails in transport."""
    await _wait_ready(coordinator.url)
    client = CoordinatorClient(coordinator.url, config)
    sockets = []
    try:
        await client.start()
        seen = [await client._refresh_coordinator_state()]
        await _sign_with(client, coordinator.url, "another-key")
        seen.append(await client._refresh_coordinator_state())
        await _sign_with(client, coordinator.url, REQUEST_AUTH_KEY)
        coordinator.stall(2.0)
        await asyncio.sleep(0.05)
        sockets = _fill_accept_queue(coordinator.uds)
        assert 0 < len(sockets) < 4 * ACCEPT_QUEUE, "the accept queue never filled"
        seen.append(await client._refresh_coordinator_state())
        return seen
    finally:
        for sock in sockets:
            sock.close()
        await client.stop()


def test_a_refused_poll_ends_the_readiness_grace(monkeypatch):
    """After an explicit refusal, a poll that fails in transport no longer restores readiness."""
    with _FakeWorker() as ctx0, _FakeWorker() as gen0:
        config = _config(ctx0.url, gen0.url)
        with _UdsCoordinator(config, monkeypatch) as coordinator:
            seen = asyncio.run(_refresh_after_a_refusal(coordinator, config))
    assert seen == [True, False, False]
