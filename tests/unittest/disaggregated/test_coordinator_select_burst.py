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
"""The /select in-flight bound against a UNIX coordinator that is slow or stops answering."""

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
from unittest.mock import patch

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
from tensorrt_llm.serve.coordinator_server import CoordinatorServer
from tensorrt_llm.serve.disagg_coordinator import CoordinatorClient, DisaggCoordinatorService
from tensorrt_llm.serve.openai_protocol import CompletionRequest, DisaggregatedParams
from tensorrt_llm.serve.router import CoordinatorDelegatingRouter, LoadBalancingRouter

pytestmark = pytest.mark.cpu_only

ACCEPT_QUEUE = 8
BURST = 64
REQUEST_STALL_S = 0.025
BURST_STALL_S = 0.6
REQUEST_AUTH_KEY = "burst-test-key"
# Far longer than the two local connects that fill a router's slots.
SELECT_TIMEOUT_S = 1.0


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
    """Send BURST concurrent selects while the coordinator stalls.

    Returns the router, the number of /select POSTs it sent and the errors.
    """
    await _wait_ready(coordinator.url)
    client = CoordinatorClient(coordinator.url, config)
    try:
        router = client.gen_router
        assert isinstance(router, CoordinatorDelegatingRouter)
        coordinator.stall(BURST_STALL_S)
        await asyncio.sleep(0.05)
        with patch.object(client.session, "post", wraps=client.session.post) as post:
            results = await asyncio.gather(
                *(router.get_next_server(_request(i)) for i in range(1, BURST + 1)),
                return_exceptions=True,
            )
        selects = sum(call.args[0].endswith("/select") for call in post.call_args_list)
        return router, selects, [r for r in results if isinstance(r, BaseException)]
    finally:
        await client.stop()


@pytest.mark.parametrize("bounded", [False, True], ids=["unbounded", "bounded"])
def test_select_burst_against_a_small_accept_queue(monkeypatch, bounded):
    """Without the in-flight bound a burst fails selects with ENOTCONN; with it, none fails."""
    # Lower the floor so that the bound fits the small queue: 8 * 0.75 // 2 = 3 selects.
    monkeypatch.setattr(coordinator_module, "COORDINATOR_MIN_INFLIGHT_SELECTS", 1)
    monkeypatch.setattr(coordinator_module, "coordinator_uds_backlog", lambda: ACCEPT_QUEUE)
    if not bounded:
        monkeypatch.setattr(coordinator_module, "coordinator_select_slots", lambda *args: 0)
    with _FakeWorker() as ctx0, _FakeWorker() as gen0:
        config = _config(ctx0.url, gen0.url)
        with _UdsCoordinator(config, monkeypatch) as coordinator:
            router, selects, failures = asyncio.run(_burst(coordinator, config))
    assert router._max_inflight_selects == (3 if bounded else 0)
    if not bounded:
        assert failures, "the burst never filled the accept queue"
        assert all(isinstance(f, aiohttp.ClientConnectionError) for f in failures), failures
        assert errno.ENOTCONN in {getattr(f, "errno", None) for f in failures}
        return
    assert failures == []
    # The bound keeps the fleet's connects within the queue, so none fails or is retried.
    assert selects == BURST


async def _select_behind_stalled_selects(uds: str) -> tuple[list, float]:
    """Fill a router's two slots with selects that get no reply, then queue six more.

    Returns the outcome of every select and how long the queued ones took after the slots filled.
    """
    stalled_selects = []
    slots_held = asyncio.Event()

    async def stall_selects(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        # Hold each /select without a reply; drop any other request (a /finish) at once.
        if (await reader.readline()).startswith(b"POST /select "):
            stalled_selects.append(writer)
            if len(stalled_selects) == 2:
                slots_held.set()
            await reader.read()
        writer.close()

    listener = await asyncio.start_unix_server(stall_selects, path=uds)
    router = CoordinatorDelegatingRouter(
        f"{coordinator_module.COORDINATOR_UDS_SCHEME}{uds}",
        LoadBalancingRouter(server_role=None, servers=["s1"]),
        "generation",
        request_timeout_s=SELECT_TIMEOUT_S,
        max_inflight_selects=2,
    )
    try:
        holding = [asyncio.create_task(router.get_next_server(_request(i))) for i in (1, 2)]
        held = asyncio.create_task(slots_held.wait())
        await asyncio.wait([held, *holding], timeout=30, return_when=asyncio.FIRST_COMPLETED)
        assert slots_held.is_set(), holding
        held_at = time.monotonic()
        queued = await asyncio.gather(
            *(router.get_next_server(_request(i)) for i in range(3, 9)), return_exceptions=True
        )
        elapsed = time.monotonic() - held_at
        outcomes = await asyncio.gather(*holding, return_exceptions=True)
    finally:
        listener.close()
        await router.close()
        await listener.wait_closed()
    return [*outcomes, *queued], elapsed


def test_coordinator_select_slot_wait_counts_toward_the_timeout():
    """Selects queued behind stalled ones fail within one select timeout of the slots filling."""
    with tempfile.TemporaryDirectory(dir="/tmp") as root:
        outcomes, elapsed = asyncio.run(
            _select_behind_stalled_selects(os.path.join(root, "coordinator.sock"))
        )
    assert all(isinstance(outcome, asyncio.TimeoutError) for outcome in outcomes), outcomes
    # Without a deadline on the slot wait, the last pair ends about four timeouts after the stall.
    assert elapsed < 2 * SELECT_TIMEOUT_S
