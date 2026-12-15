# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU tests for trtllm-serve multi-frontend serving, against a fake launcher."""

import asyncio
import http.client
import logging
import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager, nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import httpx
import msgspec
import pytest
import uvicorn
from aiohttp import web
from fastapi import FastAPI, Request, Response
from fastapi.testclient import TestClient
from starlette.routing import Match, Route
from test_common.serve import app_factory
from test_common.serve.app_factory import AggConfig, isolated_serve_env

from tensorrt_llm._utils import AdjustedSteadyClock
from tensorrt_llm.llmapi.disagg_utils import DisaggClusterConfig, ServerRole
from tensorrt_llm.serve import _frontend_processes, openai_server
from tensorrt_llm.serve._base.routing import ServerCapabilities, attach_routers
from tensorrt_llm.serve._frontend_processes import _watch_attached_frontends
from tensorrt_llm.serve.api.ops.system.serving import SystemServing
from tensorrt_llm.serve.multi_frontend import (
    FORWARDED_ROUTES,
    AttachedFrontendWatchdog,
    LauncherForwarder,
    MultiFrontendServing,
    SharedClockOffset,
)
from tensorrt_llm.serve.openai_server import OpenAIServer

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def frontend_tmp_path() -> Iterator[Path]:
    """Short, so socket paths stay under the AF_UNIX path limit."""
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="tllm-mf-") as directory:
        yield Path(directory)


class _FakeLauncher:
    """aiohttp app on a Unix socket standing in for the launcher's uvicorn."""

    def __init__(self, path: str, health_status: int = 200) -> None:
        self.path = path
        self.health_status = health_status
        self.health_hits = 0
        self.seen = []
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        assert self._ready.wait(10), "fake launcher did not start"

    def _serve(self) -> None:
        asyncio.set_event_loop(self._loop)

        async def echo(request: web.Request) -> web.Response:
            self.seen.append(
                (request.method, request.path_qs, await request.read(), dict(request.headers))
            )
            return web.json_response(
                {"path": request.path_qs}, status=201 if request.method == "POST" else 200
            )

        async def health(_: web.Request) -> web.Response:
            self.health_hits += 1
            return web.Response(status=self.health_status)

        app = web.Application()
        app.router.add_get("/health", health)
        app.router.add_route("*", "/{tail:.*}", echo)
        self._runner = web.AppRunner(app)
        self._loop.run_until_complete(self._runner.setup())
        self._loop.run_until_complete(web.UnixSite(self._runner, self.path).start())
        self._ready.set()
        self._loop.run_forever()

    def close(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(10)
        self._loop.run_until_complete(self._runner.cleanup())
        self._loop.close()


def _attached_server(forwarder: LauncherForwarder) -> OpenAIServer:
    """An attached-frontend OpenAIServer with just enough state to route."""

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await forwarder.close()

    server = object.__new__(OpenAIServer)
    server.app = FastAPI(lifespan=lifespan)
    server.generator = SimpleNamespace(
        _executor=SimpleNamespace(resource_governor_queue=None),
        args=SimpleNamespace(
            return_perf_metrics=False, memory_monitor_config=None, num_serve_frontends=1
        ),
    )
    server.use_harmony = False
    server._enable_rl_control_endpoints = False
    server._enable_runtime_control_endpoints = False
    server.resource_governor = None
    server._launcher_forwarder = forwarder
    # The order OpenAIServer.__init__ registers them in: the system router
    # (/health, /version, /v1/models) first, then the launcher forwarding
    # routes, then the local table.
    server.app.state.ops_serving_system = SystemServing(model="m", health_probe=lambda: True)
    attach_routers(server.app, ServerCapabilities.for_role(None))
    server._register_launcher_forwarding_routes()
    server.register_routes()
    return server


def test_attached_server_forwards_launcher_owned_routes(tmp_path) -> None:
    launcher = _FakeLauncher(str(tmp_path / "launcher.sock"))
    forwarder = LauncherForwarder(launcher.path)
    server = _attached_server(forwarder)

    # Every launcher-owned route resolves to the forwarder before its local handler.
    for method, template in FORWARDED_ROUTES:
        path = template.replace("{rest:path}", "b1/cancel")
        scope = {"type": "http", "method": method, "path": path, "path_params": {}}
        first = next(r for r in server.app.routes if r.matches(scope)[0] == Match.FULL)
        assert isinstance(first, Route)
        assert first.endpoint == forwarder.forward, f"{method} {path} is answered locally"

    body = msgspec.msgpack.encode({"requests": []})
    try:
        with TestClient(server.app) as client:
            r = client.get("/metrics?limit=3")
            assert (r.status_code, r.json()) == (200, {"path": "/metrics?limit=3"})
            # The body is replayed byte for byte, so its codec header must travel
            # with it, and so must auth headers a launcher --middleware checks.
            r = client.post(
                "/v1/messages/batches",
                content=body,
                headers={"x-trtllm-msgpack": "1", "x-api-key": "secret"},
            )
            assert r.status_code == 201
            assert client.get("/version").status_code == 200  # stays local
    finally:
        launcher.close()
    assert len(launcher.seen) == 2
    _, path, seen_body, headers = launcher.seen[-1]
    headers = {k.lower(): v for k, v in headers.items()}
    assert (path, seen_body) == ("/v1/messages/batches", body)
    assert headers["x-trtllm-msgpack"] == "1" and headers["x-api-key"] == "secret"
    assert headers["host"] != "testserver"  # hop-by-hop headers are not replayed

    with TestClient(server.app) as client:
        r = client.get("/metrics")
        assert r.status_code == 503 and "unavailable" in r.json()["error"]
        assert "x-should-retry" not in r.headers


def test_forwarding_timeout_warns_that_a_delivered_post_can_still_execute(tmp_path: Path) -> None:
    payload = {"requests": []}
    seen = []

    async def run() -> None:
        launcher = FastAPI()
        created = asyncio.Event()
        release = asyncio.Event()
        completed = asyncio.Event()

        @launcher.post("/v1/messages/batches")
        async def create_batch(request: Request) -> dict:
            seen.append(await request.json())
            created.set()
            await release.wait()
            completed.set()
            return {"id": "batch-1"}

        path = str(tmp_path / "launcher.sock")
        async with _serving_launcher(launcher, path):
            forwarder = LauncherForwarder(path, timeout_s=1.0)
            frontend = FastAPI()
            frontend.add_api_route("/v1/messages/batches", forwarder.forward, methods=["POST"])
            try:
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=frontend), base_url="http://frontend"
                ) as client:
                    forwarding = asyncio.create_task(
                        client.post("/v1/messages/batches", json=payload)
                    )
                    await asyncio.wait_for(created.wait(), timeout=5)
                    response = await forwarding
                assert not completed.is_set()
                release.set()
                await asyncio.wait_for(completed.wait(), timeout=5)
            finally:
                release.set()
                await forwarder.close()

        assert seen == [payload]
        assert response.status_code == 504
        assert response.headers["x-should-retry"] == "false"
        assert "may still be processed" in response.json()["error"]

    asyncio.run(run())


def _capture_http_servers(monkeypatch: pytest.MonkeyPatch) -> list[uvicorn.Server]:
    servers = []
    create_server = openai_server.create_uvicorn_server

    def capture(config: uvicorn.Config) -> uvicorn.Server:
        server = create_server(config)
        servers.append(server)
        return server

    monkeypatch.setattr(openai_server, "create_uvicorn_server", capture)
    return servers


@asynccontextmanager
async def _serving_launcher(app: FastAPI, path: str) -> AsyncIterator[uvicorn.Server]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(path)
        server = uvicorn.Server(
            uvicorn.Config(
                app, http="h11", loop="asyncio", lifespan="off", log_config=None, log_level=None
            )
        )
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            await _wait_for(lambda: server.started)
            yield server
        finally:
            server.should_exit = True
            await asyncio.wait_for(serving, timeout=10)


@contextmanager
def _isolated_uvicorn_logging(tmp_path: Path) -> Iterator[None]:
    def logger_state(logger: logging.Logger) -> tuple:
        return (
            logger.level,
            tuple(logger.handlers),
            tuple(logger.filters),
            logger.propagate,
            logger.disabled,
        )

    loggers = [logging.getLogger()]
    loggers.extend(
        logger
        for logger in logging.root.manager.loggerDict.values()
        if isinstance(logger, logging.Logger)
    )
    before = {logger: logger_state(logger) for logger in loggers}
    unrelated_log = tmp_path / "unrelated.log"
    unrelated_handler = logging.FileHandler(unrelated_log)

    def config_without_logging(app: FastAPI, **kwargs: Any) -> uvicorn.Config:
        kwargs["log_config"] = None
        kwargs["log_level"] = None
        return uvicorn.Config(app, **kwargs)

    try:
        with mock.patch.object(
            openai_server, "uvicorn", SimpleNamespace(Config=config_without_logging)
        ):
            yield
    finally:
        try:
            assert {logger: logger_state(logger) for logger in loggers} == before
            assert unrelated_handler.stream is not None
            assert not unrelated_handler.stream.closed
            unrelated_handler.emit(logging.makeLogRecord({"msg": "logging remains usable"}))
            unrelated_handler.flush()
            assert unrelated_log.read_text().strip() == "logging remains usable"
        finally:
            unrelated_handler.close()


def test_attached_frontend_waits_for_launcher_http_before_accepting_requests(
    monkeypatch: pytest.MonkeyPatch,
    frontend_tmp_path: Path,
) -> None:
    servers = _capture_http_servers(monkeypatch)

    async def run(tmp_path: Path) -> None:
        with isolated_serve_env(tmp_path) as env:
            attached = env.build_openai_server(AggConfig(multi_frontend_attached=True))
            launcher = FastAPI()
            health_seen = asyncio.Event()
            ready = asyncio.Event()
            seen = []

            @launcher.get("/health")
            async def health() -> dict:
                health_seen.set()
                await ready.wait()
                return {}

            @launcher.post("/steady_clock_offset")
            @launcher.post("/v1/messages/batches")
            async def record(request: Request) -> dict:
                seen.append((request.url.path, await request.json()))
                return {"id": "batch-1"}

            async with AsyncExitStack() as stack:
                frontend_socket = stack.enter_context(socket.socket())
                frontend_socket.bind(("127.0.0.1", 0))
                address = f"http://127.0.0.1:{frontend_socket.getsockname()[1]}"
                await stack.enter_async_context(
                    _serving_launcher(
                        launcher, str(tmp_path / "multi_frontend_ipc" / "launcher.sock")
                    )
                )
                frontend_task = asyncio.create_task(
                    attached(
                        "127.0.0.1", frontend_socket.getsockname()[1], sockets=[frontend_socket]
                    )
                )
                try:
                    await _wait_for(lambda: bool(servers))
                    frontend_server = servers[0]
                    await _wait_for(lambda: health_seen.is_set() or frontend_server.started)
                    assert not frontend_server.started
                    async with httpx.AsyncClient(base_url=address, timeout=1.0) as client:
                        with pytest.raises(httpx.ConnectError):
                            await client.post("/v1/messages/batches", json={"requests": []})
                        assert not seen
                        ready.set()
                        await _wait_for(lambda: frontend_server.started)
                        assert (await client.get("/health")).status_code == 200
                        assert (
                            await client.post("/steady_clock_offset", json=1.25)
                        ).status_code == 200
                        assert (
                            await client.post("/v1/messages/batches", json={"requests": []})
                        ).status_code == 200
                    assert seen == [
                        ("/steady_clock_offset", 1.25),
                        ("/v1/messages/batches", {"requests": []}),
                    ]
                finally:
                    ready.set()
                    if servers:
                        servers[0].should_exit = True
                    await asyncio.wait_for(frontend_task, timeout=10)

    with _isolated_uvicorn_logging(frontend_tmp_path):
        asyncio.run(run(frontend_tmp_path))


def test_attached_frontend_waits_beyond_the_launchers_ready_deadline(
    monkeypatch: pytest.MonkeyPatch,
    frontend_tmp_path: Path,
) -> None:
    servers = _capture_http_servers(monkeypatch)

    async def run(tmp_path: Path) -> None:
        with isolated_serve_env(tmp_path) as env:
            attached = env.build_openai_server(
                AggConfig(
                    multi_frontend_attached=True, env=(("TLLM_FRONTEND_READY_TIMEOUT", "0.1"),)
                )
            )
            launcher = FastAPI()
            entered = asyncio.Event()
            release = asyncio.Event()

            @launcher.get("/health")
            async def health() -> dict:
                entered.set()
                await release.wait()
                return {}

            path = str(tmp_path / "multi_frontend_ipc" / "launcher.sock")
            async with _serving_launcher(launcher, path):
                serving = asyncio.create_task(attached("127.0.0.1", 0))
                control = LauncherForwarder(path)
                try:
                    await asyncio.wait_for(entered.wait(), timeout=5)
                    assert await control.get_status("/health", timeout_s=0.1) is None
                    release.set()
                    await _wait_for(lambda: servers[0].started or serving.done())
                    assert servers[0].started, serving.exception()
                finally:
                    release.set()
                    if servers:
                        servers[0].should_exit = True
                    await asyncio.wait_for(
                        asyncio.gather(serving, return_exceptions=True), timeout=10
                    )
                    await control.close()

    with _isolated_uvicorn_logging(frontend_tmp_path):
        asyncio.run(run(frontend_tmp_path))


@contextmanager
def _frontend_listener_sockets(
    count: int, stride: int
) -> Iterator[tuple[int, list[socket.socket], list[socket.socket]]]:
    for attempt in range(50):
        stack = ExitStack()
        shared = []
        affinity = []
        port = 0
        try:
            for frontend in range(count):
                listener = stack.enter_context(socket.socket())
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                listener.bind(("127.0.0.1", port))
                port = listener.getsockname()[1]
                shared.append(listener)
            if port + count * stride > 65535:
                raise OSError("Affinity layout exceeds the TCP port range")
            for frontend in range(count):
                listener = stack.enter_context(socket.socket())
                listener.bind(("127.0.0.1", port + stride * (frontend + 1)))
                affinity.append(listener)
        except OSError:
            stack.close()
            continue
        with stack:
            yield port, shared, affinity
        return
    raise RuntimeError("No available frontend socket layout")


@pytest.mark.parametrize("start_attached", [True, False])
@pytest.mark.parametrize("use_disagg_cluster", [True, False])
def test_cluster_registration_waits_for_attached_affinity_listeners(
    monkeypatch: pytest.MonkeyPatch,
    frontend_tmp_path: Path,
    start_attached: bool,
    use_disagg_cluster: bool,
) -> None:
    captured = []
    create_server = openai_server.create_uvicorn_server

    def capture(config: uvicorn.Config) -> uvicorn.Server:
        server = create_server(config)
        server.capture_signals = nullcontext
        captured.append(server)
        return server

    monkeypatch.setattr(openai_server, "create_uvicorn_server", capture)
    monkeypatch.setenv("TLLM_FRONTEND_READY_TIMEOUT", "5" if start_attached else "0.1")

    async def run() -> None:
        registered = asyncio.Event()
        affinity_probe_completed = asyncio.Event()
        health_entered = asyncio.Event()
        release_health = asyncio.Event()
        listening_at_registration = []
        storage = mock.AsyncMock()
        storage.delete.return_value = True

        with ExitStack() as stack:
            num_frontends = 3 if start_attached and not use_disagg_cluster else 2
            port, shared, affinity = stack.enter_context(
                _frontend_listener_sockets(num_frontends, 7)
            )
            connect = asyncio.open_connection

            async def observe_connection(host: str, target_port: int, **kwargs: Any) -> tuple:
                try:
                    return await connect(host, target_port, **kwargs)
                finally:
                    if target_port == port + 14:
                        affinity_probe_completed.set()

            stack.enter_context(mock.patch.object(asyncio, "open_connection", observe_connection))
            path = str(frontend_tmp_path / "launcher.sock")
            constructor = openai_server.OpenAIServer
            servers = []
            for frontend in range(num_frontends):
                environment = stack.enter_context(
                    isolated_serve_env(frontend_tmp_path / f"frontend-{frontend}")
                )

                def configure(frontend: int = frontend, **kwargs: Any) -> OpenAIServer:
                    kwargs["multi_frontend_serving"] = MultiFrontendServing(
                        launcher_uds=path,
                        is_launcher=frontend == 0,
                        launcher_pid=os.getppid() if frontend else None,
                        frontend_id=frontend,
                        num_frontends=num_frontends,
                    )
                    kwargs["generator"].args.serve_frontend_affinity_port_stride = 7
                    if frontend == 0 and use_disagg_cluster:
                        kwargs["disagg_cluster_config"] = DisaggClusterConfig(
                            cluster_uri="http://127.0.0.1:9", cluster_name="test"
                        )
                    return constructor(**kwargs)

                with mock.patch.object(app_factory, "OpenAIServer", configure):
                    servers.append(
                        environment.build_openai_server(AggConfig(role=ServerRole.CONTEXT))
                    )

            async def register(*args: Any, **kwargs: Any) -> bool:
                try:
                    _, writer = await asyncio.open_connection("127.0.0.1", port + 14)
                except OSError:
                    listening_at_registration.append(False)
                else:
                    writer.close()
                    await writer.wait_closed()
                    listening_at_registration.append(True)
                registered.set()
                return True

            async def hold_health(
                request: Request, call_next: Callable[[Request], Awaitable[Response]]
            ) -> Response:
                if (
                    request.url.path == "/health"
                    and request.headers.get("x-test-health-probe") != "1"
                ):
                    health_entered.set()
                    await release_health.wait()
                return await call_next(request)

            storage.set.side_effect = register
            stack.enter_context(
                mock.patch.object(
                    openai_server, "create_cluster_storage_client", return_value=storage
                )
            )
            servers[0].app.middleware("http")(hold_health)
            listener = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
            listener.bind(path)
            listener.listen()
            tasks = []
            try:
                if start_attached:
                    tasks.append(
                        asyncio.create_task(
                            servers[1]("127.0.0.1", port, sockets=[shared[1], affinity[1]])
                        )
                    )
                    await _wait_for(lambda: len(captured) == 1)
                launcher = asyncio.create_task(
                    servers[0]("127.0.0.1", port, sockets=[shared[0], affinity[0], listener])
                )
                tasks.append(launcher)
                if start_attached:
                    await asyncio.wait_for(health_entered.wait(), timeout=5)
                    async with httpx.AsyncClient(
                        base_url=f"http://127.0.0.1:{port}",
                        headers={"x-test-health-probe": "1"},
                    ) as client:
                        assert (await client.get("/health")).status_code == 503
                    await asyncio.wait_for(affinity_probe_completed.wait(), timeout=5)
                    assert not registered.is_set()
                    release_health.set()
                    if not use_disagg_cluster:
                        await _wait_for(lambda: captured[0].started, timeout=5)
                        async with httpx.AsyncClient(
                            base_url=f"http://127.0.0.1:{port + 14}"
                        ) as client:
                            assert (await client.get("/health")).status_code == 503
                        tasks.append(
                            asyncio.create_task(
                                servers[2]("127.0.0.1", port, sockets=[shared[2], affinity[2]])
                            )
                        )
                    if use_disagg_cluster:
                        await asyncio.wait_for(registered.wait(), timeout=5)
                        assert listening_at_registration == [True]
                    else:
                        storage.set.assert_not_awaited()
                    async with httpx.AsyncClient(
                        base_url=f"http://127.0.0.1:{port}",
                        headers={"x-test-health-probe": "1"},
                    ) as client:

                        async def wait_for_ready_health() -> None:
                            while (await client.get("/health")).status_code != 200:
                                await asyncio.sleep(0.01)

                        await asyncio.wait_for(wait_for_ready_health(), timeout=5)
                    async with httpx.AsyncClient(
                        base_url=f"http://127.0.0.1:{port + 14}"
                    ) as client:
                        assert (await client.get("/health")).status_code == 200
                else:
                    with pytest.raises(
                        RuntimeError, match="affinity ports.*TLLM_FRONTEND_READY_TIMEOUT"
                    ):
                        await asyncio.wait_for(launcher, timeout=5)
                    storage.set.assert_not_awaited()
            finally:
                release_health.set()
                for server in captured:
                    server.should_exit = True
                await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=10)

    with _isolated_uvicorn_logging(frontend_tmp_path):
        asyncio.run(run())


def test_attached_frontend_requires_launcher_pid(frontend_tmp_path: Path) -> None:
    def configure(**kwargs: Any) -> OpenAIServer:
        kwargs["multi_frontend_serving"] = MultiFrontendServing(
            launcher_uds=str(frontend_tmp_path / "launcher.sock"),
            is_launcher=False,
        )
        return OpenAIServer(**kwargs)

    with isolated_serve_env(frontend_tmp_path) as environment:
        with mock.patch.object(app_factory, "OpenAIServer", configure):
            with pytest.raises(ValueError, match="launcher_pid is required"):
                environment.build_openai_server(AggConfig())


@pytest.mark.parametrize(
    "registration_stage", ["affinity_wait", "storage_start", "storage_start_during_drain"]
)
def test_cluster_shutdown_does_not_register_a_starting_worker(
    monkeypatch: pytest.MonkeyPatch,
    frontend_tmp_path: Path,
    registration_stage: str,
) -> None:
    captured = _capture_http_servers(monkeypatch)

    async def run() -> None:
        waiting = asyncio.Event()
        release_registration = asyncio.Event()
        registration_settled = asyncio.Event()
        metrics_closing = asyncio.Event()
        release_metrics = asyncio.Event()
        request_entered = asyncio.Event()
        release_request = asyncio.Event()
        storage = mock.AsyncMock()
        storage.delete.return_value = True

        async def start_storage() -> None:
            if registration_stage != "affinity_wait":
                task = asyncio.current_task()
                assert task is not None
                task.add_done_callback(lambda finished: registration_settled.set())
                waiting.set()
                await release_registration.wait()

        async def register(*args: Any, **kwargs: Any) -> bool:
            registration_settled.set()
            return True

        storage.start.side_effect = start_storage
        storage.set.side_effect = register
        with ExitStack() as stack:
            port, shared, affinity = stack.enter_context(_frontend_listener_sockets(2, 7))
            connect = asyncio.open_connection

            async def observe_connection(host: str, target_port: int, **kwargs: Any) -> tuple:
                try:
                    return await connect(host, target_port, **kwargs)
                except OSError:
                    if registration_stage == "affinity_wait" and target_port == port + 14:
                        waiting.set()
                        try:
                            await release_registration.wait()
                        except asyncio.CancelledError:
                            registration_settled.set()
                            raise
                    raise

            stack.enter_context(mock.patch.object(asyncio, "open_connection", observe_connection))
            environment = stack.enter_context(isolated_serve_env(frontend_tmp_path))
            constructor = openai_server.OpenAIServer

            def configure(**kwargs: Any) -> OpenAIServer:
                kwargs["multi_frontend_serving"] = MultiFrontendServing(
                    launcher_uds=str(frontend_tmp_path / "launcher.sock"),
                    is_launcher=True,
                    frontend_id=0,
                    num_frontends=2,
                )
                kwargs["generator"].args.serve_frontend_affinity_port_stride = 7
                kwargs["disagg_cluster_config"] = DisaggClusterConfig(
                    cluster_uri="http://127.0.0.1:9", cluster_name="test"
                )
                return constructor(**kwargs)

            with mock.patch.object(app_factory, "OpenAIServer", configure):
                launcher = environment.build_openai_server(AggConfig(role=ServerRole.CONTEXT))
            stack.enter_context(
                mock.patch.object(
                    openai_server, "create_cluster_storage_client", return_value=storage
                )
            )
            close_metrics = launcher._perf_metrics_writer.close

            async def hold_metrics_close() -> None:
                metrics_closing.set()
                await release_metrics.wait()
                await close_metrics()

            stack.enter_context(
                mock.patch.object(launcher._perf_metrics_writer, "close", hold_metrics_close)
            )

            async def hold_request(
                request: Request, call_next: Callable[[Request], Awaitable[Response]]
            ) -> Response:
                request_entered.set()
                await release_request.wait()
                return await call_next(request)

            launcher.app.middleware("http")(hold_request)

            def close_connection(
                reader: asyncio.StreamReader, writer: asyncio.StreamWriter
            ) -> None:
                writer.close()

            async def wait_for_launcher_listener_close() -> None:
                while True:
                    try:
                        _, writer = await connect("127.0.0.1", port + 7)
                    except OSError:
                        return
                    writer.close()
                    await writer.wait_closed()
                    await asyncio.sleep(0)

            attached_listener = None
            request_task = None
            serving = None
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port + 7}") as client:
                try:
                    if registration_stage != "affinity_wait":
                        attached_listener = await asyncio.start_server(
                            close_connection, sock=affinity[1]
                        )
                    serving = asyncio.create_task(
                        launcher("127.0.0.1", port, sockets=[shared[0], affinity[0]])
                    )
                    await asyncio.wait_for(waiting.wait(), timeout=5)
                    if registration_stage == "storage_start_during_drain":
                        request_task = asyncio.create_task(client.get("/health"))
                        await asyncio.wait_for(request_entered.wait(), timeout=5)
                    captured[0].should_exit = True
                    if request_task is not None:
                        await asyncio.wait_for(wait_for_launcher_listener_close(), timeout=5)
                    else:
                        await asyncio.wait_for(metrics_closing.wait(), timeout=5)
                    if registration_stage == "affinity_wait":
                        attached_listener = await asyncio.start_server(
                            close_connection, sock=affinity[1]
                        )
                        _, writer = await connect("127.0.0.1", port + 14)
                        writer.close()
                        await writer.wait_closed()
                    release_registration.set()
                    await asyncio.wait_for(registration_settled.wait(), timeout=5)
                    storage.set.assert_not_awaited()
                    release_request.set()
                    if request_task is not None:
                        assert (await request_task).status_code == 200
                    await asyncio.wait_for(metrics_closing.wait(), timeout=5)
                    release_metrics.set()
                    await asyncio.wait_for(serving, timeout=5)
                    storage.delete.assert_awaited()
                finally:
                    release_registration.set()
                    release_request.set()
                    release_metrics.set()
                    for server in captured:
                        server.should_exit = True
                    tasks = [task for task in (request_task, serving) if task is not None]
                    await asyncio.wait_for(
                        asyncio.gather(*tasks, return_exceptions=True), timeout=10
                    )
                    if attached_listener is not None:
                        attached_listener.close()
                        await attached_listener.wait_closed()

    with _isolated_uvicorn_logging(frontend_tmp_path):
        asyncio.run(run())


def test_attached_frontend_waiting_for_launcher_exits_on_sigterm(
    frontend_tmp_path: Path,
) -> None:
    child_code = """
import asyncio
import os
import sys
from pathlib import Path
from test_common.serve.app_factory import AggConfig, isolated_serve_env

async def run() -> None:
    with isolated_serve_env(Path(sys.argv[1])) as env:
        attached = env.build_openai_server(AggConfig(
            multi_frontend_attached=True,
        ))
        serving = asyncio.create_task(attached("127.0.0.1", 0))
        await asyncio.sleep(0)
        os.write(int(sys.argv[2]), b"R")
        os.close(int(sys.argv[2]))
        await serving

asyncio.run(run())
"""
    directory = frontend_tmp_path
    ipc_dir = directory / "multi_frontend_ipc"
    ipc_dir.mkdir()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(ipc_dir / "launcher.sock"))
        listener.listen()
        read_fd, write_fd = os.pipe()
        try:
            child = subprocess.Popen(
                [sys.executable, "-c", child_code, str(directory), str(write_fd)],
                cwd=Path(__file__).resolve().parents[2],
                pass_fds=(write_fd,),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
        finally:
            os.close(write_fd)
        try:
            with os.fdopen(read_fd, "rb", buffering=0) as ready:
                assert select.select([ready], [], [], 120)[0], "child did not reach startup"
                assert ready.read(1) == b"R", child.communicate(timeout=5)[1]
            assert child.poll() is None
            listener.close()
            _frontend_processes._terminate_attached_frontends([child])
            stderr = child.communicate(timeout=5)[1]
            assert child.returncode == -signal.SIGTERM, stderr
        finally:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=5)


async def _require_test_authorization(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    if request.headers.get("x-test-auth") != "allowed":
        if request.url.path == "/health":
            request.app.state.denied_health += 1
        return Response(status_code=401)
    return await call_next(request)


def test_attached_frontend_starts_with_authenticated_launcher_health(
    monkeypatch: pytest.MonkeyPatch,
    frontend_tmp_path: Path,
) -> None:
    from tensorrt_llm.commands.serve import _apply_fastapi_middlewares

    servers = _capture_http_servers(monkeypatch)
    monkeypatch.setattr(
        openai_server,
        "AttachedFrontendWatchdog",
        partial(AttachedFrontendWatchdog, ppid_interval_s=0.01, health_interval_s=0.05),
    )
    raised_signals = []
    monkeypatch.setattr(signal, "raise_signal", raised_signals.append)

    async def run(tmp_path: Path) -> None:
        with isolated_serve_env(tmp_path) as env:
            attached = env.build_openai_server(AggConfig(multi_frontend_attached=True))
            launcher = FastAPI()
            seen = []

            @launcher.get("/health")
            async def health() -> dict:
                return {}

            @launcher.post("/v1/messages/batches")
            async def create_batch(request: Request) -> dict:
                seen.append(await request.json())
                return {"id": "batch-1"}

            for app in (launcher, attached.app):
                app.state.denied_health = 0
                _apply_fastapi_middlewares(app, [f"{__name__}._require_test_authorization"])

            async with AsyncExitStack() as stack:
                frontend_socket = stack.enter_context(socket.socket())
                frontend_socket.bind(("127.0.0.1", 0))
                port = frontend_socket.getsockname()[1]
                await stack.enter_async_context(
                    _serving_launcher(
                        launcher, str(tmp_path / "multi_frontend_ipc" / "launcher.sock")
                    )
                )
                frontend_task = asyncio.create_task(
                    attached("127.0.0.1", port, sockets=[frontend_socket])
                )
                try:
                    await _wait_for(lambda: bool(servers))
                    frontend_server = servers[0]
                    await _wait_for(lambda: frontend_server.started or frontend_task.done())
                    assert not frontend_task.done(), frontend_task.exception()
                    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
                        assert (await client.get("/health")).status_code == 401
                        headers = {"x-test-auth": "allowed"}
                        assert (await client.get("/health", headers=headers)).status_code == 200
                        await _wait_for(lambda: launcher.state.denied_health >= 1 + 3)
                        assert not raised_signals
                        assert attached._launcher_watchdog_task is not None
                        assert not attached._launcher_watchdog_task.done()
                        response = await client.post(
                            "/v1/messages/batches", headers=headers, json={"requests": []}
                        )
                        assert response.status_code == 200
                        assert response.json() == {"id": "batch-1"}
                    assert seen == [{"requests": []}]
                finally:
                    if servers:
                        servers[0].should_exit = True
                    await asyncio.wait_for(
                        asyncio.gather(frontend_task, return_exceptions=True), timeout=10
                    )

    with _isolated_uvicorn_logging(frontend_tmp_path):
        asyncio.run(run(frontend_tmp_path))


async def _delay_test_health(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    if request.url.path == "/health":
        await asyncio.sleep(1.25)
    return await call_next(request)


def test_attached_frontend_starts_with_slow_launcher_health(
    monkeypatch: pytest.MonkeyPatch,
    frontend_tmp_path: Path,
) -> None:
    from tensorrt_llm.commands.serve import _apply_fastapi_middlewares

    servers = _capture_http_servers(monkeypatch)

    async def run(tmp_path: Path) -> None:
        with isolated_serve_env(tmp_path) as env:
            attached = env.build_openai_server(AggConfig(multi_frontend_attached=True))
            launcher = FastAPI()
            health_responses = []

            @launcher.get("/health")
            async def health() -> dict:
                health_responses.append(200)
                return {}

            _apply_fastapi_middlewares(launcher, [f"{__name__}._delay_test_health"])
            async with AsyncExitStack() as stack:
                frontend_socket = stack.enter_context(socket.socket())
                path = str(tmp_path / "multi_frontend_ipc" / "launcher.sock")
                frontend_socket.bind(("127.0.0.1", 0))
                port = frontend_socket.getsockname()[1]
                launcher_server = await stack.enter_async_context(_serving_launcher(launcher, path))
                frontend_task = None
                forwarder = LauncherForwarder(path)
                try:
                    await _wait_for(lambda: launcher_server.started)
                    assert await forwarder.get_status("/health") == 200
                    frontend_task = asyncio.create_task(
                        attached("127.0.0.1", port, sockets=[frontend_socket])
                    )
                    await _wait_for(lambda: bool(servers))
                    frontend_server = servers[0]
                    await _wait_for(lambda: frontend_server.started or frontend_task.done())
                    assert not frontend_task.done(), frontend_task.exception()
                    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
                        assert (await client.get("/health")).status_code == 200
                    assert len(health_responses) >= 2
                finally:
                    if servers:
                        servers[0].should_exit = True
                    if frontend_task is not None:
                        await asyncio.wait_for(
                            asyncio.gather(frontend_task, return_exceptions=True), timeout=10
                        )
                    await forwarder.close()

    with _isolated_uvicorn_logging(frontend_tmp_path):
        asyncio.run(run(frontend_tmp_path))


def test_readiness_wait_notices_a_gone_launcher_process(tmp_path: Path) -> None:
    async def run() -> None:
        forwarder = LauncherForwarder(str(tmp_path / "none.sock"))
        watchdog = AttachedFrontendWatchdog(forwarder, -1, lambda error: None)
        try:
            with pytest.raises(RuntimeError, match="exited during startup"):
                await asyncio.wait_for(watchdog.wait_until_ready(), timeout=5)
        finally:
            await forwarder.close()

    asyncio.run(run())


def test_watchdog_remembers_the_successful_startup_health_probe(tmp_path: Path) -> None:
    launcher = _FakeLauncher(str(tmp_path / "launcher.sock"))
    deaths = []

    async def run() -> None:
        forwarder = LauncherForwarder(launcher.path)
        watchdog = AttachedFrontendWatchdog(
            forwarder,
            os.getppid(),
            deaths.append,
            ppid_interval_s=0.01,
            health_interval_s=0.02,
            health_failures=2,
        )
        try:
            await watchdog.wait_until_ready()
            launcher.health_status = 503
            await asyncio.wait_for(watchdog.run(), timeout=5)
        finally:
            await forwarder.close()

    try:
        asyncio.run(run())
    finally:
        launcher.close()
    assert len(deaths) == 1 and "failed 2 consecutive" in str(deaths[0])


async def _wait_for(predicate, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached in time"
        await asyncio.sleep(0.01)


@pytest.mark.parametrize("unhealthy_probes", [3, 6])
def test_watchdog_counts_health_failures_only_after_the_launcher_answered(
    tmp_path, unhealthy_probes: int
) -> None:
    path = str(tmp_path / "launcher.sock")
    deaths = []

    async def run() -> None:
        forwarder = LauncherForwarder(path)
        watchdog = AttachedFrontendWatchdog(
            forwarder,
            os.getppid(),
            deaths.append,
            ppid_interval_s=0.01,
            health_interval_s=0.02,
            health_failures=2,
        )
        task = asyncio.create_task(watchdog.run())
        launcher = None
        try:
            # Neither refused probes nor 503s count until /health returned 200 once.
            await asyncio.sleep(0.5)
            launcher = await asyncio.to_thread(_FakeLauncher, path, 503)
            await _wait_for(lambda: launcher.health_hits >= unhealthy_probes)
            assert not deaths and not task.done()
            launcher.health_status = 200
            await _wait_for(lambda: watchdog._launcher_was_healthy)
            launcher.health_status = 503
            await asyncio.wait_for(task, timeout=10)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await forwarder.close()
            if launcher is not None:
                await asyncio.to_thread(launcher.close)

    asyncio.run(run())
    assert len(deaths) == 1 and "failed 2 consecutive" in str(deaths[0])


def test_watchdog_notices_a_gone_launcher_process(tmp_path) -> None:
    deaths = []

    async def run() -> None:
        forwarder = LauncherForwarder(str(tmp_path / "none.sock"))
        try:
            # No process can have pid -1 as our parent: the launcher is gone.
            watchdog = AttachedFrontendWatchdog(forwarder, -1, deaths.append, ppid_interval_s=0.01)
            await asyncio.wait_for(watchdog.run(), timeout=5)
        finally:
            await forwarder.close()

    asyncio.run(run())
    assert len(deaths) == 1 and "exited" in str(deaths[0])


@pytest.mark.parametrize("by_signal", [False, True], ids=["should_exit", "sigint"])
def test_attached_frontends_reach_the_launcher_until_they_exit(
    tmp_path, monkeypatch, by_signal
) -> None:
    """Check that the launcher serves its socket while its attached frontends drain.

    Once uvicorn begins its shutdown, the launcher stops its attached frontends. Its /health
    stays truthful until they exit, so their watchdogs still see an engine that fails during
    the drain. The HTTP server finishes a request still in flight, which the attached
    frontends' drain releases. Only then does the launcher shut the engine down. Only the HTTP
    server installs signal handlers: a SIGINT reaches it and, once it stops, the handler
    installed before serving.
    """
    launcher_path = str(tmp_path / "launcher.sock")
    engine = SimpleNamespace(healthy=True)
    events, deaths, servers, statuses = [], [], [], []
    request_in_flight = threading.Event()
    release_request = asyncio.Event()
    create_uvicorn_server = openai_server.create_uvicorn_server

    def create_server(config):
        servers.append(create_uvicorn_server(config))
        return servers[-1]

    async def stop_attached_frontends(force_exit) -> None:
        events.append("attached frontends stopping")
        forwarder = LauncherForwarder(launcher_path)
        get_status = forwarder.get_status
        launcher_answered = asyncio.Event()
        probe_statuses = []

        async def watchdog_get_status(path: str) -> int | None:
            status = await get_status(path)
            probe_statuses.append(status)
            if status == 200:
                launcher_answered.set()
            return status

        watchdog = AttachedFrontendWatchdog(
            forwarder,
            os.getppid(),
            deaths.append,
            ppid_interval_s=0.01,
            health_interval_s=0.02,
            health_failures=2,
        )
        try:
            # The HTTP server stopped listening and waits for a request in flight.
            await _wait_for(lambda: not any(s.is_serving() for s in servers[0].servers))
            assert request_in_flight.is_set() and not statuses
            assert await forwarder.get_status("/health") == 200
            release_request.set()
            forwarder.get_status = watchdog_get_status
            task = asyncio.create_task(watchdog.run())
            await asyncio.wait_for(launcher_answered.wait(), timeout=5)
            engine.healthy = False
            await asyncio.wait_for(task, timeout=5)
            # The launcher answered both failed probes: its socket was still open.
            assert probe_statuses[-2:] == [503, 503]
        finally:
            await forwarder.close()
        events.append("attached frontends exited")

    async def in_flight_request() -> dict:
        request_in_flight.set()
        await release_request.wait()
        events.append("request in flight answered")
        return {}

    monkeypatch.setattr(openai_server, "create_uvicorn_server", create_server)
    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path / "media"))
    generator = SimpleNamespace(
        _check_health=lambda: engine.healthy,
        shutdown=lambda: events.append("engine shut down"),
    )
    # A VisualGen server needs no model to load.
    with mock.patch.object(openai_server, "_is_visual_gen_instance", return_value=True):
        server = OpenAIServer(
            generator=generator,
            model="dummy",
            tool_parser=None,
            server_role=ServerRole.VISUAL_GEN,
            metadata_server_cfg=None,
            stop_attached_frontends=stop_attached_frontends,
        )
    server.app.add_api_route("/in_flight", in_flight_request, methods=["GET"])
    http_listener = socket.create_server(("127.0.0.1", 0))
    launcher_listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    launcher_listener.bind(launcher_path)
    launcher_listener.listen()
    listeners = [http_listener, launcher_listener]

    def request_over_http() -> None:
        connection = http.client.HTTPConnection(*http_listener.getsockname(), timeout=30)
        try:
            connection.request("GET", "/in_flight")
            statuses.append(connection.getresponse().status)
        finally:
            connection.close()

    client = threading.Thread(target=request_over_http)
    serve = server("localhost", 0, sockets=listeners)
    if by_signal:
        signals, installed_by = [], set()
        previous_handler = signal.signal(signal.SIGINT, lambda sig, frame: signals.append(sig))
        set_handler = signal.signal

        def record_handler(sig, handler):
            installed_by.add(getattr(handler, "__self__", None))
            return set_handler(sig, handler)

        monkeypatch.setattr(signal, "signal", record_handler)

        async def interrupt_once_started() -> None:
            while not (servers and servers[0].started):
                await asyncio.sleep(0.01)
            client.start()
            while not request_in_flight.is_set():
                await asyncio.sleep(0.01)
            signal.raise_signal(signal.SIGINT)

        async def run() -> None:
            interrupting = asyncio.create_task(interrupt_once_started())
            await serve
            await interrupting

        try:
            asyncio.run(asyncio.wait_for(run(), timeout=30))
        finally:
            signal.signal(signal.SIGINT, previous_handler)
            for listener in listeners:
                listener.close()
        assert signals == [signal.SIGINT]
        assert {s for s in installed_by if isinstance(s, openai_server.uvicorn.Server)} == {
            servers[0]
        }
    else:
        # Off the main thread uvicorn installs no signal handlers.
        serving = threading.Thread(target=asyncio.run, args=(serve,), daemon=True)
        serving.start()
        try:
            deadline = time.monotonic() + 30
            while not (servers and servers[0].started):
                assert serving.is_alive() and time.monotonic() < deadline, (
                    "the server did not start"
                )
                time.sleep(0.01)
            client.start()
            assert request_in_flight.wait(30), "the request did not reach the server"
            assert not events
        finally:
            # Stop the server on every path, so that a failed check cannot leave it running.
            if servers:
                servers[0].should_exit = True
            serving.join(30)
            for listener in listeners:
                listener.close()
        assert not serving.is_alive()

    client.join(30)
    assert statuses == [200]
    assert len(deaths) == 1 and "failed 2 consecutive" in str(deaths[0])
    assert events[0] == "attached frontends stopping"
    assert sorted(events[1:3]) == ["attached frontends exited", "request in flight answered"]
    assert events[3:] == ["engine shut down"]


def test_launcher_socket_server_keeps_the_graceful_shutdown_timeout(tmp_path, monkeypatch) -> None:
    """Check that the launcher's Unix socket server bounds its graceful shutdown too.

    A request forwarded by an attached frontend must not keep the launcher waiting without
    bound after the HTTP server stopped.
    """
    configs = []

    class _RecordingServer:
        def __init__(self, config, sockets=None, http_server=None) -> None:
            configs.append(config)
            self.started = True
            self.should_exit = False
            self.force_exit = False

        async def serve(self, sockets=None) -> None:
            self.should_exit = True

        async def stop(self, force=False) -> None:
            pass

        def raise_failure(self) -> None:
            pass

    async def stop_attached_frontends(force_exit) -> None:
        pass

    monkeypatch.setattr(openai_server, "create_uvicorn_server", _RecordingServer)
    monkeypatch.setattr(openai_server, "_LauncherSocketServer", _RecordingServer)
    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path / "media"))
    # A VisualGen server needs no model to load.
    with mock.patch.object(openai_server, "_is_visual_gen_instance", return_value=True):
        server = OpenAIServer(
            generator=SimpleNamespace(),
            model="dummy",
            tool_parser=None,
            server_role=ServerRole.VISUAL_GEN,
            metadata_server_cfg=None,
            graceful_shutdown_timeout=7,
            stop_attached_frontends=stop_attached_frontends,
        )
    sockets = [SimpleNamespace(family=socket.AF_INET), SimpleNamespace(family=socket.AF_UNIX)]
    asyncio.run(server("localhost", 0, sockets=sockets))
    assert [config.timeout_graceful_shutdown for config in configs] == [7, 7]


def _launcher(tmp_path, monkeypatch, events: list, shutdown=None) -> OpenAIServer:
    """A launcher OpenAIServer whose fake engine and frontends record what happens to them."""

    async def stop_attached_frontends(force_exit) -> None:
        events.append("attached frontends stopping")

    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path / "media"))
    generator = SimpleNamespace(
        _check_health=lambda: True,
        shutdown=shutdown or (lambda: events.append("engine shut down")),
    )
    # A VisualGen server needs no model to load.
    with mock.patch.object(openai_server, "_is_visual_gen_instance", return_value=True):
        return OpenAIServer(
            generator=generator,
            model="dummy",
            tool_parser=None,
            server_role=ServerRole.VISUAL_GEN,
            metadata_server_cfg=None,
            stop_attached_frontends=stop_attached_frontends,
        )


def _health_over_unix_socket(path: str, timeout: float) -> int | None:
    """GET /health on a Unix socket; None if nothing answers in time or nothing listens."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(timeout)
        try:
            probe.connect(path)
            probe.sendall(b"GET /health HTTP/1.1\r\nHost: launcher\r\nConnection: close\r\n\r\n")
            return int(probe.recv(64).split()[1])
        except (ConnectionRefusedError, socket.timeout):
            return None


def _listens(path: str) -> bool:
    """Whether a Unix socket accepts connections, without waiting for its server to answer."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        try:
            probe.connect(path)
            return True
        except ConnectionRefusedError:
            return False


def test_launcher_socket_serves_only_while_the_app_is_up(tmp_path, monkeypatch) -> None:
    """Check that the launcher's socket answers after the lifespan startup only.

    It is closed before the engine shuts down.
    """
    launcher_path = str(tmp_path / "launcher.sock")
    events, during_startup, while_serving, at_engine_shutdown = [], [], [], []
    servers = []
    create_uvicorn_server = openai_server.create_uvicorn_server

    def create_server(config):
        servers.append(create_uvicorn_server(config))
        return servers[-1]

    def shutdown_engine() -> None:
        at_engine_shutdown.append(_listens(launcher_path))
        events.append("engine shut down")

    monkeypatch.setattr(openai_server, "create_uvicorn_server", create_server)
    server = _launcher(tmp_path, monkeypatch, events, shutdown=shutdown_engine)
    start_perf_metrics_writer = server._perf_metrics_writer.start

    async def start_after_probing() -> None:
        during_startup.append(
            await asyncio.to_thread(_health_over_unix_socket, launcher_path, timeout=0.5)
        )
        await start_perf_metrics_writer()

    monkeypatch.setattr(server._perf_metrics_writer, "start", start_after_probing)
    http_listener = socket.create_server(("127.0.0.1", 0))
    launcher_listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    launcher_listener.bind(launcher_path)
    launcher_listener.listen()

    async def run() -> None:
        serving = asyncio.create_task(
            server("localhost", 0, sockets=[http_listener, launcher_listener])
        )
        await _wait_for(lambda: servers and servers[0].started)
        while_serving.append(
            await asyncio.to_thread(_health_over_unix_socket, launcher_path, timeout=5)
        )
        servers[0].should_exit = True
        await serving

    try:
        asyncio.run(asyncio.wait_for(run(), timeout=30))
    finally:
        http_listener.close()
        launcher_listener.close()
    assert (during_startup, while_serving, at_engine_shutdown) == ([None], [200], [False])
    assert events == ["attached frontends stopping", "engine shut down"]


def test_http_server_stops_when_the_launcher_socket_fails(tmp_path, monkeypatch) -> None:
    """Check that a launcher socket server that fails while serving stops the HTTP server.

    The engine shuts down as usual and the failure propagates out of the server.
    """
    events, servers = [], []
    create_uvicorn_server = openai_server.create_uvicorn_server
    main_loop = openai_server.uvicorn.Server.main_loop

    def create_server(config):
        servers.append(create_uvicorn_server(config))
        return servers[-1]

    async def fail_on_the_launcher_socket(self) -> None:
        if self is servers[0]:
            await main_loop(self)
            return
        while not servers[0].started:
            await asyncio.sleep(0.01)
        raise RuntimeError("the launcher's socket server failed")

    monkeypatch.setattr(openai_server, "create_uvicorn_server", create_server)
    monkeypatch.setattr(openai_server.uvicorn.Server, "main_loop", fail_on_the_launcher_socket)
    server = _launcher(tmp_path, monkeypatch, events)
    http_listener = socket.create_server(("127.0.0.1", 0))
    launcher_listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    launcher_listener.bind(str(tmp_path / "launcher.sock"))
    launcher_listener.listen()
    try:
        with pytest.raises(RuntimeError, match="socket server failed"):
            asyncio.run(
                asyncio.wait_for(
                    server("localhost", 0, sockets=[http_listener, launcher_listener]), timeout=30
                )
            )
    finally:
        http_listener.close()
        launcher_listener.close()
    assert events == ["attached frontends stopping", "engine shut down"]


def test_shutdown_watcher_ends_with_the_http_server(tmp_path, monkeypatch) -> None:
    """Check that the watcher for uvicorn's shutdown ends when serving fails before it."""
    events = []
    server = _launcher(tmp_path, monkeypatch, events)
    # A datagram socket cannot serve HTTP: the HTTP server fails to start.
    http_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    launcher_listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    launcher_listener.bind(str(tmp_path / "launcher.sock"))
    launcher_listener.listen()

    async def run() -> bool:
        with pytest.raises(ValueError, match="Stream Socket"):
            await server("localhost", 0, sockets=[http_socket, launcher_listener])
        return server._attached_frontends_stopped.done()

    try:
        assert asyncio.run(asyncio.wait_for(run(), timeout=30))
    finally:
        http_socket.close()
        launcher_listener.close()
    # The launcher terminates the attached frontends after serving.
    assert events == []


def test_engine_shuts_down_when_stopping_the_attached_frontends_fails(
    tmp_path, monkeypatch
) -> None:
    """Check that a failed drain is reported and the lifespan still shuts the engine down."""
    events = []

    async def stop_attached_frontends(force_exit) -> None:
        raise RuntimeError("drain failed")

    monkeypatch.setenv("TRTLLM_MEDIA_STORAGE_PATH", str(tmp_path / "media"))
    generator = SimpleNamespace(
        _check_health=lambda: True,
        shutdown=lambda: events.append("engine shut down"),
    )
    # A VisualGen server needs no model to load.
    with mock.patch.object(openai_server, "_is_visual_gen_instance", return_value=True):
        server = OpenAIServer(
            generator=generator,
            model="dummy",
            tool_parser=None,
            server_role=ServerRole.VISUAL_GEN,
            metadata_server_cfg=None,
            stop_attached_frontends=stop_attached_frontends,
        )

    async def run_lifespan() -> None:
        async with server.app.router.lifespan_context(server.app):
            server._attached_frontends_stopped = asyncio.create_task(
                server._stop_attached_frontends(lambda: False)
            )

    # The drain's error is reported: it leaves the lifespan, for uvicorn to log.
    with pytest.raises(RuntimeError, match="drain failed"):
        asyncio.run(run_lifespan())
    assert events == ["engine shut down"]


@pytest.mark.parametrize(
    "graceful_shutdown_timeout_s, killed_at",
    [(30, 140.0), (None, 130.0)],
    ids=["timeout", "no_timeout"],
)
def test_drain_kills_attached_frontends_at_the_graceful_shutdown_deadline(
    monkeypatch, graceful_shutdown_timeout_s, killed_at
) -> None:
    """Check that frontends still running the timeout plus 10 s after SIGTERM are killed.

    Without a timeout, a frontend that ignores SIGTERM is killed 30 s after it, with a warning
    that names the setting. Every frontend is reaped, including one that exited on SIGTERM.
    """
    clock = SimpleNamespace(now=100.0)
    warnings = []
    monkeypatch.setattr(_frontend_processes.logger, "warning", warnings.append)

    async def sleep(seconds: float) -> None:
        clock.now += seconds
        assert clock.now <= killed_at + 1.0, "the drain waits past its deadline"

    class _FakeFrontend:
        def __init__(self, exits_after_s: float | None) -> None:
            self.exits_after_s = exits_after_s
            self.terminated_at = self.killed_at = self.returncode = None

        def terminate(self) -> None:
            self.terminated_at = clock.now

        def kill(self) -> None:
            if self.returncode is None:
                self.killed_at = clock.now
                self.returncode = -signal.SIGKILL

        def poll(self) -> int | None:
            if (
                self.returncode is None
                and self.exits_after_s is not None
                and clock.now >= self.terminated_at + self.exits_after_s
            ):
                self.returncode = 0
            return self.returncode

    monkeypatch.setattr(_frontend_processes, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(_frontend_processes, "asyncio", SimpleNamespace(sleep=sleep))
    exits, slow = _FakeFrontend(exits_after_s=2.0), _FakeFrontend(exits_after_s=None)

    asyncio.run(
        _frontend_processes._drain_attached_frontends(
            [exits, slow], graceful_shutdown_timeout_s, lambda: False
        )
    )

    assert exits.terminated_at == slow.terminated_at == 100.0
    assert (exits.killed_at, exits.returncode) == (None, 0)
    assert killed_at <= slow.killed_at < killed_at + 0.2
    assert slow.returncode == -signal.SIGKILL
    if graceful_shutdown_timeout_s is None:
        assert len(warnings) == 1 and "serve_graceful_shutdown_timeout_s" in warnings[0]
    else:
        assert not warnings


def test_drain_reaps_killed_attached_frontends_off_the_event_loop() -> None:
    """Check that the event loop keeps running while a killed frontend takes time to exit."""

    class _SlowToDieFrontend:
        """Ignores SIGTERM and exits 0.3 s after SIGKILL; wait() blocks until then."""

        def __init__(self) -> None:
            self.returncode = self.dies_at = None

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            self.dies_at = time.monotonic() + 0.3

        def poll(self) -> int | None:
            if self.dies_at is not None and time.monotonic() >= self.dies_at:
                self.returncode = -signal.SIGKILL
            return self.returncode

        def wait(self) -> int:
            while self.poll() is None:
                time.sleep(0.01)
            return self.returncode

    child = _SlowToDieFrontend()
    ticks_while_dying = []

    async def tick() -> None:
        while child.returncode is None:
            if child.dies_at is not None:
                ticks_while_dying.append(time.monotonic())
            await asyncio.sleep(0.01)

    async def main() -> None:
        await asyncio.wait_for(
            asyncio.gather(
                _frontend_processes._drain_attached_frontends([child], None, lambda: True), tick()
            ),
            timeout=10,
        )

    asyncio.run(main())
    assert child.returncode == -signal.SIGKILL
    assert ticks_while_dying, "the drain blocked the event loop while the frontend exited"


def test_force_exit_kills_attached_frontends_that_still_drain() -> None:
    """Check that a second Ctrl-C kills attached frontends before the drain deadline."""
    ignores_sigterm = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print(flush=True); time.sleep(60)"
    )
    child = subprocess.Popen([sys.executable, "-c", ignores_sigterm], stdout=subprocess.PIPE)
    try:
        child.stdout.readline()
        forced_at = time.monotonic() + 0.5

        def force_exit() -> bool:
            return time.monotonic() >= forced_at

        asyncio.run(_frontend_processes._drain_attached_frontends([child], None, force_exit))
        assert time.monotonic() - forced_at < 5
        assert child.returncode == -signal.SIGKILL
    finally:
        child.kill()
        child.wait()
        child.stdout.close()


def test_launcher_logs_an_attached_frontend_that_dies(monkeypatch) -> None:
    errors = []
    monkeypatch.setattr(_frontend_processes.logger, "error", errors.append)
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
    children = [subprocess.Popen(sleeper) for _ in range(2)]
    try:
        stopping = _watch_attached_frontends(children, interval_s=0.01)
        children[0].kill()
        deadline = time.monotonic() + 10
        while not errors and time.monotonic() < deadline:
            time.sleep(0.01)
        # Exits once the launcher terminates the group are expected.
        stopping.set()
        children[1].kill()
        time.sleep(0.1)
    finally:
        for child in children:
            child.kill()
            child.wait()
    assert len(errors) == 1
    assert "frontend 1 " in errors[0] and "signal 9" in errors[0] and "2 of 3" in errors[0]


@pytest.mark.parametrize("doing_shutdown", [False, True])
def test_on_launcher_lost_fails_fast_then_shuts_down(monkeypatch, doing_shutdown: bool) -> None:
    fatal_errors = []
    executor = SimpleNamespace(doing_shutdown=doing_shutdown, _set_fatal_error=fatal_errors.append)
    server = object.__new__(OpenAIServer)
    server.generator = SimpleNamespace(_executor=executor)
    signals, terminations = [], []
    monkeypatch.setattr(openai_server.signal, "raise_signal", signals.append)
    monkeypatch.setattr(openai_server, "_record_generator_termination", terminations.append)

    error = RuntimeError("attached frontend lost its engine: test")
    server._on_launcher_lost(error)

    assert fatal_errors == [error]
    # A shutdown already under way gets no second SIGINT (which would force-quit it).
    assert signals == ([] if doing_shutdown else [signal.SIGINT])
    assert terminations == ([] if doing_shutdown else [server.generator])


def test_shared_clock_offset_publish_and_poll(tmp_path) -> None:
    launcher, follower = SharedClockOffset(str(tmp_path)), SharedClockOffset(str(tmp_path))
    assert follower.poll() is None
    launcher.publish(-12.5)
    assert follower.poll() == -12.5
    assert follower.poll() is None  # unchanged
    launcher.publish(0.125)
    launcher.publish(0.25)
    assert follower.poll() == 0.25  # the latest value wins
    for junk in ("not a number", "nan"):
        (tmp_path / "clock_offset").write_text(junk)
        assert follower.poll() is None
    assert [p.name for p in tmp_path.iterdir()] == ["clock_offset"]


@pytest.mark.parametrize(
    "role,status",
    [("launcher", 200), ("launcher_without_ipc_dir", 500), ("single_frontend", 200)],
)
def test_set_steady_clock_offset(tmp_path, role: str, status: int) -> None:
    shared = {
        "launcher": SharedClockOffset(str(tmp_path)),
        "launcher_without_ipc_dir": SharedClockOffset(str(tmp_path / "gone")),
        "single_frontend": None,
    }[role]
    server = object.__new__(OpenAIServer)
    server._adjusted_steady_clock = AdjustedSteadyClock(time_source=lambda: 100.0)
    server._shared_clock_offset = shared

    response = asyncio.run(server.set_steady_clock_offset(offset=-7.25))

    # A non-200 makes the disaggregated server warn about misaligned timestamps.
    assert response.status_code == status
    assert server._adjusted_steady_clock.now() == 92.75
    if role == "launcher":
        assert SharedClockOffset(str(tmp_path)).poll() == -7.25


@pytest.mark.parametrize("is_launcher", [True, False])
def test_only_the_launcher_registers_the_server(monkeypatch, is_launcher: bool) -> None:
    storage, worker_cls = mock.Mock(), mock.Mock()
    monkeypatch.setattr(openai_server, "create_cluster_storage_client", storage)
    monkeypatch.setattr(openai_server, "DisaggClusterWorker", worker_cls)
    server = object.__new__(OpenAIServer)
    server._registers_server = is_launcher
    server.metadata_server = mock.Mock()
    server.disagg_cluster_config = DisaggClusterConfig("etcd://h:2379", "c", ca_cert="/ca.pem")
    server.disagg_cluster_worker = None
    server.server_role = ServerRole.CONTEXT
    server.model, server.binding_addr = "m", "http://h:8000"
    server.host, server.port = "h", 8000
    server.generator = SimpleNamespace(llm_id="h-1-0")

    server._register_server()

    if is_launcher:
        key, metadata = server.metadata_server.put.call_args.args
        assert key == "trtllm/h-1-0" and metadata["url"] == "http://h:8000"
        storage.assert_called_once_with("etcd://h:2379", "c", ca_cert="/ca.pem")
        assert server.disagg_cluster_worker is worker_cls.return_value
    else:
        server.metadata_server.put.assert_not_called()
        storage.assert_not_called()
        worker_cls.assert_not_called()
