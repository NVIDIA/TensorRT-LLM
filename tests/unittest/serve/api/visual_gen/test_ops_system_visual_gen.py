# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""/health, /version and /v1/models of the standalone VisualGenServer."""

import asyncio
import json
import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.websockets import WebSocketDisconnect
from test_common.serve.app_factory import VisualGenConfig, isolated_serve_env

import tensorrt_llm.version
from tensorrt_llm.inputs.media_io import BaseMediaIO
from tensorrt_llm.serve.api.visual_gen import server as visual_gen_server

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def visual_gen_client(tmp_path):
    with isolated_serve_env(tmp_path) as env:
        server = env.build_visual_gen_server(VisualGenConfig(model_name="fake-visual-gen"))
        yield env.client(server.app)


def test_health_always_succeeds_today(visual_gen_client):
    # The VisualGen generator exposes no health probe, so /health answers 200
    # unconditionally today; a change to that is a behavior change.
    assert visual_gen_client.get("/health").status_code == 200


def test_version(visual_gen_client):
    response = visual_gen_client.get("/version")
    assert response.status_code == 200
    assert response.json() == {"version": tensorrt_llm.version.__version__}


def test_models_lists_the_served_model(visual_gen_client):
    response = visual_gen_client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert [entry["id"] for entry in body["data"]] == ["fake-visual-gen"]


def test_metrics_reads_visual_gen_stats(tmp_path):
    stats = [
        {
            "iter": 7,
            "numQueuedRequests": 2,
            "numActiveRequests": 1,
        }
    ]
    timeouts: list[float | None] = []

    async def _get_stats_async(timeout=None):
        timeouts.append(timeout)
        for stat in stats:
            yield stat

    with isolated_serve_env(tmp_path) as env:
        server = env.build_visual_gen_server(VisualGenConfig(model_name="fake-visual-gen"))
        server.generator.get_stats_async = _get_stats_async
        response = env.client(server.app).get("/metrics")

    assert response.status_code == 200
    assert response.json() == stats
    assert timeouts == [None]


class _HeaderClassMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        response.headers["x-class-mw"] = "1"
        return response


async def _header_fn_middleware(request, call_next):
    response = await call_next(request)
    response.headers["x-fn-mw"] = "1"
    return response


_NOT_A_MIDDLEWARE = 42


def test_apply_user_middlewares_registers_class_and_async_fn():
    app = FastAPI()

    @app.get("/ping")
    async def ping():
        return {"ok": True}

    visual_gen_server.apply_user_middlewares(
        app,
        [
            f"{__name__}._HeaderClassMiddleware",
            f"{__name__}._header_fn_middleware",
        ],
    )
    with TestClient(app) as client:
        response = client.get("/ping")
    assert response.status_code == 200
    assert response.headers["x-class-mw"] == "1"
    assert response.headers["x-fn-mw"] == "1"


def test_apply_user_middlewares_rejects_bad_spec_and_non_middleware():
    app = FastAPI()
    with pytest.raises(ValueError, match="Invalid middleware import path"):
        visual_gen_server.apply_user_middlewares(app, ["not_dotted"])
    with pytest.raises(ValueError, match="Must be a class or an async function"):
        visual_gen_server.apply_user_middlewares(app, [f"{__name__}._NOT_A_MIDDLEWARE"])


@pytest.mark.parametrize("name", ["_HeaderClassMiddleware", "_header_fn_middleware"])
def test_session_server_rejects_http_only_middleware(name):
    app = FastAPI()
    app.state.visual_gen_serving_sessions = object()
    with pytest.raises(ValueError, match="ASGI"):
        visual_gen_server.apply_user_middlewares(app, [f"{__name__}.{name}"])


class _SessionGate:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "websocket" and (b"x-test-access", b"allow") not in scope["headers"]:
            await send({"type": "websocket.close", "code": 1008})
            return
        await self.app(scope, receive, send)


def test_session_upgrades_and_message_limit_on_uvicorn(tmp_path, monkeypatch):
    import torch
    from websockets.asyncio.client import connect
    from websockets.exceptions import ConnectionClosedError, InvalidStatus

    from tensorrt_llm._torch.visual_gen.pipeline import SessionCapabilities, SessionStreamSpec
    from tensorrt_llm.visual_gen import VisualGenParams

    stream = SessionStreamSpec(name="video", kind="video", dtype=torch.uint8, max_shape=(1, 1, 3))
    session = MagicMock(
        request_id=7,
        capabilities=SessionCapabilities(streams=(stream,), length=0),
        close_async=AsyncMock(),
        _channel=MagicMock(failure=None),
    )
    session.results.return_value.__aenter__.return_value.__anext__.side_effect = StopAsyncIteration

    monkeypatch.setenv("no_proxy", "127.0.0.1")
    open_session = AsyncMock(return_value=session)
    serve = visual_gen_server._serve_uvicorn

    async def exercise(uvicorn, sockets, failure):
        url = f"ws://127.0.0.1:{sockets[0].getsockname()[1]}/v1/sessions"
        task = asyncio.create_task(serve(uvicorn, sockets, failure))
        try:
            with pytest.raises(InvalidStatus) as denied:
                async with connect(url, origin="https://example.org"):
                    pytest.fail("The server accepted an upgrade with an Origin header")
            assert denied.value.response.status_code == 403
            open_session.assert_not_awaited()

            async with connect(url) as ws:
                assert "Sec-WebSocket-Extensions" not in ws.response.headers
                with pytest.raises(ConnectionClosedError) as closed:
                    await ws.send(b"x" * (16 * 1024**2 + 1))
                    await ws.recv()
                assert closed.value.rcvd.code == 1009
            open_session.assert_not_awaited()

            async with connect(url) as ws:
                await ws.send(json.dumps({"type": "open", "prompt": "a waterfall"}))
                assert json.loads(await ws.recv())["type"] == "opened"
                assert json.loads(await ws.recv())["type"] == "done"
            open_session.assert_awaited_once()
            session.close_async.assert_awaited_once()
        finally:
            uvicorn.should_exit = True
            await asyncio.wait_for(task, timeout=5)

    monkeypatch.setattr(visual_gen_server, "_serve_uvicorn", exercise)
    with isolated_serve_env(tmp_path) as env, socket.create_server(("127.0.0.1", 0)) as sock:
        server = env.build_visual_gen_server(VisualGenConfig(enable_sessions=True))
        server.generator.default_params = VisualGenParams()
        server.generator.extra_param_specs = {}
        server.generator.open_session_async = open_session
        asyncio.run(asyncio.wait_for(server("127.0.0.1", 0, sockets=[sock]), timeout=15))


def test_asgi_middleware_can_deny_upgrade_before_session_handler(tmp_path):
    with isolated_serve_env(tmp_path) as env:
        app = env.build_visual_gen_server(VisualGenConfig(enable_sessions=True)).app
        visual_gen_server.apply_user_middlewares(app, [f"{__name__}._SessionGate"])
        handler = app.state.visual_gen_serving_sessions
        client = env.client(app)
        with patch.object(handler, "handle", wraps=handler.handle) as handle:
            with pytest.raises(WebSocketDisconnect) as exc_info:
                with client.websocket_connect("/v1/sessions"):
                    pytest.fail("The middleware accepted an unauthorized WebSocket")
            assert exc_info.value.code == 1008
            handle.assert_not_called()

            with client.websocket_connect("/v1/sessions", headers={"x-test-access": "allow"}):
                handle.assert_awaited_once()


def test_visual_gen_server_init_cleans_up_executor_on_failure(monkeypatch):
    monkeypatch.setattr(BaseMediaIO, "_executor", None)
    cleared = []
    orig_clear = BaseMediaIO.clear_executor

    def record_clear(executor):
        cleared.append(executor)
        return orig_clear(executor)

    monkeypatch.setattr(BaseMediaIO, "clear_executor", staticmethod(record_clear))
    monkeypatch.setattr(
        visual_gen_server,
        "init_serving_state",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError, match="boom"):
        visual_gen_server.VisualGenServer(SimpleNamespace(), "fake-visual-gen")
    assert len(cleared) == 1
    assert getattr(cleared[0], "_shutdown", False) is True
    assert BaseMediaIO._executor is None
