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
"""/health, /version, /v1/models and validation errors of the standalone VisualGenServer."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.middleware.base import BaseHTTPMiddleware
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


def test_visual_gen_role_uses_its_422_envelope(visual_gen_client: TestClient) -> None:
    resp = visual_gen_client.post("/v1/images/generations", json={"prompt": "test", "messages": []})
    assert resp.status_code == 422
    body = resp.json()
    assert body["type"] == "BadRequestError"
    assert body["code"] == 422
    assert "messages" in body["message"]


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
