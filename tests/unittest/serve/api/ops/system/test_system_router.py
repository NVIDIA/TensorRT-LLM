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
"""The ops.system router: attachment contract and route provenance per role."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_common.serve.app_factory import AggConfig
from test_common.serve.routes import effective_routes

from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.serve._base.msgspec_route import _MsgspecRoute
from tensorrt_llm.serve.api.ops.system.api_router import _UNAVAILABLE, attach_router
from tensorrt_llm.serve.api.ops.system.serving import SystemServing

pytestmark = pytest.mark.cpu_only

SYSTEM_PATHS = ("/health", "/version", "/v1/models")
SYSTEM_ROUTER_MODULE = "tensorrt_llm.serve.api.ops.system.api_router"


def test_attach_requires_serving_state():
    # The composition root must set the serving object before attaching, so a
    # wiring bug fails at startup, not with an AttributeError per request.
    with pytest.raises(RuntimeError, match="ops_serving_system"):
        attach_router(FastAPI())


def test_system_serving_requires_arguments():
    # No defaults: a serving class built without its collaborators must fail at
    # construction, not fall back silently.
    with pytest.raises(TypeError):
        SystemServing()


def test_model_metadata_is_evaluated_per_request():
    expected_values = [
        None,
        {"speculative_config": {"spec_enabled": "true", "spec_method": "Eagle3"}},
        {"speculative_config": None},
    ]
    metadata_values = iter(expected_values)
    metadata_calls = 0

    def model_metadata():
        nonlocal metadata_calls
        metadata_calls += 1
        return next(metadata_values)

    app = FastAPI()
    app.state.ops_serving_system = SystemServing(
        model="model", health_probe=lambda: True, model_metadata=model_metadata
    )
    attach_router(app)
    with TestClient(app) as client:
        for expected_metadata in expected_values:
            response = client.get("/v1/models")
            assert response.status_code == 200
            assert response.json()["data"][0]["metadata"] == expected_metadata
    assert metadata_calls == len(expected_values)


@pytest.mark.parametrize(
    "role",
    [None, ServerRole.MM_ENCODER, ServerRole.EMBEDDING, ServerRole.RERANK],
    ids=["llm", "mm_encoder", "embedding", "rerank"],
)
def test_routes_come_from_ops_system(role, serve_env):
    server = serve_env.build_openai_server(AggConfig(role=role))
    by_path = {path: [] for path in SYSTEM_PATHS}
    for path, route in effective_routes(server.app):
        if path in by_path:
            by_path[path].append(route)
    for path, routes in by_path.items():
        assert len(routes) == 1, f"{path} must be registered exactly once, found {len(routes)}"
        route = routes[0]
        assert isinstance(route, _MsgspecRoute), (
            f"{path} must be a _MsgspecRoute; a plain APIRoute breaks msgpack request "
            "bodies from the disaggregated frontend"
        )
        assert route.endpoint.__module__ == SYSTEM_ROUTER_MODULE


@pytest.mark.parametrize(
    ("healthy", "ready", "expected_status", "expected_body"),
    [
        (True, True, 200, ""),
        (True, False, 503, ""),
        (False, True, 503, _UNAVAILABLE),
        (False, False, 503, _UNAVAILABLE),
    ],
)
def test_health_distinguishes_engine_unhealthy_from_frontend_not_ready(
    healthy, ready, expected_status, expected_body
):
    readiness_calls = 0

    def readiness_probe() -> bool:
        nonlocal readiness_calls
        readiness_calls += 1
        return ready

    app = FastAPI()
    app.state.ops_serving_system = SystemServing(
        model="m", health_probe=lambda: healthy, readiness_probe=readiness_probe
    )
    attach_router(app)
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == expected_status
    assert response.text == expected_body
    assert readiness_calls == (1 if healthy else 0)
