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
"""Route provenance of the system endpoints, and the request body limit, of the standalone VisualGenServer.

Lives under a ``visual_gen/`` path so that VisualGen-only pull requests, whose
CI keeps only test entries containing ``visual_gen/``, still run it.
"""

import pytest
from fastapi.routing import APIRoute
from test_common.serve.app_factory import VisualGenConfig, isolated_serve_env
from test_common.serve.routes import VISUAL_GEN_CONFIGS, effective_routes

from tensorrt_llm._http_body_limit import RequestBodyLimitMiddleware

pytestmark = pytest.mark.cpu_only

SYSTEM_PATHS = ("/health", "/version", "/v1/models")
VISUAL_GEN_SERVER_MODULE = "tensorrt_llm.serve.api.visual_gen.server"


@pytest.mark.parametrize("config", VISUAL_GEN_CONFIGS, ids=lambda config: config.name)
def test_routes_come_from_visual_gen_server(config, tmp_path):
    with isolated_serve_env(tmp_path) as env:
        server = env.build_visual_gen_server(config.build)
        by_path = {path: [] for path in SYSTEM_PATHS}
        for path, route in effective_routes(server.app):
            if path in by_path:
                by_path[path].append(route)
    for path, routes in by_path.items():
        assert len(routes) == 1, f"{path} must be registered exactly once, found {len(routes)}"
        route = routes[0]
        assert type(route) is APIRoute, (
            f"{path} must be FastAPI's plain APIRoute on standalone VisualGenServer"
        )
        assert route.endpoint.__module__ == VISUAL_GEN_SERVER_MODULE
    assert server.app.url_path_for("get_model") == "/v1/models"
    assert server.app.openapi()["paths"]["/v1/models"]["get"]["operationId"] == (
        "get_model_v1_models_get"
    )


def test_visual_gen_server_refuses_a_body_over_448_mib(tmp_path) -> None:
    """The limit is exactly 448 MiB, even with a raised embeddings limit, and refuses with 413."""
    config = VisualGenConfig(env=(("TRTLLM_MM_EMBEDS_MAX_BYTES", str(512 << 20)),))
    headers = {"content-type": "application/json", "content-length": str((448 << 20) + 1)}
    with isolated_serve_env(tmp_path) as env:
        app = env.build_visual_gen_server(config).app
        limits = [
            m.kwargs["max_bytes"]
            for m in app.user_middleware
            if m.cls is RequestBodyLimitMiddleware
        ]
        client = env.client(app, lifespan=False)
        response = client.post("/v1/images/generations", content=b"{}", headers=headers)
    assert limits == [448 << 20]
    assert response.status_code == 413
    assert response.json()["type"] == "RequestTooLargeError"
