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
"""Route snapshot of the VisualGen serving configuration.

Lives under a ``visual_gen/`` path so that VisualGen-only pull requests, whose
CI keeps only test entries containing ``visual_gen/``, still run it.
"""

import inspect

import pytest
from test_common.serve.app_factory import isolated_serve_env
from test_common.serve.routes import (
    VISUAL_GEN_CONFIGS,
    compare,
    effective_routes,
    format_failure,
    read_reference,
    snapshot_config,
)

from tensorrt_llm.serve.api.visual_gen.serving_images import ImageServing
from tensorrt_llm.serve.api.visual_gen.serving_videos import VideoServing

pytestmark = pytest.mark.cpu_only

_DOC_ROUTES = {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}
_VISUAL_GEN_OPENAPI_HANDLERS = {
    ("/v1/images/generations", "post"): ImageServing.openai_image_generation,
    ("/v1/images/edits", "post"): ImageServing.openai_image_edit,
    ("/v1/images/{image_id}/content", "get"): ImageServing.get_image_content,
    ("/v1/videos", "post"): VideoServing.openai_video_generation_async,
    ("/v1/videos/sync", "post"): VideoServing.openai_video_generation_sync,
    ("/v1/videos/generations", "post"): VideoServing.openai_video_generation_sync,
    ("/v1/videos", "get"): VideoServing.list_videos,
    ("/v1/videos/{video_id}", "get"): VideoServing.get_video_metadata,
    ("/v1/videos/{video_id}/content", "get"): VideoServing.get_video_content,
    ("/v1/videos/{video_id}", "delete"): VideoServing.delete_video,
}


@pytest.mark.parametrize("config", VISUAL_GEN_CONFIGS, ids=lambda config: config.name)
def test_visual_gen_routes_match_reference(config, tmp_path):
    reference = read_reference()
    recorded = reference["configs"][config.name]
    live = snapshot_config(config, tmp_path)
    assert recorded.get("error") == live.get("error")
    differences = compare(recorded.get("routes", []), live.get("routes", []))
    assert not differences, format_failure(config.name, differences)


@pytest.mark.parametrize("config", VISUAL_GEN_CONFIGS, ids=lambda config: config.name)
def test_visual_gen_routes_use_plain_api_route(config, tmp_path):
    live = snapshot_config(config, tmp_path)
    for record in live["routes"]:
        methods, path, cls = record.split(" ")[:3]
        if path in _DOC_ROUTES:
            assert cls == "Route", record
        else:
            assert cls == "APIRoute", (
                f"{record}: standalone VisualGenServer registers FastAPI's plain APIRoute "
                "(no disaggregated msgpack or KV-hints route class)."
            )


@pytest.mark.parametrize("config", VISUAL_GEN_CONFIGS, ids=lambda config: config.name)
def test_visual_gen_openapi_descriptions_match_handlers(config, tmp_path):
    with isolated_serve_env(tmp_path) as env:
        server = env.build_visual_gen_server(config.build)
        paths = server.app.openapi()["paths"]

    observed = {
        (path, method)
        for path, operations in paths.items()
        if path.startswith(("/v1/images", "/v1/videos"))
        for method in operations
    }
    assert observed == set(_VISUAL_GEN_OPENAPI_HANDLERS)

    for (path, method), handler in _VISUAL_GEN_OPENAPI_HANDLERS.items():
        expected = inspect.cleandoc(handler.__doc__ or "")
        assert expected, f"{handler.__qualname__} must define a docstring"
        assert paths[path][method].get("description") == expected

    assert paths["/v1/videos"]["post"]["description"].startswith(
        "Asynchronous video generation endpoint"
    )
    assert paths["/v1/videos/sync"]["post"]["description"].startswith(
        "Synchronous video generation endpoint"
    )


def test_session_route_is_local_to_the_streaming_app(tmp_path, monkeypatch):
    from test_common.serve import fakes_visual_gen

    from tensorrt_llm.visual_gen.streaming import StreamingVisualGen

    class FakeStreamingVisualGen(fakes_visual_gen.FakeVisualGen, StreamingVisualGen):
        pass

    def session_routes():
        with isolated_serve_env(tmp_path) as env:
            app = env.build_visual_gen_server(VISUAL_GEN_CONFIGS[0].build).app
            return [
                type(route).__name__
                for path, route in effective_routes(app)
                if path == "/v1/sessions"
            ]

    with monkeypatch.context() as mp:
        mp.setattr(fakes_visual_gen, "FakeVisualGen", FakeStreamingVisualGen)
        assert session_routes() == ["APIWebSocketRoute"]
    # Building one streaming app must leave the default router unchanged.
    assert session_routes() == []
