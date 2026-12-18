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
"""Middleware-order snapshot of the aggregated and disaggregated apps.

Starlette's ``add_middleware`` inserts at position 0, so the last one added is
outermost. ``ServerArrivalTimeMiddleware`` assigns ``scope['state'] = {}`` and
``PerfMetricsMiddleware`` only ``setdefault``s into it, so their relative order
is load-bearing: swapping them wipes every perf-metrics record. VisualGen is not
listed: it takes the default code path without perf metrics, and no VisualGen
path can change middleware registration.
"""

from collections.abc import Iterator

import msgpack
import pytest
from test_common.serve.app_factory import AggConfig, CoordinatorConfig, DisaggConfig
from test_common.serve.middleware import middleware_snapshot

from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.serve.middleware.body_limit import RequestBodyLimitMiddleware

pytestmark = pytest.mark.cpu_only

_ARRIVAL_WITH_CLOCK = {"class": "ServerArrivalTimeMiddleware", "kwargs": ["adjusted_clock"]}
_ARRIVAL_PLAIN = {"class": "ServerArrivalTimeMiddleware", "kwargs": []}
_BODY_LIMIT = {"class": "RequestBodyLimitMiddleware", "kwargs": ["exempt_routes", "max_bytes"]}
_CHECKPOINT = {
    "class": "CheckpointAdmissionMiddleware",
    "kwargs": ["ingress", "lifecycle", "passive_paths", "passive_prefixes"],
}


def _perf(kwargs, expose_headers):
    return {
        "class": "PerfMetricsMiddleware",
        "kwargs": sorted(kwargs),
        "expose_headers": expose_headers,
    }


# Outermost first, matching middleware_snapshot.
EXPECTED = {
    "llm": (AggConfig(), [_ARRIVAL_WITH_CLOCK, _BODY_LIMIT]),
    "llm_checkpoint": (
        AggConfig(checkpoint=True),
        [_ARRIVAL_WITH_CLOCK, _BODY_LIMIT, _CHECKPOINT],
    ),
    "llm_checkpoint_perf_metrics": (
        AggConfig(checkpoint=True, return_perf_metrics=True),
        [
            _ARRIVAL_WITH_CLOCK,
            _perf(
                ["adjusted_clock", "expose_headers", "input_processing_observer", "writer"], True
            ),
            _BODY_LIMIT,
            _CHECKPOINT,
        ],
    ),
    "mm_encoder": (AggConfig(role=ServerRole.MM_ENCODER), [_ARRIVAL_WITH_CLOCK, _BODY_LIMIT]),
    "embedding": (AggConfig(role=ServerRole.EMBEDDING), [_ARRIVAL_WITH_CLOCK, _BODY_LIMIT]),
    "llm_perf_metrics": (
        AggConfig(return_perf_metrics=True),
        [
            _ARRIVAL_WITH_CLOCK,
            _perf(
                ["adjusted_clock", "expose_headers", "input_processing_observer", "writer"], True
            ),
            _BODY_LIMIT,
        ],
    ),
    "llm_perf_metrics_output_dir_only": (
        AggConfig(perf_metrics_output_dir=True),
        [
            _ARRIVAL_WITH_CLOCK,
            _perf(
                ["adjusted_clock", "expose_headers", "input_processing_observer", "writer"], False
            ),
            _BODY_LIMIT,
        ],
    ),
    "llm_perf_metrics_enable_metrics_env": (
        AggConfig(return_perf_metrics=True, env=(("ENABLE_METRICS", "true"),)),
        [
            _ARRIVAL_WITH_CLOCK,
            _perf(
                ["adjusted_clock", "expose_headers", "input_processing_observer", "writer"], True
            ),
            _BODY_LIMIT,
            {"class": "PrometheusInstrumentatorMiddleware"},
        ],
    ),
    "disagg_local": (DisaggConfig(), [_ARRIVAL_PLAIN, _BODY_LIMIT]),
    "disagg_fleet": (DisaggConfig(fleet=True), [_ARRIVAL_PLAIN, _BODY_LIMIT]),
    "disagg_local_perf_metrics": (
        DisaggConfig(return_perf_metrics=True),
        [_ARRIVAL_PLAIN, _perf(["expose_headers", "writer"], True), _BODY_LIMIT],
    ),
    "disagg_fleet_perf_metrics": (
        DisaggConfig(fleet=True, return_perf_metrics=True),
        [_ARRIVAL_PLAIN, _perf(["expose_headers", "writer"], True), _BODY_LIMIT],
    ),
    "coordinator": (
        CoordinatorConfig(),
        [{"class": "CoordinatorBodyLimitMiddleware", "kwargs": ["max_bytes"]}],
    ),
}


def _build(serve_env, config):
    if isinstance(config, AggConfig):
        return serve_env.build_openai_server(config).app
    if isinstance(config, DisaggConfig):
        return serve_env.build_disagg_server(config).app
    return serve_env.build_coordinator_server(config).app


def _failure(name, expected, got):
    return (
        f"Middleware stack of '{name}' changed: expected {expected}, got {got}. "
        "Starlette's add_middleware inserts at position 0, so the last one added is "
        "outermost. ServerArrivalTimeMiddleware assigns scope['state'] = {} and must stay "
        "outside PerfMetricsMiddleware, or every perf-metrics record is wiped. Agg passes "
        "adjusted_clock to both, disagg to neither. If the change is intended, update "
        "EXPECTED in tests/unittest/serve/test_middleware_order.py and say why in the PR "
        "body."
    )


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_middleware_order(name, serve_env):
    config, expected = EXPECTED[name]
    snapshot = middleware_snapshot(_build(serve_env, config))
    assert snapshot == expected, _failure(name, expected, snapshot)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_arrival_time_stays_outside_perf_metrics(name, serve_env):
    """When both are present, ServerArrivalTimeMiddleware is outermost."""
    config, _ = EXPECTED[name]
    classes = [entry["class"] for entry in middleware_snapshot(_build(serve_env, config))]
    if "PerfMetricsMiddleware" not in classes or "ServerArrivalTimeMiddleware" not in classes:
        return
    assert classes.index("ServerArrivalTimeMiddleware") < classes.index("PerfMetricsMiddleware"), (
        _failure(name, "ServerArrivalTimeMiddleware before PerfMetricsMiddleware", classes)
    )


def test_user_middleware_is_outermost(serve_env):
    """``--middleware`` classes are applied after construction, so they end up outermost."""
    from tensorrt_llm.serve.middleware.user_middleware import _apply_fastapi_middlewares

    server = serve_env.build_openai_server(AggConfig())
    _apply_fastapi_middlewares(server.app, ["test_common.serve.fakes.UserProbeMiddleware"])
    snapshot = middleware_snapshot(server.app)
    expected = [{"class": "UserProbeMiddleware"}, _ARRIVAL_WITH_CLOCK, _BODY_LIMIT]
    assert snapshot == expected, _failure("llm_user_middleware", expected, snapshot)


@pytest.mark.parametrize(
    "config, env, limit",
    [
        (AggConfig(), {}, 448 << 20),
        (AggConfig(enable_prompt_embeds=True), {}, 472 << 20),
        (AggConfig(), {"TRTLLM_MM_EMBEDS_MAX_BYTES": "1024"}, (64 << 20) + 1536),
        # The float16 workaround in the docs, with prompt_embeds on: 64 MiB + 3/2 x 16 MiB + 1 B.
        (
            AggConfig(enable_prompt_embeds=True),
            {"TRTLLM_MM_EMBEDS_MAX_BYTES": "1"},
            (88 << 20) + 1,
        ),
        (
            AggConfig(enable_prompt_embeds=True),
            {"TRTLLM_PROMPT_EMBEDS_MAX_BYTES": "2048"},
            (448 << 20) + 3072,
        ),
        (DisaggConfig(), {}, 448 << 20),
        # The frontend refuses prompt_embeds, so their limit does not count.
        (
            DisaggConfig(),
            {"TRTLLM_MM_EMBEDS_MAX_BYTES": "1024", "TRTLLM_PROMPT_EMBEDS_MAX_BYTES": "2048"},
            (64 << 20) + 1536,
        ),
        # Odd totals pin the rounding down of 3/2.
        (
            AggConfig(return_perf_metrics=True),
            {"TRTLLM_MM_EMBEDS_MAX_BYTES": "1001"},
            (64 << 20) + 1501,
        ),
        (
            DisaggConfig(return_perf_metrics=True),
            {"TRTLLM_MM_EMBEDS_MAX_BYTES": "1001"},
            (64 << 20) + 1501,
        ),
        # VisualGen keeps the room its image-edit route needs, and still follows a raised limit.
        (AggConfig(role=ServerRole.VISUAL_GEN), {"TRTLLM_MM_EMBEDS_MAX_BYTES": "1"}, 448 << 20),
        (
            AggConfig(role=ServerRole.VISUAL_GEN),
            {"TRTLLM_MM_EMBEDS_MAX_BYTES": str(512 << 20)},
            832 << 20,
        ),
        (CoordinatorConfig(), {}, 16 << 20),
    ],
    ids=[
        "agg",
        "agg_prompt_embeds",
        "agg_mm_env",
        "agg_mm_env_prompt_embeds",
        "agg_prompt_embeds_env",
        "disagg",
        "disagg_env",
        "agg_perf_metrics_env",
        "disagg_perf_metrics_env",
        "visual_gen_mm_env_floor",
        "visual_gen_mm_env_raised",
        "coordinator",
    ],
)
def test_body_limit_admits_the_embeddings_limits(
    config: AggConfig | DisaggConfig | CoordinatorConfig,
    env: dict[str, str],
    limit: int,
    serve_env,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The body limit is 64 MiB plus 3/2 of the embeddings limits the server applies.

    A VisualGen server's limit is at least 448 MiB.
    """
    for name in ("TRTLLM_MM_EMBEDS_MAX_BYTES", "TRTLLM_PROMPT_EMBEDS_MAX_BYTES"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    app = _build(serve_env, config)
    limiters = [m for m in app.user_middleware if issubclass(m.cls, RequestBodyLimitMiddleware)]
    assert [m.kwargs["max_bytes"] for m in limiters] == [limit]
    # Only a server with a decision head mounts the routes that bound their own body, for POST.
    # Of these servers only the aggregated LLM server has one.
    if isinstance(config, AggConfig) and config.role is None:
        exempt = {("POST", "/v1/decisions"), ("POST", "/v1/systemone")}
    else:
        exempt = set()
    assert [m.kwargs.get("exempt_routes", frozenset()) for m in limiters] == [exempt]


@pytest.mark.parametrize("value", ["0", "256MiB"])
@pytest.mark.parametrize(
    "config, name",
    [
        (AggConfig(), "TRTLLM_MM_EMBEDS_MAX_BYTES"),
        (AggConfig(enable_prompt_embeds=True), "TRTLLM_PROMPT_EMBEDS_MAX_BYTES"),
        (DisaggConfig(), "TRTLLM_MM_EMBEDS_MAX_BYTES"),
    ],
    ids=["agg_mm", "agg_prompt_embeds", "disagg_mm"],
)
def test_an_invalid_embeddings_limit_fails_startup(
    config: AggConfig | DisaggConfig,
    name: str,
    value: str,
    serve_env,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The body limit is derived at startup, so an invalid embeddings limit stops the server there."""
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        _build(serve_env, config)


def _chunks(count: int) -> Iterator[bytes]:
    """``count`` MiB of request body, sent in 1 MiB chunks without a declared length."""
    for _ in range(count):
        yield b" " * (1 << 20)


@pytest.mark.parametrize("config", [AggConfig(), DisaggConfig()], ids=["agg", "disagg"])
@pytest.mark.parametrize(
    "path, error_type",
    [("/v1/chat/completions", "RequestTooLargeError"), ("/v1/messages", "request_too_large")],
    ids=["openai", "anthropic"],
)
@pytest.mark.parametrize("declared", [True, False], ids=["content_length", "chunked"])
def test_a_server_refuses_a_body_over_its_limit(
    config: AggConfig | DisaggConfig,
    path: str,
    error_type: str,
    declared: bool,
    serve_env,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typed route answers a body over the limit with 413 in its API's error envelope."""
    # A body limit of 64 MiB + 1 B.
    monkeypatch.setenv("TRTLLM_MM_EMBEDS_MAX_BYTES", "1")
    client = serve_env.client(_build(serve_env, config), lifespan=False)
    if declared:
        headers = {"content-type": "application/json", "content-length": str((64 << 20) + 2)}
        response = client.post(path, content=b"{}", headers=headers)
    else:
        response = client.post(
            path, content=_chunks(65), headers={"content-type": "application/json"}
        )
    assert response.status_code == 413
    body = response.json()
    assert (body["error"]["type"] if path == "/v1/messages" else body["type"]) == error_type


def test_a_decision_path_is_limited_for_other_methods(serve_env) -> None:
    """A mounted self-limited route passes the body limit only for its own method."""
    client = serve_env.client(_build(serve_env, AggConfig()), lifespan=False)
    headers = {"content-type": "application/json", "content-length": str((448 << 20) + 1)}
    response = client.request("GET", "/v1/decisions", content=b"{}", headers=headers)
    assert response.status_code == 413


@pytest.mark.parametrize("declared", [True, False], ids=["content_length", "chunked"])
def test_the_coordinator_refuses_a_body_over_its_limit(declared: bool, serve_env) -> None:
    client = serve_env.client(_build(serve_env, CoordinatorConfig()), lifespan=False)
    if declared:
        headers = {"content-length": str((16 << 20) + 1)}
        response = client.post("/select", content=b"{}", headers=headers)
    else:
        response = client.post("/select", content=_chunks(17))
    assert response.status_code == 413
    assert msgpack.unpackb(response.content) == {"error": "coordinator request body too large"}
