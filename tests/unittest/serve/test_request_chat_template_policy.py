# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Request chat-template permissions through the HTTP entry points."""

from pathlib import Path

import httpx
import msgspec
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from test_common.serve.app_factory import AggConfig, DisaggConfig, ServeTestEnv, isolated_serve_env
from test_common.serve.fakes import FakeLLM

from tensorrt_llm.llmapi.disagg_utils import CtxGenServerConfig, DisaggServerConfig
from tensorrt_llm.serve.openai_disagg_server import OpenAIDisaggServer
from tensorrt_llm.serve.openai_protocol.common import DisaggregatedParams
from tensorrt_llm.serve.openai_protocol.responses import ResponsesResponse

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("server_kind", ["aggregated", "disaggregated"])
@pytest.mark.parametrize(
    "endpoint",
    [
        pytest.param("/v1/chat/completions", id="chat"),
        pytest.param("/v1/responses", id="responses"),
    ],
)
@pytest.mark.parametrize("template", ["custom-template", ""])
def test_chat_template_kwargs_follow_server_policy(
    serve_env: ServeTestEnv, server_kind: str, endpoint: str, template: str
) -> None:
    if server_kind == "disaggregated":
        server = serve_env.build_disagg_server(DisaggConfig())
    else:
        server = serve_env.build_openai_server(AggConfig())
    client = serve_env.client(server.app, lifespan=False)

    body: dict[str, object] = {
        "model": "fake-model",
        "chat_template_kwargs": {"chat_template": template},
    }
    if endpoint == "/v1/responses":
        body.update(input="hello", max_output_tokens=1, store=False)
    else:
        body.update(messages=[{"role": "user", "content": "hello"}], max_tokens=1)
    response = client.post(endpoint, json=body)

    assert response.status_code == 400, response.text
    assert "chat_template cannot be supplied" in response.text


def test_message_text_and_template_controls_remain_accepted(tmp_path: Path) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig())
        client = env.client(server.app, lifespan=False)

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "fake-model",
                "messages": [{"role": "user", "content": "{{ messages }}"}],
                "chat_template_kwargs": {"enable_thinking": False},
                "max_tokens": 1,
            },
        )

        assert response.status_code == 200, response.text
        assert isinstance(server.generator, FakeLLM)
        assert server.generator.generate_calls


@pytest.mark.parametrize("chat_template_kwargs", [{"enable_thinking": False}, True])
def test_aggregated_responses_accept_template_controls(
    tmp_path: Path, chat_template_kwargs: dict[str, bool] | bool
) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig())
        client = env.client(server.app, lifespan=False)
        response = client.post(
            "/v1/responses",
            json={
                "model": "fake-model",
                "input": "{{ messages }}",
                "chat_template_kwargs": chat_template_kwargs,
                "max_output_tokens": 1,
                "store": False,
            },
        )

        assert response.status_code == 200, response.text
        assert isinstance(server.generator, FakeLLM)
        assert server.generator.generate_calls


@pytest.mark.asyncio
async def test_disaggregated_responses_accept_ignored_template_options(tmp_path: Path) -> None:
    received = []

    async def health(request: web.Request) -> web.Response:
        return web.Response()

    async def server_info(request: web.Request) -> web.Response:
        return web.json_response(
            {"model": "fake-model", "model_type": "llama", "tokens_per_block": 32}
        )

    async def respond(request: web.Request) -> web.Response:
        received.append(msgspec.msgpack.decode(await request.read()))
        response = ResponsesResponse(
            model="fake-model",
            output=[],
            parallel_tool_calls=False,
            temperature=1.0,
            tool_choice="auto",
            tools=[],
            top_p=1.0,
            background=False,
            service_tier="auto",
            status="completed",
            top_logprobs=0,
            truncation="disabled",
            finish_reason="stop",
            disaggregated_params=DisaggregatedParams(request_type="context_only"),
        )
        return web.json_response(response.model_dump(mode="json"))

    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_get("/server_info", server_info)
    app.router.add_post("/v1/responses", respond)

    async with TestServer(app) as worker:
        config = DisaggServerConfig(
            server_configs=[
                CtxGenServerConfig(type="ctx", hostname=worker.host, port=worker.port),
                CtxGenServerConfig(type="gen", hostname=worker.host, port=worker.port),
            ],
            node_id=0,
        )
        with isolated_serve_env(tmp_path):
            server = OpenAIDisaggServer(config, req_timeout_secs=5, server_start_timeout_secs=5)
            try:
                await server._service.setup()
                transport = httpx.ASGITransport(app=server.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                    response = await client.post(
                        "/v1/responses",
                        json={
                            "model": "fake-model",
                            "input": "hello",
                            "chat_template_kwargs": True,
                            "max_output_tokens": 1,
                            "store": False,
                        },
                    )
            finally:
                await server._service.teardown()
                await server._ctx_router.close()
                await server._gen_router.close()

    assert response.status_code == 200, response.text
    assert response.json()["status"] == "completed"
    assert len(received) == 1
    assert received[0]["chat_template_kwargs"] is True
