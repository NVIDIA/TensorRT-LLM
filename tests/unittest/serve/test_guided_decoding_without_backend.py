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
"""OpenAIServer HTTP routes keep accepting output formats without a guided decoding backend."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from test_common.llm_stubs import ExecutorStubLLM
from test_common.serve.app_factory import AggConfig, ServeTestEnv, isolated_serve_env

from tensorrt_llm.logger import logger
from tensorrt_llm.serve import openai_server as openai_server_module
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    CompletionResponse,
    CompletionResponseChoice,
    UsageInfo,
)

pytestmark = pytest.mark.cpu_only

_MODEL = "fake-model"
_JSON_SCHEMA = {"type": "object"}
_JSON_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "out", "schema": _JSON_SCHEMA},
}
_USAGE = UsageInfo(prompt_tokens=3, completion_tokens=4, total_tokens=7)
_ANSWER = '{"answer": "ok"}'


def _make_http_generate_async_client(
    serve_env: ServeTestEnv,
    monkeypatch: pytest.MonkeyPatch,
    *,
    tool_parser: str | None = None,
    use_harmony: bool = False,
) -> tuple[TestClient, ExecutorStubLLM]:
    server = serve_env.build_openai_server(
        AggConfig(
            model_name=_MODEL,
            model_type="gpt_oss" if use_harmony else "llama",
            tool_parser=tool_parser,
        )
    )
    llm = ExecutorStubLLM(guided_decoding_backend=None, tokenizer=server.tokenizer)
    server.generator = llm

    completion = CompletionResponse(
        model=_MODEL,
        choices=[CompletionResponseChoice(index=0, text=_ANSWER, finish_reason="stop")],
        usage=_USAGE,
    )
    monkeypatch.setattr(
        openai_server_module, "completion_response_post_processor", lambda *_args: completion
    )
    responses_body = SimpleNamespace(
        prompt_token_ids=None, model_dump=lambda **_kwargs: {"object": "response"}
    )
    monkeypatch.setattr(
        openai_server_module,
        "responses_api_create_response",
        AsyncMock(return_value=responses_body),
    )
    server.await_disconnected = AsyncMock()
    server._extract_metrics = AsyncMock()
    server._create_chat_response = AsyncMock(
        return_value=ChatCompletionResponse(
            model=_MODEL,
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=_ANSWER),
                    finish_reason="stop",
                )
            ],
            usage=_USAGE,
        )
    )
    if use_harmony:
        server.harmony_adapter = SimpleNamespace(get_stop_tokens=lambda: [7])
        monkeypatch.setattr(
            openai_server_module,
            "tokenize_harmony_chat_request",
            lambda *_args, **_kwargs: [1, 2, 3],
        )
    return serve_env.client(server.app, lifespan=False), llm


def _recorded_warnings(log_mock: Mock) -> list[str]:
    return [
        " ".join(str(part) for part in call.args[1:])
        for call in log_mock.call_args_list
        if call.args[0] == logger.WARNING
    ]


@pytest.mark.parametrize(
    "path, payload, use_harmony",
    [
        pytest.param(
            "/v1/chat/completions",
            {
                "model": _MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": _JSON_RESPONSE_FORMAT,
            },
            False,
            id="chat",
        ),
        pytest.param(
            "/v1/completions",
            {
                "model": _MODEL,
                "prompt": [1, 2, 3],
                "response_format": _JSON_RESPONSE_FORMAT,
            },
            False,
            id="completions",
        ),
        pytest.param(
            "/v1/responses",
            {
                "model": _MODEL,
                "input": "hi",
                "store": False,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "out",
                        "schema": _JSON_SCHEMA,
                    }
                },
            },
            False,
            id="responses",
        ),
        pytest.param(
            "/v1/messages",
            {
                "model": _MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 16,
                "output_config": {"format": {"type": "json_schema", "schema": _JSON_SCHEMA}},
            },
            False,
            id="messages",
        ),
        pytest.param(
            "/v1/chat/completions",
            {
                "model": _MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": _JSON_RESPONSE_FORMAT,
            },
            True,
            id="harmony-chat",
        ),
    ],
)
def test_openai_routes_accept_output_format_without_guided_decoding_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    payload: dict[str, object],
    use_harmony: bool,
) -> None:
    monkeypatch.setattr(logger, "_appeared_keys", set())
    log_mock = Mock()
    monkeypatch.setattr(logger, "log", log_mock)
    with isolated_serve_env(tmp_path) as env:
        client, llm = _make_http_generate_async_client(env, monkeypatch, use_harmony=use_harmony)
        with llm:
            for _ in range(2):
                response = client.post(path, json=payload)
                assert response.status_code == 200, response.text

            assert len(llm._stub_executor.submitted_sampling_params) == 2
            for submitted in llm._stub_executor.submitted_sampling_params:
                guided = submitted.guided_decoding
                assert guided is not None
                if use_harmony:
                    assert guided.structural_tag is not None
                else:
                    assert guided.json == _JSON_SCHEMA
    unenforced_warnings = [
        msg for msg in _recorded_warnings(log_mock) if "will not be enforced" in msg
    ]
    assert len(unenforced_warnings) == 1


@pytest.mark.parametrize(
    "tool_parser, expect_tag, expect_warning",
    [
        pytest.param("qwen3", True, False, id="qwen3-structural-tag"),
        pytest.param("qwen3_coder", False, True, id="qwen3-coder-unsupported-warning"),
    ],
)
def test_openai_chat_preserves_strict_tool_handling_without_guided_decoding_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tool_parser: str,
    expect_tag: bool,
    expect_warning: bool,
) -> None:
    monkeypatch.setattr(logger, "_appeared_keys", set())
    log_mock = Mock()
    monkeypatch.setattr(logger, "log", log_mock)
    payload = {
        "model": _MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "strict": True,
                    "parameters": _JSON_SCHEMA,
                },
            }
        ],
    }

    with isolated_serve_env(tmp_path) as env:
        client, llm = _make_http_generate_async_client(env, monkeypatch, tool_parser=tool_parser)
        with llm:
            response = client.post("/v1/chat/completions", json=payload)

            assert response.status_code == 200, response.text
            assert len(llm._stub_executor.submitted_sampling_params) == 1
            if expect_tag:
                assert llm._stub_executor.submitted_sampling_params[0].guided_decoding is not None
                assert (
                    llm._stub_executor.submitted_sampling_params[0].guided_decoding.structural_tag
                    is not None
                )
            else:
                assert llm._stub_executor.submitted_sampling_params[0].guided_decoding is None
    warnings = _recorded_warnings(log_mock)
    assert any("does not support structural tags" in msg for msg in warnings) is expect_warning
    assert any("will not be enforced" in msg for msg in warnings) is expect_tag
