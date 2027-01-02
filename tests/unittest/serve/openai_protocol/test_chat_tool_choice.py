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
"""Unit tests for named tool_choice validation on /v1/chat/completions."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from test_common.serve.app_factory import AggConfig, isolated_serve_env
from test_common.serve.fakes import FakeLLM, ScriptedOutput, ScriptedStep

from tensorrt_llm.serve.extensions.kimi_k3 import KimiK3ServingExtension
from tensorrt_llm.serve.openai_protocol.chat import ChatCompletionRequest
from tensorrt_llm.serve.openai_server import _parser_extracts_forced_tool_calls
from tensorrt_llm.serve.render.resources import RenderResources

pytestmark = pytest.mark.cpu_only


def _tool(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {"type": "object", "properties": {}},
        },
    }


def _named_choice(name: str) -> dict:
    return {"type": "function", "function": {"name": name}}


def _request(**extra) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate(
        {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            **extra,
        }
    )


def test_named_tool_choice_without_tools_still_rejected() -> None:
    with pytest.raises(ValidationError, match="When using `tool_choice`, `tools` must be set"):
        _request(tool_choice=_named_choice("bar"))


@pytest.mark.parametrize("choice", ["none", "auto", "required"])
def test_string_tool_choices_remain_valid(choice: str) -> None:
    req = _request(tools=[_tool("foo")], tool_choice=choice)
    assert req.tool_choice == choice


@pytest.mark.parametrize("tool_parser", ["kimi_k3", "qwen3", None])
def test_unknown_named_tool_choice_returns_openai_error_response(
    tmp_path, tool_parser: str | None
) -> None:
    if tool_parser == "kimi_k3":
        assert _parser_extracts_forced_tool_calls("kimi_k3")
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(tool_parser=tool_parser))
        client = env.client(server.app)

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "fake-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [_tool("foo"), _tool("baz")],
                "tool_choice": _named_choice("bar"),
            },
        )
        assert resp.status_code == 400
        body = resp.json()
        assert body["object"] == "error"
        assert "bar" in body["message"]
        assert "not present in `tools`" in body["message"]
        assert "['baz', 'foo']" in body["message"]
        assert isinstance(server.generator, FakeLLM)
        assert server.generator.generate_calls == []


def test_named_tool_choice_cannot_target_system_dynamic_tool_only(tmp_path, monkeypatch) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(tool_parser="kimi_k3"))
        monkeypatch.setattr(server, "model_config", SimpleNamespace(model_type="kimi_k3"))
        extension = RenderResources.from_server(server).extension
        assert isinstance(extension, KimiK3ServingExtension)
        messages = [
            {"role": "system", "content": "", "tools": [_tool("dyn_fn")]},
            {"role": "user", "content": "hi"},
        ]
        assert [t["function"]["name"] for t in extension.dynamic_tools(messages)] == ["dyn_fn"]
        client = env.client(server.app)

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "fake-model",
                "messages": messages,
                "tools": [_tool("foo")],
                "tool_choice": _named_choice("dyn_fn"),
            },
        )
        assert resp.status_code == 400
        body = resp.json()
        assert body["object"] == "error"
        assert "dyn_fn" in body["message"]
        assert "not present in `tools`" in body["message"]
        assert "['foo']" in body["message"]
        assert isinstance(server.generator, FakeLLM)
        assert server.generator.generate_calls == []


def test_native_forced_call_parser_accepts_declared_named_tool_choice(tmp_path) -> None:
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(tool_parser="kimi_k3"))
        assert isinstance(server.generator, FakeLLM)
        server.generator.script(
            ScriptedOutput(steps=(ScriptedStep(text="{}", token_ids=(5,), finish_reason="stop"),))
        )
        client = env.client(server.app)

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "fake-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [_tool("foo"), _tool("bar")],
                "tool_choice": _named_choice("bar"),
            },
        )
        assert resp.status_code == 200, resp.text
        assert len(server.generator.generate_calls) == 1
