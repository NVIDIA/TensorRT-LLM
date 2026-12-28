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
"""Unit tests for named tool_choice validation on ChatCompletionRequest."""

import pytest
from pydantic import ValidationError
from test_common.serve.app_factory import AggConfig, isolated_serve_env
from test_common.serve.fakes import FakeLLM

from tensorrt_llm.serve.openai_protocol.chat import ChatCompletionRequest
from tensorrt_llm.serve.openai_protocol.tools import (
    ChatCompletionNamedFunction,
    ChatCompletionNamedToolChoiceParam,
)
from tensorrt_llm.serve.openai_server import _parser_extracts_forced_tool_calls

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


def test_named_tool_choice_must_match_declared_tool() -> None:
    with pytest.raises(ValidationError) as exc:
        _request(tools=[_tool("foo"), _tool("baz")], tool_choice=_named_choice("bar"))
    msg = str(exc.value)
    assert "bar" in msg
    assert "not present in `tools`" in msg
    assert "['baz', 'foo']" in msg


def test_named_tool_choice_matches_declared_tool() -> None:
    req = _request(tools=[_tool("foo"), _tool("bar")], tool_choice=_named_choice("bar"))
    assert isinstance(req.tool_choice, ChatCompletionNamedToolChoiceParam)
    assert req.tool_choice.function.name == "bar"


def test_named_tool_choice_model_instance_is_validated() -> None:
    with pytest.raises(ValidationError, match="not present in `tools`"):
        ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            tools=[_tool("foo")],
            tool_choice=ChatCompletionNamedToolChoiceParam(
                function=ChatCompletionNamedFunction(name="bar")
            ),
        )


def test_named_tool_choice_without_tools_still_rejected() -> None:
    with pytest.raises(ValidationError, match="When using `tool_choice`, `tools` must be set"):
        _request(tool_choice=_named_choice("bar"))


def test_named_tool_choice_cannot_target_system_dynamic_tool_only() -> None:
    with pytest.raises(ValidationError, match="not present in `tools`"):
        ChatCompletionRequest.model_validate(
            {
                "model": "test-model",
                "messages": [
                    {"role": "system", "content": "sys", "tools": [_tool("dyn_fn")]},
                    {"role": "user", "content": "hi"},
                ],
                "tools": [_tool("foo")],
                "tool_choice": _named_choice("dyn_fn"),
            }
        )


@pytest.mark.parametrize("choice", ["none", "auto", "required"])
def test_string_tool_choices_remain_valid(choice: str) -> None:
    req = _request(tools=[_tool("foo")], tool_choice=choice)
    assert req.tool_choice == choice


def test_native_forced_call_parser_rejects_unknown_named_tool_choice_over_http(tmp_path) -> None:
    assert _parser_extracts_forced_tool_calls("kimi_k3")
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(tool_parser="kimi_k3"))
        client = env.client(server.app)

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "fake-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [_tool("foo")],
                "tool_choice": _named_choice("bar"),
            },
        )
        assert resp.status_code == 400
        assert "not present in `tools`" in resp.text
        assert isinstance(server.generator, FakeLLM)
        assert server.generator.generate_calls == []
