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
"""CPU-only unit tests for Qwen4 thinking controls, serving extension, and parsers."""

import json
from types import SimpleNamespace

import pytest

from tensorrt_llm.inputs.qwen4_thinking import (
    normalize_qwen4_chat_template_kwargs,
    normalize_qwen4_reasoning_effort,
)
from tensorrt_llm.inputs.utils import apply_chat_template
from tensorrt_llm.llmapi.reasoning import ReasoningParserFactory, detect_auto_reasoning_parser
from tensorrt_llm.llmapi.reasoning.qwen4 import Qwen4ReasoningParser
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve.extensions.qwen4 import Qwen4ServingExtension
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
    FunctionDefinition,
    KVCacheTruncateRequest,
    ResponseFormat,
    _response_format_to_guided_decoding_params,
)
from tensorrt_llm.serve.openai_server import _configure_parser_special_token_decoding
from tensorrt_llm.serve.parsers.tool.qwen3_coder_parser import Qwen3CoderToolParser, Qwen4ToolParser
from tensorrt_llm.serve.parsers.tool.tool_parser_factory import (
    ToolParserFactory,
    resolve_auto_tool_parser,
)
from tensorrt_llm.serve.render import RenderResources, prepare_chat_request
from tensorrt_llm.serve.resource_governor import _chat_route_request
from tensorrt_llm.serve.serving_extensions import get_serving_extension

pytestmark = pytest.mark.cpu_only

USER_MSG = {"role": "user", "content": "What is 17 * 23?"}
_OFF = {"enable_thinking": False, "reasoning_effort": "off"}
_UNSET = object()


class Qwen4Tokenizer:
    chat_template = None

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def apply_chat_template(
        self,
        conversation,
        tools=None,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=None,
        reasoning_effort=None,
        preserve_thinking=True,
    ):
        self.calls.append(
            {
                "enable_thinking": enable_thinking,
                "reasoning_effort": reasoning_effort,
                "preserve_thinking": preserve_thinking,
            }
        )
        return "rendered"


class _OtherTokenizer:
    chat_template = None

    def apply_chat_template(self, conversation, **kwargs):
        return kwargs


def _resources(tokenizer=None, *, processor=None, default_chat_template=None):
    return SimpleNamespace(
        tokenizer=Qwen4Tokenizer() if tokenizer is None else tokenizer,
        processor=processor,
        default_chat_template=default_chat_template,
    )


def _extended(resources=_UNSET, **fields) -> ChatCompletionRequest:
    request = ChatCompletionRequest(model="qwen4", messages=[USER_MSG], **fields)
    Qwen4ServingExtension().apply_chat_extensions_with_resources(
        request, _resources() if resources is _UNSET else resources
    )
    return request


def test_thinking_control_normalization() -> None:
    for effort, expected in [
        ("none", "off"),
        ("off", "off"),
        ("minimal", "low"),
        ("medium", "high"),
        ("  MAX ", "xhigh"),
        (SimpleNamespace(value="low"), "low"),
    ]:
        assert normalize_qwen4_reasoning_effort(effort) == expected
    for bad in ("unknown", "", 0.5, True, None):
        with pytest.raises(ValueError, match="Unsupported reasoning_effort"):
            normalize_qwen4_reasoning_effort(bad)

    assert normalize_qwen4_chat_template_kwargs({}) == {}
    assert normalize_qwen4_chat_template_kwargs({"reasoning_effort": "none"}) == _OFF
    assert normalize_qwen4_chat_template_kwargs({"reasoning_effort": "medium"}) == {
        "enable_thinking": True,
        "reasoning_effort": "high",
    }
    assert normalize_qwen4_chat_template_kwargs({"thinking": False}) == _OFF
    assert (
        normalize_qwen4_chat_template_kwargs({"enable_thinking": False, "reasoning_effort": "high"})
        == _OFF
    )
    assert normalize_qwen4_chat_template_kwargs({"preserve_thinking": False, "unknown": 1}) == {
        "preserve_thinking": False
    }

    for bad_kwargs, match in [
        ({"enable_thinking": "yes"}, "Unsupported enable_thinking"),
        ({"thinking": {"type": "enabled"}}, "Unsupported thinking"),
        ({"preserve_thinking": "true"}, "Unsupported preserve_thinking"),
        ({"enable_thinking": True, "reasoning_effort": "none"}, "contradicts"),
    ]:
        with pytest.raises(ValueError, match=match):
            normalize_qwen4_chat_template_kwargs(bad_kwargs)


def test_serving_extension_precedence_and_guards() -> None:
    cases = [
        ({}, {}),
        (dict(reasoning_effort="minimal"), {"enable_thinking": True, "reasoning_effort": "low"}),
        (dict(reasoning_effort="none"), _OFF),
        (
            dict(reasoning_effort="high", chat_template_kwargs={"reasoning_effort": "low"}),
            {"enable_thinking": True, "reasoning_effort": "low"},
        ),
        (
            dict(reasoning_effort="none", chat_template_kwargs={"enable_thinking": True}),
            {"enable_thinking": True},
        ),
        (dict(reasoning_effort="high", chat_template_kwargs={"enable_thinking": False}), _OFF),
        (dict(reasoning_effort="none", chat_template_kwargs={"enable_thinking": None}), _OFF),
    ]
    for fields, expected in cases:
        req = _extended(**fields)
        assert req.chat_template_kwargs == expected
        template_kwargs = fields.get("chat_template_kwargs") or {}
        assert isinstance(template_kwargs, dict)
        client_keys = {k for k, v in template_kwargs.items() if v is not None}
        assert set(req.injected_chat_template_kwargs or ()) == set(expected) - client_keys

    pruned = _extended(
        chat_template_kwargs={"enable_thinking": True, "clear_thinking": False},
        injected_chat_template_kwargs=["clear_thinking", "enable_thinking"],
    )
    assert pruned.chat_template_kwargs == {"enable_thinking": True}
    assert pruned.injected_chat_template_kwargs == ["enable_thinking"]
    with pytest.raises(ValueError, match="contradicts"):
        _extended(chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "off"})

    for res, extra in [
        (None, {}),
        (_resources(default_chat_template="{{ messages }}"), {}),
        (_resources(processor=SimpleNamespace(chat_template="{{ messages }}")), {}),
        (_resources(), {"chat_template": "{{ messages }}"}),
    ]:
        req = _extended(
            resources=res,
            reasoning_effort="medium",
            chat_template_kwargs={"custom_flag": 1},
            **extra,
        )
        assert req.chat_template_kwargs == {"custom_flag": 1}
        assert req.injected_chat_template_kwargs is None

    # A non-Qwen4Tokenizer on qwen4_exp (e.g. Qwen3.8-Flash-Next) delegates to Qwen3.8
    # effort forwarding without stripping custom Jinja kwargs.
    jinja_req = _extended(
        resources=_resources(_OtherTokenizer()),
        reasoning_effort="medium",
        chat_template_kwargs={"custom_flag": 1},
    )
    assert jinja_req.chat_template_kwargs == {"custom_flag": 1, "reasoning_effort": "medium"}
    assert jinja_req.injected_chat_template_kwargs == ["reasoning_effort"]

    wrapped = _extended(
        resources=_resources(SimpleNamespace(tokenizer=Qwen4Tokenizer())),
        reasoning_effort="max",
    )
    assert wrapped.chat_template_kwargs == {"enable_thinking": True, "reasoning_effort": "xhigh"}
    for model_type in ("qwen4_exp", "qwen4_moe"):
        ext = get_serving_extension(model_type)
        assert isinstance(ext, Qwen4ServingExtension)
        assert ext.omit_chat_eos is True


def test_governor_and_native_apply_chat_template() -> None:
    prepared = prepare_chat_request(
        ChatCompletionRequest(model="qwen4", messages=[USER_MSG], reasoning_effort="none"),
        RenderResources(
            tokenizer=Qwen4Tokenizer(),
            model_type="qwen4_exp",
            extension=get_serving_extension("qwen4_exp"),
        ),
    )
    assert prepared.request.chat_template_kwargs == _OFF

    trunc = KVCacheTruncateRequest(model="qwen4", messages=[USER_MSG], reasoning_effort="none")
    chat_req = _chat_route_request(trunc, get_serving_extension("qwen4_exp"), _resources())
    assert chat_req.chat_template_kwargs == _OFF

    tok = Qwen4Tokenizer()
    out = apply_chat_template(
        model_type="qwen4_exp",
        tokenizer=tok,
        processor=None,
        conversation=[USER_MSG],
        add_generation_prompt=True,
        mm_placeholder_counts=[{}],
        chat_template_kwargs={"reasoning_effort": "max", "unknown_key": 1},
    )
    assert out == "rendered"
    assert tok.calls == [
        {"enable_thinking": True, "reasoning_effort": "xhigh", "preserve_thinking": True}
    ]


def test_qwen4_parsers(tmp_path) -> None:
    for model_type, expected_reasoning, expected_tool in [
        ("qwen4_moe", "qwen4", "qwen4"),
        ("qwen4_exp", "qwen3_5", "qwen3_coder"),
    ]:
        (tmp_path / "config.json").write_text(f'{{"model_type": "{model_type}"}}')
        assert detect_auto_reasoning_parser(str(tmp_path)).parser == expected_reasoning
        assert resolve_auto_tool_parser(str(tmp_path)) == expected_tool

    assert Qwen4ReasoningParser.needs_raw_special_tokens is True
    assert ReasoningParserFactory.needs_raw_special_tokens("qwen4") is True
    tool_parser = ToolParserFactory.create_tool_parser("qwen4")
    assert isinstance(tool_parser, Qwen4ToolParser)
    assert Qwen4ToolParser.needs_raw_special_tokens is True
    assert Qwen3CoderToolParser.needs_raw_special_tokens is False

    for reasoning_name, tool_name, has_tools, expected_skip in [
        ("qwen4", None, False, False),
        (None, "qwen4", True, False),
        (None, "qwen4", False, True),
    ]:
        sp = SamplingParams()
        _configure_parser_special_token_decoding(
            sp,
            reasoning_parser_name=reasoning_name,
            tool_parser_name=tool_name,
            has_tools=has_tools,
        )
        assert sp.skip_special_tokens is expected_skip

    for tail, text, reasoning, content in [
        (
            "<think>",
            "17*23 is 391.</think>The answer is 391.",
            "17*23 is 391.",
            "The answer is 391.",
        ),
        ("<think>", "</think>The answer is 391.", "", "The answer is 391."),
        ("<think></think>", "The answer is 391.", "", "The answer is 391."),
    ]:
        prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n" + tail
        thinking = ReasoningParserFactory.resolve_prefilled_thinking("qwen4", prompt)
        assert thinking is (tail == "<think>")
        kwargs = {"enable_thinking": thinking}
        whole = ReasoningParserFactory.create_reasoning_parser("qwen4", kwargs).parse(text)
        streamed = ReasoningParserFactory.create_reasoning_parser("qwen4", kwargs)
        parts = [streamed.parse_delta(ch) for ch in text] + [streamed.finish()]
        assert (whole.reasoning_content.strip(), whole.content.strip()) == (reasoning, content)
        assert "".join(p.reasoning_content for p in parts).strip() == reasoning
        assert "".join(p.content for p in parts).strip() == content

    for off_kwargs in ({"thinking": False}, {"reasoning_effort": "none"}):
        whole = ReasoningParserFactory.create_reasoning_parser("qwen4", off_kwargs).parse(
            "The answer is 391."
        )
        streamed = ReasoningParserFactory.create_reasoning_parser("qwen4", off_kwargs)
        parts = [streamed.parse_delta(ch) for ch in "The answer is 391."] + [streamed.finish()]
        assert (whole.reasoning_content, whole.content) == ("", "The answer is 391.")
        assert "".join(p.reasoning_content for p in parts) == ""
        assert "".join(p.content for p in parts) == "The answer is 391."

    # Prompt-resolved enable_thinking=True wins even if raw reasoning_effort="off" stayed in kwargs.
    resolved_on = ReasoningParserFactory.create_reasoning_parser(
        "qwen4", {"enable_thinking": True, "thinking": True, "reasoning_effort": "off"}
    ).parse("17*23 is 391.</think>The answer is 391.")
    assert (resolved_on.reasoning_content, resolved_on.content) == (
        "17*23 is 391.",
        "The answer is 391.",
    )

    assert ReasoningParserFactory.structured_output_format("qwen4")({}, None) is not None
    for off_kwargs in (_OFF, {"thinking": False}, {"reasoning_effort": "none"}):
        params = _response_format_to_guided_decoding_params(
            ResponseFormat(type="json_object"),
            structured_output_format=ReasoningParserFactory.structured_output_format("qwen4"),
            chat_template_kwargs=off_kwargs,
        )
        assert params.structural_tag is None
        assert params.json_object is True

    for on_kwargs in (None, {"enable_thinking": True}, {"reasoning_effort": "high"}):
        params = _response_format_to_guided_decoding_params(
            ResponseFormat(type="json_object"),
            structured_output_format=ReasoningParserFactory.structured_output_format("qwen4"),
            chat_template_kwargs=on_kwargs,
        )
        fmt = json.loads(params.structural_tag)["format"]
        assert fmt["type"] == "sequence"
        assert fmt["elements"][0]["type"] == "tag"
        assert fmt["elements"][0]["begin"] == ""
        assert fmt["elements"][0]["end"] == "</think>"
        assert fmt["elements"][1]["type"] == "json_schema"

    weather_tool = ChatCompletionToolsParam(
        type="function",
        function=FunctionDefinition(
            name="get_weather",
            description="Weather of a city",
            parameters={"type": "object", "properties": {"city": {"type": "string"}}},
        ),
    )
    tool_call = (
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    result = ReasoningParserFactory.create_reasoning_parser("qwen4").parse(
        "Look it up." + tool_call
    )
    assert result.reasoning_content.strip() == "Look it up."
    parsed = ToolParserFactory.create_tool_parser("qwen4").detect_and_parse(
        result.content, [weather_tool]
    )
    assert [(c.name, json.loads(c.parameters)) for c in parsed.calls] == [
        ("get_weather", {"city": "Paris"})
    ]
