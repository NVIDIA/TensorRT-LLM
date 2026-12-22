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
"""CPU-only unit tests for Qwen3.8 parsers, auto-detection, and serving extension."""

import json
from types import SimpleNamespace

import jinja2
import pytest

from tensorrt_llm.llmapi.reasoning import ReasoningParserFactory, detect_auto_reasoning_parser
from tensorrt_llm.serve.extensions.qwen3_8 import Qwen38ServingExtension, normalize_qwen38_effort
from tensorrt_llm.serve.extensions.qwen4 import Qwen4ServingExtension
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
    FunctionDefinition,
    ResponseFormat,
    _response_format_to_guided_decoding_params,
)
from tensorrt_llm.serve.parsers.tool.qwen3_coder_parser import Qwen3CoderToolParser
from tensorrt_llm.serve.parsers.tool.tool_parser_factory import resolve_auto_tool_parser
from tensorrt_llm.serve.serving_extensions import get_serving_extension, normalize_reasoning_effort

pytestmark = pytest.mark.cpu_only

USER_MSG = {"role": "user", "content": "What is 17 * 23?"}
WEATHER_TOOL = ChatCompletionToolsParam(
    type="function",
    function=FunctionDefinition(
        name="get_weather",
        parameters={
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "meta": {"anyOf": [{"type": "object"}, {"type": "string"}]},
                "tags": {"anyOf": [{"type": "array"}, {"type": "string"}]},
            },
        },
    ),
)


class _JinjaTokenizer:
    chat_template = "{{ messages }}"


class Qwen4Tokenizer:
    chat_template = None

    def apply_chat_template(
        self, conversation, enable_thinking=None, reasoning_effort=None, preserve_thinking=True
    ):
        raise NotImplementedError


def _extended(
    model_type: str = "qwen3_5_moe_text", tokenizer=None, **fields
) -> ChatCompletionRequest:
    req = ChatCompletionRequest(model="qwen38", messages=[USER_MSG], **fields)
    res = SimpleNamespace(
        tokenizer=_JinjaTokenizer() if tokenizer is None else tokenizer,
        processor=None,
        default_chat_template=None,
    )
    get_serving_extension(model_type).apply_chat_extensions_with_resources(req, res)
    return req


def test_auto_selection_and_qwen4_exp_dispatch(tmp_path) -> None:
    for model_type in ("qwen4_exp", "qwen3_5_moe_text"):
        (tmp_path / "config.json").write_text(f'{{"model_type": "{model_type}"}}')
        assert detect_auto_reasoning_parser(str(tmp_path)).parser == "qwen3_5"
        assert resolve_auto_tool_parser(str(tmp_path)) == "qwen3_coder"
    assert isinstance(get_serving_extension("qwen3_5_moe_text"), Qwen38ServingExtension)
    assert isinstance(get_serving_extension("qwen4_exp"), Qwen4ServingExtension)
    assert not ReasoningParserFactory.needs_raw_special_tokens("qwen3_5")
    assert not Qwen3CoderToolParser.needs_raw_special_tokens

    # qwen4_exp dispatches by tokenizer: native Qwen4Tokenizer vs Jinja Qwen3.8-Flash-Next.
    assert _extended(
        "qwen4_exp", tokenizer=Qwen4Tokenizer(), reasoning_effort="none"
    ).chat_template_kwargs == {"enable_thinking": False, "reasoning_effort": "off"}
    flash = _extended("qwen4_exp", tokenizer=_JinjaTokenizer(), reasoning_effort="high")
    assert flash.chat_template_kwargs == {"reasoning_effort": "xhigh"}
    assert flash.injected_chat_template_kwargs == ["reasoning_effort"]
    flash_off = _extended(
        "qwen4_exp",
        tokenizer=_JinjaTokenizer(),
        chat_template_kwargs={"reasoning_effort": "max", "enable_thinking": False},
        injected_chat_template_kwargs=["reasoning_effort"],
    )
    assert flash_off.chat_template_kwargs == {"enable_thinking": False}
    assert flash_off.injected_chat_template_kwargs is None


def test_qwen35_reasoning_parser_and_templates() -> None:
    env = jinja2.Environment()
    hybrid_tpl = env.from_string(
        "{%- if enable_thinking is undefined or enable_thinking is true %}"
        "{%- if reasoning_effort|default('xhigh') not in ('xhigh','medium','low') %}"
        "{{ raise_exception('bad') }}{%- endif %}{%- endif %}"
        "{{ messages[0].content }}"
        "{%- if enable_thinking is defined and enable_thinking is false %}"
        "<think>\n\n</think>\n\n{%- else %}<think>\n{%- endif %}"
    )
    forced_tpl = env.from_string(
        "{%- if enable_thinking is defined and enable_thinking is false %}"
        "{{ raise_exception('no') }}{%- endif %}"
        "{%- if reasoning_effort|default('xhigh') not in ('xhigh','medium','low') %}"
        "{{ raise_exception('bad') }}{%- endif %}"
        "{{ messages[0].content }}<think>\n"
    )
    mm_msg = {"role": "user", "content": "<|vision_start|><|image_pad|><|vision_end|>Describe."}

    for fields, expected_thinking, text, exp_reason, exp_content in [
        (dict(reasoning_effort="high"), True, "See cat.</think>\n\nA cat.", "See cat.", "A cat."),
        (dict(chat_template_kwargs={"enable_thinking": False}), False, "A cat.", "", "A cat."),
    ]:
        rendered = hybrid_tpl.render(
            messages=[mm_msg], **(_extended("qwen4_exp", **fields).chat_template_kwargs or {})
        )
        thinking = ReasoningParserFactory.resolve_prefilled_thinking("qwen3_5", rendered)
        assert thinking is expected_thinking
        whole = ReasoningParserFactory.create_reasoning_parser(
            "qwen3_5", {"enable_thinking": thinking}
        ).parse(text)
        streamed = ReasoningParserFactory.create_reasoning_parser(
            "qwen3_5", {"enable_thinking": thinking}
        )
        parts = [streamed.parse_delta(ch) for ch in text] + [streamed.finish()]
        assert (whole.reasoning_content.strip(), whole.content.strip()) == (exp_reason, exp_content)
        assert (
            "".join(p.reasoning_content for p in parts).strip(),
            "".join(p.content for p in parts).strip(),
        ) == (exp_reason, exp_content)

    # Forced-thinking 2.4T accepts reasoning_effort="none" mapped to "low".
    rendered_24t = forced_tpl.render(
        messages=[USER_MSG],
        **(_extended("qwen3_5_moe_text", reasoning_effort="none").chat_template_kwargs or {}),
    )
    assert ReasoningParserFactory.resolve_prefilled_thinking("qwen3_5", rendered_24t) is True

    tool_call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
    res = ReasoningParserFactory.create_reasoning_parser("qwen3_5").parse("Check." + tool_call)
    assert res.reasoning_content.strip() == "Check."
    parsed = Qwen3CoderToolParser().detect_and_parse(res.content, [WEATHER_TOOL])
    assert [(c.name, json.loads(c.parameters)) for c in parsed.calls] == [
        ("get_weather", {"city": "Paris"})
    ]


def test_effort_forwarding_and_structured_output() -> None:
    assert normalize_qwen38_effort("unknown") is None
    assert normalize_reasoning_effort("high", "qwen3_5_moe_text") == "xhigh"
    assert normalize_reasoning_effort("none", "qwen3_5_moe_text") == "low"
    assert _extended().chat_template_kwargs is None

    for fields, exp_kwargs, exp_injected in [
        (dict(reasoning_effort="none"), {"reasoning_effort": "low"}, ["reasoning_effort"]),
        (dict(reasoning_effort="high"), {"reasoning_effort": "xhigh"}, ["reasoning_effort"]),
        (
            dict(reasoning_effort="high", chat_template_kwargs={"reasoning_effort": "low"}),
            {"reasoning_effort": "low"},
            None,
        ),
        (
            dict(reasoning_effort="high", chat_template_kwargs={"enable_thinking": False}),
            {"enable_thinking": False},
            None,
        ),
        (
            dict(
                chat_template_kwargs={"reasoning_effort": "max", "enable_thinking": True},
                injected_chat_template_kwargs=["enable_thinking", "reasoning_effort"],
            ),
            {"reasoning_effort": "xhigh", "enable_thinking": True},
            ["enable_thinking", "reasoning_effort"],
        ),
    ]:
        req = _extended(**fields)
        assert req.chat_template_kwargs == exp_kwargs
        assert req.injected_chat_template_kwargs == exp_injected

    resp_fmt = ResponseFormat(type="json_object")
    for on_kwargs in ({"enable_thinking": True}, {"thinking": False}):
        params = _response_format_to_guided_decoding_params(
            resp_fmt,
            structured_output_format=ReasoningParserFactory.structured_output_format("qwen3_5"),
            chat_template_kwargs=on_kwargs,
        )
        elems = json.loads(params.structural_tag)["format"]["elements"]
        assert (elems[0]["begin"], elems[0]["end"]) == ("", "</think>")
        assert (elems[1]["type"], elems[1]["json_schema"]) == ("json_schema", {"type": "object"})

    off = _response_format_to_guided_decoding_params(
        resp_fmt,
        structured_output_format=ReasoningParserFactory.structured_output_format("qwen3_5"),
        chat_template_kwargs={"enable_thinking": False},
    )
    assert off.structural_tag is None and off.json_object is True


def test_qwen3_coder_tool_parser_fixes() -> None:
    xml = (
        "<tool_call>\n<function=get_weather>\n<parameter=city >\nParis\n</parameter>\n"
        "<parameter=meta>\n123\n</parameter>\n<parameter=tags>\n456\n</parameter>\n</function>\n</tool_call>"
    )
    assert json.loads(
        Qwen3CoderToolParser().detect_and_parse(xml, [WEATHER_TOOL]).calls[0].parameters
    ) == {
        "city": "Paris",
        "meta": "123",
        "tags": "456",
    }

    text = (
        "<tool_call>bad</tool_call>Hi!"
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    streamed = Qwen3CoderToolParser()
    chunks = [
        streamed.parse_streaming_increment(text[i : i + 4], [WEATHER_TOOL])
        for i in range(0, len(text), 4)
    ] + [streamed.finish([WEATHER_TOOL])]
    assert "".join(c.normal_text for c in chunks) == "Hi!"
    items = [item for c in chunks for item in c.calls]
    assert [item.name for item in items if item.name] == ["get_weather"]
    by_index: dict[int, str] = {}
    for item in items:
        if item.parameters:
            by_index[item.tool_index] = by_index.get(item.tool_index, "") + item.parameters
    assert {idx: json.loads(args) for idx, args in by_index.items()} == {0: {"city": "Tokyo"}}
