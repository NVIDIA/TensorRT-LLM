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
"""CPU-only unit tests for the Qwen4 thinking controls and parsers.

Covers the effort and switch normalization of :mod:`tensorrt_llm.inputs.qwen4_thinking`, the
Qwen4 serving extension that derives the renderer's kwargs from the request fields, and the
``qwen4`` reasoning and tool parsers. No GPU or checkpoint required.
"""

import json
from types import SimpleNamespace

import pytest

from tensorrt_llm.inputs.qwen4_thinking import (
    normalize_qwen4_chat_template_kwargs,
    normalize_qwen4_reasoning_effort,
)
from tensorrt_llm.llmapi.reasoning_parser import (
    ReasoningParserFactory,
    detect_auto_reasoning_parser,
)
from tensorrt_llm.serve.extensions.qwen4 import Qwen4ServingExtension
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
    FunctionDefinition,
)
from tensorrt_llm.serve.serving_extensions import get_serving_extension
from tensorrt_llm.serve.tool_parser.qwen3_coder_parser import Qwen3CoderToolParser
from tensorrt_llm.serve.tool_parser.tool_parser_factory import (
    ToolParserFactory,
    resolve_auto_tool_parser,
)

# The L0 CPU stage invokes registered files with `-m cpu_only`; without this
# marker every test is deselected and pytest exits with code 5.
pytestmark = pytest.mark.cpu_only

USER_MSG = {"role": "user", "content": "What is 17 * 23?"}


class Qwen4Tokenizer:
    """Stand-in for the checkpoint's tokenizer.

    The serving extension recognises it by its class name and by the ``reasoning_effort``
    argument of its own ``apply_chat_template``; the tests never render with it.
    """

    chat_template = None

    def apply_chat_template(
        self, conversation, enable_thinking=None, reasoning_effort=None, preserve_thinking=True
    ):
        raise NotImplementedError


def _extended(**fields) -> ChatCompletionRequest:
    request = ChatCompletionRequest(model="qwen4", messages=[USER_MSG], **fields)
    resources = SimpleNamespace(
        tokenizer=Qwen4Tokenizer(), processor=None, default_chat_template=None
    )
    Qwen4ServingExtension().apply_chat_extensions_with_resources(request, resources)
    return request


_OFF = {"enable_thinking": False, "reasoning_effort": "off"}


class TestThinkingControls:
    @pytest.mark.parametrize(
        ("effort", "expected"),
        [
            ("none", "off"),
            ("off", "off"),
            ("minimal", "low"),
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("ultra", "xhigh"),
            ("max", "xhigh"),
            ("  MAX ", "xhigh"),
            ("Medium", "high"),
            (0, "off"),
            (0.0, "off"),
            (0.2, "low"),
            (0.5, "high"),
            (0.9, "xhigh"),
            (1, "xhigh"),
            (SimpleNamespace(value="minimal"), "low"),
        ],
    )
    def test_effort_maps_onto_the_renderer_levels(self, effort, expected) -> None:
        assert normalize_qwen4_reasoning_effort(effort) == expected

    @pytest.mark.parametrize("effort", ["medium-high", "", 1.5, -0.1, True, None])
    def test_effort_without_a_level_is_rejected(self, effort) -> None:
        with pytest.raises(ValueError, match="Unsupported reasoning_effort"):
            normalize_qwen4_reasoning_effort(effort)

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, {}),
            # An effort of off turns thinking off; any other effort turns it on.
            ({"reasoning_effort": "none"}, _OFF),
            ({"reasoning_effort": "medium"}, {"enable_thinking": True, "reasoning_effort": "high"}),
            ({"enable_thinking": False}, _OFF),
            ({"thinking": {"type": "enabled"}}, {"enable_thinking": True}),
            # enable_thinking outranks thinking.
            ({"thinking": True, "enable_thinking": False}, _OFF),
            # Thinking off outranks a higher effort.
            ({"enable_thinking": False, "reasoning_effort": "high"}, _OFF),
            (
                {"enable_thinking": True, "reasoning_effort": "max"},
                {"enable_thinking": True, "reasoning_effort": "xhigh"},
            ),
            ({"preserve_thinking": False}, {"preserve_thinking": False}),
        ],
    )
    def test_switch_precedence(self, kwargs, expected) -> None:
        assert normalize_qwen4_chat_template_kwargs(kwargs) == expected

    @pytest.mark.parametrize(
        ("fields", "expected"),
        [
            (
                dict(reasoning_effort="minimal"),
                {"enable_thinking": True, "reasoning_effort": "low"},
            ),
            (dict(reasoning_effort=0), _OFF),
            (dict(thinking={"type": "disabled"}), _OFF),
            (
                dict(thinking={"type": "enabled", "effort": "max"}),
                {"enable_thinking": True, "reasoning_effort": "xhigh"},
            ),
            # Client kwargs outrank the request-level fields.
            (
                dict(reasoning_effort="high", chat_template_kwargs={"reasoning_effort": "low"}),
                {"enable_thinking": True, "reasoning_effort": "low"},
            ),
            # A derived effort that contradicts the client's switch is dropped, not rejected.
            (dict(reasoning_effort="high", chat_template_kwargs={"enable_thinking": False}), _OFF),
            (
                dict(reasoning_effort="none", chat_template_kwargs={"enable_thinking": True}),
                {"enable_thinking": True},
            ),
            # The thinking object outranks the top-level effort.
            (dict(reasoning_effort="xhigh", thinking={"type": "disabled"}), _OFF),
            (
                dict(reasoning_effort="low", thinking={"type": "enabled", "effort": "max"}),
                {"enable_thinking": True, "reasoning_effort": "xhigh"},
            ),
            # A client switch outranks the thinking object.
            (
                dict(thinking={"type": "disabled"}, chat_template_kwargs={"enable_thinking": True}),
                {"enable_thinking": True},
            ),
        ],
    )
    def test_request_field_precedence(self, fields, expected) -> None:
        request = _extended(**fields)
        assert request.chat_template_kwargs == expected
        # The kwargs the serve derived, rather than the client wrote, are marked as injected.
        client = set(fields.get("chat_template_kwargs", {}))
        assert set(request.injected_chat_template_kwargs or ()) == set(expected) - client

    def test_contradictory_switches_are_rejected(self) -> None:
        # The routes answer the ValueError with a 400.
        with pytest.raises(ValueError, match="contradicts"):
            normalize_qwen4_chat_template_kwargs(
                {"enable_thinking": True, "reasoning_effort": "none"}
            )
        with pytest.raises(ValueError, match="contradicts"):
            _extended(chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "off"})

    def test_registered_for_qwen4_exp(self) -> None:
        assert isinstance(get_serving_extension("qwen4_exp"), Qwen4ServingExtension)


WEATHER_TOOL = ChatCompletionToolsParam(
    type="function",
    function=FunctionDefinition(
        name="get_weather",
        description="Weather of a city",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}},
    ),
)
# The checkpoint renderer's tool-call form (Qwen3-Coder XML).
TOOL_CALL = (
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
    "</function>\n</tool_call>"
)


class TestParsers:
    """`--reasoning_parser qwen4` / `--tool_parser qwen4`, and `auto` for the release checkpoints."""

    @pytest.mark.parametrize(
        ("model_type", "expected"), [("qwen4_moe", "qwen4"), ("qwen4_exp", None)]
    )
    def test_parsers_are_selected_automatically(self, tmp_path, model_type, expected) -> None:
        # qwen4_exp is also what Qwen3.8-Flash-Next declares; its template is Qwen3.5's.
        (tmp_path / "config.json").write_text(f'{{"model_type": "{model_type}"}}')
        assert detect_auto_reasoning_parser(str(tmp_path)).parser == expected
        assert resolve_auto_tool_parser(str(tmp_path)) == expected
        assert isinstance(ToolParserFactory.create_tool_parser("qwen4"), Qwen3CoderToolParser)

    @pytest.mark.parametrize(
        ("tail", "text", "reasoning", "content"),
        [
            (
                "<think>",
                "17*23 is 391.</think>The answer is 391.",
                "17*23 is 391.",
                "The answer is 391.",
            ),
            # Adaptive: the model closes the block at once when it does not think.
            ("<think>", "</think>The answer is 391.", "", "The answer is 391."),
            # Thinking off: the renderer closed the block in the prompt.
            ("<think></think>", "The answer is 391.", "", "The answer is 391."),
        ],
    )
    def test_reasoning_split_streaming_and_whole(self, tail, text, reasoning, content) -> None:
        # The server reads the mode off the rendered prompt and hands it to the parser.
        prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n" + tail
        assert ReasoningParserFactory.resolves_thinking_from_prompt("qwen4")
        thinking = ReasoningParserFactory.resolve_prefilled_thinking("qwen4", prompt)
        assert thinking is (tail == "<think>")
        kwargs = {"enable_thinking": thinking}
        whole = ReasoningParserFactory.create_reasoning_parser("qwen4", kwargs).parse(text)
        streamed = ReasoningParserFactory.create_reasoning_parser("qwen4", kwargs)
        parts = [streamed.parse_delta(ch) for ch in text] + [streamed.finish()]
        assert (whole.reasoning_content.strip(), whole.content.strip()) == (reasoning, content)
        assert "".join(p.reasoning_content for p in parts).strip() == reasoning
        assert "".join(p.content for p in parts).strip() == content

    def test_a_tool_call_ends_the_reasoning_and_parses(self) -> None:
        result = ReasoningParserFactory.create_reasoning_parser("qwen4").parse(
            "Look it up." + TOOL_CALL
        )
        assert result.reasoning_content.strip() == "Look it up."
        parsed = ToolParserFactory.create_tool_parser("qwen4").detect_and_parse(
            result.content, [WEATHER_TOOL]
        )
        assert [(c.name, json.loads(c.parameters)) for c in parsed.calls] == [
            ("get_weather", {"city": "Paris"})
        ]
