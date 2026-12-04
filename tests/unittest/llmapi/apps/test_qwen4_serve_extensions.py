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
"""CPU-only unit tests for the Qwen4 thinking controls.

Covers the effort and kwarg normalization of
:mod:`tensorrt_llm.inputs.qwen4_thinking`, the Qwen4 serving extension's
derivation from the top-level ``reasoning_effort`` and the ``thinking`` object,
its precedence, the native-renderer call site, the Anthropic and Responses
inputs, the request schema and the Harmony mapping of the widened effort scale.
A stand-in tokenizer reproduces the checkpoint renderer's contract: its
``THINKING_MAPPING``, and the rejection of unknown kwargs and of settings that
contradict each other. No GPU or checkpoint required.
"""

import itertools
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tensorrt_llm.inputs.qwen4_thinking import (
    is_qwen4_tokenizer,
    normalize_qwen4_chat_template_kwargs,
    normalize_qwen4_reasoning_effort,
)
from tensorrt_llm.inputs.utils import apply_chat_template
from tensorrt_llm.llmapi.reasoning_parser import (
    ReasoningParserFactory,
    detect_auto_reasoning_parser,
)
from tensorrt_llm.serve.anthropic_adapter import convert_anthropic_request
from tensorrt_llm.serve.anthropic_protocol import AnthropicMessagesRequest
from tensorrt_llm.serve.extensions.qwen4 import Qwen4ServingExtension, renders_with_qwen4_tokenizer
from tensorrt_llm.serve.harmony_adapter import maybe_transform_reasoning_effort
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
    FunctionDefinition,
    ResponsesRequest,
)
from tensorrt_llm.serve.responses_utils import reasoning_chat_template_kwargs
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

# The checkpoint renderer's table (encoding_qwen4.py, Qwen4ChatEncoder), restated:
# (enable_thinking, reasoning_effort) -> effective effort; None means it raises.
_THINKING_MAPPING = {
    (None, None): "high",
    (None, "off"): "off",
    (None, "low"): "low",
    (None, "high"): "high",
    (None, "xhigh"): "xhigh",
    (False, None): "off",
    (False, "off"): "off",
    (False, "low"): None,
    (False, "high"): None,
    (False, "xhigh"): None,
    (True, None): "high",
    (True, "off"): None,
    (True, "low"): "low",
    (True, "high"): "high",
    (True, "xhigh"): "xhigh",
}


class Qwen4Tokenizer:
    """Stand-in for the checkpoint's tokenizer: its renderer's argument contract."""

    chat_template = None

    def apply_chat_template(
        self,
        conversation,
        tools=None,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=None,
        reasoning_effort=None,
        preserve_thinking=True,
        **kwargs,
    ):
        if kwargs:
            raise TypeError(
                f"unsupported apply_chat_template arguments: {', '.join(sorted(kwargs))}"
            )
        if reasoning_effort not in (None, "off", "low", "high", "xhigh"):
            raise ValueError(f"unsupported reasoning_effort value: {reasoning_effort!r}")
        effective = _THINKING_MAPPING[(enable_thinking, reasoning_effort)]
        if effective is None:
            raise ValueError(f"conflict thinking settings: {enable_thinking=} {reasoning_effort=}")
        opener = "<think></think>" if effective == "off" else "<think>"
        return f"effort={effective}|<|im_start|>assistant\n{opener}"


class JinjaTokenizer(Qwen4Tokenizer):
    """A tokenizer of the same model type that declares a Jinja template."""

    chat_template = "{{ messages }}"


def _res(tokenizer=None, default_chat_template=None):
    return SimpleNamespace(
        tokenizer=Qwen4Tokenizer() if tokenizer is None else tokenizer,
        processor=None,
        default_chat_template=default_chat_template,
    )


def _extended(**fields) -> ChatCompletionRequest:
    request = ChatCompletionRequest(model="qwen4", messages=[USER_MSG], **fields)
    Qwen4ServingExtension().apply_chat_extensions_with_resources(request, _res())
    return request


def _render(chat_template_kwargs) -> str:
    return apply_chat_template(
        model_type="qwen4_exp",
        tokenizer=Qwen4Tokenizer(),
        processor=None,
        conversation=[USER_MSG],
        add_generation_prompt=True,
        mm_placeholder_counts=[{}],
        chat_template_kwargs=chat_template_kwargs,
    )


class TestEffortNormalization:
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
    def test_maps_onto_the_renderer_levels(self, effort, expected) -> None:
        assert normalize_qwen4_reasoning_effort(effort) == expected

    @pytest.mark.parametrize("effort", ["medium-high", "", 1.5, -0.1, True, None])
    def test_rejects_what_has_no_level(self, effort) -> None:
        with pytest.raises(ValueError, match="Unsupported reasoning_effort"):
            normalize_qwen4_reasoning_effort(effort)


class TestKwargNormalization:
    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, {}),
            ({"reasoning_effort": "none"}, {"enable_thinking": False, "reasoning_effort": "off"}),
            ({"reasoning_effort": "medium"}, {"enable_thinking": True, "reasoning_effort": "high"}),
            ({"enable_thinking": False}, {"enable_thinking": False, "reasoning_effort": "off"}),
            ({"enable_thinking": True}, {"enable_thinking": True}),
            ({"thinking": False}, {"enable_thinking": False, "reasoning_effort": "off"}),
            ({"thinking": {"type": "enabled"}}, {"enable_thinking": True}),
            (
                {"thinking": True, "enable_thinking": False},
                {"enable_thinking": False, "reasoning_effort": "off"},
            ),
            (
                {"enable_thinking": True, "reasoning_effort": "max"},
                {"enable_thinking": True, "reasoning_effort": "xhigh"},
            ),
            ({"preserve_thinking": False}, {"preserve_thinking": False}),
            (
                {"foo": 1, "reasoning_effort": "low"},
                {"enable_thinking": True, "reasoning_effort": "low"},
            ),
        ],
    )
    def test_normalizes(self, kwargs, expected) -> None:
        assert normalize_qwen4_chat_template_kwargs(kwargs) == expected

    def test_thinking_off_wins_over_a_higher_effort(self) -> None:
        assert normalize_qwen4_chat_template_kwargs(
            {"enable_thinking": False, "reasoning_effort": "high"}
        ) == {"enable_thinking": False, "reasoning_effort": "off"}

    def test_enabled_thinking_with_effort_off_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="contradicts"):
            normalize_qwen4_chat_template_kwargs(
                {"enable_thinking": True, "reasoning_effort": "none"}
            )

    @pytest.mark.parametrize(
        "kwargs",
        [{"enable_thinking": "yes"}, {"thinking": {"type": "auto"}}, {"preserve_thinking": "no"}],
    )
    def test_rejects_malformed_switches(self, kwargs) -> None:
        with pytest.raises(ValueError):
            normalize_qwen4_chat_template_kwargs(kwargs)

    def test_every_accepted_combination_renders(self) -> None:
        # Whatever the client combines, a normalized result never trips the
        # renderer's conflict check or its unknown-argument check.
        switches = [None, True, False, {"type": "disabled"}]
        efforts = [
            None,
            *sorted({"none", "off", "minimal", "low", "medium", "high", "xhigh", "ultra", "max"}),
            0,
            0.4,
            1,
        ]
        renderer = Qwen4Tokenizer()
        for switch, effort, key in itertools.product(
            switches, efforts, ["enable_thinking", "thinking"]
        ):
            if key == "enable_thinking" and isinstance(switch, dict):
                continue
            kwargs = {"extra": 1}
            if switch is not None:
                kwargs[key] = switch
            if effort is not None:
                kwargs["reasoning_effort"] = effort
            try:
                normalized = normalize_qwen4_chat_template_kwargs(kwargs)
            except ValueError as error:
                assert "contradicts" in str(error)
                continue
            renderer.apply_chat_template([USER_MSG], **normalized)


class TestServingExtension:
    def test_registered_for_qwen4_exp(self) -> None:
        assert isinstance(get_serving_extension("qwen4_exp"), Qwen4ServingExtension)

    @pytest.mark.parametrize(
        ("effort", "expected"),
        [
            ("none", {"enable_thinking": False, "reasoning_effort": "off"}),
            ("off", {"enable_thinking": False, "reasoning_effort": "off"}),
            ("minimal", {"enable_thinking": True, "reasoning_effort": "low"}),
            ("medium", {"enable_thinking": True, "reasoning_effort": "high"}),
            ("max", {"enable_thinking": True, "reasoning_effort": "xhigh"}),
            ("ultra", {"enable_thinking": True, "reasoning_effort": "xhigh"}),
            (0, {"enable_thinking": False, "reasoning_effort": "off"}),
            (0.9, {"enable_thinking": True, "reasoning_effort": "xhigh"}),
        ],
    )
    def test_top_level_effort(self, effort, expected) -> None:
        request = _extended(reasoning_effort=effort)
        assert request.chat_template_kwargs == expected
        assert set(request.injected_chat_template_kwargs) == set(expected)

    def test_schema_default_effort_is_not_a_request(self) -> None:
        # The field defaults to harmony's LOW; only an effort the client sent counts.
        assert _extended().chat_template_kwargs == {}

    @pytest.mark.parametrize(
        ("thinking", "expected"),
        [
            ({"type": "disabled"}, {"enable_thinking": False, "reasoning_effort": "off"}),
            ({"type": "enabled"}, {"enable_thinking": True}),
            (
                {"type": "enabled", "effort": "max"},
                {"enable_thinking": True, "reasoning_effort": "xhigh"},
            ),
            (
                {"type": "enabled", "effort": "low"},
                {"enable_thinking": True, "reasoning_effort": "low"},
            ),
        ],
    )
    def test_thinking_object(self, thinking, expected) -> None:
        assert _extended(thinking=thinking).chat_template_kwargs == expected

    @pytest.mark.parametrize(
        ("fields", "expected"),
        [
            # Client kwargs win over the request-level fields.
            (
                dict(reasoning_effort="high", chat_template_kwargs={"reasoning_effort": "low"}),
                {"enable_thinking": True, "reasoning_effort": "low"},
            ),
            # A derived effort that contradicts the client's switch is dropped, not rejected.
            (
                dict(reasoning_effort="high", chat_template_kwargs={"enable_thinking": False}),
                {"enable_thinking": False, "reasoning_effort": "off"},
            ),
            (
                dict(reasoning_effort="none", chat_template_kwargs={"enable_thinking": True}),
                {"enable_thinking": True},
            ),
            # The thinking object outranks the top-level effort.
            (
                dict(reasoning_effort="xhigh", thinking={"type": "disabled"}),
                {"enable_thinking": False, "reasoning_effort": "off"},
            ),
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
    def test_precedence(self, fields, expected) -> None:
        assert _extended(**fields).chat_template_kwargs == expected

    def test_client_contradiction_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="contradicts"):
            _extended(chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "off"})

    def test_unknown_client_kwargs_are_dropped(self) -> None:
        request = _extended(chat_template_kwargs={"reasoning_effort": "medium", "foo": 1})
        assert request.chat_template_kwargs == {"enable_thinking": True, "reasoning_effort": "high"}

    def test_jinja_checkpoints_of_the_model_type_are_left_alone(self) -> None:
        # Qwen3.8-Flash-Next is qwen4_exp too, but renders with a Jinja template
        # whose levels differ (xhigh, medium, low).
        request = ChatCompletionRequest(model="q", messages=[USER_MSG], reasoning_effort="medium")
        Qwen4ServingExtension().apply_chat_extensions_with_resources(
            request, _res(JinjaTokenizer())
        )
        assert request.chat_template_kwargs is None
        assert not renders_with_qwen4_tokenizer(_res(), chat_template="{{ messages }}")
        assert not renders_with_qwen4_tokenizer(_res(SimpleNamespace(chat_template=None)))

    def test_wrapped_tokenizer_is_recognised(self) -> None:
        wrapped = SimpleNamespace(tokenizer=Qwen4Tokenizer())
        assert is_qwen4_tokenizer(wrapped)
        assert renders_with_qwen4_tokenizer(_res(wrapped))

    @pytest.mark.parametrize(
        ("kwargs", "effective"),
        [
            ({"enable_thinking": False}, "off"),
            ({"enable_thinking": True, "reasoning_effort": "xhigh"}, "xhigh"),
        ],
    )
    def test_reasoning_parser_follows_the_switch(self, kwargs, effective) -> None:
        parser = ReasoningParserFactory.create_reasoning_parser("qwen4", kwargs)
        result = parser.parse(
            "The answer is 391." if effective == "off" else "17*23</think>The answer is 391."
        )
        assert result.content.strip() == "The answer is 391."
        assert result.reasoning_content.strip() == ("" if effective == "off" else "17*23")


class TestNativeRenderer:
    @pytest.mark.parametrize(
        ("kwargs", "effective"),
        [
            ({"reasoning_effort": "medium", "foo": 1}, "high"),
            ({"reasoning_effort": "none"}, "off"),
            ({"thinking": False}, "off"),
            ({"enable_thinking": False, "reasoning_effort": "xhigh"}, "off"),
            ({"reasoning_effort": 0.1}, "low"),
            (None, "high"),
        ],
    )
    def test_render_site_normalizes(self, kwargs, effective) -> None:
        assert _render(kwargs).startswith(f"effort={effective}|")

    def test_responses_reasoning_reaches_the_renderer(self) -> None:
        # /v1/responses injects `thinking` with the effort; the renderer has no
        # `thinking` argument, so the render site translates it.
        request = ResponsesRequest(model="q", input="hi", reasoning={"effort": "minimal"})
        kwargs = reasoning_chat_template_kwargs(request)
        assert _render(kwargs).startswith("effort=low|")

    @pytest.mark.parametrize(
        ("fields", "expected"),
        [
            (
                dict(output_config={"effort": "max"}),
                {"enable_thinking": True, "reasoning_effort": "xhigh"},
            ),
            (
                dict(thinking={"type": "disabled"}),
                {"enable_thinking": False, "reasoning_effort": "off"},
            ),
        ],
    )
    def test_anthropic_controls(self, fields, expected) -> None:
        anthropic = AnthropicMessagesRequest(
            model="q", max_tokens=64, messages=[{"role": "user", "content": "hi"}], **fields
        )
        chat = convert_anthropic_request(anthropic)
        Qwen4ServingExtension().apply_chat_extensions_with_resources(chat, _res())
        assert chat.chat_template_kwargs == expected


class TestSchemaAndHarmony:
    @pytest.mark.parametrize("effort", ["off", "ultra", 0, 0.5, 1, "none", "minimal", "xhigh"])
    def test_schema_accepts_the_widened_scale(self, effort) -> None:
        ChatCompletionRequest(model="q", messages=[USER_MSG], reasoning_effort=effort)

    @pytest.mark.parametrize("effort", [1.5, -1, True, "bogus"])
    def test_schema_rejects_other_values(self, effort) -> None:
        with pytest.raises(ValidationError):
            ChatCompletionRequest(model="q", messages=[USER_MSG], reasoning_effort=effort)

    @pytest.mark.parametrize(
        ("effort", "expected"),
        [("off", None), ("ultra", "high"), (0, None), (0.2, "low"), (0.5, "medium"), (1, "high")],
    )
    def test_harmony_maps_the_widened_scale(self, effort, expected) -> None:
        mapped = maybe_transform_reasoning_effort(effort)
        assert (None if mapped is None else mapped.value.lower()) == expected


WEATHER_TOOL = ChatCompletionToolsParam(
    type="function",
    function=FunctionDefinition(
        name="get_weather",
        description="Weather of a city",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}},
    ),
)
# The checkpoint renderer's tool-call form (encoding_qwen4.py, Qwen3-Coder XML).
TOOL_CALL = (
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
    "</function>\n</tool_call>"
)


class TestParsers:
    """`--reasoning_parser qwen4` / `--tool_parser qwen4`, and `auto` for the release checkpoints."""

    @pytest.mark.parametrize(
        ("model_type", "expected"), [("qwen4_moe", "qwen4"), ("qwen4_exp", None)]
    )
    def test_auto_detection(self, tmp_path, model_type, expected) -> None:
        # qwen4_exp is also what Qwen3.8-Flash-Next declares; its template is Qwen3.5's.
        (tmp_path / "config.json").write_text(f'{{"model_type": "{model_type}"}}')
        assert detect_auto_reasoning_parser(str(tmp_path)).parser == expected
        assert resolve_auto_tool_parser(str(tmp_path)) == expected

    def test_the_tool_parser_is_qwen3_coders(self) -> None:
        assert isinstance(ToolParserFactory.create_tool_parser("qwen4"), Qwen3CoderToolParser)

    @pytest.mark.parametrize(("tail", "thinking"), [("<think>", True), ("<think></think>", False)])
    def test_mode_is_read_off_the_prompt(self, tail, thinking) -> None:
        prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n" + tail
        assert ReasoningParserFactory.resolves_thinking_from_prompt("qwen4")
        assert ReasoningParserFactory.resolve_prefilled_thinking("qwen4", prompt) is thinking

    @pytest.mark.parametrize(
        ("text", "reasoning", "content"),
        [
            ("17*23 is 391.</think>The answer is 391.", "17*23 is 391.", "The answer is 391."),
            # Adaptive: the model closes the block at once when it does not think.
            ("</think>The answer is 391.", "", "The answer is 391."),
        ],
    )
    def test_reasoning_split_streaming_and_whole(self, text, reasoning, content) -> None:
        whole = ReasoningParserFactory.create_reasoning_parser("qwen4").parse(text)
        streamed = ReasoningParserFactory.create_reasoning_parser("qwen4")
        parts = [streamed.parse_delta(ch) for ch in text] + [streamed.finish()]
        assert (whole.reasoning_content.strip(), whole.content.strip()) == (reasoning, content)
        assert "".join(p.reasoning_content for p in parts).strip() == reasoning
        assert "".join(p.content for p in parts).strip() == content

    def test_a_tool_call_ends_the_block_and_parses(self) -> None:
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
