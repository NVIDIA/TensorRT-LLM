# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import itertools
import json
import os
import random
import time
from collections.abc import Iterable
from pathlib import Path

import jinja2
import pytest

from tensorrt_llm.llmapi.reasoning_parser import (
    MODEL_TYPE_TO_REASONING_PARSER, AutoReasoningParserResult,
    DeepSeekV41ReasoningParser, MuseSparkReasoningParser,
    NemotronV3ReasoningParser, ReasoningParserFactory,
    detect_auto_reasoning_parser, resolve_auto_reasoning_parser)

pytestmark = pytest.mark.cpu_only

R1_START, R1_END = "<think>", "</think>"


@pytest.mark.parametrize(("text", "content", "reasoning_context"), [
    ("a b", "", "a b"),
    (f"{R1_END} a b", " a b", ""),
    (f"a {R1_END} b", " b", "a "),
    (f"a b {R1_END}", "", "a b "),
    (f"{R1_START} a {R1_END} b", " b", f"{R1_START} a "),
])
def test_deepseek_r1_reasoning_parser(text: str, content: str,
                                      reasoning_context: str):
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "deepseek-r1")
    result = reasoning_parser.parse(text)
    assert result.content == content
    assert result.reasoning_content == reasoning_context


@pytest.mark.parametrize(("delta_texts", "content", "reasoning_context"), [
    (["a", "b"], ["", ""], ["a", "b"]),
    ([R1_END, "a", "b"], ["", "a", "b"], ["", "", ""]),
    (["a", R1_END, "b"], ["", "", "b"], ["a", "", ""]),
    (["a", "b", R1_END], ["", "", ""], ["a", "b", ""]),
    (["a", f"l{R1_END}", "b"], ["", "", "b"], ["a", "l", ""]),
    (["a", f"l{R1_END}r", "b"], ["", "r", "b"], ["a", "l", ""]),
    (["a", f"{R1_END}r", "b"], ["", "r", "b"], ["a", "", ""]),
])
def test_deepseek_r1_reasoning_parser_stream(delta_texts: list, content: list,
                                             reasoning_context: list):
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "deepseek-r1")
    for i, delta_text in enumerate(delta_texts):
        result = reasoning_parser.parse_delta(delta_text)
        assert result.content == content[i]
        assert result.reasoning_content == reasoning_context[i]


@pytest.mark.parametrize(
    ("parser_key", "text"),
    [
        # `finish()` flushes as reasoning: the stream starts inside the
        # reasoning block, so the withheld `<` is reasoning output.
        ("deepseek-r1", "a <"),
        # `finish()` flushes as content: no reasoning block was entered.
        ("qwen3", "a<"),
        # `finish()` discards: the buffer holds exactly a delimiter. Passes on
        # `main` too - it guards against a fix that leaks the tag instead.
        ("deepseek-r1", f"a{R1_END}"),
    ])
def test_deepseek_r1_reasoning_parser_stream_matches_non_stream(
        parser_key: str, text: str) -> None:
    """Streaming char-by-char then finishing must match a non-streaming parse.

    One `(parser_key, text)` pair per branch of `finish()`. This is the
    contract the missing flush violated, so it subsumes example-based tests
    of the individual branches.
    """
    expected = ReasoningParserFactory.create_reasoning_parser(parser_key).parse(
        text)
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        parser_key)
    content, reasoning_context = "", ""
    for char in text:
        result = reasoning_parser.parse_delta(char)
        content += result.content
        reasoning_context += result.reasoning_content
    result = reasoning_parser.finish()
    content += result.content
    reasoning_context += result.reasoning_content
    assert content == expected.content
    assert reasoning_context == expected.reasoning_content


def test_deepseek_r1_reasoning_parser_finish_flushes_partial_tag() -> None:
    """A partial tag arriving alongside text must still be flushed.

    Such a delta fills `_buffer` through the `rfind` branch of `parse_delta`,
    which one-character-at-a-time streaming never reaches - and it is the
    shape a real stream delivers.
    """
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "deepseek-r1")
    assert reasoning_parser.parse_delta("a </thin").reasoning_content == "a "
    assert reasoning_parser.finish().reasoning_content == "</thin"


@pytest.mark.parametrize(("chat_template_kwargs", "flushed"), [
    ({
        "thinking": True
    }, "<"),
    ({
        "thinking": False
    }, ""),
])
def test_deepseek_v4_reasoning_parser_finish_delegates(
        chat_template_kwargs: dict[str, bool], flushed: str) -> None:
    """`finish()` must reach whichever parser the thinking flag selected.

    `DeepSeekV4ReasoningParser` delegates to two different targets:
    `DeepSeekR1Parser`, which now flushes, and `IdentityReasoningParser`,
    which withholds nothing to flush.
    """
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "deepseek_v4", chat_template_kwargs)
    reasoning_parser.parse_delta("a <")
    result = reasoning_parser.finish()
    assert result.reasoning_content == flushed
    assert result.content == ""


@pytest.mark.parametrize("chat_template_kwargs", [{
    "thinking": True
}, {
    "enable_thinking": True
}])
def test_deepseek_v4_reasoning_parser_extracts_when_thinking(
        chat_template_kwargs: dict):
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "deepseek_v4", chat_template_kwargs)

    result = reasoning_parser.parse(f"hidden{R1_END}visible")

    assert result.content == "visible"
    assert result.reasoning_content == "hidden"


def test_deepseek_v4_reasoning_parser_streams_when_thinking():
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "deepseek_v4", {"enable_thinking": True})

    deltas = ["hid", f"den{R1_END}visible", " tail"]
    results = [reasoning_parser.parse_delta(delta) for delta in deltas]

    assert [result.content for result in results] == ["", "visible", " tail"]
    assert [result.reasoning_content
            for result in results] == ["hid", "den", ""]


def test_deepseek_v41_reasoning_parser_adapter():
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "deepseek_v41", {"thinking": True})

    assert isinstance(reasoning_parser, DeepSeekV41ReasoningParser)

    result = reasoning_parser.parse(f"hidden{R1_END}visible")

    assert result.content == "visible"
    assert result.reasoning_content == "hidden"


TOOL_START = "<|tool_calls_section_begin|>"


@pytest.mark.parametrize(
    ("text", "content", "reasoning_context"),
    [
        # Standard <think>...</think> patterns.
        ("a<think>b</think>c", "c", "b"),
        ("<think>a</think>b", "b", "a"),
        ("<think>a", "", "a"),
        ("a", "a", ""),
        ("<think>", "", ""),
        # Interleaved thinking: tool call section implicitly ends reasoning.
        (f"<think>reasoning{TOOL_START}tool_call_data",
         f"{TOOL_START}tool_call_data", "reasoning"),
        # </think> before tool call section: standard end wins.
        (f"<think>reasoning</think>text{TOOL_START}tool_call_data",
         f"text{TOOL_START}tool_call_data", "reasoning"),
        # No <think> tag at all – just content.
        (f"content{TOOL_START}tool_call_data",
         f"content{TOOL_START}tool_call_data", ""),
    ])
def test_kimi_k2_reasoning_parser(text: str, content: str,
                                  reasoning_context: str):
    """Test kimi_k2 reasoning parser (non-streaming).

    Kimi-K2-Thinking generates <think>...</think> tags and may implicitly
    end reasoning via <|tool_calls_section_begin|>.
    """
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser("kimi_k2")
    result = reasoning_parser.parse(text)
    assert result.content == content
    assert result.reasoning_content == reasoning_context


@pytest.mark.parametrize("chat_template_kwargs", [None, {"thinking": True}])
@pytest.mark.parametrize(
    "text",
    [
        # The token limit stopped the output inside the reasoning block.
        "The user wants the weather. I should call get_weather and",
        f"{R1_START}reasoning that never closes",
        # Complete outputs, as controls.
        f"reasoning{R1_END}answer",
        f"reasoning{TOOL_START}tool_call_data",
    ])
def test_kimi_k25_parse_matches_streaming(text: str,
                                          chat_template_kwargs) -> None:
    """Kimi-K2.5 in thinking mode: parse() splits the output as streaming does.

    The template prefills `<think>`, so an output without an end marker is
    reasoning cut off by the token limit and belongs in `reasoning_content`.
    """
    whole = ReasoningParserFactory.create_reasoning_parser(
        "kimi_k25", chat_template_kwargs).parse(text)

    streaming = ReasoningParserFactory.create_reasoning_parser(
        "kimi_k25", chat_template_kwargs)
    results = [
        streaming.parse_delta(text[i:i + 3]) for i in range(0, len(text), 3)
    ]
    results.append(streaming.finish())

    assert whole.content == "".join(r.content for r in results)
    assert whole.reasoning_content == "".join(r.reasoning_content
                                              for r in results)


def test_kimi_k25_truncated_reasoning_is_reasoning() -> None:
    """Reasoning cut off by the token limit is not returned as content."""
    text = "The user wants the weather. I should call get_weather and"

    result = ReasoningParserFactory.create_reasoning_parser(
        "kimi_k25", {
            "thinking": True
        }).parse(text)

    assert result.content == ""
    assert result.reasoning_content == text


def test_kimi_k25_instant_mode_output_is_content() -> None:
    """With thinking=False the template closes the block, so all is content."""
    text = "It is sunny in Paris."

    result = ReasoningParserFactory.create_reasoning_parser(
        "kimi_k25", {
            "thinking": False
        }).parse(text)

    assert result.content == text
    assert result.reasoning_content == ""


@pytest.mark.parametrize(
    ("delta_texts", "content", "reasoning_context"),
    [
        # Standard streaming cases (same as qwen3).
        (["<think>a", "l</think>r", "b"], ["", "r", "b"], ["a", "l", ""]),
        (["<th", "ink>a</think>b"], ["", "b"], ["", "a"]),
        (["<think>a</th", "ink>b"], ["", "b"], ["a", ""]),
        (["<think>", "a</think>b"], ["", "b"], ["", "a"]),
        (["<think>a</think>", "b"], ["", "b"], ["a", ""]),
        # Interleaved thinking: tool call section implicitly ends reasoning.
        # When the tool token arrives as a full token, the parser buffers it
        # (prefix check) and emits it combined with the next delta.
        (
            ["<think>", "reasoning", TOOL_START, "tool_data"],
            ["", "", "", TOOL_START + "tool_data"],
            ["", "reasoning", "", ""],
        ),
        # Tool section arrives combined with preceding reasoning text.
        (
            ["<think>", "reasoning" + TOOL_START + "tool_data"],
            ["", TOOL_START + "tool_data"],
            ["", "reasoning"],
        ),
        # Partial start-tag at end of delta should be buffered (not leaked).
        (
            ["content<th", "ink>reason</think>after"],
            ["content", "after"],
            ["", "reason"],
        ),
        # Partial tool section tag at end of content after </think>.
        (
            ["<think>reason</think>content<|tool", "_calls_section_begin|>td"],
            ["content", TOOL_START + "td"],
            ["reason", ""],
        ),
    ])
def test_kimi_k2_reasoning_parser_stream(delta_texts: list, content: list,
                                         reasoning_context: list):
    """Test kimi_k2 reasoning parser streaming."""
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser("kimi_k2")
    for i, delta_text in enumerate(delta_texts):
        result = reasoning_parser.parse_delta(delta_text)
        assert result.content == content[i], \
            f"Step {i}: delta={delta_text!r}, expected content={content[i]!r}, got {result.content!r}"
        assert result.reasoning_content == reasoning_context[i], \
            f"Step {i}: delta={delta_text!r}, expected reasoning={reasoning_context[i]!r}, got {result.reasoning_content!r}"


@pytest.mark.parametrize(
    ("parser_name", "delta_texts", "content", "reasoning_context"),
    [
        # Interleaved thinking with reasoning_at_start=True (deepseek-r1, minimax_m2):
        # Model output starts directly with reasoning (no <think> tag).
        # Simulates: reason1</think>text1<think>reason2</think>text2
        (
            "minimax_m2",
            ["reason1", R1_END, "text1", R1_START, "reason2", R1_END, "text2"],
            ["", "", "text1", "", "", "", "text2"],
            ["reason1", "", "", "", "reason2", "", ""],
        ),
        (
            "deepseek-r1",
            ["reason1", R1_END, "text1", R1_START, "reason2", R1_END, "text2"],
            ["", "", "text1", "", "", "", "text2"],
            ["reason1", "", "", "", "reason2", "", ""],
        ),
        # Interleaved thinking with reasoning_at_start=False (qwen3, kimi_k2):
        # Model output contains <think>...</think> tags.
        # Simulates: <think>reason1</think>content1<think>reason2</think>content2
        (
            "qwen3",
            [
                R1_START, "reason1", R1_END, "content1", R1_START, "reason2",
                R1_END, "content2"
            ],
            ["", "", "", "content1", "", "", "", "content2"],
            ["", "reason1", "", "", "", "reason2", "", ""],
        ),
        (
            "kimi_k2",
            [
                R1_START, "reason1", R1_END, "content1", R1_START, "reason2",
                R1_END, "content2"
            ],
            ["", "", "", "content1", "", "", "", "content2"],
            ["", "reason1", "", "", "", "reason2", "", ""],
        ),
        # Kimi-K2 interleaved thinking: reasoning interrupted by tool calls.
        # Simulates: <think>reasoning<|tool_calls_section_begin|>tool_data
        # Note: when TOOL_START arrives as a full token, the parser buffers it
        # (prefix check) and emits it combined with the next delta.
        (
            "kimi_k2",
            [R1_START, "reasoning", TOOL_START, "tool_data"],
            ["", "", "", TOOL_START + "tool_data"],
            ["", "reasoning", "", ""],
        ),
    ],
)
def test_interleaved_thinking_stream(parser_name: str, delta_texts: list,
                                     content: list, reasoning_context: list):
    """Test that streaming parsers correctly handle interleaved thinking.

    Interleaved thinking allows models to reason between tool calls,
    producing multiple <think>...</think> blocks within a single generation.
    The streaming parser must correctly transition between reasoning and
    content modes across multiple think blocks.

    For kimi_k2, reasoning may also be implicitly ended by the tool call
    section token <|tool_calls_section_begin|> without an explicit </think>.
    """
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        parser_name)
    for i, delta_text in enumerate(delta_texts):
        result = reasoning_parser.parse_delta(delta_text)
        assert result.content == content[i], \
            f"Step {i}: delta={delta_text!r}, expected content={content[i]!r}, got {result.content!r}"
        assert result.reasoning_content == reasoning_context[i], \
            f"Step {i}: delta={delta_text!r}, expected reasoning={reasoning_context[i]!r}, got {result.reasoning_content!r}"


@pytest.mark.parametrize(("text", "content", "reasoning_context"), [
    ("a<think>b</think>c", "c", "b"),
    ("<think>a</think>b", "b", "a"),
    ("<think>a", "", "a"),
    ("a", "a", ""),
    ("<think>", "", ""),
])
def test_qwen3_reasoning_parser(text: str, content: str,
                                reasoning_context: str):
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser("qwen3")
    result = reasoning_parser.parse(text)
    assert result.content == content
    assert result.reasoning_content == reasoning_context


@pytest.mark.parametrize(("delta_texts", "content", "reasoning_context"), [
    (["<think>a", "l</think>r", "b"], ["", "r", "b"], ["a", "l", ""]),
    (["<th", "ink>a</think>b"], ["", "b"], ["", "a"]),
    (["<think>a</th", "ink>b"], ["", "b"], ["a", ""]),
    (["<think>", "a</think>b"], ["", "b"], ["", "a"]),
    (["<think>a</think>", "b"], ["", "b"], ["a", ""]),
    (["<think>a</th", "ank></th", "ink>b"], ["", "", "b"
                                             ], ["a", "</thank>", ""]),
])
def test_qwen3_reasoning_parser_stream(delta_texts: list, content: list,
                                       reasoning_context: list):
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser("qwen3")
    for i, delta_text in enumerate(delta_texts):
        result = reasoning_parser.parse_delta(delta_text)
        assert result.content == content[i]
        assert result.reasoning_content == reasoning_context[i]


@pytest.mark.parametrize(("text", "content", "reasoning_context"), [
    (f"hidden{R1_END}visible", "visible", "hidden"),
    (f"{R1_END}visible", "visible", ""),
    (R1_END, "", ""),
    ("unterminated", "", "unterminated"),
])
def test_poolside_v1_reasoning_parser_when_thinking(
        text: str, content: str, reasoning_context: str) -> None:
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "poolside_v1", {"enable_thinking": True})
    result = reasoning_parser.parse(text)
    assert result.content == content
    assert result.reasoning_content == reasoning_context


@pytest.mark.parametrize("chat_template_kwargs", [
    {
        "enable_thinking": False
    },
    {
        "thinking": False
    },
])
def test_poolside_v1_reasoning_parser_when_not_thinking(
        chat_template_kwargs: dict[str, bool]) -> None:
    """Output is all visible content when thinking is off.

    The template emits `</think>` into the prompt in that mode, so the model
    output carries no markers at all.
    """
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "poolside_v1", chat_template_kwargs)
    result = reasoning_parser.parse("visible")
    assert result.content == "visible"
    assert result.reasoning_content == ""


@pytest.mark.parametrize(("delta_texts", "content", "reasoning_context"), [
    (["a", f"l{R1_END}r", "b"], ["", "r", "b"], ["a", "l", ""]),
    (["a</th", "ink>b"], ["", "b"], ["a", ""]),
    (["", f"a{R1_END}b"], ["", "b"], ["", "a"]),
    ([f"a{R1_END}", "b"], ["", "b"], ["a", ""]),
    (["a</th", "ank></th", "ink>b"], ["", "", "b"], ["a", "</thank>", ""]),
])
def test_poolside_v1_reasoning_parser_stream(
        delta_texts: list[str], content: list[str],
        reasoning_context: list[str]) -> None:
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "poolside_v1", {"enable_thinking": True})
    for i, delta_text in enumerate(delta_texts):
        result = reasoning_parser.parse_delta(delta_text)
        assert result.content == content[i]
        assert result.reasoning_content == reasoning_context[i]


def test_laguna_alias_of_poolside_v1() -> None:
    """`laguna` is kept as an alias so existing deployments keep working."""
    laguna = ReasoningParserFactory.create_reasoning_parser("laguna")
    poolside = ReasoningParserFactory.create_reasoning_parser("poolside_v1")
    assert type(laguna) is type(poolside)
    assert MODEL_TYPE_TO_REASONING_PARSER["laguna"] == "poolside_v1"


def test_muse_spark_auto_resolves_to_the_musespark_parser(tmp_path) -> None:
    _write_config(str(tmp_path), "muse_spark")
    name = resolve_auto_reasoning_parser(str(tmp_path))
    assert name == MODEL_TYPE_TO_REASONING_PARSER["muse_spark"] == "musespark"
    assert isinstance(ReasoningParserFactory.create_reasoning_parser(name),
                      MuseSparkReasoningParser)


@pytest.mark.parametrize("parser", ["poolside_v1", "laguna"])
@pytest.mark.parametrize(("tail", "expected"), [(R1_START, True),
                                                (R1_END, False)])
def test_alias_resolves_identically(parser: str, tail: str,
                                    expected: bool) -> None:
    assert ReasoningParserFactory.resolve_prefilled_thinking(
        parser, f"<assistant>{tail}") is expected


@pytest.mark.parametrize(("prompt", "expected"), [
    (f"<user>hi</user>\n<assistant>{R1_START}", True),
    (f"<user>hi</user>\n<assistant>{R1_END}", False),
    (f"<user>hi</user>\n<assistant>\n{R1_END}", False),
    (f"<user>hi</user>\n<assistant>{R1_START}\n", True),
    ("<user>hi</user>\n<assistant>", None),
    (f"a prompt quoting {R1_END} mid-turn\n<assistant>", None),
])
def test_resolve_prefilled_thinking(prompt: str, expected: bool | None) -> None:
    assert ReasoningParserFactory.resolve_prefilled_thinking(
        "poolside_v1", prompt) is expected


def test_resolve_prefilled_thinking_unknown_parser() -> None:
    assert ReasoningParserFactory.resolve_prefilled_thinking(
        "not-a-parser", R1_START) is None


@pytest.mark.parametrize(("tail", "expected"), [(R1_START, True),
                                                (R1_END, False)])
def test_resolve_prefilled_thinking_opted_in(tail: str, expected: bool) -> None:
    assert ReasoningParserFactory.resolve_prefilled_thinking(
        "poolside_v1", f"<assistant>{tail}") is expected


@pytest.mark.parametrize("parser", ["poolside_v1", "laguna"])
@pytest.mark.parametrize(("text", "content", "reasoning_context"), [
    ("a<think>b</think>c", "c", "b"),
    ("<think>a</think>b", "b", "a"),
    ("<think>a", "", "a"),
    ("a", "a", ""),
])
def test_unresolved_mode_keeps_previous_behaviour(
        parser: str, text: str, content: str, reasoning_context: str) -> None:
    """With no mode supplied, split on a `<think>` the model emitted itself.

    Nothing resolves the mode for the offline LLM API, the disaggregated
    generation server, or `add_generation_prompt=false`. Falling back to
    `IdentityReasoningParser` there would drop the split these models still
    need, since they emit the tags in multi-turn and tool-calling flows.
    """
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(parser)

    result = reasoning_parser.parse(text)

    assert result.content == content
    assert result.reasoning_content == reasoning_context


@pytest.mark.parametrize("kwargs", [{
    "enable_thinking": False
}, {
    "thinking": False
}])
def test_explicit_no_thinking_still_uses_identity(
        kwargs: dict[str, bool]) -> None:
    """An explicit off is a resolved mode, so the template closed reasoning."""
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "poolside_v1", kwargs)

    result = reasoning_parser.parse("a<think>b</think>c")

    assert result.content == "a<think>b</think>c"
    assert result.reasoning_content == ""


def test_clearing_only_enable_thinking_leaves_reasoning_on() -> None:
    """Why the server writes both keys: the parser ORs them.

    If it cleared only `enable_thinking`, a `thinking=True` the caller sent
    would still force reasoning mode and the answer would land in the wrong
    field. This pins the OR so that shortcut cannot be taken silently.
    """
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "poolside_v1", {
            "thinking": True,
            "enable_thinking": False
        })

    result = reasoning_parser.parse(f"hidden{R1_END}visible")

    assert result.reasoning_content == "hidden"
    assert result.content == "visible"


@pytest.mark.parametrize("sent", [{
    "thinking": True
}, {
    "enable_thinking": True
}, {
    "thinking": True,
    "enable_thinking": True
}])
def test_resolved_mode_overrides_whatever_the_caller_sent(
        sent: dict[str, bool]) -> None:
    """Both keys written, as the server does, so the resolved mode wins."""
    resolved = {**sent, "thinking": False, "enable_thinking": False}
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "poolside_v1", resolved)

    result = reasoning_parser.parse("visible")

    assert result.content == "visible"
    assert result.reasoning_content == ""


@pytest.mark.parametrize("parser", [
    "deepseek-r1", "deepseek_v4", "deepseek_v41", "qwen3_5", "minimax_m2",
    "gemma4", "kimi_k2", "kimi_k25"
])
def test_resolve_prefilled_thinking_requires_opt_in(parser: str) -> None:
    """Parsers that have not opted in must never be resolved from the prompt.

    Parsers that derive their mode from request kwargs retain that policy.
    """
    # Otherwise a typo or a dropped registration passes vacuously, since an
    # unknown name also resolves to None.
    assert parser in ReasoningParserFactory.keys()
    for tail in (R1_START, R1_END, ""):
        assert ReasoningParserFactory.resolve_prefilled_thinking(
            parser, f"<assistant>{tail}") is None


@pytest.mark.parametrize(
    ("prompt_tail", "model_output", "content", "reasoning_content"), [
        (R1_START, f"hidden{R1_END}visible", "visible", "hidden"),
        (R1_END, "visible", "visible", ""),
    ])
def test_poolside_v1_mode_resolved_from_prompt(prompt_tail: str,
                                               model_output: str, content: str,
                                               reasoning_content: str) -> None:
    """Mirror the server path: resolve from the prompt, then parse.

    A request that sends no chat template kwargs must still land in the mode
    the template actually rendered.
    """
    prompt = f"<user>hi</user>\n<assistant>{prompt_tail}"
    thinking = ReasoningParserFactory.resolve_prefilled_thinking(
        "poolside_v1", prompt)
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "poolside_v1", {"enable_thinking": thinking})
    result = reasoning_parser.parse(model_output)
    assert result.content == content
    assert result.reasoning_content == reasoning_content


def _parse_qwen3(chat_template_kwargs: dict[str, bool] | None, text: str,
                 streaming: bool) -> tuple[str, str]:
    """Parse with the `qwen3` parser, one character per delta when streaming."""
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "qwen3", chat_template_kwargs)
    if not streaming:
        result = reasoning_parser.parse(text)
        return result.content, result.reasoning_content
    results = [reasoning_parser.parse_delta(char) for char in text]
    results.append(reasoning_parser.finish())
    return ("".join(r.content for r in results), "".join(r.reasoning_content
                                                         for r in results))


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("prompt_tail", "request_kwargs", "model_output", "content",
     "reasoning_content"),
    [
        # Qwen3.8 prefills `<think>`, so the output has no start tag.
        ("<think>\n", None, f"hidden\n{R1_END}\n\nvisible", "\n\nvisible",
         "hidden\n"),
        # Qwen3-8B and Qwen3.8 with `enable_thinking=False` prefill `</think>`.
        ("<think>\n\n</think>\n\n", None, "visible", "visible", ""),
        # Qwen3-8B prefills nothing; the model emits `<think>` itself, even
        # when caller kwargs turn thinking on.
        ("", None, f"{R1_START}\nhidden\n{R1_END}\n\nvisible", "\n\nvisible",
         "\nhidden\n"),
        ("", dict(enable_thinking=True), f"{R1_START}a{R1_END}b", "b", "a"),
        ("", dict(thinking=True), f"{R1_START}a{R1_END}b", "b", "a"),
        # A whitespace-only first delta must not disarm the strip before a
        # redundant `<think>` split across a later delta arrives.
        ("", dict(thinking=True), f" {R1_START}a{R1_END}b", "b", " a"),
    ])
def test_qwen3_mode_resolved_from_prompt(prompt_tail: str,
                                         request_kwargs: dict[str, bool] | None,
                                         model_output: str, content: str,
                                         reasoning_content: str,
                                         streaming: bool) -> None:
    """Mirror the server path on generation prompts of real Qwen3 templates.

    A resolved mode overrides both keys, as the server does. Otherwise the
    request kwargs stay, and a `<think>` the model emits must not leak.
    """
    prompt = f"<|im_start|>assistant\n{prompt_tail}"
    thinking = ReasoningParserFactory.resolve_prefilled_thinking(
        "qwen3", prompt)
    kwargs = request_kwargs if thinking is None else dict(
        thinking=thinking, enable_thinking=thinking)
    assert _parse_qwen3(kwargs, model_output,
                        streaming) == (content, reasoning_content)


@pytest.mark.parametrize(
    ("deltas", "content", "reasoning_content"),
    [
        # A larger stream interval or speculative decoding can pack leading
        # whitespace and a redundant `<think>` into one delta.
        ([f" {R1_START}a{R1_END}b"], "b", " a"),
        ([f"\n{R1_START}\nhidden{R1_END}x"], "x", "\n\nhidden"),
        ([" ", f"\n{R1_START}a{R1_END}b"], "b", " \na"),
    ])
def test_qwen3_redundant_think_after_whitespace_in_one_delta(
        deltas: list[str], content: str, reasoning_content: str) -> None:
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "qwen3", dict(thinking=True))
    results = [reasoning_parser.parse_delta(delta) for delta in deltas]
    results.append(reasoning_parser.finish())
    assert ("".join(r.content for r in results),
            "".join(r.reasoning_content
                    for r in results)) == (content, reasoning_content)


TOOL_CALL = "<tool_call>"
TOOL_CALL_END = "</tool_call>"


@pytest.mark.parametrize(
    ("text", "content", "reasoning_context", "chat_template_kwargs"),
    [
        ("a b", "", "a b", None),
        (f"{R1_END} a b", " a b", "", None),
        (f"a {R1_END} b", " b", "a ", None),
        (f"a b {R1_END}", "", "a b ", None),
        (f"{R1_START} a {R1_END} b", " b", f"{R1_START} a ", None),
        # All without reasoning_context.
        ("a b", "a b", "", {
            "enable_thinking": False
        }),
        (f"{R1_END} a b", f"{R1_END} a b", "", {
            "enable_thinking": False
        }),
        (f"a {R1_END} b", f"a {R1_END} b", "", {
            "enable_thinking": False
        }),
        (f"a b {R1_END}", f"a b {R1_END}", "", {
            "enable_thinking": False
        }),
        # force_nonempty_content swaps reasoning into content when content is
        # empty (reasoning_at_start stays True, so parsing is unchanged).
        ("a b", "a b", "", {
            "force_nonempty_content": True
        }),
        (f"a {R1_END} b", " b", "a ", {
            "force_nonempty_content": True
        }),
        (f"a b {R1_END}", "a b ", "", {
            "force_nonempty_content": True
        }),
        # NVBug 6060281: whitespace-only content after </redacted_thinking> must
        # still trigger the reasoning-to-content swap when force_nonempty_content.
        (f"a {R1_END}\n", "a ", "", {
            "force_nonempty_content": True
        }),
        (f"a {R1_END} \t ", "a ", "", {
            "force_nonempty_content": True
        }),
        # NVBug 6082303: <tool_call> as implicit end-of-reasoning.
        # No </think> before <tool_call> — tool call must appear in content.
        (f"I need weather{TOOL_CALL}get_weather{TOOL_CALL_END}",
         f"{TOOL_CALL}get_weather{TOOL_CALL_END}", "I need weather", None),
        # </think> before <tool_call> — standard end wins.
        (f"reasoning{R1_END}{TOOL_CALL}get_weather{TOOL_CALL_END}",
         f"{TOOL_CALL}get_weather{TOOL_CALL_END}", "reasoning", None),
        # <tool_call> with enable_thinking=False — all goes to content.
        (f"content{TOOL_CALL}get_weather{TOOL_CALL_END}",
         f"content{TOOL_CALL}get_weather{TOOL_CALL_END}", "", {
             "enable_thinking": False
         }),
        # <tool_call> with force_nonempty_content — content is non-empty, no swap.
        (f"reasoning{TOOL_CALL}get_weather{TOOL_CALL_END}",
         f"{TOOL_CALL}get_weather{TOOL_CALL_END}", "reasoning", {
             "force_nonempty_content": True
         }),
        # <think> then <tool_call> without </think> with enable_thinking=False:
        # reasoning_at_start is False so parse() looks for <think> tag,
        # strips it, then tool_call acts as implicit end-of-reasoning.
        (f"{R1_START}reasoning{TOOL_CALL}get_weather{TOOL_CALL_END}",
         f"{TOOL_CALL}get_weather{TOOL_CALL_END}", "reasoning", {
             "enable_thinking": False
         }),
    ])
def test_nano_v3_reasoning_parser(text: str, content: str,
                                  reasoning_context: str,
                                  chat_template_kwargs: dict):
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "nano-v3", chat_template_kwargs)
    result = reasoning_parser.parse(text)
    print(f"text: {text}, result: {result}")
    assert result.content == content
    assert result.reasoning_content == reasoning_context


@pytest.mark.parametrize(
    ("delta_texts", "content", "reasoning_context", "chat_template_kwargs"),
    [
        (["a", "b"], ["", ""], ["a", "b"], None),
        ([R1_END, "a", "b"], ["", "a", "b"], ["", "", ""], None),
        (["a", R1_END, "b"], ["", "", "b"], ["a", "", ""], None),
        (["a", "b", R1_END], ["", "", ""], ["a", "b", ""], None),
        (["a", f"l{R1_END}", "b"], ["", "", "b"], ["a", "l", ""], None),
        (["a", f"l{R1_END}r", "b"], ["", "r", "b"], ["a", "l", ""], None),
        (["a", f"{R1_END}r", "b"], ["", "r", "b"], ["a", "", ""], None),
        # All without reasoning_context.
        (["a", "b"], ["a", "b"], ["", ""], {
            "enable_thinking": False
        }),
        ([R1_END, "a", "b"], ["", f"{R1_END}a", "b"], ["", "", ""], {
            "enable_thinking": False
        }),
        (["a", R1_END, "b"], ["a", "", f"{R1_END}b"], ["", "", ""], {
            "enable_thinking": False
        }),
        (["a", "b", R1_END], ["a", "b", ""], ["", "", ""], {
            "enable_thinking": False
        }),
        (["a", f"l{R1_END}", "b"], ["a", f"l{R1_END}", "b"], ["", "", ""], {
            "enable_thinking": False
        }),
        (["a", f"l{R1_END}r", "b"], ["a", f"l{R1_END}r", "b"], ["", "", ""], {
            "enable_thinking": False
        }),
        (["a", f"{R1_END}r", "b"], ["a", f"{R1_END}r", "b"], ["", "", ""], {
            "enable_thinking": False
        }),
        # NVBug 6082303: <tool_call> as implicit end-of-reasoning in streaming.
        # Single-token <tool_call> after reasoning deltas.
        (
            ["I need ", "weather", TOOL_CALL, "get_weather"],
            ["", "", f"{TOOL_CALL}", "get_weather"],
            ["I need ", "weather", "", ""],
            None,
        ),
        # <tool_call> combined with preceding reasoning text in one delta.
        (
            ["reasoning" + TOOL_CALL + "tool_data"],
            [TOOL_CALL + "tool_data"],
            ["reasoning"],
            None,
        ),
        # </think> before <tool_call> — standard handling.
        (
            ["reasoning", R1_END, TOOL_CALL + "data"],
            ["", "", TOOL_CALL + "data"],
            ["reasoning", "", ""],
            None,
        ),
        # Token-level chunks mimicking the bug scenario from NVBug 6082303.
        (
            [
                "I", " need to check", " the weather in", " New York City",
                TOOL_CALL, "<function=get_weather>", "<parameter=location>NYC",
                "</parameter>", "</function>", TOOL_CALL_END
            ],
            [
                "", "", "", "", TOOL_CALL, "<function=get_weather>",
                "<parameter=location>NYC", "</parameter>", "</function>",
                TOOL_CALL_END
            ],
            [
                "I", " need to check", " the weather in", " New York City", "",
                "", "", "", "", ""
            ],
            None,
        ),
        # Parent buffers trailing "<" (prefix of "</think>") from a text
        # token, then the full <tool_call> special token arrives atomically.
        (
            ["reasoning<", "<tool_call>data"],
            ["", "<tool_call>data"],
            ["reasoning", "<"],
            None,
        ),
        # force_nonempty_content + streaming tool call: tool_call ends
        # reasoning, accumulated reasoning is discarded (not swapped into
        # content), and content carries the tool markup.
        (
            ["I need ", "weather", TOOL_CALL, "get_weather"],
            ["", "", TOOL_CALL, "get_weather"],
            ["I need ", "weather", "", ""],
            {
                "force_nonempty_content": True
            },
        ),
        # enable_thinking=False + streaming tool call: everything is content
        # (no buffering since <tool_call> is not a prefix of <think>).
        (
            ["content", TOOL_CALL, "data"],
            ["content", TOOL_CALL, "data"],
            ["", "", ""],
            {
                "enable_thinking": False
            },
        ),
    ])
def test_nano_v3_reasoning_parser_stream(delta_texts: list, content: list,
                                         reasoning_context: list,
                                         chat_template_kwargs: dict):
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "nano-v3", chat_template_kwargs)
    for i, delta_text in enumerate(delta_texts):
        result = reasoning_parser.parse_delta(delta_text)
        print(f"delta_text: {delta_text}, result: {result}")
        assert result.content == content[i]
        assert result.reasoning_content == reasoning_context[i]


@pytest.mark.parametrize(
    ("delta_texts", "finish_content", "finish_reasoning",
     "chat_template_kwargs"),
    [
        (["a", "b"], "", "", None),
        ([R1_END, "a", "b"], "", "", None),
        (["a", R1_END, "b"], "", "", None),
        (["a", "b"], "", "", {
            "enable_thinking": False
        }),
        ([f"{R1_START}a", "b"], "", "", {
            "enable_thinking": False
        }),
        (["a", "b"], "", "", {
            "force_nonempty_content": False
        }),
        (["a", "b"], "ab", "", {
            "force_nonempty_content": True
        }),
        ([R1_END, "a", "b"], "", "", {
            "force_nonempty_content": True
        }),
        # NVBug 6082303: <tool_call> ends reasoning,
        # finish should return empty (tag acted as
        # implicit closing).
        (["reasoning", "<tool_call>data"], "", "", None),
        (["reasoning", "<tool_call>data"], "", "", {
            "force_nonempty_content": True
        }),
        # A stream that ends on a complete tag: the tag is a delimiter,
        # not model output.
        (["a", R1_END], "", "", None),
        (["a", R1_END], "a", "", {
            "force_nonempty_content": True
        }),
        ([R1_START], "", "", {
            "enable_thinking": False
        }),
    ])
def test_nano_v3_reasoning_parser_finish(delta_texts: list, finish_content: str,
                                         finish_reasoning: str,
                                         chat_template_kwargs: dict):
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "nano-v3", chat_template_kwargs)
    for delta_text in delta_texts:
        reasoning_parser.parse_delta(delta_text)
    result = reasoning_parser.finish()
    assert result.content == finish_content
    assert result.reasoning_content == finish_reasoning


# ---------------------------------------------------------------------------
# Auto-detection tests for resolve_auto_reasoning_parser
# ---------------------------------------------------------------------------


def _write_config(model_dir: str, model_type: str):
    """Write a minimal config.json with the given model_type."""
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump({"model_type": model_type}, f)


def _write_tokenizer_config(model_dir: str, chat_template: str):
    """Write a minimal tokenizer_config.json with the given chat_template."""
    with open(os.path.join(model_dir, "tokenizer_config.json"), "w") as f:
        json.dump({"chat_template": chat_template}, f)


# Hybrid Qwen3: chat template contains "enable_thinking" → use "qwen3" parser
_HYBRID_TEMPLATE = (
    "{%- if enable_thinking is not defined %}{% set enable_thinking = true %}"
    "{% endif %}{%- if add_generation_prompt %}{%- if enable_thinking %}"
    "{{- '<|im_start|>assistant\\n<think>\\n' }}{%- else %}"
    "{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}"
    "{%- endif %}{%- endif %}")

# Forced-thinking Qwen3: no "enable_thinking" but has "<think>" → "deepseek-r1"
_FORCED_THINKING_TEMPLATE = ("{%- if add_generation_prompt %}"
                             "{{- '<|im_start|>assistant\\n<think>\\n' }}"
                             "{%- endif %}")

# Forced-non-thinking Qwen3: no "enable_thinking" and no "<think>" → None
_FORCED_NON_THINKING_TEMPLATE = ("{%- if add_generation_prompt %}"
                                 "{{- '<|im_start|>assistant\\n' }}"
                                 "{%- endif %}")


def test_auto_detect_qwen3_hybrid(tmp_path):
    """Hybrid Qwen3 model with enable_thinking toggle → 'qwen3' parser."""
    model_dir = str(tmp_path / "Qwen3-235B-A22B")
    os.makedirs(model_dir)
    _write_config(model_dir, "qwen3_moe")
    _write_tokenizer_config(model_dir, _HYBRID_TEMPLATE)

    result = resolve_auto_reasoning_parser(model_dir)
    assert result == "qwen3"
    assert ReasoningParserFactory.resolves_thinking_from_prompt(result)

    template = jinja2.Environment().from_string(_HYBRID_TEMPLATE)
    for kwargs, thinking in (({}, True), ({"enable_thinking": False}, False)):
        prompt = template.render(add_generation_prompt=True, **kwargs)
        assert ReasoningParserFactory.resolve_prefilled_thinking(
            result, prompt) is thinking


def test_auto_detect_qwen3_forced_thinking(tmp_path):
    """Forced-thinking Qwen3 model → 'deepseek-r1' parser."""
    model_dir = str(tmp_path / "Qwen3-235B-A22B-Thinking-2507")
    os.makedirs(model_dir)
    _write_config(model_dir, "qwen3_moe")
    _write_tokenizer_config(model_dir, _FORCED_THINKING_TEMPLATE)

    result = resolve_auto_reasoning_parser(model_dir)
    assert result == "deepseek-r1"


def test_auto_detect_qwen3_forced_non_thinking(tmp_path):
    """Forced-non-thinking Qwen3 model → None (no parser needed)."""
    model_dir = str(tmp_path / "Qwen3-235B-A22B-Instruct-2507")
    os.makedirs(model_dir)
    _write_config(model_dir, "qwen3_moe")
    _write_tokenizer_config(model_dir, _FORCED_NON_THINKING_TEMPLATE)

    result = resolve_auto_reasoning_parser(model_dir)
    assert result is None


def test_auto_detect_qwen3_no_tokenizer_config(tmp_path):
    """Qwen3 model without tokenizer_config.json → falls back to 'qwen3'."""
    model_dir = str(tmp_path / "Qwen3-SomeModel")
    os.makedirs(model_dir)
    _write_config(model_dir, "qwen3")

    result = resolve_auto_reasoning_parser(model_dir)
    assert result == "qwen3"


def _write_qwen3_checkpoint(model_dir: str,
                            model_type: str = "qwen3",
                            *,
                            jinja: str | None = None,
                            tokenizer_config: dict | None = None,
                            chat_template_json: dict | None = None):
    """Write a Qwen3 checkpoint with its chat template in the given files."""
    os.makedirs(model_dir)
    _write_config(model_dir, model_type)
    if jinja is not None:
        with open(os.path.join(model_dir, "chat_template.jinja"), "w") as f:
            f.write(jinja)
    if tokenizer_config is not None:
        with open(os.path.join(model_dir, "tokenizer_config.json"), "w") as f:
            json.dump(tokenizer_config, f)
    if chat_template_json is not None:
        with open(os.path.join(model_dir, "chat_template.json"), "w") as f:
            json.dump(chat_template_json, f)


# A tokenizer_config.json as written by transformers 5.x, which stores the
# chat template in chat_template.jinja instead.
_TOKENIZER_CONFIG_WITHOUT_TEMPLATE = {"tokenizer_class": "Qwen2Tokenizer"}


@pytest.mark.parametrize("model_type", ["qwen3", "qwen3_5"])
@pytest.mark.parametrize(("template", "expected"), [
    pytest.param(_HYBRID_TEMPLATE, "qwen3", id="hybrid"),
    pytest.param(_FORCED_THINKING_TEMPLATE, "deepseek-r1",
                 id="forced_thinking"),
])
def test_auto_detect_qwen3_template_in_jinja_file(tmp_path, model_type,
                                                  template, expected):
    """A chat template stored only in chat_template.jinja is read."""
    model_dir = str(tmp_path / "Qwen3-jinja")
    _write_qwen3_checkpoint(model_dir,
                            model_type,
                            jinja=template,
                            tokenizer_config=_TOKENIZER_CONFIG_WITHOUT_TEMPLATE)

    assert resolve_auto_reasoning_parser(model_dir) == expected


def test_auto_detect_qwen3_jinja_file_takes_priority(tmp_path):
    """chat_template.jinja wins over tokenizer_config.json, as in transformers."""
    model_dir = str(tmp_path / "Qwen3-both")
    _write_qwen3_checkpoint(
        model_dir,
        jinja=_HYBRID_TEMPLATE,
        tokenizer_config={"chat_template": _FORCED_NON_THINKING_TEMPLATE})

    assert resolve_auto_reasoning_parser(model_dir) == "qwen3"


def test_auto_detect_qwen3_named_templates(tmp_path):
    """The "default" entry of a list of named templates is the one read."""
    model_dir = str(tmp_path / "Qwen3-named")
    _write_qwen3_checkpoint(model_dir,
                            tokenizer_config={
                                "chat_template": [
                                    {
                                        "name": "tool_use",
                                        "template": _HYBRID_TEMPLATE
                                    },
                                    {
                                        "name": "default",
                                        "template": _FORCED_THINKING_TEMPLATE
                                    },
                                ]
                            })

    assert resolve_auto_reasoning_parser(model_dir) == "deepseek-r1"


def test_auto_detect_qwen3_template_in_chat_template_json(tmp_path):
    """chat_template.json is read when no other file holds a template."""
    model_dir = str(tmp_path / "Qwen3-processor")
    _write_qwen3_checkpoint(
        model_dir,
        tokenizer_config=_TOKENIZER_CONFIG_WITHOUT_TEMPLATE,
        chat_template_json={"chat_template": _FORCED_THINKING_TEMPLATE})

    assert resolve_auto_reasoning_parser(model_dir) == "deepseek-r1"


def test_detect_qwen3_tokenizer_config_precedes_chat_template_json(tmp_path):
    """tokenizer_config.json wins over chat_template.json."""
    model_dir = str(tmp_path / "Qwen3-precedence")
    _write_qwen3_checkpoint(
        model_dir,
        "qwen3_moe",
        tokenizer_config={"chat_template": _FORCED_NON_THINKING_TEMPLATE},
        chat_template_json={"chat_template": _FORCED_THINKING_TEMPLATE})

    assert detect_auto_reasoning_parser(model_dir) == AutoReasoningParserResult(
        None, no_parser_needed=True)
    assert resolve_auto_reasoning_parser(model_dir) is None


def test_auto_detect_qwen3_no_chat_template_anywhere(tmp_path):
    """No template in any file → 'qwen3' fallback, not forced-non-thinking."""
    model_dir = str(tmp_path / "Qwen3-no-template")
    _write_qwen3_checkpoint(model_dir,
                            tokenizer_config=_TOKENIZER_CONFIG_WITHOUT_TEMPLATE)

    assert resolve_auto_reasoning_parser(model_dir) == "qwen3"
    assert detect_auto_reasoning_parser(model_dir) == AutoReasoningParserResult(
        "qwen3")


@pytest.mark.parametrize(("files", "expected"), [
    pytest.param(
        {"chat_template.jinja": b" \n\t\n"}, "qwen3", id="whitespace_jinja"),
    pytest.param({"chat_template.jinja": b"\xff\xfe{{ not utf-8 }}"},
                 "qwen3",
                 id="non_utf8_jinja"),
    pytest.param({"tokenizer_config.json": b'{"chat_template": '},
                 "qwen3",
                 id="malformed_tokenizer_config"),
    pytest.param({"chat_template.json": b"not json"},
                 "qwen3",
                 id="malformed_chat_template_json"),
    pytest.param(
        {
            "chat_template.jinja":
            b"\xff\xfe{{ not utf-8 }}",
            "chat_template.json":
            json.dumps({
                "chat_template": _FORCED_THINKING_TEMPLATE
            }).encode(),
        },
        "deepseek-r1",
        id="non_utf8_jinja_falls_through"),
])
def test_auto_detect_qwen3_unusable_template_files_are_skipped(
        tmp_path, files, expected):
    """Unreadable, malformed or blank template files do not abort detection."""
    model_dir = str(tmp_path / "Qwen3-unusable")
    _write_qwen3_checkpoint(model_dir)
    if "tokenizer_config.json" not in files:
        files = {
            "tokenizer_config.json":
            json.dumps(_TOKENIZER_CONFIG_WITHOUT_TEMPLATE).encode(),
            **files
        }
    for file_name, content in files.items():
        with open(os.path.join(model_dir, file_name), "wb") as f:
            f.write(content)

    assert resolve_auto_reasoning_parser(model_dir) == expected


@pytest.mark.parametrize("files", ["jinja", "tokenizer_config"])
def test_detect_qwen3_forced_non_thinking_needs_no_parser(tmp_path, files):
    """A template that never opens a reasoning block is a positive answer."""
    model_dir = str(tmp_path / "Qwen3-Instruct")
    if files == "jinja":
        _write_qwen3_checkpoint(
            model_dir,
            "qwen3_moe",
            jinja=_FORCED_NON_THINKING_TEMPLATE,
            tokenizer_config=_TOKENIZER_CONFIG_WITHOUT_TEMPLATE)
    else:
        _write_qwen3_checkpoint(
            model_dir,
            "qwen3_moe",
            tokenizer_config={"chat_template": _FORCED_NON_THINKING_TEMPLATE})

    detected = detect_auto_reasoning_parser(model_dir)
    assert detected == AutoReasoningParserResult(None, no_parser_needed=True)
    assert resolve_auto_reasoning_parser(model_dir) is None


# Qwen3-Reranker layout: chat_template.jinja prefills an empty, closed
# reasoning block, and tokenizer_config.json keeps the hybrid template.
_EMPTY_THINK_PREFILL_TEMPLATE = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


@pytest.mark.parametrize(("jinja", "expected"), [
    pytest.param(_EMPTY_THINK_PREFILL_TEMPLATE, None, id="newlines"),
    pytest.param("{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}",
                 None,
                 id="escaped_newlines"),
    pytest.param(_EMPTY_THINK_PREFILL_TEMPLATE + _FORCED_THINKING_TEMPLATE,
                 "deepseek-r1",
                 id="with_open_block"),
    pytest.param(_FORCED_THINKING_TEMPLATE + _EMPTY_THINK_PREFILL_TEMPLATE,
                 "deepseek-r1",
                 id="open_block_first"),
])
def test_detect_qwen3_empty_think_prefill(tmp_path, jinja, expected):
    """An empty, closed <think></think> block does not open reasoning."""
    model_dir = str(tmp_path / "Qwen3-Reranker")
    _write_qwen3_checkpoint(
        model_dir,
        jinja=jinja,
        tokenizer_config={"chat_template": _HYBRID_TEMPLATE})

    assert detect_auto_reasoning_parser(model_dir) == AutoReasoningParserResult(
        expected, no_parser_needed=expected is None)
    assert resolve_auto_reasoning_parser(model_dir) == expected


# Message loops without a generation prompt. The first re-renders the reasoning
# of past assistant turns in a <think> block, as the chat_template.jinja of
# nvidia/Qwen3-235B-A22B-Instruct-2507-NVFP4 does.
_REASONING_HISTORY_TEMPLATE = (
    "{%- for message in messages %}"
    "{%- if message.role == 'assistant' and message.reasoning_content %}"
    "{{- '<|im_start|>assistant\\n<think>\\n' + message.reasoning_content"
    " + '\\n</think>\\n\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- else %}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content"
    " + '<|im_end|>\\n' }}"
    "{%- endif %}{%- endfor %}")
_PLAIN_HISTORY_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content"
    " + '<|im_end|>\\n' }}"
    "{%- endfor %}")
# As in PrimeIntellect/Qwen3-1.7B: past turns without reasoning get an empty
# block, which is not a prefill of the generation prompt.
_REASONING_OR_EMPTY_HISTORY_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message.role + '\\n' }}"
    "{%- if message.reasoning_content %}"
    "{{- '<think>' + message.reasoning_content + '</think>' }}"
    "{%- else %}{{- '<think></think>' }}{%- endif %}"
    "{{- message.content + '<|im_end|>\\n' }}{%- endfor %}")


@pytest.mark.parametrize(("jinja", "expected"), [
    pytest.param(_REASONING_HISTORY_TEMPLATE + _FORCED_NON_THINKING_TEMPLATE,
                 None,
                 id="history_only"),
    pytest.param(_REASONING_HISTORY_TEMPLATE + _FORCED_NON_THINKING_TEMPLATE +
                 "{# add_generation_prompt: <think> #}",
                 None,
                 id="comment_after_prompt"),
    pytest.param("{%- if add_generation_prompt is not defined %}"
                 "{%- set add_generation_prompt = false %}{%- endif %}" +
                 _REASONING_HISTORY_TEMPLATE + _FORCED_NON_THINKING_TEMPLATE,
                 None,
                 id="default_set_before_history"),
    pytest.param(
        _REASONING_OR_EMPTY_HISTORY_TEMPLATE + _FORCED_NON_THINKING_TEMPLATE,
        None,
        id="reasoning_or_empty_block_in_history"),
    pytest.param(_REASONING_HISTORY_TEMPLATE + _FORCED_THINKING_TEMPLATE,
                 "deepseek-r1",
                 id="history_and_prompt"),
    pytest.param(_PLAIN_HISTORY_TEMPLATE + _FORCED_THINKING_TEMPLATE,
                 "deepseek-r1",
                 id="prompt_only"),
    pytest.param("<|im_start|>assistant\n<think>\n",
                 "deepseek-r1",
                 id="no_generation_prompt"),
])
def test_detect_qwen3_think_in_generation_prompt(tmp_path, jinja, expected):
    """Only a <think> in the generation prompt marks a forced-thinking model.

    A non-empty <think> written only outside the generation prompt cannot be
    detected: thinking and instruct checkpoints ship such templates alike.
    """
    model_dir = str(tmp_path / "Qwen3-235B-A22B-Instruct-2507")
    _write_qwen3_checkpoint(model_dir,
                            "qwen3_moe",
                            jinja=jinja,
                            tokenizer_config=_TOKENIZER_CONFIG_WITHOUT_TEMPLATE)

    assert detect_auto_reasoning_parser(model_dir) == AutoReasoningParserResult(
        expected)
    assert resolve_auto_reasoning_parser(model_dir) == expected


@pytest.mark.parametrize("jinja", [
    pytest.param("{%- for message in messages %}"
                 "{{- '<|im_start|>' + message.role + '\\n<think>\\n\\n"
                 "</think>\\n\\n' + message.content + '<|im_end|>\\n' }}"
                 "{%- endfor %}" + _FORCED_NON_THINKING_TEMPLATE,
                 id="empty_block_in_history"),
    pytest.param(_REASONING_HISTORY_TEMPLATE + "{%- if add_generation_prompt %}"
                 "{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}"
                 "{%- endif %}",
                 id="empty_prefill_after_history"),
    pytest.param("{#- <think> is never written -#}" + _PLAIN_HISTORY_TEMPLATE +
                 _FORCED_NON_THINKING_TEMPLATE,
                 id="think_in_comment"),
])
def test_detect_qwen3_no_reasoning_outside_generation_prompt(tmp_path, jinja):
    """Empty blocks and comments outside the prompt still need no parser.

    So does reasoning in past turns when the generation prompt itself closes
    an empty <think></think> block, as in t-tech/T-pro-it-2.1.
    """
    model_dir = str(tmp_path / "Qwen3-235B-A22B-Instruct-2507")
    _write_qwen3_checkpoint(model_dir,
                            "qwen3_moe",
                            jinja=jinja,
                            tokenizer_config=_TOKENIZER_CONFIG_WITHOUT_TEMPLATE)

    assert detect_auto_reasoning_parser(model_dir) == AutoReasoningParserResult(
        None, no_parser_needed=True)


# DeepSeek-R1-0528-Qwen3-8B layout: a Qwen3 base with a DeepSeek chat template
# whose generation prompt never opens <think>.
_DEEPSEEK_TOKEN_TEMPLATE = (
    "{% if not add_generation_prompt is defined %}"
    "{% set add_generation_prompt = false %}{% endif %}"
    "{%- for message in messages %}{%- if message['role'] == 'user' %}"
    "{{'<｜User｜>' + message['content'] + '<｜Assistant｜>'}}{%- endif %}"
    "{%- if message['role'] == 'assistant' %}"
    "{% set content = message['content'] %}"
    "{% if '</think>' in content %}"
    "{% set content = content.split('</think>')[-1] %}{% endif %}"
    "{{content + '<｜end▁of▁sentence｜>'}}{%- endif %}{%- endfor %}"
    "{% if add_generation_prompt %}{{'<｜Assistant｜>'}}{% endif %}")


@pytest.mark.parametrize("files", ["jinja", "tokenizer_config"])
def test_detect_qwen3_non_chatml_template_is_a_failure(tmp_path, files):
    """A non-ChatML template that never opens <think> cannot be detected."""
    model_dir = str(tmp_path / "DeepSeek-R1-0528-Qwen3-8B")
    if files == "jinja":
        _write_qwen3_checkpoint(
            model_dir,
            jinja=_DEEPSEEK_TOKEN_TEMPLATE,
            tokenizer_config=_TOKENIZER_CONFIG_WITHOUT_TEMPLATE)
    else:
        _write_qwen3_checkpoint(
            model_dir,
            tokenizer_config={"chat_template": _DEEPSEEK_TOKEN_TEMPLATE})

    assert detect_auto_reasoning_parser(model_dir) == AutoReasoningParserResult(
        None)
    assert resolve_auto_reasoning_parser(model_dir) is None


def test_detect_qwen3_non_chatml_forced_thinking(tmp_path):
    """Any chat format that opens <think> in the prompt is forced thinking."""
    model_dir = str(tmp_path / "DeepSeek-R1-Qwen3-forced-thinking")
    jinja = _DEEPSEEK_TOKEN_TEMPLATE.replace(
        "{{'<｜Assistant｜>'}}{% endif %}",
        "{{'<｜Assistant｜><think>\\n'}}{% endif %}")
    _write_qwen3_checkpoint(model_dir,
                            jinja=jinja,
                            tokenizer_config=_TOKENIZER_CONFIG_WITHOUT_TEMPLATE)

    assert detect_auto_reasoning_parser(model_dir) == AutoReasoningParserResult(
        "deepseek-r1")


def test_detect_qwen3_non_chatml_prompt_after_chatml_history(tmp_path):
    """Only the generation prompt has to be in the Qwen ChatML format."""
    model_dir = str(tmp_path / "Qwen3-chatml-history-deepseek-prompt")
    jinja = _DEEPSEEK_TOKEN_TEMPLATE.replace(
        "{{'<｜User｜>' + message['content'] + '<｜Assistant｜>'}}",
        "{{'<|im_start|>user\\n' + message['content'] + '<|im_end|>\\n'}}")
    _write_qwen3_checkpoint(model_dir,
                            jinja=jinja,
                            tokenizer_config=_TOKENIZER_CONFIG_WITHOUT_TEMPLATE)

    assert detect_auto_reasoning_parser(model_dir) == AutoReasoningParserResult(
        None)


@pytest.mark.parametrize(("name", "model_type"), [
    ("DeepSeek-V3.1", "deepseek_v3"),
    ("SomeUnknownModel", "some_unknown_type"),
])
def test_detect_none_without_template_evidence_is_a_failure(
        tmp_path, name, model_type):
    """A None that is not backed by a chat template is not "no parser needed"."""
    model_dir = str(tmp_path / name)
    os.makedirs(model_dir)
    _write_config(model_dir, model_type)
    _write_tokenizer_config(model_dir, _FORCED_NON_THINKING_TEMPLATE)

    detected = detect_auto_reasoning_parser(model_dir)
    assert detected == AutoReasoningParserResult(None)


def test_detect_without_config_is_a_failure(tmp_path):
    """A directory without config.json cannot be detected."""
    assert detect_auto_reasoning_parser(
        str(tmp_path)) == AutoReasoningParserResult(None)


@pytest.mark.parametrize(
    ("model_type", "expected"),
    [
        ("glm_moe_dsa", "glm_moe_dsa"),  # GLM-5, GLM-5.2
        # GLM-4.5/4.6 and GLM-4.7 share glm4_moe but differ on whether the
        # template prefills <think>; GLM-5.3-Flash prefills it whatever
        # enable_thinking says. Neither is resolved automatically.
        ("glm4_moe", None),
        ("glm5_next", None),
    ])
def test_auto_detect_glm(tmp_path, model_type, expected):
    model_dir = str(tmp_path / "GLM")
    os.makedirs(model_dir)
    _write_config(model_dir, model_type)

    assert resolve_auto_reasoning_parser(model_dir) == expected


def test_auto_detect_deepseek_r1(tmp_path):
    """DeepSeek R1 model → 'deepseek-r1' parser."""
    model_dir = str(tmp_path / "DeepSeek-R1")
    os.makedirs(model_dir)
    _write_config(model_dir, "deepseek_v3")

    result = resolve_auto_reasoning_parser(model_dir)
    assert result == "deepseek-r1"


def test_auto_detect_deepseek_non_r1(tmp_path):
    """DeepSeek non-R1 model → None."""
    model_dir = str(tmp_path / "DeepSeek-V3")
    os.makedirs(model_dir)
    _write_config(model_dir, "deepseek_v3")

    result = resolve_auto_reasoning_parser(model_dir)
    assert result is None


@pytest.mark.parametrize("model_type", ["deepseek_v41", "deepseek_v41_text"])
def test_auto_detect_deepseek_v41(tmp_path, model_type):
    """DeepSeek V4.1 variants use the explicit V4.1 reasoning adapter."""
    model_dir = str(tmp_path / model_type)
    os.makedirs(model_dir)
    _write_config(model_dir, model_type)

    result = resolve_auto_reasoning_parser(model_dir)

    assert result == "deepseek_v41"


def test_auto_detect_unknown_model(tmp_path):
    """Unknown model type → None."""
    model_dir = str(tmp_path / "SomeUnknownModel")
    os.makedirs(model_dir)
    _write_config(model_dir, "unknown_type")

    result = resolve_auto_reasoning_parser(model_dir)
    assert result is None


def test_auto_detect_no_config(tmp_path):
    """No config.json → None."""
    model_dir = str(tmp_path / "EmptyDir")
    os.makedirs(model_dir)

    result = resolve_auto_reasoning_parser(model_dir)
    assert result is None


def test_auto_detect_gemma4(tmp_path):
    """Gemma 4 model → 'gemma4' parser."""
    model_dir = str(tmp_path / "gemma-4-26B-A4B-it")
    os.makedirs(model_dir)
    _write_config(model_dir, "gemma4")

    result = resolve_auto_reasoning_parser(model_dir)
    assert result == "gemma4"


def test_auto_detect_laguna(tmp_path):
    """Laguna model → 'poolside_v1' parser."""
    model_dir = str(tmp_path / "Laguna")
    os.makedirs(model_dir)
    _write_config(model_dir, "laguna")

    result = resolve_auto_reasoning_parser(model_dir)
    assert result == "poolside_v1"


def test_auto_detect_exaone_moe(tmp_path: Path) -> None:
    model_dir = str(tmp_path / "K-EXAONE")
    os.makedirs(model_dir)
    _write_config(model_dir, "exaone_moe")

    result = resolve_auto_reasoning_parser(model_dir)
    assert result == "k-exaone"

    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(
        "k-exaone")
    assert isinstance(reasoning_parser, NemotronV3ReasoningParser)


@pytest.mark.parametrize("model_type", ["nemotron_h", "nemotron_h_puzzle"])
def test_auto_detect_nemotron_h(tmp_path, model_type):
    model_dir = str(tmp_path / model_type)
    os.makedirs(model_dir)
    _write_config(model_dir, model_type)

    result = resolve_auto_reasoning_parser(model_dir)
    assert result == "nemotron-v3"


@pytest.mark.parametrize("name", ["nemotron-v3", "nano-v3", "k-exaone"])
def test_shared_reasoning_parser_registration(name):
    parser = ReasoningParserFactory.create_reasoning_parser(name)
    assert type(parser) is NemotronV3ReasoningParser


# ---------------------------------------------------------------------------
# Gemma 4 reasoning parser tests
# ---------------------------------------------------------------------------

G4_OPEN, G4_CLOSE = "<|channel>", "<channel|>"


@pytest.mark.parametrize(
    ("text", "content", "reasoning_content"),
    [
        # No reasoning block: everything is content.
        ("hello world", "hello world", ""),
        # Channel block wrapping reasoning, followed by content.
        (f"{G4_OPEN}thought\nreasoning{G4_CLOSE}answer", "answer",
         "thought\nreasoning"),
        # Content before and after the reasoning block.
        (f"pre{G4_OPEN}r{G4_CLOSE}post", "prepost", "r"),
        # Unterminated channel: remainder treated as reasoning.
        (f"{G4_OPEN}abc", "", "abc"),
        # Multiple interleaved channel blocks.
        (f"a{G4_OPEN}r1{G4_CLOSE}b{G4_OPEN}r2{G4_CLOSE}c", "abc", "r1r2"),
        # Empty reasoning block (e.g. prefilled when enable_thinking=False).
        (f"{G4_OPEN}thought\n{G4_CLOSE}answer", "answer", "thought\n"),
    ],
)
def test_gemma4_reasoning_parser(text: str, content: str,
                                 reasoning_content: str):
    parser = ReasoningParserFactory.create_reasoning_parser("gemma4")
    result = parser.parse(text)
    assert result.content == content
    assert result.reasoning_content == reasoning_content


@pytest.mark.parametrize(
    ("delta_texts", "content", "reasoning_content"),
    [
        # No reasoning: plain content streams through.
        (["a", "b"], ["a", "b"], ["", ""]),
        # Open and close in a single delta.
        ([f"{G4_OPEN}r{G4_CLOSE}c"], ["c"], ["r"]),
        # Delimiters split across deltas.
        ([G4_OPEN, "r", G4_CLOSE, "c"], ["", "", "", "c"], ["", "r", "", ""]),
        # Partial open tag held back until complete.
        (["pre<|cha", "nnel>r<chan", "nel|>post"], ["pre", "", "post"
                                                    ], ["", "r", ""]),
        # Two reasoning blocks interleaved with content.
        (
            [f"{G4_OPEN}r1{G4_CLOSE}c1", f"{G4_OPEN}r2{G4_CLOSE}c2"],
            ["c1", "c2"],
            ["r1", "r2"],
        ),
        # Partial close tag at end of delta buffered.
        ([f"{G4_OPEN}reason<chan", "nel|>tail"], ["", "tail"], ["reason", ""]),
    ],
)
def test_gemma4_reasoning_parser_stream(delta_texts: list, content: list,
                                        reasoning_content: list):
    parser = ReasoningParserFactory.create_reasoning_parser("gemma4")
    for i, delta in enumerate(delta_texts):
        result = parser.parse_delta(delta)
        assert result.content == content[i], (
            f"Step {i}: delta={delta!r} expected content={content[i]!r} "
            f"got {result.content!r}")
        assert result.reasoning_content == reasoning_content[i], (
            f"Step {i}: delta={delta!r} expected reasoning="
            f"{reasoning_content[i]!r} got {result.reasoning_content!r}")


def test_gemma4_reasoning_parser_finish_flushes_buffer():
    """finish() should flush any buffered trailing text."""
    parser = ReasoningParserFactory.create_reasoning_parser("gemma4")
    # Send a partial open tag; parser holds it back.
    parser.parse_delta("some text<|cha")
    # Stream ended mid-tag: the held-back suffix flushes as content.
    result = parser.finish()
    assert result.content == "<|cha"
    assert result.reasoning_content == ""


def test_gemma4_reasoning_parser_finish_unterminated_reasoning():
    """Verify finish() flushes a held-back partial close tag as reasoning.

    When the stream ends mid-channel with a buffered partial close tag, the
    remainder should surface as reasoning content.
    """
    parser = ReasoningParserFactory.create_reasoning_parser("gemma4")
    # Enter reasoning; stream ends with a partial close tag (held back).
    stream = parser.parse_delta(f"{G4_OPEN}reasoning_start<chan")
    assert stream.reasoning_content == "reasoning_start"
    assert stream.content == ""
    # finish() should release the buffered "<chan" as reasoning since we are
    # still inside the channel block.
    result = parser.finish()
    assert result.content == ""
    assert result.reasoning_content == "<chan"


# --- Inkling typed-content reasoning parser -----------------------------------
INK_MM = "<|message_model|>"
INK_CT = "<|content_text|>"
INK_CH = "<|content_thinking|>"
INK_EM = "<|end_message|>"
INK_END = "<|content_model_end_sampling|>"
INK_EOT = "<|endoftext|>"
INK_IT = "<|content_invoke_tool_json|>"


@pytest.mark.parametrize(
    ("text", "content", "reasoning"),
    [
        # A thought, then the answer: only the text block is visible.
        (f"{INK_MM}{INK_CH}3+4=7{INK_EM}{INK_MM}{INK_CT}The answer is 7{INK_EM}{INK_END}",
         "The answer is 7", "3+4=7"),
        # An answer without a thought.
        (f"{INK_CT}42{INK_EM}", "42", ""),
        # A thought without an answer is no answer, even when it stops at the token cap.
        (f"{INK_CH}reasoning only, no answer{INK_EM}{INK_END}", "",
         "reasoning only, no answer"),
        (f"{INK_CH}looping 12 13 14", "", "looping 12 13 14"),
        # Output without markers passes through as content.
        ("plain text no markers", "plain text no markers", ""),
        # Text blocks concatenate.
        (f"{INK_CT}Step 1{INK_EM}{INK_MM}{INK_CT} Step 2{INK_EM}",
         "Step 1 Step 2", ""),
        # A tool error and a text tool invocation are content; their headers are framing.
        (f"{INK_MM}<|content_tool_error|>timed out{INK_EM}", "timed out", ""),
        (f"{INK_MM}python<|content_invoke_tool_text|>print(1+1){INK_EM}",
         "print(1+1)", ""),
        # An XML block is not text.
        (f"{INK_MM}<|content_xml|><a/>{INK_EM}{INK_MM}{INK_CT}ok{INK_EM}", "ok",
         ""),
        # A JSON tool invocation goes to content whole, for the tool parser.
        (f'{INK_MM}f{INK_IT}{{"s":"{INK_EOT}{INK_END}"}}{INK_EM}{INK_END}',
         f'{INK_MM}f{INK_IT}{{"s":"{INK_EOT}{INK_END}"}}{INK_EM}', ""),
        # Inside an open block, a control token's text is not structure: a space stands for it,
        # and the block stays open until an end token.
        (f"{INK_MM}{INK_CT}GPT-2 separates documents with {INK_EOT} and Qwen reuses it."
         f"{INK_EM}", "GPT-2 separates documents with   and Qwen reuses it.", ""
         ),
        (f"{INK_CH}quote {INK_MM}{INK_CT}here{INK_EM}{INK_CT}answer{INK_EM}",
         "answer", "quote   here"),
        (f"{INK_CT}Answer<|content_image|>not text{INK_EM}{INK_END}tail",
         "Answer not text", ""),
        # The space keeps the text on either side of a quoted token from joining into another
        # token, and a block's text from joining the start of one its channel ends with.
        (f"{INK_CT}a<|message_model{INK_EOT}|>b{INK_EM}",
         "a<|message_model |>b", ""),
        (f"{INK_CT}a<|end_<|endof{INK_CT}text|>message|>b{INK_EM}",
         "a<|end_<|endof text|>message|>b", ""),
        (f"{INK_CT}a<|end{INK_EM}{INK_MM}{INK_CT}_message|>b{INK_EM}",
         "a<|end _message|>b", ""),
        # Inkling v1's audio and text-tool tokens are not Inkling 2 tokens: they are text.
        (f'{INK_CT}INKLING_AUDIO_END = "<|audio_end|>"{INK_EM}',
         'INKLING_AUDIO_END = "<|audio_end|>"', ""),
        # An `<|end_message|>` in a string of a tool call's arguments stays in its payload.
        (f'{INK_MM}f{INK_IT}{{"name":"f","args":{{"s":"x{INK_EM}y"}}}}{INK_EM}{INK_END}',
         f'{INK_MM}f{INK_IT}{{"name":"f","args":{{"s":"x{INK_EM}y"}}}}{INK_EM}',
         ""),
        # A call that is not complete JSON, or that the output cuts off, is dropped, not replayed.
        (f'{INK_MM}f{INK_IT}{{"name":"f","args":{{{INK_EM}{INK_MM}{INK_CT}hi{INK_EM}{INK_END}',
         "hi", ""),
        (f'{INK_MM}f{INK_IT}{{"name":"f","args":{{"x":"ab', "", ""),
    ],
    ids=[
        "thought_then_answer",
        "answer_only",
        "thought_only",
        "truncated_thought",
        "no_markers",
        "two_text_blocks",
        "tool_error",
        "text_tool_invocation",
        "xml_block",
        "json_tool_invocation",
        "token_text_in_an_answer",
        "header_text_in_a_thought",
        "image_marker_in_an_answer",
        "token_split_by_a_quoted_token",
        "tokens_nested_in_quoted_tokens",
        "token_split_across_blocks",
        "inkling_v1_token_is_text",
        "end_token_in_a_tool_call_argument",
        "dropped_tool_call",
        "cut_off_tool_call",
    ])
def test_inkling_reasoning_parser(text: str, content: str, reasoning: str):
    parser = ReasoningParserFactory.create_reasoning_parser("inkling")
    result = parser.parse(text)
    assert result.content == content
    assert result.reasoning_content == reasoning


def test_inkling_reasoning_parser_registered_needs_raw_special_tokens():
    """The parser is registered and declares needs_raw_special_tokens.

    That flag is what makes the OpenAI server keep the <|content_*|>
    delimiters in the decoded text.
    """
    from tensorrt_llm.llmapi.reasoning.inkling import InklingReasoningParser
    from tensorrt_llm.llmapi.reasoning_parser import \
        InklingReasoningParser as reexported

    assert reexported is InklingReasoningParser
    parser = ReasoningParserFactory.create_reasoning_parser("inkling")
    assert isinstance(parser, InklingReasoningParser)
    assert ReasoningParserFactory.needs_raw_special_tokens("inkling")
    # `--reasoning_parser auto` finds it from Inkling 2's model_type.
    assert MODEL_TYPE_TO_REASONING_PARSER["inkling2"] == "inkling"


def test_inkling_structured_output_constrains_the_answer_block():
    """A response format applies to the text block that follows the thought."""
    from tensorrt_llm.serve.openai_protocol import (
        ResponseFormat, _response_format_to_guided_decoding_params)

    params = _response_format_to_guided_decoding_params(
        ResponseFormat(type="json_object"), reasoning_parser="inkling")
    assert params is not None
    reasoning, answer = json.loads(params.structural_tag)["format"]["elements"]
    assert (reasoning["begin"],
            reasoning["end"]) == (f"{INK_MM}{INK_CH}",
                                  f"{INK_EM}{INK_MM}{INK_CT}")
    assert answer["json_schema"] == {"type": "object"}
    # What the grammar lets the model write parses into the constrained answer.
    result = ReasoningParserFactory.create_reasoning_parser("inkling").parse(
        reasoning["begin"] + "t" + reasoning["end"] + '{"a":1}')
    assert (result.content, result.reasoning_content) == ('{"a":1}', "t")


def test_inkling_thinking_budget_is_rejected():
    """The budget counts one span, and a tool call may follow the thought instead of an answer."""
    from tensorrt_llm.llmapi.thinking_budget import \
        add_thinking_budget_logits_processor
    from tensorrt_llm.sampling_params import SamplingParams

    params = SamplingParams(thinking_token_budget=64)
    with pytest.raises(ValueError, match="inkling reasoning parser"):
        add_thinking_budget_logits_processor(params,
                                             reasoning_parser="inkling",
                                             tokenizer=object())
    assert params.logits_processor is None


@pytest.mark.parametrize(("deltas", "content", "reasoning"), [
    ([f"{INK_CH}think a", " <|content_te"], "", "think a <|content_te"),
    ([f"{INK_CT}answer", " <|content_te"], "answer <|content_te", ""),
],
                         ids=["in_thinking", "in_content"])
def test_inkling_reasoning_parser_finish_releases_a_held_partial_marker(
        deltas, content, reasoning):
    """A stream that ends on a partial marker gets it back from finish(), in its channel.

    The next stream on the same parser starts fresh: its plain text is visible content,
    not routed by the channel the previous stream ended in.
    """
    parser = ReasoningParserFactory.create_reasoning_parser("inkling")
    results = [parser.parse_delta(d) for d in deltas]
    # parse_delta holds the partial marker back; only finish() can tell it is text.
    assert results[-1].content + results[-1].reasoning_content == " "
    results.append(parser.finish())
    assert "".join(r.content for r in results) == content
    assert "".join(r.reasoning_content for r in results) == reasoning

    second = [parser.parse_delta("next stream"), parser.finish()]
    assert "".join(r.content for r in second) == "next stream"
    assert "".join(r.reasoning_content for r in second) == ""


# --- streaming == batch under any chunk boundary -----------------------------
# The streamed result (deltas + finish) must equal the full parse for every chunk
# boundary, including one that splits a control token mid-token.
_INK_STREAM_CASES = [
    f"{INK_MM}{INK_CH}3+4=7{INK_EM}{INK_MM}{INK_CT}The answer is 7{INK_EM}{INK_END}",
    (f"{INK_CH}try A{INK_EM}{INK_MM}{INK_CT}Step 1{INK_EM}"
     f"{INK_CH}reconsider{INK_EM}{INK_MM}{INK_CT} Step 2{INK_EM}{INK_END}"),
    f'{INK_CH}need a tool{INK_EM}{INK_MM}f{INK_IT}{{"name":"f","s":"{INK_END}"}}{INK_EM}{INK_END}',
    f"{INK_CH}reason{INK_EM}" +
    f"{INK_MM}{INK_CT}Answer: A{INK_EM}{INK_END}" * 6,
    f"{INK_MM}python<|content_invoke_tool_text|>print(1){INK_EM}{INK_MM}<|content_xml|>x{INK_EM}",
    f"{INK_CT}GPT-2 uses {INK_EOT} and {INK_MM}, then <|end_<|endof{INK_CT}text|>message|>.{INK_EM}",
    f"{INK_CT}a<|message_model{INK_EOT}|>b<|end{INK_EOT}_message|>c{INK_EM}",
    f"{INK_CT}Quote: <|content_invoke_tool{INK_EM}{INK_CT}_json|>x<|end{INK_EM}{INK_CT}_message|> end.{INK_EM}",
    f'{INK_MM}f{INK_IT}{{"args":{{"s":"a{INK_EM}{INK_MM}{INK_CT}b{INK_EM}"}}}}{INK_EM}{INK_MM}{INK_CT}ok{INK_EM}',
    f'{INK_MM}f{INK_IT}{{"args":{{"x":"abc}}}}{INK_EM}{INK_MM}{INK_CT}The answer{INK_EM}{INK_END}',
    "plain answer without any markers",
]


def _ink_stream(text: str, splits: Iterable[int]) -> tuple[str, str]:
    parser = ReasoningParserFactory.create_reasoning_parser("inkling")
    edges = [0] + list(splits) + [len(text)]
    content = reasoning = ""
    for a, b in zip(edges, edges[1:]):
        r = parser.parse_delta(text[a:b])
        content += r.content
        reasoning += r.reasoning_content
    r = parser.finish()
    return content + r.content, reasoning + r.reasoning_content


@pytest.mark.parametrize("text", _INK_STREAM_CASES)
def test_inkling_reasoning_parser_stream_equals_batch_any_split(text: str):
    """Streamed result equals the full parse for every possible split.

    Covers char-by-char streaming and a split at every single index, each of
    which may land mid-control-token.
    """
    parser = ReasoningParserFactory.create_reasoning_parser("inkling")
    batch = parser.parse(text)
    c, r = _ink_stream(text, range(1, len(text)))
    assert (c, r) == (batch.content, batch.reasoning_content)
    for k in range(1, len(text)):
        c, r = _ink_stream(text, [k])
        assert c == batch.content, f"content mismatch at split {k}"
        assert r == batch.reasoning_content, f"reasoning mismatch at split {k}"


_INK_FUZZ_PIECES = [
    INK_MM, INK_CT, INK_CH, INK_EM, INK_END, INK_EOT, INK_IT, "<|content_xml|>",
    "<|content_invoke_tool_text|>", "<|end_", "message|>", "<|endof", "text|>",
    "<|message_model", "|>", "<|", "<", "a", " b", "\n", '{"x":1}'
]


@pytest.mark.parametrize("seed", range(300))
def test_inkling_reasoning_parser_stream_equals_batch_on_random_framing(seed):
    """Any output, split anywhere, streams to what the full parse returns."""
    rng = random.Random(seed)
    text = "".join(
        rng.choice(_INK_FUZZ_PIECES) for _ in range(rng.randint(1, 24)))
    batch = ReasoningParserFactory.create_reasoning_parser("inkling").parse(
        text)
    expected = (batch.content, batch.reasoning_content)
    assert _ink_stream(text, range(1, len(text))) == expected
    for _ in range(4):
        cuts = rng.sample(range(1, len(text)),
                          min(len(text) - 1, rng.randint(1, 6)))
        assert _ink_stream(text, sorted(cuts)) == expected


def test_inkling_reasoning_parser_drops_many_tokens_in_linear_time():
    """An answer full of control-token text costs no more than its length."""
    text = f"{INK_CT}" + "x" * 100 + f"{INK_EOT}" * 100_000 + f"{INK_EM}"
    parser = ReasoningParserFactory.create_reasoning_parser("inkling")
    began = time.perf_counter()
    result = parser.parse(text)
    assert time.perf_counter() - began < 2.0
    assert result.content == "x" * 100 + " " * 100_000


def test_inkling_reasoning_parser_reparses_malformed_calls_in_linear_time():
    """A call that quotes many invocations makes the text after it be read again only once."""
    text = (f'{INK_MM}f{INK_IT}{{"a":"x{INK_EM}' + f"{INK_IT}{INK_EM}" * 64000 +
            f'"{INK_EM}')
    parser = ReasoningParserFactory.create_reasoning_parser("inkling")
    began = time.perf_counter()
    result = parser.parse(text)
    assert time.perf_counter() - began < 3.0
    assert result.content == ""


@pytest.mark.parametrize("copies", [182, 4000])
def test_inkling_reasoning_parser_keeps_the_answer_after_calls_quoting_end_tokens(
        copies: int):
    """Each such call is dropped at the control token after its closing quote."""
    call = f'{INK_MM}g{INK_IT}{{"name":"g","args":{{"v":1}}}}{INK_EM}'
    text = (f'{INK_MM}f{INK_IT}"{INK_EM}"' * copies + call +
            f"{INK_MM}{INK_CT}The answer{INK_EM}{INK_END}")
    parser = ReasoningParserFactory.create_reasoning_parser("inkling")
    assert parser.parse(text).content == call + "The answer"


def test_inkling_reasoning_parser_streams_a_long_header_in_linear_time():
    """A header that no control token ends is held in pieces, not copied at every delta."""
    text = INK_MM + "x" * 1_600_000
    parser = ReasoningParserFactory.create_reasoning_parser("inkling")
    began = time.perf_counter()
    for start in range(0, len(text), 4):
        parser.parse_delta(text[start:start + 4])
    result = parser.finish()
    assert time.perf_counter() - began < 3.0
    assert (result.content, result.reasoning_content) == ("", "")


def test_inkling_reasoning_parser_tool_and_repetition_segmentation():
    """A JSON tool invocation reaches content with its framing, for the tool parser.

    trtllm-serve runs this parser first and hands its content to the tool parser,
    which matches on the header, the marker and the end token. A text invocation
    is content without its framing. A separator-interleaved repetition splits into
    one reasoning block plus the repeated visible answers, with no control tokens
    leaking into either channel.
    """
    parser = ReasoningParserFactory.create_reasoning_parser("inkling")
    r = parser.parse(
        f'{INK_CH}need tool{INK_EM}{INK_MM}get_n{INK_IT}{{"n":1}}{INK_EM}{INK_END}'
    )
    assert r.content == f'{INK_MM}get_n{INK_IT}{{"n":1}}{INK_EM}'
    assert r.reasoning_content == "need tool"
    r = parser.parse(
        f'{INK_CH}need tool{INK_EM}{INK_MM}<|content_invoke_tool_text|>lookup{INK_EM}{INK_END}'
    )
    assert r.content == "lookup"
    assert r.reasoning_content == "need tool"
    rep = f"{INK_CH}reason{INK_EM}" + f"{INK_MM}{INK_CT}Answer: A{INK_EM}{INK_END}" * 6
    r = parser.parse(rep)
    assert r.reasoning_content == "reason"
    assert r.content == "Answer: A" * 6


# ---------------------------------------------------------------------------
# Kimi K3 reasoning parser tests
#
# Fixture strings are transcribed from the checkpoint's `encoding_k3.py`
# rendering (the authoritative XTML chat template): tags render as
# `<|open|>tag key="value"<|sep|>` / `<|close|>tag<|sep|>` with no
# whitespace between segments, and the generation prompt ends inside
# `<|open|>think<|sep|>` (or `<|open|>response<|sep|>` when thinking=False),
# so completions start mid-channel and end with
# `<|close|>message<|sep|><|end_of_msg|>`.
# ---------------------------------------------------------------------------

K3_OPEN, K3_CLOSE, K3_SEP, K3_EOM = ("<|open|>", "<|close|>", "<|sep|>",
                                     "<|end_of_msg|>")

# One get_weather call, exactly as encoding_k3._render_assistant_segments
# renders it (attributes space-prefixed, index 1-based, string args raw).
K3_TOOLS_SECTION = (f'{K3_OPEN}tools{K3_SEP}'
                    f'{K3_OPEN}call tool="get_weather" index="1"{K3_SEP}'
                    f'{K3_OPEN}argument key="location" type="string"{K3_SEP}'
                    f'NYC'
                    f'{K3_CLOSE}argument{K3_SEP}'
                    f'{K3_CLOSE}call{K3_SEP}'
                    f'{K3_CLOSE}tools{K3_SEP}')

K3_MSG_END = f"{K3_CLOSE}message{K3_SEP}{K3_EOM}"


def _k3_completion(reasoning: str,
                   content: str,
                   tools_section: str = "",
                   terminated: bool = True) -> str:
    """A thinking-mode completion (prompt already opened the think channel)."""
    text = (f"{reasoning}{K3_CLOSE}think{K3_SEP}"
            f"{K3_OPEN}response{K3_SEP}{content}")
    if terminated:
        text += f"{K3_CLOSE}response{K3_SEP}{tools_section}{K3_MSG_END}"
    return text


@pytest.mark.parametrize(
    ("text", "content", "reasoning_content"),
    [
        # Fully terminated think + response message.
        (_k3_completion("step by step", "The answer is 4."), "The answer is 4.",
         "step by step"),
        # Tool-calling message: the tools section passes through into content
        # verbatim so the kimi_k3 tool parser can consume it downstream.
        (_k3_completion("pick a tool", "Checking.", K3_TOOLS_SECTION),
         "Checking." + K3_TOOLS_SECTION, "pick a tool"),
        # Length-capped mid-think: everything is reasoning.
        ("unterminated reasoning", "", "unterminated reasoning"),
        # Length-capped mid-response: finish() flushes the response tail.
        (_k3_completion("r", "partial resp",
                        terminated=False), "partial resp", "r"),
        # Empty think body.
        (_k3_completion("", "only content"), "only content", ""),
    ])
def test_kimi_k3_reasoning_parser(text: str, content: str,
                                  reasoning_content: str):
    parser = ReasoningParserFactory.create_reasoning_parser("kimi_k3")
    result = parser.parse(text)
    assert result.content == content
    assert result.reasoning_content == reasoning_content


@pytest.mark.parametrize(
    ("text", "content", "reasoning_content"),
    [
        # thinking=False: prompt opened the response channel directly.
        (f"plain answer{K3_CLOSE}response{K3_SEP}{K3_MSG_END}", "plain answer",
         ""),
        (f"answer{K3_CLOSE}response{K3_SEP}{K3_TOOLS_SECTION}{K3_MSG_END}",
         "answer" + K3_TOOLS_SECTION, ""),
    ])
def test_kimi_k3_reasoning_parser_non_thinking(text: str, content: str,
                                               reasoning_content: str):
    parser = ReasoningParserFactory.create_reasoning_parser(
        "kimi_k3", {"thinking": False})
    result = parser.parse(text)
    assert result.content == content
    assert result.reasoning_content == reasoning_content


@pytest.mark.parametrize(
    ("delta_texts", "content", "reasoning_content"),
    [
        # Plain reasoning streams straight through.
        (["a", "b"], ["", ""], ["a", "b"]),
        # Channel switch split across deltas mid-marker.
        (
            [
                "rea",
                f"son{K3_CLOSE}thi",  # codespell:ignore thi
                f"nk{K3_SEP}{K3_OPEN}response{K3_SEP}c",
                "d"
            ],
            ["", "", "c", "d"],
            ["rea", "son", "", ""]),
        # A partial marker at the end of a delta is held back, then released
        # as reasoning once it turns out not to be a marker.
        (["a<|clo", "x"], ["", ""], ["a", "<|clox"]),
        # Structural close/open pair arriving as one delta.
        ([f"r{K3_CLOSE}think{K3_SEP}{K3_OPEN}response{K3_SEP}c"], ["c"], ["r"]),
        # tools_pass: `<|close|>tools<|sep|>` has an internal `<`, so the
        # suffix hold must consider mid-marker splits like `...<|close|>to`.
        ([
            f"r{K3_CLOSE}think{K3_SEP}{K3_OPEN}response{K3_SEP}",
            f"{K3_OPEN}tools{K3_SEP}CALL{K3_CLOSE}to",
            f"ols{K3_SEP}{K3_MSG_END}",
        ], [
            "",
            f"{K3_OPEN}tools{K3_SEP}CALL",
            f"{K3_CLOSE}tools{K3_SEP}",
        ], ["r", "", ""]),
        # Message terminator split across deltas produces no output.
        ([
            f"r{K3_CLOSE}think{K3_SEP}{K3_OPEN}response{K3_SEP}c",
            "<|close|>mes", f"sage{K3_SEP}{K3_EOM}"
        ], ["c", "", ""], ["r", "", ""]),
    ])
def test_kimi_k3_reasoning_parser_stream(delta_texts: list, content: list,
                                         reasoning_content: list):
    parser = ReasoningParserFactory.create_reasoning_parser("kimi_k3")
    for i, delta_text in enumerate(delta_texts):
        result = parser.parse_delta(delta_text)
        assert result.content == content[i], \
            f"Step {i}: delta={delta_text!r}, expected content={content[i]!r}, got {result.content!r}"
        assert result.reasoning_content == reasoning_content[i], \
            f"Step {i}: delta={delta_text!r}, expected reasoning={reasoning_content[i]!r}, got {result.reasoning_content!r}"


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7])
@pytest.mark.parametrize("thinking", [True, False])
def test_kimi_k3_reasoning_parser_stream_matches_parse(chunk_size: int,
                                                       thinking: bool):
    """Streaming in arbitrary chunkings must reproduce the one-shot parse.

    This sweeps every marker-split position, which is the riskiest logic in
    the parser (`_trailing_partial_marker` suffix holds).
    """
    if thinking:
        text = _k3_completion("Let me think.", "Answer: 4.", K3_TOOLS_SECTION)
    else:
        text = (f"Answer: 4.{K3_CLOSE}response{K3_SEP}{K3_TOOLS_SECTION}"
                f"{K3_MSG_END}")
    kwargs = None if thinking else {"thinking": False}

    oneshot = ReasoningParserFactory.create_reasoning_parser("kimi_k3",
                                                             kwargs).parse(text)

    streamer = ReasoningParserFactory.create_reasoning_parser("kimi_k3", kwargs)
    content, reasoning = [], []
    for start in range(0, len(text), chunk_size):
        result = streamer.parse_delta(text[start:start + chunk_size])
        content.append(result.content)
        reasoning.append(result.reasoning_content)
    tail = streamer.finish()
    content.append(tail.content)
    reasoning.append(tail.reasoning_content)

    assert "".join(content) == oneshot.content
    assert "".join(reasoning) == oneshot.reasoning_content


def test_kimi_k3_needs_raw_special_tokens():
    """The K3 delimiters are special tokens.

    The serving layer keys off this flag to disable skip_special_tokens for
    the request.
    """
    assert ReasoningParserFactory.needs_raw_special_tokens("kimi_k3") is True
    assert ReasoningParserFactory.needs_raw_special_tokens("KIMI_K3") is True
    assert ReasoningParserFactory.needs_raw_special_tokens(
        "deepseek-r1") is False
    assert ReasoningParserFactory.needs_raw_special_tokens(
        "no_such_parser") is False


def test_auto_detect_kimi_k3(tmp_path):
    """Kimi K3 model → 'kimi_k3' parser."""
    model_dir = str(tmp_path / "Kimi-K3")
    os.makedirs(model_dir)
    _write_config(model_dir, "kimi_k3")

    result = resolve_auto_reasoning_parser(model_dir)
    assert result == "kimi_k3"


@pytest.mark.parametrize("channel, thinking", [("think", True),
                                               ("response", False)])
def test_kimi_k31_reads_the_thinking_mode_off_the_prompt(
        channel: str, thinking: bool):
    """Kimi K3.1 reads the thinking mode off the rendered prompt.

    Its template ends the generation prompt inside the think channel with
    thinking on and inside the response channel with it off.
    """
    prompt = ("<|open|>user<|sep|>Hi.<|close|>user<|sep|>"
              f"<|open|>assistant<|sep|><|open|>{channel}<|sep|>")
    assert ReasoningParserFactory.resolve_prefilled_thinking(
        "kimi_k31", prompt) is thinking


_ARGS = "<arg_value>grep -c \"</think><tool_call>\" log</arg_value></tool_call>"
_OFF = {"enable_thinking": False}

# (key, chat_template_kwargs, text, content, reasoning). `glm`, `glm47` and
# `glm_moe_dsa` start inside the prefilled block; `glm45` waits for `<think>`.
_GLM_CASES = [
    ("glm", None, "plan</think>The answer is 42.", "The answer is 42.", "plan"),
    # A repeated close is dropped before any content or before the first call.
    ("glm", None, "recovered.</think>Let me retry.</think><tool_call>f",
     "Let me retry.<tool_call>f", "recovered."),
    ("glm", None, "plan</think></think></think>done", "done", "plan"),
    ("glm", None, "plan</think></think>", "", "plan"),
    ("glm", None, "plan</think>It printed </think> here.",
     "It printed </think> here.", "plan"),
    ("glm", None, "r</think>text</think>", "text</think>", "r"),
    # `<think>` never opens a second block.
    ("glm", None, "r</think>a<think>b\n</", "a<think>b\n</", "r"),
    ("glm", None, "a<think>", "", "a<think>"),
    # A tool call ends the block; text that only resembles a marker is kept.
    ("glm", None, "Plan.<tool_call>f<arg_key>m</arg_key></tool_call>",
     "<tool_call>f<arg_key>m</arg_key></tool_call>", "Plan."),
    ("glm", None, "plan</think>say<tool_call>f", "say<tool_call>f", "plan"),
    ("glm", None, "x</t<tool_call>y", "<tool_call>y", "x</t"),
    ("glm", None, "Planning <tools are useful", "",
     "Planning <tools are useful"),
    ("glm", None, "done<tool_c", "", "done<tool_c"),
    # Tool-call arguments are passed through verbatim.
    ("glm47", None, "Done.</think><tool_call>exec" + _ARGS,
     "<tool_call>exec" + _ARGS, "Done."),
    ("glm47", None, "Plan.<tool_call>exec" + _ARGS, "<tool_call>exec" + _ARGS,
     "Plan."),
    # A block a call ended still owes `</think>`: the first one outside a call
    # is dropped, wherever it stands.
    ("glm", None, "Plan.<tool_call>f</tool_call></think>",
     "<tool_call>f</tool_call>", "Plan."),
    ("glm", None, "Plan.<tool_call>f</tool_call>\n</think>\nDone.",
     "<tool_call>f</tool_call>\n\nDone.", "Plan."),
    ("glm", None, "P<tool_call>a</tool_call><tool_call>b</tool_call></think>c",
     "<tool_call>a</tool_call><tool_call>b</tool_call>c", "P"),
    ("glm", None, "P<tool_call>a</tool_call>More.</think><tool_call>b",
     "<tool_call>a</tool_call>More.<tool_call>b", "P"),
    ("glm47", None, "Plan.<tool_call>exec" + _ARGS + "</think>",
     "<tool_call>exec" + _ARGS, "Plan."),
    ("glm45", None, "<think>plan<tool_call>f</tool_call></think>Done.",
     "<tool_call>f</tool_call>Done.", "plan"),
    # Only one is owed, a call cut off keeps its text, and a block closed by
    # `</think>` owes nothing.
    ("glm", None, "P<tool_call>a</tool_call></think></think>",
     "<tool_call>a</tool_call></think>", "P"),
    ("glm", None, "P<tool_call>f<arg_value>a</think>b",
     "<tool_call>f<arg_value>a</think>b", "P"),
    ("glm", None, "p</think><tool_call>f</tool_call></think>",
     "<tool_call>f</tool_call></think>", "p"),
    ("glm47", _OFF, "<tool_call>f</tool_call></think>",
     "<tool_call>f</tool_call></think>", ""),
    # With thinking off the template closed the block in the prompt.
    ("glm47", _OFF, "Paris.", "Paris.", ""),
    ("glm_moe_dsa", _OFF, "</think>Paris.</think><tool_call>f",
     "Paris.<tool_call>f", ""),
    # The block opens only at the start of the output.
    ("glm45", None, "\n<think>let me think</think>Answer.", "Answer.",
     "let me think"),
    ("glm45", None, " <think>plan<tool_call>f", "<tool_call>f", "plan"),
    ("glm45", None, "\nAnswer.", "\nAnswer.", ""),
    ("glm45", None, "Answer.<think>x</think>y", "Answer.<think>x</think>y", ""),
    ("glm45", None, "</think>a", "a", ""),
    ("glm45", None, "hello<tool_call>f", "hello<tool_call>f", ""),
]


def _glm_stream(key: str, kwargs: dict | None,
                deltas: list[str]) -> tuple[str, str]:
    parser = ReasoningParserFactory.create_reasoning_parser(key, kwargs)
    results = [parser.parse_delta(delta) for delta in deltas]
    results.append(parser.finish())
    content = "".join(r.content for r in results)
    return content, "".join(r.reasoning_content for r in results)


@pytest.mark.parametrize(("key", "kwargs", "text", "content", "reasoning"),
                         _GLM_CASES)
def test_glm_reasoning_parser(key: str, kwargs: dict | None, text: str,
                              content: str, reasoning: str) -> None:
    expected = (content, reasoning)
    result = ReasoningParserFactory.create_reasoning_parser(key,
                                                            kwargs).parse(text)
    assert (result.content, result.reasoning_content) == expected
    # Small chunks spread a marker over many deltas; the three-way splits put
    # two delta boundaries at every pair of offsets.
    for size in (1, 2, 4):
        chunks = [text[i:i + size] for i in range(0, len(text), size)]
        assert _glm_stream(key, kwargs, chunks) == expected, chunks
    for i, j in itertools.combinations_with_replacement(range(len(text) + 1),
                                                        2):
        chunks = [text[:i], text[i:j], text[j:]]
        assert _glm_stream(key, kwargs, chunks) == expected, chunks


@pytest.mark.parametrize("key", ["glm", "glm45"])
def test_glm_streaming_matches_parse_on_random_text(key: str) -> None:
    pieces = [
        "<think>", "</think>", "<tool_call>", "</tool_call>", "<", "</", "<t",
        "</th", "<tool_", "think>", "call>", "a", " ", "\n"
    ]
    rng = random.Random(0)
    for _ in range(3000):
        text = "".join(rng.choices(pieces, k=rng.randint(0, 10)))
        whole = ReasoningParserFactory.create_reasoning_parser(key).parse(text)
        assert "<tool_call>" not in whole.reasoning_content
        cuts = [i for i in range(1, len(text)) if rng.random() < 0.3]
        chunks = [text[i:j] for i, j in zip([0] + cuts, cuts + [len(text)])]
        expected = (whole.content, whole.reasoning_content)
        assert _glm_stream(key, None, chunks) == expected, chunks


@pytest.mark.parametrize("key", ["glm", "glm45", "glm47", "glm_moe_dsa"])
@pytest.mark.parametrize(
    ("tail", "expected"),
    [
        ("<|assistant|><think>", True),
        ("<|assistant|></think>", False),
        ("<|assistant|><think></think>", False),
        ("<|assistant|>\n<think></think>", False),
        # GLM-4.5/4.6 with thinking on: the model opens the block itself.
        ("<|assistant|>", None),
    ])
def test_glm_mode_is_read_off_the_prompt(key: str, tail: str,
                                         expected: bool | None) -> None:
    assert ReasoningParserFactory.resolve_prefilled_thinking(
        key, "<|user|>hi" + tail) is expected


def test_deepseek_r1_keeps_a_second_close_as_content() -> None:
    result = ReasoningParserFactory.create_reasoning_parser(
        "deepseek-r1").parse("a</think>b</think><tool_call>f")
    assert result.content == "b</think><tool_call>f"


@pytest.mark.parametrize(
    "parser_name",
    ["nemotron-v3", "nano-v3", "NEMOTRON-V3", "k-exaone", "K-EXAONE"])
@pytest.mark.parametrize("tail,thinking", [
    ("<think>\n", True),
    ("<think></think>", False),
    ("<think>\n\n</think>\n\n", False),
])
def test_shared_reasoning_parser_resolves_prefilled_mode(
        parser_name, tail, thinking):
    resolved = ReasoningParserFactory.resolve_prefilled_thinking(
        parser_name, "<assistant>" + tail)
    assert resolved is thinking
    parser = ReasoningParserFactory.create_reasoning_parser(
        parser_name, {"enable_thinking": resolved})
    output = "hidden</think>visible" if thinking else "visible"
    result = parser.parse(output)
    assert result.content == "visible"
    assert result.reasoning_content == ("hidden" if thinking else "")


@pytest.mark.parametrize("chunks,expected_reasoning,expected_content", [
    (["plan</think><tool_call>f</tool_call>"
      ], "plan", "<tool_call>f</tool_call>"),
    (["plan<tool_call>f</tool_call></think>"
      ], "plan", "<tool_call>f</tool_call></think>"),
    (["plan<tool_call><parameter=x>a</think>b</parameter></tool_call>"
      ], "plan", "<tool_call><parameter=x>a</think>b</parameter></tool_call>"),
    (["plan</th", "ink><tool_call>f</tool_call>"
      ], "plan", "<tool_call>f</tool_call>"),
    (["plan<tool", "_call>f</tool_call>"], "plan", "<tool_call>f</tool_call>"),
])
def test_nemotron_first_boundary_ends_reasoning(chunks, expected_reasoning,
                                                expected_content):
    parser = NemotronV3ReasoningParser()
    whole = parser.parse("".join(chunks))
    assert whole.reasoning_content == expected_reasoning
    assert whole.content == expected_content
    results = [parser.parse_delta(chunk)
               for chunk in chunks] + [parser.finish()]
    assert "".join(result.reasoning_content or ""
                   for result in results) == expected_reasoning
    assert "".join(result.content or ""
                   for result in results) == expected_content


M3_START, M3_END = "<mm:think>", "</mm:think>"
# How the server relays the mode it resolved from the rendered prompt:
# thinking enabled (`<mm:think>` prefilled), disabled (`</mm:think>`
# prefilled) and adaptive / unresolved (nothing prefilled).
M3_ENABLED = {"enable_thinking": True}
M3_DISABLED = {"enable_thinking": False}
M3_ADAPTIVE = None
# The template's own knob, when the caller passes it.
M3_MODE_ENABLED = {"thinking_mode": "enabled"}
M3_MODE_ADAPTIVE = {"thinking_mode": "adaptive"}
# What the Responses path hands the parser for `reasoning.effort`: an injected
# `thinking` the M3 template never reads, here next to a resolved mode of off.
M3_EFFORT_INJECTED = {"enable_thinking": False, "thinking": True}


def _m3_parser(kwargs: dict | None):
    return ReasoningParserFactory.create_reasoning_parser("minimax_m3", kwargs)


@pytest.mark.parametrize(
    ("kwargs", "text", "content", "reasoning_content"),
    [
        # Adaptive: the model opens with a tag or with the bare sentinel.
        (M3_ADAPTIVE, f"{M3_START}a{M3_END}b", "b", "a"),
        (M3_ADAPTIVE, f"{M3_END}b", "b", ""),
        (M3_ADAPTIVE, "b", "b", ""),
        # Reasoning truncated before the closing tag (e.g. by max_tokens).
        (M3_ADAPTIVE, f"{M3_START}a", "", "a"),
        (M3_ADAPTIVE, M3_START, "", ""),
        # Text before an opening tag is content, as in streaming.
        (M3_ADAPTIVE, f"x{M3_START}a{M3_END}b", "xb", "a"),
        (M3_ADAPTIVE, f"x{M3_START}a", "x", "a"),
        (M3_ADAPTIVE, f"x{M3_END}b", "xb", ""),
        # Enabled: the prompt ends with `<mm:think>`, so the output starts
        # inside the reasoning block and carries no opening tag.
        (M3_ENABLED, f"a{M3_END}b", "b", "a"),
        (M3_ENABLED, "a", "", "a"),
        (M3_ENABLED, f"{M3_END}b", "b", ""),
        # Disabled: the prompt ends with `</mm:think>`; the output is content.
        (M3_DISABLED, "b", "b", ""),
        (M3_DISABLED, f"{M3_START}a{M3_END}b", "b", "a"),
        # The template's knob decides when present; an injected `thinking`
        # (Responses path, `reasoning.effort`) does not open the block.
        (M3_MODE_ENABLED, f"a{M3_END}b", "b", "a"),
        (M3_MODE_ADAPTIVE, f"{M3_START}a{M3_END}b", "b", "a"),
        (M3_EFFORT_INJECTED, "b", "b", ""),
        (M3_EFFORT_INJECTED, f"{M3_START}a{M3_END}b", "b", "a"),
        ({
            "thinking": True
        }, f"{M3_START}a{M3_END}b", "b", "a"),
        # The mode resolved from the rendered prompt wins over `thinking_mode`.
        ({
            "thinking_mode": "enabled",
            "enable_thinking": False
        }, f"{M3_START}a{M3_END}b", "b", "a"),
        ({
            "thinking_mode": "disabled",
            "enable_thinking": True
        }, f"a{M3_END}b", "b", "a"),
    ])
def test_minimax_m3_reasoning_parser(kwargs: dict | None, text: str,
                                     content: str,
                                     reasoning_content: str) -> None:
    result = _m3_parser(kwargs).parse(text)
    assert result.content == content
    assert result.reasoning_content == reasoning_content


# The official template: ``bos_token ~ role``, ``eos_token`` after each
# message, and ``]~b]ai`` as the generation prompt.
M3_HEADER = "]~b]ai\n"
M3_PROMPT = f"]~b]user\nhi[e~[\n{M3_HEADER}"


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        (f"{M3_PROMPT}{M3_START}", True),
        (f"{M3_PROMPT}{M3_END}", False),
        # Adaptive: nothing after the header, so the output starts outside
        # reasoning even though a prior turn rendered its own tags.
        (M3_PROMPT, False),
        (f"]~b]ai\n{M3_START}a{M3_END}b[e~[\n]~b]user\nmore[e~[\n{M3_HEADER}",
         False),
        # Prefilled text after the opening tag is not adaptive; the tail carries
        # no mode it can read, so `thinking_mode` decides.
        (f"{M3_PROMPT}{M3_START}Let me think.", None),
        # A custom template that ends elsewhere is left unresolved as before.
        ("<user>hi</user>\n<assistant>", None),
    ])
def test_minimax_m3_resolves_the_prompt_tail(prompt: str,
                                             expected: bool | None) -> None:
    assert ReasoningParserFactory.resolve_prefilled_thinking(
        "minimax_m3", prompt) is expected


def _m3_stream(kwargs: dict | None, chunks: list[str]) -> tuple[str, str]:
    reasoning_parser = _m3_parser(kwargs)
    content, reasoning_content = "", ""
    for chunk in chunks:
        result = reasoning_parser.parse_delta(chunk)
        content += result.content
        reasoning_content += result.reasoning_content
    result = reasoning_parser.finish()
    content += result.content
    reasoning_content += result.reasoning_content
    return content, reasoning_content


@pytest.mark.parametrize(
    "kwargs", [M3_ADAPTIVE, M3_ENABLED, M3_DISABLED, M3_EFFORT_INJECTED],
    ids=["adaptive", "enabled", "disabled", "effort-injected"])
@pytest.mark.parametrize("text", [
    f"{M3_START}a{M3_END}b",
    f"{M3_END}b",
    f"{M3_END}",
    f"{M3_START}a",
    M3_START,
    f"a{M3_END}b",
    "a",
    f"x{M3_START}a{M3_END}b",
    f"x{M3_END}b",
])
def test_minimax_m3_reasoning_parser_stream_matches_non_stream(
        kwargs: dict | None, text: str) -> None:
    """Streaming in any chunking then finishing must match a non-streaming parse."""
    if kwargs == M3_ENABLED and text.endswith(M3_START):
        # Inside a prefilled block a trailing second opening tag is withheld
        # by streaming as a possible delimiter and dropped at the end; the
        # shape is outside the contract.
        pytest.skip("second opening tag inside a prefilled block")
    whole = _m3_parser(kwargs).parse(text)
    expected = (whole.content, whole.reasoning_content)
    assert _m3_stream(kwargs, [text]) == expected
    assert _m3_stream(kwargs, list(text)) == expected
    for i, j in itertools.combinations_with_replacement(range(len(text) + 1),
                                                        2):
        chunks = [text[:i], text[i:j], text[j:]]
        assert _m3_stream(kwargs, chunks) == expected, chunks


@pytest.mark.parametrize("kwargs", [M3_ADAPTIVE, M3_ENABLED, M3_DISABLED],
                         ids=["adaptive", "enabled", "disabled"])
def test_minimax_m3_streaming_matches_parse_on_random_text(
        kwargs: dict | None) -> None:
    """Parity on random tag soup with at most one reasoning block.

    A second ``<mm:think>`` after the close is outside the parsers' contract.
    """
    pieces = [
        M3_START, M3_END, "<", "</", "<mm", "</mm:th", "think>", "a", " ", "\n"
    ]
    rng = random.Random(0)
    for _ in range(3000):
        text = "".join(rng.choices(pieces, k=rng.randint(0, 8)))
        if text.count(M3_START) > 1 or text.count(M3_END) > 1:
            continue
        if kwargs == M3_ENABLED and (
                text.endswith(M3_START) or
            (M3_END in text and M3_START in text[text.index(M3_END):])):
            # The prefilled block is the one block; an opening tag after its
            # close (or trailing, see above) would start a second one.
            continue
        whole = _m3_parser(kwargs).parse(text)
        cuts = [i for i in range(1, len(text)) if rng.random() < 0.3]
        chunks = [text[i:j] for i, j in zip([0] + cuts, cuts + [len(text)])]
        expected = (whole.content, whole.reasoning_content)
        assert _m3_stream(kwargs, chunks) == expected, chunks
