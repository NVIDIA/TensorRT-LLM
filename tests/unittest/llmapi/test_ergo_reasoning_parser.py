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
"""Tests for the Ergo control-token reasoning format."""

import json
import time

import pytest

from tensorrt_llm.llmapi.reasoning import (
    REASONING_PARSERS,
    ReasoningParserFactory,
    register_reasoning_parser,
    resolve_auto_reasoning_parser,
)
from tensorrt_llm.llmapi.reasoning.ergo import ErgoReasoningParser
from tensorrt_llm.llmapi.reasoning.registry import MODEL_TYPE_TO_REASONING_PARSER

pytestmark = pytest.mark.cpu_only

OPEN, CLOSE, END, EOS = "<ctrl1>", "<ctrl2>", "<ctrl100>", "<eos>"
CALL = '<ctrl3>{"name":"get_weather","arguments":{"city":"Paris"}}<ctrl4>'
# A call whose argument holds the text of the reasoning opener.
ARG_CALL = '<ctrl3>{"name":"get_weather","arguments":{"city":"a<ctrl1>b"}}<ctrl4>'
# A call whose argument holds the text of the reasoning close and of both turn ends.
MARKED_CALL = '<ctrl3>{"name":"echo","arguments":{"text":"a<ctrl2>b<eos>c<ctrl100>d"}}<ctrl4>'

# (model output, content, reasoning_content) with the reasoning block open in the prompt.
THINKING_CASES = [
    (f"17*20=340, +51.{CLOSE}391{END}", "391", "17*20=340, +51."),
    (f"{CLOSE}Hello.{END}", "Hello.", ""),
    (f"a{CLOSE}b{EOS}", "b", "a"),
    # A block cut off before its close stays reasoning.
    ("still thinking", "", "still thinking"),
    # By default, hide the turn-end marker and keep any following text.
    (f"a{CLOSE}b{END}c{CLOSE}d", "bcd", "a"),
    (f"t{CLOSE}The {EOS} token ends a text.{END}", "The  token ends a text.", "t"),
    (f"t{CLOSE}{END} closes a turn, {EOS} a text.{EOS}", " closes a turn,  a text.", "t"),
    (f"a{END}b{CLOSE}c{EOS}", "c", "ab"),
    # Tool-call frames stay in the content for the tool parser.
    (f"I'll call it.{CLOSE}{CALL}{END}", CALL, "I'll call it."),
    (f"plan{CLOSE}Sure.{CALL}{CALL}{END}", f"Sure.{CALL}{CALL}", "plan"),
    # A frame opened inside the block ends it: the frame and what follows are content.
    (f"plan{CALL}", CALL, "plan"),
    (f"plan{CALL}{END}", CALL, "plan"),
    (f"plan{CALL} done.{END}", f"{CALL} done.", "plan"),
    (f"plan{CALL}{CALL}{END}", f"{CALL}{CALL}", "plan"),
    (f"{CALL}{END}", CALL, ""),
    # The close the block still owed is dropped.
    (f"plan{CALL}{CLOSE}Sure.{END}", f"{CALL}Sure.", "plan"),
    # A block that opens again after content.
    (f"a{CLOSE}b{OPEN}c{CLOSE}d{END}", "bd", "ac"),
    # Inside a frame a `<ctrl1>` is the call's text: both calls reach the tool parser whole.
    (f"r{CLOSE}c{ARG_CALL}{CALL}{END}", f"c{ARG_CALL}{CALL}", "r"),
    (f"plan{ARG_CALL}{CLOSE}Sure.{END}", f"{ARG_CALL}Sure.", "plan"),
    # So is a `<ctrl2>` or a turn end: the tool parser gets the payload as the model wrote it,
    # in a string and where it breaks the JSON.
    (f"r{CLOSE}{MARKED_CALL}{END}", MARKED_CALL, "r"),
    (f"plan{MARKED_CALL}{OPEN}t{CLOSE}x", f"{MARKED_CALL}x", "plant"),
    (
        f'r{CLOSE}<ctrl3>{{"limit":1{CLOSE}2}}<ctrl4>{END}',
        f'<ctrl3>{{"limit":1{CLOSE}2}}<ctrl4>',
        "r",
    ),
    # A turn end that a frame without its close ends in closed the turn.
    (
        f'plan<ctrl3>{{"name":"f","arguments":{{"city":"Par{END}',
        '<ctrl3>{"name":"f","arguments":{"city":"Par',
        "plan",
    ),
    (f'r{CLOSE}<ctrl3>{{"a":"x{EOS}y{END}{EOS}', f'<ctrl3>{{"a":"x{EOS}y', "r"),
    # Held turn ends that frame text follows are released in the order they came.
    (f'r{CLOSE}<ctrl3>{{"a":"x{EOS}{END}{EOS}y{END}', f'<ctrl3>{{"a":"x{EOS}{END}{EOS}y', "r"),
    # Text that only looks like the start of a marker is text.
    (f"x <ctrl y < z{CLOSE}1 < 2{END}", "1 < 2", "x <ctrl y < z"),
]


def _make_parser(chat_template_kwargs=None, **kwargs) -> ErgoReasoningParser:
    return ReasoningParserFactory.create_reasoning_parser("ergo", chat_template_kwargs, **kwargs)


def _stream(parser, deltas) -> tuple[str, str]:
    """The (content, reasoning_content) a client assembles from the deltas and finish()."""
    results = [parser.parse_delta(delta) for delta in deltas] + [parser.finish()]
    return (
        "".join(result.content for result in results),
        "".join(result.reasoning_content for result in results),
    )


@pytest.mark.parametrize(("text", "content", "reasoning"), THINKING_CASES)
def test_whole_text(text: str, content: str, reasoning: str) -> None:
    result = _make_parser().parse(text)
    assert (result.content, result.reasoning_content) == (content, reasoning)


@pytest.mark.parametrize(("text", "content", "reasoning"), THINKING_CASES)
def test_stream_gives_the_whole_text_result_however_it_is_split(
    text: str, content: str, reasoning: str
) -> None:
    assert _stream(_make_parser(), list(text)) == (content, reasoning)
    # Pieces of 3 and 7 characters cut every marker into several deltas.
    for size in (3, 7):
        deltas = [text[start : start + size] for start in range(0, len(text), size)]
        assert _stream(_make_parser(), deltas) == (content, reasoning), size
    for cut in range(len(text) + 1):
        assert _stream(_make_parser(), [text[:cut], text[cut:]]) == (content, reasoning), cut


@pytest.mark.parametrize("enable_thinking", [True, None])
def test_output_starts_inside_the_reasoning_block(enable_thinking) -> None:
    kwargs = None if enable_thinking is None else {"enable_thinking": enable_thinking}
    result = _make_parser(kwargs).parse(f"thought{CLOSE}answer{END}")
    assert (result.content, result.reasoning_content) == ("answer", "thought")


def test_output_is_content_when_thinking_is_off() -> None:
    parser = _make_parser({"enable_thinking": False})
    result = parser.parse(f"391{END}")
    assert (result.content, result.reasoning_content) == ("391", "")
    assert _stream(_make_parser({"enable_thinking": False}), ["39", "1", END]) == ("391", "")


def test_a_frame_in_content_is_left_as_written_when_thinking_is_off() -> None:
    text = f"Sure.{CALL}{CALL}{END}"
    expected = (f"Sure.{CALL}{CALL}", "")
    result = _make_parser({"enable_thinking": False}).parse(text)
    assert (result.content, result.reasoning_content) == expected
    for size in (1, 3, 7):
        deltas = [text[start : start + size] for start in range(0, len(text), size)]
        assert _stream(_make_parser({"enable_thinking": False}), deltas) == expected, size


def test_the_thinking_key_alone_does_not_close_the_block() -> None:
    """The chat template reads `enable_thinking` only, so `thinking` leaves the block open."""
    result = _make_parser({"thinking": False}).parse(f"thought{CLOSE}answer{END}")
    assert (result.content, result.reasoning_content) == ("answer", "thought")


@pytest.mark.parametrize("marker", [EOS, END])
@pytest.mark.parametrize(
    ("before_end", "expected"),
    [
        ("thought", ("", "thought")),
        (f"thought{CLOSE}answer", ("answer", "thought")),
    ],
)
def test_ignore_eos_takes_only_the_first_turn(
    marker: str, before_end: str, expected: tuple[str, str]
) -> None:
    text = f"{before_end}{marker}{OPEN}later thought{CLOSE}later answer"
    parser = _make_parser(ignore_eos=True)
    result = parser.parse(text)
    assert (result.content, result.reasoning_content) == expected
    # A new whole-response parse resets the end state.
    result = parser.parse(f"next thought{CLOSE}next answer")
    assert (result.content, result.reasoning_content) == ("next answer", "next thought")
    for cut in range(len(text) + 1):
        assert _stream(_make_parser(ignore_eos=True), [text[:cut], text[cut:]]) == expected


def test_ignore_eos_keeps_marker_text_inside_a_completed_frame() -> None:
    text = f"thought{CLOSE}{MARKED_CALL}answer{END}discarded"
    expected = (f"{MARKED_CALL}answer", "thought")
    result = _make_parser(ignore_eos=True).parse(text)
    assert (result.content, result.reasoning_content) == expected
    assert _stream(_make_parser(ignore_eos=True), list(text)) == expected


def test_ignore_eos_does_not_change_parsers_without_opt_in() -> None:
    text = "<think>thought</think>answer"
    ordinary = ReasoningParserFactory.create_reasoning_parser("deepseek-r1")
    configured = ReasoningParserFactory.create_reasoning_parser("deepseek-r1", ignore_eos=True)
    assert configured.parse(text) == ordinary.parse(text)


def test_ignore_eos_preserves_external_ergo_constructors() -> None:
    with REASONING_PARSERS.isolated():

        @register_reasoning_parser("strict-ergo")
        class StrictErgo(ErgoReasoningParser):
            def __init__(self, *, chat_template_kwargs=None):
                super().__init__(chat_template_kwargs=chat_template_kwargs)

        @register_reasoning_parser("wrapped-strict-ergo")
        class WrappedStrictErgo(StrictErgo):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)

        @register_reasoning_parser("inherited-ergo")
        class InheritedErgo(ErgoReasoningParser):
            pass

        @register_reasoning_parser("wrapped-opted-in-ergo")
        class WrappedOptedInErgo(ErgoReasoningParser):
            accepts_ignore_eos = True

            def __init__(self, **kwargs):
                super().__init__(**kwargs)

        text = f"thought{CLOSE}answer{END}more"
        for parser_name, expected in [
            ("strict-ergo", "answermore"),
            ("wrapped-strict-ergo", "answermore"),
            ("inherited-ergo", "answer"),
            ("wrapped-opted-in-ergo", "answer"),
        ]:
            for value, content in [(None, "answermore"), (False, "answermore"), (True, expected)]:
                parser = ReasoningParserFactory.create_reasoning_parser(
                    parser_name, ignore_eos=value
                )
                result = parser.parse(text)
                assert (result.content, result.reasoning_content) == (content, "thought")


def test_parse_time_is_linear_in_the_turn_ends() -> None:
    """Check repeated markers and an unfinished frame."""
    start = time.perf_counter()
    result = _make_parser().parse(f"t{CLOSE}a" + EOS * 50_000)
    assert (result.content, result.reasoning_content) == ("a", "t")
    assert time.perf_counter() - start < 1.0
    # A stream inside a frame without its close holds them: each delta is scanned once.
    parser = _make_parser()
    start = time.perf_counter()
    parser.parse_delta(f't{CLOSE}<ctrl3>{{"a":"x')
    for _ in range(10_000):
        parser.parse_delta(EOS)
    assert time.perf_counter() - start < 1.0


def test_a_thinking_budget_is_refused() -> None:
    """A thinking budget is refused.

    A call opened inside the block would count against the budget and get the forced
    `<ctrl2>` in its arguments.
    """
    from tensorrt_llm.llmapi.thinking_budget import add_thinking_budget_logits_processor
    from tensorrt_llm.sampling_params import SamplingParams

    params = SamplingParams(thinking_token_budget=64)
    with pytest.raises(ValueError, match="ergo reasoning parser"):
        add_thinking_budget_logits_processor(params, reasoning_parser="ergo", tokenizer=object())
    assert params.logits_processor is None


def test_stream_holds_a_marker_split_over_two_deltas() -> None:
    parser = _make_parser()
    first = parser.parse_delta("abc<ct")
    assert (first.content, first.reasoning_content) == ("", "abc")
    second = parser.parse_delta("rl2>def")
    assert (second.content, second.reasoning_content) == ("def", "")


def test_finish_releases_a_tail_that_never_became_a_marker() -> None:
    parser = _make_parser()
    held = parser.parse_delta("abc<ctrl")
    assert (held.content, held.reasoning_content) == ("", "abc")
    rest = parser.finish()
    assert (rest.content, rest.reasoning_content) == ("", "<ctrl")
    again = parser.finish()
    assert (again.content, again.reasoning_content) == ("", "")


def test_parse_starts_from_the_initial_state_every_time() -> None:
    parser = _make_parser()
    for _ in range(2):
        result = parser.parse(f"a{CLOSE}b{END}")
        assert (result.content, result.reasoning_content) == ("b", "a")


def test_the_serving_layer_keeps_special_tokens_for_this_parser() -> None:
    assert ReasoningParserFactory.needs_raw_special_tokens("ergo")
    assert not ReasoningParserFactory.compacts_special_tokens("ergo")


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        (f"User<ctrl0>Hi{END}\nAssistant<ctrl0>{OPEN}", True),
        (f"User<ctrl0>Hi{END}\nAssistant<ctrl0>{OPEN}{CLOSE}", False),
        # An earlier assistant turn has both markers; only the tail counts.
        (f"Assistant<ctrl0>{OPEN}t{CLOSE}a{END}\nUser<ctrl0>Hi{END}\nAssistant<ctrl0>{OPEN}", True),
        (f"User<ctrl0>Hi{END}", None),
    ],
)
def test_mode_is_read_from_the_rendered_prompt(prompt: str, expected) -> None:
    assert ReasoningParserFactory.resolves_thinking_from_prompt("ergo")
    assert ReasoningParserFactory.resolve_prefilled_thinking("ergo", prompt) is expected


def test_auto_resolves_the_ergo_model_type(tmp_path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "ergo"}))
    name = resolve_auto_reasoning_parser(str(tmp_path))
    assert name == MODEL_TYPE_TO_REASONING_PARSER["ergo"] == "ergo"
    assert isinstance(ReasoningParserFactory.create_reasoning_parser(name), ErgoReasoningParser)
