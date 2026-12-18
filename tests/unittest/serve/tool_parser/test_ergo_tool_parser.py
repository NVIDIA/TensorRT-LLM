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
"""Tests for the Ergo control-token tool-call format."""

import json
import time

import pytest

from tensorrt_llm.llmapi.reasoning_parser import ReasoningParserFactory
from tensorrt_llm.serve.openai_protocol import ChatCompletionToolsParam, FunctionDefinition
from tensorrt_llm.serve.tool_parser.ergo_parser import ErgoToolParser
from tensorrt_llm.serve.tool_parser.tool_parser_factory import (
    MODEL_TYPE_TO_TOOL_PARSER,
    ToolParserFactory,
    resolve_auto_tool_parser,
)

pytestmark = pytest.mark.cpu_only

BOT, EOT = "<ctrl3>", "<ctrl4>"


def _call(name, **arguments) -> str:
    """One call as the model writes it: compact JSON between the two tokens."""
    payload = json.dumps({"name": name, "arguments": arguments}, separators=(",", ":"))
    return BOT + payload + EOT


WEATHER = _call("get_weather", city="Paris", unit="celsius")
SEARCH = _call("search_web", query="rain < 5 mm")

WEATHER_CALL = ("get_weather", {"city": "Paris", "unit": "celsius"})
SEARCH_CALL = ("search_web", {"query": "rain < 5 mm"})

# (text, content, calls as (name, arguments)).
REPLIES = [
    (WEATHER, "", [("get_weather", {"city": "Paris", "unit": "celsius"})]),
    (
        "Let me check." + WEATHER,
        "Let me check.",
        [("get_weather", {"city": "Paris", "unit": "celsius"})],
    ),
    (
        "Two lookups." + WEATHER + SEARCH,
        "Two lookups.",
        [
            ("get_weather", {"city": "Paris", "unit": "celsius"}),
            ("search_web", {"query": "rain < 5 mm"}),
        ],
    ),
    (_call("get_time"), "", [("get_time", {})]),
    ("It is 7 C and raining.", "It is 7 C and raining.", []),
    ("1 < 2", "1 < 2", []),
]


@pytest.fixture
def tools():
    def tool(name, **properties):
        parameters = {"type": "object", "properties": properties}
        return ChatCompletionToolsParam(
            type="function", function=FunctionDefinition(name=name, parameters=parameters)
        )

    return [
        tool("get_weather", city={"type": "string"}, unit={"type": "string"}),
        tool("search_web", query={"type": "string"}),
        tool("get_time"),
    ]


def _whole(text, tools) -> tuple[str, list]:
    result = ErgoToolParser().detect_and_parse(text, tools)
    return result.normal_text, [(call.name, json.loads(call.parameters)) for call in result.calls]


def _stream(increments, tools) -> tuple[ErgoToolParser, str, list]:
    """The parser after finish(), and the content and calls a client assembles.

    A call is (name, the arguments text it was sent).
    """
    parser = ErgoToolParser()
    results = [parser.parse_streaming_increment(piece, tools) for piece in increments]
    results.append(parser.finish(tools))
    names, arguments = {}, {}
    for result in results:
        for call in result.calls:
            if call.name:
                assert call.tool_index not in names, f"tool {call.tool_index} named twice"
                names[call.tool_index] = call.name
            if call.parameters:
                arguments[call.tool_index] = arguments.get(call.tool_index, "") + call.parameters
    calls = [
        (names.get(index), arguments.get(index, ""))
        for index in sorted(names.keys() | arguments.keys())
    ]
    return parser, "".join(result.normal_text for result in results), calls


def _streamed(increments, tools) -> tuple[str, list]:
    """The content and calls a client assembles from the increments and finish().

    Every call here is a complete one, so its arguments are sent whole: a call that is named
    and sent no arguments fails to load, a call without parameters included.
    """
    _, content, calls = _stream(increments, tools)
    return content, [(name, json.loads(arguments)) for name, arguments in calls]


def _pieces(text, size) -> list[str]:
    return [text[start : start + size] for start in range(0, len(text), size)]


@pytest.mark.parametrize(("text", "content", "calls"), REPLIES)
def test_whole_text(tools, text, content, calls) -> None:
    assert _whole(text, tools) == (content, calls)


@pytest.mark.parametrize(("text", "content", "calls"), REPLIES)
def test_stream_gives_the_whole_text_result_however_it_is_split(
    tools, text, content, calls
) -> None:
    assert _streamed([text], tools) == (content, calls)
    assert _streamed(list(text), tools) == (content, calls)
    for cut in range(len(text) + 1):
        assert _streamed([text[:cut], text[cut:]], tools) == (content, calls), cut


def test_generation_stopped_after_its_first_call_delivers_that_call_once(tools) -> None:
    """A request for one call a turn stops generating on the token that closes a frame.

    The output then ends on that token: the first call, whole, in both modes.
    """
    assert ErgoToolParser().single_call_stops == (EOT,)
    reply = "Two lookups." + WEATHER + SEARCH
    stopped = reply[: reply.index(EOT) + len(EOT)]
    expected = ("Two lookups.", [WEATHER_CALL])
    assert _whole(stopped, tools) == expected
    assert _streamed(list(stopped), tools) == expected
    for size in (3, 7):
        assert _streamed(_pieces(stopped, size), tools) == expected, size


def test_has_tool_call() -> None:
    parser = ErgoToolParser()
    assert parser.has_tool_call("text " + WEATHER)
    assert not parser.has_tool_call('{"name":"get_weather","arguments":{}}')


# Payloads that are not a call (not JSON, not an object, no string name): (payload, the reply around it).
NOT_CALLS = [
    "get_weather(city=Paris)",
    '["get_weather"]',
    '{"arguments":{"city":"Paris"}}',
    '{"name":7}',
    '{"name":"","arguments":{}}',
    "",
]


@pytest.mark.parametrize("payload", NOT_CALLS)
def test_a_payload_that_is_not_a_call_is_content(tools, payload) -> None:
    """The reply is never empty because its call did not parse, and the calls after it are read."""
    text = "Checking." + BOT + payload + EOT + SEARCH
    expected = ("Checking." + payload, [("search_web", {"query": "rain < 5 mm"})])
    assert _whole(text, tools) == expected
    assert _streamed([text], tools) == expected
    assert _streamed(list(text), tools) == expected
    for cut in range(len(text) + 1):
        assert _streamed([text[:cut], text[cut:]], tools) == expected, cut


# Values `json.loads` and the partial-JSON pass read and JSON cannot write back.
NOT_JSON_VALUES = ["NaN", "Infinity", "-Infinity", "1e400", "-1e400"]


@pytest.mark.parametrize("value", NOT_JSON_VALUES)
def test_a_payload_with_a_value_that_is_not_json_is_content(tools, value) -> None:
    payload = '{"name":"get_weather","arguments":{"city":"Paris","limit":' + value + "}}"
    text = "Checking." + BOT + payload + EOT + SEARCH
    expected = ("Checking." + payload, [SEARCH_CALL])
    assert _whole(text, tools) == expected
    # One increment brings the whole payload before a name is reported.
    assert _streamed([text], tools) == expected
    # So does one that brings the name and the value, with the close in the next.
    assert _streamed([text[: text.index(EOT)], text[text.index(EOT) :]], tools) == expected
    # In smaller pieces the name is reported before the value arrives. The value and what
    # follows it are not sent, the call ends at its close, and the call after it is read.
    for size in (1, 3, 7):
        _, content, calls = _stream(_pieces(text, size), tools)
        assert content == "Checking.", size
        assert [name for name, _ in calls] == ["get_weather", "search_web"], size
        assert '{"city": "Paris"'.startswith(calls[0][1]), (size, calls[0][1])
        assert json.loads(calls[1][1]) == {"query": "rain < 5 mm"}, size


@pytest.mark.parametrize("value", NOT_JSON_VALUES + ["[1e400]", '{"a":NaN}'])
def test_a_value_that_is_not_json_is_not_streamed_after_the_name(tools, value) -> None:
    """The name arrives in its own increment; nothing of the value reaches the client."""
    increments = [
        BOT + '{"name":"get_weather",',
        '"arguments":{"limit":' + value + "}}",
        EOT + SEARCH,
    ]
    _, content, calls = _stream(increments, tools)
    assert content == ""
    assert calls == [("get_weather", ""), ("search_web", '{"query": "rain < 5 mm"}')]


@pytest.mark.parametrize("value", ["1e3", "-0.5", "true", "false", "null", "[1e30, null]"])
def test_a_json_value_is_streamed_as_before(tools, value) -> None:
    text = BOT + '{"name":"get_weather","arguments":{"limit":' + value + "}}" + EOT + SEARCH
    expected = ("", [("get_weather", {"limit": json.loads(value)}), SEARCH_CALL])
    assert _whole(text, tools) == expected
    for size in (1, 3, 7):
        assert _streamed(_pieces(text, size), tools) == expected, size
    cut = text.index('"arguments"')
    assert (
        _streamed([text[:cut], text[cut : text.index(EOT)], text[text.index(EOT) :]], tools)
        == expected
    )


def test_the_text_of_a_value_that_is_not_json_is_an_argument_inside_a_string(tools) -> None:
    arguments = {"city": "NaN Infinity -Infinity 1e400 x", "unit": "1e400"}
    text = _call("get_weather", **arguments) + SEARCH
    expected = ("", [("get_weather", arguments), SEARCH_CALL])
    assert _whole(text, tools) == expected
    for size in (1, 2, 3, 7):
        assert _streamed(_pieces(text, size), tools) == expected, size


# Payloads that stream a name and then turn out not to be a call.
BROKEN_AFTER_THE_NAME = [
    '{"name":"get_weather","arguments":MALFORMED}',
    '{"name":"get_weather","arguments":{"city":"Paris"',
    '{"name":"get_weather","arguments":{"city":"Paris"},oops}',
    '{"name":"get_weather","arguments":{"city":"Paris"},"parameters":{"city":"Rome"}}',
]


@pytest.mark.parametrize("payload", BROKEN_AFTER_THE_NAME)
def test_a_call_that_breaks_after_its_name_was_streamed_ends_there(tools, payload) -> None:
    """The client keeps the name and the arguments so far, and the call after it is read."""
    text = "Checking." + BOT + payload + EOT + SEARCH
    for size in (1, 3, 7):
        parser, content, calls = _stream(_pieces(text, size), tools)
        assert content == "Checking.", size
        assert [name for name, _ in calls] == ["get_weather", "search_web"], size
        assert json.dumps({"city": "Paris"}).startswith(calls[0][1]), size
        assert json.loads(calls[1][1]) == {"query": "rain < 5 mm"}, size
        # Nothing is left held: finishing again releases nothing.
        again = parser.finish(tools)
        assert (again.normal_text, again.calls) == ("", []), size
    # One increment brings the whole payload before a name is reported, so it is content.
    assert _streamed([text], tools) == _whole(text, tools)
    assert _whole(text, tools) == ("Checking." + payload, [SEARCH_CALL])


def test_a_call_that_breaks_after_its_name_does_not_hold_back_the_text_after_it(tools) -> None:
    text = WEATHER + BOT + '{"name":"get_time","arguments":{"a":[1,' + EOT + " Done."
    for size in (1, 3, 7):
        parser, content, calls = _stream(_pieces(text, size), tools)
        assert content == " Done.", size
        assert [name for name, _ in calls] == ["get_weather", "get_time"], size
        assert json.loads(calls[0][1]) == {"city": "Paris", "unit": "celsius"}, size
        again = parser.finish(tools)
        assert (again.normal_text, again.calls) == ("", []), size


# Replies with text outside their calls: (text, content, calls as (name, arguments)).
TEXT_AROUND_CALLS = [
    ("A" + WEATHER + " done.", "A done.", [WEATHER_CALL]),
    ("A" + WEATHER + " then " + SEARCH + " done.", "A then  done.", [WEATHER_CALL, SEARCH_CALL]),
    ("A" + WEATHER + " then" + BOT + '{"na', 'A then{"na', [WEATHER_CALL]),
    (
        "A" + BOT + "not json" + EOT + " then " + WEATHER + " done.",
        "Anot json then  done.",
        [WEATHER_CALL],
    ),
    # Text that opens a JSON value after a call does not change how the call is read.
    (WEATHER + " see [b", " see [b", [WEATHER_CALL]),
    (WEATHER + BOT + '{"a":[1,' + EOT, '{"a":[1,', [WEATHER_CALL]),
    # A closing token without a call is dropped.
    ("A" + EOT + " b" + WEATHER + " c" + EOT + " d", "A b c d", [WEATHER_CALL]),
]


@pytest.mark.parametrize(("text", "content", "calls"), TEXT_AROUND_CALLS)
def test_text_outside_the_calls_is_content_in_both_modes(tools, text, content, calls) -> None:
    assert _whole(text, tools) == (content, calls)
    assert _streamed([text], tools) == (content, calls)
    for size in (1, 3, 7):
        assert _streamed(_pieces(text, size), tools) == (content, calls), size
    for cut in range(len(text) + 1):
        assert _streamed([text[:cut], text[cut:]], tools) == (content, calls), cut


QUOTED = "What does <ctrl3> mean?"

# Replies where a `<ctrl3>` follows a `<ctrl3>` before any `<ctrl4>`: (text, content, calls).
OPENED_AGAIN = [
    # A call follows the last `<ctrl3>`: the model abandoned what it wrote before it.
    (BOT + "oops" + WEATHER, "oops", [WEATHER_CALL]),
    ("A" + BOT + BOT + WEATHER + " done.", "A done.", [WEATHER_CALL]),
    (WEATHER + BOT + "x" + SEARCH, "x", [WEATHER_CALL, SEARCH_CALL]),
    (BOT + "x" + BOT + "y", "xy", []),
    # No call follows it: the payload is content as the model wrote it.
    (BOT + "x" + BOT + "not json" + EOT + WEATHER, "x" + BOT + "not json", [WEATHER_CALL]),
    # A string argument quotes `<ctrl3>`: the payload is a call as it stands.
    (
        "A" + _call("search_web", query=QUOTED) + WEATHER + " done.",
        "A done.",
        [("search_web", {"query": QUOTED}), WEATHER_CALL],
    ),
    (
        _call("search_web", query=BOT + BOT + "x" + BOT),
        "",
        [("search_web", {"query": BOT * 2 + "x" + BOT})],
    ),
    # The abandoned text quotes one and a call follows the last.
    (BOT + '{"a":"' + BOT + " b" + SEARCH, '{"a":" b', [SEARCH_CALL]),
]


@pytest.mark.parametrize(("text", "content", "calls"), OPENED_AGAIN)
def test_an_opening_token_inside_a_payload_restarts_it_only_before_a_call(
    tools, text, content, calls
) -> None:
    """Any other `<ctrl3>` inside a payload is part of it, so an argument may quote one."""
    assert _whole(text, tools) == (content, calls)
    for size in (1, 2, 3, 5, 8, len(text)):
        assert _streamed(_pieces(text, size), tools) == (content, calls), size


def test_a_call_opened_again_after_its_name_was_streamed_ends_there(tools) -> None:
    """The client keeps the name, and the call that follows gets the next index."""
    opened = BOT + '{"name":"get_weather","arguments":{"city":"Par'
    text = "Checking." + opened + SEARCH + " Done."
    for size in (1, 3, 7):
        parser, content, calls = _stream(_pieces(text, size), tools)
        assert content == "Checking. Done.", size
        assert [name for name, _ in calls] == ["get_weather", "search_web"], size
        assert json.dumps({"city": "Paris"}).startswith(calls[0][1]), size
        assert json.loads(calls[1][1]) == {"query": "rain < 5 mm"}, size
        again = parser.finish(tools)
        assert (again.normal_text, again.calls) == ("", []), size
    # One increment brings both opening tokens before a name is reported, so the text is content.
    assert _streamed([text], tools) == _whole(text, tools)
    assert _whole(text, tools) == ("Checking." + opened[len(BOT) :] + " Done.", [SEARCH_CALL])


def test_parse_time_is_linear_in_the_opening_tokens(tools) -> None:
    """Neither mode reads the reply again from each `<ctrl3>` that no `<ctrl4>` follows.

    A pattern that matched from each `<ctrl3>` took 3.6 s for 10,000 of them in a whole
    reply. A stream gave the base pass every open payload again and took 26 s for 4,000 that
    each carried a name.
    """
    start = time.perf_counter()
    assert _whole(BOT * 20000, tools) == ("", [])
    assert _whole(BOT * 20000 + WEATHER, tools) == ("", [WEATHER_CALL])
    assert _streamed([BOT] * 20000 + [WEATHER], tools) == ("", [WEATHER_CALL])
    named = BOT + '{"name":"get_weather","argu'
    _, content, calls = _stream([named] * 4000 + [SEARCH], tools)
    assert content == ""
    assert calls[:-1] == [("get_weather", "")]
    assert json.loads(calls[-1][1]) == {"query": "rain < 5 mm"}
    # A stream holds the payload from its first `<ctrl3>` on, and searches each increment once.
    quoted = [BOT + '{"name":"search_web","arguments":{"query":"'] + [BOT] * 20000 + ['"}}' + EOT]
    assert _streamed(quoted, tools) == ("", [("search_web", {"query": BOT * 20000})])
    assert time.perf_counter() - start < 5


def test_a_call_cut_off_before_its_close_is_content(tools) -> None:
    payload = '{"name":"get_weather","arguments":{"city":"Par'
    assert _whole("Checking." + BOT + payload, tools) == ("Checking." + payload, [])


def test_a_stream_cut_off_after_the_name_keeps_the_call(tools) -> None:
    """The name went to the client already, so the call stays a call.

    Nothing turns into content, and the arguments the client holds are the start of the ones
    the model wrote.
    """
    text = BOT + '{"name":"get_weather","arguments":{"city":"Par'
    written = '{"city": "Par'
    for increments in (list(text), [text]):
        _, content, calls = _stream(increments, tools)
        assert content == "", increments
        assert [name for name, _ in calls] == ["get_weather"], increments
        ((_, arguments),) = calls
        assert written.startswith(arguments), (increments, arguments)
    # Sent a character at a time, the arguments reach the client as they are written.
    _, _, ((_, arguments),) = _stream(list(text), tools)
    assert arguments.startswith('{"city": "P'), arguments


def test_parameters_key_is_read_as_arguments(tools) -> None:
    text = BOT + '{"name":"search_web","parameters":{"query":"x"}}' + EOT
    assert _whole(text, tools) == ("", [("search_web", {"query": "x"})])


def test_an_undefined_tool_is_reported_with_index_minus_one(tools) -> None:
    result = ErgoToolParser().detect_and_parse(_call("no_such_tool"), tools)
    assert [(call.name, call.tool_index) for call in result.calls] == [("no_such_tool", -1)]


def test_finish_releases_text_held_as_a_possible_marker(tools) -> None:
    """A `<` that ends an increment waits for the next one; none comes."""
    parser = ErgoToolParser()
    assert parser.parse_streaming_increment("if a <", tools).normal_text == "if a "
    assert parser.finish(tools).normal_text == "<"
    assert parser.finish(tools).normal_text == ""


def test_structure_info_frames_a_call_the_way_the_model_writes_it() -> None:
    info = ErgoToolParser().structure_info()("get_weather")
    assert info.trigger == BOT
    call = info.begin + '{"city":"Paris"}' + info.end
    assert call == _call("get_weather", city="Paris")


def test_factory_and_auto_resolution(tmp_path) -> None:
    assert isinstance(ToolParserFactory.create_tool_parser("ergo"), ErgoToolParser)
    assert ErgoToolParser.needs_raw_special_tokens
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "ergo"}))
    assert resolve_auto_tool_parser(str(tmp_path)) == MODEL_TYPE_TO_TOOL_PARSER["ergo"] == "ergo"


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("turn", "expected_content"),
    [
        (
            "The user wants the weather.<ctrl2>Let me check." + WEATHER + SEARCH + "<ctrl100>",
            "Let me check.",
        ),
        # Calls written before the block closes: the first frame ends the reasoning.
        ("The user wants the weather." + WEATHER + SEARCH + "<ctrl100>", ""),
        ("The user wants the weather." + WEATHER + "<ctrl2>" + SEARCH + "<ctrl100>", ""),
    ],
)
def test_a_turn_through_the_reasoning_parser_and_then_this_parser(
    tools, streaming, turn, expected_content
) -> None:
    """What the serving layer does with a raw turn: reasoning first, then the calls in its content."""
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser("ergo")
    if streaming:
        deltas = [turn[start : start + 7] for start in range(0, len(turn), 7)]
        parsed = [reasoning_parser.parse_delta(delta) for delta in deltas]
        parsed.append(reasoning_parser.finish())
        reasoning = "".join(result.reasoning_content for result in parsed)
        content, calls = _streamed([result.content for result in parsed], tools)
    else:
        result = reasoning_parser.parse(turn)
        reasoning = result.reasoning_content
        content, calls = _whole(result.content, tools)
    assert reasoning == "The user wants the weather."
    assert content == expected_content
    assert calls == [WEATHER_CALL, SEARCH_CALL]


@pytest.mark.parametrize(
    "pieces",
    [["0", ".", "000", "01"], ["1", "5"], ["-", "2", ".5e", "-3"], ["12", ".", "5"], ["0.00001"]],
)
def test_a_number_split_over_increments_reaches_the_client_whole(tools, pieces) -> None:
    """The base pass sends `0` for `0.000` and then only `e-05` for `0.00001`: the number waits."""
    increments = [BOT + '{"name":"get_time","arguments":{"offset":'] + pieces + ["}}" + EOT]
    content, calls = _streamed(increments, tools)
    assert content == ""
    assert calls == [("get_time", {"offset": json.loads("".join(pieces))})]


def test_a_long_digit_run_does_not_slow_the_increments_after_it(tools) -> None:
    """The number hold looks at the end of the open call only.

    Searching the whole call took over a second an increment once an argument held 20,000
    digits.
    """
    digits = "7" * 20000
    text = _call("get_weather", city=digits, unit="celsius") + SEARCH
    cut = text.index(digits) + len(digits)
    increments = [text[:cut]] + _pieces(text[cut:], 3)
    parser = ErgoToolParser()
    parser.parse_streaming_increment(increments[0], tools)
    for piece in increments[1:]:
        start = time.perf_counter()
        parser.parse_streaming_increment(piece, tools)
        assert time.perf_counter() - start < 0.5
    content, calls = _streamed(increments, tools)
    assert content == ""
    assert calls == [("get_weather", {"city": digits, "unit": "celsius"}), SEARCH_CALL]


def test_a_stream_cut_off_inside_a_number_keeps_the_arguments_before_it(tools) -> None:
    """The unfinished number is not sent: the client keeps the arguments streamed so far."""
    _, content, calls = _stream(
        [BOT + '{"name":"get_weather","arguments":{"city":"Paris","n":1', "2"], tools
    )
    assert content == ""
    assert [name for name, _ in calls] == ["get_weather"]
    assert "12" not in (calls[0][1] or "")


@pytest.mark.parametrize("streaming", [False, True])
def test_a_reasoning_marker_in_an_argument_stays_in_the_call(tools, streaming) -> None:
    """The reasoning parser leaves the text between `<ctrl3>` and `<ctrl4>` as written."""
    city = "a<ctrl1>b<ctrl2>c<eos>d<ctrl3>e"
    turn = "plan<ctrl2>" + _call("get_weather", city=city) + SEARCH + "<ctrl100>"
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser("ergo")
    if streaming:
        parsed = [reasoning_parser.parse_delta(delta) for delta in _pieces(turn, 7)]
        parsed.append(reasoning_parser.finish())
        reasoning = "".join(result.reasoning_content for result in parsed)
        content, calls = _streamed([result.content for result in parsed], tools)
    else:
        result = reasoning_parser.parse(turn)
        reasoning = result.reasoning_content
        content, calls = _whole(result.content, tools)
    assert (reasoning, content) == ("plan", "")
    assert calls == [("get_weather", {"city": city}), SEARCH_CALL]


def test_a_reasoning_marker_that_breaks_a_payload_is_not_removed(tools) -> None:
    """`1<ctrl2>2` is not the number 12, so the payload is not a call.

    The reasoning parser hands the payload over as the model wrote it.
    """
    payload = '{"name":"get_weather","arguments":{"limit":1<ctrl2>2}}'
    turn = "plan<ctrl2>" + BOT + payload + EOT + SEARCH + "<ctrl100>"
    result = ReasoningParserFactory.create_reasoning_parser("ergo").parse(turn)
    assert result.reasoning_content == "plan"
    assert _whole(result.content, tools) == (payload, [SEARCH_CALL])
    # Streamed, the name is reported before the payload breaks, so the call ends there.
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser("ergo")
    parsed = [reasoning_parser.parse_delta(delta) for delta in _pieces(turn, 7)]
    parsed.append(reasoning_parser.finish())
    _, content, calls = _stream([result.content for result in parsed], tools)
    assert content == ""
    assert [name for name, _ in calls] == ["get_weather", "search_web"]
    assert "12" not in calls[0][1]
