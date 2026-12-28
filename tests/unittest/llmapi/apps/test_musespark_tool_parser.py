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
"""Tests for the MuseSpark <atem:function_calls> tool-call format."""

import json
import random
import time
from typing import Any

import pytest

from tensorrt_llm.llmapi.reasoning.musespark import MuseSparkReasoningParser
from tensorrt_llm.serve.openai_protocol import ChatCompletionToolsParam, FunctionDefinition
from tensorrt_llm.serve.parsers.tool.core_types import StreamingParseResult
from tensorrt_llm.serve.parsers.tool.musespark_parser import MuseSparkToolParser, _BlockScan

pytestmark = pytest.mark.cpu_only

MS_S, MS_M, MS_EOM, MS_EOT = "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"


def musespark_block(*invokes):
    return "<atem:function_calls>\n" + "".join(invokes) + "</atem:function_calls>"


def musespark_invoke(name, **params):
    body = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in params.items())
    return f'<atem:invoke name="{name}">\n{body}</atem:invoke>\n'


MS_WEATHER = musespark_block(musespark_invoke("get_weather", city="Paris", days="3", metric="true"))
MS_TIME = musespark_block(musespark_invoke("get_time", tz="UTC"))


def musespark_strict_call(name: str, arguments: dict) -> str:
    """A call in the strict-tools form: a bare JSON body between `structure_info` begin and end."""
    info = MuseSparkToolParser().structure_info()(name)
    return f" to={name}{MS_M}{info.begin}{json.dumps(arguments)}{info.end}{MS_EOT}"


MS_STRICT_WEATHER = MuseSparkToolParser().structure_info()("get_weather")
MS_STRICT_TIME = MuseSparkToolParser().structure_info()("get_time")
MS_DONE = f"{MS_EOM}{MS_S}assistant to=user{MS_M}Done.{MS_EOT}"

# String arguments that quote the block markup.
MS_BLOCK_MARKUP_VALUES = [
    "<atem:invoke name=example>",
    "x</atem:invoke>y",
    "a</atem:function_calls>b",
    'say "</atem:invoke>" and \\ </atem:function_calls>',
    "<atem:parameter name=x>1</atem:parameter>",
]
# A string argument that quotes the message framing. When the reasoning parser runs, it
# reads the framing first, so this value reaches the tool parser only without it.
MS_FRAMING_VALUE = f"see to=self{MS_M}x{MS_EOM}y"
MS_MARKUP_VALUES = [*MS_BLOCK_MARKUP_VALUES, MS_FRAMING_VALUE]
# An XML-parameter call whose value quotes the message framing.
MS_FRAMING_IN_XML_TEXT = (
    f" to=get_weather{MS_M}"
    + musespark_block(musespark_invoke("get_weather", code=MS_FRAMING_VALUE))
    + MS_EOT
)

# Strict-tools calls whose JSON string does not close, then the answer: (text, answer).
MS_UNCLOSED_STRING_TEXTS = {
    "raw_newline": (
        f" to=get_weather{MS_M}{MS_STRICT_WEATHER.begin}"
        + '{"code": "abc}'
        + f"{MS_STRICT_WEATHER.end}{MS_DONE}",
        "Done.",
    ),
    "escaped_newline": (
        f" to=get_weather{MS_M}{MS_STRICT_WEATHER.begin}"
        + '{"code": "abc\\'
        + f"\n</atem:invoke></atem:function_calls>{MS_DONE}",
        "Done.",
    ),
    "newline_in_answer": (
        f" to=get_weather{MS_M}{MS_STRICT_WEATHER.begin}"
        + '{"code": "abc</atem:invoke></atem:function_calls>'
        + f"{MS_EOM}{MS_S}assistant to=user{MS_M}Done.\nBye.{MS_EOT}",
        "Done.\nBye.",
    ),
}

# A block that has no `</atem:function_calls>`, then a private message and the answer.
_MS_OPEN_BLOCK = f" to=get_weather{MS_M}<atem:function_calls>\n" + musespark_invoke(
    "get_weather", city="Paris"
)
_MS_SECRET = f"{MS_S}assistant to=self{MS_M}" + musespark_block(
    musespark_invoke("secret", plan="x")
)
# The same block, with a value that quotes `</atem:invoke>`: the value ends there.
_MS_OPEN_BLOCK_QUOTING_END = (
    f' to=get_weather{MS_M}<atem:function_calls>\n<atem:invoke name="get_weather">\n'
    '<atem:parameter name="city">Paris</atem:parameter>\n'
    '<atem:parameter name="code">a</atem:invoke>b</atem:parameter>\n</atem:invoke>\n'
)
# The same block, and its invoke has no `</atem:invoke>` either.
_MS_OPEN_INVOKE = (
    f' to=get_weather{MS_M}<atem:function_calls>\n<atem:invoke name="get_weather">\n'
    '<atem:parameter name="city">Paris</atem:parameter>\n'
)
_MS_OPEN_JSON_INVOKE = f" to=get_weather{MS_M}{MS_STRICT_WEATHER.begin}" + '{"city": "Paris"}'
MS_UNCLOSED_BLOCK_TEXTS = {
    "eom": f"{_MS_OPEN_BLOCK}{MS_EOM}{_MS_SECRET}{MS_DONE}",
    "no_eom": f"{_MS_OPEN_BLOCK}{_MS_SECRET}{MS_DONE}",
    "quoted_closer": f"{_MS_OPEN_BLOCK}{MS_EOM}{MS_S}assistant to=self{MS_M}"
    f"I keep </atem:function_calls> and secret plans{MS_DONE}",
    "quoted_invoke_end": f"{_MS_OPEN_BLOCK_QUOTING_END}{MS_EOM}{_MS_SECRET}{MS_DONE}",
    "text_before_eom": f"{_MS_OPEN_BLOCK}note{MS_EOM}{_MS_SECRET}{MS_DONE}",
    "open_invoke": f"{_MS_OPEN_INVOKE}{MS_EOM}{_MS_SECRET}{MS_DONE}",
    "open_invoke_no_eom": f"{_MS_OPEN_INVOKE}{_MS_SECRET}{MS_DONE}",
    "open_invoke_private_text": f"{_MS_OPEN_INVOKE}{MS_EOM}{MS_S}assistant to=self{MS_M}"
    f"secret plans{MS_DONE}",
    "open_json_invoke": f"{_MS_OPEN_JSON_INVOKE}{MS_EOM}{_MS_SECRET}{MS_DONE}",
    "spaces_before_recipient": f"{_MS_OPEN_BLOCK}{MS_EOM}"
    + _MS_SECRET.replace("assistant to=", "assistant  to=")
    + MS_DONE,
}

# Opening tags that a stream can split: (text, the text that the first delta ends with, calls).
_MS_PARIS = '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n'
MS_SPLIT_TAG_TEXTS = {
    "name_not_arrived": (
        f" to=get_weather{MS_M}<atem:function_calls>\n"
        f'<atem:invoke name="get_weather">\n{_MS_PARIS}</atem:function_calls>{MS_EOT}',
        "<atem:invoke na",
        [(0, "get_weather", {"city": "Paris"})],
    ),
    "lt_in_attribute": (
        f' to=get_weather{MS_M}<atem:function_calls>\n<atem:invoke name="get_weather"'
        f' note="temp < 10">\n{_MS_PARIS}</atem:function_calls>{MS_EOT}',
        "temp <",
        [(0, "get_weather", {"city": "Paris"})],
    ),
    "opener_in_attribute": (
        f' to=get_weather{MS_M}<atem:function_calls>\n<atem:invoke name="get_weather"'
        f' note="see <atem:invoke">\n{_MS_PARIS}</atem:function_calls>{MS_EOT}',
        "see <atem:invoke",
        [(0, "get_weather", {"city": "Paris"})],
    ),
    "invoke_after_json_body": (
        f" to=get_weather{MS_M}{MS_STRICT_WEATHER.begin}"
        '{"days":2}<atem:invoke name="get_time"><atem:parameter name="tz">UTC</atem:parameter>'
        f"</atem:invoke>\n</atem:function_calls>{MS_EOT}",
        '{"days":2}<atem:invoke name="',
        [(0, "get_weather", {"days": 2}), (1, "get_time", {"tz": "UTC"})],
    ),
}


def _musespark_quoting_end(after_closer: str) -> str:
    """A call whose `code` value quotes `</atem:invoke>` and `after_closer`, then the answer."""
    return (
        f' to=get_weather{MS_M}<atem:function_calls>\n<atem:invoke name="get_weather">\n'
        '<atem:parameter name="city">Paris</atem:parameter>\n'
        f'<atem:parameter name="code">a</atem:invoke>{after_closer}c</atem:parameter>\n'
        f"</atem:invoke>\n</atem:function_calls>{MS_DONE}"
    )


# XML-parameter values that quote `</atem:invoke>`, and then an end of a message that no
# message header follows or a whole header.
MS_QUOTED_END_TEXTS = {
    "text_before_end": _musespark_quoting_end(f"b{MS_EOM}"),
    "end": _musespark_quoting_end(MS_EOM),
    "space_before_end": _musespark_quoting_end(f" {MS_EOM}"),
    "eot": _musespark_quoting_end(MS_EOT),
    "start": _musespark_quoting_end(MS_S),
    "header": _musespark_quoting_end(f"{MS_S}assistant to=get_time{MS_M}"),
}
# Ends of a message that no message header follows, outside the values: after a parameter
# and after an invoke.
MS_STRAY_END_TEXTS = {
    "after_parameter": (
        f' to=get_weather{MS_M}<atem:function_calls>\n<atem:invoke name="get_weather">\n'
        f'<atem:parameter name="city">Paris</atem:parameter>\n{MS_EOM}\n</atem:invoke>\n'
        f"</atem:function_calls>{MS_DONE}"
    ),
    "after_invoke": f" to=get_weather{MS_M}<atem:function_calls>\n"
    + musespark_invoke("get_weather", city="Paris")
    + f"{MS_S}\n</atem:function_calls>{MS_DONE}",
}
# XML-parameter values that quote an end of a message that no message header follows.
MS_MESSAGE_END_VALUES = [
    f"a{MS_EOM}b",
    f"a{MS_EOT}",
    f"a{MS_S}b",
    f"a{MS_EOM}{MS_S}b",
    f"a{MS_EOM}{MS_S}assistant b",
]
# XML-parameter values that quote a whole message header, with or without an end before it.
MS_HEADER_VALUES = [
    f"a{MS_S}assistant to=get_time{MS_M}b",
    f"a{MS_EOM}{MS_S}assistant to=user{MS_M}b",
    f"a{MS_EOT}{MS_S}assistant to=self{MS_M}b",
    f"a{MS_S}assistant{MS_M}b",
]


def musespark_xml_code_call(value: str) -> str:
    """A call whose XML-parameter `code` value is `value`, then the answer."""
    return (
        f" to=get_weather{MS_M}"
        + musespark_block(musespark_invoke("get_weather", code=value))
        + MS_DONE
    )


def musespark_xml_parameter_call(attributes: str, value: str) -> str:
    """A call with one parameter, `<atem:parameter {attributes}>{value}`, then the answer."""
    return (
        f' to=get_weather{MS_M}<atem:function_calls>\n<atem:invoke name="get_weather">\n'
        f"<atem:parameter {attributes}>{value}</atem:parameter>\n</atem:invoke>\n"
        f"</atem:function_calls>{MS_DONE}"
    )


# Opening tags that quote a parameter end or a header, and the arguments that they give: (text,
# arguments). A quoted name runs to its closing quote, and the opening tag ends at the first `>`
# after the name. Thus the parameter end there does not close the value.
_MS_HEADER = f"{MS_S}assistant to=get_time{MS_M}"
MS_OPENING_TAG_TEXTS = {
    "end_in_double_quoted_name": (
        musespark_xml_parameter_call('name="key</atem:parameter>"', f"a{_MS_HEADER}b"),
        {"key</atem:parameter>": f"a{_MS_HEADER}b"},
    ),
    "gt_and_end_in_double_quoted_name": (
        musespark_xml_parameter_call('name="k>v</atem:parameter>"', f"a{_MS_HEADER}b"),
        {"k>v</atem:parameter>": f"a{_MS_HEADER}b"},
    ),
    "gt_and_end_in_single_quoted_name": (
        musespark_xml_parameter_call("name='k>v</atem:parameter>'", f"a{_MS_HEADER}b"),
        {"k>v</atem:parameter>": f"a{_MS_HEADER}b"},
    ),
    "header_in_quoted_name": (
        musespark_xml_parameter_call(f'name="a{_MS_HEADER}b"', "v"),
        {f"a{_MS_HEADER}b": "v"},
    ),
    "end_in_attribute": (
        musespark_xml_parameter_call('name="key" note="</atem:parameter>"', f"a{_MS_HEADER}b"),
        {"key": f'">a{_MS_HEADER}b'},
    ),
    "end_in_attribute_after_unquoted_name": (
        musespark_xml_parameter_call('name=key note="</atem:parameter>"', f"a{_MS_HEADER}b"),
        {"key": f'">a{_MS_HEADER}b'},
    ),
    # The `>` of `<|start|>` ends the tag.
    "header_in_attribute": (
        musespark_xml_parameter_call(f'name="key" note="{_MS_HEADER}"', "v"),
        {"key": f'assistant to=get_time{MS_M}">v'},
    ),
}


# An XML-parameter call with an odd quote in a value, both closers on its line, then the answer.
MS_ODD_QUOTE_TEXT = (
    f' to=get_weather{MS_M}<atem:function_calls>\n<atem:invoke name="get_weather">\n'
    '<atem:parameter name="code">say "hi</atem:parameter></atem:invoke></atem:function_calls>'
    f"{MS_DONE}"
)


@pytest.fixture
def musespark_sample_tools():
    return [
        ChatCompletionToolsParam(
            function=FunctionDefinition(
                name="get_weather",
                parameters={
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                        "metric": {"type": "boolean"},
                        "opts": {"type": "object"},
                        "code": {"type": "string"},
                    },
                },
            )
        ),
        ChatCompletionToolsParam(
            function=FunctionDefinition(
                name="get_time", parameters={"type": "object", "properties": {}}
            )
        ),
    ]


@pytest.fixture
def musespark_parser():
    return MuseSparkToolParser()


def musespark_calls_as_dicts(calls):
    return [(c.tool_index, c.name, json.loads(c.parameters)) for c in calls]


def musespark_join_stream(results):
    """Join streamed results into (normal_text, [(idx, name, args_json)]).

    Each call must send its name once, with empty parameters, before its arguments.
    """
    names, args = {}, {}
    for r in results:
        for c in r.calls:
            if c.name is not None:
                assert c.tool_index not in names, "name sent twice"
                names[c.tool_index] = c.name
                assert c.parameters == ""
            else:
                assert c.tool_index in names, "arguments before name"
                args[c.tool_index] = args.get(c.tool_index, "") + c.parameters
    assembled = [(i, names[i], args.get(i, "")) for i in sorted(names)]
    return "".join(r.normal_text for r in results), assembled


def musespark_stream_chunks(musespark_parser, tools, text, chunks):
    """Feed `text` in chunks; return (normal_text, [(idx, name, args_json)])."""
    pos = 0
    results = []
    for n in chunks:
        results.append(musespark_parser.parse_streaming_increment(text[pos : pos + n], tools))
        pos += n
    if pos < len(text):
        results.append(musespark_parser.parse_streaming_increment(text[pos:], tools))
    results.append(musespark_parser.finish(tools))
    return musespark_join_stream(results)


# ------------------------------------------------------------- has_tool_call
def test_musespark_has_tool_call(musespark_parser):
    assert musespark_parser.has_tool_call(f" to=get_weather{MS_M}{MS_WEATHER}")
    assert musespark_parser.has_tool_call(MS_WEATHER)
    assert not musespark_parser.has_tool_call("just text")
    assert not musespark_parser.has_tool_call('<atem:invoke name="x">')


def test_musespark_flags(musespark_parser):
    assert MuseSparkToolParser.needs_raw_special_tokens is True
    assert musespark_parser.supports_structural_tag() is True
    info = musespark_parser.structure_info()("get_weather")
    assert info.begin.startswith("<atem:function_calls>")
    assert 'name="get_weather"' in info.begin
    assert info.end.endswith("</atem:function_calls>")
    assert info.trigger == "<atem:function_calls>"


# ---------------------------------------------------------- detect_and_parse
def test_musespark_detect_and_parse_no_tool_call(musespark_parser, musespark_sample_tools):
    r = musespark_parser.detect_and_parse("The weather is nice.", musespark_sample_tools)
    assert r == StreamingParseResult(normal_text="The weather is nice.")


def test_musespark_detect_and_parse_single_with_schema(musespark_parser, musespark_sample_tools):
    text = f" to=get_weather{MS_M}{MS_WEATHER}"
    r = musespark_parser.detect_and_parse(text, musespark_sample_tools)
    assert r.normal_text == ""
    assert musespark_calls_as_dicts(r.calls) == [
        (0, "get_weather", {"city": "Paris", "days": 3, "metric": True})
    ]


def test_musespark_detect_and_parse_without_schema_matches_reference_typing(musespark_parser):
    # Reference: json.loads else raw string; no schema consultation.
    text = musespark_block(
        musespark_invoke("f", a="123", b="true", c="null", d="x y", e='"q"', f="1e3")
    )
    r = musespark_parser.detect_and_parse(text, [])
    assert musespark_calls_as_dicts(r.calls) == [
        (0, "f", {"a": 123, "b": True, "c": None, "d": "x y", "e": "q", "f": 1000.0})
    ]


def test_musespark_declared_string_is_never_retyped(musespark_parser, musespark_sample_tools):
    text = musespark_block(musespark_invoke("get_weather", city="123", code='"q"'))
    r = musespark_parser.detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == [(0, "get_weather", {"city": "123", "code": '"q"'})]


def _musespark_page_tools(cursor_schema):
    return [
        ChatCompletionToolsParam(
            function=FunctionDefinition(
                name="page",
                parameters={
                    "type": "object",
                    "properties": {"cursor": cursor_schema, "label": {"type": "string"}},
                },
            )
        )
    ]


@pytest.mark.parametrize(
    "cursor_schema",
    [
        {"type": ["string", "null"]},
        {"anyOf": [{"type": "string"}, {"type": "null"}]},
        {"oneOf": [{"type": "string"}, {"type": "null"}]},
    ],
    ids=["type_list", "any_of", "one_of"],
)
def test_musespark_nullable_string_reads_bare_null_as_none(cursor_schema):
    """The template writes a `None` argument as a bare `null`.

    A string parameter that admits `null` reads it back as `None`; a plain
    string parameter keeps the text, and any other text stays a string.
    """
    tools = _musespark_page_tools(cursor_schema)
    expected = [
        ("null", "null", {"cursor": None, "label": "null"}),
        ("None", "x", {"cursor": "None", "label": "x"}),
        ('"null"', "x", {"cursor": '"null"', "label": "x"}),
    ]
    for cursor, label, arguments in expected:
        text = musespark_block(musespark_invoke("page", cursor=cursor, label=label))
        whole = MuseSparkToolParser().detect_and_parse(text, tools)
        assert musespark_calls_as_dicts(whole.calls) == [(0, "page", arguments)]
        _, streamed = musespark_stream_chunks(
            MuseSparkToolParser(), tools, text, [5] * (len(text) // 5)
        )
        assert [(i, n, json.loads(a)) for i, n, a in streamed] == [(0, "page", arguments)]


def test_musespark_resolves_local_json_schema_refs():
    """Local `$ref` schemas resolve against the tool's root parameters schema."""
    tools = [
        ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="page",
                description="Fetch a page.",
                parameters={
                    "type": "object",
                    "$defs": {
                        "Mode": {"enum": ["1", "2"]},
                        "Null": {"type": "null"},
                        "NullableCursor": {
                            "anyOf": [
                                {"$ref": "#/$defs/Loop"},
                                {"type": "string"},
                                {"$ref": "#/$defs/Null"},
                            ]
                        },
                        "NullableCursorReversed": {
                            "anyOf": [
                                {"$ref": "#/$defs/Null"},
                                {"type": "string"},
                                {"$ref": "#/$defs/Loop"},
                            ]
                        },
                        "AllOfCursor": {"allOf": [{"type": ["string", "null"]}, {"minLength": 2}]},
                        "AllOfRestrictedCursor": {
                            "allOf": [{"type": ["string", "null"]}, {"type": "string"}]
                        },
                        "OneOfAmbiguousNull": {
                            "type": ["string", "null"],
                            "oneOf": [
                                {"allOf": [{"type": ["string", "null"]}]},
                                {"const": None},
                            ],
                        },
                        "OneOfNegatedNull": {
                            "type": ["string", "null"],
                            "oneOf": [
                                {"type": "null"},
                                {"not": {"type": "null"}},
                            ],
                        },
                        "OneOfConditionalNull": {
                            "type": ["string", "null"],
                            "oneOf": [
                                {"type": "null"},
                                {
                                    "if": {"type": "string"},
                                    "then": {"pattern": "^[0-9]+$"},
                                    "else": False,
                                },
                            ],
                        },
                        "Loop": {"$ref": "#/$defs/Loop"},
                    },
                    "definitions": {
                        "Label": {"type": "string"},
                    },
                    "properties": {
                        "mode": {"$ref": "#/$defs/Mode"},
                        "label": {"$ref": "#/definitions/Label"},
                        "cursor": {"$ref": "#/$defs/NullableCursor"},
                        "cursor_reversed": {"$ref": "#/$defs/NullableCursorReversed"},
                        "restricted_cursor": {
                            "type": "string",
                            "$ref": "#/$defs/NullableCursor",
                        },
                        "allof_cursor": {"$ref": "#/$defs/AllOfCursor"},
                        "allof_restricted": {"$ref": "#/$defs/AllOfRestrictedCursor"},
                        "oneof_ambiguous": {"$ref": "#/$defs/OneOfAmbiguousNull"},
                        "oneof_negated": {"$ref": "#/$defs/OneOfNegatedNull"},
                        "oneof_conditional": {"$ref": "#/$defs/OneOfConditionalNull"},
                        "cyclic": {"$ref": "#/$defs/Loop"},
                    },
                },
            ),
        )
    ]
    text = musespark_block(
        musespark_invoke(
            "page",
            mode="1",
            label="true",
            cursor="null",
            cursor_reversed="null",
            restricted_cursor="null",
            allof_cursor="null",
            allof_restricted="null",
            oneof_ambiguous="null",
            oneof_negated="null",
            oneof_conditional="null",
            cyclic="123",
        )
    )
    expected = [
        (
            0,
            "page",
            {
                "mode": "1",
                "label": "true",
                "cursor": None,
                "cursor_reversed": None,
                "restricted_cursor": "null",
                "allof_cursor": None,
                "allof_restricted": "null",
                "oneof_ambiguous": "null",
                "oneof_negated": None,
                "oneof_conditional": None,
                "cyclic": 123,
            },
        )
    ]

    whole = MuseSparkToolParser().detect_and_parse(text, tools)
    assert musespark_calls_as_dicts(whole.calls) == expected

    _, streamed = musespark_stream_chunks(
        MuseSparkToolParser(), tools, text, [5] * (len(text) // 5)
    )
    assert [(i, n, json.loads(a)) for i, n, a in streamed] == expected

    # Order-independent memoization across wide anyOf/allOf graphs (1,024+ refs)
    # and mixed deep/shallow references to the same $defs target.
    for null_first in (True, False):
        refs = [{"$ref": f"#/$defs/c{i}"} for i in range(1024)]
        budget_defs: dict[str, Any] = {
            "choices": {
                "anyOf": ([{"type": "null"}] + refs) if null_first else (refs + [{"type": "null"}])
            },
            "n": {"type": "null"},
        }
        budget_defs.update({f"c{i}": {"const": str(i)} for i in range(1024)})
        for branches in (
            [{"$ref": "#/$defs/choices"}, {"$ref": "#/$defs/n"}],
            [{"$ref": "#/$defs/n"}, {"$ref": "#/$defs/choices"}],
        ):
            budget_tools = [
                ChatCompletionToolsParam(
                    type="function",
                    function=FunctionDefinition(
                        name="page",
                        description="Fetch a page.",
                        parameters={
                            "type": "object",
                            "$defs": budget_defs,
                            "properties": {
                                "cursor": {"type": ["string", "null"], "allOf": branches}
                            },
                        },
                    ),
                )
            ]
            budget_text = musespark_block(musespark_invoke("page", cursor="null"))
            w = MuseSparkToolParser().detect_and_parse(budget_text, budget_tools)
            assert musespark_calls_as_dicts(w.calls) == [(0, "page", {"cursor": None})]
            _, s = musespark_stream_chunks(
                MuseSparkToolParser(), budget_tools, budget_text, [5] * (len(budget_text) // 5)
            )
            assert [(i, n, json.loads(a)) for i, n, a in s] == [(0, "page", {"cursor": None})]

    # Shared $ref visited at deep and shallow positions gives the same result
    # regardless of branch order; and deeply nested {"not": {"allOf": ...}}
    # rejects null cleanly without hitting any depth cap or RecursionError.
    shared_ref: dict[str, Any] = {"$ref": "#/$defs/N"}
    deep_ref: dict[str, Any] = shared_ref
    for _ in range(70):
        deep_ref = {"allOf": [deep_ref]}
    for order in ([deep_ref, shared_ref], [shared_ref, deep_ref]):
        shared_tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="page",
                    description="Fetch a page.",
                    parameters={
                        "type": "object",
                        "$defs": {"N": {"type": "null"}},
                        "properties": {"cursor": {"type": ["string", "null"], "anyOf": order}},
                    },
                ),
            )
        ]
        shared_text = musespark_block(musespark_invoke("page", cursor="null"))
        w_sh = MuseSparkToolParser().detect_and_parse(shared_text, shared_tools)
        _, s_sh = musespark_stream_chunks(
            MuseSparkToolParser(), shared_tools, shared_text, [5] * (len(shared_text) // 5)
        )
        assert musespark_calls_as_dicts(w_sh.calls) == [(0, "page", {"cursor": None})]
        assert [(i, n, json.loads(a)) for i, n, a in s_sh] == [(0, "page", {"cursor": None})]

    deep_null: dict[str, Any] = {"type": "null"}
    for _ in range(70):
        deep_null = {"allOf": [deep_null]}
    not_limit_tools = [
        ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="page",
                description="Fetch a page.",
                parameters={
                    "type": "object",
                    "properties": {
                        "cursor": {"allOf": [{"type": ["string", "null"]}, {"not": deep_null}]}
                    },
                },
            ),
        )
    ]
    not_limit_text = musespark_block(musespark_invoke("page", cursor="null"))
    w_nl = MuseSparkToolParser().detect_and_parse(not_limit_text, not_limit_tools)
    _, s_nl = musespark_stream_chunks(
        MuseSparkToolParser(), not_limit_tools, not_limit_text, [5] * (len(not_limit_text) // 5)
    )
    assert musespark_calls_as_dicts(w_nl.calls) == [(0, "page", {"cursor": "null"})]
    assert [(i, n, json.loads(a)) for i, n, a in s_nl] == [(0, "page", {"cursor": "null"})]

    # Deeply nested combinator + $ref chains (>1,000 frames) evaluate
    # iteratively without RecursionError and preserve exact Draft 2020-12
    # nullability and string-type inference in both whole-text and streaming.
    for wrapper in ("not", "anyOf"):
        deep_defs: dict[str, Any] = {
            "30": {"type": ["string", "null"]},
            "loop": {"$ref": "#/$defs/loop"},
        }
        for i in reversed(range(30)):
            node: dict[str, Any] = {"$ref": f"#/$defs/{i + 1}"}
            for _ in range(34):
                node = {"not": node} if wrapper == "not" else {"anyOf": [node]}
            deep_defs[str(i)] = node
        prop_schema: dict[str, Any] = (
            {"type": ["string", "null"], "$ref": "#/$defs/0"}
            if wrapper == "not"
            else {"anyOf": [{"$ref": "#/$defs/loop"}, {"$ref": "#/$defs/0"}]}
        )
        deep_tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="page",
                    description="Fetch a page.",
                    parameters={
                        "type": "object",
                        "$defs": deep_defs,
                        "properties": {"cursor": prop_schema},
                    },
                ),
            )
        ]
        # 30 * 34 = 1020 (even) negations around nullable -> admits null;
        # deep anyOf around nullable -> admits null; bare numeric string "123"
        # stays a string because deep type inference still resolves "string".
        for raw, expected_val in (("null", None), ("123", "123")):
            deep_text = musespark_block(musespark_invoke("page", cursor=raw))
            w_deep = MuseSparkToolParser().detect_and_parse(deep_text, deep_tools)
            _, s_deep = musespark_stream_chunks(
                MuseSparkToolParser(), deep_tools, deep_text, [5] * (len(deep_text) // 5)
            )
            assert musespark_calls_as_dicts(w_deep.calls) == [(0, "page", {"cursor": expected_val})]
            assert [(i, n, json.loads(a)) for i, n, a in s_deep] == [
                (0, "page", {"cursor": expected_val})
            ]

    # Double negation of null explicitly admits null (Draft 2020-12), both
    # directly and through a chain of $ref wrappers, in whole-text and streaming.
    double_not_defs: dict[str, Any] = {"34": {"not": {"not": {"type": "null"}}}}
    for i in reversed(range(34)):
        double_not_defs[str(i)] = {"$ref": f"#/$defs/{i + 1}"}
    for prop_schema, defs in (
        ({"anyOf": [{"type": "string"}, {"not": {"not": {"type": "null"}}}]}, {}),
        ({"anyOf": [{"type": "string"}, {"$ref": "#/$defs/0"}]}, double_not_defs),
    ):
        dn_tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="page",
                    description="Fetch a page.",
                    parameters={
                        "type": "object",
                        **({"$defs": defs} if defs else {}),
                        "properties": {"cursor": prop_schema},
                    },
                ),
            )
        ]
        dn_text = musespark_block(musespark_invoke("page", cursor="null"))
        w_dn = MuseSparkToolParser().detect_and_parse(dn_text, dn_tools)
        _, s_dn = musespark_stream_chunks(
            MuseSparkToolParser(), dn_tools, dn_text, [5] * (len(dn_text) // 5)
        )
        assert musespark_calls_as_dicts(w_dn.calls) == [(0, "page", {"cursor": None})]
        assert [(i, n, json.loads(a)) for i, n, a in s_dn] == [(0, "page", {"cursor": None})]

    # Branching cyclic $ref graphs (each node fans out twice into the next node
    # around a 20-node ring) stay O(|V| + |E|) instead of O(2^n).
    from unittest.mock import patch

    import tensorrt_llm.serve.parsers.tool.utils as tool_utils

    ring_n = 20
    ring_defs: dict[str, Any] = {
        str(i): {
            "anyOf": [
                {"$ref": f"#/$defs/{(i + 1) % ring_n}"},
                {"$ref": f"#/$defs/{(i + 1) % ring_n}"},
            ]
        }
        for i in range(ring_n)
    }
    orig_resolve = tool_utils._resolve_local_ref
    for prop_schema, raw, expected_val in (
        ({"$ref": "#/$defs/0"}, "123", 123),
        (
            {"type": ["string", "null"], "anyOf": [{"$ref": "#/$defs/0"}, {"type": "null"}]},
            "null",
            None,
        ),
        ({"type": ["string", "null"], "allOf": [{"$ref": "#/$defs/0"}]}, "null", "null"),
    ):
        ring_tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="page",
                    description="Fetch a page.",
                    parameters={
                        "type": "object",
                        "$defs": ring_defs,
                        "properties": {"cursor": prop_schema},
                    },
                ),
            )
        ]
        ring_text = musespark_block(musespark_invoke("page", cursor=raw))
        type_ref_calls = [0]
        null_ref_calls = [0]

        def _count_type_resolve(*args, **kwargs):
            type_ref_calls[0] += 1
            return orig_resolve(*args, **kwargs)

        def _count_null_resolve(*args, **kwargs):
            null_ref_calls[0] += 1
            return orig_resolve(*args, **kwargs)

        from tensorrt_llm.serve.parsers.tool import musespark_parser as musespark_mod

        with (
            patch.object(tool_utils, "_resolve_local_ref", side_effect=_count_type_resolve),
            patch.object(musespark_mod, "_resolve_local_ref", side_effect=_count_null_resolve),
        ):
            w_ring = MuseSparkToolParser().detect_and_parse(ring_text, ring_tools)
            _, s_ring = musespark_stream_chunks(
                MuseSparkToolParser(), ring_tools, ring_text, [5] * (len(ring_text) // 5)
            )
        assert musespark_calls_as_dicts(w_ring.calls) == [(0, "page", {"cursor": expected_val})]
        assert [(i, n, json.loads(a)) for i, n, a in s_ring] == [
            (0, "page", {"cursor": expected_val})
        ]
        if raw == "null":
            assert 0 < null_ref_calls[0] <= 20 * ring_n
        else:
            assert 0 < type_ref_calls[0] <= 20 * ring_n

    # Conditional nullable schemas (both explicit `then`/`else` and omitted
    # `else`), `oneOf` with an unconstrained branch alongside a rejecting
    # branch, malformed non-string type-array entries (`{"type": [{}]}`), and
    # huge JSON-pointer array indices (>4300 digits) in sibling branches.
    cond_tools = [
        ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="page",
                description="Fetch a page.",
                parameters={
                    "type": "object",
                    "properties": {
                        "cursor": {
                            "anyOf": [
                                {"type": "string"},
                                {"if": {"type": "null"}, "then": True, "else": False},
                            ]
                        },
                        "no_else": {
                            "anyOf": [
                                {"type": "string", "pattern": "^[A-Z]+$"},
                                {"if": {"not": {"type": "null"}}, "then": False},
                            ]
                        },
                        "one_of_true": {
                            "oneOf": [
                                {"type": "string", "const": "null"},
                                True,
                            ]
                        },
                        "bad_type": {"type": [{}]},
                        "huge_idx": {
                            "$ref": "#/$defs/S",
                            "anyOf": [{"$ref": f"#/$defs/arr/{'9' * 4500}"}],
                        },
                    },
                    "$defs": {"S": {"type": "string"}, "arr": [{"type": "integer"}]},
                },
            ),
        )
    ]
    cond_text = musespark_block(
        musespark_invoke(
            "page",
            cursor="null",
            no_else="null",
            one_of_true="null",
            bad_type="123",
            huge_idx="123",
        )
    )
    w_cond = MuseSparkToolParser().detect_and_parse(cond_text, cond_tools)
    _, s_cond = musespark_stream_chunks(
        MuseSparkToolParser(), cond_tools, cond_text, [5] * (len(cond_text) // 5)
    )
    expected_cond = [
        (
            0,
            "page",
            {
                "cursor": None,
                "no_else": None,
                "one_of_true": None,
                "bad_type": 123,
                "huge_idx": "123",
            },
        )
    ]
    assert musespark_calls_as_dicts(w_cond.calls) == expected_cond
    assert [(i, n, json.loads(a)) for i, n, a in s_cond] == expected_cond


def test_musespark_parameter_value_not_trimmed(musespark_parser):
    text = musespark_block(
        '<atem:invoke name="f"><atem:parameter name="a"> x \n</atem:parameter></atem:invoke>'
    )
    r = musespark_parser.detect_and_parse(text, [])
    assert musespark_calls_as_dicts(r.calls) == [(0, "f", {"a": " x \n"})]


def test_musespark_block_in_private_reasoning_is_not_a_call(
    musespark_parser, musespark_sample_tools
):
    """A block written inside a `to=self` message is planning, not a call."""
    text = f" to=self{MS_M}Plan: {MS_WEATHER}{MS_EOM}{MS_S}assistant to=user{MS_M}Done.{MS_EOT}"
    r = musespark_parser.detect_and_parse(text, musespark_sample_tools)
    assert r.calls == []
    assert r.normal_text == "Done."


def test_musespark_nested_json_parameter(musespark_parser, musespark_sample_tools):
    opts = '{"units": ["c", "f"], "flags": {"verbose": true, "n": null}}'
    text = musespark_block(musespark_invoke("get_weather", city="Paris", opts=opts))
    r = musespark_parser.detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == [
        (0, "get_weather", {"city": "Paris", "opts": json.loads(opts)})
    ]


def test_musespark_multiple_invokes_in_one_block(musespark_parser, musespark_sample_tools):
    text = musespark_block(
        musespark_invoke("get_weather", city="Paris"), musespark_invoke("get_time", tz="UTC")
    )
    r = musespark_parser.detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == [
        (0, "get_weather", {"city": "Paris"}),
        (1, "get_time", {"tz": "UTC"}),
    ]


def test_musespark_parallel_calls_across_messages_raw_stream(
    musespark_parser, musespark_sample_tools
):
    # Raw decoded stream (no reasoning parser): headers, <|eom|>, <|eot|>.
    text = (
        f" to=self{MS_M}think{MS_EOM}{MS_S}assistant to=get_weather{MS_M}{MS_WEATHER}{MS_EOM}"
        f"{MS_S}assistant to=get_time{MS_M}{MS_TIME}{MS_EOT}"
    )
    r = musespark_parser.detect_and_parse(text, musespark_sample_tools)
    assert r.normal_text == ""
    assert [(c.tool_index, c.name) for c in r.calls] == [(0, "get_weather"), (1, "get_time")]


def test_musespark_parallel_calls_after_reasoning_parser(musespark_parser, musespark_sample_tools):
    text = (
        f" to=self{MS_M}think{MS_EOM}{MS_S}assistant to=commentary{MS_M}Checking.{MS_EOM}"
        f"{MS_S}assistant to=get_weather{MS_M}{MS_WEATHER}{MS_EOM}"
        f"{MS_S}assistant to=get_time{MS_M}{MS_TIME}{MS_EOT}"
    )
    content = MuseSparkReasoningParser().parse(text).content
    r = musespark_parser.detect_and_parse(content, musespark_sample_tools)
    assert r.normal_text == "Checking."
    assert [(c.tool_index, c.name) for c in r.calls] == [(0, "get_weather"), (1, "get_time")]


def test_musespark_commentary_before_call_is_kept(musespark_parser, musespark_sample_tools):
    # Reference drops this prose (content=None once a call is found).
    text = f" to=commentary{MS_M}Let me check.{MS_EOM}{MS_S}assistant to=get_weather{MS_M}{MS_WEATHER}{MS_EOT}"
    r = musespark_parser.detect_and_parse(text, musespark_sample_tools)
    assert r.normal_text == "Let me check."
    assert len(r.calls) == 1


def test_musespark_reasoning_span_suppressed_without_reasoning_parser(
    musespark_parser, musespark_sample_tools
):
    text = f" to=self{MS_M}private{MS_EOM}{MS_S}assistant to=user{MS_M}Hi{MS_EOT}"
    r = musespark_parser.detect_and_parse(text, musespark_sample_tools)
    assert r == StreamingParseResult(normal_text="Hi")


def test_musespark_escaped_angle_pipe_text_in_body(musespark_parser, musespark_sample_tools):
    text = musespark_block(musespark_invoke("get_weather", city="a < b | c <|x|> d"))
    r = musespark_parser.detect_and_parse(
        f" to=user{MS_M}x <| y{MS_EOT}" + text, musespark_sample_tools
    )
    assert r.normal_text == "x <| y"
    assert musespark_calls_as_dicts(r.calls) == [(0, "get_weather", {"city": "a < b | c <|x|> d"})]


def test_musespark_unterminated_block(musespark_parser, musespark_sample_tools):
    text = (
        '<atem:function_calls>\n<atem:invoke name="get_time">'
        '<atem:parameter name="tz">UTC</atem:parameter></atem:invoke>'
    )
    r = musespark_parser.detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == [(0, "get_time", {"tz": "UTC"})]


def test_musespark_unterminated_invoke(musespark_parser, musespark_sample_tools):
    """A generation cut off before </atem:invoke> still yields its call.

    The streaming side already does this -- see
    test_musespark_streaming_truncated_block_closed_by_finish, which uses the
    same text. The non-streaming side required the closing tag and returned no
    call at all, so one generation produced a tool call when streamed and none
    when not. That is what made the serving smoke's streamed-vs-unstreamed
    check fail against a live server whose reply hit max_tokens.
    """
    text = (
        '<atem:function_calls><atem:invoke name="get_time">'
        '<atem:parameter name="tz">UTC</atem:parameter>'
    )
    r = musespark_parser.detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == [(0, "get_time", {"tz": "UTC"})]


def test_musespark_unterminated_invoke_drops_half_written_parameter(
    musespark_parser, musespark_sample_tools
):
    """Only parameters that closed are kept.

    The cut lands inside the second parameter's value, so `days` never gets its
    </atem:parameter>. Reporting it would invent an argument the model had not
    finished writing.
    """
    text = (
        '<atem:function_calls><atem:invoke name="get_weather">'
        '<atem:parameter name="city">Paris</atem:parameter>'
        '<atem:parameter name="days">3'
    )
    r = musespark_parser.detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == [(0, "get_weather", {"city": "Paris"})]


def test_musespark_unterminated_invoke_after_a_complete_one(
    musespark_parser, musespark_sample_tools
):
    """Two invokes, only the second truncated: both are reported.

    An unterminated invoke has to end at the next invoke's opening tag, or the
    first call swallows the second.
    """
    text = (
        "<atem:function_calls>"
        '<atem:invoke name="get_time">'
        '<atem:parameter name="tz">UTC</atem:parameter></atem:invoke>'
        '<atem:invoke name="get_weather">'
        '<atem:parameter name="city">Paris</atem:parameter>'
    )
    r = musespark_parser.detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == [
        (0, "get_time", {"tz": "UTC"}),
        (1, "get_weather", {"city": "Paris"}),
    ]


def test_musespark_truncated_invoke_agrees_streamed_and_unstreamed(
    musespark_parser, musespark_sample_tools
):
    """The contract the serving smoke checks, pinned at the parser level.

    The same truncated text through both entry points must produce the same
    calls.
    """
    text = (
        '<atem:function_calls><atem:invoke name="get_weather">'
        '<atem:parameter name="city">Paris</atem:parameter>'
    )
    unstreamed = musespark_parser.detect_and_parse(text, musespark_sample_tools)
    unstreamed_calls = [(c.tool_index, c.name, c.parameters) for c in unstreamed.calls]

    musespark_parser._reset_streaming_state()
    _, streamed_calls = musespark_stream_chunks(
        musespark_parser, musespark_sample_tools, text, [len(text)]
    )
    assert unstreamed_calls == streamed_calls


def test_musespark_optional_quotes_and_dotted_names(musespark_parser):
    text = musespark_block(
        "<atem:invoke name=media.create_image>"
        "<atem:parameter name='prompt'>a cat</atem:parameter>"
        "</atem:invoke>"
    )
    r = musespark_parser.detect_and_parse(text, [])
    assert musespark_calls_as_dicts(r.calls) == [(0, "media.create_image", {"prompt": "a cat"})]


def test_musespark_bare_json_invoke_body_from_structural_tag(
    musespark_parser, musespark_sample_tools
):
    info = musespark_parser.structure_info()("get_weather")
    text = info.begin + '{"city": "Paris", "days": 2}' + info.end
    r = musespark_parser.detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == [(0, "get_weather", {"city": "Paris", "days": 2})]


@pytest.mark.parametrize("value", MS_MARKUP_VALUES)
def test_musespark_markup_in_a_json_argument_is_argument_text(
    value: str, musespark_sample_tools: list[ChatCompletionToolsParam]
) -> None:
    """Markup quoted in a JSON string argument neither ends nor opens a call."""
    text = musespark_strict_call("get_weather", {"code": value, "days": 2})
    expected = [(0, "get_weather", {"code": value, "days": 2})]
    r = MuseSparkToolParser().detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == expected
    assert r.normal_text == ""
    normal, calls = musespark_stream_chunks(
        MuseSparkToolParser(), musespark_sample_tools, text, [3] * (len(text) // 3)
    )
    assert [(i, n, json.loads(a)) for i, n, a in calls] == expected
    assert normal == ""


def test_musespark_long_json_argument_is_parsed_once(
    monkeypatch: pytest.MonkeyPatch, musespark_sample_tools: list[ChatCompletionToolsParam]
) -> None:
    """A bare JSON body is parsed when it closes, not on every delta.

    The XML parameters quoted in its strings are never parsed.
    """
    parser = MuseSparkToolParser()
    parsed_lengths = []
    parsed_params = []
    parse_invoke_content = parser._parse_invoke_content
    parse_params = parser._parse_params

    def recording_parse_invoke_content(content: str, *args: Any) -> dict:
        parsed_lengths.append(len(content))
        return parse_invoke_content(content, *args)

    def recording_parse_params(content: str, *args: Any) -> dict:
        parsed_params.append(content)
        return parse_params(content, *args)

    monkeypatch.setattr(parser, "_parse_invoke_content", recording_parse_invoke_content)
    monkeypatch.setattr(parser, "_parse_params", recording_parse_params)
    code = (
        'if a > b:\n    print("<atem:parameter name=x>1</atem:parameter></atem:invoke>")\n' * 1500
    )
    text = musespark_strict_call("get_weather", {"code": code})
    _, calls = musespark_stream_chunks(parser, musespark_sample_tools, text, [4] * (len(text) // 4))
    assert [(i, n, json.loads(a)) for i, n, a in calls] == [(0, "get_weather", {"code": code})]
    assert len(parsed_lengths) == 1
    assert parsed_params == []


def test_musespark_self_span_in_a_parameter_value_is_argument_text(
    musespark_sample_tools: list[ChatCompletionToolsParam],
) -> None:
    """A `to=self` span quoted in a parameter value is argument text, in the one-shot path too."""
    r = MuseSparkToolParser().detect_and_parse(MS_FRAMING_IN_XML_TEXT, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == [(0, "get_weather", {"code": MS_FRAMING_VALUE})]


@pytest.mark.parametrize(
    "text, answer", list(MS_UNCLOSED_STRING_TEXTS.values()), ids=list(MS_UNCLOSED_STRING_TEXTS)
)
def test_musespark_unclosed_json_string_falls_back_to_plain_text(
    text: str, answer: str, musespark_sample_tools: list[ChatCompletionToolsParam]
) -> None:
    """A JSON string cannot hold a raw control character, escaped or not.

    After one, the body is not JSON, and the parser searches it again as plain
    text. Thus the block ends where it should, and the answer stays content.
    """
    expected = [(0, "get_weather", {})]
    r = MuseSparkToolParser().detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == expected
    assert r.normal_text == answer
    normal, calls = musespark_stream_chunks(
        MuseSparkToolParser(), musespark_sample_tools, text, [3] * (len(text) // 3)
    )
    assert [(i, n, json.loads(a)) for i, n, a in calls] == expected
    assert normal.strip() == answer


@pytest.mark.parametrize("space", ["\u00a0", "\u3000", "\x0b"], ids=["nbsp", "ideographic", "vtab"])
def test_musespark_json_body_padded_with_other_white_space_is_json(
    space: str, musespark_sample_tools: list[ChatCompletionToolsParam]
) -> None:
    """A bare JSON body can have any white space before and after it.

    The scan takes a body whose first character other than white space is `{`
    for JSON. The parse strips the same white space, also kinds that JSON does
    not allow.
    """
    text = (
        f" to=get_weather{MS_M}{MS_STRICT_WEATHER.begin}{space}"
        + '{"city": "Paris"}'
        + f"{space}{MS_STRICT_WEATHER.end}{MS_EOT}"
    )
    expected = [(0, "get_weather", {"city": "Paris"})]
    r = MuseSparkToolParser().detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == expected
    _, calls = musespark_stream_chunks(
        MuseSparkToolParser(), musespark_sample_tools, text, [3] * (len(text) // 3)
    )
    assert [(i, n, json.loads(a)) for i, n, a in calls] == expected


@pytest.mark.parametrize(
    "text", list(MS_UNCLOSED_BLOCK_TEXTS.values()), ids=list(MS_UNCLOSED_BLOCK_TEXTS)
)
def test_musespark_end_of_message_ends_a_block_without_closer(
    text: str, musespark_sample_tools: list[ChatCompletionToolsParam]
) -> None:
    """The next message ends a block that has no closer, and an invoke that is still open.

    The block in the private message that follows is not a call, and the
    private text does not become content.
    """
    expected = [(0, "get_weather", {"city": "Paris"})]
    r = MuseSparkToolParser().detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == expected
    assert r.normal_text == "Done."
    normal, calls = musespark_stream_chunks(
        MuseSparkToolParser(), musespark_sample_tools, text, [3] * (len(text) // 3)
    )
    assert [(i, n, json.loads(a)) for i, n, a in calls] == expected
    assert normal.strip() == "Done."


def test_musespark_parameter_tag_in_a_json_string_opens_no_value(
    musespark_sample_tools: list[ChatCompletionToolsParam],
) -> None:
    """A parameter tag in a JSON string opens no value.

    Thus the next message still ends a block that has no closer.
    """
    code = "<atem:parameter name=x>"
    text = (
        f" to=get_weather{MS_M}{MS_STRICT_WEATHER.begin}"
        + json.dumps({"code": code})
        + f"{MS_EOM}{_MS_SECRET}{MS_DONE}"
    )
    expected = [(0, "get_weather", {"code": code})]
    r = MuseSparkToolParser().detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == expected
    assert r.normal_text == "Done."
    normal, calls = musespark_stream_chunks(
        MuseSparkToolParser(), musespark_sample_tools, text, [3] * (len(text) // 3)
    )
    assert [(i, n, json.loads(a)) for i, n, a in calls] == expected
    assert normal.strip() == "Done."


@pytest.mark.parametrize(
    "text",
    [*MS_QUOTED_END_TEXTS.values(), *MS_STRAY_END_TEXTS.values()],
    ids=[*MS_QUOTED_END_TEXTS, *MS_STRAY_END_TEXTS],
)
def test_musespark_quoted_or_stray_end_of_message_does_not_end_a_block(
    text: str, musespark_sample_tools: list[ChatCompletionToolsParam]
) -> None:
    """A header in a value, or an end of a message that no header follows, does not end a block.

    Here a value quotes `</atem:invoke>` and then such framing, and the value
    goes on after it. Or an end of a message comes after a parameter or after
    an invoke. The rest of the block does not become content.
    """
    expected = [(0, "get_weather", {"city": "Paris"})]
    r = MuseSparkToolParser().detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == expected
    assert r.normal_text == "Done."
    normal, calls = musespark_stream_chunks(
        MuseSparkToolParser(), musespark_sample_tools, text, [3] * (len(text) // 3)
    )
    assert [(i, n, json.loads(a)) for i, n, a in calls] == expected
    assert normal.strip() == "Done."


@pytest.mark.parametrize(
    "text, expected",
    [
        (musespark_xml_code_call(f"a{MS_EOM}b"), {"code": f"a{MS_EOM}b"}),
        (MS_STRAY_END_TEXTS["after_parameter"], {"city": "Paris"}),
    ],
    ids=["in_value", "after_parameter"],
)
def test_musespark_end_of_message_without_header_does_not_hold_the_stream(
    text: str, expected: dict[str, Any], musespark_sample_tools: list[ChatCompletionToolsParam]
) -> None:
    """The stream holds an end of a message only while a message header can still follow it.

    In a value, it holds none. Thus the call is complete when its block
    closes, before the stream ends.
    """
    cut = text.index("</atem:function_calls>") + len("</atem:function_calls>")
    parser = MuseSparkToolParser()
    arguments = ""
    for start in range(0, cut, 3):
        result = parser.parse_streaming_increment(
            text[start : min(start + 3, cut)], musespark_sample_tools
        )
        arguments += "".join(c.parameters for c in result.calls if c.name is None)
    assert json.loads(arguments) == expected


@pytest.mark.parametrize("value", [*MS_MESSAGE_END_VALUES, *MS_HEADER_VALUES])
def test_musespark_message_framing_in_an_xml_value_is_argument_text(
    value: str, musespark_sample_tools: list[ChatCompletionToolsParam]
) -> None:
    """A value can quote an end of a message and a whole header: both stay argument text."""
    text = musespark_xml_code_call(value)
    expected = [(0, "get_weather", {"code": value})]
    r = MuseSparkToolParser().detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == expected
    assert r.normal_text == "Done."
    normal, calls = musespark_stream_chunks(
        MuseSparkToolParser(), musespark_sample_tools, text, [3] * (len(text) // 3)
    )
    assert [(i, n, json.loads(a)) for i, n, a in calls] == expected
    assert normal.strip() == "Done."


@pytest.mark.parametrize(
    "text, arguments", list(MS_OPENING_TAG_TEXTS.values()), ids=list(MS_OPENING_TAG_TEXTS)
)
def test_musespark_opening_tag_is_read_before_its_value(
    text: str, arguments: dict[str, Any], musespark_sample_tools: list[ChatCompletionToolsParam]
) -> None:
    """A value starts after its whole opening tag.

    A quoted name runs to its closing quote, and the tag ends at the first `>`
    after the name. Thus a parameter end in the tag does not close the value,
    and a header in the tag or in the value does not end the block.
    """
    expected = [(0, "get_weather", arguments)]
    r = MuseSparkToolParser().detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == expected
    assert r.normal_text == "Done."
    normal, calls = musespark_stream_chunks(
        MuseSparkToolParser(), musespark_sample_tools, text, [3] * (len(text) // 3)
    )
    assert [(i, n, json.loads(a)) for i, n, a in calls] == expected
    assert normal.strip() == "Done."


@pytest.mark.parametrize(
    "text, split_after, expected",
    list(MS_SPLIT_TAG_TEXTS.values()),
    ids=list(MS_SPLIT_TAG_TEXTS),
)
def test_musespark_split_opening_tag_opens_its_invoke(
    text: str,
    split_after: str,
    expected: list,
    musespark_sample_tools: list[ChatCompletionToolsParam],
) -> None:
    """A delta that ends inside an opening tag holds the tag until its `>` arrives.

    A quote or a `<` in the attributes is not a marker of its own.
    """
    r = MuseSparkToolParser().detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == expected
    split = text.index(split_after) + len(split_after)
    normal, calls = musespark_stream_chunks(
        MuseSparkToolParser(), musespark_sample_tools, text, [split]
    )
    assert [(i, n, json.loads(a)) for i, n, a in calls] == expected
    assert normal == ""


def test_musespark_xml_value_with_an_odd_quote_is_plain_text(
    musespark_sample_tools: list[ChatCompletionToolsParam],
) -> None:
    """The parser searches the XML-parameter form as plain text: a quote hides no markup."""
    expected = [(0, "get_weather", {"code": 'say "hi'})]
    r = MuseSparkToolParser().detect_and_parse(MS_ODD_QUOTE_TEXT, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == expected
    assert r.normal_text == "Done."
    normal, calls = musespark_stream_chunks(
        MuseSparkToolParser(),
        musespark_sample_tools,
        MS_ODD_QUOTE_TEXT,
        [3] * (len(MS_ODD_QUOTE_TEXT) // 3),
    )
    assert [(i, n, json.loads(a)) for i, n, a in calls] == expected
    assert normal.strip() == "Done."


def test_musespark_forced_call_prompt_opens_the_call_message(musespark_sample_tools):
    """A named `tool_choice` starts generation inside the call it forces.

    The chat template opens each call message with `<|start|>assistant to=NAME<|message|>`
    and the generation prompt ends at `<|start|>assistant`, so the prompt
    prefix must carry the routing header before the block opener.
    """
    from tensorrt_llm.serve.openai_server import _build_forced_tool_call_decoding

    begin_prefix, guided = _build_forced_tool_call_decoding(
        musespark_sample_tools, "musespark", "get_weather"
    )
    begin = MuseSparkToolParser().structure_info()("get_weather").begin
    assert begin_prefix == f" to=get_weather{MS_M}{begin}"
    assert guided.json == musespark_sample_tools[0].function.parameters


def test_musespark_malformed_tool_header_returns_text(musespark_parser, musespark_sample_tools):
    text = f" to=get_weather{MS_M}oops no block{MS_EOT}"
    r = musespark_parser.detect_and_parse(text, musespark_sample_tools)
    assert r.calls == []
    assert r.normal_text == "oops no block"


def test_musespark_no_params_gives_empty_object(musespark_parser, musespark_sample_tools):
    r = musespark_parser.detect_and_parse(
        musespark_block('<atem:invoke name="get_time"></atem:invoke>'), musespark_sample_tools
    )
    assert musespark_calls_as_dicts(r.calls) == [(0, "get_time", {})]


# ------------------------------------------------------------------ streaming
def test_musespark_streaming_plain_text_passthrough(musespark_parser, musespark_sample_tools):
    # A trailing space is held one chunk: it could begin a " to=" header.
    r = musespark_parser.parse_streaming_increment("Hello ", musespark_sample_tools)
    assert r == StreamingParseResult(normal_text="Hello")
    r = musespark_parser.parse_streaming_increment("world", musespark_sample_tools)
    assert r.normal_text == " world"
    r = musespark_parser.parse_streaming_increment("!", musespark_sample_tools)
    assert r.normal_text == "!"


def test_musespark_streaming_holds_partial_bot_token(musespark_parser, musespark_sample_tools):
    r = musespark_parser.parse_streaming_increment("text <atem:fun", musespark_sample_tools)
    assert r.normal_text == "text"
    r = musespark_parser.parse_streaming_increment("ny", musespark_sample_tools)  # not a tag
    assert r.normal_text == " <atem:funny"


def test_musespark_streaming_header_never_leaks(musespark_parser, musespark_sample_tools):
    for d in [f"{MS_S}assis", "tant to=get_", "weather", MS_M]:
        r = musespark_parser.parse_streaming_increment(d, musespark_sample_tools)
        assert r.normal_text == "" and r.calls == []


def test_musespark_streaming_bare_header_first_message(musespark_parser, musespark_sample_tools):
    # The tool name arrives split mid-word, so the parser has to hold the
    # partial header until the name completes. Sliced rather than written out
    # as two literals: the halves are not words and read as typos.
    name = "get_weather"
    chunks = [" to", "=" + name[:6], name[6:], MS_M, "<atem:function_calls>"]
    for d in chunks:
        r = musespark_parser.parse_streaming_increment(d, musespark_sample_tools)
        assert r.normal_text == "" and r.calls == []


def test_musespark_streaming_reasoning_span_suppressed(musespark_parser, musespark_sample_tools):
    chunks = [f" to=self{MS_M}", "priv", "ate<|e", f"om|>{MS_S}assistant to=user{MS_M}Hi", MS_EOT]
    out = [
        musespark_parser.parse_streaming_increment(c, musespark_sample_tools).normal_text
        for c in chunks
    ]
    assert "".join(out) == "Hi"


def test_musespark_streaming_name_then_prefix_deltas(musespark_parser, musespark_sample_tools):
    chunks = [
        '<atem:function_calls>\n<atem:invoke name="get_weather">\n',
        '<atem:parameter name="city">Par',
        'is</atem:parameter>\n<atem:parameter name="days">3</atem:parameter>\n',
        "</atem:invoke>\n</atem:function_calls>",
    ]
    r0 = musespark_parser.parse_streaming_increment(chunks[0], musespark_sample_tools)
    assert [(c.tool_index, c.name, c.parameters) for c in r0.calls] == [(0, "get_weather", "")]
    r1 = musespark_parser.parse_streaming_increment(chunks[1], musespark_sample_tools)
    assert r1.calls == []  # parameter not closed yet
    r2 = musespark_parser.parse_streaming_increment(chunks[2], musespark_sample_tools)
    assert [c.parameters for c in r2.calls] == ['{"city": "Paris", "days": 3']
    r3 = musespark_parser.parse_streaming_increment(chunks[3], musespark_sample_tools)
    assert [c.parameters for c in r3.calls] == ["}"]
    assert musespark_parser.prev_tool_call_arr == [
        {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}
    ]
    assert musespark_parser.streamed_args_for_tool == ['{"city": "Paris", "days": 3}']


def test_musespark_streaming_indices_continue_across_blocks(
    musespark_parser, musespark_sample_tools
):
    text = f" to=get_weather{MS_M}{MS_WEATHER}{MS_EOM}{MS_S}assistant to=get_time{MS_M}{MS_TIME}{MS_EOT}"
    normal, calls = musespark_stream_chunks(
        musespark_parser, musespark_sample_tools, text, [len(text)]
    )
    assert normal == ""
    assert calls == [
        (0, "get_weather", '{"city": "Paris", "days": 3, "metric": true}'),
        (1, "get_time", '{"tz": "UTC"}'),
    ]


def test_musespark_streaming_truncated_block_closed_by_finish(
    musespark_parser, musespark_sample_tools
):
    text = '<atem:function_calls><atem:invoke name="get_time"><atem:parameter name="tz">UTC</atem:parameter>'
    normal, calls = musespark_stream_chunks(
        musespark_parser, musespark_sample_tools, text, [len(text)]
    )
    assert calls == [(0, "get_time", '{"tz": "UTC"}')]


def test_musespark_finish_releases_held_text(musespark_parser, musespark_sample_tools):
    assert (
        musespark_parser.parse_streaming_increment("abc <atem", musespark_sample_tools).normal_text
        == "abc"
    )
    assert musespark_parser.finish(musespark_sample_tools).normal_text == " <atem"


# ------------------------------------------------- parameter names and values
@pytest.mark.parametrize("name", ["user:id", "first name", "$filter", "城市", "a>b"])
def test_musespark_parameter_name_runs_to_its_closing_quote(musespark_parser, name):
    """A parameter name is a JSON-schema property key and may hold any character."""
    text = musespark_block(
        f'<atem:invoke name="lookup"><atem:parameter name="{name}">7</atem:parameter></atem:invoke>'
    )
    expected = [(0, "lookup", {name: 7})]
    assert musespark_calls_as_dicts(musespark_parser.detect_and_parse(text, []).calls) == expected
    _, calls = musespark_stream_chunks(MuseSparkToolParser(), [], text, [3] * (len(text) // 3))
    assert [(i, n, json.loads(a)) for i, n, a in calls] == expected


def test_musespark_repeated_parameter_keeps_its_first_value(musespark_sample_tools):
    """A repeated parameter name keeps its first value in both paths.

    Streamed arguments only ever extend, so the stream stays a prefix of the
    final arguments and still closes as valid JSON.
    """
    text = musespark_block(
        '<atem:invoke name="get_weather">\n'
        '<atem:parameter name="city">Paris</atem:parameter>\n'
        '<atem:parameter name="days">3</atem:parameter>\n'
        '<atem:parameter name="city">Lyon</atem:parameter>\n'
        "</atem:invoke>\n"
    )
    expected = [(0, "get_weather", {"city": "Paris", "days": 3})]
    parsed = MuseSparkToolParser().detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(parsed.calls) == expected
    _, calls = musespark_stream_chunks(
        MuseSparkToolParser(), musespark_sample_tools, text, [1] * len(text)
    )
    assert [(i, n, json.loads(a)) for i, n, a in calls] == expected


def _reject_non_finite(constant):
    raise ValueError(f"{constant} is not JSON")


@pytest.mark.parametrize("raw", ["NaN", "Infinity", "-Infinity", "1e999", "[1, NaN]"])
def test_musespark_non_finite_values_stay_text(musespark_parser, raw):
    """`json.loads` accepts these, but strict JSON clients reject them."""
    text = musespark_block(musespark_invoke("bounds", lower="0", upper=raw))
    expected = {"lower": 0, "upper": raw}
    for parameters in (
        musespark_parser.detect_and_parse(text, []).calls[0].parameters,
        musespark_stream_chunks(MuseSparkToolParser(), [], text, [5] * (len(text) // 5))[1][0][2],
    ):
        assert json.loads(parameters, parse_constant=_reject_non_finite) == expected


# ----------------------------------------------------------- streaming cost
class _ScanRecorder:
    """Wraps a compiled pattern and records the length of every text it scans."""

    def __init__(self, pattern, scanned):
        self._pattern, self._scanned = pattern, scanned

    def search(self, text, *args):
        self._scanned.append(len(text))
        return self._pattern.search(text, *args)

    def sub(self, repl, text, *args):
        self._scanned.append(len(text))
        return self._pattern.sub(repl, text, *args)


def test_musespark_held_whitespace_is_not_rescanned_per_delta(monkeypatch, musespark_sample_tools):
    """The header patterns do not rescan a held whitespace run on every delta.

    The run is held because it could still start a header, but without `to=`
    the patterns cannot match, and their backtracking over a long run made the
    stream cubic.
    """
    parser = MuseSparkToolParser()
    scanned = []
    for name in ("_HEADER_RE", "_HEADER_TAIL_RE"):
        monkeypatch.setattr(
            parser, name, _ScanRecorder(getattr(MuseSparkToolParser, name), scanned)
        )
    text = "\n\n\n\n" * 500 + f" to=user{MS_M}Hi{MS_EOT}"
    normal, calls = musespark_stream_chunks(
        parser, musespark_sample_tools, text, [4] * 500 + [len(text) - 2000]
    )
    assert normal.strip() == "Hi" and not calls
    # Once the header arrives, not once per delta of the run.
    assert len(scanned) <= 4


class _MatchRecorder:
    """Wraps a compiled pattern and counts its `match` calls."""

    def __init__(self, pattern):
        self._pattern, self.calls = pattern, 0

    def match(self, text, *args):
        self.calls += 1
        return self._pattern.match(text, *args)


def test_musespark_held_whitespace_is_measured_once_per_delta(monkeypatch, musespark_sample_tools):
    """A held whitespace run is matched against the header prefix once per delta.

    The word that ends the run releases it without a match for every
    suffix that starts inside the run.
    """
    recorder = _MatchRecorder(MuseSparkToolParser._HEADER_PREFIX_RE)
    monkeypatch.setattr(MuseSparkToolParser, "_HEADER_PREFIX_RE", recorder)
    text = "Answer:" + " " * 4000 + "done."
    normal, calls = musespark_stream_chunks(
        MuseSparkToolParser(), musespark_sample_tools, text, [4] * (len(text) // 4)
    )
    assert normal == text and not calls
    assert recorder.calls <= 2 * (len(text) // 4)


@pytest.mark.parametrize(
    "text",
    [
        "Answer:" + " " * 100_000 + "done.",
        "set to=x" + " " * 100_000 + "done.",
        f" to=user{MS_M}Answer:" + "\n" * 100_000 + "done.",
    ],
    ids=["spaces", "spaces_after_to", "newlines_in_answer"],
)
def test_musespark_header_patterns_are_linear_in_a_whitespace_run(text, musespark_sample_tools):
    """The header patterns try a whitespace run from its start only.

    Trying every start inside a run of this length takes minutes.
    """
    parser = MuseSparkToolParser()
    start = time.monotonic()
    result = parser.detect_and_parse(text, musespark_sample_tools)
    assert time.monotonic() - start < 5
    assert not result.calls and result.normal_text.endswith("done.")


def test_musespark_held_header_tail_is_linear_in_a_whitespace_run(
    monkeypatch, musespark_sample_tools
):
    """A held ` to=x` and the run after it are searched for a header tail from the run's start.

    The stream holds the text from ` to=x` on while it could still grow into
    a header, and searches it with `_HEADER_TAIL_RE`. Trying every start
    inside a run of this length takes minutes.
    """
    parser = MuseSparkToolParser()
    scanned = []
    monkeypatch.setattr(
        parser,
        "_HEADER_TAIL_RE",
        _ScanRecorder(MuseSparkToolParser._HEADER_TAIL_RE, scanned),
    )
    text = "set to=x" + " " * 100_000 + "done."
    start = time.monotonic()
    normal, calls = musespark_stream_chunks(
        parser, musespark_sample_tools, text, [4] * (len(text) // 4)
    )
    assert time.monotonic() - start < 5
    assert normal == text and not calls
    # The search reached the held run.
    assert max(scanned) > 100_000


_BLOCK_SCAN_PATTERNS = ("_MARKER_RE", "_JSON_RE", "_STRING_RE", "_NON_SPACE_RE")


def test_musespark_held_opening_tag_is_not_rescanned_per_delta(
    monkeypatch: pytest.MonkeyPatch, musespark_sample_tools: list[ChatCompletionToolsParam]
) -> None:
    """The scan searches an opening tag whose `>` has not arrived again only when a `>` arrives."""
    scanned = []
    for name in _BLOCK_SCAN_PATTERNS:
        monkeypatch.setattr(_BlockScan, name, _ScanRecorder(getattr(_BlockScan, name), scanned))
    note = "a < b " * 700
    text = (
        f' to=get_weather{MS_M}<atem:function_calls>\n<atem:invoke name="get_weather"'
        f' note="{note}">\n{_MS_PARIS}</atem:function_calls>{MS_EOT}'
    )
    deltas = len(text) // 4
    normal, calls = musespark_stream_chunks(
        MuseSparkToolParser(), musespark_sample_tools, text, [4] * deltas
    )
    assert [(i, n, json.loads(a)) for i, n, a in calls] == [(0, "get_weather", {"city": "Paris"})]
    assert normal == ""
    # A few searches in all, not one for each delta that arrives while the tag is held.
    assert len(scanned) < deltas // 10


def test_musespark_text_searched_again_is_not_read_as_json(
    monkeypatch: pytest.MonkeyPatch, musespark_sample_tools: list[ChatCompletionToolsParam]
) -> None:
    """In a body that the scan searches again as plain text, each invoke has a plain-text body.

    Each such invoke is a call with no arguments. Read as JSON, each such
    invoke would search the text after it again, which takes time quadratic in
    the number of invokes.
    """
    scanned = []
    for name in _BLOCK_SCAN_PATTERNS:
        monkeypatch.setattr(_BlockScan, name, _ScanRecorder(getattr(_BlockScan, name), scanned))
    invokes = 500
    text = (
        f" to=get_weather{MS_M}{MS_STRICT_WEATHER.begin}"
        + '{"code": "'
        + '<atem:invoke name=x>{\\"' * invokes
        + f"{MS_STRICT_WEATHER.end}{MS_EOT}"
    )
    expected = [(0, "get_weather", {})] + [(k, "x", {}) for k in range(1, invokes + 1)]
    r = MuseSparkToolParser().detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == expected
    assert r.normal_text == ""
    assert len(scanned) <= 10 * invokes
    scanned.clear()
    normal, calls = musespark_stream_chunks(
        MuseSparkToolParser(), musespark_sample_tools, text, [7] * (len(text) // 7)
    )
    assert [(i, n, json.loads(a)) for i, n, a in calls] == expected
    assert normal == ""
    assert len(scanned) <= 10 * invokes


class _FindRecorder(str):
    """A `str` that records how many characters each `find` reads."""

    def __new__(cls, text: str, reads: list[int]) -> "_FindRecorder":
        recorder = super().__new__(cls, text)
        recorder.reads = reads
        return recorder

    def find(self, sub, start=None, end=None):
        found = super().find(sub, start, end)
        start = 0 if start is None else start
        stop = found + len(sub) if found >= 0 else len(self) if end is None else end
        self.reads.append(stop - start)
        return found


def test_musespark_headers_in_a_value_are_read_once(
    monkeypatch: pytest.MonkeyPatch, musespark_sample_tools: list[ChatCompletionToolsParam]
) -> None:
    """The scan reads the parameters once, however many headers a value quotes.

    A search back to the start of the invoke for each header would take time
    quadratic in the number of headers.
    """
    reads = []
    in_parameter = _BlockScan._in_parameter
    monkeypatch.setattr(
        _BlockScan,
        "_in_parameter",
        lambda scan, body, at: in_parameter(scan, _FindRecorder(body, reads), at),
    )
    value = f"x{MS_S}assistant to=get_time{MS_M}" * 500
    text = musespark_xml_code_call(value)
    expected = [(0, "get_weather", {"code": value})]
    r = MuseSparkToolParser().detect_and_parse(text, musespark_sample_tools)
    assert musespark_calls_as_dicts(r.calls) == expected
    assert len(reads) >= value.count(MS_S)
    assert sum(reads) <= len(text)
    reads.clear()
    _, calls = musespark_stream_chunks(
        MuseSparkToolParser(), musespark_sample_tools, text, [7] * (len(text) // 7)
    )
    assert [(i, n, json.loads(a)) for i, n, a in calls] == expected
    assert len(reads) >= value.count(MS_S)
    assert sum(reads) <= len(text)


def _stream_through_reasoning_parser(tool_parser, tools, text, chunk=4):
    """Stream `text` as the server does: reasoning parser content into the tool parser."""
    rp = MuseSparkReasoningParser()
    results = []
    for pos in range(0, len(text), chunk):
        content = rp.parse_delta(text[pos : pos + chunk]).content or ""
        results.append(tool_parser.parse_streaming_increment(content, tools))
    content = rp.finish().content or ""
    results.append(tool_parser.parse_streaming_increment(content, tools))
    results.append(tool_parser.finish(tools))
    normal = "".join(r.normal_text for r in results)
    return normal, [c.name for r in results for c in r.calls if c.name]


def _stream_through_both_parsers(
    text: str, tools: list[ChatCompletionToolsParam], chunk: int = 3
) -> tuple[str, list[tuple[int, str, Any]]]:
    """Stream `text` through the reasoning parser into the tool parser: (normal text, calls)."""
    rp, tp = MuseSparkReasoningParser(), MuseSparkToolParser()
    results = [
        tp.parse_streaming_increment(rp.parse_delta(text[pos : pos + chunk]).content or "", tools)
        for pos in range(0, len(text), chunk)
    ]
    results.append(tp.parse_streaming_increment(rp.finish().content or "", tools))
    results.append(tp.finish(tools))
    normal, calls = musespark_join_stream(results)
    return normal, [(i, name, json.loads(args)) for i, name, args in calls]


_WHITESPACE_RUN_STREAMS = {
    # id: (text around a run of n characters, normal text, call names)
    "answer_spaces": (
        lambda run: f" to=user{MS_M}Answer:{run}done.{MS_EOT}",
        lambda run: f"Answer:{run}done.",
        [],
    ),
    "held_header_tail": (
        lambda run: f" to=user{MS_M}set to=x{run}done.{MS_EOT}",
        lambda run: f"set to=x{run}done.",
        [],
    ),
    "commentary_before_call": (
        lambda run: f" to=commentary{MS_M}Checking.{run}{MS_EOM}"
        f"{MS_S}assistant to=get_weather{MS_M}{MS_WEATHER}{MS_EOT}",
        lambda run: f"Checking.{run}",
        ["get_weather"],
    ),
    "commentary_before_reasoning": (
        lambda run: f" to=commentary{MS_M}set to=x{run}{MS_EOM}"
        f"{MS_S}assistant to=self{MS_M}{'a' * len(run)}{MS_EOM}"
        f"{MS_S}assistant to=user{MS_M}done.{MS_EOT}",
        lambda run: f"set to=x{run}done.",
        [],
    ),
}


@pytest.mark.parametrize(
    ("deltas", "expected"),
    [
        (["t\n", "\n", "x"], ["", "t", "\n\nx", ""]),
        ([" to\n", " ", "x"], ["", " to", "\n x", ""]),
        ([" to=\n", " ", "x"], ["", " to=", "\n x", ""]),
    ],
    ids=["single_char_newline", "to_newline", "to_eq_newline"],
)
def test_musespark_single_newline_prefix_releases_on_next_whitespace_delta(
    musespark_sample_tools, deltas, expected
):
    r"""A held buffer ending in a single newline after non-whitespace must not bypass scanning.

    `$` in `_HEADER_PREFIX_RE` matches before a final `\n`, so `t\n` is held while
    `t\n\n` releases `t` immediately on the second whitespace delta rather than
    waiting for the next non-whitespace delta or `finish()`.
    """
    parser = MuseSparkToolParser()
    emissions = [
        parser.parse_streaming_increment(delta, musespark_sample_tools).normal_text
        for delta in deltas
    ]
    emissions.append(parser.finish(musespark_sample_tools).normal_text)
    assert emissions == expected


def test_musespark_finish_releases_deferred_trailing_whitespace(
    musespark_sample_tools: list[ChatCompletionToolsParam],
) -> None:
    parser = MuseSparkToolParser()
    streamed = "".join(
        parser.parse_streaming_increment(delta, musespark_sample_tools).normal_text
        for delta in ["Answer:", " ", " ", "\n"]
    )
    assert streamed == "Answer:"
    finished = parser.finish(musespark_sample_tools)
    assert streamed + finished.normal_text == "Answer:  \n"
    assert finished.calls == []
    assert parser.finish(musespark_sample_tools).normal_text == ""


@pytest.mark.parametrize("run_char", [" ", "\n"], ids=["spaces", "newlines"])
@pytest.mark.parametrize("stream", list(_WHITESPACE_RUN_STREAMS))
def test_musespark_streamed_whitespace_run_is_scanned_a_bounded_number_of_times(
    monkeypatch, musespark_sample_tools, stream, run_char
):
    """A streamed whitespace run is rescanned a bounded number of times.

    The run is held while a header could still follow it. Rescanning the held
    run on every delta made the stream quadratic in the run's length:
    doubling the run quadrupled the characters scanned.
    """
    make_text, make_normal, expected_calls = _WHITESPACE_RUN_STREAMS[stream]
    scanned = {}
    for n in (8_000, 16_000):
        parser = MuseSparkToolParser()
        lengths = []
        strip_header = parser._strip_header

        def recording_strip_header(safe, lengths=lengths, strip_header=strip_header):
            lengths.append(len(safe))
            return strip_header(safe)

        monkeypatch.setattr(parser, "_strip_header", recording_strip_header)
        text = make_text(run_char * n)
        normal, calls = _stream_through_reasoning_parser(parser, musespark_sample_tools, text)
        assert normal == make_normal(run_char * n)
        assert calls == expected_calls
        scanned[n] = sum(lengths)
        assert scanned[n] <= 3 * len(text)
    assert scanned[16_000] <= 2.5 * scanned[8_000]


def test_musespark_long_open_argument_is_parsed_once_per_closed_parameter(
    monkeypatch, musespark_sample_tools
):
    """The parameters are parsed only when one of them closes.

    While a value streams, nothing new can be emitted for it.
    """
    parser = MuseSparkToolParser()
    parsed_lengths = []
    parse_params = parser._parse_params

    def recording_parse_params(content, *args):
        parsed_lengths.append(len(content))
        return parse_params(content, *args)

    monkeypatch.setattr(parser, "_parse_params", recording_parse_params)
    code = "if a > b:\n    x = 1\n" * 1500
    text = musespark_block(musespark_invoke("get_weather", city="Paris", code=code, days="3"))
    _, calls = musespark_stream_chunks(parser, musespark_sample_tools, text, [4] * (len(text) // 4))
    assert [(i, n, json.loads(a)) for i, n, a in calls] == [
        (0, "get_weather", {"city": "Paris", "code": code, "days": 3})
    ]
    # Three parameters close, then the invoke: four parses, not one per delta.
    assert len(parsed_lengths) == 4


EQUIV_TEXTS = [
    f" to=get_weather{MS_M}{MS_WEATHER}{MS_EOT}",
    f" to=self{MS_M}think{MS_EOM}{MS_S}assistant to=get_weather{MS_M}{MS_WEATHER}{MS_EOM}"
    f"{MS_S}assistant to=get_time{MS_M}{MS_TIME}{MS_EOT}",
    f" to=commentary{MS_M}Let me check the weather.{MS_EOM}{MS_S}assistant to=get_weather{MS_M}{MS_WEATHER}{MS_EOT}",
    musespark_block(
        musespark_invoke(
            "get_weather", city="Paris", opts='{"units": ["c", "f"], "flags": {"verbose": true}}'
        ),
        musespark_invoke("get_time", tz="UTC"),
    ),
    f" to=user{MS_M}Plain answer with a < b | c and <|odd|> bits{MS_EOT}",
    f" to=user{MS_M}No tools here.{MS_EOT}",
    f" to=self{MS_M}think{MS_EOM}{MS_S}assistant to=user{MS_M}Hi{MS_EOT}",
    f"{MS_S}assistant to=user{MS_M}Hi{MS_EOM}{MS_S}assistant to=self{MS_M}secret{MS_EOT}",
    f" to=commentary{MS_M}Checking.{MS_EOM}{MS_S}assistant to=user{MS_M}Done.{MS_EOT}",
    f" to=self{MS_M}Plan: {MS_WEATHER}{MS_EOM}{MS_S}assistant to=user{MS_M}Done.{MS_EOT}",
    f" to=self{MS_M}{MS_TIME}{MS_EOM}{MS_S}assistant to=get_weather{MS_M}{MS_WEATHER}{MS_EOT}",
    *(musespark_strict_call("get_weather", {"code": value}) for value in MS_MARKUP_VALUES),
    MS_FRAMING_IN_XML_TEXT,
    *(text for text, _ in MS_UNCLOSED_STRING_TEXTS.values()),
    *MS_UNCLOSED_BLOCK_TEXTS.values(),
    *(text for text, _, _ in MS_SPLIT_TAG_TEXTS.values()),
    *MS_QUOTED_END_TEXTS.values(),
    *MS_STRAY_END_TEXTS.values(),
    *(musespark_xml_code_call(value) for value in [*MS_MESSAGE_END_VALUES, *MS_HEADER_VALUES]),
    *(text for text, _ in MS_OPENING_TAG_TEXTS.values()),
    MS_ODD_QUOTE_TEXT,
    f" to=get_time{MS_M}{MS_STRICT_TIME.begin}",
]


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("text", EQUIV_TEXTS)
def test_musespark_stream_matches_detect_and_parse(seed, text, musespark_sample_tools):
    rng = random.Random(seed)
    chunks, remaining = [], len(text)
    while remaining > 0:
        n = min(rng.randint(1, 9), remaining)
        chunks.append(n)
        remaining -= n
    expected = MuseSparkToolParser().detect_and_parse(text, musespark_sample_tools)
    normal, calls = musespark_stream_chunks(
        MuseSparkToolParser(), musespark_sample_tools, text, chunks
    )
    assert normal.strip() == expected.normal_text
    assert [(i, n, json.loads(a)) for i, n, a in calls] == musespark_calls_as_dicts(expected.calls)


@pytest.mark.parametrize("text", EQUIV_TEXTS)
def test_musespark_one_delta_matches_detect_and_parse(text, musespark_sample_tools):
    """A delta can hold several whole messages.

    A larger stream interval, or speculative decoding accepting many tokens at
    once, coalesces messages into one delta; every header in it, including a
    later ` to=self`, is still stripped.
    """
    expected = MuseSparkToolParser().detect_and_parse(text, musespark_sample_tools)
    normal, calls = musespark_stream_chunks(
        MuseSparkToolParser(), musespark_sample_tools, text, [len(text)]
    )
    assert normal.strip() == expected.normal_text
    assert [(i, n, json.loads(a)) for i, n, a in calls] == musespark_calls_as_dicts(expected.calls)
    assert "think" not in normal and "secret" not in normal and "to=" not in normal


@pytest.mark.parametrize("seed", range(10))
def test_musespark_reasoning_then_tool_parser_chain_streaming(seed, musespark_sample_tools):
    """Check the reasoning-to-tool parser chain end to end.

    The serving layer feeds the reasoning parser's content deltas into the
    tool parser (postprocess_handlers.py).
    """
    text = (
        f" to=self{MS_M}Think.{MS_EOM}{MS_S}assistant to=commentary{MS_M}Looking up.{MS_EOM}"
        f"{MS_S}assistant to=get_weather{MS_M}{MS_WEATHER}{MS_EOM}"
        f"{MS_S}assistant to=get_time{MS_M}{MS_TIME}{MS_EOT}"
    )
    rng = random.Random(seed)
    rp, tp = MuseSparkReasoningParser(), MuseSparkToolParser()
    reasoning, normal, names, args = [], [], {}, {}
    pos = 0
    while pos < len(text):
        n = min(rng.randint(1, 8), len(text) - pos)
        r = rp.parse_delta(text[pos : pos + n])
        pos += n
        reasoning.append(r.reasoning_content)
        t = (
            tp.parse_streaming_increment(r.content, musespark_sample_tools)
            if r.content
            else StreamingParseResult()
        )
        normal.append(t.normal_text)
        for c in t.calls:
            if c.name:
                names[c.tool_index] = c.name
            else:
                args[c.tool_index] = args.get(c.tool_index, "") + c.parameters
    tail = rp.finish()
    reasoning.append(tail.reasoning_content)
    t = (
        tp.parse_streaming_increment(tail.content, musespark_sample_tools)
        if tail.content
        else StreamingParseResult()
    )
    t2 = tp.finish(musespark_sample_tools)
    for res in (t, t2):
        normal.append(res.normal_text)
        for c in res.calls:
            if c.name:
                names[c.tool_index] = c.name
            else:
                args[c.tool_index] = args.get(c.tool_index, "") + c.parameters
    assert "".join(reasoning) == "Think."
    assert "".join(normal) == "Looking up."
    assert names == {0: "get_weather", 1: "get_time"}
    assert json.loads(args[0]) == {"city": "Paris", "days": 3, "metric": True}
    assert json.loads(args[1]) == {"tz": "UTC"}


@pytest.mark.parametrize("value", MS_BLOCK_MARKUP_VALUES)
def test_musespark_reasoning_then_tool_parser_chain_keeps_markup_in_json_strings(
    value: str, musespark_sample_tools: list[ChatCompletionToolsParam]
) -> None:
    """The reasoning parser passes the block markup in a JSON string on to the tool parser.

    The reasoning parser ends a tool message at the first `<|eom|>`, `<|eot|>`
    or `<|start|>`, also in a JSON string. Thus only the block markup is safe
    in a JSON string when both parsers run.
    """
    text = musespark_strict_call("get_weather", {"code": value, "days": 2})
    expected = [(0, "get_weather", {"code": value, "days": 2})]
    one_shot = MuseSparkToolParser().detect_and_parse(
        MuseSparkReasoningParser().parse(text).content, musespark_sample_tools
    )
    assert musespark_calls_as_dicts(one_shot.calls) == expected
    normal, calls = _stream_through_both_parsers(text, musespark_sample_tools)
    assert calls == expected
    assert normal == ""


def test_musespark_reasoning_then_tool_parser_chain_keeps_a_tool_header_in_an_xml_value(
    musespark_sample_tools: list[ChatCompletionToolsParam],
) -> None:
    """The reasoning parser passes on the header of a tool message, also one that a value quotes.

    The tool parser keeps that header in the value, as it does without the
    reasoning parser.
    """
    value = f"a{MS_S}assistant to=get_time{MS_M}b"
    text = musespark_xml_code_call(value)
    expected = [(0, "get_weather", {"code": value})]
    one_shot = MuseSparkToolParser().detect_and_parse(
        MuseSparkReasoningParser().parse(text).content, musespark_sample_tools
    )
    assert musespark_calls_as_dicts(one_shot.calls) == expected
    assert one_shot.normal_text == "Done."
    normal, calls = _stream_through_both_parsers(text, musespark_sample_tools)
    assert calls == expected
    assert normal.strip() == "Done."


def test_musespark_streaming_nested_param_tag_inside_open_param_name() -> None:
    """An embedded `<atem:parameter>` inside an unclosed parameter name stays intact across chunks."""
    embedded_key = "key<atem:parameter name=a>9</atem:parameter>"
    tools = [
        ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="f",
                parameters={
                    "type": "object",
                    "properties": {
                        "a": {"type": "integer"},
                        embedded_key: {"type": "integer"},
                    },
                },
            ),
        )
    ]
    chunk1 = (
        '<atem:function_calls><atem:invoke name="f">'
        '<atem:parameter name="a">1</atem:parameter>\n'
        '<atem:parameter name="key<atem:parameter name=a>9</atem:parameter>'
    )
    chunk2 = '">42</atem:parameter></atem:invoke></atem:function_calls>'
    expected = [(0, "f", {"a": 1, embedded_key: 42})]

    whole = MuseSparkToolParser().detect_and_parse(chunk1 + chunk2, tools)
    assert musespark_calls_as_dicts(whole.calls) == expected

    parser = MuseSparkToolParser()
    results = [
        parser.parse_streaming_increment(chunk1, tools),
        parser.parse_streaming_increment(chunk2, tools),
        parser.finish(tools),
    ]
    _, calls = musespark_join_stream(results)
    assert [(i, n, json.loads(a)) for i, n, a in calls] == expected


def test_musespark_streaming_skips_duplicate_param_before_decoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cross-chunk duplicate parameter names are ignored before JSON decoding."""
    import tensorrt_llm.serve.parsers.tool.musespark_parser as musespark_mod

    tools = [
        ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="f",
                parameters={"type": "object", "properties": {"a": {"type": "integer"}}},
            ),
        )
    ]
    deep_dup = "[" * 10_000 + "]" * 10_000
    chunk1 = (
        '<atem:function_calls><atem:invoke name="f"><atem:parameter name="a">1</atem:parameter>'
    )
    chunk2 = f'<atem:parameter name="a">{deep_dup}</atem:parameter>'

    orig_parse_param_value = musespark_mod._parse_param_value
    decoded_raw_values: list[str] = []

    def spy_parse_param_value(raw, *args, **kwargs):
        decoded_raw_values.append(raw)
        return orig_parse_param_value(raw, *args, **kwargs)

    monkeypatch.setattr(musespark_mod, "_parse_param_value", spy_parse_param_value)

    parser = MuseSparkToolParser()
    results = [
        parser.parse_streaming_increment(chunk1, tools),
        parser.parse_streaming_increment(chunk2, tools),
        parser.finish(tools),
    ]
    _, calls = musespark_join_stream(results)
    assert decoded_raw_values == ["1"]
    assert deep_dup not in decoded_raw_values
    assert [(i, n, json.loads(a)) for i, n, a in calls] == [(0, "f", {"a": 1})]


def test_infer_type_from_json_schema_null_only_type_array_consistency() -> None:
    """`type: ["null"]` falls back to `"string"` consistently across direct, `$ref`, and `anyOf`."""
    from tensorrt_llm.serve.parsers.tool.utils import infer_type_from_json_schema

    direct = {"type": ["null"]}
    root = {
        "$defs": {"N": {"type": ["null"]}},
        "properties": {
            "ref": {"$ref": "#/$defs/N"},
            "any": {"anyOf": [{"type": ["null"]}]},
        },
    }
    assert infer_type_from_json_schema(direct) == "string"
    assert infer_type_from_json_schema(root["properties"]["ref"], root=root) == "string"
    assert infer_type_from_json_schema(root["properties"]["any"], root=root) == "string"


def test_cyclic_ref_type_inference_is_independent_of_parameter_order() -> None:
    """Shared schema cache never lets cyclic `$ref` entry order alter another parameter's type."""
    from tensorrt_llm.serve.parsers.tool.utils import infer_type_from_json_schema

    root = {
        "$defs": {
            "A": {"anyOf": [{"$ref": "#/$defs/B"}, {"type": "integer"}]},
            "B": {"anyOf": [{"$ref": "#/$defs/A"}, {"type": "number"}]},
        },
        "properties": {
            "a": {"$ref": "#/$defs/A"},
            "b": {"$ref": "#/$defs/B"},
        },
    }
    cache_ab: dict = {}
    t_a1 = infer_type_from_json_schema(root["properties"]["a"], root=root, cache=cache_ab)
    t_b1 = infer_type_from_json_schema(root["properties"]["b"], root=root, cache=cache_ab)

    cache_ba: dict = {}
    t_b2 = infer_type_from_json_schema(root["properties"]["b"], root=root, cache=cache_ba)
    t_a2 = infer_type_from_json_schema(root["properties"]["a"], root=root, cache=cache_ba)

    assert (t_a1, t_b1) == ("integer", "integer")
    assert (t_a2, t_b2) == ("integer", "integer")
    ext_a = dict(root["$defs"]["A"])
    ext_b = dict(root["$defs"]["B"])
    assert infer_type_from_json_schema(ext_a, root=root, cache=cache_ab) == t_a1
    assert infer_type_from_json_schema(ext_b, root=root, cache=cache_ab) == t_b1

    # Cached None on a $ref target must not hide sibling enum/properties/items on a wrapper.
    sib_root = {
        "$defs": {"K": {"minLength": 1}},
        "properties": {
            "a": {"$ref": "#/$defs/K"},
            "b": {"$ref": "#/$defs/K", "enum": ["123", "234"]},
        },
    }
    sib_cache: dict = {}
    assert (
        infer_type_from_json_schema(sib_root["properties"]["a"], root=sib_root, cache=sib_cache)
        is None
    )
    assert (
        infer_type_from_json_schema(sib_root["properties"]["b"], root=sib_root, cache=sib_cache)
        == "string"
    )


def test_cyclic_ref_scc_topological_eval_and_caching(monkeypatch) -> None:
    """Iterative DFS with closed-subtree memoization preserves exact cyclic semantics and O(V+E)."""
    from tensorrt_llm.serve.parsers.tool import utils as tool_utils

    infer = tool_utils.infer_type_from_json_schema

    def ref(name: str) -> dict[str, str]:
        return {"$ref": f"#/$defs/{name}"}

    # 1) Cyclic child settling to integer must not leave a stale "string" on an enclosing anyOf.
    p21_root = {
        "$defs": {
            "C": {"anyOf": [ref("D"), {"type": "integer"}]},
            "D": ref("C"),
        },
        "properties": {
            "a": {"anyOf": [ref("C"), {"allOf": [ref("D")]}]},
            "c": ref("C"),
        },
    }
    for order in (("a", "c"), ("c", "a")):
        cache: dict = {}
        got = {k: infer(p21_root["properties"][k], root=p21_root, cache=cache) for k in order}
        assert got == {"a": "integer", "c": "integer"}

    # 2) Acyclic ancestor depending on multiple cyclic SCCs must not truncate valid transitions.
    p22_root = {
        "$defs": {
            "C": {"anyOf": [ref("D"), {"type": "integer"}]},
            "D": ref("C"),
            "E": {"anyOf": [ref("F0"), {"type": "string"}]},
            "F0": ref("F1"),
            "F1": ref("E"),
        },
        "properties": {
            "a": {"anyOf": [ref("C"), ref("E"), {"$ref": "#/properties/p"}]},
            "p": {"anyOf": [ref("F0"), ref("D"), {"type": "boolean"}]},
        },
    }
    for order in (("a", "p"), ("p", "a")):
        cache = {}
        got = {k: infer(p22_root["properties"][k], root=p22_root, cache=cache) for k in order}
        assert got == {"a": "string", "p": "string"}

    orig_resolve = tool_utils._resolve_local_ref
    ref_calls = [0]

    def _counting_resolve(*args, **kwargs):
        ref_calls[0] += 1
        return orig_resolve(*args, **kwargs)

    monkeypatch.setattr(tool_utils, "_resolve_local_ref", _counting_resolve)

    # 3) Shared cyclic ring anchored by an external non-string allOf branch traverses once.
    n_nodes, n_params = 256, 16
    ring_defs = {f"N{i}": {"anyOf": [ref(f"N{i + 1}")]} for i in range(n_nodes - 1)}
    ring_defs[f"N{n_nodes - 1}"] = {"allOf": [ref("N0"), {"type": "integer"}]}
    ring_root = {
        "$defs": ring_defs,
        "properties": {f"p{j}": {"anyOf": [ref("N0")]} for j in range(n_params)},
    }
    ref_calls[0] = 0
    ring_cache: dict = {}
    ring_types = [
        infer(ring_root["properties"][f"p{j}"], root=ring_root, cache=ring_cache)
        for j in range(n_params)
    ]
    assert ring_types == ["integer"] * n_params
    assert ref_calls[0] <= n_nodes + n_params + 4

    # 4) Deep $ref chain into an order-dependent cycle wrapped in single, nested,
    #    sibling-enum, or multi-branch diamond combinators traverses the chain once.
    chain_defs = {f"N{i}": ref(f"N{i + 1}") for i in range(255)}
    chain_defs["N255"] = ref("A")
    chain_defs["A"] = {"anyOf": [ref("B"), {"type": "integer"}]}
    chain_defs["B"] = {"anyOf": [ref("A"), {"type": "boolean"}]}
    for make_param in (
        lambda: {"anyOf": [ref("N0")]},
        lambda: {"anyOf": [{"allOf": [ref("N0")]}, {"type": "null"}]},
        lambda: {"anyOf": [ref("N0")], "enum": ["123"]},
        lambda: {"anyOf": [ref("N0"), {"allOf": [ref("N0")]}]},
    ):
        nested_root = {
            "$defs": chain_defs,
            "properties": {f"p{j}": make_param() for j in range(n_params)},
        }
        expected = infer(nested_root["properties"]["p0"], root=nested_root)
        ref_calls[0] = 0
        nested_cache: dict = {}
        nested_types = [
            infer(nested_root["properties"][f"p{j}"], root=nested_root, cache=nested_cache)
            for j in range(n_params)
        ]
        assert nested_types == [expected] * n_params
        assert ref_calls[0] <= 260 + 2 * n_params

    # 5) Acyclic deep $ref chain wrapped in anyOf with string short-circuit traverses once.
    acyclic_defs = {f"N{i}": ref(f"N{i + 1}") for i in range(255)}
    acyclic_defs["N255"] = ref("A")
    acyclic_defs["A"] = {"anyOf": [{"type": "integer"}]}
    acyclic_root = {
        "$defs": acyclic_defs,
        "properties": {
            f"p{j}": {"anyOf": [ref("N0"), {"type": "string"}]} for j in range(n_params)
        },
    }
    ref_calls[0] = 0
    acyclic_cache: dict = {}
    acyclic_types = [
        infer(acyclic_root["properties"][f"p{j}"], root=acyclic_root, cache=acyclic_cache)
        for j in range(n_params)
    ]
    assert acyclic_types == ["string"] * n_params
    assert ref_calls[0] <= 260 + n_params

    # 6) Long alternating cyclic chains converge without arbitrary update-count truncation.
    for chain_len in (5, 8, 12, 16):
        alt_defs: dict = {"0": {"allOf": [{"type": "integer"}, ref("1")]}}
        for i in range(1, chain_len + 1):
            node: dict = {
                **ref(str(i - 1)),
                "anyOf": [{"type": "string"}, {"type": "integer"}]
                if i % 2
                else [{"type": "integer"}],
            }
            if i < chain_len:
                node["allOf"] = [ref(str(i + 1))]
            alt_defs[str(i)] = node
        alt_root = {
            "$defs": alt_defs,
            "properties": {"p": {"anyOf": [ref("0"), ref(str(chain_len))]}},
        }
        assert infer(alt_root["properties"]["p"], root=alt_root, cache={}) == "integer"

    # 7) Cyclic SCC node with transient string reversion settles to integer.
    revert_root = {
        "$defs": {
            "0": {"anyOf": [ref("1"), ref("3")]},
            "1": {"allOf": [{"type": "integer"}, ref("0"), ref("2")]},
            "2": {"allOf": [ref("1"), ref("3")]},
            "3": ref("2"),
        },
        "properties": {"x": ref("0")},
    }
    assert infer(revert_root["properties"]["x"], root=revert_root, cache={}) == "integer"

    # 8) $ref / anyOf nodes with sibling allOf stay order-invariant under shared caching.
    for sib_root in (
        {
            "$defs": {
                "A": {"anyOf": [{"type": "integer"}], "allOf": [ref("B")]},
                "B": {"anyOf": [ref("C"), {"type": "integer"}]},
                "C": {"allOf": [ref("B")]},
            },
            "properties": {"x": ref("A"), "y": {"anyOf": [ref("A"), ref("C")]}},
        },
        {
            "$defs": {
                "T": {"type": "integer"},
                "A": {**ref("T"), "allOf": [ref("B")]},
                "B": {"anyOf": [ref("C"), {"type": "integer"}]},
                "C": {"allOf": [ref("B")]},
            },
            "properties": {
                "x": ref("A"),
                "y": {"anyOf": [{"allOf": [ref("A")]}, ref("C")]},
            },
        },
    ):
        for order in (("x", "y"), ("y", "x")):
            cache = {}
            for k in order:
                got = infer(sib_root["properties"][k], root=sib_root, cache=cache)
                expected = infer(sib_root["properties"][k], root=sib_root)
                assert got == expected

    # 9) Branching cyclic rings and diamond-in-ring graphs stay O(|V| + |E|),
    #    default cache=None stays linear on branching DAGs, and chains of
    #    self-loops keep O(|V|) cache metadata (one shared cyclic-member set).
    ring_n = 20
    branch_ring_root = {
        "$defs": {
            str(i): {"anyOf": [ref(str((i + 1) % ring_n)), ref(str((i + 1) % ring_n))]}
            for i in range(ring_n)
        },
        "properties": {"x": ref("0")},
    }
    ref_calls[0] = 0
    assert infer(branch_ring_root["properties"]["x"], root=branch_ring_root, cache={}) is None
    assert ref_calls[0] <= 2 * ring_n + 4

    diam_defs: dict = {}
    for i in range(ring_n):
        nxt = str((i + 1) % ring_n)
        diam_defs[f"A{i}"] = ref(nxt)
        diam_defs[f"B{i}"] = ref(nxt)
        diam_defs[str(i)] = {"anyOf": [ref(f"A{i}"), ref(f"B{i}")]}
    diam_ring_root = {"$defs": diam_defs, "properties": {"x": ref("0")}}
    ref_calls[0] = 0
    assert infer(diam_ring_root["properties"]["x"], root=diam_ring_root, cache={}) is None
    assert ref_calls[0] <= 4 * ring_n + 4

    dag_n = 20
    dag_defs: dict = {str(i): {"anyOf": [ref(str(i + 1)), ref(str(i + 1))]} for i in range(dag_n)}
    dag_defs[str(dag_n)] = {"type": "integer"}
    dag_root = {"$defs": dag_defs, "properties": {"x": ref("0")}}
    ref_calls[0] = 0
    assert infer(dag_root["properties"]["x"], root=dag_root) == "integer"
    assert ref_calls[0] <= 2 * dag_n + 4

    loop_n = 256
    loop_defs: dict = {str(i): {"anyOf": [ref(str(i)), ref(str(i + 1))]} for i in range(loop_n)}
    loop_defs[str(loop_n)] = {"type": "integer"}
    loop_root = {"$defs": loop_defs, "properties": {"x": ref("0")}}
    loop_cache: dict = {}
    assert infer(loop_root["properties"]["x"], root=loop_root, cache=loop_cache) == "integer"
    assert len(loop_cache) <= 3 * loop_n + 4
    assert all(v is None or isinstance(v, str) for v in loop_cache.values())

    # 10) Multi-back-edge branching rings and independent cyclic subgraphs stay O(|V| + |E|).
    dbl_defs: dict = {
        str(i): {"anyOf": [ref(str(i + 1)), ref(str(i + 1))]} for i in range(ring_n - 1)
    }
    dbl_defs[str(ring_n - 1)] = {"anyOf": [ref("0"), ref("1")]}
    dbl_root = {"$defs": dbl_defs, "properties": {"x": ref("0")}}
    ref_calls[0] = 0
    assert infer(dbl_root["properties"]["x"], root=dbl_root, cache={}) is None
    assert ref_calls[0] <= 2 * ring_n + 4

    indep_defs: dict = {
        str(i): {"anyOf": [ref(str(i + 1)), ref(str(i + 1))]} for i in range(ring_n)
    }
    indep_defs[str(ring_n)] = {"anyOf": [ref(str(ring_n))], "enum": [1]}
    indep_defs["A"] = ref("B")
    indep_defs["B"] = {"anyOf": [ref("A"), ref("0")]}
    indep_root = {"$defs": indep_defs, "properties": {"x": {"anyOf": [ref("A"), ref("B")]}}}
    ref_calls[0] = 0
    assert infer(indep_root["properties"]["x"], root=indep_root, cache={}) == "integer"
    assert ref_calls[0] <= 2 * ring_n + 10

    # 11) Intersecting cyclic SCCs, dead allOf branches, and multi-entry rings stay O(|V|+|E|)
    #     and cache-order-invariant.
    inter_root = {
        "$defs": {
            "R": {"anyOf": [ref("G"), ref("F"), ref("X")]},
            "G": {"anyOf": [ref("R"), ref("H")]},
            "H": {**ref("X"), "allOf": [ref("F")]},
            "X": {"anyOf": [ref("G"), {"type": "integer"}]},
            "F": ref("G"),
        },
        "properties": {k: ref(k) for k in ("R", "G", "H", "X", "F")},
    }
    for order in (("R", "G", "H", "X", "F"), ("F", "X", "H", "G", "R")):
        inter_cache: dict = {}
        for k in order:
            got = infer(inter_root["properties"][k], root=inter_root, cache=inter_cache)
            exp = infer(inter_root["properties"][k], root=inter_root)
            assert got == exp

    for dead_root in (
        {
            "$defs": {
                "R": {"anyOf": [ref("C"), ref("D")]},
                "C": {"anyOf": [ref("R"), {"type": "integer"}]},
                "D": {"allOf": [ref("R")]},
            },
            "properties": {"x": ref("R")},
        },
        {
            "$defs": {
                "R": {"anyOf": [ref("D"), ref("C")]},
                "C": {"anyOf": [ref("R"), {"type": "integer"}]},
                "D": {"allOf": [ref("R")]},
            },
            "properties": {"x": ref("R")},
        },
    ):
        assert infer(dead_root["properties"]["x"], root=dead_root, cache={}) == "integer"

    # Fixed-point consistency: an SCC allOf whose child upgrades to "string" must not retain
    # a stale non-string type, and must match an equivalent external copy.
    stale_allof_root = {
        "$defs": {
            "A": {"allOf": [ref("B")]},
            "B": {"anyOf": [ref("C")], "properties": {}},
            "C": {**ref("A"), "enum": ["123"]},
        },
        "properties": {"a": ref("A"), "b": ref("B"), "c": ref("C")},
    }
    stale_cache: dict = {}
    assert [
        infer(stale_allof_root["properties"][k], root=stale_allof_root, cache=stale_cache)
        for k in ("a", "b", "c")
    ] == ["string", "string", "string"]
    ext_a_copy = dict(stale_allof_root["$defs"]["A"])
    assert infer(ext_a_copy, root=stale_allof_root, cache=stale_cache) == "string"

    # Malformed empty string `"type": ""` must be ignored consistently in both cyclic and acyclic paths.
    empty_type_node = {"anyOf": [{"type": ""}, {"$ref": "#/a"}, {"type": "integer"}]}
    empty_type_root = {"a": empty_type_node}
    empty_type_cache: dict = {}
    assert infer(empty_type_node, root=empty_type_root, cache=empty_type_cache) == "integer"
    assert infer(dict(empty_type_node), root=empty_type_root, cache=empty_type_cache) == "integer"

    # Linear O(|V|+|E|) scaling on a chain of self-looping allOf nodes inside a single SCC.
    chain_n = 800
    allof_chain_defs = {
        "0": {"allOf": [ref("0"), ref(str(chain_n - 1))]},
        **{str(i): {"allOf": [ref(str(i)), ref(str(i - 1))]} for i in range(1, chain_n)},
    }
    allof_chain_root = {"$defs": allof_chain_defs}
    assert infer(allof_chain_defs["0"], root=allof_chain_root, cache={}) == "string"

    # Self-$ref and multi-node $ref cycles with Draft 2020-12 sibling keywords
    # must fall back to sibling combinators/enum/properties in priority order,
    # and once a higher-priority $ref target resolves non-None outside a pure
    # higher-tier cycle, lower sibling fallbacks (e.g. "string") must not leak.
    for c_sib in (
        {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        {"oneOf": [{"type": "string"}, {"type": "integer"}]},
        {"enum": ["a", 1]},
    ):
        abc_defs = {
            "A": {**ref("B"), "anyOf": [ref("A")], "allOf": [{"type": "integer"}]},
            "B": {**ref("A"), "anyOf": [ref("C")]},
            "C": {**ref("A"), **c_sib},
        }
        abc_root = {"$defs": abc_defs}
        for order in (("A", "B", "C"), ("C", "B", "A"), ("B", "C", "A")):
            abc_cache: dict = {}
            assert {k: infer(abc_defs[k], root=abc_root, cache=abc_cache) for k in order} == {
                "A": "integer",
                "B": "integer",
                "C": "integer",
            }
            for k in ("A", "B", "C"):
                assert infer(dict(abc_defs[k]), root=abc_root, cache=abc_cache) == "integer"
    for schema_x, expected in [
        ({"$ref": "#/$defs/x", "anyOf": [{"type": "integer"}]}, "integer"),
        ({"$ref": "#/$defs/x", "oneOf": [{"type": "integer"}]}, "integer"),
        ({"$ref": "#/$defs/x", "allOf": [{"type": "integer"}]}, "integer"),
        (
            {"$ref": "#/$defs/x", "anyOf": [{"type": "integer"}], "properties": {}},
            "integer",
        ),
        (
            {"$ref": "#/$defs/x", "anyOf": [{"type": "string"}], "enum": [123]},
            "string",
        ),
        (
            {"$ref": "#/$defs/x", "anyOf": [{"$ref": "#/$defs/x"}], "enum": [123]},
            "integer",
        ),
    ]:
        sib_root = {"$defs": {"x": schema_x}}
        assert infer(sib_root["$defs"]["x"], root=sib_root, cache={}) == expected

    two_node_ref_root = {
        "$defs": {
            "x": {"$ref": "#/$defs/y", "anyOf": [{"type": "integer"}]},
            "y": {"$ref": "#/$defs/x"},
        }
    }
    for order in (("x", "y"), ("y", "x")):
        c_two: dict = {}
        assert [
            infer(two_node_ref_root["$defs"][k], root=two_node_ref_root, cache=c_two) for k in order
        ] == ["integer", "integer"]

    # High-fanout hub/fallback graph must produce identical exact type ("string")
    # independent of fanout size (no budget-dependent fallback to "object").
    for fanout_n in (1, 50, 200):
        f_defs: dict[str, object] = {"D0": {**ref("D0"), "allOf": [ref("hub")]}}
        for i in range(5):
            f_defs[f"B{i}"] = {"anyOf": [ref(f"D{i}"), ref("hub")]}
            if i < 4:
                f_defs[f"D{i + 1}"] = {"allOf": [ref(f"D{i + 1}"), ref(f"B{i}")]}
        f_defs["B4"] = {"anyOf": [ref("D4"), ref("hub"), ref("A")]}
        f_defs["hub"] = {"allOf": [ref("hub"), ref("B4")]}
        f_defs["A"] = {"anyOf": [ref("hub") for _ in range(fanout_n)], "properties": {}}
        assert infer(f_defs["hub"], root={"$defs": f_defs}, cache={}) == "string"

    # Alternating allOf/anyOf chain feeding a shared hub allOf must stay O(|V|+|E|).
    alt_n = 800
    alt_defs: dict = {"0": {"allOf": [ref("0")]}}
    for i in range(1, alt_n + 1):
        alt_defs[str(i)] = {"allOf": [ref(str(i)), ref(f"b{i}")]}
        alt_defs[f"b{i}"] = {"anyOf": [ref(str(i - 1)), {"type": "integer"}]}
    alt_defs["hub"] = {
        "allOf": [ref("b1")] + [{"allOf": [ref(f"b{i}")]} for i in range(2, alt_n + 1)]
    }
    alt_root = {"$defs": alt_defs}
    assert infer(alt_defs["hub"], root=alt_root, cache={}) == "string"

    # Split-SCC variant: a dying lower SCC (`dead`) kills `bridge` and splits an upper SCC
    # whose `hub` has `alt_n` dependents; must remain near-linear.
    split_defs: dict = {
        "dead": {"allOf": [ref("dead")]},
        "bridge": {
            "anyOf": [ref("dead"), ref("hub"), ref(str(alt_n))]
            + [{"allOf": [ref("hub")]} for _ in range(alt_n)]
        },
        "0": {"allOf": [ref("0"), ref("bridge")]},
    }
    for i in range(1, alt_n + 1):
        split_defs[str(i)] = {"allOf": [ref(str(i)), ref(f"b{i}")]}
        split_defs[f"b{i}"] = {"anyOf": [ref(str(i - 1)), {"type": "integer"}]}
    split_defs["hub"] = {
        "allOf": [ref("b1")] + [{"allOf": [ref(f"b{i}")]} for i in range(2, alt_n + 1)]
    }
    split_root = {"$defs": split_defs}
    assert infer(split_defs["hub"], root=split_root, cache={}) == "string"

    # Strongly-connected shared-chain variant (`b_i` references `hub`) so the
    # surviving component remains a single SCC across all `alt_n` waves.
    sc_defs: dict = {"0": {"allOf": [ref("0")]}}
    for i in range(1, alt_n + 1):
        sc_defs[str(i)] = {"allOf": [ref(str(i)), ref(f"b{i}")]}
        sc_defs[f"b{i}"] = {"anyOf": [ref(str(i - 1)), ref("hub"), {"type": "integer"}]}
    for i in range(1, alt_n + 1):
        sc_defs[f"c{i}"] = {"allOf": [ref(f"b{i}")] + ([ref(f"c{i + 1}")] if i < alt_n else [])}
    sc_defs["hub"] = {"allOf": [ref("hub") for _ in range(alt_n)] + [ref("c1")]}
    assert infer(sc_defs["hub"], root={"$defs": sc_defs}, cache={}) == "string"

    # Adversarial star, triangle-star, pointer-reset star, dual-hub reverse-wake,
    # and tiered-propagation chain topologies: verify exact results AND
    # deterministic operation-count scaling (no brittle wall-clock thresholds).
    from tensorrt_llm.serve.parsers.tool import utils as tool_utils

    def _run_counted(schema_node: dict[str, object], root_doc: dict[str, object], expected: str):
        stats: dict[str, int] = {}
        prev = tool_utils._SOLVER_STATS
        tool_utils._SOLVER_STATS = stats
        try:
            assert infer(schema_node, root=root_doc, cache={}) == expected
        finally:
            tool_utils._SOLVER_STATS = prev
        return stats

    def _build_star(s_n: int, *, tri: bool) -> dict[str, object]:
        s_defs: dict[str, object] = {"0": {"allOf": [ref("0")]}}
        s_hub: list[object] = []
        for k in range(s_n * s_n):
            if tri:
                s_defs[f"ta{k}"] = {"allOf": [ref("hub"), ref(f"tb{k}")]}
                s_defs[f"tb{k}"] = {"allOf": [ref("hub"), ref(f"ta{k}")]}
                s_hub.append(ref(f"ta{k}"))
            else:
                s_defs[f"t{k}"] = {"allOf": [ref("hub"), ref(f"t{k}")]}
                s_hub.append(ref(f"t{k}"))
        tname = "ta" if tri else "t"
        for i in range(1, s_n + 1):
            s_defs[str(i)] = {"allOf": [ref(str(i)), ref(f"a{i}"), ref(f"b{i}")]}
            s_defs[f"a{i}"] = {"allOf": [ref(f"a{i}"), ref(str(i))]}
            s_defs[f"b{i}"] = {"anyOf": [ref(str(i - 1)), ref("hub"), {"type": "integer"}]}
            end_node: object = ref(f"b{i}")
            if i > 2:
                for j in range(4):
                    zkey = f"z{i}_{j}"
                    s_defs[zkey] = {"allOf": [end_node, ref(zkey)]}
                    end_node = ref(zkey)
            s_defs[f"y{i}"] = {
                "allOf": [end_node, ref("hub")] + [ref(f"{tname}{k}") for k in range(i + 8)]
            }
            s_hub.append(ref(f"y{i}"))
        s_defs["hub"] = {"allOf": s_hub}
        return s_defs

    for tri in (False, True):
        d10 = _build_star(10, tri=tri)
        d10_rep = _build_star(10, tri=tri)
        d20 = _build_star(20, tri=tri)
        st10 = _run_counted(d10["hub"], {"$defs": d10}, "string")
        st10_rep = _run_counted(d10_rep["hub"], {"$defs": d10_rep}, "string")
        st20 = _run_counted(d20["hub"], {"$defs": d20}, "string")
        # Traversal order and operation counts must be bit-for-bit deterministic
        # across independent allocations (no `id()` hash-order variance).
        assert st10 == st10_rep
        assert st20.get("lct_find_cand", 0) > 0
        assert st20.get("lct_attaches", 0) > 0
        # 4x edge growth (n=10 -> 20): O(|E|) scales ~3.3-3.6x, whereas O(n^3) scales ~8x.
        assert st20["lct_edge_scans"] < 4.5 * st10["lct_edge_scans"]

    # Subtree re-grounding wake-up: when `b` dies inside LCT and `x_i` detaches
    # to `goal`, waiters registered on descendant `c_i` of `x_i` must wake via
    # LCT `sub_wait` in O(n log n) with zero orphan kills.
    def _build_subtree_wake(s_n: int) -> dict[str, object]:
        sw_defs: dict[str, object] = {
            "dead0": {"allOf": [ref("dead0")]},
            "dead_bridge": {"anyOf": [ref("dead0"), ref("b")]},
            "u1": {"allOf": [ref("u2"), ref("dead_bridge")]},
            "u2": {"allOf": [ref("u1")]},
            "b": {"anyOf": [ref("u1"), ref("top"), {"type": "integer"}]},
            "g0": {"allOf": [ref("top"), {"type": "integer"}]},
        }
        for j in range(1, 8):
            sw_defs[f"g{j}"] = {"allOf": [ref(f"g{j - 1}")]}
        sw_defs["goal"] = {"allOf": [ref("g7")]}
        all_r: list[object] = []
        for i in range(s_n):
            sw_defs[f"r{i}"] = {"allOf": [ref("b"), ref(f"c{i}")]}
            sw_defs[f"c{i}"] = {"allOf": [ref(f"x{i}")]}
            sw_defs[f"x{i}"] = {"allOf": [ref(f"r{i}"), ref("goal")]}
            all_r.append(ref(f"r{i}"))
        sw_defs["top"] = {"allOf": all_r + [ref("goal"), ref("b")]}
        return sw_defs

    sw40 = _build_subtree_wake(40)
    sw80 = _build_subtree_wake(80)
    swst40 = _run_counted(sw40["top"], {"$defs": sw40}, "integer")
    swst80 = _run_counted(sw80["top"], {"$defs": sw80}, "integer")
    assert swst80.get("lct_find_wait", 0) >= 80
    assert swst80.get("lct_orphan_kills", 0) == 0
    assert swst80["lct_wakes"] < 2.2 * swst40["lct_wakes"]
    assert swst80["lct_edge_scans"] < 2.2 * swst40["lct_edge_scans"]

    # Path A: hub with n^2 children + direct b1/b2 + wrapped z_3..z_n must keep
    # monotonic candidate pointers (no O(n^3) ptr reset on parent death).
    def _build_ptr_star(s_n: int) -> dict[str, object]:
        p_defs: dict[str, object] = {"0": {"allOf": [ref("0")]}}
        p_hub: list[object] = [ref(f"t{k}") for k in range(s_n * s_n)]
        for k in range(s_n * s_n):
            p_defs[f"t{k}"] = {"allOf": [ref("hub")]}
        for i in range(1, s_n + 1):
            p_defs[str(i)] = {"allOf": [ref(f"a{i}"), ref(f"b{i}")]}
            p_defs[f"a{i}"] = {"allOf": [ref(str(i))]}
            p_defs[f"b{i}"] = {"anyOf": [ref(str(i - 1)), ref("hub"), {"type": "integer"}]}
            if i <= 2:
                p_hub.append(ref(f"b{i}"))
            else:
                p_defs[f"z{i}"] = {"allOf": [ref(f"b{i}")]}
                p_hub.append(ref(f"z{i}"))
        p_defs["hub"] = {"allOf": p_hub}
        return p_defs

    p10 = _build_ptr_star(10)
    p20 = _build_ptr_star(20)
    pst10 = _run_counted(p10["hub"], {"$defs": p10}, "string")
    pst20 = _run_counted(p20["hub"], {"$defs": p20}, "string")
    assert pst20["lct_edge_scans"] < 5 * pst10["lct_edge_scans"]

    # Path B: dual hubs sharing a dying chain with n^2 grounded anyOf/allOf
    # dependents must not repeatedly wake already-grounded neighbors.
    for allof_w in (False, True):
        b_n = 20
        b_defs: dict[str, object] = {"0": {"allOf": [ref("0")]}}
        for i in range(1, b_n + 1):
            b_defs[str(i)] = {"allOf": [ref(f"a{i}"), ref(f"b{i}")]}
            b_defs[f"a{i}"] = {"allOf": [ref(str(i))]}
            b_ch: list[object] = [ref(str(i - 1)), ref("hub1"), ref("hub2"), {"type": "integer"}]
            if i == b_n:
                b_ch.extend(ref(f"w{k}") for k in range(b_n * b_n))
            b_defs[f"b{i}"] = {"anyOf": b_ch}
        b_defs["seed_s"] = {"type": "integer"}
        for k in range(b_n * b_n):
            b_defs[f"w{k}"] = (
                {"allOf": [ref("hub1"), ref("hub2"), ref("seed_s")]}
                if allof_w
                else {"anyOf": [ref("hub1"), ref("hub2"), {"type": "integer"}]}
            )
        h_ch = [ref(f"b{i}") for i in range(1, b_n + 1)]
        b_defs["hub1"] = {"allOf": list(h_ch)}
        b_defs["hub2"] = {"allOf": list(h_ch)}
        bst = _run_counted(b_defs["hub1"], {"$defs": b_defs}, "string")
        assert bst.get("lct_wakes", 0) == 0
        assert bst["lct_edge_scans"] < 10 * b_n

    # Combined Path A + Path B dual-hub topology: `h1` has `n` waiters on `h2`'s
    # subtree plus fresh grounded chain edges; must stay O(n) across all waves
    # without O(n^2) cross-wave repeated wakes or edge scans.
    def _build_dual_hub_waiter(d_n: int) -> dict[str, object]:
        d_defs: dict[str, object] = {"0": {"allOf": [ref("0")]}}
        for i in range(1, d_n + 1):
            d_defs[str(i)] = {"allOf": [ref(f"a{i}"), ref(f"b{i}")]}
            d_defs[f"a{i}"] = {"allOf": [ref(str(i))]}
            d_defs[f"b{i}"] = {
                "anyOf": [ref(str(i - 1)), ref("h1"), ref("h2"), {"type": "integer"}]
            }
        for k in range(d_n):
            d_defs[f"w{k}"] = {"allOf": [ref("h2")]}
        for i in range(3, d_n + 1):
            d_defs[f"z{i}"] = {"allOf": [ref(f"b{i}")]}
        h_edges = [ref(f"b{i}" if i <= 2 else f"z{i}") for i in range(1, d_n + 1)]
        d_defs["h1"] = {"allOf": [ref(f"w{k}") for k in range(d_n)] + list(h_edges)}
        d_defs["h2"] = {"allOf": list(h_edges)}
        return d_defs

    dh40 = _build_dual_hub_waiter(40)
    dh80 = _build_dual_hub_waiter(80)
    dhst40 = _run_counted(dh40["h2"], {"$defs": dh40}, "string")
    dhst80 = _run_counted(dh80["h2"], {"$defs": dh80}, "string")
    assert dhst80.get("lct_wakes", 0) <= 3 * 80
    assert dhst80["lct_edge_scans"] < 2.2 * dhst40["lct_edge_scans"]

    # Round-robin spare scanning + fresh-first pass: `h1` depends only on dying
    # `w_i` children of `h2` (and in the 3-layer variant `h1 -> w_i -> h2 -> u_i -> h3`).
    # Must stay strictly O(n) across all waves without O(n^2) repeated wakes.
    def _build_dying_waiter_hubs(d_n: int, *, three_layers: bool) -> dict[str, object]:
        d_defs: dict[str, object] = {"0": {"allOf": [ref("0")]}}
        for i in range(1, d_n + 1):
            d_defs[str(i)] = {"allOf": [ref(f"a{i}"), ref(f"b{i}")]}
            d_defs[f"a{i}"] = {"allOf": [ref(str(i))]}
            b_ch: list[object] = [ref(str(i - 1)), ref("h1"), ref("h2"), {"type": "integer"}]
            if three_layers:
                b_ch.append(ref("h3"))
            d_defs[f"b{i}"] = {"anyOf": b_ch}
            w_node: object = ref(str(i - 1))
            for _ in range(3):
                w_node = {"anyOf": [w_node]}
            d_defs[f"w{i}"] = {"anyOf": [ref("h2"), w_node]}
            if three_layers:
                u_node: object = ref(str(i - 1))
                for _ in range(3):
                    u_node = {"anyOf": [u_node]}
                d_defs[f"u{i}"] = {"anyOf": [ref("h3"), u_node]}
            z_node: object = ref(f"b{i}")
            for _ in range(5):
                z_node = {"allOf": [z_node]}
            d_defs[f"z{i}"] = z_node
        order = list(range(4, d_n + 1, 2)) + list(range(d_n if d_n % 2 else d_n - 1, 2, -2))
        d_defs["h1"] = {"allOf": [ref("b1"), ref("b2")] + [ref(f"w{i}") for i in order]}
        if three_layers:
            d_defs["h2"] = {"allOf": [ref("b1"), ref("b2")] + [ref(f"u{i}") for i in order]}
            d_defs["h3"] = {
                "allOf": [ref("b1"), ref("b2")] + [ref(f"z{i}") for i in range(3, d_n + 1)]
            }
        else:
            d_defs["h2"] = {
                "allOf": [ref("b1"), ref("b2")] + [ref(f"z{i}") for i in range(3, d_n + 1)]
            }
        return json.loads(json.dumps(d_defs))

    for three_layers, start_k in ((False, "h2"), (True, "h3")):
        dw40 = _build_dying_waiter_hubs(40, three_layers=three_layers)
        dw80 = _build_dying_waiter_hubs(80, three_layers=three_layers)
        dwst40 = _run_counted(dw40[start_k], {"$defs": dw40}, "string")
        dwst80 = _run_counted(dw80[start_k], {"$defs": dw80}, "string")
        assert dwst80["lct_wakes"] < 2.2 * dwst40["lct_wakes"]
        assert dwst80["lct_edge_scans"] < 2.2 * dwst40["lct_edge_scans"]
        assert dwst80["lct_orphan_visits"] < 2.2 * dwst40["lct_orphan_visits"]

    # Many empty orphans alongside one orphan with O(n) spare edges must not
    # trigger O(n^2) orphan-root re-scans across Pass 2 rounds.
    def _build_spare_with_empty_orphans(e_n: int) -> dict[str, object]:
        e_defs = _build_dying_waiter_hubs(3, three_layers=False)
        h1_all: list[object] = [ref("b1"), ref("b2")]
        b3_any: list[object] = list(e_defs["b3"]["anyOf"])  # type: ignore[index]
        for i in range(e_n):
            e_defs[f"t{i}"] = {"allOf": [ref("h2")]}
            h1_all.append(ref(f"t{i}"))
            e_defs[f"p{i}"] = {"allOf": [ref("b3"), ref(f"q{i}")]}
            e_defs[f"q{i}"] = {"allOf": [ref(f"p{i}")]}
            b3_any.append(ref(f"p{i}"))
        h1_all.append({"allOf": [ref("b3")]})
        e_defs["h1"] = {"allOf": h1_all}
        e_defs["b3"] = {"anyOf": b3_any}
        e_defs["h2"] = {"allOf": list(e_defs["h2"]["allOf"]) + [ref("p0")]}  # type: ignore[index]
        return json.loads(json.dumps(e_defs))

    eo80 = _build_spare_with_empty_orphans(80)
    eo160 = _build_spare_with_empty_orphans(160)
    eost80 = _run_counted(eo80["h2"], {"$defs": eo80}, "string")
    eost160 = _run_counted(eo160["h2"], {"$defs": eo160}, "string")
    assert eost160["lct_orphan_visits"] < 2.2 * eost80["lct_orphan_visits"]
    assert eost160["lct_wakes"] < 2.2 * eost80["lct_wakes"]
    assert eost160["lct_edge_scans"] < 2.2 * eost80["lct_edge_scans"]

    # Boundary nesting depth where `json.dumps(value)` succeeds on its own but
    # `json.dumps({"v": value})` hits CPython's C recursion limit must fall back
    # cleanly to the raw string in both whole-text and streaming paths.
    b_lo, b_hi = 1, 20000
    while b_lo < b_hi:
        b_mid = (b_lo + b_hi + 1) // 2
        b_cand = "[" * b_mid + "0" + "]" * b_mid
        try:
            b_parsed = json.loads(b_cand)
            json.dumps(b_parsed, allow_nan=False)
            b_lo = b_mid
        except RecursionError:
            b_hi = b_mid - 1
    boundary_raw = "[" * b_lo + "0" + "]" * b_lo
    b_parsed = json.loads(boundary_raw)
    json.dumps(b_parsed, allow_nan=False)
    with pytest.raises(RecursionError):
        json.dumps({"v": b_parsed}, allow_nan=False)
    b_tools = [
        ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="f",
                parameters={"type": "object", "properties": {"v": {"type": "array"}}},
            ),
        )
    ]
    b_text = musespark_block(musespark_invoke("f", v=boundary_raw))
    b_whole = MuseSparkToolParser().detect_and_parse(b_text, b_tools)
    _, b_stream = musespark_stream_chunks(MuseSparkToolParser(), b_tools, b_text, [128, 128])
    assert musespark_calls_as_dicts(b_whole.calls) == [(0, "f", {"v": boundary_raw})]
    assert [(i, n, json.loads(a)) for i, n, a in b_stream] == [(0, "f", {"v": boundary_raw})]

    # Tiered non-None propagation on a linear self-$ref + anyOf chain must scale
    # strictly linearly O(|V|+|E|), not quadratically O(n^2).
    def _build_nn_chain(c_n: int) -> dict[str, object]:
        c_defs: dict[str, object] = {
            str(i): {**ref(str(i)), "anyOf": [ref(str(i + 1))]} for i in range(c_n)
        }
        c_defs[str(c_n)] = {**ref(str(c_n)), "anyOf": [ref("0"), {"type": "integer"}]}
        return c_defs

    nn100 = _build_nn_chain(100)
    nn200 = _build_nn_chain(200)
    nst100 = _run_counted(nn100["0"], {"$defs": nn100}, "integer")
    nst200 = _run_counted(nn200["0"], {"$defs": nn200}, "integer")
    assert nst200["nn_commits"] >= 200
    assert nst200["nn_edge_visits"] < 2.2 * nst100["nn_edge_visits"]

    # Reverse $ref chain with independent `$ref` dicts (no object aliasing) must
    # stay strictly O((|V|+|E|) log |V|): linear on Theta(n) graphs and ~4x (not
    # 8x cubic) on Theta(n^2)-input self-ref fanout graphs.
    def _build_rev_nn_chain(c_n: int, *, fanout_count: int) -> dict[str, object]:
        return {
            str(i): {
                **ref(str(max(0, i - 1))),
                "anyOf": (
                    ([ref("0") for _ in range(fanout_count)] + [ref("1")])
                    if (fanout_count > 0 and i == 0)
                    else [ref(str(i + 1)) if i < c_n - 1 else {"type": "integer"}]
                ),
            }
            for i in range(c_n)
        }

    for fanout_fn, ratio_cap in (
        (lambda n: 0, 2.2),
        (lambda n: n, 2.2),
        (lambda n: n * n, 4.5),
    ):
        r40 = _build_rev_nn_chain(40, fanout_count=fanout_fn(40))
        r80 = _build_rev_nn_chain(80, fanout_count=fanout_fn(80))
        rst40 = _run_counted(r40["0"], {"$defs": r40}, "string")
        rst80 = _run_counted(r80["0"], {"$defs": r80}, "string")
        assert rst80.get("nn_tarjan_visits", 0) > 0
        assert rst80["nn_tarjan_visits"] < ratio_cap * rst40["nn_tarjan_visits"]
        assert rst80["nn_edge_visits"] < ratio_cap * rst40["nn_edge_visits"]

    # Simultaneous sink-SCC wave advancement: competing sibling sink SCCs (`C`
    # vs `D`) reachable from a mutual `$ref` cycle (`A <-> B`) must produce the
    # exact same types regardless of query order (`A -> B` vs `B -> A`), and
    # MuseSpark must parse identical typed arguments for both parameters.
    sym_defs = {
        "A": {**ref("B"), "anyOf": [ref("C")]},
        "B": {**ref("A"), "anyOf": [ref("D")]},
        "C": {"anyOf": [ref("C")], "allOf": [{"type": "integer"}, ref("A")]},
        "D": {"anyOf": [ref("D")], "allOf": [ref("B")]},
    }
    sym_root = {"$defs": sym_defs, "properties": {k: ref(k) for k in "AB"}}
    sym_c_ab: dict = {}
    sym_ab = (
        infer(sym_root["properties"]["A"], root=sym_root, cache=sym_c_ab),
        infer(sym_root["properties"]["B"], root=sym_root, cache=sym_c_ab),
    )
    sym_c_ba: dict = {}
    sym_ba = (
        infer(sym_root["properties"]["B"], root=sym_root, cache=sym_c_ba),
        infer(sym_root["properties"]["A"], root=sym_root, cache=sym_c_ba),
    )
    assert sym_ab == ("integer", "integer")
    assert sym_ba == ("integer", "integer")
    for prop_order in (("A", "B"), ("B", "A")):
        sym_tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="sym_fn",
                    parameters={
                        "type": "object",
                        "$defs": sym_defs,
                        "properties": {k: ref(k) for k in prop_order},
                    },
                ),
            )
        ]
        sym_text = musespark_block(musespark_invoke("sym_fn", A="123", B="123"))
        sym_parsed = MuseSparkToolParser().detect_and_parse(sym_text, sym_tools)
        assert musespark_calls_as_dicts(sym_parsed.calls) == [(0, "sym_fn", {"A": 123, "B": 123})]

    # 3-level priority upgrade: a node at BASE fallback whose tier-1 `anyOf`
    # reaches an independently resolved target outside a pure tier-1 cycle must
    # upgrade from BASE to tier-1 rather than leaking BASE's "string".
    three_lvl_defs = {
        "A": {**ref("B"), "anyOf": [ref("E")], "allOf": [{"type": "integer"}]},
        "B": ref("A"),
        "E": ref("A"),
        "C": {**ref("D"), "anyOf": [ref("A")], "allOf": [{"type": "string"}]},
        "D": ref("C"),
    }
    three_lvl_root = {"$defs": three_lvl_defs}
    c3: dict = {}
    assert {k: infer(three_lvl_defs[k], root=three_lvl_root, cache=c3) for k in three_lvl_defs} == {
        k: "integer" for k in three_lvl_defs
    }
    three_lvl_copies = {k: dict(three_lvl_defs[k]) for k in three_lvl_defs}
    assert {
        k: infer(three_lvl_copies[k], root=three_lvl_root, cache=c3) for k in three_lvl_defs
    } == {k: "integer" for k in three_lvl_defs}

    # Bare `if` without `then`/`else` is a JSON Schema no-op and must not admit null.
    bare_if_tools = [
        ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="f",
                parameters={
                    "type": "object",
                    "properties": {
                        "x": {"anyOf": [{"type": "string"}, {"if": {"type": "integer"}}]}
                    },
                },
            ),
        )
    ]
    bare_if_res = MuseSparkToolParser().detect_and_parse(
        musespark_block(musespark_invoke("f", x="null")), bare_if_tools
    )
    assert musespark_calls_as_dicts(bare_if_res.calls) == [(0, "f", {"x": "null"})]

    orig_solve = tool_utils._solve_scc
    scc_calls = [0]

    def _counting_solve(*args, **kwargs):
        scc_calls[0] += 1
        return orig_solve(*args, **kwargs)

    monkeypatch.setattr(tool_utils, "_solve_scc", _counting_solve)
    multi_n = 256
    multi_defs: dict = {f"N{i}": ref(f"N{(i + 1) % multi_n}") for i in range(multi_n)}
    multi_defs["N0"] = {"anyOf": [ref("N1"), {"type": "integer"}]}
    multi_root = {
        "$defs": multi_defs,
        "properties": {f"p{i}": ref(f"N{i}") for i in range(multi_n)},
    }
    scc_calls[0] = 0
    ref_calls[0] = 0
    multi_cache: dict = {}
    multi_types = [
        infer(multi_root["properties"][f"p{i}"], root=multi_root, cache=multi_cache)
        for i in range(multi_n)
    ]
    assert multi_types == ["integer"] * multi_n
    assert scc_calls[0] == 1
    assert ref_calls[0] <= 2 * multi_n + 4

    # 12) Streaming retains bounded schema caches across chunks even when callers rebuild
    #     Tool/FunctionDefinition wrappers (shallow-copying parameters) per chunk, and
    #     MiniMax-M3 rejects non-finite numbers under deep $ref schemas.
    stream_n = 64
    stream_defs: dict = {f"N{i}": ref(f"N{i + 1}") for i in range(stream_n - 1)}
    stream_defs[f"N{stream_n - 1}"] = {"type": "integer"}
    shared_params = {
        "type": "object",
        "$defs": stream_defs,
        "properties": {"count": ref("N0")},
    }

    def _assemble_stream_calls(results):
        names: dict[int, str] = {}
        args: dict[int, str] = {}
        for r in results:
            for c in r.calls:
                if c.name is not None:
                    assert c.tool_index not in names, "name sent twice"
                    names[c.tool_index] = c.name
                if c.parameters:
                    args[c.tool_index] = args.get(c.tool_index, "") + c.parameters
        return [(i, names[i], json.loads(args[i])) for i in sorted(names)]

    parser = MuseSparkToolParser()
    chunks = [
        '<atem:function_calls>\n<atem:invoke name="f">\n<atem:parameter name="count">42</atem:parameter>',
        *[" " for _ in range(stream_n)],
        "\n</atem:invoke>\n</atem:function_calls>",
    ]
    ref_calls[0] = 0
    ms_results = []
    for chunk in chunks:
        rebuilt_tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(name="f", parameters=dict(shared_params)),
            )
        ]
        ms_results.append(parser.parse_streaming_increment(chunk, rebuilt_tools))
    assert ref_calls[0] <= stream_n + 4
    assert len({k[1] for k in parser._stream_schema_cache[0]}) == 1
    ms_results.append(
        parser.finish(
            [
                ChatCompletionToolsParam(
                    type="function",
                    function=FunctionDefinition(name="f", parameters=dict(shared_params)),
                )
            ]
        )
    )
    _, ms_calls = musespark_join_stream(ms_results)
    assert [(i, n, json.loads(a)) for i, n, a in ms_calls] == [(0, "f", {"count": 42})]

    from tensorrt_llm.serve.parsers.tool.glm4_parser import Glm4ToolParser
    from tensorrt_llm.serve.parsers.tool.minimax_m2_parser import MiniMaxM2ToolParser
    from tensorrt_llm.serve.parsers.tool.minimax_m3_parser import MiniMaxM3ToolParser

    m2_parser = MiniMaxM2ToolParser()
    m2_chunks = [
        '<minimax:tool_call>\n<invoke name="f">\n<parameter name="count">42</parameter>',
        *[" " for _ in range(16)],
        "\n</invoke>\n</minimax:tool_call>",
    ]
    ref_calls[0] = 0
    m2_results = []
    for chunk in m2_chunks:
        rebuilt_tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(name="f", parameters=dict(shared_params)),
            )
        ]
        m2_results.append(m2_parser.parse_streaming_increment(chunk, rebuilt_tools))
    assert ref_calls[0] <= stream_n + 4
    assert len({k[1] for k in m2_parser._schema_type_cache}) == 1
    m2_results.append(
        m2_parser.finish(
            [
                ChatCompletionToolsParam(
                    type="function",
                    function=FunctionDefinition(name="f", parameters=dict(shared_params)),
                )
            ]
        )
    )
    assert _assemble_stream_calls(m2_results) == [(0, "f", {"count": 42})]

    glm_parser = Glm4ToolParser()
    glm_call = "<tool_call>f\n<arg_key>count</arg_key><arg_value>42</arg_value></tool_call>"
    ref_calls[0] = 0
    glm_results = []
    for _ in range(8):
        rebuilt_tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(name="f", parameters=dict(shared_params)),
            )
        ]
        glm_results.append(glm_parser.parse_streaming_increment(glm_call, rebuilt_tools))
    assert ref_calls[0] <= stream_n + 4
    assert len({k[1] for k in glm_parser._schema_type_cache}) == 1
    glm_results.append(
        glm_parser.finish(
            [
                ChatCompletionToolsParam(
                    type="function",
                    function=FunctionDefinition(name="f", parameters=dict(shared_params)),
                )
            ]
        )
    )
    assert not glm_parser._schema_type_cache
    assert _assemble_stream_calls(glm_results) == [(i, "f", {"count": 42}) for i in range(8)]

    m3_defs: dict = {f"M{i}": ref(f"M{i + 1}") for i in range(33)}
    m3_defs["M33"] = {"type": "number"}
    m3_tools = [
        ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="f",
                parameters={"type": "object", "$defs": m3_defs, "properties": {"x": ref("M0")}},
            ),
        )
    ]
    m3_ns = "]<]minimax[>["
    m3_text = (
        f'{m3_ns}<tool_call>{m3_ns}<invoke name="f">'
        f"{m3_ns}<x>+1e999{m3_ns}</x>{m3_ns}</invoke>{m3_ns}</tool_call>"
    )
    m3_res = MiniMaxM3ToolParser().detect_and_parse(m3_text, m3_tools)
    assert len(m3_res.calls) == 1
    assert json.loads(m3_res.calls[0].parameters) == {"x": "+1e999"}

    # MiniMax-M3 finite-value check must be iterative so valid deep JSON does not hit RecursionError.
    deep_json = "[" * 600 + "1" + "]" * 600
    m3_arr_tools = [
        ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="f",
                parameters={"type": "object", "properties": {"v": {"type": "array"}}},
            ),
        )
    ]
    m3_deep_text = (
        f'{m3_ns}<tool_call>{m3_ns}<invoke name="f">'
        f"{m3_ns}<v>{deep_json}{m3_ns}</v>{m3_ns}</invoke>{m3_ns}</tool_call>"
    )
    m3_deep_res = MiniMaxM3ToolParser().detect_and_parse(m3_deep_text, m3_arr_tools)
    assert len(m3_deep_res.calls) == 1
    assert json.loads(m3_deep_res.calls[0].parameters)["v"] == json.loads(deep_json)

    # Pathologically deep JSON exceeding CPython's json.loads recursion limit must fall back
    # to the raw string rather than raising an uncaught RecursionError.
    extreme_json = "[" * 12000 + "0" + "]" * 12000
    m3_extreme_text = (
        f'{m3_ns}<tool_call>{m3_ns}<invoke name="f">'
        f"{m3_ns}<v>{extreme_json}{m3_ns}</v>{m3_ns}</invoke>{m3_ns}</tool_call>"
    )
    m3_extreme_res = MiniMaxM3ToolParser().detect_and_parse(m3_extreme_text, m3_arr_tools)
    assert len(m3_extreme_res.calls) == 1
    assert json.loads(m3_extreme_res.calls[0].parameters)["v"] == extreme_json

    # MuseSpark must also fall back cleanly on pathologically deep JSON values and JSON bodies.
    ms_extreme_res = MuseSparkToolParser().detect_and_parse(
        musespark_block(musespark_invoke("f", v=extreme_json)), m3_arr_tools
    )
    assert musespark_calls_as_dicts(ms_extreme_res.calls) == [(0, "f", {"v": extreme_json})]
    extreme_json_body = '{"a":' * 12000 + "0" + "}" * 12000
    ms_body_res = MuseSparkToolParser().detect_and_parse(
        musespark_block(f'<atem:invoke name="f">{extreme_json_body}</atem:invoke>'),
        m3_arr_tools,
    )
    assert musespark_calls_as_dicts(ms_body_res.calls) == [(0, "f", {})]
    # Bare JSON body failing strict JSON serialization or parser resource limits
    # (non-finite floats, oversized integer digits, extreme nesting) must return {}
    # rather than re-parsing JSON string contents as XML parameters.
    import sys

    prev_int_limit = sys.get_int_max_str_digits()
    test_int_limit = max(640, min(prev_int_limit, 4300)) if prev_int_limit > 0 else 4300
    if prev_int_limit != test_int_limit:
        sys.set_int_max_str_digits(test_int_limit)
    try:
        for bad_json_val in ("1e999", "1" * (test_int_limit + 1), extreme_json):
            ms_bad_body_res = MuseSparkToolParser().detect_and_parse(
                musespark_block(
                    '<atem:invoke name="f">'
                    '{"note": "<atem:parameter name=\'x\'>42</atem:parameter>", "a": ['
                    + bad_json_val
                    + "]}"
                    "</atem:invoke>"
                ),
                m3_arr_tools,
            )
            assert musespark_calls_as_dicts(ms_bad_body_res.calls) == [(0, "f", {})]
    finally:
        if prev_int_limit != test_int_limit:
            sys.set_int_max_str_digits(prev_int_limit)
