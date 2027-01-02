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
from tensorrt_llm.serve.parsers.tool.utils import _MAX_REFS_FOLLOWED, _MAX_SCHEMA_DEPTH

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


@pytest.mark.parametrize(
    ("cursor_schema", "expected_cursor"),
    [
        ({"allOf": [{"$ref": "#/$defs/MaybeLabel"}]}, None),
        ({"allOf": [{"type": ["string", "null"]}, {}]}, None),
        ({"allOf": [{"type": ["string", "null"]}, {"type": "string"}]}, "null"),
        ({"enum": ["null"], "anyOf": [{"type": "string"}, {"type": "null"}]}, "null"),
        ({"oneOf": [{"type": ["string", "null"]}, {"type": "null"}]}, "null"),
        ({"allOf": [{"type": ["string", "null"]}], "not": {"type": "null"}}, "null"),
        ({"allOf": [{"type": ["string", "null"]}], "not": {"type": "integer"}}, None),
        (
            {
                "allOf": [
                    {"type": ["string", "null"]},
                    {"if": {"type": "null"}, "then": {"type": "string"}},
                ]
            },
            "null",
        ),
        (
            {"type": ["string", "null"], "if": {"type": "integer"}, "else": {"type": "string"}},
            "null",
        ),
        ({"type": ["string", "null"], "if": {"type": "null"}, "else": {"type": "string"}}, None),
    ],
    ids=[
        "nested_ref",
        "unconstrained",
        "string_only",
        "enum_excludes_null",
        "overlapping_one_of",
        "not_null",
        "not_integer",
        "then_excludes_null",
        "else_excludes_null",
        "inactive_else",
    ],
)
def test_musespark_referenced_strings_keep_text_and_nullable_values(
    cursor_schema: dict, expected_cursor: str | None
) -> None:
    tools = [
        ChatCompletionToolsParam(
            function=FunctionDefinition(
                name="page",
                parameters={
                    "type": "object",
                    "properties": {
                        "cursor": {"$ref": "#/$defs/Cursor"},
                        "label": {"$ref": "#/$defs/Label"},
                    },
                    "$defs": {
                        "Cursor": cursor_schema,
                        "MaybeLabel": {"anyOf": [{"$ref": "#/$defs/Label"}, {"type": "null"}]},
                        "Label": {"type": "string"},
                    },
                },
            )
        )
    ]
    text = musespark_block(musespark_invoke("page", cursor="null", label="true"))
    expected = [(0, "page", {"cursor": expected_cursor, "label": "true"})]
    whole = MuseSparkToolParser().detect_and_parse(text, tools)
    assert musespark_calls_as_dicts(whole.calls) == expected
    _, streamed = musespark_stream_chunks(MuseSparkToolParser(), tools, text, [1] * len(text))
    assert [(i, n, json.loads(a)) for i, n, a in streamed] == expected


@pytest.mark.parametrize("alias", ["null", "123", "true"])
def test_musespark_preserves_inline_strings_before_later_arguments(alias: str) -> None:
    nullable = {"type": ["string", "null"]}
    parameters = {
        "type": "object",
        "$defs": {"Hint": {"properties": {"key": {}}}},
        "properties": {
            "cursor": {"allOf": [nullable]},
            "alias": {
                "allOf": [
                    nullable,
                    {"if": {"type": "null"}, "then": {"type": "string"}},
                    {"$ref": "#/$defs/Hint"},
                ]
            },
            "optional": nullable,
            "mode": {"type": "string"},
        },
        "if": {"properties": {"mode": {"const": "strict"}}, "required": ["mode"]},
        "then": {"properties": {"cursor": {"type": "string"}}},
    }
    tools = [
        ChatCompletionToolsParam(function=FunctionDefinition(name="page", parameters=parameters))
    ]
    values = {"cursor": "null", "alias": alias, "optional": "null", "mode": "strict"}
    text = musespark_block(musespark_invoke("page", **values))
    expected = [(0, "page", {**values, "optional": None})]
    whole = MuseSparkToolParser().detect_and_parse(text, tools)
    assert musespark_calls_as_dicts(whole.calls) == expected
    _, streamed = musespark_stream_chunks(MuseSparkToolParser(), tools, text, [1] * len(text))
    assert [(i, n, json.loads(a)) for i, n, a in streamed] == expected


def test_musespark_unknown_reference_does_not_prove_nullability() -> None:
    nullable = {"type": ["string", "null"]}
    deep = {"$ref": "#/$defs/N0"}
    definitions = {f"N{i}": {"$ref": f"#/$defs/N{i + 1}"} for i in range(_MAX_REFS_FOLLOWED)}
    definitions[f"N{_MAX_REFS_FOLLOWED}"] = {"type": "null"}
    definitions["Short"] = nullable
    nested: dict = {"type": "string"}
    for _ in range(_MAX_SCHEMA_DEPTH):
        nested = {"anyOf": [nested]}
    definitions["Nested"] = nested
    parameters = {
        "type": "object",
        "$defs": definitions,
        "properties": {
            "negated": {"allOf": [nullable], "not": deep},
            "explicit": {**nullable, "not": deep},
            "exclusive": {"oneOf": [nullable, deep]},
            "conditional": {"type": ["string", "null"], "if": deep, "then": False},
            "nested": {"$ref": "#/$defs/Nested"},
            "nested_not": {**nullable, "not": {"$ref": "#/$defs/Nested"}},
            "short": {"$ref": "#/$defs/Short"},
            "decided": {
                "type": ["string", "null"],
                "allOf": [
                    {"not": {"allOf": [False, deep]}},
                    {"not": {"oneOf": [True, True, deep]}},
                ],
                "anyOf": [{"type": "null"}, deep],
                "oneOf": [{"$ref": "#/$defs/Short"}, {"type": "number"}],
            },
        },
    }
    tools = [
        ChatCompletionToolsParam(function=FunctionDefinition(name="page", parameters=parameters))
    ]
    values = dict.fromkeys(parameters["properties"], "null")
    values["nested"] = "1"
    text = musespark_block(musespark_invoke("page", **values))
    expected = [(0, "page", {**values, "short": None, "decided": None, "nested": 1})]
    whole = MuseSparkToolParser().detect_and_parse(text, tools)
    assert musespark_calls_as_dicts(whole.calls) == expected
    _, streamed = musespark_stream_chunks(MuseSparkToolParser(), tools, text, [1] * len(text))
    assert [(i, n, json.loads(a)) for i, n, a in streamed] == expected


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
