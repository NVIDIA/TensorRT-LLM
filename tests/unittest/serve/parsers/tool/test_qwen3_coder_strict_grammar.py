# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""XML grammars of the qwen3_coder parser for strict tools and named tool_choice."""

import json
from types import SimpleNamespace

import pytest
import xgrammar

from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
    FunctionDefinition,
)
from tensorrt_llm.serve.openai_server import (
    _build_forced_tool_call_decoding,
    _build_tool_strict_guided_decoding_params,
)
from tensorrt_llm.serve.parsers.tool.qwen3_coder_parser import Qwen3CoderToolParser
from tensorrt_llm.serve.postprocess_handlers import (
    ChatPostprocArgs,
    chat_response_post_processor,
    chat_stream_post_processor,
)

pytestmark = pytest.mark.cpu_only

_EOS = 256
_WEATHER = {
    "type": "object",
    "properties": {
        "location": {"type": "string"},
        "days": {"type": "integer"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
    },
    "required": ["location", "days"],
}
# xgrammar has no XML form for additionalProperties.
_OPEN = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "additionalProperties": True,
}
_PREFIX = "<tool_call>\n<function=get_weather>\n"
_GOOD_BODY = (
    "<parameter=location>\nParis\n</parameter>\n"
    "<parameter=days>\n3\n</parameter>\n"
    "</function>\n</tool_call>"
)


def _tool(name, parameters=None, strict=None):
    return ChatCompletionToolsParam(
        type="function",
        function=FunctionDefinition(name=name, parameters=parameters, strict=strict),
    )


@pytest.fixture(scope="module")
def compiler():
    tokenizer = xgrammar.TokenizerInfo(
        [bytes([i]) for i in range(256)] + [b"<EOS>"], stop_token_ids=[_EOS]
    )
    return xgrammar.GrammarCompiler(tokenizer)


def _accepts(compiler, structural_tag: str, text: str) -> bool:
    matcher = xgrammar.GrammarMatcher(compiler.compile_structural_tag(structural_tag))
    return matcher.accept_string(text) and matcher.accept_token(_EOS)


def _strict_tag(tools) -> str:
    guided = _build_tool_strict_guided_decoding_params(tools, "qwen3_coder")
    assert guided is not None
    assert guided.structural_tag is not None
    return guided.structural_tag


def test_strict_format_uses_xml_calls_and_schema_rules(compiler):
    tools = [_tool("get_weather", _WEATHER, strict=True), _tool("search", _OPEN)]
    stag = _strict_tag(tools)
    fmt = json.loads(stag)["format"]
    assert fmt["type"] == "triggered_tags"
    assert fmt["triggers"] == ["<tool_call>"]
    assert fmt["at_least_one"] is False
    assert fmt["stop_after_first"] is False
    get_weather, search = fmt["tags"]
    assert get_weather["begin"] == _PREFIX
    assert get_weather["end"] == "</function>\n</tool_call>"
    # The strict tool gets the XML parameter grammar of its schema.
    assert get_weather["content"]["type"] == "grammar"
    assert '"<parameter=location"' in get_weather["content"]["grammar"]
    assert '"<parameter=days"' in get_weather["content"]["grammar"]
    # The tool without strict=True keeps a free body.
    assert search["begin"] == "<tool_call>\n<function=search>\n"
    assert search["content"]["type"] == "any_text"

    # Text, then a call that matches the schema.
    assert _accepts(compiler, stag, "Let me check.\n" + _PREFIX + _GOOD_BODY)
    # Text only: strict tools do not force a call.
    assert _accepts(compiler, stag, "It is sunny.")
    # Two calls in one turn.
    assert _accepts(compiler, stag, _PREFIX + _GOOD_BODY + "\n" + _PREFIX + _GOOD_BODY)
    # The free tool takes any body.
    assert _accepts(
        compiler,
        stag,
        "<tool_call>\n<function=search>\n<parameter=x>\n{}\n</parameter>\n"
        "</function>\n</tool_call>",
    )
    # Schema violations of the strict tool: a missing required parameter,
    # a value of the wrong type, a value outside the enum, an unknown name.
    for body in (
        "<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>",
        "<parameter=location>\nParis\n</parameter>\n"
        "<parameter=days>\nthree\n</parameter>\n</function>\n</tool_call>",
        "<parameter=location>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n"
        "<parameter=unit>\nkelvin\n</parameter>\n</function>\n</tool_call>",
        "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
    ):
        assert not _accepts(compiler, stag, _PREFIX + body)
    # An undeclared tool.
    assert not _accepts(compiler, stag, "<tool_call>\n<function=other>\n</function>\n</tool_call>")


def test_strict_format_needs_a_strict_tool():
    tools = [_tool("get_weather", _WEATHER), _tool("search", _OPEN, strict=False)]
    assert _build_tool_strict_guided_decoding_params(tools, "qwen3_coder") is None
    assert Qwen3CoderToolParser().build_strict_structural_tag_format(tools) is None


def test_strict_tool_without_xml_grammar_falls_back_to_free_text(compiler, caplog):
    tools = [_tool("get_weather", _WEATHER, strict=True), _tool("search", _OPEN, strict=True)]
    fmt = Qwen3CoderToolParser().build_strict_structural_tag_format(tools)
    get_weather, search = fmt["tags"]
    assert get_weather["content"]["type"] == "grammar"
    assert search["content"]["type"] == "any_text"
    stag = _strict_tag(tools)
    assert _accepts(
        compiler,
        stag,
        "<tool_call>\n<function=search>\n<parameter=query>\nrain\n</parameter>\n"
        "<parameter=extra>\n1\n</parameter>\n</function>\n</tool_call>",
    )
    # The other strict tool stays constrained.
    assert not _accepts(compiler, stag, _PREFIX + "</function>\n</tool_call>")


def test_strict_format_skips_tool_names_outside_the_grammar():
    tools = [_tool("get weather", _WEATHER, strict=True)]
    assert Qwen3CoderToolParser().build_strict_structural_tag_format(tools) is None


def test_named_tool_choice_returns_call_prefix_and_xml_grammar(compiler):
    tools = [_tool("search", _OPEN), _tool("get_weather", _WEATHER)]
    prefix, guided = _build_forced_tool_call_decoding(tools, "qwen3_coder", "get_weather")
    assert prefix == _PREFIX
    assert guided.json is None
    assert guided.json_object is False
    stag = guided.structural_tag
    assert stag is not None
    assert _accepts(compiler, stag, _GOOD_BODY)
    # The grammar forces this call: no text, no other call, no schema violation.
    assert not _accepts(compiler, stag, "Sure." + _GOOD_BODY)
    assert not _accepts(compiler, stag, "</function>\n</tool_call>")
    assert not _accepts(
        compiler,
        stag,
        "<parameter=location>\nParis\n</parameter>\n<parameter=days>\nsoon\n</parameter>\n"
        "</function>\n</tool_call>",
    )
    # Nothing comes after the call.
    assert not _accepts(compiler, stag, _GOOD_BODY + "\nDone.")
    calls = Qwen3CoderToolParser().detect_and_parse(prefix + _GOOD_BODY, tools).calls
    assert [(call.name, json.loads(call.parameters)) for call in calls] == [
        ("get_weather", {"location": "Paris", "days": 3})
    ]


def test_named_tool_choice_without_parameters(compiler):
    tools = [_tool("ping")]
    prefix, guided = _build_forced_tool_call_decoding(tools, "qwen3_coder", "ping")
    assert prefix == "<tool_call>\n<function=ping>\n"
    assert _accepts(compiler, guided.structural_tag, "</function>\n</tool_call>")
    assert not _accepts(
        compiler, guided.structural_tag, "<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"
    )


def test_named_tool_choice_without_xml_grammar_falls_back_to_free_text(compiler):
    tools = [_tool("search", _OPEN)]
    prefix, guided = _build_forced_tool_call_decoding(tools, "qwen3_coder", "search")
    assert prefix == "<tool_call>\n<function=search>\n"
    body = "<parameter=anything>\nx\n</parameter>\n</function>\n</tool_call>"
    assert _accepts(compiler, guided.structural_tag, body)
    # The call still closes, and nothing comes after it.
    assert not _accepts(compiler, guided.structural_tag, body + "\nmore")


def test_named_tool_choice_rejects_tool_names_outside_the_grammar():
    with pytest.raises(ValueError, match="Tool names"):
        _build_forced_tool_call_decoding(
            [_tool("get weather", _WEATHER)], "qwen3_coder", "get weather"
        )


def test_named_tool_choice_keeps_the_json_path_for_json_parsers():
    tools = [_tool("get_weather", _WEATHER)]
    prefix, guided = _build_forced_tool_call_decoding(tools, "qwen3", "get_weather")
    assert guided.json == _WEATHER
    assert guided.structural_tag is None
    assert prefix.startswith("<tool_call>")


def _forced_args(tools, prefix, stream=False):
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "Weather in Paris?"}],
        tools=tools,
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
        stream=stream,
    )
    args = ChatPostprocArgs.from_request(request)
    args.tool_parser = "qwen3_coder"
    # The model thinks; a forced call must still skip the reasoning parser.
    args.reasoning_parser = "qwen3"
    args.num_prompt_tokens = 5
    args.forced_call_prefix = prefix
    return args


def test_forced_xml_call_post_processing():
    tools = [_tool("search", _OPEN), _tool("get_weather", _WEATHER)]
    prefix, _ = _build_forced_tool_call_decoding(tools, "qwen3_coder", "get_weather")
    output = SimpleNamespace(
        index=0,
        text=_GOOD_BODY,
        token_ids=[1, 2, 3],
        finish_reason="stop",
        stop_reason=None,
        disaggregated_params=None,
    )
    rsp = SimpleNamespace(outputs=[output], cached_tokens=0)
    choice = chat_response_post_processor(rsp, _forced_args(tools, prefix)).choices[0]
    assert choice.finish_reason == "tool_calls"
    assert not choice.message.content
    assert not choice.message.reasoning_content
    [call] = choice.message.tool_calls
    assert call.function.name == "get_weather"
    assert json.loads(call.function.arguments) == {"location": "Paris", "days": 3}


@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
def test_forced_xml_call_streaming(chunk_size):
    tools = [_tool("search", _OPEN), _tool("get_weather", _WEATHER)]
    prefix, _ = _build_forced_tool_call_decoding(tools, "qwen3_coder", "get_weather")
    args = _forced_args(tools, prefix, stream=True)
    chunks = [_GOOD_BODY[i : i + chunk_size] for i in range(0, len(_GOOD_BODY), chunk_size)]
    name, arguments, content, reasons = "", "", "", []
    for index, chunk in enumerate(chunks):
        last = index == len(chunks) - 1
        output = SimpleNamespace(
            index=0,
            text_diff=chunk,
            token_ids_diff=[index],
            logprobs_diff=[],
            finish_reason="stop" if last else None,
            stop_reason=None,
            length=index + 1,
            disaggregated_params=None,
        )
        rsp = SimpleNamespace(outputs=[output], cached_tokens=0, id="r", finished=last)
        for line in chat_stream_post_processor(rsp, args):
            if line.strip() == "data: [DONE]":
                continue
            for choice in json.loads(line[len("data: ") :])["choices"]:
                delta = choice["delta"]
                content += delta.get("content") or ""
                assert not delta.get("reasoning_content")
                for call in delta.get("tool_calls") or []:
                    assert call["index"] == 0
                    name += call["function"].get("name") or ""
                    arguments += call["function"].get("arguments") or ""
                if choice.get("finish_reason"):
                    reasons.append(choice["finish_reason"])
    assert name == "get_weather"
    assert json.loads(arguments) == {"location": "Paris", "days": 3}
    assert not content.strip()
    assert reasons == ["tool_calls"]
