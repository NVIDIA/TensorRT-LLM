# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""XML grammars of the qwen3_coder parser for strict tools and named tool_choice."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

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
from tensorrt_llm.serve.parsers.tool.tool_parser_factory import ToolParserFactory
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
# A string value that holds parameter markup. The grammar allows it.
_MARKUP_VALUE = "left <parameter=other>right"
_MARKUP_BODY = (
    f"<parameter=location>\n{_MARKUP_VALUE}\n</parameter>\n"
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


def test_strict_format_skips_duplicate_tool_names():
    # A free-text tag with the same name would let a call skip the strict grammar.
    tools = [_tool("get_weather", _WEATHER, strict=True), _tool("get_weather", _OPEN)]
    assert Qwen3CoderToolParser().build_strict_structural_tag_format(tools) is None
    assert _build_tool_strict_guided_decoding_params(tools, "qwen3_coder") is None


@pytest.mark.parametrize("backend", ["xgrammar", None])
def test_strict_format_on_xgrammar_or_no_backend(backend):
    tools = [_tool("get_weather", _WEATHER, strict=True)]
    guided = _build_tool_strict_guided_decoding_params(
        tools, "qwen3_coder", guided_decoding_backend=backend
    )
    assert guided is not None and guided.structural_tag is not None


def test_strict_tools_are_not_constrained_on_llguidance():
    # llguidance has no structural tags; the engine would reject the request.
    tools = [_tool("get_weather", _WEATHER, strict=True)]
    assert (
        _build_tool_strict_guided_decoding_params(
            tools, "qwen3_coder", guided_decoding_backend="llguidance"
        )
        is None
    )


def test_only_xml_grammar_parsers_need_xgrammar_for_strict_tools():
    parsers = ToolParserFactory.parsers
    assert parsers["qwen3_coder"].tool_grammars_need_xgrammar
    assert not parsers["kimi_k3"].tool_grammars_need_xgrammar


def test_constrained_tool_names():
    parser = Qwen3CoderToolParser()
    tools = [
        _tool("get_weather", _WEATHER, strict=True),
        _tool("search", _OPEN, strict=True),
        _tool("ping"),
    ]
    # Strict tools with an XML grammar; "search" falls back to free text.
    assert parser.constrained_tool_names(tools) == {"get_weather"}
    assert parser.constrained_tool_names(tools, forced=True) == {"get_weather", "ping"}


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


@pytest.mark.parametrize("strict", [False, None, True])
def test_named_tool_choice_uses_the_schema_whatever_strict_is(compiler, strict):
    # A named tool_choice forces the schema, as the JSON path does.
    tools = [_tool("get_weather", _WEATHER, strict=strict)]
    _, guided = _build_forced_tool_call_decoding(tools, "qwen3_coder", "get_weather")
    stag = guided.structural_tag
    assert _accepts(compiler, stag, _GOOD_BODY)
    assert not _accepts(
        compiler,
        stag,
        "<parameter=location>\nParis\n</parameter>\n<parameter=days>\nsoon\n</parameter>\n"
        "</function>\n</tool_call>",
    )
    # "days" is required.
    assert not _accepts(
        compiler, stag, "<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>"
    )
    assert Qwen3CoderToolParser().constrained_tool_names(tools, forced=True) == {"get_weather"}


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


def test_named_tool_choice_needs_xgrammar():
    tools = [_tool("get_weather", _WEATHER)]
    with pytest.raises(ValueError, match="xgrammar"):
        _build_forced_tool_call_decoding(
            tools, "qwen3_coder", "get_weather", guided_decoding_backend="llguidance"
        )
    # The JSON path of other parsers still works on llguidance.
    _, guided = _build_forced_tool_call_decoding(
        tools, "qwen3", "get_weather", guided_decoding_backend="llguidance"
    )
    assert guided.json == _WEATHER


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
    args.tool_parser_constrained_tools = frozenset({"get_weather"})
    return args


def _response(args, text):
    output = SimpleNamespace(
        index=0,
        text=text,
        token_ids=[1, 2, 3],
        finish_reason="stop",
        stop_reason=None,
        disaggregated_params=None,
    )
    rsp = SimpleNamespace(outputs=[output], cached_tokens=0)
    return chat_response_post_processor(rsp, args).choices[0]


def _stream(args, chunks):
    """Return (name, arguments, content, finish reasons) of a streamed choice."""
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
    return name, arguments, content, reasons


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
    name, arguments, content, reasons = _stream(args, chunks)
    assert name == "get_weather"
    assert json.loads(arguments) == {"location": "Paris", "days": 3}
    assert not content.strip()
    assert reasons == ["tool_calls"]


def test_forced_xml_call_keeps_parameter_markup_in_a_value():
    tools = [_tool("get_weather", _WEATHER)]
    prefix, guided = _build_forced_tool_call_decoding(tools, "qwen3_coder", "get_weather")
    choice = _response(_forced_args(tools, prefix), _MARKUP_BODY)
    [call] = choice.message.tool_calls
    assert json.loads(call.function.arguments) == {"location": _MARKUP_VALUE, "days": 3}


@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
def test_forced_xml_call_streaming_keeps_parameter_markup_in_a_value(chunk_size):
    tools = [_tool("get_weather", _WEATHER)]
    prefix, _ = _build_forced_tool_call_decoding(tools, "qwen3_coder", "get_weather")
    args = _forced_args(tools, prefix, stream=True)
    chunks = [_MARKUP_BODY[i : i + chunk_size] for i in range(0, len(_MARKUP_BODY), chunk_size)]
    name, arguments, _, reasons = _stream(args, chunks)
    assert name == "get_weather"
    assert json.loads(arguments) == {"location": _MARKUP_VALUE, "days": 3}
    assert reasons == ["tool_calls"]


def test_forced_xml_call_with_empty_output_reports_no_call():
    tools = [_tool("get_weather", _WEATHER)]
    prefix, _ = _build_forced_tool_call_decoding(tools, "qwen3_coder", "get_weather")
    choice = _response(_forced_args(tools, prefix), "")
    assert not choice.message.tool_calls
    assert not choice.message.content
    assert choice.finish_reason == "stop"


def test_forced_xml_call_truncated_keeps_the_prefix_out_of_the_content():
    tools = [_tool("get_weather", _WEATHER)]
    prefix, _ = _build_forced_tool_call_decoding(tools, "qwen3_coder", "get_weather")
    text = "<parameter=location>\nPar"
    choice = _response(_forced_args(tools, prefix), text)
    assert not choice.message.tool_calls
    assert choice.message.content == text
    assert choice.finish_reason == "stop"


def test_forced_xml_call_streaming_with_empty_output_reports_no_call():
    tools = [_tool("get_weather", _WEATHER)]
    prefix, _ = _build_forced_tool_call_decoding(tools, "qwen3_coder", "get_weather")
    name, arguments, content, reasons = _stream(
        _forced_args(tools, prefix, stream=True), ["", "", ""]
    )
    assert (name, arguments, content) == ("", "", "")
    assert reasons == ["stop"]


def test_forced_xml_call_streaming_waits_for_the_first_text():
    tools = [_tool("get_weather", _WEATHER)]
    prefix, _ = _build_forced_tool_call_decoding(tools, "qwen3_coder", "get_weather")
    name, arguments, _, reasons = _stream(
        _forced_args(tools, prefix, stream=True), ["", "", _GOOD_BODY]
    )
    assert name == "get_weather"
    assert json.loads(arguments) == {"location": "Paris", "days": 3}
    assert reasons == ["tool_calls"]


@pytest.mark.parametrize("streaming", [False, True])
def test_mixed_strict_request_constrains_only_strict_calls(streaming):
    tools = [_tool("get_weather", _WEATHER, strict=True), _tool("search", _OPEN)]
    parser = ToolParserFactory.create_tool_parser(
        "qwen3_coder",
        grammar_constrained_tools=Qwen3CoderToolParser().constrained_tool_names(tools),
    )
    # The strict call keeps parameter markup as text. The free call, which no
    # grammar closes, still recovers its unclosed parameter.
    text = (
        _PREFIX
        + _MARKUP_BODY
        + "\n<tool_call>\n<function=search>\n<parameter=query>\nrain\n"
        + "</function>\n</tool_call>"
    )
    if streaming:
        calls = parser.parse_streaming_increment(text, tools).calls
        calls += parser.finish(tools).calls
        arguments = {}
        for call in calls:
            arguments.setdefault(call.tool_index, "")
            arguments[call.tool_index] += call.parameters
        found = [json.loads(arguments[index]) for index in sorted(arguments)]
    else:
        found = [json.loads(call.parameters) for call in parser.detect_and_parse(text, tools).calls]
    assert found == [{"location": _MARKUP_VALUE, "days": 3}, {"query": "rain"}]


def _chat(tmp_path, monkeypatch, backend, output, **request_fields):
    """Send one chat request through the real handler with the fake generator.

    Returns the generator's recorded preprocess and generate calls and the
    parsed response choice.
    """
    from test_common.serve.app_factory import AggConfig, isolated_serve_env
    from test_common.serve.fakes import ScriptedOutput, ScriptedStep, _FakeGeneratorMixin

    from tensorrt_llm.serve.render import chat as render_chat_module

    async def render(**kwargs):
        return "rendered prompt"

    monkeypatch.setattr(render_chat_module, "async_apply_chat_template", render)
    with isolated_serve_env(tmp_path) as serve_env:
        server = serve_env.build_openai_server(AggConfig(tool_parser="qwen3_coder"))
        generator = server.generator
        assert isinstance(generator, _FakeGeneratorMixin)
        generator.args.guided_decoding_backend = backend
        server.await_disconnected = AsyncMock()
        generator.script(
            ScriptedOutput(steps=(ScriptedStep(text=output, token_ids=(7,), finish_reason="stop"),))
        )
        request = ChatCompletionRequest(
            model="fake-model",
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            **request_fields,
        )
        raw_request = SimpleNamespace(state=SimpleNamespace(), headers={})
        response = asyncio.run(server.openai_chat(request, raw_request))
    assert response.status_code == 200, response.body
    choice = json.loads(response.body)["choices"][0]
    return generator.preprocess_calls, generator.generate_calls, choice


def _calls(choice):
    return [
        (call["function"]["name"], json.loads(call["function"]["arguments"]))
        for call in choice["message"].get("tool_calls") or []
    ]


def test_named_xml_call_through_the_chat_handler(tmp_path, monkeypatch):
    preprocess, generate, choice = _chat(
        tmp_path,
        monkeypatch,
        "xgrammar",
        _MARKUP_BODY,
        tools=[_tool("search", _OPEN), _tool("get_weather", _WEATHER)],
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
    )
    # The handler writes the call opening after the rendered prompt.
    assert [call.inputs["prompt"] for call in preprocess] == ["rendered prompt" + _PREFIX]
    [call] = generate
    assert call.sampling_params.guided_decoding.structural_tag is not None
    assert choice["finish_reason"] == "tool_calls"
    assert _calls(choice) == [("get_weather", {"location": _MARKUP_VALUE, "days": 3})]


def test_strict_xml_call_through_the_chat_handler(tmp_path, monkeypatch):
    _, generate, choice = _chat(
        tmp_path,
        monkeypatch,
        "xgrammar",
        "Checking.\n" + _PREFIX + _MARKUP_BODY,
        tools=[_tool("get_weather", _WEATHER, strict=True), _tool("search", _OPEN)],
        tool_choice="auto",
    )
    [call] = generate
    assert call.sampling_params.guided_decoding.structural_tag is not None
    # The grammar constrains the strict call, so the markup stays in the value.
    assert _calls(choice) == [("get_weather", {"location": _MARKUP_VALUE, "days": 3})]


def test_strict_tools_without_a_backend_keep_the_parser_recovery(tmp_path, monkeypatch):
    # Without a backend the engine drops the grammar. A call whose last
    # parameter has no closing tag must still parse.
    _, _, choice = _chat(
        tmp_path,
        monkeypatch,
        None,
        _PREFIX
        + "<parameter=location>\nParis\n</parameter>\n<parameter=days>\n3\n"
        + "</function>\n</tool_call>",
        tools=[_tool("get_weather", _WEATHER, strict=True)],
        tool_choice="auto",
    )
    assert _calls(choice) == [("get_weather", {"location": "Paris", "days": 3})]


def test_named_call_uses_the_first_tool_with_the_name(tmp_path, monkeypatch):
    # The first "get_weather" has no XML grammar, so its call is not
    # constrained. The parser must keep its recovery of an unclosed
    # parameter, even though the second schema compiles.
    _, _, choice = _chat(
        tmp_path,
        monkeypatch,
        "xgrammar",
        "<parameter=query>\nrain\n</function>\n</tool_call>",
        tools=[_tool("get_weather", _OPEN), _tool("get_weather", _WEATHER)],
        tool_choice={"type": "function", "function": {"name": "get_weather"}},
    )
    assert _calls(choice) == [("get_weather", {"query": "rain"})]
