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

import abc
import functools
import json
import time
from contextlib import AbstractContextManager
from typing import Any, Callable, Iterator, NamedTuple, Sequence
from unittest.mock import Mock

import pytest

from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve.openai_protocol import (ChatCompletionToolsParam,
                                                FunctionDefinition)
from tensorrt_llm.serve.parsers.tool.base_tool_parser import (
    _MAX_FINISH_PASSES, BaseToolParser)
from tensorrt_llm.serve.parsers.tool.core_types import (StreamingParseResult,
                                                        StructureInfo)
from tensorrt_llm.serve.parsers.tool.deepseekv3_parser import DeepSeekV3Parser
from tensorrt_llm.serve.parsers.tool.deepseekv4_parser import DeepSeekV4Parser
from tensorrt_llm.serve.parsers.tool.deepseekv31_parser import DeepSeekV31Parser
from tensorrt_llm.serve.parsers.tool.deepseekv32_parser import DeepSeekV32Parser
from tensorrt_llm.serve.parsers.tool.deepseekv41_parser import DeepSeekV41Parser
from tensorrt_llm.serve.parsers.tool.gemma4_parser import Gemma4ToolParser
from tensorrt_llm.serve.parsers.tool.glm4_parser import Glm4ToolParser
from tensorrt_llm.serve.parsers.tool.glm47_parser import Glm47ToolParser
from tensorrt_llm.serve.parsers.tool.kimi_k2_tool_parser import KimiK2ToolParser
from tensorrt_llm.serve.parsers.tool.kimi_k3_tool_parser import KimiK3ToolParser
from tensorrt_llm.serve.parsers.tool.minimax_m2_parser import \
    MiniMaxM2ToolParser
from tensorrt_llm.serve.parsers.tool.minimax_m3_parser import \
    MiniMaxM3ToolParser
from tensorrt_llm.serve.parsers.tool.poolside_v1_parser import \
    PoolsideV1ToolParser
from tensorrt_llm.serve.parsers.tool.qwen3_coder_parser import \
    Qwen3CoderToolParser
from tensorrt_llm.serve.parsers.tool.qwen3_tool_parser import Qwen3ToolParser
from tensorrt_llm.serve.parsers.tool.tool_parser_factory import \
    ToolParserFactory
from tensorrt_llm.serve.postprocess_handlers import (ChatPostprocArgs,
                                                     forced_tool_arguments_end)
from tensorrt_llm.tokenizer.deepseek_v32.encoding import encode_messages

from tensorrt_llm.serve.parsers.tool.gemma4_parser import (  # isort: skip
    BOT_TOKEN, CALL_PREFIX, EOT_TOKEN, STRING_DELIM, _extract_tool_calls,
    _find_matching_brace, _parse_gemma4_args, _parse_gemma4_array,
    _parse_gemma4_value,
)

pytestmark = pytest.mark.cpu_only


# Test fixtures for common tools
@pytest.fixture
def sample_tools():
    """Sample tools for testing."""
    return [
        ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="get_weather",
                description="Get the current weather",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state",
                        },
                        "unit": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                        },
                    },
                    "required": ["location"],
                },
            ),
        ),
        ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="search_web",
                description="Search the web",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query",
                        }
                    },
                    "required": ["query"],
                },
            ),
        ),
    ]


# Concrete implementation of BaseToolParser for testing
class ConcreteToolParser(BaseToolParser):
    """Concrete implementation of BaseToolParser for testing abstract methods."""

    def __init__(self):
        super().__init__()
        self.bot_token = "[TOOL_CALLS] "
        self.eot_token = "[/TOOL_CALLS]"

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools):
        # Placeholder to avoid NotImplementedError
        pass

    def structure_info(self):
        return lambda name: StructureInfo(
            begin=f'[TOOL_CALLS] {{"name":"{name}", "arguments":',
            end="}[/TOOL_CALLS]",
            trigger="[TOOL_CALLS]")


# ============================================================================
# BaseToolParser Tests
# ============================================================================


class TestBaseToolParser:
    """Test suite for BaseToolParser class."""

    def test_initialization(self):
        """Test that BaseToolParser initializes correctly."""
        parser = ConcreteToolParser()
        assert parser._buffer == ""
        assert parser.prev_tool_call_arr == []
        assert parser.current_tool_id == -1
        assert parser.current_tool_name_sent is False
        assert parser.streamed_args_for_tool == []

    def test_get_tool_indices(self, sample_tools):
        """Test _get_tool_indices correctly maps tool names to indices."""
        parser = ConcreteToolParser()
        indices = parser._get_tool_indices(sample_tools)

        assert len(indices) == len(sample_tools)
        assert indices["get_weather"] == 0
        assert indices["search_web"] == 1

    def test_get_tool_indices_empty(self):
        """Test _get_tool_indices with empty tools list."""
        parser = ConcreteToolParser()
        indices = parser._get_tool_indices([])
        assert indices == {}

    def test_parse_base_json_single_tool(self, sample_tools):
        """Test parse_base_json with a single tool call."""
        parser = ConcreteToolParser()
        action = {
            "name": "get_weather",
            "parameters": {
                "location": "San Francisco"
            }
        }

        results = parser.parse_base_json(action, sample_tools)

        assert len(results) == 1
        assert results[0].name == "get_weather"
        assert json.loads(results[0].parameters) == {
            "location": "San Francisco"
        }

    def test_parse_base_json_with_arguments_key(self, sample_tools):
        """Test parse_base_json handles 'arguments' key instead of 'parameters'."""
        parser = ConcreteToolParser()
        action = {"name": "search_web", "arguments": {"query": "TensorRT"}}

        results = parser.parse_base_json(action, sample_tools)

        assert len(results) == 1
        assert results[0].name == "search_web"
        assert json.loads(results[0].parameters) == {"query": "TensorRT"}

    def test_parse_base_json_multiple_tools(self, sample_tools):
        """Test parse_base_json with multiple tool calls."""
        parser = ConcreteToolParser()
        actions = [{
            "name": "get_weather",
            "parameters": {
                "location": "Boston"
            }
        }, {
            "name": "search_web",
            "arguments": {
                "query": "Python"
            }
        }]

        results = parser.parse_base_json(actions, sample_tools)

        assert len(results) == 2
        assert results[0].name == "get_weather"
        assert results[1].name == "search_web"

    def test_parse_base_json_undefined_function(self, sample_tools):
        """Test parse_base_json handles undefined function names gracefully."""
        parser = ConcreteToolParser()
        action = {"name": "undefined_function", "parameters": {}}

        results = parser.parse_base_json(action, sample_tools)

        # Should return the tool call with tool_index=-1 and log warning.
        assert len(results) == 1
        assert results[0].name == "undefined_function"
        assert results[0].tool_index == -1
        assert json.loads(results[0].parameters) == {}

    def test_parse_base_json_missing_parameters(self, sample_tools):
        """Test parse_base_json handles missing parameters."""
        parser = ConcreteToolParser()
        action = {"name": "get_weather"}

        results = parser.parse_base_json(action, sample_tools)

        assert len(results) == 1
        assert json.loads(results[0].parameters) == {}

    def test_parse_base_json_null_arguments(self, sample_tools):
        """Test parse_base_json handles an explicit null arguments value."""
        parser = ConcreteToolParser()
        action = {"name": "get_weather", "arguments": None}

        results = parser.parse_base_json(action, sample_tools)

        assert len(results) == 1
        assert json.loads(results[0].parameters) == {}

    def test_ends_with_partial_token(self):
        """Test _ends_with_partial_token detection."""
        parser = ConcreteToolParser()

        # Partial token at end (bot_token starts with the suffix)
        assert parser._ends_with_partial_token("Some text [TOOL",
                                               "[TOOL_CALLS] ") == 5
        assert parser._ends_with_partial_token("Some text [",
                                               "[TOOL_CALLS] ") == 1
        assert parser._ends_with_partial_token("Some text [TOOL_CALLS",
                                               "[TOOL_CALLS] ") == 11

        # No partial token
        assert parser._ends_with_partial_token("Some text",
                                               "[TOOL_CALLS] ") == 0
        assert parser._ends_with_partial_token("Some text [XYZ",
                                               "[TOOL_CALLS] ") == 0

        # Complete token at end (entire buffer is bot_token prefix but not complete match)
        # When buffer equals bot_token, it returns 0 because it's not a partial anymore
        assert parser._ends_with_partial_token("text [TOOL_CALLS] ",
                                               "[TOOL_CALLS] ") == 0

    def test_parse_streaming_increment_no_tool_call(self, sample_tools):
        """Test streaming parser returns normal text when no tool call present."""
        parser = ConcreteToolParser()

        result = parser.parse_streaming_increment("Hello, world!", sample_tools)

        assert result.normal_text == "Hello, world!"
        assert len(result.calls) == 0

    def test_parse_streaming_increment_partial_bot_token(self, sample_tools):
        """Test streaming parser buffers partial bot token."""
        parser = ConcreteToolParser()

        # Send partial bot token
        result = parser.parse_streaming_increment("[TOOL", sample_tools)

        # Should buffer and return nothing
        assert result.normal_text == ""
        assert len(result.calls) == 0
        assert parser._buffer == "[TOOL"

    def test_parse_streaming_increment_tool_name(self, sample_tools):
        """Test streaming parser handles tool name streaming."""
        parser = ConcreteToolParser()

        # Send bot token with partial JSON containing name
        result = parser.parse_streaming_increment(
            '[TOOL_CALLS] {"name":"get_weather"', sample_tools)

        # Should send tool name with empty parameters
        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert result.calls[0].parameters == ""
        assert result.calls[0].tool_index == 0
        assert parser.current_tool_name_sent is True

    def test_parse_streaming_increment_tool_arguments(self, sample_tools):
        """Test streaming parser handles incremental argument streaming."""
        parser = ConcreteToolParser()

        # First send tool name
        result1 = parser.parse_streaming_increment(
            '[TOOL_CALLS] {"name":"get_weather"', sample_tools)
        # Should send tool name
        assert len(result1.calls) == 1
        assert result1.calls[0].name == "get_weather"

        # Then send complete arguments (parser needs complete JSON to parse incrementally)
        result2 = parser.parse_streaming_increment(
            ',"arguments":{"location":"San Francisco"}}', sample_tools)

        # Should stream arguments or complete the tool call
        # The base implementation uses partial JSON parsing, so it may return results
        assert result2 is not None  # Just verify it doesn't crash

    def test_parse_streaming_increment_complete_tool(self, sample_tools):
        """Test streaming parser handles complete tool call."""
        parser = ConcreteToolParser()

        # Send complete tool call in one chunk
        result = parser.parse_streaming_increment(
            '[TOOL_CALLS] {"name":"get_weather","arguments":{"location":"Boston"}}',
            sample_tools)

        # Should have sent tool name (first call)
        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"

    def test_parse_streaming_increment_invalid_tool_name(self, sample_tools):
        """Test streaming parser handles invalid tool name."""
        parser = ConcreteToolParser()

        # Send invalid tool name - parser streams it through.
        result = parser.parse_streaming_increment(
            '[TOOL_CALLS] {"name":"invalid_tool"', sample_tools)

        # Should still return the tool call.
        assert len(result.calls) == 1
        assert result.calls[0].name == "invalid_tool"
        assert result.calls[0].tool_index == 0

    def test_supports_structural_tag(self):
        """Test supports_structural_tag returns True."""
        parser = ConcreteToolParser()
        assert parser.supports_structural_tag() is True

    def test_structure_info(self):
        """Test structure_info returns proper function."""
        parser = ConcreteToolParser()
        func = parser.structure_info()

        info = func("test_function")
        assert isinstance(info, StructureInfo)
        assert "test_function" in info.begin
        assert info.trigger == "[TOOL_CALLS]"

    def test_finish_keeps_a_buffer_that_cannot_progress(self, sample_tools):
        """Only part of the start token is buffered: no increment could report anything."""
        from unittest.mock import patch

        parser = ConcreteToolParser()
        parser._buffer = "[TOOL_"

        with patch("tensorrt_llm.serve.parsers.tool.base_tool_parser.logger"
                   ) as mock_logger:
            result = parser.finish(sample_tools)

        assert result.normal_text == ""
        assert result.calls == []
        assert parser._buffer == "[TOOL_"
        mock_logger.warning_once.assert_not_called()

    def test_finish_warns_when_the_parser_never_converges(self, sample_tools):
        """Every pass changes the state: finish() stops at the bound and warns once, naming the parser."""
        from unittest.mock import patch

        class NeverConvergingParser(ConcreteToolParser):

            def __init__(self):
                super().__init__()
                self.passes = 0

            def parse_streaming_increment(self, new_text, tools):
                self.passes += 1
                self._buffer += "x"
                return StreamingParseResult()

        parser = NeverConvergingParser()

        with patch("tensorrt_llm.serve.parsers.tool.base_tool_parser.logger"
                   ) as mock_logger:
            parser.finish(sample_tools)

        assert parser.passes == _MAX_FINISH_PASSES
        assert mock_logger.warning_once.call_count == 1
        warning = mock_logger.warning_once.call_args
        assert "NeverConvergingParser" in warning.args[0]
        # De-duplicated per parser class, so a broken parser cannot log once
        # per request.
        assert "NeverConvergingParser" in warning.kwargs["key"]

    def test_finish_reports_the_call_the_last_increment_brought(
            self, sample_tools):
        """A whole call arrives in the last increment: finish() reports its arguments too."""
        parser = ConcreteToolParser()
        text = '[TOOL_CALLS] {"name": "get_weather", "arguments": {"location": "Paris"}}'

        assert _streamed_calls(parser, [text],
                               sample_tools) == [("get_weather", {
                                   "location": "Paris"
                               })]
        assert parser.finish(sample_tools).calls == []

    def test_extracts_forced_tool_calls_default_false(self):
        """Forced tool_choice extraction is opt-in per parser."""
        assert ConcreteToolParser.extracts_forced_tool_calls is False


# ============================================================================
# Qwen3ToolParser Tests
# ============================================================================


def _streamed_output(
    parser: BaseToolParser,
    increments: Sequence[str],
    tools: list[ChatCompletionToolsParam],
    *,
    require_serialized_args: bool = False,
) -> tuple[str, list[tuple[str | None, Any]]]:
    """The content and calls a client assembles from increments and finish().

    A client appends every name delta of a tool index, so a second name for an
    index fails here instead of replacing the first.
    """
    results = [
        parser.parse_streaming_increment(piece, tools) for piece in increments
    ]
    results.append(parser.finish(tools))
    content = "".join(result.normal_text for result in results)
    names, arguments = {}, {}
    for result in results:
        for call in result.calls:
            if call.name:
                assert call.tool_index not in names, (
                    f"tool {call.tool_index} named twice: "
                    f"{names[call.tool_index]!r}, then {call.name!r}")
                names[call.tool_index] = call.name
            if call.parameters:
                arguments[call.tool_index] = (
                    arguments.get(call.tool_index, "") + call.parameters)
    calls = []
    for index in sorted(names.keys() | arguments.keys()):
        raw_args = arguments.get(index)
        if require_serialized_args:
            assert raw_args, (
                f"tool {index} ({names.get(index)!r}) emitted no serialized arguments"
            )
            decoded = json.loads(raw_args)
            if decoded == {}:
                assert raw_args == "{}"
        else:
            decoded = json.loads(raw_args or "{}")
        calls.append((names.get(index), decoded))
    return content, calls


def _streamed_calls(parser, increments, tools):
    """The calls a client assembles from the increments and finish(): (name, arguments)."""
    _, calls = _streamed_output(parser, increments, tools)
    return calls


def _whole_calls(parser, text, tools):
    """The calls detect_and_parse reads from the whole text: (name, arguments)."""
    return [(call.name, json.loads(call.parameters or "{}"))
            for call in parser.detect_and_parse(text, tools).calls]


class ToolParserTestCases(NamedTuple):
    has_tool_call_true: str
    detect_and_parse_single_tool: tuple[
        # Input text.
        str,
        # Expected `normal_text`.
        str,
        # Expected `name`.
        str,
        # Expected `parameters`.
        dict,
    ]
    detect_and_parse_multiple_tools: tuple[
        # Input text.
        str,
        # Expected names.
        tuple[str],
    ]
    detect_and_parse_malformed_tool: str
    detect_and_parse_with_parameters_key: tuple[
        # Input text.
        str,
        # Expected `name`.
        str,
        # Expected `parameters`.
        dict,
    ]
    parse_streaming_increment_partial_bot_token: str
    undefined_tool: str


class BaseToolParserTestClass:
    """Base class from which tests for actual implementations can be extended.

    NOTE: the name deliberately ends with `Class` so that `pytest` does not pick it up for execution
    automatically.
    """

    @abc.abstractmethod
    def make_parser(self):
        ...

    @property
    def make_tool_parser_test_cases(self) -> ToolParserTestCases:
        ...

    @pytest.fixture
    def parser(self):
        return self.make_parser()

    @pytest.fixture(scope="class")
    def tool_parser_test_cases(self) -> ToolParserTestCases:
        return self.make_tool_parser_test_cases()

    def test_finish_reports_the_calls_of_a_reply_in_one_increment(
            self, sample_tools, parser, tool_parser_test_cases):
        """A reply in one increment: the stream and finish() give its calls.

        The calls are those detect_and_parse reads from the same text.
        """
        text = tool_parser_test_cases.detect_and_parse_single_tool[0]

        streamed = _streamed_calls(parser, [text], sample_tools)

        assert streamed == _whole_calls(self.make_parser(), text, sample_tools)

    def test_has_tool_call_false(self, parser):
        """Test has_tool_call returns False when no tool call present."""
        text = "Just some regular text without tool calls"

        assert parser.has_tool_call(text) is False

    def test_has_tool_call_true(self, parser, tool_parser_test_cases):
        """Test has_tool_call returns True when tool call is present."""
        text = tool_parser_test_cases.has_tool_call_true

        assert parser.has_tool_call(text) is True

    def test_detect_and_parse_no_tool_call(self, sample_tools, parser):
        """Test detect_and_parse with text containing no tool calls."""
        text = "This is just a regular response."

        result = parser.detect_and_parse(text, sample_tools)

        assert result.normal_text == text
        assert len(result.calls) == 0

    def test_detect_and_parse_single_tool(self, sample_tools, parser,
                                          tool_parser_test_cases):
        """Test detect_and_parse with a single tool call."""
        text, normal_text, name, parameters = tool_parser_test_cases.detect_and_parse_single_tool

        result = parser.detect_and_parse(text, sample_tools)

        assert result.normal_text == normal_text
        assert len(result.calls) == 1
        assert result.calls[0].name == name
        assert json.loads(result.calls[0].parameters) == parameters

    def test_detect_and_parse_multiple_tools(self, sample_tools, parser,
                                             tool_parser_test_cases):
        """Test detect_and_parse with multiple tool calls."""
        text, call_names = tool_parser_test_cases.detect_and_parse_multiple_tools

        result = parser.detect_and_parse(text, sample_tools)

        assert tuple(call.name for call in result.calls) == call_names

    def test_detect_and_parse_malformed_tool(self, sample_tools, parser,
                                             tool_parser_test_cases):
        """Test detect_and_parse handles malformed tool call output from the model gracefully."""
        text = tool_parser_test_cases.detect_and_parse_malformed_tool

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 0

    def test_detect_and_parse_with_parameters_key(self, sample_tools, parser,
                                                  tool_parser_test_cases):
        """Test detect_and_parse handles 'parameters' key."""
        text, name, parameters = tool_parser_test_cases.detect_and_parse_with_parameters_key

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == name
        assert json.loads(result.calls[0].parameters) == parameters

    def test_parse_streaming_increment_normal_text(self, sample_tools, parser):
        """Test streaming parser handles normal text without tool calls."""
        text = "Hello, how can I help?"

        result = parser.parse_streaming_increment(text, sample_tools)

        assert result.normal_text == text
        assert len(result.calls) == 0

    def test_parse_streaming_increment_partial_bot_token(
            self, sample_tools, parser, tool_parser_test_cases):
        """Test streaming parser buffers partial bot token."""
        text = tool_parser_test_cases.parse_streaming_increment_partial_bot_token

        result = parser.parse_streaming_increment(text, sample_tools)

        assert result.normal_text == ""
        assert len(result.calls) == 0

    def test_undefined_tool(self, sample_tools, parser, tool_parser_test_cases):
        """Test the parser handles undefined tool gracefully."""
        text = tool_parser_test_cases.undefined_tool

        result = parser.detect_and_parse(text, sample_tools)

        # Should return the tool call with tool_index=-1.
        assert len(result.calls) == 1
        assert result.calls[0].tool_index == -1


class TestKimiK2ToolParser(BaseToolParserTestClass):
    """Test suite for KimiK2ToolParser class."""

    def make_parser(self):
        return KimiK2ToolParser()

    def make_tool_parser_test_cases(self):
        return ToolParserTestCases(
            has_tool_call_true=
            'Some text <|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{"location": "NYC"}<|tool_call_end|><|tool_calls_section_end|>',
            detect_and_parse_single_tool=(
                # Input text.
                ('Normal text'
                 '<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{"location": "NYC"}<|tool_call_end|><|tool_calls_section_end|>'
                 ),
                # Expected `normal_text`.
                "Normal text",
                # Expected `name`.
                "get_weather",
                # Expected `parameters`.
                {
                    "location": "NYC"
                },
            ),
            detect_and_parse_multiple_tools=(
                # Input text.
                ('<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{"location":"LA"}<|tool_call_end|>\n'
                 '<|tool_call_begin|>functions.search_web:0<|tool_call_argument_begin|>{"query":"AI"}<|tool_call_end|><|tool_calls_section_end|>'
                 ),
                # Expected names.
                ("get_weather", "search_web"),
            ),
            detect_and_parse_malformed_tool=
            ('<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>MALFORMED<|tool_call_end|><|tool_calls_section_end|>'
             ),
            detect_and_parse_with_parameters_key=(
                # Input text.
                ('<|tool_calls_section_begin|><|tool_call_begin|>functions.search_web:0<|tool_call_argument_begin|>{"query":"test"}<|tool_call_end|><|tool_calls_section_end|>'
                 ),
                # Expected `name`.
                "search_web",
                # Expected `parameters`.
                {
                    "query": "test"
                },
            ),
            parse_streaming_increment_partial_bot_token=
            "<|tool_calls_section_begin|><|tool_call_be",
            undefined_tool=
            '<|tool_calls_section_begin|><|tool_call_begin|>functions.undefined_func:0<|tool_call_argument_begin|>{"arg":"any value"}<|tool_call_end|><|tool_calls_section_end|>',
        )

    def test_initialization(self, parser):
        """Test that Qwen3ToolParser initializes correctly."""
        assert parser.bot_token == "<|tool_calls_section_begin|>"
        assert parser.eot_token == "<|tool_calls_section_end|>"

    def test_parse_streaming_increment_complete_tool_call(
            self, sample_tools, parser):
        """Test streaming parser with complete tool call in chunks."""

        # Send bot token
        parser.parse_streaming_increment("<|tool_calls_section_begin|>",
                                         sample_tools)

        # Send partial tool call with name
        result = parser.parse_streaming_increment(
            '<|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{',
            sample_tools)

        # Should send tool name
        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert result.calls[0].parameters == ""

        # Send arguments
        result = parser.parse_streaming_increment(
            '"location":"SF"}<|tool_call_end|>', sample_tools)

        # Should stream arguments
        assert len(result.calls) == 1
        assert json.loads(result.calls[0].parameters) == {"location": "SF"}

    def test_parse_streaming_increment_multiple_tools_streaming(
            self, sample_tools, parser):
        """Test streaming parser handles multiple tool calls.

        Each call goes out whole, with its arguments, in the increment that
        completes it.
        """

        # First tool
        parser.parse_streaming_increment('<|tool_calls_section_begin|>',
                                         sample_tools)
        result = parser.parse_streaming_increment(
            '<|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{"location":"NYC"}<|tool_call_end|>',
            sample_tools)
        assert [(call.tool_index, call.name, call.parameters)
                for call in result.calls] == [(0, "get_weather",
                                               '{"location":"NYC"}')]

        # Second tool
        result = parser.parse_streaming_increment(
            '<|tool_call_begin|>functions.search_web:0<|tool_call_argument_begin|>{"arg": "any value"}<|tool_call_end|>',
            sample_tools)
        assert [(call.tool_index, call.name, call.parameters)
                for call in result.calls] == [(1, "search_web",
                                               '{"arg": "any value"}')]

        result = parser.parse_streaming_increment('<|tool_calls_section_end|>',
                                                  sample_tools)
        assert result.calls == []
        assert result.normal_text == ""

    def test_structure_info_function(self):
        """Test structure_info returns correct lambda function."""
        parser = KimiK2ToolParser()
        func = parser.structure_info()

        info = func("test_function")

        assert isinstance(info, StructureInfo)
        assert info.begin == '<|tool_calls_section_begin|><|tool_call_begin|>functions.test_function:0<|tool_call_argument_begin|>'
        assert info.end == "<|tool_call_end|><|tool_calls_section_end|>"
        assert info.trigger == "<|tool_calls_section_begin|>"

    def test_structure_info_different_names(self):
        """Test structure_info works with different function names."""
        parser = KimiK2ToolParser()
        func = parser.structure_info()

        info1 = func("get_weather")
        info2 = func("search_web")

        assert "get_weather" in info1.begin
        assert "search_web" in info2.begin
        assert info1.end == info2.end == "<|tool_call_end|><|tool_calls_section_end|>"

    def test_undefined_tool(self, sample_tools, parser, tool_parser_test_cases):
        """KimiK2 has custom detect_and_parse that filters undefined tools."""
        text = tool_parser_test_cases.undefined_tool

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 0

    @pytest.mark.parametrize("chunk_size", [1, 7, 1000])
    def test_undefined_tool_is_not_streamed(
            self, sample_tools: list[ChatCompletionToolsParam],
            tool_parser_test_cases: ToolParserTestCases,
            chunk_size: int) -> None:
        """Streaming filters undefined tools as detect_and_parse does."""
        text = tool_parser_test_cases.undefined_tool
        parser = KimiK2ToolParser()

        calls = []
        for start in range(0, len(text), chunk_size):
            calls += parser.parse_streaming_increment(
                text[start:start + chunk_size], sample_tools).calls
        calls += parser.finish(sample_tools).calls

        assert calls == []
        assert parser.prev_tool_call_arr == []

    def test_kimi_k2_format_compliance(self, sample_tools, parser):
        """Test that KimiK2ToolParser follows the documented format structure."""

        # Test the exact format from the docstring
        text = '<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{"location":"Tokyo"}<|tool_call_end|><|tool_calls_section_end|>'

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert json.loads(result.calls[0].parameters) == {"location": "Tokyo"}

    def test_hyphenated_function_name(self):
        """Test that function names containing hyphens are parsed."""
        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="get-weather",
                    parameters={
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string"
                            }
                        },
                    },
                ),
            )
        ]
        tool_call = ('<|tool_call_begin|>functions.get-weather:0'
                     '<|tool_call_argument_begin|>{"location":"Tokyo"}'
                     '<|tool_call_end|>')

        result = KimiK2ToolParser().detect_and_parse(
            '<|tool_calls_section_begin|>' + tool_call +
            '<|tool_calls_section_end|>', tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "get-weather"
        assert json.loads(result.calls[0].parameters) == {"location": "Tokyo"}

        parser = KimiK2ToolParser()
        parser.parse_streaming_increment('<|tool_calls_section_begin|>', tools)
        result = parser.parse_streaming_increment(tool_call, tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "get-weather"

    def test_integer_too_long_to_convert_is_not_streamed_as_text(
            self, sample_tools):
        """Arguments json.loads cannot convert do not reach the text.

        Past Python's integer digit limit json.loads raises a ValueError that
        is not a JSONDecodeError. The call is then read like arguments that do
        not parse yet, whether the number arrives whole or split.
        """
        text = ('<|tool_calls_section_begin|><|tool_call_begin|>'
                'functions.get_weather:0<|tool_call_argument_begin|>'
                '{"location": ' + "9" * 5000 + '}<|tool_call_end|>'
                '<|tool_calls_section_end|>')

        for chunks in ([text], _kimi_k2_split_after(text, "9" * 4400)):
            parser = KimiK2ToolParser()
            results = [
                parser.parse_streaming_increment(chunk, sample_tools)
                for chunk in chunks
            ]
            results.append(parser.finish(sample_tools))

            assert "".join(result.normal_text for result in results) == ""
            assert [
                call.name for result in results for call in result.calls
                if call.name
            ] == ["get_weather"]


_KIMI_K2_WEATHER_CALL = (
    '<|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>'
    '{"location": "San Francisco, CA", "unit": "celsius"}<|tool_call_end|>')
_KIMI_K2_SEARCH_CALL = (
    '<|tool_call_begin|>functions.search_web:1<|tool_call_argument_begin|>'
    '{"query": "SF \\"weather\\" {today} <b>"}<|tool_call_end|>')
_KIMI_K2_OUTPUTS = {
    "one_call": ("<|tool_calls_section_begin|>" + _KIMI_K2_WEATHER_CALL +
                 "<|tool_calls_section_end|>"),
    "two_calls": ("<|tool_calls_section_begin|>" + _KIMI_K2_WEATHER_CALL +
                  _KIMI_K2_SEARCH_CALL + "<|tool_calls_section_end|>"),
    "text_before_a_call":
    ("Sure, checking.<|tool_calls_section_begin|>" + _KIMI_K2_WEATHER_CALL +
     "<|tool_calls_section_end|>"),
    "text_around_calls": ("Let me check both.\n<|tool_calls_section_begin|>" +
                          _KIMI_K2_WEATHER_CALL + "\n" + _KIMI_K2_SEARCH_CALL +
                          "<|tool_calls_section_end|>\nDone."),
    "call_without_arguments":
    ("<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0"
     "<|tool_call_argument_begin|>{}<|tool_call_end|>"
     "<|tool_calls_section_end|>"),
    # Both parses skip a call to a function the request does not declare.
    "undeclared_call_between_calls":
    ("<|tool_calls_section_begin|>" + _KIMI_K2_WEATHER_CALL +
     "<|tool_call_begin|>functions.undefined_func:1<|tool_call_argument_begin|>"
     '{"arg": "any value"}<|tool_call_end|>' + _KIMI_K2_SEARCH_CALL +
     "<|tool_calls_section_end|>"),
    # Neither parse reads a call whose id lacks the ":<index>" suffix.
    "id_without_index_then_a_call":
    ("<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather"
     "<|tool_call_argument_begin|>{}<|tool_call_end|>" + _KIMI_K2_SEARCH_CALL +
     "<|tool_calls_section_end|>"),
    "undeclared_missing_end_then_declared":
    ('<|tool_calls_section_begin|><|tool_call_begin|>functions.undefined_func:0'
     '<|tool_call_argument_begin|>{"arg": "incomplete call"}\n' +
     _KIMI_K2_SEARCH_CALL + '<|tool_calls_section_end|>'),
    "undeclared_quoted_end_and_call_then_declared":
    ('<|tool_calls_section_begin|><|tool_call_begin|>functions.undefined_func:0'
     '<|tool_call_argument_begin|>' +
     json.dumps({"arg": "literal <|tool_call_end|>" + _KIMI_K2_SEARCH_CALL}) +
     '<|tool_call_end|>\n' + _KIMI_K2_WEATHER_CALL +
     '<|tool_calls_section_end|>'),
    "declared_then_truncated_undeclared":
    ('<|tool_calls_section_begin|>' + _KIMI_K2_WEATHER_CALL +
     '\n<|tool_call_begin|>functions.undefined_func:1'
     '<|tool_call_argument_begin|>{"arg": "truncated'),
}


def _kimi_k2_split_after(text, prefix_end):
    """Two increments: up to the end of `prefix_end`, then the rest."""
    cut = text.index(prefix_end) + len(prefix_end)
    return [text[:cut], text[cut:]]


# The outputs above, and ones that stop inside a call's arguments and inside
# the token that ends the calls.
_KIMI_K2_TEXT_CASES = dict(
    _KIMI_K2_OUTPUTS,
    stream_cut_inside_a_call=_kimi_k2_split_after(
        _KIMI_K2_OUTPUTS["text_around_calls"], '"unit": "cel')[0],
    stream_cut_inside_the_end_token=_kimi_k2_split_after(
        _KIMI_K2_OUTPUTS["text_around_calls"], "<|tool_calls_section_e")[0],
)


class TestKimiK2StreamingMatchesWholeTextParse:
    """Streamed Kimi K2 calls and text end equal to the whole-text parse.

    Whatever the increments, a client assembling the streamed calls by index
    must end with the calls ``detect_and_parse`` finds in the whole text,
    including when a call arrives in the last increment, after which nothing
    can release it, and when an increment ends inside one of the format's
    tokens.
    """

    @staticmethod
    def _decoded_arguments(parameters):
        """Decode streamed arguments; text that is not JSON stays visible."""
        try:
            return json.loads(parameters)
        except json.JSONDecodeError:
            return f"<not JSON: {parameters!r}>"

    @classmethod
    def _whole_text_calls(cls, text, tools):
        result = KimiK2ToolParser().detect_and_parse(text, tools)
        return [(index, call.name, cls._decoded_arguments(call.parameters))
                for index, call in enumerate(result.calls)]

    @classmethod
    def _streamed_calls(cls, chunks, tools):
        """Assemble the calls by tool index, as a streaming client does."""
        parser = KimiK2ToolParser()
        results = [
            parser.parse_streaming_increment(chunk, tools) for chunk in chunks
        ]
        results.append(parser.finish(tools))
        calls = {}
        for result in results:
            indices = [call.tool_index for call in result.calls]
            assert len(indices) == len(set(indices)), (
                f"one increment repeats a tool index: {indices}")
            for call in result.calls:
                name, arguments = calls.get(call.tool_index, (None, ""))
                calls[call.tool_index] = (name or call.name,
                                          arguments + call.parameters)
        return [(index, name, cls._decoded_arguments(arguments))
                for index, (name, arguments) in sorted(calls.items())]

    @pytest.mark.parametrize("output", sorted(_KIMI_K2_OUTPUTS))
    def test_streamed_calls_match_whole_text_parse(self, sample_tools, output):
        """Whole output, one character, fixed sizes, every two-way split.

        The per-character and two-way chunkings end an increment at every
        position inside each of the format's tokens.
        """
        text = _KIMI_K2_OUTPUTS[output]
        expected = self._whole_text_calls(text, sample_tools)
        assert expected and all(
            isinstance(arguments, dict) for _, _, arguments in expected)

        chunkings = list(_chunkings(text))
        differing = [
            label for label, chunks in chunkings
            if self._streamed_calls(chunks, sample_tools) != expected
        ]

        assert not differing, (
            f"{len(differing)} of {len(chunkings)} chunkings end with other "
            f"calls than the whole-text parse, e.g. {differing[:8]}")

    @pytest.mark.parametrize("output", sorted(_KIMI_K2_TEXT_CASES))
    def test_streamed_text_matches_whole_text_parse(self, sample_tools, output):
        """The streamed text is the whole-text parse's, for every chunking.

        That is the text before the tool calls, with no part of them: also
        when that text shares an increment with a call, when text follows the
        calls, and from finish() when the stream stops inside a call or a
        token.
        """
        text = _KIMI_K2_TEXT_CASES[output]
        expected = KimiK2ToolParser().detect_and_parse(text,
                                                       sample_tools).normal_text
        assert "<|" not in expected and "functions." not in expected

        chunkings = list(_chunkings(text))
        differing = []
        for label, chunks in chunkings:
            parser = KimiK2ToolParser()
            results = [
                parser.parse_streaming_increment(chunk, sample_tools)
                for chunk in chunks
            ]
            results.append(parser.finish(sample_tools))
            streamed_text = "".join(result.normal_text for result in results)
            if streamed_text != expected:
                differing.append((label, streamed_text))

        assert not differing, (
            f"{len(differing)} of {len(chunkings)} chunkings stream other "
            f"text than {expected!r}, e.g. {differing[:4]}")

    @pytest.mark.parametrize(
        "chunks",
        [
            _kimi_k2_split_after(
                "Let me check.\n" + _KIMI_K2_OUTPUTS["one_call"],
                "<|tool_calls_section_begin|>"),
            _kimi_k2_split_after(_KIMI_K2_OUTPUTS["one_call"],
                                 "functions.get_wea"),
        ],
        ids=["whole_call_in_last_increment", "last_increment_has_the_rest"],
    )
    def test_last_increment_sends_the_arguments_with_the_name(
            self, sample_tools, chunks):
        """A call first named by the last increment comes with its arguments."""
        parser = KimiK2ToolParser()
        for chunk in chunks[:-1]:
            assert parser.parse_streaming_increment(chunk,
                                                    sample_tools).calls == []

        last = parser.parse_streaming_increment(chunks[-1], sample_tools)

        assert [(call.tool_index, call.name,
                 self._decoded_arguments(call.parameters))
                for call in last.calls] == [(0, "get_weather", {
                    "location": "San Francisco, CA",
                    "unit": "celsius"
                })]
        assert parser.finish(sample_tools).calls == []

    def test_two_calls_in_last_increment_are_both_sent(self, sample_tools):
        """Both whole calls of one increment are released, one item each."""
        parser = KimiK2ToolParser()

        last = parser.parse_streaming_increment(_KIMI_K2_OUTPUTS["two_calls"],
                                                sample_tools)

        assert [(call.tool_index, call.name,
                 self._decoded_arguments(call.parameters))
                for call in last.calls] == [
                    (0, "get_weather", {
                        "location": "San Francisco, CA",
                        "unit": "celsius"
                    }),
                    (1, "search_web", {
                        "query": 'SF "weather" {today} <b>'
                    }),
                ]
        assert parser.finish(sample_tools).calls == []

    def test_text_that_ends_like_a_token_is_kept(self, sample_tools):
        """Text held back as the possible start of a token is released.

        An increment that ends like the start of a token waits for the next
        one, or for finish() when the stream ends there.
        """
        text = "Is a < b? See <|tool_hint|> and <|tool"
        for label, chunks in _chunkings(text):
            parser = KimiK2ToolParser()
            results = [
                parser.parse_streaming_increment(chunk, sample_tools)
                for chunk in chunks
            ]
            results.append(parser.finish(sample_tools))

            assert "".join(result.normal_text
                           for result in results) == text, label
            assert not any(result.calls for result in results), label

    @pytest.mark.parametrize(
        "chunks",
        [
            [_KIMI_K2_OUTPUTS["text_around_calls"]],
            _kimi_k2_split_after(_KIMI_K2_OUTPUTS["text_around_calls"],
                                 "Let me check both.\n"),
            _kimi_k2_split_after(_KIMI_K2_OUTPUTS["two_calls"],
                                 "functions.sea"),
        ],
        ids=[
            "whole_output_in_one_step", "calls_in_last_step",
            "last_step_has_the_rest"
        ],
    )
    def test_chat_stream_carries_the_arguments_to_the_end(
            self, sample_tools, chunks):
        """The chat stream assembles to the whole-text calls in each case."""
        args = TestForcedToolChoicePostprocessing._make_args(
            sample_tools, tool_parser="kimi_k2", stream=True)

        payloads = TestForcedToolChoicePostprocessing._stream_deltas(
            args, chunks)

        calls = {}
        for payload in payloads:
            for choice in payload["choices"]:
                tool_calls = choice["delta"].get("tool_calls") or []
                indices = [tool_call["index"] for tool_call in tool_calls]
                assert len(indices) == len(set(indices)), (
                    f"one chunk repeats a tool index: {indices}")
                for tool_call in tool_calls:
                    function = tool_call["function"]
                    name, arguments = calls.get(tool_call["index"], (None, ""))
                    calls[tool_call["index"]] = (
                        name or function.get("name"),
                        arguments + (function.get("arguments") or ""))
        streamed = [(index, name, self._decoded_arguments(arguments))
                    for index, (name, arguments) in sorted(calls.items())]

        assert streamed == self._whole_text_calls("".join(chunks), sample_tools)
        assert payloads[-1]["choices"][0]["finish_reason"] == "tool_calls"


_QWEN3_CALL_BODY = ('{"name": "get_weather", "arguments": {"location": "SF"}}'
                    '\n</tool_call>')


class TestQwen3ToolParser(BaseToolParserTestClass):
    """Test suite for Qwen3ToolParser class."""

    def make_parser(self):
        return Qwen3ToolParser()

    def make_tool_parser_test_cases(self):
        return ToolParserTestCases(
            has_tool_call_true=
            'Some text <tool_call>\n{"name":"get_weather"}\n</tool_call>',
            detect_and_parse_single_tool=(
                # Input text.
                ('Normal text\n'
                 '<tool_call>\n'
                 '{"name":"get_weather","arguments":{"location":"NYC"}}\n'
                 '</tool_call>'),
                # Expected `normal_text`.
                "Normal text",
                # Expected `name`.
                "get_weather",
                # Expected `parameters`.
                {
                    "location": "NYC"
                },
            ),
            detect_and_parse_multiple_tools=(
                # Input text.
                ('<tool_call>\n{"name":"get_weather","arguments":{"location":"LA"}}\n</tool_call>\n'
                 '<tool_call>\n{"name":"search_web","arguments":{"query":"AI"}}\n</tool_call>'
                 ),
                # Expected names.
                ("get_weather", "search_web"),
            ),
            detect_and_parse_malformed_tool=
            ('<tool_call>\n{"name":"get_weather","arguments":MALFORMED}\n</tool_call>'
             ),
            detect_and_parse_with_parameters_key=(
                # Input text.
                ('<tool_call>\n{"name":"search_web","parameters":{"query":"test"}}\n</tool_call>'
                 ),
                # Expected `name`.
                "search_web",
                # Expected `parameters`.
                {
                    "query": "test"
                },
            ),
            parse_streaming_increment_partial_bot_token="<tool",
            undefined_tool=
            '<tool_call>\n{"name":"undefined_func","arguments":{}}\n</tool_call>',
        )

    def test_initialization(self, parser):
        """Test that Qwen3ToolParser initializes correctly."""
        assert parser.bot_token == "<tool_call>\n"
        assert parser.eot_token == "\n</tool_call>"
        assert parser.tool_call_separator == "\n"
        assert parser._normal_text_buffer == ""

    # NOTE: this is not put in the base class. Even though it could be made generic, the added logic
    # to do so loses the clarity of this more direct approach.
    def test_parse_streaming_increment_complete_tool_call(
            self, sample_tools, parser):
        """Test streaming parser with complete tool call in chunks."""

        # Send bot token
        parser.parse_streaming_increment("<tool_call>\n", sample_tools)

        # Send partial JSON with name
        result = parser.parse_streaming_increment('{"name":"get_weather"',
                                                  sample_tools)

        # Should send tool name
        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert result.calls[0].parameters == ""

        # Send arguments
        result = parser.parse_streaming_increment(
            ',"arguments":{"location":"SF"}}\n</tool_call>', sample_tools)

        # Should stream arguments
        assert len(result.calls) == 1
        assert json.loads(result.calls[0].parameters) == {"location": "SF"}

    def test_parse_streaming_increment_end_token_handling(
            self, sample_tools, parser):
        """Test streaming parser handles end token correctly."""

        # Send complete tool call
        parser.parse_streaming_increment(
            '<tool_call>\n{"name":"get_weather","arguments":{"location":"NYC"}}\n</tool_call>',
            sample_tools)

        # The end token should be removed from normal text
        # Check buffer state
        assert parser._normal_text_buffer == ""

    def test_parse_streaming_increment_multiple_tools_streaming(
            self, sample_tools, parser):
        """Test streaming parser handles multiple tool calls."""

        # First tool
        parser.parse_streaming_increment('<tool_call>\n', sample_tools)
        parser.parse_streaming_increment(
            '{"name":"get_weather","arguments":{"location":"NYC"}}\n</tool_call>\n',
            sample_tools)

        # Second tool
        parser.parse_streaming_increment('<tool_call>\n', sample_tools)
        result = parser.parse_streaming_increment('{"name":"search_web"',
                                                  sample_tools)

        # Should have started second tool
        assert result.calls[0].name == "search_web"
        assert result.calls[0].parameters == ""
        assert result.calls[0].tool_index == 1

    def test_structure_info_function(self):
        """Test structure_info returns correct lambda function."""
        parser = Qwen3ToolParser()
        func = parser.structure_info()

        info = func("test_function")

        assert isinstance(info, StructureInfo)
        assert info.begin == '<tool_call>\n{"name":"test_function", "arguments":'
        assert info.end == "}\n</tool_call>"
        assert info.trigger == "<tool_call>"

    def test_structure_info_different_names(self):
        """Test structure_info works with different function names."""
        parser = Qwen3ToolParser()
        func = parser.structure_info()

        info1 = func("get_weather")
        info2 = func("search_web")

        assert "get_weather" in info1.begin
        assert "search_web" in info2.begin
        assert info1.end == info2.end == "}\n</tool_call>"

    def test_qwen3_format_compliance(self, sample_tools, parser):
        """Test that Qwen3ToolParser follows the documented format structure."""

        # Test the exact format from the docstring
        text = '<tool_call>\n{"name":"get_weather", "arguments":{"location":"Tokyo"}}\n</tool_call>'

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert json.loads(result.calls[0].parameters) == {"location": "Tokyo"}

    # ------------------------------------------------------------------
    # NVBug 6240584: bare-JSON fallback in detect_and_parse
    #
    # Some Qwen3 chat templates (notably Qwen3.6 FP8 with
    # `--reasoning_parser qwen3_5 --tool_parser qwen3`) emit tool calls
    # as bare JSON, without a `<tool_call>...</tool_call>` wrapper, once
    # the reasoning parser strips the `</think>` block. The parser must
    # recover those before dropping the text into `normal_text`.
    # ------------------------------------------------------------------

    def test_detect_and_parse_bare_json_dict(self, sample_tools, parser):
        """Bare JSON dict without <tool_call> wrapper is parsed as a tool call."""
        text = '{"name":"get_weather","arguments":{"location":"Paris"}}'

        result = parser.detect_and_parse(text, sample_tools)

        assert result.normal_text == ""
        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert json.loads(result.calls[0].parameters) == {"location": "Paris"}

    def test_detect_and_parse_bare_json_list(self, sample_tools, parser):
        """Bare JSON list of tool calls without wrapper is parsed."""
        text = '[{"name":"get_weather","arguments":{"location":"Paris"}}]'

        result = parser.detect_and_parse(text, sample_tools)

        assert result.normal_text == ""
        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert json.loads(result.calls[0].parameters) == {"location": "Paris"}

        for falsy_name in ("false", "{}"):
            mixed = (f'[{{"name":{falsy_name}}},'
                     '{"name":"get_weather","arguments":{"location":"Paris"}}]')
            expected = [("get_weather", {"location": "Paris"})]
            assert _whole_calls(parser, mixed, sample_tools) == expected
            assert _whole_calls(parser, f"<tool_call>\n{mixed}\n</tool_call>",
                                sample_tools) == expected
            content, calls = self._run_stream(mixed, 1, sample_tools)
            assert content == ""
            assert calls == expected

    def test_detect_and_parse_bare_json_parameters_key(self, sample_tools,
                                                       parser):
        """Bare JSON with `parameters` (instead of `arguments`) is still parsed."""
        text = '{"name":"get_weather","parameters":{"location":"Paris"}}'

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert json.loads(result.calls[0].parameters) == {"location": "Paris"}

    def test_detect_and_parse_non_json_text_falls_through(
            self, sample_tools, parser):
        """Plain non-JSON text passes through as normal_text with no calls."""
        text = "Hello world"

        result = parser.detect_and_parse(text, sample_tools)

        assert result.normal_text == "Hello world"
        assert result.calls == []

    def test_detect_and_parse_bare_json_scalar_falls_through(
            self, sample_tools, parser):
        """A JSON scalar (e.g. `"42"`) must fall through cleanly, not crash.

        This exercises the explicit `isinstance(parsed, (dict, list))` guard —
        `parse_base_json` would raise `AttributeError` on a bare int, so the
        guard prevents relying on exception catching for scalar JSON.
        """
        text = "42"

        result = parser.detect_and_parse(text, sample_tools)

        assert result.calls == []
        # No crash is the important part.

    def test_detect_and_parse_malformed_bare_json_falls_through(
            self, sample_tools, parser):
        """Malformed JSON without <tool_call> wrapper falls through cleanly."""
        text = '{"name": "get_weather", "arguments": MALFORMED}'

        result = parser.detect_and_parse(text, sample_tools)

        assert result.calls == []
        assert result.normal_text == text

    def test_detect_and_parse_bare_json_with_trailing_content(
            self, sample_tools, parser):
        """Bare JSON followed by trailing non-whitespace text is still parsed.

        NVBug 6240584 review follow-up: `json.loads(text.strip())` raises
        `json.JSONDecodeError: Extra data` on `'{...} trailing text'`, which
        used to drop the valid tool call into `normal_text`. The parser now
        uses `raw_decode` to consume only the leading JSON value and must
        recover the tool call regardless of what follows.
        """
        text = ('{"name":"get_weather","arguments":{"city":"Paris"}}\n'
                'Extra text after the tool call.')

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert json.loads(result.calls[0].parameters) == {"city": "Paris"}

    # ------------------------------------------------------------------
    # NVBug 6240584: bare-JSON fallback in parse_streaming_increment
    #
    # The streaming path must also recover bare-JSON tool calls when the
    # `<tool_call>` wrapper never appears. Without this, streaming clients
    # receive the JSON as `delta.content` with `finish_reason="stop"`.
    # ------------------------------------------------------------------

    def test_streaming_bare_json_one_chunk(self, sample_tools, parser):
        """A complete bare-JSON tool call arriving in a single chunk emits calls."""
        result = parser.parse_streaming_increment(
            '{"name":"get_weather","arguments":{"city":"Paris"}}', sample_tools)

        names = [c.name for c in result.calls if c.name]
        assert "get_weather" in names
        params = "".join(c.parameters for c in result.calls if c.parameters)
        assert "Paris" in params
        assert result.normal_text == ""

    def test_streaming_bare_json_split_across_chunks(self, sample_tools,
                                                     parser):
        """Bare-JSON tool call split across multiple chunks parses on completion."""
        r1 = parser.parse_streaming_increment('{"name":"get_', sample_tools)
        r2 = parser.parse_streaming_increment('weather","arguments":',
                                              sample_tools)
        r3 = parser.parse_streaming_increment('{"city":"Paris"}}', sample_tools)

        all_calls = list(r1.calls) + list(r2.calls) + list(r3.calls)
        names = [c.name for c in all_calls if c.name]
        assert "get_weather" in names
        params = "".join(c.parameters for c in all_calls if c.parameters)
        assert "Paris" in params

    def test_streaming_bare_json_does_not_leak_content(self, sample_tools,
                                                       parser):
        """After a bare-JSON tool call is emitted, trailing text is not leaked.

        This must be the case even for subsequent empty/whitespace chunks:
        leaking any normal_text would flip `finish_reason` back to `stop`.
        """
        r1 = parser.parse_streaming_increment(
            '{"name":"get_weather","arguments":{"city":"Paris"}}', sample_tools)
        # Any subsequent chunks must not emit normal_text either.
        r2 = parser.parse_streaming_increment("", sample_tools)

        assert r1.normal_text == ""
        assert r2.normal_text == ""

    def test_streaming_non_json_text_flushed_as_normal(self, sample_tools,
                                                       parser):
        """Non-JSON text without a wrapper is flushed to normal_text."""
        result = parser.parse_streaming_increment("Hello world", sample_tools)

        assert result.normal_text == "Hello world"
        assert result.calls == []

    def test_streaming_bare_json_with_trailing_content(self, sample_tools,
                                                       parser):
        """Bare-JSON tool call plus trailing text: emit calls, don't buffer.

        NVBug 6240584 review follow-up: previously the streaming path called
        `json.loads(stripped)`, which fails with `Extra data` when the
        buffered content is `'{...} trailing text'`. The parser would then
        keep buffering forever and never emit the tool call. With
        `raw_decode`, the tool call must be emitted at the JSON boundary
        and the trailing text must be dropped (bare-JSON mode already
        suppresses subsequent chunks).
        """
        result = parser.parse_streaming_increment(
            '{"name":"get_weather","arguments":{"city":"Paris"}}\n'
            'Extra text after the tool call.', sample_tools)

        names = [c.name for c in result.calls if c.name]
        assert "get_weather" in names
        params = "".join(c.parameters for c in result.calls if c.parameters)
        assert "Paris" in params
        # Trailing text must NOT be surfaced as normal_text — it would flip
        # finish_reason back to "stop".
        assert result.normal_text == ""

    def test_streaming_bare_json_trailing_content_split_chunk(
            self, sample_tools, parser):
        """Same as above but the trailing text arrives in a later chunk.

        This exercises the state machine: chunk 1 completes the JSON (parser
        must emit calls now, not wait for more input), chunk 2 arrives after
        the parser is already in `_STREAM_MODE_BARE_JSON` and must be
        suppressed.
        """
        r1 = parser.parse_streaming_increment(
            '{"name":"get_weather","arguments":{"city":"Paris"}}', sample_tools)
        r2 = parser.parse_streaming_increment('\nExtra text.', sample_tools)

        names = [c.name for c in r1.calls if c.name]
        assert "get_weather" in names
        assert r1.normal_text == ""
        # Trailing chunk is fully suppressed.
        assert r2.calls == []
        assert r2.normal_text == ""

    def test_streaming_wrapped_form_unregressed(self, sample_tools, parser):
        """The pre-existing wrapped-form streaming path continues to work."""
        # Send bot token.
        parser.parse_streaming_increment("<tool_call>\n", sample_tools)

        # Partial JSON with name -> emits name with empty params.
        r_name = parser.parse_streaming_increment('{"name":"get_weather"',
                                                  sample_tools)
        assert len(r_name.calls) == 1
        assert r_name.calls[0].name == "get_weather"
        assert r_name.calls[0].parameters == ""

        # Complete the JSON and the wrapper.
        r_args = parser.parse_streaming_increment(
            ',"arguments":{"location":"SF"}}\n</tool_call>', sample_tools)
        assert len(r_args.calls) == 1
        assert json.loads(r_args.calls[0].parameters) == {"location": "SF"}

    @pytest.mark.parametrize(
        "arguments_chunk",
        [', "arguments": {}}', "}", ', "arguments": null}'],
        ids=["empty_object", "key_absent", "explicit_null"],
    )
    def test_streaming_zero_arg_tool(self, parser, arguments_chunk):
        """Test streaming a zero-argument tool call.

        A model can express "no arguments" as an empty object, by omitting the
        key, or as an explicit null. All three have to complete the call and
        stream "{}".
        """
        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="get_time",
                    description="Get current time",
                    parameters={
                        "type": "object",
                        "properties": {},
                    },
                ),
            )
        ]
        chunks = [
            "<tool_call>\n",
            '{"name": "get_time"',
            arguments_chunk,
            "\n</tool_call>",
        ]

        results = [
            parser.parse_streaming_increment(chunk, tools) for chunk in chunks
        ]

        names = [c.name for r in results for c in r.calls if c.name]
        assert "get_time" in names

        # A zero-argument call still has to stream its arguments, otherwise the
        # client is left with arguments="", which is not valid JSON.
        params = "".join(c.parameters for r in results for c in r.calls)
        assert params == "{}", f"Expected '{{}}', got {params!r}"

        # The one-shot path resolves all three shapes to the same "{}".
        oneshot = parser.detect_and_parse("".join(chunks), tools)
        assert oneshot.calls[0].parameters == "{}"

        # The completed call must also be consumed from the buffer, otherwise the
        # parser stays in the tool-call branch and swallows the rest of the output.
        assert "<tool_call>" not in parser._buffer

    @pytest.mark.parametrize(
        "chunks",
        [
            ["Let me check the weather.<tool_call>", "\n", _QWEN3_CALL_BODY],
            ["Let me check", " the weather.<tool_call>\n", _QWEN3_CALL_BODY],
            ["Let me check the weather.<tool_call>\n" + _QWEN3_CALL_BODY],
        ],
        ids=["prefix_with_partial_opener", "prefix_with_opener", "one_chunk"],
    )
    def test_streaming_keeps_text_sharing_a_chunk_with_the_opener(
            self, sample_tools, parser, chunks):
        """Stream text that shares a chunk with the start of a call.

        A multi-token step can deliver the last words before a call together
        with ``<tool_call>``. They are content, as detect_and_parse reports.
        """
        results = [
            parser.parse_streaming_increment(chunk, sample_tools)
            for chunk in chunks
        ]
        results.append(parser.finish(sample_tools))

        content = "".join(r.normal_text for r in results)
        assert content == "Let me check the weather."
        assert content == parser.detect_and_parse("".join(chunks),
                                                  sample_tools).normal_text
        assert [c.name for r in results for c in r.calls
                if c.name] == ["get_weather"]
        arguments = "".join(c.parameters for r in results for c in r.calls)
        assert json.loads(arguments) == {"location": "SF"}

    @staticmethod
    def _run_stream(
        text: str,
        chunk_size: int,
        tools: list[ChatCompletionToolsParam],
    ) -> tuple[str, list[tuple[str | None, Any]]]:
        increments = [
            text[i:i + chunk_size] for i in range(0, len(text), chunk_size)
        ]
        stream_parser = Qwen3ToolParser()
        content, calls = _streamed_output(stream_parser,
                                          increments,
                                          tools,
                                          require_serialized_args=True)
        second = stream_parser.finish(tools)
        assert second.normal_text == ""
        assert second.calls == []
        return content, calls

    def test_detect_and_parse_multiline_argument_with_markup_text(
            self, sample_tools, parser):
        """Multiline string arguments containing tag text remain intact and preserve leading content."""
        expected_query = "line one\n</tool_call> trailing text"
        text = ("Summary\n"
                "<tool_call>\n"
                '{"name": "search_web", "arguments": {"query": "line one\n'
                '</tool_call> trailing text"}}\n'
                "</tool_call>\n"
                "after")

        result = parser.detect_and_parse(text, sample_tools)

        assert result.normal_text == "Summary"
        assert len(result.calls) == 1
        assert result.calls[0].name == "search_web"
        assert json.loads(result.calls[0].parameters) == {
            "query": expected_query
        }

    def test_detect_and_parse_argument_markup_and_following_call(
            self, sample_tools, parser):
        """Argument text containing tool-call markup stays data and subsequent calls remain separate."""
        embedded = (
            'first\n</tool_call>\n<tool_call>\n'
            '{"name": "get_weather", "arguments": {"location": "Boston"}}\n'
            '</tool_call>\nlast')
        text = (
            "<tool_call>\n"
            '{"name": "search_web", "arguments": {"query": '
            '"first\n</tool_call>\n<tool_call>\n'
            '{\\"name\\": \\"get_weather\\", \\"arguments\\": {\\"location\\": \\"Boston\\"}}\n'
            '</tool_call>\nlast"}}\n'
            "</tool_call>\n"
            "<tool_call>\n"
            '{"name": "get_weather", "arguments": {"location": "Seattle"}}\n'
            "</tool_call>")

        assert _whole_calls(parser, text, sample_tools) == [
            ("search_web", {
                "query": embedded
            }),
            ("get_weather", {
                "location": "Seattle"
            }),
        ]

    @pytest.mark.parametrize(
        "text,expected",
        [
            (
                "<tool_call>\n"
                '{"name": "search_web", "arguments": {"query": "a\n</tool_call> b"}}',
                [],
            ),
            (
                "<tool_call>\n"
                '{"name": "search_web", "arguments": {"query": "a\n</tool_call> b"}} extra\n'
                "</tool_call>",
                [],
            ),
            (
                "<tool_call>\n\n</tool_call>\n"
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "LA"}}\n'
                "</tool_call>",
                [("get_weather", {
                    "location": "LA"
                })],
            ),
            (
                "<tool_call>\n"
                '{"name": "search_web", "arguments": MALFORMED}\n'
                "</tool_call>\n"
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "LA"}}\n'
                "</tool_call>",
                [("get_weather", {
                    "location": "LA"
                })],
            ),
            (
                "<tool_call>\n"
                '{"name": "search_web", "arguments": {"query": "unfinished\n'
                "</tool_call>\n"
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "LA"}}\n'
                "</tool_call>",
                [("get_weather", {
                    "location": "LA"
                })],
            ),
            ("<tool_call>\n42\n</tool_call>", []),
            ("<tool_call>\n[1, 2]\n</tool_call>", []),
            (
                "<tool_call>\n"
                '[{"name": {"first": "Ada"}, "bio": "a\n</tool_call> b"}, '
                '{"name": "search_web", "arguments": {"query": "line1\nline2"}}]\n'
                "</tool_call>\n"
                "<tool_call>\n"
                '{"name": ["bad"], "bio": "c\nd"}\n'
                "</tool_call>\n"
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "LA"}}\n'
                "</tool_call>",
                [
                    ("search_web", {
                        "query": "line1\nline2"
                    }),
                    ("get_weather", {
                        "location": "LA"
                    }),
                ],
            ),
            (
                "<tool_call>\n"
                '{"name": "search_web", "arguments": {"query": "line one\nline two"}}\n'
                "</tool_call>",
                [("search_web", {
                    "query": "line one\nline two"
                })],
            ),
            (
                "<tool_call>\n"
                '{"name": "search_web", "arguments": {"query": "touch\\u00e9\n</tool_call> doc"}}\n'
                "</tool_call>",
                [("search_web", {
                    "query": "touch\u00e9\n</tool_call> doc"
                })],
            ),
            (
                "<tool_call>\n"
                '{"name": "search_web", "arguments": {"query": "\\ud83d\\ude00\n</tool_call> doc"}}\n'
                "</tool_call>",
                [("search_web", {
                    "query": "\U0001f600\n</tool_call> doc"
                })],
            ),
            (
                "<tool_call>\n"
                '{"name": "search_web", "arguments": {"query": "' +
                ("x\n</tool_call>\n" * 20) + 'end"}}\n'
                "</tool_call>",
                [("search_web", {
                    "query": ("x\n</tool_call>\n" * 20) + "end"
                })],
            ),
        ],
        ids=[
            "unclosed_frame",
            "extra_data_before_close",
            "empty_frame_then_valid",
            "malformed_frame_then_valid",
            "unfinished_string_frame_then_valid",
            "scalar_json_in_frame",
            "scalar_list_in_frame",
            "non_string_name_entry_skipped",
            "multiline_without_embedded_closer",
            "unicode_escape_before_embedded_closer",
            "surrogate_pair_before_embedded_closer",
            "many_embedded_closers_recovered",
        ],
    )
    def test_detect_and_parse_wrapped_block_boundaries(self, sample_tools,
                                                       parser, text, expected):
        """Skip invalid, unclosed, and non-object frames and preserve valid calls."""
        assert _whole_calls(parser, text, sample_tools) == expected

    @pytest.mark.parametrize(
        "text,expected",
        [
            (
                "<tool_call>\n\u00a0"
                '{"name": "get_weather", "arguments": {"location": "LA"}}'
                "\u00a0\n</tool_call>",
                [("get_weather", {
                    "location": "LA"
                })],
            ),
            (
                "<tool_call>\n\u00a0"
                '{"name": "search_web", "arguments": {"query": "a\n</tool_call> b"}}'
                "\u00a0\n</tool_call>",
                [("search_web", {
                    "query": "a\n</tool_call> b"
                })],
            ),
        ],
        ids=["unicode_padding", "unicode_padding_multiline_markup"],
    )
    def test_wrapped_block_unicode_whitespace_padding(self, sample_tools,
                                                      parser, text, expected):
        """Accept Unicode whitespace padding around wrapped JSON in batch and streaming."""
        assert _whole_calls(parser, text, sample_tools) == expected
        for chunk_size in (1, 7, len(text)):
            _, calls = self._run_stream(text, chunk_size, sample_tools)
            assert calls == expected

    @pytest.mark.parametrize(
        "text,expected_normal,expected_stream_normal,expected_calls,stream_sizes",
        [
            (
                '{"name": "search_web", "arguments": {"query": "line one\nline two"}}',
                "",
                "",
                [("search_web", {
                    "query": "line one\nline two"
                })],
                (1, 7, 1024),
            ),
            (
                '{"name": "search_web", "arguments": {"query": "example:\n<tool_call>\nbody"}}',
                "",
                "",
                [("search_web", {
                    "query": "example:\n<tool_call>\nbody"
                })],
                (1, 7, 1024),
            ),
            (
                '{"name": "search_web", "arguments": {"query": "line one\nline two"}} note <',
                "",
                "",
                [("search_web", {
                    "query": "line one\nline two"
                })],
                (1, 7, 1024),
            ),
            (
                '{"name": "Oslo", "description": "Capital of Norway"}\n'
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "Oslo"}}\n'
                "</tool_call>",
                '{"name": "Oslo", "description": "Capital of Norway"}',
                '{"name": "Oslo", "description": "Capital of Norway"}\n',
                [("get_weather", {
                    "location": "Oslo"
                })],
                (7, 1024),
            ),
            (
                '{"name": "Oslo", "description": "Capital of Norway"}\n'
                "<tool_call>\n",
                '{"name": "Oslo", "description": "Capital of Norway"}',
                '{"name": "Oslo", "description": "Capital of Norway"}\n',
                [],
                (7, 1024),
            ),
            (
                '{"name": "Oslo", "note": "see <tool_call>\nfoo"}\n'
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "Oslo"}}\n'
                "</tool_call>",
                '{"name": "Oslo", "note": "see <tool_call>\nfoo"}',
                '{"name": "Oslo", "note": "see <tool_call>\nfoo"}\n',
                [("get_weather", {
                    "location": "Oslo"
                })],
                (1, 7, 1024),
            ),
            (
                '{"name": "Oslo", "description": "Capital of Norway\nBy the fjord"}',
                '{"name": "Oslo", "description": "Capital of Norway\nBy the fjord"}',
                '{"name": "Oslo", "description": "Capital of Norway\nBy the fjord"}',
                [],
                (1, 7, 1024),
            ),
            (
                '{"name": {"first": "Ada", "last": "Lovelace"}, "bio": "line one\nline two"}',
                '{"name": {"first": "Ada", "last": "Lovelace"}, "bio": "line one\nline two"}',
                '{"name": {"first": "Ada", "last": "Lovelace"}, "bio": "line one\nline two"}',
                [],
                (1, 7, 1024),
            ),
            (
                '{"name": "search_web", "note": "see <tool_call>\nfoo"}\n'
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "Oslo"}}\n'
                "</tool_call>",
                '{"name": "search_web", "note": "see <tool_call>\nfoo"}',
                '{"name": "search_web", "note": "see <tool_call>\nfoo"}\n',
                [("get_weather", {
                    "location": "Oslo"
                })],
                (1, 7, 1024),
            ),
            (
                '[{"name": "search_web", "arguments": {"query": "a\nb"}}, {"name": "Oslo"}]',
                '[{"name": "search_web", "arguments": {"query": "a\nb"}}, {"name": "Oslo"}]',
                '[{"name": "search_web", "arguments": {"query": "a\nb"}}, {"name": "Oslo"}]',
                [],
                (1, 7, 1024),
            ),
            (
                "[{]<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "SF"}}\n'
                "</tool_call>",
                "[{]",
                "[{]",
                [("get_weather", {
                    "location": "SF"
                })],
                (1, 7, 1024),
            ),
            (
                "[" + ("9" * 4301) + "]\n"
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "SF"}}\n'
                "</tool_call>",
                "[" + ("9" * 4301) + "]",
                "[" + ("9" * 4301) + "]\n",
                [("get_weather", {
                    "location": "SF"
                })],
                (10000, ),
            ),
            (
                "[Note: checking the weather\n"
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "SF"}}\n'
                "</tool_call>",
                "[Note: checking the weather",
                "[Note: checking the weather\n",
                [("get_weather", {
                    "location": "SF"
                })],
                (1, 7, 1024),
            ),
            (
                '{"k": ' + ("[" * 2000) + ' "v"\n'
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "SF"}}\n'
                "</tool_call>",
                '{"k": ' + ("[" * 2000) + ' "v"',
                '{"k": ' + ("[" * 2000) + ' "v"\n',
                [("get_weather", {
                    "location": "SF"
                })],
                (10000, ),
            ),
            (
                "[1, 2, 3] are the numbers.",
                "[1, 2, 3] are the numbers.",
                "[1, 2, 3] are the numbers.",
                [],
                (1, 7, 1024),
            ),
            (
                '{"name": "search_web", "description": "line one\nline two"}',
                '{"name": "search_web", "description": "line one\nline two"}',
                '{"name": "search_web", "description": "line one\nline two"}',
                [],
                (1, 7, 1024),
            ),
            (
                '{"name": "search_web", "arguments": "line one\nline two"}',
                '{"name": "search_web", "arguments": "line one\nline two"}',
                '{"name": "search_web", "arguments": "line one\nline two"}',
                [],
                (1, 7, 1024),
            ),
            (
                '{"name": "search_web", "parameters": {"query": "line one\nline two"}}',
                "",
                "",
                [("search_web", {
                    "query": "line one\nline two"
                })],
                (1, 7, 1024),
            ),
            (
                '{"name": "search_web"}',
                "",
                "",
                [("search_web", {})],
                (1, 7, 1024),
            ),
            (
                '[{"name": "search_web", "arguments": {"query": "line one\nline two"}}, '
                '{"name": "get_weather"}, '
                '{"name": "get_weather", "arguments": null}, '
                '{"name": "get_weather", "parameters": null}]',
                "",
                "",
                [
                    ("search_web", {
                        "query": "line one\nline two"
                    }),
                    ("get_weather", {}),
                    ("get_weather", {}),
                    ("get_weather", {}),
                ],
                (1, 7, 1024),
            ),
            (
                '[{"name": "search_web", "arguments": {"query": "line one\nline two"}}, {"name": "get_weather", "description": "city"}]',
                '[{"name": "search_web", "arguments": {"query": "line one\nline two"}}, {"name": "get_weather", "description": "city"}]',
                '[{"name": "search_web", "arguments": {"query": "line one\nline two"}}, {"name": "get_weather", "description": "city"}]',
                [],
                (1, 7, 1024),
            ),
            (
                '{"name": "search_web", "parameters": "line one\nline two", "arguments": {"query": "ok"}}',
                '{"name": "search_web", "parameters": "line one\nline two", "arguments": {"query": "ok"}}',
                '{"name": "search_web", "parameters": "line one\nline two", "arguments": {"query": "ok"}}',
                [],
                (1, 7, 1024),
            ),
        ],
        ids=[
            "multiline_string",
            "opening_marker_in_argument",
            "trailing_less_than_released_at_eof",
            "json_prose_with_name_before_wrapped_call",
            "json_prose_followed_by_bare_opener",
            "json_prose_with_embedded_marker_before_wrapped_call",
            "multiline_undeclared_metadata_preserved",
            "multiline_structured_name_metadata_preserved",
            "declared_name_multiline_prose_before_wrapped_call",
            "multiline_mixed_array_preserved",
            "malformed_prefix_before_wrapped_call",
            "oversized_integer_prefix_before_wrapped_call",
            "unbalanced_bracket_note_before_wrapped_call",
            "deeply_nested_prefix_before_wrapped_call",
            "non_dict_list_prose_preserved",
            "declared_name_multiline_metadata_preserved",
            "declared_name_non_object_arguments_preserved",
            "multiline_parameters_key",
            "strict_bare_zero_arg_control",
            "multiline_list_with_zero_arg_and_null_siblings",
            "multiline_list_with_metadata_sibling_preserved",
            "declared_name_ambiguous_aliases_preserved",
        ],
    )
    def test_bare_json_dispatch_and_multiline_strings(
            self, sample_tools, parser, text, expected_normal,
            expected_stream_normal, expected_calls, stream_sizes):
        """Bare JSON calls keep multiline and marker text as arguments while leading JSON prose yields to wrapped calls."""
        result = parser.detect_and_parse(text, sample_tools)
        assert result.normal_text == expected_normal
        assert _whole_calls(parser, text, sample_tools) == expected_calls

        for chunk_size in stream_sizes:
            content, calls = self._run_stream(text, chunk_size, sample_tools)
            assert content == expected_stream_normal
            assert calls == expected_calls

    def test_streaming_strict_bare_call_released_at_eof(self, sample_tools,
                                                        parser):
        """A strict bare call held by a trailing partial opener is emitted once at finish()."""
        text = ('{"name": "get_weather", "arguments": {"location": "SF"}} '
                "<tool_call>")
        inc = parser.parse_streaming_increment(text, sample_tools)
        assert inc.normal_text == ""
        assert inc.calls == []

        final = parser.finish(sample_tools)
        assert final.normal_text == ""
        names = [c.name for c in final.calls if c.name]
        assert names == ["get_weather"]
        params = "".join(c.parameters for c in final.calls if c.parameters)
        assert json.loads(params) == {"location": "SF"}

    @pytest.mark.parametrize("chunk_size", [1, 7, 1024],
                             ids=["char_by_char", "small_chunks", "one_chunk"])
    def test_streaming_multiline_argument_with_markup_text(
            self, sample_tools, chunk_size):
        """Streaming preserves leading content, multiline tag arguments, and subsequent calls."""
        text = ("Summary\n"
                "<tool_call>\n"
                '{"name": "search_web", "arguments": {"query": "line one\n'
                '</tool_call> trailing text"}}\n'
                "</tool_call>\n"
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "NYC"}}\n'
                "</tool_call>")
        content, calls = self._run_stream(text, chunk_size, sample_tools)
        assert content == "Summary\n"
        assert calls == [
            ("search_web", {
                "query": "line one\n</tool_call> trailing text"
            }),
            ("get_weather", {
                "location": "NYC"
            }),
        ]

    @pytest.mark.parametrize(
        "text",
        [
            "<tool_call>\n"
            '{"name": "search_web", "arguments": {"query": "line one\nline two"}}',
            "<tool_call>\n"
            '{"name": "search_web", "arguments": {"query": "line one\n</tool_call> tail"}}',
        ],
        ids=["multiline_unclosed", "multiline_markup_unclosed"],
    )
    def test_streaming_non_strict_unclosed_frame_does_not_complete(
            self, sample_tools, parser, text):
        """Non-strict wrapped inputs without a closing delimiter do not complete in batch or streaming."""
        assert _whole_calls(parser, text, sample_tools) == []

        one_chunk_content, one_chunk_calls = self._run_stream(
            text, len(text), sample_tools)
        assert one_chunk_content == ""
        assert one_chunk_calls == []

        char_parser = Qwen3ToolParser()
        args_by_idx = {}
        decoder = json.JSONDecoder(strict=False)
        steps = [
            char_parser.parse_streaming_increment(ch, sample_tools)
            for ch in text
        ]
        steps.append(char_parser.finish(sample_tools))
        for step in steps:
            for call in step.calls:
                if call.parameters:
                    args_by_idx[call.tool_index] = (
                        args_by_idx.get(call.tool_index, "") + call.parameters)
                    with pytest.raises(json.JSONDecodeError):
                        decoder.raw_decode(args_by_idx[call.tool_index])
        for raw_params in args_by_idx.values():
            with pytest.raises(json.JSONDecodeError):
                decoder.raw_decode(raw_params)

    @pytest.mark.parametrize(
        "text,expected_normal,expected_calls",
        [
            (
                "Summary\n"
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "SF"}}\n'
                "</tool_call> trailing prose",
                "Summary\n",
                [("get_weather", {
                    "location": "SF"
                })],
            ),
            (
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "SF"}}',
                "",
                [("get_weather", {
                    "location": "SF"
                })],
            ),
            (
                "<tool_call>\n"
                '{"name": "search_web", "arguments": {"query": "first"}}\n'
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "SF"}}\n'
                "</tool_call>",
                "",
                [
                    ("search_web", {
                        "query": "first"
                    }),
                    ("get_weather", {
                        "location": "SF"
                    }),
                ],
            ),
            (
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"rate": 1.2e-3, "values": [3, 14, 27]}}\n'
                "</tool_call>",
                "",
                [("get_weather", {
                    "rate": 0.0012,
                    "values": [3, 14, 27]
                })],
            ),
        ],
        ids=[
            "same_line_trailing_prose_suppressed",
            "single_call_omitted_closer",
            "two_calls_first_closer_omitted",
            "scientific_notation_and_array",
        ],
    )
    def test_streaming_preserves_existing_wrapped_controls(
            self, sample_tools, text, expected_normal, expected_calls):
        """Existing wrapped streaming behavior for trailing text and omitted closers stays intact."""
        for chunk_size in (1, 1024):
            content, calls = self._run_stream(text, chunk_size, sample_tools)
            assert content == expected_normal
            assert calls == expected_calls

    @pytest.mark.parametrize(
        "text,expected_content,expected_calls",
        [
            (
                "<tool_call>\n"
                '"done"\n'
                "</tool_call>\n"
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "LA"}}\n'
                "</tool_call>",
                "",
                [("get_weather", {
                    "location": "LA"
                })],
            ),
            (
                "<tool_call>\n"
                '"line1\nline2"\n'
                "</tool_call>\n"
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "LA"}}\n'
                "</tool_call>",
                "",
                [("get_weather", {
                    "location": "LA"
                })],
            ),
            (
                "<tool_call>\n"
                '{"name": false}\n'
                "</tool_call>\n"
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "LA"}}\n'
                "</tool_call>",
                "",
                [("get_weather", {
                    "location": "LA"
                })],
            ),
            (
                "<tool_call>\n"
                '{"name": {"first": "Ada"}, "bio": "a\nb"}\n'
                "</tool_call>\n"
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "LA"}}\n'
                "</tool_call>",
                "",
                [("get_weather", {
                    "location": "LA"
                })],
            ),
            (
                "<tool_call>\n"
                '[{"name": "search_web", "arguments": {"query": "a\nb"}}]\n'
                "</tool_call>\n"
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "LA"}}\n'
                "</tool_call>",
                "",
                [("get_weather", {
                    "location": "LA"
                })],
            ),
            (
                "<tool_call>\n"
                "{}\n"
                "</tool_call>\n"
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "LA"}}\n'
                "</tool_call>",
                "",
                [("get_weather", {
                    "location": "LA"
                })],
            ),
            (
                "<tool_call>\n"
                '{"name": false}\n'
                "</tool_call>\n"
                "Notes.",
                "",
                [],
            ),
            (
                "HEAD </to<tool_call>\n"
                "{}\n"
                "</tool_call>\n"
                "Here you go.",
                "HEAD </to",
                [],
            ),
            (
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "LA"}}\n'
                "</tool_call>\n"
                "<tool_call>\n"
                "{}\n"
                "</tool_call>"
                "Notes.\nDone.",
                "",
                [("get_weather", {
                    "location": "LA"
                })],
            ),
            (
                "<tool_call>\n"
                '{"name": "get_weather", "arguments": {"location": "LA"}}\n'
                "</tool_call>\n"
                "<tool_call>\n"
                "{}\n"
                "</tool_call>\n"
                "<tool_call>\n"
                '{"name": "search_web", "arguments": {"query": "hi"}}\n'
                "</tool_call>",
                "",
                [
                    ("get_weather", {
                        "location": "LA"
                    }),
                    ("search_web", {
                        "query": "hi"
                    }),
                ],
            ),
        ],
        ids=[
            "closed_strict_scalar_then_valid",
            "closed_multiline_scalar_then_valid",
            "closed_falsy_name_then_valid",
            "closed_non_string_name_then_valid",
            "closed_multiline_array_then_valid",
            "closed_empty_object_then_valid",
            "closed_falsy_name_then_prose",
            "prefix_partial_closer_before_closed_empty_object_then_prose",
            "valid_call_then_closed_empty_object_then_prose",
            "valid_call_then_closed_empty_object_then_valid",
        ],
    )
    def test_streaming_skips_closed_rejected_wrapped_frames(
            self, sample_tools, parser, text, expected_content, expected_calls):
        """Closed non-object or invalid-name wrapped frames are skipped without leaking post-opener prose or blocking later calls."""
        from unittest.mock import patch

        assert parser.detect_and_parse(
            text, sample_tools).normal_text == expected_content

        closer_ends = []
        pos = 0
        while True:
            idx = text.find("</tool_call>", pos)
            if idx == -1:
                break
            end = idx + len("</tool_call>")
            closer_ends.append(end)
            pos = end
        with patch(
                "tensorrt_llm.serve.parsers.tool.base_tool_parser.logger.error"
        ) as mock_error:
            for chunk_size in (1, 1024):
                content, calls = self._run_stream(text, chunk_size,
                                                  sample_tools)
                assert content == expected_content
                assert calls == expected_calls
            for split_at in closer_ends:
                if split_at < len(text):
                    content, calls = _streamed_output(
                        Qwen3ToolParser(),
                        [text[:split_at], text[split_at:]],
                        sample_tools,
                    )
                    assert content == expected_content
                    assert calls == expected_calls
            mock_error.assert_not_called()

    def test_streaming_conflicting_duplicate_name_withholds_arguments(
            self, sample_tools, parser):
        """When a decoded name differs from the sent name, withhold arguments from that step and allow later calls."""
        chunks = [
            '<tool_call>\n{"name": "get_weather", ',
            '"name": "search_web", "arguments": {"query": "line one\nline two"}}\n</tool_call>\n',
            '<tool_call>\n{"name": "get_weather", "arguments": {"location": "Oslo"}}\n</tool_call>',
        ]
        stream_parser = Qwen3ToolParser()
        steps = [
            stream_parser.parse_streaming_increment(chunk, sample_tools)
            for chunk in chunks
        ]
        steps.append(stream_parser.finish(sample_tools))
        second_finish = stream_parser.finish(sample_tools)
        assert second_finish.normal_text == ""
        assert second_finish.calls == []

        names_by_idx: dict[int, str] = {}
        params_by_idx: dict[int, str] = {}
        for step in steps:
            for call in step.calls:
                if call.name:
                    names_by_idx[call.tool_index] = call.name
                if call.parameters:
                    params_by_idx[call.tool_index] = (
                        params_by_idx.get(call.tool_index, "") +
                        call.parameters)

        assert names_by_idx == {0: "get_weather", 1: "get_weather"}
        assert params_by_idx.get(0, "") == ""
        assert json.loads(params_by_idx[1]) == {"location": "Oslo"}

        mid_parser = Qwen3ToolParser()
        mid_step1 = mid_parser.parse_streaming_increment(
            '<tool_call>\n{"name": "get_weather", "arguments": {"query": "hello"',
            sample_tools,
        )
        assert [(c.tool_index, c.name, c.parameters)
                for c in mid_step1.calls] == [(0, "get_weather", "")]
        mid_step2 = mid_parser.parse_streaming_increment(
            ', "unit": "celsius"}, "name": "search_web", "arguments": {"query": "hello", "unit": "cels',
            sample_tools,
        )
        assert mid_step2.calls == []
        mid_step3 = mid_parser.parse_streaming_increment(
            'ius\nnext"}}\n</tool_call>',
            sample_tools,
        )
        assert mid_step3.calls == []
        assert mid_parser.finish(sample_tools).calls == []

        late_parser = Qwen3ToolParser()
        late_step1 = late_parser.parse_streaming_increment(
            '<tool_call>\n{"name": "get_weather", "arguments": {"query": "hello"',
            sample_tools,
        )
        assert [(c.tool_index, c.name, c.parameters)
                for c in late_step1.calls] == [(0, "get_weather", "")]
        late_step2 = late_parser.parse_streaming_increment(
            ', "extra": "ok"',
            sample_tools,
        )
        assert [c.parameters for c in late_step2.calls
                if c.parameters] == ['{"query": "hello"']
        late_step3 = late_parser.parse_streaming_increment(
            '}, "name": "search_web", "arguments": {"query": "line one\nline two"}}\n</tool_call>',
            sample_tools,
        )
        assert late_step3.calls == []
        assert late_parser.finish(sample_tools).calls == []

        single_frame = (
            '<tool_call>\n{"name": "get_weather", "name": "search_web", '
            '"arguments": {"query": "line one\nline two"}}\n</tool_call>')
        expected_single = [("search_web", {"query": "line one\nline two"})]
        assert _whole_calls(parser, single_frame,
                            sample_tools) == expected_single
        _, single_calls = self._run_stream(single_frame, len(single_frame),
                                           sample_tools)
        assert single_calls == expected_single

        same_name_parser = Qwen3ToolParser()
        _, same_name_calls = _streamed_output(
            same_name_parser,
            [
                '<tool_call>\n{"name": "search_web", ',
                '"name": "search_web", "arguments": {"query": "line one\nline two"}}\n</tool_call>',
            ],
            sample_tools,
        )
        assert same_name_calls == expected_single

    def test_streaming_conflicting_duplicate_arguments_withholds_splice(
            self, sample_tools):
        """Repeated arguments with a mismatched streamed prefix do not splice onto earlier bytes or block later calls."""
        stream_parser = Qwen3ToolParser()
        step1 = stream_parser.parse_streaming_increment(
            '<tool_call>\n{"name": "get_weather", "arguments": {"location": "Oslo"',
            sample_tools,
        )
        assert [(c.tool_index, c.name, c.parameters)
                for c in step1.calls] == [(0, "get_weather", "")]
        step2 = stream_parser.parse_streaming_increment(
            ', "unit": "c"',
            sample_tools,
        )
        assert [(c.tool_index, c.parameters)
                for c in step2.calls] == [(0, '{"location": "Oslo"')]
        step3 = stream_parser.parse_streaming_increment(
            '}, "arguments": {"location": "Mars", "note": "hello',
            sample_tools,
        )
        assert step3.calls == []
        step4 = stream_parser.parse_streaming_increment(
            ' world',
            sample_tools,
        )
        assert step4.calls == []
        step5 = stream_parser.parse_streaming_increment(
            '\nline2"}}\n</tool_call>\n'
            '<tool_call>\n{"name": "search_web", "arguments": {"query": "ok"}}\n</tool_call>',
            sample_tools,
        )
        finish_step = stream_parser.finish(sample_tools)
        second_finish = stream_parser.finish(sample_tools)
        assert second_finish.normal_text == ""
        assert second_finish.calls == []

        names_by_idx: dict[int, str] = {}
        params_by_idx: dict[int, str] = {}
        for step in (step1, step2, step3, step4, step5, finish_step):
            for call in step.calls:
                if call.name:
                    names_by_idx[call.tool_index] = call.name
                if call.parameters:
                    params_by_idx[call.tool_index] = (
                        params_by_idx.get(call.tool_index, "") +
                        call.parameters)

        assert names_by_idx == {0: "get_weather", 1: "search_web"}
        assert params_by_idx[0] == '{"location": "Oslo"'
        with pytest.raises(json.JSONDecodeError):
            json.loads(params_by_idx[0])
        assert json.loads(params_by_idx[1]) == {"query": "ok"}


class TestQwen3CoderRequiredTools:

    @staticmethod
    def _call(name, parameter="", value=""):
        body = f"<parameter={parameter}>{value}</parameter>\n" if parameter else ""
        return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"

    @pytest.fixture
    def compiler(self):
        import xgrammar

        tokenizer = xgrammar.TokenizerInfo([bytes([i])
                                            for i in range(256)] + [b"<EOS>"],
                                           stop_token_ids=[256])
        return xgrammar.GrammarCompiler(tokenizer)

    @pytest.mark.parametrize("thinking", [False, True])
    @pytest.mark.parametrize("required",
                             [["location"], ["location", "unit"], []])
    def test_required_grammar_accepts_parameter_whitespace(
            self, compiler, thinking, required):
        import xgrammar

        tools = [
            ChatCompletionToolsParam(type="function",
                                     function=FunctionDefinition(
                                         name="get_weather",
                                         parameters={
                                             "type": "object",
                                             "properties": {
                                                 "location": {
                                                     "type": "string"
                                                 },
                                                 "unit": {
                                                     "type": "string"
                                                 }
                                             },
                                             "required": required,
                                             "additionalProperties": False
                                         }))
        ]
        fmt = Qwen3CoderToolParser().build_required_structural_tag(
            tools, thinking=thinking)
        compiled = compiler.compile_structural_tag(fmt)
        prefix = "Checking.</think>" if thinking else ""
        for whitespace in ("", "\n", "\n\t ", "\r\n"):
            body = ("<parameter=location>Denver</parameter>" + whitespace +
                    "<parameter=unit>celsius</parameter>" + whitespace)
            text = prefix + whitespace + "<tool_call>\n<function=get_weather>\n" + body + "</function>\n</tool_call>"
            matcher = xgrammar.GrammarMatcher(compiled)
            assert matcher.accept_string(text)
            assert matcher.accept_token(256)
            parsed = Qwen3CoderToolParser().detect_and_parse(
                text[len(prefix):], tools)
            assert json.loads(parsed.calls[0].parameters) == {
                "location": "Denver",
                "unit": "celsius"
            }
        for body, accepted in [("", not required),
                               ("<parameter=location>Denver</parameter>\n",
                                "unit" not in required)]:
            matcher = xgrammar.GrammarMatcher(compiled)
            text = prefix + "\n<tool_call>\n<function=get_weather>\n" + body + "</function>\n</tool_call>"
            assert (matcher.accept_string(text)
                    and matcher.accept_token(256)) is accepted
        matcher = xgrammar.GrammarMatcher(compiled)
        assert matcher.accept_string(prefix + "\n ")
        assert not matcher.accept_token(256)

    @pytest.mark.parametrize("schema", [
        {
            "type": "object",
            "properties": {},
            "additionalProperties": True
        },
        {
            "type": "object",
            "properties": {},
            "additionalProperties": {}
        },
        {
            "type": "object",
            "properties": {},
            "additionalProperties": {
                "type": "string"
            }
        },
        {
            "type": "object",
            "required": "x"
        },
        {
            "type": "object",
            "minProperties": "bad"
        },
        {
            "type": "object",
            "properties": {},
            "required": ["x"]
        },
        {
            "type": "object",
            "properties": {},
            "minProperties": 1
        },
    ])
    def test_required_grammar_rejects_unsupported_schemas(self, schema):
        tools = [
            ChatCompletionToolsParam(type="function",
                                     function=FunctionDefinition(
                                         name="f", parameters=schema))
        ]
        with pytest.raises(ValueError) as exc:
            Qwen3CoderToolParser().build_required_structural_tag(tools,
                                                                 thinking=False)
        assert "EBNF" not in str(exc.value)

    @pytest.mark.parametrize(
        "value",
        ["a</tool_call>b", "a<tool_call>b", "a</think>b", "a</function>b"])
    @pytest.mark.parametrize("chunk_size", [1, 7, 10000])
    def test_grammar_accepted_delimiters_preserve_arguments(
            self, compiler, value, chunk_size):
        import xgrammar

        tools = [
            ChatCompletionToolsParam(type="function",
                                     function=FunctionDefinition(
                                         name="f",
                                         parameters={
                                             "type": "object",
                                             "properties": {
                                                 "x": {
                                                     "type": "string"
                                                 }
                                             },
                                             "required": ["x"]
                                         }))
        ]
        text = self._call("f", "x", value) + "\n" + self._call(
            "f", "x", "second")
        parser = Qwen3CoderToolParser()
        matcher = xgrammar.GrammarMatcher(
            compiler.compile_structural_tag(
                parser.build_required_structural_tag(tools, thinking=False)))
        assert matcher.accept_string(text) and matcher.accept_token(256)
        whole = parser.detect_and_parse(text, tools)
        assert [json.loads(call.parameters) for call in whole.calls] == [{
            "x":
            value
        }, {
            "x":
            "second"
        }]
        results = [
            parser.parse_streaming_increment(text[i:i + chunk_size], tools)
            for i in range(0, len(text), chunk_size)
        ] + [parser.finish(tools)]
        arguments = {}
        for result in results:
            for call in result.calls:
                arguments[call.tool_index] = arguments.get(call.tool_index,
                                                           "") + call.parameters
        assert [json.loads(arguments[i]) for i in range(2)] == [{
            "x": value
        }, {
            "x": "second"
        }]
        assert "".join(result.normal_text for result in results) == "\n"

    def test_incomplete_function_header_is_not_a_call(self, sample_tools):
        text = "<tool_call><function=f</function></tool_call>"
        parser = Qwen3CoderToolParser()
        assert parser.detect_and_parse(text, sample_tools).calls == []
        assert parser.parse_streaming_increment(text, sample_tools).calls == []
        assert parser.finish(sample_tools).calls == []

    @pytest.mark.timeout(3)
    @pytest.mark.parametrize("name", ["", " ", "\t"])
    @pytest.mark.parametrize("chunk_size", [1, 7, 10000])
    @pytest.mark.parametrize("body", [
        "",
        "<parameter=location>a</tool_call><tool_call>b</parameter>",
    ])
    def test_empty_function_name_recovers(
            self, sample_tools: list[ChatCompletionToolsParam], name: str,
            chunk_size: int, body: str) -> None:
        text = (f"<tool_call><function={name}>{body}</function></tool_call>" +
                self._call("get_weather", "location", "Denver"))
        parser = Qwen3CoderToolParser()
        results = [
            parser.parse_streaming_increment(text[i:i + chunk_size],
                                             sample_tools)
            for i in range(0, len(text), chunk_size)
        ] + [parser.finish(sample_tools)]
        calls = [call for result in results for call in result.calls]
        assert "".join(result.normal_text for result in results) == ""
        assert [call.name for call in calls if call.name] == ["get_weather"]
        assert {call.tool_index for call in calls} == {0}
        assert json.loads("".join(call.parameters for call in calls)) == {
            "location": "Denver"
        }

    @pytest.mark.parametrize("chunk_size", [1, 7, 10000])
    def test_empty_function_name_preserves_surrounding_output(
            self, sample_tools: list[ChatCompletionToolsParam],
            chunk_size: int) -> None:
        text = ("before" + self._call("get_weather", "location", "Taipei") +
                "between<tool_call><function= ></function></tool_call>" +
                self._call("get_weather", "location", "Denver") + "after")
        parser = Qwen3CoderToolParser()
        results = [
            parser.parse_streaming_increment(text[i:i + chunk_size],
                                             sample_tools)
            for i in range(0, len(text), chunk_size)
        ] + [parser.finish(sample_tools)]
        calls = [call for result in results for call in result.calls]
        assert "".join(result.normal_text
                       for result in results) == "beforebetweenafter"
        assert [(call.tool_index, call.name) for call in calls
                if call.name] == [(0, "get_weather"), (1, "get_weather")]
        for index, location in enumerate(["Taipei", "Denver"]):
            assert json.loads("".join(call.parameters for call in calls
                                      if call.tool_index == index)) == {
                                          "location": location
                                      }

    @pytest.mark.parametrize("body", [
        "",
        "<parameter=location>a</tool_call>b",
        "<parameter=location>Denver</parameter></function></tool_",
    ])
    def test_unterminated_empty_function_name_does_not_leak(
            self, sample_tools: list[ChatCompletionToolsParam],
            body: str) -> None:
        parser = Qwen3CoderToolParser()
        result = parser.parse_streaming_increment(
            "<tool_call><function= >" + body, sample_tools)
        assert result.normal_text == ""
        assert result.calls == []
        tail = parser.finish(sample_tools)
        assert tail.normal_text == ""
        assert tail.calls == []

    @pytest.mark.parametrize("thinking", [False, True])
    def test_required_grammar_rejects_empty_and_unknown_calls(
            self, sample_tools, compiler, thinking):
        import xgrammar

        fmt = Qwen3CoderToolParser().build_required_structural_tag(
            sample_tools, thinking=thinking)
        compiled = compiler.compile_structural_tag(fmt)
        prefix = "Check the available tools.</think>" if thinking else ""
        weather = self._call("get_weather", "location", "Denver")
        search = self._call("search_web", "query", "weather")
        for text, expected in [
            ("", False),
            (prefix, False),
            (prefix + "Hello.", False),
            (prefix + weather, True),
            (prefix + weather + "\n", True),
            (prefix + weather + "\n\n", True),
            (prefix + search, True),
            (prefix + weather + "\n" + search, True),
            (prefix + weather + "\n\n" + search, True),
            (prefix + self._call("unknown", "location", "Denver"), False),
            (prefix + weather + "\n" +
             self._call("unknown", "location", "Denver"), False),
            (prefix + self._call("get_weather"), False),
            (prefix + weather[:-12], False),
        ]:
            matcher = xgrammar.GrammarMatcher(compiled)
            accepted = matcher.accept_string(text) and matcher.accept_token(256)
            assert accepted == expected, text
        if thinking:
            matcher = xgrammar.GrammarMatcher(compiled)
            assert not matcher.accept_string("Consider <tool_call>")

    @pytest.mark.parametrize("parameters", [
        None, {}, {
            "type": "object"
        }, {
            "type": "object",
            "properties": {},
            "additionalProperties": False
        }
    ])
    def test_required_grammar_supports_parameterless_tools(
            self, compiler, parameters):
        import xgrammar

        tools = [
            ChatCompletionToolsParam(type="function",
                                     function=FunctionDefinition(
                                         name="ping", parameters=parameters))
        ]
        fmt = Qwen3CoderToolParser().build_required_structural_tag(
            tools, thinking=False)
        matcher = xgrammar.GrammarMatcher(compiler.compile_structural_tag(fmt))
        assert matcher.accept_string(self._call("ping"))
        assert matcher.accept_token(256)
        assert tools[0].function.parameters == parameters

    @pytest.mark.parametrize("parameters,value", [
        ({
            "type": "object",
            "properties": {
                "x": {
                    "type": "array",
                    "items": {
                        "type": "integer"
                    }
                }
            },
            "required": ["x"]
        }, "[1,2]"),
        ({
            "type": "object",
            "properties": {
                "x": {
                    "type": "object",
                    "properties": {
                        "ok": {
                            "type": "boolean"
                        }
                    }
                }
            },
            "required": ["x"]
        }, '{"ok":true}'),
        ({
            "type": "object",
            "properties": {
                "x": {
                    "anyOf": [{
                        "type": "string"
                    }, {
                        "type": "null"
                    }]
                }
            },
            "required": ["x"]
        }, "null"),
    ])
    def test_required_grammar_supports_nested_and_nullable_arguments(
            self, compiler, parameters, value):
        import xgrammar

        tools = [
            ChatCompletionToolsParam(type="function",
                                     function=FunctionDefinition(
                                         name="f", parameters=parameters))
        ]
        fmt = Qwen3CoderToolParser().build_required_structural_tag(
            tools, thinking=False)
        matcher = xgrammar.GrammarMatcher(compiler.compile_structural_tag(fmt))
        text = self._call("f", "x", value)
        assert matcher.accept_string(text)
        assert matcher.accept_token(256)
        assert json.loads(Qwen3CoderToolParser().detect_and_parse(
            text, tools).calls[0].parameters) == {
                "x": json.loads(value)
            }

    @pytest.mark.parametrize("thinking", [False, True])
    @pytest.mark.parametrize("chunk_size", [1, 7, 10000])
    def test_required_stream_matches_complete_response(self, sample_tools,
                                                       thinking, chunk_size):
        from tensorrt_llm.serve.postprocess_handlers import \
            chat_response_post_processor

        tools = sample_tools + [
            ChatCompletionToolsParam(type="function",
                                     function=FunctionDefinition(name="ping"))
        ]
        text = ("Checking.</think>" if thinking else "") + "\n".join([
            self._call("get_weather", "location", "}"),
            self._call("search_web", "query", "weather"),
            self._call("ping")
        ])

        def make_args():
            args = TestForcedToolChoicePostprocessing._make_args(
                tools, tool_parser="qwen3_coder")
            args.tool_choice = "required"
            args.tool_parser_grammar_constrained = True
            args.reasoning_parser = "nemotron-v3"
            args.chat_template_kwargs = {"enable_thinking": thinking}
            return args

        whole = chat_response_post_processor(
            TestForcedToolChoicePostprocessing._fake_response(text),
            make_args())
        chunks = [
            text[i:i + chunk_size] for i in range(0, len(text), chunk_size)
        ]
        streamed = TestForcedToolChoicePostprocessing._stream_deltas(
            make_args(), chunks)
        calls = {}
        reasoning = ""
        for payload in streamed:
            for choice in payload["choices"]:
                delta = choice["delta"]
                reasoning += delta.get("reasoning_content") or ""
                for call in delta.get("tool_calls") or []:
                    item = calls.setdefault(call["index"], {
                        "name": "",
                        "arguments": "",
                        "ids": []
                    })
                    item["name"] += call["function"].get("name") or ""
                    item["arguments"] += call["function"].get("arguments") or ""
                    if call.get("id"):
                        item["ids"].append(call["id"])
        expected = whole.choices[0]
        assert len(calls) == len(expected.message.tool_calls) == 3
        for index, call in enumerate(expected.message.tool_calls):
            assert calls[index]["name"] == call.function.name
            assert json.loads(calls[index]["arguments"]) == json.loads(
                call.function.arguments)
            assert len(calls[index]["ids"]) == 1
        assert reasoning == (expected.message.reasoning_content or "")
        assert streamed[-1]["choices"][0][
            "finish_reason"] == expected.finish_reason == "tool_calls"

    def test_required_truncation_preserves_finish_reason(self, sample_tools):
        from tensorrt_llm.serve.postprocess_handlers import \
            chat_response_post_processor

        text = self._call("get_weather", "location", "Denver")[:-12]
        args = TestForcedToolChoicePostprocessing._make_args(
            sample_tools, tool_parser="qwen3_coder")
        args.tool_choice = "required"
        whole = chat_response_post_processor(
            TestForcedToolChoicePostprocessing._fake_response(text, "length"),
            args)
        assert whole.choices[0].finish_reason == "length"
        assert not whole.choices[0].message.tool_calls
        streamed = TestForcedToolChoicePostprocessing._stream_deltas(
            args, [text], "length")
        assert streamed[-1]["choices"][0]["finish_reason"] == "length"


class TestQwen3CoderParameterRecovery:
    FIRST = "<tool_call><function=f><parameter=x>abc</function></tool_call>"
    SECOND = "<tool_call><function=g><parameter=y>1</parameter></function></tool_call>"

    @pytest.fixture
    def tools(self):
        return [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name=name,
                    parameters={
                        "type": "object",
                        "properties": {
                            parameter: {
                                "type": "string"
                            }
                        },
                    },
                ),
            ) for name, parameter in [("f", "x"), ("g", "y")]
        ]

    @pytest.mark.parametrize("chunk_size", [1, 7, 10000])
    @pytest.mark.parametrize("suffix,expected", [
        ("", [("f", {
            "x": "abc"
        })]),
        (SECOND, [("f", {
            "x": "abc"
        }), ("g", {
            "y": "1"
        })]),
        ("<tool_call><function=g></function></tool_call>", [("f", {
            "x": "abc"
        }), ("g", {})]),
    ])
    def test_missing_parameter_closer_recovers_calls(self, tools, chunk_size,
                                                     suffix, expected):
        text = self.FIRST + suffix
        parser = Qwen3CoderToolParser()
        whole = parser.detect_and_parse(text, tools)
        assert whole.normal_text == ""
        assert [(call.name, json.loads(call.parameters))
                for call in whole.calls] == expected

        results = [
            parser.parse_streaming_increment(text[i:i + chunk_size], tools)
            for i in range(0, len(text), chunk_size)
        ] + [parser.finish(tools)]
        calls = {}
        for result in results:
            for call in result.calls:
                item = calls.setdefault(call.tool_index, {
                    "name": "",
                    "arguments": ""
                })
                item["name"] += call.name or ""
                item["arguments"] += call.parameters
        assert [(item["name"], json.loads(item["arguments"]))
                for item in calls.values()] == expected
        assert "".join(result.normal_text for result in results) == ""
        assert parser.finish(tools).calls == []

    @pytest.mark.parametrize("constrained", [False, True])
    @pytest.mark.parametrize("chunk_size", [1, 7, 10000])
    def test_chat_recovery_policy_preserves_required_arguments(
            self, tools, constrained, chunk_size):
        import xgrammar

        from tensorrt_llm.serve.postprocess_handlers import \
            chat_response_post_processor

        value = "abc</function>\n</tool_call>\n<tool_call>\n<function=g>\n<parameter=y>1"
        text = "<tool_call>\n<function=f>\n<parameter=x>" + value + "</parameter>\n</function>\n</tool_call>"
        compiler = xgrammar.GrammarCompiler(
            xgrammar.TokenizerInfo([bytes([i])
                                    for i in range(256)] + [b"<EOS>"],
                                   stop_token_ids=[256]))
        matcher = xgrammar.GrammarMatcher(
            compiler.compile_structural_tag(
                Qwen3CoderToolParser().build_required_structural_tag(
                    tools, thinking=False)))
        assert matcher.accept_string(text) and matcher.accept_token(256)

        def make_args():
            args = TestForcedToolChoicePostprocessing._make_args(
                tools, tool_parser="qwen3_coder")
            args.tool_choice = "required" if constrained else "auto"
            args.tool_parser_grammar_constrained = constrained
            return args

        expected = [("f", {
            "x": value
        })] if constrained else [("f", {
            "x": "abc"
        }), ("g", {
            "y": "1"
        })]
        whole = chat_response_post_processor(
            TestForcedToolChoicePostprocessing._fake_response(text),
            make_args())
        assert [(call.function.name, json.loads(call.function.arguments))
                for call in whole.choices[0].message.tool_calls] == expected
        payloads = TestForcedToolChoicePostprocessing._stream_deltas(
            make_args(),
            [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)])
        calls = {}
        for payload in payloads:
            for choice in payload["choices"]:
                for call in choice["delta"].get("tool_calls") or []:
                    item = calls.setdefault(call["index"], {
                        "name": "",
                        "arguments": ""
                    })
                    item["name"] += call["function"].get("name") or ""
                    item["arguments"] += call["function"].get("arguments") or ""
        assert [(item["name"], json.loads(item["arguments"]))
                for item in calls.values()] == expected


class TestQwen3CoderToolParser(BaseToolParserTestClass):
    """Test suite for Qwen3CoderToolParser class."""

    def make_parser(self):
        return Qwen3CoderToolParser()

    def make_tool_parser_test_cases(self):
        return ToolParserTestCases(
            has_tool_call_true=("Some text <tool_call>\n"
                                "<function=get_weather>\n"
                                "<parameter=location>NYC</parameter>\n"
                                "</function>\n"
                                "</tool_call>"),
            detect_and_parse_single_tool=(
                # Input text.
                ("Normal text\n"
                 "<tool_call>\n"
                 "<function=get_weather>\n"
                 "<parameter=location>NYC</parameter>\n"
                 "</function>\n"
                 "</tool_call>"),
                # Expected `normal_text`.
                "Normal text\n",
                # Expected `name`.
                "get_weather",
                # Expected `parameters`.
                {
                    "location": "NYC"
                },
            ),
            detect_and_parse_multiple_tools=(
                # Input text.
                ("<tool_call>\n"
                 "<function=get_weather>\n"
                 "<parameter=location>LA</parameter>\n"
                 "</function>\n"
                 "</tool_call>\n"
                 "<tool_call>\n"
                 "<function=search_web>\n"
                 "<parameter=query>AI</parameter>\n"
                 "</function>\n"
                 "</tool_call>"),
                # Expected names.
                ("get_weather", "search_web"),
            ),
            detect_and_parse_malformed_tool=(
                # Typo.
                # NOTE: the regexes + logic in `Qwen3CoderToolParser` seems deliberately forgiving.
                # For example, forgetting the closing `</function>` is fine, as is the closing
                # `</parameter>`. However, the values returned in the function call information
                # might be dubious as a result.
                "<too_call>\n"
                "<function=get_weather>\n"
                "<parameter=location>San Francisco, CA</parameter>\n"
                "</function>\n"
                "</tool_call>"),
            detect_and_parse_with_parameters_key=(
                # Input text (Qwen3Coder uses "parameter", not "parameters").
                ("<tool_call>\n"
                 "<function=search_web>\n"
                 "<parameter=query>test</parameter>\n"
                 "</function>\n"
                 "</tool_call>"),
                # Expected `name`.
                "search_web",
                # Expected `parameters`.
                {
                    "query": "test"
                },
            ),
            parse_streaming_increment_partial_bot_token="<tool_call>",
            undefined_tool=("<tool_call>\n"
                            "<function=undefined_func>\n"
                            "<parameter=arg>value</parameter>\n"
                            "</function>\n"
                            "</tool_call>"),
        )

    def test_parse_streaming_increment_complete_tool_call(
            self, sample_tools, parser):
        """Test streaming parser with complete tool call in chunks."""

        # Send tool call start token
        result = parser.parse_streaming_increment("<tool_call>\n", sample_tools)
        assert len(result.calls) == 0

        # Send function declaration
        result = parser.parse_streaming_increment("<function=get_weather>\n",
                                                  sample_tools)

        # Should send tool name with empty parameters
        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert result.calls[0].parameters == ""

        # Send parameter block
        result = parser.parse_streaming_increment(
            '<parameter=location>SF</parameter>\n</function>\n</tool_call>',
            sample_tools)

        # Should stream parameters
        assert len(result.calls) >= 1
        # Check that parameters were sent (could be in multiple chunks)
        all_params = "".join(call.parameters for call in result.calls
                             if call.parameters)
        assert "location" in all_params
        assert "SF" in all_params

    def test_parse_streaming_increment_end_token_handling(
            self, sample_tools, parser):
        """Test streaming parser handles end token correctly."""

        # Send complete tool call
        parser.parse_streaming_increment(
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=location>NYC</parameter>\n"
            "</function>\n"
            "</tool_call>", sample_tools)

        # Check buffer state - should be cleared after complete tool call
        assert parser._buf == ""
        assert parser._in_tool_call is False

    def test_parse_streaming_increment_multiple_tools_streaming(
            self, sample_tools, parser):
        """Test streaming parser handles multiple tool calls."""

        # First tool.
        parser.parse_streaming_increment("<tool_call>\n", sample_tools)
        parser.parse_streaming_increment("<function=get_weather>\n",
                                         sample_tools)
        parser.parse_streaming_increment(
            "<parameter=location>NYC</parameter>\n</function>\n</tool_call>\n",
            sample_tools)

        # Second tool.
        parser.parse_streaming_increment("<tool_call>\n", sample_tools)
        result = parser.parse_streaming_increment("<function=search_web>\n",
                                                  sample_tools)

        # Should have started second tool.
        assert result.calls[0].name == "search_web"
        assert result.calls[0].parameters == ""
        assert result.calls[0].tool_index == 1

    def test_parse_streaming_increment_multiple_parameters(
            self, sample_tools, parser):
        """Test parser handles multiple parameters in a single function call."""

        tool_def = ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="multi_param_func",
                description="Function with multiple parameters",
                parameters={
                    "type":
                    "object",
                    "properties": {
                        "param1": {
                            "type": "string"
                        },
                        "param2": {
                            "type": "float"
                        },
                        "param3": {
                            "type": "integer"
                        },
                        "param4": {
                            "type": "boolean"
                        },
                        "param5": {
                            "type": "object"
                        },
                        "param6": {
                            "type": "array"
                        },
                        "param7": {
                            "type": "null"
                        },
                        "param8": {
                            "type": "other_type"
                        }
                    },
                    "required": [
                        "param1", "param2", "param3", "param4", "param5",
                        "param6", "param7", "param8"
                    ]
                }))

        text = ("<tool_call>\n"
                "<function=multi_param_func>\n"
                "<parameter=param1>42</parameter>\n"
                "<parameter=param2>41.9</parameter>\n"
                "<parameter=param3>42</parameter>\n"
                "<parameter=param4>true</parameter>\n"
                "<parameter=param5>{\"key\": \"value\"}</parameter>\n"
                "<parameter=param6>[1, 2, 3]</parameter>\n"
                "<parameter=param7>null</parameter>\n"
                "<parameter=param8>{'arg1': 3, 'arg2': [1, 2]}</parameter>\n"
                "</function>\n"
                "</tool_call>")

        result = parser.detect_and_parse(text, [tool_def])

        assert len(result.calls) == 1
        assert result.calls[0].name == "multi_param_func"
        assert json.loads(result.calls[0].parameters) == {
            "param1": "42",
            "param2": 41.9,
            "param3": 42,
            "param4": True,
            "param5": {
                "key": "value"
            },
            "param6": [1, 2, 3],
            "param7": None,
            # An unknown type is decoded as JSON only; a Python literal is
            # not JSON, so the text is kept.
            "param8": "{'arg1': 3, 'arg2': [1, 2]}",
        }

    def test_parse_anyof_parameter_type_conversion(self, parser):
        """Test that parameters using anyOf schemas are correctly type-converted."""
        tool_def = ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="create_record",
                description="Create a record with various optional fields",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string"
                        },
                        "count": {
                            "anyOf": [{
                                "type": "integer"
                            }, {
                                "type": "null"
                            }],
                        },
                        "score": {
                            "anyOf": [{
                                "type": "number"
                            }, {
                                "type": "null"
                            }],
                        },
                        "active": {
                            "anyOf": [{
                                "type": "boolean"
                            }, {
                                "type": "null"
                            }],
                        },
                        "metadata": {
                            "anyOf": [{
                                "type": "object"
                            }, {
                                "type": "null"
                            }],
                        },
                        "tags": {
                            "anyOf": [{
                                "type": "array"
                            }, {
                                "type": "null"
                            }],
                        },
                        "label": {
                            "anyOf": [{
                                "type": "string"
                            }, {
                                "type": "null"
                            }],
                        },
                    },
                    "required": ["name"],
                },
            ),
        )

        text = ("<tool_call>\n"
                "<function=create_record>\n"
                "<parameter=name>test</parameter>\n"
                "<parameter=count>42</parameter>\n"
                "<parameter=score>3.14</parameter>\n"
                "<parameter=active>true</parameter>\n"
                '<parameter=metadata>{"key": "value"}</parameter>\n'
                "<parameter=tags>[1, 2, 3]</parameter>\n"
                "<parameter=label>hello</parameter>\n"
                "</function>\n"
                "</tool_call>")

        result = parser.detect_and_parse(text, [tool_def])

        assert len(result.calls) == 1
        params = json.loads(result.calls[0].parameters)
        assert params["name"] == "test"
        assert params["count"] == 42
        assert isinstance(params["count"], int)
        assert params["score"] == 3.14
        assert isinstance(params["score"], float)
        assert params["active"] is True
        assert params["metadata"] == {"key": "value"}
        assert params["tags"] == [1, 2, 3]
        assert params["label"] == "hello"

    def test_parse_anyof_null_value(self, parser):
        """Test that null values are handled correctly for anyOf parameters."""
        tool_def = ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="set_value",
                description="Set a value",
                parameters={
                    "type": "object",
                    "properties": {
                        "value": {
                            "anyOf": [{
                                "type": "integer"
                            }, {
                                "type": "null"
                            }],
                        },
                    },
                },
            ),
        )

        text = ("<tool_call>\n"
                "<function=set_value>\n"
                "<parameter=value>null</parameter>\n"
                "</function>\n"
                "</tool_call>")

        result = parser.detect_and_parse(text, [tool_def])

        assert len(result.calls) == 1
        params = json.loads(result.calls[0].parameters)
        assert params["value"] is None

    def test_qwen3_coder_format_compliance(
        self,
        parser,
    ):
        """Test that Qwen3CoderToolParser follows the documented format structure."""

        # Test the exact format from the docstring
        text = ("<tool_call>\n"
                "<function=execute_bash>\n"
                "<parameter=command>\n"
                "pwd && ls\n"
                "</parameter>\n"
                "</function>\n"
                "</tool_call>")

        tool_def = ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="execute_bash",
                description="Execute a bash command.",
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "The command to execute.",
                        },
                        "unit": {
                            "type": "string",
                        }
                    },
                    "required": ["command"],
                },
            ))

        result = parser.detect_and_parse(text, [tool_def])

        assert len(result.calls) == 1
        assert result.calls[0].name == "execute_bash"
        assert json.loads(result.calls[0].parameters) == {
            "command": "pwd && ls"
        }

    @pytest.mark.parametrize(
        "schema,raw,expected",
        [
            # Booleans accept 1/0 and surrounding whitespace; any other text
            # is kept as written instead of turning into false.
            ({
                "type": "boolean"
            }, "1", True),
            ({
                "type": "boolean"
            }, " False ", False),
            ({
                "type": "boolean"
            }, "yes", "yes"),
            # Every type a schema allows is tried, null first.
            ({
                "type": ["integer", "null"]
            }, "null", None),
            ({
                "type": ["integer", "null"]
            }, "7", 7),
            ({
                "anyOf": [{
                    "type": "integer"
                }, {
                    "type": "string"
                }]
            }, "12", 12),
            ({
                "type": ["number", "string"]
            }, "abc", "abc"),
            ({
                "enum": [1, 2, 3]
            }, "2", 2),
            # A string parameter keeps null and numerals as text.
            ({
                "type": "string"
            }, "null", "null"),
            ({
                "type": "string"
            }, "42", "42"),
            # A non-finite number is not valid JSON, so the text is kept.
            ({
                "type": "number"
            }, "inf", "inf"),
            ({
                "type": "number"
            }, "5.0", 5),
            # Objects are decoded as JSON only, not as Python literals.
            ({
                "type": "object"
            }, "{'a': 1}", "{'a': 1}"),
        ],
    )
    def test_parameter_value_typing(self, parser, schema, raw, expected):
        """Values are typed by their schema the way vLLM's Qwen3 parser types them."""
        tool = ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="f",
                parameters={
                    "type": "object",
                    "properties": {
                        "p": schema
                    }
                },
            ),
        )
        text = ("<tool_call>\n<function=f>\n"
                f"<parameter=p>\n{raw}\n</parameter>\n"
                "</function>\n</tool_call>")

        result = parser.detect_and_parse(text, [tool])

        value = json.loads(result.calls[0].parameters)["p"]
        assert value == expected
        assert type(value) is type(expected)

    def test_string_values_are_kept_verbatim(self, parser):
        """Only the newline the template puts on each side of a value is removed.

        Indentation, trailing spaces and literal HTML entities belong to the
        value, as they do in the code a coding model writes.
        """
        tool = ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="write",
                parameters={
                    "type": "object",
                    "properties": {
                        "content": {
                            "type": "string"
                        }
                    },
                },
            ),
        )
        content = "    if a &lt; b:\n        return a  "
        text = ("<tool_call>\n<function=write>\n"
                f"<parameter=content>\n{content}\n</parameter>\n"
                "</function>\n</tool_call>")

        result = parser.detect_and_parse(text, [tool])

        assert json.loads(result.calls[0].parameters) == {"content": content}

    def test_values_stay_strings_without_a_schema(self, parser):
        """Without a schema to type them by, values are kept as written."""
        text = ("<tool_call>\n<function=search>\n"
                "<parameter=limit>10</parameter>\n"
                "<parameter=label>null</parameter>\n"
                "</function>\n</tool_call>")

        result = parser.detect_and_parse(text, [])

        assert json.loads(result.calls[0].parameters) == {
            "limit": "10",
            "label": "null",
        }

    def test_streaming_matches_detect_and_parse(self, parser):
        """Streamed arguments equal the whole-text parse, key order included.

        The second delta completes several parameters at once, and they must be
        streamed in the order the model wrote them.
        """
        tool = ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="f",
                parameters={
                    "type": "object",
                    "properties": {
                        "first": {
                            "type": "string"
                        },
                        "count": {
                            "type": "integer"
                        },
                        "ratio": {
                            "type": "number"
                        },
                        "flag": {
                            "type": "boolean"
                        },
                        "label": {
                            "type": ["string", "null"]
                        },
                        "items": {
                            "type": "array"
                        },
                    },
                },
            ),
        )
        body = ("<parameter=first>\nx\n</parameter>\n"
                "<parameter=count>\n3\n</parameter>\n"
                "<parameter=ratio>\n0.5\n</parameter>\n"
                "<parameter=flag>\n1\n</parameter>\n"
                "<parameter=label>\nnull\n</parameter>\n"
                "<parameter=items>\n[1, 2]\n</parameter>\n")
        split = body.index("<parameter=count>")
        deltas = [
            "<tool_call>",
            "\n<function=f>\n" + body[:split],
            body[split:] + "</function>\n",
            "</tool_call>",
        ]

        streamed = ""
        for delta in deltas:
            for call in parser.parse_streaming_increment(delta, [tool]).calls:
                streamed += call.parameters or ""
        whole = Qwen3CoderToolParser().detect_and_parse("".join(deltas), [tool])

        assert streamed == whole.calls[0].parameters
        assert json.loads(streamed) == {
            "first": "x",
            "count": 3,
            "ratio": 0.5,
            "flag": True,
            "label": None,
            "items": [1, 2],
        }

    def test_missing_parameter_end_tag_ends_at_next_parameter(self, parser):
        """A parameter left without its closing tag ends where the next begins.

        Otherwise the next parameter would be swallowed into its value.
        """
        tool = ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="f",
                parameters={
                    "type": "object",
                    "properties": {
                        "a": {
                            "type": "integer"
                        },
                        "b": {
                            "type": "string"
                        },
                    },
                },
            ),
        )
        body = ("\n<function=f>\n"
                "<parameter=a>\n1\n"
                "<parameter=b>\nx\n</parameter>\n"
                "</function>\n")

        whole = parser.detect_and_parse("<tool_call>" + body + "</tool_call>",
                                        [tool])
        streamed = ""
        streaming_parser = Qwen3CoderToolParser()
        for delta in ("<tool_call>", body, "</tool_call>"):
            for call in streaming_parser.parse_streaming_increment(
                    delta, [tool]).calls:
                streamed += call.parameters or ""

        assert json.loads(whole.calls[0].parameters) == {"a": 1, "b": "x"}
        assert streamed == whole.calls[0].parameters

    @pytest.mark.parametrize(
        "schema,raw,expected",
        [
            # One newline on each side is the template's; the rest is the value.
            ({
                "type": "string"
            }, "\n\nhello\n\n", "\nhello\n"),
            (None, "\n\nhello\n\n", "\nhello\n"),
            # A carriage return is part of the value; only the newline is
            # trimmed.
            ({
                "type": "string"
            }, "\r\nhello\r\n", "\r\nhello\r"),
            ({
                "type": "string"
            }, "\n\r\nhello\r\n\n", "\r\nhello\r\n"),
            # Escape sequences written as text are not decoded.
            ({
                "type": "string"
            }, "\\r\\nhello\\r\\n", "\\r\\nhello\\r\\n"),
            ({
                "type": "boolean"
            }, "\\r\\nhello\\r\\n", "\\r\\nhello\\r\\n"),
            # true is text unless the schema allows a boolean.
            ({
                "type": "string"
            }, "true", "true"),
            (None, "true", "true"),
            ({
                "type": ["string", "boolean"]
            }, "true", True),
            ({
                "type": "boolean"
            }, "\ntrue\n", True),
            # Spaces and HTML entities in a string are part of the value.
            ({
                "type": "string"
            }, "  keep &amp;  ", "  keep &amp;  "),
            # null is text unless the schema allows null.
            ({
                "type": "string"
            }, "null", "null"),
            ({
                "type": "string"
            }, "NULL", "NULL"),
            (None, "null", "null"),
            ({
                "type": ["string", "null"]
            }, "null", None),
            # A boolean is read through surrounding spaces and accepts 1/0;
            # other text is kept.
            ({
                "type": "boolean"
            }, " true ", True),
            ({
                "type": "boolean"
            }, "1", True),
            ({
                "type": "boolean"
            }, "maybe", "maybe"),
            # An integer that does not parse falls back to JSON, which reads a
            # padded null as null.
            ({
                "type": "integer"
            }, " null ", None),
            # When string is allowed, digits stay text.
            ({
                "type": ["string", "null"]
            }, "123", "123"),
            ({
                "anyOf": [{
                    "type": "string"
                }, {
                    "type": "null"
                }]
            }, "123", "123"),
            # An object is decoded as JSON only, not as a Python literal.
            ({
                "type": "object"
            }, "{'x': 1}", "{'x': 1}"),
        ],
    )
    def test_raw_values_are_typed_as_written(self, parser, schema, raw,
                                             expected):
        """The text between the parameter tags is the value, as in vLLM.

        The value is placed between the tags exactly as given, with no newline
        added by the test, and must come out the same whole and streamed.
        """
        properties = {} if schema is None else {"p": schema}
        tool = ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="f",
                parameters={
                    "type": "object",
                    "properties": properties
                },
            ),
        )
        body = f"\n<function=f>\n<parameter=p>{raw}</parameter>\n</function>\n"

        whole = parser.detect_and_parse("<tool_call>" + body + "</tool_call>",
                                        [tool])
        streamed = ""
        streaming_parser = Qwen3CoderToolParser()
        deltas = ["<tool_call>"]
        deltas += [body[i:i + 3] for i in range(0, len(body), 3)]
        deltas.append("</tool_call>")
        for delta in deltas:
            for call in streaming_parser.parse_streaming_increment(
                    delta, [tool]).calls:
                streamed += call.parameters or ""

        value = json.loads(whole.calls[0].parameters)["p"]
        assert value == expected
        assert type(value) is type(expected)
        assert streamed == whole.calls[0].parameters

    @pytest.mark.parametrize("function_end", ["</function>\n", ""])
    def test_unterminated_last_parameter_ends_with_function(
            self, parser, function_end):
        """A last parameter with no closing tag runs to the end of the function.

        This holds whole and streamed alike, also when </function> is missing,
        and a warning names the parameter.
        """
        from unittest.mock import patch

        tool = ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="f",
                parameters={
                    "type": "object",
                    "properties": {
                        "a": {
                            "type": "integer"
                        },
                        "b": {
                            "type": "string"
                        },
                    },
                },
            ),
        )
        body = ("\n<function=f>\n<parameter=a>\n1\n</parameter>\n"
                "<parameter=b>\nnever closed\n" + function_end)
        logger_path = "tensorrt_llm.serve.parsers.tool.qwen3_coder_parser.logger"

        with patch(logger_path) as mock_logger:
            whole = parser.detect_and_parse(
                "<tool_call>" + body + "</tool_call>", [tool])
        assert json.loads(whole.calls[0].parameters) == {
            "a": 1,
            "b": "never closed"
        }
        assert mock_logger.warning.call_count == 1
        assert "'b'" in mock_logger.warning.call_args.args[0]

        streamed = ""
        streaming_parser = Qwen3CoderToolParser()
        deltas = ["<tool_call>"]
        deltas += [body[i:i + 3] for i in range(0, len(body), 3)]
        deltas.append("</tool_call>")
        with patch(logger_path) as mock_logger:
            results = [
                streaming_parser.parse_streaming_increment(delta, [tool])
                for delta in deltas
            ]
            # The serving layer finishes every stream; an unclosed last
            # parameter is only known to have ended once the stream does.
            results.append(streaming_parser.finish([tool]))
        for result in results:
            for call in result.calls:
                streamed += call.parameters or ""
        assert streamed == whole.calls[0].parameters
        assert mock_logger.warning.call_count == 1
        assert "'b'" in mock_logger.warning.call_args.args[0]

    def test_value_containing_function_tags_stays_whole(self, parser):
        """Function tags inside a closed value are part of the value."""
        tool = ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="f",
                parameters={
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string"
                        },
                        "n": {
                            "type": "integer"
                        },
                    },
                },
            ),
        )
        code = 'print("</function>", "<function=g>")'
        body = (f"\n<function=f>\n<parameter=code>\n{code}\n</parameter>\n"
                "<parameter=n>\n2\n</parameter>\n</function>\n")

        whole = parser.detect_and_parse("<tool_call>" + body + "</tool_call>",
                                        [tool])
        streamed = ""
        streaming_parser = Qwen3CoderToolParser()
        deltas = ["<tool_call>"]
        deltas += [body[i:i + 3] for i in range(0, len(body), 3)]
        deltas.append("</tool_call>")
        for delta in deltas:
            for call in streaming_parser.parse_streaming_increment(
                    delta, [tool]).calls:
                streamed += call.parameters or ""

        assert [call.name for call in whole.calls] == ["f"]
        assert json.loads(whole.calls[0].parameters) == {"code": code, "n": 2}
        assert streamed == whole.calls[0].parameters

    @pytest.mark.parametrize("streaming", [False, True],
                             ids=["non_streaming", "streaming"])
    def test_parse_preserves_string_and_null_types(self, parser, streaming):
        """None stays text where a string is allowed and is null elsewhere."""
        tool_def = ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="set_values",
                parameters={
                    "type": "object",
                    "properties": {
                        "literal_none": {
                            "anyOf": [{
                                "type": "string"
                            }, {
                                "type": "null"
                            }],
                        },
                        "literal_null": {
                            "type": "string"
                        },
                        "nullable_null": {
                            "anyOf": [{
                                "type": "string"
                            }, {
                                "type": "null"
                            }],
                        },
                        "nullable_integer": {
                            "anyOf": [{
                                "type": "integer"
                            }, {
                                "type": "null"
                            }],
                        },
                    },
                },
            ),
        )
        chunks = [
            "<tool_call>\n",
            "<function=set_values>\n",
            "<parameter=literal_none>None</parameter>\n",
            "<parameter=literal_null>null</parameter>\n",
            "<parameter=nullable_null>null</parameter>\n",
            "<parameter=nullable_integer>None</parameter>\n",
            "</function>\n</tool_call>",
        ]
        if streaming:
            calls = []
            for chunk in chunks:
                calls.extend(
                    parser.parse_streaming_increment(chunk, [tool_def]).calls)
        else:
            calls = parser.detect_and_parse("".join(chunks), [tool_def]).calls

        assert [call.name for call in calls if call.name] == ["set_values"]
        parameters = "".join(call.parameters for call in calls
                             if call.parameters)
        assert json.loads(parameters) == {
            "literal_none": "None",
            "literal_null": "null",
            "nullable_null": None,
            "nullable_integer": None,
        }


# ============================================================================
# DeepSeek Parser Tests
# ============================================================================


class TestDeepSeekV3Parser(BaseToolParserTestClass):
    """Test suite for DeepSeekV3Parser class."""

    def make_parser(self):
        return DeepSeekV3Parser()

    def make_tool_parser_test_cases(self):
        calls_begin = "<｜tool▁calls▁begin｜>"
        calls_end = "<｜tool▁calls▁end｜>"
        call_begin = "<｜tool▁call▁begin｜>"
        call_end = "<｜tool▁call▁end｜>"
        sep = "<｜tool▁sep｜>"

        single_text = (
            f"Lead {calls_begin}{call_begin}function{sep}get_weather\n```json\n"
            f"{json.dumps({'location': 'Tokyo'})}\n```{call_end}{calls_end}")
        single_expected_normal = "Lead"  # the text is stripped
        single_expected_name = "get_weather"
        single_expected_params = {"location": "Tokyo"}

        # Provide one tool to satisfy type hints (tuple[str, tuple[str]])
        multiple_text = (
            f"{calls_begin}{call_begin}function{sep}get_weather\n```json\n"
            f"{json.dumps({'location': 'Paris'})}\n```{call_end}"
            f"{calls_begin}{call_begin}function{sep}search_web\n```json\n"
            f"{json.dumps({'query': 'AI'})}\n```{call_end}{calls_end}")
        multiple_names = ("get_weather", "search_web")

        malformed_text = (
            f"{calls_begin}{call_begin}function{sep}get_weather\n```json\n"
            "{'location': 'Paris'}\n```"
            f"{call_end}{calls_end}")

        with_parameters_key_text = (
            f"{calls_begin}{call_begin}function{sep}search_web\n```json\n"
            f"{json.dumps({'parameters': {'query': 'TensorRT'}})}\n```{call_end}{calls_end}"
        )
        with_parameters_key_name = "search_web"
        with_parameters_key_params = {"parameters": {"query": "TensorRT"}}

        partial_bot_token = "<｜tool▁cal"

        undefined_tool_text = (
            f"{calls_begin}{call_begin}function{sep}unknown\n```json\n"
            f"{json.dumps({'x': 1})}\n```{call_end}{calls_end}")

        return ToolParserTestCases(
            has_tool_call_true=f"Hello {calls_begin}",
            detect_and_parse_single_tool=(
                single_text,
                single_expected_normal,
                single_expected_name,
                single_expected_params,
            ),
            detect_and_parse_multiple_tools=(multiple_text, multiple_names),
            detect_and_parse_malformed_tool=malformed_text,
            detect_and_parse_with_parameters_key=(
                with_parameters_key_text,
                with_parameters_key_name,
                with_parameters_key_params,
            ),
            parse_streaming_increment_partial_bot_token=partial_bot_token,
            undefined_tool=undefined_tool_text,
        )


class TestDeepSeekV31Parser(BaseToolParserTestClass):
    """Test suite for DeepSeekV31Parser class."""

    def make_parser(self):
        return DeepSeekV31Parser()

    def make_tool_parser_test_cases(self):
        calls_begin = "<｜tool▁calls▁begin｜>"
        calls_end = "<｜tool▁calls▁end｜>"
        call_begin = "<｜tool▁call▁begin｜>"
        call_end = "<｜tool▁call▁end｜>"
        sep = "<｜tool▁sep｜>"

        single_text = (
            f"Intro {calls_begin}{call_begin}get_weather{sep}"
            f"{json.dumps({'location': 'Tokyo'})}{call_end}{calls_end}")
        single_expected_normal = "Intro"  # the text is stripped
        single_expected_name = "get_weather"
        single_expected_params = {"location": "Tokyo"}

        multiple_text = (f"{calls_begin}{call_begin}get_weather{sep}"
                         f"{json.dumps({'location': 'Paris'})}{call_end}"
                         f"{calls_begin}{call_begin}search_web{sep}"
                         f"{json.dumps({'query': 'AI'})}{call_end}{calls_end}")
        multiple_names = ("get_weather", "search_web")

        malformed_text = (
            f"{calls_begin}{call_begin}get_weather{sep}{{'location':'Paris'}}"
            f"{call_end}{calls_end}")

        with_parameters_key_text = (
            f"{calls_begin}{call_begin}search_web{sep}"
            f"{json.dumps({'parameters': {'query': 'TensorRT'}})}{call_end}{calls_end}"
        )
        with_parameters_key_name = "search_web"
        with_parameters_key_params = {"parameters": {"query": "TensorRT"}}

        partial_bot_token = "<｜tool▁cal"

        undefined_tool_text = (
            f"{calls_begin}{call_begin}unknown{sep}{json.dumps({'x': 1})}{call_end}{calls_end}"
        )

        return ToolParserTestCases(
            has_tool_call_true=f"Hi {calls_begin}",
            detect_and_parse_single_tool=(
                single_text,
                single_expected_normal,
                single_expected_name,
                single_expected_params,
            ),
            detect_and_parse_multiple_tools=(multiple_text, multiple_names),
            detect_and_parse_malformed_tool=malformed_text,
            detect_and_parse_with_parameters_key=(
                with_parameters_key_text,
                with_parameters_key_name,
                with_parameters_key_params,
            ),
            parse_streaming_increment_partial_bot_token=partial_bot_token,
            undefined_tool=undefined_tool_text,
        )


# ============================================================================
# DeepSeekV32Parser Tests
# ============================================================================


class TestDeepSeekV32Parser(BaseToolParserTestClass):
    """Test suite for DeepSeekV32Parser class."""

    def make_parser(self):
        return DeepSeekV32Parser()

    def make_tool_parser_test_cases(self):
        return ToolParserTestCases(
            has_tool_call_true=
            'Some text <｜DSML｜function_calls> <｜DSML｜invoke name="get_weather"> <｜DSML｜parameter name="location" string="true">NYC</｜DSML｜parameter> </｜DSML｜invoke> </｜DSML｜function_calls>',
            detect_and_parse_single_tool=(
                # Input text.
                ('Normal text'
                 '<｜DSML｜function_calls> <｜DSML｜invoke name="get_weather"> <｜DSML｜parameter name="location" string="true">NYC</｜DSML｜parameter> </｜DSML｜invoke> </｜DSML｜function_calls>'
                 ),
                # Expected `normal_text`.
                "Normal text",
                # Expected `name`.
                "get_weather",
                # Expected `parameters`.
                {
                    "location": "NYC"
                },
            ),
            detect_and_parse_multiple_tools=(
                # Input text.
                ('<｜DSML｜function_calls> <｜DSML｜invoke name="get_weather"> <｜DSML｜parameter name="location" string="true">NYC</｜DSML｜parameter> </｜DSML｜invoke> <｜DSML｜invoke name="search_web"> { "query": "AI" } </｜DSML｜invoke> </｜DSML｜function_calls>'
                 ),
                # Expected names.
                ("get_weather", "search_web"),
            ),
            detect_and_parse_malformed_tool=(
                # Format error: using "|" instead of "｜"
                '<|DSML|function_calls> <|DSML|invoke name="get_weather"> <|DSML|parameter name="location" string="true">NYC</|DSML|parameter> </|DSML|invoke> </|DSML|function_calls>'
            ),
            detect_and_parse_with_parameters_key=(
                # Input text.
                ('<｜DSML｜function_calls> <｜DSML｜invoke name="search_web"> { "query": "test" } </｜DSML｜invoke> </｜DSML｜function_calls>'
                 ),
                # Expected `name`.
                "search_web",
                # Expected `parameters`.
                {
                    "query": "test"
                },
            ),
            parse_streaming_increment_partial_bot_token="<｜DSML｜function_calls>",
            undefined_tool=
            ('<｜DSML｜function_calls> <｜DSML｜invoke name="undefined_func"> <｜DSML｜parameter name="arg" string="true">value</｜DSML｜parameter> </｜DSML｜invoke> </｜DSML｜function_calls>'
             ),
        )

    def test_initialization(self, parser):
        """Test that DeepSeekV32Parser initializes correctly."""
        assert parser.bot_token == "<｜DSML｜function_calls>"
        assert parser.eot_token == "</｜DSML｜function_calls>"
        assert parser.invoke_end_token == "</｜DSML｜invoke>"
        assert parser._last_arguments == ""

    def test_parse_streaming_increment_complete_tool_call(
            self, sample_tools, parser):
        """Test streaming parser with complete tool call in chunks."""
        parser.parse_streaming_increment('<｜DSML｜function_calls> ',
                                         sample_tools)
        result = parser.parse_streaming_increment(
            '<｜DSML｜invoke name="get_weather"> ', sample_tools)
        assert len(result.calls) == 0

        parser.parse_streaming_increment(
            '<｜DSML｜parameter name="location" string="true">NYC</｜DSML｜parameter> ',
            sample_tools)
        result = parser.parse_streaming_increment(
            '</｜DSML｜invoke> </｜DSML｜function_calls>', sample_tools)

        assert result.calls[0].name == "get_weather"
        assert json.loads(result.calls[1].parameters) == {"location": "NYC"}

    def test_parse_streaming_increment_multiple_tools_streaming(
            self, sample_tools, parser):
        """Test streaming parser handles end token correctly."""
        # First tool
        parser.parse_streaming_increment("<｜DSML｜function_calls> ",
                                         sample_tools)
        parser.parse_streaming_increment("<｜DSML｜invoke name=\"get_weather\"> ",
                                         sample_tools)
        parser.parse_streaming_increment(
            "<｜DSML｜parameter name=\"location\" string=\"true\">NYC</｜DSML｜parameter> ",
            sample_tools)
        parser.parse_streaming_increment("</｜DSML｜invoke> ", sample_tools)

        # Second tool
        parser.parse_streaming_increment("<｜DSML｜invoke name=\"search_web\"> ",
                                         sample_tools)
        parser.parse_streaming_increment(
            "<｜DSML｜parameter name=\"query\" string=\"true\">AI</｜DSML｜parameter> ",
            sample_tools)
        result = parser.parse_streaming_increment(
            "</｜DSML｜invoke> <｜DSML｜function_calls>", sample_tools)

        assert result.calls[0].name == "search_web"
        assert json.loads(result.calls[1].parameters) == {"query": "AI"}
        assert result.calls[1].tool_index == 1

    def test_structure_info_function(self):
        """Test that DeepSeekV32Parser structure_info returns correct lambda function."""
        parser = DeepSeekV32Parser()
        func = parser.structure_info()

        info = func("get_weather")

        assert info.begin == "<｜DSML｜invoke name=\"get_weather\">"
        assert info.end == "</｜DSML｜invoke>"
        assert info.trigger == "<｜DSML｜invoke name=\"get_weather\">"

    def test_structure_info_different_names(self):
        """Test that DeepSeekV32Parser structure_info returns correct lambda function."""
        parser = DeepSeekV32Parser()
        func = parser.structure_info()

        info1 = func("get_weather")
        info2 = func("search_web")

        assert "get_weather" in info1.begin
        assert "search_web" in info2.begin
        assert info1.end == info2.end == "</｜DSML｜invoke>"

    def test_deepseek_v32_format_compliance(self, sample_tools, parser):
        """Test that DeepSeekV32Parser follows the documented format structure."""

        # Test the exact format from the docstring
        text = "<｜DSML｜function_calls> <｜DSML｜invoke name=\"get_weather\"> <｜DSML｜parameter name=\"location\" string=\"true\">NYC</｜DSML｜parameter> </｜DSML｜invoke> </｜DSML｜function_calls>"
        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert json.loads(result.calls[0].parameters) == {"location": "NYC"}

    def test_encode_messages_multi_turn_with_tool_calls(self):
        """NVBug 5937478: encode_messages must handle dict-typed tool_call arguments.

        chat_utils deserializes arguments to dict; encode_arguments_to_dsml
        must not call json.loads() on it again.
        """
        messages = [
            {
                "role": "user",
                "content": "list files"
            },
            {
                "role":
                "assistant",
                "content":
                None,
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "arguments": {
                            "command": "ls"
                        },  # dict, not str
                    },
                }],
            },
            {
                "role": "tool",
                "content": "a.py b.py",
                "tool_call_id": "c1"
            },
            {
                "role": "user",
                "content": "open a.py"
            },
        ]
        result = encode_messages(messages, thinking_mode="chat")
        assert '<｜DSML｜invoke name="bash">' in result
        assert 'name="command"' in result
        assert ">ls<" in result


# ============================================================================
# DeepSeekV4Parser Tests
# ============================================================================


class TestDeepSeekV4Parser(BaseToolParserTestClass):
    """Test suite for DeepSeekV4Parser class."""

    def make_parser(self):
        return DeepSeekV4Parser()

    def make_tool_parser_test_cases(self):
        return ToolParserTestCases(
            has_tool_call_true=
            ('Some text <｜DSML｜tool_calls> <｜DSML｜invoke name="get_weather"> '
             '<｜DSML｜parameter name="location" string="true">NYC</｜DSML｜parameter> '
             "</｜DSML｜invoke> </｜DSML｜tool_calls>"),
            detect_and_parse_single_tool=(
                ('Normal text<｜DSML｜tool_calls> <｜DSML｜invoke name="get_weather"> '
                 '<｜DSML｜parameter name="location" string="true">NYC</｜DSML｜parameter> '
                 "</｜DSML｜invoke> </｜DSML｜tool_calls>"),
                "Normal text",
                "get_weather",
                {
                    "location": "NYC"
                },
            ),
            detect_and_parse_multiple_tools=(
                ('<｜DSML｜tool_calls> <｜DSML｜invoke name="get_weather"> '
                 '<｜DSML｜parameter name="location" string="true">NYC</｜DSML｜parameter> '
                 '</｜DSML｜invoke> <｜DSML｜invoke name="search_web"> '
                 '{ "query": "AI" } </｜DSML｜invoke> </｜DSML｜tool_calls>'),
                ("get_weather", "search_web"),
            ),
            detect_and_parse_malformed_tool=
            ('<|DSML|tool_calls> <|DSML|invoke name="get_weather"> '
             '<|DSML|parameter name="location" string="true">NYC</|DSML|parameter> '
             "</|DSML|invoke> </|DSML|tool_calls>"),
            detect_and_parse_with_parameters_key=(
                ('<｜DSML｜tool_calls> <｜DSML｜invoke name="search_web"> '
                 '{ "query": "test" } </｜DSML｜invoke> </｜DSML｜tool_calls>'),
                "search_web",
                {
                    "query": "test"
                },
            ),
            parse_streaming_increment_partial_bot_token="<｜DSML｜tool",
            undefined_tool=
            ('<｜DSML｜tool_calls> <｜DSML｜invoke name="undefined_func"> '
             '<｜DSML｜parameter name="arg" string="true">value</｜DSML｜parameter> '
             "</｜DSML｜invoke> </｜DSML｜tool_calls>"),
        )


class TestDeepSeekV41Parser(BaseToolParserTestClass):
    """Test DeepSeek-V4.1's spaced DSML tool-call format."""

    def make_parser(self):
        return DeepSeekV41Parser()

    def make_tool_parser_test_cases(self):
        return ToolParserTestCases(
            has_tool_call_true=
            ('Some text <｜DSML｜ calls> <｜DSML｜ invoke name="get_weather"> '
             '<｜DSML｜ parameter name="location" string="true">NYC</｜DSML｜ parameter> '
             "</｜DSML｜ invoke> </｜DSML｜ calls>"),
            detect_and_parse_single_tool=(
                ('Normal text<｜DSML｜ calls> <｜DSML｜ invoke name="get_weather"> '
                 '<｜DSML｜ parameter name="location" string="true">NYC</｜DSML｜ parameter> '
                 "</｜DSML｜ invoke> </｜DSML｜ calls>"),
                "Normal text",
                "get_weather",
                {
                    "location": "NYC"
                },
            ),
            detect_and_parse_multiple_tools=(
                ('<｜DSML｜ calls> <｜DSML｜ invoke name="get_weather"> '
                 '<｜DSML｜ parameter name="location" string="true">NYC</｜DSML｜ parameter> '
                 '</｜DSML｜ invoke> <｜DSML｜ invoke name="search_web"> '
                 '{ "query": "AI" } </｜DSML｜ invoke> </｜DSML｜ calls>'),
                ("get_weather", "search_web"),
            ),
            detect_and_parse_malformed_tool=
            ('<｜DSML｜ calls> <｜DSML｜invoke name="get_weather"> '
             '<｜DSML｜parameter name="location" string="true">NYC</｜DSML｜parameter> '
             "</｜DSML｜invoke> </｜DSML｜ calls>"),
            detect_and_parse_with_parameters_key=(
                ('<｜DSML｜ calls> <｜DSML｜ invoke name="search_web"> '
                 '{ "query": "test" } </｜DSML｜ invoke> </｜DSML｜ calls>'),
                "search_web",
                {
                    "query": "test"
                },
            ),
            parse_streaming_increment_partial_bot_token="<｜DSML｜ cal",
            undefined_tool=
            ('<｜DSML｜ calls> <｜DSML｜ invoke name="undefined_func"> '
             '<｜DSML｜ parameter name="arg" string="true">value</｜DSML｜ parameter> '
             "</｜DSML｜ invoke> </｜DSML｜ calls>"),
        )

    def test_parse_streaming_increment_complete_tool_call(self, sample_tools):
        parser = self.make_parser()
        chunks = [
            "Normal text<｜DSML｜ cal",
            'ls><｜DSML｜ invoke name="get_weather">',
            '<｜DSML｜ parameter name="location" string="true">NYC',
            "</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
        ]

        results = [
            parser.parse_streaming_increment(chunk, sample_tools)
            for chunk in chunks
        ]

        assert "".join(result.normal_text
                       for result in results) == "Normal text"
        calls = [call for result in results for call in result.calls]
        assert [call.name for call in calls if call.name] == ["get_weather"]
        assert json.loads("".join(call.parameters for call in calls)) == {
            "location": "NYC"
        }


# ============================================================================
# DeepSeek streaming text preservation
# ============================================================================


@pytest.mark.parametrize(
    "parser_cls",
    [DeepSeekV3Parser, DeepSeekV31Parser, DeepSeekV32Parser, DeepSeekV4Parser])
@pytest.mark.parametrize(
    "deltas",
    [
        # A delta that is itself a prefix of a tool-call start token.
        ["Use ", "<", "div> for a block element."],
        # A delta that ends on such a prefix after other text.
        ["The condition is a <", " b, so it holds."],
        # Text that starts like a start token and then diverges from it, for
        # both of the tokens the V3.2 and V4 parsers look for.
        ["Use <｜DSML｜function", "ality and <｜DSML｜invoke", "ality"],
    ],
)
def test_deepseek_streaming_preserves_withheld_text(
        sample_tools: list[ChatCompletionToolsParam],
        parser_cls: type[BaseToolParser], deltas: list[str]) -> None:
    """Withholding a delta may delay text but must never drop it."""
    parser = parser_cls()

    streamed = "".join(
        parser.parse_streaming_increment(delta, sample_tools).normal_text
        for delta in deltas)

    expected = "".join(deltas)
    assert streamed == expected, f"Expected {expected!r}, got {streamed!r}"
    assert parser_cls().detect_and_parse(expected,
                                         sample_tools).normal_text == expected


@pytest.mark.parametrize("parser_cls", [DeepSeekV32Parser, DeepSeekV4Parser])
@pytest.mark.parametrize(
    "deltas",
    [
        # Generation stops on a bare `<`, which is a prefix of every DSML
        # delimiter, so the increment path is still withholding when the
        # stream ends.
        ["The condition is a <"],
        # Several characters into a delimiter rather than one.
        ["cost is 3", "<｜D"],
        # The withheld run spans more than the last delta.
        ["Here is the analysis. ", "The threshold is <"],
    ],
)
def test_deepseek_streaming_emits_withheld_text_when_the_stream_ends(
        sample_tools: list[ChatCompletionToolsParam],
        parser_cls: type[BaseToolParser], deltas: list[str]) -> None:
    """A stream that stops mid-ambiguity must still deliver what was held.

    Withholding is released by the next chunk, so a stream that ends instead --
    max_tokens, a stop string, an abort -- has nothing to release it. Without a
    `finish` that flushes, the tail is dropped silently: the request succeeds
    and the end of the answer is simply missing.
    """
    parser = parser_cls()

    streamed = "".join(
        parser.parse_streaming_increment(delta, sample_tools).normal_text
        for delta in deltas)
    streamed += parser.finish(sample_tools).normal_text

    assert streamed == "".join(deltas)


@pytest.mark.parametrize("parser_cls", [DeepSeekV32Parser, DeepSeekV4Parser])
def test_deepseek_finish_leaves_a_truncated_tool_call_alone(
        sample_tools: list[ChatCompletionToolsParam],
        parser_cls: type[BaseToolParser]) -> None:
    """Flushing must not turn half a tool call into visible text.

    Content before a tool-call section is already streamed by the increment
    path, so a buffer holding a section holds markup rather than content.
    Emitting it would trade a dropped tail for DSML leaking into the answer.
    """
    parser = parser_cls()

    # Built from the parser's own tokens: V3.2 opens a section with
    # `function_calls` and V4 with `tool_calls`, so a hard-coded one is not a
    # section start for the other parser and the buffer would be flushed as
    # ordinary text.
    truncated = f'Let me read it. {parser.bot_token}<｜DSML｜invoke name="Re'
    streamed = parser.parse_streaming_increment(truncated,
                                                sample_tools).normal_text
    finished = parser.finish(sample_tools)

    assert streamed == "Let me read it. "
    assert finished.normal_text == ""
    assert finished.calls == []


@pytest.mark.parametrize(
    "parser_cls",
    [DeepSeekV3Parser, DeepSeekV31Parser, DeepSeekV32Parser, DeepSeekV4Parser])
def test_deepseek_streaming_keeps_markdown_fences(
        sample_tools: list[ChatCompletionToolsParam],
        parser_cls: type[BaseToolParser]) -> None:
    """Content without tool-call markup is streamed verbatim."""
    text = "Here is the code:\n```python\nprint(1)\n```\nDone."

    streamed = parser_cls().parse_streaming_increment(text,
                                                      sample_tools).normal_text

    assert streamed == text, f"Expected {text!r}, got {streamed!r}"
    assert parser_cls().detect_and_parse(text, sample_tools).normal_text == text


def _dsml_tool_call(tag_prefix: str, block_name: str, name: str,
                    string_arguments: dict[str, str]) -> str:
    """A tool call as the DSML encoders render it: each string value verbatim."""
    parameters = "\n".join(
        f'<{tag_prefix}parameter name="{key}" string="true">{value}'
        f"</{tag_prefix}parameter>" for key, value in string_arguments.items())
    return (f"<{tag_prefix}{block_name}>\n"
            f'<{tag_prefix}invoke name="{name}">\n{parameters}\n'
            f"</{tag_prefix}invoke>\n</{tag_prefix}{block_name}>")


@pytest.mark.parametrize("parser_cls,tag_prefix,block_name", [
    (DeepSeekV32Parser, "｜DSML｜", "function_calls"),
    (DeepSeekV4Parser, "｜DSML｜", "tool_calls"),
    (DeepSeekV41Parser, "｜DSML｜ ", "calls"),
])
@pytest.mark.parametrize("streaming", [False, True])
def test_dsml_string_parameter_values_are_kept_as_written(
        sample_tools: list[ChatCompletionToolsParam],
        parser_cls: type[BaseToolParser], tag_prefix: str, block_name: str,
        streaming: bool) -> None:
    """A string value's leading and trailing whitespace is part of the value.

    An edit's ``old_string`` must match the file including its indentation,
    and a written file keeps its last newline.
    """
    arguments = {
        "location": "    indented line\n    second line",
        "unit": "file content\n",
    }
    text = _dsml_tool_call(tag_prefix, block_name, "get_weather", arguments)

    parser = parser_cls()
    if streaming:
        results = [
            parser.parse_streaming_increment(text[i:i + 7], sample_tools)
            for i in range(0, len(text), 7)
        ]
        calls = [call for result in results for call in result.calls]
    else:
        calls = parser.detect_and_parse(text, sample_tools).calls

    assert [call.name for call in calls if call.name] == ["get_weather"]
    assert json.loads("".join(call.parameters or ""
                              for call in calls)) == arguments


@pytest.mark.parametrize(
    "parser_cls, tool_call_text",
    [
        (
            DeepSeekV3Parser,
            ("<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>"
             'get_weather\n```json\n{"location": "Tokyo"}\n```'
             "<｜tool▁call▁end｜><｜tool▁calls▁end｜>"),
        ),
        (
            DeepSeekV31Parser,
            ("<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>"
             '{"location": "Tokyo"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>'),
        ),
        (
            DeepSeekV32Parser,
            ('<｜DSML｜function_calls><｜DSML｜invoke name="get_weather">'
             '<｜DSML｜parameter name="location" string="true">Tokyo'
             "</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>"),
        ),
        (
            DeepSeekV4Parser,
            ('<｜DSML｜tool_calls><｜DSML｜invoke name="get_weather">'
             '<｜DSML｜parameter name="location" string="true">Tokyo'
             "</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"),
        ),
    ],
)
def test_deepseek_streaming_emits_text_before_tool_call(
        sample_tools: list[ChatCompletionToolsParam],
        parser_cls: type[BaseToolParser], tool_call_text: str) -> None:
    """Text that precedes a tool call in the same delta is content."""
    text = "Normal text" + tool_call_text

    result = parser_cls().parse_streaming_increment(text, sample_tools)

    assert result.normal_text == "Normal text"
    assert result.normal_text == parser_cls().detect_and_parse(
        text, sample_tools).normal_text
    assert "get_weather" in [call.name for call in result.calls if call.name]


@pytest.mark.parametrize(
    "parser_cls, tool_call_text",
    [
        (
            DeepSeekV3Parser,
            ("<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>"
             'get_weather\n```json\n{"location": "Tokyo"}\n```'
             "<｜tool▁call▁end｜><｜tool▁calls▁end｜>"),
        ),
        (
            DeepSeekV31Parser,
            ("<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>"
             '{"location": "Tokyo"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>'),
        ),
        (
            DeepSeekV32Parser,
            ('<｜DSML｜function_calls><｜DSML｜invoke name="get_weather">'
             '{"location": "Tokyo"}</｜DSML｜invoke></｜DSML｜function_calls>'),
        ),
        (
            DeepSeekV4Parser,
            ('<｜DSML｜tool_calls><｜DSML｜invoke name="get_weather">'
             '{"location": "Tokyo"}</｜DSML｜invoke></｜DSML｜tool_calls>'),
        ),
    ],
)
def test_deepseek_streaming_prefix_is_delta_independent(
        sample_tools: list[ChatCompletionToolsParam],
        parser_cls: type[BaseToolParser], tool_call_text: str) -> None:
    """The prefix is streamed verbatim however the deltas are cut."""
    prefix = "  Normal text  "
    text = prefix + tool_call_text
    splits = [
        [text],
        [prefix, tool_call_text],
        [text[:8], text[8:]],
    ]

    for deltas in splits:
        parser = parser_cls()
        results = [
            parser.parse_streaming_increment(delta, sample_tools)
            for delta in deltas
        ]
        streamed = "".join(result.normal_text for result in results)
        names = [
            call.name for result in results for call in result.calls
            if call.name
        ]

        assert streamed == prefix, f"{deltas!r} streamed {streamed!r}"
        assert names == ["get_weather"], f"{deltas!r} called {names!r}"


# ============================================================================
# DeepSeek DSML: generation stopped after one call, calls block left open
# ============================================================================

# Each DSML generation: parser, calls tag, invoke tag, parameter tag.
_SINGLE_CALL_DSML_FORMATS = [
    (DeepSeekV32Parser, "function_calls", "invoke", "parameter"),
    (DeepSeekV4Parser, "tool_calls", "invoke", "parameter"),
    (DeepSeekV41Parser, " calls", " invoke", " parameter"),
]
_SINGLE_CALL_DSML_IDS = ["v32", "v4", "v41"]

_WEATHER_CALL = ("get_weather", {"location": "NYC"})
_SEARCH_CALL = ("search_web", {"query": "AI news"})


def _encoder_invoke(invoke_tag: str, parameter_tag: str, name: str,
                    arguments: dict[str, str]) -> str:
    """One call as the checkpoints' encoders write it."""
    parameters = "\n".join(
        f'<｜DSML｜{parameter_tag} name="{key}" string="true">{value}'
        f"</｜DSML｜{parameter_tag}>" for key, value in arguments.items())
    return (f'<｜DSML｜{invoke_tag} name="{name}">\n{parameters}\n'
            f"</｜DSML｜{invoke_tag}>")


def _encoder_reply(calls_tag: str, invoke_tag: str, parameter_tag: str,
                   content: str, calls: list) -> str:
    """A reply with tool calls as the encoders write it, block closed."""
    invokes = "\n".join(
        _encoder_invoke(invoke_tag, parameter_tag, name, arguments)
        for name, arguments in calls)
    return (f"{content}\n\n<｜DSML｜{calls_tag}>\n{invokes}\n"
            f"</｜DSML｜{calls_tag}>")


def _delta_splits(text: str) -> Iterator[list[str]]:
    """Ways the detokenizer may cut ``text`` into deltas, and more.

    The DSML marker is one token, so it is never cut; other text is cut at
    any character, which covers every token boundary. Yields the whole text,
    one unit per delta, every cut into two deltas, and fixed-width deltas of
    2 to 7 units.
    """
    marker = "｜DSML｜"
    units, pos = [], 0
    while pos < len(text):
        step = len(marker) if text.startswith(marker, pos) else 1
        units.append(text[pos:pos + step])
        pos += step
    yield [text]
    yield units
    for cut in range(1, len(units)):
        yield ["".join(units[:cut]), "".join(units[cut:])]
    for width in range(2, 8):
        yield [
            "".join(units[start:start + width])
            for start in range(0, len(units), width)
        ]


def _whole_text_view(parser_cls, text, tools):
    result = parser_cls().detect_and_parse(text, tools)
    return result.normal_text.strip(), [(call.name, json.loads(call.parameters))
                                        for call in result.calls]


def _streamed_view(parser_cls, deltas, tools):
    """What a streaming client receives, finish() included."""
    parser = parser_cls()
    normal, names, arguments = [], {}, {}
    results = [parser.parse_streaming_increment(d, tools) for d in deltas]
    for result in results + [parser.finish(tools)]:
        normal.append(result.normal_text)
        for call in result.calls:
            if call.name:
                names[call.tool_index] = call.name
            arguments[call.tool_index] = (arguments.get(call.tool_index, "") +
                                          call.parameters)
    return "".join(normal).strip(), [
        (names[index], json.loads(arguments[index])) for index in sorted(names)
    ]


def _assert_both_views(parser_cls, text, tools, expected):
    """The whole-text parse and every streaming split read ``expected``."""
    assert _whole_text_view(parser_cls, text, tools) == expected
    for deltas in _delta_splits(text):
        assert _streamed_view(parser_cls, deltas, tools) == expected, deltas


@pytest.mark.parametrize("parser_cls, calls_tag, invoke_tag, parameter_tag",
                         _SINGLE_CALL_DSML_FORMATS,
                         ids=_SINGLE_CALL_DSML_IDS)
def test_dsml_single_call_stops_are_the_invoke_close_tag(
        parser_cls, calls_tag, invoke_tag, parameter_tag):
    """The close tag with the newline the encoders write after it comes first.

    '>' and that newline are one token, and stops match token ids, so the bare
    tag alone would never match the encoders' layout.
    """
    close_tag = f"</｜DSML｜{invoke_tag}>"
    assert parser_cls().single_call_stops == (close_tag + "\n", close_tag)


@pytest.mark.parametrize("stop_index", [0, 1], ids=["with_newline", "bare"])
@pytest.mark.parametrize("parser_cls, calls_tag, invoke_tag, parameter_tag",
                         _SINGLE_CALL_DSML_FORMATS,
                         ids=_SINGLE_CALL_DSML_IDS)
def test_dsml_generation_stopped_after_its_first_call_delivers_that_call(
        sample_tools, parser_cls, calls_tag, invoke_tag, parameter_tag,
        stop_index):
    """The output ends on the kept stop, inside a calls block never closed."""
    reply = _encoder_reply(calls_tag, invoke_tag, parameter_tag,
                           "Checking both.", [_WEATHER_CALL, _SEARCH_CALL])
    stop = parser_cls().single_call_stops[stop_index]
    stopped = reply[:reply.index(stop) + len(stop)]

    _assert_both_views(parser_cls, stopped, sample_tools,
                       ("Checking both.", [_WEATHER_CALL]))


@pytest.mark.parametrize(
    "tail",
    [
        "",
        "\n",
        # Cut inside the next invoke: header, parameter, close tags.
        "\n<",
        "\n<｜DSML｜{invoke}",
        '\n<｜DSML｜{invoke} name="search',
        '\n<｜DSML｜{invoke} name="search_web">\n<｜DSML｜{parameter} name="query" '
        'string="true">AI',
        '\n<｜DSML｜{invoke} name="search_web">\n<｜DSML｜{parameter} name="query" '
        'string="true">AI news</｜DSML｜{parameter}>\n</｜DSML｜{invoke}',
        # Cut inside the block's closing tag.
        "\n</｜DSML｜{calls_prefix}",
    ],
    ids=[
        "after_close_tag", "after_newline", "next_tag_opened",
        "next_invoke_tag", "next_invoke_name", "next_parameter_value",
        "next_close_tag", "block_close_tag"
    ],
)
@pytest.mark.parametrize("parser_cls, calls_tag, invoke_tag, parameter_tag",
                         _SINGLE_CALL_DSML_FORMATS,
                         ids=_SINGLE_CALL_DSML_IDS)
def test_dsml_open_block_delivers_its_complete_invokes_only(
        sample_tools, parser_cls, calls_tag, invoke_tag, parameter_tag, tail):
    """A block left open, by a stop or a token limit, keeps its complete calls.

    The unfinished invoke after them is not a call, and its markup is not
    text, in the whole-text parse and the stream alike.
    """
    text = ("Checking.\n\n" + f"<｜DSML｜{calls_tag}>\n" +
            _encoder_invoke(invoke_tag, parameter_tag, *_WEATHER_CALL) +
            tail.format(invoke=invoke_tag,
                        parameter=parameter_tag,
                        calls_prefix=calls_tag[:-2]))

    _assert_both_views(parser_cls, text, sample_tools,
                       ("Checking.", [_WEATHER_CALL]))


@pytest.mark.parametrize("parser_cls, calls_tag, invoke_tag, parameter_tag",
                         _SINGLE_CALL_DSML_FORMATS,
                         ids=_SINGLE_CALL_DSML_IDS)
def test_dsml_open_block_delivers_every_complete_invoke(sample_tools,
                                                        parser_cls, calls_tag,
                                                        invoke_tag,
                                                        parameter_tag):
    """The parser does not limit the calls; only the stop does."""
    reply = _encoder_reply(calls_tag, invoke_tag, parameter_tag, "Checking.",
                           [_WEATHER_CALL, _SEARCH_CALL])
    open_block = reply[:reply.rindex("\n</｜DSML｜")]

    _assert_both_views(parser_cls, open_block, sample_tools,
                       ("Checking.", [_WEATHER_CALL, _SEARCH_CALL]))


@pytest.mark.parametrize("parser_cls, calls_tag, invoke_tag, parameter_tag",
                         _SINGLE_CALL_DSML_FORMATS,
                         ids=_SINGLE_CALL_DSML_IDS)
def test_dsml_open_block_without_a_complete_invoke_has_no_call(
        sample_tools, parser_cls, calls_tag, invoke_tag, parameter_tag):
    invoke = _encoder_invoke(invoke_tag, parameter_tag, *_WEATHER_CALL)
    text = "Checking.\n\n" + f"<｜DSML｜{calls_tag}>\n" + invoke[:-1]

    _assert_both_views(parser_cls, text, sample_tools, ("Checking.", []))


def test_only_the_dsml_and_ergo_parsers_declare_single_call_stops():
    """Other formats have no stop, so their requests keep every call."""
    declaring = {
        name
        for name, parser_cls in ToolParserFactory.parsers.items()
        if parser_cls().single_call_stops
    }
    assert declaring == {"deepseek_v32", "deepseek_v4", "deepseek_v41", "ergo"}


# ============================================================================
# Glm4ToolParser Tests
# ============================================================================


class TestGlm4ToolParser(BaseToolParserTestClass):
    """Test suite for Glm4ToolParser class."""

    def make_parser(self):
        return Glm4ToolParser()

    def make_tool_parser_test_cases(self):
        single_text = ("Normal text"
                       "<tool_call>get_weather\n"
                       "<arg_key>location</arg_key>\n"
                       "<arg_value>NYC</arg_value>\n"
                       "</tool_call>")
        single_expected_normal = "Normal text"
        single_expected_name = "get_weather"
        single_expected_params = {"location": "NYC"}

        multiple_text = ("<tool_call>get_weather\n"
                         "<arg_key>location</arg_key>\n"
                         "<arg_value>LA</arg_value>\n"
                         "</tool_call>"
                         "<tool_call>search_web\n"
                         "<arg_key>query</arg_key>\n"
                         "<arg_value>AI</arg_value>\n"
                         "</tool_call>")
        multiple_names = ("get_weather", "search_web")

        malformed_text = ("<tool_call>get_weather"
                          "MALFORMED_NO_NEWLINE</tool_call>")

        with_parameters_text = ("<tool_call>search_web\n"
                                "<arg_key>query</arg_key>\n"
                                "<arg_value>test</arg_value>\n"
                                "</tool_call>")
        with_parameters_name = "search_web"
        with_parameters_params = {"query": "test"}

        partial_bot_token = "<tool_cal"

        undefined_tool_text = ("<tool_call>undefined_func\n"
                               "<arg_key>arg</arg_key>\n"
                               "<arg_value>value</arg_value>\n"
                               "</tool_call>")

        return ToolParserTestCases(
            has_tool_call_true=
            "Some text <tool_call>get_weather\n<arg_key>location</arg_key>\n<arg_value>NYC</arg_value>\n</tool_call>",
            detect_and_parse_single_tool=(
                single_text,
                single_expected_normal,
                single_expected_name,
                single_expected_params,
            ),
            detect_and_parse_multiple_tools=(multiple_text, multiple_names),
            detect_and_parse_malformed_tool=malformed_text,
            detect_and_parse_with_parameters_key=(
                with_parameters_text,
                with_parameters_name,
                with_parameters_params,
            ),
            parse_streaming_increment_partial_bot_token=partial_bot_token,
            undefined_tool=undefined_tool_text,
        )

    def test_initialization(self, parser):
        """Test that Glm4ToolParser initializes correctly."""
        assert parser.bot_token == "<tool_call>"
        assert parser.eot_token == "</tool_call>"

    def test_parse_streaming_increment_complete_tool_call(
            self, sample_tools, parser):
        """Test streaming parser with complete tool call in chunks."""

        # Nothing is reported until the call is complete
        result = parser.parse_streaming_increment("<tool_call>get_weather\n",
                                                  sample_tools)
        assert result.calls == []

        result = parser.parse_streaming_increment(
            "<arg_key>location</arg_key>\n"
            "<arg_value>SF</arg_value>\n"
            "</tool_call>", sample_tools)

        # One item carries the name and the arguments
        assert [(c.name, json.loads(c.parameters))
                for c in result.calls] == [("get_weather", dict(location="SF"))]

    def test_parse_streaming_increment_multiple_tools_streaming(
            self, sample_tools, parser):
        """Test streaming parser handles multiple tool calls."""

        # First tool
        parser.parse_streaming_increment("<tool_call>get_weather\n",
                                         sample_tools)
        parser.parse_streaming_increment(
            "<arg_key>location</arg_key>\n"
            "<arg_value>NYC</arg_value>\n"
            "</tool_call>", sample_tools)

        # Second tool
        result = parser.parse_streaming_increment(
            "<tool_call>search_web\n</tool_call>", sample_tools)

        assert [(c.tool_index, c.name)
                for c in result.calls] == [(1, "search_web")]

    def test_parse_streaming_multiple_params(self, sample_tools, parser):
        """The arguments arrive together once the call closes."""
        parser.parse_streaming_increment("<tool_call>get_weather\n",
                                         sample_tools)
        result1 = parser.parse_streaming_increment(
            "<arg_key>location</arg_key>\n"
            "<arg_value>NYC</arg_value>\n", sample_tools)
        assert result1.calls == []

        result2 = parser.parse_streaming_increment(
            "<arg_key>unit</arg_key>\n"
            "<arg_value>celsius</arg_value>\n"
            "</tool_call>", sample_tools)
        assert [json.loads(c.parameters) for c in result2.calls
                ] == [dict(location="NYC", unit="celsius")]

    def test_detect_and_parse_multiple_params(self, sample_tools):
        """Test one-shot parsing with multiple parameters."""
        parser = Glm4ToolParser()
        text = ("<tool_call>get_weather\n"
                "<arg_key>location</arg_key>\n"
                "<arg_value>Tokyo</arg_value>\n"
                "<arg_key>unit</arg_key>\n"
                "<arg_value>celsius</arg_value>\n"
                "</tool_call>")

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        params = json.loads(result.calls[0].parameters)
        assert params == {"location": "Tokyo", "unit": "celsius"}

    def test_detect_and_parse_with_number_type(self):
        """Test parsing with number type coercion."""
        parser = Glm4ToolParser()
        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="set_temperature",
                    description="Set temperature",
                    parameters={
                        "type": "object",
                        "properties": {
                            "value": {
                                "type": "number",
                            },
                            "label": {
                                "type": "string",
                            },
                        },
                        "required": ["value"],
                    },
                ),
            )
        ]

        text = ("<tool_call>set_temperature\n"
                "<arg_key>value</arg_key>\n"
                "<arg_value>72.5</arg_value>\n"
                "<arg_key>label</arg_key>\n"
                "<arg_value>room temp</arg_value>\n"
                "</tool_call>")

        result = parser.detect_and_parse(text, tools)

        assert len(result.calls) == 1
        params = json.loads(result.calls[0].parameters)
        assert params["value"] == 72.5
        assert params["label"] == "room temp"

    def test_glm4_format_compliance(self, sample_tools, parser):
        """Test that Glm4ToolParser follows the documented format structure."""

        text = ("<tool_call>get_weather\n"
                "<arg_key>location</arg_key>\n"
                "<arg_value>Tokyo</arg_value>\n"
                "</tool_call>")

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert json.loads(result.calls[0].parameters) == {"location": "Tokyo"}

    def test_streaming_no_args(self, sample_tools, parser):
        """Test streaming a tool call with no arguments."""

        result1 = parser.parse_streaming_increment("<tool_call>get_weather\n",
                                                   sample_tools)
        assert result1.calls == []

        # Closing the call reports it with empty arguments
        result2 = parser.parse_streaming_increment("</tool_call>", sample_tools)
        assert [(c.name, c.parameters)
                for c in result2.calls] == [("get_weather", "{}")]

    def test_supports_structural_tag(self, parser):
        """Test that supports_structural_tag returns False."""
        assert parser.supports_structural_tag() is False


# ============================================================================
# Glm47ToolParser Tests
# ============================================================================


class TestGlm47ToolParser(BaseToolParserTestClass):
    """Test suite for Glm47ToolParser class (GLM-4.7/GLM-5 format)."""

    def make_parser(self):
        return Glm47ToolParser()

    def make_tool_parser_test_cases(self):
        # GLM-4.7 format: no newline required between func name and args
        single_text = ("Normal text"
                       "<tool_call>get_weather"
                       "<arg_key>location</arg_key>"
                       "<arg_value>NYC</arg_value>"
                       "</tool_call>")
        single_expected_normal = "Normal text"
        single_expected_name = "get_weather"
        single_expected_params = {"location": "NYC"}

        multiple_text = ("<tool_call>get_weather"
                         "<arg_key>location</arg_key>"
                         "<arg_value>LA</arg_value>"
                         "</tool_call>"
                         "<tool_call>search_web"
                         "<arg_key>query</arg_key>"
                         "<arg_value>AI</arg_value>"
                         "</tool_call>")
        multiple_names = ("get_weather", "search_web")

        # Malformed: no arg_key/arg_value and no closing pattern
        malformed_text = "<tool_call>MALFORMED_NO_ARGS"

        with_parameters_text = ("<tool_call>search_web"
                                "<arg_key>query</arg_key>"
                                "<arg_value>test</arg_value>"
                                "</tool_call>")
        with_parameters_name = "search_web"
        with_parameters_params = {"query": "test"}

        partial_bot_token = "<tool_cal"

        undefined_tool_text = ("<tool_call>undefined_func"
                               "<arg_key>arg</arg_key>"
                               "<arg_value>value</arg_value>"
                               "</tool_call>")

        return ToolParserTestCases(
            has_tool_call_true=
            "Some text <tool_call>get_weather<arg_key>location</arg_key><arg_value>NYC</arg_value></tool_call>",
            detect_and_parse_single_tool=(
                single_text,
                single_expected_normal,
                single_expected_name,
                single_expected_params,
            ),
            detect_and_parse_multiple_tools=(multiple_text, multiple_names),
            detect_and_parse_malformed_tool=malformed_text,
            detect_and_parse_with_parameters_key=(
                with_parameters_text,
                with_parameters_name,
                with_parameters_params,
            ),
            parse_streaming_increment_partial_bot_token=partial_bot_token,
            undefined_tool=undefined_tool_text,
        )

    def test_initialization(self, parser):
        """Test that Glm47ToolParser initializes correctly."""
        assert parser.bot_token == "<tool_call>"
        assert parser.eot_token == "</tool_call>"

    def test_zero_arg_tool_call(self, parser):
        """Test parsing a zero-argument tool call (GLM-4.7 feature)."""
        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="get_time",
                    description="Get current time",
                    parameters={
                        "type": "object",
                        "properties": {},
                    },
                ),
            )
        ]
        text = "<tool_call>get_time</tool_call>"

        result = parser.detect_and_parse(text, tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "get_time"
        assert json.loads(result.calls[0].parameters) == {}

    def test_no_newline_format(self, sample_tools, parser):
        """Test parsing tool call without newline between name and args."""
        text = ("<tool_call>get_weather"
                "<arg_key>location</arg_key>"
                "<arg_value>Tokyo</arg_value>"
                "</tool_call>")

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert json.loads(result.calls[0].parameters) == {"location": "Tokyo"}

    def test_newline_format_also_works(self, sample_tools, parser):
        """Test that GLM-4.5 newline format also works with GLM-4.7 parser."""
        text = ("<tool_call>get_weather\n"
                "<arg_key>location</arg_key>\n"
                "<arg_value>Tokyo</arg_value>\n"
                "</tool_call>")

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert json.loads(result.calls[0].parameters) == {"location": "Tokyo"}

    def test_parse_streaming_increment_complete_tool_call(
            self, sample_tools, parser):
        """Test streaming parser with complete tool call in chunks."""
        # Nothing is reported until the call is complete
        result = parser.parse_streaming_increment(
            "<tool_call>get_weather<arg_key>", sample_tools)
        assert result.calls == []

        result = parser.parse_streaming_increment(
            "location</arg_key>"
            "<arg_value>SF</arg_value>"
            "</tool_call>", sample_tools)

        # One item carries the name and the arguments
        assert [(c.name, json.loads(c.parameters))
                for c in result.calls] == [("get_weather", dict(location="SF"))]

    def test_parse_streaming_increment_multiple_tools_streaming(
            self, sample_tools, parser):
        """Test streaming parser handles multiple tool calls."""
        # First tool
        parser.parse_streaming_increment(
            "<tool_call>get_weather<arg_key>location</arg_key>"
            "<arg_value>NYC</arg_value></tool_call>", sample_tools)

        # Second tool
        result = parser.parse_streaming_increment(
            "<tool_call>search_web</tool_call>", sample_tools)

        assert [(c.tool_index, c.name)
                for c in result.calls] == [(1, "search_web")]

    def test_streaming_zero_arg_tool(self, parser):
        """Test streaming a zero-argument tool call."""
        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="get_time",
                    description="Get current time",
                    parameters={
                        "type": "object",
                        "properties": {},
                    },
                ),
            )
        ]

        # Send the complete zero-arg tool call
        result = parser.parse_streaming_increment(
            "<tool_call>get_time</tool_call>", tools)

        names = [c.name for c in result.calls if c.name]
        assert "get_time" in names

        # Should have sent empty object for no-arg function
        params = "".join(c.parameters for c in result.calls)
        assert "{}" in params

    def test_detect_and_parse_multiple_params(self, sample_tools):
        """Test one-shot parsing with multiple parameters."""
        parser = Glm47ToolParser()
        text = ("<tool_call>get_weather"
                "<arg_key>location</arg_key>"
                "<arg_value>Tokyo</arg_value>"
                "<arg_key>unit</arg_key>"
                "<arg_value>celsius</arg_value>"
                "</tool_call>")

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        params = json.loads(result.calls[0].parameters)
        assert params == {"location": "Tokyo", "unit": "celsius"}

    def test_detect_and_parse_with_number_type(self):
        """Test parsing with number type coercion."""
        parser = Glm47ToolParser()
        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="set_temperature",
                    description="Set temperature",
                    parameters={
                        "type": "object",
                        "properties": {
                            "value": {
                                "type": "number",
                            },
                            "label": {
                                "type": "string",
                            },
                        },
                        "required": ["value"],
                    },
                ),
            )
        ]

        text = ("<tool_call>set_temperature"
                "<arg_key>value</arg_key>"
                "<arg_value>72.5</arg_value>"
                "<arg_key>label</arg_key>"
                "<arg_value>room temp</arg_value>"
                "</tool_call>")

        result = parser.detect_and_parse(text, tools)

        assert len(result.calls) == 1
        params = json.loads(result.calls[0].parameters)
        assert params["value"] == 72.5
        assert params["label"] == "room temp"

    def test_supports_structural_tag(self, parser):
        """Test that supports_structural_tag returns False."""
        assert parser.supports_structural_tag() is False

    def test_normal_text_before_tool_call(self, sample_tools, parser):
        """Test that text before tool call is returned as normal_text."""
        text = ("Here is the weather info "
                "<tool_call>get_weather"
                "<arg_key>location</arg_key>"
                "<arg_value>NYC</arg_value>"
                "</tool_call>")

        result = parser.detect_and_parse(text, sample_tools)

        assert "Here is the weather info" in result.normal_text
        assert len(result.calls) == 1

    def test_text_between_tool_calls(self, sample_tools, parser):
        """Test that text between tool calls is preserved as normal_text."""
        text = ("<tool_call>get_weather"
                "<arg_key>location</arg_key>"
                "<arg_value>NYC</arg_value>"
                "</tool_call>"
                " some text between "
                "<tool_call>search_web"
                "<arg_key>query</arg_key>"
                "<arg_value>AI</arg_value>"
                "</tool_call>")

        result = parser.detect_and_parse(text, sample_tools)

        assert "some text between" in result.normal_text
        assert len(result.calls) == 2


# ============================================================================
# Glm47ToolParser — scenarios ported from sglang's reference test suite
# (sgl-project/sglang :: test/registered/unit/function_call/test_glm47_moe_detector.py).
# These are the edge cases most likely to surface in real GLM-5 MTP output.
# ============================================================================


class TestGlm47ToolParserSglangSuite:
    """Port of sglang's Glm47MoeDetector tests against our Glm47ToolParser."""

    @staticmethod
    def _tool(name, properties, required=None):
        params = {"type": "object", "properties": properties}
        if required is not None:
            params["required"] = required
        return ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(name=name, parameters=params),
        )

    @staticmethod
    def _stream(parser, chunks, tools):
        calls = []
        normal = ""
        for chunk in chunks:
            result = parser.parse_streaming_increment(chunk, tools)
            calls.extend(result.calls)
            normal += result.normal_text or ""
        return calls, normal

    def test_mtp_func_and_string_split(self):
        """MTP splits the function name and string values mid-word."""
        tools = [
            self._tool(
                "create_task",
                {
                    "title": {
                        "type": "string"
                    },
                    "location": {
                        "type": "string"
                    },
                },
            )
        ]
        chunks = [
            "I'll create a task.",
            "<tool_call>create_ta",
            "sk<arg_key>title</arg_key><arg_value>Go to Bei",
            "jing</arg_value>",
            "<arg_key>location</arg_key><arg_value>San Fran",
            "cisco</arg_value></tool_call>",
        ]
        calls, normal = self._stream(Glm47ToolParser(), chunks, tools)

        assert "I'll create a task." in normal
        names = [c.name for c in calls if c.name]
        assert names == ["create_task"]
        params = json.loads("".join(c.parameters for c in calls
                                    if c.parameters))
        assert params == {"title": "Go to Beijing", "location": "San Francisco"}

    def test_mtp_noarg_and_multiple_calls(self):
        """No-arg call followed by regular call: state must reset cleanly."""
        tools = [
            self._tool("list_files", {}),
            self._tool("get_weather", {"city": {
                "type": "string"
            }}),
        ]
        chunks = [
            "<tool_call>list_files</tool_call>",
            "<tool_call>get_weather<arg_key>city</arg_key>"
            "<arg_value>Beijing</arg_value></tool_call>",
        ]
        calls, _ = self._stream(Glm47ToolParser(), chunks, tools)

        names = [c.name for c in calls if c.name]
        assert names == ["list_files", "get_weather"]

        empty_calls = [c for c in calls if c.parameters == "{}"]
        assert len(empty_calls) <= 1, \
            "No-arg function should emit at most one '{}'"

        weather_params = "".join(c.parameters for c in calls
                                 if c.parameters and c.tool_index == 1)
        assert json.loads(weather_params) == {"city": "Beijing"}

    def test_mtp_number_and_complex_json(self):
        """Numbers preserved as numbers; JSON array reassembled across splits."""
        tools = [
            self._tool(
                "create_todos",
                {
                    "priority": {
                        "type": "number"
                    },
                    "count": {
                        "type": "integer"
                    },
                    "items": {
                        "type": "array"
                    },
                },
            )
        ]
        chunks = [
            "<tool_call>create_todos",
            "<arg_key>priority</arg_key><arg_value>5.5</arg_value>",
            "<arg_key>count</arg_key><arg_value>10</arg_value>",
            '<arg_key>items</arg_key><arg_value>[{"description',
            '": "Test',
            'Todo 1"}, {"description": "TestTodo 2"}]</arg_value></tool_call>',
        ]
        calls, _ = self._stream(Glm47ToolParser(), chunks, tools)

        names = [c.name for c in calls if c.name]
        assert names == ["create_todos"]

        params = json.loads("".join(c.parameters for c in calls
                                    if c.parameters))
        assert params["priority"] == 5.5
        assert isinstance(params["priority"], (int, float))
        assert params["count"] == 10
        assert isinstance(params["count"], int)
        assert isinstance(params["items"], list)
        assert len(params["items"]) == 2
        assert params["items"][0]["description"] == "TestTodo 1"
        assert params["items"][1]["description"] == "TestTodo 2"

    def test_array_argument_with_escaped_json(self):
        r"""Arrays with escaped quotes, Windows paths, literal \n."""
        tools = [self._tool("todo_write", {"todos": {"type": "array"}})]
        parser = Glm47ToolParser()

        text = ('<tool_call>todo_write<arg_key>todos</arg_key><arg_value>'
                '[{"id": "1", "task": "Check file at C:\\\\Users\\\\test.txt", '
                '"status": "pending"}]'
                '</arg_value></tool_call>')
        result = parser.detect_and_parse(text, tools)
        params = json.loads(result.calls[0].parameters)
        assert params["todos"][0]["task"] == r"Check file at C:\Users\test.txt"

        parser = Glm47ToolParser()
        text = ('<tool_call>todo_write<arg_key>todos</arg_key><arg_value>'
                '[{"id": "1", "task": "Print \\\\n to see newline",'
                '"status": "pending"}]'
                '</arg_value></tool_call>')
        result = parser.detect_and_parse(text, tools)
        params = json.loads(result.calls[0].parameters)
        assert params["todos"][0]["task"] == r"Print \n to see newline"

    def test_boundary_param_value_extreme_split(self):
        """Worst-case: one character per chunk."""
        tools = [self._tool("search", {"query": {"type": "string"}})]
        chunks = [
            "<tool_call>search<arg_key>query</arg_key><arg_value>N",
            "e",
            "w ",
            "Y",
            "o",
            "rk</arg_value></tool_call>",
        ]
        calls, _ = self._stream(Glm47ToolParser(), chunks, tools)
        params = json.loads("".join(c.parameters for c in calls
                                    if c.parameters))
        assert params == {"query": "New York"}

    def test_boundary_empty_param_value(self):
        """Empty string values are preserved."""
        tools = [
            self._tool(
                "create_note",
                {
                    "title": {
                        "type": "string"
                    },
                    "content": {
                        "type": "string"
                    },
                },
            )
        ]
        text = ("<tool_call>create_note"
                "<arg_key>title</arg_key><arg_value>Test</arg_value>"
                "<arg_key>content</arg_key><arg_value></arg_value>"
                "</tool_call>")
        result = Glm47ToolParser().detect_and_parse(text, tools)
        params = json.loads(result.calls[0].parameters)
        assert params == {"title": "Test", "content": ""}

    def test_boundary_json_empty_structures(self):
        """Empty {} and [] as argument values shouldn't collide with no-arg '{}'."""
        tools = [
            self._tool(
                "create_structure",
                {
                    "empty_obj": {
                        "type": "object"
                    },
                    "empty_arr": {
                        "type": "array"
                    },
                },
            )
        ]
        text = ("<tool_call>create_structure"
                "<arg_key>empty_obj</arg_key><arg_value>{}</arg_value>"
                "<arg_key>empty_arr</arg_key><arg_value>[]</arg_value>"
                "</tool_call>")
        result = Glm47ToolParser().detect_and_parse(text, tools)
        params = json.loads(result.calls[0].parameters)
        assert params == {"empty_obj": {}, "empty_arr": []}

    def test_boundary_number_edge_values(self):
        """Zero, negative, scientific notation preserved as numbers."""
        tools = [
            self._tool(
                "calculate",
                {
                    "zero": {
                        "type": "number"
                    },
                    "negative": {
                        "type": "number"
                    },
                    "large": {
                        "type": "number"
                    },
                },
            )
        ]
        text = ("<tool_call>calculate"
                "<arg_key>zero</arg_key><arg_value>0</arg_value>"
                "<arg_key>negative</arg_key><arg_value>-42.5</arg_value>"
                "<arg_key>large</arg_key><arg_value>1e10</arg_value>"
                "</tool_call>")
        result = Glm47ToolParser().detect_and_parse(text, tools)
        params = json.loads(result.calls[0].parameters)
        assert params["zero"] == 0
        assert params["negative"] == -42.5
        assert params["large"] == 1e10

    def test_boundary_type_string_with_numeric_content(self):
        """Schema says string -> numeric-looking content stays string."""
        tools = [
            self._tool(
                "store_data",
                {
                    "id": {
                        "type": "string"
                    },
                    "code": {
                        "type": "string"
                    },
                },
            )
        ]
        text = ("<tool_call>store_data"
                "<arg_key>id</arg_key><arg_value>12345</arg_value>"
                "<arg_key>code</arg_key><arg_value>67.89</arg_value>"
                "</tool_call>")
        result = Glm47ToolParser().detect_and_parse(text, tools)
        params = json.loads(result.calls[0].parameters)
        assert isinstance(params["id"], str) and params["id"] == "12345"
        assert isinstance(params["code"], str) and params["code"] == "67.89"

    def test_error_undefined_tool(self, sample_tools):
        """Undefined tool names parse cleanly with tool_index=-1.

        TRT-LLM base behavior: warn + emit, unlike sglang which drops them.
        """
        text = ("<tool_call>nonexistent_function"
                "<arg_key>param</arg_key><arg_value>value</arg_value>"
                "</tool_call>")
        result = Glm47ToolParser().detect_and_parse(text, sample_tools)
        assert len(result.calls) == 1
        assert result.calls[0].name == "nonexistent_function"
        assert result.calls[0].tool_index == -1
        assert json.loads(result.calls[0].parameters) == {"param": "value"}

    def test_error_incomplete_buffer_at_end(self, sample_tools):
        """Stream ends mid-parse: no exception, returns a valid result."""
        parser = Glm47ToolParser()
        result = parser.parse_streaming_increment(
            "<tool_call>get_weather<arg_key>location</arg_key>"
            "<arg_value>Beijing", sample_tools)
        assert isinstance(result, StreamingParseResult)


class TestGlm47ToolParserFactory:
    """Test that GLM-4.7 parser is registered in the factory."""

    def test_glm47_registered(self):
        """Test that glm47 parser is registered in factory."""
        from tensorrt_llm.serve.parsers.tool.tool_parser_factory import \
            ToolParserFactory
        assert "glm47" in ToolParserFactory.parsers

    def test_create_glm47_parser(self):
        """Test creating glm47 parser via factory."""
        from tensorrt_llm.serve.parsers.tool.tool_parser_factory import \
            ToolParserFactory
        parser = ToolParserFactory.create_tool_parser("glm47")
        assert isinstance(parser, Glm47ToolParser)


# ============================================================================
# PoolsideV1ToolParser Tests
# ============================================================================


class TestPoolsideV1ToolParser(BaseToolParserTestClass):
    """Test suite for Poolside Laguna v1 tool calls."""

    def make_parser(self):
        return PoolsideV1ToolParser()

    def make_tool_parser_test_cases(self):
        return ToolParserTestCases(
            has_tool_call_true=("Some text <tool_call>get_weather\n"
                                "<arg_key>location</arg_key>\n"
                                "<arg_value>NYC</arg_value>\n"
                                "</tool_call>"),
            detect_and_parse_single_tool=(
                ("Normal text\n"
                 "<tool_call>get_weather\n"
                 "<arg_key>location</arg_key>\n"
                 "<arg_value>NYC</arg_value>\n"
                 "</tool_call>"),
                "Normal text",
                "get_weather",
                {
                    "location": "NYC"
                },
            ),
            detect_and_parse_multiple_tools=(
                ("<tool_call>get_weather\n"
                 "<arg_key>location</arg_key>\n"
                 "<arg_value>LA</arg_value>\n"
                 "</tool_call>\n"
                 "<tool_call>search_web\n"
                 "<arg_key>query</arg_key>\n"
                 "<arg_value>AI</arg_value>\n"
                 "</tool_call>"),
                ("get_weather", "search_web"),
            ),
            detect_and_parse_malformed_tool=("<tool_call>get_weather\n"
                                             "<arg_key>location</arg_key>\n"
                                             "<arg_value>NYC</arg_value>"),
            detect_and_parse_with_parameters_key=(
                ("<tool_call>search_web\n"
                 "<arg_key>query</arg_key>\n"
                 "<arg_value>test</arg_value>\n"
                 "</tool_call>"),
                "search_web",
                {
                    "query": "test"
                },
            ),
            parse_streaming_increment_partial_bot_token="<tool",
            undefined_tool=("<tool_call>undefined_func\n"
                            "<arg_key>arg</arg_key>\n"
                            "<arg_value>value</arg_value>\n"
                            "</tool_call>"),
        )

    def test_initialization(self, parser):
        assert parser.bot_token == "<tool_call>"
        assert parser.eot_token == "</tool_call>"
        assert parser.supports_structural_tag() is False

    def test_no_newline_format(self, sample_tools, parser):
        text = ("<tool_call>get_weather"
                "<arg_key>location</arg_key>"
                "<arg_value>Tokyo</arg_value>"
                "</tool_call>")

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert json.loads(result.calls[0].parameters) == {"location": "Tokyo"}

    def test_zero_arg_tool_call(self, parser):
        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="get_time",
                    description="Get current time",
                    parameters={
                        "type": "object",
                        "properties": {},
                    },
                ),
            )
        ]
        text = "<tool_call>get_time</tool_call>"

        result = parser.detect_and_parse(text, tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "get_time"
        assert json.loads(result.calls[0].parameters) == {}

    def test_detect_and_parse_preserves_suffix(self, sample_tools, parser):
        text = ("prefix "
                "<tool_call>get_weather\n"
                "<arg_key>location</arg_key>\n"
                "<arg_value>NYC</arg_value>\n"
                "</tool_call>"
                " suffix")

        result = parser.detect_and_parse(text, sample_tools)

        assert "prefix" in result.normal_text
        assert "suffix" in result.normal_text
        assert len(result.calls) == 1

    def test_detect_and_parse_allows_end_tag_text_in_string_arg(
            self, sample_tools, parser):
        text = ("<tool_call>search_web\n"
                "<arg_key>query</arg_key>\n"
                "<arg_value>literal </tool_call> marker</arg_value>\n"
                "</tool_call>")

        result = parser.detect_and_parse(text, sample_tools)

        assert result.normal_text == ""
        assert len(result.calls) == 1
        assert result.calls[0].name == "search_web"
        assert json.loads(result.calls[0].parameters) == {
            "query": "literal </tool_call> marker"
        }

    def test_schema_aware_argument_coercion(self, parser):
        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="set_values",
                    description="Set typed values",
                    parameters={
                        "type": "object",
                        "properties": {
                            "string_value": {
                                "type": "string"
                            },
                            "integer_value": {
                                "type": "integer"
                            },
                            "number_value": {
                                "type": "number"
                            },
                            "boolean_value": {
                                "type": "boolean"
                            },
                            "array_value": {
                                "type": "array"
                            },
                            "object_value": {
                                "type": "object"
                            },
                        },
                    },
                ),
            )
        ]
        text = ("<tool_call>set_values\n"
                "<arg_key>string_value</arg_key>\n"
                "<arg_value>true</arg_value>\n"
                "<arg_key>integer_value</arg_key>\n"
                "<arg_value>42</arg_value>\n"
                "<arg_key>number_value</arg_key>\n"
                "<arg_value>3.5</arg_value>\n"
                "<arg_key>boolean_value</arg_key>\n"
                "<arg_value>true</arg_value>\n"
                "<arg_key>array_value</arg_key>\n"
                "<arg_value>[1, 2]</arg_value>\n"
                "<arg_key>object_value</arg_key>\n"
                '<arg_value>{"k": 1}</arg_value>\n'
                "</tool_call>")

        result = parser.detect_and_parse(text, tools)
        params = json.loads(result.calls[0].parameters)

        assert params == {
            "string_value": "true",
            "integer_value": 42,
            "number_value": 3.5,
            "boolean_value": True,
            "array_value": [1, 2],
            "object_value": {
                "k": 1
            },
        }

    @pytest.mark.parametrize("raw, arg_type, expected", [
        ("1e999", "integer", "1e999"),
        ("-Infinity", "integer", "-Infinity"),
        ("NaN", "integer", "NaN"),
        ("1e999", "number", "1e999"),
        ("NaN", "number", "NaN"),
        ("1.e999", "number", "1.e999"),
        ("9" * 400, "number", int("9" * 400)),
        ("[1e999]", "array", "[1e999]"),
        ("[" * 100000 + "]" * 100000, "array", "[" * 100000 + "]" * 100000),
    ],
                             ids=[
                                 "integer-1e999", "integer--Infinity",
                                 "integer-NaN", "number-1e999", "number-NaN",
                                 "number-1.e999", "number-400_digits",
                                 "array-1e999", "array-deeply_nested"
                             ])
    @pytest.mark.parametrize("streaming", [False, True])
    def test_values_without_strict_json_keep_text(self, parser, raw, arg_type,
                                                  expected, streaming):
        """Values that overflow, nest too deeply or are NaN keep their text."""
        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="f",
                    parameters={
                        "type": "object",
                        "properties": {
                            "v": {
                                "type": arg_type
                            }
                        },
                    },
                ),
            )
        ]
        text = f"<tool_call>f\n<arg_key>v</arg_key>\n<arg_value>{raw}</arg_value>\n</tool_call>"

        if streaming:
            calls = parser.parse_streaming_increment(text, tools).calls
        else:
            calls = parser.detect_and_parse(text, tools).calls

        def reject_constant(name):
            raise ValueError(f"{name} is not strict JSON")

        assert json.loads(calls[-1].parameters,
                          parse_constant=reject_constant) == {
                              "v": expected
                          }

    def test_parse_streaming_increment_split_tags(self, sample_tools, parser):
        result = parser.parse_streaming_increment("<tool", sample_tools)
        assert result.normal_text == ""
        assert len(result.calls) == 0

        result = parser.parse_streaming_increment("_call>get_weather\n<arg",
                                                  sample_tools)
        assert result.normal_text == ""
        assert len(result.calls) == 0

        result = parser.parse_streaming_increment(
            "_key>location</arg_key>"
            "<arg_value>SF</arg_value>"
            "</tool_call>", sample_tools)
        assert len(result.calls) == 2
        assert result.calls[0].tool_index == 0
        assert result.calls[0].name == "get_weather"
        assert result.calls[0].parameters == ""
        assert result.calls[1].tool_index == 0
        assert json.loads(result.calls[1].parameters) == {"location": "SF"}

    def test_parse_streaming_increment_buffers_truncated_tool_call(
            self, sample_tools, parser):
        result = parser.parse_streaming_increment(
            "<tool_call>get_weather\n"
            "<arg_key>location</arg_key>\n"
            "<arg_value>SF",
            sample_tools,
        )

        assert result.normal_text == ""
        assert len(result.calls) == 0

    def test_parse_streaming_increment_allows_end_tag_text_in_string_arg(
            self, sample_tools, parser):
        result = parser.parse_streaming_increment(
            "<tool_call>search_web\n"
            "<arg_key>query</arg_key>\n"
            "<arg_value>literal </tool_call> marker</arg_value>\n"
            "</tool_call>",
            sample_tools,
        )

        assert len(result.calls) == 2
        assert result.calls[0].tool_index == 0
        assert result.calls[0].name == "search_web"
        assert result.calls[0].parameters == ""
        assert result.calls[1].tool_index == 0
        assert json.loads(result.calls[1].parameters) == {
            "query": "literal </tool_call> marker"
        }

    def test_parse_streaming_increment_multiple_tools(self, sample_tools,
                                                      parser):
        result = parser.parse_streaming_increment(
            "<tool_call>get_weather\n"
            "<arg_key>location</arg_key>\n"
            "<arg_value>NYC</arg_value>\n"
            "</tool_call>"
            "<tool_call>search_web\n"
            "<arg_key>query</arg_key>\n"
            "<arg_value>AI</arg_value>\n"
            "</tool_call>",
            sample_tools,
        )

        assert [call.name for call in result.calls if call.name] == [
            "get_weather",
            "search_web",
        ]
        assert [call.tool_index for call in result.calls if call.name] == [0, 1]
        params = [
            json.loads(call.parameters) for call in result.calls
            if call.parameters
        ]
        assert params == [{"location": "NYC"}, {"query": "AI"}]


class TestPoolsideV1ToolParserFactory:
    """Test that Poolside v1 parser is registered in the factory."""

    def test_poolside_v1_registered(self):
        from tensorrt_llm.serve.parsers.tool.tool_parser_factory import \
            ToolParserFactory
        assert "poolside_v1" in ToolParserFactory.parsers

    def test_create_poolside_v1_parser(self):
        from tensorrt_llm.serve.parsers.tool.tool_parser_factory import \
            ToolParserFactory
        parser = ToolParserFactory.create_tool_parser("poolside_v1")
        assert isinstance(parser, PoolsideV1ToolParser)

    def test_laguna_model_type_mapping(self):
        from tensorrt_llm.serve.parsers.tool.tool_parser_factory import \
            MODEL_TYPE_TO_TOOL_PARSER
        assert MODEL_TYPE_TO_TOOL_PARSER["laguna"] == "poolside_v1"

    def test_auto_detect_laguna(self, tmp_path):
        from tensorrt_llm.serve.parsers.tool.tool_parser_factory import \
            resolve_auto_tool_parser
        model_dir = tmp_path / "Laguna"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps({"model_type": "laguna"}))

        assert resolve_auto_tool_parser(str(model_dir)) == "poolside_v1"


# ============================================================================
# Nemotron Shortcut Parser Tests
# ============================================================================


class TestNemotronShortcutToolParserFactory:
    """Test automatic parser selection for Nemotron shortcut checkpoints."""

    @pytest.mark.parametrize("model_type", ["nemotron4", "nemotron4_text"])
    def test_auto_detect_nemotron_shortcut(self, tmp_path, model_type):
        """Both Shortcut checkpoint types select the same parser."""
        from tensorrt_llm.serve.parsers.tool.tool_parser_factory import \
            resolve_auto_tool_parser
        (tmp_path / "config.json").write_text(
            json.dumps({"model_type": model_type}))

        assert resolve_auto_tool_parser(str(tmp_path)) == "qwen3_coder"


# ============================================================================
# Integration Tests
# ============================================================================


class TestToolParserIntegration:
    """Integration tests for tool parsers."""

    def test_qwen3_5_reasoning_plus_qwen3_tool_parser_bare_json_pipeline(
            self, sample_tools):
        r"""NVBug 6240584: end-to-end reasoning + tool parser pipeline.

        Reproduces the exact scenario from the bug report: the Qwen3.6 FP8
        chat template pre-injects `<think>\n` into the assistant prompt
        prefix, so the model output starts *inside* the reasoning block
        with no opening `<think>` tag. Content up to `</think>` is the
        reasoning, and what follows is a bare JSON tool call (no
        `<tool_call>` wrapper). The `qwen3_5` reasoning parser (registered
        with `reasoning_at_start=True`) strips the thinking block, then
        the `qwen3` tool parser must recover the tool call so
        `args.has_tool_call[0]` is True and downstream logic sets
        `finish_reason="tool_calls"` (see chat_response_post_processor).
        """
        from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest
        from tensorrt_llm.serve.postprocess_handlers import (
            ChatPostprocArgs, apply_reasoning_parser, apply_tool_parser)

        # Bug-report input: reasoning content (no leading `<think>` — the
        # chat template already injected it into the prompt prefix) followed
        # by a bare JSON tool call.
        text = ('Reasoning here.</think>\n'
                '{"name":"get_weather","arguments":{"city":"Paris"}}')

        # Build a minimal request so we can construct ChatPostprocArgs.
        req = ChatCompletionRequest(
            model="Qwen/Qwen3.6-27B-FP8",
            messages=[{
                "role": "user",
                "content": "What is the weather in Paris?"
            }],
            tools=sample_tools,
        )
        args = ChatPostprocArgs.from_request(req)
        args.reasoning_parser = "qwen3_5"
        args.tool_parser = "qwen3"

        # Non-streaming path.
        content, reasoning_content = apply_reasoning_parser(args,
                                                            output_index=0,
                                                            text=text,
                                                            streaming=False)
        assert reasoning_content == "Reasoning here."
        # The reasoning parser strips `<think>...</think>` — the remaining
        # content is the bare JSON, possibly with a leading newline.
        assert '"name":"get_weather"' in content

        normal_text, calls = apply_tool_parser(args,
                                               output_index=0,
                                               text=content,
                                               streaming=False)

        assert len(calls) == 1
        assert calls[0].name == "get_weather"
        assert json.loads(calls[0].parameters) == {"city": "Paris"}
        # Downstream (chat_response_post_processor) checks this flag to flip
        # finish_reason from "stop" to "tool_calls".
        assert args.has_tool_call.get(0) is True
        # And no bare JSON leaks into the visible content.
        assert normal_text == ""

    def test_qwen3_5_reasoning_plus_qwen3_tool_parser_bare_json_streaming(
            self, sample_tools):
        r"""NVBug 6240584: streaming variant of reasoning+tool parser pipeline.

        The bug most commonly reproduces on streamed chat completions —
        the model emits tokens one at a time and the OpenAI server relies
        on the tool parser to flip `finish_reason` to `tool_calls` before
        the stream ends. Feed the same reasoning + bare-JSON payload
        through `apply_reasoning_parser` / `apply_tool_parser` with
        `streaming=True` in small chunks and assert:
          - `args.has_tool_call[0]` is True at end-of-stream,
          - the accumulated tool-call name/arguments are correct,
          - the bare JSON never leaks into visible content.
        """
        from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest
        from tensorrt_llm.serve.postprocess_handlers import (
            ChatPostprocArgs, apply_reasoning_parser, apply_tool_parser)

        text = ('Reasoning here.</think>\n'
                '{"name":"get_weather","arguments":{"city":"Paris"}}')

        # Chunk the input to force the streaming state machines to buffer
        # across boundaries. The split intentionally lands inside both the
        # `</think>` tag and the JSON payload.
        chunks = [
            'Reasoning ',
            'here.</thi',
            'nk>\n{"name":"get_',
            'weather","arguments":',
            '{"city":"Pa',
            'ris"}}',
        ]

        req = ChatCompletionRequest(
            model="Qwen/Qwen3.6-27B-FP8",
            messages=[{
                "role": "user",
                "content": "What is the weather in Paris?"
            }],
            tools=sample_tools,
        )
        args = ChatPostprocArgs.from_request(req)
        args.reasoning_parser = "qwen3_5"
        args.tool_parser = "qwen3"

        accumulated_content = ""
        accumulated_normal_text = ""
        collected_calls = []

        for chunk in chunks:
            content, _reasoning = apply_reasoning_parser(args,
                                                         output_index=0,
                                                         text=chunk,
                                                         streaming=True)
            accumulated_content += content
            if not content:
                continue
            normal_text, calls = apply_tool_parser(args,
                                                   output_index=0,
                                                   text=content,
                                                   streaming=True)
            if normal_text:
                accumulated_normal_text += normal_text
            collected_calls.extend(calls)

        # The reasoning parser must have stripped everything through the
        # `</think>` tag; the bare JSON survives into content.
        assert '"name":"get_weather"' in accumulated_content

        # The tool parser must have flipped `has_tool_call` before the
        # stream ended — this is the exact condition
        # `chat_response_post_processor` uses to set
        # `finish_reason="tool_calls"`.
        assert args.has_tool_call.get(0) is True

        # We must have received the tool name and its arguments (potentially
        # across multiple streaming increments).
        names = [c.name for c in collected_calls if c.name]
        assert names == ["get_weather"]
        params = "".join(c.parameters for c in collected_calls if c.parameters)
        assert json.loads(params) == {"city": "Paris"}

        # And no visible content is leaked from the bare-JSON payload.
        assert accumulated_normal_text == ""

    def test_end_to_end_single_tool(self, sample_tools):
        """Test end-to-end parsing of a single tool call."""
        parser = Qwen3ToolParser()

        # Simulate streaming
        chunks = [
            "<tool_call>\n", '{"name":"get', '_weather"', ',"arguments":',
            '{"location"', ':"Paris"}}\n', '</tool_call>'
        ]

        results = []
        for chunk in chunks:
            result = parser.parse_streaming_increment(chunk, sample_tools)
            if result.calls or result.normal_text:
                results.append(result)

        # Should have received tool name and arguments
        assert any(r.calls for r in results)

    def test_mixed_content_and_tool_calls(self, sample_tools):
        """Test parsing text that mixes normal content with tool calls."""
        parser = Qwen3ToolParser()

        text = (
            'I will check the weather for you.\n'
            '<tool_call>\n{"name":"get_weather","arguments":{"location":"London"}}\n</tool_call>\n'
            'Let me search that for you.')

        result = parser.detect_and_parse(text, sample_tools)

        assert "I will check the weather for you." in result.normal_text
        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"

    def test_parser_state_reset(self, sample_tools):
        """Test that parser state can be used for multiple requests."""
        parser = Qwen3ToolParser()

        # First request
        result1 = parser.detect_and_parse(
            '<tool_call>\n{"name":"get_weather","arguments":{"location":"NYC"}}\n</tool_call>',
            sample_tools)

        # Reset internal state for new request
        parser2 = Qwen3ToolParser()

        # Second request
        result2 = parser2.detect_and_parse(
            '<tool_call>\n{"name":"search_web","arguments":{"query":"test"}}\n</tool_call>',
            sample_tools)

        assert result1.calls[0].name == "get_weather"
        assert result2.calls[0].name == "search_web"


# ============================================================================
# MiniMaxM2ToolParser Tests
# ============================================================================


class TestMiniMaxM2ToolParser:
    """Test suite for MiniMaxM2ToolParser class."""

    @pytest.fixture
    def parser(self):
        return MiniMaxM2ToolParser()

    def test_initialization(self, parser):
        """Test that MiniMaxM2ToolParser initializes correctly."""
        assert parser.bot_token == "<minimax:tool_call>"
        assert parser.eot_token == "</minimax:tool_call>"

    def test_has_tool_call_true(self, parser):
        """Test has_tool_call returns True when tool call present."""
        text = '<minimax:tool_call><invoke name="get_weather"><parameter name="location">NYC</parameter></invoke></minimax:tool_call>'
        assert parser.has_tool_call(text) is True

    def test_has_tool_call_false(self, parser):
        """Test has_tool_call returns False when no tool call present."""
        text = "Just some regular text without tool calls"
        assert parser.has_tool_call(text) is False

    def test_detect_and_parse_single_tool(self, sample_tools, parser):
        """Test detect_and_parse with a single tool call."""
        text = ('I will check the weather.'
                '<minimax:tool_call>'
                '<invoke name="get_weather">'
                '<parameter name="location">NYC</parameter>'
                '</invoke>'
                '</minimax:tool_call>')

        result = parser.detect_and_parse(text, sample_tools)

        assert "I will check the weather." in result.normal_text
        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        params = json.loads(result.calls[0].parameters)
        assert params == {"location": "NYC"}

    def test_detect_and_parse_multiple_tools(self, sample_tools, parser):
        """Test detect_and_parse with multiple tool calls (parallel)."""
        text = ('<minimax:tool_call>'
                '<invoke name="get_weather">'
                '<parameter name="location">NYC</parameter>'
                '</invoke>'
                '<invoke name="search_web">'
                '<parameter name="query">AI news</parameter>'
                '</invoke>'
                '</minimax:tool_call>')

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 2
        assert result.calls[0].name == "get_weather"
        assert result.calls[1].name == "search_web"
        assert json.loads(result.calls[0].parameters) == {"location": "NYC"}
        assert json.loads(result.calls[1].parameters) == {"query": "AI news"}

    def test_detect_and_parse_no_tool_call(self, sample_tools, parser):
        """Test detect_and_parse with text containing no tool calls."""
        text = "This is just a regular response."

        result = parser.detect_and_parse(text, sample_tools)

        assert result.normal_text == text
        assert len(result.calls) == 0

    def test_detect_and_parse_with_thinking(self, sample_tools, parser):
        """Test detect_and_parse with interleaved thinking content before tool call."""
        text = ('Let me think about this...\n'
                '<minimax:tool_call>'
                '<invoke name="search_web">'
                '<parameter name="query">weather forecast</parameter>'
                '</invoke>'
                '</minimax:tool_call>')

        result = parser.detect_and_parse(text, sample_tools)

        assert "Let me think about this..." in result.normal_text
        assert len(result.calls) == 1
        assert result.calls[0].name == "search_web"

    def test_detect_and_parse_multiple_params(self, sample_tools, parser):
        """Test parsing with multiple parameters."""
        text = ('<minimax:tool_call>'
                '<invoke name="get_weather">'
                '<parameter name="location">Tokyo</parameter>'
                '<parameter name="unit">celsius</parameter>'
                '</invoke>'
                '</minimax:tool_call>')

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 1
        params = json.loads(result.calls[0].parameters)
        assert params == {"location": "Tokyo", "unit": "celsius"}

    def test_detect_and_parse_no_params(self):
        """Test parsing tool call with no parameters."""
        parser = MiniMaxM2ToolParser()
        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="get_time",
                    description="Get current time",
                    parameters={
                        "type": "object",
                        "properties": {},
                    },
                ),
            )
        ]
        text = ('<minimax:tool_call>'
                '<invoke name="get_time">'
                '</invoke>'
                '</minimax:tool_call>')

        result = parser.detect_and_parse(text, tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "get_time"
        assert json.loads(result.calls[0].parameters) == {}

    def test_parse_streaming_increment_normal_text(self, sample_tools, parser):
        """Test streaming parser handles normal text without tool calls."""
        text = "Hello, how can I help?"

        result = parser.parse_streaming_increment(text, sample_tools)

        assert result.normal_text == text
        assert len(result.calls) == 0

    def test_parse_streaming_increment_partial_bot_token(
            self, sample_tools, parser):
        """Test streaming parser buffers partial bot token."""
        result = parser.parse_streaming_increment("<minimax:tool_cal",
                                                  sample_tools)

        assert result.normal_text == ""
        assert len(result.calls) == 0

    def test_parse_streaming_increment_complete_tool(self, sample_tools):
        """Test streaming parser with complete tool call."""
        parser = MiniMaxM2ToolParser()

        # Send the complete tool call
        result = parser.parse_streaming_increment(
            '<minimax:tool_call>'
            '<invoke name="get_weather">'
            '<parameter name="location">NYC</parameter>'
            '</invoke>'
            '</minimax:tool_call>', sample_tools)

        # Should have parsed the tool call
        names = [c.name for c in result.calls if c.name]
        assert "get_weather" in names

    @pytest.mark.parametrize("chunk_size", [1, 4, 9])
    def test_parse_streaming_increment_small_chunks(self, sample_tools,
                                                    chunk_size):
        """Test that small streamed chunks yield the same calls as one-shot parsing."""
        text = ('<minimax:tool_call>\n'
                '<invoke name="get_weather">\n'
                '<parameter name="location">NYC</parameter>\n'
                '<parameter name="unit">celsius</parameter>\n'
                '</invoke>\n'
                '<invoke name="search_web">\n'
                '<parameter name="query">news</parameter>\n'
                '</invoke>\n'
                '</minimax:tool_call>')
        parser = MiniMaxM2ToolParser()
        names = {}
        arguments = {}
        for i in range(0, len(text), chunk_size):
            result = parser.parse_streaming_increment(text[i:i + chunk_size],
                                                      sample_tools)
            for call in result.calls:
                if call.name:
                    names.setdefault(call.tool_index, []).append(call.name)
                arguments[call.tool_index] = (
                    arguments.get(call.tool_index, "") + call.parameters)

        assert names == {0: ["get_weather"], 1: ["search_web"]}
        assert json.loads(arguments[0]) == {
            "location": "NYC",
            "unit": "celsius"
        }
        assert json.loads(arguments[1]) == {"query": "news"}

    def test_supports_structural_tag(self, parser):
        """Test that supports_structural_tag returns False."""
        assert parser.supports_structural_tag() is False

    def test_parse_param_value_string_not_coerced(self):
        """Test that string-typed params are not coerced by json.loads."""
        from tensorrt_llm.serve.parsers.tool.minimax_m2_parser import \
            _parse_param_value

        # Values that json.loads would coerce if not short-circuited.
        assert _parse_param_value("42", "string") == "42"
        assert _parse_param_value("  line  ", "string") == "  line  "
        assert _parse_param_value("NaN", "string") == "NaN"
        assert _parse_param_value("true", "string") == "true"
        assert _parse_param_value("null", "string") == "null"
        assert _parse_param_value('{"k": 1}', "string") == '{"k": 1}'
        assert _parse_param_value("[1,2]", "string") == "[1,2]"
        # Non-string types should still be parsed, excluding non-finite floats.
        assert _parse_param_value("42", "integer") == 42
        assert _parse_param_value("3.14", "number") == 3.14
        assert _parse_param_value("NaN", "number") == "NaN"
        assert _parse_param_value("Infinity", "number") == "Infinity"
        assert _parse_param_value("true", "boolean") is True
        assert _parse_param_value('{"k": 1}', "object") == {"k": 1}

    def test_ref_schema_and_strict_json_and_repeated_param_parity(self):
        """Cover $defs $ref resolution, non-finite numbers, and repeated params."""
        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="compute",
                    description="Compute",
                    parameters={
                        "type": "object",
                        "$defs": {
                            "CodeStr": {
                                "type": "string"
                            }
                        },
                        "properties": {
                            "code": {
                                "$ref": "#/$defs/CodeStr"
                            },
                            "x": {
                                "type": "number"
                            },
                        },
                    },
                ),
            ),
        ]

        def _strict_loads(s: str):

            def _reject(token: str):
                raise ValueError(f"Non-standard JSON constant: {token}")

            return json.loads(s, parse_constant=_reject)

        # $ref into $defs keeps numeric-looking value and indentation as string,
        # and non-finite numeric arg followed by a valid call both emit strict JSON.
        text = ('<minimax:tool_call>'
                '<invoke name="compute">'
                '<parameter name="code">  42</parameter>'
                '<parameter name="x">NaN</parameter>'
                '</invoke>'
                '<invoke name="compute">'
                '<parameter name="x">3.5</parameter>'
                '</invoke>'
                '</minimax:tool_call>')
        one_shot = MiniMaxM2ToolParser().detect_and_parse(text, tools)
        assert len(one_shot.calls) == 2
        assert _strict_loads(one_shot.calls[0].parameters) == {
            "code": "  42",
            "x": "NaN",
        }
        assert _strict_loads(one_shot.calls[1].parameters) == {"x": 3.5}

        def _streamed_strict(chunks: list[str]) -> list[tuple[str, dict]]:
            parser = MiniMaxM2ToolParser()
            acc: dict[int, list[str]] = {}
            names: dict[int, str] = {}
            for chunk in chunks:
                res = parser.parse_streaming_increment(chunk, tools)
                for call in res.calls:
                    if call.name:
                        names[call.tool_index] = call.name
                    if call.parameters:
                        acc.setdefault(call.tool_index,
                                       []).append(call.parameters)
            return [(names[i], _strict_loads("".join(acc.get(i, []))))
                    for i in sorted(names)]

        streamed = _streamed_strict([text[:45], text[45:]])
        assert streamed == [
            ("compute", {
                "code": "  42",
                "x": "NaN"
            }),
            ("compute", {
                "x": 3.5
            }),
        ]

        # Repeated parameter split across streaming increments matches one-shot.
        dup_chunks = [
            '<minimax:tool_call><invoke name="compute">'
            '<parameter name="x">1</parameter>',
            '<parameter name="x">2</parameter></invoke></minimax:tool_call>',
        ]
        dup_text = "".join(dup_chunks)
        dup_whole = _whole_calls(MiniMaxM2ToolParser(), dup_text, tools)
        dup_streamed = _streamed_calls(MiniMaxM2ToolParser(), dup_chunks, tools)
        assert dup_streamed == dup_whole == [("compute", {"x": 1})]
        assert _streamed_strict(dup_chunks) == [("compute", {"x": 1})]

    def test_detect_and_parse_preserves_suffix(self, sample_tools):
        """Test that text after </minimax:tool_call> is preserved."""
        parser = MiniMaxM2ToolParser()
        text = ('prefix text'
                '<minimax:tool_call>'
                '<invoke name="get_weather">'
                '<parameter name="location">NYC</parameter>'
                '</invoke>'
                '</minimax:tool_call>'
                ' suffix text')

        result = parser.detect_and_parse(text, sample_tools)

        assert "prefix text" in result.normal_text
        assert "suffix text" in result.normal_text
        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"

    def test_streaming_preserves_prefix_in_same_chunk(self, sample_tools):
        """Test streaming returns prefix when it arrives with the tool token."""
        parser = MiniMaxM2ToolParser()
        result = parser.parse_streaming_increment(
            'Hello! <minimax:tool_call>'
            '<invoke name="get_weather">'
            '<parameter name="location">NYC</parameter>'
            '</invoke>'
            '</minimax:tool_call>', sample_tools)

        assert "Hello!" in result.normal_text
        names = [c.name for c in result.calls if c.name]
        assert "get_weather" in names

    def test_streaming_prefix_in_same_chunk_not_repeated(self, sample_tools):
        """Test text sent with the tool token is streamed only once."""
        parser = MiniMaxM2ToolParser()
        chunks = [
            "I'll check the weather in Paris for you.<minimax:tool_call>",
            '<invoke name="get_weather">',
            '<parameter name="location">Paris</parameter>',
            '</invoke>',
            '</minimax:tool_call>',
        ]
        normal_text = ""
        names = []
        for chunk in chunks:
            result = parser.parse_streaming_increment(chunk, sample_tools)
            normal_text += result.normal_text
            names += [c.name for c in result.calls if c.name]

        assert normal_text == "I'll check the weather in Paris for you."
        assert names == ["get_weather"]


# ============================================================================
# Reasoning Parser Tests for Interleaved Thinking
# ============================================================================


class TestInterleavedThinkingReasoningParsers:
    """Test reasoning parsers used for interleaved thinking models."""

    def test_minimax_m2_reasoning_parser_registered(self):
        """Test that minimax_m2 reasoning parser is registered."""
        from tensorrt_llm.llmapi.reasoning import ReasoningParserFactory
        assert "minimax_m2" in ReasoningParserFactory.keys()

    def test_minimax_m2_append_think_reasoning_parser_registered(self):
        """Test that minimax_m2_append_think reasoning parser is registered."""
        from tensorrt_llm.llmapi.reasoning import ReasoningParserFactory
        assert "minimax_m2_append_think" in ReasoningParserFactory.keys()

    def test_minimax_m2_parser_handles_think_tags(self):
        """Test MiniMax-M2 reasoning parser correctly extracts thinking content."""
        from tensorrt_llm.llmapi.reasoning import ReasoningParserFactory
        parser = ReasoningParserFactory.create_reasoning_parser("minimax_m2")

        text = "Let me reason about this...</think>Here is the answer."
        result = parser.parse(text)

        assert result.reasoning_content == "Let me reason about this..."
        assert result.content == "Here is the answer."

    def test_interleaved_thinking_minimax_with_tool_call(self):
        """Test MiniMax-M2 reasoning + tool parsing pipeline."""
        from tensorrt_llm.llmapi.reasoning import ReasoningParserFactory

        parser = ReasoningParserFactory.create_reasoning_parser(
            "minimax_m2_append_think")
        text = ("Let me search for the latest news.</think>"
                '<minimax:tool_call>'
                '<invoke name="search_web">'
                '<parameter name="query">latest AI news</parameter>'
                '</invoke>'
                '</minimax:tool_call>')

        result = parser.parse(text)

        assert result.reasoning_content == "Let me search for the latest news."
        assert "<minimax:tool_call>" in result.content

        # Tool parser processes the content
        tool_parser = MiniMaxM2ToolParser()
        tool_result = tool_parser.detect_and_parse(result.content, [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="search_web",
                    description="Search",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string"
                            },
                        },
                    },
                ),
            )
        ])
        assert len(tool_result.calls) == 1
        assert tool_result.calls[0].name == "search_web"


# ============================================================================
# Gemma4 Tool Parser Tests
# ============================================================================

# Gemma4 helpers


def _g4_tc(func_name: str, args_str: str) -> str:
    """Build a Gemma4 tool call string."""
    return (f'{BOT_TOKEN}{CALL_PREFIX}{func_name}'
            f'{{{args_str}}}{EOT_TOKEN}')


def _g4_s(val: str) -> str:
    """Wrap a string value in Gemma4 string delimiters."""
    return f'{STRING_DELIM}{val}{STRING_DELIM}'


class TestGemma4ParsingHelpers:
    """Tests for low-level Gemma4 format parsing functions."""

    @pytest.mark.parametrize(
        "text,start,expected",
        [
            ("{hello}", 0, 6),
            ("{a:{b:1}}", 0, 8),
            # Brace inside a string-delim'd value is ignored.
            ('{key:' + STRING_DELIM + 'v{al}' + STRING_DELIM + '}', 0,
             len('{key:' + STRING_DELIM + 'v{al}' + STRING_DELIM + '}') - 1),
            # No matching closer => -1.
            ("{incomplete", 0, -1),
        ],
        ids=["simple", "nested", "string_delim", "unmatched"],
    )
    def test_find_matching_brace(self, text, start, expected):
        assert _find_matching_brace(text, start) == expected

    @pytest.mark.parametrize(
        "raw,expected",
        [
            (STRING_DELIM + "hello" + STRING_DELIM, "hello"),
            ("42", 42),
            ("3.14", 3.14),
            ("true", True),
            ("false", False),
            ("null", None),
        ],
        ids=["string", "int", "float", "bool_true", "bool_false", "null"],
    )
    def test_parse_value(self, raw, expected):
        assert _parse_gemma4_value(raw) == expected

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("[]", []),
            (f'[{_g4_s("a")},{_g4_s("b")}]', ["a", "b"]),
            (f'[{_g4_s("hello")},42,true]', ["hello", 42, True]),
            (
                f'[{{name:{_g4_s("Alice")}}},{{name:{_g4_s("Bob")}}}]',
                [{
                    "name": "Alice"
                }, {
                    "name": "Bob"
                }],
            ),
        ],
        ids=["empty", "strings", "mixed_types", "nested_objects"],
    )
    def test_parse_array(self, raw, expected):
        assert _parse_gemma4_array(raw) == expected

    @pytest.mark.parametrize(
        "raw,expected",
        [
            (f'location:{_g4_s("Tokyo")}', {
                "location": "Tokyo"
            }),
            (
                f'location:{_g4_s("Tokyo")},unit:{_g4_s("celsius")}',
                {
                    "location": "Tokyo",
                    "unit": "celsius"
                },
            ),
            (
                f'name:{_g4_s("test")},count:42,active:true',
                {
                    "name": "test",
                    "count": 42,
                    "active": True
                },
            ),
            (
                f'loc:{{city:{_g4_s("Tokyo")},country:{_g4_s("Japan")}}}',
                {
                    "loc": {
                        "city": "Tokyo",
                        "country": "Japan"
                    }
                },
            ),
            (f'tags:[{_g4_s("a")},{_g4_s("b")}]', {
                "tags": ["a", "b"]
            }),
            ("", {}),
            # Strings carrying : or { must not be parsed as separators / braces.
            (f'url:{_g4_s("http://example.com:8080")}', {
                "url": "http://example.com:8080"
            }),
            ('tpl:' + _g4_s('Hello {name}'), {
                "tpl": "Hello {name}"
            }),
        ],
        ids=[
            "single_string",
            "multiple_values",
            "mixed_types",
            "nested_object",
            "with_array",
            "empty",
            "string_with_colon",
            "string_with_braces",
        ],
    )
    def test_parse_args(self, raw, expected):
        assert _parse_gemma4_args(raw) == expected

    def test_extract_tool_calls_single(self):
        text = _g4_tc("get_weather", f'location:{_g4_s("Tokyo")}')
        calls = _extract_tool_calls(text)
        assert len(calls) == 1
        assert calls[0][0] == "get_weather"

    def test_extract_tool_calls_multiple(self):
        text = (_g4_tc("get_weather", f'location:{_g4_s("Tokyo")}') +
                _g4_tc("search_web", f'query:{_g4_s("AI")}'))
        calls = _extract_tool_calls(text)
        assert len(calls) == 2
        assert calls[0][0] == "get_weather"
        assert calls[1][0] == "search_web"

    def test_extract_tool_calls_none(self):
        assert _extract_tool_calls("regular text") == []

    def test_extract_tool_calls_incomplete(self):
        # Missing EOT_TOKEN — must yield no calls.
        text = (f'{BOT_TOKEN}{CALL_PREFIX}'
                f'func{{arg:{_g4_s("val")}}}')
        assert _extract_tool_calls(text) == []


class TestGemma4ToolParser(BaseToolParserTestClass):
    """Test suite for Gemma4ToolParser class."""

    def make_parser(self):
        return Gemma4ToolParser()

    def make_tool_parser_test_cases(self):
        single_text = _g4_tc("get_weather", f'location:{_g4_s("NYC")}')
        single_expected_normal = ""
        single_expected_name = "get_weather"
        single_expected_params = {"location": "NYC"}

        multiple_text = (_g4_tc("get_weather", f'location:{_g4_s("LA")}') +
                         _g4_tc("search_web", f'query:{_g4_s("AI")}'))
        multiple_names = ("get_weather", "search_web")

        # Malformed: missing call: prefix, so no function name is found
        malformed_text = (f'{BOT_TOKEN}'
                          f'MALFORMED_NO_CALL_PREFIX{EOT_TOKEN}')

        with_parameters_text = _g4_tc("search_web", f'query:{_g4_s("test")}')
        with_parameters_name = "search_web"
        with_parameters_params = {"query": "test"}

        partial_bot_token = "<|tool"

        undefined_tool_text = _g4_tc("undefined_func", f'arg:{_g4_s("val")}')

        return ToolParserTestCases(
            has_tool_call_true=(
                f'Text {BOT_TOKEN}{CALL_PREFIX}'
                f'get_weather{{loc:{_g4_s("NYC")}}}{EOT_TOKEN}'),
            detect_and_parse_single_tool=(
                single_text,
                single_expected_normal,
                single_expected_name,
                single_expected_params,
            ),
            detect_and_parse_multiple_tools=(multiple_text, multiple_names),
            detect_and_parse_malformed_tool=malformed_text,
            detect_and_parse_with_parameters_key=(
                with_parameters_text,
                with_parameters_name,
                with_parameters_params,
            ),
            parse_streaming_increment_partial_bot_token=partial_bot_token,
            undefined_tool=undefined_tool_text,
        )

    def test_initialization(self, parser):
        assert parser.bot_token == BOT_TOKEN
        assert parser.eot_token == EOT_TOKEN
        assert parser.needs_raw_special_tokens is True

    def test_detect_and_parse_with_text_before(self, sample_tools, parser):
        text = ("Let me check. " +
                _g4_tc("get_weather", f'location:{_g4_s("NYC")}'))
        result = parser.detect_and_parse(text, sample_tools)
        assert result.normal_text == "Let me check."
        assert len(result.calls) == 1

    def test_detect_and_parse_multiple_params(self, sample_tools, parser):
        text = _g4_tc("get_weather",
                      f'location:{_g4_s("NYC")},unit:{_g4_s("celsius")}')
        result = parser.detect_and_parse(text, sample_tools)
        assert len(result.calls) == 1
        params = json.loads(result.calls[0].parameters)
        assert params == {"location": "NYC", "unit": "celsius"}

    def test_detect_and_parse_nested_object(self, sample_tools, parser):
        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="create_event",
                    description="Create event",
                    parameters={
                        "type": "object",
                        "properties": {
                            "data": {
                                "type": "object"
                            }
                        },
                    },
                ),
            ),
        ]
        text = _g4_tc("create_event",
                      f'data:{{city:{_g4_s("Tokyo")},pop:1400}}')
        result = parser.detect_and_parse(text, tools)
        params = json.loads(result.calls[0].parameters)
        assert params == {"data": {"city": "Tokyo", "pop": 1400}}

    def test_detect_and_parse_array_param(self, sample_tools, parser):
        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="add_tags",
                    description="Add tags",
                    parameters={
                        "type": "object",
                        "properties": {
                            "tags": {
                                "type": "array",
                                "items": {
                                    "type": "string"
                                },
                            },
                        },
                    },
                ),
            ),
        ]
        text = _g4_tc("add_tags", f'tags:[{_g4_s("py")},{_g4_s("ai")}]')
        result = parser.detect_and_parse(text, tools)
        params = json.loads(result.calls[0].parameters)
        assert params == {"tags": ["py", "ai"]}

    def test_detect_and_parse_empty_args(self, parser):
        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="get_time",
                    description="Get time",
                    parameters={},
                ),
            ),
        ]
        text = _g4_tc("get_time", "")
        result = parser.detect_and_parse(text, tools)
        assert len(result.calls) == 1
        assert json.loads(result.calls[0].parameters) == {}

    @pytest.mark.parametrize("nested", [
        "opts:" + "{a:" * 5000 + "1" + "}" * 5000,
        "tags:" + "[" * 5000 + "]" * 5000,
    ],
                             ids=["object", "array"])
    def test_deeply_nested_arguments_do_not_raise(self, sample_tools, parser,
                                                  nested):
        """Arguments nested deeper than the recursion limit skip that call."""
        text = ("Sure. " + _g4_tc("get_weather", nested) +
                _g4_tc("search_web", f'query:{_g4_s("AI")}'))

        result = parser.detect_and_parse(text, sample_tools)

        assert result.normal_text == "Sure."
        assert [(call.name, json.loads(call.parameters))
                for call in result.calls] == [("search_web", {
                    "query": "AI"
                })]

        streaming = Gemma4ToolParser()
        streamed = {}
        calls = []
        for i in range(0, len(text), 4):
            calls += streaming.parse_streaming_increment(
                text[i:i + 4], sample_tools).calls
        calls += streaming.finish(sample_tools).calls
        assert [call.tool_index for call in calls] == [0]
        assert streaming.current_tool_id == 1
        # Assemble parameter deltas as the streaming client does.
        for call in calls:
            entry = streamed.setdefault(call.tool_index, {})
            if call.name:
                entry["name"] = call.name
            if call.parameters:
                entry["parameters"] = entry.get("parameters",
                                                "") + call.parameters
        assert [(entry["name"], json.loads(entry["parameters"]))
                for _, entry in sorted(streamed.items())] == [
                    ("search_web", {
                        "query": "AI"
                    }),
                ]

    def test_streaming_reports_no_call_without_end_token(
            self, sample_tools, parser):
        """A stream that stops before the end token reports no call."""
        text = ("Sure. " + f'{BOT_TOKEN}{CALL_PREFIX}'
                f'get_weather{{location:{_g4_s("NYC")}}}')

        assert parser.detect_and_parse(text, sample_tools).calls == []

        streaming = Gemma4ToolParser()
        calls = []
        for i in range(0, len(text), 4):
            calls += streaming.parse_streaming_increment(
                text[i:i + 4], sample_tools).calls
        calls += streaming.finish(sample_tools).calls
        assert calls == []

    @pytest.mark.parametrize(
        "text", [
            "Sure. " + _g4_tc("get_weather", f'location:{_g4_s("LA")}') +
            _g4_tc("search_web", f'query:{_g4_s("AI")}'),
            _g4_tc("search_web", f'query:{_g4_s("a")}') +
            _g4_tc("get_weather", f'location:{_g4_s("LA")}') +
            _g4_tc("search_web", f'query:{_g4_s("b")}'),
            _g4_tc("search_web", f'query:{_g4_s("a")}') +
            _g4_tc("search_web", f'query:{_g4_s("b")}') + " Done.",
            _g4_tc("search_web", f'query:{_g4_s("a")}') + f'{BOT_TOKEN}' +
            f'{CALL_PREFIX}get_weather{{location:{_g4_s("LA")}}}',
            _g4_tc("search_web", f'query:{_g4_s("a")}') +
            _g4_tc("get_weather", "opts:" + "{a:" * 5000 + "1" + "}" * 5000),
            _g4_tc("get_weather", "opts:" + "{a:" * 5000 + "1" + "}" * 5000) +
            _g4_tc("search_web", f'query:{_g4_s("AI")}'),
            _g4_tc("get_weather", "tags:" + "[" * 5000 + "]" * 5000) +
            _g4_tc("search_web", f'query:{_g4_s("AI")}'),
        ],
        ids=[
            "text_and_two_calls", "three_calls", "two_calls_then_text",
            "complete_then_incomplete", "valid_then_unparsable",
            "unparsable_object_then_valid", "unparsable_array_then_valid"
        ])
    def test_streaming_reports_every_call_in_one_increment(
            self, sample_tools, parser, text):
        """An increment that holds several calls reports each complete one."""
        expected = [
            (call.name, json.loads(call.parameters))
            for call in parser.detect_and_parse(text, sample_tools).calls
        ]

        streaming = Gemma4ToolParser()
        calls = streaming.parse_streaming_increment(text, sample_tools).calls
        calls += streaming.finish(sample_tools).calls

        assert [call.tool_index for call in calls] == list(range(len(expected)))
        assert streaming.current_tool_id == len(expected)
        assert [(call.name, json.loads(call.parameters))
                for call in calls] == expected
        assert [(entry["name"], entry["arguments"])
                for entry in streaming.prev_tool_call_arr] == expected
        assert [json.loads(args) for args in streaming.streamed_args_for_tool
                ] == [args for _, args in expected]

    @pytest.mark.parametrize("text,expected_normal,expected_names", [
        ("Sure. " + _g4_tc("search_web", f'query:{_g4_s("a")}') + " Done.",
         "Sure.  Done.", ["search_web"]),
        ("Sure. " + _g4_tc("search_web", f'query:{_g4_s("a")}') + " Then. " +
         _g4_tc("get_weather", f'location:{_g4_s("LA")}') + " Done.",
         "Sure.  Then.  Done.", ["search_web", "get_weather"]),
        ("Sure. " + _g4_tc("search_web", f'query:{_g4_s("a")}') + " Then. " +
         _g4_tc("get_weather", "opts:" + "{a:" * 5000 + "1" + "}" * 5000) +
         " Done.", "Sure.  Then.  Done.", ["search_web"]),
    ],
                             ids=[
                                 "text_after_a_call", "text_between_calls",
                                 "valid_then_unparsable"
                             ])
    def test_text_around_calls_is_content(self, sample_tools, parser, text,
                                          expected_normal, expected_names):
        """Text before, between and after calls is content in both paths.

        A call whose arguments fail to parse is skipped with its markup.
        """
        result = parser.detect_and_parse(text, sample_tools)
        assert result.normal_text == expected_normal
        assert [call.name for call in result.calls] == expected_names

        streaming = Gemma4ToolParser()
        normal, calls = "", []
        for i in range(0, len(text), 4):
            increment = streaming.parse_streaming_increment(
                text[i:i + 4], sample_tools)
            normal += increment.normal_text
            calls += increment.calls
        increment = streaming.finish(sample_tools)
        normal += increment.normal_text
        calls += increment.calls
        assert normal.strip() == expected_normal
        assert [(call.name, json.loads(call.parameters)) for call in calls] == [
            (call.name, json.loads(call.parameters)) for call in result.calls
        ]

    @pytest.mark.parametrize("chunk_size", [1, 1000],
                             ids=["char_by_char", "one_increment"])
    @pytest.mark.parametrize("text,expected_normal,expected_names", [
        ("Is 3 < 4? Yes, 3 <", "Is 3 < 4? Yes, 3 <", []),
        ("see " + BOT_TOKEN[:6], "see " + BOT_TOKEN[:6], []),
        (_g4_tc("search_web", f'query:{_g4_s("a")}') + " <|", "<|",
         ["search_web"]),
        (f"Hi{EOT_TOKEN} there", "Hi there", []),
        (f"Sure.{EOT_TOKEN} " + _g4_tc("search_web", f'query:{_g4_s("a")}') +
         f" ok{EOT_TOKEN}", "Sure.  ok", ["search_web"]),
    ],
                             ids=[
                                 "ends_with_less_than",
                                 "ends_with_partial_start_token",
                                 "call_then_partial_start_token",
                                 "stray_end_token",
                                 "stray_end_tokens_around_call"
                             ])
    def test_held_back_text_and_stray_end_tokens(self, sample_tools, parser,
                                                 text, expected_normal,
                                                 expected_names, chunk_size):
        """Both paths keep text that only looks like a token and drop stray end tokens.

        This holds however the stream splits the text.
        """
        result = parser.detect_and_parse(text, sample_tools)
        assert result.normal_text == expected_normal
        assert [call.name for call in result.calls] == expected_names

        streaming = Gemma4ToolParser()
        normal, calls = "", []
        for i in range(0, len(text), chunk_size):
            increment = streaming.parse_streaming_increment(
                text[i:i + chunk_size], sample_tools)
            normal += increment.normal_text
            calls += increment.calls
        increment = streaming.finish(sample_tools)
        normal += increment.normal_text
        calls += increment.calls
        assert normal.strip() == expected_normal
        assert [call.name for call in calls] == expected_names

    def test_finish_keeps_an_unfinished_call_silent(self, sample_tools, parser):
        """A call cut off before its end token reports no call and no content."""
        text = "Sure. " + BOT_TOKEN + CALL_PREFIX + "search_web{query:"
        assert parser.parse_streaming_increment(
            text, sample_tools).normal_text == "Sure. "
        result = parser.finish(sample_tools)
        assert result.normal_text == ""
        assert result.calls == []

    def test_structure_info(self, parser):
        info_fn = parser.structure_info()
        info = info_fn("get_weather")
        assert info.begin == f'{BOT_TOKEN}{CALL_PREFIX}get_weather{{'
        assert info.end == f'}}{EOT_TOKEN}'
        assert info.trigger == BOT_TOKEN

    def test_parse_streaming_increment_complete_tool_call(
            self, sample_tools, parser):
        """Complete tool call in a single streaming chunk."""
        text = _g4_tc("get_weather", f'location:{_g4_s("Tokyo")}')
        result = parser.parse_streaming_increment(text, sample_tools)
        assert len(result.calls) >= 1
        assert result.calls[0].name == "get_weather"

    def test_parse_streaming_increment_multi_chunk(self, sample_tools, parser):
        """Tool call split across two chunks."""
        chunk1 = (f'{BOT_TOKEN}{CALL_PREFIX}'
                  f'get_weather{{location:')
        result1 = parser.parse_streaming_increment(chunk1, sample_tools)
        assert result1.calls == []

        chunk2 = f'{_g4_s("Tokyo")}}}{EOT_TOKEN}'
        result2 = parser.parse_streaming_increment(chunk2, sample_tools)
        assert len(result2.calls) == 1
        assert result2.calls[0].name == "get_weather"
        assert json.loads(result2.calls[0].parameters) == {"location": "Tokyo"}

    def test_parse_streaming_increment_multiple_tools(self, sample_tools,
                                                      parser):
        """Multiple tool calls in streaming mode."""
        tc1 = _g4_tc("get_weather", f'location:{_g4_s("Tokyo")}')
        result1 = parser.parse_streaming_increment(tc1, sample_tools)
        assert len(result1.calls) >= 1

        tc2 = _g4_tc("search_web", f'query:{_g4_s("weather")}')
        result2 = parser.parse_streaming_increment(tc2, sample_tools)
        assert len(result2.calls) >= 1

    def test_parse_streaming_increment_text_then_tool(self, sample_tools,
                                                      parser):
        """Normal text followed by tool call."""
        result1 = parser.parse_streaming_increment("Checking...", sample_tools)
        assert result1.normal_text == "Checking..."

        tc = _g4_tc("get_weather", f'location:{_g4_s("NYC")}')
        result2 = parser.parse_streaming_increment(tc, sample_tools)
        assert len(result2.calls) >= 1

    def test_real_world_weather_query(self, sample_tools, parser):
        """Simulate real model output: text + tool call."""
        text = ("I'll check. " +
                _g4_tc("get_weather", (f'location:{_g4_s("San Francisco, CA")},'
                                       f'unit:{_g4_s("fahrenheit")}')))
        result = parser.detect_and_parse(text, sample_tools)
        assert result.normal_text == "I'll check."
        params = json.loads(result.calls[0].parameters)
        assert params == {
            "location": "San Francisco, CA",
            "unit": "fahrenheit",
        }

    def test_streaming_multi_chunk_and_non_finite_emit_strict_json(
            self, sample_tools):
        """Multi-chunk streaming and overflowing numeric literals emit strict JSON."""

        def _strict_loads(raw: str) -> dict:

            def _reject(token: str):
                raise ValueError(f"non-standard JSON constant: {token}")

            return json.loads(raw, parse_constant=_reject)

        text = _g4_tc("get_weather", f'location:{_g4_s("NYC")},x:1e400')
        one_shot = Gemma4ToolParser().detect_and_parse(text, sample_tools)
        assert len(one_shot.calls) == 1
        assert _strict_loads(one_shot.calls[0].parameters) == {
            "location": "NYC",
            "x": "1e400",
        }

        parser = Gemma4ToolParser()
        acc: dict[int, list[str]] = {}
        names: dict[int, str] = {}
        for chunk in [text[:28], text[28:46], text[46:]]:
            res = parser.parse_streaming_increment(chunk, sample_tools)
            for call in res.calls:
                if call.name:
                    names[call.tool_index] = call.name
                if call.parameters:
                    acc.setdefault(call.tool_index, []).append(call.parameters)
        assert names == {0: "get_weather"}
        assert _strict_loads("".join(acc[0])) == {
            "location": "NYC",
            "x": "1e400",
        }

    def test_factory_creates_gemma4_parser(self):
        from tensorrt_llm.serve.parsers.tool.tool_parser_factory import \
            ToolParserFactory
        p = ToolParserFactory.create_tool_parser("gemma4")
        assert isinstance(p, Gemma4ToolParser)

    def test_model_type_mapping(self):
        from tensorrt_llm.serve.parsers.tool.tool_parser_factory import \
            MODEL_TYPE_TO_TOOL_PARSER
        assert MODEL_TYPE_TO_TOOL_PARSER.get("gemma4") == "gemma4"
        assert MODEL_TYPE_TO_TOOL_PARSER.get("gemma4_text") == "gemma4"


# ============================================================================
# Tool Parser Factory Tests
# ============================================================================


class TestAutoToolParserDeepSeekAndMiniMax:
    """Choose the parser for the template that actually renders tool calls."""

    V31 = "{{ name + '<｜tool▁sep｜>' + arguments }}"
    V3 = "{{ type + '<｜tool▁sep｜>' + name + '\\n```json\\n' + arguments }}"

    @pytest.mark.parametrize(("tokenizer_template", "jinja", "expected"), [
        (V31, None, "deepseek_v31"),
        ("{# ```json #}" + V31, None, "deepseek_v31"),
        (V3, None, "deepseek_v3"),
        (None, None, "deepseek_v3"),
        (None, V31, "deepseek_v31"),
        (V3, V31, "deepseek_v31"),
        (V31, V3, "deepseek_v3"),
        ("{{ messages }}", None, "deepseek_v3"),
        ([{
            "name": "default",
            "template": V31
        }], None, "deepseek_v31"),
        ([{
            "name": "default",
            "template": V3
        }, {
            "name": "tool_use",
            "template": V31
        }], None, "deepseek_v31"),
        ([{
            "name": "default",
            "template": V31
        }, {
            "name": "tool_use",
            "template": V3
        }], None, "deepseek_v3"),
        ([{
            "name": "other",
            "template": V31
        }], None, "deepseek_v3"),
    ])
    def test_deepseek_v3(self, tmp_path, tokenizer_template, jinja, expected):
        from tensorrt_llm.serve.parsers.tool.registry import \
            resolve_auto_tool_parser

        (tmp_path / "config.json").write_text('{"model_type":"deepseek_v3"}')
        if tokenizer_template is not None:
            (tmp_path / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": tokenizer_template}))
        if jinja is not None:
            (tmp_path / "chat_template.jinja").write_text(jinja)
        assert resolve_auto_tool_parser(str(tmp_path)) == expected

    def test_registry(self, tmp_path, sample_tools):
        from tensorrt_llm.serve.parsers.tool.deepseekv3_parser import _TOOL_SEP
        from tensorrt_llm.serve.parsers.tool.registry import (
            MODEL_TYPE_TO_TOOL_PARSER, TOOL_PARSERS, resolve_auto_tool_parser)

        v31_dir = tmp_path / "v31"
        v31_dir.mkdir()
        (v31_dir / "config.json").write_text('{"model_type":"deepseek_v3"}')
        (v31_dir / "chat_template.jinja").write_text(self.V31)
        resolved = resolve_auto_tool_parser(str(v31_dir))
        assert resolved == "deepseek_v31"
        parser = ToolParserFactory.create_tool_parser(resolved)
        call_text = (
            f"<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather{_TOOL_SEP}"
            f'{{"location": "Tokyo"}}<｜tool▁call▁end｜><｜tool▁calls▁end｜>')
        parsed = parser.detect_and_parse(call_text, sample_tools)
        assert len(parsed.calls) == 1
        assert parsed.calls[0].name == "get_weather"
        assert json.loads(parsed.calls[0].parameters) == {"location": "Tokyo"}
        assert TOOL_PARSERS.has_resolver("deepseek_v3")
        assert MODEL_TYPE_TO_TOOL_PARSER["minimax_m2"] == "minimax_m2"
        m2_dir = tmp_path / "m2"
        m2_dir.mkdir()
        (m2_dir / "config.json").write_text('{"model_type":"minimax_m2"}')
        assert resolve_auto_tool_parser(str(m2_dir)) == "minimax_m2"


class TestToolParserFactory:
    """Test that the tool parser factory registers all expected parsers."""

    def test_minimax_m2_registered(self):
        """Test that minimax_m2 parser is registered in factory."""
        from tensorrt_llm.serve.parsers.tool.tool_parser_factory import \
            ToolParserFactory
        assert "minimax_m2" in ToolParserFactory.parsers

    def test_create_minimax_m2_parser(self):
        """Test creating minimax_m2 parser via factory."""
        from tensorrt_llm.serve.parsers.tool.tool_parser_factory import \
            ToolParserFactory
        parser = ToolParserFactory.create_tool_parser("minimax_m2")
        assert isinstance(parser, MiniMaxM2ToolParser)


# ============================================================================
# FunctionDefinition strict field and ChatCompletionRequest store field Tests
# ============================================================================


class TestFunctionDefinitionStrictField:
    """Test that FunctionDefinition accepts the strict field (TRTLLM-11616)."""

    def test_strict_true_accepted(self):
        """FunctionDefinition should accept strict=True without validation error."""
        func_def = FunctionDefinition(
            name="get_weather",
            description="Get weather",
            parameters={
                "type": "object",
                "properties": {}
            },
            strict=True,
        )
        assert func_def.strict is True

    def test_strict_false_accepted(self):
        """FunctionDefinition should accept strict=False without validation error."""
        func_def = FunctionDefinition(
            name="get_weather",
            description="Get weather",
            parameters={
                "type": "object",
                "properties": {}
            },
            strict=False,
        )
        assert func_def.strict is False

    def test_strict_none_by_default(self):
        """FunctionDefinition should default strict to None."""
        func_def = FunctionDefinition(
            name="get_weather",
            description="Get weather",
        )
        assert func_def.strict is None

    def test_tool_param_with_strict(self):
        """ChatCompletionToolsParam should accept function with strict field."""
        tool = ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="search_web",
                description="Search",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string"
                        }
                    },
                },
                strict=True,
            ),
        )
        assert tool.function.strict is True
        assert tool.function.name == "search_web"


# ============================================================================
# Strict tool structural tag constraint building Tests
# ============================================================================


class TestBuildToolStrictGuidedDecoding:
    """Test _build_tool_strict_guided_decoding_params from openai_server."""

    def test_no_strict_tools_returns_none(self):
        """Should return None when no tool has strict=True."""
        from tensorrt_llm.serve.openai_server import \
            _build_tool_strict_guided_decoding_params

        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="get_weather",
                    parameters={
                        "type": "object",
                        "properties": {}
                    },
                ),
            ),
        ]
        result = _build_tool_strict_guided_decoding_params(tools, "qwen3")
        assert result is None

    def test_strict_false_returns_none(self):
        """Should return None when all tools have strict=False."""
        from tensorrt_llm.serve.openai_server import \
            _build_tool_strict_guided_decoding_params

        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="get_weather",
                    parameters={
                        "type": "object",
                        "properties": {}
                    },
                    strict=False,
                ),
            ),
        ]
        result = _build_tool_strict_guided_decoding_params(tools, "qwen3")
        assert result is None

    def test_no_tools_returns_none(self):
        """Should return None when tools list is empty or None."""
        from tensorrt_llm.serve.openai_server import \
            _build_tool_strict_guided_decoding_params

        assert _build_tool_strict_guided_decoding_params(None, "qwen3") is None
        assert _build_tool_strict_guided_decoding_params([], "qwen3") is None

    def test_no_parser_returns_none(self):
        """Should return None when no tool parser is provided."""
        from tensorrt_llm.serve.openai_server import \
            _build_tool_strict_guided_decoding_params

        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="get_weather",
                    parameters={
                        "type": "object",
                        "properties": {}
                    },
                    strict=True,
                ),
            ),
        ]
        assert _build_tool_strict_guided_decoding_params(tools, None) is None
        assert _build_tool_strict_guided_decoding_params(tools, "") is None

    def test_strict_tool_with_qwen3_parser(self):
        """Should build GuidedDecodingParams with structural_tag for Qwen3."""
        from tensorrt_llm.serve.openai_server import \
            _build_tool_strict_guided_decoding_params

        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="get_weather",
                    parameters={
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string"
                            },
                        },
                        "required": ["location"],
                    },
                    strict=True,
                ),
            ),
        ]
        result = _build_tool_strict_guided_decoding_params(tools, "qwen3")
        assert result is not None
        assert result.structural_tag is not None

        stag = json.loads(result.structural_tag)
        assert stag["type"] == "structural_tag"
        fmt = stag["format"]
        assert fmt["type"] == "triggered_tags"
        assert "<tool_call>" in fmt["triggers"]
        assert len(fmt["tags"]) == 1

        tag = fmt["tags"][0]
        assert "get_weather" in tag["begin"]
        assert tag["content"]["type"] == "json_schema"
        assert tag["content"]["json_schema"]["properties"]["location"][
            "type"] == "string"

    def test_mixed_strict_and_non_strict(self):
        """Should constrain strict tools and allow any text for non-strict."""
        from tensorrt_llm.serve.openai_server import \
            _build_tool_strict_guided_decoding_params

        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="get_weather",
                    parameters={
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string"
                            }
                        },
                    },
                    strict=True,
                ),
            ),
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="search_web",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string"
                            }
                        },
                    },
                    strict=False,
                ),
            ),
        ]
        result = _build_tool_strict_guided_decoding_params(tools, "qwen3")
        assert result is not None

        stag = json.loads(result.structural_tag)
        fmt = stag["format"]
        assert len(fmt["tags"]) == 2

        # First tag (strict) should have json_schema content
        assert fmt["tags"][0]["content"]["type"] == "json_schema"
        # Second tag (non-strict) should have any_text content
        assert fmt["tags"][1]["content"]["type"] == "any_text"

    def test_unsupported_parser_returns_none(self):
        """Should return None for parsers that don't support structural tags."""
        from tensorrt_llm.serve.openai_server import \
            _build_tool_strict_guided_decoding_params

        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="get_weather",
                    parameters={
                        "type": "object",
                        "properties": {}
                    },
                    strict=True,
                ),
            ),
        ]
        # glm4 does not support structural tags
        result = _build_tool_strict_guided_decoding_params(tools, "glm4")
        assert result is None

    def test_strict_tool_with_deepseek_parser(self):
        """Should build GuidedDecodingParams with structural_tag for DeepSeek."""
        from tensorrt_llm.serve.openai_server import \
            _build_tool_strict_guided_decoding_params

        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="calculate",
                    parameters={
                        "type": "object",
                        "properties": {
                            "expr": {
                                "type": "string"
                            }
                        },
                    },
                    strict=True,
                ),
            ),
        ]
        result = _build_tool_strict_guided_decoding_params(tools, "deepseek_v3")
        assert result is not None
        assert result.structural_tag is not None

        stag = json.loads(result.structural_tag)
        fmt = stag["format"]
        assert fmt["type"] == "triggered_tags"
        assert len(fmt["tags"]) == 1
        assert "calculate" in fmt["tags"][0]["begin"]


# ============================================================================
# Named tool_choice (forced function call) Tests — TRTLLM-12758
# ============================================================================


def _make_tools(*specs):
    """Helper: build a list of ChatCompletionToolsParam from (name, params) specs."""
    return [
        ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(name=name, parameters=params),
        ) for name, params in specs
    ]


_SCHEMA_LOCATION = {
    "type": "object",
    "properties": {
        "location": {
            "type": "string"
        },
    },
    "required": ["location"],
}

_SCHEMA_QUERY = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string"
        },
    },
    "required": ["query"],
}


class TestBuildForcedToolCallDecoding:
    """Test ``_build_forced_tool_call_decoding`` from openai_server.

    Covers OpenAI-spec ``tool_choice = {"type": "function",
    "function": {"name": "X"}}`` for non-harmony tool parsers (TRTLLM-12758).
    The helper returns ``(begin_prefix, GuidedDecodingParams)``: the caller
    prefix-injects ``begin_prefix`` into the rendered chat prompt and applies
    the guided-decoding params to the request, so the model is forced to
    start generation inside the tool call and the resulting arguments are
    JSON-schema valid.
    """

    @pytest.mark.parametrize(
        "parser_name",
        ["qwen3", "deepseek_v3", "kimi_k2", "gemma4"],
    )
    def test_forced_name_returns_prefix_and_json_schema(self, parser_name):
        """Forced-name path returns a parser-specific prefix and JSON schema.

        Across parser families, ``begin_prefix`` must contain the forced
        function name and the guided-decoding params must constrain the args
        to the function's ``parameters`` JSON Schema.
        """
        from tensorrt_llm.sampling_params import GuidedDecodingParams
        from tensorrt_llm.serve.openai_server import \
            _build_forced_tool_call_decoding
        from tensorrt_llm.serve.parsers.tool.tool_parser_factory import \
            ToolParserFactory

        tools = _make_tools(("get_weather", _SCHEMA_LOCATION),
                            ("search_web", _SCHEMA_QUERY))
        begin_prefix, guided = _build_forced_tool_call_decoding(
            tools, parser_name, "get_weather")

        # ``begin_prefix`` is exactly the parser's tool-call begin string.
        parser = ToolParserFactory.parsers[parser_name.lower()]()
        expected_begin = parser.structure_info()("get_weather").begin
        assert begin_prefix == expected_begin
        assert "get_weather" in begin_prefix

        assert isinstance(guided, GuidedDecodingParams)
        assert guided.json == _SCHEMA_LOCATION
        assert guided.json_object is False
        assert guided.structural_tag is None

    def test_forced_name_no_parameters_uses_json_object(self):
        """Forced-name path falls back to ``json_object`` when no schema.

        When the forced function has no ``parameters``, the helper falls back
        to ``json_object=True`` so the synthesized ``arguments`` field is still
        well-formed JSON (typically ``{}``).
        """
        from tensorrt_llm.sampling_params import GuidedDecodingParams
        from tensorrt_llm.serve.openai_server import \
            _build_forced_tool_call_decoding

        tools = [
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(name="ping"),
            ),
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(name="other",
                                            parameters=_SCHEMA_QUERY),
            ),
        ]
        begin_prefix, guided = _build_forced_tool_call_decoding(
            tools, "qwen3", "ping")
        assert "ping" in begin_prefix
        assert isinstance(guided, GuidedDecodingParams)
        assert guided.json is None
        assert guided.json_object is True

    def test_forced_name_ignores_strict_flag(self):
        """The forced-call path engages regardless of any ``strict=True``."""
        from tensorrt_llm.serve.openai_server import (
            _build_forced_tool_call_decoding,
            _build_tool_strict_guided_decoding_params)

        tools = _make_tools(("get_weather", _SCHEMA_LOCATION))
        # Strict-tools path is unchanged: no strict → None.
        assert _build_tool_strict_guided_decoding_params(tools, "qwen3") is None
        # Forced-call path: always constrains.
        begin_prefix, guided = _build_forced_tool_call_decoding(
            tools, "qwen3", "get_weather")
        assert begin_prefix
        assert guided is not None

    def test_forced_name_missing_raises_value_error(self):
        """Forcing a function that is not in tools must raise ValueError."""
        from tensorrt_llm.serve.openai_server import \
            _build_forced_tool_call_decoding

        tools = _make_tools(("get_weather", _SCHEMA_LOCATION))
        with pytest.raises(ValueError) as exc:
            _build_forced_tool_call_decoding(tools, "qwen3", "missing_fn")
        msg = str(exc.value)
        assert "missing_fn" in msg
        assert "get_weather" in msg  # available functions reported

    def test_forced_name_no_tools_raises_value_error(self):
        """Forcing a function without any tools provided is a 4xx-class error."""
        from tensorrt_llm.serve.openai_server import \
            _build_forced_tool_call_decoding

        with pytest.raises(ValueError):
            _build_forced_tool_call_decoding([], "qwen3", "get_weather")
        with pytest.raises(ValueError):
            _build_forced_tool_call_decoding(None, "qwen3", "get_weather")

    def test_forced_name_no_parser_raises_value_error(self):
        """Forcing a function on a server without a tool_parser is a 4xx."""
        from tensorrt_llm.serve.openai_server import \
            _build_forced_tool_call_decoding

        tools = _make_tools(("get_weather", _SCHEMA_LOCATION))
        with pytest.raises(ValueError):
            _build_forced_tool_call_decoding(tools, None, "get_weather")
        with pytest.raises(ValueError):
            _build_forced_tool_call_decoding(tools, "", "get_weather")

    def test_forced_name_unsupported_parser_raises_value_error(self):
        """Parsers that do not support structural tags cannot honor forced names."""
        from tensorrt_llm.serve.openai_server import \
            _build_forced_tool_call_decoding

        tools = _make_tools(("get_weather", _SCHEMA_LOCATION))
        # glm4, glm47, minimax_m2 do not support structural tags. qwen3_coder
        # builds its own XML grammar (build_forced_structural_tag).
        for parser_name in ("glm4", "glm47", "minimax_m2"):
            with pytest.raises(ValueError) as exc:
                _build_forced_tool_call_decoding(tools, parser_name,
                                                 "get_weather")
            assert "structural" in str(exc.value).lower()

    def test_forced_name_unknown_parser_raises_value_error(self):
        """An unregistered parser name should also raise."""
        from tensorrt_llm.serve.openai_server import \
            _build_forced_tool_call_decoding

        tools = _make_tools(("get_weather", _SCHEMA_LOCATION))
        with pytest.raises(ValueError):
            _build_forced_tool_call_decoding(tools, "no_such_parser",
                                             "get_weather")

    def test_strict_path_unchanged_by_default(self):
        """Strict-tools path stays untouched without ``strict=True``.

        Regression guard: ``_build_tool_strict_guided_decoding_params`` must
        still return ``None`` when no tool has ``strict=True``, independent of
        the new forced-call helper.
        """
        from tensorrt_llm.serve.openai_server import \
            _build_tool_strict_guided_decoding_params

        tools = _make_tools(("get_weather", _SCHEMA_LOCATION))
        assert _build_tool_strict_guided_decoding_params(tools, "qwen3") is None


class TestForcedToolCallStreamingFinishReason:
    """A forced call that streams nothing must not claim ``tool_calls``.

    The streaming forced-call branch sets ``has_tool_call`` so the final chunk
    reports ``finish_reason="tool_calls"``. It used to do so on every
    iteration, including ones with empty ``delta_text``. When generation ends
    before any non-empty text -- ``max_completion_tokens`` reached before the
    first detokenized chunk, or an abort -- no ``DeltaToolCall`` is ever
    emitted, so the client saw a ``tool_calls`` finish reason with no tool
    call attached.
    """

    @staticmethod
    def _args(**overrides):
        from tensorrt_llm.serve.openai_protocol import (
            ChatCompletionNamedFunction, ChatCompletionNamedToolChoiceParam)
        from tensorrt_llm.serve.postprocess_handlers import ChatPostprocArgs

        args = ChatPostprocArgs(role="assistant", model="test-model")
        args.tool_parser = "qwen3"
        # The forced call is derived from the request, not from a dedicated
        # field: both ``tool_choice`` and ``tools`` must be set or
        # ``_forced_tool_choice`` / ``_forced_choice_uses_tool_parser`` will
        # not see a forced call and these assertions become vacuous.
        args.tool_choice = ChatCompletionNamedToolChoiceParam(
            function=ChatCompletionNamedFunction(name="get_weather"))
        args.tools = [
            ChatCompletionToolsParam(type="function",
                                     function=FunctionDefinition(
                                         name="get_weather",
                                         parameters=_SCHEMA_LOCATION))
        ]
        args.num_prompt_tokens = 3
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    @staticmethod
    def _rsp(text, finish_reason):
        output = Mock()
        output.index = 0
        output.text_diff = text
        output.text = text
        output.token_ids_diff = [1] if text else []
        output.token_ids = [1] if text else []
        output.finish_reason = finish_reason
        output.stop_reason = None
        output.logprobs_diff = None
        output.disaggregated_params = None

        rsp = Mock()
        rsp.outputs = [output]
        rsp.finished = finish_reason is not None
        rsp.cached_tokens = 0
        rsp.prompt_token_ids = [1, 2, 3]
        # Read via getattr() and fed straight into a pydantic model, so it must
        # be a real value: a bare Mock fails float validation.
        rsp.avg_decoded_tokens_per_iter = None
        return rsp

    def _finish_reasons(self, chunks):
        reasons = []
        for chunk in chunks:
            for line in chunk.splitlines():
                if not line.startswith("data: ") or line.endswith("[DONE]"):
                    continue
                payload = json.loads(line[len("data: "):].strip())
                for choice in payload.get("choices", []):
                    if choice.get("finish_reason"):
                        reasons.append(choice["finish_reason"])
        return reasons

    def test_forced_call_with_no_text_does_not_report_tool_calls(self):
        """Generation ending before any text must not claim a tool call."""
        from tensorrt_llm.serve.postprocess_handlers import \
            chat_stream_post_processor

        args = self._args()
        # A single terminal iteration that never produced detokenized text.
        chunks = chat_stream_post_processor(self._rsp("", "length"), args)

        assert not args.has_tool_call.get(0, False), (
            "has_tool_call was set without any DeltaToolCall being emitted")
        reasons = self._finish_reasons(chunks)
        assert "tool_calls" not in reasons, (
            f"reported a tool-call finish reason with no tool call: {reasons}")
        assert reasons == ["length"]

    def test_forced_call_with_text_still_reports_tool_calls(self):
        """Baseline: once a delta is emitted the finish reason still flips."""
        from tensorrt_llm.serve.postprocess_handlers import \
            chat_stream_post_processor

        args = self._args()
        chat_stream_post_processor(self._rsp('{"city":', None), args)
        assert args.forced_tool_name_sent.get(0, False)
        assert args.has_tool_call.get(0, False)

        args.first_iteration = False
        chunks = chat_stream_post_processor(self._rsp(' "Rome"}', "stop"), args)
        assert self._finish_reasons(chunks) == ["tool_calls"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestKimiK3ToolParser(BaseToolParserTestClass):
    """Test suite for KimiK3ToolParser (XTML tool-call format).

    Fixture strings follow the checkpoint's `encoding_k3.py` rendering:
    `<|open|>tag key="value"<|sep|>` / `<|close|>tag<|sep|>`, attributes
    space-prefixed and `&`/`"`-escaped, call indices 1-based, string
    argument bodies raw and non-string bodies JSON.
    """

    BOT = "<|open|>tools<|sep|>"
    EOT = "<|close|>tools<|sep|>"

    @staticmethod
    def _call(name: str, index: int, body: str) -> str:
        return (f'<|open|>call tool="{name}" index="{index}"<|sep|>'
                f'{body}<|close|>call<|sep|>')

    @staticmethod
    def _argument(key: str, type_: str, value: str) -> str:
        return (f'<|open|>argument key="{key}" type="{type_}"<|sep|>'
                f'{value}<|close|>argument<|sep|>')

    def _section(self, *calls: str) -> str:
        return self.BOT + "".join(calls) + self.EOT

    def make_parser(self):
        return KimiK3ToolParser()

    def make_tool_parser_test_cases(self):
        single_call = self._section(
            self._call("get_weather", 1,
                       self._argument("location", "string", "NYC")))
        return ToolParserTestCases(
            has_tool_call_true="Some text " + single_call,
            detect_and_parse_single_tool=(
                "Normal text" + single_call,
                "Normal text",
                "get_weather",
                {
                    "location": "NYC"
                },
            ),
            detect_and_parse_multiple_tools=(
                self._section(
                    self._call("get_weather", 1,
                               self._argument("location", "string", "LA")),
                    self._call("search_web", 2,
                               self._argument("query", "string", "AI")),
                ),
                ("get_weather", "search_web"),
            ),
            # A call without the mandatory tool="..." attribute is skipped.
            detect_and_parse_malformed_tool=self._section(
                '<|open|>call index="1"<|sep|>'
                '<|open|>argument key="location" type="string"<|sep|>NYC'
                '<|close|>argument<|sep|><|close|>call<|sep|>'),
            # K3 has no JSON "parameters" key wrapper; the closest analogue
            # is the raw-JSON call body variant.
            detect_and_parse_with_parameters_key=(
                self._section(
                    self._call(
                        "search_web", 1,
                        '<|open|>json type="object"<|sep|>{"query": "test"}'
                        '<|close|>json<|sep|>')),
                "search_web",
                {
                    "query": "test"
                },
            ),
            parse_streaming_increment_partial_bot_token="<|open|>too",
            undefined_tool=self._section(
                self._call("undefined_func", 1,
                           self._argument("arg", "string", "any value"))),
        )

    def test_initialization(self, parser):
        assert parser.bot_token == self.BOT
        assert parser.eot_token == self.EOT

    def test_undefined_tool(self, sample_tools, parser, tool_parser_test_cases):
        """Keep undefined-tool calls at their positional index.

        K3 warns about undefined tools rather than remapping ``tool_index`` to
        ``-1``.
        """
        text = tool_parser_test_cases.undefined_tool

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "undefined_func"
        assert result.calls[0].tool_index == 0

    @staticmethod
    def _namespaced_tools():
        """Tools declared inside namespaces; two share the bare name ``status``."""
        return _make_tools(("functions.exec", None), ("functions.wait", None),
                           ("a.status", None), ("b.status", None))

    @staticmethod
    def _parse_logging_warnings(text: str,
                                tools: list[ChatCompletionToolsParam]):
        """Parse ``text`` whole; return its calls and the warnings it logged."""
        from unittest.mock import patch

        with patch("tensorrt_llm.serve.parsers.tool.kimi_k3_tool_parser.logger"
                   ) as mock_logger:
            result = KimiK3ToolParser().detect_and_parse(text, tools)
        calls = [(call.tool_index, call.name, call.parameters)
                 for call in result.calls]
        warnings = [call.args[0] for call in mock_logger.warning.call_args_list]
        return calls, warnings

    def test_bare_name_of_namespaced_tool_does_not_warn(self):
        """A namespaced tool called by its bare name is not an undefined function.

        The call is delivered under the name the model wrote.
        """
        text = self._section(
            self._call("exec", 1, self._argument("cmd", "string", "ls")),
            self._call("wait", 2, self._argument("seconds", "number", "5")))

        calls, warnings = self._parse_logging_warnings(text,
                                                       self._namespaced_tools())

        assert calls == [(0, "exec", '{"cmd": "ls"}'),
                         (1, "wait", '{"seconds": 5}')]
        assert warnings == []

    @pytest.mark.parametrize(
        "undeclared",
        [
            "undefined_func",
            # A bare name two declared tools share names neither of them.
            "status",
            # A qualifier no declared tool has.
            "tools.exec",
        ])
    def test_call_naming_no_declared_tool_still_warns(self, undeclared):
        """Only the call that names no declared tool is reported."""
        text = self._section(
            self._call("exec", 1, self._argument("cmd", "string", "ls")),
            self._call(undeclared, 2, self._argument("arg", "string", "x")))

        calls, warnings = self._parse_logging_warnings(text,
                                                       self._namespaced_tools())

        assert calls == [(0, "exec", '{"cmd": "ls"}'),
                         (1, undeclared, '{"arg": "x"}')]
        assert warnings == [
            f"Model attempted to call undefined function: {undeclared}"
        ]

    def test_supports_structural_tag(self):
        """Reject JSON-schema structural tagging for XTML bodies.

        XTML bodies already use tag-structured text, so JSON-schema
        structural-tag constrained decoding does not apply.
        """
        parser = KimiK3ToolParser()
        assert parser.supports_structural_tag() is False
        with pytest.raises(NotImplementedError):
            parser.structure_info()

    def test_argument_type_coercion(self, sample_tools, parser):
        """Non-string argument bodies are JSON; string bodies stay raw."""
        text = self._section(
            self._call(
                "get_weather", 1,
                self._argument("location", "string", '"quoted" & raw') +
                self._argument("count", "number", "3") +
                self._argument("celsius", "boolean", "true") +
                self._argument("extra", "null", "null") +
                self._argument("nested", "object", '{"a": [1, 2]}') +
                self._argument("tags", "array", '["x", "y"]')))

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 1
        assert json.loads(result.calls[0].parameters) == {
            "location": '"quoted" & raw',
            "count": 3,
            "celsius": True,
            "extra": None,
            "nested": {
                "a": [1, 2]
            },
            "tags": ["x", "y"],
        }

    def test_argument_invalid_json_falls_back_to_raw(self, sample_tools,
                                                     parser):
        """Keep a non-string argument's invalid JSON body as raw text.

        Invalid JSON should fall back to its original text instead of raising.
        """
        text = self._section(
            self._call("get_weather", 1,
                       self._argument("count", "number", "not-a-number")))

        result = parser.detect_and_parse(text, sample_tools)

        assert json.loads(result.calls[0].parameters) == {
            "count": "not-a-number"
        }

    @pytest.mark.parametrize("value", ["[" * 100000 + "]" * 100000, "9" * 5000],
                             ids=["deeply_nested", "too_many_digits"])
    def test_undecodable_json_falls_back_to_raw(self, sample_tools, parser,
                                                value):
        """JSON that nests too deeply or has too many digits keeps its text."""
        argument_text = self._section(
            self._call("get_weather", 1, self._argument("count", "object",
                                                        value)))
        json_text = self._section(
            self._call(
                "get_weather", 1, f'<|open|>json type="object"<|sep|>{value}'
                '<|close|>json<|sep|>'))

        for text, expected in ((argument_text, json.dumps({"count": value})),
                               (json_text, value)):
            result = parser.detect_and_parse(text, sample_tools)
            assert result.calls[0].parameters == expected

            streaming = KimiK3ToolParser()
            calls = streaming.parse_streaming_increment(text,
                                                        sample_tools).calls
            calls += streaming.finish(sample_tools).calls
            assert calls[-1].parameters == expected

    def test_value_that_fails_serialization_keeps_raw_text(
            self, sample_tools, parser, monkeypatch):
        """A value that decodes but fails the json.dumps probe keeps its text."""
        value = '{"probe": 1}'
        real_dumps = json.dumps

        def dumps(obj, *args, **kwargs):
            if obj == [{"probe": 1}]:
                raise RecursionError("maximum recursion depth exceeded")
            return real_dumps(obj, *args, **kwargs)

        monkeypatch.setattr(json, "dumps", dumps)
        text = self._section(
            self._call("get_weather", 1, self._argument("count", "object",
                                                        value)))

        result = parser.detect_and_parse(text, sample_tools)
        assert json.loads(result.calls[0].parameters) == {"count": value}

        streaming = KimiK3ToolParser()
        calls = streaming.parse_streaming_increment(text, sample_tools).calls
        calls += streaming.finish(sample_tools).calls
        assert json.loads(calls[-1].parameters) == {"count": value}

    def test_attribute_unescaping(self, sample_tools, parser):
        """Unescape encoded XTML attribute values.

        K3 attributes arrive escaped by ``encoding_k3._escape_attr_value``.
        """
        text = self._section(
            self._call(
                "get_weather", 1,
                self._argument("say &quot;hi&quot; &amp; bye", "string", "v")))

        result = parser.detect_and_parse(text, sample_tools)

        assert json.loads(result.calls[0].parameters) == {'say "hi" & bye': "v"}

    def test_empty_arguments(self, sample_tools, parser):
        """A call with no argument tags yields an empty JSON object."""
        text = self._section(self._call("search_web", 1, ""))

        result = parser.detect_and_parse(text, sample_tools)

        assert len(result.calls) == 1
        assert result.calls[0].parameters == "{}"

    def test_trailing_structural_markup_stripped(self, sample_tools, parser):
        """Strip trailing XTML terminators from standalone normal text.

        This covers parsing without a tools section or reasoning parser.
        """
        text = "The answer is 4.<|close|>message<|sep|><|end_of_msg|>"

        result = parser.detect_and_parse(text, sample_tools)

        assert result.normal_text == "The answer is 4."
        assert len(result.calls) == 0

    def test_streaming_buffers_section_until_complete(self, sample_tools,
                                                      parser):
        """Buffer an incomplete tools section while streaming response text.

        Response text is emitted immediately, but calls wait for the closing
        ``<|close|>tools<|sep|>`` marker.
        """
        result = parser.parse_streaming_increment("Checking. ", sample_tools)
        assert result.normal_text == "Checking. "
        assert result.calls == []

        # Section opener + call header: everything buffered.
        result = parser.parse_streaming_increment(
            self.BOT + '<|open|>call tool="get_weather" index="1"<|sep|>',
            sample_tools)
        assert result.normal_text == ""
        assert result.calls == []

        # Arguments still buffered.
        result = parser.parse_streaming_increment(
            self._argument("location", "string", "NYC"), sample_tools)
        assert result.normal_text == ""
        assert result.calls == []

        # Section close: the complete call is emitted.
        result = parser.parse_streaming_increment(
            "<|close|>call<|sep|>" + self.EOT, sample_tools)
        assert result.normal_text == ""
        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert json.loads(result.calls[0].parameters) == {"location": "NYC"}

    def test_composes_with_kimi_k3_reasoning_parser(self, sample_tools, parser):
        """Parse tools passed through the Kimi-K3 reasoning parser.

        The reasoning parser preserves the tools section verbatim for this
        parser.
        """
        from tensorrt_llm.llmapi.reasoning import ReasoningParserFactory

        completion = (
            "Need the weather.<|close|>think<|sep|>"
            "<|open|>response<|sep|>Checking."
            "<|close|>response<|sep|>" + self._section(
                self._call("get_weather", 1,
                           self._argument("location", "string", "NYC"))) +
            "<|close|>message<|sep|><|end_of_msg|>")

        reasoning = ReasoningParserFactory.create_reasoning_parser("kimi_k3")
        stage1 = reasoning.parse(completion)
        assert stage1.reasoning_content == "Need the weather."

        stage2 = parser.detect_and_parse(stage1.content, sample_tools)
        assert stage2.normal_text == "Checking."
        assert len(stage2.calls) == 1
        assert stage2.calls[0].name == "get_weather"
        assert json.loads(stage2.calls[0].parameters) == {"location": "NYC"}

    def test_extracts_forced_tool_calls(self):
        """K3 opts in to serve-level extraction on forced tool_choice.

        XTML has no structural-tag grammar, so a forced call still arrives
        as preamble + markup and must not be passed through raw.
        """
        assert KimiK3ToolParser.extracts_forced_tool_calls is True

    def test_streaming_early_end_flush(self, sample_tools, parser):
        """Emit a buffered complete call when the stream ends before EOT.

        Without the finalization hook the buffered section was silently
        dropped.
        """
        result = parser.parse_streaming_increment(
            "Sure. " + self.BOT + self._call(
                "get_weather", 1, self._argument("location", "string", "NYC")),
            sample_tools)
        assert result.normal_text == "Sure. "
        assert result.calls == []

        result = parser.finish(sample_tools)

        assert len(result.calls) == 1
        assert result.calls[0].name == "get_weather"
        assert json.loads(result.calls[0].parameters) == {"location": "NYC"}
        assert parser._buffer == ""

    def test_streaming_early_end_flush_salvages_complete_calls(
            self, sample_tools, parser):
        """A stream truncated mid-call still emits the calls that completed."""
        parser.parse_streaming_increment(
            self.BOT + self._call("get_weather", 1,
                                  self._argument("location", "string", "LA")) +
            '<|open|>call tool="search_web" index="2"<|sep|>'
            '<|open|>argument key="query" type="str', sample_tools)

        result = parser.finish(sample_tools)

        assert [call.name for call in result.calls] == ["get_weather"]
        assert json.loads(result.calls[0].parameters) == {"location": "LA"}

    def test_finish_after_complete_section_is_empty(self, sample_tools, parser):
        """A cleanly closed section leaves nothing for the flush to emit."""
        result = parser.parse_streaming_increment(
            self._section(
                self._call("get_weather", 1,
                           self._argument("location", "string", "NYC"))),
            sample_tools)
        assert len(result.calls) == 1

        result = parser.finish(sample_tools)

        assert result.normal_text == ""
        assert result.calls == []

    @pytest.mark.parametrize("residue", [
        "<|close|>message<|sep|>", "<|end_of_msg|>",
        "<|close|>message<|sep|><|end_of_msg|>"
    ])
    def test_streaming_post_section_residue_never_leaks(self, sample_tools,
                                                        parser, residue):
        """Structural framing after the section is stripped, not streamed.

        ``parse_streaming_increment`` leaves post-section residue in the
        buffer; if it arrives in a later increment the no-``bot_token`` path
        must not emit it as content. Streaming must match non-streaming, which
        strips the same residue via ``_trailing_structural``. Regression:
        without the ``_section_done`` guard the residue leaked as ``content``.
        """
        preamble = "Sure. "
        section = self._section(
            self._call("get_weather", 1,
                       self._argument("location", "string", "NYC")))
        # Section completes in the first increment; residue trickles in one
        # character at a time in later increments (worst case for partial
        # structural tokens).
        chunks = [preamble + section] + list(residue)

        normal_text = ""
        calls = []
        for chunk in chunks:
            result = parser.parse_streaming_increment(chunk, sample_tools)
            normal_text += result.normal_text
            calls.extend(result.calls)
        result = parser.finish(sample_tools)
        normal_text += result.normal_text
        calls.extend(result.calls)

        assert normal_text == preamble
        assert [call.name for call in calls] == ["get_weather"]
        # Streaming agrees with the non-streaming path on the same full text.
        non_streaming = self.make_parser().detect_and_parse(
            preamble + section + residue, sample_tools)
        assert non_streaming.normal_text == preamble

    def test_finish_flushes_held_partial_bot_token_as_text(
            self, sample_tools, parser):
        """A held-back bot_token prefix is plain text once the stream ends."""
        result = parser.parse_streaming_increment("A <|open|>too", sample_tools)
        assert result.normal_text == "A "

        result = parser.finish(sample_tools)

        assert result.normal_text == "<|open|>too"
        assert result.calls == []

    def test_streaming_multiple_calls_split_across_chunks(
            self, sample_tools, parser):
        """Both calls of a two-call section arrive once EOT lands."""
        first = self._call("get_weather", 1,
                           self._argument("location", "string", "LA"))
        second = self._call("search_web", 2,
                            self._argument("query", "string", "AI"))
        section = self.BOT + first + second + self.EOT
        # Split inside the second call header and inside the EOT token.
        chunks = [
            section[:len(self.BOT) + len(first) + 14],
            section[len(self.BOT) + len(first) + 14:-7],
            section[-7:],
        ]

        collected = []
        for chunk in chunks:
            collected.extend(
                parser.parse_streaming_increment(chunk, sample_tools).calls)

        assert [call.name
                for call in collected] == ["get_weather", "search_web"]
        assert json.loads(collected[0].parameters) == {"location": "LA"}
        assert json.loads(collected[1].parameters) == {"query": "AI"}

    def test_literal_lt_in_attribute_value(self, sample_tools, parser):
        """Attribute values may contain a literal ``<``.

        The K3 encoder escapes only ``&`` and ``"``, so ``<`` reaches the
        parser raw; the old header pattern (``[^<]*?``) silently dropped the
        whole call.
        """
        text = self._section(
            self._call("a<b", 1, self._argument("expr", "string", "x")) +
            self._call("get_weather", 2, self._argument("k<ey", "string", "v")))

        result = parser.detect_and_parse(text, sample_tools)

        assert [call.name for call in result.calls] == ["a<b", "get_weather"]
        assert json.loads(result.calls[1].parameters) == {"k<ey": "v"}

    # Pieces of a generation with a call whose close tags the model left out.
    # The generation prompt ends inside `<|open|>think<|sep|>`.
    PREFIX = ("Need the weather.<|close|>think<|sep|>"
              "<|open|>response<|sep|>Checking.<|close|>response<|sep|>")
    WEATHER = '<|open|>call tool="get_weather" index="1"<|sep|>'
    LOCATION = '<|open|>argument key="location" type="string"<|sep|>'
    LOCATION_LA = LOCATION + "LA<|close|>argument<|sep|>"
    SEARCH = ('<|open|>call tool="search_web" index="2"<|sep|>'
              '<|open|>argument key="query" type="string"<|sep|>AI'
              "<|close|>argument<|sep|><|close|>call<|sep|>")
    MESSAGE_END = "<|close|>message<|sep|><|end_of_msg|>"
    LA_AND_AI = [(0, "get_weather", {
        "location": "LA"
    }), (1, "search_web", {
        "query": "AI"
    })]

    @staticmethod
    def _chunkings(text):
        """Every way these tests split a generation into stream deltas."""
        yield [text]
        yield list(text)
        for size in (2, 3, 5, 7, 11):
            yield [text[i:i + size] for i in range(0, len(text), size)]
        for cut in range(1, len(text)):
            yield [text[:cut], text[cut:]]

    def _read_chained(self, generation, tools):
        """Read a generation as serving does: the K3 reasoning parser feeds this one.

        Asserts that the stream, split every way, reads like the whole text, and
        returns the whole-text reading: (text, [(tool_index, name, arguments)]).
        """
        from tensorrt_llm.llmapi.reasoning import ReasoningParserFactory

        def reading(text, calls):
            return text, [(call.tool_index, call.name,
                           json.loads(call.parameters)) for call in calls]

        content = ReasoningParserFactory.create_reasoning_parser(
            "kimi_k3").parse(generation).content
        whole = self.make_parser().detect_and_parse(content, tools)
        expected = reading(whole.normal_text, whole.calls)
        for chunks in self._chunkings(generation):
            reasoning = ReasoningParserFactory.create_reasoning_parser(
                "kimi_k3")
            deltas = [reasoning.parse_delta(chunk).content for chunk in chunks]
            deltas.append(reasoning.finish().content)
            parser = self.make_parser()
            results = [
                parser.parse_streaming_increment(delta, tools)
                for delta in deltas
            ]
            results.append(parser.finish(tools))
            streamed = reading(
                "".join(result.normal_text for result in results),
                [call for result in results for call in result.calls])
            assert streamed == expected, chunks
        return expected

    @pytest.mark.parametrize(
        "left_open, ending, calls",
        [
            # A value followed straight by the call's close tag.
            pytest.param(WEATHER + LOCATION + "LA",
                         "<|close|>call<|sep|>" + SEARCH + EOT + MESSAGE_END,
                         LA_AND_AI,
                         id="value-call_close-next_call"),
            pytest.param(WEATHER + LOCATION + "LA",
                         "<|close|>call<|sep|>",
                         LA_AND_AI[:1],
                         id="value-call_close-end"),
            # A call whose argument is complete, followed by the next call or
            # the end of the section.
            pytest.param(WEATHER + LOCATION_LA,
                         SEARCH + EOT + MESSAGE_END,
                         LA_AND_AI,
                         id="call-next_call"),
            pytest.param(WEATHER + LOCATION_LA,
                         EOT + MESSAGE_END,
                         LA_AND_AI[:1],
                         id="call-section_close"),
            # A call or a value left open by the response's close tag and the
            # message framing.
            pytest.param(WEATHER + LOCATION_LA,
                         "<|close|>response<|sep|>" + MESSAGE_END,
                         LA_AND_AI[:1],
                         id="call-response_close"),
            pytest.param(WEATHER + LOCATION + "LA",
                         "<|close|>response<|sep|>" + MESSAGE_END,
                         LA_AND_AI[:1],
                         id="value-response_close"),
        ])
    def test_call_with_missing_close_tags_is_read(self, sample_tools, left_open,
                                                  ending, calls):
        """Read a call whose close tags the model left out where it ends.

        ``left_open`` is the call up to where the model ended it without its
        close tags, and ``ending`` what it wrote instead. A generation that
        stops at ``left_open`` may have cut the call off, so it is not read.
        """
        generation = self.PREFIX + self.BOT + left_open

        assert self._read_chained(generation + ending,
                                  sample_tools) == ("Checking.", calls)
        assert self._read_chained(generation, sample_tools) == ("Checking.", [])

    def test_value_without_close_tag_is_read_only_where_the_call_ends(
            self, sample_tools):
        """Read a value without its close tag only up to tags that end the call.

        The call's close tag ends it where a call can end, not before prose.
        The section's close tag alone does not: a value may quote it, and the
        section ends at the first one.
        """
        value = (self.PREFIX + self.BOT + self.WEATHER + self.LOCATION +
                 "New York")

        _, calls = self._read_chained(value + "<|close|>call<|sep|>",
                                      sample_tools)
        assert calls == [(0, "get_weather", {"location": "New York"})]
        for tail in ("<|close|>call<|sep|> and Boston",
                     self.EOT + self.MESSAGE_END):
            _, calls = self._read_chained(value + tail, sample_tools)
            assert all("location" not in arguments
                       for _, _, arguments in calls), tail

    @pytest.mark.parametrize("left_open, next_call, expected_calls", [
        pytest.param(
            WEATHER + LOCATION + "LA",
            SEARCH,
            [(0, "search_web", {
                "query": "AI"
            })],
            id="unclosed-value-before-next-call",
        ),
        pytest.param(
            WEATHER + LOCATION_LA + LOCATION + "NYC",
            SEARCH,
            [(0, "search_web", {
                "query": "AI"
            })],
            id="complete-then-unclosed-value-before-next-call",
        ),
        pytest.param(
            WEATHER + LOCATION + "LA",
            '<|open|>call tool="search_web" index="2"<|sep|>'
            "<|close|>call<|sep|>",
            [(0, "search_web", {})],
            id="unclosed-value-before-empty-next-call",
        ),
    ])
    def test_unclosed_value_before_next_call_does_not_swallow_next_call(
            self, sample_tools, left_open, next_call, expected_calls):
        """A call left open inside a value is skipped without swallowing the next call."""
        generation = (self.PREFIX + self.BOT + left_open + next_call +
                      self.EOT + self.MESSAGE_END)
        assert self._read_chained(generation,
                                  sample_tools) == ("Checking.", expected_calls)

    @pytest.mark.parametrize("quoted_value", [
        pytest.param("print <|open|>call here", id="literal-call-opener"),
        pytest.param(
            'print <|open|>call tool="search_web"<|sep|>',
            id="quoted-call-header",
        ),
        pytest.param(
            'print <|open|>call tool="search_web"<|sep|><|open|>json<|sep|>',
            id="quoted-call-header-with-mismatched-element",
        ),
        pytest.param(
            "print <|open|>callback<|sep|><|open|>argument<|sep|> here",
            id="quoted-callback-tag-prefix",
        ),
        pytest.param(
            "print <|open|>call<|sep|><|open|>argument<|sep|> here",
            id="quoted-call-without-tool-attr",
        ),
        pytest.param(
            'print <|open|>call tool="search_web"<|sep|>'
            "<|open|>argument<|sep|> here",
            id="quoted-call-with-keyless-argument",
        ),
        pytest.param(
            'print <|open|>call_foo tool="search_web"<|sep|>'
            '<|open|>argument key="query"<|sep|> here',
            id="quoted-call-underscore-tag-prefix",
        ),
        pytest.param(
            'print <|open|>call tool="search_web"<|sep|>'
            '<|open|>argument2 key="query"<|sep|> here',
            id="quoted-argument-digit-tag-prefix",
        ),
    ])
    def test_closed_value_quoting_call_opener_is_preserved(
            self, sample_tools, quoted_value):
        """A normally closed argument value quoting `<|open|>call` stays intact."""
        generation = (self.PREFIX + self.BOT + self.WEATHER + self.LOCATION +
                      quoted_value + "<|close|>argument<|sep|>" +
                      "<|close|>call<|sep|>" + self.EOT + self.MESSAGE_END)
        assert self._read_chained(generation, sample_tools) == (
            "Checking.",
            [(0, "get_weather", {
                "location": quoted_value
            })],
        )

    def test_unclosed_value_quoting_call_header_with_prose_is_preserved(
            self, sample_tools):
        """An unclosed value quoting a call header followed by prose is not a blank next call."""
        quoted = 'print <|open|>call tool="search_web"<|sep|> here'
        generation = (self.PREFIX + self.BOT + self.WEATHER + self.LOCATION +
                      quoted + "<|close|>call<|sep|>" + self.EOT +
                      self.MESSAGE_END)
        assert self._read_chained(generation, sample_tools) == (
            "Checking.",
            [(0, "get_weather", {
                "location": quoted
            })],
        )

    def test_call_read_without_close_tags_is_logged(self, sample_tools, parser,
                                                    monkeypatch):
        """A call read without its close tags is logged with the tags it lacks."""
        log = Mock()
        monkeypatch.setattr(
            "tensorrt_llm.serve.parsers.tool.kimi_k3_tool_parser.logger", log)

        result = parser.detect_and_parse(
            self.BOT + self.WEATHER + self.LOCATION_LA + self.EOT, sample_tools)

        assert [call.name for call in result.calls] == ["get_weather"]
        warnings = [str(call.args[0]) for call in log.warning.call_args_list]
        assert any("'get_weather' read without <|close|>call<|sep|>" in warning
                   for warning in warnings)


class TestForcedToolChoicePostprocessing:
    """Serve-level tests for named/forced ``tool_choice`` and stream flush.

    Drives the real ``chat_response_post_processor`` /
    ``chat_stream_post_processor`` with fake generation results, since the
    named-choice extraction and the end-of-stream flush live in the serving
    layer, above the parsers the rest of this file tests.
    """

    BOT = TestKimiK3ToolParser.BOT
    EOT = TestKimiK3ToolParser.EOT

    WEATHER_CALL_SECTION = (
        BOT + '<|open|>call tool="get_weather" index="1"<|sep|>'
        '<|open|>argument key="location" type="string"<|sep|>NYC'
        '<|close|>argument<|sep|>'
        '<|close|>call<|sep|>' + EOT)

    @staticmethod
    def _make_args(sample_tools,
                   tool_parser=None,
                   forced_tool_name=None,
                   stream=False):
        from tensorrt_llm.serve.openai_protocol import ChatCompletionRequest
        from tensorrt_llm.serve.postprocess_handlers import ChatPostprocArgs

        request_kwargs = dict(
            model="test-model",
            messages=[{
                "role": "user",
                "content": "What is the weather in NYC?"
            }],
            tools=sample_tools,
            stream=stream,
        )
        if forced_tool_name is not None:
            request_kwargs["tool_choice"] = {
                "type": "function",
                "function": {
                    "name": forced_tool_name
                },
            }
        req = ChatCompletionRequest(**request_kwargs)
        args = ChatPostprocArgs.from_request(req)
        args.tool_parser = tool_parser
        args.num_prompt_tokens = 5
        return args

    @staticmethod
    def _fake_response(text, finish_reason="stop"):
        from types import SimpleNamespace
        output = SimpleNamespace(index=0,
                                 text=text,
                                 token_ids=[1, 2, 3],
                                 finish_reason=finish_reason,
                                 stop_reason=None,
                                 disaggregated_params=None)
        return SimpleNamespace(outputs=[output], cached_tokens=0)

    @staticmethod
    def _stream_deltas(args, chunks, finish_reason="stop"):
        """Feed text chunks through the streaming postprocessor.

        Returns the decoded SSE payloads (one dict per emitted chunk).
        """
        from types import SimpleNamespace

        from tensorrt_llm.serve.postprocess_handlers import \
            chat_stream_post_processor

        payloads = []
        for chunk_index, chunk in enumerate(chunks):
            last = chunk_index == len(chunks) - 1
            output = SimpleNamespace(
                index=0,
                text_diff=chunk,
                token_ids_diff=[chunk_index],
                logprobs_diff=[],
                finish_reason=finish_reason if last else None,
                stop_reason=None,
                length=chunk_index + 1,
                disaggregated_params=None,
            )
            rsp = SimpleNamespace(outputs=[output],
                                  cached_tokens=0,
                                  id="test-request",
                                  finished=last)
            for line in chat_stream_post_processor(rsp, args):
                payloads.append(json.loads(line[len("data: "):]))
        return payloads

    def test_forced_choice_k3_extracts_arguments(self, sample_tools):
        """The headline TRTLLM-15176 bug.

        A forced tool_choice must return the extracted JSON, not the raw
        preamble + XTML markup.
        """
        from tensorrt_llm.serve.postprocess_handlers import \
            chat_response_post_processor

        args = self._make_args(sample_tools,
                               tool_parser="kimi_k3",
                               forced_tool_name="get_weather")
        rsp = self._fake_response("Let me check. " + self.WEATHER_CALL_SECTION)

        choice = chat_response_post_processor(rsp, args).choices[0]

        assert choice.finish_reason == "tool_calls"
        assert len(choice.message.tool_calls) == 1
        function = choice.message.tool_calls[0].function
        assert function.name == "get_weather"
        assert json.loads(function.arguments) == {"location": "NYC"}
        assert choice.message.content == "Let me check. "

    def test_forced_choice_k3_name_mismatch_uses_request_name(
            self, sample_tools):
        """The caller chose the tool; a disagreeing model only earns a log."""
        from tensorrt_llm.serve.postprocess_handlers import \
            chat_response_post_processor

        args = self._make_args(sample_tools,
                               tool_parser="kimi_k3",
                               forced_tool_name="search_web")
        rsp = self._fake_response(self.WEATHER_CALL_SECTION)

        choice = chat_response_post_processor(rsp, args).choices[0]

        function = choice.message.tool_calls[0].function
        assert function.name == "search_web"
        assert json.loads(function.arguments) == {"location": "NYC"}

    def test_forced_choice_k3_no_markup_returns_content(self, sample_tools):
        """Return content when a K3 forced call produced no markup.

        Nothing constrains K3 forced calls; if the model emits no markup,
        return the text as content rather than garbage arguments.
        """
        from tensorrt_llm.serve.postprocess_handlers import \
            chat_response_post_processor

        args = self._make_args(sample_tools,
                               tool_parser="kimi_k3",
                               forced_tool_name="get_weather")
        rsp = self._fake_response("I cannot help with that.")

        choice = chat_response_post_processor(rsp, args).choices[0]

        assert choice.finish_reason == "stop"
        assert not choice.message.tool_calls
        assert choice.message.content == "I cannot help with that."

    def test_forced_choice_raw_passthrough_keeps_text_as_arguments(
            self, sample_tools):
        """Ungated parsers report the constrained arguments value.

        Parsers without ``extracts_forced_tool_calls`` rely on JSON-schema
        guided decoding, so the generated text is the arguments value and is
        reported as-is, with finish_reason="tool_calls".
        """
        from tensorrt_llm.serve.postprocess_handlers import \
            chat_response_post_processor

        args = self._make_args(sample_tools,
                               tool_parser="qwen3",
                               forced_tool_name="get_weather")
        rsp = self._fake_response('{"location": "NYC"}')

        choice = chat_response_post_processor(rsp, args).choices[0]

        assert choice.finish_reason == "tool_calls"
        function = choice.message.tool_calls[0].function
        assert function.name == "get_weather"
        assert function.arguments == '{"location": "NYC"}'

    def test_forced_choice_truncates_overrun_arguments(self, sample_tools):
        """A model that overruns the arguments must not leak the tail.

        Generation starts inside the tool call, so an unconstrained model
        closes the enclosing object, emits the parser's end tag and keeps
        talking. Only the arguments value may be reported, otherwise the
        caller cannot json.loads() it.
        """
        from tensorrt_llm.serve.postprocess_handlers import \
            chat_response_post_processor

        args = self._make_args(sample_tools,
                               tool_parser="qwen3",
                               forced_tool_name="get_weather")
        rsp = self._fake_response(
            ' {"location":"NYC"}}\n</tool_call>\n\nOkay, the user just said '
            '"Just say hi."\n</think>\n\nHello! How can I assist you today?')

        choice = chat_response_post_processor(rsp, args).choices[0]

        function = choice.message.tool_calls[0].function
        assert function.name == "get_weather"
        assert json.loads(function.arguments) == {"location": "NYC"}
        assert choice.finish_reason == "tool_calls"

    def test_forced_choice_incomplete_arguments_returns_content(
            self, sample_tools):
        """A truncated arguments value must not be reported as a tool call.

        Guided decoding constrains the shape but not the length: hitting the
        token budget leaves a partial JSON value. Reporting it as `arguments`
        would hand the caller something json.loads() rejects, and claiming
        finish_reason="tool_calls" would assert a call that never completed.
        """
        from tensorrt_llm.serve.postprocess_handlers import \
            chat_response_post_processor

        args = self._make_args(sample_tools,
                               tool_parser="qwen3",
                               forced_tool_name="get_weather")
        rsp = self._fake_response('{"location": "San Fra')

        choice = chat_response_post_processor(rsp, args).choices[0]

        assert not choice.message.tool_calls
        assert choice.message.content == '{"location": "San Fra'
        assert choice.finish_reason != "tool_calls"

    def test_forced_choice_empty_generation_returns_no_tool_call(
            self, sample_tools):
        """An empty generation must not become a tool call with empty args."""
        from tensorrt_llm.serve.postprocess_handlers import \
            chat_response_post_processor

        args = self._make_args(sample_tools,
                               tool_parser="qwen3",
                               forced_tool_name="get_weather")
        rsp = self._fake_response("")

        choice = chat_response_post_processor(rsp, args).choices[0]

        assert not choice.message.tool_calls
        assert choice.finish_reason != "tool_calls"

    def test_forced_choice_streaming_stops_at_end_of_arguments(
            self, sample_tools):
        """The stream stops emitting once the arguments value completes."""
        args = self._make_args(sample_tools,
                               tool_parser="qwen3",
                               forced_tool_name="get_weather",
                               stream=True)
        payloads = self._stream_deltas(
            args,
            ['{"location"', ':"NYC"}', '}\n</tool_call>\n', 'Hello there!'])

        deltas = [p["choices"][0]["delta"] for p in payloads if p["choices"]]
        tool_deltas = [d for d in deltas if d.get("tool_calls")]
        arguments = "".join(
            d["tool_calls"][0]["function"].get("arguments") or ""
            for d in tool_deltas)
        assert json.loads(arguments) == {"location": "NYC"}
        # Name and id are sent exactly once, on the opening delta.
        named = [
            d for d in tool_deltas if d["tool_calls"][0]["function"].get("name")
        ]
        assert len(named) == 1
        assert named[0]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert len([d for d in tool_deltas
                    if d["tool_calls"][0].get("id")]) == 1
        # A forced call produces no assistant text. Content here means the raw
        # generation -- including the overrun tail -- leaked into the message.
        assert not any(d.get("content") for d in deltas), (
            "forced call leaked content: "
            f"{[d.get('content') for d in deltas if d.get('content')]}")

    # Reasoning parsers, with the template kwargs that select it, that read
    # output without a closing tag as reasoning, because their templates
    # leave the prompt inside an open reasoning block.
    REASONING_AT_START_PARSERS = [
        pytest.param("deepseek-r1", None, id="deepseek-r1"),
        pytest.param("qwen3_5", None, id="qwen3_5"),
        pytest.param("nemotron-v3", None, id="nemotron-v3"),
        pytest.param("kimi_k25", None, id="kimi_k25"),
        pytest.param("deepseek_v4", {"thinking": True}, id="deepseek_v4"),
    ]

    @pytest.mark.parametrize("reasoning_parser,chat_template_kwargs",
                             REASONING_AT_START_PARSERS)
    def test_forced_choice_reasoning_at_start_keeps_arguments(
            self, sample_tools, reasoning_parser, chat_template_kwargs):
        """The constrained arguments value is never read as reasoning.

        The prompt ends inside the forced tool call, so the generated text is
        the arguments value even when the template also left a reasoning
        block open before it.
        """
        from tensorrt_llm.serve.postprocess_handlers import \
            chat_response_post_processor

        args = self._make_args(sample_tools,
                               tool_parser="qwen3",
                               forced_tool_name="get_weather")
        args.reasoning_parser = reasoning_parser
        args.chat_template_kwargs = chat_template_kwargs
        rsp = self._fake_response('{"location": "NYC"}')

        choice = chat_response_post_processor(rsp, args).choices[0]

        assert choice.finish_reason == "tool_calls"
        assert len(choice.message.tool_calls) == 1
        function = choice.message.tool_calls[0].function
        assert function.name == "get_weather"
        assert json.loads(function.arguments) == {"location": "NYC"}
        assert not choice.message.reasoning_content

    @pytest.mark.parametrize("reasoning_parser,chat_template_kwargs",
                             REASONING_AT_START_PARSERS)
    def test_forced_choice_streaming_reasoning_at_start_keeps_arguments(
            self, sample_tools, reasoning_parser, chat_template_kwargs):
        """Streamed constrained arguments are never read as reasoning."""
        args = self._make_args(sample_tools,
                               tool_parser="qwen3",
                               forced_tool_name="get_weather",
                               stream=True)
        args.reasoning_parser = reasoning_parser
        args.chat_template_kwargs = chat_template_kwargs
        payloads = self._stream_deltas(args, ['{"location"', ': "NYC"}'])

        deltas = [p["choices"][0]["delta"] for p in payloads if p["choices"]]
        tool_deltas = [d for d in deltas if d.get("tool_calls")]
        arguments = "".join(
            d["tool_calls"][0]["function"].get("arguments") or ""
            for d in tool_deltas)
        assert json.loads(arguments) == {"location": "NYC"}
        assert tool_deltas[0]["tool_calls"][0]["function"][
            "name"] == "get_weather"
        assert not any(d.get("reasoning_content") for d in deltas)
        finish_reasons = [
            p["choices"][0].get("finish_reason") for p in payloads
            if p["choices"]
        ]
        assert finish_reasons[-1] == "tool_calls"

    def test_forced_choice_k3_streaming_extracts(self, sample_tools):
        """Extract the forced call from a streamed K3 response.

        The preamble streams as content deltas and the extracted call as a
        tool_calls delta with the forced name.
        """
        args = self._make_args(sample_tools,
                               tool_parser="kimi_k3",
                               forced_tool_name="get_weather",
                               stream=True)
        section = self.WEATHER_CALL_SECTION
        payloads = self._stream_deltas(
            args, ["Let me check. ", section[:40], section[40:]])

        deltas = [p["choices"][0]["delta"] for p in payloads if p["choices"]]
        content = "".join(d.get("content") or "" for d in deltas)
        assert content == "Let me check. "
        tool_deltas = [d for d in deltas if d.get("tool_calls")]
        assert len(tool_deltas) == 1
        function = tool_deltas[0]["tool_calls"][0]["function"]
        assert function["name"] == "get_weather"
        assert json.loads(function["arguments"]) == {"location": "NYC"}
        finish_reasons = [
            p["choices"][0].get("finish_reason") for p in payloads
            if p["choices"]
        ]
        assert finish_reasons[-1] == "tool_calls"

    @pytest.mark.parametrize("chunk_size", [1, 4, 1000])
    def test_forced_mistral_stream_preserves_all_argument_deltas(
            self, sample_tools, chunk_size):
        args = self._make_args(sample_tools,
                               tool_parser="mistral_large_4",
                               forced_tool_name="get_weather",
                               stream=True)
        text = '[TOOL_CALLS]get_weather[ARGS]{"location": "Tokyo"}'
        payloads = self._stream_deltas(
            args,
            [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)])
        calls = [
            call for payload in payloads for choice in payload["choices"]
            for call in choice["delta"].get("tool_calls", [])
        ]
        assert sum("name" in call["function"] for call in calls) == 1
        arguments = "".join(call["function"].get("arguments", "")
                            for call in calls)
        assert json.loads(arguments) == {"location": "Tokyo"}

    @pytest.mark.parametrize("named", [False, True])
    @pytest.mark.parametrize("chunk_size", [None, 1, 1000])
    def test_native_mistral_postprocessing_call_count(self, sample_tools, named,
                                                      chunk_size):
        """Named choices return one call, so their grammar must enforce that."""
        from tensorrt_llm.serve.postprocess_handlers import \
            chat_response_post_processor

        args = self._make_args(
            sample_tools,
            tool_parser="mistral_large_4",
            forced_tool_name="get_weather" if named else None,
            stream=chunk_size is not None)
        if not named:
            args.tool_choice = "required"
        text = ('[TOOL_CALLS]get_weather[ARGS]{"location": "Paris"}'
                '[TOOL_CALLS]get_weather[ARGS]{"location": "Berlin"}')
        if chunk_size is None:
            choice = chat_response_post_processor(self._fake_response(text),
                                                  args).choices[0]
            arguments = [
                call.function.arguments for call in choice.message.tool_calls
            ]
        else:
            payloads = self._stream_deltas(args, [
                text[i:i + chunk_size] for i in range(0, len(text), chunk_size)
            ])
            fragments = {}
            for payload in payloads:
                for choice in payload["choices"]:
                    for call in choice["delta"].get("tool_calls", []):
                        index = call["index"]
                        fragments[index] = fragments.get(
                            index, "") + call["function"].get("arguments", "")
            arguments = [fragments[index] for index in sorted(fragments)]
        locations = [json.loads(argument)["location"] for argument in arguments]
        assert locations == (["Paris"] if named else ["Paris", "Berlin"])

    @pytest.mark.parametrize("named", [False, True])
    def test_non_streaming_calls_take_the_server_id_type(
            self, sample_tools, named):
        """Every response path draws its tool call ids from make_tool_call_id."""
        import re

        from tensorrt_llm.serve.postprocess_handlers import \
            chat_response_post_processor

        args = self._make_args(
            sample_tools,
            tool_parser="mistral_large_4",
            forced_tool_name="get_weather" if named else None)
        args.tool_call_id_type = "mistral"
        text = '[TOOL_CALLS]get_weather[ARGS]{"location": "Paris"}'
        choice = chat_response_post_processor(self._fake_response(text),
                                              args).choices[0]
        assert len(choice.message.tool_calls) == 1
        assert re.fullmatch(r"[A-Za-z0-9]{9}", choice.message.tool_calls[0].id)

    def test_streaming_early_end_flushes_buffered_call(self, sample_tools):
        """Flush the buffered call when an auto-choice stream ends early.

        A stream that ends before EOT still emits the buffered call via the
        finalization hook instead of dropping it.
        """
        args = self._make_args(sample_tools, tool_parser="kimi_k3", stream=True)
        truncated = self.WEATHER_CALL_SECTION[:-len(self.EOT)]
        payloads = self._stream_deltas(
            args, ["Sure. ", truncated[:30], truncated[30:]])

        deltas = [p["choices"][0]["delta"] for p in payloads if p["choices"]]
        tool_deltas = [d for d in deltas if d.get("tool_calls")]
        assert len(tool_deltas) == 1
        function = tool_deltas[0]["tool_calls"][0]["function"]
        assert function["name"] == "get_weather"
        assert json.loads(function["arguments"]) == {"location": "NYC"}
        finish_reasons = [
            p["choices"][0].get("finish_reason") for p in payloads
            if p["choices"]
        ]
        assert finish_reasons[-1] == "tool_calls"

    def test_forced_choice_k3_streaming_no_markup_is_content(
            self, sample_tools):
        """Streaming honest fallback: no markup means content, not a call."""
        args = self._make_args(sample_tools,
                               tool_parser="kimi_k3",
                               forced_tool_name="get_weather",
                               stream=True)
        payloads = self._stream_deltas(args, ["I cannot ", "help with that."])

        deltas = [p["choices"][0]["delta"] for p in payloads if p["choices"]]
        assert not any(d.get("tool_calls") for d in deltas)
        content = "".join(d.get("content") or "" for d in deltas)
        assert content == "I cannot help with that."
        finish_reasons = [
            p["choices"][0].get("finish_reason") for p in payloads
            if p["choices"]
        ]
        assert finish_reasons[-1] == "stop"


class TestChatStreamFinishChunk:
    """A streamed choice ends with a chunk of its own carrying the finish.

    Clients may stop reading a choice at its first ``finish_reason``, so
    output sharing that chunk -- the last content, or the closing fragment of
    a tool call's arguments -- would never reach them. Each case streams a few
    inline deltas through the real ``chat_stream_post_processor``; the last
    iteration finishes the choice.
    """

    SECTION = TestForcedToolChoicePostprocessing.WEATHER_CALL_SECTION
    # Cut before the end tag, so the parser releases the call only when the
    # stream finishes.
    UNCLOSED_SECTION = SECTION[:-len(TestForcedToolChoicePostprocessing.EOT)]
    WEATHER_CALL = ("get_weather", {"location": "NYC"})

    @staticmethod
    def _make_args(sample_tools,
                   tool_parser=None,
                   forced_tool_name=None,
                   **overrides):
        args = TestForcedToolChoicePostprocessing._make_args(
            sample_tools,
            tool_parser=tool_parser,
            forced_tool_name=forced_tool_name,
            stream=True)
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    @staticmethod
    def _stream(args, steps, finish_reason="stop", **final_fields):
        """Feed ``steps`` through ``chat_stream_post_processor``.

        Each step is the text one iteration generated, or a dict mapping each
        choice index to it. The last step finishes every choice, and its
        outputs also get ``final_fields``. Returns the decoded SSE payloads.
        """
        from types import SimpleNamespace

        from tensorrt_llm.serve.postprocess_handlers import \
            chat_stream_post_processor

        payloads = []
        for step_index, step in enumerate(steps):
            last = step_index == len(steps) - 1
            texts = step if isinstance(step, dict) else {0: step}
            outputs = []
            for index, text in texts.items():
                fields = dict(index=index,
                              text_diff=text,
                              token_ids_diff=[step_index],
                              logprobs_diff=[-0.5],
                              finish_reason=None,
                              stop_reason=None,
                              length=step_index + 1,
                              disaggregated_params=None)
                if last:
                    fields.update(finish_reason=finish_reason, **final_fields)
                outputs.append(SimpleNamespace(**fields))
            rsp = SimpleNamespace(outputs=outputs,
                                  cached_tokens=0,
                                  id="test-request",
                                  finished=last)
            for line in chat_stream_post_processor(rsp, args):
                payloads.append(json.loads(line[len("data: "):]))
        return payloads

    @staticmethod
    def _choices(payloads, index=0):
        return [
            choice for payload in payloads for choice in payload["choices"]
            if choice["index"] == index
        ]

    @staticmethod
    def _has_output(choice):
        delta = choice["delta"]
        return bool(
            delta.get("content") or delta.get("reasoning_content")
            or delta.get("tool_calls")
            or (choice.get("logprobs") or {}).get("content"))

    @staticmethod
    def _read_until_finish(payloads, index=0):
        """Return what a client has when it stops at the choice's finish.

        Such a client acts on the first ``finish_reason`` without reading the
        rest of that chunk. It keeps the content, the tool-call name and the
        tool-call arguments (parsed when they are complete JSON) of the
        chunks before it.
        """
        content = name = arguments = ""
        for choice in TestChatStreamFinishChunk._choices(payloads, index):
            if choice.get("finish_reason") is not None:
                try:
                    return content, name, json.loads(arguments)
                except json.JSONDecodeError:
                    return content, name, arguments
            content += choice["delta"].get("content") or ""
            for call in choice["delta"].get("tool_calls") or []:
                function = call.get("function") or {}
                name += function.get("name") or ""
                arguments += function.get("arguments") or ""
        raise AssertionError(f"choice {index} never received a finish_reason")

    @pytest.mark.parametrize(
        "tool_parser, forced_tool_name, steps, expected",
        [
            pytest.param("qwen3",
                         "get_weather", ['{"location"', ': "NY', 'C"}'],
                         ("", *WEATHER_CALL),
                         id="forced_call_arguments_in_fragments"),
            pytest.param(
                "kimi_k3",
                None, ["Sure. ", UNCLOSED_SECTION[:30], UNCLOSED_SECTION[30:]],
                ("Sure. ", *WEATHER_CALL),
                id="k3_call_flushed_at_finish"),
            pytest.param("kimi_k3",
                         "get_weather",
                         ["Let me check. ", SECTION[:40], SECTION[40:]],
                         ("Let me check. ", *WEATHER_CALL),
                         id="forced_k3_call"),
            pytest.param(None,
                         None, ["Good ", "morning"], ("Good morning", "", ""),
                         id="content"),
        ],
    )
    def test_finish_reason_arrives_on_its_own_empty_chunk(
            self, sample_tools, tool_parser, forced_tool_name, steps, expected):
        args = self._make_args(sample_tools,
                               tool_parser=tool_parser,
                               forced_tool_name=forced_tool_name)
        payloads = self._stream(args, steps)

        assert self._read_until_finish(payloads) == expected, (
            "a client that stops reading at finish_reason must already have "
            "all of the content and every tool-call fragment")
        choices = self._choices(payloads)
        last_output = [c for c in choices if self._has_output(c)][-1]
        assert last_output.get("finish_reason") is None, (
            "the last chunk with output must not carry finish_reason")
        *earlier, last = choices
        early_finishes = [c for c in earlier if c.get("finish_reason")]
        assert not early_finishes, "only the last chunk may carry finish_reason"
        assert last.get("finish_reason") and last["delta"] == {}, (
            "the last chunk must carry finish_reason with an empty delta")

    def test_a_finish_without_new_output_stays_one_chunk(self, sample_tools):
        choices = self._choices(
            self._stream(self._make_args(sample_tools),
                         ["Good ", "morning", ""]))

        assert choices[-2]["delta"]["content"] == "morning"
        assert choices[-2].get("finish_reason") is None
        assert choices[-1]["finish_reason"] == "stop"
        assert not self._has_output(choices[-1])

    def test_continuous_usage_is_on_the_output_and_the_finish_chunk(
            self, sample_tools):
        from tensorrt_llm.serve.openai_protocol import StreamOptions

        args = self._make_args(sample_tools,
                               stream_options=StreamOptions(
                                   include_usage=True,
                                   continuous_usage_stats=True))
        payloads = self._stream(args, ["Good ", "morning"],
                                finish_reason="length")

        *_, output_chunk, finish_chunk, usage_chunk = payloads
        assert output_chunk["choices"][0]["delta"]["content"] == "morning"
        assert "finish_reason" not in output_chunk["choices"][0]
        assert finish_chunk["choices"] == [{
            "index": 0,
            "delta": {},
            "finish_reason": "length"
        }]
        assert usage_chunk["choices"] == []
        # Every chunk of such a stream reports the usage so far.
        assert all(payload.get("usage") for payload in payloads)
        assert output_chunk["usage"] == finish_chunk["usage"]
        assert finish_chunk["usage"]["completion_tokens"] == 2

    def test_final_reasoning_precedes_the_finish_chunk(self, sample_tools):
        # deepseek-r1 reads all output before "</think>" as reasoning, so the
        # last delta carries reasoning_content and no content.
        args = self._make_args(sample_tools, reasoning_parser="deepseek-r1")
        *earlier, last = self._choices(self._stream(args,
                                                    ["Let me ", "think."]))

        assert earlier[-1]["delta"]["reasoning_content"] == "think."
        assert not earlier[-1]["delta"].get("content")
        assert not [c for c in earlier if c.get("finish_reason")]
        assert last == {"index": 0, "delta": {}, "finish_reason": "stop"}

    @pytest.mark.parametrize(
        "steps, content, token",
        [
            pytest.param(
                ["Good ", "morning"], "morning", "<1>", id="with_final_text"),
            # The last token decodes to no text but still has logprobs.
            pytest.param(
                ["Good ", "morning", ""], "", "<2>", id="without_final_text"),
        ],
    )
    def test_logprobs_stay_with_the_output_and_the_stop_with_the_finish(
            self, sample_tools, steps, content, token):
        from types import SimpleNamespace

        args = self._make_args(
            sample_tools,
            return_logprobs=True,
            tokenizer=SimpleNamespace(decode=lambda token_id: f"<{token_id}>"),
            return_spec_decode_stats=True)
        counters = SimpleNamespace(spec_dec_totals=(3, 4),
                                   per_pos_accepted=[2, 1],
                                   per_pos_drafted=[2, 2])
        payloads = self._stream(args,
                                steps,
                                stop_reason="END",
                                _spec_dec_counters=counters)

        *_, output_chunk, finish_chunk = payloads
        output_choice, = output_chunk["choices"]
        finish_choice, = finish_chunk["choices"]
        assert (output_choice["delta"].get("content") or "") == content
        tokens = [e["token"] for e in output_choice["logprobs"]["content"]]
        assert tokens == [token]
        for key in ("finish_reason", "stop_reason", "speculative_decoding"):
            assert key not in output_choice
        assert finish_choice["delta"] == {}
        assert "logprobs" not in finish_choice
        assert finish_choice["finish_reason"] == "stop"
        assert finish_choice["stop_reason"] == "END"
        assert finish_choice["speculative_decoding"][
            "total_accepted_draft_tokens"] == 3

    def test_each_choice_ends_with_its_own_finish_chunk(self, sample_tools):
        args = self._make_args(sample_tools, num_choices=2)
        steps = [{0: "Good ", 1: "Good "}, {0: "morning", 1: "evening"}]
        payloads = self._stream(args, steps)

        for index, text in ((0, "Good morning"), (1, "Good evening")):
            *earlier, last = self._choices(payloads, index)
            assert not [c for c in earlier if c.get("finish_reason")]
            assert last == {
                "index": index,
                "delta": {},
                "finish_reason": "stop"
            }
            assert self._read_until_finish(payloads, index) == (text, "", "")


class TestConfigureParserSpecialTokenDecoding:
    """Test parser-specific detokenization settings in the OpenAI server."""

    @staticmethod
    def _configure(reasoning_parser_name: str | None = None,
                   tool_parser_name: str | None = None,
                   has_tools: bool = False) -> SamplingParams:
        from tensorrt_llm.serve.openai_server import \
            _configure_parser_special_token_decoding

        sampling_params = SamplingParams()
        _configure_parser_special_token_decoding(
            sampling_params,
            reasoning_parser_name=reasoning_parser_name,
            tool_parser_name=tool_parser_name,
            has_tools=has_tools)
        return sampling_params

    def test_kimi_k3_reasoning_parser_preserves_compact_xtml(self) -> None:
        sampling_params = self._configure(reasoning_parser_name="kimi_k3")

        assert sampling_params.skip_special_tokens is False
        assert sampling_params.spaces_between_special_tokens is False

    def test_kimi_k3_tool_parser_preserves_compact_xtml(self) -> None:
        sampling_params = self._configure(tool_parser_name="KIMI_K3",
                                          has_tools=True)

        assert sampling_params.skip_special_tokens is False
        assert sampling_params.spaces_between_special_tokens is False

    def test_tool_parser_does_not_apply_without_tools(self) -> None:
        sampling_params = self._configure(tool_parser_name="kimi_k3")

        assert sampling_params.skip_special_tokens is True
        assert sampling_params.spaces_between_special_tokens is True

    def test_other_raw_token_parser_keeps_spacing_contract(self) -> None:
        sampling_params = self._configure(tool_parser_name="deepseek_v32",
                                          has_tools=True)

        assert sampling_params.skip_special_tokens is False
        assert sampling_params.spaces_between_special_tokens is True

    @pytest.mark.parametrize(
        "reasoning_parser, tool_parser, with_tools, skip, spaces",
        [
            ("kimi_k3", "kimi_k3", True, False, False),
            ("kimi_k3", None, False, False, False),
            (None, "deepseek_v32", True, False, True),
            (None, "deepseek_v32", False, True, True),
            (None, None, True, True, True),
        ],
    )
    def test_the_responses_route_applies_it(self, monkeypatch, reasoning_parser,
                                            tool_parser, with_tools, skip,
                                            spaces) -> None:
        """/v1/responses detokenizes for the parsers as chat completions does.

        Without it Kimi-K3's tags arrive with their special tokens dropped or
        spaced apart, and its tool calls reach the client as message text.
        """
        import asyncio
        from types import SimpleNamespace

        import tensorrt_llm.serve.openai_server as server_module
        from tensorrt_llm.serve.openai_protocol import ResponsesRequest
        from tensorrt_llm.serve.openai_server import OpenAIServer

        async def fake_preprocess(**kwargs):
            return [1, 2, 3], SamplingParams()

        monkeypatch.setattr(server_module, "responses_api_request_preprocess",
                            fake_preprocess)
        submitted = []

        def generate_async(*, sampling_params, **kwargs):
            submitted.append(sampling_params)
            raise RuntimeError("stop after submission")

        server = object.__new__(OpenAIServer)
        server.model = "test-model"
        server.enable_store = False
        server.use_harmony = False
        server.tokenizer = None
        server.model_config = None
        server.processor = None
        server.multimodal_server_config = None
        server.chat_template = None
        server.allow_request_chat_template = False
        server.tool_parser = tool_parser
        server.metrics_collector = None
        server.conversation_store = None
        server.generator = SimpleNamespace(args=SimpleNamespace(
            reasoning_parser=reasoning_parser, num_postprocess_workers=0),
                                           generate_async=generate_async)
        raw_request = SimpleNamespace(state=SimpleNamespace(), headers={})
        tools = [{
            "type": "function",
            "name": "exec_command",
            "parameters": {
                "type": "object"
            }
        }] if with_tools else None
        request = ResponsesRequest(model="test-model", input="hi", tools=tools)

        asyncio.run(server.openai_responses(request, raw_request))

        (sampling_params, ) = submitted
        assert sampling_params.skip_special_tokens is skip
        assert sampling_params.spaces_between_special_tokens is spaces


# ============================================================================
# Forced tool call: argument truncation — TRTLLM-12758
# ============================================================================


class TestParserExtractsForcedToolCalls:
    """Routing between the two forced-call strategies.

    Parsers that extract forced calls from their own markup must NOT be sent
    down the grammar path: none of them supports structural tags, so the
    server would reject every forced request against them and the extraction
    path in the post-processor would be unreachable.
    """

    def test_kimi_k3_is_routed_to_extraction(self) -> None:
        from tensorrt_llm.serve.openai_server import \
            _parser_extracts_forced_tool_calls

        assert _parser_extracts_forced_tool_calls("kimi_k3") is True
        # Guard the premise: K3 has no structural-tag support, so without the
        # routing above it would be rejected outright.
        from tensorrt_llm.serve.parsers.tool.tool_parser_factory import \
            ToolParserFactory
        assert ToolParserFactory.parsers["kimi_k3"]().supports_structural_tag(
        ) is False

    def test_json_parsers_use_the_grammar_path(self) -> None:
        from tensorrt_llm.serve.openai_server import \
            _parser_extracts_forced_tool_calls

        assert _parser_extracts_forced_tool_calls("qwen3") is False
        assert _parser_extracts_forced_tool_calls(None) is False
        assert _parser_extracts_forced_tool_calls("not_a_parser") is False


class TestForcedToolArgumentsEnd:
    """Test ``forced_tool_arguments_end`` from postprocess_handlers.

    The forced-call path prefix-injects ``{"name": X, "arguments":`` into the
    prompt, so generation begins inside a tool-call object. Whatever the model
    produces after the arguments value -- the enclosing ``}``, the parser's end
    tag, reasoning, ordinary prose -- must not be reported as ``arguments``.
    """

    def test_returns_none_for_incomplete_json(self) -> None:
        assert forced_tool_arguments_end('{"location": "San Fra') is None

    def test_returns_none_for_empty_or_blank(self) -> None:
        assert forced_tool_arguments_end("") is None
        assert forced_tool_arguments_end("   ") is None

    def test_exact_json_consumes_everything(self) -> None:
        text = '{"location": "Paris"}'
        assert forced_tool_arguments_end(text) == len(text)

    def test_skips_leading_whitespace(self) -> None:
        text = '  {"location": "Paris"}'
        assert forced_tool_arguments_end(text) == len(text)

    def test_truncates_model_overrun(self) -> None:
        """Regression for the observed CI failure.

        The model closed the enclosing tool-call object, emitted the end tag,
        then carried on with reasoning and a chat reply. Only the leading
        arguments object may survive.
        """
        overrun = (' {"location":"Hello", "unit":"fahrenheit"}}\n</tool_call>\n'
                   '\nOkay, the user just said "Just say hi."\n</think>\n\n'
                   'Hello! How can I assist you today?')
        end = forced_tool_arguments_end(overrun)
        assert end is not None
        arguments = overrun[:end]
        # Must be parseable on its own -- this is exactly what the failing
        # test did with ``json.loads(forced_call.function.arguments)``.
        assert json.loads(arguments) == {
            "location": "Hello",
            "unit": "fahrenheit",
        }

    def test_streaming_incremental_cutoff(self) -> None:
        """Feeding the overrun in chunks yields the same arguments and stops."""
        chunks = [
            ' {"location":', '"Hello", "unit"', ':"fahrenheit"}', '}\n</tool_',
            'call>\n\nHello!'
        ]
        buffered, sent_len, done, streamed = "", 0, False, ""
        for chunk in chunks:
            if done:
                continue
            buffered += chunk
            end = forced_tool_arguments_end(buffered)
            limit = len(buffered) if end is None else end
            if end is not None:
                done = True
            streamed += buffered[sent_len:limit]
            sent_len = max(sent_len, limit)
        assert done, "stream never detected the end of the arguments"
        assert json.loads(streamed) == {
            "location": "Hello",
            "unit": "fahrenheit",
        }


class TestUnparsedToolCallWarning:
    """A detected-but-unparsed tool call must leave a diagnostic in the logs.

    When ``has_tool_call`` is true but the parser extracts zero calls, the
    request still returns 200 and the response carries no tool call, which a
    client cannot tell apart from the model choosing not to call a tool
    (GitHub issue #17917). The serving layer therefore logs one warning per
    parser name on the non-streaming path.
    """

    class _MarkupOnlyParser(BaseToolParser):
        """Recognises its marker but never extracts a call."""

        def __init__(self) -> None:
            super().__init__()
            self.bot_token = "<tool_call>"
            self.eot_token = "</tool_call>"

        def has_tool_call(self, text: str) -> bool:
            """Report the marker as present whenever ``bot_token`` occurs."""
            return self.bot_token in text

        def detect_and_parse(
                self, text: str,
                tools: list[ChatCompletionToolsParam]) -> StreamingParseResult:
            """Always fail to extract a call from the complete text."""
            return StreamingParseResult(normal_text="", calls=[])

        def parse_streaming_increment(
                self, new_text: str,
                tools: list[ChatCompletionToolsParam]) -> StreamingParseResult:
            """Always fail to extract a call from a streamed increment."""
            return StreamingParseResult(normal_text="", calls=[])

        def structure_info(self) -> Callable[[str], StructureInfo]:
            """Return a trivial structure for the test marker."""
            return lambda name: StructureInfo(
                begin="<tool_call>", end="</tool_call>", trigger="<tool_call>")

    _PARSER_NAME = "markup_only_test_parser"
    # A second registration of the same parser class: the warning is keyed by
    # the configured parser name, so two names must not de-duplicate together.
    _OTHER_PARSER_NAME = "markup_only_test_parser_other"
    _TEXT_WITH_MARKUP = "<tool_call><function=get_weather></function></tool_call>"

    @pytest.fixture(autouse=True)
    def _register_parser(self) -> Iterator[None]:
        """Register the markup-only parsers with the factory for each test."""
        from tensorrt_llm.serve.parsers.tool import TOOL_PARSERS

        with TOOL_PARSERS.isolated({
                self._PARSER_NAME:
                self._MarkupOnlyParser,
                self._OTHER_PARSER_NAME:
                self._MarkupOnlyParser,
        }):
            yield

    @staticmethod
    def _chat_args(tool_parser: str) -> ChatPostprocArgs:
        """Build Chat Completions postproc args with one tool and ``tool_parser``."""
        args = ChatPostprocArgs(role="assistant", model="test-model")
        args.tool_parser = tool_parser
        args.tools = _make_tools(("get_weather", _SCHEMA_LOCATION))
        return args

    @staticmethod
    def _patched_logger() -> AbstractContextManager[Mock]:
        """Patch the logger the warning helper writes to."""
        from unittest.mock import patch

        return patch("tensorrt_llm.serve.parsers.tool.base_tool_parser.logger")

    def test_chat_non_streaming_warns_and_names_parser(self) -> None:
        """Chat, non-streaming: one warning that names the parser and the flag."""
        from tensorrt_llm.serve.postprocess_handlers import apply_tool_parser

        args = self._chat_args(self._PARSER_NAME)
        with self._patched_logger() as mock_logger:
            _, calls = apply_tool_parser(args,
                                         0,
                                         self._TEXT_WITH_MARKUP,
                                         streaming=False)

        assert calls == []
        assert mock_logger.warning_once.call_count == 1
        message = mock_logger.warning_once.call_args.args[0]
        assert self._PARSER_NAME in message
        assert "--tool_parser" in message
        # De-duplicated per parser: a misconfigured server must not log once
        # per request.
        assert mock_logger.warning_once.call_args.kwargs["key"] == (
            self._PARSER_NAME)

    def test_chat_non_streaming_silent_without_markup(self) -> None:
        """Chat, non-streaming: plain text without markup stays silent."""
        from tensorrt_llm.serve.postprocess_handlers import apply_tool_parser

        args = self._chat_args(self._PARSER_NAME)
        with self._patched_logger() as mock_logger:
            apply_tool_parser(args, 0, "The weather is sunny.", streaming=False)

        mock_logger.warning_once.assert_not_called()

    def test_chat_non_streaming_silent_when_calls_extracted(self) -> None:
        """Chat, non-streaming: a successfully parsed call stays silent."""
        from tensorrt_llm.serve.postprocess_handlers import apply_tool_parser

        args = self._chat_args("qwen3")
        # Qwen3 wraps the call as "<tool_call>\n{...}\n</tool_call>": its
        # bot/eot tokens carry the newlines, so a newline-less payload is not
        # recognised as markup at all and would make this case pass for the
        # wrong reason.
        text = ('<tool_call>\n{"name": "get_weather", '
                '"arguments": {"location": "Paris"}}\n</tool_call>')
        assert Qwen3ToolParser().has_tool_call(text), (
            "the silence below must come from the extracted call, not from "
            "the parser failing to detect the markup")
        with self._patched_logger() as mock_logger:
            _, calls = apply_tool_parser(args, 0, text, streaming=False)

        assert len(calls) == 1
        mock_logger.warning_once.assert_not_called()

    def test_chat_streaming_path_is_out_of_scope(self) -> None:
        """Chat, streaming: the warning is not emitted on the streaming path."""
        from tensorrt_llm.serve.postprocess_handlers import apply_tool_parser

        args = self._chat_args(self._PARSER_NAME)
        with self._patched_logger() as mock_logger:
            apply_tool_parser(args,
                              0,
                              self._TEXT_WITH_MARKUP,
                              streaming=True,
                              finished=True)

        mock_logger.warning_once.assert_not_called()

    def test_responses_non_streaming_warns_and_names_parser(self) -> None:
        """Responses, non-streaming: one warning that names the parser."""
        from tensorrt_llm.serve.responses_utils import _apply_tool_parser

        tools = _make_tools(("get_weather", _SCHEMA_LOCATION))
        with self._patched_logger() as mock_logger:
            _, calls = _apply_tool_parser(self._PARSER_NAME,
                                          tools,
                                          0,
                                          self._TEXT_WITH_MARKUP,
                                          streaming=False)

        assert calls == []
        assert mock_logger.warning_once.call_count == 1
        assert self._PARSER_NAME in mock_logger.warning_once.call_args.args[0]

    def test_responses_non_streaming_silent_without_markup(self) -> None:
        """Responses, non-streaming: plain text without markup stays silent."""
        from tensorrt_llm.serve.responses_utils import _apply_tool_parser

        tools = _make_tools(("get_weather", _SCHEMA_LOCATION))
        with self._patched_logger() as mock_logger:
            _apply_tool_parser(self._PARSER_NAME,
                               tools,
                               0,
                               "The weather is sunny.",
                               streaming=False)

        mock_logger.warning_once.assert_not_called()

    def test_responses_non_streaming_silent_when_calls_extracted(self) -> None:
        """Responses, non-streaming: a successfully parsed call stays silent."""
        from tensorrt_llm.serve.responses_utils import _apply_tool_parser

        tools = _make_tools(("get_weather", _SCHEMA_LOCATION))
        text = ('<tool_call>\n{"name": "get_weather", '
                '"arguments": {"location": "Paris"}}\n</tool_call>')
        assert Qwen3ToolParser().has_tool_call(text), (
            "the silence below must come from the extracted call, not from "
            "the parser failing to detect the markup")
        with self._patched_logger() as mock_logger:
            _, calls = _apply_tool_parser("qwen3",
                                          tools,
                                          0,
                                          text,
                                          streaming=False)

        assert len(calls) == 1
        mock_logger.warning_once.assert_not_called()

    def test_responses_streaming_path_is_out_of_scope(self) -> None:
        """Responses, streaming: the warning is not emitted while streaming."""
        from tensorrt_llm.serve.responses_utils import _apply_tool_parser

        tools = _make_tools(("get_weather", _SCHEMA_LOCATION))
        with self._patched_logger() as mock_logger:
            _apply_tool_parser(self._PARSER_NAME,
                               tools,
                               0,
                               self._TEXT_WITH_MARKUP,
                               streaming=True)

        mock_logger.warning_once.assert_not_called()

    def test_warning_is_keyed_per_parser(self) -> None:
        """Two misconfigured parsers each warn under their own key.

        ``warning_once`` keeps one message per key, so passing the parser
        name as the key is what lets a second misconfigured parser still be
        reported instead of being silenced by the first one's message.
        """
        from tensorrt_llm.serve.postprocess_handlers import apply_tool_parser

        with self._patched_logger() as mock_logger:
            for parser_name in (self._PARSER_NAME, self._OTHER_PARSER_NAME):
                apply_tool_parser(self._chat_args(parser_name),
                                  0,
                                  self._TEXT_WITH_MARKUP,
                                  streaming=False)

        keys = [
            call.kwargs["key"]
            for call in mock_logger.warning_once.call_args_list
        ]
        assert keys == [self._PARSER_NAME, self._OTHER_PARSER_NAME]


# ============================================================================
# GLM parsers: streaming reports what detect_and_parse reports
# ============================================================================


def _glm_tool(name, properties=None, definitions=None):
    """One declared tool; `properties` is its JSON-schema property map.

    `definitions` adds keywords such as ``$defs`` to the parameters schema.
    """
    return ChatCompletionToolsParam(type="function",
                                    function=FunctionDefinition(
                                        name=name,
                                        parameters={
                                            "type": "object",
                                            "properties": properties or {},
                                            **(definitions or {}),
                                        }))


def _glm_typed_tool(name, **types):
    """A tool whose properties are declared with the given JSON types."""
    return _glm_tool(name, {key: dict(type=t) for key, t in types.items()})


AGENT_TOOLS = [
    _glm_tool(name) for name in ("exec_command", "apply_patch", "update_plan",
                                 "spawn_agent", "followup_task", "exec")
]

# (emitted name, the name the call is delivered under).
MANGLED_NAMES = [
    # A group qualifier the declaration lacks.
    ("functions.exec_command", "exec_command"),
    ("collaboration.spawn_agent", "spawn_agent"),
    ("functions.collaboration.followup_task", "followup_task"),
    # An unbalanced tag fused onto an otherwise exact name.
    ("apply_patch</arg_value>", "apply_patch"),
    ("exec</arg_value>", "exec"),
    ("<tool_call>exec_command", "exec_command"),
    ("coll</arg_value><tool_call>collaboration.spawn_agent", "spawn_agent"),
    # Declared and unknown names are delivered as written.
    ("exec_command", "exec_command"),
    ("no_such_tool", "no_such_tool"),
    ("my_exec_command", "my_exec_command"),
]

# Prose and code in the name position, mostly mentioning a declared tool; none
# is a call.
PROSE_NAMES = [
    "ops_check - re-querying for current status. Since my last report",
    "exec_command depended on the tools. Let me use the correct approach",
    "exec_sudo_command onCompleteCommand=\"export SKILLS_DIR=/x\"",
    "collaboration.immediately_agent(\"target\" => \"/root/builder\")",
    "exec_command(cmd=\"cat /workspace/kernel.cu\"",
    "exec command",
]


def _chunkings(text):
    """(label, chunks): whole, per character, fixed sizes, every two-way split."""
    yield "arriving whole", [text]
    yield "one character per delta", list(text)
    for size in (2, 3, 5, 8, 13, 40):
        yield f"{size} characters per delta", [
            text[i:i + size] for i in range(0, len(text), size)
        ]
    for i in range(1, len(text)):
        yield f"split at {i}", [text[:i], text[i:]]


def _glm_raw_call(parser_cls, name, argument_text):
    """One call around `argument_text`; GLM-4.5 ends the name with a newline."""
    newline = "\n" if parser_cls is Glm4ToolParser else ""
    return f"<tool_call>{name}{newline}{argument_text}</tool_call>"


def _glm_pairs(*pairs, separator=""):
    return "".join(
        f"<arg_key>{key}</arg_key>{separator}<arg_value>{value}</arg_value>"
        f"{separator}" for key, value in pairs)


def _glm_call(parser_cls, name, *pairs):
    """One call in `parser_cls`'s own markup."""
    separator = "\n" if parser_cls is Glm4ToolParser else ""
    return _glm_raw_call(parser_cls, name,
                         _glm_pairs(*pairs, separator=separator))


def _glm_stream(parser_cls, chunks, tools):
    """(text, [(name, arguments)]) from the increments plus `finish`.

    Each call must arrive complete, as one item with its name and arguments.
    """
    parser = parser_cls()
    results = [parser.parse_streaming_increment(c, tools) for c in chunks]
    results.append(parser.finish(tools))
    calls = [call for result in results for call in result.calls]
    assert [c.tool_index for c in calls] == list(range(len(calls)))
    assert not parser.current_tool_name_sent
    return ("".join(r.normal_text for r in results), [(c.name, c.parameters)
                                                      for c in calls])


def _glm_parity(parser_cls, text, tools, chunkings=None):
    """Assert every chunking streams detect_and_parse's text and calls.

    Returns the whole-text normal text and its [(name, arguments)].
    """
    whole = parser_cls().detect_and_parse(text, tools)
    expected = [(c.name, json.loads(c.parameters)) for c in whole.calls]
    for label, chunks in chunkings or _chunkings(text):
        normal, calls = _glm_stream(parser_cls, chunks, tools)
        assert [(n, json.loads(a)) for n, a in calls] == expected, label
        assert normal.strip() == whole.normal_text, label
    return whole.normal_text, expected


# The definitions the "$ref" schemas below name, laid out as schema generators
# such as Pydantic emit nested models and enums (draft-07 uses `definitions`),
# plus names that a reference must percent-encode or escape.
_GLM_DEFINITIONS = {
    "$defs": {
        "Opts": {
            "type": "object",
            "properties": {
                "verbose": {
                    "type": "boolean"
                }
            }
        },
        "Mode": {
            "enum": ["fast", "1"]
        },
        "Loop": {
            "$ref": "#/$defs/Loop"
        },
        "My Opts": {
            "type": "object"
        },
        "My/Opts": {
            "type": "object"
        },
        "Choices": {
            "anyOf": [{
                "type": "object"
            }, {
                "type": "string"
            }]
        },
    },
    "definitions": {
        "Opts": {
            "type": "object"
        }
    },
}

_GLM_SCHEMAS = {
    kind: dict(type=kind)
    for kind in ("string", "integer", "number", "boolean", "object", "array",
                 "null")
}
_GLM_SCHEMAS.update({
    "any": {},
    "none": None,
    "$ref object": {
        "$ref": "#/$defs/Opts"
    },
    "$ref object, described": {
        "$ref": "#/$defs/Opts",
        "description": "options"
    },
    "allOf $ref object": {
        "allOf": [{
            "$ref": "#/$defs/Opts"
        }],
        "description": "options"
    },
    "optional $ref object": {
        "anyOf": [{
            "$ref": "#/$defs/Opts"
        }, {
            "type": "null"
        }],
        "default": None
    },
    "definitions $ref object": {
        "$ref": "#/definitions/Opts"
    },
    "$ref enum": {
        "$ref": "#/$defs/Mode"
    },
    "optional $ref enum": {
        "anyOf": [{
            "$ref": "#/$defs/Mode"
        }, {
            "type": "null"
        }]
    },
    "dangling $ref": {
        "$ref": "#/$defs/Missing"
    },
    "cyclic $ref": {
        "$ref": "#/$defs/Loop"
    },
    "$ref percent-encoded name": {
        "$ref": "#/$defs/My%20Opts"
    },
    "$ref percent-encoded escape": {
        "$ref": "#/$defs/My%7E1Opts"
    },
    "$ref invalid encoding": {
        "$ref": "#/$defs/%FF"
    },
    "$ref array index": {
        "$ref": "#/$defs/Choices/anyOf/0"
    },
    "$ref array index, leading zero": {
        "$ref": "#/$defs/Choices/anyOf/00"
    },
    "$ref array index, out of range": {
        "$ref": "#/$defs/Choices/anyOf/2"
    },
    "$ref array index, past the end": {
        "$ref": "#/$defs/Choices/anyOf/-"
    },
    "$ref array index, superscript digit": {
        "$ref": "#/$defs/Choices/anyOf/²"
    },
    "$ref array index, non-ASCII decimal digit": {
        "$ref": "#/$defs/Choices/anyOf/٠"
    },
})

# Declared strings, and values with no resolvable type, are delivered verbatim,
# whatever they look like, markup included.
_GLM_STRING_VALUES = [
    "99797", "true", "1e3", "null", "0099797", " padded \n", "", "北京",
    'say "hi"', "C:\\Users\\test.txt", "line one\nline two", '{"k": "v"}',
    'echo "}" >> a.json', "printf '{\"a\": [1, 2]}' | jq .",
    'let s = "</arg_value>"; run(s)', "a</arg_value>b",
    "ends with the tag</arg_value>", "</arg_value> starts with it",
    "two</arg_value>of</arg_value>them", "tag then newline</arg_value>\nmore",
    "</arg_valueX>", "<arg_key>not a key</arg_key>", "<b>bold</b>",
    "1 < 2 && 3 > 2", "struct MMA_Traits<SM100_MMA_F16BF16_(TS|SS)<", "<",
    "a<<b<<<c<", "closes with </", "almost the tag </arg_valu",
    "almost the whole tag </arg_value", "a</arg_value><"
]

# (raw value, schema, delivered value). A declared string and a value with no
# resolvable type ("none", "any", a "$ref" that names no definition) are
# delivered as written; other declared types decode, keeping the text when the
# result is not strict JSON. A "$ref" is typed by the definition it names.
_GLM_TYPED_VALUES = [(value, schema, value) for schema in ("string", "none")
                     for value in _GLM_STRING_VALUES]
_GLM_TYPED_VALUES += [
    ("42", "integer", 42),
    ('"42"', "integer", 42),
    ("1.5", "number", 1.5),
    ("1e308", "number", 1e308),
    ("1e309", "number", "1e309"),
    ("-1e309", "integer", "-1e309"),
    ("NaN", "number", "NaN"),
    ("-Infinity", "number", "-Infinity"),
    ("true", "boolean", True),
    ("{}", "object", {}),
    ('{"a": 1e308}', "object", dict(a=1e308)),
    ('{"a": 1e309}', "object", '{"a": 1e309}'),
    ('{"k": "x</arg_value>y"}', "object", dict(k="x</arg_value>y")),
    ('[{\\"id\\": \\"1\\"}]', "array", [dict(id="1")]),
    ("['a', 'b']", "array", ["a", "b"]),
    ("...", "array", "..."),
    ("{1, 2}", "object", "{1, 2}"),
    ("{['a']: 1}", "object", "{['a']: 1}"),
    ("1j", "number", "1j"),
    ("b'x'", "array", "b'x'"),
    ("not json", "object", "not json"),
    ("null", "null", None),
    ("8000", "null", 8000),
    ("8000", "none", "8000"),
    ('{"a": [1, 2]}', "none", '{"a": [1, 2]}'),
    ("ls -la", "none", "ls -la"),
    ("NaN", "none", "NaN"),
    ("'single'", "none", "'single'"),
    ('{"a": 1}', "any", '{"a": 1}'),
    ('{"verbose": true}', "$ref object", dict(verbose=True)),
    ('{"verbose": true}', "$ref object, described", dict(verbose=True)),
    ('{"verbose": true}', "allOf $ref object", dict(verbose=True)),
    ('{"verbose": true}', "optional $ref object", dict(verbose=True)),
    ('{"verbose": true}', "definitions $ref object", dict(verbose=True)),
    ("1", "$ref enum", "1"),
    ("1", "optional $ref enum", "1"),
    ('{"a": 1}', "dangling $ref", '{"a": 1}'),
    ('{"a": 1}', "cyclic $ref", '{"a": 1}'),
    ('{"verbose": true}', "$ref percent-encoded name", dict(verbose=True)),
    ('{"verbose": true}', "$ref percent-encoded escape", dict(verbose=True)),
    ('{"a": 1}', "$ref invalid encoding", '{"a": 1}'),
    ('{"a": 1}', "$ref array index", dict(a=1)),
    ('{"a": 1}', "$ref array index, leading zero", '{"a": 1}'),
    ('{"a": 1}', "$ref array index, out of range", '{"a": 1}'),
    ('{"a": 1}', "$ref array index, past the end", '{"a": 1}'),
    ('{"a": 1}', "$ref array index, superscript digit", '{"a": 1}'),
    ('{"a": 1}', "$ref array index, non-ASCII decimal digit", '{"a": 1}'),
]

_GLM_VALUES = sorted({row[0] for row in _GLM_TYPED_VALUES})

# (declared tool, call name, key, raw value, delivered value). Only a type the
# schema gives the key decodes its value; without one the value is the text the
# model wrote.
_UNTYPED_PROPERTY = {"description": "free-form"}
_GLM_TYPING_CASES = [
    (_glm_typed_tool("f", n="integer"), "no_such_tool", "n", "42", "42"),
    (_glm_typed_tool("f", n="integer"), "f", "extra", '{"a":1}', '{"a":1}'),
    (_glm_tool("f", {"v": _UNTYPED_PROPERTY}), "f", "v", "true", "true"),
    (_glm_typed_tool("f", n="integer"), "f", "n", "42", 42),
    (_glm_typed_tool("f", flag="boolean"), "f", "flag", "true", True),
]
_GLM_TYPING_CASE_IDS = [
    "undeclared tool", "undeclared key", "property without a type",
    "declared integer", "declared boolean"
]

_GLM_TOOLS = [_glm_typed_tool("f", code="string", n="integer", opts="object")]

# (argument text of a call to `f`, delivered arguments or None for no call).
# A call is delivered only if its argument text is nothing but separators and
# complete pairs; otherwise its whole markup is released as text.
_GLM_ARGUMENT_TEXTS = [
    ("", {}),
    ("\n ", {}),
    ("<arg_key>code</arg_key>\n<arg_value>a</arg_value>\\n <arg_key>n"
     "</arg_key> <arg_value>1</arg_value>\n", dict(code="a", n=1)),
    # A repeated key keeps its first value.
    (_glm_pairs(("code", "a"), ("code", "b")), dict(code="a")),
    (_glm_pairs(("n", "1"), ("code", "a"), ("n", "2")), dict(n=1, code="a")),
    (_glm_pairs(("code", "a"), ("code", "x</arg_value>y")), dict(code="a")),
    # A value quoting the closing tag, or ending in a prefix of it.
    (_glm_pairs(("code", "'</arg_value>'"),
                ("n", "3")), dict(code="'</arg_value>'", n=3)),
    (_glm_pairs(("n", "3"), ("code", "a<")), dict(n=3, code="a<")),
    (_glm_pairs(("code", "a</arg_valu"),
                ("n", "3")), dict(code="a</arg_valu", n=3)),
    # Each argument is typed alone (`budget` is undeclared, so it stays text),
    # and an object value still closes the call.
    (_glm_pairs(("code", "w"), ("n", "3"), ("budget", "8000"), ("note", ""),
                ("opts", '{"verbose": true}')),
     dict(code="w", n=3, budget="8000", note="", opts=dict(verbose=True))),
    ("<arg_key>code</arg_key><arg_value>ls -la", None),
    ("<arg_key>n</arg_key><arg_value>5", None),
    ("<arg_key>code</arg_key><arg_value>ls</think>", None),
    (_glm_pairs(("code", "ls -la")) + ".", None),
    (_glm_pairs(("code", "ls")) + "<arg_k", None),
    ("<arg_key>code</arg_key>", None),
    ("<arg_key>code</arg_key>junk<arg_value>ls</arg_value>", None),
    ("<arg_key>code<arg_value>ls</arg_value>", None),
    ("<arg_key>a</arg_key>" + _glm_pairs(("code", "ls")), None),
    (_glm_pairs(("code", "x</arg_value><arg_key>y")), None),
    (_glm_pairs(("code", "a")) + "<arg_key>n</arg_key><arg_value>2", None),
]

_GLM_EXEC_TOOLS = [
    _glm_typed_tool("exec", cmd="string"),
    _glm_typed_tool("f", code="string", n="integer"),
    _glm_tool("get_time"),
]

# The argument text of a call to `exec` that the model abandoned by opening a
# fresh call inside it.
_GLM_ABANDONED_ARGUMENTS = [
    "<arg_key>cmd</arg_key><arg_value>ls -la",
    "<arg_key>cmd</arg_key><arg_value>",
    "<arg_key>cmd</arg_key><arg_value>ls</arg_value>",
    "<arg_key>cmd</arg_key>",
    "<arg_key>cm",
    # An opener that starts no call stays in the abandoned text.
    '<arg_key>cmd</arg_key><arg_value>echo "<tool_call>" >> f',
]

# Values that quote call markup and stay in the value. The last `<tool_call>`
# in the argument text opens a fresh call only when the name of a declared tool
# follows it, then directly complete pairs up to the end of the call.
_GLM_QUOTING_VALUES = [
    'START = "<tool_call>"',
    "Use <tool_call> to open a call.",
    "<tool_call>",
    "<tool_call>exec",
    "<tool_call>exec</arg_key>",
    'x = "<tool_call>exec<arg_key>"',
    "<tool_call>exec<arg_key>cmd</arg_key>",
    "<tool_call>get_time<tool_call>exec",
    # `run` is not a declared tool. GLM-4.5 reads a name only up to a newline.
    "<tool_call>run<arg_key>cmd</arg_key><arg_value>ls",
    "<tool_call>run\n<arg_key>cmd</arg_key><arg_value>ls",
]


def _glm_open_call(parser_cls, name, argument_text):
    """A call cut off before its `</tool_call>`."""
    return _glm_raw_call(parser_cls, name, argument_text)[:-len("</tool_call>")]


@pytest.mark.parametrize("parser_cls", [Glm4ToolParser, Glm47ToolParser])
class TestGlmStreamingMatchesWholeParse:
    """Any chunking streams the calls and text detect_and_parse returns."""

    def test_declares_the_contract(self, parser_cls):
        assert parser_cls.streaming_matches_whole_parse

    @pytest.mark.parametrize("value,schema,expected", _GLM_TYPED_VALUES)
    def test_argument_typing(self, parser_cls, value, schema, expected):
        properties = {"v": _GLM_SCHEMAS[schema]} if schema != "none" else {}
        text = _glm_call(parser_cls, "f", ("v", value))
        tool = _glm_tool("f", properties, _GLM_DEFINITIONS)

        _, calls = _glm_parity(parser_cls, text, [tool])

        assert calls == [("f", dict(v=expected))]

    @pytest.mark.parametrize("value", _GLM_VALUES)
    def test_every_value_under_every_schema(self, parser_cls, value):
        text = _glm_call(parser_cls, "f", ("v", value))
        for schema in _GLM_SCHEMAS.values():
            properties = {} if schema is None else {"v": schema}
            _glm_parity(parser_cls, text,
                        [_glm_tool("f", properties, _GLM_DEFINITIONS)],
                        [("whole", [text]), ("per character", list(text))])

    @pytest.mark.parametrize("tool,name,key,raw,expected",
                             _GLM_TYPING_CASES,
                             ids=_GLM_TYPING_CASE_IDS)
    def test_only_a_declared_type_decodes_a_value(self, parser_cls, tool, name,
                                                  key, raw, expected):
        text = _glm_call(parser_cls, name, (key, raw))

        _, calls = _glm_parity(parser_cls, text, [tool])

        assert calls == [(name, {key: expected})]

    @pytest.mark.parametrize("argument_text,expected", _GLM_ARGUMENT_TEXTS)
    def test_argument_text(self, parser_cls, argument_text, expected):
        text = _glm_raw_call(parser_cls, "f", argument_text)

        normal, calls = _glm_parity(parser_cls, text, _GLM_TOOLS)

        if expected is None:
            assert (normal, calls) == (text, [])
        else:
            assert (normal, calls) == ("", [("f", expected)])

    @pytest.mark.parametrize("text", [
        "To end a call the model writes </tool_call> and then stops.",
        "The answer is 42. See </tool_",
        "Compare a <tool",
        "<tool_call>get_w",
        "Cut off: <tool_call>exec<arg_key>k</arg_key><arg_value>v</tool_c",
    ])
    def test_text_without_a_complete_call_streams_verbatim(
            self, parser_cls, text):
        assert _glm_parity(parser_cls, text, AGENT_TOOLS) == (text, [])

    @pytest.mark.parametrize("argument_text", _GLM_ABANDONED_ARGUMENTS)
    def test_a_fresh_call_in_the_arguments_abandons_the_open_one(
            self, parser_cls, argument_text):
        """The call the model finished is delivered; the abandoned one is text."""
        abandoned = _glm_open_call(parser_cls, "exec", argument_text)
        fresh = _glm_call(parser_cls, "exec", ("cmd", "pwd"))
        text = "Checking." + abandoned + fresh + " Done."

        normal, calls = _glm_parity(parser_cls, text, _GLM_EXEC_TOOLS)

        assert calls == [("exec", dict(cmd="pwd"))]
        assert normal == "Checking." + abandoned + " Done."

    def test_an_abandoned_call_among_others(self, parser_cls):
        call = functools.partial(_glm_call, parser_cls)
        abandoned = _glm_open_call(parser_cls, "exec",
                                   "<arg_key>cmd</arg_key><arg_value>ls -la")
        text = ("Looking." + call("exec", ("cmd", "ls")) + abandoned +
                call("exec", ("cmd", "pwd")) + call("get_time") + " Done.")

        normal, calls = _glm_parity(parser_cls, text, _GLM_EXEC_TOOLS)

        assert calls == [("exec", dict(cmd="ls")), ("exec", dict(cmd="pwd")),
                         ("get_time", {})]
        assert normal == "Looking." + abandoned + " Done."

    @pytest.mark.parametrize("name", ["exec", "Let me run it"])
    def test_every_abandoned_call_is_released(self, parser_cls, name):
        """Two calls abandoned in turn, the first under a name or under prose."""
        first = _glm_open_call(parser_cls, name,
                               "<arg_key>cmd</arg_key><arg_value>ls")
        second = _glm_open_call(parser_cls, "functions.exec",
                                "<arg_key>cmd</arg_key><arg_value>cat a")
        fresh = _glm_call(parser_cls, "get_time")

        normal, calls = _glm_parity(parser_cls, first + second + fresh,
                                    _GLM_EXEC_TOOLS)

        assert (normal, calls) == (first + second, [("get_time", {})])

    @pytest.mark.parametrize("value", _GLM_QUOTING_VALUES)
    @pytest.mark.parametrize("last", [True, False],
                             ids=["last argument", "another argument follows"])
    def test_a_value_may_quote_the_call_opener(self, parser_cls, value, last):
        pairs = [("code", value)] + ([] if last else [("n", "3")])
        text = _glm_call(parser_cls, "f", *pairs)

        normal, calls = _glm_parity(parser_cls, text, _GLM_EXEC_TOOLS)

        expected = dict(code=value) if last else dict(code=value, n=3)
        assert (normal, calls) == ("", [("f", expected)])

    def test_a_value_quoting_a_whole_call_header_reads_as_a_fresh_call(
            self, parser_cls):
        """A limit of the rule: this value and an abandoned call are one text.

        A value that quotes a declared tool's call through its first
        `<arg_value>`, with no `</tool_call>` after it, reads as the call
        abandoned there.
        """
        quoted = _glm_call(parser_cls, "exec", ("cmd", "ls"))
        quoted = quoted[:quoted.index("ls")]
        text = _glm_call(parser_cls, "f", ("code", f'x = "{quoted}"'))

        normal, calls = _glm_parity(parser_cls, text, _GLM_EXEC_TOOLS)

        assert calls == [("exec", dict(cmd='"'))]
        assert normal == text[:text.index(quoted)]

    def test_a_finished_call_quoting_the_opener_is_not_read_as_fresh(
            self, parser_cls):
        """A limit of the rule: only the last `<tool_call>` is read.

        Here it is quoted in the finished call's value, so the abandoned call
        is read as written, the finished call's markup in its value.
        """
        abandoned = _glm_open_call(parser_cls, "exec",
                                   "<arg_key>cmd</arg_key><arg_value>ls")
        fresh = _glm_call(parser_cls, "exec", ("cmd", 'grep "<tool_call>" log'))

        normal, calls = _glm_parity(parser_cls, abandoned + fresh,
                                    _GLM_EXEC_TOOLS)

        value = "ls" + fresh[:fresh.rindex("</arg_value>")]
        assert (normal, calls) == ("", [("exec", dict(cmd=value))])

    def test_many_openers_in_the_arguments_read_one_header(
            self, parser_cls, monkeypatch):
        """Call openers in one call, none of them a fresh call.

        Only the last opener is read as a call header, so the headers read do
        not grow with the openers; reading every opener to the end of the call
        makes the parse quadratic in them.
        """
        split_call = parser_cls._split_call
        headers = []

        def counting_split_call(self, body):
            headers.append(body)
            return split_call(self, body)

        monkeypatch.setattr(parser_cls, "_split_call", counting_split_call)

        def headers_read(openers):
            unit = _glm_open_call(parser_cls, "exec", _glm_pairs(("cmd", "ls")))
            text = unit * openers + "</think></tool_call>"
            headers.clear()
            result = _glm_parity(parser_cls, text, _GLM_EXEC_TOOLS,
                                 [("whole", [text])])
            assert result == (text, [])
            return len(headers)

        assert headers_read(200) == headers_read(20)

    def test_a_response_with_several_calls(self, parser_cls):
        """Unreadable and restarted calls among good ones, then a cut-off."""
        call = functools.partial(_glm_call, parser_cls)
        out_of_order = call("exec<arg_value>input</arg_key>", ("k", "v"))
        unclosed = _glm_raw_call(parser_cls, "exec",
                                 "<arg_key>cmd</arg_key><arg_value>ls</think>")
        text = ("Checking now." + call("exec", ("cmd", 'echo "}" >> a.json')) +
                out_of_order + call("get_time") + " Then " + unclosed +
                call("exec<tool_call>exec",
                     ("cmd", "ls")) + " </tool_call> is prose. <tool_call>exec")

        normal, calls = _glm_parity(parser_cls, text,
                                    [_glm_typed_tool("exec", cmd="string")])

        assert calls == [("exec", dict(cmd='echo "}" >> a.json')),
                         ("get_time", {}), ("exec", dict(cmd="ls"))]
        assert normal == (
            "Checking now." + out_of_order + " Then " + unclosed +
            "<tool_call>exec </tool_call> is prose. <tool_call>exec")

    def test_a_name_without_its_own_line(self, parser_cls):
        """GLM-4.7 reads these calls; GLM-4.5 needs a newline after the name."""
        text = ("<tool_call>get_time</tool_call><tool_call>exec<arg_key>k"
                "</arg_key><arg_value>v</arg_value></tool_call>")

        result = _glm_parity(parser_cls, text, AGENT_TOOLS)

        if parser_cls is Glm4ToolParser:
            assert result == (text, [])
        else:
            assert result == ("", [("get_time", {}), ("exec", dict(k="v"))])

    def test_text_after_a_call_waits_for_the_next_increment(
            self, parser_cls, sample_tools):
        """The text an increment returns always precedes its calls."""
        call = _glm_call(parser_cls, "get_weather", ("location", "NYC"))
        parser = parser_cls()

        results = [
            parser.parse_streaming_increment(chunk, sample_tools)
            for chunk in ("Before. ", call + "After." + call + " Done.", "", "")
        ]

        expected = [("Before. ", 0), ("", 1), ("After.", 1), (" Done.", 0)]
        assert [(r.normal_text, len(r.calls)) for r in results] == expected

    @pytest.mark.parametrize("emitted,delivered", MANGLED_NAMES)
    def test_mangled_name(self, parser_cls, emitted, delivered):
        text = _glm_call(parser_cls, emitted, ("cmd", "ls -la /workspace"))

        _, calls = _glm_parity(parser_cls, text, AGENT_TOOLS)

        assert calls == [(delivered, dict(cmd="ls -la /workspace"))]

    @pytest.mark.parametrize("prose", PROSE_NAMES)
    @pytest.mark.parametrize("pairs", [[("cmd", "ls")], []],
                             ids=["with arguments", "without arguments"])
    def test_a_prose_name_is_released_as_text(self, parser_cls, prose, pairs):
        text = _glm_call(parser_cls, prose, *pairs)

        normal, calls = _glm_parity(parser_cls, text, AGENT_TOOLS)

        assert (normal, calls) == (text, [])

    def test_a_bare_name_is_typed_by_its_qualified_declaration(
            self, parser_cls):
        tools = [
            _glm_typed_tool("functions.exec",
                            cmd="string",
                            max_output_tokens="integer")
        ]
        text = _glm_call(parser_cls, "exec", ("cmd", "8000"),
                         ("max_output_tokens", "8000"))

        _, calls = _glm_parity(parser_cls, text, tools)

        assert calls == [("functions.exec",
                          dict(cmd="8000", max_output_tokens=8000))]

    def test_a_long_separator_run_streams_in_linear_time(self, parser_cls):
        """A long run of literal backslash-n separators, two per increment.

        A linear parse takes a fraction of a second; one that rescans the
        buffer on every increment takes tens of seconds, well past the bound.
        """
        text = _glm_raw_call(parser_cls, "f",
                             _glm_pairs(("code", "ls")) + "\\n" * 40000)
        chunks = [text[i:i + 2] for i in range(0, len(text), 2)]
        start = time.monotonic()

        _, calls = _glm_parity(parser_cls, text, _GLM_TOOLS,
                               [("two per delta", chunks)])

        assert calls == [("f", dict(code="ls"))]
        assert time.monotonic() - start < 10


# ============================================================================
# BaseToolParser.resolve_tool_name
# ============================================================================

_NAMESPACED = ("functions.exec", "functions.wait", "collaboration.spawn_agent",
               "collaboration.list_agents")


@pytest.mark.parametrize(
    "name,declared,expected",
    [
        # A bare name maps onto its qualified declaration, fused markup or not.
        ("exec", _NAMESPACED, "functions.exec"),
        ("spawn_agent", _NAMESPACED, "collaboration.spawn_agent"),
        ("<tool_call>exec", _NAMESPACED, "functions.exec"),
        ("exec</arg_value>", _NAMESPACED, "functions.exec"),
        ("functions.exec </arg_value>", _NAMESPACED, "functions.exec"),
        # A qualifier the declaration lacks is dropped; an exact name wins.
        ("functions.exec_command", ("exec_command", ), "exec_command"),
        ("exec", ("exec", "functions.exec"), "exec"),
        # An ambiguous tail, prose mentioning a tool, unknown or empty names.
        ("status", ("a.status", "b.status"), None),
        ("collab? no. Use exec.<tool_call>exec", _NAMESPACED, None),
        ("ops_check - re-querying for current status", _NAMESPACED, None),
        ("exec surg? No, use proper functions.exec tool", _NAMESPACED, None),
        ("exec_command_placeholder</arg_value>", _NAMESPACED, None),
        ("totally_undeclared", _NAMESPACED, None),
        ("", _NAMESPACED, None),
        (None, _NAMESPACED, None),
    ])
def test_resolve_tool_name(name, declared, expected):
    tool_indices = {tool: index for index, tool in enumerate(declared)}
    assert BaseToolParser.resolve_tool_name(name, tool_indices) == expected


def test_parse_base_json_reports_the_name_as_emitted(sample_tools):
    """Only the GLM parsers resolve names; the shared path keeps them as is."""
    action = dict(name="functions.get_weather", parameters={})

    calls = ConcreteToolParser().parse_base_json(action, sample_tools)

    assert [(c.name, c.tool_index)
            for c in calls] == [("functions.get_weather", -1)]


# ============================================================================
# DeepSeek DSML layout: the newlines inside a tool-call block are not content
# ============================================================================

_DSML_FORMATS = [
    (DeepSeekV32Parser, "function_calls", "invoke", "parameter"),
    (DeepSeekV4Parser, "tool_calls", "invoke", "parameter"),
    (DeepSeekV41Parser, " calls", " invoke", " parameter"),
]


def _dsml_block(calls_tag: str, invoke_tag: str, parameter_tag: str) -> str:
    """Two calls laid out as the checkpoint encoders write them: one per line."""
    dsml = "｜DSML｜"

    def invoke(name: str, key: str, value: str) -> str:
        return (f'<{dsml}{invoke_tag} name="{name}">\n'
                f'<{dsml}{parameter_tag} name="{key}" string="true">{value}'
                f"</{dsml}{parameter_tag}>\n"
                f"</{dsml}{invoke_tag}>")

    return (f"<{dsml}{calls_tag}>\n" +
            invoke("get_weather", "location", "NYC") + "\n" +
            invoke("search_web", "query", "AI") + "\n" +
            f"</{dsml}{calls_tag}>")


def _stream(parser,
            text: str,
            chunk_size: int,
            tools: list[ChatCompletionToolsParam],
            *,
            finish: bool = True):
    results = [
        parser.parse_streaming_increment(text[i:i + chunk_size], tools)
        for i in range(0, len(text), chunk_size)
    ]
    if finish:
        results.append(parser.finish(tools))
    content = "".join(result.normal_text for result in results)
    calls = [call for result in results for call in result.calls]
    return content, calls


@pytest.mark.parametrize("parser_cls, calls_tag, invoke_tag, parameter_tag",
                         _DSML_FORMATS)
@pytest.mark.parametrize("chunk_size", [1, 3, 7, 10_000])
def test_dsml_newlines_between_calls_are_not_content(
        sample_tools: list[ChatCompletionToolsParam],
        parser_cls: type[BaseToolParser], calls_tag: str, invoke_tag: str,
        parameter_tag: str, chunk_size: int) -> None:
    """The newline after each invoke is the block's layout, however it is chunked.

    Streamed as text, it became content after every tool call: over Anthropic
    Messages, a whitespace-only text block followed each tool_use, and a client
    that drops such blocks sent back a turn that no longer matched what was
    served.
    """
    text = "Let me check.\n\n" + _dsml_block(calls_tag, invoke_tag,
                                             parameter_tag)

    content, calls = _stream(parser_cls(), text, chunk_size, sample_tools)

    assert content == "Let me check."
    assert [call.name for call in calls
            if call.name] == ["get_weather", "search_web"]
    arguments = [
        json.loads(call.parameters) for call in calls
        if not call.name and call.parameters
    ]
    assert arguments == [{"location": "NYC"}, {"query": "AI"}]


@pytest.mark.parametrize("parser_cls, calls_tag, invoke_tag, parameter_tag",
                         _DSML_FORMATS)
@pytest.mark.parametrize("chunk_size", [5, 10_000])
def test_dsml_text_after_the_block_is_still_content(
        sample_tools: list[ChatCompletionToolsParam],
        parser_cls: type[BaseToolParser], calls_tag: str, invoke_tag: str,
        parameter_tag: str, chunk_size: int) -> None:
    """Only the layout inside the block is dropped; text after it is kept.

    In one increment, the closing tag and the text after it follow the last
    invoke; that text must come out of that increment.
    """
    text = _dsml_block(calls_tag, invoke_tag, parameter_tag) + " Done."

    parser = parser_cls()
    content, calls = _stream(parser,
                             text,
                             chunk_size,
                             sample_tools,
                             finish=False)

    assert content == " Done."
    finish_result = parser.finish(sample_tools)
    assert finish_result.normal_text == ""
    assert finish_result.calls == []
    assert [call.name for call in calls
            if call.name] == ["get_weather", "search_web"]


@pytest.mark.parametrize("parser_cls, calls_tag, invoke_tag, parameter_tag",
                         _DSML_FORMATS)
@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 10_000])
def test_dsml_blank_line_before_the_block_is_not_content(
        sample_tools: list[ChatCompletionToolsParam],
        parser_cls: type[BaseToolParser], calls_tag: str, invoke_tag: str,
        parameter_tag: str, chunk_size: int) -> None:
    """The encoders write a blank line between the content and the block.

    The content keeps its own whitespace; only that blank line is dropped, on
    both paths.
    """
    content_in = "  Indented first line.\nLast line.\n"
    text = content_in + "\n\n" + _dsml_block(calls_tag, invoke_tag,
                                             parameter_tag)

    content, calls = _stream(parser_cls(), text, chunk_size, sample_tools)

    assert content == content_in
    assert parser_cls().detect_and_parse(text,
                                         sample_tools).normal_text == content_in
    assert [call.name for call in calls
            if call.name] == ["get_weather", "search_web"]


@pytest.mark.parametrize("parser_cls, calls_tag, invoke_tag, parameter_tag",
                         _DSML_FORMATS)
@pytest.mark.parametrize("chunk_size", [1, 3, 10_000])
def test_dsml_trailing_blank_lines_without_a_block_are_content(
        sample_tools: list[ChatCompletionToolsParam],
        parser_cls: type[BaseToolParser], calls_tag: str, invoke_tag: str,
        parameter_tag: str, chunk_size: int) -> None:
    """Newlines held back in case a block follows come out when none does."""
    text = "Done.\n\n"

    content, calls = _stream(parser_cls(), text, chunk_size, sample_tools)

    assert content == text
    assert calls == []


@pytest.mark.parametrize("parser_cls, calls_tag, invoke_tag, parameter_tag",
                         _DSML_FORMATS)
@pytest.mark.parametrize("chunk_size", [1, 3, 10_000])
def test_dsml_stream_cut_inside_the_block_keeps_only_the_content(
        sample_tools: list[ChatCompletionToolsParam],
        parser_cls: type[BaseToolParser], calls_tag: str, invoke_tag: str,
        parameter_tag: str, chunk_size: int) -> None:
    """A stream cut short inside the block ends with its content.

    The non-streaming path reads the same text the same way.
    """
    block = _dsml_block(calls_tag, invoke_tag, parameter_tag)
    text = "Checking.\n\n" + block[:block.index("</｜DSML｜")]

    content, _ = _stream(parser_cls(), text, chunk_size, sample_tools)

    assert content == "Checking."
    assert parser_cls().detect_and_parse(text,
                                         sample_tools).normal_text == content


@pytest.mark.parametrize("test_class",
                         [TestQwen3ToolParser, TestGemma4ToolParser])
def test_finish_reports_every_call_of_a_reply_in_one_increment(
        sample_tools, test_class):
    """Several calls in the last increment: finish() delivers all of them.

    The calls are those detect_and_parse reads from the same text.
    """
    test = test_class()
    text = test.make_tool_parser_test_cases().detect_and_parse_multiple_tools[0]

    streamed = _streamed_calls(test.make_parser(), [text], sample_tools)

    assert len(streamed) > 1
    assert streamed == _whole_calls(test.make_parser(), text, sample_tools)


@pytest.mark.parametrize("test_class",
                         [TestDeepSeekV3Parser, TestDeepSeekV31Parser])
@pytest.mark.parametrize("last_increment",
                         ["reply", "both_calls", "second_call_tail"])
def test_deepseek_streaming_reports_each_call_of_the_last_increment(
        sample_tools, test_class, last_increment):
    """Calls that arrive together keep their own names and arguments.

    The last increment brings the whole reply, both calls, or the second call
    from its separator on. The calls are those detect_and_parse reads from the
    same text.
    """
    test = test_class()
    text = test.make_tool_parser_test_cases().detect_and_parse_multiple_tools[0]
    call_begin, sep = "<｜tool▁call▁begin｜>", "<｜tool▁sep｜>"
    cut = {
        "reply": 0,
        "both_calls": text.index(call_begin),
        "second_call_tail": text.index(sep, text.rindex(call_begin)) + len(sep),
    }[last_increment]
    increments = [text[:cut], text[cut:]] if cut else [text]

    streamed = _streamed_calls(test.make_parser(), increments, sample_tools)

    assert len(streamed) > 1
    assert streamed == _whole_calls(test.make_parser(), text, sample_tools)


def test_deepseek_v31_streaming_keeps_call_open_until_closing_marker(
        sample_tools):
    """A closing marker arriving in the next chunk must not leak as normal text."""
    calls_begin = "<｜tool▁calls▁begin｜>"
    calls_end = "<｜tool▁calls▁end｜>"
    call_begin = "<｜tool▁call▁begin｜>"
    call_end = "<｜tool▁call▁end｜>"
    sep = "<｜tool▁sep｜>"
    chunks = [
        f"{calls_begin}{call_begin}get_weather{sep}",
        '{"location": "Paris"}',
        f"{call_end[:6]}",
        f'{call_end[6:]}{call_begin}search_web{sep}{{"query": "AI"}}{call_end}',
        f"{calls_end[:8]}",
        f"{calls_end[8:]}",
    ]
    full_text = "".join(chunks)
    for stream in (chunks, list(full_text)):
        parser = DeepSeekV31Parser()
        normal_text = ""
        names = {}
        args = {}
        for chunk in stream:
            res = parser.parse_streaming_increment(chunk, sample_tools)
            normal_text += res.normal_text
            for c in res.calls:
                if c.name:
                    names[c.tool_index] = c.name
                args[c.tool_index] = args.get(c.tool_index, "") + c.parameters
        tail = parser.finish(sample_tools)
        normal_text += tail.normal_text
        for c in tail.calls:
            if c.name:
                names[c.tool_index] = c.name
            args[c.tool_index] = args.get(c.tool_index, "") + c.parameters

        assert normal_text == ""
        assert names == {0: "get_weather", 1: "search_web"}
        assert json.loads(args[0]) == {"location": "Paris"}
        assert json.loads(args[1]) == {"query": "AI"}

    # Truncated stream ending with a partial end marker must flush prefix and tail.
    trunc_parser = DeepSeekV31Parser()
    first = trunc_parser.parse_streaming_increment(f"hello {calls_end[:8]}",
                                                   sample_tools)
    end = trunc_parser.finish(sample_tools)
    assert first.normal_text == "hello "
    assert first.normal_text + end.normal_text == f"hello {calls_end[:8]}"


def _minimax_m2_invoke(name, key, value):
    """A MiniMax-M2 invocation of ``name`` with one parameter."""
    return (f'<invoke name="{name}">'
            f'<parameter name="{key}">{value}</parameter></invoke>')


def _minimax_m3_invoke(name, key, value):
    """A MiniMax-M3 invocation of ``name`` with one parameter."""
    ns = "]<]minimax[>["
    return (f'{ns}<invoke name="{name}">'
            f'{ns}<{key}>{value}{ns}</{key}>{ns}</invoke>')


# Per MiniMax format: the parser, the tags that open and close a tool-call
# block, and the invocation builder.
_MINIMAX_FORMATS = {
    "m2": (MiniMaxM2ToolParser, "<minimax:tool_call>", "</minimax:tool_call>",
           _minimax_m2_invoke),
    "m3": (MiniMaxM3ToolParser, "]<]minimax[>[<tool_call>",
           "]<]minimax[>[</tool_call>", _minimax_m3_invoke),
}


@pytest.mark.parametrize("model", ["m2", "m3"])
@pytest.mark.parametrize(
    "calls", ["one_call", "two_calls_in_a_block", "a_block_per_call"])
def test_minimax_streaming_reports_each_call_of_a_reply_in_one_increment(
        sample_tools, model, calls):
    """A reply in one increment: the stream and finish() give each call once.

    The calls share one tool-call block or each have their own. They are those
    detect_and_parse reads from the same text.
    """
    parser_cls, opener, closer, invoke = _MINIMAX_FORMATS[model]
    weather = invoke("get_weather", "location", "NYC")
    search = invoke("search_web", "query", "AI news")

    def block(*invokes):
        return opener + "".join(invokes) + closer

    text = "Checking. " + {
        "one_call": block(weather),
        "two_calls_in_a_block": block(weather, search),
        "a_block_per_call": block(weather) + block(search),
    }[calls]

    streamed = _streamed_calls(parser_cls(), [text], sample_tools)

    assert len(streamed) == (1 if calls == "one_call" else 2)
    assert streamed == _whole_calls(parser_cls(), text, sample_tools)


# ============================================================================
# MiniMaxM3ToolParser
# ============================================================================


def _minimax_m3_options_call(
        value: str) -> tuple[str, list[ChatCompletionToolsParam]]:
    """A MiniMax-M3 call that passes `value` as an object parameter."""
    tools = [
        ChatCompletionToolsParam(
            type="function",
            function=FunctionDefinition(
                name="configure",
                parameters={
                    "type": "object",
                    "properties": {
                        "options": {
                            "type": "object"
                        }
                    },
                },
            ),
        )
    ]
    ns = "]<]minimax[>["
    text = (f'{ns}<tool_call>\n{ns}<invoke name="configure">\n'
            f"{ns}<options>{value}{ns}</options>\n{ns}</invoke>\n"
            f"{ns}</tool_call>")
    return text, tools


@pytest.mark.parametrize("value", ["[" * 100000 + "]" * 100000, "9" * 5000],
                         ids=["deeply_nested", "too_many_digits"])
def test_minimax_m3_undecodable_json_keeps_text(value):
    """JSON that nests too deeply or has too many digits keeps its text."""
    from tensorrt_llm.serve.parsers.tool.minimax_m3_parser import \
        MiniMaxM3ToolParser
    text, tools = _minimax_m3_options_call(value)

    result = MiniMaxM3ToolParser().detect_and_parse(text, tools)

    assert [(call.name, json.loads(call.parameters))
            for call in result.calls] == [("configure", {
                "options": value
            })]


def test_minimax_m3_value_that_fails_serialization_keeps_text(monkeypatch):
    """A value that decodes but fails the json.dumps probe keeps its text."""
    from tensorrt_llm.serve.parsers.tool.minimax_m3_parser import \
        MiniMaxM3ToolParser
    value = '{"probe": 1}'
    real_dumps = json.dumps

    def dumps(obj, *args, **kwargs):
        if obj == [{"probe": 1}]:
            raise RecursionError("maximum recursion depth exceeded")
        return real_dumps(obj, *args, **kwargs)

    monkeypatch.setattr(json, "dumps", dumps)
    text, tools = _minimax_m3_options_call(value)

    result = MiniMaxM3ToolParser().detect_and_parse(text, tools)

    assert [(call.name, json.loads(call.parameters))
            for call in result.calls] == [("configure", {
                "options": value
            })]


@pytest.mark.parametrize("parser_name", ["kimi_k3", "minimax_m3"])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("raw, arg_type", [
    ("NaN", "number"),
    ("Infinity", "number"),
    ("-Infinity", "number"),
    ("1e999", "number"),
    ("1.e999", "number"),
    ("[NaN]", "array"),
    ("[1e999]", "array"),
    ('{"x": Infinity}', "object"),
    ('{"x": 1e999}', "object"),
])
def test_k3_m3_non_finite_values_keep_strict_json_text(parser_name: str,
                                                       streaming: bool,
                                                       raw: str,
                                                       arg_type: str) -> None:
    tools = [
        ChatCompletionToolsParam(type="function",
                                 function=FunctionDefinition(
                                     name="f",
                                     parameters={
                                         "type": "object",
                                         "properties": {
                                             "v": {
                                                 "type": arg_type
                                             }
                                         }
                                     }))
    ]
    parser: BaseToolParser
    if parser_name == "kimi_k3":
        test = TestKimiK3ToolParser()
        text = test._section(
            test._call("f", 1, test._argument("v", arg_type, raw)))
        parser = KimiK3ToolParser()
    else:
        parser_cls, opener, closer, invoke = _MINIMAX_FORMATS["m3"]
        text = opener + invoke("f", "v", raw) + closer
        parser = parser_cls()
    if streaming:
        calls = []
        for start in range(0, len(text), 17):
            calls.extend(
                parser.parse_streaming_increment(text[start:start + 17],
                                                 tools).calls)
        calls.extend(parser.finish(tools).calls)
    else:
        calls = parser.detect_and_parse(text, tools).calls

    def reject_constant(name: str) -> None:
        raise ValueError(f"{name} is not strict JSON")

    arguments = "".join(call.parameters for call in calls)
    assert json.loads(arguments, parse_constant=reject_constant) == {"v": raw}
