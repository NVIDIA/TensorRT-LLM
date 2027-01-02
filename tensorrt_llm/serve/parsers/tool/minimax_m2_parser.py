# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import math
from typing import Any, Dict, Iterator, List, Optional, Tuple

from tensorrt_llm.logger import logger
from tensorrt_llm.serve.openai_protocol import ChatCompletionToolsParam as Tool
from tensorrt_llm.serve.parsers.tool.base_tool_parser import BaseToolParser
from tensorrt_llm.serve.parsers.tool.core_types import (
    StreamingParseResult,
    ToolCallItem,
    _GetInfoFunc,
)
from tensorrt_llm.serve.parsers.tool.utils import infer_type_from_json_schema, iter_delimited_spans

from .registry import register_tool_parser


def _get_param_types(param_name: str, func_name: str, tools: List[Tool]) -> Optional[str]:
    """Get the expected type of a parameter from tool definitions."""
    for tool in tools:
        if tool.function.name != func_name:
            continue
        parameters = tool.function.parameters
        if not isinstance(parameters, dict):
            continue
        properties = parameters.get("properties")
        if not isinstance(properties, dict):
            continue
        if param_name not in properties:
            continue
        return infer_type_from_json_schema(properties[param_name], root=parameters)
    return None


def _is_json_finite(value: Any) -> bool:
    """Whether ``value`` serializes to strict JSON without NaN/Infinity."""
    try:
        json.dumps(value, allow_nan=False)
        return True
    except (ValueError, TypeError):
        return False


def _parse_param_value(value_str: str, param_type: Optional[str]) -> Any:
    """Parse a parameter value string into the appropriate Python type."""
    # Short-circuit: declared strings preserve leading/trailing whitespace and
    # are never coerced.
    if param_type == "string":
        return value_str

    value_str = value_str.strip()

    # Try JSON parsing for structured types (object, array, null, etc.).
    try:
        parsed = json.loads(value_str)
        if _is_json_finite(parsed):
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass

    # For numeric types, try numeric conversion
    if param_type in ("number", "integer"):
        try:
            if "." in value_str or "e" in value_str.lower():
                number = float(value_str)
                if math.isfinite(number):
                    return number
            else:
                return int(value_str)
        except (ValueError, TypeError):
            pass

    # For boolean type
    if param_type == "boolean":
        if value_str.lower() == "true":
            return True
        if value_str.lower() == "false":
            return False

    # Default: return as string
    return value_str


def _find_named_open_tag(text: str, pos: int, open_prefix: str) -> Optional[Tuple[int, int, str]]:
    """Locate the next ``<tag name=...>`` opener at or after ``pos``."""
    prefix_len = len(open_prefix)
    text_len = len(text)
    while pos < text_len:
        start = text.find(open_prefix, pos)
        if start == -1:
            return None
        after_prefix = start + prefix_len
        ws_end = after_prefix
        while ws_end < text_len and text[ws_end].isspace():
            ws_end += 1
        if ws_end == after_prefix or not text.startswith("name=", ws_end):
            pos = ws_end
            continue
        name_start = ws_end + 5
        gt = text.find(">", name_start)
        if gt == -1:
            return None
        raw_name = text[name_start:gt].strip()
        if raw_name and raw_name[0] in ("'", '"'):
            raw_name = raw_name[1:]
        if raw_name and raw_name[-1] in ("'", '"'):
            raw_name = raw_name[:-1]
        return start, gt + 1, raw_name
    return None


def _iter_named_tags(
    text: str, open_prefix: str, close_token: str
) -> Iterator[Tuple[str, str, int]]:
    """Yield ``(name, body, end_offset)`` for each closed ``<tag name=...>...</tag>``."""
    pos = 0
    close_len = len(close_token)
    while True:
        found = _find_named_open_tag(text, pos, open_prefix)
        if found is None:
            break
        _, body_start, tag_name = found
        close_idx = text.find(close_token, body_start)
        if close_idx == -1:
            break
        end_offset = close_idx + close_len
        yield tag_name, text[body_start:close_idx], end_offset
        pos = end_offset


@register_tool_parser("minimax_m2", model_types=("minimax_m2",))
class MiniMaxM2ToolParser(BaseToolParser):
    r"""Tool parser for MiniMax-M2 models.

    Parses the MiniMax-M2 tool call format:
        <minimax:tool_call>
          <invoke name="function_name">
            <parameter name="param1">value1</parameter>
            <parameter name="param2">value2</parameter>
          </invoke>
        </minimax:tool_call>

    Supports both single and parallel (multiple <invoke> blocks) tool calls.
    """

    def __init__(self):
        """Initialize the MiniMax-M2 tool parser with XML tag patterns."""
        super().__init__()
        self.bot_token = "<minimax:tool_call>"  # nosec B105
        self.eot_token = "</minimax:tool_call>"  # nosec B105

        self.invoke_open_prefix = "<invoke"  # nosec B105
        self.invoke_close_token = "</invoke>"  # nosec B105
        self.param_open_prefix = "<parameter"  # nosec B105
        self.param_close_token = "</parameter>"  # nosec B105

        # Streaming state
        self._streamed_raw_length = 0
        self._current_invoke_count = 0
        self._json_buffers: Dict[int, str] = {}

    def has_tool_call(self, text: str) -> bool:
        """Check whether the text contains a MiniMax-M2 tool call tag."""
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """One-time parsing: detect and parse all tool calls in the text."""
        idx = text.find(self.bot_token)
        if idx == -1:
            return StreamingParseResult(normal_text=text, calls=[])

        # Preserve prefix text before the tool call block.
        prefix = text[:idx].strip()

        # Preserve suffix text after the closing tag (if present).
        suffix = ""
        eot_idx = text.rfind(self.eot_token)
        if eot_idx != -1:
            suffix = text[eot_idx + len(self.eot_token) :].strip()

        normal_text = (prefix + " " + suffix).strip() if prefix and suffix else (prefix or suffix)

        calls: List[ToolCallItem] = []
        tool_index = 0

        for _, _, block in iter_delimited_spans(text, self.bot_token, self.eot_token):
            for func_name, params_text, _ in _iter_named_tags(
                block, self.invoke_open_prefix, self.invoke_close_token
            ):
                func_name = func_name.strip()
                arguments: Dict[str, Any] = {}
                for param_name, param_value, _ in _iter_named_tags(
                    params_text, self.param_open_prefix, self.param_close_token
                ):
                    param_name = param_name.strip()
                    if param_name in arguments:
                        continue
                    param_type = _get_param_types(param_name, func_name, tools)
                    arguments[param_name] = _parse_param_value(param_value, param_type)

                calls.append(
                    ToolCallItem(
                        tool_index=tool_index,
                        name=func_name,
                        parameters=json.dumps(arguments, ensure_ascii=False, allow_nan=False),
                    )
                )
                tool_index += 1

        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        """Streaming incremental parsing for MiniMax-M2 tool call format."""
        self._buffer += new_text
        current_text = self._buffer

        has_tool = self.bot_token in current_text

        if not has_tool:
            # Check for partial bot token
            is_potential_start = any(
                self.bot_token.startswith(current_text[-i:])
                for i in range(1, min(len(current_text), len(self.bot_token)) + 1)
            )

            if not is_potential_start:
                output_text = current_text
                self._buffer = ""
                # Clean up end tokens
                if self.eot_token in output_text:
                    output_text = output_text.replace(self.eot_token, "")
                return StreamingParseResult(normal_text=output_text)
            return StreamingParseResult(normal_text="", calls=[])

        if not hasattr(self, "_tool_indices"):
            self._tool_indices = self._get_tool_indices(tools)

        calls: List[ToolCallItem] = []

        try:
            # Extract content after <minimax:tool_call>
            tc_start = current_text.find(self.bot_token)
            # Preserve any text before the tool call opening tag.
            prefix_text = current_text[:tc_start].strip() if tc_start > 0 else ""
            # Drop the returned prefix so later increments do not re-emit it.
            self._buffer = current_text[tc_start:]
            inner_text = current_text[tc_start + len(self.bot_token) :]
            # Read only the block opened at tc_start. What follows its closing
            # tag stays in the buffer for the next pass, which counts the
            # invocations of the next block from zero.
            block_end = inner_text.find(self.eot_token)
            after_block = None
            if block_end != -1:
                after_block = inner_text[block_end + len(self.eot_token) :]
                inner_text = inner_text[:block_end]

            complete_invocations = list(
                _iter_named_tags(inner_text, self.invoke_open_prefix, self.invoke_close_token)
            )
            partial_start = complete_invocations[-1][2] if complete_invocations else 0
            partial_found = _find_named_open_tag(inner_text, partial_start, self.invoke_open_prefix)
            partial_invoke = (
                (partial_found[2], inner_text[partial_found[1] :])
                if partial_found is not None
                else None
            )

            # Process complete invocations that haven't been processed yet
            for i, (raw_func_name, params_text, _) in enumerate(complete_invocations):
                if i < self._current_invoke_count:
                    continue
                func_name = raw_func_name.strip()

                arguments: Dict[str, Any] = {}
                for param_name, param_value, _ in _iter_named_tags(
                    params_text, self.param_open_prefix, self.param_close_token
                ):
                    param_name = param_name.strip()
                    if param_name in arguments:
                        continue
                    param_type = _get_param_types(param_name, func_name, tools)
                    arguments[param_name] = _parse_param_value(param_value, param_type)

                args_json = json.dumps(arguments, ensure_ascii=False, allow_nan=False)
                if self.current_tool_name_sent:
                    # The name and an argument prefix were already streamed
                    # while this invoke was partial; send only the remainder.
                    streamed_json = self._json_buffers.get(self.current_tool_id, "")
                    args_json = args_json[len(streamed_json) :]
                else:
                    self.current_tool_id += 1
                    calls.append(
                        ToolCallItem(
                            tool_index=self.current_tool_id,
                            name=func_name,
                            parameters="",
                        )
                    )
                if args_json:
                    calls.append(
                        ToolCallItem(
                            tool_index=self.current_tool_id,
                            name=None,
                            parameters=args_json,
                        )
                    )
                self.current_tool_name_sent = False
                self._current_invoke_count = i + 1

            # Handle partial invoke (streaming in progress)
            if partial_invoke:
                func_name = partial_invoke[0].strip()
                partial_params_text = partial_invoke[1]

                # If we haven't sent the name for this tool yet
                if not self.current_tool_name_sent and func_name:
                    self.current_tool_id += 1
                    calls.append(
                        ToolCallItem(
                            tool_index=self.current_tool_id,
                            name=func_name,
                            parameters="",
                        )
                    )
                    self.current_tool_name_sent = True
                    self._json_buffers[self.current_tool_id] = ""

                # Stream partial arguments
                if self.current_tool_name_sent and partial_params_text:
                    complete_params = list(
                        _iter_named_tags(
                            partial_params_text, self.param_open_prefix, self.param_close_token
                        )
                    )
                    if complete_params:
                        arguments = {}
                        for param_name, param_value, _ in complete_params:
                            param_name = param_name.strip()
                            if param_name in arguments:
                                continue
                            param_type = _get_param_types(param_name, func_name, tools)
                            arguments[param_name] = _parse_param_value(param_value, param_type)
                        # Leave the object open so that later parameters
                        # extend the already-streamed prefix.
                        new_args_json = json.dumps(arguments, ensure_ascii=False, allow_nan=False)[
                            :-1
                        ]
                        prev_json = self._json_buffers.get(self.current_tool_id, "")
                        if len(new_args_json) > len(prev_json):
                            calls.append(
                                ToolCallItem(
                                    tool_index=self.current_tool_id,
                                    name=None,
                                    parameters=new_args_json[len(prev_json) :],
                                )
                            )
                            self._json_buffers[self.current_tool_id] = new_args_json

            # Check if tool call block is complete
            if after_block is not None:
                self._buffer = after_block
                self.current_tool_name_sent = False
                self._current_invoke_count = 0
                self._json_buffers.clear()

            return StreamingParseResult(normal_text=prefix_text, calls=calls)

        except Exception as e:
            logger.error(f"Error in MiniMaxM2 parse_streaming_increment: {e}")
            return StreamingParseResult(normal_text=current_text)

    def supports_structural_tag(self) -> bool:
        """Return whether this parser supports structural tag guided decoding."""
        return False

    def structure_info(self) -> _GetInfoFunc:
        """Return structure info for guided decoding (not supported)."""
        raise NotImplementedError()
