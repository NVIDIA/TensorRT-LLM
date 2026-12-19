# Adapted from https://github.com/sgl-project/sglang/blob/94e1251131ca27260cb0e8938aeb7b4a4e630b19/python/sglang/srt/function_call/deepseekv31_detector.py
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from typing import Any, List, Optional, Tuple

from tensorrt_llm.logger import logger
from tensorrt_llm.serve.openai_protocol import ChatCompletionToolsParam as Tool
from tensorrt_llm.serve.parsers.tool.base_tool_parser import BaseToolParser
from tensorrt_llm.serve.parsers.tool.core_types import (
    StreamingParseResult,
    StructureInfo,
    ToolCallItem,
    _GetInfoFunc,
)

from .registry import register_tool_parser
from .utils import is_complete_json, iter_delimited_spans


@register_tool_parser("deepseek_v31")
class DeepSeekV31Parser(BaseToolParser):
    (
        """Tool parser for DeepSeek V3 model function call format.

        The DeepSeek V3 format uses special Unicode tokens to delimit function calls
        with JSON code blocks for arguments.

        Format Structure:
        ```
        <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>{function_name}<｜tool▁sep｜>{json_arguments}<｜tool▁calls▁end｜><｜end▁of▁sentence｜>
        ```
        Examples:
        ```
        """
        """<｜tool▁calls▁begin｜>"""
        """<｜tool▁call▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "Tokyo"}<｜tool▁call▁end｜>"""
        """<｜tool▁call▁begin｜>get_current_weather<｜tool▁sep｜>{"location": "Paris"}<｜tool▁call▁end｜>"""
        """<｜tool▁calls▁end｜><｜end▁of▁sentence｜>
        ```

        Key Components:
        - Tool Calls Section: Wrapped between `<｜tool▁calls▁begin｜>` and `<｜tool▁calls▁end｜>`
        - Individual Tool Call: Wrapped between `<｜tool▁call▁begin｜>` and `<｜tool▁call▁end｜>`
        - Function Declaration: `<｜tool▁call▁begin｜>{function_name}<｜tool▁sep｜>`
        - Arguments: JSON code block between `<｜tool▁sep｜>` and `<｜tool▁call▁end｜>`
        - Supports multiple tool calls

        Reference: https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V3.1
    """
    )

    def __init__(self):
        super().__init__()
        self.bot_token = "<｜tool▁calls▁begin｜>"  # nosec B105
        self.eot_token = "<｜tool▁calls▁end｜>"  # nosec B105
        self.call_begin_token = "<｜tool▁call▁begin｜>"  # nosec B105
        self.call_end_token = "<｜tool▁call▁end｜>"  # nosec B105
        self.sep_token = "<｜tool▁sep｜>"  # nosec B105
        self._last_arguments = ""
        self.current_tool_id = -1

    def _split_call_span(self, span: str, tools: List[Tool]) -> Tuple[str, Any]:
        sep_len = len(self.sep_token)
        last_sep = span.rfind(self.sep_token)
        if last_sep == -1:
            raise ValueError("Missing tool separator in tool call")
        try:
            return span[:last_sep], json.loads(span[last_sep + sep_len :])
        except json.JSONDecodeError:
            first_sep = span.find(self.sep_token)
            if first_sep == last_sep:
                raise
            try:
                return span[:first_sep], json.loads(span[first_sep + sep_len :])
            except json.JSONDecodeError:
                for tool in tools:
                    name = tool.function.name
                    if self.sep_token in name and span.startswith(name + self.sep_token):
                        try:
                            return name, json.loads(span[len(name) + sep_len :])
                        except json.JSONDecodeError:
                            continue
                raise

    def _find_streaming_call(self, text: str) -> Optional[Tuple[str, str, Optional[int]]]:
        begin_idx = text.find(self.call_begin_token)
        if begin_idx == -1:
            return None
        name_start = begin_idx + len(self.call_begin_token)
        sep_idx = text.find(self.sep_token, name_start)
        if sep_idx == -1:
            return None
        args_start = sep_idx + len(self.sep_token)
        end_idx = text.find(self.call_end_token, args_start)
        if end_idx == -1:
            func_args_raw = text[args_start:].strip()
            call_end = None
        else:
            func_args_raw = text[args_start:end_idx].strip()
            call_end = end_idx + len(self.call_end_token)
        func_name = text[name_start:sep_idx].strip()
        return func_name, func_args_raw, call_end

    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a deepseek format tool call."""
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """One-time parsing: Detects and parses tool calls in the provided text.

        :param text: The complete text to parse.
        :param tools: List of available tools.
        :return: ParseResult indicating success or failure, consumed text, leftover text, and parsed calls.
        """
        idx = text.find(self.bot_token)
        normal_text = text[:idx].strip() if idx != -1 else text
        if idx == -1:
            return StreamingParseResult(normal_text=normal_text, calls=[])
        calls = []
        try:
            for _, _, span in iter_delimited_spans(
                text, self.call_begin_token, self.call_end_token
            ):
                func_name, func_args = self._split_call_span(span, tools)
                match_result = {"name": func_name, "parameters": func_args}
                calls.extend(self.parse_base_json(match_result, tools))
            return StreamingParseResult(normal_text=normal_text, calls=calls)
        except Exception as e:
            logger.error(f"Error in detect_and_parse: {e}")
            # return the normal text if parsing fails
            return StreamingParseResult(normal_text=text)

    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        """Streaming incremental parsing tool calls for DeepSeekV3 format."""
        self._buffer += new_text
        current_text = self._buffer

        # Check if we have a tool call (either the start token or individual tool call)
        start_tokens = [self.bot_token, self.call_begin_token]
        start_indices = [idx for idx in map(current_text.find, start_tokens) if idx != -1]
        has_tool_call = bool(start_indices)

        if not has_tool_call:
            end_tokens = [self.eot_token, self.call_end_token]
            partial_len = max(
                (
                    self._ends_with_partial_token(current_text, token)
                    for token in (*start_tokens, *end_tokens)
                ),
                default=0,
            )
            if partial_len:
                normal_text = current_text[:-partial_len]
                self._buffer = current_text[-partial_len:]
            else:
                normal_text = current_text
                self._buffer = ""
            for e_token in end_tokens:
                normal_text = normal_text.replace(e_token, "")
            return StreamingParseResult(normal_text=normal_text)

        # Text before the earliest start token is content, so stream it and keep the
        # buffer from that token onwards.
        prefix_len = min(start_indices, default=0)
        normal_text = current_text[:prefix_len]
        if normal_text:
            current_text = current_text[prefix_len:]
            self._buffer = current_text

        if not hasattr(self, "_tool_indices"):
            self._tool_indices = self._get_tool_indices(tools)

        calls: list[ToolCallItem] = []
        try:
            partial_match = self._find_streaming_call(current_text)
            if partial_match is not None:
                func_name, func_args_raw, call_end = partial_match
                is_tool_end = call_end is not None

                # Initialize state if this is the first tool call
                if self.current_tool_id == -1:
                    self.current_tool_id = 0
                    self.prev_tool_call_arr = []
                    self.streamed_args_for_tool = [""]

                # Ensure we have enough entries in our tracking arrays
                while len(self.prev_tool_call_arr) <= self.current_tool_id:
                    self.prev_tool_call_arr.append({})
                while len(self.streamed_args_for_tool) <= self.current_tool_id:
                    self.streamed_args_for_tool.append("")

                if not self.current_tool_name_sent:
                    calls.append(
                        ToolCallItem(
                            tool_index=self.current_tool_id,
                            name=func_name,
                            parameters="",
                        )
                    )
                    self.current_tool_name_sent = True
                    # Store the tool call info for serving layer completions endpoint
                    self.prev_tool_call_arr[self.current_tool_id] = {
                        "name": func_name,
                        "arguments": {},
                    }
                else:
                    if not is_tool_end:
                        hold = self._ends_with_partial_token(func_args_raw, "<｜tool▁call▁end｜>")
                        if hold:
                            func_args_raw = func_args_raw[:-hold].rstrip()

                    argument_diff = (
                        func_args_raw[len(self._last_arguments) :]
                        if func_args_raw.startswith(self._last_arguments)
                        else func_args_raw
                    )

                    if argument_diff:
                        calls.append(
                            ToolCallItem(
                                tool_index=self.current_tool_id,
                                name=None,
                                parameters=argument_diff,
                            )
                        )
                        self._last_arguments += argument_diff
                        self.streamed_args_for_tool[self.current_tool_id] += argument_diff

                    if is_tool_end and is_complete_json(func_args_raw):
                        # Update the stored arguments
                        try:
                            parsed_args = json.loads(func_args_raw)
                            self.prev_tool_call_arr[self.current_tool_id]["arguments"] = parsed_args
                        except json.JSONDecodeError:
                            pass

                        # Remove the completed tool call from buffer, keep any remaining content
                        self._buffer = current_text[call_end:] if call_end is not None else ""

                        result = StreamingParseResult(normal_text=normal_text, calls=calls)
                        self.current_tool_id += 1
                        self._last_arguments = ""
                        self.current_tool_name_sent = False
                        return result

            return StreamingParseResult(normal_text=normal_text, calls=calls)

        except Exception as e:
            logger.error(f"Error in parse_streaming_increment: {e}")
            return StreamingParseResult(normal_text=normal_text + current_text)

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        """Drain remaining calls and flush any truncated partial-marker buffer."""
        result = super().finish(tools)
        if self._buffer and not any(
            token in self._buffer for token in (self.bot_token, "<｜tool▁call▁begin｜>")
        ):
            leftover = self._buffer
            self._buffer = ""
            for e_token in (self.eot_token, "<｜tool▁call▁end｜>"):
                leftover = leftover.replace(e_token, "")
            if leftover:
                return StreamingParseResult(
                    normal_text=result.normal_text + leftover,
                    calls=result.calls,
                )
        return result

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin="<｜tool▁call▁begin｜>" + name + "<｜tool▁sep｜>",
            end="<｜tool▁call▁end｜>",
            trigger="<｜tool▁call▁begin｜>" + name + "<｜tool▁sep｜>",
        )
