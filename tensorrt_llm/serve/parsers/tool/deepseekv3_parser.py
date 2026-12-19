# Adapted from https://github.com/sgl-project/sglang/blob/94e1251131ca27260cb0e8938aeb7b4a4e630b19/python/sglang/srt/function_call/deepseekv3_detector.py
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from typing import List, Optional, Tuple

from tensorrt_llm.llmapi.reasoning.resolvers import _JINJA_COMMENT, read_chat_template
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

_TOOL_SEP = "<｜tool▁sep｜>"


def resolve_deepseek_v3_tool_parser(model: str) -> str:
    """Distinguish V3.1 tool calls from V3 and R1 by the rendered argument format.

    V3 and R1 fence arguments in a JSON code block. V3.1 puts the arguments
    immediately after the separator that follows the function name.
    """
    template = read_chat_template(model, preferred_names=("tool_use", "default"))
    if template:
        active_template = _JINJA_COMMENT.sub("", template)
        if _TOOL_SEP in active_template and "```json" not in active_template:
            logger.info("Detected the DeepSeek-V3.1 tool-call format in the chat template.")
            return "deepseek_v31"
    return "deepseek_v3"


@register_tool_parser(
    "deepseek_v3", model_types=("deepseek_v3",), resolver=resolve_deepseek_v3_tool_parser
)
class DeepSeekV3Parser(BaseToolParser):
    (
        r"""Tool parser for DeepSeek V3 model function call format.

    The DeepSeek V3 format uses special Unicode tokens to delimit function calls
    with JSON code blocks for arguments.

    Format Structure:
    ```
    <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>{function_name}\n```json\n{json_arguments}\n```<｜tool▁calls▁end｜><｜end▁of▁sentence｜>
    ```
    Examples:
    ```
    """
        r"""<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_current_weather\n"""
        r"""```json\n{"location": "Tokyo"}\n```<｜tool▁call▁end｜>\n"""
        r"""<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_current_weather\n"""
        r"""```json\n{"location": "Paris"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜><｜end▁of▁sentence｜>"""
        r"""
    ```

    Key Components:
    - Tool Calls Section: Wrapped between `<｜tool▁calls▁begin｜>` and `<｜tool▁calls▁end｜>`
    - Individual Tool Call: Wrapped between `<｜tool▁call▁begin｜>` and `<｜tool▁call▁end｜>`
    - Function Declaration: `function<｜tool▁sep｜>{function_name}`
    - Arguments: JSON code block between ````json` and ````
    - Supports multiple tool calls

    Reference: https://huggingface.co/deepseek-ai/DeepSeek-V3-0324?chat_template=default
    """
    )

    def __init__(self):
        super().__init__()
        self.bot_token = "<｜tool▁calls▁begin｜>"  # nosec B105
        self.eot_token = "<｜tool▁calls▁end｜>"  # nosec B105
        self.call_begin_token = "<｜tool▁call▁begin｜>"  # nosec B105
        self.call_end_token = "<｜tool▁call▁end｜>"  # nosec B105
        self.sep_token = "<｜tool▁sep｜>"  # nosec B105
        self.json_begin_token = "\n```json\n"  # nosec B105
        self.json_end_token = "\n```"  # nosec B105
        self._last_arguments = ""
        self.current_tool_id = -1

    def _find_streaming_call(self, text: str) -> Optional[Tuple[int, str, str]]:
        begin_idx = text.find(self.call_begin_token)
        if begin_idx == -1:
            return None
        sep_idx = text.find(self.sep_token, begin_idx + len(self.call_begin_token))
        if sep_idx == -1:
            return None
        name_start = sep_idx + len(self.sep_token)
        json_idx = text.find(self.json_begin_token, name_start)
        if json_idx == -1:
            return None
        args_start = json_idx + len(self.json_begin_token)
        json_end_idx = text.find(self.json_end_token, args_start)
        if json_end_idx == -1:
            return None
        func_name = text[name_start:json_idx].strip()
        func_args_raw = text[args_start:json_end_idx].strip()
        return begin_idx, func_name, func_args_raw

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
                if not span.endswith(self.json_end_token):
                    raise ValueError("Missing closing JSON code fence in tool call")
                body = span[: -len(self.json_end_token)]
                json_idx = body.rfind(self.json_begin_token)
                if json_idx == -1:
                    raise ValueError("Missing opening JSON code fence in tool call")
                sep_idx = body.rfind(self.sep_token, 0, json_idx)
                if sep_idx == -1:
                    raise ValueError("Missing tool separator in tool call")
                func_name = body[sep_idx + len(self.sep_token) : json_idx]
                func_args = json.loads(body[json_idx + len(self.json_begin_token) :])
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
            if any(
                self._ends_with_partial_token(current_text, b_token) for b_token in start_tokens
            ):
                return StreamingParseResult()
            normal_text = current_text
            self._buffer = ""
            for e_token in [self.eot_token, self.call_end_token]:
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
                begin_idx, func_name, func_args_raw = partial_match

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

                    if is_complete_json(func_args_raw):
                        # Update the stored arguments
                        try:
                            parsed_args = json.loads(func_args_raw)
                            self.prev_tool_call_arr[self.current_tool_id]["arguments"] = parsed_args
                        except json.JSONDecodeError:
                            pass

                        call_end_idx = current_text.find(
                            self.call_end_token, begin_idx + len(self.call_begin_token)
                        )
                        if call_end_idx != -1:
                            self._buffer = current_text[call_end_idx + len(self.call_end_token) :]
                        else:
                            self._buffer = ""

                        result = StreamingParseResult(normal_text=normal_text, calls=calls)
                        self.current_tool_id += 1
                        self._last_arguments = ""
                        self.current_tool_name_sent = False
                        return result

            return StreamingParseResult(normal_text=normal_text, calls=calls)

        except Exception as e:
            logger.error(f"Error in parse_streaming_increment: {e}")
            return StreamingParseResult(normal_text=normal_text + current_text)

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin=">" + name + "\n```json\n",
            end="\n```<",
            trigger=">" + name + "\n```json\n",
        )
