# Adapted from https://github.com/sgl-project/sglang/blob/e2cf21b9e5615e1b485dcbb8f4cd6a56889010ae/python/sglang/srt/function_call/inkling_detector.py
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
import json
import re
from collections.abc import Mapping
from typing import NoReturn, Optional

from tensorrt_llm.llmapi.reasoning.inkling import (
    INKLING_CONTENT_MODEL_END_SAMPLING,
    INKLING_CONTROL_RE,
    INKLING_END_MESSAGE,
    INKLING_MESSAGE_HEADER_RE,
    INKLING_MESSAGE_MODEL,
    INKLING_TOOL_CALL_MARKER,
    inkling_partial_control_length,
)
from tensorrt_llm.logger import logger

from ..openai_protocol import ChatCompletionToolsParam as Tool
from .base_tool_parser import BaseToolParser
from .core_types import StreamingParseResult, StructureInfo, ToolCallItem, _GetInfoFunc

# The characters of a pending header or an open payload that a token split across deltas may
# start in: one fewer than the longest control token.
_SPLIT_TOKEN_TAIL = len(INKLING_CONTENT_MODEL_END_SAMPLING) - 1


def _reject_constant(name: str) -> NoReturn:
    raise ValueError(f"{name} is not a valid JSON number")


class InklingToolParser(BaseToolParser):
    """Tool parser for Inkling's JSON tool invocations.

    The model writes a call as

        <|message_model|>name<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>

    The chat template renders the header's name and the payload's from the same call. As in the
    checkpoint's `response_template`, the call takes the payload's name; the header's name is used
    only when the payload's is missing or blank, and a mismatch is logged. A payload that is not a
    JSON object with such a name and an object `args`, or that holds a value JSON cannot carry
    (NaN, an infinity, a lone surrogate), drops its own invocation only.

    An invocation ends at the first `<|end_message|>` after its marker, as in the
    `response_template`, even inside a JSON string: an argument that quotes this framing ends the
    payload early, and the call is dropped. At the very end of the output,
    `<|content_model_end_sampling|>` ends an open invocation too. Any other invocation that the
    output leaves unfinished is dropped.

    Text before, between and after the invocations is content. Message headers and control tokens
    are framing and are removed from it, from each text segment on its own and in one pass.
    """

    # The delimiters are registered special tokens, so the serving layer has to
    # keep them in the decoded text or there is nothing left to parse.
    needs_raw_special_tokens = True

    def __init__(self) -> None:
        super().__init__()
        self.bot_token = INKLING_TOOL_CALL_MARKER
        self.eot_token = INKLING_END_MESSAGE
        self.tool_call_regex = re.compile(
            re.escape(self.bot_token) + r"(.*?)" + re.escape(self.eot_token), re.DOTALL
        )
        # Streaming: the name in the header of the open invocation, if it had one.
        self._current_header_name: Optional[str] = None
        # While a header waits for the control token that ends its name, the name so far; while an
        # invocation waits for its end token, the payload so far. Each is kept in pieces and joined
        # once, when its end arrives; None while not waiting.
        self._header_parts: Optional[list[str]] = None
        self._payload_parts: Optional[list[str]] = None
        # The last characters of the pending header or payload, which the next delta is searched
        # with for a token split across the two.
        self._tail = ""

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: list[Tool]) -> StreamingParseResult:
        """Parse a whole response into the calls and the content that streaming reports for it."""
        normal: list[str] = []
        calls: list[ToolCallItem] = []
        pos = 0
        # An invocation ends at an end token, so no complete one lies past the last end token.
        last_end = text.rfind(self.eot_token)
        end_pos = last_end + len(self.eot_token) if last_end >= 0 else 0
        for match in self.tool_call_regex.finditer(text, 0, end_pos):
            segment, header_name = self._split_trailing_tool_header(text[pos : match.start()])
            normal.append(self._clean_normal_text(segment))
            pos = match.end()
            call = self._decode_invocation(match.group(1), tools, len(calls), header_name)
            if call is not None:
                calls.append(call)
        tail = text[pos:]
        marker = tail.find(self.bot_token)
        segment, header_name = self._split_trailing_tool_header(
            tail if marker < 0 else tail[:marker]
        )
        normal.append(self._clean_normal_text(segment))
        if marker >= 0:
            payload = tail[marker + len(self.bot_token) :]
            if payload.endswith(INKLING_CONTENT_MODEL_END_SAMPLING):
                payload = payload[: -len(INKLING_CONTENT_MODEL_END_SAMPLING)]
                call = self._decode_invocation(payload, tools, len(calls), header_name)
                if call is not None:
                    calls.append(call)
        return StreamingParseResult(normal_text="".join(normal), calls=calls)

    def parse_streaming_increment(self, new_text: str, tools: list[Tool]) -> StreamingParseResult:
        """Report the content and every call that the text so far completes."""
        normal: list[str] = []
        calls: list[ToolCallItem] = []
        text: Optional[str] = new_text
        while text is not None:
            if self._payload_parts is not None:
                text = self._feed_payload(text, tools, calls)
            elif self._header_parts is not None:
                text = self._feed_header(text, normal)
            else:
                text = self._feed_text(text, normal)
        return StreamingParseResult(normal_text="".join(normal), calls=calls)

    def finish(self, tools: list[Tool]) -> StreamingParseResult:
        """Report what the stream left when generation ended.

        A held partial control token is text. An open invocation that the output ends with
        `<|content_model_end_sampling|>` is a call. A pending tool header and any other unfinished
        invocation are dropped.
        """
        normal = ""
        calls: list[ToolCallItem] = []
        if self._payload_parts is not None:
            payload = "".join(self._payload_parts)
            if payload.endswith(INKLING_CONTENT_MODEL_END_SAMPLING):
                payload = payload[: -len(INKLING_CONTENT_MODEL_END_SAMPLING)]
                calls = self._report_call(payload, tools, self._current_header_name)
        elif self._header_parts is None:
            normal = self._clean_normal_text(self._buffer)
        self._buffer = self._tail = ""
        self._header_parts = self._payload_parts = None
        self._current_header_name = None
        return StreamingParseResult(normal_text=normal, calls=calls)

    def _feed_text(self, text: str, normal: list[str]) -> Optional[str]:
        """Text outside invocations: report it, up to the first header or invocation marker."""
        text, self._buffer = self._buffer + text, ""
        header = text.find(INKLING_MESSAGE_MODEL)
        marker = text.find(self.bot_token)
        if marker >= 0 and (header < 0 or marker < header):
            # An invocation without a header.
            normal.append(self._clean_normal_text(text[:marker]))
            self._open_payload(None)
            return text[marker + len(self.bot_token) :]
        if header >= 0:
            normal.append(self._clean_normal_text(text[:header]))
            self._header_parts, self._tail = [], ""
            return text[header + len(INKLING_MESSAGE_MODEL) :]
        held_from = len(text) - inkling_partial_control_length(text)
        normal.append(self._clean_normal_text(text[:held_from]))
        self._buffer = text[held_from:]
        return None

    def _feed_header(self, text: str, normal: list[str]) -> Optional[str]:
        """A header's name: it ends at the next control token, which says whether it names a tool."""
        window = self._tail + text
        match = INKLING_CONTROL_RE.search(window)
        self._header_parts.append(text)
        if match is None:
            self._tail = window[-_SPLIT_TOKEN_TAIL:]
            return None
        whole = "".join(self._header_parts)
        token_start = len(whole) - len(window) + match.start()
        name, rest = whole[:token_start], whole[token_start:]
        self._header_parts, self._tail = None, ""
        if match.group() == self.bot_token:
            self._open_payload(name.strip() or None)
            return rest[len(self.bot_token) :]
        # The header opens a block that is not a call: it is framing, as in the one-shot parse.
        normal.append(self._clean_normal_text(INKLING_MESSAGE_MODEL + name))
        return rest

    def _feed_payload(
        self, text: str, tools: list[Tool], calls: list[ToolCallItem]
    ) -> Optional[str]:
        """An invocation's payload: it ends at the first end token."""
        window = self._tail + text
        found = window.find(self.eot_token)
        self._payload_parts.append(text)
        if found < 0:
            self._tail = window[-_SPLIT_TOKEN_TAIL:]
            return None
        whole = "".join(self._payload_parts)
        payload_end = len(whole) - len(window) + found
        payload, rest = whole[:payload_end], whole[payload_end + len(self.eot_token) :]
        self._payload_parts, self._tail = None, ""
        header_name, self._current_header_name = self._current_header_name, None
        calls.extend(self._report_call(payload, tools, header_name))
        return rest

    def _open_payload(self, header_name: Optional[str]) -> None:
        self._current_header_name = header_name
        self._payload_parts, self._tail = [], ""

    def _report_call(
        self, payload: str, tools: list[Tool], header_name: Optional[str]
    ) -> list[ToolCallItem]:
        """The streamed deltas of one invocation's call: its name, then its arguments."""
        call = self._decode_invocation(payload, tools, max(self.current_tool_id, 0), header_name)
        if call is None:
            return []
        self._ensure_current_tool()
        self.prev_tool_call_arr[self.current_tool_id] = {
            "name": call.name,
            "arguments": json.loads(call.parameters),
        }
        self.streamed_args_for_tool[self.current_tool_id] = call.parameters
        deltas = [
            ToolCallItem(tool_index=self.current_tool_id, name=call.name, parameters=""),
            ToolCallItem(tool_index=self.current_tool_id, name=None, parameters=call.parameters),
        ]
        self.current_tool_id += 1
        return deltas

    def structure_info(self) -> _GetInfoFunc:
        def info(name: str) -> StructureInfo:
            trigger = f"{INKLING_MESSAGE_MODEL}{name}{self.bot_token}"
            return StructureInfo(
                begin=f'{trigger}{{"name":"{name}","args":',
                end=f"}}{self.eot_token}",
                trigger=trigger,
            )

        return info

    def _decode_invocation(
        self, payload_text: str, tools: list[Tool], call_index: int, header_name: Optional[str]
    ) -> Optional[ToolCallItem]:
        """The call one invocation makes, or None, logged, when its payload is rejected."""
        try:
            payload = json.loads(payload_text, parse_constant=_reject_constant)
            if not isinstance(payload, Mapping):
                raise ValueError("the payload is not a JSON object")
            return self._tool_call_item(payload, tools, call_index, header_name)
        except (ValueError, RecursionError) as exc:
            # ValueError covers malformed JSON, the integer-digit limit, NaN and infinities, and
            # lone surrogates; RecursionError, nesting deeper than the decoder recurses.
            logger.warning(f"Dropping an Inkling tool call ({exc}): {payload_text[:200]!r}")
            return None

    def _tool_call_item(
        self,
        payload: Mapping,
        tools: list[Tool],
        call_index: int,
        header_name: Optional[str],
    ) -> ToolCallItem:
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            name = header_name
        elif header_name is not None and header_name != name:
            logger.warning(
                f"Inkling tool header {header_name!r} names another tool than its payload "
                f"{name!r}; the call uses the payload's name"
            )
        args = payload.get("args")
        if not name or not isinstance(args, Mapping):
            raise ValueError("the payload needs a tool name and an object of arguments")
        name.encode("utf-8")
        parameters = json.dumps(args, ensure_ascii=False, allow_nan=False)
        parameters.encode("utf-8")

        if not hasattr(self, "_tool_indices"):
            self._tool_indices = self._get_tool_indices(tools)
        if name not in self._tool_indices:
            # Surface it anyway, which is what OpenAI does for a hallucinated
            # tool: the harness gets a structured call, returns a tool error and
            # the model can correct itself. Dropping it instead degrades the
            # invocation into terminal answer text.
            logger.warning(f"Surfacing Inkling call to undeclared tool: {name}")

        return ToolCallItem(tool_index=call_index, name=name, parameters=parameters)

    def _ensure_current_tool(self) -> None:
        if self.current_tool_id == -1:
            self.current_tool_id = 0
        while len(self.prev_tool_call_arr) <= self.current_tool_id:
            self.prev_tool_call_arr.append({})
        while len(self.streamed_args_for_tool) <= self.current_tool_id:
            self.streamed_args_for_tool.append("")

    def _split_trailing_tool_header(self, text: str) -> tuple[str, Optional[str]]:
        """Split a trailing header from `text`: the text before it, and its name if not blank."""
        message_pos = self._pending_tool_header_start(text)
        if message_pos is None:
            return text, None
        header = text[message_pos + len(INKLING_MESSAGE_MODEL) :]
        return text[:message_pos], header.strip() or None

    def _pending_tool_header_start(self, text: str) -> Optional[int]:
        """Start of a trailing `<|message_model|>` that no control token follows yet."""
        message_pos = text.rfind(INKLING_MESSAGE_MODEL)
        if message_pos < 0:
            return None
        if INKLING_CONTROL_RE.search(text, message_pos + len(INKLING_MESSAGE_MODEL)):
            return None
        return message_pos

    def _clean_normal_text(self, text: str) -> str:
        return INKLING_CONTROL_RE.sub("", INKLING_MESSAGE_HEADER_RE.sub("", text))
