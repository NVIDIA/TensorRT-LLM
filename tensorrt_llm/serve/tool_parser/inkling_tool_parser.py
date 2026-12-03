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
from collections.abc import Mapping
from typing import NoReturn, Optional

from tensorrt_llm.llmapi.reasoning.inkling import (
    INKLING_CONTENT_MODEL_END_SAMPLING,
    INKLING_CONTROL_RE,
    INKLING_END_MESSAGE,
    INKLING_MAX_REPARSE_CHARS,
    INKLING_MESSAGE_HEADER_RE,
    INKLING_MESSAGE_MODEL,
    INKLING_TOOL_CALL_MARKER,
    InklingInvocation,
    inkling_partial_control_length,
)
from tensorrt_llm.logger import logger

from ..openai_protocol import ChatCompletionToolsParam as Tool
from .base_tool_parser import BaseToolParser
from .core_types import StreamingParseResult, StructureInfo, ToolCallItem, _GetInfoFunc

# The characters of a pending header that a control token split across deltas may start in: one
# fewer than the longest control token.
_SPLIT_TOKEN_TAIL = len(INKLING_CONTENT_MODEL_END_SAMPLING) - 1
# How much of a model-written string a log line quotes.
_LOGGED_CHARS = 200
# The text one parsing step takes at most.
_STEP_CHARS = 4096


def _reject_constant(name: str) -> NoReturn:
    raise ValueError(f"{name} is not a valid JSON number")


class InklingToolParser(BaseToolParser):
    """Tool parser for Inkling 2's JSON tool invocations.

    The model writes a call as

        <|message_model|>name<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>

    The chat template renders the header's name and the payload's from the same call. As in the
    checkpoint's `response_template`, the call takes the payload's name; the header's name is used
    only when the payload's is missing or blank, and a mismatch is logged. A payload that is not a
    JSON object with such a name and an object `args`, or that holds a value JSON cannot carry
    (NaN, an infinity, a lone surrogate), drops its own invocation only.

    An invocation ends where `InklingInvocation` says: at the first `<|end_message|>` after which
    its payload is complete JSON, so one inside a string of the arguments stays in the arguments. A
    payload that can no longer become valid JSON ends at its first `<|end_message|>`, and the text
    after that token is output again; once a response has parsed `INKLING_MAX_REPARSE_CHARS`
    characters again this way, such a payload reads on to the end of the output. A complete payload
    at the end of the output is a call even without an end token. An invocation the output leaves
    unfinished is dropped, with what follows its marker; after generation ended with
    `<|content_model_end_sampling|>`, one such payload per response ends at its first
    `<|end_message|>` instead.

    Text before, between and after the invocations is content. Message headers and control tokens
    are framing and are removed from it, from each text segment on its own and in one pass. The
    one-shot parse is the streaming parse of the whole text.
    """

    # The delimiters are registered special tokens, so the serving layer has to
    # keep them in the decoded text or there is nothing left to parse.
    needs_raw_special_tokens = True

    def __init__(self) -> None:
        super().__init__()
        self.bot_token = INKLING_TOOL_CALL_MARKER
        self.eot_token = INKLING_END_MESSAGE
        # Streaming: the name in the header of the open invocation, if it had one.
        self._current_header_name: Optional[str] = None
        # While a header waits for the control token that ends its name, the name so far, in
        # pieces joined once that token arrives, and its last characters, which the next delta is
        # searched with for a token split across the two; None while no header waits.
        self._header_parts: Optional[list[str]] = None
        self._header_tail = ""
        # The open invocation, if any, and how much text the response may still parse again after
        # malformed payloads (`InklingInvocation`).
        self._invocation: Optional[InklingInvocation] = None
        self._reparse_budget = INKLING_MAX_REPARSE_CHARS

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: list[Tool]) -> StreamingParseResult:
        """Parse a whole response: the calls and content that streaming reports for it."""
        parser = type(self)()
        streamed = parser.parse_streaming_increment(text, tools)
        tail = parser.finish(tools)
        names: dict[int, str] = {}
        arguments: dict[int, str] = {}
        for delta in streamed.calls + tail.calls:
            if delta.name:
                names[delta.tool_index] = delta.name
            arguments[delta.tool_index] = arguments.get(delta.tool_index, "") + delta.parameters
        return StreamingParseResult(
            normal_text=streamed.normal_text + tail.normal_text,
            calls=[
                ToolCallItem(tool_index=index, name=name, parameters=arguments[index])
                for index, name in sorted(names.items())
            ],
        )

    def parse_streaming_increment(self, new_text: str, tools: list[Tool]) -> StreamingParseResult:
        """Report the content and every call that the text so far completes."""
        normal: list[str] = []
        calls: list[ToolCallItem] = []
        # Bounded steps: the text after a call that ends in the middle of a step is copied once
        # per call, so this keeps that copying linear in the output. Longer text that a call
        # leaves to parse again is parsed in steps as well, before what follows it.
        pending = [(new_text, 0)]
        while pending:
            source, begin = pending.pop()
            if begin >= len(source):
                continue
            pending.append((source, begin + _STEP_CHARS))
            text: Optional[str] = source[begin : begin + _STEP_CHARS]
            while text is not None:
                invocation, header_parts = self._invocation, self._header_parts
                if invocation is not None:
                    invocation.feed(text)
                    text = None if invocation.end is None else self._close(invocation, tools, calls)
                    if text is not None and len(text) > _STEP_CHARS:
                        pending.append((text, 0))
                        text = None
                elif header_parts is not None:
                    text = self._feed_header(header_parts, text, normal)
                else:
                    text = self._feed_text(text, normal)
        return StreamingParseResult(normal_text="".join(normal), calls=calls)

    def finish(self, tools: list[Tool]) -> StreamingParseResult:
        """Report what the stream left when generation ended.

        An open invocation ends as `InklingInvocation.finish` decides, and the text after it is
        parsed as more output; only one such payload per response falls back to its first
        `<|end_message|>`, so that text is parsed again only once. A held partial control token is
        text. A pending tool header and an unfinished invocation are dropped.
        """
        normal: list[str] = []
        calls: list[ToolCallItem] = []
        fallback = True
        while (invocation := self._invocation) is not None:
            invocation.finish(fallback)
            rest = self._close(invocation, tools, calls)
            if rest is None:
                break
            fallback = fallback and invocation.complete
            result = self.parse_streaming_increment(rest, tools)
            normal.append(result.normal_text)
            calls.extend(result.calls)
        if self._header_parts is None:
            normal.append(self._clean_normal_text(self._buffer))
        self._buffer = self._header_tail = ""
        self._reparse_budget = INKLING_MAX_REPARSE_CHARS
        self._header_parts = None
        self._current_header_name = None
        return StreamingParseResult(normal_text="".join(normal), calls=calls)

    def _feed_text(self, text: str, normal: list[str]) -> Optional[str]:
        """Text outside invocations: report it, up to the first header or invocation marker."""
        text, self._buffer = self._buffer + text, ""
        header = text.find(INKLING_MESSAGE_MODEL)
        marker = text.find(self.bot_token)
        if marker >= 0 and (header < 0 or marker < header):
            # An invocation without a header.
            normal.append(self._clean_normal_text(text[:marker]))
            self._open(None)
            return text[marker + len(self.bot_token) :]
        if header >= 0:
            normal.append(self._clean_normal_text(text[:header]))
            self._header_parts, self._header_tail = [], ""
            return text[header + len(INKLING_MESSAGE_MODEL) :]
        held_from = len(text) - inkling_partial_control_length(text)
        normal.append(self._clean_normal_text(text[:held_from]))
        self._buffer = text[held_from:]
        return None

    def _feed_header(self, parts: list[str], text: str, normal: list[str]) -> Optional[str]:
        """A header's name: it ends at the next control token, which says whether it names a tool."""
        window = self._header_tail + text
        match = INKLING_CONTROL_RE.search(window)
        parts.append(text)
        if match is None:
            self._header_tail = window[-_SPLIT_TOKEN_TAIL:]
            return None
        whole = "".join(parts)
        token_start = len(whole) - len(window) + match.start()
        name, rest = whole[:token_start], whole[token_start:]
        self._header_parts, self._header_tail = None, ""
        if match.group() == self.bot_token:
            self._open(name.strip() or None)
            return rest[len(self.bot_token) :]
        # The header opens a block that is not a call: it is framing.
        normal.append(self._clean_normal_text(INKLING_MESSAGE_MODEL + name))
        return rest

    def _open(self, header_name: Optional[str]) -> None:
        self._current_header_name = header_name
        self._invocation = InklingInvocation(self._reparse_budget)

    def _close(
        self, invocation: InklingInvocation, tools: list[Tool], calls: list[ToolCallItem]
    ) -> Optional[str]:
        """Report an invocation's call; returns the text after its end, None if it is unfinished."""
        self._invocation = None
        header_name, self._current_header_name = self._current_header_name, None
        self._reparse_budget -= invocation.reparsed
        if invocation.end is None:
            return None
        calls.extend(self._report_call(invocation.payload, tools, header_name))
        return invocation.rest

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
            logger.warning(
                f"Dropping an Inkling tool call ({exc}): {payload_text[:_LOGGED_CHARS]!r}"
            )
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
                f"Inkling tool header {header_name[:_LOGGED_CHARS]!r} names another tool than its "
                f"payload {name[:_LOGGED_CHARS]!r}; the call uses the payload's name"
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
            logger.warning(f"Surfacing Inkling call to undeclared tool: {name[:_LOGGED_CHARS]!r}")

        return ToolCallItem(tool_index=call_index, name=name, parameters=parameters)

    def _ensure_current_tool(self) -> None:
        if self.current_tool_id == -1:
            self.current_tool_id = 0
        while len(self.prev_tool_call_arr) <= self.current_tool_id:
            self.prev_tool_call_arr.append({})
        while len(self.streamed_args_for_tool) <= self.current_tool_id:
            self.streamed_args_for_tool.append("")

    def _clean_normal_text(self, text: str) -> str:
        return INKLING_CONTROL_RE.sub("", INKLING_MESSAGE_HEADER_RE.sub("", text))
