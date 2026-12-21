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
"""Tool parser for the Ergo control-token chat format."""

import json
import math
import re
from typing import Any, List, NoReturn, Optional

from tensorrt_llm.logger import logger
from tensorrt_llm.serve.openai_protocol import ChatCompletionToolsParam as Tool

from .base_tool_parser import BaseToolParser
from .core_types import StreamingParseResult, StructureInfo, _GetInfoFunc
from .registry import register_tool_parser

#: The characters of a JSON number.
_NUMBER_CHARS = "0123456789.eE+-"
#: A JSON number, or the start of one, at the end of the text. Searched from where the run of
#: number characters that ends the text starts: from the start of the text, the search
#: backtracks through every earlier run and takes time quadratic in a long one's length.
_NUMBER_TAIL = re.compile(r"-?[0-9][0-9.eE+-]*\Z")
#: The inside of a string, up to its closing quote or to where the text ends. A backslash
#: that ends the text is left for the character it escapes.
_STRING_REST = re.compile(r'(?:[^"\\]|\\.)*', re.DOTALL)
#: The quote that opens a string, a number or a bare word of a payload.
_PAYLOAD_TOKEN = re.compile(r'"|-?(?:\d[\d.eE+-]*|[A-Za-z]+)')
#: The constants `json.loads` and the partial-JSON pass accept and JSON does not have.
_CONSTANTS = ("NaN", "Infinity")


def _reject_constant(name: str) -> NoReturn:
    """`json.loads` accepts NaN and the infinities, which JSON does not have."""
    raise ValueError(f"{name} is not a JSON value")


def _finite_float(text: str) -> float:
    """A JSON number past the float range reads as infinity, which JSON cannot write back."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text} is out of range")
    return value


def _out_of_range(number: str) -> bool:
    """Whether the text of a number reads as an infinity. Text that is no number does not."""
    try:
        return not math.isfinite(float(number))
    except ValueError:
        return False


@register_tool_parser("ergo", model_types=("ergo",))
class ErgoToolParser(BaseToolParser):
    """Tool parser for Ergo tool calls.

    A call is one JSON object between two special tokens, and the calls of a
    turn follow one another after the content (the checkpoint's
    `chat_template.jinja`)::

        CONTENT<ctrl3>{"name":"f","arguments":{...}}<ctrl4><ctrl3>{...}<ctrl4>

    `needs_raw_special_tokens` makes the serving layer decode with
    `skip_special_tokens=False` for a request with tools: the two tokens
    decode to nothing otherwise. The `ergo` reasoning parser runs first and
    hands this parser the text after the reasoning block, without the token
    that ends the turn.

    What the model wrote between the two tokens is a call only when it is a
    JSON object with a non-empty string `name` and at most one of `arguments`
    and `parameters`. Any other payload, and one the reply
    ends in before its closing token, is content: the text goes to the client
    without the two tokens instead of being dropped, so a reply is never
    empty because its call did not parse. The text outside the payloads is
    content wherever it stands: before, between and after the calls.

    A `<ctrl3>` inside a payload is part of a value, so a string argument
    may quote it. The exception is a payload that is not a call while the
    text after its last `<ctrl3>` is one: the model abandoned the call it
    was writing and made that one. The text before it is then text outside
    the payloads. A stream cannot tell the two apart before the `<ctrl4>`,
    so it holds the payload from its first `<ctrl3>` on until then.

    A stream reports the name of a call before its payload is whole. When
    the whole payload then is not a call, or the stream ends inside it, the
    call ends there instead of turning into content: the client keeps the
    name and the arguments streamed so far.

    Limit. The parser gets text, not token ids, so it cannot tell a control
    token from the same characters written as ordinary text: a `<ctrl4>`
    written as text inside a string argument closes the frame there.
    """

    needs_raw_special_tokens = True
    # A named `tool_choice` is constrained to one whole frame (the `ergo`
    # serving extension), so its call is read from the reply like any other.
    extracts_forced_tool_calls = True

    def __init__(self) -> None:
        super().__init__()
        self.bot_token = "<ctrl3>"  # nosec B105
        self.eot_token = "<ctrl4>"  # nosec B105
        # The base streaming pass tests for this text only when the buffer has
        # no `bot_token`, so a separator that holds one never matches there.
        self.tool_call_separator = self.eot_token + self.bot_token
        # The end of the stream that the base pass has not been given: a
        # number that may still grow, the text after the call it is reading,
        # then a tail that may still grow into `eot_token`.
        self._held = ""
        # The open payload from the first `bot_token` inside it on, when it holds one, as
        # the increments it came in. It follows `_held` in the stream. It is a list, so an
        # increment is searched for the `eot_token` once, however long the payload gets.
        self._inner: Optional[List[str]] = None
        # The end of `_inner`: the text that can form an `eot_token` with the next increment.
        self._inner_end = ""
        # Whether the base pass has reported all it can of the payload before `_inner`.
        self._inner_reported = False
        # The open payload `_first_value_not_json` read last, how far it read, and whether
        # a string is open there.
        self._scanned, self._scan_at, self._scan_in_string = "", len(self.bot_token), False

    @property
    def single_call_stops(self) -> tuple[str, ...]:
        # A frame holds one call and `<ctrl4>` closes it, so generation that stops on the
        # first one has written exactly one call. It is one token, so it has one form.
        return (self.eot_token,)

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

    @staticmethod
    def _load_call(payload: str) -> Optional[dict[str, Any]]:
        """The JSON object of a call, or None for a payload that is content."""
        try:
            call = json.loads(payload, parse_constant=_reject_constant, parse_float=_finite_float)
        except ValueError:  # json.JSONDecodeError is one
            return None
        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
            return None
        # The base pass reports no call without a name, and none with both argument keys.
        if not call["name"] or ("arguments" in call and "parameters" in call):
            return None
        return call

    def _abandoned_before(self, payload: str) -> int:
        """Where the call starts that the model made after it abandoned `payload`, or -1.

        `payload` is not a call. The model abandoned it for another one when the text after
        the last `bot_token` in it is a call. Any other `bot_token` is part of the payload.
        """
        start = payload.rfind(self.bot_token)
        if start == -1 or self._load_call(payload[start + len(self.bot_token) :]) is None:
            return -1
        return start

    def _without_tokens(self, text: str) -> str:
        """The content that text from outside the payloads gives: the two tokens are dropped."""
        return text.replace(self.bot_token, "").replace(self.eot_token, "")

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """Read the calls of a whole reply.

        Everything else is content, in the order of the reply: the text
        before, between and after the calls, a payload that is not a call,
        and one cut off before its closing token.
        """
        content, calls, position = [], [], 0
        # Each `eot_token` is searched for once and each stretch of text is read once, so the
        # time is linear in the reply, whatever number of `bot_token` it holds.
        while (end := text.find(self.eot_token, position)) != -1:
            start = text.find(self.bot_token, position, end)
            before = text[position : end if start == -1 else start]
            content.append(self._without_tokens(before))
            position = end + len(self.eot_token)
            if start == -1:
                continue
            payload = text[start + len(self.bot_token) : end]
            call = self._load_call(payload)
            if call is None and (abandoned := self._abandoned_before(payload)) != -1:
                content.append(self._without_tokens(payload[:abandoned]))
                payload = payload[abandoned + len(self.bot_token) :]
                call = self._load_call(payload)
            if call is None:
                logger.warning_once(
                    "An Ergo tool call did not parse and is returned as content "
                    f"({len(payload)} characters)",
                    key="ergo_tool_call_as_content",
                )
                content.append(payload)
            else:
                calls.extend(self.parse_base_json(call, tools))
        content.append(self._without_tokens(text[position:]))
        return StreamingParseResult(normal_text="".join(content), calls=calls)

    def _first_value_not_json(self, payload: str) -> tuple[Optional[int], bool]:
        """Where the open payload first holds a value that JSON cannot write.

        Returns `(position, whole)`. `whole` is true for a number past the float range and
        for NaN or an infinity. It is false for a bare word at the end of the text that may
        still grow into NaN or an infinity. `position` is None when the payload holds
        neither. Nothing inside a string is a value.

        A payload grows by an increment at a time, so the scan goes on from where the last
        one stopped: after the last token that was whole, or inside the open string.
        """
        if not payload.startswith(self._scanned):
            # Another payload, or a `-` that has since joined the number held back.
            self._scan_at, self._scan_in_string = len(self.bot_token), False
        self._scanned, position = payload, self._scan_at
        while position < len(payload):
            if self._scan_in_string:
                position = _STRING_REST.match(payload, position).end()
                if position == len(payload) or payload[position] != '"':
                    break
                position, self._scan_in_string = position + 1, False
            token = _PAYLOAD_TOKEN.search(payload, position)
            if token is None:
                break
            text = token.group()
            word = text.lstrip("-")
            if text == '"':
                self._scan_in_string = True
            elif word in _CONSTANTS or (word[0].isdigit() and _out_of_range(text)):
                self._scan_at = token.start()
                return token.start(), True
            elif token.end() == len(payload):
                # It may still grow, so the next scan reads it again.
                self._scan_at = token.start()
                grows_into_one = any(constant.startswith(word) for constant in _CONSTANTS)
                return (token.start(), False) if grows_into_one else (None, False)
            position = token.end()
        self._scan_at = position
        return None, False

    def _end_reported_call(self) -> None:
        """Close the call whose name was reported, as the base pass does after a whole call."""
        if self.current_tool_id < len(self.prev_tool_call_arr):
            self.prev_tool_call_arr[self.current_tool_id].clear()
        self.streamed_args_for_tool[self.current_tool_id] = ""
        self.current_tool_name_sent = False
        self.current_tool_id += 1

    def _take_for_base_pass(self, text: str) -> tuple[str, str]:
        """Split the pending text into content and the text of one call.

        The base pass reads the JSON after the first `bot_token` of its
        buffer and takes all the text behind it for that JSON, so the text
        that follows a call can stop it from reading the call. It therefore
        gets an emptied buffer and one call at a time: the text returned for
        it starts at the next `bot_token` and ends with the `eot_token` of
        that payload. The text after that waits in `_held`.

        The text before that call is released as content, and so is a whole
        payload that is not a call. When the name of such a payload was
        reported, the call ends instead and the payload is dropped. The same
        holds for the text of a call the model abandoned for another one
        (`_abandoned_before`).

        An open payload is returned up to the first `bot_token` inside it.
        The rest waits in `_inner` for the `eot_token`.
        """
        pending, content = self._buffer + text, []
        self._buffer = ""
        while (start := pending.find(self.bot_token)) != -1:
            content.append(self._without_tokens(pending[:start]))
            pending = pending[start:]
            end = pending.find(self.eot_token)
            if end == -1:
                inner = pending.find(self.bot_token, len(self.bot_token))
                if inner != -1:
                    pending, self._inner = pending[:inner], [pending[inner:] + self._held]
                    self._inner_end, self._held = self._inner[0][-len(self.eot_token) :], ""
                    self._inner_reported = False
                break
            payload = pending[len(self.bot_token) : end]
            end += len(self.eot_token)
            if self._load_call(payload) is not None:
                pending, self._held = pending[:end], pending[end:] + self._held
                break
            abandoned = self._abandoned_before(payload)
            if abandoned != -1:
                # The call that follows is read on the next pass of the loop.
                end = len(self.bot_token) + abandoned
                payload = pending[len(self.bot_token) : end]
            if self.current_tool_name_sent:
                logger.warning_once(
                    "An Ergo tool call did not parse after its name was streamed and ends "
                    f"with the arguments streamed so far ({len(payload)} characters)",
                    key="ergo_tool_call_ended_early",
                )
                self._end_reported_call()
            elif abandoned != -1:
                content.append(self._without_tokens(payload))
            else:
                logger.warning_once(
                    "An Ergo tool call did not parse and is streamed as content "
                    f"({len(payload)} characters)",
                    key="ergo_tool_call_as_content",
                )
                content.append(payload)
            pending = pending[end:]
        return "".join(content), pending

    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        """Release the content and give the base pass one call at a time.

        A part of `<ctrl4>` at the end of the increment waits here for the
        rest of it, and so does a number at the end of an open payload. A
        value that JSON does not have, and the payload after it, wait for the
        `<ctrl4>` that shows the payload is not a call.

        The base pass reports the name of a call before its payload is whole.
        When the whole payload then is not a call, the call ends there. The
        client keeps the name and the arguments streamed so far. The rest of
        the payload is dropped, and the text after it is parsed as usual, so
        the calls that follow get the next indices.
        """
        if self._inner is not None:
            self._inner.append(new_text)
            end = self._inner_end + new_text
            if self.eot_token not in end:
                self._inner_end = end[-len(self.eot_token) :]
                if self._inner_reported:
                    return StreamingParseResult()
                # The base pass reports one step of a call an increment: the name, then the
                # arguments. It goes on with the payload it has until a pass changes nothing.
                before = self._streaming_state()
                result = super().parse_streaming_increment("", tools)
                self._inner_reported = self._streaming_state() == before
                return result
            new_text, self._inner = "".join(self._inner), None
        text = self._held + new_text
        # `<ctrl3` is the one part of `bot_token` that is no part of `eot_token`.
        held = max(
            self._ends_with_partial_token(text, self.eot_token),
            self._ends_with_partial_token(text, self.bot_token),
        )
        text, self._held = text[: len(text) - held], text[len(text) - held :]
        content, text = self._take_for_base_pass(text)
        if text.startswith(self.bot_token) and not text.endswith(self.eot_token):
            # The base pass reports a number as soon as its text parses and sends only what
            # is appended after that, so `0.000` goes out as `0` and `0.00001` then adds
            # `e-05`. A number at the end of an open payload waits for the text that ends it.
            number = _NUMBER_TAIL.search(text, len(text.rstrip(_NUMBER_CHARS)))
            if number is not None:
                text, self._held = text[: number.start()], number.group() + self._held
            # The base pass also writes a number past the float range, NaN and the
            # infinities back as `Infinity` or `NaN`, which the whole payload is refused
            # for. It gets the payload up to such a value only, and nothing of a payload
            # whose name is not reported yet, so that one is content when it closes.
            position, whole = self._first_value_not_json(text)
            if position is not None:
                if whole and not self.current_tool_name_sent:
                    position = 0
                text, self._held = text[:position], text[position:] + self._held
        result = super().parse_streaming_increment(text, tools)
        if content:
            result.normal_text = content + result.normal_text
        return result

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        """Also release what the stream still holds and no call accounts for.

        The tail held back as a possible marker could still grow into one; the
        stream ended, so it is content. So is a payload cut off before the
        name of its call was reported. A call whose name was reported keeps
        the arguments streamed so far.
        """
        result = super().finish(tools)
        self._buffer += self._held + "".join(self._inner or ())
        self._held, self._inner = "", None
        if self._buffer and not self.current_tool_name_sent:
            result.normal_text += self._without_tokens(self._buffer)
            self._buffer = ""
        return result

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin=self.bot_token + '{"name":"' + name + '","arguments":',
            end="}" + self.eot_token,
            trigger=self.bot_token,
        )
