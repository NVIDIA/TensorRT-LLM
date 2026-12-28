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

import re
from typing import Any, NamedTuple, Optional

from .base import (ReasoningParserResult, _BufferedReasoningParser,
                   _trailing_partial_marker)
from .registry import register_reasoning_parser

_FINAL_CHANNEL_START = "<|channel|>final<|message|>"

_BEAM_START = "<|start|>"
_BEAM_END = "<|end|>"
_BEAM_MESSAGE = "<|message|>"
_BEAM_CHANNEL = "<|channel|>"
_BEAM_CONSTRAIN = "<|constrain|>"
_BEAM_RETURN = "<|return|>"
_BEAM_CALL = "<|call|>"
_BEAM_TAGS = (_BEAM_START, _BEAM_END, _BEAM_MESSAGE, _BEAM_CHANNEL,
              _BEAM_CONSTRAIN, _BEAM_RETURN, _BEAM_CALL)
_BEAM_BODY_TERMINATORS = (_BEAM_END, _BEAM_RETURN, _BEAM_CALL)
_BEAM_TAG_PATTERN = re.compile("|".join(map(re.escape, _BEAM_TAGS)))
_BEAM_BODY_PATTERN = re.compile("|".join(map(re.escape,
                                             _BEAM_BODY_TERMINATORS)))
_BEAM_ANALYSIS = "analysis"
_BEAM_FINAL = "final"

_BEAM_HEADER = "header"
_BEAM_BODY = "body"
_BEAM_BETWEEN_MESSAGES = "between"
_BEAM_DONE = "done"


class _BeamOutput(NamedTuple):
    content: list[str]
    reasoning: list[str]

    def result(self) -> ReasoningParserResult:
        return ReasoningParserResult(content="".join(self.content),
                                     reasoning_content="".join(self.reasoning))


@register_reasoning_parser("beam_harmony_text", model_types=('beam', ))
class BeamHarmonyTextParser(_BufferedReasoningParser):
    """Split a Beam channel reply into ``reasoning_content`` and ``content``.

    The Beam checkpoints write their reply as channel messages after the chat
    template's bare ``<|start|>assistant`` generation prefix::

        <|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>...<|return|>

    Most delimiters are ordinary vocabulary tokens, but the tokenizer config
    declares ``<|return|>`` as EOS, so Transformers treats it as special.
    Decoding with ``skip_special_tokens=False`` preserves this terminator so
    the parser can enter its completed state. Analysis bodies go to
    ``reasoning_content`` and final bodies to ``content``; every
    header and terminator is dropped. Inside a body, header markers are literal
    text; only <|end|>, <|return|>, and <|call|> terminate the body.
    A reply without channel headers is final
    text. Ordinary text before the first header is also final text. Parsing
    is incremental: a possible delimiter split across stream
    chunks is held back until it is resolved, and ``finish`` releases a held
    tail that is ordinary text. ``parse`` runs the same machine over a whole
    reply, so streamed and non-streamed fields agree. Tool calls are not
    supported; a message on any other channel is ignored.
    """

    # Ending an analysis message does not open a final message in Beam Harmony.
    supports_thinking_budget = False
    needs_raw_special_tokens = True
    reasoning_start = _BEAM_CHANNEL + _BEAM_ANALYSIS + _BEAM_MESSAGE
    reasoning_end = _BEAM_END

    def __init__(self,
                 *,
                 chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        super().__init__(chat_template_kwargs=chat_template_kwargs)
        self._reset()

    def _reset(self) -> None:
        self._state = _BEAM_HEADER
        self._channel: Optional[str] = None
        self._header: list[str] = []
        self._buffer = ""
        self._saw_header = False

    def _emit(self, text: str, out: _BeamOutput) -> None:
        if not text:
            return
        if self._channel == _BEAM_ANALYSIS:
            out.reasoning.append(text)
        elif self._channel == _BEAM_FINAL or (self._channel is None
                                              and not self._saw_header):
            out.content.append(text)

    def _feed(self, text: str) -> ReasoningParserResult:
        out = _BeamOutput(content=[], reasoning=[])
        data = self._buffer + text
        self._buffer = ""
        cursor = 0
        while cursor < len(data) and self._state != _BEAM_DONE:
            in_body = self._state == _BEAM_BODY
            markers = _BEAM_BODY_TERMINATORS if in_body else _BEAM_TAGS
            pattern = _BEAM_BODY_PATTERN if in_body else _BEAM_TAG_PATTERN
            # Search forward without rescanning or copying the unconsumed suffix.
            match = pattern.search(data, cursor)
            if match is None:
                tail = data[cursor:]
                hold = _trailing_partial_marker(tail, *markers)
                chunk = tail[:len(tail) - hold]
                self._buffer = tail[len(tail) - hold:]
                tag = None
            else:
                chunk = data[cursor:match.start()]
                cursor = match.end()
                tag = match.group()
            if in_body:
                self._emit(chunk, out)
            elif self._state == _BEAM_HEADER:
                if self._header or self._saw_header:
                    if chunk:
                        self._header.append(chunk)
                else:
                    # Text before any header: a reply without channels is
                    # final text.
                    self._emit(chunk, out)
            if tag is None:
                break
            if tag == _BEAM_CHANNEL:
                self._state, self._header, self._saw_header = _BEAM_HEADER, [], True
            elif tag == _BEAM_MESSAGE:
                if self._state == _BEAM_HEADER:
                    self._channel = "".join(self._header).split(
                        _BEAM_CONSTRAIN)[0].strip().split(" ")[0] or None
                    self._header = []
                self._state = _BEAM_BODY
            elif tag == _BEAM_CONSTRAIN:
                self._header.append(_BEAM_CONSTRAIN)
            elif tag in (_BEAM_END, _BEAM_START):
                self._state, self._channel, self._header = _BEAM_BETWEEN_MESSAGES, None, []
            elif tag in (_BEAM_RETURN, _BEAM_CALL):
                self._state, self._channel = _BEAM_DONE, None
        return out.result()

    def finish(self) -> ReasoningParserResult:
        held, self._buffer = self._buffer, ""
        out = _BeamOutput(content=[], reasoning=[])
        if self._state == _BEAM_BODY and held:
            self._emit(held, out)
        elif (self._state == _BEAM_HEADER and not self._saw_header
              and not self._header and held):
            self._emit(held, out)
        return out.result()

    @classmethod
    def validate_tools(cls, tools: list[Any] | None) -> None:
        if tools:
            raise ValueError(
                "Tool calling is not supported with reasoning_parser='beam_harmony_text'. "
                "Omit tools or pass an empty tools list.")

    def structured_output_format(
            self, content: dict[str, Any],
            chat_template_kwargs: dict[str, Any] | None) -> dict[str, Any]:
        # The assistant prefix may already be in the prompt; trigger on the
        # final channel itself, whether or not an analysis message precedes it.
        return {
            "type": "triggered_tags",
            "triggers": [_FINAL_CHANNEL_START],
            "tags": [{
                "begin": _FINAL_CHANNEL_START,
                "content": content,
                "end": ""
            }],
            "stop_after_first": True,
        }
