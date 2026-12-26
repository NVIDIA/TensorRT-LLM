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

from typing import Any, Optional

from .base import (ReasoningParserResult, _BufferedReasoningParser,
                   _trailing_partial_marker)
from .registry import register_reasoning_parser

_RESPONSE_CHANNEL_CLOSE = "<|close|>response<|sep|>"

_RESPONSE_CHANNEL_OPEN = "<|open|>response<|sep|>"


@register_reasoning_parser("kimi_k3", model_types=('kimi_k3', ))
class KimiK3ReasoningParser(_BufferedReasoningParser):
    """Reasoning parser for Kimi-K3 XTML output.

    K3 renders assistant messages as an XTML tag stream built from the
    special tokens ``<|open|>`` / ``<|close|>`` / ``<|sep|>`` /
    ``<|end_of_msg|>`` with plain-text tag headers (see the checkpoint's
    ``encoding_k3.py``)::

        <|open|>think<|sep|>REASONING<|close|>think<|sep|>
        <|open|>response<|sep|>CONTENT<|close|>response<|sep|>
        [<|open|>tools<|sep|>...calls...<|close|>tools<|sep|>]
        <|close|>message<|sep|><|end_of_msg|>

    The generation prompt already ends inside ``<|open|>think<|sep|>``
    (thinking mode, the default) or ``<|open|>response<|sep|>``
    (``chat_template_kwargs={"thinking": False}``), so the model output
    begins mid-channel with no opening tag.

    This parser emits the think body as ``reasoning_content`` and the
    response body as ``content``. A ``tools`` section is passed through
    into ``content`` verbatim (special tokens included) so the ``kimi_k3``
    tool parser can consume it; all other structural markup is dropped.
    """

    needs_raw_special_tokens = True
    compact_special_tokens = True

    OPEN = "<|open|>"
    CLOSE = "<|close|>"
    SEP = "<|sep|>"
    EOM = "<|end_of_msg|>"
    TOOLS_END = CLOSE + "tools" + SEP

    def __init__(self,
                 *,
                 chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        super().__init__(chat_template_kwargs=chat_template_kwargs)
        thinking = True
        if chat_template_kwargs is not None:
            thinking = chat_template_kwargs.get("thinking", True) is not False
        # Channel the model starts generating in (its opening tag is part
        # of the prompt).
        self._initial_channel = "think" if thinking else "response"
        self._reset()

    def _reset(self) -> None:
        self._buffer = ""
        # 'body' | 'open_header' | 'close_header' | 'tools_pass' | 'done'
        self._state = "body"
        self._channel: Optional[str] = self._initial_channel

    def _emit(self, text: str, content: list, reasoning: list) -> None:
        if not text:
            return
        if self._channel == "think":
            reasoning.append(text)
        elif self._channel == "response":
            content.append(text)
        # channel None: structural gap – dropped

    def _step(self, content: list, reasoning: list) -> bool:
        """Consume as much of the buffer as possible.

        Returns False when more input is needed.
        """
        buf = self._buffer
        if self._state == "done":
            self._buffer = ""
            return False
        if self._state == "body":
            markers = (self.OPEN, self.CLOSE, self.EOM)
            indices = [(buf.find(m), m) for m in markers]
            indices = [(i, m) for i, m in indices if i != -1]
            if not indices:
                hold = _trailing_partial_marker(buf, *markers)
                emit_len = len(buf) - hold
                self._emit(buf[:emit_len], content, reasoning)
                self._buffer = buf[emit_len:]
                return False
            idx, marker = min(indices)
            self._emit(buf[:idx], content, reasoning)
            self._buffer = buf[idx + len(marker):]
            if marker == self.OPEN:
                self._state = "open_header"
            elif marker == self.CLOSE:
                self._state = "close_header"
            else:
                self._state = "done"
                self._buffer = ""
            return True
        if self._state in ("open_header", "close_header"):
            idx = buf.find(self.SEP)
            if idx == -1:
                return False
            header = buf[:idx]
            self._buffer = buf[idx + len(self.SEP):]
            tag = header.split(None, 1)[0] if header.split() else ""
            if self._state == "open_header":
                if tag == "think":
                    self._channel = "think"
                elif tag == "response":
                    self._channel = "response"
                elif tag == "tools":
                    # Replay the section opener for the tool parser.
                    self._channel = "response"
                    self._emit(self.OPEN + header + self.SEP, content,
                               reasoning)
                    self._state = "tools_pass"
                    return True
                else:
                    self._channel = None
            else:
                if tag == "message":
                    self._state = "done"
                    self._buffer = ""
                    return False
                self._channel = None
            self._state = "body"
            return True
        if self._state == "tools_pass":
            idx = buf.find(self.TOOLS_END)
            if idx == -1:
                hold = _trailing_partial_marker(buf, self.TOOLS_END)
                emit_len = len(buf) - hold
                self._emit(buf[:emit_len], content, reasoning)
                self._buffer = buf[emit_len:]
                return False
            end = idx + len(self.TOOLS_END)
            self._emit(buf[:end], content, reasoning)
            self._buffer = buf[end:]
            self._channel = None
            self._state = "body"
            return True
        raise RuntimeError("Unreachable state in `KimiK3ReasoningParser._step`")

    def _feed(self, text: str) -> ReasoningParserResult:
        self._buffer += text
        content: list = []
        reasoning: list = []
        while self._step(content, reasoning):
            pass
        return ReasoningParserResult(content="".join(content),
                                     reasoning_content="".join(reasoning))

    def finish(self) -> ReasoningParserResult:
        remaining = self._buffer
        self._buffer = ""
        if not remaining or self._state == "done":
            return ReasoningParserResult()
        if self._state in ("body", "tools_pass"):
            if self._channel == "think":
                return ReasoningParserResult(reasoning_content=remaining)
            if self._channel == "response":
                return ReasoningParserResult(content=remaining)
        # Header fragments and structural-gap text are dropped.
        return ReasoningParserResult()

    def structured_output_format(
        self, content: dict[str, Any],
        chat_template_kwargs: Optional[dict[str,
                                            Any]]) -> Optional[dict[str, Any]]:
        """Place the constraint on the K3 XTML response channel.

        The generation prompt already ends inside the channel the model
        starts in. In thinking mode (the default) the response channel opens
        mid-generation, so trigger the user constraint on it. In non-thinking
        mode the prompt ends inside ``<|open|>response<|sep|>``, the trigger
        would never be generated, and the raw grammar applies from the first
        generated token instead.
        """
        thinking = (chat_template_kwargs or {}).get("thinking",
                                                    True) is not False
        if not thinking:
            return None
        return {
            "type":
            "triggered_tags",
            "triggers": [_RESPONSE_CHANNEL_OPEN],
            "tags": [
                {
                    "begin": _RESPONSE_CHANNEL_OPEN,
                    "content": content,
                    "end": _RESPONSE_CHANNEL_CLOSE,
                },
            ],
            "stop_after_first":
            True,
        }
