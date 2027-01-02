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
"""Reasoning parser for the Ergo control-token chat format."""

import re
from typing import Any, Optional

from .base import BaseReasoningParser, ReasoningParserResult, _trailing_partial_marker
from .registry import register_reasoning_parser


@register_reasoning_parser("ergo", model_types=("ergo",))
class ErgoReasoningParser(BaseReasoningParser):
    """Reasoning parser for an Ergo assistant turn.

    The turn is framed by special tokens (the checkpoint's
    `chat_template.jinja`)::

        <ctrl1>REASONING<ctrl2>CONTENT[<ctrl3>{tool call}<ctrl4>]...<ctrl100>

    The generation prompt ends with `<ctrl1>`, so the output starts inside
    the reasoning block. With `enable_thinking=False` the prompt ends with
    `<ctrl1><ctrl2>` and the output is content from its first token.

    The reasoning block goes to `reasoning_content` and the text after it to
    `content`. Tool-call frames stay in `content` as written, special tokens
    included, for the `ergo` tool parser. A `<ctrl3>` inside the reasoning
    block also ends it: the model started a call without closing the block,
    so the frame and everything after it are content, and a `<ctrl2>` that
    follows is dropped. From `<ctrl3>` to its `<ctrl4>` the text is the
    call's and passes as written: a `<ctrl1>`, a `<ctrl2>` or a turn end
    there is not acted on, so the tool parser decides on the payload the
    model wrote. A turn end that a frame without its `<ctrl4>` ends in closed
    the turn and is hidden.

    By default, the engine stops on the turn-end token IDs. The parser
    removes the text of `<ctrl100>` and `<eos>` outside frames, but keeps
    any text that follows. If the request sets `ignore_eos`, the parser
    stops at the first of these markers outside a frame.
    This cutoff is applied during response parsing. Generation still
    follows the engine's stopping criteria, and completion token counts
    include tokens whose text the parser suppresses.

    `needs_raw_special_tokens` makes the serving layer decode with
    `skip_special_tokens=False`: the markers are special tokens and decode
    to nothing otherwise.

    Limits. The parser gets text, not token ids, so it cannot tell a control
    token from the same characters written as ordinary text. `<ctrl100>` or
    `<eos>` written as text is removed. A `<ctrl2>` written as text in the
    reasoning ends the block there, and a `<ctrl3>` written as text starts
    the content and a frame that lasts until the next `<ctrl4>`.
    """

    needs_raw_special_tokens = True
    accepts_ignore_eos = True
    resolves_thinking_from_prompt = True
    reasoning_start = "<ctrl1>"
    reasoning_end = "<ctrl2>"
    #: Open and close a tool-call frame.
    tool_call_start = "<ctrl3>"
    tool_call_end = "<ctrl4>"
    #: Either one closes the turn (`generation_config.json`: eos ids 248 and 1).
    turn_ends = ("<ctrl100>", "<eos>")

    # `ThinkingBudgetLogitsProcessor` counts from the last `<ctrl1>` to a `<ctrl2>`. A call can
    # start inside the reasoning block, so its tokens would count and the forced `<ctrl2>` would
    # land inside its arguments. A thinking budget is rejected instead.
    supports_thinking_budget = False

    #: The prompt opens the reasoning block, so the model writes no `<ctrl1>`
    #: of its own, and the block's first token is text: not its close, the end
    #: of the turn, a tool-call frame or a turn label.
    thinking_bad_words = (
        "<ctrl1>",
        "<ctrl1><ctrl2>",
        "<ctrl1><ctrl100>",
        "<ctrl1><eos>",
        "<ctrl1><ctrl3>",
        "<ctrl1><ctrl4>",
        "<ctrl1><ctrl0>",
    )

    #: The markers each state acts on. Inside a frame only its close is one.
    _MARKERS = {
        "reasoning": (reasoning_start, reasoning_end, tool_call_start) + turn_ends,
        "content": (reasoning_start, reasoning_end, tool_call_start) + turn_ends,
        "frame": (tool_call_end,),
    }
    _PATTERNS = {
        state: re.compile("|".join(re.escape(marker) for marker in markers))
        for state, markers in _MARKERS.items()
    }

    def __init__(
        self, *, chat_template_kwargs: Optional[dict[str, Any]] = None, ignore_eos: bool = False
    ) -> None:
        super().__init__(chat_template_kwargs=chat_template_kwargs)
        self._ignore_eos = ignore_eos
        # The template opens the reasoning block unless `enable_thinking` is
        # false. The serving layer sets the key from the rendered prompt.
        kwargs = chat_template_kwargs or {}
        self._starts_in_reasoning = kwargs.get("enable_thinking") is not False
        self._reset()

    def structured_output_format(
        self, content: dict[str, Any], chat_template_kwargs: Optional[dict[str, Any]]
    ) -> Optional[dict[str, Any]]:
        """Start the constraint where the content starts.

        The generation prompt ends with `<ctrl1>`, so the output starts inside
        the reasoning block and the constraint follows the `<ctrl2>` that
        closes it. With `enable_thinking=False` the prompt ends with
        `<ctrl1><ctrl2>`, the output is content from its first token, and the
        raw grammar applies from there.
        """
        if (chat_template_kwargs or {}).get("enable_thinking") is False:
            return None
        return self._reasoning_sequence(content, prefilled=True)

    def _reset(self) -> None:
        self._state = "reasoning" if self._starts_in_reasoning else "content"
        self._ended = False
        self._buffer = ""
        # The turn ends an open frame ends in so far, in order. They are kept out of the
        # buffer so that a delta is scanned once however many of them a stream holds.
        self._held_ends: list[str] = []

    def _consume(self, data: str, *, final: bool) -> ReasoningParserResult:
        """Split `data` at the markers, in one pass from left to right.

        Without `final`, a tail that may still grow into a marker stays in
        the buffer.
        """
        reasoning: list[str] = []
        content: list[str] = []
        position = 0
        while not self._ended:
            out = reasoning if self._state == "reasoning" else content
            hit = self._PATTERNS[self._state].search(data, position)
            if hit is None:
                tail = data[position:]
                if self._state == "frame":
                    self._buffer = self._take_open_frame(tail, content, final=final)
                    break
                if final:
                    kept = len(tail)
                else:
                    kept = len(tail) - _trailing_partial_marker(tail, *self._MARKERS[self._state])
                out.append(tail[:kept])
                self._buffer = "" if final else tail[kept:]
                break
            if self._state == "frame" and self._held_ends:
                # The frame goes on after them: they were text.
                content.append("".join(self._held_ends))
                self._held_ends.clear()
            out.append(data[position : hit.start()])
            position = hit.end()
            marker = hit.group()
            if marker == self.tool_call_start:
                # The tool parser reads the frame from the content.
                content.append(marker)
                self._state = "frame"
            elif marker == self.tool_call_end:
                content.append(marker)
                self._state = "content"
            elif marker == self.reasoning_start:
                self._state = "reasoning"
            elif marker == self.reasoning_end:
                self._state = "content"
            elif self._ignore_eos and marker in self.turn_ends:
                self._ended = True
        return ReasoningParserResult(content="".join(content), reasoning_content="".join(reasoning))

    def _take_open_frame(self, tail: str, content: list[str], *, final: bool) -> str:
        """Add the call's text in `tail`, the end of a frame without its `<ctrl4>`.

        Turn ends at the very end closed the turn. A stream holds them, and a
        tail that may still grow into one or into `<ctrl4>`, until more text
        shows that they were text or `finish()` drops them. Returns the tail
        that stays in the buffer.
        """
        end = len(tail)
        if not final:
            end -= _trailing_partial_marker(tail, self.tool_call_end, *self.turn_ends)
        kept, ends = end, []
        while marker := next((m for m in self.turn_ends if tail.endswith(m, 0, kept)), None):
            kept -= len(marker)
            ends.append(marker)
        if kept and self._held_ends:
            # Frame text follows the held turn ends: they were text.
            content.append("".join(self._held_ends))
            self._held_ends.clear()
        content.append(tail[:kept])
        if final:
            # The stream ended in them: they closed the turn.
            self._held_ends.clear()
            return ""
        self._held_ends.extend(reversed(ends))
        return tail[end:]

    def parse(self, text: str) -> ReasoningParserResult:
        self._reset()
        return self._consume(text, final=True)

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        data, self._buffer = self._buffer + delta_text, ""
        return self._consume(data, final=False)

    def finish(self) -> ReasoningParserResult:
        """Release a held tail: the stream ended before it became a marker.

        A block cut off before `<ctrl2>` stays reasoning.
        """
        data, self._buffer = self._buffer, ""
        return self._consume(data, final=True)
