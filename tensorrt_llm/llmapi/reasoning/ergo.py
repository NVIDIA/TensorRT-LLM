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

from typing import Any, Optional

from tensorrt_llm.llmapi.reasoning_parser import (
    BaseReasoningParser,
    ReasoningParserResult,
    _trailing_partial_marker,
    register_reasoning_parser,
)


@register_reasoning_parser("ergo")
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
    follows is dropped.

    The engine ends the turn: it compares each new token id with the end
    ids. This parser only hides the text of `<ctrl100>` and `<eos>`, which
    the decoded output keeps, and parses what follows as usual. Text follows
    only when the request sets `ignore_eos`.

    `needs_raw_special_tokens` makes the serving layer decode with
    `skip_special_tokens=False`: the markers are special tokens and decode
    to nothing otherwise.

    Limits. The parser gets text, not token ids, so it cannot tell a control
    token from the same characters written as ordinary text. `<ctrl100>` or
    `<eos>` written as text is removed. A `<ctrl2>` written as text in the
    reasoning ends the block there, and a `<ctrl3>` written as text in the
    reasoning starts the content.
    """

    needs_raw_special_tokens = True
    resolves_thinking_from_prompt = True
    reasoning_start = "<ctrl1>"
    reasoning_end = "<ctrl2>"
    #: Opens a tool-call frame.
    tool_call_start = "<ctrl3>"
    #: Either one closes the turn (`generation_config.json`: eos ids 248 and 1).
    turn_ends = ("<ctrl100>", "<eos>")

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

    _CONTENT_MARKERS = (reasoning_start, reasoning_end) + turn_ends
    #: A frame opened inside the block ends it. In content the frame is text.
    _REASONING_MARKERS = _CONTENT_MARKERS + (tool_call_start,)

    def __init__(self, *, chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        super().__init__(chat_template_kwargs=chat_template_kwargs)
        # The template opens the reasoning block unless `enable_thinking` is
        # false. The serving layer sets the key from the rendered prompt.
        kwargs = chat_template_kwargs or {}
        self._starts_in_reasoning = kwargs.get("enable_thinking") is not False
        self._reset()

    def _reset(self) -> None:
        self._in_reasoning = self._starts_in_reasoning
        self._buffer = ""

    def _consume(self, data: str, *, final: bool) -> ReasoningParserResult:
        """Split `data` at the markers.

        Without `final`, a tail that may still grow into a marker stays in
        the buffer.
        """
        reasoning: list[str] = []
        content: list[str] = []
        while data:
            markers = self._REASONING_MARKERS if self._in_reasoning else self._CONTENT_MARKERS
            found = [(data.find(marker), marker) for marker in markers]
            found = [hit for hit in found if hit[0] != -1]
            out = reasoning if self._in_reasoning else content
            if not found:
                held = 0 if final else _trailing_partial_marker(data, *markers)
                out.append(data[: len(data) - held])
                self._buffer = data[len(data) - held :]
                break
            position, marker = min(found)
            out.append(data[:position])
            if marker == self.tool_call_start:
                # The tool parser reads the frame from the content.
                self._in_reasoning = False
                data = data[position:]
                continue
            data = data[position + len(marker) :]
            if marker == self.reasoning_start:
                self._in_reasoning = True
            elif marker == self.reasoning_end:
                self._in_reasoning = False
            # A turn end is hidden and changes nothing else.
        return ReasoningParserResult(content="".join(content), reasoning_content="".join(reasoning))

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
