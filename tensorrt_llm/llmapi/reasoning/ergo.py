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
    included, for the `ergo` tool parser. The turn ends at `<ctrl100>` or
    `<eos>`: the marker and anything after it are dropped.

    `needs_raw_special_tokens` makes the serving layer decode with
    `skip_special_tokens=False`: the markers are special tokens and decode
    to nothing otherwise.
    """

    needs_raw_special_tokens = True
    resolves_thinking_from_prompt = True
    reasoning_start = "<ctrl1>"
    reasoning_end = "<ctrl2>"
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

    _MARKERS = (reasoning_start, reasoning_end) + turn_ends

    def __init__(self, *, chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        super().__init__(chat_template_kwargs=chat_template_kwargs)
        # The template opens the reasoning block unless `enable_thinking` is
        # false. The serving layer sets the key from the rendered prompt.
        kwargs = chat_template_kwargs or {}
        self._starts_in_reasoning = kwargs.get("enable_thinking") is not False
        self._reset()

    def _reset(self) -> None:
        self._in_reasoning = self._starts_in_reasoning
        self._ended = False
        self._buffer = ""

    def _consume(self, data: str, *, final: bool) -> ReasoningParserResult:
        """Split `data` at the markers.

        Without `final`, a tail that may still grow into a marker stays in
        the buffer.
        """
        reasoning: list[str] = []
        content: list[str] = []
        while data and not self._ended:
            found = [(data.find(marker), marker) for marker in self._MARKERS]
            found = [hit for hit in found if hit[0] != -1]
            if found:
                position, marker = min(found)
                text, data = data[:position], data[position + len(marker) :]
            else:
                held = 0 if final else _partial_marker_length(data, self._MARKERS)
                text, self._buffer = data[: len(data) - held], data[len(data) - held :]
                marker, data = None, ""
            (reasoning if self._in_reasoning else content).append(text)
            if marker in self.turn_ends:
                self._ended = True
            elif marker is not None:
                self._in_reasoning = marker == self.reasoning_start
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


def _partial_marker_length(text: str, markers: tuple[str, ...]) -> int:
    """Length of the longest suffix of `text` that starts a marker without completing it."""
    longest = max(len(marker) for marker in markers) - 1
    for length in range(min(len(text), longest), 0, -1):
        tail = text[-length:]
        if any(len(marker) > length and marker.startswith(tail) for marker in markers):
            return length
    return 0
