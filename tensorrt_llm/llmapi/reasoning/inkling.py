# Adapted from https://github.com/sgl-project/sglang/blob/8b9f72417fa85a04de6193b0a52f4cec63370d77/python/sglang/srt/parser/inkling_tokenizer.py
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
"""Inkling's typed-content format: its control tokens, its block grammar and its reasoning parser.

Inkling writes each message of a turn as a block:

    <|message_model|><|content_thinking|>reasoning<|end_message|>
    <|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{}}<|end_message|>
    <|message_model|><|content_text|>visible answer<|end_message|>
    <|content_model_end_sampling|>

A block opens with a message header, `<|message_model|>` and the sender's name (the tool's name
for a tool call, otherwise empty), then a content marker that gives the block its kind, and it
closes at an end token. The checkpoint's `response_template` reads its output with the same
grammar.

The reasoning parser below and the tool parser (`tensorrt_llm/serve/tool_parser/
inkling_tool_parser.py`) both read the token alphabet and the grammar from this module: a token
one of them did not know would leak framing into the visible answer.
"""

import re
from typing import Any, Optional

from tensorrt_llm.llmapi.reasoning_parser import (
    BaseReasoningParser,
    ReasoningParserResult,
    register_reasoning_parser,
)

INKLING_ENDOFTEXT = "<|endoftext|>"
INKLING_MESSAGE_USER = "<|message_user|>"
INKLING_MESSAGE_MODEL = "<|message_model|>"
INKLING_MESSAGE_SYSTEM = "<|message_system|>"
INKLING_MESSAGE_TOOL = "<|message_tool|>"
INKLING_CONTENT_TEXT = "<|content_text|>"
INKLING_CONTENT_IMAGE = "<|content_image|>"
INKLING_CONTENT_MODEL_END_SAMPLING = "<|content_model_end_sampling|>"
INKLING_CONTENT_THINKING = "<|content_thinking|>"
INKLING_CONTENT_AUDIO_INPUT = "<|content_audio_input|>"
INKLING_CONTENT_TOOL_ERROR = "<|content_tool_error|>"
INKLING_CONTENT_XML = "<|content_xml|>"
INKLING_END_MESSAGE = "<|end_message|>"
INKLING_AUDIO_END = "<|audio_end|>"
INKLING_INVOKE_TOOL_JSON = "<|content_invoke_tool_json|>"
INKLING_INVOKE_TOOL_TEXT = "<|content_invoke_tool_text|>"
INKLING_INVOKE_TOOL = "<|content_invoke_tool|>"
INKLING_MODEL_TRIGGER_GENERATION = "<|model_trigger_generation|>"

#: Every control token the model can write, as SGLang's `INKLING_CONTROL_TOKENS` lists them. The
#: list spans both Inkling generations: the audio tokens, `<|content_invoke_tool|>` and
#: `<|model_trigger_generation|>` are not in the Inkling 2 vocabulary, and a token that never
#: appears never matches. Each is `<|`, lowercase letters and underscores, then `|>`, so no token
#: overlaps another or holds a `<` past its first character.
INKLING_CONTROL_TOKENS = frozenset(
    {
        INKLING_ENDOFTEXT,
        INKLING_MESSAGE_USER,
        INKLING_MESSAGE_MODEL,
        INKLING_MESSAGE_SYSTEM,
        INKLING_MESSAGE_TOOL,
        INKLING_CONTENT_TEXT,
        INKLING_CONTENT_IMAGE,
        INKLING_CONTENT_MODEL_END_SAMPLING,
        INKLING_CONTENT_THINKING,
        INKLING_CONTENT_AUDIO_INPUT,
        INKLING_CONTENT_TOOL_ERROR,
        INKLING_CONTENT_XML,
        INKLING_END_MESSAGE,
        INKLING_AUDIO_END,
        INKLING_INVOKE_TOOL_JSON,
        INKLING_INVOKE_TOOL_TEXT,
        INKLING_INVOKE_TOOL,
        INKLING_MODEL_TRIGGER_GENERATION,
    }
)

#: Any control token, in one pass over the text.
INKLING_CONTROL_RE = re.compile(
    "|".join(
        re.escape(token) for token in sorted(INKLING_CONTROL_TOKENS, key=lambda t: (-len(t), t))
    )
)

#: The kind of block each content marker opens. A thinking block is reasoning; a text block, a tool
#: error and a text tool invocation are content; a JSON tool invocation is a tool call, which the
#: tool parser reads; image, audio and XML blocks are not text and are dropped. The checkpoint's
#: `response_template` routes them the same way.
INKLING_BLOCK_KINDS = {
    INKLING_CONTENT_THINKING: "reasoning",
    INKLING_CONTENT_TEXT: "content",
    INKLING_CONTENT_TOOL_ERROR: "content",
    INKLING_INVOKE_TOOL_TEXT: "content",
    INKLING_INVOKE_TOOL: "content",
    INKLING_INVOKE_TOOL_JSON: "tool",
    INKLING_CONTENT_IMAGE: "drop",
    INKLING_CONTENT_AUDIO_INPUT: "drop",
    INKLING_CONTENT_XML: "drop",
}

#: The content marker of a tool call.
(INKLING_TOOL_CALL_MARKER,) = (m for m, kind in INKLING_BLOCK_KINDS.items() if kind == "tool")

#: The tokens that close a reasoning, content or dropped block. A tool call closes only at
#: `<|end_message|>`, the end of its payload.
INKLING_END_TOKENS = frozenset({INKLING_END_MESSAGE, INKLING_CONTENT_MODEL_END_SAMPLING})

#: A message header: `<|message_model|>` and the sender's name, up to the next control token or the
#: end of the text. A name holds no `<`.
INKLING_MESSAGE_HEADER_RE = re.compile(
    re.escape(INKLING_MESSAGE_MODEL) + r"[^<]*?(?=" + INKLING_CONTROL_RE.pattern + r"|\Z)"
)

_CONTROL_TOKEN_PREFIXES = frozenset(
    token[:length] for token in INKLING_CONTROL_TOKENS for length in range(1, len(token))
)
_LONGEST_PREFIX = max(len(token) for token in INKLING_CONTROL_TOKENS) - 1


def inkling_partial_control_length(text: str) -> int:
    """Length of the longest suffix of `text` that is a proper prefix of a control token.

    A streaming parser holds that many characters back: they may still grow into a control token
    split across deltas. A control token holds its only `<` at its start, so the suffix can only
    start at the last `<`.
    """
    start = text.rfind("<", max(0, len(text) - _LONGEST_PREFIX))
    if start >= 0 and text[start:] in _CONTROL_TOKEN_PREFIXES:
        return len(text) - start
    return 0


# The text one parsing step takes at most. Dropping a control token from an open block copies the
# step's text, so bounded steps keep the work linear in the output however many tokens it drops.
_STEP_CHARS = 4096


@register_reasoning_parser("inkling")
class InklingReasoningParser(BaseReasoningParser):
    """Reasoning parser for Inkling's typed-content blocks.

    Each block goes where its content marker sends it (`INKLING_BLOCK_KINDS`). Thinking blocks are
    reasoning. Text, tool-error and text tool-invocation blocks are content. A JSON tool
    invocation goes to content whole, with its header, marker and end token, because trtllm-serve
    runs the tool parser on this parser's content and the tool parser matches on that framing.
    Image, audio and XML blocks are dropped. Message headers and text between blocks are framing
    and are dropped too. Text before the first control token is content, so output without
    Inkling's markers passes through unchanged.

    A block closes only at an end token. `<|end_message|>` closes any block, and
    `<|content_model_end_sampling|>` closes any block but a tool invocation. With
    `skip_special_tokens` off, a control token's text that the model writes inside a block decodes
    exactly like the token: `<|endoftext|>` in an answer about tokenizers is an example. Inside an
    open reasoning, content or dropped block, a control token other than an end token is therefore
    not structure. It is dropped and the block stays open. A token that dropping it splices
    together from the text on either side is dropped as well; dropping that one splices nothing
    further. A tool invocation keeps such text as part of its payload, up to its first
    `<|end_message|>`, which ends it even inside a JSON string.

    `needs_raw_special_tokens` makes the OpenAI server disable `skip_special_tokens` for requests
    using this parser. Otherwise the markers are stripped from the decoded text before this parser
    runs, and reasoning cannot be separated from the answer.
    """

    needs_raw_special_tokens = True

    # Structured output with reasoning enabled builds a structural tag from these two markers:
    # the model thinks freely, then the answer is constrained (openai_protocol.py, the "force
    # thinking and then trigger user constraint" branch). The chat template has no generation
    # prompt, so the model writes every block's header itself. The thought is a thinking block and
    # the answer a new text block. The closing marker carries the end of the thought and the
    # answer's header, which leaves the grammar applying to the answer's text.
    reasoning_start = INKLING_MESSAGE_MODEL + INKLING_CONTENT_THINKING
    reasoning_end = INKLING_END_MESSAGE + INKLING_MESSAGE_MODEL + INKLING_CONTENT_TEXT

    # `ThinkingBudgetLogitsProcessor` budgets one span, from `reasoning_start` to
    # `reasoning_end`. A tool call can follow the thought without the answer header, so the call's
    # tokens would count and the forced header would land inside its arguments. A thinking budget
    # is rejected instead.
    supports_thinking_budget = False

    # The kinds of an open block whose control-token text is not structure.
    _TEXT_KINDS = frozenset({"reasoning", "content", "drop"})

    def __init__(self, *, chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        super().__init__(chat_template_kwargs=chat_template_kwargs)
        self._reset()

    def _reset(self) -> None:
        # The open block's kind, `header` after `<|message_model|>`, `between` after a block or
        # other framing, None before the first control token.
        self._kind: Optional[str] = None
        # A header is held until its block's kind is known: only a tool invocation keeps it.
        self._header = ""
        # Text held back while a later delta may still turn it into a control token.
        self._buffer = ""
        # Where in `_buffer` a control token was dropped from the open block, when the text before
        # that point may still join the text after it into a spliced token.
        self._seam: Optional[int] = None

    def parse(self, text: str) -> ReasoningParserResult:
        self._reset()
        streamed = self.parse_delta(text)
        tail = self.finish()
        return ReasoningParserResult(
            content=streamed.content + tail.content,
            reasoning_content=streamed.reasoning_content + tail.reasoning_content,
        )

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        content: list[str] = []
        reasoning: list[str] = []
        for begin in range(0, len(delta_text), _STEP_CHARS):
            text, self._buffer = self._buffer + delta_text[begin : begin + _STEP_CHARS], ""
            self._consume(text, content, reasoning, final=False)
        return ReasoningParserResult(content="".join(content), reasoning_content="".join(reasoning))

    def finish(self) -> ReasoningParserResult:
        """Route the text held back at the end of the stream; the next stream starts afresh."""
        content: list[str] = []
        reasoning: list[str] = []
        text, self._buffer = self._buffer, ""
        self._consume(text, content, reasoning, final=True)
        self._reset()
        return ReasoningParserResult(content="".join(content), reasoning_content="".join(reasoning))

    def _consume(self, text: str, content: list[str], reasoning: list[str], *, final: bool) -> None:
        """Route `text`, holding back its end unless `final` while a later delta may change it."""
        seam = self._seam
        # Routed text ends at `pos`. No token starts before `settled`: it follows the last
        # control token that was structure or that dropping another one spliced together.
        pos = search = settled = 0
        while (match := INKLING_CONTROL_RE.search(text, search)) is not None:
            start, end = match.span()
            if seam is not None and start < seam < end:
                # Completed across a dropped token that a previous delta ended at: drop it too.
                text = text[:start] + text[end:]
                search = settled = start
                seam = None
                continue
            token = match.group()
            if self._kind in self._TEXT_KINDS and token not in INKLING_END_TOKENS:
                # Not structure inside an open block: drop it. A token spliced together across the
                # gap starts at the last `<` before it.
                text = text[:start] + text[end:]
                search = seam = start
                left = text.rfind("<", max(settled, start - _LONGEST_PREFIX), start)
                spliced = INKLING_CONTROL_RE.match(text, left) if left >= 0 else None
                if spliced is not None and spliced.end() > start:
                    text = text[:left] + text[spliced.end() :]
                    search = settled = left
                    seam = None
                continue
            self._route(text[pos:start], content, reasoning)
            self._apply(token, content)
            pos = search = settled = end
            seam = None
        # A later delta can only complete a token that starts after `settled`; a token spliced
        # across the last dropped one starts at most `_LONGEST_PREFIX` characters before it.
        floor = settled if seam is None else max(settled, seam - _LONGEST_PREFIX)
        held = (
            0 if final else self._held_length(text[floor:], None if seam is None else seam - floor)
        )
        held_from = len(text) - held
        self._route(text[pos:held_from], content, reasoning)
        self._buffer = text[held_from:]
        self._seam = seam - held_from if seam is not None and seam > held_from else None

    def _held_length(self, text: str, seam: Optional[int]) -> int:
        """How much of the end of the unrouted `text` a later delta may still change."""
        held = inkling_partial_control_length(text)
        if self._kind in self._TEXT_KINDS and (seam is None or seam <= len(text) - held):
            # The partial token may complete into one this block drops, which would join the text
            # before it to the text after it: a partial token right before it is held as well.
            held += inkling_partial_control_length(text[: len(text) - held])
        return held

    def _route(self, segment: str, content: list[str], reasoning: list[str]) -> None:
        """Send text where the current block's kind sends it."""
        if not segment:
            return
        if self._kind in (None, "content", "tool"):
            content.append(segment)
        elif self._kind == "reasoning":
            reasoning.append(segment)
        elif self._kind == "header":
            self._header += segment

    def _apply(self, token: str, content: list[str]) -> None:
        """Apply a control token that is structure."""
        if self._kind == "tool":
            # The tool parser reads the invocation whole, up to and including its end token.
            content.append(token)
            if token == INKLING_END_MESSAGE:
                self._kind, self._header = "between", ""
            return
        kind = INKLING_BLOCK_KINDS.get(token)
        if kind is None:
            # An end token closes the open block, `<|message_model|>` starts a header, and any
            # other token is framing between blocks.
            if token == INKLING_MESSAGE_MODEL:
                self._kind, self._header = "header", token
            else:
                self._kind, self._header = "between", ""
            return
        if kind == "tool":
            content.append(self._header + token)
        self._kind, self._header = kind, ""
