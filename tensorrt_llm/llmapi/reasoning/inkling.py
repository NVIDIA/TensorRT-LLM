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
"""Inkling 2's typed-content format: its control tokens, its block grammar and its reasoning parser.

Inkling 2 writes each message of a turn as a block:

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

import json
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
INKLING_CONTENT_TOOL_ERROR = "<|content_tool_error|>"
INKLING_CONTENT_XML = "<|content_xml|>"
INKLING_END_MESSAGE = "<|end_message|>"
INKLING_INVOKE_TOOL_JSON = "<|content_invoke_tool_json|>"
INKLING_INVOKE_TOOL_TEXT = "<|content_invoke_tool_text|>"

#: The Inkling 2 special tokens the parsers treat as framing. Each is `<|`, lowercase letters and
#: underscores, then `|>`, so no token overlaps another or holds a `<` past its first character.
#: The vocabulary's other special tokens, `<|begin_of_text|>` and the `<|unused…|>` placeholders,
#: are left out on purpose: answers quote Llama 3's `<|begin_of_text|>` as text.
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
        INKLING_CONTENT_TOOL_ERROR,
        INKLING_CONTENT_XML,
        INKLING_END_MESSAGE,
        INKLING_INVOKE_TOOL_JSON,
        INKLING_INVOKE_TOOL_TEXT,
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
#: tool parser reads; image and XML blocks are not text and are dropped. The checkpoint's
#: `response_template` routes them the same way.
INKLING_BLOCK_KINDS = {
    INKLING_CONTENT_THINKING: "reasoning",
    INKLING_CONTENT_TEXT: "content",
    INKLING_CONTENT_TOOL_ERROR: "content",
    INKLING_INVOKE_TOOL_TEXT: "content",
    INKLING_INVOKE_TOOL_JSON: "tool",
    INKLING_CONTENT_IMAGE: "drop",
    INKLING_CONTENT_XML: "drop",
}

#: The content marker of a tool call.
(INKLING_TOOL_CALL_MARKER,) = (m for m, kind in INKLING_BLOCK_KINDS.items() if kind == "tool")

#: The tokens that close a reasoning, content or dropped block. A tool call ends as
#: `InklingInvocation` decides.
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


# A JSON string's escape, or a character that opens or closes a string, an object or an array.
_JSON_LEX_RE = re.compile(r'\\.|[\\"{}\[\]]', re.DOTALL)
_END_MESSAGE_RE = re.compile(re.escape(INKLING_END_MESSAGE))


class InklingInvocation:
    """Where one JSON tool invocation ends, for its payload fed in order.

    The invocation ends at the first `<|end_message|>` after which its payload is a complete JSON
    value: one inside a JSON string, or before the outer object closes, is text of the payload. A
    payload that can no longer become valid JSON ends at its first `<|end_message|>`, as the
    checkpoint's `response_template` ends every invocation, and the text after that token is
    output again. When the output ends with the invocation open, a final
    `<|content_model_end_sampling|>` ends it if the payload before it is complete JSON, and
    otherwise its first `<|end_message|>` does; without either it is unfinished.

    Only the characters that open or close strings, objects and arrays are read until an
    `<|end_message|>` could end the payload, so a payload is parsed as JSON at most once.
    """

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._length = 0
        # The end of the fed text, held back while it may grow into an `<|end_message|>`.
        self._carry = ""
        self._in_string = False
        self._pending_escape = False
        self._depth = 0
        # The payload cannot become valid JSON any more.
        self._doomed = False
        self._first_end: Optional[int] = None
        #: Offset in the fed text of the token that ends the invocation, once known.
        self.end: Optional[int] = None
        #: That token: `<|end_message|>`, or a final `<|content_model_end_sampling|>`.
        self.end_token = ""

    @property
    def text(self) -> str:
        """All the text fed so far."""
        if len(self._parts) > 1:
            self._parts = ["".join(self._parts)]
        return self._parts[0] if self._parts else ""

    @property
    def payload(self) -> str:
        """The payload, up to the token that ends it, or all of it while it is unfinished."""
        return self.text if self.end is None else self.text[: self.end]

    @property
    def rest(self) -> str:
        """The text fed after the token that ends the invocation."""
        return "" if self.end is None else self.text[self.end + len(self.end_token) :]

    def feed(self, text: str) -> None:
        """Read more of the payload; sets `end` once a token ends the invocation."""
        if self.end is not None:
            self._parts.append(text)
            self._length += len(text)
            return
        window = self._carry + text
        base = self._length - len(self._carry)
        self._parts.append(text)
        self._length += len(text)
        pos = 0
        for match in _END_MESSAGE_RE.finditer(window):
            self._lex(window[pos : match.start()])
            if self._at_end_message(base + match.start()):
                self._carry = ""
                return
            # An `<|end_message|>` that does not end the payload: only a pending escape reads it.
            self._pending_escape = False
            pos = match.end()
        rest = window[pos:]
        held = 0
        for length in range(min(len(rest), len(INKLING_END_MESSAGE) - 1), 0, -1):
            if INKLING_END_MESSAGE.startswith(rest[-length:]):
                held = length
                break
        self._lex(rest[: len(rest) - held])
        self._carry = rest[len(rest) - held :]

    def finish(self) -> None:
        """The output ended with the invocation open: end it if a token can, as described above."""
        if self.end is not None:
            return
        text = self.text
        if text.endswith(INKLING_CONTENT_MODEL_END_SAMPLING):
            body = text[: -len(INKLING_CONTENT_MODEL_END_SAMPLING)]
            if self._is_json(body):
                self.end, self.end_token = len(body), INKLING_CONTENT_MODEL_END_SAMPLING
                return
        if self._first_end is not None:
            self.end, self.end_token = self._first_end, INKLING_END_MESSAGE

    def _at_end_message(self, offset: int) -> bool:
        """Whether the `<|end_message|>` at `offset` ends the invocation, or an earlier one does."""
        if self._first_end is None:
            self._first_end = offset
        if not self._doomed and not self._in_string and self._depth == 0:
            if self._is_json(self.text[:offset]):
                self.end, self.end_token = offset, INKLING_END_MESSAGE
                return True
            self._doomed = True
        if self._doomed:
            self.end, self.end_token = self._first_end, INKLING_END_MESSAGE
            return True
        return False

    def _lex(self, segment: str) -> None:
        if self._doomed or not segment:
            return
        start = 0
        if self._pending_escape:
            self._pending_escape = False
            start = 1
        for match in _JSON_LEX_RE.finditer(segment, start):
            char = match.group()
            if self._in_string:
                if char == '"':
                    self._in_string = False
                elif char == "\\":
                    # The escaped character comes with the next text.
                    self._pending_escape = True
            elif char == '"':
                self._in_string = True
            elif char in "{[":
                self._depth += 1
            elif char in "}]" and self._depth > 0:
                self._depth -= 1
            else:
                # A backslash outside a string, or a closing bracket with none open.
                self._doomed = True
                return

    @staticmethod
    def _is_json(text: str) -> bool:
        try:
            json.loads(text)
        except (ValueError, RecursionError):
            return False
        return True


@register_reasoning_parser("inkling")
class InklingReasoningParser(BaseReasoningParser):
    """Reasoning parser for Inkling 2's typed-content blocks.

    Each block goes where its content marker sends it (`INKLING_BLOCK_KINDS`). Thinking blocks are
    reasoning. Text, tool-error and text tool-invocation blocks are content. A JSON tool
    invocation goes to content whole, with its header, marker and end token, because trtllm-serve
    runs the tool parser on this parser's content and the tool parser matches on that framing; it
    ends where `InklingInvocation` says, so an `<|end_message|>` inside a JSON string of its
    arguments stays in its payload. Image and XML blocks are dropped. Message headers and text
    between blocks are framing and are dropped too. Text before the first control token is content,
    so output without Inkling's markers passes through unchanged.

    A reasoning, content or dropped block closes only at an end token, `<|end_message|>` or
    `<|content_model_end_sampling|>`. With `skip_special_tokens` off, a control token's text that the
    model writes inside a block decodes exactly like the token: `<|endoftext|>` in an answer about
    tokenizers is an example. Inside an open block such a token is therefore not structure, and a
    space stands for it, so that the text on either side cannot join into another token. For the
    same reason, a block's text starts with a space when its channel's text so far ends in the start
    of a control token. Content never carries control-token text, except a tool invocation's.

    Limits of the format: `ThinkingBudgetLogitsProcessor` cannot budget the thought, so a thinking
    budget is rejected on every route; Anthropic clients send thinking "adaptive" or set the effort
    through `output_config`, and "disabled" changes nothing, since the chat template reads only the
    reasoning effort. Structured output (a `response_format` other than a structural tag, a
    Responses `text.format` or an Anthropic `output_config.format`) opens with a thinking block,
    also at reasoning effort none.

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
        self._header_parts: list[str] = []
        # Text held back while a later delta may still turn it into a control token.
        self._buffer = ""
        # The open JSON tool invocation and the framing it is replayed with.
        self._invocation: Optional[InklingInvocation] = None
        self._invocation_head = ""
        # The last characters of each channel's text, tool framing aside, and whether a block
        # opened since: its first text is kept apart from the start of a control token there.
        self._tails = {"content": "", "reasoning": ""}
        self._opened = False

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
        text, self._buffer = self._buffer + delta_text, ""
        self._consume(text, content, reasoning, final=False)
        return ReasoningParserResult(content="".join(content), reasoning_content="".join(reasoning))

    def finish(self) -> ReasoningParserResult:
        """Route what the stream left; the next stream starts afresh."""
        content: list[str] = []
        reasoning: list[str] = []
        text, self._buffer = self._buffer, ""
        self._consume(text, content, reasoning, final=True)
        while (invocation := self._invocation) is not None:
            invocation.finish()
            rest = self._close_invocation(invocation, content)
            if rest is None:
                break
            self._consume(rest, content, reasoning, final=True)
        self._reset()
        return ReasoningParserResult(content="".join(content), reasoning_content="".join(reasoning))

    def _consume(self, text: str, content: list[str], reasoning: list[str], *, final: bool) -> None:
        """Route `text`, holding back its end unless `final` while a later delta may change it."""
        pos = 0
        while True:
            invocation = self._invocation
            if invocation is not None:
                invocation.feed(text[pos:])
                if invocation.end is None:
                    return
                text, pos = self._close_invocation(invocation, content) or "", 0
                continue
            match = INKLING_CONTROL_RE.search(text, pos)
            if match is None:
                break
            start, end = match.span()
            token = match.group()
            if self._kind in self._TEXT_KINDS and token not in INKLING_END_TOKENS:
                self._route(text[pos:start] + " ", content, reasoning)
            else:
                self._route(text[pos:start], content, reasoning)
                self._apply(token)
            pos = end
        held_from = len(text) - (0 if final else inkling_partial_control_length(text[pos:]))
        self._route(text[pos:held_from], content, reasoning)
        self._buffer = text[held_from:]

    def _close_invocation(self, invocation: InklingInvocation, content: list[str]) -> Optional[str]:
        """Replay a JSON tool invocation for the tool parser; returns the text after its end.

        An unfinished invocation is replayed without an end token, and nothing follows it.
        """
        self._invocation = None
        content.append(self._invocation_head + invocation.payload + invocation.end_token)
        self._invocation_head = ""
        self._kind = "between"
        return None if invocation.end is None else invocation.rest

    def _route(self, segment: str, content: list[str], reasoning: list[str]) -> None:
        """Send text where the current block's kind sends it."""
        if not segment:
            return
        if self._kind == "header":
            self._header_parts.append(segment)
            return
        if self._kind in (None, "content"):
            channel, out = "content", content
        elif self._kind == "reasoning":
            channel, out = "reasoning", reasoning
        else:
            return
        tail = self._tails[channel]
        if self._opened:
            self._opened = False
            if inkling_partial_control_length(tail):
                segment = " " + segment
        out.append(segment)
        self._tails[channel] = (tail + segment)[-_LONGEST_PREFIX:]

    def _apply(self, token: str) -> None:
        """Apply a control token that is structure."""
        self._opened = False
        kind = INKLING_BLOCK_KINDS.get(token)
        if kind is None:
            # An end token closes the open block, `<|message_model|>` starts a header, and any
            # other token is framing between blocks.
            if token == INKLING_MESSAGE_MODEL:
                self._kind, self._header_parts = "header", [token]
            else:
                self._kind, self._header_parts = "between", []
            return
        if kind == "tool":
            self._invocation = InklingInvocation()
            self._invocation_head = "".join(self._header_parts) + token
        self._kind, self._header_parts = kind, []
        self._opened = kind in ("content", "reasoning")
