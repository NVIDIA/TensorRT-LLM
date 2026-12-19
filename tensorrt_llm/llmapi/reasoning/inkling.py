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

The reasoning parser below and the tool parser (`tensorrt_llm/serve/parsers/tool/
inkling_tool_parser.py`) both read the token alphabet and the grammar from this module: a token
one of them did not know would leak framing into the visible answer.
"""

import json
import re
from typing import Any, Optional

from tensorrt_llm import logger

from .base import BaseReasoningParser, ReasoningParserResult
from .registry import register_reasoning_parser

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


# The text one parsing step takes at most: the text after a call that ends in the middle of a step
# is copied once per call, so bounded steps keep that copying linear in the output.
_STEP_CHARS = 4096
# How much of a model-written payload a log line quotes.
_LOGGED_CHARS = 200

# Inside a JSON string: an escape, or the quote that closes the string.
_JSON_STRING_LEX_RE = re.compile(r'\\.|["\\]', re.DOTALL)
# Outside one: a character that opens a string, opens or closes an object or an array, or cannot
# appear there: a backslash, or the `<` that starts every control token.
_JSON_LEX_RE = re.compile(r'[\\"{}\[\]<]')
_END_MESSAGE_RE = re.compile(re.escape(INKLING_END_MESSAGE))


class InklingInvocation:
    """Where one JSON tool invocation ends, for its payload fed in order.

    The invocation ends at the first `<|end_message|>` after which its payload is a complete JSON
    value; the payload is then `complete`. An `<|end_message|>` inside a JSON string is text of the
    payload. One outside a string where the payload is not complete JSON, such as after an object
    that misses its closing brace, shows that the payload can never become valid JSON, as does any
    `<` outside a string: it starts every control token and has no place in JSON there. So do a
    backslash there and a closing bracket with none open. Such a payload ends at its first
    `<|end_message|>`, as the checkpoint's `response_template` ends every invocation, and the text
    after that token is output again. It ends there as soon as it is shown malformed, unless what
    shows it is a `<` after every bracket has closed: that `<` may start a final
    `<|content_model_end_sampling|>` after a complete payload, so the payload then waits for the
    next `<|end_message|>` or the end of the output. A payload that quotes `<|end_message|>` in a
    string is thus known to be malformed by the first control token after that string, and the
    text parsed again stays within about twice the output.

    When the output ends with the invocation open, its payload is complete if it is JSON, before a
    final `<|content_model_end_sampling|>` or without one. Otherwise every `<|end_message|>` it
    holds was inside a string. When generation ended with `<|content_model_end_sampling|>`, or the
    payload was already shown malformed, the payload then ends at its first `<|end_message|>` with
    `fallback`, and the rest is output again. In output cut off without that token, a payload that
    is still valid JSON so far stays unfinished and nothing after its marker is output: argument
    text that quotes framing cannot become the answer.

    The text cannot settle three cases, and the parsers get no token ids that would: a payload that
    quotes framing and then turns out malformed (a missing brace, an invalid escape in an unescaped
    Windows path, a raw newline) ends at the quoted `<|end_message|>`; a quoted
    `<|content_model_end_sampling|>` that ends generation reads as the end of the output; and
    answer text after a call the model ended inside a string can complete that call.

    Inside a string only escapes and the closing quote are read, and outside one only the
    characters that open or close strings, objects and arrays or that doom the payload, until an
    `<|end_message|>` could end the payload. A payload is so parsed as JSON at most twice: at that
    `<|end_message|>`, and when the output ends with it open.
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
        #: Offset in the fed text of the text that ends the invocation, once known.
        self.end: Optional[int] = None
        #: That text: `<|end_message|>`, a final `<|content_model_end_sampling|>`, or nothing when
        #: the output ends right after a complete payload.
        self.end_marker = ""
        #: The payload up to `end` is complete JSON.
        self.complete = False

    @property
    def text(self) -> str:
        """All the text fed so far."""
        if len(self._parts) > 1:
            self._parts = ["".join(self._parts)]
        return self._parts[0] if self._parts else ""

    @property
    def payload(self) -> str:
        """The payload, up to the text that ends it, or all of it while it is unfinished."""
        return self.text if self.end is None else self.text[: self.end]

    @property
    def rest(self) -> str:
        """The text fed after the text that ends the invocation."""
        return "" if self.end is None else self.text[self.end + len(self.end_marker) :]

    def feed(self, text: str) -> None:
        """Read more of the payload, and set `end` once an `<|end_message|>` ends the invocation.

        That is the first one after which the payload is complete JSON, or the payload's first one
        as soon as the payload is shown malformed, which text after that token can show.
        """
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
            if self.end is not None or self._at_end_message(base + match.start()):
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
        self._carry = "" if self.end is not None else rest[len(rest) - held :]

    def finish(self, fallback: bool = True) -> None:
        """The output ended with the invocation open: end it as described above."""
        if self.end is not None:
            return
        text = self.text
        if text.endswith(INKLING_CONTENT_MODEL_END_SAMPLING):
            body = text[: -len(INKLING_CONTENT_MODEL_END_SAMPLING)]
            if self._is_json(body):
                self._end(len(body), INKLING_CONTENT_MODEL_END_SAMPLING, complete=True)
            elif fallback and self._first_end is not None:
                self._end(self._first_end, INKLING_END_MESSAGE, complete=False)
        elif self._is_json(text):
            self._end(len(text), "", complete=True)
        elif fallback and self._doomed and self._first_end is not None:
            self._end(self._first_end, INKLING_END_MESSAGE, complete=False)

    def _at_end_message(self, offset: int) -> bool:
        """Whether the `<|end_message|>` at `offset` ends the invocation, or an earlier one does."""
        if self._first_end is None:
            self._first_end = offset
        if not self._doomed and not self._in_string:
            if self._depth == 0 and self._is_json(self.text[:offset]):
                self._end(offset, INKLING_END_MESSAGE, complete=True)
                return True
            self._doomed = True
        if self._doomed:
            self._end(self._first_end, INKLING_END_MESSAGE, complete=False)
            return True
        return False

    def _end(self, offset: int, marker: str, *, complete: bool) -> None:
        self.end, self.end_marker, self.complete = offset, marker, complete

    def _lex(self, segment: str) -> None:
        if self._doomed or not segment:
            return
        pos = 0
        if self._pending_escape:
            self._pending_escape = False
            pos = 1
        while True:
            match = (_JSON_STRING_LEX_RE if self._in_string else _JSON_LEX_RE).search(segment, pos)
            if match is None:
                return
            pos = match.end()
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
                # A backslash or a `<` outside a string, or a closing bracket with none open.
                self._doomed = True
                if self._first_end is not None and (char != "<" or self._depth > 0):
                    # Nothing can complete the payload now, a final end of sampling included.
                    self._end(self._first_end, INKLING_END_MESSAGE, complete=False)
                return

    @staticmethod
    def _is_json(text: str) -> bool:
        try:
            json.loads(text)
        except (ValueError, RecursionError):
            return False
        return True


@register_reasoning_parser("inkling", model_types=("inkling2",))
class InklingReasoningParser(BaseReasoningParser):
    """Reasoning parser for Inkling 2's typed-content blocks.

    Each block goes where its content marker sends it (`INKLING_BLOCK_KINDS`). Thinking blocks are
    reasoning. Text, tool-error and text tool-invocation blocks are content. A JSON tool
    invocation goes to content whole, with its header, marker and end token, because trtllm-serve
    runs the tool parser on this parser's content and the tool parser matches on that framing. It
    ends where `InklingInvocation` says, so an `<|end_message|>` inside a JSON string of its
    arguments stays in its payload. A call whose payload ends without being complete JSON, or that
    the output leaves unfinished, is dropped here and logged, so the tool parser never sees it.
    Image and XML blocks are dropped. Message headers and text between blocks are framing and are
    dropped too. Text before the first control token is content, so output without Inkling's
    markers passes through unchanged.

    A reasoning, content or dropped block closes only at an end token, `<|end_message|>` or
    `<|content_model_end_sampling|>`. With `skip_special_tokens` off, a control token's text that the
    model writes inside a block decodes exactly like the token: `<|endoftext|>` in an answer about
    tokenizers is an example. Inside an open block such a token is therefore not structure, and a
    space stands for it, so that the text on either side cannot join into another token. For the
    same reason, a block's text starts with a space when its channel's text so far ends in the start
    of a control token. Content never carries control-token text, except a complete tool
    invocation's: without a tool parser, as for a Chat Completions request without tools, the
    client gets that invocation, framing included.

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
        self._feed(delta_text, content, reasoning)
        return ReasoningParserResult(content="".join(content), reasoning_content="".join(reasoning))

    def finish(self) -> ReasoningParserResult:
        """Route what the stream left; the next stream starts afresh.

        An invocation the output leaves open ends as `InklingInvocation.finish` decides. Only one
        such payload per response falls back to its first `<|end_message|>`, so the text after it
        is parsed again only once.
        """
        content: list[str] = []
        reasoning: list[str] = []
        fallback = True
        while True:
            text, self._buffer = self._buffer, ""
            self._consume(text, content, reasoning, final=True)
            invocation = self._invocation
            if invocation is None:
                break
            invocation.finish(fallback)
            rest = self._close_invocation(invocation, content)
            if rest is None:
                break
            fallback = fallback and invocation.complete
            self._feed(rest, content, reasoning)
        self._reset()
        return ReasoningParserResult(content="".join(content), reasoning_content="".join(reasoning))

    def _feed(self, text: str, content: list[str], reasoning: list[str]) -> None:
        """Route `text` in bounded steps, holding back its end while a later delta may change it.

        Longer text that a tool invocation leaves to parse again is routed in steps as well, before
        what follows it.
        """
        pending = [(text, 0)]
        while pending:
            source, begin = pending.pop()
            if begin >= len(source):
                continue
            pending.append((source, begin + _STEP_CHARS))
            step, self._buffer = self._buffer + source[begin : begin + _STEP_CHARS], ""
            rest = self._consume(step, content, reasoning, final=False)
            if rest is not None:
                pending.append((rest, 0))

    def _consume(
        self, text: str, content: list[str], reasoning: list[str], *, final: bool
    ) -> Optional[str]:
        """Route `text`, holding back its end unless `final` while a later delta may change it.

        Returns, unrouted, the text after a tool invocation that ended in `text` when it is longer
        than a step and `final` is not set; the caller routes it in steps.
        """
        pos = 0
        while True:
            invocation = self._invocation
            if invocation is not None:
                invocation.feed(text[pos:])
                if invocation.end is None:
                    return None
                rest = self._close_invocation(invocation, content) or ""
                if len(rest) > _STEP_CHARS and not final:
                    return rest
                text, pos = rest, 0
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
        return None

    def _close_invocation(self, invocation: InklingInvocation, content: list[str]) -> Optional[str]:
        """Replay a complete JSON tool invocation for the tool parser; returns the text after it.

        The invocation is replayed with the text that ends it. A call whose payload ended without
        being complete JSON, or that the output leaves unfinished, is dropped here and logged, so
        the tool parser never sees it; nothing follows an unfinished one.
        """
        self._invocation = None
        head, self._invocation_head = self._invocation_head, ""
        self._kind = "between"
        if invocation.end is None:
            logger.warning(
                "Dropping an Inkling tool call that the output leaves unfinished: "
                f"{(head + invocation.payload)[:_LOGGED_CHARS]!r}"
            )
            return None
        if invocation.complete:
            content.append(head + invocation.payload + invocation.end_marker)
        else:
            logger.warning(
                "Dropping an Inkling tool call whose payload is not complete JSON: "
                f"{invocation.payload[:_LOGGED_CHARS]!r}"
            )
        return invocation.rest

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
