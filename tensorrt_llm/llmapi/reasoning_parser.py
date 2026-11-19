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

import importlib
import json
import re
from abc import ABC, abstractmethod
from collections.abc import KeysView
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, NamedTuple, Optional, Type

from tensorrt_llm import logger

from .inkling_tokens import INKLING_CONTENT_TEXT as _INKLING_CONTENT_TEXT
from .inkling_tokens import \
    INKLING_CONTENT_THINKING as _INKLING_CONTENT_THINKING
from .inkling_tokens import INKLING_CONTROL_TOKENS as _INKLING_CONTROL_TOKENS
from .inkling_tokens import INKLING_MAX_CONTROL_LEN as _INKLING_MAX_CONTROL_LEN
from .inkling_tokens import INKLING_MESSAGE_MODEL as _INKLING_MESSAGE_MODEL
from .inkling_tokens import \
    INKLING_TOOL_CONTENT_TOKENS as _INKLING_TOOL_CONTENT_TOKENS


@dataclass
class ReasoningParserResult:
    content: str = ""
    reasoning_content: str = ""


# Enough of the rendered prompt's tail to hold a prefilled marker and any
# trailing whitespace, without copying a prompt that may be very long.
_PROMPT_TAIL_CHARS = 64


def register_reasoning_parser(*keys: str, **default_kwargs):
    """Decorator that registers a BaseReasoningParser under one or more keys.

    Any extra keyword arguments are stored as defaults and forwarded to
    the parser constructor at creation time.

    Usage::

        @register_reasoning_parser("my-model", reasoning_at_start=True)
        class MyParser(BaseReasoningParser):
            ...
    """

    def decorator(parser_cls: Type["BaseReasoningParser"]):
        if parser_cls.resolves_thinking_from_prompt:
            # Fail at import rather than per request: `resolve_prefilled_thinking`
            # reads these off the class, and subclasses of parsers that only set
            # them in `__init__` would otherwise raise inside the request path.
            for attr in ("reasoning_start", "reasoning_end"):
                if not isinstance(getattr(parser_cls, attr, None), str):
                    raise TypeError(
                        f"{parser_cls.__name__} sets "
                        f"resolves_thinking_from_prompt but does not define "
                        f"{attr} as a class attribute")
        for key in keys:
            ReasoningParserFactory._parsers[key] = (parser_cls, default_kwargs)
        return parser_cls

    return decorator


class ReasoningParserFactory:
    _parsers: dict[str, tuple[Type["BaseReasoningParser"], dict[str, Any]]] = {}

    @classmethod
    def create_reasoning_parser(
        cls,
        reasoning_parser: str,
        chat_template_kwargs: Optional[dict[str, Any]] = None,
    ) -> "BaseReasoningParser":
        key = reasoning_parser.lower()
        try:
            parser_cls, default_kwargs = cls._parsers[key]
        except KeyError as e:
            raise ValueError(
                f"Invalid reasoning parser: {reasoning_parser}\n"
                f"Supported parsers: {list(cls._parsers.keys())}") from e
        return parser_cls(chat_template_kwargs=chat_template_kwargs,
                          **default_kwargs)

    @classmethod
    def resolves_thinking_from_prompt(cls, reasoning_parser: str) -> bool:
        """Whether this parser selects its mode from the rendered prompt."""
        entry = cls._parsers.get(reasoning_parser.lower())
        return bool(entry) and entry[0].resolves_thinking_from_prompt

    @classmethod
    def resolve_prefilled_thinking(cls, reasoning_parser: str,
                                   prompt: str) -> Optional[bool]:
        """Read the reasoning mode off the tail of a rendered prompt.

        These templates append the marker last, after the assistant header:
        `...<|assistant|><think>` with thinking on, `...<|assistant|></think>`
        with it off. The two are mutually exclusive and both land at the very
        end, so whichever marker ends the prompt *is* the mode.

        Testing the suffix rather than the whole prompt is what makes this
        correct, not merely cheap: prior assistant turns render with their own
        `<think>...</think>` pairs, so a containment check would misfire on
        every multi-turn request. `_PROMPT_TAIL_CHARS` is a copy bound, not a
        semantic window; whitespace before the marker is unbounded, but more
        trailing whitespace than that slice would push the marker out of view
        and read as unresolved.

        Returns:
            True  - the template prefilled `<think>`: reasoning is open.
            False - the template prefilled `</think>`: reasoning is already
                    closed, so all model output is content.
            None  - the mode cannot be determined from this prompt (unknown
                    parser, parser has not opted in, or neither marker is at
                    the tail). Callers must treat this as "ask elsewhere"
                    (e.g. the relayed disagg value), not as thinking-off.
            A prompt ending with neither marker is referred to the parser's
            `resolve_unmarked_prompt`, which returns None unless the parser
            recognises the tail.
        """
        entry = cls._parsers.get(reasoning_parser.lower())
        if entry is None:
            return None
        parser_cls = entry[0]
        if not parser_cls.resolves_thinking_from_prompt:
            return None
        # Only the tail matters, so avoid copying the whole prompt.
        tail = prompt[-_PROMPT_TAIL_CHARS:].rstrip()
        if tail.endswith(parser_cls.reasoning_end):
            return False
        if tail.endswith(parser_cls.reasoning_start):
            return True
        return parser_cls.resolve_unmarked_prompt(tail)

    @classmethod
    def keys(cls) -> KeysView[str]:
        return cls._parsers.keys()

    @classmethod
    def compacts_special_tokens(cls, reasoning_parser: str) -> bool:
        """See ``BaseReasoningParser.compact_special_tokens``."""
        entry = cls._parsers.get(reasoning_parser.lower())
        return bool(entry) and entry[0].compact_special_tokens

    @classmethod
    def needs_raw_special_tokens(cls, reasoning_parser: str) -> bool:
        """Whether the registered parser must see special tokens.

        See ``BaseReasoningParser.needs_raw_special_tokens``.
        """
        entry = cls._parsers.get(reasoning_parser.lower())
        return bool(entry
                    and getattr(entry[0], "needs_raw_special_tokens", False))


class BaseReasoningParser(ABC):

    # Parsers whose delimiters are registered special tokens must see the
    # raw decoded stream; the serving layer checks this flag and disables
    # ``skip_special_tokens`` for the request (mirrors
    # ``BaseToolParser.needs_raw_special_tokens``, which only takes effect
    # when the request carries tools).
    needs_raw_special_tokens: bool = False
    # Special tokens detokenized without spaces between them, for markups that
    # put ordinary-text tag names directly between special tokens.
    compact_special_tokens: ClassVar[bool] = False

    # Opt in on parsers whose template prefills the reasoning marker into the
    # prompt and that select their mode from `enable_thinking`. Only those can
    # have the mode resolved from the rendered prompt, and they must define
    # both markers below.
    resolves_thinking_from_prompt: ClassVar[bool] = False
    reasoning_start: ClassVar[str]
    reasoning_end: ClassVar[str]

    @classmethod
    def resolve_unmarked_prompt(cls, tail: str) -> Optional[bool]:
        """Mode of a rendered prompt whose stripped tail ends with neither marker.

        None leaves the mode unresolved, which is right for a template that
        prefills a marker whenever it prefills anything at all.
        """
        return None

    def __init__(self,
                 *,
                 chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        pass

    @abstractmethod
    def parse(self, text: str) -> ReasoningParserResult:
        raise NotImplementedError

    @abstractmethod
    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        raise NotImplementedError

    def finish(self) -> ReasoningParserResult:
        """Called when the stream ends. Subclasses may override to flush
        buffered state or reclassify accumulated content. The default
        implementation returns an empty result."""
        return ReasoningParserResult()


class IdentityReasoningParser(BaseReasoningParser):
    """Reasoning parser that treats all model output as visible content."""

    reasoning_start = "<think>"
    reasoning_end = "</think>"

    def parse(self, text: str) -> ReasoningParserResult:
        return ReasoningParserResult(content=text)

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        return ReasoningParserResult(content=delta_text)


@register_reasoning_parser("deepseek-r1", reasoning_at_start=True)
@register_reasoning_parser("qwen3")
# Qwen3.5 (and forced-thinking Qwen3 variants) use a chat template that
# pre-injects `<think>\n` into the assistant prompt prefix, so the model
# output begins inside the reasoning block with no opening tag to search
# for. That requires `reasoning_at_start=True`. The existing `qwen3` key
# keeps `reasoning_at_start=False` for back-compat, and `parse()` is
# binary on this flag (it either requires `<think>` to be present in the
# output, or assumes the output begins at the start of reasoning) - so
# the two behaviors must be registered under separate keys.
@register_reasoning_parser("qwen3_5", reasoning_at_start=True)
@register_reasoning_parser("minimax_m2", reasoning_at_start=True)
@register_reasoning_parser("minimax_m2_append_think", reasoning_at_start=True)
class DeepSeekR1Parser(BaseReasoningParser):
    """
    Reasoning parser for DeepSeek-R1. Reasoning format: <think>(.*)</think>.
    Since the latest official tokenizer_config.json initially adds "<think>\\n" at the end of the prompt
    (https://huggingface.co/deepseek-ai/DeepSeek-R1/blob/main/tokenizer_config.json),
    treat all the text before the </think> tag as `reasoning_content` and the text after as `content`.
    """

    def __init__(self,
                 *,
                 reasoning_at_start: bool = False,
                 chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        super().__init__(chat_template_kwargs=chat_template_kwargs)
        self.reasoning_start = "<think>"
        self.reasoning_end = "</think>"
        self.reasoning_at_start = reasoning_at_start
        self.in_reasoning = self.reasoning_at_start
        self._buffer = ""

    def _create_reasoning_end_result(self, content: str,
                                     reasoning_content: str):
        if len(content) == 0:
            reasoning_parser_result = ReasoningParserResult(
                reasoning_content=reasoning_content)
        elif len(reasoning_content) == 0:
            reasoning_parser_result = ReasoningParserResult(content=content)
        else:
            reasoning_parser_result = ReasoningParserResult(
                content=content, reasoning_content=reasoning_content)
        return reasoning_parser_result

    def parse(self, text: str) -> ReasoningParserResult:
        if not self.reasoning_at_start:
            splits = text.partition(self.reasoning_start)
            if splits[1] == "":
                # no reasoning start tag found
                return ReasoningParserResult(content=text)
            # reasoning start tag found
            # text before reasoning start tag is dropped
            text = splits[2]
        splits = text.partition(self.reasoning_end)
        reasoning_content, content = splits[0], splits[2]
        return ReasoningParserResult(content=content,
                                     reasoning_content=reasoning_content)

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        self._buffer += delta_text
        delta_text = self._buffer
        reasoning_content = None
        content = None
        if (self.reasoning_start.startswith(delta_text)
                or self.reasoning_end.startswith(delta_text)):
            # waiting for more text to determine if it's a reasoning start or end tag
            return ReasoningParserResult()

        if not self.in_reasoning:
            begin_idx = delta_text.find(self.reasoning_start)
            if begin_idx == -1:
                self._buffer = ""
                return ReasoningParserResult(content=delta_text)
            self.in_reasoning = True
            # set reasoning_content, will be processed by the next block
            reasoning_content = delta_text[begin_idx +
                                           len(self.reasoning_start):]

        if self.in_reasoning:
            delta_text = reasoning_content if reasoning_content is not None else delta_text
            end_idx = delta_text.find(self.reasoning_end)
            if end_idx == -1:
                last_idx = delta_text.rfind(self.reasoning_end[0])
                if last_idx != -1 and self.reasoning_end.startswith(
                        delta_text[last_idx:]):
                    self._buffer = delta_text[last_idx:]
                    reasoning_content = delta_text[:last_idx]
                else:
                    self._buffer = ""
                    reasoning_content = delta_text
                return ReasoningParserResult(
                    reasoning_content=reasoning_content)
            reasoning_content = delta_text[:end_idx]
            content = delta_text[end_idx + len(self.reasoning_end):]
            self.in_reasoning = False
            self._buffer = ""
            return ReasoningParserResult(content=content,
                                         reasoning_content=reasoning_content)
        raise RuntimeError(
            "Unreachable code reached in `DeepSeekR1Parser.parse_delta`")

    def finish(self) -> ReasoningParserResult:
        """Flush text withheld by `parse_delta` when the stream ends.

        `parse_delta` holds back a trailing fragment that could still grow
        into a `<think>` / `</think>` tag. If the stream ends while such a
        fragment is buffered - because the response was truncated mid-tag, or
        simply ends with a literal `<` - the fragment is ordinary model output
        and must still be emitted, otherwise it is silently dropped. The
        buffered text is attributed to the block it was withheld in: inside a
        reasoning block it is reasoning content, otherwise it is visible
        content.

        A buffer holding exactly a complete tag is a delimiter rather than
        model output, so it is discarded as it would have been had more text
        followed.
        """
        remaining = self._buffer
        self._buffer = ""
        if not remaining or remaining in (self.reasoning_start,
                                          self.reasoning_end):
            return ReasoningParserResult()
        if self.in_reasoning:
            return ReasoningParserResult(reasoning_content=remaining)
        return ReasoningParserResult(content=remaining)


def _trailing_partial_marker(text: str, *markers: str) -> int:
    """Length of the longest suffix of `text` that is a proper prefix of a marker.

    A streaming parser withholds that many characters: they may still grow
    into a marker split across deltas.
    """
    best = 0
    for marker in markers:
        for length in range(min(len(text), len(marker) - 1), best, -1):
            if marker.startswith(text[-length:]):
                best = length
                break
    return best


@register_reasoning_parser("glm", reasoning_at_start=True)
@register_reasoning_parser("glm45")
@register_reasoning_parser("glm47", reasoning_at_start=True)
@register_reasoning_parser("glm_moe_dsa", reasoning_at_start=True)
class GlmReasoningParser(BaseReasoningParser):
    """Reasoning parser for the GLM family.

    GLM-4.7 and GLM-5 templates prefill `<think>` (`reasoning_at_start`), or
    close the block when `enable_thinking` is false; GLM-5.3 prefills `<think>`
    either way. GLM-4.5/4.6 (`glm45`) do not prefill `<think>`; the model
    opens the block at the start of its output. A rendered prompt that ends in
    `<think>` or `</think>` sets the mode, whatever `enable_thinking` says.

    The block ends at the first `</think>`, or at a `<tool_call>` opened
    before it; a later `<think>` is text. A `</think>` before any content, or
    directly before the first `<tool_call>`, closes the block again and is
    dropped. Text from the first `<tool_call>` on is kept verbatim, except
    for the `</think>` still owed by a block that a call ended: the first one
    outside a call (a call runs from `<tool_call>` to its `</tool_call>`) is
    dropped.
    """

    resolves_thinking_from_prompt = True
    reasoning_start = "<think>"
    reasoning_end = "</think>"
    _tool_call_start = "<tool_call>"
    _tool_call_end = "</tool_call>"

    def __init__(self,
                 *,
                 reasoning_at_start: bool = False,
                 chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        super().__init__(chat_template_kwargs=chat_template_kwargs)
        # `enable_thinking` is the mode read off the rendered prompt when the
        # server could read it, else the request's; false means the prompt
        # closed the block.
        if not (chat_template_kwargs or {}).get("enable_thinking", True):
            reasoning_at_start = False
        self.reasoning_at_start = reasoning_at_start
        # "start": the block may still open after leading whitespace;
        # "closed": the block ended and no content followed yet;
        # "call" and "owed": a call ended the block, which still owes its
        # `</think>`, and the text is inside a call or between calls.
        self._state = "reasoning" if reasoning_at_start else "start"
        self._buffer = ""

    def parse(self, text: str) -> ReasoningParserResult:
        # The whole text as one delta to a fresh parser, so both paths agree.
        parser = GlmReasoningParser(reasoning_at_start=self.reasoning_at_start)
        result, tail = parser.parse_delta(text), parser.finish()
        result.content += tail.content
        result.reasoning_content += tail.reasoning_content
        return result

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        data, self._buffer = self._buffer + delta_text, ""
        content, reasoning = [], []
        while data:
            state = self._state
            if state == "tool_calls":
                content.append(data)
                break
            if state == "call":
                close = data.find(self._tool_call_end)
                if close == -1:
                    cut = len(data) - _trailing_partial_marker(
                        data, self._tool_call_end)
                    content.append(data[:cut])
                    self._buffer = data[cut:]
                    break
                close += len(self._tool_call_end)
                content.append(data[:close])
                data = data[close:]
                self._state = "owed"
                continue
            if state == "start":
                stripped = data.lstrip()
                if stripped.startswith(self.reasoning_start):
                    data = stripped[len(self.reasoning_start):]
                    self._state = "reasoning"
                elif self.reasoning_start.startswith(stripped):
                    self._buffer = data
                    break
                else:
                    self._state = "closed"
                continue
            out = reasoning if state == "reasoning" else content
            end = data.find(self.reasoning_end)
            call = data.find(self._tool_call_start)
            if call != -1 and (end == -1 or call < end):
                out.append(data[:call])
                if state in ("reasoning", "owed"):
                    # The call ends the block, which still owes `</think>`.
                    opened = call + len(self._tool_call_start)
                    content.append(data[call:opened])
                    data = data[opened:]
                    self._state = "call"
                    continue
                # Everything from the first tool call on is content.
                content.append(data[call:])
                self._state = "tool_calls"
                break
            if end == -1:
                cut = len(data) - _trailing_partial_marker(
                    data, self.reasoning_end, self._tool_call_start)
                out.append(data[:cut])
                self._buffer = data[cut:]
                if cut and state == "closed":
                    self._state = "content"
                break
            out.append(data[:end])
            rest = data[end + len(self.reasoning_end):]
            if state == "owed":
                # The `</think>` the block owed: drop it.
                self._state = "tool_calls"
                data = rest
                continue
            if state == "reasoning":
                self._state = "closed"
            elif end:
                self._state = "content"
            if self._state == "closed" or rest.startswith(
                    self._tool_call_start):
                # The tag ends the block or closes it again: drop it.
                data = rest
            elif self._tool_call_start.startswith(rest):
                # Hold the tag until it is known whether a tool call follows.
                self._buffer = data[end:]
                break
            else:
                content.append(self.reasoning_end)
                data = rest
        return ReasoningParserResult(content="".join(content),
                                     reasoning_content="".join(reasoning))

    def finish(self) -> ReasoningParserResult:
        remaining, self._buffer = self._buffer, ""
        if self._state == "reasoning":
            return ReasoningParserResult(reasoning_content=remaining)
        return ReasoningParserResult(content=remaining)


@register_reasoning_parser("deepseek_v4")
class DeepSeekV4ReasoningParser(BaseReasoningParser):
    """DeepSeek-V4 parser selected by thinking-mode chat template kwargs."""

    reasoning_start = "<think>"
    reasoning_end = "</think>"

    def __init__(
        self,
        *,
        chat_template_kwargs: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(chat_template_kwargs=chat_template_kwargs)
        chat_template_kwargs = chat_template_kwargs or {}
        thinking = bool(
            chat_template_kwargs.get("thinking", False)
            or chat_template_kwargs.get("enable_thinking", False))
        if thinking:
            self._parser = DeepSeekR1Parser(
                reasoning_at_start=True,
                chat_template_kwargs=chat_template_kwargs,
            )
        else:
            self._parser = IdentityReasoningParser(
                chat_template_kwargs=chat_template_kwargs)

    def parse(self, text: str) -> ReasoningParserResult:
        return self._parser.parse(text)

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        return self._parser.parse_delta(delta_text)

    def finish(self) -> ReasoningParserResult:
        return self._parser.finish()


@register_reasoning_parser("deepseek_v41")
class DeepSeekV41ReasoningParser(DeepSeekV4ReasoningParser):
    """DeepSeek-V4.1 reasoning adapter.

    V4.1 keeps V4's ``<think>...</think>`` reasoning protocol and thinking
    controls.  The dedicated adapter makes the model-version pairing explicit
    while intentionally inheriting the shared wire-format implementation.
    """


@register_reasoning_parser("poolside_v1", "laguna")
class PoolsideV1ReasoningParser(DeepSeekV4ReasoningParser):
    """Poolside Laguna models, which prefill the marker the same way.

    The family's templates disagree on the `enable_thinking` default, so the
    mode is resolved from the rendered prompt rather than from a constant.
    `laguna` stays as an alias of `poolside_v1` for existing deployments.
    """

    resolves_thinking_from_prompt = True

    def __init__(
        self,
        *,
        chat_template_kwargs: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(chat_template_kwargs=chat_template_kwargs)
        kwargs = chat_template_kwargs or {}
        if kwargs.get("thinking") is None and kwargs.get(
                "enable_thinking") is None:
            # Mode unresolved (offline LLM API, disagg generation server,
            # add_generation_prompt=false). Keep splitting on a `<think>` the
            # model emits itself, as these models do in multi-turn and tools.
            self._parser = DeepSeekR1Parser(
                reasoning_at_start=False,
                chat_template_kwargs=chat_template_kwargs)


@register_reasoning_parser("minimax_m3")
class MiniMaxM3ReasoningParser(DeepSeekR1Parser):
    """Reasoning parser for MiniMax-M3.

    The M3 chat template (``]<]minimax[>[`` family) renders the assistant
    turn in one of two shapes:

    * With reasoning::

          <mm:think>{reasoning}</mm:think>{content}

    * Without reasoning (a bare ``</mm:think>`` sentinel marks where the
      visible content starts; the template prefills it when thinking is
      disabled, and in adaptive mode the model generates it)::

          </mm:think>{content}

    Which shape the model produces depends on how the prompt was rendered:
    with thinking enabled the template prefills ``<mm:think>`` into the
    prompt, so the output opens inside the reasoning block with no opening
    tag; with thinking disabled it prefills ``</mm:think>``, so the output is
    all content; in adaptive mode (the template default) it prefills nothing
    and the model emits ``<mm:think>`` or the bare sentinel first. The parser
    takes its mode from the one the server resolved off the rendered prompt
    (relayed as ``enable_thinking``), falls back to ``thinking_mode`` when
    nothing was resolved, and otherwise starts outside reasoning. Both tags
    are delimiters and never appear in the result; text before an opening tag
    is content; an opening tag without a closing tag is reasoning cut off by
    the token limit. ``parse`` and ``parse_delta`` agree for every chunking.
    """

    resolves_thinking_from_prompt = True
    reasoning_start = "<mm:think>"
    reasoning_end = "</mm:think>"
    # The template's generation prompt is ``bos_token ~ 'ai' ~ '\\n'``.
    _assistant_header = "]~b]ai"

    @classmethod
    def resolve_unmarked_prompt(cls, tail: str) -> Optional[bool]:
        # Adaptive mode prefills nothing after the header, so the output
        # starts outside reasoning. Any other unmarked tail, such as a custom
        # template that prefills text after ``<mm:think>``, carries no mode the
        # tail can read and is left to ``thinking_mode``.
        if tail.endswith(cls._assistant_header):
            return False
        return None

    def __init__(self,
                 *,
                 chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        kwargs = chat_template_kwargs or {}
        # The server overwrites `enable_thinking` with the mode resolved from
        # the rendered prompt, so it wins over `thinking_mode`, which decides
        # only when nothing was resolved. The Responses path's bare `thinking`
        # is ignored because the template never reads it.
        resolved = kwargs.get("enable_thinking")
        thinking_mode = kwargs.get("thinking_mode")
        if resolved is not None:
            prefilled_open = resolved is True
        elif thinking_mode is not None:
            prefilled_open = thinking_mode == "enabled"
        else:
            prefilled_open = False
        super().__init__(reasoning_at_start=prefilled_open,
                         chat_template_kwargs=chat_template_kwargs)
        self.reasoning_start = "<mm:think>"
        self.reasoning_end = "</mm:think>"

    def parse(self, text: str) -> ReasoningParserResult:
        if self.reasoning_at_start:
            # The prompt ends with the opening tag, so the output begins
            # inside the reasoning block.
            text = self.reasoning_start + text
        start_idx = text.find(self.reasoning_start)
        end_idx = text.find(self.reasoning_end)
        if start_idx != -1 and (end_idx == -1 or start_idx < end_idx):
            prefix = text[:start_idx]
            body = text[start_idx + len(self.reasoning_start):]
            if end_idx == -1:
                # An opening tag with no closing tag is reasoning cut off
                # (e.g. by max_tokens); streaming reports it as reasoning.
                return self._create_reasoning_end_result(prefix, body)
            reasoning_content, _, content = body.partition(self.reasoning_end)
            return self._create_reasoning_end_result(prefix + content,
                                                     reasoning_content)
        if end_idx == -1:
            # No tags at all: no reasoning block in this response.
            return ReasoningParserResult(content=text)
        # A closing tag with no opening tag is the empty-reasoning sentinel:
        # a delimiter, dropped; what follows is parsed by the same rules.
        rest = self.parse(text[end_idx + len(self.reasoning_end):])
        return self._create_reasoning_end_result(text[:end_idx] + rest.content,
                                                 rest.reasoning_content)

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        # Outside a reasoning block the inherited parser only looks for the
        # opening tag, so a bare ``</mm:think>`` sentinel would leak into the
        # content; it drops text that precedes an opening tag in the same
        # delta although it reports that text as content when it arrives on
        # its own; and it only withholds a partial tag when the whole delta
        # is one. Resolve the three here so streaming matches ``parse`` for
        # every chunking; inside a reasoning block the inherited behaviour
        # already does.
        if self.in_reasoning:
            return super().parse_delta(delta_text)
        pending = self._buffer + delta_text
        self._buffer = ""
        start_idx = pending.find(self.reasoning_start)
        end_idx = pending.find(self.reasoning_end)
        if end_idx != -1 and (start_idx == -1 or end_idx < start_idx):
            # Sentinel: a delimiter, dropped; the rest is parsed as usual.
            before = pending[:end_idx]
            after = pending[end_idx + len(self.reasoning_end):]
        elif start_idx != -1:
            # Text before the opening tag is content; the inherited parser
            # takes over at the tag.
            rest = super().parse_delta(pending[start_idx:])
            return ReasoningParserResult(
                content=pending[:start_idx] + rest.content,
                reasoning_content=rest.reasoning_content)
        else:
            # Withhold a trailing fragment that could still grow into a tag.
            tag_start = pending.rfind("<")
            if tag_start != -1 and (
                    self.reasoning_start.startswith(pending[tag_start:])
                    or self.reasoning_end.startswith(pending[tag_start:])):
                self._buffer = pending[tag_start:]
                pending = pending[:tag_start]
            return ReasoningParserResult(content=pending)
        rest = (self.parse_delta(after) if after else ReasoningParserResult())
        return ReasoningParserResult(content=before + rest.content,
                                     reasoning_content=rest.reasoning_content)


MODEL_TYPE_TO_REASONING_PARSER: dict[str, str] = {
    "beam": "beam_harmony_text",
    "inkling2": "inkling",
    "qwen3": "qwen3",
    "qwen3_moe": "qwen3",
    "qwen3_5": "qwen3",
    "qwen3_5_moe": "qwen3",
    "qwen3_next": "qwen3",
    "deepseek_v3": "deepseek-r1",
    "deepseek_v32": "deepseek-r1",
    "laguna": "poolside_v1",
    "deepseek_v4": "deepseek_v4",
    "deepseek_v41": "deepseek_v41",
    "deepseek_v41_text": "deepseek_v41",
    "nemotron_h": "nemotron-v3",
    "nemotron_h_puzzle": "nemotron-v3",
    "nemotron_h_omni": "nemotron-v3",
    "exaone_moe": "k-exaone",
    "gemma4": "gemma4",
    "glm_moe_dsa": "glm_moe_dsa",
    "kimi_k2": "kimi_k2",
    "kimi_k25": "kimi_k25",
    "kimi_k3": "kimi_k3",
    "kimi_k31": "kimi_k31",
    "minimax_m3": "minimax_m3",
    "minimax_m3_vl": "minimax_m3",
    "mistral_large_4": "mistral_large_4",
    "muse_spark": "musespark",
}

_QWEN3_MODEL_TYPES = frozenset({
    "qwen3",
    "qwen3_moe",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_next",
})

# An empty, closed reasoning block, such as the "<think>\n\n</think>" that
# Qwen3-Reranker prefills, opens no reasoning. "\\n" is a newline escaped in a
# Jinja string literal.
_EMPTY_THINK_BLOCK = re.compile(r"<think>(?:\s|\\n)*</think>")

# A Jinja comment, which renders nothing.
_JINJA_COMMENT = re.compile(r"\{#.*?#\}", re.DOTALL)

# DeepSeek types that 'auto' maps to "deepseek-r1" only when the model name
# contains "R1"; their other checkpoints cannot be detected.
DEEPSEEK_R1_ONLY_MODEL_TYPES = frozenset({"deepseek_v3", "deepseek_v32"})


@dataclass(frozen=True)
class AutoReasoningParserResult:
    """Outcome of ``--reasoning_parser auto`` detection.

    Attributes:
        parser: The reasoning parser key to use, or None.
        no_parser_needed: True only when ``parser`` is None because the
            model's Qwen ChatML chat template shows that its replies carry no
            reasoning block. A None ``parser`` without this flag means
            detection could not pick a parser, and the caller should report
            it.
    """

    parser: Optional[str]
    no_parser_needed: bool = False


def _select_default_chat_template(chat_template: Any) -> Optional[str]:
    """Return the template that a tokenizer applies by default, if any.

    A ``chat_template`` entry is either a single template string or a list
    of ``{"name": ..., "template": ...}`` entries, of which the one named
    ``"default"`` is applied when no template is requested by name.
    """
    if isinstance(chat_template, str):
        return chat_template if chat_template.strip() else None
    if isinstance(chat_template, list):
        for entry in chat_template:
            if (isinstance(entry, dict) and entry.get("name") == "default"
                    and isinstance(entry.get("template"), str)):
                return _select_default_chat_template(entry["template"])
    return None


def _read_chat_template(model: str) -> Optional[str]:
    """Return the chat template of a local HF checkpoint, or None if absent.

    As in the ``transformers`` tokenizer, a standalone ``chat_template.jinja``
    takes priority over the ``chat_template`` entry of
    ``tokenizer_config.json``. ``chat_template.json``, which only the
    processor reads, is consulted last. Templates under
    ``additional_chat_templates/`` are not read, and a list of named templates
    without a ``"default"`` entry counts as no template. Empty or
    whitespace-only templates and files that cannot be read or parsed are
    skipped, so detection falls through to the next source.
    """
    model_dir = Path(model)
    jinja_path = model_dir / "chat_template.jinja"
    if jinja_path.is_file():
        try:
            template = _select_default_chat_template(
                jinja_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError) as e:
            logger.warning("Cannot read '%s': %s", jinja_path, e)
            template = None
        if template is not None:
            return template

    for file_name in ("tokenizer_config.json", "chat_template.json"):
        path = model_dir / file_name
        if not path.is_file():
            continue
        try:
            with open(path, encoding="utf-8") as f:
                config = json.load(f)
        except (OSError, ValueError) as e:
            logger.warning("Cannot read '%s': %s", path, e)
            continue
        template = _select_default_chat_template(
            config.get("chat_template") if isinstance(config, dict) else None)
        if template is not None:
            return template

    return None


def _generation_prompt_source(chat_template: str) -> str:
    """Return the part of a chat template that writes the generation prompt.

    That is the text from the last ``add_generation_prompt`` outside Jinja
    comments to the end, so ``<think>`` tags that only re-render reasoning
    in past assistant turns are left out. A template that never reads
    ``add_generation_prompt`` (e.g. Qwen3-Reranker, which always ends with
    the assistant prefill) is returned whole, minus comments.
    """
    template = _JINJA_COMMENT.sub("", chat_template)
    start = template.rfind("add_generation_prompt")
    return template if start < 0 else template[start:]


def _resolve_qwen3_reasoning_parser(model: str) -> AutoReasoningParserResult:
    """Distinguish Qwen3 hybrid / forced-thinking / forced-non-thinking models.

    The Qwen3 family has three reasoning variants with different chat templates:
    - **Hybrid** (e.g. Qwen3-235B-A22B): the template contains an
      ``enable_thinking`` flag that lets users toggle ``<think>`` on/off.
      → use the ``"qwen3"`` reasoning parser.
    - **Forced-thinking** (e.g. Qwen3-235B-A22B-Thinking-2507): the template
      always injects ``<think>`` in the generation prompt without any toggle.
      → use the ``"deepseek-r1"`` parser (``reasoning_at_start=True``).
    - **Forced-non-thinking** (e.g. Qwen3-235B-A22B-Instruct-2507): the
      generation prompt is in the Qwen ChatML format (``<|im_start|>``) and
      injects no ``<think>``, or only an empty, closed ``<think></think>``
      block (e.g. Qwen3-Reranker). Unless the generation prompt closes such
      an empty block itself, the template must also write no non-empty
      ``<think>`` anywhere else.
      → no reasoning parser needed.

    Only a template that was actually read can establish the last case; a
    checkpoint without one falls back to the ``"qwen3"`` parser. Two other
    kinds of template without a toggle cannot be detected and return a None
    ``parser`` without ``no_parser_needed``: one whose generation prompt is
    in another chat format and opens no ``<think>`` (e.g.
    DeepSeek-R1-0528-Qwen3-8B), and a ChatML one that writes a non-empty
    ``<think>`` only outside a generation prompt that neither opens nor
    closes a ``<think>`` block, e.g. for the reasoning of past assistant
    turns. Both thinking and instruct checkpoints ship the latter template.
    """
    chat_template = _read_chat_template(model)
    if chat_template is None:
        logger.warning(
            "Cannot read a chat template for Qwen3 model at '%s'. "
            "Defaulting to 'qwen3' reasoning parser. If this is a "
            "forced-thinking model (*-Thinking-*), use "
            "'--reasoning_parser deepseek-r1' instead.",
            model,
        )
        return AutoReasoningParserResult("qwen3")

    if "enable_thinking" in chat_template:
        # Hybrid model: has enable_thinking toggle.
        return AutoReasoningParserResult("qwen3")

    if "<think>" in _EMPTY_THINK_BLOCK.sub(
            "", _generation_prompt_source(chat_template)):
        # Forced-thinking model: always injects <think> tag.
        logger.info(
            "Detected forced-thinking Qwen3 model (no enable_thinking "
            "toggle, but <think> tag present in the generation prompt). "
            "Using 'deepseek-r1' reasoning parser.", )
        return AutoReasoningParserResult("deepseek-r1")

    if "<|im_start|>" not in _generation_prompt_source(chat_template):
        # Another chat format (e.g. DeepSeek tokens on a Qwen3 base) may
        # open reasoning in a way this check does not see.
        logger.warning(
            "The generation prompt of the chat template of Qwen3 model at "
            "'%s' is not in the Qwen ChatML (<|im_start|>) format and opens "
            "no <think> block, so it does not show whether the model emits "
            "reasoning. Specify a reasoning parser explicitly.",
            model,
        )
        return AutoReasoningParserResult(None)

    if (not _EMPTY_THINK_BLOCK.search(_generation_prompt_source(chat_template))
            and "<think>" in _EMPTY_THINK_BLOCK.sub(
                "", _JINJA_COMMENT.sub("", chat_template))):
        # Reasoning is written outside the generation prompt, which neither
        # opens nor closes a <think> block, so the model may still emit it.
        logger.warning(
            "The chat template of Qwen3 model at '%s' writes <think> blocks "
            "outside the generation prompt (e.g. the reasoning of past "
            "assistant turns), but its generation prompt neither opens nor "
            "closes one and it has no enable_thinking toggle, so it does not "
            "show whether the model emits reasoning. Specify the parser "
            "explicitly: '--reasoning_parser deepseek-r1' if the model's "
            "replies start with reasoning, or leave out --reasoning_parser "
            "if they do not.",
            model,
        )
        return AutoReasoningParserResult(None)

    # Forced-non-thinking model: no <think> tag, or only empty blocks.
    logger.info(
        "Detected forced-non-thinking Qwen3 model (the generation prompt "
        "opens no <think> block, and the template writes no reasoning "
        "elsewhere or the prompt closes an empty <think></think> block). No "
        "reasoning parser needed.", )
    return AutoReasoningParserResult(None, no_parser_needed=True)


def detect_auto_reasoning_parser(model: str) -> AutoReasoningParserResult:
    """Resolve 'auto' reasoning parser by reading the model's HF config.

    For DeepSeek models, only maps to deepseek-r1 if the model path
    suggests it is a reasoning model (contains 'R1' in the name).

    For Qwen3 models, inspects the chat template to distinguish hybrid,
    forced-thinking, and forced-non-thinking variants. Only the last one
    reports ``no_parser_needed``. It requires a Qwen ChatML
    (``<|im_start|>``) generation prompt that opens no ``<think>`` block,
    and a template that writes no reasoning elsewhere unless that prompt
    closes an empty ``<think></think>`` block. Every other None result is a
    detection failure.
    """
    config_path = Path(model) / "config.json"
    if not config_path.exists():
        return AutoReasoningParserResult(None)

    with open(config_path) as f:
        config = json.load(f)

    model_type = config.get("model_type", "")

    if model_type in DEEPSEEK_R1_ONLY_MODEL_TYPES:
        model_name = Path(model).name.lower()
        if "r1" not in model_name:
            return AutoReasoningParserResult(None)

    if model_type in _QWEN3_MODEL_TYPES:
        return _resolve_qwen3_reasoning_parser(model)

    return AutoReasoningParserResult(
        MODEL_TYPE_TO_REASONING_PARSER.get(model_type))


def resolve_auto_reasoning_parser(model: str) -> Optional[str]:
    """Return the reasoning parser key that 'auto' selects, or None.

    None covers both "no parser needed" and "cannot detect"; use
    ``detect_auto_reasoning_parser`` to tell them apart.
    """
    return detect_auto_reasoning_parser(model).parser


@register_reasoning_parser("nemotron-v3")
@register_reasoning_parser("nano-v3")
@register_reasoning_parser("k-exaone")
class NemotronV3ReasoningParser(DeepSeekR1Parser):
    """Reasoning parser for Nemotron Nano v3.

    If the model is with reasoning (default behavior), `reasoning_at_start` is `True` and the
    starting response is parsed into `reasoning_content`.
    When the model is without reasoning, `reasoning_at_start` is `False` so the response is parsed
    into `content` fields.

    The `enable_thinking` flag is read from `chat_template_kwargs`.
    """

    resolves_thinking_from_prompt = True
    reasoning_start = "<think>"
    reasoning_end = "</think>"

    def __init__(self,
                 *,
                 reasoning_at_start: bool = True,
                 chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        self._force_nonempty_content = False
        if isinstance(chat_template_kwargs, dict):
            reasoning_at_start = chat_template_kwargs.get(
                "enable_thinking", reasoning_at_start)
            self._force_nonempty_content = chat_template_kwargs.get(
                "force_nonempty_content", False) is True
        super().__init__(reasoning_at_start=reasoning_at_start,
                         chat_template_kwargs=chat_template_kwargs)
        self._tool_call_start = "<tool_call>"
        # Workaround: the model sometimes does not send closing think tags
        # which affects downstream applications. This is addressed by
        # optionally accumulating reasoning tokens and returning them as
        # content at the end of streaming.
        self._accumulated_reasoning = ""
        self._found_closing_tag = False

    def _maybe_swap_content(
            self, result: ReasoningParserResult) -> ReasoningParserResult:
        """When force_nonempty_content is set and content is empty, move
        reasoning_content into content so the response always has content.

        Whitespace-only content (e.g. a newline after the closing think tag) is
        treated as empty so the swap still runs (NVBug 6060281)."""
        content = result.content or ""
        if self._force_nonempty_content and not content.strip(
        ) and result.reasoning_content:
            return ReasoningParserResult(content=result.reasoning_content,
                                         reasoning_content="")
        return result

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        """End reasoning at the first closing marker or tool-call opener."""
        buffered = self._buffer + delta_text
        tool_idx = buffered.find(self._tool_call_start)
        end_idx = buffered.find(self.reasoning_end)
        if self.in_reasoning and tool_idx != -1 and (end_idx == -1
                                                     or tool_idx < end_idx):
            self._buffer = ""
            self.in_reasoning = False
            reasoning = buffered[:tool_idx]
            content = buffered[tool_idx:]
            if self._force_nonempty_content:
                self._found_closing_tag = True
                self._accumulated_reasoning = ""
            return ReasoningParserResult(content=content,
                                         reasoning_content=reasoning)

        pending = ""
        if self.in_reasoning and end_idx == -1 and tool_idx == -1:
            for size in range(
                    min(len(buffered),
                        len(self._tool_call_start) - 1), 0, -1):
                if buffered.endswith(self._tool_call_start[:size]):
                    pending = buffered[-size:]
                    self._buffer = ""
                    delta_text = buffered[:-size]
                    break
        was_in_reasoning = self.in_reasoning
        result = super().parse_delta(delta_text)
        self._buffer += pending
        if self._force_nonempty_content:
            if result.reasoning_content:
                self._accumulated_reasoning += result.reasoning_content
            if was_in_reasoning and not self.in_reasoning:
                self._found_closing_tag = True
                self._accumulated_reasoning = ""
        return result

    def finish(self) -> ReasoningParserResult:
        """Called when the stream ends.

        If no closing think tag was found and force_nonempty_content is
        set, returns the full accumulated reasoning as content so the
        response is never empty. If no closing tag was found and
        force_nonempty_content is not set, returns any remaining buffer
        as reasoning_content since we are still in reasoning mode.

        If the closing tag was already found (or reasoning was never
        entered), flushes any remaining buffer as content.

        A buffer holding exactly a complete tag is a delimiter rather than
        model output, so it is discarded."""
        remaining = self._buffer
        self._buffer = ""
        if remaining in (self.reasoning_start, self.reasoning_end):
            remaining = ""
        if self.in_reasoning and not self._found_closing_tag:
            if self._force_nonempty_content:
                all_content = self._accumulated_reasoning + remaining
                self._accumulated_reasoning = ""
                self.in_reasoning = False
                return ReasoningParserResult(content=all_content)
            self._accumulated_reasoning = ""
            self.in_reasoning = False
            if remaining:
                return ReasoningParserResult(reasoning_content=remaining)
            return ReasoningParserResult()
        if remaining:
            return ReasoningParserResult(content=remaining)
        return ReasoningParserResult()

    def parse(self, text: str) -> ReasoningParserResult:
        start = 0 if self.reasoning_at_start else text.find(
            self.reasoning_start)
        if start != -1:
            if not self.reasoning_at_start:
                start += len(self.reasoning_start)
            tool_idx = text.find(self._tool_call_start, start)
            end_idx = text.find(self.reasoning_end, start)
            if tool_idx != -1 and (end_idx == -1 or tool_idx < end_idx):
                return self._maybe_swap_content(
                    ReasoningParserResult(
                        content=text[tool_idx:],
                        reasoning_content=text[start:tool_idx]))
        return self._maybe_swap_content(super().parse(text))


@register_reasoning_parser("gemma4")
class Gemma4ReasoningParser(BaseReasoningParser):
    r"""Reasoning parser for Gemma 4.

    Gemma 4 emits reasoning inside a channel block delimited by the
    ``<|channel>`` and ``<channel|>`` special tokens, e.g.::

        <|channel>thought
        REASONING_CONTENT<channel|>VISIBLE_CONTENT

    When the chat template is rendered with ``enable_thinking=False``, the
    server prefills ``<|channel>thought\n<channel|>`` so the model emits
    content directly without a reasoning block. When ``enable_thinking=True``,
    the model decides when to open/close the channel and may emit multiple
    channel blocks interleaved with content.

    Because ``<|channel>`` / ``<channel|>`` are registered special tokens in
    the Gemma 4 tokenizer, callers must set ``skip_special_tokens=False`` (or
    use a tool parser with ``needs_raw_special_tokens=True``) to ensure the
    delimiters appear in the decoded text stream.
    """

    CHANNEL_OPEN = "<|channel>"
    CHANNEL_CLOSE = "<channel|>"

    def __init__(self,
                 *,
                 chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        super().__init__(chat_template_kwargs=chat_template_kwargs)
        self.in_reasoning = False
        self._buffer = ""

    def parse(self, text: str) -> ReasoningParserResult:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            open_idx = text.find(self.CHANNEL_OPEN, i)
            if open_idx == -1:
                content_parts.append(text[i:])
                break
            content_parts.append(text[i:open_idx])
            body_start = open_idx + len(self.CHANNEL_OPEN)
            close_idx = text.find(self.CHANNEL_CLOSE, body_start)
            if close_idx == -1:
                # Unterminated channel: remainder is reasoning.
                reasoning_parts.append(text[body_start:])
                i = n
                break
            reasoning_parts.append(text[body_start:close_idx])
            i = close_idx + len(self.CHANNEL_CLOSE)
        return ReasoningParserResult(
            content="".join(content_parts),
            reasoning_content="".join(reasoning_parts),
        )

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        self._buffer += delta_text
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        while True:
            if not self.in_reasoning:
                idx = self._buffer.find(self.CHANNEL_OPEN)
                if idx == -1:
                    hold = _trailing_partial_marker(self._buffer,
                                                    self.CHANNEL_OPEN)
                    emit_len = len(self._buffer) - hold
                    content_parts.append(self._buffer[:emit_len])
                    self._buffer = self._buffer[emit_len:]
                    break
                content_parts.append(self._buffer[:idx])
                self._buffer = self._buffer[idx + len(self.CHANNEL_OPEN):]
                self.in_reasoning = True
            else:
                idx = self._buffer.find(self.CHANNEL_CLOSE)
                if idx == -1:
                    hold = _trailing_partial_marker(self._buffer,
                                                    self.CHANNEL_CLOSE)
                    emit_len = len(self._buffer) - hold
                    reasoning_parts.append(self._buffer[:emit_len])
                    self._buffer = self._buffer[emit_len:]
                    break
                reasoning_parts.append(self._buffer[:idx])
                self._buffer = self._buffer[idx + len(self.CHANNEL_CLOSE):]
                self.in_reasoning = False
        return ReasoningParserResult(
            content="".join(content_parts),
            reasoning_content="".join(reasoning_parts),
        )

    def finish(self) -> ReasoningParserResult:
        remaining = self._buffer
        self._buffer = ""
        if not remaining:
            return ReasoningParserResult()
        if self.in_reasoning:
            return ReasoningParserResult(reasoning_content=remaining)
        return ReasoningParserResult(content=remaining)


# --- Inkling typed-content channel parser ------------------------------------
# Inkling frames model output as special-token-delimited typed blocks, e.g.:
#     <|content_thinking|>reasoning<|end_message|>
#     <|message_model|><|content_text|>visible answer<|end_message|>
#     <|content_model_end_sampling|>
# Only `<|content_text|>` runs are visible content; `<|content_thinking|>`
# runs are reasoning; message headers and end tokens are framing. Mirrors
# SGLang's `InklingDetector` (`--reasoning-parser inkling`) so trtllm-serve
# returns the same thinking-stripped `message.content`. The control-token
# alphabet is copied verbatim from SGLang's `INKLING_CONTROL_TOKENS`.
# The token alphabet lives in one module (inkling_tokens) so the tool parser
# cannot drift from this one; a token missing from either list silently leaks
# framing into user-visible output.
_INKLING_CONTENT_KINDS = {
    _INKLING_CONTENT_THINKING: "reasoning",
    _INKLING_CONTENT_TEXT: "content",
}
_INKLING_CONTROL_RE = re.compile("|".join(
    re.escape(t)
    for t in sorted(_INKLING_CONTROL_TOKENS, key=len, reverse=True)))


@register_reasoning_parser("inkling")
class InklingReasoningParser(BaseReasoningParser):
    """Reasoning parser for Inkling typed-content blocks.

    Faithful to SGLang's `InklingDetector`: `<|content_text|>` runs are
    visible content, `<|content_thinking|>` runs are reasoning, message
    headers are framing (dropped), and end tokens close the current block.
    Tool-invocation blocks route to content, matching SGLang. Text before any
    control token (or when no markers are present at all) is treated as visible
    content, so non-Inkling / already-stripped output passes through unchanged.

    A tool-invocation block keeps its framing -- header token, function name and
    content marker -- because in trtllm-serve the tool parser runs on THIS
    parser's content (`postprocess_handlers` applies reasoning first). Framing
    is the tool protocol: dropping it left the detector matching bare JSON and
    returning no calls at all, while the payload appeared as the assistant's
    visible answer. Measured end to end on the BF16 release: a `get_weather`
    request came back with `content` = `{"name":"get_weather",...}` and
    `tool_calls` = `[]`.

    A client that declares tools and configures no tool parser therefore sees
    the framed block rather than a bare payload. Neither is presentable, and the
    framed one at least says what it is.

    `needs_raw_special_tokens = True` makes the OpenAI server disable
    `skip_special_tokens` for requests using this parser; otherwise the
    `<|content_*|>` delimiters are stripped from the decoded text before this
    parser runs and reasoning cannot be separated from the visible answer.
    """

    needs_raw_special_tokens = True

    def __init__(self,
                 *,
                 chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        super().__init__(chat_template_kwargs=chat_template_kwargs)
        self._kind: Optional[str] = None
        self._buffer = ""
        # A header run is dropped unless the block it opens turns out to be a
        # tool invocation, and that is only known at the NEXT control token --
        # the function name sits between the two. So it is held, not emitted.
        self._header = ""

    def _emit(self, segment: str, content: list[str],
              reasoning: list[str]) -> None:
        if not segment:
            return
        # content / tool / None(between blocks or no marker) -> visible content;
        # reasoning -> reasoning; header -> held (see _header).
        if self._kind in ("content", "tool", None):
            content.append(segment)
        elif self._kind == "reasoning":
            reasoning.append(segment)
        elif self._kind == "header":
            self._header += segment

    def _consume(self, text: str, content: list[str],
                 reasoning: list[str]) -> None:
        pos = 0
        for m in _INKLING_CONTROL_RE.finditer(text):
            self._emit(text[pos:m.start()], content, reasoning)
            token = m.group(0)
            pos = m.end()
            if token == _INKLING_MESSAGE_MODEL:
                self._kind = "header"
                self._header = token
            elif token in _INKLING_TOOL_CONTENT_TOKENS:
                # The block is a tool invocation: replay its framing verbatim so
                # the tool parser downstream sees the protocol it matches on.
                content.append(self._header + token)
                self._header = ""
                self._kind = "tool"
            elif token in _INKLING_CONTENT_KINDS:
                self._header = ""
                self._kind = _INKLING_CONTENT_KINDS[token]
            else:
                # End tokens, message headers, and non-text content markers are
                # framing. They close the previous block and hold any text until
                # a visible content or tool-content marker opens a new block --
                # except an end token closing a tool block, which belongs to the
                # tool protocol and goes through with it. So the payloads of the
                # other content kinds (`<|content_xml|>`, `<|content_tool_error|>`,
                # `<|content_image|>`) are dropped; SGLang's `InklingDetector`
                # drops them too, after the message header that opens them.
                if self._kind == "tool":
                    content.append(token)
                self._header = ""
                self._kind = "header"
        self._emit(text[pos:], content, reasoning)

    def parse(self, text: str) -> ReasoningParserResult:
        self._kind = None
        self._buffer = ""
        self._header = ""
        content: list[str] = []
        reasoning: list[str] = []
        self._consume(text, content, reasoning)
        return ReasoningParserResult(content="".join(content),
                                     reasoning_content="".join(reasoning))

    @staticmethod
    def _partial_control_length(text: str) -> int:
        """Longest suffix of `text` that is a strict prefix of a control token.

        Held back during streaming so a control token split across deltas is not
        misclassified as visible content.
        """
        max_len = min(len(text), _INKLING_MAX_CONTROL_LEN - 1)
        for length in range(max_len, 0, -1):
            suffix = text[-length:]
            if any(
                    len(suffix) < len(tok) and tok.startswith(suffix)
                    for tok in _INKLING_CONTROL_TOKENS):
                return length
        return 0

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        text = self._buffer + delta_text
        hold = self._partial_control_length(text)
        if hold:
            self._buffer = text[-hold:]
            text = text[:-hold]
        else:
            self._buffer = ""
        content: list[str] = []
        reasoning: list[str] = []
        self._consume(text, content, reasoning)
        return ReasoningParserResult(content="".join(content),
                                     reasoning_content="".join(reasoning))

    def finish(self) -> ReasoningParserResult:
        remaining = self._buffer
        self._buffer = ""
        if not remaining:
            self._kind = None
            self._header = ""
            return ReasoningParserResult()
        content: list[str] = []
        reasoning: list[str] = []
        self._consume(remaining, content, reasoning)
        # Reset the block kind and any held header too, so reusing this
        # instance for a second stream does not route its first segment by the
        # previous stream's channel.
        self._kind = None
        self._header = ""
        return ReasoningParserResult(content="".join(content),
                                     reasoning_content="".join(reasoning))


@register_reasoning_parser("kimi_k2")
@register_reasoning_parser("kimi_k25", reasoning_at_start=True)
class KimiK2ReasoningParser(DeepSeekR1Parser):
    """Reasoning parser for Kimi-K2 and Kimi-K2.5 models.

    Extends DeepSeekR1Parser to support interleaved thinking where reasoning
    content may be implicitly ended by a tool call section. The model uses
    ``<think>...</think>`` tokens and may also start tool calls via
    ``<|tool_calls_section_begin|>`` without an explicit ``</think>`` tag.

    Supported patterns:

    * ``<think>reasoning</think>content`` – standard thinking
    * ``<think>reasoning<|tool_calls_section_begin|>...`` – interleaved
      thinking (reasoning interrupted by tool call)
    * ``content`` (no ``<think>``) – no reasoning

    For Kimi-K2.5, the chat template defaults to thinking mode (appends
    ``<think>`` to prompt). When ``thinking=False`` is passed via
    ``chat_template_kwargs``, the template appends ``<think></think>``
    instead, and the model output has no thinking tags — this parser
    dynamically adjusts ``reasoning_at_start`` accordingly.

    Adapted from:
    * vLLM ``vllm/reasoning/kimi_k2_reasoning_parser.py``
    * sglang ``sglang/srt/parser/reasoning_parser.py``
    """

    def __init__(self,
                 *,
                 reasoning_at_start: bool = False,
                 chat_template_kwargs: Optional[dict[str, Any]] = None) -> None:
        # For Kimi-K2.5: chat template defaults to thinking mode unless
        # thinking=False is explicitly passed. Override reasoning_at_start
        # based on the actual thinking state.
        if chat_template_kwargs is not None:
            thinking = chat_template_kwargs.get("thinking")
            if thinking is False:
                reasoning_at_start = False
        super().__init__(reasoning_at_start=reasoning_at_start,
                         chat_template_kwargs=chat_template_kwargs)
        self.tool_section_start = "<|tool_calls_section_begin|>"

    def parse(self, text: str) -> ReasoningParserResult:
        # Strip <think> tag if reasoning_at_start is False.
        if not self.reasoning_at_start:
            splits = text.partition(self.reasoning_start)
            if splits[1] == "":
                # No <think> tag found – entire text is content.
                return ReasoningParserResult(content=text)
            text = splits[2]

        # Find the earliest end marker: </think> or <|tool_calls_section_begin|>.
        end_idx = text.find(self.reasoning_end)
        tool_idx = text.find(self.tool_section_start)

        if end_idx != -1 and (tool_idx == -1 or end_idx <= tool_idx):
            # Standard </think> end.
            reasoning_content = text[:end_idx]
            content = text[end_idx + len(self.reasoning_end):]
        elif tool_idx != -1:
            # Implicit end: tool call section starts before any </think>.
            reasoning_content = text[:tool_idx]
            content = text[tool_idx:]
        else:
            # No end marker: the output stopped inside the reasoning block
            # (e.g. at max_tokens), so all of it is reasoning, as
            # `parse_delta` streams it. Instant mode (`thinking=False`) never
            # gets here, because `__init__` then sets `reasoning_at_start`
            # to False and an output without `<think>` returned above.
            reasoning_content = text
            content = ""

        return ReasoningParserResult(content=content,
                                     reasoning_content=reasoning_content)

    def _find_partial_tag_suffix(self, text: str) -> int:
        """Find trailing partial prefix of a special token at the end of text.

        Returns the index where the partial suffix starts, or -1 if none found.
        """
        last_lt = text.rfind("<")
        if last_lt != -1:
            suffix = text[last_lt:]
            if (self.reasoning_start.startswith(suffix)
                    or self.reasoning_end.startswith(suffix)
                    or self.tool_section_start.startswith(suffix)):
                return last_lt
        return -1

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        self._buffer += delta_text
        delta_text = self._buffer
        reasoning_content = None

        # Wait if the buffer is a prefix of any special token.
        if (self.reasoning_start.startswith(delta_text)
                or self.reasoning_end.startswith(delta_text)
                or self.tool_section_start.startswith(delta_text)):
            return ReasoningParserResult()

        if not self.in_reasoning:
            begin_idx = delta_text.find(self.reasoning_start)
            if begin_idx == -1:
                # No <think> found -- check for partial start-tag at end.
                partial_idx = self._find_partial_tag_suffix(delta_text)
                if partial_idx != -1:
                    self._buffer = delta_text[partial_idx:]
                    return ReasoningParserResult(
                        content=delta_text[:partial_idx])
                self._buffer = ""
                return ReasoningParserResult(content=delta_text)
            self.in_reasoning = True
            reasoning_content = delta_text[begin_idx +
                                           len(self.reasoning_start):]

        if self.in_reasoning:
            delta_text = (reasoning_content
                          if reasoning_content is not None else delta_text)

            # Find the earliest end marker.
            end_idx = delta_text.find(self.reasoning_end)
            tool_idx = delta_text.find(self.tool_section_start)

            if end_idx != -1 and (tool_idx == -1 or end_idx <= tool_idx):
                # Standard </think> end.
                reasoning_content = delta_text[:end_idx]
                content = delta_text[end_idx + len(self.reasoning_end):]
                self.in_reasoning = False
                # Check for partial special tag at end of content.
                partial_idx = self._find_partial_tag_suffix(content)
                if partial_idx != -1:
                    self._buffer = content[partial_idx:]
                    content = content[:partial_idx]
                else:
                    self._buffer = ""
                return ReasoningParserResult(
                    content=content, reasoning_content=reasoning_content)
            elif tool_idx != -1:
                # Implicit end via tool-call section start.
                reasoning_content = delta_text[:tool_idx]
                content = delta_text[tool_idx:]
                self.in_reasoning = False
                self._buffer = ""
                return ReasoningParserResult(
                    content=content, reasoning_content=reasoning_content)

            # No complete end marker - check for partial tag at end of buffer
            # (could be a prefix of </think> or <|tool_calls_section_begin|>).
            last_lt = delta_text.rfind("<")
            if last_lt != -1:
                suffix = delta_text[last_lt:]
                if (self.reasoning_end.startswith(suffix)
                        or self.tool_section_start.startswith(suffix)):
                    self._buffer = suffix
                    reasoning_content = delta_text[:last_lt]
                    return ReasoningParserResult(
                        reasoning_content=reasoning_content)

            self._buffer = ""
            reasoning_content = delta_text
            return ReasoningParserResult(reasoning_content=reasoning_content)

        raise RuntimeError(
            "Unreachable code reached in `KimiK2ReasoningParser.parse_delta`")


class _BufferedReasoningParser(BaseReasoningParser):
    """Parse a whole response by resetting, consuming it and flushing the buffered tail."""

    @abstractmethod
    def _reset(self) -> None:
        pass

    @abstractmethod
    def _feed(self, text: str) -> ReasoningParserResult:
        pass

    def parse(self, text: str) -> ReasoningParserResult:
        self._reset()
        result = self._feed(text)
        tail = self.finish()
        return ReasoningParserResult(
            content=result.content + tail.content,
            reasoning_content=result.reasoning_content + tail.reasoning_content,
        )

    def parse_delta(self, delta_text: str) -> ReasoningParserResult:
        return self._feed(delta_text)


@register_reasoning_parser("kimi_k3")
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


@register_reasoning_parser("beam_harmony_text")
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


@register_reasoning_parser("kimi_k31")
class KimiK31ReasoningParser(KimiK3ReasoningParser):
    """Kimi K3's parser; Kimi K3.1's chat template ends the generation prompt inside the think
    channel when thinking is on and inside the response channel when it is off, so the mode is
    read off the rendered prompt."""

    resolves_thinking_from_prompt = True
    reasoning_start = "<|open|>think<|sep|>"
    reasoning_end = "<|close|>think<|sep|>"

    @classmethod
    def resolve_unmarked_prompt(cls, tail: str) -> Optional[bool]:
        """A prompt that opens the response channel has thinking off."""
        return False if tail.endswith(cls.OPEN + "response" + cls.SEP) else None


# Model-specific parsers live in tensorrt_llm.llmapi.reasoning; importing a
# module runs its register_reasoning_parser decorators. It is imported by
# module rather than by name: a model module imported first imports this one,
# and a from-import would then ask the half-initialized model module for a
# class it has not defined yet. The classes are re-exported lazily below so
# callers can import every parser from this module.
_MODEL_REASONING_PARSERS = {
    "MistralLarge4ReasoningParser":
    "tensorrt_llm.llmapi.reasoning.mistral_large_4",
    "MuseSparkReasoningParser": "tensorrt_llm.llmapi.reasoning.musespark",
}
for _module in set(_MODEL_REASONING_PARSERS.values()):
    importlib.import_module(_module)


def __getattr__(name: str) -> Any:
    module = _MODEL_REASONING_PARSERS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module), name)
