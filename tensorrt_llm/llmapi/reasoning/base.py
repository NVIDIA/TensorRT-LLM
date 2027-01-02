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

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Optional


@dataclass
class ReasoningParserResult:
    content: str = ""
    reasoning_content: str = ""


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
    # Omit a terminal tokenizer EOS token from decoded text when this parser
    # disables ``skip_special_tokens`` and does not strip EOS in text parsing.
    omit_chat_eos: ClassVar[bool] = False
    # Pass the request's ignore_eos setting only to parsers that accept it.
    accepts_ignore_eos: ClassVar[bool] = False
    # Token sequences the model must not write at the reasoning block the
    # prompt opens, as text the tokenizer encodes: the last token of an entry
    # is banned where the tokens before it end the sequence, the prompt
    # included. The chat endpoint adds them to a request's bad words where the
    # deployment applies bad words on the device (``add_thinking_bad_words``).
    thinking_bad_words: ClassVar[tuple[str, ...]] = ()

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

    @classmethod
    def validate_tools(cls, tools: list[Any] | None) -> None:
        """Raise ValueError if the parser does not support the requested tools."""

    def structured_output_format(
        self, content: dict[str, Any],
        chat_template_kwargs: Optional[dict[str,
                                            Any]]) -> Optional[dict[str, Any]]:
        """Place the constraint after reasoning. None applies raw grammar from the first token."""
        kwargs = chat_template_kwargs if isinstance(chat_template_kwargs,
                                                    dict) else None
        vals = ((kwargs or {}).get("thinking"), (kwargs
                                                 or {}).get("enable_thinking"))
        starts_in_reasoning = getattr(self, "reasoning_at_start", True)
        if isinstance(getattr(self, "_parser", None), IdentityReasoningParser):
            starts_in_reasoning = False
        if (any(v is False for v in vals) and not any(v is True for v in vals)
                and not starts_in_reasoning):
            return None
        return self._reasoning_sequence(content)

    def _reasoning_sequence(self,
                            content: dict[str, Any],
                            *,
                            prefilled: bool = False) -> dict[str, Any]:
        """Constrain content after a reasoning block, omitting a prefilled opener."""
        return {
            "type":
            "sequence",
            "elements": [
                {
                    "type": "tag",
                    "begin": "" if prefilled else self.reasoning_start,
                    "content": {
                        "type": "any_text"
                    },
                    "end": self.reasoning_end,
                },
                content,
            ],
        }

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
