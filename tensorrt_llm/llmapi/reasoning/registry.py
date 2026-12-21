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

import inspect
import json
from collections.abc import Callable, Iterable, KeysView
from functools import cache
from pathlib import Path
from typing import Any, Optional, TypeVar

from tensorrt_llm.llmapi._name_registry import NameRegistry, Resolver

from .base import BaseReasoningParser
from .resolvers import AutoReasoningParserResult

_BUILTIN_MODULES = (
    "tensorrt_llm.llmapi.reasoning.deepseek_r1",
    "tensorrt_llm.llmapi.reasoning.glm",
    "tensorrt_llm.llmapi.reasoning.qwen4",
    "tensorrt_llm.llmapi.reasoning.qwen3_5",
    "tensorrt_llm.llmapi.reasoning.deepseek_v4",
    "tensorrt_llm.llmapi.reasoning.deepseek_v41",
    "tensorrt_llm.llmapi.reasoning.poolside_v1",
    "tensorrt_llm.llmapi.reasoning.minimax_m3",
    "tensorrt_llm.llmapi.reasoning.nemotron_v3",
    "tensorrt_llm.llmapi.reasoning.gemma4",
    "tensorrt_llm.llmapi.reasoning.kimi_k2",
    "tensorrt_llm.llmapi.reasoning.kimi_k3",
    "tensorrt_llm.llmapi.reasoning.beam_harmony_text",
    "tensorrt_llm.llmapi.reasoning.kimi_k31",
    "tensorrt_llm.llmapi.reasoning.mistral_large_4",
    "tensorrt_llm.llmapi.reasoning.musespark",
    "tensorrt_llm.llmapi.reasoning.inkling",
    "tensorrt_llm.llmapi.reasoning.ergo",
)
_Format = dict[str, Any]
_FormatBuilder = Callable[[_Format, _Format | None], _Format | None]
_Parser = TypeVar("_Parser", bound=BaseReasoningParser)
_Entry = tuple[type[BaseReasoningParser], dict[str, Any]]
REASONING_PARSERS = NameRegistry[_Entry](
    "reasoning parser",
    builtin_package=__package__,
    builtin_modules=_BUILTIN_MODULES,
)
MODEL_TYPE_TO_REASONING_PARSER = REASONING_PARSERS.model_type_names

# Enough of the rendered prompt's tail to hold a prefilled marker and any
# trailing whitespace, without copying a prompt that may be very long.
_PROMPT_TAIL_CHARS = 64

_UNSET: Any = object()


def register_reasoning_parser(
        *keys: str,
        model_types: Iterable[str] = _UNSET,
        resolver: Resolver | None = _UNSET,
        **default_kwargs: Any) -> Callable[[type[_Parser]], type[_Parser]]:
    """Decorator that registers a BaseReasoningParser under one or more keys.

    Model types select the first key, optionally through a resolver.
    Any extra keyword arguments are stored as defaults and forwarded to
    the parser constructor at creation time.

    Usage::

        @register_reasoning_parser("my-model", reasoning_at_start=True)
        class MyParser(BaseReasoningParser):
            ...
    """

    def decorator(parser_cls: type[_Parser]) -> type[_Parser]:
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
        ctor_kwargs = dict(default_kwargs)
        sig_params = inspect.signature(parser_cls.__init__).parameters
        init_params = {
            name: param
            for name, param in sig_params.items()
            if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                              inspect.Parameter.KEYWORD_ONLY)
        }
        has_var_kw = any(param.kind is inspect.Parameter.VAR_KEYWORD
                         for param in sig_params.values())
        reg_model_types: tuple[str, ...]
        if model_types is _UNSET:
            reg_model_types = ()
        elif "model_types" in init_params or (has_var_kw and (isinstance(
                model_types,
            (str, bytes)) or not isinstance(model_types, Iterable))):
            ctor_kwargs["model_types"] = model_types
            reg_model_types = ()
        else:
            reg_model_types = tuple(model_types)
        resolver_param = init_params.get("resolver")
        resolver_required = (resolver_param is not None and
                             resolver_param.default is inspect.Parameter.empty)
        reg_resolver: Resolver | None
        if resolver is _UNSET:
            reg_resolver = None
        elif (resolver_required
              or (resolver is not None and not callable(resolver) and
                  (resolver_param is not None or has_var_kw))
              or (not reg_model_types and
                  (resolver_param is not None or has_var_kw))):
            ctor_kwargs["resolver"] = resolver
            reg_resolver = None
        else:
            reg_resolver = resolver
        for index, key in enumerate(keys):
            REASONING_PARSERS.register(
                key.lower(), (parser_cls, ctor_kwargs),
                origin=f"{parser_cls.__module__}.{parser_cls.__qualname__}",
                model_types=reg_model_types if index == 0 else (),
                resolver=reg_resolver)
        return parser_cls

    return decorator


@cache
def _accepts_ignore_eos(parser_cls: type[BaseReasoningParser]) -> bool:
    parameters = inspect.signature(parser_cls.__init__).parameters
    param = parameters.get("ignore_eos")
    if param is not None and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY):
        return True
    # An overriding **kwargs constructor may forward to a stricter parent.
    # It must opt in on its own class rather than inherit the flag.
    return bool(vars(parser_cls).get("accepts_ignore_eos")) and any(
        param.kind is inspect.Parameter.VAR_KEYWORD
        for param in parameters.values())


class ReasoningParserFactory:
    _parsers = REASONING_PARSERS.table

    @classmethod
    def create_reasoning_parser(
        cls,
        reasoning_parser: str,
        chat_template_kwargs: Optional[dict[str, Any]] = None,
        *,
        ignore_eos: Optional[bool] = None,
    ) -> "BaseReasoningParser":
        REASONING_PARSERS.load_builtins()
        key = reasoning_parser.lower()
        try:
            parser_cls, default_kwargs = cls._parsers[key]
        except KeyError as e:
            raise ValueError(
                f"Invalid reasoning parser: {reasoning_parser}\n"
                f"Supported parsers: {list(cls._parsers.keys())}") from e
        if (ignore_eos is not None
                and getattr(parser_cls, "accepts_ignore_eos", False)
                and _accepts_ignore_eos(parser_cls)):
            default_kwargs = {**default_kwargs, "ignore_eos": ignore_eos}
        return parser_cls(chat_template_kwargs=chat_template_kwargs,
                          **default_kwargs)

    @classmethod
    def resolves_thinking_from_prompt(cls, reasoning_parser: str) -> bool:
        """Whether this parser selects its mode from the rendered prompt."""
        entry = REASONING_PARSERS.get(reasoning_parser.lower())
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
        entry = REASONING_PARSERS.get(reasoning_parser.lower())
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
        REASONING_PARSERS.load_builtins()
        return cls._parsers.keys()

    @classmethod
    def compacts_special_tokens(cls, reasoning_parser: str) -> bool:
        """See ``BaseReasoningParser.compact_special_tokens``."""
        entry = REASONING_PARSERS.get(reasoning_parser.lower())
        return bool(entry) and entry[0].compact_special_tokens

    @classmethod
    def needs_raw_special_tokens(cls, reasoning_parser: str) -> bool:
        """Whether the registered parser must see special tokens.

        See ``BaseReasoningParser.needs_raw_special_tokens``.
        """
        entry = REASONING_PARSERS.get(reasoning_parser.lower())
        return bool(entry
                    and getattr(entry[0], "needs_raw_special_tokens", False))

    @classmethod
    def omits_chat_eos(cls, reasoning_parser: str) -> bool:
        """Whether the registered parser omits terminal tokenizer EOS.

        See ``BaseReasoningParser.omit_chat_eos``.
        """
        entry = REASONING_PARSERS.get(reasoning_parser.lower())
        return bool(entry and getattr(entry[0], "omit_chat_eos", False))

    @classmethod
    def thinking_bad_words(cls, reasoning_parser: str) -> tuple[str, ...]:
        """See ``BaseReasoningParser.thinking_bad_words``."""
        entry = REASONING_PARSERS.get(reasoning_parser.lower())
        return tuple(entry[0].thinking_bad_words) if entry else ()

    @classmethod
    def structured_output_format(cls, reasoning_parser: str) -> _FormatBuilder:
        """Build a parser only for requests that need a structural tag."""

        def build(content: _Format,
                  chat_template_kwargs: _Format | None) -> _Format | None:
            kwargs = chat_template_kwargs if isinstance(chat_template_kwargs,
                                                        dict) else None
            parser = cls.create_reasoning_parser(reasoning_parser,
                                                 chat_template_kwargs=kwargs)
            return parser.structured_output_format(content,
                                                   chat_template_kwargs)

        return build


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
    selection = REASONING_PARSERS.resolve_selection(model_type, model)
    if isinstance(selection, AutoReasoningParserResult):
        return selection
    return AutoReasoningParserResult(selection.parser)


def resolve_auto_reasoning_parser(model: str) -> Optional[str]:
    """Return the reasoning parser key that 'auto' selects, or None.

    None covers both "no parser needed" and "cannot detect"; use
    ``detect_auto_reasoning_parser`` to tell them apart.
    """
    return detect_auto_reasoning_parser(model).parser
