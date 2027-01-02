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
"""The single text-tokenization step used wherever a rendered prompt becomes ids.

``DefaultInputProcessor`` (the engine side) and the serving-layer prompt
preparation (``tensorrt_llm.serve.render``) both call :func:`tokenize_prompt`, so
a prompt tokenizes to the same ids no matter which of them produced it.
"""

from __future__ import annotations

import copy
import itertools
import operator
import re
import threading
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, List, Mapping, Optional, Tuple, overload

import numpy as np
import torch
from transformers import (
    BatchEncoding,
    PreTrainedTokenizer,
    PreTrainedTokenizerBase,
    PreTrainedTokenizerFast,
)

from .._utils import nvtx_range_debug
from ..logger import logger
from ..tokenizer.tokenizer import TransformersTokenizer
from .prefix_token_cache import BoundaryPrefixTokenCache, PrefixTokenCache, PrefixTokenCacheConfig

if TYPE_CHECKING:
    from transformers import ProcessorMixin

__all__ = ["TIKTOKEN_ALLOWED_SPECIAL_TOKENS", "MediaTokenizer", "tokenize_prompt"]

# Special tokens a tiktoken-backed tokenizer must be told to allow in text.
TIKTOKEN_ALLOWED_SPECIAL_TOKENS = {
    "<|startoftext|>",
    "<|endoftext|>",
    "<|reserved_200000|>",
    "<|reserved_200001|>",
    "<|return|>",
    "<|constrain|>",
    "<|reserved_200004|>",
    "<|channel|>",
    "<|start|>",
    "<|end|>",
    "<|message|>",
    "<|reserved_200009|>",
    "<|reserved_200010|>",
    "<|reserved_200011|>",
    "<|call|>",
    "<|reserved_200013|>",
}


class MediaTokenizer(ABC):
    """Reuse rendered history after HF expands the media placeholders."""

    _markers: tuple[str, ...]
    _media_markers: tuple[str, ...] = ()
    _added_vocab_pattern = r"<[^<>]+>|[^<>]+"

    def __init__(self, tokenizer: PreTrainedTokenizerFast) -> None:
        self._tokenizer = tokenizer
        # HF changes backend padding and truncation state for request options.
        # Keep the default encodes independent of concurrent overrides.
        self._plain = copy.deepcopy(tokenizer)
        config = PrefixTokenCacheConfig.from_env()
        self._min_chars = config.min_chars
        self._cache = BoundaryPrefixTokenCache(config, self._markers)
        self._decline_lock = threading.Lock()
        self._warned = False
        self._pending_padding_side: str | None = None

    @staticmethod
    @abstractmethod
    def _supports(processor: ProcessorMixin) -> bool:
        """Check the exact processor and tokenizer classes before inspecting the backend."""

    @abstractmethod
    def _try_encode(self, prompt: str, kwargs: dict[str, Any]) -> Mapping[str, Any] | None:
        """Return the cached encoding or None to use the original tokenizer call."""

    @staticmethod
    def _supports_normalized(content: str) -> bool:
        """Accept a normalized added token only if it preserves all segment boundaries."""
        return False

    @staticmethod
    def _supports_backend(tokenizer: PreTrainedTokenizerFast) -> bool:
        from tokenizers import pre_tokenizers
        from tokenizers.normalizers import NFC

        backend = tokenizer.backend_tokenizer
        pre = backend.pre_tokenizer
        parts = tuple(pre) if isinstance(pre, pre_tokenizers.Sequence) else ()
        return (
            (backend.normalizer is None or isinstance(backend.normalizer, NFC))
            and len(parts) == 2
            and isinstance(parts[0], pre_tokenizers.Split)
            and isinstance(parts[1], pre_tokenizers.ByteLevel)
            and not parts[1].add_prefix_space
        )

    @staticmethod
    def _supports_output(tokenizer: PreTrainedTokenizerFast) -> bool:
        from tokenizers.processors import ByteLevel

        post = tokenizer.backend_tokenizer.post_processor
        return (
            (post is None or isinstance(post, ByteLevel))
            and tokenizer.num_special_tokens_to_add() == 0
            and tokenizer.pad_token_id is not None
        )

    @classmethod
    def install(cls, processor: ProcessorMixin) -> str | None:
        """Install the adapter or return the reason for keeping the original tokenizer."""
        from tokenizers.models import BPE

        if not cls._supports(processor):
            return "unsupported processor or tokenizer class"
        # ProcessorMixin installs its modality-specific attributes at runtime.
        tokenizer: PreTrainedTokenizerFast = getattr(processor, "tokenizer")
        if not tokenizer.is_fast:
            return "the tokenizer has no fast backend"
        backend = tokenizer.backend_tokenizer
        if not isinstance(backend.model, BPE) or backend.model.dropout is not None:
            return "the adapter requires BPE without dropout"
        if not cls._supports_backend(tokenizer):
            return "unsupported normalizer or pre-tokenizer"
        if not cls._supports_output(tokenizer):
            return "unsupported post-processor or padding configuration"
        if tokenizer.add_prefix_space or tokenizer.split_special_tokens:
            return "add_prefix_space or split_special_tokens is enabled"
        if tokenizer.model_input_names != ["input_ids", "attention_mask"]:
            return "unexpected tokenizer output fields"
        added = tokenizer.added_tokens_decoder.values()
        for token in added:
            if token.normalized and not cls._supports_normalized(token.content):
                return f"added token {token.content!r} requires normalization"
            if token.single_word or token.lstrip or token.rstrip:
                return f"added token {token.content!r} depends on adjacent text"
            if not re.fullmatch(cls._added_vocab_pattern, token.content):
                return f"unsupported added token {token.content!r}"
        contents = {token.content for token in added}
        if not cls._markers or not set(cls._markers) <= contents:
            return "the tokenizer lacks a required segment marker"

        adapter = cls(tokenizer)
        for marker in adapter._markers:
            # Both scans consume an earlier marker first. A different added token
            # can hide a marker by starting earlier or matching a longer string.
            prefixes = tuple(marker[:i] for i in range(1, len(marker)))
            for content in contents:
                if content == marker:
                    continue
                if marker in content or (
                    content not in adapter._markers and content[1:].endswith(prefixes)
                ):
                    return f"added token {content!r} overlaps marker {marker!r}"
        setattr(processor, "tokenizer", adapter)
        return None

    def __reduce__(self) -> tuple:
        """Rebuild copies with a private tokenizer and an empty cache."""
        return type(self), (self._tokenizer,)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tokenizer, name)

    def __repr__(self) -> str:
        return repr(self._tokenizer)

    def __len__(self) -> int:
        return len(self._tokenizer)

    def __call__(self, /, *args: Any, **kwargs: Any) -> Any:
        # Check the merged HF options, including the checkpoint defaults.
        text = args[0] if len(args) == 1 and "text" not in kwargs else None
        if not args:
            text = kwargs.get("text")
        if isinstance(text, list) and len(text) == 1 and isinstance(text[0], str):
            result = self._try_encode(text[0], kwargs)
            if result is not None:
                if kwargs.get("padding") is True:
                    self._pending_padding_side = kwargs.get(
                        "padding_side", self._tokenizer.padding_side
                    )
                return result
        self._warn_declined(args[0] if args else text, kwargs)
        # HF validates a padding direction only when it changes. Restore the last
        # cached call's setting here so misses never mutate a concurrent encode.
        if self._pending_padding_side is not None:
            from transformers.tokenization_utils_base import PaddingStrategy, TruncationStrategy

            self._tokenizer.set_truncation_and_padding(
                padding_strategy=PaddingStrategy.LONGEST,
                truncation_strategy=TruncationStrategy.DO_NOT_TRUNCATE,
                max_length=None,
                stride=0,
                pad_to_multiple_of=None,
                padding_side=self._pending_padding_side,
            )
            self._pending_padding_side = None
        return self._tokenizer(*args, **kwargs)

    def _has_cacheable_prefix(self, prompt: str) -> bool:
        return len(prompt) >= self._min_chars

    def _warn_declined(self, text: object, kwargs: dict[str, Any]) -> None:
        if self._warned:
            return
        prompts = text if isinstance(text, (list, tuple)) else (text,)
        if any(
            marker in prompt
            for prompt in prompts
            if isinstance(prompt, str) and self._has_cacheable_prefix(prompt)
            for marker in self._media_markers
        ):
            with self._decline_lock:
                if not self._warned:
                    self._warned = True
                    logger.warning(
                        f"Media token cache declined a call in {type(self).__name__} "
                        f"with options {sorted(kwargs)}. Using the original tokenizer."
                    )

    def _encode(self, prompt: str) -> dict[str, list[list[int]]]:
        # Padding to the longest sequence adds nothing to a singleton.
        ids = self._cache.encode(self._plain, prompt)
        return {"input_ids": [ids], "attention_mask": [[1] * len(ids)]}


# A fast tokenizer changes its own state to truncate (``enable_truncation``) and a later plain
# call resets it, which fails with "Already borrowed" when another thread is encoding. Truncating
# encodes therefore run on a private copy of the tokenizer, one at a time, so the shared
# tokenizer is never modified.
_TRUNCATING_COPIES: "weakref.WeakKeyDictionary[Any, Tuple[Any, threading.Lock]]" = (
    weakref.WeakKeyDictionary()
)
_TRUNCATING_COPIES_LOCK = threading.Lock()


def _truncating_copy(tokenizer: Any) -> Optional[Tuple[Any, threading.Lock]]:
    """The private copy and its lock for a fast tokenizer, ``None`` for any other kind."""
    if not hasattr(getattr(tokenizer, "tokenizer", tokenizer), "backend_tokenizer"):
        return None
    with _TRUNCATING_COPIES_LOCK:
        private = _TRUNCATING_COPIES.get(tokenizer)
        if private is None:
            private = _TRUNCATING_COPIES[tokenizer] = (copy.deepcopy(tokenizer), threading.Lock())
    return private


def _token_id_array(ids: list | np.ndarray | torch.Tensor) -> list | np.ndarray | torch.Tensor:
    """Pack int64 lists. Leave other values and conversion errors to Torch."""
    if type(ids) is not list or not ids:
        return ids
    try:
        array = np.asarray(ids)
    except (TypeError, ValueError, OverflowError):
        return ids
    return array if array.dtype == np.int64 else ids


_WRAPPER_METHODS = (TransformersTokenizer.__call__, TransformersTokenizer.encode)
_FAST_METHODS = (PreTrainedTokenizerFast.encode, PreTrainedTokenizerFast._encode_plus)
_PYTHON_METHODS = (
    PreTrainedTokenizer._encode_plus,
    PreTrainedTokenizer.prepare_for_model,
    PreTrainedTokenizer.pad,
)
_TOKENIZER_CALL = PreTrainedTokenizerBase.__call__
_TOKENIZER_OPTIONS = {"return_tensors", "add_special_tokens", "padding", "truncation", "max_length"}


def _can_defer_tokenization(tokenizer: object) -> bool:
    """Require the original Transformers methods that receive tensor options."""
    if type(tokenizer) is TransformersTokenizer:
        if {"__call__", "encode"}.intersection(vars(tokenizer)) or (
            type(tokenizer).__call__,
            type(tokenizer).encode,
        ) != _WRAPPER_METHODS:
            return False
        tokenizer = tokenizer.tokenizer
    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        return False
    cls = type(tokenizer)
    methods = {"__call__", "encode", "_encode_plus", "prepare_for_model", "pad"}
    if cls.__call__ is not _TOKENIZER_CALL or not methods.isdisjoint(vars(tokenizer)):
        return False
    if tokenizer.is_fast:
        return (
            isinstance(tokenizer, PreTrainedTokenizerFast)
            and (cls.encode, cls._encode_plus) == _FAST_METHODS
        )
    # Python tokenizers can customize encode without changing the call path.
    return (
        isinstance(tokenizer, PreTrainedTokenizer)
        and (cls._encode_plus, type(tokenizer).prepare_for_model, cls.pad) == _PYTHON_METHODS
    )


def _tokenize_ids(
    tokenizer: Callable[..., BatchEncoding], text: str, *, int32: bool = False
) -> list[int]:
    """Keep a single prompt as a list when its IDs fit the requested type.

    Args:
        tokenizer: A tokenizer or its TransformersTokenizer wrapper.
        text: The rendered prompt.
        int32: Apply the original int32 cast if an ID exceeds its range.

    Returns:
        The first row of token IDs.
    """
    if (
        type(text) is str
        and text
        and torch.get_default_device().type == "cpu"
        and _can_defer_tokenization(tokenizer)
    ):
        ids = tokenizer(text, return_tensors=None).input_ids
        limit = 2**31 if int32 else 2**63
        # NumPy can infer int64 for mixed lists that contain bool or NumPy scalars.
        if (
            type(ids) is list
            and all(map(operator.is_, map(type, ids), itertools.repeat(int)))
            and (not ids or (-limit <= min(ids) and max(ids) < limit))
        ):
            return ids
    encoded = tokenizer(text, return_tensors="pt")
    row = (encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids)[0]
    return (row.to(torch.int32) if int32 else row).tolist()


@overload
def _tokenize_text(
    tokenize: Callable[..., list[int]], text: str, **kwargs: Any
) -> torch.Tensor: ...


@overload
def _tokenize_text(
    tokenize: Callable[..., BatchEncoding], text: str | list[str], **kwargs: Any
) -> BatchEncoding: ...


def _tokenize_text(
    tokenize: Callable, text: str | list[str], **kwargs: Any
) -> BatchEncoding | torch.Tensor:
    """Pack one CPU prompt. Forward unsupported options and overrides unchanged.

    Args:
        tokenize: A tokenizer or its bound encode method.
        text: One prompt or a batch of one prompt.
        **kwargs: Tokenizer options including return_tensors="pt".

    Returns:
        A BatchEncoding for a tokenizer or a tensor for encode.
    """
    owner = getattr(tokenize, "__self__", tokenize)
    prompt = text[0] if type(text) is list and len(text) == 1 else text
    if (
        type(prompt) is not str
        or not prompt
        or kwargs.get("return_tensors") != "pt"
        or not kwargs.keys() <= _TOKENIZER_OPTIONS
        or torch.get_default_device().type != "cpu"
        or not _can_defer_tokenization(owner)
    ):
        return tokenize(text, **kwargs)

    fast = (owner.tokenizer if type(owner) is TransformersTokenizer else owner).is_fast
    if tokenize is not owner:
        encode = _WRAPPER_METHODS[1] if type(owner) is TransformersTokenizer else _FAST_METHODS[0]
        if not fast or getattr(tokenize, "__func__", None) is not encode:
            return tokenize(text, **kwargs)

    options = {**kwargs, "return_tensors": None}
    private = _truncating_copy(owner) if kwargs.get("truncation") and tokenize is owner else None
    if private is None:
        encoded = tokenize(text, **options)
    else:
        tokenizer, lock = private
        with lock:
            encoded = tokenizer(text, **options)

    # A string loses its batch axis without a tensor request. Empty fields
    # need the original converter to preserve the stride of the empty row.
    if isinstance(encoded, list):
        batch = [encoded] if type(text) is str else encoded
        if not batch or not batch[0]:
            return tokenize(text, **kwargs)
        return torch.from_numpy(np.asarray(batch, dtype=np.int64))
    for key, values in encoded.items():
        batch = [values] if type(text) is str else values
        if not batch or not batch[0]:
            return tokenize(text, **kwargs)
        array = np.asarray(batch, dtype=np.int64) if fast else _token_id_array(batch)
        if not isinstance(array, np.ndarray):
            return tokenize(text, **kwargs)
        encoded[key] = torch.from_numpy(array)
    return encoded


def _encode(tokenizer: Any, prompt: str, add_special_tokens: bool, kwargs: dict) -> List[int]:
    try:
        return tokenizer.encode(prompt, add_special_tokens=add_special_tokens, **kwargs)
    except TypeError as error:
        # A tiktoken ``Encoding`` rejects ``add_special_tokens``; it neither adds special tokens
        # nor truncates, and only needs the special tokens the prompt contains to be allowed.
        # Any other ``TypeError`` is an error inside an ordinary tokenizer's encode (a bad
        # option, say) and is reported as it is, not retried with the options dropped.
        if "add_special_tokens" not in str(error):
            raise
        return tokenizer.encode(prompt, allowed_special=TIKTOKEN_ALLOWED_SPECIAL_TOKENS)


def prompt_id_limit(limit: int | None, disaggregated_params: Any) -> int | None:
    """Only aggregate requests without fixed media positions can drop prompt IDs."""
    if (
        limit is not None
        and disaggregated_params is not None
        and (
            disaggregated_params.request_type != "context_and_generation"
            or disaggregated_params.multimodal_positions is not None
        )
    ):
        return None
    return limit


def tokenize_prompt(
    tokenizer: Any,
    prompt: str,
    *,
    add_special_tokens: bool,
    truncate_prompt_tokens: Optional[int] = None,
    prefix_token_cache: Optional[PrefixTokenCache] = None,
) -> List[int]:
    """Tokenize ``prompt`` the way the engine does for a text prompt.

    Args:
        tokenizer: The model tokenizer.
        prompt: The rendered prompt text.
        add_special_tokens: Whether the tokenizer adds its own special tokens
            (BOS/EOS and the like) on top of what the text already contains.
        truncate_prompt_tokens: Keep at most this many tokens, or ``None``.
        prefix_token_cache: Optional prefix cache. It is consulted only when the
            tokenizer would be called exactly as the cache calls it: no special
            tokens added and no truncation.
    """
    if tokenizer is None:
        raise ValueError("tokenizer is required to tokenize string prompt")
    if prefix_token_cache is not None and not add_special_tokens and truncate_prompt_tokens is None:
        with nvtx_range_debug("tokenize prompt"), nvtx_range_debug("prefix cache"):
            return prefix_token_cache.encode(tokenizer, prompt)
    kwargs = {}
    private = None
    if truncate_prompt_tokens is not None:
        kwargs = dict(truncation=True, max_length=truncate_prompt_tokens)
        private = _truncating_copy(tokenizer)
    with nvtx_range_debug("tokenize prompt"):
        if private is not None:
            private_tokenizer, lock = private
            with lock:
                return _encode(private_tokenizer, prompt, add_special_tokens, kwargs)
        return _encode(tokenizer, prompt, add_special_tokens, kwargs)
