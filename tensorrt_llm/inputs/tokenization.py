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
import re
import threading
import weakref
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

from .._utils import nvtx_range_debug
from .prefix_token_cache import BoundaryPrefixTokenCache, PrefixTokenCache, PrefixTokenCacheConfig

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast, ProcessorMixin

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


class MediaTokenizer:
    """Reuse rendered history after HF expands the media placeholders."""

    _VISION = "<|vision_start|>"
    _MESSAGE = "<|im_start|>"
    _QWEN = (_MESSAGE, _VISION, "<|vision_end|>")
    _GLM = (
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|observation|>",
        "<|begin_of_image|>",
        "<|end_of_image|>",
        "<|begin_of_video|>",
        "<|end_of_video|>",
    )

    def __init__(self, tokenizer: PreTrainedTokenizerFast, markers: tuple[str, ...]) -> None:
        self._glm = markers == self._GLM
        self._tokenizer = tokenizer
        # HF changes backend padding and truncation state for request options.
        # Keep the default encodes independent of concurrent overrides.
        self._plain = copy.deepcopy(tokenizer)
        config = PrefixTokenCacheConfig.from_env()
        self._min_chars = config.min_chars
        self._cache = BoundaryPrefixTokenCache(config, markers)

    @classmethod
    def install(cls, processor: ProcessorMixin) -> None:
        """Install the adapter only for supported processor and tokenizer contracts."""
        import transformers
        from tokenizers import pre_tokenizers
        from tokenizers.models import BPE
        from tokenizers.normalizers import NFC
        from tokenizers.processors import ByteLevel
        from transformers import (
            PreTrainedTokenizerFast,
            Qwen2_5_VLProcessor,
            Qwen2Tokenizer,
            Qwen2VLProcessor,
            Qwen3VLProcessor,
        )

        if type(processor) in (Qwen2VLProcessor, Qwen2_5_VLProcessor, Qwen3VLProcessor):
            markers = cls._QWEN
        elif type(processor) is getattr(transformers, "Glm5NextProcessor", None):
            markers = cls._GLM
        else:
            return
        tokenizer = processor.tokenizer
        # A subclass can override encoding without changing its backend.
        if (
            type(tokenizer) not in (Qwen2Tokenizer, PreTrainedTokenizerFast)
            or not tokenizer.is_fast
        ):
            return
        backend = tokenizer.backend_tokenizer
        pre = backend.pre_tokenizer
        parts = tuple(pre) if isinstance(pre, pre_tokenizers.Sequence) else ()
        post = backend.post_processor
        if (
            not isinstance(backend.model, BPE)
            or backend.model.dropout is not None
            or (backend.normalizer is not None and not isinstance(backend.normalizer, NFC))
            or len(parts) != 2
            or not isinstance(parts[0], pre_tokenizers.Split)
            or not isinstance(parts[1], pre_tokenizers.ByteLevel)
            or parts[1].add_prefix_space
            or (post is not None and not isinstance(post, ByteLevel))
            or tokenizer.num_special_tokens_to_add() != 0
            or tokenizer.pad_token_id is None
            or tokenizer.add_prefix_space
            or tokenizer.split_special_tokens
            or tokenizer.model_input_names != ["input_ids", "attention_mask"]
        ):
            return
        # A marker cannot overlap another added token. Plain tokens such as
        # GLM's [gMASK] cannot cross either bracket of a marker.
        added = tokenizer.added_tokens_decoder.values()
        if any(
            t.normalized
            or t.single_word
            or t.lstrip
            or t.rstrip
            or not re.fullmatch(r"<[^<>]+>|[^<>]+", t.content)
            for t in added
        ):
            return
        if set(markers) <= {t.content for t in added}:
            processor.tokenizer = cls(tokenizer, markers)

    def __reduce__(self) -> tuple:
        """Rebuild copies with a private tokenizer and an empty cache."""
        return type(self), (self._tokenizer, self._GLM if self._glm else self._QWEN)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tokenizer, name)

    def __repr__(self) -> str:
        return repr(self._tokenizer)

    def __len__(self) -> int:
        return len(self._tokenizer)

    def __call__(self, /, *args: Any, **kwargs: Any) -> Any:
        # Check the merged HF options, including the checkpoint defaults.
        text = args[0] if len(args) == 1 else None
        if isinstance(text, list) and len(text) == 1 and isinstance(text[0], str):
            prompt = text[0]
            if self._glm:
                if (
                    len(prompt) >= self._min_chars
                    and kwargs.get("padding") is False
                    and kwargs.get("return_token_type_ids") is False
                    and isinstance(kwargs.get("padding_side"), str)
                    and kwargs["padding_side"] == "left"
                    and isinstance(kwargs.get("return_tensors"), str)
                    and kwargs["return_tensors"] == "pt"
                    and len(kwargs) == 4
                ):
                    from transformers import BatchEncoding

                    return BatchEncoding(self._encode(prompt), tensor_type="pt")
            elif (
                kwargs.get("padding") is True
                and kwargs.get("return_token_type_ids", False) is False
                and kwargs.get("return_tensors") is None
                and kwargs.keys() <= {"padding", "return_token_type_ids", "return_tensors"}
            ):
                vision = prompt.rfind(self._VISION)
                message = prompt.rfind(self._MESSAGE)
                if vision >= 0 and max(vision, message) >= self._min_chars:
                    return self._encode(prompt)
        return self._tokenizer(*args, **kwargs)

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
