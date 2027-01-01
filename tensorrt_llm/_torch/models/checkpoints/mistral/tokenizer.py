# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import hashlib
import inspect
import json
import threading
from array import array
from collections import OrderedDict
from collections.abc import Callable, Sequence
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
from mistral_common.protocol.instruct.chunk import ImageChunk, ImageURLChunk
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy, SpecialTokens
from mistral_common.tokens.tokenizers.image import ImageEncoder, ImageEncoding, image_from_chunk
from mistral_common.tokens.tokenizers.sentencepiece import SentencePieceTokenizer
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
from packaging.version import InvalidVersion, Version
from PIL import Image
from transformers.tokenization_mistral_common import (
    MistralCommonTokenizer as TransformersMistralTokenizer,
)

from tensorrt_llm.llmapi.tokenizer import TransformersTokenizer
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    import llguidance
    from mistral_common.guidance.grammar_factory import GrammarFactory
    from mistral_common.protocol.instruct.chunk import ContentChunk
    from mistral_common.protocol.instruct.messages import (
        AssistantMessage,
        SystemMessage,
        ToolMessage,
        UserMessage,
    )
    from mistral_common.protocol.instruct.request import ModelSettings
    from mistral_common.protocol.instruct.tool_calls import Tool, ToolCall
    from mistral_common.tokens.tokenizers.audio import Audio
    from mistral_common.tokens.tokenizers.base import Tokenizer
    from mistral_common.tokens.tokenizers.instruct import InstructTokenizerBase
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer as MistralCommonTokenizer


class _ImageGridEncoder(ImageEncoder):
    """mistral-common's image encoder reduced to each image's token grid.

    The grid of ``[IMG]``, ``[IMG_BREAK]`` and ``[IMG_END]`` tokens depends on the image size
    alone, so a chat encodes to the same ids as with the full encoder, and no pixel is resized
    or normalized.
    """

    def __call__(self, content: Union[ImageChunk, ImageURLChunk]) -> ImageEncoding:
        width_tokens, height_tokens = self._image_to_num_tokens(image_from_chunk(content))
        tokens = (
            [self.special_ids.img] * width_tokens + [self.special_ids.img_break]
        ) * height_tokens
        tokens[-1] = self.special_ids.img_end
        return ImageEncoding(tokens=tokens, image=np.empty((0, 0, 0), dtype=np.float32))


# The ``chat_template_kwargs`` keys mistral-common's chat encoder reads. It has no Jinja
# template, so other keys have nothing to apply to.
_CHAT_KWARGS = frozenset(("continue_final_message", "reasoning_effort", "response_format"))

# The URL ``render_chat`` gives each image part of a chat; mistral-common's request then
# takes a blank image of the loaded image's size there.
_IMAGE_SLOT = "trtllm-loaded-image"

_MIN_FAST_MISTRAL_COMMON = Version("1.12.0")
_MAX_FAST_MISTRAL_COMMON_MINOR = (1, 13)
# These limits bound stored int32 token IDs only (~31 MiB at 8M tokens).
# Keys and OrderedDict nodes add roughly 440 bytes per entry (~7 MiB at 16,384 entries).
_MSG_TOKEN_CACHE_MAX_ENTRIES = 16384
_MSG_TOKEN_CACHE_MAX_TOKENS = 8_000_000


def _omit_prompt_text(
    tokens: list[int], special_token_policy: SpecialTokenPolicy = SpecialTokenPolicy.IGNORE
) -> str:
    """Return an empty string so the IDs-only chat encoder skips full-prompt text decoding."""
    del tokens, special_token_policy
    return ""


def _chat_tekken(tokenizer: Tekkenizer) -> Tekkenizer:
    """Apply the Tekken regular-token offset in NumPy for long non-special-token strings."""
    encode_array = getattr(tokenizer._model, "encode_to_numpy", None)
    if encode_array is None:
        return tokenizer
    offset = tokenizer.num_special_tokens

    def encode(s: str, bos: bool, eos: bool) -> list[int]:
        if len(s) < 256 or bos or eos:
            return tokenizer.encode(s, bos=bos, eos=eos)
        try:
            codes = encode_array(s) + offset
        except UnicodeEncodeError:
            return tokenizer.encode(s, bos=bos, eos=eos)
        return codes.tolist()

    private = copy.copy(tokenizer)
    private.encode = encode
    return private


def _installed_mistral_common() -> Optional[Version]:
    """Return the installed ``mistral-common`` version, or ``None`` if unavailable."""
    try:
        return Version(package_version("mistral-common"))
    except (PackageNotFoundError, InvalidVersion):
        return None


def _is_supported_mistral_common(installed: Optional[Version] = None) -> bool:
    """Return True when ``mistral-common`` falls within the verified 1.12-1.13 minor lines.

    A new minor line must pass the chat parity tests before raising
    ``_MAX_FAST_MISTRAL_COMMON_MINOR``.
    """
    version = _installed_mistral_common() if installed is None else installed
    return (
        version is not None
        and version >= _MIN_FAST_MISTRAL_COMMON
        and version.release[:2] <= _MAX_FAST_MISTRAL_COMMON_MINOR
    )


def _supports_ids_only_chat_encoder(
    mistral: "MistralCommonTokenizer",
    tokenizer: "Tokenizer",
    *,
    installed: Optional[Version] = None,
) -> bool:
    """Return True when ``mistral`` matches the private IDs-only Tekken chat encoder contract."""
    if not _is_supported_mistral_common(installed) or not isinstance(tokenizer, Tekkenizer):
        return False
    from mistral_common.tokens.tokenizers.instruct import InstructTokenizerBase

    instruct = getattr(mistral, "instruct_tokenizer", None)
    if (
        not isinstance(instruct, InstructTokenizerBase)
        or not hasattr(mistral, "_chat_completion_request_validator")
        or not hasattr(mistral, "_instruct_request_normalizer")
        or not hasattr(tokenizer, "_model")
        or not hasattr(tokenizer, "num_special_tokens")
    ):
        return False
    try:
        inspect.signature(type(mistral)).bind(None, None, None)
        inspect.signature(instruct.decode).bind([], special_token_policy=SpecialTokenPolicy.KEEP)
        inspect.signature(tokenizer.encode).bind("", False, False)
    except (AttributeError, TypeError, ValueError):
        return False
    return True


def _supports_v15_message_cache(
    instruct: "InstructTokenizerBase",
    *,
    installed: Optional[Version] = None,
) -> bool:
    """Return True when ``instruct`` matches the V15 per-message cache contract."""
    if not _is_supported_mistral_common(installed):
        return False
    from mistral_common.tokens.tokenizers.base import UserMessagePosition
    from mistral_common.tokens.tokenizers.instruct import InstructTokenizerV15

    if (
        type(instruct) is not InstructTokenizerV15
        or getattr(instruct, "_message_position_to_encode_tools_settings", None)
        != UserMessagePosition.first
    ):
        return False
    try:
        inspect.signature(instruct.encode_user_message).bind(
            None,
            None,
            False,
            False,
            system_prompt=None,
            force_img_first=True,
            settings=None,
        )
        inspect.signature(instruct.encode_tool_message).bind(None, False)
        inspect.signature(instruct.encode_assistant_message).bind(
            message=None, is_before_last_user_message=False
        )
        inspect.signature(instruct.encode_system_message).bind(None)
    except (AttributeError, TypeError, ValueError):
        return False
    return True


def _hash_field(hasher: "hashlib._Hash", tag: bytes, text: str) -> None:
    """Feed a tagged, length-prefixed UTF-8 string into ``hasher``."""
    raw = text.encode("utf-8", errors="surrogatepass")
    hasher.update(tag)
    hasher.update(len(raw).to_bytes(8, "little"))
    hasher.update(raw)


def _content_digest(content: Optional[Union[str, Sequence["ContentChunk"]]]) -> Optional[bytes]:
    """Return a length-prefixed digest for text or thinking content, or ``None`` if unsupported."""
    from mistral_common.protocol.instruct.chunk import TextChunk, ThinkChunk

    if content is None:
        return b"N"
    h = hashlib.blake2b(digest_size=16)
    if isinstance(content, str):
        _hash_field(h, b"S", content)
        return h.digest()
    if isinstance(content, list):
        h.update(b"L")
        for chunk in content:
            if isinstance(chunk, TextChunk):
                _hash_field(h, b"T", chunk.text)
            elif isinstance(chunk, ThinkChunk):
                _hash_field(h, b"K1" if chunk.closed else b"K0", chunk.thinking)
            else:
                return None
        return h.digest()
    return None


def _tool_calls_digest(tool_calls: Optional[Sequence["ToolCall"]]) -> bytes:
    """Return a length-prefixed digest over encoded assistant tool-call fields."""
    if not tool_calls:
        return b""
    h = hashlib.blake2b(digest_size=16)
    for tc in tool_calls:
        for field in (tc.function.name, tc.function.arguments):
            if field is None:
                h.update(b"N")
            else:
                _hash_field(h, b"S", str(field))
    return h.digest()


def _tools_settings_digest(
    available_tools: Optional[Sequence["Tool"]],
    settings: "ModelSettings",
) -> Optional[bytes]:
    """Return a digest over Python-mode tool dumps and top-level-sorted model settings."""
    from mistral_common.protocol.instruct.request import ModelSettings

    h = hashlib.blake2b(digest_size=16)
    try:
        if available_tools:
            tools_dump = json.dumps(
                [tool.model_dump() for tool in available_tools],
                ensure_ascii=False,
            )
            _hash_field(h, b"T", tools_dump)
        if settings != ModelSettings.none():
            dumped = settings.model_dump(exclude_none=True)
            # Sort only top-level setting names to preserve nested JSON schema property order.
            ordered = {k: dumped[k] for k in sorted(dumped)}
            settings_dump = json.dumps(ordered, ensure_ascii=False)
            _hash_field(h, b"M", settings_dump)
    except TypeError:
        return None
    return h.digest()


class _MessageTokenCache:
    """Thread-safe LRU cache that stores per-message token IDs as compact int32 arrays."""

    def __init__(self) -> None:
        self._entries: OrderedDict[tuple[object, ...], array] = OrderedDict()
        self._tokens: int = 0
        self._lock = threading.Lock()

    def get(self, key: tuple[object, ...]) -> Optional[list[int]]:
        with self._lock:
            toks = self._entries.get(key)
            if toks is not None:
                self._entries.move_to_end(key)
        return None if toks is None else toks.tolist()

    def put(self, key: tuple[object, ...], raw_tokens: list[int]) -> None:
        if len(raw_tokens) > _MSG_TOKEN_CACHE_MAX_TOKENS:
            return
        packed = array("i", raw_tokens)
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return
            self._entries[key] = packed
            self._tokens += len(packed)
            while (
                len(self._entries) > _MSG_TOKEN_CACHE_MAX_ENTRIES
                or self._tokens > _MSG_TOKEN_CACHE_MAX_TOKENS
            ) and len(self._entries) > 1:
                _, evicted = self._entries.popitem(last=False)
                self._tokens -= len(evicted)

    def get_or_encode(
        self,
        key: tuple[object, ...],
        encode: Callable[[], list[int]],
    ) -> list[int]:
        cached = self.get(key)
        if cached is not None:
            return cached
        raw_tokens = encode()
        self.put(key, raw_tokens)
        return raw_tokens

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._tokens = 0


def _install_v15_message_cache(
    instruct: "InstructTokenizerBase",
    cache: _MessageTokenCache,
) -> None:
    """Wrap the four V15 per-message encoders on a private instruct copy with ``cache``."""
    from mistral_common.protocol.instruct.request import ModelSettings

    orig_user = instruct.encode_user_message
    orig_tool = instruct.encode_tool_message
    orig_assistant = instruct.encode_assistant_message
    orig_system = instruct.encode_system_message

    def encode_user_message(
        message: "UserMessage",
        available_tools: Optional[list["Tool"]],
        is_last: bool,
        is_first: bool,
        system_prompt: Optional[str] = None,
        force_img_first: bool = False,
        settings: Optional["ModelSettings"] = None,
    ) -> tuple[list[int], list[np.ndarray], list["Audio"]]:
        resolved_settings = ModelSettings.none() if settings is None else settings
        if system_prompt is not None:
            return orig_user(
                message,
                available_tools,
                is_last,
                is_first,
                system_prompt=system_prompt,
                force_img_first=force_img_first,
                settings=resolved_settings,
            )
        cd = _content_digest(message.content)
        if cd is None:
            return orig_user(
                message,
                available_tools,
                is_last,
                is_first,
                system_prompt=None,
                force_img_first=force_img_first,
                settings=resolved_settings,
            )
        ts_digest = _tools_settings_digest(available_tools, resolved_settings) if is_first else b""
        if ts_digest is None:
            return orig_user(
                message,
                available_tools,
                is_last,
                is_first,
                system_prompt=None,
                force_img_first=force_img_first,
                settings=resolved_settings,
            )
        key: tuple[object, ...] = ("u", True, cd, ts_digest) if is_first else ("u", False, cd)
        tokens = cache.get_or_encode(
            key,
            lambda: orig_user(
                message,
                available_tools,
                is_last,
                is_first,
                system_prompt=None,
                force_img_first=force_img_first,
                settings=resolved_settings,
            )[0],
        )
        return tokens, [], []

    def encode_tool_message(
        message: "ToolMessage", is_before_last_user_message: bool
    ) -> tuple[list[int], list[np.ndarray], list["Audio"]]:
        cd = None if message.tool_call_id is None else _content_digest(message.content)
        if cd is None:
            return orig_tool(message, is_before_last_user_message)
        tokens = cache.get_or_encode(
            ("t", cd),
            lambda: orig_tool(message, is_before_last_user_message)[0],
        )
        return tokens, [], []

    def encode_assistant_message(
        message: "AssistantMessage", is_before_last_user_message: bool
    ) -> list[int]:
        if (not message.content and not message.tool_calls) or (
            message.tool_calls and any(not tc.id or tc.id == "null" for tc in message.tool_calls)
        ):
            return orig_assistant(
                message=message, is_before_last_user_message=is_before_last_user_message
            )
        cd = _content_digest(message.content)
        if cd is None:
            return orig_assistant(
                message=message, is_before_last_user_message=is_before_last_user_message
            )
        key: tuple[object, ...] = (
            "a",
            cd,
            _tool_calls_digest(message.tool_calls),
            bool(message.prefix),
        )
        return cache.get_or_encode(
            key,
            lambda: orig_assistant(
                message=message, is_before_last_user_message=is_before_last_user_message
            ),
        )

    def encode_system_message(
        message: "SystemMessage",
    ) -> tuple[list[int], list["Audio"]]:
        cd = _content_digest(message.content)
        if cd is None:
            return orig_system(message)
        tokens = cache.get_or_encode(("s", cd), lambda: orig_system(message)[0])
        return tokens, []

    instruct.encode_user_message = encode_user_message
    instruct.encode_tool_message = encode_tool_message
    instruct.encode_assistant_message = encode_assistant_message
    instruct.encode_system_message = encode_system_message


def _response_format(response_format: Any) -> Optional[Any]:
    """An OpenAI ``response_format`` as mistral-common's, or None if it takes none.

    mistral-common takes ``json_object`` and a named ``json_schema`` from 1.13.0 on, which
    needs Python 3.11, and states them in the prompt when the tokenizer file declares a
    response-format model setting. Every response format constrains decoding either way.
    """
    if not isinstance(response_format, dict):
        return None
    kind = response_format.get("type")
    named = response_format.get("json_schema")
    if kind not in ("json_object", "json_schema") or (
        kind == "json_schema"
        and (not isinstance(named, dict) or named.get("schema") is None or not named.get("name"))
    ):
        return None
    from mistral_common.protocol.instruct import request as mistral_request

    if not hasattr(mistral_request, "JsonSchema"):
        logger.warning_once(
            "mistral-common takes response formats from 1.13.0 on (Python "
            "3.11 or later); the prompt leaves the response format out, and it "
            "only constrains decoding.",
            key="mistral_common_response_format_unrendered",
        )
        return None
    ResponseFormat = mistral_request.ResponseFormat
    ResponseFormats = mistral_request.ResponseFormats
    JsonSchema = mistral_request.JsonSchema
    if kind == "json_object":
        return ResponseFormat(type=ResponseFormats.json_object)
    return ResponseFormat(
        type=ResponseFormats.json_schema,
        json_schema=JsonSchema(
            name=named["name"], schema=named["schema"], strict=bool(named.get("strict"))
        ),
    )


def _tools(tools: Optional[list[dict[str, Any]]]) -> Optional[list[dict[str, Any]]]:
    """OpenAI tool dicts in the form mistral-common validates: no null ``strict``."""
    if tools is None:
        return None
    normalized = []
    for tool in tools:
        function = tool.get("function")
        if isinstance(function, dict) and function.get("strict", False) is None:
            function = {key: value for key, value in function.items() if key != "strict"}
            tool = {**tool, "function": function}
        normalized.append(tool)
    return normalized


def _check_generation_prompt(
    messages: list[dict[str, Any]], add_generation_prompt: bool, continue_final_message: bool
) -> None:
    """Reject generation-prompt flags that contradict the final message."""
    from mistral_common.exceptions import InvalidMessageStructureException

    if add_generation_prompt and continue_final_message:
        raise InvalidMessageStructureException(
            "Cannot set both `add_generation_prompt` and `continue_final_message` to True."
        )
    last_role = messages[-1].get("role") if messages else None
    if add_generation_prompt and last_role == "assistant":
        raise InvalidMessageStructureException(
            "Cannot set `add_generation_prompt` to True when the last message "
            "is from the assistant. Consider using `continue_final_message` "
            "instead."
        )
    if continue_final_message and last_role != "assistant":
        raise InvalidMessageStructureException(
            "Cannot set `continue_final_message` to True when "
            "the last message is not from the assistant."
        )


# Adapted from:
# https://github.com/vllm-project/vllm/blob/8e67b2557aae7204c697d7a5c61e00754da465be/vllm/transformers_utils/tokenizers/mistral.py#L166
class MistralTokenizer(TransformersTokenizer):
    # Tekken's vocabulary is bytes, with separate control tokens, and has no Hugging Face
    # tokenizer JSON: guided decoding takes it from xgrammar_tokenizer_info and
    # llguidance_tokenizer.
    describes_grammar_vocabulary = True
    _render_ids_only: bool = False
    enable_message_cache: bool = False

    def __init__(
        self,
        tokenizer: "TransformersMistralTokenizer",
        enable_message_cache: bool = False,
    ) -> None:
        self.transformers_tokenizer = tokenizer
        self.mistral = tokenizer.tokenizer
        self.instruct = self.mistral.instruct_tokenizer
        self.tokenizer = self.instruct.tokenizer

        _mistral_version_str = str(self.tokenizer.version.value)
        self.version: int = int(_mistral_version_str.split("v")[-1])

        self.is_tekken = isinstance(self.tokenizer, Tekkenizer)
        self.is_spm = isinstance(self.tokenizer, SentencePieceTokenizer)
        if not isinstance(self.tokenizer, (Tekkenizer, SentencePieceTokenizer)):
            raise TypeError(f"Unsupported tokenizer: {type(self.tokenizer)}")

        # Reverse order to ensure that the lowest token id is kept. The vocab keys each id
        # by its piece as written (convert_ids_to_tokens may return bytes for streaming).
        self._vocab_dict = {
            self.tokenizer.id_to_piece(i): i
            for i in range(self.transformers_tokenizer.vocab_size - 1, -1, -1)
        }
        # Sort the dict for convenience
        self._vocab_dict = dict(sorted(self._vocab_dict.items(), key=lambda x: x[1]))

        # Cache special tokens for faster access.
        self._special_token_ids = self._get_special_token_ids()
        self._special_token_ids_set = set(self._special_token_ids)
        self._special_tokens = self._get_special_tokens(self._special_token_ids)
        self._special_tokens_set = set(self._special_tokens)

        # Vocab sorted by token id.
        self._vocab = self.tokenizer._vocab
        self._max_token_id = self.transformers_tokenizer.vocab_size - 1

        self._all_special_tokens_set = set(self.all_special_tokens)

        self._encoding_identity: Optional[dict] = None
        self._grid_only_mistral: Optional["MistralCommonTokenizer"] = None
        self._grammar_factory_and_template: Optional[tuple["GrammarFactory", str]] = None
        self.enable_message_cache = bool(enable_message_cache)
        self._msg_token_cache = _MessageTokenCache()
        self._chat_encoder_lock = threading.Lock()
        self._cached_chat_encoder: Optional[
            tuple["MistralCommonTokenizer", bool, "MistralCommonTokenizer"]
        ] = None
        installed = _installed_mistral_common()
        self._render_ids_only = self.is_tekken and _supports_ids_only_chat_encoder(
            self.mistral, self.tokenizer, installed=installed
        )
        self._supports_v15_cache = self._render_ids_only and _supports_v15_message_cache(
            self.instruct, installed=installed
        )
        if self.is_tekken and not self._render_ids_only:
            version_str = str(installed) if installed is not None else "unknown"
            logger.info_once(
                f"Fast Tekken chat encoder is disabled for mistral-common {version_str}; "
                "using standard mistral-common rendering.",
                key="mistral_fast_chat_encoder_fallback",
            )
        elif self.enable_message_cache and not self._supports_v15_cache:
            version_str = str(installed) if installed is not None else "unknown"
            logger.info_once(
                f"Mistral per-message token cache requires a v15 Tekken tokenizer on "
                f"mistral-common 1.12-1.13 (got v{self.version}, tekken={self.is_tekken}, "
                f"mistral-common={version_str}); rendering without message cache.",
                key="mistral_v15_message_cache_fallback",
            )

    def __reduce__(self):
        # TransformersTokenizer.__reduce__ would rebuild a TransformersTokenizer
        # around ``self.tokenizer``, which here is the raw mistral-common
        # tokenizer. Rebuild this class from the transformers wrapper instead;
        # mistral-common pickles the tokenizer by the path of its file.
        return (self.__class__, (self.transformers_tokenizer, self.enable_message_cache))

    @property
    def encoding_identity(self) -> Optional[dict]:
        """What turns text, images and chats into ids, for the rendering fingerprint.

        mistral-common reads all of it from the tokenizer file (vocabulary, pattern,
        control tokens, image and model settings) and renders chats with its own code,
        so the identity is the file's digest and mistral-common's version. ``None``
        when the file is not known. The file is hashed on first use.
        """
        if self._encoding_identity is None:
            path = getattr(self.tokenizer, "file_path", None)
            if path is None or not Path(path).is_file():
                return None
            self._encoding_identity = {
                "kind": "mistral_common",
                "file_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                "mistral_common": package_version("mistral_common"),
            }
        return self._encoding_identity

    @property
    def grid_only_mistral(self) -> "MistralCommonTokenizer":
        """``self.mistral`` with an image encoder that makes each image's token grid only.

        It encodes a chat to the same ids as ``self.mistral``, and an image needs only its
        size: no pixel is resized or normalized. Chat rendering uses it; the input
        processor encodes the pixels. Built on first use.
        """
        if self._grid_only_mistral is None:
            image_encoder = getattr(self.instruct, "image_encoder", None)
            if image_encoder is None:
                self._grid_only_mistral = self.mistral
            else:
                instruct = copy.copy(self.instruct)
                instruct.image_encoder = _ImageGridEncoder(
                    image_encoder.image_config, image_encoder.special_ids
                )
                # The constructor, not copy.copy: mistral-common pickles (and so copies) a
                # tokenizer by reloading its file.
                self._grid_only_mistral = type(self.mistral)(
                    instruct,
                    self.mistral._chat_completion_request_validator,
                    self.mistral._instruct_request_normalizer,
                )
        return self._grid_only_mistral

    @property
    def _chat_encoder(self) -> "MistralCommonTokenizer":
        """Private IDs-only Tekken encoder whose ``decode`` and ``Tokenized.text`` return ``""``.

        When ``enable_message_cache`` is enabled on a supported V15 Tekken tokenizer,
        this property wraps the four per-message encoders with ``self._msg_token_cache``.
        """
        grid = self.grid_only_mistral
        if not self._render_ids_only:
            return grid
        use_cache = bool(self.enable_message_cache) and self._supports_v15_cache
        cached = self._cached_chat_encoder
        if cached is not None and cached[0] is grid and cached[1] == use_cache:
            return cached[2]
        with self._chat_encoder_lock:
            cached = self._cached_chat_encoder
            if cached is not None and cached[0] is grid and cached[1] == use_cache:
                return cached[2]
            instruct = copy.copy(grid.instruct_tokenizer)
            instruct.decode = _omit_prompt_text
            assert isinstance(self.tokenizer, Tekkenizer)
            instruct.tokenizer = _chat_tekken(self.tokenizer)
            if use_cache:
                _install_v15_message_cache(instruct, self._msg_token_cache)
            encoder = type(grid)(
                instruct,
                grid._chat_completion_request_validator,
                grid._instruct_request_normalizer,
            )
            self._cached_chat_encoder = (grid, use_cache, encoder)
            return encoder

    def _get_special_tokens(self, all_special_ids: list[int]) -> list[str]:
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

        return [
            self.tokenizer.decode([i], special_token_policy=SpecialTokenPolicy.KEEP)
            for i in all_special_ids
        ]

    # the following attributes are set to fit vLLM's design and are used
    # by the structured output backends.
    @property
    def all_special_tokens_extended(self) -> list[str]:
        return self.all_special_tokens

    @property
    def all_special_tokens(self) -> list[str]:
        return self._special_tokens

    @property
    def all_special_ids(self) -> list[int]:
        return self._special_token_ids

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_dir: str,
        *,
        enable_message_cache: bool = False,
        **kwargs,
    ) -> "MistralTokenizer":
        if Path(pretrained_model_dir).is_file():
            tokenizer = TransformersMistralTokenizer(tokenizer_path=pretrained_model_dir)
        else:
            tokenizer = TransformersMistralTokenizer.from_pretrained(pretrained_model_dir)
        return cls(tokenizer, enable_message_cache=enable_message_cache)

    def xgrammar_tokenizer_info(self) -> dict:
        """The vocabulary xgrammar matches grammars against, for a Tekken tokenizer.

        Each token is its raw bytes, which need not be valid UTF-8. Control tokens and
        the tokens xgrammar reserves (those starting with a NUL byte) are empty strings,
        which xgrammar treats as special: a grammar never selects them, and the
        end-of-sequence id is the only stop token.

        Returns:
            The ``encoded_vocab`` and ``stop_token_ids`` of a guided decoding config.
        """
        if not self.is_tekken:
            raise ValueError("Guided decoding supports Tekken Mistral tokenizers only.")
        num_special = self.tokenizer.num_special_tokens
        encoded_vocab: list[str | bytes] = []
        for token_id in range(self.tokenizer.n_words):
            piece = b"" if token_id < num_special else self.tokenizer.id_to_byte_piece(token_id)
            encoded_vocab.append("" if piece.startswith(b"\x00") or not piece else piece)
        return {"encoded_vocab": encoded_vocab, "stop_token_ids": [self.eos_token_id]}

    def llguidance_tokenizer(self, n_vocab: int) -> "llguidance.LLTokenizer":
        """The llguidance tokenizer of a Tekken vocabulary, as mistral-common builds it.

        Ordinary tokens are their raw bytes; control tokens are special, so a grammar
        selects one only by reference (``<[9]>`` for ``[TOOL_CALLS]``, as
        mistral-common's grammar factory writes them), never as text. Text is
        tokenized with Tekken itself.

        Args:
            n_vocab: The vocabulary size the token bitmask covers (the model's padded
                vocabulary size); at least the Tekken vocabulary size.

        Returns:
            The tokenizer an llguidance matcher factory compiles grammars against.
        """
        if not self.is_tekken:
            raise ValueError("Guided decoding supports Tekken Mistral tokenizers only.")
        import llguidance
        from mistral_common.guidance.tokenizer import MistralLLGTokenizer

        wrapper = llguidance.TokenizerWrapper(MistralLLGTokenizer(self.tokenizer))
        # llguidance sizes the vocabulary of a wrapped tokenizer from its token list, not
        # n_vocab: pad it with empty tokens, which a grammar never selects.
        wrapper.tokens = wrapper.tokens + [b""] * (n_vocab - len(wrapper.tokens))
        return llguidance.LLTokenizer(wrapper, n_vocab=n_vocab, eos_token=self.eos_token_id)

    def llguidance_json_schema_lark(self, json_schema: str) -> str:
        """The Lark grammar of a JSON response, as mistral-common's grammar factory writes it.

        With the ``[THINK]`` and ``[/THINK]`` control tokens in the vocabulary, the
        response may open with one reasoning section, ``[THINK]`` text ``[/THINK]``,
        before the JSON: the model reasons there when the request turns reasoning on.
        Otherwise the response is the JSON alone.

        Args:
            json_schema: The JSON schema of the response, serialized.

        Returns:
            The Lark grammar an llguidance matcher compiles against
            `llguidance_tokenizer`, which references the control tokens by id.
        """
        factory, template = self._grammar_factory
        return factory.get_lark_for_json_schema(template, json.loads(json_schema))

    def llguidance_tool_grammar(
        self, tools: list[dict], tool_choice, parallel_tool_calls=None
    ) -> str:
        """Render native tool calls, including their reasoning and control tokens.

        A named tool choice is resolved as mistral-common's
        `GrammarFactory.get_grammar_for_chat_request` resolves it: the grammar
        offers that tool alone, requires a call, and pins the call to its name.
        """
        from mistral_common.protocol.instruct.tool_calls import (
            NamedToolChoice,
            Tool,
            ToolChoiceEnum,
        )

        native_tools = [Tool.from_openai(tool) for tool in tools]
        if isinstance(tool_choice, dict):
            name = NamedToolChoice.model_validate(tool_choice).function.name
            native_tools = [tool for tool in native_tools if tool.function.name == name]
            if not native_tools:
                raise ValueError(f"Named tool {name!r} is not declared in tools.")
            mode, force_tool_names = ToolChoiceEnum.required, True
        else:
            mode, force_tool_names = ToolChoiceEnum(tool_choice), False
        factory, template = self._grammar_factory
        return factory.get_lark_from_jinja(
            template=template,
            mode=mode,
            tools=native_tools,
            json_schema=None,
            parallel_tool_calls=parallel_tool_calls,
            json_only=False,
            force_tool_names=force_tool_names,
        )

    @property
    def renders_grammars(self) -> bool:
        """Whether mistral-common's grammar factory supports this tokenizer."""
        from mistral_common.guidance.grammar_factory import GrammarFactory

        return GrammarFactory.is_supported(self.mistral)

    @property
    def _grammar_factory(self) -> tuple["GrammarFactory", str]:
        """mistral-common's grammar factory and its chat template, built on first use."""
        if self._grammar_factory_and_template is None:
            from mistral_common.guidance.grammar_factory import GrammarFactory

            if not self.renders_grammars:
                raise ValueError(
                    "mistral-common renders no grammars for this tokenizer "
                    f"(version v{self.version})."
                )
            factory = GrammarFactory(self.mistral)
            self._grammar_factory_and_template = (factory, factory.select_jinja_template())
        return self._grammar_factory_and_template

    def _get_special_token_ids(self) -> list[int]:
        from mistral_common.tokens.tokenizers.sentencepiece import SentencePieceTokenizer
        from mistral_common.tokens.tokenizers.tekken import Tekkenizer

        if self.is_tekken:
            assert isinstance(self.tokenizer, Tekkenizer), type(self.tokenizer)
            special_ids = {t["rank"] for t in self.tokenizer._all_special_tokens}
        elif self.is_spm:
            assert isinstance(self.tokenizer, SentencePieceTokenizer), type(self.tokenizer)
            special_ids = self.tokenizer._control_tokens
        else:
            raise ValueError(f"Unknown tokenizer type: {type(self.tokenizer)}")
        return sorted(special_ids)

    @property
    def bos_token_id(self) -> int:
        return self.tokenizer.bos_id

    @property
    def eos_token_id(self) -> int:
        return self.tokenizer.eos_id

    @property
    def sep_token(self) -> str:
        raise NotImplementedError()

    @property
    def pad_token(self) -> str:
        return self.transformers_tokenizer.pad_token

    @property
    def pad_token_id(self) -> int:
        return self.transformers_tokenizer.pad_token_id

    def __call__(self, text: str, *args, **kwargs) -> any:
        return self.transformers_tokenizer(text=text, *args, **kwargs)

    @property
    def name_or_path(self) -> str:
        return self.transformers_tokenizer.name_or_path

    def batch_encode_plus(self, texts: list[str], *args, **kwargs) -> dict:
        raise NotImplementedError

    def get_chat_template(
        self, chat_template: str | None = None, tools: list[dict] | None = None
    ) -> str:
        raise NotImplementedError

    def clean_up_tokenization(self, out_string: str) -> str:
        raise NotImplementedError

    @property
    def is_fast(self) -> bool:
        return True

    def get_added_vocab(self) -> dict[str, int]:
        # Mistral tokenizers have no added vocabulary
        return {}

    def _tekken_token_to_id(self, tokenizer: "Tekkenizer", t: str | bytes) -> int:
        assert isinstance(tokenizer, Tekkenizer), type(tokenizer)

        t_bytes = t.encode("utf-8") if not isinstance(t, bytes) else t
        shift = tokenizer.num_special_tokens
        try:
            return shift + tokenizer._tekken_token2id_nospecial[t_bytes]
        except KeyError:
            t_str = t_bytes.decode("utf-8")
            if t_str in tokenizer._special_tokens_reverse_vocab:
                return tokenizer._special_tokens_reverse_vocab[t_str]
            logger.warning("Failed to convert token %s to id, replacing with <unk>", t_bytes)
            return tokenizer.unk_id

    def _is_special_token_id(self, token_id: int) -> bool:
        return token_id in self._special_token_ids_set

    def convert_tokens_to_string(
        self,
        tokens: list[str],
        skip_special_tokens: bool = False,
        spaces_between_special_tokens: bool = True,
    ) -> str:
        to_decode_special_tokens = {SpecialTokens.tool_calls}
        if self.is_tekken:
            assert isinstance(self.tokenizer, Tekkenizer), type(self.tokenizer)
            # Without skip_special_tokens every control token stays, as decode() keeps
            # them, so the streamed text equals decode()'s.
            if skip_special_tokens:
                tokens = [
                    t
                    for t in tokens
                    if (t in to_decode_special_tokens or t not in self._special_tokens_set)
                ]

            if any(isinstance(t, bytes) for t in tokens):
                # we need to encode and decode all tokens again
                ids = [self._tekken_token_to_id(self.tokenizer, t) for t in tokens]
                # We filtered unwanted special tokens before
                # so we can decode the rest.
                decoded = self.tokenizer.decode(ids, SpecialTokenPolicy.KEEP)
            else:
                decoded = "".join(tokens)
        else:
            # make sure certain special tokens like Tool calls are
            # not decoded
            assert isinstance(self.tokenizer, SentencePieceTokenizer), type(self.tokenizer)

            regular_tokens: list[str] = []
            decoded_list: list[str] = []
            decoded = ""

            for token in tokens:
                if token in to_decode_special_tokens:
                    if regular_tokens:
                        decoded_list.append(
                            self.tokenizer.decode(regular_tokens, SpecialTokenPolicy.IGNORE)
                        )
                        regular_tokens = []
                    decoded_list.append(token)
                else:
                    regular_tokens.append(token)

            if regular_tokens:
                decoded_list.append(
                    self.tokenizer.decode(regular_tokens, SpecialTokenPolicy.IGNORE)
                )
            decoded = "".join(decoded_list)

        return decoded

    def encode(
        self,
        text: str,
        truncation: bool | None = None,
        max_length: int | None = None,
        add_special_tokens: bool | None = None,
    ) -> list[int]:
        if add_special_tokens is not None:
            return self.transformers_tokenizer.encode(
                text,
                truncation=truncation,
                max_length=max_length,
                add_special_tokens=add_special_tokens,
            )
        else:
            encoded = self.tokenizer.encode(text, bos=True, eos=False)

            if truncation is not False and max_length is not None:
                return encoded[:max_length]
            else:
                return encoded

    def decode(
        self, token_ids: list[int] | int, skip_special_tokens: bool = True, *args, **kwargs
    ) -> str:
        return self.transformers_tokenizer.decode(
            token_ids, skip_special_tokens=skip_special_tokens
        )

    def convert_ids_to_tokens(
        self,
        ids: list[int],
        skip_special_tokens: bool = True,
    ) -> list[str]:
        from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy, SpecialTokens
        from mistral_common.tokens.tokenizers.instruct import InstructTokenizerV13

        if skip_special_tokens:
            non_skip_special_tokens_ids = {
                self.tokenizer.get_control_token(SpecialTokens.tool_calls),
            }
            if isinstance(self.instruct, InstructTokenizerV13):
                if self.instruct.BEGIN_THINK:
                    non_skip_special_tokens_ids.add(self.instruct.BEGIN_THINK)
                if self.instruct.END_THINK:
                    non_skip_special_tokens_ids.add(self.instruct.END_THINK)

            ids_kept = [
                i
                for i in ids
                if i in non_skip_special_tokens_ids or not self._is_special_token_id(i)
            ]
        else:
            ids_kept = list(ids)

        # We filtered unwanted special tokens so we can decode the rest.
        tokens = [self.tokenizer.id_to_piece(token_id) for token_id in ids_kept]

        if any("�" in t for t in tokens) and self.is_tekken:
            # if a decoded token contains the replacement character, then the
            # token has an incomplete UTF-8 character so we must use bytes
            # See: https://github.com/vllm-project/vllm/pull/8640
            #      https://github.com/vllm-project/vllm/pull/9625
            # if underlying tokenizer is sentencepiece, we just add "�".
            # We filtered unwanted special tokens so we can decode the rest.
            tokens = [
                self.tokenizer.id_to_byte_piece(token_id, SpecialTokenPolicy.KEEP)
                if token_id not in self._special_token_ids_set
                else self.tokenizer.decode([token_id], SpecialTokenPolicy.KEEP)
                for token_id in ids_kept
            ]

        return tokens

    @property
    def vocab_size(self) -> int:
        return len(self._vocab_dict)

    @property
    def clean_up_tokenization_spaces(self):
        return False

    def hf_decode_incrementally(
        self,
        token_ids: list[int],
        prev_text: str | None = None,
        states: dict | None = None,
        *,
        flush: bool = False,
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool | None = None,
    ) -> tuple[str, dict]:
        raise NotImplementedError

    def render_chat(
        self,
        messages: list[dict[str, Any]],
        mm_data: Optional[dict[str, Any]] = None,
        *,
        add_generation_prompt: bool = True,
        tools: Optional[list[dict[str, Any]]] = None,
        documents: Optional[list[dict[str, str]]] = None,
        chat_template: Optional[str] = None,
        chat_template_kwargs: Optional[dict[str, Any]] = None,
    ) -> list[int]:
        """Token ids of an OpenAI-format chat, encoded by mistral-common.

        Each content part of ``messages`` that is not text stands for the next of the
        loaded images in ``mm_data``. mistral-common makes an image's token grid from its
        size alone, so the part is encoded as a blank image of that size with
        ``grid_only_mistral``; the input processor encodes the pixels.

        Args:
            messages: The chat as OpenAI messages, each image part in its place. A
                ``developer`` message is a system message, as mistral-common reads it from
                1.13.1 on.
            mm_data: The loaded multimodal data; images only.
            add_generation_prompt: Whether the chat asks for the next assistant turn.
                mistral-common always opens it after a final user or tool message, so
                this only selects which chats are valid.
            tools: OpenAI tool definitions.
            documents: Not read by mistral-common; a warning names them.
            chat_template: Not read by mistral-common (the server's default template,
                for one); a warning names it.
            chat_template_kwargs: mistral-common reads ``continue_final_message``,
                ``reasoning_effort`` and ``response_format`` (an OpenAI response
                format); a warning names the others.

        Returns:
            The chat's token ids.

        Raises:
            MistralCommonException: mistral-common rejects the chat as an invalid request,
                for example a reasoning effort the tokenizer file does not declare, a
                message it cannot convert, or generation-prompt flags that contradict the
                final message.
            ValueError: ``mm_data`` holds other media than images, or not one image per
                image part.
        """
        from mistral_common.exceptions import InvalidRequestException
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        mm_data = mm_data or {}
        if set(mm_data) - {"image"}:
            raise ValueError("Mistral-native checkpoints currently support image inputs only")
        raw_images = mm_data.get("image")
        if raw_images is None:
            images = []
            image_sizes = []
        else:
            from tensorrt_llm._torch.models.modeling_mistral import MistralCommonImageProcessor

            images = MistralCommonImageProcessor.image_list(raw_images)
            image_sizes = [MistralCommonImageProcessor.pil_image_size(image) for image in images]
        slotted = []
        num_slots = 0
        for message in messages:
            if message.get("role") == "developer":
                message = {**message, "role": "system"}
            content = message.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if part.get("type") != "text":
                        part = {"type": "image_url", "image_url": {"url": _IMAGE_SLOT}}
                        num_slots += 1
                    parts.append(part)
                message = {**message, "content": parts}
            slotted.append(message)
        if num_slots != len(images):
            # mistral-common sizes each image's tokens from the decoded image, so the images
            # must be loaded before the chat is rendered.
            raise ValueError(
                f"The chat has {num_slots} images, but {len(images)} were loaded for "
                "rendering; this route does not take images for Mistral-native checkpoints."
            )

        requested = chat_template_kwargs or {}
        continue_final_message = bool(requested.get("continue_final_message", False))
        _check_generation_prompt(messages, add_generation_prompt, continue_final_message)
        ignored = sorted(set(requested) - _CHAT_KWARGS)
        if documents is not None:
            ignored.append("documents")
        if chat_template is not None:
            ignored.append("chat_template")
        if ignored:
            message = (
                f"Mistral-native checkpoints render chats with mistral-common, which "
                f"does not use {ignored}; ignoring them."
            )
            logger.warning_once(message, key=message)
        response_format = _response_format(requested.get("response_format"))
        # mistral-common before 1.13.0 has no response formats.
        request_kwargs = {} if response_format is None else {"response_format": response_format}
        try:
            request = ChatCompletionRequest.from_openai(
                messages=slotted,
                tools=_tools(tools),
                continue_final_message=continue_final_message,
                reasoning_effort=requested.get("reasoning_effort"),
                **request_kwargs,
            )
        except ValueError as error:
            # mistral-common validates the messages as it converts them (a pydantic
            # ValidationError is a ValueError); they make an invalid request.
            raise InvalidRequestException(str(error)) from error
        filled = 0
        for message in request.messages:
            content = getattr(message, "content", None)
            if not isinstance(content, list):
                continue
            chunks = []
            for chunk in content:
                if isinstance(chunk, ImageURLChunk) and chunk.get_url() == _IMAGE_SLOT:
                    chunk = ImageChunk(image=Image.new("1", image_sizes[filled]))
                    filled += 1
                chunks.append(chunk)
            message.content = chunks
        if filled != len(image_sizes):
            raise ValueError(f"The chat has {filled} image slots for {len(image_sizes)} images.")
        return self._chat_encoder.encode_chat_completion(request).tokens

    def apply_chat_template(
        self, conversation: Union[list[dict[str, str]], list[list[dict[str, str]]]], *args, **kwargs
    ) -> Union[str, list[int], list[str], list[list[int]]]:
        return self.transformers_tokenizer.apply_chat_template(conversation, *args, **kwargs)
