# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import contextlib
import functools
import importlib
import os
import pickle  # nosec B403
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union, cast

from transformers import (AutoTokenizer, PreTrainedTokenizerBase,
                          PreTrainedTokenizerFast)

from .._utils import nvtx_range_debug
from ..logger import logger

if TYPE_CHECKING:
    import llguidance

# Transformers 5.x moved ``bytes_to_unicode`` out of
# ``transformers.models.gpt2.tokenization_gpt2`` into
# ``transformers.convert_slow_tokenizer``. Some ``trust_remote_code=True``
# checkpoints (e.g. Kimi-K2's ``tokenization_kimi.py``) still import it from
# the legacy location; re-export the symbol so those tokenizers keep loading.
try:
    from transformers.models.gpt2 import tokenization_gpt2 as _gpt2_mod
    if not hasattr(_gpt2_mod, "bytes_to_unicode"):
        from transformers.convert_slow_tokenizer import bytes_to_unicode
        _gpt2_mod.bytes_to_unicode = bytes_to_unicode
except ImportError:
    pass

# Aliases for built-in custom tokenizers.
TOKENIZER_ALIASES = {
    "deepseek_v32":
    "tensorrt_llm.tokenizer.deepseek_v32.DeepseekV32Tokenizer",
    "deepseek_v4":
    "tensorrt_llm.tokenizer.deepseek_v4.DeepseekV4Tokenizer",
    "deepseek_v41":
    "tensorrt_llm.tokenizer.deepseek_v41.DeepseekV41Tokenizer",
    "mistral_common":
    "tensorrt_llm._torch.models.checkpoints.mistral.tokenizer.MistralTokenizer",
}

TLLM_INCREMENTAL_DETOKENIZATION_BACKEND = os.environ.get(
    "TLLM_INCREMENTAL_DETOKENIZATION_BACKEND", "HF")
TLLM_STREAM_INTERVAL_THRESHOLD = int(
    os.environ.get("TLLM_STREAM_INTERVAL_THRESHOLD", "24"))
_HF_DECODE_STREAM_INVALID_PREFIX_ERROR = "Invalid prefix encountered"
try:
    from tokenizers.decoders import DecodeStream  # noqa
except ImportError:
    logger.warning(
        f"HF incremental detokenization is unsupported by tokenizer<0.21.0; fallback to TRTLLM incremental detokenization."
    )
    TLLM_INCREMENTAL_DETOKENIZATION_BACKEND = "TRTLLM"


class TokenizerBase(PreTrainedTokenizerBase):
    ''' This is a protocol for the tokenizer. Users can implement their own tokenizer by inheriting this class.  '''

    # Guided decoding reads the vocabulary grammars are matched against from the
    # Hugging Face tokenizer. A tokenizer with no Hugging Face tokenizer JSON
    # describes it itself: it sets this and implements `xgrammar_tokenizer_info`
    # and `llguidance_tokenizer`.
    describes_grammar_vocabulary: bool = False

    def xgrammar_tokenizer_info(self) -> Dict[str, Any]:
        """The vocabulary xgrammar matches grammars against.

        Called only when `describes_grammar_vocabulary` is set.

        Returns:
            The `encoded_vocab` and `stop_token_ids` of a guided decoding config.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not describe its grammar vocabulary")

    def llguidance_tokenizer(self, n_vocab: int) -> "llguidance.LLTokenizer":
        """The tokenizer llguidance compiles grammars against.

        Called only when `describes_grammar_vocabulary` is set.

        Args:
            n_vocab: The vocabulary size the token bitmask covers (the model's
                padded vocabulary size).
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not describe its grammar vocabulary")

    def __repr__(self) -> str:
        # PreTrainedTokenizerBase.__repr__ reads properties (e.g.
        # added_tokens_decoder) that TokenizerBase subclasses are not
        # required to implement, so fall back to a class-name-only repr.
        return f"{self.__class__.__name__}()"


def _reconstruct_transformers_tokenizer(inner_bytes: bytes):
    '''Reconstruct a TransformersTokenizer from cloudpickle-serialized bytes.'''
    # nosec B301: inner_bytes is from cloudpickle.dumps() in __reduce__, not untrusted data
    return TransformersTokenizer(pickle.loads(inner_bytes))  # nosec B301


def _serialized_tokenizer(model: str, kwargs: dict[str, Any]) -> Path | None:
    """Locate the file selected by Transformers without downloading another revision."""
    from transformers.models.auto.tokenization_auto import get_tokenizer_config
    from transformers.tokenization_utils_base import get_fast_tokenizer_file
    from transformers.utils import cached_file

    if kwargs.get("tokenizer_file") is not None:
        return Path(kwargs["tokenizer_file"])
    if os.path.isfile(model):
        return Path(model)
    probe = dict(cache_dir=kwargs.get("cache_dir"),
                 revision=kwargs.get("revision"),
                 subfolder=kwargs.get("subfolder") or "",
                 local_files_only=True)
    config = get_tokenizer_config(model, **probe)
    filename = get_fast_tokenizer_file(config.get("fast_tokenizer_files", []))
    path = cached_file(model,
                       filename,
                       **probe,
                       _raise_exceptions_for_missing_entries=False,
                       _raise_exceptions_for_connection_errors=False)
    return Path(path) if path else None


# Keys forwarded from tokenizer_config.json to PreTrainedTokenizerFast when
# falling back. LlamaTokenizerFast-style flags the bare fast tokenizer does
# not read by default but AutoTokenizer would have honored.
_TOKENIZER_CONFIG_INHERIT_KEYS = (
    "add_bos_token",
    "add_eos_token",
    "padding_side",
    "truncation_side",
    "model_max_length",
    "clean_up_tokenization_spaces",
)


def _load_tokenizer_config_inherits(
        pretrained_model_dir: str) -> Dict[str, Any]:
    """Return a dict of LlamaTokenizerFast-style flags from tokenizer_config.json."""
    import json
    tcfg_path = os.path.join(pretrained_model_dir, "tokenizer_config.json")
    if not os.path.isfile(tcfg_path):
        return {}
    try:
        with open(tcfg_path) as f:
            tcfg = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return {k: tcfg[k] for k in _TOKENIZER_CONFIG_INHERIT_KEYS if k in tcfg}


def _fallback_to_fast_tokenizer(pretrained_model_dir: str,
                                original_error: BaseException, **kwargs):
    """Bypass AutoTokenizer's HF-config path with PreTrainedTokenizerFast.

    transformers 5.x converted PreTrainedConfig to a dataclass: only declared
    fields survive __post_init__'s RoPE standardization. When a model uses a
    model_type not registered in CONFIG_MAPPING_NAMES (e.g. DeepSeek-V3.2's
    ``deepseek_v32``), AutoTokenizer.from_pretrained falls back to a bare
    PreTrainedConfig whose RoPE path reads self.max_position_embeddings,
    raising AttributeError.

    PreTrainedTokenizerFast doesn't go through AutoConfig — it reads
    tokenizer.json via the Rust tokenizers library — so it sidesteps this
    entirely. We forward LlamaTokenizerFast-style flags (add_bos_token,
    padding_side, ...) from tokenizer_config.json so the fast tokenizer
    matches the behavior AutoTokenizer would have had pre-regression.
    """
    inherited = _load_tokenizer_config_inherits(pretrained_model_dir)
    fast_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k not in ("trust_remote_code", "use_fast", "config")
    }
    # caller kwargs win over tokenizer_config.json inherited values
    merged = {**inherited, **fast_kwargs}
    logger.warning(
        f"AutoTokenizer.from_pretrained({pretrained_model_dir}) raised "
        f"{type(original_error).__name__}: {original_error}. Falling back to "
        f"PreTrainedTokenizerFast to bypass HF dataclass regression "
        f"(model_type likely not registered in CONFIG_MAPPING_NAMES). "
        f"Inherited from tokenizer_config.json: {sorted(inherited)}")
    return PreTrainedTokenizerFast.from_pretrained(pretrained_model_dir,
                                                   **merged)


def maybe_fix_byte_level_tokenizer(tokenizer, pretrained_model_dir: str,
                                   **kwargs):
    """Restore ByteLevel processing when a Llama constructor installed Metaspace."""
    from tokenizers import Tokenizer

    backend = getattr(tokenizer, "backend_tokenizer", None)
    if (kwargs.get("tokenizer_object") is not None or type(
            getattr(backend, "pre_tokenizer", None)).__name__ != "Metaspace"):
        return tokenizer
    path = _serialized_tokenizer(pretrained_model_dir, kwargs)
    if not path or not path.is_file():
        return tokenizer
    saved = Tokenizer.from_file(str(path))
    if not _uses_byte_level(saved.pre_tokenizer):
        return tokenizer
    from transformers import CodeLlamaTokenizer
    if type(tokenizer) is CodeLlamaTokenizer:
        options = {
            k: v
            for k, v in kwargs.items()
            if k not in ("config", "trust_remote_code", "use_fast")
        }
        options["tokenizer_file"] = str(path)
        return PreTrainedTokenizerFast.from_pretrained(pretrained_model_dir,
                                                       **options)
    # Preserve the selected class, vocabulary, merges, and special-token hooks.
    backend.pre_tokenizer = saved.pre_tokenizer
    backend.normalizer = saved.normalizer
    backend.decoder = saved.decoder
    return tokenizer


def _uses_byte_level(pre_tokenizer) -> bool:
    from tokenizers.pre_tokenizers import ByteLevel, Sequence

    if isinstance(pre_tokenizer, Sequence):
        return any(isinstance(item, ByteLevel) for item in pre_tokenizer)
    return isinstance(pre_tokenizer, ByteLevel)


def _hf_remote_code_guard(trust_remote_code: bool):
    """Return the remote-code lock, or a no-op when nothing can be written.

    A tokenizer load reaches remote code even when the tokenizer class itself is
    built in: ``AutoTokenizer.from_pretrained`` resolves that class through
    ``AutoConfig.from_pretrained``, so a checkpoint whose config.json carries an
    ``auto_map`` publishes its .py files into ``HF_MODULES_CACHE`` from here too,
    not only from the model-config and input-processor paths.
    ``hf_remote_code_lock`` documents why racing that publish breaks the import,
    and asks every caller to share the one lock instead of defining its own.

    The import is deferred to call time because a module-scope one would cycle:
    ``_torch.model_config`` imports ``llmapi.llm_args``, which imports this
    package back.
    """
    if not trust_remote_code:
        return contextlib.nullcontext()
    from tensorrt_llm._torch.model_config import hf_remote_code_lock
    return hf_remote_code_lock()


_HF_FILE_PROBE_KEYS = (
    "cache_dir",
    "local_files_only",
    "proxies",
    "revision",
    "token",
)


def _config_uses_mistral_common_backend(config: Any) -> bool:
    """Return whether an explicit config resolves to MistralCommonBackend."""
    from transformers.models.auto.tokenization_auto import (
        TOKENIZER_MAPPING, TOKENIZER_MAPPING_NAMES)

    if getattr(config, "model_type", None) == "encoder-decoder":
        config = getattr(config, "encoder", config)
    model_type = getattr(config, "model_type", None)
    if TOKENIZER_MAPPING_NAMES.get(model_type) == "MistralCommonBackend":
        return True
    tokenizer_cls = TOKENIZER_MAPPING.get(type(config), None)
    return getattr(tokenizer_cls, "__name__", None) == "MistralCommonBackend"


def _has_hf_tokenizer_files(pretrained_model_dir: str,
                            kwargs: Dict[str, Any],
                            *,
                            explicit_config: bool = False) -> bool:
    """Return whether a local or Hub checkpoint provides HF config.json and tokenizer.json."""
    probe_kwargs = {k: kwargs[k] for k in _HF_FILE_PROBE_KEYS if k in kwargs}
    subfolder = str(kwargs.get("subfolder") or "").strip("/") or None
    force_download = bool(kwargs.get("force_download"))

    if not explicit_config and not force_download:
        from transformers.utils import cached_file

        def _exists(filename: str) -> bool:
            return (cached_file(
                pretrained_model_dir,
                filename,
                subfolder=subfolder,
                _raise_exceptions_for_missing_entries=False,
                _raise_exceptions_for_connection_errors=False,
                _raise_exceptions_for_gated_repo=False,
                **probe_kwargs,
            ) is not None)

        return _exists("config.json") and _exists("tokenizer.json")

    if os.path.isdir(pretrained_model_dir):
        base = (os.path.join(pretrained_model_dir, subfolder)
                if subfolder else pretrained_model_dir)
        return (os.path.isfile(os.path.join(base, "config.json"))
                and os.path.isfile(os.path.join(base, "tokenizer.json")))

    import httpx2
    from huggingface_hub import (_CACHED_NO_EXIST, hf_hub_download,
                                 try_to_load_from_cache)
    from huggingface_hub.errors import (EntryNotFoundError, HFValidationError,
                                        LocalEntryNotFoundError,
                                        RemoteEntryNotFoundError)

    cache_dir = kwargs.get("cache_dir")
    revision = kwargs.get("revision")
    token = kwargs.get("token")
    local_files_only = bool(kwargs.get("local_files_only"))

    def _probe_dry_run(filename: str) -> Optional[bool]:
        try:
            hf_hub_download(
                repo_id=pretrained_model_dir,
                filename=filename,
                subfolder=subfolder,
                cache_dir=cache_dir,
                revision=revision,
                token=token,
                local_files_only=local_files_only,
                dry_run=True,
            )
            return True
        except (RemoteEntryNotFoundError, HFValidationError):
            return False
        except (LocalEntryNotFoundError, EntryNotFoundError, httpx2.HTTPError,
                OSError, ValueError):
            pass

        rel_path = f"{subfolder}/{filename}" if subfolder else filename
        try:
            cached = try_to_load_from_cache(
                repo_id=pretrained_model_dir,
                filename=rel_path,
                cache_dir=cache_dir,
                revision=revision,
            )
        except HFValidationError:
            return False
        return False if cached is _CACHED_NO_EXIST else None

    config_state = _probe_dry_run("config.json")
    if config_state is False or (not explicit_config
                                 and config_state is not True):
        return False
    return _probe_dry_run("tokenizer.json") is True


def _is_hf_offline(kwargs: Dict[str, Any]) -> bool:
    from huggingface_hub import constants as hf_constants

    return bool(kwargs.get("local_files_only") or hf_constants.HF_HUB_OFFLINE)


def _is_mistral_native_dir(model_dir: Path) -> bool:
    """Return whether a directory has tekken.json without being a complete HF checkpoint."""
    return ((model_dir / "tekken.json").is_file()
            and not ((model_dir / "config.json").is_file() and
                     (model_dir / "tokenizer.json").is_file()))


def _is_mistral_common_load_error(err: Exception) -> bool:
    """Check which backend AutoTokenizer selected before retrying a cached load."""
    from transformers.tokenization_mistral_common import MistralCommonBackend

    target_code = MistralCommonBackend.from_pretrained.__func__.__code__
    tb = err.__traceback__
    while tb is not None:
        if (tb.tb_frame.f_code is target_code
                and tb.tb_frame.f_locals.get("cls") is MistralCommonBackend):
            return True
        tb = tb.tb_next
    return False


@dataclass(frozen=True)
class _CachedTekken:
    repo_id: str
    commit: str
    relative_path: str
    path: Path

    @classmethod
    def from_path(cls, repo_id: str, path: Path) -> "_CachedTekken":
        snapshot = next(
            (parent
             for parent in path.parents if parent.parent.name == "snapshots"),
            None)
        if snapshot is None:
            raise ValueError(
                f"Expected a Hub snapshot path for {repo_id}, got {path}")
        return cls(repo_id, snapshot.name,
                   path.relative_to(snapshot).as_posix(), path)

    def check_files(self, kwargs: dict[str, Any]) -> None:
        """Distinguish an absent file from a file that the client never cached."""
        from huggingface_hub import _CACHED_NO_EXIST, try_to_load_from_cache

        def cached(filename: str) -> object:
            return try_to_load_from_cache(
                self.repo_id,
                Path(self.relative_path).with_name(filename).as_posix(),
                cache_dir=kwargs.get("cache_dir"),
                revision=self.commit)

        if cached("tokenizer_config.json") is None:
            raise RuntimeError(
                f"Missing tokenizer metadata for {self.repo_id}@{self.commit} ({self.relative_path}). "
                "Cache tokenizer_config.json and any trusted tokenizer code at this revision, "
                "or set mistral_format=True to select Tekken.")
        if (kwargs.get("mistral_format") is None
                and cached("config.json") is not _CACHED_NO_EXIST
                and cached("tokenizer.json") is not _CACHED_NO_EXIST):
            raise RuntimeError(
                f"Ambiguous tokenizer cache for {self.repo_id}@{self.commit} ({self.relative_path}). "
                "Cache config.json and tokenizer.json at this revision or specify "
                "mistral_format=True for Tekken or mistral_format=False for Hugging Face."
            )

    def load(self, kwargs: dict[str, Any],
             default_legacy: bool) -> PreTrainedTokenizerBase:
        """Load from the selected subfolder. The native Hub loader searches the repository root."""
        options = dict(kwargs, mistral_format=True)
        options.pop('subfolder', None)
        options.pop('proxies', None)
        if default_legacy:
            options.pop('legacy', None)
        return AutoTokenizer.from_pretrained(str(self.path.parent), **options)


def _resolve_hub_tekken(model: str, kwargs: dict[str, Any], *,
                        selected: bool) -> _CachedTekken | None:
    """Fetch only an explicitly selected native file. Otherwise use the offline cache."""
    from transformers.utils import cached_file

    if os.path.exists(model):
        return None
    if not selected and (kwargs.get("force_download")
                         or not _is_hf_offline(kwargs)):
        return None
    options = {k: kwargs[k] for k in _HF_FILE_PROBE_KEYS if k in kwargs}
    path = cached_file(model,
                       "tekken.json",
                       subfolder=kwargs.get("subfolder") or "",
                       force_download=kwargs.get("force_download", False),
                       _raise_exceptions_for_missing_entries=selected,
                       _raise_exceptions_for_connection_errors=selected,
                       **options)
    return _CachedTekken.from_path(model, Path(path)) if path else None


def _validate_cached_vocabulary(tokenizer: PreTrainedTokenizerBase, model: str,
                                kwargs: dict[str, Any]) -> None:
    """Stock tokenizers can silently construct a special-token-only vocabulary."""
    from transformers import BertTokenizer

    if (not type(tokenizer).__module__.startswith("transformers.")
            or kwargs.get("tokenizer_object") is not None
            or kwargs.get("vocab") is not None):
        return
    path = _serialized_tokenizer(model, kwargs)
    if path is not None and path.is_file():
        return
    if type(tokenizer) is BertTokenizer:
        vocab_file = kwargs.get("vocab_file") or getattr(
            tokenizer, "vocab_file", None)
        if vocab_file and Path(vocab_file).is_file():
            return
    raise RuntimeError(
        f"Incomplete tokenizer cache for {model}. Cache the tokenizer files "
        "at the selected revision and subfolder or specify mistral_format=True for Tekken."
    )


def _trusted_tokenizer_loader(model: str, kwargs: dict[str, Any]) -> type:
    """Resolve a tokenizer module only after checking local provider precedence."""
    import json

    from transformers import LlamaTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from transformers.models.auto.tokenization_auto import (
        TOKENIZER_MAPPING, tokenizer_class_from_name)
    from transformers.utils import cached_file
    from transformers.utils.hub import extract_commit_hash

    probe = {k: kwargs[k] for k in _HF_FILE_PROBE_KEYS if k in kwargs}
    subfolder = kwargs.get("subfolder") or ""
    path = cached_file(model,
                       "tokenizer_config.json",
                       subfolder=subfolder,
                       **probe,
                       _raise_exceptions_for_missing_entries=False,
                       _raise_exceptions_for_connection_errors=False,
                       _raise_exceptions_for_gated_repo=False)
    if not path:
        return AutoTokenizer
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    auto_map = config.get("auto_map")
    if isinstance(auto_map, dict):
        auto_map = auto_map.get("AutoTokenizer")
    if not isinstance(auto_map, (tuple, list)) or not auto_map:
        return AutoTokenizer
    class_ref = auto_map[1] if len(
        auto_map) > 1 and auto_map[1] else auto_map[0]
    if not isinstance(class_ref, str) or not class_ref:
        return AutoTokenizer
    name = config.get("tokenizer_class")
    if name and type(kwargs.get("config")) not in TOKENIZER_MAPPING:
        name = name.removesuffix("Fast")
        provider = (tokenizer_class_from_name(name)
                    or tokenizer_class_from_name(name + "Fast"))
        if provider and not provider.__module__.startswith("transformers."):
            return AutoTokenizer
    commit = extract_commit_hash(path, None)
    if commit:
        kwargs["revision"] = probe["revision"] = commit
    root = None
    # For bare references, the root module takes precedence. Use a Hub-relative
    # path for co-located code so Transformers fetches its relative imports too.
    if subfolder and not kwargs.get("code_revision") and "--" not in class_ref:
        filename = class_ref.split(".", 1)[0] + ".py"
        root = cached_file(model,
                           filename,
                           **probe,
                           _raise_exceptions_for_missing_entries=False,
                           _raise_exceptions_for_connection_errors=False)
        if root is None:
            class_ref = f"{subfolder}/{class_ref}"
    try:
        loader = get_class_from_dynamic_module(
            class_ref,
            model,
            code_revision=kwargs.get("code_revision"),
            force_download=kwargs.get("force_download", False),
            **probe)
    except OSError as error:
        if root is not None:
            # Do not switch to a different provider on an offline retry.
            raise ImportError(
                f"Cannot import {class_ref} from {root}: {error}") from error
        raise
    loader.register_for_auto_class()
    for option in ("config", "use_fast", "mistral_format", "code_revision"):
        kwargs.pop(option, None)
    kwargs["_from_auto"] = True
    if (not issubclass(loader, LlamaTokenizer)
            or loader.__init__ is LlamaTokenizer.__init__
            or kwargs.get("tokenizer_object") is not None):
        return loader

    class ByteLevelLlama(LlamaTokenizer):

        def __init__(self, *args, **options):
            # Loading the whole file here would replace the subclass's BPE model.
            path = options.pop("tokenizer_file",
                               None) if "vocab" in options else None
            super().__init__(*args, **options)
            if path:
                maybe_fix_byte_level_tokenizer(self, model, tokenizer_file=path)

    class ByteLevelLoader(loader, ByteLevelLlama):
        """Restore processing before the subclass runs its post-init hooks."""

        @classmethod
        def convert_to_native_format(cls, **options):
            converted = super().convert_to_native_format(**options)
            if path := options.get("tokenizer_file"):
                converted["tokenizer_file"] = path
            return converted

        def __init__(self, *args, **options):
            super().__init__(*args, **options)
            # Save and pickle the registered class, without the initialization shim.
            self.__class__ = loader

    return ByteLevelLoader


class TransformersTokenizer(TokenizerBase):
    ''' A wrapper for the Transformers' tokenizer.

    This is the default tokenizer for LLM. '''

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        if hasattr(self.tokenizer, "all_special_tokens"):
            self._all_special_tokens_set = set(
                self.tokenizer.all_special_tokens)
        else:
            self._all_special_tokens_set = set()
        # Cache of special-token ids used by convert_ids_to_tokens to work
        # around an O(N*K) bug in transformers 5.x's slow tokenizer path
        # (see convert_ids_to_tokens below).  Computed once here so we don't
        # rebuild it on every per-token streaming call.
        try:
            self._all_special_ids_set = set(self.tokenizer.all_special_ids)
        except (AttributeError, NotImplementedError):
            self._all_special_ids_set = set()

    def __reduce__(self):
        # In multi-node scenarios, AutoTokenizer.from_pretrained with
        # trust_remote_code=True may create dynamic Python modules cached at
        # $HOME/.cache/huggingface/modules/transformers_modules/.
        # These modules are node-local and won't exist on other nodes.
        # Standard pickle serializes classes by reference, so deserializing
        # a tokenizer that uses such a dynamic class fails on other nodes.
        #
        # To solve this, we use cloudpickle (if available) to serialize the
        # inner tokenizer by value, embedding the class definition in the
        # serialized bytes. This follows vLLM PR #6751.
        #
        # See: https://github.com/vllm-project/vllm/pull/6751
        try:
            import cloudpickle

            # Ensure dynamic transformers_modules are registered for by-value
            # serialization, regardless of how the tokenizer was created.
            maybe_register_transformers_modules_by_value()
            inner_bytes = cloudpickle.dumps(self.tokenizer)
            return (_reconstruct_transformers_tokenizer, (inner_bytes, ))
        except ImportError:
            # cloudpickle not installed; fall back to default pickling.
            # This may fail on other nodes if the tokenizer uses dynamic
            # modules from trust_remote_code.
            logger.warning(
                "cloudpickle is not installed. TransformersTokenizer will not be serializable across nodes in multi-node setups. Install cloudpickle to fix this: pip install cloudpickle"
            )
            return (TransformersTokenizer, (self.tokenizer, ))

    def __call__(self, text: str, *args, **kwargs) -> Any:
        return self.tokenizer(text, *args, **kwargs)

    @property
    def eos_token_id(self) -> int:
        return self.tokenizer.eos_token_id

    @property
    def pad_token_id(self) -> int:
        return self.tokenizer.pad_token_id

    @property
    def name_or_path(self) -> str:
        return self.tokenizer.name_or_path

    def encode(self, text: str, *args, **kwargs) -> List[int]:
        return self.tokenizer.encode(text, *args, **kwargs)

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        # PreTrainedTokenizerBase.num_special_tokens_to_add raises NotImplementedError.
        return self.tokenizer.num_special_tokens_to_add(pair)

    def decode(self, token_ids: List[int], *args, **kwargs) -> str:
        return self.tokenizer.decode(token_ids, *args, **kwargs)

    def convert_tokens_to_ids(self, tokens, *args, **kwargs):
        return self.tokenizer.convert_tokens_to_ids(tokens, *args, **kwargs)

    def batch_encode_plus(self, texts: List[str], *args, **kwargs) -> dict:
        # transformers 5.x removed batch_encode_plus; __call__ has the same signature.
        return self.tokenizer(texts, *args, **kwargs)

    def get_chat_template(self,
                          chat_template: Optional[str] = None,
                          tools: Optional[List[Dict]] = None) -> str:
        return self.tokenizer.get_chat_template(chat_template, tools)

    def apply_chat_template(
            self, conversation: Union[List[Dict[str, str]],
                                      List[List[Dict[str, str]]]], *args,
            **kwargs) -> Union[str, List[int], List[str], List[List[int]]]:
        return self.tokenizer.apply_chat_template(conversation, *args, **kwargs)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.tokenizer})"

    @classmethod
    def from_pretrained(cls, pretrained_model_dir: Union[str, Path], **kwargs):
        pretrained_model_dir = os.fspath(pretrained_model_dir)
        # AutoTokenizer resolves the checkpoint config first, so any model_type
        # TRT-LLM overrides or gap-fills has to be in CONFIG_MAPPING by now; the
        # registration is an import side effect of tensorrt_llm._torch.configs.
        # Without this, nemotron_h checkpoints whose hybrid_override_pattern
        # carries "-" MLP layers reach the stock transformers config and die
        # with KeyError: '-' before the model is ever built.
        from huggingface_hub.errors import StrictDataclassError
        from transformers.models.auto.tokenization_auto import (
            TOKENIZER_MAPPING_NAMES, get_tokenizer_config,
            tokenizer_class_from_name)
        from transformers.tokenization_mistral_common import \
            MistralCommonBackend

        import tensorrt_llm._torch.configs  # noqa: F401

        default_legacy = kwargs.pop('_default_legacy', False)
        kwargs.pop('_online_cache_retry', None)
        auto_kwargs = dict(kwargs)
        if "subfolder" in auto_kwargs:
            auto_kwargs["subfolder"] = str(auto_kwargs.get("subfolder")
                                           or "").strip("/")
        config = kwargs.get("config")
        native = kwargs.get("mistral_format")
        tokenizer_type = kwargs.get("tokenizer_type")
        selected = (native is True
                    or TOKENIZER_MAPPING_NAMES.get(tokenizer_type)
                    == "MistralCommonBackend")
        selected = selected and tokenizer_class_from_name(
            "MistralCommonBackend") is MistralCommonBackend
        if selected and default_legacy:
            auto_kwargs.pop("legacy", None)
        detect = (native is None and tokenizer_type is None
                  and 'fix_mistral_regex' not in kwargs
                  and (config is None
                       or _config_uses_mistral_common_backend(config)))
        snapshot = None
        validate_provider = False
        if detect or native is not None or selected:
            snapshot = _resolve_hub_tekken(pretrained_model_dir,
                                           auto_kwargs,
                                           selected=selected)
        if snapshot is not None:
            auto_kwargs["revision"] = snapshot.commit
            if detect and not _is_mistral_native_dir(snapshot.path.parent):
                auto_kwargs["mistral_format"] = False
            elif detect and config is None and not snapshot.path.with_name(
                    "config.json").is_file():
                snapshot.check_files(auto_kwargs)
                metadata = get_tokenizer_config(str(snapshot.path.parent))
                validate_provider = bool(
                    metadata.get("tokenizer_class") or metadata.get("auto_map"))
                selected = not validate_provider
            if auto_kwargs.get("mistral_format") is False and kwargs.get(
                    "trust_remote_code"):
                snapshot.check_files(auto_kwargs)
        elif detect and _has_hf_tokenizer_files(pretrained_model_dir,
                                                auto_kwargs,
                                                explicit_config=config
                                                is not None):
            auto_kwargs["mistral_format"] = False

        trusted = (not selected and auto_kwargs.get("trust_remote_code")
                   and tokenizer_type is None
                   and not auto_kwargs.get("gguf_file")
                   and not os.path.isfile(pretrained_model_dir))
        try:
            with _hf_remote_code_guard(kwargs.get('trust_remote_code', False)):
                if snapshot is not None and selected:
                    tokenizer = snapshot.load(auto_kwargs, default_legacy)
                else:
                    loader = (_trusted_tokenizer_loader(pretrained_model_dir,
                                                        auto_kwargs)
                              if trusted else AutoTokenizer)
                    tokenizer = loader.from_pretrained(pretrained_model_dir,
                                                       **auto_kwargs)
        except (OSError, AttributeError, ValueError, StrictDataclassError) as e:
            if detect and _is_mistral_common_load_error(e):
                if snapshot is not None:
                    snapshot.check_files(auto_kwargs)
                else:
                    snapshot = _resolve_hub_tekken(pretrained_model_dir,
                                                   auto_kwargs,
                                                   selected=True)
                if snapshot is None:
                    raise
                selected = True
                tokenizer = snapshot.load(auto_kwargs, default_legacy)
            elif not isinstance(e, OSError) and any(
                    key in str(e)
                    for key in ("max_position_embeddings", "layer_types",
                                "layers_block_type")):
                # Skip AutoConfig when it rejects model-specific RoPE or layer fields.
                tokenizer = _fallback_to_fast_tokenizer(pretrained_model_dir, e,
                                                        **kwargs)
            else:
                raise
        if "tokenizer_object" not in auto_kwargs:
            tokenizer = maybe_fix_byte_level_tokenizer(tokenizer,
                                                       pretrained_model_dir,
                                                       **auto_kwargs)
        if type(tokenizer) is not MistralCommonBackend:
            if validate_provider:
                _validate_cached_vocabulary(tokenizer, pretrained_model_dir,
                                            auto_kwargs)
            return cls(tokenizer)
        if not os.path.exists(
                pretrained_model_dir) and cls is TransformersTokenizer:
            from tensorrt_llm._torch.models.checkpoints.mistral.tokenizer import \
                MistralTokenizer
            if snapshot is not None and not selected:
                snapshot.check_files(auto_kwargs)
            snapshot = _CachedTekken.from_path(pretrained_model_dir,
                                               Path(tokenizer._tokenizer_path))
            if Path(snapshot.relative_path).parent != Path(
                    auto_kwargs.get("subfolder") or ""):
                auto_kwargs["revision"] = snapshot.commit
                nested = _resolve_hub_tekken(pretrained_model_dir,
                                             auto_kwargs,
                                             selected=True)
                if nested is not None:
                    tokenizer = nested.load(auto_kwargs, default_legacy)
                    snapshot = nested
            tokenizer.name_or_path = pretrained_model_dir
            if isinstance(getattr(tokenizer, "init_kwargs", None), dict):
                tokenizer.init_kwargs["name_or_path"] = pretrained_model_dir
            result = MistralTokenizer(tokenizer)
            result._hub_reload_spec = (snapshot.repo_id,
                                       snapshot.commit, snapshot.relative_path,
                                       str(snapshot.path))
            return result
        return cls(tokenizer)

    def save_pretrained(self, pretrained_model_dir: str, **kwargs):
        self.tokenizer.save_pretrained(pretrained_model_dir, **kwargs)

    def clean_up_tokenization(self, out_string: str) -> str:
        return self.tokenizer.clean_up_tokenization(out_string)

    @property
    def clean_up_tokenization_spaces(self):
        return self.tokenizer.clean_up_tokenization_spaces

    @property
    def is_fast(self) -> bool:
        return self.tokenizer.is_fast

    def get_added_vocab(self) -> Dict[str, int]:
        # Assumed to be O(1) complexity
        return self.tokenizer.get_added_vocab()

    def convert_ids_to_tokens(
            self,
            ids: Union[int, List[int]],
            skip_special_tokens: bool = False) -> Union[str, List[str]]:
        inner = self.tokenizer
        if (isinstance(ids, int) or not skip_special_tokens
                or getattr(inner, "is_fast", False)):
            # Single id: no loop.  Fast tokenizer: tokenization_utils_tokenizers
            # already caches all_special_ids before the loop.  Without skip:
            # the buggy branch is short-circuited.
            return inner.convert_ids_to_tokens(
                ids, skip_special_tokens=skip_special_tokens)
        # Slow PreTrainedTokenizer.convert_ids_to_tokens in transformers 5.x
        # tests `index in self.all_special_ids` inside the per-id loop, and
        # `all_special_ids` is an @property that rebuilds the list on every
        # access via convert_tokens_to_ids(self.all_special_tokens).  The fast
        # subclass already hoists this out of the loop (see
        # tokenization_utils_tokenizers.py), but the slow base class wasn't
        # updated.  Mirror that fix using the set we cached in __init__,
        # which keeps streaming detokenization at O(1) all-special-ids cost
        # per call regardless of batch size or stream_interval.
        tokens = inner.convert_ids_to_tokens(ids, skip_special_tokens=False)
        special_ids = self._all_special_ids_set
        return [t for idx, t in zip(ids, tokens) if int(idx) not in special_ids]

    def convert_tokens_to_string(
            self,
            tokens: List[str],
            skip_special_tokens: bool = False,
            spaces_between_special_tokens: bool = True) -> str:
        # Adapted from
        # https://github.com/vllm-project/vllm/blob/v0.6.3/vllm/transformers_utils/detokenizer.py#L172
        if self.is_fast or not self.get_added_vocab():
            return self.tokenizer.convert_tokens_to_string(tokens)

        sub_texts: List[str] = []
        current_sub_text: List[str] = []
        for token in tokens:
            if skip_special_tokens and token in self._all_special_tokens_set:
                continue
            if token in self.get_added_vocab():
                if current_sub_text:
                    sub_text = self.tokenizer.convert_tokens_to_string(
                        current_sub_text)
                    sub_texts.append(sub_text)
                    current_sub_text = []
                sub_texts.append(token)
            else:
                current_sub_text.append(token)
        if current_sub_text:
            sub_text = self.tokenizer.convert_tokens_to_string(current_sub_text)
            sub_texts.append(sub_text)
        if spaces_between_special_tokens:
            return " ".join(sub_texts)
        else:
            return "".join(sub_texts)

    @functools.cached_property
    def keeps_trailing_whitespace(self) -> bool:
        """Whether this tokenizer's byte decoder preserves trailing whitespace across chunks."""
        return isinstance(getattr(self.tokenizer, "byte_decoder", None),
                          Mapping)

    @nvtx_range_debug("decode_incrementally")
    def decode_incrementally(
            self,
            token_ids: List[int],
            prev_text: Optional[str] = None,
            states: Optional[dict] = None,
            *,
            flush: bool = False,
            skip_special_tokens: bool = False,
            clean_up_tokenization_spaces: Optional[bool] = None,
            spaces_between_special_tokens: bool = True,
            stream_interval: int = 1,
            hold_trailing_whitespace: bool = False) -> Tuple[str, dict]:
        """Incremental detokenization, typically used for streaming generation.

        Args:
            token_ids (List[int]): The incremental token ids.
            prev_text (str): The previous decoded text. None if it's the first iteration.
            states (dict): A dict that saves previous states for incremental detokenization. None if it's the first iteration.
            flush (bool): Force flushing the pending tokens to decoded text.
            skip_special_tokens (bool): Whether to remove special tokens in the decoding.
            clean_up_tokenization_spaces (bool): Whether to clean up tokenization spaces.
            spaces_between_special_tokens (bool): Whether to add spaces between special tokens.
            stream_interval (int): The iteration interval to create responses under the streaming mode.
            hold_trailing_whitespace (bool): Keep buffering trailing-whitespace-only tokens
                (e.g. when a request has an excluded stop string starting with whitespace).

        Returns:
            text, states (Tuple[str, dict]): text is the current decoded text, states is the current incremental detokenization states.
            They should be passed to next incremental detokenization iteration, if any.
        """
        # HF incremental detokenization implementation is faster than TRTLLM when stream_interval is smaller.
        if (TLLM_INCREMENTAL_DETOKENIZATION_BACKEND == "TRTLLM"
                or stream_interval >= TLLM_STREAM_INTERVAL_THRESHOLD
                or spaces_between_special_tokens is False
                or not hasattr(self.tokenizer, "_tokenizer")):
            return self.trtllm_decode_incrementally(
                token_ids,
                prev_text,
                states,
                flush=flush,
                skip_special_tokens=skip_special_tokens,
                clean_up_tokenization_spaces=clean_up_tokenization_spaces,
                spaces_between_special_tokens=spaces_between_special_tokens,
                hold_trailing_whitespace=hold_trailing_whitespace)
        else:
            return self.hf_decode_incrementally(
                token_ids,
                prev_text,
                states,
                flush=flush,
                skip_special_tokens=skip_special_tokens,
                clean_up_tokenization_spaces=clean_up_tokenization_spaces)

    def _streaming_tokens(self, ids: list[int],
                          skip_special_tokens: bool) -> list[str]:
        return cast(
            list[str],
            self.convert_ids_to_tokens(ids,
                                       skip_special_tokens=skip_special_tokens))

    def trtllm_decode_incrementally(
            self,
            token_ids: List[int],
            prev_text: Optional[str] = None,
            states: Optional[dict] = None,
            *,
            flush: bool = False,
            skip_special_tokens: bool = False,
            clean_up_tokenization_spaces: Optional[bool] = None,
            spaces_between_special_tokens: bool = True,
            hold_trailing_whitespace: bool = False) -> Tuple[str, dict]:
        # Adapted from
        # https://github.com/vllm-project/vllm/blob/v0.6.3/vllm/transformers_utils/detokenizer.py#L238
        if prev_text is None:
            prev_text = ""

        if states is None:
            states = {}
        last_new_tokens = states.pop('last_new_tokens', [])
        pending_tokens = states.pop('pending_tokens', [])

        if len(last_new_tokens) > 0:
            last_new_text = self.convert_tokens_to_string(
                last_new_tokens,
                skip_special_tokens=skip_special_tokens,
                spaces_between_special_tokens=spaces_between_special_tokens)
        else:
            last_new_text = ""

        new_tokens = self._streaming_tokens(
            token_ids, skip_special_tokens=skip_special_tokens)
        # filter out None tokens
        if None in new_tokens:
            logger.warning(
                "An unexpected \"None\" token was generated. This may be caused by a generated token ID being out of the "
                "tokenizer's vocabulary. Filtering out \"None\" tokens from the newly generated tokens."
            )
            new_tokens = [token for token in new_tokens if token is not None]
        pending_tokens.extend(new_tokens)

        curr_new_text = self.convert_tokens_to_string(
            last_new_tokens + pending_tokens,
            skip_special_tokens=skip_special_tokens,
            spaces_between_special_tokens=spaces_between_special_tokens)
        if clean_up_tokenization_spaces is None:
            clean_up_tokenization_spaces = self.clean_up_tokenization_spaces
        # Release trailing whitespace immediately for byte-level tokenizers
        # unless cleanup lookahead or a whitespace-prefixed stop string needs holdback.
        release_trailing_whitespace = (not hold_trailing_whitespace
                                       and not clean_up_tokenization_spaces
                                       and self.keeps_trailing_whitespace)
        compare_curr = (curr_new_text if release_trailing_whitespace else
                        curr_new_text.rstrip())
        compare_last = (last_new_text if release_trailing_whitespace else
                        last_new_text.rstrip())
        if not flush and (len(compare_curr) <= len(compare_last)
                          or curr_new_text.endswith("\ufffd")):
            return prev_text, {
                'last_new_tokens': last_new_tokens,
                'pending_tokens': pending_tokens
            }

        # Remove the part of last_new_text
        curr_new_text = curr_new_text[len(last_new_text):]
        if clean_up_tokenization_spaces:
            curr_new_text = self.clean_up_tokenization(curr_new_text)
        return prev_text + curr_new_text, {'last_new_tokens': pending_tokens}

    def hf_decode_incrementally(
        self,
        token_ids: List[int],
        prev_text: Optional[str] = None,
        states: Optional[dict] = None,
        *,
        flush: bool = False,
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: Optional[bool] = None
    ) -> Tuple[str, dict]:
        """Incremental detokenization with the HF ``DecodeStream``.

        ``DecodeStream.step`` returns ``None`` while a token cannot be decoded
        on its own yet (e.g. the first byte-level piece of a multi-byte UTF-8
        character), and has no way to release what it is holding. The ids it
        holds are tracked in ``states['pending_ids']``, along with the last id
        that did produce text, so that ``flush`` -- set on the final response
        of a request -- can emit the held-back text the way a full decode of
        the output would, instead of silently dropping it.
        """
        if states is None:
            states = {
                'decode_stream':
                DecodeStream(skip_special_tokens=skip_special_tokens)
            }

        decode_stream = states.get('decode_stream')
        pending_ids = states.setdefault('pending_ids', [])
        results = []
        for tid in token_ids:
            try:
                result = decode_stream.step(self.tokenizer._tokenizer, tid)
            except Exception as error:
                # PyO3 exposes tokenizers' DecodeStreamError as a plain Exception.
                if not str(error).startswith(
                        _HF_DECODE_STREAM_INVALID_PREFIX_ERROR):
                    raise
                logger.warning(
                    "HF DecodeStream encountered an invalid prefix while decoding token %d. "
                    "Resetting the decode stream.", tid)
                decode_stream = DecodeStream(
                    skip_special_tokens=skip_special_tokens)
                states['decode_stream'] = decode_stream
                pending_ids.clear()
                states.pop('last_decoded_id', None)
                result = decode_stream.step(self.tokenizer._tokenizer, tid)
            if result is None:
                pending_ids.append(tid)
            else:
                results.append(result)
                pending_ids.clear()
                states['last_decoded_id'] = tid
        if flush and pending_ids:
            results.append(
                self._decode_pending_tail(states.get('last_decoded_id'),
                                          pending_ids, skip_special_tokens))
            pending_ids.clear()
        curr_new_text = "".join(results)
        if clean_up_tokenization_spaces is None:
            clean_up_tokenization_spaces = self.clean_up_tokenization_spaces
        if clean_up_tokenization_spaces:
            curr_new_text = self.clean_up_tokenization(curr_new_text)

        if prev_text is None:
            return curr_new_text, states
        else:
            return prev_text + curr_new_text, states

    def _decode_pending_tail(self, last_decoded_id: Optional[int],
                             pending_ids: List[int],
                             skip_special_tokens: bool) -> str:
        """Text a full decode would add for the ids ``DecodeStream`` still holds.

        The ids are decoded after the last id that already produced text, and
        only the part past that id's own text is returned, so decoders that
        depend on the previous token (e.g. a leading-space rule) see the same
        context the stream did. Space clean-up is left to the caller, which
        applies it to the streamed text as a whole.
        """
        kwargs = {
            'skip_special_tokens': skip_special_tokens,
            'clean_up_tokenization_spaces': False,
        }
        if last_decoded_id is None:
            return self.tokenizer.decode(pending_ids, **kwargs)
        prefix = self.tokenizer.decode([last_decoded_id], **kwargs)
        text = self.tokenizer.decode([last_decoded_id] + pending_ids, **kwargs)
        if text.startswith(prefix):
            return text[len(prefix):]
        return self.tokenizer.decode(pending_ids, **kwargs)


def _load_mistral_common_tokenizer(
        model_dir: Union[str, Path],
        trust_remote_code: bool = True,
        use_fast: bool = True) -> Optional[TokenizerBase]:
    """Load a Mistral-native checkpoint directory through ``MistralTokenizer``.

    A directory that ships mistral-common's ``tekken.json`` is Mistral-native
    unless it is also a complete HF checkpoint, with both ``config.json`` and
    ``tokenizer.json``. A native directory is read through the
    ``mistral_common`` alias, exactly as ``custom_tokenizer="mistral_common"``
    would read it, even when it also ships HF tokenizer files, so that every
    reader of the directory tokenizes as mistral-common does. AutoTokenizer
    would convert a bare ``tekken.json`` into a fast tokenizer whose ids lack
    the special-token offset and whose ``encode`` prepends no BOS.

    Args:
        model_dir: The checkpoint or tokenizer directory.
        trust_remote_code: Whether to trust remote code.
        use_fast: Whether to use the fast tokenizer.

    Returns:
        The ``MistralTokenizer`` of a Mistral-native directory, or None for any
        other path, which keeps the AutoTokenizer route.
    """
    model_dir = Path(model_dir)
    if not _is_mistral_native_dir(model_dir):
        return None
    return load_custom_tokenizer("mistral_common",
                                 str(model_dir),
                                 trust_remote_code=trust_remote_code,
                                 use_fast=use_fast)


def tokenizer_factory(obj: Optional[Union[str, Path, PreTrainedTokenizerBase,
                                          TokenizerBase]] = None,
                      **kwargs) -> Optional[TokenizerBase]:
    if obj is None:
        return None
    elif isinstance(obj, (str, Path)):
        default_kwargs = {
            'legacy': False,
            'padding_side': 'left',
            'truncation_side': 'left',
            'trust_remote_code': True,
            'use_fast': True,
        }
        default_kwargs.update(kwargs)
        if (tokenizer := _load_mistral_common_tokenizer(
                obj,
                trust_remote_code=default_kwargs['trust_remote_code'],
                use_fast=default_kwargs['use_fast'])) is not None:
            return tokenizer
        return TransformersTokenizer.from_pretrained(obj,
                                                     _default_legacy='legacy'
                                                     not in kwargs,
                                                     **default_kwargs)
    elif isinstance(obj, TokenizerBase):
        return obj
    elif isinstance(obj, PreTrainedTokenizerBase):
        return TransformersTokenizer(obj)
    else:
        raise TypeError(f"Unrecognized tokenizer {obj}")


def _is_byte_level_vocab(tokenizer) -> bool:
    """Whether vocabulary strings use the byte-to-unicode mapping (" " is "Ġ").

    Some tiktoken tokenizers (e.g. Kimi's) expose their vocabulary that way,
    like byte-level BPE tokenizers; xgrammar must then decode it as byte-level
    or no grammar can match a space or a multi-byte character.
    """
    ids = tokenizer.encode(" ", add_special_tokens=False)
    return bool(ids) and tokenizer.convert_ids_to_tokens(ids)[0] == "Ġ"


def _xgrammar_tokenizer_info(tokenizer):
    # Reference: https://github.com/mlc-ai/xgrammar/blob/b9a16de54e1e0eff58da14c65750414cceaf1a6f/python/xgrammar/tokenizer_info.py#L133
    if isinstance(tokenizer, TokenizerBase):
        tokenizer = tokenizer.tokenizer

    stop_token_ids = [tokenizer.eos_token_id]

    try:
        encoded_vocab = tokenizer.get_vocab()
        encoded_vocab = [
            token
            for token, _ in sorted(encoded_vocab.items(), key=lambda x: x[1])
        ]
    except AttributeError as e:
        msg = (
            f"Cannot get the vocabulary of the tokenizer {type(tokenizer)}. The tokenizer "
            "should have a get_vocab method.")
        raise ValueError(msg) from e

    if isinstance(tokenizer, PreTrainedTokenizerFast):
        backend_str = tokenizer.backend_tokenizer.to_str()
        return {
            "encoded_vocab": encoded_vocab,
            "tokenizer_str": backend_str,
            "stop_token_ids": stop_token_ids
        }
    elif ("vocab_file" in tokenizer.vocab_files_names
          and "tiktoken" in tokenizer.vocab_files_names["vocab_file"]):
        return {
            "encoded_vocab":
            encoded_vocab,
            "stop_token_ids":
            stop_token_ids,
            "vocab_type":
            "byte_level" if _is_byte_level_vocab(tokenizer) else "raw",
        }
    else:
        raise ValueError(f"Unsupported tokenizer type: {type(tokenizer)}")


def _llguidance_tokenizer_info(tokenizer):
    tokenizer_info = _xgrammar_tokenizer_info(tokenizer)
    if tokenizer_info.get("tokenizer_str") is None:
        raise ValueError("missing tokenizer_str")
    return tokenizer_info


def maybe_register_transformers_modules_by_value():
    '''Register transformers dynamic modules for by-value serialization.

    With trust_remote_code, AutoTokenizer.from_pretrained may create dynamic
    modules cached at $HOME/.cache/huggingface/modules/transformers_modules/.
    These modules are node-local and won't exist on other nodes in multi-node
    setups. This function registers them with cloudpickle for by-value
    serialization, so that objects from these modules can be pickled and
    sent to other nodes without needing the module files there.

    References:
        https://github.com/vllm-project/vllm/pull/6751
        https://github.com/cloudpipe/cloudpickle#overriding-pickles-serialization-mechanism-for-importable-constructs
    '''
    try:
        import transformers_modules
    except ImportError:
        # No dynamic modules were created, nothing to register.
        return

    try:
        import cloudpickle
        cloudpickle.register_pickle_by_value(transformers_modules)
    except ImportError:
        logger.warning(
            "cloudpickle is not installed. Objects from trust_remote_code "
            "dynamic modules may not be serializable across nodes in "
            "multi-node setups. Install cloudpickle to fix this: "
            "pip install cloudpickle")
    except Exception as e:
        logger.warning(f"Failed to register transformers_modules for by-value "
                       f"serialization: {e}")


def _ensure_gpt2_bytes_to_unicode_compat() -> None:
    """Restore ``bytes_to_unicode`` on ``transformers.models.gpt2.tokenization_gpt2``.

    transformers 5.x removed it from that module, but some ``trust_remote_code``
    tokenizers (e.g. Kimi-K2's ``tokenization_kimi.py``) still import it from
    the legacy location. The function survives under
    ``transformers.convert_slow_tokenizer``.
    """
    try:
        from transformers.models.gpt2 import tokenization_gpt2
        if hasattr(tokenization_gpt2, "bytes_to_unicode"):
            return
        from transformers.convert_slow_tokenizer import bytes_to_unicode
    except ImportError:
        return
    tokenization_gpt2.bytes_to_unicode = bytes_to_unicode


def load_hf_tokenizer(model_dir: str,
                      trust_remote_code: bool = True,
                      use_fast: bool = True,
                      **kwargs) -> Optional[TransformersTokenizer]:
    ''' Load a tokenizer from a Hugging Face model directory.

    Args:
        model_dir (str): The model directory.
        trust_remote_code (bool): Whether to trust the remote code.
        use_fast (bool): Whether to use the fast tokenizer.

    Returns:
        A TransformersTokenizer object if the tokenizer is loaded successfully.
        A Mistral-native directory (tekken.json, and not both config.json and
        tokenizer.json) loads as MistralTokenizer, a TransformersTokenizer
        subclass.
    '''

    _ensure_gpt2_bytes_to_unicode_compat()

    if (tokenizer :=
            _load_mistral_common_tokenizer(model_dir,
                                           trust_remote_code=trust_remote_code,
                                           use_fast=use_fast)) is not None:
        return tokenizer

    try:
        tokenizer = TransformersTokenizer.from_pretrained(
            model_dir,
            legacy=False,
            padding_side='left',
            truncation_side='left',
            trust_remote_code=trust_remote_code,
            use_fast=use_fast,
            _default_legacy=True,
            **kwargs)
        if trust_remote_code:
            maybe_register_transformers_modules_by_value()
        return tokenizer
    except (OSError, ValueError) as e:
        logger.warning(
            f"Failed to load hf tokenizer from hub for {model_dir}: {e}. "
            f"The model may be gated and the token is unavailable in this "
            f"environment. Retrying with local cache...")
    except Exception:
        raise

    # Same code block as before but with the specific usage of local_files_only to check if the tokenizer is available locally.
    # Can come in handy in cases like when the model is in a gated repo, was correctly downloaded locally but the environment has no HF Auth Key present.
    # See https://github.com/NVIDIA/TensorRT-LLM/issues/12805 for more details.
    try:
        kwargs['local_files_only'] = True
        tokenizer = TransformersTokenizer.from_pretrained(
            model_dir,
            legacy=False,
            padding_side='left',
            truncation_side='left',
            trust_remote_code=trust_remote_code,
            use_fast=use_fast,
            _default_legacy=True,
            **kwargs)
        if trust_remote_code:
            maybe_register_transformers_modules_by_value()
        return tokenizer
    except (OSError, ValueError) as e:
        logger.warning(
            f"Failed to load hf tokenizer from local cache for {model_dir}: {e}"
        )
    return None


def load_custom_tokenizer(
    tokenizer_identifier: str,
    model_dir: Union[str, Path],
    trust_remote_code: bool = True,
    use_fast: bool = True,
    **kwargs,
) -> TokenizerBase:
    """Load a custom tokenizer class by import path or alias.

    Args:
        tokenizer_identifier: Either a built-in alias (e.g., 'deepseek_v32')
            or a fully-qualified import path (e.g.,
            'tensorrt_llm.tokenizer.deepseek_v32.DeepseekV32Tokenizer').
        model_dir: The model directory to load the tokenizer from.
        trust_remote_code: Whether to trust remote code.
        use_fast: Whether to use the fast tokenizer.
        **kwargs: Forwarded to the tokenizer class's `from_pretrained`
            (e.g. `padding_side`).

    Returns:
        An instance of the custom tokenizer class.

    Raises:
        ValueError: If the identifier is neither a registered alias nor a
            dotted import path, or if the tokenizer cannot be loaded due to
            an import failure or a missing class.
    """
    # A dotless identifier that is not a registered alias would otherwise
    # be split as an import path and fail inside `rsplit` with an unhelpful
    # "not enough values to unpack"; name the actual problem instead.
    if (tokenizer_identifier not in TOKENIZER_ALIASES
            and '.' not in tokenizer_identifier):
        raise ValueError(
            f"Failed to load custom tokenizer '{tokenizer_identifier}': "
            f"unknown alias. Known aliases: {sorted(TOKENIZER_ALIASES)}. "
            "Expected format: 'module.path.ClassName' or a recognized alias.")

    # Resolve aliases to full import paths
    import_path = TOKENIZER_ALIASES.get(tokenizer_identifier,
                                        tokenizer_identifier)

    try:
        module_path, class_name = import_path.rsplit('.', 1)
        module = importlib.import_module(module_path)
        tokenizer_class = getattr(module, class_name)
        return tokenizer_class.from_pretrained(
            model_dir,
            trust_remote_code=trust_remote_code,
            use_fast=use_fast,
            **kwargs)
    except (ValueError, ImportError, AttributeError) as e:
        raise ValueError(
            f"Failed to load custom tokenizer '{tokenizer_identifier}': {e}. "
            "Expected format: 'module.path.ClassName' or a recognized alias."
        ) from e
