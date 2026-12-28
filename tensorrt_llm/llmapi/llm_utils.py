# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import transformers
from pydantic import BaseModel

from .._errors import ConfigInputError, ModelLoadError, UnsupportedError
from .._utils import global_mpi_rank, local_mpi_rank, mpi_rank
# yapf: disable
from ..bindings.executor import (CapacitySchedulerPolicy, ContextChunkingPolicy,
                                 KvCacheRetentionConfig)
from ..checkpoint_format import CheckpointFormat
# yapf: enable
from ..executor.mpi_session import MpiSession
from ..logger import logger
from ..models.modeling_utils import QuantAlgo, QuantConfig
from ..models.quant_config_utils import \
    update_quant_config_from_compressed_tensors
from ..quantization.modelopt_config import (is_foreign_hf_quant_config,
                                            is_modelopt_quant_config,
                                            read_modelopt_quant_config,
                                            reject_checkpoint_nvfp4_plus,
                                            warn_if_inline_diverges)
# yapf: disable
from .llm_args import (CalibConfig, CudaGraphConfig, DecodeCudaGraphConfig,
                       DFlashDecodingConfig, DraftTargetDecodingConfig,
                       Eagle3DecodingConfig, EagleDecodingConfig,
                       EncodeCudaGraphConfig, KvCacheConfig, KVEventsConfig,
                       LlmArgs, MTPDecodingConfig, NGramDecodingConfig,
                       SchedulerConfig, TorchLlmArgs,
                       UserProvidedDecodingConfig, _ModelWrapper,
                       _ParallelConfig, update_llm_args_with_extra_dict,
                       update_llm_args_with_extra_options)
# yapf: enable
from .tokenizer import TransformersTokenizer, load_hf_tokenizer
# TODO[chunweiy]: move the following symbols back to utils scope, and remove the following import
from .utils import (download_hf_model, download_hf_partial,
                    print_traceback_on_error)

_REMOTE_METADATA_PATTERNS: list[str] = [
    "config.json",
    "generation_config.json",
    "tokenizer*",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab*",
    "merges.txt",
    "*.model",
    "*.tiktoken",
    "chat_template*",
    "*.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "image_processor_config.json",
    "video_preprocessor_config.json",
    "feature_extractor_config.json",
    "tekken.json",
    "params.json",
]


def tokenizer_source(spec: object) -> Path | str | None:
    """Normalize a tokenizer or model specification for source comparison.

    Args:
        spec: Local directory path, HuggingFace Hub repo identifier, or other value.

    Returns:
        Resolved ``Path`` when ``spec`` points to an existing local directory, a
        trimmed Hub identifier string with trailing slashes removed, or ``None``
        when ``spec`` is empty or not a ``str``/``Path``.
    """
    if not isinstance(spec, (str, Path)) or not (raw := str(spec).strip()):
        return None
    path = Path(os.path.expanduser(raw))
    return path.resolve() if path.is_dir() else raw.rstrip("/")


def resolve_remote_tokenizer_dir(
    tokenizer_spec: str | Path,
    *,
    model_spec: object,
    revision: str | None,
    tokenizer_revision: str | None,
    trust_remote_code: bool,
    strict_revision: bool = True,
) -> Path | None:
    """Resolve a tokenizer directory by downloading metadata files without weights.

    Args:
        tokenizer_spec: Local tokenizer directory or HuggingFace Hub repo ID.
        model_spec: Associated model directory or Hub repo ID; used to inherit
            ``revision`` when ``tokenizer_spec`` refers to the same source.
        revision: Optional model revision pin inherited when ``tokenizer_revision``
            is unset and ``tokenizer_spec`` matches ``model_spec``.
        tokenizer_revision: Explicit tokenizer revision pin (takes precedence over
            ``revision``).
        trust_remote_code: Whether to also download ``*.py`` files for custom
            tokenizers.
        strict_revision: When ``True`` and a revision pin is active, raise
            ``ValueError`` if downloading or resolving the pinned snapshot fails;
            when ``False`` (or unpinned), log a warning and return ``None``.

    Returns:
        Local directory ``Path`` containing tokenizer metadata, or ``None`` when
        ``tokenizer_spec`` is a non-existent local-looking path or metadata
        download fails in non-strict/unpinned mode.

    Raises:
        ValueError: If ``strict_revision`` is ``True``, an effective revision pin is
            present, and the Hub metadata snapshot cannot be resolved to a directory.
    """
    source = tokenizer_source(tokenizer_spec)
    if isinstance(source, Path):
        return source
    if not source or source.startswith((".", "/", "~")):
        return None

    from huggingface_hub.errors import HfHubHTTPError

    from .utils import download_hf_partial as download_metadata

    download_errors: tuple[type[Exception], ...] = (
        OSError,
        RuntimeError,
        ValueError,
        HfHubHTTPError,
    )
    try:
        from httpx import HTTPError as HttpxError
    except ImportError:
        pass
    else:
        download_errors = (*download_errors, HttpxError)

    same_as_model = source == tokenizer_source(model_spec)
    pin = tokenizer_revision or (revision if same_as_model else None)
    patterns = list(_REMOTE_METADATA_PATTERNS)
    if trust_remote_code:
        patterns.append("*.py")
    try:
        snapshot = download_metadata(source,
                                     allow_patterns=patterns,
                                     revision=pin)
    except download_errors as exc:
        if strict_revision and pin is not None:
            raise ValueError(
                f"Failed to resolve tokenizer snapshot for {source!r} "
                f"at revision {pin!r}: {exc}") from exc
        logger.warning(
            f"Failed to download tokenizer metadata for {source!r}: {exc}")
        return None
    if snapshot.is_dir():
        return snapshot
    if strict_revision and pin is not None:
        raise ValueError(
            f"Tokenizer snapshot for {source!r} at revision {pin!r} "
            f"did not resolve to a local directory: {snapshot}")
    return None


class ModelLoader:
    """The ModelLoader is used to build an end-to-end model for a single-gpu.

    It accepts model name or a local model dir, and will download the model if necessary.
    """

    def __init__(self, llm_args: LlmArgs):
        self.llm_args = llm_args

        self.model_obj = _ModelWrapper(self.llm_args.model)
        self.speculative_model_obj = _ModelWrapper(
            self.llm_args.speculative_model
        ) if self.llm_args.speculative_model is not None else None

        self.rank = mpi_rank()
        self.global_rank = global_mpi_rank()
        self.mapping = llm_args.parallel_config.to_mapping()

        # For model from hub, the _model_dir is None, and will updated once downloaded
        self._model_dir: Optional[
            Path] = self.model_obj.model_dir if self.model_obj.is_local_model else None

        self._speculative_model_dir: Optional[
            Path] = self.speculative_model_obj.model_dir if self.speculative_model_obj is not None and self.speculative_model_obj.is_local_model else None

    def _apply_modelopt_quant_config(self, hf_quant_config: Dict[str, Any],
                                     explicit_kv_cache_quant_algo) -> None:
        """Apply a normalized modelopt ``quantization`` inner dict onto ``self.llm_args.quant_config``.

        Pops the well-known fields, validates them, then forwards any
        remaining ``QuantConfig`` fields (e.g. AWQ ``has_zero_point`` /
        ``pre_quant_scale``) via setattr.
        """
        quant_config = self.llm_args.quant_config
        hf_quant_algo = hf_quant_config.pop("quant_algo", None)
        if hf_quant_algo is None:
            raise ModelLoadError(
                "Pre-quantized checkpoint must have quant_algo.")
        reject_checkpoint_nvfp4_plus(hf_quant_algo,
                                     "The checkpoint quantization config")
        hf_quant_algo = QuantAlgo(hf_quant_algo)
        if quant_config.quant_algo is None:
            logger.info(
                f"Setting quant_algo={hf_quant_algo} from HF quant config.")
            quant_config.quant_algo = hf_quant_algo
        elif quant_config.quant_algo != hf_quant_algo:
            raise ConfigInputError(
                f"Specified quant_algo={quant_config.quant_algo}, conflicting with quant_algo={hf_quant_algo} from HF quant config.",
                hint="Remove quant_config.quant_algo; the quantization of a "
                "pre-quantized checkpoint is read from the checkpoint.")

        hf_kv_cache_quant_algo = hf_quant_config.pop("kv_cache_quant_algo",
                                                     None)
        if hf_kv_cache_quant_algo is not None:
            hf_kv_cache_quant_algo = QuantAlgo(hf_kv_cache_quant_algo)
            if explicit_kv_cache_quant_algo is not None:
                if explicit_kv_cache_quant_algo != hf_kv_cache_quant_algo:
                    logger.warning(
                        f"Overriding checkpoint kv_cache_quant_algo={hf_kv_cache_quant_algo} with explicit kv_cache_config.dtype={explicit_kv_cache_quant_algo}."
                    )
                quant_config.kv_cache_quant_algo = explicit_kv_cache_quant_algo
            elif quant_config.kv_cache_quant_algo is None:
                logger.info(
                    f"Setting kv_cache_quant_algo={hf_kv_cache_quant_algo} from HF quant config."
                )
                quant_config.kv_cache_quant_algo = hf_kv_cache_quant_algo
            elif quant_config.kv_cache_quant_algo != hf_kv_cache_quant_algo:
                raise ConfigInputError(
                    f"Specified kv_cache_quant_algo={quant_config.kv_cache_quant_algo}, conflicting with kv_cache_quant_algo={hf_kv_cache_quant_algo} from HF quant config.",
                    hint="Set the KV cache format with kv_cache_config.dtype, "
                    "which overrides the checkpoint's.")
        else:
            if quant_config.kv_cache_quant_algo not in [
                    None, QuantAlgo.FP8, QuantAlgo.NVFP4
            ]:
                raise UnsupportedError(
                    f"Only kv_cache_quant_algo={QuantAlgo.FP8} or {QuantAlgo.NVFP4} is allowed for pre-quantized checkpoint, got {quant_config.kv_cache_quant_algo}."
                )

        # quantized_layers is handled separately (e.g. via LayerQuantConfig
        # in PretrainedConfig for TRT, or _torch/model_config.py for PyTorch)
        hf_quant_config.pop("quantized_layers", None)

        quant_config_fields = set(quant_config.model_fields.keys())
        for key, value in hf_quant_config.items():
            if key not in quant_config_fields:
                logger.warning(
                    f"Ignoring unknown field '{key}' from HF quant config (not a QuantConfig field)."
                )
                continue
            logger.info(
                f"Setting {key}={str(value)[:100]}{'...' if len(str(value)) > 100 else ''} from HF quant config."
            )
            setattr(quant_config, key, value)
        self.llm_args.quant_config = quant_config

    def _is_mistral_large4_checkpoint(self) -> bool:
        """Whether the model is a Mistral-Large-4 checkpoint read in the Mistral-native format."""
        if self.llm_args.checkpoint_format not in (
                CheckpointFormat.MISTRAL, CheckpointFormat.MISTRAL_LARGE_3):
            return False
        from .._torch.models.checkpoints.mistral.config_loader import \
            is_mistral_large4_checkpoint
        return is_mistral_large4_checkpoint(self._model_dir)

    def _update_from_hf_quant_config(self) -> bool:
        """Update quant_config from the config file of pre-quantized HF checkpoint.

        Returns:
            prequantized (bool): Whether the checkpoint is pre-quantized.
        """
        kv_cache_dtype = self.llm_args.kv_cache_config.dtype
        explicit_kv_cache_quant_algo = {
            "fp8": QuantAlgo.FP8,
            "fp8_ds_mla": QuantAlgo.FP8,
            "nvfp4": QuantAlgo.NVFP4,
            "mixed_nvfp4_fp8": QuantAlgo.FP8,
        }.get(kv_cache_dtype)
        requires_global_quant_config_fallback = False

        hf_quant_config_path = f"{self._model_dir}/hf_quant_config.json"
        if os.path.exists(hf_quant_config_path):
            with open(hf_quant_config_path, "r") as f:
                hf_quant_config_raw = json.load(f)
            if is_foreign_hf_quant_config(hf_quant_config_raw):
                # The model implementation reads the checkpoint's own format;
                # the inline config.json block does not apply either.
                logger.info(
                    "hf_quant_config.json declares quant_method="
                    f"{hf_quant_config_raw['quant_method']!r}, which is not a "
                    "ModelOpt config; leaving the checkpoint's quantization to "
                    "the model implementation")
                return False
            logger.info(
                f"Found {hf_quant_config_path}, pre-quantized checkpoint is used."
            )
            normalized = read_modelopt_quant_config(hf_quant_config_raw)
            # Cross-check against inline config.json.quantization_config if any.
            # Done before _apply_modelopt_quant_config since the apply step
            # mutates ``normalized`` via ``.pop()``.
            try:
                with open(f"{self._model_dir}/config.json", "r") as f:
                    warn_if_inline_diverges(
                        normalized,
                        json.load(f).get("quantization_config"),
                        source_file="hf_quant_config.json",
                    )
            except FileNotFoundError:
                pass
            if normalized.get("quant_algo") is None:
                if normalized.get("quantized_layers") is not None:
                    requires_global_quant_config_fallback = True
                    logger.info(
                        "hf_quant_config.json does not set a global quant_algo; "
                        "falling back to config.json or model_kwargs for global "
                        "quantization.")
                else:
                    raise ModelLoadError(
                        "Pre-quantized checkpoint must have quant_algo.")
            else:
                self._apply_modelopt_quant_config(normalized,
                                                  explicit_kv_cache_quant_algo)
                return True

        hf_config_path = f"{self._model_dir}/config.json"
        hf_quant_config = None
        hf_config = None
        if self._is_mistral_large4_checkpoint():
            # Its params.json states the ModelOpt quantization a config.json
            # would.
            from .._torch.models.checkpoints.mistral.config_loader import \
                MistralConfigLoader
            hf_config = MistralConfigLoader().load_pretrained_config(
                self._model_dir).to_dict()
            hf_config_path = f"{self._model_dir}/params.json"
        elif os.path.exists(hf_config_path):
            with open(hf_config_path, "r") as f:
                hf_config = json.load(f)
        if hf_config is not None:
            hf_quant_config = hf_config.get("quantization_config", None)
            if hf_quant_config is not None:
                logger.info(
                    f"Found quantization_config field in {hf_config_path}, pre-quantized checkpoint is used."
                )
        if self.llm_args.model_kwargs is not None and "quantization_config" in self.llm_args.model_kwargs:
            logger.info(
                f"Update hf_quant_config from model_kwargs: quantization_config={self.llm_args.model_kwargs['quantization_config']} (previous value: {hf_quant_config})"
            )
            hf_quant_config = self.llm_args.model_kwargs["quantization_config"]
        elif hf_quant_config is not None:
            logger.info(
                f"Use quantization_config from {hf_config_path}: quantization_config={hf_quant_config}"
            )

        if requires_global_quant_config_fallback and hf_quant_config is None:
            raise ModelLoadError(
                "hf_quant_config.json does not set a global quant_algo and no "
                "quantization_config fallback was found.")

        if hf_quant_config is not None:
            if is_modelopt_quant_config(hf_quant_config):
                self._apply_modelopt_quant_config(
                    read_modelopt_quant_config(hf_quant_config),
                    explicit_kv_cache_quant_algo)
                return True
            quant_config = self.llm_args.quant_config
            # DeepSeek V3 FP8 ckpt
            if hf_quant_config.get("quant_method") == "fp8":
                if hf_quant_config.get("weight_block_size") is not None:
                    quant_config.quant_algo = QuantAlgo.FP8_BLOCK_SCALES
                    quant_config.group_size = hf_quant_config[
                        "weight_block_size"][0]
                    quant_config.exclude_modules = ["*eh_proj"]
                else:
                    # Ministral 3 static quant
                    quant_config.quant_algo = QuantAlgo.FP8
            elif hf_quant_config.get("quant_method") == "mxfp4":
                from .._torch.model_config import ModelConfig
                quant_config.quant_algo = ModelConfig.get_mxfp4_quant_algo(
                    self.llm_args.moe_config.backend,
                    moe_tactic=self.llm_args.moe_config.tactic)
                quant_config.group_size = 32
                quant_config.exclude_modules = [
                    'block.*.attn.out', 'block.*.mlp.gate', 'block.*.attn.qkv',
                    'embedding', 'unembedding'
                ]
            # MXFP8 checkpoints (e4m3 weights + UE8M0 1x32 block scales, dynamic
            # MXFP8 acts).
            elif hf_quant_config.get("quant_method") == "mxfp8":
                quant_config.quant_algo = QuantAlgo.MXFP8
                block_size = hf_quant_config.get("weight_block_size", [1, 32])
                # MXFP8 uses 1x32 blocks along the K dim; group_size is the K
                # block (32).
                assert tuple(block_size) == (1, 32), (
                    f"MXFP8 only supports weight_block_size=[1,32], got {block_size}"
                )
                quant_config.group_size = block_size[1]

                # Layers the producer left in BF16.
                ignored = hf_quant_config.get("ignored_layers", [])
                hf_exclude_modules = hf_quant_config.get(
                    'modules_to_not_convert', None)
                if hf_exclude_modules is not None:
                    quant_config.exclude_modules = list(
                        dict.fromkeys(hf_exclude_modules + ignored))
                else:
                    quant_config.exclude_modules = list(ignored)
            # NOTE: This is for llm-compressor's quantized checkpoints.
            elif hf_quant_config.get("quant_method") == "compressed-tensors":
                update_quant_config_from_compressed_tensors(
                    quant_config, hf_quant_config)
            elif hf_quant_config.get("quant_method") == "nvfp4":
                quant_config.quant_algo = QuantAlgo.NVFP4
                group_size = hf_quant_config.get("group_size", 16)
                assert group_size == 16, "NVFP4 only supports group_size=16"
                quant_config.group_size = group_size
                default_exclude = ['*.mlp.gate', 'lm_head']

                hf_exclude_modules = hf_quant_config.get(
                    'modules_to_not_convert', None)
                if hf_exclude_modules is not None:
                    quant_config.exclude_modules = list(
                        dict.fromkeys(hf_exclude_modules + default_exclude))
                else:
                    quant_config.exclude_modules = default_exclude
            elif hf_quant_config.get("quant_method") is None:
                # quantization_config present but quant_method is null → not
                # pre-quantized; tell caller so calibration is not skipped.
                return False
            else:
                raise NotImplementedError(
                    f"Unsupported quantization_config: {hf_quant_config}.")

            return True

        return False

    @staticmethod
    def load_hf_tokenizer(model_dir,
                          trust_remote_code: bool = True,
                          use_fast: bool = True,
                          **kwargs) -> Optional[TransformersTokenizer]:
        if (tokenizer := load_hf_tokenizer(model_dir, trust_remote_code,
                                           use_fast, **kwargs)) is not None:
            return tokenizer
        else:
            logger.warning(f"Failed to load tokenizer from {model_dir}")
            return None

    @staticmethod
    def load_hf_generation_config(
            model_dir, **kwargs) -> Optional[transformers.GenerationConfig]:
        try:
            return transformers.GenerationConfig.from_pretrained(
                model_dir, **kwargs)
        except Exception as e:
            logger.warning(
                f"Failed to load hf generation config from {model_dir}, encountered error: {e}"
            )
            return None

    @staticmethod
    def load_hf_generation_config_dict(
            model_dir: Union[str, Path]) -> Dict[str, Any]:
        """Load only values explicitly present in generation_config.json."""
        generation_config_path = Path(model_dir) / "generation_config.json"
        try:
            with open(generation_config_path, "r") as config_file:
                generation_config = json.load(config_file)
        except FileNotFoundError:
            return {}
        except (OSError, json.JSONDecodeError) as e:
            logger.warning(
                f"Failed to load generation config values from {generation_config_path}, encountered error: {e}"
            )
            return {}

        if not isinstance(generation_config, dict):
            logger.warning(
                f"Ignoring generation config from {generation_config_path}: expected a JSON object."
            )
            return {}
        return generation_config

    @staticmethod
    def load_hf_model_config(
            model_dir,
            trust_remote_code: bool = True,
            **kwargs) -> Optional[transformers.PretrainedConfig]:
        try:
            # Route via load_pretrained_config so model_types registered in
            # TRT-LLM's _CONFIG_REGISTRY (e.g. deepseek_v32 / kimi_k2 /
            # glm_moe_dsa) are dispatched to their TRT-LLM-local config class
            # and get the same compat handling as the engine's own config load
            # (e.g. dropping GLM-MoE-DSA's unsupported layer_types); it falls
            # back to AutoConfig for everything else. Calling AutoConfig /
            # PretrainedConfig.from_pretrained directly here would instead hit
            # transformers' validate_layer_type and return None.
            from tensorrt_llm._torch.pyexecutor.config_utils import \
                load_pretrained_config
            return load_pretrained_config(model_dir,
                                          trust_remote_code=trust_remote_code,
                                          **kwargs)
        except Exception as e:
            logger.warning(
                f"Failed to load hf model config from {model_dir}, encountered error: {e}"
            )
            return None


class CachedModelLoader:
    """The CachedModelLoader is used to build the model in both single or multi-gpu, with optional caching.
    """

    def __init__(self,
                 llm_args: LlmArgs,
                 mpi_session: Optional[MpiSession] = None,
                 is_attached_frontend: bool = False,
                 metadata_only_download: bool = False) -> None:
        self.llm_args = llm_args
        self.mpi_session = mpi_session
        self._is_attached_frontend = is_attached_frontend
        self._metadata_only_download = metadata_only_download
        self._hf_model_dir: Optional[Path] = None

    def _submit_to_all_workers(
        self,
        task: Callable[..., Any],
        *args,
        **kwargs,
    ) -> List[Any]:
        if self.llm_args.parallel_config.is_multi_gpu:
            return self.mpi_session.submit_sync(task, *args, **kwargs)
        else:
            return [task(*args, **kwargs)]

    def _download_hf_model_if_needed(self,
                                     model_obj: _ModelWrapper,
                                     revision: Optional[str] = None) -> Path:
        """Download a model from HF hub if needed.

        Also updates the model_obj.model_dir with the local model dir.
        """
        if model_obj.is_hub_model:
            if self._metadata_only_download:
                patterns = list(_REMOTE_METADATA_PATTERNS)
                if getattr(self.llm_args, "trust_remote_code", False):
                    patterns.append("*.py")
                model_dir = download_hf_partial(model_obj.model_name,
                                                allow_patterns=patterns,
                                                revision=revision)
            elif self._is_attached_frontend:
                # Attached frontends have no MPI session; resolve the cached
                # snapshot locally, independent of their CUDA device index.
                model_dir = download_hf_model(model_obj.model_name, revision)
            else:
                model_dirs = self._submit_to_all_workers(
                    CachedModelLoader._node_download_hf_model,
                    model=model_obj.model_name,
                    revision=revision)
                model_dir = next((d for d in model_dirs if d is not None), None)
            model_obj.model_dir = model_dir
            return model_dir
        return model_obj.model_dir

    def __call__(self) -> Optional[Path]:

        # Download speculative model from HuggingFace if needed (all backends)
        if (not self._metadata_only_download
                and self.llm_args.speculative_config is not None and
                self.llm_args.speculative_config.speculative_model is not None):
            spec_model_obj = _ModelWrapper(
                self.llm_args.speculative_config.speculative_model)
            was_hub_model = spec_model_obj.is_hub_model
            spec_model_dir = self._download_hf_model_if_needed(spec_model_obj)
            self.llm_args.speculative_config.speculative_model = spec_model_dir
            # Some speculative configs read defaults out of the draft
            # checkpoint's config.json (e.g. DFlash's target_layer_ids). A hub
            # repo id had no readable config.json at validation time; a local
            # path was already resolved back then.
            if was_hub_model:
                self.llm_args.speculative_config.resolve_from_checkpoint(
                    trust_remote_code=self.llm_args.trust_remote_code)
                # The DFlash buffer-fit check reads the drafter geometry from
                # the same config.json, so for a hub repo id the validation
                # pass only covered the token budget. Re-run it now that the
                # checkpoint is local. For MLA, the model loader checks the
                # pooled-buffer budget once the target's storage policy is known.
                if (isinstance(self.llm_args, TorchLlmArgs)
                        and isinstance(self.llm_args.speculative_config,
                                       DFlashDecodingConfig)):
                    self.llm_args._validate_dflash_ctx_budget()

        self._hf_model_dir = None
        self.model_loader = ModelLoader(self.llm_args)

        if self.llm_args.backend != "pytorch":
            raise ValueError(
                f'backend {self.llm_args.backend} is not supported.')

        self._hf_model_dir = self._download_hf_model_if_needed(
            self.model_loader.model_obj, revision=self.llm_args.revision)

        if not self._metadata_only_download:
            if self.llm_args.quant_config.quant_algo is not None:
                logger.warning(
                    "QuantConfig for pytorch backend is ignored. You can load "
                    "quantized model with hf_quant_config.json directly.")
            # Currently, this is to make updated quant_config visible by llm.args.quant_config
            # TODO: Unify the logics with those in tensorrt_llm/_torch/model_config.py
            self.model_loader._update_from_hf_quant_config()

        return self._hf_model_dir

    @print_traceback_on_error
    @staticmethod
    def _node_download_hf_model(
        model: str,
        revision: Optional[str] = None,
    ) -> Optional[Path]:
        if local_mpi_rank() == 0:
            return download_hf_model(model, revision)
        else:
            return None


__all__ = [
    'LlmArgs',
    'ModelLoader',
    '_ParallelConfig',
    '_ModelWrapper',
    'SchedulerConfig',
    'KvCacheRetentionConfig',
    'MTPDecodingConfig',
    'NGramDecodingConfig',
    'DraftTargetDecodingConfig',
    'UserProvidedDecodingConfig',
    'ContextChunkingPolicy',
    'CapacitySchedulerPolicy',
    'QuantConfig',
    'CalibConfig',
    'CudaGraphConfig',
    'DecodeCudaGraphConfig',
    'EncodeCudaGraphConfig',
    'KvCacheConfig',
    'KVEventsConfig',
    'CachedModelLoader',
    'EagleDecodingConfig',
    'Eagle3DecodingConfig',
    'update_llm_args_with_extra_dict',
    'update_llm_args_with_extra_options',
    'apply_model_defaults_to_llm_args',
    'tokenizer_source',
    'resolve_remote_tokenizer_dir',
]


def _deep_merge(base: Dict[str, Any], *overlays: Dict[str,
                                                      Any]) -> Dict[str, Any]:
    """Deep merge multiple dictionaries with right-side precedence."""
    result = base.copy()

    for overlay in overlays:
        if not overlay:
            continue

        for key, value in overlay.items():
            if key in result and isinstance(result[key], dict) and isinstance(
                    value, dict):
                result[key] = _deep_merge(result[key], value)
            else:
                result[key] = value

    return result


def apply_model_defaults_to_llm_args(
        llm_args: 'TorchLlmArgs',
        model_defaults_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Apply model defaults to a Pydantic LlmArgs instance.

    Returns the defaults that were actually applied.
    """
    if not model_defaults_dict:
        return {}

    # Key-presence check: any value form (dict, pydantic object, None) is
    # rejected — the deep-merge could materialize a transceiver config in
    # aggregated mode or silently enable a disabled one.
    if "cache_transceiver_config" in model_defaults_dict:
        raise ValueError(
            "Model defaults must not contain 'cache_transceiver_config': the "
            "deep-merge could materialize or silently enable a transceiver "
            "config the user did not turn on. Declare a runtime preference "
            "via get_preferred_transceiver_runtime() instead.")

    user_overrides = llm_args.model_dump(exclude_unset=True)
    fields_set_before = _snapshot_fields_set(llm_args)

    # A user's ``moe_config.tactic`` already names the implementation, so a
    # model's preferred ``moe_config.backend`` yields to it instead of being
    # merged into a combination that MoeConfig rejects.
    user_moe_config = user_overrides.get("moe_config")
    default_moe_config = model_defaults_dict.get("moe_config")
    if (isinstance(user_moe_config, dict)
            and user_moe_config.get("tactic") is not None
            and isinstance(default_moe_config, dict)
            and "backend" in default_moe_config):
        model_defaults_dict = {
            **model_defaults_dict,
            "moe_config": {
                key: value
                for key, value in default_moe_config.items() if key != "backend"
            },
        }

    base_state = llm_args.model_dump()
    user_set_batch_sizes = (getattr(llm_args.cuda_graph_config,
                                    "_user_set_batch_sizes", False) if
                            llm_args.cuda_graph_config is not None else False)
    # A generated ladder is rebuilt only when the model defaults change what it
    # is generated from; a default ladder yields to a user's max_batch_size,
    # and a null default ladder is ignored so it does not mark batch_sizes set.
    default_cuda_graph = model_defaults_dict.get("cuda_graph_config")
    if (llm_args.cuda_graph_config is not None
            and "batch_sizes" not in llm_args.cuda_graph_config.model_fields_set
            and isinstance(base_state.get("cuda_graph_config"), dict)
            and isinstance(default_cuda_graph, dict)):
        user_fields = llm_args.cuda_graph_config.model_fields_set
        if ("batch_sizes" in default_cuda_graph
                and (default_cuda_graph["batch_sizes"] is None
                     or "max_batch_size" in user_fields)):
            default_cuda_graph = {
                key: value
                for key, value in default_cuda_graph.items()
                if key != "batch_sizes"
            }
            model_defaults_dict = {
                **model_defaults_dict,
                "cuda_graph_config": default_cuda_graph,
            }
        current_cg = base_state["cuda_graph_config"]
        applies_default_ladder = "batch_sizes" in default_cuda_graph
        changes_input = any(key in default_cuda_graph and key not in user_fields
                            and default_cuda_graph[key] != current_cg.get(key)
                            for key in ("max_batch_size", "enable_padding"))
        if applies_default_ladder or changes_input:
            current_cg.pop("batch_sizes", None)
            if applies_default_ladder:
                current_cg.pop("max_batch_size", None)
    merged_state = _deep_merge(base_state, model_defaults_dict, user_overrides)
    # Model defaults cannot change this config; retain its private launcher state,
    # which is intentionally excluded from model_dump().
    merged_state["cache_transceiver_config"] = llm_args.cache_transceiver_config

    new_args = llm_args.__class__(**merged_state)

    for field_name in type(llm_args).model_fields:
        setattr(llm_args, field_name, getattr(new_args, field_name))

    def _compute_applied(defaults: Dict[str, Any],
                         overrides: Dict[str, Any]) -> Dict[str, Any]:
        """Recursively compute applied defaults."""
        applied = {}
        for key, default_value in defaults.items():
            if isinstance(default_value, dict):
                user_override = overrides.get(key, {})
                if isinstance(user_override, dict):
                    nested_applied = _compute_applied(default_value,
                                                      user_override)
                    # A default for a key the user left unset constructs that
                    # config even when it sets nothing inside it.
                    if nested_applied or key not in overrides:
                        applied[key] = nested_applied
                elif key not in overrides:
                    applied[key] = default_value
            else:
                if key not in overrides:
                    applied[key] = default_value
        return applied

    applied = _compute_applied(model_defaults_dict, user_overrides)
    # Rebuilding from a full dump marks every field, nested ones included, as
    # set. Keep only the fields the user set and the ones the model defaults
    # applied, at every level, so checks of whether a deployment set a field
    # (``model_fields_set``) still hold.
    _restore_fields_set(llm_args, fields_set_before, applied)
    if llm_args.cuda_graph_config is not None:
        llm_args.cuda_graph_config._user_set_batch_sizes = user_set_batch_sizes
    return applied


def _snapshot_fields_set(value: Any) -> Any:
    """Record which fields are set on each config in ``value``.

    Descends into config fields and into dicts and lists that hold configs.
    A config maps to ``(fields_set, {field: snapshot})``; a dict or list maps
    to the same container of snapshots; anything else maps to None.
    """
    if isinstance(value, BaseModel):
        return (frozenset(value.model_fields_set), {
            name: _snapshot_fields_set(getattr(value, name, None))
            for name in type(value).model_fields
        })
    if isinstance(value, dict):
        return {key: _snapshot_fields_set(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_snapshot_fields_set(item) for item in value]
    return None


def _restore_fields_set(value: Any, snapshot: Any, applied: Any) -> None:
    """Mark the snapshot's fields and the applied names as set.

    Applies to each config in ``value``. ``snapshot`` comes from
    ``_snapshot_fields_set`` and is None where no config existed before the
    defaults were applied; ``applied`` is the defaults applied at this level.
    """
    if isinstance(applied, BaseModel):
        applied = applied.model_dump(exclude_unset=True)
    if isinstance(value, BaseModel):
        applied = applied if isinstance(applied, dict) else {}
        fields_set, nested = (snapshot if isinstance(snapshot, tuple) else
                              (frozenset(), {}))
        object.__setattr__(value, "__pydantic_fields_set__",
                           set(fields_set) | applied.keys())
        for name in type(value).model_fields:
            _restore_fields_set(getattr(value, name, None), nested.get(name),
                                applied.get(name))
    elif isinstance(value, dict):
        snapshot = snapshot if isinstance(snapshot, dict) else {}
        applied = applied if isinstance(applied, dict) else {}
        for key, item in value.items():
            _restore_fields_set(item, snapshot.get(key), applied.get(key))
    elif isinstance(value, (list, tuple)):
        snapshot = snapshot if isinstance(snapshot, list) else []
        applied = applied if isinstance(applied, (list, tuple)) else []
        for index, item in enumerate(value):
            _restore_fields_set(
                item, snapshot[index] if index < len(snapshot) else None,
                applied[index] if index < len(applied) else None)


def _resolve_kv_cache_manager_v2_auto(llm_args: 'TorchLlmArgs',
                                      model_cls: Optional[type] = None,
                                      pretrained_config: Any = None) -> bool:
    """Resolve the KV cache manager auto setting from the model preference.

    A model preference for V2 is demoted to V1 for routes V2 cannot serve; a
    boolean value otherwise wins, including the default ``True``.
    Disaggregated serving with V2 requires the Python transceiver with NIXL,
    so ``auto`` falls back to V1 for any other route. The transceiver runtime
    auto setting must be resolved first.

    The fallback only reaches models whose manager class is selected by
    ``use_kv_cache_manager_v2``, such as dense models and Skip Softmax. Models
    whose manager class ignores the setting -- variable per-layer KV geometry
    and sparse algorithms with a fixed manager -- keep that manager after the
    demotion, so the arm does not protect them.

    A model whose ``requires_kv_cache_manager_v2`` hook returns True has no
    supported V1 route: the disaggregated-serving arm raises instead of
    demoting, and an explicit ``use_kv_cache_manager_v2=False`` is rejected.
    """
    model_name = getattr(model_cls, "__name__", "the model")
    requires_v2 = False
    if model_cls is not None:
        get_required = getattr(model_cls, 'requires_kv_cache_manager_v2', None)
        if get_required is not None:
            requires_v2 = bool(get_required(pretrained_config))
    if not requires_v2 and pretrained_config is not None:
        from types import SimpleNamespace

        from tensorrt_llm._torch.models.modeling_utils import (
            resolve_model_class, resolve_requires_kv_cache_manager_v2)

        registered_cls = resolve_model_class(pretrained_config)
        if registered_cls is None or (model_cls is not None
                                      and model_cls is not registered_cls):
            target = model_cls if model_cls is not registered_cls else None
            requires_v2, declaring_cls = resolve_requires_kv_cache_manager_v2(
                SimpleNamespace(pretrained_config=pretrained_config,
                                modeling_v2_target=target))
            if requires_v2 and declaring_cls is not None:
                model_name = declaring_cls.__name__

    setting = llm_args.kv_cache_config.use_kv_cache_manager_v2
    if setting != "auto":
        if requires_v2 and setting is False:
            raise ValueError(
                f"{model_name} requires KV cache manager v2; "
                "kv_cache_config.use_kv_cache_manager_v2=False is not supported "
                "for this model.")
        return setting

    preferred_version = None
    if model_cls is not None:
        get_preferred = getattr(model_cls,
                                'get_preferred_kv_cache_manager_version', None)
        if get_preferred is not None:
            preferred_version = get_preferred(pretrained_config)
    if preferred_version not in (None, "V1", "V2"):
        raise ValueError(
            f"{model_cls.__name__}.get_preferred_kv_cache_manager_version() "
            f"must return 'V1', 'V2', or None, got {preferred_version!r}.")

    use_v2 = preferred_version == "V2" or requires_v2

    transceiver_config = llm_args.cache_transceiver_config
    if (use_v2 and transceiver_config is not None
            and transceiver_config.backend is not None):
        effective_backend, _ = transceiver_config._resolve_default_backend()
        runtime = transceiver_config.transceiver_runtime
        if effective_backend != "NIXL" or runtime != "PYTHON":
            if requires_v2:
                raise ValueError(
                    f"{model_name} requires KV cache manager v2, which "
                    "disaggregated serving keeps only on backend='NIXL' with "
                    "transceiver_runtime='PYTHON'; this run uses "
                    f"transceiver_runtime={runtime!r} with "
                    f"backend={effective_backend!r}. Configure the cache "
                    "transceiver for NIXL with the Python runtime.")
            logger.info(
                "KV cache manager V2 is the model preference, but disaggregated "
                "serving uses transceiver_runtime=%r with backend=%r; "
                "falling back to V1.", runtime, effective_backend)
            use_v2 = False

    if (not use_v2 and llm_args.kv_cache_config.block_reuse_config.
            swa_endpoint_rewind_tokens > 0):
        raise ValueError(
            "block_reuse_config.swa_endpoint_rewind_tokens requires KV cache "
            "manager v2, but use_kv_cache_manager_v2='auto' resolved to V1. "
            "Set kv_cache_config.use_kv_cache_manager_v2=True explicitly.")
    if (not use_v2 and
            llm_args.kv_cache_config.block_reuse_config.enable_branch_snapshot):
        raise ValueError(
            "block_reuse_config.enable_branch_snapshot requires KV cache "
            "manager v2, but use_kv_cache_manager_v2='auto' resolved to V1. "
            "Set kv_cache_config.use_kv_cache_manager_v2=True explicitly.")
    if not use_v2 and llm_args.kv_cache_config.enable_disagg_completion_reservation:
        logger.warning(
            "use_kv_cache_manager_v2='auto' resolved to V1; "
            "enable_disagg_completion_reservation will not take effect. "
            "Select a supported V2 configuration to reserve completion capacity."
        )
        # V1 plus the opt-in is invalid, so a reloaded dump of the resolved
        # config would fail validation.
        llm_args.kv_cache_config.enable_disagg_completion_reservation = False
    if not use_v2 and llm_args.kv_cache_config.disagg_gen_prealloc_tokens > 0:
        raise ValueError(
            "kv_cache_config.disagg_gen_prealloc_tokens requires KV cache "
            "manager v2, but use_kv_cache_manager_v2='auto' resolved to V1. "
            "Set kv_cache_config.use_kv_cache_manager_v2=True explicitly.")
    llm_args.kv_cache_config.use_kv_cache_manager_v2 = use_v2
    return use_v2


def _transceiver_python_fallback_reason(
        llm_args: 'TorchLlmArgs') -> Optional[str]:
    """Why 'auto' should not default to the Python transceiver, or None.

    Checks only the constraints that are decidable from
    ``cache_transceiver_config`` itself (backend and timeout). Any other
    incompatibility (e.g. non-helix context parallelism) is NOT resolved
    here and fails loudly at transceiver creation instead. Only consulted
    when the model expressed no runtime preference: a model preferring
    'PYTHON' may genuinely require it (e.g. recurrent-state transfer), so it
    is never silently rerouted — transceiver creation raises with an
    actionable message instead.
    """
    cfg = llm_args.cache_transceiver_config
    effective_backend, _ = cfg._resolve_default_backend()
    if effective_backend != "NIXL":
        return (f"backend {effective_backend!r} (the Python transceiver "
                "requires NIXL)")
    if cfg.kv_transfer_timeout_ms is None:
        return ("kv_transfer_timeout_ms=None (the Python transceiver "
                "requires a finite timeout)")
    # Deliberately reads only cache_transceiver_config: external callers
    # (e.g. the perf-sanity cache-transceiver precheck) invoke the resolver
    # with a lightweight stand-in object, and per-server fields beyond this
    # config could resolve differently on ctx and gen servers (e.g. context
    # parallelism, where only the gen side runs helix). Conditions the
    # Python transceiver cannot serve (such as non-helix CP) fail loudly at
    # transceiver creation instead.
    return None


def _resolve_transceiver_runtime_auto(llm_args: 'TorchLlmArgs',
                                      model_cls: Optional[type] = None,
                                      pretrained_config: Any = None) -> None:
    """Resolve the 'auto' sentinel in cache_transceiver_config.transceiver_runtime.

    Semantics:
    - Disagg disabled (config is None or backend is None): no-op. Resolution
      must never materialize or alter a transceiver config that the user did
      not enable.
    - Explicit user value ('CPP'/'PYTHON'/None): left untouched.
    - 'auto': a model preference from
      ``model_cls.get_preferred_transceiver_runtime()`` ('CPP' or 'PYTHON')
      is adopted verbatim — never rerouted, so unsupported configurations
      surface as transceiver-creation errors. Without a preference, default
      to the Python (V2) transceiver, falling back to None (C++ transceiver)
      for configurations it does not support (non-NIXL backend or an
      infinite kv_transfer_timeout_ms).

    ``pretrained_config`` is forwarded to the hook so implementation classes
    shared by several architectures can differentiate per checkpoint.
    """
    cfg = llm_args.cache_transceiver_config
    if cfg is None or cfg.backend is None:
        return
    if cfg.transceiver_runtime != "auto":
        return

    preferred = None
    if model_cls is not None:
        get_preferred = getattr(model_cls, 'get_preferred_transceiver_runtime',
                                None)
        if get_preferred is not None:
            preferred = get_preferred(pretrained_config)
    if preferred not in (None, "CPP", "PYTHON"):
        raise ValueError(
            f"{model_cls.__name__}.get_preferred_transceiver_runtime() must "
            f"return 'CPP', 'PYTHON', or None, got {preferred!r}.")

    resolved = preferred if preferred is not None else "PYTHON"

    # Fallbacks apply only to the no-preference default: an explicit model
    # preference is adopted verbatim (see _transceiver_python_fallback_reason).
    if preferred is None:
        fallback_reason = _transceiver_python_fallback_reason(llm_args)
        if fallback_reason is not None:
            logger.info(
                f"Falling back to the C++ transceiver: {fallback_reason}.")
            resolved = None

    cfg.transceiver_runtime = resolved
    logger.info(
        f"Resolved transceiver_runtime='auto' to {resolved!r} for "
        f"{model_cls.__name__ if model_cls is not None else 'unknown model'}.")
