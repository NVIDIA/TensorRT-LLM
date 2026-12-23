# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from random import choices, shuffle
from typing import Any, Dict, List, Optional, Union

import yaml

from tensorrt_llm._errors import ConfigInputError
from tensorrt_llm._torch.models.modeling_utils import \
    resolve_recurrent_kv_cache_manager_cls
from tensorrt_llm._torch.pyexecutor.config_utils import (
    allow_long_max_model_len, infer_max_seq_len_from_config,
    load_pretrained_config)
from tensorrt_llm._torch.pyexecutor.model_loader import \
    validate_and_set_kv_cache_quant
from tensorrt_llm.bench.dataclasses.general import (DatasetMetadata,
                                                    InferenceRequest)
from tensorrt_llm.bench.tuning.dataclasses import (NemotronHybridConfig,
                                                   Qwen3HybridConfig)
from tensorrt_llm.bench.tuning.settings import (get_benchmark_engine_settings,
                                                get_model_config,
                                                load_runtime_model_config)
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.logger import logger
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.version import __version__

_KV_CACHE_MAP = {
    QuantAlgo.FP8.value: "fp8",
    QuantAlgo.NVFP4.value: "fp8",
}

ALL_SUPPORTED_BACKENDS = ["pytorch"]


def _tuning_model_configs(model: str, model_path: Union[Path, None],
                          checkpoint_format: Union[str, None]):
    """Read the model configurations the tuning heuristic needs.

    A Mistral-native checkpoint is read the way the runtime loads it: params.json
    and the consolidated safetensors files. When those cannot be read, its
    config.json is read instead.

    Returns:
        The benchmark model configuration and the runtime model configuration.

    Raises:
        ValueError: When a local Mistral-native checkpoint can be read neither
            from its native files nor from a config.json.
    """
    checkpoint = model_path or model
    if checkpoint_format in (CheckpointFormat.MISTRAL,
                             CheckpointFormat.MISTRAL_LARGE_3):
        try:
            return (get_model_config(model, model_path, checkpoint_format),
                    load_runtime_model_config(checkpoint, checkpoint_format))
        except (ValueError, RuntimeError) as e:
            if (Path(checkpoint).is_dir()
                    and not (Path(checkpoint) / "config.json").is_file()):
                raise ValueError(
                    f"checkpoint_format={checkpoint_format}: the tuning heuristic "
                    f"cannot read {checkpoint} ({e}), and it has no config.json; "
                    "pass --max_batch_size and --max_num_tokens") from e
            logger.warning(
                f"checkpoint_format={checkpoint_format}: the tuning heuristic "
                f"cannot read the native files of {checkpoint} ({e}); reading "
                "its config.json instead")
    model_config = get_model_config(model, model_path)
    return model_config, load_runtime_model_config(checkpoint)


def _is_hybrid_recurrent_model(pretrained_config) -> bool:
    """Whether the runtime builds a hybrid recurrent cache manager for a config.

    Mirrors ``get_kv_cache_manager_cls``: the model class declares the
    manager, which also covers VLM wrappers such as the composite Qwen3.5
    config. For a family with no built-in class, the Modeling V2 routing
    registry declares it.
    """
    return resolve_recurrent_kv_cache_manager_cls(pretrained_config) is not None


def _effective_max_seq_len(llm_args_dict: dict, params: dict,
                           dataset_metadata: DatasetMetadata,
                           pretrained_config) -> int:
    """Return the ``max_seq_len`` the runtime will use for this benchmark.

    The bench passes the CLI value, else the dataset's longest sequence; a
    YAML ``max_seq_len`` overrides the latter. A CLI value of zero is unset,
    as in the throughput and latency commands. The runtime then uses the
    model's context length when the value is None, and clamps a larger value
    to it unless ``TLLM_ALLOW_LONG_MAX_MODEL_LEN`` keeps it. The YAML's
    ``env_overrides`` sets that variable for the run, so its value there
    takes precedence over this process's environment.
    """
    if params.get("max_seq_len"):
        max_seq_len = params["max_seq_len"]
    elif "max_seq_len" in llm_args_dict:
        max_seq_len = llm_args_dict["max_seq_len"]
    else:
        max_seq_len = dataset_metadata.max_sequence_length
    context_len = infer_max_seq_len_from_config(pretrained_config)
    if max_seq_len is None:
        return context_len
    max_seq_len = int(max_seq_len)
    env_overrides = llm_args_dict.get("env_overrides") or {}
    allow_long = allow_long_max_model_len(
        env_overrides.get("TLLM_ALLOW_LONG_MAX_MODEL_LEN"))
    if max_seq_len > context_len and not allow_long:
        return context_len
    return max_seq_len


def _default_avg_seq_len(
        kv_cache_config: dict, llm_args_dict: dict, params: dict,
        dataset_metadata: DatasetMetadata, checkpoint: str,
        checkpoint_format: Union[str, None]) -> Union[int, None]:
    """Return the dataset's average sequence length for a hybrid model.

    Hybrid Mamba and linear-attention models size their KV cache manager v2
    pools from ``kv_cache_config.avg_seq_len``. The value is the dataset's
    average sequence length, the ISL plus every turn's OSL, and it is taken
    only when the user configures neither ``avg_seq_len`` nor
    ``pool_ratio``. The model config is read at the revision and with the
    ``trust_remote_code`` setting the LLM uses; a config that needs remote
    code the LLM may not run gets no default. The value is capped at the
    ``max_seq_len`` the runtime will use, since KV cache manager v2 rejects a
    larger value. Mistral-native checkpoints hold no hybrid model, and
    multimodal datasets have no known input lengths, so neither gets a
    default. Nor does a YAML that sets ``model_kwargs``, which can change the
    model's context length after the checkpoint config read here.

    Returns:
        The default ``avg_seq_len``, or None when no default applies.
    """
    if "avg_seq_len" in kv_cache_config or kv_cache_config.get(
            "pool_ratio") is not None:
        return None
    if checkpoint_format in (CheckpointFormat.MISTRAL,
                             CheckpointFormat.MISTRAL_LARGE_3):
        return None
    avg_seq_len = dataset_metadata.avg_sequence_length
    if avg_seq_len < 1:
        return None
    # Read the config as the LLM loads it: at the revision the YAML pins
    # (hf_revision is its alias), and running checkpoint code only when the
    # LLM's trust_remote_code, which the bench sets unless the YAML does,
    # allows it.
    revision = llm_args_dict.get("revision", llm_args_dict.get("hf_revision"))
    trust_remote_code = llm_args_dict.get("trust_remote_code", True)
    try:
        pretrained_config = load_pretrained_config(
            checkpoint, trust_remote_code=trust_remote_code, revision=revision)
    except ValueError as e:
        if trust_remote_code:
            raise
        logger.info(
            "Leaving kv_cache_config.avg_seq_len to the runtime: the model "
            f"config cannot be read without trust_remote_code ({e}).")
        return None
    if not _is_hybrid_recurrent_model(pretrained_config):
        return None
    if params.get("modality") is not None:
        logger.info(
            "Leaving kv_cache_config.avg_seq_len to the runtime: the input "
            "lengths of a multimodal dataset are not known before the run.")
        return None
    if llm_args_dict.get("model_kwargs"):
        logger.info(
            "Leaving kv_cache_config.avg_seq_len to the runtime: model_kwargs "
            "can change the model's context length.")
        return None
    max_seq_len = _effective_max_seq_len(llm_args_dict, params,
                                         dataset_metadata, pretrained_config)
    if avg_seq_len > max_seq_len:
        logger.info(f"Capping the default kv_cache_config.avg_seq_len from "
                    f"{avg_seq_len} to max_seq_len, {max_seq_len}.")
        avg_seq_len = max_seq_len
    return avg_seq_len


def get_settings(params: dict, dataset_metadata: DatasetMetadata, model: str,
                 model_path: Union[Path, None]) -> Dict[str, Union[str, int]]:
    """Retrieve basic runtime config for pytorch backend path

    Args:
        params (dict): Configuration parameters.
        model (str): Model name.
        model_path (Union[Path, None]): Path to the model.
    Returns:
        Dict[str, Union[str, int]]: Properties for runtime config.
    """
    extra_llm_api_options = params.get("extra_llm_api_options")
    enable_chunked_prefill = params.get("enable_chunked_prefill", False)
    enable_attention_dp = False
    checkpoint_format = None

    kv_cache_dtype = "auto"
    mamba_ssm_cache_dtype = params.get("mamba_ssm_cache_dtype", "auto")
    kv_cache_config = {}
    llm_args_dict = {}
    if extra_llm_api_options:
        with open(extra_llm_api_options, 'r') as f:
            llm_args_dict = yaml.safe_load(f)
        if not isinstance(llm_args_dict, dict):
            raise ConfigInputError(
                f"extra_llm_api_options must contain a YAML mapping, "
                f"got {type(llm_args_dict)}")
        kv_cache_config = llm_args_dict.get("kv_cache_config", {
            "dtype": "auto",
        })
        kv_cache_dtype = kv_cache_config.get("dtype", "auto")
        mamba_ssm_cache_dtype = kv_cache_config.get("mamba_ssm_cache_dtype",
                                                    mamba_ssm_cache_dtype)

        enable_chunked_prefill = llm_args_dict.get("enable_chunked_prefill",
                                                   enable_chunked_prefill)
        enable_attention_dp = llm_args_dict.get("enable_attention_dp", False)
        checkpoint_format = llm_args_dict.get("checkpoint_format")

    mapping = {
        "pp_size": params.get("pp"),
        "tp_size": params.get("tp"),
        "world_size": params.get("pp") * params.get("tp"),
        "moe_ep_size": params.get("ep"),
        "moe_cluster_size": params.get("cluster_size"),
        "gpus_per_node": params.get("gpus_per_node"),
    }

    user_max_batch_size = params.get("max_batch_size")
    user_max_num_tokens = params.get("max_num_tokens")

    if user_max_batch_size is not None and user_max_num_tokens is not None:
        max_batch_size, max_num_tokens = user_max_batch_size, user_max_num_tokens
        logger.info(
            f"Initial settings: max_batch_size={max_batch_size} (user-provided), "
            f"max_num_tokens={max_num_tokens} (user-provided).")
    else:
        model_config, tllm_model_config = _tuning_model_configs(
            model, model_path, checkpoint_format)

        if isinstance(model_config,
                      (NemotronHybridConfig, Qwen3HybridConfig
                       )) and mamba_ssm_cache_dtype not in (None, "auto"):
            model_config.set_mamba_ssm_cache_dtype(mamba_ssm_cache_dtype)

        if (kv_cache_dtype is None
                and tllm_model_config.quant_config.kv_cache_quant_algo is None):
            kv_cache_dtype = _KV_CACHE_MAP.get(
                tllm_model_config.quant_config.quant_algo, "auto")

        validate_and_set_kv_cache_quant(tllm_model_config, kv_cache_dtype)

        max_batch_size, max_num_tokens = get_benchmark_engine_settings(
            model_config,
            tllm_model_config.quant_config,
            params.get("tp"),
            params.get("pp"),
            dataset_metadata.avg_isl,
            dataset_metadata.avg_osl,
            params.get("kv_cache_free_gpu_mem_fraction"),
            enable_attention_dp=enable_attention_dp,
        )

        if user_max_batch_size is not None:
            max_batch_size = user_max_batch_size
            logger.info(
                f"Initial settings: max_batch_size={max_batch_size} (user-provided), "
                f"max_num_tokens={max_num_tokens} (heuristic).")
        elif user_max_num_tokens is not None:
            max_num_tokens = user_max_num_tokens
            logger.info(
                f"Initial settings: max_batch_size={max_batch_size} (heuristic), "
                f"max_num_tokens={max_num_tokens} (user-provided).")
        else:
            logger.info(
                f"Initial settings: max_batch_size={max_batch_size} (heuristic), "
                f"max_num_tokens={max_num_tokens} (heuristic).")

    # If chunked prefill is disabled, enforce a max_num_tokens floor regardless
    # of whether the value came from the user or the heuristic, so requests with
    # long ISL are not later rejected for exceeding max_num_tokens.
    if not enable_chunked_prefill:
        required_min_tokens = dataset_metadata.max_isl + max_batch_size
        if max_num_tokens < required_min_tokens:
            logger.warning(
                f"Chunked prefill is disabled, but max_num_tokens ({max_num_tokens}) "
                f"is less than required ({required_min_tokens}). "
                f"Forcing max_num_tokens to {required_min_tokens}.")
            max_num_tokens = required_min_tokens

    cuda_graph_config = {
        "enable_padding": True,
        "max_batch_size": max_batch_size
    }

    kv_cache_config["dtype"] = kv_cache_dtype
    kv_cache_config["mamba_ssm_cache_dtype"] = mamba_ssm_cache_dtype
    checkpoint = str(model_path or model)
    avg_seq_len = _default_avg_seq_len(kv_cache_config, llm_args_dict, params,
                                       dataset_metadata, checkpoint,
                                       checkpoint_format)
    if avg_seq_len is not None:
        kv_cache_config["avg_seq_len"] = avg_seq_len
        logger.info(
            f"Setting kv_cache_config.avg_seq_len to {avg_seq_len}, from the "
            "dataset's average sequence length (ISL plus every turn's OSL).")

    pyt_options = {
        "cuda_graph_config": cuda_graph_config,
        "kv_cache_config": kv_cache_config,
    }

    backend = params.get("backend", "pytorch")
    return {
        "sw_version": __version__,
        "model_path": model_path,
        "settings_config": {
            "max_batch_size": int(max_batch_size),
            "max_num_tokens": int(max_num_tokens),
            "chunking": enable_chunked_prefill,
        },
        "mapping": mapping,
        "backend": backend,
        "decoding_config": {},
        "performance_options": {
            "pytorch_config": pyt_options,
        }
    }


def resolve_end_id(llm_args: Any,
                   eos_token_id: Optional[int],
                   end_id: Optional[int] = None) -> int:
    """Return the end-of-sequence id a benchmark should sample with.

    An explicit ``end_id`` is returned unchanged. Otherwise EOS is honored
    (``eos_token_id``) when ``llm_args`` configures speculative decoding, so
    acceptance rates are measured on natural sequences, and disabled (-1)
    otherwise, so every request generates its full output length.
    """
    if end_id is not None:
        return end_id
    if getattr(llm_args, "speculative_config", None) is not None:
        return eos_token_id
    return -1


def generate_warmup_dataset(requests, steps) -> List[InferenceRequest]:
    """Warm up the benchmarker."""
    warm_up_dataset = choices(requests, k=steps)
    shuffle(warm_up_dataset)
    return warm_up_dataset


def update_sampler_args_with_extra_options(sampler_args: Dict,
                                           sampler_options: str) -> Dict:
    """Update sampler arguments with options from a YAML file.

    Args:
        sampler_args: Base sampler arguments dictionary.
        sampler_options: Path to YAML file containing additional options.

    Returns:
        Dict: Merged sampler arguments.

    Raises:
        FileNotFoundError: If the YAML file doesn't exist.
        yaml.YAMLError: If the YAML file is malformed.
        TypeError: If the YAML content is not a dictionary.
    """
    if sampler_options is not None:
        try:
            with open(sampler_options, 'r') as f:
                sampler_options_dict = yaml.safe_load(f)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Sampler options file not found: {sampler_options}")
        except yaml.YAMLError as e:
            raise yaml.YAMLError(
                f"Invalid YAML in sampler options file {sampler_options}: {e}")

        if not isinstance(sampler_options_dict, dict):
            raise TypeError(
                f"Sampler options file {sampler_options} must contain a dictionary, "
                f"got {type(sampler_options_dict)}")

        sampler_args = sampler_args | sampler_options_dict
    return sampler_args
