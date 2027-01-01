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

import importlib.metadata
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from packaging.version import Version
from transformers import PretrainedConfig, WhisperConfig

from tensorrt_llm._errors import UnsupportedError
from tensorrt_llm._torch.configs.mistral_5_flash import (
    Mistral5FlashConfig,
    fold_hybrid_layer_pattern,
)
from tensorrt_llm._torch.configs.mistral_large4 import MistralLarge4Config
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.checkpoints.base_config_loader import BaseConfigLoader
from tensorrt_llm._torch.models.modeling_utils import register_config_loader
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

###################
# vllm code here
# https://github.com/vllm-project/vllm/blob/48a5fff66e78985a634abac0d8d7f271da744000/vllm/transformers_utils/configs/mistral.py
###################


class _MistralPretrainedConfig(PretrainedConfig):
    def __init__(
        self,
        max_position_embeddings: int = 128_000,
        rope_scaling: dict[str, Any] | None = None,
        rope_parameters: dict[str, Any] | None = None,
        **kwargs,
    ):
        original_rope_scaling = rope_scaling
        self.max_position_embeddings = max_position_embeddings
        self.rope_scaling = rope_scaling
        self.rope_parameters = rope_parameters or rope_scaling
        super().__init__(
            max_position_embeddings=max_position_embeddings,
            rope_scaling=rope_scaling,
            rope_parameters=rope_parameters,
            **kwargs,
        )
        if self.rope_scaling is None and original_rope_scaling is not None:
            self.rope_scaling = original_rope_scaling
        if self.rope_parameters is None and self.rope_scaling is not None:
            self.rope_parameters = self.rope_scaling


def _mistral_pretrained_config_from_dict(config_dict: dict[str, Any]) -> PretrainedConfig:
    return _MistralPretrainedConfig.from_dict(config_dict)


def adapt_config_dict(
    config_dict: dict[str, Any],
    defaults: dict[str, Any] = {},
) -> PretrainedConfig:
    if _is_mistral_5_flash(config_dict):
        config_dict = deepcopy(config_dict)
        config_dict = _remap_general_mistral_args(config_dict)
        return _adapt_mistral_5_flash_config(config_dict)

    if _is_mistral_large4(config_dict):
        _require_mistral_common_for_mistral_large4()
        config_dict = deepcopy(config_dict)
        config_dict = _remap_general_mistral_args(config_dict)
        config_dict = _remap_moe_args(config_dict)
        for key, value in defaults.items():
            config_dict.setdefault(key, value)
        return _adapt_mistral_large4_config(config_dict)

    config_dict = _remap_general_mistral_args(config_dict)

    if bool(config_dict.get("quantization")):
        config_dict = _remap_mistral_quantization_args(config_dict)

    is_moe = bool(config_dict.get("moe"))
    is_mistral_large_3 = is_moe and (config_dict["moe"].get("num_shared_experts") or 0) > 0
    if config_dict.get("model_type") == "mamba":
        config_dict["architectures"] = ["Mamba2ForCausalLM"]
    elif is_moe and is_mistral_large_3:
        config_dict = _remap_moe_args(config_dict)
        config_dict["model_type"] = "deepseek_v3"
        config_dict["architectures"] = ["MistralLarge3ForCausalLM"]

        assert "llama_4_scaling" in config_dict, "MistralLarge3 expect llama4 scaling config."
        llama_4_scaling_config_keys = ["original_max_position_embeddings", "beta"]
        assert all(
            [key in config_dict["llama_4_scaling"] for key in llama_4_scaling_config_keys]
        ), f"llama_4_scaling config should define the keys: {','.join(llama_4_scaling_config_keys)}"
    elif is_moe:
        config_dict["architectures"] = ["MixtralForCausalLM"]
    else:
        config_dict["architectures"] = ["MistralForCausalLM"]

    if bool(config_dict.get("yarn")):
        config_dict = _remap_mistral_yarn_args(config_dict)

    if bool(config_dict.get("llama_4_scaling")):
        llama_4_scaling_config_keys = ["original_max_position_embeddings", "beta"]
        assert all(
            [key in config_dict["llama_4_scaling"] for key in llama_4_scaling_config_keys]
        ), f"llama_4_scaling config should define the keys: {','.join(llama_4_scaling_config_keys)}"

    is_vision = (config_dict.get("multimodal") or {}).get("vision_encoder_args") or config_dict.get(
        "vision_encoder"
    )
    is_audio = bool(
        ((config_dict.get("multimodal") or {}).get("whisper_model_args") or {}).get("encoder_args")
    )

    assert not (is_vision and is_audio), "Vision and audio are mutually exclusive"

    if is_vision:
        config_dict = _remap_mistral_vision_args(config_dict)
    if is_audio:
        config_dict = _remap_mistral_audio_args(config_dict)

    for k, v in defaults.items():
        config_dict.setdefault(k, v)

    config = _mistral_pretrained_config_from_dict(config_dict)

    return config


_MISTRAL_5_FLASH_UNSUPPORTED_KEYS = (
    "quantization",
    "yarn",
    "rope_scaling",
    "llama_4_scaling",
    "sliding_window",
)
_MISTRAL_5_FLASH_INDEX_ROLES = frozenset({"full", "shared", "off"})


def _read_mistral_params_json(checkpoint_dir: str | Path) -> dict[str, Any] | None:
    """Read and parse a local checkpoint directory's params.json, returning None if absent."""
    params_path = Path(checkpoint_dir) / "params.json"
    if not params_path.is_file():
        return None
    try:
        with open(params_path) as f:
            params = json.load(f)
    except (OSError, ValueError):
        return None
    return params if isinstance(params, dict) else None


def _is_mistral_5_flash(config: dict) -> bool:
    """Return whether raw params.json fields identify Mistral 5 Flash."""
    residual = config.get("residual")
    wide_residual = residual.get("wide_residual") if isinstance(residual, dict) else None
    return bool(config.get("gdp") and config.get("hybrid_layer_pattern") and wide_residual)


def _parse_mistral_5_flash_nope(value: Any, key_name: str) -> bool:
    """Parse a Mistral 5 Flash ``nope`` field into a boolean, rejecting unsupported values."""
    if value is None or value == "nope" or value is True:
        return True
    if value == "rope" or value is False:
        return False
    raise ValueError(
        f"Unsupported Mistral 5 Flash {key_name}={value!r}; expected 'nope', 'rope', or bool."
    )


def _adapt_mistral_5_flash_config(config: dict[str, Any]) -> Mistral5FlashConfig:
    """Adapt Mistral-native params.json fields into a Mistral5FlashConfig."""
    for unsupported_key in _MISTRAL_5_FLASH_UNSUPPORTED_KEYS:
        if config.get(unsupported_key):
            raise ValueError(
                f"Mistral 5 Flash does not support params.json key {unsupported_key!r}."
            )

    ffn_type = config.get("ffn_type")
    if ffn_type not in (None, "squared_relu", "relu2"):
        raise ValueError(
            f"Unsupported Mistral 5 Flash ffn_type={ffn_type!r}; expected 'squared_relu'."
        )
    if config.get("residual_in_fp32") is False:
        raise ValueError("Mistral 5 Flash requires residual_in_fp32=True.")

    nope = _parse_mistral_5_flash_nope(config.get("nope"), "nope")

    pattern = str(config["hybrid_layer_pattern"])
    n_sublayers = int(config["num_hidden_layers"])
    if len(pattern) != n_sublayers:
        raise ValueError(
            f"hybrid_layer_pattern has {len(pattern)} sublayers, but n_layers={n_sublayers}."
        )
    block_types, sublayer_indices = fold_hybrid_layer_pattern(pattern)

    gdp = config.pop("gdp")
    decay = gdp.get("decay") or {
        "activation": "softplus",
        "lower_bound": gdp.get("decay_lower_bound", -20.0),
    }
    if (
        gdp["n_v_heads"] != gdp["n_qk_heads"]
        or gdp.get("output_gate", "mamba2") != "mamba2"
        or decay.get("activation", "softplus") != "softplus"
    ):
        raise ValueError(
            f"Mistral 5 Flash GDP requires equal QK/V heads, mamba2 gate, and softplus decay; "
            f"got {gdp}."
        )
    lower_bound = float(decay.get("lower_bound", -20.0))
    gdp_g_clamp = abs(lower_bound)

    residual = config.pop("residual")
    wide_residual = residual["wide_residual"]
    if wide_residual.get("learned_retention") is False:
        raise ValueError("Mistral 5 Flash requires residual.wide_residual.learned_retention=True.")
    retention = wide_residual.get("retention") or {}

    moe = config.pop("moe")
    if moe.get("shortcut_moe_pos1") is not True:
        raise ValueError(
            f"Mistral 5 Flash expects moe.shortcut_moe_pos1=True, "
            f"got {moe.get('shortcut_moe_pos1')!r}."
        )
    if moe.get("expert_latent_rms_norm") is not True:
        raise ValueError("Mistral 5 Flash expects moe.expert_latent_rms_norm=True.")
    if moe.get("shortcut_moe_post_norm") is True:
        raise ValueError("Mistral 5 Flash requires moe.shortcut_moe_post_norm=False.")
    if moe.get("shortcut_disable_mtp") is False:
        raise ValueError("Mistral 5 Flash requires moe.shortcut_disable_mtp=True.")

    dsa = config.pop("dsa", None) or {}
    raw_topk = dsa.get("topk")
    index_topk = int(raw_topk) if raw_topk is not None else None
    sharing_str = dsa.get("sharing")
    if sharing_str:
        sublayer_sharing = [token.strip() for token in sharing_str.split(",")]
        if len(sublayer_sharing) == 1:
            sublayer_sharing = sublayer_sharing * n_sublayers
        elif len(sublayer_sharing) != n_sublayers:
            if n_sublayers % len(sublayer_sharing) == 0:
                sublayer_sharing = sublayer_sharing * (n_sublayers // len(sublayer_sharing))
            else:
                raise ValueError(
                    f"Cannot expand dsa.sharing length {len(sublayer_sharing)} to {n_sublayers}."
                )
        for sub_idx, role in enumerate(sublayer_sharing):
            if role not in _MISTRAL_5_FLASH_INDEX_ROLES:
                raise ValueError(
                    f"dsa.sharing entries must be 'full', 'shared', or 'off'; got {role!r}."
                )
            if pattern[sub_idx] != "*" and role != "off":
                raise ValueError(
                    f"dsa.sharing role {role!r} at sublayer {sub_idx} is only valid on "
                    f"attention ('*') sublayers, got {pattern[sub_idx]!r}."
                )
        index_sharing = [sublayer_sharing[sub_idx] for sub_idx in sublayer_indices]
    else:
        index_sharing = [
            "full" if kind in ("full_attention", "shortcut_moe_attn") and index_topk else "off"
            for kind in block_types
        ]

    mtp = config.pop("mtp", None) or {}
    if mtp.get("shortcut_moe") is True:
        raise ValueError("Mistral 5 Flash does not support mtp.shortcut_moe=True.")
    mtp_nope = _parse_mistral_5_flash_nope(mtp.get("nope"), "mtp.nope")

    vision = config.pop("vision_encoder", None)
    if vision is None:
        multimodal = config.pop("multimodal", None) or {}
        if isinstance(multimodal, dict) and multimodal.get("vision_encoder_args"):
            vision = dict(multimodal["vision_encoder_args"])
            for key in (
                "image_token_id",
                "image_break_token_id",
                "image_end_token_id",
                "mm_projector_id",
                "spatial_merge_size",
                "add_pre_mm_projector_layer_norm",
                "projector_gelu_tanh_approximate",
            ):
                if key in multimodal:
                    vision.setdefault(key, multimodal[key])
            if "use_mlp_bias" in multimodal:
                vision.setdefault("adapter_bias", multimodal["use_mlp_bias"])

    converted = config.pop("converted", None) or {}
    mxfp4_experts = bool(converted.get("PackMxfp4RoutedExperts"))
    dsa_fp8_kv_cache = bool(dsa.get("fp8_kv_cache", False))
    num_shared = int(moe.get("num_shared_experts", 1))
    expert_hidden = int(moe["expert_hidden_dim"])
    architectures = [
        Mistral5FlashConfig.conditional_generation_architecture
        if vision is not None
        else Mistral5FlashConfig.causal_lm_architecture
    ]

    adapted: dict[str, Any] = {
        "model_type": Mistral5FlashConfig.model_type,
        "architectures": architectures,
        "dtype": config.get("dtype") or "bfloat16",
        "vocab_size": int(config["vocab_size"]),
        "hidden_size": int(config["hidden_size"]),
        "intermediate_size": int(config["intermediate_size"]),
        "num_hidden_layers": len(block_types),
        "n_sublayers": n_sublayers,
        "num_attention_heads": int(config["num_attention_heads"]),
        "num_key_value_heads": int(config["num_key_value_heads"]),
        "head_dim": int(config["head_dim"]),
        "rope_theta": float(config.get("rope_theta", 10000.0)),
        "rms_norm_eps": float(config.get("rms_norm_eps", 1e-5)),
        "max_position_embeddings": max(
            int(config.get("max_position_embeddings") or 0),
            int(config.get("max_seq_len") or 128_000),
        ),
        "tie_word_embeddings": bool(config.get("tie_word_embeddings", False)),
        "nope": nope,
        "mlp_hidden_act": "relu2",
        "activation_clamp_value": float(config.get("squared_relu_tanh_clamp_scale", 16.0)),
        "unemb_logits_in_fp32": bool(config.get("unemb_logits_in_fp32", True)),
        "residual_in_fp32": True,
        "hybrid_layer_pattern": pattern,
        "block_types": block_types,
        "sublayer_indices": sublayer_indices,
        "gdp_num_heads": int(gdp["n_v_heads"]),
        "gdp_num_groups": int(gdp["n_qk_heads"]),
        "gdp_num_householder": int(gdp["num_householder"]),
        "gdp_head_dim": int(gdp["v_head_dim"]),
        "gdp_key_head_dim": int(gdp["qk_head_dim"]),
        "gdp_conv_kernel": int(gdp["conv_kernel_size"]),
        "gdp_norm_eps": float(config.get("rms_norm_eps", 1e-5)),
        "gdp_g_clamp_value": gdp_g_clamp,
        "gdp_output_gate": str(gdp.get("output_gate", "mamba2")),
        "wide_residual_num_streams": int(wide_residual["num_residuals"]),
        "wide_residual_wide_embedding": bool(wide_residual.get("wide_embedding", False)),
        "wide_residual_learned_retention": True,
        "wide_residual_retention_max_forget": float(retention.get("max_forget", 0.1)),
        "index_topk": index_topk,
        "index_n_heads": int(dsa.get("n_heads", 8)),
        "index_head_dim": int(dsa.get("head_dim", 128)),
        "index_rope_head_dim": int(dsa.get("rope_head_dim", 0)),
        "indexer_match_nope": bool(dsa.get("match_nope", True)),
        "indexer_ssmax_scaling": bool(dsa.get("ssmax_scaling", False)),
        "indexer_norm_eps": float(dsa.get("norm_eps", 1e-6)),
        "dsa_fp8_indexer": bool(dsa.get("fp8_indexer", True)),
        "dsa_fp8_kv_cache": dsa_fp8_kv_cache,
        "index_sharing": index_sharing,
        "n_routed_experts": int(moe["num_experts"]),
        "num_experts_per_tok": int(moe["num_experts_per_tok"]),
        "n_group": int(moe.get("num_expert_groups", 1)),
        "topk_group": int(moe.get("num_expert_groups_per_tok", 1)),
        "routed_scaling_factor": float(moe.get("routed_scale", 1.0)),
        "moe_intermediate_size": expert_hidden,
        "n_shared_experts": num_shared,
        "moe_shared_expert_intermediate_size": expert_hidden * num_shared,
        "moe_latent_size": int(moe["expert_latent_dim"]),
        "moe_use_norm_before_up_proj": True,
        "moe_shortcut_pos1": True,
        "moe_shortcut_post_norm": False,
        "moe_experts_fake_quant": moe.get("experts_fake_quant"),
        "moe_renorm_strategy": str(moe.get("renorm_strategy", "NORMALIZED_SIGMOID")),
        "use_load_balancing_bias": bool(moe.get("use_load_balancing_bias", True)),
        "moe_router_bias_space": str(moe.get("router_bias_space", "logit")),
        "mxfp4_routed_experts": mxfp4_experts,
        "mtp_num_hidden_layers": int(mtp.get("n_layers", 0)),
        "num_nextn_predict_layers": int(mtp.get("depth", 0)),
        "mtp_use_repeated_layer": bool(mtp and int(mtp.get("n_layers", 0)) == 1),
        "mtp_norm_strategy": str(mtp.get("norm_strategy", "megatron")),
        "mtp_target_activation_layers": str(mtp.get("target_activation_layers", "-1")),
        "mtp_is_moe": bool(mtp.get("is_moe", True)),
        "mtp_nope": mtp_nope,
        "moe_shortcut_disable_mtp": True,
        "mtp_dsa_config": dict(mtp["dsa"]) if isinstance(mtp.get("dsa"), dict) else None,
        "vision_config": vision,
    }
    quant_cfg = config.get("quantization_config")
    if quant_cfg is not None:
        quant_cfg = deepcopy(quant_cfg)
    elif mxfp4_experts:
        quant_cfg = {
            "quant_method": "modelopt",
            "quant_algo": "W4A16_MXFP4",
            "group_size": 32,
        }
    if quant_cfg is not None and dsa_fp8_kv_cache:
        target = (
            quant_cfg["quantization"]
            if isinstance(quant_cfg.get("quantization"), dict)
            else quant_cfg
        )
        if "kv_cache_scheme" not in target:
            target.setdefault("kv_cache_quant_algo", "FP8")
    if quant_cfg is not None:
        adapted["quantization_config"] = quant_cfg
    return Mistral5FlashConfig.from_dict(adapted)


def _is_mistral_large4(config: dict) -> bool:
    return bool(config.get("dsa") and config.get("kv_lora_rank") and config.get("lerope"))


_NATIVE_CONFIG_MISTRAL_MATCHERS = (_is_mistral_large4, _is_mistral_5_flash)


def is_mistral_large4_checkpoint(checkpoint_dir: str | Path) -> bool:
    """Whether a directory's params.json describes a Mistral-Large-4 model."""
    params = _read_mistral_params_json(checkpoint_dir)
    return params is not None and _is_mistral_large4(params)


_DEFAULT_IS_MISTRAL_LARGE4_CHECKPOINT = is_mistral_large4_checkpoint


def is_mistral_native_config_checkpoint(checkpoint_dir: str | Path) -> bool:
    """Return whether a directory's params.json maps to a dedicated native config class."""
    if is_mistral_large4_checkpoint is not _DEFAULT_IS_MISTRAL_LARGE4_CHECKPOINT:
        if is_mistral_large4_checkpoint(checkpoint_dir):
            return True
    params = _read_mistral_params_json(checkpoint_dir)
    return params is not None and any(
        matcher(params) for matcher in _NATIVE_CONFIG_MISTRAL_MATCHERS
    )


_MISTRAL_LARGE4_MISTRAL_COMMON = "1.13.0"


def _require_mistral_common_for_mistral_large4() -> None:
    """Mistral-Large-4's tekken.json and chat settings need mistral-common 1.13.0 or later."""
    installed = importlib.metadata.version("mistral-common")
    if Version(installed) < Version(_MISTRAL_LARGE4_MISTRAL_COMMON):
        raise ImportError(
            f"Mistral-Large-4 requires mistral-common>={_MISTRAL_LARGE4_MISTRAL_COMMON} "
            f"(Python 3.11 or later); the installed version is {installed}."
        )


def _adapt_mistral_large4_config(config: dict) -> MistralLarge4Config:
    """Adapt the native MLA/DSA language model, preserving the quantized-layer policy."""
    if (config.get("yarn") or {}).get("apply_scale"):
        raise ValueError("Mistral-Large-4 requires YaRN without magnitude scaling")
    dsa = config.pop("dsa")
    config.update(
        model_type="mistral_large_4",
        architectures=["MistralLarge4ForCausalLM"],
        dtype=config.get("dtype") or "bfloat16",
        index_n_heads=dsa["n_heads"],
        index_head_dim=dsa["head_dim"],
        index_topk=dsa["topk"],
        indexer_norm_eps=dsa["norm_eps"],
        indexer_ssmax_scaling=dsa["ssmax_scaling"],
        index_sharing=dsa["sharing"].split(","),
        fp8_kv_cache=dsa["fp8_kv_cache"],
    )
    if dsa["fp8_kv_cache"] and config.get("quantization_config"):
        config["quantization_config"].setdefault("kv_cache_quant_algo", "FP8")
    num_layers = config["num_hidden_layers"]
    pattern = config.pop("nope").split(",")
    if set(pattern) - {"rope", "nope"} or num_layers % len(pattern):
        raise ValueError("nope must be a rope/nope pattern dividing n_layers")
    config["nope_layer_flags"] = [
        pattern[layer % len(pattern)] == "nope" for layer in range(num_layers)
    ]
    config["indexer_nope_layer_flags"] = (
        list(config["nope_layer_flags"]) if dsa["match_nope"] else [False] * num_layers
    )
    config["kv_source_layers"] = [
        int(layer) for layer in config.pop("kv_sharing")["source_layers_str"].split(",")
    ]
    config = _remap_mistral_yarn_args(config)
    rope = config.pop("rope_scaling")
    config["rope_parameters"] = {
        **rope,
        "rope_theta": config["rope_theta"],
        "attention_factor": 1.0,
    }
    vision = config.pop("vision_encoder", None)
    if vision is not None:
        config["vision_config"] = vision
    return MistralLarge4Config.from_dict(config)


def _remap_mistral_vision_args(config: dict) -> dict:
    if config.get("multimodal"):
        vision_config = config.pop("multimodal")
    else:
        vision_config = config.pop("vision_encoder")

    quant_config = config.get("quantization_config")
    config = {
        "model_type": "pixtral",
        "architectures": ["PixtralForConditionalGeneration"],
        "text_config": _mistral_pretrained_config_from_dict(config),
        "vision_config": PretrainedConfig.from_dict(vision_config),
    }
    if quant_config:
        config["quantization_config"] = quant_config
    return config


def _remap_mistral_yarn_args(config: dict) -> dict:
    yarn_config_map = {
        "factor": "factor",
        "original_max_position_embeddings": "original_max_position_embeddings",
        "beta": "beta_fast",
        "alpha": "beta_slow",
    }
    yarn_config = config.get("yarn") or {}
    apply_scale = yarn_config.pop("apply_scale", True)
    config["rope_scaling"] = {
        "rope_type": "yarn",
        "mscale_all_dim": 1 if apply_scale else 0,
    }
    if not apply_scale:
        config["rope_scaling"]["attention_factor"] = 1.0
        config["rope_scaling"]["mscale"] = 0

    for old_name, new_name in yarn_config_map.items():
        if old_name in yarn_config:
            config["rope_scaling"][new_name] = yarn_config.pop(old_name)

    assert len(yarn_config) == 0, f"Unparsed yarn config: {yarn_config}"

    return config


def _remap_general_mistral_args(config: dict) -> dict:
    # Mistral key -> HF key
    config_mapping = {
        "dim": "hidden_size",
        "norm_eps": "rms_norm_eps",
        "n_kv_heads": "num_key_value_heads",
        "n_layers": "num_hidden_layers",
        "n_heads": "num_attention_heads",
        "hidden_dim": "intermediate_size",
    }
    # HF key -> (Mistral key, default value)
    top_level_mapping_with_default = {
        "model_type": ("model_type", "transformer"),
        "hidden_act": ("activation", "silu"),
        "tie_word_embeddings": ("tied_embeddings", False),
        "max_seq_len": ("max_seq_len", config.get("max_position_embeddings", 128_000)),
        "max_position_embeddings": ("max_position_embeddings", 128_000),
    }

    for key, new_key in config_mapping.items():
        if key in config:
            config[new_key] = config.pop(key)

    for new_key, (key, default_value) in top_level_mapping_with_default.items():
        config[new_key] = config.pop(key, default_value)

    return config


def _remap_mistral_quantization_args(config: dict) -> dict:
    if config.get("quantization"):
        quantization = config.pop("quantization", {})
        if quantization.get("qformat_weight") == "fp8_e4m3":
            qscheme_act = quantization.get("qscheme_act")
            assert qscheme_act in ("NO_SCALES", "TENSOR", None), (
                "Only NO_SCALES and TENSOR (default) are supported for qscheme_act"
            )
            is_dynamic = qscheme_act == "NO_SCALES"
            config["quantization_config"] = {
                "quant_method": "fp8",
                "activation_scheme": "dynamic" if is_dynamic else "static",
            }
        else:
            raise UnsupportedError(f"Found unknown quantization='{quantization}' in config")

    return config


def _remap_mistral_audio_args(config: dict) -> dict:
    whisper_args = config["multimodal"].pop("whisper_model_args")
    encoder_args = whisper_args["encoder_args"]
    downsample_args = whisper_args["downsample_args"]

    quant_config = config.get("quantization_config")
    config = {
        "model_type": "whixtral",
        "architectures": ["VoxtralForConditionalGeneration"],
        "text_config": _mistral_pretrained_config_from_dict(config),
        "audio_config": WhisperConfig(
            num_mel_bins=encoder_args["audio_encoding_args"]["num_mel_bins"],
            window_size=encoder_args["audio_encoding_args"]["window_size"],
            sampling_rate=encoder_args["audio_encoding_args"]["sampling_rate"],
            hop_length=encoder_args["audio_encoding_args"]["hop_length"],
            downsample_factor=downsample_args["downsample_factor"],
            d_model=encoder_args["dim"],
            encoder_layers=encoder_args["n_layers"],
            encoder_ffn_dim=encoder_args["hidden_dim"],
            encoder_attention_heads=encoder_args["n_heads"],
            vocab_size=encoder_args["vocab_size"],
            max_source_positions=encoder_args["max_source_positions"],
            is_encoder_decoder=False,  # Override WhisperConfig default
        ),
    }
    if quant_config:
        config["quantization_config"] = quant_config
    return config


def _remap_moe_args(config: dict) -> dict:
    moe_config_map = {
        "route_every_n": "moe_layer_freq",
        "first_k_dense_replace": "first_k_dense_replace",
        "num_experts_per_tok": "num_experts_per_tok",
        "num_experts": "n_routed_experts",
        "expert_hidden_dim": "moe_intermediate_size",
        "routed_scale": "routed_scaling_factor",
        "num_shared_experts": "n_shared_experts",
        "num_expert_groups": "n_group",
        "num_expert_groups_per_tok": "topk_group",
    }
    moe_config = config.get("moe", {})
    for old_name, new_name in moe_config_map.items():
        if old_name in moe_config:
            value = moe_config.pop(old_name)
            config[new_name] = value

    config["topk_method"] = None
    config["norm_topk_prob"] = True
    config["scoring_func"] = "softmax"

    return config


######################
# End of vllm code
######################


@register_config_loader(CheckpointFormat.MISTRAL)
@register_config_loader(CheckpointFormat.MISTRAL_LARGE_3)
class MistralConfigLoader(BaseConfigLoader):
    def load_pretrained_config(self, checkpoint_dir: str) -> PretrainedConfig:
        """The checkpoint's params.json as the `PretrainedConfig` its model reads."""
        config_dict, config = self._parse_mistral_config(checkpoint_dir)
        if any(matcher(config_dict) for matcher in _NATIVE_CONFIG_MISTRAL_MATCHERS):
            # load() builds these families through ModelConfig.from_pretrained, which calls
            # back into load_pretrained_config (config_utils.py); returning here avoids recursion.
            config._name_or_path = str(checkpoint_dir)
            return config
        return self.load(checkpoint_dir).pretrained_config

    def _load_mistral_config_dict(
        self, checkpoint_dir: str | Path, config_file_name: str
    ) -> dict | None:
        file_path = Path(checkpoint_dir) / Path(config_file_name)

        if file_path.exists() and file_path.is_file():
            with open(file_path) as file:
                return json.load(file)
        return None

    # Adaptation of
    # https://github.com/vllm-project/vllm/blob/48a5fff66e78985a634abac0d8d7f271da744000/vllm/transformers_utils/config.py#L175
    def _parse_mistral_config(self, checkpoint_dir: str):
        config_file_name = "params.json"

        # This function loads a params.json config which
        # should be used when loading models in mistral format
        config_dict = self._load_mistral_config_dict(checkpoint_dir, config_file_name)
        if config_dict is None:
            raise ValueError(
                f"Failed to load '{config_file_name}' config from '{checkpoint_dir}'. "
                f"Only local checkpoints are supported for mistral format."
            )
        assert isinstance(config_dict, dict)

        if (max_position_embeddings := config_dict.get("max_position_embeddings")) is None:
            max_position_embeddings = 128_000
            config_dict["max_position_embeddings"] = max_position_embeddings

        pretrained_config = adapt_config_dict(config_dict)

        # Mistral configs may define sliding_window as list[int]. Convert it
        # to int and add the layer_types list[str] to make it HF compatible
        if (sliding_window := getattr(pretrained_config, "sliding_window", None)) and isinstance(
            sliding_window, list
        ):
            pattern_repeats = pretrained_config.num_hidden_layers // len(sliding_window)
            layer_types = sliding_window * pattern_repeats
            pretrained_config.layer_types = [
                "full_attention" if layer_type is None else "sliding_attention"
                for layer_type in layer_types
            ]
            pretrained_config.sliding_window = next(filter(None, sliding_window), None)

        return config_dict, pretrained_config

    def load(self, checkpoint_dir: str, **kwargs) -> ModelConfig:
        # Re-write from ModelConfig.from_pretrained

        config_dict, pretrained_config = self._parse_mistral_config(checkpoint_dir)

        if any(matcher(config_dict) for matcher in _NATIVE_CONFIG_MISTRAL_MATCHERS):
            # The shared builder derives DSA metadata, tactic-pinned MoE backends, and
            # quantization from the native config returned by load_pretrained_config.
            return ModelConfig.from_pretrained(
                checkpoint_dir, checkpoint_format=CheckpointFormat.MISTRAL, **kwargs
            )

        # Some checkpoints lack torch_dtype, populate with dtype
        pretrained_config.torch_dtype = (
            getattr(pretrained_config, "dtype", torch.bfloat16) or torch.bfloat16
        )
        quant_config = QuantConfig()
        layer_quant_config = None

        hf_quant_config = getattr(pretrained_config, "quantization_config", {}) or {}
        if hf_quant_config.get("quant_method") == "compressed-tensors":
            if "NVFP4" in hf_quant_config.get("config_groups"):
                quant_config.quant_algo = QuantAlgo.NVFP4
                quant_config.group_size = 16
                ignore_list = hf_quant_config.get("ignore", [])
                quant_config.exclude_modules = []
                if "re:.*attn.*" in ignore_list:
                    quant_config.exclude_modules.append("model.layers.*.self_attn.*")
                if "re:vision_encoder.*" in ignore_list:
                    quant_config.exclude_modules.append("vision_encoder*")
                if "re:vision_language_adapter.*" in ignore_list:
                    quant_config.exclude_modules.append("vision_language_adapter*")

            elif "FP8_BLOCK" in hf_quant_config.get("config_groups"):
                quant_config.quant_algo = QuantAlgo.FP8_BLOCK_SCALES
                quant_config.group_size = 128
                quant_config.exclude_modules = [
                    "language_model.model.layers.*.self_attn.q_a_proj*",
                    "language_model.model.layers.*.self_attn.kv_a_proj_with_mqa*",
                    "model.layers.*.self_attn.q_a_proj*",
                    "model.layers.*.self_attn.kv_a_proj_with_mqa*",
                ]
        elif hf_quant_config.get("quant_method") == "fp8":
            # Used for Eagle3 weight
            if (
                hf_quant_config.get("weight_block_size") is not None
                or hf_quant_config.get("activation_scheme", None) == "static"
            ):
                # hf_quant_config.get("weight_block_size") is for Eagle3 weight
                # hf_quant_config.get("activation_scheme", None) == "static" is for DeepSeek V3 FP8 per tensor hack
                quant_config.quant_algo = QuantAlgo.FP8_BLOCK_SCALES
                quant_config.exclude_modules = ["*kv_b_proj*", "*k_b_proj*", "*eh_proj"]

                block_size = hf_quant_config.get("weight_block_size")
                if block_size is not None:
                    assert tuple(block_size) == (128, 128), (
                        f"FP8_BLOCK_SCALES only supports block_size=(128,128), current block_size: {block_size}"
                    )
                else:
                    block_size = (128, 128)
                quant_config.group_size = block_size[0]

        # model_kwargs is not supported for Mistral format checkpoints
        # Extract it from kwargs to avoid passing to ModelConfig.__init__ (which doesn't accept it)
        model_kwargs = kwargs.pop("model_kwargs", None)
        if model_kwargs:
            logger.warning(
                "model_kwargs is not supported for Mistral format checkpoints. "
                f"Ignoring model_kwargs: {model_kwargs}"
            )

        kwargs.pop("trust_remote_code", None)  # ModelConfig does not have this input parameter
        if kwargs.get("moe_tactic") is not None:
            # As from_pretrained does: build the model for the family the tactic implies.
            # The literal model code is built for, derived from the tactic as
            # ModelConfig.from_pretrained derives it (see MoEImplRequest.backend_for).
            architectures = pretrained_config.architectures
            kwargs["moe_backend"] = ModelConfig.pinned_moe_backend(
                kwargs["moe_tactic"],
                quant_config,
                layer_quant_config,
                architecture=architectures[0] if architectures else "",
            )
        model_config = ModelConfig(
            pretrained_config=pretrained_config,
            quant_config=quant_config,
            quant_config_dict=layer_quant_config,
            **kwargs,
        )
        from tensorrt_llm._torch.models.modeling_mistral_large3 import Mistral3Gate

        model_config.pretrained_config.gate_cls = Mistral3Gate
        # Native (mistral-format) checkpoints are served through the
        # mistral-common tokenizer/processor, which applies its own chat
        # template. Tag the config with a dedicated serving model_type so the
        # serving layer resolves the mistral-common renderer and the
        # placeholder metadata (registered under "mistral_common" in
        # modeling_mistral.py) via the normal config path - i.e.
        # resolve_top_level_model_type() - instead of having to inspect the
        # live input processor.
        model_config.pretrained_config.input_processor_type = "mistral_common"
        model_config.pretrained_config.model_type = "mistral_common"
        model_config._frozen = True
        return model_config
