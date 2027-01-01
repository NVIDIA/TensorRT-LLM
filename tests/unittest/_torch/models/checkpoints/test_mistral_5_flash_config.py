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
"""CPU unit tests for Mistral 5 Flash checkpoint config, loader, and input plumbing."""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from transformers import AutoConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

import tensorrt_llm._torch.configs as torch_configs
import tensorrt_llm._torch.modeling_v2._router_index as router_index_mod
import tensorrt_llm._torch.models.modeling_mistral as modeling_mistral_mod
from tensorrt_llm._torch.configs import Mistral5FlashConfig, Mistral5FlashVisionConfig
from tensorrt_llm._torch.configs.mistral_5_flash import (
    DEFAULT_HYBRID_LAYER_PATTERN,
    fold_hybrid_layer_pattern,
)
from tensorrt_llm._torch.models.checkpoints.mistral.config_loader import (
    MistralConfigLoader,
    _is_mistral_5_flash,
    adapt_config_dict,
    is_mistral_native_config_checkpoint,
)
from tensorrt_llm._torch.pyexecutor.config_utils import load_pretrained_config
from tensorrt_llm._torch.pyexecutor.model_loader import construct_checkpoint_loader
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.inputs.registry import create_input_processor
from tensorrt_llm.inputs.utils import NATIVE_MISTRAL_MODEL_TYPES, renders_from_loaded_media
from tensorrt_llm.llmapi import llm as llm_module
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, TorchLlmArgs
from tensorrt_llm.llmapi.llm_utils import ModelLoader
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

_PUBLISHED_DSA_SHARING = ",".join(
    "full" if symbol == "*" else "off" for symbol in DEFAULT_HYBRID_LAYER_PATTERN
)


def _make_published_non_default_params() -> dict[str, Any]:
    """Return a published-layout params.json dict with non-default field values."""
    return {
        "dim": 4096,
        "n_layers": 92,
        "head_dim": 128,
        "hidden_dim": 16384,
        "n_heads": 24,
        "n_kv_heads": 2,
        "norm_eps": 1e-6,
        "vocab_size": 131072,
        "tied_embeddings": True,
        "max_position_embeddings": 524288,
        "rope_theta": 50000.0,
        "nope": "rope",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 12.5,
        "unemb_logits_in_fp32": False,
        "yarn": None,
        "llama_4_scaling": None,
        "hybrid_layer_pattern": DEFAULT_HYBRID_LAYER_PATTERN,
        "gdp": {
            "n_qk_heads": 32,
            "n_v_heads": 32,
            "qk_head_dim": 96,
            "v_head_dim": 48,
            "num_householder": 2,
            "conv_kernel_size": 6,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": -15.5},
        },
        "residual": {
            "residual_discount": None,
            "wide_residual": {
                "num_residuals": 4,
                "wide_embedding": True,
                "retention": {"init": 0.999, "max_forget": 0.25},
            },
        },
        "dsa": {
            "topk": 1024,
            "n_heads": 4,
            "head_dim": 64,
            "rope_head_dim": 32,
            "match_nope": False,
            "ssmax_scaling": True,
            "norm_eps": 1e-5,
            "sharing": _PUBLISHED_DSA_SHARING,
            "fp8_indexer": False,
            "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": 128,
            "num_experts_per_tok": 6,
            "num_expert_groups": 4,
            "num_expert_groups_per_tok": 2,
            "routed_scale": 2.25,
            "expert_hidden_dim": 3072,
            "num_shared_experts": 2,
            "expert_latent_dim": 1024,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "SOFTMAX",
            "use_load_balancing_bias": False,
            "router_bias_space": "score",
        },
        "mtp": {
            "n_layers": 2,
            "depth": 4,
            "norm_strategy": "rmsnorm",
            "target_activation_layers": "-2",
            "is_moe": False,
            "nope": "rope",
            "dsa": {"topk": 1024, "fp8_kv_cache": False},
        },
        "vision_encoder": {
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_hidden_layers": 24,
            "num_attention_heads": 8,
            "head_dim": 128,
            "num_channels": 3,
            "image_size": 1024,
            "max_image_size": 1540,
            "patch_size": 16,
            "rope_theta": 20000.0,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": 4,
            "add_pre_mm_projector_layer_norm": False,
            "adapter_bias": True,
            "projector_gelu_tanh_approximate": False,
            "image_token_id": 20,
            "image_break_token_id": 21,
            "image_end_token_id": 22,
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }


def _assert_non_default_fields(cfg: Mistral5FlashConfig) -> None:
    assert isinstance(cfg, Mistral5FlashConfig)
    assert cfg.model_type == "mistral_5_flash"
    assert cfg.architectures == ["Mistral5FlashForConditionalGeneration"]
    assert cfg.dtype == torch.bfloat16
    assert cfg.hidden_size == 4096
    assert cfg.intermediate_size == 16384
    assert cfg.vocab_size == 131072
    assert cfg.tie_word_embeddings is True
    assert cfg.max_position_embeddings == 524288
    assert cfg.num_attention_heads == 24
    assert cfg.num_key_value_heads == 2
    assert cfg.head_dim == 128
    assert cfg.rope_theta == pytest.approx(50000.0)
    assert cfg.rms_norm_eps == pytest.approx(1e-6)
    assert cfg.nope is False
    assert cfg.activation_clamp_value == pytest.approx(12.5)
    assert cfg.unemb_logits_in_fp32 is False
    assert cfg.num_hidden_layers == 56
    assert cfg.n_sublayers == 92
    assert Counter(cfg.block_types) == {
        "linear_attention": 16,
        "mlp": 4,
        "shortcut_moe_attn": 12,
        "shortcut_moe_gdp": 24,
    }
    assert cfg.sublayer_indices[:8] == [0, 1, 2, 3, 4, 5, 7, 9]
    assert cfg.sublayer_indices[-3:] == [89, 90, 91]

    # GDP
    assert cfg.gdp_num_heads == 32
    assert cfg.gdp_num_groups == 32
    assert cfg.gdp_key_head_dim == 96
    assert cfg.gdp_head_dim == 48
    assert cfg.gdp_num_householder == 2
    assert cfg.gdp_conv_kernel == 6
    assert cfg.gdp_g_clamp_value == pytest.approx(15.5)
    assert cfg.gdp_conv_dim == 2 * (32 * 48) + 3 * (32 * 96)

    # Wide residual
    assert cfg.wide_residual_num_streams == 4
    assert cfg.wide_residual_wide_embedding is True
    assert cfg.wide_residual_retention_max_forget == pytest.approx(0.25)

    # DSA
    assert cfg.index_topk == 1024
    assert cfg.index_n_heads == 4
    assert cfg.index_head_dim == 64
    assert cfg.index_rope_head_dim == 32
    assert cfg.indexer_match_nope is False
    assert cfg.indexer_ssmax_scaling is True
    assert cfg.indexer_norm_eps == pytest.approx(1e-5)
    assert cfg.dsa_fp8_indexer is False
    assert cfg.dsa_fp8_kv_cache is True
    assert cfg.index_sharing.count("full") == 12
    assert cfg.index_sharing.count("off") == 44

    # Latent shortcut MoE
    assert cfg.n_routed_experts == 128
    assert cfg.num_experts_per_tok == 6
    assert cfg.n_group == 4
    assert cfg.topk_group == 2
    assert cfg.routed_scaling_factor == pytest.approx(2.25)
    assert cfg.moe_intermediate_size == 3072
    assert cfg.n_shared_experts == 2
    assert cfg.moe_shared_expert_intermediate_size == 6144
    assert cfg.moe_latent_size == 1024
    assert cfg.moe_renorm_strategy == "SOFTMAX"
    assert cfg.use_load_balancing_bias is False
    assert cfg.moe_router_bias_space == "score"
    assert cfg.mxfp4_routed_experts is True

    # MTP
    assert cfg.mtp_num_hidden_layers == 2
    assert cfg.num_nextn_predict_layers == 4
    assert cfg.mtp_use_repeated_layer is False
    assert cfg.mtp_norm_strategy == "rmsnorm"
    assert cfg.mtp_target_activation_layers == "-2"
    assert cfg.mtp_is_moe is False
    assert cfg.mtp_nope is False
    assert cfg.mtp_dsa_config == {"topk": 1024, "fp8_kv_cache": False}

    # Vision
    assert cfg.has_vision is True
    vision = cfg.vision_config
    assert isinstance(vision, Mistral5FlashVisionConfig)
    assert vision.hidden_size == 1024
    assert vision.intermediate_size == 4096
    assert vision.num_hidden_layers == 24
    assert vision.num_attention_heads == 8
    assert vision.image_size == 1024
    assert vision.max_image_size == 1540
    assert vision.patch_size == 16
    assert vision.spatial_merge_size == 4
    assert vision.add_pre_mm_projector_layer_norm is False
    assert vision.adapter_bias is True
    assert vision.projector_gelu_tanh_approximate is False
    assert (cfg.image_token_id, cfg.image_break_token_id, cfg.image_end_token_id) == (20, 21, 22)
    assert cfg.get_text_config() is cfg


def test_fold_hybrid_layer_pattern_92_to_56() -> None:
    block_types, sublayer_indices = fold_hybrid_layer_pattern(DEFAULT_HYBRID_LAYER_PATTERN)
    assert len(DEFAULT_HYBRID_LAYER_PATTERN) == 92
    assert len(block_types) == 56
    assert len(sublayer_indices) == 56
    assert sublayer_indices[:8] == [0, 1, 2, 3, 4, 5, 7, 9]
    assert sublayer_indices[-3:] == [89, 90, 91]

    with pytest.raises(ValueError, match="must not be empty"):
        fold_hybrid_layer_pattern("")
    with pytest.raises(ValueError, match="Unexpected symbol"):
        fold_hybrid_layer_pattern("M?E")


def test_config_exports_autoconfig_and_validation(tmp_path: Path) -> None:
    assert "Mistral5FlashConfig" in torch_configs.__all__
    assert "Mistral5FlashVisionConfig" in torch_configs.__all__
    assert CONFIG_MAPPING["mistral_5_flash"] is Mistral5FlashConfig
    assert CONFIG_MAPPING["mistral_5_flash_vision"] is Mistral5FlashVisionConfig

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral_5_flash"}))
    auto_cfg = AutoConfig.from_pretrained(str(tmp_path))
    assert isinstance(auto_cfg, Mistral5FlashConfig)
    assert auto_cfg.architectures == ["Mistral5FlashForCausalLM"]

    with pytest.raises(ValueError, match="num_key_value_heads"):
        Mistral5FlashConfig(num_attention_heads=32, num_key_value_heads=3)
    with pytest.raises(ValueError, match="gdp_num_groups"):
        Mistral5FlashConfig(gdp_num_heads=40, gdp_num_groups=3)
    with pytest.raises(ValueError, match="num_experts_per_tok"):
        Mistral5FlashConfig(n_routed_experts=8, num_experts_per_tok=9)
    with pytest.raises(ValueError, match="index_topk"):
        Mistral5FlashConfig(index_topk=0)
    with pytest.raises(ValueError, match="gdp_g_clamp_value"):
        Mistral5FlashConfig(gdp_g_clamp_value=0.0)
    with pytest.raises(ValueError, match="moe_router_bias_space"):
        Mistral5FlashConfig(moe_router_bias_space="invalid")  # type: ignore[arg-type]

    # Contradictory block/layer/sublayer fields are rejected in __init__.
    with pytest.raises(ValueError, match="block_types must match"):
        Mistral5FlashConfig(hybrid_layer_pattern="M*", block_types=["mlp", "full_attention"])
    with pytest.raises(ValueError, match="sublayer_indices must match"):
        Mistral5FlashConfig(hybrid_layer_pattern="M*E", sublayer_indices=[0, 2])
    with pytest.raises(ValueError, match="layer_types must match"):
        Mistral5FlashConfig(hybrid_layer_pattern="M*", layer_types=["dense", "full_attention"])
    with pytest.raises(ValueError, match="n_sublayers"):
        Mistral5FlashConfig(hybrid_layer_pattern="M*", n_sublayers=4)

    # index_sharing roles, block-type compatibility, and index_topk are validated in __init__.
    with pytest.raises(ValueError, match="index_sharing entries"):
        Mistral5FlashConfig(hybrid_layer_pattern="M*", index_sharing=["off", "bad_role"])
    with pytest.raises(ValueError, match="only valid on full_attention"):
        Mistral5FlashConfig(hybrid_layer_pattern="M*", index_sharing=["full", "full"])
    with pytest.raises(ValueError, match="requires a positive index_topk"):
        Mistral5FlashConfig(
            hybrid_layer_pattern="M*", index_topk=None, index_sharing=["off", "full"]
        )


def test_dsa_sharing_sublayer_mapping_expansion_and_errors() -> None:
    params = _make_published_non_default_params()
    params["n_layers"] = 4
    params["hybrid_layer_pattern"] = "M*E*"
    params["dsa"]["sharing"] = "off,full,off,shared"
    cfg = adapt_config_dict(params)
    assert isinstance(cfg, Mistral5FlashConfig)
    # Folded blocks map to sublayers [0, 1, 3]; block-position indexing would misread sublayer 2.
    assert cfg.sublayer_indices == [0, 1, 3]
    assert cfg.index_sharing == ["off", "full", "shared"]

    # Single-value and even divisor expansion.
    for sharing, expected in (
        ("off", ["off", "off", "off", "off"]),
        ("off,full", ["off", "full", "off", "full"]),
    ):
        expand_params = _make_published_non_default_params()
        expand_params["n_layers"] = 4
        expand_params["hybrid_layer_pattern"] = "M*M*"
        expand_params["dsa"]["sharing"] = sharing
        expanded = adapt_config_dict(expand_params)
        assert isinstance(expanded, Mistral5FlashConfig)
        assert expanded.index_sharing == expected

    # Non-divisor length raises ValueError.
    bad_len = _make_published_non_default_params()
    bad_len["n_layers"] = 4
    bad_len["hybrid_layer_pattern"] = "M*M*"
    bad_len["dsa"]["sharing"] = "off,full,shared"
    with pytest.raises(ValueError, match="Cannot expand dsa.sharing length 3 to 4"):
        adapt_config_dict(bad_len)

    # Non-off role on non-attention sublayer or with topk=0 / topk=None raises ValueError.
    bad_sublayer = _make_published_non_default_params()
    bad_sublayer["n_layers"] = 4
    bad_sublayer["hybrid_layer_pattern"] = "M*E*"
    bad_sublayer["dsa"]["sharing"] = "off,full,full,off"
    with pytest.raises(ValueError, match="sublayer 2"):
        adapt_config_dict(bad_sublayer)

    zero_topk = _make_published_non_default_params()
    zero_topk["dsa"]["topk"] = 0
    with pytest.raises(ValueError, match="index_topk must be positive"):
        adapt_config_dict(zero_topk)

    none_topk = _make_published_non_default_params()
    none_topk["dsa"]["topk"] = None
    with pytest.raises(ValueError, match="requires a positive index_topk"):
        adapt_config_dict(none_topk)


def test_adapt_config_dict_loader_and_checkpoint_loader_parity(tmp_path: Path) -> None:
    params = _make_published_non_default_params()
    original = deepcopy(params)
    assert _is_mistral_5_flash(params) is True

    cfg = adapt_config_dict(params)
    assert params == original
    _assert_non_default_fields(cfg)

    assert is_mistral_native_config_checkpoint(tmp_path) is False
    (tmp_path / "params.json").write_text(json.dumps(params))
    assert is_mistral_native_config_checkpoint(tmp_path) is True

    loader = MistralConfigLoader()
    loaded_cfg = loader.load_pretrained_config(str(tmp_path))
    _assert_non_default_fields(loaded_cfg)
    assert isinstance(
        load_pretrained_config(str(tmp_path), checkpoint_format="mistral"),
        Mistral5FlashConfig,
    )
    assert isinstance(
        ModelLoader.load_hf_model_config(str(tmp_path), checkpoint_format="mistral"),
        Mistral5FlashConfig,
    )

    # Full construct_checkpoint_loader path with real ModelLoader kwargs and tactic pinning.
    checkpoint_loader = construct_checkpoint_loader(None, "mistral")
    model_cfg = checkpoint_loader.load_config(
        str(tmp_path),
        trust_remote_code=True,
        mapping=Mapping(world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1),
        max_seq_len=32768,
        max_num_tokens=32768,
        moe_backend="AUTO",
        moe_tactic="cutlass",
    )
    assert isinstance(model_cfg.pretrained_config, Mistral5FlashConfig)
    assert model_cfg.pretrained_config.max_position_embeddings == 524288
    assert model_cfg.max_seq_len == 32768
    assert model_cfg.moe_backend == "CUTLASS"
    assert model_cfg.quant_config.quant_algo == QuantAlgo.W4A16_MXFP4
    assert model_cfg.quant_config.group_size == 32
    assert model_cfg.quant_config.kv_cache_quant_algo == QuantAlgo.FP8
    assert model_cfg._frozen is True

    # Packed marker is required: experts_fake_quant alone leaves checkpoint unquantized.
    bf16_dir = tmp_path / "bf16"
    bf16_dir.mkdir()
    bf16_params = _make_published_non_default_params()
    bf16_params.pop("converted")
    (bf16_dir / "params.json").write_text(json.dumps(bf16_params))
    bf16_model_cfg = loader.load(str(bf16_dir))
    assert bf16_model_cfg.pretrained_config.mxfp4_routed_experts is False
    assert bf16_model_cfg.quant_config.quant_algo is None
    assert bf16_model_cfg.quant_config.kv_cache_quant_algo is None


def test_text_only_and_multimodal_fallback_adaptation() -> None:
    params = _make_published_non_default_params()
    vision = params.pop("vision_encoder")
    params["dtype"] = "float16"
    text_cfg = adapt_config_dict(params)
    assert isinstance(text_cfg, Mistral5FlashConfig)
    assert text_cfg.dtype == torch.float16
    assert text_cfg.architectures == ["Mistral5FlashForCausalLM"]
    assert text_cfg.has_vision is False
    assert (
        text_cfg.image_token_id,
        text_cfg.image_break_token_id,
        text_cfg.image_end_token_id,
    ) == (
        None,
        None,
        None,
    )

    mm_params = _make_published_non_default_params()
    mm_params.pop("vision_encoder")
    mm_params["multimodal"] = {
        "vision_encoder_args": {
            "hidden_size": vision["hidden_size"],
            "intermediate_size": vision["intermediate_size"],
            "num_hidden_layers": vision["num_hidden_layers"],
            "num_attention_heads": vision["num_attention_heads"],
            "image_size": vision["image_size"],
            "patch_size": vision["patch_size"],
        },
        "image_token_id": 10,
        "image_break_token_id": 12,
        "image_end_token_id": 13,
        "spatial_merge_size": 2,
        "use_mlp_bias": True,
    }
    mm_cfg = adapt_config_dict(mm_params)
    assert isinstance(mm_cfg, Mistral5FlashConfig)
    assert mm_cfg.has_vision is True
    assert mm_cfg.vision_config is not None
    assert mm_cfg.vision_config.adapter_bias is True


@pytest.mark.parametrize(
    "unsupported_key,value",
    [
        ("quantization", {"qformat_weight": "fp8_e4m3"}),
        ("yarn", {"factor": 2.0}),
        ("rope_scaling", {"rope_type": "yarn"}),
        ("llama_4_scaling", {"beta": 0.1, "original_max_position_embeddings": 8192}),
        ("sliding_window", 4096),
    ],
)
def test_adapt_config_dict_rejects_unsupported_keys(unsupported_key: str, value: Any) -> None:
    params = _make_published_non_default_params()
    params[unsupported_key] = value
    with pytest.raises(ValueError, match=unsupported_key):
        adapt_config_dict(params)


def test_adapt_config_dict_rejects_invalid_mistral_5_flash_params() -> None:
    cases = [
        ({"hybrid_layer_pattern": "M*"}, "hybrid_layer_pattern has 2 sublayers"),
        ({"ffn_type": "silu"}, "ffn_type"),
        ({"nope": "nope,rope"}, "nope"),
        ({"residual_in_fp32": False}, "residual_in_fp32"),
    ]
    for overrides, match in cases:
        params = _make_published_non_default_params()
        params.update(overrides)
        with pytest.raises(ValueError, match=match):
            adapt_config_dict(params)

    bad_gdp = _make_published_non_default_params()
    bad_gdp["gdp"]["n_v_heads"] = 20
    with pytest.raises(ValueError, match="Mistral 5 Flash GDP"):
        adapt_config_dict(bad_gdp)

    bad_retention = _make_published_non_default_params()
    bad_retention["residual"]["wide_residual"]["learned_retention"] = False
    with pytest.raises(ValueError, match="learned_retention"):
        adapt_config_dict(bad_retention)

    for moe_override, match in (
        ({"shortcut_moe_pos1": False}, "shortcut_moe_pos1"),
        ({"expert_latent_rms_norm": False}, "expert_latent_rms_norm"),
        ({"shortcut_moe_post_norm": True}, "shortcut_moe_post_norm"),
        ({"shortcut_disable_mtp": False}, "shortcut_disable_mtp"),
    ):
        bad_moe = _make_published_non_default_params()
        bad_moe["moe"].update(moe_override)
        with pytest.raises(ValueError, match=match):
            adapt_config_dict(bad_moe)

    bad_mtp_nope = _make_published_non_default_params()
    bad_mtp_nope["mtp"]["nope"] = "invalid"
    with pytest.raises(ValueError, match="mtp.nope"):
        adapt_config_dict(bad_mtp_nope)

    bad_mtp_shortcut = _make_published_non_default_params()
    bad_mtp_shortcut["mtp"]["shortcut_moe"] = True
    with pytest.raises(ValueError, match="mtp.shortcut_moe"):
        adapt_config_dict(bad_mtp_shortcut)


def test_model_loader_and_engine_quant_config_agree(tmp_path: Path) -> None:
    # 1. Published packed MXFP4 layout (no inline quantization_config in params.json).
    published_dir = tmp_path / "published"
    published_dir.mkdir()
    (published_dir / "params.json").write_text(json.dumps(_make_published_non_default_params()))

    llm_args = TorchLlmArgs(
        model=str(published_dir),
        checkpoint_format=CheckpointFormat.MISTRAL,
        skip_tokenizer_init=True,
    )
    loader = ModelLoader(llm_args)
    assert loader._is_mistral_native_config_checkpoint() is True
    assert loader._update_from_hf_quant_config() is True
    engine_quant = MistralConfigLoader().load(str(published_dir)).quant_config
    assert llm_args.quant_config.quant_algo == engine_quant.quant_algo == QuantAlgo.W4A16_MXFP4
    assert llm_args.quant_config.group_size == engine_quant.group_size == 32
    assert (
        llm_args.quant_config.kv_cache_quant_algo
        == engine_quant.kv_cache_quant_algo
        == QuantAlgo.FP8
    )

    # HF format must not treat params.json as Mistral-native.
    hf_args = TorchLlmArgs(
        model=str(published_dir),
        checkpoint_format=CheckpointFormat.HF,
        skip_tokenizer_init=True,
    )
    assert ModelLoader(hf_args)._is_mistral_native_config_checkpoint() is False

    # 2. Explicit ModelOpt quantization_config in params.json with a different algorithm.
    explicit_dir = tmp_path / "explicit_modelopt"
    explicit_dir.mkdir()
    explicit_params = _make_published_non_default_params()
    explicit_params["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "W4A8_MXFP4_MXFP8",
        "group_size": 32,
    }
    (explicit_dir / "params.json").write_text(json.dumps(explicit_params))
    explicit_args = TorchLlmArgs(
        model=str(explicit_dir),
        checkpoint_format=CheckpointFormat.MISTRAL,
        kv_cache_config=KvCacheConfig(dtype="fp8"),
        skip_tokenizer_init=True,
    )
    assert ModelLoader(explicit_args)._update_from_hf_quant_config() is True
    explicit_engine_quant = MistralConfigLoader().load(str(explicit_dir)).quant_config
    assert (
        explicit_args.quant_config.quant_algo
        == explicit_engine_quant.quant_algo
        == QuantAlgo.W4A8_MXFP4_MXFP8
    )
    assert explicit_args.quant_config.group_size == explicit_engine_quant.group_size == 32
    assert (
        explicit_args.quant_config.kv_cache_quant_algo
        == explicit_engine_quant.kv_cache_quant_algo
        == QuantAlgo.FP8
    )

    # 3. Authoritative hf_quant_config.json overrides params.json in both readers.
    hf_q_dir = tmp_path / "hf_quant"
    hf_q_dir.mkdir()
    (hf_q_dir / "params.json").write_text(json.dumps(_make_published_non_default_params()))
    (hf_q_dir / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "producer": {"name": "modelopt", "version": "0.25.0"},
                "quantization": {
                    "quant_algo": "W4A8_MXFP4_MXFP8",
                    "group_size": 32,
                    "kv_cache_quant_algo": "FP8",
                },
            }
        )
    )
    hf_q_args = TorchLlmArgs(
        model=str(hf_q_dir),
        checkpoint_format=CheckpointFormat.MISTRAL,
        skip_tokenizer_init=True,
    )
    assert ModelLoader(hf_q_args)._update_from_hf_quant_config() is True
    hf_q_engine_quant = MistralConfigLoader().load(str(hf_q_dir)).quant_config
    assert (
        hf_q_args.quant_config.quant_algo
        == hf_q_engine_quant.quant_algo
        == QuantAlgo.W4A8_MXFP4_MXFP8
    )
    assert hf_q_args.quant_config.group_size == hf_q_engine_quant.group_size == 32
    assert (
        hf_q_args.quant_config.kv_cache_quant_algo
        == hf_q_engine_quant.kv_cache_quant_algo
        == QuantAlgo.FP8
    )

    # 4. Unquantized checkpoint (no PackMxfp4RoutedExperts, no quantization_config).
    bf16_dir = tmp_path / "bf16"
    bf16_dir.mkdir()
    bf16_params = _make_published_non_default_params()
    bf16_params.pop("converted")
    (bf16_dir / "params.json").write_text(json.dumps(bf16_params))
    bf16_args = TorchLlmArgs(
        model=str(bf16_dir),
        checkpoint_format=CheckpointFormat.MISTRAL,
        skip_tokenizer_init=True,
    )
    assert ModelLoader(bf16_args)._update_from_hf_quant_config() is False
    bf16_engine_quant = MistralConfigLoader().load(str(bf16_dir)).quant_config
    assert bf16_args.quant_config.quant_algo is None
    assert bf16_engine_quant.quant_algo is None


def test_base_llm_try_load_hf_model_config_uses_native_format_for_m5f_and_ml4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    m5f_dir = tmp_path / "m5f"
    m5f_dir.mkdir()
    (m5f_dir / "params.json").write_text(json.dumps(_make_published_non_default_params()))

    ml4_dir = tmp_path / "ml4"
    ml4_dir.mkdir()
    (ml4_dir / "params.json").write_text(
        json.dumps({"dsa": {"topk": 2048}, "kv_lora_rank": 512, "lerope": True})
    )

    generic_dir = tmp_path / "generic"
    generic_dir.mkdir()
    (generic_dir / "params.json").write_text(json.dumps({"dim": 4096, "n_layers": 32}))

    missing_dir = tmp_path / "does_not_exist"

    recorded: list[dict[str, Any]] = []
    monkeypatch.setattr(
        llm_module.ModelLoader,
        "load_hf_model_config",
        staticmethod(lambda model, **kwargs: recorded.append(kwargs)),
    )

    for model_dir, expect_format in (
        (m5f_dir, True),
        (ml4_dir, True),
        (generic_dir, False),
        (missing_dir, False),
    ):
        recorded.clear()
        args = SimpleNamespace(
            model=str(model_dir),
            trust_remote_code=False,
            checkpoint_format=CheckpointFormat.MISTRAL,
        )
        llm_module.BaseLLM._try_load_hf_model_config(
            SimpleNamespace(args=args, _hf_model_dir=None, _is_remote_engine_frontend=False)
        )
        expected: dict[str, Any] = {"trust_remote_code": False}
        if expect_format:
            expected["checkpoint_format"] = CheckpointFormat.MISTRAL
        assert recorded == [expected]


def test_create_input_processor_mistral_v2_dispatch_and_unpatched_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unregistered_cfg = SimpleNamespace(
        architectures=["MistralLarge4ForCausalLM"],
        model_type="mistral_large_4",
    )
    cfg = Mistral5FlashConfig(vision_config=Mistral5FlashVisionConfig())
    created: list[tuple[type, str]] = []

    class _FakeV2Processor:
        def __init__(self, model_path: str, config: Any, tokenizer: Any, **kwargs: Any) -> None:
            del config, tokenizer, kwargs
            created.append((type(self), model_path))

    class _FakeNativeProcessor:
        def __init__(self, model_path: str, config: Any, tokenizer: Any, **kwargs: Any) -> None:
            del config, tokenizer, kwargs
            created.append((type(self), model_path))

    monkeypatch.setattr(
        modeling_mistral_mod,
        "MistralNativeInputProcessor",
        _FakeNativeProcessor,
    )

    # Without patching modeling_v2_input_processor, Mistral-native configs with no V2 processor
    # fall back cleanly to MistralNativeInputProcessor.
    monkeypatch.setattr(
        MistralConfigLoader,
        "load",
        lambda self, path: SimpleNamespace(pretrained_config=unregistered_cfg),
    )
    proc_unpatched = create_input_processor("/fake/ml4", None, CheckpointFormat.MISTRAL)
    assert isinstance(proc_unpatched, _FakeNativeProcessor)

    # Mistral 5 Flash resolves its registered Modeling V2 input processor unpatched, and
    # create_input_processor dispatches to the Modeling V2 processor class.
    resolved_cls = router_index_mod.modeling_v2_input_processor(cfg)
    assert resolved_cls is not None
    assert resolved_cls.__name__ == "Mistral5FlashInputProcessor"

    monkeypatch.setattr(
        MistralConfigLoader,
        "load",
        lambda self, path: SimpleNamespace(pretrained_config=cfg),
    )
    monkeypatch.setattr(
        router_index_mod,
        "modeling_v2_input_processor",
        lambda config: _FakeV2Processor if config is cfg else None,
    )
    proc_v2 = create_input_processor("/fake/m5f", None, CheckpointFormat.MISTRAL)
    assert isinstance(proc_v2, _FakeV2Processor)
    assert created == [
        (_FakeNativeProcessor, "/fake/ml4"),
        (_FakeV2Processor, "/fake/m5f"),
    ]


def test_native_mistral_model_types_includes_mistral_5_flash() -> None:
    assert "mistral_5_flash" in NATIVE_MISTRAL_MODEL_TYPES
    assert renders_from_loaded_media("mistral_5_flash") is True
