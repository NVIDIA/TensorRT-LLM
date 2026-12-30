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
"""CPU unit tests for Mistral 5 Flash configuration and MistralConfigLoader."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import pytest

from tensorrt_llm._torch.configs.mistral_5_flash import (
    DEFAULT_HYBRID_LAYER_PATTERN,
    Mistral5FlashConfig,
    fold_hybrid_layer_pattern,
)
from tensorrt_llm._torch.models.checkpoints.mistral.config_loader import (
    MistralConfigLoader,
    adapt_config_dict,
)
from tensorrt_llm.quantization.mode import QuantAlgo


def _make_mistral_5_flash_params() -> dict:
    """Return a canonical Mistral 5 Flash params.json dictionary."""
    return {
        "dim": 5632,
        "n_layers": 92,
        "head_dim": 256,
        "hidden_dim": 22528,
        "n_heads": 32,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "max_seq_len": 1048576,
        "rope_theta": 10000.0,
        "nope": "nope",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "hybrid_layer_pattern": DEFAULT_HYBRID_LAYER_PATTERN,
        "gdp": {
            "n_qk_heads": 40,
            "n_v_heads": 40,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "num_householder": 3,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": -20.0},
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "retention": {"max_forget": 0.1},
            }
        },
        "dsa": {
            "topk": 2048,
            "n_heads": 8,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": 7168,
            "num_shared_experts": 1,
            "expert_latent_dim": 1536,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "logit",
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "norm_strategy": "megatron",
            "target_activation_layers": "-1",
            "is_moe": True,
            "nope": "nope",
        },
        "vision_encoder": {
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "head_dim": 128,
            "num_channels": 3,
            "image_size": 1540,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2,
            "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False,
            "projector_gelu_tanh_approximate": True,
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }


def _assert_mistral_5_flash_fields(cfg: Mistral5FlashConfig) -> None:
    assert isinstance(cfg, Mistral5FlashConfig)
    assert cfg.model_type == "mistral_5_flash"
    assert cfg.architectures == ["Mistral5FlashForConditionalGeneration"]
    assert cfg.num_hidden_layers == 56
    assert cfg.n_sublayers == 92
    assert len(cfg.block_types) == 56
    assert len(cfg.sublayer_indices) == 56

    counts = Counter(cfg.block_types)
    assert counts == {
        "linear_attention": 16,
        "mlp": 4,
        "shortcut_moe_attn": 12,
        "shortcut_moe_gdp": 24,
    }
    assert cfg.sublayer_indices[:8] == [0, 1, 2, 3, 4, 5, 7, 9]
    assert cfg.sublayer_indices[-3:] == [89, 90, 91]

    # GDP settings
    assert cfg.gdp_num_heads == 40
    assert cfg.gdp_num_groups == 40
    assert cfg.gdp_key_head_dim == 128
    assert cfg.gdp_head_dim == 64
    assert cfg.gdp_num_householder == 3
    assert cfg.gdp_conv_kernel == 4
    assert cfg.gdp_g_clamp_value == pytest.approx(20.0)
    assert cfg.gdp_conv_dim == 28160
    assert (cfg.gdp_conv_dim - 40 * 64) // (2 * 128) == 100

    # Wide residual
    assert cfg.wide_residual_num_streams == 3
    assert cfg.wide_residual_retention_max_forget == pytest.approx(0.1)
    assert cfg.residual_in_fp32 is True

    # DSA sparse MQA & FP8 indexer
    assert cfg.index_topk == 2048
    assert cfg.index_n_heads == 8
    assert cfg.index_head_dim == 128
    assert cfg.dsa_fp8_indexer is True
    assert cfg.dsa_fp8_kv_cache is True
    assert cfg.index_sharing.count("full") == 12
    assert cfg.index_sharing.count("off") == 44

    # Latent shortcut MoE
    assert cfg.n_routed_experts == 512
    assert cfg.num_experts_per_tok == 10
    assert cfg.routed_scaling_factor == pytest.approx(3.16)
    assert cfg.moe_latent_size == 1536
    assert cfg.moe_intermediate_size == 7168
    assert cfg.moe_shared_expert_intermediate_size == 7168
    assert cfg.moe_router_bias_space == "logit"
    assert cfg.activation_clamp_value == pytest.approx(16.0)
    assert cfg.mxfp4_routed_experts is True

    # MTP
    assert cfg.mtp_num_hidden_layers == 1
    assert cfg.mtp_depth == 3
    assert cfg.mtp_use_repeated_layer is True
    assert cfg.moe_shortcut_disable_mtp is True

    # Unembedding logits
    assert cfg.unemb_logits_in_fp32 is True

    # Vision
    assert cfg.has_vision is True
    vision = cfg.vision_config
    assert vision is not None
    assert vision.num_hidden_layers == 30
    assert vision.hidden_size == 2048
    assert vision.intermediate_size == 6144
    assert vision.num_attention_heads == 16
    assert vision.head_dim == 128
    assert vision.image_size == 1540
    assert vision.patch_size == 14
    assert vision.spatial_merge_size == 2
    assert vision.projector_gelu_tanh_approximate is True
    assert vision.image_token_id == 10
    assert vision.image_break_token_id == 12
    assert vision.image_end_token_id == 13


@pytest.mark.cpu_only
def test_fold_hybrid_layer_pattern_92_to_56() -> None:
    block_types, sublayer_indices, sublayer_to_block = fold_hybrid_layer_pattern(
        DEFAULT_HYBRID_LAYER_PATTERN
    )
    assert len(DEFAULT_HYBRID_LAYER_PATTERN) == 92
    assert len(block_types) == 56
    assert len(sublayer_indices) == 56
    assert set(sublayer_to_block.keys()) == set(range(92))
    assert max(sublayer_to_block.values()) == 55
    for block_idx, sub_idx in enumerate(sublayer_indices):
        assert sublayer_to_block[sub_idx] == block_idx


@pytest.mark.cpu_only
def test_adapt_config_dict_and_loader_precedence(tmp_path: Path) -> None:
    params = _make_mistral_5_flash_params()
    # Includes num_shared_experts > 0, verifying Mistral 5 Flash matches before Mistral Large 3.
    cfg = adapt_config_dict(params)
    _assert_mistral_5_flash_fields(cfg)

    (tmp_path / "params.json").write_text(json.dumps(params))

    loader = MistralConfigLoader()
    loaded_cfg = loader.load_pretrained_config(str(tmp_path))
    _assert_mistral_5_flash_fields(loaded_cfg)

    model_cfg = loader.load(str(tmp_path))
    assert isinstance(model_cfg.pretrained_config, Mistral5FlashConfig)
    assert model_cfg.quant_config.quant_algo == QuantAlgo.W4A16_MXFP4
    assert model_cfg.quant_config.group_size == 32


@pytest.mark.cpu_only
def test_text_only_params_selects_causal_lm_architecture() -> None:
    params = _make_mistral_5_flash_params()
    params.pop("vision_encoder")
    cfg = adapt_config_dict(params)
    assert isinstance(cfg, Mistral5FlashConfig)
    assert cfg.architectures == ["Mistral5FlashForCausalLM"]
    assert cfg.has_vision is False


@pytest.mark.cpu_only
def test_real_checkpoint_params_if_available() -> None:
    metadata_dir = os.environ.get("MISTRAL_5_FLASH_METADATA_DIR")
    if not metadata_dir:
        pytest.skip("Set MISTRAL_5_FLASH_METADATA_DIR to validate against checkpoint params.json.")
    params_path = Path(metadata_dir) / "params.json"
    assert params_path.is_file()

    loader = MistralConfigLoader()
    cfg = loader.load_pretrained_config(metadata_dir)
    _assert_mistral_5_flash_fields(cfg)
