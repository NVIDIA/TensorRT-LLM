# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from transformers import GptOssConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models import modeling_gpt_oss
from tensorrt_llm._utils import get_hf_rope_theta

pytestmark = pytest.mark.cpu_only


def _make_hf_gpt_oss_config(**extra_kwargs) -> GptOssConfig:
    return GptOssConfig(
        num_hidden_layers=1,
        hidden_size=256,
        intermediate_size=256,
        head_dim=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=16,
        num_experts_per_tok=2,
        vocab_size=1024,
        sliding_window=128,
        rope_scaling={
            "rope_type": "yarn",
            "factor": 32.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "original_max_position_embeddings": 4096,
            "rope_theta": 150000.0,
            "truncate": False,
        },
        torch_dtype=torch.bfloat16,
        **extra_kwargs,
    )


def _init_gpt_oss(config: GptOssConfig) -> modeling_gpt_oss.GptOssForCausalLM:
    with patch.object(modeling_gpt_oss, "Transformer", return_value=torch.nn.Module()):
        return modeling_gpt_oss.GptOssForCausalLM(ModelConfig(pretrained_config=config))


def test_native_gpt_oss_config_preserves_experts_and_rope() -> None:
    config = _make_hf_gpt_oss_config()
    before_rope = deepcopy(config.rope_scaling)

    model = _init_gpt_oss(config)

    assert model.config.num_local_experts == 16
    assert model.config.num_experts_per_tok == 2
    assert model.config.rope_scaling == before_rope
    assert get_hf_rope_theta(model.config) == 150000.0


def test_partial_legacy_rope_field_preserves_native_rope() -> None:
    config = _make_hf_gpt_oss_config(rope_scaling_factor=8.0)
    before_rope = deepcopy(config.rope_scaling)

    model = _init_gpt_oss(config)

    assert model.config.rope_scaling == before_rope
    assert get_hf_rope_theta(model.config) == 150000.0


def test_native_experts_with_legacy_rope_fields_retain_native_theta() -> None:
    config = _make_hf_gpt_oss_config(
        rope_scaling_factor=8.0,
        rope_ntk_beta=16.0,
        rope_ntk_alpha=2.0,
        initial_context_length=2048,
    )
    before_rope = deepcopy(config.rope_scaling)

    model = _init_gpt_oss(config)

    assert model.config.rope_scaling == before_rope
    assert get_hf_rope_theta(model.config) == 150000.0


def test_legacy_expert_names_preserve_native_rope() -> None:
    config = _make_hf_gpt_oss_config(
        num_experts=32,
        experts_per_token=8,
        rope_scaling_factor=8.0,
    )
    before_rope = deepcopy(config.rope_scaling)

    model = _init_gpt_oss(config)

    assert model.config.num_local_experts == 32
    assert model.config.num_experts_per_tok == 8
    assert model.config.rope_scaling == before_rope
    assert get_hf_rope_theta(model.config) == 150000.0


def test_legacy_gpt_oss_fields_are_normalized(tmp_path) -> None:
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRotaryEmbedding

    config = _make_hf_gpt_oss_config(
        num_experts=32,
        experts_per_token=4,
        rope_scaling_factor=8.0,
        rope_ntk_beta=16.0,
        rope_ntk_alpha=2.0,
        initial_context_length=2048,
    )

    model = _init_gpt_oss(config)

    assert model.config.num_local_experts == 32
    assert model.config.num_experts_per_tok == 4
    assert model.config.rope_scaling["rope_type"] == "yarn"
    assert model.config.rope_scaling["truncate"] is False
    assert model.config.rope_scaling["factor"] == 8.0
    assert model.config.rope_scaling["beta_fast"] == 16.0
    assert model.config.rope_scaling["beta_slow"] == 2.0
    assert model.config.rope_scaling["original_max_position_embeddings"] == 2048
    assert get_hf_rope_theta(model.config) == 150000.0

    rotary = GptOssRotaryEmbedding(config=model.config)
    assert rotary.rope_type == "yarn"

    model.config.save_pretrained(tmp_path)
    reloaded = GptOssConfig.from_pretrained(tmp_path)
    assert reloaded.rope_scaling["rope_type"] == "yarn"
    assert reloaded.rope_scaling["truncate"] is False
