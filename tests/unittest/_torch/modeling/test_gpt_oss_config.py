# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import GptOssConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models import modeling_gpt_oss
from tensorrt_llm._utils import get_hf_rope_theta

pytestmark = pytest.mark.cpu_only


def _make_hf_gpt_oss_config(**extra_kwargs) -> GptOssConfig:
    hf_cfg = GptOssConfig(
        num_hidden_layers=1,
        hidden_size=256,
        intermediate_size=256,
        head_dim=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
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
    if not hasattr(hf_cfg, "num_experts"):
        hf_cfg.num_experts = hf_cfg.num_local_experts
    return hf_cfg


def test_gpt_oss_hf_config_without_rope_scaling_factor() -> None:
    hf_cfg = _make_hf_gpt_oss_config()
    assert hasattr(hf_cfg, "num_experts")
    assert not hasattr(hf_cfg, "rope_scaling_factor")
    assert not hasattr(hf_cfg, "experts_per_token")

    with patch.object(modeling_gpt_oss, "Transformer", return_value=torch.nn.Module()):
        model = modeling_gpt_oss.GptOssForCausalLM(ModelConfig(pretrained_config=hf_cfg))

    assert model.config.rope_scaling["factor"] == 32.0
    assert model.config.num_local_experts == 4
    assert model.config.num_experts_per_tok == 2


def test_gpt_oss_hf_config_without_experts_per_token() -> None:
    hf_cfg = _make_hf_gpt_oss_config()
    hf_cfg.rope_scaling_factor = 16.0
    assert hasattr(hf_cfg, "num_experts")
    assert not hasattr(hf_cfg, "experts_per_token")

    with patch.object(modeling_gpt_oss, "Transformer", return_value=torch.nn.Module()):
        model = modeling_gpt_oss.GptOssForCausalLM(ModelConfig(pretrained_config=hf_cfg))

    assert model.config.rope_scaling["factor"] == 32.0
    assert model.config.num_local_experts == 4
    assert model.config.num_experts_per_tok == 2


def test_gpt_oss_legacy_config_with_rope_scaling_factor() -> None:
    legacy_cfg = SimpleNamespace(
        num_hidden_layers=1,
        hidden_size=256,
        intermediate_size=256,
        head_dim=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        experts_per_token=2,
        vocab_size=1024,
        sliding_window=128,
        initial_context_length=4096,
        rope_theta=150000.0,
        rope_scaling_factor=32.0,
        rope_ntk_alpha=1.0,
        rope_ntk_beta=32.0,
        torch_dtype=torch.bfloat16,
    )

    with patch.object(modeling_gpt_oss, "Transformer", return_value=torch.nn.Module()):
        model = modeling_gpt_oss.GptOssForCausalLM(ModelConfig(pretrained_config=legacy_cfg))

    assert model.config.num_local_experts == 8
    assert model.config.num_experts_per_tok == 2
    assert model.config.rope_scaling == {
        "factor": 32.0,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "original_max_position_embeddings": 4096,
    }


@pytest.mark.parametrize(
    "extra_kwargs",
    [
        {
            "rope_scaling_factor": 8.0,
            "rope_ntk_beta": 16.0,
            "rope_ntk_alpha": 2.0,
            "initial_context_length": 2048,
        },
        {"experts_per_token": 4, "initial_context_length": 4096},
        {"experts_per_token": 4, "rope_scaling_factor": 8.0},
    ],
    ids=[
        "all_rope_without_experts_per_token",
        "official_hf_config_shape",
        "experts_per_token_with_partial_rope",
    ],
)
def test_incomplete_legacy_gpt_oss_configs_preserve_experts_and_rope(
    extra_kwargs: dict,
) -> None:
    """Native HF configs (including official checkpoints with experts_per_token) stay untouched."""
    config = _make_hf_gpt_oss_config(**extra_kwargs)
    before_rope = deepcopy(config.rope_scaling)

    with patch.object(modeling_gpt_oss, "Transformer", return_value=torch.nn.Module()):
        model = modeling_gpt_oss.GptOssForCausalLM(ModelConfig(pretrained_config=config))

    assert model.config.num_local_experts == 4
    assert model.config.num_experts_per_tok == 2
    assert model.config.rope_scaling == before_rope
    assert get_hf_rope_theta(model.config) == 150000.0


def test_legacy_gpt_oss_fields_merge_existing_rope_scaling(tmp_path) -> None:
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRotaryEmbedding

    config = _make_hf_gpt_oss_config(
        num_experts=32,
        experts_per_token=4,
        rope_scaling_factor=8.0,
        rope_ntk_beta=16.0,
        rope_ntk_alpha=2.0,
        initial_context_length=2048,
    )

    with patch.object(modeling_gpt_oss, "Transformer", return_value=torch.nn.Module()):
        model = modeling_gpt_oss.GptOssForCausalLM(ModelConfig(pretrained_config=config))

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
