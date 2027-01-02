# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test native HF configuration, including the original EKA auto_map."""

import json

import pytest
from tokenizers import Tokenizer, models
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerFast

from tensorrt_llm._torch import configs

pytestmark = pytest.mark.cpu_only

_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"


def test_offline_config_and_tokenizer(tmp_path):
    data = {
        "model_type": "eka_v1",
        "architectures": ["EkaV1ForCausalLM"],
        "auto_map": {"AutoConfig": "configuration_eka.EkaV1Config"},
        "vocab_size": 256000,
        "hidden_size": 2688,
        "num_attention_heads": 32,
        "num_hidden_layers": 52,
        "tie_word_embeddings": False,
        "hybrid_override_pattern": _PATTERN,
        "moe_layer_freq": [int(kind == "E") for kind in _PATTERN],
        "mamba_num_groups": 8,
        "mamba_state_dim": 128,
        "n_group": 1,
        "max_position_embeddings": 65536,
        "rope_theta": 10000.0,
        "rope_scaling": {"type": "yarn", "factor": 16, "original_max_position_embeddings": 4096},
    }
    (tmp_path / "config.json").write_text(json.dumps(data))
    config = AutoConfig.from_pretrained(tmp_path, trust_remote_code=False)
    assert isinstance(config, configs.EkaV1Config)
    assert config.layer_types.count("linear_attention") == 23
    assert config.layer_types.count("moe") == 23
    assert config.layer_types.count("full_attention") == 6
    assert config.n_group == 1 and config.n_groups == 8
    assert config.ssm_state_size == 128
    assert config.conv_kernel == 4 and config.chunk_size == 128
    assert config.rope_parameters["rope_type"] == "yarn"
    assert config.rope_parameters["original_max_position_embeddings"] == 4096
    assert not config.tie_word_embeddings
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"<unk>": 0, "hello": 1}, unk_token="<unk>"))
    )
    tokenizer.save_pretrained(tmp_path)
    restored_tokenizer = AutoTokenizer.from_pretrained(tmp_path, trust_remote_code=False)
    assert restored_tokenizer is not None
    assert restored_tokenizer.encode("hello") == [1]
    config.save_pretrained(tmp_path)
    restored = AutoConfig.from_pretrained(tmp_path, trust_remote_code=False)
    assert restored.hybrid_override_pattern == _PATTERN
    assert restored.rope_parameters == config.rope_parameters


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_hidden_layers": 5},
        {"hybrid_override_pattern": "MEMEM-"},
        {"moe_layer_freq": [1, 0, 0, 1, 0, 0]},
        {"layer_types": ["mamba"] * 6},
        {"n_groups": 1},
        {"mamba_d_conv": 8, "conv_kernel": 4},
        {"mamba_chunk_size": 256, "chunk_size": 128},
        {"mamba_chunk_size": 0},
        {"rope_scaling": {"type": "yarn", "rope_type": "default"}},
        {"rope_parameters": {}, "rope_scaling": {"type": "yarn"}},
    ],
)
def test_reject_inconsistent_config(overrides):
    data = {
        "num_hidden_layers": 6,
        "hybrid_override_pattern": "MEMEM*",
        "moe_layer_freq": [0, 1, 0, 1, 0, 0],
        "mamba_num_groups": 8,
    }
    with pytest.raises(ValueError):
        configs.EkaV1Config(**(data | overrides))


def test_mamba_aliases():
    config = configs.EkaV1Config(mamba_d_conv=8, mamba_chunk_size=256)
    assert config.conv_kernel == 8
    assert config.chunk_size == 256
