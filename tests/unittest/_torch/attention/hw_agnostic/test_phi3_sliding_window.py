# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock, patch, sentinel

import pytest
import torch

from tensorrt_llm._torch.models.modeling_phi3 import (
    Attention,
    Phi3Attention,
    Phi3DecoderLayer,
    Phi3ForCausalLM,
    RopeParams,
)
from tensorrt_llm._torch.pyexecutor.py_executor_creator import _validate_phi3_cache_window

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "window, overrides, expected",
    [
        (2047, {}, 2047),
        (None, {}, None),
        (0, {}, None),
        (4096, {}, None),
        (2047, {"attention_window_size": 1024}, 1024),
        (2047, {"attention_window_size": None}, None),
    ],
)
def test_phi3_sliding_window(window, overrides, expected):
    config = SimpleNamespace(
        hidden_size=3072,
        num_attention_heads=32,
        num_key_value_heads=32,
        max_position_embeddings=4096,
        sliding_window=window,
        attention_bias=False,
        torch_dtype=None,
    )
    model_config = SimpleNamespace(pretrained_config=config, max_seq_len=4096)
    with (
        patch.object(RopeParams, "from_config"),
        patch.object(Attention, "__init__", return_value=None),
    ):
        attention = Phi3Attention(model_config, layer_idx=0)

    layer = SimpleNamespace(
        input_layernorm=Mock(),
        self_attn=Mock(attention_window_size=attention.attention_window_size),
        post_attention_layernorm=Mock(return_value=(sentinel.normalized, sentinel.residual)),
        mlp=Mock(),
    )
    Phi3DecoderLayer.forward(
        layer,
        position_ids=None,
        hidden_states=sentinel.hidden_states,
        attn_metadata=sentinel.attn_metadata,
        residual=None,
        lora_params=sentinel.lora_params,
        **overrides,
    )

    assert layer.self_attn.call_args.kwargs["attention_window_size"] == expected
    assert layer.self_attn.call_args.kwargs["lora_params"] is sentinel.lora_params
    assert "attention_window_size" not in layer.mlp.call_args.kwargs


@pytest.fixture
def phi3_model() -> Mock:
    model = Mock(spec=Phi3ForCausalLM)
    model.config = SimpleNamespace(
        architectures=["Phi3ForCausalLM"],
        sliding_window=2047,
        max_position_embeddings=4096,
        num_hidden_layers=2,
    )
    model.modules.return_value = (model,)
    return model


@pytest.mark.parametrize(
    "windows, max_seq_len, valid",
    [
        ([2046], 4096, False),
        ([2047], 4096, True),
        ([1024], 4096, False),
        ([2047, 1024], 4096, False),
        ([1024], 1024, True),
        ([2047, 1024], 1024, True),
    ],
)
def test_phi3_kv_cache_window(phi3_model, windows, max_seq_len, valid):
    cache = SimpleNamespace(max_attention_window=windows)
    if valid:
        _validate_phi3_cache_window(phi3_model, cache, max_seq_len)
    else:
        with pytest.raises(ValueError, match="max_attention_window.*2047"):
            _validate_phi3_cache_window(phi3_model, cache, max_seq_len)


def test_phi3_kv_cache_window_in_multimodal_model(phi3_model):
    wrapper = Mock(spec=torch.nn.Module)
    wrapper.config = SimpleNamespace(architectures=["Phi4MMForCausalLM"])
    wrapper.modules.return_value = (wrapper, phi3_model)
    cache = SimpleNamespace(max_attention_window=[2047, 1024])
    with pytest.raises(ValueError, match="max_attention_window.*2047"):
        _validate_phi3_cache_window(wrapper, cache, 4096)


def test_phi3_kv_cache_window_ignores_other_models():
    model = torch.nn.Module()
    model.config = SimpleNamespace(
        architectures=["Phi3ForCausalLM"],
        sliding_window=2047,
        max_position_embeddings=4096,
        num_hidden_layers=1,
    )
    _validate_phi3_cache_window(model, SimpleNamespace(max_attention_window=[1024]), 4096)
