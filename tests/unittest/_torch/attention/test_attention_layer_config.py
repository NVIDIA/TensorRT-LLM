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

from dataclasses import dataclass, replace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.attention.backends import (
    AttentionLayerConfig,
    AttentionLayerConfigExtension,
    trtllm,
)
from tensorrt_llm._torch.attention.backends.fp4_mla import fp4_mla_context
from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs, MLAParams
from tensorrt_llm._torch.attention.backends.sparse.csa2 import backend as csa2
from tensorrt_llm._torch.attention.backends.sparse.csa2.layer_config import CSA2LayerConfig
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Params
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import DeepseekV4TrtllmAttention
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.layer_config import (
    DeepSeekV4LayerConfig,
)
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import DeepSeekV4Params
from tensorrt_llm._torch.attention.backends.utils import create_attention
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only


@dataclass(frozen=True)
class _Tuning(AttentionLayerConfigExtension):
    block_size: int


def test_layer_config_composes_mla_and_custom_settings():
    dense = AttentionLayerConfig(layer_idx=3, num_heads=8, num_kv_heads=2, head_dim=24)
    assert dense.mla_params is None
    assert not dense.is_mla_enable
    assert dense.out_head_size(False) == dense.out_head_size(True) == 24
    assert dense.kv_lora_rank is None
    assert dense.predicted_tokens_per_seq == 1

    mla = MLAParams(kv_lora_rank=32, qk_rope_head_dim=8, v_head_dim=12, predicted_tokens_per_seq=3)
    tuning = _Tuning(block_size=16)
    layer = replace(dense, mla_params=mla, extensions=(tuning,))
    assert layer.is_mla_enable
    assert layer.mla_params is mla
    assert layer.get_extension(_Tuning) is tuning
    assert layer.predicted_tokens_per_seq == 3
    assert layer.out_head_size(False) == 12
    assert layer.out_head_size(True) == 32
    assert replace(layer, mla_params=replace(mla, rope_append=False)).out_head_size(True) == 40
    assert not dense.has_extension(_Tuning)
    with pytest.raises(KeyError):
        dense.get_extension(_Tuning)


@pytest.fixture
def cpu_layer_init(monkeypatch):
    monkeypatch.setattr(trtllm, "get_sm_version", lambda: 100)
    monkeypatch.setattr(trtllm, "is_sm_120f", lambda: False)
    monkeypatch.setattr(
        torch, "ones", lambda size, *, dtype, device: torch.full((size,), 1, dtype=dtype)
    )
    monkeypatch.setattr(
        torch, "zeros", lambda size, *, dtype, device: torch.full((size,), 0, dtype=dtype)
    )


def test_fp4_mla_reuses_the_fp8_view_after_first_prefill(monkeypatch, cpu_layer_init):
    build = Mock(wraps=fp4_mla_context._build_fp8_mla_context_attn)
    monkeypatch.setattr(fp4_mla_context, "_build_fp8_mla_context_attn", build)
    views = []

    def record_view(layer: trtllm.TrtllmAttention, *args: object) -> None:
        assert layer._fmha_manager is not None
        (fp8_library,) = layer._fmha_manager.fmha_libs
        assert isinstance(fp8_library, trtllm.FallbackFmha)
        assert fp8_library.attn is layer.attn_layer_config
        views.append(layer.attn_layer_config)

    monkeypatch.setattr(trtllm.TrtllmAttention, "forward", record_view)
    layer = trtllm.TrtllmAttention(
        layer_idx=7,
        num_heads=1,
        head_dim=8,
        mla_params=MLAParams(),
        quant_config=QuantConfig(
            quant_algo=QuantAlgo.FP8_BLOCK_SCALES, kv_cache_quant_algo=QuantAlgo.NVFP4
        ),
        fmha_libs=["fp4_mla", trtllm.FallbackFmha],
        use_fmha_libs_env=False,
    )
    config = layer.attn_layer_config
    assert layer._fmha_manager is not None
    (library,) = layer._fmha_manager.fmha_libs
    assert isinstance(library, trtllm.Fp4MlaFmha)
    forward = library.fp8_context_forward
    assert forward is not None
    build.assert_not_called()
    q = torch.empty(1)
    forward(q, q, q, Mock(), AttentionForwardArgs())
    config.rotary_cos_sin = torch.empty(1)
    forward(q, q, q, Mock(), AttentionForwardArgs())
    build.assert_called_once_with(layer)
    assert views[0] is views[1]
    assert views[1].rotary_cos_sin is config.rotary_cos_sin
    assert views[0].has_fp8_kv_cache and views[0].layer_idx == 0
    assert views[0].has_fp8_block_wise
    assert views[0].get_quantize_output_dtype(use_nvfp4_output=False) == torch.float8_e4m3fn
    assert config.has_fp4_kv_cache and config.layer_idx == 7


def test_backend_registers_extensions_before_fmha_selection(monkeypatch, cpu_layer_init):
    params = DeepSeekV4Params(compress_ratios=[1, 1])
    tuning = _Tuning(16)
    configs = []

    def check_extensions(self):
        config = self.attn_layer_config
        assert config.sparse_attention_config is params
        assert config.get_extension(_Tuning) is tuning
        assert config.compress_ratio == 1
        configs.append(config)

    monkeypatch.setattr(trtllm.TrtllmAttention, "_rebuild_fmha_manager", check_extensions)
    for index in range(2):
        backend = DeepseekV4TrtllmAttention(
            layer_idx=index,
            num_heads=8,
            num_kv_heads=1,
            head_dim=512,
            mla_params=MLAParams(),
            sparse_params=params,
            extensions=(tuning,),
        )
        config = backend.attn_layer_config
        settings = config.get_extension(DeepSeekV4LayerConfig)
        assert settings._nvfp4_compress_scale_quant_orig is config.kv_scale_quant_orig
        assert not hasattr(backend, "_nvfp4_compress_scale_quant_orig")
        assert not hasattr(config, "attn_sink")

    first, second = configs
    assert first.get_extension(DeepSeekV4LayerConfig) is not second.get_extension(
        DeepSeekV4LayerConfig
    )


def test_csa2_registers_resolved_settings_and_caller_extension(monkeypatch, cpu_layer_init):
    monkeypatch.setattr(csa2, "get_sm_version", lambda: 100)
    monkeypatch.setattr(csa2, "is_sm_100f", lambda: True)
    tuning = _Tuning(16)
    backend = create_attention(
        "TRTLLM",
        layer_idx=0,
        num_heads=8,
        num_kv_heads=1,
        head_dim=512,
        sparse_params=CSA2Params(compute_backend="trtllm", use_fp8_staging=False),
        kv_cache_dtype="fp8",
        skip_create_weights_in_init=True,
        extensions=(tuning,),
    )
    assert isinstance(backend, csa2.CSA2TrtllmAttention)
    config = backend.attn_layer_config
    assert config.get_extension(_Tuning) is tuning
    settings = config.get_extension(CSA2LayerConfig)
    assert settings.compute_backend == "trtllm"
    assert settings.swa_cache_format == "swa_fp8"
    assert settings.staging_dtype == torch.bfloat16
    assert not settings._is_swa_layer
    assert not hasattr(backend, "_is_swa_layer")
    assert config.kv_cache_dtype == "auto"
    assert not (settings.fused_context or settings.fused_decode or settings.gen_fmha_layer)


def test_layer_config_rejects_duplicate_extensions():
    with pytest.raises(ValueError, match="Duplicate layer extension"):
        AttentionLayerConfig(
            layer_idx=0,
            num_heads=1,
            num_kv_heads=1,
            head_dim=8,
            extensions=(_Tuning(8), _Tuning(16)),
        )


def test_extension_fields_have_one_owner():
    @dataclass
    class _Buffer(AttentionLayerConfigExtension):
        block_size: int = 8

    @dataclass
    class _Geometry(AttentionLayerConfigExtension):
        head_dim: int = 32

    buffer = _Buffer()
    config = AttentionLayerConfig(
        layer_idx=0, num_heads=1, num_kv_heads=1, head_dim=8, extensions=(buffer,)
    )
    config.block_size = 16
    assert buffer.block_size == 16
    buffer.block_size = 32
    assert config.block_size == 32
    with pytest.raises(ValueError, match="block_size"):
        replace(config, extensions=(buffer, _Tuning(8)))
    with pytest.raises(ValueError, match="head_dim"):
        replace(config, extensions=(_Geometry(),))
