# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock
from weakref import ref

import pytest
import torch
from transformers import LlamaConfig
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig

from tensorrt_llm._errors import UnsupportedError
from tensorrt_llm._torch.attention.attention import Attention
from tensorrt_llm._torch.attention.backends.fmha import TrtllmGenFmha
from tensorrt_llm._torch.attention.backends.fmha.manager import FmhaManager
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_utils import apply_layerwise_kv_cache_quant_config
from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.model_loader import (
    _resolve_layerwise_kv_cache,
    validate_and_set_kv_cache_quant,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, NGramDecodingConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.utils.fp4_utils import nvfp4_scaling_vector_size

pytestmark = pytest.mark.cpu_only


def test_explicit_dtype_overrides_recipe():
    config = ModelConfig(
        layerwise_kv_cache_quant_algos={"model.layers.0.self_attn": "NVFP4"},
        quant_config=QuantConfig(quant_algo="NVFP4"),
        quant_config_dict={"proj": QuantConfig(quant_algo="NVFP4")},
    )
    assert not config.quant_config.quant_mode.has_fp8_kv_cache()
    assert not config.quant_config_dict["proj"].layer_quant_mode.has_fp8_kv_cache()
    args = SimpleNamespace(kv_cache_config=KvCacheConfig(dtype="fp8"))
    resolved = _resolve_layerwise_kv_cache(config, args)
    validate_and_set_kv_cache_quant(resolved, args.kv_cache_config.dtype)
    assert not resolved.layerwise_kv_cache_quant_algos
    assert resolved.quant_config.quant_mode.has_fp8_kv_cache()
    assert resolved.quant_config_dict["proj"].layer_quant_mode.has_fp8_kv_cache()
    assert nvfp4_scaling_vector_size(resolved.quant_config) == 16
    assert nvfp4_scaling_vector_size(resolved.quant_config_dict["proj"]) == 16
    assert config.quant_config.kv_cache_quant_algo is None


def _recipe_args(*, speculative_config=None, **cache_options) -> SimpleNamespace:
    return SimpleNamespace(
        kv_cache_config=KvCacheConfig(dtype="auto", use_kv_cache_manager_v2=True, **cache_options),
        max_beam_width=1,
        speculative_config=speculative_config,
        sleep_config=None,
        kv_connector_config=None,
        kv_cache_compression_config=None,
        cache_transceiver_config=None,
        enable_locality_domains=False,
    )


def test_recipe_accepts_host_tier_but_not_disk(monkeypatch):
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.model_loader.get_sm_version", lambda: 100)
    model_config = ModelConfig(
        pretrained_config=Qwen3Config.from_dict(
            {"head_dim": 128, "architectures": ["Qwen3ForCausalLM"]}
        ),
        attn_backend="TRTLLM",
        layerwise_kv_cache_quant_algos={"model.layers.0.self_attn": "NVFP4"},
    )
    args = _recipe_args(tokens_per_block=64, host_cache_size=8 << 20)
    assert _resolve_layerwise_kv_cache(model_config, args) is model_config
    args.kv_cache_config = args.kv_cache_config.model_copy(
        update={"disk_cache_size": 8 << 20, "disk_cache_path": "/tmp"}
    )
    with pytest.raises(UnsupportedError, match="disk/remote"):
        _resolve_layerwise_kv_cache(model_config, args)


@pytest.mark.parametrize(
    "options, sm, error",
    [
        ({"tokens_per_block": 16}, 100, "32 or 64 tokens"),
        ({"host_cache_size": -1}, 100, "nonnegative host_cache_size"),
        ({"speculative_config": NGramDecodingConfig(max_draft_len=1)}, 100, "speculation"),
        ({}, 90, "SM100 or SM103"),
    ],
)
def test_recipe_rejects_unsupported_configuration(options, sm, error, monkeypatch):
    config = ModelConfig(
        pretrained_config=LlamaConfig.from_dict({"num_hidden_layers": 1}),
        attn_backend="TRTLLM",
        layerwise_kv_cache_quant_algos={"model.layers.0.self_attn": "NVFP4"},
    )
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.model_loader.get_sm_version", lambda: sm)
    with pytest.raises(UnsupportedError, match=error):
        _resolve_layerwise_kv_cache(config, _recipe_args(**options))


def test_recipe_rejects_active_sliding_window():
    pretrained = LlamaConfig()
    pretrained.update({"sliding_window": 4096})
    config = ModelConfig(
        pretrained_config=pretrained,
        attn_backend="TRTLLM",
        layerwise_kv_cache_quant_algos={"model.layers.0.self_attn": "FP8"},
    )
    with pytest.raises(UnsupportedError, match="full-context"):
        _resolve_layerwise_kv_cache(config, _recipe_args())
    pretrained.update({"use_sliding_window": False})
    assert _resolve_layerwise_kv_cache(config, _recipe_args()) is config


def _attention(index: int, quant: QuantConfig, kv_heads: int = 2) -> Attention:
    # Construct only the modules that receive the recipe. No weights or CUDA context.
    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.layer_idx = index
    layer.num_heads = 4
    layer.num_key_value_heads = kv_heads
    layer.attention_chunk_size = None
    layer.head_dim = 128
    layer.has_quant_scale = False
    layer._lora_enabled = False
    layer.quant_config = quant
    layer.qkv_proj = torch.nn.Module()
    layer.qkv_proj.quant_config = quant
    return layer


def _creator(config: ModelConfig, layers: dict[str, Attention]) -> KvCacheCreator:
    config.extra_attrs["attn_layers"] = {name: ref(layer) for name, layer in layers.items()}
    creator = KvCacheCreator.__new__(KvCacheCreator)
    creator._model_engine = SimpleNamespace(model=SimpleNamespace(model_config=config))
    creator._mapping = config.mapping
    creator._kv_cache_manager_cls = KVCacheManagerV2
    return creator


def _native_manager() -> FmhaManager:
    manager = FmhaManager.__new__(FmhaManager)
    manager.fmha_libs = [TrtllmGenFmha.__new__(TrtllmGenFmha)]
    return manager


def test_nvfp4_kv_checks_decode_with_fp8_output() -> None:
    config = ModelConfig(
        pretrained_config=LlamaConfig.from_dict({"num_hidden_layers": 1, "dtype": torch.float16}),
        attn_backend="TRTLLM",
        layerwise_kv_cache_quant_algos={"model.layers.0.self_attn": "NVFP4"},
    )
    layer = _attention(0, QuantConfig(quant_algo="FP8", kv_cache_quant_algo="NVFP4"))
    layer.qkv_proj.kv_scales = layer.qkv_proj.inv_kv_scales = torch.ones(3)
    layer.o_proj = SimpleNamespace(has_nvfp4=False, force_dynamic_quantization=False)
    layer.attn_output_gate = layer.is_marlin_enabled = False
    attn = TrtllmAttention.__new__(TrtllmAttention)
    attn._set_layer_quant_config(layer.quant_config)
    attn._fmha_manager = _native_manager()
    layer.attn = attn
    layer.has_quant_scale = attn.has_fp8_qdq
    assert layer._use_quantize_output()
    assert attn.get_quantize_output_dtype(use_nvfp4_output=False) == torch.float8_e4m3fn

    creator = _creator(config, {"0": layer})
    creator._tokens_per_block = 64
    specs = creator._build_layerwise_kv_cache_specs()
    assert specs is not None and specs[0].dtype == DataType.NVFP4

    layer._lora_enabled = True
    with pytest.raises(ValueError, match="BF16 output"):
        creator._build_layerwise_kv_cache_specs()
    layer._lora_enabled = False
    layer.num_heads = 64 * layer.num_key_value_heads
    with pytest.raises(ValueError, match="32 query heads"):
        creator._build_layerwise_kv_cache_specs()
    layer.num_heads = 32 * layer.num_key_value_heads
    attn._fmha_manager.fmha_libs.clear()
    with pytest.raises(ValueError, match="needs trtllm_gen"):
        creator._build_layerwise_kv_cache_specs()


def test_peer_failure_stops_recipe_setup(monkeypatch) -> None:
    config = ModelConfig(
        pretrained_config=LlamaConfig.from_dict({"num_hidden_layers": 1}),
        mapping=Mapping(world_size=2, tp_size=2),
        attn_backend="TRTLLM",
        layerwise_kv_cache_quant_algos={"model.layers.0.self_attn": "NVFP4"},
    )
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.model_loader.get_sm_version", lambda: 100)
    dist = Mock()
    dist.allreduce.return_value = 1
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor._util.Distributed.get", lambda mapping: dist
    )
    with pytest.raises(UnsupportedError, match="every rank"):
        _resolve_layerwise_kv_cache(config, _recipe_args())

    layer = _attention(0, QuantConfig(kv_cache_quant_algo="FP8"))
    layer.attn = SimpleNamespace(quant_mode=layer.quant_config.layer_quant_mode)
    config.layerwise_kv_cache_quant_algos["model.layers.0.self_attn"] = "FP8"
    creator = _creator(config, {"0": layer})
    with pytest.raises(RuntimeError, match="failed on another rank"):
        creator._build_layerwise_kv_cache_specs()
    assert [call.args[0] for call in dist.allreduce.call_args_list] == [0, 0]


@pytest.mark.parametrize(
    "config_cls, kv_heads, sizes",
    [
        (Qwen3Config, 2, [512, 288, 1024]),
        (LlamaConfig, 1, [256, 144, 512]),
        (Qwen3MoeConfig, 2, [512, 288, 1024]),
    ],
)
def test_layerwise_kv_data_and_scales(config_cls, kv_heads, sizes, monkeypatch):
    # The worker resolves the recurrent state dtype before constructing the model.
    shared = QuantConfig(quant_algo="NVFP4").model_copy(
        update={"mamba_ssm_cache_dtype": torch.bfloat16}
    )
    assert not shared.layer_quant_mode.has_fp4_kv_cache()
    layers = {f"model.layers.{i}.self_attn": _attention(i, shared, kv_heads) for i in (2, 0, 1)}
    recipe = {"model.layers.0.self_attn": "FP8", "model.layers.1.self_attn.attn": "NVFP4"}
    apply_layerwise_kv_cache_quant_config(recipe, iter(layers.items()))
    for layer in layers.values():
        assert layer.qkv_proj.quant_config == layer.quant_config
        assert layer.quant_config.quant_algo == shared.quant_algo
        assert layer.quant_config.mamba_ssm_cache_dtype == torch.bfloat16
        assert nvfp4_scaling_vector_size(layer.qkv_proj.quant_config) == 16
        layer.attn = TrtllmAttention.__new__(TrtllmAttention)
        layer.attn.quant_mode = layer.quant_config.layer_quant_mode
    assert shared.kv_cache_quant_algo is None
    config = ModelConfig(
        pretrained_config=config_cls(
            num_hidden_layers=3,
            hidden_size=512,
            num_attention_heads=4,
            num_key_value_heads=kv_heads,
            dtype=torch.bfloat16,
        ),
        attn_backend="TRTLLM",
        layerwise_kv_cache_quant_algos=recipe,
    )
    monkeypatch.setattr("tensorrt_llm._torch.pyexecutor.model_loader.get_sm_version", lambda: 100)
    assert _resolve_layerwise_kv_cache(config, _recipe_args(tokens_per_block=32)) is config
    creator = _creator(config, layers)
    with pytest.raises(ValueError, match="NVFP4 KV scales"):
        creator._build_layerwise_kv_cache_specs()
    projection = layers["model.layers.1.self_attn"].qkv_proj
    projection.kv_scales = projection.inv_kv_scales = torch.ones(3)
    creator._tokens_per_block = 64
    with pytest.raises(ValueError, match="BF16 output and 32 tokens"):
        creator._build_layerwise_kv_cache_specs()
    creator._tokens_per_block = 32
    attn = layers["model.layers.1.self_attn"].attn
    assert isinstance(attn, TrtllmAttention)
    attn._fmha_manager = _native_manager()
    specs = creator._build_layerwise_kv_cache_specs()
    assert specs is not None
    creator._layerwise_kv_specs = specs
    assert creator._layerwise_kv_cache_kwargs() == {"layer_specs": specs}
    assert [s.dtype for s in specs] == [DataType.FP8, DataType.NVFP4, DataType.BF16]
    assert [s.bytes_per_token() for s in specs] == sizes
    assert specs[1].buffer_roles == (
        Role.KEY,
        Role.VALUE,
        Role.KEY_BLOCK_SCALE,
        Role.VALUE_BLOCK_SCALE,
    )
    cost, _ = KVCacheManagerV2.get_cache_size_per_token(
        config, config.mapping, layer_specs=specs, tokens_per_block=32, max_seq_len=1024
    )
    assert cost == sum(sizes)

    manager = KVCacheManagerV2.__new__(KVCacheManagerV2)
    manager.layer_specs = specs
    manager.layer_offsets = {s.global_layer_id: i for i, s in enumerate(specs)}
    manager.dtype = DataType.BF16
    assert manager.has_per_layer_kv_dtype
    assert manager.get_layer_dtype(1) == DataType.NVFP4


def test_nemotron_recipe_uses_global_attention_ids():
    layer = _attention(2, QuantConfig())
    recipe = {"backbone.layers.2.mixer": "FP8"}
    apply_layerwise_kv_cache_quant_config(recipe, iter([("model.layers.2.mixer", layer)]))
    layer.attn = SimpleNamespace(quant_mode=layer.quant_config.layer_quant_mode)
    state = SimpleNamespace(attention_layer_mask=[False, False, True])
    config = SimpleNamespace(
        layerwise_kv_cache_quant_algos=recipe,
        mapping=Mapping(),
        get_recurrent_state_spec=lambda: state,
        extra_attrs={"attn_layers": {"mixer": ref(layer)}},
    )
    creator = KvCacheCreator.__new__(KvCacheCreator)
    creator._model_engine = SimpleNamespace(model=SimpleNamespace(model_config=config))
    creator._mapping = config.mapping
    creator._kv_cache_manager_cls = MambaHybridCacheManagerV2
    specs = creator._build_layerwise_kv_cache_specs()
    assert specs is not None
    assert [(s.global_layer_id, s.dtype) for s in specs] == [(2, DataType.FP8)]
    creator._layerwise_kv_specs = specs
    assert creator._layerwise_kv_cache_kwargs() == {"target_attention_layer_specs": specs}


@pytest.mark.parametrize("field,value", [("head_dim", 256), ("num_key_value_heads", 3)])
def test_recipe_checks_resolved_layer_geometry(field, value):
    layer = _attention(0, QuantConfig())
    setattr(layer, field, value)
    config = ModelConfig(
        pretrained_config=Qwen3Config.from_dict({"num_hidden_layers": 1, "head_dim": 128}),
        layerwise_kv_cache_quant_algos={"model.layers.0.self_attn": "FP8"},
    )
    creator = _creator(config, {"0": layer})
    with pytest.raises(ValueError, match="Layer 0 requires"):
        creator._build_layerwise_kv_cache_specs()


def test_layerwise_kv_rejects_unresolved_and_conflicting_layers():
    layer = _attention(0, QuantConfig())
    with pytest.raises(ValueError, match="unknown attention layers"):
        apply_layerwise_kv_cache_quant_config({"typo": "FP8"}, iter([("layer", layer)]))
    with pytest.raises(ValueError, match="Conflicting"):
        apply_layerwise_kv_cache_quant_config(
            {"layer": "FP8", "layer.attn": "NVFP4"}, iter([("layer", layer)])
        )
    del layer.qkv_proj
    with pytest.raises(ValueError, match="QKV projection"):
        apply_layerwise_kv_cache_quant_config({"layer": "FP8"}, iter([("layer", layer)]))
