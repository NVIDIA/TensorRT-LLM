# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modules.linear import Linear, WeightMode, WeightsLoadingConfig
from tensorrt_llm._torch.pyexecutor._util import CacheCost, _create_kv_cache_manager
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheManagerV2,
    _get_static_cache_size_layer_components,
)
from tensorrt_llm._torch.pyexecutor.model_loader import initialize_dummy_weights
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

pytestmark = pytest.mark.cpu_only


def _model_config(kv_quant: QuantAlgo | None = QuantAlgo.INT8) -> ModelConfig:
    """Build a dense two-layer configuration for CPU cache-sizing checks."""
    return ModelConfig(
        pretrained_config=LlamaConfig(
            hidden_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            num_hidden_layers=2,
            vocab_size=512,
        ),
        quant_config=QuantConfig(kv_cache_quant_algo=kv_quant),
    )


@pytest.mark.parametrize("sm", [100, 103, 107, 120, 121])
def test_int8_kv_rejects_blackwell_and_newer_devices(
    sm: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject an unsupported decode path before native attention is initialized."""
    from tensorrt_llm._torch.attention.backends import trtllm as backend

    monkeypatch.setattr(backend, "get_sm_version", lambda: sm)
    attention = backend.TrtllmAttention.__new__(backend.TrtllmAttention)
    attention.is_mla_enable = False
    attention.sparse_params = None
    with pytest.raises(ValueError, match=f"INT8 KV cache.*pre-Blackwell.*SM{sm}"):
        attention.update_quant_config(QuantConfig(kv_cache_quant_algo=QuantAlgo.INT8))


@pytest.mark.parametrize(("tp_size", "kv_heads_per_rank"), [(1, 2), (2, 1), (4, 1)])
@pytest.mark.parametrize("manager_type", [KVCacheManager, KVCacheManagerV2])
def test_int8_kv_estimation_uses_half_the_bf16_bytes(
    tp_size: int, kv_heads_per_rank: int, manager_type: type
) -> None:
    """Both managers must budget one byte per INT8 element before allocation."""
    mapping = Mapping(world_size=tp_size, tp_size=tp_size)
    expected_bytes = 2 * 2 * kv_heads_per_rank * 64
    options = {"tokens_per_block": 32} if manager_type is KVCacheManagerV2 else {}
    int8_bytes = CacheCost.from_raw(
        manager_type.get_cache_size_per_token(_model_config(), mapping, **options)
    ).slope
    bf16_bytes = CacheCost.from_raw(
        manager_type.get_cache_size_per_token(_model_config(None), mapping, **options)
    ).slope
    fp8_bytes = CacheCost.from_raw(
        manager_type.get_cache_size_per_token(_model_config(QuantAlgo.FP8), mapping, **options)
    ).slope
    assert int8_bytes == expected_bytes
    assert fp8_bytes == expected_bytes
    assert bf16_bytes == 2 * int8_bytes


@pytest.mark.parametrize(("draft_pool_fixes", "layer_bytes"), [(False, 128), (True, 256)])
def test_external_draft_estimate_preserves_head_rounding_opt_in(
    draft_pool_fixes: bool, layer_bytes: int
) -> None:
    """V2 external BF16 draft pools keep their existing sizing policy at TP > KV heads."""
    sizes, _ = _get_static_cache_size_layer_components(
        _model_config(None),
        Mapping(world_size=4, tp_size=4),
        is_external_draft=True,
        draft_pool_fixes=draft_pool_fixes,
    )
    assert sizes == [layer_bytes, layer_bytes]


@pytest.mark.parametrize("manager_type", [KVCacheManager, KVCacheManagerV2])
def test_int8_kv_pool_accounting(manager_type: type) -> None:
    # Sizing is CPU-only; constructor allocation is covered by GPU integration tests.
    """Runtime pool accounting must match static INT8/BF16 element sizes."""
    manager = manager_type.__new__(manager_type)
    manager.dtype = DataType.INT8
    manager.kv_factor = 2
    manager.kv_cache_type = CacheType.SELF
    manager.num_local_layers = 2
    manager.num_kv_heads_per_layer = [2, 2]
    manager.total_num_kv_heads_per_layer = [2, 2]
    manager.head_dim = 64
    manager.head_dim_per_layer = [64, 64]
    if manager_type is KVCacheManagerV2:
        manager.layer_specs = None
        manager.pp_layers = [0, 1]
        manager.mixed_precision_low_dtype = None
    assert manager.get_cache_bytes_per_token() == 512
    manager.dtype = DataType.BF16
    assert manager.get_cache_bytes_per_token() == 1024


class _CaptureCacheManager:
    def __init__(self, *args, **kwargs) -> None:
        self.dtype = kwargs["dtype"]


def _create_test_manager(
    config: ModelConfig,
    *,
    reuse: bool = False,
    speculative: bool = False,
    chunked_prefill: bool = False,
    is_disagg: bool = False,
    kv_connector: bool = False,
) -> _CaptureCacheManager:
    """Exercise the real cache factory without allocating GPU cache pages."""
    engine = SimpleNamespace(
        model=SimpleNamespace(model_config=config),
        dtype=torch.bfloat16,
        is_draft_model=False,
        attn_runtime_features=SimpleNamespace(chunked_prefill=chunked_prefill),
    )
    return _create_kv_cache_manager(
        model_engine=engine,
        dtype=torch.bfloat16,
        kv_cache_manager_cls=_CaptureCacheManager,
        mapping=Mapping(),
        kv_cache_config=KvCacheConfig(enable_block_reuse=reuse),
        tokens_per_block=32,
        max_seq_len=128,
        max_batch_size=2,
        spec_config=SimpleNamespace() if speculative else None,
        sparse_attention_config=None,
        max_num_tokens=128,
        max_beam_width=1,
        kv_connector_manager=SimpleNamespace() if kv_connector else None,
        is_disagg=is_disagg,
    )


def test_int8_kv_local_manager_uses_int8_storage() -> None:
    """A local dense model can allocate an INT8 pool without a connector."""
    assert _create_test_manager(_model_config()).dtype == DataType.INT8


@pytest.mark.parametrize("kv_quant", [QuantAlgo.INT8, QuantAlgo.NVFP4])
def test_fused_qkv_scale_only_refit(kv_quant: QuantAlgo, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refit only the K/V pair through the same unquantized linear method on CPU."""
    projection = Linear(
        4,
        12,
        bias=False,
        dtype=torch.float16,
        reduce_output=False,
        quant_config=QuantConfig(kv_cache_quant_algo=kv_quant),
        weights_loading_config=WeightsLoadingConfig(weight_mode=WeightMode.FUSED_QKV_LINEAR),
        fused_weight_shard_indices_mapping={"q": (0, 4), "k": (4, 4), "v": (8, 4)},
    )
    weights = [{}, {"k_scale": torch.tensor(0.125)}, {"v_scale": torch.tensor(0.25)}]
    monkeypatch.setenv("TRTLLM_LOAD_KV_SCALES", "1")
    projection.load_weights(weights, allow_partial_loading=True)
    monkeypatch.setenv("TRTLLM_LOAD_KV_SCALES", "0")
    if kv_quant == QuantAlgo.INT8:
        assert projection.kv_cache_scaling_factor.item() == 0.25
        assert projection.inv_kv_cache_scaling_factor.item() == 4
        with pytest.raises(ValueError, match="TRTLLM_LOAD_KV_SCALES=1"):
            projection.load_weights(weights, allow_partial_loading=True)
    else:
        weights[1]["k_scale"] = torch.tensor(0.5)
        projection.load_weights(weights, allow_partial_loading=True)
        torch.testing.assert_close(projection.kv_scales, torch.tensor([1.0, 0.125, 0.25]))
        torch.testing.assert_close(projection.inv_kv_scales, torch.tensor([1.0, 8.0, 4.0]))


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"reuse": True}, "enable_block_reuse=False"),
        ({"speculative": True}, "speculative decoding"),
        ({"chunked_prefill": True}, "enable_chunked_prefill=False"),
        ({"is_disagg": True}, "disaggregated serving"),
        ({"kv_connector": True}, "KV connectors"),
    ],
)
def test_int8_kv_rejects_paged_context_features(options: dict, error: str) -> None:
    """Unsupported cache population paths must fail before pool allocation."""
    with pytest.raises(ValueError, match=error):
        _create_test_manager(_model_config(), **options)


@pytest.mark.parametrize("model_kind", ["hybrid", "encoder_decoder"])
def test_int8_kv_rejects_unsupported_model_families(model_kind: str) -> None:
    """Hybrid and encoder-decoder models must not enter the dense INT8 path."""
    config = _model_config()
    if model_kind == "hybrid":
        from tensorrt_llm._torch.recurrent_state_spec import (
            LayerKind,
            LayerStateSpec,
            RecurrentStateSpec,
        )

        class HybridTarget:
            @staticmethod
            def get_recurrent_state_spec(cfg, *, quant_config=None):
                return RecurrentStateSpec(
                    layers=(
                        LayerStateSpec(kind=LayerKind.RECURRENT),
                        LayerStateSpec(kind=LayerKind.ATTENTION),
                    )
                )

        config.modeling_v2_target = HybridTarget
    else:
        config.is_encoder_decoder = True
    with pytest.raises(ValueError, match="dense decoder-only"):
        _create_test_manager(config)


def test_dummy_weights_preserve_int8_kv_calibration() -> None:
    """Dummy-weight initialization must not randomize cache calibration parameters."""
    projection = torch.nn.Module()
    projection.register_parameter(
        "kv_cache_scaling_factor", torch.nn.Parameter(torch.ones(1), requires_grad=False)
    )
    projection.register_parameter(
        "inv_kv_cache_scaling_factor", torch.nn.Parameter(torch.ones(1), requires_grad=False)
    )
    projection.register_parameter("weight", torch.nn.Parameter(torch.zeros(8)))
    model = torch.nn.Module()
    model.add_module("qkv_proj", projection)
    initialize_dummy_weights(model)
    torch.testing.assert_close(projection.kv_cache_scaling_factor, torch.ones(1))
    torch.testing.assert_close(projection.inv_kv_cache_scaling_factor, torch.ones(1))
    assert torch.count_nonzero(projection.weight) > 0
