# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import build_page_table_from_manager
from tensorrt_llm._torch.disaggregation.resource.page import MapperKind
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modules.nemotron_shortcut.cache_manager import (
    NemotronShortcutCacheManager,
    auto_fp16_gdp_state_enabled,
    index_key_bytes_per_token,
    nvfp4_index_key_enabled,
    nvfp4_index_key_supported,
)
from tensorrt_llm._torch.modules.nemotron_shortcut.gdp_replay_region import GdpReplayRegion
from tensorrt_llm._torch.modules.nemotron_shortcut.gdp_replay_state import (
    GdpReplaySpec,
    GdpReplayState,
)
from tensorrt_llm._torch.pyexecutor._util import (
    CacheCost,
    KvCacheCreator,
    _create_kv_cache_manager,
    get_kv_cache_manager_cls,
)
from tensorrt_llm._torch.pyexecutor.config_utils import extract_mamba_kv_cache_params
from tensorrt_llm._torch.pyexecutor.disagg_gen_prefetch import disagg_gen_prefetch_leases
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    Role,
    _compute_index_mapper_capacity,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    resolve_mamba_layer_masks,
    resolve_mamba_state_layout,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig, KvCacheConfig, MTPDecodingConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization import QuantAlgo


def _config(layer_types=None):
    return NemotronShortcutTextConfig(
        layer_types=layer_types
        or ["linear_attention", "mlp", "shortcut_moe_attn", "shortcut_moe_gdp"],
        architectures=[NemotronShortcutTextConfig.causal_lm_architecture],
        dtype=torch.bfloat16,
        head_dim=64,
        index_topk=32,
        index_head_dim=32,
        gdp_num_heads=8,
        gdp_num_groups=8,
        gdp_num_householder=5,
        gdp_head_dim=16,
        gdp_key_head_dim=32,
        gdp_conv_kernel=3,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "tp, attention_dp, local_heads, kv_algo, kv_bytes",
    [(4, False, 2, None, 256), (2, True, 8, None, 256), (4, False, 2, QuantAlgo.NVFP4, 72)],
)
def test_sparse_kv_replication_and_gdp_sharding(tp, attention_dp, local_heads, kv_algo, kv_bytes):
    mapping = Mapping(world_size=tp, tp_size=tp, enable_attention_dp=attention_dp)
    model = ModelConfig(
        pretrained_config=_config(),
        mapping=mapping,
        quant_config=QuantConfig(kv_cache_quant_algo=kv_algo),
    )
    params = extract_mamba_kv_cache_params(model.pretrained_config)
    assert model.get_num_attention_layers() == 1
    assert model.get_num_mamba_layers() == 2
    # Five (V, K) updates and a final query keep two BF16 convolution taps.
    conv_bytes = local_heads * (5 * (16 + 32) + 32) * 2 * torch.bfloat16.itemsize
    temporal_bytes = local_heads * 16 * 32 * torch.float32.itemsize
    assert params.get_states_bytes_per_layer(mapping) == conv_bytes + temporal_bytes
    assert NemotronShortcutCacheManager._estimate_attention_cache_cost(model, mapping) == (
        kv_bytes + index_key_bytes_per_token(32),
        0,
        0,
    )


@pytest.mark.cpu_only
def test_nvfp4_index_key_and_auto_fp16_env_controls(monkeypatch: pytest.MonkeyPatch):
    from tensorrt_llm._torch.modules.nemotron_shortcut import cache_manager as cm_mod

    monkeypatch.delenv("TLLM_SHORTCUT_NVFP4_INDEX_KEY", raising=False)
    monkeypatch.delenv("TLLM_SHORTCUT_GDP_STATE_FP16", raising=False)
    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)

    monkeypatch.setattr(cm_mod, "_is_sm100_or_sm103", lambda: True)
    assert nvfp4_index_key_enabled() is True
    assert nvfp4_index_key_supported(128, 32, is_disagg=False) is True
    assert nvfp4_index_key_supported(128, 32, is_disagg=True) is False
    assert nvfp4_index_key_supported(128, 16, is_disagg=False) is False
    assert nvfp4_index_key_supported(32, 32, is_disagg=False) is False
    assert index_key_bytes_per_token(128, tokens_per_block=32, is_disagg=False) == 72
    assert index_key_bytes_per_token(128, tokens_per_block=32, is_disagg=True) == 256
    assert index_key_bytes_per_token(128, tokens_per_block=16, is_disagg=False) == 256
    assert index_key_bytes_per_token(32, tokens_per_block=32, is_disagg=False) == 64
    assert auto_fp16_gdp_state_enabled() is True

    monkeypatch.setenv("TLLM_SHORTCUT_NVFP4_INDEX_KEY", "0")
    monkeypatch.setenv("TLLM_SHORTCUT_GDP_STATE_FP16", "0")
    assert nvfp4_index_key_enabled() is False
    assert index_key_bytes_per_token(128, tokens_per_block=32) == 256
    assert auto_fp16_gdp_state_enabled() is False

    monkeypatch.setenv("TLLM_SHORTCUT_NVFP4_INDEX_KEY", "1")
    monkeypatch.setenv("TLLM_SHORTCUT_GDP_STATE_FP16", "1")
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    assert nvfp4_index_key_enabled() is False
    assert index_key_bytes_per_token(128, tokens_per_block=32) == 256
    assert auto_fp16_gdp_state_enabled() is False

    # Unsupported architectures (SM90, SM107, CPU) keep both flags off even when env vars are "1".
    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    monkeypatch.setattr(cm_mod, "_is_sm100_or_sm103", lambda: False)
    assert nvfp4_index_key_enabled() is False
    assert index_key_bytes_per_token(128, tokens_per_block=32) == 256
    assert auto_fp16_gdp_state_enabled() is False

    # Disaggregated servers keep auto GDP state in FP32 so context and generation layouts agree.
    monkeypatch.setattr(cm_mod, "_is_sm100_or_sm103", lambda: True)
    auto_cache = KvCacheConfig(mamba_ssm_cache_dtype="auto")
    fp32_cache = KvCacheConfig(mamba_ssm_cache_dtype="float32")
    probe = object()
    assert (
        cm_mod._should_auto_promote_fp16_gdp_state(
            probe, torch.float32, auto_cache, is_disagg=False
        )
        is True
    )
    assert (
        cm_mod._should_auto_promote_fp16_gdp_state(probe, torch.float32, auto_cache, is_disagg=True)
        is False
    )
    assert (
        cm_mod._should_auto_promote_fp16_gdp_state(
            probe, torch.float32, fp32_cache, is_disagg=False
        )
        is False
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "kv_algo, dtype, kv_bytes, index_bytes",
    [
        (None, DataType.BF16, 2 * 64 * 2, 32 * 2),
        (QuantAlgo.NVFP4, DataType.NVFP4, 72, 32 * 2),
        # E4M3 K and V; the index page packs an E4M3 key with four FP32 scale words.
        (QuantAlgo.FP8, DataType.FP8, 2 * 64, 32 + 16),
    ],
)
def test_index_page_registers_the_estimated_bytes(
    monkeypatch: pytest.MonkeyPatch, kv_algo, dtype, kv_bytes, index_bytes
) -> None:
    """The estimate, the registered INDEX_KEY page and the per-token bytes agree per KV dtype."""
    monkeypatch.setattr(MambaHybridCacheManagerV2, "__init__", lambda self, **kwargs: None)
    model = ModelConfig(
        pretrained_config=_config(["linear_attention", "shortcut_moe_attn"]),
        mapping=Mapping(),
        quant_config=QuantConfig(kv_cache_quant_algo=kv_algo),
    )
    assert index_key_bytes_per_token(32, kv_dtype=dtype) == index_bytes
    assert index_key_bytes_per_token(0, kv_dtype=dtype) == 0
    assert NemotronShortcutCacheManager._estimate_attention_cache_cost(model, model.mapping) == (
        kv_bytes + index_bytes,
        0,
        0,
    )
    spec = model.get_recurrent_state_spec()
    mamba_mask, attention_mask = resolve_mamba_layer_masks(spec)
    manager = NemotronShortcutCacheManager(
        model_config=model,
        dtype=dtype,
        state_layout=resolve_mamba_state_layout(
            spec,
            model.mapping,
            mamba_layer_mask=mamba_mask,
            full_attention_layer_mask=attention_mask,
            max_batch_size=1,
        ),
        mapping=model.mapping,
        kv_cache_config=KvCacheConfig(),
        tokens_per_block=16,
    )
    manager.num_local_layers = 2
    manager.is_local_recurrent_layer = lambda local: local == 0
    buffers = manager._extra_buffers_per_layer(tokens_per_block=16)
    assert sorted(buffers) == [1]
    assert [(str(b.role), b.size) for b in buffers[1]] == [(str(Role.INDEX_KEY), 16 * index_bytes)]
    assert manager.get_layer_bytes_per_token(1, Role.INDEX_KEY) == index_bytes
    assert manager.get_layer_bytes_per_token(0, Role.INDEX_KEY) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA-backed cache pages")
def test_repeated_mtp_layer_owns_one_index_page_per_block():
    config = _config(["linear_attention", "shortcut_moe_attn", "shortcut_moe_attn"])
    mapping = Mapping()
    model = ModelConfig(pretrained_config=config, mapping=mapping)
    spec = MTPDecodingConfig(max_draft_len=2)
    spec.num_nextn_predict_layers = 1
    estimate = NemotronShortcutCacheManager._estimate_attention_cache_cost
    idx_bpt = index_key_bytes_per_token(config.index_head_dim)
    layer_bytes = 2 * config.head_dim * torch.bfloat16.itemsize + idx_bpt
    assert (
        estimate(model, mapping, spec_config=spec, use_separate_draft_kv_cache=True)[0]
        == 2 * layer_bytes
    )
    assert estimate(model, mapping, spec_config=spec, is_draft=True)[0] == layer_bytes
    cache = KvCacheConfig(max_tokens=128, enable_block_reuse=False, use_kv_cache_manager_v2=True)
    manager = _create_kv_cache_manager(
        model_engine=None,
        kv_cache_manager_cls=NemotronShortcutCacheManager,
        mapping=mapping,
        kv_cache_config=cache,
        tokens_per_block=32,
        max_seq_len=64,
        max_batch_size=1,
        spec_config=spec,
        sparse_attention_config=None,
        max_num_tokens=64,
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=model,
        dtype=torch.bfloat16,
        is_draft=True,
        num_layers=1,
    )
    try:
        layer = config.num_hidden_layers
        assert manager.pp_layers == [layer]
        assert manager.mamba_pp_layers == []
        index = manager.get_index_k_buffer(layer, num_heads=1, head_dim=config.index_head_dim)
        if manager.nvfp4_index_key:
            assert index.dtype == torch.uint8
            assert index.shape[1:] == (32, 1, idx_bpt)
        else:
            assert index.dtype == torch.bfloat16
            assert index.shape[1:] == (32, 1, config.index_head_dim)
        assert manager.get_cache_bytes_per_token() == layer_bytes
    finally:
        manager.shutdown()


def _disagg_manager(model, cache, manager_cls, spec):
    return _create_kv_cache_manager(
        model_engine=None,
        kv_cache_manager_cls=manager_cls,
        mapping=model.mapping,
        kv_cache_config=cache,
        tokens_per_block=32,
        max_seq_len=64,
        max_batch_size=1,
        spec_config=spec,
        sparse_attention_config=None,
        max_num_tokens=64,
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=model,
        dtype=torch.bfloat16,
        is_disagg=True,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA-backed cache pages")
def test_nvfp4_data_and_scale_views_share_slot_indices_with_bf16_index(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("TLLM_SHORTCUT_NVFP4_INDEX_KEY", "0")
    config = _config(["linear_attention", "shortcut_moe_attn", "shortcut_moe_attn"])
    model = ModelConfig(
        pretrained_config=config,
        mapping=Mapping(),
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.NVFP4),
    )
    cache = KvCacheConfig(max_tokens=128, enable_block_reuse=False, use_kv_cache_manager_v2=True)
    manager = _disagg_manager(model, cache, NemotronShortcutCacheManager, None)
    try:
        planes = []
        for layer in (1, 2):
            data, scales = manager.get_nvfp4_kv_buffers(layer)
            index = manager.get_index_k_buffer(layer, head_dim=config.index_head_dim)
            assert data.shape[1:] == (2, 1, 32, 32)
            assert scales.shape == (*data.shape[:-1], 4)
            assert data.dtype == scales.dtype == torch.uint8
            assert index.shape == (data.shape[0], 32, 1, 32)
            assert index.dtype == torch.bfloat16
            planes.extend((data[:, 0], data[:, 1], scales[:, 0], scales[:, 1], index))

        # Two adjacent lifecycle slots must address distinct data, scales and index keys
        # even when both layers' pages are coalesced into the same physical pools.
        for plane_id, plane in enumerate(planes):
            for slot in range(2):
                plane[slot].fill_(2 * plane_id + slot)
        for plane_id, plane in enumerate(planes):
            for slot in range(2):
                assert (plane[slot] == 2 * plane_id + slot).all()

        # Each attention layer stores two packed 64-element rows, two sets of four
        # FP8 block scales, and a 32-element BF16 index key.
        expected_bytes = 2 * (2 * 32 + 2 * 4 + 32 * 2)
        assert manager.get_cache_bytes_per_token() == expected_bytes
        assert manager._estimate_attention_cache_cost(model, model.mapping) == (
            expected_bytes,
            0,
            0,
        )
        roles = {
            role
            for group in build_page_table_from_manager(manager).layer_groups
            for view in group.pool_views
            for role in view.pool_role
        }
        assert {"key", "value", "key_block_scale", "value_block_scale", "index_key"} <= roles
    finally:
        manager.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA-backed cache pages")
def test_fp8_kv_and_packed_index_views_share_slot_indices() -> None:
    config = _config(["linear_attention", "shortcut_moe_attn", "shortcut_moe_attn"])
    model = ModelConfig(
        pretrained_config=config,
        mapping=Mapping(),
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
    )
    cache = KvCacheConfig(max_tokens=128, enable_block_reuse=False, use_kv_cache_manager_v2=True)
    manager = _disagg_manager(model, cache, NemotronShortcutCacheManager, None)
    try:
        planes = []
        for layer in (1, 2):
            k_view, v_view = manager.get_fp8_kv_buffers(layer)
            page = manager.get_fp8_index_page(layer)
            assert k_view.shape[1:] == (1, 32, config.head_dim)
            assert v_view.shape == k_view.shape
            assert k_view.dtype == v_view.dtype == torch.float8_e4m3fn
            assert page.shape == (k_view.shape[0], 32, 1, config.index_head_dim + 16)
            assert page.dtype == torch.uint8
            planes.extend((k_view.view(torch.uint8), v_view.view(torch.uint8), page))
        with pytest.raises(ValueError, match="require a BF16 KV cache"):
            manager.get_bf16_kv_buffers(1)

        # Two adjacent lifecycle slots must address distinct K, V and packed index pages
        # even when both layers' pages are coalesced into the same physical pools.
        for plane_id, plane in enumerate(planes):
            for slot in range(2):
                plane[slot].fill_(2 * plane_id + slot)
        for plane_id, plane in enumerate(planes):
            for slot in range(2):
                assert (plane[slot] == 2 * plane_id + slot).all()

        # Each attention layer stores two E4M3 64-element rows and a 32-byte E4M3 index key
        # with four FP32 scale words.
        expected_bytes = 2 * (2 * 64 + 32 + 16)
        assert manager.get_cache_bytes_per_token() == expected_bytes
        assert manager._estimate_attention_cache_cost(model, model.mapping) == (
            expected_bytes,
            0,
            0,
        )
        roles = {
            role
            for group in build_page_table_from_manager(manager).layer_groups
            for view in group.pool_views
            for role in view.pool_role
        }
        assert {"key", "value", "index_key"} <= roles
        assert "key_block_scale" not in roles
    finally:
        manager.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA-backed cache pages")
@pytest.mark.parametrize("mtp", [False, True], ids=["plain", "mtp"])
def test_gdp_and_index_page_views(mtp):
    config = _config()
    model = ModelConfig(pretrained_config=config, mapping=Mapping())
    cache = KvCacheConfig(max_tokens=128, enable_block_reuse=False, use_kv_cache_manager_v2=True)
    manager_cls = get_kv_cache_manager_cls(
        model,
        cache,
        is_disagg=True,
        cache_transceiver_config=CacheTransceiverConfig(
            backend="NIXL", transceiver_runtime="PYTHON"
        ),
    )
    assert manager_cls is NemotronShortcutCacheManager
    spec = MTPDecodingConfig(max_draft_len=2) if mtp else None
    manager = _disagg_manager(model, cache, manager_cls, spec)
    try:
        assert manager.pp_layers == [0, 2, 3]
        assert manager.conv_section_dims == [128] * 5 + [256] * 6
        state = manager.mamba_layer_cache(3)
        assert state.conv.shape[1:] == (2176, 2)
        assert state.conv.dtype == torch.bfloat16
        assert state.temporal.shape[1:] == (8, 16, 32)
        assert state.temporal.dtype == torch.float32
        assert (getattr(state, "intermediate_ssm", None) is not None) == mtp
        index = manager.get_index_k_buffer(2, num_heads=1, head_dim=config.index_head_dim)
        idx_bpt = index_key_bytes_per_token(
            config.index_head_dim, tokens_per_block=32, is_disagg=True
        )
        assert manager.nvfp4_index_key is False
        assert index.shape[1:] == (32, 1, 32)
        assert index.dtype == torch.bfloat16
        assert manager.get_index_k_buffer(3, head_dim=config.index_head_dim) is None
        assert manager.get_cache_bytes_per_token() == 2 * 64 * torch.bfloat16.itemsize + idx_bpt

        page_table = build_page_table_from_manager(manager)
        views = {
            role: view
            for group in page_table.layer_groups
            for view in group.pool_views
            for role in view.pool_role
        }
        assert views["key"].mapper_kind == views["value"].mapper_kind == MapperKind.INDEXED
        assert views["index_key"].mapper_kind == MapperKind.REPLICATED
        assert views["index_key"].bytes_per_layer == 32 * idx_bpt
        assert views["conv_state"].section_bytes == [512] * 5 + [1024] * 6
        assert views["ssm_state"].bytes_per_head == 16 * 32 * state.temporal.element_size()
    finally:
        manager.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA-backed cache pages")
def test_bf16_hnd_views_share_slot_indices_with_bf16_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TLLM_SHORTCUT_NVFP4_INDEX_KEY", "0")
    config = _config(["linear_attention", "shortcut_moe_attn", "shortcut_moe_attn"])
    model = ModelConfig(pretrained_config=config, mapping=Mapping())
    cache = KvCacheConfig(max_tokens=128, enable_block_reuse=False, use_kv_cache_manager_v2=True)
    manager = _disagg_manager(model, cache, NemotronShortcutCacheManager, None)
    try:
        planes = []
        for layer in (1, 2):
            k_view, v_view = manager.get_bf16_kv_buffers(layer)
            index = manager.get_index_k_buffer(layer, head_dim=config.index_head_dim)
            assert k_view.shape[1:] == (1, 32, config.head_dim)
            assert v_view.shape == k_view.shape
            assert k_view.dtype == v_view.dtype == torch.bfloat16
            assert index.shape == (k_view.shape[0], 32, 1, config.index_head_dim)
            planes.extend((k_view, v_view, index))

        for plane_id, plane in enumerate(planes):
            for slot in range(2):
                plane[slot].fill_(float(2 * plane_id + slot + 1))
        for plane_id, plane in enumerate(planes):
            for slot in range(2):
                assert (plane[slot] == float(2 * plane_id + slot + 1)).all()
    finally:
        manager.shutdown()


@pytest.mark.cpu_only
def test_disagg_rejects_cpp_transport():
    model = ModelConfig(pretrained_config=_config(), mapping=Mapping())
    cache = KvCacheConfig(use_kv_cache_manager_v2=True)
    transceiver = CacheTransceiverConfig(backend="NIXL", transceiver_runtime="CPP")
    with pytest.raises(ValueError, match="transceiver_runtime='PYTHON'"):
        get_kv_cache_manager_cls(model, cache, is_disagg=True, cache_transceiver_config=transceiver)


@pytest.mark.cpu_only
def test_direct_selection_rejects_block_reuse_with_pool_rebalance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct selection enforces shared V2 constraints without relying on model routing."""
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    model = ModelConfig(pretrained_config=_config(), mapping=Mapping())
    cache = KvCacheConfig(
        use_kv_cache_manager_v2=True,
        enable_block_reuse=True,
        enable_kv_pool_rebalance=True,
    )
    with pytest.raises(ValueError, match="V2 Mamba block reuse.*enable_kv_pool_rebalance"):
        get_kv_cache_manager_cls(model, cache)

    cache.enable_kv_pool_rebalance = False
    assert get_kv_cache_manager_cls(model, cache) is NemotronShortcutCacheManager


def _replay_config(index_head_dim=128):
    return NemotronShortcutTextConfig(
        layer_types=["linear_attention", "shortcut_moe_attn"],
        architectures=[NemotronShortcutTextConfig.causal_lm_architecture],
        dtype=torch.bfloat16,
        head_dim=64,
        index_topk=32,
        index_head_dim=index_head_dim,
        gdp_num_heads=8,
        gdp_num_groups=8,
        gdp_num_householder=3,
        gdp_head_dim=64,
        gdp_key_head_dim=128,
        gdp_conv_kernel=4,
    )


class _StubGdpNc:
    @staticmethod
    def hist_slots(tokens: int) -> int:
        return 8 + tokens

    @staticmethod
    def conv_state_rows(tokens: int) -> int:
        return 4 if tokens <= 2 else (8 if tokens <= 6 else 12)

    @staticmethod
    def ring_start_modulus(ring: int, conv_rows: int) -> int:
        return ring * conv_rows


class _StubGeom:
    WIDTH = 4
    DV = 64
    DK = 128
    NU = 3
    C_HEAD = 3 * (64 + 128) + 128


def _stub_replay_env(monkeypatch: pytest.MonkeyPatch):
    from tensorrt_llm._torch.modules.nemotron_shortcut import cache_manager as cm_mod
    from tensorrt_llm._torch.modules.nemotron_shortcut import gdp_replay_state as replay_mod

    monkeypatch.delenv("TLLM_SHORTCUT_NVFP4_INDEX_KEY", raising=False)
    monkeypatch.delenv("TLLM_SHORTCUT_GDP_STATE_FP16", raising=False)
    monkeypatch.delenv("TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY", raising=False)
    monkeypatch.delenv("TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY_CHECKPOINT", raising=False)
    monkeypatch.delenv("FORCE_DETERMINISTIC", raising=False)
    monkeypatch.setattr(cm_mod, "_is_sm100_or_sm103", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=0: (10, 3))
    monkeypatch.setattr(replay_mod, "get_gdp_replay_kernels", lambda: (_StubGdpNc, _StubGeom))
    return cm_mod, replay_mod


@pytest.mark.cpu_only
def test_constructor_fp16_promotion_refusal_exemptions_and_index_key_gating(
    monkeypatch: pytest.MonkeyPatch,
):
    from types import SimpleNamespace

    cm_mod, replay_mod = _stub_replay_env(monkeypatch)
    captured = {}

    def fake_super_init(self, *args, **kwargs):
        captured["state_layout"] = kwargs.get("state_layout")
        captured["mamba_params"] = kwargs.get("mamba_params")

    monkeypatch.setattr(MambaHybridCacheManagerV2, "__init__", fake_super_init)

    mapping = Mapping(world_size=4, tp_size=4)
    model = ModelConfig(pretrained_config=_replay_config(index_head_dim=128), mapping=mapping)
    spec = MTPDecodingConfig(max_draft_len=2)
    mamba_params = extract_mamba_kv_cache_params(model.pretrained_config, spec_config=spec)

    # 1. Auto-promotion to FP16 when replay is eligible + NVFP4 index key enabled for (128, 32).
    auto_cache = KvCacheConfig(mamba_ssm_cache_dtype="auto", enable_block_reuse=False)
    mgr = NemotronShortcutCacheManager(
        dtype=DataType.BF16,
        model_config=model,
        mamba_params=mamba_params,
        mapping=mapping,
        kv_cache_config=auto_cache,
        tokens_per_block=32,
        spec_config=spec,
    )
    assert mgr.nvfp4_index_key is True
    assert mgr._index_key_bpt == 72
    assert mgr._gdp_replay_spec is not None
    assert mgr._gdp_replay_spec.checkpoint_dtype == torch.float16
    assert mgr._gdp_replay_spec.warm_single_token is False
    assert captured["mamba_params"].mamba_ssm_cache_dtype == torch.float16
    mgr.local_num_mamba_layers = 1
    assert mgr.commits_every_generation_step is True

    # 1b. Acceptance-rate cutoffs (including threshold=0.0) enable T=1 warmup and dummy-slot reserve.
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
        _get_num_cuda_graph_padding_dummy_slots,
    )

    for threshold in (0.0, 0.5):
        cutoff_spec = MTPDecodingConfig(
            max_draft_len=2, acceptance_rate_window_size=4, acceptance_rate_threshold=threshold
        )
        cutoff_mp = extract_mamba_kv_cache_params(model.pretrained_config, spec_config=cutoff_spec)
        mgr_cutoff = NemotronShortcutCacheManager(
            dtype=DataType.BF16,
            model_config=model,
            mamba_params=cutoff_mp,
            mapping=mapping,
            kv_cache_config=auto_cache,
            tokens_per_block=32,
            spec_config=cutoff_spec,
        )
        assert mgr_cutoff._gdp_replay_spec is not None
        assert mgr_cutoff._gdp_replay_spec.warm_single_token is True
        mgr_cutoff.local_num_mamba_layers = 1
        assert mgr_cutoff.commits_every_generation_step is True
        assert _get_num_cuda_graph_padding_dummy_slots(cutoff_spec, max_batch_size=8) == 2

    mgr_no_spec = NemotronShortcutCacheManager(
        dtype=DataType.BF16,
        model_config=model,
        mamba_params=extract_mamba_kv_cache_params(model.pretrained_config, spec_config=None),
        mapping=mapping,
        kv_cache_config=auto_cache,
        tokens_per_block=32,
        spec_config=None,
    )
    mgr_no_spec.local_num_mamba_layers = 1
    assert mgr_no_spec.commits_every_generation_step is False

    # 2. Disaggregated server and unsupported (dim, tokens_per_block) layouts keep BF16 index keys.
    for index_dim, tpb, is_disagg, expected_nvfp4, expected_bpt in [
        (128, 32, True, False, 256),
        (128, 16, False, False, 256),
        (32, 32, False, False, 64),
    ]:
        cfg = _replay_config(index_head_dim=index_dim)
        m = ModelConfig(pretrained_config=cfg, mapping=mapping)
        mp = extract_mamba_kv_cache_params(cfg, spec_config=spec)
        mgr_layout = NemotronShortcutCacheManager(
            dtype=DataType.BF16,
            model_config=m,
            mamba_params=mp,
            mapping=mapping,
            kv_cache_config=auto_cache,
            tokens_per_block=tpb,
            spec_config=spec,
            is_disagg=is_disagg,
        )
        assert mgr_layout.nvfp4_index_key is expected_nvfp4
        assert mgr_layout._index_key_bpt == expected_bpt

    # 3. Explicit FP32 resolves replay spec only once (no duplicate probe).
    orig_resolve = replay_mod.resolve_gdp_replay_spec
    calls = []

    def counting_resolve(*args, **kwargs):
        calls.append(kwargs["ssm_dtype"])
        return orig_resolve(*args, **kwargs)

    monkeypatch.setattr(cm_mod, "resolve_gdp_replay_spec", counting_resolve)
    fp32_cache = KvCacheConfig(mamba_ssm_cache_dtype="float32", enable_block_reuse=False)
    NemotronShortcutCacheManager(
        dtype=DataType.BF16,
        model_config=model,
        mamba_params=mamba_params,
        mapping=mapping,
        kv_cache_config=fp32_cache,
        tokens_per_block=32,
        spec_config=spec,
    )
    assert calls == [torch.float32]

    # 4. Explicit FP16 without replay raises ValueError, except for draft or disagg context servers.
    fp16_layout = SimpleNamespace(
        conv_state_dtype=torch.bfloat16,
        ssm_state_dtype=torch.float16,
        conv_state_shape=(_StubGeom.C_HEAD * 2, 3),
        ssm_state_shape=(2, 64, 128),
    )
    fp16_cache = KvCacheConfig(mamba_ssm_cache_dtype="float16", enable_block_reuse=False)
    with pytest.raises(ValueError, match="FP16 GDP state"):
        NemotronShortcutCacheManager(
            dtype=DataType.BF16,
            model_config=model,
            state_layout=fp16_layout,
            mapping=mapping,
            kv_cache_config=fp16_cache,
            tokens_per_block=32,
            spec_config=None,
        )

    NemotronShortcutCacheManager(
        dtype=DataType.BF16,
        model_config=model,
        state_layout=fp16_layout,
        mapping=mapping,
        kv_cache_config=fp16_cache,
        tokens_per_block=32,
        spec_config=None,
        is_draft=True,
    )
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    NemotronShortcutCacheManager(
        dtype=DataType.BF16,
        model_config=model,
        state_layout=fp16_layout,
        mapping=mapping,
        kv_cache_config=fp16_cache,
        tokens_per_block=32,
        spec_config=spec,
        is_disagg=True,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("enable_block_reuse", [False, True], ids=["no_reuse", "reuse"])
def test_estimate_cache_cost_auto_fp16_matches_promoted_native_state(
    monkeypatch: pytest.MonkeyPatch, enable_block_reuse: bool
):
    _stub_replay_env(monkeypatch)
    mapping = Mapping(world_size=4, tp_size=4)
    model = ModelConfig(pretrained_config=_replay_config(), mapping=mapping)
    spec = MTPDecodingConfig(max_draft_len=2)
    auto_cache = KvCacheConfig(
        mamba_ssm_cache_dtype="auto",
        enable_block_reuse=enable_block_reuse,
        use_kv_cache_manager_v2=True,
    )
    fp32_cache = KvCacheConfig(
        mamba_ssm_cache_dtype="float32",
        enable_block_reuse=enable_block_reuse,
        use_kv_cache_manager_v2=True,
    )
    _, auto_fixed = NemotronShortcutCacheManager.get_cache_size_per_token(
        model,
        mapping,
        max_batch_size=4,
        kv_cache_config=auto_cache,
        tokens_per_block=32,
        max_seq_len=128,
        spec_config=spec,
    )
    # Compare auto-FP16 against FP32 native with FP16 replay checkpoints to isolate native state.
    monkeypatch.setenv("TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY_CHECKPOINT", "fp16")
    _, fp32_fixed = NemotronShortcutCacheManager.get_cache_size_per_token(
        model,
        mapping,
        max_batch_size=4,
        kv_cache_config=fp32_cache,
        tokens_per_block=32,
        max_seq_len=128,
        spec_config=spec,
    )
    # Five native slots (max_batch_size=4 + 1 CUDA-graph dummy slot) each save 2*64*128*2 = 32 KiB.
    expected_native_savings = 5 * 2 * 64 * 128 * (torch.float32.itemsize - torch.float16.itemsize)
    assert expected_native_savings == 160 * 1024
    if enable_block_reuse:
        # Both configurations keep own_slots=True with identical FP16 replay regions.
        assert fp32_fixed - auto_fixed == expected_native_savings
    else:
        # With block reuse off, explicit FP32 + FP32 checkpoint and auto-FP16 both share native
        # slots without a separate checkpoint plane, so auto-FP16 saves exactly 160 KiB.
        monkeypatch.setenv("TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY_CHECKPOINT", "fp32")
        _, fp32_in_slot_fixed = NemotronShortcutCacheManager.get_cache_size_per_token(
            model,
            mapping,
            max_batch_size=4,
            kv_cache_config=fp32_cache,
            tokens_per_block=32,
            max_seq_len=128,
            spec_config=spec,
        )
        assert fp32_in_slot_fixed - auto_fixed == expected_native_savings


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "prefetch_requests, expected_slots, expected_bytes",
    [(0, 4, 424_704), (1, 5, 530_880)],
)
def test_gdp_replay_region_estimate_includes_disagg_prefetch_leases(
    monkeypatch: pytest.MonkeyPatch,
    prefetch_requests: int,
    expected_slots: int,
    expected_bytes: int,
):
    _stub_replay_env(monkeypatch)
    monkeypatch.setenv("TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY_CHECKPOINT", "fp16")
    monkeypatch.setenv("TRTLLM_DISAGG_GEN_PREFETCH_REQUESTS", str(prefetch_requests))
    mapping = Mapping(world_size=4, tp_size=4)
    model = ModelConfig(pretrained_config=_replay_config(), mapping=mapping)
    spec = MTPDecodingConfig(max_draft_len=2)
    cache = KvCacheConfig(
        mamba_ssm_cache_dtype="float32",
        enable_block_reuse=False,
        max_util_for_resume=0.95,
        use_kv_cache_manager_v2=True,
    )
    _, capacity = _compute_index_mapper_capacity(
        max_batch_size=1,
        mapping=mapping,
        is_disagg=True,
        disable_overlap_scheduler=False,
        num_reserved_index_slots=1,
        has_guard_page=True,
        prefetch_headroom=disagg_gen_prefetch_leases(is_disagg=True, mapping=mapping),
    )
    assert capacity == expected_slots
    fixed_bytes = NemotronShortcutCacheManager._estimate_fixed_region_bytes(
        model,
        mapping,
        max_batch_size=1,
        kv_cache_config=cache,
        spec_config=spec,
        is_disagg=True,
        disable_overlap_scheduler=False,
    )
    assert fixed_bytes == expected_bytes


@pytest.mark.cpu_only
def test_gdp_replay_reserves_only_metadata_and_retains_no_workspace(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify GDP replay reserves only rounded metadata bytes and retains no decoder workspace."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import gdp_replay
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import ShortcutDecoder

    _stub_replay_env(monkeypatch)
    mapping = Mapping(world_size=4, tp_size=4)
    model = ModelConfig(pretrained_config=_replay_config(), mapping=mapping)
    spec = MTPDecodingConfig(max_draft_len=2)

    shared_spec = GdpReplaySpec(
        tokens=3,
        heads=2,
        value_dim=64,
        key_dim=128,
        householder=3,
        conv_channels=_StubGeom.C_HEAD * 2,
        ring_slots=11,
        conv_rows=8,
        base_modulus=88,
        own_slots=False,
        checkpoint_dtype=torch.float16,
    )
    private_spec = GdpReplaySpec(
        tokens=3,
        heads=2,
        value_dim=64,
        key_dim=128,
        householder=3,
        conv_channels=_StubGeom.C_HEAD * 2,
        ring_slots=11,
        conv_rows=8,
        base_modulus=88,
        own_slots=True,
        checkpoint_dtype=torch.float16,
    )
    # 2 rows and 1 layer: 7 or 8 int32 row vectors + seeds + conv_table, each rounded to 512 B.
    assert GdpReplayState.metadata_bytes(shared_spec, layers=1, state_index_capacity=2) == 4_608
    assert GdpReplayState.metadata_bytes(private_spec, layers=1, state_index_capacity=2) == 5_120
    assert GdpReplayState.metadata_bytes(shared_spec, layers=0, state_index_capacity=2) == 0
    # 256 rows (1024 B/vec) and 22 layers (seeds 352->512 B, conv_table 1408->1536 B).
    assert GdpReplayState.metadata_bytes(shared_spec, layers=22, state_index_capacity=256) == 9_216
    assert (
        GdpReplayState.metadata_bytes(private_spec, layers=22, state_index_capacity=256) == 10_240
    )

    shared_cache = KvCacheConfig(
        mamba_ssm_cache_dtype="float16",
        enable_block_reuse=False,
        use_kv_cache_manager_v2=True,
    )
    private_cache = KvCacheConfig(
        mamba_ssm_cache_dtype="float16",
        enable_block_reuse=True,
        use_kv_cache_manager_v2=True,
    )
    fp32_cache = KvCacheConfig(
        mamba_ssm_cache_dtype="float32",
        enable_block_reuse=False,
        use_kv_cache_manager_v2=True,
    )

    # max_batch_size=1 + 1 MTP dummy slot = 2 state-index rows, 1 local GDP layer.
    assert (
        NemotronShortcutCacheManager._estimate_reserved_device_bytes(
            model,
            mapping,
            max_batch_size=1,
            kv_cache_config=shared_cache,
            spec_config=spec,
        )
        == 4_608
    )
    assert (
        NemotronShortcutCacheManager._estimate_reserved_device_bytes(
            model,
            mapping,
            max_batch_size=1,
            kv_cache_config=private_cache,
            spec_config=spec,
        )
        == 5_120
    )
    assert (
        NemotronShortcutCacheManager._estimate_reserved_device_bytes(
            model,
            mapping,
            max_batch_size=1,
            kv_cache_config=fp32_cache,
            spec_config=None,
        )
        == 0
    )

    # End-to-end estimate delta: turning replay on for private slots adds region + 5,120 B metadata.
    fp32_reuse = KvCacheConfig(
        mamba_ssm_cache_dtype="float32",
        enable_block_reuse=True,
        use_kv_cache_manager_v2=True,
    )
    monkeypatch.setenv("TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY", "0")
    assert (
        NemotronShortcutCacheManager._estimate_reserved_device_bytes(
            model,
            mapping,
            max_batch_size=1,
            kv_cache_config=fp32_reuse,
            spec_config=spec,
        )
        == 0
    )
    _, fixed_off = NemotronShortcutCacheManager.get_cache_size_per_token(
        model,
        mapping,
        max_batch_size=1,
        kv_cache_config=fp32_reuse,
        tokens_per_block=32,
        max_seq_len=128,
        spec_config=spec,
    )
    monkeypatch.setenv("TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY", "1")
    _, fixed_on = NemotronShortcutCacheManager.get_cache_size_per_token(
        model,
        mapping,
        max_batch_size=1,
        kv_cache_config=fp32_reuse,
        tokens_per_block=32,
        max_seq_len=128,
        spec_config=spec,
    )
    region_bytes = NemotronShortcutCacheManager._estimate_fixed_region_bytes(
        model,
        mapping,
        max_batch_size=1,
        kv_cache_config=fp32_reuse,
        spec_config=spec,
    )
    assert fixed_on - fixed_off == region_bytes + 5_120

    # Runtime hook matches estimate for shared, private, replay-off, and zero-layer ranks.
    for replay_spec, local_layers, expected in (
        (shared_spec, 1, 4_608),
        (private_spec, 1, 5_120),
        (None, 1, 0),
        (shared_spec, 0, 0),
    ):
        mgr = NemotronShortcutCacheManager.__new__(NemotronShortcutCacheManager)
        mgr._gdp_replay_spec = replay_spec
        mgr.local_num_mamba_layers = local_layers
        mgr._state_layout = SimpleNamespace(state_index_capacity=2)
        assert mgr._get_reserved_device_bytes() == expected

    # Neither cache state nor decoder retains a persistent convolution scratch workspace.
    state = GdpReplayState(shared_spec, compile_rows=False)
    assert not hasattr(state, "workspace")
    assert not hasattr(gdp_replay, "ensure_replay_workspace")
    assert not hasattr(ShortcutDecoder, "_gdp_replay_workspace")
    seen_workspace = []

    def _capture_replay_op(*args, **kwargs):
        del kwargs
        seen_workspace.append(args[17])
        return args[-1]

    monkeypatch.setattr(gdp_replay, "gdp_replay_decode_op", _capture_replay_op)
    fake_core = SimpleNamespace(
        gdp_dv=64,
        gdp_dk=128,
        gdp_heads=2,
        gdp_conv=_StubGeom.C_HEAD * 2,
        m=3,
        gdp_g_clamp_value=None,
        gdp_eps=1e-6,
    )
    fake_layer = {
        "gdp_conv": torch.zeros(1),
        "gdp_gate_params": torch.zeros(1),
        "gdp_norm": torch.zeros(1),
    }
    fake_replay = SimpleNamespace(
        spec=shared_spec,
        stochastic=False,
        slots=torch.zeros(2, dtype=torch.int32),
        base=torch.zeros(2, dtype=torch.int32),
        hist_len=torch.zeros(2, dtype=torch.int32),
        ring_bank=torch.zeros(2, dtype=torch.int32),
        valid_len=torch.zeros(2, dtype=torch.int32),
    )
    fake_cache = SimpleNamespace(
        replay=fake_replay,
        conv_ring=torch.zeros(1),
        checkpoint=torch.zeros(1),
        k_ring=torch.zeros(1),
        u_ring=torch.zeros(1),
        g_ring=torch.zeros(1),
        seed=None,
    )
    proj = torch.zeros((6, 2 * 64 + _StubGeom.C_HEAD * 2 + 8), dtype=torch.bfloat16)
    gdp_replay._replay(
        fake_core,
        fake_layer,
        proj,
        fake_cache,
        decodes=2,
        metadata=(
            fake_replay.slots,
            fake_replay.base,
            fake_replay.hist_len,
            fake_replay.ring_bank,
            fake_replay.valid_len,
        ),
    )
    assert seen_workspace == [None]
    assert not hasattr(fake_core, "_gdp_replay_workspace")
    assert (
        GdpReplayRegion.estimate_fixed_bytes(shared_spec, 1, mapping, 1, 0.95, is_disagg=False) > 0
    )


@pytest.mark.cpu_only
def test_build_managers_syncs_separate_draft_gpu_split_errors_across_ranks(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify build_managers votes on GPU draft-split errors before offload split or target init."""
    import threading
    from types import SimpleNamespace

    from tensorrt_llm._errors import ResourceError
    from tensorrt_llm._torch.distributed import Distributed
    from tensorrt_llm._torch.pyexecutor import _util as pyexec_util

    world_size = 4
    mib = 1 << 20

    def _run_four_ranks(budgets_mib: list[int]):
        barrier = threading.Barrier(world_size)
        lock = threading.Lock()
        votes: list[int] = []
        created_target: list[int] = []
        offload_splits: list[int] = []

        class _FakeDist:
            def allreduce(self, value, op=None):
                del op
                with lock:
                    votes.append(int(value))
                barrier.wait(timeout=5.0)
                with lock:
                    result = max(votes)
                barrier.wait(timeout=5.0)
                with lock:
                    votes.clear()
                barrier.wait(timeout=5.0)
                return result

        fake_dist = _FakeDist()
        monkeypatch.setattr(Distributed, "get", lambda mapping: fake_dist)
        monkeypatch.setattr(pyexec_util, "_register_kv_cache_monitor_providers", lambda *_: None)

        def _make_rank_creator(rank: int, budget_mib: int) -> KvCacheCreator:
            creator = KvCacheCreator.__new__(KvCacheCreator)
            creator._skip_est = False
            creator._max_seq_len = 1024
            creator._kv_cache_config = KvCacheConfig(
                max_gpu_total_bytes=budget_mib * mib,
                host_cache_size=None,
                disk_cache_size=None,
                enable_block_reuse=False,
                use_kv_cache_manager_v2=True,
            )
            creator._mapping = Mapping(world_size=world_size, tp_size=world_size, rank=rank)
            creator._is_kv_cache_manager_v2 = True
            creator._remote_donor = None
            creator._handed_remote_donor = None
            creator._fp8_ctx_mla_kv_len_cap = None
            creator._kv_connector_manager = None
            creator._is_encoder_decoder = lambda: False
            creator._should_create_separate_draft_kv_cache = lambda: True
            creator._joint_reuse_supported = lambda: False
            creator._warn_if_admitted_concurrency_outruns_graph_capture = lambda: None
            creator._create_kv_cache_compression_manager = (
                lambda cfg, has_separate_one_model_draft=False: None
            )
            creator._get_target_and_draft_cache_costs = lambda cfg, include_request_cost=True: (
                CacheCost(slope=80, intercept=64 * mib),
                CacheCost(slope=20, intercept=0),
            )
            orig_split = creator._split_kv_cache_budget_for_draft

            def _tracked_split(budget_attr, target_cfg=None, draft_cfg=None):
                if budget_attr != "max_gpu_total_bytes":
                    with lock:
                        offload_splits.append(rank)
                return orig_split(budget_attr, target_cfg, draft_cfg)

            creator._split_kv_cache_budget_for_draft = _tracked_split

            def _create_target(estimating, **kwargs):
                del estimating, kwargs
                with lock:
                    created_target.append(rank)
                return SimpleNamespace(shutdown=lambda: None)

            creator._create_kv_cache_manager = _create_target
            creator._build_secondary_managers = lambda *args, **kwargs: (
                SimpleNamespace(shutdown=lambda: None),
                None,
            )
            return creator

        outcomes: list[object] = [None] * world_size

        def _worker(rank: int):
            creator = _make_rank_creator(rank, budgets_mib[rank])
            try:
                resources = {}
                creator.build_managers(resources, estimating_kv_cache=False)
                outcomes[rank] = resources
            except Exception as exc:  # noqa: BLE001
                outcomes[rank] = exc

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive(), "rank deadlocked during separate-draft GPU budget split"
        return outcomes, offload_splits, created_target

    # 1. Rank 0 fails with 63 MiB < 64 MiB fixed cost while funded peers have 128 MiB.
    monkeypatch.delenv("TLLM_DRAFT_KV_GPU_BUDGET_GIB", raising=False)
    outcomes, offload_splits, created_target = _run_four_ranks([63, 128, 128, 128])
    assert isinstance(outcomes[0], ResourceError)
    for rank in (1, 2, 3):
        assert isinstance(outcomes[rank], RuntimeError)
        assert "another rank" in str(outcomes[rank])
    assert offload_splits == []
    assert created_target == []

    # 2. Rank 0 raises ResourceError while funded peers raise ValueError from invalid draft cap.
    monkeypatch.setenv("TLLM_DRAFT_KV_GPU_BUDGET_GIB", "not-a-number")
    outcomes, offload_splits, created_target = _run_four_ranks([63, 128, 128, 128])
    assert isinstance(outcomes[0], ResourceError)
    for rank in (1, 2, 3):
        assert isinstance(outcomes[rank], ValueError)
        assert "TLLM_DRAFT_KV_GPU_BUDGET_GIB" in str(outcomes[rank])
    assert offload_splits == []
    assert created_target == []

    # 3. All four funded ranks pass the startup vote and construct target/draft managers.
    monkeypatch.delenv("TLLM_DRAFT_KV_GPU_BUDGET_GIB", raising=False)
    outcomes, offload_splits, created_target = _run_four_ranks([128, 128, 128, 128])
    assert all(isinstance(outcome, dict) for outcome in outcomes)
    assert sorted(created_target) == [0, 1, 2, 3]


@pytest.mark.cpu_only
def test_shortcut_sync_gpu_quota_votes_minimum_live_floor_across_ranks(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify _sync_gpu_quota_across_ranks votes on mixed live-floor failures across all ranks."""
    import threading
    from types import SimpleNamespace

    from tensorrt_llm._torch.distributed import Distributed
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import ReduceOp

    world_size = 4
    live_floor = 64 << 20
    # Mirrors the SM103 TP4/MTP2 probe: one short rank (-3,291 B) and three funded peers (+10,533 B)
    # when every rank offers 0 tokens and min(quota, synced_quota) preserves unequal local limits.
    short_quota = live_floor - 3_291
    funded_quota = live_floor + 10_533

    def _make_manager(rank: int, ws: int, with_replay_spec: bool) -> NemotronShortcutCacheManager:
        mgr = NemotronShortcutCacheManager.__new__(NemotronShortcutCacheManager)
        mgr.mapping = Mapping(world_size=ws, tp_size=ws, rank=rank)
        mgr.max_batch_size = 255
        mgr.spec_config = None
        mgr._min_reserved_dummy_slots = 1
        mgr._num_reserved_dummy_slots = 1
        mgr.local_num_mamba_layers = 22 if with_replay_spec else 0
        mgr._gdp_replay_spec = (
            GdpReplaySpec(
                tokens=3,
                heads=16,
                value_dim=64,
                key_dim=128,
                householder=3,
                conv_channels=704 * 16,
                ring_slots=11,
                conv_rows=8,
                base_modulus=8,
                own_slots=False,
                checkpoint_dtype=torch.float32,
            )
            if with_replay_spec
            else None
        )
        mgr._state_layout = SimpleNamespace(state_index_capacity=256)
        mgr._minimum_live_gpu_quota = lambda: live_floor
        mgr._max_tokens_for_gpu_quota = lambda q, util: 0
        # 0-token quota inflated by 1 / 0.95 stays above funded_quota, preserving local limits.
        mgr._gpu_quota_for_max_tokens = lambda tokens, util: int(live_floor / util)
        mgr._largest_max_batch_size_for_gpu_quota = lambda q: 254
        return mgr

    def _run_ranks(raw_quotas: list[int], *, with_replay_spec: bool):
        barrier = threading.Barrier(world_size)
        lock = threading.Lock()
        values: list[float] = []

        class _FakeDist:
            def allreduce(self, value, op=None):
                with lock:
                    values.append(value)
                barrier.wait(timeout=5.0)
                with lock:
                    result = min(values) if op == ReduceOp.MIN else max(values)
                barrier.wait(timeout=5.0)
                with lock:
                    values.clear()
                barrier.wait(timeout=5.0)
                return result

        fake_dist = _FakeDist()
        monkeypatch.setattr(Distributed, "get", lambda mapping: fake_dist)
        outcomes: list[object] = [None] * world_size

        def _worker(rank: int):
            mgr = _make_manager(rank, world_size, with_replay_spec=with_replay_spec)
            reserved = mgr._get_reserved_device_bytes()
            if with_replay_spec:
                assert reserved == 9_216
            else:
                assert reserved == 0
            try:
                outcomes[rank] = mgr._sync_gpu_quota_across_ranks(raw_quotas[rank] - reserved, 0.95)
            except Exception as exc:  # noqa: BLE001
                outcomes[rank] = exc

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive(), "rank deadlocked on mixed minimum live GPU quota floor"
        return outcomes

    # 1. Mixed floor with nonzero replay metadata reservation (9,216 B for 22 GDP layers and 256
    # slots, matching both separate-draft and unified disaggregated GEN FP32 MTP2): all four raw
    # quotas pass the floor before deduction, but after deducting 9,216 B rank 0 is -3,291 B short
    # while peers stay +10,533 B funded. Rank 0 keeps its ValueError and every peer exits cleanly.
    outcomes = _run_ranks(
        [short_quota + 9_216, funded_quota + 9_216, funded_quota + 9_216, funded_quota + 9_216],
        with_replay_spec=True,
    )
    assert isinstance(outcomes[0], ValueError)
    assert "max_batch_size" in str(outcomes[0])
    for rank in (1, 2, 3):
        assert isinstance(outcomes[rank], RuntimeError)
        assert "another rank" in str(outcomes[rank])

    # 2. Multi-rank workers with zero reservation still join the floor vote.
    outcomes = _run_ranks(
        [short_quota, funded_quota, funded_quota, funded_quota], with_replay_spec=False
    )
    assert isinstance(outcomes[0], ValueError)
    for rank in (1, 2, 3):
        assert isinstance(outcomes[rank], RuntimeError)
        assert "another rank" in str(outcomes[rank])

    # 3. All-funded control passes and returns each rank's synced byte limit.
    outcomes = _run_ranks([funded_quota + 9_216] * world_size, with_replay_spec=True)
    assert outcomes == [funded_quota] * world_size

    # 4. Single-rank behavior is unchanged: _sync_gpu_quota_across_ranks does not raise early,
    # leaving _validate_minimum_live_gpu_quota (called in _build_cache_config) to raise.
    single = _make_manager(0, 1, with_replay_spec=True)
    assert single._get_reserved_device_bytes() == 9_216
    assert single._sync_gpu_quota_across_ranks(short_quota, 0.95) == short_quota
    with pytest.raises(ValueError, match="max_batch_size"):
        single._validate_minimum_live_gpu_quota(short_quota)
