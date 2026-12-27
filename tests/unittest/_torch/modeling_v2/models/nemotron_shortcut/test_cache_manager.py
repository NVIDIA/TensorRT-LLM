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
from tensorrt_llm._torch.pyexecutor._util import _create_kv_cache_manager, get_kv_cache_manager_cls
from tensorrt_llm._torch.pyexecutor.config_utils import extract_mamba_kv_cache_params
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    _compute_index_mapper_capacity,
    _min_native_gpu_bytes,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig, KvCacheConfig, MTPDecodingConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization import QuantAlgo
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BatchDesc,
    BufferConfig,
    DataRole,
    GpuCacheTierConfig,
    KVCacheDesc,
    LayerId,
    RegionAllocationUnit,
    RegionBuffer,
    RegionConfig,
    ReusePolicy,
    SsmLayerConfig,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheManagerConfig as KVCacheManagerConfigPy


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

    @staticmethod
    def workspace_bytes(tokens: int, capacity: int, heads: int) -> int:
        def align256(n: int) -> int:
            return ((n + 255) // 256) * 256

        n_rows = capacity * tokens * heads
        return (
            align256(n_rows * 128 * 2)
            + align256(n_rows * 64 * 2)
            + align256(n_rows * 4)
            + align256(n_rows * 4)
        )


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

    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        MambaHybridCacheManagerV2,
    )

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
def test_gdp_replay_reserved_device_bytes_and_min_native_budget(
    monkeypatch: pytest.MonkeyPatch,
):
    _stub_replay_env(monkeypatch)
    mapping = Mapping(world_size=4, tp_size=4)
    model = ModelConfig(pretrained_config=_replay_config(), mapping=mapping)
    spec = MTPDecodingConfig(max_draft_len=2)
    cache = KvCacheConfig(
        mamba_ssm_cache_dtype="auto",
        enable_block_reuse=False,
        use_kv_cache_manager_v2=True,
    )
    reserved = NemotronShortcutCacheManager._estimate_reserved_device_bytes(
        model,
        mapping,
        max_batch_size=255,
        kv_cache_config=cache,
        spec_config=spec,
    )
    replay_spec = GdpReplaySpec(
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

    # 255 + 1 CUDA-graph dummy slot = 256 state index rows; each allocation rounds up to 512 B.
    def _q512(n: int) -> int:
        return ((n + 511) // 512) * 512

    expected_ws = _q512(_StubGdpNc.workspace_bytes(3, 256, 2))
    expected_meta = 7 * _q512(256 * 4) + _q512(1 * 2 * 8) + _q512(1 * 8 * 8)
    assert reserved == expected_ws + expected_meta
    assert GdpReplayState.reserved_gpu_bytes(replay_spec, 1, 256) == reserved
    # Private-slot replay adds one aligned per-row vector (region.cuda_indices).
    from dataclasses import replace

    own_spec = replace(replay_spec, own_slots=True)
    assert GdpReplayState.metadata_bytes(own_spec, 1, 2) == 8 * 512 + 512 + 512

    # Verify _min_native_gpu_bytes accounts for rounded pool granularities and fixed regions.
    granularity = 2 << 20
    cfg = KVCacheManagerConfigPy(
        tokens_per_block=32,
        cache_tiers=[GpuCacheTierConfig(quota=16 << 20)],
        layers=[
            AttentionLayerConfig(
                layer_id=LayerId(0),
                buffers=[BufferConfig(role=DataRole("key"), size=4096)],
                sliding_window_size=None,
                num_sink_tokens=0,
                reuse_policy=ReusePolicy.REQUIRED,
            ),
            SsmLayerConfig(
                layer_id=LayerId(1),
                buffers=[BufferConfig(role=DataRole("ssm_state"), size=65536)],
                reuse_policy=ReusePolicy.REQUIRED,
            ),
        ],
        regions=[
            RegionConfig(
                name="gdp_replay",
                buffers=[
                    RegionBuffer(
                        layer_id=LayerId(1),
                        buffer=BufferConfig(role=DataRole("gdp_replay_checkpoint"), size=131072),
                    )
                ],
                allocation_unit=RegionAllocationUnit.REQUEST,
                reuse_policy=ReusePolicy.PRIVATE,
                fixed_slot_count=4,
            )
        ],
        constraints=[
            BatchDesc(
                [KVCacheDesc(capacity=64, history_length=32, prompt_length=32)],
                system_prompt_length=32,
            )
        ],
        max_util_for_resume=0.95,
        commit_min_snapshot=True,
    )
    # Three distinct pool groups (attention, SSM, fixed replay region), each rounding up to 2 MiB.
    assert _min_native_gpu_bytes(cfg, granularity) == 3 * granularity
    assert _min_native_gpu_bytes(cfg, granularity, num_locality_domains=2) == 6 * granularity
    assert (
        GdpReplayRegion.estimate_fixed_bytes(replay_spec, 1, mapping, 1, 0.95, is_disagg=False) > 0
    )


@pytest.mark.cpu_only
def test_model_reserved_gpu_clamp_keeps_ranks_in_sync(monkeypatch: pytest.MonkeyPatch):
    """Ensure rank-local byte-limit clamping preserves identical KV pool capacity across ranks."""
    import concurrent.futures
    import threading
    from dataclasses import replace

    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv_mod
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    granularity = 2 << 20
    monkeypatch.setattr(kv_mod, "_gpu_alloc_granularity", lambda _q: granularity)

    base_cfg = KVCacheManagerConfigPy(
        tokens_per_block=32,
        cache_tiers=[GpuCacheTierConfig(quota=9 << 20)],
        layers=[
            AttentionLayerConfig(
                layer_id=LayerId(0),
                buffers=[BufferConfig(role=DataRole("key"), size=4096)],
                sliding_window_size=None,
                num_sink_tokens=0,
                reuse_policy=ReusePolicy.REQUIRED,
            ),
        ],
        regions=[],
        constraints=[],
        max_util_for_resume=1.0,
        commit_min_snapshot=False,
    )

    class _BarrierDist:
        def __init__(self, world_size: int) -> None:
            self._barrier = threading.Barrier(world_size, timeout=5.0)
            self._lock = threading.Lock()
            self._vals: list[object] = []
            self._result: object = 0
            self.calls: int = 0

        def allreduce(self, val, op=kv_mod.ReduceOp.MIN):
            with self._lock:
                self._vals.append(val)
            idx = self._barrier.wait()
            if idx == 0:
                types = {type(v) for v in self._vals}
                assert len(types) == 1, f"Mixed dtypes in allreduce: {types}"
                self._result = min(self._vals) if op == kv_mod.ReduceOp.MIN else max(self._vals)
                self._vals.clear()
                self.calls += 1
            self._barrier.wait()
            return self._result

        def allgather(self, val):
            with self._lock:
                self._vals.append(val)
            idx = self._barrier.wait()
            if idx == 0:
                self._result = list(self._vals)
                self._vals.clear()
                self.calls += 1
            self._barrier.wait()
            return list(self._result)

    def _make_stub_mgr(rank: int) -> KVCacheManagerV2:
        mgr = object.__new__(KVCacheManagerV2)
        mgr.mapping = Mapping(world_size=2, tp_size=2, rank=rank)
        mgr._model_reserved_bytes = 1 << 20
        mgr.enable_swa_scratch_reuse = False
        mgr._max_tokens_for_gpu_quota = lambda q, _u: float(q // 4096)
        mgr._gpu_quota_for_max_tokens = lambda t, _u: int(t) * 4096
        return mgr

    # 1. Pre-sync alignment + sync + post-sync validation keeps both ranks at 8 MiB,
    # while leaving a smaller max_tokens-derived quota (pad_up <= limit) unchanged.
    assert (
        _make_stub_mgr(0)._align_reserved_gpu_quota(5 << 20, 9 << 20, enable_locality_domains=False)
        == 5 << 20
    )
    dist_pre = _BarrierDist(2)
    monkeypatch.setattr(kv_mod.Distributed, "get", classmethod(lambda cls, _m: dist_pre))

    def _run_full(rank: int, limit: int) -> tuple[int, int]:
        mgr = _make_stub_mgr(rank)
        q = mgr._align_reserved_gpu_quota(limit, limit, enable_locality_domains=False)
        q = mgr._sync_gpu_quota_across_ranks(q, 1.0)
        cfg = replace(base_cfg, cache_tiers=[GpuCacheTierConfig(quota=q)])
        cfg, q = mgr._enforce_model_reserved_gpu_budget(
            cfg,
            q,
            gpu_byte_limit=limit,
            max_util_for_resume=1.0,
            enable_locality_domains=False,
            mapping=mgr.mapping,
        )
        return cfg.cache_tiers[0].quota, q

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(_run_full, 0, 9 << 20)
        f1 = pool.submit(_run_full, 1, 10 << 20)
        r0, r1 = f0.result(), f1.result()
    assert r0 == (8 << 20, 8 << 20)
    assert r1 == (8 << 20, 8 << 20)
    # 1 token sync + 1 error check + 1 clamped flag check (no post-clamp re-sync needed).
    assert dist_pre.calls == 3

    # 2. Direct post-sync clamp (e.g. rank 0 limit=9 MiB, rank 1 limit=10 MiB, synced quota=9 MiB)
    # enters the collective on every rank and converges both ranks to identical 8 MiB pools.
    dist_post = _BarrierDist(2)
    monkeypatch.setattr(kv_mod.Distributed, "get", classmethod(lambda cls, _m: dist_post))

    def _run_post(rank: int, limit: int) -> tuple[int, int]:
        mgr = _make_stub_mgr(rank)
        cfg = replace(base_cfg, cache_tiers=[GpuCacheTierConfig(quota=9 << 20)])
        cfg, q = mgr._enforce_model_reserved_gpu_budget(
            cfg,
            9 << 20,
            gpu_byte_limit=limit,
            max_util_for_resume=1.0,
            enable_locality_domains=False,
            mapping=mgr.mapping,
        )
        return cfg.cache_tiers[0].quota, q

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(_run_post, 0, 9 << 20)
        f1 = pool.submit(_run_post, 1, 10 << 20)
        p0, p1 = f0.result(), f1.result()
    assert p0 == (8 << 20, 8 << 20)
    assert p1 == (8 << 20, 8 << 20)
    # 1 error check + 1 clamped flag check + 1 post-clamp quota re-sync.
    assert dist_post.calls == 3

    # 3. SWA scratch reuse + locality fallback to 1 domain:
    #    - When hardware lacks locality support, pre-sync alignment clamps even with locality=True.
    #    - When locality is mocked ON (2 initial domains), pre-sync defers, and post-layout
    #      _enforce_model_reserved_gpu_budget detects chunk-size fallback to 1 domain, clamps
    #      6 GiB - 1 to 6 GiB - 8 MiB, and syncs across ranks while preserving genuine 2-domain
    #      sizing when chunk bytes stay within budget.
    from tensorrt_llm.runtime.kv_cache_manager_v2 import SwaScratchReuseConfig

    mgr_swa = _make_stub_mgr(0)
    mgr_swa.enable_swa_scratch_reuse = True
    six_gib = 6 << 30
    monkeypatch.setattr(kv_mod, "_gpu_alloc_granularity", lambda _q: 8 << 20)
    monkeypatch.setattr(kv_mod, "is_locality_domain_supported", lambda: False)
    monkeypatch.delenv("TRT_LLM_MOCK_LOCALIZATION_SUPPORT", raising=False)
    assert mgr_swa._align_reserved_gpu_quota(
        six_gib - 1, six_gib - 1, enable_locality_domains=False
    ) == six_gib - (8 << 20)
    assert mgr_swa._align_reserved_gpu_quota(
        5 << 30, six_gib - 1, enable_locality_domains=False
    ) == (5 << 30)
    assert mgr_swa._align_reserved_gpu_quota(
        six_gib - 1, six_gib - 1, enable_locality_domains=True
    ) == six_gib - (8 << 20)

    monkeypatch.setenv("TRT_LLM_MOCK_LOCALIZATION_SUPPORT", "1")
    assert (
        mgr_swa._align_reserved_gpu_quota(six_gib - 1, six_gib - 1, enable_locality_domains=True)
        == six_gib - 1
    )
    # Odd slot size forces lcm(8 MiB, slot) chunk > max_chunk_bytes -> falls back to 1 domain.
    cfg_swa_fallback = KVCacheManagerConfigPy(
        tokens_per_block=32,
        cache_tiers=[GpuCacheTierConfig(quota=six_gib - 1, enable_locality_domains=True)],
        layers=[
            AttentionLayerConfig(
                layer_id=LayerId(0),
                buffers=[BufferConfig(role=DataRole("key"), size=12288)],
                sliding_window_size=64,
                num_sink_tokens=0,
                reuse_policy=ReusePolicy.REQUIRED,
            ),
            SsmLayerConfig(
                layer_id=LayerId(1),
                buffers=[BufferConfig(role=DataRole("ssm_state"), size=12288 * 25)],
                reuse_policy=ReusePolicy.REQUIRED,
            ),
        ],
        regions=[],
        constraints=[],
        max_util_for_resume=1.0,
        commit_min_snapshot=True,
        swa_scratch_reuse=SwaScratchReuseConfig(max_rewind_len=128),
    )
    assert kv_mod._resolve_effective_locality_domains(cfg_swa_fallback, six_gib - 1, True) == 1
    dist_loc = _BarrierDist(2)
    monkeypatch.setattr(kv_mod.Distributed, "get", classmethod(lambda cls, _m: dist_loc))

    def _run_loc_fallback(rank: int) -> tuple[int, int]:
        mgr = _make_stub_mgr(rank)
        mgr.enable_swa_scratch_reuse = True
        limit = (six_gib - 1) if rank == 0 else (six_gib + (16 << 20))
        cfg_out, q_out = mgr._enforce_model_reserved_gpu_budget(
            cfg_swa_fallback,
            six_gib - 1,
            gpu_byte_limit=limit,
            max_util_for_resume=1.0,
            enable_locality_domains=True,
            mapping=mgr.mapping,
        )
        return cfg_out.cache_tiers[0].quota, q_out

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        l0 = pool.submit(_run_loc_fallback, 0)
        l1 = pool.submit(_run_loc_fallback, 1)
        assert l0.result() == (six_gib - (8 << 20), six_gib - (8 << 20))
        assert l1.result() == (six_gib - (8 << 20), six_gib - (8 << 20))

    # Genuine 2-domain layout (power-of-two slot size, small chunks) skips single-domain clamp.
    cfg_two_dom = replace(
        base_cfg,
        cache_tiers=[GpuCacheTierConfig(quota=six_gib - 1, enable_locality_domains=True)],
    )
    assert kv_mod._resolve_effective_locality_domains(cfg_two_dom, six_gib - 1, True) == 2
    dist_2d = _BarrierDist(2)
    monkeypatch.setattr(kv_mod.Distributed, "get", classmethod(lambda cls, _m: dist_2d))

    def _run_two_dom(rank: int) -> tuple[int, int]:
        mgr = _make_stub_mgr(rank)
        cfg_out, q_out = mgr._enforce_model_reserved_gpu_budget(
            cfg_two_dom,
            six_gib - 1,
            gpu_byte_limit=six_gib - 1,
            max_util_for_resume=1.0,
            enable_locality_domains=True,
            mapping=mgr.mapping,
        )
        return cfg_out.cache_tiers[0].quota, q_out

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        t0 = pool.submit(_run_two_dom, 0)
        t1 = pool.submit(_run_two_dom, 1)
        assert t0.result() == (six_gib - 1, six_gib - 1)
        assert t1.result() == (six_gib - 1, six_gib - 1)
    monkeypatch.delenv("TRT_LLM_MOCK_LOCALIZATION_SUPPORT", raising=False)

    # 4. Single-rank granularity step-down:
    #    - 2050 MiB cap with native promotion (rounded 2048 MiB -> native minimum 2050 MiB):
    #      one-token transition fits (passes unrounded 2048 MiB - 1); 2049 MiB cap raises.
    #    - Layout needing two lower grains (8 MiB -> 4 MiB -> 2 MiB) steps across both grains.
    #    - Pre-sync alignment preserves the logical request when flooring would drop below min_live.
    #    - swa_scratch_reuse without any sliding-window layer still uses the lower-grain fallback.
    gib2 = 2048 << 20
    gib4 = 4096 << 20
    monkeypatch.setattr(
        kv_mod,
        "_gpu_alloc_granularity",
        lambda q: (8 << 20) if q >= gib4 else ((4 << 20) if q >= gib2 else (2 << 20)),
    )
    assert kv_mod._lower_gpu_granularity_boundary(gib2) == gib2 - 1
    assert kv_mod._lower_gpu_granularity_boundary(gib4) == gib4 - 1
    mgr_1r = object.__new__(KVCacheManagerV2)
    mgr_1r.mapping = Mapping(world_size=1, tp_size=1, rank=0)
    mgr_1r._model_reserved_bytes = 1 << 20
    mgr_1r._independent_draft_layers = lambda: set()
    mgr_1r._minimum_live_gpu_quota = lambda: 2040 << 20
    monkeypatch.setattr(
        kv_mod,
        "_min_native_gpu_bytes",
        lambda _cfg, gran, num_locality_domains=1: (
            (2052 << 20) if gran >= (4 << 20) else (2050 << 20)
        ),
    )
    # One-token transition: 2048 MiB - 4096 fits directly; 2048 MiB + 4096 promotes via 2 MiB grain.
    cfg_below = replace(base_cfg, cache_tiers=[GpuCacheTierConfig(quota=gib2 - 4096)])
    cfg_below_out, q_below_out = mgr_1r._enforce_model_reserved_gpu_budget(
        cfg_below,
        gib2 - 4096,
        gpu_byte_limit=2050 << 20,
        max_util_for_resume=1.0,
        enable_locality_domains=False,
        mapping=mgr_1r.mapping,
    )
    assert cfg_below_out.cache_tiers[0].quota == gib2 - 4096
    assert q_below_out == gib2 - 4096

    cfg_above = replace(
        base_cfg,
        cache_tiers=[GpuCacheTierConfig(quota=gib2 + 4096)],
        swa_scratch_reuse=SwaScratchReuseConfig(max_rewind_len=128),
    )
    assert not kv_mod._has_effective_swa_scratch(cfg_above)
    cfg_out, q_out = mgr_1r._enforce_model_reserved_gpu_budget(
        cfg_above,
        gib2 + 4096,
        gpu_byte_limit=2050 << 20,
        max_util_for_resume=1.0,
        enable_locality_domains=False,
        mapping=mgr_1r.mapping,
    )
    assert cfg_out.cache_tiers[0].quota == gib2 - 1
    assert q_out == gib2 - 1

    # Reject when native promoted minimum (2050 MiB) exceeds the 2049 MiB cap.
    with pytest.raises(ValueError, match="below the native pool minimum"):
        mgr_1r._enforce_model_reserved_gpu_budget(
            cfg_above,
            gib2 + 4096,
            gpu_byte_limit=2049 << 20,
            max_util_for_resume=1.0,
            enable_locality_domains=False,
            mapping=mgr_1r.mapping,
        )

    # Pre-sync alignment preserves logical request when aligned_limit < min_live.
    mgr_1r._minimum_live_gpu_quota = lambda: gib2 + 1024
    assert (
        mgr_1r._align_reserved_gpu_quota(gib2 + 4096, 2050 << 20, enable_locality_domains=False)
        == gib2 + 4096
    )

    # Two-grain step-down: starts at 8 MiB (4 GiB), rejects 4 MiB, accepts 2 MiB (2 GiB - 1).
    mgr_1r._minimum_live_gpu_quota = lambda: 2040 << 20
    monkeypatch.setattr(
        kv_mod,
        "_min_native_gpu_bytes",
        lambda _cfg, gran, num_locality_domains=1: (
            (4120 << 20)
            if gran >= (8 << 20)
            else ((4100 << 20) if gran >= (4 << 20) else (2050 << 20))
        ),
    )
    cfg_4g = replace(base_cfg, cache_tiers=[GpuCacheTierConfig(quota=gib4)])
    cfg_4g_out, q_4g_out = mgr_1r._enforce_model_reserved_gpu_budget(
        cfg_4g,
        gib4,
        gpu_byte_limit=4098 << 20,
        max_util_for_resume=1.0,
        enable_locality_domains=False,
        mapping=mgr_1r.mapping,
    )
    assert cfg_4g_out.cache_tiers[0].quota == gib2 - 1
    assert q_4g_out == gib2 - 1

    # 5. Multi-rank (TP2) grain-transition token-offer negotiation:
    #    - Matching ranks hitting 4 MiB floor (2056 MiB > 2052 MiB cap) agree on a smaller token
    #      offer (26991 tokens) and pass the unrounded < 2048 MiB byte request.
    #    - Incompatible peer layout rejects on every rank without hanging.
    monkeypatch.setattr(
        kv_mod, "_gpu_alloc_granularity", lambda q: (4 << 20) if q >= gib2 else (2 << 20)
    )
    monkeypatch.setattr(
        kv_mod,
        "_min_native_gpu_bytes",
        lambda _cfg, gran, num_locality_domains=1: (
            (2056 << 20) if gran >= (4 << 20) else (2048 << 20)
        ),
    )
    bytes_per_tok = 79561
    q_26992 = 26992 * bytes_per_tok
    q_26991 = 26991 * bytes_per_tok
    assert q_26991 < gib2 <= q_26992

    def _make_tp_grain_mgr(rank: int) -> KVCacheManagerV2:
        mgr = object.__new__(KVCacheManagerV2)
        mgr.mapping = Mapping(world_size=2, tp_size=2, rank=rank)
        mgr._model_reserved_bytes = 22 << 20
        mgr._independent_draft_layers = lambda: set()
        mgr._minimum_live_gpu_quota = lambda: 1800 << 20
        mgr._max_tokens_for_gpu_quota = lambda q, _u: float(q // bytes_per_tok)
        mgr._gpu_quota_for_max_tokens = lambda t, _u: int(t) * bytes_per_tok
        return mgr

    dist_tp_ok = _BarrierDist(2)
    monkeypatch.setattr(kv_mod.Distributed, "get", classmethod(lambda cls, _m: dist_tp_ok))

    def _run_tp_grain_ok(rank: int) -> tuple[int, int]:
        mgr = _make_tp_grain_mgr(rank)
        cfg = replace(base_cfg, cache_tiers=[GpuCacheTierConfig(quota=q_26992)])
        cfg_o, q_o = mgr._enforce_model_reserved_gpu_budget(
            cfg,
            q_26992,
            gpu_byte_limit=2052 << 20,
            max_util_for_resume=1.0,
            enable_locality_domains=False,
            mapping=mgr.mapping,
        )
        return cfg_o.cache_tiers[0].quota, q_o

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(_run_tp_grain_ok, 0)
        f1 = pool.submit(_run_tp_grain_ok, 1)
        assert f0.result() == (q_26991, q_26991)
        assert f1.result() == (q_26991, q_26991)

    # Incompatible peer: rank 1 has a higher live minimum than the agreed token offer -> both raise.
    dist_tp_bad = _BarrierDist(2)
    monkeypatch.setattr(kv_mod.Distributed, "get", classmethod(lambda cls, _m: dist_tp_bad))

    def _run_tp_grain_bad(rank: int) -> tuple[int, int]:
        mgr = _make_tp_grain_mgr(rank)
        if rank == 1:
            mgr._minimum_live_gpu_quota = lambda: 2051 << 20
        cfg = replace(base_cfg, cache_tiers=[GpuCacheTierConfig(quota=q_26992)])
        cfg_o, q_o = mgr._enforce_model_reserved_gpu_budget(
            cfg,
            q_26992,
            gpu_byte_limit=(2060 << 20) if rank == 1 else (2052 << 20),
            max_util_for_resume=1.0,
            enable_locality_domains=False,
            mapping=mgr.mapping,
        )
        return cfg_o.cache_tiers[0].quota, q_o

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        b0 = pool.submit(_run_tp_grain_bad, 0)
        b1 = pool.submit(_run_tp_grain_bad, 1)
        with pytest.raises(RuntimeError, match="failed on another rank"):
            b0.result()
        with pytest.raises(ValueError, match="requires"):
            b1.result()

    # 6. Real two-rank KVCacheManagerV2.__init__ rendezvous: when rank 0 raises ValueError inside
    #    _build_manager_config, zero-reservation rank 1 aborts before _lay_out_regions without hang.
    from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    monkeypatch.setattr(kv_mod, "_gpu_alloc_granularity", lambda _q: 2 << 20)
    dist_init = _BarrierDist(2)
    monkeypatch.setattr(kv_mod.Distributed, "get", classmethod(lambda cls, _m: dist_init))
    lay_out_calls: list[int] = []

    class _TwoRankReservedMgr(KVCacheManagerV2):
        def _get_reserved_device_bytes(self) -> int:
            return (1 << 20) if self.mapping.rank == 0 else 0

        def _build_manager_config(self, *args, **kwargs):
            if self.mapping.rank == 0:
                raise ValueError("tight rank below live minimum")
            return super()._build_manager_config(*args, **kwargs)

        def _lay_out_regions(self, *args, **kwargs):
            lay_out_calls.append(self.mapping.rank)
            raise AssertionError("_lay_out_regions must not run after a peer config-build error")

    def _construct_rank(rank: int) -> None:
        _TwoRankReservedMgr(
            KvCacheConfig(
                max_tokens=128,
                max_gpu_total_bytes=16 << 20,
                host_cache_size=0,
                enable_block_reuse=False,
            ),
            CacheTypeCpp.SELF,
            num_layers=1,
            num_kv_heads=1,
            head_dim=64,
            tokens_per_block=32,
            max_seq_len=64,
            max_batch_size=2,
            mapping=Mapping(world_size=2, tp_size=2, rank=rank),
            execution_stream=object(),
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        c0 = pool.submit(_construct_rank, 0)
        c1 = pool.submit(_construct_rank, 1)
        with pytest.raises(ValueError, match="tight rank below live minimum"):
            c0.result()
        with pytest.raises(RuntimeError, match="failed on another rank"):
            c1.result()
    assert lay_out_calls == []


@pytest.mark.cpu_only
def test_reserved_gpu_budget_negotiation_and_joint_draft_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-rank offer negotiation, zero-reservation enforcement, and joint draft budget."""
    import concurrent.futures
    import sys
    import threading
    from dataclasses import replace
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor import _util as util_mod
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv_mod
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        AttentionLayerConfig,
        BufferConfig,
        DataRole,
        GpuCacheTierConfig,
        LayerId,
        RegionAllocationUnit,
        RegionBuffer,
        RegionConfig,
        ReusePolicy,
        SsmLayerConfig,
    )
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        KVCacheManagerConfig as KVCacheManagerConfigPy,
    )

    gib2 = 2 << 30
    base_cfg = KVCacheManagerConfigPy(
        tokens_per_block=32,
        cache_tiers=[GpuCacheTierConfig(quota=gib2)],
        layers=[
            AttentionLayerConfig(
                layer_id=LayerId(0),
                buffers=[BufferConfig(role=DataRole("key"), size=4096)],
                sliding_window_size=None,
                num_sink_tokens=0,
                reuse_policy=ReusePolicy.REQUIRED,
            ),
        ],
        regions=[],
        constraints=[],
        max_util_for_resume=1.0,
        commit_min_snapshot=False,
    )

    class _StrictDist:
        def __init__(self, world_size: int) -> None:
            self._barrier = threading.Barrier(world_size, timeout=5.0)
            self._lock = threading.Lock()
            self._vals: list[object] = []
            self._result: object = None

        def allreduce(self, val, op=kv_mod.ReduceOp.MIN):
            with self._lock:
                self._vals.append(val)
            idx = self._barrier.wait()
            if idx == 0:
                types = {type(v) for v in self._vals}
                assert len(types) == 1, f"Mixed dtypes in allreduce: {types}"
                self._result = min(self._vals) if op == kv_mod.ReduceOp.MIN else max(self._vals)
                self._vals.clear()
            self._barrier.wait()
            return self._result

        def allgather(self, val):
            with self._lock:
                self._vals.append(val)
            idx = self._barrier.wait()
            if idx == 0:
                self._result = list(self._vals)
                self._vals.clear()
            self._barrier.wait()
            return list(self._result)

    monkeypatch.setattr(
        kv_mod, "_gpu_alloc_granularity", lambda q: (4 << 20) if q >= gib2 else (2 << 20)
    )

    # 1. Mixed int 0 and float('inf') offers across TP2 ranks must not hit mixed-dtype allreduce
    #    and must abort cleanly on both ranks.
    monkeypatch.setattr(
        kv_mod,
        "_min_native_gpu_bytes",
        lambda _cfg, gran, num_locality_domains=1: (
            (2072 << 20) if gran >= (4 << 20) else (2068 << 20)
        ),
    )
    dist_mixed = _StrictDist(2)
    monkeypatch.setattr(kv_mod.Distributed, "get", classmethod(lambda cls, _m: dist_mixed))

    def _run_mixed_zero_inf(rank: int) -> None:
        mgr = object.__new__(KVCacheManagerV2)
        mgr.mapping = Mapping(world_size=2, tp_size=2, rank=rank)
        mgr._model_reserved_bytes = 22 << 20
        mgr._independent_draft_layers = lambda: set()
        mgr._minimum_live_gpu_quota = lambda: 1800 << 20
        mgr._max_tokens_for_gpu_quota = lambda _q, _u: 0.0 if rank == 0 else float("inf")
        mgr._gpu_quota_for_max_tokens = lambda t, _u: int(t) * 4096
        cfg = replace(base_cfg, cache_tiers=[GpuCacheTierConfig(quota=2068 << 20)])
        mgr._enforce_model_reserved_gpu_budget(
            cfg,
            2068 << 20,
            gpu_byte_limit=2068 << 20,
            max_util_for_resume=1.0,
            enable_locality_domains=False,
            mapping=mgr.mapping,
            enforce_byte_cap=True,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        m0 = pool.submit(_run_mixed_zero_inf, 0)
        m1 = pool.submit(_run_mixed_zero_inf, 1)
        with pytest.raises(ValueError, match="cannot agree on a smaller token budget"):
            m0.result()
        with pytest.raises(ValueError, match="cannot agree on a smaller token budget"):
            m1.result()

    # 2. Unanimous inf (all-KDA) and zero-offer matching TP2 plans both step down to the same
    #    raw selector and require strict unpublished-candidate slot agreement across ranks.
    monkeypatch.setattr(
        kv_mod,
        "_min_native_gpu_bytes",
        lambda _cfg, gran, num_locality_domains=1: (
            (2072 << 20) if gran >= (4 << 20) else (2050 << 20)
        ),
    )
    for offers_by_rank in ((float("inf"), float("inf")), (0.0, 0.0), (0.0, 500.0)):
        dist_raw = _StrictDist(2)
        monkeypatch.setattr(kv_mod.Distributed, "get", classmethod(lambda cls, _m: dist_raw))

        def _run_raw(rank: int, offers=offers_by_rank) -> tuple[int, int]:
            mgr = object.__new__(KVCacheManagerV2)
            mgr.mapping = Mapping(world_size=2, tp_size=2, rank=rank)
            mgr._model_reserved_bytes = 22 << 20
            mgr._independent_draft_layers = lambda: set()
            mgr._minimum_live_gpu_quota = lambda: 1800 << 20
            mgr._max_tokens_for_gpu_quota = lambda _q, _u: offers[rank]
            mgr._gpu_quota_for_max_tokens = lambda t, _u: int(t) * 4096
            limit = (2050 << 20) if rank == 0 else (2072 << 20)
            q_in = (2048 << 20) if rank == 0 else (2072 << 20)
            cfg = replace(base_cfg, cache_tiers=[GpuCacheTierConfig(quota=q_in)])
            cfg_o, _ = mgr._enforce_model_reserved_gpu_budget(
                cfg,
                q_in,
                gpu_byte_limit=limit,
                max_util_for_resume=1.0,
                enable_locality_domains=False,
                mapping=mgr.mapping,
                enforce_byte_cap=True,
            )
            return cfg_o.cache_tiers[0].quota, mgr._pending_candidate_verify_mode

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            r0 = pool.submit(_run_raw, 0)
            r1 = pool.submit(_run_raw, 1)
            assert r0.result() == (gib2 - 1, 2)
            assert r1.result() == (gib2 - 1, 2)

    # Verify unpublished candidate check passes on matching slots and rejects mismatched slots,
    # including two-lifecycle configs with unorderable ReusePolicy / None-vs-int window keys.
    class _StubCandidate:
        def __init__(self, quota_bytes: int, slots: int | tuple[int, ...]) -> None:
            self._quota = quota_bytes
            self._slots = (slots,) if isinstance(slots, int) else tuple(slots)
            self.shutdown_called = False

        def get_quota(self, _lvl) -> int:
            return self._quota

        def get_life_cycle_pool_group_indices(self, _lvl):
            return list(range(len(self._slots)))

        def get_storage_statistics(self, _lvl):
            return [SimpleNamespace(total=s + 1, available=s) for s in self._slots]

        def shutdown(self) -> None:
            self.shutdown_called = True

    ssm_region_cfg = KVCacheManagerConfigPy(
        tokens_per_block=32,
        cache_tiers=[GpuCacheTierConfig(quota=gib2)],
        layers=[
            SsmLayerConfig(
                layer_id=LayerId(0),
                buffers=[BufferConfig(role=DataRole("state"), size=4096)],
                reuse_policy=ReusePolicy.REQUIRED,
            ),
        ],
        regions=[
            RegionConfig(
                name="gdp_replay",
                buffers=[
                    RegionBuffer(
                        layer_id=LayerId(0),
                        buffer=BufferConfig(role=DataRole("replay"), size=4096),
                    )
                ],
                allocation_unit=RegionAllocationUnit.REQUEST,
                reuse_policy=ReusePolicy.PRIVATE,
                fixed_slot_count=None,
            )
        ],
        constraints=[],
        max_util_for_resume=1.0,
        commit_min_snapshot=True,
    )
    full_and_swa_cfg = KVCacheManagerConfigPy(
        tokens_per_block=32,
        cache_tiers=[GpuCacheTierConfig(quota=gib2)],
        layers=[
            AttentionLayerConfig(
                layer_id=LayerId(0),
                buffers=[BufferConfig(role=DataRole("key"), size=4096)],
                sliding_window_size=None,
                num_sink_tokens=0,
                reuse_policy=ReusePolicy.REQUIRED,
            ),
            AttentionLayerConfig(
                layer_id=LayerId(1),
                buffers=[BufferConfig(role=DataRole("key"), size=4096)],
                sliding_window_size=128,
                num_sink_tokens=0,
                reuse_policy=ReusePolicy.REQUIRED,
            ),
        ],
        regions=[],
        constraints=[],
        max_util_for_resume=1.0,
        commit_min_snapshot=False,
    )

    for cfg_case, rank0_slots, peer_slots, should_pass in (
        (base_cfg, 135, 135, True),
        (base_cfg, 135, 136, False),
        (ssm_region_cfg, (135, 135), (135, 135), True),
        (ssm_region_cfg, (135, 135), (135, 136), False),
        (full_and_swa_cfg, (135, 128), (135, 128), True),
        (full_and_swa_cfg, (135, 128), (135, 127), False),
    ):
        dist_cand = _StrictDist(2)
        monkeypatch.setattr(kv_mod.Distributed, "get", classmethod(lambda cls, _m: dist_cand))

        def _check_cand(rank: int, cfg_c=cfg_case, r0_s=rank0_slots, p_s=peer_slots):
            mgr = object.__new__(KVCacheManagerV2)
            mgr.mapping = Mapping(world_size=2, tp_size=2, rank=rank)
            mgr._get_external_cache_bytes = lambda _c: 0
            cand = _StubCandidate(2050 << 20, r0_s if rank == 0 else p_s)
            return mgr._verify_unpublished_candidate_across_ranks(
                cand,
                cfg_c,
                pool_byte_limit=(2050 << 20) if rank == 0 else (2072 << 20),
                strict_slot_match=True,
                mapping=mgr.mapping,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(_check_cand, 0)
            f1 = pool.submit(_check_cand, 1)
            e0, e1 = f0.result(), f1.result()
        if should_pass:
            assert e0 is None and e1 is None
        else:
            assert isinstance(e0, ValueError) and isinstance(e1, ValueError)
            assert "mismatched per-lifecycle slot counts" in str(e0)

    # 3. Zero-reservation peer with finite byte cap (13.5 MiB) and 14 MiB native warmup minimum
    #    must fail on every rank when enforce_byte_cap=True; unset cap (sys.maxsize) stays allowed.
    monkeypatch.setattr(kv_mod, "_gpu_alloc_granularity", lambda _q: 2 << 20)
    monkeypatch.setattr(
        kv_mod, "_min_native_gpu_bytes", lambda _cfg, _g, num_locality_domains=1: 14 << 20
    )
    dist_zero_res = _StrictDist(2)
    monkeypatch.setattr(kv_mod.Distributed, "get", classmethod(lambda cls, _m: dist_zero_res))

    def _run_zero_res_peer(rank: int) -> None:
        mgr = object.__new__(KVCacheManagerV2)
        mgr.mapping = Mapping(world_size=2, pp_size=2, rank=rank)
        mgr._model_reserved_bytes = (22 << 20) if rank == 0 else 0
        mgr._independent_draft_layers = lambda: set()
        mgr._minimum_live_gpu_quota = lambda: 8 << 20
        mgr._max_tokens_for_gpu_quota = lambda q, _u: float(q // 4096)
        mgr._gpu_quota_for_max_tokens = lambda t, _u: int(t) * 4096
        limit = (20 << 20) if rank == 0 else ((13 << 20) + (512 << 10))
        cfg = replace(base_cfg, cache_tiers=[GpuCacheTierConfig(quota=12 << 20)])
        mgr._enforce_model_reserved_gpu_budget(
            cfg,
            12 << 20,
            gpu_byte_limit=limit,
            max_util_for_resume=1.0,
            enable_locality_domains=False,
            mapping=mgr.mapping,
            enforce_byte_cap=True,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        z0 = pool.submit(_run_zero_res_peer, 0)
        z1 = pool.submit(_run_zero_res_peer, 1)
        with pytest.raises(RuntimeError, match="failed on another rank"):
            z0.result()
        with pytest.raises(ValueError, match="below the native pool minimum"):
            z1.result()

    # Unset cap (sys.maxsize) on zero-reservation peer does not falsely reject.
    mgr_uncapped = object.__new__(KVCacheManagerV2)
    mgr_uncapped.mapping = Mapping(world_size=1, tp_size=1, rank=0)
    mgr_uncapped._model_reserved_bytes = 0
    mgr_uncapped._independent_draft_layers = lambda: set()
    mgr_uncapped._minimum_live_gpu_quota = lambda: 8 << 20
    cfg_uncapped = replace(base_cfg, cache_tiers=[GpuCacheTierConfig(quota=12 << 20)])
    cfg_u_out, q_u_out = mgr_uncapped._enforce_model_reserved_gpu_budget(
        cfg_uncapped,
        12 << 20,
        gpu_byte_limit=sys.maxsize,
        max_util_for_resume=1.0,
        enable_locality_domains=False,
        mapping=mgr_uncapped.mapping,
        enforce_byte_cap=True,
    )
    assert cfg_u_out.cache_tiers[0].quota == 12 << 20 and q_u_out == 12 << 20

    # 4. Separate target + draft GPU budget alignment:
    #    - Draft with enforce_gpu_byte_cap floors unaligned 16.0 MiB + 512 B request to 16 MiB
    #      under 17.04 MiB cap and leaves an aligned 18 MiB limit unchanged.
    #    - _split_kv_cache_budget_for_draft rounds the draft share up to one allocation grain
    #      for byte-capped target classes, charges the difference to the target, and raises
    #      ResourceError if the target share falls below its fixed cost.
    draft_align_mgr = object.__new__(KVCacheManagerV2)
    draft_align_mgr._model_reserved_bytes = 0
    draft_cap = 17_864_560
    assert (
        draft_align_mgr._align_reserved_gpu_quota(
            16_777_736,
            draft_cap,
            enable_locality_domains=False,
            enforce_byte_cap=True,
        )
        == 16 << 20
    )
    assert (
        draft_align_mgr._align_reserved_gpu_quota(
            18 << 20,
            18 << 20,
            enable_locality_domains=False,
            enforce_byte_cap=True,
        )
        == 18 << 20
    )

    class _ReservedTargetStub(KVCacheManagerV2):
        def _get_reserved_device_bytes(self) -> int:
            return 22 << 20

    total_budget = (2068 << 20) + (512 << 10)
    target_cost = util_mod.CacheCost(slope=990, intercept=100 << 20)
    draft_cost = util_mod.CacheCost(slope=10, intercept=0)

    def _make_split_creator(mgr_cls: type, t_cost, d_cost):
        creator = object.__new__(util_mod.KvCacheCreator)
        creator._mapping = Mapping(world_size=1, tp_size=1, rank=0)
        creator._max_beam_width = 1
        creator._max_batch_size = 464
        creator._is_disagg = False
        creator._kv_cache_manager_cls = mgr_cls
        creator._kv_cache_config = KvCacheConfig(max_gpu_total_bytes=total_budget)
        creator._get_target_and_draft_cache_costs = lambda *_a, **_kw: (t_cost, d_cost)
        return creator

    # Capped target class aligns draft share up to 2 MiB granularity and pays the difference.
    uncapped_t, uncapped_d = _make_split_creator(
        KVCacheManagerV2, target_cost, draft_cost
    )._split_kv_cache_budget_for_draft("max_gpu_total_bytes")
    assert uncapped_d is not None
    assert uncapped_d.max_gpu_total_bytes % (2 << 20) != 0

    capped_t, capped_d = _make_split_creator(
        _ReservedTargetStub, target_cost, draft_cost
    )._split_kv_cache_budget_for_draft("max_gpu_total_bytes")
    assert capped_d is not None
    expected_draft = ((uncapped_d.max_gpu_total_bytes + (2 << 20) - 1) // (2 << 20)) * (2 << 20)
    assert capped_d.max_gpu_total_bytes == expected_draft
    assert capped_t.max_gpu_total_bytes == total_budget - expected_draft
    assert capped_t.max_gpu_total_bytes < uncapped_t.max_gpu_total_bytes

    # If rounding the draft up pushes target below its fixed intercept cost, ResourceError fires.
    tight_total = (100 << 20) + (1 << 20) + (512 << 10)
    tight_target = util_mod.CacheCost(slope=1, intercept=100 << 20)
    tight_draft = util_mod.CacheCost(slope=1, intercept=0)
    tight_creator = _make_split_creator(_ReservedTargetStub, tight_target, tight_draft)
    tight_creator._kv_cache_config = KvCacheConfig(max_gpu_total_bytes=tight_total)
    with pytest.raises(util_mod.ResourceError, match="aligning the draft GPU budget"):
        tight_creator._split_kv_cache_budget_for_draft("max_gpu_total_bytes")


@pytest.mark.cpu_only
def test_k31_pp_overlap_hook_accepts_byte_capped_kv_cache_manager_v2_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep KVCacheManagerV2._allocate_cache_pools compatible with K3.1 PP overlap hooks."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        pp_runtime,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv_mod
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    for attr in (
        "_allocate_cache_pools",
        "_report_unstarted_donation",
        "_build_manager_config",
        "_lay_out_regions",
        "context_reuse_claim_limit",
        "prepare_context_cache",
        "_context_reuse_tokens",
    ):
        if hasattr(KVCacheManagerV2, attr):
            monkeypatch.setattr(KVCacheManagerV2, attr, getattr(KVCacheManagerV2, attr))
    monkeypatch.setattr(KVCacheManagerV2, "_k31_pp_pool_align_patched", False, raising=False)
    monkeypatch.setattr(pp_runtime, "_PP_RUNTIME_CFG", dict(pp_runtime._PP_RUNTIME_CFG))
    monkeypatch.setenv("TRTLLM_K31_PP_PIPELINE_OVERLAP", "1")
    monkeypatch.setattr(kv_mod, "_gpu_alloc_granularity", lambda _q: 2 << 20)

    recorded: list[tuple[bool, int | None, int]] = []
    shutdown_flags: list[bool] = []

    def _recording_alloc(
        self,
        config,
        *,
        event_manager,
        cold_page_codec,
        max_gpu_total_bytes=None,
    ):
        quota = int(config.cache_tiers[0].quota)
        recorded.append(
            (
                bool(getattr(self, "_enforce_gpu_byte_limit", False)),
                max_gpu_total_bytes,
                quota,
            )
        )
        rounded_quota = quota + (2 << 20)
        cand = SimpleNamespace(
            get_quota=lambda _lvl, rq=rounded_quota: rq,
            num_locality_domains=1,
            pool_group_descs=[],
            buffer_grouping=[],
            clamp_max_seq_len_for_mem=lambda _bs, ub: ub,
            shutdown=lambda: shutdown_flags.append(True),
        )
        return cand

    monkeypatch.setattr(KVCacheManagerV2, "_allocate_cache_pools", _recording_alloc)
    monkeypatch.setattr(kv_mod, "IndexMapper", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(KVCacheManagerV2, "_prepare_page_table_tensor", lambda self, _cap: None)
    monkeypatch.setattr(KVCacheManagerV2, "_log_kv_cache_pool_lifecycle_mapping", lambda self: None)
    monkeypatch.setattr(KVCacheManagerV2, "_reserve_guard_page", lambda self: None)
    pp_runtime.install_pp_disagg_pipeline_overlap_hooks()
    assert KVCacheManagerV2._allocate_cache_pools.__name__ == "_k31_allocate_cache_pools"

    class _ReservedMgr(KVCacheManagerV2):
        def _get_reserved_device_bytes(self) -> int:
            return 1 << 20

    cfg = KvCacheConfig(
        max_tokens=128,
        max_gpu_total_bytes=16 << 20,
        host_cache_size=0,
        enable_block_reuse=False,
    )
    mgr_reserved = _ReservedMgr(
        cfg,
        CacheTypeCpp.SELF,
        num_layers=1,
        num_kv_heads=1,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=64,
        max_batch_size=2,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        execution_stream=object(),
    )
    mgr_capped = KVCacheManagerV2(
        cfg,
        CacheTypeCpp.SELF,
        num_layers=1,
        num_kv_heads=1,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=64,
        max_batch_size=2,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        execution_stream=object(),
        enforce_gpu_byte_cap=True,
    )
    assert mgr_reserved._enforce_gpu_byte_limit is True
    assert mgr_capped._enforce_gpu_byte_limit is True
    assert len(recorded) == 2
    assert recorded[0][0] is True and recorded[0][1] == (15 << 20)
    assert recorded[1][0] is True and recorded[1][1] == (16 << 20)
    # Reserving manager publishes the rounded pool quota; zero-reservation manager keeps requested quota.
    assert mgr_reserved.kv_cache_manager_py_config.cache_tiers[0].quota == recorded[0][2] + (
        2 << 20
    )
    assert mgr_capped.kv_cache_manager_py_config.cache_tiers[0].quota == recorded[1][2]

    # If _verify_unpublished_candidate_across_ranks raises, candidate.shutdown() must run.
    class _FailingVerifyMgr(_ReservedMgr):
        def _enforce_model_reserved_gpu_budget(self, config, quota, **kwargs):
            self._pending_candidate_verify_mode = 2
            return config, quota

        def _verify_unpublished_candidate_across_ranks(self, *args, **kwargs):
            raise RuntimeError("boom during pre-publish check")

    monkeypatch.setattr(kv_mod, "_sync_kv_cache_manager_init_status", lambda s, _m: s)
    monkeypatch.setattr(
        kv_mod.KVCacheManagerV2,
        "_sync_gpu_quota_across_ranks",
        lambda self, q, _u: q,
    )
    monkeypatch.setattr(kv_mod, "_raise_on_every_rank", lambda err, _m, _ctx: None)
    with pytest.raises(RuntimeError, match="boom during pre-publish check"):
        _FailingVerifyMgr(
            cfg,
            CacheTypeCpp.SELF,
            num_layers=1,
            num_kv_heads=1,
            head_dim=64,
            tokens_per_block=32,
            max_seq_len=64,
            max_batch_size=2,
            mapping=Mapping(world_size=2, tp_size=2, rank=0),
            execution_stream=object(),
        )
    assert shutdown_flags == [True]


@pytest.mark.cpu_only
def test_min_native_gpu_bytes_tie_break_is_order_independent() -> None:
    """Ensure P-05 equal-size dense/sparse buffer tie-breaks match C++ sorted key order."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import _min_native_gpu_bytes
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        AttentionLayerConfig,
        BufferConfig,
        DataRole,
        GpuCacheTierConfig,
        LayerId,
        ReusePolicy,
    )
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        KVCacheManagerConfig as KVCacheManagerConfigPy,
    )

    dense_buf = BufferConfig(role=DataRole("k_dense"), size=4096, is_sparse=False)
    sparse_buf = BufferConfig(role=DataRole("k_sparse"), size=4096, is_sparse=True)

    def _cfg(order_a: list[BufferConfig], order_b: list[BufferConfig]) -> KVCacheManagerConfigPy:
        return KVCacheManagerConfigPy(
            tokens_per_block=32,
            cache_tiers=[GpuCacheTierConfig(quota=16 << 20)],
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(0),
                    buffers=order_a,
                    sliding_window_size=32,
                    num_sink_tokens=0,
                    reuse_policy=ReusePolicy.REQUIRED,
                ),
                AttentionLayerConfig(
                    layer_id=LayerId(1),
                    buffers=order_b,
                    sliding_window_size=64,
                    num_sink_tokens=0,
                    reuse_policy=ReusePolicy.REQUIRED,
                ),
            ],
            regions=[],
            constraints=[],
            max_util_for_resume=1.0,
            commit_min_snapshot=False,
        )

    gran = 2 << 20
    # Reversed buffer declaration order across the two lifecycles must still coalesce identically.
    bytes_same = _min_native_gpu_bytes(_cfg([dense_buf, sparse_buf], [dense_buf, sparse_buf]), gran)
    bytes_rev = _min_native_gpu_bytes(_cfg([dense_buf, sparse_buf], [sparse_buf, dense_buf]), gran)
    assert bytes_same == gran
    assert bytes_rev == bytes_same
