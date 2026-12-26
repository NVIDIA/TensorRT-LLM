# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python bindings for declarative multi-level attributes directly on CacheTierConfig."""

import dataclasses

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    KVCacheManager,
    KVCacheManagerConfig,
    _introspection,
    plan_layer_groups,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TOKENS_PER_BLOCK = 4
PAGE_BYTES = 1 << 20


@pytest.fixture(scope="module", autouse=True)
def initialize_cuda_context() -> None:
    torch.empty(1, device="cuda")


def _config(tiers, layers=None) -> KVCacheManagerConfig:
    if layers is None:
        layers = [
            AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=PAGE_BYTES)])
        ]
    return KVCacheManagerConfig(
        tokens_per_block=TOKENS_PER_BLOCK,
        cache_tiers=tiers,
        layers=layers,
        max_util_for_resume=1.0,
    )


def test_tier_level_fields_default_empty_and_survive_replace() -> None:
    t0 = GpuCacheTierConfig(quota=8 << 20)
    assert t0.codec_index is None and list(t0.evict) == [] and list(t0.transfer) == []
    tiers = [
        GpuCacheTierConfig(quota=8 << 20, evict=[1], transfer=[1]),
        HostCacheTierConfig(quota=8 << 20, restore=[0]),
    ]
    cfg = _config(tiers)
    replaced = dataclasses.replace(cfg, layers=cfg.layers)
    assert isinstance(replaced.cache_tiers[0], GpuCacheTierConfig)
    assert isinstance(replaced.cache_tiers[1], HostCacheTierConfig)
    assert list(replaced.cache_tiers[0].evict) == [1]
    assert list(replaced.cache_tiers[1].restore) == [0]


def test_invalid_tier_routes_raise_value_error() -> None:
    with pytest.raises(ValueError, match="native format"):
        _config(
            [
                GpuCacheTierConfig(quota=8 << 20, codec_index=0),
                HostCacheTierConfig(quota=8 << 20, restore=[0]),
            ]
        )
    with pytest.raises(ValueError, match="codec_index"):
        _config(
            [
                GpuCacheTierConfig(quota=8 << 20, evict=[1]),
                HostCacheTierConfig(quota=8 << 20, codec_index=-1, restore=[0]),
            ]
        )
    with pytest.raises(ValueError, match="deeper level"):
        _config(
            [
                GpuCacheTierConfig(quota=8 << 20),
                HostCacheTierConfig(quota=8 << 20, evict=[0], restore=[0]),
            ]
        )
    with pytest.raises(ValueError, match="has no restore destination"):
        _config(
            [
                GpuCacheTierConfig(quota=8 << 20, evict=[1]),
                HostCacheTierConfig(quota=8 << 20, codec_index=0),
            ]
        )
    with pytest.raises(ValueError, match="no incoming evict or transfer"):
        _config(
            [
                GpuCacheTierConfig(quota=8 << 20, evict=[2]),
                GpuCacheTierConfig(quota=8 << 20, codec_index=0, evict=[3]),
                HostCacheTierConfig(quota=8 << 20, restore=[0]),
                HostCacheTierConfig(quota=16 << 20, codec_index=0, restore=[1]),
            ]
        )
    with pytest.raises(ValueError, match="cannot skip"):
        _config(
            [
                GpuCacheTierConfig(quota=8 << 20, evict=[1], skip_groups=[0]),
                HostCacheTierConfig(quota=8 << 20, restore=[0]),
            ]
        )
    with pytest.raises(ValueError, match="max_history_slots"):
        _config(
            [
                GpuCacheTierConfig(quota=8 << 20, max_history_slots=0),
                HostCacheTierConfig(quota=8 << 20),
            ]
        )


def test_plan_layer_groups_and_multi_codec_constructor() -> None:
    layers = [
        AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=PAGE_BYTES)]),
        AttentionLayerConfig(
            layer_id=1,
            buffers=[BufferConfig(role="key", size=2 * PAGE_BYTES)],
            sliding_window_size=8,
        ),
    ]
    tiers = [
        GpuCacheTierConfig(quota=8 << 20, evict=[1, 2], transfer=[1]),
        GpuCacheTierConfig(quota=8 << 20, codec_index=0, evict=[3], skip_groups=[1]),
        HostCacheTierConfig(quota=8 << 20, restore=[0], skip_groups=[0]),
        HostCacheTierConfig(quota=16 << 20, codec_index=0, restore=[1], skip_groups=[1]),
    ]
    cfg = _config(tiers, layers=layers)
    planned = plan_layer_groups(cfg)
    assert len(planned) == 2
    assert (
        planned[0].read_in_place is True
        and planned[0].full_history is True
        and planned[0].native_page_bytes == PAGE_BYTES
    )
    assert (
        planned[1].read_in_place is False
        and planned[1].full_history is False
        and planned[1].native_page_bytes == 2 * PAGE_BYTES
    )

    c0 = _introspection.create_test_padding_cold_page_codec({0: 2 * PAGE_BYTES, 1: 4 * PAGE_BYTES})
    c1 = _introspection.create_test_padding_cold_page_codec({0: 2 * PAGE_BYTES, 1: 4 * PAGE_BYTES})
    with pytest.raises(ValueError, match="not both"):
        KVCacheManager(cfg, cold_page_codec=c0, cold_page_codecs=[c1])

    cfg3 = _config(
        [
            GpuCacheTierConfig(quota=8 << 20, transfer=[1]),
            GpuCacheTierConfig(quota=8 << 20, codec_index=0, transfer=[2]),
            GpuCacheTierConfig(quota=8 << 20, codec_index=1),
        ]
    )
    codec_a = _introspection.create_test_padding_cold_page_codec({0: 2 * PAGE_BYTES})
    codec_b = _introspection.create_test_padding_cold_page_codec({0: 2 * PAGE_BYTES})
    manager = KVCacheManager(cfg3, cold_page_codecs=[codec_a, codec_b])
    try:
        base1, bytes1 = manager.get_level_pool(1, 0)
        base2, bytes2 = manager.get_level_pool(2, 0)
        assert base1 != 0 and base2 != 0 and base1 != base2
        assert bytes1 == 2 * PAGE_BYTES and bytes2 == 2 * PAGE_BYTES
        with pytest.raises(IndexError):
            manager.get_level_pool(-1, 0)
    finally:
        manager.shutdown()
