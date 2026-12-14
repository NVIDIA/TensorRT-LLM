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
"""Python bindings for declarative multi-level cache configuration and planning."""

import dataclasses

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    CacheLevelConfig,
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


def _gpu_host():
    return [GpuCacheTierConfig(quota=8 << 20), HostCacheTierConfig(quota=8 << 20)]


def _four():
    """gpu.hi, gpu.lo, host.hi, host.lo."""
    return [
        GpuCacheTierConfig(quota=8 << 20),
        GpuCacheTierConfig(quota=8 << 20),
        HostCacheTierConfig(quota=8 << 20),
        HostCacheTierConfig(quota=16 << 20),
    ]


def _config(tiers, levels=None, layers=None) -> KVCacheManagerConfig:
    if layers is None:
        layers = [
            AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=PAGE_BYTES)])
        ]
    kwargs = {"levels": levels} if levels is not None else {}
    return KVCacheManagerConfig(
        tokens_per_block=TOKENS_PER_BLOCK,
        cache_tiers=tiers,
        layers=layers,
        max_util_for_resume=1.0,
        **kwargs,
    )


def test_config_levels_default_empty_and_survive_replace() -> None:
    config = _config(_gpu_host())
    assert list(config.levels) == []

    levels = [
        CacheLevelConfig(evict=[1], transfer=[1]),
        CacheLevelConfig(restore=[0]),
    ]
    config = _config(_gpu_host(), levels)
    replaced = dataclasses.replace(config, layers=config.layers)
    assert list(replaced.levels) == levels


def test_invalid_level_configs_raise_value_error() -> None:
    with pytest.raises(ValueError, match="one entry per cache tier"):
        _config(_gpu_host(), [CacheLevelConfig()])
    with pytest.raises(ValueError, match="native format"):
        _config(_gpu_host(), [CacheLevelConfig(codec_index=0), CacheLevelConfig(restore=[0])])
    with pytest.raises(ValueError, match="codec_index"):
        _config(
            _gpu_host(),
            [CacheLevelConfig(evict=[1]), CacheLevelConfig(codec_index=-1, restore=[0])],
        )
    with pytest.raises(ValueError, match="deeper level"):
        _config(_gpu_host(), [CacheLevelConfig(), CacheLevelConfig(evict=[0], restore=[0])])
    with pytest.raises(ValueError, match="has no restore destination"):
        _config(_gpu_host(), [CacheLevelConfig(evict=[1]), CacheLevelConfig(codec_index=0)])
    with pytest.raises(ValueError, match="no incoming evict or transfer"):
        _config(
            _four(),
            [
                CacheLevelConfig(evict=[2]),
                CacheLevelConfig(codec_index=0, evict=[3]),
                CacheLevelConfig(restore=[0]),
                CacheLevelConfig(codec_index=0, restore=[1]),
            ],
        )
    with pytest.raises(ValueError, match="cannot skip"):
        _config(
            _gpu_host(),
            [CacheLevelConfig(evict=[1], skip_groups=[0]), CacheLevelConfig(restore=[0])],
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
    levels = [
        CacheLevelConfig(evict=[1, 2], transfer=[1]),
        CacheLevelConfig(codec_index=0, evict=[3], skip_groups=[1]),
        CacheLevelConfig(restore=[0], skip_groups=[0]),
        CacheLevelConfig(codec_index=0, restore=[1], skip_groups=[1]),
    ]
    cfg = _config(_four(), levels, layers=layers)
    planned = plan_layer_groups(cfg)
    assert len(planned) == 2
    assert planned[0].read_in_place is True and planned[0].full_history is True
    assert planned[0].native_page_bytes == PAGE_BYTES
    assert planned[1].read_in_place is False and planned[1].full_history is False
    assert planned[1].native_page_bytes == 2 * PAGE_BYTES

    # Reject passing both cold_page_codec and cold_page_codecs.
    c0 = _introspection.create_test_padding_cold_page_codec({0: 2 * PAGE_BYTES, 1: 4 * PAGE_BYTES})
    c1 = _introspection.create_test_padding_cold_page_codec({0: 2 * PAGE_BYTES, 1: 4 * PAGE_BYTES})
    with pytest.raises(ValueError, match="not both"):
        KVCacheManager(cfg, cold_page_codec=c0, cold_page_codecs=[c1])

    # Multi-codec 3-way GPU config (native + codec 0 + codec 1) with cascading kTranscode 0 -> 1 -> 2.
    tiers3 = [
        GpuCacheTierConfig(quota=8 << 20),
        GpuCacheTierConfig(quota=8 << 20),
        GpuCacheTierConfig(quota=8 << 20),
    ]
    levels3 = [
        CacheLevelConfig(transfer=[1]),
        CacheLevelConfig(codec_index=0, transfer=[2]),
        CacheLevelConfig(codec_index=1),
    ]
    cfg3 = _config(tiers3, levels3)
    codec_a = _introspection.create_test_padding_cold_page_codec({0: 2 * PAGE_BYTES})
    codec_b = _introspection.create_test_padding_cold_page_codec({0: 2 * PAGE_BYTES})
    manager = KVCacheManager(cfg3, cold_page_codecs=[codec_a, codec_b])
    try:
        base1, bytes1 = manager.get_level_pool(1, 0)
        base2, bytes2 = manager.get_level_pool(2, 0)
        assert base1 != 0 and base2 != 0 and base1 != base2
        assert bytes1 == 2 * PAGE_BYTES and bytes2 == 2 * PAGE_BYTES
        # Negative index raises IndexError cleanly (never terminates).
        with pytest.raises(IndexError):
            manager.get_level_pool(-1, 0)
        with pytest.raises(IndexError):
            _introspection.get_conversion_pages(manager, -1)
    finally:
        manager.shutdown()
