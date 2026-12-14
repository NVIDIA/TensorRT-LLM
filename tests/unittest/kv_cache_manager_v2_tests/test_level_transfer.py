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
"""Python binding tests for multi-level page movement, eviction overrides, and incoming pages."""

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    CacheLevelConfig,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    KVCacheManager,
    KVCacheManagerConfig,
    LogicError,
    ReuseScope,
    _introspection,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TOKENS_PER_BLOCK = 4
PAGE_BYTES = 1 << 20
LOW_PAGE_BYTES = 2 * PAGE_BYTES  # native test codec pads a low page to twice the level-0 page
LOCKED, HELD = 0, 1


@pytest.fixture(scope="module", autouse=True)
def initialize_cuda_context() -> None:
    torch.empty(1, device="cuda")


def _manager(tiers, levels, layers=None) -> KVCacheManager:
    if layers is None:
        layers = [
            AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=PAGE_BYTES)])
        ]
    config = KVCacheManagerConfig(
        tokens_per_block=TOKENS_PER_BLOCK,
        cache_tiers=tiers,
        levels=levels,
        layers=layers,
        max_util_for_resume=1.0,
    )
    sizes = {index: 2 * int(layer.buffers[0].size) for index, layer in enumerate(layers)}
    return KVCacheManager(
        config, cold_page_codec=_introspection.create_test_padding_cold_page_codec(sizes)
    )


def _close(manager, *caches) -> None:
    for cache in caches:
        try:
            if cache is not None:
                cache.close()
        except Exception:
            pass
    manager.clear_reusable_blocks()
    manager.shutdown()


def _committed(manager, stream, prompt, reuse=False):
    cache = manager.create_kv_cache(ReuseScope() if reuse else None, [])
    assert cache.resume(stream.cuda_stream) and cache.resize(len(prompt))
    cache.commit(prompt)
    return cache


def _tree(manager, prompt, group=0, detailed=False) -> tuple:
    matched = int(manager.probe_reuse(ReuseScope(), prompt))
    cache = manager.create_kv_cache(ReuseScope(), prompt)
    try:
        info = (
            _introspection.get_page_info_detailed(cache, group)
            if detailed
            else cache.get_page_info(group)
        )
    finally:
        cache.close()
    blocks = -(-matched // TOKENS_PER_BLOCK)
    return matched, {name: np.asarray(values)[:blocks] for name, values in info.items()}


def _four():
    """gpu.hi, gpu.lo, host.hi, host.lo."""
    return [
        GpuCacheTierConfig(quota=8 << 20),
        GpuCacheTierConfig(quota=8 << 20),
        HostCacheTierConfig(quota=8 << 20),
        HostCacheTierConfig(quota=16 << 20),
    ]


def test_transfer_results_page_info_and_introspection_counters() -> None:
    levels = [
        CacheLevelConfig(evict=[2], transfer=[1, 3]),
        CacheLevelConfig(codec_index=0, evict=[3]),
        CacheLevelConfig(restore=[0]),
        CacheLevelConfig(codec_index=0, restore=[1]),
    ]
    manager = _manager(_four(), levels)
    stream = torch.cuda.Stream()
    cache = None
    try:
        prompt = list(range(4 * TOKENS_PER_BLOCK))
        cache = _committed(manager, stream, prompt)
        assert manager.transfer_blocks([cache], [[0, 1, 9]], 1) == [([0, 1], False)]
        assert manager.transfer_blocks([cache], [[0]], 1) == [([], False)]

        # Public get_page_info returns exactly the 5 production fields.
        info = cache.get_page_info(0)
        assert set(info) == {"level", "slot", "num_lockers", "committed", "restore_level"}
        assert info["level"].dtype == np.int8 and info["level"].tolist() == [1, 1, 0, 0]
        assert info["restore_level"].tolist() == [1, 1, 0, 0]
        assert info["committed"].all()
        assert info["slot"][0] == cache.get_level_page_indices(1, 0)[0]
        assert list(cache.get_base_page_indices(0))[:2] == [-1, -1]

        # Detailed diagnostic fields remain available through _introspection.
        detailed = _introspection.get_page_info_detailed(cache, 0)
        assert detailed["status"].tolist() == [LOCKED] * 4 and detailed["full"].all()
        assert detailed["bytes"].tolist() == [
            LOW_PAGE_BYTES,
            LOW_PAGE_BYTES,
            PAGE_BYTES,
            PAGE_BYTES,
        ]

        # Disallowed transfers move nothing and do not request retry.
        assert manager.transfer_blocks([cache], [[2]], 2) == [([], False)]
        assert manager.transfer_blocks([cache], [[2]], 3) == [([], False)]
        assert manager.transfer_blocks([cache], [[0]], 0) == [([], False)]
        with pytest.raises(ValueError):
            manager.transfer_blocks([cache], [[1, 0]], 1)
        with pytest.raises(IndexError):
            manager.transfer_blocks([cache], [[0]], 9)

        cache.suspend()
        assert manager.transfer_blocks([cache], [[2, 3]], 3) == [([2, 3], False)]
        detailed = _introspection.get_page_info_detailed(cache, 0)
        assert (
            detailed["level"].tolist() == [1, 1, 3, 3] and detailed["status"].tolist() == [HELD] * 4
        )
        assert detailed["restore_level"].tolist() == [1, 1, 1, 1]

        counters = _introspection.get_level_counters(manager)
        assert sorted(counters["moved"]) == [(0, 1, 0, "ALGORITHM", 2), (0, 3, 0, "ALGORITHM", 2)]
        assert counters["dropped"] == []
        assert _introspection.get_conversion_pages(manager, 0)["ENCODE"] == 4
        assert _introspection.get_device_level_moves(manager) == (2, 0)

        cache.close()
        cache = None
        assert _tree(manager, prompt)[1]["level"].tolist() == [1, 1, 3, 3]
    finally:
        _close(manager, cache)


def test_fallthrough_past_full_gpu_lo_and_retry_flag() -> None:
    tiers = [
        GpuCacheTierConfig(quota=8 << 20),
        GpuCacheTierConfig(quota=2 * LOW_PAGE_BYTES),
        HostCacheTierConfig(quota=64 << 20),
    ]
    levels = [
        CacheLevelConfig(evict=[1], transfer=[1]),
        CacheLevelConfig(codec_index=0, evict=[2], restore=[0]),
        CacheLevelConfig(codec_index=0, restore=[1, 0]),
    ]
    manager = _manager(tiers, levels)
    stream = torch.cuda.Stream()
    reader = filler = None
    try:
        reader = _committed(manager, stream, list(range(1000, 1000 + 2 * TOKENS_PER_BLOCK)))
        assert manager.transfer_blocks([reader], [[0, 1]], 1) == [([0, 1], False)]
        prompt = list(range(4 * TOKENS_PER_BLOCK))
        _committed(manager, stream, prompt).close()
        filler = manager.create_kv_cache(None, [])
        assert filler.resume(stream.cuda_stream) and filler.resize(8 * TOKENS_PER_BLOCK)
        moved = {
            (src, dst, cause): pages
            for src, dst, _, cause, pages in _introspection.get_level_counters(manager)["moved"]
        }
        assert moved.get((0, 2, "FALL_THROUGH"), 0) == 4, moved
        assert (0, 2, "PRESSURE") not in moved and moved.get((0, 1, "PRESSURE"), 0) == 0, moved
        assert _introspection.get_conversion_pages(manager)["ENCODE"] == 2 + 4
        assert _tree(manager, prompt)[1]["level"].tolist() == [2] * 4
    finally:
        _close(manager, reader, filler)


def test_marked_pages_go_to_alternate_eviction_target() -> None:
    host_hi, host_lo = 1, 2
    tiers = [
        GpuCacheTierConfig(quota=8 << 20),
        HostCacheTierConfig(quota=8 << 20),
        HostCacheTierConfig(quota=16 << 20),
    ]
    levels = [
        CacheLevelConfig(evict=[host_lo, host_hi]),
        CacheLevelConfig(restore=[0]),
        CacheLevelConfig(codec_index=0, restore=[0]),
    ]
    manager = _manager(tiers, levels)
    stream = torch.cuda.Stream()
    first = second = None
    try:
        prompt = list(range(4 * TOKENS_PER_BLOCK))
        first = _committed(manager, stream, prompt)
        assert first.set_block_eviction_target([0, 3, 9], host_hi) == 2
        assert first.set_block_eviction_target([0, 3], host_hi) == 0
        assert _introspection.get_page_info_detailed(first, 0)["pressure_target"].tolist() == [
            host_hi,
            -1,
            -1,
            host_hi,
        ]
        with pytest.raises(IndexError):
            first.set_block_eviction_target([0], 9)
        with pytest.raises(ValueError, match="no pressure entry into cache level 0"):
            first.set_block_eviction_target([0], 0)
        first.suspend()
        second = manager.create_kv_cache(None, [])
        assert second.resume(stream.cuda_stream) and second.resize(8 * TOKENS_PER_BLOCK)
        detailed = _introspection.get_page_info_detailed(first, 0)
        assert detailed["level"].tolist() == [host_hi, host_lo, host_lo, host_hi]
        assert detailed["bytes"].tolist() == [
            PAGE_BYTES,
            LOW_PAGE_BYTES,
            LOW_PAGE_BYTES,
            PAGE_BYTES,
        ]
        assert sorted(_introspection.get_level_counters(manager)["moved"]) == [
            (0, host_hi, 0, "PRESSURE", 2),
            (0, host_lo, 0, "PRESSURE", 2),
        ]
        second.close()
        second = None
        assert first.resume(stream.cuda_stream)
        assert _introspection.get_conversion_pages(manager, 0)["DECODE"] == 4
        first.close()
        first = None
        assert manager.set_matched_reuse_eviction_target(ReuseScope(), prompt, None) == 2
        assert _tree(manager, prompt, detailed=True)[1]["pressure_target"].tolist() == [-1] * 4
    finally:
        _close(manager, first, second)


def test_incoming_pages_reserved_and_beam_expansion_refused() -> None:
    tiers = [GpuCacheTierConfig(quota=8 << 20), GpuCacheTierConfig(quota=8 << 20)]
    levels = [CacheLevelConfig(transfer=[1]), CacheLevelConfig(codec_index=0)]
    manager = _manager(tiers, levels)
    stream = torch.cuda.Stream()
    cache = manager.create_kv_cache(None, [])
    try:
        prompt = list(range(100, 100 + 5 * TOKENS_PER_BLOCK))
        assert cache.resume(stream.cuda_stream)
        assert cache.resize_with_incoming_blocks(len(prompt), len(prompt), [[1, 2, 3]], 1) is True
        levels_out = [0, 1, 1, 1, 0]
        info = cache.get_page_info(0)
        assert info["level"].tolist() == levels_out and not info["committed"].any()
        in_place = list(cache.get_level_page_indices(1, 0))
        assert [slot >= 0 for slot in cache.get_base_page_indices(0)] == [
            lv == 0 for lv in levels_out
        ]
        assert [slot >= 0 for slot in in_place] == [lv == 1 for lv in levels_out]

        # Beam expansion before commit must be rejected cleanly.
        with pytest.raises(LogicError):
            cache.beam_width = 2

        base, nbytes = manager.get_level_pool(1, 0)
        contents = {}
        for block in (1, 2, 3):
            page = convert_to_torch_tensor(
                TensorWrapper(
                    int(base) + in_place[block] * int(nbytes), torch.int64, [int(nbytes) // 8]
                )
            )
            contents[block] = (page, torch.full_like(page, block + 1))
            page.copy_(contents[block][1])
        torch.cuda.synchronize()
        cache.suspend()
        assert cache.resume(stream.cuda_stream)
        cache.commit(prompt)
        info = cache.get_page_info(0)
        assert info["level"].tolist() == levels_out and info["committed"].all()
        assert list(cache.get_level_page_indices(1, 0)) == in_place
        assert all(torch.equal(page, expected) for page, expected in contents.values())
        assert _introspection.get_level_counters(manager)["moved"] == []
    finally:
        _close(manager, cache)
