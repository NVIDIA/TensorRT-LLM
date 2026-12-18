# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python binding tests for multi-level page movement, eviction overrides, and incoming pages."""

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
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
ENCODED_PAGE_BYTES = 2 * PAGE_BYTES
LOCKED, HELD = 0, 1


@pytest.fixture(scope="module", autouse=True)
def initialize_cuda_context() -> None:
    torch.empty(1, device="cuda")


def _manager(tiers, layers=None, **kwargs) -> KVCacheManager:
    if layers is None:
        layers = [
            AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=PAGE_BYTES)])
        ]
    config = KVCacheManagerConfig(
        tokens_per_block=TOKENS_PER_BLOCK,
        cache_tiers=tiers,
        layers=layers,
        max_util_for_resume=1.0,
        **kwargs,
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


def test_transfer_results_page_info_and_introspection_counters() -> None:
    tiers = [
        GpuCacheTierConfig(quota=8 << 20, evict=[2], transfer=[1, 3]),
        GpuCacheTierConfig(quota=8 << 20, codec_index=0, evict=[3]),
        HostCacheTierConfig(quota=8 << 20, restore=[0]),
        HostCacheTierConfig(quota=16 << 20, codec_index=0, restore=[1]),
    ]
    manager = _manager(tiers)
    stream = torch.cuda.Stream()
    cache = None
    try:
        prompt = list(range(4 * TOKENS_PER_BLOCK))
        cache = _committed(manager, stream, prompt)
        assert manager.transfer_blocks([cache], [[0, 1, 9]], 1) == [([0, 1], False)]
        assert manager.transfer_blocks(
            [cache], [[0]], 1, layer_group_ids=[0], allow_destination_eviction=False
        ) == [([], False)]

        info = cache.get_page_info(0)
        assert set(info) == {"level", "slot", "num_lockers", "committed", "restore_level"}
        assert info["level"].dtype == np.int8 and info["level"].tolist() == [1, 1, 0, 0]
        assert info["restore_level"].tolist() == [1, 1, 0, 0]
        assert info["committed"].all()
        assert info["slot"][0] == cache.get_level_page_indices(1, 0)[0]
        assert list(cache.get_base_page_indices(0))[:2] == [-1, -1]

        detailed = _introspection.get_page_info_detailed(cache, 0)
        assert detailed["status"].tolist() == [LOCKED] * 4 and detailed["full"].all()
        assert detailed["bytes"].tolist() == [
            ENCODED_PAGE_BYTES,
            ENCODED_PAGE_BYTES,
            PAGE_BYTES,
            PAGE_BYTES,
        ]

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
        assert _introspection.get_device_level_moves(manager) == (2, 0)

        cache.close()
        cache = None
        assert _tree(manager, prompt)[1]["level"].tolist() == [1, 1, 3, 3]
    finally:
        _close(manager, cache)


def test_fallthrough_past_full_encoded_gpu() -> None:
    tiers = [
        GpuCacheTierConfig(quota=8 << 20, evict=[1], transfer=[1]),
        GpuCacheTierConfig(quota=2 * ENCODED_PAGE_BYTES, codec_index=0, evict=[2], restore=[0]),
        HostCacheTierConfig(quota=64 << 20, codec_index=0, restore=[1, 0]),
    ]
    manager = _manager(tiers)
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
        assert _tree(manager, prompt)[1]["level"].tolist() == [2] * 4
    finally:
        _close(manager, reader, filler)


def test_marked_pages_go_to_alternate_eviction_target() -> None:
    native_host, encoded_host = 1, 2
    tiers = [
        GpuCacheTierConfig(quota=8 << 20, evict=[encoded_host, native_host]),
        HostCacheTierConfig(quota=8 << 20, restore=[0]),
        HostCacheTierConfig(quota=16 << 20, codec_index=0, restore=[0]),
    ]
    manager = _manager(tiers)
    stream = torch.cuda.Stream()
    first = second = None
    try:
        prompt = list(range(4 * TOKENS_PER_BLOCK))
        first = _committed(manager, stream, prompt)
        assert first.set_block_eviction_target([0, 3, 9], native_host) == 2
        assert first.set_block_eviction_target([0, 3], native_host) == 0
        assert _introspection.get_page_info_detailed(first, 0)["pressure_target"].tolist() == [
            native_host,
            -1,
            -1,
            native_host,
        ]
        with pytest.raises(IndexError):
            first.set_block_eviction_target([0], 9)
        with pytest.raises(ValueError, match="no pressure entry into cache level 0"):
            first.set_block_eviction_target([0], 0)
        first.suspend()
        second = manager.create_kv_cache(None, [])
        assert second.resume(stream.cuda_stream) and second.resize(8 * TOKENS_PER_BLOCK)
        detailed = _introspection.get_page_info_detailed(first, 0)
        assert detailed["level"].tolist() == [native_host, encoded_host, encoded_host, native_host]
        assert detailed["bytes"].tolist() == [
            PAGE_BYTES,
            ENCODED_PAGE_BYTES,
            ENCODED_PAGE_BYTES,
            PAGE_BYTES,
        ]
        assert sorted(_introspection.get_level_counters(manager)["moved"]) == [
            (0, native_host, 0, "PRESSURE", 2),
            (0, encoded_host, 0, "PRESSURE", 2),
        ]
        second.close()
        second = None
        assert first.resume(stream.cuda_stream)
        assert first.set_block_eviction_target([0, 3], None) == 2
        assert (
            _introspection.get_page_info_detailed(first, 0)["pressure_target"].tolist() == [-1] * 4
        )
        first.close()
        first = None
    finally:
        _close(manager, first, second)


def test_partial_page_auto_routes_to_recoverable_native_host() -> None:
    """Case A: partial tail block auto-routes to recoverable host.hi without manual marking."""
    encoded_gpu, native_host = 1, 2
    tiers = [
        GpuCacheTierConfig(quota=4 * PAGE_BYTES, evict=[encoded_gpu, native_host]),
        GpuCacheTierConfig(quota=8 * ENCODED_PAGE_BYTES, codec_index=0),
        HostCacheTierConfig(quota=8 * PAGE_BYTES, restore=[0]),
    ]
    manager = _manager(tiers, enable_partial_reuse=True)
    stream = torch.cuda.Stream()
    first = second = reader = None
    try:
        # 2 full blocks + 1 partial tail block (2 tokens out of 4).
        prompt = list(range(300, 300 + 2 * TOKENS_PER_BLOCK + 2))
        first = manager.create_kv_cache(ReuseScope(), [])
        assert first.resume(stream.cuda_stream) and first.resize(len(prompt), len(prompt))
        first.commit(prompt)
        first.stop_committing()
        first.close()
        first = None

        # Force eviction out of level 0 by filling all 4 GPU slots.
        second = manager.create_kv_cache(None, [])
        assert second.resume(stream.cuda_stream) and second.resize(4 * TOKENS_PER_BLOCK)
        # Full blocks [0, 1] went to gpu.lo; partial block [2] automatically routed to host.hi (NOT gpu.lo!).
        _, tree_info = _tree(manager, prompt, detailed=True)
        assert tree_info["level"].tolist() == [encoded_gpu, encoded_gpu, native_host]
        assert tree_info["full"].tolist() == [True, True, False]
        second.close()
        second = None

        # Follow-up turn reuses full blocks in gpu.lo and copies/extends the partial tail in level 0.
        extended = prompt + [999, 1000]
        reader = manager.create_kv_cache(ReuseScope(), extended)
        assert reader.num_committed_tokens == len(prompt)
        assert reader.resume(stream.cuda_stream) and reader.resize(len(extended), len(extended))
        assert reader.get_page_info(0)["level"].tolist() == [encoded_gpu, encoded_gpu, 0]
    finally:
        _close(manager, first, second, reader)


def test_partial_page_never_quantizes_into_unrecoverable_encoded_gpu() -> None:
    """Case B: partial committed page never quantizes into unrecoverable gpu.lo."""
    tiers = [
        GpuCacheTierConfig(quota=4 * PAGE_BYTES, evict=[1]),
        GpuCacheTierConfig(quota=8 * ENCODED_PAGE_BYTES, codec_index=0),
    ]
    manager = _manager(tiers, enable_partial_reuse=True)
    stream = torch.cuda.Stream()
    first = second = reader = None
    try:
        prompt = list(range(400, 400 + 2 * TOKENS_PER_BLOCK + 2))
        first = manager.create_kv_cache(ReuseScope(), [])
        assert first.resume(stream.cuda_stream) and first.resize(len(prompt), len(prompt))
        first.commit(prompt)
        first.stop_committing()
        # Keep held (suspended) first: partial block must stay resident at level 0, never evicted to gpu.lo.
        first.suspend()
        second = manager.create_kv_cache(None, [])
        assert second.resume(stream.cuda_stream) and second.resize(3 * TOKENS_PER_BLOCK)
        assert first.get_page_info(0)["level"].tolist() == [1, 1, 0]
        second.close()
        second = None

        # Close first (DROPPABLE) and fill all 4 level-0 slots: partial page drops instead of entering gpu.lo.
        first.close()
        first = None
        second = manager.create_kv_cache(None, [])
        assert second.resume(stream.cuda_stream) and second.resize(4 * TOKENS_PER_BLOCK)
        second.close()
        second = None

        reader = manager.create_kv_cache(ReuseScope(), prompt)
        # Only the 2 full blocks remain reusable at gpu.lo; the dropped partial tail is recomputed cleanly.
        assert reader.num_committed_tokens == 2 * TOKENS_PER_BLOCK
        assert reader.resume(stream.cuda_stream) and reader.resize(len(prompt), len(prompt))
        assert reader.get_page_info(0)["level"].tolist() == [1, 1, 0]
    finally:
        _close(manager, first, second, reader)


def test_partial_page_standard_cold_page_roundtrips_via_encoded_host() -> None:
    """Case C: standard cold_page evicts partial block to host.lo and restores it to level 0."""
    tiers = [
        GpuCacheTierConfig(quota=4 * PAGE_BYTES, evict=[1]),
        HostCacheTierConfig(quota=8 * ENCODED_PAGE_BYTES, codec_index=0, restore=[0]),
    ]
    manager = _manager(tiers, enable_partial_reuse=True)
    stream = torch.cuda.Stream()
    first = second = reader = None
    try:
        prompt = list(range(500, 500 + 2 * TOKENS_PER_BLOCK + 2))
        first = manager.create_kv_cache(ReuseScope(), [])
        assert first.resume(stream.cuda_stream) and first.resize(len(prompt), len(prompt))
        first.commit(prompt)
        first.stop_committing()
        first.close()
        first = None

        second = manager.create_kv_cache(None, [])
        assert second.resume(stream.cuda_stream) and second.resize(4 * TOKENS_PER_BLOCK)
        _, tree_info = _tree(manager, prompt, detailed=True)
        assert tree_info["level"].tolist() == [1, 1, 1]
        second.close()
        second = None

        extended = prompt + [777, 778]
        reader = manager.create_kv_cache(ReuseScope(), extended)
        assert reader.num_committed_tokens == len(prompt)
        assert reader.resume(stream.cuda_stream) and reader.resize(len(extended), len(extended))
        assert reader.get_page_info(0)["level"].tolist() == [0, 0, 0]
    finally:
        _close(manager, first, second, reader)


def test_incoming_pages_reserved_and_beam_expansion_refused() -> None:
    tiers = [
        GpuCacheTierConfig(quota=8 << 20, transfer=[1]),
        GpuCacheTierConfig(quota=8 << 20, codec_index=0),
    ]
    manager = _manager(tiers, enable_partial_commit=False)
    stream = torch.cuda.Stream()
    cache = manager.create_kv_cache(None, [])
    try:
        prompt = list(range(100, 100 + 5 * TOKENS_PER_BLOCK))
        assert cache.resume(stream.cuda_stream)
        assert (
            cache.resize(len(prompt), len(prompt), incoming_blocks=[[1, 2, 3]], incoming_level=1)
            is True
        )
        levels_out = [0, 1, 1, 1, 0]
        info = cache.get_page_info(0)
        assert info["level"].tolist() == levels_out and not info["committed"].any()
        in_place = list(cache.get_level_page_indices(1, 0))
        assert [slot >= 0 for slot in cache.get_base_page_indices(0)] == [
            lv == 0 for lv in levels_out
        ]
        assert [slot >= 0 for slot in in_place] == [lv == 1 for lv in levels_out]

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
