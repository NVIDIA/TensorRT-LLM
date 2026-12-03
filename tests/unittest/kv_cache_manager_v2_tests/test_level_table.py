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
"""Bindings of the level table: precision per cache level, the conversion between two levels, eviction successors.

The last test drives four levels (GPU high, GPU low, host high, host low) with the level-mix record codec as the
low-precision codec: blocks a request keeps in FP8 come back from the host byte for byte, blocks it moved to the
low GPU level come back to that level unchanged and are never decoded.
"""

import dataclasses

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BatchDesc,
    BufferConfig,
    CacheLevel,
    CachePrecision,
    DEFAULT_BEAM_INDEX,
    GPU_LEVEL,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    HotPressurePreference,
    KVCacheDesc,
    KVCacheManager,
    KVCacheManagerConfig,
    LevelRouteConfig,
    MigrationOp,
    PageIndexMode,
    ReuseScope,
    TransitionKind,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TOKENS_PER_BLOCK = 4
PAGE_BYTES = 1 << 20
HIGH, LOW = CachePrecision.HIGH, CachePrecision.LOW


@pytest.fixture(scope="module", autouse=True)
def initialize_cuda_context() -> None:
    torch.empty(1, device="cuda")


def _config(tiers, precisions=None, routes=None) -> KVCacheManagerConfig:
    kwargs = {}
    if precisions is not None:
        kwargs["cache_tier_precisions"] = precisions
    if routes is not None:
        kwargs["level_routes"] = routes
    return KVCacheManagerConfig(
        tokens_per_block=TOKENS_PER_BLOCK,
        cache_tiers=tiers,
        layers=[
            AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=PAGE_BYTES)])
        ],
        **kwargs,
    )


def _gpu_host():
    return [GpuCacheTierConfig(quota=8 << 20), HostCacheTierConfig(quota=8 << 20)]


def test_config_fields_default_to_off_and_survive_replace() -> None:
    config = _config(_gpu_host())
    assert list(config.cache_tier_precisions) == []
    assert config.level_routes is None
    assert list(config.cache_tier_skipped_layer_groups) == []

    routes = LevelRouteConfig()
    assert routes.successor == [] and routes.transitions == []
    assert routes.hot_pressure == HotPressurePreference.KEEP_PRECISION
    # One generation rule: a cell exists only when a behaviour defines it. The two switches of the first build
    # keep their names for old callers and have one legal value each.
    assert routes.defined_cells_only is True and routes.keep_precision_falls_into_gpu_low is False
    assert LevelRouteConfig.GENERATED == -2 and LevelRouteConfig.NONE == -1
    routes = LevelRouteConfig(successor=[1, LevelRouteConfig.NONE])
    config = _config(_gpu_host(), [HIGH, HIGH], routes)
    assert list(config.cache_tier_precisions) == [HIGH, HIGH]
    assert config.level_routes.successor == [1, LevelRouteConfig.NONE]
    # dataclasses.replace() rebuilds the config from the advertised fields: both must be among them, or every
    # replace() in the Python manager would silently turn the level table off.
    config.cache_tier_skipped_layer_groups = [[], []]
    replaced = dataclasses.replace(config, layers=config.layers)
    assert list(replaced.cache_tier_precisions) == [HIGH, HIGH]
    assert replaced.level_routes == routes
    assert [list(groups) for groups in replaced.cache_tier_skipped_layer_groups] == [[], []]
    config.cache_tier_precisions = []
    config.level_routes = None
    config.validate()


def test_invalid_level_lists_are_value_errors() -> None:
    with pytest.raises(ValueError):  # one precision per tier
        _config(_gpu_host(), [HIGH])
    with pytest.raises(ValueError):  # the first level is HIGH
        _config(_gpu_host(), [LOW, LOW])
    with pytest.raises(ValueError):  # a hardware group holds one HIGH level, then one LOW level
        _config(_gpu_host() + [HostCacheTierConfig(quota=8 << 20)], [HIGH, LOW, HIGH])
    with pytest.raises(ValueError):  # routes need a precision list
        _config(_gpu_host(), None, LevelRouteConfig())
    with pytest.raises(ValueError):  # a successor is a deeper level
        _config(_gpu_host(), [HIGH, HIGH], LevelRouteConfig(successor=[0, LevelRouteConfig.NONE]))
    # "Demote first" is a statement of a method: without its pressure cell out of level 0 it is refused.
    with pytest.raises(ValueError, match="DEMOTE_FIRST without the method's cell"):
        _config(_gpu_host(), [HIGH, HIGH], LevelRouteConfig(hot_pressure=HotPressurePreference.DEMOTE_FIRST))
    # The old generation rule is gone: its two switches are refused.
    with pytest.raises(ValueError, match="defined_cells_only=False is gone"):
        _config(_gpu_host(), [HIGH, HIGH], LevelRouteConfig(defined_cells_only=False))
    with pytest.raises(ValueError, match="keep_precision_falls_into_gpu_low=True is gone"):
        _config(_gpu_host(), [HIGH, HIGH], LevelRouteConfig(keep_precision_falls_into_gpu_low=True))
    # A list with a LOW level and no cell of a method: nothing fills the level, nothing returns from it.
    with pytest.raises(ValueError, match="has no return entry"):
        _config(_gpu_host(), [HIGH, LOW])
    config = _config(_gpu_host())
    config.cache_tier_skipped_layer_groups = [[0], []]  # no layer group skips level 0
    with pytest.raises(ValueError):
        config.validate()
    # A LOW level needs a cold-page codec (the cells of cold page offloading are given).
    cold_page = LevelRouteConfig(
        transitions=[(0, 1, TransitionKind.PRESSURE), (1, 0, TransitionKind.RETURN)]
    )
    with pytest.raises(ValueError):
        KVCacheManager(_config(_gpu_host(), [HIGH, LOW], cold_page))


def test_without_a_list_the_manager_reports_the_old_behaviour() -> None:
    manager = KVCacheManager(_config(_gpu_host()))
    try:
        assert manager.has_level_table is False
        assert manager.eviction_successor(0) == 1 and manager.eviction_successor(1) is None
        assert manager.is_device_level(0) and not manager.is_device_level(1)
        assert manager.device_level_moves() == (0, 0)
        assert manager.migration_op(1, 0) == MigrationOp.ENCODE_HIGH
    finally:
        manager.shutdown()


def test_accessors_and_counters_of_a_high_host_level() -> None:
    manager = KVCacheManager(_config(_gpu_host(), [HIGH, HIGH]))
    stream = torch.cuda.Stream()
    caches = []
    try:
        assert manager.has_level_table is True
        assert manager.cache_precision(0) == HIGH and manager.cache_precision(1) == HIGH
        assert manager.is_device_level(0) and not manager.is_device_level(1)
        assert manager.migration_op(1, 0) == MigrationOp.ENCODE_HIGH
        assert manager.migration_op(0, 1) == MigrationOp.DECODE_HIGH
        assert manager.migration_op(0, 0) == MigrationOp.RAW_COPY
        assert manager.can_migrate(1, 0) and manager.can_migrate(0, 1)
        assert manager.eviction_successor(0) == 1 and manager.eviction_successor(1) is None
        with pytest.raises(IndexError):
            manager.cache_precision(2)
        assert set(manager.migration_op_pages()) == {
            "RAW_COPY",
            "ENCODE_HIGH",
            "ENCODE_LOW",
            "DECODE_HIGH",
            "DECODE_LOW",
        }
        assert sum(manager.migration_op_pages().values()) == 0

        # Three committed blocks; a second request that takes all eight hot slots pushes them to the host; a
        # third request reuses them: they come back, losslessly both ways.
        prompt = list(range(3 * TOKENS_PER_BLOCK))
        first = manager.create_kv_cache(None, [])
        caches.append(first)
        assert first.resume(stream.cuda_stream) and first.resize(len(prompt))
        first.commit(prompt)
        first.close()
        second = manager.create_kv_cache(None, [])
        caches.append(second)
        assert second.resume(stream.cuda_stream) and second.resize(8 * TOKENS_PER_BLOCK)
        assert manager.migration_op_pages()["ENCODE_HIGH"] == 3
        second.close()
        third = manager.create_kv_cache(None, prompt)
        caches.append(third)
        assert third.resume(stream.cuda_stream)
        pages = manager.migration_op_pages()
        assert pages["DECODE_HIGH"] == 3 and pages["ENCODE_LOW"] == 0 and pages["DECODE_LOW"] == 0
        assert manager.migration_op_pages(0) == pages  # one layer group
        assert manager.device_level_moves() == (0, 0)
    finally:
        for cache in caches:
            try:
                cache.close()
            except Exception:  # already closed
                pass
        manager.clear_reusable_blocks()
        manager.shutdown()


def test_a_skipped_layer_group_passes_the_second_gpu_level_by() -> None:
    """No precision list (the prototype's tiers: GPU, GPU, host): the sliding-window layer group skips the second
    GPU level. It has no slots there and its pages go from level 0 straight to the host."""

    def make(skipped):
        return KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=TOKENS_PER_BLOCK,
                cache_tiers=[
                    GpuCacheTierConfig(quota=16 << 20),
                    GpuCacheTierConfig(quota=8 << 20),
                    HostCacheTierConfig(quota=32 << 20),
                ],
                layers=[
                    AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=PAGE_BYTES)]),
                    AttentionLayerConfig(
                        layer_id=1,
                        buffers=[BufferConfig(role="key", size=2 * PAGE_BYTES)],
                        sliding_window_size=2 * TOKENS_PER_BLOCK,
                    ),
                ],
                # Level 0 always holds one request of six blocks, window pages included.
                constraints=[
                    BatchDesc(
                        kv_caches=[KVCacheDesc(capacity=6 * TOKENS_PER_BLOCK, history_length=0)]
                    )
                ],
                max_util_for_resume=1.0,
                cache_tier_skipped_layer_groups=skipped,
            )
        )

    def stats(manager, level, layer_group):
        return manager.get_storage_statistics(CacheLevel(level))[
            manager.get_life_cycle_pool_group_indices(CacheLevel(level))[layer_group]
        ]

    plain = make([])
    try:
        full, window = plain.get_layer_group_id(0), plain.get_layer_group_id(1)
        assert full != window
        plain_totals = {
            (level, group): stats(plain, level, group).total
            for level in range(3)
            for group in (full, window)
        }
        assert plain.holds_layer_group(1, window)
    finally:
        plain.shutdown()

    manager = make([[], [window], []])
    stream = torch.cuda.Stream()
    caches = []
    try:
        assert not manager.has_level_table
        assert not manager.holds_layer_group(1, window) and manager.holds_layer_group(1, full)
        assert manager.holds_layer_group(2, window)
        assert stats(manager, 1, window).total == 0
        assert stats(manager, 1, full).total > plain_totals[(1, full)]
        for level in (0, 2):
            for group in (full, window):
                assert stats(manager, level, group).total == plain_totals[(level, group)]

        # Six committed blocks: six pages of the full-attention group, the window keeps its last blocks.
        prompt = list(range(6 * TOKENS_PER_BLOCK))
        first = manager.create_kv_cache(None, [])
        caches.append(first)
        assert first.resume(stream.cuda_stream) and first.resize(len(prompt))
        first.commit(prompt)
        first.close()
        window_pages = stats(manager, 0, window).total - stats(manager, 0, window).free
        assert window_pages > 0
        # A request that needs every slot of level 0 pushes all of them out.
        second = manager.create_kv_cache(None, [])
        caches.append(second)
        blocks = stats(manager, 0, full).total
        assert second.resume(stream.cuda_stream) and second.resize(blocks * TOKENS_PER_BLOCK)
        assert stats(manager, 0, window).free < stats(manager, 0, window).total
        assert stats(manager, 1, full).total - stats(manager, 1, full).free == 6
        assert stats(manager, 1, window).total == 0
        host_window = stats(manager, 2, window)
        assert host_window.total - host_window.free == window_pages  # level 0 -> host, level 1 passed by
        assert stats(manager, 2, full).total == stats(manager, 2, full).free
        second.close()
    finally:
        for cache in caches:
            try:
                cache.close()
            except Exception:  # already closed
                pass
        manager.clear_reusable_blocks()
        manager.shutdown()


def test_four_levels_with_the_record_codec() -> None:
    from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as lm
    from tensorrt_llm.bindings import DataType

    tokens, layers, index_layers, blocks = 64, (0, 1, 2, 3, 4, 5), (0, 2, 5), 3
    key_bytes, index_bytes = tokens * 576, tokens * 132
    gpu_hi, gpu_lo, host_hi, host_lo = (CacheLevel(level) for level in range(4))
    cfg = KVCacheManagerConfig(
        tokens_per_block=tokens,
        cache_tiers=[
            GpuCacheTierConfig(quota=8 << 20),
            GpuCacheTierConfig(quota=2 << 20, read_in_place=True),
            HostCacheTierConfig(quota=16 << 20),
            HostCacheTierConfig(quota=16 << 20),
        ],
        cache_tier_precisions=[HIGH, LOW, HIGH, LOW],
        # Mixed precision first N / last N: the one cell gpu.hi -> gpu.lo, taken by the algorithm. Everything
        # else is the base default (pressure and return within one precision).
        level_routes=LevelRouteConfig(transitions=[(0, 1, TransitionKind.ALGORITHM)]),
        layers=[
            AttentionLayerConfig(
                layer_id=layer,
                buffers=[BufferConfig(role="key", size=key_bytes)]
                + ([BufferConfig(role="index_key", size=index_bytes)] if layer in index_layers else []),
            )
            for layer in layers
        ],
        constraints=[BatchDesc(kv_caches=[KVCacheDesc(capacity=blocks * tokens, history_length=0)])],
        max_util_for_resume=1.0,
    )
    provider = lm.LevelMixRecordCodecProvider()
    codec = provider.create_cold_page_codec(
        cfg,
        runtime_dtype=DataType.FP8,
        pp_layers=layers,
        num_kv_heads_per_layer=[1] * len(layers),
        head_dim_per_layer=[576] * len(layers),
    )
    assert codec is not None
    manager = KVCacheManager(cfg, cold_page_codec=codec)
    caches = []
    try:
        layout = provider.states[-1].layouts[0]
        life_cycle = manager.get_layer_group_id(0)

        def stats(level):
            return manager.get_storage_statistics(level)[
                manager.get_life_cycle_pool_group_indices(level)[life_cycle]
            ]

        hot_page_bytes = sum(stats(gpu_hi).slot_sizes)
        # The two layouts: the low levels hold the codec's record page, the high host level the whole hot page.
        assert manager.has_level_table and manager.read_in_place_level == 1
        assert [manager.cache_precision(level) for level in range(4)] == [HIGH, LOW, HIGH, LOW]
        assert [manager.is_device_level(level) for level in range(4)] == [True, True, False, False]
        assert [manager.eviction_successor(level) for level in range(4)] == [2, 3, None, None]
        assert list(stats(gpu_lo).slot_sizes) == [layout.cold_page_bytes]
        assert list(stats(host_lo).slot_sizes) == [layout.cold_page_bytes]
        assert list(stats(host_hi).slot_sizes) == [hot_page_bytes]
        assert layout.cold_page_bytes < hot_page_bytes
        assert manager.get_in_place_page_bytes(life_cycle) == layout.cold_page_bytes
        assert not manager.can_migrate(3, 2) and not manager.can_migrate(1, 2)
        hot_slots, low_slots = stats(gpu_hi).total, stats(gpu_lo).total
        assert hot_slots >= blocks and blocks <= low_slots <= hot_slots
        # The longest request: level 0 alone, or one block kept at level 0 and the rest at the low GPU level.
        assert manager.is_read_in_place_layer_group(life_cycle)
        assert manager.clamp_max_seq_len_for_mem(1, 1 << 20) == hot_slots * tokens
        assert manager.clamp_max_seq_len_for_mem(1, 1 << 20, 1) == (1 + low_slots) * tokens

        def hot_views(kv_cache, block):
            """``{(layer, role): uint8 view}`` of one hot page of the request."""
            mode = (
                PageIndexMode.SHARED
                if kv_cache.supports_index_mode(PageIndexMode.SHARED, life_cycle)
                else PageIndexMode.PER_LAYER
            )
            base_page = int(kv_cache.get_base_page_indices(life_cycle, DEFAULT_BEAM_INDEX)[block])
            assert base_page >= 0
            views = {}
            for layer in layers:
                for role, nbytes in (("key", key_bytes), ("index_key", index_bytes)):
                    if role == "index_key" and layer not in index_layers:
                        continue
                    pool = manager.get_mem_pool_base_address(layer, role, mode)
                    stride = manager.get_page_stride(layer, role)
                    page = list(
                        manager.get_page_index_converter(layer, role)(
                            [base_page],
                            mode,
                            kv_cache.get_swa_scratch_range(life_cycle) or None,
                            kv_cache.get_scratch_slots(life_cycle),
                        )
                    )[0]
                    views[(layer, role)] = lm.convert_to_torch_tensor(
                        lm.TensorWrapper(int(pool) + stride * int(page), torch.uint8, [nbytes])
                    )
            return views

        def low_page(slot):
            """The bytes of one page of the low GPU level."""
            base = manager.get_in_place_pool_base_address(life_cycle)
            return (
                lm.convert_to_torch_tensor(
                    lm.TensorWrapper(
                        int(base) + slot * layout.cold_page_bytes, torch.uint8, [layout.cold_page_bytes]
                    )
                )
                .cpu()
                .numpy()
                .copy()
            )

        rng = np.random.default_rng(7)
        data = {
            (block, layer, role): rng.integers(0, 256, size=nbytes, dtype=np.uint8)
            for block in range(blocks)
            for layer in layers
            for role, nbytes in (("key", key_bytes), ("index_key", index_bytes))
            if role == "key" or layer in index_layers
        }

        # A request writes three blocks, keeps the first in FP8 and moves the other two to the low GPU level.
        stream = torch.cuda.Stream()
        prompt = list(range(blocks * tokens))
        first = manager.create_kv_cache(ReuseScope(lora_id=None), prompt)
        caches.append(first)
        assert first.resume(stream.cuda_stream) and first.resize(blocks * tokens)
        with torch.cuda.stream(stream):
            for block in range(blocks):
                for (layer, role), view in hot_views(first, block).items():
                    view.copy_(torch.from_numpy(data[(block, layer, role)]).cuda())
        first.commit(prompt)
        stream.synchronize()
        # (moved, left because another request has them locked, left for lack of room)
        assert first.move_committed_pages_to_read_in_place_level_detailed(keep_first_tokens=tokens) == (2, 0, 0)
        assert manager.holds_layer_group(1, life_cycle) and manager.holds_layer_group(3, life_cycle)
        stream.synchronize()
        in_place = list(first.get_in_place_page_indices(life_cycle))
        assert in_place[0] == -1 and in_place[1] >= 0 and in_place[2] >= 0
        assert manager.migration_op_pages()["ENCODE_LOW"] == 2
        assert manager.device_level_moves() == (2, 0)
        torch.cuda.synchronize()
        low_before = {block: low_page(in_place[block]) for block in (1, 2)}
        first.suspend()

        # Pressure on level 0: a request that takes every hot slot. The FP8 block goes to the HIGH host level.
        other = torch.cuda.Stream()
        second = manager.create_kv_cache(
            ReuseScope(lora_id=None), list(range(100_000, 100_000 + hot_slots * tokens))
        )
        caches.append(second)
        assert second.resume(other.cuda_stream) and second.resize(hot_slots * tokens)
        other.synchronize()
        pages = manager.migration_op_pages()
        assert pages["ENCODE_HIGH"] == 1 and pages["ENCODE_LOW"] == 2
        assert stats(host_hi).total - stats(host_hi).free == 1
        second.close()

        # Pressure on the low GPU level: a request that fills it with its own committed blocks. The two low
        # blocks go to the LOW host level as they are.
        filler_prompt = list(range(200_000, 200_000 + low_slots * tokens))
        filler = manager.create_kv_cache(ReuseScope(lora_id=None), filler_prompt)
        caches.append(filler)
        assert filler.resume(other.cuda_stream) and filler.resize(low_slots * tokens)
        filler.commit(filler_prompt)
        # The form for several requests between two steps, here with one.
        assert manager.move_committed_pages_to_read_in_place_level([filler]) == [(low_slots, 0, 0)]
        other.synchronize()
        filler.close()
        pages = manager.migration_op_pages()
        assert pages["RAW_COPY"] == 2 and pages["ENCODE_LOW"] == 2 + low_slots
        assert pages["DECODE_LOW"] == 0 and pages["DECODE_HIGH"] == 0
        assert stats(host_lo).total - stats(host_lo).free == 2

        # The first request comes back: the FP8 block to level 0, the low blocks to the low GPU level.
        assert first.resume(stream.cuda_stream)
        stream.synchronize()
        torch.cuda.synchronize()
        pages = manager.migration_op_pages()
        assert pages["DECODE_HIGH"] == 1 and pages["DECODE_LOW"] == 0, pages
        assert pages["ENCODE_LOW"] == 2 + low_slots, "nothing was encoded a second time"
        base = list(first.get_base_page_indices(life_cycle, DEFAULT_BEAM_INDEX))[:blocks]
        in_place = list(first.get_in_place_page_indices(life_cycle))
        assert base[0] >= 0 and base[1] == -1 and base[2] == -1
        assert in_place[0] == -1 and in_place[1] >= 0 and in_place[2] >= 0
        for (layer, role), view in hot_views(first, 0).items():
            assert np.array_equal(view.cpu().numpy(), data[(0, layer, role)]), (layer, role)
        for block in (1, 2):
            assert np.array_equal(low_page(in_place[block]), low_before[block]), block
        demoted, promoted = manager.device_level_moves()
        assert demoted == 2 + low_slots and promoted == 0
    finally:
        for cache in caches:
            try:
                cache.close()
            except Exception:  # already closed
                pass
        manager.clear_reusable_blocks()
        manager.shutdown()
