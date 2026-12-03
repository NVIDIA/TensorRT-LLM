# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: the cold iteration statistics index every cache level below level 0 with that level's own
pool-group ids.

With a level table that holds both precisions below level 0, a pool group below level 0 is per precision, and
the low-precision levels keep life cycles that are read in gpu.lo apart from those that are not. A sliding-window
and a full-history life cycle of equal geometry then share ONE pool group at host.hi and have TWO at gpu.lo and
host.lo. ``KVCacheManagerV2._cold_pool_group_membership`` reports them as one cold group whose blocks are the sum
over each level's own pool groups; with one mapping for every cold level (main, three levels) nothing changes.
"""

import pytest
import torch
from test_level_mix_staging import (
    BLOCK,
    HIGH,
    LOW,
    MAX_SEQ_LEN,
    RAW,
    ROWS,
    WINDOW,
    _finish_context_step,
    _level_mix_manager,
    _move,
    _prefill_chunk,
    _request,
    _shutdown,
)

from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 12),
    reason="the staging conversion kernel needs a Blackwell GPU",
)


def _mappings(manager):
    native = manager.impl
    return [
        [int(index) for index in native.get_life_cycle_pool_group_indices(CacheLevel(level))]
        for level in range(len(native.cache_tier_list))
    ]


@pytest.mark.parametrize("low_format", [RAW, ROWS])
def test_cold_statistics_use_each_levels_own_pool_groups(low_format):
    """gpu.hi, gpu.lo, host.hi, host.lo; a window and a full-history layer of equal geometry: one cold group,
    its per-level ids are ((0, 1), (0,), (0, 1)), and its blocks are every slot of every level below level 0."""
    manager, _, _ = _level_mix_manager(
        low_format,
        num_layers=2,
        windows=[WINDOW, MAX_SEQ_LEN],
        max_seq_len=MAX_SEQ_LEN,
        host_bytes=64 << 20,
        host_levels=(HIGH, LOW),
        enable_stats=True,
    )
    try:
        native = manager.impl
        mappings = _mappings(manager)
        print(f"\n[{low_format}] pool group of each layer group, per level: {mappings}")
        assert mappings[1] == [0, 1] and mappings[2] == [0, 0] and mappings[3] == [0, 1], mappings
        members = manager._cold_pool_group_membership()
        assert members == ((0, frozenset({0, 1})),)
        assert manager._cold_pool_group_level_ids_cache == {0: ((0, 1), (0,), (0, 1))}

        request = _request(1, list(range(1000, 1000 + 6 * BLOCK)))
        _prefill_chunk(manager, request, 6 * BLOCK)
        _finish_context_step(manager, [request])
        moved, locked, no_room = _move(manager, 1)
        assert moved > 0 and (locked, no_room) == (0, 0)
        assert manager.get_iteration_stats() is not None
        # The same view straight from the builder, on the storage statistics as they are now.
        levels = [native.get_storage_statistics(CacheLevel(level)) for level in range(4)]
        built = manager._build_cold_pool_group_iteration_stats(
            manager._stats_life_cycle_metadata(), levels[0], levels[1:], levels[0], levels[1:]
        )
        assert sorted(built) == [0]
        total = sum(int(group.total) for level in levels[1:] for group in level)
        free = sum(int(group.available) for level in levels[1:] for group in level)
        assert built[0].stats.secondary_max_num_blocks == total
        assert built[0].stats.secondary_free_num_blocks == free
        assert built[0].stats.secondary_used_num_blocks == total - free
        # The pages the move put into gpu.lo are counted (pool group 1 of level 1: the full-history layer).
        in_gpu_lo = sum(int(group.total) - int(group.available) for group in levels[1])
        assert in_gpu_lo == moved and built[0].stats.secondary_used_num_blocks >= moved
        assert built[0].window_sizes == tuple(sorted({WINDOW, MAX_SEQ_LEN}))
        manager.free_resources(request)
    finally:
        _shutdown(manager)


def test_one_mapping_for_every_cold_level_is_unchanged():
    """gpu.hi, gpu.lo, host.lo (one precision below level 0): every cold level has the same mapping, so the
    membership is level 1's and no per-level ids are kept (the path of a manager without a level table)."""
    manager, _, _ = _level_mix_manager(
        RAW,
        num_layers=2,
        windows=[WINDOW, MAX_SEQ_LEN],
        max_seq_len=MAX_SEQ_LEN,
        host_bytes=64 << 20,
        host_levels=(LOW,),
        enable_stats=True,
    )
    try:
        mappings = _mappings(manager)
        assert mappings[1] == mappings[2], mappings
        members = manager._cold_pool_group_membership()
        assert manager._cold_pool_group_level_ids_cache is None
        assert [pool_group for pool_group, _ in members] == sorted(set(mappings[1]))
        assert manager.get_iteration_stats() is not None
    finally:
        _shutdown(manager)
