# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: where the reuse of a prefix may end."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from .plan import has_explicit_levels, native_levels, read_in_place_layer_groups

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2


def _gpu_lo_cut(
    manager: "KVCacheManagerV2", kv_cache: object, reused: int, per_block: int
) -> Optional[int]:
    """A reused history whose pages lock in gpu.lo must fit it (leaving a tenth for other requests)."""
    enc_level = getattr(manager, "_encoded_gpu_level", None)
    if enc_level is None:
        return None
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    native, level1 = manager.impl, CacheLevel(enc_level)
    pools = native.get_life_cycle_pool_group_indices(level1)
    stats = native.get_storage_statistics(level1)
    blocks = -(-reused // per_block)
    in_place_groups = read_in_place_layer_groups(native)
    by_pool: dict[int, list[int]] = {}
    for layer_group in range(len(pools)):
        if layer_group in in_place_groups:
            by_pool.setdefault(int(pools[layer_group]), []).append(layer_group)
    best_cut: Optional[int] = None
    for pool_id, groups in by_pool.items():
        total = int(stats[pool_id].total)
        limit = max(1, total - max(1, total // 10))
        if blocks * len(groups) <= limit:
            continue
        per_block_demand = [0] * blocks
        for layer_group in groups:
            info = kv_cache.get_page_info(layer_group)
            levels = info["level"][:blocks].tolist()
            restores = info["restore_level"][:blocks].tolist()
            for block, (level, restore) in enumerate(zip(levels, restores)):
                if level > 0 and restore == enc_level:
                    per_block_demand[block] += 1
        used = 0
        for block, need in enumerate(per_block_demand):
            if used + need > limit:
                cut_tokens = block * per_block
                if best_cut is None or cut_tokens < best_cut:
                    best_cut = cut_tokens
                break
            used += need
    return best_cut


def reuse_fit_cut(
    manager: "KVCacheManagerV2", kv_cache: object, prompt_tokens: int
) -> Optional[int]:
    """When resume failed because active requests hold gpu.lo, trim incoming low-level reuse to available slots."""
    enc_level = getattr(manager, "_encoded_gpu_level", None)
    if enc_level is None:
        return None
    reused = int(kv_cache.num_committed_tokens)
    per_block = int(manager.tokens_per_block)
    if reused <= 0 or per_block <= 0:
        return None
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    native, hot, level1 = manager.impl, CacheLevel(0), CacheLevel(enc_level)
    pools0 = native.get_life_cycle_pool_group_indices(hot)
    pools1 = native.get_life_cycle_pool_group_indices(level1)
    stats0 = native.get_storage_statistics(hot)
    stats1 = native.get_storage_statistics(level1)
    blocks = -(-reused // per_block)
    prompt_blocks = -(-int(prompt_tokens) // per_block)
    in_place_groups = read_in_place_layer_groups(native)
    by_pool1: dict[int, list[int]] = {}
    for layer_group in range(len(pools1)):
        if layer_group in in_place_groups:
            by_pool1.setdefault(int(pools1[layer_group]), []).append(layer_group)
    # Compute the tightest cut across all encoded pools first, then check native recomputation headroom once
    # across every affected group using that final global cut.
    best_cut_block: Optional[int] = None
    all_groups: list[int] = []
    for pool1, groups in by_pool1.items():
        all_groups.extend(groups)
        st1 = stats1[pool1]
        avail1 = int(st1.free) + int(st1.evictable)
        if int(st1.total) <= avail1:
            continue
        in_level1_total = 0
        incoming_per_block = [0] * blocks
        for layer_group in groups:
            info = kv_cache.get_page_info(layer_group)
            levels = info["level"][:blocks].tolist()
            restores = info["restore_level"][:blocks].tolist()
            for block, (level, restore) in enumerate(zip(levels, restores)):
                if level == enc_level:
                    in_level1_total += 1
                elif level > 0 and restore == enc_level:
                    incoming_per_block[block] += 1
        if sum(incoming_per_block) == 0:
            continue
        budget1 = max(0, avail1 - in_level1_total)
        if sum(incoming_per_block) <= budget1:
            continue
        used = 0
        cut_block = blocks
        for block, need in enumerate(incoming_per_block):
            if used + need > budget1:
                cut_block = block
                break
            used += need
        if best_cut_block is None or cut_block < best_cut_block:
            best_cut_block = cut_block
    if best_cut_block is None:
        return None
    cut_tokens = best_cut_block * per_block
    if cut_tokens >= reused:
        return None
    groups_by_pool0: dict[int, int] = {}
    for layer_group in all_groups:
        pool0 = int(pools0[layer_group])
        groups_by_pool0[pool0] = groups_by_pool0.get(pool0, 0) + 1
    for pool0, g_count in groups_by_pool0.items():
        st0 = stats0[pool0]
        avail0 = int(st0.free) + int(st0.evictable)
        if avail0 < ((prompt_blocks - best_cut_block) + 1) * g_count:
            return None
    return cut_tokens


def reuse_cut(manager: "KVCacheManagerV2", kv_cache: object) -> Optional[int]:
    """The number of tokens the reuse of ``kv_cache`` has to be cut to, or None when it may stay as it is."""
    native = manager.impl
    if not has_explicit_levels(native):
        return None
    reused = int(kv_cache.num_committed_tokens)
    per_block = int(manager.tokens_per_block)
    if reused > 0:
        cut = _gpu_lo_cut(manager, kv_cache, reused, per_block)
        if cut is not None:
            return cut
    if reused <= 0 or reused % per_block == 0:
        return None
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    cfg_levels = native_levels(native)
    block = reused // per_block
    hot = CacheLevel(0)
    for layer_group in range(len(native.get_life_cycle_pool_group_indices(hot))):
        info = kv_cache.get_page_info(layer_group)
        levels = info["level"]
        if block >= len(levels):
            continue
        level = int(levels[block])
        if level <= 0 or not bool(info["committed"][block]):
            continue
        if cfg_levels[level].codec_index is None:
            continue  # lossless native-format page returns as written
        if int(info["restore_level"][block]) == 0:
            continue  # legal restore route back to level 0
        return block * per_block
    return None
