# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefix-reuse trimming helpers for multi-level KV cache pools."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from .plan import has_explicit_levels, native_levels, read_in_place_layer_groups

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2


def _encoded_pool_groups(native: object, level1: object) -> dict[int, list[int]]:
    pools = native.get_life_cycle_pool_group_indices(level1)
    in_place = read_in_place_layer_groups(native)
    by_pool: dict[int, list[int]] = {}
    for g, pool_id in enumerate(pools):
        if g in in_place:
            by_pool.setdefault(int(pool_id), []).append(g)
    return by_pool


def _prefix_cut_block(demands: list[int], limit: int) -> Optional[int]:
    used = 0
    for block, need in enumerate(demands):
        if used + need > limit:
            return block
        used += need
    return None


def _gpu_lo_cut(
    manager: "KVCacheManagerV2", kv_cache: object, reused: int, per_block: int
) -> Optional[int]:
    enc_level = getattr(manager, "_encoded_gpu_level", None)
    if enc_level is None:
        return None
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    native, level1 = manager.impl, CacheLevel(enc_level)
    stats = native.get_storage_statistics(level1)
    blocks = -(-reused // per_block)
    best_cut: Optional[int] = None
    for pool_id, groups in _encoded_pool_groups(native, level1).items():
        total = int(stats[pool_id].total)
        limit = max(1, total - max(1, total // 10))
        if blocks * len(groups) <= limit:
            continue
        demand = [0] * blocks
        for g in groups:
            info = kv_cache.get_page_info(g)
            for block_idx, (level, restore_level) in enumerate(
                zip(info["level"][:blocks].tolist(), info["restore_level"][:blocks].tolist())
            ):
                if level > 0 and restore_level == enc_level:
                    demand[block_idx] += 1
        cut_block = _prefix_cut_block(demand, limit)
        if cut_block is not None:
            cut_tokens = cut_block * per_block
            if best_cut is None or cut_tokens < best_cut:
                best_cut = cut_tokens
    return best_cut


def reuse_fit_cut(
    manager: "KVCacheManagerV2", kv_cache: object, prompt_tokens: int
) -> Optional[int]:
    """Trim incoming encoded-level reuse to available slots, then verify global native recomputation headroom."""
    enc_level = getattr(manager, "_encoded_gpu_level", None)
    if enc_level is None:
        return None
    reused, per_block = int(kv_cache.num_committed_tokens), int(manager.tokens_per_block)
    if reused <= 0 or per_block <= 0:
        return None
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    native, hot, level1 = manager.impl, CacheLevel(0), CacheLevel(enc_level)
    pools0 = native.get_life_cycle_pool_group_indices(hot)
    stats0, stats1 = native.get_storage_statistics(hot), native.get_storage_statistics(level1)
    blocks, prompt_blocks = -(-reused // per_block), -(-int(prompt_tokens) // per_block)
    best_cut_block: Optional[int] = None
    all_groups: list[int] = []
    for pool1, groups in _encoded_pool_groups(native, level1).items():
        all_groups.extend(groups)
        st1 = stats1[pool1]
        avail1 = int(st1.free) + int(st1.evictable)
        if int(st1.total) <= avail1:
            continue
        in_level1 = 0
        incoming = [0] * blocks
        for g in groups:
            info = kv_cache.get_page_info(g)
            for block_idx, (level, restore_level) in enumerate(
                zip(info["level"][:blocks].tolist(), info["restore_level"][:blocks].tolist())
            ):
                if level == enc_level:
                    in_level1 += 1
                elif level > 0 and restore_level == enc_level:
                    incoming[block_idx] += 1
        cut_block = (
            _prefix_cut_block(incoming, max(0, avail1 - in_level1)) if sum(incoming) else None
        )
        if cut_block is not None and (best_cut_block is None or cut_block < best_cut_block):
            best_cut_block = cut_block
    if best_cut_block is None or best_cut_block * per_block >= reused:
        return None
    groups_by_pool0: dict[int, int] = {}
    for g in all_groups:
        p0 = int(pools0[g])
        groups_by_pool0[p0] = groups_by_pool0.get(p0, 0) + 1
    for p0, g_count in groups_by_pool0.items():
        if (
            int(stats0[p0].free) + int(stats0[p0].evictable)
            < ((prompt_blocks - best_cut_block) + 1) * g_count
        ):
            return None
    return best_cut_block * per_block


def reuse_cut(manager: "KVCacheManagerV2", kv_cache: object) -> Optional[int]:
    native = manager.impl
    if not has_explicit_levels(native):
        return None
    reused, per_block = int(kv_cache.num_committed_tokens), int(manager.tokens_per_block)
    if reused > 0:
        cut = _gpu_lo_cut(manager, kv_cache, reused, per_block)
        if cut is not None:
            return cut
    if reused <= 0 or reused % per_block == 0:
        return None
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    cfg_levels = native_levels(native)
    block = reused // per_block
    for g in range(len(native.get_life_cycle_pool_group_indices(CacheLevel(0)))):
        info = kv_cache.get_page_info(g)
        if block >= len(info["level"]):
            continue
        level = int(info["level"][block])
        if (
            level > 0
            and bool(info["committed"][block])
            and cfg_levels[level].codec_index is not None
            and int(info["restore_level"][block]) != 0
        ):
            return block * per_block
    return None
