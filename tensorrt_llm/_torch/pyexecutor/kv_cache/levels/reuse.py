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
            queued = info.get("queued")
            queued_list = queued[:blocks].tolist() if queued is not None else [False] * blocks
            for block_idx, (level, restore_level, is_queued) in enumerate(
                zip(
                    info["level"][:blocks].tolist(),
                    info["restore_level"][:blocks].tolist(),
                    queued_list,
                )
            ):
                if level == enc_level:
                    if is_queued:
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
    recompute_blocks = prompt_blocks - best_cut_block
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.runtime import chunked_window_rule

    if chunked_window_rule(manager):
        choice = manager._cache_levels_choice
        rewind = int(manager.max_draft_len or 0) + int(manager.num_extra_kv_tokens or 0)
        chunk_blocks = -(-int(manager.max_num_tokens) // per_block)
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import window_blocks

        recompute_blocks = min(
            recompute_blocks, window_blocks(choice.window, per_block, rewind) + chunk_blocks
        )
    for p0, g_count in groups_by_pool0.items():
        if int(stats0[p0].free) + int(stats0[p0].evictable) < (recompute_blocks + 1) * g_count:
            return None
    return best_cut_block * per_block


def _strict_window_cut(
    manager: "KVCacheManagerV2",
    kv_cache: object,
    reused: int,
    per_block: int,
    prompt_tokens: Optional[int],
) -> Optional[int]:
    """Under strict reuse (or ``first_n == 0``), cut before any matched ``hi``-window block in an encoded level."""
    choice = getattr(manager, "_cache_levels_choice", None)
    kv_cfg = getattr(manager, "_cache_levels_kv_cache_config", None)
    if choice is None or getattr(choice, "window", None) is None:
        return None
    strict = (
        getattr(kv_cfg, "mixed_precision_reuse", "default") == "strict"
        or int(choice.window[0]) == 0
    )
    if not strict:
        return None
    native = manager.impl
    cfg_levels = native_levels(native)
    in_place = read_in_place_layer_groups(native)
    if not cfg_levels or not in_place:
        return None
    first_blocks = -(-int(choice.window[0]) // per_block)
    rewind = int(manager.max_draft_len or 0) + int(manager.num_extra_kv_tokens or 0)
    keep_last = max(1, int(choice.window[1]) + rewind)
    total_tokens = int(prompt_tokens) if prompt_tokens is not None else reused
    tail_start_block = max(0, total_tokens - keep_last) // per_block
    num_reused_blocks = -(-reused // per_block)
    earliest_cut: Optional[int] = None
    for group in in_place:
        levels = kv_cache.get_page_info(group)["level"]
        limit = min(num_reused_blocks, len(levels))
        for block_idx in range(limit):
            if block_idx >= first_blocks and block_idx < tail_start_block:
                continue
            level = int(levels[block_idx])
            if level > 0 and level < len(cfg_levels) and cfg_levels[level].codec_index is not None:
                cut_tokens = block_idx * per_block
                if earliest_cut is None or cut_tokens < earliest_cut:
                    earliest_cut = cut_tokens
                break
    return earliest_cut


def reuse_cut(
    manager: "KVCacheManagerV2", kv_cache: object, prompt_tokens: Optional[int] = None
) -> Optional[int]:
    native = manager.impl
    if not has_explicit_levels(native):
        return None
    reused, per_block = int(kv_cache.num_committed_tokens), int(manager.tokens_per_block)
    if reused > 0:
        cuts = [
            c
            for c in (
                _gpu_lo_cut(manager, kv_cache, reused, per_block),
                _strict_window_cut(manager, kv_cache, reused, per_block, prompt_tokens),
            )
            if c is not None
        ]
        if cuts:
            return min(cuts)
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
