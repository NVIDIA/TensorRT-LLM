# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: where the reuse of a prefix may end."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2


def _gpu_lo_cut(
    manager: "KVCacheManagerV2", kv_cache: object, reused: int, per_block: int
) -> Optional[int]:
    """A reused history whose pages are locked in gpu.lo (read where they are) must fit it: the tokens of the blocks
    that fit (with a tenth of it left to the other requests), or None when the whole reuse fits."""
    capacity = getattr(manager, "_cache_levels_capacity", None)
    if capacity is None:
        return None
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    native, level1 = manager.impl, CacheLevel(capacity.level1)
    pools = native.get_life_cycle_pool_group_indices(level1)
    stats = native.get_storage_statistics(level1)
    blocks = -(-reused // per_block)
    for layer_group in range(len(pools)):
        if not native.is_read_in_place_layer_group(layer_group):
            continue
        total = int(stats[int(pools[layer_group])].total)
        limit = max(1, total - max(1, total // 10))
        if blocks <= limit:
            continue
        levels = kv_cache.get_page_info(layer_group)["level"][:blocks].tolist()
        low_sources = {
            level
            for level in set(levels)
            if level > 0
            and int(native.return_level(CacheLevel(level), layer_group)) == capacity.level1
        }
        in_gpu_lo = [block for block, level in enumerate(levels) if level in low_sources]
        if len(in_gpu_lo) > limit:
            return in_gpu_lo[limit] * per_block
    return None


def reuse_fit_cut(
    manager: "KVCacheManagerV2", kv_cache: object, prompt_tokens: int
) -> Optional[int]:
    """When resume failed because active requests hold gpu.lo, trim incoming low-level reuse to the slots currently
    available in gpu.lo if gpu.hi has room to recompute the rest; None otherwise."""
    capacity = getattr(manager, "_cache_levels_capacity", None)
    if capacity is None:
        return None
    reused = int(kv_cache.num_committed_tokens)
    per_block = int(manager.tokens_per_block)
    if reused <= 0 or per_block <= 0:
        return None
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    native, hot, level1 = manager.impl, CacheLevel(0), CacheLevel(capacity.level1)
    pools0 = native.get_life_cycle_pool_group_indices(hot)
    pools1 = native.get_life_cycle_pool_group_indices(level1)
    stats0 = native.get_storage_statistics(hot)
    stats1 = native.get_storage_statistics(level1)
    blocks = -(-reused // per_block)
    prompt_blocks = -(-int(prompt_tokens) // per_block)
    best_cut: Optional[int] = None
    for layer_group in range(len(pools1)):
        if not native.is_read_in_place_layer_group(layer_group):
            continue
        st1 = stats1[int(pools1[layer_group])]
        avail1 = int(st1.free) + int(st1.evictable)
        if int(st1.total) <= avail1:
            continue
        levels = kv_cache.get_page_info(layer_group)["level"][:blocks].tolist()
        incoming_levels = {
            level
            for level in set(levels)
            if level > 0
            and level != capacity.level1
            and int(native.return_level(CacheLevel(level), layer_group)) == capacity.level1
        }
        if not incoming_levels:
            continue
        in_level1 = sum(1 for level in levels if level == capacity.level1)
        budget1 = max(0, avail1 - in_level1)
        incoming = [block for block, level in enumerate(levels) if level in incoming_levels]
        if len(incoming) <= budget1:
            continue
        cut_block = incoming[budget1]
        st0 = stats0[int(pools0[layer_group])]
        avail0 = int(st0.free) + int(st0.evictable)
        if avail0 < (prompt_blocks - cut_block) + 1:
            return None
        cut_tokens = cut_block * per_block
        if best_cut is None or cut_tokens < best_cut:
            best_cut = cut_tokens
    return best_cut if best_cut is not None and best_cut < reused else None


def reuse_cut(manager: "KVCacheManagerV2", kv_cache: object) -> Optional[int]:
    """The number of tokens the reuse of ``kv_cache`` has to be cut to, or None when it may stay as it is."""
    native = manager.impl
    if not getattr(native, "has_virtual_levels", False):
        return None
    reused = int(kv_cache.num_committed_tokens)
    per_block = int(manager.tokens_per_block)
    if reused > 0:
        cut = _gpu_lo_cut(manager, kv_cache, reused, per_block)
        if cut is not None:
            return cut
    if reused <= 0 or reused % per_block == 0:
        return None  # the reuse ends at a block boundary: no reused block is written into
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CachePrecision, TransitionKind

    block = reused // per_block
    hot = CacheLevel(0)
    for layer_group in range(len(native.get_life_cycle_pool_group_indices(hot))):
        info = kv_cache.get_page_info(layer_group)
        levels = info["level"]
        if block >= len(levels):
            continue
        level = int(levels[block])
        if level <= 0:
            continue  # no page of this layer group in the block, or the page is in level 0
        if not bool(info["committed"][block]):
            continue  # the request's own page (it was resumed before): nothing is copied from the tree again
        if native.cache_precision(CacheLevel(level)) != CachePrecision.LOW:
            continue  # a high-precision page comes back as it was written (lossless)
        if (
            int(native.return_level(CacheLevel(level), layer_group)) == 0
            and native.transition(CacheLevel(level), hot)[0] == TransitionKind.RETURN
        ):
            # This layer group's pages return to level 0 by a cell a method defined (cold page offloading; a
            # layer group that is not read in the low GPU level).
            continue
        return block * per_block
    return None
