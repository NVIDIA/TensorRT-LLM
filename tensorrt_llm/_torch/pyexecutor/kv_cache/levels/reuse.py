# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: where the reuse of a prefix may end."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2


def reuse_cut(manager: "KVCacheManagerV2", kv_cache: object) -> Optional[int]:
    """The number of tokens the reuse of ``kv_cache`` has to be cut to, or None when it may stay as it is."""
    native = manager.impl
    if not getattr(native, "has_virtual_levels", False):
        return None
    reused = int(kv_cache.num_committed_tokens)
    per_block = int(manager.tokens_per_block)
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


def never_resumed_cut(manager: "KVCacheManagerV2", request_id: int, kv_cache: object) -> bool:
    """Whether a cache that was created in an earlier pass and has not been resumed yet must be created again with a
    shorter reuse: the page of the block its reuse ends in went to a low-precision level since (``reuse_cut``)."""
    return (
        request_id in manager._cache_levels_never_resumed
        and reuse_cut(manager, kv_cache) is not None
    )
