# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: where the reuse of a prefix may end.

A new request reuses the longest prefix the radix tree holds. When that prefix ends INSIDE a block (a partly
matched block, or a block that was committed before it was full), the request goes on writing into that block,
so at its first resume it gets a private level-0 copy of the block's page. If that page sits at a low-precision
level, the copy is a DECODE of the low page into level 0: a cell (low level -> gpu.hi) that exists only when a
method defines it, and the same tokens would be quantized a second time when the block leaves level 0 again.

So, where the manager's transition matrix has no return cell from that level to level 0, the reuse is cut at
the block boundary before it and the rest of the block is computed again. Nothing is decoded and nothing is
quantized twice. A method that DOES define that return (cold page offloading: host.lo -> gpu.hi, decode) keeps
its partial reuse as it is.

It is decided where Python chooses the reuse length (``KVCacheManagerV2.prepare_context_cache``), the way
main's mixed precision shortens a reuse there (``_mixed_precision_reuse_limit``): the cache that was just
created with the match is looked at (the private copy is made only at the first resume, so nothing was decoded
yet), and when the reuse has to be cut the cache is created again with the shorter prefix.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .kv_cache_manager_v2 import KVCacheManagerV2


def reuse_cut(manager: "KVCacheManagerV2", kv_cache: object) -> Optional[int]:
    """The number of tokens the reuse of ``kv_cache`` has to be cut to, or None when it may stay as it is.

    Args:
        manager: A manager whose native manager has a precision list (a level table).
        kv_cache: The KV cache ``create_kv_cache`` just returned for a new request (not resumed yet).

    Returns:
        The block boundary before the block the reuse ends in, when a page of that block is at a low-precision
        level from which the matrix defines no return to level 0; else None.
    """
    native = manager.impl
    if not getattr(native, "has_level_table", False):
        return None
    reused = int(kv_cache.num_committed_tokens)
    per_block = int(manager.tokens_per_block)
    if reused <= 0 or reused % per_block == 0:
        return None  # the reuse ends at a block boundary: no reused block is written into
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CachePrecision, TransitionKind

    block = reused // per_block
    hot = CacheLevel(0)
    for layer_group in range(len(native.get_life_cycle_pool_group_indices(hot))):
        levels = kv_cache.get_page_info(layer_group)["level"]
        if block >= len(levels):
            continue
        level = int(levels[block])
        if level <= 0:
            continue  # no page of this layer group in the block, or the page is in level 0
        if native.cache_precision(CacheLevel(level)) != CachePrecision.LOW:
            continue  # a high-precision page comes back as it was written (lossless)
        if native.transition(CacheLevel(level), hot)[0] == TransitionKind.RETURN:
            continue  # the method defined the decode into level 0 (cold page offloading)
        return block * per_block
    return None
