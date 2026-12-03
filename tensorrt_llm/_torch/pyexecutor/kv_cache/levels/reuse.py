# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: where the reuse of a prefix may end.

A new request reuses the longest prefix the radix tree holds. When that prefix ends INSIDE a block (a partly
matched block, or a block that was committed before it was full), the request goes on writing into that block,
so at its first resume it gets a private level-0 copy of the block's page. If that page sits at a low-precision
level, the copy is a DECODE of the low page into level 0: a cell (low level -> gpu.hi) that exists only when a
method defines it, and the same tokens would be quantized a second time when the block leaves level 0 again.

So, where a page of that layer group does not return from that level to level 0 (its return level is the
low GPU level it is read in, or the matrix has no return cell from there to level 0), the reuse is cut at the
block boundary before it and the rest of the block is computed again. Nothing is decoded and nothing is
quantized twice. A layer group whose pages DO return to level 0 by a cell a method defined (cold page
offloading: host.lo -> gpu.hi, decode; a layer group that is not read in the low GPU level) keeps its partial
reuse as it is.

It is decided where Python chooses the reuse length (``KVCacheManagerV2.prepare_context_cache``), the way
main's mixed precision shortens a reuse there (``_mixed_precision_reuse_limit``): the cache that was created
with the match and has not been resumed is looked at (the private copy is made only at the first resume, so
nothing was decoded yet), and when the reuse has to be cut the cache is created again with the shorter prefix.
A cache that waits for its first resume over several passes is looked at again in each of them
(``never_resumed_cut``): memory pressure can quantize the block's page in between (cold page without
re-quantization).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2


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
    """Whether a cache that was created in an earlier pass and has not been resumed yet must be created again
    with a shorter reuse: the page of the block its reuse ends in went to a low-precision level since
    (``reuse_cut``).

    Args:
        request_id: The request of ``kv_cache``; only a request ``note_created`` knows is looked at.
    """
    return (
        request_id in manager._cache_levels_never_resumed
        and reuse_cut(manager, kv_cache) is not None
    )
