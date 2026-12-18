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
"""KVCacheManagerV2 (C++) KvCache.release_block_pages.

An active cache's pages of a block range of one attention layer group go back to the pool while the cache stays open.
Full-attention pages: a finished request's pages freed piece by piece as their bytes leave the GPU; the rest of the
cache, other requests and the close are unaffected; inactive caches are refused; prompt pages stay put while a decoding
cache grows. Window pages: a finished request held for its full-attention pages gives its window pages back at once
(after stop_committing); another request gets them, no full-attention byte changes, the window pool's free count rises
by the count returned, and the cache may then only be closed; every window group goes this way, a drafter's too. Also
the DFlash allocation check a short dummy allocation trips.

GPU only (KVCM v2 allocates its pools with CUDA VMM). Run in the image built from the same commit.
"""

import numpy as np
import pytest
import torch

from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    BAD_PAGE_INDEX,
    GPU_LEVEL,
    AttentionLayerConfig,
    BufferConfig,
    CudaStream,
    GpuCacheTierConfig,
    KVCacheManager,
    KVCacheManagerConfig,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TPB = 4


@pytest.fixture(scope="module", autouse=True)
def cuda_context() -> None:
    torch.empty(1, device="cuda")


def _manager(quota: int = 8 << 20) -> KVCacheManager:
    layers = [
        AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=4096)]),
        AttentionLayerConfig(
            layer_id=1, buffers=[BufferConfig(role="key", size=4096)], sliding_window_size=8
        ),
    ]
    return KVCacheManager(
        KVCacheManagerConfig(
            tokens_per_block=TPB,
            cache_tiers=[GpuCacheTierConfig(quota=quota)],
            layers=layers,
            enable_stats=True,
        )
    )


def _free(manager: KVCacheManager) -> int:
    return sum(s.free for s in manager.get_storage_statistics(GPU_LEVEL))


def _cache(manager: KVCacheManager, tokens, stream):
    cache = manager.create_kv_cache(None, tokens)
    assert cache.resume(stream)
    assert cache.resize(len(tokens))
    return cache


def test_release_block_pages_frees_the_range_and_keeps_the_rest():
    manager = _manager()
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    fa = int(manager.get_layer_group_id(0))
    try:
        free0 = _free(manager)
        cache = _cache(manager, list(range(100, 132)), stream)  # 8 full blocks
        before = [int(i) for i in cache.get_base_page_indices(fa)]
        assert len(before) == 8 and BAD_PAGE_INDEX not in before
        held = free0 - _free(manager)
        assert cache.release_block_pages(fa, 2, 5) == 3
        after = [int(i) for i in cache.get_base_page_indices(fa)]
        assert after[2:5] == [BAD_PAGE_INDEX] * 3
        assert after[:2] == before[:2] and after[5:] == before[5:]  # the rest stays where it was
        assert _free(manager) == free0 - held + 3
        assert cache.release_block_pages(fa, 2, 5) == 0  # idempotent
        assert cache.release_block_pages(fa, 6, 100) == 2  # clamped to the blocks it has
        cache.close()
        assert _free(manager) == free0  # the rest at close; nothing freed twice
    finally:
        manager.shutdown()


def test_released_pages_go_to_others_and_the_holder_still_closes_cleanly():
    """A released slot may serve another request at once; the holder's remaining pages never do."""
    manager = _manager(quota=1 << 20)
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    fa = int(manager.get_layer_group_id(0))
    try:
        free0 = _free(manager)
        first = _cache(manager, list(range(0, 32)), stream)
        assert first.release_block_pages(fa, 0, 4) == 4
        remaining = set(int(i) for i in first.get_base_page_indices(fa)[4:])
        others = []
        while True:  # fill the pool: the released slots must be handed out too
            cache = manager.create_kv_cache(
                None, list(range(1000 + 16 * len(others), 1016 + 16 * len(others)))
            )
            if not cache.resume(stream) or not cache.resize(16):
                cache.close()
                break
            others.append(cache)
        taken = [int(i) for c in others for i in c.get_base_page_indices(fa)]
        assert others and not (set(taken) & remaining) and len(taken) == len(set(taken))
        for c in others:
            c.close()
        first.close()
        assert _free(manager) == free0
    finally:
        manager.shutdown()


def test_release_block_pages_refuses_a_committing_window_group_and_inactive_caches():
    manager = _manager()
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    swa = int(manager.get_layer_group_id(1))
    fa = int(manager.get_layer_group_id(0))
    try:
        cache = _cache(manager, list(range(9, 41)), stream)
        with pytest.raises(Exception):
            cache.release_block_pages(
                swa, 0, 2
            )  # still committing: a commit could publish blocks without windows
        cache.suspend()
        with pytest.raises(Exception):
            cache.release_block_pages(fa, 0, 2)
        cache.close()
    finally:
        manager.shutdown()


def test_dflash_short_allocation_trips_the_check():
    """The failure mode a long-chain run found.

    An attention-DP dummy whose pages could not be allocated (the pool 0.985 full of pages held for the write-back, no
    live request) has a drafter block outside its allocation -- dflash.py's device-side check fires and the whole gen
    dies. The cap and the never-held reserve make that state impossible; this keeps the check's trip condition on
    record.
    """
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker, dflash_allocated_ctx_limit

    block = 8
    allocated = dflash_allocated_ctx_limit(
        torch.tensor([0, 2]), 32, block
    )  # a dummy with no pages, a live request
    assert allocated.tolist() == [0, 56]
    DFlashWorker._check_block_within_allocation(
        torch.tensor([0, 40]), allocated, block
    )  # within: passes
    with pytest.raises(RuntimeError):
        DFlashWorker._check_block_within_allocation(
            torch.tensor([7, 40]), allocated, block
        )  # the dummy's 7 > 0


def test_prompt_pages_stay_put_while_the_cache_grows_for_decode():
    """Pre-copy (TRTLLM_DEP_KVCM_PRECOPY).

    A decoding request's prompt pages are copied to the host before it finishes, so the pages of its full prompt blocks
    must be the same ones at the finish as at the hand-off. Growing the cache for decode, other requests coming and
    going around it and another request's pages being released never move them (the generation rank also compares the
    page indices at the finish and drops a pre-copy whose pages moved; the gate's audit checks the bytes).
    """
    manager = _manager(quota=2 << 20)
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    fa = int(manager.get_layer_group_id(0))
    try:
        cache = _cache(manager, list(range(500, 532)), stream)  # 8 full prompt blocks
        prompt = [int(i) for i in cache.get_base_page_indices(fa)][:8]
        assert len(prompt) == 8 and BAD_PAGE_INDEX not in prompt
        others = []
        for step in range(1, 33):
            assert cache.resize(32 + step)  # decode: one more token per step
            if step % 4 == 0:
                other = manager.create_kv_cache(
                    None, list(range(5000 + 64 * step, 5032 + 64 * step))
                )
                if other.resume(stream) and other.resize(32):
                    others.append(other)
                else:
                    other.close()
            if step % 8 == 0 and others:
                done = others.pop(0)
                done.release_block_pages(fa, 0, 4)
                done.close()
            assert [int(i) for i in cache.get_base_page_indices(fa)][:8] == prompt
        assert len(cache.get_base_page_indices(fa)) >= 16  # it did grow
        for other in others:
            other.close()
        cache.close()
    finally:
        manager.shutdown()


# ---------------------------------------------------------------------------------------------------------------
# window layer groups: a held request gives its window pages back while its full-attention pages stay

FA_PAGE, WIN_PAGE = 4096, 8192


def _window_manager(
    quota: int = 16 << 20, win_share: float = 0.1, sink_tokens=None, draft_window=None
):
    """Full attention (layer 0, 4 KiB pages) and a window of 8 tokens (layer 1, 8 KiB pages).

    The window pool is a `win_share` of the quota so it runs out long before the full-attention pool. `draft_window`: a
    drafter's layers in the same manager too (TRTLLM_DISAGG_SHARED_DRAFT_KV=1), full attention (layer 2) and that window
    (layer 3). Returns the manager and {layer group: window or None}.
    """
    layers = [
        AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=FA_PAGE)]),
        AttentionLayerConfig(
            layer_id=1,
            buffers=[BufferConfig(role="key", size=WIN_PAGE)],
            sliding_window_size=8,
            num_sink_tokens=sink_tokens,
        ),
    ]
    if draft_window is not None:
        layers += [
            AttentionLayerConfig(layer_id=2, buffers=[BufferConfig(role="key", size=FA_PAGE)]),
            AttentionLayerConfig(
                layer_id=3,
                buffers=[BufferConfig(role="key", size=WIN_PAGE)],
                sliding_window_size=draft_window,
            ),
        ]

    def make(ratio=None):
        return KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=TPB,
                cache_tiers=[GpuCacheTierConfig(quota=quota)],
                layers=layers,
                enable_stats=True,
                initial_pool_ratio=ratio,
            )
        )

    probe = make()
    try:
        windows = {
            int(probe.get_layer_group_id(cfg.layer_id)): cfg.sliding_window_size for cfg in layers
        }
    finally:
        probe.shutdown()
    n_win = sum(1 for w in windows.values() if w is not None)
    ratio = [
        win_share / n_win if windows[g] is not None else (1 - win_share) / (len(windows) - n_win)
        for g in range(len(windows))
    ]
    return make(ratio), windows


def _pool_stats(manager: KVCacheManager, group: int):
    pg = manager.get_life_cycle_pool_group_indices(GPU_LEVEL)[group]
    return manager.get_storage_statistics(GPU_LEVEL)[pg]


def _indices(cache, group: int):
    return [int(i) for i in cache.get_base_page_indices(group)]


def _page_address(manager: KVCacheManager, layer: int, index: int) -> int:
    assert manager.get_page_index_scale(layer, "key") == 1
    return int(manager.get_mem_pool_base_address(layer, "key")) + index * manager.get_page_stride(
        layer, "key"
    )


def _pattern(i: int) -> int:
    return (i * 7) % 251 + 1


def test_window_release_frees_the_window_while_full_attention_stays_held():
    """A held request has every window slot.

    Releasing its window group gives all of them back at once (the window pool's free count rises by the count returned,
    nothing else moves); an admission refused before succeeds after and its window pages are exactly the released slots;
    the held request's full-attention pages keep their slots and every byte while the other request writes its own
    pages.
    """
    from cuda.bindings import driver as cu

    manager, windows = _window_manager()
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    fa = next(g for g, w in windows.items() if w is None)
    win = next(g for g, w in windows.items() if w is not None)
    try:
        assert (
            manager.get_life_cycle_pool_group_indices(GPU_LEVEL)[fa]
            != manager.get_life_cycle_pool_group_indices(GPU_LEVEL)[win]
        )
        n = _pool_stats(manager, win).total
        assert _pool_stats(manager, fa).total > n + 16, (_pool_stats(manager, fa).total, n)
        held = manager.create_kv_cache(None, list(range(n * TPB)))
        assert held.resume(stream)
        held.stop_committing()
        assert held.resize(
            n * TPB
        )  # history 0: every block holds a full-attention and a window page
        fa_idx, win_idx = _indices(held, fa), _indices(held, win)
        assert (
            len(win_idx) == n
            and BAD_PAGE_INDEX not in win_idx
            and _pool_stats(manager, win).free == 0
        )
        for i, idx in enumerate(fa_idx):  # the held request's bytes
            assert (
                cu.cuMemsetD8(_page_address(manager, 0, idx), _pattern(i), FA_PAGE)[0]
                == cu.CUresult.CUDA_SUCCESS
            )
        torch.cuda.synchronize()

        other = manager.create_kv_cache(None, list(range(100000, 100000 + 8 * TPB)))
        admitted = other.resume(stream) and other.resize(8 * TPB)
        assert not admitted  # no window slot left: the admission is refused
        if other.is_active:
            other.suspend()

        fa_free, win_free = _pool_stats(manager, fa).free, _pool_stats(manager, win).free
        released = held.release_block_pages(win, 0, n)
        assert released == n
        assert (
            _pool_stats(manager, win).free == win_free + released
        )  # at once, before any stream work
        assert _pool_stats(manager, fa).free == fa_free  # no full-attention page went
        assert _indices(held, win) == [BAD_PAGE_INDEX] * n and _indices(held, fa) == fa_idx
        assert held.release_block_pages(win, 0, n) == 0  # nothing left to release

        assert other.resume(stream) and other.resize(8 * TPB)  # the same admission now succeeds
        other_fa, other_win = _indices(other, fa), _indices(other, win)
        assert (
            set(other_win) <= set(win_idx) and len(set(other_win)) == 8
        )  # the released window slots
        assert not set(other_fa) & set(fa_idx)
        for idx in other_fa:
            cu.cuMemsetD8(_page_address(manager, 0, idx), 0xEE, FA_PAGE)
        for idx in other_win:
            cu.cuMemsetD8(_page_address(manager, 1, idx), 0xEE, WIN_PAGE)
        torch.cuda.synchronize()
        buf = np.empty(FA_PAGE, np.uint8)
        changed = 0
        for i, idx in enumerate(fa_idx):
            assert (
                cu.cuMemcpyDtoH(buf.ctypes.data, _page_address(manager, 0, idx), FA_PAGE)[0]
                == cu.CUresult.CUDA_SUCCESS
            )
            changed += int(not (buf == _pattern(i)).all())
        assert changed == 0, (
            f"{changed} of the held request's {len(fa_idx)} full-attention pages changed"
        )
        assert _indices(held, fa) == fa_idx
        print(
            f"window release: {n} window pages back at once; {len(fa_idx)} full-attention pages held, every byte "
            f"unchanged; the refused admission got {len(other_win)} of the released window slots"
        )
        other.close()
        held.close()
        for g in windows:
            assert (
                _pool_stats(manager, g).free == _pool_stats(manager, g).total
            )  # nothing freed twice, nothing left
    finally:
        manager.shutdown()


def test_window_release_needs_stop_committing_and_then_only_close():
    manager, windows = _window_manager()
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    fa = next(g for g, w in windows.items() if w is None)
    win = next(g for g, w in windows.items() if w is not None)
    try:
        cache = _cache(manager, list(range(200, 232)), stream)  # 8 blocks, still committing
        with pytest.raises(Exception):
            cache.release_block_pages(win, 0, 8)
        cache.stop_committing()
        assert cache.release_block_pages(win, 0, 8) == 8
        with pytest.raises(Exception):
            cache.resize(36)  # no growing a cache whose window is gone
        with pytest.raises(Exception):
            cache.commit([1, 2, 3, 4])
        assert (
            cache.release_block_pages(fa, 0, 2) == 2
        )  # its full-attention pages still go piece by piece
        cache.suspend()
        with pytest.raises(Exception):
            cache.resume(stream)
        cache.close()
        for g in windows:
            assert _pool_stats(manager, g).free == _pool_stats(manager, g).total
    finally:
        manager.shutdown()


@pytest.mark.parametrize("sink_tokens", [None, 4])
def test_window_release_after_decode_takes_the_window_and_sink_blocks(sink_tokens):
    """The generation-side state.

    History at the end of decode, the blocks behind the window never allocated (or freed); the release takes the window
    blocks and the sink blocks, nothing of full attention; suspend and close still walk the cache cleanly.
    """
    manager, windows = _window_manager(sink_tokens=sink_tokens)
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    fa = next(g for g, w in windows.items() if w is None)
    win = next(g for g, w in windows.items() if w is not None)
    try:
        cache = manager.create_kv_cache(None, list(range(300, 364)))
        assert cache.resume(stream)
        cache.stop_committing()
        assert cache.resize(
            65, 64
        )  # 17 blocks; window blocks [14, 17), sink block 0 with 4 sink tokens
        before = _indices(cache, win)
        held_win = [i for i in before if i != BAD_PAGE_INDEX]
        assert len(held_win) == 3 + (1 if sink_tokens else 0), before
        fa_idx = _indices(cache, fa)
        free = _pool_stats(manager, win).free
        assert cache.release_block_pages(win, 0, len(before)) == len(held_win)
        assert _pool_stats(manager, win).free == free + len(held_win)
        assert _indices(cache, fa) == fa_idx and BAD_PAGE_INDEX not in fa_idx
        cache.suspend()
        cache.close()
        for g in windows:
            assert _pool_stats(manager, g).free == _pool_stats(manager, g).total
    finally:
        manager.shutdown()


def test_every_window_group_target_and_draft():
    """A held request releases every window group, the target's and the drafter's.

    With the drafter's layers in the target's manager (TRTLLM_DISAGG_SHARED_DRAFT_KV=1) a request's window pages live in
    more than one layer group; a held request must release every window group, and each release takes only its own
    group's pages. Prints the layer groups.
    """
    manager, windows = _window_manager(draft_window=16)
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    try:
        groups = manager.layer_grouping
        window_groups = sorted(g for g, w in windows.items() if w is not None)
        fa_groups = sorted(g for g, w in windows.items() if w is None)
        print(
            "layer groups (group: layers, window):",
            {g: (list(groups[g]), windows[g]) for g in sorted(windows)},
            "-> window groups to release:",
            window_groups,
        )
        assert (
            len(window_groups) == 2 and len(fa_groups) == 1
        )  # the drafter's full attention shares the target's
        cache = manager.create_kv_cache(None, list(range(400, 464)))
        assert cache.resume(stream)
        cache.stop_committing()
        assert cache.resize(65, 64)
        fa_idx = {g: _indices(cache, g) for g in fa_groups}
        for g in window_groups:
            others = {h: _indices(cache, h) for h in windows if h != g}
            held = [i for i in _indices(cache, g) if i != BAD_PAGE_INDEX]
            assert held and cache.release_block_pages(g, 0, len(_indices(cache, g))) == len(held)
            assert all(
                _indices(cache, h) == others[h] for h in others
            )  # only its own group's pages
        assert all(_indices(cache, g) == fa_idx[g] for g in fa_groups)
        cache.close()
        for g in windows:
            assert _pool_stats(manager, g).free == _pool_stats(manager, g).total
    finally:
        manager.shutdown()
