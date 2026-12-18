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
"""External pages of KVCacheManagerV2 (C++): GPU slots lent to an owner outside the reuse tree and the KvCaches.

GPU only (KVCM v2 allocates its pools with CUDA VMM). Run on the cluster image built from the same commit.
"""

import ctypes
import threading
import time

import numpy as np
import pytest
import torch

from tensorrt_llm.runtime.kv_cache_manager_v2 import (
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
PAGE = 4096
#: Priorities: a reuse-tree page is 35 (the default); lent pages sit at the bottom or above.
P_LOWEST, P_UNIQUE, P_STAGED = 1, 90, 10


@pytest.fixture(scope="module", autouse=True)
def cuda_context() -> None:
    torch.empty(1, device="cuda")


def _manager(quota: int = 8 << 20) -> KVCacheManager:
    layers = [AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role="key", size=PAGE)])]
    return KVCacheManager(
        KVCacheManagerConfig(
            tokens_per_block=TPB,
            cache_tiers=[GpuCacheTierConfig(quota=quota)],
            layers=layers,
            enable_stats=True,
        )
    )


def _stats(manager: KVCacheManager, pg: int = 0):
    return manager.get_storage_statistics(GPU_LEVEL)[pg]


def _commit_chain(manager: KVCacheManager, tokens, stream):
    cache = manager.create_kv_cache(None, tokens)
    assert cache.resume(stream)
    assert cache.resize(len(tokens))
    rest = tokens[cache.num_committed_tokens :]
    if rest:
        cache.commit(rest)
    cache.suspend()
    cache.close()


def _words(manager: KVCacheManager, lc: int):
    addr, count = manager.external_page_generations(lc)
    return (ctypes.c_uint64 * count).from_address(addr), count


def _slot_address(manager: KVCacheManager, slot: int) -> int:
    assert manager.get_page_index_scale(0, "key") == 1
    return int(manager.get_mem_pool_base_address(0, "key")) + slot * manager.get_page_stride(
        0, "key"
    )


def test_external_pages_borrow_hold_unhold_release():
    manager = _manager()
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    lc = int(manager.get_layer_group_id(0))
    try:
        total, free0 = _stats(manager).total, _stats(manager).free
        tags = manager.borrow_external_pages(lc, 8, P_UNIQUE, P_UNIQUE, int(stream))
        assert len(tags) == 8 and manager.num_external_pages == 8
        assert (
            _stats(manager).free == free0 - 8 and _stats(manager).evictable == 0
        )  # HELD: not available
        ids = manager.external_page_slot_ids(tags)
        assert all(0 <= i < total for i in ids) and len(set(ids)) == 8
        assert manager.unhold_external_pages(tags, P_UNIQUE, int(stream)) == 8
        assert (
            _stats(manager).evictable == 8
        )  # queued: available to allocations (counted as evictable)
        assert manager.external_page_slot_ids(tags) == ids  # same slots after the requeue
        assert manager.hold_external_pages(tags) == [True] * 8
        assert _stats(manager).evictable == 0
        assert manager.release_external_pages(tags[:4], int(stream)) == 4
        assert manager.num_external_pages == 4 and _stats(manager).free == free0 - 4
        assert manager.external_page_slot_ids(tags[:4]) == [-1] * 4
        assert manager.release_external_pages(tags[:4], 0) == 0  # already back
    finally:
        manager.shutdown()  # gives the 4 still lent back


def test_an_allocation_revokes_queued_external_pages_never_held_ones():
    manager = _manager(quota=4 << 20)
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    lc = int(manager.get_layer_group_id(0))
    try:
        total = _stats(manager).total
        tags = manager.borrow_external_pages(lc, total, P_UNIQUE, P_UNIQUE, int(stream))
        assert len(tags) == total
        held, queued = tags[:2], tags[2:]
        manager.unhold_external_pages(queued, P_UNIQUE, int(stream))
        cache = manager.create_kv_cache(None, None)
        assert cache.resume(stream)
        need = total - 2  # every slot but the two still HELD
        assert cache.resize(need * TPB)
        revoked = manager.take_revoked_external_pages()
        assert sorted(revoked) == sorted(queued)
        assert manager.external_page_slot_ids(queued) == [-1] * len(queued)
        assert all(i >= 0 for i in manager.external_page_slot_ids(held))
        # One more block cannot come from a HELD external page: the allocation fails instead.
        assert not cache.resize((need + 1) * TPB)
        assert manager.take_revoked_external_pages() == []
        cache.suspend()
        cache.close()
    finally:
        manager.shutdown()


def test_borrow_takes_only_room_below_its_floor():
    manager = _manager(quota=4 << 20)
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    lc = int(manager.get_layer_group_id(0))
    try:
        total = _stats(manager).total
        unique = manager.borrow_external_pages(lc, total - 4, P_UNIQUE, P_UNIQUE, int(stream))
        manager.unhold_external_pages(unique, P_UNIQUE, int(stream))
        # 4 free slots: a borrow of 5 under floor P_UNIQUE must not evict the unique pages.
        assert manager.borrow_external_pages(lc, 5, P_UNIQUE, P_UNIQUE, int(stream)) == []
        assert manager.take_revoked_external_pages() == []
        # Staged pages (below the floor) are fair game for a later borrow.
        staged = manager.borrow_external_pages(lc, 4, P_STAGED, P_UNIQUE, int(stream))
        manager.unhold_external_pages(staged, P_STAGED, int(stream))
        more = manager.borrow_external_pages(lc, 3, P_UNIQUE, P_UNIQUE, int(stream))
        assert len(more) == 3
        assert (
            len(manager.take_revoked_external_pages()) == 3
        )  # three staged pages went, no unique one
        assert all(i >= 0 for i in manager.external_page_slot_ids(unique))
    finally:
        manager.shutdown()


def test_evictable_pages_below_a_priority_are_what_a_borrow_at_that_floor_may_take():
    manager = _manager(quota=4 << 20)
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    lc = int(manager.get_layer_group_id(0))
    try:
        assert manager.num_evictable_pages_below(lc, 100) == 0
        _commit_chain(manager, list(range(100, 100 + 8 * TPB)), stream)  # 8 tree pages at 35
        lent = manager.borrow_external_pages(lc, 4, 80, 80, int(stream))
        manager.unhold_external_pages(lent, 80, int(stream))  # 4 victims queued at 80
        assert [manager.num_evictable_pages_below(lc, b) for b in (35, 36, 80, 81)] == [0, 8, 8, 12]
        free = _stats(manager).free
        assert (
            manager.borrow_external_pages(lc, free + 9, 80, 80, int(stream)) == []
        )  # never a victim at 80
        more = manager.borrow_external_pages(lc, free + 8, 80, 80, int(stream))
        assert len(more) == free + 8 and manager.num_evictable_pages_below(lc, 80) == 0
        assert manager.take_revoked_external_pages() == [] and all(
            i >= 0 for i in manager.external_page_slot_ids(lent)
        )
    finally:
        manager.shutdown()


def _matched(manager: KVCacheManager, tokens, stream) -> int:
    """Committed tokens the reuse tree still holds along `tokens` (a cache made, resumed, read and closed)."""
    cache = manager.create_kv_cache(None, tokens)
    assert cache.resume(stream)
    try:
        return cache.num_committed_tokens
    finally:
        cache.suspend()
        cache.close()


def _close(cache) -> None:
    cache.suspend()
    cache.close()


def _fill(manager: KVCacheManager, stream, extra: int):
    """An allocation of every free slot plus `extra` pages (evicting the lowest priority first)."""
    cache = manager.create_kv_cache(None, None)
    assert cache.resume(stream)
    assert cache.resize((_stats(manager).free + extra) * TPB)
    return cache


def test_a_hot_slot_release_moves_its_generation_word():
    """A released hot slot's generation word moves before the slot is handed out again.

    A slot stops holding a tree page -- dropped, or evicted to meet an allocation -- and its word moves before the slot
    is handed out again: a reader of a readable copy sees it. A page a request holds is not released.
    """
    manager = _manager(quota=4 << 20)
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    lc = int(manager.get_layer_group_id(0))
    try:
        words, count = _words(manager, lc)
        a, b = list(range(100, 100 + 8 * TPB)), list(range(500, 500 + 8 * TPB))
        _commit_chain(manager, a, stream)
        _commit_chain(manager, b, stream)
        before = sum(words[i] for i in range(count))
        assert manager.drop_committed_blocks(None, a, [0, 8])["dropped"] == 8
        assert sum(words[i] for i in range(count)) == before + 8
        held = manager.create_kv_cache(None, b)  # a request holds b's pages now
        assert held.resume(stream) and held.num_committed_tokens == 8 * TPB
        mid = sum(words[i] for i in range(count))
        assert manager.drop_committed_blocks(None, b, [0, 8])["held"] == 8
        assert sum(words[i] for i in range(count)) == mid  # held: not released, no word moved
        held.suspend()
        held.close()
        cache = _fill(manager, stream, 8)  # the free slots, then b's 8 pages evicted
        assert sum(words[i] for i in range(count)) == mid + 8
        cache.suspend()
        cache.close()
    finally:
        manager.shutdown()


def test_reprioritize_then_evict_follows_the_new_priority():
    manager = _manager(quota=4 << 20)
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    try:
        a, b, c = (list(range(o, o + 8 * TPB)) for o in (100, 500, 900))
        _commit_chain(manager, a, stream)
        _commit_chain(manager, b, stream)
        got = manager.reprioritize_committed_blocks(None, a, [0, 8], 90)
        assert got == {
            "matched_blocks": 8,
            "requeued": 8,
            "held": 0,
            "unqueued": 0,
            "unchanged": 0,
        }, got
        assert manager.reprioritize_committed_blocks(None, a, [0, 8], 90)["unchanged"] == 8
        _close(_fill(manager, stream, 8))  # what the allocation evicted stays gone once it closed
        # b (35) went, a (90) stayed
        assert _matched(manager, a, stream) == 8 * TPB and _matched(manager, b, stream) == 0
        _commit_chain(manager, c, stream)
        assert manager.reprioritize_committed_blocks(None, a, [0, 8], 10)["requeued"] == 8
        _close(_fill(manager, stream, 8))
        # a (10) went before c (35)
        assert _matched(manager, a, stream) == 0 and _matched(manager, c, stream) == 8 * TPB
        with pytest.raises(Exception):
            manager.reprioritize_committed_blocks(None, c, [0], 50)  # ranges come in pairs
        with pytest.raises(Exception):
            manager.reprioritize_committed_blocks(None, c, [0, 8], 101)
    finally:
        manager.shutdown()


def test_reprioritize_a_held_a_borrowed_and_a_racing_page():
    """A page a request holds keeps the new priority for its release.

    A page whose slot a borrow took (evicted at the floor) is gone and only counted as not matched; reprioritize racing
    allocations that evict (two threads, the API lock between them) leaves the manager consistent.
    """
    manager = _manager(quota=4 << 20)
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    lc = int(manager.get_layer_group_id(0))
    try:
        a, b = list(range(100, 100 + 8 * TPB)), list(range(500, 500 + 8 * TPB))
        _commit_chain(manager, a, stream)
        _commit_chain(manager, b, stream)
        held = manager.create_kv_cache(None, a)
        assert held.resume(stream) and held.num_committed_tokens == 8 * TPB
        assert manager.reprioritize_committed_blocks(None, a, [0, 8], 10)["held"] == 8
        held.suspend()
        held.close()  # a's pages queue now, at 10
        _close(_fill(manager, stream, 8))
        # a (10, from the hold) went first
        assert _matched(manager, a, stream) == 0 and _matched(manager, b, stream) == 8 * TPB
        lent = manager.borrow_external_pages(
            lc, _stats(manager).free + 8, 80, 80, int(stream)
        )  # b's slots taken
        # no tree page left
        assert (
            len(lent) == _stats(manager).total and manager.num_evictable_pages_below(lc, 101) == 0
        )
        assert manager.reprioritize_committed_blocks(None, b, [0, 8], 90) == {
            "matched_blocks": 0,
            "requeued": 0,
            "held": 0,
            "unqueued": 0,
            "unchanged": 0,
        }
        manager.release_external_pages(lent, int(stream))
        stop, errors = threading.Event(), []

        def churn():
            try:
                while not stop.is_set():
                    _close(_fill(manager, stream, 4))
                    _commit_chain(manager, a, stream)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        _commit_chain(manager, a, stream)
        t = threading.Thread(target=churn)
        t.start()
        for i in range(200):
            manager.reprioritize_committed_blocks(None, a, [0, 8], 90 if i % 2 else 10)
        stop.set()
        t.join()
        assert not errors, errors
        st = _stats(manager)
        assert st.free + st.evictable + st.unavailable == st.total
    finally:
        manager.shutdown()


def test_level_adjustment_refuses_while_external_pages_are_lent():
    manager = _manager()
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    lc = int(manager.get_layer_group_id(0))
    try:
        tags = manager.borrow_external_pages(lc, 2, P_UNIQUE, P_UNIQUE, int(stream))
        with pytest.raises(Exception):
            manager.adjust()
        manager.release_external_pages(tags, 0)
        manager.adjust()
    finally:
        manager.shutdown()


def test_lowest_priority_pages_go_before_reuse_tree_pages():
    manager = _manager(quota=4 << 20)
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    lc = int(manager.get_layer_group_id(0))
    try:
        total = _stats(manager).total
        _commit_chain(
            manager, list(range(100, 100 + 8 * TPB)), stream
        )  # 8 tree pages, droppable at 35
        victims = manager.borrow_external_pages(lc, 8, P_LOWEST, P_LOWEST, int(stream))
        assert len(victims) == 8
        manager.unhold_external_pages(victims, P_LOWEST, int(stream))
        free = _stats(manager).free
        cache = manager.create_kv_cache(None, None)
        assert cache.resume(stream)
        assert cache.resize(
            (free + 8) * TPB
        )  # 8 more than the free slots: exactly the victims' worth
        assert sorted(manager.take_revoked_external_pages()) == sorted(victims)
        assert _stats(manager).evictable == 8  # the 8 tree pages are still there
        assert total == _stats(manager).total
        cache.suspend()
        cache.close()
    finally:
        manager.shutdown()


def test_generation_words_bump_on_revocation_and_on_release():
    manager = _manager(quota=4 << 20)
    stream = CudaStream(torch.cuda.Stream().cuda_stream)
    lc = int(manager.get_layer_group_id(0))
    try:
        words, count = _words(manager, lc)
        assert count == _stats(manager).total
        tags = manager.borrow_external_pages(lc, 6, P_LOWEST, P_LOWEST, int(stream))
        ids = manager.external_page_slot_ids(tags)
        assert [words[i] for i in ids] == [
            0
        ] * 6  # a borrow does not bump: the owner publishes this value
        manager.unhold_external_pages(tags[:4], P_LOWEST, int(stream))
        assert manager.release_external_pages(tags[4:], 0) == 2
        given = [words[i] for i in ids[4:]]
        assert all(
            g >= 1 for g in given
        )  # given back: moved (once by the give-back, once by the hot slot's release)
        cache = manager.create_kv_cache(None, None)
        assert cache.resume(stream)
        assert cache.resize((_stats(manager).free + 4) * TPB)  # takes the 4 queued lent slots
        assert sorted(manager.take_revoked_external_pages()) == sorted(tags[:4])
        revoked = [words[i] for i in ids[:4]]
        assert all(w >= 1 for w in revoked)  # revoked: moved before the cache got them
        cache.suspend()
        cache.close()
        again = manager.borrow_external_pages(
            lc, _stats(manager).free, P_LOWEST, P_LOWEST, int(stream)
        )
        seen = dict(zip(ids, revoked + given))
        # never back: no ABA
        assert all(words[i] >= seen[i] for i in manager.external_page_slot_ids(again) if i in seen)
    finally:
        manager.shutdown()


def test_a_reader_racing_a_revocation_never_keeps_changed_bytes():
    """A reader racing a revocation never keeps changed bytes.

    A reader that copies lent slots by address, without the owner's or the manager's help (the shape of a remote
    network-card read), keeps a copy only if the slot's generation word equals the published value before and after the
    copy. Meanwhile allocations revoke the slots and a new owner overwrites them. No kept copy may hold the new owner's
    bytes, and the race must have happened (some copies thrown away).
    """
    from cuda.bindings import driver as cu

    manager = _manager(quota=4 << 20)
    stream = torch.cuda.Stream()
    kv_stream = CudaStream(stream.cuda_stream)
    lc = int(manager.get_layer_group_id(0))
    ctx = cu.cuCtxGetCurrent()[1]
    try:
        words, _ = _words(manager, lc)
        rounds, kept, thrown, wrong = 30, 0, 0, 0
        for r in range(rounds):
            tags = manager.borrow_external_pages(
                lc, _stats(manager).free, P_LOWEST, P_LOWEST, int(kv_stream)
            )
            ids = manager.external_page_slot_ids(tags)
            published = {s: words[s] for s in ids}
            pattern = {s: (s * 7 + r * 13) % 251 + 1 for s in ids}
            for s in (
                ids
            ):  # the owner writes its bytes, then publishes (the words don't move on a borrow)
                assert (
                    cu.cuMemsetD8(_slot_address(manager, s), pattern[s], PAGE)[0]
                    == cu.CUresult.CUDA_SUCCESS
                )
            torch.cuda.synchronize()
            manager.unhold_external_pages(tags, P_LOWEST, int(kv_stream))
            stop = threading.Event()
            result = {"kept": 0, "thrown": 0, "wrong": 0}

            def reader():
                cu.cuCtxSetCurrent(ctx)
                buf = np.empty(PAGE, np.uint8)
                while not stop.is_set():
                    for s in ids:
                        g1 = words[s]
                        cu.cuMemcpyDtoH(buf.ctypes.data, _slot_address(manager, s), PAGE)
                        g2 = words[s]
                        if g1 == g2 == published[s]:
                            result["kept"] += 1
                            if not (buf == pattern[s]).all():
                                result["wrong"] += 1
                        else:
                            result["thrown"] += 1

            t = threading.Thread(target=reader)
            t.start()
            time.sleep(0.005)
            cache = manager.create_kv_cache(None, None)
            assert cache.resume(kv_stream)
            assert cache.resize(len(ids) * TPB)  # revokes every lent slot
            revoked = set(manager.take_revoked_external_pages())
            assert revoked == set(tags)
            for s in ids:  # the new owner's bytes, written only after the allocation returned
                cu.cuMemsetD8(_slot_address(manager, s), 0, PAGE)
            torch.cuda.synchronize()
            time.sleep(0.005)
            stop.set()
            t.join()
            cache.suspend()
            cache.close()
            kept += result["kept"]
            thrown += result["thrown"]
            wrong += result["wrong"]
        assert wrong == 0, f"{wrong} kept copies held bytes the slot's new owner wrote"
        assert kept > 0 and thrown > 0, (kept, thrown)
    finally:
        manager.shutdown()
