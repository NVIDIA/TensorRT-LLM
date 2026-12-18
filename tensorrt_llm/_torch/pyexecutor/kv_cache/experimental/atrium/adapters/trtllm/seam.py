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
"""Holding KV pages on a rank for atrium, with the KVCM v2 calls the engine already uses.

How KVCM v2 keeps a page: a request cache (``KvCache``) holds or locks the pages of its blocks; a committed page that
no cache holds sits in the reuse tree as droppable and LRU eviction may drop it; a held page is never dropped on a
GPU-only manager (``StorageManager::isEvictable``: HELD pages are evictable only to a lower cache level, and a GPU-only
manager has none). A reuse match (``create_kv_cache`` with tokens) holds, per layer group, the pages a resume at the
match end needs: every block of a full-attention group, and for a window group only the live window
``[P + 1 - window, P]`` (``_setupForReuse``, ``AttnLifeCycle::getStaleRange``). The match itself is cut back to the
deepest point where all of those pages exist (``BlockRadixTree::pruneMatch``).

What this module builds on that:

``ReceiveSlots``    fresh slots for a chain pulled from elsewhere: a cache that matches what the rank already has,
                    then allocates FA blocks [M, P) and the window at P (+ R) without touching the tree; ``publish``
                    commits the landed blocks so the next request on the rank matches them; until closed the cache
                    holds the chain with its rewind tail.

Every manager call takes the manager's exclusive lock for its whole duration, whatever thread makes it, so another
thread's manager calls (the executor's) wait for it; prefer the variants that bound one call (sliced commits and
releases, an active cache instead of a suspend over every page).

Every cache made here is excluded from the manager's statistics and closed by its owner. A ``Seam`` (one per
manager) hands out cache ids above ``ID_BASE`` so they never collide with request ids.
"""

import itertools
import os
import threading
from typing import Dict, List, Optional

import numpy as np

from .kvpools import KvLayout

__all__ = ["ID_BASE", "ReceiveSlots", "Seam"]

#: Ids of the caches made here: far above any request id.
ID_BASE = 1 << 62
#: Highest KVCM v2 page priority (``kPriorityMax``); a floor above it lets a borrow take any droppable page.
PRIORITY_MAX = 100


class Seam:
    """The atrium seam over one KVCM v2 manager: its layout, a CUDA stream for the caches made here, and ids."""

    def __init__(self, mgr, layout: KvLayout, stream: int, caps=None):
        self.mgr = mgr
        self.layout = layout
        self.stream = int(stream)
        # (caps: the server's capability record, caps.py, whose SWITCHES rows these follow; None, as in the tests
        # that build a seam directly: the environment and the manager decide, as before the record)
        lands = caps is None or (caps.lands and caps.pool_thread_pages)  # (an attention-TP member: never)
        #: TRTLLM_ATRIUM_PREFREE_READY=1 with a manager that counts its ready free slots (KVCM v2 get_ready_free_slots;
        #: its TLLM_KV_CACHE_MANAGER_V2_READY_FIRST=1 then hands those out first): an allocation evicts ahead what
        #: the ready free slots do not cover, not only what the free slots do not
        counts = hasattr(mgr, "get_ready_free_slots") if caps is None else caps.ready_count
        self.prefree_ready = os.environ.get("TRTLLM_ATRIUM_PREFREE_READY", "0") == "1" and lands and counts
        self.tpb = layout.tokens_per_block
        #: TRTLLM_ATRIUM_LAND_RESERVE=1: ready pages a landing's allocation is given first (landslots.LandReserve)
        self.reserve = None
        self._ids = itertools.count(ID_BASE)
        self._lock = threading.Lock()
        self._tls = threading.local()

    def bind_thread(self) -> None:
        """Make the manager's device current on the calling thread. KVCM v2 records CUDA events with the driver API;
        a thread without a current context fails there, and the manager then refuses every later call
        (``CorruptedError``). Every operation here that touches a stream calls this first."""
        if getattr(self._tls, "bound", False):
            return
        from cuda.bindings import runtime as cudart

        _check(cudart.cudaSetDevice(self.layout.device), "cudaSetDevice")
        self._tls.bound = True

    def next_id(self) -> int:
        with self._lock:
            return next(self._ids)

    def new_cache(self, scope, tokens):
        """A suspended request cache excluded from statistics: matched against the tree when ``tokens`` is given."""
        kid = self.next_id()
        self.mgr.mark_stats_excluded(kid)
        try:
            cache = self.mgr.create_kv_cache(scope, tokens, id=kid)
        except Exception:
            self.mgr.clear_stats_excluded(kid)
            raise
        return cache, kid

    def close_cache(self, cache, kid: int) -> None:
        self.bind_thread()
        cache.close()
        self.mgr.clear_stats_excluded(kid)

    def free_slots(self) -> Dict[int, int]:
        """Free (not evictable) GPU slots per layer group, from the manager's storage statistics."""
        stats = self.mgr.get_storage_statistics(0)
        return {g.layer_group_id: int(stats[g.pool_group].free) for g in self.layout.groups}

    def ready_free_slots(self) -> Dict[int, int]:
        """Free GPU slots per layer group whose previous users are done (``prefree_ready`` only)."""
        counts = self.mgr.get_ready_free_slots(0)
        return {g.layer_group_id: int(counts[g.pool_group]) for g in self.layout.groups}

    def prefree(self, layer_group_id: int, count: int, slice_pages: int = 256, stream: Optional[int] = None) -> int:
        """Evict up to ``count`` droppable pages of a layer group's pool, ``slice_pages`` per manager call, so that a
        later allocation of that many slots finds them free instead of evicting them in one long call. The slots are
        lent as external pages slice by slice (each borrow takes free slots first, then evicts lowest priority, least
        recently used first) and all given back at the end, also slice by slice. Returns the slots freed. GPU-only
        managers only (external pages). ``stream``: the stream ordered after the slots' previous users and on which
        they are given back (the seam's when None; 0: none, every slot keeps its own ready event: nothing is written
        to the slots, so nothing needs ordering)."""
        self.bind_thread()
        stream = self.stream if stream is None else int(stream)
        free = self.free_slots()[layer_group_id]
        want = int(count) + free
        tags: List[int] = []
        while len(tags) < want:
            got = list(
                self.mgr.borrow_external_pages(
                    layer_group_id,
                    min(int(slice_pages), want - len(tags)),
                    0,
                    PRIORITY_MAX + 1,
                    stream,
                )
            )
            if not got:
                break
            tags += got
        for a in range(0, len(tags), int(slice_pages)):
            self.mgr.release_external_pages(tags[a : a + int(slice_pages)], stream)
        return max(0, len(tags) - free)


def _cudart():
    from cuda.bindings import runtime as cudart

    return cudart


def _check(res, what: str):
    rt = _cudart()
    err = res[0] if isinstance(res, tuple) else res
    if err != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"{what} failed: {err}")
    return res[1] if isinstance(res, tuple) and len(res) > 1 else None


def record_event(stream: int):
    """A new CUDA event (no timing) recorded on ``stream``; destroy it with ``destroy_event``."""
    rt = _cudart()
    ev = _check(rt.cudaEventCreateWithFlags(rt.cudaEventDisableTiming), "cudaEventCreateWithFlags")
    _check(rt.cudaEventRecord(ev, stream), "cudaEventRecord")
    return ev


def wait_event(stream: int, event) -> None:
    _check(_cudart().cudaStreamWaitEvent(stream, event, 0), "cudaStreamWaitEvent")


def destroy_event(event) -> None:
    _check(_cudart().cudaEventDestroy(event), "cudaEventDestroy")


def _as_tokens(tokens) -> np.ndarray:
    """int32, contiguous: the zero-copy token path of the KVCM v2 bindings."""
    arr = np.asarray(tokens, dtype=np.int32)
    return arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)


class ReceiveSlots:
    """Fresh slots to land a chain pulled from elsewhere, in a cache of its own (not a request)."""

    def __init__(self, seam: Seam):
        self.seam = seam
        self.cache = None
        self.kid = 0
        self.end = 0
        self.rewind = 0
        #: Tokens of the chain this rank already had (matched, not to be landed).
        self.local = 0
        #: Landing slots: FA groups for blocks [local / tpb, end / tpb), window groups for the window blocks; keyed by
        #: layer group, with ``first_block[lg]`` the block of the first entry.
        self.slots: Dict[int, np.ndarray] = {}
        self.first_block: Dict[int, int] = {}
        self.tokens: Optional[np.ndarray] = None
        #: Layer groups whose free slots were short at the allocation: slots evicted ahead (prefree), per group.
        self.prefreed: Dict[int, int] = {}
        #: Layer groups given ready pages by the seam's reserve just before the allocation: pages, per group.
        self.reserved: Dict[int, int] = {}
        #: The stream the cache runs on (allocation, landing, publish): the seam's, or one of the landing's own.
        self.stream = int(seam.stream)

    @classmethod
    def alloc(
        cls,
        seam: Seam,
        scope,
        tokens,
        end: int,
        rewind: int = 0,
        prefree_slice: int = 0,
        match_end: Optional[int] = None,
        stream: Optional[int] = None,
    ) -> Optional["ReceiveSlots"]:
        """Allocate FA slots for the blocks this rank lacks and window slots for the window at ``end`` (+ rewind).

        The cache first matches ``tokens[:end]`` against this rank's tree, and only the blocks
        past the match get fresh slots (a match needs the window at its end, so FA blocks the rank has past its
        deepest window are allocated again; ``publish`` then rebases onto them). Returns None if the GPU cannot give
        the slots now. ``match_end`` caps the local match (tokens), e.g. so that a window tail the tree has only partly
        is landed whole. Work queued on ``stream`` after the allocation follows the fresh slots' previous users. With
        ``prefree_slice`` the slots the allocation lacks are first freed by ``Seam.prefree`` in slices of that many
        pages, so the allocation's own call does not evict thousands of pages at once. ``stream``: the cache's stream
        (the seam's when None). A landing on a stream of its own waits only for the previous users of its own slots,
        never behind another landing's allocation or copies.
        """
        seam.bind_thread()
        rs = cls(seam)
        if stream is not None:
            rs.stream = int(stream)
        rs.tokens = _as_tokens(tokens)
        rs.end, rs.rewind = int(end), int(rewind)
        tpb = seam.tpb
        if rs.end % tpb or rs.end <= 0:
            raise ValueError(f"end must be a positive multiple of {tpb}: {rs.end}")
        limit = rs.end if match_end is None else max(0, min(rs.end, int(match_end)))
        rs.cache, rs.kid = seam.new_cache(scope, rs.tokens[:limit])
        cache = rs.cache
        try:
            matched = int(cache.num_committed_tokens)
            while matched % tpb:
                # the match ends inside a block (the tree holds an earlier prompt that ended there): the commit at
                # publish could not append whole blocks after it ("History length cannot exceed capacity", which
                # then stopped the rank's landings). Match whole blocks only.
                seam.close_cache(cache, rs.kid)
                rs.cache = None
                limit = matched // tpb * tpb
                rs.cache, rs.kid = seam.new_cache(scope, rs.tokens[:limit] if limit > 0 else None)
                cache = rs.cache
                matched = int(cache.num_committed_tokens)
            rs.local = int(cache.num_committed_tokens) // tpb * tpb
            cache.enable_swa_scratch_reuse = False
            if not cache.resume(rs.stream):
                rs.close()
                return None
            hist = max(rs.local, rs.end - rs.rewind)
            nb = rs.end // tpb

            def first(g):  # (the first block a group's fresh slots are for: a window group's live window at hist)
                return rs.local // tpb if g.window is None else max(rs.local // tpb, (hist + 1 - g.window) // tpb)

            if seam.reserve is not None:
                # ready pages first: given back just before the allocation, so it takes them (the prefree below then
                # counts them among the ready free slots)
                for g in seam.layout.groups:
                    got = seam.reserve.give(g.layer_group_id, nb + 1 - first(g))
                    if got:
                        rs.reserved[g.layer_group_id] = got
            if prefree_slice:
                # with prefree_ready: slots still in use by queued work are not counted; the pages evicted ahead stand
                # in for them (the manager hands the ready slots out first)
                free = seam.ready_free_slots() if seam.prefree_ready else seam.free_slots()
                for g in seam.layout.groups:
                    short = (nb + 1 - first(g)) - free[g.layer_group_id]
                    if short > 0:
                        # on no stream (0): the borrow does not wait for the slots' previous users and the release
                        # keeps each slot's own ready event. Borrowing every free slot on the landing's stream and
                        # giving them back there made all of them wait for the slowest one's previous user (often
                        # the executor's step in flight), and KVCM hands out ready slots first only while some are
                        # ready (landings that evicted ahead that way waited p99 240-490 ms, the others < 0.1 ms)
                        seam.prefree(g.layer_group_id, short, prefree_slice, 0)
                        rs.prefreed[g.layer_group_id] = int(short)
            if not cache.resize(rs.end, hist):
                rs.close()
                return None
            for g in seam.layout.groups:
                idx = np.asarray(cache.get_base_page_indices(g.layer_group_id), dtype=np.int64)[:nb]
                # a window group: the live window at history ``hist`` (AttnLifeCycle::getStaleRange); window blocks
                # before ``local`` are the matched tree pages, which hold their bytes already
                f = first(g)
                rs.slots[g.layer_group_id] = idx[f:].copy()
                rs.first_block[g.layer_group_id] = f
                if (rs.slots[g.layer_group_id] < 0).any():
                    raise RuntimeError(
                        f"layer group {g.layer_group_id}: no page for a block to land"
                    )
        except Exception:
            rs.close()
            raise
        return rs

    def publish(self, landed_event=None, slice_blocks: int = 0, suspend: bool = True) -> None:
        """Commit blocks [local, end) into the reuse tree once the bytes have landed. ``landed_event`` (a CUDA event
        handle, e.g. recorded after the copy on the mover's stream) is waited for on the cache's stream first, so the
        pages' ready events cover the copy; without it the caller has already synchronised. With ``slice_blocks`` the
        commit is made in slices of that many blocks, each its own call (the manager's lock is taken per call, so a
        thread waiting for it waits for one slice at most). The cache stays open, suspended unless ``suspend`` is
        False (an active cache locks the same pages; it skips one call over every page): it now holds the chain with its
        rewind tail, until ``close``."""
        if landed_event is not None:
            wait_event(self.stream, landed_event)
        step = (int(slice_blocks) * self.seam.tpb) if slice_blocks else (self.end - self.local)
        for a in range(self.local, self.end, max(step, self.seam.tpb)):
            self.cache.commit(self.tokens[a : min(a + step, self.end)])
        if suspend:
            self.cache.suspend()

    def close(self) -> None:
        if self.cache is not None:
            self.seam.close_cache(self.cache, self.kid)
            self.cache = None
