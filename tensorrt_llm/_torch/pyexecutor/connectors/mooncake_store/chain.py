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
"""Chain mode: the pool as the victim tier of the KV cache manager's host tier.

Switched on by `mooncake_store.host_tier_chain`. The cache runs GPU -> host tier ->
pool: nothing is written to the pool on compute, and a page the host tier drops
is copied out of host memory and put to the pool. Lookups are unchanged, and a
pool hit loads into GPU pages as before.

The manager copies each dropped page into a pinned ring it owns, and a poll
thread here queues completed records for the put threads, which release their
ring slots once the put returns. A page that finds the ring full is not put,
which leaves a gap in its chain's pool copy.

The pool is keyed by the connector's hash chain, the host tier by the manager's
radix keys. The scheduler maps one to the other for every block a request
computes (`map_blocks`), hashing the block's tokens the way the manager does; a
dropped page whose key was never mapped is not put.
Only prompt blocks are mapped, since the manager commits no decode page to the
host tier, and multimodal requests are not mapped.

Exclusive pool (`mooncake_store.exclusive_pool`): a block lives in one tier. A pool
hit that a synchronous load landed in GPU pages has its pool copy removed after a
delay (an asynchronous load keeps it, since its request commits only after its
forward pass), every
host-tier eviction is put without an existence check, and queueing a put
cancels the key's pending removal. A removal is also skipped once the manager
has counted, since the load, a host-tier drop that left no record (a full ring
or a failed hand-off), since that drop may have been this block's only copy.

Only the default lossless cold-page layout is supported.
"""

import collections
import hashlib
import heapq
import queue
import sys
import threading
import time
import traceback
from array import array
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tensorrt_llm.logger import logger

from ..kv_cache_connector import KvCacheConnectorShutdownIncomplete
from ..kv_cache_layout import KvCacheLayout
from .config import DEFAULT_EXCLUSIVE_DELETE_DELAY_S

__all__ = ["HostChain"]

#: Whether radix keys can be hashed here: the manager hashes each block's tokens as little-endian int32.
_PY_KEYS = sys.byteorder == "little" and array("i").itemsize == 4


def _cold_segments(
    manager: Any, layout: KvCacheLayout
) -> Dict[int, Tuple[List[Tuple[int, int]], int]]:
    """Per layer group: the payload's `(offset, size)` ranges inside a cold page, and the page's size.

    The default cold-page codec lays every pool of the group's hot pool group
    back to back at the offset of the pools before it. A region of the layout
    is a byte range of one of those pools' slots, so it lands at that pool's
    offset plus its own offset within the slot. Ranges that touch are joined;
    see `_coalesce_ranges`.
    """
    pools_by_group: Dict[int, List[Tuple[int, int]]] = {}
    for pool_group in manager.impl.pool_group_descs:
        pools = sorted(
            ((int(p.pool_index), int(p.base_address), int(p.slot_bytes)) for p in pool_group.pools)
        )
        for variant in pool_group.slot_desc.variants:
            pools_by_group[int(variant.layer_group_id)] = [(base, size) for _, base, size in pools]

    segments: Dict[int, Tuple[List[Tuple[int, int]], int]] = {}
    for group in layout.groups:
        pools = pools_by_group[group.layer_group_id]
        offsets = []
        cold = 0
        for _, slot_bytes in pools:
            offsets.append(cold)
            cold += slot_bytes
        ranges: List[Tuple[int, int]] = []
        for region in group.regions:
            for (base, slot_bytes), cold_offset in zip(pools, offsets):
                if base <= region.base < base + slot_bytes:
                    within = region.base - base
                    if within + region.size > slot_bytes:
                        raise ValueError(
                            f"chain: region at {region.base:#x} of layer group "
                            f"{group.layer_group_id} runs past its pool slot"
                        )
                    ranges.append((cold_offset + within, int(region.size)))
                    break
            else:
                raise ValueError(
                    f"chain: region at {region.base:#x} of layer group {group.layer_group_id} "
                    "lies in none of its pool group's pools"
                )
        if sum(size for _, size in ranges) != group.bytes_per_page:
            raise ValueError(
                f"chain: layer group {group.layer_group_id} maps "
                f"{sum(size for _, size in ranges)} B of a {group.bytes_per_page} B page"
            )
        segments[group.layer_group_id] = (_coalesce_ranges(ranges), cold)
    return segments


def _coalesce_ranges(ranges: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """`ranges` with each range that starts where the one before it ends joined to that one.

    A put stores its ranges back to back as one object, so joining them stores the same bytes from fewer
    buffers. Only neighbours in order are joined, which keeps the bytes in the order a load reads them back.
    """
    merged: List[Tuple[int, int]] = []
    for offset, size in ranges:
        if merged and merged[-1][0] + merged[-1][1] == offset:
            merged[-1] = (merged[-1][0], merged[-1][1] + size)
        else:
            merged.append((offset, size))
    return merged


class HostChain:
    """Writes the pages the host tier drops to the pool."""

    #: Longest a put waits for a removal of its key in flight before it is requeued.
    _INFLIGHT_PUT_WAIT_S = 5.0
    #: The pinned ring requested from the manager, and the threads putting from it.
    _RING_BYTES = 24 << 30
    _NUM_PUT_THREADS = 6
    #: Radix keys remembered for blocks a request computed. The radix-key maps are ordinary heap, under 1 GiB each
    #: at this cap, so they come out of the node's reserve rather than any pinned budget.
    _MAX_KEYS = 4_000_000
    #: Seconds between counter logs.
    _STATS_INTERVAL_S = 60.0
    #: Exclusive pool: a removal the master refused, as it refuses one inside its read lease, is retried.
    _DELETE_RETRY_S = 1.5
    _DELETE_TRIES = 4
    #: Mooncake's code for a key that is no longer in the pool.
    _OBJECT_NOT_FOUND = -704
    #: Mooncake's code for a removal refused because a read lease still covers the key.
    _OBJECT_HAS_LEASE = -706

    def __init__(
        self,
        worker: Any,
        manager: Any,
        layout: KvCacheLayout,
        *,
        exclusive: bool = False,
        delete_delay_s: float = DEFAULT_EXCLUSIVE_DELETE_DELAY_S,
        put_config: Any = None,
    ) -> None:
        """Set up and register the ring, and start the poll and put threads.

        Args:
            worker: The connector worker whose store and key namespaces the chain uses.
            manager: The KV cache manager whose host tier the chain puts behind.
            layout: The KV cache layout the worker registered.
            exclusive: Remove a loaded block's pool copy; see the module docstring.
            delete_delay_s: Seconds from a load to the first try at removing its pool copy
                (`mooncake_store.exclusive_delete_delay_s`).
            put_config: The `mooncake.store.ReplicateConfig` every put passes, the one the
                worker's own puts share (`soft_pin_ttl_ms`), or None for the store's defaults.
        """
        self._worker = worker
        self._manager = manager
        self._store = worker._store
        self._rank = worker._rank
        self._tokens_per_block = int(layout.tokens_per_block)
        self._segments = self.checked_segments(manager, layout)
        self._stop = False
        # Whether the put threads were told to stop.
        self._stop_sent = False
        self._ring = None
        self._batch_size = int(worker._config.transfer_batch_size)
        self._put_options = () if put_config is None else (put_config,)

        # Radix key -> connector block hash, oldest first; owned by the executor thread.
        self._keys: "OrderedDict[bytes, bytes]" = OrderedDict()
        self._max_keys = self._MAX_KEYS
        # Request id -> blocks already mapped.
        self._mapped: Dict[int, int] = {}
        # Request id -> how its radix keys continue: ["py", scope root, next block ordinal, last key] when hashed
        # here, or [native iterator, tokens it covers, next block ordinal it yields]. A request's tokens are hashed
        # once rather than from token 0 on every step.
        self._key_iters: Dict[int, list] = {}
        # Scope root + connector block hash -> radix key, oldest first, so a prefix an earlier request mapped is not
        # hashed again.
        self._rev: "OrderedDict[bytes, bytes]" = OrderedDict()

        self._queue: "queue.Queue" = queue.Queue()
        self._stats_lock = threading.Lock()
        self._stats = self._zero_stats()
        # Seconds between counter logs; None logs nothing.
        self._interval = self._STATS_INTERVAL_S
        self._last_log = time.monotonic()
        self._log_lock = threading.Lock()

        from tensorrt_llm.runtime.kv_cache_manager_v2 import sequence_to_blockchain_keys

        self._blockchain_keys = sequence_to_blockchain_keys
        # Several put threads drain the shared queue, so pool puts keep up with evictions and the ring does not fill.
        self._num_put_threads = self._NUM_PUT_THREADS
        self._threads: List[threading.Thread] = []
        self._poller: Optional[threading.Thread] = None
        self._exclusive = exclusive
        #: The rank's CUDA device, which the put threads select: a new thread
        #: starts on device 0, where an NVLink copy would otherwise run.
        self._device_index = getattr(worker, "_device_index", None)
        self._delete_delay_s = delete_delay_s
        self._delete_retry_s = self._DELETE_RETRY_S
        self._delete_max_tries = self._DELETE_TRIES
        # Heap of (due, loaded_at, key, tries), earliest due first.
        self._pending_deletes: List[Tuple[float, float, str, int]] = []
        self._delete_lock = threading.Lock()
        self._delete_cv = threading.Condition(self._delete_lock)
        self._inflight_del: set = set()  # keys whose remove is in flight (under _delete_lock)
        self._reput: "OrderedDict[str, float]" = OrderedDict()  # key -> time last queued for a put
        # Removals of each key still pending, so a mark outlives them.
        self._pending_count: "collections.Counter" = collections.Counter()
        # Latest (due, loaded_at) for a key already in `_pending_deletes` that was loaded again.
        self._pending_reschedule: Dict[str, Tuple[float, float]] = {}
        self._put_codes: "collections.Counter" = collections.Counter()
        self._delete_codes: "collections.Counter" = collections.Counter()
        self._deleter: Optional[threading.Thread] = None
        # The manager's counts of host-tier drops that left no record, and the latest time one was seen to move.
        self._lost_drops = self._read_lost_drops()
        self._drop_lost_at = float("-inf")
        # Whether any removal succeeded on this rank, to tell a lease that outlives every retry from a busy key.
        self._removed_any = False

        # Threads are built before the ring is registered, so a failure to build one leaves nothing registered,
        # and start only once it is, so a failed set-up leaves nothing running.
        self._threads = [
            threading.Thread(
                target=self._drain, name=f"mooncake-store-chain-{self._rank}-{i}", daemon=True
            )
            for i in range(self._num_put_threads)
        ]
        self._poller = threading.Thread(
            target=self._ring_poll, name=f"mooncake-store-chain-poll-{self._rank}", daemon=True
        )
        if self._exclusive:
            self._deleter = threading.Thread(
                target=self._delete_loop,
                name=f"mooncake-store-excl-delete-{self._rank}",
                daemon=True,
            )
        hand_off = self._set_up_ring(manager)
        try:
            for thread in self._threads + [
                t for t in (self._poller, self._deleter) if t is not None
            ]:
                thread.start()
            logger.info(
                f"mooncake-store chain rank {self._rank}: pool written on host-tier eviction, not on compute; "
                f"{hand_off}, {self._num_put_threads} put threads"
                f"{f', exclusive (remove {self._delete_delay_s:g} s after a load)' if self._exclusive else ''}"
            )
        except BaseException as error:
            # Stop the threads that did start and hand the ring back: the worker gets no chain to shut down.
            if not self.shutdown():
                # The store still holds the ring, so the executor has to keep the KV cache manager that owns it.
                raise KvCacheConnectorShutdownIncomplete(
                    f"mooncake-store chain rank {self._rank}: start-up failed and the host-drop ring "
                    "is still registered"
                ) from error
            raise

    @staticmethod
    def checked_segments(
        manager: Any, layout: KvCacheLayout
    ) -> Dict[int, Tuple[List[Tuple[int, int]], int]]:
        """The cold-page segments the chain puts, checked against the manager's cold pages.

        Raises:
            ValueError: When a layer group's cold page is not laid out as the default codec lays it.
        """
        segments = _cold_segments(manager, layout)
        for layer_group_id, (_, cold) in segments.items():
            # The offsets assume the default cold-page codec's layout; its size is the check.
            if cold != manager.impl.cold_page_bytes(layer_group_id):
                raise ValueError(
                    f"chain: layer group {layer_group_id}'s cold page is "
                    f"{manager.impl.cold_page_bytes(layer_group_id)} B, not the {cold} B its pools add up to"
                )
        return segments

    def _set_up_ring(self, manager: Any) -> str:
        """Set up the manager's ring and register it with the store; describes it."""
        # The manager copies with a kernel where the device offers one, and with a host callback otherwise.
        addr, ring_slot, ring_n, kernel = manager.impl.host_drop_ring(self._RING_BYTES)
        status = self._store.register_buffer(addr, ring_slot * ring_n)
        if status != 0:
            raise RuntimeError(
                f"chain: register_buffer of the host-drop ring failed with status {status}"
            )
        self._ring = (int(addr), int(ring_slot), int(ring_n))
        return f"ring {ring_n} x {ring_slot} B, copy={'kernel' if kernel else 'hostfn'}"

    @classmethod
    def pinned_bytes(cls) -> int:
        """Host memory the chain pins: the ring it asks the manager for."""
        return cls._RING_BYTES

    @property
    def exclusive(self) -> bool:
        """Whether a pool hit removes the block's pool copy (see the module docstring)."""
        return self._exclusive

    @staticmethod
    def _zero_stats() -> Dict[str, int]:
        return dict.fromkeys(
            (
                "drops",
                "handed",
                "partial",
                "unmapped",
                "nogroup",
                "put_new",
                "put_present",
                "put_failed",
                "mapped_blocks",
                "map_known_blocks",
                "map_hashed_blocks",
                "map_native_requests",
                "unmapped_requests",
                "ring_errors",
                "excl_loaded",
                "excl_deleted",
                "excl_delete_retry",
                "excl_delete_failed",
                "excl_delete_canceled",
                "excl_put_deferred",
                "excl_kept_after_lost_drop",
            ),
            0,
        )

    def count(self, **deltas: int) -> None:
        """Add to the counters (thread-safe)."""
        with self._stats_lock:
            for name, value in deltas.items():
                self._stats[name] += value

    # ---- scheduler side (executor thread) ----

    def map_blocks(
        self, request_id: int, tokens: Sequence[int], hashes: Sequence[bytes], upto: int
    ) -> List[Tuple[bytes, bytes]]:
        """(radix key, connector hash) of every block below `upto` the request computed since the last call.

        Runs where the scheduler adapter lives (rank 0 under tensor parallelism, every owner under attention DP). The
        pairs travel in the iteration's connector metadata, so every rank, tensor-parallel followers included, applies
        them in `apply_map` and can name its own dropped shard in the pool.
        """
        start = self._mapped.get(request_id, 0)
        upto = min(upto, len(hashes), len(tokens) // self._tokens_per_block)
        if upto <= start:
            return []
        kv = self._manager.kv_cache_map.get(request_id)
        if kv is None:
            self.count(unmapped_requests=1)
            return []
        if _PY_KEYS:
            pairs = self._map_blocks_py(request_id, kv, tokens, hashes, start, upto)
            if pairs is not None:
                self._mapped[request_id] = upto
                return pairs
            self.count(map_native_requests=1)
        tpb = self._tokens_per_block
        it = self._key_iters.get(request_id)
        if it is None or upto * tpb > it[1] or it[2] > start:
            # New request, or its tokens grew past the iterator's copy: one iterator over every full block known now
            # (a context request's whole prompt), positioned at block 0.
            full = len(tokens) // tpb
            keys = self._blockchain_keys(tpb, kv.reuse_scope, list(tokens[: full * tpb]))
            next(keys, None)  # the root labels no block
            it = [keys, full * tpb, 0]
            self._key_iters[request_id] = it
        pairs: List[Tuple[bytes, bytes]] = []
        keys = it[0]
        while it[2] < upto:
            _, key = next(keys)
            if it[2] >= start:
                pairs.append((bytes(key), hashes[it[2]]))
            it[2] += 1
        self._mapped[request_id] = upto
        return pairs

    def _map_blocks_py(
        self,
        request_id: int,
        kv: Any,
        tokens: Sequence[int],
        hashes: Sequence[bytes],
        start: int,
        upto: int,
    ) -> Optional[List[Tuple[bytes, bytes]]]:
        """`map_blocks` hashing here, bit-identical to the manager; None leaves the request to its generator.

        A block's radix key is the SHA-256 of its parent's key followed by the block's tokens as little-endian int32.
        A block an earlier request mapped under the same scope root and connector hash has the same tokens, so its
        key is reused instead.
        """
        tpb = self._tokens_per_block
        rev = self._rev
        it = self._key_iters.get(request_id)
        if it is not None and it[0] != "py":
            return None  # this request already runs on the manager's generator
        if it is None or it[2] > start:
            root = bytes(next(self._blockchain_keys(tpb, kv.reuse_scope, []))[1])
            it = ["py", root, 0, root]
            self._key_iters[request_id] = it
        root, nb, prev = it[1], it[2], it[3]
        pairs: List[Tuple[bytes, bytes]] = []
        known = nb
        while nb < upto:
            key = rev.get(root + hashes[nb])
            if key is None:
                break
            if nb >= start:
                pairs.append((key, hashes[nb]))
            prev = key
            nb += 1
        if nb > known:
            self.count(map_known_blocks=nb - known)
            it[2], it[3] = nb, prev
        if nb < upto:
            try:
                ids = array("i", tokens[nb * tpb : upto * tpb])
            except (TypeError, OverflowError, ValueError):
                ids = None
            if ids is None or len(ids) != (upto - nb) * tpb or min(ids) < 0:
                # Not plain int32 token ids (the manager reads a negative id as a digest handle).
                self._key_iters.pop(request_id, None)
                return None
            raw = memoryview(ids).cast("B")
            step = 4 * tpb
            for offset, block in enumerate(range(nb, upto)):
                digest = hashlib.sha256(prev)
                digest.update(raw[offset * step : (offset + 1) * step])
                prev = digest.digest()
                rev[root + hashes[block]] = prev
                if block >= start:
                    pairs.append((prev, hashes[block]))
            while len(rev) > self._max_keys:
                rev.popitem(last=False)
            self.count(map_hashed_blocks=upto - nb)
            it[2], it[3] = upto, prev
        return pairs

    def apply_map(self, pairs: Sequence[Tuple[bytes, bytes]]) -> None:
        """Remember radix key -> connector hash for blocks computed this iteration (every rank)."""
        for key, block_hash in pairs:
            self._keys[key] = block_hash
            self._keys.move_to_end(key)
        while len(self._keys) > self._max_keys:
            self._keys.popitem(last=False)
        self.count(mapped_blocks=len(pairs))
        # Also from here, so the counters show up even while nothing drops.
        self._maybe_log()

    def forget(self, request_id: int) -> None:
        """Drop a finished or reset request's mapping state."""
        self._mapped.pop(request_id, None)
        self._key_iters.pop(request_id, None)

    def _note_put(self, key: str) -> None:
        if not self._exclusive:
            return
        # A removal scheduled before this put is canceled when it comes due; see `_delete_step`.
        with self._delete_lock:
            self._reput[key] = time.monotonic()
            self._reput.move_to_end(key)

    # ---- put threads ----

    def _drain(self) -> None:
        while True:
            items = [self._queue.get()]
            if items[0] is None:
                self._discard_queued()
                return
            while len(items) < self._batch_size:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    self._queue.put(None)
                    break
                items.append(item)
            deferred: List[tuple] = []
            try:
                if self._device_index is not None:
                    import torch

                    torch.cuda.set_device(self._device_index)
                if self._exclusive:
                    # Every eviction is put; a key still present comes back as an error code and costs no space.
                    present = [0] * len(items)
                else:
                    present = self._store.batch_is_exist([item[0] for item in items])
                pending = [i for i, status in enumerate(present) if status != 1]
                new = failed = 0
                if pending and self._exclusive:
                    # A put of a key whose remove is in flight would be refused as present and then lose the
                    # page to the remove: wait (bounded) for those removes, and requeue what is still in flight.
                    pending_keys = {items[i][0] for i in pending}
                    deadline = time.monotonic() + self._INFLIGHT_PUT_WAIT_S
                    with self._delete_cv:
                        while self._inflight_del & pending_keys and time.monotonic() < deadline:
                            self._delete_cv.wait(0.05)
                        busy = self._inflight_del & pending_keys
                    if busy:
                        deferred = [items[i] for i in pending if items[i][0] in busy]
                        pending = [i for i in pending if items[i][0] not in busy]
                        self.count(excl_put_deferred=len(deferred))
                if pending:
                    results = list(
                        self._store.batch_put_from_multi_buffers(
                            [items[i][0] for i in pending],
                            [items[i][1] for i in pending],
                            [items[i][2] for i in pending],
                            *self._put_options,
                        )
                    )
                    bad = [r for r in results if not isinstance(r, int) or r < 0]
                    failed = len(bad)
                    if failed:
                        logger.warning_once(
                            f"mooncake-store chain rank {self._rank}: puts to the pool are failing; "
                            "the chain stats count them",
                            key="mooncake-store-chain-put-failed",
                        )
                    new = len(pending) - failed
                    if self._exclusive and failed:
                        with self._stats_lock:
                            self._put_codes.update(bad)
                self.count(
                    put_new=new,
                    put_failed=failed,
                    put_present=len(items) - len(pending) - len(deferred),
                )
            except Exception as exc:
                logger.error(
                    f"mooncake-store chain rank {self._rank}: dropped a put batch: "
                    f"{type(exc).__name__}: {exc}"
                )
                self.count(put_failed=len(items))
            finally:
                if self._stop and deferred:
                    # Nothing takes a requeued item once shutdown started: give its slot back now.
                    self.count(put_failed=len(deferred))
                    deferred = []
                # A deferred item keeps its slot and goes back on the queue.
                done = [item[3] for item in items if not any(item is d for d in deferred)]
                if done:
                    self._release_ring(done)
                for item in deferred:
                    self._queue.put(item)
            self._maybe_log()

    def _discard_queued(self) -> None:
        """Return the slots of every queued put, for a thread that is stopping."""
        items, stops = [], 0
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is None:
                stops += 1
            else:
                items.append(item)
        for _ in range(stops):
            self._queue.put(None)
        if not items:
            return
        self.count(put_failed=len(items))
        self._release_ring([item[3] for item in items])

    # ---- exclusive pool: remove on load (load threads -> deleter thread) ----

    def on_loaded(self, keys: Sequence[str]) -> None:
        """Pages that landed in GPU pages from the pool: schedule their pool copies for removal."""
        if not self._exclusive or not keys:
            return
        unique_keys = list(dict.fromkeys(keys))
        now = time.monotonic()
        due = now + self._delete_delay_s
        scheduled = 0
        with self._delete_lock:
            for key in unique_keys:
                if self._pending_count[key] > 0:
                    prev = self._pending_reschedule.get(key)
                    if prev is None:
                        self._pending_reschedule[key] = (due, now)
                    else:
                        self._pending_reschedule[key] = (max(prev[0], due), max(prev[1], now))
                else:
                    heapq.heappush(self._pending_deletes, (due, now, key, 0))
                    self._pending_count[key] = 1
                    scheduled += 1
        if scheduled:
            self.count(excl_loaded=scheduled)

    def _remove(self, keys: List[str]) -> List[int]:
        batch = getattr(self._store, "batch_remove", None)
        if batch is not None:
            try:
                out = batch(keys)
                if isinstance(out, (list, tuple)) and len(out) == len(keys):
                    return [int(c) if isinstance(c, int) else -1 for c in out]
            except Exception as exc:
                logger.error(
                    f"mooncake-store chain rank {self._rank}: batch_remove failed: "
                    f"{type(exc).__name__}: {exc}"
                )
        codes = []
        for key in keys:
            try:
                code = self._store.remove(key)
                codes.append(int(code) if isinstance(code, int) else -1)
            except Exception:
                codes.append(-1)
        return codes

    def _delete_loop(self) -> None:
        errors = 0
        while not self._stop:
            try:
                busy = self._delete_step(time.monotonic())
            except Exception as exc:
                # Only this thread drains and prunes the removal bookkeeping, so a failed step must not end it.
                errors += 1
                if errors <= 20 or errors % 10000 == 0:
                    logger.error(
                        f"mooncake-store chain rank {self._rank}: a removal step failed (#{errors}): "
                        f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
                    )
                busy = False
            if not busy:
                time.sleep(0.05)
            self._maybe_log()

    def _read_lost_drops(self) -> Optional[Tuple[int, int]]:
        """The manager's (ring full, failed hand-off) drop counts, or None when they cannot be read."""
        try:
            stats = self._manager.impl.host_drop_stats()
            return int(stats["ring_full"]), int(stats["errors"])
        except Exception:
            return None

    def _delete_step(self, now: float) -> bool:
        """Remove the pool copies due at `now`; whether any were due.

        A copy is kept when a put followed its load, or when the manager counted a host-tier drop that left no
        record (a full ring or a failed hand-off) since the load: that drop may have been the block's only copy.
        """
        horizon = self._delete_delay_s + self._delete_max_tries * self._delete_retry_s + 5.0
        lost = self._read_lost_drops()
        if lost is None or lost != self._lost_drops:
            self._lost_drops = lost
            self._drop_lost_at = max(self._drop_lost_at, now)
        due_items = []
        popped = 0
        with self._delete_lock:
            while self._pending_deletes and self._pending_deletes[0][0] <= now and popped < 4096:
                item = heapq.heappop(self._pending_deletes)
                popped += 1
                key = item[2]
                rescheduled = self._pending_reschedule.pop(key, None)
                if rescheduled is not None:
                    new_due = max(rescheduled[0], item[0])
                    new_loaded_at = max(rescheduled[1], item[1])
                    if new_due > now:
                        heapq.heappush(self._pending_deletes, (new_due, new_loaded_at, key, 0))
                        continue
                    item = (new_due, new_loaded_at, key, 0)
                self._pending_count[key] -= 1
                if self._pending_count[key] <= 0:
                    del self._pending_count[key]
                due_items.append(item)
            has_more_due = bool(self._pending_deletes and self._pending_deletes[0][0] <= now)
            live = []
            canceled = kept = 0
            for item in due_items:
                reput_at = self._reput.get(item[2])
                if reput_at is not None and reput_at >= item[1]:
                    canceled += 1  # evicted again after the load: the put brings a fresh copy
                elif item[1] <= self._drop_lost_at:
                    kept += 1
                else:
                    live.append(item)
            self._inflight_del.update(item[2] for item in live)
            # Pruned only after the due batch was checked against its marks. A mark outlives every removal of its
            # key still pending or in flight; such a mark is stepped over, so it holds no older mark back.
            expired = []
            for key, t in self._reput.items():
                if now - t <= horizon or len(expired) >= 4096:
                    break
                if key not in self._inflight_del and key not in self._pending_count:
                    expired.append(key)
            for key in expired:
                del self._reput[key]
        if canceled or kept:
            self.count(excl_delete_canceled=canceled, excl_kept_after_lost_drop=kept)
        if not live:
            return bool(due_items) or has_more_due
        try:
            codes = self._remove([item[2] for item in live])
        finally:
            # A put waits on these keys; it must not keep waiting on a removal no longer in flight.
            with self._delete_lock:
                for item in live:
                    self._inflight_del.discard(item[2])
                self._delete_cv.notify_all()
        deleted = retry = failed = 0
        leased_out = False
        again = []
        for item, code in zip(live, codes):
            if code == 0:
                deleted += 1
                continue
            if code == self._OBJECT_NOT_FOUND:
                continue
            if item[3] + 1 < self._delete_max_tries:
                retry += 1
                again.append((now + self._delete_retry_s, item[1], item[2], item[3] + 1))
            else:
                failed += 1
                leased_out = leased_out or code == self._OBJECT_HAS_LEASE
                with self._stats_lock:
                    self._delete_codes[code] += 1
        self._removed_any = self._removed_any or deleted > 0
        if leased_out and not self._removed_any:
            last_try = self._delete_delay_s + (self._delete_max_tries - 1) * self._delete_retry_s
            logger.warning_once(
                f"mooncake-store chain rank {self._rank}: exclusive_pool removals are refused by a read lease "
                f"through their last try, {last_try:g} s after the load, so pool copies are kept. Keep the "
                f"master's --default_kv_lease_ttl below {int(last_try * 1000)} ms for exclusive_pool to remove them.",
                key="mooncake-store-chain-lease-outlives-removal",
            )
        if again:
            with self._delete_lock:
                for item in again:
                    key = item[2]
                    if self._pending_count[key] > 0:
                        retry -= 1
                        continue
                    heapq.heappush(self._pending_deletes, item)
                    self._pending_count[key] = 1
        self.count(excl_deleted=deleted, excl_delete_retry=retry, excl_delete_failed=failed)
        return True

    # ---- asynchronous hand-off: ring poll thread ----

    def _release_ring(self, slots: Sequence[int]) -> None:
        try:
            self._manager.impl.release_host_drop_slots(list(slots))
        except Exception as exc:
            self.count(ring_errors=1)
            logger.error(
                f"mooncake-store chain rank {self._rank}: release of {len(slots)} ring slots failed: {exc}"
            )

    def _ring_poll(self) -> None:
        addr, ring_slot, _ = self._ring
        impl = self._manager.impl
        errors = 0
        while not self._stop:
            try:
                records = impl.drain_host_drops(4096)
            except Exception as exc:
                errors += 1
                self.count(ring_errors=1)
                if errors <= 20 or errors % 10000 == 0:
                    logger.error(
                        f"mooncake-store chain rank {self._rank}: ring drain failed (#{errors}): "
                        f"{type(exc).__name__}: {exc}"
                    )
                time.sleep(0.05)
                continue
            if not records:
                time.sleep(0.002)
                self._maybe_log()
                continue
            handed = partial = unmapped = nogroup = 0
            release = []
            for record in records:
                # Each record on its own: one that fails leaves the others queued or released.
                slot = None
                try:
                    key, layer_group_id, num_tokens, slot, size = record
                    if num_tokens != self._tokens_per_block:
                        partial += 1
                        release.append(slot)
                        continue
                    block_hash = self._keys.get(key)
                    if block_hash is None:
                        unmapped += 1
                        release.append(slot)
                        continue
                    entry = self._segments.get(layer_group_id)
                    namespace = self._worker._namespaces.get(layer_group_id)
                    if entry is None or namespace is None or entry[1] > size:
                        nogroup += 1
                        release.append(slot)
                        continue
                    ranges, _ = entry
                    base = addr + slot * ring_slot
                    self._note_put(namespace.key(block_hash))
                    self._queue.put(
                        (
                            namespace.key(block_hash),
                            [base + offset for offset, _ in ranges],
                            [length for _, length in ranges],
                            slot,
                        )
                    )
                    handed += 1
                except Exception as exc:
                    errors += 1
                    self.count(ring_errors=1)
                    if isinstance(slot, int):
                        release.append(slot)
                    if errors <= 20 or errors % 10000 == 0:
                        logger.error(
                            f"mooncake-store chain rank {self._rank}: ring record handling failed (#{errors}): "
                            f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
                        )
            if release:
                self._release_ring(release)
            self.count(
                drops=len(records),
                handed=handed,
                partial=partial,
                unmapped=unmapped,
                nogroup=nogroup,
            )
            self._maybe_log()

    # ---- stats ----

    def _maybe_log(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_log < self._interval:
            return
        with self._log_lock:
            if not force and now - self._last_log < self._interval:
                return
            self._last_log = now
            try:
                self._log_stats()
            except Exception as exc:  # noqa: BLE001 - a counter log must not end a thread or a shutdown
                logger.warning_once(
                    f"mooncake-store chain rank {self._rank}: logging the chain stats failed: "
                    f"{type(exc).__name__}: {exc}",
                    key="mooncake-store-chain-stats-log-failed",
                )

    def _log_stats(self) -> None:
        """Log the counters since start, and the manager's own."""
        with self._stats_lock:
            stats = dict(self._stats)
            put_codes, delete_codes = dict(self._put_codes), dict(self._delete_codes)
        try:
            manager_stats = self._manager.impl.host_drop_stats()
            manager_text = " manager: " + " ".join(f"{k}={v}" for k, v in manager_stats.items())
        except Exception as exc:
            manager_text = f" manager: unavailable ({type(exc).__name__})"
        excl_text = ""
        if self._exclusive:
            with self._delete_lock:
                pending = len(self._pending_deletes)
            excl_text = (
                f" pending_removes={pending} put_fail_codes={put_codes}"
                f" remove_fail_codes={delete_codes}"
            )
        logger.info(
            f"mooncake-store chain stats: rank {self._rank} "
            + " ".join(f"{name}={value}" for name, value in stats.items())
            + f" keys={len(self._keys)} queued={self._queue.qsize()}"
            + excl_text
            + manager_text
        )

    def shutdown(self) -> bool:
        """Stop every thread and hand the ring's registration back to the store.

        Returns:
            Whether everything stopped. When a thread is still running or the
            ring is still registered, the store must stay open and the manager
            must not free the ring.
        """
        self._stop = True
        # A start-up that failed part-way leaves some threads unstarted; there is nothing to stop in those.
        threads = [
            t
            for t in self._threads + [self._poller, self._deleter]
            if t is not None and t.ident is not None
        ]
        poller_started = self._poller is not None and self._poller.ident is not None
        # The poller queues what it drained, so it stops before the put threads that release those slots.
        if poller_started:
            self._poller.join(timeout=30)
        if not self._stop_sent and not (poller_started and self._poller.is_alive()):
            self._stop_sent = True
            for thread in self._threads:
                if thread.ident is not None:
                    self._queue.put(None)
        for thread in threads:
            if not self._stop_sent and thread in self._threads:
                # A put thread stops only on its stop marker, which a later call sends once the poller is done.
                continue
            thread.join(timeout=30)
        self._maybe_log(force=True)
        alive = [thread.name for thread in threads if thread.is_alive()]
        if alive:
            # A put still running reads its ring slot, so the ring stays registered.
            logger.error(
                f"mooncake-store chain rank {self._rank}: {', '.join(alive)} did not stop; "
                "leaving the ring registered"
            )
            return False
        if self._ring is not None:
            try:
                status = self._store.unregister_buffer(self._ring[0])
            except Exception as exc:  # noqa: BLE001 - reported as a ring still registered
                logger.error(
                    f"mooncake-store chain rank {self._rank}: unregistering the host-drop ring raised "
                    f"{type(exc).__name__}: {exc}"
                )
                return False
            if status != 0:
                logger.error(
                    f"mooncake-store chain rank {self._rank}: unregistering the host-drop ring "
                    f"failed with status {status}"
                )
                return False
            self._ring = None
        return True
