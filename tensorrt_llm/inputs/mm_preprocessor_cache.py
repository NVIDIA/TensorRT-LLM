# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multimodal preprocessor cache: the preprocessed media items of input processors."""

from __future__ import annotations

import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from blake3 import blake3

from ..logger import logger
from .multimodal_data import MultimodalHasher

_Fields = Mapping[str, torch.Tensor]
# memo(options, compute, split): the preprocessed fields of all items of a
# modality of one request, or None. See `MMPreprocessorCache.memo`.
ItemMemo = Callable[
    [
        object,
        Callable[[Sequence[int]], _Fields],
        Callable[[_Fields, int], "Sequence[_Fields] | None"],
    ],
    "_Fields | None",
]
# observer(hits, misses, evictions, held): what one lookup or store counted,
# and after a store the bytes and the items that the cache holds. See
# `MMPreprocessorCache.set_observer`.
CacheObserver = Callable[[int, int, int, "tuple[int, int] | None"], None]
# A lookup logs the hit rate of its frontend at most this often.
_STATS_LOG_PERIOD_S = 30.0


def split_batched_mm_fields(fields: _Fields, num_items: int) -> Sequence[_Fields] | None:
    """Split fields that hold one entry per item along their first dimension.

    This is the split of a step whose every field is a batch of its items. A
    processor returns it from `split_mm_preprocessor_cache_items`. None, for fields of
    another layout, leaves the items uncached.
    """
    if any(len(tensor) != num_items for tensor in fields.values()):
        return None
    return [
        {name: tensor[index : index + 1] for name, tensor in fields.items()}
        for index in range(num_items)
    ]


class MMPreprocessorCache:
    """Remember what an input processor's item step returns for a media item.

    An entry holds the fields of one item, as the processor's
    `split_mm_preprocessor_cache_items` returned them, in storage of its own. Its key
    holds the item's digest, which the hashing wrapper computes before the
    processor runs, the cache salt of the request and the options that the
    step received, so a request is the same with a cold, a warm or an
    evicting cache. Entries are evicted least recently used first, by the
    bytes they own. They are read only, and a request never shares their
    storage.
    """

    # Charged per entry for its key, its map slot and its tensor objects.
    _ENTRY_OVERHEAD_BYTES = 512

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self._entries: OrderedDict[bytes, tuple[_Fields, int]] = OrderedDict()
        self._bytes = 0
        self._lookups = 0
        self._hits = 0
        self._evictions = 0
        self._uncached: Counter[str] = Counter()
        self._observer: CacheObserver | None = None
        # Time, lookups and hits at the last statistics line.
        self._logged = (time.monotonic(), 0, 0)

    def set_observer(self, observer: CacheObserver) -> None:
        """Report every later lookup and store to `observer`.

        `observer(hits, misses, evictions, held)` receives the items that a
        lookup found and did not find and the entries that a store evicted.
        `held` is the bytes and the items that the cache holds after a
        store, and None for a lookup. A store reports inside the lock, so
        that what the cache holds arrives in the order of the changes: the
        observer must be quick and must not call the cache. The first
        report is what the cache holds now. A server sets an observer to
        export the cache's metrics.
        """
        with self._lock:
            self._observer = observer
            failure = self._notify(observer, 0, 0, 0, (self._bytes, len(self._entries)))
        self._warn(failure)

    @staticmethod
    def _notify(observer: CacheObserver, *report: Any) -> Exception | None:
        """Call the observer and return its failure, which `_warn` logs."""
        try:
            observer(*report)
        except Exception as error:
            return error
        return None

    @staticmethod
    def _warn(failure: Exception | None) -> None:
        # Metrics never fail the request that the cache served. Logged
        # outside the lock.
        if failure is not None:
            logger.warning_once(
                f"Multimodal preprocessor cache metrics failed: {failure!r}",
                key="mm_preprocessor_cache_observer",
            )

    def memo(self, cache_salt: str | None, modality: str, digests: Sequence[str]) -> ItemMemo:
        """Return a memo for one modality of one request, with `digests` in item order.

        Requests share entries only when their `cache_salt` values match.
        None and an empty string select different scopes.

        The processor calls `memo(options, compute, split)` with the options of the step.
        `compute(indices)` processes each distinct missing item once in a single call.
        `split(fields, count)` returns one mapping per item or None for an unsupported layout.
        The memo returns all fields in request order, in storage that the request owns.
        If the memo returns None, the processor runs the step on the whole request.
        """
        bases = [
            MultimodalHasher.serialize_item((b"mm-preprocessor-cache-v1", cache_salt, modality, d))
            for d in digests
        ]

        def fetch(
            options: object,
            compute: Callable[[Sequence[int]], _Fields],
            split: Callable[[_Fields, int], Sequence[_Fields] | None],
        ) -> _Fields | None:
            encoded = MultimodalHasher.try_serialize_item(options, settings=True)
            if encoded is None:
                self.count_uncached("step options")
                return None
            keys = [blake3(base + encoded).digest() for base in bases]
            parts = self._lookup(keys)
            missing: dict[bytes, int] = {}
            for index, key in enumerate(keys):
                if key not in parts:
                    missing.setdefault(key, index)
            if missing:
                fields = compute(list(missing.values()))
                new = split(fields, len(missing))
                if new is None:
                    self.count_uncached("not split")
                    return fields if len(missing) == len(keys) else None
                parts.update(self._store(list(zip(missing, new, strict=True))))
                # One call produced the whole request. If every part views
                # larger storage, _store cloned each part that it kept.
                if len(missing) == len(keys) > 1 and all(
                    tensor.untyped_storage().nbytes() > tensor.nbytes
                    for part in new
                    for tensor in part.values()
                ):
                    return fields
            ordered = [parts[key] for key in keys]
            # New storage also for one item: a part can be an entry, and a
            # request exports its tensors in place.
            return {
                name: torch.cat([part[name] for part in ordered])
                if len(ordered) > 1
                else ordered[0][name].clone()
                for name in ordered[0]
            }

        return fetch

    def _lookup(self, keys: Sequence[bytes]) -> dict[bytes, _Fields]:
        found: dict[bytes, _Fields] = {}
        distinct = dict.fromkeys(keys)
        now = time.monotonic()
        period = None
        with self._lock:
            for key in distinct:
                self._lookups += 1
                entry = self._entries.get(key)
                if entry is not None:
                    self._hits += 1
                    self._entries.move_to_end(key)
                    found[key] = entry[0]
            observer = self._observer
            since, lookups, hits = self._logged
            if now - since >= _STATS_LOG_PERIOD_S:
                self._logged = (now, self._lookups, self._hits)
                period = (
                    self._hits - hits,
                    self._lookups - lookups,
                    len(self._entries),
                    self._bytes,
                    self._evictions,
                )
        if observer is not None:
            self._warn(self._notify(observer, len(found), len(distinct) - len(found), 0, None))
        if period is not None:
            hits, lookups, items, held, evictions = period
            logger.info(
                f"[mm_preprocessor_cache] {hits} of {lookups} items found "
                f"({hits / max(lookups, 1):.1%}) in {now - since:.0f} s; holding "
                f"{items} items, {held} of {self.max_bytes} bytes; "
                f"{evictions} evicted in total"
            )
        return found

    def _store(self, items: Sequence[tuple[bytes, _Fields]]) -> dict[bytes, _Fields]:
        """Keep each new item and return the items as given, for the request.

        An entry owns exactly its bytes: a field that is a view of a larger
        result is copied.
        """
        entries = []
        for key, fields in items:
            size = self._ENTRY_OVERHEAD_BYTES + sum(tensor.nbytes for tensor in fields.values())
            if size > self.max_bytes:
                logger.warning_once(
                    f"A preprocessed media item of {size} bytes is larger than "
                    f"preprocessor_cache_max_bytes ({self.max_bytes}) and is not cached.",
                    key="mm_preprocessor_cache_oversize",
                )
                self.count_uncached("larger than the cache")
                continue
            owned = {
                name: tensor
                if tensor.untyped_storage().nbytes() == tensor.nbytes
                else tensor.clone()
                for name, tensor in fields.items()
            }
            entries.append((key, owned, size))
        failure = None
        with self._lock:
            before = (self._evictions, self._bytes, len(self._entries))
            for key, owned, size in entries:
                # Another request may have stored the same result meanwhile.
                if key in self._entries:
                    continue
                self._entries[key] = (owned, size)
                self._bytes += size
            while self._bytes > self.max_bytes:
                _, (_, evicted) = self._entries.popitem(last=False)
                self._bytes -= evicted
                self._evictions += 1
            after = (self._evictions, self._bytes, len(self._entries))
            if self._observer is not None and after != before:
                # Inside the lock: a report made after it could arrive behind
                # the report of a later store and leave an older value.
                failure = self._notify(self._observer, 0, 0, after[0] - before[0], after[1:])
        self._warn(failure)
        return dict(items)

    def count_uncached(self, reason: str) -> None:
        """Count media that a caching processor handled without the cache."""
        with self._lock:
            self._uncached[reason] += 1
        if reason != "larger than the cache":
            logger.warning_once(
                f"Multimodal preprocessor cache did not cache media: {reason}.",
                key=f"mm_preprocessor_cache_bypass_{reason}",
            )

    def stats(self) -> dict[str, Any]:
        """Return the counters of this cache.

        `uncached` counts, by reason, what a processor that splits its items
        handled without the cache: items for "larger than the cache", and
        requests for the other reasons.
        """
        with self._lock:
            return {
                "max_bytes": self.max_bytes,
                "bytes": self._bytes,
                "entries": len(self._entries),
                "lookups": self._lookups,
                "hits": self._hits,
                "evictions": self._evictions,
                "uncached": dict(self._uncached),
            }
