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

ItemFields = Mapping[str, torch.Tensor]
# memo(options, compute, split): the preprocessed fields of all items of a
# modality of one request, or None. See `MMPreprocessorCache.memo`.
ItemMemo = Callable[
    [
        Sequence[object],
        Callable[[Sequence[int]], ItemFields],
        Callable[[ItemFields, int], "Sequence[ItemFields] | None"],
    ],
    "ItemFields | None",
]
# observer(hits, misses, evictions, held): what one lookup or store counted,
# and after a store the bytes and the items that the cache holds. See
# `MMPreprocessorCache.set_observer`.
CacheObserver = Callable[[int, int, int, "tuple[int, int] | None"], None]
# A lookup logs the hit rate of its frontend at most this often.
_STATS_LOG_PERIOD_S = 30.0


def _canonical_encoding(settings: object) -> bytes | None:
    """Return the encoding by which the item hasher keys settings, or None.

    The hasher gives settings without one a random scope, so they key no entry.
    """
    try:
        return b"".join(MultimodalHasher._iter_serialized_item(settings, settings=True))
    except (TypeError, ValueError, OverflowError, RuntimeError):
        return None


def split_batched_mm_fields(fields: ItemFields, num_items: int) -> Sequence[ItemFields] | None:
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
    _ENTRY_OVERHEAD = 512

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self._entries: OrderedDict[bytes, tuple[ItemFields, int]] = OrderedDict()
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
        """Return the item-step memo of one request for the items of a modality.

        `digests` are the item digests of the request, in modality-local
        order. Items are shared only between requests with the same
        `cache_salt`, where none differs from an empty one, as for the
        encoder cache.

        The common item step calls `memo(options, compute, split)` once, in
        place of the step on all items. `options[i]` holds every value that
        the step reads for item `i` besides the item. `compute(indices)`
        runs the step once on those items, which have equal options, and
        `split(fields, count)` returns its result as one mapping per item,
        or None when the processor does not split it. The memo returns the
        fields of all items, in order and in storage that the request owns:
        items that the cache holds are not computed, the others go through
        one `compute` call per distinct options, and an item that the
        request holds twice is computed once. It returns None when it cannot
        serve the request, which then runs the step as without the cache.
        """
        bases = [
            MultimodalHasher.serialize_item((b"mm-preprocessor-cache-v1", cache_salt, modality, d))
            for d in digests
        ]

        def fetch(
            options: Sequence[object],
            compute: Callable[[Sequence[int]], ItemFields],
            split: Callable[[ItemFields, int], Sequence[ItemFields] | None],
        ) -> ItemFields | None:
            # The items of a request mostly share one options object.
            encoded: dict[int, bytes | None] = {}
            for item_options in options:
                if id(item_options) not in encoded:
                    encoded[id(item_options)] = _canonical_encoding(item_options)
            if None in encoded.values():
                # Options without a canonical encoding key no entry.
                self.count_uncached("step options")
                return None
            keys = [
                blake3(base + encoded[id(item_options)]).digest()
                for base, item_options in zip(bases, options, strict=True)
            ]
            parts = self._lookup(keys)
            groups: dict[bytes, list[int]] = {}
            grouped = set(parts)
            for index, key in enumerate(keys):
                if key not in grouped:
                    grouped.add(key)
                    groups.setdefault(encoded[id(options[index])], []).append(index)
            computed: list[tuple[bytes, ItemFields]] = []
            for indices in groups.values():
                fields = compute(indices)
                new = split(fields, len(indices))
                if new is None:
                    # Not split, so not cached. One call for every item is
                    # the request's result, as without the cache.
                    self.count_uncached("not split")
                    return fields if len(indices) == len(keys) else None
                computed += zip((keys[index] for index in indices), new, strict=True)
            parts.update(self._store(computed))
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

    def _lookup(self, keys: Sequence[bytes]) -> dict[bytes, ItemFields]:
        found: dict[bytes, ItemFields] = {}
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

    def _store(self, items: Sequence[tuple[bytes, ItemFields]]) -> dict[bytes, ItemFields]:
        """Keep each new item and return the items as given, for the request.

        An entry owns exactly its bytes: a field that is a view of a larger
        result is copied.
        """
        entries = []
        for key, fields in items:
            size = self._ENTRY_OVERHEAD + sum(tensor.nbytes for tensor in fields.values())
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
