# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple
from weakref import ref

import numpy as np
import torch


class _Entry(NamedTuple):
    target: ref[torch.Tensor]
    extent: tuple[int, int] | None
    live: np.ndarray
    serials: np.ndarray | None


class PageTableBounds:
    """Track the columns past which each destination row holds BAD_PAGE_INDEX.

    Eager metadata uses disjoint buffers. Manager destinations and decode graph
    buckets can share storage. Each write must invalidate the overlapping views.
    """

    def __init__(
        self,
        *,
        track_overlaps: bool = False,
        allow_same_view: bool = False,
        shared_prefixes: bool = False,
    ) -> None:
        """Track writes to overlapping views if track_overlaps is set.

        Set allow_same_view to reuse bounds across identical views of the same storage.
        """
        # Graph tables for one owner are fixed views starting at the same address.
        # Keep only the last writer per prefix. Identity checks below reject other
        # shapes, and forgetting a failed write also drops the previous view.
        if shared_prefixes and track_overlaps:
            raise ValueError("Prefix tracking requires fixed, unshifted views")
        self._key = torch.Tensor.data_ptr if shared_prefixes else id
        if allow_same_view and not track_overlaps:
            raise ValueError("Same-view reuse requires overlap tracking")
        self._track_overlaps = track_overlaps
        self._allow_same_view = allow_same_view
        self._entries = {}

    @staticmethod
    def _address_range(tensor: torch.Tensor) -> tuple[int, int]:
        extent = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
        start = tensor.data_ptr()
        return start, start + (extent if tensor.numel() else 0) * tensor.element_size()

    def get(self, target: torch.Tensor) -> np.ndarray | None:
        """Return the recorded bound for this destination's current view."""
        extent = self._address_range(target) if self._track_overlaps else None
        return self._get(target, extent)

    def _get(
        self, target: torch.Tensor, address_range: tuple[int, int] | None
    ) -> np.ndarray | None:
        entry = self._entries.get(self._key(target))
        if entry is not None and entry.target() is target and entry.extent == address_range:
            return entry.live
        return None

    def claim(self, target: torch.Tensor) -> np.ndarray | None:
        """Take the previous bound and invalidate entries that this write may affect."""
        address_range = self._address_range(target)
        live = self._get(target, address_range if self._track_overlaps else None)
        # Graph metadata can have distinct views of the exact same block-offset buffer.
        # A partial overlap or a different row layout still requires a fresh fill.
        if live is None and self._allow_same_view:
            for entry in self._entries.values():
                other = entry.target()
                if (
                    entry.extent == address_range
                    and other is not None
                    and other.dtype == target.dtype
                    and other.is_set_to(target)
                ):
                    live = entry.live
                    break
        self._invalidate_ranges((address_range,))
        return live

    def invalidate_overlaps(self, targets: tuple[torch.Tensor, ...]) -> bool:
        """Forget tracked views that another writer may overwrite."""
        if not self._entries:
            return False
        return self._invalidate_ranges(tuple(self._address_range(target) for target in targets))

    def _invalidate_ranges(self, writes: tuple[tuple[int, int], ...]) -> bool:
        invalidated = False
        for key, entry in list(self._entries.items()):
            extent = entry.extent
            if entry.target() is None:
                del self._entries[key]
            elif extent is not None and any(
                extent[0] < last and first < extent[1] for first, last in writes
            ):
                del self._entries[key]
                invalidated = True
        return invalidated

    def changed_rows(
        self, targets: Sequence[torch.Tensor], current: np.ndarray | None
    ) -> np.ndarray | None:
        """Compare current row serials with the last common copy to targets.

        None requires a full copy. An empty array means that no rows changed.
        """
        if current is None:
            return None
        writes = None
        for target in targets:
            entry = self._entries.get(self._key(target))
            if entry is None or entry.target() is not target or entry.serials is None:
                return None
            if entry.extent is not None and entry.extent != self._address_range(target):
                return None
            if writes is not None and writes is not entry.serials:
                return None
            writes = entry.serials
        if writes is None or writes.shape != current.shape:
            return None
        return np.flatnonzero(current != writes)

    def record(
        self, target: torch.Tensor, live: np.ndarray | None, writes: np.ndarray | None = None
    ) -> None:
        """Save the live column bounds for target, or forget it if live is unknown.

        All targets of one copy share one immutable writes array of row serials.
        """
        if live is None:
            self.forget(target)
            return
        extent = self._address_range(target) if self._track_overlaps else None
        self._entries[self._key(target)] = _Entry(
            ref(target), extent, np.array(live, dtype=np.int64), writes
        )

    def forget(self, target: torch.Tensor) -> None:
        self._entries.pop(self._key(target), None)

    def forget_all(self, targets: Sequence[torch.Tensor]) -> None:
        entries = self._entries
        if entries:
            for target in targets:
                entries.pop(self._key(target), None)

    def prune(self) -> None:
        for key in [key for key, entry in self._entries.items() if entry.target() is None]:
            del self._entries[key]
