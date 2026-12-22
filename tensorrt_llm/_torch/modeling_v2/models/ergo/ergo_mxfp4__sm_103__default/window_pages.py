# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attention-only sliding-window base rows during prefix reconstruction."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .window_recovery import WindowAdmission

if TYPE_CHECKING:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import _KVCache

    from .window_recovery import WindowRecovery


class RecoveryWindowPages:
    """Project a private noncommitting ring; its owner zeros it before the first attention use."""

    def __init__(self, admission: WindowAdmission, scratch: _KVCache) -> None:
        claim = admission.claim
        cache = claim.cache
        plan = claim.selection.recovery
        if (
            plan is None
            or scratch is cache
            or not cache.is_active
            or not scratch.is_active
            or cache.manager is not scratch.manager
            or cache.beam_width != 1
            or scratch.beam_width != 1
            or scratch.num_committed_tokens != 0
            or scratch.history_length != 0
            or scratch.num_blocks != plan.ring_capacity
            or cache.num_committed_tokens != claim.matched
        ):
            raise ValueError("Expected the admitted cache and its separate fresh scratch ring")
        group = claim.target_group
        ring = np.asarray(scratch.get_base_page_indices(group))
        if (
            ring.dtype != np.int32
            or ring.shape != (plan.ring_capacity,)
            or np.any(ring < 0)
            or np.unique(ring).size != ring.size
        ):
            raise ValueError("Every ring slot must own a distinct physical window page")

        native = self._live_base_row(cache, group)
        end = (claim.matched + cache.tokens_per_block - 1) // cache.tokens_per_block
        if (
            not 0 <= plan.ring_first <= plan.ring_end <= end <= native.size
            or np.any(native[plan.ring_first : plan.ring_end] != -1)
            or np.any(native[plan.ring_end : end] < 0)
            or np.intersect1d(native, ring).size
        ):
            raise ValueError("Scratch slots must cover only missing pages before the owned window")
        self._cache = cache
        self._scratch = scratch
        self._scratch_version = scratch.page_storage_version
        self._group = group
        self._plan = plan
        self._owned_end = end
        # Native rows are borrowed. Keep only the private physical indices in ordinal order.
        self._front = ring[np.arange(plan.ring_first, plan.ring_end) % ring.size]

    @property
    def recovery(self) -> WindowRecovery:
        """The global and draft write limits belong to the same claim as the window pages."""
        return self._plan

    def copy_front_slots(self) -> NDArray[np.int32]:
        """The ordinal-to-slot map is fixed for this lease, even when its request row moves."""
        return self._front.copy()

    @staticmethod
    def _live_base_row(cache: _KVCache, group: int) -> NDArray[np.int32]:
        row = np.asarray(cache.get_base_page_indices(group))
        if row.dtype != np.int32 or row.ndim != 1 or row.size < cache.num_blocks:
            raise ValueError("Invalid native window page row")
        # A rebound host buffer can be longer than the cache it currently represents.
        return row[: cache.num_blocks]

    def _checked_row(self, current: _KVCache, width: int) -> NDArray[np.int32]:
        if (
            current is not self._cache
            or not current.is_active
            or not self._scratch.is_active
            or self._scratch.page_storage_version != self._scratch_version
            or self._scratch.num_committed_tokens
            or current.num_committed_tokens != self._plan.global_write_floor
            or width <= 0
        ):
            raise ValueError("Recovery row requested outside the live cache and ring lease")
        native = self._live_base_row(current, self._group)
        available = min(width, native.size)
        first, end = self._plan.ring_first, min(self._plan.ring_end, available)
        owned_end = min(width, self._owned_end)
        if available < owned_end or np.any(native[self._plan.ring_end : owned_end] < 0):
            raise ValueError("Native cache no longer covers its retained window")
        if np.any(native[first:end] != -1):
            raise ValueError("Native window now owns part of the recovery front")
        return native

    def check_staging_row(self, current: _KVCache, bound: NDArray[np.int32]) -> None:
        """Reject a detached or stale input to the per-layer attention converter."""
        native = self._checked_row(current, self._owned_end)
        if (
            bound.dtype != np.int32
            or bound.ndim != 1
            or bound.size < native.size
            or not np.array_equal(native, bound[: native.size])
        ):
            raise ValueError("Staged base row differs from the active request's window")

    def attention_row(self, current: _KVCache, width: int) -> NDArray[np.int32]:
        """Snapshot under the owner's row-rebind exclusion; the transfer row is never patched."""
        native = self._checked_row(current, width)
        available = min(width, native.size)
        first, end = self._plan.ring_first, min(self._plan.ring_end, available)
        row = np.full(width, -1, dtype=np.int32)
        row[:available] = native[:available]
        if first < end:
            row[first:end] = self._front[: end - first]
        return row
