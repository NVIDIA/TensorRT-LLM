# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Select a context prefix from the native global match and the two window histories."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import AttnLifeCycle, KVCacheManager, _KVCache

Ranges = Sequence[tuple[int, int]]


def _check_ranges(ranges: Ranges) -> None:
    end = 0
    for lo, hi in ranges:
        if not end <= lo < hi:
            raise ValueError("Expected sorted disjoint half-open native endpoint ranges")
        end = hi


def _common(a: Ranges, b: Ranges, upper: int) -> int:
    i = j = deepest = 0
    while i < len(a) and j < len(b):
        a0, a1 = a[i]
        b0, b1 = b[j]
        top = min(a1 - 1, b1 - 1, upper)
        if max(a0, b0) <= top:
            deepest = top
        if a1 <= b1:
            i += 1
        if b1 <= a1:
            j += 1
    return deepest


@dataclass(frozen=True)
class WindowRecovery:
    start: int
    global_write_floor: int
    draft_write_floor: int
    retain_draft: bool
    ring_first: int
    ring_end: int
    ring_capacity: int


@dataclass(frozen=True)
class Selection:
    # None means the bounded history did not determine a common endpoint: a full rematch is required on fallback.
    common: int | None
    recovery: WindowRecovery | None = None


@dataclass(frozen=True)
class WindowGeometry:
    window: int
    target_front: int
    draft_front: int

    @classmethod
    def from_layers(
        cls, window: int, local_layers: Sequence[bool], captures: Sequence[int]
    ) -> WindowGeometry:
        if (
            window < 1
            or not any(local_layers)
            or not captures
            or any(i < 0 or i >= len(local_layers) for i in captures)
        ):
            raise ValueError("Need the target sliding window and known draft capture layers")
        last_local = max(i for i, local in enumerate(local_layers) if local)
        return cls(
            window,
            (window - 1) * sum(local_layers[:last_local]),
            (window - 1) * sum(local_layers[: max(captures) + 1]),
        )

    def select(
        self,
        *,
        h: int,
        lower: int,
        target: Ranges,
        draft: Ranges,
        target_floor: int,
        draft_floor: int,
        page: int,
        chunk: int,
        saving: int,
        eligible: bool,
    ) -> Selection:
        if h < 0 or not 0 <= lower <= max(1, h) or page < 1 or chunk < 1 or saving < 0:
            raise ValueError("Invalid native match bounds or page geometry")
        if any(not 0 <= floor <= h or floor % page for floor in (target_floor, draft_floor)):
            raise ValueError("A native window floor must be page aligned and not beyond the match")
        _check_ranges(target)
        _check_ranges(draft)
        m = _common(target, draft, h)
        common = m if m >= lower or lower <= 1 else None
        if m == h or not eligible:
            return Selection(common)
        retain = any(lo <= h < hi for lo, hi in draft)
        latest = target_floor - self.target_front
        if not retain:
            latest = min(latest, draft_floor - self.draft_front)
        start = latest // page * page
        if not 0 < start < h or (common is not None and start - common < saving):
            return Selection(common)
        first = max(0, start - self.window + 1) // page
        end = target_floor // page
        # A long chunk can cover the entire missing prefix. No reader indexes
        # the scratch ring outside [first, end), even across multiple chunks.
        size = (chunk + page - 1) // page + (self.window - 1 + page - 1) // page + 3
        return Selection(
            common,
            WindowRecovery(
                start,
                h,
                h if retain else draft_floor,
                retain,
                first,
                end,
                min(size, max(1, end - first)),
            ),
        )


@dataclass(frozen=True)
class WindowClaim:
    """First-resume evidence bound to the particular native cache whose pages were matched."""

    cache: _KVCache
    matched: int
    selection: Selection
    target_group: int
    draft_group: int

    @property
    def needs_rematch(self) -> bool:
        return self.selection.recovery is None and self.selection.common != self.matched

    def endpoints(self) -> dict[int, int]:
        """Explicit selections; an unknown common endpoint needs a new native match, not zero."""
        if self.needs_rematch:
            raise ValueError("Recreate the prefix match before resuming either window")
        recovery = self.selection.recovery
        if recovery is not None:
            return {self.draft_group: self.matched} if recovery.retain_draft else {}
        return (
            {self.target_group: self.matched, self.draft_group: self.matched}
            if self.matched
            else {}
        )


class WindowAdmission:
    """Keep one fresh cache's selection across failed admissions and later suspends."""

    def __init__(self, claim: WindowClaim) -> None:
        self.claim = claim
        self._first_resume = True

    def resume(self, current: _KVCache, stream: int) -> bool:
        """Resume the owner's current cache; the owner reconnects its host tables on success."""
        if current is not self.claim.cache:
            raise ValueError("Window selection belongs to another cache")
        if current.status == current.Status.ACTIVE and not self._first_resume:
            return True
        if current.status != current.Status.SUSPENDED:
            raise ValueError("Expected a suspended cache owned by this admission")
        if not self._first_resume:
            return current.resume(stream)
        if current.num_committed_tokens != self.claim.matched:
            raise ValueError("The matched prefix changed before its first resume")
        if not current.resume(stream, optional_reuse_endpoints=self.claim.endpoints()):
            return False
        self._first_resume = False
        return True


@dataclass(frozen=True)
class WindowMatches:
    """Validated native layout and receptive fields of one disaggregated context worker."""

    manager: KVCacheManager
    geometry: WindowGeometry
    target_group: int
    draft_group: int
    target_life: AttnLifeCycle
    draft_life: AttnLifeCycle
    page: int
    chunk: int
    minimum_saving: int

    @classmethod
    def from_native(
        cls,
        manager: KVCacheManager,
        *,
        attention_window: int,
        local_layers: Sequence[bool],
        capture_layers: Sequence[int],
        draft_layers: frozenset[int],
        chunk: int,
        minimum_saving: int,
    ) -> WindowMatches:
        from tensorrt_llm.runtime.kv_cache_manager_v2 import (
            AttentionLayerConfig,
            AttnLifeCycle,
            ReusePolicy,
        )

        config = manager.init_config
        page = config.tokens_per_block
        roles: dict[int, str] = {}
        windows: dict[str, tuple[int, AttnLifeCycle]] = {}
        seen_draft: set[int] = set()
        target_layers: dict[int, bool] = {}
        if config.regions or page <= 0 or chunk <= 0 or minimum_saving < 0:
            raise ValueError("Expected plain K/V groups and valid recovery limits")
        for layer in config.layers:
            if (
                not isinstance(layer, AttentionLayerConfig)
                or layer.num_sink_tokens
                or layer.sparse_cache is not None
                or {buf.role for buf in layer.buffers} != {"key", "value"}
                or any(
                    buf.is_sparse or buf.tokens_per_block_override not in (None, page)
                    for buf in layer.buffers
                )
            ):
                raise ValueError(
                    "Window recovery requires dense K/V with the manager's page size and no sinks"
                )
            idx = layer.layer_id
            group = manager.get_buffer_group_id(idx, "key")
            if manager.get_buffer_group_id(idx, "value") != group:
                raise ValueError("Window recovery requires common K/V lifecycles")
            if idx in draft_layers:
                seen_draft.add(idx)
                role = "draft"
            else:
                role = "target" if layer.window_size is not None else "global"
                target_layers[idx] = role == "target"
            if roles.setdefault(group, role) != role:
                raise ValueError("Target and draft recovery must own distinct native groups")
            expected = ReusePolicy.REQUIRED if role == "global" else ReusePolicy.OPTIONAL
            if layer.reuse_policy != expected or any(
                buf.reuse_policy not in (None, expected) for buf in layer.buffers
            ):
                raise ValueError("Expected required global and optional sliding/draft storage")
            if role != "global":
                if layer.window_size is None:
                    raise ValueError("Expected a native sliding window for each recoverable group")
                if role not in windows:
                    windows[role] = group, AttnLifeCycle.make(layer.window_size, 0, page, expected)
                elif windows[role][0] != group:
                    raise ValueError("Expected one native group per recoverable window")
        if set(roles.values()) != {"global", "target", "draft"} or seen_draft != draft_layers:
            raise ValueError("Incomplete native global, sliding or draft layout")
        if target_layers != dict(enumerate(local_layers)):
            raise ValueError("Native target layer layout differs from the model")
        geometry = WindowGeometry.from_layers(attention_window, local_layers, capture_layers)
        if windows["target"][1].window_size < attention_window:
            raise ValueError("Native window is smaller than the model window")
        return cls(
            manager,
            geometry,
            windows["target"][0],
            windows["draft"][0],
            windows["target"][1],
            windows["draft"][1],
            page,
            chunk,
            minimum_saving,
        )

    @property
    def backtrack(self) -> int:
        return (
            max(self.target_life.window_size, self.draft_life.window_size)
            + 6 * self.page
            + max(self.geometry.target_front, self.geometry.draft_front)
            + self.minimum_saving
        )

    def _claim(self, cache: _KVCache, *, backtrack: int, eligible: bool) -> WindowClaim:
        """Read protected endpoints before the first native resume narrows them."""
        h = cache.num_committed_tokens
        groups = {s.group_id: s for s in cache.reuse_status}
        target, draft = groups[self.target_group], groups[self.draft_group]
        if (
            target.policy != self.target_life.reuse_policy
            or draft.policy != self.draft_life.reuse_policy
        ):
            raise ValueError("Native reuse policies no longer match the worker's windows")
        selection = self.geometry.select(
            h=h,
            lower=max(1, h - backtrack),
            target=target.endpoint_ranges,
            draft=draft.endpoint_ranges,
            target_floor=self.target_life.get_stale_range(h, self.page).end * self.page,
            draft_floor=self.draft_life.get_stale_range(h, self.page).end * self.page,
            page=self.page,
            chunk=self.chunk,
            saving=self.minimum_saving,
            eligible=eligible,
        )
        return WindowClaim(cache, h, selection, self.target_group, self.draft_group)

    def open(
        self,
        create: Callable[[int | None, int], _KVCache | None],
        discard: Callable[[_KVCache], None],
        *,
        limit: int | None,
        eligible: bool,
    ) -> WindowAdmission | None:
        """Settle a fresh request's native prefix before any first-resume attempt.

        ``create`` matches a capped prefix with the given backtrack, retaining the
        drafter's required token lookahead. ``discard`` releases that exact cache.
        """
        if limit is not None and limit < 0:
            raise ValueError("A prefix cap must be nonnegative")
        backtrack = self.backtrack
        caps = 0
        while True:
            cache = create(limit, backtrack)
            if cache is None:
                return None
            if cache.status != cache.Status.SUSPENDED or cache.manager is not self.manager:
                raise ValueError("Expected a fresh suspended cache from this worker")
            settled = False
            try:
                claim = self._claim(cache, backtrack=backtrack, eligible=eligible)
                if limit is not None and claim.matched > limit:
                    raise ValueError("Native match exceeded the requested prefix cap")
                if not claim.needs_rematch:
                    admission = WindowAdmission(claim)
                    settled = True
                    return admission
                common = claim.selection.common
                if common is None and not caps:
                    # No overlap in the bounded history. Search the whole protected prefix once.
                    limit = backtrack = claim.matched
                else:
                    # The tree may change between claims. Bound churn with a final cold rematch.
                    limit = common if common is not None and caps < 3 else 0
                    backtrack = self.backtrack
                    caps += 1
                eligible = False
            finally:
                if not settled:
                    discard(cache)
