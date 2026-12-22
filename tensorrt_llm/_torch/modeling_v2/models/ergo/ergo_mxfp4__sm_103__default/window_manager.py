# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Own private window pages for the lifetime of an executing context prefix."""

from __future__ import annotations

import weakref
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.pyexecutor.ced_replay import requires_full_decoder_prefill
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    DraftContextWriteSpan,
    KVCacheManagerV2,
)

from .window_recovery import WindowGeometry, WindowMatches
from .window_ring import WindowRing

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
        ContextCacheFactory,
        KVCacheLayerSpec,
    )
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
    from tensorrt_llm.runtime.kv_cache_manager_v2 import _KVCache

    from ..cache_layout import MixedAttentionMetadata
    from .window_pages import RecoveryWindowPages
    from .window_recovery import WindowAdmission


@dataclass(frozen=True)
class ErgoContextWindowPlan:
    """Match target and draft windows without changing their storage or transfer geometry."""

    attention_window: int
    local_layers: tuple[bool, ...]
    capture_layers: tuple[int, ...]
    minimum_saving: int

    def __post_init__(self) -> None:
        captures = self.capture_layers
        if (
            not captures
            or any(type(i) is not int or not 0 <= i < len(self.local_layers) for i in captures)
            or any(a >= b for a, b in zip(captures, captures[1:]))
        ):
            raise ValueError("Window recovery needs distinct capture layers in projection order")

    def matches_capture_layers(self, layers: Sequence[int] | None) -> bool:
        return (
            layers is not None
            and all(type(i) is int for i in layers)
            and tuple(layers) == self.capture_layers
        )

    def optional_layer_ids(self, layers: Sequence[KVCacheLayerSpec]) -> frozenset[int]:
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
            KVCacheLayerOwner,
            Role,
        )
        from tensorrt_llm.bindings import DataType
        from tensorrt_llm.runtime.kv_cache_manager_v2 import ReusePolicy

        WindowGeometry.from_layers(self.attention_window, self.local_layers, self.capture_layers)
        targets = len(self.local_layers)
        if self.minimum_saving < 0 or len(layers) <= targets or all(self.local_layers):
            raise ValueError(
                "Expected full and sliding target layers and a separate sliding drafter"
            )
        draft_windows = set()
        optional = set()
        for i, spec in enumerate(layers):
            draft = i >= targets
            sliding = draft or self.local_layers[i]
            if (
                spec.global_layer_id != i
                or spec.owner
                is not (KVCacheLayerOwner.DRAFT if draft else KVCacheLayerOwner.TARGET)
                or spec.buffer_roles != (Role.KEY, Role.VALUE)
                or spec.dtype != (DataType.BF16 if sliding else DataType.FP8)
                or spec.reuse_policy != ReusePolicy.REQUIRED
                or spec.num_sink_tokens
                or sliding != (spec.sliding_window_size is not None)
                or (sliding and not draft and spec.sliding_window_size != self.attention_window)
            ):
                raise ValueError("KV layout differs from the declared context recovery layers")
            if sliding:
                optional.add(i)
            if draft:
                draft_windows.add(spec.sliding_window_size)
        if len(draft_windows) != 1 or self.attention_window in draft_windows:
            raise ValueError("The drafter must own a distinct sliding-window lifecycle")
        return frozenset(optional)

    def bind(self, manager: KVCacheManagerV2) -> ErgoContextWindows:
        if type(manager) is not KVCacheManagerV2:
            raise ValueError("Window recovery requires the canonical allocator")
        for layer_id, sliding in enumerate(self.local_layers):
            if not sliding:
                manager.get_e4m3_attention_pages(layer_id)
        policy = ErgoContextWindows(manager)
        policy.bind_context_windows(self)
        return policy


@dataclass
class _ActiveWindow:
    request: LlmRequest
    admission: WindowAdmission
    ring: WindowRing
    next_position: int
    enqueued_end: int | None = None
    reader_end: int | None = None


class ErgoContextWindows:
    """Keep each recovery ring with its matched cache, not in a process-wide request map."""

    def __init__(self, owner: KVCacheManagerV2) -> None:
        self._owner = weakref.ref(owner)
        self._window_matches: WindowMatches | None = None
        self._layout: ErgoContextWindowPlan | None = None
        self._pending_windows: dict[int, tuple[LlmRequest, WindowAdmission]] = {}
        self._windows: dict[int, _ActiveWindow] = {}

    @property
    def owner(self) -> KVCacheManagerV2:
        owner = self._owner()
        if owner is None:
            raise RuntimeError("The window allocator no longer exists")
        return owner

    def bind_context_windows(self, layout: ErgoContextWindowPlan) -> None:
        """Bind model geometry to this context worker's actual native window lifecycles once."""
        owner = self.owner
        if (
            self._window_matches is not None
            or self._pending_windows
            or self._windows
            or not owner.is_disagg
            or owner.is_draft
            or not owner._shared_draft_block_width
            or owner.kv_connector_manager is not None
            or owner._has_cp_helix
            or not owner.enable_block_reuse
            or owner.enable_swa_scratch_reuse
            or not owner._use_per_layer_page_tables
            or owner.max_beam_width != 1
            or owner.block_reuse_policy != "all_reusable"
            or owner.mixed_precision_reuse != "strict"
            or owner.max_num_tokens is None
        ):
            raise ValueError(
                "Window matching needs an unbound disaggregated target with its own draft layers"
            )
        self._window_matches = WindowMatches.from_native(
            owner.impl,
            attention_window=layout.attention_window,
            local_layers=layout.local_layers,
            capture_layers=layout.capture_layers,
            draft_layers=frozenset(owner.draft_layer_ids),
            chunk=owner.max_num_tokens,
            minimum_saving=layout.minimum_saving,
        )
        self._layout = layout

    def match(
        self, req: LlmRequest, reuse_limit: int | None, create: ContextCacheFactory
    ) -> tuple[_KVCache | None, int | None]:
        owner = self.owner
        matches = self._window_matches
        # KV sizing submits ordinary requests. They can match a common prefix but cannot replay.
        if (
            matches is None
            or matches.manager is not owner.impl
            or (not req.is_context_only_request and not owner.is_estimating_kv_cache)
        ):
            raise RuntimeError("Window selection requires the bound native context worker")
        rid = req.py_request_id
        if rid in self._pending_windows or rid in self._windows:
            raise RuntimeError("Cannot replace an outstanding window match")
        lookup_tokens = None

        def lookup(limit: int | None, backtrack: int) -> _KVCache | None:
            nonlocal lookup_tokens
            tokens = owner._context_reuse_tokens(req, limit)
            lookup_tokens = len(tokens)
            return create(tokens, optional_reuse_max_backtrack=backtrack)

        def discard(cache: _KVCache) -> None:
            if owner.kv_cache_map.get(rid) is not cache:
                raise RuntimeError("Cannot discard another request's prefix match")
            owner._remove_kv_cache(rid)

        eligible = self.has_window_capacity and self._can_replay_context(req)
        admission = matches.open(lookup, discard, limit=reuse_limit, eligible=eligible)
        if admission is None:
            return None, None
        self._pending_windows[rid] = req, admission
        return admission.claim.cache, lookup_tokens

    def _can_replay_context(self, req: LlmRequest) -> bool:
        return (
            not self.owner.is_estimating_kv_cache
            and req.is_context_only_request
            and not req.is_dummy
            and not req.is_disagg_generation_init_state
            and req.py_beam_width == 1
            and not req.py_served_prefix_end
            and not requires_full_decoder_prefill(req)
        )

    def check_reuse_limit(self, req: LlmRequest, reuse_limit: int | None) -> None:
        if req.is_first_context_chunk and reuse_limit is not None:
            cache = self.owner.kv_cache_map.get(req.py_request_id)
            if cache is not None and cache.num_committed_tokens > reuse_limit:
                raise ValueError(
                    "Existing first-chunk window match exceeds the request's reuse cap"
                )

    def resume(self, req: LlmRequest, kv_cache: _KVCache) -> bool | None:
        owner = self.owner
        rid = req.py_request_id
        pending = self._pending_windows.get(rid)
        if pending is None:
            window = self._windows.get(rid)
            if window is not None and (
                req is not window.request
                or kv_cache is not window.admission.claim.cache
                or kv_cache.manager is not owner.impl
                or kv_cache.num_committed_tokens != window.admission.claim.matched
            ):
                raise RuntimeError("Cannot resume another request's window")
            return None
        request, admission = pending
        if (
            request is not req
            or admission.claim.cache is not kv_cache
            or owner.kv_cache_map.get(rid) is not kv_cache
            or kv_cache.manager is not owner.impl
            or kv_cache.num_committed_tokens != admission.claim.matched
            or not req.is_first_context_chunk
        ):
            raise RuntimeError("First resume no longer owns the selected request and cache")
        if admission.claim.selection.recovery is not None:
            if not self._can_replay_context(req):
                raise RuntimeError("Request no longer permits its selected recovery")
            if not self.try_admit_window(req, admission):
                return False
        else:
            if not admission.resume(kv_cache, owner._cache_stream(rid)):
                return False
            owner._restore_page_index_bufs(rid, kv_cache)
        del self._pending_windows[rid]
        return True

    def first_position(self, req: LlmRequest, matched: int) -> int:
        window = self._windows.get(req.py_request_id)
        if window is None:
            return matched
        claim = window.admission.claim
        plan = claim.selection.recovery
        if (
            req is not window.request
            or self.owner.kv_cache_map.get(req.py_request_id) is not claim.cache
            or plan is None
            or matched != claim.matched
            or req.py_served_prefix_end
            or window.next_position != plan.start
            or window.enqueued_end is not None
            or window.reader_end is not None
        ):
            raise RuntimeError("Cannot settle a changed or already executed window match")
        return plan.start

    def context_replay_tokens(self, req: LlmRequest) -> int | None:
        window = self._windows.get(req.py_request_id)
        if window is None:
            return None
        if window.request is not req:
            raise RuntimeError("Cannot budget another request's context window")
        # The cursor already includes the replay in the ordinary context suffix.
        return 0

    @property
    def has_window_capacity(self) -> bool:
        """Check before selecting recovery so a busy worker can take the common prefix."""
        return len(self._windows) < 2

    def try_admit_window(self, req: LlmRequest, admission: WindowAdmission) -> bool:
        owner = self.owner
        rid = req.py_request_id
        claim = admission.claim
        plan = claim.selection.recovery
        if (
            plan is None
            or not req.is_context_only_request
            or req.is_dummy
            or owner.enable_swa_scratch_reuse
            or not owner._use_per_layer_page_tables
            or not 0 < plan.start < claim.matched <= req.prompt_len
            or claim.cache.id != rid
            or owner.kv_cache_map.get(rid) is not claim.cache
        ):
            raise ValueError("Expected a real context request and its own window selection")
        window = self._windows.get(rid)
        if window is not None:
            if window.request is not req or window.admission is not admission:
                raise RuntimeError("Cannot replace a live window selection")
            return owner._resume_and_restore(rid, claim.cache)
        if not req.is_first_context_chunk:
            raise ValueError("Window admission must precede the first context forward")
        if not self.has_window_capacity:
            return False
        ring = WindowRing.try_admit(owner, admission, owner._stream)
        if ring is None:
            return False
        self._windows[rid] = _ActiveWindow(req, admission, ring, plan.start)
        return True

    def stage_base_rows(
        self, request_ids: list[int], num_contexts: int, copy_idx: torch.Tensor
    ) -> None:
        owner = self.owner
        if not self._windows:
            return
        seen: set[int] = set()
        for i, rid in enumerate(request_ids):
            window = self._windows.get(rid)
            if window is None:
                continue
            if i >= num_contexts or rid in seen:
                raise ValueError("A window can appear only once in the context rows")
            seen.add(rid)
            claim = window.admission.claim
            row = owner.index_mapper.get_index(rid)
            if (
                owner.kv_cache_map.get(rid) is not claim.cache
                or claim.cache.batch_row is not None
                or int(copy_idx[i]) != row
                or not 0 <= row < owner.host_kv_cache_block_offsets.size(1)
            ):
                raise ValueError("Recovery must use the request's current mapped base row")
            # Both K and V converters read base plane zero, each applying its own layer offset.
            idx = (claim.target_group, row, 0)
            window.ring.stage_front(
                claim.cache,
                owner.host_kv_cache_block_offsets[idx],
                owner._device_kv_cache_block_offsets_input[idx],
            )

    @contextmanager
    def borrow_window(
        self, request_id: int, stream: torch.cuda.Stream, *, start: int, count: int
    ) -> Iterator[RecoveryWindowPages | None]:
        """Borrow around the entire forward, including replay and draft stores on this stream."""
        window = self._windows.get(request_id)
        if window is None:
            yield None
            return
        with self._read_window(request_id, window, stream, start, count) as pages:
            yield pages
        window.enqueued_end = start + count

    @contextmanager
    def _read_window(
        self, rid: int, window: _ActiveWindow, stream: torch.cuda.Stream, start: int, count: int
    ) -> Iterator[RecoveryWindowPages]:
        cache = self.owner.kv_cache_map.get(rid)
        if (
            window.request.py_request_id != rid
            or cache is not window.admission.claim.cache
            or not cache.is_active
        ):
            raise RuntimeError("Cannot borrow pages for a replaced or suspended context cache")
        if (
            window.reader_end is not None
            or window.enqueued_end is not None
            or start != window.next_position
            or count <= 0
            or start + count > window.request.prompt_len
        ):
            raise RuntimeError("Window reader must continue the executed context prefix")
        with window.ring.use(stream) as pages:
            window.reader_end = start + count
            try:
                yield pages
            finally:
                window.reader_end = None

    @contextmanager
    def borrow_context_rows(self, md: MixedAttentionMetadata) -> Iterator[tuple[int, ...]]:
        """Hold every matched window through the forward and return its absolute global write floor."""
        if md.kv_cache_manager is not self.owner:
            raise ValueError("Cannot borrow another manager's context rows")
        nc = md.num_contexts
        if not self._windows:
            yield (0,) * nc
            return
        floors = [0] * nc
        ids = md.request_ids
        if ids is None or not 0 < nc <= md.num_seqs <= len(ids):
            raise ValueError("Expected context-first request IDs for the live step")
        counts, ends = md.prompt_lens_cpu_runtime, md.kv_lens_runtime
        if any(
            t.device.type != "cpu" or t.ndim != 1 or t.dtype != torch.int32 or t.numel() < nc
            for t in (counts, ends)
        ):
            raise ValueError("Expected host context lengths and KV endpoints")
        readers: list[tuple[_ActiveWindow, int]] = []
        with ExitStack() as scopes:
            for i, rid in enumerate(ids[: md.num_seqs]):
                window = self._windows.get(rid)
                if window is None:
                    continue
                if i >= nc:
                    raise ValueError("Expected a context row for the recovery window")
                count, end = int(counts[i]), int(ends[i])
                start = end - count
                req, claim = window.request, window.admission.claim
                plan = claim.selection.recovery
                if (
                    req.context_current_position != start
                    or req.context_chunk_size != count
                    or plan is None
                    or plan.global_write_floor != claim.matched
                    or claim.cache.num_committed_tokens != claim.matched
                ):
                    raise RuntimeError("Context row does not match its admitted request chunk")
                stream = torch.cuda.current_stream(md.kv_lens_cuda_runtime.device)
                scopes.enter_context(self._read_window(rid, window, stream, start, count))
                floors[i] = plan.global_write_floor
                readers.append((window, end))
            yield tuple(floors)
        # No chunk is acknowledged unless all reads, draft writes and lease exits succeeded.
        for window, end in readers:
            window.enqueued_end = end

    def check_capture_layout(
        self,
        window: int,
        local_layers: Sequence[bool],
        trained: Sequence[int] | None,
        resolved: Sequence[int] | None,
        step: Sequence[int] | None,
    ) -> None:
        """Check the replay frontier against the layers actually consumed by the drafter."""
        layout = self._layout
        if (
            layout is None
            or window != layout.attention_window
            or tuple(local_layers) != layout.local_layers
        ):
            raise RuntimeError("Target windows do not match the bound recovery layout")
        for captures in (trained, resolved, step):
            if not layout.matches_capture_layers(captures):
                raise RuntimeError("Draft capture layers do not match the bound recovery layout")

    def require_unprotected_rows(self, md: MixedAttentionMetadata) -> None:
        """A target without both protected writers must not touch a recovering request."""
        if self._windows and (
            md.request_ids is None
            or not 0 <= md.num_seqs <= len(md.request_ids)
            or not self._windows.keys().isdisjoint(md.request_ids[: md.num_seqs])
        ):
            raise RuntimeError("Context recovery needs paged global attention and a draft worker")

    def draft_context_write_spans(
        self, request_ids: Sequence[int] | None, num_contexts: int
    ) -> dict[int, DraftContextWriteSpan] | None:
        if not self._windows:
            return None
        if request_ids is None or not 0 <= num_contexts <= len(request_ids):
            raise ValueError("Missing request rows for a protected draft store")
        spans = {}
        for i, rid in enumerate(request_ids):
            window = self._windows.get(rid)
            if window is None:
                continue
            claim = window.admission.claim
            plan = claim.selection.recovery
            stop = window.reader_end
            if (
                i >= num_contexts
                or rid in spans
                or stop is None
                or plan is None
                or self.owner.kv_cache_map.get(rid) is not claim.cache
                or not claim.cache.is_active
                or claim.cache.num_committed_tokens != claim.matched
            ):
                raise RuntimeError("Draft write requires this request's live context reader")
            start = window.next_position
            spans[rid] = DraftContextWriteSpan(
                start, stop, min(stop, max(start, plan.draft_write_floor))
            )
        return spans

    def _retire_window(self, rid: int) -> None:
        window = self._windows.get(rid)
        if window is not None:
            # A refused close (for example a live reader) must leave both owners reachable.
            window.ring.close()
            del self._windows[rid]

    def after_forward(self, scheduled_batch: ScheduledRequests) -> None:
        if not self._windows:
            return
        for req in scheduled_batch.context_requests:
            rid = req.py_request_id
            window = self._windows.get(rid)
            if window is None:
                continue
            end = req.context_current_position + req.context_chunk_size
            if (
                req is not window.request
                or self.owner.kv_cache_map.get(rid) is not window.admission.claim.cache
                or req.context_current_position != window.next_position
            ):
                raise RuntimeError("Executed context chunk does not belong to this window")
            if req.context_chunk_size == 0 and window.enqueued_end is None:
                continue
            if window.enqueued_end != end:
                raise RuntimeError("Executed context chunk has no matching window reader")
            if end >= window.admission.claim.matched:
                self._retire_window(rid)
            else:
                window.next_position = end
                window.enqueued_end = None

    def before_remove(self, request_id: int) -> None:
        owner = self.owner
        pending = self._pending_windows.get(request_id)
        if pending is not None:
            if owner.kv_cache_map.get(request_id) is not pending[1].claim.cache:
                raise RuntimeError("Cannot remove a superseded pending window")
            del self._pending_windows[request_id]
        window = self._windows.get(request_id)
        if (
            window is not None
            and owner.kv_cache_map.get(request_id) is not window.admission.claim.cache
        ):
            raise RuntimeError("Cannot remove a cache whose window belongs to a different match")
        self._retire_window(request_id)

    def check_request_owner(self, request: LlmRequest) -> None:
        owner = self.owner
        pending = self._pending_windows.get(request.py_request_id)
        if pending is not None and (
            request is not pending[0]
            or owner.kv_cache_map.get(request.py_request_id) is not pending[1].claim.cache
        ):
            raise RuntimeError("Cannot free another request's pending window")
        window = self._windows.get(request.py_request_id)
        if window is not None and (
            window.request is not request
            or owner.kv_cache_map.get(request.py_request_id) is not window.admission.claim.cache
        ):
            raise RuntimeError("Cannot free another context request's window")

    def close(self) -> None:
        for rid in tuple(self._windows):
            self._retire_window(rid)
        self._pending_windows.clear()
        self._window_matches = None
        self._layout = None
