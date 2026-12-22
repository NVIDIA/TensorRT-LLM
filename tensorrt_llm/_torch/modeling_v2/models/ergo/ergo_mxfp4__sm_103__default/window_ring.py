# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Request-owned scratch pages for recovery on a disaggregated context worker."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import torch

from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._utils import maybe_pin_memory

from .window_pages import RecoveryWindowPages
from .window_recovery import WindowAdmission

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.runtime.kv_cache_manager_v2 import _KVCache


class _WindowCopySite(device_copy.CopySiteEnum):
    FRONT_SLOTS = ("ergo.context_window.front_slots", device_copy.Direction.H2D)


def _zero_target_window(
    owner: KVCacheManagerV2, scratch: _KVCache, group: int, device: torch.device
) -> None:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import PageIndexMode

    native = owner.impl
    slots = np.asarray(scratch.get_base_page_indices(group))
    if (
        slots.dtype != np.int32
        or slots.shape != (scratch.num_blocks,)
        or not slots.size
        or slots.min() < 0
        or np.unique(slots).size != slots.size
    ):
        raise ValueError("Expected distinct, materialized scratch slots")
    last_slot = int(slots.max())
    # Validate every plane before the first write; native slot IDs are not tensor row IDs.
    views: list[tuple[torch.Tensor, int]] = []
    checked: set[tuple[int, str]] = set()
    for layer in owner.target_layer_ids:
        local = owner.layer_offsets[layer]
        if native.get_buffer_group_id(local, "key") != group:
            continue
        buf = owner.get_buffers(layer)
        if (
            owner.get_layer_cache_spec(layer).sliding_window_size is None
            or buf is None
            or buf.device != device
            or buf.dtype != torch.bfloat16
            or buf.ndim != 5
            or not buf.size(0)
            or buf.size(1) != 2
            or not buf[0].is_contiguous()
        ):
            raise ValueError("Scratch zeroing requires BF16 target K/V pairs on the worker device")
        page_bytes = native.get_page_stride(local, "key")
        k = native.get_mem_pool_base_address(local, "key", PageIndexMode.SHARED)
        v = native.get_mem_pool_base_address(local, "value", PageIndexMode.SHARED)
        kc = native.get_page_index_converter(local, "key")
        vc = native.get_page_index_converter(local, "value")
        if (
            native.get_buffer_group_id(local, "value") != group
            or kc.expansion != 1
            or vc.expansion != 1
            or kc.scale != vc.scale
            or kc.scale < 2
            or page_bytes != native.get_page_stride(local, "value")
            or k != buf.data_ptr()
            or v - k != page_bytes
            or page_bytes != buf.stride(1) * buf.element_size()
        ):
            raise ValueError("Native K/V scratch planes do not match the tensor view")
        stride = buf.stride(0) * buf.element_size()
        if stride < 2 * page_bytes:
            raise ValueError("Scratch tensor rows overlap")
        ratio, remainder = divmod(kc.scale * page_bytes, stride)
        if remainder or ratio < 1 or last_slot * ratio >= buf.size(0):
            raise ValueError("Scratch slot would index outside its target layer view")
        views.append((buf, ratio))
        checked.update(((local, "key"), (local, "value")))
    if not views or checked != {(b.layer_id, b.role) for b in native.buffer_grouping[group]}:
        raise ValueError("Scratch group must consist exclusively of target sliding K/V planes")

    indices: dict[int, torch.Tensor] = {}
    for buf, ratio in views:
        if ratio not in indices:
            indices[ratio] = torch.as_tensor(slots.astype(np.int64) * ratio, device=device)
        buf.index_fill_(0, indices[ratio], 0)


class WindowRing:
    """A scheduler-thread lease; each reader queues its work on the borrowed CUDA stream."""

    def __init__(
        self, scratch: _KVCache, pages: RecoveryWindowPages, stream: torch.cuda.Stream
    ) -> None:
        self._scratch = scratch
        self._pages = pages
        self._front = maybe_pin_memory(torch.from_numpy(pages.copy_front_slots()))
        self._stream = stream
        self._borrowed = self._closed = False

    def stage_front(self, cache: _KVCache, bound: torch.Tensor, staged: torch.Tensor) -> None:
        """Replace only missing ordinals in the converter's device input, never the transfer row."""
        if self._closed or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("A live recovery row must be staged outside graph capture")
        self._pages.check_staging_row(cache, bound.numpy())
        first = self._pages.recovery.ring_first
        dst = staged.narrow(0, first, self._front.numel())
        site = _WindowCopySite.FRONT_SLOTS
        copier = device_copy.current()
        if copier is not None and site in copier.plan.merge and site not in copier.plan.flush_after:
            raise ValueError("The per-layer converter requires the front-slot copy immediately")
        device_copy.copy(site, dst, self._front)
        if device_copy.CHECK_MODE:
            device_copy.expect_landed(site, dst)

    @classmethod
    def try_admit(
        cls,
        owner: KVCacheManagerV2,
        admission: WindowAdmission,
        stream: torch.cuda.Stream,
    ) -> WindowRing | None:
        """Reserve before first resume and zero before publication; denial retains no ring."""
        from tensorrt_llm.runtime.kv_cache_manager_v2 import OutOfPagesError

        claim = admission.claim
        cache, plan = claim.cache, claim.selection.recovery
        if (
            plan is None
            or not owner.is_disagg
            or owner.is_draft
            or owner.is_estimating_kv_cache
            or not owner.enable_block_reuse
            or owner.max_beam_width != 1
            or owner.block_reuse_policy != "all_reusable"
            or owner.mixed_precision_reuse != "strict"
            or owner.kv_connector_manager is not None
            or owner._has_cp_helix
            or cache.status != cache.Status.SUSPENDED
            or cache.id is None
            or owner.kv_cache_map.get(cache.id) is not cache
            or cache.manager is not owner.impl
            or stream.device != owner._stream.device
            or stream.cuda_stream != owner._cache_stream(cache.id)
        ):
            raise ValueError(
                "Window recovery needs the context worker's cache and allocation stream"
            )
        with torch.cuda.stream(stream):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Cannot admit window scratch inside graph capture")
            scratch = owner.impl._create_scratch_cache()
            bound = False
            resumed = False
            try:
                try:
                    if not scratch.resume(stream.cuda_stream) or not scratch.resize(
                        plan.ring_capacity * cache.tokens_per_block
                    ):
                        return None
                except OutOfPagesError:
                    return None
                if not admission.resume(cache, stream.cuda_stream):
                    return None
                resumed = True
                owner._restore_page_index_bufs(cache.id, cache)
                pages = RecoveryWindowPages(admission, scratch)
                _zero_target_window(owner, scratch, claim.target_group, stream.device)
                result = cls(scratch, pages, stream)
                bound = True
                return result
            finally:
                if not bound:
                    try:
                        if resumed:
                            cache.suspend()
                    finally:
                        scratch.close()

    @contextmanager
    def use(self, stream: torch.cuda.Stream) -> Iterator[RecoveryWindowPages]:
        if self._closed or self._borrowed or stream.device != self._stream.device:
            raise RuntimeError("Window scratch is closed, already borrowed, or on another device")
        with torch.cuda.stream(stream):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Borrow the recovery ring around replay, not inside capture")
            # The native setter makes a new stream wait for all work on the previous stream.
            if stream.cuda_stream != self._stream.cuda_stream:
                self._scratch.cuda_stream = stream.cuda_stream
                self._stream = stream
            self._borrowed = True
            try:
                yield self._pages
            finally:
                self._borrowed = False

    def close(self) -> None:
        if self._borrowed:
            raise RuntimeError("Cannot return window scratch while attention is borrowing it")
        if not self._closed:
            # Native close records the finish event on the last borrower's stream before reuse.
            with torch.cuda.stream(self._stream):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("Cannot release window scratch inside graph capture")
                self._scratch.close()
                self._closed = True
