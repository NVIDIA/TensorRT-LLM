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
"""Runtime OOM recovery by shrinking KVCacheManagerV2's GPU tier.

When a registered GPU buffer allocation hits ``torch.OutOfMemoryError`` during
serving, the site calls :func:`alloc_with_oom_kv_borrow` or
:func:`resize_tensor_with_oom_kv_borrow` (or directly calls
:func:`borrow_kv_cache_on_oom`). Inside a ``PyExecutor`` serving forward scope
bound via :func:`use_kv_cache_borrower`, the borrower:

1. Shrinks the active ``KVCacheManagerV2`` GPU tier using its non-relocating
   ``resize(GPU_LEVEL, target_quota, best_efforts=True, min_batch_constraints=...)``
   primitive, reclaiming tail free slots and ``DROPPABLE`` committed pages
   without moving any ``HELD``/``LOCKED`` page and without dropping below one
   ``max_seq_len`` request's slot floor.
2. Raises the executor's PyTorch per-process CUDA memory fraction cap by the
   bytes released from the KV tier so PyTorch's caching allocator can actually
   use the newly freed device memory.
3. Retries the allocation once (guarded by
   :func:`monitor_triggers.oom_retry_guard` so a failed retry preserves the
   first fault's memory-monitor record and snapshot).
4. Keeps the reduced KV quota and raised PyTorch memory cap for subsequent
   steps (logging a WARNING with the current quota against the pre-borrow
   baseline), rather than taking the memory back at step end while grown
   buffers and workspaces remain allocated.

Set ``TLLM_ENABLE_OOM_KV_BORROW=0`` (or ``off``/``false``/``no``) to disable
runtime OOM KV-cache borrowing and restore fail-fast OOM behavior.
"""

from __future__ import annotations

import contextlib
import math
import os
import threading
import time
import weakref
from typing import Callable, Iterator, Protocol, TypeVar

import torch

from tensorrt_llm.logger import logger

from .monitor import triggers as monitor_triggers

__all__ = [
    "OOM_KV_BORROW_ENV_VAR",
    "OomKvCacheBorrower",
    "alloc_with_oom_kv_borrow",
    "borrow_kv_cache_on_oom",
    "get_active_kv_borrower",
    "is_oom_kv_borrow_enabled",
    "resize_tensor_with_oom_kv_borrow",
    "use_kv_cache_borrower",
]

T = TypeVar("T")

OOM_KV_BORROW_ENV_VAR = "TLLM_ENABLE_OOM_KV_BORROW"
_DISABLED_ENV_VALUES = frozenset({"0", "off", "false", "no"})

# Headroom added on top of the requested allocation when shrinking the KV GPU
# tier so PyTorch's caching allocator can satisfy the request in one chunk
# without immediately tripping another OOM.
_MIN_BORROW_BYTES = 64 << 20
_BORROW_HEADROOM_NUMERATOR = 5
_BORROW_HEADROOM_DENOMINATOR = 4
_ZERO_BORROW_LOG_INTERVAL_S = 60.0


def is_oom_kv_borrow_enabled() -> bool:
    """Return whether runtime OOM KV-cache borrowing is enabled by environment configuration.

    Enabled by default; set ``TLLM_ENABLE_OOM_KV_BORROW`` to ``0``, ``off``,
    ``false``, or ``no`` (case-insensitive) to disable.
    """
    raw = os.environ.get(OOM_KV_BORROW_ENV_VAR)
    if raw is None:
        return True
    return raw.strip().lower() not in _DISABLED_ENV_VALUES


def _borrow_recoverable_exceptions() -> tuple[type[BaseException], ...]:
    """Return the narrow allocation-error tuple caught during KV-cache borrow."""
    recoverable: list[type[BaseException]] = [RuntimeError]
    try:
        from tensorrt_llm.runtime import kv_cache_manager_v2 as kvcm2
    except ImportError:
        return tuple(recoverable)
    for attr in ("OutOfMemoryError", "OutOfPagesError", "RemoteMemError"):
        exc_type = getattr(kvcm2, attr, None)
        if isinstance(exc_type, type) and issubclass(exc_type, BaseException):
            recoverable.append(exc_type)
    return tuple(recoverable)


class _BorrowableKvManager(Protocol):
    def borrow_gpu_memory_for_oom(self, requested_bytes: int) -> int: ...

    def get_oom_borrow_quota_status(self) -> tuple[int, int | None]: ...


class OomKvCacheBorrower:
    """Per-executor controller for runtime OOM GPU-memory borrowing from KVCacheManagerV2."""

    def __init__(
        self,
        kv_cache_manager: _BorrowableKvManager,
        *,
        device: int | None = None,
        on_memory_freed: Callable[[int], None] | None = None,
    ) -> None:
        """Initialize a borrower bound to one executor's KV cache manager.

        Args:
            kv_cache_manager: The executor's eligible ``KVCacheManagerV2``
                instance (held via weak reference).
            device: CUDA device index owned by this borrower, or ``None`` to
                match any device.
            on_memory_freed: Optional callback invoked with ``freed_bytes``
                (> 0) right after the KV GPU tier releases memory (for example
                to raise the executor's PyTorch per-process memory fraction cap
                before the failed allocation is retried).
        """
        self._kv_ref: weakref.ReferenceType[_BorrowableKvManager] = weakref.ref(kv_cache_manager)
        self._device = device
        self._on_memory_freed = on_memory_freed
        self._lock = threading.Lock()
        self._borrow_events = 0
        self._total_borrowed_bytes = 0
        self._last_zero_borrow_log_at: dict[str, float] = {}

    @property
    def kv_cache_manager(self) -> _BorrowableKvManager | None:
        return self._kv_ref()

    @property
    def device(self) -> int | None:
        return self._device

    @property
    def borrow_events(self) -> int:
        return self._borrow_events

    @property
    def total_borrowed_bytes(self) -> int:
        return self._total_borrowed_bytes

    def _matches_device(self, device: torch.device | int | None) -> bool:
        if self._device is None or device is None:
            return True
        if isinstance(device, int):
            return device == self._device
        if device.type != "cuda":
            return False
        if device.index is None:
            return True
        return device.index == self._device

    def _log_zero_borrow_rate_limited(self, *, site: str, required_bytes: int) -> None:
        now = time.monotonic()
        last = self._last_zero_borrow_log_at.get(site)
        if last is not None and now - last < _ZERO_BORROW_LOG_INTERVAL_S:
            return
        self._last_zero_borrow_log_at[site] = now
        logger.warning(
            f"OOM KV-cache borrow at {site} freed 0 B "
            f"(requested {required_bytes / (1 << 20):.1f} MiB): no reclaimable tail chunks "
            "above live pages or single-request floor"
        )

    def borrow(
        self,
        required_bytes: int,
        *,
        site: str,
        device: torch.device | int | None = None,
    ) -> int:
        """Shrink KV cache GPU backing to relieve a runtime OOM.

        Args:
            required_bytes: Size in bytes of the allocation that hit OOM.
            site: Greppable allocation site label for diagnostics.
            device: CUDA device (or index) of the failing allocation, or
                ``None`` to match any device.

        Returns:
            Actual bytes released by the KV cache manager (0 if borrowing is
            unavailable, inapplicable, or unable to reclaim any tail chunk).
            Allocation-class errors are logged and treated as 0 freed bytes;
            invariant/corruption errors propagate.
        """
        if not self._matches_device(device):
            return 0
        try:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                return 0
        except RuntimeError:
            pass

        kv_manager = self._kv_ref()
        if kv_manager is None:
            return 0

        target_borrow = max(
            _MIN_BORROW_BYTES,
            (max(0, int(required_bytes)) * _BORROW_HEADROOM_NUMERATOR)
            // _BORROW_HEADROOM_DENOMINATOR,
        )

        freed_bytes = 0
        current_quota: int | None = None
        baseline_quota: int | None = None
        recoverable = _borrow_recoverable_exceptions()
        with self._lock:
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                freed_bytes = int(kv_manager.borrow_gpu_memory_for_oom(target_borrow))
            except recoverable as exc:
                logger.warning(
                    f"OOM KV-cache borrow at {site!r} failed ({type(exc).__name__}: {exc})"
                )
                return 0
            if freed_bytes > 0:
                self._borrow_events += 1
                self._total_borrowed_bytes += freed_bytes
                # Post-shrink helpers are best-effort: the KV GPU tier shrink has already
                # committed, so a failure here must not hide freed_bytes and skip the retry.
                if self._on_memory_freed is not None:
                    try:
                        self._on_memory_freed(freed_bytes)
                    except recoverable as exc:
                        logger.warning(
                            f"OOM KV-cache borrow post-shrink callback at {site!r} failed "
                            f"({type(exc).__name__}: {exc})"
                        )
                if torch.cuda.is_available():
                    try:
                        torch.cuda.empty_cache()
                    except RuntimeError as exc:
                        logger.debug(
                            f"OOM KV-cache borrow empty_cache after shrink at {site!r} failed "
                            f"({type(exc).__name__}: {exc})"
                        )
                get_status = getattr(kv_manager, "get_oom_borrow_quota_status", None)
                if callable(get_status):
                    try:
                        current_quota, baseline_quota = get_status()
                    except recoverable as exc:
                        logger.debug(
                            f"OOM KV-cache borrow quota status read at {site!r} failed "
                            f"({type(exc).__name__}: {exc})"
                        )

        if freed_bytes > 0:
            quota_detail = ""
            if current_quota is not None and baseline_quota is not None:
                quota_detail = (
                    f"; KV GPU quota is now {current_quota / (1 << 30):.2f} GiB "
                    f"(pre-borrow baseline {baseline_quota / (1 << 30):.2f} GiB)"
                )
            logger.warning(
                f"OOM KV-cache borrow at {site}: reduced KVCacheManagerV2 GPU tier by "
                f"{freed_bytes / (1 << 20):.1f} MiB "
                f"(requested {required_bytes / (1 << 20):.1f} MiB){quota_detail}"
            )
        else:
            self._log_zero_borrow_rate_limited(site=site, required_bytes=required_bytes)
        return freed_bytes


_scoped_borrower = threading.local()
_in_borrow = threading.local()


@contextlib.contextmanager
def use_kv_cache_borrower(borrower: OomKvCacheBorrower | None) -> Iterator[None]:
    """Bind ``borrower`` to the current thread's serving execution scope.

    Args:
        borrower: The executor's :class:`OomKvCacheBorrower`, or ``None`` to
            temporarily disable borrowing on the current thread.
    """
    prev = getattr(_scoped_borrower, "current", None)
    _scoped_borrower.current = borrower
    try:
        yield
    finally:
        _scoped_borrower.current = prev


def get_active_kv_borrower() -> OomKvCacheBorrower | None:
    """Return the thread-scoped borrower bound via :func:`use_kv_cache_borrower`, or ``None``."""
    return getattr(_scoped_borrower, "current", None)


def borrow_kv_cache_on_oom(
    required_bytes: int,
    *,
    site: str,
    device: torch.device | int | None = None,
) -> int:
    """Attempt to reclaim GPU memory from the active thread-scoped KVCacheManagerV2.

    Args:
        required_bytes: Size in bytes of the allocation that hit OOM.
        site: Greppable allocation site label for diagnostics.
        device: CUDA device (or index) of the failing allocation, or ``None``
            to match any device.

    Returns:
        Bytes released from the KV GPU tier (0 if no borrower is active or no
        tail chunk could be reclaimed).
    """
    if getattr(_in_borrow, "active", False):
        return 0
    borrower = get_active_kv_borrower()
    if borrower is None:
        return 0
    _in_borrow.active = True
    try:
        return borrower.borrow(
            required_bytes,
            site=site,
            device=device,
        )
    finally:
        _in_borrow.active = False


def alloc_with_oom_kv_borrow(
    alloc_fn: Callable[[], T],
    required_bytes: int,
    *,
    site: str,
    device: torch.device | int | None = None,
) -> T:
    """Run ``alloc_fn``; on ``torch.OutOfMemoryError``, borrow from KV cache v2 and retry once.

    Args:
        alloc_fn: Zero-argument allocation callable to invoke (and retry once
            if borrowing frees GPU memory).
        required_bytes: Expected allocation size in bytes used to size the KV
            shrink target.
        site: Greppable allocation site label for diagnostics.
        device: CUDA device (or index) of the allocation, or ``None`` to match
            any device.

    Returns:
        The value returned by ``alloc_fn``.
    """
    try:
        return alloc_fn()
    except torch.OutOfMemoryError:
        freed = borrow_kv_cache_on_oom(
            required_bytes,
            site=site,
            device=device,
        )
        if freed <= 0:
            raise
        try:
            with monitor_triggers.oom_retry_guard():
                return alloc_fn()
        except torch.OutOfMemoryError:
            logger.warning(
                f"OOM retry at {site} still failed after borrowing "
                f"{freed / (1 << 20):.1f} MiB from KVCacheManagerV2 GPU tier"
            )
            raise


def resize_tensor_with_oom_kv_borrow(
    tensor: torch.Tensor,
    shape: tuple[int, ...] | int,
    *,
    site: str,
) -> torch.Tensor:
    """Grow ``tensor`` in place via ``resize_``; on OOM, borrow from KV cache v2 and retry once.

    Grows the underlying storage before calling ``tensor.resize_`` (and restores
    pre-attempt shape/stride metadata if ``resize_`` still raises OOM) so a
    PyTorch CUDA ``resize_`` OOM cannot leave the tensor's logical shape updated
    on undersized storage and cause the retry to short-circuit as a no-op.

    Args:
        tensor: Target CUDA tensor to resize in place.
        shape: New tensor shape (an ``int`` for 1-D or a tuple of ints).
        site: Greppable allocation site label for diagnostics.

    Returns:
        ``tensor`` after resizing to ``shape``.
    """
    target_shape = (shape,) if isinstance(shape, int) else shape
    required_bytes = (tensor.storage_offset() + math.prod(target_shape)) * tensor.element_size()
    prev_shape = tuple(tensor.shape)
    prev_stride = tuple(tensor.stride())
    prev_offset = tensor.storage_offset()

    def _grow() -> torch.Tensor:
        storage = tensor.untyped_storage()
        if storage.nbytes() < required_bytes:
            storage.resize_(required_bytes)
        try:
            return tensor.resize_(target_shape)
        except torch.OutOfMemoryError:
            if tuple(tensor.shape) != prev_shape or tuple(tensor.stride()) != prev_stride:
                tensor.as_strided_(prev_shape, prev_stride, prev_offset)
            raise

    return alloc_with_oom_kv_borrow(
        _grow,
        required_bytes,
        site=site,
        device=tensor.device,
    )
