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
"""Runtime OOM recovery by temporarily shrinking KVCacheManagerV2's GPU tier.

When a GPU buffer allocation hits ``torch.OutOfMemoryError`` during serving,
registered buffer sites call :func:`alloc_with_oom_kv_borrow` (or
:func:`borrow_kv_cache_on_oom`). The borrower:

1. Notifies the memory monitor via :func:`monitor_triggers.notify_recovered_oom`
   so the OOM is logged and captured in the exact same format as a fatal OOM.
2. Temporarily shrinks the active ``KVCacheManagerV2`` GPU tier using its
   non-relocating ``resize(GPU_LEVEL, target_quota, best_efforts=True)``
   primitive (reclaiming tail free slots and ``DROPPABLE`` committed pages
   without moving any ``HELD``/``LOCKED`` page).
3. Retries the allocation.
4. At the end of the step (via :func:`restore_borrowed_kv_cache`), makes a
   best-effort attempt to expand the GPU quota back toward the pre-borrow
   baseline; if the GPU cannot give the memory back, it silently keeps the
   smaller quota.
"""

from __future__ import annotations

import contextlib
import math
import threading
import weakref
from typing import Callable, Iterator, Protocol, TypeVar

import torch

from tensorrt_llm.logger import logger

from .monitor import triggers as monitor_triggers

__all__ = [
    "OomKvCacheBorrower",
    "alloc_with_oom_kv_borrow",
    "borrow_kv_cache_on_oom",
    "get_active_kv_borrower",
    "register_kv_cache_borrower",
    "resize_tensor_with_oom_kv_borrow",
    "restore_borrowed_kv_cache",
    "unregister_kv_cache_borrower",
    "use_kv_cache_borrower",
]

T = TypeVar("T")

# Headroom added on top of the requested allocation when shrinking the KV GPU
# tier so PyTorch's caching allocator can satisfy the request in one chunk
# without immediately tripping another OOM.
_MIN_BORROW_BYTES = 64 << 20
_BORROW_HEADROOM_NUMERATOR = 5
_BORROW_HEADROOM_DENOMINATOR = 4


class _BorrowableKvManager(Protocol):
    def borrow_gpu_memory_for_oom(self, requested_bytes: int) -> int: ...

    def has_borrowed_gpu_memory(self) -> bool: ...

    def restore_borrowed_gpu_memory(self) -> int: ...


class OomKvCacheBorrower:
    """Tracks the active KVCacheManagerV2 eligible for OOM GPU-memory borrowing."""

    def __init__(
        self,
        kv_cache_manager: _BorrowableKvManager,
        *,
        device: int | None = None,
        monitor_owner: object | None = None,
    ) -> None:
        self._kv_ref: weakref.ReferenceType[_BorrowableKvManager] = weakref.ref(kv_cache_manager)
        self._device = device
        self._monitor_owner = monitor_owner
        self._lock = threading.Lock()
        self._borrow_events = 0
        self._total_borrowed_bytes = 0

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

    def borrow(
        self,
        required_bytes: int,
        *,
        error: BaseException,
        site: str,
        device: torch.device | int | None = None,
        report_recovery: bool = True,
    ) -> int:
        """Shrink KV cache GPU backing to relieve a runtime OOM.

        When ``report_recovery`` is True (the default for direct callers),
        immediately emits a recovered-OOM monitor report if any bytes were
        freed. Callers that retry the failed allocation (such as
        :func:`alloc_with_oom_kv_borrow`) pass ``report_recovery=False`` and
        call :meth:`report_recovery` only after the retry succeeds, so a failed
        retry preserves the fatal OOM reporting slot.

        Returns the number of bytes released by the KV cache manager (0 if
        borrowing is unavailable, inapplicable, or unable to reclaim any chunk).
        Never raises.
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
        with self._lock:
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                freed_bytes = int(kv_manager.borrow_gpu_memory_for_oom(target_borrow))
                if freed_bytes > 0:
                    self._borrow_events += 1
                    self._total_borrowed_bytes += freed_bytes
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            except Exception as exc:
                logger.warning(
                    f"OOM KV-cache borrow at {site!r} failed ({type(exc).__name__}: {exc})"
                )
                freed_bytes = 0

        if freed_bytes > 0 and report_recovery:
            self.report_recovery(
                freed_bytes,
                required_bytes=required_bytes,
                error=error,
                site=site,
            )
        return freed_bytes

    def report_recovery(
        self,
        freed_bytes: int,
        *,
        required_bytes: int,
        error: BaseException,
        site: str,
    ) -> None:
        """Emit the recovered-OOM monitor report after a retry succeeds. Never raises."""
        if freed_bytes <= 0:
            return
        recovery = f"borrowed {freed_bytes / (1 << 20):.1f} MiB from KV cache v2"
        monitor_triggers.notify_recovered_oom(
            error,
            site=site,
            recovery=recovery,
            owner=self._monitor_owner,
            background=True,
        )
        logger.warning(
            f"OOM recovery at {site}: temporarily shrank KVCacheManagerV2 GPU tier by "
            f"{freed_bytes / (1 << 20):.1f} MiB (requested {required_bytes / (1 << 20):.1f} MiB)"
        )

    def restore(self) -> int:
        """Best-effort restore of previously borrowed KV cache GPU quota.

        Returns the number of bytes restored (0 if nothing was borrowed or the
        device cannot expand back). Never raises.
        """
        kv_manager = self._kv_ref()
        if kv_manager is None:
            return 0
        # Fast path on the per-step hot path: avoid acquiring the lock or calling
        # torch.cuda.empty_cache() when no OOM borrow is pending restore.
        if not kv_manager.has_borrowed_gpu_memory():
            return 0
        with self._lock:
            if not kv_manager.has_borrowed_gpu_memory():
                return 0
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                restored = int(kv_manager.restore_borrowed_gpu_memory())
            except Exception as exc:
                logger.debug(
                    f"Best-effort KV-cache quota restore failed ({type(exc).__name__}: {exc})"
                )
                return 0
        if restored > 0:
            logger.info(
                f"Restored {restored / (1 << 20):.1f} MiB back to KVCacheManagerV2 GPU tier"
            )
        return restored


_registry_lock = threading.Lock()
_registered_borrowers: list[OomKvCacheBorrower] = []
_scoped_borrower = threading.local()
_in_borrow = threading.local()


@contextlib.contextmanager
def use_kv_cache_borrower(borrower: OomKvCacheBorrower | None) -> Iterator[None]:
    """Bind ``borrower`` to the current thread's serving execution scope.

    Scoped binding takes precedence over the process-wide fallback registry so
    coexisting executors in the same process always borrow from and restore
    their own ``KVCacheManagerV2`` without cross-executor interference.
    """
    prev = getattr(_scoped_borrower, "current", None)
    _scoped_borrower.current = borrower
    try:
        yield
    finally:
        _scoped_borrower.current = prev


def register_kv_cache_borrower(
    kv_cache_manager: _BorrowableKvManager,
    *,
    device: int | None = None,
    monitor_owner: object | None = None,
) -> OomKvCacheBorrower:
    """Register ``kv_cache_manager`` in the fallback borrower stack."""
    borrower = OomKvCacheBorrower(
        kv_cache_manager,
        device=device,
        monitor_owner=monitor_owner,
    )
    with _registry_lock:
        _registered_borrowers.append(borrower)
    return borrower


def unregister_kv_cache_borrower(borrower: OomKvCacheBorrower | None = None) -> None:
    """Unregister ``borrower`` (or clear all fallback entries when ``borrower`` is None)."""
    with _registry_lock:
        if borrower is None:
            _registered_borrowers.clear()
            return
        for idx in range(len(_registered_borrowers) - 1, -1, -1):
            if _registered_borrowers[idx] is borrower:
                _registered_borrowers.pop(idx)
                break


def get_active_kv_borrower() -> OomKvCacheBorrower | None:
    """Return the thread-scoped borrower if bound, else the latest registered fallback."""
    scoped = getattr(_scoped_borrower, "current", None)
    if scoped is not None:
        return scoped
    with _registry_lock:
        return _registered_borrowers[-1] if _registered_borrowers else None


def borrow_kv_cache_on_oom(
    required_bytes: int,
    *,
    error: BaseException,
    site: str,
    device: torch.device | int | None = None,
    report_recovery: bool = True,
) -> int:
    """Attempt to reclaim GPU memory from the active KVCacheManagerV2 after an OOM."""
    if getattr(_in_borrow, "active", False):
        return 0
    borrower = get_active_kv_borrower()
    if borrower is None:
        return 0
    _in_borrow.active = True
    try:
        return borrower.borrow(
            required_bytes,
            error=error,
            site=site,
            device=device,
            report_recovery=report_recovery,
        )
    finally:
        _in_borrow.active = False


def restore_borrowed_kv_cache() -> int:
    """Attempt best-effort restore on the active borrower (no-op if none)."""
    borrower = get_active_kv_borrower()
    if borrower is None:
        return 0
    return borrower.restore()


def alloc_with_oom_kv_borrow(
    alloc_fn: Callable[[], T],
    required_bytes: int,
    *,
    site: str,
    device: torch.device | int | None = None,
) -> T:
    """Run ``alloc_fn``; on ``torch.OutOfMemoryError``, borrow from KV cache v2 and retry once."""
    try:
        return alloc_fn()
    except torch.OutOfMemoryError as oom_err:
        borrower = get_active_kv_borrower()
        freed = borrow_kv_cache_on_oom(
            required_bytes,
            error=oom_err,
            site=site,
            device=device,
            report_recovery=False,
        )
        if freed <= 0:
            raise
        result = alloc_fn()
        if borrower is not None:
            borrower.report_recovery(
                freed,
                required_bytes=required_bytes,
                error=oom_err,
                site=site,
            )
        return result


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
