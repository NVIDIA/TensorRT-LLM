# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import functools
import gc
import math
import operator
import sys
import threading
from dataclasses import dataclass
from typing import Callable, Iterator, Optional, Union

import torch

from tensorrt_llm.logger import logger

#: Synchronizes report-time storage pointer walks in the GPU memory monitor
#: against paths that drop the last Python reference to a cached buffer or
#: attention workspace before allocating a replacement. Never hold it across a
#: GPU allocation, because PyTorch's OOM observer captures a report
#: synchronously on the allocating thread. Take it only through
#: :func:`release_guard`.
_release_lock = threading.RLock()


def release_guard(
    _is_finalizing: Callable[[], bool] = sys.is_finalizing,
    _noop: contextlib.AbstractContextManager = contextlib.nullcontext(),
) -> contextlib.AbstractContextManager:
    """Return ``_release_lock``, or a no-op once the interpreter is finalizing.

    At exit a daemon report thread frozen in its walk can own the lock forever,
    and nothing allocated afterwards needs the pinning guard. Returning the raw
    C ``threading.RLock`` avoids Python-level ``__enter__``/``__exit__``
    overhead and matches standard ``with threading.RLock():`` signal semantics
    (Ctrl-C safe on CPython 3.12; CPython 3.14's general ``with lock:`` signal
    caveat applies as with any Python lock).

    Args:
        _is_finalizing: Bound to ``sys.is_finalizing``, because module teardown
            can clear this module's globals before late finalizers run.
        _noop: The context returned while finalizing, bound for the same reason.

    Returns:
        The context manager to enter around the drop or report walk.
    """
    return _noop if _is_finalizing() else _release_lock


GraphPoolHandle = tuple[int, int]
GraphPoolLike = Union[GraphPoolHandle, "torch.cuda.MemPool"]

_gc_defer_lock = threading.RLock()
_gc_defer_depth = 0
_gc_defer_was_enabled = False
_gc_deferred_enable = False
_gc_enable_epoch = 0
_gc_waiters: set[object] = set()


class _DeferCyclicGC:
    """Process-wide reference-counted cyclic GC deferral context manager.

    Disables automatic cyclic GC until every overlapping scope (CUDA graph
    capture or ``Buffers`` critical section) exits, then restores the enabled
    state observed at the outermost entry.

    Entering threads announce themselves in ``_gc_waiters`` and call
    ``gc.disable()`` *before* taking ``_gc_defer_lock``, while an exiting
    outermost scope defers ``gc.enable()`` whenever ``_gc_waiters`` is
    non-empty (and re-disables if a waiter raced in). Combined with
    ``_gc_enable_epoch`` checked at both depth 0 and depth > 0, no exiting
    thread can re-enable GC while a waiter is acquiring the lock and no
    concurrent interleaving can lose the original GC-enabled state.

    If a signal/interrupt arrives during ``__enter__``, it finishes registering
    and immediately runs ``__exit__`` before re-raising so GC state is
    restored; two unavoidable Python-level windows remain (an interrupt at
    ``__exit__`` entry / lock wait, or a second interrupt while finishing an
    interrupted ``__enter__``).
    """

    __slots__ = ()

    def __enter__(self) -> None:
        global _gc_defer_depth, _gc_defer_was_enabled, _gc_deferred_enable
        global _gc_enable_epoch
        token = object()
        epoch: Optional[int] = None
        was_enabled: Optional[bool] = None
        counted = False
        interrupted: Optional[BaseException] = None
        max_attempts = 2
        for _ in range(max_attempts):
            try:
                _gc_waiters.add(token)
                if was_enabled is None:
                    epoch = _gc_enable_epoch
                    was_enabled = gc.isenabled()
                gc.disable()
                with _gc_defer_lock:
                    gc.disable()
                    epoch_changed = (epoch is not None
                                     and _gc_enable_epoch != epoch)
                    had_enabled = (was_enabled or _gc_deferred_enable
                                   or epoch_changed)
                    if _gc_defer_depth == 0:
                        _gc_defer_was_enabled = had_enabled
                    elif had_enabled:
                        _gc_defer_was_enabled = True
                    _gc_deferred_enable = False
                    _gc_defer_depth += 1
                    counted = True
                    _gc_waiters.discard(token)
                break
            except BaseException as exc:  # e.g. KeyboardInterrupt from a signal handler
                if interrupted is None:
                    interrupted = exc
                if counted:
                    break
        if counted:
            if interrupted is not None:
                # Registration completed, so the normal exit restores GC state.
                self.__exit__(None, None, None)
                raise interrupted
            return
        # Recovery failed before registration completed: unwind the waiter and
        # restore GC state if no other scope or waiter remains.
        try:
            _gc_waiters.discard(token)
            with _gc_defer_lock:
                epoch_changed = (epoch is not None
                                 and _gc_enable_epoch != epoch)
                had_enabled = (bool(was_enabled) or _gc_deferred_enable
                               or epoch_changed)
                if _gc_defer_depth == 0:
                    if had_enabled:
                        if _gc_waiters:
                            _gc_deferred_enable = True
                        else:
                            _gc_deferred_enable = False
                            _gc_enable_epoch += 1
                            gc.enable()
                            if _gc_waiters:
                                _gc_deferred_enable = True
                                gc.disable()
                elif had_enabled:
                    _gc_defer_was_enabled = True
        finally:
            if interrupted is not None:
                raise interrupted

    def __exit__(self, *args: object) -> None:
        global _gc_defer_depth, _gc_deferred_enable, _gc_enable_epoch
        with _gc_defer_lock:
            _gc_defer_depth -= 1
            if _gc_defer_depth == 0 and _gc_defer_was_enabled:
                if _gc_waiters:
                    _gc_deferred_enable = True
                else:
                    _gc_enable_epoch += 1
                    gc.enable()
                    if _gc_waiters:
                        _gc_deferred_enable = True
                        gc.disable()


_DEFER_CYCLIC_GC = _DeferCyclicGC()


def defer_cyclic_gc(
    _is_finalizing: Callable[[], bool] = sys.is_finalizing,
    _noop: contextlib.AbstractContextManager = contextlib.nullcontext(),
) -> contextlib.AbstractContextManager:
    """Disable automatic cyclic GC process-wide until every overlapping scope exits.

    Returns a no-op once the interpreter is finalizing, matching
    :func:`release_guard`, so late ``__del__`` finalizers never block on a
    global lock held by a frozen daemon thread or read cleared module globals.
    """
    return _noop if _is_finalizing() else _DEFER_CYCLIC_GC


def get_size_in_byte(target_shape: list[int], target_dtype: torch.dtype):
    return math.prod(target_shape) * target_dtype.itemsize


@functools.cache
def _cuda_available() -> bool:
    return torch.cuda.is_available()


def _current_cuda_device_index() -> Optional[int]:
    """Index of the active CUDA device, or ``None`` if CUDA is unavailable."""
    return torch.cuda.current_device() if _cuda_available() else None


def _normalize_pool_id(
    pool: Optional[GraphPoolLike], ) -> Optional[GraphPoolHandle]:
    """Return a normalized ``(int, int)`` pool id, or ``None`` if not a pool handle."""
    if pool is None:
        return None
    if hasattr(pool, "id"):
        pool = pool.id
    if isinstance(pool, tuple) and len(pool) == 2:
        try:
            return operator.index(pool[0]), operator.index(pool[1])
        except TypeError:
            return None
    return None


_capture_pool = threading.local()


def get_capture_pool() -> Optional[GraphPoolHandle]:
    """Return the CUDA graph pool id bound on this thread, or ``None``.

    Note that for breakable graphs this remains bound across eager breaks
    between segments; check ``torch.cuda.is_current_stream_capturing()`` (as
    ``_active_capture_pool_id`` does) to know whether a capture is active.
    """
    return getattr(_capture_pool, "value", None)


@contextlib.contextmanager
def with_capture_pool(pool: Optional[GraphPoolLike]) -> Iterator[None]:
    """Record the CUDA graph pool handle bound for capture on this thread.

    Args:
        pool: CUDA graph pool handle ``(int, int)``, ``torch.cuda.MemPool``, or
            ``None`` to temporarily clear the bound pool.

    Yields:
        None.
    """
    previous = get_capture_pool()
    _capture_pool.value = _normalize_pool_id(pool)
    try:
        yield
    finally:
        _capture_pool.value = previous


def _active_capture_pool_id() -> Optional[GraphPoolHandle]:
    """Return the capturing graph's pool id only while stream capture is active."""
    pool_id = get_capture_pool()
    if pool_id is None:
        return None
    if not torch.cuda.is_current_stream_capturing():
        return None
    return pool_id


@dataclass
class BufferBlock:
    """A container for a buffer tensor and its state.

    Attributes:
        buffer: Underlying raw ``torch.uint8`` allocation.
        is_reserved: Whether the block is pinned by a CUDA graph capture.
        pool_id: Normalized ``(int, int)`` CUDA graph pool handle that owns this
            block when allocated during a pool-tagged capture (or ``None`` for
            default-pool / untagged allocations).
    """
    buffer: torch.Tensor = None
    is_reserved: bool = False
    pool_id: Optional[GraphPoolHandle] = None


class Buffers:
    """
    Manages and reuses CUDA memory buffers to reduce allocation overhead,
    especially when interacting with CUDA graphs.

    This class maintains a pool of named buffers. When a buffer is requested,
    it tries to find an existing, available buffer that is large enough.
    If none is found, a new one is allocated and added to the pool. This helps
    avoid repeated allocations, which can be slow and cause memory fragmentation,
    particularly when the same operations are run inside and outside of a
    CUDA graph context.
    """

    def __init__(self):
        self.buffers: dict[str, list[BufferBlock]] = {}
        self._lock = threading.RLock()
        self._in_use_depth = 0
        self._pending_clear_pools: set[GraphPoolHandle] = set()
        self._release_hooks: list[Callable[[Optional[set[int]]], None]] = []

    def register_release_hook(
            self, hook: Callable[[Optional[set[int]]], None]) -> None:
        """Register a callback invoked inside ``release_guard()`` when blocks are freed.

        The hook receives the set of released ``untyped_storage().data_ptr()``
        values, or ``None`` for full-cache invalidation during ``clear_all()``.
        """
        with self._lock:
            self._release_hooks.append(hook)

    @staticmethod
    def _view_as(buffer: torch.Tensor, target_shape: list[int],
                 target_dtype: torch.dtype) -> torch.Tensor:
        """Safely creates a view of a raw byte buffer with the desired shape and dtype."""
        # The buffer is stored as uint8, so its numel is its size in bytes.
        required_memory_size = get_size_in_byte(target_shape, target_dtype)
        if buffer.numel() < required_memory_size:
            raise ValueError(
                "Buffer is too small for the requested shape and dtype.")

        # Slice the buffer to the exact required size, then view it with the correct type and shape.
        return buffer[:required_memory_size].view(target_dtype).view(
            target_shape)

    def _release_blocks(self,
                        should_release: Callable[[BufferBlock], bool],
                        *,
                        notify_all: bool = False) -> int:
        """Release blocks matching ``should_release`` and prune empty entries.

        Counts as an active use so a re-entrant ``clear_for_pool`` (for example
        from a finalizer run during ``del block.buffer``) is queued and flushed
        after the loop finishes.

        Returns:
            Total bytes of blocks released from the pool.
        """
        if not self.buffers and not (notify_all and self._release_hooks):
            return 0
        released_bytes = 0
        released_storages: Optional[set[int]] = (set() if
                                                 (self._release_hooks
                                                  and not notify_all) else None)
        self._in_use_depth += 1
        try:
            with release_guard():
                for buffer_name, blocks in list(self.buffers.items()):
                    remaining: list[BufferBlock] = []
                    for block in blocks:
                        if should_release(block):
                            released_bytes += block.buffer.numel()
                            if released_storages is not None:
                                released_storages.add(
                                    block.buffer.untyped_storage().data_ptr())
                            del block.buffer
                        else:
                            remaining.append(block)
                    if remaining:
                        self.buffers[buffer_name] = remaining
                    else:
                        del self.buffers[buffer_name]
                if notify_all and self._release_hooks:
                    for hook in tuple(self._release_hooks):
                        hook(None)
                elif released_storages:
                    for hook in tuple(self._release_hooks):
                        hook(released_storages)
        finally:
            self._in_use_depth -= 1
        return released_bytes

    def _evict_unreserved(self, *, device_index: Optional[int] = None) -> int:
        """Release unreserved blocks from the pool (optionally filtered by device index).

        Returns the total bytes of blocks released from the pool.
        """
        return self._release_blocks(lambda block: (not block.is_reserved and (
            device_index is None or block.buffer.get_device() == device_index)))

    @staticmethod
    def _allocate_raw(
        required_memory_size: int,
        active_capture_pool: Optional[GraphPoolHandle] = None,
    ) -> tuple[torch.Tensor, Optional[GraphPoolHandle]]:
        """Allocate a raw uint8 CUDA tensor, honoring a ``torch.cuda.MemPool`` if set."""
        allocated_pool_id = active_capture_pool
        shared_pool = get_shared_pool()
        if isinstance(shared_pool, torch.cuda.MemPool):
<<<<<<< HEAD
            # Inside use_mem_pool(shared_pool), PyTorch routes the allocation to
            # shared_pool.id regardless of any ambient capture pool, so tag the
            # block with shared_pool's id to keep clear_for_pool() accurate.
            pool_id = _normalize_pool_id(shared_pool)
            with torch.cuda.memory.use_mem_pool(shared_pool):
                try:
                    return (torch.empty((required_memory_size, ),
                                        device='cuda',
                                        dtype=torch.uint8), pool_id)
                except torch.OutOfMemoryError as ex:
                    logger.debug(
                        f"Shared memory pool OOM allocating {required_memory_size} bytes: {ex}; "
                        "falling back to default pool")
        return (torch.empty((required_memory_size, ),
                            device='cuda',
                            dtype=torch.uint8), allocated_pool_id)

    def retire_pool(self, pool: Optional[GraphPoolLike]) -> None:
        """Queue ``pool``'s blocks for release on the next outermost ``get_buffer`` or clear.

        Takes no lock and mutates no ``BufferBlock`` (``set.add`` is atomic), so
        GC finalizers can call this safely without risking cross-thread or
        re-entrant deadlocks while still preventing dead-pool blocks from
        accumulating across repeated engine rebuilds.

        Args:
            pool: CUDA graph pool handle ``(int, int)``, ``torch.cuda.MemPool``,
                or ``None`` (no-op).
        """
        pool_id = _normalize_pool_id(pool)
        if pool_id is not None:
            self._pending_clear_pools.add(pool_id)

    def _flush_pending_pool_clears(self) -> None:
        """Release any queued pools' blocks once no call on this thread is active."""
        while self._pending_clear_pools and self._in_use_depth == 0:
            pending: set[GraphPoolHandle] = set()
            # Drain with pop() rather than copy()+clear() so a concurrent
            # lock-free retire_pool() addition is never lost.
            while self._pending_clear_pools:
                try:
                    pending.add(self._pending_clear_pools.pop())
                except KeyError:
                    break
            if pending:
                self._release_blocks(lambda block: block.pool_id in pending)
=======
            try:
                with torch.cuda.memory.use_mem_pool(shared_pool):
                    return torch.empty((required_memory_size, ),
                                       device='cuda',
                                       dtype=torch.uint8)
            except torch.OutOfMemoryError as ex:
                logger.debug(
                    f"Shared memory pool OOM allocating {required_memory_size} bytes: {ex}; "
                    "falling back to default pool")
                from .memory.monitor import triggers as monitor_triggers
                with monitor_triggers.oom_retry_guard():
                    return torch.empty((required_memory_size, ),
                                       device='cuda',
                                       dtype=torch.uint8)
        return torch.empty((required_memory_size, ),
                           device='cuda',
                           dtype=torch.uint8)
>>>>>>> 9f6219b69f (Exclude beam/sparse offload from OOM borrow, guard Buffers retries, isolate post-shrink errors, and attach borrower before worker start)

    def get_buffer(self, tensor_shape: list[int], dtype: torch.dtype,
                   buffer_name: str, reserve_buffer: bool):
        """Return a reusable buffer view for the requested shape/dtype.

        The returned tensor is backed by an underlying ``torch.uint8`` buffer
        matched on the current CUDA device. When no suitable buffer exists in
        the pool, a new tensor is created via ``torch.empty``, so its contents
        are uninitialized. During a capture bound with ``with_capture_pool``,
        blocks tagged with a different graph pool are skipped so another pool's
        teardown cannot invalidate recorded addresses, which may allocate a
        fresh uninitialized block. Overwrite the data before use if needed.
        Outside CUDA stream capture, an allocation OOM may drop unreserved
        blocks held for other buffer names on the current device before
        retrying once.
        """
        with defer_cyclic_gc():
            with self._lock:
                is_capturing = torch.cuda.is_current_stream_capturing()
                # Drain pools retired earlier (e.g. from GC finalizers) before
                # entering the lookup/allocation path so retired blocks are
                # neither reused nor left occupying memory. Skip freeing during
                # CUDA stream capture because releasing CUDA allocations while
                # capturing can invalidate the capture; retired blocks are still
                # skipped in the lookup loop below.
                if not is_capturing:
                    self._flush_pending_pool_clears()
                self._in_use_depth += 1
                try:
                    # all buffers are allocated with 1 byte element size
                    required_memory_size = math.prod(
                        tensor_shape) * dtype.itemsize
                    target_device = _current_cuda_device_index()

                    candidate_blocks = self.buffers.get(buffer_name, [])
                    active_capture_pool = (get_capture_pool()
                                           if is_capturing else None)

                    # Find the best-fit available buffer on the current device.
                    best_fit_block: Optional[BufferBlock] = None
                    smallest_sufficient_size = float('inf')
                    for block in candidate_blocks:
                        if (block.pool_id is not None
                                and block.pool_id in self._pending_clear_pools):
                            continue
                        if (target_device is not None
                                and block.buffer.get_device() != target_device):
                            continue

                        # Never bake a tensor from another private CUDA graph pool into a
                        # newly captured graph (including an untracked plain torch.cuda.graph
                        # capture whose pool id is unknown): resetting the first pool would
                        # invalidate addresses recorded by the second graph.
                        if (is_capturing and block.pool_id is not None
                                and block.pool_id != active_capture_pool):
                            continue

                        # Skip buffers that are too small.
                        if block.buffer.numel() < required_memory_size:
                            continue

                        # Find the smallest buffer that is still large enough (best-fit).
                        if block.buffer.numel() < smallest_sufficient_size:
                            # Use reserved block if find one.
                            if best_fit_block is not None and best_fit_block.is_reserved and not block.is_reserved:
                                continue

                            best_fit_block = block
                            smallest_sufficient_size = block.buffer.numel()

                    if best_fit_block is not None:
                        if reserve_buffer:
                            best_fit_block.is_reserved = True
                        # A suitable buffer was found, so reuse it.
                        return self._view_as(best_fit_block.buffer,
                                             tensor_shape, dtype)

                    if not is_capturing:
                        released_storages: Optional[set[int]] = (
                            set() if self._release_hooks else None)
                        needs_empty_cache = False
                        with release_guard():
                            for block in list(candidate_blocks):
                                if (not block.is_reserved
                                        and (target_device is None
                                             or block.buffer.get_device()
                                             == target_device)):
                                    # Need to call del BufferBlock.buffer, otherwise memory isn't
                                    # released and OOM may happen.
                                    if released_storages is not None:
                                        released_storages.add(
                                            block.buffer.untyped_storage(
                                            ).data_ptr())
                                    buffer_size = block.buffer.numel()
                                    del block.buffer
                                    if buffer_size >= 1024 * 1024 * 1024:
                                        needs_empty_cache = True
                                    candidate_blocks.remove(block)
                            if released_storages:
                                for hook in tuple(self._release_hooks):
                                    hook(released_storages)
                            if needs_empty_cache:
                                torch.cuda.empty_cache()

                    # No suitable buffer was found, so allocate a new one.
                    # The new buffer is created with uint8 to represent raw bytes.
                    from .memory.oom_kv_borrow import alloc_with_oom_kv_borrow

                    def _alloc_with_unreserved_eviction(
                    ) -> tuple[torch.Tensor, Optional[tuple[int, int]]]:
                        try:
                            return self._allocate_raw(required_memory_size,
                                                      active_capture_pool)
                        except torch.OutOfMemoryError:
                            # Outside stream capture, drop unreserved blocks held for other
                            # buffer names on this device and retry once (PyTorch's caching
                            # allocator already releases cached blocks on allocation failure).
                            if is_capturing:
                                raise
                            released_bytes = self._evict_unreserved(
                                device_index=target_device)
                            if released_bytes == 0:
                                raise
                            logger.warning_once(
                                f"Evicted {released_bytes} bytes of unreserved buffers after OOM "
                                f"allocating {required_memory_size} bytes for {buffer_name!r}; "
                                "consider lowering kv_cache_config.free_gpu_memory_fraction or max_num_tokens",
                                key="buffers_oom_recovery",
                            )
                            logger.debug(
                                f"Evicted {released_bytes} bytes of unreserved buffers after OOM; "
                                f"retrying allocation of {required_memory_size} bytes for {buffer_name!r}"
                            )
                            from .memory.monitor import \
                                triggers as monitor_triggers
                            with monitor_triggers.oom_retry_guard():
                                return self._allocate_raw(
                                    required_memory_size, active_capture_pool)

                    new_buffer_tensor, allocated_pool_id = alloc_with_oom_kv_borrow(
                        _alloc_with_unreserved_eviction,
                        required_memory_size,
                        site=f"Buffers.get_buffer:{buffer_name}",
                        device=target_device,
                    )

                    new_block = BufferBlock(buffer=new_buffer_tensor,
                                            is_reserved=reserve_buffer,
                                            pool_id=allocated_pool_id)

                    # Add the new buffer to the pool for this name.
                    self.buffers.setdefault(buffer_name, []).append(new_block)
                    return self._view_as(new_block.buffer, tensor_shape, dtype)
                finally:
                    self._in_use_depth -= 1
                    if not is_capturing:
                        self._flush_pending_pool_clears()

    def clear_unreserved(self) -> None:
        """Release all non-reserved buffers in this pool."""
        with defer_cyclic_gc():
            with self._lock:
                self._release_blocks(lambda block: not block.is_reserved)
                self._flush_pending_pool_clears()

    def clear_all(
        self,
        _is_finalizing: Callable[[], bool] = sys.is_finalizing,
    ) -> None:
        """Release all buffers (including reserved ones) in this pool."""
        if _is_finalizing():
            self.buffers.clear()
            self._pending_clear_pools.clear()
            for hook in tuple(self._release_hooks):
                hook(None)
            return
        with defer_cyclic_gc():
            with self._lock:
                self._release_blocks(lambda _block: True, notify_all=True)
                self._flush_pending_pool_clears()

    def clear_for_pool(self, pool: Optional[GraphPoolLike]) -> None:
        """Release all buffers owned by ``pool`` (including reserved ones).

        Also flushes any pools queued earlier by :meth:`retire_pool`. If called
        re-entrantly (for example from a finalizer while this thread is inside
        ``get_buffer`` or a clear), the pool is queued and cleared as soon as
        the active ``get_buffer`` call or clear exits.

        Args:
            pool: CUDA graph pool handle ``(int, int)``, ``torch.cuda.MemPool``,
                or ``None`` (no-op).
        """
        pool_id = _normalize_pool_id(pool)
        if pool_id is None:
            return
        self._pending_clear_pools.add(pool_id)
        with defer_cyclic_gc():
            with self._lock:
                self._flush_pending_pool_clears()


_buffer = Buffers()


def get_memory_buffers():
    global _buffer
    return _buffer


def clear_memory_buffers():
    """Clear all non-reserved buffers from the global buffer pool.

    This should be called after warmup phases (e.g., autotuner warmup) that
    may allocate large workspace buffers sized for the maximum token count.
    Clearing these prevents them from inflating the memory baseline used by
    the KV cache profiler, which would otherwise reduce the memory available
    for activations during inference.
    """
    global _buffer
    _buffer.clear_unreserved()


def clear_memory_buffers_for_pool(pool: Optional[GraphPoolLike]) -> None:
    """Release all global buffer blocks allocated from ``pool``.

    Called when a CUDA graph pool is reset so reserved tensors cached in the
    process-wide ``Buffers`` singleton do not pin the dead graph pool's
    segments.

    Args:
        pool: CUDA graph pool handle ``(int, int)``, ``torch.cuda.MemPool``, or
            ``None`` (no-op).
    """
    global _buffer
    _buffer.clear_for_pool(pool)


def retire_memory_buffers_for_pool(pool: Optional[GraphPoolLike]) -> None:
    """GC-safe counterpart of :func:`clear_memory_buffers_for_pool`.

    Queues ``pool`` without acquiring any lock or mutating any ``BufferBlock``;
    the next outermost ``get_buffer`` or clear releases the retired blocks.

    Args:
        pool: CUDA graph pool handle ``(int, int)``, ``torch.cuda.MemPool``, or
            ``None`` (no-op).
    """
    global _buffer
    _buffer.retire_pool(pool)


_shared_pool = None


def set_shared_pool(shared_pool):
    """Sets the global memory pool for buffer allocation.

    Args:
        shared_pool: A ``torch.cuda.MemPool`` to use for allocations. Passing
            ``None`` or a non-``MemPool`` handle (such as a raw CUDA graph pool
            tuple) replaces the selected pool and disables explicit pool
            selection so allocations fall back to the default allocator.
    """
    global _shared_pool
    _shared_pool = shared_pool


def get_shared_pool():
    """Retrieves the current global memory pool.

    Returns:
        The current memory pool, or None if not set.
    """
    return _shared_pool


@contextlib.contextmanager
def with_shared_pool(shared_pool) -> contextlib.AbstractContextManager:
    """Temporarily sets a preferred memory pool and restores the outer pool on exit.

    This context manager replaces the selected pool for buffer allocations within
    the ``with`` block and restores the previously selected outer pool on exit,
    even if an exception occurs. Passing ``None`` or a non-``MemPool`` handle
    (such as a raw CUDA graph pool tuple) replaces the outer pool and disables
    explicit pool selection inside the block.

    Args:
        shared_pool: The ``torch.cuda.MemPool`` to use within the context, or
            ``None`` / a non-``MemPool`` handle to disable explicit pool
            selection until exit.

    Yields:
        None
    """
    old_shared_pool = get_shared_pool()
    set_shared_pool(shared_pool)
    try:
        yield
    finally:
        set_shared_pool(old_shared_pool)
