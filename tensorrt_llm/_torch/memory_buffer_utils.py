# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import gc
import math
import operator
import threading
from dataclasses import dataclass
from typing import Callable, Iterator, Optional, Union

import torch

from tensorrt_llm.logger import logger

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
    ``gc.disable()`` *before* taking ``_gc_defer_lock`` (a re-entrant
    ``RLock`` entered via ``with`` so ``KeyboardInterrupt`` cannot leak it),
    while an exiting outermost scope defers ``gc.enable()`` whenever
    ``_gc_waiters`` is non-empty (and re-disables if a waiter raced in).
    Combined with ``_gc_enable_epoch`` checked at both depth 0 and depth > 0,
    no exiting thread can re-enable GC while a waiter is acquiring the lock
    and no concurrent interleaving can lose the original GC-enabled state.
    """

    __slots__ = ()

    def __enter__(self) -> None:
        global _gc_defer_depth, _gc_defer_was_enabled, _gc_deferred_enable
        global _gc_enable_epoch
        token = object()
        was_enabled = False
        _gc_waiters.add(token)
        try:
            epoch = _gc_enable_epoch
            was_enabled = gc.isenabled()
            gc.disable()
            with _gc_defer_lock:
                gc.disable()
                had_enabled = (was_enabled or _gc_deferred_enable
                               or (_gc_enable_epoch != epoch))
                if _gc_defer_depth == 0:
                    _gc_defer_was_enabled = had_enabled
                elif had_enabled:
                    _gc_defer_was_enabled = True
                _gc_deferred_enable = False
                _gc_defer_depth += 1
                _gc_waiters.discard(token)
        except BaseException:
            if token in _gc_waiters:
                _gc_waiters.discard(token)
                with _gc_defer_lock:
                    if (_gc_defer_depth == 0
                            and (was_enabled or _gc_deferred_enable)
                            and not _gc_waiters):
                        _gc_deferred_enable = False
                        _gc_enable_epoch += 1
                        gc.enable()
                        if _gc_waiters:
                            gc.disable()
                            _gc_deferred_enable = True
            raise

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
                        gc.disable()
                        _gc_deferred_enable = True


_DEFER_CYCLIC_GC = _DeferCyclicGC()


def defer_cyclic_gc() -> _DeferCyclicGC:
    """Disable automatic cyclic GC process-wide until every overlapping scope exits."""
    return _DEFER_CYCLIC_GC


def get_size_in_byte(target_shape: list[int], target_dtype: torch.dtype):
    return math.prod(target_shape) * target_dtype.itemsize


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

    def _release_blocks(self, should_release: Callable[[BufferBlock],
                                                       bool]) -> None:
        """Release blocks matching ``should_release`` and prune empty entries.

        Counts as an active use so a re-entrant ``clear_for_pool`` (for example
        from a finalizer run during ``del block.buffer``) is queued and flushed
        after the loop finishes.
        """
        self._in_use_depth += 1
        try:
            for buffer_name, blocks in list(self.buffers.items()):
                remaining: list[BufferBlock] = []
                for block in blocks:
                    if should_release(block):
                        del block.buffer
                    else:
                        remaining.append(block)
                if remaining:
                    self.buffers[buffer_name] = remaining
                else:
                    del self.buffers[buffer_name]
        finally:
            self._in_use_depth -= 1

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

    def get_buffer(self, tensor_shape: list[int], dtype: torch.dtype,
                   buffer_name: str, reserve_buffer: bool):
        """Return a reusable buffer view for the requested shape/dtype.

        The returned tensor is backed by an underlying ``torch.uint8`` buffer.
        When no suitable buffer exists in the pool, a new tensor is created via
        ``torch.empty``, so its contents are uninitialized. During a capture
        bound with ``with_capture_pool``, blocks tagged with a different graph
        pool are skipped so another pool's teardown cannot invalidate recorded
        addresses, which may allocate a fresh uninitialized block. Overwrite
        the data before use if needed.
        """
        with _DEFER_CYCLIC_GC:
            with self._lock:
                self._in_use_depth += 1
                try:
                    # all buffers are allocated with 1 byte element size
                    required_memory_size = math.prod(
                        tensor_shape) * dtype.itemsize

                    candidate_blocks = self.buffers.get(buffer_name, [])
                    active_capture_pool = _active_capture_pool_id()

                    # Find the best-fit available buffer.
                    best_fit_block: Optional[BufferBlock] = None
                    smallest_sufficient_size = float('inf')
                    for block in candidate_blocks:
                        # Never bake a tensor from another private CUDA graph pool into a
                        # newly captured graph: resetting the first pool would invalidate
                        # addresses recorded by the second graph.
                        if (active_capture_pool is not None
                                and block.pool_id is not None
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

                    for block in list(candidate_blocks):
                        if (active_capture_pool is not None
                                and block.pool_id is not None
                                and block.pool_id != active_capture_pool):
                            continue
                        if not block.is_reserved:
                            # Need to call del BufferBlock.buffer, otherwise memory isn't
                            # released and OOM may happen.
                            buffer_size = block.buffer.numel()
                            del block.buffer
                            if buffer_size >= 1024 * 1024 * 1024:
                                torch.cuda.empty_cache()
                            candidate_blocks.remove(block)

                    # No suitable buffer was found, so allocate a new one.
                    # The new buffer is created with uint8 to represent raw bytes.
                    new_buffer_tensor = None
                    allocated_pool_id = active_capture_pool
                    shared_pool = get_shared_pool()
                    if isinstance(shared_pool, torch.cuda.MemPool):
                        try:
                            with torch.cuda.memory.use_mem_pool(shared_pool):
                                new_buffer_tensor = torch.empty(
                                    (required_memory_size, ),
                                    device='cuda',
                                    dtype=torch.uint8)
                            if allocated_pool_id is None:
                                allocated_pool_id = _normalize_pool_id(
                                    shared_pool)
                        except Exception as ex:
                            # Need to check if this is an OOM exception
                            logger.debug(
                                f"Exception happened to create tensor from given memory pool: {str(ex)}"
                            )
                    if new_buffer_tensor is None:
                        # Allocate from the default pool when no MemPool is active
                        # or when allocating from the shared MemPool failed.
                        new_buffer_tensor = torch.empty(
                            (required_memory_size, ),
                            device='cuda',
                            dtype=torch.uint8)

                    new_block = BufferBlock(buffer=new_buffer_tensor,
                                            is_reserved=reserve_buffer,
                                            pool_id=allocated_pool_id)

                    # Add the new buffer to the pool for this name.
                    self.buffers.setdefault(buffer_name, []).append(new_block)
                    return self._view_as(new_block.buffer, tensor_shape, dtype)
                finally:
                    self._in_use_depth -= 1
                    self._flush_pending_pool_clears()

    def clear_unreserved(self) -> None:
        """Release all non-reserved buffers in this pool."""
        with _DEFER_CYCLIC_GC:
            with self._lock:
                self._release_blocks(lambda block: not block.is_reserved)
                self._flush_pending_pool_clears()

    def clear_all(self) -> None:
        """Release all buffers (including reserved ones) in this pool."""
        with _DEFER_CYCLIC_GC:
            with self._lock:
                self._release_blocks(lambda _block: True)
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
        with _DEFER_CYCLIC_GC:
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
        shared_pool: A CUDA memory pool object to use for allocations.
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
    """Temporarily sets a preferred memory pool and restores the previous one on exit.

    This context manager allows temporarily switching to a different memory pool
    for CUDA graph operations, ensuring the original pool is restored even if
    an exception occurs.

    Args:
        shared_pool: The memory pool to use within the context.

    Yields:
        None

    Example:
        >>> with with_shared_pool(shared_pool):
        ...     # Allocations within this block use shared_pool
        ...     tensor = allocate_buffer(...)
    """
    old_shared_pool = get_shared_pool()
    set_shared_pool(shared_pool)
    try:
        yield
    finally:
        set_shared_pool(old_shared_pool)
