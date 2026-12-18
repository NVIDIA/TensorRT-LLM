# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import functools
import math
import sys
import threading
from dataclasses import dataclass
from typing import Callable, Optional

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


def get_size_in_byte(target_shape: list[int], target_dtype: torch.dtype):
    return math.prod(target_shape) * target_dtype.itemsize


@functools.cache
def _cuda_available() -> bool:
    return torch.cuda.is_available()


def _current_cuda_device_index() -> Optional[int]:
    """Index of the active CUDA device, or ``None`` if CUDA is unavailable."""
    return torch.cuda.current_device() if _cuda_available() else None


@dataclass
class BufferBlock:
    """A container for a buffer tensor and its state."""
    buffer: torch.Tensor = None
    is_reserved: bool = False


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

    def _evict_unreserved(self, *, device_index: Optional[int] = None) -> int:
        """Release unreserved blocks from the pool (optionally filtered by device index).

        Returns the total bytes of blocks released from the pool.
        """
        released_bytes = 0
        with release_guard():
            for name, blocks in list(self.buffers.items()):
                remaining: list[BufferBlock] = []
                for block in blocks:
                    if (not block.is_reserved
                            and (device_index is None
                                 or block.buffer.get_device() == device_index)):
                        released_bytes += block.buffer.numel()
                        del block.buffer
                    else:
                        remaining.append(block)
                if remaining:
                    self.buffers[name] = remaining
                else:
                    del self.buffers[name]
        return released_bytes

    @staticmethod
    def _allocate_raw(required_memory_size: int) -> torch.Tensor:
        """Allocate a raw uint8 CUDA tensor, honoring a ``torch.cuda.MemPool`` if set."""
        shared_pool = get_shared_pool()
        if isinstance(shared_pool, torch.cuda.MemPool):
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

    def get_buffer(self, tensor_shape: list[int], dtype: torch.dtype,
                   buffer_name: str, reserve_buffer: bool):
        """Return a reusable buffer view for the requested shape/dtype.

        The returned tensor is backed by an underlying ``torch.uint8`` buffer
        matched on the current CUDA device. When no suitable buffer exists in
        the pool, a new tensor is created via ``torch.empty``, so its contents
        are uninitialized. Overwrite the data before use if needed. Outside
        CUDA stream capture, an allocation OOM may drop unreserved blocks held
        for other buffer names on the current device before retrying once.
        """

        # all buffers are allocated with 1 byte element size
        required_memory_size = math.prod(tensor_shape) * dtype.itemsize
        target_device = _current_cuda_device_index()

        candidate_blocks = self.buffers.get(buffer_name, [])

        # Find the best-fit available buffer on the current device.
        best_fit_block: Optional[BufferBlock] = None
        smallest_sufficient_size = float('inf')
        for block in candidate_blocks:
            if (target_device is not None
                    and block.buffer.get_device() != target_device):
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
            return self._view_as(best_fit_block.buffer, tensor_shape, dtype)

        is_capturing = torch.cuda.is_current_stream_capturing()
        if not is_capturing:
            with release_guard():
                for block in list(candidate_blocks):
                    if (not block.is_reserved and
                        (target_device is None
                         or block.buffer.get_device() == target_device)):
                        # Need to call del BufferBlock.buffer, otherwise memory isn't
                        # released and OOM may happen.
                        buffer_size = block.buffer.numel()
                        del block.buffer
                        if buffer_size >= 1024 * 1024 * 1024:
                            torch.cuda.empty_cache()
                        candidate_blocks.remove(block)

        # No suitable buffer was found, so allocate a new one.
        # The new buffer is created with uint8 to represent raw bytes.
        from .memory.oom_kv_borrow import alloc_with_oom_kv_borrow

        def _alloc_with_unreserved_eviction() -> torch.Tensor:
            try:
                return self._allocate_raw(required_memory_size)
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
                from .memory.monitor import triggers as monitor_triggers
                with monitor_triggers.oom_retry_guard():
                    return self._allocate_raw(required_memory_size)

        new_buffer_tensor = alloc_with_oom_kv_borrow(
            _alloc_with_unreserved_eviction,
            required_memory_size,
            site=f"Buffers.get_buffer:{buffer_name}",
            device=target_device,
        )

        new_block = BufferBlock(buffer=new_buffer_tensor,
                                is_reserved=reserve_buffer)

        # Add the new buffer to the pool for this name.
        self.buffers.setdefault(buffer_name, []).append(new_block)
        return self._view_as(new_block.buffer, tensor_shape, dtype)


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
    _buffer._evict_unreserved()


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
