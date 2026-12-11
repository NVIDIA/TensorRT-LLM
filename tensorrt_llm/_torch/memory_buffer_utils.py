# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import math
import sys
import threading
from dataclasses import dataclass
from typing import Optional

import torch

from tensorrt_llm.logger import logger


class _ReleaseLock:
    """Reentrant lock for memory-monitor walks vs buffer/workspace releases.

    Acts as a no-op once the Python interpreter is finalizing: at exit, a
    daemon monitor thread frozen mid-walk would otherwise leave the underlying
    lock owned forever and hang finalizers (such as ``CUDAGraphRunner.__del__``
    or ``ModelEngine.__del__``), while nothing allocated afterwards needs the
    pinning guard.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._is_finalizing = sys.is_finalizing
        self._state = threading.local()

    def __enter__(self) -> bool:
        stack = getattr(self._state, "acquired", None)
        if stack is None:
            stack = []
            self._state.acquired = stack
        if self._is_finalizing():
            stack.append(False)
            return False
        self._lock.acquire()
        stack.append(True)
        return True

    def __exit__(self, *args: object) -> None:
        stack = getattr(self._state, "acquired", None)
        if stack and stack.pop():
            self._lock.release()

    def acquire(self, *args, **kwargs) -> bool:
        if self._is_finalizing():
            return False
        return self._lock.acquire(*args, **kwargs)

    def release(self) -> None:
        self._lock.release()


#: Synchronizes report-time storage pointer walks in the GPU memory monitor
#: against paths that drop the last Python reference to a cached buffer or
#: attention workspace before allocating a replacement. Never hold this lock
#: across a GPU allocation, because PyTorch's OOM observer captures a report
#: synchronously on the allocating thread. Finalizer-safe: becomes a no-op once
#: ``sys.is_finalizing()`` is true so daemon report threads frozen at exit
#: cannot deadlock teardown.
release_lock = _ReleaseLock()


def get_size_in_byte(target_shape: list[int], target_dtype: torch.dtype):
    return math.prod(target_shape) * target_dtype.itemsize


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

    def get_buffer(self, tensor_shape: list[int], dtype: torch.dtype,
                   buffer_name: str, reserve_buffer: bool):
        """Return a reusable buffer view for the requested shape/dtype.
        The returned tensor is backed by an underlying `torch.uint8` buffer. When
        no suitable buffer exists in the pool, a new tensor is created via
        `torch.empty`, so its contents are uninitialized. Overwrite the data before use if needed.
        """

        # all buffers are allocated with 1 byte element size
        required_memory_size = math.prod(tensor_shape) * dtype.itemsize

        candidate_blocks = self.buffers.get(buffer_name, [])

        # Find the best-fit available buffer.
        best_fit_block: Optional[BufferBlock] = None
        smallest_sufficient_size = float('inf')
        for block in candidate_blocks:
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

        with release_lock:
            for block in list(candidate_blocks):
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
        try:
            with torch.cuda.memory.use_mem_pool(get_shared_pool()):
                new_buffer_tensor = torch.empty((required_memory_size, ),
                                                device='cuda',
                                                dtype=torch.uint8)
        except Exception as ex:
            # Need to check if this is an OOM exception
            logger.debug(
                f"Exception happened to create tensor from given memory pool: {str(ex)}"
            )
            # if exception happens during allocating memory from shared pool, retry
            # to allocate from default pool
            new_buffer_tensor = torch.empty((required_memory_size, ),
                                            device='cuda',
                                            dtype=torch.uint8)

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
    with release_lock:
        for buffer_name, blocks in list(_buffer.buffers.items()):
            remaining = [b for b in blocks if b.is_reserved]
            freed = [b for b in blocks if not b.is_reserved]
            for block in freed:
                del block.buffer
            if remaining:
                _buffer.buffers[buffer_name] = remaining
            else:
                del _buffer.buffers[buffer_name]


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
