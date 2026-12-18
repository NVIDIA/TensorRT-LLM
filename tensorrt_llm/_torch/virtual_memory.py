# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import functools
from contextlib import contextmanager
from typing import Generator, Protocol

import torch

from tensorrt_llm.bindings.internal.runtime import \
    CudaVirtualMemoryAllocatorRestoreMode as RestoreMode
from tensorrt_llm.bindings.internal.runtime import (
    get_virtual_memory_manager, pop_virtual_memory_allocator,
    push_virtual_memory_allocator)

from .memory.monitor import pools as monitor_pools
from .memory.monitor import triggers as monitor_triggers

__all__ = [
    "RestoreMode", "TaggedMemoryResource", "MemoryReleaseAbortedError",
    "backup_bytes", "current_tag", "maybe_scope", "scope", "preserve_contents",
    "release_with_tag", "materialize_with_tag", "release_host_backups_with_tag"
]


class MemoryReleaseAbortedError(RuntimeError):
    """Release failed, but resources and bindings are ready for execution again.

    Tagged allocations must still be intact when this exception is raised.
    Distributed callers must also establish that no peer committed a release.
    """

    def __init__(self,
                 message: str,
                 *,
                 reuse_state_changed: bool = False) -> None:
        """Record whether local recovery invalidated shared prefix state.

        Args:
            message: Release failure description.
            reuse_state_changed: Whether peers must invalidate reuse or stop.
        """
        super().__init__(message)
        self.reuse_state_changed = reuse_state_changed


@functools.cache
def _get_torch_pluggable_virtual_memory_allocator():
    th_common = next(path for path in torch.classes.loaded_libraries
                     if 'th_common' in path)
    virtual_memory_allocator = torch.cuda.CUDAPluggableAllocator(
        th_common, 'tensorrt_llm_virtual_memory_alloc',
        'tensorrt_llm_virtual_memory_free')
    return virtual_memory_allocator.allocator()


class _MultiPoolProxy:
    """Reference holder for MemPool objects allocated during a scope.

    Each MemPool can only be used in ``torch.cuda.use_mem_pool`` once and
    nesting is not supported.  When a nested scope exits we must resume
    the parent with a *fresh* MemPool.  This proxy accumulates every pool
    created for its scope so they all stay alive until the caller deletes
    the proxy.
    """

    def __init__(self,
                 tag: str,
                 mode: RestoreMode,
                 disk_backup_dir: str | None = None) -> None:
        self._pools: list[torch.cuda.MemPool] = []
        self.tag = tag
        self.mode = mode
        self.disk_backup_dir = disk_backup_dir

    def _add(self, pool: torch.cuda.MemPool):
        self._pools.append(pool)

    def __del__(self):
        self._pools.clear()


# Each open scope's pool context, proxy and tag; the tag registers the new
# pool a resumed parent scope opens.
_pool_stack: list[tuple[contextlib.AbstractContextManager, _MultiPoolProxy,
                        str]] = []


def current_tag() -> str | None:
    """Return the VMM tag for allocations in the innermost scope."""
    return _pool_stack[-1][2] if _pool_stack else None


def _scope(
    tag: str,
    mode: RestoreMode = RestoreMode.NONE,
    *,
    disk_backup_dir: str | None = None,
) -> Generator[_MultiPoolProxy, None, None]:
    """A context manager that routes allocations to virtual memory allocator
    using given tag and backed mode.  Supports nesting.

    :param tag: The tag to reference the memory for release and materialize
    :param mode: The backed mode to choose how the memory content is backed up
    :param disk_backup_dir: Absolute local directory for temporary direct-I/O files.
        None inherits the enclosing scope's directory, if any. There is no
        implicit directory for DISK. A configured directory also selects DISK
        for preserve_contents() within NONE or MEMSET.
    """

    # TODO(ytong): Remove these ugly code after we upgrade to PyTorch 2.10,
    #  which natively supports MemPool nesting:
    #  https://github.com/pytorch/pytorch/commit/d038b0130ec7c20ebcac219301292fd8e98a1ace
    if _pool_stack:
        parent_ctx, parent_proxy, _ = _pool_stack[-1]
        if disk_backup_dir is None:
            disk_backup_dir = parent_proxy.disk_backup_dir
        parent_ctx.__exit__(None, None, None)

    pushed_allocator = False
    child_pushed = False
    try:
        stream = torch.cuda.current_stream()
        push_virtual_memory_allocator(tag, mode, stream.cuda_stream,
                                      disk_backup_dir or "")
        pushed_allocator = True

        proxy = _MultiPoolProxy(tag, mode, disk_backup_dir)
        pool = torch.cuda.MemPool(
            _get_torch_pluggable_virtual_memory_allocator())
        # Lets the memory monitor name this pool and track its release.
        monitor_pools.register_pool(pool.id, f"sleep: {tag}", sleep_tag=tag)
        pool_ctx = torch.cuda.use_mem_pool(pool)
        pool_ctx.__enter__()
        proxy._add(pool)
        _pool_stack.append((pool_ctx, proxy, tag))
        child_pushed = True
        yield proxy
    finally:
        if child_pushed:
            current_ctx, _, _ = _pool_stack.pop()
            current_ctx.__exit__(None, None, None)
        if pushed_allocator:
            pop_virtual_memory_allocator()

        if _pool_stack:
            new_pool = torch.cuda.MemPool(
                _get_torch_pluggable_virtual_memory_allocator())
            _, parent_proxy, parent_tag = _pool_stack[-1]
            monitor_pools.register_pool(new_pool.id,
                                        f"sleep: {parent_tag}",
                                        sleep_tag=parent_tag)
            new_ctx = torch.cuda.use_mem_pool(new_pool)
            new_ctx.__enter__()
            parent_proxy._add(new_pool)
            _pool_stack[-1] = (new_ctx, parent_proxy, parent_tag)


scope = contextmanager(_scope)


@contextmanager
def preserve_contents() -> Generator[None, None, None]:
    """Preserve all allocations inside a scope that discards data on sleep.

    The metadata keeps the parent's tag, so it is released with its owning
    component, but restores its contents at the same addresses on wakeup.
    """
    if not _pool_stack or _pool_stack[-1][1].mode not in (RestoreMode.NONE,
                                                          RestoreMode.MEMSET):
        yield
        return
    parent = _pool_stack[-1][1]
    preserve_mode = (RestoreMode.DISK
                     if parent.disk_backup_dir is not None else RestoreMode.CPU)
    with scope(parent.tag, preserve_mode) as proxy:
        try:
            yield
        finally:
            parent._pools.extend(proxy._pools)


@contextmanager
def maybe_scope(
    enable: bool,
    tag: str,
    mode: RestoreMode = RestoreMode.NONE
) -> Generator[_MultiPoolProxy | None, None, None]:
    if enable:
        yield from _scope(tag, mode)
    else:
        yield


def backup_bytes(tags: list[str]) -> dict[str, int]:
    """Count valid VMM backups once per tag on this rank."""
    manager = get_virtual_memory_manager()
    host_bytes = disk_bytes = 0
    for tag in set(tags):
        host, disk = manager.backup_bytes(tag)
        host_bytes += host
        disk_bytes += disk
    return {"host_backup_bytes": host_bytes, "disk_backup_bytes": disk_bytes}


class TaggedMemoryResource(Protocol):
    """An owner of memory that is not allocated by the runtime allocator."""

    def release_memory(self, tags: tuple[str, ...]) -> None:
        """Release native backing before tagged allocator storage is released.

        Args:
            tags: Normalized tags owned by the caller's drained runtime.

        The caller must prevent new work and external access. Failures propagate;
        only MemoryReleaseAbortedError establishes recovered local execution,
        and its reuse_state_changed flag must still be checked across ranks.
        """
        ...

    def materialize_memory(self,
                           tags: tuple[str, ...],
                           *,
                           deadline: float | None = None) -> None:
        """Restore native backing after tagged storage and CUDA synchronization.

        Args:
            tags: Normalized tags whose native resources must be rebuilt.

        Rebuild graph-visible bindings before returning. Failures propagate and
        must keep admission closed; success alone is not distributed readiness.
        """
        ...


def release_with_tag(*tags: str,
                     resource: TaggedMemoryResource | None = None) -> int:
    """Release virtual memory allocated with given tags

    :param tags: The tag of the scope when the virtual memory is allocated
    :param resource: Native resource owner released before tagged allocations.
    :return: Number of memory blobs released
    """
    if resource is not None:
        resource.release_memory(tags)
    manager = get_virtual_memory_manager()
    released_blobs = 0
    for tag in tags:
        try:
            released_blobs += manager.release_with_tag(tag)
        finally:
            # A failing release still releases the tag's other blobs and drops
            # the failing one, so the tag is no longer backed either way.
            monitor_pools.mark_released((tag, ))
    return released_blobs


def materialize_with_tag(*tags: str,
                         resource: TaggedMemoryResource | None = None,
                         deadline: float | None = None) -> int:
    """Materialize virtual memory allocated with given tags

    :param tags: The tag of the scope when the virtual memory is allocated
    :param resource: Native owner restored after tagged allocations and CUDA synchronization.
    :param deadline: Optional monotonic deadline for the native owner's wake operation.
    :return: Number of memory blobs materialized
    """
    manager = get_virtual_memory_manager()
    materialized_blobs = 0
    try:
        for tag in tags:
            # A failing materialize rolls its tag back to released, so a tag
            # is marked backed only once its own call has succeeded.
            materialized_blobs += manager.materialize_with_tag(tag)
            monitor_pools.mark_materialized((tag, ))
        if resource is not None:
            torch.cuda.synchronize()
            if deadline is None:
                resource.materialize_memory(tags)
            else:
                resource.materialize_memory(tags, deadline=deadline)
    except Exception as exc:
        # Materializing allocates outside PyTorch, so no allocator hook sees
        # a failure; every caller (the sleep/wakeup listener and
        # BaseWorker.wakeup) reaches the memory monitor through here.
        monitor_triggers.notify_error(str(exc), error=exc)
        raise
    return materialized_blobs


def release_host_backups_with_tag(tag: str) -> int:
    """Wait for restoration copies, then discard a tag's host backups.

    Serialize this operation with release/materialize for the same tag.
    Sleeping allocations are rejected. GPU allocations remain unchanged.
    """
    return get_virtual_memory_manager().release_host_backups_with_tag(tag)
