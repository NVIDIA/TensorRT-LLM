# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind NCCL symmetric-window buffers to PyTorch CUDA graph memory pools.

Every TRT-LLM CUDA graph capture that may use NCCL symmetric windows must bind
its shared graph-pool handle with ``nccl_window_graph_owner``. Most captures
should use ``nccl_window_graph_capture``, which also starts the PyTorch graph
and defers automatic cyclic GC; direct captures that call ``capture_begin``
themselves must also hold ``defer_capture_gc()`` across ``capture_begin`` through
``capture_end``. Requesting a symmetric window during capture without an owner
logs a warning and aborts in default builds (when
``TLLM_NCCL_WINDOW_LIFECYCLE_ASSERT`` is enabled); with lifecycle assertions
disabled, it falls back to an unregistered buffer to prevent unsafe reuse.
"""

import contextlib
import functools
import operator
import threading
from typing import Any, Iterator

import torch

from .memory_buffer_utils import clear_memory_buffers_for_pool, defer_cyclic_gc, with_capture_pool
from .modules.multi_stream_utils import private_stream


def _route_memset_pass_to_private_stream() -> None:
    """Side-capture the fills of torch's capture-end memset->kernel pass on a private stream: the pool stream the pass
    takes can be the execution stream, where a failed side capture stays open and breaks the graph's instantiate."""
    try:
        from torch.cuda.graphs import _capture_fill_kernel
    except ImportError:
        return

    @functools.wraps(_capture_fill_kernel)
    def capture_fill_on_private_stream(
        ptr: int, nbytes: int, value: int, stream: torch.cuda.Stream
    ) -> tuple:
        return _capture_fill_kernel(
            ptr, nbytes, value, private_stream(stream.device.index, "memset_pass")
        )

    torch.cuda.graphs._capture_fill_kernel = capture_fill_on_private_stream


_route_memset_pass_to_private_stream()

_EAGER_OWNER = -1
_OWNER_BASE = 1 << 62
_next_pool_owner = _OWNER_BASE
_pool_owners: dict[tuple[int, int], int] = {}
_pool_owners_lock = threading.Lock()
_capture_owner = threading.local()


def defer_capture_gc() -> contextlib.AbstractContextManager[None]:
    """Disable automatic cyclic GC process-wide until every overlapping capture exits.

    Enter before ``capture_begin`` and exit only after ``capture_end`` (or
    ``torch.cuda.graph``'s exit) returns or raises; the last exit restores the
    GC state seen at the first entry. Shares the process-wide deferral depth
    with ``Buffers`` so concurrent buffer operations cannot re-enable GC mid-capture.
    """
    return defer_cyclic_gc()


def _pool_key(pool: Any) -> tuple[int, int]:
    if not isinstance(pool, tuple) or len(pool) != 2:
        raise TypeError(f"Expected a CUDA graph pool handle, got {pool!r}")
    try:
        return operator.index(pool[0]), operator.index(pool[1])
    except TypeError as error:
        raise TypeError(f"Invalid CUDA graph pool handle: {pool!r}") from error


def _get_or_create_pool_owner(pool: Any) -> tuple[int, bool]:
    global _next_pool_owner

    key = _pool_key(pool)
    with _pool_owners_lock:
        owner = _pool_owners.get(key)
        created = owner is None
        if owner is None:
            _next_pool_owner += 1
            owner = _next_pool_owner
            _pool_owners[key] = owner
        return owner, created


def _shared_pool_owner(pool: Any) -> int:
    owner, _ = _get_or_create_pool_owner(pool)
    return owner


@contextlib.contextmanager
def nccl_window_graph_owner(pool: Any) -> Iterator[None]:
    """Bind NCCL-window requests and ``Buffers`` capture pool tracking to a CUDA graph pool."""
    owner, created = _get_or_create_pool_owner(pool)
    previous_owner = getattr(_capture_owner, "value", _EAGER_OWNER)
    torch.ops.trtllm.set_nccl_window_graph_owner(owner)
    _capture_owner.value = owner
    completed = False
    try:
        with with_capture_pool(pool):
            yield
        completed = True
    finally:
        torch.ops.trtllm.set_nccl_window_graph_owner(previous_owner)
        _capture_owner.value = previous_owner
        if created and not completed:
            abandon_nccl_window_graph_owner(pool)


@contextlib.contextmanager
def nccl_window_graph_capture(
    graph: torch.cuda.CUDAGraph,
    pool: Any,
    **capture_kwargs: Any,
) -> Iterator[None]:
    with nccl_window_graph_owner(pool):
        device = torch.cuda.current_device()
        release_epoch = torch.ops.trtllm.get_nccl_window_buffer_release_epoch()
        # CUDA tensor finalizers can invalidate capture. Restore automatic GC only
        # after torch.cuda.graph has completed its exit or exception cleanup.
        with (
            defer_capture_gc(),
            torch.cuda.graph(graph, pool=pool, **capture_kwargs),
        ):
            # capture_begin has synchronized PyTorch warmup work. Promote explicitly
            # released windows before the captured body can request them.
            torch.ops.trtllm.promote_nccl_window_buffer_releases(device, release_epoch)
            yield


def promote_synchronized_nccl_window_releases() -> None:
    """Make windows released so far reusable from any stream, after a device sync.

    A released window stays bound to its release stream until promoted. Captures that
    run eager work first (breakable prefill warmup) must promote before that work, or
    best-fit depends on whether a rank's capture stream equals the release stream, and
    a rank that misses enters the collective window registration alone.
    """
    release_epoch = torch.ops.trtllm.get_nccl_window_buffer_release_epoch()
    torch.cuda.synchronize()
    torch.ops.trtllm.promote_nccl_window_buffer_releases(torch.cuda.current_device(), release_epoch)


def abandon_nccl_window_graph_owner(pool: Any) -> None:
    """Forget a locally failed pool without making its C++ NCCL windows reusable.

    Failure and destructor timing need not match across ranks. Keeping any C++
    buffers bound to their now-unreachable owner prevents that timing from
    changing later best-fit selection; communicator teardown reclaims them.
    Global ``Buffers`` blocks tagged with ``pool`` are released immediately so
    they do not pin the abandoned graph pool's segments.
    """
    key = _pool_key(pool)
    clear_memory_buffers_for_pool(key)
    with _pool_owners_lock:
        _pool_owners.pop(key, None)


def release_nccl_window_graph_owner(pool: Any) -> None:
    """Release NCCL-window ownership and global ``Buffers`` blocks for ``pool``.

    Called at coordinated teardown after all graphs captured in ``pool`` have
    been reset.
    """
    key = _pool_key(pool)
    clear_memory_buffers_for_pool(key)
    with _pool_owners_lock:
        owner = _pool_owners.get(key)
        if owner is not None:
            torch.ops.trtllm.release_nccl_window_graph_owner(owner)
            del _pool_owners[key]


@contextlib.contextmanager
def nccl_window_allocation_suppressed() -> Iterator[None]:
    """Serve NCCL-window requests on this thread from plain memory.

    The window pool is left untouched, so work that does not run in SPMD order
    across ranks cannot make a later request miss on only some ranks and enter
    the collective registration alone.
    """
    previous = torch.ops.trtllm.set_nccl_window_allocation_suppressed(True)
    try:
        yield
    finally:
        torch.ops.trtllm.set_nccl_window_allocation_suppressed(previous)
