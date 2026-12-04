# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU placement tests for NUMA-local pinned host memory helpers (``numa_pinned.py``)."""

from __future__ import annotations

import ctypes
import errno
import os
import platform

import pytest
import torch

from tensorrt_llm._torch.pyexecutor import numa_pinned
from tensorrt_llm._utils import prefer_pinned

_SYS_MOVE_PAGES_BY_ARCH: dict[str, int] = {
    "aarch64": 239,
    "x86_64": 279,
}


def _page_numa_nodes(tensor: torch.Tensor) -> list[int]:
    """Query the physical NUMA node of every page backing ``tensor`` via ``move_pages(2)``."""
    sysno = _SYS_MOVE_PAGES_BY_ARCH.get(platform.machine().lower())
    if sysno is None:
        pytest.skip(f"move_pages syscall number unknown for {platform.machine()}")
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    page_size = os.sysconf("SC_PAGE_SIZE")
    base = tensor.data_ptr()
    end = base + tensor.numel() * tensor.element_size()
    first_page = base & ~(page_size - 1)
    addrs = list(range(first_page, end, page_size))
    count = len(addrs)
    pages_arr = (ctypes.c_void_p * count)(*addrs)
    status_arr = (ctypes.c_int * count)(*([-1] * count))
    ctypes.set_errno(0)
    rc = int(
        libc.syscall(
            ctypes.c_long(sysno),
            ctypes.c_int(0),
            ctypes.c_ulong(count),
            pages_arr,
            ctypes.c_void_p(0),
            status_arr,
            ctypes.c_int(0),
        )
    )
    if rc != 0:
        err = ctypes.get_errno()
        if err in (errno.EPERM, errno.ENOSYS):
            pytest.skip(f"move_pages unavailable (errno={err})")
        raise OSError(err, os.strerror(err))
    return [int(status_arr[i]) for i in range(count)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_numa_pinned_places_small_and_large_buffers_on_gpu_numa_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both small (64 KiB VMM-arena) and large (4 MiB MPOL_PREFERRED) buffers land on the GPU node.

    Even when the calling thread is pinned to another NUMA node and a small pinned allocation
    from that other node keeps an off-node 2 MiB CUDA driver chunk open, every page of both
    allocations resides on the GPU's local host NUMA node.
    """
    monkeypatch.delenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", raising=False)
    if not prefer_pinned():
        pytest.skip("pinned host memory disabled in this environment")
    torch.cuda.init()
    dev = torch.cuda.current_device()
    gpu_node = numa_pinned.gpu_numa_node(dev)
    if gpu_node is None:
        pytest.skip("GPU has no reported host NUMA node")

    avail_cpus = os.sched_getaffinity(0)
    other_node: int | None = None
    other_cpus: set[int] = set()
    node_root = "/sys/devices/system/node"
    if not os.path.isdir(node_root):
        pytest.skip("sysfs node topology unavailable")
    for name in sorted(os.listdir(node_root)):
        if not name.startswith("node") or not name[4:].isdigit():
            continue
        candidate = int(name[4:])
        if candidate == gpu_node:
            continue
        cpus = numa_pinned.numa_node_cpus(candidate)
        if cpus and (cpus & avail_cpus):
            other_node = candidate
            other_cpus = cpus & avail_cpus
            break
    if other_node is None:
        pytest.skip("requires at least two accessible NUMA nodes")

    # Skip if the process already runs under an explicit non-default numactl policy.
    policy = numa_pinned._get_mempolicy()
    if numa_pinned._has_explicit_caller_mempolicy(policy):
        pytest.skip("process has an explicit non-default mempolicy")

    vmm_supported = numa_pinned._vmm_host_numa_node(dev) is not None
    prev_affinity = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, other_cpus)
        torch._C._host_emptyCache()
        # Keep a 4 KiB pinned tensor alive on the remote node so the CUDA driver's 2 MiB
        # sub-allocator chunk is opened on ``other_node``.
        remote_anchor = torch.empty(4096, dtype=torch.uint8, pin_memory=prefer_pinned())
        remote_anchor.zero_()

        ring_slot = numa_pinned.numa_pinned_empty(65536, dtype=torch.uint8, device=dev)
        ring_slot.zero_()
        assert ring_slot.is_pinned()
        if vmm_supported:
            ring_nodes = _page_numa_nodes(ring_slot)
            assert ring_nodes and all(node == gpu_node for node in ring_nodes), (
                f"Expected 64 KiB buffer pages on GPU NUMA node {gpu_node}, got {set(ring_nodes)}"
            )

        large_table = numa_pinned.numa_pinned_zeros(1 << 20, dtype=torch.int32, device=dev)
        assert large_table.is_pinned()
        assert int(large_table.sum().item()) == 0
        if policy is not None:
            large_nodes = _page_numa_nodes(large_table)
            assert large_nodes and all(node == gpu_node for node in large_nodes), (
                f"Expected 4 MiB buffer pages on GPU NUMA node {gpu_node}, got {set(large_nodes)}"
            )
        del remote_anchor
    finally:
        os.sched_setaffinity(0, prev_affinity)
