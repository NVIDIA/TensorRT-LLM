# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU placement and mempolicy tests for NUMA-local pinned host helpers (``numa_pinned.py``)."""

from __future__ import annotations

import ctypes
import errno
import os
import platform

import pytest
import torch

from tensorrt_llm._torch.pyexecutor import numa_pinned
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.llmapi.utils import parse_cpu_list

_SYS_MOVE_PAGES_BY_ARCH: dict[str, int] = {
    "aarch64": 239,
    "x86_64": 279,
}


def _mems_allowed() -> set[int]:
    """Return the NUMA nodes this process may allocate from (its cpuset's mems)."""
    with open("/proc/self/status", encoding="utf-8") as f:
        entry = next(line for line in f if line.startswith("Mems_allowed_list:"))
    return set(parse_cpu_list(entry.split(":", 1)[1].strip()))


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
def test_numa_pinned_places_arena_buffer_and_sets_preferred_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HOST_NUMA arena page placement for 64 KiB buffers and MPOL_PREFERRED for fallback.

    Runs from another NUMA node's CPUs with an active 4 KiB remote pinned allocation keeping the
    CUDA driver's 2 MiB sub-allocator chunk open on the remote node:
    - The 64 KiB buffer comes from an isolated host-NUMA VMM arena with every page on the GPU node.
    - The 4 MiB fallback buffer is pinned and zero-filled, and ``numa_local_pin_context`` sets
      ``MPOL_PREFERRED`` on the GPU's node via real Linux syscalls and restores the prior policy.
    """
    monkeypatch.delenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", raising=False)
    # Give this test an isolated arena dict so earlier tests in the same pytest process cannot
    # exhaust the 32 MiB process-wide cap before this test runs. Existing mappings stay mapped.
    monkeypatch.setattr(numa_pinned, "_VMM_ARENAS", {})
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
        if vmm_supported:
            try:
                # Open the arena's first chunk from the other node's CPUs; skip only on node OOM.
                with torch.cuda.device(dev):
                    numa_pinned._get_vmm_arena(dev, gpu_node).alloc(1)
            except MemoryError:
                pytest.skip(f"no room for cuMemCreate on NUMA node {gpu_node}")

        torch._C._host_emptyCache()
        # Keep a 4 KiB pinned tensor alive on the remote node so the CUDA driver's 2 MiB
        # sub-allocator chunk is opened on ``other_node``.
        remote_anchor = torch.empty(4096, dtype=torch.uint8, pin_memory=prefer_pinned())
        remote_anchor.zero_()

        ring_slot = numa_pinned.numa_pinned_empty(65536, dtype=torch.uint8, device=dev)
        ring_slot.zero_()
        assert ring_slot.is_pinned()
        if vmm_supported:
            mappings = numa_pinned._VMM_ARENAS[(dev, gpu_node)]._mappings
            assert any(m.address <= ring_slot.data_ptr() < m.address + m.size for m in mappings), (
                "the 64 KiB buffer did not come from the host-NUMA arena"
            )
            ring_nodes = _page_numa_nodes(ring_slot)
            assert ring_nodes and all(node == gpu_node for node in ring_nodes), (
                f"Expected 64 KiB buffer pages on GPU NUMA node {gpu_node}, got {set(ring_nodes)}"
            )

        large_table = numa_pinned.numa_pinned_zeros(1 << 20, dtype=torch.int32, device=dev)
        assert large_table.is_pinned()
        assert int(large_table.sum().item()) == 0
        if policy is not None and gpu_node in _mems_allowed():
            with numa_pinned.numa_local_pin_context(dev):
                inside = numa_pinned._get_mempolicy()
            assert inside is not None
            word, bit = divmod(gpu_node, numa_pinned._ULONG_BITS)
            # 1 is MPOL_PREFERRED in <linux/mempolicy.h>: a strict bind would not spill.
            assert inside[0] == 1 and (inside[1][word] >> bit) & 1
            assert numa_pinned._get_mempolicy() == policy
        del remote_anchor
    finally:
        os.sched_setaffinity(0, prev_affinity)
