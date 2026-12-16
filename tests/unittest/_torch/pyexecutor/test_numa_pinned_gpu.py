# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU placement and mempolicy tests for NUMA-local pinned host helpers (``numa_pinned.py``)."""

from __future__ import annotations

import ctypes
import errno
import os
import platform
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch import host_numa
from tensorrt_llm._torch.pyexecutor import numa_pinned
from tensorrt_llm._torch.pyexecutor.kv_cache import host_memory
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


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture
def placement(monkeypatch: pytest.MonkeyPatch) -> tuple[int, int]:
    monkeypatch.delenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", raising=False)
    if not prefer_pinned():
        pytest.skip("pinned host memory disabled")
    device = torch.cuda.current_device()
    node = numa_pinned.gpu_numa_node(device)
    nodes = host_memory.host_numa_nodes()
    if node is None or node not in nodes or len(nodes) < 2:
        pytest.skip("requires GPU locality and two host memory nodes")
    if host_memory.launcher_allows_auto_numa(node, nodes, allow_full_mask=False) is not True:
        pytest.skip("cannot select the GPU node under the current memory policy")
    return device, node


def test_small_buffer_uses_local_vmm(
    monkeypatch: pytest.MonkeyPatch, placement: tuple[int, int]
) -> None:
    """Verify VMM placement even when the calling CPU and an earlier allocation are remote."""
    device, node = placement
    if host_numa.host_numa_node(device) is None:
        pytest.skip("host NUMA VMM unavailable")
    monkeypatch.setattr(numa_pinned, "_VMM_ARENAS", {})
    original = os.sched_getaffinity(0)
    remote = original - (numa_pinned.numa_node_cpus(node) or original)
    if not remote:
        pytest.skip("no CPUs available on another node")
    try:
        os.sched_setaffinity(0, remote)
        # Keep an ordinary pinned allocation alive while the small allocation is made.
        anchor = torch.zeros(4096, dtype=torch.uint8, pin_memory=prefer_pinned())
        try:
            with torch.cuda.device(device):
                numa_pinned._vmm_slice(1, device, node)
        except MemoryError:
            pytest.skip("GPU-local host node is full")
        slot = numa_pinned.numa_pinned_empty(65536, dtype=torch.uint8, device=device, enabled=True)
        assert os.sched_getaffinity(0) == remote
        assert slot.is_pinned() and anchor.is_pinned()
        chunks = numa_pinned._VMM_ARENAS[(device, node)]._mappings
        assert any(
            chunk.address <= slot.data_ptr() < chunk.address + chunk.size for chunk in chunks
        )
        slot.fill_(17)
        assert torch.equal(slot.to("cuda", non_blocking=True).cpu(), slot)
        assert set(_page_numa_nodes(slot)) == {node}
    finally:
        os.sched_setaffinity(0, original)


def test_large_buffer_prefers_gpu_node(placement: tuple[int, int]) -> None:
    """Check the bound address and read it through the native page-table kernel."""
    from cuda.bindings import driver

    from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
        copy_batch_block_offsets_to_device,
    )

    device, node = placement
    for ordinal in range(torch.cuda.device_count()):
        result, supported = driver.cuDeviceGetAttribute(
            driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM,
            ordinal,
        )
        if result != driver.CUresult.CUDA_SUCCESS or not supported:
            pytest.skip("visible GPUs do not guarantee matching host and device addresses")

    original = os.sched_getaffinity(0)
    mbind = host_memory.mbind_numa_node
    bound = []

    def record_binding(address: int, size: int, target: int, mode: int) -> bool:
        if not mbind(address, size, target, mode):
            pytest.skip("range binding unavailable on this host")
        bound.append((address, size, target, mode))
        return True

    with patch.object(host_memory, "mbind_numa_node", record_binding):
        table = numa_pinned.numa_pinned_zeros(
            1, 17, 2, 24532, dtype=torch.int32, device=device, enabled=True
        )
    # MPOL_PREFERRED permits other nodes when the preferred node runs out of space.
    assert len(bound) == 1
    address, size, target, mode = bound[0]
    assert address == table.data_ptr() and size >= table.nbytes
    assert target == node and mode == 1
    assert os.sched_getaffinity(0) == original
    assert table.is_pinned() and table.count_nonzero().item() == 0
    table[0, 16, 0, -1] = 42
    rows = torch.tensor([16], dtype=torch.int32, device="cuda")
    scales = torch.tensor([2], dtype=torch.int32, device="cuda")
    offsets = torch.tensor([1], dtype=torch.int32, device="cuda")
    output = torch.empty((1, 1, 2, table.shape[-1]), dtype=torch.int32, device="cuda")
    copy_batch_block_offsets_to_device(
        table, output, rows, scales, offsets, torch.cuda.current_stream().cuda_stream
    )
    assert output[0, 0, :, -1].tolist() == [84, 85]
