# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-GPU placement and direct pointer checks on multi-node NUMA hosts."""

import ctypes
import mmap
import os
import weakref

import pytest
import torch
from cuda.bindings import driver

from tensorrt_llm._torch.modules.engram._host_memory import HostRegisteredMem, host_numa_node
from tensorrt_llm._torch.pyexecutor import numa_pinned
from tensorrt_llm._torch.pyexecutor.kv_cache import host_memory, remote_donor
from tensorrt_llm._utils import prefer_pinned

_MPOL_F_ADDR = 2

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture
def placement(monkeypatch: pytest.MonkeyPatch) -> tuple[int, int]:
    monkeypatch.delenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", raising=False)
    device = torch.cuda.current_device()
    node = numa_pinned.gpu_numa_node(device)
    nodes = host_memory.host_numa_nodes()
    if not prefer_pinned() or node is None or node not in nodes or len(nodes) < 2:
        pytest.skip("requires pinned memory, GPU locality and two host memory nodes")
    if not remote_donor._launcher_allows_auto_numa(node, nodes):
        pytest.skip("launcher policy prevents GPU-local placement")
    return device, node


def test_small_vmm_buffer_with_remote_cpu(
    monkeypatch: pytest.MonkeyPatch, placement: tuple[int, int]
) -> None:
    device, node = placement
    if host_numa_node(device) is None:
        pytest.skip("host NUMA VMM unavailable")
    monkeypatch.setattr(numa_pinned, "_ARENAS", {})
    original = os.sched_getaffinity(0)
    remote = original - (numa_pinned.numa_node_cpus(node) or original)
    if not remote:
        pytest.skip("no CPUs available on another node")
    try:
        os.sched_setaffinity(0, remote)
        with torch.cuda.device(device):
            try:
                numa_pinned._vmm_slice(1, device, node)
            except MemoryError:
                pytest.skip("GPU-local node is full")
        slot = numa_pinned.numa_pinned_empty(65536, dtype=torch.uint8, device=device, enabled=True)
        assert os.sched_getaffinity(0) == remote
        chunk = numa_pinned._ARENAS[(device, node)].chunks[0]
        assert chunk.address <= slot.data_ptr() < chunk.address + chunk.size
        slot.fill_(17)
        assert slot.is_pinned() and torch.equal(slot.to("cuda", non_blocking=True).cpu(), slot)
        first = slot.data_ptr() & -mmap.PAGESIZE
        pages = range(first, slot.data_ptr() + slot.nbytes, mmap.PAGESIZE)
        addresses = (ctypes.c_void_p * len(pages))(*pages)
        status = (ctypes.c_int * len(pages))()
        libnuma = ctypes.CDLL("libnuma.so.1")
        if libnuma.numa_move_pages(0, len(pages), addresses, None, status, 0) != 0:
            pytest.skip("physical page queries unavailable")
        assert set(status) == {node}
    finally:
        os.sched_setaffinity(0, original)


def test_registered_table_is_readable_by_block_offset_kernel(
    placement: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
        copy_batch_block_offsets_to_device,
    )

    device, node = placement
    attr = driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM
    for ordinal in range(torch.cuda.device_count()):
        result, supported = driver.cuDeviceGetAttribute(attr, ordinal)
        if result != driver.CUresult.CUDA_SUCCESS or not supported:
            pytest.skip("visible GPUs do not guarantee matching host and device addresses")

    # Allocate the kernel inputs first so cuMemHostRegister has a current CUDA context.
    rows = torch.tensor([16], dtype=torch.int32, device="cuda")
    scales = torch.tensor([2], dtype=torch.int32, device="cuda")
    offsets = torch.tensor([1], dtype=torch.int32, device="cuda")

    # The PyTorch fallback can also return pinned memory. Keep only a weak reference to the owner.
    register = numa_pinned._registered_buffer
    registered: weakref.ReferenceType[HostRegisteredMem] | None = None
    reason = "The allocator skipped host registration"

    def track_registration(nbytes: int, gpu: int, target: int) -> tuple[HostRegisteredMem, int]:
        nonlocal registered, reason
        try:
            owner, address = register(nbytes, gpu, target)
        except (ImportError, AttributeError, MemoryError, OSError, RuntimeError) as exc:
            reason = f"NUMA registration failed on GPU {gpu}, node {target}: {exc!r}"
            raise
        registered = weakref.ref(owner)
        return owner, address

    monkeypatch.setattr(numa_pinned, "_registered_buffer", track_registration)
    table = numa_pinned.numa_pinned_zeros(
        1, 17, 2, 24532, dtype=torch.int32, device=device, enabled=True
    )
    assert registered is not None, reason
    owner = registered()
    assert owner is not None and table.data_ptr() == owner.address, (
        "The table does not use the registered mapping"
    )
    assert table.is_pinned() and not table.count_nonzero()
    # Check the policy on the registered mapping after the temporary mapping closed.
    # MPOL_PREFERRED allows individual pages to spill under memory pressure.
    mode = ctypes.c_int(-1)
    mask = (ctypes.c_ulong * (max(1024, node + 1) // 64 + 1))()
    rc = ctypes.CDLL("libnuma.so.1").get_mempolicy(
        ctypes.byref(mode),
        mask,
        ctypes.c_ulong(len(mask) * 64),
        ctypes.c_void_p(table.data_ptr()),
        _MPOL_F_ADDR,
    )
    if rc:
        pytest.skip("get_mempolicy(MPOL_F_ADDR) unavailable")
    assert mode.value == remote_donor._MPOL_PREFERRED, (
        f"Registered mapping on GPU {device} has policy {mode.value}, "
        f"expected MPOL_PREFERRED for node {node}"
    )
    assert mask[node // 64] & (1 << (node % 64)), (
        f"Registered mapping on GPU {device} does not prefer node {node}. Node mask: {list(mask)}"
    )
    table[0, 16, 0, -1] = 42
    output = torch.empty((1, 1, 2, table.shape[-1]), dtype=torch.int32, device="cuda")
    copy_batch_block_offsets_to_device(
        table, output, rows, scales, offsets, torch.cuda.current_stream().cuda_stream
    )
    assert output[0, 0, :, -1].tolist() == [84, 85]
