# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-GPU placement and direct pointer checks on multi-node NUMA hosts."""

import ctypes
import mmap
import os
import re
import weakref
from concurrent.futures import ThreadPoolExecutor

import pynvml
import pytest
import torch
from cuda.bindings import driver

from tensorrt_llm._torch.modules.engram._host_memory import (
    HostNumaMem,
    HostNumaOutOfMemoryError,
    HostRegisteredMem,
    host_numa_node,
)
from tensorrt_llm._torch.pyexecutor import numa_pinned
from tensorrt_llm._torch.pyexecutor.kv_cache import host_memory, remote_donor
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.profiler import pynvml_context

_MPOL_F_ADDR = 2

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _kernel_driver_major() -> int | None:
    # CUDA forward compatibility can expose a newer user-mode driver than the host kernel module.
    try:
        with pynvml_context():
            version = pynvml.nvmlSystemGetDriverVersion()
    except pynvml.NVMLError:
        return None
    if isinstance(version, bytes):
        version = version.decode("ascii", errors="replace")
    match = re.fullmatch(r"([1-9][0-9]*)(?:\.[0-9]+)*", version)
    return int(match[1]) if match else None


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
    allocate = numa_pinned._vmm_slice

    def first_slice(size: int, gpu: int, target: int) -> tuple[HostNumaMem, int] | None:
        try:
            return allocate(size, gpu, target)
        except HostNumaOutOfMemoryError:
            pytest.skip("GPU-local node is full")

    monkeypatch.setattr(numa_pinned, "_vmm_slice", first_slice)
    original = os.sched_getaffinity(0)
    remote = original - (numa_pinned.numa_node_cpus(node) or original)
    if not remote:
        pytest.skip("no CPUs available on another node")
    try:
        os.sched_setaffinity(0, remote)
        slot = numa_pinned.numa_pinned_empty(65536, dtype=torch.uint8, device=device, enabled=True)
        assert os.sched_getaffinity(0) == remote
        arena = numa_pinned._ARENAS.get((device, node))
        assert arena is not None and len(arena.chunks) == 1
        chunk = arena.chunks[0]
        assert chunk.numa_node == node
        assert slot.data_ptr() == chunk.address and slot.nbytes <= chunk.size
        slot.fill_(17)
        assert slot.is_pinned() and torch.equal(slot.to("cuda", non_blocking=True).cpu(), slot)
        first = slot.data_ptr() & -mmap.PAGESIZE
        pages = range(first, slot.data_ptr() + slot.nbytes, mmap.PAGESIZE)
        addresses = (ctypes.c_void_p * len(pages))(*pages)
        # An unwritten status must not look like a page on node 0.
        status = (ctypes.c_int * len(pages))(*([-1] * len(pages)))
        libnuma = ctypes.CDLL("libnuma.so.1")
        libnuma.numa_move_pages.argtypes = [
            ctypes.c_int,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
        ]
        libnuma.numa_move_pages.restype = ctypes.c_int
        if libnuma.numa_move_pages(0, len(pages), addresses, None, status, 0) != 0:
            pytest.skip("physical page queries unavailable")
        observed = set(status)
        if (
            node == 1
            and observed == {0}
            and re.search(r"\bH100\b", torch.cuda.get_device_name(device))
        ):
            driver_major = _kernel_driver_major()
            if driver_major is not None and driver_major < 545:
                pytest.xfail(
                    f"NVBug 7344452: H100 on R{driver_major} reports all HOST_NUMA pages "
                    "on node 0 when targeting node 1"
                )
        assert observed == {node}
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
    # A fresh thread cannot inherit a current CUDA context from earlier tests.
    with ThreadPoolExecutor(max_workers=1) as worker:
        table = worker.submit(
            numa_pinned.numa_pinned_zeros,
            1,
            17,
            2,
            24532,
            dtype=torch.int32,
            device=device,
            enabled=True,
        ).result()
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
    get_mempolicy = ctypes.CDLL("libnuma.so.1").get_mempolicy
    get_mempolicy.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.c_ulong,
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    get_mempolicy.restype = ctypes.c_long
    rc = get_mempolicy(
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
    rows = torch.tensor([16], dtype=torch.int32, device="cuda")
    scales = torch.tensor([2], dtype=torch.int32, device="cuda")
    offsets = torch.tensor([1], dtype=torch.int32, device="cuda")
    output = torch.empty((1, 1, 2, table.shape[-1]), dtype=torch.int32, device="cuda")
    copy_batch_block_offsets_to_device(
        table, output, rows, scales, offsets, torch.cuda.current_stream().cuda_stream
    )
    assert output[0, 0, :, -1].tolist() == [84, 85]
