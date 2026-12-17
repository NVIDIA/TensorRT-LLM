# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Placement, fallback and storage lifetime of opt-in executor buffers."""

from __future__ import annotations

import ctypes
import mmap
from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch
from cuda.bindings import driver

from tensorrt_llm._torch.modules.engram import _host_memory as engram_memory
from tensorrt_llm._torch.pyexecutor import host_stall, numa_pinned
from tensorrt_llm._torch.pyexecutor.kv_cache import host_memory, remote_donor
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

pytestmark = pytest.mark.cpu_only


def test_default_and_pageable_buffers_do_not_query_numa() -> None:
    assert RuntimeHooks().numa_local_pinned_buffers is False
    with (
        patch.object(numa_pinned, "_local_tensor") as allocate,
        patch.object(numa_pinned, "prefer_pinned", return_value=False),
    ):
        for enabled in (False, True):
            buf = numa_pinned.numa_pinned_zeros(2, 4, dtype=torch.int32, enabled=enabled)
            assert buf.shape == (2, 4) and not buf.is_pinned() and not buf.count_nonzero()
        with patch.object(torch, "empty") as native:
            numa_pinned.numa_pinned_empty(16, dtype=torch.uint8, pin_memory=True)
            native.assert_called_once_with((16,), dtype=torch.uint8, device="cpu", pin_memory=True)
        allocate.assert_not_called()


@pytest.mark.parametrize(
    "result, node, use_fallback",
    [
        (driver.CUresult.CUDA_SUCCESS, 0, False),
        (driver.CUresult.CUDA_SUCCESS, -1, True),
        (driver.CUresult.CUDA_ERROR_INVALID_VALUE, 0, True),
    ],
)
def test_gpu_numa_node(result: driver.CUresult, node: int, use_fallback: bool) -> None:
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(driver, "cuDeviceGetAttribute", return_value=(result, node)) as query,
        patch.object(host_stall, "_gpu_numa", return_value=1) as fallback,
    ):
        resolved = numa_pinned.gpu_numa_node(2)

    query.assert_called_once_with(driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, 2)
    if use_fallback:
        fallback.assert_called_once_with(2)
        assert resolved == 1
    else:
        fallback.assert_not_called()
        assert resolved == 0


@pytest.fixture
def two_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", raising=False)
    monkeypatch.setattr(numa_pinned, "_ARENAS", {})
    monkeypatch.setattr(numa_pinned, "prefer_pinned", lambda: True)
    monkeypatch.setattr(numa_pinned, "gpu_numa_node", lambda device: 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(host_memory, "host_numa_nodes", lambda: [0, 1])
    monkeypatch.setattr(remote_donor, "_launcher_allows_auto_numa", lambda node, nodes: True)


@pytest.mark.usefixtures("two_nodes")
def test_unsafe_placement_skips_both_allocators(monkeypatch: pytest.MonkeyPatch) -> None:
    with (
        patch.object(numa_pinned, "_vmm_slice") as vmm,
        patch.object(numa_pinned, "_registered_buffer") as register,
    ):

        def check() -> None:
            for elements in (16, 1 << 20):
                assert numa_pinned._local_tensor((elements,), torch.int32, 0) is None

        monkeypatch.setenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", "0")
        check()
        monkeypatch.delenv("TLLM_NUMA_AWARE_WORKER_AFFINITY")
        with patch.object(host_memory, "host_numa_nodes", return_value=[1]):
            check()
        with patch.object(numa_pinned, "gpu_numa_node", return_value=None):
            check()
        with patch.object(numa_pinned, "prefer_pinned", return_value=False):
            check()
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            check()
        for allowed in (False, None):
            with patch.object(remote_donor, "_launcher_allows_auto_numa", return_value=allowed):
                check()
        vmm.assert_not_called()
        register.assert_not_called()


@pytest.mark.usefixtures("two_nodes")
def test_arena_alignment_and_rounded_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    class Chunk:
        def __init__(self, size: int, device: int, node: int) -> None:
            assert size == 2 << 20 and (device, node) == (0, 1)
            # Simulate a driver that rounds the requested size up.
            self.size = 4 << 20
            self.data = (ctypes.c_ubyte * self.size)()
            self.address = ctypes.addressof(self.data)

    monkeypatch.setattr(engram_memory, "host_numa_node", lambda device: 1)
    monkeypatch.setattr(engram_memory, "HostNumaMem", Chunk)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(numa_pinned, "_ARENA_LIMIT", 6 << 20)
    empty, zeros = numa_pinned.pinned_buffer_factories(torch.device("cuda", 0))
    first = empty(1, dtype=torch.uint8)
    first.fill_(7)
    second = zeros(8, 4, dtype=torch.int64)
    assert second.data_ptr() - first.data_ptr() == 256
    assert first.item() == 7 and second.count_nonzero().item() == 0
    assert numa_pinned._vmm_slice(2 << 20, 0, 1) is not None
    assert numa_pinned._vmm_slice(2 << 20, 0, 1) is None
    assert len(numa_pinned._ARENAS[(0, 1)].chunks) == 1


@pytest.mark.usefixtures("two_nodes")
@pytest.mark.parametrize("nbytes", [2 << 20, (2 << 20) + 4], ids=["vmm-oom", "large"])
def test_registered_pages_survive_until_last_view(nbytes: int) -> None:
    """Use real shared pages and Torch storage. Mock CUDA registration and NUMA policy."""
    ok = driver.CUresult.CUDA_SUCCESS
    events = []
    populate = host_memory.populate

    def bind(address: int, size: int, node: int, mode: int) -> bool:
        assert size >= nbytes and size % mmap.PAGESIZE == 0
        assert node == 1 and mode == remote_donor._MPOL_PREFERRED
        events.append("bind")
        return True

    def place(region: mmap.mmap, address: int, size: int) -> None:
        populate(region, address, size)
        region[0] = 73
        events.append("populate")

    def register(address: int, size: int, flags: int) -> tuple:
        # The second mapping must expose the very pages faulted through the first one.
        assert ctypes.c_ubyte.from_address(address).value == 73
        events.append("register")
        return (ok,)

    with (
        patch.object(numa_pinned, "_vmm_slice", side_effect=MemoryError) as vmm,
        patch.object(remote_donor, "_mbind_numa_node", side_effect=bind),
        patch.object(host_memory, "populate", side_effect=place),
        patch.object(driver, "cuMemHostRegister", side_effect=register),
        patch.object(driver, "cuMemHostGetDevicePointer", side_effect=lambda a, flags: (ok, a)),
        patch.object(driver, "cuMemHostUnregister", return_value=(ok,)) as unregister,
        patch.object(torch.Tensor, "is_pinned", return_value=True),
        patch.object(torch.cuda, "synchronize") as synchronize,
    ):
        tensor = numa_pinned.numa_pinned_zeros(
            nbytes // 4, dtype=torch.int32, device=0, enabled=True
        )
        assert vmm.call_count == int(nbytes <= 2 << 20)
        assert events == ["bind", "populate", "register"]
        address = tensor.data_ptr()
        view = tensor[:-1].numpy()
        del tensor
        assert not view.any()
        synchronize.assert_not_called()
        unregister.assert_not_called()
        del view
        synchronize.assert_called_once_with(0)
        unregister.assert_called_once_with(address)


@pytest.mark.usefixtures("two_nodes")
@pytest.mark.parametrize("bound", [False, True], ids=["mbind-failed", "different-gpu-address"])
def test_registration_fallback(bound: bool) -> None:
    ok = driver.CUresult.CUDA_SUCCESS
    with (
        patch.object(engram_memory, "host_numa_node", return_value=None),
        patch.object(remote_donor, "_mbind_numa_node", return_value=bound),
        patch.object(driver, "cuMemHostRegister", return_value=(ok,)) as register,
        patch.object(driver, "cuMemHostGetDevicePointer", side_effect=lambda a, f: (ok, a + 4096)),
        patch.object(driver, "cuMemHostUnregister", return_value=(ok,)) as unregister,
        patch.object(torch.cuda, "synchronize"),
        patch.object(torch, "empty") as native,
    ):
        result = numa_pinned.numa_pinned_empty(32, device=0, dtype=torch.int32, enabled=True)
        native.assert_called_once_with((32,), dtype=torch.int32, device="cpu", pin_memory=True)
        assert result is native.return_value
        if bound:
            unregister.assert_called_once_with(register.call_args.args[0])
        else:
            register.assert_not_called()
            unregister.assert_not_called()
