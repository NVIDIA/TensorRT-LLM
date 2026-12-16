# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of the executor's opt-in NUMA allocator."""

from __future__ import annotations

import ctypes
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch import host_numa
from tensorrt_llm._torch.pyexecutor import host_stall, numa_pinned
from tensorrt_llm._torch.pyexecutor.kv_cache import host_memory

pytestmark = pytest.mark.cpu_only


def test_numa_topology(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert numa_pinned.gpu_numa_node() is None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(host_stall, "_gpu_numa", lambda index: 3)
    with patch.object(host_numa, "host_numa_node", return_value=1) as query:
        assert numa_pinned.gpu_numa_node(torch.device("cpu")) is None
        assert numa_pinned.gpu_numa_node(torch.device("cuda")) == 1
        query.assert_called_once_with(2, require_vmm=False)
        query.return_value = None
        assert numa_pinned.gpu_numa_node(2) == 3

    monkeypatch.setattr(numa_pinned, "_SYSFS_NODE_ROOT", tmp_path)
    (tmp_path / "node1").mkdir()
    (tmp_path / "node1/cpulist").write_text("36-39,72-73\n")
    assert numa_pinned.numa_node_cpus(1) == {36, 37, 38, 39, 72, 73}
    assert numa_pinned.numa_node_cpus(9) is None


def test_default_and_pageable_do_not_probe_topology(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(numa_pinned, "prefer_pinned", lambda: True)
    with patch.object(numa_pinned, "_local_tensor") as allocate:
        for factory in (numa_pinned.numa_pinned_zeros, numa_pinned.numa_pinned_empty):
            with patch.object(
                torch, "zeros" if factory is numa_pinned.numa_pinned_zeros else "empty"
            ) as native:
                factory(3, 4, dtype=torch.int32)
                native.assert_called_once_with(
                    (3, 4), dtype=torch.int32, device="cpu", pin_memory=True
                )
            result = factory((3, 4), dtype=torch.int32, pin_memory=False, enabled=True)
            assert result.shape == (3, 4)
            assert result.dtype == torch.int32 and not result.is_pinned()
        allocate.assert_not_called()


@pytest.fixture
def two_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate two usable nodes and a CUDA device on node 1."""
    monkeypatch.delenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", raising=False)
    monkeypatch.setattr(numa_pinned, "_VMM_ARENAS", {})
    monkeypatch.setattr(numa_pinned, "prefer_pinned", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(host_memory, "host_numa_nodes", lambda: [0, 1])
    monkeypatch.setattr(host_memory, "launcher_allows_auto_numa", Mock(return_value=True))
    monkeypatch.setattr(numa_pinned, "gpu_numa_node", lambda device: 1)


@pytest.mark.usefixtures("two_nodes")
def test_disabled_or_unsafe_placement_never_allocates(monkeypatch: pytest.MonkeyPatch) -> None:
    with (
        patch.object(numa_pinned, "_vmm_slice") as vmm,
        patch.object(numa_pinned, "_registered_slice") as register,
    ):

        def check() -> None:
            for elements in (16, (1 << 20)):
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
            with patch.object(
                host_memory, "launcher_allows_auto_numa", return_value=allowed
            ) as policy:
                check()
                policy.assert_called_with(1, [0, 1], allow_full_mask=False)
        assert numa_pinned._local_tensor((0,), torch.int32, 0) is None
        vmm.assert_not_called()
        register.assert_not_called()


@pytest.mark.usefixtures("two_nodes")
def test_arena_alignment_and_rounded_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    class Chunk:
        def __init__(self, size: int, device: int, node: int) -> None:
            assert size == 2 << 20 and (device, node) == (0, 1)
            self.size = size
            self.data = (ctypes.c_ubyte * size)()
            self.address = ctypes.addressof(self.data)

    monkeypatch.setattr(host_numa, "host_numa_node", lambda device: 1)
    monkeypatch.setattr(host_numa, "host_numa_granularity", lambda node: 2 << 20)
    monkeypatch.setattr(host_numa, "HostNumaMem", Chunk)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(numa_pinned, "_VMM_ARENA_MAX_BYTES_PER_DEVICE", 3 << 20)
    empty, zeros = numa_pinned.pinned_buffer_factories(torch.device("cuda", 0))
    first = empty(1, dtype=torch.uint8)
    first.fill_(7)
    second = zeros(8, 4, dtype=torch.int64)
    assert second.data_ptr() - first.data_ptr() == 256
    assert tuple(second.shape) == (8, 4)
    assert first.item() == 7 and second.count_nonzero().item() == 0
    # The requested slice fits the remaining budget. A second 2 MiB chunk does not.
    assert numa_pinned._vmm_slice(1 << 20, 0, 1) is not None
    assert numa_pinned._vmm_slice(1 << 20, 0, 1) is None
    assert len(numa_pinned._VMM_ARENAS[(0, 1)]._mappings) == 1


@pytest.mark.usefixtures("two_nodes")
@pytest.mark.parametrize("nbytes", [2 << 20, (2 << 20) + 4], ids=["vmm-oom", "large"])
def test_registered_range_lives_until_last_view(nbytes: int) -> None:
    """Exercise real anonymous mmap and Torch storage. Only policy and CUDA calls are mocked."""
    events = []
    cuda = host_numa.cuda
    ok = cuda.CUresult.CUDA_SUCCESS

    def bind(address: int, size: int, node: int, mode: int) -> bool:
        assert size >= nbytes and node == 1 and mode == 1
        events.append(("bind", address))
        return True

    def register(address: int, size: int, flags: int) -> tuple:
        events.append(("register", address))
        return (ok,)

    def unregister(address: int) -> tuple:
        events.append(("unregister", address))
        return (ok,)

    with (
        patch.object(numa_pinned, "_vmm_slice", side_effect=MemoryError) as vmm,
        patch.object(host_memory, "mbind_numa_node", side_effect=bind),
        patch.object(cuda, "cuMemHostRegister", side_effect=register),
        patch.object(cuda, "cuMemHostGetDevicePointer", side_effect=lambda addr, flags: (ok, addr)),
        patch.object(cuda, "cuMemHostUnregister", side_effect=unregister),
        patch.object(torch.Tensor, "is_pinned", return_value=True),
        patch.object(torch.cuda, "synchronize") as synchronize,
    ):
        tensor = numa_pinned.numa_pinned_zeros(
            nbytes // 4, dtype=torch.int32, device=0, enabled=True
        )
        assert vmm.call_count == int(nbytes <= 2 << 20)
        address = tensor.data_ptr()
        assert events == [("bind", address), ("register", address)]
        view = tensor[1:].numpy()
        del tensor
        assert not view.any()
        synchronize.assert_not_called()
        del view
        synchronize.assert_called_once_with(0)
        assert events[-1] == ("unregister", address)


@pytest.mark.usefixtures("two_nodes")
def test_failed_binding_falls_back_to_torch() -> None:
    with (
        patch.object(host_numa, "host_numa_node", return_value=None),
        patch.object(host_memory, "mbind_numa_node", return_value=False),
        patch.object(host_numa.cuda, "cuMemHostRegister") as register,
        patch.object(torch, "empty") as empty,
    ):
        result = numa_pinned.numa_pinned_empty(32, device=0, dtype=torch.int32, enabled=True)
        register.assert_not_called()
        empty.assert_called_once_with((32,), dtype=torch.int32, device="cpu", pin_memory=True)
        assert result is empty.return_value


@pytest.mark.usefixtures("two_nodes")
def test_registered_range_with_a_different_device_address_is_released() -> None:
    """A zero-copy kernel receives the CPU pointer, so a device-only alias is unsafe."""
    driver = host_numa.cuda
    ok = driver.CUresult.CUDA_SUCCESS
    with (
        patch.object(numa_pinned, "_vmm_slice", return_value=None),
        patch.object(host_memory, "mbind_numa_node", return_value=True),
        patch.object(driver, "cuMemHostRegister", return_value=(ok,)) as register,
        patch.object(
            driver, "cuMemHostGetDevicePointer", side_effect=lambda addr, flags: (ok, addr + 4096)
        ),
        patch.object(driver, "cuMemHostUnregister", return_value=(ok,)) as unregister,
        patch.object(torch.cuda, "synchronize") as synchronize,
        patch.object(torch.Tensor, "is_pinned", return_value=True),
        patch.object(torch, "zeros") as zeros,
    ):
        result = numa_pinned.numa_pinned_zeros(32, device=0, dtype=torch.int32, enabled=True)
        zeros.assert_called_once_with((32,), dtype=torch.int32, device="cpu", pin_memory=True)
        assert result is zeros.return_value
        synchronize.assert_called_once_with(0)
        unregister.assert_called_once_with(register.call_args.args[0])
