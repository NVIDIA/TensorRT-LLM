# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Placement, fallback and storage lifetime of opt-in executor buffers."""

from __future__ import annotations

import ctypes
import gc
import mmap
from contextlib import AbstractContextManager, nullcontext
from unittest.mock import patch

import pytest
import torch
from cuda.bindings import driver
from cuda.bindings import runtime as cudart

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
        patch.object(numa_pinned.logger, "info_once") as info,
    ):
        for enabled in (False, True):
            buf = numa_pinned.numa_pinned_zeros(2, 4, dtype=torch.int32, enabled=enabled)
            assert buf.shape == (2, 4) and not buf.is_pinned() and not buf.count_nonzero()
        with patch.object(torch, "empty") as native:
            numa_pinned.numa_pinned_empty(16, dtype=torch.uint8, pin_memory=True)
            native.assert_called_once_with((16,), dtype=torch.uint8, device="cpu", pin_memory=True)
        allocate.assert_not_called()
        info.assert_called_once()
        assert "pageable" in info.call_args.args[0]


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
    monkeypatch.setattr(driver, "cuCtxGetCurrent", lambda: (driver.CUresult.CUDA_SUCCESS, 1))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(host_memory, "host_numa_nodes", lambda: [0, 1])
    monkeypatch.setattr(remote_donor, "_launcher_allows_auto_numa", lambda node, nodes: True)


@pytest.mark.usefixtures("two_nodes")
@pytest.mark.parametrize(
    "refusal, reason",
    [
        (patch.dict("os.environ", TLLM_NUMA_AWARE_WORKER_AFFINITY="0"), "worker affinity"),
        (patch.object(host_memory, "host_numa_nodes", return_value=[1]), "fewer than two"),
        (patch.object(numa_pinned, "gpu_numa_node", return_value=None), "unknown"),
        (patch.object(numa_pinned, "gpu_numa_node", return_value=2), "no available host memory"),
        (patch.object(numa_pinned, "prefer_pinned", return_value=False), "pageable"),
        (patch.object(torch.cuda, "is_current_stream_capturing", return_value=True), "capturing"),
        (patch.object(remote_donor, "_launcher_allows_auto_numa", return_value=False), "prevents"),
        (
            patch.object(remote_donor, "_launcher_allows_auto_numa", return_value=None),
            "could not read",
        ),
    ],
    ids=[
        "opt-out",
        "one-node",
        "unknown-node",
        "missing-node",
        "pageable",
        "capture",
        "policy-denied",
        "policy-unavailable",
    ],
)
def test_unsafe_placement_skips_both_allocators(
    refusal: AbstractContextManager, reason: str
) -> None:
    # Run earlier tests' finalizers now; they log through the logger this test patches.
    gc.collect()
    with (
        refusal,
        patch.object(driver, "cuCtxGetCurrent") as get_context,
        patch.object(numa_pinned, "_vmm_slice") as vmm,
        patch.object(numa_pinned, "_registered_buffer") as register,
        patch.object(numa_pinned.logger, "_appeared_keys", set()),
        patch.object(numa_pinned.logger, "log") as log,
    ):
        for elements in (16, 1 << 20):
            assert numa_pinned._local_tensor((elements,), torch.int32, 0) is None
        get_context.assert_not_called()
        vmm.assert_not_called()
        register.assert_not_called()
        log.assert_called_once()
        assert log.call_args.args[0] == numa_pinned.logger.INFO
        assert reason in log.call_args.args[1]


@pytest.mark.usefixtures("two_nodes")
@pytest.mark.parametrize("device, ordinal", [("cuda:2", 2), ("cuda", 3)])
def test_missing_context_binds_selected_device(device: str, ordinal: int) -> None:
    data = (ctypes.c_ubyte * 16)()
    with (
        patch.object(torch.cuda, "current_device", return_value=3),
        patch.object(numa_pinned, "gpu_numa_node", return_value=1) as lookup,
        patch.object(driver, "cuCtxGetCurrent", return_value=(driver.CUresult.CUDA_SUCCESS, 0)),
        patch.object(
            cudart, "cudaSetDevice", return_value=(cudart.cudaError_t.cudaSuccess,)
        ) as bind,
        patch.object(numa_pinned, "_vmm_slice", return_value=(data, ctypes.addressof(data))) as vmm,
        patch.object(torch.Tensor, "is_pinned", return_value=True),
    ):
        result = numa_pinned.numa_pinned_empty(16, dtype=torch.uint8, device=device, enabled=True)
        lookup.assert_called_once_with(ordinal)
        bind.assert_called_once_with(ordinal)
        vmm.assert_called_once_with(16, ordinal, 1)
        assert result.data_ptr() == ctypes.addressof(data)


@pytest.mark.usefixtures("two_nodes")
def test_context_setup_failure_skips_both_allocators() -> None:
    with (
        patch.object(driver, "cuCtxGetCurrent", return_value=(driver.CUresult.CUDA_SUCCESS, None)),
        patch.object(
            cudart, "cudaSetDevice", return_value=(cudart.cudaError_t.cudaErrorInvalidDevice,)
        ) as bind,
        patch.object(numa_pinned, "_vmm_slice") as vmm,
        patch.object(numa_pinned, "_registered_buffer") as register,
        patch.object(torch, "empty") as native,
    ):
        result = numa_pinned.numa_pinned_empty(16, dtype=torch.uint8, device=0, enabled=True)
        bind.assert_called_once_with(0)
        vmm.assert_not_called()
        register.assert_not_called()
        assert result is native.return_value


@pytest.mark.usefixtures("two_nodes")
def test_cpu_device_string_skips_numa() -> None:
    with (
        patch.object(numa_pinned, "gpu_numa_node") as lookup,
        patch.object(torch, "empty") as native,
    ):
        result = numa_pinned.numa_pinned_empty(16, dtype=torch.uint8, device="cpu", enabled=True)
        lookup.assert_not_called()
        native.assert_called_once_with((16,), dtype=torch.uint8, device="cpu", pin_memory=True)
        assert result is native.return_value


def test_oversized_slice_does_not_create_a_chunk() -> None:
    arena = numa_pinned._Arena()
    with patch.object(engram_memory, "HostNumaMem") as create:
        assert arena.allocate(numa_pinned._CHUNK_BYTES + 1, 0, 1) is None
        create.assert_not_called()
    assert not arena.chunks and arena.offset == arena.capacity == 0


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
    with patch.object(cudart, "cudaSetDevice") as bind:
        first = empty(1, dtype=torch.uint8)
        bind.assert_not_called()
    first.fill_(7)
    second = zeros(8, 4, dtype=torch.int64)
    assert second.data_ptr() - first.data_ptr() == 256
    assert first.item() == 7 and second.count_nonzero().item() == 0
    assert numa_pinned._vmm_slice(2 << 20, 0, 1) is not None
    assert numa_pinned._vmm_slice(2 << 20, 0, 1) is None
    chunks = numa_pinned._ARENAS[(0, 1)].chunks
    assert len(chunks) == 1

    monkeypatch.setattr(numa_pinned, "_ARENA_LIMIT", 8 << 20)
    start = numa_pinned._vmm_slice(2 << 20, 0, 1)
    assert len(chunks) == 2
    assert start == (chunks[1], chunks[1].address)
    assert numa_pinned._vmm_slice(2 << 20, 0, 1) == (chunks[1], chunks[1].address + (2 << 20))
    assert numa_pinned._vmm_slice(2 << 20, 0, 1) is None
    assert first.item() == 7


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
        patch.object(numa_pinned.logger, "warning_once") as warning,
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
        assert warning.call_count == vmm.call_count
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
@pytest.mark.parametrize("failure", ["mbind-failed", "register-failed", "different-gpu-address"])
def test_registration_fallback(failure: str) -> None:
    ok = driver.CUresult.CUDA_SUCCESS
    status = driver.CUresult.CUDA_ERROR_INVALID_CONTEXT if failure == "register-failed" else ok
    with (
        patch.object(engram_memory, "host_numa_node", return_value=None),
        patch.object(
            remote_donor, "_mbind_numa_node", return_value=failure != "mbind-failed"
        ) as mbind,
        patch.object(driver, "cuMemHostRegister", return_value=(status,)) as register,
        patch.object(
            driver, "cuMemHostGetDevicePointer", side_effect=lambda a, f: (ok, a + 4096)
        ) as pointer,
        patch.object(driver, "cuMemHostUnregister", return_value=(ok,)) as unregister,
        patch.object(torch.cuda, "synchronize"),
        patch.object(torch, "empty") as native,
        patch.object(numa_pinned.logger, "warning_once") as warning,
    ):
        result = numa_pinned.numa_pinned_empty(32, device=0, dtype=torch.int32, enabled=True)
        warning.assert_called_once()
        assert "PyTorch" in warning.call_args.args[0]
        native.assert_called_once_with((32,), dtype=torch.int32, device="cpu", pin_memory=True)
        assert result is native.return_value
        mbind.assert_called_once()
        assert register.call_count == int(failure != "mbind-failed")
        if failure == "different-gpu-address":
            pointer.assert_called_once()
            unregister.assert_called_once_with(register.call_args.args[0])
        else:
            pointer.assert_not_called()
            unregister.assert_not_called()
