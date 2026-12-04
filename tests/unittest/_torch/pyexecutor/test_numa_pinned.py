# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for NUMA-local pinned host memory helpers (``numa_pinned.py``)."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.pyexecutor import numa_pinned

pytestmark = pytest.mark.cpu_only

_TEST_MPOL_BIND = 2
_TEST_MPOL_INTERLEAVE = 3


@pytest.fixture(autouse=True)
def _clean_numa_env_and_arenas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", raising=False)
    numa_pinned._VMM_ARENAS.clear()


def _mask_array_to_nodes(mask_arg: Any, maxnode_val: int) -> set[int]:
    """Simulate Linux get_nodes(), which decrements maxnode before masking bits."""
    assert 0 <= maxnode_val <= numa_pinned._MEMPOLICY_SET_MAXNODE
    bit_limit = max(0, maxnode_val - 1)
    bits = 0
    for idx, word in enumerate(mask_arg):
        bits |= int(word) << (idx * numa_pinned._ULONG_BITS)
    bits &= (1 << bit_limit) - 1
    return {bit for bit in range(bit_limit) if (bits >> bit) & 1}


def test_gpu_numa_node_resolves_from_pci_sysfs_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pci_dir = tmp_path / "0001:2a:03.0"
    pci_dir.mkdir()
    (pci_dir / "numa_node").write_text("1\n", encoding="utf-8")

    props = SimpleNamespace(pci_domain_id=0x1, pci_bus_id=0x2A, pci_device_id=0x03)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: props)
    monkeypatch.setattr(numa_pinned, "_SYSFS_PCI_DEVICES_ROOT", str(tmp_path))
    # Force driver attribute lookup to miss so the sysfs fallback path runs.
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=SimpleNamespace()))

    assert numa_pinned.gpu_numa_node() == 1
    assert numa_pinned.gpu_numa_node(torch.device("cuda", 2)) == 1
    assert numa_pinned.gpu_numa_node(torch.device("cpu")) is None


def test_gpu_numa_node_returns_none_when_cuda_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert numa_pinned.gpu_numa_node() is None


def test_numa_node_cpus_parses_sysfs_and_handles_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    node_dir = tmp_path / "node1"
    node_dir.mkdir()
    (node_dir / "cpulist").write_text("36-39,72-73\n", encoding="utf-8")
    monkeypatch.setattr(numa_pinned, "_SYSFS_NODE_ROOT", str(tmp_path))

    assert numa_pinned.numa_node_cpus(1) == {36, 37, 38, 39, 72, 73}
    assert numa_pinned.numa_node_cpus(9) is None
    assert numa_pinned.numa_node_cpus(-1) is None


@pytest.mark.parametrize("raise_inside", [False, True], ids=["normal", "exception"])
def test_numa_local_pin_context_binds_and_restores(
    monkeypatch: pytest.MonkeyPatch, raise_inside: bool
) -> None:
    affinity_calls: list[set[int]] = []
    mempolicy_events: list[tuple[str, object]] = []
    default_policy = (numa_pinned._MPOL_DEFAULT, (0,) * numa_pinned._MEMPOLICY_MASK_WORDS)

    monkeypatch.setattr(numa_pinned, "gpu_numa_node", lambda device=None: 1)
    monkeypatch.setattr(numa_pinned, "numa_node_cpus", lambda node: {4, 5, 6, 7})
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 4, 5})
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: affinity_calls.append(set(cpus)))
    monkeypatch.setattr(numa_pinned, "_get_mempolicy", lambda: default_policy)
    monkeypatch.setattr(
        numa_pinned,
        "_set_mempolicy_node",
        lambda node: (mempolicy_events.append(("set", node)) or True),
    )
    monkeypatch.setattr(
        numa_pinned,
        "_restore_mempolicy",
        lambda mode: (mempolicy_events.append(("restore", mode)) or True),
    )

    if raise_inside:
        with pytest.raises(RuntimeError, match="boom"):
            with numa_pinned.numa_local_pin_context(device=0):
                raise RuntimeError("boom")
    else:
        with numa_pinned.numa_local_pin_context(device=0) as node:
            assert node == 1
            assert affinity_calls == [{4, 5}]
            assert mempolicy_events == [("set", 1)]

    assert affinity_calls == [{4, 5}, {0, 1, 4, 5}]
    assert mempolicy_events == [("set", 1), ("restore", numa_pinned._MPOL_DEFAULT)]


def test_numa_local_pin_context_respects_worker_affinity_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    affinity_calls: list[set[int]] = []
    set_calls: list[int] = []

    monkeypatch.setenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", "0")
    monkeypatch.setattr(numa_pinned, "gpu_numa_node", lambda device=None: 1)
    monkeypatch.setattr(numa_pinned, "numa_node_cpus", lambda node: {4, 5})
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 4, 5})
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: affinity_calls.append(set(cpus)))
    monkeypatch.setattr(
        numa_pinned, "_set_mempolicy_node", lambda node: (set_calls.append(node) or True)
    )

    with numa_pinned.numa_local_pin_context(device=0) as node:
        assert node is None

    assert affinity_calls == []
    assert set_calls == []


@pytest.mark.parametrize(
    ("caller_mode", "caller_nodes"),
    [(_TEST_MPOL_BIND, {0}), (_TEST_MPOL_INTERLEAVE, {0, 63, 64})],
    ids=["mpol_bind", "mpol_interleave"],
)
def test_numa_local_pin_context_leaves_explicit_caller_mempolicy_alone(
    monkeypatch: pytest.MonkeyPatch, caller_mode: int, caller_nodes: set[int]
) -> None:
    """Explicit numactl policies (BIND/INTERLEAVE) are not overridden by set_mempolicy."""
    get_sysnos: list[int] = []
    set_calls: list[tuple[int, int]] = []
    nr_node_ids = 65

    class FakeLibc:
        def syscall(self, sysno: Any, *args: Any) -> int:
            sno = int(sysno.value)
            if sno == 239:
                get_sysnos.append(sno)
                mode_ptr, mask_arr, maxnode, addr, flags = args
                maxnode_val = int(maxnode.value)
                assert maxnode_val == numa_pinned._MEMPOLICY_GET_MAXNODE
                assert addr.value in (0, None)
                assert int(flags.value) == 0
                mode_ptr._obj.value = caller_mode
                nwords = (nr_node_ids + numa_pinned._ULONG_BITS - 1) // numa_pinned._ULONG_BITS
                for node_id in caller_nodes:
                    w_idx, b_idx = divmod(node_id, numa_pinned._ULONG_BITS)
                    if w_idx < nwords:
                        mask_arr[w_idx] |= 1 << b_idx
                return 0
            if sno == 238:
                set_calls.append((sno, int(args[0].value)))
                return 0
            raise AssertionError(f"Unexpected syscall {sno}")

    monkeypatch.setattr(numa_pinned.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(numa_pinned, "_get_libc", lambda: FakeLibc())
    monkeypatch.setattr(numa_pinned, "gpu_numa_node", lambda device=None: 1)
    monkeypatch.setattr(numa_pinned, "numa_node_cpus", lambda node: None)

    with numa_pinned.numa_local_pin_context(device=0) as node:
        assert node == 1

    assert get_sysnos == [239]
    assert set_calls == []


@pytest.mark.parametrize(("arch", "expected_get_sysno"), [("x86_64", 239), ("aarch64", 236)])
def test_numa_local_pin_context_skips_mempolicy_when_nr_node_ids_exceeds_buffer(
    monkeypatch: pytest.MonkeyPatch, arch: str, expected_get_sysno: int
) -> None:
    """When nr_node_ids exceeds _MEMPOLICY_GET_MAXNODE, get_mempolicy fails and policy stays untouched."""
    seen_get: list[int] = []
    set_calls: list[int] = []
    nr_node_ids = numa_pinned._MEMPOLICY_MAX_NODES + 1

    class FakeLibc:
        def syscall(self, sysno: Any, *args: Any) -> int:
            sno = int(sysno.value)
            if sno == expected_get_sysno:
                seen_get.append(sno)
                mode_ptr, _, maxnode, _, _ = args
                if int(maxnode.value) < nr_node_ids:
                    return -1
                mode_ptr._obj.value = numa_pinned._MPOL_DEFAULT
                return 0
            set_calls.append(sno)
            return 0

    monkeypatch.setattr(numa_pinned.platform, "machine", lambda: arch)
    monkeypatch.setattr(numa_pinned, "_get_libc", lambda: FakeLibc())
    monkeypatch.setattr(numa_pinned, "gpu_numa_node", lambda device=None: 1)
    monkeypatch.setattr(numa_pinned, "numa_node_cpus", lambda node: None)

    with numa_pinned.numa_local_pin_context(device=0) as node:
        assert node == 1

    assert seen_get == [expected_get_sysno]
    assert set_calls == []


def test_numa_local_pin_context_skips_restore_when_set_mempolicy_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    restores: list[int] = []
    default_policy = (numa_pinned._MPOL_DEFAULT, (0,) * numa_pinned._MEMPOLICY_MASK_WORDS)

    monkeypatch.setattr(numa_pinned, "gpu_numa_node", lambda device=None: 1)
    monkeypatch.setattr(numa_pinned, "numa_node_cpus", lambda node: None)
    monkeypatch.setattr(numa_pinned, "_get_mempolicy", lambda: default_policy)
    monkeypatch.setattr(numa_pinned, "_set_mempolicy_node", lambda node: False)
    monkeypatch.setattr(
        numa_pinned, "_restore_mempolicy", lambda mode: (restores.append(mode) or True)
    )

    with numa_pinned.numa_local_pin_context(device=0) as node:
        assert node == 1

    assert restores == []


def test_restore_mempolicy_default_and_local_pass_null_nodemask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int, object, int]] = []

    class FakeLibc:
        def syscall(self, sysno: Any, mode: Any, mask_arg: Any, maxnode: Any) -> int:
            calls.append((int(sysno.value), int(mode.value), mask_arg.value, int(maxnode.value)))
            return 0

    monkeypatch.setattr(numa_pinned.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(numa_pinned, "_get_libc", lambda: FakeLibc())

    assert numa_pinned._restore_mempolicy(numa_pinned._MPOL_DEFAULT) is True
    assert numa_pinned._restore_mempolicy(numa_pinned._MPOL_LOCAL) is True
    assert calls == [
        (238, numa_pinned._MPOL_DEFAULT, None, 0),
        (238, numa_pinned._MPOL_LOCAL, None, 0),
    ]


@pytest.mark.parametrize(
    ("arch", "expected_sysno", "target_node", "rc", "expected_result"),
    [
        ("x86_64", 238, 63, 0, True),
        ("x86_64", 238, 64, -1, False),
        ("aarch64", 237, 64, 0, True),
        ("aarch64", 237, 63, -1, False),
    ],
)
def test_set_mempolicy_node_uses_mpol_preferred(
    monkeypatch: pytest.MonkeyPatch,
    arch: str,
    expected_sysno: int,
    target_node: int,
    rc: int,
    expected_result: bool,
) -> None:
    calls: list[tuple[int, int, set[int], int]] = []

    class FakeLibc:
        def syscall(self, sysno: Any, mode: Any, mask_arg: Any, maxnode: Any) -> int:
            maxnode_val = int(maxnode.value)
            effective_nodes = _mask_array_to_nodes(mask_arg, maxnode_val)
            calls.append((int(sysno.value), int(mode.value), effective_nodes, maxnode_val))
            return rc

    monkeypatch.setattr(numa_pinned.platform, "machine", lambda: arch)
    monkeypatch.setattr(numa_pinned, "_get_libc", lambda: FakeLibc())

    assert numa_pinned._set_mempolicy_node(target_node) is expected_result
    assert calls == [
        (
            expected_sysno,
            numa_pinned._MPOL_PREFERRED,
            {target_node},
            numa_pinned._MEMPOLICY_SET_MAXNODE,
        )
    ]


def test_numa_local_pin_context_noop_when_node_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called: list[int] = []
    monkeypatch.setattr(numa_pinned, "gpu_numa_node", lambda device=None: None)
    monkeypatch.setattr(
        numa_pinned, "_set_mempolicy_node", lambda node: (called.append(node) or True)
    )

    with numa_pinned.numa_local_pin_context() as node:
        assert node is None
    assert called == []


@pytest.mark.parametrize("alloc_fn", [numa_pinned.numa_pinned_zeros, numa_pinned.numa_pinned_empty])
def test_numa_pinned_allocators_unpinned_path_skips_context(
    monkeypatch: pytest.MonkeyPatch, alloc_fn: Any
) -> None:
    entered: list[object] = []
    monkeypatch.setattr(numa_pinned, "prefer_pinned", lambda: False)
    monkeypatch.setattr(
        numa_pinned,
        "gpu_numa_node",
        lambda device=None: (entered.append(device) or 0),
    )

    t = alloc_fn(3, 4, dtype=torch.int32, pin_memory=False)
    assert tuple(t.shape) == (3, 4)
    assert t.dtype == torch.int32
    assert t.device.type == "cpu"
    assert not t.is_pinned()
    assert entered == []


@pytest.mark.parametrize(
    ("alloc_fn", "expects_zero"),
    [
        (numa_pinned.numa_pinned_zeros, True),
        (numa_pinned.numa_pinned_empty, False),
    ],
    ids=["zeros", "empty"],
)
def test_numa_pinned_allocators_fallback_runs_zero_outside_scope_and_honors_explicit_pin(
    monkeypatch: pytest.MonkeyPatch, alloc_fn: Any, expects_zero: bool
) -> None:
    """Fallback runs only torch.empty inside scope; zero_ happens after exit; explicit pin_memory=True is honored."""
    events: list[tuple[object, ...]] = []

    class _RecordingTensor(torch.Tensor):
        def zero_(self) -> _RecordingTensor:
            events.append(("zero_",))
            return super().zero_()

    @numa_pinned.contextlib.contextmanager
    def fake_ctx(device: object = None):
        events.append(("enter", device))
        try:
            yield 1
        finally:
            events.append(("exit", device))

    def fake_empty(
        shape: tuple[int, ...], *, dtype: torch.dtype, device: str, pin_memory: bool
    ) -> torch.Tensor:
        events.append(("alloc", "empty", device, pin_memory))
        return torch.full(shape, 7, dtype=dtype, device="cpu").as_subclass(_RecordingTensor)

    monkeypatch.setattr(numa_pinned, "prefer_pinned", lambda: False)
    monkeypatch.setattr(numa_pinned, "_try_alloc_vmm_numa", lambda *a, **k: None)
    monkeypatch.setattr(numa_pinned, "numa_local_pin_context", fake_ctx)
    monkeypatch.setattr(numa_pinned.torch, "empty", fake_empty)

    t = alloc_fn(2, 5, dtype=torch.int32, device=0, pin_memory=True)
    assert tuple(t.shape) == (2, 5)
    assert t.dtype == torch.int32
    assert t.device.type == "cpu"
    if expects_zero:
        assert torch.equal(t, torch.zeros((2, 5), dtype=torch.int32))
        assert events == [
            ("enter", 0),
            ("alloc", "empty", "cpu", True),
            ("exit", 0),
            ("zero_",),
        ]
    else:
        assert torch.equal(t, torch.full((2, 5), 7, dtype=torch.int32))
        assert events == [
            ("enter", 0),
            ("alloc", "empty", "cpu", True),
            ("exit", 0),
        ]


def test_vmm_arena_suballocates_small_buffers_and_falls_back_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Small buffers share one HOST_NUMA VMM chunk; OOM / explicit policy / >2 MiB fall back cleanly."""
    backing_bufs: list[Any] = []
    driver_events: list[tuple[object, ...]] = []
    fail_oom = [False]

    class _CUresult:
        CUDA_SUCCESS = 0
        CUDA_ERROR_OUT_OF_MEMORY = 2

    class _Attr:
        CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 1
        CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID = 2

    class _LocType:
        CU_MEM_LOCATION_TYPE_DEVICE = 1
        CU_MEM_LOCATION_TYPE_HOST = 2
        CU_MEM_LOCATION_TYPE_HOST_NUMA = 3

    class _AllocType:
        CU_MEM_ALLOCATION_TYPE_PINNED = 1

    class _GranFlags:
        CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1

    class _AccessFlags:
        CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3

    class _Prop:
        def __init__(self) -> None:
            self.type = 0
            self.location = SimpleNamespace(type=0, id=0)

    class _AccessDesc:
        def __init__(self) -> None:
            self.location = SimpleNamespace(type=0, id=0)
            self.flags = 0

    class _FakeDriver:
        CUresult = _CUresult
        CUdevice_attribute = _Attr
        CUmemLocationType = _LocType
        CUmemAllocationType = _AllocType
        CUmemAllocationGranularity_flags = _GranFlags
        CUmemAccess_flags = _AccessFlags
        CUmemAllocationProp = _Prop
        CUmemAccessDesc = _AccessDesc

        @staticmethod
        def cuDeviceGet(dev: int) -> tuple[int, int]:
            return (0, dev)

        @staticmethod
        def cuDeviceGetAttribute(attr: int, dev: int) -> tuple[int, int]:
            return (0, 1)

        @staticmethod
        def cuMemGetAllocationGranularity(props: Any, flags: int) -> tuple[int, int]:
            assert props.location.type == _LocType.CU_MEM_LOCATION_TYPE_HOST_NUMA
            assert props.location.id == 1
            return (0, 2 << 20)

        @staticmethod
        def cuMemAddressReserve(size: int, align: int, addr: int, flags: int) -> tuple[int, int]:
            buf = (ctypes.c_uint8 * size)()
            backing_bufs.append(buf)
            ptr = ctypes.addressof(buf)
            driver_events.append(("reserve", size, ptr))
            return (0, ptr)

        @staticmethod
        def cuMemAddressFree(ptr: int, size: int) -> tuple[int]:
            driver_events.append(("free", size, ptr))
            return (0,)

        @staticmethod
        def cuMemCreate(size: int, props: Any, flags: int) -> tuple[int, int]:
            if fail_oom[0]:
                return (_CUresult.CUDA_ERROR_OUT_OF_MEMORY, 0)
            driver_events.append(("create", size, props.location.id))
            return (0, 99)

        @staticmethod
        def cuMemRelease(handle: int) -> tuple[int]:
            driver_events.append(("release", handle))
            return (0,)

        @staticmethod
        def cuMemMap(ptr: int, size: int, offset: int, handle: int, flags: int) -> tuple[int]:
            driver_events.append(("map", size, handle))
            return (0,)

        @staticmethod
        def cuMemUnmap(ptr: int, size: int) -> tuple[int]:
            driver_events.append(("unmap", size))
            return (0,)

        @staticmethod
        def cuMemSetAccess(ptr: int, size: int, access: list[Any], count: int) -> tuple[int]:
            assert count == 2
            driver_events.append(("set_access", size))
            return (0,)

    @numa_pinned.contextlib.contextmanager
    def _noop_cuda_device(dev: int):
        yield

    default_policy = (numa_pinned._MPOL_DEFAULT, (0,) * numa_pinned._MEMPOLICY_MASK_WORDS)
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=_FakeDriver))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", _noop_cuda_device)
    monkeypatch.setattr(numa_pinned, "_get_mempolicy", lambda: default_policy)

    # Two small buffers share a single 2 MiB VMM chunk and stay 256-byte aligned.
    ghost = numa_pinned.numa_pinned_zeros(16384, dtype=torch.uint8, device=0, pin_memory=True)
    ring0 = numa_pinned.numa_pinned_empty(65536, dtype=torch.uint8, device=0, pin_memory=True)
    assert ghost.shape == (16384,)
    assert int(ghost.sum().item()) == 0
    assert ring0.shape == (65536,)
    assert ring0.data_ptr() - ghost.data_ptr() == 16384
    assert len(backing_bufs) == 1
    assert [ev[0] for ev in driver_events] == ["reserve", "create", "map", "set_access"]

    # Explicit caller mempolicy skips VMM arena.
    bind_policy = (_TEST_MPOL_BIND, (1,) + (0,) * (numa_pinned._MEMPOLICY_MASK_WORDS - 1))
    monkeypatch.setattr(numa_pinned, "_get_mempolicy", lambda: bind_policy)
    assert numa_pinned._try_alloc_vmm_numa((1024,), torch.uint8, 0) is None

    # Allocations above _VMM_ARENA_MAX_ALLOC_BYTES skip VMM arena.
    monkeypatch.setattr(numa_pinned, "_get_mempolicy", lambda: default_policy)
    assert numa_pinned._try_alloc_vmm_numa((1 << 20,), torch.int32, 0) is None

    # OOM during cuMemCreate cleanly unwinds reserved VA and returns None for fallback.
    numa_pinned._VMM_ARENAS.clear()
    driver_events.clear()
    fail_oom[0] = True
    assert numa_pinned._try_alloc_vmm_numa((4096,), torch.uint8, 0) is None
    assert [ev[0] for ev in driver_events] == ["reserve", "free"]
