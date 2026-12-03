# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for NUMA-local pinned host memory helpers (``numa_pinned.py``)."""

from __future__ import annotations

import builtins
import io
import os
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor import numa_pinned

pytestmark = pytest.mark.cpu_only


def test_parse_cpu_list_handles_ranges_singles_and_whitespace():
    assert numa_pinned._parse_cpu_list("0-3, 8, 12-13, ") == {0, 1, 2, 3, 8, 12, 13}
    assert numa_pinned._parse_cpu_list("") == set()
    assert numa_pinned._parse_cpu_list("7") == {7}


def test_gpu_numa_node_resolves_from_pci_sysfs(monkeypatch):
    props = SimpleNamespace(pci_domain_id=0x1, pci_bus_id=0x2A, pci_device_id=0x03)
    opened: list[str] = []

    def fake_open(path, *args, **kwargs):
        opened.append(str(path))
        if str(path) == "/sys/bus/pci/devices/0001:2a:03.0/numa_node":
            return io.StringIO("1\n")
        raise FileNotFoundError(path)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: props)
    monkeypatch.setattr(builtins, "open", fake_open)

    assert numa_pinned.gpu_numa_node() == 1
    assert numa_pinned.gpu_numa_node(torch.device("cuda", 2)) == 1
    assert numa_pinned.gpu_numa_node(torch.device("cpu")) is None
    assert "/sys/bus/pci/devices/0001:2a:03.0/numa_node" in opened


def test_gpu_numa_node_returns_none_when_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert numa_pinned.gpu_numa_node() is None


def test_numa_node_cpus_parses_sysfs_and_handles_missing(monkeypatch):
    def fake_open(path, *args, **kwargs):
        if str(path) == "/sys/devices/system/node/node1/cpulist":
            return io.StringIO("36-39,72-73\n")
        raise FileNotFoundError(path)

    monkeypatch.setattr(builtins, "open", fake_open)

    assert numa_pinned.numa_node_cpus(1) == {36, 37, 38, 39, 72, 73}
    assert numa_pinned.numa_node_cpus(9) is None
    assert numa_pinned.numa_node_cpus(-1) is None


def test_numa_local_pin_context_binds_and_restores_affinity_and_mempolicy(monkeypatch):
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
        lambda policy: (mempolicy_events.append(("restore", policy)) or True),
    )

    with numa_pinned.numa_local_pin_context(device=0) as node:
        assert node == 1
        assert affinity_calls == [{4, 5}]
        assert mempolicy_events == [("set", 1)]

    assert affinity_calls == [{4, 5}, {0, 1, 4, 5}]
    assert mempolicy_events == [("set", 1), ("restore", default_policy)]


def test_numa_local_pin_context_restores_on_exception(monkeypatch):
    affinity_calls: list[set[int]] = []
    mempolicy_events: list[tuple[str, object]] = []
    interleave_policy = (
        numa_pinned._MPOL_INTERLEAVE,
        (0x3,) + (0,) * (numa_pinned._MEMPOLICY_MASK_WORDS - 1),
    )

    monkeypatch.setattr(numa_pinned, "gpu_numa_node", lambda device=None: 0)
    monkeypatch.setattr(numa_pinned, "numa_node_cpus", lambda node: {0, 1})
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3})
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: affinity_calls.append(set(cpus)))
    monkeypatch.setattr(numa_pinned, "_get_mempolicy", lambda: interleave_policy)
    monkeypatch.setattr(
        numa_pinned,
        "_set_mempolicy_node",
        lambda node: (mempolicy_events.append(("set", node)) or True),
    )
    monkeypatch.setattr(
        numa_pinned,
        "_restore_mempolicy",
        lambda policy: (mempolicy_events.append(("restore", policy)) or True),
    )

    with pytest.raises(RuntimeError, match="boom"):
        with numa_pinned.numa_local_pin_context(device=0):
            raise RuntimeError("boom")

    assert affinity_calls == [{0, 1}, {0, 1, 2, 3}]
    assert mempolicy_events == [("set", 0), ("restore", interleave_policy)]


def _mask_array_to_nodes(mask_arg, maxnode_val: int) -> set[int]:
    """Simulate Linux get_nodes(), which decrements maxnode before masking bits."""
    bit_limit = max(0, maxnode_val - 1)
    bits = 0
    for idx, word in enumerate(mask_arg):
        bits |= int(word) << (idx * numa_pinned._ULONG_BITS)
    bits &= (1 << bit_limit) - 1
    return {bit for bit in range(bit_limit) if (bits >> bit) & 1}


@pytest.mark.parametrize("raise_inside", [False, True])
def test_numa_local_pin_context_preserves_caller_non_default_mempolicy_syscalls(
    monkeypatch, raise_inside: bool
):
    """Caller's non-default policy (including nodes 63 and 64 at nr_node_ids=65) is preserved."""
    set_calls: list[tuple[int, int, set[int] | None, int]] = []
    nr_node_ids = 65
    current_mode = numa_pinned._MPOL_INTERLEAVE
    current_nodes = {0, 63, 64}

    class FakeLibc:
        def syscall(self, sysno, *args):
            sno = int(sysno.value)
            if sno == numa_pinned._SYS_GET_MEMPOLICY_BY_ARCH["x86_64"]:
                mode_ptr, mask_arr, maxnode, addr, flags = args
                maxnode_val = int(maxnode.value)
                assert addr.value in (0, None)
                assert int(flags.value) == 0
                # Simulate Linux copy_nodes_to_user(mask, maxnode, nodes).
                copy_words = ((maxnode_val - 1) + numa_pinned._ULONG_BITS - 1) // (
                    numa_pinned._ULONG_BITS
                )
                nwords = (nr_node_ids + numa_pinned._ULONG_BITS - 1) // numa_pinned._ULONG_BITS
                if copy_words <= nwords and maxnode_val < nr_node_ids:
                    return -1
                written_words = min(copy_words, nwords)
                mode_ptr._obj.value = current_mode
                for i in range(copy_words):
                    mask_arr[i] = 0
                for node_id in current_nodes:
                    w_idx, b_idx = divmod(node_id, numa_pinned._ULONG_BITS)
                    if w_idx < written_words:
                        mask_arr[w_idx] |= 1 << b_idx
                return 0
            if sno == numa_pinned._SYS_SET_MEMPOLICY_BY_ARCH["x86_64"]:
                mode, mask_arg, maxnode = args
                maxnode_val = int(maxnode.value)
                effective_nodes = (
                    _mask_array_to_nodes(mask_arg, maxnode_val)
                    if isinstance(mask_arg, numa_pinned._MempolicyMaskArray)
                    else None
                )
                set_calls.append((sno, int(mode.value), effective_nodes, maxnode_val))
                return 0
            raise AssertionError(f"Unexpected syscall {sno}")

    monkeypatch.setattr(numa_pinned.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(numa_pinned, "_get_libc", lambda: FakeLibc())
    monkeypatch.setattr(numa_pinned, "gpu_numa_node", lambda device=None: 63)
    monkeypatch.setattr(numa_pinned, "numa_node_cpus", lambda node: None)

    if raise_inside:
        with pytest.raises(RuntimeError, match="boom"):
            with numa_pinned.numa_local_pin_context(device=0):
                raise RuntimeError("boom")
    else:
        with numa_pinned.numa_local_pin_context(device=0) as node:
            assert node == 63

    set_sysno = numa_pinned._SYS_SET_MEMPOLICY_BY_ARCH["x86_64"]
    assert set_calls == [
        (set_sysno, numa_pinned._MPOL_BIND, {63}, numa_pinned._MEMPOLICY_SET_MAXNODE),
        (
            set_sysno,
            numa_pinned._MPOL_INTERLEAVE,
            {0, 63, 64},
            numa_pinned._MEMPOLICY_SET_MAXNODE,
        ),
    ]


def test_numa_local_pin_context_skips_mempolicy_when_nr_node_ids_exceeds_buffer(monkeypatch):
    """When nr_node_ids exceeds _MEMPOLICY_GET_MAXNODE, get_mempolicy fails and policy stays untouched."""
    set_calls: list[tuple[int, int]] = []
    nr_node_ids = numa_pinned._MEMPOLICY_MAX_NODES + 1

    class FakeLibc:
        def syscall(self, sysno, *args):
            sno = int(sysno.value)
            if sno == numa_pinned._SYS_GET_MEMPOLICY_BY_ARCH["x86_64"]:
                _, _, maxnode, _, _ = args
                if int(maxnode.value) < nr_node_ids:
                    return -1
                return 0
            if sno == numa_pinned._SYS_SET_MEMPOLICY_BY_ARCH["x86_64"]:
                set_calls.append((sno, int(args[0].value)))
                return 0
            raise AssertionError(f"Unexpected syscall {sno}")

    monkeypatch.setattr(numa_pinned.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(numa_pinned, "_get_libc", lambda: FakeLibc())
    monkeypatch.setattr(numa_pinned, "gpu_numa_node", lambda device=None: 1)
    monkeypatch.setattr(numa_pinned, "numa_node_cpus", lambda node: None)

    with numa_pinned.numa_local_pin_context(device=0) as node:
        assert node == 1

    assert set_calls == []


def test_restore_mempolicy_default_and_local_pass_null_nodemask(monkeypatch):
    calls: list[tuple[int, int, object, int]] = []
    empty_words = (0,) * numa_pinned._MEMPOLICY_MASK_WORDS

    class FakeLibc:
        def syscall(self, sysno, mode, mask_arg, maxnode):
            calls.append((int(sysno.value), int(mode.value), mask_arg.value, int(maxnode.value)))
            return 0

    monkeypatch.setattr(numa_pinned.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(numa_pinned, "_get_libc", lambda: FakeLibc())

    assert numa_pinned._restore_mempolicy((numa_pinned._MPOL_DEFAULT, empty_words)) is True
    assert numa_pinned._restore_mempolicy((numa_pinned._MPOL_LOCAL, empty_words)) is True
    assert numa_pinned._restore_mempolicy((numa_pinned._MPOL_PREFERRED, empty_words)) is True
    set_sysno = numa_pinned._SYS_SET_MEMPOLICY_BY_ARCH["x86_64"]
    assert calls == [
        (set_sysno, numa_pinned._MPOL_DEFAULT, None, 0),
        (set_sysno, numa_pinned._MPOL_LOCAL, None, 0),
        (set_sysno, numa_pinned._MPOL_PREFERRED, None, 0),
    ]


def test_numa_local_pin_context_noop_when_node_unknown(monkeypatch):
    called = []
    monkeypatch.setattr(numa_pinned, "gpu_numa_node", lambda device=None: None)
    monkeypatch.setattr(
        numa_pinned, "_set_mempolicy_node", lambda node: (called.append(node) or True)
    )

    with numa_pinned.numa_local_pin_context() as node:
        assert node is None
    assert called == []


@pytest.mark.parametrize("alloc_fn", [numa_pinned.numa_pinned_zeros, numa_pinned.numa_pinned_empty])
def test_numa_pinned_allocators_unpinned_path_skips_context(monkeypatch, alloc_fn):
    entered = []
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
    ("alloc_fn", "factory_name"),
    [
        (numa_pinned.numa_pinned_zeros, "zeros"),
        (numa_pinned.numa_pinned_empty, "empty"),
    ],
)
def test_numa_pinned_allocators_pinned_path_enters_context_and_zero_touches(
    monkeypatch, alloc_fn, factory_name
):
    events: list[tuple[object, ...]] = []

    class _RecordingTensor(torch.Tensor):
        def zero_(self):
            events.append(("zero_",))
            return super().zero_()

    @numa_pinned.contextlib.contextmanager
    def fake_ctx(device=None):
        events.append(("enter", device))
        try:
            yield 1
        finally:
            events.append(("exit", device))

    def fake_factory(*shape, dtype, device, pin_memory):
        events.append(("alloc", factory_name, device, pin_memory))
        return torch.full(shape, 7, dtype=dtype, device="cpu").as_subclass(_RecordingTensor)

    expected = torch.zeros((2, 5), dtype=torch.int32)
    monkeypatch.setattr(numa_pinned, "prefer_pinned", lambda: True)
    monkeypatch.setattr(numa_pinned, "numa_local_pin_context", fake_ctx)
    monkeypatch.setattr(numa_pinned.torch, factory_name, fake_factory)

    t = alloc_fn(2, 5, dtype=torch.int32, device=0, pin_memory=True)
    assert tuple(t.shape) == (2, 5)
    assert t.dtype == torch.int32
    assert t.device.type == "cpu"
    assert torch.equal(t, expected)
    assert events == [
        ("enter", 0),
        ("alloc", factory_name, "cpu", True),
        ("zero_",),
        ("exit", 0),
    ]


@pytest.mark.parametrize(("arch", "expected_sysno"), [("x86_64", 238), ("aarch64", 237)])
@pytest.mark.parametrize("target_node", [63, 64])
@pytest.mark.parametrize(
    ("preferred_rc", "expected_result"),
    [(0, True), (-1, False)],
    ids=["preferred_fallback_succeeds", "both_fail"],
)
def test_set_mempolicy_node_falls_back_from_bind_to_preferred(
    monkeypatch,
    arch: str,
    expected_sysno: int,
    target_node: int,
    preferred_rc: int,
    expected_result: bool,
):
    calls: list[tuple[int, int, set[int], int]] = []

    class FakeLibc:
        def syscall(self, sysno, mode, mask_arg, maxnode):
            maxnode_val = int(maxnode.value)
            effective_nodes = _mask_array_to_nodes(mask_arg, maxnode_val)
            calls.append((int(sysno.value), int(mode.value), effective_nodes, maxnode_val))
            if int(mode.value) == numa_pinned._MPOL_BIND:
                return -1
            if int(mode.value) == numa_pinned._MPOL_PREFERRED:
                return preferred_rc
            raise AssertionError(f"Unexpected mode {mode.value}")

    monkeypatch.setattr(numa_pinned.platform, "machine", lambda: arch)
    monkeypatch.setattr(numa_pinned, "_get_libc", lambda: FakeLibc())

    assert numa_pinned._set_mempolicy_node(target_node) is expected_result
    assert calls == [
        (expected_sysno, numa_pinned._MPOL_BIND, {target_node}, numa_pinned._MEMPOLICY_SET_MAXNODE),
        (
            expected_sysno,
            numa_pinned._MPOL_PREFERRED,
            {target_node},
            numa_pinned._MEMPOLICY_SET_MAXNODE,
        ),
    ]


def test_pointer_numa_node_rejects_nonpositive_pointer():
    assert numa_pinned.pointer_numa_node(0) is None
    assert numa_pinned.pointer_numa_node(-1) is None
