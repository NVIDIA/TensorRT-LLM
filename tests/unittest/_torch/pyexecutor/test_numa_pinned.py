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
    mempolicy_calls: list[int | None] = []

    monkeypatch.setattr(numa_pinned, "gpu_numa_node", lambda device=None: 1)
    monkeypatch.setattr(numa_pinned, "numa_node_cpus", lambda node: {4, 5, 6, 7})
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 4, 5})
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: affinity_calls.append(set(cpus)))
    monkeypatch.setattr(
        numa_pinned,
        "_set_mempolicy_node",
        lambda node: (mempolicy_calls.append(node) or True),
    )

    with numa_pinned.numa_local_pin_context(device=0) as node:
        assert node == 1
        assert affinity_calls == [{4, 5}]
        assert mempolicy_calls == [1]

    assert affinity_calls == [{4, 5}, {0, 1, 4, 5}]
    assert mempolicy_calls == [1, None]


def test_numa_local_pin_context_restores_on_exception(monkeypatch):
    affinity_calls: list[set[int]] = []
    mempolicy_calls: list[int | None] = []

    monkeypatch.setattr(numa_pinned, "gpu_numa_node", lambda device=None: 0)
    monkeypatch.setattr(numa_pinned, "numa_node_cpus", lambda node: {0, 1})
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3})
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: affinity_calls.append(set(cpus)))
    monkeypatch.setattr(
        numa_pinned,
        "_set_mempolicy_node",
        lambda node: (mempolicy_calls.append(node) or True),
    )

    with pytest.raises(RuntimeError, match="boom"):
        with numa_pinned.numa_local_pin_context(device=0):
            raise RuntimeError("boom")

    assert affinity_calls == [{0, 1}, {0, 1, 2, 3}]
    assert mempolicy_calls == [0, None]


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


@pytest.mark.parametrize("alloc_fn", [numa_pinned.numa_pinned_zeros, numa_pinned.numa_pinned_empty])
def test_numa_pinned_allocators_pinned_path_enters_context_and_zero_touches(monkeypatch, alloc_fn):
    events: list[tuple[str, object]] = []

    @numa_pinned.contextlib.contextmanager
    def fake_ctx(device=None):
        events.append(("enter", device))
        try:
            yield 1
        finally:
            events.append(("exit", device))

    monkeypatch.setattr(numa_pinned, "prefer_pinned", lambda: False)
    monkeypatch.setattr(numa_pinned, "numa_local_pin_context", fake_ctx)

    t = alloc_fn(2, 5, dtype=torch.int32, device=0, pin_memory=True)
    assert tuple(t.shape) == (2, 5)
    assert t.dtype == torch.int32
    assert t.device.type == "cpu"
    assert torch.equal(t, torch.zeros((2, 5), dtype=torch.int32))
    assert events == [("enter", 0), ("exit", 0)]


def test_pointer_numa_node_rejects_nonpositive_pointer():
    assert numa_pinned.pointer_numa_node(0) is None
    assert numa_pinned.pointer_numa_node(-1) is None
