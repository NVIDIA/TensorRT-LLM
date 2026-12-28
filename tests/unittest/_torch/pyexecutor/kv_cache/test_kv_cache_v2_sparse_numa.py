# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU-only unit tests for KVCM2 sparse host pool NUMA placement and auto-probe."""

from __future__ import annotations

import ctypes
import errno
import io
import sys
import types
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import Mock, patch

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvcm2_mod
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import HostMemBackingConfig

pytestmark = pytest.mark.cpu_only


def _patch_cuda_driver(
    monkeypatch: pytest.MonkeyPatch,
    *,
    result: int = 0,
    node: int = 0,
    current_device: int = 0,
) -> None:
    """Install a lightweight ``cuda.bindings.driver`` stub without requiring a GPU."""
    fake_driver = types.ModuleType("cuda.bindings.driver")
    fake_driver.CUdevice_attribute = types.SimpleNamespace(CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID=123)
    fake_driver.CUresult = types.SimpleNamespace(CUDA_SUCCESS=0)
    fake_driver.cuDeviceGetAttribute = lambda attr, dev: (result, node)

    fake_bindings = types.ModuleType("cuda.bindings")
    fake_bindings.driver = fake_driver

    fake_cuda = types.ModuleType("cuda")
    fake_cuda.bindings = fake_bindings

    monkeypatch.setitem(sys.modules, "cuda", fake_cuda)
    monkeypatch.setitem(sys.modules, "cuda.bindings", fake_bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", fake_driver)
    monkeypatch.setattr(kvcm2_mod.torch.cuda, "current_device", lambda: current_device)


def _make_stub_manager(
    *,
    sparse_offload: object | None,
    host_history_budget: int,
    any_rank_offloads_sparse_history: bool,
    is_estimating_kv_cache: bool = False,
) -> kvcm2_mod.KVCacheManagerV2:
    """Create an uninitialized ``KVCacheManagerV2`` with NUMA-resolution attributes set."""
    manager = object.__new__(kvcm2_mod.KVCacheManagerV2)
    manager._sparse_kv_offload = sparse_offload
    manager._host_history_budget = host_history_budget
    manager._any_rank_offloads_sparse_history = any_rank_offloads_sparse_history
    manager.is_estimating_kv_cache = is_estimating_kv_cache
    return manager


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("0\n", False),
        ("0-1\n", True),
        ("0,2\n", True),
        ("0-3\n", True),
    ],
)
def test_host_has_multiple_numa_nodes_parses_sysfs(
    monkeypatch: pytest.MonkeyPatch, content: str, expected: bool
) -> None:
    monkeypatch.setattr("builtins.open", lambda *_args, **_kwargs: io.StringIO(content))
    assert kvcm2_mod._host_has_multiple_numa_nodes() is expected


def test_host_has_multiple_numa_nodes_handles_missing_sysfs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_oserror(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("missing sysfs")

    monkeypatch.setattr("builtins.open", _raise_oserror)
    assert kvcm2_mod._host_has_multiple_numa_nodes() is False


def test_probe_mbind_mpol_bind_rejects_invalid_and_single_numa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ok, reason = kvcm2_mod._probe_mbind_mpol_bind(-1)
    assert ok is False
    assert reason is not None and "invalid NUMA node" in reason

    monkeypatch.setattr(kvcm2_mod, "_host_has_multiple_numa_nodes", lambda: False)
    ok, reason = kvcm2_mod._probe_mbind_mpol_bind(0)
    assert ok is False
    assert reason == "single-NUMA host"


def test_probe_mbind_mpol_bind_handles_syscall_success_eperm_and_libnuma_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(kvcm2_mod, "_host_has_multiple_numa_nodes", lambda: True)

    class _FakeLibc:
        def __init__(self, rc: int, err: int) -> None:
            self.calls = 0

            def _syscall(*_args: Any) -> int:
                self.calls += 1
                ctypes.set_errno(err)
                return rc

            self.syscall = Mock(side_effect=_syscall)

    class _FakeLibnuma:
        def __init__(self, available: int = 0, max_node: int = 1) -> None:
            self._available = available
            self._max_node = max_node
            self.numa_available = Mock(return_value=available)
            self.numa_max_node = Mock(return_value=max_node)

    # Multi-NUMA with permitted mbind succeeds.
    ok_libc = _FakeLibc(rc=0, err=0)
    ok_libnuma = _FakeLibnuma(available=0, max_node=1)
    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda name, **_kw: ok_libc if name == "libc.so.6" else ok_libnuma,
    )
    ok, reason = kvcm2_mod._probe_mbind_mpol_bind(1)
    assert (ok, reason) == (True, None)
    assert ok_libc.calls == 1

    # Missing CAP_SYS_NICE surfaces EPERM cleanly without raising.
    eperm_libc = _FakeLibc(rc=-1, err=errno.EPERM)
    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda name, **_kw: eperm_libc if name == "libc.so.6" else ok_libnuma,
    )
    ok, reason = kvcm2_mod._probe_mbind_mpol_bind(0)
    assert ok is False
    assert reason is not None and f"errno {errno.EPERM}" in reason
    assert eperm_libc.calls == 1

    # Node exceeding libnuma max_node is rejected before invoking mbind.
    small_libnuma = _FakeLibnuma(available=0, max_node=1)
    never_libc = _FakeLibc(rc=0, err=0)
    monkeypatch.setattr(
        ctypes,
        "CDLL",
        lambda name, **_kw: never_libc if name == "libc.so.6" else small_libnuma,
    )
    ok, reason = kvcm2_mod._probe_mbind_mpol_bind(3)
    assert ok is False
    assert reason is not None and "exceeds libnuma max node 1" in reason
    assert never_libc.calls == 0


def test_host_tier_numa_node_runs_pre_read_barrier_and_sums_heterogeneous_quotas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cuda_driver(monkeypatch, result=0, node=1)
    monkeypatch.setattr(kvcm2_mod, "_local_host_identity", lambda: ("host-a", "boot-1"))

    events: list[str] = []

    def _fake_available(_node: int) -> int:
        events.append("meminfo")
        return 160 << 30

    monkeypatch.setattr(kvcm2_mod, "_numa_node_available_bytes", _fake_available)

    dist = Mock()

    def _fake_allgather(val: Any) -> list[Any]:
        if val == 0:
            events.append("barrier")
            return [0, 0]
        events.append("gather_placements")
        return [
            (("host-a", "boot-1"), 1, 112 << 30),
            (("host-a", "boot-1"), 1, 48 << 30),
        ]

    dist.allgather.side_effect = _fake_allgather
    dist.allreduce.side_effect = lambda val, op: val
    monkeypatch.setattr(kvcm2_mod.Distributed, "get", staticmethod(lambda _m: dist))

    mapping = Mapping(world_size=2, rank=1, tp_size=1, pp_size=2)

    # 112 GiB + 48 GiB == 160 GiB fits exactly; barrier runs before meminfo read.
    assert kvcm2_mod._host_tier_numa_node(48 << 30, mapping) == 1
    assert events == ["barrier", "meminfo", "gather_placements"]

    # Heterogeneous failure: available (159 GiB) >= 48 GiB * 2, but < 112 GiB + 48 GiB.
    monkeypatch.setattr(kvcm2_mod, "_numa_node_available_bytes", lambda _n: 159 << 30)
    with pytest.raises(RuntimeError, match=str(159 << 30)):
        kvcm2_mod._host_tier_numa_node(48 << 30, mapping)

    # Dense PP rank with quota == 0 still joins all collectives and returns None when peers pass.
    dist.allgather.reset_mock()
    dist.allreduce.reset_mock()
    dist.allgather.side_effect = lambda val: (
        [0, 0]
        if val == 0
        else [(("host-a", "boot-1"), 1, 112 << 30), (("host-a", "boot-1"), -1, 0)]
    )
    dist.allreduce.side_effect = lambda val, op: 0
    assert kvcm2_mod._host_tier_numa_node(0, mapping) is None
    assert dist.allgather.call_count == 2
    assert dist.allreduce.call_count == 1

    # Dense PP rank with quota == 0 raises if a peer failed validation.
    dist.allreduce.side_effect = lambda val, op: 1
    with pytest.raises(RuntimeError, match="another rank cannot bind"):
        kvcm2_mod._host_tier_numa_node(0, mapping)


def test_auto_sparse_host_numa_node_success_and_all_rank_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cuda_driver(monkeypatch, result=0, node=2)
    monkeypatch.setattr(kvcm2_mod, "_local_host_identity", lambda: ("host-a", "boot-1"))
    monkeypatch.setattr(kvcm2_mod, "_probe_mbind_mpol_bind", lambda _n: (True, None))

    events: list[str] = []

    def _fake_available(_node: int) -> int:
        events.append("meminfo")
        return 256 << 30

    monkeypatch.setattr(kvcm2_mod, "_numa_node_available_bytes", _fake_available)

    dist = Mock()

    def _fake_allgather(val: Any) -> list[Any]:
        if val == 0:
            events.append("barrier")
            return [0, 0]
        events.append("gather_placements")
        return [
            (("host-a", "boot-1"), 2, 112 << 30),
            (("host-a", "boot-1"), 2, 112 << 30),
        ]

    dist.allgather.side_effect = _fake_allgather
    dist.allreduce.side_effect = lambda val, op: val
    monkeypatch.setattr(kvcm2_mod.Distributed, "get", staticmethod(lambda _m: dist))

    mapping = Mapping(world_size=2, rank=0, tp_size=2, pp_size=1)

    # All checks pass: strict MPOL_BIND node is returned and barrier precedes meminfo.
    assert kvcm2_mod._auto_sparse_host_numa_node(112 << 30, mapping) == 2
    assert events == ["barrier", "meminfo", "gather_placements"]

    # Peer fails (allreduce MAX returns 1): local rank falls back to None without raising.
    dist.allreduce.side_effect = lambda _val, op: 1
    assert kvcm2_mod._auto_sparse_host_numa_node(112 << 30, mapping) is None

    # Insufficient NUMA memory: falls back to None without raising.
    dist.allreduce.side_effect = lambda val, op: val
    monkeypatch.setattr(kvcm2_mod, "_numa_node_available_bytes", lambda _n: 200 << 30)
    assert kvcm2_mod._auto_sparse_host_numa_node(112 << 30, mapping) is None

    # mbind(MPOL_BIND) probe failure (e.g. missing CAP_SYS_NICE): falls back to None.
    monkeypatch.setattr(kvcm2_mod, "_numa_node_available_bytes", lambda _n: 256 << 30)
    monkeypatch.setattr(
        kvcm2_mod, "_probe_mbind_mpol_bind", lambda _n: (False, "mbind(MPOL_BIND) failed")
    )
    assert kvcm2_mod._auto_sparse_host_numa_node(112 << 30, mapping) is None

    # GPU reports no host NUMA node: falls back to None.
    monkeypatch.setattr(kvcm2_mod, "_probe_mbind_mpol_bind", lambda _n: (True, None))
    _patch_cuda_driver(monkeypatch, result=0, node=-1)
    assert kvcm2_mod._auto_sparse_host_numa_node(112 << 30, mapping) is None

    # Heterogeneous PP dense rank (quota == 0): joins all collectives and does not fail peers.
    dist.allgather.reset_mock()
    dist.allreduce.reset_mock()
    dist.allgather.side_effect = lambda val: (
        [0, 0]
        if val == 0
        else [(("host-a", "boot-1"), 2, 112 << 30), (("host-a", "boot-1"), -1, 0)]
    )
    reduced_inputs: list[int] = []

    def _record_reduce(val: int, op: Any) -> int:
        reduced_inputs.append(val)
        return val

    dist.allreduce.side_effect = _record_reduce
    assert kvcm2_mod._auto_sparse_host_numa_node(0, mapping) is None
    assert dist.allgather.call_count == 2
    assert reduced_inputs == [0]


def test_resolve_host_tier_numa_node_explicit_bind_accounts_for_sparse_history() -> None:
    mapping = Mapping(world_size=2, rank=0, tp_size=1, pp_size=2)
    kv_cfg = KvCacheConfig(host_cache_bind_to_gpu_numa_node=True)

    # Sparse-only (host_quota=0, sparse_hist=112 GiB).
    manager = _make_stub_manager(
        sparse_offload=object(),
        host_history_budget=112 << 30,
        any_rank_offloads_sparse_history=True,
    )
    with patch.object(kvcm2_mod, "_host_tier_numa_node", return_value=1) as mock_explicit:
        assert manager._resolve_host_tier_numa_node(kv_cfg, host_quota=0, mapping=mapping) == 1
    mock_explicit.assert_called_once_with(112 << 30, mapping)

    # Cold host tier + sparse history combined (32 GiB + 112 GiB).
    with patch.object(kvcm2_mod, "_host_tier_numa_node", return_value=0) as mock_explicit:
        assert (
            manager._resolve_host_tier_numa_node(kv_cfg, host_quota=32 << 30, mapping=mapping) == 0
        )
    mock_explicit.assert_called_once_with(144 << 30, mapping)

    # Heterogeneous PP dense stage (local budget 0, peer has sparse history): still joins collective.
    dense_stage = _make_stub_manager(
        sparse_offload=object(),
        host_history_budget=0,
        any_rank_offloads_sparse_history=True,
    )
    with patch.object(kvcm2_mod, "_host_tier_numa_node", return_value=None) as mock_explicit:
        assert (
            dense_stage._resolve_host_tier_numa_node(kv_cfg, host_quota=0, mapping=mapping) is None
        )
    mock_explicit.assert_called_once_with(0, mapping)


def test_resolve_host_tier_numa_node_auto_probe_conditions_and_config_immutability() -> None:
    mapping = Mapping(world_size=2, rank=0, tp_size=2, pp_size=1)
    kv_cfg = KvCacheConfig(host_cache_bind_to_gpu_numa_node=False)

    # Active sparse offload outside estimation triggers auto-probe without mutating kv_cfg.
    manager = _make_stub_manager(
        sparse_offload=object(),
        host_history_budget=112 << 30,
        any_rank_offloads_sparse_history=True,
        is_estimating_kv_cache=False,
    )
    with (
        patch.object(kvcm2_mod, "_host_tier_numa_node") as mock_explicit,
        patch.object(kvcm2_mod, "_auto_sparse_host_numa_node", return_value=3) as mock_auto,
    ):
        assert (
            manager._resolve_host_tier_numa_node(kv_cfg, host_quota=16 << 30, mapping=mapping) == 3
        )
    mock_explicit.assert_not_called()
    mock_auto.assert_called_once_with(128 << 30, mapping)
    assert kv_cfg.host_cache_bind_to_gpu_numa_node is False

    # Estimation skips auto-probe.
    estimating = _make_stub_manager(
        sparse_offload=object(),
        host_history_budget=112 << 30,
        any_rank_offloads_sparse_history=True,
        is_estimating_kv_cache=True,
    )
    with patch.object(kvcm2_mod, "_auto_sparse_host_numa_node") as mock_auto:
        assert (
            estimating._resolve_host_tier_numa_node(kv_cfg, host_quota=0, mapping=mapping) is None
        )
    mock_auto.assert_not_called()

    # Dense mode (no sparse offload) with host_cache_bind_to_gpu_numa_node=False skips both paths.
    dense = _make_stub_manager(
        sparse_offload=None,
        host_history_budget=0,
        any_rank_offloads_sparse_history=False,
        is_estimating_kv_cache=False,
    )
    with (
        patch.object(kvcm2_mod, "_host_tier_numa_node") as mock_explicit,
        patch.object(kvcm2_mod, "_auto_sparse_host_numa_node") as mock_auto,
    ):
        assert (
            dense._resolve_host_tier_numa_node(kv_cfg, host_quota=64 << 30, mapping=mapping) is None
        )
    mock_explicit.assert_not_called()
    mock_auto.assert_not_called()

    # Heterogeneous PP dense stage still enters auto-probe collective when a peer offloads sparse.
    pp_dense_stage = _make_stub_manager(
        sparse_offload=object(),
        host_history_budget=0,
        any_rank_offloads_sparse_history=True,
        is_estimating_kv_cache=False,
    )
    with patch.object(kvcm2_mod, "_auto_sparse_host_numa_node", return_value=None) as mock_auto:
        assert (
            pp_dense_stage._resolve_host_tier_numa_node(kv_cfg, host_quota=0, mapping=mapping)
            is None
        )
    mock_auto.assert_called_once_with(0, mapping)


def test_apply_host_mem_backing_sets_strict_policy_only_when_resolved() -> None:
    @dataclass(frozen=True)
    class _DummyConfig:
        host_mem_backing: HostMemBackingConfig = field(default_factory=HostMemBackingConfig)

    manager = _make_stub_manager(
        sparse_offload=object(),
        host_history_budget=112 << 30,
        any_rank_offloads_sparse_history=True,
    )
    base = _DummyConfig()

    # Fallback (None) preserves default allow_remote_numa_fallback=True (MPOL_PREFERRED).
    unchanged = manager._apply_host_mem_backing(base, None)  # type: ignore[arg-type]
    assert unchanged is base
    assert unchanged.host_mem_backing.numa_node is None
    assert unchanged.host_mem_backing.allow_remote_numa_fallback is True

    # Resolved node enforces strict MPOL_BIND on that node.
    strict = manager._apply_host_mem_backing(base, 2)  # type: ignore[arg-type]
    assert strict.host_mem_backing.numa_node == 2
    assert strict.host_mem_backing.allow_remote_numa_fallback is False
