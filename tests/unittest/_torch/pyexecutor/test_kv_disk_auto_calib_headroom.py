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
"""CPU-only unit tests for disk-reserve physical initializers and host headroom gating."""

import ast
import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Optional

import pytest

pytestmark = pytest.mark.cpu_only

_GIB = 1 << 30


def _load_calibration_module():
    try:
        from tensorrt_llm._torch.pyexecutor.kv_cache import disk_reserve_calibration

        return disk_reserve_calibration
    except Exception:
        module_path = (
            Path(__file__).resolve().parents[4]
            / "tensorrt_llm"
            / "_torch"
            / "pyexecutor"
            / "kv_cache"
            / "disk_reserve_calibration.py"
        )
        spec = importlib.util.spec_from_file_location("disk_reserve_calibration", module_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module


_calib = _load_calibration_module()
InitialDiskReserveParams = _calib.InitialDiskReserveParams
build_calibrated_disk_tier_kwargs = _calib.build_calibrated_disk_tier_kwargs
check_host_headroom_gate = _calib.check_host_headroom_gate
compute_initial_disk_reserve_params = _calib.compute_initial_disk_reserve_params
has_static_disk_onboard_override = _calib.has_static_disk_onboard_override
is_disk_auto_calibrate_enabled = _calib.is_disk_auto_calibrate_enabled
should_use_host_headroom_gate = _calib.should_use_host_headroom_gate


def _load_manager_admission_cls():
    try:
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        return KVCacheManagerV2
    except Exception:
        manager_path = (
            Path(__file__).resolve().parents[4]
            / "tensorrt_llm"
            / "_torch"
            / "pyexecutor"
            / "kv_cache"
            / "kv_cache_manager_v2.py"
        )
        tree = ast.parse(manager_path.read_text(encoding="utf-8"), filename=str(manager_path))
        target_methods = {
            "_resolve_disk_onboard_share",
            "_use_host_headroom_gate",
            "can_fit_context_onboard_bytes",
        }
        method_nodes = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "KVCacheManagerV2":
                method_nodes = [
                    item
                    for item in node.body
                    if isinstance(item, ast.FunctionDef) and item.name in target_methods
                ]
                break
        assert {m.name for m in method_nodes} == target_methods
        cls_node = ast.ClassDef(
            name="KVCacheManagerV2",
            bases=[],
            keywords=[],
            body=method_nodes,
            decorator_list=[],
            type_params=[],
        )
        mod = ast.fix_missing_locations(ast.Module(body=[cls_node], type_ignores=[]))
        ns: dict[str, object] = {
            "os": os,
            "Optional": Optional,
            "LlmRequest": object,
            "check_host_headroom_gate": check_host_headroom_gate,
            "should_use_host_headroom_gate": should_use_host_headroom_gate,
        }
        exec(compile(mod, str(manager_path), "exec"), ns)
        return ns["KVCacheManagerV2"]


_KVCacheManagerV2 = _load_manager_admission_cls()


def test_env_toggle_defaults_disabled_and_parses_truthy_values(monkeypatch):
    monkeypatch.delenv("TLLM_KV_DISK_AUTO_CALIBRATE", raising=False)
    assert is_disk_auto_calibrate_enabled() is False

    for disabled in ("0", "false", "False", "", "   "):
        monkeypatch.setenv("TLLM_KV_DISK_AUTO_CALIBRATE", disabled)
        assert is_disk_auto_calibrate_enabled() is False

    for enabled in ("1", "true", "True", "TRUE", " 1 ", "yes", "on"):
        monkeypatch.setenv("TLLM_KV_DISK_AUTO_CALIBRATE", enabled)
        assert is_disk_auto_calibrate_enabled() is True


def test_static_onboard_override_detection(monkeypatch):
    override_vars = (
        "TLLM_KV_ONBOARD_BYTE_BUDGET_GIB",
        "TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION",
        "TLLM_KV_ONBOARD_RESERVE_SHARE",
    )
    for name in override_vars:
        monkeypatch.delenv(name, raising=False)
    assert has_static_disk_onboard_override() is False

    for name in override_vars:
        monkeypatch.setenv(name, "   ")
        assert has_static_disk_onboard_override() is False
        monkeypatch.setenv(name, "0.1")
        assert has_static_disk_onboard_override() is True
        monkeypatch.delenv(name, raising=False)


def test_initial_params_large_non_wt_host():
    host_quota = 250 * _GIB
    max_num_tokens = 8192
    bytes_per_token = (12 * _GIB) / max_num_tokens
    params = compute_initial_disk_reserve_params(
        host_quota_bytes=host_quota,
        max_num_tokens=max_num_tokens,
        bytes_per_token=bytes_per_token,
        disk_prefetch_num_reqs=2,
        write_through=False,
    )
    assert isinstance(params, InitialDiskReserveParams)
    assert params.reserve_fraction == pytest.approx(0.12)
    assert params.onboard_share == pytest.approx(0.40)
    assert params.evict_floor_fraction == pytest.approx(0.072)
    assert params.evict_floor_bytes == int(host_quota * 0.072)
    assert params.onboard_headroom_bytes == 12 * _GIB
    assert params.max_pending_write_bytes == 15 * _GIB


def test_initial_params_small_host_and_ceiling_clamps():
    # Small host with large step hits upper headroom clamps and 8 GiB pending-write floor.
    small_host = 32 * _GIB
    small_params = compute_initial_disk_reserve_params(
        host_quota_bytes=small_host,
        max_num_tokens=8192,
        bytes_per_token=(16 * _GIB) / 8192,
        disk_prefetch_num_reqs=4,
        write_through=False,
    )
    assert small_params.onboard_headroom_bytes == int(0.08 * small_host)
    assert small_params.reserve_fraction == pytest.approx(0.20)
    assert small_params.onboard_share == pytest.approx(0.40)
    assert small_params.evict_floor_fraction == pytest.approx(0.12)
    assert small_params.evict_floor_bytes == int(small_host * 0.12)
    assert small_params.max_pending_write_bytes == 8 * _GIB

    # Huge host with tiny step hits lower headroom clamps and 32 GiB pending-write ceiling.
    huge_host = 1024 * _GIB
    huge_params = compute_initial_disk_reserve_params(
        host_quota_bytes=huge_host,
        max_num_tokens=1024,
        bytes_per_token=1024.0,
        disk_prefetch_num_reqs=0,
        write_through=False,
    )
    assert huge_params.onboard_headroom_bytes == int(0.04 * huge_host)
    assert huge_params.reserve_fraction == pytest.approx(0.10)
    assert huge_params.onboard_share == pytest.approx(0.40)
    assert huge_params.evict_floor_fraction == pytest.approx(0.06)
    assert huge_params.max_pending_write_bytes == 32 * _GIB


def test_initial_params_write_through_mode():
    host_quota = 250 * _GIB
    params = compute_initial_disk_reserve_params(
        host_quota_bytes=host_quota,
        max_num_tokens=8192,
        bytes_per_token=(12 * _GIB) / 8192,
        disk_prefetch_num_reqs=2,
        write_through=True,
    )
    assert params.evict_floor_bytes == 0
    assert params.evict_floor_fraction == 0.0
    assert params.onboard_headroom_bytes == 12 * _GIB
    assert params.reserve_fraction == 0.0
    assert params.onboard_share == 1.0
    assert params.max_pending_write_bytes == 8 * _GIB


@pytest.mark.parametrize("host_quota", [0, -1, -1024])
def test_initial_params_zero_or_negative_host_quota(host_quota):
    params = compute_initial_disk_reserve_params(
        host_quota_bytes=host_quota,
        max_num_tokens=8192,
        bytes_per_token=4096.0,
        disk_prefetch_num_reqs=2,
        write_through=False,
    )
    assert params == InitialDiskReserveParams(
        evict_floor_bytes=0,
        evict_floor_fraction=0.0,
        onboard_headroom_bytes=0,
        reserve_fraction=0.0,
        onboard_share=1.0,
        max_pending_write_bytes=8 * _GIB,
    )


def test_headroom_gate_blocks_second_onboard_when_deferred_eats_free_slots():
    # Total free plus deferred might look large, but immediate_free_bytes excludes deferred writes.
    evict_floor_bytes = 18 * _GIB
    evict_floor_fraction = 0.072
    est_onboard_bytes = 6 * _GIB

    assert (
        check_host_headroom_gate(
            immediate_free_bytes=20 * _GIB,
            clean_retained_bytes=12 * _GIB,
            min_group_free_fraction=0.08,
            est_onboard_bytes=est_onboard_bytes,
            evict_floor_bytes=evict_floor_bytes,
            evict_floor_fraction=evict_floor_fraction,
            write_through=False,
            inflight_count=1,
            ready_count=0,
        )
        is False
    )

    assert (
        check_host_headroom_gate(
            immediate_free_bytes=24 * _GIB,
            clean_retained_bytes=0,
            min_group_free_fraction=0.096,
            est_onboard_bytes=est_onboard_bytes,
            evict_floor_bytes=evict_floor_bytes,
            evict_floor_fraction=evict_floor_fraction,
            write_through=False,
            inflight_count=1,
            ready_count=0,
        )
        is True
    )


def test_headroom_gate_allows_first_onboard_deadlock_free():
    assert (
        check_host_headroom_gate(
            immediate_free_bytes=0,
            clean_retained_bytes=0,
            min_group_free_fraction=0.0,
            est_onboard_bytes=64 * _GIB,
            evict_floor_bytes=18 * _GIB,
            evict_floor_fraction=0.072,
            write_through=False,
            inflight_count=0,
            ready_count=0,
        )
        is True
    )

    # Holding a ready onboard counts as active; the gate must not take the deadlock-free bypass.
    assert (
        check_host_headroom_gate(
            immediate_free_bytes=0,
            clean_retained_bytes=0,
            min_group_free_fraction=0.0,
            est_onboard_bytes=4 * _GIB,
            evict_floor_bytes=18 * _GIB,
            evict_floor_fraction=0.072,
            write_through=False,
            inflight_count=0,
            ready_count=1,
        )
        is False
    )


def test_headroom_gate_multi_pool_group_bottleneck_blocks_even_with_ample_bytes():
    # Total free bytes clear the byte floor easily, but one pool group sits below evict_floor_fraction.
    assert (
        check_host_headroom_gate(
            immediate_free_bytes=80 * _GIB,
            clean_retained_bytes=0,
            min_group_free_fraction=0.03,
            est_onboard_bytes=4 * _GIB,
            evict_floor_bytes=18 * _GIB,
            evict_floor_fraction=0.072,
            write_through=False,
            inflight_count=1,
            ready_count=0,
        )
        is False
    )

    # Once the bottleneck group clears the floor fraction, the gate admits the onboard.
    assert (
        check_host_headroom_gate(
            immediate_free_bytes=80 * _GIB,
            clean_retained_bytes=0,
            min_group_free_fraction=0.072,
            est_onboard_bytes=4 * _GIB,
            evict_floor_bytes=18 * _GIB,
            evict_floor_fraction=0.072,
            write_through=False,
            inflight_count=1,
            ready_count=0,
        )
        is True
    )


def test_headroom_gate_write_through_includes_clean_retained_bytes():
    # Non-WT ignores clean_retained_bytes and enforces min_group_free_fraction.
    assert (
        check_host_headroom_gate(
            immediate_free_bytes=2 * _GIB,
            clean_retained_bytes=10 * _GIB,
            min_group_free_fraction=0.01,
            est_onboard_bytes=8 * _GIB,
            evict_floor_bytes=0,
            evict_floor_fraction=0.05,
            write_through=False,
            inflight_count=1,
            ready_count=0,
        )
        is False
    )

    # WT counts clean_retained_bytes toward effective free space and bypasses min_group_free_fraction.
    assert (
        check_host_headroom_gate(
            immediate_free_bytes=2 * _GIB,
            clean_retained_bytes=10 * _GIB,
            min_group_free_fraction=0.01,
            est_onboard_bytes=8 * _GIB,
            evict_floor_bytes=0,
            evict_floor_fraction=0.05,
            write_through=True,
            inflight_count=1,
            ready_count=0,
        )
        is True
    )

    # WT still blocks when immediate_free + clean_retained cannot cover est_onboard_bytes.
    assert (
        check_host_headroom_gate(
            immediate_free_bytes=2 * _GIB,
            clean_retained_bytes=4 * _GIB,
            min_group_free_fraction=0.01,
            est_onboard_bytes=8 * _GIB,
            evict_floor_bytes=0,
            evict_floor_fraction=0.0,
            write_through=True,
            inflight_count=1,
            ready_count=0,
        )
        is False
    )


def test_disk_tier_config_forwarding_and_legacy_path(monkeypatch):
    for name in (
        "TLLM_KV_DISK_AUTO_CALIBRATE",
        "TLLM_KV_ONBOARD_BYTE_BUDGET_GIB",
        "TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION",
        "TLLM_KV_ONBOARD_RESERVE_SHARE",
    ):
        monkeypatch.delenv(name, raising=False)

    base_kwargs = {
        "quota": 512 * _GIB,
        "path": "/tmp/kv_disk",
        "num_io_threads": 4,
        "keep_copy_after_restore": True,
        "write_through": False,
        "protected_copy_fraction": 1.0,
    }
    captured: list[dict[str, object]] = []

    def _run(*, lock_step: bool = False, explicit_reserve: float = 0.0):
        kwargs, params = build_calibrated_disk_tier_kwargs(
            base_kwargs,
            host_quota_bytes=250 * _GIB,
            max_num_tokens=8192,
            bytes_per_token=(12 * _GIB) / 8192,
            disk_prefetch_num_reqs=2,
            disk_io_threads=4,
            write_through=False,
            lock_step_disk_io=lock_step,
            explicit_reserve_fraction=explicit_reserve,
        )
        captured.append(kwargs)
        return kwargs, params

    # Disabled by default: leaves DiskCacheTierConfig kwargs unchanged.
    _, params = _run()
    assert params is None
    assert captured[-1] == base_kwargs
    assert "host_reserve_fraction" not in captured[-1]
    assert "max_pending_write_bytes" not in captured[-1]

    # Enabled without overrides: preserves base_kwargs and forwards calibrated fields without mutating base_kwargs.
    base_snapshot = dict(base_kwargs)
    monkeypatch.setenv("TLLM_KV_DISK_AUTO_CALIBRATE", "1")
    _, params = _run()
    assert params is not None
    assert captured[-1] == {
        **base_snapshot,
        "host_reserve_fraction": pytest.approx(params.reserve_fraction),
        "max_pending_write_bytes": params.max_pending_write_bytes,
    }
    assert base_kwargs == base_snapshot

    # Lock-step, explicit reserve, or static env override all bypass calibration forwarding.
    assert _run(lock_step=True) == (base_snapshot, None)
    assert _run(explicit_reserve=0.15) == (base_snapshot, None)
    monkeypatch.setenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", "0.15")
    assert _run() == (base_snapshot, None)
    assert base_kwargs == base_snapshot


def test_env_disabled_preserves_legacy_behavior(monkeypatch):
    for name in (
        "TLLM_KV_DISK_AUTO_CALIBRATE",
        "TLLM_KV_ONBOARD_BYTE_BUDGET_GIB",
        "TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION",
        "TLLM_KV_ONBOARD_RESERVE_SHARE",
    ):
        monkeypatch.delenv(name, raising=False)

    class _ManagerFixture(_KVCacheManagerV2):
        def __init__(
            self,
            calib_params,
            *,
            lock_step=False,
            explicit_budget=None,
            ready_count=1,
            immediate_free_bytes=2 * _GIB,
            min_group_free_fraction=0.01,
        ):
            self._disk_auto_calibrate_params = calib_params
            self._disk_evict_floor_bytes = calib_params.evict_floor_bytes if calib_params else 0
            self._disk_evict_floor_fraction = (
                calib_params.evict_floor_fraction if calib_params else 0.0
            )
            self._lock_step_disk_io = lock_step
            self._context_onboard_byte_budget = explicit_budget
            self._context_onboards = {}
            self._ready_context_onboards = {i: object() for i in range(ready_count)}
            self._snapshot_val = types.SimpleNamespace(
                total_bytes=250 * _GIB,
                immediate_free_bytes=immediate_free_bytes,
                deferred_free_bytes=20 * _GIB,
                clean_retained_bytes=0,
                min_group_free_fraction=min_group_free_fraction,
            )
            self.snapshot_calls = 0
            self.impl = types.SimpleNamespace(host_headroom_snapshot=self._snapshot)

        def _snapshot(self):
            self.snapshot_calls += 1
            return self._snapshot_val

        @property
        def context_onboard_byte_budget(self) -> int:
            return 20 * _GIB

        @property
        def inflight_and_ready_onboard_bytes(self) -> int:
            return 4 * _GIB

        def _estimate_onboard_bytes(self, req) -> int:
            return int(req)

        def _is_disk_write_through_enabled(self) -> bool:
            return False

    calib = compute_initial_disk_reserve_params(
        host_quota_bytes=250 * _GIB,
        max_num_tokens=8192,
        bytes_per_token=(12 * _GIB) / 8192,
        disk_prefetch_num_reqs=2,
        write_through=False,
    )
    est_req_bytes = 4 * _GIB

    # Disabled: bypasses real host headroom snapshot and admits via legacy byte budget.
    mgr_off = _ManagerFixture(calib)
    assert mgr_off.can_fit_context_onboard_bytes(est_req_bytes) is True
    assert mgr_off.snapshot_calls == 0

    # Enabled with calibrated params and one ready onboard: enforces real headroom gate and rejects.
    monkeypatch.setenv("TLLM_KV_DISK_AUTO_CALIBRATE", "1")
    mgr_on = _ManagerFixture(calib, ready_count=1)
    assert mgr_on.can_fit_context_onboard_bytes(est_req_bytes) is False
    assert mgr_on.snapshot_calls == 1

    # Enabled with sufficient immediate headroom and group free fraction: admits through both checks.
    mgr_on_ok = _ManagerFixture(
        calib,
        ready_count=1,
        immediate_free_bytes=40 * _GIB,
        min_group_free_fraction=0.16,
    )
    assert mgr_on_ok.can_fit_context_onboard_bytes(est_req_bytes) is True
    assert mgr_on_ok.snapshot_calls == 1

    # Enabled with zero inflight and zero ready onboards: deadlock-free admission skips snapshot.
    mgr_first = _ManagerFixture(calib, ready_count=0)
    assert mgr_first.can_fit_context_onboard_bytes(est_req_bytes) is True
    assert mgr_first.snapshot_calls == 0

    # Enabled with explicit disk_host_reserve_fraction (calibration skipped -> params=None): legacy path.
    mgr_explicit_reserve = _ManagerFixture(None)
    assert mgr_explicit_reserve.can_fit_context_onboard_bytes(est_req_bytes) is True
    assert mgr_explicit_reserve.snapshot_calls == 0

    # Enabled with lock-step disk I/O: legacy path.
    mgr_lockstep = _ManagerFixture(calib, lock_step=True)
    assert mgr_lockstep.can_fit_context_onboard_bytes(est_req_bytes) is True
    assert mgr_lockstep.snapshot_calls == 0

    # Enabled with static env override: preserves legacy byte-budget path.
    monkeypatch.setenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", "0.15")
    mgr_override = _ManagerFixture(calib)
    assert mgr_override.can_fit_context_onboard_bytes(est_req_bytes) is True
    assert mgr_override.snapshot_calls == 0
