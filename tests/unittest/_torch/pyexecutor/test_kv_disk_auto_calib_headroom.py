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
import sys
import types
from pathlib import Path
from typing import Any, Optional

import pytest

pytestmark = pytest.mark.cpu_only

_GIB = 1 << 30
_OVERRIDE_ENVS = (
    "TLLM_KV_ONBOARD_BYTE_BUDGET_GIB",
    "TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION",
    "TLLM_KV_ONBOARD_RESERVE_SHARE",
)


def _clear_override_envs(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _OVERRIDE_ENVS:
        monkeypatch.delenv(name, raising=False)


def _load_calibration_module() -> Any:
    try:
        from tensorrt_llm._torch.pyexecutor.kv_cache import disk_reserve_calibration

        return disk_reserve_calibration
    except (ImportError, OSError):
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
check_host_headroom_gate = _calib.check_host_headroom_gate
compute_initial_disk_reserve_params = _calib.compute_initial_disk_reserve_params
has_static_disk_onboard_override = _calib.has_static_disk_onboard_override
resolve_disk_host_reserve = _calib.resolve_disk_host_reserve
should_use_host_headroom_gate = _calib.should_use_host_headroom_gate


class _StubReuseScope:
    def __init__(self, *, lora_id: Any = None, salt: Any = None) -> None:
        self.lora_id = lora_id
        self.salt = salt


def _load_manager_admission_cls() -> type[Any]:
    try:
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

        return KVCacheManagerV2
    except (ImportError, OSError):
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
            "_use_host_headroom_gate",
            "_estimate_disk_onboard_host_bytes",
            "can_fit_context_onboard_bytes",
        }
        method_nodes: list[ast.stmt] = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "KVCacheManagerV2":
                method_nodes = [
                    item
                    for item in node.body
                    if isinstance(item, ast.FunctionDef) and item.name in target_methods
                ]
                break
        assert {m.name for m in method_nodes if isinstance(m, ast.FunctionDef)} == target_methods
        cls_node = ast.ClassDef(
            name="KVCacheManagerV2",
            bases=[],
            keywords=[],
            body=method_nodes,
            decorator_list=[],
            type_params=[],
        )
        mod = ast.fix_missing_locations(ast.Module(body=[cls_node], type_ignores=[]))
        ns: dict[str, Any] = {
            "Optional": Optional,
            "LlmRequest": object,
            "ReuseScope": _StubReuseScope,
            "check_host_headroom_gate": check_host_headroom_gate,
            "should_use_host_headroom_gate": should_use_host_headroom_gate,
        }
        exec(compile(mod, str(manager_path), "exec"), ns)
        return ns["KVCacheManagerV2"]


_KVCacheManagerV2 = _load_manager_admission_cls()


def test_static_onboard_override_detection_matches_valid_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_override_envs(monkeypatch)
    assert has_static_disk_onboard_override() is False

    # Invalid / out-of-range values must not disable auto-calibration.
    invalid_cases = [
        ("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", ("", "   ", "abc", "nan", "inf", "-1.0")),
        ("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", ("", "abc", "nan", "-0.1", "1.5")),
        ("TLLM_KV_ONBOARD_RESERVE_SHARE", ("", "abc", "nan", "0", "-0.2", "1.1")),
    ]
    for name, values in invalid_cases:
        for raw in values:
            monkeypatch.setenv(name, raw)
            assert has_static_disk_onboard_override() is False, (name, raw)
        monkeypatch.delenv(name, raising=False)

    valid_cases = [
        ("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", ("0", "4.5")),
        ("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", ("0.0", "0.15", "1.0")),
        ("TLLM_KV_ONBOARD_RESERVE_SHARE", ("0.4", "1.0")),
    ]
    for name, values in valid_cases:
        for raw in values:
            monkeypatch.setenv(name, raw)
            assert has_static_disk_onboard_override() is True, (name, raw)
        monkeypatch.delenv(name, raising=False)


def test_initial_params_large_non_wt_host() -> None:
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


def test_initial_params_small_host_and_ceiling_clamps() -> None:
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

    # Huge host with tiny step and prefetch enabled hits lower clamps and 32 GiB pending-write cap.
    huge_host = 1024 * _GIB
    huge_params = compute_initial_disk_reserve_params(
        host_quota_bytes=huge_host,
        max_num_tokens=1024,
        bytes_per_token=1024.0,
        disk_prefetch_num_reqs=1,
        write_through=False,
    )
    assert huge_params.onboard_headroom_bytes == int(0.04 * huge_host)
    assert huge_params.reserve_fraction == pytest.approx(0.10)
    assert huge_params.onboard_share == pytest.approx(0.40)
    assert huge_params.evict_floor_fraction == pytest.approx(0.06)
    assert huge_params.max_pending_write_bytes == 32 * _GIB


def test_initial_params_prefetch_disabled_omits_onboard_headroom() -> None:
    # With disk_prefetch_num_reqs=0, reserve only covers eviction floor (no wasted onboard headroom).
    host_quota = 1024 * _GIB
    params = compute_initial_disk_reserve_params(
        host_quota_bytes=host_quota,
        max_num_tokens=1024,
        bytes_per_token=1024.0,
        disk_prefetch_num_reqs=0,
        write_through=False,
    )
    assert params.onboard_headroom_bytes == 0
    assert params.onboard_share == 0.0
    assert params.reserve_fraction == pytest.approx(0.06)
    assert params.evict_floor_fraction == pytest.approx(0.06)
    assert params.evict_floor_bytes == int(0.06 * host_quota)
    assert params.max_pending_write_bytes == int(0.5 * params.evict_floor_bytes)


def test_initial_params_write_through_mode() -> None:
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


@pytest.mark.parametrize("host_quota", [0, -1])
def test_initial_params_zero_or_negative_host_quota(host_quota: int) -> None:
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


def test_headroom_gate_isolated_byte_and_group_fraction_conditions() -> None:
    evict_floor_bytes = 18 * _GIB
    evict_floor_fraction = 0.072
    est_onboard_bytes = 6 * _GIB

    # Byte floor fails while group fraction passes.
    assert (
        check_host_headroom_gate(
            immediate_free_bytes=20 * _GIB,
            min_group_free_fraction=0.10,
            est_onboard_bytes=est_onboard_bytes,
            evict_floor_bytes=evict_floor_bytes,
            evict_floor_fraction=evict_floor_fraction,
        )
        is False
    )

    # Group fraction fails while immediate bytes pass easily.
    assert (
        check_host_headroom_gate(
            immediate_free_bytes=80 * _GIB,
            min_group_free_fraction=0.03,
            est_onboard_bytes=est_onboard_bytes,
            evict_floor_bytes=evict_floor_bytes,
            evict_floor_fraction=evict_floor_fraction,
        )
        is False
    )

    # Both thresholds met at exact boundary -> admits.
    assert (
        check_host_headroom_gate(
            immediate_free_bytes=24 * _GIB,
            min_group_free_fraction=evict_floor_fraction,
            est_onboard_bytes=est_onboard_bytes,
            evict_floor_bytes=evict_floor_bytes,
            evict_floor_fraction=evict_floor_fraction,
        )
        is True
    )


def test_resolve_disk_host_reserve_modes_and_disable_reasons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_override_envs(monkeypatch)
    base_args: dict[str, Any] = {
        "host_quota_bytes": 250 * _GIB,
        "max_num_tokens": 8192,
        "bytes_per_token": (12 * _GIB) / 8192,
        "disk_prefetch_num_reqs": 2,
        "disk_io_threads": 4,
        "write_through": False,
        "lock_step_disk_io": False,
        "is_draft": False,
        "enable_block_reuse": True,
    }

    # Default 0.0 -> disabled without warning or calibration.
    assert resolve_disk_host_reserve(0.0, **base_args) == (0.0, None, None)

    # Explicit float -> forwarded as-is without auto-calibration params.
    assert resolve_disk_host_reserve(0.15, **base_args) == (0.15, None, None)

    # Explicit float is disabled with a reason under lock-step, draft, or zero host quota.
    for override in (
        {"lock_step_disk_io": True},
        {"is_draft": True},
        {"host_quota_bytes": 0},
    ):
        disabled_frac, disabled_params, disable_reason = resolve_disk_host_reserve(
            0.15, **{**base_args, **override}
        )
        assert disabled_frac == 0.0
        assert disabled_params is None
        assert disable_reason is not None

    # "auto" -> derives initial parameters and enables headroom gating.
    frac, params, reason = resolve_disk_host_reserve("auto", **base_args)
    assert reason is None
    assert params is not None
    assert frac == pytest.approx(params.reserve_fraction)
    assert frac == pytest.approx(0.12)
    assert (
        should_use_host_headroom_gate(
            params, write_through=False, lock_step_disk_io=False, explicit_byte_budget=None
        )
        is True
    )

    # "auto" with enable_block_reuse=False omits onboard headroom.
    frac_no_reuse, params_no_reuse, reason_no_reuse = resolve_disk_host_reserve(
        "auto", **{**base_args, "enable_block_reuse": False}
    )
    assert reason_no_reuse is None
    assert params_no_reuse is not None
    assert params_no_reuse.onboard_headroom_bytes == 0
    assert params_no_reuse.onboard_share == 0.0
    assert frac_no_reuse == pytest.approx(0.072)

    # "auto" with write_through=True sets reserve=0.0 and disables headroom gating.
    frac_wt, params_wt, reason_wt = resolve_disk_host_reserve(
        "auto", **{**base_args, "write_through": True}
    )
    assert reason_wt is None
    assert params_wt is not None
    assert frac_wt == 0.0
    assert (
        should_use_host_headroom_gate(
            params_wt, write_through=True, lock_step_disk_io=False, explicit_byte_budget=None
        )
        is False
    )

    # Preconditions disable "auto" with an explicit warning reason.
    for override in (
        {"lock_step_disk_io": True},
        {"is_draft": True},
        {"host_quota_bytes": 0},
        {"disk_io_threads": 0},
    ):
        disabled_frac, disabled_params, disable_reason = resolve_disk_host_reserve(
            "auto", **{**base_args, **override}
        )
        assert disabled_frac == 0.0
        assert disabled_params is None
        assert disable_reason is not None

    monkeypatch.setenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", "0.15")
    disabled_frac, disabled_params, disable_reason = resolve_disk_host_reserve("auto", **base_args)
    assert disabled_frac == 0.0
    assert disabled_params is None
    assert disable_reason is not None


def test_manager_can_fit_context_onboard_bytes_gating_and_disk_only_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_override_envs(monkeypatch)

    class _ManagerFixture(_KVCacheManagerV2):
        def __init__(
            self,
            calib_params: Optional[InitialDiskReserveParams],
            *,
            write_through: bool = False,
            lock_step: bool = False,
            explicit_budget: Optional[int] = None,
            ready_count: int = 1,
            byte_budget: int = 20 * _GIB,
            held_bytes: int = 4 * _GIB,
            total_bytes: int = 250 * _GIB,
            immediate_free_bytes: int = 40 * _GIB,
            min_group_free_fraction: float = 0.16,
            disk_onboard_bytes: int = 4 * _GIB,
            legacy_onboard_bytes: int = 4 * _GIB,
        ) -> None:
            self._disk_reserve = calib_params
            self._write_through = write_through
            self._lock_step_disk_io = lock_step
            self._context_onboard_byte_budget = explicit_budget
            self._byte_budget = byte_budget
            self._held_bytes = held_bytes
            self._context_onboards: dict[int, object] = {}
            self._ready_context_onboards: dict[int, object] = {
                i: object() for i in range(ready_count)
            }
            self._snapshot_val = types.SimpleNamespace(
                total_bytes=total_bytes,
                immediate_free_bytes=immediate_free_bytes,
                deferred_release_bytes=20 * _GIB,
                min_group_free_fraction=min_group_free_fraction,
            )
            self._disk_onboard_bytes = disk_onboard_bytes
            self._legacy_onboard_bytes = legacy_onboard_bytes
            self.snapshot_calls = 0
            self.disk_estimate_calls = 0
            self.legacy_estimate_calls = 0
            self.impl = types.SimpleNamespace(
                host_headroom_snapshot=self._snapshot,
                estimate_disk_onboard_host_bytes=self._estimate_disk_bytes,
            )

        def _snapshot(self) -> Any:
            self.snapshot_calls += 1
            return self._snapshot_val

        def _estimate_disk_bytes(self, scope: Any, tokens: Any) -> int:
            del scope, tokens
            self.disk_estimate_calls += 1
            return self._disk_onboard_bytes

        def context_reuse_claim_limit(self, req: Any) -> int:
            return len(req.tokens)

        def _context_reuse_tokens(self, req: Any, limit: int) -> list[int]:
            return list(req.tokens[:limit])

        def _derive_reuse_salt(self, cache_salt: Any) -> Any:
            return cache_salt

        @property
        def context_onboard_byte_budget(self) -> int:
            return self._byte_budget

        @property
        def inflight_and_ready_onboard_bytes(self) -> int:
            return self._held_bytes

        def _estimate_onboard_bytes(self, req: Any) -> int:
            del req
            self.legacy_estimate_calls += 1
            return self._legacy_onboard_bytes

        def _is_disk_write_through_enabled(self) -> bool:
            return self._write_through

    calib = compute_initial_disk_reserve_params(
        host_quota_bytes=250 * _GIB,
        max_num_tokens=8192,
        bytes_per_token=(12 * _GIB) / 8192,
        disk_prefetch_num_reqs=2,
        write_through=False,
    )
    req = types.SimpleNamespace(tokens=[1, 2, 3, 4], lora_task_id=None, cache_salt=None)

    # 1. Positive admission: passes group fraction, byte floor, and byte budget.
    mgr_ok = _ManagerFixture(calib)
    assert mgr_ok.can_fit_context_onboard_bytes(req) is True
    assert mgr_ok.snapshot_calls == 1
    assert mgr_ok.disk_estimate_calls == 1
    assert mgr_ok.legacy_estimate_calls == 0

    # 2. Byte floor failure only (group fraction passes): rejects after disk-prefix estimate.
    mgr_low_bytes = _ManagerFixture(
        calib,
        immediate_free_bytes=20 * _GIB,
        min_group_free_fraction=0.10,
        disk_onboard_bytes=4 * _GIB,
    )
    assert mgr_low_bytes.can_fit_context_onboard_bytes(req) is False
    assert mgr_low_bytes.snapshot_calls == 1
    assert mgr_low_bytes.disk_estimate_calls == 1

    # 3. Pool group bottleneck only (immediate bytes ample): rejects before walking radix tree.
    mgr_low_frac = _ManagerFixture(
        calib,
        immediate_free_bytes=80 * _GIB,
        min_group_free_fraction=0.03,
    )
    assert mgr_low_frac.can_fit_context_onboard_bytes(req) is False
    assert mgr_low_frac.snapshot_calls == 1
    assert mgr_low_frac.disk_estimate_calls == 0

    # 4. Held bytes already at byte budget: rejects before taking snapshot.
    mgr_budget_full = _ManagerFixture(calib, held_bytes=20 * _GIB, byte_budget=20 * _GIB)
    assert mgr_budget_full.can_fit_context_onboard_bytes(req) is False
    assert mgr_budget_full.snapshot_calls == 0
    assert mgr_budget_full.disk_estimate_calls == 0

    # 4b. Remaining byte budget check after headroom passes: rejects overflow, admits at equality.
    mgr_budget_overflow = _ManagerFixture(
        calib, held_bytes=17 * _GIB, byte_budget=20 * _GIB, disk_onboard_bytes=4 * _GIB
    )
    assert mgr_budget_overflow.can_fit_context_onboard_bytes(req) is False
    assert mgr_budget_overflow.snapshot_calls == 1
    assert mgr_budget_overflow.disk_estimate_calls == 1

    mgr_budget_exact = _ManagerFixture(
        calib, held_bytes=16 * _GIB, byte_budget=20 * _GIB, disk_onboard_bytes=4 * _GIB
    )
    assert mgr_budget_exact.can_fit_context_onboard_bytes(req) is True
    assert mgr_budget_exact.snapshot_calls == 1
    assert mgr_budget_exact.disk_estimate_calls == 1

    # 5. Long prompt with small disk-resident prefix: uses disk-only host bytes, avoiding starvation.
    mgr_long_prompt = _ManagerFixture(
        calib,
        immediate_free_bytes=24 * _GIB,
        min_group_free_fraction=0.10,
        disk_onboard_bytes=2 * _GIB,
        legacy_onboard_bytes=50 * _GIB,
    )
    assert mgr_long_prompt.can_fit_context_onboard_bytes(req) is True
    assert mgr_long_prompt.snapshot_calls == 1
    assert mgr_long_prompt.disk_estimate_calls == 1
    assert mgr_long_prompt.legacy_estimate_calls == 0

    # 6. Dynamic host-tier growth: byte floor scales with live snap.total_bytes (500 GiB -> 36 GiB floor).
    mgr_resized = _ManagerFixture(
        calib,
        total_bytes=500 * _GIB,
        immediate_free_bytes=38 * _GIB,
        min_group_free_fraction=0.08,
        disk_onboard_bytes=4 * _GIB,
    )
    assert mgr_resized.can_fit_context_onboard_bytes(req) is False
    assert mgr_resized.snapshot_calls == 1
    assert mgr_resized.disk_estimate_calls == 1

    # 7. Deadlock-free bypass for first onboard (inflight == 0 and ready == 0): skips snapshot.
    mgr_first = _ManagerFixture(
        calib, ready_count=0, immediate_free_bytes=0, min_group_free_fraction=0.0
    )
    assert mgr_first.can_fit_context_onboard_bytes(req) is True
    assert mgr_first.snapshot_calls == 0

    # An inflight onboard with empty ready queue blocks the first-onboard bypass.
    mgr_first._context_onboards[0] = object()
    assert mgr_first.can_fit_context_onboard_bytes(req) is False
    assert mgr_first.snapshot_calls == 1

    # 8. Legacy paths (auto-calib off, write-through, lock-step, explicit budget, static env override).
    for fixture in (
        _ManagerFixture(None),
        _ManagerFixture(calib, write_through=True),
        _ManagerFixture(calib, lock_step=True),
        _ManagerFixture(calib, explicit_budget=20 * _GIB),
    ):
        assert fixture.can_fit_context_onboard_bytes(req) is True
        assert fixture.snapshot_calls == 0
        assert fixture.legacy_estimate_calls == 1

    monkeypatch.setenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", "0.15")
    mgr_env_override = _ManagerFixture(calib)
    assert mgr_env_override.can_fit_context_onboard_bytes(req) is True
    assert mgr_env_override.snapshot_calls == 0
    assert mgr_env_override.legacy_estimate_calls == 1
