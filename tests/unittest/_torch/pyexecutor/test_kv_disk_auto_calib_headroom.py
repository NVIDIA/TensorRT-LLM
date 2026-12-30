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

import importlib.util
import sys
from pathlib import Path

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
check_host_headroom_gate = _calib.check_host_headroom_gate
compute_initial_disk_reserve_params = _calib.compute_initial_disk_reserve_params
has_static_disk_onboard_override = _calib.has_static_disk_onboard_override
is_disk_auto_calibrate_enabled = _calib.is_disk_auto_calibrate_enabled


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


def test_env_disabled_preserves_legacy_behavior(monkeypatch):
    monkeypatch.delenv("TLLM_KV_DISK_AUTO_CALIBRATE", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", raising=False)
    monkeypatch.delenv("TLLM_KV_ONBOARD_RESERVE_SHARE", raising=False)

    # Legacy decision path: auto-calibration stays off unless explicitly opted in.
    assert is_disk_auto_calibrate_enabled() is False
    assert has_static_disk_onboard_override() is False

    # Enabling auto-calibrate with a static env override still disables auto-calibration.
    monkeypatch.setenv("TLLM_KV_DISK_AUTO_CALIBRATE", "1")
    monkeypatch.setenv("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION", "0.15")
    assert is_disk_auto_calibrate_enabled() is True
    assert has_static_disk_onboard_override() is True
