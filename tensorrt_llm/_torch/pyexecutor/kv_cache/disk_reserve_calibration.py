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
"""Pure-Python host-headroom gating and physical disk-reserve initializers."""

import os
from dataclasses import dataclass

_DISK_AUTO_CALIBRATE_ENV = "TLLM_KV_DISK_AUTO_CALIBRATE"
_STATIC_ONBOARD_OVERRIDE_ENVS = (
    "TLLM_KV_ONBOARD_BYTE_BUDGET_GIB",
    "TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION",
    "TLLM_KV_ONBOARD_RESERVE_SHARE",
)
_MIN_PENDING_WRITE_BYTES = 8 << 30
_MAX_PENDING_WRITE_BYTES = 32 << 30


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def is_disk_auto_calibrate_enabled() -> bool:
    """Return whether automatic disk-reserve calibration is enabled."""
    val = os.environ.get(_DISK_AUTO_CALIBRATE_ENV, "0").strip().lower()
    return val in ("1", "true", "yes", "on")


def has_static_disk_onboard_override() -> bool:
    """Return whether any static onboard budget environment override is set."""
    return any(
        (val := os.environ.get(name)) is not None and val.strip() != ""
        for name in _STATIC_ONBOARD_OVERRIDE_ENVS
    )


@dataclass(slots=True)
class InitialDiskReserveParams:
    """Initial host-reserve and onboard-headroom parameters for disk tier calibration."""

    evict_floor_bytes: int
    evict_floor_fraction: float
    onboard_headroom_bytes: int
    reserve_fraction: float
    onboard_share: float
    max_pending_write_bytes: int


def compute_initial_disk_reserve_params(
    host_quota_bytes: int,
    max_num_tokens: int,
    bytes_per_token: float,
    disk_prefetch_num_reqs: int,
    write_through: bool,
) -> InitialDiskReserveParams:
    """Compute initial host-reserve and onboard-headroom targets from workload sizing."""
    if host_quota_bytes <= 0:
        return InitialDiskReserveParams(
            evict_floor_bytes=0,
            evict_floor_fraction=0.0,
            onboard_headroom_bytes=0,
            reserve_fraction=0.0,
            onboard_share=1.0,
            max_pending_write_bytes=_MIN_PENDING_WRITE_BYTES,
        )

    host_bytes = float(host_quota_bytes)
    b_step = max(0.0, float(max_num_tokens) * float(bytes_per_token))
    prefetch_factor = min(max(disk_prefetch_num_reqs, 1), 2)
    onboard_headroom_bytes = int(
        _clamp(prefetch_factor * 0.5 * b_step, 0.04 * host_bytes, 0.08 * host_bytes)
    )

    if write_through:
        return InitialDiskReserveParams(
            evict_floor_bytes=0,
            evict_floor_fraction=0.0,
            onboard_headroom_bytes=onboard_headroom_bytes,
            reserve_fraction=0.0,
            onboard_share=1.0,
            max_pending_write_bytes=_MIN_PENDING_WRITE_BYTES,
        )

    evict_floor_bytes = int(_clamp(1.5 * b_step, 0.06 * host_bytes, 0.12 * host_bytes))
    total_headroom = evict_floor_bytes + onboard_headroom_bytes
    reserve_fraction = _clamp(total_headroom / host_bytes, 0.08, 0.22)
    onboard_share = _clamp(onboard_headroom_bytes / max(1, total_headroom), 0.30, 0.55)
    evict_floor_fraction = max(0.04, reserve_fraction * (1.0 - onboard_share))
    evict_floor_bytes = int(host_bytes * evict_floor_fraction)
    max_pending_write_bytes = int(
        _clamp(
            0.5 * host_bytes * reserve_fraction,
            _MIN_PENDING_WRITE_BYTES,
            _MAX_PENDING_WRITE_BYTES,
        )
    )
    return InitialDiskReserveParams(
        evict_floor_bytes=evict_floor_bytes,
        evict_floor_fraction=evict_floor_fraction,
        onboard_headroom_bytes=onboard_headroom_bytes,
        reserve_fraction=reserve_fraction,
        onboard_share=onboard_share,
        max_pending_write_bytes=max_pending_write_bytes,
    )


def check_host_headroom_gate(
    immediate_free_bytes: int,
    clean_retained_bytes: int,
    min_group_free_fraction: float,
    est_onboard_bytes: int,
    evict_floor_bytes: int,
    evict_floor_fraction: float,
    write_through: bool,
    inflight_count: int,
    ready_count: int,
) -> bool:
    """Return whether real host headroom admits another context disk onboard."""
    if inflight_count == 0 and ready_count == 0:
        return True
    effective_free = immediate_free_bytes + (clean_retained_bytes if write_through else 0)
    return (effective_free - est_onboard_bytes >= evict_floor_bytes) and (
        min_group_free_fraction >= evict_floor_fraction or write_through
    )


def build_calibrated_disk_tier_kwargs(
    base_kwargs: dict[str, object],
    *,
    host_quota_bytes: int,
    max_num_tokens: int,
    bytes_per_token: float,
    disk_prefetch_num_reqs: int,
    disk_io_threads: int,
    write_through: bool,
    lock_step_disk_io: bool,
    explicit_reserve_fraction: float,
) -> tuple[dict[str, object], InitialDiskReserveParams | None]:
    """Return disk-tier config kwargs plus calibrated params when auto-calibration applies."""
    kwargs = dict(base_kwargs)
    if not (
        is_disk_auto_calibrate_enabled()
        and not lock_step_disk_io
        and host_quota_bytes > 0
        and disk_io_threads > 0
        and explicit_reserve_fraction <= 0.0
        and not has_static_disk_onboard_override()
    ):
        return kwargs, None
    params = compute_initial_disk_reserve_params(
        host_quota_bytes=host_quota_bytes,
        max_num_tokens=max_num_tokens,
        bytes_per_token=bytes_per_token,
        disk_prefetch_num_reqs=disk_prefetch_num_reqs,
        write_through=write_through,
    )
    kwargs["host_reserve_fraction"] = params.reserve_fraction
    kwargs["max_pending_write_bytes"] = params.max_pending_write_bytes
    return kwargs, params


def should_use_host_headroom_gate(
    calib_params: InitialDiskReserveParams | None,
    *,
    lock_step_disk_io: bool,
    explicit_byte_budget: int | None,
) -> bool:
    """Return whether the real host headroom gate should apply to context disk onboarding."""
    if not is_disk_auto_calibrate_enabled() or calib_params is None:
        return False
    if lock_step_disk_io or explicit_byte_budget is not None:
        return False
    return not has_static_disk_onboard_override()
