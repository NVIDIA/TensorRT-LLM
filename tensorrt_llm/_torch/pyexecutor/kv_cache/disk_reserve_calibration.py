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

import math
import os
from dataclasses import dataclass
from typing import Literal

_MIN_PENDING_WRITE_BYTES = 8 << 30
_MAX_PENDING_WRITE_BYTES = 32 << 30


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _parse_finite_float_env(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def has_static_disk_onboard_override() -> bool:
    """Return whether any valid static onboard budget environment override is active.

    Matches the numeric ranges accepted by ``KVCacheManagerV2`` so unparsable or
    out-of-range environment values do not disable auto-calibration.
    """
    budget_gib = _parse_finite_float_env("TLLM_KV_ONBOARD_BYTE_BUDGET_GIB")
    if budget_gib is not None and budget_gib >= 0.0:
        return True
    reserve_frac = _parse_finite_float_env("TLLM_KV_ONBOARD_HOST_RESERVE_FRACTION")
    if reserve_frac is not None and 0.0 <= reserve_frac <= 1.0:
        return True
    reserve_share = _parse_finite_float_env("TLLM_KV_ONBOARD_RESERVE_SHARE")
    if reserve_share is not None and 0.0 < reserve_share <= 1.0:
        return True
    return False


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
    """Compute initial host-reserve and onboard-headroom targets from workload sizing.

    Args:
        host_quota_bytes: Host cache tier capacity in bytes.
        max_num_tokens: Maximum scheduled tokens per iteration.
        bytes_per_token: Per-token KV cache footprint in bytes.
        disk_prefetch_num_reqs: Number of queued context requests eligible for disk prefetch.
            Values ``<= 0`` disable the onboard headroom reservation.
        write_through: Whether disk write-through is enabled.

    Returns:
        Derived ``InitialDiskReserveParams`` for host reserve, eviction floor, onboard share,
        and pending-write cap.
    """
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
    if disk_prefetch_num_reqs > 0:
        prefetch_factor = min(disk_prefetch_num_reqs, 2)
        onboard_headroom_bytes = int(
            _clamp(prefetch_factor * 0.5 * b_step, 0.04 * host_bytes, 0.08 * host_bytes)
        )
    else:
        onboard_headroom_bytes = 0

    if write_through:
        return InitialDiskReserveParams(
            evict_floor_bytes=0,
            evict_floor_fraction=0.0,
            onboard_headroom_bytes=onboard_headroom_bytes,
            reserve_fraction=0.0,
            onboard_share=1.0,
            max_pending_write_bytes=_MIN_PENDING_WRITE_BYTES,
        )

    provisional_floor_bytes = int(_clamp(1.5 * b_step, 0.06 * host_bytes, 0.12 * host_bytes))
    if onboard_headroom_bytes == 0:
        reserve_fraction = provisional_floor_bytes / host_bytes
        onboard_share = 0.0
        evict_floor_fraction = reserve_fraction
        evict_floor_bytes = provisional_floor_bytes
    else:
        total_headroom = provisional_floor_bytes + onboard_headroom_bytes
        reserve_fraction = total_headroom / host_bytes
        onboard_share = _clamp(onboard_headroom_bytes / total_headroom, 0.30, 0.55)
        evict_floor_fraction = reserve_fraction * (1.0 - onboard_share)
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
    min_group_free_fraction: float,
    est_onboard_bytes: int,
    evict_floor_bytes: int,
    evict_floor_fraction: float,
) -> bool:
    """Return whether immediate host headroom admits another context disk onboard.

    Args:
        immediate_free_bytes: Immediately allocatable host bytes excluding deferred releases.
        min_group_free_fraction: Minimum immediate free-slot fraction across host pool groups.
        est_onboard_bytes: Estimated host bytes required for the candidate request's disk prefix.
        evict_floor_bytes: Minimum immediate host bytes to keep free after admitting the onboard.
        evict_floor_fraction: Minimum per-pool-group immediate free fraction required.
    """
    return (
        min_group_free_fraction >= evict_floor_fraction
        and immediate_free_bytes - est_onboard_bytes >= evict_floor_bytes
    )


def resolve_disk_host_reserve(
    configured_reserve: float | Literal["auto"],
    *,
    host_quota_bytes: int,
    max_num_tokens: int,
    bytes_per_token: float,
    disk_prefetch_num_reqs: int,
    disk_io_threads: int,
    write_through: bool,
    lock_step_disk_io: bool,
    is_draft: bool = False,
    enable_block_reuse: bool = True,
) -> tuple[float, InitialDiskReserveParams | None, str | None]:
    """Resolve ``kv_cache_config.disk_host_reserve_fraction`` into a float and calibration params.

    Args:
        configured_reserve: Configured ``disk_host_reserve_fraction`` (float in ``[0, 1)`` or
            ``"auto"``).
        host_quota_bytes: Host cache tier quota in bytes.
        max_num_tokens: Maximum scheduled tokens per iteration.
        bytes_per_token: Per-token KV cache footprint in bytes.
        disk_prefetch_num_reqs: Number of queued context requests eligible for disk prefetch.
        disk_io_threads: Number of async disk I/O worker threads.
        write_through: Whether disk write-through is enabled after lock-step/draft checks.
        lock_step_disk_io: Whether ranks schedule in lock step and fence async disk I/O.
        is_draft: Whether this manager belongs to a separate draft model.
        enable_block_reuse: Whether KV cache block reuse is enabled.

    Returns:
        ``(reserve_fraction, calibrated_params, disable_reason)`` where ``calibrated_params``
        is populated only when ``configured_reserve == "auto"`` and active, and
        ``disable_reason`` explains why a non-zero or ``"auto"`` setting was disabled.
    """
    if configured_reserve != "auto":
        explicit = float(configured_reserve)
        if explicit <= 0.0:
            return 0.0, None, None
        if is_draft or lock_step_disk_io:
            return 0.0, None, "lock-step ranks or draft manager"
        if host_quota_bytes <= 0:
            return 0.0, None, "the host tier has quota 0"
        return explicit, None, None

    if is_draft or lock_step_disk_io:
        return 0.0, None, "lock-step ranks or draft manager"
    if host_quota_bytes <= 0:
        return 0.0, None, "the host tier has quota 0"
    if disk_io_threads <= 0:
        return 0.0, None, "disk_io_threads is 0"
    if has_static_disk_onboard_override():
        return 0.0, None, "a static TLLM_KV_ONBOARD_* environment override is set"

    params = compute_initial_disk_reserve_params(
        host_quota_bytes=host_quota_bytes,
        max_num_tokens=max_num_tokens,
        bytes_per_token=bytes_per_token,
        disk_prefetch_num_reqs=disk_prefetch_num_reqs if enable_block_reuse else 0,
        write_through=write_through,
    )
    return params.reserve_fraction, params, None


def should_use_host_headroom_gate(
    calib_params: InitialDiskReserveParams | None,
    *,
    write_through: bool,
    lock_step_disk_io: bool,
    explicit_byte_budget: int | None,
) -> bool:
    """Return whether the real host headroom gate applies to context disk onboarding.

    Args:
        calib_params: Active auto-calibration parameters, or ``None`` when not auto-calibrated.
        write_through: Whether disk write-through is enabled (clean pages evict without disk
            writes, so write-through disables the headroom gate).
        lock_step_disk_io: Whether ranks execute in lock step.
        explicit_byte_budget: Explicit byte-budget override if configured, otherwise ``None``.
    """
    if calib_params is None or write_through or calib_params.evict_floor_fraction <= 0.0:
        return False
    if lock_step_disk_io or explicit_byte_budget is not None:
        return False
    return not has_static_disk_onboard_override()
