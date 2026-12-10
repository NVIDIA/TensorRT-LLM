# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Decide when a warmed resource group should switch between two measured profiles."""

import asyncio
import time
from collections.abc import Callable, Sequence
from typing import Any
from uuid import uuid4

import aiohttp
from fastapi import Depends, FastAPI, HTTPException
from pydantic import ConfigDict, Field, model_validator

from tensorrt_llm.llmapi.utils import StrictBaseModel

from .switch_transaction import SwitchConflict, SwitchPlan, SwitchTransactionCoordinator


class TopologyPolicyConfig(StrictBaseModel):
    """One resource group's policy in the deployment topology file's policy mapping.

    Supply template names in each profile, measure high_concurrency at the
    workload's throughput crossover and set the latency objectives in seconds.
    KV capacities are the effective usable tokens across the whole profile.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    latency_templates: tuple[str, ...] = Field(min_length=1)
    throughput_templates: tuple[str, ...] = Field(min_length=1)
    latency_kv_capacity: int = Field(gt=0)
    throughput_kv_capacity: int = Field(gt=0)
    high_concurrency: int = Field(gt=0)
    ttft_slo_s: float = Field(gt=0)
    itl_slo_s: float = Field(gt=0)
    hysteresis: float = Field(default=0.4, gt=0, lt=1)
    kv_high_watermark: float = Field(default=0.8, gt=0, le=1)
    sustain_s: float = Field(default=45, gt=0)
    cooldown_s: float = Field(default=240, gt=0)
    max_sample_gap_s: float = Field(default=10, gt=0)
    drain_budget_s: float = Field(default=30, ge=0)

    @model_validator(mode="after")
    def _check_profiles(self) -> "TopologyPolicyConfig":
        templates = self.latency_templates + self.throughput_templates
        if len(set(templates)) != len(templates) or any(not name.strip() for name in templates):
            raise ValueError("Template names must be nonempty and unique across both profiles")
        if self.max_sample_gap_s > self.sustain_s:
            raise ValueError("max_sample_gap_s must be at most sustain_s")
        return self


class TopologyLoadSnapshot(StrictBaseModel):
    """Measurements for one group, taken at a single UTC Unix timestamp.

    Count running and queued requests once across source instances. Latencies
    are windowed P90s in seconds. remaining_capacity is the number of additional
    concurrent requests the healthy, role-compatible base can accept while the
    entire source group is unavailable. estimated_drain_s includes its longest
    outstanding request.
    """

    model_config = ConfigDict(strict=True, frozen=True, allow_inf_nan=False)
    revision: int = Field(ge=0)
    observed_at: float = Field(ge=0)
    running_requests: int = Field(ge=0)
    queued_requests: int = Field(ge=0)
    p90_ttft_s: float | None = Field(ge=0)
    p90_itl_s: float | None = Field(ge=0)
    kv_utilization: float = Field(ge=0, le=1)
    estimated_drain_s: float = Field(ge=0)
    remaining_capacity: int = Field(ge=0)

    @model_validator(mode="after")
    def _check_latency(self) -> "TopologyLoadSnapshot":
        if (self.running_requests or self.queued_requests) and (
            self.p90_ttft_s is None or self.p90_itl_s is None
        ):
            raise ValueError("A busy group requires observations for both latency objectives")
        return self


class TopologyAutoscaler:
    """Track continuous demand on one published group revision."""

    def __init__(self, group: str, config: TopologyPolicyConfig) -> None:
        self.group = group
        self.config = config
        self._revision = -1
        self._last_observed_at = float("-inf")
        self._candidate: tuple[str, ...] | None = None
        self._since = 0.0

    def _target(self, active: Sequence[str], load: TopologyLoadSnapshot) -> tuple[str, ...] | None:
        config = self.config
        concurrency = load.running_requests + load.queued_requests
        if load.estimated_drain_s > config.drain_budget_s or load.remaining_capacity < concurrency:
            return None

        low_concurrency = config.high_concurrency * (1 - config.hysteresis)
        latency_pressure = (
            load.p90_ttft_s is not None and load.p90_ttft_s > config.ttft_slo_s
        ) or (load.p90_itl_s is not None and load.p90_itl_s > config.itl_slo_s)
        kv_ceiling = config.kv_high_watermark
        if set(active) == set(config.latency_templates):
            # A larger effective KV pool can relieve memory pressure even at low concurrency.
            kv_pressure = (
                load.kv_utilization >= config.kv_high_watermark
                and config.throughput_kv_capacity > config.latency_kv_capacity
            )
            if not (
                concurrency >= config.high_concurrency
                or kv_pressure
                or (concurrency > low_concurrency and load.queued_requests and latency_pressure)
            ):
                return None
            target = config.throughput_templates
            capacity_ratio = config.latency_kv_capacity / config.throughput_kv_capacity
        elif set(active) == set(config.throughput_templates):
            if concurrency > low_concurrency or load.queued_requests:
                return None
            kv_ceiling *= 1 - config.hysteresis
            target = config.latency_templates
            capacity_ratio = config.throughput_kv_capacity / config.latency_kv_capacity
        else:
            return None

        if load.kv_utilization * capacity_ratio >= kv_ceiling:
            return None
        return target

    def observe(
        self,
        load: TopologyLoadSnapshot,
        *,
        now: float,
        revision: int,
        active: Sequence[str],
        phase: str,
        committed_at: float,
    ) -> SwitchPlan | None:
        """Return a plan only after consecutive fresh samples satisfy all switch criteria."""
        if revision < self._revision:
            return None
        if revision != self._revision:
            self._candidate = None
            self._last_observed_at = float("-inf")
            self._revision = revision
        if phase not in SwitchTransactionCoordinator.terminal:
            self._candidate = None
            return None
        if (
            load.revision != revision
            or load.observed_at <= self._last_observed_at
            or not 0 <= now - load.observed_at <= self.config.max_sample_gap_s
        ):
            return None

        if load.observed_at - self._last_observed_at > self.config.max_sample_gap_s:
            self._candidate = None
        self._last_observed_at = load.observed_at
        target = self._target(active, load)
        if committed_at > 0 and load.observed_at < committed_at + self.config.cooldown_s:
            target = None
        if target != self._candidate:
            self._since = load.observed_at
            self._candidate = target
        if target is None or load.observed_at - self._since < self.config.sustain_s:
            return None

        self._candidate = None
        return SwitchPlan(
            group=self.group,
            expected_revision=revision,
            operation_id=str(uuid4()),
            sources=tuple(active),
            targets=target,
        )


def mount_policy_routes(
    app: FastAPI,
    transactions: SwitchTransactionCoordinator,
    authenticate: Callable[..., Any],
) -> None:
    """Feed an opt-in group's policy from authenticated monitoring snapshots."""
    policies = {}
    for name, raw in transactions.policy_config.items():
        config = TopologyPolicyConfig.model_validate(raw)
        if name not in transactions.groups:
            raise ValueError(f"Unknown topology policy group {name}")
        group = transactions.groups[name]
        if group.devices(config.latency_templates) != group.devices(config.throughput_templates):
            raise ValueError(f"Topology policy profiles in {name} must cover the same GPUs")
        policies[name] = TopologyAutoscaler(name, config)
    if not policies:
        return

    lock = asyncio.Lock()

    @app.post("/topology/{group}/observe", dependencies=[Depends(authenticate)])
    async def observe(group: str, load: TopologyLoadSnapshot) -> dict:
        if group not in policies:
            raise HTTPException(404, "No topology policy for this group")
        try:
            state = await transactions.status(group)
            plan = policies[group].observe(
                load,
                now=time.time(),
                revision=state["revision"],
                active=state["active"],
                phase=state["phase"],
                committed_at=state["committed_at"],
            )
            if plan is None:
                return {"switch_requested": False}
            # Groups can rely on the same spare capacity. A previously submitted plan
            # can still own a group while its supervisor measures the released HBM.
            if lock.locked():
                raise SwitchConflict("An automatic switch is in progress")
            async with lock:
                for name in transactions.groups:
                    other = await transactions.status(name)
                    if other["phase"] not in transactions.terminal or other["launch"]:
                        raise SwitchConflict(f"Group {name} has an unfinished operation")
                if time.time() - load.observed_at > policies[group].config.max_sample_gap_s:
                    raise SwitchConflict("Capacity measurement expired before switch submission")
                result = await transactions.switch(plan)
                return {
                    "switch_requested": True,
                    "operation_id": plan.operation_id,
                    "phase": result["phase"],
                }
        except (aiohttp.ClientError, TimeoutError) as exc:
            raise HTTPException(503, str(exc)) from exc
        except SwitchConflict as exc:
            raise HTTPException(409, str(exc)) from exc
