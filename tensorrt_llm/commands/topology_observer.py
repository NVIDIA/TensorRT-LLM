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

"""Poll a serving fleet and submit signed load observations for one switchable group."""

import argparse
import asyncio
import json
import logging
import math
import os
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import NamedTuple
from urllib.parse import quote

import aiohttp
from pydantic import ConfigDict, Field, PositiveInt

from tensorrt_llm.commands.standby_launch import (
    Control,
    LaunchReport,
    confirm_capacity,
    load_topology,
)
from tensorrt_llm.llmapi.utils import StrictBaseModel
from tensorrt_llm.metrics.perf import kv_cache_utilization
from tensorrt_llm.serve.switch_transaction import ResourceGroup, SwitchTransactionCoordinator
from tensorrt_llm.serve.topology_autoscaler import TopologyLoadSnapshot

logger = logging.getLogger(__name__)


class WorkerLimits(StrictBaseModel):
    model_config = ConfigDict(frozen=True)
    dp_ranks: PositiveInt
    slots_per_rank: PositiveInt
    kv_blocks_per_request: PositiveInt


class ObserverConfig(StrictBaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    members: dict[str, WorkerLimits] = Field(min_length=1)
    base: dict[str, WorkerLimits] = Field(min_length=1)
    max_output_tokens: PositiveInt
    frontend_job: str = Field(min_length=1)
    latency_window_s: PositiveInt = 60
    scrape_max_age_s: PositiveInt = 10


class WorkerSample(NamedTuple):
    time: float
    running: int
    queued: int
    kv_utilization: float
    spare_slots: int
    waves: int


def worker_sample(
    rows: list[dict], limits: WorkerLimits, now: float, max_age: float
) -> WorkerSample:
    """Read one complete, fresh iteration. The native worker timestamp is in local wall time (UTC in deployment)."""
    ranks = {}
    for row in reversed(rows):
        if row["iter"] != rows[-1]["iter"]:
            break
        rank = row.get("attentionDpRank", 0)
        if not 0 <= rank < limits.dp_ranks or rank in ranks:
            raise ValueError("Unexpected or duplicate attention DP rank in worker metrics")
        ranks[rank] = row
    if len(ranks) != limits.dp_ranks:
        raise ValueError("Worker metrics lack a complete attention DP iteration")

    times, utilizations = [], []
    running = queued = spare = waves = 0
    for row in ranks.values():
        timestamp = (
            datetime.strptime(row["timestamp"], "%m-%d-%Y %H:%M:%S.%f")
            .replace(tzinfo=timezone.utc)
            .timestamp()
        )
        if not 0 <= now - timestamp <= max_age:
            raise ValueError("Worker metrics are stale or clocks are skewed")
        times.append(timestamp)
        stats = row["inflightBatchingStats"]
        active = stats["numScheduledRequests"] + stats["numPausedRequests"]
        waiting = row["numQueuedRequests"]
        kv = row["kvCacheStats"]
        util = kv_cache_utilization(kv)
        if active < 0 or waiting < 0 or util is None or not 0 <= util <= 1:
            raise ValueError("Worker occupancy is invalid")
        utilizations.append(util)
        # Reserve future KV growth for every resident or waiting request.
        free = (
            kv["maxNumBlocks"] - kv["usedNumBlocks"]
            if "usedNumBlocks" in kv
            else kv["freeNumBlocks"]
        )
        spare += max(
            0, min(limits.slots_per_rank, free // limits.kv_blocks_per_request) - active - waiting
        )
        running += active
        queued += waiting
        waves = max(waves, math.ceil((active + waiting) / limits.slots_per_rank))
    return WorkerSample(min(times), running, queued, max(utilizations), spare, waves)


async def read_worker(
    session: aiohttp.ClientSession, address: str, limits: WorkerLimits, age: float
) -> WorkerSample:
    async with session.get(f"http://{address}/metrics", allow_redirects=False) as response:
        response.raise_for_status()
        rows = await response.json()
    return worker_sample(rows, limits, time.time(), age)


async def latency(
    session: aiohttp.ClientSession, prometheus: str, config: ObserverConfig, name: str
) -> float:
    series = f"gen_{name}_seconds_bucket{{job={json.dumps(config.frontend_job)}}}"
    recent = f"(time() - timestamp({series}) < {config.scrape_max_age_s})"
    query = f"histogram_quantile(0.90, sum by(le) (rate({series}[{config.latency_window_s}s]) and {recent}))"
    async with session.get(
        prometheus.rstrip("/") + "/api/v1/query", params={"query": query}
    ) as response:
        response.raise_for_status()
        data = await response.json()
    if data["status"] != "success" or len(data["data"]["result"]) != 1:
        raise ValueError(f"Missing {name} observations")
    timestamp, value = data["data"]["result"][0]["value"]
    value = float(value)
    if (
        not math.isfinite(value)
        or value <= 0
        or not 0 <= time.time() - timestamp <= config.scrape_max_age_s
    ):
        raise ValueError(f"Stale or empty {name} observations")
    return value


async def tick(
    control: Control,
    group: str,
    topology: ResourceGroup,
    config: ObserverConfig,
    prometheus: str,
    allocation: LaunchReport | None,
) -> None:
    state = await control.call("/switch/status/" + quote(group, safe=""))
    if state["phase"] == "CHECK_CAPACITY" and allocation is not None:
        await confirm_capacity(control, group, state, allocation)
        return
    if (
        state["phase"] not in SwitchTransactionCoordinator.terminal
        or state["launch"]
        or not state["active"]
    ):
        return
    active = [topology.templates[name] for name in state["active"]]
    roles = {template.role for template in active}
    if len(roles) != 1:
        raise ValueError("Automatic monitoring requires a single active serving role")
    cluster = await control.call("/cluster_info")
    routes = set(cluster["server_lists"][roles.pop()])
    if not cluster["is_ready"] or any(template.address not in routes for template in active):
        raise ValueError("Active topology is missing from the ready coordinator")
    base = set(config.base) & routes
    if not base:
        raise ValueError("No routed base of the active role remains during a switch")
    age = config.scrape_max_age_s
    samples = await asyncio.gather(
        *(
            read_worker(
                control.session, topology.templates[name].address, config.members[name], age
            )
            for name in state["active"]
        ),
        *(read_worker(control.session, addr, config.base[addr], age) for addr in base),
    )
    sources = samples[: len(active)]
    waves = max(s.waves for s in sources)
    ttft = itl = None
    drain = 0.0
    if waves:
        ttft, itl = await asyncio.gather(
            latency(control.session, prometheus, config, "first_token_latency"),
            latency(control.session, prometheus, config, "per_token_latency"),
        )
        drain = waves * (ttft + config.max_output_tokens * itl)
    snapshot = TopologyLoadSnapshot(
        revision=state["revision"],
        observed_at=min(s.time for s in samples),
        running_requests=sum(s.running for s in sources),
        queued_requests=sum(s.queued for s in sources),
        p90_ttft_s=ttft,
        p90_itl_s=itl,
        kv_utilization=max(s.kv_utilization for s in sources),
        estimated_drain_s=drain,
        remaining_capacity=sum(s.spare_slots for s in samples[len(active) :]),
    )
    result = await control.call(
        "/topology/" + quote(group, safe="") + "/observe",
        snapshot.model_dump(),
        timeout=topology.timeout_seconds + 10,
    )
    if result["switch_requested"]:
        logger.info("Switch %s entered %s", result["operation_id"], result["phase"])


async def run(args: argparse.Namespace) -> None:
    manifest = args.topology
    if args.group not in manifest.groups or args.group not in manifest.policy:
        raise ValueError(f"Observer requires a group and policy for {args.group!r} in --topology")
    topology = manifest.groups[args.group]
    config = ObserverConfig.model_validate_json(args.config.read_bytes())
    if config.members.keys() != topology.templates.keys():
        raise ValueError("Observer members must match the group's templates")
    managed = {t.address for g in manifest.groups.values() for t in g.templates.values()}
    if managed.intersection(config.base):
        raise ValueError("Every base address must be permanently available outside managed groups")
    if not 0 < args.interval < manifest.policy[args.group].max_sample_gap_s:
        raise ValueError(
            "Polling interval must be positive and shorter than the policy's maximum sample gap"
        )
    report = (
        LaunchReport.model_validate_json(args.capacity_report.read_bytes())
        if args.capacity_report
        else None
    )
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=config.scrape_max_age_s)
    ) as session:
        control = Control(session, args.coordinator, os.environ["TRTLLM_RUNTIME_CONTROL_API_KEY"])
        while True:
            started = time.monotonic()
            try:
                await tick(control, args.group, topology, config, args.prometheus, report)
            except (
                aiohttp.ClientError,
                TimeoutError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as error:
                if args.once:
                    raise
                logger.warning("Could not evaluate %s: %s", args.group, error)
            if args.once:
                return
            await asyncio.sleep(max(0, args.interval - (time.monotonic() - started)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinator", required=True)
    parser.add_argument("--prometheus", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument(
        "--topology", required=True, type=partial(load_topology, observer=True), metavar="YAML"
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--capacity-report", type=Path, help="Confirm post-park HBM using the supervisor allocation"
    )
    parser.add_argument("--interval", type=float, default=3)
    parser.add_argument("--once", action="store_true")
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
