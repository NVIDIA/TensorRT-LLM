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
"""Launch all profiles and replicas of a TensorRT-LLM fleet on its GPU allocation."""

import argparse
import asyncio
import os
import signal
import sys
from functools import partial
from pathlib import Path

import aiohttp
import yaml

from tensorrt_llm.commands.standby_capacity import CapacitySupervisor
from tensorrt_llm.commands.standby_launch import (
    Control,
    ControlError,
    MemberLaunch,
    Node,
    SupervisorTopology,
    supervise,
)
from tensorrt_llm.commands.supervisor_config import FleetConfig
from tensorrt_llm.commands.supervisor_control import worker_control
from tensorrt_llm.commands.supervisor_placement import (
    discover_allocation,
    plan_placements,
    worker_command,
    worker_world_size,
)
from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType
from tensorrt_llm.serve.switch_transaction import ResourceGroup, Template


def _retained_placement(
    topology: dict,
    allocation: dict[str, list[str]],
) -> dict[str, dict[str, dict[str, list[str]]]]:
    hosts = {gpu: host for host, gpus in allocation.items() for gpu in gpus}
    placements = {}
    for group, definition in topology["groups"].items():
        placements[group] = {}
        for name, template in definition["templates"].items():
            nodes: dict[str, list[str]] = {}
            for gpu in template.get("gpu_uuids") or template["cold_bytes"]:
                if gpu not in hosts:
                    raise ValueError(
                        f"Registered instance {name!r} needs GPU {gpu!r} outside the current allocation"
                    )
                nodes.setdefault(hosts[gpu], []).append(gpu)
            host = template["address"].rsplit(":", 1)[0]
            if host not in nodes:
                raise ValueError(
                    f"Registered instance {name!r} needs its original frontend host {host!r}"
                )
            placements[group][name] = {host: nodes.pop(host), **nodes}
    return placements


async def run(model: str, config: Path, coordinator: Control) -> None:
    fleet = FleetConfig.model_validate(yaml.safe_load(config.read_text(encoding="utf-8")))
    port = 8100
    workers = {}
    groups = {}
    shapes = {}
    for group in fleet.instances:
        shapes[group.name] = group.node_num, group.gpu_per_node
        groups[group.name] = []
        for profile in group.group:
            path = (config.parent / profile.config).resolve(strict=True)
            size = worker_world_size(path)
            if profile.replicas * size != group.gpu_num:
                raise ValueError(
                    f"{group.name}/{profile.name}: {profile.replicas} replicas × {size} ranks "
                    f"must cover the group's {group.gpu_num} GPUs"
                )
            if port + profile.replicas - 1 > 65535:
                raise ValueError("Fleet exceeds the available worker port range")
            members = {}
            for name in profile.members():
                members[name] = size
                workers[group.name, name] = (profile.role, path, port)
                port += 1
            groups[group.name].append(members)
    allocation = await discover_allocation()
    try:
        registered = await coordinator.call("/switch/topology")
    except ControlError as exc:
        if exc.status != 404:
            raise
        registered = None
    retained = _retained_placement(registered, allocation) if registered is not None else None
    placement = plan_placements(allocation, groups, retained, group_shapes=shapes)
    tags = tuple(tag.value for tag in ExecutorMemoryType if not tag.value.startswith("_no_capture"))
    definitions = {}
    launches = {}
    watchers = {}
    for group in fleet.instances:
        templates = {}
        launches[group.name] = {}
        devices: dict[str, list[str]] = {}
        for name, nodes in placement[group.name].items():
            role, path, port = workers[group.name, name]
            host = next(iter(nodes))
            if registered is not None:
                address = registered["groups"][group.name]["templates"][name]["address"]
                port = int(address.rsplit(":", 1)[1])
            uuids = tuple(gpu for gpus in nodes.values() for gpu in gpus)
            templates[name] = Template(
                address=f"{host}:{port}", role=role, gpu_uuids=uuids, parked_tags=tags
            )
            launches[group.name][name] = MemberLaunch(
                command=worker_command(model, path, nodes, port, role=role),
                nodes={key: Node(gpu_uuids=gpus) for key, gpus in nodes.items()},
            )
            for key, gpus in nodes.items():
                devices[key] = list(dict.fromkeys([*devices.get(key, ()), *gpus]))
        profiles = {profile.name: profile.members() for profile in group.group}
        definitions[group.name] = ResourceGroup(
            templates=templates, reserve_bytes=0, primary=profiles[group.primary], profiles=profiles
        )
        if len(profiles) > 1:
            watcher = CapacitySupervisor(coordinator, group.name, devices)
            watchers[group.name] = partial(watcher.run, asyncio.Event())
    addresses = (
        {group.get("supervisor_address") for group in registered["groups"].values()}
        if registered
        else set()
    )
    if len(addresses) > 1:
        raise ValueError("Registered groups refer to different supervisor addresses")
    async with worker_control(
        definitions, coordinator.key, coordinator.url, address=next(iter(addresses), None)
    ) as address:
        topology = SupervisorTopology(
            groups={
                name: definition.model_copy(update={"supervisor_address": address})
                for name, definition in definitions.items()
            },
            launch=launches,
        )
        await supervise(coordinator, topology, 1800, on_group_ready=watchers)


async def _run(args: argparse.Namespace) -> None:
    key = os.environ.get("TRTLLM_RUNTIME_CONTROL_API_KEY")
    if not key:
        raise ValueError("Set TRTLLM_RUNTIME_CONTROL_API_KEY for the coordinator and workers")
    async with aiohttp.ClientSession() as session:
        await run(args.model, args.config, Control(session, args.coordinator, key))


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "switch":
        from tensorrt_llm.commands.supervisor_switch import main as switch_instances

        switch_instances(argv[1:])
        return
    parser = argparse.ArgumentParser(
        prog="trtllm-supervisor",
        description=__doc__,
        epilog="Use trtllm-supervisor switch --help to request a group profile.",
    )
    parser.add_argument("model", metavar="MODEL", help="checkpoint path or Hugging Face model ID")
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        metavar="YAML",
        help="fleet group and profile configuration",
    )
    parser.add_argument(
        "--coordinator", default="http://127.0.0.1:7999", help="coordinator management URL"
    )
    args = parser.parse_args(argv)
    try:
        asyncio.run(_run(args))
    except asyncio.CancelledError:
        raise SystemExit(128 + signal.SIGTERM) from None
    except (OSError, ValueError, yaml.YAMLError, ControlError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
