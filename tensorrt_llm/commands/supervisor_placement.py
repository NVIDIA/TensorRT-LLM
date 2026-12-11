# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Discover assigned GPUs and place supervised worker profiles on them."""

import json
import os
import sys
from collections.abc import Iterator
from functools import cache
from math import gcd
from pathlib import Path

import yaml

from tensorrt_llm.commands.standby_launch import _capture
from tensorrt_llm.llmapi.llm_args import _ParallelConfig

NodeGPUs = dict[str, list[str]]
Placement = dict[str, dict[str, NodeGPUs]]
Groups = dict[str, list[dict[str, int]]]

# CUDA resolves numeric ordinals, UUID masks, container visibility and device ordering.
# Comparing its result to NVML's physical UUIDs excludes MIG slices from whole-GPU budgets.
_GPU_PROBE = """
import json, os, socket, subprocess, torch
devices = ["GPU-" + str(torch.cuda.get_device_properties(i).uuid)
           for i in range(torch.cuda.device_count())]
if devices:
    physical = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).splitlines()
    if not set(devices) <= set(physical):
        raise RuntimeError("Warm switching requires whole physical GPUs")
print(json.dumps([os.environ.get("SLURMD_NODENAME", socket.gethostname()), devices]))
"""


async def discover_allocation() -> NodeGPUs:
    """Read the actual CUDA-visible devices on each node of this allocation."""
    listing = os.environ.get("SLURM_JOB_NODELIST")
    probe = [sys.executable, "-c", _GPU_PROBE]
    hosts = []
    if os.environ.get("SLURM_JOB_ID"):
        if not listing:
            raise ValueError("The Slurm allocation has no SLURM_JOB_NODELIST")
        hosts = (await _capture(["scontrol", "show", "hostnames", listing])).decode().splitlines()
        if not hosts or len(set(hosts)) != len(hosts):
            raise ValueError("Invalid Slurm allocation node list")
        probe = [
            "srun",
            "--overlap",
            "--mpi=none",
            "--gpu-bind=none",
            "--ntasks-per-node=1",
            f"--nodes={len(hosts)}",
            f"--ntasks={len(hosts)}",
            f"--nodelist={listing}",
            "python3",
            "-c",
            _GPU_PROBE,
        ]
    data = await _capture(probe, timeout=300 if hosts else 20)
    reports = [json.loads(line) for line in data.splitlines()]
    devices = dict(reports)
    if len(devices) != len(reports) or (hosts and set(devices) != set(hosts)):
        raise RuntimeError("Incomplete or duplicate GPU discovery reports from allocated nodes")
    result = {host: devices[host] for host in hosts or devices if devices[host]}
    _check_allocation(result)
    return result


def _check_allocation(allocation: NodeGPUs) -> None:
    devices = [gpu for node in allocation.values() for gpu in node]
    if not devices:
        raise ValueError("No CUDA-visible GPUs in the supervisor allocation")
    if len(set(devices)) != len(devices):
        raise ValueError("Duplicate physical GPU UUID in the supervisor allocation")


def worker_world_size(config: Path) -> int:
    """Read the ordinary serve YAML's TP, PP and CP axes; MoE and attention DP reuse them."""
    with config.open() as stream:
        args = yaml.safe_load(stream)
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ValueError(f"Expected a worker configuration mapping in {config}")
    parallel = _ParallelConfig(
        tp_size=args.get("tensor_parallel_size", 1),
        pp_size=args.get("pipeline_parallel_size", 1),
        cp_size=args.get("context_parallel_size", 1),
    )
    if min(parallel.tp_size, parallel.pp_size, parallel.cp_size) < 1:
        raise ValueError(f"Parallel sizes must be positive in {config}")
    return parallel.world_size


def _candidate_nodes(
    capacities: tuple[int, ...], count: int, width: int
) -> Iterator[tuple[int, ...]]:
    # Nodes with the same free capacity are interchangeable for all remaining groups.
    # Explore counts from each capacity class once, even on a large uniform allocation.
    by_capacity: dict[int, list[int]] = {}
    for node, free in enumerate(capacities):
        if free >= width:
            by_capacity.setdefault(free, []).append(node)
    buckets = [by_capacity[k] for k in sorted(by_capacity, reverse=True)]

    def choose(index: int, left: int) -> Iterator[tuple[int, ...]]:
        if left == 0:
            yield ()
        elif index < len(buckets):
            nodes = buckets[index]
            for take in range(min(left, len(nodes)), -1, -1):
                for tail in choose(index + 1, left - take):
                    yield (*nodes[:take], *tail)

    yield from choose(0, count)


def _group_allocations(
    allocation: NodeGPUs, shapes: dict[str, tuple[int, int]]
) -> dict[str, NodeGPUs]:
    """Reserve each rectangle of node/GPU slots before placing replicas within it."""
    hosts = list(allocation)
    groups = sorted(shapes, key=lambda name: shapes[name][::-1], reverse=True)

    @cache
    def select(index: int, capacities: tuple[int, ...]) -> tuple[tuple[int, ...], ...] | None:
        if index == len(groups):
            return ()
        count, width = shapes[groups[index]]
        for indices in _candidate_nodes(capacities, count, width):
            remaining = list(capacities)
            for i in indices:
                remaining[i] -= width
            tail = select(index + 1, tuple(remaining))
            if tail is not None:
                return (tuple(sorted(indices)), *tail)
        return None

    choices = select(0, tuple(len(devices) for devices in allocation.values()))
    if choices is None:
        raise ValueError("No disjoint node/GPU placement fits the declared group allocations")
    offsets = dict.fromkeys(hosts, 0)
    result = {}
    for group, indices in zip(groups, choices, strict=True):
        width = shapes[group][1]
        result[group] = {}
        for i in indices:
            node = hosts[i]
            start = offsets[node]
            result[group][node] = allocation[node][start : start + width]
            offsets[node] += width
    return result


def _place_profile(nodes: NodeGPUs, profile: dict[str, int]) -> dict[str, NodeGPUs]:
    """Divide the same group rectangle into equally sized MPI worlds, keeping ranks local."""
    width = len(next(iter(nodes.values())))
    ranks = next(iter(profile.values()))
    # Largest common divisor gives each replica as few nodes as possible while
    # keeping the same local world size on all participating nodes, including
    # non-divisible shapes such as two six-rank replicas on three four-GPU nodes.
    local_ranks = gcd(width, ranks)
    nodes_per_replica = ranks // local_ranks
    hosts = list(nodes)
    names = iter(profile)
    result = {}
    for start in range(0, len(hosts), nodes_per_replica):
        for offset in range(0, width, local_ranks):
            result[next(names)] = {
                host: nodes[host][offset : offset + local_ranks]
                for host in hosts[start : start + nodes_per_replica]
            }
    return result


def _check_retained(
    allocation: NodeGPUs,
    groups: Groups,
    group_shapes: dict[str, tuple[int, int]],
    retained: Placement,
) -> None:
    if groups.keys() != retained.keys():
        raise ValueError("Retained placement does not match the declared groups")
    prior_groups: set[str] = set()
    for group, profiles in groups.items():
        if set(retained[group]) != {name for profile in profiles for name in profile}:
            raise ValueError(f"Retained placement does not match the declared replicas of {group}")
        count, width = group_shapes[group]
        group_gpus: set[str] = set()
        for profile in profiles:
            profile_gpus: set[str] = set()
            by_host: dict[str, int] = {}
            for name, size in profile.items():
                layout = retained[group][name]
                gpus = [gpu for devices in layout.values() for gpu in devices]
                if (
                    len(gpus) != size
                    or len(set(gpus)) != size
                    or profile_gpus.intersection(gpus)
                    or len(set(map(len, layout.values()))) != 1
                    or any(
                        set(devices) - set(allocation.get(host, ()))
                        for host, devices in layout.items()
                    )
                ):
                    raise ValueError(f"Invalid retained placement for {group}/{name}")
                profile_gpus.update(gpus)
                for host, devices in layout.items():
                    by_host[host] = by_host.get(host, 0) + len(devices)
            if (
                len(by_host) != count
                or set(by_host.values()) != {width}
                or (group_gpus and profile_gpus != group_gpus)
            ):
                raise ValueError(
                    f"Retained profiles must cover the same node/GPU allocation in {group}"
                )
            group_gpus = profile_gpus
        if prior_groups.intersection(group_gpus):
            raise ValueError(f"Retained allocation of {group} overlaps another group")
        prior_groups.update(group_gpus)


def plan_placements(
    allocation: NodeGPUs,
    groups: Groups,
    retained: Placement | None = None,
    *,
    group_shapes: dict[str, tuple[int, int]],
) -> Placement:
    """Assign every profile to all GPUs in its group, preserving the exact rank order on restart."""
    _check_allocation(allocation)
    if not groups or groups.keys() != group_shapes.keys():
        raise ValueError("Every group requires a node/GPU allocation")
    total = 0
    for group, profiles in groups.items():
        count, width = group_shapes[group]
        if count <= 0 or width <= 0 or not profiles:
            raise ValueError(f"Invalid allocation or missing profiles for {group}")
        total += count * width
        members = set()
        for profile in profiles:
            if len(set(profile.values())) != 1 or sum(profile.values()) != count * width:
                raise ValueError(
                    f"Each profile's equal-sized replicas must cover all {count * width} GPUs in {group}"
                )
            if members.intersection(profile):
                raise ValueError(
                    f"Replicas must have distinct identities across profiles of {group}"
                )
            members.update(profile)
    if total > sum(map(len, allocation.values())):
        raise ValueError(f"The declared groups require {total} allocated GPUs")
    if retained is not None:
        _check_retained(allocation, groups, group_shapes, retained)
        return retained
    assigned = _group_allocations(allocation, group_shapes)
    result: Placement = {group: {} for group in groups}
    for group, profiles in groups.items():
        for profile in profiles:
            result[group].update(_place_profile(assigned[group], profile))
    return result


def worker_command(model: str, config: Path, nodes: NodeGPUs, port: int, *, role: str) -> list[str]:
    """Build the native HTTP worker invocation consumed by the fenced standby launcher."""
    widths = set(map(len, nodes.values()))
    if len(widths) != 1 or 0 in widths or role not in {"context", "generation"}:
        raise ValueError("Worker requires a serving role and an even per-node MPI rank layout")
    width = widths.pop()
    worker = [
        "trtllm-serve",
        model,
        "--config",
        str(config.resolve()),
        "--host",
        next(iter(nodes)),
        "--port",
        str(port),
        "--server_role",
        role.upper(),
        "--enable_sleep_mode",
        "--gpus_per_node",
        str(width),
    ]
    if not os.environ.get("SLURM_JOB_ID"):
        if len(nodes) != 1:
            raise ValueError("A multi-node worker requires a Slurm allocation")
        return worker
    return [
        "srun",
        "--overlap",
        "--mpi=pmix",
        "--gpu-bind=none",
        "--distribution=block:block",
        "--kill-on-bad-exit=1",
        f"--nodes={len(nodes)}",
        f"--ntasks={width * len(nodes)}",
        f"--ntasks-per-node={width}",
        f"--nodelist={','.join(nodes)}",
        "{rank_exec}",
        "env",
        f"TRTLLM_DISAGG_ROLE={role}",
        "trtllm-llmapi-launch",
        *worker,
    ]
