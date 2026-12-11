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
"""Launch a fleet or switch a resident group to another profile."""

import argparse
import asyncio
import base64
import builtins
import ctypes
import inspect
import json
import os
import re
import signal
import socket
import sys
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from functools import cache
from math import gcd
from pathlib import Path
from typing import Annotated, Literal, Self
from urllib.parse import quote, urlsplit

import aiohttp
import msgpack
import yaml
from aiohttp import web
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tensorrt_llm.executor.standby import STANDBY_ACTIONS
from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType, _ParallelConfig
from tensorrt_llm.llmapi.utils import StrictBaseModel
from tensorrt_llm.serve.runtime_control_auth import (
    RuntimeControlReplayCache,
    build_runtime_control_auth_headers,
    validate_runtime_control_request,
)
from tensorrt_llm.serve.switch_transaction import (
    InstanceClient,
    InstanceControlError,
    ResourceGroup,
    SwitchTopology,
    Template,
)

_Name = Annotated[str, Field(min_length=1, pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")]
_Count = Annotated[int, Field(gt=0, strict=True)]


class FleetProfile(StrictBaseModel):
    """A set of independent replicas activated together on a group's allocation."""

    name: _Name = Field(description="Profile name within this group.")
    role: Literal["context", "generation"] = Field(description="Disaggregated serving role.")
    replicas: _Count = Field(description="Number of independent worker jobs in this profile.")
    config: Path = Field(description="Ordinary trtllm-serve YAML, relative to the fleet file.")

    def members(self) -> tuple[str, ...]:
        return tuple(f"{self.name}-{index}" for index in range(self.replicas))


class FleetGroup(StrictBaseModel):
    """Alternative profiles that share the same physical GPU set."""

    name: _Name = Field(description="Unique group name for operator switch requests.")
    node_num: _Count = Field(description="Number of nodes used by this group.")
    gpu_per_node: _Count = Field(description="Physical GPUs assigned per node.")
    gpu_num: _Count = Field(description="Total GPUs in each profile of the group.")
    primary: _Name = Field(description="Profile that receives traffic at startup.")
    group: list[FleetProfile] = Field(
        min_length=1, description="Mutually exclusive worker profiles."
    )

    @model_validator(mode="after")
    def _validate_group(self) -> Self:
        if self.node_num * self.gpu_per_node != self.gpu_num:
            raise ValueError(f"{self.name}: gpu_num must equal node_num × gpu_per_node")
        profiles = {profile.name for profile in self.group}
        if len(profiles) != len(self.group):
            raise ValueError(f"{self.name}: profile names must be unique within the group")
        if self.primary not in profiles:
            raise ValueError(f"{self.name}: primary must name a profile in this group")
        return self


class FleetConfig(StrictBaseModel):
    """All GPU allocations managed by one trtllm-supervisor process."""

    instances: list[FleetGroup] = Field(min_length=1, description="Worker groups in this fleet.")

    @model_validator(mode="after")
    def _validate_names(self) -> Self:
        if len({group.name for group in self.instances}) != len(self.instances):
            raise ValueError("Group names must be unique within the fleet")
        return self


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


def _node_script(entry: Callable) -> str:
    """Run a self-contained entry point with the node's system Python."""
    return f"{inspect.getsource(entry)}\nraise SystemExit({entry.__name__}())"


def _reap_worker() -> int:
    import ctypes
    import os
    import signal
    import subprocess
    import sys
    import time
    from pathlib import Path

    receipt = int(sys.argv[1])
    libc = ctypes.CDLL(None, use_errno=True)
    # Linux reparents orphaned descendants to this per-worker process.
    if libc.prctl(36, 1, 0, 0, 0) == -1:  # PR_SET_CHILD_SUBREAPER
        error = ctypes.get_errno()
        os.write(receipt, b"exited")
        raise OSError(error, "Cannot establish local worker process ownership")
    stopping = False

    def stop(signum: int, frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    # Popen closes the receipt fd in the worker. Only the reaper can issue the acknowledgement.
    try:
        child = subprocess.Popen(sys.argv[2:])
    except OSError:
        os.write(receipt, b"exited")
        raise
    result = 1
    deadline = None
    children = Path("/proc/thread-self/children")
    signalled = set()
    while True:
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == child.pid:
            result = child.returncode = os.waitstatus_to_exitcode(status)
            stopping = True
        if pid:
            continue
        if stopping:
            if deadline is None:
                deadline = time.monotonic() + 5
            sig = signal.SIGTERM if time.monotonic() < deadline else signal.SIGKILL
            for child_id in children.read_text().split():
                if sig == signal.SIGTERM and child_id in signalled:
                    continue
                signalled.add(child_id)
                try:
                    os.kill(int(child_id), sig)
                except ProcessLookupError:
                    pass
        time.sleep(0.1)
    os.write(receipt, b"exited")
    return result if result >= 0 else 128 - result


def _exec_rank() -> None:
    import base64
    import json
    import os
    import socket
    import subprocess
    import sys

    layout = json.loads(base64.urlsafe_b64decode(sys.argv[1]))
    hosts = {socket.gethostname(), socket.getfqdn()}
    if "SLURMD_NODENAME" in os.environ:
        hosts.add(os.environ["SLURMD_NODENAME"])
    hosts.update(host.split(".", 1)[0] for host in tuple(hosts))
    if len(layout) == 1:
        hosts.add("localhost")
    matches = hosts.intersection(layout)
    if len(matches) != 1:
        raise SystemExit(f"Cannot identify this rank's assigned GPUs on {socket.gethostname()}")
    devices = layout[matches.pop()]
    visible = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True, timeout=10
    ).splitlines()
    if missing := set(devices).difference(visible):
        raise SystemExit(f"Rank did not receive its allocated physical GPUs: {sorted(missing)}")
    os.environ.update(
        CUDA_VISIBLE_DEVICES=",".join(devices),
        TRTLLM_STANDBY_ROLE="standby",
        TRTLLM_STANDBY_LAUNCH_ID=sys.argv[2],
    )
    command = sys.argv[3:]
    os.execvpe(command[0], command, os.environ)


class _Memory(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in ("total", "free", "used")]


@contextmanager
def nvml_reader(uuids: list[str]):
    lib = ctypes.CDLL("libnvidia-ml.so.1")

    def check(code: int) -> None:
        if code:
            lib.nvmlErrorString.restype = ctypes.c_char_p
            raise OSError(f"NVML: {lib.nvmlErrorString(code).decode()}")

    check(lib.nvmlInit_v2())
    try:
        handles = {}
        for uuid in uuids:
            handle = ctypes.c_void_p()
            check(lib.nvmlDeviceGetHandleByUUID(uuid.encode("ascii"), ctypes.byref(handle)))
            handles[uuid] = handle

        def measure() -> dict[str, int]:
            free = {}
            for uuid, handle in handles.items():
                memory = _Memory()
                check(lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)))
                free[uuid] = memory.free
            return free

        yield measure
    finally:
        lib.nvmlShutdown()


@asynccontextmanager
async def _remote_reader(host: str, uuids: list[str]):
    # Keep the host-side reader alive between switches. A command token requires a new
    # NVML read on this connection, so buffered data can never satisfy a later operation.
    code = "\n".join(
        (
            "import ctypes, json, sys",
            "from contextlib import contextmanager",
            inspect.getsource(_Memory),
            inspect.getsource(nvml_reader),
            """with nvml_reader(json.loads(input())) as measure:
    print("ready", flush=True)
    for token in sys.stdin:
        print(json.dumps([token.strip(), measure()]), flush=True)""",
        )
    )
    argv = _node_command(host, ["-u", "-c", code])
    child = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    assert child.stdin is not None and child.stdout is not None
    stdin, stdout = child.stdin, child.stdout
    try:
        async with asyncio.timeout(300 if argv[0] == "srun" else 15):
            stdin.write(json.dumps(uuids).encode() + b"\n")
            await stdin.drain()
            if await stdout.readline() != b"ready\n":
                raise OSError(f"GPU reader on {host} did not start")

        async def measure() -> dict[str, int]:
            token = uuid.uuid4().hex
            try:
                async with asyncio.timeout(15):
                    stdin.write(token.encode() + b"\n")
                    await stdin.drain()
                    raw = await stdout.readline()
            except TimeoutError as exc:
                raise ConnectionError(f"GPU reader on {host} timed out") from exc
            try:
                reply_token, values = json.loads(raw)
            except (ValueError, TypeError) as exc:
                raise ConnectionError(f"Invalid response from GPU reader on {host}") from exc
            if (
                reply_token != token
                or not isinstance(values, dict)
                or set(values) != set(uuids)
                or any(type(free) is not int or free < 0 for free in values.values())
            ):
                raise ConnectionError(f"GPU reader on {host} returned a stale or incomplete sample")
            return values

        yield measure
    finally:
        stdin.close()
        if child.returncode is None:
            try:
                await asyncio.wait_for(child.wait(), timeout=2)
            except TimeoutError:
                if child.returncode is None:
                    child.kill()
                await child.wait()


def _allocation(allocation: dict[str, list[str]]) -> dict[str, list[str]]:
    nodes = {_host_key(host): list(ids) for host, ids in allocation.items()}
    devices = [gpu for ids in nodes.values() for gpu in ids]
    if (
        not devices
        or len(devices) != len(set(devices))
        or len(allocation) != len(nodes)
        or any(not uuid or not uuid.isascii() for uuid in devices)
        or any(
            not ids or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", host)
            for host, ids in nodes.items()
        )
    ):
        raise ValueError(
            "Capacity supervision requires distinct physical GPU UUIDs on known allocation hosts"
        )
    return nodes


@asynccontextmanager
async def allocation_reader(allocation: dict[str, list[str]]):
    async with AsyncExitStack() as stack:
        nodes = _allocation(allocation)
        readers = []
        for host, uuids in nodes.items():
            if host == "localhost":
                local = stack.enter_context(nvml_reader(uuids))

                async def read_local() -> dict[str, int]:
                    # Keep the NVML session alive until a pending native call has returned.
                    pending = asyncio.create_task(asyncio.to_thread(local))
                    try:
                        return await asyncio.shield(pending)
                    finally:
                        await pending

                readers.append(read_local)
            else:
                readers.append(await stack.enter_async_context(_remote_reader(host, uuids)))

        async def measure() -> dict[str, int]:
            results = await asyncio.gather(
                *(reader() for reader in readers), return_exceptions=True
            )
            free = {}
            for uuids, result in zip(nodes.values(), results, strict=True):
                if isinstance(result, BaseException):
                    raise result
                if set(result) != set(uuids) or any(
                    type(v) is not int or v < 0 for v in result.values()
                ):
                    raise OSError("Incomplete or invalid physical GPU memory observation")
                free.update(result)
            return free

        yield measure


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Node(_Model):
    gpu_uuids: list[str] = Field(min_length=1)


class MemberLaunch(_Model):
    command: list[str] = Field(min_length=1)
    nodes: dict[str, Node] = Field(min_length=1)


def _host_key(host: str) -> str:
    normalized = host.lower().rstrip(".")
    names = {socket.getfqdn().lower().rstrip("."), socket.gethostname().lower().rstrip(".")}
    if normalized in {"localhost", "127.0.0.1", *names, *(n.split(".")[0] for n in names)}:
        return "localhost"
    return normalized


class SupervisorTopology(SwitchTopology):
    launch: dict[str, dict[str, MemberLaunch]]

    @model_validator(mode="after")
    def _check_launch(self) -> Self:
        if self.groups.keys() != self.launch.keys():
            raise ValueError("Launch groups must match the registered topology")
        for group, members in self.launch.items():
            templates = self.groups[group].templates
            if members.keys() != templates.keys():
                raise ValueError(f"Launch members must match the templates in {group}")
            for name, member in members.items():
                gpus = tuple(gpu for node in member.nodes.values() for gpu in node.gpu_uuids)
                if gpus != templates[name].gpu_uuids:
                    raise ValueError(
                        f"Launch rank order differs from the placement for {group}/{name}"
                    )
        return self


async def _capture(argv: list[str], *, timeout: float = 20) -> bytes:
    child = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(child.communicate(), timeout=timeout)
    except (TimeoutError, asyncio.CancelledError):
        if child.returncode is None:
            child.kill()
        await child.wait()
        raise
    if child.returncode:
        raise RuntimeError(
            f"{argv[0]} exited {child.returncode}: {err[-512:].decode(errors='replace')}"
        )
    return out


def _node_command(host: str, python_args: list[str]) -> list[str]:
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", host):
        raise ValueError(f"Invalid node name {host!r}")
    if _host_key(host) == "localhost":
        return [sys.executable, *python_args]
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError(f"Remote node {host!r} requires a Slurm allocation")
    return [
        "srun",
        "--overlap",
        "--mpi=none",
        "--gpu-bind=none",
        "--nodes=1",
        "--ntasks=1",
        "--ntasks-per-node=1",
        f"--nodelist={host}",
        "python3",
        *python_args,
    ]


async def _slurm_rows(job_or_step: str) -> list[list[str]]:
    output = await _capture(
        ["sacct", "-nP", "-j", job_or_step, "-o", "JobIDRaw,State,NTasks,JobName%128"]
    )
    return [line.split("|") for line in output.decode().splitlines()]


def _finished_step(row: list[str], ntasks: int, launch_id: str) -> bool:
    return (
        len(row) >= 4
        and row[1].partition(" ")[0]
        in {
            "BOOT_FAIL",
            "CANCELLED",
            "COMPLETED",
            "DEADLINE",
            "FAILED",
            "NODE_FAIL",
            "OUT_OF_MEMORY",
            "PREEMPTED",
            "TIMEOUT",
        }
        and row[2] == str(ntasks)
        and row[3] == f"trtllm-{launch_id}"
    )


async def _slurm_launch_exited(job: str, ntasks: int, launch_id: str) -> bool:
    if not job.isdecimal():
        return False
    step = re.compile(rf"{job}\.[0-9]+")
    # Accounting may publish a completed step a few seconds after srun exits.
    for attempt in range(6):
        rows = [
            row
            for row in await _slurm_rows(job)
            if len(row) >= 4 and step.fullmatch(row[0]) and row[3] == f"trtllm-{launch_id}"
        ]
        if len(rows) > 1:
            return False
        if rows and _finished_step(rows[0], ntasks, launch_id):
            return True
        if attempt < 5:
            await asyncio.sleep(2)
    return False


class ControlError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class Control:
    def __init__(self, session: aiohttp.ClientSession, url: str, key: str) -> None:
        self.session = session
        self.url = url.rstrip("/")
        self.key = key

    async def call(self, path: str, payload: dict | None = None, *, timeout: float = 65) -> dict:
        method = "GET" if payload is None else "POST"
        body = b"" if payload is None else json.dumps(payload).encode()
        headers = build_runtime_control_auth_headers(self.key, method, path, body)
        headers["Content-Type"] = "application/json"
        async with self.session.request(
            method,
            self.url + path,
            data=body,
            headers=headers,
            allow_redirects=False,
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as response:
            if response.status != 200:
                raise ControlError(
                    response.status,
                    f"{method} {path} returned {response.status}: {(await response.text())[:512]}",
                )
            if response.content_type == "application/msgpack":
                return msgpack.unpackb(await response.read(), raw=False)
            return await response.json()

    async def register_topology(self, topology: SwitchTopology) -> None:
        await self.call(
            "/switch/topology",
            topology.model_dump(mode="json", include={"groups"}, exclude_unset=True),
        )


class _BootstrapHBM:
    """Observe cold and private warmup peaks while a single launch owns the physical GPUs."""

    def __init__(self, measure: Callable[[], Awaitable[dict[str, int]]], before: dict[str, int]):
        self.measure = measure
        self.before = before
        self.measurements: dict[str, dict[str, int]] = {}

    async def parked(self) -> None:
        free = await self.measure()
        self.measurements["parked_growth_bytes"] = {
            gpu: max(
                0,
                self.before[gpu] - free[gpu],
                self.measurements.get("parked_growth_bytes", {}).get(gpu, 0),
            )
            for gpu in self.before
        }

    async def peak(self, key: str, before: dict[str, int], operation: Awaitable[dict]) -> dict:
        minimum = before.copy()
        task = asyncio.ensure_future(operation)
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=0.05)
                sample = await self.measure()
                for gpu in minimum:
                    minimum[gpu] = min(minimum[gpu], sample[gpu])
                if done:
                    result = task.result()
                    self.measurements[key] = {
                        gpu: max(before[gpu] - free, self.measurements.get(key, {}).get(gpu, 0))
                        for gpu, free in minimum.items()
                    }
                    return result
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def _wait_runtime_ready(
    worker: InstanceClient, permit: dict, child: asyncio.subprocess.Process, timeout: float
) -> dict:
    deadline = time.monotonic() + timeout
    while child.returncode is None and time.monotonic() < deadline:
        try:
            status = await worker(
                permit["address"],
                "status",
                {},
                timeout=min(5, max(0.1, deadline - time.monotonic())),
            )
        except (aiohttp.ClientError, TimeoutError, InstanceControlError) as err:
            if isinstance(err, InstanceControlError) and err.status < 500:
                raise
            await asyncio.sleep(min(0.5, max(0, deadline - time.monotonic())))
            continue
        if (
            status.get("launch_id") != permit["operation_id"]
            or status["bound"]
            or status["phase"] != "RUNTIME_READY"
            or status["admission_open"]
            or not status["transport_ready"]
        ):
            raise RuntimeError(
                "Worker is not the new, closed, runtime-ready instance for this permit"
            )
        return status
    raise RuntimeError(
        f"Worker failed to become ready before timeout (launcher rc={child.returncode})"
    )


async def _prepare_instance(
    key: str,
    permit: dict,
    child: asyncio.subprocess.Process,
    timeout: float,
    calibration: "_BootstrapHBM | None" = None,
) -> str:
    worker = InstanceClient(key)
    waiting = _wait_runtime_ready(worker, permit, child, timeout)
    status = (
        await calibration.peak("cold_bytes", calibration.before, waiting)
        if calibration is not None
        else await waiting
    )
    identity = status["instance_id"]
    actions = ["bind"]
    if calibration is not None:
        actions.extend(("drain", "sleep", "wake"))
    if permit["primary"]:
        actions.append("activate")
    else:
        actions.extend(("drain", "sleep"))
    actions.append("finish")
    phases = {
        "bind": "RUNTIME_READY",
        "wake": "RUNTIME_READY",
        "activate": "SERVING",
        "drain": "DRAINED",
        "sleep": "PARKED",
        "finish": "SERVING" if permit["primary"] else "PARKED",
    }
    for index, action in enumerate(actions):
        data = dict(
            expected_instance_id=identity,
            group_revision=permit["revision"],
            operation_id=permit["operation_id"],
            command_id=f"launch-{index}-{action}",
        )
        if action in {"drain", "sleep", "wake"}:
            data["timeout_seconds"] = permit["timeout_seconds"]
        if action == "sleep":
            data["tags"] = permit["parked_tags"]
        wake_baseline = (
            await calibration.measure() if calibration is not None and action == "wake" else None
        )
        command = worker(permit["address"], action, data, timeout=permit["timeout_seconds"] + 5)
        reply = (
            await calibration.peak("wake_bytes", wake_baseline, command)
            if calibration is not None and wake_baseline is not None
            else await command
        )
        phase = phases[action]
        if (
            reply["instance_id"] != identity
            or reply["group_revision"] != permit["revision"]
            or reply["operation_id"] != permit["operation_id"]
            or reply.get("active_command_id")
            or reply.get("last_error")
            or reply["phase"] != phase
            or reply["bound"] != (action != "finish")
            or reply["admission_open"] != (phase == "SERVING")
            or reply["transport_ready"] != (phase in {"RUNTIME_READY", "SERVING"})
        ):
            raise RuntimeError(
                f"Worker failed launch command {action}: {reply.get('last_error') or reply['phase']}"
            )
        if phase == "PARKED" and not set(permit["parked_tags"]) <= set(reply["parked_tags"]):
            raise RuntimeError("Backup did not park all required tags")
        if action == "sleep" and calibration is not None:
            await calibration.parked()
    return identity


def _placement(member: MemberLaunch, op: str) -> tuple[list[str], dict[str, str]]:
    env = {**os.environ, "TRTLLM_STANDBY_ROLE": "standby", "TRTLLM_STANDBY_LAUNCH_ID": op}
    layout = {host: node.gpu_uuids for host, node in member.nodes.items()}
    argv = member.command
    if "{rank_exec}" in argv:
        pos = argv.index("{rank_exec}")
        if pos == len(argv) - 1 or argv.count("{rank_exec}") != 1:
            raise ValueError("Place {rank_exec} immediately before the rank command")
        # argv, unlike a launcher-specific env export flag, reaches every remote rank.
        wrapper = [
            "python3",
            "-c",
            _node_script(_exec_rank),
            base64.urlsafe_b64encode(json.dumps(layout).encode()).decode(),
            op,
        ]
        argv = [*argv[:pos], *wrapper, *argv[pos + 1 :]]
    elif (
        Path(argv[0]).name not in {"srun", "mpirun", "mpiexec", "prun"}
        and len(layout) == 1
        and _host_key(next(iter(layout))) == "localhost"
    ):
        env["CUDA_VISIBLE_DEVICES"] = ",".join(next(iter(layout.values())))
    else:
        raise ValueError(
            "An MPI launcher or remote allocation requires {rank_exec} before the rank executable"
        )
    if Path(argv[0]).name == "srun":
        argv = [argv[0], f"--job-name=trtllm-{op}", *argv[1:]]
    return argv, env


async def _complete(
    coordinator: Control,
    receipt: dict,
    identity: str,
    free: dict[str, int],
    child: asyncio.subprocess.Process,
    measured_hbm: dict[str, dict[str, int]] | None = None,
) -> None:
    payload = {**receipt, "instance_id": identity, "free": free}
    if measured_hbm is not None:
        payload["measured_hbm"] = measured_hbm
    path = "/switch/status/" + quote(receipt["group"], safe="")
    while child.returncode is None:
        try:
            await coordinator.call("/switch/launched", payload)
            return
        except (aiohttp.ClientError, TimeoutError, ControlError) as err:
            rejection = err if isinstance(err, ControlError) and err.status < 500 else None
        # Even a server error can occur after a successful durable commit and routing update.
        while child.returncode is None:
            try:
                state = await coordinator.call(path)
                break
            except (aiohttp.ClientError, TimeoutError, ControlError):
                await asyncio.sleep(1)
        else:
            break
        if state["instances"].get(receipt["member"]) == identity:
            # A durable write can precede publication. Retry the idempotent publish unless a later operation owns it.
            if state["revision"] != receipt["revision"]:
                return
            await asyncio.sleep(1)
            continue
        if (state["launch"] or {}).get("operation_id") != receipt["operation_id"]:
            raise RuntimeError("Cold-start reservation changed during reconciliation")
        if rejection:
            raise rejection
        await asyncio.sleep(1)
    raise RuntimeError("MPI launcher exited while reconciling startup")


async def _stop_child(child: asyncio.subprocess.Process) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if child.returncode is None:
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGKILL:
            await child.wait()
        else:
            try:
                await asyncio.wait_for(child.wait(), timeout=20)
            except TimeoutError:
                continue
        return


async def _reserve_launch(
    coordinator: Control, group: str, member: str, revision: int, free: dict[str, int]
) -> dict:
    op = uuid.uuid4().hex
    payload = dict(group=group, member=member, operation_id=op)
    print(json.dumps({"request_launch": {**payload, "revision": revision}}), flush=True)
    reserve = asyncio.create_task(
        coordinator.call(
            "/switch/launch",
            {**payload, "revision": revision, "free": free},
        )
    )
    try:
        try:
            permit = await asyncio.shield(reserve)
        except asyncio.CancelledError:
            # The coordinator may already have accepted the permit; no process was started.
            granted = await reserve
            await coordinator.call(
                "/switch/launch_exited",
                {
                    **payload,
                    "revision": granted["revision"],
                    "all_ranks_exited": True,
                },
            )
            raise
    except (aiohttp.ClientError, TimeoutError, ControlError) as err:
        if isinstance(err, ControlError) and err.status < 500:
            raise
        # This process has not spawned anything. Release only its own persisted reservation after a lost reply.
        recorded = await coordinator.call(f"/switch/status/{quote(group, safe='')}")
        if (recorded.get("launch") or {}).get("operation_id") == op:
            await coordinator.call(
                "/switch/launch_exited",
                {**payload, "revision": recorded["revision"], "all_ranks_exited": True},
            )
        raise
    if any(permit[k] != v for k, v in payload.items()) or permit["revision"] != revision + 1:
        raise RuntimeError("Coordinator returned a mismatched launch permit")
    return permit


async def launch(
    coordinator: Control,
    group: str,
    member: str,
    placement: MemberLaunch,
    revision: int,
    ready_timeout: float,
    ready: asyncio.Event,
    local_exits: dict[str, str],
) -> int:
    layout = {host: node.gpu_uuids for host, node in placement.nodes.items()}
    sampling = AsyncExitStack()
    proof = None
    child = None
    try:
        measure = await sampling.enter_async_context(allocation_reader(layout))
        free = await measure()
        permit = await _reserve_launch(coordinator, group, member, revision, free)
        op = permit["operation_id"]
        receipt = dict(group=group, member=member, operation_id=op, revision=permit["revision"])
        try:
            if set(permit["gpu_uuids"]) != free.keys():
                raise ValueError("Allocated physical GPU UUIDs differ from the permit")
            calibration = _BootstrapHBM(measure, free) if permit["measure_hbm"] else None
            argv, env = _placement(placement, op)
            if Path(argv[0]).name != "srun":
                proof = tempfile.TemporaryFile()
            pass_fds = ()
            if proof is not None:
                pass_fds = (proof.fileno(),)
                argv = [
                    sys.executable,
                    "-c",
                    _node_script(_reap_worker),
                    str(proof.fileno()),
                    *argv,
                ]
            spawn = asyncio.create_task(
                asyncio.create_subprocess_exec(
                    *argv, start_new_session=True, env=env, pass_fds=pass_fds
                )
            )
            try:
                child = await asyncio.shield(spawn)
            except asyncio.CancelledError:
                child = await spawn
                raise
        except (OSError, ValueError):
            await coordinator.call("/switch/launch_exited", {**receipt, "all_ranks_exited": True})
            raise
        try:
            identity = await _prepare_instance(
                coordinator.key, permit, child, ready_timeout, calibration
            )
            observed = await measure()
            if calibration is not None and not permit["primary"]:
                growth = calibration.measurements["parked_growth_bytes"]
                for gpu in free:
                    growth[gpu] = max(growth[gpu], free[gpu] - observed[gpu])
            await _complete(
                coordinator,
                receipt,
                identity,
                observed,
                child,
                calibration.measurements if calibration is not None else None,
            )
            await sampling.aclose()
        except Exception as error:
            try:
                await coordinator.call(
                    "/switch/launch_failed",
                    {**receipt, "error": str(error)[:2048] or type(error).__name__},
                )
            except (aiohttp.ClientError, TimeoutError, ControlError) as reporting_error:
                print(
                    f"Could not record failed startup: {reporting_error}",
                    file=sys.stderr,
                    flush=True,
                )
            raise
        ready.set()
        return await child.wait()
    finally:
        try:
            if child is not None:
                await _stop_child(child)
            if proof is not None:
                proof.seek(0)
                if proof.read() == b"exited":
                    local_exits[member] = op
            elif child is not None:
                try:
                    ntasks = sum(map(len, layout.values()))
                    if await _slurm_launch_exited(os.environ.get("SLURM_JOB_ID", ""), ntasks, op):
                        local_exits[member] = op
                except (OSError, RuntimeError, TimeoutError) as exc:
                    print(
                        f"Could not verify Slurm exit for {group}/{member}: {exc}", file=sys.stderr
                    )
        finally:
            if proof is not None:
                proof.close()
            await sampling.aclose()


def _group_exit_proof(group: str, state: dict, local_exits: dict[str, str]) -> dict | None:
    """Clear a group only after all of this supervisor's recorded launch IDs exited."""
    if not state["instances"] and not state["launch"]:
        return None

    def verify(name: str, launch_id: str | None) -> None:
        if launch_id is None or local_exits.get(name) != launch_id:
            raise RuntimeError(f"Unconfirmed worker exit for {group}/{name}")

    instances = {}
    for name, instance_id in state["instances"].items():
        launch_id = state.get("instance_launch_ids", {}).get(name)
        verify(name, launch_id)
        instances[name] = dict(instance_id=instance_id, launch_id=launch_id, all_ranks_exited=True)
    pending = state["launch"]
    if pending is not None:
        verify(pending["member"], pending["operation_id"])
        pending = dict(
            member=pending["member"], operation_id=pending["operation_id"], all_ranks_exited=True
        )
    return dict(
        group=group,
        revision=state["revision"],
        operation_id=uuid.uuid4().hex,
        instances=instances,
        launch=pending,
    )


async def _confirm_group_exit(coordinator: Control, receipt: dict) -> dict:
    try:
        return await coordinator.call("/switch/fleet_exited", receipt)
    except ControlError as error:
        if not 500 <= error.status < 600:
            raise
    except (aiohttp.ClientError, TimeoutError):
        pass
    return await coordinator.call("/switch/fleet_exited", receipt)


async def supervise(
    coordinator: Control,
    topology: SupervisorTopology,
    ready_timeout: float,
) -> None:
    """Start standby members before primaries and supervise every foreground process."""
    await coordinator.register_topology(topology)
    groups = list(topology.groups)
    states = await asyncio.gather(
        *(coordinator.call(f"/switch/status/{quote(group, safe='')}") for group in groups)
    )
    local_exits: dict[str, dict[str, str]] = {group: {} for group in groups}
    for group, state in zip(groups, states, strict=True):
        if (
            state["instances"]
            or state["launch"]
            or state["phase"] not in {"IDLE", "COMMITTED", "ABORTED"}
        ):
            raise RuntimeError(f"Group {group!r} has a previous deployment or unfinished switch")

    async def supervise_member(
        group: str, name: str, member: MemberLaunch, revision: int, ready: asyncio.Event
    ) -> None:
        code = await launch(
            coordinator, group, name, member, revision, ready_timeout, ready, local_exits[group]
        )
        raise RuntimeError(f"Worker {group}/{name} exited with status {code}")

    failed_groups: list[str] = []

    async def reconcile_exit(group: str) -> None:
        proofs = local_exits[group]
        if proofs:
            try:
                state = await coordinator.call(f"/switch/status/{quote(group, safe='')}")
                receipt = _group_exit_proof(group, state, proofs)
                if receipt is not None:
                    await _confirm_group_exit(coordinator, receipt)
            except (aiohttp.ClientError, TimeoutError, RuntimeError) as exc:
                print(
                    f"Group {group!r} retains its deployment fence: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

    async def run_group(group: str, members: dict[str, MemberLaunch], revision: int) -> None:
        primary = topology.groups[group].primary
        order = [n for n in members if n not in primary] + list(primary)
        ready_for_traffic = False
        try:
            async with asyncio.TaskGroup() as tasks:
                for index, name in enumerate(order):
                    ready = asyncio.Event()
                    tasks.create_task(
                        supervise_member(group, name, members[name], revision + index, ready)
                    )
                    await ready.wait()
                ready_for_traffic = True
        except builtins.ExceptionGroup as failures:
            if not ready_for_traffic:
                raise
            failed_groups.append(group)
            for failure in failures.exceptions:
                print(f"Group {group!r} stopped: {failure}", file=sys.stderr, flush=True)
        finally:
            await reconcile_exit(group)

    # Signal the one fleet owner. TaskGroup cancellation reaches each local launcher process group.
    owner = asyncio.current_task()
    assert owner is not None
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, owner.cancel)
    try:
        async with asyncio.TaskGroup() as tasks:
            for group, state in zip(groups, states, strict=True):
                tasks.create_task(run_group(group, topology.launch[group], state["revision"]))
        if failed_groups:
            raise RuntimeError(f"All supervised groups have stopped: {', '.join(failed_groups)}")
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


def _listen_address(coordinator_url: str, retained: str | None) -> tuple[str, int]:
    if retained:
        previous = urlsplit(f"http://{retained}")
        if not previous.hostname or not previous.port:
            raise ValueError(f"Invalid registered supervisor endpoint {retained!r}")
        return previous.hostname, previous.port

    coordinator = urlsplit(coordinator_url)
    # Bind the interface used to reach the routing owner. UDP connect only selects a route.
    host = coordinator.hostname
    if not host:
        raise ValueError("Coordinator URL must include a hostname")
    errors = []
    for family, kind, proto, _, peer in socket.getaddrinfo(
        host, coordinator.port or 80, type=socket.SOCK_DGRAM
    ):
        try:
            with socket.socket(family, kind, proto) as probe:
                probe.connect(peer)
                return probe.getsockname()[0], 0
        except OSError as exc:
            errors.append(str(exc))
    raise OSError(f"Cannot select a supervisor interface for {host}: {errors}")


@asynccontextmanager
async def worker_control(
    groups: dict[str, ResourceGroup],
    allocations: dict[str, dict[str, list[str]]],
    key: str,
    coordinator_url: str,
    address: str | None = None,
) -> AsyncIterator[str]:
    """Expose worker lifecycle RPCs for this fleet for the lifetime of its supervisor."""
    members = {member.address for group in groups.values() for member in group.templates.values()}
    worker = InstanceClient(key)
    cache = RuntimeControlReplayCache()

    async def signed_body(request: web.Request) -> dict:
        body = await request.read()
        try:
            validate_runtime_control_request(
                key, "POST", request.path, body, request.headers, cache
            )
        except ValueError as exc:
            raise web.HTTPUnauthorized(text=str(exc)) from exc
        try:
            payload = json.loads(body)
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object")
            return payload
        except ValueError as exc:
            raise web.HTTPBadRequest(text="Invalid request body") from exc

    async def dispatch(request: web.Request) -> web.Response:
        command = await signed_body(request)
        try:
            member, action, params = command["worker"], command["action"], command["params"]
            if not isinstance(member, str) or member not in members:
                raise web.HTTPNotFound(text="Unknown worker")
            if not isinstance(action, str) or (
                action != "status" and action not in STANDBY_ACTIONS
            ):
                raise web.HTTPBadRequest(text="Unknown standby action")
            if not isinstance(params, dict):
                raise web.HTTPBadRequest(text="Worker command parameters must be an object")
        except (ValueError, KeyError, TypeError) as exc:
            raise web.HTTPBadRequest(text="Invalid worker command") from exc
        try:
            result = await worker(member, action, params)
        except InstanceControlError as exc:
            return web.Response(status=exc.status, text=str(exc))
        except (aiohttp.ClientError, TimeoutError) as exc:
            raise web.HTTPBadGateway(text=f"Worker {member}: {exc}") from exc
        return web.json_response(result)

    locks = {group: asyncio.Lock() for group in allocations}
    sessions = {group: AsyncExitStack() for group in allocations}
    readers = {}

    async def capacity(request: web.Request) -> web.Response:
        fence = await signed_body(request)
        if (
            fence.keys() != {"group", "revision", "operation_id"}
            or not isinstance(fence["group"], str)
            or type(fence["revision"]) is not int
            or fence["revision"] <= 0
            or not isinstance(fence["operation_id"], str)
            or not 0 < len(fence["operation_id"]) <= 128
        ):
            raise web.HTTPBadRequest(text="Invalid capacity request")
        group = fence["group"]
        if group not in allocations:
            raise web.HTTPNotFound(text="Unknown resource group")
        async with locks[group]:
            try:
                if group not in readers:
                    readers[group] = await sessions[group].enter_async_context(
                        allocation_reader(allocations[group])
                    )
                free = await readers[group]()
            except (OSError, RuntimeError, asyncio.CancelledError) as exc:
                readers.pop(group, None)
                await sessions[group].aclose()
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise web.HTTPServiceUnavailable(text=f"Cannot sample {group}: {exc}") from exc
        return web.json_response({**fence, "free": free})

    host, port = _listen_address(coordinator_url, address)
    app = web.Application()
    app.router.add_post("/fleet/command", dispatch)
    app.router.add_post("/fleet/capacity", capacity)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        await web.TCPSite(runner, host, port).start()
        bound_port = runner.addresses[0][1]
        yield f"[{host}]:{bound_port}" if ":" in host else f"{host}:{bound_port}"
    finally:
        try:
            await runner.cleanup()
        finally:
            await asyncio.gather(*(session.aclose() for session in sessions.values()))


def _is_placed(state: dict, targets: set[str]) -> bool:
    return (
        set(state["active"]) == targets
        and set(state["routes"]) == targets
        and all(route == "open" for route in state["routes"].values())
        and all(state["instances"].get(name) for name in targets)
    )


async def switch(control: Control, group: str, profile: str) -> dict:
    declaration = await control.call("/switch/topology")
    if group not in declaration["groups"]:
        raise ValueError(f"Unknown worker group {group!r}")
    config = ResourceGroup.model_validate(declaration["groups"][group])
    if profile not in config.profiles:
        raise ValueError(f"Unknown profile {profile!r} in group {group!r}")
    targets = config.profiles[profile]
    wanted = set(targets)
    path = f"/switch/status/{quote(group, safe='')}"
    deadline = time.monotonic() + 8 * config.timeout_seconds + 60

    async def read_status() -> dict:
        while True:
            try:
                return await control.call(path)
            except (aiohttp.ClientError, TimeoutError, ControlError) as error:
                if isinstance(error, ControlError) and error.status < 500:
                    raise
                if time.monotonic() >= deadline:
                    raise
                await asyncio.sleep(0.5)

    state = await read_status()
    if state.get("launch") or not all(state["instances"].get(n) for n in targets):
        raise RuntimeError(f"Group {group!r} has not finished preparing profile {profile!r}")

    terminal = {"IDLE", "COMMITTED", "ABORTED"}
    starting = state["phase"] in terminal
    if starting:
        if _is_placed(state, wanted):
            return state
        plan = dict(
            group=group,
            expected_revision=state["revision"],
            operation_id=uuid.uuid4().hex,
            sources=state["active"],
            targets=list(targets),
        )
    else:
        plan = state.get("plan")
        if (
            not plan
            or plan["group"] != group
            or set(plan["targets"]) != wanted
            or plan["expected_revision"] + 1 != state["revision"]
        ):
            raise RuntimeError(f"Group {group!r} is busy in {state['phase']}")

    timeout = 8 * config.timeout_seconds + 60
    # An accepted switch runs synchronously, including the supervisor's fresh capacity read.
    for attempt in range(2):
        try:
            state = await control.call("/switch", plan, timeout=timeout)
            break
        except (aiohttp.ClientError, TimeoutError, ControlError) as error:
            conflict = isinstance(error, ControlError) and error.status == 409
            if isinstance(error, ControlError) and error.status < 500 and not conflict:
                raise
            state = await read_status()
            accepted = state.get("plan") or {}
            if (
                state["revision"] == plan["expected_revision"] + 1
                and accepted.get("group") == group
                and accepted.get("expected_revision") == plan["expected_revision"]
                and set(accepted.get("targets", [])) == wanted
                and set(accepted.get("sources", [])) == set(plan["sources"])
            ):
                if accepted != plan and not starting:
                    raise RuntimeError("The original switch operation was replaced") from error
                if state["phase"] in terminal:
                    plan = accepted
                    break
                if accepted == plan and (conflict or state.get("last_error")):
                    raise
                plan = accepted
            elif conflict or state["revision"] != plan["expected_revision"]:
                raise
            if attempt:
                raise
    if (
        state.get("plan") == plan
        and state["revision"] == plan["expected_revision"] + 1
        and state["phase"] == "COMMITTED"
        and _is_placed(state, wanted)
    ):
        return state
    raise RuntimeError(
        f"Switch {plan['operation_id']} did not commit: {state.get('last_error') or state['phase']}"
    )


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
            for gpu in template["gpu_uuids"]:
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
    allocations = {}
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
            templates=templates, primary=profiles[group.primary], profiles=profiles
        )
        allocations[group.name] = devices
    addresses = (
        {group.get("supervisor_address") for group in registered["groups"].values()}
        if registered
        else set()
    )
    if len(addresses) > 1:
        raise ValueError("Registered groups refer to different supervisor addresses")
    async with worker_control(
        definitions,
        allocations,
        coordinator.key,
        coordinator.url,
        address=next(iter(addresses), None),
    ) as address:
        topology = SupervisorTopology(
            groups={
                name: definition.model_copy(update={"supervisor_address": address})
                for name, definition in definitions.items()
            },
            launch=launches,
        )
        await supervise(coordinator, topology, 1800)


async def _run(args: argparse.Namespace, key: str) -> None:
    async with aiohttp.ClientSession() as session:
        control = Control(session, args.coordinator, key)
        if args.command == "launch":
            await run(args.model, args.config, control)
        else:
            print(json.dumps(await switch(control, args.group, args.to)))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="trtllm-supervisor", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    launch_parser = commands.add_parser("launch", help="Start the fleet on its GPU allocation")
    launch_parser.add_argument("model", metavar="MODEL", help="checkpoint path or model ID")
    launch_parser.add_argument("--config", required=True, type=Path, metavar="YAML")
    switch_parser = commands.add_parser("switch", help="Activate a resident group profile")
    switch_parser.add_argument("--group", required=True)
    switch_parser.add_argument("--to", required=True, metavar="PROFILE")
    for command in (launch_parser, switch_parser):
        command.add_argument("--coordinator", default="http://127.0.0.1:7999")
    args = parser.parse_args(argv)
    key = os.environ.get("TRTLLM_RUNTIME_CONTROL_API_KEY")
    if not key:
        parser.error("Set TRTLLM_RUNTIME_CONTROL_API_KEY for signed management requests")
    try:
        asyncio.run(_run(args, key))
    except asyncio.CancelledError:
        raise SystemExit(128 + signal.SIGTERM) from None
    except (OSError, ValueError, yaml.YAMLError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
