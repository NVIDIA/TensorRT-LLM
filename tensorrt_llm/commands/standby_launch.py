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
"""Start and supervise the resident workers in a fleet allocation."""

import asyncio
import base64
import builtins
import json
import os
import re
import signal
import socket
import sys
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Self
from urllib.parse import quote

import aiohttp
import msgpack
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tensorrt_llm.serve.runtime_control_auth import build_runtime_control_auth_headers
from tensorrt_llm.serve.switch_transaction import (
    InstanceClient,
    InstanceControlError,
    SwitchTopology,
)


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
        and row[1].partition(" ")[0] in {"COMPLETED", "FAILED", "TIMEOUT", "CANCELLED"}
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
            Path(__file__).with_name("standby_rank_exec.py").read_text(encoding="utf-8"),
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
    from .standby_capacity import allocation_reader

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
                    str(Path(__file__).with_name("standby_local_worker.py")),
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
    except (aiohttp.ClientError, TimeoutError):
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
