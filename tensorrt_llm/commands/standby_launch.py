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
"""Supervise a managed MPI worker under the Coordinator's physical-GPU cold-start permit."""

import argparse
import asyncio
import base64
import fcntl
import json
import math
import os
import re
import shlex
import signal
import socket
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import quote

import aiohttp
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt

from tensorrt_llm._torch.pyexecutor.kv_cache.remote_donor import (
    ensure_rendezvous_directory,
    resolve_rendezvous_directory,
    scan_donors,
)
from tensorrt_llm.serve.runtime_control_auth import build_runtime_control_auth_headers
from tensorrt_llm.serve.switch_transaction import InstanceClient, InstanceControlError, SwitchPlan


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Node(_Model):
    gpu_uuids: list[str] = Field(min_length=1)
    min_host_free_bytes: NonNegativeInt = 0
    disk_free_bytes: dict[str, NonNegativeInt] = Field(default_factory=dict)


class DonorBudget(_Model):
    directory: str
    transport: str
    min_bytes: PositiveInt


class StepExit(_Model):
    step_id: str = Field(pattern=r"^[0-9]+\.[0-9]+$")
    ntasks: PositiveInt


class PreviousInstance(StepExit):
    instance_id: str = Field(min_length=1)


class LaunchReport(_Model):
    revision: NonNegativeInt
    nodes: dict[str, Node] = Field(min_length=1)
    exited: dict[str, PreviousInstance | None] = Field(default_factory=dict)
    donors: list[DonorBudget] = Field(default_factory=list)
    max_parked_growth_bytes: dict[str, NonNegativeInt] = Field(default_factory=dict)
    exit_step: StepExit | None = None


# The probe runs on the allocated node, before any inference process is created.
# It has no CUDA or TensorRT-LLM imports and works on remote nodes with Python and nvidia-smi.
_NODE_PROBE = """
import json, shutil, subprocess, sys
from pathlib import Path
q = json.load(sys.stdin)
smi = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,memory.free",
                               "--format=csv,noheader,nounits"], text=True, timeout=10)
free = {}
for line in smi.splitlines():
    gpu, mib = (part.strip() for part in line.split(","))
    free[gpu] = int(mib) * 1024 * 1024
host = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:"))
print(json.dumps(dict(free=free, host=host, disk={p:shutil.disk_usage(p).free for p in q})))
"""


async def _capture(argv: list[str], data: bytes = b"") -> bytes:
    child = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(child.communicate(data), timeout=20)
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


async def _observe_node(host: str, node: Node, startup: bool) -> dict[str, int]:
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", host):
        raise ValueError(f"Invalid node name {host!r}")
    if host in {"localhost", socket.gethostname(), socket.getfqdn()}:
        argv = [sys.executable, "-c", _NODE_PROBE]
    else:
        argv = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            host,
            shlex.join(["python3", "-c", _NODE_PROBE]),
        ]
    if len(set(node.gpu_uuids)) != len(node.gpu_uuids):
        raise ValueError(f"Repeated physical GPU UUID on {host}")
    quotas = node.disk_free_bytes if startup else {}
    observation = json.loads(await _capture(argv, json.dumps(list(quotas)).encode()))
    if startup and observation["host"] < node.min_host_free_bytes:
        raise RuntimeError(
            f"{host} has {observation['host']} available host bytes; requires {node.min_host_free_bytes}"
        )
    for path, need in quotas.items():
        if observation["disk"][path] < need:
            raise RuntimeError(
                f"{host}:{path} has {observation['disk'][path]} available bytes; requires {need}"
            )
    return {gpu: observation["free"][gpu] for gpu in node.gpu_uuids}


def _live_donor_bytes(budget: DonorBudget) -> int:
    directory = resolve_rendezvous_directory(budget.directory)
    ensure_rendezvous_directory(directory)
    entries, _ = scan_donors(directory)
    # SIGKILL can leave a READY marker. Only the current holder of a standalone slot can back it.
    owners = set()
    for slot in Path(directory).glob("standalone.*.lock"):
        fd = os.open(slot, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        with os.fdopen(fd) as record:
            try:
                fcntl.flock(record, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                owners.add("standalone-" + record.read(33))
    return sum(
        entry["offered_bytes"]
        for entry in entries
        if entry["name"] in owners and entry["transport"] == budget.transport
    )


async def _observe(report: LaunchReport, *, startup: bool = False) -> dict[str, int]:
    if startup:
        for budget in report.donors:
            available = _live_donor_bytes(budget)
            if available < budget.min_bytes:
                raise RuntimeError(
                    f"Donors in {budget.directory} offer {available} bytes; requires {budget.min_bytes}"
                )
    readings = await asyncio.gather(
        *(_observe_node(host, node, startup) for host, node in report.nodes.items())
    )
    free = {}
    for node in readings:
        if node.keys() & free.keys():
            raise ValueError("A physical GPU UUID appears on multiple nodes")
        free.update(node)
    return free


async def _verify_exit(step: StepExit, launch_id: str) -> None:
    rows = (
        await _capture(
            ["sacct", "-nP", "-j", step.step_id, "-o", "JobIDRaw,State,NTasks,JobName%128"]
        )
    ).decode()
    matches = [row.split("|") for row in rows.splitlines() if row.split("|")[0] == step.step_id]
    if (
        len(matches) != 1
        or len(matches[0]) < 4
        or matches[0][1] not in {"COMPLETED", "FAILED", "TIMEOUT", "CANCELLED"}
        or matches[0][2] != str(step.ntasks)
        or matches[0][3] != f"trtllm-{launch_id}"
    ):
        raise RuntimeError(
            f"Slurm has not confirmed exit of {step.ntasks} tasks in step {step.step_id}"
        )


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
            return await response.json()


async def _prepare_instance(
    key: str, permit: dict, child: asyncio.subprocess.Process, timeout: float
) -> str:
    address = permit["address"]
    worker = InstanceClient(
        key,
        {
            address: (
                permit.get("control_transport", "http"),
                permit.get("control_address", address),
            )
        },
    )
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
        break
    else:
        raise RuntimeError(
            f"Worker failed to become ready before timeout (launcher rc={child.returncode})"
        )

    identity = status["instance_id"]
    actions = ["bind"]
    if permit["primary"]:
        if status["probe_required"] or permit["probe"]:
            actions.append("probe")
        actions.append("activate")
    else:
        actions.extend(("drain", "sleep"))
    actions.append("finish")
    phases = {
        "bind": "RUNTIME_READY",
        "probe": "RUNTIME_READY",
        "activate": "SERVING",
        "drain": "DRAINED",
        "sleep": "PARKED",
        "finish": "SERVING" if permit["primary"] else "PARKED",
    }
    for action in actions:
        data = dict(
            expected_instance_id=identity,
            group_revision=permit["revision"],
            operation_id=permit["operation_id"],
            command_id=f"launch-{action}",
        )
        if action in {"drain", "sleep", "probe"}:
            data["timeout_seconds"] = permit["timeout_seconds"]
        if action == "sleep":
            data["tags"] = permit["parked_tags"]
        reply = await worker(permit["address"], action, data, timeout=permit["timeout_seconds"] + 5)
        if (
            reply["instance_id"] != identity
            or reply["group_revision"] != permit["revision"]
            or reply["operation_id"] != permit["operation_id"]
            or reply.get("active_command_id")
            or reply.get("last_error")
            or reply["phase"] != phases[action]
            or reply["bound"] != (action != "finish")
            or reply["admission_open"] != (phases[action] == "SERVING")
        ):
            raise RuntimeError(
                f"Worker failed launch command {action}: {reply.get('last_error') or reply['phase']}"
            )
        if action == "probe" and not reply["probe_passed"]:
            raise RuntimeError("Startup probe failed")
        if action == "sleep" and not set(permit["parked_tags"]) <= set(reply["parked_tags"]):
            raise RuntimeError("Backup did not park all required tags")
    return identity


def _placement(report: LaunchReport, argv: list[str], op: str) -> tuple[list[str], dict[str, str]]:
    env = {**os.environ, "TRTLLM_STANDBY_ROLE": "standby", "TRTLLM_STANDBY_LAUNCH_ID": op}
    layout = {host: node.gpu_uuids for host, node in report.nodes.items()}
    if "{rank_exec}" in argv:
        pos = argv.index("{rank_exec}")
        if pos == len(argv) - 1 or argv.count("{rank_exec}") != 1:
            raise ValueError("Place {rank_exec} immediately before the rank command")
        # argv, unlike a launcher-specific env export flag, reaches every remote rank.
        wrapper = [
            sys.executable,
            str(Path(__file__).with_name("standby_rank_exec.py")),
            base64.urlsafe_b64encode(json.dumps(layout).encode()).decode(),
            op,
        ]
        argv = [*argv[:pos], *wrapper, *argv[pos + 1 :]]
    elif (
        Path(argv[0]).name not in {"srun", "mpirun", "mpiexec", "prun"}
        and len(layout) == 1
        and next(iter(layout))
        in {
            "localhost",
            socket.getfqdn(),
            socket.gethostname(),
        }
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
    limits: dict[str, int],
    child: asyncio.subprocess.Process,
) -> None:
    payload = {**receipt, "instance_id": identity, "free": free, "max_parked_growth_bytes": limits}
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


async def launch(
    coordinator: Control,
    group: str,
    member: str,
    report: LaunchReport,
    argv: list[str],
    ready_timeout: float,
) -> int:
    free = await _observe(report, startup=True)
    exited = {}
    state = (
        await coordinator.call(f"/switch/status/{quote(group, safe='')}")
        if any(report.exited.values())
        else {}
    )
    for name, instance in report.exited.items():
        if instance is not None:
            launch_id = state.get("instance_launch_ids", {}).get(name)
            if not launch_id or state["instances"].get(name) != instance.instance_id:
                raise ValueError(
                    f"Cannot associate old instance {name} with its supervised Slurm step"
                )
            await _verify_exit(instance, launch_id)
        exited[name] = instance.instance_id if instance else None
    op = uuid.uuid4().hex
    payload = dict(group=group, member=member, operation_id=op)
    print(json.dumps({"request_launch": {**payload, "revision": report.revision}}), flush=True)
    try:
        permit = await coordinator.call(
            "/switch/launch",
            {**payload, "revision": report.revision, "free": free, "exited": exited},
        )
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
    if any(permit[k] != v for k, v in payload.items()) or permit["revision"] != report.revision + 1:
        raise RuntimeError("Coordinator returned a mismatched launch permit")
    receipt = {**payload, "revision": permit["revision"]}
    print(json.dumps({"launch_permit": receipt}), flush=True)
    try:
        if set(permit["gpu_uuids"]) != free.keys():
            raise ValueError("Allocated physical GPU UUIDs differ from the permit")
        limits = {} if permit["primary"] else report.max_parked_growth_bytes
        if not permit["primary"] and limits.keys() != free.keys():
            raise ValueError("Missing calibrated parked growth limit for each standby GPU")
        argv, env = _placement(report, argv, op)
        child = await asyncio.create_subprocess_exec(*argv, start_new_session=True, env=env)
    except (OSError, ValueError):
        await coordinator.call("/switch/launch_exited", {**receipt, "all_ranks_exited": True})
        raise

    def forward(sig: signal.Signals) -> None:
        if child.returncode is None:
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                pass

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, forward, sig)
    try:
        try:
            identity = await _prepare_instance(coordinator.key, permit, child, ready_timeout)
            observed = await _observe(report)
            for gpu, budget in limits.items():
                if free[gpu] - observed[gpu] > budget:
                    raise RuntimeError(
                        f"Parked HBM growth exceeds the calibrated {budget} bytes on {gpu}"
                    )
            await _complete(coordinator, receipt, identity, observed, limits, child)
        except Exception as error:
            # Acknowledged failure retains the reservation. A local MPI exit proves nothing about remote ranks.
            try:
                await coordinator.call(
                    "/switch/launch_failed",
                    {**receipt, "error": str(error)[:2048] or type(error).__name__},
                )
            except (aiohttp.ClientError, TimeoutError, ControlError) as reporting_error:
                print(
                    f"Could not fence failed launch: {reporting_error}; supervising existing process",
                    file=sys.stderr,
                    flush=True,
                )
                await child.wait()
            else:
                forward(signal.SIGTERM)
                await child.wait()
            raise
        return await child.wait()
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.remove_signal_handler(sig)


async def confirm_capacity(
    coordinator: Control, group: str, state: dict, report: LaunchReport
) -> dict:
    if state["phase"] != "CHECK_CAPACITY":
        raise ValueError("Group is not waiting for capacity")
    plan = state["plan"]
    revision = state["revision"]
    # The request can synchronously drive wake, probe, activation and publication.
    timeout = 4 * state.get("timeout_seconds", 60) + 20
    path = "/switch/capacity"
    payload = dict(
        group=group,
        revision=revision,
        operation_id=plan["operation_id"],
        free=await _observe(report),
    )
    for attempt in range(2):
        try:
            return await coordinator.call(path, payload, timeout=timeout)
        except (aiohttp.ClientError, TimeoutError, ControlError) as error:
            if isinstance(error, ControlError) and error.status < 500 and error.status != 409:
                raise
            current = await coordinator.call(f"/switch/status/{quote(group, safe='')}")
            if current["revision"] != revision or current["plan"] != plan:
                raise RuntimeError("Group changed while reconciling the capacity report") from error
            if current["phase"] == "COMMITTED":
                return current
            if (
                attempt
                or current.get("last_error")
                or isinstance(error, ControlError)
                and error.status == 409
            ):
                raise
            if current["phase"] == "CHECK_CAPACITY":
                payload["free"] = await _observe(report)
            else:
                # Replaying the original plan fences recovery against a newer owner.
                path, payload = "/switch", plan
    raise AssertionError("Unreachable capacity reconciliation state")


async def switch_and_confirm(coordinator: Control, plan: SwitchPlan, report: LaunchReport) -> dict:
    """Drive one fenced manual switch, sampling the allocation after the source sleep ACKs."""
    payload = plan.model_dump(mode="json")
    revision = plan.expected_revision + 1
    path = f"/switch/status/{quote(plan.group, safe='')}"
    for attempt in range(2):
        state = await coordinator.call(path)
        phase_timeout = state.get("timeout_seconds", 60)
        if state["revision"] == revision and state["plan"] == payload:
            if state["phase"] in {"CHECK_CAPACITY", "COMMITTED", "ABORTED"}:
                break
        elif state["revision"] != plan.expected_revision:
            raise RuntimeError("Switch plan no longer owns the reported group revision")
        # A retry can join an existing soft drain before the instance commands execute.
        timeout = max(0, state.get("soft_until", 0) - time.time()) + 4 * phase_timeout + 20
        try:
            state = await coordinator.call("/switch", payload, timeout=timeout)
            break
        except (aiohttp.ClientError, TimeoutError, ControlError) as error:
            if attempt or (isinstance(error, ControlError) and error.status < 500):
                raise
            # After a lost reply the next iteration reads the durable phase before any replay.

    if state["revision"] != revision or state["plan"] != payload:
        raise RuntimeError("Coordinator returned a different switch operation")
    if state["phase"] == "CHECK_CAPACITY":
        state = await confirm_capacity(
            coordinator, plan.group, {**state, "timeout_seconds": phase_timeout}, report
        )
    if state["phase"] != "COMMITTED" or state["revision"] != revision or state["plan"] != payload:
        raise RuntimeError(
            f"Switch {plan.operation_id} did not commit: {state.get('last_error') or state['phase']}"
        )
    return state


async def _run(args: argparse.Namespace) -> int:
    report = LaunchReport.model_validate_json(args.report.read_bytes())
    key = os.environ["TRTLLM_RUNTIME_CONTROL_API_KEY"]
    async with aiohttp.ClientSession() as session:
        coordinator = Control(session, args.coordinator, key)
        if args.switch:
            plan = SwitchPlan.model_validate_json(args.switch.read_bytes())
            if plan.group != args.group:
                raise ValueError("Switch plan names a different resource group")
            state = await switch_and_confirm(coordinator, plan, report)
            print(json.dumps(state), flush=True)
            return 0
        if args.confirm_exit:
            if report.exit_step is None:
                raise ValueError("Confirming exit requires the named launch's Slurm exit_step")
            state = await coordinator.call(f"/switch/status/{quote(args.group, safe='')}")
            if state["revision"] != report.revision:
                raise ValueError("Exit report refers to a stale group revision")
            payload = dict(
                group=args.group,
                member=args.member,
                revision=report.revision,
                operation_id=args.confirm_exit,
                all_ranks_exited=True,
            )
            if (state["launch"] or {}).get("operation_id") == args.confirm_exit:
                launch_id = args.confirm_exit
                path = "/switch/launch_exited"
            elif (state["plan"] or {}).get("operation_id") == args.confirm_exit:
                launch_id = state.get("instance_launch_ids", {}).get(args.member)
                if not launch_id or args.member not in state["instances"]:
                    raise ValueError("No supervised instance generation for this participant")
                payload["instance_id"] = state["instances"][args.member]
                path = "/switch/confirm_exit"
            else:
                raise ValueError("Exit report operation does not own this reservation")
            await _verify_exit(report.exit_step, launch_id)
            await coordinator.call(path, payload)
            return 0
        if args.capacity:
            state = await coordinator.call(f"/switch/status/{quote(args.group, safe='')}")
            if state["phase"] != "CHECK_CAPACITY" or state["revision"] != report.revision:
                raise RuntimeError("Group is not awaiting capacity at the reported revision")
            await confirm_capacity(coordinator, args.group, state, report)
            return 0
        return await launch(
            coordinator, args.group, args.member, report, args.command, args.ready_timeout
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinator", required=True, help="Coordinator management URL")
    parser.add_argument("--group", required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--member")
    action.add_argument(
        "--switch", type=Path, metavar="PLAN", help="run a manual switch and confirm its capacity"
    )
    action.add_argument(
        "--capacity", action="store_true", help="confirm fresh HBM after source sleep"
    )
    parser.add_argument(
        "--confirm-exit", help="operation ID of a reserved launch whose Slurm step exited"
    )
    parser.add_argument(
        "--report", required=True, type=Path, help="JSON allocation and supervisor exit report"
    )
    parser.add_argument(
        "--ready-timeout", type=float, default=1800, help="seconds to wait for cold startup"
    )
    parser.add_argument(
        "command", nargs=argparse.REMAINDER, help="foreground MPI launcher and its arguments"
    )
    args = parser.parse_args()
    if args.command[:1] == ["--"]:
        args.command.pop(0)
    if (
        args.confirm_exit
        and not args.member
        or bool(args.command) == bool(args.capacity or args.switch or args.confirm_exit)
        or not math.isfinite(args.ready_timeout)
        or args.ready_timeout <= 0
    ):
        parser.error(
            "supply a worker command, --switch PLAN, --capacity, or --member with --confirm-exit; "
            "ready timeout must be positive"
        )
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
