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

"""Durable ownership and ordered switching of overlapping, independently launched MPI jobs."""

import asyncio
import hashlib
import json
import time
from collections.abc import Awaitable, Callable
from typing import Literal, Protocol, Self

import aiohttp
from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, model_validator

from .runtime_control_auth import (
    RuntimeControlReplayCache,
    build_runtime_control_auth_headers,
    validate_runtime_control_request,
)


class SwitchConflict(RuntimeError):
    """A request conflicts with the recorded owner, revision or physical occupancy."""


class _CommandRejected(SwitchConflict):
    """A fenced worker acknowledged completion and rejected its command."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Template(_Model):
    address: str = Field(min_length=1, pattern=r"^[^/\s]+:[0-9]+$")
    role: Literal["context", "generation"]
    gpu_uuids: tuple[str, ...] = Field(min_length=1)
    parked_tags: tuple[str, ...] = Field(min_length=1)

    @property
    def devices(self) -> set[str]:
        return set(self.gpu_uuids)

    @model_validator(mode="after")
    def _check_devices(self) -> Self:
        if len(self.devices) != len(self.gpu_uuids) or not all(self.gpu_uuids):
            raise ValueError("Each worker requires distinct physical GPU UUIDs")
        return self


class ResourceGroup(_Model):
    templates: dict[str, Template] = Field(min_length=1)
    profiles: dict[str, tuple[str, ...]] = Field(min_length=1)
    supervisor_address: str | None = Field(default=None, pattern=r"^[^/\s]+:[0-9]+$")
    primary: tuple[str, ...] = Field(min_length=1)
    timeout_seconds: float = Field(default=60.0, gt=0, le=3600)

    def devices(self, names: tuple[str, ...] | list[str]) -> set[str]:
        devices: set[str] = set()
        for name in names:
            if name not in self.templates:
                raise SwitchConflict(f"Unknown template {name}")
            assigned = self.templates[name].devices
            if devices.intersection(assigned):
                raise SwitchConflict("Templates on the same side overlap physical GPUs")
            devices.update(assigned)
        return devices

    @model_validator(mode="after")
    def _check_profiles(self) -> Self:
        members = [name for profile in self.profiles.values() for name in profile]
        if (
            not all(self.profiles)
            or len(members) != len(set(members))
            or set(members) != self.templates.keys()
            or not any(set(self.primary) == set(profile) for profile in self.profiles.values())
        ):
            raise ValueError("Profiles must partition the workers and include the primary profile")
        try:
            devices = self.devices(self.primary)
            if any(self.devices(profile) != devices for profile in self.profiles.values()):
                raise ValueError("Profiles in a group must cover identical physical GPUs")
        except SwitchConflict as exc:
            raise ValueError(str(exc)) from exc
        return self


class SwitchPlan(_Model):
    group: str = Field(min_length=1)
    expected_revision: int = Field(ge=0)
    operation_id: str = Field(min_length=1, max_length=128)
    sources: tuple[str, ...]
    targets: tuple[str, ...]


class SwitchTopology(_Model):
    """The supervisor's immutable deployment declaration within one cluster namespace."""

    groups: dict[str, ResourceGroup] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_deployment(self) -> Self:
        devices: set[str] = set()
        addresses: set[str] = set()
        if len({group.supervisor_address for group in self.groups.values()}) != 1:
            raise ValueError("A deployment must use one supervisor address")
        for name, group in self.groups.items():
            if not name or "/" in name:
                raise ValueError("Resource group names must be nonempty path components")
            assigned = {gpu for template in group.templates.values() for gpu in template.devices}
            if devices & assigned:
                raise ValueError("A physical GPU belongs to multiple resource groups")
            devices.update(assigned)
            for member, template in group.templates.items():
                if not member.strip():
                    raise ValueError("Template names must be nonempty")
                if template.address in addresses:
                    raise ValueError(f"Duplicate switch endpoint {template.address}")
                addresses.add(template.address)
        return self


class _Store(Protocol):
    async def prefix_revisions(self, prefix: str) -> dict[str, int]: ...
    async def read_revision(self, key: str) -> tuple[str | None, int]: ...
    async def compare_and_swap(self, key: str, expected: int, value: str) -> bool: ...


class InstanceControlError(SwitchConflict):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class InstanceClient:
    def __init__(self, api_key: str, supervisors: dict[str, str] | None = None) -> None:
        self._key = api_key
        self.supervisors = supervisors or {}

    async def __call__(
        self, server: str, action: str, params: dict, *, timeout: float | None = None
    ) -> dict:
        address = self.supervisors.get(server)
        timeout = timeout if timeout is not None else params.get("timeout_seconds", 60) + 5
        if address is not None:
            path = "/fleet/command"
            method = "POST"
            body = json.dumps({"worker": server, "action": action, "params": params}).encode()
            # Allow the supervisor to return the worker's own timeout response.
            timeout += 5
        else:
            address = server
            path = f"/standby/{action}"
            method = "GET" if action == "status" else "POST"
            body = b"" if method == "GET" else json.dumps(params).encode()
        return await self._request(address, method, path, body, timeout)

    async def capacity(
        self, address: str, group: str, revision: int, operation_id: str
    ) -> dict[str, int]:
        receipt = {"group": group, "revision": revision, "operation_id": operation_id}
        # The first capacity read may attach a Slurm step (300s) before sampling (15s).
        response = await self._request(
            address, "POST", "/fleet/capacity", json.dumps(receipt).encode(), 320
        )
        if (
            not isinstance(response, dict)
            or {key: response.get(key) for key in receipt} != receipt
            or type(response.get("revision")) is not int
        ):
            raise SwitchConflict("Supervisor returned a stale capacity receipt")
        free = response.get("free")
        if not isinstance(free, dict):
            raise SwitchConflict("Supervisor returned no physical GPU capacity")
        return free

    async def _request(
        self, address: str, method: str, path: str, body: bytes, timeout: float
    ) -> dict:
        headers = build_runtime_control_auth_headers(self._key, method, path, body)
        headers["Content-Type"] = "application/json"
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
            async with session.request(
                method, f"http://{address}{path}", headers=headers, data=body, allow_redirects=False
            ) as response:
                if response.status != 200:
                    raise InstanceControlError(
                        response.status,
                        f"{address}{path}: HTTP {response.status}: {(await response.text())[:512]}",
                    )
                return await response.json()


class SwitchTransactionCoordinator:
    """Single routing owner backed by compare-and-swap and fenced worker commands."""

    terminal = frozenset({"IDLE", "COMMITTED", "ABORTED"})

    def __init__(
        self,
        groups: dict[str, ResourceGroup],
        store: _Store,
        namespace: str,
        command: Callable[[str, str, dict], Awaitable[dict]],
        publish: Callable[[str, dict, bool], Awaitable[None]],
        *,
        measure_capacity: Callable[[str, int, str], Awaitable[dict[str, int]]] | None = None,
    ) -> None:
        self._store = store
        self._prefix = f"/trtllm-disagg/{namespace}/switch/"
        self._topology_key = f"/trtllm-disagg/{namespace}/switch-topology"
        self._topology_lock = asyncio.Lock()
        self._topology: SwitchTopology | None = None
        self._ready = False
        self._on_topology: Callable[[], Awaitable[None]] | None = None
        self._command = command
        self._measure_capacity = measure_capacity or self._sample_supervisor
        self._publish = publish
        self.groups: dict[str, ResourceGroup] = {}
        self.members: dict[str, tuple[str, str]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._fingerprints: dict[str, str] = {}
        if groups:
            self._install(SwitchTopology(groups=groups))
            self._ready = True

    def _install(self, topology: SwitchTopology) -> None:
        self.groups = topology.groups
        self._locks = {name: asyncio.Lock() for name in self.groups}
        for name, group in self.groups.items():
            for member, template in group.templates.items():
                self.members[template.address] = (name, member)
            self._fingerprints[name] = hashlib.sha256(
                json.dumps(group.model_dump(mode="json"), sort_keys=True).encode()
            ).hexdigest()
        if isinstance(self._command, InstanceClient):
            self._command.supervisors = {
                template.address: group.supervisor_address
                for group in self.groups.values()
                if group.supervisor_address
                for template in group.templates.values()
            }
        self._topology = topology

    @classmethod
    def for_registration(
        cls,
        store: _Store,
        namespace: str,
        api_key: str,
        publish: Callable[[str, dict, bool], Awaitable[None]],
        *,
        on_topology: Callable[[], Awaitable[None]] | None = None,
    ) -> Self:
        owner = cls({}, store, namespace, InstanceClient(api_key), publish)
        owner._on_topology = on_topology
        return owner

    async def _load_topology(self, proposal: SwitchTopology | None) -> None:
        if self._ready and proposal is None:
            return
        async with self._topology_lock:
            if self._topology is None:
                record, _ = await self._store.read_revision(self._topology_key)
                if record is None:
                    if proposal is None:
                        return
                    # Never adopt a namespace whose group records have no deployment declaration.
                    if not await self._store.prefix_revisions(self._prefix):
                        await self._store.compare_and_swap(
                            self._topology_key, 0, proposal.model_dump_json()
                        )
                    record, _ = await self._store.read_revision(self._topology_key)
                    if record is None:
                        raise SwitchConflict(
                            "Occupied namespace has no registered supervisor deployment"
                        )
                try:
                    topology = SwitchTopology.model_validate_json(record)
                except ValidationError as exc:
                    raise SwitchConflict(
                        "Stored deployment does not identify a compatible supervisor fleet"
                    ) from exc
                if any(not group.supervisor_address for group in topology.groups.values()):
                    raise SwitchConflict("Stored deployment has no supervisor control address")
                self._install(topology)
            if not self._ready:
                if self._on_topology:
                    await self._on_topology()
                self._ready = True
            if proposal is not None and self._topology != proposal:
                raise SwitchConflict("The namespace already has a different switch topology")

    async def restore_topology(self) -> None:
        await self._load_topology(None)

    async def register_topology(self, topology: SwitchTopology) -> dict:
        if any(not group.supervisor_address for group in topology.groups.values()):
            raise ValueError("Registration requires the supervisor control address")
        await self._load_topology(topology)
        return {"groups": sorted(self.groups)}

    async def _read(self, group: str) -> tuple[dict, int]:
        if group not in self.groups:
            raise SwitchConflict(f"Unknown switch group {group}")
        key = self._prefix + group
        encoded, version = await self._store.read_revision(key)
        if encoded is None:
            record = dict(
                revision=0,
                phase="IDLE",
                instances={},
                active=[],
                plan=None,
                confirmed={},
                command_timings={},
                routes={},
                route_revision=0,
                launch=None,
                committed_at=0.0,
                topology=self._fingerprints[group],
            )
            await self._store.compare_and_swap(key, 0, json.dumps(record))
            encoded, version = await self._store.read_revision(key)
        if encoded is None:
            raise SwitchConflict("Unable to establish durable switch ownership")
        record = json.loads(encoded)
        if record["topology"] != self._fingerprints[group]:
            raise SwitchConflict("Deployment differs from the durable group topology")
        return record, version

    async def _save(self, group: str, state: dict, version: int) -> None:
        if not await self._store.compare_and_swap(self._prefix + group, version, json.dumps(state)):
            raise SwitchConflict("Switch record changed; read and reconcile the current operation")

    async def status(self, group: str) -> dict:
        state, _ = await self._read(group)
        return {**state, "timeout_seconds": self.groups[group].timeout_seconds}

    async def instance_status(self, group: str, name: str, identity: str) -> dict:
        status = await self._command(self.groups[group].templates[name].address, "status", {})
        if status["instance_id"] != identity:
            raise SwitchConflict(f"Instance identity changed for {name}")
        return status

    async def switch(self, plan: SwitchPlan) -> dict:
        async with self._locks[plan.group]:
            state, version = await self._read(plan.group)
            requested = plan.model_dump(mode="json")
            if state["plan"] != requested:
                if state["plan"] and plan.operation_id == state["plan"]["operation_id"]:
                    raise SwitchConflict("Operation ID is already bound to a different switch plan")
                if (
                    state["phase"] not in self.terminal
                    or state["launch"]
                    or plan.expected_revision != state["revision"]
                ):
                    raise SwitchConflict("Resource group is busy or its revision has changed")
                cfg = self.groups[plan.group]
                profiles = list(map(frozenset, cfg.profiles.values()))
                sources, targets = frozenset(plan.sources), frozenset(plan.targets)
                if (
                    sources not in profiles
                    or targets not in profiles
                    or sources == targets
                    or len(sources) != len(plan.sources)
                    or len(targets) != len(plan.targets)
                ):
                    raise SwitchConflict(
                        "Switches must replace one complete named profile with another"
                    )
                if sources != set(state["active"]):
                    raise SwitchConflict("Source profile is no longer active")
                state.update(
                    plan=requested,
                    revision=state["revision"] + 1,
                    phase="PREFLIGHT",
                    confirmed={},
                    rejected={},
                    command_timings={},
                    last_error=None,
                )
                await self._save(plan.group, state, version)
            return await self._advance(plan.group)

    async def _preflight(self, group: str, state: dict) -> None:
        cfg = self.groups[group]
        plan = SwitchPlan.model_validate(state["plan"])
        for name in (*plan.targets, *plan.sources):
            identity = state["instances"].get(name)
            if not identity:
                raise SwitchConflict(f"Missing prewarmed instance {name}")
            status = await self.instance_status(plan.group, name, identity)
            if status["bound"] or status["group_revision"] >= state["revision"]:
                raise SwitchConflict(f"Unexpected lifecycle owner on {name}")
            if name in plan.targets:
                self._wake_requirement(state, name, cfg.templates[name])
                self._require_parked(name, cfg.templates[name], status)
            elif not self._serving(status):
                raise SwitchConflict(f"Source {name} is unavailable")

    @staticmethod
    def _serving(status: dict) -> bool:
        return (
            status["phase"] == "SERVING"
            and status["admission_open"]
            and status["transport_ready"]
            and not status["parked_tags"]
        )

    @staticmethod
    def _require_parked(name: str, template: Template, status: dict) -> None:
        if (
            status["phase"] != "PARKED"
            or status["admission_open"]
            or not set(template.parked_tags) <= set(status["parked_tags"])
        ):
            raise SwitchConflict(f"{name} has not parked all deployment-required tags")

    async def _issue(self, group: str, state: dict, name: str, action: str) -> None:
        identity = state["instances"][name]
        payload = dict(
            operation_id=state["plan"]["operation_id"],
            group_revision=state["revision"],
            expected_instance_id=identity,
            command_id=f"{state['revision']}-{action}-{name}",
        )
        if action == "sleep":
            payload["tags"] = list(self.groups[group].templates[name].parked_tags)
        if action in {"drain", "sleep", "wake"}:
            payload["timeout_seconds"] = self.groups[group].timeout_seconds
        reply = await self._command(self.groups[group].templates[name].address, action, payload)
        if reply["instance_id"] != identity:
            raise SwitchConflict(f"Wrong instance acknowledged {action} on {name}")
        if (
            reply["operation_id"] != payload["operation_id"]
            or reply["group_revision"] != state["revision"]
            or reply["bound"] != (action != "finish")
        ):
            raise SwitchConflict(f"Stale acknowledgement of {action} on {name}")
        if reply.get("last_error") and not reply.get("active_command_id"):
            raise _CommandRejected(f"{action} on {name}: {reply['last_error']}")
        if reply.get("active_command_id"):
            raise SwitchConflict(
                f"{action} on {name}: {reply.get('last_error') or 'still running'}"
            )
        if action == "sleep":
            self._require_parked(name, self.groups[group].templates[name], reply)
        elif action == "wake" and (
            reply["phase"] != "RUNTIME_READY"
            or reply["parked_tags"]
            or not reply["transport_ready"]
            or reply["admission_open"]
        ):
            raise SwitchConflict(f"{name} did not restore memory and transport")
        elif action == "drain" and (
            reply["phase"] != "DRAINED" or reply["remaining_count"] or reply["admission_open"]
        ):
            raise SwitchConflict(f"{name} has outstanding requests")
        elif action in {"activate", "cancel_drain"} and not self._serving(reply):
            raise SwitchConflict(f"{name} did not reopen admission")

    async def _run_phase(self, group: str, state: dict, names: list[str], action: str) -> None:
        """Submit concurrent Job-local commands, journaling each reply before the next phase."""

        async def issue(name: str) -> tuple[str, dict | None, Exception | None]:
            started = time.monotonic()
            try:
                await self._issue(group, state, name, action)
                return (
                    name,
                    {
                        "confirmed_at": time.time(),
                        "rpc_seconds": time.monotonic() - started,
                    },
                    None,
                )
            except (aiohttp.ClientError, TimeoutError, SwitchConflict) as exc:
                return name, None, exc

        tasks = [asyncio.create_task(issue(name)) for name in names]
        errors = []
        try:
            for done in asyncio.as_completed(tasks):
                name, result, error = await done
                current, version = await self._read(group)
                if current["revision"] != state["revision"] or current["phase"] != state["phase"]:
                    raise SwitchConflict("Command response belongs to an earlier switch phase")
                if error is not None:
                    errors.append(f"{state['phase']} {name}: {error}")
                    current["last_error"] = errors[-1]
                    if isinstance(error, _CommandRejected):
                        current.setdefault("rejected", {}).setdefault(action, {})[name] = str(error)
                else:
                    confirmed = current["confirmed"].setdefault(action, [])
                    if name not in confirmed:
                        confirmed.append(name)
                    current["command_timings"].setdefault(action, {}).setdefault(name, result)
                await self._save(group, current, version)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        if errors:
            raise SwitchConflict("; ".join(errors))

    async def _advance(self, group: str) -> dict:
        while True:
            state, version = await self._read(group)
            phase = state["phase"]
            if phase in self.terminal:
                return state
            sources, targets = state["plan"]["sources"], state["plan"]["targets"]
            calls = {
                "BIND": ("bind", targets + sources, "WITHDRAW"),
                "DRAIN": ("drain", sources, "SLEEP"),
                "SLEEP": ("sleep", sources, "CHECK_CAPACITY"),
                "WAKE": ("wake", targets, "ACTIVATE"),
                "ACTIVATE": ("activate", targets, "PUBLISH"),
                "FINISH": ("finish", targets + sources, "COMMITTED"),
                "CANCEL": ("cancel_drain", sources, "RESTORE_SOURCE"),
                "ABORT_FINISH": ("finish", targets + sources, "ABORTED"),
            }
            if phase in calls:
                action, names, next_phase = calls[phase]
                confirmed = state["confirmed"].setdefault(action, [])
                remaining = [name for name in names if name not in confirmed]
                if remaining:
                    try:
                        await self._run_phase(group, state, remaining, action)
                    except SwitchConflict:
                        if phase not in {"DRAIN", "SLEEP"} or not await self._cancel_if_safe(group):
                            raise
                    continue
                state.update(phase=next_phase, last_error=None)
            elif phase == "PREFLIGHT":
                try:
                    await self._preflight(group, state)
                except (aiohttp.ClientError, OSError, SwitchConflict) as exc:
                    state.update(phase="ABORTED", last_error=str(exc))
                    await self._save(group, state, version)
                    raise
                state["phase"] = "BIND"
            elif phase == "CHECK_CAPACITY":
                try:
                    free = await self._check_capacity(group, state)
                except (aiohttp.ClientError, OSError, SwitchConflict) as exc:
                    state["last_error"] = str(exc) or type(exc).__name__
                    await self._save(group, state, version)
                    raise
                state.update(phase="WAKE", free_after_sleep=free, last_error=None)
            elif phase == "WITHDRAW":
                state.update(routes={}, phase="UNPUBLISH")
            elif phase == "UNPUBLISH":
                await self._publish(group, state, False)
                state["phase"] = "DRAIN"
            elif phase in {"PUBLISH", "RESTORE_SOURCE"}:
                publish = targets if phase == "PUBLISH" else sources
                for name in publish:
                    snapshot = await self.instance_status(group, name, state["instances"][name])
                    if not self._serving(snapshot):
                        raise SwitchConflict(f"{name} lost readiness before group publication")
                state["routes"] = dict.fromkeys(publish, "open")
                state["phase"] = "PUBLISH_ACK" if phase == "PUBLISH" else "RESTORE_ACK"
            elif phase in {"PUBLISH_ACK", "RESTORE_ACK"}:
                await self._publish(group, state, True)
                state.update(active=list(state["routes"]), route_revision=state["revision"])
                if phase == "PUBLISH_ACK":
                    state.update(phase="FINISH", committed_at=time.time())
                else:
                    state["phase"] = "ABORT_FINISH"
            else:
                raise SwitchConflict(f"Unknown durable phase {phase}")
            await self._save(group, state, version)

    async def resume(self, group: str) -> dict:
        await self._read(group)
        async with self._locks[group]:
            state = await self.status(group)
            if state["phase"] not in self.terminal and state["phase"] != "PREFLIGHT":
                for name in (*state["plan"]["sources"], *state["plan"]["targets"]):
                    observed = await self.instance_status(group, name, state["instances"][name])
                    if name in state["routes"] and not self._serving(observed):
                        raise SwitchConflict(f"Recovering route {name} is no longer ready")
                await self._publish(group, state, False)
            return await self._advance(group)

    async def _sample_supervisor(
        self, group: str, revision: int, operation_id: str
    ) -> dict[str, int]:
        address = self.groups[group].supervisor_address
        if not address or not isinstance(self._command, InstanceClient):
            raise SwitchConflict("No capacity reader for this group")
        return await self._command.capacity(address, group, revision, operation_id)

    async def _check_capacity(self, group: str, state: dict) -> dict[str, int]:
        plan = state["plan"]
        config = self.groups[group]
        for name in plan["sources"]:
            status = await self.instance_status(group, name, state["instances"][name])
            self._require_parked(name, config.templates[name], status)
            if (
                not status["bound"]
                or status["group_revision"] != state["revision"]
                or status["operation_id"] != plan["operation_id"]
            ):
                raise SwitchConflict(f"Parked source {name} belongs to a different switch")
        free = await self._measure_capacity(group, state["revision"], plan["operation_id"])
        if (
            not isinstance(free, dict)
            or set(free) != config.devices(plan["targets"])
            or any(type(n) is not int or n < 0 for n in free.values())
        ):
            raise SwitchConflict("Supervisor must report fresh free HBM for every assigned GPU")
        for target in plan["targets"]:
            need = self._wake_requirement(state, target, config.templates[target])
            if any(free[gpu] < size for gpu, size in need.items()):
                raise SwitchConflict("Measured free HBM is below the per-GPU requirement")
        return free

    @staticmethod
    def _wake_requirement(state: dict, member: str, template: Template) -> dict[str, int]:
        measurement = state.get("hbm_measurements", {}).get(member, {})
        need = measurement.get("wake_bytes", {})
        if (
            measurement.get("instance_id") != state["instances"][member]
            or set(need) != template.devices
            or any(type(n) is not int or n <= 0 for n in need.values())
        ):
            raise SwitchConflict("Missing measured wake requirement for the current instance")
        return need

    async def _cancel_if_safe(self, group: str) -> bool:
        state, version = await self._read(group)
        phase = state["phase"]
        if phase not in {"DRAIN", "SLEEP"}:
            return False
        action = phase.lower()
        sources = state["plan"]["sources"]
        answered = set(state["confirmed"].get(action, ())) | set(
            state.get("rejected", {}).get(action, ())
        )
        # A timed-out RPC may still arrive. Only an acknowledged command is fenced by the
        # worker's replay cache when the admission gate is reopened.
        if set(sources) != answered:
            return False
        for source in sources:
            status = await self.instance_status(group, source, state["instances"][source])
            if (
                not status.get("can_cancel")
                or status.get("active_command_id")
                or status["group_revision"] != state["revision"]
                or status["operation_id"] != state["plan"]["operation_id"]
                or not status["bound"]
            ):
                return False
        state.update(phase="CANCEL")
        await self._save(group, state, version)
        return True

    async def reserve_launch(
        self,
        group: str,
        member: str,
        expected_revision: int,
        operation_id: str,
        free: dict[str, int],
    ) -> dict:
        """Reserve one new worker. Occupied members require whole-fleet shutdown."""
        async with self._locks[group]:
            state, version = await self._read(group)
            config = self.groups[group]
            template = config.templates[member]
            if (
                state["phase"] not in self.terminal
                or state["launch"]
                or state["revision"] != expected_revision
            ):
                raise SwitchConflict("Cold start conflicts with a resource-group owner")
            reserved = template.devices
            if member in state["instances"] or state["active"]:
                raise SwitchConflict("Cannot launch into an occupied deployment")
            open_primary = member in config.primary
            for name, peer in config.templates.items():
                if name == member or not reserved & peer.devices:
                    continue
                identity = state["instances"].get(name)
                if identity:
                    self._require_parked(
                        name, peer, await self.instance_status(group, name, identity)
                    )
                elif open_primary and name not in config.primary:
                    raise SwitchConflict(f"Prepare standby {name} before starting primary")
            if set(free) != reserved or any(type(n) is not int or n <= 0 for n in free.values()):
                raise SwitchConflict(
                    "Cold start requires fresh available HBM on every assigned GPU"
                )
            state["revision"] += 1
            state["launch"] = dict(
                member=member, operation_id=operation_id, free_before=free, primary=open_primary
            )
            await self._save(group, state, version)
            return dict(
                group=group,
                revision=state["revision"],
                operation_id=operation_id,
                member=member,
                gpu_uuids=sorted(reserved),
                measure_hbm=len(config.profiles) > 1,
                address=template.address,
                primary=open_primary,
                parked_tags=list(template.parked_tags),
                timeout_seconds=config.timeout_seconds,
            )

    @staticmethod
    def _record_hbm(
        state: dict,
        member: str,
        identity: str,
        template: Template,
        measured: dict[str, dict[str, int]] | None,
    ) -> None:
        keys = ("cold_bytes", "wake_bytes", "parked_growth_bytes")
        if (
            measured is None
            or set(measured) != set(keys)
            or any(set(values) != template.devices for values in measured.values())
        ):
            raise SwitchConflict("Missing bootstrap HBM measurements for every physical GPU")
        if any(
            type(n) is not int or n < 0 for values in measured.values() for n in values.values()
        ):
            raise SwitchConflict("Invalid bootstrap HBM byte counts")
        cold, wake, parked = (measured[key] for key in keys)
        before = state["launch"]["free_before"]
        if any(
            cold[gpu] <= 0
            or wake[gpu] <= 0
            or max(cold[gpu], wake[gpu] + parked[gpu]) > before[gpu]
            for gpu in template.devices
        ):
            raise SwitchConflict("Invalid bootstrap HBM measurements or insufficient reserve")
        state.setdefault("hbm_measurements", {})[member] = {"instance_id": identity, **measured}

    async def complete_launch(
        self,
        group: str,
        member: str,
        revision: int,
        operation_id: str,
        instance_id: str,
        free: dict[str, int],
        measured_hbm: dict[str, dict[str, int]] | None = None,
    ) -> dict:
        async with self._locks[group]:
            state, version = await self._read(group)
            permit = state["launch"]
            ident = dict(
                member=member, operation_id=operation_id, revision=revision, instance_id=instance_id
            )
            if not permit and state.get("last_launch") == ident and state["revision"] == revision:
                await self._publish(group, state, True)
                return state
            if (
                not permit
                or permit["member"] != member
                or permit["operation_id"] != operation_id
                or state["revision"] != revision
            ):
                raise SwitchConflict("Cold-start permit does not match")
            cfg = self.groups[group]
            member_cfg = cfg.templates[member]
            status = await self.instance_status(group, member, instance_id)
            if (
                status.get("launch_id") != operation_id
                or status["bound"]
                or status["operation_id"] != operation_id
                or status["group_revision"] != revision
            ):
                raise SwitchConflict("Instance did not finish the lifecycle for this launch permit")
            if len(cfg.profiles) > 1:
                self._record_hbm(state, member, instance_id, member_cfg, measured_hbm)
            if permit["primary"]:
                if not self._serving(status):
                    raise SwitchConflict("Primary has not completed warmup")
            else:
                self._require_parked(member, member_cfg, status)
                growth = state["hbm_measurements"][member]["parked_growth_bytes"]
                if any(
                    permit["free_before"][gpu] - free.get(gpu, -1) > growth[gpu]
                    for gpu in member_cfg.devices
                ):
                    raise SwitchConflict("Parked HBM exceeds the measured per-GPU growth")
            if any(free.get(gpu, -1) < 0 for gpu in member_cfg.devices):
                raise SwitchConflict("Missing observed free HBM after startup")
            state["instances"][member] = instance_id
            state.setdefault("instance_launch_ids", {})[member] = operation_id
            if permit["primary"]:
                if all(n in state["instances"] for n in cfg.primary):
                    for n in cfg.primary:
                        s = await self.instance_status(group, n, state["instances"][n])
                        if not self._serving(s):
                            raise SwitchConflict("Primary set is not ready")
                    state.update(
                        active=list(cfg.primary),
                        routes=dict.fromkeys(cfg.primary, "open"),
                        route_revision=revision,
                    )
            state.update(launch=None, last_launch=ident)
            await self._save(group, state, version)
            await self._publish(group, state, True)
            return state

    async def fail_launch(
        self, group: str, member: str, revision: int, operation_id: str, error: str
    ) -> dict:
        """Record failure while retaining ownership of GPUs whose occupancy is unknown."""
        async with self._locks[group]:
            state, version = await self._read(group)
            permit = state["launch"]
            if (
                not permit
                or permit["member"] != member
                or permit["operation_id"] != operation_id
                or state["revision"] != revision
            ):
                raise SwitchConflict("Failure does not match the current cold-start reservation")
            permit["last_error"] = error
            await self._save(group, state, version)
            return state

    async def abandon_launch(
        self,
        group: str,
        member: str,
        revision: int,
        operation_id: str,
        all_ranks_exited: Literal[True],
    ) -> dict:
        """Release a failed cold-start reservation on a signed supervisor exit confirmation."""
        async with self._locks[group]:
            state, version = await self._read(group)
            permit = state["launch"]
            if (
                not all_ranks_exited
                or not permit
                or permit["member"] != member
                or permit["operation_id"] != operation_id
                or state["revision"] != revision
            ):
                raise SwitchConflict("Exit confirmation does not match the cold-start reservation")
            state["launch"] = None
            await self._save(group, state, version)
            return state

    async def fleet_exited(self, report: "_FleetExit") -> dict:
        """Clear a group only after the supervisor witnessed every rank of its generation exit."""
        group = report.group
        receipt = report.model_dump(mode="json")
        async with self._locks[group]:
            state, version = await self._read(group)
            if state["revision"] == report.revision + 1 and state.get("last_fleet_exit") == receipt:
                await self._publish(group, state, True)
                return state
            if state["revision"] != report.revision:
                raise SwitchConflict("Fleet exit does not match the deployment revision")
            if not state["instances"] and not state["launch"]:
                raise SwitchConflict("There is no recorded fleet generation to release")
            witnessed = {
                name: (proof.instance_id, proof.launch_id)
                for name, proof in report.instances.items()
            }
            expected = {
                name: (identity, state.get("instance_launch_ids", {}).get(name))
                for name, identity in state["instances"].items()
            }
            if expected != witnessed:
                raise SwitchConflict(
                    "Every recorded instance and launch generation needs an exit witness"
                )
            pending = state["launch"]
            if (pending is None) != (report.launch is None) or (
                pending
                and report.launch
                and (pending["member"], pending["operation_id"])
                != (report.launch.member, report.launch.operation_id)
            ):
                raise SwitchConflict("Pending cold launch does not match the exit witness")
            revision = report.revision + 1
            empty = dict(
                revision=revision,
                phase="IDLE",
                instances={},
                active=[],
                plan=None,
                confirmed={},
                command_timings={},
                routes={},
                route_revision=revision,
                launch=None,
                committed_at=0.0,
                topology=state["topology"],
                last_fleet_exit=receipt,
            )
            await self._save(group, empty, version)
            await self._publish(group, empty, True)
            return empty


class _Operation(_Model):
    group: str
    revision: int = Field(ge=0)
    operation_id: str = Field(min_length=1, max_length=128)


class _Launch(_Operation):
    free: dict[str, StrictInt]
    member: str


class _Launched(_Launch):
    measured_hbm: dict[str, dict[str, StrictInt]] | None = None
    instance_id: str = Field(min_length=1)


class _FailedLaunch(_Operation):
    member: str
    error: str = Field(min_length=1, max_length=2048)


class _Exited(_Operation):
    member: str
    all_ranks_exited: Literal[True]


class _ResidentExit(_Model):
    instance_id: str = Field(min_length=1)
    launch_id: str | None
    all_ranks_exited: Literal[True]


class _PendingExit(_Model):
    member: str = Field(min_length=1)
    operation_id: str = Field(min_length=1)
    all_ranks_exited: Literal[True]


class _FleetExit(_Operation):
    instances: dict[str, _ResidentExit]
    launch: _PendingExit | None


def mount_switch_routes(
    app: FastAPI, transactions: SwitchTransactionCoordinator, api_key: str
) -> None:
    """Install authenticated coordinator operations on the deployment control listener."""
    cache = RuntimeControlReplayCache()

    async def authenticate(request: Request) -> None:
        try:
            validate_runtime_control_request(
                api_key,
                request.method,
                request.url.path,
                await request.body(),
                request.headers,
                cache,
            )
        except ValueError as exc:
            raise HTTPException(401, str(exc)) from exc

    async def restore() -> None:
        try:
            await transactions.restore_topology()
        except SwitchConflict as exc:
            raise HTTPException(409, str(exc)) from exc

    deps = [Depends(authenticate), Depends(restore)]

    async def execute(call: Awaitable[dict]) -> dict:
        try:
            return await call
        except (SwitchConflict, KeyError) as exc:
            raise HTTPException(409, str(exc)) from exc
        except (aiohttp.ClientError, TimeoutError) as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.post("/switch/topology", dependencies=[Depends(authenticate)])
    async def register(topology: SwitchTopology) -> dict:
        try:
            return await execute(transactions.register_topology(topology))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/switch/topology", dependencies=deps)
    async def topology() -> dict:
        if not transactions.groups:
            raise HTTPException(404, "No registered fleet")
        return SwitchTopology(groups=transactions.groups).model_dump(mode="json")

    @app.post("/switch", dependencies=deps)
    async def switch(plan: SwitchPlan) -> dict:
        return await execute(transactions.switch(plan))

    @app.get("/switch/status/{group}", dependencies=deps)
    async def status(group: str) -> dict:
        return await execute(transactions.status(group))

    @app.post("/switch/launch", dependencies=deps)
    async def reserve(request: _Launch) -> dict:
        return await execute(
            transactions.reserve_launch(
                request.group,
                request.member,
                request.revision,
                request.operation_id,
                request.free,
            )
        )

    @app.post("/switch/launched", dependencies=deps)
    async def launched(result: _Launched) -> dict:
        return await execute(transactions.complete_launch(**result.model_dump()))

    @app.post("/switch/launch_failed", dependencies=deps)
    async def failed(result: _FailedLaunch) -> dict:
        return await execute(transactions.fail_launch(**result.model_dump()))

    @app.post("/switch/fleet_exited", dependencies=deps)
    async def fleet_exited(report: _FleetExit) -> dict:
        return await execute(transactions.fleet_exited(report))

    @app.post("/switch/launch_exited", dependencies=deps)
    async def exited(result: _Exited) -> dict:
        return await execute(transactions.abandon_launch(**result.model_dump()))
