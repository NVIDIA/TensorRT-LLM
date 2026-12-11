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
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from .runtime_control_auth import (
    RuntimeControlReplayCache,
    build_runtime_control_auth_headers,
    validate_runtime_control_request,
)
from .topology_autoscaler import TopologyPolicyConfig


class SwitchConflict(RuntimeError):
    """A request conflicts with the recorded owner, revision or physical occupancy."""


class _CommandRejected(SwitchConflict):
    """A fenced worker acknowledged completion and rejected its command."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Template(_Model):
    control_transport: Literal["http", "grpc"] = "http"
    control_address: str | None = Field(default=None, min_length=1, pattern=r"^[^/\s]+:[0-9]+$")
    address: str = Field(min_length=1, pattern=r"^[^/\s]+:[0-9]+$")
    role: Literal["context", "generation"]
    # Per physical UUID, calibrated peak HBM required at cold start and at wake, respectively.
    cold_bytes: dict[str, int] = Field(default_factory=dict)
    wake_bytes: dict[str, int] = Field(default_factory=dict)
    gpu_uuids: tuple[str, ...] = ()
    parked_tags: tuple[str, ...] = Field(min_length=1)
    probe: bool = False

    @property
    def devices(self) -> set[str]:
        return set(self.gpu_uuids or self.cold_bytes)

    @model_validator(mode="after")
    def _check_devices(self) -> Self:
        if self.gpu_uuids:
            if (
                self.cold_bytes
                or self.wake_bytes
                or len(self.devices) != len(self.gpu_uuids)
                or not all(self.gpu_uuids)
            ):
                raise ValueError(
                    "gpu_uuids must be unique and supplied instead of calibrated byte counts"
                )
            return self
        if not self.cold_bytes or self.cold_bytes.keys() != self.wake_bytes.keys():
            raise ValueError("cold_bytes and wake_bytes must cover the same physical GPU UUIDs")
        if any(
            not gpu or size <= 0
            for costs in (self.cold_bytes, self.wake_bytes)
            for gpu, size in costs.items()
        ):
            raise ValueError("GPU identities and positive measured byte counts are required")
        return self


class ResourceGroup(_Model):
    templates: dict[str, Template] = Field(min_length=1)
    reserve_bytes: int = Field(ge=0)
    profiles: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    supervisor_address: str | None = Field(default=None, pattern=r"^[^/\s]+:[0-9]+$")
    # Optional adoption of an existing deployment with supervisor-verified instance identities.
    initial_revision: int = Field(default=0, ge=0)
    initial_instances: dict[str, str] = Field(default_factory=dict)
    initial_active: tuple[str, ...] = ()
    primary: tuple[str, ...] = Field(min_length=1)
    soft_drain_seconds: float = Field(default=0, ge=0)
    timeout_seconds: float = Field(default=60, gt=0, le=3600)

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
    def _check_initial(self) -> Self:
        if (
            self.initial_instances.keys() - self.templates.keys()
            or set(self.initial_active) - self.initial_instances.keys()
            or any(not value for value in self.initial_instances.values())
            or any(self.templates[n].gpu_uuids for n in self.initial_instances)
        ):
            raise ValueError("Initial placement must identify each adopted instance")
        try:
            self.devices(self.initial_active)
            devices = self.devices(self.primary)
            if self.profiles:
                members = [name for profile in self.profiles.values() for name in profile]
                if (
                    not all(self.profiles)
                    or len(members) != len(set(members))
                    or set(members) != self.templates.keys()
                    or not any(
                        set(profile) == set(self.primary) for profile in self.profiles.values()
                    )
                    or any(self.devices(profile) != devices for profile in self.profiles.values())
                ):
                    raise ValueError(
                        "Named profiles must partition templates, cover identical GPUs and include the primary profile"
                    )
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
    policy: dict[str, TopologyPolicyConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_deployment(self) -> Self:
        devices: set[str] = set()
        addresses: set[str] = set()
        controls: set[tuple[str, str]] = set()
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
                control = template.control_transport, template.control_address or template.address
                if control in controls:
                    raise ValueError("Each template must have a distinct worker control endpoint")
                controls.add(control)
        for name, cfg in self.policy.items():
            if name not in self.groups:
                raise ValueError(f"Unknown topology policy group {name}")
            group = self.groups[name]
            if group.profiles:
                raise ValueError("Named profile groups support operator-initiated switches only")
            try:
                if group.devices(cfg.latency_templates) != group.devices(cfg.throughput_templates):
                    raise ValueError(f"Topology policy profiles in {name} must cover the same GPUs")
            except SwitchConflict as exc:
                raise ValueError(str(exc)) from exc
        return self

    def equivalent(self, other: Self) -> bool:
        # The wire format uses arrays for sets of participants and allocation tags.
        def normalized(deployment: SwitchTopology) -> dict:
            obj = deployment.model_dump(mode="json")
            for group in obj["groups"].values():
                for profile in group["profiles"].values():
                    profile.sort()
                for key in ("initial_active", "primary"):
                    group[key].sort()
                for template in group["templates"].values():
                    template["parked_tags"].sort()
            for config in obj["policy"].values():
                for key in ("latency_templates", "throughput_templates"):
                    config[key].sort()
            return obj

        return normalized(self) == normalized(other)


class _Store(Protocol):
    async def prefix_revisions(self, prefix: str) -> dict[str, int]: ...
    async def read_revision(self, key: str) -> tuple[str | None, int]: ...
    async def compare_and_swap(self, key: str, expected: int, value: str) -> bool: ...


class InstanceControlError(SwitchConflict):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class InstanceClient:
    def __init__(self, api_key: str, endpoints: dict[str, tuple[str, str]] | None = None) -> None:
        self._key = api_key
        self._endpoints = endpoints or {}

    def set_endpoints(self, endpoints: dict[str, tuple[str, str]]) -> None:
        self._endpoints = endpoints

    async def __call__(
        self, server: str, action: str, params: dict, *, timeout: float | None = None
    ) -> dict:
        transport, address = self._endpoints.get(server, ("http", server))
        timeout = timeout if timeout is not None else params.get("timeout_seconds", 60) + 5
        if transport == "grpc":
            return await self._grpc(address, action, params, timeout)
        if transport == "supervisor":
            path = "/fleet/command"
            method = "POST"
            body = json.dumps({"worker": server, "action": action, "params": params}).encode()
            # Allow the supervisor to return the worker's own timeout response.
            timeout += 5
        elif transport == "http":
            path = f"/standby/{action}"
            method = "GET" if action == "status" else "POST"
            body = b"" if method == "GET" else json.dumps(params).encode()
        else:
            raise ValueError(f"Unknown standby control transport {transport}")
        headers = build_runtime_control_auth_headers(self._key, method, path, body)
        headers["Content-Type"] = "application/json"
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
            async with session.request(
                method, f"http://{address}{path}", headers=headers, data=body, allow_redirects=False
            ) as response:
                if response.status != 200:
                    raise InstanceControlError(
                        response.status,
                        f"{address} {action}: HTTP {response.status}: "
                        f"{(await response.text())[:512]}",
                    )
                return await response.json()

    async def _grpc(self, address: str, action: str, params: dict, timeout: float) -> dict:
        # The HTTP fleet can run without the optional OpenEngine dependencies.
        import grpc

        from tensorrt_llm.grpc.openengine.bindings import (
            openengine_pb2_grpc,
            server_pb2,
            standby_pb2,
            standby_pb2_grpc,
        )
        from tensorrt_llm.grpc.openengine.standby import (
            CAPABILITY_KEY,
            PROTOCOL_VERSION,
            SERVICE_NAME,
        )

        if action == "status":
            method = "Status"
            request = standby_pb2.StandbyStatusRequest()
        else:
            method = "Execute"
            fields = dict(params)
            if "tags" in fields:
                fields["tags"] = standby_pb2.StandbyCommand.Tags(values=fields["tags"])
            request = standby_pb2.StandbyCommand(
                action=standby_pb2.StandbyAction.Value(f"STANDBY_ACTION_{action.upper()}"), **fields
            )
        try:
            async with asyncio.timeout(timeout), grpc.aio.insecure_channel(address) as channel:
                info = await openengine_pb2_grpc.ControlStub(channel).GetServerInfo(
                    server_pb2.GetServerInfoRequest()
                )
                if (
                    CAPABILITY_KEY not in info.extra
                    or info.extra[CAPABILITY_KEY] != PROTOCOL_VERSION
                ):
                    raise InstanceControlError(
                        404, f"{address} does not advertise standby control v{PROTOCOL_VERSION}"
                    )
                headers = build_runtime_control_auth_headers(
                    self._key,
                    "POST",
                    f"/{SERVICE_NAME}/{method}",
                    request.SerializeToString(deterministic=True),
                )
                stub = standby_pb2_grpc.StandbyStub(channel)
                response = await getattr(stub, method)(request, metadata=list(headers.items()))
        except grpc.aio.AioRpcError as error:
            status = {
                grpc.StatusCode.UNAUTHENTICATED: 401,
                grpc.StatusCode.PERMISSION_DENIED: 403,
                grpc.StatusCode.UNIMPLEMENTED: 404,
                grpc.StatusCode.INVALID_ARGUMENT: 400,
                grpc.StatusCode.FAILED_PRECONDITION: 409,
                grpc.StatusCode.UNAVAILABLE: 503,
                grpc.StatusCode.DEADLINE_EXCEEDED: 504,
            }.get(error.code(), 500)
            raise InstanceControlError(
                status, f"{address} {action}: {error.code().name}: {error.details()}"
            ) from error
        # Protobuf JSON casts uint64 to a string and omits boolean defaults.
        return {
            field.name: list(response.parked_tags)
            if field.name == "parked_tags"
            else getattr(response, field.name)
            for field in response.DESCRIPTOR.fields
            if not field.has_presence or response.HasField(field.name)
        }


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
        policy_config: dict | None = None,
    ) -> None:
        self._store = store
        self._prefix = f"/trtllm-disagg/{namespace}/switch/"
        self._topology_key = f"/trtllm-disagg/{namespace}/switch-topology"
        self._topology_lock = asyncio.Lock()
        self._topology: SwitchTopology | None = None
        self._ready = False
        self._on_topology: Callable[[], Awaitable[None]] | None = None
        self._native_router = False
        self._command = command
        self._publish = publish
        self.groups: dict[str, ResourceGroup] = {}
        self.members: dict[str, tuple[str, str]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._fingerprints: dict[str, tuple[str, ...]] = {}
        self.policy_config = policy_config or {}
        if groups:
            self._install(SwitchTopology(groups=groups, policy=self.policy_config))
            self._ready = True

    def _install(self, topology: SwitchTopology) -> None:
        self.groups = topology.groups
        self.policy_config = topology.policy
        self._locks = {name: asyncio.Lock() for name in self.groups}
        for name, group in self.groups.items():
            for member, template in group.templates.items():
                self.members[template.address] = (name, member)
            self._fingerprints[name] = self._fingerprint(group)
        if isinstance(self._command, InstanceClient):
            self._command.set_endpoints(
                {
                    template.address: (
                        ("supervisor", group.supervisor_address)
                        if group.supervisor_address
                        else (
                            template.control_transport,
                            template.control_address or template.address,
                        )
                    )
                    for group in self.groups.values()
                    for template in group.templates.values()
                }
            )
        self._topology = topology

    @staticmethod
    def _fingerprint(group: ResourceGroup) -> tuple[str, ...]:
        topology = group.model_dump()
        if not group.profiles:
            topology.pop("profiles")
        if group.supervisor_address is None:
            topology.pop("supervisor_address")
        # Retain the durable fingerprint of existing HTTP-only deployments.
        for endpoint in topology["templates"].values():
            if not endpoint["gpu_uuids"]:
                endpoint.pop("gpu_uuids")
            if endpoint["control_transport"] == "http":
                endpoint.pop("control_transport")
            if endpoint["control_address"] is None:
                endpoint.pop("control_address")

        # Older records encoded the omitted float defaults as 0 and 60. Explicitly supplied
        # defaults produced 0.0 and 60.0. Both represent the same resource group.
        def representations(value: float, default: int) -> tuple:
            return (float(value), default) if value == default else (float(value),)

        return tuple(
            hashlib.sha256(
                json.dumps(
                    {**topology, "soft_drain_seconds": drain, "timeout_seconds": timeout},
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            for drain in representations(group.soft_drain_seconds, 0)
            for timeout in representations(group.timeout_seconds, 60)
        )

    @classmethod
    def for_registration(
        cls,
        store: _Store,
        namespace: str,
        api_key: str,
        publish: Callable[[str, dict, bool], Awaitable[None]],
        *,
        on_topology: Callable[[], Awaitable[None]] | None = None,
        native_router: bool = False,
    ) -> Self:
        owner = cls({}, store, namespace, InstanceClient(api_key), publish)
        owner._on_topology = on_topology
        owner._native_router = native_router
        return owner

    def _validate_transport(self, topology: SwitchTopology) -> None:
        if self._native_router and any(
            endpoint.control_transport == "grpc"
            and endpoint.control_address in {None, endpoint.address}
            for group in topology.groups.values()
            for endpoint in group.templates.values()
        ):
            raise ValueError(
                "Native routing needs a distinct gRPC control_address and HTTP data address"
            )

    async def _load_topology(self, proposal: SwitchTopology | None) -> None:
        if self._ready and proposal is None:
            return
        async with self._topology_lock:
            if self._topology is None:
                record, _ = await self._store.read_revision(self._topology_key)
                if record is None:
                    if proposal is None:
                        return
                    self._validate_transport(proposal)
                    # A namespace upgraded from file-based provisioning can already own live groups.
                    for key in await self._store.prefix_revisions(self._prefix):
                        group = proposal.groups.get(key.removeprefix(self._prefix))
                        data, _ = await self._store.read_revision(key)
                        if (
                            group is None
                            or data is None
                            or json.loads(data)["topology"] not in self._fingerprint(group)
                        ):
                            # A concurrent registrant may have created this group between
                            # our initial read and the migration check.
                            record, _ = await self._store.read_revision(self._topology_key)
                            if record is None:
                                raise SwitchConflict(
                                    "Declaration conflicts with a durable switch group"
                                )
                            break
                    if record is None:
                        encoded = proposal.model_dump_json()
                        if await self._store.compare_and_swap(self._topology_key, 0, encoded):
                            record = encoded
                        else:
                            record, _ = await self._store.read_revision(self._topology_key)
                            if record is None:
                                raise SwitchConflict("Unable to establish durable topology")
                topology = SwitchTopology.model_validate_json(record)
                self._validate_transport(topology)
                self._install(topology)
            if not self._ready:
                if self._on_topology:
                    await self._on_topology()
                self._ready = True
            if proposal is not None and not self._topology.equivalent(proposal):
                raise SwitchConflict("The namespace already has a different switch topology")

    async def restore_topology(self) -> None:
        await self._load_topology(None)

    async def register_topology(self, topology: SwitchTopology) -> dict:
        await self._load_topology(topology)
        return {"groups": sorted(self.groups)}

    async def _read(self, group: str) -> tuple[dict, int]:
        if group not in self.groups:
            raise SwitchConflict(f"Unknown switch group {group}")
        key = self._prefix + group
        encoded, version = await self._store.read_revision(key)
        if encoded is None:
            cfg = self.groups[group]
            record = dict(
                revision=cfg.initial_revision,
                phase="IDLE",
                instances=cfg.initial_instances.copy(),
                active=list(cfg.initial_active),
                plan=None,
                confirmed={},
                results={},
                command_timings={},
                routes=dict.fromkeys(cfg.initial_active, "open"),
                route_revision=cfg.initial_revision,
                launch=None,
                committed_at=0.0,
                topology=self._fingerprints[group][0],
            )
            await self._store.compare_and_swap(key, 0, json.dumps(record))
            encoded, version = await self._store.read_revision(key)
        if encoded is None:
            raise SwitchConflict("Unable to establish durable switch ownership")
        record = json.loads(encoded)
        if record["topology"] not in self._fingerprints[group]:
            raise SwitchConflict("Deployment differs from the durable group topology")
        return record, version

    async def _save(self, group: str, state: dict, version: int) -> None:
        if not await self._store.compare_and_swap(self._prefix + group, version, json.dumps(state)):
            raise SwitchConflict("Switch record changed; read and reconcile the current operation")

    async def placement_versions(self) -> dict[str, int]:
        versions = await self._store.prefix_revisions(self._prefix)
        return {g: versions.get(self._prefix + g, 0) for g in self.groups}

    async def versioned_status(self, group: str) -> tuple[dict, int]:
        return await self._read(group)

    async def status(self, group: str) -> dict:
        state, _ = await self._read(group)
        return {**state, "timeout_seconds": self.groups[group].timeout_seconds}

    async def instance_status(self, group: str, name: str, identity: str) -> dict:
        status = await self._command(self.groups[group].templates[name].address, "status", {})
        if status["instance_id"] != identity:
            raise SwitchConflict(f"Instance identity changed for {name}")
        return status

    async def switch(self, plan: SwitchPlan) -> dict:
        state, version = await self._read(plan.group)
        async with self._locks[plan.group]:
            if state["plan"] != plan.model_dump(mode="json"):
                if (
                    state["phase"] not in self.terminal
                    or state["launch"]
                    or plan.expected_revision != state["revision"]
                ):
                    raise SwitchConflict("Resource group is busy or its revision has changed")
                cfg = self.groups[plan.group]
                if cfg.profiles:
                    profiles = [set(members) for members in cfg.profiles.values()]
                    if set(plan.sources) not in profiles or set(plan.targets) not in profiles:
                        raise SwitchConflict(
                            "Switches must replace one complete named profile with another"
                        )
                source_devices = cfg.devices(plan.sources)
                target_devices = cfg.devices(plan.targets)
                if (
                    set(plan.sources) != set(state["active"])
                    or set(plan.sources) & set(plan.targets)
                    or (not plan.sources and not plan.targets)
                    or (plan.sources and plan.targets and source_devices != target_devices)
                ):
                    raise SwitchConflict("Plan does not replace the active physical GPU set")
                state.update(
                    plan=plan.model_dump(mode="json"),
                    revision=state["revision"] + 1,
                    phase="PREFLIGHT",
                    confirmed={},
                    rejected={},
                    exited={},
                    results={},
                    command_timings={},
                    last_error=None,
                )
                state.pop("cancel_sources", None)
                await self._save(plan.group, state, version)
            return await self._advance(plan.group)

    async def _preflight(self, group: str, state: dict) -> None:
        cfg = self.groups[group]
        plan = SwitchPlan.model_validate(state["plan"])
        if not plan.sources:
            # Resume parked jobs after a maintenance or cold-rebuild window.
            wanted = cfg.devices(plan.targets)
            for name, identity in state["instances"].items():
                template = cfg.templates[name]
                if name not in plan.targets and wanted & template.devices:
                    self._require_parked(
                        name,
                        template,
                        await self.instance_status(plan.group, name, identity),
                    )
        for name in (*plan.targets, *plan.sources):
            if name in state.get("exited", {}):
                continue
            identity = state["instances"].get(name)
            if not identity:
                raise SwitchConflict(f"Missing prewarmed instance {name}")
            status = await self.instance_status(plan.group, name, identity)
            if status["bound"] or status["group_revision"] >= state["revision"]:
                raise SwitchConflict(f"Unexpected lifecycle owner on {name}")
            if name in plan.targets:
                self._wake_requirement(state, name, cfg.templates[name])
                self._require_parked(name, cfg.templates[name], status)
            elif status["phase"] != "SERVING" or not status["admission_open"]:
                raise SwitchConflict(f"Source {name} is unavailable")

    @staticmethod
    def _require_parked(name: str, template: Template, status: dict) -> None:
        if (
            status["phase"] != "PARKED"
            or status["admission_open"]
            or not set(template.parked_tags) <= set(status["parked_tags"])
        ):
            raise SwitchConflict(f"{name} has not parked all deployment-required tags")

    async def _issue(self, group: str, state: dict, name: str, action: str) -> dict:
        identity = state["instances"][name]
        payload = dict(
            operation_id=state["plan"]["operation_id"],
            group_revision=state["revision"],
            expected_instance_id=identity,
            command_id=f"{state['revision']}-{action}-{name}",
        )
        if action == "sleep":
            payload["tags"] = list(self.groups[group].templates[name].parked_tags)
        if action in {"drain", "sleep", "wake", "probe"}:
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
        elif action == "probe" and not reply["probe_passed"]:
            raise SwitchConflict(f"{name} did not pass the private probe")
        elif action in {"activate", "cancel_drain"} and not reply["admission_open"]:
            raise SwitchConflict(f"{name} did not reopen admission")
        return reply

    async def _run_phase(self, group: str, state: dict, names: list[str], action: str) -> None:
        """Submit concurrent Job-local commands, journaling each reply before the next phase."""

        async def issue(name: str) -> tuple[str, dict | None, Exception | None]:
            started = time.monotonic()
            try:
                reply = await self._issue(group, state, name, action)
                return (
                    name,
                    {
                        **reply,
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
                    current["results"][name] = {**result, "action": action}
                    timings = current.setdefault("command_timings", {}).setdefault(action, {})
                    timings.setdefault(
                        name,
                        {
                            "confirmed_at": result["confirmed_at"],
                            "rpc_seconds": result["rpc_seconds"],
                        },
                    )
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
            exited = state.get("exited", {})
            sources = [n for n in state["plan"]["sources"] if n not in exited]
            targets = [n for n in state["plan"]["targets"] if n not in exited]
            calls = {
                "BIND": (
                    "bind",
                    targets + sources,
                    "UNPUBLISH"
                    if set(exited).intersection(state["plan"]["sources"])
                    else "SOFT_DRAIN",
                ),
                "BIND_TO_PARK": ("bind", targets + sources, "RELEASE_ALL"),
                "ISOLATE_CANCEL": ("cancel_drain", sources, "ISOLATE"),
                "CANCEL_BIND": ("bind", targets + sources, "RESTORE_SOURCE"),
                "FINISH_PREVIOUS": ("finish", targets + sources, "RECOVERY_REVISION"),
                "REBIND": ("bind", targets + sources, "RELEASE_ALL"),
                "DRAIN": ("drain", sources, "SLEEP"),
                "SLEEP": (
                    "sleep",
                    sources,
                    "RELEASE"
                    if set(exited).intersection(state["plan"]["targets"])
                    else "CHECK_CAPACITY"
                    if targets
                    else "PUBLISH",
                ),
                "WAKE": ("wake", targets, "PROBE"),
                "PROBE": (
                    "probe",
                    [
                        n
                        for n in targets
                        if self.groups[group].templates[n].probe
                        or state["results"].get(n, {}).get("probe_required")
                    ],
                    "ACTIVATE",
                ),
                "ACTIVATE": ("activate", targets, "PUBLISH"),
                "FINISH": ("finish", targets + sources, "COMMITTED"),
                "CANCEL": ("cancel_drain", state.get("cancel_sources", []), "RESTORE_SOURCE"),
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
            elif phase == "ISOLATE":
                await self._publish(group, state, False)
                state["phase"] = "FINISH_PREVIOUS"
            elif phase == "RECOVERY_REVISION":
                # An old Finish can arrive after its acknowledgement was lost. Complete it on
                # every survivor before binding a higher revision to park the isolated group.
                state.update(
                    phase="REBIND",
                    revision=state["revision"] + 1,
                    confirmed={},
                    results={},
                    command_timings={},
                    rejected={},
                )
            elif phase in {"RELEASE", "RELEASE_ALL"}:
                await self._release_targets(
                    group, state, targets if phase == "RELEASE" else targets + sources
                )
                state.update(
                    routes={}, active=[], phase="ABORT_FINISH", route_revision=state["revision"]
                )
            elif phase == "CHECK_CAPACITY":
                # Supervisor certifies observed per-card free bytes after every source sleep ACK.
                return state
            elif phase == "SOFT_DRAIN":
                state["routes"] = dict.fromkeys(sources, "bound")
                state["phase"] = "WAIT_BOUND"
            elif phase == "WAIT_BOUND":
                await self._publish(group, state, False)
                if "soft_until" not in state:
                    state["soft_until"] = time.time() + self.groups[group].soft_drain_seconds
                elif time.time() < state["soft_until"]:
                    await asyncio.sleep(state["soft_until"] - time.time())
                    continue
                else:
                    state["routes"] = {}
                    state["phase"] = "UNPUBLISH"
            elif phase == "UNPUBLISH":
                await self._publish(group, state, False)
                state["phase"] = "DRAIN" if sources else "CHECK_CAPACITY"
            elif phase in {"PUBLISH", "RESTORE_SOURCE"}:
                publish = targets if phase == "PUBLISH" else sources
                for name in publish:
                    snapshot = await self.instance_status(group, name, state["instances"][name])
                    if snapshot["phase"] != "SERVING" or not snapshot["admission_open"]:
                        raise SwitchConflict(f"{name} lost readiness before group publication")
                state["routes"] = dict.fromkeys(publish, "open")
                state["phase"] = "PUBLISH_ACK" if phase == "PUBLISH" else "RESTORE_ACK"
            elif phase in {"PUBLISH_ACK", "RESTORE_ACK"}:
                await self._publish(group, state, True)
                state.update(active=list(state["routes"]), route_revision=state["revision"])
                state.pop("soft_until", None)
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
                    if name in state.get("exited", {}):
                        continue
                    observed = await self.instance_status(group, name, state["instances"][name])
                    if name in state["routes"] and (
                        observed["phase"] != "SERVING" or not observed["admission_open"]
                    ):
                        raise SwitchConflict(f"Recovering route {name} is no longer ready")
                await self._publish(group, state, False)
            return await self._advance(group)

    async def capacity(
        self, group: str, operation_id: str, revision: int, free: dict[str, int]
    ) -> dict:
        async with self._locks[group]:
            state, version = await self._read(group)
            if (
                state["phase"] != "CHECK_CAPACITY"
                or state["revision"] != revision
                or state["plan"]["operation_id"] != operation_id
            ):
                raise SwitchConflict("No matching parked group awaits capacity confirmation")
            for name in state["plan"]["sources"]:
                if name in state.get("exited", {}):
                    continue
                status = await self.instance_status(group, name, state["instances"][name])
                self._require_parked(name, self.groups[group].templates[name], status)
            for target in state["plan"]["targets"]:
                template = self.groups[group].templates[target]
                self._check_capacity(group, self._wake_requirement(state, target, template), free)
            state.update(phase="WAKE", free_after_sleep=free)
            await self._save(group, state, version)
            return await self._advance(group)

    @staticmethod
    def _wake_requirement(state: dict, member: str, template: Template) -> dict[str, int]:
        if not template.gpu_uuids:
            return template.wake_bytes
        measurement = state.get("hbm_measurements", {}).get(member, {})
        need = measurement.get("wake_bytes", {})
        if (
            measurement.get("instance_id") != state["instances"][member]
            or set(need) != template.devices
            or any(type(n) is not int or n <= 0 for n in need.values())
        ):
            raise SwitchConflict("Missing measured wake requirement for the current instance")
        return need

    def _check_capacity(self, group: str, need: dict[str, int], free: dict[str, int]) -> None:
        if any(
            free.get(gpu, -1) < amount + self.groups[group].reserve_bytes
            for gpu, amount in need.items()
        ):
            raise SwitchConflict("Measured free HBM is below the per-GPU requirement")

    async def cancel(self, group: str, revision: int, operation_id: str) -> dict:
        async with self._locks[group]:
            state, version = await self._read(group)
            if (
                not state["plan"]
                or state["revision"] != revision
                or state["plan"]["operation_id"] != operation_id
            ):
                raise SwitchConflict("Stale cancellation")
            if not await self._cancel_if_safe(group):
                raise SwitchConflict(
                    "Cannot safely cancel until every source confirms reversible state"
                )
            return await self._advance(group)

    async def _cancel_if_safe(self, group: str) -> bool:
        state, version = await self._read(group)
        phase = state["phase"]
        if phase not in {"DRAIN", "SLEEP"} or state.get("exited"):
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
        state.update(phase="CANCEL", cancel_sources=sources)
        await self._save(group, state, version)
        return True

    async def confirm_exit(
        self,
        group: str,
        member: str,
        revision: int,
        operation_id: str,
        instance_id: str,
        all_ranks_exited: Literal[True],
    ) -> dict:
        """Fence a supervisor-confirmed dead generation and reconcile the whole placement."""
        async with self._locks[group]:
            state, version = await self._read(group)
            plan = state["plan"]
            if not all_ranks_exited or state["revision"] != revision or state["launch"]:
                raise SwitchConflict("Exit proof does not match the resource-group revision")
            owner = state.get("last_launch") if state["phase"] == "IDLE" else plan
            if owner and owner["operation_id"] != operation_id:
                raise SwitchConflict("Exit proof does not match the switch operation")
            if state.get("exited", {}).get(member) == instance_id:
                return state
            if state["instances"].get(member) != instance_id:
                raise SwitchConflict("Exit proof is for a different process generation")

            phase = state["phase"]
            if phase in self.terminal:
                if member not in state["active"]:
                    raise SwitchConflict("Instance is not in the active placement")
                # No survivor is bound to the finished operation. Fence the complete active
                # placement and acquire a fresh revision for the surviving jobs.
                state.update(
                    plan=SwitchPlan(
                        group=group,
                        sources=tuple(state["active"]),
                        targets=(),
                        expected_revision=revision,
                        operation_id=operation_id,
                    ).model_dump(mode="json"),
                    confirmed={},
                    results={},
                    command_timings={},
                    rejected={},
                    exited={},
                    phase="REBIND",
                    revision=revision + 1,
                )
            else:
                source = member in plan["sources"]
                if not source and member not in plan["targets"]:
                    raise SwitchConflict("Instance is not a participant in the current switch")
                if phase in {
                    "PREFLIGHT",
                    "BIND",
                    "CANCEL_BIND",
                    "WAIT_BOUND",
                    "SOFT_DRAIN",
                    "UNPUBLISH",
                }:
                    exited = set(state.get("exited", {})) | {member}
                    if exited.intersection(plan["sources"]) and exited.intersection(
                        plan["targets"]
                    ):
                        state["phase"] = "BIND_TO_PARK"
                    elif not source:
                        state["phase"] = "ABORTED" if phase == "PREFLIGHT" else "CANCEL_BIND"
                    elif phase in {"WAIT_BOUND", "SOFT_DRAIN", "UNPUBLISH"}:
                        state["phase"] = "UNPUBLISH"
                elif phase in {"CHECK_CAPACITY", "WAKE", "PROBE", "ACTIVATE"} and not source:
                    state["phase"] = "RELEASE"
                elif phase in {"PUBLISH", "PUBLISH_ACK", "FINISH"} and not source:
                    state["phase"] = "ISOLATE"
                elif phase in {"RESTORE_SOURCE", "RESTORE_ACK", "ABORT_FINISH"} and source:
                    state["phase"] = "ISOLATE"
                elif phase == "CANCEL" and source:
                    state["cancel_sources"] = [s for s in state["cancel_sources"] if s != member]
                    state["phase"] = "ISOLATE_CANCEL"

            state.setdefault("exited", {})[member] = instance_id
            del state["instances"][member]
            if member in state["routes"] or state["phase"] in {
                "ISOLATE",
                "ISOLATE_CANCEL",
                "REBIND",
            }:
                state.update(routes={}, active=[], route_revision=state["revision"])
            await self._save(group, state, version)
            await self._publish(group, state, False)
            return state

    async def _release_targets(self, group: str, state: dict, targets: list[str]) -> None:
        # On failed target rollout, retain ownership until every survivor is parked. Transfer
        # and admission errors still require fenced exit evidence if a live job cannot park.
        for name in targets:
            status = await self.instance_status(group, name, state["instances"][name])
            if (
                status["operation_id"] != state["plan"]["operation_id"]
                or status["group_revision"] != state["revision"]
                or not status["bound"]
            ):
                raise SwitchConflict(f"Cannot release unbound target {name}")
            if status["phase"] in {"SERVING", "RUNTIME_READY", "DRAINING"}:
                status = await self._issue(group, state, name, "drain")
            if status["phase"] == "DRAINED":
                status = await self._issue(group, state, name, "sleep")
            self._require_parked(name, self.groups[group].templates[name], status)

    async def reserve_launch(
        self,
        group: str,
        member: str,
        expected_revision: int,
        operation_id: str,
        free: dict[str, int],
        exited: dict[str, str | None],
    ) -> dict:
        """Grant a one-use cold-start permit against the supervisor's all-rank exit evidence.

        An absent template must be explicitly certified absent by the launcher. Loss of a
        heartbeat or a timed-out Status never constitutes exit. Lost permit replies leave the
        group reserved until the supervisor reconciles the actual process tree.
        """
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
            if member in state["routes"]:
                raise SwitchConflict("Must withdraw the existing instance before rebuilding it")
            for name, peer in config.templates.items():
                if not reserved & peer.devices:
                    continue
                old = state["instances"].get(name)
                if name in exited and old == exited[name] and name not in state["routes"]:
                    if name != member and member in config.primary and name not in config.primary:
                        raise SwitchConflict(f"Prepare standby {name} before starting primary")
                    state["instances"].pop(name, None)
                    continue
                if name == member or old is None or name in state["routes"]:
                    raise SwitchConflict(f"Overlapping {name} has not parked or exited")
                status = await self.instance_status(group, name, old)
                self._require_parked(name, peer, status)
            if template.gpu_uuids and (
                set(free) != reserved
                or any(type(n) is not int or n <= config.reserve_bytes for n in free.values())
            ):
                raise SwitchConflict(
                    "Cold start requires fresh available HBM on every assigned GPU"
                )
            previous = state.get("hbm_measurements", {}).get(member, {})
            self._check_capacity(group, template.cold_bytes or previous.get("cold_bytes", {}), free)
            open_primary = member in config.primary
            if open_primary:
                # When a member of a multi-job primary is rebuilt during maintenance, its
                # surviving parked peers must wake under a single group publication.
                for peer_name in config.primary:
                    if peer_name != member and peer_name in state["instances"]:
                        peer_status = await self.instance_status(
                            group, peer_name, state["instances"][peer_name]
                        )
                        if peer_status["phase"] == "PARKED":
                            open_primary = False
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
                measure_hbm=bool(template.gpu_uuids),
                address=template.address,
                control_address=template.control_address or template.address,
                control_transport=template.control_transport,
                primary=open_primary,
                parked_tags=list(template.parked_tags),
                probe=template.probe,
                timeout_seconds=config.timeout_seconds,
            )

    @staticmethod
    def _record_hbm(
        state: dict,
        member: str,
        identity: str,
        template: Template,
        measured: dict[str, dict[str, int]] | None,
        reserve: int,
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
            or max(cold[gpu], wake[gpu] + parked[gpu]) + reserve > before[gpu]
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
        max_parked_growth_bytes: dict[str, int] | None = None,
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
            if member_cfg.gpu_uuids:
                self._record_hbm(
                    state, member, instance_id, member_cfg, measured_hbm, cfg.reserve_bytes
                )
            if permit["primary"]:
                if (
                    status["phase"] != "SERVING"
                    or not status["admission_open"]
                    or (member_cfg.probe or status["probe_required"])
                    and not status["probe_passed"]
                ):
                    raise SwitchConflict("Primary has not completed warmup")
            else:
                self._require_parked(member, member_cfg, status)
                if member_cfg.gpu_uuids and not max_parked_growth_bytes:
                    max_parked_growth_bytes = state["hbm_measurements"][member][
                        "parked_growth_bytes"
                    ]
                if (
                    max_parked_growth_bytes is None
                    or member_cfg.devices - max_parked_growth_bytes.keys()
                ):
                    raise SwitchConflict("Missing per-GPU parked growth budget")
                growth = {
                    gpu: permit["free_before"][gpu] - free.get(gpu, -1)
                    for gpu in member_cfg.devices
                }
                if any(
                    max_parked_growth_bytes.get(gpu, -1) < max(0, delta)
                    for gpu, delta in growth.items()
                ):
                    raise SwitchConflict("Parked HBM exceeds the per-GPU calibrated allowance")
                state.setdefault("parked_growth_bytes", {})[member] = growth
            if any(free.get(gpu, -1) < cfg.reserve_bytes for gpu in member_cfg.devices):
                raise SwitchConflict("Insufficient observed HBM reserve after startup")
            state["instances"][member] = instance_id
            state.setdefault("instance_launch_ids", {})[member] = operation_id
            if permit["primary"]:
                if all(n in state["instances"] for n in cfg.primary):
                    for n in cfg.primary:
                        s = await self.instance_status(group, n, state["instances"][n])
                        if not s["admission_open"] or s["phase"] != "SERVING":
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
        """Clear only the terminal generation whose complete rank exits the supervisor witnessed."""
        group = report.group
        receipt = report.model_dump(mode="json")
        async with self._locks[group]:
            state, version = await self._read(group)
            if state["revision"] == report.revision + 1 and state.get("last_fleet_exit") == receipt:
                await self._publish(group, state, True)
                return state
            if state["phase"] not in self.terminal or state["revision"] != report.revision:
                raise SwitchConflict("Fleet exit does not match the terminal generation")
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
                results={},
                command_timings={},
                routes={},
                route_revision=revision,
                launch=None,
                committed_at=0.0,
                topology=state["topology"],
                last_fleet_exit=receipt,
            )
            if state.get("hbm_measurements"):
                empty["hbm_measurements"] = state["hbm_measurements"]
            await self._save(group, empty, version)
            await self._publish(group, empty, True)
            return empty


class _Operation(_Model):
    group: str
    revision: int = Field(ge=0)
    operation_id: str = Field(min_length=1, max_length=128)


class _Capacity(_Operation):
    free: dict[str, int]


class _Launch(_Capacity):
    member: str
    exited: dict[str, str | None]


class _Launched(_Capacity):
    max_parked_growth_bytes: dict[str, int] | None = None
    measured_hbm: dict[str, dict[str, StrictInt]] | None = None
    member: str
    instance_id: str = Field(min_length=1)


class _FailedLaunch(_Operation):
    member: str
    error: str = Field(min_length=1, max_length=2048)


class _Exited(_Operation):
    member: str
    all_ranks_exited: Literal[True]


class _ExitWitness(_Exited):
    instance_id: str = Field(min_length=1)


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
        await transactions.restore_topology()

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
        return SwitchTopology(
            groups=transactions.groups, policy=transactions.policy_config
        ).model_dump(mode="json")

    @app.post("/switch", dependencies=deps)
    async def switch(plan: SwitchPlan) -> dict:
        return await execute(transactions.switch(plan))

    @app.get("/switch/status/{group}", dependencies=deps)
    async def status(group: str) -> dict:
        return await execute(transactions.status(group))

    @app.post("/switch/resume/{group}", dependencies=deps)
    async def resume(group: str) -> dict:
        return await execute(transactions.resume(group))

    @app.post("/switch/cancel", dependencies=deps)
    async def cancel(op: _Operation) -> dict:
        return await execute(transactions.cancel(**op.model_dump()))

    @app.post("/switch/capacity", dependencies=deps)
    async def capacity(report: _Capacity) -> dict:
        return await execute(transactions.capacity(**report.model_dump()))

    @app.post("/switch/confirm_exit", dependencies=deps)
    async def confirm_exit(proof: _ExitWitness) -> dict:
        return await execute(transactions.confirm_exit(**proof.model_dump()))

    @app.post("/switch/launch", dependencies=deps)
    async def reserve(request: _Launch) -> dict:
        return await execute(
            transactions.reserve_launch(
                request.group,
                request.member,
                request.revision,
                request.operation_id,
                request.free,
                request.exited,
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

    from .topology_autoscaler import mount_policy_routes

    mount_policy_routes(app, transactions, authenticate)
