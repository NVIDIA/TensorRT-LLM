# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One profile transaction at a time per resident disaggregated worker."""

import asyncio
from dataclasses import asdict
from uuid import uuid4

import aiohttp

from tensorrt_llm.llmapi.worker_profiles import ExecutionProfile
from tensorrt_llm.serve.openai_protocol.control import SwitchProfile
from tensorrt_llm.serve.runtime_control_auth import build_runtime_control_auth_headers


def _remember(operations, key, command, task):
    """Keep recent replies without evicting a running transition."""
    if len(operations) >= 256:
        for previous, (_, pending) in operations.items():
            if pending.done():
                del operations[previous]
                break
    operations[key] = (command, task)


class WorkerProfileServing:
    """All state transitions and request admission run on the serving event loop."""

    def __init__(self, profiles: list[ExecutionProfile], activate, timeout=30.0, publish=None):
        self.worker_id = uuid4().hex
        self.profiles = {p.name: p for p in profiles}
        self.current = profiles[0]
        self.epoch = 0
        self.state = "ACTIVE"
        self._activate = activate
        self._publish = publish
        self._timeout = timeout
        self._operations = {}
        self._idle = asyncio.Event()
        self._idle.set()
        self._inflight = 0

    @classmethod
    def for_llm(cls, llm, profiles, publish=None):
        def activate(target, epoch, timeout):
            (receipts,) = llm._collective_rpc(
                "switch_worker_profile", (target.name, epoch, timeout)
            )
            return receipts

        def committed(target):
            # Refresh the generation-first endpoint before reopening admission.
            llm._disaggregated_params = None
            if publish is not None:
                publish(target)

        worker = cls(profiles, activate, publish=committed)
        llm._collective_rpc("configure_worker_profiles", (profiles, worker.worker_id))
        if not worker.current.enable_attention_dp:
            llm._disaggregated_params = None
        return worker

    def admit(self, assignment: str | None) -> bool:
        if self.state != "ACTIVE" or assignment != self.assignment:
            return False
        self._inflight += 1
        self._idle.clear()
        return True

    def release(self) -> None:
        self._inflight -= 1
        if not self._inflight:
            self._idle.set()

    @property
    def assignment(self):
        return f"{self.worker_id}/{self.epoch}"

    def info(self):
        return {
            "worker_id": self.worker_id,
            "profile_epoch": self.epoch,
            "active_profile": self.current.name,
            "enable_attention_dp": self.current.enable_attention_dp,
            "role": self.current.role,
            "state": self.state,
            "profiles": [asdict(p) for p in self.profiles.values()],
        }

    async def switch(self, command: SwitchProfile):
        previous = self._operations.get(command.operation_id)
        if previous is not None:
            original, task = previous
            if command != original:
                raise ValueError("operation_id was already used for a different command")
            return await asyncio.shield(task)
        if command.worker_id != self.worker_id:
            raise ValueError("Worker identity changed")
        if command.expected_epoch != self.epoch or self.state != "ACTIVE":
            raise ValueError("Worker state or profile epoch changed")
        target = self.profiles.get(command.target_profile)
        if target is None:
            raise ValueError("Unknown target_profile")
        # Close the gate before yielding. A disconnected caller cannot cancel
        # an operation once the ranks may have observed it.
        if target != self.current:
            self.state = "DRAINING"
        task = asyncio.create_task(self._run(command, target))
        _remember(self._operations, command.operation_id, command, task)
        return await asyncio.shield(task)

    async def wait_for_switch(self):
        """Keep the executor alive if the RPC disconnected during activation."""
        pending = [task for _, task in self._operations.values() if not task.done()]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def _run(self, command, target):
        result = {"operation_id": command.operation_id, "target_profile": target.name}
        if target != self.current:
            try:
                await asyncio.wait_for(self._idle.wait(), self._timeout)
            except asyncio.TimeoutError:
                self.state = "ACTIVE"
                return dict(result, **self.info(), error="Request drain timed out")
            self.state = "SWITCHING"
            try:
                receipts = await asyncio.to_thread(
                    self._activate, target, self.epoch + 1, self._timeout
                )
            except Exception:
                # An IPC failure cannot tell us whether some ranks committed.
                self.state = "FAILED"
                raise
            if receipts is None:
                self.state = "ACTIVE"
                return dict(result, **self.info(), error="Rank drain timed out")
            self.current = target
            self.epoch += 1
            if self._publish is not None:
                self._publish(target)
            self.state = "ACTIVE"
            result["receipts"] = receipts
        return dict(result, **self.info())


class ProfileCoordinator:
    """Route a signed command to exactly one registered static worker."""

    def __init__(self, coordinator, key):
        self.routers = {"CONTEXT": coordinator.ctx_router, "GENERATION": coordinator.gen_router}
        self.key = key
        self.operations = {}
        self.busy = {}

    async def switch(self, command: SwitchProfile):
        key = (command.worker_id, command.operation_id)
        if key in self.operations:
            original, task = self.operations[key]
            if command != original:
                raise ValueError("Conflicting operation_id")
            return await asyncio.shield(task)
        if command.worker_id in self.busy:
            original, address, router, worker = self.busy[command.worker_id]
            if command != original:
                raise ValueError("Worker is already switching")
            return await self._start(command, address, router, worker)
        for role, router in self.routers.items():
            for address, info in router.server_infos().items():
                worker = info.get("worker_profiles")
                if not worker or worker["worker_id"] != command.worker_id:
                    continue
                if worker["state"] != "ACTIVE" or worker["profile_epoch"] != command.expected_epoch:
                    raise ValueError("Worker state or epoch changed")
                profiles = {p["name"]: p["role"] for p in worker["profiles"]}
                if command.target_profile not in profiles:
                    raise ValueError("Unknown target_profile")
                target_role = profiles[command.target_profile]
                available = router.prepared_servers.difference(
                    address for _, address, _, _ in self.busy.values()
                )
                if target_role != role and len(available) <= 1:
                    raise ValueError("Cannot switch the last worker of a role")
                self.busy[command.worker_id] = (command, address, router, worker)
                return await self._start(command, address, router, worker)
        raise ValueError("Unknown worker_id")

    async def _start(self, command, address, source, worker):
        key = (command.worker_id, command.operation_id)
        task = asyncio.create_task(self._move(command, address, source, worker))
        _remember(self.operations, key, command, task)
        return await asyncio.shield(task)

    async def _move(self, command, address, source, worker):
        try:
            result = await self._apply(command, address, source, worker)
        except BaseException:
            # Keep the original route private. Only the same command may reconcile it.
            self.operations.pop((command.worker_id, command.operation_id), None)
            raise
        self.busy.pop(command.worker_id)
        return result

    async def _apply(self, command, address, source, worker):
        if command.target_profile == worker["active_profile"]:
            return dict(
                worker, operation_id=command.operation_id, target_profile=command.target_profile
            )
        if address in source.servers:
            await source.remove_server(address)
        # Ambiguous outcomes stay withdrawn. Never restore a cached route.
        result = await self._send(address, command)
        epoch = command.expected_epoch + (0 if "error" in result else 1)
        name = worker["active_profile"] if "error" in result else command.target_profile
        role = next(p["role"] for p in worker["profiles"] if p["name"] == name)
        expected = dict(
            worker_id=command.worker_id,
            profile_epoch=epoch,
            active_profile=name,
            role=role,
            state="ACTIVE",
        )
        if (
            result.get("operation_id") != command.operation_id
            or result.get("target_profile") != command.target_profile
            or any(result.get(k) != v for k, v in expected.items())
        ):
            raise RuntimeError("Unconfirmed profile switch, worker withdrawn")
        if not await self.routers[role].add_server(address, expected_profile=expected):
            raise RuntimeError("Failed to refresh worker metadata, worker withdrawn")
        return result

    async def _send(self, address, command):
        path = "/switch_worker_profile"
        body = command.model_dump_json().encode()
        headers = build_runtime_control_auth_headers(self.key, "POST", path, body)
        headers["Content-Type"] = "application/json"
        url = address if address.startswith(("http://", "https://")) else f"http://{address}"
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=75)) as session:
            async with session.post(
                url + path, data=body, headers=headers, allow_redirects=False
            ) as response:
                if response.status not in (200, 409):
                    raise RuntimeError(f"Profile control returned HTTP {response.status}")
                return await response.json()
