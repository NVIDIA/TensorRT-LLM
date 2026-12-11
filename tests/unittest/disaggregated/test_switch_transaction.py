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
import asyncio
import json
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
from tensorrt_llm.executor.standby import StandbyInstance
from tensorrt_llm.serve.switch_transaction import (
    ResourceGroup,
    SwitchConflict,
    SwitchPlan,
    SwitchTopology,
    SwitchTransactionCoordinator,
    Template,
)

pytestmark = pytest.mark.cpu_only


class Store:
    def __init__(self):
        self.records = {}

    async def prefix_revisions(self, prefix):
        return {k: revision for k, (_, revision) in self.records.items() if k.startswith(prefix)}

    async def read_revision(self, key):
        return self.records.get(key, (None, 0))

    async def compare_and_swap(self, key, expected, value):
        if expected != self.records.get(key, (None, 0))[1]:
            return False
        self.records[key] = value, expected + 1
        return True


class Deployment:
    def __init__(self):
        self.store = Store()
        self.instances = {}
        self.trace = []
        self.published = []
        self.failure = None
        self.free = {f"GPU-{n}": 100 for n in range(4)}
        self.readings = []
        self.standbys = tuple(f"B{i}" for i in range(4))
        self.group = ResourceGroup(
            templates={
                name: Template(
                    address=f"{name}:8000",
                    role="generation" if name == "A" else "context",
                    parked_tags=("model",),
                    gpu_uuids=tuple(costs),
                )
                for name, costs in {
                    "A": dict.fromkeys(self.free, 50),
                    **{name: {gpu: 50} for name, gpu in zip(self.standbys, self.free)},
                }.items()
            },
            primary=("A",),
            profiles={"one": ("A",), "four": self.standbys},
            supervisor_address="supervisor:9200",
        )
        self.connect()

    def connect(self):
        self.tx = SwitchTransactionCoordinator(
            {"G": self.group},
            self.store,
            "test",
            self.command,
            self.publish,
            measure_capacity=self.measure_capacity,
        )

    async def measure_capacity(self, group, revision, operation_id):
        self.readings.append((group, revision, operation_id))
        return self.free.copy()

    async def publish(self, group, state, strict):
        self.published.append(set(state["routes"]))

    async def command(self, addr, action, payload):
        name = addr.split(":")[0]
        if name not in self.instances:
            raise ConnectionError("missing standby process")
        self.trace.append((name, action))
        owner, worker = self.instances[name]
        # Yield like independent RPCs on separate MPI jobs.
        await asyncio.sleep(0)
        if self.failure == ("before", name, action):
            raise TimeoutError("injected timeout")
        result = owner.execute(worker, action, payload)
        if self.failure == ("after", name, action):
            raise TimeoutError("injected lost acknowledgement")
        return result

    async def launch(self, name):
        state = await self.tx.status("G")
        op = "launch-" + name
        args = (
            "G",
            name,
            state["revision"],
            op,
            {gpu: self.free[gpu] for gpu in self.group.templates[name].devices},
        )
        permit = await self.tx.reserve_launch(*args)
        # A retried allocation cannot grant a second creation of the MPI job.
        with pytest.raises(SwitchConflict):
            await self.tx.reserve_launch(*args)
        queue = ExecutorRequestQueue(SimpleNamespace(rank=0), 4, False, 0)
        owner = queue.standby = StandbyInstance(queue, "standby")
        owner.launch_id = op

        def sleep(tags):
            queue.begin_sleep_transition(tags)
            queue.complete_sleep_transition()

        def wake(tags):
            queue.begin_wakeup_transition(tags)
            queue.complete_wakeup_transition()

        def drain(instance, timeout):
            instance.remaining = 0

        self.instances[name] = (
            owner,
            SimpleNamespace(
                engine=SimpleNamespace(wait_standby_drain=drain), sleep=sleep, wakeup=wake
            ),
        )
        payload = dict(
            group_revision=permit["revision"],
            operation_id=op,
            expected_instance_id=owner.instance_id,
        )
        actions = (
            ("bind", "activate", "finish")
            if permit["primary"]
            else ("bind", "drain", "sleep", "finish")
        )
        for action in actions:
            await self.command(permit["address"], action, {**payload, "command_id": action})
        await self.tx.complete_launch(
            "G",
            name,
            permit["revision"],
            op,
            owner.instance_id,
            self.free,
            {
                key: dict.fromkeys(self.group.templates[name].devices, value)
                for key, value in (
                    ("cold_bytes", 60),
                    ("wake_bytes", 50),
                    ("parked_growth_bytes", 10),
                )
            },
        )

    async def setup(self):
        for name in (*self.standbys, "A"):
            await self.launch(name)

    async def plan(self, sources, targets):
        state = await self.tx.status("G")
        return SwitchPlan(
            group="G",
            operation_id=f"switch-{state['revision']}",
            expected_revision=state["revision"],
            sources=sources,
            targets=targets,
        )


def test_grouped_profiles_are_atomic_before_unpublishing():
    async def run():
        dep = Deployment()
        await dep.setup()
        before = await dep.tx.status("G")
        for sources, targets in [
            (("A",), dep.standbys[:2]),
            (("A",), ("A", *dep.standbys)),
            (dep.standbys[:2], ("A",)),
        ]:
            with pytest.raises(SwitchConflict, match="complete named profile"):
                await dep.tx.switch(await dep.plan(sources, targets))
            assert await dep.tx.status("G") == before
        plan = await dep.plan(("A",), dep.standbys)
        state = await dep.tx.switch(plan)
        assert state["phase"] == "COMMITTED" and state["active"] == list(dep.standbys)

    asyncio.run(run())


def test_bootstrap_switch_reverse_and_recover_lost_wake():
    async def run():
        dep = Deployment()
        with pytest.raises(SwitchConflict, match="Prepare standby"):
            await dep.launch("A")
        await dep.setup()
        assert dep.published == [set()] * 4 + [{"A"}]
        p = await dep.plan(("A",), dep.standbys)
        spare = dep.free.copy()
        for invalid, reason in [
            ({}, "every assigned GPU"),
            ({**spare, "GPU-0": True}, "every assigned GPU"),
            ({**spare, "GPU-0": 49}, "below the per-GPU requirement"),
        ]:
            dep.free = invalid
            with pytest.raises(SwitchConflict, match=reason):
                await dep.tx.switch(p)
            assert (await dep.tx.status("G"))["phase"] == "CHECK_CAPACITY"
            assert not any(action == "wake" for _, action in dep.trace)
        dep.free = spare
        dep.failure = ("after", "B1", "wake")
        with pytest.raises(SwitchConflict, match="lost acknowledgement"):
            await dep.tx.switch(p)
        assert dep.published[-1] == set()
        assert (await dep.tx.status("G"))["confirmed"]["wake"] == ["B0", "B2", "B3"]
        dep.failure = None
        dep.connect()
        committed = await dep.tx.switch(p)
        assert committed["phase"] == "COMMITTED"
        assert dep.readings == [("G", committed["revision"], p.operation_id)] * 4
        timings = committed["command_timings"]
        assert set(timings["activate"]) == set(dep.standbys)
        assert (
            max(ack["confirmed_at"] for ack in timings["activate"].values())
            <= committed["committed_at"]
        )
        assert timings["sleep"]["A"]["rpc_seconds"] >= 0
        assert timings["wake"]["B1"]["confirmed_at"] <= timings["activate"]["B1"]["confirmed_at"]
        assert dep.published[-1] == set(dep.standbys)
        assert (await dep.tx.switch(p))["revision"] == committed["revision"]
        reused = await dep.plan(dep.standbys, ("A",))
        with pytest.raises(SwitchConflict, match="Operation ID"):
            await dep.tx.switch(reused.model_copy(update={"operation_id": p.operation_id}))
        assert sum(event == ("B1", "wake") for event in dep.trace) == 2
        rev = await dep.plan(dep.standbys, ("A",))
        dep.failure = ("before", "B3", "sleep")
        with pytest.raises(SwitchConflict):
            await dep.tx.switch(rev)
        assert ("A", "wake") not in dep.trace
        dep.failure = None
        state = await dep.tx.switch(rev)
        assert state["phase"] == "COMMITTED" and state["active"] == ["A"]
        assert dep.published[-1] == {"A"}
        with pytest.raises(SwitchConflict):
            await dep.tx.switch(p)

    asyncio.run(run())


def test_missing_standby_preserves_source_and_blocks_live_or_drained_cold_start():
    async def run():
        dep = Deployment()
        await dep.setup()
        dep.instances.pop("B0")
        with pytest.raises(ConnectionError):
            await dep.tx.switch(await dep.plan(("A",), dep.standbys))
        state = await dep.tx.status("G")
        assert state["phase"] == "ABORTED" and state["last_error"]
        assert state["routes"] == {"A": "open"}
        for phase in ("SERVING", "DRAINED"):
            dep.instances["A"][0].phase = phase
            with pytest.raises(SwitchConflict):
                await dep.tx.reserve_launch("G", "B0", state["revision"], "repair", dep.free)
        assert "B0" not in dep.instances

    asyncio.run(run())


@pytest.mark.parametrize("action", ["drain", "sleep"])
def test_reversible_source_rejection_restores_placement(action):
    async def run():
        dep = Deployment()
        await dep.setup()
        _, worker = dep.instances["A"]

        def reject(*args):
            raise TimeoutError("reversible refusal")

        if action == "drain":
            worker.engine.wait_standby_drain = reject
        else:
            worker.sleep = reject
        result = await dep.tx.switch(await dep.plan(("A",), dep.standbys))
        assert result["phase"] == "ABORTED"
        assert result["routes"] == {"A": "open"}
        assert "reversible refusal" in result["rejected"][action]["A"]
        assert dep.instances["A"][0].snapshot()["admission_open"]
        assert not any(command == "wake" for _, command in dep.trace)

    asyncio.run(run())


def test_group_publication_retries_readiness_and_fences_stale_placements(monkeypatch):
    from tensorrt_llm.llmapi.disagg_utils import ServerRole
    from tensorrt_llm.serve.cluster_storage import WatchEventType
    from tensorrt_llm.serve.disagg_auto_scaling import WorkerInfo
    from tensorrt_llm.serve.disagg_coordinator import DisaggCoordinatorService
    from tensorrt_llm.serve.router import ConversationRouter

    async def run():
        dep = Deployment()
        await dep.setup()
        service = object.__new__(DisaggCoordinatorService)
        service.switch_transactions = dep.tx
        service._switch_publish_lock = asyncio.Lock()
        service._switch_discovery_lock = asyncio.Lock()
        service._switch_registrations = {}
        service._pending_switch_routes = set()
        gen = service._gen_router = ConversationRouter(
            ServerRole.GENERATION, [], new_conversation_min_match_blocks=0
        )
        ctx = service._ctx_router = ConversationRouter(ServerRole.CONTEXT, [])
        reads = []

        async def info(server, timeout):
            reads.append(server)
            return {"generation": len(reads)}

        ctx._fetch_server_info = gen._fetch_server_info = info
        parked_id = dep.instances["B0"][0].instance_id
        alias = WorkerInfo("B0-alias", "base", 8000, ServerRole.CONTEXT, parked_id)
        base = WorkerInfo("base", "base", 8000, ServerRole.CONTEXT)
        await service._on_worker_event(alias, WatchEventType.SET)
        assert ctx.servers == []
        await service._on_worker_event(base, WatchEventType.SET)
        await service._on_worker_event(alias, WatchEventType.DELETE)
        assert ctx.servers == ["base:8000"]
        for name in dep.standbys:
            identity = dep.instances[name][0].instance_id
            await service._on_worker_event(
                WorkerInfo(name, name, 8000, ServerRole.CONTEXT, identity), WatchEventType.SET
            )
        assert ctx.servers == ["base:8000"]
        reads.clear()
        from tensorrt_llm.serve.cluster_storage import Etcd3ClusterStorage

        storage = Etcd3ClusterStorage("etcd://127.0.0.1:2379", "test")
        storage._routing_deadline = float("inf")
        gen.placement_guard = storage.check_routing_lease
        known = WorkerInfo(
            "A-1", "A", 8000, ServerRole.GENERATION, dep.instances["A"][0].instance_id
        )
        old = WorkerInfo("A-0", "A", 8000, ServerRole.GENERATION)
        await service._on_worker_event(known, WatchEventType.SET)
        assert (await gen.get_next_server_by_key("existing"))[0] == "A:8000"
        with monkeypatch.context() as patch:

            def no_storage_read(*args):
                pytest.fail("Steady-state selection accessed the store")

            patch.setattr(dep.store, "prefix_revisions", no_storage_read)
            patch.setattr(dep.store, "read_revision", no_storage_read)
            assert (await gen.get_next_server_by_key("new"))[0] == "A:8000"
            storage._routing_deadline = 0
            with pytest.raises(ValueError, match="lease expired"):
                await gen.get_next_server_by_key("existing")
            storage._routing_deadline = float("inf")
        await service._on_worker_event(old, WatchEventType.SET)
        assert gen.servers == [] and "A:8000" not in gen.server_infos()
        dep.failure = ("before", "A", "status")
        await service._on_worker_event(old, WatchEventType.DELETE)
        assert not gen.servers and service._pending_switch_routes == {"G"}
        dep.failure = None
        recovered = asyncio.Event()
        with monkeypatch.context() as patch:
            original = gen._on_servers_updated

            def published(old, new):
                original(old, new)
                recovered.set()

            patch.setattr(gen, "_on_servers_updated", published)
            retry = asyncio.create_task(service._retry_switch_routes())
            try:
                await asyncio.wait_for(recovered.wait(), 5)
            finally:
                retry.cancel()
                await asyncio.gather(retry, return_exceptions=True)
        assert not service._pending_switch_routes
        assert gen.servers == ["A:8000"] and reads == ["A:8000", "A:8000"]
        dep.tx._publish = service._publish_switch_routes

        async def measure_after_withdrawal(group, revision, operation):
            assert ctx.servers == ["base:8000"] and not gen.servers
            return await dep.measure_capacity(group, revision, operation)

        dep.tx._measure_capacity = measure_after_withdrawal
        for sources, targets in [(("A",), dep.standbys), (dep.standbys, ("A",))]:
            plan = await dep.plan(sources, targets)
            state = await dep.tx.switch(plan)
            assert state["phase"] == "COMMITTED"
            if targets == dep.standbys:
                assert set(ctx.servers) == {"base:8000", *(f"{n}:8000" for n in targets)}
                assert not gen.servers
            else:
                assert ctx.servers == ["base:8000"] and gen.servers == ["A:8000"]
        state, version = await dep.tx._read("G")
        state["routes"] = {}
        await dep.tx._save("G", state, version)
        await service._publish_switch_routes("G", state, True)
        with pytest.raises(ValueError):
            await gen.get_next_server_by_key("existing")
        assert gen.servers == []

        # Suspend server_info preparation, withdraw on a different owner, resume the old callback.
        started, unblock = asyncio.Event(), asyncio.Event()

        async def delayed(server, timeout):
            started.set()
            await unblock.wait()
            return await info(server, timeout)

        gen._fetch_server_info = delayed
        state, version = await dep.tx._read("G")
        state["routes"] = {"A": "open"}
        await dep.tx._save("G", state, version)
        pending = asyncio.create_task(service._publish_switch_routes("G", state, True))
        await started.wait()
        replacement = SwitchTransactionCoordinator(
            {"G": dep.group}, dep.store, "test", dep.command, dep.publish
        )
        state, version = await replacement._read("G")
        state.update(
            routes={}, revision=state["revision"] + 1, route_revision=state["route_revision"] + 1
        )
        await replacement._save("G", state, version)
        unblock.set()
        with pytest.raises(SwitchConflict):
            await pending
        assert gen.servers == [] and "A:8000" not in gen.server_infos()

    asyncio.run(run())


def test_reported_topology_reserves_routes_and_replays_early_heartbeat():
    from tensorrt_llm.llmapi.disagg_utils import ServerRole
    from tensorrt_llm.serve.cluster_storage import WatchEventType
    from tensorrt_llm.serve.disagg_auto_scaling import WorkerInfo
    from tensorrt_llm.serve.disagg_coordinator import DisaggCoordinatorService
    from tensorrt_llm.serve.router import ConversationRouter

    async def run():
        dep = Deployment()
        service = object.__new__(DisaggCoordinatorService)
        service._switch_registrations = {}
        service._pending_switch_routes = set()
        service._switch_publish_lock = asyncio.Lock()
        service._switch_discovery_lock = asyncio.Lock()
        service._disagg_cluster_manager = None
        ctx = service._ctx_router = ConversationRouter(ServerRole.CONTEXT, ["A:8000"])
        gen = service._gen_router = ConversationRouter(ServerRole.GENERATION, [])

        async def info(server, timeout):
            return {"server": server}

        ctx._fetch_server_info = gen._fetch_server_info = info
        tx = service.switch_transactions = SwitchTransactionCoordinator.for_registration(
            dep.store,
            "test",
            "key",
            service._publish_switch_routes,
            on_topology=service._reserve_switch_endpoints,
        )
        tx._command = dep.command
        fixed = WorkerInfo("fixed", "fixed", 8010, ServerRole.CONTEXT)
        await service._on_worker_event(fixed, WatchEventType.SET)
        for name, role in (("A", ServerRole.GENERATION), ("B0", ServerRole.CONTEXT)):
            identity = "instance-" + name
            await service._on_worker_event(
                WorkerInfo(name, name, 8000, role, identity), WatchEventType.SET
            )
        assert not gen.servers and ctx.servers == ["fixed:8010"]
        await tx.register_topology(SwitchTopology(groups={"G": dep.group}))
        assert ctx.servers == ["fixed:8010"] and not gen.servers
        assert service._switch_registrations["A:8000"]["A"].instance_id == "instance-A"
        assert tx.groups == {"G": dep.group}

    asyncio.run(run())


def test_signed_http_two_coordinators_and_etcd_takeover(tmp_path):
    import secrets
    import subprocess

    import httpx
    from fastapi import FastAPI

    from tensorrt_llm._utils import get_free_ports
    from tensorrt_llm.serve.cluster_storage import Etcd3ClusterStorage
    from tensorrt_llm.serve.runtime_control_auth import build_runtime_control_auth_headers
    from tensorrt_llm.serve.switch_transaction import mount_switch_routes

    ports = get_free_ports(2)
    endpoint, peer = (f"http://127.0.0.1:{port}" for port in ports)
    uri = endpoint.replace("http:", "etcd:")
    secret = secrets.token_hex(32)

    async def run():
        dep = Deployment()

        topology = SwitchTopology(groups={"G": dep.group}).model_dump(mode="json")

        def exit_report(state):
            return dict(
                group="G",
                revision=state["revision"],
                operation_id="cleanup",
                launch=None,
                instances={
                    name: dict(
                        instance_id=identity,
                        launch_id=state["instance_launch_ids"][name],
                        all_ranks_exited=True,
                    )
                    for name, identity in state["instances"].items()
                },
            )

        # Each owner opens its own independent etcd connection, without an attached topology.
        def owner():
            dep.store = Etcd3ClusterStorage(uri, "switch-test")
            dep.tx = SwitchTransactionCoordinator(
                {},
                dep.store,
                "test",
                dep.command,
                dep.publish,
                measure_capacity=dep.measure_capacity,
            )
            app = FastAPI()
            mount_switch_routes(app, dep.tx, secret)
            return httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://coordinator"
            )

        async def post(client, path, payload):
            body = json.dumps(payload).encode()
            headers = build_runtime_control_auth_headers(secret, "POST", path, body)
            return await client.post(
                path, content=body, headers={**headers, "Content-Type": "application/json"}
            )

        async def get(client, path):
            headers = build_runtime_control_auth_headers(secret, "GET", path, b"")
            return await client.get(path, headers=headers)

        async with owner() as first:
            for _ in range(200):
                try:
                    _, transport = await asyncio.open_connection("127.0.0.1", ports[0])
                    transport.close()
                    await transport.wait_closed()
                    break
                except OSError:
                    await asyncio.sleep(0.025)
            first_router = Etcd3ClusterStorage(uri, "switch-test")
            next_router = Etcd3ClusterStorage(uri, "switch-test")
            await first_router.acquire_routing_lease("test")
            first_router.check_routing_lease()
            with pytest.raises(RuntimeError, match="Another coordinator"):
                await next_router.acquire_routing_lease("test")
            await first_router.release_routing_lease()
            with pytest.raises(ValueError, match="lease expired"):
                first_router.check_routing_lease()
            await next_router.acquire_routing_lease("test")
            assert not await first_router.compare_and_swap("fenced", 0, "old")
            assert await next_router.compare_and_swap("fenced", 0, "new")
            await next_router.release_routing_lease()
            path = "/switch/topology"
            assert (await first.get(path)).status_code == 401
            assert (await get(first, path)).status_code == 404
            assert (await first.post(path, json=topology)).status_code == 401
            assert (await post(first, path, {"groups": {}})).status_code == 422
            assert (await post(first, path, {**topology, "policy": {"G": {}}})).status_code == 422
            other = json.loads(json.dumps(topology))
            other["groups"]["G"]["supervisor_address"] = None
            assert (await post(first, path, other)).status_code == 422
            other["groups"]["G"]["supervisor_address"] = "other:9200"
            async with owner() as rival:
                declarations = await asyncio.gather(
                    post(first, path, topology), post(rival, path, other)
                )
                assert sorted(r.status_code for r in declarations) == [200, 409]
                accepted = topology if declarations[0].status_code == 200 else other
                stored = (await get(first, path)).json()
                assert (
                    stored["groups"]["G"]["supervisor_address"]
                    == accepted["groups"]["G"]["supervisor_address"]
                )
                # Explicit defaults and omitted defaults identify the same declaration.
                accepted["groups"]["G"].pop("timeout_seconds")
                assert (await post(first, path, accepted)).json() == {"groups": ["G"]}
                assert (await post(rival, path, accepted)).json() == {"groups": ["G"]}
                status = "/switch/status/G"
                before = (await get(rival, status)).json()
                assert (
                    await post(rival, "/topology/G/observe", {"queued_requests": 1000})
                ).status_code == 404
                assert (await get(rival, status)).json() == before
            await dep.setup()
            plan = (await dep.plan(("A",), dep.standbys)).model_dump(mode="json")
            assert (await first.post("/switch", json=plan)).status_code == 401
            spare = dep.free.copy()
            dep.free = dict.fromkeys(spare, 0)
            async with owner() as competitor:
                replies = await asyncio.gather(
                    post(first, "/switch", plan),
                    post(competitor, "/switch", {**plan, "operation_id": "racing"}),
                )
            assert all(r.status_code == 409 for r in replies)
            assert sum("per-GPU requirement" in r.text for r in replies) == 1
            winner = (await get(first, status)).json()
            assert winner["phase"] == "CHECK_CAPACITY"
            assert (
                await post(first, "/switch/fleet_exited", {**exit_report(winner), "instances": {}})
            ).status_code == 409
        async with owner() as restarted:
            dep.failure = ("after", "B1", "wake")
            dep.free = spare
            assert (await post(restarted, "/switch", winner["plan"])).status_code == 409
        async with owner() as replacement:
            dep.failure = None
            result = await post(replacement, "/switch", winner["plan"])
            assert result.status_code == 200
            assert result.json()["phase"] == "COMMITTED"
            assert set(result.json()["active"]) == set(dep.standbys)
            report = exit_report(result.json())
            cleanup = "/switch/fleet_exited"
            known = report["instances"]
            for wrong in (
                {},
                {**known, "A": {**known["A"], "instance_id": "stale"}},
                {**known, "A": {**known["A"], "launch_id": "stale"}},
            ):
                assert (
                    await post(replacement, cleanup, {**report, "instances": wrong})
                ).status_code == 409
            partial = {**known, "A": {**known["A"], "all_ranks_exited": False}}
            assert (
                await post(replacement, cleanup, {**report, "instances": partial})
            ).status_code == 422
            dep.instances.clear()
            for _ in range(2):
                receipt = await post(replacement, cleanup, report)
                assert receipt.status_code == 200
                assert receipt.json()["revision"] == report["revision"] + 1
                assert not receipt.json()["routes"] and not receipt.json()["instances"]
        async with owner() as fresh:
            assert (await post(fresh, path, accepted)).status_code == 200
            await dep.launch("B0")
            assert (await post(fresh, cleanup, report)).status_code == 409
            state = await dep.tx.status("G")
            permit = await dep.tx.reserve_launch(
                "G", "B1", state["revision"], "new-launch", {"GPU-1": 100}
            )
            state = await dep.tx.status("G")
            pending = exit_report(state)
            assert (await post(fresh, cleanup, pending)).status_code == 409
            pending["launch"] = dict(member="B1", operation_id="old-launch", all_ranks_exited=True)
            assert (await post(fresh, cleanup, pending)).status_code == 409
            pending["launch"]["operation_id"] = permit["operation_id"]
            dep.instances.clear()
            assert (await post(fresh, cleanup, pending)).json()["phase"] == "IDLE"

    with subprocess.Popen(
        [
            "etcd",
            "--data-dir",
            str(tmp_path),
            "--listen-client-urls",
            endpoint,
            "--advertise-client-urls",
            endpoint,
            "--listen-peer-urls",
            peer,
            "--initial-advertise-peer-urls",
            peer,
            "--initial-cluster",
            f"default={peer}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as etcd:
        try:
            asyncio.run(run())
        finally:
            etcd.terminate()
