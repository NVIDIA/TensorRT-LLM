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
import socket
from contextlib import asynccontextmanager, contextmanager
from unittest.mock import AsyncMock, Mock

import pytest

from tensorrt_llm.commands import standby_capacity, standby_launch, supervisor_switch
from tensorrt_llm.commands.standby_launch import Control, ControlError

pytestmark = pytest.mark.cpu_only


def declaration():
    templates = {
        name: dict(
            address=f"host:{8100 + i}",
            role="context" if i == 0 else "generation",
            gpu_uuids=gpus,
            parked_tags=["kv_cache"],
        )
        for i, (name, gpus) in enumerate(
            [("prefill-0", ["GPU-0", "GPU-1"]), ("decode-0", ["GPU-0"]), ("decode-1", ["GPU-1"])]
        )
    }
    return {
        "groups": {
            "elastic": dict(
                templates=templates,
                profiles={"prefill": ["prefill-0"], "decode": ["decode-0", "decode-1"]},
                primary=["prefill-0"],
            )
        }
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrent_request", [False, True])
async def test_operator_selects_complete_profile_and_reconciles_lost_reply(concurrent_request):
    plan = None
    calls = []
    original = dict(
        phase="COMMITTED",
        active=["prefill-0"],
        routes={"prefill-0": "open"},
        revision=4,
        instances={n: "identity-" + n for n in ("prefill-0", "decode-0", "decode-1")},
    )
    committed = dict(
        original,
        active=["decode-0", "decode-1"],
        routes={"decode-0": "open", "decode-1": "open"},
        revision=5,
    )

    async def api(path, payload=None, **kwargs):
        nonlocal plan
        calls.append(path)
        if path == "/switch/topology":
            return declaration()
        if path == "/switch/status/elastic":
            return original if plan is None else {**committed, "plan": plan}
        assert (
            path == "/switch"
            and payload["sources"] == ["prefill-0"]
            and payload["targets"] == ["decode-0", "decode-1"]
        )
        assert payload["expected_revision"] == 4 and payload["group"] == "elastic"
        if concurrent_request:
            plan = dict(payload, operation_id="other-operator")
            raise ControlError(409, "Another operator accepted the same requested placement")
        plan = payload
        raise TimeoutError("accepted but reply lost")

    control = Mock(spec=Control, call=api)
    with pytest.raises(ValueError, match="Unknown profile"):
        await supervisor_switch.switch(control, "elastic", "decode-0")
    assert (await supervisor_switch.switch(control, "elastic", "decode"))["routes"] == committed[
        "routes"
    ]
    assert (await supervisor_switch.switch(control, "elastic", "decode"))["revision"] == 5
    assert calls.count("/switch") == 1


@pytest.mark.asyncio
async def test_operator_cli_recovers_lost_wake_ack_and_repeated_commit(monkeypatch, capfd):
    import uvicorn
    from fastapi import FastAPI
    from test_switch_transaction import Deployment

    from tensorrt_llm.commands import supervisor
    from tensorrt_llm.serve.switch_transaction import mount_switch_routes

    fleet = Deployment()
    await fleet.setup()
    _, worker = fleet.instances["B1"]
    worker.wakeup = Mock(wraps=worker.wakeup)
    secret = "operator-test-key"
    monkeypatch.setenv("TRTLLM_RUNTIME_CONTROL_API_KEY", secret)
    app = FastAPI()
    mount_switch_routes(app, fleet.tx, secret)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    if serving.done():
                        await serving
                    await asyncio.sleep(0.01)
            args = [
                "switch",
                "--coordinator",
                f"http://127.0.0.1:{sock.getsockname()[1]}",
                "--group",
                "G",
                "--to",
                "four",
            ]
            available = fleet.free.copy()
            fleet.free.update(dict.fromkeys(available, 0))
            with pytest.raises(ControlError, match="409"):
                await asyncio.wait_for(asyncio.to_thread(supervisor.main, args), 5)
            parked = await fleet.tx.status("G")
            assert parked["phase"] == "CHECK_CAPACITY"
            assert fleet.published[-1] == set()
            worker.wakeup.assert_not_called()
            fleet.free.update(available)
            fleet.failure = ("after", "B1", "wake")
            # Each invocation resumes the parked plan and reports a persistent failure promptly.
            for count in (1, 2):
                with pytest.raises(ControlError, match="lost acknowledgement"):
                    await asyncio.wait_for(asyncio.to_thread(supervisor.main, args), 5)
                assert fleet.trace.count(("B1", "wake")) == count
                assert fleet.published[-1] == set()
            fleet.failure = None
            for _ in range(2):
                capfd.readouterr()
                await asyncio.wait_for(asyncio.to_thread(supervisor.main, args), 5)
                committed = json.loads(capfd.readouterr().out.strip().splitlines()[-1])
                assert committed["phase"] == "COMMITTED"
                assert committed["revision"] == parked["revision"]
                assert committed["plan"] == parked["plan"]
                assert committed["active"] == list(fleet.standbys)
            assert [fleet.trace.count((name, "wake")) for name in fleet.standbys] == [1, 3, 1, 1]
            worker.wakeup.assert_called_once()
        finally:
            server.should_exit = True
            await serving


@pytest.mark.asyncio
async def test_allocation_reader_reuses_nodes_and_requires_fresh_complete_samples(monkeypatch):
    opened = []
    closed = []
    counts = {"GPU-0": 0, "GPU-1": 0}

    def read(gpu):
        counts[gpu] += 1
        return {gpu: counts[gpu]}

    @contextmanager
    def local(ids):
        opened.append("local")
        try:
            yield lambda: read(ids[0])
        finally:
            closed.append("local")

    @asynccontextmanager
    async def remote(host, ids):
        opened.append(host)

        async def measure():
            return read(ids[0])

        try:
            yield measure
        finally:
            closed.append(host)

    monkeypatch.setattr(standby_capacity.standby_nvml, "nvml_reader", local)
    monkeypatch.setattr(standby_capacity, "_remote_reader", remote)
    allocation = {"localhost": ["GPU-0"], "worker1": ["GPU-1"]}
    async with standby_capacity.allocation_reader(allocation) as measure:
        assert await measure() == {"GPU-0": 1, "GPU-1": 1}
        assert await measure() == {"GPU-0": 2, "GPU-1": 2}
    assert opened == list(reversed(closed)) == ["local", "worker1"]
    with pytest.raises(ValueError, match="distinct physical GPU UUIDs"):
        async with standby_capacity.allocation_reader(
            {"localhost": ["GPU-0"], "worker1": ["GPU-0"]}
        ):
            pytest.fail("duplicate device accepted")


@pytest.mark.asyncio
async def test_grouped_worker_exit_keeps_other_resident_groups_alive(monkeypatch):
    members = {}
    groups = {}
    processes = {}
    watching = {group: asyncio.Event() for group in ("failed", "healthy")}
    stop_worker = asyncio.Event()
    exited_groups = asyncio.Queue()
    for index, group in enumerate(watching):
        name = "prefill-0"
        gpu = f"GPU-{index}"
        groups[group] = dict(
            templates={
                name: dict(
                    address=f"localhost:{8100 + index}",
                    role="context",
                    gpu_uuids=[gpu],
                    parked_tags=["kv_cache"],
                )
            },
            profiles={"prefill": [name]},
            primary=[name],
        )
        members[group] = {
            name: dict(command=["trtllm-serve"], nodes={"localhost": dict(gpu_uuids=[gpu])})
        }
    topology = standby_launch.SupervisorTopology.model_validate(dict(groups=groups, launch=members))

    async def control_call(path, payload=None):
        if path == "/switch/fleet_exited":
            assert payload["instances"] == {
                "prefill-0": dict(
                    instance_id=payload["group"], launch_id=payload["group"], all_ranks_exited=True
                )
            }
            exited_groups.put_nowait(payload["group"])
            return {}
        group = path.rsplit("/", 1)[1]
        ids = {"prefill-0": group} if group in processes else {}
        return dict(
            phase="COMMITTED", revision=1, instances=ids, instance_launch_ids=ids, launch=None
        )

    async def worker(control, group, name, report, command, timeout, ready, exits):
        processes[group] = "live"
        ready.set()
        watching[group].set()
        try:
            if group == "failed":
                await stop_worker.wait()
                return 1
            await asyncio.Event().wait()
        finally:
            processes[group] = "exited"
            exits[name] = group

    monkeypatch.setattr(standby_launch, "launch", worker)
    task = asyncio.create_task(
        standby_launch.supervise(
            Mock(spec=Control, call=control_call),
            topology,
            1,
        )
    )
    try:
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in watching.values())), 2)
        stop_worker.set()
        assert await asyncio.wait_for(exited_groups.get(), 2) == "failed"
        assert not task.done() and processes["healthy"] == "live"
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert exited_groups.get_nowait() == "healthy"


@pytest.mark.asyncio
async def test_slurm_exit_proof_requires_one_generation_and_all_ranks(monkeypatch):
    rows = [
        ["71.batch", "COMPLETED", "4", "trtllm-a"],
        ["70.3", "COMPLETED", "4", "trtllm-a"],
        ["71.3", "COMPLETED", "4", "trtllm-other"],
        ["71.4", "CANCELLED by 101", "4", "trtllm-a"],
    ]
    monkeypatch.setattr(standby_launch, "_slurm_rows", AsyncMock(return_value=rows))
    monkeypatch.setattr(standby_launch.asyncio, "sleep", AsyncMock())
    assert await standby_launch._slurm_launch_exited("71", 4, "a")
    assert not await standby_launch._slurm_launch_exited("71", 8, "a")
    rows.append(["71.5", "RUNNING", "4", "trtllm-a"])
    assert not await standby_launch._slurm_launch_exited("71", 4, "a")
    rows.pop(-2)
    assert not await standby_launch._slurm_launch_exited("71", 4, "a")
