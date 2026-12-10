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
import sys
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest
import uvicorn
from aiohttp import web
from fastapi import FastAPI

from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
from tensorrt_llm.commands import standby_launch as launcher
from tensorrt_llm.executor.standby import StandbyInstance
from tensorrt_llm.serve.runtime_control_auth import (
    RuntimeControlReplayCache,
    validate_runtime_control_request,
)
from tensorrt_llm.serve.switch_transaction import (
    InstanceClient,
    ResourceGroup,
    SwitchTransactionCoordinator,
    Template,
    mount_switch_routes,
)

pytestmark = pytest.mark.cpu_only
_KEY = "launch-test"

# The child records the actual environment delivered to each rank, and stays resident until teardown.
_CHILD = """
import json, os, sys, time
from pathlib import Path
name = Path(sys.argv[1])
rank = os.environ.get("OMPI_COMM_WORLD_RANK", "0")
name.with_suffix("." + rank).write_text(json.dumps([
    os.environ["TRTLLM_STANDBY_ROLE"], os.environ["TRTLLM_STANDBY_LAUNCH_ID"], os.environ["CUDA_VISIBLE_DEVICES"]]))
while not name.with_suffix(".exit").exists():
    time.sleep(0.05)
"""


class Store:
    def __init__(self):
        self.value = None
        self.version = 0

    async def read_revision(self, key):
        return self.value, self.version

    async def compare_and_swap(self, key, expected, value):
        if self.version != expected:
            return False
        self.value = value
        self.version += 1
        return True


@asynccontextmanager
async def worker_endpoint(path, gpu, trace):
    owner = None
    cache = RuntimeControlReplayCache()
    queue = ExecutorRequestQueue(SimpleNamespace(rank=0), 4, False, 0)

    def sleep(tags):
        queue.begin_sleep_transition(tags)
        queue.complete_sleep_transition()

    runtime = SimpleNamespace(
        sleep=sleep, engine=SimpleNamespace(wait_standby_drain=lambda *_: None)
    )

    async def command(request):
        nonlocal owner
        body = await request.read()
        validate_runtime_control_request(
            _KEY, request.method, request.path, body, request.headers, cache
        )
        if owner is None:
            if not path.with_suffix(".0").exists():
                raise web.HTTPServiceUnavailable()
            role, op, visible = json.loads(path.with_suffix(".0").read_bytes())
            assert visible == gpu
            owner = queue.standby = StandbyInstance(queue, role)
            owner.launch_id = op
        action = request.match_info["action"]
        if action != "status":
            trace.append(action)
        return web.json_response(owner.execute(runtime, action, json.loads(body or "{}")))

    app = web.Application()
    app.router.add_route("*", "/standby/{action}", command)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        yield f"127.0.0.1:{runner.addresses[0][1]}"
    finally:
        await runner.cleanup()


@asynccontextmanager
async def coordinator_endpoint(tx):
    app = FastAPI()
    mount_switch_routes(app, tx, _KEY)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
    server.capture_signals = nullcontext
    task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        while not server.started:
            if task.done():
                await task
            await asyncio.sleep(0.01)
        async with aiohttp.ClientSession() as session:
            yield launcher.Control(session, f"http://127.0.0.1:{sock.getsockname()[1]}", _KEY)
    finally:
        server.should_exit = True
        await task
        sock.close()


async def exercise_launch(tmp_path, gpu, mpi):
    names = ("primary", "backup")
    events = {name: [] for name in names}
    done = {name: asyncio.Event() for name in names}
    publications = []

    async def publish(group, record, strict):
        publications.append(record["routes"])
        for name in record["instances"]:
            done[name].set()

    async with AsyncExitStack() as stack:
        templates = {}
        for name in names:
            addr = await stack.enter_async_context(
                worker_endpoint(tmp_path / name, gpu, events[name])
            )
            templates[name] = Template(
                address=addr,
                role="generation",
                parked_tags=("model",),
                cold_bytes={gpu: 1024},
                wake_bytes={gpu: 1024},
            )
        cfg = ResourceGroup(templates=templates, reserve_bytes=1, primary=("primary",))
        tx = SwitchTransactionCoordinator(
            {"G": cfg}, Store(), "test", InstanceClient(_KEY), publish
        )
        control = await stack.enter_async_context(coordinator_endpoint(tx))
        report = launcher.LaunchReport(
            revision=0,
            nodes={"localhost": launcher.Node(gpu_uuids=[gpu])},
            exited=dict.fromkeys(names),
            max_parked_growth_bytes={gpu: 1024**3},
        )

        def argv(name):
            prefix = [*mpi, "{rank_exec}"] if mpi else []
            return [*prefix, sys.executable, "-c", _CHILD, str(tmp_path / name)]

        with pytest.raises(launcher.ControlError, match="Prepare standby"):
            await launcher.launch(control, "G", "primary", report, argv("denied"), 4)
        assert not (tmp_path / "denied.0").exists()
        jobs = []
        try:
            for revision, name in enumerate(("backup", "primary")):
                report = report.model_copy(
                    update={
                        "revision": revision,
                        "exited": {name: None, **({"primary": None} if not revision else {})},
                    }
                )
                job = asyncio.create_task(
                    launcher.launch(control, "G", name, report, argv(name), 15)
                )
                jobs.append(job)
                publication = asyncio.create_task(done[name].wait())
                try:
                    finished, _ = await asyncio.wait(
                        [job, publication], timeout=25, return_when=asyncio.FIRST_COMPLETED
                    )
                    if job in finished:
                        await job
                    assert publication in finished
                finally:
                    publication.cancel()
                    await asyncio.gather(publication, return_exceptions=True)
            assert publications == [{}, {"primary": "open"}]
            assert events == {
                "backup": ["bind", "drain", "sleep", "finish"],
                "primary": ["bind", "activate", "finish"],
            }
            for phase in ("serving", "drained"):
                if phase == "drained":
                    state = await tx.status("G")
                    client = InstanceClient(_KEY)
                    data = dict(
                        expected_instance_id=state["instances"]["primary"],
                        group_revision=10,
                        operation_id="manual",
                    )
                    for action in ("bind", "drain"):
                        await client(
                            templates["primary"].address, action, dict(**data, command_id=action)
                        )
                with pytest.raises(launcher.ControlError, match="has not parked or exited"):
                    await launcher.launch(
                        control,
                        "G",
                        "backup",
                        report.model_copy(update={"revision": 2, "exited": {}}),
                        argv("denied"),
                        4,
                    )
            assert not (tmp_path / "denied.0").exists()
        finally:
            for name in names:
                (tmp_path / name).with_suffix(".exit").touch()
            results = await asyncio.gather(*jobs, return_exceptions=True)
        assert results == [0, 0]


def test_park_before_primary_and_veto_rebuild(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "_observe", AsyncMock(return_value={"GPU-id": 4096}))
    asyncio.run(exercise_launch(tmp_path, "GPU-id", []))


def test_completion_lost_after_publication():
    control = AsyncMock()
    control.call.side_effect = [
        launcher.ControlError(503, "lost reply"),
        {"instances": {"primary": "identity"}, "launch": None, "revision": 1},
        {},
    ]
    asyncio.run(
        launcher._complete(
            control,
            dict(group="g", member="primary", operation_id="op", revision=1),
            "identity",
            {"GPU": 4096},
            {},
            SimpleNamespace(returncode=None),
        )
    )
    assert [call.args[0] for call in control.call.await_args_list] == [
        "/switch/launched",
        "/switch/status/g",
        "/switch/launched",
    ]


def test_refuse_unproven_exit(monkeypatch):
    capture = AsyncMock(return_value=b"123.0|COMPLETED|4|trtllm-other|\n")
    monkeypatch.setattr(launcher, "_capture", capture)
    with pytest.raises(RuntimeError, match="not confirmed"):
        asyncio.run(launcher._verify_exit(launcher.StepExit(step_id="123.0", ntasks=4), "correct"))
    capture.return_value = b"123.0|RUNNING|4|trtllm-correct|\n"
    with pytest.raises(RuntimeError, match="not confirmed"):
        asyncio.run(launcher._verify_exit(launcher.StepExit(step_id="123.0", ntasks=4), "correct"))
    capture.return_value = b"123.0|COMPLETED|4|trtllm-correct|\n"
    asyncio.run(launcher._verify_exit(launcher.StepExit(step_id="123.0", ntasks=4), "correct"))


@pytest.mark.parametrize("failure", ["before_spawn", "after_spawn", "lost_permit"])
def test_failed_launch_retains_unknown_occupancy(monkeypatch, failure):
    calls = []

    pending = {}

    async def call(path, body=None):
        calls.append(path)
        if path == "/switch/status/G":
            return {"launch": pending, "revision": 1}
        if path == "/switch/launch":
            if failure == "lost_permit":
                pending.update(body)
                raise aiohttp.ServerDisconnectedError()
            return dict(
                group="G",
                member="backup",
                operation_id=body["operation_id"],
                revision=1,
                gpu_uuids=["GPU-id"],
                address="localhost:1",
                primary=False,
                parked_tags=["model"],
                probe=False,
                timeout_seconds=5,
            )
        return {}

    monkeypatch.setattr(launcher, "_observe", AsyncMock(return_value={"GPU-id": 4096}))
    monkeypatch.setattr(
        launcher, "_prepare_instance", AsyncMock(side_effect=ValueError("bad worker"))
    )
    control = SimpleNamespace(call=call, session=None, key=_KEY)
    report = launcher.LaunchReport(
        revision=0,
        nodes={"localhost": launcher.Node(gpu_uuids=["GPU-id"])},
        max_parked_growth_bytes={"GPU-id": 0},
    )
    command = (
        ["/no-such-executable"]
        if failure == "before_spawn"
        else [sys.executable, "-c", "import time; time.sleep(100)"]
    )
    with pytest.raises((FileNotFoundError, ValueError, aiohttp.ServerDisconnectedError)):
        asyncio.run(launcher.launch(control, "G", "backup", report, command, 1))
    assert (
        calls
        == {
            "before_spawn": ["/switch/launch", "/switch/launch_exited"],
            "after_spawn": ["/switch/launch", "/switch/launch_failed"],
            "lost_permit": ["/switch/launch", "/switch/status/G", "/switch/launch_exited"],
        }[failure]
    )


def test_published_donor_with_no_live_owner_has_zero_budget(tmp_path):
    from tensorrt_llm.commands.remote_donor import _donor_slot

    budget = launcher.DonorBudget(directory=str(tmp_path), transport="nixl", min_bytes=1024)
    with _donor_slot(tmp_path, "A") as name:
        (tmp_path / f"donor.{name}.meta").write_text(
            "transport nixl\nchunk_bytes 1024\nsegment 1 1024\n"
        )
        (tmp_path / f"donor.{name}.ready").touch()
        assert launcher._live_donor_bytes(budget) == 1024
    assert launcher._live_donor_bytes(budget) == 0


@pytest.mark.asyncio
async def test_grpc_permit_activates_worker_and_keeps_data_address(tmp_path, monkeypatch):
    pytest.importorskip("grpc_health")
    from tensorrt_llm.grpc.openengine.server import OpenEngineServer

    monkeypatch.setenv("TRTLLM_STANDBY_ROLE", "standby")
    monkeypatch.setenv("TRTLLM_STANDBY_LAUNCH_ID", "start-A")
    monkeypatch.setenv("TRTLLM_RUNTIME_CONTROL_API_KEY", _KEY)
    monkeypatch.delenv("TRTLLM_STANDBY_PROBE", raising=False)
    queue = ExecutorRequestQueue(SimpleNamespace(rank=0), 1, False, 0)
    queue.standby = StandbyInstance(queue, "standby")
    worker = SimpleNamespace(engine=SimpleNamespace(execution_error=None))
    llm = SimpleNamespace(
        args=SimpleNamespace(
            guided_decoding_backend=None,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            context_parallel_size=1,
            max_batch_size=1,
            max_num_tokens=32,
            kv_cache_config=SimpleNamespace(tokens_per_block=32),
        ),
        llm_id="test",
        tokenizer=None,
        _check_health=lambda: True,
        standby_control=lambda action, params: queue.standby.execute(worker, action, params),
    )
    server = OpenEngineServer("127.0.0.1", 0, llm, "test-model")
    try:
        await server.start()
        data_address = "public.example:8102"
        control_address = f"127.0.0.1:{server.port}"
        free = {"GPU-A": 128}
        template = Template(
            address=data_address,
            control_address=control_address,
            control_transport="grpc",
            role="generation",
            cold_bytes=free,
            wake_bytes=free,
            parked_tags=("model",),
        )
        group = ResourceGroup(templates={"A": template}, primary=("A",), reserve_bytes=0)
        topology = tmp_path / "topology.json"
        topology.write_text(json.dumps({"groups": {"G": group.model_dump()}}))
        owner = SwitchTransactionCoordinator.from_file(
            str(topology), Store(), "grpc", _KEY, AsyncMock()
        )
        permit = await owner.reserve_launch("G", "A", 0, "start-A", free, {"A": None})
        assert (permit["address"], permit["control_address"], permit["control_transport"]) == (
            data_address,
            control_address,
            "grpc",
        )
        identity = await launcher._prepare_instance(
            _KEY, permit, SimpleNamespace(returncode=None), 5
        )
        state = await owner.complete_launch("G", "A", 1, "start-A", identity, free)
        assert state["routes"] == {"A": "open"}
        assert owner.members == {data_address: ("G", "A")}
    finally:
        await server.stop(grace=0)


def test_capacity_reply_lost_during_wake_replays_fenced_plan(monkeypatch):
    plan = dict(group="G", expected_revision=2, operation_id="op", sources=["old"], targets=["new"])
    state = dict(revision=3, plan=plan, phase="CHECK_CAPACITY", timeout_seconds=120)
    control = AsyncMock()
    complete = {**state, "phase": "COMMITTED"}
    control.call.side_effect = [
        aiohttp.ServerDisconnectedError(),
        {**state, "phase": "WAKE"},
        complete,
    ]
    observe = AsyncMock(return_value={"GPU": 4096})
    monkeypatch.setattr(launcher, "_observe", observe)
    assert (
        asyncio.run(launcher.confirm_capacity(control, "G", state, SimpleNamespace())) == complete
    )
    first, read, retry = control.call.await_args_list
    assert first.args[0] == "/switch/capacity" and first.kwargs["timeout"] > 120
    assert read.args == ("/switch/status/G",)
    assert retry.args == ("/switch", plan)
    observe.assert_awaited_once()


@pytest.mark.parametrize("lose_sleep_ack", [False, True])
def test_manual_switch_cli_samples_after_park_and_reuses_plan(
    monkeypatch, tmp_path, capsys, lose_sleep_ack
):
    plan = dict(group="G", expected_revision=2, operation_id="op", sources=["old"], targets=["new"])
    initial = dict(revision=2, plan=None, phase="IDLE", timeout_seconds=120)
    parked = dict(revision=3, plan=plan, phase="CHECK_CAPACITY")
    complete = {**parked, "phase": "COMMITTED"}
    state = initial
    order = []

    async def call(path, payload=None, **kwargs):
        nonlocal state
        order.append(path)
        if path == "/switch/status/G":
            return {**state, "timeout_seconds": 120}
        if path == "/switch":
            assert payload == plan
            state = parked
            if lose_sleep_ack:
                raise aiohttp.ServerDisconnectedError()
            return state
        assert path == "/switch/capacity"
        assert payload == dict(group="G", revision=3, operation_id="op", free={"GPU": 4096})
        assert kwargs["timeout"] > 120
        state = complete
        return state

    async def observe(allocation):
        order.append("observe")
        assert state == parked
        assert allocation.nodes["localhost"].gpu_uuids == ["GPU"]
        return {"GPU": 4096}

    config = tmp_path / "switch.json"
    config.write_text(json.dumps(plan))
    report = tmp_path / "allocation.json"
    report.write_text(json.dumps({"revision": 0, "nodes": {"localhost": {"gpu_uuids": ["GPU"]}}}))
    control = SimpleNamespace(call=call)
    monkeypatch.setattr(launcher, "Control", lambda *a: control)
    monkeypatch.setattr(launcher, "_observe", observe)
    monkeypatch.setenv("TRTLLM_RUNTIME_CONTROL_API_KEY", _KEY)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "standby_launch",
            "--coordinator",
            "http://localhost",
            "--group",
            "G",
            "--switch",
            str(config),
            "--report",
            str(report),
        ],
    )
    with pytest.raises(SystemExit) as exit_code:
        launcher.main()
    assert exit_code.value.code == 0
    assert json.loads(capsys.readouterr().out) == complete
    assert order == ["/switch/status/G", "/switch"] + (
        ["/switch/status/G"] if lose_sleep_ack else []
    ) + ["observe", "/switch/capacity"]
    order.clear()
    with pytest.raises(SystemExit) as exit_code:
        launcher.main()
    assert exit_code.value.code == 0
    assert order == ["/switch/status/G"]


def test_manual_switch_lost_reply_fences_new_owner(monkeypatch):
    plan = launcher.SwitchPlan(
        group="G", expected_revision=2, operation_id="op", sources=("old",), targets=("new",)
    )
    control = AsyncMock()
    control.call.side_effect = [
        dict(revision=2, plan=None, phase="IDLE"),
        aiohttp.ServerDisconnectedError(),
        dict(
            revision=3,
            plan={**plan.model_dump(mode="json"), "operation_id": "other"},
            phase="CHECK_CAPACITY",
        ),
    ]
    observe = AsyncMock()
    monkeypatch.setattr(launcher, "_observe", observe)
    report = launcher.LaunchReport(
        revision=2, nodes={"localhost": launcher.Node(gpu_uuids=["GPU"])}
    )
    with pytest.raises(RuntimeError, match="group revision"):
        asyncio.run(launcher.switch_and_confirm(control, plan, report))
    observe.assert_not_awaited()
    assert [c.args[0] for c in control.call.await_args_list] == [
        "/switch/status/G",
        "/switch",
        "/switch/status/G",
    ]
