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
import os
import socket
import subprocess
import sys
import tempfile
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest
import uvicorn
from aiohttp import web
from fastapi import FastAPI

from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
from tensorrt_llm.commands import supervisor as launcher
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
        self.records = {}

    async def prefix_revisions(self, prefix):
        return {k: version for k, (_, version) in self.records.items() if k.startswith(prefix)}

    async def read_revision(self, key):
        return self.records.get(key, (None, 0))

    async def compare_and_swap(self, key, expected, value):
        _, version = await self.read_revision(key)
        if version != expected:
            return False
        self.records[key] = (value, version + 1)
        return True


@asynccontextmanager
async def worker_endpoint(path, gpu, trace):
    owner = None
    cache = RuntimeControlReplayCache()
    queue = ExecutorRequestQueue(SimpleNamespace(rank=0), 4, False, 0)

    def sleep(tags):
        queue.begin_sleep_transition(tags)
        queue.complete_sleep_transition()

    def wake(tags):
        queue.begin_wakeup_transition(tags)
        queue.complete_wakeup_transition()

    runtime = SimpleNamespace(
        sleep=sleep, wakeup=wake, engine=SimpleNamespace(wait_standby_drain=lambda *_: None)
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


@pytest.mark.asyncio
@pytest.mark.parametrize("switchable", [False, True])
async def test_group_bootstrap(tmp_path, monkeypatch, switchable):
    gpu = "GPU-id"
    names = ("backup", "primary") if switchable else ("primary",)
    events = {name: [] for name in names}

    @asynccontextmanager
    async def reader(layout):
        assert layout == {"localhost": [gpu]}

        async def measure():
            # Running jobs use 60 bytes on this card. Parked jobs retain 10.
            used = 0
            for name in names:
                if (tmp_path / name).with_suffix(".0").exists():
                    parked = "sleep" in events[name] and events[name][-1] in ("sleep", "finish")
                    if events[name][-2:] == ["activate", "finish"]:
                        parked = False
                    used += 10 if parked else 60
            return {gpu: 200 - used}

        yield measure

    monkeypatch.setattr(launcher, "allocation_reader", reader)
    publications = []

    async def publish(group, state, strict):
        publications.append(state["routes"].copy())

    async with AsyncExitStack() as stack:
        templates = {}
        for name in names:
            address = await stack.enter_async_context(
                worker_endpoint(tmp_path / name, gpu, events[name])
            )
            templates[name] = Template(
                address=address, role="generation", parked_tags=("model",), gpu_uuids=(gpu,)
            )
        cfg = ResourceGroup(
            templates=templates, profiles={name: (name,) for name in names}, primary=("primary",)
        )
        tx = SwitchTransactionCoordinator(
            {"G": cfg}, Store(), "test", InstanceClient(_KEY), publish
        )
        control = await stack.enter_async_context(coordinator_endpoint(tx))
        jobs = []
        exits = {}
        try:
            for revision, name in enumerate(names):
                ready = asyncio.Event()
                member = launcher.MemberLaunch(
                    nodes={"localhost": launcher.Node(gpu_uuids=[gpu])},
                    command=[sys.executable, "-c", _CHILD, str(tmp_path / name)],
                )
                task = asyncio.create_task(
                    launcher.launch(control, "G", name, member, revision, 5, ready, exits)
                )
                jobs.append(task)
                waiter = asyncio.create_task(ready.wait())
                try:
                    done, _ = await asyncio.wait(
                        (waiter, task), timeout=10, return_when=asyncio.FIRST_COMPLETED
                    )
                    if task in done:
                        await task
                    assert waiter in done
                finally:
                    waiter.cancel()
                    await asyncio.gather(waiter, return_exceptions=True)
            assert publications[-1] == {"primary": "open"}
            state = await tx.status("G")
            if switchable:
                assert publications[0] == {}
                for name in names:
                    assert state["hbm_measurements"][name]["wake_bytes"] == {gpu: 50}
                assert events["backup"] == [
                    "bind",
                    "drain",
                    "sleep",
                    "wake",
                    "drain",
                    "sleep",
                    "finish",
                ]
                assert events["primary"] == ["bind", "drain", "sleep", "wake", "activate", "finish"]
            else:
                assert not state.get("hbm_measurements")
                assert events["primary"] == ["bind", "activate", "finish"]
        finally:
            for name in names:
                (tmp_path / name).with_suffix(".exit").touch()
            await asyncio.gather(*jobs, return_exceptions=True)
        assert exits == state["instance_launch_ids"]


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
            SimpleNamespace(returncode=None),
        )
    )
    assert [call.args[0] for call in control.call.await_args_list] == [
        "/switch/launched",
        "/switch/status/g",
        "/switch/launched",
    ]


@pytest.mark.asyncio
async def test_lost_launch_permit_clears_only_own_reservation():
    pending = {}
    control = AsyncMock()

    async def call(path, body=None):
        if path == "/switch/launch":
            pending.update(body)
            raise aiohttp.ServerDisconnectedError()
        if path == "/switch/status/G":
            return {"launch": pending, "revision": 1}
        assert path == "/switch/launch_exited"
        assert body["operation_id"] == pending["operation_id"] and body["all_ranks_exited"]
        return {}

    control.call.side_effect = call
    with pytest.raises(aiohttp.ServerDisconnectedError):
        await launcher._reserve_launch(control, "G", "backup", 0, {"GPU-id": 4096})
    assert control.call.await_count == 3


@pytest.mark.asyncio
async def test_previous_resident_blocks_fleet_start_before_any_spawn(monkeypatch):
    coordinator = AsyncMock(spec=launcher.Control)
    empty = dict(phase="IDLE", instances={}, launch=None, revision=0)
    coordinator.call.side_effect = [empty, {**empty, "instances": {"old": "identity"}}]
    spawn = AsyncMock()
    monkeypatch.setattr(launcher, "launch", spawn)
    with pytest.raises(RuntimeError, match="second.*previous deployment"):
        await launcher.supervise(
            coordinator, SimpleNamespace(groups={"first": {}, "second": {}}), 1
        )
    spawn.assert_not_awaited()


def test_group_exit_requires_this_supervisors_proofs():
    state = dict(
        revision=3,
        instances={"resident": "i"},
        instance_launch_ids={"resident": "l1"},
        launch={"member": "starting", "operation_id": "l2"},
    )
    with pytest.raises(RuntimeError, match="resident"):
        launcher._group_exit_proof("G", state, {})
    with pytest.raises(RuntimeError, match="starting"):
        launcher._group_exit_proof("G", state, {"resident": "l1", "starting": "old"})
    receipt = launcher._group_exit_proof("G", state, {"resident": "l1", "starting": "l2"})
    assert receipt["instances"] == {
        "resident": {"launch_id": "l1", "instance_id": "i", "all_ranks_exited": True}
    }
    assert receipt["launch"] == {
        "member": "starting",
        "operation_id": "l2",
        "all_ranks_exited": True,
    }


def test_local_reaper_waits_for_detached_descendants(tmp_path):
    marker = tmp_path / "pid"
    child = [
        sys.executable,
        "-c",
        "import pathlib,subprocess,sys; "
        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True); "
        "pathlib.Path(sys.argv[1]).write_text(str(p.pid))",
        str(marker),
    ]
    with tempfile.TemporaryFile() as receipt:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                launcher._node_script(launcher._reap_worker),
                str(receipt.fileno()),
                *child,
            ],
            pass_fds=(receipt.fileno(),),
            timeout=10,
        )
        assert result.returncode == 0
        receipt.seek(0)
        assert receipt.read() == b"exited"
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)
    with tempfile.TemporaryFile() as receipt:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                launcher._node_script(launcher._reap_worker),
                str(receipt.fileno()),
                str(tmp_path / "missing"),
            ],
            pass_fds=(receipt.fileno(),),
            timeout=10,
        )
        assert result.returncode != 0
        receipt.seek(0)
        assert receipt.read() == b"exited"
