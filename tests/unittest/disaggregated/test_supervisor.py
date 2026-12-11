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
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock

import aiohttp
import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import TestServer
from pydantic import ValidationError

from tensorrt_llm.commands import supervisor
from tensorrt_llm.commands.supervisor_config import FleetConfig
from tensorrt_llm.commands.supervisor_control import worker_control
from tensorrt_llm.serve.runtime_control_auth import (
    RuntimeControlReplayCache,
    validate_runtime_control_request,
)
from tensorrt_llm.serve.switch_transaction import (
    InstanceClient,
    InstanceControlError,
    ResourceGroup,
    Template,
)

pytestmark = pytest.mark.cpu_only


def _group():
    return {
        "name": "elastic",
        "node_num": 2,
        "gpu_per_node": 4,
        "gpu_num": 8,
        "primary": "prefill",
        "group": [
            {"name": "prefill", "role": "context", "replicas": 1, "config": "./prefill.yaml"},
            {"name": "decode", "role": "generation", "replicas": 2, "config": "./decode.yaml"},
        ],
    }


def test_named_fleet_compiles_profiles_and_restores_placement(monkeypatch, tmp_path):
    group = _group()
    fixed = {
        "name": "resident",
        "node_num": 1,
        "gpu_per_node": 1,
        "gpu_num": 1,
        "primary": "prefill",
        "group": [
            {"name": "prefill", "role": "context", "replicas": 1, "config": "singleton.yaml"}
        ],
    }
    config = tmp_path / "fleet.yaml"
    config.write_text(yaml.safe_dump({"instances": [group, fixed]}))
    for name, size in (("prefill", 8), ("decode", 4), ("singleton", 1)):
        (tmp_path / f"{name}.yaml").write_text(f"tensor_parallel_size: {size}\n")
    monkeypatch.setenv("TRTLLM_RUNTIME_CONTROL_API_KEY", "test")
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    inventory = {
        host: [f"{host}-{index}" for index in range(size)]
        for host, size in (("a", 4), ("b", 4), ("c", 1))
    }
    discovery = AsyncMock(return_value=inventory)
    monkeypatch.setattr(supervisor, "discover_allocation", discovery)
    warm = AsyncMock()
    monkeypatch.setattr(supervisor, "supervise", warm)
    lookup = AsyncMock(side_effect=supervisor.ControlError(404, "empty deployment"))
    monkeypatch.setattr(supervisor.Control, "call", lookup)
    active_controls = []

    @asynccontextmanager
    async def worker_control(groups, key, coordinator_url, address=None):
        active_controls.append(address)
        yield "localhost:9000"

    monkeypatch.setattr(supervisor, "worker_control", worker_control)
    args = ["checkpoint", "--config", str(config)]
    supervisor.main(args)
    control, deployment, _ = warm.await_args.args
    assert control.url == "http://127.0.0.1:7999"
    lookup.assert_awaited_once_with("/switch/topology")
    assert set(warm.await_args.kwargs["on_group_ready"]) == {"elastic"}
    elastic = deployment.groups["elastic"]
    assert elastic.primary == ("prefill-0",)
    assert elastic.profiles == {"prefill": ("prefill-0",), "decode": ("decode-0", "decode-1")}
    assert deployment.groups["resident"].profiles == {"prefill": ("prefill-0",)}
    placement = deployment.launch["elastic"]
    assert set(placement["prefill-0"].nodes) == {"a", "b"}
    assert elastic.templates["prefill-0"].devices == (
        elastic.templates["decode-0"].devices | elastic.templates["decode-1"].devices
    )
    assert elastic.templates["decode-0"].devices.isdisjoint(elastic.templates["decode-1"].devices)
    assert set(deployment.launch["resident"]["prefill-0"].nodes) == {"c"}
    for name, launch in placement.items():
        leaf = launch.command[launch.command.index("--config") + 1]
        assert Path(leaf) == tmp_path / f"{name.rsplit('-', 1)[0]}.yaml"
        assert (
            launch.command[launch.command.index("--server_role") + 1]
            == elastic.templates[name].role.upper()
        )
    recovered = deployment.model_dump(mode="json", include={"groups", "policy"})
    recovered["groups"]["elastic"]["templates"]["prefill-0"]["address"] = "a:9999"
    lookup.side_effect = None
    lookup.return_value = recovered
    discovery.return_value = dict(reversed(tuple(inventory.items())))
    supervisor.main(args)
    assert active_controls == [None, "localhost:9000"]
    restored = warm.await_args.args[1]
    assert restored.groups["elastic"].templates["prefill-0"].address == "a:9999"
    for name in placement:
        assert restored.launch["elastic"][name].nodes == placement[name].nodes

    (tmp_path / "decode.yaml").write_text("tensor_parallel_size: 2\n")
    with pytest.raises(SystemExit) as failed:
        supervisor.main(args)
    assert failed.value.code == 1 and discovery.await_count == 2 and warm.await_count == 2


def test_invalid_fleet_names_and_sizes():
    group = _group()
    invalid = [
        ({"instances": [group, deepcopy(group)]}, "Group names"),
        ({"instances": [{**group, "gpu_num": 4}]}, "gpu_num"),
        ({"instances": [{**group, "primary": "typo"}]}, "primary"),
        ({"instances": [{**group, "group": group["group"] * 2}]}, "profile names"),
        (
            {"instances": [{**group, "group": [{**group["group"][0], "replicas": True}]}]},
            "replicas",
        ),
        ({"instances": [{**group, "command": ["trtllm-serve"]}]}, "command"),
    ]
    for document, error in invalid:
        with pytest.raises(ValidationError, match=error):
            FleetConfig.model_validate(document)


def test_supervisor_dispatches_signed_commands_to_owned_workers() -> None:
    async def exercise() -> None:
        key = "test-key"
        cache = RuntimeControlReplayCache()
        calls = []

        async def receive(request: web.Request) -> web.Response:
            validate_runtime_control_request(
                key, request.method, request.path, await request.read(), request.headers, cache
            )
            calls.append((request.method, request.path))
            if request.method == "GET":
                return web.json_response({"phase": "PARKED"})
            return web.json_response(await request.json())

        app = web.Application()
        app.router.add_get("/standby/status", receive)
        app.router.add_post("/standby/bind", receive)
        async with TestServer(app) as worker:
            address = f"{worker.host}:{worker.port}"
            group = ResourceGroup(
                templates={
                    "prefill-0": Template(
                        address=address,
                        role="context",
                        gpu_uuids=("GPU-A",),
                        parked_tags=("model",),
                    )
                },
                reserve_bytes=0,
                primary=("prefill-0",),
            )
            async with worker_control({"elastic": group}, key, "http://127.0.0.1") as endpoint:
                owner = InstanceClient(key, {address: ("supervisor", endpoint)})
                assert await owner(address, "status", {}) == {"phase": "PARKED"}
                command = {"operation_id": "switch", "group_revision": 3}
                assert await owner(address, "bind", command) == command
                async with aiohttp.ClientSession() as session:
                    async with session.post(f"http://{endpoint}/fleet/command", json={}) as reply:
                        assert reply.status == 401
                owner.set_endpoints({"unknown:1": ("supervisor", endpoint)})
                with pytest.raises(InstanceControlError) as rejected:
                    await owner("unknown:1", "bind", command)
                assert rejected.value.status == 404
                assert calls == [("GET", "/standby/status"), ("POST", "/standby/bind")]
            async with worker_control(
                {"elastic": group}, key, "http://127.0.0.1", endpoint
            ) as restored:
                assert restored == endpoint

    asyncio.run(exercise())
