# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tensorrt_llm.llmapi.disagg_utils import ServerRole, parse_disagg_config_file
from tensorrt_llm.llmapi.worker_profiles import ExecutionProfile, pop_worker_profiles
from tensorrt_llm.serve.api.ops.worker_profiles.serving import (
    ProfileCoordinator,
    WorkerProfileServing,
)
from tensorrt_llm.serve.openai_protocol.control import SwitchProfile

pytestmark = pytest.mark.cpu_only


def test_profiles_from_worker_yaml(tmp_path):
    (tmp_path / "other.yaml").write_text("enable_attention_dp: true\n")
    config = tmp_path / "worker.yaml"
    config.write_text("""
context_servers:
  num_instances: 2
  max_batch_size: 32
  profile_name: ctx-tep
  alternative:
  - profile_name: ctx-dep
    config_path: other.yaml
  - profile_name: gen-dep
    role: GENERATION
    llm_args: {enable_attention_dp: true, max_batch_size: 8}
generation_servers:
  num_instances: 1
""")
    a, b, gen = parse_disagg_config_file(config).server_configs
    assert a.profiles == b.profiles and gen.profiles is None
    assert "alternative" not in a.other_args and "profile_name" not in a.other_args
    first, second = a.profiles.alternatives
    assert first.llm_args == {"enable_attention_dp": True}
    assert second.role == "GENERATION"
    first.llm_args.clear()
    assert b.profiles.alternatives[0].llm_args == {"enable_attention_dp": True}


@pytest.mark.parametrize(
    "entry",
    [
        {"profile_name": "a", "llm_args": {}},
        {"profile_name": "  ", "llm_args": {}},
        {"profile_name": "b", "config_path": "without-base.yaml"},
        {"profile_name": "b", "config_path": "x", "llm_args": {}},
        {"profile_name": "b", "role": "bad", "llm_args": {}},
        {"profile_name": "b", "llm_args": {"alternative": []}},
        {"profile_name": "b", "llm_args": {"port": 8000}},
        {"profile_name": "b"},
    ],
)
def test_invalid_alternative(entry):
    with pytest.raises(ValueError):
        pop_worker_profiles({"profile_name": "a", "alternative": [entry]})


@pytest.mark.asyncio
async def test_worker_local_admission_and_replay():
    calls = []
    profiles = [
        ExecutionProfile("a", "CONTEXT", True, 32, 1024),
        ExecutionProfile("b", "CONTEXT", True, 8, 1024),
        ExecutionProfile("c", "GENERATION", True, 32, 1024),
    ]

    def activate(target, epoch, timeout):
        calls.append((target.name, epoch))
        return [{"rank": 0}, {"rank": 1}]

    worker = WorkerProfileServing(profiles, activate)
    other = WorkerProfileServing(profiles, activate)
    app = FastAPI()
    from tensorrt_llm.serve.middleware.register import register_middlewares

    app.state.profile_admission = worker
    register_middlewares(app, collect_perf_metrics=False)
    started, release = asyncio.Event(), asyncio.Event()

    @app.post("/v1/completions")
    async def generate():
        from tensorrt_llm.serve.openai_protocol.common import DisaggregatedParams
        from tensorrt_llm.serve.openai_protocol.disagg import to_llm_disaggregated_params

        params = to_llm_disaggregated_params(DisaggregatedParams(request_type="context_only"))
        assert params.worker_assignment == worker.assignment
        started.set()
        await release.wait()

    command = SwitchProfile(
        worker_id=worker.worker_id, target_profile="b", operation_id="one", expected_epoch=0
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:

        async def send(assignment):
            return await client.post(
                "/v1/completions", headers={"x-trtllm-worker-profile": assignment}
            )

        old = worker.assignment
        active = asyncio.create_task(send(old))
        await asyncio.wait_for(started.wait(), 2)
        switch = asyncio.create_task(worker.switch(command))
        await asyncio.sleep(0)
        assert (await send(old)).status_code == 409
        assert not calls
        release.set()
        assert (await active).status_code == 200
        first = await switch
        assert first["active_profile"] == "b" and first["role"] == "CONTEXT"
        assert other.current.name == "a" and other.epoch == 0
        assert await worker.switch(command) == first
        for update in (
            {"operation_id": "stale"},
            {"target_profile": "c"},
            {"operation_id": "bad", "expected_epoch": 1, "target_profile": "x"},
        ):
            with pytest.raises(ValueError):
                await worker.switch(command.model_copy(update=update))
        for epoch, name in enumerate(("c", "a"), 1):
            await worker.switch(
                command.model_copy(
                    update={"operation_id": name, "expected_epoch": epoch, "target_profile": name}
                )
            )
        assert calls == [("b", 1), ("c", 2), ("a", 3)]
        assert (await send(old)).status_code == 409
        assert (await send(other.assignment)).status_code == 409
        assert (await send(worker.assignment)).status_code == 200


def test_resolve_native_worker_args(monkeypatch):
    from tensorrt_llm.commands.serve import (
        _build_llm_args_from_disagg_server_cfg,
        _resolve_worker_profiles,
    )

    # A custom tokenizer is instantiated separately for each TorchLlmArgs.
    monkeypatch.setattr(
        "tensorrt_llm.llmapi.llm_args.load_custom_tokenizer", lambda *args, **kwargs: object()
    )
    args = dict(
        custom_tokenizer="deepseek_v41",
        gpus_per_node=2,
        tensor_parallel_size=2,
        enable_attention_dp=True,
        moe_expert_parallel_size=2,
        max_batch_size=32,
        max_num_tokens=1024,
    )
    initial = _build_llm_args_from_disagg_server_cfg(dict(model="/tmp/test", **args))
    declaration = dict(
        profile_name="primary",
        alternative=[
            dict(profile_name="small", llm_args=dict(args, max_batch_size=8)),
            dict(profile_name="gen", role="GENERATION", llm_args=args),
        ],
    )
    profiles = pop_worker_profiles(declaration)
    resolved = _resolve_worker_profiles(profiles, ServerRole.CONTEXT, initial)
    assert [(p.name, p.role, p.max_batch_size) for p in resolved] == [
        ("primary", "CONTEXT", 32),
        ("small", "CONTEXT", 8),
        ("gen", "GENERATION", 32),
    ]
    profiles.alternatives[0].llm_args["tokenizer"] = "/tmp/another-tokenizer"
    with pytest.raises(ValueError, match="tokenizer"):
        _resolve_worker_profiles(profiles, ServerRole.CONTEXT, initial)
    del profiles.alternatives[0].llm_args["tokenizer"]
    profiles.alternatives[0].llm_args["enable_attention_dp"] = False
    with pytest.raises(ValueError, match="enable_attention_dp"):
        _resolve_worker_profiles(profiles, ServerRole.CONTEXT, initial)

    args.update(
        modeling_v2="off",
        disable_mm_encoder=True,
        kv_cache_config=dict(use_kv_cache_manager_v2=True, enable_block_reuse=False),
        cache_transceiver_config=dict(backend="NIXL", transceiver_runtime="PYTHON"),
    )
    for dep in (True, False):
        initial = _build_llm_args_from_disagg_server_cfg(
            dict(model="/tmp/test", **dict(args, enable_attention_dp=dep))
        )
        profiles = pop_worker_profiles(
            dict(
                profile_name="first",
                alternative=[
                    dict(profile_name="second", llm_args=dict(args, enable_attention_dp=not dep))
                ],
            )
        )
        pair = _resolve_worker_profiles(profiles, ServerRole.CONTEXT, initial)
        assert [(p.role, p.enable_attention_dp) for p in pair] == [
            ("CONTEXT", dep),
            ("CONTEXT", not dep),
        ]
        profiles.alternatives[0].llm_args["max_num_tokens"] = 2048
        with pytest.raises(ValueError, match="max_num_tokens"):
            _resolve_worker_profiles(profiles, ServerRole.CONTEXT, initial)


@pytest.mark.asyncio
async def test_coordinator_refreshes_selected_worker_only():
    from tensorrt_llm.serve.router import RoundRobinRouter

    worker = WorkerProfileServing(
        [
            ExecutionProfile("a", "CONTEXT", True, 32, 1024),
            ExecutionProfile("b", "CONTEXT", False, 8, 1024),
            ExecutionProfile("c", "GENERATION", True, 32, 1024),
        ],
        lambda *_: [{"rank": 0}, {"rank": 1}],
    )
    ctx = RoundRobinRouter(ServerRole.CONTEXT, ["one", "two"])
    gen = RoundRobinRouter(ServerRole.GENERATION, ["three"])
    ctx._prepared_ready_servers.update(ctx.servers)
    ctx._server_info.update(one={"worker_profiles": worker.info()}, two={"untouched": True})
    coordinator = ProfileCoordinator(SimpleNamespace(ctx_router=ctx, gen_router=gen), "key")

    async def fetch(*_):
        return {"worker_profiles": worker.info()}

    ctx._fetch_server_info = gen._fetch_server_info = fetch

    async def send(address, cmd):
        assert address == "one" and ctx.servers == ["two"]
        result = await worker.switch(cmd)
        if coordinator._send.await_count == 1:
            raise TimeoutError("Lost reply after commit")
        return result

    coordinator._send = AsyncMock(side_effect=send)
    for epoch, name in enumerate(("b", "c")):
        command = SwitchProfile(
            worker_id=worker.worker_id, expected_epoch=epoch, operation_id=name, target_profile=name
        )
        if epoch == 0:
            with pytest.raises(TimeoutError, match="Lost reply"):
                await coordinator.switch(command)
            assert worker.epoch == 1 and ctx.servers == ["two"]
            with pytest.raises(ValueError, match="already switching"):
                await coordinator.switch(command.model_copy(update={"operation_id": "new"}))
        result, replay = await asyncio.gather(
            coordinator.switch(command), coordinator.switch(command)
        )
        assert result == replay == await coordinator.switch(command)
        assert result["profile_epoch"] == epoch + 1
        assert ctx.server_infos()["two"] == {"untouched": True}
        active = ctx if name == "b" else gen
        refreshed = active.server_infos()["one"]["worker_profiles"]
        assert refreshed["active_profile"] == name
        assert refreshed["enable_attention_dp"] == (name == "c")
    assert coordinator._send.await_count == 3
    assert ctx.servers == ["two"] and gen.servers == ["three", "one"]


@pytest.mark.asyncio
@pytest.mark.parametrize("standalone", [False, True])
async def test_authenticated_control_route(monkeypatch, standalone):
    from fastapi.routing import APIRoute
    from yarl import URL

    from tensorrt_llm.serve.api.ops.worker_profiles.api_router import attach_coordinator
    from tensorrt_llm.serve.coordinator_auth import CoordinatorRequestSigner
    from tensorrt_llm.serve.coordinator_server import CoordinatorServer
    from tensorrt_llm.serve.kv_hints import KvHintsRoute
    from tensorrt_llm.serve.runtime_control_auth import build_runtime_control_auth_headers

    endpoint = "/switch_worker_profile"
    app = FastAPI()
    worker = WorkerProfileServing([ExecutionProfile("a", "CONTEXT", True, 32, 1024)], None)
    router = SimpleNamespace(
        server_infos=lambda: {"one": {"worker_profiles": worker.info()}}, prepared_servers={"one"}
    )
    service = SimpleNamespace(ctx_router=router, gen_router=None, cluster_storage=None)
    if standalone:
        monkeypatch.setenv("TRTLLM_RUNTIME_CONTROL_API_KEY", "test-key")
        app = CoordinatorServer(service, request_auth_key="internal").app
    else:
        app.router.route_class = KvHintsRoute
        attach_coordinator(app, service, "test-key")
    route = next(
        route for route in app.routes if isinstance(route, APIRoute) and route.path == endpoint
    )
    assert type(route) is app.router.route_class
    command = SwitchProfile(
        worker_id=worker.worker_id, expected_epoch=0, operation_id="same", target_profile="a"
    )
    body = command.model_dump_json().encode()
    headers = {"Content-Type": "application/json"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.post(endpoint, content=body, headers=headers)).status_code == 401
        headers.update(build_runtime_control_auth_headers("test-key", "POST", endpoint, body))
        if standalone:
            assert (await client.post(endpoint, content=body, headers=headers)).status_code == 401
            signer = CoordinatorRequestSigner("internal")
            headers.update(signer.headers("POST", URL(endpoint), body))
        reply = await client.post(endpoint, content=body, headers=headers)
        assert reply.status_code == 200 and reply.json()["profile_epoch"] == 0
        assert (await client.post(endpoint, content=body, headers=headers)).status_code == 401


def test_assignment_pinned_through_client_serialization():
    from tensorrt_llm.serve.disagg_coordinator import DisaggCoordinatorService
    from tensorrt_llm.serve.openai_client import (
        OpenAIHttpClient,
        _encode_request_body,
        bind_worker_profile,
    )
    from tensorrt_llm.serve.openai_protocol.completions import CompletionRequest

    req = CompletionRequest(model="model", prompt="text")
    info = {
        "server_info": {
            "worker_profiles": {
                "worker_id": "one",
                "profile_epoch": 7,
                "profiles": [{"name": "ignored"}],
            }
        }
    }
    compact = DisaggCoordinatorService._compact_route_info(info)
    bind_worker_profile(req, compact)
    info["server_info"]["worker_profiles"]["profile_epoch"] = 9
    client = SimpleNamespace(_role=ServerRole.CONTEXT, _internal_disagg_auth_key=None)
    headers = OpenAIHttpClient._get_request_headers(client, req)
    assert headers["x-trtllm-worker-profile"] == "one/7"
    assert b"one/7" not in _encode_request_body(req)
