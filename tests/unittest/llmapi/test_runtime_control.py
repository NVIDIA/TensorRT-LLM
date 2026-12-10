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

import json
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tensorrt_llm import LLM
from tensorrt_llm.executor.utils import EngineDeadError
from tensorrt_llm.llmapi import RuntimeMemoryStatus, SleepConfig
from tensorrt_llm.llmapi.async_llm import AsyncLLM
from tensorrt_llm.serve.openai_server import OpenAIServer
from tensorrt_llm.serve.runtime_control_auth import (
    RUNTIME_CONTROL_NONCE_HEADER,
    RUNTIME_CONTROL_TIMESTAMP_HEADER,
    RuntimeControlReplayCache,
    build_runtime_control_auth_headers,
    validate_runtime_control_request,
)

pytestmark = pytest.mark.cpu_only


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["release", "resume"])
@pytest.mark.parametrize(
    "error,status_code",
    [
        (ValueError("invalid tag"), 400),
        (RuntimeError("Ray sleep/wakeup is in progress: admission transition 'parking'."), 409),
        (EngineDeadError(ValueError("capacity failed after dispatch")), 500),
    ],
)
async def test_legacy_rl_memory_routes_normalize_failures(
    method: str, error: Exception, status_code: int
) -> None:
    """Keep legacy RL error responses consistent with authenticated controls.

    Args:
        method: Release or resume API to exercise.
        error: Failure returned by the runtime operation.
        status_code: HTTP status required by the runtime control contract.
    """
    server = _make_server(asynchronous=True)
    getattr(server.generator, method).side_effect = error
    response = await getattr(server, f"{method}_memory")(SimpleNamespace(tags=["kv_cache"]))
    assert response.status_code == status_code


def _make_server(*, asynchronous: bool = False, replay_cache_capacity: int = 4096) -> OpenAIServer:
    server = object.__new__(OpenAIServer)
    server.app = FastAPI()
    generator_cls = AsyncLLM if asynchronous else LLM
    server.generator = object.__new__(generator_cls)
    server.generator.args = SimpleNamespace(sleep_config=SleepConfig())
    method_factory = AsyncMock if asynchronous else MagicMock
    server.generator.release = method_factory()
    server.generator.resume = method_factory()
    server.generator.get_memory_status = method_factory(
        return_value=RuntimeMemoryStatus(state="running", parked_tags=[])
    )
    server._enable_runtime_control_endpoints = True
    server._runtime_control_api_key = "secret"
    server._runtime_control_replay_cache = RuntimeControlReplayCache(replay_cache_capacity)
    server._register_runtime_control_routes()
    return server


def _signed_headers(
    method: str,
    path: str,
    body: bytes,
    key: str = "secret",
    *,
    timestamp: int | None = None,
    nonce: str | None = None,
) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    headers.update(
        build_runtime_control_auth_headers(
            key, method, path, body, timestamp=timestamp, nonce=nonce
        )
    )
    return headers


def _post(client: TestClient, path: str, payload=None):
    body = b"" if payload is None else json.dumps(payload).encode("utf-8")
    return client.post(path, content=body, headers=_signed_headers("POST", path, body))


def test_runtime_control_routes_are_authenticated():
    server = _make_server()

    with TestClient(server.app) as client:
        response = client.post("/release_memory", content=b"")

    assert response.status_code == 401
    server.generator.release.assert_not_called()


def test_signature_covers_exact_body():
    server = _make_server()
    signed_body = json.dumps({"tags": ["model"]}).encode("utf-8")
    other_body = json.dumps({"tags": ["kv_cache"]}).encode("utf-8")

    with TestClient(server.app) as client:
        response = client.post(
            "/release_memory",
            content=other_body,
            headers=_signed_headers("POST", "/release_memory", signed_body),
        )

    assert response.status_code == 401
    server.generator.release.assert_not_called()


@pytest.mark.parametrize(
    ("signed_method", "signed_path"),
    [
        ("GET", "/release_memory"),
        ("POST", "/resume_memory"),
        ("GET", "/memory_status"),
    ],
)
def test_signature_covers_http_method_and_route(signed_method, signed_path):
    server = _make_server()
    body = b""

    with TestClient(server.app) as client:
        response = client.post(
            "/release_memory",
            content=body,
            headers=_signed_headers(signed_method, signed_path, body),
        )

    assert response.status_code == 401
    server.generator.release.assert_not_called()


@pytest.mark.parametrize("payload", [None, {}])
def test_release_omitted_tags_selects_defaults(payload):
    server = _make_server()

    with TestClient(server.app) as client:
        response = _post(client, "/release_memory", payload)

    assert response.status_code == 200
    server.generator.release.assert_called_once_with(None)


def test_explicit_tags_are_forwarded_to_sync_llm():
    server = _make_server()

    with TestClient(server.app) as client:
        response = _post(client, "/resume_memory", {"tags": ["model", "kv_cache"]})

    assert response.status_code == 200
    server.generator.resume.assert_called_once_with(["model", "kv_cache"])


@pytest.mark.asyncio
async def test_async_generator_is_awaited_directly():
    server = _make_server(asynchronous=True)

    response = await server.runtime_release_memory(None)

    assert response.status_code == 200
    server.generator.release.assert_awaited_once_with(None)


def test_memory_status_signs_empty_body():
    server = _make_server()
    headers = _signed_headers("GET", "/memory_status", b"")

    with TestClient(server.app) as client:
        response = client.get("/memory_status", headers=headers)

    assert response.status_code == 200
    assert response.json() == {"state": "running", "parked_tags": [], "failure_reason": None}


def test_invalid_worker_status_is_an_internal_error():
    server = _make_server()
    server.generator.get_memory_status.side_effect = ValueError("invalid worker status")
    headers = _signed_headers("GET", "/memory_status", b"")

    with TestClient(server.app) as client:
        response = client.get("/memory_status", headers=headers)

    assert response.status_code == 500
    assert response.json()["error"]["message"] == "invalid worker status"


@pytest.mark.parametrize(
    "error, expected_status",
    [
        (ValueError("bad tag"), 400),
        (RuntimeError("Runtime memory is already parked"), 409),
        (RuntimeError("Cannot resume runtime memory while state is 'waking'."), 409),
        (OSError("worker failed"), 500),
    ],
)
def test_release_error_mapping(error, expected_status):
    server = _make_server()
    server.generator.release.side_effect = error

    with TestClient(server.app) as client:
        response = _post(client, "/release_memory", {"tags": ["model"]})

    assert response.status_code == expected_status
    assert response.json()["error"]["message"] == str(error)


def test_explicit_empty_tags_are_rejected():
    server = _make_server()

    with TestClient(server.app) as client:
        response = _post(client, "/release_memory", {"tags": []})

    assert response.status_code == 400
    server.generator.release.assert_not_called()


@pytest.mark.parametrize(
    "missing_header",
    [RUNTIME_CONTROL_TIMESTAMP_HEADER, RUNTIME_CONTROL_NONCE_HEADER],
)
def test_runtime_control_rejects_missing_replay_headers(missing_header):
    server = _make_server()
    body = b""
    headers = _signed_headers("POST", "/release_memory", body)
    headers.pop(missing_header)

    with TestClient(server.app) as client:
        response = client.post("/release_memory", content=body, headers=headers)

    assert response.status_code == 401
    server.generator.release.assert_not_called()


@pytest.mark.parametrize(
    ("header", "invalid_value"),
    [
        (RUNTIME_CONTROL_TIMESTAMP_HEADER, "not-a-timestamp"),
        (RUNTIME_CONTROL_NONCE_HEADER, "0" * 31),
        (RUNTIME_CONTROL_NONCE_HEADER, "A" * 32),
    ],
)
def test_runtime_control_rejects_malformed_replay_headers(header, invalid_value):
    server = _make_server()
    body = b""
    headers = _signed_headers("POST", "/release_memory", body)
    headers[header] = invalid_value

    with TestClient(server.app) as client:
        response = client.post("/release_memory", content=body, headers=headers)

    assert response.status_code == 401
    server.generator.release.assert_not_called()


@pytest.mark.parametrize("timestamp_delta", [-301, 301])
def test_runtime_control_rejects_timestamps_outside_window(timestamp_delta):
    server = _make_server()
    body = b""
    headers = _signed_headers(
        "POST",
        "/release_memory",
        body,
        timestamp=int(time.time()) + timestamp_delta,
    )

    with TestClient(server.app) as client:
        response = client.post("/release_memory", content=body, headers=headers)

    assert response.status_code == 401
    server.generator.release.assert_not_called()


@pytest.mark.parametrize("timestamp_delta", [-300, 300])
def test_runtime_control_accepts_timestamp_window_boundaries(timestamp_delta):
    current_time = 1_000
    headers = _signed_headers(
        "POST",
        "/release_memory",
        b"",
        timestamp=current_time + timestamp_delta,
    )

    validate_runtime_control_request(
        "secret",
        "POST",
        "/release_memory",
        b"",
        headers,
        RuntimeControlReplayCache(),
        current_time=current_time,
    )


def test_runtime_control_rejects_duplicate_request_nonce():
    server = _make_server()
    body = b""
    headers = _signed_headers("POST", "/release_memory", body)

    with TestClient(server.app) as client:
        first_response = client.post("/release_memory", content=body, headers=headers)
        resume_response = _post(client, "/resume_memory")
        replay_response = client.post("/release_memory", content=body, headers=headers)

    assert resume_response.status_code == 200
    server.generator.resume.assert_called_once_with(None)
    assert first_response.status_code == 200
    assert replay_response.status_code == 401
    server.generator.release.assert_called_once_with(None)


def test_runtime_control_rejects_nonce_reuse_for_changed_request():
    server = _make_server()
    timestamp = int(time.time())
    nonce = "a" * 32
    body = b""
    release_headers = _signed_headers(
        "POST",
        "/release_memory",
        body,
        timestamp=timestamp,
        nonce=nonce,
    )
    resume_headers = _signed_headers(
        "POST",
        "/resume_memory",
        body,
        timestamp=timestamp,
        nonce=nonce,
    )

    with TestClient(server.app) as client:
        release_response = client.post("/release_memory", content=body, headers=release_headers)
        replay_response = client.post("/resume_memory", content=body, headers=resume_headers)

    assert release_response.status_code == 200
    assert replay_response.status_code == 401
    server.generator.release.assert_called_once_with(None)
    server.generator.resume.assert_not_called()


def test_runtime_control_replay_cache_fails_closed_at_capacity():
    server = _make_server(replay_cache_capacity=1)
    body = b""

    with TestClient(server.app) as client:
        first_response = client.post(
            "/release_memory",
            content=body,
            headers=_signed_headers("POST", "/release_memory", body, nonce="a" * 32),
        )
        capacity_response = client.post(
            "/resume_memory",
            content=body,
            headers=_signed_headers("POST", "/resume_memory", body, nonce="b" * 32),
        )

    assert first_response.status_code == 200
    assert capacity_response.status_code == 401
    server.generator.resume.assert_not_called()


def test_runtime_control_replay_cache_removes_only_expired_entries():
    replay_cache = RuntimeControlReplayCache(max_entries=1)
    first_headers = _signed_headers("POST", "/release_memory", b"", timestamp=1_000, nonce="a" * 32)
    validate_runtime_control_request(
        "secret",
        "POST",
        "/release_memory",
        b"",
        first_headers,
        replay_cache,
        current_time=1_000,
    )

    replacement_headers = _signed_headers(
        "POST", "/release_memory", b"", timestamp=1_301, nonce="b" * 32
    )
    validate_runtime_control_request(
        "secret",
        "POST",
        "/release_memory",
        b"",
        replacement_headers,
        replay_cache,
        current_time=1_301,
    )


def test_invalid_signature_does_not_consume_nonce_capacity():
    replay_cache = RuntimeControlReplayCache(max_entries=1)
    invalid_headers = _signed_headers(
        "POST",
        "/release_memory",
        b"",
        key="wrong-secret",
        timestamp=1_000,
        nonce="a" * 32,
    )
    with pytest.raises(ValueError, match="authentication"):
        validate_runtime_control_request(
            "secret",
            "POST",
            "/release_memory",
            b"",
            invalid_headers,
            replay_cache,
            current_time=1_000,
        )

    valid_headers = _signed_headers("POST", "/release_memory", b"", timestamp=1_000, nonce="b" * 32)
    validate_runtime_control_request(
        "secret",
        "POST",
        "/release_memory",
        b"",
        valid_headers,
        replay_cache,
        current_time=1_000,
    )


def test_runtime_control_rejects_concurrent_nonce_reuse():
    replay_cache = RuntimeControlReplayCache()
    timestamp = int(time.time())
    headers = _signed_headers(
        "POST",
        "/release_memory",
        b"",
        timestamp=timestamp,
        nonce="a" * 32,
    )

    def validate_once():
        try:
            validate_runtime_control_request(
                "secret",
                "POST",
                "/release_memory",
                b"",
                headers,
                replay_cache,
                current_time=timestamp,
            )
        except ValueError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as executor:
        accepted = list(executor.map(lambda _: validate_once(), range(2)))

    assert sorted(accepted) == [False, True]


def test_legacy_and_generic_controls_are_mutually_exclusive():
    with pytest.raises(ValueError, match="cannot both be enabled"):
        OpenAIServer(
            generator=MagicMock(),
            model="model",
            tool_parser=None,
            server_role=None,
            metadata_server_cfg=None,
            enable_rl_control_endpoints=True,
            rl_control_api_key="legacy-secret",
            enable_runtime_control_endpoints=True,
            runtime_control_api_key="secret",
        )


@pytest.mark.parametrize("generator_cls", [LLM, AsyncLLM])
def test_runtime_control_rejects_multiple_frontends(generator_cls):
    generator = object.__new__(generator_cls)
    generator.args = SimpleNamespace(
        sleep_config=SleepConfig(), num_serve_frontends=2, env_overrides=None
    )

    with pytest.raises(ValueError, match="require num_serve_frontends=1"):
        OpenAIServer(
            generator=generator,
            model="model",
            tool_parser=None,
            server_role=None,
            metadata_server_cfg=None,
            enable_runtime_control_endpoints=True,
            runtime_control_api_key="secret",
        )


@pytest.mark.asyncio
async def test_standby_commands_share_fences_and_health_across_transports(monkeypatch):
    grpc = pytest.importorskip("grpc")
    pytest.importorskip("grpc_health")
    from grpc_health.v1 import health_pb2, health_pb2_grpc

    from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
    from tensorrt_llm.executor.standby import StandbyInstance
    from tensorrt_llm.grpc.openengine.bindings import standby_pb2, standby_pb2_grpc
    from tensorrt_llm.grpc.openengine.server import OpenEngineServer

    monkeypatch.setenv("TRTLLM_STANDBY_ROLE", "active")
    monkeypatch.setenv("TRTLLM_RUNTIME_CONTROL_API_KEY", "secret")
    monkeypatch.setenv("TRTLLM_STANDBY_LAUNCH_ID", "test-launch")
    monkeypatch.delenv("TRTLLM_STANDBY_PROBE", raising=False)
    queue = ExecutorRequestQueue(None, 1, False, 0.0)
    queue.standby = StandbyInstance(queue, "active")

    def complete_drain(instance, timeout):
        with queue.enqueue_lock:
            instance.remaining = 0

    engine = SimpleNamespace(wait_standby_drain=MagicMock(side_effect=complete_drain))
    worker = SimpleNamespace(engine=engine)
    http = _make_server()

    def dispatch(action, payload):
        return queue.standby.execute(worker, action, payload)

    http.generator.standby_control = dispatch
    http.generator.args.guided_decoding_backend = None
    llm = SimpleNamespace(
        args=http.generator.args,
        llm_id="test",
        tokenizer=None,
        _check_health=lambda: True,
        standby_control=dispatch,
    )
    server = OpenEngineServer("127.0.0.1", 0, llm, "test-model")
    await server.start()
    try:
        with TestClient(http.app) as client:
            assert client.get("/standby/status").status_code == 401
            status = client.get(
                "/standby/status", headers=_signed_headers("GET", "/standby/status", b"")
            )
            assert status.status_code == 200
            instance_id = status.json()["instance_id"]
            fields = dict(expected_instance_id=instance_id, group_revision=1, operation_id="switch")
            bound = _post(client, "/standby/bind", {**fields, "command_id": "bind"})
            assert bound.status_code == 200 and bound.json()["bound"]
            drain = {**fields, "command_id": "drain", "timeout_seconds": 5}
            drained = _post(client, "/standby/drain", drain)
            assert drained.status_code == 200 and drained.json()["phase"] == "DRAINED"
            assert not drained.json()["admission_open"]
            address = f"127.0.0.1:{server.port}"
            async with grpc.aio.insecure_channel(address) as channel:
                stub = standby_pb2_grpc.StandbyStub(channel)

                def execute(params, key="secret"):
                    command = standby_pb2.StandbyCommand(
                        action=standby_pb2.STANDBY_ACTION_DRAIN, **params
                    )
                    signature = build_runtime_control_auth_headers(
                        key,
                        "POST",
                        "/trtllm.openengine.v1.Standby/Execute",
                        command.SerializeToString(deterministic=True),
                    )
                    return stub.Execute(command, metadata=list(signature.items()), timeout=5)

                retried = await execute(drain)
                for field, value in drained.json().items():
                    if value is None:
                        assert not retried.HasField(field)
                    else:
                        assert getattr(retried, field) == value
                assert retried.launch_id == "test-launch" and retried.remaining_count == 0
                engine.wait_standby_drain.assert_called_once()
                with pytest.raises(grpc.aio.AioRpcError) as denied:
                    await execute(drain, key="wrong")
                assert denied.value.code() == grpc.StatusCode.UNAUTHENTICATED
                stale = {**drain, "group_revision": 2}
                with pytest.raises(grpc.aio.AioRpcError) as rejected:
                    await execute(stale)
                assert rejected.value.code() == grpc.StatusCode.FAILED_PRECONDITION
                assert _post(client, "/standby/drain", stale).status_code == 409
                health = health_pb2_grpc.HealthStub(channel)
                for service, expectation in (("liveness", "SERVING"), ("inference", "NOT_SERVING")):
                    readiness = await health.Check(
                        health_pb2.HealthCheckRequest(service=service), timeout=5
                    )
                    assert readiness.status == health_pb2.HealthCheckResponse.ServingStatus.Value(
                        expectation
                    )
    finally:
        await server.stop(grace=0)
