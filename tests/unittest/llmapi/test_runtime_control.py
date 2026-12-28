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
from typing import NamedTuple
from unittest.mock import ANY, AsyncMock, MagicMock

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
    server, methods = _make_server(asynchronous=True)
    getattr(methods, method).side_effect = error
    response = await getattr(server, f"{method}_memory")(SimpleNamespace(tags=["kv_cache"]))
    assert response.status_code == status_code


class _ControlMethods(NamedTuple):
    release: MagicMock | AsyncMock
    resume: MagicMock | AsyncMock
    get_memory_status: MagicMock | AsyncMock


def _make_server(
    *, asynchronous: bool = False, replay_cache_capacity: int = 4096, standby: bool = False
) -> tuple[OpenAIServer, _ControlMethods]:
    server = object.__new__(OpenAIServer)
    server.app = FastAPI()
    generator_cls = AsyncLLM if asynchronous else LLM
    server.generator = object.__new__(generator_cls)
    server.generator.args = SimpleNamespace(
        sleep_config=SleepConfig(),
        env_overrides={"TRTLLM_STANDBY_ROLE": "active"} if standby else None,
    )
    method_factory = AsyncMock if asynchronous else MagicMock
    methods = _ControlMethods(
        release=method_factory(),
        resume=method_factory(),
        get_memory_status=method_factory(
            return_value=RuntimeMemoryStatus(state="running", parked_tags=[])
        ),
    )
    server.generator.release = methods.release
    server.generator.resume = methods.resume
    server.generator.get_memory_status = methods.get_memory_status
    server._enable_runtime_control_endpoints = True
    server._runtime_control_api_key = "secret"
    server._runtime_control_replay_cache = RuntimeControlReplayCache(replay_cache_capacity)
    server._register_runtime_control_routes()
    if standby:
        from tensorrt_llm.serve.api.ops.standby.api_router import attach_router
        from tensorrt_llm.serve.api.ops.standby.serving import StandbyServing

        server.app.state.ops_serving_standby = StandbyServing(
            server.generator,
            server._require_runtime_control_auth,
            server._runtime_control_error,
            server._runtime_control_error_response,
        )
        attach_router(server.app)
    return server, methods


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
    server, methods = _make_server()

    with TestClient(server.app) as client:
        response = client.post("/release_memory", content=b"")

    assert response.status_code == 401
    methods.release.assert_not_called()


def test_signature_covers_exact_body():
    server, methods = _make_server()
    signed_body = json.dumps({"tags": ["model"]}).encode("utf-8")
    other_body = json.dumps({"tags": ["kv_cache"]}).encode("utf-8")

    with TestClient(server.app) as client:
        response = client.post(
            "/release_memory",
            content=other_body,
            headers=_signed_headers("POST", "/release_memory", signed_body),
        )

    assert response.status_code == 401
    methods.release.assert_not_called()


@pytest.mark.parametrize(
    ("signed_method", "signed_path"),
    [
        ("GET", "/release_memory"),
        ("POST", "/resume_memory"),
        ("GET", "/memory_status"),
    ],
)
def test_signature_covers_http_method_and_route(signed_method, signed_path):
    server, methods = _make_server()
    body = b""

    with TestClient(server.app) as client:
        response = client.post(
            "/release_memory",
            content=body,
            headers=_signed_headers(signed_method, signed_path, body),
        )

    assert response.status_code == 401
    methods.release.assert_not_called()


@pytest.mark.parametrize("payload", [None, {}])
def test_release_omitted_tags_selects_defaults(payload):
    server, methods = _make_server()

    with TestClient(server.app) as client:
        response = _post(client, "/release_memory", payload)

    assert response.status_code == 200
    methods.release.assert_called_once_with(None)


def test_explicit_tags_are_forwarded_to_sync_llm():
    server, methods = _make_server()

    with TestClient(server.app) as client:
        response = _post(client, "/resume_memory", {"tags": ["model", "kv_cache"]})

    assert response.status_code == 200
    methods.resume.assert_called_once_with(["model", "kv_cache"])


@pytest.mark.asyncio
async def test_async_generator_is_awaited_directly():
    server, methods = _make_server(asynchronous=True)

    response = await server.runtime_release_memory(None)

    assert response.status_code == 200
    methods.release.assert_awaited_once_with(None)


def test_memory_status_signs_empty_body():
    server, _ = _make_server()
    headers = _signed_headers("GET", "/memory_status", b"")

    with TestClient(server.app) as client:
        response = client.get("/memory_status", headers=headers)

    assert response.status_code == 200
    assert response.json() == {"state": "running", "parked_tags": [], "failure_reason": None}


def test_invalid_worker_status_is_an_internal_error():
    server, methods = _make_server()
    methods.get_memory_status.side_effect = ValueError("invalid worker status")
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
    server, methods = _make_server()
    methods.release.side_effect = error

    with TestClient(server.app) as client:
        response = _post(client, "/release_memory", {"tags": ["model"]})

    assert response.status_code == expected_status
    assert response.json()["error"]["message"] == str(error)


def test_explicit_empty_tags_are_rejected():
    server, methods = _make_server()

    with TestClient(server.app) as client:
        response = _post(client, "/release_memory", {"tags": []})

    assert response.status_code == 400
    methods.release.assert_not_called()


@pytest.mark.parametrize(
    "missing_header",
    [RUNTIME_CONTROL_TIMESTAMP_HEADER, RUNTIME_CONTROL_NONCE_HEADER],
)
def test_runtime_control_rejects_missing_replay_headers(missing_header):
    server, methods = _make_server()
    body = b""
    headers = _signed_headers("POST", "/release_memory", body)
    headers.pop(missing_header)

    with TestClient(server.app) as client:
        response = client.post("/release_memory", content=body, headers=headers)

    assert response.status_code == 401
    methods.release.assert_not_called()


@pytest.mark.parametrize(
    ("header", "invalid_value"),
    [
        (RUNTIME_CONTROL_TIMESTAMP_HEADER, "not-a-timestamp"),
        (RUNTIME_CONTROL_NONCE_HEADER, "0" * 31),
        (RUNTIME_CONTROL_NONCE_HEADER, "A" * 32),
    ],
)
def test_runtime_control_rejects_malformed_replay_headers(header, invalid_value):
    server, methods = _make_server()
    body = b""
    headers = _signed_headers("POST", "/release_memory", body)
    headers[header] = invalid_value

    with TestClient(server.app) as client:
        response = client.post("/release_memory", content=body, headers=headers)

    assert response.status_code == 401
    methods.release.assert_not_called()


@pytest.mark.parametrize("timestamp_delta", [-301, 301])
def test_runtime_control_rejects_timestamps_outside_window(timestamp_delta):
    server, methods = _make_server()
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
    methods.release.assert_not_called()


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
    server, methods = _make_server()
    body = b""
    headers = _signed_headers("POST", "/release_memory", body)

    with TestClient(server.app) as client:
        first_response = client.post("/release_memory", content=body, headers=headers)
        resume_response = _post(client, "/resume_memory")
        replay_response = client.post("/release_memory", content=body, headers=headers)

    assert resume_response.status_code == 200
    methods.resume.assert_called_once_with(None)
    assert first_response.status_code == 200
    assert replay_response.status_code == 401
    methods.release.assert_called_once_with(None)


def test_runtime_control_rejects_nonce_reuse_for_changed_request():
    server, methods = _make_server()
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
    methods.release.assert_called_once_with(None)
    methods.resume.assert_not_called()


def test_runtime_control_replay_cache_fails_closed_at_capacity():
    server, methods = _make_server(replay_cache_capacity=1)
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
    methods.resume.assert_not_called()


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


def test_signed_standby_routes() -> None:
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
    from tensorrt_llm.executor.base_worker import BaseWorker
    from tensorrt_llm.executor.rpc import RPCTimeout
    from tensorrt_llm.executor.standby import StandbyInstance

    server, _ = _make_server(standby=True)
    queue = ExecutorRequestQueue(SimpleNamespace(rank=0), 4, False, 0)
    queue.standby = StandbyInstance(queue, "active")
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker.engine = SimpleNamespace(executor_request_queue=queue, wait_standby_drain=MagicMock())

    def sleep(tags: list[str]) -> None:
        queue.begin_sleep_transition(tags)
        queue.complete_sleep_transition()

    def wake(tags: list[str]) -> None:
        queue.begin_wakeup_transition(tags)
        queue.complete_wakeup_transition()

    worker.sleep = sleep
    worker.wakeup = wake
    rpc = MagicMock(
        side_effect=lambda method, args, kwargs=None: [
            worker.standby_control(*args, **(kwargs or {}))
        ]
    )
    llm = server.generator
    assert isinstance(llm, LLM)
    llm._collective_rpc = rpc

    with TestClient(server.app) as client:
        path = "/standby/status"
        assert client.get(path).status_code == 401
        status = client.get(path, headers=_signed_headers("GET", path, b""))
        assert status.status_code == 200
        assert status.json()["schema_version"] == 1
        assert 0 < rpc.call_args.kwargs["kwargs"]["deadline"] - time.monotonic() <= 60
        assert llm._standby_control("status", {})["schema_version"] == 1
        identity = {
            "expected_instance_id": status.json()["instance_id"],
            "group_revision": 1,
            "operation_id": "switch",
        }
        cmd = {**identity, "command_id": "bind"}
        path = "/standby/bind"
        body = json.dumps(cmd).encode()
        for headers in (
            _signed_headers("POST", "/standby/{action}", body),
            _signed_headers("POST", "/standby/drain", body),
            _signed_headers("POST", path, body + b" "),
            _signed_headers("POST", path, body, key="wrong"),
        ):
            assert client.post(path, content=body, headers=headers).status_code == 401
        assert _post(client, path, cmd).json()["bound"]
        rpc.assert_called_with("standby_control", args=("bind", cmd), kwargs={"deadline": ANY})
        assert _post(client, "/standby/admission_outcome", cmd).status_code == 404
        conflict = _post(client, "/standby/drain", {**identity, "command_id": "bind"})
        assert conflict.status_code == 409
        assert conflict.json()["error"]["message"] == "Command ID has already been used."
        assert (
            _post(client, "/standby/drain", {**identity, "command_id": "drain"}).json()["phase"]
            == "DRAINED"
        )
        assert _post(client, "/standby/cancel_drain", {**identity, "command_id": "cancel"}).json()[
            "admission_open"
        ]
        assert (
            _post(client, "/standby/drain", {**identity, "command_id": "drain-again"}).json()[
                "phase"
            ]
            == "DRAINED"
        )
        sleep_body = {**identity, "command_id": "sleep", "tags": ["model"], "timeout_seconds": 2}
        worker.sleep = MagicMock(side_effect=RuntimeError("allocation still in use"))
        failed = _post(client, "/standby/sleep", {**sleep_body, "command_id": "busy"})
        assert failed.status_code == 500
        assert failed.json()["phase"] == "DRAINED"
        assert failed.json()["error"]["message"] == "allocation still in use"
        worker.sleep = sleep
        assert _post(client, "/standby/sleep", sleep_body).json()["parked_tags"] == ["model"]
        rpc.assert_called_with(
            "standby_control", args=("sleep", sleep_body), kwargs={"deadline": ANY}
        )
        assert not _post(client, "/standby/wake", {**identity, "command_id": "wake"}).json()[
            "admission_open"
        ]
        assert _post(client, "/standby/activate", {**identity, "command_id": "activate"}).json()[
            "admission_open"
        ]
        assert (
            _post(client, "/standby/finish", {**identity, "command_id": "finish"}).status_code
            == 200
        )

        worker.engine.execution_error = RuntimeError(
            "Failed to open /private/backup or tcp://internal:9000"
        )
        status = client.get(
            "/standby/status", headers=_signed_headers("GET", "/standby/status", b"")
        )
        assert status.status_code == 200
        assert "/private/backup" in status.json()["last_error"]

        queue.standby = None
        assert (
            client.get(
                "/standby/status", headers=_signed_headers("GET", "/standby/status", b"")
            ).status_code
            == 404
        )

        rpc.side_effect = RPCTimeout("No reply from worker")
        assert (
            client.get(
                "/standby/status", headers=_signed_headers("GET", "/standby/status", b"")
            ).status_code
            == 504
        )


@pytest.mark.parametrize("action", ["sleep", "wake"])
def test_signed_memory_command_deadline_and_retry(action: str) -> None:
    import time

    from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
    from tensorrt_llm.executor import standby as control
    from tensorrt_llm.executor.base_worker import BaseWorker

    timeout = 90.0
    server, _ = _make_server(standby=True)
    llm = server.generator
    assert isinstance(llm, LLM)
    llm._encode_only = False
    llm._disaggregated_params = None
    queue = ExecutorRequestQueue(SimpleNamespace(rank=0), 4, False, 0)
    owner = queue.standby = control.StandbyInstance(queue, "active")
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker.engine = SimpleNamespace(executor_request_queue=queue, wait_standby_drain=MagicMock())
    identity = {
        "expected_instance_id": owner.instance_id,
        "group_revision": 1,
        "operation_id": "switch",
    }
    payload = {**identity, "command_id": action, "timeout_seconds": timeout, "tags": ["model"]}
    owner.execute(worker, "bind", {**identity, "command_id": "bind"})
    owner.execute(worker, "drain", {**identity, "command_id": "drain"})
    observed = []
    publish = MagicMock()

    def sleep(tags: list[str]) -> None:
        queue.begin_sleep_transition(tags)
        queue.complete_sleep_transition()

    def wake(tags: list[str]) -> None:
        queue.begin_wakeup_transition(tags)
        publish()
        queue.complete_wakeup_transition()

    worker.sleep = sleep
    worker.wakeup = wake
    if action == "wake":
        owner.execute(worker, "sleep", {**identity, "command_id": "park", "tags": ["model"]})

    def rpc(method: str, args: tuple, kwargs: dict | None, *_options: object) -> list[dict]:
        assert method == "standby_control"
        return [worker.standby_control(*args, **(kwargs or {}))]

    llm._executor = SimpleNamespace(collective_rpc=rpc, shutdown=MagicMock())
    collective_rpc = llm._collective_rpc = MagicMock(wraps=llm._collective_rpc)
    original = getattr(worker, "sleep" if action == "sleep" else "wakeup")

    def memory_command(tags: list[str]) -> None:
        received = control.STANDBY_COMMAND_RECEIVED_AT.get()
        assert received is not None
        observed.append((received, time.monotonic(), owner.thread.deadline))
        original(tags)

    setattr(worker, "sleep" if action == "sleep" else "wakeup", memory_command)
    with TestClient(server.app) as client:
        stale = _post(client, f"/standby/{action}", {**payload, "expected_instance_id": "stale"})
        assert stale.status_code == 409
        collective_rpc.reset_mock()
        response = _post(client, f"/standby/{action}", payload)
        collective_rpc.assert_called_once_with(
            "standby_control", args=(action, payload), kwargs={"deadline": ANY}
        )
        assert response.status_code == 200
        assert response.json()["phase"] == ("PARKED" if action == "sleep" else "RUNTIME_READY")
        received, entered, deadline = observed[0]
        assert deadline == received + timeout and entered < deadline
        assert publish.call_count == (action == "wake")
        assert _post(client, f"/standby/{action}", payload).json() == response.json()
        assert len(observed) == 1
        assert not llm._standby_control("status", {})["admission_open"]
