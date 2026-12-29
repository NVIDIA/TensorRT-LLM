# Copyright (c) 2026, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import asyncio
import json
from collections.abc import AsyncGenerator
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import aiohttp
import pytest
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.datastructures import Headers
from starlette.types import Message

from tensorrt_llm.llmapi.disagg_utils import ServerRole, extract_disagg_cfg
from tensorrt_llm.serve import openai_disagg_server
from tensorrt_llm.serve._base import app_builder
from tensorrt_llm.serve.api.anthropic import adapter as anthropic_adapter
from tensorrt_llm.serve.api.anthropic.protocol import AnthropicMessagesRequest
from tensorrt_llm.serve.openai_disagg_server import OpenAIDisaggServer
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    ConversationParams,
    DisaggregatedParams,
    ResponsesRequest,
)

pytestmark = pytest.mark.cpu_only


def _raw_request(headers: dict[str, str]):
    return SimpleNamespace(headers=Headers(headers=headers))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config_kwargs", "expected_timeout"),
    [({}, 10), ({"server_keep_alive_timeout": 3600}, 3600)],
)
async def test_server_keep_alive_timeout_is_passed_to_uvicorn(
    monkeypatch, config_kwargs, expected_timeout
):
    config = extract_disagg_cfg(
        context_servers={"num_instances": 0},
        generation_servers={"num_instances": 0},
        **config_kwargs,
    )
    server = object.__new__(OpenAIDisaggServer)
    server._config = config
    server._coordinator = None
    server.app = object()

    uvicorn_config = object()
    config_factory = Mock(return_value=uvicorn_config)
    uvicorn_server = SimpleNamespace(serve=AsyncMock(), started=True)
    server_factory = Mock(return_value=uvicorn_server)
    monkeypatch.setattr(app_builder.uvicorn, "Config", config_factory)
    monkeypatch.setattr(app_builder, "create_uvicorn_server", server_factory)

    await server(host="localhost", port=8000)

    assert config_factory.call_args.kwargs["timeout_keep_alive"] == expected_timeout
    server_factory.assert_called_once_with(uvicorn_config)
    uvicorn_server.serve.assert_awaited_once_with(sockets=None)


@pytest.mark.asyncio
async def test_single_process_server_fails_seat_waiters_when_shutdown_begins(tmp_path, monkeypatch):
    """Graceful shutdown waits for parked selects; they must fail at once, as in a fleet."""
    import asyncio

    from test_common.serve.app_factory import DisaggConfig, isolated_serve_env

    with isolated_serve_env(tmp_path) as env:
        server = env.build_disagg_server(DisaggConfig())
        fail = AsyncMock()
        monkeypatch.setattr(server._coordinator, "fail_seat_waiters", fail)
        uvicorn_server = SimpleNamespace(should_exit=False)

        async def serve(sockets=None):
            await asyncio.sleep(0.3)
            assert fail.await_count == 0
            uvicorn_server.should_exit = True  # what SIGINT / SIGTERM do
            # uvicorn now drains the requests in flight, parked selects included.
            for _ in range(100):
                if fail.await_count:
                    break
                await asyncio.sleep(0.02)

        uvicorn_server.serve = serve
        monkeypatch.setattr(app_builder.uvicorn, "Config", Mock())
        monkeypatch.setattr(app_builder, "create_uvicorn_server", Mock(return_value=uvicorn_server))
        await asyncio.wait_for(server(host="127.0.0.1", port=0), timeout=10)
        fail.assert_awaited_once()


@pytest.mark.asyncio
async def test_fleet_worker_whose_startup_fails_raises(tmp_path, monkeypatch):
    """A fleet worker raises when its startup fails, so its launcher sees the failure."""
    from test_common.serve.app_factory import DisaggConfig, isolated_serve_env

    with isolated_serve_env(tmp_path) as env:
        server = env.build_disagg_server(DisaggConfig(fleet=True))
        # As when the coordinator refuses the fleet's internal_request_auth_key.
        refused = AsyncMock(side_effect=RuntimeError("refused"))
        monkeypatch.setattr(server._service, "setup", refused)
        with pytest.raises(RuntimeError, match="fleet worker failed to start"):
            await asyncio.wait_for(server(host="127.0.0.1", port=0), timeout=10)
        refused.assert_awaited_once()


@pytest.mark.asyncio
async def test_http_cluster_storage_request_is_proxied_to_coordinator(tmp_path, monkeypatch):
    from test_common.serve.app_factory import DisaggConfig, isolated_serve_env

    payload = b'{"key":"worker","value":"ready"}'

    async def receive():
        return {"type": "http.request", "body": payload, "more_body": False}

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/set",
            "query_string": b"source=worker",
            # Request.url is built from the Host header, which here makes its path /select.
            "headers": [
                (b"content-type", b"application/json"),
                (b"host", b"localhost/select?"),
            ],
        },
        receive,
    )
    with isolated_serve_env(tmp_path) as env:
        server = env.build_disagg_server(DisaggConfig(fleet=True, http_cluster_storage=True))
        relay = AsyncMock(return_value=(b'{"result":true}', 200, "application/json"))
        monkeypatch.setattr(server._coordinator, "proxy_cluster_storage_request", relay)

        response = await server._proxy_cluster_storage_request(request)

        relay.assert_awaited_once_with(
            "POST", "/set", [("source", "worker")], payload, "application/json"
        )
        assert response.status_code == 200
        assert response.body == b'{"result":true}'
        assert response.headers.get("x-trtllm-public-cluster-storage") == "1"

        # A body larger than any record is refused, and reading stops past the limit.
        chunk = b"v" * 65536
        chunks = [chunk] * (server._disagg_cluster_storage.max_request_bytes() // len(chunk) + 2)

        async def receive_large():
            body = chunks.pop()
            return {"type": "http.request", "body": body, "more_body": bool(chunks)}

        large_request = Request(
            {"type": "http", "method": "POST", "path": "/set", "query_string": b"", "headers": []},
            receive_large,
        )

        response = await server._proxy_cluster_storage_request(large_request)

        assert response.status_code == 413
        relay.assert_awaited_once()
        assert chunks

        # The coordinator refusing the fleet's own signature is no answer to the
        # worker's key: the worker gets a server error and keeps retrying.
        relay.return_value = (b"", 401, "application/msgpack")
        request = Request(
            {"type": "http", "method": "GET", "path": "/get", "query_string": b"", "headers": []},
            receive,
        )
        response = await server._proxy_cluster_storage_request(request)
        assert response.status_code == 502

        # A 422 from the coordinator (malformed/schema-invalid JSON) is relayed intact.
        relay.return_value = (b'{"result":false}', 422, "application/json")
        bad_request = Request(
            {"type": "http", "method": "POST", "path": "/set", "query_string": b"", "headers": []},
            receive,
        )
        response = await server._proxy_cluster_storage_request(bad_request)
        assert response.status_code == 422
        assert response.headers.get("x-trtllm-public-cluster-storage") == "1"


@pytest.mark.asyncio
async def test_fleet_public_cluster_info_hides_topology_only_with_auth_key(tmp_path):
    """Fleet public /cluster_info drops topology fields only when auth key is set."""
    from test_common.serve.app_factory import DisaggConfig, isolated_serve_env

    full_info = {
        "is_ready": True,
        "server_lists": {"context": ["127.0.0.1:8001"], "generation": ["127.0.0.1:8002"]},
    }
    with isolated_serve_env(tmp_path) as env:
        server = env.build_disagg_server(DisaggConfig(fleet=True))
        server._coordinator.is_ready = AsyncMock(return_value=True)
        server._coordinator.cluster_info = AsyncMock(
            return_value={**full_info, "local_generation_owner_pid": 123}
        )

        # Unauthenticated fleet keeps existing full response.
        server._config.internal_request_auth_key = None
        unauth_resp = await server.cluster_info()
        assert json.loads(unauth_resp.body) == full_info

        # Authenticated fleet returns readiness only.
        server._config.internal_request_auth_key = "secret"
        auth_resp = await server.cluster_info()
        assert json.loads(auth_resp.body) == {"is_ready": True}


@pytest.mark.parametrize("bounded_replay", [False, True])
def test_create_client_does_not_register_with_server_metrics_collector(bounded_replay):
    server = OpenAIDisaggServer.__new__(OpenAIDisaggServer)
    server._coordinator = SimpleNamespace(get_disagg_request_id=AsyncMock(return_value=1))
    server._req_timeout_secs = 30
    server._collect_perf_metrics = True
    server._config = SimpleNamespace(
        internal_request_auth_key="key",
        bounded_replay_on_generation=bounded_replay,
        ctx_frontend_affinity=None,
    )
    server._perf_metrics_collector = SimpleNamespace()

    with patch("tensorrt_llm.serve.openai_disagg_server.OpenAIHttpClient") as mock_client:
        client = server._create_client(SimpleNamespace(), ServerRole.GENERATION, max_retries=2)

    assert client is mock_client.return_value
    mock_client.assert_called_once()
    assert mock_client.call_args.kwargs["bounded_replay_on_generation"] is bounded_replay


def test_extract_conversation_id_from_headers():
    cases = [
        ({"X-Session-ID": "session-id"}, "session-id"),
        ({"X-Correlation-ID": "correlation-id"}, "correlation-id"),
        ({"x-session-affinity": "session-affinity"}, "session-affinity"),
        ({"x-multi-turn-session-id": "multi-turn-session-id"}, "multi-turn-session-id"),
        (
            {
                "X-Correlation-ID": "correlation-id",
                "X-Session-ID": "session-id",
                "x-session-affinity": "session-affinity",
                "x-multi-turn-session-id": "multi-turn-session-id",
            },
            "session-id",
        ),
        (
            {
                "x-session-affinity": "session-affinity",
                "x-multi-turn-session-id": "multi-turn-session-id",
            },
            "session-affinity",
        ),
        (
            {
                "X-Session-ID": "",
                "X-Correlation-ID": "correlation-id",
            },
            "correlation-id",
        ),
    ]

    for headers, expected_conversation_id in cases:
        request = CompletionRequest(model="test-model", prompt="hello")

        OpenAIDisaggServer._extract_conversation_id(request, _raw_request(headers))

        assert request.disaggregated_params is None
        assert request.conversation_params.conversation_id == expected_conversation_id


def test_extract_conversation_id_ignores_empty_headers():
    request = CompletionRequest(model="test-model", prompt="hello")

    OpenAIDisaggServer._extract_conversation_id(
        request,
        _raw_request(
            {
                "X-Session-ID": "",
                "X-Correlation-ID": " ",
                "x-session-affinity": "",
                "x-multi-turn-session-id": " ",
            }
        ),
    )

    assert request.disaggregated_params is None
    assert request.conversation_params is None


def test_extract_conversation_id_preserves_body_conversation_params():
    request = CompletionRequest(
        model="test-model",
        prompt="hello",
        conversation_params=ConversationParams(conversation_id="body-id"),
        disaggregated_params=DisaggregatedParams(request_type="context_only"),
    )

    OpenAIDisaggServer._extract_conversation_id(
        request,
        _raw_request({"X-Session-ID": "header-id"}),
    )

    assert request.conversation_params.conversation_id == "body-id"


def test_extract_conversation_id_populates_conversation_params_with_existing_disaggregated_params():
    request = CompletionRequest(
        model="test-model",
        prompt="hello",
        disaggregated_params=DisaggregatedParams(request_type="context_only"),
    )

    OpenAIDisaggServer._extract_conversation_id(
        request,
        _raw_request({"x-multi-turn-session-id": "multi-turn-session-id"}),
    )

    assert request.conversation_params.conversation_id == "multi-turn-session-id"


# --- sub-agent conversation affinity (routing key, conversation_id NOT rewritten) ---

_PARENT_HEADER = "X-Dynamo-Parent-Session-ID"


def _routing_id(request):
    from tensorrt_llm.serve.conversation_id import get_request_routing_id

    return get_request_routing_id(request)


def _affinity_id(request):
    from tensorrt_llm.serve.conversation_id import get_request_subagent_affinity_id

    return get_request_subagent_affinity_id(request)


def test_subagent_affinity_sets_routing_key_without_rewriting_conversation_id():
    # A sub-agent request keeps its OWN conversation_id (linear history for the
    # worker's per-conversation KV bookkeeping); only the server-private routing
    # key is set to the parent, so the ConversationRouter co-locates it.
    request = CompletionRequest(
        model="test-model",
        prompt="hello",
        conversation_params=ConversationParams(conversation_id="own-id"),
    )
    OpenAIDisaggServer._extract_conversation_id(
        request,
        _raw_request({_PARENT_HEADER: "parent-id"}),
        _PARENT_HEADER,
    )
    assert request.conversation_params.conversation_id == "own-id"  # NOT rewritten
    assert _affinity_id(request) == "parent-id"
    assert _routing_id(request) == "parent-id"  # routes to the parent's instance


def test_subagent_affinity_main_agent_has_no_routing_key():
    # A main-agent request lacks the parent header -> no affinity; routes by its
    # own id.
    request = CompletionRequest(model="test-model", prompt="hello")
    OpenAIDisaggServer._extract_conversation_id(
        request,
        _raw_request({"X-Session-ID": "own-id"}),
        _PARENT_HEADER,
    )
    assert request.conversation_params.conversation_id == "own-id"
    assert _affinity_id(request) is None
    assert _routing_id(request) == "own-id"


def test_subagent_affinity_feature_off_ignores_parent_header():
    # No configured header name -> the parent header is inert.
    request = CompletionRequest(
        model="test-model",
        prompt="hello",
        conversation_params=ConversationParams(conversation_id="own-id"),
    )
    OpenAIDisaggServer._extract_conversation_id(
        request, _raw_request({_PARENT_HEADER: "parent-id"}), None
    )
    assert request.conversation_params.conversation_id == "own-id"
    assert _affinity_id(request) is None


def test_subagent_affinity_parent_only_synthesizes_own_id():
    # No body id and no session header: synthesize a distinct own id so the
    # worker's bookkeeping / gen fleet see a distinct linear session, while the
    # routing key still pins to the parent.
    request = CompletionRequest(model="test-model", prompt="hello")
    OpenAIDisaggServer._extract_conversation_id(
        request, _raw_request({_PARENT_HEADER: "parent-id"}), _PARENT_HEADER
    )
    assert request.conversation_params.conversation_id.startswith("subagent:")
    assert _affinity_id(request) == "parent-id"
    assert _routing_id(request) == "parent-id"


@pytest.mark.parametrize("header", [None, _PARENT_HEADER])
def test_subagent_affinity_clears_client_supplied_routing_key(header):
    # subagent_affinity_id is server-private: a client cannot enable affinity by
    # putting it in the request body. With the feature OFF (header=None) it ends
    # up None; with a configured header but no parent header present it is also
    # cleared (only the trusted parent header re-sets it).
    request = CompletionRequest(
        model="test-model",
        prompt="hello",
        conversation_params=ConversationParams(
            conversation_id="own-id", subagent_affinity_id="attacker-id"
        ),
    )
    OpenAIDisaggServer._extract_conversation_id(
        request, _raw_request({"X-Session-ID": "own-id"}), header
    )
    assert request.conversation_params.conversation_id == "own-id"
    assert _affinity_id(request) is None


def test_disagg_config_allows_request_chat_template_opt_in():
    config = extract_disagg_cfg(
        context_servers={"num_instances": 0},
        generation_servers={"num_instances": 0},
        allow_request_chat_template=True,
    )

    assert config.allow_request_chat_template is True


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_disagg_config_rejects_non_bool_request_chat_template_opt_in(value):
    with pytest.raises(ValueError, match="allow_request_chat_template must be a boolean"):
        extract_disagg_cfg(
            context_servers={"num_instances": 0},
            generation_servers={"num_instances": 0},
            allow_request_chat_template=value,
        )


@pytest.fixture
def streaming_server(tmp_path):
    from test_common.serve.app_factory import DisaggConfig, isolated_serve_env

    with isolated_serve_env(tmp_path) as env:
        server = env.build_disagg_server(DisaggConfig())
        server._perf_metrics_collector = MagicMock()
        server._allow_request_chat_template = False
        server._collect_perf_metrics = False
        server._config = SimpleNamespace(conversation_affinity_header_for_subagents=None)
        yield server


def _streaming_raw_request(disconnected: asyncio.Event | None = None) -> Request:
    async def receive() -> Message:
        if disconnected is None:
            await asyncio.Future()
        else:
            await disconnected.wait()
        return {"type": "http.disconnect"}

    request = Request({"type": "http", "headers": []}, receive=receive)
    # FastAPI reads the body before the endpoint runs; receive() is left for disconnects.
    request._body = b"{}"
    request.state.server_arrival_time = 0.0
    return request


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_task", [False, True])
async def test_first_chunk_wait_cancels_and_closes_upstream(cancel_task: bool) -> None:
    """A disconnect raises `_ClientDisconnected`; a cancelled handler stays cancelled."""
    started = asyncio.Event()
    closed = asyncio.Event()
    disconnected = asyncio.Event()
    listener_closed = asyncio.Event()

    async def receive() -> Message:
        try:
            await disconnected.wait()
            return {"type": "http.disconnect"}
        finally:
            listener_closed.set()

    async def generation_stream() -> AsyncGenerator[bytes, None]:
        try:
            started.set()
            await asyncio.Future()
            yield b"unreachable"
        finally:
            closed.set()

    request = Request({"type": "http", "headers": []}, receive=receive)
    task = asyncio.create_task(OpenAIDisaggServer._start_stream(generation_stream(), request))
    await asyncio.wait_for(started.wait(), timeout=1)
    if cancel_task:
        task.cancel()
        expected_error = asyncio.CancelledError
    else:
        disconnected.set()
        expected_error = openai_disagg_server._ClientDisconnected
    with pytest.raises(expected_error):
        await asyncio.wait_for(task, timeout=1)
    assert closed.is_set()
    assert listener_closed.is_set()


@pytest.mark.asyncio
async def test_client_disconnect_before_first_chunk_ends_request_quietly(streaming_server):
    """An early disconnect returns a plain response instead of raising into the ASGI server."""
    started = asyncio.Event()
    closed = asyncio.Event()
    disconnected = asyncio.Event()

    async def generation_stream():
        try:
            started.set()
            await asyncio.Future()
            yield b"unreachable"
        finally:
            closed.set()

    async def entry_point(request, hooks):
        return generation_stream()

    metrics = streaming_server._perf_metrics_collector
    wrapper = streaming_server._wrap_entry_point(entry_point, CompletionRequest)
    task = asyncio.create_task(
        wrapper(_stream_request("completion"), _streaming_raw_request(disconnected))
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    disconnected.set()
    response = await asyncio.wait_for(task, timeout=1)

    assert not isinstance(response, StreamingResponse)
    assert response.status_code == 499
    assert closed.is_set()
    metrics.total_responses.inc.assert_not_called()
    metrics.internal_errors.inc.assert_not_called()
    metrics.http_exceptions.inc.assert_not_called()


@pytest.mark.asyncio
async def test_first_chunk_wait_releases_receive_listener_before_streaming() -> None:
    listener_started = asyncio.Event()
    listener_closed = asyncio.Event()
    upstream_closed = asyncio.Event()

    async def receive() -> Message:
        try:
            listener_started.set()
            await asyncio.Future()
            return {"type": "http.disconnect"}
        finally:
            listener_closed.set()

    async def generation_stream() -> AsyncGenerator[bytes, None]:
        try:
            await listener_started.wait()
            yield b"data: first\n\n"
        finally:
            upstream_closed.set()

    request = Request({"type": "http", "headers": []}, receive=receive)
    stream = await asyncio.wait_for(
        OpenAIDisaggServer._start_stream(generation_stream(), request), timeout=1
    )
    assert listener_closed.is_set()
    assert not upstream_closed.is_set()
    assert await stream.__anext__() == b"data: first\n\n"
    await stream.aclose()
    assert upstream_closed.is_set()


def _stream_request(kind):
    if kind == "completion":
        return CompletionRequest(model="test-model", prompt="hello", stream=True)
    if kind == "responses":
        return ResponsesRequest.model_validate({"model": "m", "input": "hi", "stream": True})
    assert kind == "chat"
    return ChatCompletionRequest(
        model="test-model", messages=[{"role": "user", "content": "hello"}], stream=True
    )


async def _failing_generation_stream():
    raise aiohttp.ClientPayloadError("Response payload is not completed")
    yield b"unreachable"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["completion", "chat"])
async def test_stream_failing_before_first_chunk_returns_http_error(kind, streaming_server):
    """A generation server that fails its KV transfer yields no chunk; answer 500, not a cut 200."""

    async def entry_point(request, hooks):
        return _failing_generation_stream()

    request = _stream_request(kind)
    wrapper = streaming_server._wrap_entry_point(entry_point, type(request))

    with pytest.raises(HTTPException) as exc_info:
        await wrapper(request, _streaming_raw_request())

    assert exc_info.value.status_code == 500
    assert "Response payload is not completed" in exc_info.value.detail


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks", [[b"data: 1\n\n", b"data: 2\n\n", b"data: [DONE]\n\n"], []])
async def test_stream_forwards_every_chunk(chunks, streaming_server):
    closed = []

    async def generation_stream():
        try:
            for chunk in chunks:
                yield chunk
        finally:
            closed.append(True)

    async def entry_point(request, hooks):
        return generation_stream()

    wrapper = streaming_server._wrap_entry_point(entry_point, CompletionRequest)
    request = CompletionRequest(model="test-model", prompt="hello", stream=True)

    response = await wrapper(request, _streaming_raw_request())

    assert isinstance(response, StreamingResponse)
    assert [chunk async for chunk in response.body_iterator] == chunks
    assert closed == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["completion", "chat"])
async def test_stream_closed_before_iteration_closes_upstream(kind, streaming_server):
    """A client that leaves before the body is sent still releases the upstream stream."""
    closed = []

    async def generation_stream():
        try:
            yield b"data: 1\n\n"
            yield b"data: 2\n\n"
        finally:
            closed.append(True)

    async def entry_point(request, hooks):
        return generation_stream()

    request = _stream_request(kind)
    wrapper = streaming_server._wrap_entry_point(entry_point, type(request))

    response = await wrapper(request, _streaming_raw_request())
    assert isinstance(response, StreamingResponse)
    body = response.body_iterator
    assert isinstance(body, AsyncGenerator)
    await body.aclose()

    assert closed == [True]


@pytest.mark.asyncio
async def test_stream_error_after_first_chunk_propagates(streaming_server):
    closed = []

    async def generation_stream():
        try:
            yield b"data: 1\n\n"
            raise RuntimeError("mid-stream")
        finally:
            closed.append(True)

    async def entry_point(request, hooks):
        return generation_stream()

    wrapper = streaming_server._wrap_entry_point(entry_point, CompletionRequest)

    response = await wrapper(_stream_request("completion"), _streaming_raw_request())

    assert isinstance(response, StreamingResponse)
    received = []
    with pytest.raises(RuntimeError, match="mid-stream"):
        async for chunk in response.body_iterator:
            received.append(chunk)
    assert received == [b"data: 1\n\n"]
    assert closed == [True]


@pytest.mark.asyncio
async def test_stream_upstream_error_status_keeps_worker_status(streaming_server):
    async def rejected_stream():
        raise aiohttp.ClientResponseError(
            MagicMock(),
            (),
            status=400,
            message='Bad Request: {"error": {"message": "prompt too long"}}',
        )
        yield b"unreachable"

    async def entry_point(request, hooks):
        return rejected_stream()

    wrapper = streaming_server._wrap_entry_point(entry_point, CompletionRequest)

    with pytest.raises(HTTPException) as exc_info:
        await wrapper(_stream_request("completion"), _streaming_raw_request())

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "prompt too long"


@pytest.mark.asyncio
async def test_responses_stream_failing_before_first_frame_ends_with_error_event(streaming_server):
    """A Responses relay keeps its 200 and ends with an `error` event."""

    async def failing_relay():
        raise RuntimeError("no generation worker")
        yield b"unreachable"

    streaming_server._service = SimpleNamespace(
        openai_responses=AsyncMock(return_value=failing_relay())
    )
    request = ResponsesRequest.model_validate({"model": "m", "input": "hi", "stream": True})

    response = await streaming_server.openai_responses(request, _streaming_raw_request())

    assert isinstance(response, StreamingResponse)
    frames = []
    with pytest.raises(RuntimeError, match="no generation worker"):
        async for frame in response.body_iterator:
            frames.append(frame)
    assert len(frames) == 2
    decoded = [frame if isinstance(frame, str) else bytes(frame).decode() for frame in frames]
    assert decoded[0].startswith("event: error")
    assert decoded[1].startswith("event: response.failed")
    assert [json.loads(text.split("data: ", 1)[1])["sequence_number"] for text in decoded] == [
        0,
        1,
    ]


@pytest.mark.asyncio
async def test_fast_responses_disconnect_during_headers_closes_upstream(streaming_server):
    """A client disconnecting during header send closes a fast relayed Responses stream."""
    from starlette.requests import ClientDisconnect

    closed = []

    async def primed_generation_stream():
        try:
            yield None
            yield b"event: response.created\ndata: {}\n\n"
        finally:
            closed.append(True)

    upstream = primed_generation_stream()
    await upstream.__anext__()

    streaming_server._service = SimpleNamespace(openai_responses=AsyncMock(return_value=upstream))
    request = ResponsesRequest.model_validate({"model": "m", "input": "hi", "stream": True})

    response = await streaming_server.openai_responses(request, _streaming_raw_request())
    assert isinstance(response, StreamingResponse)

    async def send(message):
        assert message["type"] == "http.response.start"
        raise OSError("client disconnected")

    async def receive():
        return {"type": "http.disconnect"}

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}}
    with pytest.raises(ClientDisconnect):
        await response(scope, receive, send)

    assert closed == [True]


@pytest.mark.asyncio
async def test_cancelled_responses_wait_closes_completed_pipeline_stream(streaming_server):
    """Cancelling openai_responses after pipeline resolves closes the returned upstream stream."""
    closed = []

    async def primed_generation_stream():
        try:
            yield None
            yield b"event: response.created\ndata: {}\n\n"
        finally:
            closed.append(True)

    upstream = primed_generation_stream()
    await upstream.__anext__()

    handler_task = None

    async def fast_pipeline(request, hooks):
        handler_task.cancel()
        return upstream

    streaming_server._service = SimpleNamespace(openai_responses=fast_pipeline)
    request = ResponsesRequest.model_validate({"model": "m", "input": "hi", "stream": True})

    handler_task = asyncio.create_task(
        streaming_server.openai_responses(request, _streaming_raw_request())
    )
    with pytest.raises(asyncio.CancelledError):
        await handler_task

    assert closed == [True]


@pytest.mark.asyncio
async def test_failed_stream_is_not_counted_as_response(streaming_server):
    async def ok_stream():
        yield b"data: 1\n\n"

    streams = iter([_failing_generation_stream(), ok_stream()])

    async def entry_point(request, hooks):
        return next(streams)

    server = streaming_server
    metrics = server._perf_metrics_collector
    wrapper = server._wrap_entry_point(entry_point, CompletionRequest)

    with pytest.raises(HTTPException):
        await wrapper(_stream_request("completion"), _streaming_raw_request())

    metrics.total_responses.inc.assert_not_called()
    metrics.internal_errors.inc.assert_called_once_with()

    response = await wrapper(_stream_request("completion"), _streaming_raw_request())

    assert [chunk async for chunk in response.body_iterator] == [b"data: 1\n\n"]
    metrics.total_responses.inc.assert_called_once_with()


def _anthropic_stream_request():
    return AnthropicMessagesRequest.model_validate(
        {
            "model": "test-model",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        }
    )


@pytest.mark.asyncio
async def test_anthropic_stream_failing_before_first_chunk_ends_with_error_event(
    streaming_server,
):
    """/v1/messages keeps its 200 and ends a stream that fails before its first chunk with an error."""
    server = streaming_server
    server._service = SimpleNamespace(
        openai_chat_completion=AsyncMock(return_value=_failing_generation_stream())
    )

    response = await server.anthropic_messages(
        _anthropic_stream_request(), _streaming_raw_request()
    )

    assert isinstance(response, StreamingResponse)
    frames = [frame async for frame in response.body_iterator]
    assert isinstance(frames[-1], str)
    assert frames[-1].startswith("event: error")
    assert json.loads(frames[-1].split("data: ", 1)[1])["error"]["type"] == "api_error"


@pytest.mark.asyncio
async def test_anthropic_stream_pings_while_the_first_chunk_is_pending(
    monkeypatch, streaming_server
):
    """/v1/messages does not wait for the first chunk, so pings keep a slow stream alive."""
    monkeypatch.setattr(anthropic_adapter, "STREAM_PING_INTERVAL_S", 0.01)
    release = asyncio.Event()

    async def slow_generation_stream():
        await release.wait()
        raise aiohttp.ClientPayloadError("Response payload is not completed")
        yield b"unreachable"

    server = streaming_server
    server._service = SimpleNamespace(
        openai_chat_completion=AsyncMock(return_value=slow_generation_stream())
    )

    response = await asyncio.wait_for(
        server.anthropic_messages(_anthropic_stream_request(), _streaming_raw_request()),
        timeout=10,
    )
    body = response.body_iterator
    first = await asyncio.wait_for(body.__anext__(), timeout=10)
    release.set()
    rest = [frame async for frame in body]

    assert first.startswith("event: ping")
    assert rest[-1].startswith("event: error")


def _json_raw_request(body: dict) -> Request:
    """A raw request whose body is ``body`` as JSON."""
    payload = json.dumps(body).encode()

    async def receive() -> Message:
        return {"type": "http.request", "body": payload, "more_body": False}

    request = Request({"type": "http", "method": "POST", "headers": []}, receive=receive)
    request.state.server_arrival_time = 0.0
    return request


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["user", "tool"])
async def test_chat_prompt_embeds_part_is_refused(
    streaming_server: OpenAIDisaggServer, role: str
) -> None:
    """No disaggregated worker serves chat prompt_embeds parts, so the proxy refuses them.

    A tool message with tool_call_id validates its content lazily, so only the
    raw body shows its part.
    """
    part = {"type": "prompt_embeds", "prompt_embeds": {"data": "AAAA"}}
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    messages = [{"role": "user", "content": [part]}]
    if role == "tool":
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": [part]},
        ]
    body = {"model": "m", "messages": messages}
    entry_point = AsyncMock()
    wrapper = streaming_server._wrap_entry_point(entry_point, ChatCompletionRequest)

    with pytest.raises(HTTPException) as exc_info:
        await wrapper(ChatCompletionRequest.model_validate(body), _json_raw_request(body))

    assert exc_info.value.status_code == 400
    assert "prompt_embeds" in exc_info.value.detail
    entry_point.assert_not_awaited()
