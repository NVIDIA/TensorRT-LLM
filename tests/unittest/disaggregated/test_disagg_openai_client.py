# Copyright (c) 2025-2026, NVIDIA CORPORATION.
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
import contextlib
import errno
import json
import socket
import struct
import zlib
from contextlib import aclosing
from io import BytesIO
from typing import Any, NamedTuple, Optional
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import aiohttp
import msgspec
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from tensorrt_llm._utils import AdjustedSteadyClock
from tensorrt_llm.disaggregated_params import DisaggScheduleStyle
from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.serve.conversation_id import SUBAGENT_AFFINITY_HEADER
from tensorrt_llm.serve.disagg_auth import (
    INTERNAL_DISAGG_AUTH_HEADER,
    SUBAGENT_AFFINITY_AUTH_HEADER,
    validate_internal_disagg_request,
    validate_subagent_affinity,
)
from tensorrt_llm.serve.middleware.arrival_time import ServerArrivalTimeMiddleware
from tensorrt_llm.serve.middleware.perf_metrics import PerfMetricsMiddleware
from tensorrt_llm.serve.openai_client import OpenAIHttpClient, _encode_request_body
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    CompletionRequest,
    CompletionResponse,
    CompletionResponseChoice,
    ConversationParams,
    DisaggregatedParams,
    ResponsesRequest,
    UsageInfo,
)
from tensorrt_llm.serve.perf_metrics import (
    _PERF_METRICS_HEADER_BUDGET_BYTES,
    CLOCK_SYNC_HEADER,
    CTX_CHUNK_METRICS_HEADER,
    RETURN_METRICS_HEADER,
    SERVER_TIMING_HEADER,
    SSE_METRICS_EVENT,
    START_END_TIME_HEADER,
    STEP_METRICS_HEADER,
    adjusted_clock_from_headers,
)
from tensorrt_llm.serve.responses_utils import ResponseHooks
from tensorrt_llm.serve.router import (
    CoordinatorDelegatingRouter,
    KvCacheAwareRouter,
    LoadBalancingRouter,
    Router,
)
from tensorrt_llm.serve.seat_pool import ORDER_SHORTEST_PREVIOUS_TURN, SeatPool

pytestmark = pytest.mark.cpu_only


def _reset_prometheus_registry():
    from prometheus_client.registry import REGISTRY

    REGISTRY._names_to_collectors = {}
    REGISTRY._collector_to_names = {}


def test_adjusted_steady_clock_uses_reference_domain():
    source = Mock(return_value=10.0)
    clock = AdjustedSteadyClock(2.0, time_source=source)

    assert clock.now() == 12.0
    assert clock.to_reference_time(20.0) == 22.0

    clock.set_reference_offset(-3.0)
    assert clock.now() == 7.0


@pytest.mark.asyncio
async def test_worker_clock_calibration_uses_global_clock():
    from tensorrt_llm.serve.openai_server import OpenAIServer

    server = object.__new__(OpenAIServer)
    global_clock = Mock(side_effect=[10.0, 10.2])
    delay = AsyncMock()
    with (
        patch(
            "tensorrt_llm.serve.openai_server.get_global_steady_clock_now_in_seconds",
            global_clock,
        ),
        patch("tensorrt_llm.serve.openai_server.asyncio.sleep", delay),
    ):
        response = await server.get_steady_clock_offset()

    assert json.loads(response.body) == {
        "receive_ts": 10.0,
        "transmit_ts": 10.2,
    }
    assert global_clock.call_count == 2
    delay.assert_awaited_once_with(0.2)


_RESPONSES_DELTA = b"event: response.output_text.delta\ndata: {}\n\n"


def _responses_event(kind: str, status: Optional[str] = None) -> bytes:
    """A Responses terminal event; its payload carries the response status, `kind` unless given."""
    status = kind if status is None else status
    return (
        f'event: response.{kind}\ndata: {{"type": "response.{kind}", "response": {{"status": "{status}"}}}}\n\n'
    ).encode()


class _SeatClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _pool_with_a_turn_in_flight(router) -> SeatPool:
    """Previous turns of 10 s (conversation a) and 5 s (b), then a 2 s turn of a whose finish the router reports."""
    clock = _SeatClock()
    pool = SeatPool(1, max_wait_s=600.0, clock=clock, order=ORDER_SHORTEST_PREVIOUS_TURN)
    for rid, conversation, seconds in ((1, "a", 10.0), (2, "b", 5.0), (3, "a", 2.0)):
        pool.add(rid, None, None, None, conversation_id=conversation)
        pool.record_grant(pool.pick(["s"])[0])
        clock.now += seconds
        if rid != 3:
            pool.record_finish(rid, success=True)
    router.sizes_turns = True
    router.finish_request.side_effect = (
        lambda request, session, success, turn_completed=None: pool.record_finish(
            3, success, turn_completed
        )
    )
    return pool


def _next_grant(pool: SeatPool) -> str:
    """The conversation the next seat goes to, between a new turn of a and one of b."""
    pool.add(4, None, None, None, conversation_id="a")
    pool.add(5, None, None, None, conversation_id="b")
    return {4: "a", 5: "b"}[pool.pick(["s"])[0].rid]


class _StatusStandIn:
    """Stands in for a reply model; the client reads only a Responses status.

    It replaces ResponsesResponse and RelayedChatCompletionResponse.
    """

    def __init__(self, **fields):
        self.status = fields.get("status")


class _FinishCase(NamedTuple):
    """One cell of the finish matrix: a response format, its outcome and how the consumer reads it.

    `success` is the finish flag every router gets: the stream ended, a whole [DONE] passed, or the JSON reply
    was read. `turn_completed` is what a router that sizes turns also gets: whether a Responses turn
    completed, or False for a turn with an in-band error. None leaves sizing to `success`.
    """

    fmt: str
    outcome: str
    read: str
    chunks: tuple
    success: bool
    turn_completed: Optional[bool]

    @property
    def id(self) -> str:
        return f"{self.fmt}-{self.outcome}-{self.read}"


_CHAT_DELTA = b'data: {"choices": [{"delta": {"content": "x"}}]}\n\n'
_DONE = b"data: [DONE]\n\n"
_CHAT_ERROR = b'data: {"error": {"message": "worker failed", "type": "server_error"}}\n\n'


def _chat_end(reason: str) -> bytes:
    return f'data: {{"choices": [{{"finish_reason": "{reason}"}}]}}\n\n'.encode() + _DONE


def _split_in_marker(end: bytes) -> int:
    """An offset inside the terminal marker ([DONE], or the Responses event name) of `end`."""
    return (end.rfind(b"[DONE]") if b"[DONE]" in end else end.index(b"response.")) + 3


def _finish_cases() -> list:
    """The expected finish of every response format, outcome and way of reading it."""
    cases = []
    responses_ends = {
        kind: _responses_event(kind) for kind in ("completed", "incomplete", "failed")
    }
    # A worker wraps a cancelled response in response.completed.
    responses_ends["cancelled"] = _responses_event("completed", "cancelled")
    sse_ends = {
        "chat_sse": {"completed": _chat_end("stop"), "incomplete": _chat_end("length")},
        "completions_sse": {"completed": _chat_end("stop"), "incomplete": _chat_end("length")},
        "responses_sse": responses_ends,
    }
    for fmt, ends in sse_ends.items():
        responses = fmt == "responses_sse"
        delta = _RESPONSES_DELTA if responses else _CHAT_DELTA
        for outcome, end in ends.items():
            turn_completed = outcome in ("completed", "incomplete") if responses else None
            for read in ("close_at_end", "read_to_eof", "split"):
                split = _split_in_marker(end)
                chunks = (delta, end) if read != "split" else (delta, end[:split], end[split:])
                # A Responses stream has no [DONE]: closed at its terminal event, it did not end.
                success = read == "read_to_eof" or not responses
                cases.append(_FinishCase(fmt, outcome, read, chunks, success, turn_completed))
        failed_turn = False if responses else None
        cases.append(_FinishCase(fmt, "error", "read_to_eof", (delta,), False, failed_turn))
        cases.append(_FinishCase(fmt, "disconnect", "close_at_end", (delta,), False, failed_turn))
        if not responses:
            # [DONE] and the start of the frame after it arrive in one read; the consumer closes there.
            more = (delta, _chat_end("stop") + b"event: ")
            cases.append(_FinishCase(fmt, "completed", "close_after_more", more, True, None))
            # A worker that fails mid-stream sends an error event, then [DONE] twice. Closed one byte past the
            # first [DONE], the stream still succeeded.
            in_band = (delta, _CHAT_ERROR, _DONE)
            cases.append(
                _FinishCase(
                    fmt, "in_band_error", "close_at_end", (*in_band, _DONE[:1]), True, False
                )
            )
            cases.append(
                _FinishCase(fmt, "in_band_error", "read_to_eof", (*in_band, _DONE), True, False)
            )
    cases.append(_FinishCase("chat_json", "completed", "json", (), True, None))
    cases.append(_FinishCase("chat_json", "error", "json", (), False, None))
    for outcome in ("completed", "incomplete", "failed", "cancelled", "error"):
        cases.append(
            _FinishCase(
                "responses_json",
                outcome,
                "json",
                (),
                outcome != "error",
                outcome in ("completed", "incomplete"),
            )
        )
    return cases


_FINISH_CASES = _finish_cases()


@pytest.fixture
def mock_router():
    """Create a mock router."""
    router = AsyncMock(spec=Router)
    router.servers = ["localhost:8000", "localhost:8001"]
    router.get_next_server = AsyncMock(return_value=("localhost:8000", None))
    router.finish_request = AsyncMock()
    return router


@pytest.fixture
def mock_session():
    """Create a mock aiohttp session."""
    return AsyncMock(spec=aiohttp.ClientSession)


@pytest.fixture
def openai_client(mock_router, mock_session):
    """Create an OpenAIHttpClient instance."""
    # uninitialize the prometheus metrics collector or it will raise a duplicate metric error
    _reset_prometheus_registry()
    return OpenAIHttpClient(
        router=mock_router,
        role=ServerRole.CONTEXT,
        timeout_secs=180,
        max_retries=2,
        retry_interval_sec=1,
        session=mock_session,
    )


@pytest.fixture
def completion_request():
    """Create a sample non-streaming CompletionRequest."""
    return CompletionRequest(
        model="test-model",
        prompt="Hello, world!",
        stream=False,
        disaggregated_params=DisaggregatedParams(
            request_type="generation_only", first_gen_tokens=[123], ctx_request_id=123
        ),
    )


@pytest.fixture
def streaming_completion_request():
    """Create a sample streaming CompletionRequest."""
    return CompletionRequest(
        model="test-model",
        prompt="Hello, world!",
        stream=True,
        disaggregated_params=DisaggregatedParams(
            request_type="generation_only", first_gen_tokens=[456], ctx_request_id=456
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("process_offset", [0.0, 1000.0])
async def test_perf_metrics_middleware_reports_effective_frontend_clock(process_offset):
    """Each frontend shard reports timestamps in its effective metrics clock."""
    sent = []

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    async def send(message):
        sent.append(message)

    clock = AdjustedSteadyClock(process_offset, time_source=Mock(side_effect=[10.0, 10.25]))
    middleware = ServerArrivalTimeMiddleware(
        PerfMetricsMiddleware(
            app,
            expose_headers=True,
            adjusted_clock=clock,
        ),
        adjusted_clock=clock,
    )
    scope = {
        "type": "http",
        "headers": [(RETURN_METRICS_HEADER.lower().encode(), b"1")],
    }
    await middleware(scope, AsyncMock(), send)

    response_headers = dict(sent[0]["headers"])
    assert response_headers[CLOCK_SYNC_HEADER.encode()].decode() == (
        f"receive;ts={10.0 + process_offset:.9f}, transmit;ts={10.25 + process_offset:.9f}"
    )


@pytest.mark.parametrize(
    "header",
    [
        {},
        {CLOCK_SYNC_HEADER: "receive;ts=invalid, transmit;ts=1"},
        {CLOCK_SYNC_HEADER: "receive;ts=1"},
        {CLOCK_SYNC_HEADER: "receive;ts=nan, transmit;ts=1"},
    ],
)
def test_invalid_clock_sync_header_is_ignored(header):
    clock = adjusted_clock_from_headers(header, 1.0, 2.0)
    assert clock.to_reference_time(1.0) == 1.0


class TestOpenAIHttpClient:
    """Test OpenAIHttpClient main functionality."""

    def dummy_response(self):
        return CompletionResponse(
            id="test-123",
            object="text_completion",
            created=1234567890,
            model="test-model",
            usage=UsageInfo(prompt_tokens=10, completion_tokens=10),
            choices=[CompletionResponseChoice(index=0, text="Hello!")],
        )

    def test_initialization(self, mock_router, mock_session):
        """Test client initialization."""
        client = OpenAIHttpClient(
            router=mock_router,
            role=ServerRole.GENERATION,
            timeout_secs=300,
            max_retries=5,
            session=mock_session,
        )
        assert client._router == mock_router
        assert client._role == ServerRole.GENERATION
        assert client._session == mock_session
        assert client._max_retries == 5

    @pytest.mark.asyncio
    @pytest.mark.parametrize("clock_delta", [0.0, 1000.0])
    async def test_request_metrics_normalize_frontend_clock_domain(
        self,
        clock_delta,
        openai_client,
        completion_request,
        mock_session,
    ):
        """Metrics from synchronized and unsynchronized shards share one clock."""
        openai_client._request_perf_metrics = True
        response = self.dummy_response()
        http_response = AsyncMock()
        http_response.status = 200
        http_response.headers = {
            "Content-Type": "application/json",
            CLOCK_SYNC_HEADER: (
                f"receive;ts={100.05 + clock_delta:.9f}, transmit;ts={100.35 + clock_delta:.9f}"
            ),
            START_END_TIME_HEADER: (
                f"server-start;ts={100.1 + clock_delta:.9f}, "
                f"server-end;ts={100.3 + clock_delta:.9f}"
            ),
            SERVER_TIMING_HEADER: (
                "server_queue;dur=10.0, server_ttft;dur=50.0, server_e2e;dur=200.0"
            ),
        }
        http_response.json = AsyncMock(return_value=response.model_dump())
        http_response.__aenter__ = AsyncMock(return_value=http_response)
        http_response.__aexit__ = AsyncMock()
        mock_session.post.return_value = http_response
        hooks = MagicMock(spec=ResponseHooks)

        with patch(
            "tensorrt_llm.serve.openai_client.get_steady_clock_now_in_seconds",
            side_effect=[100.0, 100.4, 100.5],
        ):
            await openai_client.send_request(completion_request, hooks=hooks)

        _, role, record = hooks.on_perf_metrics.call_args.args
        timing = record["phases"]["ctx"]["timing_metrics"]
        assert role == "ctx"
        assert timing["arrival_time"] == pytest.approx(100.1)
        assert timing["first_scheduled_time"] == pytest.approx(100.11)
        assert timing["first_token_time"] == pytest.approx(100.15)
        assert timing["last_token_time"] == pytest.approx(100.3)

    @pytest.mark.asyncio
    async def test_request_metrics_malformed_clock_sync_warns_once(
        self,
        openai_client,
        completion_request,
        mock_session,
    ):
        """OpenAIHttpClient parses X-TRTLLM-Clock-Sync once per response."""
        from tensorrt_llm.serve.perf_metrics import logger as pm_logger

        openai_client._request_perf_metrics = True
        response = self.dummy_response()
        http_response = AsyncMock()
        http_response.status = 200
        http_response.headers = {
            "Content-Type": "application/json",
            CLOCK_SYNC_HEADER: "malformed",
            START_END_TIME_HEADER: "server-start;ts=100.1, server-end;ts=100.3",
            SERVER_TIMING_HEADER: (
                "server_queue;dur=10.0, server_ttft;dur=50.0, server_e2e;dur=200.0"
            ),
        }
        http_response.json = AsyncMock(return_value=response.model_dump())
        http_response.__aenter__ = AsyncMock(return_value=http_response)
        http_response.__aexit__ = AsyncMock()
        mock_session.post.return_value = http_response
        hooks = MagicMock(spec=ResponseHooks)

        with (
            patch(
                "tensorrt_llm.serve.openai_client.get_steady_clock_now_in_seconds",
                side_effect=[100.0, 100.4, 100.5],
            ),
            patch.object(pm_logger, "warning") as mock_warn,
        ):
            await openai_client.send_request(completion_request, hooks=hooks)

        assert mock_warn.call_count == 1
        hooks.on_perf_metrics.assert_called_once()

    @pytest.mark.asyncio
    async def test_streaming_metrics_normalize_frontend_clock_domain(
        self,
        openai_client,
        streaming_completion_request,
        mock_session,
    ):
        openai_client._request_perf_metrics = True
        clock_delta = 1000.0
        http_response = AsyncMock()
        http_response.status = 200
        http_response.headers = {
            "Content-Type": "text/event-stream",
            CLOCK_SYNC_HEADER: (
                f"receive;ts={100.05 + clock_delta:.9f}, transmit;ts={100.35 + clock_delta:.9f}"
            ),
        }
        metrics_headers = {
            START_END_TIME_HEADER: (
                f"server-start;ts={100.1 + clock_delta:.9f}, "
                f"server-end;ts={100.3 + clock_delta:.9f}"
            ),
            SERVER_TIMING_HEADER: (
                "server_queue;dur=10.0, server_ttft;dur=50.0, server_e2e;dur=200.0"
            ),
        }
        metrics_event = (
            f"event: {SSE_METRICS_EVENT}\ndata: {json.dumps(metrics_headers)}\n\n"
        ).encode()

        async def mock_iter_any():
            yield b'data: "Hello"\n\ndata: [DONE]\n\n'
            yield metrics_event

        http_response.content = AsyncMock()
        http_response.content.iter_any = mock_iter_any
        http_response.__aenter__ = AsyncMock(return_value=http_response)
        http_response.__aexit__ = AsyncMock()
        mock_session.post.return_value = http_response
        hooks = MagicMock(spec=ResponseHooks)

        with patch(
            "tensorrt_llm.serve.openai_client.get_steady_clock_now_in_seconds",
            side_effect=[100.0, 100.4, 100.45, 100.5, 100.6],
        ):
            generator = await openai_client.send_request(streaming_completion_request, hooks=hooks)
            chunks = [chunk async for chunk in generator]

        assert b"".join(chunks) == b'data: "Hello"\n\ndata: [DONE]\n\n'
        _, role, record = hooks.on_perf_metrics.call_args.args
        timing = record["phases"]["ctx"]["timing_metrics"]
        assert role == "ctx"
        assert timing["arrival_time"] == pytest.approx(100.1)
        assert timing["first_token_time"] == pytest.approx(100.15)
        assert timing["last_token_time"] == pytest.approx(100.3)

    @pytest.mark.asyncio
    async def test_internal_client_accepts_perf_metrics_header_size(self, mock_router):
        with (
            patch("tensorrt_llm.serve.openai_client.ClientMetricsCollector"),
            patch("tensorrt_llm.serve.openai_client.aiohttp.ClientSession") as session,
        ):
            OpenAIHttpClient(router=mock_router, role=ServerRole.GENERATION)

        assert session.call_args.kwargs["max_field_size"] == _PERF_METRICS_HEADER_BUDGET_BYTES

    @pytest.mark.asyncio
    async def test_generation_request_with_opaque_state_is_signed(self, mock_router, mock_session):
        """Opaque state forwarded to generation workers gets internal auth."""
        _reset_prometheus_registry()
        client = OpenAIHttpClient(
            router=mock_router,
            role=ServerRole.GENERATION,
            timeout_secs=300,
            max_retries=0,
            session=mock_session,
            internal_disagg_auth_key="secret",
        )
        mock_response = self.dummy_response()
        mock_http_response = AsyncMock()
        mock_http_response.status = 200
        mock_http_response.headers = {"Content-Type": "application/json"}
        mock_http_response.json = AsyncMock(return_value=mock_response.model_dump())
        mock_http_response.__aenter__ = AsyncMock(return_value=mock_http_response)
        mock_http_response.__aexit__ = AsyncMock()
        mock_session.post.return_value = mock_http_response

        request = CompletionRequest(
            model="test-model",
            prompt="Hello, world!",
            stream=False,
            disaggregated_params=DisaggregatedParams(
                request_type="generation_only",
                encoded_opaque_state="b3BhcXVl",
            ),
        )

        await client.send_request(request)

        headers = mock_session.post.call_args.kwargs["headers"]
        assert headers[INTERNAL_DISAGG_AUTH_HEADER].startswith("sha256=")

    @pytest.mark.asyncio
    async def test_generation_request_with_opaque_state_without_key_warns(
        self, mock_router, mock_session
    ):
        """Opaque state without auth key emits a transitional warning."""
        _reset_prometheus_registry()
        client = OpenAIHttpClient(
            router=mock_router,
            role=ServerRole.GENERATION,
            timeout_secs=300,
            max_retries=0,
            session=mock_session,
        )
        mock_response = self.dummy_response()
        mock_http_response = AsyncMock()
        mock_http_response.status = 200
        mock_http_response.headers = {"Content-Type": "application/json"}
        mock_http_response.json = AsyncMock(return_value=mock_response.model_dump())
        mock_http_response.__aenter__ = AsyncMock(return_value=mock_http_response)
        mock_http_response.__aexit__ = AsyncMock()
        mock_session.post.return_value = mock_http_response
        request = CompletionRequest(
            model="test-model",
            prompt="Hello, world!",
            stream=False,
            disaggregated_params=DisaggregatedParams(
                request_type="generation_only",
                encoded_opaque_state="b3BhcXVl",
            ),
        )

        warning_message = "In a future release the requirement to use internal_request_auth_key"
        with pytest.warns(FutureWarning, match=warning_message):
            await client.send_request(request)

        headers = mock_session.post.call_args.kwargs["headers"]
        assert INTERNAL_DISAGG_AUTH_HEADER not in headers

    @pytest.mark.asyncio
    async def test_non_streaming_completion_request(
        self, openai_client, completion_request, mock_session, mock_router
    ):
        """Test non-streaming completion request end-to-end."""
        mock_response = self.dummy_response()

        # Mock HTTP response
        mock_http_response = AsyncMock()
        mock_http_response.status = 200
        mock_http_response.headers = {"Content-Type": "application/json"}
        mock_http_response.json = AsyncMock(return_value=mock_response.model_dump())
        mock_http_response.raise_for_status = Mock()
        mock_http_response.__aenter__ = AsyncMock(return_value=mock_http_response)
        mock_http_response.__aexit__ = AsyncMock()

        mock_session.post.return_value = mock_http_response

        # Send request
        response = await openai_client.send_request(completion_request)

        # Assertions
        assert isinstance(response, CompletionResponse)
        assert response.model == "test-model"
        mock_session.post.assert_called_once()
        mock_router.finish_request.assert_called_once_with(
            completion_request, mock_session, success=True
        )

    @pytest.mark.asyncio
    async def test_streaming_completion_request(
        self, openai_client, streaming_completion_request, mock_session, mock_router
    ):
        """Test streaming completion request end-to-end."""
        # Mock HTTP streaming response
        mock_http_response = AsyncMock()
        mock_http_response.status = 200
        mock_http_response.headers = {"Content-Type": "text/event-stream"}

        dummy_data = [
            b'data: "Hello"\n\n',
            b'data: "world"\n\n',
            b'data: "!"\n\n',
        ]

        async def mock_iter_any():
            for data in dummy_data:
                yield data

        mock_http_response.content = AsyncMock()
        mock_http_response.content.iter_any = mock_iter_any
        mock_http_response.__aenter__ = AsyncMock(return_value=mock_http_response)
        mock_http_response.__aexit__ = AsyncMock()

        mock_session.post.return_value = mock_http_response

        # Send streaming request
        response_generator = await openai_client.send_request(streaming_completion_request)

        # Consume the generator
        chunks = []
        async for chunk in response_generator:
            chunks.append(chunk)

        # Assertions
        assert len(chunks) == 3
        for i, chunk in enumerate(chunks):
            assert chunk == dummy_data[i]
        mock_session.post.assert_called_once()
        mock_router.finish_request.assert_called_once_with(
            streaming_completion_request, mock_session, success=True
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("sizes_turns", [True, False], ids=["sizing_router", "other_router"])
    @pytest.mark.parametrize("case", _FINISH_CASES, ids=[case.id for case in _FINISH_CASES])
    async def test_finish_semantics_matrix(
        self, openai_client, mock_session, mock_router, monkeypatch, case, sizes_turns
    ):
        """Each response format, outcome and way of reading the reply gives every router the expected success.

        A router that sizes turns also gets whether the turn completed, and sizes the conversation from it
        (from success when it gets none): earlier turns of 10 s (a) and 5 s (b), then this 2 s turn of a,
        so the next seat goes to a only if this turn sized it. Any other router gets no turn_completed.
        """
        import tensorrt_llm.serve.openai_client as openai_client_mod

        monkeypatch.setattr(openai_client_mod, "ResponsesResponse", _StatusStandIn)
        monkeypatch.setattr(openai_client_mod, "RelayedChatCompletionResponse", _StatusStandIn)
        pool = _pool_with_a_turn_in_flight(mock_router)
        mock_router.sizes_turns = sizes_turns
        openai_client._metrics_collector = MagicMock()
        responses = case.fmt.startswith("responses")
        stream = case.fmt.endswith("sse")
        if responses:
            request = ResponsesRequest(model="test-model", input="hi", stream=stream)
        elif case.fmt.startswith("chat"):
            request = ChatCompletionRequest(
                model="test-model", messages=[{"role": "user", "content": "hi"}], stream=stream
            )
        else:
            request = CompletionRequest(model="test-model", prompt="hi", stream=stream)
        mock_http_response = AsyncMock()
        mock_http_response.status = 200
        if stream:
            mock_http_response.headers = {"Content-Type": "text/event-stream"}

            async def mock_iter_any():
                for data in case.chunks:
                    yield data
                if case.outcome == "error":
                    raise aiohttp.ClientPayloadError("worker went away mid-stream")
                # Never read when the consumer closes at the terminal event.
                yield b": trailer\n\n"

            mock_http_response.content = AsyncMock()
            mock_http_response.content.iter_any = mock_iter_any
        else:
            mock_http_response.headers = {"Content-Type": "application/json"}
            if case.outcome == "error":
                mock_http_response.json = AsyncMock(side_effect=aiohttp.ClientPayloadError("cut"))
            else:
                mock_http_response.json = AsyncMock(return_value={"status": case.outcome})
        mock_http_response.__aenter__ = AsyncMock(return_value=mock_http_response)
        # A real response does not suppress the exception that leaves its context.
        mock_http_response.__aexit__ = AsyncMock(return_value=False)
        mock_session.post.return_value = mock_http_response

        if not stream:
            if case.outcome == "error":
                with pytest.raises(aiohttp.ClientPayloadError):
                    await openai_client.send_request(request)
            else:
                await openai_client.send_request(request)
        else:
            response_generator = await openai_client.send_request(request)
            if case.read == "read_to_eof":
                if case.outcome == "error":
                    with pytest.raises(aiohttp.ClientPayloadError):
                        async for _ in response_generator:
                            pass
                else:
                    async for _ in response_generator:
                        pass
            else:
                for _ in case.chunks:
                    await response_generator.__anext__()
                await response_generator.aclose()

        turn_completed = case.turn_completed if sizes_turns else None
        extra = {} if turn_completed is None else {"turn_completed": turn_completed}
        mock_router.finish_request.assert_called_once_with(
            request, mock_session, success=case.success, **extra
        )
        assert openai_client._metrics_collector.error_requests.inc.called is not case.success
        if sizes_turns:
            sized = case.success if turn_completed is None else turn_completed
            assert _next_grant(pool) == ("a" if sized else "b")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("together", [False, True], ids=["separate", "same-chunk"])
    async def test_responses_first_token_follows_the_opening_events(
        self, openai_client, mock_session, together
    ):
        """The worker sends response.created and response.in_progress before generating."""
        request = ResponsesRequest(model="test-model", input="hi", stream=True)
        opening = b"event: response.created\ndata: {}\n\nevent: response.in_progress\ndata: {}\n\n"
        delta = b"event: response.output_text.delta\ndata: {}\n\n"
        sent = [opening + delta] if together else [opening, delta]

        async def mock_iter_any():
            for data in sent:
                yield data

        mock_http_response = AsyncMock()
        mock_http_response.status = 200
        mock_http_response.headers = {"Content-Type": "text/event-stream"}
        mock_http_response.content = AsyncMock()
        mock_http_response.content.iter_any = mock_iter_any
        mock_http_response.__aenter__ = AsyncMock(return_value=mock_http_response)
        mock_http_response.__aexit__ = AsyncMock()
        mock_session.post.return_value = mock_http_response
        received = []
        hooks = MagicMock(spec=ResponseHooks)
        first_token_after = []
        hooks.on_first_token.side_effect = lambda *args: first_token_after.append(len(received))

        response_generator = await openai_client.send_request(request, hooks=hooks)
        async for chunk in response_generator:
            received.append(chunk)

        assert received == sent
        # Fired on the chunk carrying the first output, not on the opening pair.
        assert first_token_after == [len(sent) - 1]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("single_read", [False, True])
    @pytest.mark.parametrize("close_after_done", [False, True])
    async def test_streaming_perf_metrics_preserve_sse_event_boundaries(
        self,
        openai_client,
        streaming_completion_request,
        mock_session,
        mock_router,
        single_read,
        close_after_done,
    ):
        openai_client._request_perf_metrics = True
        openai_client._metrics_collector = MagicMock()
        mock_http_response = AsyncMock()
        mock_http_response.status = 200
        mock_http_response.headers = {"Content-Type": "text/event-stream"}

        response_data = b'data: {"choices":[{"text":"Hello"}]}\n\n'
        done_data = b"data: [DONE]\n\n"
        metrics_data = (
            f'event: {SSE_METRICS_EVENT}\ndata: {{"Server-Timing":"server_ttft;dur=1.0"}}\n\n'
        ).encode()
        marker_split = len("event: trtllm")

        async def mock_iter_any():
            if single_read:
                # The last token, [DONE] and the trailer can arrive in one read.
                yield response_data + done_data + metrics_data
                return
            yield response_data
            yield done_data + metrics_data[:marker_split]
            yield metrics_data[marker_split:]

        mock_http_response.content = AsyncMock()
        mock_http_response.content.iter_any = mock_iter_any
        mock_http_response.__aenter__ = AsyncMock(return_value=mock_http_response)
        mock_http_response.__aexit__ = AsyncMock()
        mock_session.post.return_value = mock_http_response
        hooks = MagicMock(spec=ResponseHooks)
        events = []
        hooks.on_resp_done.side_effect = lambda *args: events.append("on_resp_done")

        response_generator = await openai_client.send_request(
            streaming_completion_request, hooks=hooks
        )
        if close_after_done:
            events.append(await response_generator.__anext__())
            events.append(await response_generator.__anext__())
            await response_generator.aclose()
        else:
            async for chunk in response_generator:
                events.append(chunk)

        # on_resp_done records the request, so it must run before [DONE] is forwarded.
        assert events == [response_data, "on_resp_done", done_data]
        hooks.on_first_token.assert_called_once_with("localhost:8000", streaming_completion_request)
        hooks.on_perf_metrics.assert_called_once()
        hooks.on_resp_done.assert_called_once_with(
            "localhost:8000", streaming_completion_request, None
        )
        openai_client._metrics_collector.complete_latency_seconds.observe.assert_called_once()
        openai_client._metrics_collector.error_requests.inc.assert_not_called()
        mock_router.finish_request.assert_called_once_with(
            streaming_completion_request, mock_session, success=True
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "payload",
        ["not-json", "[1]"]
        + [
            json.dumps({header: value})
            for header in (
                SERVER_TIMING_HEADER,
                START_END_TIME_HEADER,
                STEP_METRICS_HEADER,
                CTX_CHUNK_METRICS_HEADER,
            )
            for value in (0, False, None, [], {})
        ],
    )
    async def test_malformed_streaming_metrics_do_not_fail_request(
        self, openai_client, streaming_completion_request, mock_session, mock_router, payload
    ):
        openai_client._request_perf_metrics = True
        openai_client._metrics_collector = MagicMock()
        mock_http_response = AsyncMock()
        mock_http_response.status = 200
        mock_http_response.headers = {"Content-Type": "text/event-stream"}

        response_data = b'data: "Hello"\n\ndata: [DONE]\n\n'
        metrics_data = f"event: {SSE_METRICS_EVENT}\ndata: {payload}\n\n".encode()

        async def mock_iter_any():
            yield b""
            yield response_data
            yield metrics_data

        mock_http_response.content = AsyncMock()
        mock_http_response.content.iter_any = mock_iter_any
        mock_http_response.__aenter__ = AsyncMock(return_value=mock_http_response)
        mock_http_response.__aexit__ = AsyncMock()
        mock_session.post.return_value = mock_http_response
        hooks = MagicMock(spec=ResponseHooks)

        response_generator = await openai_client.send_request(
            streaming_completion_request, hooks=hooks
        )
        chunks = [chunk async for chunk in response_generator]

        assert b"".join(chunks) == response_data
        hooks.on_first_token.assert_called_once_with("localhost:8000", streaming_completion_request)
        hooks.on_perf_metrics.assert_not_called()
        hooks.on_resp_done.assert_called_once_with(
            "localhost:8000", streaming_completion_request, None
        )
        mock_router.finish_request.assert_called_once_with(
            streaming_completion_request, mock_session, success=True
        )

    @pytest.mark.asyncio
    async def test_request_with_custom_server(
        self, openai_client, completion_request, mock_session, mock_router
    ):
        """Test sending request to a specific server."""
        custom_server = "localhost:9000"
        mock_response = self.dummy_response()

        mock_http_response = AsyncMock()
        mock_http_response.status = 200
        mock_http_response.headers = {"Content-Type": "application/json"}
        mock_http_response.json = AsyncMock(return_value=mock_response.model_dump())
        mock_http_response.__aenter__ = AsyncMock(return_value=mock_http_response)
        mock_http_response.__aexit__ = AsyncMock()

        mock_session.post.return_value = mock_http_response

        await openai_client.send_request(completion_request, server=custom_server)

        # Verify custom server was used in URL
        call_args = mock_session.post.call_args[0][0]
        assert custom_server in call_args
        # Router should not be called when server is specified
        mock_router.get_next_server.assert_not_called()

    @pytest.mark.asyncio
    async def test_request_error_handling(
        self, openai_client, completion_request, mock_session, mock_router
    ):
        """Test error handling when request fails."""
        mock_session.post.side_effect = aiohttp.ClientError("Connection failed")

        with pytest.raises(aiohttp.ClientError):
            await openai_client.send_request(completion_request)

        # Should finish request on error with success=False so the router
        # doesn't record routed-block cache state for a request that didn't complete.
        mock_router.finish_request.assert_called_once_with(
            completion_request, mock_session, success=False
        )

    @pytest.mark.asyncio
    async def test_request_with_retry(
        self, openai_client, completion_request, mock_session, mock_router
    ):
        """Test retry mechanism on transient failures."""
        mock_response = self.dummy_response()

        mock_http_response = AsyncMock()
        mock_http_response.status = 200
        mock_http_response.headers = {"Content-Type": "application/json"}
        mock_http_response.json = AsyncMock(return_value=mock_response.model_dump())
        mock_http_response.__aenter__ = AsyncMock(return_value=mock_http_response)
        mock_http_response.__aexit__ = AsyncMock()

        # First attempt fails, second succeeds
        mock_session.post.side_effect = [
            aiohttp.ClientError("Temporary failure"),
            mock_http_response,
        ]

        with patch("asyncio.sleep", new_callable=AsyncMock):
            response = await openai_client.send_request(completion_request)

        assert isinstance(response, CompletionResponse)
        assert mock_session.post.call_count == 2  # Initial + 1 retry

    @pytest.mark.asyncio
    async def test_max_retries_exceeded(
        self, openai_client, completion_request, mock_session, mock_router
    ):
        """Test that request fails after max retries."""
        mock_session.post.side_effect = aiohttp.ClientError("Connection failed")

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(aiohttp.ClientError):
                await openai_client.send_request(completion_request)

        # Should try max_retries + 1 times
        assert mock_session.post.call_count == openai_client._max_retries + 1
        mock_router.finish_request.assert_called_once()

    @pytest.mark.asyncio
    async def test_invalid_request_type(self, openai_client):
        """Test handling of invalid request type."""
        with pytest.raises(ValueError, match="Invalid request type"):
            await openai_client.send_request("invalid_request")

    def test_generation_request_with_ctx_info_endpoint_is_signed(self, mock_router, mock_session):
        _reset_prometheus_registry()
        client = OpenAIHttpClient(
            router=mock_router,
            role=ServerRole.GENERATION,
            session=mock_session,
            internal_disagg_auth_key="secret",
        )
        request = CompletionRequest(
            model="test-model",
            prompt="Hello, world!",
            disaggregated_params=DisaggregatedParams(
                request_type="generation_only",
                ctx_request_id=1,
                disagg_request_id=2,
                ctx_info_endpoint="tcp://10.0.0.1:5000",
            ),
        )

        headers = client._get_request_headers(request)

        assert headers is not None
        assert INTERNAL_DISAGG_AUTH_HEADER in headers

    def test_generation_request_with_ctx_info_endpoint_without_key_warns(
        self, mock_router, mock_session
    ):
        _reset_prometheus_registry()
        client = OpenAIHttpClient(
            router=mock_router,
            role=ServerRole.GENERATION,
            session=mock_session,
        )
        request = CompletionRequest(
            model="test-model",
            prompt="Hello, world!",
            disaggregated_params=DisaggregatedParams(
                request_type="generation_only",
                ctx_request_id=1,
                disagg_request_id=2,
                ctx_info_endpoint="tcp://10.0.0.1:5000",
            ),
        )

        warning_message = "In a future release the requirement to use internal_request_auth_key"
        with pytest.warns(FutureWarning, match=warning_message):
            headers = client._get_request_headers(request)

        assert INTERNAL_DISAGG_AUTH_HEADER not in headers


class TestHttpErrorBodyPreservation:
    """Test that HTTP 4xx/5xx errors include the response body (TRTLLM-11123)."""

    def _mock_http_error(self, status, body):
        r = AsyncMock()
        r.status = status
        r.reason = "Bad Request" if status == 400 else "Internal Server Error"
        r.text = AsyncMock(return_value=body)
        r.content.read = AsyncMock(side_effect=BytesIO(body.encode("utf-8")).read)
        r.headers = {"Content-Type": "application/json"}
        r.request_info = MagicMock()
        r.history = ()
        r.__aenter__ = AsyncMock(return_value=r)
        r.__aexit__ = AsyncMock(return_value=False)
        return r

    def _make_client(self, session, max_retries=0, role=ServerRole.CONTEXT, **kwargs):
        from prometheus_client.registry import REGISTRY

        REGISTRY._names_to_collectors = {}
        REGISTRY._collector_to_names = {}

        router = AsyncMock(spec=Router)
        router.servers = ["localhost:8000"]
        router.get_next_server = AsyncMock(return_value=("localhost:8000", None))
        router.finish_request = AsyncMock()
        return OpenAIHttpClient(
            router=router,
            role=role,
            timeout_secs=10,
            max_retries=max_retries,
            retry_interval_sec=0,
            session=session,
            **kwargs,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("role", [ServerRole.CONTEXT, ServerRole.GENERATION])
    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize(
        "status,body",
        [
            (400, '{"error":"missing field X"}'),
            (500, "internal failure detail"),
        ],
    )
    async def test_error_body_in_exception(self, monkeypatch, status, body, stream, role):
        monkeypatch.delenv("TRTLLM_DISAGG_NO_RETRY", raising=False)
        session = AsyncMock(spec=aiohttp.ClientSession)
        http_response = self._mock_http_error(status, body)
        session.post.return_value = http_response
        next_id = AsyncMock(return_value=2)
        client = self._make_client(session, max_retries=1, role=role, disagg_id_generator=next_id)
        req = CompletionRequest(
            model="m",
            prompt="hi",
            stream=stream,
            disaggregated_params=DisaggregatedParams(
                request_type="context_only" if role == ServerRole.CONTEXT else "generation_only",
                disagg_request_id=1,
            ),
        )
        with pytest.raises(aiohttp.ClientResponseError) as exc_info:
            response = await client.send_request(req)
            if stream:
                async with aclosing(response):
                    async for _ in response:
                        pytest.fail("An HTTP rejection must not yield streaming output")
        assert exc_info.value.status == status
        assert exc_info.value.message == f"{http_response.reason}: {body}"
        assert exc_info.value.headers == http_response.headers
        # Streaming rejections and deterministic 4xx rejections never replay.
        # Non-streaming CTX retains its retry budget for server errors, but an
        # accepted GEN leg cannot acquire a new pairing identity.
        retried = not stream and role == ServerRole.CONTEXT and status >= 500
        assert session.post.call_count == (2 if retried else 1)
        assert next_id.await_count == int(retried)
        assert req.disaggregated_params.disagg_request_id == (2 if retried else 1)
        if not retried:
            client._router.renew_request.assert_not_awaited()
        finish_kwargs = {"req_id": 1} if role == ServerRole.CONTEXT else {}
        client._router.finish_request.assert_awaited_once_with(
            req, session, success=False, **finish_kwargs
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("role", [ServerRole.CONTEXT, ServerRole.GENERATION])
    @pytest.mark.parametrize(
        "error",
        [aiohttp.ClientPayloadError("truncated body"), ConnectionResetError("reset while reading")],
    )
    async def test_streaming_rejected_body_failure_is_not_retried(
        self, monkeypatch: pytest.MonkeyPatch, error: Exception, role: ServerRole
    ) -> None:
        """A diagnostic-read failure cannot replay an already rejected stream."""
        monkeypatch.delenv("TRTLLM_DISAGG_NO_RETRY", raising=False)
        session = AsyncMock(spec=aiohttp.ClientSession)
        http_response = self._mock_http_error(500, "unavailable")
        http_response.content.read.side_effect = error
        session.post.return_value = http_response
        next_id = AsyncMock(return_value=2)
        client = self._make_client(session, max_retries=1, role=role, disagg_id_generator=next_id)
        req = CompletionRequest(
            model="m",
            prompt="hi",
            stream=True,
            disaggregated_params=DisaggregatedParams(
                request_type="context_only" if role == ServerRole.CONTEXT else "generation_only",
                disagg_request_id=1,
            ),
        )

        with pytest.raises(type(error)) as exc_info:
            response = await client.send_request(req)
            async with aclosing(response):
                async for _ in response:
                    pytest.fail("A rejected stream must not yield output")

        assert exc_info.value is error
        session.post.assert_called_once()
        next_id.assert_not_awaited()
        assert req.disaggregated_params.disagg_request_id == 1
        client._router.renew_request.assert_not_awaited()
        http_response.__aexit__.assert_awaited_once()
        finish_kwargs = {"req_id": 1} if role == ServerRole.CONTEXT else {}
        client._router.finish_request.assert_awaited_once_with(
            req, session, success=False, **finish_kwargs
        )

    @pytest.mark.asyncio
    async def test_streaming_error_body_read_is_bounded(self) -> None:
        """Read only a byte prefix, even when it splits a UTF-8 character."""
        session = AsyncMock(spec=aiohttp.ClientSession)
        body = "x" * 2047 + "\u20ac" + "y" * 8192
        http_response = self._mock_http_error(500, body)
        session.post.return_value = http_response
        client = self._make_client(session)
        req = CompletionRequest(model="m", prompt="hi", stream=True)

        with pytest.raises(aiohttp.ClientResponseError) as exc_info:
            response = await client.send_request(req)
            async with aclosing(response):
                async for _ in response:
                    pytest.fail("An HTTP rejection must not yield streaming output")

        http_response.content.read.assert_awaited_once_with(2048)
        http_response.text.assert_not_awaited()
        assert exc_info.value.status == 500
        assert exc_info.value.message == f"{http_response.reason}: {'x' * 2047}\ufffd"
        http_response.__aexit__.assert_awaited_once()
        client._router.finish_request.assert_awaited_once_with(req, session, success=False)

    @pytest.mark.asyncio
    async def test_streaming_error_body_preserves_fragmented_diagnostic(self) -> None:
        """A short network read must not truncate the worker's error classification."""
        session = AsyncMock(spec=aiohttp.ClientSession)
        body = '{"error":"input too long","code":"context_length_exceeded"}'
        http_response = self._mock_http_error(400, body)
        body_stream = BytesIO(body.encode("utf-8"))
        http_response.content.read.side_effect = lambda size: body_stream.read(min(size, 9))
        session.post.return_value = http_response
        client = self._make_client(session)
        req = CompletionRequest(model="m", prompt="hi", stream=True)

        with pytest.raises(aiohttp.ClientResponseError) as exc_info:
            response = await client.send_request(req)
            async with aclosing(response):
                async for _ in response:
                    pytest.fail("An HTTP rejection must not yield streaming output")

        assert exc_info.value.status == 400
        assert exc_info.value.message == f"{http_response.reason}: {body}"
        assert http_response.content.read.await_count > 1
        assert body_stream.tell() == len(body.encode("utf-8"))
        http_response.text.assert_not_awaited()
        session.post.assert_called_once()
        http_response.__aexit__.assert_awaited_once()
        client._router.finish_request.assert_awaited_once_with(req, session, success=False)


class TestDisaggIdRegenOnRetry:
    """Test that disagg_request_id is regenerated on retry (TRTLLM-11123)."""

    def _ok_response(self):
        return CompletionResponse(
            model="m",
            usage=UsageInfo(prompt_tokens=1, completion_tokens=1),
            choices=[CompletionResponseChoice(index=0, text="ok")],
        ).model_dump()

    def _mock_http_ok(self, json_val):
        r = AsyncMock()
        r.status = 200
        r.headers = {"Content-Type": "application/json"}
        r.json = AsyncMock(return_value=json_val)
        r.__aenter__ = AsyncMock(return_value=r)
        r.__aexit__ = AsyncMock()
        return r

    def _make_client(self, session, role=ServerRole.CONTEXT, **kwargs):
        from prometheus_client.registry import REGISTRY

        REGISTRY._names_to_collectors = {}
        REGISTRY._collector_to_names = {}

        router = AsyncMock(spec=Router)
        router.servers = ["localhost:8000"]
        router.get_next_server = AsyncMock(return_value=("localhost:8000", None))
        router.finish_request = AsyncMock()
        return OpenAIHttpClient(
            router=router,
            role=role,
            timeout_secs=10,
            max_retries=2,
            retry_interval_sec=0,
            session=session,
            **kwargs,
        )

    @pytest.mark.asyncio
    async def test_retry_regenerates_disagg_id(self):
        session = AsyncMock(spec=aiohttp.ClientSession)
        ids = iter(range(1000, 2000))

        async def next_id():
            return next(ids)

        client = self._make_client(session, disagg_id_generator=next_id)

        session.post.side_effect = [
            aiohttp.ClientError("transient"),
            self._mock_http_ok(self._ok_response()),
        ]
        req = CompletionRequest(
            model="m",
            prompt="hi",
            stream=False,
            disaggregated_params=DisaggregatedParams(
                request_type="context_only", disagg_request_id=42
            ),
        )

        with patch("asyncio.sleep", new_callable=AsyncMock):
            resp = await client.send_request(req)

        assert req.disaggregated_params.disagg_request_id != 42
        assert isinstance(resp, CompletionResponse)

    @pytest.mark.asyncio
    async def test_no_generator_keeps_original_id(self):
        session = AsyncMock(spec=aiohttp.ClientSession)
        client = self._make_client(session)  # no disagg_id_generator

        session.post.side_effect = [
            aiohttp.ClientError("transient"),
            self._mock_http_ok(self._ok_response()),
        ]
        req = CompletionRequest(
            model="m",
            prompt="hi",
            stream=False,
            disaggregated_params=DisaggregatedParams(
                request_type="context_only", disagg_request_id=42
            ),
        )

        with patch("asyncio.sleep", new_callable=AsyncMock):
            await client.send_request(req)

        assert req.disaggregated_params.disagg_request_id == 42

    @pytest.mark.asyncio
    @pytest.mark.parametrize("role", [ServerRole.CONTEXT, ServerRole.GENERATION])
    @pytest.mark.parametrize("regenerate_id", [False, True])
    async def test_retry_affinity_signature_matches_wire_request(
        self, role: ServerRole, regenerate_id: bool
    ) -> None:
        session = AsyncMock(spec=aiohttp.ClientSession)
        client = self._make_client(
            session,
            role=role,
            internal_disagg_auth_key="secret",
            disagg_id_generator=AsyncMock(return_value=1000) if regenerate_id else None,
        )
        # A failure that leaves the request undelivered, so both roles retry.
        session.post.side_effect = [
            ConnectionResetError(),
            self._mock_http_ok(self._ok_response()),
        ]
        request = CompletionRequest(
            model="m",
            prompt="hi",
            stream=False,
            conversation_params=ConversationParams(
                conversation_id="child", subagent_affinity_id="parent"
            ),
            disaggregated_params=DisaggregatedParams(
                request_type="context_only" if role == ServerRole.CONTEXT else "generation_only",
                disagg_request_id=42,
                encoded_opaque_state="b3BhcXVl" if role == ServerRole.GENERATION else None,
            ),
        )

        await client.send_request(request)
        # Only a context retry regenerates the request ID; a generation leg keeps
        # the ID that names its context KV cache.
        regenerated = regenerate_id and role == ServerRole.CONTEXT
        expected_ids = [42, 1000 if regenerated else 42]

        # Serialized attempts retain their own IDs when a context retry
        # regenerates the request ID.
        assert session.post.call_count == len(expected_ids)
        bodies = [
            msgspec.msgpack.decode(call.kwargs["data"]) for call in session.post.call_args_list
        ]
        headers = [dict(call.kwargs["headers"]) for call in session.post.call_args_list]
        assert [
            body["disaggregated_params"]["disagg_request_id"] for body in bodies
        ] == expected_ids
        wire_requests = [CompletionRequest.model_validate(body) for body in bodies]
        for body, wire_request, attempt_headers in zip(bodies, wire_requests, headers):
            assert "subagent_affinity_id" not in body["conversation_params"]
            assert attempt_headers[SUBAGENT_AFFINITY_HEADER] == "parent"
            assert (
                validate_subagent_affinity("secret", wire_request, role, attempt_headers)
                == "parent"
            )
            if role == ServerRole.GENERATION:
                validate_internal_disagg_request("secret", wire_request, attempt_headers)
        if role == ServerRole.GENERATION:
            assert (
                headers[0][INTERNAL_DISAGG_AUTH_HEADER] == headers[1][INTERNAL_DISAGG_AUTH_HEADER]
            )
        if regenerated:
            assert (
                headers[0][SUBAGENT_AFFINITY_AUTH_HEADER]
                != headers[1][SUBAGENT_AFFINITY_AUTH_HEADER]
            )
            for index in (0, 1):
                with pytest.raises(ValueError, match="Invalid internal subagent"):
                    validate_subagent_affinity(
                        "secret", wire_requests[index], role, headers[1 - index]
                    )
        else:
            assert (
                headers[0][SUBAGENT_AFFINITY_AUTH_HEADER]
                == headers[1][SUBAGENT_AFFINITY_AUTH_HEADER]
            )

    @pytest.mark.asyncio
    async def test_retry_keeps_original_reservation_id_without_explicit_req_id(self):
        """Renew/finish must keep using the id the request was routed with.

        Without an explicit req_id the coordinator router keys a context
        reservation by disagg_request_id, which the retry path re-issues. If the
        client let that leak into renew/finish, the coordinator would look up a
        reservation it never created and the original one would linger until it
        expired.
        """
        session = AsyncMock(spec=aiohttp.ClientSession)
        ids = iter(range(1000, 2000))

        async def next_id():
            return next(ids)

        client = self._make_client(session, disagg_id_generator=next_id)
        session.post.side_effect = [
            aiohttp.ClientError("transient"),
            self._mock_http_ok(self._ok_response()),
        ]
        req = CompletionRequest(
            model="m",
            prompt="hi",
            stream=False,
            disaggregated_params=DisaggregatedParams(
                request_type="context_only", disagg_request_id=42
            ),
        )

        with patch("asyncio.sleep", new_callable=AsyncMock):
            await client.send_request(req)

        assert req.disaggregated_params.disagg_request_id != 42
        assert client._router.renew_request.await_count == 2
        assert all(
            call.kwargs["req_id"] == 42 for call in client._router.renew_request.await_args_list
        )
        assert client._router.finish_request.await_count == 1
        assert client._router.finish_request.await_args.kwargs["req_id"] == 42

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streamed_index", [False, True], ids=["no_index", "streamed_index"])
    async def test_retry_resends_the_tool_calls_of_a_replayed_turn(self, streamed_index):
        # A client sends an earlier assistant turn back with its tool calls; one that rebuilt
        # the turn from a stream keeps the streaming-only `index` on each call.
        call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        replayed = {**call, "index": 0} if streamed_index else dict(call)
        session = AsyncMock(spec=aiohttp.ClientSession)
        client = self._make_client(session)
        ok = ChatCompletionResponse(
            model="m",
            usage=UsageInfo(prompt_tokens=1, completion_tokens=1),
            choices=[
                ChatCompletionResponseChoice(
                    index=0, message=ChatMessage(role="assistant", content="ok")
                )
            ],
        )
        session.post.side_effect = [
            aiohttp.ClientError("transient"),
            self._mock_http_ok(ok.model_dump()),
        ]
        request = ChatCompletionRequest(
            model="m",
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": None, "tool_calls": [replayed]},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            ],
            stream=False,
            disaggregated_params=DisaggregatedParams(
                request_type="context_only", disagg_request_id=42
            ),
        )

        with patch("asyncio.sleep", new_callable=AsyncMock):
            response = await client.send_request(request)

        assert isinstance(response, ChatCompletionResponse)
        bodies = [msgspec.msgpack.decode(c.kwargs["data"]) for c in session.post.call_args_list]
        assert len(bodies) == 2
        for attempt, body in enumerate(bodies):
            assert body["messages"][1]["tool_calls"] == [call], (
                f"attempt {attempt} must forward the replayed tool call, without the "
                "streaming-only index; the first serialization must not use it up"
            )


class TestSelectiveTransientTcpRetry:
    """Selective retry budget for transient TCP race symptoms.

    ServerDisconnectedError and connection resets, including aiohttp's
    ClientOSError wrapper, get an extended budget of up to 5 retries;
    all other client errors keep the original
    max_retries fail-fast behaviour.
    """

    def _ok_response(self):
        return CompletionResponse(
            id="cmpl-1",
            object="text_completion",
            created=0,
            model="m",
            choices=[CompletionResponseChoice(index=0, text="ok", finish_reason="stop")],
            usage=UsageInfo(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )

    def _mock_http_ok(self, body):
        r = AsyncMock()
        r.status = 200
        r.headers = {"Content-Type": "application/json"}
        r.json = AsyncMock(return_value=body.model_dump())
        r.__aenter__ = AsyncMock(return_value=r)
        r.__aexit__ = AsyncMock()
        return r

    def _make_client(self, session, max_retries=1):
        from prometheus_client.registry import REGISTRY

        REGISTRY._names_to_collectors = {}
        REGISTRY._collector_to_names = {}

        router = AsyncMock(spec=Router)
        router.servers = ["localhost:8000"]
        router.get_next_server = AsyncMock(return_value=("localhost:8000", None))
        router.finish_request = AsyncMock()
        return OpenAIHttpClient(
            router=router,
            role=ServerRole.CONTEXT,
            timeout_secs=10,
            max_retries=max_retries,
            retry_interval_sec=0,
            session=session,
        )

    def _make_request(self):
        return CompletionRequest(
            model="m",
            prompt="hi",
            stream=False,
            disaggregated_params=DisaggregatedParams(
                request_type="context_only", disagg_request_id=1
            ),
        )

    @pytest.mark.asyncio
    async def test_retry_renews_coordinator_reservation(self):
        session = AsyncMock(spec=aiohttp.ClientSession)
        client = self._make_client(session)
        session.post.side_effect = [
            aiohttp.ClientError("transient"),
            self._mock_http_ok(self._ok_response()),
        ]
        request = self._make_request()

        with patch("asyncio.sleep", new_callable=AsyncMock):
            await client.send_request(request, req_id=71)

        assert client._router.renew_request.await_count == 2
        assert all(
            call.args == (request,) and call.kwargs == {"req_id": 71}
            for call in client._router.renew_request.await_args_list
        )

    @pytest.mark.asyncio
    async def test_server_disconnected_gets_extra_retries(self):
        """ServerDisconnectedError: even with max_retries=1, retry up to 5."""
        session = AsyncMock(spec=aiohttp.ClientSession)
        client = self._make_client(session, max_retries=1)

        # 4 disconnect failures then success on the 5th attempt
        session.post.side_effect = [
            aiohttp.ServerDisconnectedError(),
            aiohttp.ServerDisconnectedError(),
            aiohttp.ServerDisconnectedError(),
            aiohttp.ServerDisconnectedError(),
            self._mock_http_ok(self._ok_response()),
        ]

        with patch("asyncio.sleep", new_callable=AsyncMock):
            await client.send_request(self._make_request())

        # 1 original + 4 retries = 5 total attempts (extra budget kicked in)
        assert session.post.call_count == 5

    @pytest.mark.asyncio
    @pytest.mark.parametrize("error_type", [ConnectionResetError, aiohttp.ClientOSError])
    async def test_connection_reset_gets_extra_retries(self, error_type):
        """OS connection resets recover after more than the ordinary retry budget."""
        session = AsyncMock(spec=aiohttp.ClientSession)
        client = self._make_client(session, max_retries=1)

        session.post.side_effect = [
            error_type(errno.ECONNRESET, "Connection reset by peer"),
            error_type(errno.ECONNRESET, "Connection reset by peer"),
            self._mock_http_ok(self._ok_response()),
        ]

        with patch("asyncio.sleep", new_callable=AsyncMock):
            response = await client.send_request(self._make_request())

        assert response.choices[0].text == "ok"
        # 1 original + 2 retries = 3 total attempts (within extra budget)
        assert session.post.call_count == 3

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            aiohttp.ClientError("transient non-tcp"),
            aiohttp.ClientOSError(errno.ECONNREFUSED, "Connection refused"),
            aiohttp.ClientOSError(errno.EACCES, "Permission denied"),
        ],
    )
    async def test_other_client_error_keeps_fail_fast(self, error):
        """Errors other than a transient reset respect max_retries (=1)."""
        session = AsyncMock(spec=aiohttp.ClientSession)
        client = self._make_client(session, max_retries=1)

        session.post.side_effect = error

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(aiohttp.ClientError):
                await client.send_request(self._make_request())

        # Original + 1 retry = 2 attempts, NOT promoted to 5
        assert session.post.call_count == 2

    @pytest.mark.asyncio
    async def test_max_retries_zero_still_gets_transient_tcp_budget(self):
        """Even when max_retries=0, transient TCP races still retry up to 5."""
        session = AsyncMock(spec=aiohttp.ClientSession)
        client = self._make_client(session, max_retries=0)

        session.post.side_effect = [
            aiohttp.ServerDisconnectedError(),
            self._mock_http_ok(self._ok_response()),
        ]

        with patch("asyncio.sleep", new_callable=AsyncMock):
            await client.send_request(self._make_request())

        assert session.post.call_count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            aiohttp.ServerDisconnectedError(),
            aiohttp.ClientOSError(errno.ECONNRESET, "Connection reset by peer"),
        ],
    )
    async def test_no_retry_env_disables_all_http_retries(self, monkeypatch, error):
        monkeypatch.setenv("TRTLLM_DISAGG_NO_RETRY", "1")
        session = AsyncMock(spec=aiohttp.ClientSession)
        with patch("tensorrt_llm.serve.openai_client.logger.info") as log_info:
            client = self._make_client(session, max_retries=5)
        assert "TRTLLM_DISAGG_NO_RETRY=1" in log_info.call_args.args[0]
        session.post.side_effect = error
        with pytest.raises(type(error)):
            await client.send_request(self._make_request())
        assert session.post.call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            aiohttp.ServerDisconnectedError(),
            aiohttp.ClientOSError(errno.ECONNRESET, "Connection reset by peer"),
        ],
    )
    async def test_transient_tcp_capped_at_5_when_max_retries_smaller(self, error):
        """If transient TCP keeps failing, give up after the extended budget."""
        session = AsyncMock(spec=aiohttp.ClientSession)
        client = self._make_client(session, max_retries=1)

        # Always raise — must give up after extended (1 + 5) = 6 attempts
        session.post.side_effect = error

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(type(error)):
                await client.send_request(self._make_request())

        # 1 original + 5 retries
        assert session.post.call_count == 6


class TestRequestTimeout:
    """What timeout_secs (--request_timeout) bounds on a worker's response.

    A streamed response is bounded by silence, so a long generation completes
    while data keeps arriving. A non-streamed response is bounded by its total
    time. The bounds are enforced by aiohttp's transport, so these tests run a
    real worker server and a client that builds its own session, as the
    disaggregated server does.
    """

    _TIMEOUT_SECS = 1
    # Eight chunks a quarter of the timeout apart: twice the timeout in total,
    # never silent for more than a quarter of it.
    _CHUNKS = 8
    _INTERVAL_SECS = 0.25

    @staticmethod
    def _request(stream: bool, prompt: str = "hi") -> CompletionRequest:
        return CompletionRequest(
            model="m",
            prompt=prompt,
            stream=stream,
            disaggregated_params=DisaggregatedParams(
                request_type="generation_only", first_gen_tokens=[7], ctx_request_id=1
            ),
        )

    @staticmethod
    async def _open_response(request: web.Request, content_type: str) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": content_type})
        await response.prepare(request)
        return response

    @contextlib.asynccontextmanager
    async def _worker(self, handler, timeout_secs=None):
        """Serve handler as a worker's /v1/completions; yield a client of it and its router."""
        app = web.Application()
        app.router.add_post("/v1/completions", handler)
        async with TestServer(app) as server:
            _reset_prometheus_registry()
            router = AsyncMock(spec=Router)
            router.get_next_server = AsyncMock(return_value=(f"{server.host}:{server.port}", None))
            client = OpenAIHttpClient(
                router=router,
                role=ServerRole.GENERATION,
                timeout_secs=self._TIMEOUT_SECS if timeout_secs is None else timeout_secs,
                max_retries=0,
            )
            try:
                yield client, router
            finally:
                await client.shutdown()

    @pytest.mark.asyncio
    async def test_a_stream_longer_than_the_timeout_completes_while_data_keeps_arriving(self):
        expected = b"".join(f"data: {index}\n\n".encode() for index in range(self._CHUNKS))

        async def generate(request):
            response = await self._open_response(request, "text/event-stream")
            for index in range(self._CHUNKS):
                await asyncio.sleep(self._INTERVAL_SECS)
                await response.write(f"data: {index}\n\n".encode())
            return response

        loop = asyncio.get_running_loop()
        async with self._worker(generate) as (client, router):
            started = loop.time()
            response = await client.send_request(self._request(stream=True))
            received = b"".join([chunk async for chunk in response])
            elapsed = loop.time() - started

        assert elapsed > self._TIMEOUT_SECS, "the stream must outlast the timeout to test it"
        assert received == expected
        router.finish_request.assert_awaited_once()
        assert router.finish_request.await_args.kwargs["success"] is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("timeout_secs", [0, -1])
    async def test_nonpositive_timeout_allows_delayed_headers_and_stream_data(self, timeout_secs):
        async def generate(request):
            await asyncio.sleep(0.05)
            response = await self._open_response(request, "text/event-stream")
            await asyncio.sleep(0.05)
            await response.write(b"data: hello\n\n")
            await asyncio.sleep(0.05)
            await response.write(b"data: [DONE]\n\n")
            return response

        async with self._worker(generate, timeout_secs=timeout_secs) as (client, router):
            with patch.object(client._session, "post", wraps=client._session.post) as post:
                response = await client.send_request(self._request(stream=True))
                received = b"".join([chunk async for chunk in response])

            post.assert_called_once()
            timeout = post.call_args.kwargs["timeout"]
            assert timeout.total is None
            assert timeout.connect is None
            assert timeout.sock_read is None

        assert received == b"data: hello\n\ndata: [DONE]\n\n"
        router.finish_request.assert_awaited_once()
        assert router.finish_request.await_args.kwargs["success"] is True

    @pytest.mark.asyncio
    async def test_a_stream_silent_for_longer_than_the_timeout_fails(self):
        async def stall(request):
            response = await self._open_response(request, "text/event-stream")
            await response.write(b'data: "first"\n\n')
            # Far longer than the timeout; the stream would end cleanly here if
            # nothing bounded the silence.
            await asyncio.sleep(self._TIMEOUT_SECS * 10)
            await response.write(b"data: [DONE]\n\n")
            return response

        received = []
        async with self._worker(stall) as (client, router):
            response = await client.send_request(self._request(stream=True))
            with pytest.raises(asyncio.TimeoutError):
                async for chunk in response:
                    received.append(chunk)

        assert b"".join(received) == b'data: "first"\n\n'
        router.finish_request.assert_awaited_once()
        assert router.finish_request.await_args.kwargs["success"] is False

    @pytest.mark.asyncio
    async def test_a_stream_whose_request_the_worker_does_not_read_fails(self):
        client_gave_up = asyncio.Event()

        async def stall_before_reading(request):
            # Far longer than the timeout unless the client gives up first; the
            # stream would end cleanly here if nothing bounded sending the request.
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(client_gave_up.wait(), self._TIMEOUT_SECS * 10)
            response = await self._open_response(request, "text/event-stream")
            await response.write(b"data: [DONE]\n\n")
            return response

        # Far more than the socket buffers between client and worker hold, so
        # sending it waits for the worker to read it.
        request = self._request(stream=True, prompt="x" * (32 << 20))
        async with self._worker(stall_before_reading) as (client, router):
            response = await client.send_request(request)
            with pytest.raises(asyncio.TimeoutError):
                _ = [chunk async for chunk in response]
            # A worker that is not reading cannot see the client leave, so
            # release it rather than have the server's shutdown wait out the stall.
            client_gave_up.set()

        router.finish_request.assert_awaited_once()
        assert router.finish_request.await_args.kwargs["success"] is False

    @pytest.mark.asyncio
    async def test_a_non_streamed_response_is_bounded_by_its_total_time(self):
        body = json.dumps(TestOpenAIHttpClient().dummy_response().model_dump()).encode()
        piece = -(-len(body) // self._CHUNKS)

        async def trickle(request):
            response = await self._open_response(request, "application/json")
            for start in range(0, len(body), piece):
                await asyncio.sleep(self._INTERVAL_SECS)
                await response.write(body[start : start + piece])
            return response

        async with self._worker(trickle) as (client, router):
            with pytest.raises(asyncio.TimeoutError):
                await client.send_request(self._request(stream=False))

        router.finish_request.assert_awaited_once()
        assert router.finish_request.await_args.kwargs["success"] is False

    @pytest.mark.asyncio
    async def test_a_streamed_request_still_bounds_connecting(
        self, openai_client, streaming_completion_request, mock_session
    ):
        http_response = AsyncMock()
        http_response.status = 200
        http_response.headers = {"Content-Type": "text/event-stream"}

        async def chunks():
            yield b"data: [DONE]\n\n"

        http_response.content.iter_any = chunks
        http_response.__aenter__.return_value = http_response
        http_response.__aexit__.return_value = False
        mock_session.post.return_value = http_response

        response = await openai_client.send_request(streaming_completion_request)
        _ = [chunk async for chunk in response]

        timeout = mock_session.post.call_args.kwargs["timeout"]
        assert (timeout.total, timeout.connect, timeout.sock_read) == (None, 180, 180)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("timeout_secs", [0, -1])
    async def test_a_timeout_that_is_not_positive_does_not_bound_the_response_start(
        self, mock_router, mock_session, completion_request, monkeypatch, timeout_secs
    ):
        import tensorrt_llm.serve.openai_client as openai_client_mod

        bounds = []
        orig_enter = openai_client_mod._enter_with_deadline

        async def recording_enter(request, timeout):
            bounds.append(timeout)
            return await orig_enter(request, timeout)

        monkeypatch.setattr(openai_client_mod, "_enter_with_deadline", recording_enter)
        _reset_prometheus_registry()
        client = OpenAIHttpClient(
            router=mock_router,
            role=ServerRole.GENERATION,
            timeout_secs=timeout_secs,
            session=mock_session,
        )
        http_response = AsyncMock()
        http_response.status = 200
        http_response.headers = {"Content-Type": "application/json"}
        http_response.json.return_value = TestOpenAIHttpClient().dummy_response().model_dump()
        http_response.__aenter__.return_value = http_response
        http_response.__aexit__.return_value = False
        mock_session.post.return_value = http_response

        response = await client.send_request(completion_request)

        assert isinstance(response, CompletionResponse)
        assert bounds == [None]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "use_py310_fallback", [False, True], ids=["py311_timeout", "py310_wait"]
    )
    async def test_response_start_cancel_in_same_turn_as_headers_propagates_and_cleans_up(
        self, mock_router, mock_session, monkeypatch, use_py310_fallback
    ):
        """Cancelling the caller in the same turn headers arrive must not swallow cancellation."""
        import tensorrt_llm.serve.openai_client as openai_client_mod

        if use_py310_fallback:
            monkeypatch.setattr(
                openai_client_mod,
                "_enter_with_deadline",
                lambda req, timeout: (
                    req.__aenter__()
                    if timeout is None
                    else openai_client_mod._enter_with_wait(req, timeout)
                ),
            )

        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        headers_ready: asyncio.Future[None] = loop.create_future()
        enter_task = None
        chunks_read = 0

        http_response = AsyncMock()
        http_response.status = 200
        http_response.headers = {"Content-Type": "text/event-stream"}
        http_response.close = Mock()

        async def iter_any():
            nonlocal chunks_read
            chunks_read += 1
            yield b'data: "should-not-be-read"\n\n'

        http_response.content.iter_any = iter_any

        class _PendingHeadersRequest:
            async def __aenter__(self):
                nonlocal enter_task
                enter_task = asyncio.current_task()
                entered.set()
                try:
                    await headers_ready
                except BaseException:
                    http_response.close()
                    raise
                return http_response

            async def __aexit__(self, exc_type, exc, tb):
                http_response.close()
                return False

        mock_session.post.return_value = _PendingHeadersRequest()
        _reset_prometheus_registry()
        client = OpenAIHttpClient(
            router=mock_router,
            role=ServerRole.GENERATION,
            timeout_secs=10,
            max_retries=0,
            session=mock_session,
        )

        async def consume():
            gen = await client.send_request(self._request(stream=True))
            async with aclosing(gen):
                async for _ in gen:
                    pass

        consumer_task = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(entered.wait(), timeout=5.0)
            if use_py310_fallback:
                await asyncio.sleep(0)

            # Make headers ready and cancel the caller in the same event-loop turn.
            headers_ready.set_result(None)
            consumer_task.cancel()

            with pytest.raises(asyncio.CancelledError):
                await consumer_task
        finally:
            if not consumer_task.done():
                consumer_task.cancel()
                await asyncio.gather(consumer_task, return_exceptions=True)

        if not use_py310_fallback and hasattr(asyncio, "timeout"):
            assert enter_task is consumer_task
        assert chunks_read == 0
        http_response.close.assert_called_once()
        mock_router.finish_request.assert_awaited_once()
        assert mock_router.finish_request.await_args.kwargs["success"] is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "use_py310_fallback", [False, True], ids=["py311_timeout", "py310_wait"]
    )
    async def test_response_start_deadline_plus_caller_cancel_preserves_cancellation(
        self, mock_router, mock_session, monkeypatch, use_py310_fallback
    ):
        """A deadline firing in the same turn as caller cancellation must propagate CancelledError."""
        import tensorrt_llm.serve.openai_client as openai_client_mod

        if use_py310_fallback:
            monkeypatch.setattr(
                openai_client_mod,
                "_enter_with_deadline",
                lambda req, timeout: (
                    req.__aenter__()
                    if timeout is None
                    else openai_client_mod._enter_with_wait(req, timeout)
                ),
            )

        loop = asyncio.get_running_loop()
        http_response = AsyncMock()
        http_response.status = 200
        http_response.headers = {"Content-Type": "text/event-stream"}
        http_response.close = Mock()
        consumer_ref: list[asyncio.Task] = []

        class _SlowHeadersRequest:
            async def __aenter__(self):
                # Schedule caller cancellation for the exact same loop turn as the 0s deadline.
                loop.call_later(0, consumer_ref[0].cancel)
                try:
                    await loop.create_future()
                except BaseException:
                    http_response.close()
                    raise
                return http_response

            async def __aexit__(self, exc_type, exc, tb):
                http_response.close()
                return False

        mock_session.post.return_value = _SlowHeadersRequest()
        _reset_prometheus_registry()
        client = OpenAIHttpClient(
            router=mock_router,
            role=ServerRole.GENERATION,
            timeout_secs=1,
            max_retries=0,
            session=mock_session,
        )
        client._response_start_timeout_secs = 0.0

        async def consume():
            gen = await client.send_request(self._request(stream=True))
            async with aclosing(gen):
                async for _ in gen:
                    pass

        consumer_task = asyncio.create_task(consume())
        consumer_ref.append(consumer_task)
        try:
            with pytest.raises(asyncio.CancelledError):
                await consumer_task
        finally:
            if not consumer_task.done():
                consumer_task.cancel()
                await asyncio.gather(consumer_task, return_exceptions=True)

        http_response.close.assert_called_once()
        mock_router.finish_request.assert_awaited_once()
        assert mock_router.finish_request.await_args.kwargs["success"] is False

    @pytest.mark.asyncio
    async def test_enter_with_wait_repeated_cancellation_still_closes_entered_response(self):
        """A second cancellation while draining __aenter__ must still close a returned response."""
        from tensorrt_llm.serve.openai_client import _enter_with_wait

        loop = asyncio.get_running_loop()
        response = Mock()
        response.close = Mock()
        aexit_calls: list[tuple[Any, Any, Any]] = []
        entered = asyncio.Event()
        drain_started = asyncio.Event()
        caller_ref: list[asyncio.Task] = []

        class _LateReturnRequest:
            async def __aenter__(self):
                entered.set()
                try:
                    await loop.create_future()
                except asyncio.CancelledError:
                    # Cancel the caller a second time while it drains gather(), then
                    # finish __aenter__() with a response that must still be closed.
                    drain_started.set()
                    caller_ref[0].cancel()
                    return response

            async def __aexit__(self, exc_type, exc, tb):
                aexit_calls.append((exc_type, exc, tb))
                response.close()
                return False

        async def call_enter():
            return await _enter_with_wait(_LateReturnRequest(), timeout_secs=5.0)

        caller_task = asyncio.create_task(call_enter())
        caller_ref.append(caller_task)
        await asyncio.wait_for(entered.wait(), timeout=5.0)
        caller_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller_task
        assert drain_started.is_set()
        assert len(aexit_calls) == 1
        response.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_enter_with_wait_stalled_headers_raises_timeout_error_not_cancelled(self):
        """Ordinary response-start timeout on Python 3.10 fallback raises TimeoutError."""
        from tensorrt_llm.serve.openai_client import _enter_with_wait

        loop = asyncio.get_running_loop()

        class _NeverHeadersRequest:
            async def __aenter__(self):
                await loop.create_future()

            async def __aexit__(self, exc_type, exc, tb):
                return False

        with pytest.raises(asyncio.TimeoutError):
            await _enter_with_wait(_NeverHeadersRequest(), timeout_secs=0.02)

    @pytest.mark.asyncio
    async def test_renew_loop_schedules_next_attempt_without_extra_interval_after_slow_reply(
        self, mock_session, monkeypatch
    ):
        """Slow /renew reply schedules the next attempt without another full-interval sleep."""
        import tensorrt_llm.serve.openai_client as openai_client_mod

        interval_s = 10.0
        fake_now = [100.0]
        sleep_calls: list[float] = []
        second_started = asyncio.Event()
        attempts = 0
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(openai_client_mod, "_monotonic", lambda: fake_now[0])
        real_sleep = asyncio.sleep

        async def fake_sleep(delay):
            sleep_calls.append(delay)
            fake_now[0] += delay
            await real_sleep(0)

        monkeypatch.setattr(openai_client_mod, "_async_sleep", fake_sleep)

        mock_router = AsyncMock()
        mock_router.reservation_renewal_interval_s = interval_s

        async def fake_renew(request, req_id=None, timeout_s=None):
            nonlocal attempts
            del request, req_id, timeout_s
            attempts += 1
            if attempts == 1:
                # Reply arrives after 1.4x interval_s (anchored to attempt_start).
                fake_now[0] += interval_s * 1.4
            elif attempts == 2:
                second_started.set()
                # Block on a future until cancelled so the loop doesn't spin further.
                await loop.create_future()

        mock_router.renew_request = AsyncMock(side_effect=fake_renew)
        _reset_prometheus_registry()
        client = OpenAIHttpClient(
            router=mock_router,
            role=ServerRole.GENERATION,
            timeout_secs=5,
            max_retries=0,
            session=mock_session,
        )
        req = self._request(stream=True)
        task = client._start_reservation_renewal(req, req_id=77)
        assert task is not None
        try:
            await asyncio.wait_for(second_started.wait(), timeout=5.0)
            # Only the initial interval_s sleep occurred; attempt 2 ran without another sleep.
            assert sleep_calls == [interval_s]
        finally:
            await client._stop_reservation_renewal(task)

    @pytest.mark.asyncio
    async def test_renew_loop_caps_timeout_and_backoff_within_tiny_remaining_lease(
        self, mock_session, monkeypatch
    ):
        """Tiny remaining lease caps both /renew timeout and retry backoff before expiry."""
        import tensorrt_llm.serve.openai_client as openai_client_mod

        lease_s = 0.45
        interval_s = lease_s / 3.0
        started_at = 100.0
        fake_now = [started_at + lease_s - 0.012]  # 12 ms remaining
        observed_timeouts: list[float] = []
        sleep_calls: list[float] = []
        second_started = asyncio.Event()
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(openai_client_mod, "_monotonic", lambda: fake_now[0])
        real_sleep = asyncio.sleep

        async def fake_sleep(delay):
            sleep_calls.append(delay)
            fake_now[0] += delay
            await real_sleep(0)

        monkeypatch.setattr(openai_client_mod, "_async_sleep", fake_sleep)

        mock_router = AsyncMock()
        mock_router.reservation_renewal_interval_s = interval_s

        async def fake_renew(request, req_id=None, timeout_s=None):
            del request, req_id
            observed_timeouts.append(timeout_s)
            if len(observed_timeouts) == 1:
                fake_now[0] += timeout_s
                raise asyncio.TimeoutError()
            second_started.set()
            await loop.create_future()

        mock_router.renew_request = AsyncMock(side_effect=fake_renew)
        _reset_prometheus_registry()
        client = OpenAIHttpClient(
            router=mock_router,
            role=ServerRole.GENERATION,
            timeout_secs=5,
            max_retries=0,
            session=mock_session,
        )
        task = client._start_reservation_renewal(
            self._request(stream=True), req_id=78, started_at=started_at
        )
        assert task is not None
        try:
            await asyncio.wait_for(second_started.wait(), timeout=5.0)
            assert len(observed_timeouts) == 2
            assert 0 < observed_timeouts[0] <= 0.012 * 0.4 + 1e-9
            assert len(sleep_calls) == 1
            assert sleep_calls[0] == pytest.approx(0.0018)
            assert 0 < sleep_calls[0] < 0.012 - observed_timeouts[0]
            # Second attempt begins strictly before lease expiration.
            assert fake_now[0] < started_at + lease_s
        finally:
            await client._stop_reservation_renewal(task)

    @pytest.mark.asyncio
    async def test_renew_loop_stops_on_missing_reservation_and_retries_transient_errors(
        self, mock_session
    ):
        """HTTP 404 stops renewal after one attempt while transient 503 errors keep retrying."""
        import msgpack

        from tensorrt_llm.llmapi.disagg_utils import (
            CtxGenServerConfig,
            DisaggServerConfig,
            RouterConfig,
        )
        from tensorrt_llm.serve.coordinator_server import CoordinatorServer
        from tensorrt_llm.serve.disagg_coordinator import DisaggCoordinatorService
        from tensorrt_llm.serve.router import (
            CoordinatorDelegatingRouter,
            LoadBalancingRouter,
            ReservationNotFoundError,
        )

        # 1) Real DisaggCoordinatorService + CoordinatorServer map missing reservation -> 404.
        config = DisaggServerConfig(
            ctx_router_config=RouterConfig(type="round_robin", server_role=ServerRole.CONTEXT),
            gen_router_config=RouterConfig(
                type="load_balancing", server_role=ServerRole.GENERATION
            ),
            server_configs=[CtxGenServerConfig(type="gen", hostname="gen", port=8000)],
        )
        coordinator = DisaggCoordinatorService(
            config, lambda *args, **kwargs: None, reservation_timeout_secs=60
        )
        with pytest.raises(ReservationNotFoundError):
            await coordinator.renew("generation", 999)

        coord_server = CoordinatorServer(coordinator)
        fake_raw_req = AsyncMock()
        fake_raw_req.body = AsyncMock(
            return_value=msgpack.packb({"role": "generation", "req_id": 999}, use_bin_type=True)
        )
        resp = await coord_server.renew(fake_raw_req)
        assert resp.status_code == 404

        # 2) Real CoordinatorDelegatingRouter + OpenAIHttpClient renewal loop:
        #    attempt 1 -> 503 (transient, retried), attempt 2 -> 200 (renewed),
        #    attempt 3 -> 404 (confirmed expired, stops loop cleanly).
        statuses = [503, 200, 404]
        seen_attempts: list[int] = []

        async def handle_renew(request: web.Request) -> web.Response:
            body = msgpack.unpackb(await request.read(), raw=False)
            seen_attempts.append(body["req_id"])
            status = statuses[min(len(seen_attempts) - 1, len(statuses) - 1)]
            payload = (
                {}
                if status == 200
                else {"error": "No active coordinator reservation" if status == 404 else "busy"}
            )
            return web.Response(
                status=status,
                body=msgpack.packb(payload, use_bin_type=True),
                content_type="application/msgpack",
            )

        app = web.Application()
        app.router.add_post("/renew", handle_renew)
        server = TestServer(app)
        await server.start_server()
        try:
            url = f"http://{server.host}:{server.port}"
            delegating_router = CoordinatorDelegatingRouter(
                coordinator_url=url,
                local_router=LoadBalancingRouter(server_role=ServerRole.GENERATION),
                role="generation",
                request_timeout_s=5.0,
            )
            delegating_router._reservation_timeout_s = 0.06
            _reset_prometheus_registry()
            client = OpenAIHttpClient(
                router=delegating_router,
                role=ServerRole.GENERATION,
                timeout_secs=5,
                max_retries=0,
                session=mock_session,
            )
            task = client._start_reservation_renewal(self._request(stream=True), req_id=321)
            assert task is not None
            try:
                await asyncio.wait_for(task, timeout=5.0)
                assert seen_attempts == [321, 321, 321]
                assert task.done() and not task.cancelled()
                assert task.exception() is None
                # Confirm no extra requests arrive after the loop terminates.
                await asyncio.sleep(0.08)
                assert len(seen_attempts) == 3
            finally:
                await client._stop_reservation_renewal(task)
                await delegating_router.close()
        finally:
            await server.close()

    @pytest.mark.asyncio
    async def test_shutdown_releases_late_inflight_select_without_starting_renewal(
        self, mock_session
    ):
        """Late /select resolving after shutdown() releases its reservation without renewing."""
        select_started = asyncio.Event()
        release_select = asyncio.Event()
        mock_router = AsyncMock()
        mock_router.reservation_renewal_interval_s = 0.05

        async def slow_select(request, req_id=None):
            select_started.set()
            await release_select.wait()
            return "localhost:8000", {"server": "localhost:8000"}

        mock_router.get_next_server = AsyncMock(side_effect=slow_select)
        mock_router.finish_request = AsyncMock()
        mock_router.renew_request = AsyncMock()
        _reset_prometheus_registry()
        client = OpenAIHttpClient(
            router=mock_router,
            role=ServerRole.GENERATION,
            timeout_secs=5,
            max_retries=0,
            session=mock_session,
        )

        req_task = asyncio.create_task(client.send_request(self._request(stream=True)))
        await asyncio.wait_for(select_started.wait(), timeout=5.0)
        await client.shutdown()
        release_select.set()

        with pytest.raises(RuntimeError, match="shutting down"):
            await asyncio.wait_for(req_task, timeout=5.0)
        assert client._active_renewals == set()
        assert client._pending_renewals == {}
        mock_router.renew_request.assert_not_awaited()
        mock_router.finish_request.assert_awaited_once()
        assert mock_router.finish_request.await_args.kwargs["success"] is False

    @pytest.mark.asyncio
    async def test_stop_reservation_renewal_preserves_caller_cancellation_during_drain(self):
        """Cancelling the caller while draining the renewal task must propagate CancelledError."""
        loop = asyncio.get_running_loop()
        renew_task = asyncio.create_task(asyncio.sleep(100))
        await asyncio.sleep(0)

        async def drain():
            loop.call_soon(asyncio.current_task().cancel)
            await OpenAIHttpClient._stop_reservation_renewal(renew_task)

        drain_task = asyncio.create_task(drain())
        try:
            with pytest.raises(asyncio.CancelledError):
                await drain_task
        finally:
            if not renew_task.done():
                renew_task.cancel()
                await asyncio.gather(renew_task, return_exceptions=True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["failure", "cancellation"])
    async def test_stream_reservation_renewal_stops_on_failure_and_cancellation(
        self, mock_session, mode
    ):
        """Periodic stream reservation renewal must stop on stream failure and cancellation."""
        first_chunk_sent = asyncio.Event()
        renewed_once = asyncio.Event()
        renew_count = 0

        class _RenewingRouter(Router):
            def __init__(self):
                super().__init__(
                    server_role=None,
                    servers=["localhost:8000"],
                    metadata_server_cfg=None,
                    metadata_server=None,
                )
                self.finish_calls = []

            @property
            def reservation_renewal_interval_s(self) -> float:
                return 0.03

            async def get_next_server(self, request, exclude_server=None, req_id=None):
                return "localhost:8000", {}

            async def renew_request(self, request, req_id=None, timeout_s=None):
                nonlocal renew_count
                del request, req_id, timeout_s
                renew_count += 1
                renewed_once.set()

            async def finish_request(self, request, session=None, success=True, req_id=None):
                self.finish_calls.append((req_id, success))

            def _on_servers_updated(self):
                pass

        http_response = AsyncMock()
        http_response.status = 200
        http_response.headers = {"Content-Type": "text/event-stream"}

        async def iter_any():
            yield b'data: "first"\n\n'
            first_chunk_sent.set()
            await renewed_once.wait()
            if mode == "failure":
                raise aiohttp.ClientPayloadError("stream truncated")
            await asyncio.sleep(10)

        http_response.content.iter_any = iter_any
        http_response.__aenter__.return_value = http_response
        http_response.__aexit__.return_value = False
        mock_session.post.return_value = http_response

        _reset_prometheus_registry()
        router = _RenewingRouter()
        client = OpenAIHttpClient(
            router=router,
            role=ServerRole.GENERATION,
            timeout_secs=10,
            max_retries=0,
            session=mock_session,
        )

        async def consume():
            gen = await client.send_request(self._request(stream=True))
            async with aclosing(gen):
                async for _ in gen:
                    pass

        task = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(first_chunk_sent.wait(), timeout=5.0)
            await asyncio.wait_for(renewed_once.wait(), timeout=5.0)

            if mode == "failure":
                with pytest.raises(aiohttp.ClientPayloadError):
                    await task
            else:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        assert len(router.finish_calls) == 1
        assert router.finish_calls[0][1] is False
        count_after_stop = renew_count
        await asyncio.sleep(0.15)
        assert renew_count == count_after_stop

    @pytest.mark.asyncio
    async def test_active_stream_renews_coordinator_reservation_and_expires_after_owner_loss(
        self, monkeypatch
    ):
        """Short-lease coordinator keeps load past expiry, releases at EOF, expires on loss."""
        from tensorrt_llm.llmapi.disagg_utils import (
            CtxGenServerConfig,
            DisaggServerConfig,
            RouterConfig,
        )
        from tensorrt_llm.serve import coordinator_server
        from tensorrt_llm.serve.coordinator_server import CoordinatorServer
        from tensorrt_llm.serve.disagg_coordinator import (
            CoordinatorClient,
            DisaggCoordinatorService,
        )

        lease_s = 0.45
        release_stream1 = asyncio.Event()
        stream1_started = asyncio.Event()
        release_stream2 = asyncio.Event()
        stream2_started = asyncio.Event()

        async def gen_handler(request):
            payload = msgspec.msgpack.decode(await request.read())
            rid = payload["disaggregated_params"]["ctx_request_id"]
            response = await self._open_response(request, "text/event-stream")
            await response.write(f"data: start-{rid}\n\n".encode())
            if rid == 101:
                stream1_started.set()
                await release_stream1.wait()
                await response.write(b"data: end-101\n\n")
            else:
                stream2_started.set()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(release_stream2.wait(), timeout=5.0)
            return response

        app = web.Application()
        app.router.add_post("/v1/completions", gen_handler)

        async with TestServer(app) as gen_worker:
            config = DisaggServerConfig(
                server_configs=[
                    CtxGenServerConfig(type="gen", hostname=gen_worker.host, port=gen_worker.port)
                ],
                ctx_router_config=RouterConfig(type="round_robin", server_role=ServerRole.CONTEXT),
                gen_router_config=RouterConfig(
                    type="load_balancing", server_role=ServerRole.GENERATION
                ),
            )
            _reset_prometheus_registry()

            def _unused_client_factory(router, role, max_retries=1):
                return OpenAIHttpClient(router, role, 10, max_retries)

            coordinator = DisaggCoordinatorService(
                config,
                _unused_client_factory,
                reservation_timeout_secs=lease_s,
            )
            coordinator.start = AsyncMock()

            finish_calls = []
            router = coordinator.gen_router
            assert isinstance(router, LoadBalancingRouter)
            orig_finish_by_id = router.finish_request_by_id

            async def spy_finish_by_id(req_id, success=True):
                finish_calls.append((req_id, success))
                return await orig_finish_by_id(req_id, success)

            router.finish_request_by_id = spy_finish_by_id

            renew_calls = []
            orig_select = coordinator.select
            orig_renew = coordinator.renew
            delayed_select_once = False
            timed_out_once = False
            release_hung_renew = asyncio.Event()

            async def spy_select(role, routing_key, req_id=None, exclude_server=None):
                nonlocal delayed_select_once
                result = await orig_select(
                    role, routing_key, req_id=req_id, exclude_server=exclude_server
                )
                # Delay delivering the /select reply after the coordinator has started
                # the lease timer to verify the first heartbeat accounts for select delay
                # and budgets attempt timeout/backoff against the remaining lease.
                if req_id == 101 and not delayed_select_once:
                    delayed_select_once = True
                    await asyncio.sleep(lease_s * 0.72)
                return result

            coordinator.select = spy_select

            async def spy_renew(role, req_id):
                nonlocal timed_out_once
                # Stall the first /renew attempt for 101 BEFORE resetting the coordinator
                # lease so the client times out and must back off and retry before expiry.
                if req_id == 101 and not timed_out_once:
                    timed_out_once = True
                    await release_hung_renew.wait()
                    return {"ok": False}
                renew_calls.append((role, req_id))
                return await orig_renew(role, req_id)

            coordinator.renew = spy_renew

            created_servers = []
            real_create = coordinator_server.create_uvicorn_server

            def track_create(uvicorn_cfg):
                srv = real_create(uvicorn_cfg)
                created_servers.append(srv)
                return srv

            monkeypatch.setattr(coordinator_server, "create_uvicorn_server", track_create)

            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", 0))
            coord_port = sock.getsockname()[1]
            coord_url = f"http://127.0.0.1:{coord_port}"
            serve_task = asyncio.create_task(
                CoordinatorServer(coordinator)("127.0.0.1", coord_port, sockets=[sock])
            )

            def _active_gen_load() -> int:
                assert isinstance(router, LoadBalancingRouter)
                return sum(state._num_active_requests for state in router._server_state.values())

            worker = CoordinatorClient(coord_url, config, request_timeout_s=5.0)
            assert isinstance(worker.gen_router, CoordinatorDelegatingRouter)
            client = None
            task1 = None
            task2 = None
            try:
                # Wait until CoordinatorServer accepts HTTP requests.
                async with aiohttp.ClientSession() as probe_session:
                    for _ in range(100):
                        try:
                            async with probe_session.get(f"{coord_url}/version") as resp:
                                if resp.status == 200:
                                    break
                        except aiohttp.ClientError:
                            await asyncio.sleep(0.05)
                    else:
                        raise AssertionError("CoordinatorServer did not start in time")

                _reset_prometheus_registry()
                client = OpenAIHttpClient(
                    router=worker.gen_router,
                    role=ServerRole.GENERATION,
                    timeout_secs=5,
                    max_retries=0,
                )

                def _gen_stream_req(rid: int) -> CompletionRequest:
                    return CompletionRequest(
                        model="m",
                        prompt="hi",
                        stream=True,
                        disaggregated_params=DisaggregatedParams(
                            request_type="generation_only",
                            first_gen_tokens=[7],
                            ctx_request_id=rid,
                        ),
                    )

                # Part 1: healthy stream outlives the short lease (including a delayed
                # /renew reply), remains registered past expiry, and releases once at EOF.
                async def read_stream1():
                    gen = await client.send_request(_gen_stream_req(101))
                    return b"".join([chunk async for chunk in gen])

                task1 = asyncio.create_task(read_stream1())
                await asyncio.wait_for(stream1_started.wait(), timeout=5.0)

                # Wait well past the initial lease expiry; renewal keeps load registered.
                await asyncio.sleep(lease_s * 1.8)
                assert ("generation", 101) in coordinator._reservation_tasks
                assert _active_gen_load() == 1
                assert finish_calls == []
                assert sum(1 for _, rid in renew_calls if rid == 101) >= 2

                release_stream1.set()
                received1 = await asyncio.wait_for(task1, timeout=5.0)
                await asyncio.wait_for(worker.gen_router._finish_queue.join(), timeout=5.0)

                assert received1 == b"data: start-101\n\ndata: end-101\n\n"
                assert finish_calls == [(101, True)]
                assert coordinator._reservation_tasks == {}
                assert _active_gen_load() == 0

                renews_after_eof = len(renew_calls)
                await asyncio.sleep(lease_s * 0.8)
                assert len(renew_calls) == renews_after_eof

                # Part 2: owner loss after a live renewal still lets the coordinator expire load.
                captured_renew_tasks = []
                orig_start_renewal = client._start_reservation_renewal

                def capture_renewal(req, rid, **kwargs):
                    t = orig_start_renewal(req, rid, **kwargs)
                    if t is not None:
                        captured_renew_tasks.append(t)
                    return t

                monkeypatch.setattr(client, "_start_reservation_renewal", capture_renewal)

                async def read_stream2():
                    gen = await client.send_request(_gen_stream_req(102))
                    async for _ in gen:
                        pass

                task2 = asyncio.create_task(read_stream2())
                await asyncio.wait_for(stream2_started.wait(), timeout=5.0)
                # Confirm renewal fires at least once before simulating owner loss.
                deadline = asyncio.get_running_loop().time() + lease_s * 1.5
                while not any(rid == 102 for _, rid in renew_calls):
                    assert asyncio.get_running_loop().time() < deadline
                    await asyncio.sleep(0.02)
                assert _active_gen_load() == 1

                # Simulate owner process crash: renewal stops and no /finish is sent.
                for renew_task in captured_renew_tasks:
                    renew_task.cancel()
                    await asyncio.gather(renew_task, return_exceptions=True)

                expire_deadline = asyncio.get_running_loop().time() + lease_s * 2.5
                while _active_gen_load() > 0:
                    assert asyncio.get_running_loop().time() < expire_deadline, (
                        "reservation did not expire after owner loss"
                    )
                    await asyncio.sleep(0.03)

                assert ("generation", 102) not in coordinator._reservation_tasks
                assert finish_calls == [(101, True), (102, False)]

                release_stream2.set()
                task2.cancel()
                await asyncio.gather(task2, return_exceptions=True)
                await asyncio.wait_for(worker.gen_router._finish_queue.join(), timeout=5.0)

                # Part 3: shutting down the client cancels live stream renewals even if the
                # caller retains a primed generator, so the coordinator expires the lease.
                primed_gen = await client.send_request(_gen_stream_req(103))
                assert len(client._active_renewals) == 1
                assert ("generation", 103) in coordinator._reservation_tasks
                await client.shutdown()
                assert client._active_renewals == set()
                client = None

                renews_at_shutdown = sum(1 for _, rid in renew_calls if rid == 103)
                expire3_deadline = asyncio.get_running_loop().time() + lease_s * 2.5
                while _active_gen_load() > 0:
                    assert asyncio.get_running_loop().time() < expire3_deadline, (
                        "reservation did not expire after client.shutdown()"
                    )
                    await asyncio.sleep(0.03)
                assert sum(1 for _, rid in renew_calls if rid == 103) == renews_at_shutdown
                assert ("generation", 103) not in coordinator._reservation_tasks
                assert [(rid, ok) for rid, ok in finish_calls if rid == 101] == [(101, True)]
                assert [(rid, ok) for rid, ok in finish_calls if rid == 103] == [(103, False)]
                del primed_gen
            finally:
                release_hung_renew.set()
                release_stream1.set()
                release_stream2.set()
                for t in (task1, task2):
                    if t is not None and not t.done():
                        t.cancel()
                        await asyncio.gather(t, return_exceptions=True)
                if client is not None:
                    await client.shutdown()
                await worker.stop()
                for srv in created_servers:
                    srv.should_exit = True
                await asyncio.wait_for(serve_task, timeout=5.0)
                sock.close()

    @pytest.mark.asyncio
    async def test_conditional_disagg_renews_gen_reservation_across_slow_ctx_prefill(
        self, monkeypatch
    ):
        """Conditional disagg renews GEN reservation across slow CTX prefill into streaming."""
        from tensorrt_llm.llmapi.disagg_utils import (
            ConditionalDisaggConfig,
            CtxGenServerConfig,
            DisaggServerConfig,
            RouterConfig,
        )
        from tensorrt_llm.serve import coordinator_server
        from tensorrt_llm.serve.coordinator_server import CoordinatorServer
        from tensorrt_llm.serve.disagg_coordinator import (
            CoordinatorClient,
            DisaggCoordinatorService,
        )
        from tensorrt_llm.serve.openai_disagg_service import OpenAIDisaggregatedService

        lease_s = 0.45
        ctx_started = asyncio.Event()
        release_ctx = asyncio.Event()

        async def ctx_handler(request):
            payload = msgspec.msgpack.decode(await request.read())
            rid = payload["disaggregated_params"]["disagg_request_id"]
            ctx_started.set()
            await release_ctx.wait()
            resp = CompletionResponse(
                id="cmpl-ctx",
                object="text_completion",
                model="m",
                choices=[
                    CompletionResponseChoice(
                        index=0,
                        text="",
                        finish_reason="length",
                        disaggregated_params=DisaggregatedParams(
                            request_type="context_only",
                            first_gen_tokens=[7],
                            ctx_request_id=rid,
                            disagg_request_id=rid,
                        ),
                    )
                ],
                usage=UsageInfo(prompt_tokens=4, completion_tokens=1, total_tokens=5),
            )
            return web.json_response(resp.model_dump())

        async def gen_handler(request):
            response = await self._open_response(request, "text/event-stream")
            await response.write(b"data: after-ctx\n\n")
            return response

        ctx_app = web.Application()
        ctx_app.router.add_post("/v1/completions", ctx_handler)
        gen_app = web.Application()
        gen_app.router.add_post("/v1/completions", gen_handler)

        async with TestServer(ctx_app) as ctx_worker, TestServer(gen_app) as gen_worker:
            config = DisaggServerConfig(
                server_configs=[
                    CtxGenServerConfig(type="ctx", hostname=ctx_worker.host, port=ctx_worker.port),
                    CtxGenServerConfig(type="gen", hostname=gen_worker.host, port=gen_worker.port),
                ],
                ctx_router_config=RouterConfig(type="round_robin", server_role=ServerRole.CONTEXT),
                gen_router_config=RouterConfig(
                    type="kv_cache_aware", server_role=ServerRole.GENERATION
                ),
                conditional_disagg_config=ConditionalDisaggConfig(max_local_prefill_length=1),
            )
            _reset_prometheus_registry()

            def _make_client(router, role, max_retries=0):
                _reset_prometheus_registry()
                return OpenAIHttpClient(router, role, timeout_secs=5, max_retries=max_retries)

            coordinator = DisaggCoordinatorService(
                config,
                _make_client,
                reservation_timeout_secs=lease_s,
            )
            coordinator.start = AsyncMock()
            # Stub coordinator-side placement on the KV router so the test does not
            # depend on native block-hashing bindings in CPU stub runs.
            active_gen: dict[int, bool] = {}
            finish_calls = []

            async def fake_select_by_key(routing_key, req_id=None, exclude_server=None):
                active_gen[req_id] = True
                return (
                    f"{gen_worker.host}:{gen_worker.port}",
                    {"match_length": 0, "num_tokens": 16},
                    req_id,
                )

            async def fake_finish_by_id(req_id, success=True):
                active_gen.pop(req_id, None)
                finish_calls.append((req_id, success))

            assert isinstance(coordinator.gen_router, KvCacheAwareRouter)
            coordinator.gen_router.get_next_server_by_key = fake_select_by_key
            coordinator.gen_router.finish_request_by_id = fake_finish_by_id

            created_servers = []
            real_create = coordinator_server.create_uvicorn_server

            def track_create(uvicorn_cfg):
                srv = real_create(uvicorn_cfg)
                created_servers.append(srv)
                return srv

            monkeypatch.setattr(coordinator_server, "create_uvicorn_server", track_create)

            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", 0))
            coord_port = sock.getsockname()[1]
            coord_url = f"http://127.0.0.1:{coord_port}"
            serve_task = asyncio.create_task(
                CoordinatorServer(coordinator)("127.0.0.1", coord_port, sockets=[sock])
            )

            worker = CoordinatorClient(coord_url, config, request_timeout_s=5.0)
            assert isinstance(worker.gen_router, CoordinatorDelegatingRouter)
            assert isinstance(worker.gen_router._local, KvCacheAwareRouter)
            worker.gen_router._local.routing_key = lambda req: {"tokens": [1, 2, 3, 4]}
            worker.start = AsyncMock()
            service = OpenAIDisaggregatedService(config, worker, _make_client, req_timeout_secs=5)
            await service.setup()
            req_task = None
            try:
                async with aiohttp.ClientSession() as probe_session:
                    for _ in range(100):
                        try:
                            async with probe_session.get(f"{coord_url}/version") as resp:
                                if resp.status == 200:
                                    break
                        except aiohttp.ClientError:
                            await asyncio.sleep(0.05)
                    else:
                        raise AssertionError("CoordinatorServer did not start in time")

                req = CompletionRequest(model="m", prompt="hello world", stream=True)

                async def run_request():
                    gen = await service._send_disagg_request(req)
                    return b"".join([chunk async for chunk in gen])

                req_task = asyncio.create_task(run_request())
                wait_ctx = asyncio.create_task(ctx_started.wait())
                try:
                    done, _ = await asyncio.wait(
                        {wait_ctx, req_task},
                        timeout=5.0,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if req_task in done:
                        await req_task
                        raise AssertionError("Request completed before CTX handler started")
                    assert wait_ctx in done, "Timed out waiting for CTX handler to start"
                finally:
                    if not wait_ctx.done():
                        wait_ctx.cancel()
                        await asyncio.gather(wait_ctx, return_exceptions=True)

                # Hold CTX prefill past the GEN lease expiry; GEN reservation must stay alive.
                await asyncio.sleep(lease_s * 1.6)
                assert len(active_gen) == 1
                assert len(coordinator._reservation_tasks) == 1
                assert finish_calls == []

                release_ctx.set()
                received = await asyncio.wait_for(req_task, timeout=5.0)
                await asyncio.wait_for(worker.gen_router._finish_queue.join(), timeout=5.0)

                assert received == b"data: after-ctx\n\n"
                assert len(finish_calls) == 1
                assert finish_calls[0][1] is True
                assert active_gen == {}
                assert coordinator._reservation_tasks == {}
            finally:
                release_ctx.set()
                if req_task is not None and not req_task.done():
                    req_task.cancel()
                    await asyncio.gather(req_task, return_exceptions=True)
                await service.teardown()
                for srv in created_servers:
                    srv.should_exit = True
                await asyncio.wait_for(serve_task, timeout=5.0)
                sock.close()


def test_a_forwarded_request_keeps_the_field_names_it_arrived_with():
    """`schema` must not reach a worker spelled `schema_`, its pydantic name."""
    request = ResponsesRequest.model_validate(
        {
            "model": "m",
            "input": "hi",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "structured_output",
                    "schema": {"type": "object"},
                    "strict": True,
                }
            },
        }
    )

    body = msgspec.msgpack.decode(_encode_request_body(request))

    assert body["text"]["format"]["schema"] == {"type": "object"}
    assert "schema_" not in body["text"]["format"]
    assert ResponsesRequest.model_validate(body).text.format.schema_ == {"type": "object"}


class TestRequestCleanup:
    @pytest.fixture
    def client(self, openai_client):
        openai_client._max_retries = 1
        openai_client._retry_interval_sec = 0
        openai_client._metrics_collector = MagicMock()
        return openai_client

    @staticmethod
    def _response(chunks):
        response = AsyncMock()
        response.status = 200
        response.headers = {"Content-Type": "text/event-stream"}
        response.content.iter_any = chunks
        response.__aenter__.return_value = response
        response.__aexit__.return_value = False
        return response

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [False, True])
    async def test_preheader_failure_finishes_once(
        self, client, completion_request, mock_session, mock_router, stream
    ):
        completion_request.stream = stream
        mock_session.post.side_effect = aiohttp.ClientOSError(104, "Connection reset by peer")

        with pytest.raises(aiohttp.ClientOSError):
            response = await client.send_request(completion_request, req_id=42)
            if stream:
                _ = [chunk async for chunk in response]

        assert mock_session.post.call_count == 6
        mock_router.finish_request.assert_awaited_once_with(
            completion_request, mock_session, success=False, req_id=42
        )
        client._metrics_collector.error_requests.inc.assert_called_once_with()
        client._metrics_collector.completed_requests.inc.assert_called_once_with()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure_stage", ["headers", "body"])
    async def test_retry_keeps_reservation_until_success(
        self, client, streaming_completion_request, mock_session, mock_router, failure_stage
    ):
        async def failed_chunks():
            raise aiohttp.ClientOSError(104, "Connection reset by peer")
            yield  # pragma: no cover

        async def successful_chunks():
            yield b"data: [DONE]\n\n"

        failed_response = self._response(failed_chunks)
        successful_response = self._response(successful_chunks)
        attempts = 0

        def post(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            mock_router.finish_request.assert_not_called()
            if attempts == 1:
                if failure_stage == "headers":
                    raise aiohttp.ClientOSError(104, "Connection reset by peer")
                return failed_response
            return successful_response

        mock_session.post.side_effect = post
        response = await client.send_request(streaming_completion_request, req_id=42)
        assert [chunk async for chunk in response] == [b"data: [DONE]\n\n"]

        assert attempts == 2
        mock_router.finish_request.assert_awaited_once_with(
            streaming_completion_request, mock_session, success=True, req_id=42
        )
        client._metrics_collector.error_requests.inc.assert_not_called()
        client._metrics_collector.completed_requests.inc.assert_called_once_with()
        client._metrics_collector.retry_requests.inc.assert_called_once_with()
        successful_response.__aexit__.assert_awaited_once()
        if failure_stage == "body":
            failed_response.__aexit__.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("error_type", [aiohttp.ClientOSError, RuntimeError])
    async def test_failure_after_first_chunk_finishes_once_without_retry(
        self, client, streaming_completion_request, mock_session, mock_router, error_type
    ):
        error = (
            error_type(errno.ECONNRESET, "Connection reset by peer")
            if issubclass(error_type, OSError)
            else error_type("stream failed")
        )

        async def chunks():
            yield b'data: "first"\n\n'
            raise error

        http_response = self._response(chunks)
        mock_session.post.return_value = http_response
        response = await client.send_request(streaming_completion_request, req_id=42)
        assert await response.__anext__() == b'data: "first"\n\n'
        with pytest.raises(error_type):
            await response.__anext__()
        await response.aclose()

        mock_session.post.assert_called_once()
        http_response.__aexit__.assert_awaited_once()
        mock_router.finish_request.assert_awaited_once_with(
            streaming_completion_request, mock_session, success=False, req_id=42
        )
        client._metrics_collector.error_requests.inc.assert_called_once_with()
        client._metrics_collector.completed_requests.inc.assert_called_once_with()
        client._metrics_collector.retry_requests.inc.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("read_first", [False, True])
    async def test_explicit_close_finishes_once(
        self, client, streaming_completion_request, mock_session, mock_router, read_first
    ):
        async def chunks():
            yield b'data: "first"\n\n'
            yield b"data: [DONE]\n\n"

        http_response = self._response(chunks)
        mock_session.post.return_value = http_response
        response = await client.send_request(streaming_completion_request, req_id=42)
        mock_session.post.assert_not_called()
        if read_first:
            assert await response.__anext__() == b'data: "first"\n\n'
        await response.aclose()
        await response.aclose()

        assert mock_session.post.call_count == int(read_first)
        assert http_response.__aexit__.await_count == int(read_first)
        mock_router.finish_request.assert_awaited_once_with(
            streaming_completion_request, mock_session, success=False, req_id=42
        )
        client._metrics_collector.error_requests.inc.assert_called_once_with()
        client._metrics_collector.completed_requests.inc.assert_called_once_with()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cancel_stage", ["headers", "body"])
    async def test_cancellation_finishes_once(
        self, client, streaming_completion_request, mock_session, mock_router, cancel_stage
    ):
        entered = asyncio.Event()
        blocked = asyncio.Event()

        async def wait_for_cancel():
            entered.set()
            await blocked.wait()

        async def chunks():
            await wait_for_cancel()
            yield b"data: [DONE]\n\n"

        http_response = self._response(chunks)
        if cancel_stage == "headers":
            http_response.__aenter__.side_effect = wait_for_cancel
        mock_session.post.return_value = http_response
        response = await client.send_request(streaming_completion_request, req_id=42)
        pending = asyncio.create_task(response.__anext__())
        try:
            await asyncio.wait_for(entered.wait(), timeout=1)
        finally:
            pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await response.aclose()

        mock_session.post.assert_called_once()
        assert http_response.__aexit__.await_count == int(cancel_stage == "body")
        mock_router.finish_request.assert_awaited_once_with(
            streaming_completion_request, mock_session, success=False, req_id=42
        )
        client._metrics_collector.error_requests.inc.assert_called_once_with()
        client._metrics_collector.completed_requests.inc.assert_called_once_with()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("close_after_done", [False, True])
    async def test_successful_stream_finishes_once(
        self, client, streaming_completion_request, mock_session, mock_router, close_after_done
    ):
        async def chunks():
            yield b"data: [DONE]\n\n"

        http_response = self._response(chunks)
        mock_session.post.return_value = http_response
        response = await client.send_request(streaming_completion_request, req_id=42)
        if close_after_done:
            assert await response.__anext__() == b"data: [DONE]\n\n"
        else:
            assert [chunk async for chunk in response] == [b"data: [DONE]\n\n"]
        await response.aclose()

        if not close_after_done:
            client._metrics_collector.complete_latency_seconds.observe.assert_called_once()
        mock_router.finish_request.assert_awaited_once_with(
            streaming_completion_request, mock_session, success=True, req_id=42
        )
        client._metrics_collector.error_requests.inc.assert_not_called()
        client._metrics_collector.completed_requests.inc.assert_called_once_with()
        http_response.__aexit__.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cancel_stage", ["headers", "body", "exit"])
    async def test_non_stream_cancellation_finishes_once(
        self, client, completion_request, mock_session, mock_router, cancel_stage
    ):
        entered = asyncio.Event()
        blocked = asyncio.Event()

        async def wait_for_cancel(*args):
            entered.set()
            await blocked.wait()

        http_response = AsyncMock()
        http_response.status = 200
        http_response.headers = {"Content-Type": "application/json"}
        http_response.json.return_value = TestOpenAIHttpClient().dummy_response().model_dump()
        http_response.__aenter__.return_value = http_response
        http_response.__aexit__.return_value = False
        waiting_method = {
            "headers": http_response.__aenter__,
            "body": http_response.json,
            "exit": http_response.__aexit__,
        }[cancel_stage]
        waiting_method.side_effect = wait_for_cancel
        mock_session.post.return_value = http_response
        pending = asyncio.create_task(client.send_request(completion_request, req_id=42))
        try:
            await asyncio.wait_for(entered.wait(), timeout=1)
        finally:
            pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending

        mock_session.post.assert_called_once()
        assert http_response.__aexit__.await_count == int(cancel_stage != "headers")
        mock_router.finish_request.assert_awaited_once_with(
            completion_request, mock_session, success=False, req_id=42
        )
        client._metrics_collector.error_requests.inc.assert_called_once_with()
        client._metrics_collector.completed_requests.inc.assert_called_once_with()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("error_type", [aiohttp.ClientOSError, RuntimeError])
    async def test_non_stream_context_exit_error_finishes_once(
        self, client, completion_request, mock_session, mock_router, error_type
    ):
        client._max_retries = 0
        http_response = AsyncMock()
        http_response.status = 200
        http_response.headers = {"Content-Type": "application/json"}
        http_response.json.return_value = TestOpenAIHttpClient().dummy_response().model_dump()
        http_response.__aenter__.return_value = http_response
        http_response.__aexit__.side_effect = error_type("closing HTTP response failed")
        mock_session.post.return_value = http_response

        with pytest.raises(error_type):
            await client.send_request(completion_request, req_id=42)

        mock_session.post.assert_called_once()
        http_response.__aexit__.assert_awaited_once()
        mock_router.finish_request.assert_awaited_once_with(
            completion_request, mock_session, success=False, req_id=42
        )
        client._metrics_collector.error_requests.inc.assert_called_once_with()
        client._metrics_collector.completed_requests.inc.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_non_stream_hook_error_closes_http_response(
        self, client, completion_request, mock_session, mock_router
    ):
        http_response = AsyncMock()
        http_response.status = 200
        http_response.headers = {"Content-Type": "application/json"}
        http_response.json.return_value = TestOpenAIHttpClient().dummy_response().model_dump()
        http_response.__aenter__.return_value = http_response
        http_response.__aexit__.return_value = False
        mock_session.post.return_value = http_response
        hooks = MagicMock(spec=ResponseHooks)
        hooks.on_ctx_resp.side_effect = RuntimeError("response hook failed")

        with pytest.raises(RuntimeError, match="response hook failed"):
            await client.send_request(completion_request, hooks=hooks, req_id=42)

        http_response.__aexit__.assert_awaited_once()
        mock_router.finish_request.assert_awaited_once_with(
            completion_request, mock_session, success=False, req_id=42
        )
        client._metrics_collector.error_requests.inc.assert_called_once_with()
        client._metrics_collector.completed_requests.inc.assert_called_once_with()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "trailer_bytes", [0, 10, None], ids=["no-trailer", "partial-marker", "complete-trailer"]
    )
    @pytest.mark.parametrize("error_type", [aiohttp.ClientPayloadError, asyncio.TimeoutError])
    async def test_upstream_break_in_metrics_trailer_still_forwards_done(
        self,
        client,
        streaming_completion_request,
        mock_session,
        mock_router,
        trailer_bytes,
        error_type,
    ):
        # [DONE] is held back until the trailer is read. If the upstream breaks while
        # the trailer is arriving, the request is complete and the client still needs [DONE].
        client._request_perf_metrics = True
        token = b'data: "first"\n\n'
        done = b"data: [DONE]\n\n"
        trailer = (
            f'event: {SSE_METRICS_EVENT}\ndata: {{"Server-Timing":"server_ttft;dur=1.0"}}\n\n'
        ).encode()
        trailer_chunk = trailer if trailer_bytes is None else trailer[:trailer_bytes]

        async def chunks():
            yield token + done + trailer_chunk
            raise error_type("connection closed in trailer")

        mock_session.post.return_value = self._response(chunks)
        hooks = MagicMock(spec=ResponseHooks)
        response = await client.send_request(streaming_completion_request, hooks=hooks, req_id=42)

        assert b"".join([chunk async for chunk in response]) == token + done
        if trailer_bytes is None:
            hooks.on_perf_metrics.assert_called_once()
        else:
            hooks.on_perf_metrics.assert_not_called()
        hooks.on_resp_done.assert_called_once_with(
            "localhost:8000", streaming_completion_request, None
        )
        client._metrics_collector.complete_latency_seconds.observe.assert_called_once()
        mock_router.finish_request.assert_awaited_once_with(
            streaming_completion_request, mock_session, success=True, req_id=42
        )


class TestRemoteTailHandoffRetry:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize(
        "role,request_type,schedule_style,remote_tail_start,bounded_replay",
        [
            (ServerRole.GENERATION, "generation_only", None, 0, False),
            (ServerRole.GENERATION, "generation_only", DisaggScheduleStyle.CONTEXT_FIRST, 8, False),
            (
                ServerRole.GENERATION,
                "generation_only",
                DisaggScheduleStyle.GENERATION_FIRST,
                None,
                True,
            ),
            (ServerRole.CONTEXT, "context_only", DisaggScheduleStyle.GENERATION_FIRST, None, True),
            (ServerRole.CONTEXT, "context_only", 1, None, True),
        ],
    )
    @pytest.mark.parametrize(
        "error_type", [aiohttp.ClientOSError, aiohttp.ServerDisconnectedError, ConnectionResetError]
    )
    async def test_remote_tail_handoff_does_not_retry_or_change_id(
        self,
        openai_client,
        mock_session,
        mock_router,
        stream,
        role,
        request_type,
        schedule_style,
        remote_tail_start,
        bounded_replay,
        error_type,
    ):
        openai_client._role = role
        openai_client._bounded_replay_on_generation = bounded_replay
        openai_client._metrics_collector = MagicMock()
        openai_client._disagg_id_generator = AsyncMock(return_value=999)
        mock_session.post.side_effect = (
            error_type(errno.ECONNRESET, "Connection reset by peer")
            if issubclass(error_type, OSError)
            else error_type("connection failed")
        )
        request = CompletionRequest(
            model="m",
            prompt="hi",
            stream=stream,
            disaggregated_params=DisaggregatedParams(
                request_type=request_type,
                disagg_request_id=123,
                schedule_style=schedule_style,
                remote_tail_start=remote_tail_start,
            ),
        )
        hooks = MagicMock(spec=ResponseHooks)
        with pytest.raises(error_type):
            response = await openai_client.send_request(request, hooks=hooks, req_id=42)
            if stream:
                _ = [chunk async for chunk in response]

        mock_session.post.assert_called_once()
        openai_client._disagg_id_generator.assert_not_awaited()
        assert request.disaggregated_params.disagg_request_id == 123
        hooks.on_disagg_request_id.assert_not_called()
        openai_client._metrics_collector.retry_requests.inc.assert_not_called()
        openai_client._metrics_collector.error_requests.inc.assert_called_once_with()
        openai_client._metrics_collector.completed_requests.inc.assert_called_once_with()
        mock_router.finish_request.assert_awaited_once_with(
            request, mock_session, success=False, req_id=42
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "role,request_type,schedule_style,bounded_replay",
        [
            (ServerRole.GENERATION, None, None, True),
            (ServerRole.CONTEXT, "context_only", DisaggScheduleStyle.GENERATION_FIRST, False),
            (ServerRole.CONTEXT, "context_only", DisaggScheduleStyle.CONTEXT_FIRST, True),
        ],
    )
    @pytest.mark.parametrize("error_type", [aiohttp.ClientError, aiohttp.ServerDisconnectedError])
    async def test_other_requests_retain_retry(
        self,
        openai_client,
        completion_request,
        mock_session,
        mock_router,
        role,
        request_type,
        schedule_style,
        bounded_replay,
        error_type,
    ):
        openai_client._role = role
        openai_client._bounded_replay_on_generation = bounded_replay
        openai_client._retry_interval_sec = 0
        # Transient TCP failures retain their budget even without normal retries.
        openai_client._max_retries = 0 if error_type is aiohttp.ServerDisconnectedError else 2
        openai_client._disagg_id_generator = AsyncMock(return_value=999)
        completion_request.disaggregated_params = (
            DisaggregatedParams(
                request_type=request_type, disagg_request_id=123, schedule_style=schedule_style
            )
            if request_type is not None
            else None
        )
        response_body = TestOpenAIHttpClient().dummy_response()
        http_response = AsyncMock()
        http_response.status = 200
        http_response.headers = {"Content-Type": "application/json"}
        http_response.json.return_value = response_body.model_dump()
        http_response.__aenter__.return_value = http_response
        http_response.__aexit__.return_value = False
        mock_session.post.side_effect = [error_type("connection failed"), http_response]
        hooks = MagicMock(spec=ResponseHooks)

        response = await openai_client.send_request(completion_request, hooks=hooks, req_id=42)

        assert response.model_dump() == response_body.model_dump()
        assert mock_session.post.call_count == 2
        if request_type is not None:
            assert completion_request.disaggregated_params.disagg_request_id == 999
            openai_client._disagg_id_generator.assert_awaited_once_with()
            hooks.on_disagg_request_id.assert_called_once_with(999)
        else:
            openai_client._disagg_id_generator.assert_not_awaited()
            hooks.on_disagg_request_id.assert_not_called()
        mock_router.finish_request.assert_awaited_once_with(
            completion_request, mock_session, success=True, req_id=42
        )


class TestCtxFrontendAffinity:
    """frontend_affinity=(K, S) picks a CTX frontend port per conversation."""

    @staticmethod
    def _client(mock_router, mock_session, affinity, role=ServerRole.CONTEXT):
        _reset_prometheus_registry()
        return OpenAIHttpClient(
            router=mock_router, role=role, session=mock_session, frontend_affinity=affinity
        )

    @staticmethod
    def _request(conversation_id):
        conversation_params = (
            None if conversation_id is None else ConversationParams(conversation_id=conversation_id)
        )
        return CompletionRequest(
            model="test-model", prompt="Hello", conversation_params=conversation_params
        )

    @pytest.mark.parametrize("server", ["localhost:8000", "[::1]:8000"])
    @pytest.mark.parametrize(
        "affinity,role,conversation_id",
        [
            ((4, 100), ServerRole.CONTEXT, "conv-a"),
            ((4, 100), ServerRole.CONTEXT, "conv-e"),
            (None, ServerRole.CONTEXT, "conv-a"),
            ((4, 100), ServerRole.GENERATION, "conv-a"),
            ((4, 100), ServerRole.CONTEXT, None),
        ],
    )
    def test_frontend_port(
        self, mock_router, mock_session, server, affinity, role, conversation_id
    ):
        client = self._client(mock_router, mock_session, affinity, role)
        expected = server
        if affinity is not None and role == ServerRole.CONTEXT and conversation_id is not None:
            frontend = zlib.crc32(conversation_id.encode()) % 4
            expected = f"{server.rpartition(':')[0]}:{8000 + 100 * (frontend + 1)}"
        assert client._url_server(server, self._request(conversation_id)) == expected

    @pytest.mark.asyncio
    async def test_send_request_posts_to_frontend_port(self, mock_router, mock_session):
        client = self._client(mock_router, mock_session, (8, 10))
        response_body = TestOpenAIHttpClient().dummy_response()
        http_response = AsyncMock()
        http_response.status = 200
        http_response.headers = {"Content-Type": "application/json"}
        http_response.json = AsyncMock(return_value=response_body.model_dump())
        http_response.__aenter__ = AsyncMock(return_value=http_response)
        http_response.__aexit__ = AsyncMock()
        mock_session.post.return_value = http_response
        request = self._request("conv-a")
        hooks = MagicMock(spec=ResponseHooks)

        await client.send_request(request, hooks=hooks)

        frontend = zlib.crc32(b"conv-a") % 8
        url = mock_session.post.call_args[0][0]
        assert url.startswith(f"http://localhost:{8000 + 10 * (frontend + 1)}/")
        # Router bookkeeping keeps the routed server's shared address.
        hooks.on_ctx_resp.assert_called_once()
        server, relayed = hooks.on_ctx_resp.call_args.args
        assert server == "localhost:8000"
        assert relayed.model_dump() == response_body.model_dump()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("server", [None, "http://localhost:8000"], ids=["bare", "scheme"])
    async def test_refused_frontend_port_falls_back_to_shared_port(
        self, mock_router, mock_session, server
    ):
        _reset_prometheus_registry()
        client = OpenAIHttpClient(
            router=mock_router,
            role=ServerRole.CONTEXT,
            max_retries=0,
            session=mock_session,
            frontend_affinity=(8, 10),
        )
        response_body = TestOpenAIHttpClient().dummy_response()
        http_response = AsyncMock()
        http_response.status = 200
        http_response.headers = {"Content-Type": "application/json"}
        http_response.json = AsyncMock(return_value=response_body.model_dump())
        http_response.__aenter__ = AsyncMock(return_value=http_response)
        http_response.__aexit__ = AsyncMock()
        refused = aiohttp.ClientConnectorError(Mock(), OSError(111, "Connection refused"))
        mock_session.post.side_effect = [refused] + [http_response] * 3
        affinity_port = 8000 + 10 * (zlib.crc32(b"conv-a") % 8 + 1)
        now = 100.0

        def ports():
            return [
                int(call.args[0].split("/")[2].rpartition(":")[2])
                for call in mock_session.post.call_args_list
            ]

        with patch(
            "tensorrt_llm.serve.openai_client.get_steady_clock_now_in_seconds",
            side_effect=lambda: now,
        ):
            # The refused attempt is not a retry: it succeeds with max_retries=0.
            await client.send_request(self._request("conv-a"), server=server)
            assert ports() == [affinity_port, 8000]
            mock_router.renew_request.assert_not_called()
            # Later turns of the conversation skip the refused port for a while ...
            now += 1.0
            await client.send_request(self._request("conv-a"), server=server)
            assert ports()[2:] == [8000]
            # ... and try it again once that window has passed.
            now += 60.0
            await client.send_request(self._request("conv-a"), server=server)
            assert ports()[3:] == [affinity_port]

    @pytest.mark.asyncio
    async def test_refused_shared_port_is_not_retried_elsewhere(self, mock_router, mock_session):
        """Without a conversation id the request already uses the shared port."""
        _reset_prometheus_registry()
        client = OpenAIHttpClient(
            router=mock_router,
            role=ServerRole.CONTEXT,
            max_retries=0,
            session=mock_session,
            frontend_affinity=(8, 10),
        )
        refused = aiohttp.ClientConnectorError(Mock(), OSError(111, "Connection refused"))
        mock_session.post.side_effect = [refused]

        with pytest.raises(aiohttp.ClientConnectorError):
            await client.send_request(self._request(None))
        assert mock_session.post.call_count == 1

    @pytest.mark.parametrize(
        "server, expected",
        [
            ("localhost:8000/", "localhost:8100"),
            ("http://localhost:8000", "http://localhost:8100"),
            ("http://localhost:8000/", "http://localhost:8100"),
            ("https://localhost:8000/", "https://localhost:8100"),
        ],
    )
    def test_frontend_port_for_scheme_and_trailing_slash_entries(
        self, mock_router, mock_session, server, expected
    ):
        # crc32(b"conv-a") % 4 == 0 picks the first frontend: port 8000 + 100.
        client = self._client(mock_router, mock_session, (4, 100))
        assert client._url_server(server, self._request("conv-a")) == expected


class TestGenerationLegRetry:
    """A generation leg is retried only while it cannot have reached the server.

    The generation leg names the context server's KV-cache send session through
    ``disagg_request_id``. Once the generation server may have accepted it, the
    KV cache went to that attempt (or was released after a failed transfer), so
    a second post would reuse the id of a request the worker may still hold, or
    wait for KV cache that is never sent. Only a failure to connect, or a
    connection that closed before the whole request was written, is retried. A
    server-side close before the response (``ServerDisconnectedError``) and a
    connection reset (``ClientOSError``) can follow a request the server already
    read; TestGenerationLegRetryOverTransport shows them against a real server.
    """

    _ORIGINAL_ID = 4242

    def _make_client(self, session, server="localhost:8000", max_retries=1):
        _reset_prometheus_registry()
        router = AsyncMock(spec=Router)
        router.servers = [server]
        router.get_next_server = AsyncMock(return_value=(server, None))
        router.finish_request = AsyncMock()
        client = OpenAIHttpClient(
            router=router,
            role=ServerRole.GENERATION,
            timeout_secs=10,
            max_retries=max_retries,
            retry_interval_sec=0,
            session=session,
            disagg_id_generator=AsyncMock(return_value=9000),
        )
        return client, router

    def _make_request(self, stream: bool, kind: str = "completion"):
        disaggregated_params = DisaggregatedParams(
            request_type="generation_only",
            first_gen_tokens=[7],
            ctx_request_id=self._ORIGINAL_ID,
            disagg_request_id=self._ORIGINAL_ID,
        )
        if kind == "chat":
            return ChatCompletionRequest(
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                stream=stream,
                disaggregated_params=disaggregated_params,
            )
        if kind == "responses":
            return ResponsesRequest(
                model="m", input="hi", stream=stream, disaggregated_params=disaggregated_params
            )
        assert kind == "completion"
        return CompletionRequest(
            model="m", prompt=[1, 2, 3], stream=stream, disaggregated_params=disaggregated_params
        )

    @staticmethod
    def _mock_stream(iter_any):
        r = AsyncMock()
        r.status = 200
        r.headers = {"Content-Type": "text/event-stream"}
        r.content = AsyncMock()
        r.content.iter_any = iter_any
        r.__aenter__ = AsyncMock(return_value=r)
        r.__aexit__ = AsyncMock(return_value=False)
        return r

    def _mock_truncated_stream(self):
        """A 200 event stream that is cut before its first chunk."""

        async def iter_any():
            raise aiohttp.ClientPayloadError("Response payload is not completed")
            yield b""  # pragma: no cover - makes this an async generator

        return self._mock_stream(iter_any)

    def _mock_ok_stream(self):
        async def iter_any():
            yield b'data: "ok"\n\n'

        return self._mock_stream(iter_any)

    @pytest.mark.asyncio
    async def test_truncated_stream_is_not_retried(self):
        """The generation server failed the request after sending its headers."""
        session = AsyncMock(spec=aiohttp.ClientSession)
        session.post.side_effect = [self._mock_truncated_stream(), self._mock_ok_stream()]
        client, router = self._make_client(session)
        req = self._make_request(stream=True)

        generator = await client.send_request(req)
        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(aiohttp.ClientPayloadError):
                async for _ in generator:
                    pass

        assert session.post.call_count == 1
        assert req.disaggregated_params.disagg_request_id == self._ORIGINAL_ID
        assert router.finish_request.await_args.kwargs["success"] is False

    @pytest.mark.asyncio
    async def test_http_error_status_is_not_retried(self):
        session = AsyncMock(spec=aiohttp.ClientSession)
        r = AsyncMock()
        r.status = 500
        r.reason = "Internal Server Error"
        r.headers = {"Content-Type": "application/json"}
        r.text = AsyncMock(return_value="Error in kv cache transfer for generation requests")
        r.__aenter__ = AsyncMock(return_value=r)
        r.__aexit__ = AsyncMock(return_value=False)
        session.post.return_value = r
        client, _ = self._make_client(session)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(aiohttp.ClientResponseError):
                await client.send_request(self._make_request(stream=False))

        assert session.post.call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            asyncio.TimeoutError(),
            aiohttp.ServerTimeoutError("Timeout on reading data from socket"),
            aiohttp.ServerDisconnectedError(),
            aiohttp.ClientOSError(errno.ECONNRESET, "Connection reset by peer"),
            aiohttp.ClientConnectionError("Connection closed"),
            aiohttp.ClientPayloadError("Response payload is not completed"),
        ],
        ids=[
            "timeout",
            "server_timeout",
            "server_disconnected",
            "connection_reset",
            "connection_error",
            "payload_error",
        ],
    )
    async def test_possibly_delivered_request_is_not_retried(self, error):
        session = AsyncMock(spec=aiohttp.ClientSession)
        session.post.side_effect = error
        client, _ = self._make_client(session)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(type(error)):
                await client.send_request(self._make_request(stream=False))

        assert session.post.call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            aiohttp.ClientConnectorError(Mock(), OSError(111, "Connection refused")),
            # Raised while the request is being written; a ConnectionResetError.
            aiohttp.ClientConnectionResetError("Cannot write to closing transport"),
        ],
        ids=["connect", "write_to_closing_transport"],
    )
    async def test_undelivered_request_is_retried_with_same_id(self, error):
        session = AsyncMock(spec=aiohttp.ClientSession)
        session.post.side_effect = [error, self._mock_ok_stream()]
        client, router = self._make_client(session)
        req = self._make_request(stream=True)
        hooks = MagicMock(spec=ResponseHooks)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            generator = await client.send_request(req, hooks=hooks)
            chunks = [chunk async for chunk in generator]

        assert chunks == [b'data: "ok"\n\n']
        assert session.post.call_count == 2
        bodies = [
            msgspec.msgpack.decode(call.kwargs["data"]) for call in session.post.call_args_list
        ]
        assert [body["disaggregated_params"]["disagg_request_id"] for body in bodies] == [
            self._ORIGINAL_ID,
            self._ORIGINAL_ID,
        ]
        client._disagg_id_generator.assert_not_awaited()
        hooks.on_disagg_request_id.assert_not_called()
        assert router.finish_request.await_args.kwargs["success"] is True

    @pytest.mark.asyncio
    async def test_undelivered_request_keeps_transient_tcp_budget(self):
        """A reset while writing is retried under the transient budget, not max_retries."""
        session = AsyncMock(spec=aiohttp.ClientSession)
        session.post.side_effect = [
            ConnectionResetError(),
            ConnectionResetError(),
            self._mock_ok_stream(),
        ]
        client, _ = self._make_client(session, max_retries=0)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            generator = await client.send_request(self._make_request(stream=True))
            chunks = [chunk async for chunk in generator]

        assert chunks == [b'data: "ok"\n\n']
        bodies = [
            msgspec.msgpack.decode(call.kwargs["data"]) for call in session.post.call_args_list
        ]
        assert [body["disaggregated_params"]["disagg_request_id"] for body in bodies] == [
            self._ORIGINAL_ID
        ] * 3
        client._disagg_id_generator.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_no_retry_env_wins_for_undelivered_request(self, monkeypatch):
        # The client reads the flag when it is constructed.
        monkeypatch.setenv("TRTLLM_DISAGG_NO_RETRY", "1")
        session = AsyncMock(spec=aiohttp.ClientSession)
        session.post.side_effect = ConnectionResetError()
        client, _ = self._make_client(session, max_retries=5)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(ConnectionResetError):
                await client.send_request(self._make_request(stream=False))

        assert session.post.call_count == 1


async def _read_http_request(reader: asyncio.StreamReader) -> bytes:
    head = await reader.readuntil(b"\r\n\r\n")
    for line in head.split(b"\r\n"):
        if line.lower().startswith(b"content-length:"):
            return await reader.readexactly(int(line.split(b":", 1)[1]))
    raise AssertionError("request without Content-Length")


def _reset(writer: asyncio.StreamWriter) -> None:
    sock = writer.get_extra_info("socket")
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    writer.transport.abort()


class TestGenerationLegRetryOverTransport:
    """The generation-leg retry policy against a local server.

    With aiohttp 3.13 a refused connection raises ``ClientConnectorError``, so
    the request was never delivered and is retried. Once the connection is
    open, a server that closes or resets it without responding surfaces as
    ``ClientOSError`` (ECONNRESET) or ``ServerDisconnectedError`` whether or not
    it read the request first, so none of those is re-posted.
    """

    _ORIGINAL_ID = TestGenerationLegRetry._ORIGINAL_ID
    _make_client = TestGenerationLegRetry._make_client
    _make_request = TestGenerationLegRetry._make_request

    @staticmethod
    def _free_port() -> int:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    @pytest.mark.asyncio
    async def test_refused_connection_is_retried_with_same_id(self):
        port = self._free_port()
        bodies = []
        servers = []

        async def respond(reader, writer):
            bodies.append(msgspec.msgpack.decode(await _read_http_request(reader)))
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b'Connection: close\r\n\r\ndata: "ok"\n\n'
            )
            await writer.drain()
            writer.close()

        async def start_server(*args, **kwargs):
            # Nothing listens on the port until the first attempt was refused.
            if not servers:
                servers.append(await asyncio.start_server(respond, "127.0.0.1", port))

        async with aiohttp.ClientSession() as session:
            client, router = self._make_client(session, server=f"127.0.0.1:{port}")
            router.renew_request.side_effect = start_server
            try:
                generator = await client.send_request(self._make_request(stream=True))
                chunks = b"".join([chunk async for chunk in generator])
            finally:
                for server in servers:
                    server.close()

        assert b'data: "ok"' in chunks
        assert [body["disaggregated_params"]["disagg_request_id"] for body in bodies] == [
            self._ORIGINAL_ID
        ]
        client._disagg_id_generator.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("reads_request", "abort"),
        [(False, False), (False, True), (True, False), (True, True)],
        ids=["close_before_read", "reset_before_read", "close_after_read", "reset_after_read"],
    )
    async def test_open_connection_closed_without_response_is_not_reposted(
        self, reads_request, abort
    ):
        connections = []
        complete_requests = []

        async def close_without_response(reader, writer):
            connections.append(True)
            if reads_request:
                complete_requests.append(await _read_http_request(reader))
            if abort:
                _reset(writer)
            else:
                writer.close()

        server = await asyncio.start_server(close_without_response, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                client, router = self._make_client(session, server=f"127.0.0.1:{port}")
                with pytest.raises((aiohttp.ClientOSError, aiohttp.ServerDisconnectedError)):
                    await client.send_request(self._make_request(stream=False))
        finally:
            server.close()

        assert len(connections) == 1
        assert len(complete_requests) == int(reads_request)
        assert router.finish_request.await_args.kwargs["success"] is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kind", ["completion", "chat", "responses"])
    async def test_stream_failed_after_headers_is_not_reposted(self, kind):
        """The generation server failed the KV transfer after its response headers.

        uvicorn sends the 200 headers, then closes the connection when the stream
        generator raises "Error in kv cache transfer for generation requests". No
        context server holds KV cache for a re-post, so the request fails.
        """
        bodies = []

        async def fail_after_headers(reader, writer):
            bodies.append(msgspec.msgpack.decode(await _read_http_request(reader)))
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
            )
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(fail_after_headers, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        request = self._make_request(stream=True, kind=kind)
        try:
            async with aiohttp.ClientSession() as session:
                client, router = self._make_client(session, server=f"127.0.0.1:{port}")
                generator = await client.send_request(request)

                async def consume():
                    return [chunk async for chunk in generator]

                with pytest.raises(aiohttp.ClientPayloadError):
                    await asyncio.wait_for(consume(), timeout=10)
        finally:
            server.close()
            await server.wait_closed()

        assert [body["disaggregated_params"]["disagg_request_id"] for body in bodies] == [
            self._ORIGINAL_ID
        ]
        assert request.disaggregated_params.disagg_request_id == self._ORIGINAL_ID
        client._disagg_id_generator.assert_not_awaited()
        assert router.finish_request.await_args.kwargs["success"] is False
