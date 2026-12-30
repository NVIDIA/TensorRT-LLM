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

# yapf: disable
import asyncio
import errno
import json
import time
import traceback
from abc import ABC, abstractmethod
from contextlib import AbstractAsyncContextManager, aclosing
from types import TracebackType
from typing import (
    Any,
    AsyncGenerator,
    Awaitable,
    Callable,
    List,
    Optional,
    Protocol,
    Tuple,
    Type,
    TypeVar,
)
from urllib.parse import urlsplit

import aiohttp
import msgspec
from pydantic import BaseModel, ConfigDict

from tensorrt_llm._utils import AdjustedSteadyClock
from tensorrt_llm.disaggregated_params import DisaggScheduleStyle
from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.logger import logger
from tensorrt_llm.serve import envs
from tensorrt_llm.serve.conversation_id import get_request_conversation_id
from tensorrt_llm.serve.disagg_auth import (
    build_context_cancellation_headers,
    build_internal_disagg_auth_headers,
    build_subagent_affinity_headers,
    context_cancellation_reservation_payload,
    context_cancellation_submission_payload,
    request_requires_internal_disagg_auth,
    sanitize_opaque_state_text,
)
from tensorrt_llm.serve.multi_frontend import frontend_of_conversation
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionRequest,
    CompletionResponse,
    ResponsesRequest,
    ResponsesResponse,
    UCompletionRequest,
    UCompletionResponse,
)
from tensorrt_llm.serve.perf_metrics import (
    _PERF_METRICS_HEADER_BUDGET_BYTES,
    CTX_CHUNK_METRICS_HEADER,
    ENGINE_CLOCK_SYNC_HEADER,
    RETURN_METRICS_HEADER,
    SERVER_TIMING_HEADER,
    SSE_METRICS_EVENT,
    START_END_TIME_HEADER,
    STEP_METRICS_HEADER,
    ClientMetricsCollector,
    build_metrics_record_from_headers,
    clock_sync_from_headers,
)
from tensorrt_llm.serve.responses_utils import (
    ResponseHooks,
    UCompletionResponseOrGenerator,
    get_steady_clock_now_in_seconds,
)
from tensorrt_llm.serve.router import ReservationNotFoundError, Router, UnreservedGenerationServer

# yapf: enable

# The forwarded orchestrator->worker request body is encoded as msgspec
# msgpack and flagged with the X-TRTLLM-Msgpack header.
_msgpack_encoder = msgspec.msgpack.Encoder()
MSGPACK_HEADERS = {"Content-Type": "application/json", "X-TRTLLM-Msgpack": "1"}
_SSE_DONE_EVENT = b"data: [DONE]\n\n"


# A whole [DONE] event, one that starts a line.
_SSE_DONE_TAIL = b"\n" + _SSE_DONE_EVENT


# A Responses stream opens with these events before the model emits anything.
_RESPONSES_OPENING_EVENTS = frozenset((b"response.created", b"response.in_progress"))


# The Responses statuses of a completed turn: incomplete is a token-limit stop.
_COMPLETED_RESPONSES_STATUSES = frozenset(("completed", "incomplete"))


class _TurnEndScan:
    """How a stream's turn ended, for a router that sizes turns.

    `status` is "error" once an in-band error event starts, which a chat or completions worker sends
    before [DONE]. For a Responses stream it is the status in the terminal event's payload, once the
    whole event has passed; a cancelled response also ends in `response.completed`. Only frames that
    start at a frame boundary count.
    """

    # JSON payloads escape newlines, so these match only at a frame boundary.
    _ERROR_START = b'\n\ndata: {"error": '
    _STARTS = (
        _ERROR_START,
        *(
            f"\n\nevent: response.{kind}\n".encode()
            for kind in ("completed", "incomplete", "failed")
        ),
    )
    _END = b"\n\n"
    _START_TAIL = max(len(start) for start in _STARTS) - 1

    def __init__(self) -> None:
        # The stream start counts as a frame boundary.
        self._tail = b"\n\n"
        # The terminal event once it has started, from its event line's newline on.
        self._frame: Optional[bytes] = None
        self.status: Optional[str] = None

    def feed(self, chunk: bytes) -> None:
        if self.status is not None:
            return
        if self._frame is None:
            text = self._tail + chunk
            found = [(at, start) for start in self._STARTS if (at := text.find(start)) >= 0]
            if not found:
                self._tail = text[-self._START_TAIL :]
                return
            at, start = min(found)
            if start == self._ERROR_START:
                self.status = "error"
                return
            # The event line's newline can open the closing blank line.
            self._frame = text[at + len(start) - 1 :]
        else:
            self._frame += chunk
        end = self._frame.find(self._END)
        if end >= 0:
            self.status = _terminal_status(self._frame[:end])


def _terminal_status(frame: bytes) -> str:
    """The response status in a Responses terminal event's data, or "" if it has none."""
    data = b"".join(
        line[len(b"data: ") :] for line in frame.split(b"\n") if line.startswith(b"data: ")
    )
    try:
        event = json.loads(data)
    except ValueError:
        return ""
    response = event.get("response") if isinstance(event, dict) else None
    status = response.get("status") if isinstance(response, dict) else None
    return status if isinstance(status, str) else ""


def _has_responses_output_event(chunk: bytes) -> bool:
    """Whether an SSE chunk of a Responses stream carries an event past its opening."""
    return any(
        line.startswith(b"event: ")
        and line[len(b"event: ") :].strip() not in _RESPONSES_OPENING_EVENTS
        for line in chunk.split(b"\n")
    )


# post_json's request and response are ordinary pydantic models, but not the
# UCompletion* union: it carries auxiliary payloads such as count-tokens. The
# protocol names the one method actually called, and the TypeVar ties the
# returned object to the type the caller asked for, so a mismatch is a type
# error rather than an Any that silently propagates.
class _SerializableRequest(Protocol):
    def model_dump(
        self, *, mode: str = ..., exclude_unset: bool = ..., by_alias: bool = ...
    ) -> dict: ...


def _encode_request_body(request: _SerializableRequest) -> bytes:
    """Encode a request forwarded to a worker.

    Fields go out under their wire names, e.g. ``schema``, which the model
    holds as ``schema_``.
    """
    return _msgpack_encoder.encode(
        request.model_dump(mode="json", exclude_unset=True, by_alias=True)
    )


_ResponseT = TypeVar("_ResponseT", bound=BaseModel)


def _metrics_phase(role: ServerRole) -> str:
    return "ctx" if role is ServerRole.CONTEXT else "gen"


# Failures that leave a generation leg undelivered: the connection could not be
# opened (ClientConnectorError), or the connection closed before the whole
# request was written (aiohttp's ClientConnectionResetError, a
# ConnectionResetError). Any other failure may happen after the generation
# server accepted the request. Once the connection is open, a server-side close
# or reset before the response surfaces as ServerDisconnectedError or as
# ClientOSError (ECONNRESET) whether or not the server read the request first.
_GENERATION_LEG_RETRYABLE_ERRORS = (
    aiohttp.ClientConnectorError,
    ConnectionResetError,
)

# How long a context frontend affinity port that refused a connection is
# bypassed in favor of the server's shared port.
_REFUSED_AFFINITY_PORT_BYPASS_SECS = 10.0


# The disagg server is a transparent relay: worker responses come from the
# same trusted codebase, and a deployment may attach extra top-level fields to
# them (orchestrator-side telemetry, token transports, ...). Validate the known
# schema but keep unknown fields -- the protocol models are extra="forbid", so
# validating worker output with them either 500s the request or silently strips
# whatever the deployment attached. Strictness belongs at the request boundary,
# not on the relay of our own workers' output.
class RelayedCompletionResponse(CompletionResponse):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class RelayedChatCompletionResponse(ChatCompletionResponse):
    model_config = ConfigDict(extra="allow", populate_by_name=True)


def bind_worker_profile(request, info: dict) -> None:
    """Pin the assignment at selection, before a retry or a second placement."""
    profile = (info or {}).get("server_info", {}).get("worker_profiles")
    if profile:
        request._worker_profile = f"{profile['worker_id']}/{profile['profile_epoch']}"
    elif getattr(request, "_worker_profile", None) is not None:
        request._worker_profile = None


class OpenAIClient(ABC):
    async def reserve_context_cancellation(self, server: str, request_id: int) -> str:
        """Reserve one CTX submission identity on the selected worker."""
        raise NotImplementedError("Context cancellation requires the native HTTP client")

    async def cancel_context_cancellation(self, server: str, token: str) -> str:
        """Close a reservation or queue cancellation; never report physical retirement."""
        raise NotImplementedError("Context cancellation requires the native HTTP client")

    async def send_request(
        self,
        request: UCompletionRequest,
        server: Optional[str] = None,
        hooks: Optional[ResponseHooks] = None,
        req_id: Optional[int] = None,
    ) -> UCompletionResponseOrGenerator:
        if isinstance(request, CompletionRequest):
            return await self._send_request(
                "v1/completions", request, RelayedCompletionResponse, server, hooks, req_id
            )
        elif isinstance(request, ChatCompletionRequest):
            return await self._send_request(
                "v1/chat/completions",
                request,
                RelayedChatCompletionResponse,
                server,
                hooks,
                req_id,
            )
        elif isinstance(request, ResponsesRequest):
            return await self._send_request(
                "v1/responses", request, ResponsesResponse, server, hooks, req_id
            )
        else:
            raise ValueError(f"Invalid request type: {type(request)}")

    @abstractmethod
    async def _send_request(
        self,
        endpoint: str,
        request: UCompletionRequest,
        response_type: Type[UCompletionResponse],
        server: Optional[str] = None,
        hooks: Optional[ResponseHooks] = None,
        req_id: Optional[int] = None,
    ) -> UCompletionResponseOrGenerator:
        """Send a request to the server and return the response and the body generator.

        The request is finished (in routers) when the generator is exhausted or there is an error.
        """
        ...

    def start_reservation_renewal(
        self,
        request: UCompletionRequest,
        req_id: Optional[int],
        *,
        started_at: Optional[float] = None,
    ) -> Optional[asyncio.Task[None]]:
        """Start periodic reservation renewal for an already-placed request, if supported."""
        del request, req_id, started_at
        return None

    async def stop_reservation_renewal(
        self,
        req_id: Optional[int],
        renew_task: Optional[asyncio.Task[None]] = None,
    ) -> None:
        """Stop periodic reservation renewal started via ``start_reservation_renewal``."""
        del req_id, renew_task

    @abstractmethod
    async def check_ready(self) -> Tuple[List[str], List[str]]:
        """Return the list of ready servers and the list of unready servers."""
        ...

    @abstractmethod
    async def post_json(
        self,
        endpoint: str,
        request: _SerializableRequest,
        response_type: Type[_ResponseT],
        server: str,
    ) -> _ResponseT:
        """Post a non-streaming auxiliary request to a selected worker.

        Unlike _send_request this carries no disaggregation state and does not
        touch the router's in-flight accounting: it is for side endpoints such
        as token counting, which need a worker's tokenizer but no KV transfer.
        """
        ...

    @abstractmethod
    async def get_json(
        self,
        endpoint: str,
        response_type: Type[_ResponseT],
        server: str,
    ) -> _ResponseT:
        """GET a worker endpoint, outside routing state, like post_json."""
        ...

    async def shutdown(self) -> None: ...

    @abstractmethod
    async def _finish_request(
        self,
        request: UCompletionRequest,
        success: bool = True,
        req_id: Optional[int] = None,
        turn_completed: Optional[bool] = None,
    ) -> None:
        """Finish the request in the router.

        ``success`` lets the router distinguish completed vs failed requests
        (e.g. for routed-block tracking). `turn_completed`, given only to a
        router that sizes turns, overrides it for sizing.
        """
        ...


def _server_base_url(server: str) -> str:
    """Return the base URL of a router server entry, with or without a scheme."""
    if server.startswith(("http://", "https://")):
        return server.rstrip("/")
    return f"http://{server}".rstrip("/")


def _server_netloc(server_or_url: str) -> str:
    """Return host:port of a router server entry or of a URL built from one."""
    return urlsplit(_server_base_url(server_or_url)).netloc


async def _close_entered_request(
    request: AbstractAsyncContextManager[aiohttp.ClientResponse],
    response: aiohttp.ClientResponse,
) -> None:
    """Close a response obtained right as the caller was cancelled or timed out."""
    try:
        await request.__aexit__(asyncio.CancelledError, asyncio.CancelledError(), None)
    except Exception:
        close = getattr(response, "close", None)
        if callable(close):
            close()


async def _drain_task_preserving_caller_cancel(task: asyncio.Task[Any]) -> bool:
    """Wait for ``task`` to settle even across repeated caller cancellations.

    Uses ``gather(..., return_exceptions=True)`` under ``shield`` so ``task``'s own
    ``CancelledError`` is consumed as a result rather than mistaken for caller cancellation.
    Returns True if the caller task itself was cancelled while draining.
    """
    drain = asyncio.ensure_future(asyncio.gather(task, return_exceptions=True))
    caller_cancelled = False
    while not drain.done():
        try:
            await asyncio.shield(drain)
        except asyncio.CancelledError:
            caller_cancelled = True
    return caller_cancelled


async def _drain_enter_task(
    request: AbstractAsyncContextManager[aiohttp.ClientResponse],
    enter_task: asyncio.Task[aiohttp.ClientResponse],
) -> None:
    """Cancel ``enter_task`` and close any returned response even across repeated cancels."""
    if not enter_task.done():
        enter_task.cancel()
    caller_cancelled = await _drain_task_preserving_caller_cancel(enter_task)
    if not enter_task.cancelled() and enter_task.exception() is None:
        close_task = asyncio.create_task(_close_entered_request(request, enter_task.result()))
        if await _drain_task_preserving_caller_cancel(close_task):
            caller_cancelled = True
    if caller_cancelled:
        raise asyncio.CancelledError()


async def _enter_with_wait(
    request: AbstractAsyncContextManager[aiohttp.ClientResponse],
    timeout_secs: float,
) -> aiohttp.ClientResponse:
    """Python-3.10 fallback for bounding ``request.__aenter__()`` without swallowing cancel."""
    enter_task = asyncio.create_task(request.__aenter__())
    try:
        done, _ = await asyncio.wait({enter_task}, timeout=timeout_secs)
    except asyncio.CancelledError:
        await _drain_enter_task(request, enter_task)
        raise
    if not done:
        await _drain_enter_task(request, enter_task)
        raise asyncio.TimeoutError()
    return enter_task.result()


async def _enter_with_deadline(
    request: AbstractAsyncContextManager[aiohttp.ClientResponse],
    timeout_secs: Optional[float],
) -> aiohttp.ClientResponse:
    """Enter ``request`` within ``timeout_secs`` while preserving external cancellation.

    Uses ``asyncio.timeout`` directly in the caller task on Python 3.11+ (where
    ``Task.cancelling()`` separates timeout and caller cancellation), and falls
    back to ``asyncio.wait`` on Python 3.10 so neither headers arriving nor the
    deadline firing in the same turn can swallow caller cancellation.
    """
    if timeout_secs is None:
        return await request.__aenter__()
    if hasattr(asyncio, "timeout"):
        async with asyncio.timeout(timeout_secs):
            return await request.__aenter__()
    return await _enter_with_wait(request, timeout_secs)


# Local module bindings for monotonic time and async sleep so unit tests can
# inject a deterministic clock without altering the event loop's own timers.
_monotonic = time.monotonic
_async_sleep = asyncio.sleep


class _ResponseStartBound:
    """Wrap a worker request so that its response must start within a time limit.

    Entering the request covers connecting, sending the request and receiving
    the response headers, and only entering is bounded; exiting is delegated
    unchanged.
    """

    def __init__(
        self,
        request: AbstractAsyncContextManager[aiohttp.ClientResponse],
        timeout_secs: Optional[float],
    ) -> None:
        self._request = request
        self._timeout_secs = timeout_secs

    async def __aenter__(self) -> aiohttp.ClientResponse:
        return await _enter_with_deadline(self._request, self._timeout_secs)

    async def __aexit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> Optional[bool]:
        return await self._request.__aexit__(exc_type, exc, tb)


class OpenAIHttpClient(OpenAIClient):
    def __init__(
        self,
        router: Router,
        role: ServerRole,
        timeout_secs: int = 180,
        max_retries: int = 1,
        retry_interval_sec: int = 1,
        session: Optional[aiohttp.ClientSession] = None,
        disagg_id_generator: Optional[Callable[[], Awaitable[int]]] = None,
        request_perf_metrics: bool = False,
        internal_disagg_auth_key: Optional[str] = None,
        bounded_replay_on_generation: bool = False,
        frontend_affinity: Optional[Tuple[int, int]] = None,
    ):
        self._router = router
        self._role = role
        self._metrics_collector = ClientMetricsCollector(role)
        # A non-streamed response arrives whole, so timeout_secs bounds the whole
        # request. A streamed response lasts as long as the worker keeps
        # generating, so timeout_secs bounds its silence instead: the wait for the
        # response to start, which includes connecting and sending the request,
        # and every wait for data after that. A total bound would cut a long
        # generation that is still producing tokens.
        self._non_stream_timeout = aiohttp.ClientTimeout(total=timeout_secs)
        # Non-positive values disable every stream bound. A negative sock_read
        # value would otherwise schedule an immediate timeout in aiohttp.
        stream_timeout_secs = timeout_secs if timeout_secs > 0 else None
        self._stream_timeout = aiohttp.ClientTimeout(
            total=None, connect=stream_timeout_secs, sock_read=stream_timeout_secs
        )
        self._response_start_timeout_secs = stream_timeout_secs
        self._session = session or aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(
                limit=0,
                limit_per_host=0,
                force_close=False,
                # Set keepalive_timeout below the server-side keepalive timeout to avoid reusing stale connections.
                keepalive_timeout=1,
            ),
            timeout=aiohttp.ClientTimeout(total=timeout_secs),
            max_field_size=_PERF_METRICS_HEADER_BUDGET_BYTES,
        )
        self._no_retry = envs.TRTLLM_DISAGG_NO_RETRY
        self._max_retries = 0 if self._no_retry else max_retries
        if self._no_retry:
            logger.info(
                "Disaggregated HTTP retry is DISABLED by "
                f"TRTLLM_DISAGG_NO_RETRY=1 for role={role.name}"
            )
        self._retry_interval_sec = retry_interval_sec
        self._disagg_id_generator = disagg_id_generator
        self._request_perf_metrics = request_perf_metrics
        self._internal_disagg_auth_key = internal_disagg_auth_key
        self._bounded_replay_on_generation = bounded_replay_on_generation
        # (num_frontends, port_stride) of context servers whose frontend i also listens on
        # port + port_stride * (i + 1) (serve_frontend_affinity_port_stride).
        self._frontend_affinity = frontend_affinity if role == ServerRole.CONTEXT else None
        if self._frontend_affinity is not None:
            num_frontends, stride = self._frontend_affinity
            logger.info(
                "Context requests with a conversation id go to per-conversation "
                f"frontend ports ({num_frontends} frontends, port stride {stride})"
            )
        # Affinity host:port -> steady-clock time it last refused a connection.
        self._refused_affinity_ports: dict[str, float] = {}
        # Pre-started reservation renewal tasks keyed by req_id until adopted by send_request.
        self._pending_renewals: dict[int, asyncio.Task[None]] = {}
        # All live reservation renewal tasks (pending or adopted by active streams).
        self._active_renewals: set[asyncio.Task[None]] = set()
        self._closing = False

    def _url_server(self, server: str, request: UCompletionRequest) -> str:
        """Server entry to send a request routed to server to, with the scheme of server kept.

        With frontend affinity, a request carrying a conversation id goes to
        the affinity port of the frontend picked by crc32(conversation_id) % K;
        every orchestrator process picks the same frontend for a conversation.
        An affinity port that refused a connection is bypassed for
        _REFUSED_AFFINITY_PORT_BYPASS_SECS: its conversations use the shared
        port meanwhile.
        """
        if self._frontend_affinity is None:
            return server
        conversation_id = get_request_conversation_id(request)
        if not conversation_id:
            return server
        num_frontends, stride = self._frontend_affinity
        host, _, port = server.rstrip("/").rpartition(":")
        frontend = frontend_of_conversation(conversation_id, num_frontends)
        affinity_server = f"{host}:{int(port) + stride * (frontend + 1)}"
        refused_key = _server_netloc(affinity_server)
        refused_at = self._refused_affinity_ports.get(refused_key)
        if refused_at is not None:
            if get_steady_clock_now_in_seconds() - refused_at < _REFUSED_AFFINITY_PORT_BYPASS_SECS:
                return server
            del self._refused_affinity_ports[refused_key]
        return affinity_server

    def _get_request_headers(self, request: UCompletionRequest) -> dict[str, str]:
        headers = build_subagent_affinity_headers(
            self._internal_disagg_auth_key, request, self._role
        )
        assignment = getattr(request, "_worker_profile", None)
        if assignment:
            headers["x-trtllm-worker-profile"] = assignment
        if self._role == ServerRole.GENERATION and request_requires_internal_disagg_auth(request):
            headers.update(
                build_internal_disagg_auth_headers(self._internal_disagg_auth_key, request)
            )
        payload = context_cancellation_submission_payload(request)
        if payload is not None:
            if self._role != ServerRole.CONTEXT or not self._no_retry:
                raise ValueError("Context cancellation requires a no-retry context client")
            headers.update(
                build_context_cancellation_headers(
                    self._internal_disagg_auth_key, "submit", payload
                )
            )
        return headers

    async def _context_cancellation_control(
        self, server: str, action: str, payload: dict[str, str | int]
    ) -> dict:
        """Send one authenticated control message outside routing/load accounting.

        Args:
            server: Selected context worker's shared HTTP address.
            action: Reserve or cancel endpoint suffix.
            payload: Exact identity fields to authenticate and send.

        Returns:
            The worker's JSON control response, without interpreting retirement.
        """
        if self._role != ServerRole.CONTEXT or not self._no_retry:
            raise ValueError("Context cancellation requires a no-retry context client")
        headers = build_context_cancellation_headers(
            self._internal_disagg_auth_key, action, payload
        )
        url = f"{_server_base_url(server)}/internal/context-cancellation/{action}"
        async with self._session.post(
            url,
            json=payload,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=10),
            allow_redirects=False,
        ) as response:
            if response.status >= 300:
                raise aiohttp.ClientResponseError(
                    response.request_info,
                    response.history,
                    status=response.status,
                    message=f"Context cancellation {action} failed: {response.reason}",
                    headers=response.headers,
                )
            result = await response.json()
            if not isinstance(result, dict):
                raise ValueError("Context worker returned a non-object control response")
            return result

    async def reserve_context_cancellation(self, server: str, request_id: int) -> str:
        """Reserve an exact worker identity without admitting model work.

        Args:
            server: Already selected context worker, shared across its HTTP frontends.
            request_id: The request's context-first pairing identity.

        Returns:
            Opaque, single-use submission and cancellation token.
        """
        payload = context_cancellation_reservation_payload(request_id)
        # Redelivery addresses a lost control reply, never model submission.
        # Both attempts retain one signed identity and the original worker.
        deadline = asyncio.get_running_loop().time() + 10.0

        async def reserve_once() -> dict:
            return await asyncio.wait_for(
                self._context_cancellation_control(server, "reserve", payload),
                timeout=min(5.0, max(0.0, deadline - asyncio.get_running_loop().time())),
            )

        try:
            result = await reserve_once()
        except (
            aiohttp.ClientConnectionError,
            aiohttp.ClientPayloadError,
            asyncio.TimeoutError,
            aiohttp.ClientResponseError,
        ) as error:
            if isinstance(error, aiohttp.ClientResponseError) and error.status != 503:
                raise
            result = await reserve_once()
        token = result.get("token")
        if not isinstance(token, str) or not token:
            raise ValueError("Context worker returned no cancellation reservation")
        return token

    async def cancel_context_cancellation(self, server: str, token: str) -> str:
        """Submit idempotent cancellation without retrying a generation request.

        Args:
            server: Worker that issued the token.
            token: Opaque identity retained across context HTTP completion.

        Returns:
            ``not_submitted`` if pending admission was removed, otherwise ``queued``.
            Neither result reports physical quiescence.
        """
        result = await self._context_cancellation_control(server, "cancel", {"token": token})
        status = result.get("status")
        if status not in ("not_submitted", "queued"):
            raise ValueError("Context worker returned an invalid cancellation status")
        return status

    async def post_json(
        self,
        endpoint: str,
        request: _SerializableRequest,
        response_type: Type[_ResponseT],
        server: str,
    ) -> _ResponseT:
        url = f"{_server_base_url(server)}/{endpoint}"
        # A count-tokens body carries the whole conversation, so it is as large
        # as a chat body and encoding it costs the orchestrator's event loop the
        # same way -- hence the same msgpack transport as _send_request. The
        # worker decodes it because _MsgspecRoute is the app's route_class, so
        # it covers every route rather than just the completion ones.
        body = _encode_request_body(request)
        headers = dict(MSGPACK_HEADERS)
        async with self._session.post(url, data=body, headers=headers) as response:
            if response.status >= 400:
                error_body = await response.text()
                raise aiohttp.ClientResponseError(
                    response.request_info,
                    response.history,
                    status=response.status,
                    message=f"{response.reason}: {error_body[:2048]}",
                    headers=response.headers,
                )
            return response_type(**await response.json())

    async def get_json(
        self,
        endpoint: str,
        response_type: Type[_ResponseT],
        server: str,
    ) -> _ResponseT:
        url = f"{_server_base_url(server)}/{endpoint}"
        async with self._session.get(url) as response:
            if response.status >= 400:
                error_body = await response.text()
                raise aiohttp.ClientResponseError(
                    response.request_info,
                    response.history,
                    status=response.status,
                    message=f"{response.reason}: {error_body[:2048]}",
                    headers=response.headers,
                )
            return response_type(**await response.json())

    def _post(
        self,
        url: str,
        data: bytes,
        headers: dict[str, str],
        timeout: aiohttp.ClientTimeout,
        *,
        allow_redirects: bool,
    ) -> _ResponseStartBound:
        """POST to a worker, failing if its response has not started within timeout_secs.

        aiohttp starts its sock_read bound only once the request is fully written,
        so for a streamed response, which has no total bound, this is the bound
        on a worker that stops reading a large request.
        """
        return _ResponseStartBound(
            self._session.post(
                url, data=data, headers=headers, timeout=timeout, allow_redirects=allow_redirects
            ),
            self._response_start_timeout_secs,
        )

    async def _send_request(
        self,
        endpoint: str,
        request: UCompletionRequest,
        response_type: Type[UCompletionResponse],
        server: Optional[str] = None,
        hooks: Optional[ResponseHooks] = None,
        req_id: Optional[int] = None,
    ) -> UCompletionResponseOrGenerator:
        placement_started_at: Optional[float] = None
        if server is None:
            if self._closing:
                raise RuntimeError("OpenAIHttpClient is shutting down")
            placement_started_at = _monotonic()
            if req_id is None:
                server, info = await self._router.get_next_server(request)
            else:
                server, info = await self._router.get_next_server(request, req_id=req_id)
            bind_worker_profile(request, info)
        # A retry below re-issues disagg_request_id, but the router keyed this
        # request's reservation by the id it was routed with. Pin that id here so
        # every later renew/finish still addresses the original reservation --
        # otherwise the coordinator never sees a release for it and the placement
        # load only drains when the expiration task fires. Only the context role
        # needs this: the coordinator keys generation requests by ctx_request_id,
        # which the retry loop never rewrites.
        if (
            req_id is None
            and self._role == ServerRole.CONTEXT
            and self._disagg_id_generator is not None
        ):
            pinned_dp = request.disaggregated_params
            if pinned_dp is not None:
                req_id = pinned_dp.disagg_request_id
        reserved = not isinstance(server, UnreservedGenerationServer)
        try:
            if self._closing:
                raise RuntimeError("OpenAIHttpClient is shutting down")
            url_server = self._url_server(server, request)
            url = f"{_server_base_url(url_server)}/{endpoint}"
            # The routed server's shared port, used if the affinity port refuses.
            fallback_url = (
                f"{_server_base_url(server)}/{endpoint}" if url_server != server else None
            )
            # disaggregated_params is None when conditional_disagg bypasses ctx.
            _dp = request.disaggregated_params
            _ctx_rid = _dp.ctx_request_id if _dp is not None else None
            logger.debug(f"Sending {self._role} request {_ctx_rid} to {url}")
            self._metrics_collector.total_requests.inc()
        except BaseException:
            if reserved:
                try:
                    await self.stop_reservation_renewal(req_id)
                finally:
                    await self._finish_request(request, success=False, req_id=req_id)
            raise
        if request.stream:
            resp_generator = self._stream_with_cleanup(
                server,
                url,
                request,
                hooks,
                req_id,
                fallback_url,
                placement_started_at=placement_started_at,
            )
            # Enter its cleanup scope before returning: aclose() on an unstarted
            # async generator would otherwise leave the router reservation live.
            await resp_generator.__anext__()
            return resp_generator
        success = False
        response = None
        renew_task = (
            self._pending_renewals.pop(req_id, None) if reserved and req_id is not None else None
        )
        try:
            async with aclosing(
                self._post_with_retry(server, url, request, hooks, req_id, fallback_url)
            ) as response_generator:
                async for resp_json in response_generator:
                    response = response_type(**resp_json)
                    if hooks:
                        if self._role == ServerRole.CONTEXT:
                            hooks.on_ctx_resp(server, response)
                        else:
                            hooks.on_first_token(server, request)
                            hooks.on_resp_done(server, request, response)
            success = True
            return response
        finally:
            turn_completed = self._turn_completed(
                request, response.status if isinstance(response, ResponsesResponse) else None
            )
            try:
                await self._stop_reservation_renewal(renew_task)
            finally:
                if not success:
                    self._metrics_collector.error_requests.inc()
                await self._finish_request(
                    request,
                    success=success,
                    req_id=req_id,
                    turn_completed=turn_completed,
                    reserved=reserved,
                )

    def _sizes_turns(self) -> bool:
        """Whether the router sizes turns, and so takes turn_completed."""
        return getattr(self._router, "sizes_turns", False) is True

    def _turn_completed(self, request: UCompletionRequest, status: Optional[str]) -> Optional[bool]:
        """Whether the turn completed, for a router that sizes turns; else None.

        A Responses turn completes with status completed or incomplete (a token limit). Any other
        turn does not complete after an in-band error; otherwise None leaves it to the success.
        """
        if not self._sizes_turns():
            return None
        if isinstance(request, ResponsesRequest):
            return status in _COMPLETED_RESPONSES_STATUSES
        return False if status == "error" else None

    def _reservation_renewal_interval_s(self) -> Optional[float]:
        interval = getattr(self._router, "reservation_renewal_interval_s", None)
        if isinstance(interval, (int, float)) and not isinstance(interval, bool) and interval > 0:
            return float(interval)
        return None

    async def _renew_reservation_loop(
        self,
        request: UCompletionRequest,
        req_id: Optional[int],
        interval_s: float,
        started_at: Optional[float] = None,
    ) -> None:
        lease_s = interval_s * 3.0
        lease_anchor = _monotonic() if started_at is None else started_at
        next_due = lease_anchor + interval_s
        while True:
            delay = next_due - _monotonic()
            if delay > 0:
                await _async_sleep(delay)
            attempt_start = _monotonic()
            remaining = (lease_anchor + lease_s) - attempt_start
            attempt_timeout = (
                min(interval_s, remaining * 0.4) if remaining > 0 else min(interval_s * 0.25, 0.5)
            )
            try:
                await self._router.renew_request(request, req_id=req_id, timeout_s=attempt_timeout)
                # Anchor the next deadline to attempt_start (at or before the
                # coordinator reset its expiry) so a delayed /renew reply cannot
                # push the next heartbeat past lease expiration.
                lease_anchor = attempt_start
                next_due = attempt_start + interval_s
            except asyncio.CancelledError:
                raise
            except ReservationNotFoundError as e:
                logger.warning(
                    f"Stopping {self._role} reservation renewal for req_id={req_id}: {e}"
                )
                return
            except Exception as e:
                logger.warning(f"Failed to renew {self._role} reservation for req_id={req_id}: {e}")
                now = _monotonic()
                remaining_after = (lease_anchor + lease_s) - now
                backoff = (
                    min(interval_s * 0.25, remaining_after * 0.25, 0.5)
                    if remaining_after > 0
                    else min(interval_s * 0.25, 0.5)
                )
                next_due = now + backoff

    def _start_reservation_renewal(
        self,
        request: UCompletionRequest,
        req_id: Optional[int],
        *,
        started_at: Optional[float] = None,
    ) -> Optional[asyncio.Task[None]]:
        if self._closing:
            return None
        interval_s = self._reservation_renewal_interval_s()
        if interval_s is None:
            return None
        task = asyncio.create_task(
            self._renew_reservation_loop(request, req_id, interval_s, started_at=started_at)
        )
        self._active_renewals.add(task)
        task.add_done_callback(self._active_renewals.discard)
        return task

    def start_reservation_renewal(
        self,
        request: UCompletionRequest,
        req_id: Optional[int],
        *,
        started_at: Optional[float] = None,
    ) -> Optional[asyncio.Task[None]]:
        """Start periodic renewal for a pre-reserved request until ``send_request`` adopts it."""
        if self._closing:
            return None
        if req_id is not None:
            existing = self._pending_renewals.get(req_id)
            if existing is not None and not existing.done():
                return existing
        task = self._start_reservation_renewal(request, req_id, started_at=started_at)
        if task is not None and req_id is not None:
            self._pending_renewals[req_id] = task
        return task

    async def stop_reservation_renewal(
        self,
        req_id: Optional[int],
        renew_task: Optional[asyncio.Task[None]] = None,
    ) -> None:
        """Stop and drain a pre-started renewal task if ``send_request`` did not adopt it."""
        pending = self._pending_renewals.pop(req_id, None) if req_id is not None else None
        task = pending if pending is not None else renew_task
        await self._stop_reservation_renewal(task)

    def _take_or_start_reservation_renewal(
        self,
        request: UCompletionRequest,
        req_id: Optional[int],
        *,
        started_at: Optional[float] = None,
    ) -> Optional[asyncio.Task[None]]:
        if self._closing:
            return None
        if req_id is not None:
            pending = self._pending_renewals.pop(req_id, None)
            if pending is not None and not pending.done():
                return pending
        return self._start_reservation_renewal(request, req_id, started_at=started_at)

    @staticmethod
    async def _stop_reservation_renewal(renew_task: Optional[asyncio.Task[None]]) -> None:
        if renew_task is None:
            return
        renew_task.cancel()
        await asyncio.gather(renew_task, return_exceptions=True)

    async def _stream_with_cleanup(
        self,
        server: str,
        url: str,
        request: UCompletionRequest,
        hooks: Optional[ResponseHooks] = None,
        req_id: Optional[int] = None,
        fallback_url: Optional[str] = None,
        *,
        placement_started_at: Optional[float] = None,
    ) -> AsyncGenerator[Any, None]:
        success = False
        renew_task: Optional[asyncio.Task[None]] = None
        # The previous reads' last bytes, enough to find a [DONE] split across reads; the stream
        # start counts as a line start.
        tail = b"\n"
        keep = len(_SSE_DONE_TAIL) - 1
        # Only a router that sizes turns reads how the turn ended.
        turn_scan = _TurnEndScan() if self._sizes_turns() else None
        reserved = not isinstance(server, UnreservedGenerationServer)
        try:
            if reserved:
                renew_task = self._take_or_start_reservation_renewal(
                    request, req_id, started_at=placement_started_at
                )
            # Consumed by _send_request, before the caller sees this generator.
            yield None
            async with aclosing(
                self._post_with_retry(server, url, request, hooks, req_id, fallback_url)
            ) as response_generator:
                async for chunk in response_generator:
                    # A stream that has carried a whole [DONE] succeeded, whatever follows it.
                    if not success:
                        success = _SSE_DONE_TAIL in chunk or _SSE_DONE_TAIL in tail + chunk[:keep]
                        tail = chunk[-keep:] if len(chunk) >= keep else (tail + chunk)[-keep:]
                    if turn_scan is not None:
                        turn_scan.feed(chunk)
                    yield chunk
            success = True
        finally:
            turn_completed = self._turn_completed(
                request, None if turn_scan is None else turn_scan.status
            )
            try:
                await self._stop_reservation_renewal(renew_task)
            finally:
                # Own the logical request, including errors before response headers
                # and cancellation. Individual HTTP attempts must not release it.
                if not success:
                    self._metrics_collector.error_requests.inc()
                await self._finish_request(
                    request,
                    success=success,
                    req_id=req_id,
                    turn_completed=turn_completed,
                    reserved=reserved,
                )

    async def _post_with_retry(
        self,
        server: str,
        url: str,
        request: UCompletionRequest,
        hooks: Optional[ResponseHooks] = None,
        req_id: Optional[int] = None,
        fallback_url: Optional[str] = None,
    ) -> AsyncGenerator[Any, None]:
        """POST request to url, retrying within the retry budget.

        If url is a context frontend affinity port that refuses the connection,
        the request moves to fallback_url, the shared port, without using the
        retry budget: it never reached a server.
        """
        is_stream = request.stream
        disagg_params = request.disaggregated_params
        is_remote_tail_handoff = disagg_params is not None and (
            (
                self._role == ServerRole.GENERATION
                and disagg_params.request_type == "generation_only"
                and disagg_params.remote_tail_start is not None
            )
            or (
                self._bounded_replay_on_generation
                and disagg_params.schedule_style == DisaggScheduleStyle.GENERATION_FIRST
                and (
                    (
                        self._role == ServerRole.CONTEXT
                        and disagg_params.request_type == "context_only"
                    )
                    or (
                        self._role == ServerRole.GENERATION
                        and disagg_params.request_type == "generation_only"
                    )
                )
            )
        )
        # Remote-tail retries cannot safely replay or cancel the paired transfer.
        # Generation-first dispatch precedes the context response carrying the
        # tail boundary, so identify that handoff from the deployment config.
        max_retries = 0 if is_remote_tail_handoff else self._max_retries
        # Loop range must cover the transient-TCP extended budget (up to 5)
        # so the conditional raise inside the except block can actually decide
        # to keep retrying.  Non-transient errors still raise on the first
        # attempt that reaches self._max_retries.
        _TRANSIENT_TCP_BUDGET = 0 if self._no_retry or is_remote_tail_handoff else 5
        loop_max = max(max_retries, _TRANSIENT_TCP_BUDGET) + 1
        reserved = not isinstance(server, UnreservedGenerationServer)
        # A generation leg takes its prompt KV cache from the context server's
        # send session named by disagg_request_id.
        is_generation_leg = (
            self._role == ServerRole.GENERATION
            and disagg_params is not None
            and disagg_params.request_type == "generation_only"
        )
        affinity_refusals = 0
        for attempt in range(loop_max + (fallback_url is not None)):
            retry = attempt - affinity_refusals
            if retry > 0 and reserved:
                await self._router.renew_request(request, req_id=req_id)
            # A retried request gets a new disagg_request_id so it cannot collide
            # with the abandoned attempt on the worker. A generation leg keeps its
            # id: a new one could never be paired with the context KV cache.
            if retry > 0 and self._disagg_id_generator is not None and not is_generation_leg:
                dp = getattr(request, "disaggregated_params", None)
                if dp is not None and getattr(dp, "disagg_request_id", None) is not None:
                    dp.disagg_request_id = await self._disagg_id_generator()
                    if hooks:
                        hooks.on_disagg_request_id(dp.disagg_request_id)
            # Serialize once on the orchestrator's single event-loop thread.
            # Content-Type stays application/json so FastAPI still routes the
            # body through Request.json(); the header picks the decoder.
            body = _encode_request_body(request)
            headers = dict(MSGPACK_HEADERS)
            if self._request_perf_metrics:
                headers[RETURN_METRICS_HEADER] = "1"
            internal_headers = self._get_request_headers(request)
            headers.update(internal_headers)
            response_started = False
            terminal_status_rejected = False
            lines_yielded = 0
            try:
                start_time = get_steady_clock_now_in_seconds()
                async with self._post(
                    url,
                    data=body,
                    headers=headers,
                    timeout=self._stream_timeout if is_stream else self._non_stream_timeout,
                    allow_redirects=not internal_headers,
                ) as http_response:
                    response_started = True
                    response_clock = AdjustedSteadyClock()
                    http_clock_error_bound_s: Optional[float] = None
                    if self._request_perf_metrics:
                        destination_time = get_steady_clock_now_in_seconds()
                        response_clock, http_clock_error_bound_s = clock_sync_from_headers(
                            http_response.headers, start_time, destination_time
                        )
                    content_type = http_response.headers.get("Content-Type", "")
                    if self._request_perf_metrics:
                        role = _metrics_phase(self._role)
                        disagg_params = getattr(request, "disaggregated_params", None)
                        request_id = ""
                        if disagg_params is not None:
                            request_id = str(
                                disagg_params.disagg_request_id
                                or disagg_params.ctx_request_id
                                or ""
                            )
                        response_metrics = build_metrics_record_from_headers(
                            http_response.headers,
                            role,
                            request_id=request_id,
                            adjusted_clock=response_clock,
                            http_error_bound_s=http_clock_error_bound_s,
                        )
                        if hooks and response_metrics:
                            hooks.on_perf_metrics(
                                server,
                                role,
                                response_metrics,
                            )
                    if http_response.status >= 300:
                        # Redirect rejection is terminal even if reading its
                        # diagnostics fails. Never replay it at another worker.
                        terminal_status_rejected = is_stream or http_response.status < 400
                        if is_stream:
                            # Preserve no-replay semantics even if reading the
                            # rejected response's diagnostics fails.
                            # Error diagnostics must not buffer an unbounded worker response.
                            error_prefix = bytearray()
                            while len(error_prefix) < 2048:
                                chunk = await http_response.content.read(2048 - len(error_prefix))
                                if not chunk:
                                    break
                                error_prefix.extend(chunk)
                            error_body = error_prefix.decode("utf-8", errors="replace")
                        else:
                            error_body = await http_response.text()
                        raise aiohttp.ClientResponseError(
                            http_response.request_info,
                            http_response.history,
                            status=http_response.status,
                            message=f"{http_response.reason}: {error_body[:2048]}",
                            headers=http_response.headers,
                        )
                    if not is_stream and "text/event-stream" in content_type:
                        raise ValueError(
                            "Received an event-stream although request stream was False"
                        )
                    if is_stream:
                        # do NOT return generator directly here or the response will go
                        # out of scope and get destroyed
                        async with aclosing(
                            self._response_generator(
                                request,
                                http_response,
                                start_time,
                                server,
                                hooks,
                                req_id,
                                response_clock,
                                http_clock_error_bound_s,
                            )
                        ) as response_generator:
                            async for line in response_generator:
                                lines_yielded += 1
                                yield line
                    else:
                        response_dict = await http_response.json()
                        # yield here since python forbids return statements in async generators
                        yield response_dict
                        self._metrics_collector.complete_latency_seconds.observe(
                            get_steady_clock_now_in_seconds() - start_time
                        )
                break  # break and skip retries if the whole response is processed without exception
            except (aiohttp.ClientError, OSError) as e:
                if fallback_url is not None and isinstance(e, aiohttp.ClientConnectorError):
                    logger.warning(
                        f"Context frontend affinity port of {url} refused the connection: "
                        f"{e} - sending to the shared port {fallback_url}"
                    )
                    self._refused_affinity_ports[_server_netloc(url)] = (
                        get_steady_clock_now_in_seconds()
                    )
                    url, fallback_url = fallback_url, None
                    affinity_refusals = 1
                    continue
                if terminal_status_rejected:
                    raise
                # A 4xx from the worker is the request's own fault (malformed
                # body, context length exceeded, ...) and will fail the same way
                # every time, so retrying only burns another prefill attempt.
                # It reaches this block only because the 4xx is re-raised above
                # as an aiohttp.ClientResponseError -- a ClientError subclass --
                # to carry the response body up; the retry budget here is meant
                # for transport failures, not for server-side rejections.
                # 408 and 429 are transient, not deterministic: keep them retryable.
                safe_error = sanitize_opaque_state_text(str(e))
                safe_tb = sanitize_opaque_state_text(traceback.format_exc())
                if (
                    isinstance(e, aiohttp.ClientResponseError)
                    and 400 <= e.status < 500
                    and e.status not in (408, 429)
                ):
                    logger.error(
                        f"Client error to {url}: {safe_error} - not retrying, {e.status} is deterministic",
                        safe_tb,
                    )
                    raise
                if lines_yielded > 0:
                    logger.error(
                        f"Client error to {url}: {safe_error} - cannot retry since {lines_yielded} lines were yielded",
                        safe_tb,
                    )
                    raise
                # Once the generation server may have accepted a generation leg,
                # that attempt owns the context KV cache: the transfer either went
                # to it or failed and was released on the context server. A re-post
                # would reuse its disagg_request_id and collide with the original
                # on the worker, or wait for KV cache that is never sent.
                if is_generation_leg and (
                    response_started or not isinstance(e, _GENERATION_LEG_RETRYABLE_ERRORS)
                ):
                    logger.error(
                        f"Client error to {url}: {safe_error} - not retrying a generation request "
                        "the generation server may have accepted",
                        safe_tb,
                    )
                    raise
                # ServerDisconnectedError and connection resets can result from
                # transient TCP races, such as client/server keepalive races at
                # burst start. Give them an extended retry budget to recover
                # while preserving the original fail-fast for other errors.
                # aiohttp can wrap an OS connection reset in ClientOSError
                # rather than a ConnectionResetError subclass.
                is_transient_tcp = isinstance(
                    e,
                    (aiohttp.ServerDisconnectedError, ConnectionResetError),
                ) or (isinstance(e, aiohttp.ClientOSError) and e.errno == errno.ECONNRESET)
                effective_max = max_retries
                if is_transient_tcp:
                    effective_max = max(max_retries, _TRANSIENT_TCP_BUDGET)
                if retry >= effective_max:
                    logger.error(
                        f"Client error to {url}: {safe_error} - last retry {retry} of {effective_max}failed",
                        safe_tb,
                    )
                    raise
                logger.error(
                    f"{self._role} client error to {url}: {safe_error} - retry {retry} of {effective_max}",
                    safe_tb,
                )
                if reserved:
                    await self._router.renew_request(request, req_id=req_id)
                await asyncio.sleep(self._retry_interval_sec)
                self._metrics_collector.retry_requests.inc()
            except Exception as e:
                logger.error(
                    f"Unexpected error while processing {self._role} request to {url}: "
                    f"{sanitize_opaque_state_text(str(e))}"
                )
                raise

    async def _response_generator(
        self,
        request: UCompletionRequest,
        http_response: aiohttp.ClientResponse,
        start_time: float,
        server: str,
        hooks: Optional[ResponseHooks] = None,
        req_id: Optional[int] = None,
        response_clock: Optional[AdjustedSteadyClock] = None,
        http_clock_error_bound_s: Optional[float] = None,
    ) -> AsyncGenerator[Any, None]:
        assert request.stream, "Request is not streaming"
        assert "text/event-stream" in http_response.headers.get("Content-Type", ""), (
            "Response is not streaming"
        )
        # Also read by the except block below.
        pending = b""
        metrics_event = b""
        try:
            last_token_time = start_time
            chunk_count = 0
            # The first token of a Responses stream is the first frame after
            # its opening events, which the worker sends before generating.
            awaiting_output = isinstance(request, ResponsesRequest)
            marker = f"event: {SSE_METRICS_EVENT}\n".encode()
            event_delimiter = b"\n\n"
            async for chunk in http_response.content.iter_any():
                now_time = get_steady_clock_now_in_seconds()
                if awaiting_output and chunk:
                    awaiting_output = not _has_responses_output_event(chunk)
                if chunk and not awaiting_output:
                    if chunk_count == 0 and hooks:
                        hooks.on_first_token(server, request)
                    latency = now_time - last_token_time
                    metric = (
                        self._metrics_collector.first_token_latency_seconds
                        if chunk_count == 0
                        else self._metrics_collector.per_token_latency_seconds
                    )
                    metric.observe(latency)
                    chunk_count += 1
                    last_token_time = now_time

                if not self._request_perf_metrics:
                    yield chunk
                    await asyncio.sleep(0)
                    continue

                if metrics_event:
                    metrics_event += chunk
                    continue
                pending += chunk
                marker_index = pending.find(marker)
                if marker_index >= 0:
                    metrics_event = pending[marker_index:]
                    pending = pending[:marker_index]
                event_end = pending.rfind(event_delimiter)
                if event_end >= 0:
                    complete_end = event_end + len(event_delimiter)
                    # Hold back [DONE]; it is forwarded after on_resp_done.
                    ready = pending[:complete_end].removesuffix(_SSE_DONE_EVENT)
                    if ready:
                        yield ready
                        pending = pending[len(ready) :]
                await asyncio.sleep(0)

        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            safe_error = sanitize_opaque_state_text(str(e))
            if not pending.startswith(_SSE_DONE_EVENT):
                logger.error(f"{self._role} client {server} error: {safe_error}")
                raise
            # The upstream broke after [DONE], while its trailing metrics event was
            # arriving. The client has every token, so end its stream normally.
            logger.warning(f"{self._role} client {server} error after [DONE]: {safe_error}")
            # Forward only the held [DONE]; drop any partial metrics trailer.
            pending = _SSE_DONE_EVENT

        if hooks and metrics_event:
            data_prefix = b"data: "
            data_index = metrics_event.find(data_prefix)
            if data_index >= 0:
                data = metrics_event[data_index + len(data_prefix) :].split(b"\n", 1)[0]
                try:
                    headers = json.loads(data)
                    if not isinstance(headers, dict):
                        raise TypeError("perf metrics payload must be a JSON object")
                    for header in (
                        SERVER_TIMING_HEADER,
                        START_END_TIME_HEADER,
                        STEP_METRICS_HEADER,
                        CTX_CHUNK_METRICS_HEADER,
                        ENGINE_CLOCK_SYNC_HEADER,
                    ):
                        if header in headers and not isinstance(headers[header], str):
                            raise TypeError(f"perf metrics header {header} must be a string")
                    metrics = build_metrics_record_from_headers(
                        headers,
                        _metrics_phase(self._role),
                        adjusted_clock=response_clock,
                        http_error_bound_s=http_clock_error_bound_s,
                    )
                except (TypeError, ValueError) as error:
                    logger.warning("Ignoring malformed perf metrics event: %s", error)
                    metrics = None
                if metrics:
                    hooks.on_perf_metrics(server, _metrics_phase(self._role), metrics)

        if hooks:
            hooks.on_resp_done(server, request, None)
        # pending holds the held-back [DONE]. Clients disconnect at [DONE], and that
        # cancels this generator, so forward it only after on_resp_done has recorded
        # the request.
        self._metrics_collector.complete_latency_seconds.observe(
            get_steady_clock_now_in_seconds() - start_time
        )
        if pending:
            yield pending

    async def _finish_request(
        self,
        request: UCompletionRequest,
        success: bool = True,
        req_id: Optional[int] = None,
        turn_completed: Optional[bool] = None,
        *,
        reserved: bool = True,
    ) -> None:
        self._metrics_collector.completed_requests.inc()
        if not reserved:
            return
        # Only a router that sizes turns takes turn_completed.
        extra = {} if turn_completed is None else {"turn_completed": turn_completed}
        if req_id is None:
            await self._router.finish_request(request, self._session, success=success, **extra)
        else:
            await self._router.finish_request(
                request, self._session, success=success, req_id=req_id, **extra
            )

    async def shutdown(self) -> None:
        self._closing = True
        while self._pending_renewals or self._active_renewals:
            live_renewals = set(self._pending_renewals.values()) | set(self._active_renewals)
            self._pending_renewals.clear()
            for task in live_renewals:
                task.cancel()
            await asyncio.gather(*live_renewals, return_exceptions=True)
            self._active_renewals.difference_update(live_renewals)
        await self._session.close()

    async def check_ready(self) -> Tuple[List[str], List[str]]:
        ready_servers, unready_servers = await OpenAIHttpClient.check_ready_for_servers(
            self._session, self._router.servers
        )
        if ready_servers:
            await self._router.prepare_servers(ready_servers)
        return ready_servers, unready_servers

    @staticmethod
    async def check_ready_for_servers(
        session: aiohttp.ClientSession, servers: List[str]
    ) -> Tuple[List[str], List[str]]:
        async def check_server_ready(server: str) -> bool:
            try:
                url = f"{_server_base_url(server)}/health"
                async with session.get(url) as response:
                    return response.status == 200
            except Exception:
                return False

        servers_ready = await asyncio.gather(*[check_server_ready(server) for server in servers])
        return [server for server, ready in zip(servers, servers_ready) if ready], [
            server for server, ready in zip(servers, servers_ready) if not ready
        ]
