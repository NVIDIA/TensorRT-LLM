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
#!/usr/bin/env python

# yapf: disable
import asyncio
import functools
import inspect
import json
import signal
import socket
import traceback
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable
from contextlib import aclosing, asynccontextmanager
from typing import Callable, Optional, get_type_hints

import aiohttp
import anyio
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError

from tensorrt_llm.executor.utils import (CONTEXT_LENGTH_EXCEEDED_CODE,
                                         is_context_length_exceeded_message)
from tensorrt_llm.inputs.chat_template_guard import \
    UnusedChatTemplateKwargsError
from tensorrt_llm.llmapi import tracing
from tensorrt_llm.llmapi.disagg_utils import (DisaggServerConfig,
                                              MetadataServerConfig, ServerRole)
from tensorrt_llm.llmapi.engine_client.executor import CppExecutorError
from tensorrt_llm.logger import logger
from tensorrt_llm.serve import envs
from tensorrt_llm.serve._base.app_builder import build_http_app, serve_uvicorn
from tensorrt_llm.serve._base.errors import (DialectNeutralError,
                                             EngineFatalError, neutral_error)
from tensorrt_llm.serve._base.request_context import RequestContext
from tensorrt_llm.serve.api.anthropic.adapter import anthropic_error_response
from tensorrt_llm.serve.api.anthropic.protocol import (
    AnthropicCountTokensRequest, AnthropicMessagesRequest)
from tensorrt_llm.serve.api.anthropic.serving import AnthropicMessagesServing
from tensorrt_llm.serve.cluster_storage import (
    PUBLIC_STORAGE_HEADER, HttpClusterStorageServer, create_cluster_storage,
    read_body_within, validate_http_cluster_storage_scope)
from tensorrt_llm.serve.conversation_id import (extract_subagent_parent_id,
                                                resolve_request_conversation_id)
from tensorrt_llm.serve.coordinator_server import SHUTDOWN_POLL_S
from tensorrt_llm.serve.disagg_auth import (redact_opaque_state_detail,
                                            redact_response_opaque_state,
                                            redact_validation_error,
                                            redact_validation_errors,
                                            sanitize_opaque_state_text)
from tensorrt_llm.serve.disagg_coordinator import (CoordinatorClient,
                                                   DisaggCoordinatorService)
from tensorrt_llm.serve.exception_handling.register import (
    ANTHROPIC, OPENAI, default_error_renderers, install_exception_handlers,
    route_dialect)
from tensorrt_llm.serve.kv_hints import KvHintsRoute
from tensorrt_llm.serve.middleware.register import register_middlewares
from tensorrt_llm.serve.openai_client import (OpenAIClient, OpenAIHttpClient,
                                              _server_base_url)
from tensorrt_llm.serve.openai_disagg_service import (
    OpenAIDisaggregatedService, ResponseHooks)
from tensorrt_llm.serve.openai_protocol import (
    ChatCompletionRequest, ChatCompletionResponse, CompletionRequest,
    ConversationParams, ErrorResponse, ResponsesRequest, UCompletionRequest,
    UCompletionResponse, ensure_request_chat_template_allowed)
from tensorrt_llm.serve.perf_metrics import (DisaggPerfMetricsCollector,
                                             PerfMetricsJsonlWriter,
                                             combine_disagg_metrics)
from tensorrt_llm.serve.prompt_embeds import (has_prompt_embeds_parts,
                                              raw_body_has_prompt_embeds)
from tensorrt_llm.serve.responses_utils import (
    STREAM_TERMINATION_CONTEXT_LENGTH_EXCEEDED,
    STREAM_TERMINATION_UPSTREAM_ERROR, ClosingStreamingResponse,
    ResponsesStreamingProcessor, UCompletionResponseOrGenerator,
    get_steady_clock_now_in_seconds, guard_responses_stream,
    iter_complete_sse_frames, keep_responses_stream_alive, relay_after_opening,
    stream_error_event)
from tensorrt_llm.serve.router import Router
from tensorrt_llm.serve.seat_pool import NoGenerationSeatError
from tensorrt_llm.usage import TerminalOutcome, record_termination_observation
from tensorrt_llm.version import __version__ as VERSION

# yapf: enale
_LOG_CONTROL_CHARACTERS = {
    code: f"\\x{code:02x}"
    for code in (*range(32), 127)
}

# Seconds a streamed /v1/responses request waits for its pipeline before the
# response starts. The pipeline has a stream to return only once its context
# phase is done, and until the response starts the client receives nothing,
# not even the status line, which clients and proxies take for a dead
# connection after a while. A pipeline that answers within the wait is relayed
# or, if it failed, answered with its error status. For one still running, the
# stream starts at once with response.created and response.in_progress, and
# response.in_progress is sent again whenever the stream is silent, as an
# aggregated server does.
_RESPONSES_STREAM_START_WAIT_S = 1.0

# Most round trips to spend estimating one ctx/gen server's steady-clock
# offset. Only the least-delayed sample is kept; see `_sync_server_clock`.
# Each probe costs ~0.2 s because the `/steady_clock_offset` handler sleeps
# between its two timestamps, and servers are prepared sequentially, so the
# loop stops early (below) instead of always spending the full budget.
_CLOCK_SYNC_PROBES = 5

# A round trip this fast is already conclusive -- its offset estimate is
# accurate to +/- 2.5 ms -- so stop probing. This is the common case on a
# healthy server, keeping the added startup cost to one extra round trip.
_CLOCK_SYNC_GOOD_DELAY_SECONDS = 0.005

# Per-request timeout for the handshake, and a wall-clock budget for the whole
# probe loop. Servers are prepared one at a time, so an unresponsive worker must
# not be able to stall startup for `_req_timeout_secs` once per probe. A healthy
# handshake takes ~0.2 s per round trip.
_CLOCK_SYNC_REQUEST_TIMEOUT_SECONDS = 10.0
_CLOCK_SYNC_TOTAL_BUDGET_SECONDS = 15.0

# Largest round-trip delay for which the estimated offset is still worth
# applying. The NTP estimate is only accurate to +/- delay/2, so this caps the
# error the handshake can inject into perf-metric timestamps at 5 ms. Co-located
# servers share CLOCK_MONOTONIC (true offset exactly 0) and NTP-synced hosts are
# aligned to well under a millisecond, so discarding a noisier estimate is
# strictly better than applying it.
_CLOCK_SYNC_MAX_DELAY_SECONDS = 0.010

# nginx's "client closed request" status, for a request whose client left
# before its response started. No client reads it; it only labels the request
# for middleware.
_CLIENT_CLOSED_REQUEST_STATUS = 499

# The HTTP worker registry routes, as (path, method), that a fleet worker relays to
# its coordinator.
_CLUSTER_STORAGE_ROUTES = (("/set", "POST"), ("/get", "GET"),
                           ("/delete", "DELETE"), ("/expire", "GET"),
                           ("/get_prefix", "GET"))


class _ClientDisconnected(Exception):
    """The client closed its connection before the response started."""


class RawRequestResponseHooks(ResponseHooks):
    def __init__(self, raw_req: Request, queue_latency_metric,
                 collect_perf_metrics: bool):
        self.raw_req = raw_req
        self.queue_latency_metric = queue_latency_metric
        self.collect_perf_metrics = collect_perf_metrics
        self.ctx_server = ""
        self.gen_server = ""
        self.request_id = ""
        self.disagg_request_id = None
        self.request_arrival_time = raw_req.state.server_arrival_time
        self.server_first_token_time = 0
        self.ctx_dispatch_time = 0
        self.ctx_metrics = None
        self.gen_metrics = None

    def on_req_begin(self, request: UCompletionRequest):
        params = request.disaggregated_params
        if params is not None:
            self.disagg_request_id = params.disagg_request_id
            request_id = params.disagg_request_id or params.ctx_request_id
            self.request_id = str(request_id or "")
        self.queue_latency_metric.observe(
            get_steady_clock_now_in_seconds() - self.request_arrival_time)

    def on_disagg_request_id(self, disagg_request_id: int):
        self.disagg_request_id = disagg_request_id
        self.request_id = str(disagg_request_id)
        # A route that names its reply after the request (Anthropic Messages)
        # reads it here, the id the perf metrics record.
        self.raw_req.state.disagg_request_id = disagg_request_id

    def on_ctx_dispatch(self, request: UCompletionRequest):
        self.ctx_dispatch_time = get_steady_clock_now_in_seconds()

    def on_perf_metrics(self, server: str, role: str, metrics: dict):
        if role == "ctx":
            self.ctx_server = server
            self.ctx_metrics = metrics
        elif role == "gen":
            self.gen_server = server
            self.gen_metrics = metrics

    def on_ctx_resp(self, ctx_server: str, response: UCompletionResponse):
        self.ctx_server = ctx_server

    def on_first_token(
            self, gen_server: str, request: UCompletionRequest,
            response: UCompletionResponse = None):
        self.gen_server = gen_server
        self.server_first_token_time = get_steady_clock_now_in_seconds()

    def on_resp_done(
            self, gen_server: str, request: UCompletionRequest,
            response: UCompletionResponse = None):
        self.gen_server = gen_server
        if not self.collect_perf_metrics:
            return
        disagg_phase = {
            "ctx_server": self.ctx_server,
            "gen_server": self.gen_server,
            "timing_metrics": {
                "arrival_time": self.request_arrival_time,
                "last_token_time": get_steady_clock_now_in_seconds(),
                "server_arrival_time": self.request_arrival_time,
                "ctx_dispatch_time": self.ctx_dispatch_time or None,
                "server_first_token_time": self.server_first_token_time or None,
            },
        }
        self.raw_req.state.perf_metrics_records.append(
            combine_disagg_metrics(
                self.request_id,
                disagg_phase,
                self.ctx_metrics,
                self.gen_metrics,
                disagg_request_id=self.disagg_request_id,
            ))


async def _close_responses_pipeline(pipeline: asyncio.Future) -> None:
    """Cancel a Responses pipeline and close any stream it already returned."""
    pipeline.cancel()
    with anyio.CancelScope(shield=True):
        await asyncio.gather(pipeline, return_exceptions=True)
        if (pipeline.done() and not pipeline.cancelled()
                and pipeline.exception() is None
                and isinstance(pipeline.result(), StreamingResponse)):
            await pipeline.result().body_iterator.aclose()


class _ResponsesStreamingResponse(ClosingStreamingResponse):
    """Release the pipeline however the response ends, body iterated or not.

    A pipeline still running is cancelled, and the stream of one that has
    answered is closed: the body may stop, or never start, before it has read
    that stream to its end.
    """

    def __init__(self,
                 pipeline: asyncio.Future,
                 content: AsyncIterator[str],
                 *,
                 status_code: int = 200,
                 media_type: str = "text/event-stream",
                 background=None) -> None:
        super().__init__(content=content,
                         status_code=status_code,
                         media_type=media_type,
                         background=background)
        self._pipeline = pipeline

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await _close_responses_pipeline(self._pipeline)


def _guard_relayed_responses_stream(
        answer: Response, pipeline: asyncio.Future,
        terminal_events: Callable[[str, str, int], list]) -> Response:
    """``answer``, with a stream that fails early ending in ``terminal_events``.

    The stream is the generation worker's own, response.created included. The
    worker answers under the request's id, so the events a processor built
    from the request makes for a failed stream, error and then
    response.failed, name the response the worker opened, and a cut relay
    ends as a stream this server opened does. A request no processor can be
    built from ends on the bare error event (stream_error_event). Wrapping it in
    _ResponsesStreamingResponse ensures disconnecting before the body iterates
    still closes the pipeline's upstream stream while preserving status code,
    headers, media type, and background task.
    """
    if not isinstance(answer, StreamingResponse):
        return answer
    wrapped = _ResponsesStreamingResponse(
        pipeline=pipeline,
        content=guard_responses_stream(
            iter_complete_sse_frames(answer.body_iterator), terminal_events),
        status_code=answer.status_code,
        media_type=answer.media_type or "text/event-stream",
        background=answer.background)
    wrapped.raw_headers = list(answer.raw_headers)
    return wrapped


def _error_response_failure(response: Response) -> tuple[str, str]:
    """The cause and message a stream reports an error response with.

    An over-length rejection keeps its code, context_length_exceeded, which
    clients act on; any other error response is an upstream error.
    """
    try:
        payload = json.loads(response.body)
        message = str(payload.get("message") or payload.get("detail") or payload)
    except (json.JSONDecodeError, AttributeError, TypeError):
        return STREAM_TERMINATION_UPSTREAM_ERROR, "Internal server error"
    if payload.get("code") == CONTEXT_LENGTH_EXCEEDED_CODE:
        return STREAM_TERMINATION_CONTEXT_LENGTH_EXCEEDED, message
    return STREAM_TERMINATION_UPSTREAM_ERROR, message


def _upstream_error_message(error: aiohttp.ClientResponseError) -> str:
    """Recover the worker's own error text without leaking the worker.

    str(ClientResponseError) embeds the full upstream URL, so returning it
    verbatim tells every client the internal host and port of a context worker.
    The worker is itself an Anthropic-shaped server, so its body is usually an
    error envelope; lifting the inner message out also avoids handing the
    client an envelope nested inside an envelope, which no SDK will unwrap.
    """
    raw = error.message or ""
    start = raw.find("{")
    if start != -1:
        try:
            payload = json.loads(raw[start:])
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            inner = payload.get("error")
            if isinstance(inner, dict) and inner.get("message"):
                return sanitize_opaque_state_text(str(inner["message"]))
            if payload.get("message"):
                return sanitize_opaque_state_text(str(payload["message"]))
    # Not a body this server recognises. Report the status only: anything else
    # in `raw` may still carry the upstream URL.
    return f"context worker rejected the request with status {error.status}"


def _envelope_message(response: Response) -> str:
    """The message of an error envelope, read the way the disaggregated /v1/messages did."""
    try:
        payload = json.loads(bytes(response.body))
        message = (payload.get("message") or payload.get("detail")
                   or payload.get("error") or json.dumps(payload))
    except (UnicodeDecodeError, json.JSONDecodeError, AttributeError,
            TypeError):
        message = "Internal server error"
    return str(message)


def _wrap_accepts_hold_headers(wrap_fn: Callable) -> bool:
    try:
        params = inspect.signature(wrap_fn).parameters
    except (TypeError, ValueError):
        return False
    param = params.get("hold_headers_until_first_chunk")
    if param is not None and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY):
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD
               for p in params.values())


async def _close_streaming_response(response: StreamingResponse) -> None:
    iterator = getattr(response, "body_iterator", None)
    try:
        aclose = getattr(iterator, "aclose", None)
        if callable(aclose):
            await aclose()
        else:
            close = getattr(iterator, "close", None)
            if callable(close):
                close()
    except Exception:
        logger.warning(
            "Failed to close rejected StreamingResponse body iterator:\n"
            f"{traceback.format_exc()}")


def _with_route_dialect(endpoint: Callable, dialect: str) -> Callable:
    """Ensure ``endpoint`` carries ``dialect`` without mutating a subclass method."""
    if getattr(endpoint, "__trtllm_dialect__", None) == dialect:
        return endpoint
    if (inspect.iscoroutinefunction(endpoint)
            or inspect.iscoroutinefunction(getattr(endpoint, "__call__",
                                                   None))):

        @functools.wraps(endpoint)
        async def wrapped(*args, **kwargs):
            return await endpoint(*args, **kwargs)
    else:

        @functools.wraps(endpoint)
        def wrapped(*args, **kwargs):
            return endpoint(*args, **kwargs)

    sig: Optional[inspect.Signature] = None
    try:
        sig = inspect.signature(endpoint)
        hints = get_type_hints(endpoint, include_extras=True)
    except (AttributeError, NameError, TypeError, ValueError):
        hints = {}
    if sig is not None and hints:
        params = [
            p.replace(annotation=hints.get(p.name, p.annotation))
            for p in sig.parameters.values()
        ]
        wrapped.__signature__ = sig.replace(
            parameters=params,
            return_annotation=hints.get("return", sig.return_annotation),
        )
    return route_dialect(dialect)(wrapped)


class _DisaggChatBackend:
    """ChatBackend over the prepare, run and finish steps (no serialize)."""

    wait_for_admission = False

    def __init__(self, server: "OpenAIDisaggServer") -> None:
        self._server = server

    async def create_chat_completion(self, request: ChatCompletionRequest,
                                     ctx: RequestContext):
        entry_point = self._server._service.openai_chat_completion
        wrap_fn = self._server._wrap_entry_point
        is_base_wrap = (getattr(wrap_fn, "__func__", None)
                        is OpenAIDisaggServer._wrap_entry_point)
        try:
            if is_base_wrap:
                outcome = await self._server._call_entry_point(
                    entry_point, request, ctx.http_request)
            else:
                if _wrap_accepts_hold_headers(wrap_fn):
                    wrapped = wrap_fn(entry_point,
                                      hold_headers_until_first_chunk=False)
                else:
                    wrapped = wrap_fn(entry_point)
                outcome = await wrapped(request, ctx.http_request)
        except HTTPException as e:
            raise neutral_error(e.status_code, str(e.detail)) from e
        if outcome is None:
            # Engine failure: _handle_exception has sent SIGINT.
            raise EngineFatalError()
        if isinstance(outcome, StreamingResponse):
            if outcome.status_code == 200:
                return outcome.body_iterator
            await _close_streaming_response(outcome)
            raise neutral_error(outcome.status_code, "Internal server error")
        if isinstance(outcome, Response):
            if outcome.status_code != 200:
                # Worker error envelopes (context_length_exceeded) and
                # non-200 responses from a subclass's _wrap_entry_point override.
                raise neutral_error(outcome.status_code,
                                    _envelope_message(outcome))
            try:
                return ChatCompletionResponse(
                    **json.loads(bytes(outcome.body)))
            except (ValidationError, UnicodeDecodeError, json.JSONDecodeError,
                    TypeError) as e:
                logger.error(
                    "Invalid response from OpenAI chat pipeline:\n"
                    f"{traceback.format_exc()}")
                raise neutral_error(500, "Internal server error") from e
        return outcome

    def stream_model(self, request: ChatCompletionRequest) -> str:
        # The client's name, as the disaggregated route always announced it.
        return request.model

    def error_message(self, error: DialectNeutralError) -> str:
        return error.message


class OpenAIDisaggServer:
    """OpenAI- and Anthropic-compatible frontend of disaggregated serving.

    Extension surface used outside this repository (NeMo-RL subclasses this
    class): the constructor (config, req_timeout_secs=...,
    coordinator_url=None) with self.app built and every route registered when
    it returns; __call__(host, port, sockets=None); _wrap_entry_point;
    _handle_exception; and _perf_metrics_collector.http_exceptions. Agree a
    change to any of them with the NeMo-RL owners first; the contract test is
    tests/unittest/disaggregated/test_disagg_server_contract.py.
    """
    # Per-request hooks class instantiated by the entry-point wrapper.
    # Subclasses may substitute a ResponseHooks implementation with the same
    # constructor signature to observe the request lifecycle (e.g. relay
    # context-leg fields onto the final response) without overriding the
    # wrapper itself.
    response_hooks_cls = RawRequestResponseHooks

    def __init__(self,
                 config: DisaggServerConfig,
                 req_timeout_secs: int = 180,
                 server_start_timeout_secs: int = 180,
                 metadata_server_cfg: Optional[MetadataServerConfig] = None,
                 metrics_interval_secs: int = 0,
                 coordinator_url: Optional[str] = None):
        self._config = config
        self._req_timeout_secs = req_timeout_secs
        self._server_start_timeout_secs = server_start_timeout_secs
        self._metadata_server_cfg = metadata_server_cfg
        self._metrics_interval_secs = metrics_interval_secs
        self._allow_request_chat_template = getattr(
            config, "allow_request_chat_template", False)
        # When set, this is a forked worker: routing/readiness are delegated to
        # the coordinator at coordinator_url (CoordinatorClient). Otherwise this
        # process owns the routers + cluster state (DisaggCoordinatorService).
        self._coordinator_url = coordinator_url

        self._perf_metrics_collector = DisaggPerfMetricsCollector(
            config.perf_metrics_max_requests)
        self._expose_perf_metrics = config.return_perf_metrics
        self._collect_perf_metrics = (
            config.return_perf_metrics
            or config.perf_metrics_output_dir is not None)
        self._perf_metrics_writer = PerfMetricsJsonlWriter(
            config.perf_metrics_output_dir, "disagg")

        self._disagg_cluster_storage = None
        if config.disagg_cluster_config:
            validate_http_cluster_storage_scope(
                config.disagg_cluster_config.cluster_uri, config.hostname)
            # This app serves only an HTTP cluster storage; an etcd one is used
            # by the coordinator alone.
            if not config.disagg_cluster_config.cluster_uri.startswith(
                    "etcd://"):
                self._disagg_cluster_storage = create_cluster_storage(
                    config.disagg_cluster_config.cluster_uri,
                    config.disagg_cluster_config.cluster_name)
        # The server doesn't build routers -- the coordinator object does:
        # DisaggCoordinatorService (owner) or CoordinatorClient (delegating). The
        # server just reads .ctx_router / .gen_router off whichever it holds.
        if self._coordinator_url:
            self._coordinator = CoordinatorClient(
                self._coordinator_url, self._config, metadata_server_cfg,
                request_timeout_s=self._req_timeout_secs,
                startup_timeout_s=self._server_start_timeout_secs)
        else:
            self._coordinator = DisaggCoordinatorService(
                self._config, self._create_client,
                metadata_config=self._metadata_server_cfg,
                server_preparation_func=self._sync_server_clock,
                server_start_timeout_secs=self._server_start_timeout_secs,
                request_timeout_secs=self._req_timeout_secs)
        self._ctx_router = self._coordinator.ctx_router
        self._gen_router = self._coordinator.gen_router

        self._anthropic_messages_serving = AnthropicMessagesServing(_DisaggChatBackend(self))
        self._service = OpenAIDisaggregatedService(
            self._config, self._coordinator, self._create_client,
            req_timeout_secs=self._req_timeout_secs)

        try:
            otlp_cfg = config.otlp_config
            if otlp_cfg and otlp_cfg.otlp_traces_endpoint:
                tracing.init_tracer("trt.llm", otlp_cfg.otlp_traces_endpoint)
                logger.info(
                    f"Initialized OTLP tracer successfully, endpoint: {otlp_cfg.otlp_traces_endpoint}"
                )
        except Exception as e:
            logger.error(f"Failed to initialize OTLP tracer: {e}")


        @asynccontextmanager
        async def lifespan(app) -> None:
            # The cluster manager (via setup) owns server preparation + monitoring.
            await self._perf_metrics_writer.start()
            await self._service.setup()
            yield
            await self._service.teardown()
            await self._perf_metrics_writer.close()

        self.app = build_http_app(
            lifespan=lifespan,
            route_class=KvHintsRoute,
            dialect_error_renderers=self._install_error_handlers,
            routers=[self._install_routes],
            middleware=self._install_middleware)

    def _install_error_handlers(self, app: FastAPI) -> None:
        self._val_err_n = 0
        install_exception_handlers(app, renderers=default_error_renderers(),
                                   default_dialect=OPENAI,
                                   on_validation_error=self._observe_validation_error)

    def _observe_validation_error(self, request: Request,
                                  exc: RequestValidationError,
                                  dialect: str) -> None:
        self._perf_metrics_collector.validation_exceptions.inc()
        # Anthropic clients parse the error envelope; only the OpenAI-shaped
        # rejections are logged.
        if dialect == ANTHROPIC:
            return
        # Log request-body validation failures so a client/server schema mismatch
        # shows up server-side. Throttled (first, then every 1000th) to avoid
        # flooding the event loop when every request fails identically.
        self._val_err_n += 1
        if self._val_err_n == 1 or self._val_err_n % 1000 == 0:
            sanitized_detail = redact_validation_error(exc)
            projected = redact_validation_errors(exc, limit=8)
            brief: list[dict[str, object]] | str = (
                projected if projected is not None else
                sanitized_detail[:500].translate(_LOG_CONTROL_CHARACTERS))
            method = request.method.translate(_LOG_CONTROL_CHARACTERS)
            path = request.url.path.translate(_LOG_CONTROL_CHARACTERS)
            logger.warning(
                f"[validation] {method} {path} 400 "
                f"(n={self._val_err_n}): {brief}")

    def _install_routes(self, app: FastAPI) -> None:
        self.app = app
        self.app.state.trust_kv_hints = envs.TRTLLM_TRUST_KV_HINTS
        self.register_routes()

    def _install_middleware(self, app: FastAPI) -> None:
        if self._collect_perf_metrics:
            register_middlewares(app,
                                 collect_perf_metrics=True,
                                 expose_perf_metrics=self._expose_perf_metrics,
                                 perf_metrics_writer=self._perf_metrics_writer)
        else:
            register_middlewares(app, collect_perf_metrics=False)

    def _create_client(self, router: Router, role: ServerRole, max_retries: int = 1) -> OpenAIClient:
        async def disagg_id_generator():
            return await self._coordinator.get_disagg_request_id()
        client = OpenAIHttpClient(
            router, role, self._req_timeout_secs, max_retries,
            disagg_id_generator=disagg_id_generator,
            request_perf_metrics=self._collect_perf_metrics,
            internal_disagg_auth_key=self._config.internal_request_auth_key,
            bounded_replay_on_generation=self._config.bounded_replay_on_generation,
            frontend_affinity=self._config.ctx_frontend_affinity)
        return client

    def register_routes(self):
        # The disagg service owns only the request-serving endpoints (/v1/*) and
        # perf metrics. Readiness / cluster topology are the coordinator's state,
        # so /health and /cluster_info hook straight to self._coordinator.
        self.app.add_api_route("/v1/completions", self._wrap_entry_point(self._service.openai_completion, CompletionRequest), methods=["POST"])
        self.app.add_api_route("/v1/chat/completions", self._wrap_entry_point(self._service.openai_chat_completion, ChatCompletionRequest), methods=["POST"])
        self.app.add_api_route("/v1/messages", _with_route_dialect(self.anthropic_messages, ANTHROPIC), methods=["POST"])
        self.app.add_api_route("/v1/messages/count_tokens", _with_route_dialect(self.anthropic_count_tokens, ANTHROPIC), methods=["POST"])
        self.app.add_api_route("/v1/responses", self._wrap_entry_point(self._service.openai_responses, ResponsesRequest), methods=["POST"])
        self.app.add_api_route("/v1/models", self.get_model, methods=["GET"])
        self.app.add_api_route("/health", self.health, methods=["GET"])
        self.app.add_api_route("/cluster_info", self.cluster_info, methods=["GET"])
        self.app.add_api_route("/version", self.version, methods=["GET"])
        # import prometheus_client lazily to break the `set_prometheus_multiproc_dir`
        from prometheus_client import (CollectorRegistry, make_asgi_app,
                                       multiprocess)
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        self.app.mount("/prometheus/metrics", make_asgi_app(registry=registry))
        # Single-process (local coordinator): mount the in-process HTTP cluster
        # storage routes on this app. In worker mode the coordinator is remote and
        # owns those routes (CoordinatorClient has no cluster_storage).
        cluster_storage = getattr(self._coordinator, "cluster_storage", None)
        if isinstance(cluster_storage, HttpClusterStorageServer):
            cluster_storage.add_routes(self.app, public=True)
        elif (isinstance(self._coordinator, CoordinatorClient)
              and isinstance(self._disagg_cluster_storage,
                             HttpClusterStorageServer)):
            # Keep the configured public cluster_uri valid in fleet mode while
            # the coordinator remains the sole owner of the HTTP storage state.
            for path, method in _CLUSTER_STORAGE_ROUTES:
                self.app.add_api_route(path,
                                       self._proxy_cluster_storage_request,
                                       methods=[method])

    async def _proxy_cluster_storage_request(self,
                                             raw_req: Request) -> Response:
        # The path the request was routed by. Request.url is built from the Host
        # header, which the client chooses, so its path can name another route.
        path = raw_req.scope["path"]
        if (path, raw_req.method) not in _CLUSTER_STORAGE_ROUTES or not isinstance(self._coordinator, CoordinatorClient):
            return JSONResponse(status_code=404, content={"result": False})
        limit = self._disagg_cluster_storage.max_request_bytes()
        request_body = await read_body_within(raw_req, limit)
        if request_body is None:
            logger.warning_once(
                f"Cluster storage refused a request body over {limit} bytes",
                key="cluster_storage_request_bytes")
            return JSONResponse(status_code=413, content={"result": False})
        try:
            body, status, content_type = (
                await self._coordinator.proxy_cluster_storage_request(
                    raw_req.method, path,
                    list(raw_req.query_params.multi_items()), request_body,
                    raw_req.headers.get("Content-Type")))
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
            logger.warning(f"Failed to proxy cluster storage request: {e}")
            return JSONResponse(status_code=502,
                                content={"error": "coordinator unavailable"})
        if status == 401:
            # The coordinator refused this fleet's signature, not the worker's.
            logger.warning(
                "The coordinator refused a relayed cluster storage request: "
                "check internal_request_auth_key and the clocks of both nodes")
            return JSONResponse(status_code=502,
                                content={"error": "coordinator refused the relay"})
        headers = {PUBLIC_STORAGE_HEADER: "1"}
        if content_type:
            headers["Content-Type"] = content_type
        return Response(content=body, status_code=status, headers=headers)

    @staticmethod
    def _extract_conversation_id(
            req: UCompletionRequest,
            raw_req: Request,
            subagent_affinity_header: Optional[str] = None) -> None:
        """Resolve conversation identity and the optional parent routing key."""
        resolve_request_conversation_id(req, raw_req.headers)

        # The configured header is the source of parent affinity.
        if req.conversation_params is not None:
            req.conversation_params.subagent_affinity_id = None

        parent = extract_subagent_parent_id(raw_req.headers,
                                            subagent_affinity_header)
        if not subagent_affinity_header or parent is None:
            return

        # Give parent-only requests an independent conversation identity.
        if req.conversation_params is None:
            req.conversation_params = ConversationParams.for_one_request(
                f"subagent:{uuid.uuid4()}")
        req.conversation_params.subagent_affinity_id = parent

    def _wrap_entry_point(self,
                          entry_point: Callable,
                          request_type: type = UCompletionRequest,
                          hold_headers_until_first_chunk: bool = True) -> Callable:
        # Bind the concrete request model per route so FastAPI validates against it.
        # The bare Union UCompletionRequest (no discriminator) makes Pydantic try
        # CompletionRequest first and 400 every chat body, so override the wrapper's
        # annotation with request_type (as openai_server.py does).
        # hold_headers_until_first_chunk=False returns a stream at once, for a
        # caller that keeps it alive until the first chunk (/v1/messages pings).
        service_responses = getattr(getattr(self, "_service", None),
                                    "openai_responses", None)
        use_early_open = (service_responses is not None
                          and entry_point == service_responses)

        @tracing.trace_span("disaggregated_request")
        async def wrapper(req: request_type, raw_req: Request) -> Response:
            if (req.stream and use_early_open
                    and not (isinstance(req, ResponsesRequest)
                             and req.previous_response_id is not None)):
                return await self._serve_early_open_responses_stream(
                    req, lambda: self._execute_entry_point(
                        entry_point,
                        req,
                        raw_req,
                        False,
                        serialize=True,
                        guard_responses=False))
            return await self._execute_entry_point(
                entry_point,
                req,
                raw_req,
                hold_headers_until_first_chunk,
                serialize=True,
                guard_responses=True)
        return wrapper

    @tracing.trace_span("disaggregated_request")
    async def _call_entry_point(self, entry_point: Callable,
                                req: UCompletionRequest, raw_req: Request):
        # Anthropic pings while the first chunk is pending.
        return await self._execute_entry_point(entry_point, req, raw_req,
                                               hold_headers_until_first_chunk=False, serialize=False)

    async def _execute_entry_point(self,
                                   entry_point: Callable,
                                   req: UCompletionRequest,
                                   raw_req: Request,
                                   hold_headers_until_first_chunk: bool,
                                   *,
                                   serialize: bool,
                                   guard_responses: bool = True):
        hooks: Optional[RawRequestResponseHooks] = None
        try:
            hooks = self._prepare_request(req, raw_req)
            await self._refuse_prompt_embeds_parts(req, raw_req)
            response_or_generator = await self._run_entry_point(
                entry_point,
                req,
                hooks,
                raw_req,
                hold_headers_until_first_chunk,
                guard_responses=guard_responses)
            self._finish_request(req, hooks)
            if serialize:
                return self._serialize_response(req, response_or_generator)
            return response_or_generator
        except _ClientDisconnected:
            # The upstream stream is already closed; end the request
            # quietly instead of raising into the ASGI server.
            return Response(status_code=_CLIENT_CLOSED_REQUEST_STATUS)
        except Exception as e:
            # Usually raises; returns a Response for worker errors that
            # carry a machine-readable code (context_length_exceeded).
            return self._finish_failed_request(e, req, hooks)

    def _prepare_request(self, req: UCompletionRequest,
                         raw_req: Request) -> RawRequestResponseHooks:
        """Account for a request and check it before any worker is involved.

        Counts the request, applies the chat-template permission (HTTPException
        400), resolves the conversation identity from the headers and builds
        the per-request hooks.
        """
        self._perf_metrics_collector.total_requests.inc()
        if req.stream:
            self._perf_metrics_collector.stream_requests.inc()
        else:
            self._perf_metrics_collector.nonstream_requests.inc()
        try:
            ensure_request_chat_template_allowed(
                req, self._allow_request_chat_template)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        self._extract_conversation_id(
            req, raw_req,
            self._config.conversation_affinity_header_for_subagents)
        return self.response_hooks_cls(
            raw_req, self._perf_metrics_collector.queue_latency_seconds,
            self._collect_perf_metrics)

    async def _refuse_prompt_embeds_parts(self, req: UCompletionRequest,
                                          raw_req: Request) -> None:
        """Refuse chat prompt_embeds parts with an HTTPException 400.

        The raw body is checked too: a part in a tool message is hidden from
        the validated request and would be dropped from the forwarded copy.
        """
        if isinstance(req, ChatCompletionRequest) and (
                has_prompt_embeds_parts(req.messages)
                or await raw_body_has_prompt_embeds(raw_req)):
            raise HTTPException(
                status_code=400,
                detail="Disaggregated server does not support prompt_embeds")

    async def _run_entry_point(
            self,
            entry_point: Callable,
            req: UCompletionRequest,
            hooks: RawRequestResponseHooks,
            raw_req: Request,
            hold_headers_until_first_chunk: bool = True,
            *,
            guard_responses: bool = True
    ) -> UCompletionResponseOrGenerator:
        """Run the service and, when holding headers, start its stream first.

        When ``guard_responses`` is true, a streamed ``ResponsesRequest`` is
        guarded with ``guard_responses_stream`` so an early failure ends with an
        SSE ``error`` event. When ``hold_headers_until_first_chunk`` is true,
        the first chunk is pulled via ``_start_stream``. Returns a typed
        response for non-streaming requests, or an async generator of the
        worker's raw SSE bytes.
        """
        response_or_generator = await entry_point(req, hooks)
        if req.stream:
            stream = response_or_generator
            if isinstance(req, ResponsesRequest) and guard_responses:
                # A relayed Responses stream that fails ends with an `error`
                # event, even before its first frame.
                stream = guard_responses_stream(stream, stream_error_event)
            if hold_headers_until_first_chunk:
                # Hold the headers until the first chunk: a chat or completion
                # stream that fails before it becomes an HTTP error, not a 200
                # whose body is cut off. Anthropic and early-open Responses
                # streams open and guard their streams themselves.
                stream = await self._start_stream(stream, raw_req)
            return stream
        return response_or_generator

    def _finish_request(self, req: UCompletionRequest,
                        hooks: RawRequestResponseHooks) -> None:
        """Account for a request the service answered."""
        self._perf_metrics_collector.total_responses.inc()

    def _finish_failed_request(
            self, error: Exception, req: UCompletionRequest,
            hooks: Optional[RawRequestResponseHooks]) -> Optional[Response]:
        """Answer a failed request through _handle_exception.

        Must be called while ``error`` is being handled: _handle_exception logs
        with traceback.format_exc(). Raises HTTPException in most cases, returns
        a JSONResponse for worker errors that carry a machine-readable code, and
        returns None after an engine fatal error (SIGINT already sent).
        """
        return self._handle_exception(error)

    def _serialize_response(
            self, req: UCompletionRequest,
            response_or_generator: UCompletionResponseOrGenerator) -> Response:
        """The HTTP response of the OpenAI routes."""
        if req.stream:
            return StreamingResponse(
                content=response_or_generator,
                media_type="text/event-stream")
        if isinstance(response_or_generator, AsyncGenerator):
            raise TypeError(
                "Unexpected async generator for non-streaming response")
        # by_alias: e.g. text.format.schema goes out under its wire name.
        response = redact_response_opaque_state(response_or_generator)
        return JSONResponse(content=response.model_dump(by_alias=True))

    async def openai_responses(self, request: ResponsesRequest,
                               raw_request: Request) -> Response:
        """Serve Responses through the disaggregated pipeline.

        A streamed request whose pipeline is still running after
        _RESPONSES_STREAM_START_WAIT_S is answered from here at once; see
        _responses_stream_when_done. One whose pipeline answers within the
        wait has the generation worker's stream relayed as it is; should that
        stream fail before its terminal event, the relay ends with error and
        response.failed (_guard_relayed_responses_stream).
        """
        responses = self._wrap_entry_point(self._service.openai_responses,
                                           ResponsesRequest)
        return await responses(request, raw_request)

    async def _serve_early_open_responses_stream(
            self, request: ResponsesRequest,
            start_pipeline: Callable[[], Awaitable[Response]]) -> Response:
        """Run a streamed Responses pipeline and open the stream if it waits."""
        pipeline = asyncio.ensure_future(start_pipeline())
        try:
            await asyncio.wait((pipeline, ),
                               timeout=_RESPONSES_STREAM_START_WAIT_S)
        except asyncio.CancelledError:
            # Cancelling the request cancels its pipeline and closes any
            # stream it may have already returned before wait resumed.
            await _close_responses_pipeline(pipeline)
            raise
        try:
            # The opening names request.request_id, the id every worker is sent
            # (_encode_request_body) and answers under; so do the error and
            # response.failed events that end a stream cut before its terminal
            # event, relayed or not.
            processor = ResponsesStreamingProcessor(
                request=request,
                sampling_params=request.to_sampling_params(),
                model_name=request.model)
            opening = processor.get_initial_responses()
        except ValueError:
            # The opening is built from the request alone; a request it cannot
            # be built from is answered when its pipeline answers, and its
            # relayed stream, if cut, ends on the bare error event.
            try:
                answer = await pipeline
            except asyncio.CancelledError:
                await _close_responses_pipeline(pipeline)
                raise
            return _guard_relayed_responses_stream(answer, pipeline,
                                                   stream_error_event)
        if pipeline.done():
            return _guard_relayed_responses_stream(
                pipeline.result(), pipeline, processor.get_stream_failed_events)
        # keep_responses_stream_alive repeats the opening's response.in_progress
        # whenever the stream is silent, as it is while the pipeline runs.
        return _ResponsesStreamingResponse(
            pipeline=pipeline,
            content=keep_responses_stream_alive(
                self._responses_stream_when_done(processor, opening,
                                                 pipeline)))

    async def _responses_stream_when_done(
            self, processor: ResponsesStreamingProcessor, opening: list[str],
            pipeline: asyncio.Future) -> AsyncIterator[str]:
        """The stream of a Responses request whose pipeline outlasted the start wait.

        ``opening`` is the request's response.created and response.in_progress,
        and the pipeline's stream follows it without the worker's own
        response.created and response.in_progress events (relay_after_opening),
        so that every keepalive the client gets repeats ``opening``'s
        response.in_progress. The status line is already out, so a pipeline
        that fails ends the stream with error and response.failed, which carry
        the message of its error response, and for an over-length rejection
        its code, context_length_exceeded (_error_response_failure); so does a
        pipeline's stream that fails before its terminal event. A stream
        abandoned before the pipeline answers, as when the client disconnects,
        cancels the pipeline.
        """
        answer: Optional[Response] = None
        try:
            for frame in opening:
                yield frame
            try:
                answer = await pipeline
            except HTTPException as e:
                failure = (STREAM_TERMINATION_UPSTREAM_ERROR, str(e.detail))
            else:
                failure = (None if isinstance(answer, StreamingResponse) else
                           _error_response_failure(answer))
        finally:
            pipeline.cancel()
        if failure is not None:
            cause, detail = failure
            for frame in processor.get_stream_failed_events(
                    cause, detail, len(opening)):
                yield frame
            return
        assert isinstance(answer, StreamingResponse)
        # Relay first so a mid-frame worker disconnect discards the truncated
        # payload instead of closing it with a delimiter; the outer guard then
        # appends error and response.failed numbered after the last valid event.
        frames = guard_responses_stream(
            relay_after_opening(answer.body_iterator, len(opening)),
            lambda cause, detail, relayed: processor.get_stream_failed_events(
                cause, detail, len(opening) + relayed),
        )
        try:
            async for frame in frames:
                yield frame
        except Exception:  # noqa: BLE001 - the guard has reported it
            # The guard has logged the failure and sent error and
            # response.failed, unless the terminal event had gone out: either
            # way the response is over, and so is the stream.
            return
        finally:
            await frames.aclose()

    @staticmethod
    async def _start_stream(
            stream: AsyncGenerator[str | bytes, None],
            raw_request: Request) -> AsyncGenerator[str | bytes, None]:
        """Pull a relayed stream's first chunk before the response headers go out.

        A worker that fails before its first chunk then raises here and becomes an
        HTTP error response instead of a 200 whose body is cut off. The returned
        relay is already started, so closing it before its first chunk still closes
        `stream` and releases the request's routing state.

        Args:
            stream: The relayed response stream from the disaggregated service.
            raw_request: The client request whose disconnect cancels the wait.

        Returns:
            `stream` itself when it is already exhausted; otherwise a started
            relay that yields the first chunk and then the rest of `stream`.

        Raises:
            _ClientDisconnected: The client left before the first chunk;
                `stream` is closed.
        """
        async def wait_for_disconnect() -> None:
            while True:
                message = await raw_request.receive()
                if message["type"] == "http.disconnect":
                    return

        first_chunk_task = asyncio.ensure_future(anext(stream))
        disconnect_task = asyncio.create_task(wait_for_disconnect())
        handed_off = False
        try:
            done, _ = await asyncio.wait(
                (first_chunk_task, disconnect_task),
                return_when=asyncio.FIRST_COMPLETED)
            if disconnect_task in done:
                disconnect_task.result()
                raise _ClientDisconnected()
            try:
                first_chunk = first_chunk_task.result()
            except StopAsyncIteration:
                return stream

            disconnect_task.cancel()
            await asyncio.gather(disconnect_task, return_exceptions=True)

            async def relay() -> AsyncGenerator[str | bytes, None]:
                async with aclosing(stream):
                    yield b""  # Consumed below to enter the cleanup scope.
                    yield first_chunk
                    async for chunk in stream:
                        yield chunk

            relayed = relay()
            await anext(relayed)
            handed_off = True
            return relayed
        finally:
            if not handed_off:
                for task in (first_chunk_task, disconnect_task):
                    if not task.done():
                        task.cancel()
                # A generator cannot be closed while its first anext is running.
                await asyncio.gather(first_chunk_task,
                                     disconnect_task,
                                     return_exceptions=True)
                await stream.aclose()

    @route_dialect(ANTHROPIC)
    async def anthropic_messages(self, request: AnthropicMessagesRequest,
                                 raw_request: Request) -> Response:
        """Serve Anthropic Messages through the disaggregated chat pipeline."""
        return await self._anthropic_messages_serving.create_message(
            request, RequestContext.from_http(raw_request))

    async def get_model(self) -> Response:
        """List the served model, as a context worker reports it."""
        try:
            return JSONResponse(
                content=(await self._service.get_model()).model_dump())
        except aiohttp.ClientResponseError as error:
            status, message = error.status or 500, _upstream_error_message(
                error)
        except (RuntimeError, ValueError) as error:
            # No context worker yet; the client may retry.
            status, message = 503, str(error)
        return JSONResponse(
            status_code=status,
            content=ErrorResponse(
                message=message,
                type=("invalid_request_error"
                      if 400 <= status < 500 else "api_error"),
                code=status,
            ).model_dump())

    @route_dialect(ANTHROPIC)
    async def anthropic_count_tokens(
            self, request: AnthropicCountTokensRequest) -> Response:
        """Count Anthropic input tokens on a context worker."""
        try:
            response = await self._service.anthropic_count_tokens(request)
        except aiohttp.ClientResponseError as error:
            error_type = ("invalid_request_error"
                          if 400 <= error.status < 500 else "api_error")
            return anthropic_error_response(_upstream_error_message(error),
                                            error_type, error.status or 500)
        except (RuntimeError, ValueError) as error:
            # Raised when the cluster is not ready or has no context worker;
            # 503 tells the caller to retry rather than to fix the request.
            return anthropic_error_response(str(error), "api_error", 503)
        return JSONResponse(content=response.model_dump())

    def _handle_exception(self, exception):
        if isinstance(exception, CppExecutorError):
            logger.error("CppExecutorError: ", traceback.format_exc())
            record_termination_observation(
                TerminalOutcome(
                    termination_kind="worker_failure",
                    component="disagg_worker",
                    reporting_source="supervisor",
                    exit_code_known=False,
                ))
            signal.raise_signal(signal.SIGINT)
        elif isinstance(exception, aiohttp.ClientResponseError):
            self._perf_metrics_collector.http_exceptions.inc()
            status = exception.status or 502
            logger.error(
                f"Upstream HTTP error {status} "
                f"{sanitize_opaque_state_text(str(exception.message))}: ",
                sanitize_opaque_state_text(traceback.format_exc()))
            # exception.message is the worker's raw response body (up to 2048
            # chars, built in openai_client.post_json/_send_request). Forwarding
            # it verbatim publishes the worker's URL and internals to every
            # caller, so it goes through the same unwrapping the Anthropic
            # route uses. This branch is shared with /v1/completions and
            # /v1/chat/completions, so those get the same treatment.
            message = _upstream_error_message(exception)
            if is_context_length_exceeded_message(message):
                # The worker tagged this rejection with the machine-readable
                # code "context_length_exceeded" (openai_server.py,
                # create_error_response). HTTPException would flatten it to
                # {"detail": message}, dropping the code, so re-emit the
                # worker's error envelope. Detection is by message text, the
                # same way the worker itself detects it: only the string is
                # guaranteed to survive the hops.
                return JSONResponse(status_code=status,
                                    content=ErrorResponse(
                                        message=message,
                                        type="BadRequestError",
                                        code=CONTEXT_LENGTH_EXCEEDED_CODE,
                                    ).model_dump())
            raise HTTPException(status_code=status,
                                detail=message) from exception
        elif isinstance(exception, HTTPException):
            self._perf_metrics_collector.http_exceptions.inc()
            redacted_detail = redact_opaque_state_detail(exception.detail)
            logger.error(
                f"HTTPException {exception.status_code} {redacted_detail}: ",
                sanitize_opaque_state_text(traceback.format_exc()))
            if redacted_detail is not exception.detail:
                raise HTTPException(status_code=exception.status_code,
                                    detail=redacted_detail,
                                    headers=exception.headers) from exception
            raise exception
        elif isinstance(exception, NoGenerationSeatError):
            # Overload (no generation seat in time, or shutdown): the client
            # should retry, so 503 without a traceback.
            self._perf_metrics_collector.http_exceptions.inc()
            logger.warning(f"Generation request rejected: {exception}")
            raise HTTPException(status_code=503, detail=str(exception)) from exception
        elif isinstance(exception, UnusedChatTemplateKwargsError):
            # Raised while this server tokenizes a chat request for routing.
            # It is a client mistake (a chat_template_kwargs key the template
            # never reads), not a server fault, so it must not fall through to
            # the generic 500 below.
            self._perf_metrics_collector.http_exceptions.inc()
            raise HTTPException(status_code=400, detail=str(exception)) from exception
        else:
            self._perf_metrics_collector.internal_errors.inc()
            logger.error("Internal server error: ",
                         sanitize_opaque_state_text(traceback.format_exc()))
            raise HTTPException(
                status_code=500,
                detail="Internal server error "
                f"{sanitize_opaque_state_text(str(exception))}")


    async def health(self) -> Response:
        if not await self._coordinator.is_ready():
            return Response(status_code=503)
        return Response(status_code=200)

    async def cluster_info(self) -> JSONResponse:
        if (isinstance(self._coordinator, CoordinatorClient)
                and self._config.internal_request_auth_key):
            # When coordinator authentication is enabled, the fleet's public port
            # reports readiness only; worker topology stays on the authenticated
            # coordinator port.
            return JSONResponse(
                content={"is_ready": await self._coordinator.is_ready()})
        # Fleet negotiation is internal to the coordinator and its workers.
        info = await self._coordinator.cluster_info()
        info.pop("local_generation_owner_pid", None)
        return JSONResponse(content=info)

    async def version(self) -> JSONResponse:
        return JSONResponse(content={"version": VERSION})

    async def __call__(self,
                       host: str,
                       port: int,
                       sockets: list[socket.socket] | None = None):
        coordinator = self._coordinator
        if isinstance(coordinator, DisaggCoordinatorService):
            def watcher(server: uvicorn.Server):
                return self._fail_seat_waiters_at_shutdown(server, coordinator)

            startup_failure = None
        else:
            watcher = None
            startup_failure = "Disaggregated fleet worker failed to start"
        await serve_uvicorn(
            self.app,
            host=host,
            port=port,
            sockets=sockets,
            log_level=logger.level,
            timeout_keep_alive=self._config.server_keep_alive_timeout,
            after_start=watcher,
            propagate_task_error=False,
            startup_failure_message=startup_failure)

    async def _fail_seat_waiters_at_shutdown(self, server: uvicorn.Server,
                                             coordinator: DisaggCoordinatorService) -> None:
        """Fail the requests waiting for a generation seat once shutdown begins.

        uvicorn's graceful shutdown waits for every request in flight, so the
        lifespan teardown that also fails them would run only after they got a
        seat or their KV transfer deadline (as in ``CoordinatorServer``).
        """
        while not server.should_exit:
            await asyncio.sleep(SHUTDOWN_POLL_S)
        await coordinator.fail_seat_waiters()

    async def _sync_server_clock(self, server: str):
        """ Sync the ctx/gen server's steady clock with the disagg-server's steady clock (in case NTP service is not running).

        The offset is estimated with the NTP algorithm from an HTTP round trip,
        so its error is bounded by half the round-trip delay: a round trip whose
        two legs are asymmetric is indistinguishable from a clock offset. The
        handshake runs while the ctx/gen servers are still finishing startup, so
        a single sample regularly lands on a stalled event loop and yields tens
        of milliseconds of pure error, which is then baked into every perf-metric
        timestamp those servers report.

        Two mitigations, both standard NTP practice:

        * Probe ``_CLOCK_SYNC_PROBES`` times and keep the sample with the
          smallest delay (NTP's clock filter). The least-delayed round trip is
          the most symmetric one, so it carries the least error. A throwaway
          warm-up request first keeps DNS resolution and connection setup --
          which are paid entirely on the outbound leg -- out of the samples.
        * Skip the adjustment entirely when even the best sample is delayed by
          more than ``_CLOCK_SYNC_MAX_DELAY_SECONDS``. Past that point the
          estimate is worth less than the zero it would replace: co-located
          servers share CLOCK_MONOTONIC and are already exactly aligned, and a
          cross-host deployment running NTP is aligned to well under a
          millisecond.
        """
        async def query_steady_clock_offset(session: aiohttp.ClientSession, server_url: str) -> tuple[Optional[float], Optional[float]]:
            try:
                originate_ts = get_steady_clock_now_in_seconds()
                async with session.get(server_url) as response:
                    destination_ts = get_steady_clock_now_in_seconds()
                    if response.status == 200:
                        response_content = await response.json()
                        # Compute the steady clock timestamp difference using the NTP clock synchronization algorithm. https://en.wikipedia.org/wiki/Network_Time_Protocol#Clock_synchronization_algorithm
                        receive_ts = response_content['receive_ts']
                        transmit_ts = response_content['transmit_ts']
                        delay = (destination_ts - originate_ts) - (transmit_ts - receive_ts)
                        offset = ((receive_ts - originate_ts) + (transmit_ts - destination_ts)) / 2
                        return delay, offset
                    else:
                        return None, None
            except Exception:
                return None, None

        async def set_steady_clock_offset(session: aiohttp.ClientSession, server_url: str, offset: float) -> None:
            payload = {"offset": offset}
            async with session.post(server_url, json=payload) as response:
                if response.status != 200:
                    logger.warning(f"Cannot set disagg server steady clock offset for server {server_url}, the perf metrics timestamps could be mis-aligned")

        async def align_steady_clock_offset(session: aiohttp.ClientSession, server_url: str) -> None:
            # Warm-up probe: DNS resolution and connection setup are paid on the
            # outbound leg only, so folding them into a measured sample biases
            # the offset by half their cost. Its result is deliberately dropped.
            await query_steady_clock_offset(session, server_url)

            # NTP clock filter: keep the least-delayed round trip, since it is
            # the most symmetric one and hence carries the least error. Stop as
            # soon as a sample is conclusive so a healthy server costs one probe.
            best = None
            probes = 0
            deadline = get_steady_clock_now_in_seconds() + _CLOCK_SYNC_TOTAL_BUDGET_SECONDS
            for _ in range(_CLOCK_SYNC_PROBES):
                probes += 1
                sample = await query_steady_clock_offset(session, server_url)
                if sample[0] is None or sample[1] is None:
                    # The server is unreachable or erroring; retrying it four
                    # more times only delays startup for every later server.
                    break
                if best is None or sample[0] < best[0]:
                    best = sample
                if best[0] <= _CLOCK_SYNC_GOOD_DELAY_SECONDS:
                    break
                if get_steady_clock_now_in_seconds() >= deadline:
                    break
            if best is None:
                logger.warning(f"Unable to measure steady clock offset for {server_url}; skipping adjustment")
                return

            delay, offset = best
            logger.info(f'Server: {server_url}, delay: {delay} second, offset: {offset} second '
                        f'(best of {probes} probes)')
            if delay > _CLOCK_SYNC_MAX_DELAY_SECONDS:
                logger.warning(
                    f"Steady clock handshake with {server_url} was too slow to be conclusive "
                    f"(best round-trip delay {delay * 1e3:.1f} ms > {_CLOCK_SYNC_MAX_DELAY_SECONDS * 1e3:.1f} ms); "
                    f"the offset estimate is only accurate to +/-{delay / 2 * 1e3:.1f} ms, so it is discarded "
                    "rather than applied. Perf-metric timestamps stay on each server's own steady clock.")
                return
            # Negate the offset so that worker servers can adjust their steady clock by adding the new offset
            await set_steady_clock_offset(session, server_url, -offset)

        server_url = f"{_server_base_url(server)}/steady_clock_offset"

        try:
            async with aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(limit=0, limit_per_host=0, force_close=True),
                timeout=aiohttp.ClientTimeout(total=min(
                    self._req_timeout_secs,
                    _CLOCK_SYNC_REQUEST_TIMEOUT_SECONDS))) as session:
                await align_steady_clock_offset(session, server_url)
        except (aiohttp.ClientError, OSError) as e:
            logger.warning(f"Unable to align steady clock offset for {server_url}: {e}; skipping adjustment")
