# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GenerationExecutor proxy talking to an external trtllm.engine.v1 server over gRPC."""

from __future__ import annotations

import asyncio
import concurrent.futures
import ipaddress
import math
import os
import re
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

import grpc
from google.protobuf.message import Message as ProtoMessage

from tensorrt_llm.contracts.engine.v1 import bindings as pb
from tensorrt_llm.contracts.engine.v1 import wire_codec
from tensorrt_llm.executor import (
    DEFAULT_REQUEST_PRIORITY,
    EngineDeadError,
    GenerationExecutor,
    GenerationRequest,
    GenerationResult,
    PostprocWorkerConfig,
)
from tensorrt_llm.executor.utils import ErrorResponse, ResponseWrapper, is_llm_response
from tensorrt_llm.executor.zmq_wire.codec import ZmqStepResponse, _decode_frame_rows
from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache
from tensorrt_llm.llmapi.engine_client.grpc.control import (
    ControlClient,
    iteration_stats_proto_to_native,
    load_info_proto_to_iteration_stat,
)
from tensorrt_llm.llmapi.engine_client.grpc.errors import (
    EngineClientError,
    EngineStartupError,
    EngineUnavailableError,
    EngineUnsupportedError,
    redact_addresses,
)
from tensorrt_llm.llmapi.engine_client.grpc.request_mapper import (
    RequestMapper,
    apply_prompt_truncation,
)
from tensorrt_llm.llmapi.engine_client.grpc.session import RequestStream, SessionClient
from tensorrt_llm.llmapi.engine_client.zmq_wire import finalize_step_responses
from tensorrt_llm.llmapi.utils import AsyncQueue, _SyncQueue
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import BaseLlmArgs
    from tensorrt_llm.llmapi.tokenizer import TokenizerBase

__all__ = [
    "DEFAULT_CONTROL_TIMEOUT_S",
    "DEFAULT_ENGINE_LOST_TIMEOUT_S",
    "DEFAULT_READY_TIMEOUT_S",
    "GenerationExecutorGrpcProxy",
    "HEALTH_POLL_SECONDS",
    "parse_engine_timeout_env",
    "validate_engine_endpoint",
]

DEFAULT_READY_TIMEOUT_S = 1800.0
DEFAULT_CONTROL_TIMEOUT_S = 5.0
DEFAULT_ENGINE_LOST_TIMEOUT_S = 30.0
HEALTH_POLL_SECONDS = 5.0

_T = TypeVar("_T")
_HOST_RE = re.compile(r"[A-Za-z0-9._-]+")
_DEFAULT_CHANNEL_OPTIONS: tuple[tuple[str, int], ...] = (
    ("grpc.max_send_message_length", 64 << 20),
    ("grpc.max_receive_message_length", 64 << 20),
    ("grpc.keepalive_time_ms", 30_000),
    ("grpc.keepalive_timeout_ms", 10_000),
    ("grpc.keepalive_permit_without_calls", 1),
    ("grpc.http2.max_pings_without_data", 0),
    ("grpc.http2.bdp_probe", 1),
    ("grpc.http2.lookahead_bytes", 4 * 1024 * 1024),
)


def _is_valid_port(port_str: str) -> bool:
    return port_str.isascii() and port_str.isdigit() and 0 < int(port_str) < 65536


def _is_valid_host_port(host_port: str) -> bool:
    host, sep, port = host_port.rpartition(":")
    if not sep or not host:
        return False
    if host.startswith("[") and host.endswith("]"):
        try:
            ipaddress.IPv6Address(host[1:-1])
            valid_host = True
        except ValueError:
            valid_host = False
    else:
        valid_host = _HOST_RE.fullmatch(host) is not None
    return valid_host and _is_valid_port(port)


def _is_valid_ipv4_port(host_port: str) -> bool:
    host, sep, port = host_port.rpartition(":")
    if not sep or not host or not _is_valid_port(port):
        return False
    try:
        ipaddress.IPv4Address(host)
    except ValueError:
        return False
    return True


def _is_valid_ipv6_port(host_port: str) -> bool:
    host, sep, port = host_port.rpartition(":")
    if not sep or not host.startswith("[") or not host.endswith("]") or not _is_valid_port(port):
        return False
    try:
        ipaddress.IPv6Address(host[1:-1])
    except ValueError:
        return False
    return True


def validate_engine_endpoint(raw_endpoint: str) -> str:
    """Validate and return a normalized ``TLLM_ENGINE_ENDPOINT`` target string."""
    endpoint = raw_endpoint.strip()
    if not endpoint:
        raise ValueError("TLLM_ENGINE_ENDPOINT must not be empty")
    if any(ch.isspace() for ch in endpoint):
        valid = False
    elif endpoint.startswith("unix:///"):
        valid = len(endpoint[len("unix:///") :].lstrip("/")) > 0
    elif endpoint.startswith("unix:"):
        rest = endpoint[len("unix:") :]
        valid = len(rest) > 0 and not rest.startswith("//")
    elif endpoint.startswith("unix-abstract:"):
        valid = len(endpoint[len("unix-abstract:") :]) > 0
    elif endpoint.startswith("dns:///"):
        valid = _is_valid_host_port(endpoint[len("dns:///") :])
    elif endpoint.startswith("ipv4:"):
        parts = endpoint[len("ipv4:") :].split(",")
        valid = bool(parts) and all(_is_valid_ipv4_port(p) for p in parts)
    elif endpoint.startswith("ipv6:"):
        parts = endpoint[len("ipv6:") :].split(",")
        valid = bool(parts) and all(_is_valid_ipv6_port(p) for p in parts)
    else:
        valid = _is_valid_host_port(endpoint)
    if not valid:
        raise ValueError(
            "TLLM_ENGINE_ENDPOINT must be host:port (with an IPv6 host in brackets "
            "as in [::1]:8000), dns:///host:port, ipv4:/ipv6: or unix:///path, got "
            f"{endpoint!r}"
        )
    return endpoint


def parse_engine_timeout_env(env_name: str, default: float) -> float:
    """Parse a positive finite timeout from an environment variable, or return ``default``."""
    raw = os.getenv(env_name)
    if raw is None:
        return default
    stripped = raw.strip()
    if not stripped:
        raise ValueError(f"{env_name} must be a finite number greater than 0, got {raw!r}")
    try:
        value = float(stripped)
    except ValueError as exc:
        raise ValueError(f"{env_name} must be a finite number greater than 0, got {raw!r}") from exc
    if not (0.0 < value < float("inf")):
        raise ValueError(f"{env_name} must be a finite number greater than 0, got {raw!r}")
    return value


def _sanitize_non_finite(value: object) -> object:
    """Recursively drop dict entries / list items whose float value is NaN or Inf."""
    if isinstance(value, dict):
        cleaned: dict[object, object] = {}
        for k, v in value.items():
            if isinstance(v, float) and not math.isfinite(v):
                continue
            cleaned[k] = _sanitize_non_finite(v)
        return cleaned
    if isinstance(value, list):
        return [
            _sanitize_non_finite(item)
            for item in value
            if not (isinstance(item, float) and not math.isfinite(item))
        ]
    return value


class _GrpcStatsAsyncIterable:
    """Async iterable returned by ``GenerationExecutorGrpcProxy.aget_stats``."""

    def __init__(self, proxy: GenerationExecutorGrpcProxy, timeout: float) -> None:
        self._proxy = proxy
        self._timeout = timeout

    def __aiter__(self) -> AsyncIterator[dict[str, object]]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[dict[str, object]]:
        for entry in await self._proxy._aget_stats_entries(self._timeout):
            yield entry


class GenerationExecutorGrpcProxy(GenerationExecutor):
    """GenerationExecutor proxy backed by ``trtllm.engine.v1`` over gRPC.

    Runs a dedicated background asyncio thread hosting the ``grpc.aio`` channel,
    ``ControlClient``, ``SessionClient``, and health watcher. Synchronous executor
    methods dispatch onto that loop via ``run_coroutine_threadsafe`` /
    ``call_soon_threadsafe`` and deliver responses into each ``GenerationResult.queue``.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        tokenizer: TokenizerBase | object | None = None,
        llm_args: BaseLlmArgs | object | None = None,
        hf_model_dir: Path | str | None = None,
        tokenizer_dir: Path | str | None = None,
        postproc_worker_config: PostprocWorkerConfig | None = None,
        is_llm_executor: bool | None = None,
        ready_timeout: float | None = None,
        control_timeout: float | None = None,
        engine_lost_timeout: float = DEFAULT_ENGINE_LOST_TIMEOUT_S,
        health_poll_interval: float = HEALTH_POLL_SECONDS,
        want_iteration_stats: bool = False,
        check_tokenizer_fingerprint: bool = True,
        grpc_options: Sequence[tuple[str, object]] = (),
        wait_ready: bool = True,
        start_health_watcher: bool = True,
        on_engine_lost: Callable[[GenerationExecutorGrpcProxy], None] | None = None,
    ) -> None:
        # Initialize minimal teardown attributes before validation so __del__ -> shutdown()
        # is safe even when __init__ raises early.
        self._closing = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._channel: grpc.aio.Channel | None = None
        self._control: ControlClient | None = None
        self._session: SessionClient | None = None
        self._health_task: asyncio.Task[None] | None = None
        self._ack_tasks: set[asyncio.Task[None]] = set()
        self._results: dict[int, GenerationResult] = {}
        self._results_lock = threading.Lock()
        self._client_id_lock = threading.Lock()
        self._client_to_handle: dict[int, int] = {}
        self._handle_to_client: dict[int, int] = {}
        self._wire_decode_logged_handles: set[int] = set()
        self._engine_dead = False
        self._engine_lost_notified = False
        self._healthy = False
        self._verified_ready = False
        self._reconnecting = False
        self._cap_notice_gen = 0
        self._server_info_cache: ProtoMessage | None = None
        self._mapper: RequestMapper | None = None
        self._capabilities = CapabilityCache()
        self._last_iter_seen_by_rank: dict[int | None, int] = {}
        self._last_load_stat_key: tuple[int, int, int, int] | None = None
        self.doing_shutdown = False
        self._fatal_error: BaseException | None = None

        postproc_worker_config = postproc_worker_config or PostprocWorkerConfig()
        if postproc_worker_config.enabled:
            raise ValueError(
                "TLLM_ENGINE_ENDPOINT runs inline detokenization and does not support "
                "num_postprocess_workers > 0"
            )

        self.endpoint = validate_engine_endpoint(endpoint)
        self._tokenizer = tokenizer
        self._llm_args = llm_args
        self._hf_model_dir = str(hf_model_dir) if hf_model_dir is not None else ""
        self._tokenizer_dir = str(tokenizer_dir) if tokenizer_dir is not None else ""
        self._ready_timeout = (
            float(ready_timeout)
            if ready_timeout is not None
            else parse_engine_timeout_env("TLLM_ENGINE_READY_TIMEOUT", DEFAULT_READY_TIMEOUT_S)
        )
        self._control_timeout = (
            float(control_timeout)
            if control_timeout is not None
            else parse_engine_timeout_env("TLLM_ENGINE_CONTROL_TIMEOUT", DEFAULT_CONTROL_TIMEOUT_S)
        )
        if not (0.0 < self._ready_timeout < float("inf")):
            raise ValueError(
                f"ready_timeout must be a finite number greater than 0, got {self._ready_timeout!r}"
            )
        if not (0.0 < self._control_timeout < float("inf")):
            raise ValueError(
                f"control_timeout must be a finite number greater than 0, got {self._control_timeout!r}"
            )
        self._engine_lost_timeout = float(engine_lost_timeout)
        self._health_poll_interval = float(health_poll_interval)
        self._want_iteration_stats = bool(want_iteration_stats)
        self._check_fingerprint = bool(check_tokenizer_fingerprint)
        self._grpc_options: list[tuple[str, object]] = list(grpc_options)
        self._on_engine_lost = on_engine_lost

        super().__init__(
            num_postprocess_workers=0,
            postprocess_tokenizer_dir=None,
            is_llm_executor=is_llm_executor,
        )

        self._start_event_loop_thread()
        try:
            self._run_coro_sync(
                self._async_start(
                    wait_ready=wait_ready,
                    start_health_watcher=start_health_watcher,
                ),
                timeout=self._ready_timeout + self._control_timeout + 15.0,
            )
        except BaseException:
            self.shutdown()
            raise

    @property
    def capabilities(self) -> CapabilityCache:
        return self._capabilities

    def _start_event_loop_thread(self) -> None:
        ready_evt = threading.Event()
        start_error: list[BaseException] = []

        def _thread_main() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            ready_evt.set()
            try:
                loop.run_forever()
            finally:
                try:
                    pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                    for task in pending:
                        task.cancel()
                    if pending:
                        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                    loop.run_until_complete(loop.shutdown_asyncgens())
                except Exception as exc:
                    logger.debug(f"gRPC proxy event loop teardown error (ignored): {exc!r}")
                finally:
                    loop.close()

        thread = threading.Thread(
            target=_thread_main,
            name="grpc_proxy_event_loop",
            daemon=True,
        )
        self._thread = thread
        try:
            thread.start()
        except BaseException as exc:
            start_error.append(exc)
            raise
        ready_evt.wait()
        if start_error:
            raise start_error[0]

    def _run_coro_sync(self, coro: Awaitable[_T], *, timeout: float | None = None) -> _T:
        loop = self._loop
        if loop is None or loop.is_closed():
            close_fn = getattr(coro, "close", None)
            if callable(close_fn):
                close_fn()
            raise EngineUnavailableError("gRPC proxy event loop is not running")
        try:
            fut: concurrent.futures.Future[_T] = asyncio.run_coroutine_threadsafe(coro, loop)
        except RuntimeError as exc:
            close_fn = getattr(coro, "close", None)
            if callable(close_fn):
                close_fn()
            raise EngineUnavailableError("gRPC proxy event loop is not running") from exc
        try:
            return fut.result(timeout=timeout)
        except (TimeoutError, concurrent.futures.TimeoutError):
            fut.cancel()
            raise

    async def _async_start(
        self,
        *,
        wait_ready: bool = True,
        start_health_watcher: bool = True,
    ) -> None:
        if self._channel is not None or self._session is not None:
            raise EngineClientError("GenerationExecutorGrpcProxy is already started")
        self._closing = False
        self._engine_lost_notified = False

        merged_opts: dict[str, object] = dict(_DEFAULT_CHANNEL_OPTIONS)
        merged_opts.update(self._grpc_options)
        all_opts = list(merged_opts.items())
        channel_max_send = 64 << 20
        raw_max_send = merged_opts.get("grpc.max_send_message_length")
        if (
            isinstance(raw_max_send, int)
            and not isinstance(raw_max_send, bool)
            and raw_max_send > 0
        ):
            channel_max_send = raw_max_send

        self._channel = grpc.aio.insecure_channel(self.endpoint, options=all_opts)
        self._control = ControlClient(self._channel, timeout=self._control_timeout)
        try:
            if wait_ready:
                await self._wait_until_ready()

            try:
                self._server_info_cache = await self._control.get_info(
                    timeout=self._control_timeout
                )
                self._capabilities.update(self._server_info_cache.capabilities)
            except grpc.aio.AioRpcError as exc:
                logger.debug(
                    f"GetInfo before SessionOpen failed ({exc.code().name}); "
                    "relying on SessionAccepted"
                )

            self._session = SessionClient(
                self._channel,
                endpoint=self.endpoint,
                capabilities=self._capabilities,
                want_iteration_stats=self._want_iteration_stats,
                accumulate_tokens=False,
                channel_max_send_bytes=channel_max_send,
                on_notice=self._on_session_notice,
                on_disconnect=self._on_session_disconnect,
                frame_sink=self._on_frame_rows,
            )
            await self._session.open(
                timeout=min(self._ready_timeout, max(self._control_timeout, 10.0))
            )
            if self._check_fingerprint and self._tokenizer is not None:
                self._capabilities.check_tokenizer_fingerprint(
                    self._tokenizer,
                    self._hf_model_dir or None,
                    tokenizer_dir=self._tokenizer_dir or None,
                    strict=True,
                )
        except BaseException:
            if self._session is not None:
                try:
                    await self._session.close(cancel_inflight=True)
                except Exception:
                    pass
                self._session = None
            if self._channel is not None:
                try:
                    await self._channel.close()
                except Exception:
                    pass
                self._channel = None
            self._control = None
            self._verified_ready = False
            self._reconnecting = False
            raise

        self._build_request_mapper()
        self._verified_ready = True
        self._reconnecting = False
        self._healthy = True
        if start_health_watcher:
            self._health_task = asyncio.create_task(
                self._watch_health(), name="grpc-proxy-health-watcher"
            )

    def _build_request_mapper(self) -> None:
        return_perf_metrics_default = bool(
            getattr(self._llm_args, "return_perf_metrics", False)
            if self._llm_args is not None
            else False
        )
        extra_eos = (
            list(self._capabilities.capabilities.model.eos_token_ids)
            if self._capabilities.capabilities.HasField("model")
            else []
        )
        self._mapper = RequestMapper(
            self._capabilities,
            tokenizer=self._tokenizer,
            extra_eos_token_ids=extra_eos,
            return_perf_metrics_default=return_perf_metrics_default,
        )

    async def _wait_until_ready(self) -> None:
        assert self._control is not None
        deadline = time.monotonic() + self._ready_timeout
        last_err = "engine not ready"
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise EngineStartupError(
                    f"Timed out waiting {self._ready_timeout:.1f}s for engine at "
                    f"{self.endpoint}: {last_err}"
                )
            try:
                rpc_timeout = min(self._control_timeout, 2.0, remaining)
                resp = await self._control.health(timeout=rpc_timeout)
                if resp.state in (
                    pb.control_pb2.HEALTH_STATE_SERVING,
                    pb.control_pb2.HEALTH_STATE_DEGRADED,
                ):
                    if time.monotonic() <= deadline:
                        return
                    raise EngineStartupError(
                        f"Timed out waiting {self._ready_timeout:.1f}s for engine at "
                        f"{self.endpoint}: readiness arrived after deadline"
                    )
                if resp.state == pb.control_pb2.HEALTH_STATE_DEAD:
                    raise EngineStartupError(
                        f"Engine at {self.endpoint} reported HEALTH_STATE_DEAD during startup"
                    )
                last_err = f"HealthState={resp.state}"
            except grpc.aio.AioRpcError as exc:
                last_err = f"{exc.code().name}: {exc.details()}"
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise EngineStartupError(
                    f"Timed out waiting {self._ready_timeout:.1f}s for engine at "
                    f"{self.endpoint}: {last_err}"
                )
            await asyncio.sleep(min(0.1, remaining))

    async def _on_session_reconnected(self) -> None:
        if self._control is not None:
            cap_gen_before = self._cap_notice_gen
            try:
                info_resp = await self._control.get_info(timeout=self._control_timeout)
                self._server_info_cache = info_resp
                if self._cap_notice_gen == cap_gen_before:
                    self._capabilities.update(info_resp.capabilities)
            except grpc.aio.AioRpcError:
                pass
        if self._closing:
            return
        if self._check_fingerprint and self._tokenizer is not None:
            self._capabilities.check_tokenizer_fingerprint(
                self._tokenizer,
                self._hf_model_dir or None,
                tokenizer_dir=self._tokenizer_dir or None,
                strict=True,
            )
        self._build_request_mapper()
        self._last_iter_seen_by_rank.clear()
        self._last_load_stat_key = None

    def _on_session_notice(self, notice: ProtoMessage) -> None:
        if notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD:
            if notice.message:
                logger.error("Engine reported ENGINE_DEAD notice: %s", notice.message)
            self._mark_engine_lost("Engine reported SESSION_NOTICE_KIND_ENGINE_DEAD")
        elif notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_DRAINING:
            self._healthy = False
        elif notice.kind == pb.session_pb2.SESSION_NOTICE_KIND_CAPABILITIES_CHANGED:
            self._cap_notice_gen += 1
            self._build_request_mapper()

    def _fail_all_pending_results(self, error: BaseException | str) -> None:
        """Deliver a terminal error to every pending GenerationResult so none hangs."""
        with self._results_lock:
            pending = list(self._results.items())
            self._results.clear()
            self._client_to_handle.clear()
            self._handle_to_client.clear()
            self._wire_decode_logged_handles.clear()

        if not pending:
            return

        async_queues_by_loop: dict[asyncio.AbstractEventLoop, list[_SyncQueue]] = {}
        for client_id, result in pending:
            item: EngineDeadError | ErrorResponse = (
                error
                if isinstance(error, EngineDeadError)
                else ErrorResponse(client_id, str(error), client_id)
            )
            queue = result.queue
            try:
                if isinstance(queue, _SyncQueue):
                    queue.put_nowait(item)
                    async_queues_by_loop.setdefault(queue.loop, []).append(queue)
                else:
                    queue.put(item)
            except Exception:
                pass

        for ev_loop, queues in async_queues_by_loop.items():
            try:
                _SyncQueue.notify_many(ev_loop, queues)
            except AsyncQueue.EventLoopShutdownError:
                logger.warning(
                    "grpc_proxy: EventLoopShutdownError because caller event loop is not running"
                )

    def _set_fatal_error(self, error: BaseException) -> None:
        super()._set_fatal_error(error)
        self._engine_dead = True
        self._fail_all_pending_results(EngineDeadError(error))

    def _on_session_disconnect(self, exc: BaseException | None) -> None:
        if not self._closing:
            self._healthy = False
            self._verified_ready = False
        reason = "Session stream disconnected"
        if isinstance(exc, grpc.aio.AioRpcError):
            reason = f"Session stream disconnected ({exc.code().name})"
        elif exc is not None:
            reason = f"Session stream disconnected ({type(exc).__name__})"
        safe_reason = redact_addresses(reason, self.endpoint)
        if self._engine_dead or self._fatal_error is not None:
            self._fail_all_pending_results(EngineDeadError(self._fatal_error))
        else:
            self._fail_all_pending_results(safe_reason)

    def _mark_engine_lost(self, reason: str, *, log_detail: str | None = None) -> None:
        if self._engine_lost_notified:
            return
        self._engine_lost_notified = True
        detail = log_detail if log_detail is not None else reason
        logger.error(f"GenerationExecutorGrpcProxy lost engine {self.endpoint}: {detail}")
        self._healthy = False
        self._verified_ready = False
        safe_reason = redact_addresses(reason, self.endpoint)
        self._set_fatal_error(RuntimeError(safe_reason))
        if self._on_engine_lost is not None:
            try:
                self._on_engine_lost(self)
            except Exception as cb_exc:
                logger.warning(f"on_engine_lost callback failed (ignored): {cb_exc!r}")

    async def _watch_health(self) -> None:
        lost_since: float | None = None
        while not self._closing:
            await asyncio.sleep(self._health_poll_interval)
            if self._closing:
                return
            ok = False
            rpc_ok = False
            reason = "unknown"
            log_detail = "unknown"
            try:
                control = self._control
                if control is None:
                    return
                resp = await control.health(timeout=self._control_timeout)
                if self._closing:
                    return
                rpc_ok = True
                if resp.state == pb.control_pb2.HEALTH_STATE_DEAD:
                    self._mark_engine_lost("Engine reported HEALTH_STATE_DEAD")
                    return
                ok = resp.state in (
                    pb.control_pb2.HEALTH_STATE_SERVING,
                    pb.control_pb2.HEALTH_STATE_DEGRADED,
                )
                reason = f"HealthState={resp.state}"
                log_detail = reason
            except grpc.aio.AioRpcError as exc:
                if self._closing:
                    return
                reason = f"health RPC failed ({exc.code().name})"
                log_detail = f"{reason}: {exc.details()}"
            except Exception as exc:
                if self._closing:
                    return
                reason = f"health check failed ({type(exc).__name__})"
                log_detail = f"{reason}: {exc}"

            if (
                ok
                and self._session is not None
                and (not self._session.connected or not self._verified_ready)
            ):
                self._reconnecting = True
                self._verified_ready = False
                reconnected_new_session = False
                try:
                    if not self._session.connected:
                        await self._session.reconnect(timeout=self._control_timeout, max_attempts=1)
                        reconnected_new_session = True
                        if self._closing:
                            try:
                                await self._session.close(cancel_inflight=True)
                            except Exception:
                                pass
                            return
                    await self._on_session_reconnected()
                    if self._closing:
                        return
                    self._verified_ready = True
                except EngineStartupError as exc:
                    if reconnected_new_session or exc.fatal:
                        try:
                            await self._session.close(cancel_inflight=True)
                        except Exception:
                            pass
                    if self._closing:
                        return
                    if exc.fatal:
                        self._mark_engine_lost(
                            "post-reconnect engine compatibility verification failed",
                            log_detail=f"post-reconnect verification failed: {exc}",
                        )
                        return
                    ok = False
                    reason = "session reconnect timed out or rejected"
                    log_detail = f"session reconnect transient failure: {exc}"
                except Exception as exc:
                    if reconnected_new_session and self._session is not None:
                        try:
                            await self._session.close(cancel_inflight=True)
                        except Exception:
                            pass
                    if self._closing:
                        return
                    ok = False
                    reason = f"session reconnect failed ({type(exc).__name__})"
                    log_detail = f"session reconnect failed: {exc}"
                finally:
                    self._reconnecting = False

            if self._closing:
                return

            is_draining = (
                self._session is not None and self._session.connected and self._session.draining
            )
            if is_draining:
                self._healthy = False
                if rpc_ok:
                    lost_since = None
                    continue

            self._healthy = ok
            if ok:
                lost_since = None
                continue

            now = time.monotonic()
            if lost_since is None:
                lost_since = now
            elif now - lost_since >= self._engine_lost_timeout:
                self._mark_engine_lost(
                    f"Engine unhealthy for {now - lost_since:.1f}s ({reason})",
                    log_detail=f"Engine unhealthy for {now - lost_since:.1f}s ({log_detail})",
                )
                return

    def _get_next_client_id(self) -> int:
        with self._client_id_lock:
            return super()._get_next_client_id()

    def _pop_result_mapping(self, client_id: int) -> None:
        with self._results_lock:
            self._results.pop(client_id, None)
            handle = self._client_to_handle.pop(client_id, None)
            if handle is not None:
                self._handle_to_client.pop(handle, None)
            self._wire_decode_logged_handles.discard(client_id)

    def _deliver_responses(
        self, items: Sequence[ZmqStepResponse | ErrorResponse | ResponseWrapper]
    ) -> None:
        async_queues_by_loop: dict[asyncio.AbstractEventLoop, list[_SyncQueue]] = {}
        for res in items:
            client_id = int(res.client_id)
            with self._results_lock:
                result = self._results.get(client_id)
                if result is None:
                    continue
                inner = res._response if isinstance(res, ResponseWrapper) else res
                is_terminal = isinstance(inner, ErrorResponse) or (
                    is_llm_response(inner)
                    and (
                        inner.has_error()
                        or bool(inner.result is not None and inner.result.is_final)
                    )
                )
                if is_terminal:
                    self._results.pop(client_id, None)
                    handle = self._client_to_handle.pop(client_id, None)
                    if handle is not None:
                        self._handle_to_client.pop(handle, None)
                    self._wire_decode_logged_handles.discard(client_id)

            queue = result.queue
            if isinstance(queue, _SyncQueue):
                queue.put_nowait(res)
                async_queues_by_loop.setdefault(queue.loop, []).append(queue)
            else:
                queue.put(res)

        for ev_loop, queues in async_queues_by_loop.items():
            try:
                _SyncQueue.notify_many(ev_loop, queues)
            except AsyncQueue.EventLoopShutdownError:
                logger.warning(
                    "grpc_proxy: EventLoopShutdownError because caller event loop is not running"
                )

    def _on_frame_rows(self, frame_seq: int, rows: list[wire_codec.FrameRow]) -> None:
        """SessionClient frame_sink callback running on the background asyncio loop."""
        remapped_rows: list[wire_codec.FrameRow] = []
        with self._results_lock:
            results_snapshot = dict(self._results)
            for row in rows:
                client_id = self._handle_to_client.get(int(row.handle))
                if client_id is None or client_id not in self._results:
                    continue
                if client_id != int(row.handle):
                    row = wire_codec.FrameRow(
                        handle=client_id,
                        seq=row.seq,
                        tokens=row.tokens,
                        finish=row.finish,
                        row_flags=row.row_flags,
                        stop_index=row.stop_index,
                        replace_from=row.replace_from,
                        cum_logprob=row.cum_logprob,
                        decoding_iter=row.decoding_iter,
                        cached_tokens=row.cached_tokens,
                        avg_decoded_tokens_per_iter=row.avg_decoded_tokens_per_iter,
                        lp_sampled=row.lp_sampled,
                        lp_rank=row.lp_rank,
                        lp_topk=row.lp_topk,
                        extra=row.extra,
                    )
                remapped_rows.append(row)

        if not remapped_rows:
            return

        row_errors: list[tuple[int, Exception]] = []
        step_rsps = _decode_frame_rows(
            remapped_rows,
            frame_seq,
            unlink_shm=True,
            failed_handles_out=row_errors,
        )
        finalized = finalize_step_responses(
            step_rsps,
            results_map=results_snapshot,
            row_errors=row_errors,
        )

        if row_errors:
            handles_to_cancel: list[int] = []
            with self._results_lock:
                for bad_cid, row_exc in row_errors:
                    if bad_cid not in self._results:
                        continue
                    if bad_cid not in self._wire_decode_logged_handles:
                        self._wire_decode_logged_handles.add(bad_cid)
                        logger.error(
                            "Failed to decode trtllm.engine.v1 response row "
                            f"for request {bad_cid}: {row_exc}"
                        )
                    handle = self._client_to_handle.get(bad_cid)
                    if handle is not None:
                        handles_to_cancel.append(handle)
            session = self._session
            if session is not None:
                for handle in handles_to_cancel:
                    try:
                        session.cancel(
                            handle, reason=pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
                        )
                    except Exception as abort_exc:
                        logger.debug(
                            f"Failed to cancel handle {handle} after decode error "
                            f"(ignored): {abort_exc}"
                        )

        self._deliver_responses(finalized)

    async def _watch_stream_accepted(self, client_id: int, stream: RequestStream) -> None:
        try:
            await stream.wait_accepted()
        except asyncio.CancelledError:
            return
        except Exception as exc:
            if self._closing or self.doing_shutdown:
                return
            with self._results_lock:
                still_pending = client_id in self._results
            if not still_pending:
                return
            if self._engine_dead or self._fatal_error is not None:
                self._fail_all_pending_results(EngineDeadError(self._fatal_error))
                return
            self._deliver_responses([ErrorResponse(client_id, str(exc), client_id)])

    async def _async_submit(
        self,
        client_id: int,
        request: GenerationRequest,
    ) -> None:
        session = self._session
        mapper = self._mapper
        if session is None or mapper is None:
            raise EngineClientError("GenerationExecutorGrpcProxy is not started")
        if self._closing or self._engine_dead or self._fatal_error is not None:
            raise EngineDeadError(
                self._fatal_error or RuntimeError("GenerationExecutorGrpcProxy is shutting down")
            )
        if self._reconnecting or not self._verified_ready:
            raise EngineUnavailableError(
                "Engine unavailable: session reconnection verification in progress"
            )

        if request.multimodal_params is not None:
            raise ValueError("multimodal input is not supported on this engine gRPC client")
        if request.prompt_embeds is not None:
            raise ValueError("prompt_embeds is not supported on this engine gRPC client")

        prompt_ids = apply_prompt_truncation(request.prompt_token_ids, request.sampling_params)
        enc_ids = (
            [int(t) for t in request.encoder_input_token_ids]
            if request.encoder_input_token_ids is not None
            else None
        )
        handle = session.allocate_handle()
        max_req_bytes = int(session.limits.max_request_bytes) if session.limits else 0

        caps = self._capabilities.capabilities
        caps_metrics = caps.metrics if caps.HasField("metrics") else None
        tb_supported = bool(caps_metrics is not None and caps_metrics.time_breakdown)
        caps_sched = caps.sched if caps.HasField("sched") else None
        priority_supported = bool(
            caps_sched is not None
            and caps_sched.HasField("priority")
            and caps_sched.priority.supported
        )
        # GenerationRequest defaults priority to DEFAULT_REQUEST_PRIORITY (0.5).
        # Omit the default priority when the remote engine does not advertise
        # priority scheduling so default LLM.generate() calls are not rejected;
        # still forward any explicit non-default priority so CapabilityCache
        # rejects unsupported overrides cleanly.
        eff_priority: float | None = request.priority
        if (
            not priority_supported
            and eff_priority is not None
            and not isinstance(eff_priority, bool)
            and isinstance(eff_priority, (int, float))
            and float(eff_priority) == DEFAULT_REQUEST_PRIORITY
        ):
            eff_priority = None
        return_perf_requested = bool(
            (
                getattr(self._llm_args, "return_perf_metrics", False)
                if self._llm_args is not None
                else False
            )
            or getattr(request.sampling_params, "return_perf_metrics", False)
        )
        eff_return_time_breakdown = return_perf_requested and tb_supported
        arrival_time_ns = (
            max(0, int(round(float(request.arrival_time) * 1e9)))
            if request.arrival_time is not None
            else None
        )
        raw_lp_names = getattr(request.sampling_params, "logits_processor_names", None)
        lp_names: Sequence[str] | None = (
            list(raw_lp_names) if isinstance(raw_lp_names, Sequence) else None
        )

        with self._results_lock:
            self._client_to_handle[client_id] = handle
            self._handle_to_client[handle] = client_id

        try:
            mapped = mapper.prepare_request(
                handle=handle,
                request_id=str(client_id),
                prompt_token_ids=prompt_ids,
                encoder_input_tokens=enc_ids,
                sampling_params=request.sampling_params,
                streaming=request.streaming,
                lora_request=request.lora_request,
                disaggregated_params=request.disaggregated_params,
                cache_salt=request.cache_salt,
                kv_cache_retention_config=request.kv_cache_retention_config,
                kv_hints=request.kv_hints,
                conversation_params=request.conversation_params,
                scheduling_params=request.scheduling_params,
                priority=eff_priority,
                arrival_time_ns=arrival_time_ns,
                trace_headers=request.trace_headers,
                logit_bias=None,
                logits_processor_names=lp_names,
                tokenizer=self._tokenizer,
                prompt_adapter_request=request.prompt_adapter_request,
                return_time_breakdown=eff_return_time_breakdown,
                validate=True,
                max_request_bytes=max_req_bytes,
            )
            stream = session.submit(mapped.request, validate=False)
        except BaseException:
            with self._results_lock:
                self._client_to_handle.pop(client_id, None)
                self._handle_to_client.pop(handle, None)
            session.release_allocated_handle(handle)
            raise

        ack_task = asyncio.create_task(
            self._watch_stream_accepted(client_id, stream),
            name=f"grpc-proxy-ack-{client_id}",
        )
        self._ack_tasks.add(ack_task)
        ack_task.add_done_callback(self._ack_tasks.discard)

    def submit(self, request: GenerationRequest) -> GenerationResult:
        """Submit a ``GenerationRequest`` to the remote gRPC engine."""
        if self._engine_dead or self._fatal_error is not None:
            raise EngineDeadError(self._fatal_error)
        if self._closing or self.doing_shutdown:
            raise EngineDeadError(RuntimeError("GenerationExecutorGrpcProxy is shutting down"))

        client_id = self._get_next_client_id()
        request.set_id(client_id)
        logprob_params = self._get_logprob_params(request)

        result = GenerationResult(
            request,
            background_error_handler=self._handle_background_error,
            executor=self,
            disaggregated_params=request.disaggregated_params,
            logprob_params=logprob_params,
        )
        # Pre-seed the stop-string tracking dict so RequestOutput._from_generation_result
        # shares the same dict reference when copying generation_result.__dict__, allowing
        # abort_request() to distinguish frontend stop-string aborts from client disconnects.
        result.__dict__.setdefault("_str_stopped_outputs", {})
        with self._results_lock:
            self._results[client_id] = result

        if self._engine_dead or self._fatal_error is not None:
            self._pop_result_mapping(client_id)
            raise EngineDeadError(self._fatal_error)

        try:
            self._run_coro_sync(
                self._async_submit(client_id, request),
                timeout=max(self._control_timeout, 5.0),
            )
        except BaseException:
            self._pop_result_mapping(client_id)
            raise

        self._handle_background_error()
        return result

    def _cancel_on_loop(self, handle: int, reason: int) -> None:
        session = self._session
        if session is not None:
            session.cancel(handle, reason=reason)

    def abort_request(self, request_id: int) -> None:
        """Send a CancelBatch for ``request_id`` with stop-string or disconnect reason."""
        with self._results_lock:
            result = self._results.get(request_id)
            handle = self._client_to_handle.get(request_id)
        if handle is None:
            return
        str_stopped = result.__dict__.get("_str_stopped_outputs") if result is not None else None
        reason = (
            pb.common_pb2.CANCEL_REASON_STOP_STRING
            if str_stopped
            else pb.common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
        )
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._cancel_on_loop, handle, reason)
        except RuntimeError:
            pass

    def _collect_new_iteration_stats(
        self, stats: Sequence[ProtoMessage]
    ) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for st in stats:
            iter_val = int(st.iter)
            dp_rank = int(st.rank) if st.HasField("rank") else None
            last_seen = self._last_iter_seen_by_rank.get(dp_rank)
            if last_seen is not None and iter_val <= last_seen:
                continue
            self._last_iter_seen_by_rank[dp_rank] = iter_val
            raw_dict = iteration_stats_proto_to_native(st)
            sanitized = _sanitize_non_finite(raw_dict)
            if isinstance(sanitized, dict):
                out.append(sanitized)
        return out

    async def _fetch_stats(self) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        if self._session is not None:
            out.extend(self._collect_new_iteration_stats(self._session.drain_iteration_stats()))
        if out:
            return out
        if self._control is None:
            return []
        caps = self._capabilities.capabilities
        if caps.HasField("metrics") and caps.metrics.iteration_stats:
            since_iter: int | None = None
            if len(self._last_iter_seen_by_rank) == 1:
                since_iter = next(iter(self._last_iter_seen_by_rank.values()))
            elif self._last_iter_seen_by_rank:
                since_iter = min(self._last_iter_seen_by_rank.values())
            try:
                resp = await self._control.get_iteration_stats(
                    since_iter=since_iter, timeout=self._control_timeout
                )
                out.extend(self._collect_new_iteration_stats(resp.stats))
                return out
            except grpc.aio.AioRpcError:
                return []
        try:
            load = await self._control.get_load(timeout=self._control_timeout)
            key = (
                int(load.running_requests),
                int(load.queued_requests),
                int(load.kv_blocks_used),
                int(load.kv_blocks_total),
            )
            if key[0] == 0 and key[1] == 0 and key == self._last_load_stat_key:
                return []
            self._last_load_stat_key = key
            sanitized = _sanitize_non_finite(load_info_proto_to_iteration_stat(load))
            return [sanitized] if isinstance(sanitized, dict) else []
        except grpc.aio.AioRpcError:
            return []

    def get_stats(self, timeout: float = 2.0) -> list[dict[str, object]]:
        if self._loop is None or self._closing or self._loop.is_closed():
            return []
        try:
            eff_timeout = max(float(timeout), 0.0) + self._control_timeout
            return self._run_coro_sync(self._fetch_stats(), timeout=eff_timeout)
        except (
            TimeoutError,
            concurrent.futures.TimeoutError,
            EngineUnavailableError,
            RuntimeError,
        ):
            return []

    async def _aget_stats_entries(self, timeout: float) -> list[dict[str, object]]:
        loop = self._loop
        if loop is None or self._closing or loop.is_closed():
            return []
        try:
            cfut = asyncio.run_coroutine_threadsafe(self._fetch_stats(), loop)
        except RuntimeError:
            return []
        eff_timeout = max(float(timeout), 0.0) + self._control_timeout
        try:
            return await asyncio.wait_for(asyncio.wrap_future(cfut), timeout=eff_timeout)
        except (asyncio.TimeoutError, TimeoutError, RuntimeError):
            cfut.cancel()
            return []

    def aget_stats(self, timeout: float = 2.0) -> _GrpcStatsAsyncIterable:
        """Return an async iterable yielding iteration stats dicts from the remote engine."""
        return _GrpcStatsAsyncIterable(self, float(timeout))

    def get_kv_cache_capacity(self) -> dict[str, int]:
        if self._loop is None or self._control is None or self._closing or self._loop.is_closed():
            return {}
        try:
            resp = self._run_coro_sync(
                self._control.get_kv_capacity(timeout=self._control_timeout),
                timeout=self._control_timeout + 1.0,
            )
            return {
                "maxBlocks": int(resp.max_blocks),
                "tokensPerBlock": int(resp.tokens_per_block),
                "maxTokens": int(resp.max_tokens),
                "hostBlocks": int(resp.host_blocks),
            }
        except (
            grpc.aio.AioRpcError,
            EngineUnavailableError,
            TimeoutError,
            concurrent.futures.TimeoutError,
            RuntimeError,
        ):
            return {}

    def get_data_transceiver_state(self) -> bytes:
        raise EngineUnsupportedError(
            "/v1/data_transceiver_state is not supported on external trtllm.engine.v1 frontends"
        )

    def start_profile(
        self,
        output_dir: str | None = None,
        num_steps: int | None = None,
        start_step: int = 0,
        activities: list[str] | None = None,
    ) -> None:
        del output_dir, num_steps, start_step, activities
        raise EngineUnsupportedError(
            "/start_profile is not supported on external trtllm.engine.v1 frontends"
        )

    def stop_profile(self) -> None:
        raise EngineUnsupportedError(
            "/stop_profile is not supported on external trtllm.engine.v1 frontends"
        )

    def engine_server_info(self) -> dict[str, object]:
        caps = self._capabilities.capabilities
        fields: dict[str, object] = {}
        if caps.HasField("model") and caps.model.max_batch_size:
            fields["max_batch_size"] = int(caps.model.max_batch_size)
        if caps.HasField("kv"):
            if caps.kv.tokens_per_block:
                fields["tokens_per_block"] = int(caps.kv.tokens_per_block)
            if caps.kv.hash_algo:
                fields["kv_cache_hash_algo"] = caps.kv.hash_algo
        return fields

    def engine_block(self) -> dict[str, object]:
        caps = self._capabilities.capabilities
        host_build = ""
        if self._server_info_cache is not None and self._server_info_cache.HasField("server"):
            host_build = str(self._server_info_cache.server.host_build)
        transport = "unix" if self.endpoint.startswith(("unix:", "unix-abstract:")) else "tcp"
        block: dict[str, object] = {
            "kind": "trtllm.engine.v1",
            "transport": transport,
            "connected": bool(self._session is not None and self._session.connected),
            "engine_name": caps.model.engine_name if caps.HasField("model") else "",
            "engine_build": caps.model.engine_build if caps.HasField("model") else "",
            "host_build": host_build,
            "instance_id": caps.disagg.instance_id if caps.HasField("disagg") else "",
        }
        debug_val = os.getenv("TLLM_ENGINE_GRPC_SERVER_INFO_DEBUG", "").strip().lower()
        if debug_val in ("1", "true", "yes", "on"):
            block["endpoint"] = self.endpoint
            block["session_id"] = int(self._session.session_id) if self._session else 0
        return block

    def check_health(self) -> bool:
        if not super().check_health():
            return False
        return (
            self._session is not None
            and self._session.connected
            and not self._session.draining
            and self._healthy
            and self._verified_ready
            and not self._reconnecting
            and not self._closing
            and not self._engine_dead
        )

    async def _async_close(self) -> None:
        self._closing = True
        self._healthy = False
        self._verified_ready = False
        task = self._health_task
        self._health_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        session = self._session
        channel = self._channel
        try:
            if session is not None:
                await session.close(cancel_inflight=True)
        finally:
            self._session = None
            self._control = None
            self._healthy = False
            self._verified_ready = False
            self._reconnecting = False
            try:
                if channel is not None:
                    await channel.close()
            finally:
                self._channel = None

        ack_tasks = list(self._ack_tasks)
        self._ack_tasks.clear()
        for t in ack_tasks:
            if not t.done():
                t.cancel()
        if ack_tasks:
            await asyncio.gather(*ack_tasks, return_exceptions=True)

    def shutdown(self) -> None:
        """Idempotently close session/channel, stop the event loop thread, and fail pending results."""
        if self._closing and self._loop is None and self._thread is None:
            return
        self._closing = True
        self.doing_shutdown = True
        self._healthy = False
        self._verified_ready = False

        loop = self._loop
        thread = self._thread
        if loop is not None and not loop.is_closed():
            if thread is not None and threading.current_thread() is thread:
                # Re-entrant shutdown from loop thread: schedule close + stop.
                loop.create_task(self._async_close())
                loop.call_soon(loop.stop)
            else:
                try:
                    fut = asyncio.run_coroutine_threadsafe(self._async_close(), loop)
                    fut.result(timeout=min(self._control_timeout + 5.0, 10.0))
                except Exception as exc:
                    logger.debug(f"gRPC proxy async close error during shutdown (ignored): {exc!r}")
                try:
                    loop.call_soon_threadsafe(loop.stop)
                except RuntimeError:
                    pass
                if thread is not None and thread.is_alive():
                    thread.join(timeout=5.0)
        elif thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=5.0)

        self._loop = None
        self._thread = None
        self._fail_all_pending_results(
            EngineDeadError(
                self._fatal_error or RuntimeError("GenerationExecutorGrpcProxy shut down")
            )
        )

    def __del__(self) -> None:
        try:
            self.shutdown()
        except Exception:
            pass

    def __enter__(self) -> GenerationExecutorGrpcProxy:
        return self

    def __exit__(self, exc_type: object, exc_value: object, tb: object) -> bool:
        del exc_type, exc_value, tb
        self.shutdown()
        return False
