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
"""Supervised Python frontend process with early-HTTP shell.

Spawned by ``ProcManager`` as::

    python -m tensorrt_llm.serve._supervised.python_frontend \
        --bootstrap-fd <fd> --control-fd <fd>

Lifecycle:
  1. Immediately starts Uvicorn on the inherited pre-bound listening socket(s)
     serving ``SupervisedHttpShell`` (``503 {"state":"STARTING"}``), then sends
     ``http_listening`` to ``ProcManager``.
  2. Waits for ``engine_state("READY")`` (immediate for ``external_grpc``),
     constructs ``LLM`` + ``OpenAIServer(suppress_health_sigint=True)`` on a
     worker thread, enters FastAPI lifespan, re-checks executor health, attaches
     the ASGI app, and sends ``runtime_ready``.
  3. On ``enable_serving``, flips the shell to ``SERVING`` (200 traffic).
  4. On ``engine_state("FAILED")``, flips the shell to ``FAILED`` (sanitized
     ``503 {"state":"FAILED",...}`` without leaking raw internal paths/secrets).
  5. On ``drain`` or ``control_fd`` EOF (parent supervisor death), flips to
     ``DRAINING``, waits within a single monotonic deadline for in-flight
     requests, shuts down Uvicorn + FastAPI lifespan + LLM, and exits cleanly.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gc
import json
import math
import os
import signal
import socket
import sys
import threading
import time
from typing import Any, Callable, Mapping

import uvicorn
import uvloop

from tensorrt_llm.logger import logger
from tensorrt_llm.serve import envs
from tensorrt_llm.serve._supervised.protocol import (
    ENGINE_STATE_FAILED,
    ENGINE_STATE_READY,
    HTTP_STATE_DRAINING,
    HTTP_STATE_FAILED,
    HTTP_STATE_SERVING,
    HTTP_STATE_STARTING,
    BootstrapPayload,
    ControlChannel,
    CredentialPayload,
    ProtocolError,
    format_host_port,
    make_fallback_fatal_frame,
    msg_fatal_error,
    msg_http_listening,
    msg_runtime_ready,
    read_json_fd,
)

ASGIApp = Callable[[dict[str, Any], Callable[..., Any], Callable[..., Any]], Any]

_HEALTH_PATHS = frozenset(("/health", "/health_generate", "/live", "/ready"))


class SupervisedHttpShell:
    """ASGI wrapper providing early HTTP observability before OpenAIServer is ready.

    States:
      - ``STARTING``: returns HTTP 503 ``{"state": "STARTING"}`` for all HTTP requests.
      - ``FAILED``: returns sanitized HTTP 503 (``{"state": "FAILED", "error": {"stage": ..., "code": ...}}``
        on health paths, ``{"state": "FAILED"}`` on inference paths).
      - ``DRAINING``: rejects NEW requests with HTTP 503 ``{"state": "DRAINING"}``
        while allowing already-accepted in-flight requests to finish cleanly.
      - ``SERVING``: delegates directly to the attached inner FastAPI ``OpenAIServer`` app.
    """

    def __init__(self) -> None:
        self._state: str = HTTP_STATE_STARTING
        self._error: dict[str, str] | None = None
        self._inner_app: ASGIApp | None = None
        self._inflight: int = 0
        self._drained_event: asyncio.Event = asyncio.Event()
        self._drained_event.set()
        self._on_unhealthy: Callable[[], None] | None = None

    @property
    def state(self) -> str:
        return self._state

    @property
    def inflight(self) -> int:
        return self._inflight

    def set_on_unhealthy(self, callback: Callable[[], None] | None) -> None:
        self._on_unhealthy = callback

    def attach_app(self, app: ASGIApp) -> None:
        self._inner_app = app

    def set_serving(self) -> None:
        if self._state == HTTP_STATE_STARTING and self._inner_app is not None:
            self._state = HTTP_STATE_SERVING

    def set_failed(self, error: Mapping[str, Any] | None = None) -> None:
        self._state = HTTP_STATE_FAILED
        if error:
            # Expose only bounded stage/code publicly; full details live in server logs.
            self._error = {
                "stage": str(error.get("stage", "runtime"))[:64],
                "code": str(error.get("code", "INTERNAL"))[:128],
            }
        else:
            self._error = None

    def set_draining(self) -> None:
        self._state = HTTP_STATE_DRAINING

    async def wait_for_drain(self, timeout_s: float | None) -> bool:
        """Wait until in-flight inner requests drop to 0 or ``timeout_s`` elapses."""
        if self._inflight == 0:
            return True
        if timeout_s is None:
            await self._drained_event.wait()
            return True
        if timeout_s <= 0:
            return False
        try:
            await asyncio.wait_for(self._drained_event.wait(), timeout=timeout_s)
            return True
        except asyncio.TimeoutError:
            return False

    async def _send_json_503(self, send: Callable[..., Any], payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 503,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"cache-control", b"no-store"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[..., Any],
        send: Callable[..., Any],
    ) -> None:
        scope_type = scope.get("type")
        if scope_type == "lifespan":
            # Lifespan of the inner FastAPI app is managed explicitly by run_frontend
            # once the engine is READY and OpenAIServer is constructed.
            while True:
                message = await receive()
                msg_type = message.get("type")
                if msg_type == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif msg_type == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
            return

        if scope_type != "http":
            if self._state == HTTP_STATE_SERVING and self._inner_app is not None:
                await self._inner_app(scope, receive, send)
            return

        path = scope.get("path", "")
        if self._state != HTTP_STATE_SERVING or self._inner_app is None:
            payload: dict[str, Any] = {"state": self._state}
            if self._state == HTTP_STATE_FAILED and self._error and path in _HEALTH_PATHS:
                payload["error"] = dict(self._error)
            await self._send_json_503(send, payload)
            return

        self._inflight += 1
        self._drained_event.clear()
        inner = self._inner_app
        status_holder: list[int] = []

        async def _observed_send(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                status_holder.append(int(message.get("status", 200)))
            await send(message)

        try:
            await inner(scope, receive, _observed_send)
        finally:
            self._inflight -= 1
            if self._inflight == 0:
                self._drained_event.set()
            if (
                path == "/health"
                and status_holder
                and status_holder[0] >= 500
                and self._on_unhealthy is not None
            ):
                with contextlib.suppress(Exception):
                    self._on_unhealthy()


def _build_default_server(
    bootstrap: BootstrapPayload,
    credentials: CredentialPayload | None,
    frontend_config: Mapping[str, Any],
) -> tuple[Any, Any]:
    """Construct ``LLM`` (attached via supervised ZMQ or external gRPC) and ``OpenAIServer``."""
    import pydantic

    from tensorrt_llm.commands.serve import _apply_fastapi_middlewares
    from tensorrt_llm.inputs.multimodal import MultimodalServerConfig
    from tensorrt_llm.llmapi import LLM
    from tensorrt_llm.llmapi.disagg_utils import (
        DisaggClusterConfig,
        MetadataServerConfig,
        ServerRole,
    )
    from tensorrt_llm.llmapi.engine_client._endpoint_config import validate_engine_endpoint
    from tensorrt_llm.serve.multi_frontend import MultiFrontendServing
    from tensorrt_llm.serve.openai_server import OpenAIServer
    from tensorrt_llm.tools.importlib_utils import import_custom_module_from_dir

    py_compat = dict(frontend_config.get("python_compat") or {})
    for module_dir in py_compat.get("custom_module_dirs") or ():
        import_custom_module_from_dir(module_dir)

    raw_llm_args = dict(py_compat.get("llm_args") or {})
    raw_llm_args.setdefault("backend", "pytorch")
    # Supervised strict mode runs postprocessing in frontends, never in workers.
    raw_llm_args["num_postprocess_workers"] = 0
    raw_llm_args["postprocess_tokenizer_dir"] = None
    model = str(raw_llm_args.pop("model"))

    multi_frontend_serving: MultiFrontendServing | None = None
    launcher_uds = py_compat.get("multi_frontend_launcher_uds")
    num_frontends = int(py_compat.get("multi_frontend_num_frontends", 1))
    if launcher_uds and num_frontends > 1:
        multi_frontend_serving = MultiFrontendServing(
            launcher_uds=str(launcher_uds),
            is_launcher=(bootstrap.lane_id == 0),
            launcher_pid=None,  # ProcManager owns supervision, not lane 0 parent PID.
            frontend_id=bootstrap.lane_id,
            num_frontends=num_frontends,
        )

    transport = bootstrap.engine_endpoints["transport"]
    if transport == "zmq":
        if credentials is None:
            raise ProtocolError("ZMQ supervised attach requires credentials")
        ep = bootstrap.engine_endpoints
        num_lanes = max(bootstrap.lane_id + 1, num_frontends)
        result_addrs = [""] * num_lanes
        result_addrs[bootstrap.lane_id] = ep["result"]
        world_size = (
            int(raw_llm_args.get("tensor_parallel_size", 1))
            * int(raw_llm_args.get("pipeline_parallel_size", 1))
            * int(raw_llm_args.get("context_parallel_size", 1))
        )
        attach_info: dict[str, Any] = {
            "mode": "supervised",
            "lane_id": bootstrap.lane_id,
            "session_id": bootstrap.session_id,
            "engine_epoch": bootstrap.engine_epoch,
            "request_addr": ep["request"],
            "result_addrs": result_addrs,
            "control_addr": ep["control"],
            "hmac_key": credentials.hmac_key_hex,
            "rpc_hmac_key": credentials.rpc_hmac_key_hex,
            "bounded_send_timeout_ms": int(ep.get("bounded_send_timeout_ms", 5000)),
            "sndhwm": int(ep.get("sndhwm", 1024)),
            "rcvhwm": int(ep.get("rcvhwm", 1024)),
            "model_world_size": world_size,
        }
        if ep.get("dead_marker_path"):
            attach_info["dead_marker_path"] = ep["dead_marker_path"]
        llm = LLM(model=model, _supervised_attach_info=attach_info, **raw_llm_args)
    else:
        # Validate target upfront; ProcManager injects TLLM_ENGINE_ENDPOINT into
        # this child's environment so BaseLLM enters external gRPC mode cleanly.
        validate_engine_endpoint(bootstrap.engine_endpoints["target"])
        llm = LLM(model=model, **raw_llm_args)

    metadata_cfg = None
    if py_compat.get("metadata_server_cfg") is not None:
        metadata_cfg = MetadataServerConfig.model_validate(py_compat["metadata_server_cfg"])
    disagg_cluster_cfg = None
    if py_compat.get("disagg_cluster_config") is not None:
        disagg_cluster_cfg = pydantic.TypeAdapter(DisaggClusterConfig).validate_python(
            py_compat["disagg_cluster_config"]
        )
    mm_cfg = None
    if py_compat.get("multimodal_server_config") is not None:
        mm_cfg = MultimodalServerConfig(**py_compat["multimodal_server_config"])
    server_role = None
    if py_compat.get("server_role") is not None:
        server_role = ServerRole[str(py_compat["server_role"]).upper()]

    served_model = frontend_config.get("served_model_name") or model
    graceful_s = getattr(llm.args, "serve_graceful_shutdown_timeout_s", None)

    server = OpenAIServer(
        generator=llm,
        model=served_model,
        tool_parser=frontend_config.get("tool_parser"),
        server_role=server_role,
        metadata_server_cfg=metadata_cfg,
        disagg_cluster_config=disagg_cluster_cfg,
        multimodal_server_config=mm_cfg,
        chat_template=frontend_config.get("chat_template"),
        allow_request_chat_template=bool(frontend_config.get("allow_request_chat_template", False)),
        input_processor_workers=int(frontend_config.get("num_input_processor_workers", 8)),
        media_load_workers=int(frontend_config.get("num_media_load_workers", 8)),
        internal_disagg_auth_key=py_compat.get("internal_disagg_auth_key"),
        multi_frontend_serving=multi_frontend_serving,
        graceful_shutdown_timeout=graceful_s,
        enable_prompt_embeds=bool(frontend_config.get("enable_prompt_embeds", False)),
        suppress_health_sigint=True,
    )
    server.host = str(frontend_config.get("host", "0.0.0.0"))  # nosec B104 - display host matching bound socket
    server.port = int(frontend_config.get("bound_port", 0))
    server.binding_addr = f"http://{format_host_port(server.host, server.port)}"
    middleware = py_compat.get("middleware") or ()
    if middleware:
        _apply_fastapi_middlewares(server.app, middleware)
    return server, llm


class _NoSignalUvicornServer(uvicorn.Server):
    """Uvicorn server that leaves all OS signal ownership to ``ProcManager``.

    Overrides both ``capture_signals`` (Uvicorn >= 0.41) and legacy
    ``install_signal_handlers`` so Uvicorn never intercepts or re-raises
    ``SIGINT``/``SIGTERM``.
    """

    @contextlib.contextmanager
    def capture_signals(self):
        yield

    def install_signal_handlers(self) -> None:
        return


def _check_executor_healthy(
    llm: Any, *, fatal_only: bool = False
) -> tuple[bool, BaseException | None]:
    """Check executor health across both local ZMQ and external gRPC proxies.

    When ``fatal_only`` is True (used during steady-state SERVING on external
    gRPC proxies), only permanent ``_fatal_error`` states are reported so
    transient gRPC reconnects and ``_engine_lost_timeout`` recovery are preserved.
    """
    executor = getattr(llm, "_executor", None)
    if executor is None:
        return True, None
    fatal_err = getattr(executor, "_fatal_error", None)
    if fatal_err is not None:
        return False, fatal_err
    if fatal_only:
        return True, None
    check_health = getattr(executor, "check_health", None)
    if callable(check_health):
        try:
            healthy = check_health()
            if healthy is False:
                return False, RuntimeError("Executor health check reported unhealthy")
        except BaseException as exc:
            return False, exc
    return True, None


_DEFAULT_KEEP_ALIVE_TIMEOUT = 5  # seconds, matching OpenAIServer.TIMEOUT_KEEP_ALIVE.


def _resolve_keep_alive_timeout(frontend_config: Mapping[str, Any]) -> int:
    """Resolve HTTP keep-alive timeout honoring YAML ``env_overrides`` ahead of process env."""
    py_compat = frontend_config.get("python_compat")
    llm_args = py_compat.get("llm_args") if isinstance(py_compat, Mapping) else None
    env_overrides = llm_args.get("env_overrides") if isinstance(llm_args, Mapping) else None
    if isinstance(env_overrides, Mapping) and "TRTLLM_SERVER_KEEP_ALIVE_TIMEOUT" in env_overrides:
        keep_alive_timeout: int | None = int(str(env_overrides["TRTLLM_SERVER_KEEP_ALIVE_TIMEOUT"]))
    else:
        keep_alive_timeout = envs.TRTLLM_SERVER_KEEP_ALIVE_TIMEOUT
    if keep_alive_timeout is None:
        return _DEFAULT_KEEP_ALIVE_TIMEOUT
    if keep_alive_timeout < 1:
        raise ValueError("TRTLLM_SERVER_KEEP_ALIVE_TIMEOUT must be positive")
    return keep_alive_timeout


async def run_frontend(
    bootstrap: BootstrapPayload,
    credentials: CredentialPayload | None,
    frontend_config: Mapping[str, Any],
    channel: ControlChannel,
    *,
    server_builder: Callable[
        [BootstrapPayload, CredentialPayload | None, Mapping[str, Any]],
        tuple[Any, Any],
    ]
    | None = None,
) -> int:
    """Run the supervised Python frontend asyncio lifecycle."""
    builder = server_builder or _build_default_server
    shell = SupervisedHttpShell()
    listen_sockets: list[socket.socket] = []
    for spec in bootstrap.listen_fds:
        os.set_inheritable(spec.fd, False)
        listen_sockets.append(socket.socket(fileno=spec.fd))

    try:
        keep_alive_timeout = _resolve_keep_alive_timeout(frontend_config)
    except ValueError as exc:
        logger.error(f"Invalid TRTLLM_SERVER_KEEP_ALIVE_TIMEOUT: {exc}")
        try:
            frame = msg_fatal_error("startup", type(exc).__name__, str(exc))
        except Exception:
            frame = make_fallback_fatal_frame("fatal_error", "startup")
        channel.send_raw(frame)
        channel.close()
        for sock in listen_sockets:
            with contextlib.suppress(OSError):
                sock.close()
        return 1

    host = str(frontend_config.get("host", "127.0.0.1"))
    bound_port = int(frontend_config.get("bound_port", 0))
    uv_config = uvicorn.Config(
        shell,
        host=host,
        port=bound_port,
        log_level="warning",
        access_log=False,
        timeout_keep_alive=keep_alive_timeout,
    )
    uv_server = _NoSignalUvicornServer(uv_config)

    engine_ready_event = asyncio.Event()
    if bootstrap.engine_endpoints["transport"] == "grpc":
        engine_ready_event.set()
    stop_event = asyncio.Event()
    control_eof_event = asyncio.Event()
    builder_future: asyncio.Future[tuple[Any, Any] | None] | None = None
    drain_timeout_box: list[float | None] = [None]
    drain_deadline_box: list[float | None] = [None]
    exit_code_box: list[int] = [0]
    fatal_reported = False
    control_eof_seen = False

    # Thread-safe ownership box so if a worker thread finishes building LLM after
    # stop_event/cancellation, it immediately shuts down the orphaned LLM itself
    # (never while holding resource_lock).
    resource_lock = threading.Lock()
    cancelled_flag = threading.Event()
    builder_active = threading.Event()
    cleanup_active = threading.Event()
    shutdown_finished = threading.Event()
    inner_server_holder: list[Any] = [None]
    inner_llm_holder: list[Any] = [None]
    lifespan_cm: Any = None
    lifespan_entered = False
    eof_watchdog_lock = threading.Lock()
    eof_watchdog_timer: list[threading.Timer | None] = [None]
    is_grpc_transport = bootstrap.engine_endpoints["transport"] == "grpc"

    loop = asyncio.get_running_loop()

    def _arm_eof_watchdog(delay_s: float, *, replace: bool = False) -> None:
        old_timer: threading.Timer | None = None
        with eof_watchdog_lock:
            if eof_watchdog_timer[0] is not None:
                if not replace:
                    return
                old_timer = eof_watchdog_timer[0]

            def _force_exit() -> None:
                if (
                    not shutdown_finished.is_set()
                    or builder_active.is_set()
                    or cleanup_active.is_set()
                ):
                    os._exit(exit_code_box[0] or 1)

            timer = threading.Timer(max(0.2, delay_s), _force_exit)
            timer.daemon = True
            eof_watchdog_timer[0] = timer
        if old_timer is not None:
            old_timer.cancel()
        timer.start()

    def _cancel_eof_watchdog() -> None:
        with eof_watchdog_lock:
            timer = eof_watchdog_timer[0]
            eof_watchdog_timer[0] = None
        if timer is not None:
            timer.cancel()

    def _send_fatal_safe(stage: str, code: str, message: str) -> None:
        try:
            frame = msg_fatal_error(stage, code, message)
        except Exception:
            frame = make_fallback_fatal_frame("fatal_error", stage)
        if not channel.send_raw(frame):
            channel.close()

    def _report_fatal(stage: str, code: str, message: str) -> None:
        nonlocal fatal_reported
        if fatal_reported:
            return
        fatal_reported = True
        exit_code_box[0] = 1
        shell.set_failed({"stage": stage, "code": code, "message": message})
        _send_fatal_safe(stage, code, message)
        if stop_event.is_set():
            if drain_deadline_box[0] is None:
                drain_deadline_box[0] = time.monotonic() + 2.0
            control_eof_event.set()

    def _on_control_readable() -> None:
        nonlocal control_eof_seen
        try:
            msgs = channel.read_messages()
        except ProtocolError as exc:
            logger.error(f"Frontend control channel protocol error: {exc}")
            exit_code_box[0] = 1
            cancelled_flag.set()
            shell.set_draining()
            drain_deadline_box[0] = time.monotonic() + 2.0
            control_eof_event.set()
            stop_event.set()
            return

        for msg in msgs:
            mtype = msg.get("type")
            if mtype == "engine_state":
                state = msg.get("state")
                if state == ENGINE_STATE_READY:
                    engine_ready_event.set()
                elif state == ENGINE_STATE_FAILED:
                    shell.set_failed(msg.get("error"))
            elif mtype == "enable_serving":
                shell.set_serving()
            elif mtype == "drain":
                raw_timeout_ms = msg.get("timeout_ms")
                if raw_timeout_ms is None:
                    drain_timeout_box[0] = None
                else:
                    timeout_s = max(0.0, int(raw_timeout_ms) / 1000.0)
                    drain_timeout_box[0] = timeout_s
                    if drain_deadline_box[0] is None:
                        drain_deadline_box[0] = time.monotonic() + timeout_s
                cancelled_flag.set()
                shell.set_draining()
                stop_event.set()

        if channel.eof:
            # Parent supervisor died or closed control_fd -> self-terminate.
            control_eof_seen = True
            cancelled_flag.set()
            shell.set_draining()
            eof_timeout = 2.0 if drain_timeout_box[0] is None else min(drain_timeout_box[0], 2.0)
            drain_timeout_box[0] = eof_timeout
            if drain_deadline_box[0] is None:
                drain_deadline_box[0] = time.monotonic() + eof_timeout
            _arm_eof_watchdog(eof_timeout + 1.0)
            control_eof_event.set()
            stop_event.set()
        elif not channel.closed and channel.has_buffered_message:
            # Drain remaining buffered NDJSON frames on the next event-loop tick
            # even if no further kernel readability event arrives.
            loop.call_soon(_on_control_readable)

    ctrl_fd = channel.fileno()
    loop.add_reader(ctrl_fd, _on_control_readable)

    # Ignore SIGINT/SIGTERM in supervised Python frontends via an async-signal-safe
    # self-pipe; ProcManager owns drain via control_fd and escalates if needed.
    is_main = threading.current_thread() is threading.main_thread()
    prev_int = signal.getsignal(signal.SIGINT) if is_main else None
    prev_term = signal.getsignal(signal.SIGTERM) if is_main else None
    sig_r: int | None = None
    sig_w: int | None = None
    if is_main:
        sig_r, sig_w = os.pipe()
        os.set_blocking(sig_r, False)
        os.set_blocking(sig_w, False)
        os.set_inheritable(sig_r, False)
        os.set_inheritable(sig_w, False)

        def _on_sig_pipe_readable() -> None:
            if sig_r is not None:
                with contextlib.suppress(OSError):
                    os.read(sig_r, 1024)
            cancelled_flag.set()
            shell.set_draining()
            stop_event.set()

        loop.add_reader(sig_r, _on_sig_pipe_readable)

        def _on_sig(_signum: int, _frame: Any) -> None:
            if sig_w is not None:
                with contextlib.suppress(OSError):
                    os.write(sig_w, b"S")

        signal.signal(signal.SIGINT, _on_sig)
        signal.signal(signal.SIGTERM, _on_sig)

    server_task = asyncio.create_task(uv_server.serve(sockets=listen_sockets))

    def _run_builder_safely() -> tuple[Any, Any] | None:
        builder_active.set()
        try:
            srv, llm = builder(bootstrap, credentials, frontend_config)
            orphan_llm = None
            with resource_lock:
                if cancelled_flag.is_set():
                    orphan_llm = llm
                else:
                    inner_server_holder[0] = srv
                    inner_llm_holder[0] = llm
            if orphan_llm is not None:
                shutdown = getattr(orphan_llm, "shutdown", None)
                if callable(shutdown):
                    try:
                        shutdown()
                    except Exception as exc:
                        logger.error(
                            "Supervised Python frontend failed while shutting down orphaned "
                            f"LLM client: {exc}"
                        )
                        exit_code_box[0] = exit_code_box[0] or 1
                return None
            return srv, llm
        finally:
            builder_active.clear()

    async def _attach_runtime() -> None:
        nonlocal lifespan_cm, lifespan_entered, builder_future
        while not engine_ready_event.is_set():
            if stop_event.is_set() or shell.state == HTTP_STATE_FAILED:
                return
            ready_wait = asyncio.create_task(engine_ready_event.wait())
            stop_wait = asyncio.create_task(stop_event.wait())
            try:
                await asyncio.wait({ready_wait, stop_wait}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in (ready_wait, stop_wait):
                    if not task.done():
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await task
            if stop_event.is_set() or shell.state == HTTP_STATE_FAILED:
                return

        try:
            builder_future = loop.run_in_executor(None, _run_builder_safely)
            built = await asyncio.shield(builder_future)
            if built is None or stop_event.is_set() or shell.state == HTTP_STATE_FAILED:
                return
            inner_server, inner_llm = built

            app = inner_server.app
            lifespan_ctx = getattr(getattr(app, "router", None), "lifespan_context", None)
            if callable(lifespan_ctx):
                lifespan_cm = lifespan_ctx(app)
                await lifespan_cm.__aenter__()
                lifespan_entered = True

            # Wire engine-loss callback (external gRPC proxy).
            executor = getattr(inner_llm, "_executor", None)
            set_on_engine_lost = getattr(executor, "set_on_engine_lost", None)
            if callable(set_on_engine_lost):

                def _on_engine_lost(proxy: object) -> None:
                    if getattr(proxy, "doing_shutdown", False):
                        return
                    endpoint = getattr(proxy, "endpoint", "<engine>")
                    loop.call_soon_threadsafe(
                        _report_fatal,
                        "runtime",
                        "ENGINE_LOST",
                        f"External trtllm.engine.v1 engine {endpoint} was lost",
                    )

                set_on_engine_lost(_on_engine_lost)

            # Re-verify executor health before emitting runtime_ready (catches
            # gRPC reconnect / disconnect races during OpenAIServer init).
            health_deadline = time.monotonic() + 10.0
            while True:
                ok, health_err = _check_executor_healthy(inner_llm)
                if ok:
                    break
                if stop_event.is_set() or shell.state == HTTP_STATE_FAILED:
                    return
                if time.monotonic() >= health_deadline:
                    code = type(health_err).__name__ if health_err else "ENGINE_UNHEALTHY"
                    _report_fatal(
                        "startup",
                        code,
                        str(health_err) if health_err else "Executor unhealthy before readiness",
                    )
                    return
                await asyncio.sleep(0.1)

            def _on_unhealthy() -> None:
                ok_, err_ = _check_executor_healthy(inner_llm, fatal_only=is_grpc_transport)
                if not ok_ and err_ is not None:
                    _report_fatal("runtime", type(err_).__name__, str(err_) or type(err_).__name__)

            # Supervised frontends bind public + affinity + launcher UDS sockets before
            # uvicorn starts, bypassing OpenAIServer.__call__'s readiness callback.
            # Publish the affinity-ready marker BEFORE reporting runtime_ready so any
            # marker-creation error fails startup cleanly instead of hanging sibling lanes.
            mf = getattr(inner_server, "_multi_frontend", None)
            ready_path = getattr(inner_server, "_frontend_affinity_ready_path", None)
            if mf is not None and getattr(mf, "is_launcher", False) and ready_path is not None:
                ready_path.touch()
            if hasattr(inner_server, "_frontend_affinity_ready"):
                inner_server._frontend_affinity_ready = True

            shell.set_on_unhealthy(_on_unhealthy)
            shell.attach_app(app)
            if envs.TRTLLM_SERVER_DISABLE_GC:
                gc.disable()
            if not stop_event.is_set() and shell.state != HTTP_STATE_FAILED:
                if not channel.send_raw(msg_runtime_ready()):
                    logger.error("Failed to send runtime_ready over control channel")
                    exit_code_box[0] = 1
                    cancelled_flag.set()
                    stop_event.set()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            logger.error(f"Supervised Python frontend failed during runtime attach: {exc}")
            _report_fatal("startup", type(exc).__name__, str(exc) or type(exc).__name__)

    async def _watch_executor_fatal() -> None:
        """Detect local ZMQ/gRPC fatal errors independent of external /health probes."""
        while not stop_event.is_set():
            await asyncio.sleep(0.5)
            llm = inner_llm_holder[0]
            if llm is None or shell.state != HTTP_STATE_SERVING:
                continue
            ok, err = _check_executor_healthy(llm, fatal_only=is_grpc_transport)
            if not ok and err is not None:
                _report_fatal("runtime", type(err).__name__, str(err) or type(err).__name__)
                return

    attach_task: asyncio.Task[None] | None = None
    health_watch_task: asyncio.Task[None] | None = None
    try:
        while not uv_server.started:
            if server_task.done():
                exc = server_task.exception()
                _report_fatal(
                    "startup",
                    "HTTP_START_FAILED",
                    f"Uvicorn failed to start: {exc}" if exc else "Uvicorn exited early",
                )
                return 1
            if stop_event.is_set():
                break
            await asyncio.sleep(0.01)

        if not stop_event.is_set():
            if not channel.send_raw(msg_http_listening()):
                logger.error("Failed to send http_listening over control channel")
                return 1
            attach_task = asyncio.create_task(_attach_runtime())
            health_watch_task = asyncio.create_task(_watch_executor_fatal())

        stop_wait = asyncio.create_task(stop_event.wait())
        try:
            done, _ = await asyncio.wait(
                {stop_wait, server_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if server_task in done and not stop_event.is_set():
                exc = server_task.exception()
                _report_fatal(
                    "runtime",
                    "HTTP_SERVER_EXITED",
                    f"Uvicorn server exited unexpectedly: {exc}" if exc else "Uvicorn exited",
                )
        finally:
            if not stop_wait.done():
                stop_wait.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await stop_wait

        cancelled_flag.set()
        if health_watch_task is not None and not health_watch_task.done():
            health_watch_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await health_watch_task

        # Single monotonic drain deadline shared by request drain & uvicorn stop.
        # None preserves unlimited graceful drain (matching legacy OpenAIServer).
        deadline = drain_deadline_box[0]
        if deadline is None and drain_timeout_box[0] is not None:
            deadline = time.monotonic() + drain_timeout_box[0]

        if attach_task is not None and not attach_task.done():
            attach_task.cancel()
            # Wait boundedly so a blocked asyncio.to_thread builder cannot stall exit.
            attach_wait = (
                1.0 if deadline is None else max(0.2, min(1.0, deadline - time.monotonic()))
            )
            with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError):
                await asyncio.wait_for(attach_task, timeout=attach_wait)

        if deadline is None:
            drain_task = asyncio.create_task(shell.wait_for_drain(None))
            eof_wait = asyncio.create_task(control_eof_event.wait())
            try:
                await asyncio.wait({drain_task, eof_wait}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for t in (drain_task, eof_wait):
                    if not t.done():
                        t.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await t
            if control_eof_event.is_set():
                deadline = drain_deadline_box[0] or (time.monotonic() + 2.0)

        if deadline is None:
            uv_config.timeout_graceful_shutdown = None
            uv_server.should_exit = True
            eof_wait = asyncio.create_task(control_eof_event.wait())
            try:
                await asyncio.wait({server_task, eof_wait}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                if not eof_wait.done():
                    eof_wait.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await eof_wait
            if server_task.done():
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await server_task
            elif control_eof_event.is_set():
                deadline = drain_deadline_box[0] or (time.monotonic() + 2.0)
                remaining_uv = max(0.0, deadline - time.monotonic())
                uv_config.timeout_graceful_shutdown = (
                    max(1, int(math.ceil(remaining_uv))) if remaining_uv > 0 else 1
                )
                try:
                    await asyncio.wait_for(server_task, timeout=max(0.25, remaining_uv))
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    server_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await server_task
        else:
            remaining_drain = max(0.0, deadline - time.monotonic())
            await shell.wait_for_drain(remaining_drain)

            remaining_uv = max(0.0, deadline - time.monotonic())
            uv_config.timeout_graceful_shutdown = (
                max(1, int(math.ceil(remaining_uv))) if remaining_uv > 0 else 1
            )
            uv_server.should_exit = True
            try:
                await asyncio.wait_for(server_task, timeout=max(0.25, remaining_uv))
            except (asyncio.CancelledError, asyncio.TimeoutError):
                server_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await server_task
    finally:
        cancelled_flag.set()
        if health_watch_task is not None and not health_watch_task.done():
            health_watch_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await health_watch_task
        if builder_future is not None and not builder_future.done():
            orphan_wait = (
                min(1.5, max(0.2, drain_deadline_box[0] - time.monotonic()))
                if drain_deadline_box[0] is not None
                else 2.0
            )
            try:
                await asyncio.wait_for(asyncio.shield(builder_future), timeout=orphan_wait)
            except asyncio.TimeoutError:
                logger.error(
                    f"Supervised Python frontend builder/orphan LLM cleanup did not finish "
                    f"within {orphan_wait:.2f}s"
                )
                exit_code_box[0] = exit_code_box[0] or 1
            except Exception:
                # Builder exceptions are handled by _attach_runtime; keep cleanup moving.
                pass
        if lifespan_entered and lifespan_cm is not None:
            lifespan_rem = (
                max(0.2, drain_deadline_box[0] - time.monotonic())
                if drain_deadline_box[0] is not None
                else 5.0
            )
            # Arm a background OS-thread watchdog around lifespan teardown because
            # OpenAIServer's lifespan calls synchronous generator.shutdown(), which
            # would block the event loop and prevent asyncio.wait_for / EOF callbacks.
            lifespan_done = threading.Event()

            def _lifespan_force_exit() -> None:
                if not lifespan_done.is_set():
                    os._exit(exit_code_box[0] or 1)

            lifespan_watchdog = threading.Timer(max(0.2, lifespan_rem + 1.0), _lifespan_force_exit)
            lifespan_watchdog.daemon = True
            lifespan_watchdog.start()
            try:
                await asyncio.wait_for(
                    lifespan_cm.__aexit__(None, None, None), timeout=lifespan_rem
                )
            except asyncio.TimeoutError:
                logger.error(
                    f"Supervised Python frontend lifespan shutdown timed out after {lifespan_rem:.2f}s"
                )
                exit_code_box[0] = exit_code_box[0] or 1
            except Exception as exc:
                logger.error(f"Supervised Python frontend lifespan shutdown failed: {exc}")
                exit_code_box[0] = exit_code_box[0] or 1
            finally:
                lifespan_done.set()
                lifespan_watchdog.cancel()
        with resource_lock:
            llm_to_close = inner_llm_holder[0]
            inner_llm_holder[0] = None
        if llm_to_close is not None:
            shutdown = getattr(llm_to_close, "shutdown", None)
            if callable(shutdown):
                llm_shutdown_rem = (
                    max(0.5, drain_deadline_box[0] - time.monotonic())
                    if drain_deadline_box[0] is not None
                    else 5.0
                )
                shutdown_future: asyncio.Future[None] = loop.create_future()

                def _run_llm_shutdown() -> None:
                    cleanup_active.set()
                    try:
                        shutdown()
                    except BaseException as exc:
                        if not loop.is_closed():
                            loop.call_soon_threadsafe(
                                lambda e=exc: (
                                    shutdown_future.set_exception(e)
                                    if not shutdown_future.done()
                                    else None
                                )
                            )
                    else:
                        if not loop.is_closed():
                            loop.call_soon_threadsafe(
                                lambda: (
                                    shutdown_future.set_result(None)
                                    if not shutdown_future.done()
                                    else None
                                )
                            )
                    finally:
                        cleanup_active.clear()

                threading.Thread(
                    target=_run_llm_shutdown,
                    name="supervised-frontend-llm-shutdown",
                    daemon=True,
                ).start()
                try:
                    await asyncio.wait_for(
                        asyncio.shield(shutdown_future), timeout=llm_shutdown_rem
                    )
                except asyncio.TimeoutError:
                    logger.error(
                        "Supervised Python frontend LLM shutdown timed out after "
                        f"{llm_shutdown_rem:.2f}s"
                    )
                    exit_code_box[0] = exit_code_box[0] or 1
                except Exception as exc:
                    logger.error(f"Supervised Python frontend LLM shutdown failed: {exc}")
                    exit_code_box[0] = exit_code_box[0] or 1
        if not server_task.done():
            uv_server.should_exit = True
            server_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await server_task
        with contextlib.suppress(Exception):
            loop.remove_reader(ctrl_fd)
        channel.close()
        for sock in listen_sockets:
            with contextlib.suppress(OSError):
                sock.close()
        if is_main:
            if prev_int is not None:
                signal.signal(signal.SIGINT, prev_int)
            if prev_term is not None:
                signal.signal(signal.SIGTERM, prev_term)
        if sig_r is not None:
            with contextlib.suppress(Exception):
                loop.remove_reader(sig_r)
            with contextlib.suppress(OSError):
                os.close(sig_r)
        if sig_w is not None:
            with contextlib.suppress(OSError):
                os.close(sig_w)
        shutdown_finished.set()
        if not builder_active.is_set() and not cleanup_active.is_set():
            _cancel_eof_watchdog()

    # If the builder or LLM cleanup worker thread is still blocked in C/HTTP I/O
    # after control_fd EOF, ensure a short daemon watchdog terminates this process
    # so it cannot linger as an orphan.
    if (builder_active.is_set() or cleanup_active.is_set()) and control_eof_seen:
        _arm_eof_watchdog(0.5, replace=True)

    return exit_code_box[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TensorRT-LLM supervised Python frontend")
    parser.add_argument("--bootstrap-fd", type=int, required=True)
    parser.add_argument("--control-fd", type=int, required=True)
    args = parser.parse_args(argv)

    os.set_inheritable(args.bootstrap_fd, False)
    os.set_inheritable(args.control_fd, False)
    bootstrap = BootstrapPayload.from_dict(read_json_fd(args.bootstrap_fd, close=True))
    credentials: CredentialPayload | None = None
    if bootstrap.credential_fd is not None:
        os.set_inheritable(bootstrap.credential_fd, False)
        credentials = CredentialPayload.from_dict(read_json_fd(bootstrap.credential_fd, close=True))
    os.set_inheritable(bootstrap.frontend_config_fd, False)
    frontend_config = read_json_fd(bootstrap.frontend_config_fd, close=True)
    log_level = frontend_config.get("log_level")
    if isinstance(log_level, str) and log_level:
        logger.set_level(log_level)

    channel = ControlChannel.from_fd(args.control_fd)
    return uvloop.run(run_frontend(bootstrap, credentials, frontend_config, channel))


if __name__ == "__main__":
    sys.exit(main())
