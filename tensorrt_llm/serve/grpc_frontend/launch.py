# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-frontend launcher for OpenAIServer backed by an external trtllm.engine.v1 engine."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import os
import signal
import socket
import sys
import threading
from collections.abc import Awaitable, Callable, Coroutine, Iterator, Mapping, Sequence
from types import FrameType
from typing import Protocol

from tensorrt_llm.logger import logger

from .facade import DEFAULT_CONTROL_TIMEOUT_S, DEFAULT_READY_TIMEOUT_S, ServeEngineLLM, adapt_server

__all__ = [
    "adapt_server",
    "launch_engine_client_server",
    "launch_engine_frontend",
]


class _AsyncServer(Protocol):
    def __call__(
        self,
        host: str,
        port: int,
        sockets: list[socket.socket] | None = None,
    ) -> Awaitable[None]: ...


def _bind_socket(host: str, port: int) -> socket.socket:
    addr_info = socket.getaddrinfo(host, port, socket.AF_UNSPEC, socket.SOCK_STREAM)
    family = (
        socket.AF_INET6 if all(info[0] == socket.AF_INET6 for info in addr_info) else socket.AF_INET
    )
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
    except OSError as exc:
        sock.close()
        raise RuntimeError(f"Failed to bind socket to {host}:{port}: {exc}") from exc
    except BaseException:
        sock.close()
        raise
    return sock


class _SigtermGuard:
    """Thread-safe SIGTERM handler that cancels the active asyncio serving task."""

    def __init__(self) -> None:
        self.received = False
        self._pid = os.getpid()
        self._task: asyncio.Task[object] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._previous: Callable[[int, FrameType | None], object] | int | None = None
        self._installed_handler = False
        if threading.current_thread() is threading.main_thread():
            self._previous = signal.signal(signal.SIGTERM, self._handle)
            self._installed_handler = True

    def cancel_on_signal(self, task: asyncio.Task[object] | None) -> None:
        self._loop = task.get_loop() if task is not None else None
        self._task = task
        if self.received and task is not None and not task.done():
            self._cancel_task()

    def stop_cancelling(self) -> None:
        self._task = None
        self._loop = None

    def installed(self) -> bool:
        return self._installed_handler and signal.getsignal(signal.SIGTERM) == self._handle

    def _cancel_task(self) -> None:
        task = self._task
        loop = self._loop
        if task is None or task.done():
            return
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(task.cancel)
                return
        task.cancel()

    def _handle(self, signum: int, frame: FrameType | None) -> None:
        del signum, frame
        if os.getpid() != self._pid:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.raise_signal(signal.SIGTERM)
            return
        self.received = True
        self._cancel_task()

    def restore(self) -> None:
        if self._installed_handler:
            signal.signal(
                signal.SIGTERM, signal.SIG_DFL if self._previous is None else self._previous
            )
            self._installed_handler = False


@contextlib.contextmanager
def _stopped_by_sigterm(reraise_sigterm: bool = True) -> Iterator[_SigtermGuard]:
    guard = _SigtermGuard()
    try:
        yield guard
    except asyncio.CancelledError:
        if not guard.received:
            raise
    finally:
        guard.restore()
    if guard.received:
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(AttributeError, OSError, ValueError):
                stream.flush()
        if reraise_sigterm:
            signal.raise_signal(signal.SIGTERM)
        elif callable(guard._previous):
            guard._previous(int(signal.SIGTERM), None)


async def _serve_with_sigterm(
    server: _AsyncServer,
    host: str,
    port: int,
    sockets: list[socket.socket] | None,
    sigterm: _SigtermGuard,
) -> None:
    serving = asyncio.ensure_future(server(host, port, sockets=sockets))
    try:
        while not serving.done() and sigterm.installed():
            await asyncio.sleep(0.01)
    except BaseException:
        serving.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await serving
        raise
    sigterm.stop_cancelling()
    await serving


async def _finish_shielded(cleanup: Awaitable[None]) -> None:
    task = asyncio.ensure_future(cleanup)
    cancelled = False
    while True:
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                raise
            cancelled = True
        else:
            break
    if cancelled:
        raise asyncio.CancelledError


def _run_event_loop(coro: Coroutine[object, object, None]) -> None:
    try:
        import uvloop

        uvloop.run(coro)
    except ImportError:
        asyncio.run(coro)


def _close_server_resources(server: object) -> None:
    owners = getattr(server, "_tokenization_owners", None)
    if owners is not None:
        close = getattr(owners, "close", None)
        if callable(close):
            with contextlib.suppress(Exception):
                close()
        with contextlib.suppress(AttributeError, TypeError):
            setattr(server, "_tokenization_owners", None)
    for attr in ("_metrics_stats_executor", "_media_load_executor", "_input_proc_executor"):
        pool = getattr(server, attr, None)
        shutdown = getattr(pool, "shutdown", None)
        if callable(shutdown):
            with contextlib.suppress(Exception):
                shutdown(wait=False, cancel_futures=True)


def _close_tokenization_owners(server: object) -> None:
    _close_server_resources(server)


def launch_engine_client_server(
    host: str,
    port: int,
    llm_args: Mapping[str, object],
    endpoint: str,
    *,
    tool_parser: str | None = None,
    middleware: Sequence[str] = (),
    chat_template: str | None = None,
    served_model_name: str | None = None,
    allow_request_chat_template: bool = False,
    multimodal_server_config: object = None,
    num_input_processor_workers: int = 8,
    num_media_load_workers: int = 8,
    ready_timeout: float = DEFAULT_READY_TIMEOUT_S,
    control_timeout: float = DEFAULT_CONTROL_TIMEOUT_S,
    report_addr: str | None = None,
    graceful_shutdown_timeout: int | None = None,
    reraise_sigterm: bool = True,
) -> None:
    """Serve OpenAI HTTP API over protocol v1 (trtllm.engine.v1) against ``endpoint``."""
    import click

    from tensorrt_llm.commands.serve_cli._net import _publish_bound_address
    from tensorrt_llm.serve.middleware.user_middleware import _apply_fastapi_middlewares
    from tensorrt_llm.serve.openai_server import OpenAIServer

    if port == 0 and not report_addr:
        raise click.UsageError("--port 0 requires --report_addr so clients know the port")

    with _stopped_by_sigterm(reraise_sigterm=reraise_sigterm) as sigterm:
        if sigterm.received:
            return
        try:
            facade = ServeEngineLLM.from_llm_args(
                llm_args,
                endpoint,
                ready_timeout=ready_timeout,
                control_timeout=control_timeout,
            )
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc

        sockets: list[socket.socket] | None = None
        server: OpenAIServer | None = None
        try:
            if sigterm.received:
                asyncio.run(facade.aclose())
                return
            eff_graceful_timeout = (
                graceful_shutdown_timeout
                if graceful_shutdown_timeout is not None
                else getattr(
                    getattr(facade, "args", None), "serve_graceful_shutdown_timeout_s", None
                )
            )
            server = OpenAIServer(
                generator=facade,  # type: ignore[arg-type]
                model=served_model_name or str(llm_args["model"]),
                tool_parser=tool_parser,
                server_role=None,  # type: ignore[arg-type]
                metadata_server_cfg=None,  # type: ignore[arg-type]
                disagg_cluster_config=None,  # type: ignore[arg-type]
                multimodal_server_config=multimodal_server_config,  # type: ignore[arg-type]
                chat_template=chat_template,
                allow_request_chat_template=allow_request_chat_template,
                input_processor_workers=num_input_processor_workers,
                media_load_workers=num_media_load_workers,
                graceful_shutdown_timeout=eff_graceful_timeout,
            )
            adapt_server(server, facade)
            _apply_fastapi_middlewares(server.app, middleware)

            if report_addr or port == 0:
                sock = _bind_socket(host, port)
                try:
                    port = sock.getsockname()[1]
                except BaseException:
                    sock.close()
                    raise
                sockets = [sock]
        except BaseException:
            if server is not None:
                _close_server_resources(server)
            with contextlib.suppress(Exception):
                asyncio.run(facade.aclose())
            raise

        async def _run() -> None:
            sigterm.cancel_on_signal(asyncio.current_task())
            if os.getenv("TRTLLM_SERVER_DISABLE_GC", "0") == "1":
                gc.disable()
            try:
                await facade.start(wait_ready=True)
                if report_addr:
                    _publish_bound_address(report_addr, host, port)
                logger.info(f"Serving trtllm.engine.v1 engine at {endpoint} on {host}:{port}")
                await _serve_with_sigterm(server, host, port, sockets, sigterm)
            finally:
                sigterm.stop_cancelling()

                async def _stop_client() -> None:
                    try:
                        await facade.aclose()
                    finally:
                        await asyncio.to_thread(_close_server_resources, server)

                await _finish_shielded(_stop_client())

        try:
            _run_event_loop(_run())
        finally:
            for sock in sockets or ():
                sock.close()


def launch_engine_frontend(
    host: str,
    port: int,
    llm_args: Mapping[str, object],
    endpoint: str,
    *,
    tool_parser: str | None = None,
    middleware: Sequence[str] = (),
    chat_template: str | None = None,
    served_model_name: str | None = None,
    allow_request_chat_template: bool = False,
    multimodal_server_config: object = None,
    num_input_processor_workers: int = 8,
    num_media_load_workers: int = 8,
    ready_timeout: float | None = DEFAULT_READY_TIMEOUT_S,
    control_timeout: float | None = DEFAULT_CONTROL_TIMEOUT_S,
    report_addr: str | None = None,
    graceful_shutdown_timeout: int | None = None,
    reraise_sigterm: bool = True,
) -> None:
    """Launch an OpenAIServer frontend against an external ``trtllm.engine.v1`` endpoint."""
    launch_engine_client_server(
        host=host,
        port=port,
        llm_args=llm_args,
        endpoint=endpoint,
        tool_parser=tool_parser,
        middleware=middleware,
        chat_template=chat_template,
        served_model_name=served_model_name,
        allow_request_chat_template=allow_request_chat_template,
        multimodal_server_config=multimodal_server_config,
        num_input_processor_workers=num_input_processor_workers,
        num_media_load_workers=num_media_load_workers,
        ready_timeout=(DEFAULT_READY_TIMEOUT_S if ready_timeout is None else ready_timeout),
        control_timeout=(DEFAULT_CONTROL_TIMEOUT_S if control_timeout is None else control_timeout),
        report_addr=report_addr,
        graceful_shutdown_timeout=graceful_shutdown_timeout,
        reraise_sigterm=reraise_sigterm,
    )
