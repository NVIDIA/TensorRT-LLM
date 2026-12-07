# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-frontend SO_REUSEPORT process group for trtllm.engine.v1 (one SessionService.Stream per frontend)."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import gc
import os
import shutil
import signal
import socket
import subprocess  # nosec B404
import sys
import tempfile
import threading
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from types import FrameType
from typing import TYPE_CHECKING, Protocol

from tensorrt_llm.logger import logger

from .facade import DEFAULT_CONTROL_TIMEOUT_S, DEFAULT_READY_TIMEOUT_S, ServeEngineLLM

if TYPE_CHECKING:
    from tensorrt_llm.serve.multi_frontend import MultiFrontendServing
    from tensorrt_llm.serve.openai_server import OpenAIServer


class _AsyncServer(Protocol):
    """Callable serving entry point implemented by ``OpenAIServer``."""

    def __call__(
        self,
        host: str,
        port: int,
        sockets: list[socket.socket] | None = None,
    ) -> Awaitable[None]: ...


__all__ = [
    "FrontendLaunchConfig",
    "launch_frontends",
    "postproc_share",
]

_FRONTEND_ID_ENV = "TLLM_EXECUTOR_FRONTEND_ID"
_MAX_UNIX_PATH = 107


@dataclasses.dataclass(frozen=True)
class FrontendLaunchConfig:
    """Configuration for launching one or more trtllm.engine.v1 HTTP frontends."""

    host: str
    port: int
    llm_args: Mapping[str, object]
    endpoint: str
    tool_parser: str | None = None
    middleware: Sequence[str] = ()
    chat_template: str | None = None
    served_model_name: str | None = None
    allow_request_chat_template: bool = False
    multimodal_server_config: object = None
    num_input_processor_workers: int = 8
    num_media_load_workers: int = 8
    ready_timeout: float | None = None
    control_timeout: float | None = None
    report_addr: str | None = None
    server_role: object = None
    disagg_cluster_config: object = None
    internal_disagg_auth_key: str | None = None
    graceful_shutdown_timeout: int | None = None
    reraise_sigterm: bool = True


def postproc_share(total: int, num_frontends: int, frontend_id: int) -> int:
    """Divide ``total`` postproc workers evenly across ``num_frontends`` frontends."""
    if total <= 0:
        return 0
    base, extra = divmod(total, num_frontends)
    return max(1, base + (1 if frontend_id < extra else 0))


def _num_frontends(llm_args: Mapping[str, object]) -> int:
    value = llm_args.get("num_serve_frontends")
    if value is None:
        return 1
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"num_serve_frontends must be a positive integer, got {value!r}")
    return value


def _postproc_total(llm_args: Mapping[str, object]) -> int:
    value = llm_args.get("num_postprocess_workers")
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"num_postprocess_workers must be a non-negative integer, got {value!r}")
    return value


def _affinity_port_stride(llm_args: Mapping[str, object]) -> int | None:
    value = llm_args.get("serve_frontend_affinity_port_stride")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"serve_frontend_affinity_port_stride must be an integer, got {value!r}")
    return value


def _address_family(host: str, port: int) -> socket.AddressFamily:
    addr_info = socket.getaddrinfo(host, port, socket.AF_UNSPEC, socket.SOCK_STREAM)
    if all(info[0] == socket.AF_INET6 for info in addr_info):
        return socket.AF_INET6
    return socket.AF_INET


def _bind_shared_port(host: str, port: int, family: socket.AddressFamily) -> socket.socket:
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        sock.bind((host, port))
    except BaseException:
        sock.close()
        raise
    return sock


def _bind_launcher_socket(ipc_dir: str, uds_name: str) -> tuple[socket.socket, str]:
    path = os.path.join(ipc_dir, uds_name)
    if len(os.fsencode(path)) > _MAX_UNIX_PATH:
        raise RuntimeError(
            f"Launcher Unix socket path {path} exceeds {_MAX_UNIX_PATH} bytes; set TMPDIR shorter."
        )
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind(path)
        sock.listen(socket.SOMAXCONN)
    except BaseException:
        sock.close()
        raise
    return sock, path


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

    def bind_loop(
        self,
        loop: asyncio.AbstractEventLoop | None,
        task: asyncio.Task[object] | None,
    ) -> None:
        """Bind the running event loop and cancellable task to this signal guard."""
        self._loop = loop
        self._task = task
        if self.received and task is not None and not task.done():
            self._cancel_task()

    def cancel_on_signal(self, task: asyncio.Task[object] | None) -> None:
        loop = task.get_loop() if task is not None else None
        self.bind_loop(loop, task)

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
            # Propagate to an outer Python signal guard (e.g. managed gRPC launcher's
            # signal tracker) so it can re-raise SIGTERM after completing outer teardown.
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


def _run_event_loop(coro: Awaitable[None]) -> None:
    try:
        import uvloop

        uvloop.run(coro)  # type: ignore[arg-type]
    except ImportError:
        asyncio.run(coro)  # type: ignore[arg-type]


def launch_frontends(config: FrontendLaunchConfig) -> None:
    """Launch 1 or N SO_REUSEPORT frontends; each frontend holds its own SessionService.Stream."""
    from tensorrt_llm.serve.multi_frontend import LAUNCHER_UDS_ENV

    launcher_uds = os.environ.pop(LAUNCHER_UDS_ENV, None)
    num_frontends = _num_frontends(config.llm_args)
    if launcher_uds is not None:
        _serve_attached(config, num_frontends, launcher_uds)
    elif num_frontends == 1:
        from .launch import launch_engine_client_server

        ready_timeout = (
            DEFAULT_READY_TIMEOUT_S if config.ready_timeout is None else config.ready_timeout
        )
        control_timeout = (
            DEFAULT_CONTROL_TIMEOUT_S if config.control_timeout is None else config.control_timeout
        )
        launch_engine_client_server(
            config.host,
            config.port,
            config.llm_args,
            config.endpoint,
            tool_parser=config.tool_parser,
            middleware=config.middleware,
            chat_template=config.chat_template,
            served_model_name=config.served_model_name,
            allow_request_chat_template=config.allow_request_chat_template,
            multimodal_server_config=config.multimodal_server_config,
            num_input_processor_workers=config.num_input_processor_workers,
            num_media_load_workers=config.num_media_load_workers,
            ready_timeout=ready_timeout,
            control_timeout=control_timeout,
            report_addr=config.report_addr,
            server_role=config.server_role,
            disagg_cluster_config=config.disagg_cluster_config,
            internal_disagg_auth_key=config.internal_disagg_auth_key,
            graceful_shutdown_timeout=config.graceful_shutdown_timeout,
            reraise_sigterm=config.reraise_sigterm,
        )
    else:
        _serve_launcher(config, num_frontends)


def _close_tokenization_owners(server: object) -> None:
    """Close ``OpenAIServer._tokenization_owners`` if created (idempotent)."""
    owners = getattr(server, "_tokenization_owners", None)
    if owners is None:
        return
    close = getattr(owners, "close", None)
    if callable(close):
        with contextlib.suppress(Exception):
            close()
    with contextlib.suppress(AttributeError, TypeError):
        setattr(server, "_tokenization_owners", None)


def _build_frontend(
    config: FrontendLaunchConfig,
    *,
    postproc_workers: int,
    serving: MultiFrontendServing,
    want_iteration_stats: bool,
    before_server: Callable[[ServeEngineLLM], None] | None = None,
) -> tuple[ServeEngineLLM, OpenAIServer]:
    from tensorrt_llm.serve.middleware.user_middleware import _apply_fastapi_middlewares
    from tensorrt_llm.serve.openai_server import OpenAIServer

    from .launch import adapt_server

    facade = ServeEngineLLM.from_llm_args(
        config.llm_args,
        config.endpoint,
        ready_timeout=(
            DEFAULT_READY_TIMEOUT_S if config.ready_timeout is None else config.ready_timeout
        ),
        control_timeout=(
            DEFAULT_CONTROL_TIMEOUT_S if config.control_timeout is None else config.control_timeout
        ),
        postproc_workers=postproc_workers,
        server_role=config.server_role,
        want_iteration_stats=want_iteration_stats,
    )
    server: OpenAIServer | None = None
    try:
        if before_server is not None:
            before_server(facade)
        graceful_shutdown_timeout = (
            config.graceful_shutdown_timeout
            if config.graceful_shutdown_timeout is not None
            else getattr(getattr(facade, "args", None), "serve_graceful_shutdown_timeout_s", None)
        )
        server = OpenAIServer(
            generator=facade,  # type: ignore[arg-type]
            model=config.served_model_name or str(config.llm_args["model"]),
            tool_parser=config.tool_parser,
            server_role=config.server_role,  # type: ignore[arg-type]
            metadata_server_cfg=None,  # type: ignore[arg-type]
            disagg_cluster_config=config.disagg_cluster_config,  # type: ignore[arg-type]
            multimodal_server_config=config.multimodal_server_config,  # type: ignore[arg-type]
            chat_template=config.chat_template,
            allow_request_chat_template=config.allow_request_chat_template,
            input_processor_workers=config.num_input_processor_workers,
            media_load_workers=config.num_media_load_workers,
            internal_disagg_auth_key=config.internal_disagg_auth_key,
            multi_frontend_serving=serving,
            graceful_shutdown_timeout=graceful_shutdown_timeout,
        )
        adapt_server(server, facade)
        _apply_fastapi_middlewares(server.app, config.middleware)
    except BaseException:
        if server is not None:
            _close_tokenization_owners(server)
        with contextlib.suppress(Exception):
            asyncio.run(facade.aclose())
        raise
    return facade, server


def _serve_launcher(config: FrontendLaunchConfig, num_frontends: int) -> None:
    from tensorrt_llm.commands.serve import (
        _reserve_multi_frontend_port,
        _share_prometheus_multiproc_dir,
    )
    from tensorrt_llm.commands.serve_cli._net import _diagnose_port_in_use
    from tensorrt_llm.serve._frontend_processes import (
        MultiFrontendMode,
        _frontend_affinity_sockets,
        _spawn_frontend_group,
        _terminate_attached_frontends,
        _watch_attached_frontends,
    )
    from tensorrt_llm.serve.multi_frontend import (
        LAUNCHER_UDS_ENV,
        LAUNCHER_UDS_NAME,
        MultiFrontendServing,
    )

    host, port = config.host, config.port
    if port == 0 or config.report_addr:
        raise ValueError(
            f"port=0 and --report_addr require num_serve_frontends=1 (got {num_frontends})"
        )
    os.environ["TRTLLM_RESPONSES_API_DISABLE_STORE"] = "1"
    postproc_total = _postproc_total(config.llm_args)
    family = _address_family(host, port)
    mode = MultiFrontendMode(num_frontends, is_attached_frontend=False)

    with (
        _stopped_by_sigterm(reraise_sigterm=config.reraise_sigterm) as sigterm,
        contextlib.ExitStack() as stack,
    ):
        ipc_dir = tempfile.mkdtemp(prefix="tllm-grpc-frontends-")
        os.chmod(ipc_dir, 0o700)
        prev_prometheus_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR")

        def _cleanup_ipc_dir() -> None:
            cur_prometheus_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
            if cur_prometheus_dir and (
                cur_prometheus_dir == ipc_dir or cur_prometheus_dir.startswith(ipc_dir + os.sep)
            ):
                if prev_prometheus_dir is None:
                    os.environ.pop("PROMETHEUS_MULTIPROC_DIR", None)
                else:
                    os.environ["PROMETHEUS_MULTIPROC_DIR"] = prev_prometheus_dir
            shutil.rmtree(ipc_dir, ignore_errors=True)

        stack.callback(_cleanup_ipc_dir)
        stack.enter_context(_reserve_multi_frontend_port(host, port, family))
        sock = stack.enter_context(_bind_shared_port(host, port, family))
        affinity_sock, attached_affinity = stack.enter_context(
            _frontend_affinity_sockets(
                host,
                port,
                family,
                mode,
                _affinity_port_stride(config.llm_args),
                _diagnose_port_in_use,
            )
        )
        uds_sock, uds_path = _bind_launcher_socket(ipc_dir, LAUNCHER_UDS_NAME)
        stack.enter_context(uds_sock)
        facade, server = _build_frontend(
            config,
            postproc_workers=postproc_share(postproc_total, num_frontends, 0),
            serving=MultiFrontendServing(
                launcher_uds=uds_path,
                is_launcher=True,
                frontend_id=0,
                num_frontends=num_frontends,
            ),
            want_iteration_stats=True,
            before_server=lambda f: _share_prometheus_multiproc_dir(f, ipc_dir),
        )
        stack.callback(_close_tokenization_owners, server)
        sockets = [sock, uds_sock]
        if affinity_sock is not None:
            sockets.append(affinity_sock)

        async def run_launcher() -> None:
            sigterm.cancel_on_signal(asyncio.current_task())
            if os.getenv("TRTLLM_SERVER_DISABLE_GC", "0") == "1":
                gc.disable()
            cancelled = threading.Event()
            spawn_fut: asyncio.Future[list[subprocess.Popen[bytes]]] | None = None
            children: list[subprocess.Popen[bytes]] = []
            stop_watch: threading.Event | None = None
            try:
                await facade.start(subscribe_kv_events=True)
                spawn_fut = asyncio.get_running_loop().run_in_executor(
                    None,
                    functools.partial(
                        _spawn_frontend_group,
                        num_frontends,
                        extra_env={LAUNCHER_UDS_ENV: uds_path},
                        cancelled=cancelled,
                        affinity_sockets=attached_affinity,
                    ),
                )
                children = await asyncio.shield(spawn_fut)
                stop_watch = _watch_attached_frontends(children)
                logger.info(
                    f"All {num_frontends} serving frontends are connected to {config.endpoint}; "
                    f"serving on {host}:{port}"
                )
                await _serve_with_sigterm(server, config.host, config.port, sockets, sigterm)
            finally:
                sigterm.stop_cancelling()
                cancelled.set()
                if stop_watch is not None:
                    stop_watch.set()

                async def stop_all() -> None:
                    nonlocal children
                    try:
                        if spawn_fut is not None and not children:
                            await asyncio.wait([spawn_fut])
                            if spawn_fut.exception() is None:
                                children = spawn_fut.result()
                        if children:
                            await asyncio.to_thread(_terminate_attached_frontends, children)
                    finally:
                        try:
                            await facade.aclose()
                        finally:
                            await asyncio.to_thread(_close_tokenization_owners, server)

                await _finish_shielded(stop_all())

        _run_event_loop(run_launcher())


def _serve_attached(config: FrontendLaunchConfig, num_frontends: int, launcher_uds: str) -> None:
    from tensorrt_llm.commands.serve_cli._net import _diagnose_port_in_use
    from tensorrt_llm.serve._frontend_processes import (
        MultiFrontendMode,
        _frontend_affinity_sockets,
        _signal_frontend_ready,
    )
    from tensorrt_llm.serve.multi_frontend import MultiFrontendServing

    raw_id = os.environ.get(_FRONTEND_ID_ENV)
    try:
        frontend_id = int(raw_id) if raw_id is not None else -1
    except ValueError:
        frontend_id = -1
    if not (1 <= frontend_id < num_frontends):
        raise ValueError(
            f"Invalid {_FRONTEND_ID_ENV}={raw_id!r} for num_serve_frontends={num_frontends}"
        )
    os.environ["TRTLLM_RESPONSES_API_DISABLE_STORE"] = "1"
    postproc_total = _postproc_total(config.llm_args)
    host, port = config.host, config.port
    launcher_pid = os.getppid()
    family = _address_family(host, port)
    mode = MultiFrontendMode(num_frontends=num_frontends, is_attached_frontend=True)

    with (
        _stopped_by_sigterm(reraise_sigterm=config.reraise_sigterm) as sigterm,
        contextlib.ExitStack() as stack,
    ):
        sock = stack.enter_context(_bind_shared_port(host, port, family))
        affinity_sock, _ = stack.enter_context(
            _frontend_affinity_sockets(
                host,
                port,
                family,
                mode,
                _affinity_port_stride(config.llm_args),
                _diagnose_port_in_use,
            )
        )
        facade, server = _build_frontend(
            config,
            postproc_workers=postproc_share(postproc_total, num_frontends, frontend_id),
            serving=MultiFrontendServing(
                launcher_uds=launcher_uds,
                is_launcher=False,
                launcher_pid=launcher_pid,
                frontend_id=frontend_id,
                num_frontends=num_frontends,
            ),
            want_iteration_stats=False,
        )
        stack.callback(_close_tokenization_owners, server)
        sockets = [sock]
        if affinity_sock is not None:
            sockets.append(affinity_sock)

        async def run_attached() -> None:
            sigterm.cancel_on_signal(asyncio.current_task())
            if os.getenv("TRTLLM_SERVER_DISABLE_GC", "0") == "1":
                gc.disable()
            try:
                await facade.start(subscribe_kv_events=False)
                _signal_frontend_ready(mode)
                await _serve_with_sigterm(server, config.host, config.port, sockets, sigterm)
            finally:
                sigterm.stop_cancelling()

                async def stop_attached() -> None:
                    try:
                        await facade.aclose()
                    finally:
                        await asyncio.to_thread(_close_tokenization_owners, server)

                await _finish_shielded(stop_attached())

        _run_event_loop(run_attached())
