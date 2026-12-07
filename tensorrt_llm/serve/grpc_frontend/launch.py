# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch OpenAIServer backed by an external trtllm.engine.v1 gRPC engine."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import os
import socket
from collections.abc import Mapping, Sequence

from tensorrt_llm.logger import logger

from .facade import DEFAULT_CONTROL_TIMEOUT_S, DEFAULT_READY_TIMEOUT_S, ServeEngineLLM, adapt_server

__all__ = [
    "adapt_server",
    "launch_engine_client_server",
    "launch_engine_frontend",
]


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
    server_role: object = None,
    disagg_cluster_config: object = None,
    internal_disagg_auth_key: str | None = None,
    graceful_shutdown_timeout: int | None = None,
    reraise_sigterm: bool = True,
) -> None:
    """Serve OpenAI HTTP API over protocol v1 (trtllm.engine.v1) against ``endpoint``.

    Runs a single frontend process without loading local model weights or starting an
    in-process executor. Supports aggregated and disaggregated ctx/gen worker modes.
    """
    import click

    from tensorrt_llm.commands.serve_cli._net import _publish_bound_address
    from tensorrt_llm.serve.middleware.user_middleware import _apply_fastapi_middlewares
    from tensorrt_llm.serve.openai_server import OpenAIServer

    from .multi_frontend import (
        _close_tokenization_owners,
        _finish_shielded,
        _run_event_loop,
        _serve_with_sigterm,
        _stopped_by_sigterm,
    )

    if port == 0 and not report_addr and not disagg_cluster_config:
        raise click.UsageError(
            "--port 0 requires --report_addr or disagg_cluster_config so clients know the port"
        )
    with _stopped_by_sigterm(reraise_sigterm=reraise_sigterm) as sigterm:
        if sigterm.received:
            return
        try:
            facade = ServeEngineLLM.from_llm_args(
                llm_args,
                endpoint,
                ready_timeout=ready_timeout,
                control_timeout=control_timeout,
                server_role=server_role,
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
                server_role=server_role,  # type: ignore[arg-type]
                metadata_server_cfg=None,  # type: ignore[arg-type]
                disagg_cluster_config=disagg_cluster_config,  # type: ignore[arg-type]
                multimodal_server_config=multimodal_server_config,  # type: ignore[arg-type]
                chat_template=chat_template,
                allow_request_chat_template=allow_request_chat_template,
                input_processor_workers=num_input_processor_workers,
                media_load_workers=num_media_load_workers,
                internal_disagg_auth_key=internal_disagg_auth_key,
                graceful_shutdown_timeout=eff_graceful_timeout,
            )
            adapt_server(server, facade)
            _apply_fastapi_middlewares(server.app, middleware)

            if report_addr or port == 0:
                sock = _bind_socket(host, port)
                try:
                    port = sock.getsockname()[1]
                    if report_addr:
                        _publish_bound_address(report_addr, host, port)
                except BaseException:
                    sock.close()
                    raise
                sockets = [sock]
        except BaseException:
            if server is not None:
                _close_tokenization_owners(server)
            with contextlib.suppress(Exception):
                asyncio.run(facade.aclose())
            raise

        async def _run() -> None:
            sigterm.cancel_on_signal(asyncio.current_task())
            if os.getenv("TRTLLM_SERVER_DISABLE_GC", "0") == "1":
                gc.disable()
            try:
                await facade.start(wait_ready=True, subscribe_kv_events=True)
                logger.info(f"Serving trtllm.engine.v1 engine at {endpoint} on {host}:{port}")
                await _serve_with_sigterm(server, host, port, sockets, sigterm)
            finally:
                sigterm.stop_cancelling()

                async def _stop_client() -> None:
                    try:
                        await facade.aclose()
                    finally:
                        await asyncio.to_thread(_close_tokenization_owners, server)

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
    server_role: object = None,
    disagg_cluster_config: object = None,
    internal_disagg_auth_key: str | None = None,
    graceful_shutdown_timeout: int | None = None,
    reraise_sigterm: bool = True,
) -> None:
    """Launch 1 or N OpenAIServer frontends against an external ``trtllm.engine.v1`` endpoint.

    Dispatches through :func:`launch_frontends` so ``num_serve_frontends > 1`` spawns an
    ``SO_REUSEPORT`` frontend process group while ``num_serve_frontends == 1`` runs in-process.
    """
    from .multi_frontend import FrontendLaunchConfig, launch_frontends

    launch_frontends(
        FrontendLaunchConfig(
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
            ready_timeout=ready_timeout,
            control_timeout=control_timeout,
            report_addr=report_addr,
            server_role=server_role,
            disagg_cluster_config=disagg_cluster_config,
            internal_disagg_auth_key=internal_disagg_auth_key,
            graceful_shutdown_timeout=graceful_shutdown_timeout,
            reraise_sigterm=reraise_sigterm,
        )
    )
