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
"""Standalone HTTP server for VisualGen image and video generation.

Self-contained under ``tensorrt_llm.serve.api.visual_gen`` with no dependency
on ``OpenAIServer``, ``serve._base``, ``serve.middleware``, or other LLM
serving modules.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import socket
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

import tensorrt_llm.usage as usage
from tensorrt_llm._utils import AdjustedSteadyClock
from tensorrt_llm.inputs.media_io import BaseMediaIO, log_allowed_local_media_path
from tensorrt_llm.logger import logger
from tensorrt_llm.serve import envs
from tensorrt_llm.serve.api.visual_gen._auth import (
    VisualGenReplayCache,
    validate_runtime_control_request,
)
from tensorrt_llm.serve.api.visual_gen.api_router import attach_router, init_serving_state
from tensorrt_llm.serve.api.visual_gen.errors import (
    create_visual_gen_error_response,
    render_visual_gen_validation_error,
)
from tensorrt_llm.serve.api.visual_gen.serving_sessions import SESSION_MAX_MESSAGE_BYTES
from tensorrt_llm.serve.api.visual_gen.utils import check_path_response_policy
from tensorrt_llm.version import __version__ as VERSION

if TYPE_CHECKING:
    from tensorrt_llm.visual_gen import VisualGen

TIMEOUT_KEEP_ALIVE = 5  # seconds.


class _UvicornSignalCompatibilityError(RuntimeError):
    """Raised when Uvicorn cannot support signal terminal telemetry."""


def _ensure_uvicorn_signal_api(server: uvicorn.Server) -> None:
    private_serve = getattr(uvicorn.Server, "_serve", None)
    try:
        parameters = tuple(inspect.signature(private_serve).parameters)
    except (TypeError, ValueError):
        parameters = ()
    if (
        not inspect.iscoroutinefunction(private_serve)
        or parameters != ("self", "sockets")
        or not isinstance(getattr(server, "_captured_signals", None), list)
    ):
        version = getattr(uvicorn, "__version__", "unknown")
        raise _UvicornSignalCompatibilityError(
            "Unsupported Uvicorn signal API in version "
            f"{version}: TRT-LLM requires Server._serve(self, sockets) and "
            "Server._captured_signals for terminal telemetry"
        )


class _VisualGenTelemetryUvicornServer(uvicorn.Server):
    """Uvicorn server that reports captured signals after graceful shutdown."""

    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        _ensure_uvicorn_signal_api(self)

    async def _serve(self, sockets: list[socket.socket] | None = None) -> None:
        await super()._serve(sockets)
        if not self._captured_signals:
            return
        signal_number = self._captured_signals[-1]
        usage.record_observed_signal(signal_number)
        usage.report_exit(
            usage.TerminalOutcome(
                termination_kind="signal",
                exit_code_known=True,
                exit_code=128 + signal_number,
                signal_number=signal_number,
            )
        )


def _create_uvicorn_server(config: uvicorn.Config) -> uvicorn.Server:
    try:
        return _VisualGenTelemetryUvicornServer(config)
    except _UvicornSignalCompatibilityError as exc:
        logger.warning(f"{exc}; continuing with standard Uvicorn without signal terminal telemetry")
        return uvicorn.Server(config)


async def _serve_uvicorn(
    server: uvicorn.Server,
    sockets: list[socket.socket] | None,
    failure: str,
) -> None:
    try:
        await server.serve(sockets=sockets)
    except SystemExit as e:
        if server.started:
            raise
        raise RuntimeError(failure) from e
    if not server.started:
        raise RuntimeError(failure)


class _VisualGenArrivalTimeMiddleware:
    """Stamp each HTTP request with its steady-clock server arrival time."""

    def __init__(self, app: ASGIApp, adjusted_clock: AdjustedSteadyClock) -> None:
        self.app = app
        self._adjusted_clock = adjusted_clock

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            state = scope.setdefault("state", {})
            state["server_arrival_time"] = self._adjusted_clock.now()
        await self.app(scope, receive, send)


def _load_user_middleware(
    middleware: str, *, streaming: bool
) -> type | Callable[..., Awaitable[Response]]:
    try:
        module_path, object_name = middleware.rsplit(".", 1)
    except ValueError as e:
        raise ValueError(
            f"Invalid middleware import path '{middleware}'. Expected format: <module>.<object>."
        ) from e

    imported = getattr(importlib.import_module(module_path), object_name)
    if inspect.isclass(imported):
        http_only = issubclass(imported, BaseHTTPMiddleware)
    elif inspect.iscoroutinefunction(imported):
        http_only = True
    else:
        raise ValueError(f"Invalid middleware {middleware}. Must be a class or an async function.")
    if streaming and http_only:
        raise ValueError(
            f"HTTP-only middleware '{middleware}' cannot protect /v1/sessions. "
            "Use an ASGI middleware class that handles both HTTP and WebSocket scopes "
            "with --visual_gen_streaming."
        )
    return imported


def validate_streaming_middlewares(middlewares: Sequence[str]) -> None:
    """Reject HTTP-only middleware before the launcher loads the model."""
    for middleware in middlewares:
        _load_user_middleware(middleware, streaming=True)


def apply_user_middlewares(app: FastAPI, middlewares: Sequence[str]) -> None:
    """Import and register ``--middleware`` objects on a VisualGen FastAPI app."""
    streaming = getattr(app.state, "visual_gen_serving_sessions", None) is not None
    for middleware in middlewares:
        imported = _load_user_middleware(middleware, streaming=streaming)
        if inspect.isclass(imported):
            app.add_middleware(imported)
        else:
            app.middleware("http")(imported)


class VisualGenServer:
    """Standalone FastAPI server for VisualGen HTTP and WebSocket endpoints."""

    create_error_response = staticmethod(create_visual_gen_error_response)

    def __init__(
        self,
        generator: "VisualGen",
        model: str,
        *,
        metadata_server_cfg: Optional[object] = None,
        media_load_workers: int = 8,
        enable_sessions: bool = False,
        runtime_control_api_key: Optional[str] = None,
        graceful_shutdown_timeout: Optional[int] = None,
    ) -> None:
        """Initialize the standalone VisualGen FastAPI server.

        Args:
            generator: Initialized ``VisualGen`` or ``StreamingVisualGen`` engine.
            model: Served model name or local checkpoint directory path.
            metadata_server_cfg: Unsupported for standalone VisualGen serving;
                must be ``None`` or ``ValueError`` is raised.
            media_load_workers: Thread pool size for loading uploaded and local media.
            enable_sessions: Expose the WebSocket endpoint for a session-capable pipeline.
            runtime_control_api_key: Optional HMAC key enabling ``GET /memory_report``.
            graceful_shutdown_timeout: Optional positive Uvicorn graceful shutdown timeout
                in seconds.
        """
        if metadata_server_cfg is not None:
            raise ValueError("metadata_server_cfg is not supported for standalone VisualGenServer.")
        if graceful_shutdown_timeout is not None and graceful_shutdown_timeout <= 0:
            raise ValueError(
                "graceful_shutdown_timeout must be a positive number of "
                f"seconds, got {graceful_shutdown_timeout}"
            )
        if enable_sessions and not getattr(generator.executor, "supports_sessions", False):
            raise ValueError("The loaded VisualGen pipeline does not support streaming sessions.")
        # Validate path-response policy before creating worker pools.
        check_path_response_policy()

        self.generator = generator
        self.graceful_shutdown_timeout = graceful_shutdown_timeout

        model_dir = Path(model)
        if model_dir.exists() and model_dir.is_dir():
            self.model = model_dir.name
        else:
            self.model = model

        self._runtime_control_api_key = runtime_control_api_key
        self._runtime_control_replay_cache = VisualGenReplayCache()
        self._memory_report_task: Optional[asyncio.Future] = None
        self._adjusted_steady_clock = AdjustedSteadyClock()

        self._media_load_executor = ThreadPoolExecutor(
            max_workers=media_load_workers,
            thread_name_prefix="trtllm_media_load",
        )
        BaseMediaIO.set_executor(self._media_load_executor)
        try:
            log_allowed_local_media_path()

            @asynccontextmanager
            async def lifespan(app: FastAPI) -> AsyncIterator[None]:
                yield
                try:
                    images = app.state.visual_gen_serving_images
                    await images._shutdown_image_edit_tasks()
                finally:
                    try:
                        self.generator.shutdown()
                    finally:
                        BaseMediaIO.clear_executor(self._media_load_executor)
                        self._media_load_executor.shutdown(wait=False, cancel_futures=True)

            self.app = FastAPI(lifespan=lifespan)

            @self.app.exception_handler(RequestValidationError)
            async def validation_exception_handler(
                request: Request, exc: RequestValidationError
            ) -> Response:
                del request
                return render_visual_gen_validation_error(exc, self.create_error_response)

            @self.app.exception_handler(NotImplementedError)
            async def not_implemented_exception_handler(
                request: Request, exc: NotImplementedError
            ) -> Response:
                del request
                return self.create_error_response(
                    message=str(exc),
                    err_type="NotImplementedError",
                    status_code=HTTPStatus.NOT_IMPLEMENTED,
                )

            self.media_storage_path = init_serving_state(
                self.app.state,
                generator=self.generator,
                model=self.model,
                adjusted_clock=self._adjusted_steady_clock,
                media_load_executor=self._media_load_executor,
                enable_sessions=enable_sessions,
            )
            logger.info(f"VisualGen media storage path: {self.media_storage_path}")

            self._register_routes()
            self.app.add_middleware(
                _VisualGenArrivalTimeMiddleware,
                adjusted_clock=self._adjusted_steady_clock,
            )
        except BaseException:
            BaseMediaIO.clear_executor(self._media_load_executor)
            self._media_load_executor.shutdown(wait=False, cancel_futures=True)
            raise

    def _register_routes(self) -> None:
        self.app.add_api_route("/health", self.health, methods=["GET"])
        self.app.add_api_route("/version", self.version, methods=["GET"])
        self.app.add_api_route("/v1/models", self.get_models, methods=["GET"], name="get_model")
        self.app.add_api_route("/metrics", self.get_iteration_stats, methods=["GET"])
        attach_router(self.app)
        self._register_memory_report_route()

    async def health(self) -> Response:
        return Response(status_code=200)

    async def version(self) -> JSONResponse:
        return JSONResponse(content={"version": VERSION})

    async def get_models(self) -> JSONResponse:
        return JSONResponse(
            content={
                "object": "list",
                "data": [
                    {
                        "id": self.model,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "tensorrt_llm",
                    }
                ],
            }
        )

    async def get_iteration_stats(self) -> JSONResponse:
        stats = []
        async for stat in self.generator.get_stats_async(timeout=None):
            stats.append(stat)
        return JSONResponse(content=stats)

    async def _require_runtime_control_auth(self, raw_request: Request) -> None:
        body = await raw_request.body()
        try:
            route = raw_request.scope.get("route")
            route_path = getattr(route, "path", None)
            if route_path is None:
                raise ValueError("Runtime control route is unavailable.")
            validate_runtime_control_request(
                self._runtime_control_api_key,
                raw_request.method,
                route_path,
                body,
                raw_request.headers,
                self._runtime_control_replay_cache,
            )
        except ValueError as error:
            raise HTTPException(
                status_code=HTTPStatus.UNAUTHORIZED,
                detail=str(error),
            ) from error

    def _register_memory_report_route(self) -> None:
        """Serve ``GET /memory_report`` when ``TLLM_MEM_MONITOR`` full mode and a key are set."""
        from tensorrt_llm._torch.memory.monitor.settings import full_mode_requested

        if not full_mode_requested():
            return
        api_key = self._runtime_control_api_key or envs.TRTLLM_RUNTIME_CONTROL_API_KEY
        if not api_key:
            logger.info(
                "GET /memory_report is not served: set "
                "TRTLLM_RUNTIME_CONTROL_API_KEY to serve it with signed "
                "requests. VisualGen.get_memory_report() returns the same reports."
            )
            return
        self._runtime_control_api_key = api_key
        self.app.add_api_route(
            "/memory_report",
            self.memory_report,
            methods=["GET"],
            dependencies=[Depends(self._require_runtime_control_auth)],
        )

    async def memory_report(self) -> JSONResponse:
        """Return GPU memory reports, coalescing concurrent requests."""

        async def _gather() -> object:
            operation = getattr(self.generator, "get_memory_report")
            return await asyncio.to_thread(operation)

        task = self._memory_report_task
        if task is None or task.done():
            task = asyncio.ensure_future(_gather())
            self._memory_report_task = task
        try:
            reports = await asyncio.shield(task)
        except NotImplementedError as error:
            return self.create_error_response(
                message=str(error),
                err_type="NotImplementedError",
                status_code=HTTPStatus.NOT_IMPLEMENTED,
            )
        except Exception as error:
            return JSONResponse(
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                content={"error": {"message": str(error)}},
            )
        return JSONResponse(content={"reports": reports})

    async def __call__(
        self,
        host: str,
        port: int,
        sockets: list[socket.socket] | None = None,
    ) -> None:
        config_kwargs: dict[str, Any] = {}
        if self.graceful_shutdown_timeout is not None:
            config_kwargs["timeout_graceful_shutdown"] = self.graceful_shutdown_timeout
            logger.info(
                f"graceful_shutdown_timeout={self.graceful_shutdown_timeout}: "
                "uvicorn graceful shutdown cancels request handlers "
                f"still running after {self.graceful_shutdown_timeout}s"
            )
        if self.app.state.visual_gen_serving_sessions is not None:
            # The legacy websockets backend also supports a bounded receive queue.
            config_kwargs.update(
                ws_per_message_deflate=False, ws_max_size=SESSION_MAX_MESSAGE_BYTES, ws_max_queue=1
            )
        config = uvicorn.Config(
            self.app,
            host=host,
            port=port,
            log_level="info",
            timeout_keep_alive=TIMEOUT_KEEP_ALIVE,
            **config_kwargs,
        )
        server = _create_uvicorn_server(config)
        await _serve_uvicorn(server, sockets, "VisualGen server failed to start")
