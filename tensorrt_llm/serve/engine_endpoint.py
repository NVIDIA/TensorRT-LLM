# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Thin OpenAIServer adapter for external trtllm.engine.v1 gRPC engines."""

from __future__ import annotations

import json
import signal
import sys
from collections.abc import Awaitable, Callable
from http import HTTPStatus
from typing import Protocol

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute

from tensorrt_llm.executor.utils import EngineDeadError
from tensorrt_llm.llmapi.engine_client.grpc.errors import (
    EngineClientError,
    EngineRequestError,
    EngineUnavailableError,
    EngineUnsupportedError,
)
from tensorrt_llm.llmapi.engine_client.grpc_proxy import GenerationExecutorGrpcProxy
from tensorrt_llm.logger import logger

__all__ = [
    "adapt_engine_endpoint_server",
    "is_external_grpc_engine",
]

_ERROR_TYPES: dict[HTTPStatus, str] = {
    HTTPStatus.BAD_REQUEST: "BadRequestError",
    HTTPStatus.CONFLICT: "ConflictError",
    HTTPStatus.NOT_IMPLEMENTED: "NotImplementedError",
    HTTPStatus.SERVICE_UNAVAILABLE: "ServiceUnavailableError",
    HTTPStatus.GATEWAY_TIMEOUT: "GatewayTimeoutError",
    HTTPStatus.INTERNAL_SERVER_ERROR: "InternalServerError",
}

_UNSUPPORTED_ROUTES: dict[tuple[str, str], str] = {
    (
        "POST",
        "/start_profile",
    ): "/start_profile is not supported on external trtllm.engine.v1 frontends",
    (
        "POST",
        "/stop_profile",
    ): "/stop_profile is not supported on external trtllm.engine.v1 frontends",
    (
        "GET",
        "/memory_report",
    ): "/memory_report is not supported on external trtllm.engine.v1 frontends",
}


class _AdaptableServer(Protocol):
    app: FastAPI
    generator: object

    async def get_server_info(self) -> JSONResponse: ...

    def create_error_response(
        self,
        message: str,
        err_type: str = ...,
        status_code: HTTPStatus = ...,
    ) -> Response: ...

    def _create_not_supported_error(self, message: str) -> Response: ...


def is_external_grpc_engine(generator: object) -> bool:
    """Return True when ``generator`` is backed by ``GenerationExecutorGrpcProxy``."""
    return isinstance(getattr(generator, "_executor", None), GenerationExecutorGrpcProxy)


def _stop_frontend_on_engine_lost(proxy: GenerationExecutorGrpcProxy) -> None:
    if not proxy.doing_shutdown:
        logger.error(
            f"External trtllm.engine.v1 engine {proxy.endpoint} was lost; "
            "initiating frontend shutdown"
        )
        signal.raise_signal(signal.SIGINT)


def adapt_engine_endpoint_server(server: _AdaptableServer) -> bool:
    """Adapt ``OpenAIServer`` when backed by ``GenerationExecutorGrpcProxy`` (idempotent).

    Returns ``True`` when the generator is backed by an external gRPC engine proxy
    and the server has been adapted (including repeat calls), or ``False`` otherwise.
    """
    executor = getattr(server.generator, "_executor", None)
    if not isinstance(executor, GenerationExecutorGrpcProxy):
        return False

    if getattr(server, "_engine_grpc_adapted", False):
        return True
    setattr(server, "_engine_grpc_adapted", True)

    if executor._on_engine_lost is None:
        executor._on_engine_lost = _stop_frontend_on_engine_lost
        if executor._engine_lost_notified:
            _stop_frontend_on_engine_lost(executor)

    app = server.app

    if not getattr(server, "_is_visual_gen", False):
        original_server_info = server.get_server_info

        async def server_info() -> JSONResponse:
            response = await original_server_info()
            if response.status_code != HTTPStatus.OK:
                return response
            content = json.loads(response.body)
            content.update(executor.engine_server_info())
            content["engine"] = executor.engine_block()
            return JSONResponse(content=content, status_code=response.status_code)

        server.get_server_info = server_info
        routes = app.router.routes
        server_info_routes = [
            route
            for route in list(routes)
            if isinstance(route, APIRoute)
            and route.path == "/server_info"
            and "GET" in route.methods
        ]
        include_in_schema = any(r.include_in_schema for r in server_info_routes)
        server_info_deps = list(server_info_routes[0].dependencies) if server_info_routes else []
        for route in server_info_routes:
            routes.remove(route)
        app.add_api_route(
            "/server_info",
            server_info,
            methods=["GET"],
            include_in_schema=include_in_schema,
            dependencies=server_info_deps,
            response_model=None,
        )

        # OpenAIServer's /start_profile, /stop_profile, and /memory_report handlers catch
        # RuntimeError/Exception and downgrade them to HTTP 500 before FastAPI's exception
        # handlers run. Replace those routes on external-engine frontends so callers receive
        # a clean HTTP 501 NotImplementedError while keeping route dependencies (such as
        # /memory_report's runtime-control auth) intact.
        def _make_unsupported_endpoint(message: str) -> Callable[[], Awaitable[Response]]:
            async def _unsupported_endpoint() -> Response:
                return server._create_not_supported_error(message)

            return _unsupported_endpoint

        for (method, path), msg in _UNSUPPORTED_ROUTES.items():
            matched_routes = [
                route
                for route in list(routes)
                if isinstance(route, APIRoute) and route.path == path and method in route.methods
            ]
            if not matched_routes:
                continue
            route_in_schema = any(r.include_in_schema for r in matched_routes)
            route_dependencies = list(matched_routes[0].dependencies)
            for route in matched_routes:
                routes.remove(route)
            app.add_api_route(
                path,
                _make_unsupported_endpoint(msg),
                methods=[method],
                include_in_schema=route_in_schema,
                dependencies=route_dependencies,
                response_model=None,
            )

    async def unsupported_handler(request: object, error: Exception) -> Response:
        del request
        return server._create_not_supported_error(str(error))

    app.add_exception_handler(EngineUnsupportedError, unsupported_handler)

    create_error_response = server.create_error_response

    def create_status_error_response(
        message: str,
        err_type: str = "BadRequestError",
        status_code: HTTPStatus = HTTPStatus.BAD_REQUEST,
    ) -> Response:
        err = sys.exc_info()[1]
        if status_code == HTTPStatus.BAD_REQUEST:
            if isinstance(err, EngineUnsupportedError):
                status_code = HTTPStatus(getattr(err, "http_status", HTTPStatus.NOT_IMPLEMENTED))
                err_type = _ERROR_TYPES.get(status_code, "NotImplementedError")
            elif isinstance(err, EngineRequestError):
                status_code = HTTPStatus(err.http_status)
                err_type = _ERROR_TYPES.get(status_code, "InternalServerError")
            elif isinstance(err, (EngineUnavailableError, EngineDeadError)):
                status_code = HTTPStatus.SERVICE_UNAVAILABLE
                err_type = _ERROR_TYPES.get(status_code, "ServiceUnavailableError")
            elif isinstance(err, EngineClientError):
                status_code = HTTPStatus.INTERNAL_SERVER_ERROR
                err_type = _ERROR_TYPES.get(status_code, "InternalServerError")
        return create_error_response(message, err_type, status_code)

    server.create_error_response = create_status_error_response
    return True
