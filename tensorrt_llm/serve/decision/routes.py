# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""JSON decision endpoints for the generation and embedding services."""

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect

from tensorrt_llm._http_body_limit import declares_more_than
from tensorrt_llm.executor.utils import CONTEXT_LENGTH_EXCEEDED_CODE

from ..encode_batcher import QueueFullError
from . import openai, systemone
from .openai import OpenAIDecisionRequest, OpenAIDecisionResponse, OpenAIValidationError
from .scoring import (
    DecisionControlTokenError,
    DecisionReadout,
    DecisionRequestError,
    ReadQuestion,
    ReadResult,
    decision_reader,
    score_decision_questions,
)
from .systemone import (
    SystemOneBodyError,
    SystemOneRequest,
    SystemOneResponse,
    SystemOneValidationError,
)

if TYPE_CHECKING:
    from ..openai_server import OpenAIServer


def _content_encodings(request: Request) -> list[str]:
    return [
        value.strip().lower()
        for header in request.headers.getlist("content-encoding")
        for value in header.split(",")
        if value.strip()
    ]


class _DecisionBodyError(ValueError):
    """A decision request body that failed transport-level checks, with its HTTP status."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


SYSTEMONE_PATH = "/v1/systemone"
DECISIONS_PATH = "/v1/decisions"
# Both routes read their body within MAX_BODY_BYTES and refuse it in their own error format,
# so the server-wide body limit passes them by.
SELF_LIMITED_PATHS = frozenset({SYSTEMONE_PATH, DECISIONS_PATH})


def self_limited_routes(app: FastAPI) -> frozenset[tuple[str, str]]:
    """Return the (method, path) pairs of the self-limited routes mounted on ``app``."""
    return frozenset(
        (method, route.path)
        for route in app.routes
        if isinstance(route, APIRoute) and route.path in SELF_LIMITED_PATHS
        for method in route.methods
    )


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    too_large = _DecisionBodyError(413, f"The request body exceeds {max_bytes >> 20} MiB.")
    if declares_more_than(request.headers.get("content-length", ""), max_bytes):
        # Refused unread, as the server-wide body limit refuses other routes.
        raise too_large
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > max_bytes:
            raise too_large
        data += chunk
    return bytes(data)


async def _read_systemone_body(request: Request, encodings: list[str]) -> None:
    """Apply the System One request rules and validate off the event loop."""
    systemone.validate_encodings(encodings)
    data = await _read_bounded_body(request, systemone.MAX_BODY_BYTES)
    raw, validated = await asyncio.to_thread(systemone.decode_and_validate_body, data, encodings)
    # FastAPI reads the cached body and pre-validated request instead of the consumed stream.
    request._body = raw
    request._json = validated


async def _read_openai_body(request: Request, encodings: list[str]) -> None:
    """Enforce the OpenAI Decisions body cap and validate off the event loop."""
    if encodings not in ([], ["identity"]):
        raise _DecisionBodyError(415, "Send an uncompressed application/json request.")
    data = await _read_bounded_body(request, openai.MAX_BODY_BYTES)
    raw, validated = await asyncio.to_thread(openai.decode_and_validate_body, data)
    # FastAPI reads the cached body and pre-validated request instead of the consumed stream.
    request._body = raw
    request._json = validated


def decision_route_handler(route: APIRoute) -> Callable[[Request], Awaitable[Response]]:
    """Validate a public JSON request and format errors for its decision protocol."""
    handle = APIRoute.get_route_handler(route)
    systemone_route = route.path == SYSTEMONE_PATH

    def error(
        request: Request,
        status: int,
        message: Any,
        *,
        param: str | None = None,
        code: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> JSONResponse:
        metrics = getattr(request.app.state, "_decision_metrics_collector", None)
        if metrics is not None and status >= 400:
            metrics.log_request_error(http_code=status)
        if systemone_route:
            body: dict[str, Any] = {"detail": message}
        else:
            category = {429: "rate_limit_error", 500: "server_error"}.get(
                status, "invalid_request_error"
            )
            body = {"error": {"message": message, "type": category, "code": code, "param": param}}
        return JSONResponse(body, status_code=status, headers=headers)

    def request_error(request: Request, exc: DecisionRequestError) -> JSONResponse:
        if not systemone_route:
            code = CONTEXT_LENGTH_EXCEEDED_CODE if exc.context_length else None
            return error(request, 400, str(exc), param=exc.question, code=code)
        message = str(exc) if exc.question is None else f"Question {exc.question!r}: {exc}"
        if exc.context_length:
            return error(request, 400, {"code": "max_tokens_exceeded", "message": message})
        return error(request, 400, message)

    async def serve(request: Request) -> Response:
        media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
        if media_type != "application/json" or request.headers.get("x-trtllm-msgpack") == "1":
            return error(request, 415, "Send an application/json request.")
        encodings = _content_encodings(request)
        try:
            if systemone_route:
                await _read_systemone_body(request, encodings)
            else:
                await _read_openai_body(request, encodings)
            return await handle(request)
        except (_DecisionBodyError, SystemOneBodyError) as exc:
            return error(request, exc.status, str(exc))
        except SystemOneValidationError as exc:
            return error(request, 422, exc.errors)
        except OpenAIValidationError as exc:
            return error(request, 400, exc.message, param=exc.param)
        except RequestValidationError as exc:
            if systemone_route:
                return error(request, 422, systemone.truncate_validation_errors(exc.errors()))
            message, param = openai.format_openai_validation_errors(
                exc.errors(), strip_body_prefix=True
            )
            return error(request, 400, message, param=param)
        except HTTPException as exc:
            return error(
                request,
                exc.status_code,
                exc.detail,
                param="model" if exc.status_code == 404 else None,
                code="model_not_found" if exc.status_code == 404 else None,
            )
        except DecisionRequestError as exc:
            return request_error(request, exc)
        except QueueFullError as exc:
            # TypeSafe reports a temporarily overloaded service with 529.
            return error(request, 529 if systemone_route else 429, str(exc))
        except ClientDisconnect:
            return Response(status_code=499)
        except DecisionControlTokenError as exc:
            logging.getLogger(__name__).warning("Decision scoring failed: %s", exc)
            return error(request, 500, str(exc), headers={"x-should-retry": "false"})
        except Exception:
            logging.getLogger(__name__).exception("Decision scoring failed")
            return error(request, 500, "Decision scoring failed.")

    if systemone_route:
        return serve

    async def openai_response(request: Request) -> Response:
        response = await serve(request)
        response.headers["x-request-id"] = uuid4().hex
        return response

    return openai_response


async def _read(
    raw: Request,
    server: "OpenAIServer",
    reader: DecisionReadout,
    state: Any,
    questions: list[ReadQuestion],
    names: list[str],
) -> list[ReadResult]:
    async def disconnected() -> None:
        while (await raw.receive())["type"] != "http.disconnect":
            pass

    scoring = asyncio.create_task(
        score_decision_questions(server, reader, state, questions, raw_request=raw)
    )
    watching = asyncio.create_task(disconnected())
    try:
        await asyncio.wait((scoring, watching), return_when=asyncio.FIRST_COMPLETED)
        if not scoring.done():
            raise ClientDisconnect()
        try:
            rows = scoring.result()
        except DecisionRequestError as exc:
            if exc.index is not None:
                exc.question = names[exc.index]
            raise
        if len(rows) != len(questions) or any(
            len(row.probabilities) != len(q.names)
            or not all(0 <= p <= 1 for p in row.probabilities)
            or not math.isclose(sum(row.probabilities), 1.0, abs_tol=1e-5)
            for q, row in zip(questions, rows)
        ):
            raise RuntimeError("Invalid candidate probability distribution")
        return rows
    finally:
        watching.cancel()
        scoring.cancel()
        await asyncio.gather(watching, scoring, return_exceptions=True)


def mount_decision_endpoints(app: FastAPI, server: "OpenAIServer") -> None:
    """Serve both decision endpoints when the loaded model has a candidate readout."""
    try:
        reader = decision_reader(server)
    except Exception as exc:
        logging.getLogger(__name__).warning("/v1/systemone and /v1/decisions are off: %s", exc)
        return
    if reader is None:
        return
    app.state._decision_metrics_collector = server.metrics_collector

    @app.post(SYSTEMONE_PATH, response_model=SystemOneResponse)
    async def create_systemone(request: SystemOneRequest, raw: Request) -> dict[str, Any]:
        if request.model not in (
            server.model,
            str(server.generator.args.model),
            "jev-latest",
            "jev-preview",
        ):
            raise HTTPException(404, "The requested model is not served.")
        names = list(request.questions)
        questions = [systemone.read_question(q) for q in request.questions.values()]
        rows = await _read(raw, server, reader, request.state, questions, names)
        return {
            "model": server.model,
            "answers": {
                name: systemone.answer(q, row)
                for name, q, row in zip(names, questions, rows, strict=True)
            },
            "usage": {
                "input_tokens": sum(r.input_tokens for r in rows),
                "output_tokens": sum(r.output_tokens for r in rows),
            },
        }

    @app.post(DECISIONS_PATH, response_model=OpenAIDecisionResponse)
    async def decisions(request: OpenAIDecisionRequest, raw: Request) -> dict[str, Any]:
        if request.model not in (server.model, str(server.generator.args.model)):
            raise HTTPException(404, "The requested model is not served.")
        questions = [openai.read_question(q) for q in request.questions]
        names = [f"questions.{i}" for i in range(len(questions))]
        rows = await _read(raw, server, reader, request.evidence(), questions, names)
        input_tokens = sum(r.input_tokens for r in rows)
        output_tokens = sum(r.output_tokens for r in rows)
        return {
            "model": server.model,
            "answers": [openai.answer(q, r) for q, r in zip(request.questions, rows, strict=True)],
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "input_tokens_details": {
                    "cached_tokens": sum(r.cached_tokens for r in rows),
                    "cache_write_tokens": 0,
                },
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        }
