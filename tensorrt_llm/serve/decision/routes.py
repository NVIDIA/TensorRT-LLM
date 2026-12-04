# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""JSON decision endpoints for the generation and embedding services."""

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from pydantic import ValidationError
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect

from tensorrt_llm.executor.utils import CONTEXT_LENGTH_EXCEEDED_CODE

from ..encode_batcher import QueueFullError
from . import openai, systemone
from .openai import OpenAIDecisionRequest, OpenAIDecisionResponse
from .scoring import (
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

_OPENAI_UNION_BRANCH_ERROR_TYPES = frozenset({"string_type", "list_type", "dict_type", "bool_type"})
_OPENAI_DISCRIMINATOR_TAGS = frozenset({"predicate", "choice", "score"})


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


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > max_bytes:
            raise _DecisionBodyError(413, f"The request body exceeds {max_bytes >> 20} MiB.")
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


def _is_pydantic_union_tag(part: Any, index: int, parts: Sequence[Any]) -> bool:
    if not isinstance(part, str):
        return False
    if part in ("str", "bool", "int", "float", "constrained-str") or "[" in part:
        return True
    if part and part[0].isupper():
        return True
    if (
        part in _OPENAI_DISCRIMINATOR_TAGS
        and index > 0
        and isinstance(parts[index - 1], int)
        and index + 1 < len(parts)
    ):
        return True
    return False


def _clean_openai_loc(loc: Sequence[Any]) -> list[str]:
    body_loc = list(loc[1:]) if loc and loc[0] == "body" else list(loc)
    return [
        str(part)
        for i, part in enumerate(body_loc)
        if not _is_pydantic_union_tag(part, i, body_loc)
    ]


def _select_openai_error(errors: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """Prefer a specific field error over a generic union-branch type mismatch."""

    def _rank(err: Mapping[str, Any]) -> tuple[int, int]:
        loc = err.get("loc", ())
        cleaned = _clean_openai_loc(loc)
        tail_is_union_tag = bool(loc) and _is_pydantic_union_tag(loc[-1], len(loc) - 1, loc)
        is_generic_branch = (
            tail_is_union_tag and err.get("type") in _OPENAI_UNION_BRANCH_ERROR_TYPES
        )
        return (0 if is_generic_branch else 1, len(cleaned))

    return max(errors, key=_rank)


def decision_route_handler(route: APIRoute) -> Callable[[Request], Awaitable[Response]]:
    """Validate a public JSON request and format errors for its decision protocol."""
    handle = APIRoute.get_route_handler(route)
    systemone_route = route.path == "/v1/systemone"

    def error(
        request: Request,
        status: int,
        message: Any,
        *,
        param: str | None = None,
        code: str | None = None,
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
        return JSONResponse(body, status_code=status)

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
        except (RequestValidationError, ValidationError) as exc:
            if systemone_route:
                return error(request, 422, systemone.truncate_validation_errors(exc.errors()))
            selected = _select_openai_error(exc.errors())
            param = (
                None
                if selected["type"] == "json_invalid"
                else ".".join(_clean_openai_loc(selected["loc"])) or None
            )
            return error(request, 400, selected["msg"], param=param)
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
    reader = decision_reader(server)
    if reader is None:
        return
    app.state._decision_metrics_collector = server.metrics_collector

    @app.post("/v1/systemone", response_model=SystemOneResponse)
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

    @app.post("/v1/decisions", response_model=OpenAIDecisionResponse)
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
