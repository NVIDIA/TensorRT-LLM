# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""JSON decision endpoints for the generation and embedding services."""

import asyncio
import logging
import math
from typing import TYPE_CHECKING
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect

from tensorrt_llm.executor.utils import CONTEXT_LENGTH_EXCEEDED_CODE

from ..encode_batcher import QueueFullError
from . import openai, systemone
from .openai import OpenAIDecisionRequest, OpenAIDecisionResponse
from .scoring import DecisionReader, DecisionRequestError, decision_reader, score_decision_questions
from .systemone import SystemOneBodyError, SystemOneRequest, SystemOneResponse

if TYPE_CHECKING:
    from ..openai_server import OpenAIServer


def _content_encodings(request: Request) -> list[str]:
    return [
        value.strip().lower()
        for header in request.headers.getlist("content-encoding")
        for value in header.split(",")
        if value.strip()
    ]


async def _read_systemone_body(request: Request, encodings: list[str]) -> None:
    """Apply the System One request rules before FastAPI validates the body."""
    systemone.validate_encodings(encodings)
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > systemone.MAX_BODY_BYTES:
            raise SystemOneBodyError(413, "The request body exceeds 32 MiB.")
    raw, body = await asyncio.to_thread(systemone.decode_body, bytes(data), encodings)
    # FastAPI reads the cached body and JSON value instead of the consumed stream.
    request._body = raw
    request._json = body


def decision_route_handler(route: APIRoute):
    """Validate a public JSON request and format errors for its decision protocol."""
    handle = APIRoute.get_route_handler(route)
    systemone_route = route.path == "/v1/systemone"

    def error(status, message, *, param=None, code=None):
        if systemone_route:
            body = {"detail": message}
        else:
            category = {429: "rate_limit_error", 500: "server_error"}.get(
                status, "invalid_request_error"
            )
            body = {"error": {"message": message, "type": category, "code": code, "param": param}}
        return JSONResponse(body, status_code=status)

    def request_error(exc: DecisionRequestError):
        if not systemone_route:
            code = CONTEXT_LENGTH_EXCEEDED_CODE if exc.context_length else None
            return error(400, str(exc), param=exc.question, code=code)
        message = str(exc) if exc.question is None else f"Question {exc.question!r}: {exc}"
        if exc.context_length:
            return error(400, {"code": "max_tokens_exceeded", "message": message})
        return error(400, message)

    async def serve(request: Request):
        media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
        if media_type != "application/json" or request.headers.get("x-trtllm-msgpack") == "1":
            return error(415, "Send an application/json request.")
        encodings = _content_encodings(request)
        try:
            if systemone_route:
                await _read_systemone_body(request, encodings)
            elif encodings not in ([], ["identity"]):
                return error(415, "Send an uncompressed application/json request.")
            return await handle(request)
        except SystemOneBodyError as exc:
            return error(exc.status, str(exc))
        except RequestValidationError as exc:
            errors = [{k: e[k] for k in ("loc", "msg", "type")} for e in exc.errors()]
            if systemone_route:
                return error(422, errors)
            first = errors[0]
            param = (
                None
                if first["type"] == "json_invalid"
                else ".".join(map(str, first["loc"][1:])) or None
            )
            return error(400, first["msg"], param=param)
        except HTTPException as exc:
            return error(
                exc.status_code,
                exc.detail,
                param="model" if exc.status_code == 404 else None,
                code="model_not_found" if exc.status_code == 404 else None,
            )
        except DecisionRequestError as exc:
            return request_error(exc)
        except QueueFullError as exc:
            # TypeSafe reports a temporarily overloaded service with 529.
            return error(529 if systemone_route else 429, str(exc))
        except ClientDisconnect:
            return Response(status_code=499)
        except Exception:
            logging.getLogger(__name__).exception("Decision scoring failed")
            return error(500, "Decision scoring failed.")

    if systemone_route:
        return serve

    async def openai_response(request: Request):
        response = await serve(request)
        response.headers["x-request-id"] = uuid4().hex
        return response

    return openai_response


async def _read(raw: Request, server, reader: DecisionReader, state, questions, names):
    async def disconnected():
        while (await raw.receive())["type"] != "http.disconnect":
            pass

    scoring = asyncio.create_task(score_decision_questions(server, reader, state, questions))
    watching = asyncio.create_task(disconnected())
    try:
        await asyncio.wait((scoring, watching), return_when=asyncio.FIRST_COMPLETED)
        if not scoring.done():
            return None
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

    @app.post("/v1/systemone", response_model=SystemOneResponse)
    async def create_systemone(request: SystemOneRequest, raw: Request):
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
        if rows is None:
            return Response(status_code=499)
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
    async def decisions(request: OpenAIDecisionRequest, raw: Request):
        if request.model not in (server.model, str(server.generator.args.model)):
            raise HTTPException(404, "The requested model is not served.")
        questions = [openai.read_question(q) for q in request.questions]
        names = [f"questions.{i}" for i in range(len(questions))]
        rows = await _read(raw, server, reader, request.evidence(), questions, names)
        if rows is None:
            return Response(status_code=499)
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
