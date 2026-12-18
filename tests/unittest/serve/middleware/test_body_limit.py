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
"""RequestBodyLimitMiddleware refuses bodies over its limit with 413 and passes the rest on."""

import asyncio
import importlib.util
import json
import socket
from collections.abc import AsyncIterator, Callable

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from pydantic import BaseModel
from starlette.requests import ClientDisconnect

from tensorrt_llm.serve.anthropic_adapter import anthropic_error_response
from tensorrt_llm.serve.middleware.body_limit import RequestBodyLimitMiddleware
from tensorrt_llm.serve.openai_protocol import ErrorResponse

pytestmark = pytest.mark.cpu_only

_LIMIT = 1024
_PATHS = ["/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"]


def _reading_app(read: list[int]) -> FastAPI:
    """An app whose routes read the whole body and record its size in ``read``."""
    app = FastAPI()

    async def handler(request: Request) -> dict:
        read.append(len(await request.body()))
        return {"read": read[-1]}

    async def ignore(request: Request) -> dict:
        return {}

    for path in _PATHS:
        app.add_api_route(path, handler, methods=["POST"])
    app.add_api_route("/health", ignore, methods=["POST"])
    return app


async def _post(
    app: Callable,
    path: str,
    chunks: list[bytes],
    declared: bool | bytes,
    exempt: frozenset[tuple[str, str]] = frozenset(),
    root_path: str = "",
    path_has_root: bool = True,
) -> tuple[list[dict], int]:
    """Send ``chunks`` through the middleware as one request to ``path`` under ``root_path``.

    ``declared`` sends the body's Content-Length, or the given header value when it is bytes.
    ``path_has_root`` puts ``root_path`` in the scope's path as well, as Starlette mounts do.

    Returns the messages sent back and how many times the middleware called ``receive``.
    """
    # An empty chunk is sent without its optional "body" key.
    pending = [
        {
            "type": "http.request",
            "more_body": i < len(chunks) - 1,
            **({"body": chunk} if chunk else {}),
        }
        for i, chunk in enumerate(chunks)
    ]
    receives = 0

    async def receive() -> dict:
        nonlocal receives
        receives += 1
        return pending.pop(0) if pending else {"type": "http.disconnect"}

    sent = []

    async def send(message: dict) -> None:
        # The ASGI response contract: one start, then bytes bodies until the last one.
        expected = "http.response.start" if not sent else "http.response.body"
        assert message["type"] == expected, sent
        assert not sent or sent[-1]["type"] == "http.response.start" or sent[-1]["more_body"]
        if expected == "http.response.body":
            assert isinstance(message["body"], bytes)
            message.setdefault("more_body", False)
        sent.append(message)

    size = sum(map(len, chunks))
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": (root_path if path_has_root else "") + path,
        "raw_path": ((root_path if path_has_root else "") + path).encode(),
        "root_path": root_path,
        "query_string": b"",
        # Only Content-Length counts; another numeric header over the limit does not.
        "headers": [(b"x-total-bytes", b"99999")]
        + ([(b"content-length", str(size).encode())] if declared is True else [])
        + ([(b"content-length", declared)] if isinstance(declared, bytes) else []),
        "server": ("testserver", 80),
        "client": ("testclient", 50000),
    }
    await RequestBodyLimitMiddleware(app, max_bytes=_LIMIT, exempt_routes=exempt)(
        scope, receive, send
    )
    return sent, receives


@pytest.mark.asyncio
@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize(
    "root_path, path_has_root",
    [("", True), ("/api", True), ("/api", False)],
    ids=["root", "mounted", "root_path_only"],
)
async def test_the_refusal_uses_the_route_envelope(
    path: str, root_path: str, path_has_root: bool
) -> None:
    sent, _ = await _post(
        _reading_app([]),
        path,
        [b"x" * (_LIMIT + 1)],
        True,
        root_path=root_path,
        path_has_root=path_has_root,
    )
    start, body = sent
    assert start["status"] == 413
    assert not body["more_body"]
    headers = dict(start["headers"])
    assert headers[b"content-type"] == b"application/json"
    assert headers[b"content-length"] == str(len(body["body"])).encode()
    # The server discards the rest of the body and keeps the connection (see the uvicorn test).
    assert b"connection" not in headers
    message = f"Request body is over the {_LIMIT}-byte limit."
    if path.startswith("/v1/messages"):
        expected = json.loads(anthropic_error_response(message, "request_too_large", 413).body)
    else:
        expected = ErrorResponse(message=message, type="RequestTooLargeError", code=413)
        expected = expected.model_dump()
    assert json.loads(body["body"]) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "declared",
    # Leading zeroes past int()'s 4300-digit limit still make a valid length.
    [True, False, b"many", b"0" * 4500 + b"9999"],
    ids=["content_length", "chunked", "bad_length", "zero_padded_length"],
)
# Over in total across chunks each under the limit, one byte over, and in a single chunk.
@pytest.mark.parametrize(
    "sizes", [[600, 600, 600], [512, 513], [1025]], ids=["over", "one_over", "one_chunk"]
)
async def test_body_over_the_limit_gets_413(declared: bool | bytes, sizes: list[int]) -> None:
    read = []
    sent, receives = await _post(_reading_app(read), _PATHS[0], [b"x" * n for n in sizes], declared)
    assert sent[0]["status"] == 413
    assert read == []
    # A declared size is refused unread; a chunked body is read until it is over the limit.
    assert receives == (0 if declared not in (False, b"many") else min(len(sizes), 2))


@pytest.mark.asyncio
@pytest.mark.parametrize("declared", [True, False], ids=["content_length", "chunked"])
async def test_body_at_the_limit_reaches_the_handler(declared: bool) -> None:
    read = []
    chunks = [b"x" * (_LIMIT // 2)] * 2 + [b""]
    sent, _ = await _post(_reading_app(read), _PATHS[0], chunks, declared)
    assert sent[0]["status"] == 200
    assert json.loads(sent[1]["body"]) == {"read": _LIMIT}
    assert read == [_LIMIT]


@pytest.mark.asyncio
async def test_receive_after_the_overflow_reads_nothing_more() -> None:
    seen = []

    async def app(scope: dict, receive: Callable, send: Callable) -> None:
        for _ in range(4):
            seen.append((await receive())["type"])

    sent, receives = await _post(app, _PATHS[0], [b"x" * 600] * 3, declared=False)
    assert seen == ["http.request", "http.disconnect", "http.disconnect", "http.disconnect"]
    assert receives == 2
    assert sent[0]["status"] == 413


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sizes, error",
    [([600], ClientDisconnect), ([600, 600], ValueError)],
    ids=["real_disconnect", "error_after_overflow"],
)
async def test_errors_other_than_the_synthetic_disconnect_propagate(
    sizes: list[int], error: type[Exception]
) -> None:
    async def app(scope: dict, receive: Callable, send: Callable) -> None:
        while (await receive())["type"] == "http.request":
            pass
        raise error()

    with pytest.raises(error):
        await _post(app, _PATHS[0], [b"x" * size for size in sizes], declared=False)


@pytest.mark.asyncio
async def test_a_body_read_after_the_response_started_is_not_counted() -> None:
    """What a disconnect listener reads after the response starts passes on uncounted."""
    seen = []

    async def app(scope: dict, receive: Callable, send: Callable) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        while (message := await receive())["type"] == "http.request":
            seen.append(len(message.get("body", b"")))
        await send({"type": "http.response.body", "body": b"done"})

    sent, _ = await _post(app, _PATHS[0], [b"x" * 600] * 3, declared=False)
    assert seen == [600] * 3
    assert [m["type"] for m in sent] == ["http.response.start", "http.response.body"]
    assert sent[1]["body"] == b"done"


@pytest.mark.asyncio
async def test_a_route_that_ignores_its_body_does_not_read_it() -> None:
    sent, receives = await _post(_reading_app([]), "/health", [b"x" * 600] * 3, declared=False)
    assert sent[0]["status"] == 200
    assert receives == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("declared", [True, False], ids=["content_length", "chunked"])
@pytest.mark.parametrize(
    "root_path, path_has_root",
    [("", True), ("/api", True), ("/api", False)],
    ids=["root", "mounted", "root_path_only"],
)
async def test_an_exempt_path_is_passed_on_unlimited(
    declared: bool, root_path: str, path_has_root: bool
) -> None:
    read = []
    path = _PATHS[0]
    sent, _ = await _post(
        _reading_app(read),
        path,
        [b"x" * 600] * 3,
        declared,
        exempt=frozenset({("POST", path)}),
        root_path=root_path,
        path_has_root=path_has_root,
    )
    assert sent[0]["status"] == 200
    assert read == [1800]


@pytest.mark.asyncio
# Another path's exemption, and the same path's for another method.
@pytest.mark.parametrize(
    "exempt", [("POST", "/v1/decisions"), ("GET", _PATHS[0])], ids=["path", "method"]
)
async def test_another_routes_exemption_does_not_pass_a_path_on(exempt: tuple[str, str]) -> None:
    sent, _ = await _post(
        _reading_app([]), _PATHS[0], [b"x" * 600] * 3, False, exempt=frozenset({exempt})
    )
    assert sent[0]["status"] == 413


class _Chat(BaseModel):
    text: str


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "http",
    [
        # uvicorn uses httptools when it is installed; requirements.txt declares plain uvicorn.
        pytest.param(
            "httptools",
            marks=pytest.mark.skipif(
                importlib.util.find_spec("httptools") is None, reason="httptools not installed"
            ),
        ),
        "h11",
    ],
)
@pytest.mark.parametrize("declared", [True, False], ids=["content_length", "chunked"])
async def test_a_client_still_uploading_gets_the_413_from_uvicorn(
    http: str, declared: bool
) -> None:
    """An asyncio client writes the whole body before it reads, and still gets the 413.

    The raw-ASGI tests above cannot see a connection reset, which a ``connection: close`` on the
    refusal causes here.
    """
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(request: _Chat) -> dict:
        return {"length": len(request.text)}

    app.add_middleware(RequestBodyLimitMiddleware, max_bytes=1 << 20)
    client_ports = []

    def record_connection(app: Callable) -> Callable:
        """Record each request's client port, outside the limiter, to see connection reuse."""

        async def recorded(scope: dict, receive: Callable, send: Callable) -> None:
            if scope["type"] == "http":
                client_ports.append(scope["client"][1])
            await app(scope, receive, send)

        return recorded

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(record_connection(app), http=http, log_level="error"))
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    body = b'{"text": "' + b"x" * (16 << 20) + b'"}'

    async def chunks() -> AsyncIterator[bytes]:
        for i in range(0, len(body), 1 << 20):
            yield body[i : i + (1 << 20)]

    async def started() -> None:
        while not server.started:
            # Surfaces a server that failed to start instead of waiting for it.
            assert not serving.done(), serving.result()
            await asyncio.sleep(0.01)

    try:
        await asyncio.wait_for(started(), 30)
        async with httpx.AsyncClient(timeout=30) as client:
            url = f"http://127.0.0.1:{port}/v1/chat/completions"
            headers = {"content-type": "application/json"}
            for _ in range(2):
                response = await client.post(
                    url, content=body if declared else chunks(), headers=headers
                )
                assert response.status_code == 413
                assert response.json()["type"] == "RequestTooLargeError"
            response = await client.post(url, content=b'{"text": "ok"}', headers=headers)
            assert response.json() == {"length": 2}
        # The server discarded each refused body and kept the connection for the next request.
        assert len(client_ports) == 3 and len(set(client_ports)) == 1
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(serving, 30)
        finally:
            sock.close()
