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

import json
from collections.abc import Callable

import pytest
from fastapi import FastAPI, Request
from starlette.requests import ClientDisconnect

from tensorrt_llm.serve.middleware.body_limit import RequestBodyLimitMiddleware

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
    exempt: frozenset[str] = frozenset(),
    root_path: str = "",
    path_has_root: bool = True,
    sent: list[dict] | None = None,
) -> tuple[list[dict], int]:
    """Send ``chunks`` through the middleware as one request to ``path`` under ``root_path``.

    ``declared`` sends the body's Content-Length, or the given header value when it is bytes.
    ``path_has_root`` puts ``root_path`` in the scope's path as well, as Starlette mounts do.
    Messages sent back are also appended to ``sent`` when given, so they survive an error.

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

    sent = [] if sent is None else sent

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
    await RequestBodyLimitMiddleware(app, max_bytes=_LIMIT, exempt_paths=exempt)(
        scope, receive, send
    )
    return sent, receives


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "declared", [True, False, b"many"], ids=["content_length", "chunked", "bad_length"]
)
@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize(
    "root_path, path_has_root",
    [("", True), ("/api", True), ("/api", False)],
    ids=["root", "mounted", "root_path_only"],
)
# Over in total across chunks each under the limit, one byte over, and in a single chunk.
@pytest.mark.parametrize(
    "sizes", [[600, 600, 600], [512, 513], [1025]], ids=["over", "one_over", "one_chunk"]
)
async def test_body_over_the_limit_gets_413_in_the_route_envelope(
    path: str, declared: bool | bytes, sizes: list[int], root_path: str, path_has_root: bool
) -> None:
    read = []
    sent, receives = await _post(
        _reading_app(read),
        path,
        [b"x" * size for size in sizes],
        declared,
        root_path=root_path,
        path_has_root=path_has_root,
    )
    start, body = sent
    assert start["status"] == 413
    assert not body["more_body"]
    headers = dict(start["headers"])
    assert headers[b"content-type"] == b"application/json"
    assert headers[b"content-length"] == str(len(body["body"])).encode()
    assert headers[b"connection"] == b"close"
    message = f"Request body is over the {_LIMIT}-byte limit."
    if path.startswith("/v1/messages"):
        expected = {"type": "error", "error": {"type": "request_too_large", "message": message}}
    else:
        expected = {
            "object": "error",
            "message": message,
            "type": "RequestTooLargeError",
            "param": None,
            "code": 413,
        }
    assert json.loads(body["body"]) == expected
    assert read == []
    # A declared size is refused unread; a chunked body is read until it is over the limit.
    assert receives == (0 if declared is True else min(len(sizes), 2))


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
async def test_overflow_after_the_response_started_ends_it_with_an_error() -> None:
    async def app(scope: dict, receive: Callable, send: Callable) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        while (await receive())["type"] == "http.request":
            pass
        await send({"type": "http.response.body", "body": b"late"})

    sent = []
    with pytest.raises(RuntimeError, match="after the response started"):
        await _post(app, _PATHS[0], [b"x" * 600] * 2, declared=False, sent=sent)
    # Only the start escaped: the client never sees the response complete.
    assert sent == [{"type": "http.response.start", "status": 200, "headers": []}]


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
@pytest.mark.parametrize("exempted", [True, False], ids=["exempt", "other_path"])
async def test_an_exempt_path_is_passed_on_unlimited(
    declared: bool, root_path: str, path_has_root: bool, exempted: bool
) -> None:
    read = []
    path = _PATHS[0]
    sent, _ = await _post(
        _reading_app(read),
        path,
        [b"x" * 600] * 3,
        declared,
        exempt=frozenset({path if exempted else "/v1/decisions"}),
        root_path=root_path,
        path_has_root=path_has_root,
    )
    if exempted:
        assert sent[0]["status"] == 200
        assert read == [1800]
    else:
        assert sent[0]["status"] == 413
