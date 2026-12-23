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
"""Refuse request bodies over a byte limit with 413, counting them as they are read."""

import json

import aiohttp
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Room for everything in a request besides its base64 embeddings: text, media URLs, options.
_NON_EMBEDDING_BYTES = 64 << 20


def request_body_limit(embeds_max_bytes: int) -> int:
    """Return the body limit for the given decoded-embeddings limits.

    The limit allows 3/2 of the embeddings limits for their base64 encoding and 64 MiB for the
    rest of the request. Base64 takes 4/3 of the decoded bytes, and JSON-escaped MIME line breaks
    add under 6%. A request whose other content or JSON escapes take more than these allowances
    can be refused even within the embeddings limits.

    Args:
        embeds_max_bytes: The sum of the per-request decoded-embeddings limits the server applies.
    """
    return 3 * embeds_max_bytes // 2 + _NON_EMBEDDING_BYTES


# What a relaying server reports when a server behind it refused the request body.
RELAYED_REFUSAL_MESSAGE = "Request body is over a server's request body limit."


def is_relayed_refusal(error: BaseException) -> bool:
    """Whether ``error`` is a relayed server's 413, as the disaggregated frontend's client raises it."""
    return isinstance(error, aiohttp.ClientResponseError) and error.status == 413


def declares_more_than(content_length: str, max_bytes: int) -> bool:
    """Whether a Content-Length value is a decimal count over ``max_bytes``.

    The digits are compared as text, so a valid value of any length, leading zeroes included,
    never reaches ``int()``'s digit limit.
    """
    if not (content_length.isascii() and content_length.isdigit()):
        return False
    digits, limit = content_length.lstrip("0"), str(max_bytes)
    return (len(digits), digits) > (len(limit), limit)


def _route_path(scope: Scope) -> str:
    """Return the request path relative to the app's mount point (``root_path``)."""
    path, root = scope["path"], scope.get("root_path", "")
    return path[len(root) :] if root and path.startswith(root) else path


class RequestBodyLimitMiddleware:
    """Answer 413 to a request whose body is over ``max_bytes`` (ASGI middleware).

    A declared Content-Length over the limit is refused before any byte is read. Otherwise the
    body is counted as the app reads it, until the response starts. The app is given at most
    ``max_bytes``. The server reads at most one chunk past it. A body that the app never reads is
    never counted. The refusal uses the Anthropic error envelope under ``/v1/messages`` and the
    OpenAI one elsewhere. Starlette's own RequestBodyLimitMiddleware is not used. It answers a
    declared over-limit body in plain text, outside the API's error envelopes.

    Args:
        app: The app to protect.
        max_bytes: The largest body passed on.
        exempt_routes: (method, path) pairs of routes that bound their own body; their requests
            pass untouched.
    """

    def __init__(
        self,
        app: ASGIApp,
        max_bytes: int,
        exempt_routes: frozenset[tuple[str, str]] = frozenset(),
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.exempt_routes = exempt_routes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or (scope["method"], _route_path(scope)) in self.exempt_routes:
            await self.app(scope, receive, send)
            return
        for name, value in scope["headers"]:
            if name == b"content-length" and declares_more_than(
                value.decode("latin-1"), self.max_bytes
            ):
                await self._refuse(scope, send)
                return
        received = 0
        over = False
        started = False

        async def receive_within_limit() -> Message:
            nonlocal received, over
            if over:
                return {"type": "http.disconnect"}
            message = await receive()
            # After the response starts only a disconnect listener (Starlette's streaming and
            # file responses) reads, discarding what it gets, so the rest is not counted.
            if message["type"] == "http.request" and not started:
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    # The app sees a disconnect and stops reading; its answer is dropped.
                    over = True
                    return {"type": "http.disconnect"}
            return message

        async def send_unless_over(message: Message) -> None:
            nonlocal started
            if not over:
                started = True
                await send(message)

        try:
            await self.app(scope, receive_within_limit, send_unless_over)
        except ClientDisconnect:
            # Raised by a handler reading the body after the synthetic disconnect.
            if not over:
                raise
        if over:
            await self._refuse(scope, send)

    async def _refuse(self, scope: Scope, send: Send) -> None:
        message = f"Request body is over the {self.max_bytes}-byte limit."
        if _route_path(scope).startswith("/v1/messages"):
            error = {"type": "error", "error": {"type": "request_too_large", "message": message}}
        else:
            error = {
                "object": "error",
                "message": message,
                "type": "RequestTooLargeError",
                "param": None,
                "code": 413,
            }
        body = json.dumps(error).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    # No "connection: close": the server discards the rest of the body and keeps
                    # the connection, while a client still uploading would get a reset instead.
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
