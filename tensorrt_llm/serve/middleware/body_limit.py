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
from typing import Any, Awaitable, Callable

from starlette.requests import ClientDisconnect

_Message = dict[str, Any]
_Receive = Callable[[], Awaitable[_Message]]
_Send = Callable[[_Message], Awaitable[None]]
_App = Callable[[_Message, _Receive, _Send], Awaitable[None]]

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


def _route_path(scope: _Message) -> str:
    """Return the request path relative to the app's mount point (``root_path``)."""
    path, root = scope["path"], scope.get("root_path", "")
    return path[len(root) :] if root and path.startswith(root) else path


class RequestBodyLimitMiddleware:
    """Answer 413 to a request whose body is over ``max_bytes`` (ASGI middleware).

    A declared Content-Length over the limit is refused before any byte is read. Otherwise the
    body is counted as the app reads it, so the app is given at most ``max_bytes`` plus one chunk.
    A body that the app never reads is never counted. The refusal uses the Anthropic error
    envelope under ``/v1/messages`` and the OpenAI one elsewhere.

    Args:
        app: The app to protect.
        max_bytes: The largest body passed on.
        exempt_paths: Paths of routes that bound their own body; their requests pass untouched.
    """

    def __init__(
        self, app: _App, max_bytes: int, exempt_paths: frozenset[str] = frozenset()
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.exempt_paths = exempt_paths

    async def __call__(self, scope: _Message, receive: _Receive, send: _Send) -> None:
        if scope["type"] != "http" or _route_path(scope) in self.exempt_paths:
            await self.app(scope, receive, send)
            return
        for name, value in scope["headers"]:
            if name == b"content-length" and value.isdigit() and int(value) > self.max_bytes:
                await self._refuse(scope, send)
                return
        received = 0
        over = False
        started = False

        async def receive_within_limit() -> _Message:
            nonlocal received, over
            if over:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    # The app sees a disconnect and stops reading; its answer is dropped.
                    over = True
                    return {"type": "http.disconnect"}
            return message

        async def send_unless_over(message: _Message) -> None:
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
            if started:
                # The server ends a response that the app leaves unfinished with an error.
                raise RuntimeError(
                    f"Request body went over the {self.max_bytes}-byte limit after the response "
                    "started."
                )
            await self._refuse(scope, send)

    async def _refuse(self, scope: _Message, send: _Send) -> None:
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
                    (b"content-length", str(len(body)).encode()),
                    # The rest of the body is never read, so the connection cannot be reused.
                    (b"connection", b"close"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
