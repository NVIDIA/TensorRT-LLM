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
"""Coordinator requests signed with ``internal_request_auth_key``, and their check."""

import hashlib
import time
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import msgpack
import pytest
from fastapi.testclient import TestClient
from yarl import URL

from tensorrt_llm.serve import coordinator_auth
from tensorrt_llm.serve.coordinator_auth import (
    BODY_DIGEST_HEADER,
    MAX_REQUEST_AGE_S,
    REPLAY_WINDOW,
    SENDER_HEADER,
    SEQUENCE_HEADER,
    TIME_HEADER,
    VERIFIED_HEADER,
    CoordinatorAuthMiddleware,
    CoordinatorBodyLimitMiddleware,
    CoordinatorRequestSigner,
    CoordinatorRequestVerifier,
    CoordinatorSession,
    _SenderWindow,
)
from tensorrt_llm.serve.coordinator_server import CoordinatorServer

pytestmark = pytest.mark.cpu_only


def _coordinator_with_key() -> tuple[TestClient, AsyncMock]:
    service = AsyncMock(cluster_storage=None)
    service.cluster_info.return_value = {}
    return TestClient(CoordinatorServer(service, request_auth_key="key").app), service


def test_coordinator_with_a_key_starts_and_stops_its_service():
    """Lifespan events pass the check, so the coordinator service starts and stops."""
    service = AsyncMock(cluster_storage=None)
    with TestClient(CoordinatorServer(service, request_auth_key="key").app):
        service.start.assert_awaited_once()
    service.stop.assert_awaited_once()


def test_coordinator_accepts_each_signed_request_once():
    """Signed requests pass once each, also when they arrive in another order than signed."""
    client, _ = _coordinator_with_key()
    signer = CoordinatorRequestSigner("key")
    url = URL("http://testserver/cluster_info").with_query({"key": "/workers/a b"})
    signed = [signer.headers("GET", url, b"") for _ in range(4)]
    # The second request signed arrives first, then the first; the fourth arrives
    # before the third.
    for headers in (signed[1], signed[0], signed[3], signed[2]):
        reply = client.get(str(url), headers=headers)
        assert reply.status_code == 200
        assert reply.headers[VERIFIED_HEADER] == "1"
    for headers in signed:
        assert client.get(str(url), headers=headers).status_code == 401


@pytest.mark.parametrize(
    "forgery",
    [
        "unsigned",
        # Over the body limit too: the keyed coordinator checks the signature first.
        "unsigned-oversized",
        "other-key",
        "stale",
        # A signed request changed in one part, which the signature covers.
        "other-method",
        "other-path",
        "other-query",
        "other-body",
        "other-body-and-digest",
        "other-sender",
        "other-sequence",
        "other-time",
    ],
)
def test_coordinator_refuses_a_forged_request(monkeypatch, forgery):
    client, service = _coordinator_with_key()
    signer = CoordinatorRequestSigner("other" if forgery == "other-key" else "key")
    signed_at = time.time() - (MAX_REQUEST_AGE_S + 5 if forgery == "stale" else 0)
    with monkeypatch.context() as clock:
        clock.setattr(coordinator_auth.time, "time", lambda: signed_at)
        headers = signer.headers("GET", URL("http://testserver/cluster_info?key=a"), b"")
    method, target, body = "GET", "/cluster_info?key=a", None
    if forgery == "unsigned":
        headers = {}
    elif forgery == "unsigned-oversized":
        method, headers, body = "POST", {}, b" " * (coordinator_auth.MAX_REQUEST_BODY_BYTES + 1)
    elif forgery == "other-method":
        method = "POST"
    elif forgery == "other-path":
        target = "/health?key=a"
    elif forgery == "other-query":
        target = "/cluster_info?key=b"
    elif forgery in ("other-body", "other-body-and-digest"):
        body = b"tampered"
        if forgery == "other-body-and-digest":
            headers[BODY_DIGEST_HEADER] = hashlib.sha256(body).hexdigest()
    elif forgery == "other-sender":
        headers[SENDER_HEADER] = "0" * 32
    elif forgery == "other-sequence":
        headers[SEQUENCE_HEADER] = str(int(headers[SEQUENCE_HEADER]) + 1)
    elif forgery == "other-time":
        headers[TIME_HEADER] = str(int(headers[TIME_HEADER]) - 1)
    reply = client.request(method, target, headers=headers, content=body)
    assert reply.status_code == 401
    service.cluster_info.assert_not_awaited()
    service.is_ready.assert_not_awaited()


def test_sender_window_forgets_sequence_numbers_past_its_width():
    window = _SenderWindow(1, 0, 0.0)
    latest = 1 + REPLAY_WINDOW + 5
    assert window.admit(latest)
    # Too far below the latest: refused, although it never arrived.
    assert not window.admit(latest - REPLAY_WINDOW)
    # Within the window: accepted once.
    assert window.admit(latest - REPLAY_WINDOW + 1)
    assert not window.admit(latest - REPLAY_WINDOW + 1)


def test_sender_window_reuses_its_bits_on_the_next_lap():
    """Numbers one window apart share a bit, which counts only for the newer one."""
    window = _SenderWindow(1, 0, 0.0)
    assert window.admit(2)
    assert window.admit(REPLAY_WINDOW - 3)
    # Crossing the end of the ring takes the bits of 1 and 2 for REPLAY_WINDOW + 1
    # and + 2.
    assert window.admit(REPLAY_WINDOW + 2)
    assert window.admit(REPLAY_WINDOW + 1)
    assert window.admit(REPLAY_WINDOW)
    assert window.admit(REPLAY_WINDOW - 1)
    for sequence in (REPLAY_WINDOW + 1, REPLAY_WINDOW - 3, 2):
        assert not window.admit(sequence)


def test_coordinator_keeps_a_sender_while_any_of_its_requests_is_fresh(monkeypatch):
    """An idle sender is forgotten only once every request it sent is refused for its time."""
    now = [1_000_000.0]
    monkeypatch.setattr(coordinator_auth.time, "time", lambda: now[0])
    verifier = CoordinatorRequestVerifier("key", clock=lambda: now[0])
    sender, other = CoordinatorRequestSigner("key"), CoordinatorRequestSigner("key")
    url = URL("http://c/cluster_info")

    def admit(headers):
        return verifier.admit("GET", "/cluster_info", [], headers)

    first = sender.headers("GET", url, b"")
    assert admit(first)
    # The clock is set back past the first request, and the sender sends once more.
    now[0] -= 2 * MAX_REQUEST_AGE_S
    assert admit(sender.headers("GET", url, b""))
    # The sender has been idle long enough, but its first request is fresh again.
    now[0] += 2 * MAX_REQUEST_AGE_S + 1
    assert admit(other.headers("GET", url, b""))
    assert admit(first) is None
    # Once its newest request is stale too, the sender is forgotten.
    now[0] += 2 * MAX_REQUEST_AGE_S
    assert admit(other.headers("GET", url, b""))
    assert len(verifier._senders) == 1
    assert admit(first) is None


@pytest.mark.parametrize(
    "query",
    [
        "key=" + "a" * coordinator_auth.MAX_TARGET_BYTES,
        "&".join(["a"] * (coordinator_auth.MAX_QUERY_FIELDS + 1)),
    ],
    ids=["too-long", "too-many-fields"],
)
def test_coordinator_refuses_a_request_target_over_its_limits(query):
    """The query of a request is parsed, before its signature is checked, only within limits."""
    client, service = _coordinator_with_key()
    reply = client.get(f"/cluster_info?{query}")
    assert reply.status_code == 414
    service.cluster_info.assert_not_awaited()


def _limiter(
    app: Callable, keyed: bool
) -> CoordinatorAuthMiddleware | CoordinatorBodyLimitMiddleware:
    """The coordinator's body limit: the auth middleware with a key, the plain limiter without."""
    if keyed:
        return CoordinatorAuthMiddleware(app, "key")
    return CoordinatorBodyLimitMiddleware(app, max_bytes=coordinator_auth.MAX_REQUEST_BODY_BYTES)


async def _send_in_chunks(
    chunks: list[bytes],
    keyed: bool = True,
) -> tuple[list[dict], list[bytes], int]:
    """Send a POST, signed when ``keyed``, whose body arrives in ``chunks`` without a declared length.

    Returns the messages the middleware sends, the bodies the app receives, and
    how many chunks ``receive`` was asked for.
    """
    signed = CoordinatorRequestSigner("key").headers(
        "POST", URL("http://c/output_length"), b"".join(chunks)
    )
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/output_length",
        "query_string": b"",
        "headers": [(name.encode(), value.encode()) for name, value in signed.items()],
    }
    messages = [
        {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1}
        for index, chunk in enumerate(chunks)
    ]
    sent, received = [], []
    reads = 0

    async def receive():
        nonlocal reads
        reads += 1
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    async def app(scope: dict, receive: Callable, send: Callable) -> None:
        body = b""
        while True:
            message = await receive()
            if message["type"] != "http.request":
                break
            body += message["body"]
            if not message["more_body"]:
                received.append(body)
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    await _limiter(app, keyed)(scope, receive, send)
    return sent, received, reads


@pytest.mark.asyncio
async def test_coordinator_passes_on_a_body_sent_in_chunks_at_its_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(coordinator_auth, "MAX_REQUEST_BODY_BYTES", 9)
    sent, received, reads = await _send_in_chunks([b"abcd", b"efghi"])
    assert received == [b"abcdefghi"]
    assert reads == 2
    assert sent[0]["status"] == 200
    assert (VERIFIED_HEADER.encode(), b"1") in sent[0]["headers"]


@pytest.mark.asyncio
@pytest.mark.parametrize("keyed", [True, False], ids=["keyed", "keyless"])
async def test_coordinator_refuses_a_body_sent_in_chunks_over_its_limit(
    monkeypatch: pytest.MonkeyPatch, keyed: bool
) -> None:
    monkeypatch.setattr(coordinator_auth, "MAX_REQUEST_BODY_BYTES", 8)
    sent, received, reads = await _send_in_chunks([b"abcd", b"efghi", b"never_read"], keyed)
    assert sent[0]["status"] == 413
    assert msgpack.unpackb(sent[1]["body"]) == {"error": "coordinator request body too large"}
    assert received == []
    # Reading stopped on the overflowing second chunk; the third was never requested.
    assert reads == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("keyed", [True, False], ids=["keyed", "keyless"])
async def test_coordinator_refuses_a_declared_body_over_its_limit_unread(
    monkeypatch: pytest.MonkeyPatch, keyed: bool
) -> None:
    monkeypatch.setattr(coordinator_auth, "MAX_REQUEST_BODY_BYTES", 8)
    app = AsyncMock()
    signed = CoordinatorRequestSigner("key").headers("POST", URL("http://c/output_length"), b"")
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/output_length",
        "query_string": b"",
        "headers": [
            (b"content-length", b"9"),
            *((name.encode(), value.encode()) for name, value in signed.items()),
        ],
    }
    receive = AsyncMock(side_effect=AssertionError("the body was read"))
    sent = []

    async def send(message):
        sent.append(message)

    await _limiter(app, keyed)(scope, receive, send)
    assert sent[0]["status"] == 413
    assert msgpack.unpackb(sent[1]["body"]) == {"error": "coordinator request body too large"}
    app.assert_not_awaited()


def test_session_signs_the_query_of_the_url_with_its_params():
    """Params extend the query of the URL, as aiohttp's, and the signature covers both."""
    sent = Mock()
    CoordinatorSession(sent, "key").get("http://c/cluster_info?key=a", params={"limit": 2})
    method, target = sent.request.call_args.args
    assert list(target.query.items()) == [("key", "a"), ("limit", "2")]
    headers = sent.request.call_args.kwargs["headers"]
    verifier = CoordinatorRequestVerifier("key")
    assert verifier.admit(method, target.path, list(target.query.items()), headers)


def test_verifier_replay_state_is_scoped_to_one_coordinator_process():
    """Replay windows live in memory per coordinator process.

    Repeats are refused on the same verifier, while a fresh verifier after
    restart accepts a still-fresh request once and refuses a second copy.
    """
    now = 1_700_000_000.0
    headers = CoordinatorRequestSigner("key").headers("POST", URL("http://c/select"), b"body")
    now = float(int(headers["x-trtllm-coordinator-time"]))
    first = CoordinatorRequestVerifier("key", clock=lambda: now)
    assert first.admit("POST", "/select", [], headers) is not None
    assert first.admit("POST", "/select", [], headers) is None
    # Simulated coordinator restart within MAX_REQUEST_AGE_S.
    restarted = CoordinatorRequestVerifier("key", clock=lambda: now + 5.0)
    assert restarted.admit("POST", "/select", [], headers) is not None
    assert restarted.admit("POST", "/select", [], headers) is None


def test_coordinator_server_defaults_request_auth_key_from_service():
    """Legacy CoordinatorServer(service) construction inherits service.request_auth_key."""
    service = SimpleNamespace(
        request_auth_key="secret-key",
        cluster_storage=None,
        cluster_info=AsyncMock(return_value={"is_ready": True}),
        start=AsyncMock(),
        stop=AsyncMock(),
    )
    client = TestClient(CoordinatorServer(service).app)
    assert client.get("/cluster_info").status_code == 401
    # Passing request_auth_key=None explicitly disables middleware.
    unprotected = TestClient(CoordinatorServer(service, request_auth_key=None).app)
    assert unprotected.get("/cluster_info").status_code == 200
