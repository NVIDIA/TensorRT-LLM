# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Requests to the coordinator of a worker fleet, signed with ``internal_request_auth_key``.

With ``internal_request_auth_key`` set, each fleet worker signs every request it sends to
the coordinator with a key derived from it, and the coordinator refuses a request that is
unsigned, signed with another key, timed more than ``MAX_REQUEST_AGE_S`` away from the
coordinator's clock, or already accepted. The signature (HMAC-SHA256, as for registry
records) covers the method, path and query, the sender and sequence number that make each
request unique, the request time and the SHA-256 digest of the body. The key itself is
never sent, and neither requests nor replies are encrypted.
"""

import hashlib
import hmac
import itertools
import re
import secrets
import time
from collections import OrderedDict
from typing import Any, Awaitable, Callable, Iterable, Mapping
from urllib.parse import parse_qsl

import aiohttp
import msgpack
from yarl import URL

from tensorrt_llm.serve.middleware.body_limit import RequestBodyLimitMiddleware
from tensorrt_llm.serve.record_signing import sign_record

# ASGI interfaces of the middleware.
_Message = dict[str, Any]
_Receive = Callable[[], Awaitable[_Message]]
_Send = Callable[[_Message], Awaitable[None]]
_App = Callable[[_Message, _Receive, _Send], Awaitable[None]]

SENDER_HEADER = "x-trtllm-coordinator-sender"
SEQUENCE_HEADER = "x-trtllm-coordinator-sequence"
TIME_HEADER = "x-trtllm-coordinator-time"
BODY_DIGEST_HEADER = "x-trtllm-coordinator-body-sha256"
SIGNATURE_HEADER = "x-trtllm-coordinator-signature"
# Reply header of a coordinator that checked the signature of the request.
VERIFIED_HEADER = "x-trtllm-coordinator-verified"
# The coordinator refuses a signed request timed further than this from its own clock, so
# the clocks of the coordinator and its fleet nodes must agree within it.
MAX_REQUEST_AGE_S = 60
# How far out of order the requests of one sender may arrive and still be accepted.
REPLAY_WINDOW = 1 << 16
# Largest body read from a request whose headers pass. Routing keys grow with the prompt: per
# million tokens at 32 tokens per block, about 2 MiB of 64-character block hashes (v2_sha256)
# or 0.3 MiB of 64-bit ones.
MAX_REQUEST_BODY_BYTES = 16 << 20
# Longest request target (path and query), and most query fields, parsed before the signature is
# checked. The longest coordinator requests are registry requests, whose query holds a key of at
# most 1 KiB plus the cluster name, and at most two fields.
MAX_TARGET_BYTES = 16 << 10
MAX_QUERY_FIELDS = 8

_KEY_LABEL = b"trtllm-disagg-coordinator-request-v1"
_SIGNED_RECORD = "coordinator-request"
_SENDER = re.compile(r"[0-9a-f]{32}")
_SEQUENCE = re.compile(r"[1-9][0-9]{0,17}")
_TIME = re.compile(r"[0-9]{1,12}")
_BODY_DIGEST = re.compile(r"[0-9a-f]{64}")
# The form of a sign_record signature.
_SIGNATURE = re.compile(r"sha256=[0-9a-f]{64}")
# The request headers that the middleware reads, as the ASGI scope holds them.
_READ_HEADERS = frozenset(
    name.encode("latin-1")
    for name in (
        SENDER_HEADER,
        SEQUENCE_HEADER,
        TIME_HEADER,
        BODY_DIGEST_HEADER,
        SIGNATURE_HEADER,
        "content-length",
    )
)
_REFUSAL = msgpack.packb({"error": "coordinator request authentication failed"}, use_bin_type=True)
_TOO_LARGE = msgpack.packb({"error": "coordinator request body too large"}, use_bin_type=True)
_TOO_LONG = msgpack.packb({"error": "coordinator request target too long"}, use_bin_type=True)


class CoordinatorAuthError(ValueError):
    """The coordinator and a fleet worker do not share one ``internal_request_auth_key``."""


def _derive_key(internal_request_auth_key: str) -> str:
    """The key that signs coordinator requests, derived so that it signs nothing else."""
    return hmac.new(
        internal_request_auth_key.encode("utf-8"), _KEY_LABEL, hashlib.sha256
    ).hexdigest()


def _signed_fields(
    method: str,
    path: str,
    query: Iterable[tuple[str, str]],
    sender: str,
    sequence: int,
    timestamp: int,
    body_digest: str,
) -> dict[str, object]:
    return {
        "method": method.upper(),
        "path": path,
        "query": [[name, value] for name, value in query],
        "sender": sender,
        "sequence": sequence,
        "time": timestamp,
        "body": body_digest,
    }


class CoordinatorRequestSigner:
    """Signs the requests of one coordinator client, each with a new sequence number."""

    def __init__(self, internal_request_auth_key: str) -> None:
        self._key = _derive_key(internal_request_auth_key)
        self._sender = secrets.token_hex(16)
        self._sequence = itertools.count(1)

    def headers(self, method: str, url: URL, body: bytes) -> dict[str, str]:
        """Return the headers that authenticate one request to ``url``."""
        sequence = next(self._sequence)
        timestamp = int(time.time())
        body_digest = hashlib.sha256(body).hexdigest()
        fields = _signed_fields(
            method, url.path, url.query.items(), self._sender, sequence, timestamp, body_digest
        )
        return {
            SENDER_HEADER: self._sender,
            SEQUENCE_HEADER: str(sequence),
            TIME_HEADER: str(timestamp),
            BODY_DIGEST_HEADER: body_digest,
            SIGNATURE_HEADER: sign_record(self._key, _SIGNED_RECORD, fields),
        }


def _clear_bits(bits: bytearray, start: int, stop: int) -> None:
    """Clear bits ``start`` to ``stop - 1`` of ``bits``."""
    while start < stop and start & 7:
        bits[start >> 3] &= ~(1 << (start & 7)) & 0xFF
        start += 1
    while start < stop and stop & 7:
        stop -= 1
        bits[stop >> 3] &= ~(1 << (stop & 7)) & 0xFF
    if start < stop:
        bits[start >> 3 : stop >> 3] = bytes((stop - start) >> 3)


class _SenderWindow:
    """The sequence numbers that one sender may still use, once each.

    These are the numbers above ``latest``, and the numbers less than ``REPLAY_WINDOW``
    below it that have not arrived, including those signed before the first request that
    did. Requests signed one after another can arrive in another order, since each finds
    or opens its own connection. ``seen`` holds one bit per number of the window, at the
    number modulo ``REPLAY_WINDOW``. ``newest`` is the latest time an accepted request was
    signed at, and ``last_used`` when the coordinator last accepted one.
    """

    __slots__ = ("latest", "seen", "newest", "last_used")

    def __init__(self, sequence: int, timestamp: int, now: float) -> None:
        self.latest = sequence
        self.seen = bytearray(REPLAY_WINDOW >> 3)
        self._mark(sequence)
        self.newest = timestamp
        self.last_used = now

    def _mark(self, sequence: int) -> None:
        index = sequence % REPLAY_WINDOW
        self.seen[index >> 3] |= 1 << (index & 7)

    def admit(self, sequence: int) -> bool:
        """Whether ``sequence`` may be used; it may not be used again."""
        if sequence > self.latest:
            # The numbers entering the window have not arrived yet.
            entering = sequence - self.latest
            if entering >= REPLAY_WINDOW:
                _clear_bits(self.seen, 0, REPLAY_WINDOW)
            else:
                start = (self.latest + 1) % REPLAY_WINDOW
                stop = start + entering
                _clear_bits(self.seen, start, min(stop, REPLAY_WINDOW))
                if stop > REPLAY_WINDOW:
                    _clear_bits(self.seen, 0, stop - REPLAY_WINDOW)
            self.latest = sequence
        elif sequence <= self.latest - REPLAY_WINDOW:
            return False
        else:
            index = sequence % REPLAY_WINDOW
            if self.seen[index >> 3] >> (index & 7) & 1:
                return False
        self._mark(sequence)
        return True


class CoordinatorRequestVerifier:
    """Accepts each correctly signed coordinator request once."""

    def __init__(
        self, internal_request_auth_key: str, clock: Callable[[], float] = time.time
    ) -> None:
        self._key = _derive_key(internal_request_auth_key)
        self._clock = clock
        # Senders by last accepted request, oldest first.
        self._senders: OrderedDict[str, _SenderWindow] = OrderedDict()

    def admit(
        self,
        method: str,
        path: str,
        query: Iterable[tuple[str, str]],
        headers: Mapping[str, str],
    ) -> str | None:
        """Check a request before its body is read.

        Args:
            method: The request method.
            path: The decoded request path.
            query: The decoded query parameters, in order.
            headers: The request headers, with lowercase names.

        Returns:
            The SHA-256 digest that the body must have, or None to refuse the request.
        """
        sender = headers.get(SENDER_HEADER, "")
        sequence = headers.get(SEQUENCE_HEADER, "")
        timestamp = headers.get(TIME_HEADER, "")
        body_digest = headers.get(BODY_DIGEST_HEADER, "")
        signature = headers.get(SIGNATURE_HEADER, "")
        if not (
            _SENDER.fullmatch(sender)
            and _SEQUENCE.fullmatch(sequence)
            and _TIME.fullmatch(timestamp)
            and _BODY_DIGEST.fullmatch(body_digest)
            and _SIGNATURE.fullmatch(signature)
        ):
            return None
        now = self._clock()
        if abs(now - int(timestamp)) > MAX_REQUEST_AGE_S:
            return None
        fields = _signed_fields(
            method, path, query, sender, int(sequence), int(timestamp), body_digest
        )
        if not hmac.compare_digest(signature, sign_record(self._key, _SIGNED_RECORD, fields)):
            return None
        self._forget_idle_senders(now)
        window = self._senders.get(sender)
        if window is None:
            self._senders[sender] = _SenderWindow(int(sequence), int(timestamp), now)
        elif window.admit(int(sequence)):
            window.newest = max(window.newest, int(timestamp))
            window.last_used = now
            self._senders.move_to_end(sender)
        else:
            return None
        return body_digest

    def _forget_idle_senders(self, now: float) -> None:
        # Every request of a sender whose newest one is this old is refused for its time,
        # even if the clock was set back while it was in use, so its window is no longer
        # needed to refuse a repeat.
        while self._senders:
            window = next(iter(self._senders.values()))
            if (
                now - window.last_used <= 2 * MAX_REQUEST_AGE_S
                or now - window.newest <= MAX_REQUEST_AGE_S
            ):
                return
            self._senders.popitem(last=False)


async def _reply(send: _Send, status: int, body: bytes) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/msgpack"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class CoordinatorAuthMiddleware:
    """Pass on only requests signed with the coordinator key (ASGI middleware).

    Args:
        app: The coordinator application.
        internal_request_auth_key: The key that the coordinator and its fleets share.
    """

    def __init__(self, app: _App, internal_request_auth_key: str) -> None:
        self.app = app
        self._verifier = CoordinatorRequestVerifier(internal_request_auth_key)

    async def __call__(self, scope: _Message, receive: _Receive, send: _Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {}
        for name, value in scope["headers"]:
            name = name.lower()
            if name in _READ_HEADERS:
                headers[name.decode("latin-1")] = value.decode("latin-1")
        query_string = scope["query_string"]
        if (
            len(scope["path"]) + len(query_string) > MAX_TARGET_BYTES
            or query_string.count(b"&") >= MAX_QUERY_FIELDS
        ):
            await _reply(send, 414, _TOO_LONG)
            return
        query = parse_qsl(query_string.decode("latin-1"), keep_blank_values=True)
        body_digest = self._verifier.admit(scope["method"], scope["path"], query, headers)
        if body_digest is None:
            await _reply(send, 401, _REFUSAL)
            return
        declared = headers.get("content-length", "")
        if declared.isdecimal() and int(declared) > MAX_REQUEST_BODY_BYTES:
            await _reply(send, 413, _TOO_LARGE)
            return
        chunks = []
        size = 0
        digest = hashlib.sha256()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > MAX_REQUEST_BODY_BYTES:
                await _reply(send, 413, _TOO_LARGE)
                return
            digest.update(chunk)
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        if not hmac.compare_digest(digest.hexdigest(), body_digest):
            await _reply(send, 401, _REFUSAL)
            return
        # The app keeps the only reference to the body once it has read it, also while a
        # pooled /select waits for a seat.
        unread = [chunks[0] if len(chunks) == 1 else b"".join(chunks)]
        del chunks, chunk, message

        async def receive_body() -> _Message:
            if not unread:
                # The app waits here for the client to disconnect.
                return await receive()
            return {"type": "http.request", "body": unread.pop(), "more_body": False}

        async def send_verified(message: _Message) -> None:
            if message["type"] == "http.response.start":
                message = {
                    **message,
                    "headers": [*message.get("headers", ()), (VERIFIED_HEADER.encode(), b"1")],
                }
            await send(message)

        await self.app(scope, receive_body, send_verified)


class CoordinatorBodyLimitMiddleware(RequestBodyLimitMiddleware):
    """RequestBodyLimitMiddleware for a coordinator without a key, refusing as the keyed one does."""

    async def _refuse(self, scope: _Message, send: _Send) -> None:
        await _reply(send, 413, _TOO_LARGE)


class CoordinatorSession:
    """An aiohttp session to the coordinator that signs every request when given the key.

    Signed requests take their body as bytes. ``request``, ``get``, ``post`` and ``delete``
    are signed; other members are those of the wrapped session.

    Args:
        session: The session that sends the requests; this object closes it.
        internal_request_auth_key: The key that the coordinator and its fleets share, if any.
    """

    def __init__(
        self, session: aiohttp.ClientSession, internal_request_auth_key: str | None = None
    ) -> None:
        self._session = session
        self._signer = (
            None
            if internal_request_auth_key is None
            else CoordinatorRequestSigner(internal_request_auth_key)
        )

    @property
    def signs_requests(self) -> bool:
        return self._signer is not None

    def __getattr__(self, name: str) -> Any:
        """Other members of the wrapped session; requests sent through them are not signed."""
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._session, name)

    @property
    def closed(self) -> bool:
        return self._session.closed

    async def close(self) -> None:
        await self._session.close()

    async def __aenter__(self) -> "CoordinatorSession":
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self.close()

    def get(self, url: str, **kwargs: Any) -> "aiohttp.client._RequestContextManager":
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> "aiohttp.client._RequestContextManager":
        return self.request("POST", url, **kwargs)

    def delete(self, url: str, **kwargs: Any) -> "aiohttp.client._RequestContextManager":
        return self.request("DELETE", url, **kwargs)

    def request(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, str | int] | Iterable[tuple[str, str]] | None = None,
        data: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> "aiohttp.client._RequestContextManager":
        """Send a request as ``aiohttp.ClientSession.request`` does, signed when there is a key."""
        target = URL(url)
        if params:
            # Added to the query of ``url``, as aiohttp adds them.
            pairs = params.items() if isinstance(params, Mapping) else params
            target = target.with_query([*target.query.items(), *pairs])
        if self._signer is not None:
            if "json" in kwargs:
                raise TypeError("A signed coordinator request takes its body as bytes in data")
            body = b"" if data is None else bytes(data)
            headers = {**(headers or {}), **self._signer.headers(method, target, body)}
        return self._session.request(method, target, data=data, headers=headers, **kwargs)
