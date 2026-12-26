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
"""Protocol constants, exceptions, request tracing, and HTTP wire helpers."""

import asyncio
import itertools
import json
import logging
import math
import time

LOG = logging.getLogger("gateway")

# Hop-by-hop request headers plus the ones this gateway owns. Request framing
# headers (content-length, transfer-encoding, te, trailer) deliberately survive:
# request bodies are relayed byte for byte. SSE response framing is normalized
# separately so the gateway can append a valid terminal error event.
STRIP_REQUEST_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "upgrade",
    "host",
    "x-api-key",
    "authorization",
    "accept-encoding",
    # Owned by the gateway: it is the only identity the backend sees, so a
    # client copy must not ride along beside the one written below. The same
    # for the request id and attempt counter the backend records beside each
    # request: a client-supplied copy would corrupt that join.
    "x-gateway-user",
    "x-gateway-request-id",
    "x-gateway-attempt",
}

MAX_HEAD_BYTES = 64 * 1024

REQUEST_HEAD_TIMEOUT = 15.0

RELAY_CHUNK = 64 * 1024

PENDING_VISIBILITY_GRACE = 60

# A backend this close to its end time is not offered even as a last resort
# (see Fleet.last_resort): a request placed there would be cut before it ends.
LAST_RESORT_MIN_REMAINING = 120.0

# Server errors a request may be retried on another backend for, while nothing
# has reached the client (UpstreamAnswered).
RETRY_STATUSES = frozenset(("500", "502", "503", "504"))

# How often a request held for a backend (--hold-no-backend) looks again.
HOLD_POLL_INTERVAL = 1.0

# Only inference, where a second attempt has no effect beyond its own answer.
# A batch create or an upload is not that: a server error from one does not
# prove that nothing was done.
RETRY_STATUS_PATHS = frozenset(
    ("/v1/responses", "/v1/chat/completions", "/v1/completions", "/v1/messages")
)

# How much of such an answer is held, and for how long, while deciding. An
# error body is a few hundred bytes; one that is not done within these is not
# the quick refusal the retry is for, and is relayed as it comes instead.
HELD_ANSWER_LIMIT = 256 * 1024

HELD_ANSWER_TIMEOUT = 5.0

# The pool `--fleet-dir` describes. Reserved: no extra pool may take the name,
# so a status report or a control request can always say "default" and mean it.
DEFAULT_POOL = "default"

# Identity used when a client sends no key at all. It is an ordinary allowlist
# entry, not a bypass: keyless requests are refused unless this name is listed
# in the users file, and the access log then attributes them all to one shared
# identity.
ANONYMOUS_USER = "anonymous"

# Anthropic-shaped so a client's error handling reports something meaningful
# instead of a bare transport failure.
ERROR_BODIES = {
    401: (
        "authentication_error",
        "unknown api key; ask the gateway owner to add your username to the users file",
    ),
    404: ("not_found_error", "no such gateway endpoint"),
    405: ("invalid_request_error", "this endpoint only accepts POST"),
    502: ("api_error", "backend refused the connection"),
    503: (
        "overloaded_error",
        "no healthy backend right now; the serving job is rotating, retry shortly",
    ),
}

ERROR_REASONS = {
    401: "Unauthorized",
    404: "Not Found",
    405: "Method Not Allowed",
    502: "Bad Gateway",
    503: "Service Unavailable",
}

# The terminal event injected when a backend goes away mid-stream. It is the
# gateway's, not the worker's, and says so: "source" and "code" let a reader of
# a recorded stream (tensorrt_llm/serve/request_trace.py) tell it from an error
# the model's server emitted, which otherwise has the same shape.
SSE_ROTATED = (
    b"event: error\n"
    b'data: {"type":"error","error":{"type":"overloaded_error",'
    b'"code":"backend_rotated","source":"gateway",'
    b'"message":"backend rotated mid-stream; the response is '
    b'incomplete, please resend"}}\n\n'
)

# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
# Monotonic rather than random: request ids exist to be read in a log file, and
# increasing ones also show how many requests the gateway has taken since it
# started. Wrapped so the field stays a fixed width in the access log.
_REQUEST_IDS = itertools.count(1)


def next_request_id():
    return "r%06d" % (next(_REQUEST_IDS) % 1000000)


class ClientAbandoned(ConnectionError):
    """The client hung up while its request was still waiting on the backend.

    Raised by the watcher in `proxy`, not by an I/O call: nothing on the
    client socket fails when the client leaves quietly, so without the watcher
    the gateway learns of the departure only at the first write -- which for a
    request stuck in a saturated backend's queue is minutes away. By then the
    abandoned request has held its queue slot the whole time and every retry
    the client sent has stacked up behind it.
    """


class ClientClosedMidBody(ConnectionError):
    """The client closed its socket before sending the body its head announced.

    Nothing can be done with such a request: the rest of the body is never
    coming. Forwarding the part that did arrive used to leave a backend waiting
    for the remainder and the handler waiting for that backend's answer, until
    garbage collection destroyed the handler mid-await ("Task was destroyed but
    it is pending!"). In production this hit 30 requests on 10-15 and 10-16, each one
    cut off mid-upload in a client-abandon burst. Any failure to read the body
    is now handled the same way: the request is dropped and no backend sees it.
    """


class UpstreamAnswered(ConnectionError):
    """The backend answered with a server error, and nothing has reached the client.

    That is what a backend does in its last seconds. a retiring backend (10-14) answered
    190 requests with 500, about a second each, in the five seconds before it
    went away at its wall clock and the probe noticed. Relayed, each one is a
    failed agent turn -- and the client's own retry carries the same
    conversation id, so the pin sends it straight back to the same backend.
    Raised instead of relaying, so the request can go to another one.

    Carries the answer whole, so that when no other backend can take the
    request the client still gets the backend's own status and message rather
    than a 502 made up here. `answer` is None when the backend cut the answer
    itself off, and then a 502 is the honest reply.

    A ConnectionError tagged "upstream", so that a handler that does not know
    it treats it as the upstream failure it is.
    """

    side = "upstream"

    def __init__(self, status, answer):
        super().__init__("upstream answered %s" % status)
        self.status = status
        self.answer = answer


class SideError(OSError):
    """An I/O failure tagged with the side of the proxy that produced it.

    The relay reads from the backend and writes to the client inside a single
    try block. An untagged OSError from one side is indistinguishable from the
    other, and the handlers used to report every one of them as "upstream
    failed" -- which was simply wrong whenever the client was the end that went
    away. A post-mortem then blames the serving job for a client disconnect.

    Deliberately an OSError subclass rather than a new branch of the exception
    hierarchy: every handler on the request path already catches OSError, so
    adding the tag can never turn a handled failure into an escaped one. The
    tag is purely additive, and code that does not care reads it as before.
    """

    def __init__(self, side, exc):
        super().__init__("%s %s: %s" % (side, type(exc).__name__, exc))
        self.side = side
        self.cause = exc


def error_side(exc, default="unknown"):
    """Name the side an exception came from, for exceptions that carry no tag.

    The default is "unknown" rather than a plausible guess on purpose. Guessing
    is what produced the misleading logs this machinery replaces: an untagged
    failure reported as the likelier side reads exactly like a measured one,
    and there is no way to tell them apart afterwards. A caller that can prove
    the side from its position in the code passes it explicitly.
    """
    return getattr(exc, "side", default)


async def read_upstream(reader, size):
    """Read from the backend, tagging failures with the side."""
    try:
        return await reader.read(size)
    except OSError as exc:
        raise SideError("upstream_read", exc) from exc


async def read_client(reader, size):
    """Read the downstream client's request, tagging failures with the side."""
    try:
        return await reader.read(size)
    except OSError as exc:
        raise SideError("client_read", exc) from exc


async def read_body(reader, rest, headers, limit):
    """Read the whole request body, when it is bounded and worth buffering.

    Returns (body, remainder). A body of None means it was not buffered -- no
    content-length, chunked, or over the limit -- and the caller must fall back
    to pumping `remainder` and whatever follows it. Raises ClientClosedMidBody
    when the client closes before the announced length has arrived.

    Buffering exists only so the conversation can be identified before a
    backend is chosen. It is capped because the alternative, holding an
    unbounded client upload in memory, trades a routing optimisation for an
    availability risk.
    """
    if header_value(headers, "transfer-encoding"):
        return None, rest
    raw = header_value(headers, "content-length")
    if raw is None:
        return None, rest
    try:
        length = int(raw)
    except ValueError:
        return None, rest
    if length <= 0:
        return b"", rest
    if length > limit:
        return None, rest
    chunks = [rest[:length]]
    have = len(chunks[0])
    leftover = rest[length:]
    while have < length:
        # The client's socket, so a failure is the client's: tagged
        # upstream_read, as it used to be, it read like a backend fault.
        chunk = await read_client(reader, min(RELAY_CHUNK, length - have))
        if not chunk:
            # A backend cannot reject a short body "on its own terms", which is
            # what this used to hand over: it waits for the rest, and the rest
            # is not coming. See ClientClosedMidBody.
            raise ClientClosedMidBody("client closed after %d of %d body byte(s)" % (have, length))
        chunks.append(chunk)
        have += len(chunk)
    return b"".join(chunks), leftover


async def write_client(writer, data):
    """Write to the downstream client, tagging failures with the side."""
    try:
        writer.write(data)
        await writer.drain()
    except OSError as exc:
        raise SideError("client_write", exc) from exc


async def hold_answer(reader, rest, headers):
    """Read the body of an upstream answer whole, without relaying any of it.

    `rest` is what arrived with the head. Returns (body, state):

      "whole"    it ended within HELD_ANSWER_LIMIT bytes and
                 HELD_ANSWER_TIMEOUT seconds
      "partial"  it did not; relay it as it comes, `body` first
      "broken"   the backend cut it off: short of its own Content-Length, or
                 with a read error

    Without a Content-Length the end is EOF, which the upstream head's
    `Connection: close` guarantees the backend sends.
    """
    try:
        want = int(header_value(headers, "content-length"))
    except (TypeError, ValueError):
        want = None
    body = bytearray(rest)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + HELD_ANSWER_TIMEOUT
    while True:
        if want is not None and len(body) >= want:
            return bytes(body), "whole"
        left = deadline - loop.time()
        if len(body) > HELD_ANSWER_LIMIT or left <= 0:
            return bytes(body), "partial"
        try:
            chunk = await asyncio.wait_for(read_upstream(reader, RELAY_CHUNK), left)
        except asyncio.TimeoutError:
            return bytes(body), "partial"
        except OSError:
            return bytes(body), "broken"
        if not chunk:
            return bytes(body), "whole" if want is None else "broken"
        body += chunk


class RequestTrace:
    """Per-request diagnostic state, populated as the request progresses.

    Failure logs used to name only the exception. That is not enough to analyse
    anything after the fact: warnings from concurrent requests interleave with
    nothing to correlate them, the side that failed is unrecorded, and both the
    backend's own status code and the stream's progress are discarded at the
    moment they become interesting. Every failure path emits `detail()`, so a
    single grep on the id reconstructs one request end to end.
    """

    __slots__ = (
        "rid",
        "attempt",
        "upstream_status",
        "tracker",
        "request_body_consumed",
        "request_body_error",
        "conversation",
        "pool",
    )

    def __init__(self):
        self.rid = next_request_id()
        # Which try of this request reached the backend: 1, then one more per
        # upstream retry. Forwarded with rid so the backend's own records can
        # name the attempt they belong to.
        self.attempt = 1
        self.upstream_status = None
        self.tracker = None
        self.request_body_consumed = False
        self.request_body_error = None
        self.conversation = None
        # The extra pool the serving backend registered in, so the access log
        # says which fleet answered. None for the default pool, so a
        # default-pool line reads exactly as it did before pools existed.
        self.pool = None

    def detail(self):
        parts = ["rid=%s" % self.rid]
        if self.pool is not None:
            parts.append("pool=%s" % self.pool)
        if self.conversation is not None:
            # Which conversation a failure belongs to is the first thing wanted
            # when one agent session misbehaves and five others are fine.
            parts.append("convo=%s" % short_convo(self.conversation))
        if self.upstream_status is not None:
            parts.append("upstream_status=%s" % self.upstream_status)
        if self.tracker is not None:
            parts.append(self.tracker.progress())
        if self.request_body_error is not None:
            # A client that died mid-upload leaves the backend holding a
            # truncated request, and the backend's reaction to that reads like
            # a server bug unless this says otherwise.
            parts.append("request_body=%s" % self.request_body_error)
        return " ".join(parts)


# ---------------------------------------------------------------------------
# Fleet state
# ---------------------------------------------------------------------------
def format_host_header(host, port=None):
    """Format an HTTP Host header value, bracketing IPv6 literals per RFC 9110."""
    bracketed = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return bracketed if port is None else f"{bracketed}:{port}"


def finite_float(value, field, source=""):
    """Coerce to float, rejecting NaN and infinity.

    float() happily accepts "nan" and "inf", and NaN then poisons every
    comparison it touches: `now - nan > stale_after` is False, so a dead
    backend with a NaN heartbeat never goes stale and is never retired, while
    a NaN end_time makes the max() in the election return an arbitrary winner.
    Both fail silently, which is why they are rejected at the boundary.
    """
    try:
        number = float(value or 0)
    except OverflowError as exc:
        raise ValueError("%s is not finite (%r)%s" % (field, value, source)) from exc
    if not math.isfinite(number):
        raise ValueError("%s is not finite (%r)%s" % (field, value, source))
    return number


def fmt_time(ts):
    if not ts:
        return "unknown"
    return time.strftime("%H:%M:%S", time.localtime(ts))


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
async def read_head(reader, timeout=None):
    """Read up to and including the blank line ending an HTTP head."""
    buf = b""
    deadline = (time.monotonic() + timeout) if timeout and timeout > 0 else None
    while b"\r\n\r\n" not in buf:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError("request head timed out after %.1fs" % timeout)
            chunk = await asyncio.wait_for(reader.read(8192), timeout=remaining)
        else:
            chunk = await reader.read(8192)
        if not chunk:
            return None, b""
        buf += chunk
        if len(buf) > MAX_HEAD_BYTES:
            raise ValueError("head exceeds %d bytes" % MAX_HEAD_BYTES)
    head, _, rest = buf.partition(b"\r\n\r\n")
    return head, rest


def parse_request_head(head):
    lines = head.decode("latin-1").split("\r\n")
    parts = lines[0].split(" ")
    if len(parts) != 3:
        raise ValueError("malformed request line: %r" % lines[0])
    headers = []
    for line in lines[1:]:
        if not line:
            continue
        name, sep, value = line.partition(":")
        if not sep:
            raise ValueError("malformed header: %r" % line)
        headers.append((name.strip(), value.strip()))
    return parts[0], parts[1], headers


def header_value(headers, name):
    name = name.lower()
    for key, value in headers:
        if key.lower() == name:
            return value
    return None


def extract_key(headers):
    key = header_value(headers, "x-api-key")
    if key:
        return key.strip()
    auth = header_value(headers, "authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


def build_response(status, reason, body, extra_headers=()):
    head = [
        "HTTP/1.1 %d %s" % (status, reason),
        "Content-Type: application/json",
        "Content-Length: %d" % len(body),
        "Connection: close",
    ]
    head.extend(extra_headers)
    return ("\r\n".join(head) + "\r\n\r\n").encode("latin-1") + body


def error_response(status, retry_after=None):
    kind, message = ERROR_BODIES[status]
    body = json.dumps({"type": "error", "error": {"type": kind, "message": message}}).encode()
    extra = ["Retry-After: %d" % retry_after] if retry_after else []
    return build_response(status, ERROR_REASONS[status], body, extra)


def json_response(payload, status=200, reason="OK"):
    body = json.dumps(payload, indent=2).encode()
    return build_response(status, reason, body)


def parse_response_head(head):
    lines = head.decode("latin-1").split("\r\n")
    if not lines or not lines[0].startswith("HTTP/"):
        raise ValueError("malformed upstream status line")
    headers = []
    for line in lines[1:]:
        if not line:
            continue
        name, sep, value = line.partition(":")
        if not sep:
            raise ValueError("malformed upstream header: %r" % line)
        headers.append((name.strip(), value.strip()))
    return lines[0], headers


def rewrite_sse_head(status_line, headers):
    """Make downstream SSE framing independent from the upstream framing."""
    owned = {"connection", "content-length", "keep-alive", "trailer", "transfer-encoding"}
    lines = [status_line]
    lines.extend("%s: %s" % (name, value) for name, value in headers if name.lower() not in owned)
    lines.extend(("Transfer-Encoding: chunked", "Connection: close"))
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")


def chunk_frame(payload):
    return b"%x\r\n%s\r\n" % (len(payload), payload)


def short_convo(key):
    """Shorten a conversation key for a log line without losing what it names.

    Truncating the head is worse than useless here: the source prefix is the
    fixed part and the identifier is the tail, so `key[:28]` renders every
    conversation from one client identically -- which is exactly the case the
    log line exists to tell apart. Keep both ends.
    """
    if key is None:
        return "-"
    if len(key) <= 44:
        return key
    return key[:20] + ".." + key[-20:]


async def close(writer):
    try:
        writer.close()
        await writer.wait_closed()
    except (ConnectionError, OSError):
        pass


async def in_thread(fn, *args):
    """Run blocking work on the default executor.

    asyncio.to_thread reads better but is 3.9+, and this file runs under
    whatever python3 the CPU node happens to have -- deliberately, so the
    gateway does not depend on the serving container it outlives.
    """
    return await asyncio.get_running_loop().run_in_executor(None, fn, *args)
