#!/usr/bin/env python3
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
"""What the gateway does in the seconds after a backend stops answering.

The window these cover is small and expensive. A backend dies; the health
probe samples every few seconds and has not run yet; every request routed in
the meantime fails at connect. Measured on this fleet over 21 hours: 2,670
502s, 2,669 of them backend-side, arriving in per-minute bursts -- 551 in one
minute when a backend hung, 192 in another when one hit its walltime.

What made those bursts cost whole campaigns rather than single requests is
that the clients retried and the retries failed too. A retry carries the same
conversation id, the pin still named the dead backend, and the gateway sent it
straight back: conversations took 2 to 8 consecutive 502s and then gave up.
The gateway is the only party in that exchange that knows which backend just
refused, so it is the only one that can route around it.
"""

import asyncio
import importlib.util
import re
import socket
from collections import defaultdict
from types import SimpleNamespace

import pytest
from handover_harness import (
    API_USER,
    CONVERSATION_HEADER,
    GATEWAY_PY,
    RequestStream,
    Scenario,
    control,
    json_body,
    request,
    stream_report,
    wait_for,
)

SPEC = importlib.util.spec_from_file_location("gw_retry_under_test", GATEWAY_PY)
gw = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gw)


@pytest.fixture
def make_scenario():
    created = []

    def factory(*args, **kwargs):
        scenario = Scenario(*args, **kwargs)
        created.append(scenario)
        return scenario

    yield factory
    for scenario in reversed(created):
        scenario.close()


# The router keys conversations by where the id was found, not by the id, so a
# header-borne "x" is "hdr:x" in the pin table. Pinning the bare value silently
# pins nothing: the pin is stored, the request derives a different key, and the
# placement falls through to the load-based choice. That failure looks exactly
# like a working test whose assertions happen to pass.
PIN_PREFIX = "hdr:"


def pin(port, convo, job_id):
    status, data, _ = control(
        port,
        "POST",
        "/_gateway/pin",
        {"conversation": PIN_PREFIX + convo, "backend": job_id},
    )
    assert status == 200, data
    return data


def ask(port, convo):
    return request(
        port,
        "POST",
        "/v1/messages",
        headers=[("x-api-key", API_USER), (CONVERSATION_HEADER, convo)],
        body=b'{"model":"m","messages":[]}',
    )


def backend_health(port):
    _, data, _ = control(port, "GET", "/_gateway/fleet")
    return {j: b["healthy"] for j, b in data["backends"].items()}


def test_a_request_to_a_dead_backend_is_retried_elsewhere(make_scenario):
    """The client gets an answer instead of the 502 the old path returned.

    Staged the way production produces it: the backend process is stopped
    while its registration keeps being written, so the gateway still lists it
    as healthy and still routes to it. That is the whole window -- the probe
    has not run, the table is stale, and the request arrives anyway.

    Pinned by hand rather than left to the router so the request is guaranteed
    to pick the dead backend. Waiting for a natural placement would make the
    test depend on the probe not having fired yet, which is a race.
    """
    scenario = make_scenario("retry-dead", backends=2)
    scenario.start()
    scenario.wait_health_status("ok", timeout=25.0)
    dead, alive = scenario.fleet.backends[0], scenario.fleet.backends[1]

    convo = "retry-me"
    pin(scenario.port, convo, dead.job_id)
    first = ask(scenario.port, convo)
    assert first.status == 200, first
    assert first.backend == dead.job_id, (
        "the pin did not take, so this test would pass without exercising a retry"
    )

    dead.stop()  # heartbeats continue: the gateway still believes in it

    out = ask(scenario.port, convo)
    assert out.status == 200, (
        "a request to a backend that stopped answering came back %r; the retry "
        "did not happen" % (out,)
    )
    assert out.backend == alive.job_id, (
        "the retry went back to %r, which is the loop the retry exists to break" % (out.backend,)
    )


def test_refusals_drop_a_backend_without_waiting_for_the_probe(make_scenario):
    """Traffic is a denser health sampler than the probe, so it is believed.

    --unhealthy-after is left at its default here on purpose: if the probe
    were what dropped the backend, this test would pass for the wrong reason.
    Twenty consecutive probe timeouts cannot happen in the seconds this takes.
    """
    scenario = make_scenario(
        "retry-refusals",
        backends=2,
        extra_args=("--refusals-before-drop", "3", "--refusal-window", "30"),
    )
    scenario.start()
    scenario.wait_health_status("ok", timeout=25.0)
    dead, alive = scenario.fleet.backends[0], scenario.fleet.backends[1]

    assert backend_health(scenario.port)[dead.job_id] is True
    dead.stop()

    # Each pinned request refuses once, then retries onto the live backend.
    for i in range(3):
        convo = "refusal-%d" % i
        pin(scenario.port, convo, dead.job_id)
        out = ask(scenario.port, convo)
        assert out.status == 200, out

    wait_for(
        "the refused backend to be dropped",
        lambda: backend_health(scenario.port)[dead.job_id] is False,
        timeout=15.0,
    )
    assert backend_health(scenario.port)[alive.job_id] is True, (
        "dropping the dead backend also took out the healthy one"
    )


def test_one_dead_backend_does_not_cost_the_stream_anything(make_scenario):
    """The aggregate claim, which is the one that mattered in production.

    A single retried request proves the mechanism; this proves it holds while
    real traffic is flowing, which is when the 551-in-a-minute burst happened.
    """
    scenario = make_scenario("retry-stream", backends=3)
    scenario.start()
    scenario.wait_health_status("ok", timeout=25.0)

    stream = RequestStream(scenario.port, workers=6).start()
    try:
        wait_for("40 served", lambda: len(stream.served()) >= 40, timeout=30.0)
        scenario.fleet.backends[0].stop()
        before = len(stream.served())
        wait_for("60 more served", lambda: len(stream.served()) > before + 60, timeout=45.0)
    finally:
        stream.stop()

    report = stream_report(stream)
    assert not stream.refused(), report
    assert not stream.lost(), report
    assert not stream.errored(), report


def test_retry_can_be_turned_off(make_scenario):
    """--retry-upstream 0 restores the old behaviour exactly.

    Worth a test because the flag is the rollback: if the retry ever turns out
    to mask something worth seeing, this is how it gets switched off, and a
    rollback that does not work is not one.
    """
    scenario = make_scenario("retry-off", backends=2, extra_args=("--retry-upstream", "0"))
    scenario.start()
    scenario.wait_health_status("ok", timeout=25.0)
    dead = scenario.fleet.backends[0]

    convo = "no-retry"
    pin(scenario.port, convo, dead.job_id)
    assert ask(scenario.port, convo).status == 200
    dead.stop()

    out = ask(scenario.port, convo)
    assert out.status == 502, (
        "with retries disabled the client should see the backend's failure, got %r" % (out,)
    )


# A backend in its last seconds still answers, with 500s: a retiring backend (10-14) gave
# 190 of them, about a second each, in the five seconds before it went away at
# its wall clock and the probe noticed. Until then the gateway routed to it,
# and a client's retry, carrying the same conversation id, was pinned straight
# back to it.


def test_a_server_error_is_retried_elsewhere(make_scenario):
    scenario = make_scenario("retry-5xx", backends=2)
    scenario.start()
    scenario.wait_health_status("ok", timeout=25.0)
    failing, alive = scenario.fleet.backends[0], scenario.fleet.backends[1]

    convo = "answered-500"
    pin(scenario.port, convo, failing.job_id)
    failing.set_mode("failing")

    out = ask(scenario.port, convo)
    assert out.status == 200, (
        "a backend's quick 500 reached the client as %r instead of being retried" % (out,)
    )
    assert out.backend == alive.job_id, out
    assert backend_health(scenario.port)[failing.job_id] is True, (
        "one server error must not drop a backend and every pin on it"
    )


def test_with_nowhere_else_the_backends_own_error_reaches_the_client(make_scenario):
    """Not a 502 made up by the gateway: the client is owed the backend's message."""
    scenario = make_scenario("retry-5xx-alone", backends=1)
    scenario.start()
    scenario.wait_health_status("ok", timeout=25.0)
    only = scenario.fleet.backends[0]
    only.set_mode("failing")

    out = ask(scenario.port, "nowhere-else")
    assert out.status == 500, out
    assert out.backend == only.job_id, out
    assert json_body(out) == {"error": "workers gone", "backend": only.job_id}, out.body


def test_a_slow_server_error_is_relayed_not_retried(make_scenario):
    """Past --retry-server-errors-within, a 500 is more about the request than the backend."""
    scenario = make_scenario(
        "retry-5xx-slow", backends=2, extra_args=("--retry-server-errors-within", "0.5")
    )
    scenario.start()
    scenario.wait_health_status("ok", timeout=25.0)
    failing = scenario.fleet.backends[0]

    convo = "slow-500"
    pin(scenario.port, convo, failing.job_id)
    failing.set_mode("failing")
    out = request(
        scenario.port,
        "POST",
        "/v1/messages",
        headers=[("x-api-key", API_USER), (CONVERSATION_HEADER, convo), ("X-Test-Delay", "1.5")],
        body=b'{"model":"m","messages":[]}',
    )
    assert out.status == 500, out
    assert out.backend == failing.job_id, out


def test_a_server_error_off_the_inference_paths_is_relayed(make_scenario):
    """A batch create that failed may still have created something; never send it twice."""
    scenario = make_scenario("retry-5xx-batches", backends=2)
    scenario.start()
    scenario.wait_health_status("ok", timeout=25.0)
    failing = scenario.fleet.backends[0]

    convo = "batch-500"
    pin(scenario.port, convo, failing.job_id)
    failing.set_mode("failing")
    out = request(
        scenario.port,
        "POST",
        "/v1/messages/batches",
        headers=[("x-api-key", API_USER), (CONVERSATION_HEADER, convo)],
        body=b'{"requests":[]}',
    )
    assert out.status == 500, out
    assert out.backend == failing.job_id, out


def test_server_error_retry_can_be_turned_off(make_scenario):
    scenario = make_scenario(
        "retry-5xx-off", backends=2, extra_args=("--retry-server-errors-within", "0")
    )
    scenario.start()
    scenario.wait_health_status("ok", timeout=25.0)
    failing = scenario.fleet.backends[0]

    convo = "no-5xx-retry"
    pin(scenario.port, convo, failing.job_id)
    failing.set_mode("failing")
    out = ask(scenario.port, convo)
    assert out.status == 500, out
    assert out.backend == failing.job_id, out


def _make_backend(job_id, port):
    return SimpleNamespace(
        job_id=job_id,
        host="127.0.0.1",
        port=port,
        url=f"http://127.0.0.1:{port}",
        healthy=True,
        pool=gw.DEFAULT_POOL,
        health_epoch=0,
        refusals=[],
    )


def _make_inline_gateway(backends, order):
    """Build a minimal Gateway wired to local TCP backends for transport retry tests."""
    args = SimpleNamespace(
        max_body_buffer=1024,
        route_by_conversation=False,
        retry_upstream=len(order) - 1,
        retry_server_errors_within=0.0,
        upstream_connect_timeout=5.0,
        refusal_window=30.0,
        refusals_before_drop=100,
        client_head_timeout=5.0,
    )
    fleet = SimpleNamespace(
        args=args,
        backends=backends,
        inflight=defaultdict(int),
        mirrors={},
        mirror_stats=defaultdict(int),
        users={API_USER},
    )
    gateway = gw.Gateway.__new__(gw.Gateway)
    gateway.fleet = fleet
    gateway.route = lambda _convo, exclude=(): next((j for j in order if j not in exclude), None)
    return gateway


def _chunked_head(port):
    return (
        "POST /v1/messages HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"x-api-key: {API_USER}\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Content-Type: application/json\r\n"
        "Connection: close\r\n\r\n"
    ).encode("latin-1")


async def _read_raw_response(reader):
    chunks = []
    while True:
        data = await asyncio.wait_for(reader.read(65536), timeout=5.0)
        if not data:
            break
        chunks.append(data)
    return b"".join(chunks)


class _CapturingWriter:
    """In-memory client StreamWriter for driving Gateway.handle without TCP framing variance."""

    def __init__(self):
        self.chunks = []
        self.closed = False

    def get_extra_info(self, name, default=None):
        return ("127.0.0.1", 0) if name == "peername" else default

    def write(self, data):
        self.chunks.append(bytes(data))

    async def drain(self):
        return None

    def close(self):
        self.closed = True

    async def wait_closed(self):
        return None

    @property
    def raw(self):
        return b"".join(self.chunks)


def test_a_chunked_upload_is_not_retried_after_backend_consumes_rest_and_disconnects():
    """Once buffered head remainder bytes are sent on a chunked upload, return a single 502."""

    async def run():
        b1_received = bytearray()
        b1_closed = asyncio.Event()
        b2_hits = []
        observed_rest = []

        async def handle_b1(reader, writer):
            try:
                while b"hello" not in b1_received:
                    chunk = await asyncio.wait_for(reader.read(4096), timeout=5.0)
                    if not chunk:
                        break
                    b1_received.extend(chunk)
            finally:
                writer.close()
                await writer.wait_closed()
                b1_closed.set()

        async def handle_b2(reader, writer):
            b2_hits.append(await reader.read(4096))
            writer.close()
            await writer.wait_closed()

        s1 = await asyncio.start_server(handle_b1, "127.0.0.1", 0)
        s2 = await asyncio.start_server(handle_b2, "127.0.0.1", 0)
        p1 = s1.sockets[0].getsockname()[1]
        p2 = s2.sockets[0].getsockname()[1]
        backends = {"b1": _make_backend("b1", p1), "b2": _make_backend("b2", p2)}
        gateway = _make_inline_gateway(backends, ["b1", "b2"])
        orig_proxy = gateway.proxy

        async def spy_proxy(backend, method, path, headers, rest, *args, **kwargs):
            observed_rest.append(rest)
            return await orig_proxy(backend, method, path, headers, rest, *args, **kwargs)

        gateway.proxy = spy_proxy
        try:
            # Feed head + first chunk in one buffer with no further data so read_head
            # deterministically hands chunk 1 to `rest` while `relay()` stays blocked.
            client_reader = asyncio.StreamReader()
            client_reader.feed_data(_chunked_head(p1) + b"5\r\nhello\r\n")
            client_writer = _CapturingWriter()
            await asyncio.wait_for(gateway.handle(client_reader, client_writer), timeout=5.0)
            await asyncio.wait_for(b1_closed.wait(), timeout=5.0)
            raw = client_writer.raw
        finally:
            s1.close()
            s2.close()
            await s1.wait_closed()
            await s2.wait_closed()

        assert observed_rest == [b"5\r\nhello\r\n"], observed_rest
        statuses = re.findall(rb"HTTP/1\.[01] \d{3} ", raw)
        assert len(statuses) == 1, raw
        assert raw.startswith(b"HTTP/1.1 502 "), raw
        assert not b2_hits, f"alternate backend unexpectedly received: {b2_hits!r}"

    asyncio.run(run())


def test_a_chunked_upload_is_not_retried_after_pump_consumes_chunk_and_backend_disconnects():
    """Once the body pump reads streamed bytes from the client, do not retry on disconnect."""

    async def run():
        b1_headers_seen = asyncio.Event()
        b1_closed = asyncio.Event()
        b2_hits = []
        observed_rest = []

        async def handle_b1(reader, writer):
            buf = bytearray()
            try:
                while b"\r\n\r\n" not in buf:
                    chunk = await asyncio.wait_for(reader.read(4096), timeout=5.0)
                    if not chunk:
                        return
                    buf.extend(chunk)
                b1_headers_seen.set()
                while b"hello" not in buf:
                    chunk = await asyncio.wait_for(reader.read(4096), timeout=5.0)
                    if not chunk:
                        break
                    buf.extend(chunk)
            finally:
                writer.close()
                await writer.wait_closed()
                b1_closed.set()

        async def handle_b2(reader, writer):
            b2_hits.append(await reader.read(4096))
            writer.close()
            await writer.wait_closed()

        s1 = await asyncio.start_server(handle_b1, "127.0.0.1", 0)
        s2 = await asyncio.start_server(handle_b2, "127.0.0.1", 0)
        p1 = s1.sockets[0].getsockname()[1]
        p2 = s2.sockets[0].getsockname()[1]
        backends = {"b1": _make_backend("b1", p1), "b2": _make_backend("b2", p2)}
        gateway = _make_inline_gateway(backends, ["b1", "b2"])
        orig_proxy = gateway.proxy

        async def spy_proxy(backend, method, path, headers, rest, *args, **kwargs):
            observed_rest.append(rest)
            return await orig_proxy(backend, method, path, headers, rest, *args, **kwargs)

        gateway.proxy = spy_proxy
        gw_server = await asyncio.start_server(gateway.handle, "127.0.0.1", 0)
        gw_port = gw_server.sockets[0].getsockname()[1]
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", gw_port)
            try:
                # Send headers alone first so `rest` is empty and chunk 1 travels through `relay`.
                writer.write(_chunked_head(gw_port))
                await writer.drain()
                await asyncio.wait_for(b1_headers_seen.wait(), timeout=5.0)
                writer.write(b"5\r\nhello\r\n")
                await writer.drain()
                await asyncio.wait_for(b1_closed.wait(), timeout=5.0)
                raw = await _read_raw_response(reader)
            finally:
                writer.close()
                await writer.wait_closed()
        finally:
            gw_server.close()
            s1.close()
            s2.close()
            await gw_server.wait_closed()
            await s1.wait_closed()
            await s2.wait_closed()

        assert observed_rest == [b""], observed_rest
        statuses = re.findall(rb"HTTP/1\.[01] \d{3} ", raw)
        assert len(statuses) == 1, raw
        assert raw.startswith(b"HTTP/1.1 502 "), raw
        assert not b2_hits, f"alternate backend unexpectedly received: {b2_hits!r}"

    asyncio.run(run())


def test_a_chunked_upload_retries_when_first_backend_refuses_before_delivery():
    """A connection refusal before any streamed body bytes are sent still retries intact."""

    async def run():
        b2_heads = []
        b2_bodies = []

        async def handle_b2(reader, writer):
            buf = bytearray()
            while b"\r\n\r\n" not in buf:
                chunk = await asyncio.wait_for(reader.read(4096), timeout=5.0)
                if not chunk:
                    break
                buf.extend(chunk)
            head, _, body = bytes(buf).partition(b"\r\n\r\n")
            b2_heads.append(head)
            body_buf = bytearray(body)
            while not body_buf.endswith(b"0\r\n\r\n"):
                chunk = await asyncio.wait_for(reader.read(4096), timeout=5.0)
                if not chunk:
                    break
                body_buf.extend(chunk)
            b2_bodies.append(bytes(body_buf))
            payload = b'{"ok":true}'
            writer.write(
                (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(payload)}\r\n"
                    "X-Backend-Id: b2\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("latin-1")
                + payload
            )
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        # Keep a bound, non-listening socket open for the duration of the test so the OS
        # cannot reuse its port while every connect() to it is guaranteed to be refused.
        with socket.socket() as closed_sock:
            closed_sock.bind(("127.0.0.1", 0))
            dead_port = closed_sock.getsockname()[1]

            s2 = await asyncio.start_server(handle_b2, "127.0.0.1", 0)
            p2 = s2.sockets[0].getsockname()[1]
            backends = {"b1": _make_backend("b1", dead_port), "b2": _make_backend("b2", p2)}
            gateway = _make_inline_gateway(backends, ["b1", "b2"])
            gw_server = await asyncio.start_server(gateway.handle, "127.0.0.1", 0)
            gw_port = gw_server.sockets[0].getsockname()[1]
            try:
                reader, writer = await asyncio.open_connection("127.0.0.1", gw_port)
                try:
                    writer.write(_chunked_head(gw_port) + b"5\r\nhello\r\n")
                    await writer.drain()
                    writer.write(b"5\r\nworld\r\n0\r\n\r\n")
                    await writer.drain()
                    raw = await _read_raw_response(reader)
                finally:
                    writer.close()
                    await writer.wait_closed()
            finally:
                gw_server.close()
                s2.close()
                await gw_server.wait_closed()
                await s2.wait_closed()

        assert raw.startswith(b"HTTP/1.1 200 OK"), raw
        assert b"X-Backend-Id: b2\r\n" in raw, raw
        assert len(b2_heads) == 1 and b"X-Gateway-Attempt: 2" in b2_heads[0], b2_heads
        assert b2_bodies == [b"5\r\nhello\r\n5\r\nworld\r\n0\r\n\r\n"], b2_bodies

    asyncio.run(run())
