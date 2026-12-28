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
"""CPU tests for disaggregated stress cancellation and JSON schema gates."""

import asyncio
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

__extra_import_path__ = ["~/tests/integration"]
from defs.disaggregated import test_disaggregated
from defs.disaggregated.test_aiperf_gate import _CANCEL, _record, _write_export

pytestmark = pytest.mark.cpu_only


def _sse_chunk(text: str, finish_reason: Optional[str] = None) -> bytes:
    payload = {"choices": [{"text": text, "finish_reason": finish_reason}]}
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


def _profile(name: str):
    return next(p for p in test_disaggregated._DEFAULT_MIXED_STRESS_PROFILES if p.name == name)


def _set_stepping_clock(monkeypatch: pytest.MonkeyPatch, step: float = 0.2) -> None:
    """Replace only test_disaggregated's module-scoped time binding so asyncio's clock stays real."""
    calls = [0]

    class _SteppingTime:
        def __getattr__(self, name: str):
            return getattr(time, name)

        def monotonic(self) -> float:
            val = calls[0] * step
            calls[0] += 1
            return val

    monkeypatch.setattr(test_disaggregated, "time", _SteppingTime())


async def _with_loopback(handler, body, **session_kwargs):
    app = web.Application()
    app.router.add_post("/v1/completions", handler)
    async with TestServer(app) as server:
        url = f"http://{server.host}:{server.port}"
        connector = aiohttp.TCPConnector(limit=1)
        async with aiohttp.ClientSession(connector=connector, **session_kwargs) as session:
            return await body(session, url)


async def _stream_until_released(
    request: web.Request, body: bytes, release_eof: asyncio.Event, timed_out: list[bool]
) -> web.StreamResponse:
    resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    await resp.write(body)
    try:
        await asyncio.wait_for(release_eof.wait(), timeout=5.0)
    except asyncio.TimeoutError:
        timed_out.append(True)
        raise
    except ConnectionResetError:
        pass
    return resp


def _stub_disagg_cluster(
    monkeypatch: pytest.MonkeyPatch, hostname: str, port: int, work_dir: Path
) -> None:
    fake_server = SimpleNamespace(process=SimpleNamespace())
    monkeypatch.setattr(
        test_disaggregated,
        "setup_disagg_cluster",
        lambda *a, **kw: ({"hostname": hostname}, [], [], fake_server, port, str(work_dir)),
    )
    monkeypatch.setattr(test_disaggregated, "wait_for_server", lambda *a, **kw: True)
    monkeypatch.setattr(test_disaggregated, "terminate", lambda *a, **kw: None)
    monkeypatch.setattr(test_disaggregated, "scan_logs_for_fatal_errors", lambda *a, **kw: {})
    monkeypatch.setattr(test_disaggregated, "archive_process_logs", lambda *a, **kw: None)


def test_run_disaggregated_aiperf_cancellation_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """run_disaggregated_aiperf enforces cancellations only when cancellation_rate > 0."""
    _stub_disagg_cluster(monkeypatch, "localhost", 8000, tmp_path / "work")

    def _run(records, cancellation_rate):
        run_dir = tmp_path / f"run_{cancellation_rate}_{len(records)}"
        run_dir.mkdir(exist_ok=True)
        art_dir = run_dir / "benchmark-results"
        art_dir.mkdir(exist_ok=True)
        monkeypatch.setattr(
            test_disaggregated, "check_call", lambda *a, **kw: _write_export(art_dir, records)
        )
        test_disaggregated.run_disaggregated_aiperf(
            config_file="cfg.yaml",
            model_path="model",
            request_count=len(records),
            cancellation_rate=cancellation_rate,
            max_error_rate=0.05,
            env={},
            cwd=str(run_dir),
        )

    zero_cancel = [_record()] * 20
    with pytest.raises(AssertionError, match="recorded 0 cancelled requests"):
        _run(zero_cancel, cancellation_rate=10)

    _run(zero_cancel, cancellation_rate=None)
    _run([_record()] * 18 + [_record(_CANCEL)] * 2, 10)


def test_cancel_profile_open_stream_closes_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    """An open unfinished 200 stream closes the connection and records cancelled=True."""
    _set_stepping_clock(monkeypatch)
    peer_ports: list[int] = []
    release_open = asyncio.Event()
    handler_timed_out: list[bool] = []

    async def _handler(request: web.Request) -> web.StreamResponse:
        peer_ports.append(request.transport.get_extra_info("peername")[1])
        if len(peer_ports) == 1:
            return await _stream_until_released(
                request, _sse_chunk("tok "), release_open, handler_timed_out
            )
        return web.Response(
            status=200,
            body=_sse_chunk("ok", finish_reason="stop"),
            content_type="text/event-stream",
        )

    async def _run(session: aiohttp.ClientSession, url: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        try:
            await asyncio.wait_for(
                test_disaggregated._send_mixed_request(session, url, _profile("cancel"), results),
                timeout=5.0,
            )
            async with session.post(f"{url}/v1/completions", json={}) as probe:
                await probe.read()
        finally:
            release_open.set()
        return results

    results = asyncio.run(_with_loopback(_handler, _run))
    assert not handler_timed_out
    assert results[0]["cancelled"] is True
    assert results[0]["server_rejected"] is False
    assert results[0]["timed_out"] is False
    # Explicit resp.close() must prevent TCP connection reuse on the limit=1 connector.
    assert len(peer_ports) == 2 and peer_ports[0] != peer_ports[1]


def test_cancel_profile_buffered_open_stream_consumes_events_before_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Complete SSE events already in the receive buffer are processed before cancelling."""
    _set_stepping_clock(monkeypatch)
    release_open = asyncio.Event()
    handler_timed_out: list[bool] = []

    async def _handler(request: web.Request) -> web.StreamResponse:
        return await _stream_until_released(
            request,
            _sse_chunk("tok ") + b'data: {"error": {"message": "failed"}}\n\n',
            release_open,
            handler_timed_out,
        )

    async def _run(session: aiohttp.ClientSession, url: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        try:
            await asyncio.wait_for(
                test_disaggregated._send_mixed_request(session, url, _profile("cancel"), results),
                timeout=5.0,
            )
        finally:
            release_open.set()
        return results

    results = asyncio.run(_with_loopback(_handler, _run))
    assert not handler_timed_out
    assert results[0]["cancelled"] is False
    assert results[0]["server_rejected"] is True
    assert results[0]["timed_out"] is False


@pytest.mark.parametrize(
    "status,body,expected_rejected,expect_reuse",
    [
        (200, _sse_chunk("tok ") + _sse_chunk("", finish_reason="stop"), False, True),
        (200, _sse_chunk("tok ") + b'data: {"error": {"message": "failed"}}\n\n', True, True),
        (500, _sse_chunk("err"), True, False),
    ],
    ids=["buffered_terminal_stop", "buffered_sse_error", "delayed_http_500"],
)
def test_cancel_profile_buffered_eof_not_counted_as_disconnect(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    body: bytes,
    expected_rejected: bool,
    expect_reuse: bool,
) -> None:
    """Already-completed responses (EOF reached) consume buffered terminal/error events."""
    _set_stepping_clock(monkeypatch)
    peer_ports: list[int] = []

    async def _handler(request: web.Request) -> web.Response:
        peer_ports.append(request.transport.get_extra_info("peername")[1])
        return web.Response(status=status, body=body, content_type="text/event-stream")

    async def _run(session: aiohttp.ClientSession, url: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        await test_disaggregated._send_mixed_request(session, url, _profile("cancel"), results)
        async with session.post(f"{url}/v1/completions", json={}) as probe:
            await probe.read()
        return results

    results = asyncio.run(_with_loopback(_handler, _run))
    assert results[0]["cancelled"] is False
    assert results[0]["server_rejected"] is expected_rejected
    assert results[0]["timed_out"] is False
    if expect_reuse:
        assert len(peer_ports) == 2 and peer_ports[0] == peer_ports[1]


@pytest.mark.parametrize(
    "profile_name,finish_reason",
    [("cancel", "cancelled"), ("long_context", "timeout")],
    ids=["cancel-cancelled", "long_context-timeout"],
)
def test_unsuccessful_finish_reason_precedes_done(
    monkeypatch: pytest.MonkeyPatch, profile_name: str, finish_reason: str
) -> None:
    """Server cancellation or timeout followed by [DONE] is recorded as incomplete."""
    _set_stepping_clock(monkeypatch)
    body = _sse_chunk("partial", finish_reason=finish_reason) + b"data: [DONE]\n\n"

    async def _handler(_request: web.Request) -> web.Response:
        return web.Response(status=200, body=body, content_type="text/event-stream")

    async def _run(session: aiohttp.ClientSession, url: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        await test_disaggregated._send_mixed_request(session, url, _profile(profile_name), results)
        return results

    results = asyncio.run(_with_loopback(_handler, _run))
    assert results[0]["cancelled"] is False
    assert results[0]["server_rejected"] is True
    assert results[0]["success"] is False


@pytest.mark.parametrize(
    "exc,expected_key",
    [
        (aiohttp.ClientConnectionError("refused"), "server_rejected"),
        (asyncio.TimeoutError(), "timed_out"),
    ],
    ids=["transport_error", "timeout_error"],
)
def test_cancel_profile_connection_and_timeout_errors(exc: Exception, expected_key: str) -> None:
    """Transport or timeout errors before deliberate close are never counted as cancelled."""

    class _FailingSession:
        def post(self, *args, **kwargs):
            raise exc

    results: list[dict[str, Any]] = []
    asyncio.run(
        test_disaggregated._send_mixed_request(
            _FailingSession(), "http://127.0.0.1:1", _profile("cancel"), results
        )
    )
    assert results[0]["cancelled"] is False
    assert results[0][expected_key] is True


@pytest.mark.parametrize(
    "profile_name,body",
    [
        ("free_text_low_temp", _sse_chunk("x" * 40, finish_reason="stop")),
        ("cancel", _sse_chunk("a") + _sse_chunk("x" * 40, finish_reason="stop")),
    ],
    ids=["ordinary_stream", "cancel_buffered_lookahead"],
)
def test_mixed_request_preserves_reader_line_limit(
    monkeypatch: pytest.MonkeyPatch, profile_name: str, body: bytes
) -> None:
    """SSE parsing preserves aiohttp's per-line size bound on ordinary and look-ahead reads."""
    _set_stepping_clock(monkeypatch)
    release_open = asyncio.Event()
    handler_timed_out: list[bool] = []

    async def _handler(request: web.Request) -> web.StreamResponse:
        return await _stream_until_released(request, body, release_open, handler_timed_out)

    async def _run(session: aiohttp.ClientSession, url: str) -> None:
        results: list[dict[str, Any]] = []
        try:
            with pytest.raises((aiohttp.http_exceptions.LineTooLong, ValueError)) as exc_info:
                await asyncio.wait_for(
                    test_disaggregated._send_mixed_request(
                        session, url, _profile(profile_name), results
                    ),
                    timeout=5.0,
                )
            if isinstance(exc_info.value, ValueError):
                assert str(exc_info.value) == "Chunk too big"
        finally:
            release_open.set()

    asyncio.run(_with_loopback(_handler, _run, read_bufsize=32))
    assert not handler_timed_out


@pytest.mark.parametrize(
    "payload,expected_valid",
    [
        (
            {
                "pets": [
                    {"name": "Milo", "species": "cat"},
                    {"name": "Otis", "species": "dog"},
                    {"name": "Luna", "species": "bird"},
                    {"name": "Koda", "species": "fish"},
                ]
            },
            True,
        ),
        ({"pets": [{"name": "x" * 25}]}, False),
    ],
    ids=["valid", "nested_schema_violation"],
)
def test_structured_output_validates_full_json_schema(
    payload: dict[str, Any], expected_valid: bool
) -> None:
    """Structured profile validates full JSON Schema beyond top-level required keys."""
    body = _sse_chunk(json.dumps(payload), finish_reason="stop")

    async def _handler(_request: web.Request) -> web.Response:
        return web.Response(status=200, body=body, content_type="text/event-stream")

    async def _run(session: aiohttp.ClientSession, url: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        await test_disaggregated._send_mixed_request(
            session, url, _profile("structured_output"), results
        )
        return results

    results = asyncio.run(_with_loopback(_handler, _run))
    assert results[0]["json_valid"] is expected_valid
    assert results[0]["success"] is expected_valid


def test_mixed_stress_summary_fails_when_cancel_profile_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A positive-weight cancel profile fails the run even if never sampled."""
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    free_text = _profile("free_text_low_temp")
    monkeypatch.setattr(random, "choices", lambda profiles, weights, k: [free_text] * k)

    async def _noop_warmup(*a, **kw):
        return None

    async def _handler(_request: web.Request) -> web.Response:
        return web.Response(
            status=200,
            body=_sse_chunk("Paris", finish_reason="stop"),
            content_type="text/event-stream",
        )

    async def _run_sync(_session, url: str) -> None:
        port = int(url.rsplit(":", 1)[1])
        _stub_disagg_cluster(monkeypatch, "127.0.0.1", port, work_dir)
        monkeypatch.setattr(test_disaggregated, "run_client_tests", lambda *a, **kw: None)
        monkeypatch.setattr(test_disaggregated, "_warmup_requests", _noop_warmup)

        def _call():
            with pytest.raises(AssertionError, match="recorded zero observed disconnects"):
                test_disaggregated.run_disaggregated_mixed_stress(
                    example_dir=str(tmp_path),
                    config_file="cfg.yaml",
                    model_path="model",
                    test_desc="smoke",
                    total_requests=10,
                    concurrency=2,
                    warmup_request_count=0,
                    env={},
                    cwd=str(tmp_path),
                )

        await asyncio.to_thread(_call)

    asyncio.run(_with_loopback(_handler, _run_sync))
