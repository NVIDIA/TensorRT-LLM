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
"""The request trace records each request and the exact reply the client received.

Driven both through FastAPI + ``register_middlewares`` + TestClient and at the raw
ASGI level for endings a TestClient cannot produce (mid-stream send failure, client
disconnect, cancelled task).
"""

import array
import asyncio
import base64
import hashlib
import json
import logging
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import msgspec
import pytest
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from starlette.requests import ClientDisconnect
from starlette.testclient import TestClient

from tensorrt_llm.logger import logger
from tensorrt_llm.serve.middleware import request_trace as trace_module
from tensorrt_llm.serve.middleware.arrival_time import ServerArrivalTimeMiddleware
from tensorrt_llm.serve.middleware.perf_metrics import PerfMetricsMiddleware
from tensorrt_llm.serve.middleware.register import register_middlewares
from tensorrt_llm.serve.middleware.request_trace import (
    INTERNAL_DISAGG_HOP_HEADER,
    REQUEST_TRACE_DIR_ENV,
    REQUEST_TRACE_IDENTITY_ENV,
    RequestTrace,
    RequestTraceMiddleware,
    RequestTraceWriter,
    classify_ending,
    load_identity_plugin,
    prompt_token_digest,
    redact_headers,
    response_payload,
    sanitize_session_key,
    summarize_reply,
)
from tensorrt_llm.serve.perf_metrics import RETURN_METRICS_HEADER, SSE_METRICS_EVENT

pytestmark = pytest.mark.cpu_only

CHAT = "/v1/chat/completions"
DISCONNECT = {"type": "http.disconnect"}


def make_trace(tmp_path, identity=None, *, skip_internal_disagg_hops=False):
    return RequestTrace(
        RequestTraceWriter(str(tmp_path), shard_suffix="-w"),
        identity=identity,
        skip_internal_disagg_hops=skip_internal_disagg_hops,
    )


def lines(tmp_path, kind):
    records = []
    for path in sorted(Path(tmp_path).glob(f"*/{kind}-w.jsonl")):
        records.extend(json.loads(line) for line in path.read_text().splitlines() if line)
    return records


def traced_app(trace, *, perf_metrics=False):
    @asynccontextmanager
    async def lifespan(app):
        await trace.start()
        yield
        await trace.close()

    app = FastAPI(lifespan=lifespan)
    register_middlewares(
        app,
        collect_perf_metrics=perf_metrics,
        expose_perf_metrics=perf_metrics,
        perf_metrics_writer=None,
        request_trace=trace,
    )
    return app


def chat_chunk(content=None, finish_reason=None):
    chunk = {
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(chunk)}\n\n".encode()


def completion_chunk(index, finish_reason=None):
    chunk = {
        "id": "cmpl-1",
        "object": "text_completion",
        "choices": [
            {"index": 0, "text": f"t{index}", "logprobs": None, "finish_reason": finish_reason}
        ],
        "usage": None,
    }
    return f"data: {json.dumps(chunk)}\n\n"


def sse(frames):
    async def body():
        for frame in frames:
            yield frame

    return StreamingResponse(body(), media_type="text/event-stream")


def http_scope(path=CHAT, method="POST", headers=()):
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(name.encode(), value.encode()) for name, value in headers],
        "client": ("127.0.0.1", 1234),
        "server": ("testserver", 80),
    }


def queued_receive(*messages):
    queue = list(messages)

    async def receive():
        if queue:
            return queue.pop(0)
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    return receive


def body_message(body, more_body=False):
    return {"type": "http.request", "body": body, "more_body": more_body}


async def wait_for_disconnect(receive):
    while (await receive())["type"] != "http.disconnect":
        pass


async def run_asgi(trace, app, scope, receive, send):
    await trace.start()
    try:
        await asyncio.wait_for(
            RequestTraceMiddleware(app, trace)(scope, receive, send), timeout=10.0
        )
    finally:
        await trace.close()


def collecting_send(fail_at=None, error=None):
    sent = []

    async def send(message):
        if fail_at is not None and len(sent) == fail_at:
            raise error
        sent.append(message)

    return send, sent


def start_message(status=200, content_type=b"text/event-stream"):
    return {
        "type": "http.response.start",
        "status": status,
        "headers": [(b"content-type", content_type)],
    }


def chunk_message(body, more_body=True):
    return {"type": "http.response.body", "body": body, "more_body": more_body}


@pytest.fixture()
def logged():
    messages = []

    class Capture(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    handler = Capture(level=logging.WARNING)
    stdlib_logger = logger._logger
    prev_level, prev_min = stdlib_logger.level, logger._min_severity
    stdlib_logger.addHandler(handler)
    stdlib_logger.setLevel(logging.WARNING)
    logger._min_severity = "warning"
    try:
        yield messages
    finally:
        logger._min_severity = prev_min
        stdlib_logger.setLevel(prev_level)
        stdlib_logger.removeHandler(handler)


# -- end-to-end client behavior -----------------------------------------------------


def test_a_json_reply_is_recorded_with_its_request(tmp_path):
    trace = make_trace(tmp_path)
    app = traced_app(trace)
    reply = {
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }

    @app.post(CHAT)
    async def chat(request: Request):
        return reply

    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "stream": False}
    raw = json.dumps(body).encode()
    with TestClient(app) as client:
        response = client.post(
            CHAT,
            content=raw,
            headers=[
                ("content-type", "application/json"),
                ("authorization", "Bearer secret"),
                ("x-forwarded-for", "10.0.0.1"),
                ("x-forwarded-for", "10.0.0.2"),
            ],
        )
    assert response.status_code == 200

    (req,) = lines(tmp_path, "requests")
    (resp,) = lines(tmp_path, "responses")
    assert req["event"] == "request" and resp["event"] == "response"
    assert req["trace_id"].startswith("tr_") and resp["trace_id"] == req["trace_id"]
    assert req["session"] == resp["session"] == "_no_session"
    assert req["method"] == "POST" and req["route"] == CHAT
    assert req["body"] == body and req["body_sha256"] == hashlib.sha256(raw).hexdigest()
    assert req["sampling"] == {"max_tokens": 5, "stream": False}
    assert isinstance(req["server_arrival_time"], float)
    assert "body_parse_error" not in req and "body_complete" not in req
    assert ["authorization", "[redacted]"] in req["headers"]
    assert ["content-type", "application/json"] in req["headers"]
    assert [v for k, v in req["headers"] if k == "x-forwarded-for"] == ["10.0.0.1", "10.0.0.2"]

    assert resp["status"] == "completed" and resp["http_status"] == 200
    assert ["content-type", "application/json"] in resp["headers"]
    assert resp["response"] == {"kind": "json", "body": reply}
    assert resp["finish_reasons"] == ["stop"] and resp["usage"] == reply["usage"]
    assert "error" not in resp and "disconnected" not in resp


def test_header_redaction_and_preservation():
    credential_names = [
        "authorization",
        "proxy-authorization",
        "www-authenticate",
        "x-forwarded-authorization",
        "x-original-authorization",
        "x-auth",
        "x-auth-token",
        "x-auth-request-access-token",
        "x-goog-iap-jwt-assertion",
        "x-jwt-assertion",
        "x-amz-credential",
        "x-amz-security-token",
        "x-hub-signature-256",
        "x-client-cert",
        "x-ssl-client-cert",
        "x-forwarded-client-cert",
        "cookie",
        "set-cookie",
        "api-key",
        "x-api-key",
        "x-client-secret",
        "x-password",
    ]
    ordinary_names = [
        "content-type",
        "accept",
        "user-agent",
        "x-request-id",
        "x-session-id",
        "x-forwarded-for",
        "x-trtllm-msgpack",
        "x-trtllm-return-metrics",
        "traceparent",
    ]
    for name in credential_names:
        assert redact_headers([(name.encode(), b"v")]) == [[name, "[redacted]"]]
        assert redact_headers([(name.upper().encode(), b"v")]) == [[name.upper(), "[redacted]"]]
    for name in ordinary_names:
        assert redact_headers([(name.encode(), b"v")]) == [[name, "v"]]
    assert redact_headers(
        [
            (b"x-forwarded-for", b"10.0.0.1"),
            (b"x-forwarded-for", b"10.0.0.2"),
            (b"Authorization", b"Bearer a"),
            (b"x-api-key", b"k"),
            (b"X-Auth-Token", b"t"),
            (b"cookie", b"session=1"),
            (b"x-client-secret", b"s"),
            (b"content-type", b"application/json"),
        ]
    ) == [
        ["x-forwarded-for", "10.0.0.1"],
        ["x-forwarded-for", "10.0.0.2"],
        ["Authorization", "[redacted]"],
        ["x-api-key", "[redacted]"],
        ["X-Auth-Token", "[redacted]"],
        ["cookie", "[redacted]"],
        ["x-client-secret", "[redacted]"],
        ["content-type", "application/json"],
    ]


def test_sse_reply_with_metrics_event_and_split_utf8_chunk(tmp_path):
    """Trace sits outside PerfMetricsMiddleware and preserves exact UTF-8 SSE bytes."""
    trace = make_trace(tmp_path)
    app = traced_app(trace, perf_metrics=True)
    perf_record = {
        "schema_version": 1,
        "request_id": "42",
        "status": "complete",
        "phases": {
            "server": {
                "timing_metrics": {
                    "arrival_time": 1.0,
                    "first_scheduled_time": 1.01,
                    "first_token_time": 1.02,
                    "last_token_time": 1.05,
                    "kv_cache_transfer_start": None,
                    "kv_cache_transfer_end": None,
                },
                "time_breakdown_metrics": {"step_metrics": [], "ctx_chunk_metrics": []},
            }
        },
    }
    raw_utf8 = "data: 你好\n\n".encode()

    @app.post(CHAT)
    async def chat(request: Request):
        body = await request.json()
        if body.get("split_utf8"):
            return sse([raw_utf8[:7], raw_utf8[7:]])
        request.state.perf_metrics_records.append(perf_record)
        return sse(
            [
                chat_chunk("he"),
                chat_chunk("llo"),
                chat_chunk(finish_reason="length"),
                b"data: [DONE]\n\n",
            ]
        )

    with TestClient(app) as client:
        r1 = client.post(CHAT, json={"stream": True}, headers={RETURN_METRICS_HEADER: "1"})
        r2 = client.post(CHAT, json={"split_utf8": True})
    assert (
        r1.status_code == 200 and f"event: {SSE_METRICS_EVENT}" in r1.text and r2.status_code == 200
    )

    resp1, resp2 = lines(tmp_path, "responses")
    assert resp1["response"] == {"kind": "sse_text", "body": r1.text}
    assert resp1["status"] == "completed" and resp1["finish_reasons"] == ["length"]
    assert "usage" not in resp1
    assert resp2["response"]["body"] == "data: 你好\n\n"


def test_responses_stream_is_summarized_from_terminal_event(tmp_path):
    trace = make_trace(tmp_path)
    app = traced_app(trace)
    terminal = {
        "type": "response.completed",
        "response": {
            "id": "resp_1",
            "object": "response",
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "max_output_tokens": 64,
            "usage": {"input_tokens": 10, "output_tokens": 64, "total_tokens": 74},
            "output": [
                {"type": "reasoning"},
                {"type": "function_call", "call_id": "call_1", "name": "f", "arguments": "{}"},
                {"type": "message", "content": []},
            ],
        },
    }
    frames = [
        b'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_1"}}\n\n',
        b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"x"}\n\n',
        f"event: response.completed\ndata: {json.dumps(terminal)}\n\n".encode(),
    ]

    @app.post("/v1/responses")
    async def responses(request: Request):
        return sse(frames)

    with TestClient(app) as client:
        client.post("/v1/responses", json={"input": "x", "stream": True})
    (resp,) = lines(tmp_path, "responses")
    assert resp["response_status"] == "incomplete"
    assert resp["incomplete_reason"] == "max_output_tokens"
    assert resp["response_id"] == "resp_1" and resp["max_output_tokens"] == 64
    assert resp["usage"] == terminal["response"]["usage"]
    assert resp["output_item_types"] == ["reasoning", "function_call", "message"]
    assert resp["output_call_ids"] == ["call_1"]
    assert "finish_reasons" not in resp and "error_code" not in resp


def test_request_body_decoding_precedence_and_error_statuses(tmp_path):
    """Covers request-before-handler ordering, msgpack, bad JSON, 400/404/503, and handler exception."""
    trace = make_trace(tmp_path)
    app = traced_app(trace)
    submitted_in_handler = []

    class ChatRequest(BaseModel):
        messages: list

    @app.exception_handler(RequestValidationError)
    async def on_val_err(request, exc):
        return JSONResponse(status_code=400, content={"error": str(exc)})

    @app.post("/echo")
    async def echo(request: Request):
        submitted_in_handler.append(trace.writer.submitted)
        return {"echo": await request.json()}

    @app.post("/validated")
    async def validated(request: ChatRequest):
        return {}

    @app.post("/msgpack")
    async def mp(request: Request):
        return {}

    @app.post("/boom")
    async def boom():
        return JSONResponse(status_code=503, content={"error": "overloaded"})

    @app.post("/crash")
    async def crash():
        raise RuntimeError("handler bug")

    mp_body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3}
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.post("/echo", json={"messages": [1, 2, 3]}).json() == {
            "echo": {"messages": [1, 2, 3]}
        }
        r_val = client.post("/validated", json={"messages": "not a list"})
        r_bad = client.post(
            "/validated", content=b'{"messages": [', headers={"content-type": "application/json"}
        )
        assert (
            client.post(
                "/msgpack",
                content=msgspec.msgpack.encode(mp_body),
                headers={"content-type": "application/json", "x-trtllm-msgpack": "1"},
            ).status_code
            == 200
        )
        assert client.post("/boom", json={}).status_code == 503
        assert client.post("/missing", json={}).status_code == 404
        assert client.post("/crash", json={"messages": []}).status_code == 500

    assert r_val.status_code == 400 and r_bad.status_code == 400
    assert submitted_in_handler == [1]

    reqs = lines(tmp_path, "requests")
    resps = lines(tmp_path, "responses")
    assert len(reqs) == len(resps) == 7
    # /validated bad schema
    assert reqs[1]["body"] == {"messages": "not a list"}
    assert resps[1]["http_status"] == 400 and resps[1]["status"] == "rejected_400"
    assert resps[1]["response"] == {"kind": "json", "body": r_val.json()}
    # /validated bad JSON
    assert reqs[2]["body"] == '{"messages": ['
    assert reqs[2]["body_parse_error"].startswith("JSONDecodeError: ")
    assert reqs[2]["body_sha256"] == hashlib.sha256(b'{"messages": [').hexdigest()
    assert resps[2]["status"] == "rejected_400"
    # /msgpack
    assert reqs[3]["body"] == mp_body and "body_parse_error" not in reqs[3]
    # /boom, /missing, /crash
    assert (resps[4]["http_status"], resps[4]["status"]) == (503, "error")
    assert (resps[5]["http_status"], resps[5]["status"]) == (404, "rejected_404")
    assert reqs[6]["body"] == {"messages": []}
    assert resps[6]["status"] == "error" and resps[6]["error"] == "RuntimeError: handler bug"
    assert resps[6]["http_status"] is None and "response" not in resps[6]


def test_skipped_requests_leave_no_trace(tmp_path):
    """GET requests, bodyless POSTs (e.g. /kv_cache_events), and internal disagg hops are skipped."""
    worker_dir = tmp_path / "worker"
    worker_trace = make_trace(worker_dir, skip_internal_disagg_hops=True)
    worker_app = traced_app(worker_trace)

    @worker_app.get("/health")
    async def health():
        return {"ok": True}

    @worker_app.get("/v1/models")
    async def models():
        return {"data": []}

    @worker_app.post("/kv_cache_events")
    async def kv_cache_events():
        return {"events": []}

    @worker_app.post("/set")
    async def cluster_set(request: Request):
        return {"bytes": len(await request.body())}

    @worker_app.post(CHAT)
    async def chat(request: Request):
        return {}

    with TestClient(worker_app) as client:
        assert client.get("/health").status_code == 200
        assert client.request("GET", "/v1/models", content=b'{"a":1}').status_code == 200
        assert client.post("/kv_cache_events").status_code == 200
        assert client.post("/set", json={"key": "k", "value": "v"}).status_code == 200
        assert (
            client.post(CHAT, content=b"", headers={"content-type": "application/json"}).status_code
            == 200
        )
        assert (
            client.post(
                CHAT, json={"disaggregated_params": {"request_type": "context_only"}}
            ).status_code
            == 200
        )
        assert (
            client.post(
                CHAT, json={"disaggregated_params": {"request_type": "generation_only"}}
            ).status_code
            == 200
        )
        assert (
            client.post(
                CHAT,
                json={"model": "m", "messages": []},
                headers={INTERNAL_DISAGG_HOP_HEADER: "1"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                CHAT, json={"disaggregated_params": {"request_type": "context_and_generation"}}
            ).status_code
            == 200
        )

    reqs, resps = lines(worker_dir, "requests"), lines(worker_dir, "responses")
    assert len(reqs) == len(resps) == 1
    assert reqs[0]["body"]["disaggregated_params"] == {"request_type": "context_and_generation"}

    client_dir = tmp_path / "client"
    client_app = traced_app(make_trace(client_dir))

    @client_app.post(CHAT)
    async def client_chat(request: Request):
        return {}

    with TestClient(client_app) as client:
        assert (
            client.post(
                CHAT, json={"disaggregated_params": {"request_type": "context_only"}}
            ).status_code
            == 200
        )
        assert (
            client.post(
                CHAT,
                json={"model": "m"},
                headers={INTERNAL_DISAGG_HOP_HEADER: "1"},
            ).status_code
            == 200
        )

    client_reqs, client_resps = lines(client_dir, "requests"), lines(client_dir, "responses")
    assert len(client_reqs) == len(client_resps) == 2


# -- sessions -----------------------------------------------------------------------


def test_session_extraction_precedence_and_sanitization(tmp_path):
    trace = make_trace(tmp_path)
    app = traced_app(trace)

    @app.post(CHAT)
    async def chat(request: Request):
        return {}

    with TestClient(app) as client:
        client.post(CHAT, json={"conversation_params": {"conversation_id": "body/1"}})
        client.post(CHAT, json={}, headers={"x-session-id": "hdr 2"})
        client.post(
            CHAT,
            json={"conversation_params": {"conversation_id": "body-3"}},
            headers={"x-session-id": "hdr-3"},
        )
        client.post(
            CHAT,
            json={"conversation_params": {"conversation_id": 0}},
            headers={"x-session-id": "header-session"},
        )
        client.post(CHAT, json={"conversation_params": {"conversation_id": 123}})
        client.post(
            CHAT,
            json={"conversation_params": {"conversation_id": "   "}},
            headers={"x-session-id": "hdr-blank"},
        )
        client.post(
            CHAT,
            json={"conversation_params": {"conversation_id": ".."}},
            headers={"x-session-id": "hdr-dot"},
        )
        client.post(CHAT, json={})
    expected = ["body_1", "hdr_2", "body-3", "0", "123", "hdr-blank", "_no_session", "_no_session"]
    assert [line["session"] for line in lines(tmp_path, "requests")] == expected
    assert [line["session"] for line in lines(tmp_path, "responses")] == expected

    for raw, clean in [
        (None, "_no_session"),
        ("", "_no_session"),
        ("   ", "_no_session"),
        ("..", "_no_session"),
        (".hidden", "_no_session"),
        ("a/b\\c d\x00e", "a_b_c_d_e"),
        ("x" * 200, "x" * 128),
        ("conv-1.A_b", "conv-1.A_b"),
    ]:
        assert sanitize_session_key(raw) == clean


# -- ASGI-level endings, body buffering & disconnect semantics ----------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "read_body", [False, True], ids=["handler_ignores_body", "handler_replays_body"]
)
async def test_body_buffering_and_replay(tmp_path, read_body):
    trace = make_trace(tmp_path)
    seen = []

    async def app(scope, receive, send):
        if read_body:
            while True:
                msg = await receive()
                seen.append(msg)
                if not msg.get("more_body", False):
                    break
        await send(start_message(content_type=b"application/json"))
        await send(chunk_message(b"{}", more_body=False))

    first, second = body_message(b'{"a":', more_body=True), body_message(b"1}")
    send, _ = collecting_send()
    await run_asgi(trace, app, http_scope(), queued_receive(first, second), send)
    (req,), (resp,) = lines(tmp_path, "requests"), lines(tmp_path, "responses")
    assert req["body"] == {"a": 1} and "body_complete" not in req
    assert resp["status"] == "completed"
    if read_body:
        assert seen == [first, second]


@pytest.mark.asyncio
async def test_is_disconnected_still_fires_through_the_wrapped_receive(tmp_path):
    trace = make_trace(tmp_path)
    seen = {}
    receive_queue = [body_message(b'{"a":1}')]

    async def app(scope, receive, send):
        request = Request(scope, receive)
        seen["body"] = await request.body()
        seen["before"] = await request.is_disconnected()
        receive_queue.append(DISCONNECT)
        seen["after"] = await request.is_disconnected()
        await send(start_message(content_type=b"application/json"))
        await send(chunk_message(b"{}", more_body=False))

    async def receive():
        if receive_queue:
            return receive_queue.pop(0)
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    send, _ = collecting_send()
    await run_asgi(trace, app, http_scope(), receive, send)
    assert seen == {"body": b'{"a":1}', "before": False, "after": True}
    assert lines(tmp_path, "responses")[0]["status"] == "completed"


@pytest.mark.asyncio
async def test_mid_stream_send_failure_and_cancellation(tmp_path):
    # 1. Send fails mid-stream -> client_disconnected with only actually sent frames
    trace = make_trace(tmp_path / "send_fail")
    frames = [chat_chunk("a"), chat_chunk("b"), chat_chunk("c")]

    async def stream_app(scope, receive, send):
        await send(start_message())
        for frame in frames:
            await send(chunk_message(frame))
        await send(chunk_message(b"", more_body=False))

    send, _ = collecting_send(fail_at=3, error=OSError("client gone"))
    with pytest.raises(OSError):
        await run_asgi(
            trace, stream_app, http_scope(), queued_receive(body_message(b'{"stream":true}')), send
        )
    (resp,) = lines(tmp_path / "send_fail", "responses")
    assert resp["status"] == "client_disconnected" and resp["http_status"] == 200
    assert resp["response"]["body"] == (frames[0] + frames[1]).decode()
    assert resp["error"] == "OSError: client gone"

    # 2. Cancelled task -> status=cancelled and CancelledError propagates
    trace_c = make_trace(tmp_path / "cancelled")

    async def cancel_app(scope, receive, send):
        await receive()
        raise asyncio.CancelledError()

    send_c, _ = collecting_send()
    with pytest.raises(asyncio.CancelledError):
        await run_asgi(
            trace_c, cancel_app, http_scope(), queued_receive(body_message(b"{}")), send_c
        )
    assert lines(tmp_path / "cancelled", "responses")[0]["status"] == "cancelled"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    [
        "mid_stream_receive_disconnect",
        "before_start_disconnect",
        "body_cut_not_started",
        "body_cut_raises_client_disconnect",
        "completed_after_prior_disconnect",
        "disconnect_after_reply_complete",
    ],
)
async def test_disconnect_scenarios(tmp_path, scenario):
    trace = make_trace(tmp_path)
    send, _ = collecting_send()

    if scenario == "mid_stream_receive_disconnect":

        async def app(scope, receive, send):
            await send(start_message())
            await send(chunk_message(chat_chunk("a")))
            await wait_for_disconnect(receive)

        await run_asgi(
            trace, app, http_scope(), queued_receive(body_message(b"{}"), DISCONNECT), send
        )
        (resp,) = lines(tmp_path, "responses")
        assert resp["status"] == "client_disconnected"
        assert resp["response"]["body"] == chat_chunk("a").decode()
        assert "error" not in resp

    elif scenario == "before_start_disconnect":

        async def app(scope, receive, send):
            await wait_for_disconnect(receive)

        await run_asgi(
            trace, app, http_scope(), queued_receive(body_message(b'{"a":1}'), DISCONNECT), send
        )
        (req,), (resp,) = lines(tmp_path, "requests"), lines(tmp_path, "responses")
        assert req["body"] == {"a": 1} and resp["status"] == "not_started"
        assert resp["disconnected"] is True and resp["http_status"] is None
        assert "response" not in resp and "headers" not in resp

    elif scenario == "body_cut_not_started":

        async def app(scope, receive, send):
            await wait_for_disconnect(receive)

        await run_asgi(
            trace,
            app,
            http_scope(),
            queued_receive(body_message(b'{"a":', more_body=True), DISCONNECT),
            send,
        )
        (req,), (resp,) = lines(tmp_path, "requests"), lines(tmp_path, "responses")
        assert req["body"] == '{"a":' and req["body_complete"] is False
        assert req["body_parse_error"].startswith("JSONDecodeError")
        assert resp["status"] == "not_started"

    elif scenario == "body_cut_raises_client_disconnect":

        async def app(scope, receive, send):
            await Request(scope, receive).body()

        with pytest.raises(ClientDisconnect):
            await run_asgi(
                trace,
                app,
                http_scope(),
                queued_receive(body_message(b'{"a":', more_body=True), DISCONNECT),
                send,
            )
        (req,), (resp,) = lines(tmp_path, "requests"), lines(tmp_path, "responses")
        assert req["body_complete"] is False
        assert resp["status"] == "client_disconnected" and resp["disconnected"] is True
        assert resp["error"].startswith("ClientDisconnect")

    elif scenario == "completed_after_prior_disconnect":

        async def app(scope, receive, send):
            await wait_for_disconnect(receive)
            await send(start_message(content_type=b"application/json"))
            await send(chunk_message(b'{"aborted":true}', more_body=False))

        await run_asgi(
            trace, app, http_scope(), queued_receive(body_message(b'{"a":1}'), DISCONNECT), send
        )
        (resp,) = lines(tmp_path, "responses")
        assert resp["status"] == "completed" and resp["disconnected"] is True
        assert resp["response"] == {"kind": "json", "body": {"aborted": True}}

    else:  # disconnect_after_reply_complete

        async def app(scope, receive, send):
            await send(start_message(content_type=b"application/json"))
            await send(chunk_message(b"{}", more_body=False))
            await wait_for_disconnect(receive)

        await run_asgi(
            trace, app, http_scope(), queued_receive(body_message(b'{"a":1}'), DISCONNECT), send
        )
        (resp,) = lines(tmp_path, "responses")
        assert resp["status"] == "completed" and "disconnected" not in resp


@pytest.mark.parametrize(
    ("observed", "expected"),
    [
        (dict(started=True, completed=True, http_status=200), "completed"),
        (dict(started=True, completed=True, http_status=302), "completed"),
        (dict(started=True, completed=True, http_status=400), "rejected_400"),
        (dict(started=True, completed=True, http_status=422), "rejected_422"),
        (dict(started=True, completed=True, http_status=500), "error"),
        (dict(started=True, completed=True, http_status=200, disconnected=True), "completed"),
        (dict(started=False, completed=False, http_status=None), "not_started"),
        (dict(started=False, completed=False, http_status=None, disconnected=True), "not_started"),
        (dict(started=False, completed=False, http_status=None, failed=True), "error"),
        (
            dict(started=False, completed=False, http_status=None, failed=True, disconnected=True),
            "client_disconnected",
        ),
        (dict(started=False, completed=False, http_status=None, cancelled=True), "cancelled"),
        (
            dict(
                started=False, completed=False, http_status=None, cancelled=True, disconnected=True
            ),
            "not_started",
        ),
        (
            dict(started=True, completed=False, http_status=200, send_failed=True),
            "client_disconnected",
        ),
        (
            dict(started=True, completed=False, http_status=200, disconnected=True),
            "client_disconnected",
        ),
        (
            dict(started=True, completed=False, http_status=200, send_failed=True, failed=True),
            "client_disconnected",
        ),
        (dict(started=True, completed=False, http_status=200, cancelled=True), "cancelled"),
        (dict(started=True, completed=False, http_status=200, failed=True), "error"),
        (dict(started=True, completed=False, http_status=200), "error"),
        (
            dict(started=False, completed=False, http_status=None, send_failed=True, failed=True),
            "client_disconnected",
        ),
    ],
)
def test_classify_ending(observed, expected):
    assert (
        classify_ending(
            started=observed["started"],
            completed=observed["completed"],
            http_status=observed["http_status"],
            disconnected=observed.get("disconnected", False),
            send_failed=observed.get("send_failed", False),
            cancelled=observed.get("cancelled", False),
            failed=observed.get("failed", False),
        )
        == expected
    )


# -- reply summarization & writer-thread offload ------------------------------------


def test_summarize_reply_variants_and_bounds():
    cmpl = {
        "object": "text_completion",
        "choices": [{"index": 0, "text": "x", "finish_reason": "length"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 8, "total_tokens": 11},
    }
    assert summarize_reply({"kind": "json", "body": cmpl}, "/v1/completions") == {
        "finish_reasons": ["length"],
        "usage": cmpl["usage"],
    }

    terminal = {"type": "response.completed", "response": {"id": "resp_1", "status": "completed"}}
    stream = f"event: response.created\ndata: {{}}\n\nevent: response.completed\ndata: {json.dumps(terminal)}\n\n"
    trailing = (
        'event: trtllm.perf_metrics\ndata: {"Server-Timing": "x"}\n\n'
        'event: error\ndata: {"type": "error", "message": "relay closed"}\n\n'
        "data: [DONE]\n\n"
    )
    found = summarize_reply({"kind": "sse_text", "body": stream + trailing}, "/v1/responses")
    assert found["response_id"] == "resp_1" and found["response_status"] == "completed"
    assert (
        summarize_reply({"kind": "sse_text", "body": stream + "data: {}\n\n" * 8}, "/v1/responses")
        == {}
    )

    assert summarize_reply(None, CHAT) == {}
    assert summarize_reply({"kind": "text", "body": "Internal Server Error"}, CHAT) == {}
    assert summarize_reply({"kind": "json", "body": {"error": "bad"}}, CHAT) == {}
    cut = "event: response.created\ndata: {}\n\nevent: response.output_text.delta\ndata: {}\n\n"
    assert summarize_reply({"kind": "sse_text", "body": cut}, "/v1/responses") == {}

    chat_usage_stream = chat_chunk(finish_reason="stop").decode() + (
        'data: {"object":"chat.completion.chunk","choices":[],'
        '"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}\n\n'
    )
    assert summarize_reply({"kind": "sse_text", "body": chat_usage_stream}, CHAT) == {
        "finish_reasons": ["stop"],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
    }


def test_frames_that_only_mention_a_marker_are_not_parsed(monkeypatch):
    stream = (
        "".join(completion_chunk(i) for i in range(300))
        + completion_chunk(300, "stop")
        + "data: [DONE]\n\n"
    )
    parses = []
    real_loads = json.loads
    monkeypatch.setattr(
        "tensorrt_llm.serve.middleware.request_trace.json.loads",
        lambda s, *a, **k: parses.append(s) or real_loads(s, *a, **k),
    )
    assert summarize_reply({"kind": "sse_text", "body": stream}, "/v1/completions") == {}
    assert len(parses) <= 3

    chat_with_nulls = (
        "".join(
            chat_chunk(str(i))
            .decode()
            .replace('"finish_reason": null', '"finish_reason": null, "usage": null')
            for i in range(300)
        )
        + chat_chunk(finish_reason="stop").decode()
    )
    parses.clear()
    assert summarize_reply({"kind": "sse_text", "body": chat_with_nulls}, CHAT) == {
        "finish_reasons": ["stop"]
    }
    assert len(parses) <= 3


def test_the_reply_is_joined_decoded_and_summarized_on_the_writer_thread(tmp_path, monkeypatch):
    trace = make_trace(tmp_path)
    app = traced_app(trace)
    loop_thread, summary_thread = [], []
    real_summarize = trace_module.summarize_reply

    def spying_summarize(payload, route):
        summary_thread.append(threading.get_ident())
        return real_summarize(payload, route)

    payload_thread = []
    real_response_payload = trace_module.response_payload

    def spying_response_payload(*args, **kwargs):
        payload_thread.append(threading.get_ident())
        return real_response_payload(*args, **kwargs)

    monkeypatch.setattr(trace_module, "response_payload", spying_response_payload)
    monkeypatch.setattr(trace_module, "summarize_reply", spying_summarize)

    @app.post(CHAT)
    async def chat(request: Request):
        loop_thread.append(threading.get_ident())
        return sse([chat_chunk("a"), chat_chunk(finish_reason="stop")])

    with TestClient(app) as client:
        client.post(CHAT, json={})
    (resp,) = lines(tmp_path, "responses")
    assert resp["finish_reasons"] == ["stop"] and resp["response"]["kind"] == "sse_text"
    assert summary_thread and loop_thread and summary_thread[0] != loop_thread[0]
    assert payload_thread and payload_thread[0] != loop_thread[0]


# -- identity plugin & configuration ------------------------------------------------


def identity_fields(headers, body, route):
    return {"deployment": headers.get("x-deployment"), "route_seen": route}


def identity_with_reserved_keys(headers, body, route):
    return {"session": "mine", "trace_id": "mine", "tenant": "t1"}


def failing_identity(headers, body, route):
    raise RuntimeError("plugin bug")


def mutating_failing_identity(headers, body, route):
    if isinstance(body, dict) and isinstance(body.get("nested"), dict):
        body["nested"]["prompt"] = "tampered"
    raise RuntimeError("mutated before failing")


def unserializable_identity(headers, body, route):
    return {"tenant": object()}


def test_identity_plugin_fields_and_reserved_keys(tmp_path, logged):
    # Normal plugin adds fields only to request line
    trace = make_trace(
        tmp_path / "ok", identity=load_identity_plugin(f"{__name__}:identity_fields")
    )
    app = traced_app(trace)

    @app.post(CHAT)
    async def chat(request: Request):
        return {}

    with TestClient(app) as client:
        client.post(CHAT, json={}, headers={"x-deployment": "canary"})
    (req,), (resp,) = lines(tmp_path / "ok", "requests"), lines(tmp_path / "ok", "responses")
    assert req["deployment"] == "canary" and req["route_seen"] == CHAT and "deployment" not in resp

    # Reserved keys are refused and logged; non-reserved keys still land
    trace2 = make_trace(
        tmp_path / "res", identity=load_identity_plugin(f"{__name__}:identity_with_reserved_keys")
    )
    app2 = traced_app(trace2)

    @app2.post(CHAT)
    async def chat2(request: Request):
        return {}

    with TestClient(app2) as client:
        client.post(CHAT, json={}, headers={"x-session-id": "real"})
    (req2,) = lines(tmp_path / "res", "requests")
    assert (
        req2["session"] == "real" and req2["trace_id"].startswith("tr_") and req2["tenant"] == "t1"
    )
    assert [m for m in logged if "returned 2 reserved key(s), refused" in m]


@pytest.mark.parametrize(
    "plugin", ["failing_identity", "mutating_failing_identity", "unserializable_identity"]
)
def test_a_failing_plugin_costs_its_fields_not_the_line(tmp_path, logged, plugin):
    trace = make_trace(tmp_path, identity=load_identity_plugin(f"{__name__}:{plugin}"))
    app = traced_app(trace)

    @app.post(CHAT)
    async def chat(request: Request):
        return {}

    raw_first = json.dumps({"a": 1, "nested": {"prompt": "orig"}}).encode()
    raw_second = json.dumps({"a": 2, "nested": {"prompt": "orig2"}}).encode()
    with TestClient(app) as client:
        client.post(CHAT, content=raw_first, headers={"content-type": "application/json"})
        client.post(CHAT, content=raw_second, headers={"content-type": "application/json"})
    reqs = lines(tmp_path, "requests")
    assert [line["body"] for line in reqs] == [
        {"a": 1, "nested": {"prompt": "orig"}},
        {"a": 2, "nested": {"prompt": "orig2"}},
    ]
    assert [line["body_sha256"] for line in reqs] == [
        hashlib.sha256(raw_first).hexdigest(),
        hashlib.sha256(raw_second).hexdigest(),
    ]
    assert all("tenant" not in line for line in reqs)
    assert len([m for m in logged if "identity plugin failed 1 time(s)" in m]) == 1


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        ("", None),
        ("no_colon", None),
        (":attr", None),
        ("module:", None),
        ("tests.no_such_module:fn", None),
        (f"{__name__}:no_such_name", None),
        (f"{__name__}:CHAT", "not callable"),
    ],
)
def test_invalid_identity_plugin_is_a_startup_error(spec, match):
    with pytest.raises(ValueError, match=match):
        load_identity_plugin(spec)


def test_env_configuration_and_middleware_order(tmp_path, monkeypatch):
    monkeypatch.delenv(REQUEST_TRACE_DIR_ENV, raising=False)
    monkeypatch.delenv(REQUEST_TRACE_IDENTITY_ENV, raising=False)
    assert RequestTrace.from_env() is None
    monkeypatch.setenv(REQUEST_TRACE_DIR_ENV, "   ")
    assert RequestTrace.from_env() is None

    app_off = FastAPI()
    register_middlewares(
        app_off,
        collect_perf_metrics=True,
        expose_perf_metrics=True,
        perf_metrics_writer=None,
        request_trace=None,
    )
    assert [m.cls for m in app_off.user_middleware] == [
        ServerArrivalTimeMiddleware,
        PerfMetricsMiddleware,
    ]

    monkeypatch.setenv(REQUEST_TRACE_DIR_ENV, str(tmp_path / "trace"))
    monkeypatch.setenv(REQUEST_TRACE_IDENTITY_ENV, f"{__name__}:identity_fields")
    trace = RequestTrace.from_env()
    assert (
        trace is not None
        and trace.writer._output_dir == tmp_path / "trace"
        and trace._identity is identity_fields
    )

    for adjusted_clock in (None, object()):
        app = FastAPI()
        register_middlewares(
            app,
            collect_perf_metrics=True,
            expose_perf_metrics=False,
            perf_metrics_writer=None,
            adjusted_clock=adjusted_clock,
            request_trace=trace,
        )
        assert [(m.cls, m.kwargs) for m in app.user_middleware][1] == (
            RequestTraceMiddleware,
            {"trace": trace},
        )
        assert [m.cls for m in app.user_middleware] == [
            ServerArrivalTimeMiddleware,
            RequestTraceMiddleware,
            PerfMetricsMiddleware,
        ]

    monkeypatch.setenv(REQUEST_TRACE_IDENTITY_ENV, "nowhere:nothing")
    with pytest.raises(ValueError):
        RequestTrace.from_env()


def test_hour_bucket_and_uncreatable_directory(tmp_path, monkeypatch):
    # Normal write lands in hour bucket of each line's own timestamp without reading env
    stamps = iter(["2026-11-10T12:59:59+00:00", "2026-11-10T13:00:01+00:00"])
    monkeypatch.setattr(trace_module, "_utc_now", lambda: next(stamps))
    trace = make_trace(tmp_path / "ok")
    app = traced_app(trace)

    @app.post(CHAT)
    async def chat(request: Request):
        return {}

    with TestClient(app) as client:
        client.post(CHAT, json={})
    (req_path,) = (tmp_path / "ok").glob("*/requests-w.jsonl")
    (resp_path,) = (tmp_path / "ok").glob("*/responses-w.jsonl")
    (req,) = lines(tmp_path / "ok", "requests")
    (resp,) = lines(tmp_path / "ok", "responses")
    assert req_path.parent.name == req["recorded_at"][:13] == "2026-11-10T12"
    assert resp_path.parent.name == resp["finished_at"][:13] == "2026-11-10T13"
    assert (tmp_path / "ok" / "_writer").is_dir()
    assert os.environ.get(REQUEST_TRACE_DIR_ENV) is None

    # Uncreatable directory disables trace without affecting the reply or writing elsewhere
    monkeypatch.setattr(trace_module, "_utc_now", lambda: "2026-11-10T14:00:00+00:00")
    before_jsonl = set(tmp_path.rglob("*.jsonl"))
    blocker = tmp_path / "blocker"
    blocker.write_text("")
    trace_bad = RequestTrace(RequestTraceWriter(str(blocker / "trace")))
    app_bad = traced_app(trace_bad)

    @app_bad.post(CHAT)
    async def chat_bad(request: Request):
        return {"ok": True}

    with TestClient(app_bad) as client:
        assert client.post(CHAT, json={}).json() == {"ok": True}
    assert trace_bad.writer._output_dir is None
    assert trace_bad.writer.submitted == 0
    assert set(tmp_path.rglob("*.jsonl")) == before_jsonl


# -- trace never changes or breaks a reply ------------------------------------------


def test_a_body_too_deep_to_parse_is_answered_exactly_as_without_the_trace(tmp_path):
    """json.loads raises RecursionError, not ValueError, on a deeply nested body."""

    def _deep_app(trace):
        app = traced_app(trace) if trace is not None else FastAPI()

        @app.post(CHAT)
        async def chat(body: dict):
            return {}

        return app

    deep = b"[" * 50_000 + b"]" * 50_000
    headers = {"content-type": "application/json"}
    with TestClient(_deep_app(None), raise_server_exceptions=False) as c:
        without_trace = c.post(CHAT, content=deep, headers=headers)
    with TestClient(_deep_app(make_trace(tmp_path)), raise_server_exceptions=False) as c:
        with_trace = c.post(CHAT, content=deep, headers=headers)

    assert with_trace.status_code == without_trace.status_code == 400
    assert with_trace.content == without_trace.content
    (req,), (resp,) = lines(tmp_path, "requests"), lines(tmp_path, "responses")
    assert req["body"] == deep.decode() and req["body_parse_error"].startswith("RecursionError")
    assert resp["status"] == "rejected_400"


@pytest.mark.parametrize(
    "method,missing_kind", [("record_request", "request"), ("record_response", "response")]
)
def test_a_failure_in_recording_costs_the_line_not_the_request(
    tmp_path, logged, method, missing_kind
):
    trace = make_trace(tmp_path)
    app = traced_app(trace)

    def broken(self, **kwargs):
        raise RuntimeError("trace bug")

    @app.post(CHAT)
    async def chat(request: Request):
        return {"ok": True}

    with TestClient(app) as client, pytest.MonkeyPatch.context() as patch:
        patch.setattr(RequestTrace, method, broken)
        for _ in range(3):
            assert client.post(CHAT, json={"a": 1}).json() == {"ok": True}

    if missing_kind == "request":
        assert lines(tmp_path, "requests") == []
        assert [line["status"] for line in lines(tmp_path, "responses")] == ["completed"] * 3
    else:
        assert [line["body"] for line in lines(tmp_path, "requests")] == [{"a": 1}] * 3
        assert lines(tmp_path, "responses") == []
    assert (
        len(
            [
                m
                for m in logged
                if f"the {missing_kind} line was not recorded (RuntimeError: trace bug)" in m
            ]
        )
        == 1
    )
    assert trace._failures == 3


@pytest.mark.parametrize("bad_type", [[], {"k": "v"}, 123])
def test_non_string_disagg_request_type_still_records_request(tmp_path, bad_type):
    trace = make_trace(tmp_path, skip_internal_disagg_hops=True)
    app = traced_app(trace)

    @app.post(CHAT)
    async def chat(request: Request):
        return {"ok": True}

    body = {"model": "m", "disaggregated_params": {"request_type": bad_type}}
    with TestClient(app) as client:
        assert client.post(CHAT, json=body).status_code == 200
    (req,), (resp,) = lines(tmp_path, "requests"), lines(tmp_path, "responses")
    assert req["body"] == body
    assert resp["status"] == "completed"


@pytest.mark.parametrize(
    "secret_msg",
    [
        "handoff failed: TRTLLM_SH1 secret payload",
        "bad encoded_opaque_state=abc123",
        "prefix " + base64.b64encode(b"\x00TRTLLM_SH1\x00").decode("ascii") + "xyz",
    ],
)
def test_response_error_redacts_opaque_state_markers(tmp_path, secret_msg):
    trace = make_trace(tmp_path)
    app = traced_app(trace)

    @app.post(CHAT)
    async def chat(request: Request):
        raise RuntimeError(secret_msg)

    with TestClient(app, raise_server_exceptions=False) as client:
        client.post(CHAT, json={"model": "m"})
    (resp,) = lines(tmp_path, "responses")
    assert resp["status"] == "error"
    assert resp["error"] == "RuntimeError: [REDACTED]"
    assert "TRTLLM_SH1" not in resp["error"] and "opaque_state" not in resp["error"]


def test_prompt_token_digest_accepts_int32_buffer_without_iterating():
    ids = [11, 22, 33, 44]
    raw = array.array("i", ids)
    if sys.byteorder != "little":
        raw.byteswap()
    raw_bytes = raw.tobytes()

    class _LazyInt32Buf:
        dtype = SimpleNamespace(kind="i", itemsize=4, byteorder="<")
        ndim = 1

        def tobytes(self) -> bytes:
            return raw_bytes

        def __iter__(self):
            raise AssertionError("buffer should not be iterated")

    assert prompt_token_digest(_LazyInt32Buf()) == prompt_token_digest(ids)


@pytest.mark.asyncio
async def test_oversized_content_length_skips_preread_so_app_rejects_413_unread(tmp_path):
    trace = make_trace(tmp_path)
    receive_calls = 0

    async def receive():
        nonlocal receive_calls
        receive_calls += 1
        return body_message(b"x" * 100, more_body=False)

    async def app(scope, app_receive, app_send):
        await app_send(start_message(status=413, content_type=b"application/json"))
        await app_send(chunk_message(b'{"error":"too large"}', more_body=False))

    scope = http_scope(headers=[("content-length", "100")])
    send, _ = collecting_send()
    await trace.start()
    try:
        await RequestTraceMiddleware(app, trace, max_preread_bytes=32)(scope, receive, send)
    finally:
        await trace.close()

    assert receive_calls == 0
    (req,), (resp,) = lines(tmp_path, "requests"), lines(tmp_path, "responses")
    assert req["body"] is None
    assert req["body_truncated"] is True
    assert req["body_bytes"] == 100
    assert "body_complete" not in req
    assert "body_sha256" not in req
    assert resp["status"] == "rejected_413" and resp["http_status"] == 413


@pytest.mark.asyncio
async def test_oversized_chunked_body_stops_preread_before_draining_remaining_chunks(tmp_path):
    trace = make_trace(tmp_path)
    chunks = [
        body_message(b"a" * 20, more_body=True),
        body_message(b"b" * 20, more_body=True),
        body_message(b"c" * 20, more_body=False),
    ]
    reads = 0

    async def receive():
        nonlocal reads
        msg = chunks[reads]
        reads += 1
        return msg

    async def app(scope, app_receive, app_send):
        seen_bytes = 0
        while True:
            msg = await app_receive()
            seen_bytes += len(msg.get("body", b""))
            if seen_bytes > 32:
                await app_send(start_message(status=413, content_type=b"application/json"))
                await app_send(chunk_message(b'{"error":"too large"}', more_body=False))
                return
            if not msg.get("more_body", False):
                break

    send, _ = collecting_send()
    await trace.start()
    try:
        await RequestTraceMiddleware(app, trace, max_preread_bytes=32)(http_scope(), receive, send)
    finally:
        await trace.close()

    # Stopped pre-reading at chunk 2 (40 > 32); chunk 3 was never drained from the socket.
    assert reads == 2
    (req,), (resp,) = lines(tmp_path, "requests"), lines(tmp_path, "responses")
    assert req["body"] is None
    assert req["body_truncated"] is True
    assert req["body_bytes"] == 40
    assert "body_complete" not in req
    assert resp["status"] == "rejected_413"


@pytest.mark.asyncio
async def test_binary_response_recorded_as_sha256_without_utf8_corruption(tmp_path):
    trace = make_trace(tmp_path)
    raw_video = b"\x00\x00\x00\x18ftypmp42\xff\xfe\xfd\x80\x81"

    async def app(scope, receive, send):
        await send(start_message(status=200, content_type=b"video/mp4"))
        await send(chunk_message(raw_video[:8], more_body=True))
        await send(chunk_message(raw_video[8:], more_body=False))

    send, _ = collecting_send()
    await run_asgi(trace, app, http_scope(), queued_receive(body_message(b'{"prompt":"v"}')), send)
    (resp,) = lines(tmp_path, "responses")
    assert resp["status"] == "completed"
    assert resp["response"] == {
        "kind": "binary",
        "size_bytes": len(raw_video),
        "sha256": hashlib.sha256(raw_video).hexdigest(),
    }
    assert response_payload([(b"content-type", b"application/octet-stream")], [raw_video]) == {
        "kind": "binary",
        "size_bytes": len(raw_video),
        "sha256": hashlib.sha256(raw_video).hexdigest(),
    }


@pytest.mark.asyncio
async def test_send_failure_on_response_start_classified_as_client_disconnected(tmp_path):
    trace = make_trace(tmp_path)

    async def app(scope, receive, send):
        await send(start_message(status=200, content_type=b"application/json"))

    async def broken_send(message):
        raise OSError("broken pipe on response start")

    with pytest.raises(OSError, match="broken pipe"):
        await run_asgi(
            trace, app, http_scope(), queued_receive(body_message(b'{"a":1}')), broken_send
        )

    (resp,) = lines(tmp_path, "responses")
    assert resp["status"] == "client_disconnected"
    assert resp["http_status"] is None
    assert resp["error"].startswith("OSError:")


@pytest.mark.asyncio
async def test_many_tiny_or_empty_chunks_hit_preread_message_cap_and_replay_intact(tmp_path):
    trace = make_trace(tmp_path)
    chunks = [
        body_message(b"", more_body=True),
        body_message(b"{", more_body=True),
        body_message(b"", more_body=True),
        body_message(b'"a":', more_body=True),
        body_message(b"1}", more_body=False),
    ]
    reads = 0

    async def receive():
        nonlocal reads
        msg = chunks[reads]
        reads += 1
        return msg

    reads_before_app = []
    received_by_app = []

    async def app(scope, app_receive, app_send):
        reads_before_app.append(reads)
        while True:
            msg = await app_receive()
            received_by_app.append(msg.get("body", b""))
            if not msg.get("more_body", False):
                break
        await app_send(start_message(status=200, content_type=b"application/json"))
        await app_send(chunk_message(b'{"ok":true}', more_body=False))

    send, _ = collecting_send()
    await trace.start()
    try:
        await RequestTraceMiddleware(app, trace, max_preread_bytes=1024, max_preread_messages=2)(
            http_scope(), receive, send
        )
    finally:
        await trace.close()

    # Stopped pre-reading at message 3 (> 2); downstream still received the full body intact.
    assert reads_before_app == [3]
    assert b"".join(received_by_app) == b'{"a":1}'
    (req,), (resp,) = lines(tmp_path, "requests"), lines(tmp_path, "responses")
    assert req["body"] is None
    assert req["body_truncated"] is True
    assert "body_complete" not in req
    assert resp["status"] == "completed"


@pytest.mark.asyncio
async def test_skipped_worker_hop_retains_no_body_or_response_chunks(tmp_path):
    trace = make_trace(tmp_path, skip_internal_disagg_hops=True)
    captured_traced = []
    orig_init = trace_module._TracedRequest.__init__

    def spy_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        captured_traced.append(self)

    async def app(scope, receive, send):
        await receive()
        await send(start_message(status=200, content_type=b"text/event-stream"))
        for i in range(25):
            await send(chunk_message(b"data: frame\n\n", more_body=i < 24))

    send, _ = collecting_send()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(trace_module._TracedRequest, "__init__", spy_init)
        # 1. Header-marked internal hop bypasses middleware completely (no _TracedRequest created).
        await run_asgi(
            trace,
            app,
            http_scope(headers=[(INTERNAL_DISAGG_HOP_HEADER, "1")]),
            queued_receive(body_message(b'{"messages":[]}')),
            send,
        )
        assert captured_traced == []

        # 2. Body-detected internal hop skips cleanly, releases _body, and keeps 0 _chunks.
        await run_asgi(
            trace,
            app,
            http_scope(),
            queued_receive(
                body_message(b'{"disaggregated_params":{"request_type":"context_only"}}')
            ),
            send,
        )
        assert len(captured_traced) == 1
        assert captured_traced[0]._skipped is True
        assert captured_traced[0]._body == bytearray()
        assert captured_traced[0]._chunks == []

    assert lines(tmp_path, "requests") == []
    assert lines(tmp_path, "responses") == []


def test_sanitize_session_key_rejects_non_string_and_truncates_before_regex():
    assert sanitize_session_key(12345) == "_no_session"  # type: ignore[arg-type]
    assert sanitize_session_key({"k": "v"}) == "_no_session"  # type: ignore[arg-type]
    assert sanitize_session_key("!" * 10_000) == "_" * 128


@pytest.mark.asyncio
async def test_identity_plugin_cannot_override_internal_deferred_field_on_truncated_body(tmp_path):
    def plugin(headers, body, route):
        return {"_complete": "not-a-callable", "tenant": "acme"}

    trace = make_trace(tmp_path, identity=plugin)

    async def app(scope, app_receive, app_send):
        await app_send(start_message(status=413, content_type=b"application/json"))
        await app_send(chunk_message(b'{"error":"too large"}', more_body=False))

    scope = http_scope(headers=[("content-length", "100")])
    send, _ = collecting_send()
    await trace.start()
    try:
        await RequestTraceMiddleware(app, trace, max_preread_bytes=32)(
            scope, queued_receive(body_message(b"x" * 100)), send
        )
    finally:
        await trace.close()

    (req,), (resp,) = lines(tmp_path, "requests"), lines(tmp_path, "responses")
    assert req["tenant"] == "acme"
    assert "_complete" not in req
    assert req["body_truncated"] is True
    assert resp["trace_id"] == req["trace_id"]


def test_non_finite_floats_in_json_and_msgpack_fall_back_to_parse_error(tmp_path):
    trace = make_trace(tmp_path)
    app = traced_app(trace)

    @app.post(CHAT)
    async def chat(request: Request):
        return {"ok": True}

    with TestClient(app) as client:
        assert (
            client.post(
                CHAT,
                content=b'{"temperature": 1e400}',
                headers={"content-type": "application/json"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                CHAT,
                content=b'{"temperature": NaN}',
                headers={"content-type": "application/json"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                CHAT,
                content=msgspec.msgpack.encode({"temperature": float("inf")}),
                headers={"content-type": "application/json", "x-trtllm-msgpack": "1"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                CHAT,
                content=msgspec.msgpack.encode({float("inf"): 1}),
                headers={"content-type": "application/json", "x-trtllm-msgpack": "1"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                CHAT,
                content=msgspec.msgpack.encode({"prompt": b"hello"}),
                headers={"content-type": "application/json", "x-trtllm-msgpack": "1"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                CHAT,
                content=msgspec.msgpack.encode({"ext": msgspec.msgpack.Ext(2, b"a")}),
                headers={"content-type": "application/json", "x-trtllm-msgpack": "1"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                CHAT,
                content=bytes.fromhex("818001"),
                headers={"content-type": "application/json", "x-trtllm-msgpack": "1"},
            ).status_code
            == 200
        )

    reqs, resps = lines(tmp_path, "requests"), lines(tmp_path, "responses")
    assert len(reqs) == len(resps) == 7
    for req in reqs[:-1]:
        assert req["body_parse_error"].startswith("ValueError:")
    assert reqs[-1]["body_parse_error"].startswith(("TypeError:", "DecodeError:"))
    assert trace.writer.dropped["unserializable"] == 0


def test_sse_frame_with_non_finite_float_keeps_response_line_and_skips_bad_summary(tmp_path):
    trace = make_trace(tmp_path)
    app = traced_app(trace)

    @app.post(CHAT)
    async def chat(request: Request):
        return sse(['data: {"object":"chat.completion.chunk","usage":{"x":1e400}}\n\n'])

    with TestClient(app) as client:
        assert client.post(CHAT, json={"messages": []}).status_code == 200

    (resp,) = lines(tmp_path, "responses")
    assert resp["status"] == "completed"
    assert resp["response"]["kind"] == "sse_text"
    assert "1e400" in resp["response"]["body"]
    assert "usage" not in resp
    assert trace.writer.dropped["unserializable"] == 0


@pytest.mark.asyncio
async def test_long_content_length_headers_do_not_break_serving(tmp_path):
    trace = make_trace(tmp_path)
    seen_bodies: list[bytes] = []

    async def app(scope, app_receive, app_send):
        msg = await app_receive()
        seen_bodies.append(msg.get("body", b""))
        await app_send(start_message(status=200, content_type=b"application/json"))
        await app_send(chunk_message(b'{"ok":true}', more_body=False))

    middleware = RequestTraceMiddleware(app, trace, max_preread_bytes=64)
    await trace.start()
    try:
        for header_val, payload in [
            ("0" * 4500 + "1", b"a"),
            ("9" * 4500, b'{"x":1}'),
        ]:
            scope = http_scope(headers=[("content-length", header_val)])
            send, sent = collecting_send()
            await middleware(scope, queued_receive(body_message(payload)), send)
            assert sent[0]["status"] == 200
    finally:
        await trace.close()

    assert seen_bodies == [b"a", b'{"x":1}']
    reqs, resps = lines(tmp_path, "requests"), lines(tmp_path, "responses")
    assert len(reqs) == len(resps) == 2
    assert reqs[1]["body"] == {"x": 1}


def test_deeply_nested_decodable_json_and_msgpack_bodies_do_not_drop_lines(tmp_path):
    trace = make_trace(tmp_path)
    app = traced_app(trace)
    deep_json_response = b"[" * 512 + b"1" + b"]" * 512

    @app.post(CHAT)
    async def chat(request: Request):
        return JSONResponse(content={"ok": True})

    @app.post("/v1/deep_reply")
    async def deep_reply(request: Request):
        from starlette.responses import Response

        return Response(content=deep_json_response, media_type="application/json")

    decodable_deep_msgpack = b"\x91" * (trace_module._MAX_JSON_DEPTH + 64) + b"\x01"

    with TestClient(app) as client:
        assert (
            client.post(
                CHAT,
                content=decodable_deep_msgpack,
                headers={"content-type": "application/json", "x-trtllm-msgpack": "1"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                CHAT,
                content=b"\x91" * 9994 + b"\x01",
                headers={"content-type": "application/json", "x-trtllm-msgpack": "1"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                CHAT,
                content=b"[" * 512 + b"1" + b"]" * 512,
                headers={"content-type": "application/json"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/v1/deep_reply",
                json={"messages": []},
            ).status_code
            == 200
        )

    reqs, resps = lines(tmp_path, "requests"), lines(tmp_path, "responses")
    assert len(reqs) == len(resps) == 4
    assert reqs[0]["body_parse_error"] == "ValueError: Non-JSON-compatible value in msgpack"
    assert reqs[1]["body_parse_error"].startswith(("ValueError:", "RecursionError:"))
    assert reqs[2]["body_parse_error"].startswith("RecursionError:")
    assert resps[3]["response"]["kind"] == "text"
    assert trace.writer.dropped["unserializable"] == 0


def test_depth_and_serializability_checks_use_bounded_memory_on_wide_arrays():
    import tracemalloc

    wide_scalars = list(range(100_000))
    wide_containers = [[] for _ in range(100_000)]

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        assert trace_module._is_json_serializable(wide_scalars) is True
        _, peak_scalars = tracemalloc.get_traced_memory()

        tracemalloc.reset_peak()
        assert trace_module._is_json_serializable(wide_containers) is True
        _, peak_containers_ser = tracemalloc.get_traced_memory()

        tracemalloc.reset_peak()
        assert trace_module._exceeds_json_depth(wide_containers) is False
        _, peak_containers_depth = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_scalars < 64 * 1024
    assert peak_containers_ser < 64 * 1024
    assert peak_containers_depth < 64 * 1024

    # Exact depth boundary: max_depth=256 is accepted, 257 is rejected.
    at_limit = 1
    for _ in range(trace_module._MAX_JSON_DEPTH):
        at_limit = [at_limit]
    assert trace_module._exceeds_json_depth(at_limit) is False
    assert trace_module._is_json_serializable(at_limit) is True
    assert trace_module._exceeds_json_depth([at_limit]) is True
    assert trace_module._is_json_serializable([at_limit]) is False
