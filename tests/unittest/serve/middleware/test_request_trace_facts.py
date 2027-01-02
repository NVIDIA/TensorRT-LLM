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
"""The request trace records what only a handler knows, on the response line.

The middleware seeds ``request.state.request_trace`` with a ``RequestTraceFacts`` for
every request it records; handlers fill in engine request ids, a digest of the prompt
tokens, the served model, and why a stream stopped. Untraced requests never allocate
facts or hash prompts.
"""

import array
import asyncio
import base64
import hashlib
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import aiohttp
import numpy as np
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from starlette.testclient import TestClient
from test_common.llm_data import llm_models_root
from test_common.serve.app_factory import AggConfig
from test_common.serve.fakes import ScriptedOutput, ScriptedStep

from tensorrt_llm.executor import RequestError
from tensorrt_llm.serve.middleware import request_trace as request_trace_module
from tensorrt_llm.serve.middleware.register import register_middlewares
from tensorrt_llm.serve.middleware.request_trace import (
    INTERNAL_DISAGG_HOP_HEADER,
    PROMPT_TOKEN_DIGEST_ENCODING,
    RequestTrace,
    RequestTraceFacts,
    RequestTraceWriter,
    prompt_token_digest,
)
from tensorrt_llm.serve.openai_client import OpenAIHttpClient
from tensorrt_llm.serve.openai_disagg_server import OpenAIDisaggServer, RawRequestResponseHooks
from tensorrt_llm.serve.openai_server import _note_engine_request, _trace_facts
from tensorrt_llm.serve.responses_utils import (
    STREAM_TERMINATION_INTERNAL_ERROR,
    STREAM_TERMINATION_UPSTREAM_ERROR,
    guard_responses_stream,
    note_stream_termination,
)

pytestmark = pytest.mark.cpu_only

CHAT = "/v1/chat/completions"
BASE_RESPONSE_KEYS = {
    "event",
    "trace_id",
    "session",
    "finished_at",
    "status",
    "http_status",
    "headers",
    "response",
    "disconnected",
    "error",
    "finish_reasons",
    "usage",
    "response_status",
    "incomplete_reason",
    "error_code",
    "response_id",
    "max_output_tokens",
    "output_item_types",
    "output_call_ids",
}
FACT_KEYS = {"engine_requests", "served_model", "disaggregated", "termination"}
_CHAT_BODY = {"model": "fake-model", "messages": [{"role": "user", "content": "hi"}]}
through_the_server = pytest.mark.threadleak(enabled=False)


def int32le(ids):
    return array.array("i", ids).tobytes()


def make_trace(tmp_path, *, skip_internal_disagg_hops=False):
    return RequestTrace(
        RequestTraceWriter(str(tmp_path), shard_suffix="-w"),
        skip_internal_disagg_hops=skip_internal_disagg_hops,
    )


def lines(directory, kind):
    records = []
    for path in sorted(Path(directory).glob(f"*/{kind}-*.jsonl")):
        records.extend(json.loads(line) for line in path.read_text().splitlines() if line)
    return records


def traced_app(trace):
    @asynccontextmanager
    async def lifespan(app):
        await trace.start()
        yield
        await trace.close()

    app = FastAPI(lifespan=lifespan)
    register_middlewares(
        app,
        collect_perf_metrics=False,
        expose_perf_metrics=False,
        perf_metrics_writer=None,
        request_trace=trace,
    )
    return app


async def _collect(stream):
    return [chunk async for chunk in stream]


# -- prompt token digest & facts container -----------------------------------------


def test_prompt_token_digest_formats_truncation_and_invalid_inputs():
    ids = [163586, 1, 2, 3, 2**31 - 1, -1]
    from_ids = prompt_token_digest(ids)
    from_b64 = prompt_token_digest(b64=base64.b64encode(int32le(ids)).decode())
    assert from_ids == from_b64
    assert (
        from_ids["count"] == len(ids)
        and from_ids["encoding"] == PROMPT_TOKEN_DIGEST_ENCODING == "int32le"
    )
    assert from_ids["sha256"] == hashlib.sha256(int32le(ids)).hexdigest()
    assert (
        prompt_token_digest(np.asarray([10, 20, 30], dtype=np.int64))["sha256"]
        == hashlib.sha256(np.asarray([10, 20, 30], dtype="<i4").tobytes()).hexdigest()
    )

    # Trailing non-int32 byte is cut to whole int32 ids
    cut = prompt_token_digest(b64=base64.b64encode(int32le([5, 6]) + b"\x01").decode())
    assert cut["count"] == 2 and cut["sha256"] == prompt_token_digest([5, 6])["sha256"]

    # Empty or unreadable inputs return None
    for invalid in (
        lambda: prompt_token_digest(),
        lambda: prompt_token_digest(None, b64=None),
        lambda: prompt_token_digest(b64="not base64!!"),
        lambda: prompt_token_digest(b64="AAAA AAAA"),
        lambda: prompt_token_digest(["x", "y"]),
        lambda: prompt_token_digest([2**40]),
        lambda: prompt_token_digest([]),
        lambda: prompt_token_digest(b64=base64.b64encode(b"\x01\x02\x03").decode()),
    ):
        assert invalid() is None


def test_facts_engine_and_context_digests_are_lazy_and_omit_raw_ids(monkeypatch):
    calls = []

    def recording_digest(ids=None, *, b64=None):
        calls.append((ids, b64))
        return prompt_token_digest(ids, b64=b64)

    monkeypatch.setattr(request_trace_module, "prompt_token_digest", recording_digest)
    ids = [1, 2, 3]
    facts = RequestTraceFacts()
    facts.add_engine_request(7, ids)
    facts.add_engine_request(8, [4])
    facts.add_engine_request("9", None)
    facts.set_context_prompt_tokens([1, 2, 3])
    facts.set_context_prompt_tokens(b64=base64.b64encode(int32le([9, 9, 9])).decode())
    facts.set_context_prompt_tokens(b64="not base64!!")  # unreadable: earlier valid digest stays
    facts.set_context_prompt_tokens(None, b64=None)  # nothing reported: ignored
    assert calls == [], "recording facts hashes nothing on the event loop"
    assert facts.engine_requests[0]["prompt_token_ids"] is ids
    assert len(facts.context_prompts) == 3 and facts.context_prompts[-1][1] == "not base64!!"

    fields = facts.as_fields()
    # 3 engine entries + 2 context entries probed in reverse (invalid then valid; stops before oldest)
    assert len(calls) == 5
    assert fields["engine_requests"] == [
        {"request_id": 7, "prompt_tokens": prompt_token_digest(ids)},
        {"request_id": 8, "prompt_tokens": prompt_token_digest([4])},
        {"request_id": "9"},
    ]
    assert sorted(fields["engine_requests"][0]["prompt_tokens"]) == ["count", "encoding", "sha256"]
    assert "[1, 2, 3]" not in json.dumps(fields)
    assert fields["disaggregated"]["prompt_tokens"] == prompt_token_digest([9, 9, 9])


def test_facts_disagg_merge_first_termination_wins_and_omits_unset():
    assert RequestTraceFacts().as_fields() == {}
    assert RequestTraceFacts().disaggregated is None

    facts = RequestTraceFacts()
    facts.served_model = "m"
    facts.note_disaggregated(disagg_request_id=5, ctx_request_id=None)
    facts.note_disaggregated(ctx_server="ctx-a", gen_server=None)
    facts.note_disaggregated(gen_server="gen-b")
    facts.note_termination("engine_error", "RequestError: x")
    facts.note_termination("internal_error", "KeyError")

    fields = facts.as_fields()
    assert set(fields) == {"served_model", "disaggregated", "termination"} <= FACT_KEYS
    assert fields["disaggregated"] == {
        "disagg_request_id": 5,
        "ctx_server": "ctx-a",
        "gen_server": "gen-b",
    }
    assert fields["termination"] == {"cause": "engine_error", "detail": "RequestError: x"}


# -- middleware plumbing & untraced path -------------------------------------------


def test_middleware_facts_plumbing_empty_noop_and_writer_thread_digest(tmp_path, monkeypatch):
    digest_threads = []

    def recording_digest(ids=None, *, b64=None):
        digest_threads.append(threading.get_ident())
        return prompt_token_digest(ids, b64=b64)

    monkeypatch.setattr(request_trace_module, "prompt_token_digest", recording_digest)
    trace = make_trace(tmp_path)
    app = traced_app(trace)
    handler_thread, digests_in_handler = [], []

    @app.post("/filled")
    async def filled(request: Request):
        facts = request.state.request_trace
        assert isinstance(facts, RequestTraceFacts)
        facts.served_model = "served-m"
        facts.add_engine_request(42, list(range(1000)))
        facts.note_termination("engine_error", "RequestError: dead")
        handler_thread.append(threading.get_ident())
        digests_in_handler.append(len(digest_threads))
        return {"ok": True}

    @app.post("/empty")
    async def empty(request: Request):
        assert isinstance(request.state.request_trace, RequestTraceFacts)
        return {"ok": True}

    with TestClient(app) as client:
        assert client.post("/filled", json={"a": 1}).status_code == 200
        assert client.post("/empty", json={"a": 2}).status_code == 200

    req1, _ = lines(tmp_path, "requests")
    resp1, resp2 = lines(tmp_path, "responses")
    assert not (FACT_KEYS & set(req1))
    assert resp1["engine_requests"] == [
        {"request_id": 42, "prompt_tokens": prompt_token_digest(list(range(1000)))}
    ]
    assert resp1["served_model"] == "served-m"
    assert resp1["termination"] == {"cause": "engine_error", "detail": "RequestError: dead"}
    assert "disaggregated" not in resp1
    assert (
        digests_in_handler == [0]
        and digest_threads
        and set(digest_threads).isdisjoint(handler_thread)
    )
    assert not (FACT_KEYS & set(resp2)) and set(resp2) <= BASE_RESPONSE_KEYS


def test_untraced_requests_and_lookup_produce_no_facts(tmp_path):
    # 1. Skipped routes/hops with trace enabled on a disaggregated worker
    worker_dir = tmp_path / "worker"
    worker_trace = make_trace(worker_dir, skip_internal_disagg_hops=True)
    worker_app = traced_app(worker_trace)
    seen = []

    @worker_app.post(CHAT)
    async def chat(request: Request):
        seen.append(getattr(request.state, "request_trace", None))
        return {}

    @worker_app.get("/health")
    async def health(request: Request):
        seen.append(getattr(request.state, "request_trace", None))
        return {}

    with TestClient(worker_app) as client:
        client.post(CHAT, json={"disaggregated_params": {"request_type": "context_only"}})
        client.get("/health")
    assert seen == [None, None] and lines(worker_dir, "responses") == []

    # Client-facing trace (default skip_internal_disagg_hops=False) still traces context_only.
    client_dir = tmp_path / "client"
    client_app = traced_app(make_trace(client_dir))
    seen_client = []

    @client_app.post(CHAT)
    async def client_chat(request: Request):
        seen_client.append(getattr(request.state, "request_trace", None))
        return {}

    with TestClient(client_app) as client:
        client.post(CHAT, json={"disaggregated_params": {"request_type": "context_only"}})
    assert len(seen_client) == 1 and isinstance(seen_client[0], RequestTraceFacts)
    assert len(lines(client_dir, "responses")) == 1

    # 2. Trace middleware disabled
    app_off = FastAPI()
    register_middlewares(
        app_off, collect_perf_metrics=False, expose_perf_metrics=False, perf_metrics_writer=None
    )
    seen_off = []

    @app_off.post(CHAT)
    async def chat_off(request: Request):
        seen_off.append(getattr(request.state, "request_trace", None))
        return {}

    with TestClient(app_off) as client:
        client.post(CHAT, json={"a": 1})
    assert seen_off == [None]

    # 3. _trace_facts helper lookup
    assert _trace_facts(None) is None
    scope = {"type": "http", "method": "POST", "path": CHAT, "headers": [], "query_string": b""}
    assert _trace_facts(Request({**scope, "state": {"server_arrival_time": 1.0}})) is None
    facts = RequestTraceFacts()
    assert _trace_facts(Request({**scope, "state": {"request_trace": facts}})) is facts


# -- stream termination guards -----------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc", "expected_reports"),
    [
        (None, []),
        (RuntimeError("boom"), [(STREAM_TERMINATION_INTERNAL_ERROR, "RuntimeError")]),
        (
            aiohttp.ClientPayloadError("worker gone"),
            [(STREAM_TERMINATION_UPSTREAM_ERROR, "ClientPayloadError")],
        ),
        (asyncio.CancelledError(), []),
    ],
    ids=["completed", "internal_error", "upstream_error", "client_hangup"],
)
async def test_note_stream_termination_classifications(exc, expected_reports):
    reports = []

    async def stream():
        yield b"a"
        yield b"b"
        if exc is not None:
            raise exc

    wrapped = note_stream_termination(stream(), lambda c, d: reports.append((c, d)))
    if exc is None:
        assert await _collect(wrapped) == [b"a", b"b"]
    else:
        with pytest.raises(type(exc)):
            await _collect(wrapped)
    assert reports == expected_reports


@pytest.mark.asyncio
async def test_note_stream_termination_propagates_aclose():
    # 1. Closing before first iteration still closes the underlying generator.
    closed_unstarted = []

    async def unstarted_source():
        try:
            yield b"a"
        finally:
            closed_unstarted.append(True)

    src = unstarted_source()
    # Prime src so its finally block is armed before wrapping (like _yield_from_queue).
    assert await src.__anext__() == b"a"
    wrapped = note_stream_termination(src, lambda c, d: None)
    await wrapped.aclose()
    assert closed_unstarted == [True]

    # 2. Closing a _start_stream relay after the first chunk closes the producer deterministically.
    closed_started = []

    async def started_source():
        try:
            yield b"first"
            yield b"second"
        finally:
            closed_started.append(True)

    class _IdleRequest:
        async def receive(self):
            await asyncio.Event().wait()

    wrapped2 = note_stream_termination(started_source(), lambda c, d: None)
    relay = await OpenAIDisaggServer._start_stream(wrapped2, _IdleRequest())
    await relay.aclose()
    assert closed_started == [True]


def test_note_engine_request_uses_lazy_int32_buffer_without_materializing_list():
    ids = [101, 102, 103]
    raw = int32le(ids)

    class _LazyBuf:
        dtype = SimpleNamespace(kind="i", itemsize=4, byteorder="<")
        ndim = 1

        def tobytes(self) -> bytes:
            return raw

    class _LazyGenReq:
        def __init__(self):
            self._prompt_token_ids_i32 = _LazyBuf()
            self._prompt_token_ids = None
            self._prompt_trimmed_prefix = 0

    class _LazyPromise:
        request_id = 42

        def __init__(self):
            self._generation_request = _LazyGenReq()

        @property
        def prompt_token_ids(self):
            raise AssertionError("event loop must not materialize prompt_token_ids list")

    facts = RequestTraceFacts()
    _note_engine_request(facts, _LazyPromise(), "fake-model")
    fields = facts.as_fields()
    assert fields["engine_requests"] == [
        {"request_id": 42, "prompt_tokens": prompt_token_digest(ids)}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True], ids=["completed", "failed"])
async def test_guard_responses_stream_reporting(fail):
    reports = []

    async def stream():
        yield "event: response.created\ndata: {}\n\n"
        if fail:
            raise RuntimeError("renderer bug")
        yield 'event: response.completed\ndata: {"response": {}}\n\n'

    def terminal_events(cause, detail, events_sent):
        return [
            f"event: response.failed\ndata: {json.dumps({'cause': cause, 'detail': detail})}\n\n"
        ]

    frames = []
    guarded = guard_responses_stream(
        stream(), terminal_events, on_termination=lambda c, d: reports.append((c, d))
    )
    if fail:
        with pytest.raises(RuntimeError):
            async for frame in guarded:
                frames.append(frame)
        assert reports == [(STREAM_TERMINATION_INTERNAL_ERROR, "RuntimeError")]
        assert frames[-1].startswith("event: response.failed")
    else:
        await _collect(guarded)
        assert reports == []


def test_a_stream_that_fails_mid_way_ends_with_its_cause_on_the_response_line(tmp_path):
    trace = make_trace(tmp_path)
    app = traced_app(trace)

    @app.post(CHAT)
    async def chat(request: Request):
        facts = request.state.request_trace

        async def frames():
            yield b"data: one\n\n"
            raise RuntimeError("generation died")

        return StreamingResponse(
            note_stream_termination(frames(), facts.note_termination),
            media_type="text/event-stream",
        )

    with TestClient(app, raise_server_exceptions=False) as client:
        client.post(CHAT, json={"stream": True})
    (resp,) = lines(tmp_path, "responses")
    assert resp["status"] == "error"
    assert resp["termination"] == {
        "cause": STREAM_TERMINATION_INTERNAL_ERROR,
        "detail": "RuntimeError",
    }
    assert resp["response"]["body"] == "data: one\n\n"


# -- disaggregated server hooks ----------------------------------------------------


def _hooks(facts):
    scope = {
        "type": "http",
        "method": "POST",
        "path": CHAT,
        "headers": [],
        "query_string": b"",
        "state": {"server_arrival_time": 1.0, **({"request_trace": facts} if facts else {})},
    }
    return RawRequestResponseHooks(
        Request(scope), SimpleNamespace(observe=lambda value: None), collect_perf_metrics=False
    )


def test_disaggregated_hooks_record_facts_and_noop_without_trace():
    # Base64 prompt ids + full ctx/gen lifecycle
    facts = RequestTraceFacts()
    hooks = _hooks(facts)
    hooks.on_req_begin(
        SimpleNamespace(
            disaggregated_params=SimpleNamespace(disagg_request_id=None, ctx_request_id=3)
        )
    )
    hooks.on_disagg_request_id(5)
    ids = [7, 8, 9, 10]
    hooks.on_ctx_resp(
        "ctx-a",
        SimpleNamespace(
            prompt_token_ids=None, prompt_token_ids_b64=base64.b64encode(int32le(ids)).decode()
        ),
    )
    hooks.on_first_token("gen-b", SimpleNamespace(), None)
    assert facts.as_fields() == {
        "disaggregated": {
            "ctx_request_id": 3,
            "disagg_request_id": 5,
            "ctx_server": "ctx-a",
            "prompt_tokens": prompt_token_digest(ids),
            "gen_server": "gen-b",
        }
    }

    # Clear-text prompt ids + context-only reply (no gen_server)
    facts2 = RequestTraceFacts()
    hooks2 = _hooks(facts2)
    hooks2.on_ctx_resp("ctx-a", SimpleNamespace(prompt_token_ids=[1, 2], prompt_token_ids_b64=None))
    assert facts2.as_fields()["disaggregated"]["prompt_tokens"] == prompt_token_digest([1, 2])
    hooks2.on_resp_done("", SimpleNamespace(), None)
    assert "gen_server" not in facts2.as_fields()["disaggregated"]

    # Context-first lifecycle without client disaggregated_params: ctx_request_id comes from
    # the context worker's reply (chat/completions choice or Responses top-level) and updates
    # on context retry.
    facts_ctx = RequestTraceFacts()
    hooks_ctx = _hooks(facts_ctx)
    hooks_ctx.on_req_begin(SimpleNamespace(disaggregated_params=None))
    hooks_ctx.on_disagg_request_id(77)
    hooks_ctx.on_ctx_resp(
        "ctx-1",
        SimpleNamespace(
            prompt_token_ids=[1, 2],
            prompt_token_ids_b64=None,
            choices=[SimpleNamespace(disaggregated_params=SimpleNamespace(ctx_request_id=101))],
        ),
    )
    assert facts_ctx.as_fields()["disaggregated"]["ctx_request_id"] == 101
    assert facts_ctx.as_fields()["disaggregated"]["prompt_tokens"] == prompt_token_digest([1, 2])
    hooks_ctx.on_ctx_resp(
        "ctx-2",
        SimpleNamespace(
            prompt_token_ids=[3, 4, 5],
            prompt_token_ids_b64=None,
            disaggregated_params=SimpleNamespace(ctx_request_id=202),
        ),
    )
    assert facts_ctx.as_fields()["disaggregated"]["ctx_request_id"] == 202
    assert facts_ctx.as_fields()["disaggregated"]["ctx_server"] == "ctx-2"
    assert facts_ctx.as_fields()["disaggregated"]["prompt_tokens"] == prompt_token_digest([3, 4, 5])
    # A subsequent retry with unreadable prompt tokens must not carry ctx-2's stale digest.
    hooks_ctx.on_ctx_resp(
        "ctx-3",
        SimpleNamespace(
            prompt_token_ids=None,
            prompt_token_ids_b64="not-base64!!",
            disaggregated_params=SimpleNamespace(ctx_request_id=303),
        ),
    )
    retry_disagg = facts_ctx.as_fields()["disaggregated"]
    assert retry_disagg["ctx_request_id"] == 303
    assert retry_disagg["ctx_server"] == "ctx-3"
    assert "prompt_tokens" not in retry_disagg

    # Untraced request: hooks are a safe no-op
    hooks_off = _hooks(None)
    assert hooks_off.trace_facts is None
    hooks_off.on_req_begin(
        SimpleNamespace(disaggregated_params=SimpleNamespace(disagg_request_id=1, ctx_request_id=2))
    )
    hooks_off.on_disagg_request_id(5)
    hooks_off.on_ctx_resp("ctx-a", SimpleNamespace(prompt_token_ids=[1], prompt_token_ids_b64=None))
    hooks_off.on_first_token("gen-b", SimpleNamespace(), None)


# -- aggregated server, through the real handlers ----------------------------------


def _harmony_vocab_env() -> tuple[tuple[str, str], ...]:
    root = llm_models_root()
    if root is None:
        return ()
    vocab = root / "datasets" / "tiktoken_vocab"
    if not vocab.is_dir():
        return ()
    return (
        ("TIKTOKEN_RS_CACHE_DIR", str(vocab)),
        ("TIKTOKEN_ENCODINGS_BASE", str(vocab)),
    )


def _server_with_trace(serve_env, model_type="llama"):
    trace_dir = serve_env.tmp_dir / "trace"
    env: tuple[tuple[str, str], ...] = (("TRTLLM_REQUEST_TRACE_DIR", str(trace_dir)),)
    if model_type == "gpt_oss":
        env += _harmony_vocab_env()
    server = serve_env.build_openai_server(AggConfig(model_type=model_type, env=env))
    return server, trace_dir


def _harmony_reply():
    harmony = pytest.importorskip("openai_harmony")
    encoding = harmony.load_harmony_encoding(harmony.HarmonyEncodingName.HARMONY_GPT_OSS)
    tokens = encoding.encode("<|channel|>final<|message|>hi there<|return|>", allowed_special="all")
    return ScriptedOutput(
        steps=(
            ScriptedStep(text="<|channel|>final<|message|>hi", token_ids=tuple(tokens[:-2])),
            ScriptedStep(text=" there", token_ids=tuple(tokens[-2:]), finish_reason="stop"),
        )
    )


def _two_tokens(finish_reason="stop"):
    return ScriptedOutput(
        steps=(
            ScriptedStep(text="he", token_ids=(1,)),
            ScriptedStep(text="llo", token_ids=(2,), finish_reason=finish_reason),
        )
    )


@through_the_server
@pytest.mark.parametrize(
    ("model_type", "path", "body"),
    [
        ("llama", CHAT, _CHAT_BODY),
        ("llama", CHAT, {**_CHAT_BODY, "stream": True}),
        ("llama", "/v1/completions", {"model": "fake-model", "prompt": "hi"}),
        ("llama", "/v1/responses", {"model": "fake-model", "input": "hi"}),
        ("llama", "/v1/messages", {**_CHAT_BODY, "max_tokens": 8}),
        ("gpt_oss", CHAT, {**_CHAT_BODY, "stream": False}),
        ("gpt_oss", CHAT, {**_CHAT_BODY, "stream": True}),
    ],
    ids=[
        "chat",
        "chat-stream",
        "completions",
        "responses",
        "messages",
        "harmony-json",
        "harmony-stream",
    ],
)
def test_every_aggregated_handler_records_its_engine_request(serve_env, model_type, path, body):
    if model_type == "gpt_oss":
        pytest.importorskip("openai_harmony")
    server, trace_dir = _server_with_trace(serve_env, model_type=model_type)
    reply = _harmony_reply() if model_type == "gpt_oss" else _two_tokens()
    if model_type == "gpt_oss":
        assert server.use_harmony
    server.generator.script(reply)
    with TestClient(server.app) as client:
        response = client.post(path, json=body)
        assert response.status_code == 200, response.text

    (resp,) = lines(trace_dir, "responses")
    promise = server.generator.generate_calls[-1].result
    assert resp["engine_requests"] == [
        {
            "request_id": promise.request_id,
            "prompt_tokens": prompt_token_digest(promise.prompt_token_ids),
        }
    ]
    assert resp["engine_requests"][0]["prompt_tokens"]["count"] == len(promise.prompt_token_ids) > 0
    assert resp["served_model"] == "fake-model"
    assert "termination" not in resp and resp["status"] == "completed"


@through_the_server
@pytest.mark.parametrize(
    ("model_type", "path", "body"),
    [
        ("llama", CHAT, {**_CHAT_BODY, "stream": True}),
        ("llama", "/v1/completions", {"model": "fake-model", "prompt": "hi", "stream": True}),
        ("llama", "/v1/responses", {"model": "fake-model", "input": "hi", "stream": True}),
        ("gpt_oss", CHAT, {**_CHAT_BODY, "stream": True}),
    ],
    ids=["chat", "completions", "responses", "harmony-chat"],
)
def test_a_stream_the_engine_fails_records_why_it_stopped(serve_env, model_type, path, body):
    if model_type == "gpt_oss":
        pytest.importorskip("openai_harmony")
    server, trace_dir = _server_with_trace(serve_env, model_type=model_type)
    step_text = "<|channel|>final<|message|>he" if model_type == "gpt_oss" else "he"
    server.generator.script(
        ScriptedOutput(
            steps=(ScriptedStep(text=step_text, token_ids=(1,)),),
            raise_after_steps=RequestError("engine said no"),
            hold_after_steps=True,
        )
    )
    with TestClient(server.app) as client:
        if path == "/v1/completions":
            with client.stream("POST", path, json=body) as response:
                frames = [line for line in response.iter_lines() if line]
            assert (
                any('"server_error"' in frame for frame in frames) and frames[-1] == "data: [DONE]"
            )
        else:
            with pytest.raises(RequestError, match="engine said no"):
                with client.stream("POST", path, json=body) as response:
                    for _ in response.iter_lines():
                        pass

    (resp,) = lines(trace_dir, "responses")
    assert resp["termination"] == {
        "cause": "engine_error",
        "detail": "RequestError: engine said no",
    }
    promise = server.generator.generate_calls[-1].result
    assert resp["engine_requests"][0]["request_id"] == promise.request_id
    assert resp["status"] == ("completed" if path == "/v1/completions" else "error")
    if path == "/v1/responses":
        assert resp["response_status"] == "failed"


@through_the_server
def test_a_handler_records_no_facts_when_the_trace_is_off(serve_env):
    server = serve_env.build_openai_server(AggConfig())
    server.generator.script(_two_tokens())
    client = serve_env.client(server.app)
    assert client.post(CHAT, json=_CHAT_BODY).status_code == 200
    assert server._request_trace is None and not list(serve_env.tmp_dir.glob("**/*.jsonl"))


@pytest.mark.asyncio
async def test_openai_http_client_post_json_stamps_internal_disagg_hop_header():
    seen_headers = {}

    class _FakeResponse:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def json(self):
            return {"input_tokens": 7}

    class _FakeSession:
        def post(self, url, *, data=None, headers=None):
            seen_headers.update(headers or {})
            return _FakeResponse()

    class _FakeReq:
        def model_dump(self, mode="json", exclude_unset=True, by_alias=True, **kwargs):
            return {"model": "m", "messages": []}

    class _FakeResp:
        def __init__(self, input_tokens: int):
            self.input_tokens = input_tokens

    client = SimpleNamespace(_session=_FakeSession())
    resp = await OpenAIHttpClient.post_json(
        client, "v1/messages/count_tokens", _FakeReq(), _FakeResp, "127.0.0.1:8001"
    )
    assert resp.input_tokens == 7
    assert seen_headers.get(INTERNAL_DISAGG_HOP_HEADER) == "1"


@through_the_server
def test_startup_failure_after_trace_start_closes_writer(serve_env, monkeypatch):
    server, _ = _server_with_trace(serve_env)
    closed = []
    orig_close = server._request_trace.close

    async def _recording_close():
        closed.append(True)
        await orig_close()

    monkeypatch.setattr(server._request_trace, "close", _recording_close)
    monkeypatch.setattr(
        server, "_register_server", lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    )

    with pytest.raises(RuntimeError, match="boom"):
        with TestClient(server.app):
            pass
    assert closed == [True]


@through_the_server
@pytest.mark.asyncio
async def test_trace_start_cancellation_closes_writer(serve_env, monkeypatch):
    from tensorrt_llm.inputs.media_io import BaseMediaIO

    server, _ = _server_with_trace(serve_env)
    events = []
    orig_trace_close = server._request_trace.close
    orig_metrics_close = server._perf_metrics_writer.close
    orig_generator_shutdown = server.generator.shutdown
    orig_metrics_exec_shutdown = server._metrics_stats_executor.shutdown
    orig_media_exec_shutdown = server._media_load_executor.shutdown

    async def _cancelled_start():
        raise asyncio.CancelledError()

    async def _recording_trace_close():
        events.append("trace_close")
        await orig_trace_close()

    async def _recording_metrics_close():
        events.append("metrics_close")
        await orig_metrics_close()

    async def _unexpected_encode_batcher_shutdown():
        events.append("encode_batcher_shutdown")

    async def _unexpected_deregister():
        events.append("deregister_server")

    def _recording_generator_shutdown():
        events.append("generator_shutdown")
        orig_generator_shutdown()

    def _recording_metrics_exec_shutdown(*args, **kwargs):
        events.append("metrics_executor_shutdown")
        return orig_metrics_exec_shutdown(*args, **kwargs)

    def _recording_media_exec_shutdown(*args, **kwargs):
        events.append("media_executor_shutdown")
        return orig_media_exec_shutdown(*args, **kwargs)

    monkeypatch.setattr(server._request_trace, "start", _cancelled_start)
    monkeypatch.setattr(server._request_trace, "close", _recording_trace_close)
    monkeypatch.setattr(server._perf_metrics_writer, "close", _recording_metrics_close)
    monkeypatch.setattr(
        server,
        "_tokenization_owners",
        SimpleNamespace(close=lambda: events.append("tokenization_owners_close")),
    )
    monkeypatch.setattr(
        server,
        "encode_batcher",
        SimpleNamespace(shutdown=_unexpected_encode_batcher_shutdown),
    )
    monkeypatch.setattr(server, "_deregister_server", _unexpected_deregister)
    monkeypatch.setattr(server.generator, "shutdown", _recording_generator_shutdown)
    monkeypatch.setattr(
        server._metrics_stats_executor, "shutdown", _recording_metrics_exec_shutdown
    )
    monkeypatch.setattr(server._media_load_executor, "shutdown", _recording_media_exec_shutdown)

    with pytest.raises(asyncio.CancelledError):
        async with server.app.router.lifespan_context(server.app):
            pass

    assert events == [
        "trace_close",
        "metrics_close",
        "tokenization_owners_close",
        "generator_shutdown",
        "metrics_executor_shutdown",
        "media_executor_shutdown",
    ]
    assert server.generator._executor.doing_shutdown is True
    assert BaseMediaIO._executor is not server._media_load_executor


@pytest.mark.asyncio
async def test_openai_http_client_send_request_stamps_internal_disagg_hop_header(monkeypatch):
    from tensorrt_llm.serve.openai_client import ServerRole
    from tensorrt_llm.serve.openai_protocol.chat import (
        ChatCompletionRequest,
        ChatCompletionResponse,
    )

    monkeypatch.setattr("tensorrt_llm.serve.openai_client.ClientMetricsCollector", Mock())
    seen_headers = {}
    finished = []

    class _FakeResponse:
        status = 200
        headers = {"Content-Type": "application/json"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def json(self):
            return {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "hi"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }

    class _FakeSession:
        def post(self, url, *, data=None, headers=None, timeout=None, allow_redirects=None):
            seen_headers.update(headers or {})
            return _FakeResponse()

    class _FakeRouter:
        async def get_next_server(self, request, req_id=None):
            return "127.0.0.1:8001", {}

        async def finish_request(self, request, session, success=True, req_id=None):
            finished.append((request, success, req_id))

    client = OpenAIHttpClient(
        router=_FakeRouter(),
        role=ServerRole.GENERATION,
        max_retries=0,
        session=_FakeSession(),
    )
    req = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        disaggregated_params=None,
    )
    resp = await client.send_request(req)
    assert isinstance(resp, ChatCompletionResponse)
    assert resp.id == "chatcmpl-1"
    assert seen_headers.get(INTERNAL_DISAGG_HOP_HEADER) == "1"
    assert len(finished) == 1 and finished[0][1] is True
