# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the HTTP contracts independently of the checkpoint's readout."""

import asyncio
import gzip
import json
import sys
from collections.abc import Iterator
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from starlette.requests import Request
from test_common.serve.app_factory import AggConfig
from test_common.serve.fakes import ScriptedOutput
from test_common.serve.routes import effective_routes

from tensorrt_llm.executor.utils import context_length_exceeded_message
from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.serve.decision import routes
from tensorrt_llm.serve.decision.openai import OpenAIDecisionRequest
from tensorrt_llm.serve.decision.scoring import (
    DecisionControlTokenError,
    DecisionRequestError,
    ReadResult,
)
from tensorrt_llm.serve.encode_batcher import QueueFullError
from tensorrt_llm.serve.middleware.body_limit import RequestBodyLimitMiddleware
from tensorrt_llm.serve.render import chat

if sys.version_info >= (3, 14):
    from compression import zstd
else:
    from backports import zstd

pytestmark = [pytest.mark.cpu_only, pytest.mark.threadleak(enabled=False)]


@pytest.fixture
def scoring(monkeypatch):
    score = AsyncMock()
    monkeypatch.setattr(routes, "score_decision_questions", score)
    return score


def test_systemone_named_answers(serve_env, scoring):
    server = serve_env.build_openai_server(AggConfig())
    scoring.return_value = [
        ReadResult([0.75, 0.25], 11),
        ReadResult([0.1, 0.9], 5),
        ReadResult([0.0, 0.25, 0.75], 3),
    ]
    levels = [{"tier": "low"}, {"tier": "medium"}, "high"]
    state = {"article": "Decision APIs"}
    body = {
        "model": "jev-latest",
        "state": state,
        "client_revision": "v7",
        "questions": {
            "has_topic": {
                "type": "noul",
                "client_tag": "topic",
                "criteria": {"true": {"topic": "AI"}, "client_tag": "label"},
            },
            "topic": {"type": "choice", "criteria": {"science": None, "computing": "Computers"}},
            "strength": {"type": "score", "criteria": levels},
        },
    }
    response = serve_env.client(server.app).post(
        "/v1/systemone", json=body, headers={"X-Request-Id": "abc"}
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert set(data) == {"answers", "usage", "model"}
    assert data["model"] == server.model
    assert data["usage"] == {"input_tokens": 19, "output_tokens": 0}
    answers = data["answers"]
    assert list(answers) == ["has_topic", "topic", "strength"]
    assert answers["has_topic"] == {"type": "noul", "noul": 0.75}
    assert set(answers["topic"]) == {"type", "choice", "probabilities", "confidence"}
    assert answers["topic"]["choice"] == "computing"
    assert answers["topic"]["confidence"] == pytest.approx(0.8)
    assert answers["strength"]["legend"] == dict(zip(["0", "1", "2"], levels))
    assert answers["strength"]["score"] == 1.75
    assert answers["strength"]["confidence"] == pytest.approx(0.625)


def test_openai_order_optional_name_typed_options_and_usage(serve_env, scoring):
    server = serve_env.build_openai_server(AggConfig())
    scoring.return_value = [
        ReadResult([0.75, 0.25], 8, 1, label_mass=0.5, cached_tokens=2),
        ReadResult([0.6, 0.4], 10, 1, label_mass=0.9),
        ReadResult([0.75, 0.25], 9, 1, label_mass=0.8),
    ]
    response = serve_env.client(server.app).post(
        "/v1/decisions",
        json={
            "model": server.model,
            "prompt_cache_key": None,
            "prompt_cache_options": None,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "One.", "prompt_cache_breakpoint": None}
                    ],
                },
                {"type": "message", "role": "user", "content": "Two."},
            ],
            "questions": [
                {
                    "type": "predicate",
                    "instructions": [{"type": "input_text", "text": t} for t in ("Read.", "True?")],
                },
                {
                    "type": "choice",
                    "name": "x",
                    "instructions": "Choose.",
                    "choices": [{"value": True}, {"value": "true"}],
                },
                {
                    "type": "score",
                    "name": "x",
                    "instructions": "Rate.",
                    "levels": [{"label": "low"}, {"label": "high"}],
                },
            ],
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert response.headers["x-request-id"]
    predicate, choice, score = data["answers"]
    assert predicate == {"name": None, "type": "predicate", "probability": 0.75}
    assert choice["choice"] is True
    boolean, literal = choice["probabilities"]
    assert boolean["value"] is True
    assert literal["value"] == "true"
    assert choice["confidence"] == pytest.approx(0.54)
    assert score["score"] == 0.25
    assert score["probabilities"][1] == {"value": 1, "label": "high", "probability": 0.25}
    assert data["usage"] == {
        "input_tokens": 27,
        "output_tokens": 3,
        "total_tokens": 30,
        "input_tokens_details": {"cached_tokens": 2, "cache_write_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    }
    _, _, state, questions = scoring.await_args.args
    assert state == "One.\n\nTwo."
    assert questions[0].instructions == "Read.\nTrue?"


def test_evidence_is_the_shared_text():
    def evidence(value):
        return OpenAIDecisionRequest(
            model="m", input=value, questions=[{"type": "predicate", "instructions": "True?"}]
        ).evidence()

    two = [{"role": "user", "content": "One"}, {"role": "user", "content": "Two"}]
    assert evidence("One\nline") == "One\nline"
    assert evidence(two[:1]) == "One"
    assert evidence(two) == "One\n\nTwo"
    assert evidence(json.dumps(two)) == json.dumps(two)


@pytest.mark.parametrize(
    ("config", "mounted"),
    [
        (AggConfig(), True),
        (AggConfig(model_type="gpt_oss"), False),
        (AggConfig(model_type="gpt_oss", env=(("DISABLE_HARMONY_ADAPTER", "1"),)), False),
        (AggConfig(num_postprocess_workers=2), False),
        (AggConfig(role=ServerRole.EMBEDDING), False),
    ],
    ids=[
        "generation",
        "harmony",
        "gpt-oss-harmony-disabled",
        "postprocess-workers",
        "embedding-without-decision-head",
    ],
)
def test_endpoints_follow_the_model_readout(serve_env, config, mounted):
    server = serve_env.build_openai_server(config)
    paths = {path for path, _ in effective_routes(server.app)}
    assert (
        {"/v1/systemone", "/v1/decisions"} <= paths
        if mounted
        else not {
            "/v1/systemone",
            "/v1/decisions",
        }
        & paths
    )


def test_embedding_server_with_decision_head_mounts_endpoints(serve_env, monkeypatch):
    model_dir = serve_env.tmp_dir / "model-llama"
    model_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "attention_mode": "noncausal_full_attention",
        "pooling": "last",
        "codes": [f"C{i}" for i in range(255)],
        "token_ids": list(range(255)),
        "temperature": 1.0,
    }
    (model_dir / "decision_config.json").write_text(json.dumps(config))
    (model_dir / "readout.safetensors").write_bytes(b"")

    from types import SimpleNamespace

    from test_common.serve.fakes import FakeEncoderExecutor

    orig_init = FakeEncoderExecutor.__init__

    def init_with_pplx_arch(self):
        orig_init(self)
        self.pretrained_config = SimpleNamespace(architectures=["PplxDeciderForDecision"])

    monkeypatch.setattr(FakeEncoderExecutor, "__init__", init_with_pplx_arch)
    server = serve_env.build_openai_server(AggConfig(role=ServerRole.EMBEDDING))
    paths = {path for path, _ in effective_routes(server.app)}
    assert {"/v1/systemone", "/v1/decisions"} <= paths
    # Both routes bound their own body and refuse it in their protocol's envelope.
    limiters = [m for m in server.app.user_middleware if m.cls is RequestBodyLimitMiddleware]
    exempt = {("POST", "/v1/systemone"), ("POST", "/v1/decisions")}
    assert [m.kwargs["exempt_routes"] for m in limiters] == [exempt]
    client = serve_env.client(server.app, lifespan=False)
    headers = {"content-type": "application/json", "content-length": str((32 << 20) + 1)}
    for route, envelope in [("systemone", "detail"), ("decisions", "error")]:
        response = client.post(f"/v1/{route}", content=b"{}", headers=headers)
        assert response.status_code == 413
        assert envelope in response.json()


def test_openai_returns_all_400_answers_in_order(serve_env, scoring):
    server = serve_env.build_openai_server(AggConfig())
    questions = [
        {"type": "predicate", "name": str(i), "instructions": "Is it text?"} for i in range(400)
    ]
    scoring.return_value = [ReadResult([0.75, 0.25], 1)] * len(questions)
    response = serve_env.client(server.app).post(
        "/v1/decisions", json={"model": server.model, "input": "x", "questions": questions}
    )
    assert response.status_code == 200, response.text
    assert [a["name"] for a in response.json()["answers"]] == [q["name"] for q in questions]


@pytest.mark.parametrize("value", ["same", True])
def test_openai_rejects_duplicate_choice_values(serve_env, scoring, value):
    server = serve_env.build_openai_server(AggConfig())
    scoring.return_value = [ReadResult([0.5, 0.5], 1)]
    question = {
        "type": "choice",
        "instructions": "Pick one.",
        "choices": [{"value": value, "description": desc} for desc in ("first", "second")],
    }
    response = serve_env.client(server.app).post(
        "/v1/decisions", json={"model": server.model, "input": "x", "questions": [question]}
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error" and "distinct" in error["message"]
    scoring.assert_not_awaited()


@pytest.mark.parametrize(
    ("template_output", "message"),
    [([1, 2], "losslessly tokenizable"), ("Answer: <think>", "reasoning open")],
    ids=["token-ids-only", "open-reasoning"],
)
def test_unusable_answer_position_is_a_server_fault(
    serve_env, monkeypatch, caplog, template_output, message
):
    server = serve_env.build_openai_server(AggConfig())
    server.tokenizer.tokenizer.add_tokens(["yes", "no"])
    monkeypatch.setattr(chat, "async_apply_chat_template", AsyncMock(return_value=template_output))
    response = serve_env.client(server.app).post(
        "/v1/decisions",
        json={
            "model": server.model,
            "input": "x",
            "questions": [{"type": "predicate", "instructions": "Is it text?"}],
        },
    )
    assert response.status_code == 500
    error = response.json()["error"]
    assert error["type"] == "server_error" and error["message"] == "Decision scoring failed."
    assert message in caplog.text
    assert not server.generator.generate_calls


@pytest.mark.parametrize(
    "rows",
    [[], [ReadResult([1.0], 2)], [ReadResult([float("nan"), 1.0], 2)], [ReadResult([0.2, 0.3], 2)]],
)
def test_invalid_scorer_result_reports_server_fault(serve_env, scoring, rows):
    server = serve_env.build_openai_server(AggConfig())
    scoring.return_value = rows
    response = serve_env.client(server.app).post(
        "/v1/systemone",
        json={
            "model": server.model,
            "state": "x",
            "questions": {"q": {"type": "noul", "instructions": "x"}},
        },
    )
    assert response.status_code == 500
    assert response.json()["detail"] == "Decision scoring failed."


def test_excludes_other_wire_formats_and_unsupported_standard_features(serve_env, scoring):
    server = serve_env.build_openai_server(AggConfig())
    client = serve_env.client(server.app)
    state = {"model": server.model, "state": "x", "questions": {"q": {"type": "noul"}}}
    oa = {
        "model": server.model,
        "input": "x",
        "questions": [{"type": "predicate", "instructions": "True?"}],
    }
    for route, body, status, envelope in [
        ("systemone", oa, 422, "detail"),
        ("decisions", state, 400, "error"),
        ("systemone", {**state, "questions": {"q": {"type": "box"}}}, 422, "detail"),
        ("systemone", {k: v for k, v in state.items() if k != "model"}, 422, "detail"),
        ("systemone", {**state, "state": False}, 422, "detail"),
        (
            "decisions",
            {**oa, "questions": [{"type": "yes_no", "id": "q", "question": "True?"}]},
            400,
            "error",
        ),
        ("decisions", {**oa, "questions": [{**oa["questions"][0], "id": "q"}]}, 400, "error"),
        (
            "decisions",
            {**oa, "input": [{"role": "user", "content": [{"type": "input_json", "json": {}}]}]},
            400,
            "error",
        ),
        ("decisions", {**oa, "input": [{"role": "developer", "content": "Test"}]}, 400, "error"),
        ("decisions", {**oa, "input": [{"role": "system", "content": "Test"}]}, 400, "error"),
        ("decisions", {**oa, "kv_hints": {}}, 400, "error"),
        (
            "decisions",
            {**oa, "questions": [{"type": "predicate", "instructions": []}]},
            400,
            "error",
        ),
        ("decisions", {**oa, "prompt_cache_key": "key"}, 400, "error"),
        ("decisions", {**oa, "prompt_cache_options": {"mode": "explicit"}}, 400, "error"),
        ("decisions", {**oa, "questions": oa["questions"] * 401}, 400, "error"),
        (
            "decisions",
            {
                **oa,
                "questions": [
                    {
                        "type": "choice",
                        "instructions": "pick",
                        "choices": [{"value": str(i)} for i in range(256)],
                    }
                ],
            },
            400,
            "error",
        ),
        (
            "systemone",
            {
                **state,
                "questions": {
                    "q": {"type": "choice", "criteria": dict.fromkeys(str(i) for i in range(256))}
                },
            },
            422,
            "detail",
        ),
    ]:
        res = client.post(f"/v1/{route}", json=body)
        assert res.status_code == status, res.text
        assert envelope in res.json()
    for field in (
        "assets",
        "images",
        "audio",
        "videos",
        "instructions",
        "chat_template_kwargs",
        "joint",
        "priority",
        "request_id",
        "cache_salt",
    ):
        assert client.post("/v1/systemone", json={**state, field: None}).status_code == 422
    for field in (
        "joint",
        "cache_salt",
        "temperature",
        "return_prompt_token_ids",
    ):
        assert client.post("/v1/decisions", json={**oa, field: None}).status_code == 400
    for route, body in [("systemone", state), ("decisions", oa)]:
        malformed = client.post(
            f"/v1/{route}", content=b'{"questions":', headers={"content-type": "application/json"}
        )
        assert malformed.status_code == 400
        assert ("detail" if route == "systemone" else "error") in malformed.json()
        if route == "decisions":
            assert malformed.json()["error"]["param"] is None
        wire = json.dumps(body).encode()
        if route == "decisions":
            # OpenAI Decisions defines no request compression; System One's is tested separately.
            for coding, encoded in [
                ("gzip", gzip.compress(wire)),
                ("zstd", zstd.compress(wire)),
            ]:
                res = client.post(
                    f"/v1/{route}",
                    content=encoded,
                    headers={"content-type": "application/json", "content-encoding": coding},
                )
                assert res.status_code == 415, res.text
        res = client.post(
            f"/v1/{route}",
            files=[
                ("request", (None, wire, "application/json")),
                ("photo", ("photo.png", b"\x89PNG\r\n\x1a\n", "image/png")),
            ],
        )
        assert res.status_code == 415, res.text
        res = client.post(f"/v1/{route}", json=body, headers={"x-trtllm-msgpack": "1"})
        assert res.status_code == 415, res.text
    scoring.assert_not_awaited()

    scoring.return_value = [ReadResult([0.75, 0.25], 2)]
    recovered = client.post("/v1/systemone", json=state)
    assert recovered.status_code == 200, recovered.text
    assert recovered.json()["answers"]["q"] == {"type": "noul", "noul": 0.75}


def _nested(depth):
    value = "x"
    for _ in range(depth):
        value = [value]
    return value


def _chunks(mib: int) -> Iterator[bytes]:
    """``mib`` MiB of spaces in 1 MiB chunks, sent without a declared length."""
    for _ in range(mib):
        yield b" " * (1 << 20)


@pytest.mark.parametrize(
    "declared, chunks, refused",
    [
        (b"9", [], True),
        (b"0" * 4500 + b"9", [], True),
        (b"8", [b"abcdefgh"], False),
        (b"0" * 4500 + b"8", [b"abcdefgh"], False),
        (None, [b"abcd", b"efgh"], False),
        (None, [b"abcd", b"efghi"], True),
    ],
    ids=[
        "declared_over_unread",
        "zero_padded_over_unread",
        "declared_at_limit",
        "zero_padded_at_limit",
        "chunked_at_limit",
        "chunked_one_over",
    ],
)
def test_bounded_body_reader_refuses_over_its_limit(
    declared: bytes | None, chunks: list[bytes], refused: bool
) -> None:
    """The decision routes' own reader: a declared length is refused before any read."""
    messages = [
        {"type": "http.request", "body": chunk, "more_body": i < len(chunks) - 1}
        for i, chunk in enumerate(chunks)
    ]

    async def receive() -> dict:
        assert declared is None or not refused, "a body declared over the limit was read"
        return messages.pop(0)

    headers = [(b"content-length", declared)] if declared is not None else []
    request = Request({"type": "http", "method": "POST", "headers": headers}, receive)
    if refused:
        with pytest.raises(routes._DecisionBodyError) as error:
            asyncio.run(routes._read_bounded_body(request, 8))
        assert error.value.status == 413
    else:
        assert asyncio.run(routes._read_bounded_body(request, 8)) == b"abcdefgh"


def test_systemone_applies_typesafe_request_rules(serve_env, scoring, monkeypatch):
    # A server-wide body limit of 64 MiB + 1 B, so one rejected body below is over it too.
    monkeypatch.setenv("TRTLLM_MM_EMBEDS_MAX_BYTES", "1")
    server = serve_env.build_openai_server(AggConfig())
    client = serve_env.client(server.app)
    scoring.return_value = [ReadResult([0.75, 0.25], 1)]
    body = {"model": server.model, "state": "x", "questions": {"q": {"type": "noul"}}}
    wire = json.dumps(body).encode()

    def post(content, encoding=None):
        headers = {"content-type": "application/json"}
        if encoding is not None:
            headers["content-encoding"] = encoding
        return client.post("/v1/systemone", content=content, headers=headers)

    digits_308 = json.dumps(
        {
            "model": server.model,
            "state": [int("1" * 308)] * 4,
            "questions": {"q": {"type": "noul"}},
        }
    ).encode()
    accepted = [
        (wire, "identity"),
        (gzip.compress(wire), "gzip"),
        (gzip.compress(wire), "x-gzip"),
        (gzip.compress(wire[:9]) + gzip.compress(wire[9:]), "gzip"),
        (zstd.compress(wire), "zstd"),
        (zstd.compress(wire[:9]) + zstd.compress(wire[9:]), "zstd"),
        (json.dumps({**body, "state": _nested(64)}).encode(), None),
        (digits_308, None),
    ]
    for content, encoding in accepted:
        res = post(content, encoding)
        assert res.status_code == 200, (encoding, res.text)
        assert res.json()["answers"]["q"] == {"type": "noul", "noul": 0.75}
    assert scoring.await_count == len(accepted)

    spaces = b" " * (9 << 20)
    rejected = [
        (zstd.compress(gzip.compress(wire)), "zstd", 415),
        (gzip.compress(wire), "gzip, zstd", 415),
        (wire, "br", 415),
        (b" " * ((32 << 20) + 1), "br", 415),
        (b"not gzip", "gzip", 400),
        (gzip.compress(wire)[:-8], "gzip", 400),
        (zstd.compress(wire)[:-4], "zstd", 400),
        # A 16 MiB window exceeds the 8 MiB that System One allows.
        (zstd.compress(spaces, options={zstd.CompressionParameter.window_log: 24}), "zstd", 400),
        (gzip.compress(spaces * 4 + wire), "gzip", 413),
        (b" " * ((32 << 20) + 1), None, 413),
        (b" " * ((64 << 20) + 2), None, 413),
        (b"\xef\xbb\xbf" + wire, None, 400),
        (wire.replace(b'"x"', b"NaN"), None, 400),
        (wire.replace(b'"x"', b"1e400"), None, 400),
        (wire.replace(b'"x"', b'"\\ud800"'), None, 400),
        (wire.replace(b'"x"', b'"\xff"'), None, 400),
        (json.dumps({**body, "state": _nested(65)}).encode(), None, 400),
    ]
    for content, encoding, status in rejected:
        res = post(content, encoding)
        assert res.status_code == status, (encoding, content[:32], res.text)
        assert isinstance(res.json()["detail"], str)
    # A declared length over 32 MiB is refused unread: the valid body sent is never parsed.
    headers = {"content-type": "application/json", "content-length": str((32 << 20) + 1)}
    res = client.post("/v1/systemone", content=wire, headers=headers)
    assert res.status_code == 413 and "32 MiB" in res.json()["detail"]
    # A body over 32 MiB sent in chunks, without a declared length, is counted.
    res = client.post(
        "/v1/systemone", content=_chunks(33), headers={"content-type": "application/json"}
    )
    assert res.status_code == 413 and "32 MiB" in res.json()["detail"]
    assert scoring.await_count == len(accepted)


def test_context_and_model_errors_keep_protocol_shape(serve_env, scoring):
    server = serve_env.build_openai_server(AggConfig())
    client = serve_env.client(server.app)
    state = {"model": "unserved", "state": "text", "questions": {"q": {"type": "noul"}}}
    res = client.post("/v1/systemone", json=state)
    assert res.status_code == 404 and "detail" in res.json()
    oa = {
        "model": "unserved",
        "input": "",
        "questions": [{"type": "predicate", "instructions": "True?"}],
    }
    res = client.post("/v1/decisions", json=oa)
    assert res.status_code == 404 and res.json()["error"]["code"] == "model_not_found"
    assert res.headers["x-request-id"]
    too_long = DecisionRequestError(context_length_exceeded_message(8, 9), context_length=True)
    too_long.index = 0
    scoring.side_effect = too_long
    res = client.post("/v1/decisions", json={**oa, "model": server.model})
    assert res.status_code == 400
    error = res.json()["error"]
    assert (error["code"], error["param"]) == ("context_length_exceeded", "questions.0")
    assert error["message"] == str(too_long)
    res = client.post("/v1/systemone", json={**state, "model": server.model})
    assert res.status_code == 400
    assert res.json()["detail"] == {
        "code": "max_tokens_exceeded",
        "message": f"Question 'q': {too_long}",
    }
    scoring.side_effect = QueueFullError("full")
    res = client.post("/v1/systemone", json={**state, "model": server.model})
    assert res.status_code == 529 and res.json()["detail"] == "full"
    res = client.post("/v1/decisions", json={**oa, "model": server.model})
    assert res.status_code == 429 and res.json()["error"]["type"] == "rate_limit_error"
    scoring.side_effect = ValueError("unsupported decision checkpoint configuration")
    for route, body in [("systemone", state), ("decisions", oa)]:
        res = client.post(f"/v1/{route}", json={**body, "model": server.model})
        assert res.status_code == 500 and "checkpoint" not in res.text
    scoring.side_effect = DecisionControlTokenError(
        "the model opened a control token ('<think>') at the answer position"
    )
    for route, body in [("systemone", state), ("decisions", oa)]:
        res = client.post(f"/v1/{route}", json={**body, "model": server.model})
        assert res.status_code == 500
        assert res.headers.get("x-should-retry") == "false"
        assert "<think>" in res.text


@pytest.mark.asyncio
async def test_disconnect_aborts_only_pending_generation(serve_env, monkeypatch):
    server = serve_env.build_openai_server(AggConfig())
    tokenizer = server.tokenizer.tokenizer
    tokenizer.add_tokens(["yes", "no"])
    generator = server.generator
    generator.script(ScriptedOutput(), ScriptedOutput(steps=(), hold_after_steps=True))
    generate = generator.generate_async
    incoming = asyncio.Queue()

    def submit(*args):
        request = generate(*args)
        request.outputs[0].generation_logits = torch.zeros(1, len(tokenizer))
        request.abort = Mock(wraps=request.abort)
        if len(generator.generate_calls) == 2:
            incoming.put_nowait({"type": "http.disconnect"})
        return request

    monkeypatch.setattr(generator, "generate_async", submit)
    body = {
        "model": server.model,
        "input": "x",
        "questions": [{"type": "predicate", "instructions": "Is it text?"}] * 2,
    }
    incoming.put_nowait({"type": "http.request", "body": json.dumps(body).encode()})
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/decisions",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    send = AsyncMock()
    await asyncio.wait_for(server.app(scope, incoming.get, send), timeout=5)
    assert send.await_args_list[0].args[0]["status"] == 499
    completed, pending = generator.generate_calls
    completed.result.abort.assert_not_called()
    pending.result.abort.assert_called_once_with()


def test_systemone_validation_errors_are_bounded_and_truncated(serve_env, scoring):
    server = serve_env.build_openai_server(AggConfig())
    client = serve_env.client(server.app)

    # 64 KiB question key + 255 non-text criteria -> exactly 20 truncated items.
    long_key = "k" * 65536
    bad_criteria = {f"c{i}": 123 for i in range(255)}
    res = client.post(
        "/v1/systemone",
        json={
            "model": server.model,
            "state": "x",
            "questions": {long_key: {"type": "choice", "criteria": bad_criteria}},
        },
    )
    assert res.status_code == 422
    detail = res.json()["detail"]
    assert isinstance(detail, list) and len(detail) == 20
    for item in detail:
        assert all(not isinstance(part, str) or len(part) <= 200 for part in item["loc"])
        assert item["loc"][2].endswith("…")
        assert len(item["msg"]) <= 300

    # 1,000,000 criteria -> single too_long error from before-validator (no per-entry blowup).
    huge_criteria = {str(i): None for i in range(1_000_000)}
    res = client.post(
        "/v1/systemone",
        content=json.dumps(
            {
                "model": server.model,
                "state": "x",
                "questions": {"q": {"type": "choice", "criteria": huge_criteria}},
            }
        ).encode(),
        headers={"content-type": "application/json"},
    )
    assert res.status_code == 422
    detail = res.json()["detail"]
    assert len(detail) == 1
    assert detail[0]["type"] == "too_long"

    # 50 unknown-type questions (within 400 cap) -> stopped at 20 errors.
    many_bad = {f"q{i}": {"type": "unknown"} for i in range(50)}
    res = client.post(
        "/v1/systemone",
        json={"model": server.model, "state": "x", "questions": many_bad},
    )
    assert res.status_code == 422
    assert len(res.json()["detail"]) == 20

    # Over 400 questions (401 and 100,000) -> single too_long error before per-question traversal.
    for count in (401, 100_000):
        too_many = {f"q{i}": {"type": "noul"} for i in range(count)}
        res = client.post(
            "/v1/systemone",
            content=json.dumps(
                {"model": server.model, "state": "x", "questions": too_many}
            ).encode(),
            headers={"content-type": "application/json"},
        )
        assert res.status_code == 422
        assert res.json()["detail"] == [
            {
                "loc": ["body", "questions"],
                "msg": f"Dictionary should have at most 400 items after validation, not {count}",
                "type": "too_long",
            }
        ]
    scoring.assert_not_awaited()

    # Exactly 400 questions are accepted.
    scoring.return_value = [ReadResult([0.75, 0.25], 1)] * 400
    ok_400 = {f"q{i}": {"type": "noul"} for i in range(400)}
    res = client.post(
        "/v1/systemone",
        json={"model": server.model, "state": "x", "questions": ok_400},
    )
    assert res.status_code == 200, res.text
    assert len(res.json()["answers"]) == 400


def test_systemone_prevalidated_request_reaches_handler_unchanged(serve_env, monkeypatch, scoring):
    from tensorrt_llm.serve.decision import systemone

    server = serve_env.build_openai_server(AggConfig())
    scoring.return_value = [ReadResult([0.8, 0.2], 2)]
    built = []
    orig_decode_validate = systemone.decode_and_validate_body

    def spy_decode_validate(data, encodings):
        raw, req = orig_decode_validate(data, encodings)
        built.append(req)
        return raw, req

    monkeypatch.setattr(systemone, "decode_and_validate_body", spy_decode_validate)
    seen_questions = []
    orig_read_question = systemone.read_question

    def spy_read_question(q):
        seen_questions.append(q)
        return orig_read_question(q)

    monkeypatch.setattr(systemone, "read_question", spy_read_question)
    res = serve_env.client(server.app).post(
        "/v1/systemone",
        json={"model": server.model, "state": [1, 2, 3], "questions": {"q": {"type": "noul"}}},
    )
    assert res.status_code == 200, res.text
    assert len(built) == 1
    assert seen_questions[0] is built[0].questions["q"]


def test_systemone_large_int_and_json_error_messages(serve_env, scoring):
    server = serve_env.build_openai_server(AggConfig())
    client = serve_env.client(server.app)

    # Overflowing integer (>= 309 digits) is still rejected as non-finite.
    huge_int_body = (
        f'{{"model": "{server.model}", "state": [{10**400}], "questions": {{"q": {{"type": "noul"}}}}}}'
    ).encode()
    res = client.post(
        "/v1/systemone", content=huge_int_body, headers={"content-type": "application/json"}
    )
    assert res.status_code == 400 and "finite" in res.json()["detail"]

    # Truncated JSON reports the decoder's syntax reason rather than a generic BOM/UTF-8 message.
    res = client.post(
        "/v1/systemone", content=b'{"questions":', headers={"content-type": "application/json"}
    )
    assert res.status_code == 400 and "byte order mark" not in res.json()["detail"]
    scoring.assert_not_awaited()


def test_openai_validation_error_picks_specific_union_branch(serve_env, scoring):
    server = serve_env.build_openai_server(AggConfig())
    client = serve_env.client(server.app)
    res = client.post(
        "/v1/decisions",
        json={
            "model": server.model,
            "input": [{"role": "system", "content": "Test"}],
            "questions": [{"type": "predicate", "instructions": "True?"}],
        },
    )
    assert res.status_code == 400
    err = res.json()["error"]
    assert "user" in err["message"]
    assert err["param"] == "input.0.role"
    scoring.assert_not_awaited()


def test_decision_route_records_metrics_and_errors(serve_env, monkeypatch):
    server = serve_env.build_openai_server(AggConfig())
    tokenizer = server.tokenizer.tokenizer
    tokenizer.add_tokens(["yes", "no", "Yes", "No"])
    metrics_mock = Mock()
    server.metrics_collector = metrics_mock
    server.app.state._decision_metrics_collector = metrics_mock
    extract_mock = AsyncMock()
    monkeypatch.setattr(server, "_extract_metrics", extract_mock)

    logits = torch.full((1, len(tokenizer)), -10.0)
    logits[0, tokenizer.convert_tokens_to_ids("Yes")] = 5.0
    logits[0, tokenizer.convert_tokens_to_ids("No")] = 1.0
    server.generator.script(ScriptedOutput())
    orig_generate = server.generator.generate_async

    def scripted_generate(*args):
        req = orig_generate(*args)
        req.outputs[0].generation_logits = logits
        return req

    monkeypatch.setattr(server.generator, "generate_async", scripted_generate)
    client = serve_env.client(server.app)

    ok = client.post(
        "/v1/decisions",
        json={
            "model": server.model,
            "input": "x",
            "questions": [{"type": "predicate", "instructions": "True?"}],
        },
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()["answers"][0]["probability"] > 0.9
    extract_mock.assert_awaited_once()
    metrics_mock.log_request_error.assert_not_called()

    bad = client.post("/v1/decisions", json={"model": server.model, "input": "x", "questions": []})
    assert bad.status_code == 400
    metrics_mock.log_request_error.assert_called_once_with(http_code=400)


def test_openai_enforces_body_cap_and_validates_off_event_loop(serve_env, monkeypatch, scoring):
    import threading

    from tensorrt_llm.serve.decision import openai as openai_decision

    # A server-wide body limit of 64 MiB + 1 B, so the second oversized body is over it too.
    monkeypatch.setenv("TRTLLM_MM_EMBEDS_MAX_BYTES", "1")
    server = serve_env.build_openai_server(AggConfig())
    client = serve_env.client(server.app)

    # Oversized body (> 32 MiB) returns 413 in OpenAI error envelope with x-request-id.
    for size in ((32 << 20) + 1, (64 << 20) + 2):
        oversized = client.post(
            "/v1/decisions",
            content=b" " * size,
            headers={"content-type": "application/json"},
        )
        assert oversized.status_code == 413
        assert oversized.headers["x-request-id"]
        err = oversized.json()["error"]
        assert err["type"] == "invalid_request_error" and "32 MiB" in err["message"]

    # A declared length over 32 MiB is refused unread: the short body sent is never parsed.
    declared = client.post(
        "/v1/decisions",
        content=b"{}",
        headers={"content-type": "application/json", "content-length": str((32 << 20) + 1)},
    )
    assert declared.status_code == 413
    assert "32 MiB" in declared.json()["error"]["message"]
    # A body over 32 MiB sent in chunks, without a declared length, is counted.
    chunked = client.post(
        "/v1/decisions", content=_chunks(33), headers={"content-type": "application/json"}
    )
    assert chunked.status_code == 413
    assert "32 MiB" in chunked.json()["error"]["message"]

    # Unsupported encoding with oversized body is rejected with 415 before streaming.
    bad_encoding = client.post(
        "/v1/decisions",
        content=b" " * ((32 << 20) + 1),
        headers={"content-type": "application/json", "content-encoding": "gzip"},
    )
    assert bad_encoding.status_code == 415

    # Huge question list fails fast with 400 at the questions boundary.
    too_many = client.post(
        "/v1/decisions",
        content=json.dumps(
            {"model": server.model, "input": "x", "questions": [{}] * 100_000}
        ).encode(),
        headers={"content-type": "application/json"},
    )
    assert too_many.status_code == 400
    assert too_many.json()["error"]["param"] == "questions"

    # Many invalid instruction parts fail fast (single error, no per-item blowup).
    bad_parts = client.post(
        "/v1/decisions",
        content=json.dumps(
            {
                "model": server.model,
                "input": "x",
                "questions": [{"type": "predicate", "instructions": [{}] * 16384}] * 4,
            }
        ).encode(),
        headers={"content-type": "application/json"},
    )
    assert bad_parts.status_code == 400
    assert bad_parts.json()["error"]["param"]

    # Over 1,000 unknown keys collapse to a summary count without echoing all keys.
    many_extra = {f"extra_{i}": 1 for i in range(1200)}
    too_many_errors = client.post(
        "/v1/decisions",
        json={
            "model": server.model,
            "input": "x",
            "questions": [{"type": "predicate", "instructions": "True?"}],
            **many_extra,
        },
    )
    assert too_many_errors.status_code == 400
    many_err = too_many_errors.json()["error"]
    assert "validation errors" in many_err["message"]
    assert many_err["param"] is None

    # A very long unknown key is truncated in param, and a top-level key named "body" is preserved.
    body_key_res = client.post(
        "/v1/decisions",
        json={
            "model": server.model,
            "input": "x",
            "questions": [{"type": "predicate", "instructions": "True?"}],
            "body": 1,
        },
    )
    assert body_key_res.status_code == 400
    assert body_key_res.json()["error"]["param"] == "body"

    long_extra_key = "x" * 500
    long_param_res = client.post(
        "/v1/decisions",
        json={
            "model": server.model,
            "input": "x",
            "questions": [{"type": "predicate", "instructions": "True?"}],
            long_extra_key: 1,
        },
    )
    assert long_param_res.status_code == 400
    long_param = long_param_res.json()["error"]["param"]
    assert long_param is not None and len(long_param) <= 200 and long_param.endswith("…")
    scoring.assert_not_awaited()

    # Valid body decodes and validates off the event loop and reaches the handler unchanged.
    scoring.return_value = [ReadResult([0.8, 0.2], 2)]
    built = []
    decode_threads = []
    orig_decode_validate = openai_decision.decode_and_validate_body

    def spy_decode_validate(data):
        decode_threads.append(threading.current_thread())
        raw, req = orig_decode_validate(data)
        built.append(req)
        return raw, req

    monkeypatch.setattr(openai_decision, "decode_and_validate_body", spy_decode_validate)
    seen_questions = []
    handler_threads = []
    orig_read_question = openai_decision.read_question

    def spy_read_question(q):
        handler_threads.append(threading.current_thread())
        seen_questions.append(q)
        return orig_read_question(q)

    monkeypatch.setattr(openai_decision, "read_question", spy_read_question)

    res = client.post(
        "/v1/decisions",
        json={
            "model": server.model,
            "input": "x",
            "questions": [{"type": "predicate", "instructions": "True?"}],
        },
    )
    assert res.status_code == 200, res.text
    assert len(built) == 1
    assert decode_threads[0] is not handler_threads[0]
    assert seen_questions[0] is built[0].questions[0]


def test_mount_decision_endpoints_isolates_unexpected_startup_errors(serve_env, monkeypatch):
    monkeypatch.setattr(
        routes, "decision_reader", Mock(side_effect=ZeroDivisionError("broken template"))
    )
    server = serve_env.build_openai_server(AggConfig())
    paths = {path for path, _ in effective_routes(server.app)}
    assert "/v1/chat/completions" in paths
    assert "/v1/systemone" not in paths
    assert "/v1/decisions" not in paths
