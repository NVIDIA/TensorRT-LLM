# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from test_common.serve.app_factory import AggConfig

from tensorrt_llm.executor.utils import RequestError, context_length_exceeded_message
from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.serve.decision import scoring
from tensorrt_llm.serve.decision.scoring import DecisionReader, ReadQuestion, _distribution
from tensorrt_llm.serve.encode_batcher import InputTooLongError
from tensorrt_llm.serve.render import chat
from tensorrt_llm.serve.render.decisions import (
    RenderedDecision,
    _pplx_body,
    _read_labels,
    render_decisions,
)
from tensorrt_llm.serve.render.resources import RenderResources

pytestmark = pytest.mark.cpu_only


def test_selected_logits_include_candidates_below_top_k():
    logits = torch.tensor([50.0, -3.0, 0.0, -2.0])
    assert _distribution(logits, [3, 1], 2) == pytest.approx([0.62245933, 0.37754067])
    assert _distribution(logits, [1, 3], 1e-250) == [0, 1]
    with pytest.raises(RuntimeError, match="non-finite"):
        _distribution(torch.tensor([0.0, torch.nan]), [0, 1], 1)


def test_pplx_noul_uses_checkpoint_order_and_json_encoding():
    question = ReadQuestion("noul", {"q": ["α", "β"]}, ["yes", "no"], [None, None])
    body, indices = _pplx_body({"a": 1}, question, ["A", "B"])
    assert indices == [1, 0]
    assert body == (
        'State:\n{"a": 1}\n\nQuestion:\n{"q": ["α", "β"]}\n\nOptions:\n'
        "A: No / false\nB: Yes / true\n\nReturn only the letter code of the best option."
    )


def test_pplx_options_without_descriptions_show_only_their_names():
    choice = ReadQuestion("choice", "Pick.", ['"refund"', "true"], ["", "Send money back"])
    body, indices = _pplx_body("x", choice, ["A", "B", "C"])
    assert indices == [0, 1]
    assert 'Options:\nA: "refund"\nB: true: Send money back\n\n' in body
    noul = ReadQuestion("noul", "True?", ["yes", "no"], ["", ""])
    assert "A: No / false\nB: Yes / true\n" in _pplx_body("x", noul, ["A", "B"])[0]


def _write_decision_checkpoint(model_dir, temperature=1.5):
    codes = [f"C{i}" for i in range(255)]
    config = {
        "attention_mode": "noncausal_full_attention",
        "pooling": "last",
        "codes": codes,
        "token_ids": list(range(255)),
        "temperature": temperature,
    }
    (model_dir / "decision_config.json").write_text(json.dumps(config))
    (model_dir / "readout.safetensors").write_bytes(b"")
    return config


def test_decision_reader_matches_the_loaded_model(serve_env, monkeypatch):
    generation = serve_env.build_openai_server(AggConfig())
    assert scoring.decision_reader(generation) == DecisionReader()
    generation.generator.args.max_seq_len = 64
    for cp_size, expected_limit in ((1, 64), (2, 128)):
        generation.generator.args.context_parallel_size = cp_size
        assert scoring.decision_reader(generation) == DecisionReader(max_context=expected_limit)
    assert (
        scoring.decision_reader(serve_env.build_openai_server(AggConfig(model_type="gpt_oss")))
        is None
    )

    embedding = serve_env.build_openai_server(AggConfig(role=ServerRole.EMBEDDING))
    assert scoring.decision_reader(embedding) is None
    model_dir = serve_env.tmp_dir / "model-llama"
    config = _write_decision_checkpoint(model_dir)
    embedding.generator._encoder_executor.pretrained_config = SimpleNamespace(
        architectures=["PplxDeciderForDecision"]
    )
    assert scoring.decision_reader(embedding) == DecisionReader(pplx=config)

    warning = Mock()
    monkeypatch.setattr(scoring.logger, "warning", warning)
    # The same checkpoint on the generation service has no decision head to read.
    assert scoring.decision_reader(generation) is None
    _write_decision_checkpoint(model_dir, temperature=0)
    assert scoring.decision_reader(embedding) is None
    first, second = (call.args[0] for call in warning.call_args_list)
    assert "trtllm-serve embeddings" in first
    assert "unsupported decision checkpoint configuration" in second


@pytest.mark.asyncio
async def test_user_text_cannot_insert_model_control_tokens(serve_env):
    server = serve_env.build_openai_server(AggConfig())
    tokenizer = server.tokenizer.tokenizer
    controls = ["<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|im_end|>", "<think>"]
    controls += ["<｜User｜>", "[INST]"]
    markup = ["<tool_call>"]
    plain = "mug < 5 > 3"
    tokenizer.add_tokens(controls, special_tokens=True)
    tokenizer.add_tokens(["yes", "no", plain, "\\", *markup])
    controls += markup
    state = " ".join([plain, *controls])
    questions = [
        ReadQuestion("noul", text, ["yes", "no"], [None, None]) for text in ("<think>", r"<\think>")
    ]
    rows = [
        row
        async for row in render_decisions(
            RenderResources.from_server(server), state, questions, None
        )
    ]
    first, second = rows
    assert first.token_ids != second.token_ids
    for row in rows:
        assert tokenizer.convert_tokens_to_ids(plain) in row.token_ids
        assert set(row.token_ids).isdisjoint(tokenizer.convert_tokens_to_ids(controls))


class MergingTokenizer:
    def get_added_vocab(self):
        return {}

    def encode(self, text, add_special_tokens=False):
        return {"p": [1], "pa": [1, 2], "pb": [3], "pc": [1, 2]}[text]


def test_labels_must_extend_the_actual_prompt_and_remain_distinct():
    assert _read_labels(MergingTokenizer(), "p", ["a"]) == ([1], [2])
    with pytest.raises(ValueError, match="distinct"):
        _read_labels(MergingTokenizer(), "p", ["a", "b"])
    with pytest.raises(ValueError, match="distinct"):
        _read_labels(MergingTokenizer(), "p", ["a", "c"])


@pytest.mark.asyncio
async def test_ready_questions_reach_backend_before_earlier_reads_finish(monkeypatch):
    server = SimpleNamespace()
    release = [asyncio.Event() for _ in range(3)]
    started = [asyncio.Event() for _ in release]
    finished = []

    async def render(*args):
        for i in range(len(release)):
            if i:
                await started[i - 1].wait()
            yield RenderedDecision([i], [1], None)

    async def read(server, row):
        i = row.token_ids[0]
        started[i].set()
        await release[i].wait()
        finished.append(i)
        if i:
            release[i - 1].set()
        return scoring.ReadResult([1.0], input_tokens=i)

    monkeypatch.setattr(scoring, "render_decisions", render)
    monkeypatch.setattr(scoring, "_generate_read", read)
    release[-1].set()
    results = await asyncio.wait_for(
        scoring.score_decision_questions(server, DecisionReader(), state="shared", questions=[]),
        timeout=5,
    )
    assert finished == [2, 1, 0]
    assert [r.input_tokens for r in results] == [0, 1, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize("configured_context", [4, None])
async def test_first_oversize_prompt_stops_rendering_later_questions(
    monkeypatch, configured_context
):
    reader = DecisionReader(max_context=configured_context and configured_context * 2)
    server = SimpleNamespace()
    rendered = []
    submitted = []

    async def render(*args):
        for i in range(200):
            rendered.append(i)
            yield RenderedDecision(list(range(8)), [1], None)

    async def read(server, row, *args):
        submitted.append(row)
        raise ValueError("maximum context length")

    monkeypatch.setattr(scoring, "render_decisions", render)
    monkeypatch.setattr(scoring, "_generate_read", read)
    with pytest.raises(ValueError, match="maximum context length") as raised:
        await scoring.score_decision_questions(server, reader, state="shared", questions=[])
    assert isinstance(raised.value, scoring.DecisionRequestError) == bool(configured_context)
    assert rendered == [0]
    assert len(submitted) == int(configured_context is None)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["render", "read"])
async def test_failure_stops_rendering_and_cancels_submitted_reads(monkeypatch, failure):
    server = SimpleNamespace()
    rendering = asyncio.Event()
    renderer_closed = asyncio.Event()
    read_cancelled = asyncio.Event()

    async def render(*args):
        try:
            yield RenderedDecision([0], [1], None)
            yield RenderedDecision([1], [1], None)
            rendering.set()
            if failure == "render":
                raise ValueError("invalid question")
            await asyncio.Future()
        finally:
            renderer_closed.set()

    async def read(server, row):
        if row.token_ids == [1]:
            await rendering.wait()
            raise ValueError("invalid question")
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            read_cancelled.set()
            raise

    monkeypatch.setattr(scoring, "render_decisions", render)
    monkeypatch.setattr(scoring, "_generate_read", read)
    with pytest.raises(ValueError, match="invalid question"):
        await asyncio.wait_for(
            scoring.score_decision_questions(
                server, DecisionReader(max_context=128), state="shared", questions=[]
            ),
            timeout=5,
        )
    assert renderer_closed.is_set()
    assert read_cancelled.is_set()


@pytest.mark.asyncio
async def test_trimming_chat_template_ignores_user_think_marker(serve_env, monkeypatch):
    server = serve_env.build_openai_server(AggConfig())
    server.tokenizer.tokenizer.add_tokens(["yes", "no"])

    async def trimmed_template(*, conversation, **_kwargs):
        return f"USER: {conversation[-1]['content'].strip()}\nASSISTANT: "

    monkeypatch.setattr(chat, "async_apply_chat_template", trimmed_template)
    questions = [ReadQuestion("noul", "Is it a tag?", ["yes", "no"], [None, None])]
    rows = [
        row
        async for row in render_decisions(
            RenderResources.from_server(server), "\n<think>", questions, None
        )
    ]
    assert len(rows) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backend", "exc", "is_request_error"),
    [
        ("generate", RequestError(context_length_exceeded_message(8, 9)), True),
        ("generate", RequestError("executor fault"), False),
        ("pplx", InputTooLongError(context_length_exceeded_message(8, 9)), True),
    ],
    ids=["generate-context-limit", "generate-fault", "pplx-input-too-long"],
)
async def test_backend_context_errors_map_to_question_index(
    monkeypatch, backend, exc, is_request_error
):
    config = {"codes": ["A", "B"], "token_ids": [1, 2], "temperature": 1.0}
    reader = DecisionReader(pplx=config) if backend == "pplx" else DecisionReader()
    server = SimpleNamespace(encode_batcher=SimpleNamespace(submit=AsyncMock(side_effect=exc)))

    async def render(*args):
        yield RenderedDecision([0], [1, 2], [0, 1] if backend == "pplx" else None)
        yield RenderedDecision([1], [1, 2], [0, 1] if backend == "pplx" else None)

    async def generate_read(_server, row):
        if row.token_ids == [1]:
            raise exc
        return scoring.ReadResult([0.5, 0.5], input_tokens=1)

    if backend == "pplx":
        server.encode_batcher.submit.side_effect = [
            SimpleNamespace(logits=torch.tensor([0.0, 0.0])),
            exc,
        ]
    else:
        monkeypatch.setattr(scoring, "_generate_read", generate_read)
    monkeypatch.setattr(scoring, "render_decisions", render)

    with pytest.raises(Exception) as raised:
        await scoring.score_decision_questions(server, reader, state="shared", questions=[])
    assert isinstance(raised.value, scoring.DecisionRequestError) is is_request_error
    if is_request_error:
        assert isinstance(raised.value, scoring.DecisionRequestError)
        assert raised.value.context_length is True
        assert raised.value.index == 1
    else:
        assert raised.value is exc
