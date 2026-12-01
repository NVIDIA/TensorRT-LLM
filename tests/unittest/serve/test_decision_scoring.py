# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace

import pytest
import torch
from test_common.serve.app_factory import AggConfig

from tensorrt_llm.serve.decision import scoring
from tensorrt_llm.serve.decision.scoring import ReadQuestion, _distribution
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


@pytest.mark.asyncio
async def test_user_text_cannot_insert_model_control_tokens(serve_env):
    server = serve_env.build_openai_server(AggConfig())
    tokenizer = server.tokenizer.tokenizer
    controls = ["<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|im_end|>", "<think>"]
    plain = "mug < 5 > 3"
    tokenizer.add_tokens(controls, special_tokens=True)
    tokenizer.add_tokens(["yes", "no", plain, "\\"])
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
    args = SimpleNamespace(max_batch_size=2, max_seq_len=None)
    server = SimpleNamespace(
        generator=SimpleNamespace(_hf_model_dir=None, args=args), encode_batcher=None
    )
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
        scoring.score_decision_questions(server, state="shared", questions=[]), timeout=5
    )
    assert finished == [2, 1, 0]
    assert [r.input_tokens for r in results] == [0, 1, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize("configured_context", [4, None])
async def test_first_oversize_prompt_stops_rendering_later_questions(
    monkeypatch, configured_context
):
    args = SimpleNamespace(
        max_batch_size=16, max_seq_len=configured_context, context_parallel_size=2
    )
    server = SimpleNamespace(
        generator=SimpleNamespace(_hf_model_dir=None, args=args), encode_batcher=None
    )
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
    with pytest.raises(ValueError, match="maximum context length"):
        await scoring.score_decision_questions(server, state="shared", questions=[])
    assert rendered == [0]
    assert len(submitted) == int(configured_context is None)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["render", "read"])
async def test_failure_stops_rendering_and_cancels_submitted_reads(monkeypatch, failure):
    args = SimpleNamespace(max_seq_len=128, context_parallel_size=1)
    server = SimpleNamespace(
        generator=SimpleNamespace(_hf_model_dir=None, args=args), encode_batcher=None
    )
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
            scoring.score_decision_questions(server, state="shared", questions=[]), timeout=5
        )
    assert renderer_closed.is_set()
    assert read_cancelled.is_set()
