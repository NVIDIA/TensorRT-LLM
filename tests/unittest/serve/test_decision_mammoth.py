# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import torch
from test_common.serve.app_factory import AggConfig

from tensorrt_llm.serve.decision import routes as decision_routes
from tensorrt_llm.serve.decision import scoring
from tensorrt_llm.serve.decision.scoring import MammothReadout, ReadQuestion
from tensorrt_llm.serve.render.decisions import DecisionRequestError, RenderedDecision
from tensorrt_llm.serve.render.mammoth_decision import (
    MAMMOTH_MAX_SEQ_LEN,
    MAMMOTH_SLOT_LABELS,
    load_mammoth_decision_config,
    mammoth_question_suffix,
    mammoth_state_block,
    mammoth_temperature,
    render_mammoth_decisions,
    verify_mammoth_slots,
)
from tensorrt_llm.serve.render.resources import RenderResources

pytestmark = pytest.mark.cpu_only


def _write_mammoth_checkpoint(
    model_dir: Path,
    *,
    overrides: dict[str, Any] | None = None,
    readout: dict[str, Any] | None = None,
    calibration: dict[str, Any] | None = None,
) -> None:
    config = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "modeling_overrides": overrides
        if overrides is not None
        else {
            "attention": {
                "full_attention": "block_bidirectional",
                "linear_attention": "causal",
            },
            "readout": "slot_lm",
            "head_dim": 256,
            "n_slots": 256,
        },
    }
    (model_dir / "config.json").write_text(json.dumps(config))
    if readout is not None:
        (model_dir / "readout.json").write_text(json.dumps(readout))
    if calibration is not None:
        (model_dir / "calibration.json").write_text(json.dumps(calibration))


class _MammothTokenizer:
    """Deterministic single-token slot tokenizer matching Qwen3.5 chat framing."""

    def __init__(
        self,
        *,
        split_two_letter: bool = False,
        strip_no_think: bool = False,
    ) -> None:
        self.vocab_size = 4096
        self._id_to_str: dict[int, str] = {}
        self._str_to_id: dict[str, int] = {}
        self._next_id = 100
        self._split_two_letter = split_two_letter
        self._strip_no_think = strip_no_think
        self.encode_calls: list[str] = []
        for idx, label in enumerate(MAMMOTH_SLOT_LABELS):
            if split_two_letter and len(label) == 2:
                continue
            tid = 10 + idx
            self._str_to_id[label] = tid
            self._id_to_str[tid] = label

    def get_added_vocab(self) -> dict[str, int]:
        return {"<|im_start|>": 1, "<|im_end|>": 2}

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
        **kwargs: Any,
    ) -> str | list[int]:
        del kwargs
        parts: list[str] = []
        for msg in messages:
            content = msg["content"]
            if self._strip_no_think:
                content = content.replace("/no_think", "")
            parts.append(f"<|im_start|>{msg['role']}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            if enable_thinking is False:
                parts.append("<think>\n\n</think>\n\n")
        text = "".join(parts)
        return self.encode(text, add_special_tokens=False) if tokenize else text

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        self.encode_calls.append(text)
        if text in self._str_to_id:
            return [self._str_to_id[text]]
        if self._split_two_letter and len(text) == 2 and text[0] in self._str_to_id:
            return [self._str_to_id[text[0]], self._str_to_id[text[1]]]
        # Split on characters so prefix boundaries match cleanly.
        ids: list[int] = []
        for ch in text:
            if ch not in self._str_to_id:
                tid = self._next_id
                self._next_id += 1
                self._str_to_id[ch] = tid
                self._id_to_str[tid] = ch
            ids.append(self._str_to_id[ch])
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self._id_to_str.get(int(i), "") for i in ids)

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self._id_to_str.get(int(tid), "")


def test_load_mammoth_decision_config_valid_and_errors(tmp_path: Path) -> None:
    assert load_mammoth_decision_config(tmp_path) is None

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    assert load_mammoth_decision_config(tmp_path) is None

    _write_mammoth_checkpoint(
        tmp_path,
        readout={"readout": "slot_lm", "head_dim": 256, "n_slots": 256},
        calibration={"temperatures": {"choice": 1.25, "choice:3": 1.5}},
    )
    cfg = load_mammoth_decision_config(tmp_path)
    assert cfg is not None
    assert cfg["attention"] == "block_bidirectional"
    assert cfg["readout"] == "slot_lm"
    assert cfg["n_slots"] == 256
    assert cfg["max_seq_len"] == MAMMOTH_MAX_SEQ_LEN
    assert mammoth_temperature(cfg["temperatures"], "choice", 3) == 1.5
    assert mammoth_temperature(cfg["temperatures"], "choice", 2) == 1.25
    assert mammoth_temperature(cfg["temperatures"], "noul", 2) == 1.0

    # Unsupported learned head readout must fail loudly.
    _write_mammoth_checkpoint(
        tmp_path,
        overrides={
            "attention": {"full_attention": "block_bidirectional", "linear_attention": "causal"},
            "readout": "head",
            "n_slots": 256,
        },
    )
    with pytest.raises(ValueError, match="only 'slot_lm' is supported"):
        load_mammoth_decision_config(tmp_path)

    # Conflicting readout.json attention must fail loudly.
    _write_mammoth_checkpoint(tmp_path, readout={"attention": "causal", "readout": "slot_lm"})
    with pytest.raises(ValueError, match="conflicts"):
        load_mammoth_decision_config(tmp_path)

    # Invalid temperature must fail loudly.
    _write_mammoth_checkpoint(
        tmp_path,
        readout={"readout": "slot_lm"},
        calibration={"temperatures": {"noul": 0.0}},
    )
    with pytest.raises(ValueError, match="finite and positive"):
        load_mammoth_decision_config(tmp_path)


def test_verify_mammoth_slots_full_and_fallback() -> None:
    full_tok = _MammothTokenizer()
    slot_ids = verify_mammoth_slots(full_tok, 256)
    assert len(slot_ids) == 256
    assert len(set(slot_ids)) == 256
    assert slot_ids[0] == full_tok.encode("A")[0]
    assert slot_ids[25] == full_tok.encode("Z")[0]
    assert slot_ids[26] == full_tok.encode("AA")[0]

    narrow_tok = _MammothTokenizer(split_two_letter=True)
    narrow_ids = verify_mammoth_slots(narrow_tok, 256)
    assert len(narrow_ids) == 26


def test_mammoth_prompt_matches_onejev_qev_labels_v2() -> None:
    assert mammoth_state_block("Hello") == "<state>\nHello\n</state>\n\n"
    assert mammoth_state_block({"a": 1}) == '<state>\n{\n  "a": 1\n}\n</state>\n\n'

    noul_q = ReadQuestion(
        "noul", "Is the customer asking for a refund?", ["yes", "no"], [None, None]
    )
    noul_suffix, n_opts = mammoth_question_suffix(noul_q, 256)
    assert n_opts == 2
    assert noul_suffix == (
        "Question: Is the customer asking for a refund?\n\n"
        "Options:\n"
        "A. yes: the statement is true / the answer is yes\n"
        "B. no: the statement is false / the answer is no\n\n"
        "Answer with one letter: A, B."
    )

    # Explicit empty or whitespace-only noul criteria preserve empty descriptions (matching OneJev).
    noul_empty = ReadQuestion("noul", "Empty criteria?", ["yes", "no"], ["", "   "])
    empty_suffix, n_opts = mammoth_question_suffix(noul_empty, 256)
    assert n_opts == 2
    assert empty_suffix == (
        "Question: Empty criteria?\n\nOptions:\nA. yes\nB. no\n\nAnswer with one letter: A, B."
    )

    choice_q = ReadQuestion(
        "choice",
        "Which team should handle this?",
        ["billing", "technical"],
        ["Charges and refunds", ""],
    )
    choice_suffix, n_opts = mammoth_question_suffix(choice_q, 256)
    assert n_opts == 2
    assert choice_suffix == (
        "Question: Which team should handle this?\n\n"
        "Options:\n"
        "A. billing: Charges and refunds\n"
        "B. technical\n\n"
        "Answer with one letter: A, B."
    )

    score_q = ReadQuestion("score", "How urgent is this?", ["0", "1", "2"], ["Low", "Med", "High"])
    score_suffix, n_opts = mammoth_question_suffix(score_q, 256)
    assert n_opts == 3
    assert score_suffix == (
        "Rate the state: How urgent is this?\n\n"
        "Options:\n"
        "A. level 0: Low\n"
        "B. level 1: Med\n"
        "C. level 2: High\n\n"
        "Answer with one letter: A, B, C."
    )

    # >26 options switch to "Answer with one label:" and use two-letter slot labels.
    many_names = [f"opt{i}" for i in range(28)]
    many_q = ReadQuestion("choice", "Pick one", many_names, [None] * 28)
    many_suffix, n_opts = mammoth_question_suffix(many_q, 256)
    assert n_opts == 28
    assert "AA. opt26\nAB. opt27" in many_suffix
    assert "Answer with one label:" in many_suffix

    with pytest.raises(DecisionRequestError, match="at most 26 choices"):
        mammoth_question_suffix(many_q, 26)


def test_render_mammoth_decisions_prefix_boundary_and_cache_salt() -> None:
    tok = _MammothTokenizer()
    slot_ids = verify_mammoth_slots(tok, 256)
    res = RenderResources(tokenizer=tok, hf_config=None)
    questions = [
        ReadQuestion("noul", "Refund?", ["yes", "no"], [None, None]),
        ReadQuestion("choice", "Team?", ["billing", "tech"], ["Bills", "Bugs"]),
        ReadQuestion("noul", "Follow-up?", ["yes", "no"], [None, None]),
    ]

    async def _collect(
        state_val: Any,
        q_list: list[ReadQuestion] = questions,
        limit: int = MAMMOTH_MAX_SEQ_LEN,
        render_res: RenderResources = res,
    ) -> list[RenderedDecision]:
        rows: list[RenderedDecision] = []
        async for row in render_mammoth_decisions(
            render_res,
            state_val,
            q_list,
            slot_ids,
            max_prompt_tokens=limit,
            max_context=limit,
        ):
            rows.append(row)
        return rows

    tok.encode_calls.clear()
    rows_a = asyncio.run(_collect("State A"))
    # 3 full encodes + 1 standalone prefix encode (cached for questions 2 and 3).
    assert len(tok.encode_calls) == 4

    rows_b = asyncio.run(_collect("State B"))
    assert len(rows_a) == 3
    assert rows_a[0].attention_block_prefix_len == rows_a[1].attention_block_prefix_len
    p = rows_a[0].attention_block_prefix_len
    assert p is not None and 0 < p < len(rows_a[0].token_ids)
    assert rows_a[0].token_ids[:p] == rows_a[1].token_ids[:p]
    assert rows_a[0].cache_salt == rows_a[1].cache_salt == rows_a[2].cache_salt
    assert rows_a[0].cache_salt is not None and rows_a[0].cache_salt.startswith("mammoth-v1:")
    assert rows_a[0].cache_salt != rows_b[0].cache_salt
    assert rows_a[0].label_ids == slot_ids[:2]
    assert rows_a[1].label_ids == slot_ids[:2]

    # Over-length prompt is refused, never truncated.
    with pytest.raises(DecisionRequestError) as exc_info:
        asyncio.run(_collect("State A", limit=10))
    assert exc_info.value.context_length is True

    # A template that strips /no_think preserves the state/question boundary without crashing.
    strip_tok = _MammothTokenizer(strip_no_think=True)
    strip_res = RenderResources(tokenizer=strip_tok, hf_config=None)
    strip_rows = asyncio.run(
        _collect(
            "State A",
            q_list=[ReadQuestion("noul", "Check /no_think handling?", ["yes", "no"], [None, None])],
            render_res=strip_res,
        )
    )
    assert len(strip_rows) == 1
    assert strip_rows[0].attention_block_prefix_len == p


def test_render_mammoth_decisions_aba_prefix_salt_stability() -> None:
    """An A -> B -> A prefix sequence restores hash(A) for the third question."""

    class _ABATokenizer(_MammothTokenizer):
        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            enable_thinking: bool = False,
            **kwargs: Any,
        ) -> str | list[int]:
            rendered = super().apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
                **kwargs,
            )
            assert isinstance(rendered, str)
            if "ALT_PREFIX" in rendered:
                rendered = rendered.replace("<state>\nS\n</state>", "<state>\nS_ALT\n</state>", 1)
            return self.encode(rendered, add_special_tokens=False) if tokenize else rendered

    tok = _ABATokenizer()
    slot_ids = verify_mammoth_slots(tok, 256)
    res = RenderResources(tokenizer=tok, hf_config=None)
    qs = [
        ReadQuestion("noul", "Q1?", ["yes", "no"], [None, None]),
        ReadQuestion("noul", "ALT_PREFIX Q2?", ["yes", "no"], [None, None]),
        ReadQuestion("noul", "Q3?", ["yes", "no"], [None, None]),
    ]

    async def _run() -> list[RenderedDecision]:
        return [row async for row in render_mammoth_decisions(res, "S", qs, slot_ids)]

    rows = asyncio.run(_run())
    assert rows[0].cache_salt != rows[1].cache_salt
    assert rows[2].cache_salt == rows[0].cache_salt


def test_mammoth_try_from_server_accepts_system_required_template(
    serve_env: Any, tmp_path: Path
) -> None:
    _write_mammoth_checkpoint(tmp_path, readout={"readout": "slot_lm", "n_slots": 256})
    server = serve_env.build_openai_server(AggConfig())
    tok = server.tokenizer.tokenizer
    tok.add_tokens(list(MAMMOTH_SLOT_LABELS))
    tok.chat_template = (
        "{%- if not messages or messages[0]['role'] != 'system' -%}"
        "{{ raise_exception('A system message is required.') }}"
        "{%- endif -%}"
        "{%- for m in messages -%}"
        "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}"
    )
    server.generator._hf_model_dir = tmp_path
    res = RenderResources(tokenizer=server.tokenizer, hf_config=None)

    assert scoring.GenerationLogitsReadout.unavailable_reason(server, res) is not None
    readout, reason = MammothReadout.try_from_server(server, res)
    assert reason is None
    assert isinstance(readout, MammothReadout)


def test_mammoth_readout_mounts_and_serves_both_endpoints(serve_env: Any, tmp_path: Path) -> None:
    _write_mammoth_checkpoint(tmp_path, readout={"readout": "slot_lm", "n_slots": 256})
    server = serve_env.build_openai_server(AggConfig())
    tok = server.tokenizer.tokenizer
    tok.add_tokens(list(MAMMOTH_SLOT_LABELS))
    slot_ids = verify_mammoth_slots(tok, 256)
    vocab_size = max(len(tok), max(slot_ids) + 1)

    captured_calls: list[tuple[Any, Any, dict[str, Any]]] = []

    def _fake_generate_async(
        inputs: Any, params: Any, **kwargs: Any
    ) -> asyncio.Future[SimpleNamespace]:
        captured_calls.append((inputs, params, kwargs))
        logits = torch.full((1, vocab_size), -10.0)
        # Favor slot A (idx 0) on first call, slot B (idx 1) on second call.
        if len(captured_calls) == 1:
            logits[0, slot_ids[0]] = 3.0
            logits[0, slot_ids[1]] = 1.0
        else:
            logits[0, slot_ids[0]] = 0.0
            logits[0, slot_ids[1]] = 2.0
        token_ids = inputs["prompt_token_ids"] if isinstance(inputs, dict) else inputs
        out = SimpleNamespace(
            prompt_token_ids=token_ids,
            cached_tokens=inputs["attention_block_prefix_len"] if len(captured_calls) > 1 else 0,
            outputs=[SimpleNamespace(token_ids=[slot_ids[0]], generation_logits=logits)],
        )
        fut: asyncio.Future[SimpleNamespace] = asyncio.get_running_loop().create_future()
        fut.set_result(out)
        fut.abort = lambda: None  # type: ignore[attr-defined]
        return fut

    server.generator._hf_model_dir = tmp_path
    server.generator.generate_async = _fake_generate_async
    server._logit_bias_vocab_size = lambda: vocab_size
    server._extract_metrics = AsyncMock()
    server.app.router.routes = [
        r
        for r in server.app.router.routes
        if getattr(r, "path", None) not in ("/v1/systemone", "/v1/decisions")
    ]
    decision_routes.mount_decision_endpoints(server.app, server)

    reader = scoring.decision_reader(server)
    assert isinstance(reader, MammothReadout)
    assert reader.max_context == min(MAMMOTH_MAX_SEQ_LEN, server.generator.args.max_num_tokens)

    async def _run_http() -> None:
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/systemone",
                json={
                    "model": "jev-latest",
                    "state": "I was charged twice, refund please.",
                    "questions": {
                        "refund": {
                            "type": "noul",
                            "instructions": "Is the customer asking for a refund?",
                        },
                        "team": {
                            "type": "choice",
                            "instructions": "Which team?",
                            "criteria": {"billing": "Charges", "tech": "Bugs"},
                        },
                    },
                },
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["answers"]["refund"]["noul"] == pytest.approx(
                torch.softmax(torch.tensor([3.0, 1.0]), dim=0)[0].item(), rel=1e-5
            )
            assert body["answers"]["team"]["choice"] == "tech"
            assert body["answers"]["team"]["probabilities"]["tech"] == pytest.approx(
                torch.softmax(torch.tensor([0.0, 2.0]), dim=0)[1].item(), rel=1e-5
            )

            resp_oa = await client.post(
                "/v1/decisions",
                json={
                    "model": server.model,
                    "input": "I was charged twice, refund please.",
                    "questions": [
                        {
                            "type": "predicate",
                            "name": "refund",
                            "instructions": "Is the customer asking for a refund?",
                        },
                    ],
                },
            )
            assert resp_oa.status_code == 200, resp_oa.text
            body_oa = resp_oa.json()
            assert body_oa["usage"]["input_tokens_details"]["cached_tokens"] > 0

    asyncio.run(_run_http())

    assert len(captured_calls) == 3
    for inputs, params, kwargs in captured_calls:
        assert isinstance(inputs, dict)
        assert "prompt_token_ids" in inputs
        assert isinstance(inputs["attention_block_prefix_len"], int)
        assert inputs["attention_block_prefix_len"] > 0
        assert params.max_tokens == 1
        assert params.return_generation_logits is True
        assert kwargs["cache_salt"].startswith("mammoth-v1:")
    # All three questions share the same prefix length and state cache_salt.
    assert (
        captured_calls[0][0]["attention_block_prefix_len"]
        == captured_calls[1][0]["attention_block_prefix_len"]
        == captured_calls[2][0]["attention_block_prefix_len"]
    )
    assert (
        captured_calls[0][2]["cache_salt"]
        == captured_calls[1][2]["cache_salt"]
        == captured_calls[2][2]["cache_salt"]
    )
