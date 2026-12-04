# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The target's prefill and decode against the built-in implementation, on a cut of Qwen4-35B-A3B.

The cut (`_helpers.write_cut_checkpoint`) is the BF16 checkpoint at its first four decoder layers
-- Gated DeltaNet layers 0-2 with the PLE block on layer 1, full attention (QSA) on layer 3 -- with
the embedding, the stack-final hyper-connection mixer, lm_head and the whole vision tower, and a
PLE n-gram table shrunk through `ngram_vocab_size_base`. It is written once per session, under
pytest's temporary directory or, when `QWEN4_35B_A3B_BF16_CUT_DIR` names a directory, there, where
later sessions reuse it.

Each candidate is one LLM-API engine on the cut at the gates' options (no chunked prefill, no
block reuse, padded CUDA graphs for decode; batch 8 here), in this process, against the oracle:
the same engine under `modeling_v2="off"` (the built-in `Qwen4ExpForConditionalGeneration`). The
`target` candidate runs `modeling_v2="require"`, with the target's pins of the three fields the
cut changes patched to the cut's values, so the engine builds the target or fails. The `builtin`
candidate is a second `off` engine: the oracle's own run-to-run noise, and the harness's check of
itself. Every engine generates `MAX_TOKENS` greedy tokens for two batches:

* `short`: six prompts of tens of tokens, batched (decode padded to the CUDA graph of 8);
* `long`: one prompt above the QSA indexer budget (2048 tokens), where layer 3's attention turns
  sparse for the prompt's later rows and every decode step.

**Prefill**: every prompt row of the context logits, pooled over the batch (and split into the
dense rows `< 2048` and sparse rows `>= 2048` on `long`). **Decode**: the generation logits, step
by step, up to and including each request's first step whose greedy tokens differ (every compared
step therefore ran on the exact same input history), pooled over the batch.

**Tolerance** (fp32 logits of the bf16 head, measured on GB300). Within one engine, repeated
generates are bitwise identical; across two separate engine builds of the *same* built-in
implementation, AutoTuner tactic choices introduce ~1-ULP bf16 differences that flip 1 of 8 routed
experts on ~1-5% of tokens, producing a sharp bulk (`p50 cos >= 0.9999`, `p50 rel diff <= 0.01`)
with heavy-tail single-row outliers (`min cos ~ 0.933`, `max rel diff ~ 0.38`) and early greedy
ties where the 4-layer cut's top-2 margin is 0.0. The target sits in the same envelope (`p50 cos
>= 0.9998`, `min cos ~ 0.947`, `p50 rel diff <= 0.029`, `max rel diff ~ 0.30`). Both the bulk
quantiles and the worst-row floors below sit just outside that cross-engine bf16+MoE envelope and
far tighter than any wrong op produces.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import time
from pathlib import Path

import pytest
import torch

from . import _helpers as H

#: Greedy tokens each request generates: the prefill's, then `MAX_TOKENS - 1` decode steps.
MAX_TOKENS = 8
#: The QSA indexer's budget: attention is dense up to it and sparse above it.
INDEXER_BUDGET = 2048

#: Prefill bounds (pooled over the batch, and on dense/sparse slices of `long`).
PREFILL_MIN_P50_COSINE = 0.9995
PREFILL_MIN_P10_COSINE = 0.995
PREFILL_MIN_COSINE = 0.92
PREFILL_MAX_P50_REL_DIFF = 0.03
PREFILL_MAX_REL_DIFF = 0.45
PREFILL_MIN_ARGMAX_AGREEMENT = 0.88

#: Decode bounds (pooled over the batch's identical-prefix steps).
DECODE_MIN_P50_COSINE = 0.999
DECODE_MIN_COSINE = 0.95
DECODE_MAX_P50_REL_DIFF = 0.04
DECODE_MAX_REL_DIFF = 0.35
DECODE_MIN_ARGMAX_AGREEMENT = 0.70

#: The cut's directory when set; reused across sessions.
CUT_DIR_ENV = "QWEN4_35B_A3B_BF16_CUT_DIR"

_SHORT = [
    "The capital of France is Paris, and the capital of Germany is",
    "Write a haiku about the ocean at night, mentioning the moon, the tide and a lighthouse.",
    'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n    if n < 2:\n',
    "Translate to German: The weather is nice today, so we are going to the park after lunch.",
    "List three prime numbers greater than one hundred and explain how you checked each one:",
    "In 1969, Apollo 11 landed on the Moon. Neil Armstrong and Buzz Aldrin walked on the "
    "surface while Michael Collins stayed in orbit. Describe what happened next in two "
    "sentences.",
]


def _long_prompt(records: int = 150) -> str:
    """A deterministic inventory log of `records` lines (about 3,000 tokens)."""
    rng = random.Random(2048)
    places = ["Oslo", "Lima", "Kyoto", "Accra", "Perth", "Quito", "Riga", "Hanoi", "Cork", "Bern"]
    items = ["copper wire", "oak planks", "glass jars", "wool socks", "brass hinges", "rice",
             "olive oil", "paper rolls", "steel bolts", "tea leaves", "lamp oil", "salt"]  # fmt: skip
    verbs = ["shipped", "received", "returned", "counted", "repaired", "ordered", "sold"]
    lines = [
        f"Record {i:04d}: the {rng.choice(places)} depot {rng.choice(verbs)} "
        f"{rng.randint(2, 990)} units of {rng.choice(items)} on day {rng.randint(1, 365)}."
        for i in range(records)
    ]
    return (
        "Below is an inventory log. Read it and answer the question at the end.\n\n"
        + "\n".join(lines)
        + "\n\nQuestion: which depot shipped the most units of salt, and on which day?"
    )


#: Prompt batches; each engine generates every batch.
CASES = {"short": _SHORT, "long": [_long_prompt()]}

#: Candidate -> its `modeling_v2` mode.
CANDIDATES = {"builtin": "off", "target": "require"}

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the engine on a GPU")


def _builtin_class() -> type:
    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration

    return Qwen4ExpForConditionalGeneration


def _target_class() -> type:
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1.modeling import (  # noqa: E501
        ModelingV2Qwen435bA3bBf16Sm103Tp1,
    )

    return ModelingV2Qwen435bA3bBf16Sm103Tp1


# ------------------------------------------------- the cut and the patch, on CPU ---


@pytest.mark.cpu_only
def test_the_cut_routes_to_the_target_and_its_ngram_ids_are_the_hashs(tmp_path, monkeypatch):
    """Under the test's patch `require` routes the cut's config.json to the target, which the
    unpatched pins decline; and the n-gram id space the cut writes (the built-in's derivation)
    is the one the target's loader declares and checks."""
    from tensorrt_llm._torch.configs import Qwen4ExpTextConfig, Qwen4ExpVisionConfig
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1 import (
        weights as WT,
    )
    from tensorrt_llm.mapping import Mapping

    from .test_routing import _CONFIG, _resolve

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 3))
    monkeypatch.delenv("TRTLLM_USE_GDN_REPLAY", raising=False)
    config = H.cut_config(_CONFIG)
    (tmp_path / "config.json").write_text(json.dumps(config))
    text = config["text_config"]
    with pytest.raises(ValueError, match="the text tower declares"):
        _resolve(tmp_path, "require")
    with pytest.MonkeyPatch.context() as mp:
        H.let_the_target_claim_the_cut(mp, text)
        assert _resolve(tmp_path, "require") is _target_class()

    space = H.ngram_id_space(text)
    d = WT.model_dims(
        Qwen4ExpTextConfig(**text),
        Qwen4ExpVisionConfig(**config["vision_config"]),
        Mapping(world_size=1, tp_size=1, rank=0),
        mtp_enabled=False,
        dtype=torch.bfloat16,
    )
    assert (d.num_layers, d.is_attn, d.ple_layer) == (4, [False, False, False, True], 1)
    assert (d.ple_head_vocab, d.ple_rows, d.ple_shards) == (space.head_vocab, space.rows, 128)
    WT.check_ngram_id_space(
        d,
        {
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes": (
                torch.tensor(space.head_vocab)
            ),
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets": (
                torch.tensor(space.head_offsets)
            ),
        },
    )


# ------------------------------------------------------- the engines, on one GPU ---


@pytest.fixture(scope="session")
def cut_dir(tmp_path_factory):
    source = H.checkpoint_dir()
    if source is None:
        pytest.skip(f"{H.CHECKPOINT} is not under LLM_MODELS_ROOT")
    cached = os.environ.get(CUT_DIR_ENV)
    dest = Path(cached) if cached else tmp_path_factory.mktemp("cut") / H.CHECKPOINT
    start = time.perf_counter()
    path = H.write_cut_checkpoint(source, dest)
    print(f"\n[cut] {path} ready in {time.perf_counter() - start:.1f} s")
    yield path
    if not cached:
        shutil.rmtree(path, ignore_errors=True)


class _Runs:
    """Each engine's run, made the first time a test asks for it (the oracle's once for every
    candidate); a run that raised raises again for every test that asks."""

    def __init__(self, cut: Path):
        self.cut = cut
        self.text = json.loads((cut / "config.json").read_text())["text_config"]
        self._done: dict[str, H.Run | Exception] = {}

    def __call__(self, name: str) -> H.Run:
        if name not in self._done:
            mode = "off" if name == "oracle" else CANDIDATES[name]
            try:
                run = H.run_llm(
                    self.cut,
                    mode,
                    CASES,
                    MAX_TOKENS,
                    H.cut_llm_options(),
                    claim_cut=self.text if mode == "require" else None,
                )
            except Exception as error:  # noqa: BLE001 -- raised again below, once per test
                self._done[name] = error
            else:
                self._done[name] = run
                print(
                    f"\n[{name}] {run.implementation.__name__}: load {run.load_seconds:.1f} s, "
                    + ", ".join(f"{c} {s:.1f} s" for c, s in run.generate_seconds.items())
                )
        done = self._done[name]
        if isinstance(done, Exception):
            raise done
        return done


@pytest.fixture(scope="module")
def runs(cut_dir):
    return _Runs(cut_dir)


def _pair(runs, candidate: str, case: str):
    """The oracle's and the candidate's completions of `case`, from the engines they claim."""
    if candidate == "target" and tuple(torch.cuda.get_device_capability()) != (10, 3):
        pytest.skip("the target runs on sm_103")
    oracle, got = runs("oracle"), runs(candidate)
    assert oracle.implementation is _builtin_class(), oracle.implementation
    expected = _target_class() if candidate == "target" else _builtin_class()
    assert got.implementation is expected, got.implementation
    pairs = list(zip(oracle.completions[case], got.completions[case], strict=True))
    for ref, out in pairs:
        assert out.prompt_token_ids == ref.prompt_token_ids
    if case == "long":
        (ref, _), max_seq_len = pairs[0], H.cut_llm_options()["max_seq_len"]
        assert INDEXER_BUDGET < len(ref.prompt_token_ids) <= max_seq_len - MAX_TOKENS
    return pairs


def _prefill_within_tolerance(agreement: H.RowAgreement) -> bool:
    return (
        agreement.p50_cosine >= PREFILL_MIN_P50_COSINE
        and agreement.p10_cosine >= PREFILL_MIN_P10_COSINE
        and agreement.min_cosine >= PREFILL_MIN_COSINE
        and agreement.p50_rel_diff <= PREFILL_MAX_P50_REL_DIFF
        and agreement.max_rel_diff <= PREFILL_MAX_REL_DIFF
        and agreement.argmax_agreement >= PREFILL_MIN_ARGMAX_AGREEMENT
    )


def _decode_within_tolerance(agreement: H.RowAgreement) -> bool:
    return (
        agreement.p50_cosine >= DECODE_MIN_P50_COSINE
        and agreement.min_cosine >= DECODE_MIN_COSINE
        and agreement.p50_rel_diff <= DECODE_MAX_P50_REL_DIFF
        and agreement.max_rel_diff <= DECODE_MAX_REL_DIFF
        and agreement.argmax_agreement >= DECODE_MIN_ARGMAX_AGREEMENT
    )


@_gpu
@pytest.mark.high_cuda_memory
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("candidate", list(CANDIDATES))
def test_prefill_logits_match_the_builtin(runs, candidate, case):
    """Every prompt row's context logits are the oracle's within the bf16+MoE tolerance."""
    pairs = _pair(runs, candidate, case)
    for ref, out in pairs:
        assert out.context_logits.shape == ref.context_logits.shape
        assert ref.context_logits.shape[0] == len(ref.prompt_token_ids)
    oracle = torch.cat([ref.context_logits for ref, _ in pairs], dim=0)
    cand = torch.cat([out.context_logits for _, out in pairs], dim=0)
    agreement = H.row_agreement(oracle, cand)
    failures = []
    report = f"{candidate} {case} prefill, {agreement}"
    if case == "long":
        ref, out = pairs[0]
        dense = H.row_agreement(
            ref.context_logits[:INDEXER_BUDGET], out.context_logits[:INDEXER_BUDGET]
        )
        sparse = H.row_agreement(
            ref.context_logits[INDEXER_BUDGET:], out.context_logits[INDEXER_BUDGET:]
        )
        report += f"\n    rows < {INDEXER_BUDGET}: {dense}\n    rows >= {INDEXER_BUDGET}: {sparse}"
        if not _prefill_within_tolerance(dense):
            failures.append(f"{candidate} {case} dense (<{INDEXER_BUDGET}): {dense}")
        if not _prefill_within_tolerance(sparse):
            failures.append(f"{candidate} {case} sparse (>={INDEXER_BUDGET}): {sparse}")
    print(report)
    if not _prefill_within_tolerance(agreement):
        failures.append(report)
    assert not failures, "\n".join(failures)


@_gpu
@pytest.mark.high_cuda_memory
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("candidate", list(CANDIDATES))
def test_decode_logits_match_the_builtin(runs, candidate, case):
    """Each request's generation logits are the oracle's within the bf16+MoE tolerance up to and
    including the first step whose greedy tokens differ."""
    pairs = _pair(runs, candidate, case)
    oracle_rows, cand_rows, agreeing_counts = [], [], []
    for i, (ref, out) in enumerate(pairs):
        assert len(ref.token_ids) == len(out.token_ids) == MAX_TOKENS
        assert ref.generation_logits.shape == out.generation_logits.shape
        assert ref.generation_logits.shape[0] == MAX_TOKENS
        agreeing = next(
            (s for s, (a, b) in enumerate(zip(ref.token_ids, out.token_ids)) if a != b), MAX_TOKENS
        )
        steps = min(agreeing + 1, MAX_TOKENS)
        agreeing_counts.append(agreeing)
        oracle_rows.append(ref.generation_logits[:steps])
        cand_rows.append(out.generation_logits[:steps])
        margins = H.top2_margin(ref.generation_logits[:steps])
        print(
            f"{candidate} {case}[{i}] decode, {agreeing}/{MAX_TOKENS} tokens agree, steps "
            f"0-{steps - 1}; oracle top-2 margins {[round(float(m), 4) for m in margins]}"
        )
    agreement = H.row_agreement(torch.cat(oracle_rows, dim=0), torch.cat(cand_rows, dim=0))
    report = f"{candidate} {case} decode (agreeing {agreeing_counts}), {agreement}"
    print(report)
    assert sum(agreeing_counts) >= len(pairs), f"no decode progress on {case}: {agreeing_counts}"
    assert _decode_within_tolerance(agreement), report
