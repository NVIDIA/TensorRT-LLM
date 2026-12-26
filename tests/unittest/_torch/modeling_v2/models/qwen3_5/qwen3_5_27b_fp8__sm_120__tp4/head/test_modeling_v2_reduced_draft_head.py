# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the reduced-vocabulary draft head: the drafted token is the argmax of the full head's logits
restricted to the subset (TP1 and a 4-rank simulation with threads and a barrier all-gather), and the ids
validation."""

import json
import threading

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.head.reduced_draft_head import (  # noqa: E501
    ReducedVocabDraftHead,
    load_draft_vocab,
    validate_draft_vocab,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

DEV = "cuda"
VOCAB, HIDDEN = 4096, 256
_WAIT_S = 60  # protective timeout of every simulated collective and join


class _Group:
    """An all-gather over `n` threads (one per simulated rank): dim-0 concatenation in rank order."""

    def __init__(self, n: int) -> None:
        self.n, self.slots, self.barrier = n, [None] * n, threading.Barrier(n, timeout=_WAIT_S)

    def gather_for(self, rank: int):
        def gather(x: torch.Tensor) -> torch.Tensor:
            self.slots[rank] = x
            self.barrier.wait()
            out = torch.cat(self.slots, dim=0)
            self.barrier.wait()
            return out

        return gather


def _problem(seed: int, rows: int = 24):
    g = torch.Generator(device=DEV).manual_seed(seed)
    w = (torch.randn(VOCAB, HIDDEN, generator=g, device=DEV) * 0.05).to(torch.bfloat16)
    h = torch.randn(rows, HIDDEN, generator=g, device=DEV).to(torch.bfloat16)
    ids = torch.randperm(VOCAB, generator=torch.Generator().manual_seed(seed))[:600].tolist()
    return w, h, ids


def _assert_argmax_in_subset(tokens: torch.Tensor, w, h, ids) -> None:
    logits = h.float() @ w.float().t()
    sub = torch.tensor(ids, device=DEV)
    best = logits[:, sub].max(dim=-1).values
    chosen = logits.gather(1, tokens.long()[:, None])[:, 0]
    assert set(tokens.tolist()) <= set(ids), "a token outside the subset was drafted"
    # bf16 logits in the head tie or flip within one bf16 ulp of the row's scale
    assert ((best - chosen) <= 2.0**-7 * best.abs().clamp_min(1.0)).all()


def test_tp1_matches_subset_argmax() -> None:
    w, h, ids = _problem(1)
    head = ReducedVocabDraftHead(w, ids, tp_rank=0, tp_size=1, vocab_size=VOCAB)
    assert head.weight.shape[0] == len(ids)
    _assert_argmax_in_subset(head.sample(h), w, h, ids)


@pytest.mark.parametrize("skew", [False, True], ids=["spread", "one-shard"])
def test_tp4_matches_subset_argmax(skew: bool) -> None:
    w, h, ids = _problem(2)
    if skew:  # the whole subset inside rank 0's shard
        ids = [i % (VOCAB // 4) for i in dict.fromkeys(ids)][:300]
        ids = list(dict.fromkeys(ids))
    shard = VOCAB // 4
    group = _Group(4)
    heads, outs, errors = [None] * 4, [None] * 4, []

    def run(r: int) -> None:
        try:
            heads[r] = ReducedVocabDraftHead(
                w[r * shard : (r + 1) * shard].contiguous(),
                ids,
                tp_rank=r,
                tp_size=4,
                vocab_size=VOCAB,
                all_gather=group.gather_for(r),
            )
            outs[r] = heads[r].sample(h)
        except Exception as e:  # noqa: BLE001 — surfaced below
            errors.append(e)
            group.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,), daemon=True) for r in range(4)]
    try:
        [t.start() for t in threads]
        [t.join(timeout=2 * _WAIT_S) for t in threads]
    finally:
        group.barrier.abort()  # releases a rank still waiting in a collective
    assert not any(t.is_alive() for t in threads), "a rank never left its collective"
    assert not errors, errors
    assert len({hd.m for hd in heads}) <= 2 and sum(hd.m for hd in heads) == len(ids)
    for o in outs:
        assert torch.equal(o, outs[0]), "ranks disagree on the drafted tokens"
    _assert_argmax_in_subset(outs[0], w, h, ids)


@pytest.mark.parametrize(
    "ids,match",
    [
        ([], "non-empty"),
        ("abc", "non-empty"),
        ([1, 2, 2], "unique"),
        ([1, -1], r"\[0,"),
        ([1, VOCAB], r"\[0,"),
        ([1, 2.5], "integers"),
        ([True, 2], "integers"),
    ],
)
def test_validation_rejects(ids, match) -> None:
    with pytest.raises(ValueError, match=match):
        validate_draft_vocab(ids, VOCAB)


def test_load_rejects_missing_file_and_accepts_good_file(tmp_path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        load_draft_vocab(str(tmp_path / "nope.json"), VOCAB)
    p = tmp_path / "ids.json"
    p.write_text(json.dumps([3, 1, 2]))
    assert load_draft_vocab(str(p), VOCAB) == [3, 1, 2]


def test_fewer_ids_than_ranks_is_refused() -> None:
    w, _, _ = _problem(4)
    with pytest.raises(ValueError, match="3 draft ids cannot cover 4"):
        ReducedVocabDraftHead(
            w[: VOCAB // 4],
            [5, 9, 1000],
            tp_rank=3,
            tp_size=4,
            vocab_size=VOCAB,
            all_gather=lambda x: x,
        )


def test_rejects_non_plain_head_and_missing_gather() -> None:
    w, _, ids = _problem(3)
    with pytest.raises(ValueError, match="bf16/fp16"):
        ReducedVocabDraftHead(w.float(), ids, tp_rank=0, tp_size=1, vocab_size=VOCAB)
    with pytest.raises(ValueError, match="all_gather"):
        ReducedVocabDraftHead(w[: VOCAB // 4], ids, tp_rank=0, tp_size=4, vocab_size=VOCAB)
    with pytest.raises(ValueError, match="does not cover"):
        ReducedVocabDraftHead(w[: VOCAB // 8], ids, tp_rank=0, tp_size=4, vocab_size=VOCAB)
