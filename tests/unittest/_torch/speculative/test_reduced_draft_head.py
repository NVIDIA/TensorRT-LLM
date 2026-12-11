# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of the reduced-vocabulary draft head (``draft_vocab_file``) on one rank: its draft token is the
greedy argmax over exactly the listed ids, and ``build`` refuses a head or an id file it cannot serve."""

import json
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.speculative import reduced_draft_head as rdh

pytestmark = pytest.mark.cpu_only

VOCAB, HIDDEN = 200, 32


def _lm_head(dtype=torch.bfloat16, seed=0):
    g = torch.Generator().manual_seed(seed)
    weight = (torch.randn(VOCAB, HIDDEN, generator=g) * 0.5).to(dtype)
    return SimpleNamespace(weight=weight, out_features=VOCAB, tp_size=1, tp_rank=0, mapping=None)


def test_tokens_are_the_argmax_over_the_listed_ids_only():
    head = _lm_head()
    ids = [5, 17, 42, 43, 150, 199]
    drafter = rdh.ReducedVocabDraftHead(head, ids)
    hidden = torch.randn(9, HIDDEN, generator=torch.Generator().manual_seed(1)).bfloat16()
    logits = hidden.float() @ head.weight.float().t()
    expected = torch.tensor(ids)[logits[:, ids].argmax(dim=-1)].to(torch.int32)
    assert torch.equal(drafter.tokens(hidden), expected)
    assert set(drafter.tokens(hidden).tolist()) <= set(ids)
    out = torch.empty(9, dtype=torch.int32)
    assert drafter.sample(hidden, out) is out and torch.equal(out, expected)
    assert drafter.weight.shape == (len(ids), HIDDEN)  # only the listed rows are kept


def test_full_vocabulary_list_equals_the_plain_argmax():
    head = _lm_head(seed=3)
    drafter = rdh.ReducedVocabDraftHead(head, list(range(VOCAB)))
    hidden = torch.randn(5, HIDDEN, generator=torch.Generator().manual_seed(4)).bfloat16()
    plain = (hidden.float() @ head.weight.float().t()).argmax(dim=-1).to(torch.int32)
    assert torch.equal(drafter.tokens(hidden), plain)


def test_build_rejects_unsupported_heads_and_files(tmp_path, monkeypatch):
    path = tmp_path / "ids.json"
    path.write_text(json.dumps([1, 2, 3]))
    monkeypatch.setattr("tensorrt_llm._torch.speculative.vocab_parallel.is_vocab_sharded_lm_head",
                        lambda head: True)
    assert isinstance(rdh.build(_lm_head(), str(path)), rdh.ReducedVocabDraftHead)
    with pytest.raises(ValueError, match="bf16/fp16"):
        rdh.build(_lm_head(torch.float32), str(path))
    monkeypatch.setattr("tensorrt_llm._torch.speculative.vocab_parallel.is_vocab_sharded_lm_head",
                        lambda head: False)
    with pytest.raises(ValueError, match="plain vocab-sharded"):
        rdh.build(_lm_head(), str(path))
