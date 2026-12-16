# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU test of the DFlash worker's reduced draft vocabulary: greedy block tokens come from the reduced head, through
the engine's own hooks, and every other step keeps the stock path."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.drafter.worker import (  # noqa: E501
    Qwen3DFlashWorker,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.head.reduced_draft_head import (  # noqa: E501
    ReducedVocabDraftHead,
)

pytestmark = pytest.mark.cpu_only

VOCAB, HIDDEN, NUM_GENS, K = 512, 64, 3, 4


def _worker(head, max_rows=64, stock=object(), vocab_head=None):
    """A worker without the engine's constructor: only the state the reduced-head hooks read. ``stock`` is the
    base class's greedy vocabulary-parallel callback (None when the base class would not use it)."""
    worker = Qwen3DFlashWorker.__new__(Qwen3DFlashWorker)
    nn.Module.__init__(worker)
    worker._reduced_head = None
    worker._reduced_max_rows = 0
    worker._stock_draft_tokens = None
    worker._vocab_parallel = SimpleNamespace(draft_tokens=stock, head=vocab_head)
    worker.install_reduced_draft_head(head, max_rows)
    return worker


def _head():
    g = torch.Generator().manual_seed(0)
    weight = (torch.randn(VOCAB, HIDDEN, generator=g) * 0.1).to(torch.bfloat16)
    ids = [5, 17, 99, 100, 311, 400, 401, 509]
    return ReducedVocabDraftHead(weight, ids, tp_rank=0, tp_size=1, vocab_size=VOCAB), weight, ids


def _hidden():
    g = torch.Generator().manual_seed(1)
    return torch.randn(NUM_GENS * K, HIDDEN, generator=g).to(torch.bfloat16)


def _spec(advanced=False):
    return SimpleNamespace(wants_advanced_draft_sampling=advanced)


def test_installing_the_head_replaces_the_vocab_parallel_draft_path():
    head, _, _ = _head()
    worker = _worker(head)
    assert (
        worker._stock_draft_tokens is not None
    )  # kept apart for the steps the head does not serve
    assert worker._vocab_parallel.draft_tokens is None
    # A re-run of the base class's setup (an eligible drafter) must not turn the stock branch back on.
    lm_head = object()
    worker._vocab_parallel.head = SimpleNamespace(lm_head=lm_head)
    worker._d2t = None
    drafter = SimpleNamespace(lm_head=lm_head, has_candidate_selector=False)
    assert worker._vocab_parallel_draft_tokens(drafter) is None
    assert worker._stock_draft_tokens == worker._argmax_block_tokens


def test_no_head_leaves_the_worker_untouched():
    worker = _worker(None)
    assert worker._reduced_head is None
    assert worker._vocab_parallel.draft_tokens is not None


def test_greedy_block_tokens_are_the_argmax_over_the_subset():
    head, weight, ids = _head()
    worker = _worker(head)
    hidden = _hidden()
    placeholder = worker._try_fused_draft_head_and_refine(
        SimpleNamespace(), hidden, None, {}, _spec(), NUM_GENS, K
    )
    assert placeholder.shape == (NUM_GENS, K, 0)
    tokens, vocab = worker._sample_block_draft_tokens(
        SimpleNamespace(config=SimpleNamespace(vocab_size=VOCAB)),
        placeholder,
        hidden,
        {},
        _spec(),
        0,
        NUM_GENS,
        logits_refined=True,
    )
    assert vocab == VOCAB and tokens.dtype == torch.int32 and tokens.shape == (NUM_GENS, K)
    logits = (hidden.float() @ weight.float().t())[:, ids]
    want = torch.tensor(ids)[logits.argmax(dim=-1)].view(NUM_GENS, K)
    assert torch.equal(tokens.long(), want)


def test_advanced_draft_sampling_takes_the_stock_path():
    head, _, _ = _head()
    worker = _worker(head)
    hidden = torch.zeros(NUM_GENS * K, HIDDEN, dtype=torch.bfloat16)
    fused = worker._try_fused_draft_head_and_refine(
        SimpleNamespace(), hidden, None, {}, _spec(True), NUM_GENS, K
    )
    assert fused is None


def test_a_greedy_step_above_the_row_limit_keeps_the_stock_sharded_argmax():
    """More rows than the head serves: the stock vocabulary-parallel argmax answers (one shard projection, no dense
    full-vocabulary logits): the draft model's ``logits_processor`` is never called, and a full-vocabulary winner
    outside the subset is kept."""
    head, weight, ids = _head()
    shard_head = SimpleNamespace(
        local_logits=lambda h: (h.float() @ weight.float().t()).to(torch.bfloat16), vocab_size=VOCAB
    )
    stock_calls = []

    def stock(draft_model, local_block, inputs):
        stock_calls.append(local_block.shape)
        return local_block.argmax(dim=-1).to(torch.int32)

    worker = _worker(head, max_rows=NUM_GENS * K - 1, stock=stock, vocab_head=shard_head)
    hidden = _hidden()
    draft_model = SimpleNamespace(config=SimpleNamespace(vocab_size=VOCAB))  # no logits_processor
    placeholder = worker._try_fused_draft_head_and_refine(
        draft_model, hidden, None, {}, _spec(), NUM_GENS, K
    )
    assert placeholder is not None and placeholder.shape == (NUM_GENS, K, 0)
    tokens, vocab = worker._sample_block_draft_tokens(
        draft_model, placeholder, hidden.view(NUM_GENS, K, -1), {}, _spec(), 0, NUM_GENS,
        logits_refined=True,
    )  # fmt: skip
    assert stock_calls == [(NUM_GENS, K, VOCAB)] and vocab == VOCAB
    logits = (hidden.float() @ weight.float().t()).to(torch.bfloat16).float()
    assert torch.equal(tokens.long(), logits.argmax(dim=-1).view(NUM_GENS, K))
    assert not set(tokens.flatten().tolist()) <= set(ids), (
        "a winner outside the subset must survive"
    )


def test_a_greedy_step_above_the_row_limit_without_a_stock_callback_takes_the_full_logits_path():
    head, _, _ = _head()
    worker = _worker(head, max_rows=NUM_GENS * K - 1, stock=None)
    hidden = _hidden()
    fused = worker._try_fused_draft_head_and_refine(
        SimpleNamespace(), hidden, None, {}, _spec(), NUM_GENS, K
    )
    assert fused is None


def test_advanced_sampling_samples_through_the_stock_sampler():
    """The worker hands the full-vocabulary logits and the original sampling metadata to the stock sampler: a
    full-vocabulary winner outside the subset is kept."""
    head, weight, ids = _head()
    worker = _worker(head)
    hidden = _hidden()
    spec = _spec(True)
    calls = []

    def stock_sample(logits, metadata, batch_size, num_contexts=0):
        calls.append((logits, metadata, batch_size))
        return logits.argmax(dim=-1).to(torch.int32)

    worker._refine_block_logits = lambda draft_model, logits, inputs, metadata: logits
    worker.sample_draft_tokens = stock_sample
    draft_model = SimpleNamespace(config=SimpleNamespace(vocab_size=VOCAB))
    fused = worker._try_fused_draft_head_and_refine(
        draft_model, hidden, None, {}, spec, NUM_GENS, K
    )
    assert fused is None  # the head does not serve this step
    logits = (hidden.float() @ weight.float().t()).view(NUM_GENS, K, VOCAB)
    tokens, vocab = worker._sample_block_draft_tokens(
        draft_model, logits, hidden.view(NUM_GENS, K, -1), {}, spec, 0, NUM_GENS
    )
    assert len(calls) == 1 and calls[0][1] is spec and calls[0][2] == NUM_GENS
    assert vocab == VOCAB
    assert torch.equal(tokens.long(), logits.argmax(dim=-1))
    assert not set(tokens.flatten().tolist()) <= set(ids), (
        "a winner outside the subset must survive"
    )
