# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Target logprobs of the tokens a speculative step emits."""

import pytest
import torch

from tensorrt_llm._torch.speculative.target_logprobs import (
    combine_shard_stats,
    shard_stats,
    target_logprobs,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _reference(logits, tokens, lens, temperature, num_contexts, width, row_start):
    """fp64 log_softmax of the emitted rows; 0 where a request or position is skipped."""
    out = torch.zeros(tokens.shape[0], width, dtype=torch.float64)
    for b in range(tokens.shape[0]):
        if temperature[b] == 0:
            continue
        for j in range(int(lens[b])):
            if row_start is not None:
                row = int(row_start[b]) + j
            else:
                row = b if b < num_contexts else num_contexts + (b - num_contexts) * width + j
            scaled = logits[row].double() / float(temperature[b])
            out[b, j] = scaled[int(tokens[b, j])] - torch.logsumexp(scaled, dim=0)
    return out


@pytest.mark.parametrize(
    "dtype,num_contexts,num_gens,vocab,ragged",
    [
        # Many rows: one program per row, uniform layout.
        (torch.bfloat16, 2, 6, 32003, False),
        # Few rows over a large vocabulary: rows are split and combined, ragged layout with windows of
        # different lengths, so uniform row offsets would read the wrong rows.
        (torch.float32, 1, 3, 151936, True),
        (torch.bfloat16, 0, 1, 151936, False),
    ],
)
def test_target_logprobs_matches_reference(dtype, num_contexts, num_gens, vocab, ragged):
    torch.manual_seed(0)
    width = 6
    batch = num_contexts + num_gens
    lens = torch.randint(1, width + 1, (batch,))
    lens[:num_contexts] = 1
    if ragged:
        windows = torch.tensor([1] * num_contexts + [2, 5, 3][:num_gens])
        lens = torch.minimum(lens, windows)
        row_start = torch.cumsum(windows, 0) - windows
        rows = int(windows.sum())
    else:
        row_start = None
        rows = num_contexts + num_gens * width
    logits = (torch.randn(rows, vocab) * 4).to(dtype)
    tokens = torch.randint(0, vocab, (batch, width), dtype=torch.int32)
    # RAW (1), PROCESSED (0.7) and a request that did not ask (0).
    temperature = torch.tensor([[1.0, 0.7, 0.0][i % 3] for i in range(batch)])
    expected = _reference(logits, tokens, lens, temperature, num_contexts, width, row_start)

    out = target_logprobs(
        logits.cuda(),
        tokens.cuda(),
        lens.to(torch.int32).cuda(),
        temperature.cuda(),
        num_contexts=num_contexts,
        width=width,
        row_start=None if row_start is None else row_start.to(torch.int32).cuda(),
    )
    torch.testing.assert_close(out.cpu().double(), expected, atol=2e-4, rtol=1e-5)


def test_target_logprobs_masked_vocab_and_padding():
    """A guided-decoding mask (-inf) leaves the normaliser finite; padding tokens are never read."""
    vocab, width = 4096, 3
    logits = torch.randn(width, vocab, device="cuda")
    logits[:, vocab // 2 :] = float("-inf")
    # Position 2 is past new_tokens_lens, and its token is out of range: it must not be loaded.
    tokens = torch.tensor([[5, 7, vocab * 10]], dtype=torch.int32, device="cuda")
    lens = torch.tensor([2], dtype=torch.int32, device="cuda")
    out = target_logprobs(
        logits,
        tokens,
        lens,
        torch.ones(1, device="cuda"),
        num_contexts=0,
        width=width,
    )
    expected = torch.log_softmax(logits.double(), dim=-1)
    assert torch.isfinite(out[0, :2]).all()
    torch.testing.assert_close(
        out[0, :2].double(),
        expected[torch.arange(2), tokens[0, :2].long()],
        atol=1e-5,
        rtol=1e-6,
    )
    assert out[0, 2] == 0


@pytest.mark.parametrize("tp", [2, 4])
def test_sharded_scores_equal_dense_scores(tp):
    """Vocabulary shards (with padding columns in the last one) combine to exactly the dense result."""
    torch.manual_seed(1)
    vocab, width, num_contexts, num_gens = 1003, 4, 2, 3
    batch = num_contexts + num_gens
    rows = num_contexts + num_gens * width
    shard = -(-vocab // tp)
    full = torch.randn(rows, shard * tp, device="cuda") * 4
    full[:, vocab:] = 0  # padding columns hold zeros, not -inf
    tokens = torch.randint(0, vocab, (batch, width), dtype=torch.int32, device="cuda")
    lens = torch.tensor([1, 1, 4, 2, 3], dtype=torch.int32, device="cuda")
    temperature = torch.tensor([1.0, 0.7, 1.0, 0.0, 0.7], device="cuda")
    dense = target_logprobs(
        full[:, :vocab].contiguous(),
        tokens,
        lens,
        temperature,
        num_contexts=num_contexts,
        width=width,
    )
    stats = [
        shard_stats(
            full[:, r * shard : (r + 1) * shard].contiguous(),
            tokens,
            lens,
            temperature,
            num_contexts=num_contexts,
            width=width,
            col_base=r * shard,
            vocab_size=vocab,
        )
        for r in range(tp)
    ]
    sharded = combine_shard_stats(torch.cat(stats), batch, width)
    torch.testing.assert_close(sharded, dense, atol=1e-5, rtol=1e-6)


def test_target_logprobs_subtracts_the_row_maximum_first():
    """Equal large fp32 logits score -log 2; folding the maximum into the normaliser first would score 0."""
    logits = torch.full((1, 2), 16777216.0, device="cuda")
    out = target_logprobs(
        logits,
        torch.zeros((1, 1), dtype=torch.int32, device="cuda"),
        torch.ones(1, dtype=torch.int32, device="cuda"),
        torch.ones(1, device="cuda"),
        num_contexts=1,
        width=1,
    )
    torch.testing.assert_close(
        out[0, 0].double().cpu(), -torch.log(torch.tensor(2.0, dtype=torch.float64))
    )


def test_publish_scores_a_step_without_drafts():
    """A linear step with no drafts (width 1) has one row per request and still publishes its scores."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.speculative.target_logprobs import OUTPUT_KEY, publish_target_logprobs

    torch.manual_seed(2)
    batch, vocab = 3, 512
    logits = torch.randn(batch, vocab, device="cuda")
    tokens = torch.randint(0, vocab, (batch, 1), dtype=torch.int32, device="cuda")
    outputs = {
        "new_tokens": tokens,
        "new_tokens_lens": torch.ones(batch, dtype=torch.int32, device="cuda"),
    }
    metadata = SimpleNamespace(
        request_logprob_temperatures=torch.tensor([1.0, 0.0, 1.0], device="cuda"),
        is_ragged_verify=False,
        sharded_target_logits=False,
    )
    publish_target_logprobs(outputs, logits, False, metadata)
    expected = torch.log_softmax(logits.double(), dim=-1).gather(1, tokens.long()).cpu()
    expected[1] = 0
    torch.testing.assert_close(outputs[OUTPUT_KEY].cpu().double(), expected, atol=1e-5, rtol=1e-6)
