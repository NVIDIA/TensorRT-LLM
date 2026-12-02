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


def _reference(logits, tokens, lens, temperature, num_contexts, width):
    """fp64 log_softmax of the emitted rows; 0 where a request or position is skipped."""
    out = torch.zeros(tokens.shape[0], width, dtype=torch.float64)
    for b in range(tokens.shape[0]):
        if temperature[b] == 0:
            continue
        for j in range(int(lens[b])):
            row = b if b < num_contexts else num_contexts + (b - num_contexts) * width + j
            scaled = logits[row].double() / float(temperature[b])
            out[b, j] = scaled[int(tokens[b, j])] - torch.logsumexp(scaled, dim=0)
    return out


@pytest.mark.parametrize(
    "dtype,num_contexts,num_gens,vocab",
    [
        # Many rows: one program per row.
        (torch.bfloat16, 2, 6, 32003),
        # Few rows over a large vocabulary: rows are split over the vocabulary and combined.
        (torch.float32, 1, 3, 151936),
        (torch.bfloat16, 0, 1, 151936),
    ],
)
def test_target_logprobs_matches_reference(dtype, num_contexts, num_gens, vocab):
    torch.manual_seed(0)
    width = 6
    batch = num_contexts + num_gens
    lens = torch.randint(1, width + 1, (batch,))
    lens[:num_contexts] = 1
    rows = num_contexts + num_gens * width
    logits = (torch.randn(rows, vocab) * 4).to(dtype)
    tokens = torch.randint(0, vocab, (batch, width), dtype=torch.int32)
    # RAW (1), PROCESSED (0.7) and a request that did not ask (0).
    temperature = torch.tensor([[1.0, 0.7, 0.0][i % 3] for i in range(batch)])
    expected = _reference(logits, tokens, lens, temperature, num_contexts, width)

    out = target_logprobs(
        logits.cuda(),
        tokens.cuda(),
        lens.to(torch.int32).cuda(),
        temperature.cuda(),
        num_contexts=num_contexts,
        width=width,
    )
    torch.testing.assert_close(out.cpu().double(), expected, atol=2e-4, rtol=1e-5)


@pytest.mark.parametrize("vocab", [4096, 151936])  # single pass and split over the vocabulary
@pytest.mark.parametrize("divisor", [1e-3, 1e-6, 1e-8])
def test_the_most_likely_token_scores_zero_at_any_temperature(vocab, divisor):
    """Scaling only the differences from the row maximum makes the argmax score exactly 0, single-pass, split
    and sharded; dividing the logits first leaves a rounding residual (up to +64 at T=1e-8)."""
    torch.manual_seed(3)
    logits = torch.randn(1, vocab, device="cuda") * 4
    logits[0, 7] = 31.25
    tokens = torch.tensor([[7]], dtype=torch.int32, device="cuda")
    lens = torch.ones(1, dtype=torch.int32, device="cuda")
    temperature = torch.tensor([divisor], device="cuda")
    out = target_logprobs(logits, tokens, lens, temperature, num_contexts=1, width=1)
    assert out.item() == 0.0
    half = vocab // 2
    stats = [
        shard_stats(
            logits[:, r * half : (r + 1) * half].contiguous(),
            tokens,
            lens,
            temperature,
            num_contexts=1,
            width=1,
            col_base=r * half,
            vocab_size=vocab,
        )
        for r in range(2)
    ]
    assert combine_shard_stats(torch.cat(stats), temperature, 1, 1).item() == 0.0


def test_batch_shapes_do_not_compile_new_kernels():
    """The per-step counts are runtime arguments: batches of every shape reuse one compiled variant per kernel."""
    from _torch.helpers import triton_num_compiled

    from tensorrt_llm._torch.speculative import target_logprobs as module

    vocab = 151936
    kernels = (module._target_logprob_kernel, module._combine_kernel)
    before = [triton_num_compiled(k) for k in kernels]
    # Different batch sizes, context counts and widths; the last one is large enough not to split a row.
    for num_contexts, num_gens, width in [
        (0, 1, 2),
        (3, 1, 4),
        (1, 5, 6),
        (16, 17, 4),
        (0, 100, 8),
    ]:
        batch = num_contexts + num_gens
        rows = num_contexts + num_gens * width
        logits = torch.randn(rows, vocab, device="cuda")
        tokens = torch.randint(0, vocab, (batch, width), dtype=torch.int32, device="cuda")
        lens = torch.full((batch,), width, dtype=torch.int32, device="cuda")
        lens[:num_contexts] = 1
        target_logprobs(
            logits, tokens, lens, torch.ones(batch, device="cuda"),
            num_contexts=num_contexts, width=width,
        )  # fmt: skip
    after = [triton_num_compiled(k) for k in kernels]
    assert all(a - b <= 1 for a, b in zip(after, before)), (before, after)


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
    sharded = combine_shard_stats(torch.cat(stats), temperature, batch, width)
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
        request_logprob_divisors=torch.tensor([1.0, 0.0, 1.0], device="cuda"),
        is_ragged_verify=False,
        can_hold_logprob_request=True,
        is_cuda_graph=False,
        has_logprob_request=True,
    )
    publish_target_logprobs(outputs, logits, metadata, 0)
    # An eager step whose scan found no request, and a variant that cannot hold one, publish nothing.
    for quiet in (dict(has_logprob_request=False), dict(can_hold_logprob_request=False)):
        silent = {k: v for k, v in outputs.items() if k != OUTPUT_KEY}
        publish_target_logprobs(silent, logits, SimpleNamespace(**{**vars(metadata), **quiet}), 0)
        assert OUTPUT_KEY not in silent
    # A capture step still publishes (its graph scores whatever its replays hold).
    captured = {k: v for k, v in outputs.items() if k != OUTPUT_KEY}
    publish_target_logprobs(
        captured,
        logits,
        SimpleNamespace(**{**vars(metadata), "is_cuda_graph": True, "has_logprob_request": False}),
        0,
    )
    assert OUTPUT_KEY in captured
    expected = torch.log_softmax(logits.double(), dim=-1).gather(1, tokens.long()).cpu()
    expected[1] = 0
    torch.testing.assert_close(outputs[OUTPUT_KEY].cpu().double(), expected, atol=1e-5, rtol=1e-6)


@pytest.mark.parametrize("vocab", [4096, 151936])
def test_a_fully_masked_row_scores_zero_on_every_path(vocab):
    logits = torch.full((1, vocab), float("-inf"), device="cuda")
    tokens = torch.zeros((1, 1), dtype=torch.int32, device="cuda")
    lens = torch.ones(1, dtype=torch.int32, device="cuda")
    divisor = torch.ones(1, device="cuda")
    assert target_logprobs(logits, tokens, lens, divisor, num_contexts=1, width=1).item() == 0.0
    stats = shard_stats(
        logits, tokens, lens, divisor, num_contexts=1, width=1, col_base=0, vocab_size=vocab
    )
    assert combine_shard_stats(stats, divisor, 1, 1).item() == 0.0


@pytest.mark.parametrize("vocab", [4096, 151936], ids=["single_pass", "split"])
def test_a_captured_graph_scores_whatever_its_divisors_hold_at_replay(vocab):
    """A graph is captured while no request asks (every divisor 0), yet its replays must score the requests that
    ask afterwards: the divisors are device buffers updated in place, and the capture step still publishes."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.speculative.target_logprobs import OUTPUT_KEY, publish_target_logprobs

    torch.manual_seed(4)
    batch, width = 2, 3
    logits = torch.randn(batch * width, vocab, device="cuda") * 4
    tokens = torch.randint(0, vocab, (batch, width), dtype=torch.int32, device="cuda")
    lens = torch.tensor([width, 2], dtype=torch.int32, device="cuda")
    divisors = torch.zeros(batch, device="cuda")
    metadata = SimpleNamespace(
        request_logprob_divisors=divisors,
        is_ragged_verify=False,
        can_hold_logprob_request=True,
        is_cuda_graph=True,
        has_logprob_request=False,
    )
    outputs = {"new_tokens": tokens, "new_tokens_lens": lens}
    publish_target_logprobs(outputs, logits, metadata, 0)  # warm up (compiles outside the capture)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        publish_target_logprobs(outputs, logits, metadata, 0)
    scores = outputs[OUTPUT_KEY]

    def reference(divisor_values):
        out = torch.zeros(batch, width, dtype=torch.float64)
        for b in range(batch):
            if divisor_values[b] == 0:
                continue
            for j in range(int(lens[b])):
                scaled = logits[b * width + j].double().cpu() / divisor_values[b]
                out[b, j] = scaled[int(tokens[b, j])] - torch.logsumexp(scaled, dim=0)
        return out

    for values in ([0.0, 0.0], [1.0, 0.7], [0.0, 0.0]):
        divisors.copy_(torch.tensor(values))
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(scores.cpu().double(), reference(values), atol=2e-4, rtol=1e-5)


def test_an_empty_batch_scores_nothing_on_every_path():
    tokens = torch.zeros(0, 3, dtype=torch.int32, device="cuda")
    lens = torch.zeros(0, dtype=torch.int32, device="cuda")
    divisors = torch.zeros(0, device="cuda")
    logits = torch.zeros(0, 16, device="cuda")
    kwargs = dict(num_contexts=0, width=3)
    assert target_logprobs(logits, tokens, lens, divisors, **kwargs).shape == (0, 3)
    stats = shard_stats(logits, tokens, lens, divisors, col_base=0, vocab_size=16, **kwargs)
    assert combine_shard_stats(stats, divisors, 0, 3).shape == (0, 3)
