# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Target logprobs of the tokens a speculative step emits."""

import pytest
import torch
from utils.llm_data import llm_models_root

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm._torch.speculative.mtp import MTPSpecMetadata
from tensorrt_llm._torch.speculative.target_logprobs import (
    OUTPUT_KEY,
    combine_shard_stats,
    publish_target_logprobs,
    shard_stats,
    target_logprobs,
)
from tensorrt_llm.llmapi import (
    CudaGraphConfig,
    Eagle3DecodingConfig,
    KvCacheConfig,
    MTPDecodingConfig,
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


def _sharded(full, tokens, lens, temperature, num_contexts, width, vocab, tp):
    """Scores from per-rank vocabulary shards (the last one padded with zero columns) and one combine."""
    shard = -(-vocab // tp)
    padded = torch.zeros(full.shape[0], shard * tp, dtype=full.dtype, device=full.device)
    padded[:, :vocab] = full
    stats = [
        shard_stats(
            padded[:, r * shard : (r + 1) * shard].contiguous(),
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
    return combine_shard_stats(torch.cat(stats), temperature, tokens.shape[0], width)


@pytest.mark.parametrize(
    "dtype,num_contexts,num_gens,width,vocab",
    [
        # Many rows: one program per row; the vocabulary does not divide over the shards.
        (torch.bfloat16, 2, 6, 6, 32003),
        # Few rows over a large vocabulary: rows are split over the vocabulary and combined.
        (torch.float32, 1, 3, 6, 151936),
        (torch.bfloat16, 0, 1, 6, 151936),
        # No drafts: one row per request.
        (torch.float32, 1, 3, 1, 4096),
    ],
)
def test_target_logprobs_matches_reference(dtype, num_contexts, num_gens, width, vocab):
    """Dense scores and scores combined from four vocabulary shards both equal the fp64 log-softmax."""
    torch.manual_seed(0)
    batch = num_contexts + num_gens
    lens = torch.randint(1, width + 1, (batch,))
    lens[:num_contexts] = 1
    rows = num_contexts + num_gens * width
    logits = (torch.randn(rows, vocab) * 4).to(dtype)
    tokens = torch.randint(0, vocab, (batch, width), dtype=torch.int32)
    # RAW (1), PROCESSED (0.7) and a request that did not ask (0).
    temperature = torch.tensor([[1.0, 0.7, 0.0][i % 3] for i in range(batch)])
    expected = _reference(logits, tokens, lens, temperature, num_contexts, width)
    args = (tokens.cuda(), lens.to(torch.int32).cuda(), temperature.cuda())

    dense = target_logprobs(logits.cuda(), *args, num_contexts=num_contexts, width=width)
    torch.testing.assert_close(dense.cpu().double(), expected, atol=2e-4, rtol=1e-5)
    sharded = _sharded(logits.cuda(), *args, num_contexts, width, vocab, tp=4)
    torch.testing.assert_close(sharded.cpu().double(), expected, atol=2e-4, rtol=1e-5)


@pytest.mark.parametrize("vocab", [4096, 151936])  # single pass and split over the vocabulary
def test_the_most_likely_token_scores_zero_at_any_temperature(vocab):
    """Scaling only the differences from the row maximum makes the argmax score exactly 0 on every path;
    dividing the logits first leaves a rounding residual (up to +64 at T=1e-8). Equal large logits score -log 2,
    which folding the maximum into the normaliser first would get wrong."""
    torch.manual_seed(3)
    logits = torch.randn(1, vocab, device="cuda") * 4
    logits[0, 7] = 31.25
    tokens = torch.tensor([[7]], dtype=torch.int32, device="cuda")
    lens = torch.ones(1, dtype=torch.int32, device="cuda")
    temperature = torch.tensor([1e-8], device="cuda")
    out = target_logprobs(logits, tokens, lens, temperature, num_contexts=1, width=1)
    assert out.item() == 0.0
    assert _sharded(logits, tokens, lens, temperature, 1, 1, vocab, tp=2).item() == 0.0

    tied = torch.full((1, 2), 16777216.0, device="cuda")
    out = target_logprobs(
        tied, tokens * 0, lens, torch.ones(1, device="cuda"), num_contexts=1, width=1
    )
    torch.testing.assert_close(out[0, 0].double().cpu(), -torch.log(torch.tensor(2.0).double()))


def test_degenerate_rows_score_cleanly():
    """A guided-decoding mask (-inf) leaves the normaliser finite, a fully masked row has no distribution and scores
    0 on every path, padding tokens are never read, and an empty batch scores nothing."""
    vocab, width = 4096, 3
    ones = torch.ones(1, device="cuda")
    logits = torch.randn(width, vocab, device="cuda")
    logits[:, vocab // 2 :] = float("-inf")
    # Position 2 is past new_tokens_lens, and its token is out of range: it must not be loaded.
    tokens = torch.tensor([[5, 7, vocab * 10]], dtype=torch.int32, device="cuda")
    lens = torch.tensor([2], dtype=torch.int32, device="cuda")
    out = target_logprobs(logits, tokens, lens, ones, num_contexts=0, width=width)
    expected = torch.log_softmax(logits.double(), dim=-1)[torch.arange(2), tokens[0, :2].long()]
    torch.testing.assert_close(out[0, :2].double(), expected, atol=1e-5, rtol=1e-6)
    assert out[0, 2] == 0

    masked = torch.full((1, vocab), float("-inf"), device="cuda")
    token, one = torch.zeros((1, 1), dtype=torch.int32, device="cuda"), lens // 2
    assert target_logprobs(masked, token, one, ones, num_contexts=1, width=1).item() == 0.0
    assert _sharded(masked, token, one, ones, 1, 1, vocab, tp=2).item() == 0.0

    empty = torch.zeros(0, 3, dtype=torch.int32, device="cuda")
    no_lens, no_divisors = (
        torch.zeros(0, dtype=torch.int32, device="cuda"),
        torch.zeros(0, device="cuda"),
    )
    no_logits = torch.zeros(0, 16, device="cuda")
    assert target_logprobs(
        no_logits, empty, no_lens, no_divisors, num_contexts=0, width=3
    ).shape == (0, 3)
    assert _sharded(no_logits, empty, no_lens, no_divisors, 0, 3, 16, tp=1).shape == (0, 3)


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


def test_a_captured_graph_scores_whatever_its_divisors_hold_at_replay():
    """Through a real metadata object: steps that cannot hold a request publish nothing; a graph captured while no
    request asks (every divisor 0) still scores, at replay, the requests that ask afterwards, because the divisors
    are device buffers updated in place and the capture step publishes."""
    torch.manual_seed(4)
    batch, width, vocab = 2, 3, 151936
    config = MTPDecodingConfig(num_nextn_predict_layers=width)
    meta = MTPSpecMetadata(
        max_num_requests=batch,
        spec_dec_mode=config.spec_dec_mode,
        max_draft_len=width,
        max_total_draft_tokens=width,
        mtp_num_modules=width,
    )
    meta.prepare_logprob_buffers()
    divisors = meta.request_logprob_divisors
    logits = torch.randn(batch * width, vocab, device="cuda") * 4
    tokens = torch.randint(0, vocab, (batch, width), dtype=torch.int32, device="cuda")
    lens = torch.tensor([width, 2], dtype=torch.int32, device="cuda")
    outputs = {"new_tokens": tokens, "new_tokens_lens": lens}

    # The greedy and temperature-only variants cannot hold a request, and an eager sampled step whose scan found
    # none has nothing to score: all three publish nothing.
    meta.is_cuda_graph = True
    publish_target_logprobs(outputs, logits, meta, 0)  # greedy (the default)
    meta.is_all_greedy_sample, meta.temperature_only = False, True
    publish_target_logprobs(outputs, logits, meta, 0)
    meta.is_cuda_graph, meta.temperature_only = False, False
    publish_target_logprobs(outputs, logits, meta, 0)
    assert OUTPUT_KEY not in outputs

    meta.is_cuda_graph = True  # the sampled variant is captured while no request asks
    publish_target_logprobs(outputs, logits, meta, 0)  # warm up (compiles outside the capture)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        publish_target_logprobs(outputs, logits, meta, 0)
    scores = outputs[OUTPUT_KEY]

    for values in ([0.0, 0.0], [1.0, 0.7], [0.0, 0.0]):
        divisors.copy_(torch.tensor(values))
        graph.replay()
        torch.cuda.synchronize()
        expected = _reference(
            logits.cpu(), tokens.cpu(), lens.cpu(), torch.tensor(values), 0, width
        )
        torch.testing.assert_close(scores.cpu().double(), expected, atol=2e-4, rtol=1e-5)


@pytest.mark.parametrize("use_cuda_graph", [True, False])
def test_greedy_request_decodes_the_same_tokens_with_and_without_logprobs(use_cuda_graph):
    """A request that asks for logprobs runs on the sampled variant; its greedy tokens must not change."""
    root = llm_models_root() / "Qwen3"
    llm = LLM(
        model=str(root / "Qwen3-8B"),
        speculative_config=Eagle3DecodingConfig(
            speculative_model=str(root / "qwen3_8b_eagle3"), max_draft_len=3
        ),
        cuda_graph_config=CudaGraphConfig(max_batch_size=16) if use_cuda_graph else None,
        kv_cache_config=KvCacheConfig(enable_block_reuse=False, free_gpu_memory_fraction=0.3),
        max_batch_size=16,
    )
    with llm:
        prompts = [f"Write a short essay about topic number {i}." for i in range(16)]

        def run(**kwargs):
            params = SamplingParams(max_tokens=96, temperature=0.0, ignore_eos=True, **kwargs)
            return [o.outputs[0] for o in llm.generate(prompts, params, use_tqdm=False)]

        plain = run()
        scored = run(logprobs=0, logprobs_simple_format=True)
    for a, b in zip(plain, scored):
        assert a.token_ids == b.token_ids
        assert len(b.logprobs) == len(b.token_ids)


def test_first_token_scalar_logprob_converts_to_dict_with_unknown_rank():
    """A scalar score from a speculative context worker keeps its value; its rank is unknown, not 1."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    params = SimpleNamespace(first_gen_log_probs=[-1.2], first_gen_tokens=[7])
    dict_req = SimpleNamespace(py_logprobs_simple_format=False)
    (entry,) = PyExecutor._first_gen_log_probs_in_request_format(dict_req, params)
    assert entry[7].logprob == -1.2 and entry[7].rank is None
