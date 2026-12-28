# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Target logprobs of the tokens a speculative step emits."""

import gc
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig
from transformers import LlamaForCausalLM as HFLlamaForCausalLM

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm._torch.speculative.mtp import MTPSpecMetadata
from tensorrt_llm._torch.speculative.target_logprobs import (
    OUTPUT_KEY,
    UNAVAILABLE_KEY,
    combine_shard_stats,
    publish_target_logprobs,
    shard_stats,
    target_logprobs,
)
from tensorrt_llm._torch.speculative.vocab_parallel import VocabShardedLogits
from tensorrt_llm.llmapi import Eagle3DecodingConfig, KvCacheConfig, MTPDecodingConfig

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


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


@needs_gpu
@pytest.mark.parametrize(
    "dtype,num_contexts,num_gens,width,vocab",
    [
        # Many rows: one program per row; the vocabulary does not divide over the shards.
        (torch.bfloat16, 2, 6, 6, 32003),
        # Few rows over a large vocabulary: rows are split over the vocabulary and combined.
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


@needs_gpu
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


@needs_gpu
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


@needs_gpu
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


@needs_gpu
def test_a_captured_graph_scores_whatever_its_divisors_hold_at_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Through a real metadata object: steps that cannot hold a request publish nothing; a graph captured while no
    request asks (every divisor 0) still scores, at replay, the requests that ask afterwards, because the divisors
    are device buffers updated in place and the capture step publishes. A step whose logits are vocabulary shards
    (DFlash and DSpark sampling on the shard) is scored through the per-rank statistics and one all-gather."""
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

    # Rank 0 of a tensor-parallel pair; the patched all-gather adds rank 1's statistics.
    half = vocab // 2
    divisors.copy_(torch.tensor([1.0, 0.7]))
    mapping = SimpleNamespace(tp_size=2, enable_attention_dp=False)
    head = SimpleNamespace(col_base=0, vocab_size=vocab, lm_head=SimpleNamespace(mapping=mapping))
    other_rank = shard_stats(
        logits[:, half:].contiguous(), tokens, lens, divisors, num_contexts=0, width=width,
        col_base=half, vocab_size=vocab,
    )  # fmt: skip
    monkeypatch.setattr(
        "tensorrt_llm._torch.distributed.allgather",
        lambda stats, mapping, dim: torch.cat([stats, other_rank]),
    )
    shard = VocabShardedLogits(head, logits[:, :half].contiguous())
    sharded = {"new_tokens": tokens, "new_tokens_lens": lens}
    publish_target_logprobs(sharded, shard, meta, 0)
    expected = _reference(
        logits.cpu(), tokens.cpu(), lens.cpu(), torch.tensor([1.0, 0.7]), 0, width
    )
    torch.testing.assert_close(sharded[OUTPUT_KEY].cpu().double(), expected, atol=2e-4, rtol=1e-5)
    # Shards are not scored under attention DP, nor without the head that says which columns they hold.
    mapping.enable_attention_dp = True
    refused = {"new_tokens": tokens, "new_tokens_lens": lens}
    publish_target_logprobs(refused, shard, meta, 0)
    headless = {"new_tokens": tokens, "new_tokens_lens": lens, "logits_vocab_shard": True}
    publish_target_logprobs(headless, logits, meta, 0)
    # Neither is a logits tensor the scorer can read: an absent input, and an object that is no tensor.
    absent, foreign = ({"new_tokens": tokens, "new_tokens_lens": lens} for _ in range(2))
    publish_target_logprobs(absent, None, meta, 0)
    publish_target_logprobs(foreign, object(), meta, 0)
    for out in (refused, headless, absent, foreign):
        assert OUTPUT_KEY not in out and UNAVAILABLE_KEY in out


@needs_gpu
def test_greedy_request_decodes_the_same_tokens_with_and_without_logprobs(tmp_path: Path):
    """A request that asks for logprobs runs on the sampled variant; its greedy tokens must not change."""
    target_dir = tmp_path / "target"
    draft_dir = tmp_path / "draft"
    hidden_size, intermediate_size = 512, 1024
    num_heads, num_kv_heads, head_dim = 4, 1, 128
    config = LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=4,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=256,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        torch_dtype="bfloat16",
    )
    torch.manual_seed(42)
    hf_model = HFLlamaForCausalLM(config).to(torch.bfloat16)
    with torch.no_grad():
        hf_model.lm_head.weight.mul_(5.0)
    hf_model.save_pretrained(target_dir)
    del hf_model
    config.architectures = ["LlamaForCausalLMEagle3"]
    config.num_hidden_layers = 1
    config.draft_vocab_size = 256
    config.save_pretrained(draft_dir)

    gen = torch.Generator().manual_seed(43)
    dtype = torch.bfloat16
    draft_weights = {
        "fc.weight": torch.randn(hidden_size, hidden_size * 3, generator=gen).to(dtype) * 0.02,
        "midlayer.input_layernorm.weight": torch.ones(hidden_size, dtype=dtype),
        "midlayer.hidden_norm.weight": torch.ones(hidden_size, dtype=dtype),
        "midlayer.post_attention_layernorm.weight": torch.ones(hidden_size, dtype=dtype),
        "midlayer.self_attn.q_proj.weight": torch.randn(
            num_heads * head_dim, hidden_size * 2, generator=gen
        ).to(dtype)
        * 0.02,
        "midlayer.self_attn.k_proj.weight": torch.randn(
            num_kv_heads * head_dim, hidden_size * 2, generator=gen
        ).to(dtype)
        * 0.02,
        "midlayer.self_attn.v_proj.weight": torch.randn(
            num_kv_heads * head_dim, hidden_size * 2, generator=gen
        ).to(dtype)
        * 0.02,
        "midlayer.self_attn.o_proj.weight": torch.randn(
            hidden_size, num_heads * head_dim, generator=gen
        ).to(dtype)
        * 0.02,
        "midlayer.mlp.gate_proj.weight": torch.randn(
            intermediate_size, hidden_size, generator=gen
        ).to(dtype)
        * 0.02,
        "midlayer.mlp.up_proj.weight": torch.randn(
            intermediate_size, hidden_size, generator=gen
        ).to(dtype)
        * 0.02,
        "midlayer.mlp.down_proj.weight": torch.randn(
            hidden_size, intermediate_size, generator=gen
        ).to(dtype)
        * 0.02,
        "norm.weight": torch.ones(hidden_size, dtype=dtype),
    }
    save_file(draft_weights, str(draft_dir / "model.safetensors"))

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
        with LLM(
            model=target_dir,
            speculative_config=Eagle3DecodingConfig(
                speculative_model=draft_dir,
                max_draft_len=3,
                eagle3_layers_to_capture={0, 1, 2},
            ),
            cuda_graph_config=None,
            kv_cache_config=KvCacheConfig(enable_block_reuse=False, max_tokens=2048),
            max_batch_size=8,
            max_seq_len=128,
            max_num_tokens=256,
            skip_tokenizer_init=True,
        ) as llm:
            prompts = [[1, 3 + i, 5 + i, 7 + i, 9 + i] for i in range(8)]
            plain_params = SamplingParams(
                max_tokens=32, temperature=0.0, ignore_eos=True, end_id=-1
            )
            scored_params = SamplingParams(
                max_tokens=32,
                temperature=0.0,
                ignore_eos=True,
                end_id=-1,
                logprobs=0,
                logprobs_simple_format=True,
            )
            plain = [o.outputs[0] for o in llm.generate(prompts, plain_params, use_tqdm=False)]
            scored = [o.outputs[0] for o in llm.generate(prompts, scored_params, use_tqdm=False)]
        del llm
        gc.collect(2)
        torch.cuda.empty_cache()

    for a, b in zip(plain, scored):
        assert a.token_ids == b.token_ids
        assert len(b.logprobs) == len(b.token_ids)


@pytest.mark.cpu_only
def test_first_token_scalar_logprob_converts_to_dict_with_unknown_rank():
    """A scalar score from a speculative context worker keeps its value; its rank is unknown, not 1."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    params = SimpleNamespace(first_gen_log_probs=[-1.2], first_gen_tokens=[7])
    dict_req = SimpleNamespace(py_logprobs_simple_format=False)
    (entry,) = PyExecutor._first_gen_log_probs_in_request_format(dict_req, params)
    assert entry[7].logprob == -1.2 and entry[7].rank is None
