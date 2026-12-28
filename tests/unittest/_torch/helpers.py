# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import math
from types import SimpleNamespace
from typing import Callable, Dict, Iterator, List, Optional, Tuple, TypeVar

import pytest
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import (
    CUDAGraphRunner, CUDAGraphRunnerConfig)
from tensorrt_llm.mapping import Mapping

_T = TypeVar("_T")


def isolate_autotuner_cache(monkeypatch: pytest.MonkeyPatch) -> AutoTuner:
    """Install a fresh AutoTuner singleton for the duration of a test.

    Replacing ``AutoTuner._instance`` isolates all mutable state (profiling
    cache, stats, ``nvmmh_config``, ``_last_capture``, etc.) without enumerating
    private fields and restores the prior singleton automatically on teardown.
    """
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    return tuner


def assert_autotuned(tuner: AutoTuner) -> None:
    """Assert that profiling populated the cache with zero failed tactics."""
    assert len(tuner.profiling_cache) > 0
    assert not any(tuner.stats.failed_profiling_count.values())


def assert_autotuner_cache_hit(tuner: AutoTuner, fn: Callable[[], _T]) -> _T:
    """Run ``fn`` and assert every AutoTuner cache lookup hits."""
    cache = tuner.profiling_cache
    orig_search = cache.search_cache
    lookups: List[Tuple[str, bool]] = []

    def tracked_search(*args, **kwargs):
        custom_op = str(
            args[0] if args else kwargs.get("custom_op", "<unknown>"))
        result = orig_search(*args, **kwargs)
        lookups.append((custom_op, bool(result[0])))
        return result

    cache.search_cache = tracked_search
    try:
        out = fn()
    finally:
        cache.search_cache = orig_search
    misses = [op for op, hit in lookups if not hit]
    assert lookups and not misses, (
        f"Expected AutoTuner cache hits, lookups={lookups}, misses={misses}")
    return out


def ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def align(x: int, y: int) -> int:
    return ceil_div(x, y) * y


def ceil_to_ue8m0(x: torch.Tensor):
    return torch.pow(2.0, torch.ceil(torch.log2(x.abs())))


def per_token_cast_to_fp8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2 and x.size(1) % 128 == 0
    m, n = x.shape
    x_view = x.view(m, -1, 128)
    x_amax = x_view.abs().float().amax(dim=2).view(m, -1).clamp(1e-4)
    return (x_view * (448.0 / x_amax.unsqueeze(2))).to(
        torch.float8_e4m3fn).view(m, n), (x_amax / 448.0).view(m, -1)


def per_block_cast_to_fp8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2
    m, n = x.shape
    x_padded = torch.zeros((ceil_div(m, 128) * 128, ceil_div(n, 128) * 128),
                           dtype=x.dtype,
                           device=x.device)
    x_padded[:m, :n] = x
    x_view = x_padded.view(-1, 128, x_padded.size(1) // 128, 128)
    x_amax = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
    x_scaled = (x_view * (448.0 / x_amax)).to(torch.float8_e4m3fn)
    return x_scaled.view_as(x_padded)[:m, :n].contiguous(), (x_amax /
                                                             448.0).view(
                                                                 x_view.size(0),
                                                                 x_view.size(2))


def per_token_cast_to_fp8_e8m0(
        x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2 and x.size(1) % 128 == 0
    m, n = x.shape
    x_view = x.view(m, -1, 128)
    x_amax = x_view.abs().float().amax(dim=2).view(m, -1).clamp(1e-4)
    sf = ceil_to_ue8m0(x_amax / 448.0)
    return (x_view * (1.0 / sf.unsqueeze(2))).to(torch.float8_e4m3fn).view(
        m, n), sf


def per_block_cast_to_fp8_e8m0(
        x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2 or x.dim() == 3
    squeezed = x.dim() == 2
    if squeezed:
        x = x.unsqueeze(0)

    g, m, n = x.shape
    x_padded = torch.zeros((g, align(m, 128), align(n, 128)),
                           dtype=x.dtype,
                           device=x.device)
    x_padded[:, :m, :n] = x
    x_view = x_padded.view(g, -1, 128, x_padded.size(-1) // 128, 128)
    x_amax = x_view.abs().float().amax(dim=(2, 4), keepdim=True).clamp(1e-4)
    sf = ceil_to_ue8m0(x_amax / 448.0)
    x_scaled = (x_view * (1.0 / sf)).to(torch.float8_e4m3fn)
    x_scaled = x_scaled.view_as(x_padded)[:, :m, :n].contiguous()
    sf = sf.view(x_view.size(0), x_view.size(1), x_view.size(3))

    if squeezed:
        x_scaled = x_scaled.squeeze(0)
        sf = sf.squeeze(0)

    return x_scaled, sf


def calc_diff(x, y):
    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    sim = 2 * (x * y).sum() / denominator
    return 1 - sim


def calc_woq_tolerence(x: torch.Tensor, weight_dtype: torch.dtype):
    # align with woq_assert_near_eq function in tests/unittest/trt/quantization/_utils.py
    if weight_dtype == torch.int8:
        bits_in_type = 8
    elif weight_dtype == torch.quint4x2:
        bits_in_type = 4
    else:
        raise ValueError(f"Unsupported weight dtype: {weight_dtype}")
    quant_range_scale = 1.0 / float(1 << (bits_in_type - 1))
    max_val = torch.max(abs(x)).item()
    atol = (max_val * quant_range_scale) * 1.5  # allow for rounding

    return atol


def reference_moe_torch(x: torch.Tensor,
                        selected_experts: torch.Tensor,
                        final_scales: torch.Tensor,
                        num_experts: int,
                        weights: Dict[str, torch.Tensor],
                        apply_routing_on_input: bool = False) -> torch.Tensor:
    # cast back to the input dtype
    results = torch.zeros_like(x)

    # naive looping over experts
    for expert_id in range(num_experts):
        batch_idx, nth_expert = torch.where(selected_experts == expert_id)
        w1_weight = weights[f"{expert_id}.w1.weight"]
        w2_weight = weights[f"{expert_id}.w2.weight"]
        w3_weight = weights[f"{expert_id}.w3.weight"]
        expert_inputs = x[batch_idx]
        if apply_routing_on_input:
            expert_inputs = expert_inputs * final_scales[batch_idx, nth_expert,
                                                         None]
        output = (F.silu(expert_inputs @ w1_weight.t()) *
                  (expert_inputs @ w3_weight.t())) @ w2_weight.t()
        if not apply_routing_on_input:
            output = output * final_scales[batch_idx, nth_expert, None]
        results[batch_idx] += output

    return results.view_as(x)


def reference_bmm_moe_torch(
        x: torch.Tensor,
        selected_experts: torch.Tensor,
        final_scales: torch.Tensor,
        w3_w1_stacked_weight: torch.Tensor,
        w2_stacked_weight: torch.Tensor,
        apply_routing_on_input: bool = True) -> torch.Tensor:
    """Reference for stacked MoE in TRT-LLM format.

    Args:
        x: (seq_len, hidden_size)
        selected_experts: (seq_len, topk)
        final_scales: (seq_len, topk)
        w3_w1_stacked_weight: (num_experts, 2*intermediate_size, hidden_size) - TRT-LLM format
        w2_stacked_weight: (num_experts, hidden_size, intermediate_size) - TRT-LLM format
    """
    num_experts = w3_w1_stacked_weight.shape[0]
    intermediate_size = w3_w1_stacked_weight.shape[1] // 2
    results = torch.zeros_like(x)

    # Loop over experts (matches reference_moe_torch pattern)
    for expert_id in range(num_experts):
        batch_idx, nth_expert = torch.where(selected_experts == expert_id)
        if len(batch_idx) == 0:
            continue

        # Get weights for this expert (TRT-LLM format)
        gate_up = w3_w1_stacked_weight[expert_id]  # (2*I, H)
        w3_weight = gate_up[:intermediate_size, :]  # (I, H)
        w1_weight = gate_up[intermediate_size:, :]  # (I, H)
        w2_weight = w2_stacked_weight[expert_id]  # (H, I)

        expert_inputs = x[batch_idx]
        if apply_routing_on_input:
            expert_inputs = expert_inputs * final_scales[batch_idx, nth_expert,
                                                         None]

        # Gated MLP computation - TRT-LLM format uses .t()
        output = (F.silu(expert_inputs @ w1_weight.t()) *
                  (expert_inputs @ w3_weight.t())) @ w2_weight.t()

        if not apply_routing_on_input:
            output = output * final_scales[batch_idx, nth_expert, None]

        results[batch_idx] += output

    return results.view_as(x)


def reference_block_scale_moe_torch(
        x: torch.Tensor, selected_experts: torch.Tensor,
        final_scales: torch.Tensor, num_experts: int,
        weights: Dict[str, torch.Tensor]) -> torch.Tensor:
    results = torch.zeros_like(x)

    # naive looping over experts
    for expert_id in range(num_experts):
        batch_idx, nth_expert = torch.where(selected_experts == expert_id)
        w1 = weights[f"{expert_id}.w1.weight"]
        w2 = weights[f"{expert_id}.w2.weight"]
        w3 = weights[f"{expert_id}.w3.weight"]

        w1_fp8, w1_scale = per_block_cast_to_fp8(w1)
        w2_fp8, w2_scale = per_block_cast_to_fp8(w2)
        w3_fp8, w3_scale = per_block_cast_to_fp8(w3)

        x_fp8, x_scale = per_token_cast_to_fp8(x[batch_idx])

        def block_scale_gemm(mat_a: torch.Tensor, mat_scale_a: torch.Tensor,
                             mat_b: torch.Tensor, mat_scale_b: torch.Tensor):
            shape_m, shape_k = mat_a.shape
            shape_n = mat_b.shape[0]
            result = torch.zeros((shape_m, shape_n), dtype=torch.float32).cuda()

            for m in range(shape_m):
                for n in range(shape_n):
                    for k in range(0, shape_k, 128):
                        scale_factor = mat_scale_a[m, k //
                                                   128] * mat_scale_b[n // 128,
                                                                      k // 128]
                        tile_a = mat_a[m, k:k + 128]
                        tile_b = mat_b[n, k:k + 128]
                        tile_d = torch.dot(tile_a.float(), tile_b.float())
                        result[
                            m,
                            n] += scale_factor.cuda() * tile_d.cuda().float()

            result_bf16 = result.bfloat16()

            return result_bf16

        # gemm1
        fc3_output = block_scale_gemm(x_fp8, x_scale, w1_fp8, w1_scale)
        gate_output = F.silu(fc3_output)
        fc1_output = block_scale_gemm(x_fp8, x_scale, w3_fp8, w3_scale)
        act_output = gate_output * fc1_output
        # gemm2
        act_fp8, act_scale = per_token_cast_to_fp8(act_output)
        output = block_scale_gemm(act_fp8, act_scale, w2_fp8, w2_scale)

        results[batch_idx] += final_scales[batch_idx, nth_expert, None] * output

    return results.view_as(x)


def create_mock_cuda_graph_runner(
        batch_size: int,
        use_mrope: bool = False,
        max_num_tokens: int = 1,
        static_input_ids: Optional[torch.Tensor] = None,
        static_position_ids: Optional[torch.Tensor] = None,
        num_seq_slots: Optional[int] = None):
    if num_seq_slots is None:
        num_seq_slots = batch_size
    config = CUDAGraphRunnerConfig(use_cuda_graph=True,
                                   cuda_graph_padding_enabled=False,
                                   cuda_graph_batch_sizes=[batch_size],
                                   max_cuda_graph_batch_size=batch_size,
                                   batch_size=batch_size,
                                   max_beam_width=1,
                                   max_num_tokens=max_num_tokens,
                                   num_seq_slots=num_seq_slots,
                                   use_mrope=use_mrope,
                                   spec_config=None,
                                   enable_attention_dp=False,
                                   original_max_total_draft_tokens=0,
                                   is_encoder_decoder=False,
                                   mapping=Mapping(),
                                   dist=None,
                                   static_input_ids=static_input_ids,
                                   static_position_ids=static_position_ids)
    return CUDAGraphRunner(config)


def make_stand_in_multimodal_model(owner_cls: type, decoder_cls: type,
                                   body: torch.nn.Module) -> torch.nn.Module:
    """A multimodal wrapper and language model of real classes around a stand-in body."""
    decoder = object.__new__(decoder_cls)
    torch.nn.Module.__init__(decoder)
    decoder.model = body
    model = object.__new__(owner_cls)
    torch.nn.Module.__init__(model)
    model.llm = decoder
    model.model_config = SimpleNamespace(disable_mm_encoder=False,
                                         extra_attrs={})
    return model


def check_breakable_prefill_startup(model: torch.nn.Module) -> None:
    """Check whether the engine accepts this model for breakable prefill."""
    from tensorrt_llm._torch.pyexecutor.model_engine import ModelEngine
    from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

    engine = object.__new__(ModelEngine)
    engine.model = model
    engine.mapping = SimpleNamespace(pp_size=1)
    engine.llm_args = SimpleNamespace(
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
        disable_mm_encoder=False)
    engine._validate_breakable_cuda_graph_compatibility()


def make_breakable_prefill_runner(model: torch.nn.Module,
                                  num_tokens: int,
                                  *,
                                  enable_attention_dp: bool = False,
                                  tp_size: int = 1,
                                  dist=None):
    """The decoder runner's breakable prefill graph runner for ``model``."""
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder import \
        DecoderRunner
    from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

    decoder_runner = object.__new__(DecoderRunner)
    decoder_runner._model = model
    decoder_runner._dist = dist
    decoder_runner._moe_load_balancer = None
    decoder_runner._mapping = SimpleNamespace(tp_size=tp_size)
    decoder_runner._config = SimpleNamespace(
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.BREAKABLE,
        prefill_cuda_graph_num_tokens=[num_tokens],
        enable_attention_dp=enable_attention_dp)
    return decoder_runner._initialize_breakable_cuda_graph_runner()


def check_stand_in_body_replay(runner, body: torch.nn.Module, inputs: dict,
                               steps: List[Callable[[dict], torch.Tensor]],
                               num_tokens: int) -> None:
    """Capture ``body(**inputs)`` for one bucket. Each step then changes ``inputs``
    in place and returns the expected output; the replay must match it exactly
    without running the body eagerly."""

    def outer():
        return body(**inputs)

    def engine_forward():
        if runner.is_capturing:
            return runner.capture_model_body(outer)
        return outer()

    try:
        assert runner.capture(num_tokens, engine_forward)
        calls_after_capture = body.forward_calls
        for step in steps:
            expected = step(inputs)
            actual = runner.execute(num_tokens, engine_forward)
            torch.cuda.synchronize()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert body.forward_calls == calls_after_capture
    finally:
        runner.clear()


def check_breakable_prefill_replay(model: torch.nn.Module, extra_attrs: dict,
                                   forward: Callable[[dict], torch.Tensor],
                                   steps: List[dict], num_tokens: int) -> None:
    """Capture the language-model body of a multimodal model for one breakable
    prefill bucket on ``steps[0]``, then replay it on each later step.

    ``forward(inputs)`` runs the outer forward on one step's inputs. Each step
    must change the eager output, and each replay must run the captured graph
    and match the eager output exactly.
    """
    from tensorrt_llm._torch.utils import model_extra_attrs

    check_breakable_prefill_startup(model)
    runner = make_breakable_prefill_runner(model, num_tokens)
    assert runner.stages_inputs
    replay_calls = []
    replay = runner.replay

    def counted_replay(replay_num_tokens):
        replay_calls.append(replay_num_tokens)
        return replay(replay_num_tokens)

    runner.replay = counted_replay

    def fresh(inputs):
        # Bodies add residuals into inputs_embeds in place; give each call its own tensors.
        return {
            key: value.clone() if isinstance(value, torch.Tensor) else value
            for key, value in inputs.items()
        }

    current = fresh(steps[0])

    def engine_forward():
        if runner.is_capturing:
            return runner.capture_model_body(lambda: forward(current))
        return forward(current)

    with model_extra_attrs(extra_attrs):
        try:
            assert runner.capture(num_tokens, engine_forward)
            previous = forward(fresh(steps[0]))
            for index, inputs in enumerate(steps[1:], start=1):
                expected = forward(fresh(inputs))
                assert not torch.equal(expected, previous)
                previous = expected
                current = fresh(inputs)
                actual = runner.execute(num_tokens, engine_forward)
                torch.cuda.synchronize()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                assert replay_calls == [num_tokens] * index
        finally:
            runner.clear()


def dspark_markov_chain_logits_reference(base_logits: torch.Tensor,
                                         first_prev_tokens: torch.Tensor,
                                         markov_w1: torch.Tensor,
                                         markov_w2: torch.Tensor,
                                         argmax_fn=None) -> torch.Tensor:
    """Eager DSpark vanilla-Markov chain on raw tensors; the biased logits only.

    The reference for the fused chain (``vocab_parallel.markov_chain_logits``).
    ``markov_w2`` may be sliced to one TP rank's vocab shard; ``argmax_fn``
    then maps a shard-local row to its full-vocab token id.
    """
    from tensorrt_llm._torch.models.modeling_speculative import (
        dspark_markov_chain, dspark_markov_step_bias)

    def _step_bias(prev_tokens, step_hidden):
        del step_hidden
        return dspark_markov_step_bias(prev_tokens, markov_w1, markov_w2)

    _, corrected = dspark_markov_chain(base_logits,
                                       first_prev_tokens,
                                       _step_bias,
                                       next_token_fn=argmax_fn,
                                       cast_bias_to_logits=True)
    return corrected


@triton.jit
def _gumbel_scores_kernel(logits_ptr, temp_ptr, seed_ptr, out_ptr, vocab,
                          BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = cols < vocab
    x = tl.load(logits_ptr + row * vocab + cols, mask=ok,
                other=0.0).to(tl.float32)
    u = tl.rand(tl.load(seed_ptr), row * vocab + cols)
    u = tl.minimum(tl.maximum(u, 1e-12), 0.99999994)
    x = x / tl.load(temp_ptr + row) - tl.log(-tl.log(u))
    tl.store(out_ptr + row * vocab + cols, x, mask=ok)


def gumbel_max_reference(logits: torch.Tensor, temperatures: torch.Tensor,
                         seed: torch.Tensor,
                         greedy_threshold: float) -> torch.Tensor:
    """Temperature samples (int32 [rows]) of ``logits`` [rows, vocab] by
    Gumbel-max with the noise ``TPKeyExchange.argmax_logits`` draws:
    ``tl.rand(seed, row * vocab + token)`` for ``seed`` (int64 [1]). Rows below
    ``greedy_threshold`` take the argmax."""
    rows, vocab = logits.shape
    scores = torch.empty((rows, vocab),
                         dtype=torch.float32,
                         device=logits.device)
    block = 1024
    grid = (rows, triton.cdiv(vocab, block))
    _gumbel_scores_kernel[grid](logits.contiguous(),
                                temperatures,
                                seed,
                                scores,
                                vocab,
                                BLOCK=block)
    sampled = temperatures >= greedy_threshold
    return torch.where(sampled, scores.argmax(-1),
                       logits.float().argmax(-1)).to(torch.int32)


@triton.jit
def _fast_gumbel_score(logits_ptr, out_ptr, row, vocab, cols, u, inv_t):
    ok = cols < vocab
    x = tl.load(logits_ptr + row * vocab + cols, mask=ok,
                other=0.0).to(tl.float32)
    u = tl.minimum(tl.maximum(u, 1e-12), 0.99999994)
    tl.store(out_ptr + row * vocab + cols,
             x * inv_t - tl.log(-tl.log(u)),
             mask=ok)


@triton.jit
def _fast_gumbel_scores_kernel(logits_ptr, temp_ptr, seed_ptr, out_ptr, vocab,
                               BLOCK: tl.constexpr):
    row = tl.program_id(0)
    n = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    u0, u1, u2, u3 = tl.rand4x(tl.load(seed_ptr), row * (vocab // 4) + n)
    inv_t = 1.0 / tl.load(temp_ptr + row).to(tl.float32)
    # Entry 4 * n + j takes Philox word (0, 2, 1, 3)[j].
    _fast_gumbel_score(logits_ptr, out_ptr, row, vocab, 4 * n, u0, inv_t)
    _fast_gumbel_score(logits_ptr, out_ptr, row, vocab, 4 * n + 1, u2, inv_t)
    _fast_gumbel_score(logits_ptr, out_ptr, row, vocab, 4 * n + 2, u1, inv_t)
    _fast_gumbel_score(logits_ptr, out_ptr, row, vocab, 4 * n + 3, u3, inv_t)


def fast_gumbel_max_reference(logits: torch.Tensor, temperatures: torch.Tensor,
                              seed: torch.Tensor,
                              greedy_threshold: float) -> torch.Tensor:
    """As ``gumbel_max_reference`` with the noise of ``TPKeyExchange``'s
    ``fast_gumbel`` kernel: entry ``4 * n + j`` of ``row`` takes word
    ``(0, 2, 1, 3)[j]`` of ``philox(seed, row * vocab / 4 + n)``, scaled logits
    ``x * (1 / T)``."""
    rows, vocab = logits.shape
    assert vocab % 4 == 0
    scores = torch.empty((rows, vocab),
                         dtype=torch.float32,
                         device=logits.device)
    block = 256
    grid = (rows, triton.cdiv(vocab // 4, block))
    _fast_gumbel_scores_kernel[grid](logits.contiguous(),
                                     temperatures,
                                     seed,
                                     scores,
                                     vocab,
                                     BLOCK=block)
    sampled = temperatures >= greedy_threshold
    return torch.where(sampled, scores.argmax(-1),
                       logits.float().argmax(-1)).to(torch.int32)


def triton_num_compiled(kernel) -> int:
    """Specializations of a ``triton.jit`` kernel compiled in this process.

    A launch that raises the count compiled a new variant of the kernel. Skips
    the calling test when this Triton does not expose the per-device caches.
    """
    caches = getattr(kernel, "device_caches", None)
    if caches is None:
        pytest.skip("this Triton has no JITFunction.device_caches")
    return sum(len(cache[0]) for cache in caches.values())


_COPY_BLOCK = 1024


@triton.jit
def _late_copy_kernel(src_ptr, dst_ptr, n, delay_ns, BLOCK: tl.constexpr):
    # Releases its PDL dependents at entry, then copies after ~delay_ns.
    tl.extra.cuda.gdc_launch_dependents()
    t0 = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;",
                                   "=l", [],
                                   dtype=tl.int64,
                                   is_pure=False,
                                   pack=1)
    t = t0
    while t - t0 < delay_ns:
        t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;",
                                      "=l", [],
                                      dtype=tl.int64,
                                      is_pure=False,
                                      pack=1)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=mask), mask=mask)


@triton.jit
def _copy_without_wait_kernel(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=mask), mask=mask)


def _check_copy_operands(src: torch.Tensor, dst: torch.Tensor) -> None:
    assert src.is_contiguous() and dst.is_contiguous()
    assert src.dtype == dst.dtype and src.numel() == dst.numel()


def late_copy(src: torch.Tensor, dst: torch.Tensor, delay_ns: int) -> None:
    """``dst.copy_(src)`` by a kernel that releases a PDL-launched successor at
    entry and stores ``dst`` only ~``delay_ns`` later: a successor that reads
    ``dst`` before its griddepcontrol.wait sees the old values."""
    _check_copy_operands(src, dst)
    _late_copy_kernel[(triton.cdiv(src.numel(),
                                   _COPY_BLOCK), )](src,
                                                    dst,
                                                    src.numel(),
                                                    delay_ns,
                                                    BLOCK=_COPY_BLOCK)


def copy_without_wait(src: torch.Tensor, dst: torch.Tensor) -> None:
    """``dst.copy_(src)`` launched as a PDL dependent that never executes
    griddepcontrol.wait: right after ``late_copy`` into ``src``, it reads the
    values ``src`` held before that copy's delayed stores."""
    _check_copy_operands(src, dst)
    _copy_without_wait_kernel[(triton.cdiv(src.numel(), _COPY_BLOCK), )](
        src,
        dst,
        src.numel(),
        BLOCK=_COPY_BLOCK,
        # pyrefly: ignore [unexpected-keyword]
        launch_pdl=True)


def chi_square(counts: torch.Tensor,
               probs: torch.Tensor,
               z: float = 5.0) -> Tuple[float, float]:
    """Pearson statistic of ``counts`` against ``probs`` and its critical value
    at ``z`` standard deviations (Wilson-Hilferty; z = 5 rejects a correct
    sampler with probability 3e-7).

    Tokens of at least 5 expected draws keep their own bin. The others are
    grouped in index order into consecutive bins of at least 5 expected draws
    each (a short tail joins the last group), so a nearly uniform
    distribution over many tokens is still tested on many bins.
    """
    expected = probs.double() * counts.sum()
    big = expected >= 5
    obs, exp = list(counts[big].double().tolist()), list(expected[big].tolist())
    group_obs = group_exp = 0.0
    small_obs, small_exp = [], []
    for o, e in zip(counts[~big].double().tolist(), expected[~big].tolist()):
        group_obs += o
        group_exp += e
        if group_exp >= 5:
            small_obs.append(group_obs)
            small_exp.append(group_exp)
            group_obs = group_exp = 0.0
    if small_exp:
        small_obs[-1] += group_obs
        small_exp[-1] += group_exp
    elif exp:
        obs[-1] += group_obs
        exp[-1] += group_exp
    else:
        small_obs, small_exp = [group_obs], [group_exp]
    obs = torch.tensor(obs + small_obs, dtype=torch.float64)
    exp = torch.tensor(exp + small_exp, dtype=torch.float64)
    stat = float(((obs - exp)**2 / exp).sum())
    dof = obs.numel() - 1
    if dof == 0:  # a single bin holds every draw: nothing to test
        return stat, 1.0
    crit = dof * (1 - 2 / (9 * dof) + z * math.sqrt(2 / (9 * dof)))**3
    return stat, crit


class CollectiveChecks:
    """Record rank-local assertion failures until after collective cleanup.

    Raising inside a lockstep GPU-exchange loop strands peer ranks inside the
    next collective or barrier. Record checks during the loop, run the normal
    barrier and close calls, then call ``raise_if_failed()``.
    """

    def __init__(self, rank: int) -> None:
        self._rank = rank
        self._failures: List[str] = []

    def require(self, cond: object, detail: object = "") -> bool:
        ok = bool(cond)
        if not ok:
            self._failures.append(f"rank {self._rank}: {detail}")
        return ok

    def assert_close(self, *args, **kwargs) -> bool:
        try:
            torch.testing.assert_close(*args, **kwargs)
            return True
        except AssertionError as exc:
            self._failures.append(f"rank {self._rank}: {exc}")
            return False

    def raises(self,
               exc_type,
               match: Optional[str],
               fn: Callable[[], object],
               detail: object = "") -> bool:
        try:
            with pytest.raises(exc_type, match=match):
                fn()
            return True
        except (AssertionError, pytest.fail.Exception) as exc:
            msg = f"{detail}: {exc}" if detail else str(exc)
            self._failures.append(f"rank {self._rank}: {msg}")
            return False

    def raise_if_failed(self) -> None:
        if self._failures:
            raise AssertionError("; ".join(self._failures))


@contextlib.contextmanager
def collective_checks(
    rank: int,
    *,
    barrier: Optional[Callable[[], object]] = None,
    close: Optional[Callable[[], object]] = None,
    sync_cuda: bool = True,
) -> Iterator[CollectiveChecks]:
    """Yield a ``CollectiveChecks`` and run collective cleanup before raising.

    On a normal exit from the ``with`` block, synchronize CUDA when requested,
    run ``barrier`` and ``close``, then raise any recorded check failures. An
    unexpected exception raised inside the ``with`` block or in
    ``torch.cuda.synchronize()`` propagates immediately without running
    ``barrier``. Peer ranks then wait in their next exchange, MPI collective,
    or the epilogue ``barrier`` until ``pytest-timeout`` fires. Under a
    module-scoped worker pool, that timeout can land on a later test in the
    module. Each suite's worker wrapper prints the traceback, not this helper.
    """
    checks = CollectiveChecks(rank)
    yield checks
    if sync_cuda:
        torch.cuda.synchronize()
    if barrier is not None:
        barrier()
    if close is not None:
        close()
    checks.raise_if_failed()
