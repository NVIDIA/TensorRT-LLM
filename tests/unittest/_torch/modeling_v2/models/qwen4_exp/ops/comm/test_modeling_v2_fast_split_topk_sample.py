# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit and GPU tests for ``mv2_qwen4_exp::fast_sample_from_logits`` and ``custom.py`` routing."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.pyexecutor.sampler.ops import custom as sampler_custom
from tensorrt_llm._torch.pyexecutor.sampler.ops.custom import (
    fused_compute_probs_from_logits,
    fused_sample_from_logits,
)

VOCAB_SIZE = 248320
INT32_MAX = (1 << 31) - 1


def _skip_unless_served_gpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if not archs.served(torch.cuda.get_device_capability()):
        pytest.skip("qwen4_exp native ops target SM103/SM107")


def _load_fast_op():
    _skip_unless_served_gpu()
    from tensorrt_llm._torch.modeling_v2._native import load_family_ops

    native_ops = load_family_ops(
        "tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.comm.logits_allgather__lm_head"
    )
    assert hasattr(native_ops, "fast_sample_from_logits")
    native_ops.fast_sample_warmup(torch.cuda.current_device())
    return native_ops.fast_sample_from_logits


def test_fast_sample_registration_and_meta_fake(monkeypatch) -> None:
    """Unregistered state leaves stock ``fused_sample_from_logits`` untouched; registering
    dispatches eligible shapes ``[1..32, >=65536]`` and registers Meta fakes cleanly."""
    fast_op = _load_fast_op()
    calls = {"fast": 0, "stock": 0}
    orig_stock = torch.ops.trtllm.fused_sample_from_logits

    def spy_fast(*args):
        calls["fast"] += 1
        return fast_op(*args)

    def spy_stock(*args):
        calls["stock"] += 1
        return orig_stock(*args)

    monkeypatch.setattr(torch.ops.trtllm, "fused_sample_from_logits", spy_stock)

    logits = torch.randn(4, VOCAB_SIZE, device="cuda", dtype=torch.float32)
    temps = torch.ones(4, device="cuda", dtype=torch.float32)
    top_ks = torch.full((4,), 20, device="cuda", dtype=torch.int32)
    top_ps = torch.full((4,), 0.95, device="cuda", dtype=torch.float32)
    min_ps = torch.zeros(4, device="cuda", dtype=torch.float32)

    sampler_custom.register_fast_top_k_sampler(None)
    _ = fused_sample_from_logits(logits, temps, top_ks, top_ps, min_ps)
    assert calls == {"fast": 0, "stock": 1}

    sampler_custom.register_fast_top_k_sampler(spy_fast)
    try:
        _ = fused_sample_from_logits(logits, temps, top_ks, top_ps, min_ps)
        assert calls == {"fast": 1, "stock": 1}

        # Ineligible shapes stay on stock even when registered.
        small_vocab = torch.randn(4, 32768, device="cuda", dtype=torch.float32)
        _ = fused_sample_from_logits(small_vocab, temps, top_ks, top_ps, min_ps)
        assert calls == {"fast": 1, "stock": 2}

        wide_rows = torch.randn(33, VOCAB_SIZE, device="cuda", dtype=torch.float32)
        temps33 = torch.ones(33, device="cuda", dtype=torch.float32)
        top_ks33 = torch.full((33,), 20, device="cuda", dtype=torch.int32)
        top_ps33 = torch.full((33,), 0.95, device="cuda", dtype=torch.float32)
        min_ps33 = torch.zeros(33, device="cuda", dtype=torch.float32)
        _ = fused_sample_from_logits(wide_rows, temps33, top_ks33, top_ps33, min_ps33)
        assert calls == {"fast": 1, "stock": 3}
    finally:
        sampler_custom.unregister_fast_top_k_sampler(spy_fast)

    assert sampler_custom._fast_sample_fn is None

    # Meta fake check for torch.compile / FakeTensor tracing.
    meta_logits = torch.empty((7, VOCAB_SIZE), device="meta", dtype=torch.float32)
    meta_f32 = torch.empty((7,), device="meta", dtype=torch.float32)
    meta_i32 = torch.empty((7,), device="meta", dtype=torch.int32)
    meta_out = fast_op(meta_logits, meta_f32, meta_i32, meta_f32, meta_f32, None, None)
    assert meta_out.device.type == "meta"
    assert meta_out.shape == (7,)
    assert meta_out.dtype == torch.int32


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mode", ["temp_zero_no_topk", "temp_zero_topk20", "topk_one"])
def test_fast_sample_greedy_bitwise_identical_1_to_16(dtype: torch.dtype, mode: str) -> None:
    """Greedy sampling (``temp=0`` and ``top_k=1``, including BF16/FP16 tied maxima) is 100%
    bitwise identical to stock ``fused_sample_from_logits`` across ``[1..16, 248320]``."""
    fast_op = _load_fast_op()
    stock_op = torch.ops.trtllm.fused_sample_from_logits

    gen = torch.Generator(device="cuda").manual_seed(20261213)
    base_logits = torch.randn(
        (16, VOCAB_SIZE), generator=gen, device="cuda", dtype=torch.float32
    ).to(dtype)
    # Force an explicit exact multi-way tie at the row maximum on row 0 across distant splits.
    row0_max = base_logits[0].max()
    base_logits[0, 17] = row0_max
    base_logits[0, 199999] = row0_max

    seed = torch.tensor([987654321], device="cuda", dtype=torch.int64)
    offset = torch.tensor([42], device="cuda", dtype=torch.int64)

    for rows in range(1, 17):
        logits = base_logits[:rows].contiguous()
        if mode == "temp_zero_no_topk":
            temps = torch.zeros(rows, device="cuda", dtype=torch.float32)
            top_ks = torch.full((rows,), INT32_MAX, device="cuda", dtype=torch.int32)
        elif mode == "temp_zero_topk20":
            temps = torch.zeros(rows, device="cuda", dtype=torch.float32)
            top_ks = torch.full((rows,), 20, device="cuda", dtype=torch.int32)
        else:
            temps = torch.full((rows,), 0.8, device="cuda", dtype=torch.float32)
            top_ks = torch.ones(rows, device="cuda", dtype=torch.int32)
        top_ps = torch.full((rows,), 0.95, device="cuda", dtype=torch.float32)
        min_ps = torch.zeros(rows, device="cuda", dtype=torch.float32)

        got = fast_op(logits, temps, top_ks, top_ps, min_ps, seed, offset)
        ref = stock_op(logits, temps, top_ks, top_ps, min_ps, seed, offset, 0.0)
        assert torch.equal(got, ref), (
            f"mismatch at rows={rows}, dtype={dtype}, mode={mode}: {got} vs {ref}"
        )


def test_fast_sample_topk20_topp095_exact_support_and_distribution() -> None:
    """On ``top_k=20, top_p=0.95`` (random, BF16-widened, and adversarially sorted logits),
    every sampled token belongs to the exact reference support and empirical frequencies match
    ``fused_compute_probs_from_logits``."""
    fast_op = _load_fast_op()
    gen = torch.Generator(device="cuda").manual_seed(777)

    # Row 0: peaked FP32 widened from BF16 (Qwen4 LM-head pattern).
    # Row 1: smooth top-20 where top-p=0.95 trims the tail of top-20.
    # Row 2: adversarial ascending-sorted logits (top-64 concentrated in split 31 & few threads).
    # Row 3: flat all-zero logits (triggers exact tie-overflow fallback to stock).
    logits = torch.randn((4, VOCAB_SIZE), generator=gen, device="cuda", dtype=torch.float32) * 1.5
    logits[0] = logits[0].bfloat16().float()
    top_ids_0 = torch.tensor(
        [503, 12004, 88123, 154321, 240001, 199000, 77777, 33333], device="cuda"
    )
    logits[0, top_ids_0] = (
        torch.tensor([14.5, 14.0, 13.5, 13.0, 12.8, 12.5, 12.0, 11.5], device="cuda")
        .bfloat16()
        .float()
    )

    logits[1].fill_(-20.0)
    top_ids_1 = torch.arange(20, device="cuda") * 11113 % VOCAB_SIZE
    logits[1, top_ids_1] = torch.linspace(4.0, 1.5, 20, device="cuda")

    logits[2] = torch.linspace(-50.0, 5.0, VOCAB_SIZE, device="cuda")
    logits[2, -20:] = torch.linspace(6.0, 9.5, 20, device="cuda")

    logits[3].zero_()

    temps = torch.ones(4, device="cuda", dtype=torch.float32)
    top_ks = torch.full((4,), 20, device="cuda", dtype=torch.int32)
    top_ps = torch.full((4,), 0.95, device="cuda", dtype=torch.float32)
    min_ps = torch.zeros(4, device="cuda", dtype=torch.float32)

    ref_probs = fused_compute_probs_from_logits(logits, temps, top_ks, top_ps, min_ps)

    # Row 3 (all-zeros tie overflow) must fall back to stock and match bit-for-bit.
    s1 = torch.tensor([12345], device="cuda", dtype=torch.int64)
    o1 = torch.tensor([99], device="cuda", dtype=torch.int64)
    got_once = fast_op(logits, temps, top_ks, top_ps, min_ps, s1, o1)
    ref_once = torch.ops.trtllm.fused_sample_from_logits(
        logits, temps, top_ks, top_ps, min_ps, s1, o1
    )
    assert int(got_once[3].item()) == int(ref_once[3].item())

    # Monte Carlo over rows 0..2: batch 8 copies per call x 2500 calls = 20,000 independent draws/row.
    batch_rep = 8
    trials = 2500
    total_draws = batch_rep * trials
    for r in range(3):
        row_logits = logits[r : r + 1].expand(batch_rep, VOCAB_SIZE).contiguous()
        r_temps = temps[r : r + 1].expand(batch_rep).contiguous()
        r_top_ks = top_ks[r : r + 1].expand(batch_rep).contiguous()
        r_top_ps = top_ps[r : r + 1].expand(batch_rep).contiguous()
        r_min_ps = min_ps[r : r + 1].expand(batch_rep).contiguous()

        seeds = torch.full((batch_rep,), 314159 + r, device="cuda", dtype=torch.int64)
        base_off = torch.arange(batch_rep, device="cuda", dtype=torch.int64)
        counts = torch.zeros(VOCAB_SIZE, device="cuda", dtype=torch.int64)
        samples = []
        for t in range(trials):
            offs = base_off + t * batch_rep
            out = fast_op(row_logits, r_temps, r_top_ks, r_top_ps, r_min_ps, seeds, offs)
            samples.append(out)
        all_drawn = torch.cat(samples).to(torch.int64)
        counts.scatter_add_(0, all_drawn, torch.ones_like(all_drawn))

        p_ref = ref_probs[r]
        support_mask = p_ref > 0.0
        # Zero draws outside exact reference support.
        outside_draws = int(counts[~support_mask].sum().item())
        assert outside_draws == 0, (
            f"row {r} drew {outside_draws} tokens outside exact top-k/top-p support"
        )

        # Every support element with non-trivial mass (> 0.005) is visited, and L1/Linf error is tiny.
        emp = counts.float() / float(total_draws)
        l1 = float((emp - p_ref).abs().sum().item())
        linf = float((emp - p_ref).abs().max().item())
        assert l1 < 0.03, f"row {r} empirical L1={l1:.4f} exceeds 0.03"
        assert linf < 0.015, f"row {r} empirical Linf={linf:.4f} exceeds 0.015"
        significant = p_ref > 0.005
        assert bool((counts[significant] > 0).all().item()), f"row {r} missed support tokens"


def test_fast_sample_fallback_rows_and_mixed_batch_bitwise_identical() -> None:
    """Fallback rows (``top_k=0``, ``top_k=100``, ``min_p=0.1``, ``+-inf``/``NaN``) and mixed
    batches are 100% bitwise identical to stock ``fused_sample_from_logits``."""
    fast_op = _load_fast_op()
    stock_op = torch.ops.trtllm.fused_sample_from_logits

    gen = torch.Generator(device="cuda").manual_seed(424242)
    # 8-row mixed batch:
    # row 0: top_k=0 (disabled)
    # row 1: top_k=INT32_MAX (disabled sentinel)
    # row 2: top_k=64 (> 32 fallback)
    # row 3: top_k=20, min_p=0.1 (min_p fallback)
    # row 4: top_k=20, top_p=0.95 (fast path!)
    # row 5: top_k=1, temp=1.0 (fast greedy!)
    # row 6: contains +inf
    # row 7: contains NaN
    logits = torch.randn((8, VOCAB_SIZE), generator=gen, device="cuda", dtype=torch.float32)
    logits[6, 12345] = float("inf")
    logits[7, 54321] = float("nan")

    temps = torch.tensor(
        [1.0, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], device="cuda", dtype=torch.float32
    )
    top_ks = torch.tensor([0, INT32_MAX, 64, 20, 20, 1, 20, 20], device="cuda", dtype=torch.int32)
    top_ps = torch.tensor(
        [0.9, 0.95, 0.95, 0.95, 0.95, 1.0, 0.95, 0.95], device="cuda", dtype=torch.float32
    )
    min_ps = torch.tensor(
        [0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0], device="cuda", dtype=torch.float32
    )

    seeds = torch.arange(1000, 1008, device="cuda", dtype=torch.int64)
    offsets = torch.arange(50, 58, device="cuda", dtype=torch.int64)

    for step in range(20):
        cur_off = offsets + step * 10
        got = fast_op(logits, temps, top_ks, top_ps, min_ps, seeds, cur_off)
        ref = stock_op(logits, temps, top_ks, top_ps, min_ps, seeds, cur_off)
        # Rows 0, 1, 2, 3, 5, 6, 7 must match stock bit-for-bit on every draw.
        exact_rows = [0, 1, 2, 3, 5, 6, 7]
        assert torch.equal(got[exact_rows], ref[exact_rows]), (
            f"step {step} fallback mismatch: {got[exact_rows]} vs {ref[exact_rows]}"
        )
        # Row 4 (fast path) must land in reference support.
        ref_p4 = fused_compute_probs_from_logits(
            logits[4:5], temps[4:5], top_ks[4:5], top_ps[4:5], min_ps[4:5]
        )[0]
        assert float(ref_p4[int(got[4].item())].item()) > 0.0


@pytest.mark.parametrize("num_rows", [4, 8])
def test_fast_sample_cuda_graph_capture_and_replay_zero_allocs(num_rows: int) -> None:
    """CUDA graph capture of ``qwen4_fast_sample_from_logits`` performs zero workspace/segment
    allocations and replays match eager execution bit-for-bit across dynamic logit/RNG updates."""
    fast_op = _load_fast_op()
    gen = torch.Generator(device="cuda").manual_seed(9000 + num_rows)

    static_logits = torch.randn(
        (num_rows, VOCAB_SIZE), generator=gen, device="cuda", dtype=torch.float32
    )
    temps = torch.ones(num_rows, device="cuda", dtype=torch.float32)
    top_ks = torch.full((num_rows,), 20, device="cuda", dtype=torch.int32)
    top_ps = torch.full((num_rows,), 0.95, device="cuda", dtype=torch.float32)
    min_ps = torch.zeros(num_rows, device="cuda", dtype=torch.float32)
    seeds = torch.full((num_rows,), 777777, device="cuda", dtype=torch.int64)
    offsets = torch.arange(num_rows, device="cuda", dtype=torch.int64)

    pool = torch.cuda.graph_pool_handle()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            _ = fast_op(static_logits, temps, top_ks, top_ps, min_ps, seeds, offsets)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    # Warm up `pool` and measure PyTorch's exact allocation count for capturing a single
    # `[num_rows]` int32 output allocation on an already-warmed graph pool (PyTorch's
    # `torch.cuda.graph` context manager allocates internal stream-warmup tensors per capture).
    warmup_graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side):
        with torch.cuda.graph(warmup_graph, pool=pool, stream=side):
            _ = torch.empty((num_rows,), device="cuda", dtype=torch.int32)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    stats_ref0 = torch.cuda.memory_stats()
    ref_graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side):
        with torch.cuda.graph(ref_graph, pool=pool, stream=side):
            _ = torch.empty((num_rows,), device="cuda", dtype=torch.int32)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    stats_ref1 = torch.cuda.memory_stats()
    one_output_capture_allocs = (
        stats_ref1["allocation.all.allocated"] - stats_ref0["allocation.all.allocated"]
    )
    assert 1 <= one_output_capture_allocs <= 3

    stats_before = torch.cuda.memory_stats()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side):
        with torch.cuda.graph(graph, pool=pool, stream=side):
            graph_out = fast_op(static_logits, temps, top_ks, top_ps, min_ps, seeds, offsets)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    stats_mid = torch.cuda.memory_stats()

    # Only the 1 returned output tensor is allocated by `fast_op` (0 workspace/segment allocations).
    assert (
        stats_mid["allocation.all.allocated"] - stats_before["allocation.all.allocated"]
        == one_output_capture_allocs
    )
    assert stats_mid["segment.all.allocated"] == stats_before["segment.all.allocated"]
    assert stats_mid["num_alloc_retries"] == stats_before["num_alloc_retries"]

    # A second capture sharing the warmed graph pool allocates 0 new segments.
    graph2 = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side):
        with torch.cuda.graph(graph2, pool=pool, stream=side):
            _ = fast_op(static_logits, temps, top_ks, top_ps, min_ps, seeds, offsets)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    stats_after = torch.cuda.memory_stats()
    assert stats_after["segment.all.allocated"] == stats_mid["segment.all.allocated"]

    for step in range(5):
        new_logits = torch.randn(
            (num_rows, VOCAB_SIZE), generator=gen, device="cuda", dtype=torch.float32
        )
        static_logits.copy_(new_logits)
        offsets.add_(17)
        graph.replay()
        torch.cuda.synchronize()
        got = graph_out.clone()
        eager = fast_op(new_logits, temps, top_ks, top_ps, min_ps, seeds, offsets)
        assert torch.equal(got, eager), f"replay step {step} differed from eager: {got} vs {eager}"
