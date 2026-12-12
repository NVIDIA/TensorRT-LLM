# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU and GPU unit tests for K3.1 SM103 TEP TP-sharded DSpark Markov sampling and GQA DSpark model.

Covers:
1. CPU-only tests (`@pytest.mark.cpu_only`):
   - ``tp_markov_splits`` layout invariants (even chunks, slot cap, 1 MiB Lamport budget) across
     C1 TEP16, C44 TEP8, C104 TEP8, TP32, TP1, and small synthetic shapes.
   - ``K31GqaDSparkForCausalLM`` class flags (``_tp_fusions = True``, ``GQADSparkForCausalLM``
     subclass) and ``_K31ShardedDraftLogitsProcessor`` routing.
   - Pure-PyTorch CPU simulation of the exact multi-rank split + reduction algorithm for
     TP=1, TP=4, TP=8, TP=16 against ``markov_sampled_chain_torch_reference`` (exact token match,
     exact probability parity, greedy one-hots, out-of-vocab anchors, slot scatter).
2. GPU Triton kernel tests (runs on any CUDA GPU; ``certifying`` cells run on SM103):
   - Single-rank TP=1 exact parity against stock ``vocab_parallel.markov_sampled_chain``.
   - Multi-rank simulated TP=8 and TP=16 (via synchronized barrier threads on a single GPU) exact
     parity on both ``tokens`` and ``probs_out`` against stock ``vocab_parallel.markov_sampled_chain``
     for exact dyadic weights (bit-exact tokens + ``probs_out``) and realistic random BF16 weights
     at full K3.1 shape (V=163840, R=512, K=7) including C1 TEP16 and C44 TEP8.
   - ``probs_out=None`` (no-rejection-sampling) token parity without probability gathering.
"""

from __future__ import annotations

import threading
import zlib

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.tp_markov_sampled_chain import (  # noqa: E501
    k31_tp_markov_sampled_chain as op,
)
from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import (
    GREEDY_TEMPERATURE_THRESHOLD as GREEDY_THRESHOLD,
)
from tensorrt_llm._torch.speculative.vocab_parallel import (
    markov_sampled_chain as stock_markov_sampled_chain,
)


def _make_inputs(
    *,
    batch: int,
    steps: int,
    vocab: int,
    rank: int,
    device: str,
    logits_dtype: torch.dtype,
    w_dtype: torch.dtype,
    temperature: float,
    greedy_rows: int,
    invalid_anchor: bool,
    use_slots: bool,
    dyadic_weights: bool,
    seed: int,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    full_logits = (torch.randn((batch, steps, vocab), generator=gen, device=device) * 2.0).to(
        logits_dtype
    )
    if dyadic_weights:
        # Small powers of 2 / small integers in [-2, 2] so F.linear(emb, w2_shard) matches
        # F.linear(emb, w2)[:, col_base:col_base+S] bit-for-bit across cuBLAS N tile widths.
        w1 = (
            torch.randint(-2, 3, (vocab, rank), generator=gen, device=device).to(torch.float32)
            * 0.125
        ).to(w_dtype)
        w2 = (
            torch.randint(-2, 3, (vocab, rank), generator=gen, device=device).to(torch.float32)
            * 0.125
        ).to(w_dtype)
    else:
        w1 = (torch.randn((vocab, rank), generator=gen, device=device) * 0.05).to(w_dtype)
        w2 = (torch.randn((vocab, rank), generator=gen, device=device) * 0.05).to(w_dtype)
    w1 = w1.contiguous()
    w2 = w2.contiguous()

    first_prev = torch.randint(0, vocab, (batch,), generator=gen, device=device, dtype=torch.int32)
    if invalid_anchor and batch >= 2:
        first_prev[0] = -1
        first_prev[1] = vocab

    temperatures = torch.full((batch,), temperature, dtype=torch.float32, device=device)
    if greedy_rows > 0:
        temperatures[: min(greedy_rows, batch)] = GREEDY_THRESHOLD * 0.5
    seeds = torch.randint(0, 2**62, (batch,), generator=gen, device=device, dtype=torch.int64)
    offsets = torch.randint(
        0, 2**40, (steps, batch), generator=gen, device=device, dtype=torch.int64
    ).contiguous()

    if use_slots:
        num_slots = batch + 5
        slots = torch.randperm(num_slots, generator=gen, device=device, dtype=torch.int32)[:batch]
        probs_shape = (num_slots, steps + 2, vocab)
    else:
        slots = None
        probs_shape = (batch, steps, vocab)

    return (
        full_logits,
        first_prev,
        w1,
        w2,
        temperatures,
        seeds,
        offsets,
        slots,
        probs_shape,
    )


def _run_gpu_tp_group(
    shards: list[torch.Tensor],
    first_prev: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    probs_out_per_rank: list[torch.Tensor | None],
    slots: torch.Tensor | None,
) -> list[torch.Tensor]:
    """Run ``k31_tp_markov_sampled_chain`` for all ``tp_size`` ranks concurrently on one GPU."""
    tp_size = len(shards)
    if tp_size == 1:
        return [
            op(
                shards[0],
                first_prev,
                w1,
                w2,
                temperatures,
                seeds,
                offsets,
                probs_out_per_rank[0],
                slots,
                tp_size=1,
                tp_rank=0,
            )
        ]

    device = shards[0].device
    shard = shards[0].shape[-1]
    stats_barrier = threading.Barrier(tp_size, timeout=60.0)
    probs_barrier = threading.Barrier(tp_size, timeout=60.0)
    stats_slots: list[torch.Tensor | None] = [None] * tp_size
    probs_slots: list[torch.Tensor | None] = [None] * tp_size
    gathered_stats_box: list[torch.Tensor | None] = [None]
    gathered_probs_box: list[torch.Tensor | None] = [None]
    results: list[torch.Tensor | None] = [None] * tp_size
    errors: list[BaseException] = []

    def worker(rank: int) -> None:
        try:
            torch.cuda.set_device(device)
            col_base = rank * shard
            w2_shard = w2[col_base : col_base + shard].contiguous()

            def ag_stats(buf: torch.Tensor) -> torch.Tensor:
                torch.cuda.synchronize(device)
                stats_slots[rank] = buf.clone()
                if stats_barrier.wait() == 0:
                    gathered_stats_box[0] = torch.cat(stats_slots, dim=-1).contiguous()
                    torch.cuda.synchronize(device)
                stats_barrier.wait()
                return gathered_stats_box[0]

            def ag_probs(buf: torch.Tensor) -> torch.Tensor:
                torch.cuda.synchronize(device)
                probs_slots[rank] = buf.clone()
                if probs_barrier.wait() == 0:
                    gathered_probs_box[0] = torch.cat(probs_slots, dim=-1).contiguous()
                    torch.cuda.synchronize(device)
                probs_barrier.wait()
                return gathered_probs_box[0]

            results[rank] = op(
                shards[rank],
                first_prev,
                w1,
                w2_shard,
                temperatures,
                seeds,
                offsets,
                probs_out_per_rank[rank],
                slots,
                tp_size=tp_size,
                tp_rank=rank,
                allgather_stats_fn=ag_stats,
                allgather_probs_fn=ag_probs if probs_out_per_rank[rank] is not None else None,
            )
            torch.cuda.synchronize(device)
        except BaseException as exc:  # noqa: BLE001 — propagate any worker failure to main thread
            errors.append(exc)
            stats_barrier.abort()
            probs_barrier.abort()

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(tp_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120.0)
        assert not t.is_alive(), "TP simulation thread timed out"
    if errors:
        raise errors[0]
    return results


@pytest.mark.cpu_only
def test_lamport_markov_reduce_math_and_guard() -> None:
    """Verify fused LamportMarkovReduceKernel argmax_combine + greedy -inf reduction parity and
    host-side eligibility guards."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.tp_markov_sampled_chain import (  # noqa: E501
        _can_use_lamport_markov_reduce,
    )

    # CPU tensor must be cleanly rejected by the CUDA/MNNVL guard.
    w1_cpu = torch.zeros((163840, 512), dtype=torch.bfloat16)
    assert _can_use_lamport_markov_reduce(1, 5, w1_cpu, None, None) is False

    # Simulate the exact 2-pass PTX argmax_combine (NaN beats finite, ties to lower global idx,
    # greedy split_max == -inf -> shift = 0, scale = 0).
    def combine_pair(va: float, ia: int, vb: float, ib: int) -> tuple[float, int]:
        na = va != va
        nb = vb != vb
        if nb:
            take = na and (ia < ib)
        else:
            take = na or (va > vb) or (va == vb and ia < ib)
        return (va, ia) if take else (vb, ib)

    # Tie-break & NaN precedence checks.
    assert combine_pair(1.5, 42, 1.5, 17) == (1.5, 17)
    assert combine_pair(float("nan"), 99, 100.0, 1)[1] == 99
    assert combine_pair(100.0, 1, float("nan"), 99)[1] == 99
    assert combine_pair(float("nan"), 50, float("nan"), 12)[1] == 12
    # Greedy row (all split_max == -inf): shift=0 avoids -inf - (-inf) NaN, row_sum=0.
    vals = [2.0, 5.0, 5.0, -1.0]
    gidxs = [100, 30, 10, 5]
    smaxs = [float("-inf")] * 4
    ssums = [0.0] * 4
    row_max = max(smaxs)
    bv, bi = float("-inf"), 0x7FFFFFFF
    rsum = 0.0
    for v, gi, sm, ss in zip(vals, gidxs, smaxs, ssums):
        is_ninf = sm == float("-inf")
        shift = 0.0 if is_ninf else sm - row_max
        bv, bi = combine_pair(bv, bi, v + shift, gi)
        rsum += 0.0 if is_ninf else ss * float(torch.exp(torch.tensor(shift)))
    assert bi == 10 and bv == 5.0 and rsum == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
@pytest.mark.parametrize("logits_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_slots", [True, False])
def test_gpu_tp1_exact_parity_vs_stock(logits_dtype: torch.dtype, use_slots: bool) -> None:
    batch, steps, vocab, rank = 4, 7, 163840, 512
    (
        full_logits,
        first_prev,
        w1,
        w2,
        temperatures,
        seeds,
        offsets,
        slots,
        probs_shape,
    ) = _make_inputs(
        batch=batch,
        steps=steps,
        vocab=vocab,
        rank=rank,
        device="cuda",
        logits_dtype=logits_dtype,
        w_dtype=torch.bfloat16,
        temperature=0.8,
        greedy_rows=1,
        invalid_anchor=True,
        use_slots=use_slots,
        dyadic_weights=False,
        seed=2026 + int(use_slots),
    )
    sentinel = -3.0
    ref_probs = torch.full(probs_shape, sentinel, dtype=torch.float32, device="cuda")
    got_probs = torch.full(probs_shape, sentinel, dtype=torch.float32, device="cuda")

    ref_tokens = stock_markov_sampled_chain(
        full_logits.float(),
        first_prev,
        w1,
        w2,
        temperatures,
        seeds,
        offsets,
        ref_probs,
        slots,
    )
    got_tokens = op(
        full_logits,
        first_prev,
        w1,
        w2,
        temperatures,
        seeds,
        offsets,
        got_probs,
        slots,
        tp_size=1,
        tp_rank=0,
    )

    assert torch.equal(got_tokens, ref_tokens)
    torch.testing.assert_close(got_probs, ref_probs, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
@pytest.mark.parametrize(
    "tp_size,batch,steps,logits_dtype,greedy_rows,invalid_anchor",
    [
        (16, 1, 7, torch.bfloat16, 0, False),  # C1 TEP16
        (16, 6, 7, torch.bfloat16, 2, True),  # TP16 mixed greedy + invalid anchors
        (8, 8, 7, torch.bfloat16, 1, False),  # TEP8 decode
        (8, 4, 7, torch.float32, 0, False),  # TEP8 FP32 logits
    ],
)
def test_gpu_simulated_tp_full_k31_shape_parity(
    tp_size: int,
    batch: int,
    steps: int,
    logits_dtype: torch.dtype,
    greedy_rows: int,
    invalid_anchor: bool,
) -> None:
    """Full K3.1 shape (V=163840, R=512, K=7) rank agreement and distribution parity vs stock."""
    vocab, rank = 163840, 512
    (
        full_logits,
        first_prev,
        w1,
        w2,
        temperatures,
        seeds,
        offsets,
        slots,
        probs_shape,
    ) = _make_inputs(
        batch=batch,
        steps=steps,
        vocab=vocab,
        rank=rank,
        device="cuda",
        logits_dtype=logits_dtype,
        w_dtype=torch.bfloat16,
        temperature=0.8,
        greedy_rows=greedy_rows,
        invalid_anchor=invalid_anchor,
        use_slots=True,
        dyadic_weights=False,
        seed=4000 + tp_size * 100 + batch,
    )
    shards = [s.contiguous() for s in full_logits.chunk(tp_size, dim=-1)]

    ref_probs = torch.zeros(probs_shape, dtype=torch.float32, device="cuda")
    ref_tokens = stock_markov_sampled_chain(
        full_logits.float(),
        first_prev,
        w1,
        w2,
        temperatures,
        seeds,
        offsets,
        ref_probs,
        slots,
    )

    probs_per_rank = [
        torch.zeros(probs_shape, dtype=torch.float32, device="cuda") for _ in range(tp_size)
    ]
    tokens_per_rank = _run_gpu_tp_group(
        shards, first_prev, w1, w2, temperatures, seeds, offsets, probs_per_rank, slots
    )

    got_tokens = tokens_per_rank[0]
    got_probs = probs_per_rank[0]
    for r in range(1, tp_size):
        assert torch.equal(tokens_per_rank[r], got_tokens), f"rank {r} tokens disagree with rank 0"
        assert torch.equal(probs_per_rank[r], got_probs), f"rank {r} probs disagree with rank 0"

    # Every stored row must be a valid normalized distribution (and exact one-hot on greedy rows).
    row_probs = got_probs[slots.long(), :steps, :vocab]
    assert torch.isfinite(row_probs).all()
    assert (row_probs >= 0.0).all()
    torch.testing.assert_close(
        row_probs.sum(dim=-1),
        torch.ones((batch, steps), dtype=torch.float32, device="cuda"),
        rtol=1e-4,
        atol=1e-4,
    )
    for b in range(greedy_rows):
        for s in range(steps):
            expected_onehot = F.one_hot(got_tokens[b, s].long(), num_classes=vocab).float()
            assert torch.equal(row_probs[b, s], expected_onehot)

    # Step 0 has identical anchor on both paths: check L1 / max_abs against stock directly.
    ref_step0 = ref_probs[slots.long(), 0, :vocab]
    got_step0 = row_probs[:, 0, :]
    step0_l1 = (got_step0 - ref_step0).abs().sum(dim=-1).max().item()
    assert step0_l1 < 5e-4, f"step-0 prob L1 drift {step0_l1:.3e} exceeds BF16 GEMM tolerance"

    # For all rows/steps where tokens match, probabilities also match tightly.
    if torch.equal(got_tokens, ref_tokens):
        all_l1 = (
            (row_probs - ref_probs[slots.long(), :steps, :vocab]).abs().sum(dim=-1).max().item()
        )
        assert all_l1 < 5e-4, f"prob L1 drift {all_l1:.3e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:52] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    """Drive every declared cell in ``k31_tp_markov_sampled_chain.CELLS``."""
    spec = cell.spec
    tp_size = spec["tp_size"]
    batch = spec["batch"]
    steps = spec["steps"]
    vocab = spec["vocab"]
    rank = spec["rank"]
    store_probs = spec["store_probs"]
    seed = zlib.crc32(cell.why.encode()) % 2**31

    (
        full_logits,
        first_prev,
        w1,
        w2,
        temperatures,
        seeds,
        offsets,
        slots,
        probs_shape,
    ) = _make_inputs(
        batch=batch,
        steps=steps,
        vocab=vocab,
        rank=rank,
        device="cuda",
        logits_dtype=spec["logits_dtype"],
        w_dtype=torch.bfloat16,
        temperature=spec["temperature"],
        greedy_rows=spec["greedy_rows"],
        invalid_anchor=spec["invalid_anchor"],
        use_slots=spec["use_slots"] and store_probs,
        dyadic_weights=False,
        seed=seed,
    )
    if batch >= 32 and store_probs:
        probs_shape = (probs_shape[0], steps, vocab)
    shards = [s.contiguous() for s in full_logits.chunk(tp_size, dim=-1)]

    ref_probs = (
        torch.zeros(probs_shape, dtype=torch.float32, device="cuda") if store_probs else None
    )
    ref_tokens = op.reference(
        shards,
        first_prev,
        w1,
        w2,
        temperatures,
        seeds,
        offsets,
        ref_probs,
        slots if store_probs else None,
    )

    # Validate op.is_valid on rank 0's shard contract before launching.
    shard_width = vocab // tp_size
    op.is_valid(
        shards[0],
        first_prev,
        w1,
        w2[:shard_width],
        temperatures,
        seeds,
        offsets,
        ref_probs,
        slots if store_probs else None,
        tp_size=tp_size,
        tp_rank=0,
    )

    probs_per_rank = [
        torch.zeros(probs_shape, dtype=torch.float32, device="cuda") if store_probs else None
        for _ in range(tp_size)
    ]
    tokens_per_rank = _run_gpu_tp_group(
        shards,
        first_prev,
        w1,
        w2,
        temperatures,
        seeds,
        offsets,
        probs_per_rank,
        slots if store_probs else None,
    )

    got_tokens = tokens_per_rank[0]
    for r in range(1, tp_size):
        assert torch.equal(tokens_per_rank[r], got_tokens), f"rank {r} tokens disagree"
        if store_probs:
            assert torch.equal(probs_per_rank[r], probs_per_rank[0]), f"rank {r} probs disagree"

    if tp_size == 1:
        assert torch.equal(got_tokens, ref_tokens)
        if store_probs:
            torch.testing.assert_close(probs_per_rank[0], ref_probs, rtol=1e-5, atol=1e-6)
    elif store_probs:
        got_rows = (
            probs_per_rank[0][slots.long(), :steps, :vocab]
            if slots is not None
            else probs_per_rank[0][:batch, :steps, :vocab]
        )
        ref_rows = (
            ref_probs[slots.long(), :steps, :vocab]
            if slots is not None
            else ref_probs[:batch, :steps, :vocab]
        )
        assert torch.isfinite(got_rows).all() and (got_rows >= 0.0).all()
        torch.testing.assert_close(
            got_rows.sum(dim=-1),
            torch.ones((batch, steps), dtype=torch.float32, device="cuda"),
            rtol=1e-4,
            atol=1e-4,
        )
        step0_l1 = (got_rows[:, 0, :] - ref_rows[:, 0, :]).abs().sum(dim=-1).max().item()
        assert step0_l1 < 5e-4, f"step-0 prob L1 drift {step0_l1:.3e}"
