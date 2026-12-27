# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare TP-sharded DSpark Markov sampling with the independent reference on certified cells."""

from __future__ import annotations

import threading
import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.spec.tp_markov_sampled_chain import (  # noqa: E501
    k31_tp_markov_sampled_chain as op,
)
from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import (
    GREEDY_TEMPERATURE_THRESHOLD as GREEDY_THRESHOLD,
)

from ..._k31_utils import tp_simulation_fixture  # noqa: F401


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:52] for c in op.CELLS])
def test_certified_cells(cell, tp_simulation) -> None:
    tp_simulation(_check_cell, cell)


def _check_cell(cell) -> None:
    """Drive every declared cell in ``k31_tp_markov_sampled_chain.CELLS``."""
    spec = cell.spec
    tp_size = spec["tp_size"]
    batch = spec["batch"]
    steps = spec["steps"]
    vocab = spec["vocab"]
    rank = spec["rank"]
    store_probs = spec["store_probs"]
    exact = not store_probs or (tp_size, batch) == (8, 4)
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
        dyadic_weights=exact,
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

    if tp_size == 1 or exact:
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
