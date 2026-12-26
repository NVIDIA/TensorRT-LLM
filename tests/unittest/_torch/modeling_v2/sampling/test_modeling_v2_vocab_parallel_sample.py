# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the vocab_parallel_sample catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.sampling.vocab_parallel_sample import gumbel_scores
from tensorrt_llm._torch.modeling_v2.catalog.sampling.vocab_parallel_sample import (
    vocab_parallel_sample as op,
)
from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import (
    GREEDY_TEMPERATURE_THRESHOLD as GREEDY_THRESHOLD,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "vocab_parallel_sample requires a CUDA device"

_NEAR_TIE = 2e-5


def _run_tp_group(fn, shards: list[torch.Tensor]) -> list[torch.Tensor]:
    tp = len(shards)
    if tp == 1:
        return [fn(shards[0], None, 1, 0)]
    captured: list[torch.Tensor] = []
    for r in range(tp):
        fn(shards[r], lambda buf: (captured.append(buf.clone()), buf)[1], tp, r)
    summed = torch.zeros_like(captured[0])
    for buf in captured:
        summed = summed + buf
    return [fn(shards[r], lambda _b, s=summed: s, tp, r) for r in range(tp)]


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    rows, vocab, tp = s["rows"], s["vocab"], s["tp_size"]
    full = (torch.randn(rows, vocab, generator=g, device="cuda") * 2.0).to(s["dtype"])
    temps = torch.full((rows,), s["temperature"], dtype=torch.float32, device="cuda")
    if s["greedy_rows"]:
        greedy = torch.randperm(rows, generator=g, device="cuda")[: s["greedy_rows"]]
        temps[greedy] = GREEDY_THRESHOLD / 10
    seeds = torch.randint(0, 2**62, (rows,), generator=g, device="cuda", dtype=torch.int64)
    offsets = 7 * torch.arange(rows, device="cuda", dtype=torch.int64)
    shards = [c.contiguous() for c in full.chunk(tp, dim=-1)]

    results = _run_tp_group(
        lambda local, ar, t, r: op(local, temps, seeds, offsets, GREEDY_THRESHOLD, ar, t, r),
        shards,
    )
    expected = op.reference(shards, temps, seeds, offsets, GREEDY_THRESHOLD)
    for rank, got in enumerate(results[1:], start=1):
        assert torch.equal(got, results[0]), f"rank {rank} differs from rank 0"
    scores = gumbel_scores(full, temps, seeds, offsets, GREEDY_THRESHOLD)
    top2 = scores.topk(2, dim=-1).values
    near_tie = (top2[:, 0] - top2[:, 1]) <= _NEAR_TIE * top2[:, 0].abs().clamp_min(1.0)
    differ = results[0] != expected
    assert not (differ & ~near_tie).any()


def test_guards_refuse_unaligned_shard_for_nonzero_rank() -> None:
    local = torch.randn((4, 1022), dtype=torch.bfloat16, device="cuda")
    temps = torch.ones((4,), dtype=torch.float32, device="cuda")
    seeds = torch.zeros((4,), dtype=torch.int64, device="cuda")
    offsets = torch.zeros((4,), dtype=torch.int64, device="cuda")
    with pytest.raises(AssertionError, match="divisible by 4"):
        with validating(op):
            op(local, temps, seeds, offsets, GREEDY_THRESHOLD, lambda b: b, 2, 1)
