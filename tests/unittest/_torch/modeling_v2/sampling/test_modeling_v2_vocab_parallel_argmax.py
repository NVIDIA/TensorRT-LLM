# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the vocab_parallel_argmax catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.sampling.vocab_parallel_argmax import (
    vocab_parallel_argmax as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "vocab_parallel_argmax requires a CUDA device"


def _run_tp_group(fn, shards: list[torch.Tensor]) -> list[torch.Tensor]:
    tp = len(shards)
    if tp == 1:
        return [fn(shards[0], None, 1, 0)]
    published: dict[int, torch.Tensor] = {}
    reduced: dict[int, torch.Tensor] = {}

    def make_all_reduce(rank: int):
        def ar(buf: torch.Tensor) -> torch.Tensor:
            published[rank] = buf.clone()
            if len(published) == tp:
                total = torch.zeros_like(buf)
                for r in range(tp):
                    total = total + published[r]
                for r in range(tp):
                    reduced[r] = total
            return reduced[rank]

        return ar

    # Two-phase simulation: launch local reduction & collect buffers, or run sequentially with shared buffer:
    # Since _select_tokens calls all_reduce synchronously inside the call, collect each rank's pair buffer
    # across two passes or pass a pre-summed reducer if we execute rank 0..tp-1 sequentially?
    # Note: _select_tokens runs local_kernel -> all_reduce(buf) -> pair_reduce synchronously in one call,
    # so we run pass 1 to gather all rank buffers via an exception/sentinel or direct two-step? Wait:
    # _select_tokens returns immediately after all_reduce! Even simpler: pre-gather via _select_tokens
    # hook OR collect in pass 1 and replay summed buffer in pass 2!
    captured: list[torch.Tensor] = []
    for r in range(tp):

        def capture(buf: torch.Tensor) -> torch.Tensor:
            captured.append(buf.clone())
            return buf

        fn(shards[r], capture, tp, r)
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
    full = torch.randn(rows, vocab, generator=g, device="cuda") * 3.0
    if s["mode"] == "ties":
        peak = full.amax(dim=-1, keepdim=True) + 1.0
        shard = vocab // tp
        cols = torch.stack(
            [
                torch.randint(r * shard, (r + 1) * shard, (rows,), generator=g, device="cuda")
                for r in (tp - 1, tp // 2, 0)
            ],
            dim=-1,
        )
        full.scatter_(1, cols, peak.expand(rows, 3))
    elif s["mode"] == "nan":
        cols = torch.randint(0, vocab, (rows, 2), generator=g, device="cuda")
        full[::2].scatter_(1, cols[::2], float("nan"))
    full = full.to(s["dtype"])
    shards = [c.contiguous() for c in full.chunk(tp, dim=-1)]
    out_dtype = s["out_dtype"]
    results = _run_tp_group(
        lambda local, ar, t, r: op(local, ar, t, r, out_dtype=out_dtype), shards
    )
    ref = op.reference(shards, out_dtype=out_dtype)
    for rank, got in enumerate(results):
        assert torch.equal(got, ref), f"rank {rank} disagrees with gathered reference"


def test_guards_refuse_missing_all_reduce_and_oversized_vocab() -> None:
    x = torch.randn((4, 1024), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="requires all_reduce"):
        with validating(op):
            op(x, None, 2, 0)
    with pytest.raises(AssertionError, match="24-bit"):
        with validating(op):
            op(x, lambda b: b, 1 << 15, 0)
