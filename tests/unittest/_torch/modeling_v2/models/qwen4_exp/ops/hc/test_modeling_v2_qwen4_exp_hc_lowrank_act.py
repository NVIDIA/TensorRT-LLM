# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the default target's qwen4_exp_hc_lowrank_act variant
(models/qwen4_exp/ops/hc/qwen4_exp_hc_lowrank_act): cells within one ulp of the float64
reference, the guards, graph capture.

`TARGET_CELLS` holds the calls of the targets whose checkpoint geometry differs
from the entry's own cells.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_lowrank_act import (  # noqa: E501
    qwen4_exp_hc_lowrank_act as op,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "qwen4_exp_hc_lowrank_act requires a CUDA device"

DEV = "cuda"
RANK = 320

#: qwen4_35b_a3b_bf16's hyper-connection mixer (its text_config `hc_lowrank` and `hc_count`):
#: rank 256 + 4 injection logits, 260 live columns of a 320-wide fp32 row (the first
#: projection's `[down; block_inject; 0]` weight padded to 320 rows).
QWEN4_35B_A3B_BF16_RANK = 256
QWEN4_35B_A3B_BF16_LOGITS_WIDTH = 320

# The calls each target makes, by target directory under `models/`. Rows are bounded by the
# gates' engine arguments: max_batch_size 64 (the largest captured decode batch), MTP depth up
# to 3 (64 x 4 = 256 verify rows), max_num_tokens 8192 (eager prefill). The stack-final mixer
# has no injection. The entry's own `CELLS` are the rank-320 targets'.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__tp1": tuple(
        Cell(
            why=f"qwen4_35b bf16 rank 256 + 4, 320 wide: {why}",
            spec=dict(
                rows=rows,
                rank=QWEN4_35B_A3B_BF16_RANK,
                logits_width=QWEN4_35B_A3B_BF16_LOGITS_WIDTH,
                inject=inject,
                capture=capture,
            ),
        )
        for rows, inject, capture, why in (
            (1, True, False, "one decode token"),
            (64, True, False, "64 rows, the largest captured decode batch"),
            (256, True, False, "256 rows, MTP3 verify of 64 requests"),
            (8192, True, False, "8192 rows, max_num_tokens (largest row)"),
            (1, False, False, "stack-final, no inject, one decode token"),
            (8192, False, False, "stack-final, no inject, 8192 rows"),
            (64, True, True, "64 rows replayed from a captured graph"),
        )
    ),
}

CELLS = certified_cells(op, TARGET_CELLS)


def _ulp_ratio(out, ref) -> float:
    eps = torch.finfo(ref.dtype).eps
    tiny = torch.finfo(ref.dtype).tiny
    return ((out.double() - ref.double()).abs() / (eps * ref.double().abs() + tiny)).max().item()


def _compare(out, ref) -> None:
    """One ulp: each output is one fp32 activation of an fp32 input, rounded
    once, so it can differ from the once-rounded float64 value only at a
    rounding midpoint."""
    for got, want in zip(out, ref):
        assert (got is None) == (want is None)
        if got is None:
            continue
        assert got.dtype == want.dtype and got.shape == want.shape and got.is_contiguous()
        assert _ulp_ratio(got, want) <= 1.0, f"{_ulp_ratio(got, want):.4g} ulp"


def _build(spec, seed):
    """`(logits, rank, hc_count, with_inject, dtype)` for one cell. The logits are N(0, 20^2):
    their tails reach |x / 4| ~ 25, where SiLU and the sigmoid saturate."""
    hc_count = spec.get("hc_count", 4)
    g = torch.Generator(device=DEV).manual_seed(seed)
    # The first projection's logits on this checkpoint reach |67| (down) / |48| (inject).
    logits = torch.randn(spec["rows"], spec.get("logits_width", 384), generator=g, device=DEV) * 20
    rank = spec.get("rank", RANK)
    return logits, rank, hc_count, spec.get("inject", True), spec.get("dtype", torch.bfloat16)


def _capture(args):
    """Capture one call over a private copy of the step's logits after a side-stream warmup:
    `(graph, static logits, static outputs)`."""
    static = args[0].clone()
    rest = args[1:]
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        op(static, *rest)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(static, *rest)
    return graph, static, out


def _equal(a, b) -> bool:
    """Both outputs bitwise equal (`inject` may be None on both sides)."""
    return all((x is None and y is None) or torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("cell", CELLS, ids=[c.why for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    certifying(op)
    seed = zlib.crc32(cell.why.encode()) % (2**31)
    args = _build(cell.spec, seed=seed)
    low, inject = op(*args)
    rank, hc_count, with_inject = args[1], args[2], args[3]
    assert low.shape == (cell.spec["rows"], rank)
    assert inject is None if not with_inject else inject.shape == (cell.spec["rows"], hc_count)
    _compare((low, inject), op.reference(*args))
    if not cell.spec.get("capture"):
        return

    # The replay is bitwise the eager call; a second step's logits replay bitwise their own.
    graph, static, replayed = _capture(args)
    graph.replay()
    torch.cuda.synchronize()
    assert _equal(replayed, (low, inject)), "the replay differs from the eager call it captured"
    second = _build(cell.spec, seed=(seed + 1) % (2**31))
    assert not torch.equal(second[0], args[0]), "the second step brings other logits"
    static.copy_(second[0])
    graph.replay()
    torch.cuda.synchronize()
    step2 = tuple(None if t is None else t.clone() for t in replayed)
    assert _equal(step2, op(*second)), "the second replay differs from its eager call"
    assert not _equal(step2, (low, inject)), "the second replay repeated the first step"
    _compare(step2, op.reference(*second))


def test_guard_refuses_bf16_logits() -> None:
    logits, rank, c, wi, dt = _build(dict(rows=4), seed=4)
    with validating(op), pytest.raises(AssertionError):
        op(logits.to(torch.bfloat16), rank, c, wi, dt)


def test_guard_refuses_strided_logits() -> None:
    """A column stride other than one is read as unit stride: the op answers for other
    columns without an error."""
    buf, rank, c, wi, dt = _build(
        dict(rows=4, rank=QWEN4_35B_A3B_BF16_RANK, logits_width=2 * QWEN4_35B_A3B_BF16_LOGITS_WIDTH),
        seed=7,
    )
    logits = buf[:, ::2]
    assert logits.stride(1) == 2 and logits.shape[1] == QWEN4_35B_A3B_BF16_LOGITS_WIDTH
    low, _ = op(logits, rank, c, wi, dt)
    ref_low, _ = op.reference(logits, rank, c, wi, dt)
    assert not torch.equal(low, ref_low), "the hazard this guard covers is gone"
    with validating(op), pytest.raises(AssertionError, match="unit stride"):
        op(logits, rank, c, wi, dt)


def test_guard_refuses_a_row_narrower_than_rank_plus_inject() -> None:
    """A dense row with room for only two of the four injection logits: the other two are read
    past the row's end, from the next row's first columns, without an error. (A fifth row
    keeps the last row's overread inside the allocation.)"""
    buf, rank, c, wi, dt = _build(
        dict(rows=5, rank=QWEN4_35B_A3B_BF16_RANK, logits_width=QWEN4_35B_A3B_BF16_RANK + 2),
        seed=8,
    )
    logits = buf[:4]
    assert logits.is_contiguous()
    _, inject = op(logits, rank, c, wi, dt)
    from_next_row = (2.0 * torch.sigmoid(buf[1:, :2].double() / c)).to(dt)
    assert _ulp_ratio(inject[:, 2:], from_next_row) <= 1.0, "the hazard this guard covers is gone"
    with validating(op), pytest.raises(AssertionError, match="logits too narrow"):
        op(logits, rank, c, wi, dt)


def test_cuda_graph_capture_and_replay() -> None:
    logits, rank, c, wi, dt = _build(dict(rows=8), seed=5)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        op(logits, rank, c, wi, dt)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_low, g_inject = op(logits, rank, c, wi, dt)
    logits.copy_(_build(dict(rows=8), seed=6)[0])
    graph.replay()
    torch.cuda.synchronize()
    e_low, e_inject = op(logits, rank, c, wi, dt)
    assert torch.equal(g_low, e_low) and torch.equal(g_inject, e_inject)
