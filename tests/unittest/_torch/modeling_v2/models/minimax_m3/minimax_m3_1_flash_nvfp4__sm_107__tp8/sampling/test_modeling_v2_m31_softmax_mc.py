# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for SOFTMAX_MC: the spec sampler's softmax as ``mv2_minimax_m3::minimax_m31_softmax_mc`` through
``ops/sampling/m31_softmax_mc``.

It is held to its reference, ``flashinfer.sampling.softmax(logits, temperature)``, within the tolerance derived at the
comparison (peaked / ties / masked / wide rows, temperature 1 / per-row mixed / scalar / none, which is temperature 1).
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.sampling import m31_softmax_mc as entry

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

CLASSES = ("peaked", "ties", "masked", "wide")
TEMPS = ("t1", "mixed", "scalar", "none")
op = entry.m31_softmax_mc


def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    assert entry.softmax_mc_op() is not None, "this build has no minimax_m31_softmax_mc"
    pytest.importorskip("flashinfer.sampling")


def _make(cls, rows, d, seed):
    """The microbench logit generators."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    if cls == "randn":
        return (torch.randn(rows, d, generator=g, device="cuda") * 3).contiguous()
    if cls == "peaked":  # few dominant tokens, long tail (real-like rows)
        x = torch.randn(rows, d, generator=g, device="cuda") * 2
        idx = torch.randint(0, d, (rows, 8), generator=g, device="cuda")
        x.scatter_(1, idx, 14 + 3 * torch.rand(rows, 8, generator=g, device="cuda"))
        return x.contiguous()
    if cls == "ties":
        return (torch.round(torch.randn(rows, d, generator=g, device="cuda") * 2) / 2).contiguous()
    if cls == "near_uniform":
        return (torch.randn(rows, d, generator=g, device="cuda") * 1e-3).contiguous()
    if cls == "all_equal":
        return torch.zeros(rows, d, device="cuda")
    if cls == "masked":
        x = torch.randn(rows, d, generator=g, device="cuda") * 3
        x[:, d // 2 :] = -1e4
        return x.contiguous()
    if cls == "wide":
        return (torch.randn(rows, d, generator=g, device="cuda") * 30).contiguous()
    raise ValueError(cls)


def _temperature(mode, rows, seed):
    """FlashInfer's temperature argument: an fp32 [rows] tensor, a Python float, or None (FlashInfer's default 1.0)."""
    g = torch.Generator(device="cuda").manual_seed(seed + 3)
    if mode == "t1":
        return torch.ones(rows, device="cuda")
    if mode == "mixed":
        return (0.3 + 1.2 * torch.rand(rows, generator=g, device="cuda")).contiguous()
    if mode == "scalar":
        return 0.7
    if mode == "none":
        return None
    raise ValueError(mode)


def _close(got, want, what):
    # Tolerance: atol=2**-126, rtol=2**-12: p_i = exp((x_i - max) / T) / sum_j exp(...) in fp32 on both sides. The
    # sum is of positive terms, so its relative error is at most its longest accumulation chain times 2**-24: under
    # 2**11 additions for a row of up to 2**18 values reduced by a block of 128 or more threads, i.e. 2**-13 per side;
    # the approximate exp2 adds ~2**-21 per term and the division one rounding. Probabilities that underflow (the
    # masked and wide rows) may flush to zero on one side only: atol is FLT_MIN. A wrong temperature or max moves
    # most probabilities by far more.
    assert_close_to_reference(got, want, atol=2.0**-126, rtol=2.0**-12, what=what)


@pytest.mark.parametrize("mode", TEMPS)
@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:40] for c in op.CELLS])
def test_certified_cells(cell, cls, mode) -> None:
    """At each certified (rows, d): the override, and the explicit entry call at write_ctas 4 / 8, against
    FlashInfer's softmax."""
    _gpu()
    rows, d = cell.spec["rows"], cell.spec["d"]
    if rows > entry.max_rows():
        pytest.skip(f"{rows} rows: past the override's cap ({entry.max_rows()})")
    for seed in range(2):
        logits = _make(cls, rows, d, 100 * seed + rows)
        temperature = _temperature(mode, rows, seed)
        got = entry.softmax_mc(logits, temperature)
        assert got is not None, "an in-contract input must be served"
        want = op.reference(logits, temperature)
        _close(got, want, f"{cls} {mode} rows={rows} seed={seed}")
        for write_ctas in (4, 8):
            again = op(logits, temperature, entry.prebuild(logits.device), write_ctas)
            _close(again, want, f"write_ctas={write_ctas}")
