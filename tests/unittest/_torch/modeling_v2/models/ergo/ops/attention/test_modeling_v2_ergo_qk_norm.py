# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the ergo_qk_norm entry."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ops.attention.ergo_qk_norm import (
    ergo_qk_norm as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "ergo_qk_norm requires a CUDA device"

EPS = 1e-6
BF16 = torch.bfloat16

# A normalized head rounded to bf16 against the fp64 result rounded to bf16, per head. The two
# agree to the bit unless the kernel's fp32 value sits within its own error of a bf16 rounding
# boundary, where they land one bf16 step apart: at most 2 ulp of the head's largest value.
# Such elements are a few in ten thousand, so the RMS of the difference is far below one ulp.
# A head normalized with the other weight, or with a neighbour's RMS, is off by tens of percent.
ELEMENT_ULP = 2.0
RMS_ULP = 0.5


def _seed(text: str) -> int:
    return zlib.crc32(text.encode()) % 2**31


def _inputs(spec, seed):
    """`qkv` `[T, row]` bf16 whose heads have very different scales, and the two fp32 weights."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    t, hd = spec["tokens"], spec["head_dim"]
    heads = spec["heads_q"] + spec["heads_k"] + spec["heads_v"]
    x = torch.randn(t, heads, hd, generator=g, device="cuda")
    x = x * torch.exp(2.0 * torch.randn(t, heads, 1, generator=g, device="cuda"))
    qk_weight = (1.0 + 0.2 * torch.randn(2, hd, generator=g, device="cuda")).contiguous()
    return x.reshape(t, heads * hd).to(BF16), qk_weight


def _heads(qkv: torch.Tensor, spec) -> torch.Tensor:
    """The q and k heads as `[T * (heads_q + heads_k), head_dim]`, one row a head."""
    hd = spec["head_dim"]
    return qkv[:, : (spec["heads_q"] + spec["heads_k"]) * hd].reshape(-1, hd)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    spec = cell.spec
    qkv, qk_weight = _inputs(spec, _seed(cell.why))
    args = (qk_weight, EPS, spec["heads_q"], spec["heads_k"], spec["head_dim"])
    ref = op.reference(qkv, *args)
    before = qkv.clone()
    out = op(qkv, *args)
    assert out is qkv, "the entry works in place and returns its argument"
    k_end = (spec["heads_q"] + spec["heads_k"]) * spec["head_dim"]
    assert torch.equal(out[:, k_end:], before[:, k_end:]), "the v heads are not written"
    assert_within_ulp(
        _heads(out, spec), _heads(ref, spec), element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP
    )
    # Dividing a normalized head by its weight leaves `head / sqrt(mean_square + eps)`, whose
    # mean square is `mean_square / (mean_square + eps)`: 1 for all but the smallest heads.
    hq, hd = spec["heads_q"], spec["head_dim"]
    q = out[:, : hq * hd].reshape(-1, hq, hd).float() / qk_weight[0]
    mean_square = before[:, : hq * hd].reshape(-1, hq, hd).float().square().mean(-1)
    torch.testing.assert_close(
        q.square().mean(-1), mean_square / (mean_square + EPS), rtol=2e-2, atol=0.0
    )


def test_q_and_k_take_their_own_weights() -> None:
    """All q heads use the first weight row and all k heads the second."""
    spec = dict(tokens=5, heads_q=16, heads_k=2, heads_v=2, head_dim=128)
    qkv, _ = _inputs(spec, 11)
    qk_weight = torch.stack([torch.full((128,), 2.0), torch.full((128,), 0.5)]).cuda()
    out = op(qkv.clone(), qk_weight, EPS, 16, 2, 128).float()
    q = out[:, : 16 * 128].reshape(5, 16, 128)
    k = out[:, 16 * 128 : 18 * 128].reshape(5, 2, 128)
    # A head's RMS is its weight times `sqrt(mean_square / (mean_square + eps))` of its input.
    mean_square = qkv[:, : 18 * 128].reshape(5, 18, 128).float().square().mean(-1)
    shrink = torch.sqrt(mean_square / (mean_square + EPS))
    torch.testing.assert_close(
        q.square().mean(-1).sqrt(), 2.0 * shrink[:, :16], rtol=1e-2, atol=0.0
    )
    torch.testing.assert_close(
        k.square().mean(-1).sqrt(), 0.5 * shrink[:, 16:], rtol=1e-2, atol=0.0
    )


def test_a_zero_head_stays_zero() -> None:
    """eps keeps an all-zero head finite: it normalizes to zero, not NaN."""
    qkv = torch.zeros(2, 20 * 128, dtype=BF16, device="cuda")
    out = op(qkv, torch.ones(2, 128, device="cuda"), EPS, 16, 2, 128)
    assert torch.count_nonzero(out) == 0 and torch.isfinite(out.float()).all()


def test_runs_inside_a_cuda_graph() -> None:
    spec = dict(tokens=9, heads_q=16, heads_k=2, heads_v=2, head_dim=128)
    qkv, qk_weight = _inputs(spec, 13)
    args = (qk_weight, EPS, 16, 2, 128)
    op(qkv.clone(), *args)  # compile outside the capture
    work = qkv.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op(work, *args)
    fresh, _ = _inputs(spec, 14)
    work.copy_(fresh)
    graph.replay()
    torch.cuda.synchronize()
    ref = op.reference(fresh, *args)
    assert_within_ulp(
        _heads(work, spec), _heads(ref, spec), element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP
    )


@pytest.mark.parametrize("case", ["bf16_weight", "one_weight_row", "head_dim_not_a_power_of_two"])
def test_guard(case) -> None:
    spec = dict(tokens=3, heads_q=4, heads_k=1, heads_v=1, head_dim=64)
    qkv, qk_weight = _inputs(spec, 3)
    args = [qkv, qk_weight, EPS, 4, 1, 64]
    op.is_valid(*args)
    match = None
    if case == "bf16_weight":
        args[1], match = qk_weight.to(BF16), "fp32"
    elif case == "one_weight_row":
        args[1], match = qk_weight[:1].contiguous(), "fp32"
    else:
        args[0] = torch.zeros(3, 6 * 48, dtype=BF16, device="cuda")
        args[1] = torch.ones(2, 48, device="cuda")
        args[5], match = 48, "power of two"
    with pytest.raises(AssertionError, match=match):
        op.is_valid(*args)
