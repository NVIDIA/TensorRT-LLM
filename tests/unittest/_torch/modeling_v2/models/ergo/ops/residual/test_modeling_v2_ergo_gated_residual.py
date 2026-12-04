# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the residual-stream entries (ergo_prenorm, ergo_gated_residual,
ergo_feed_forward_join) and their two helpers."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.ergo.ops.residual.ergo_gated_residual import (
    ergo_feed_forward_join as join_op,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.residual.ergo_gated_residual import (
    ergo_gated_residual as op,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.residual.ergo_gated_residual import (
    ergo_prenorm as prenorm_op,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.residual.ergo_gated_residual import (
    gate_coefficients,
)

__extra_import_path__ = ["../../../.."]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "the residual-stream entries require a CUDA device"

EPS = 1e-6
BF16 = torch.bfloat16

# The fp32 stream against fp64, scored in fp32 ulp of each row's largest output. A kernel's
# row is about ten fp32 roundings long: the mean of 8192 squares summed as a tree, the rsqrt,
# three products per term and the final add, some of them fused, each at most an ulp or two of
# an operand no larger than the row scale. The plain-torch arithmetic measures 2.0 ulp per
# element and 0.57 ulp RMS on a CPU; the gates leave an order of magnitude for the kernel's
# own order of summation. A wrong term (a dropped residual, a missing norm weight, the two
# coefficients exchanged) is millions of ulp away.
ELEMENT_ULP = 32.0
RMS_ULP = 8.0

# An output rounded to bf16 against the fp64 result rounded to bf16. The two agree to the bit
# unless the fp32 value sits within its own error of a bf16 rounding boundary, where they land
# one bf16 step apart: at most 2 ulp of the row's largest value (a step is one to two ulp of
# the value it is taken at). Such elements are a few in ten thousand, so the RMS of the
# difference is far below one ulp.
BF16_ELEMENT_ULP = 2.0
BF16_RMS_ULP = 0.5

# `gate_coefficients` against fp64. sigmoid, exp and sqrt are each within an ulp or two of
# fp32 (1.2e-7 relative), and neither branch of g subtracts nearly equal values on its own
# range. On a CPU the worst over [-40, 40] is 1.5e-7 for sigmoid(s) and 2.2e-7 for g(s);
# 2e-6 is about 16 ulp.
COEFF_RTOL = 2e-6


def _seed(text: str) -> int:
    return zlib.crc32(text.encode()) % 2**31


def _rows(g, t, h, dtype=torch.float32):
    """`[t, h]` rows whose scales span several powers of two, as the stream's rows do."""
    x = torch.randn(t, h, generator=g, device="cuda")
    return (x * torch.exp(2.0 * torch.randn(t, 1, generator=g, device="cuda"))).to(dtype)


def _weight(g, h):
    return 1.0 + 0.2 * torch.randn(h, generator=g, device="cuda")


def _report(label: str, out: torch.Tensor, ref: torch.Tensor) -> None:
    """Print what the gates below are set against: the largest difference in ulp of a row's
    largest value, and the relative RMS in ulp."""
    o, r = out.float().reshape(-1, out.shape[-1]), ref.float().reshape(-1, ref.shape[-1])
    scale = r.abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
    ulp = ULP[ref.dtype]
    element = ((o - r).abs() / scale).max().item() / ulp
    rms = ((o - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt().clamp_min(1e-9)).item() / ulp
    print(
        f"\n  {label}: largest element {element:.2f} ulp, relative RMS {rms:.3f} ulp ({ref.dtype})"
    )


def _build(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    t, h = spec["tokens"], spec["hidden"]
    branch = (3.0 * torch.randn(t, h, generator=g, device="cuda")).to(spec["branch_dtype"])
    residual = _rows(g, t, h)
    norm_weight = _weight(g, h)
    next_weight = _weight(g, h)
    # Scales on both sides of 1, so both branches of the residual coefficient are in play.
    scale = 3.0 * torch.randn(h, generator=g, device="cuda")
    branch_coeff, residual_coeff = gate_coefficients(scale)
    return branch, residual, norm_weight, branch_coeff, residual_coeff, next_weight, EPS, BF16


def _build_join(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    t, h, dtype = spec["tokens"], spec["hidden"], spec["dtype"]
    # One message of 2 T rows, as the all-reduce returns it: the routed sums, then the shared rows.
    message = _rows(g, 2 * t, h, dtype)
    residual = _rows(g, t, h)
    shared_weight, norm_weight, next_weight = _weight(g, h), _weight(g, h), _weight(g, h)
    branch_coeff, residual_coeff = gate_coefficients(
        3.0 * torch.randn(h, generator=g, device="cuda")
    )
    return (
        message[:t],
        message[t:],
        shared_weight,
        residual,
        norm_weight,
        branch_coeff,
        residual_coeff,
        next_weight,
        EPS,
    )


def _g64(scale: torch.Tensor) -> torch.Tensor:
    """`sqrt(1 - sigmoid(s)^2)` in fp64, with no cancellation at any s.

    `1 - sigmoid(s)^2 = (1 - sigmoid(s)) * (1 + sigmoid(s))` and `1 - sigmoid(s) = sigmoid(-s)`.
    Evaluating `1 - sigmoid(s)^2` directly loses digits in fp64 too once s is large.
    """
    s = scale.double()
    return torch.sqrt(torch.sigmoid(-s) * (1.0 + torch.sigmoid(s)))


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _build(cell.spec, _seed(cell.why))
    stream, nxt = op(*args)
    ref_stream, ref_next = op.reference(*args)
    shape = (cell.spec["tokens"], cell.spec["hidden"])
    assert stream.shape == shape and nxt.shape == shape
    assert stream.dtype == torch.float32, "the residual stream stays fp32"
    assert nxt.dtype == BF16, "the next sublayer's input is in the activation dtype"
    _report(f"gated residual stream, {cell.why[:32]}", stream, ref_stream)
    _report(f"gated residual next, {cell.why[:32]}", nxt, ref_next)
    assert_within_ulp(stream, ref_stream, element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP)
    assert_within_ulp(nxt, ref_next, element_ulp=BF16_ELEMENT_ULP, rms_ulp=BF16_RMS_ULP)


@pytest.mark.parametrize("cell", prenorm_op.CELLS, ids=[c.why[:48] for c in prenorm_op.CELLS])
def test_prenorm_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(prenorm_op)
    g = torch.Generator(device="cuda").manual_seed(_seed(cell.why))
    t, h = cell.spec["tokens"], cell.spec["hidden"]
    args = (_rows(g, t, h), _weight(g, h), EPS, cell.spec["out_dtype"])
    out = prenorm_op(*args)
    ref = prenorm_op.reference(*args)
    assert out.shape == (t, h) and out.dtype == cell.spec["out_dtype"]
    _report(f"prenorm, {cell.why[:32]}", out, ref)
    assert_within_ulp(out, ref, element_ulp=BF16_ELEMENT_ULP, rms_ulp=BF16_RMS_ULP)


@pytest.mark.parametrize("cell", join_op.CELLS, ids=[c.why[:48] for c in join_op.CELLS])
def test_feed_forward_join_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(join_op)
    args = _build_join(cell.spec, _seed(cell.why))
    stream, nxt = join_op(*args)
    ref_stream, ref_next = join_op.reference(*args)
    shape = (cell.spec["tokens"], cell.spec["hidden"])
    assert stream.shape == shape and stream.dtype == torch.float32
    assert nxt.shape == shape and nxt.dtype == cell.spec["dtype"]
    _report(f"feed-forward join stream, {cell.why[:32]}", stream, ref_stream)
    _report(f"feed-forward join next, {cell.why[:32]}", nxt, ref_next)
    # The branch is rounded to bf16 before its norm. Where the kernel's sum and the fp64 sum
    # round to different bf16 values, that element of the stream moves by one bf16 step of the
    # branch times its coefficient: the stream is gated in bf16 ulp, not fp32 ulp.
    assert_within_ulp(
        stream, ref_stream, element_ulp=BF16_ELEMENT_ULP, rms_ulp=BF16_RMS_ULP, ulp=ULP[BF16]
    )
    assert_within_ulp(nxt, ref_next, element_ulp=BF16_ELEMENT_ULP, rms_ulp=BF16_RMS_ULP)


def test_feed_forward_join_is_the_join_of_the_summed_branch() -> None:
    """The entry against the two steps it stands for: `routed + rmsnorm(shared)` rounded to
    bf16 in torch, then `ergo_gated_residual` on that branch."""
    routed, shared, shared_weight, residual, norm_weight, bc, rc, next_weight, eps = _build_join(
        dict(tokens=33, hidden=8192, dtype=BF16), 41
    )
    shared32 = shared.float()
    shared_norm = (
        shared32 * torch.rsqrt(shared32.square().mean(-1, keepdim=True) + eps) * shared_weight
    )
    branch = (routed.float() + shared_norm).to(BF16)
    want_stream, want_next = op(branch, residual, norm_weight, bc, rc, next_weight, eps, BF16)
    stream, nxt = join_op(
        routed, shared, shared_weight, residual, norm_weight, bc, rc, next_weight, eps
    )
    assert_within_ulp(
        stream, want_stream, element_ulp=BF16_ELEMENT_ULP, rms_ulp=BF16_RMS_ULP, ulp=ULP[BF16]
    )
    assert_within_ulp(nxt, want_next, element_ulp=BF16_ELEMENT_ULP, rms_ulp=BF16_RMS_ULP)


def test_next_is_the_prenorm_of_the_stream() -> None:
    """The second output is `ergo_prenorm` of the first, with the next sublayer's weight."""
    args = _build(dict(tokens=17, hidden=8192, branch_dtype=BF16), 43)
    stream, nxt = op(*args)
    want = prenorm_op(stream, args[5], EPS, BF16)
    assert_within_ulp(nxt, want, element_ulp=BF16_ELEMENT_ULP, rms_ulp=BF16_RMS_ULP)


def test_a_zero_row_stays_finite() -> None:
    """eps keeps an all-zero row finite in every entry: it normalizes to zero, not NaN."""
    h = 8192
    zeros = torch.zeros(2, h, device="cuda")
    ones = torch.ones(h, device="cuda")
    assert torch.count_nonzero(prenorm_op(zeros, ones, EPS, BF16)) == 0
    stream, nxt = op(zeros.to(BF16), zeros, ones, ones, ones, ones, EPS, BF16)
    assert torch.count_nonzero(stream) == 0 and torch.count_nonzero(nxt) == 0
    stream, nxt = join_op(zeros.to(BF16), zeros.to(BF16), ones, zeros, ones, ones, ones, ones, EPS)
    assert torch.count_nonzero(stream) == 0 and torch.count_nonzero(nxt) == 0


def test_runs_inside_a_cuda_graph() -> None:
    """A decode step is replayed from a CUDA graph: the kernels must be captured, and a replay
    must read the operands' current contents."""
    args = list(_build(dict(tokens=9, hidden=8192, branch_dtype=BF16), 47))
    op(*args)  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stream, nxt = op(*args)
    fresh = _build(dict(tokens=9, hidden=8192, branch_dtype=BF16), 53)
    args[0].copy_(fresh[0])
    args[1].copy_(fresh[1])
    graph.replay()
    torch.cuda.synchronize()
    ref_stream, ref_next = op.reference(*args)
    assert_within_ulp(stream, ref_stream, element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP)
    assert_within_ulp(nxt, ref_next, element_ulp=BF16_ELEMENT_ULP, rms_ulp=BF16_RMS_ULP)


def test_gate_coefficients_match_fp64() -> None:
    """Both coefficients against fp64, across the `scale < 1` and `scale >= 1` branches."""
    below = torch.nextafter(torch.tensor(1.0), torch.tensor(0.0)).item()
    scale = torch.cat(
        [
            torch.linspace(-40.0, 40.0, 8001),
            # The branch boundary itself and its two fp32 neighbours.
            torch.tensor(
                [below, 1.0, torch.nextafter(torch.tensor(1.0), torch.tensor(2.0)).item()]
            ),
        ]
    ).cuda()
    branch, residual = gate_coefficients(scale)
    assert branch.dtype == torch.float32 and residual.dtype == torch.float32
    torch.testing.assert_close(
        branch, torch.sigmoid(scale.double()).float(), rtol=COEFF_RTOL, atol=0.0
    )
    torch.testing.assert_close(residual, _g64(scale).float(), rtol=COEFF_RTOL, atol=0.0)
    # sigmoid(s) and sqrt(1 - sigmoid(s)^2) by construction: the squares sum to one. Each
    # square moves by twice its coefficient's relative error.
    torch.testing.assert_close(
        branch.double().square() + residual.double().square(),
        torch.ones_like(scale, dtype=torch.float64),
        rtol=0.0,
        atol=2 * COEFF_RTOL,
    )


def test_gate_coefficients_large_scale_branch() -> None:
    """Where `1 - sigmoid(s)^2` cancels in fp32, the residual coefficient is still right.

    Once fp32 `sigmoid(s)` rounds to exactly 1 (it has by s = 20), the direct formula returns
    0 and the layer would drop its residual stream. The `scale >= 1` branch keeps the
    coefficient; the last two lines check that the direct formula really fails there.
    """
    scale = torch.linspace(12.0, 40.0, 113).cuda()
    _, residual = gate_coefficients(scale)
    torch.testing.assert_close(residual, _g64(scale).float(), rtol=COEFF_RTOL, atol=0.0)
    saturated = scale >= 20.0
    s = torch.sigmoid(scale)
    assert (torch.sqrt(1.0 - s * s)[saturated] == 0).all()
    assert (residual[saturated] > 0).all()


def test_scaling_the_branch_does_not_change_the_output() -> None:
    """The branch enters through its RMS norm, so its own scale drops out."""
    args = list(_build(dict(tokens=5, hidden=8192, branch_dtype=torch.float32), 7))
    stream, _ = op(*args)
    # A power of two scales every fp32 value exactly; eps is 1e-6 against a mean square of 9.
    args[0] = args[0] * 8.0
    scaled, _ = op(*args)
    assert_within_ulp(scaled, stream, element_ulp=ELEMENT_ULP, rms_ulp=RMS_ULP)


@pytest.mark.parametrize("case", ["bf16_residual", "bf16_norm_weight", "bf16_coefficients"])
def test_guard_refuses_a_bf16_operand(case) -> None:
    args = list(_build(dict(tokens=3, hidden=256, branch_dtype=BF16), 3))
    if case == "bf16_residual":
        args[1] = args[1].to(BF16)
    elif case == "bf16_norm_weight":
        args[2] = args[2].to(BF16)
    else:
        args[3] = args[3].to(BF16)
    with pytest.raises(AssertionError, match="fp32"):
        op.is_valid(*args)


@pytest.mark.parametrize("case", ["fp32_message", "bf16_residual", "bf16_shared_weight"])
def test_feed_forward_join_guard(case) -> None:
    args = list(_build_join(dict(tokens=3, hidden=256, dtype=BF16), 5))
    join_op.is_valid(*args)
    if case == "fp32_message":
        args[0], args[1], match = args[0].float(), args[1].float(), "activation dtype"
    elif case == "bf16_residual":
        args[3], match = args[3].to(BF16), "fp32"
    else:
        args[2], match = args[2].to(BF16), "fp32"
    with pytest.raises(AssertionError, match=match):
        join_op.is_valid(*args)


def test_prenorm_guard_refuses_a_bf16_stream() -> None:
    g = torch.Generator(device="cuda").manual_seed(9)
    x, weight = _rows(g, 3, 256), _weight(g, 256)
    prenorm_op.is_valid(x, weight, EPS, BF16)
    with pytest.raises(AssertionError, match="fp32"):
        prenorm_op.is_valid(x.to(BF16), weight, EPS, BF16)
