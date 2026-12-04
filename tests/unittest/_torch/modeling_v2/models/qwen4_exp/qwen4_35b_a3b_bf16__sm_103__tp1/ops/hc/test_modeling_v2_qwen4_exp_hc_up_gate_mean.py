# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for qwen4_35b_a3b_bf16's copy of the `qwen4_exp_hc_up_gate_mean` family entry.

The family entry's test at this checkpoint's 4 x 2048 residual and rank-256 up weight: the
cells in the band `qwen4_exp_gated_residual`'s test derives for `mixed`, judged also by
relative L2 and cosine; the band's separation from a misrouted gate; the guard; graph
capture; the eight-warp epilogue's bits.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1.ops.hc.qwen4_exp_hc_up_gate_mean import (  # noqa: E501
    _BLOCK_H,
    _COMPILED,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1.ops.hc.qwen4_exp_hc_up_gate_mean import (  # noqa: E501
    qwen4_exp_hc_up_gate_mean as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "qwen4_exp_hc_up_gate_mean requires a CUDA device"

DEV = "cuda"
#: The checkpoint's mixer: 4 streams of 2048, `input_mix_weight_up` [8192, 256].
SHAPE = dict(hc_count=4, hidden=2048, rank=256)
#: Relative L2 gate: one bf16 ulp. Kernel and reference both round once to bf16 and differ
#: only where the fp32 and float64 sums straddle a rounding boundary (one ulp there); a
#: misrouted gate lands near 0.8 (`test_band_rejects_a_misrouted_gate`).
REL_L2_MAX = ULP[torch.bfloat16]


def gate_ratio(out: torch.Tensor, ref: torch.Tensor) -> float:
    """Worst element's distance from `ref` as a fraction of the test's band:
    `rtol = eps`, `atol = eps * max|ref|`, both of `ref`'s dtype. Below 1 is
    inside. (`qwen4_exp_gated_residual`'s band, restated so this test reads
    no other target's code.)"""
    eps = torch.finfo(ref.dtype).eps
    ref64 = ref.double()
    atol = eps * ref64.abs().max().item()
    return ((out.double() - ref64).abs() / (atol + eps * ref64.abs())).max().item()


def _metrics(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    """`(gate_ratio, relative L2, cosine)` of `out` against `ref`."""
    o, r = out.double().flatten(), ref.double().flatten()
    rel_l2 = ((o - r).norm() / r.norm().clamp_min(1e-30)).item()
    cos = torch.nn.functional.cosine_similarity(o, r, dim=0).item()
    return gate_ratio(out, ref), rel_l2, cos


def _compare(out, ref, label: str) -> None:
    """`rtol = eps`, `atol = eps * max|ref|` (`gate_ratio <= 1`), the band
    `qwen4_exp_gated_residual` derives for `mixed`, and relative L2 within one bf16 ulp."""
    assert out.dtype == ref.dtype and out.shape == ref.shape and out.is_contiguous()
    ratio, rel_l2, cos = _metrics(out, ref)
    print(f"METRIC {label}: band {ratio:.4f}x rel_l2 {rel_l2:.3e} cosine {cos:.12f}")
    assert ratio <= 1.0, f"{ratio:.4g}x the band"
    assert rel_l2 <= REL_L2_MAX, f"relative L2 {rel_l2:.3e}"


def _build(spec, seed):
    hc, hidden, rank = spec["hc_count"], spec["hidden"], spec["rank"]
    g = torch.Generator(device=DEV).manual_seed(seed)
    rows, width = spec["rows"], hc * hidden
    # low = silu(.) of the bottleneck (|x| < ~3). The checkpoint's `input_mix_weight_up`
    # std runs 0.078 to 0.166 over its layers and the MTP layer; the heaviest puts the gate
    # logits within about +-12. `normed` is a Gemma-normed stream; the op is linear in it,
    # so its scale moves the band with it and one uniform scale is the strict case.
    low = torch.nn.functional.silu(torch.randn(rows, rank, generator=g, device=DEV) * 1.5).to(
        torch.bfloat16
    )
    up_w = (torch.randn(width, rank, generator=g, device=DEV) * 0.166).to(torch.bfloat16)
    normed = (torch.randn(rows, width, generator=g, device=DEV) * 6).to(torch.bfloat16)
    return low, up_w.t(), normed, hc


def _seed(text: str) -> int:
    return zlib.crc32(text.encode()) % (2**31)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    certifying(op)
    s = cell.spec
    low, up, normed, hc = _build(s, seed=_seed(cell.why))
    if s["capture"]:
        # Compile eagerly on a side stream, capture on static inputs, replay on fresh ones.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            op(low, up, normed, hc, s["wide"])
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            mixed = op(low, up, normed, hc, s["wide"])
        fresh_low, _, fresh_normed, _ = _build(s, seed=_seed(cell.why) + 1)
        low.copy_(fresh_low)
        normed.copy_(fresh_normed)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(mixed, op(low, up, normed, hc, s["wide"]))
    else:
        mixed = op(low, up, normed, hc, s["wide"])
    assert mixed.shape == (s["rows"], s["hidden"])
    # The answer came from the CuTe DSL kernel, JIT-compiled for this device.
    assert (_BLOCK_H, hc, s["hidden"], s["rank"], False, s["wide"]) in _COMPILED
    _compare(mixed, op.reference(low, up, normed, hc, s["wide"]), cell.why[:44])


def _misrouted(low, up, normed, hc, how):
    """`mixed` with each gate applied to the wrong normed element: the streams and hidden
    columns of the up projection's outputs transposed (an `[H, C]` reading of the weight),
    or the hidden columns shifted by one `_BLOCK_H` tile."""
    hidden = normed.shape[1] // hc
    logits = (low.double() @ up.double()).unflatten(-1, (hc, hidden))
    if how == "transposed":
        logits = logits.flatten(-2).unflatten(-1, (hidden, hc)).transpose(-1, -2)
    else:
        logits = logits.roll(_BLOCK_H, dims=-1)
    x = normed.double().unflatten(-1, (hc, hidden))
    return (torch.sigmoid(logits) * x).mean(dim=-2).to(normed.dtype)


@pytest.mark.parametrize("how", ["transposed", "shifted"])
def test_band_rejects_a_misrouted_gate(how) -> None:
    """The band's separation: the kernel's own output, judged against a gate routed to the
    wrong normed elements, is outside both gates by orders of magnitude."""
    low, up, normed, hc = _build(dict(rows=256, **SHAPE), seed=7)
    mixed = op(low, up, normed, hc)
    ratio, rel_l2, cos = _metrics(mixed, _misrouted(low, up, normed, hc, how))
    print(f"METRIC misrouted {how}: band {ratio:.4f}x rel_l2 {rel_l2:.3e} cosine {cos:.6f}")
    assert ratio > 10.0 and rel_l2 > 10 * REL_L2_MAX


def test_guard_refuses_a_contiguous_up() -> None:
    """A contiguous `[R, C*H]` `up` is read as the `[C*H, R]` weight: a wrong answer, not an
    error. Shown unguarded first, then refused."""
    low, up, normed, c = _build(dict(rows=64, **SHAPE), seed=4)
    unguarded = op(low, up.contiguous(), normed, c)
    assert gate_ratio(unguarded, op.reference(low, up, normed, c)) > 10.0
    with validating(op), pytest.raises(AssertionError, match="transposed view"):
        op(low, up.contiguous(), normed, c)


@pytest.mark.parametrize("rows", [1, 17, 129, 256])
def test_wide_epilogue_is_bitwise_the_four_warp_one(rows) -> None:
    """`wide=True` gives the four-warp epilogue's bits, eagerly and replayed from a CUDA graph."""
    low, up, normed, hc = _build(dict(rows=rows, **SHAPE), seed=4100 + rows)
    four = op(low, up, normed, hc)
    eight = op(low, up, normed, hc, wide=True)
    torch.cuda.synchronize()
    assert torch.equal(four, eight)
    static = low.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(static, up, normed, hc, wide=True)
    fresh, _, _, _ = _build(dict(rows=rows, **SHAPE), seed=4200 + rows)
    static.copy_(fresh)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, op(fresh, up, normed, hc))
