# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the qwen4_exp_hc_up_gate_mean entry: cells in the band
`qwen4_exp_gated_residual`'s test derives for `mixed`, the guard, graph
capture."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_up_gate_mean import (  # noqa: E501
    _BLOCK_H,
    _COMPILED,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_up_gate_mean import (  # noqa: E501
    qwen4_exp_hc_up_gate_mean as op,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "qwen4_exp_hc_up_gate_mean requires a CUDA device"

DEV = "cuda"

#: The Qwen4 ModelCores' hyper-connection mixers: the full 4 x 2048 residual and the rank-256
#: up projection on every rank at every layout, so only the row count moves.
_QWEN4_CELLS = tuple(
    Cell(
        why=f"Qwen4 {rows} rows, {why}: 4 x 2048 residual, rank 256, every layout",
        spec=dict(rows=rows, hidden=2048, rank=256),
    )
    for rows, why in (
        (2, "the smallest step"),
        (384, "the upper end of the decode-sized steps"),
        (32768, "a 32768-row prefill step"),
    )
)

#: The shapes each ModelCore calls this entry with beyond its own cells, by ModelCore directory.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_CELLS,
}

CELLS = certified_cells(op, TARGET_CELLS)


def gate_ratio(out: torch.Tensor, ref: torch.Tensor) -> float:
    """Worst element's distance from `ref` as a fraction of the test's band:
    `rtol = eps`, `atol = eps * max|ref|`, both of `ref`'s dtype. Below 1 is
    inside. (`qwen4_exp_gated_residual`'s band, restated so this test reads
    no other target's code.)"""
    eps = torch.finfo(ref.dtype).eps
    ref64 = ref.double()
    atol = eps * ref64.abs().max().item()
    return ((out.double() - ref64).abs() / (atol + eps * ref64.abs())).max().item()


def _compare(out, ref) -> None:
    """`rtol = eps`, `atol = eps * max|ref|` (`gate_ratio <= 1`), the band
    `qwen4_exp_gated_residual` derives for `mixed`."""
    assert out.dtype == ref.dtype and out.shape == ref.shape and out.is_contiguous()
    assert gate_ratio(out, ref) <= 1.0, f"{gate_ratio(out, ref):.4g}x the band"


def _build(spec, seed):
    hc, hidden, rank = spec.get("hc_count", 4), spec.get("hidden", 2560), spec.get("rank", 320)
    g = torch.Generator(device=DEV).manual_seed(seed)
    rows, width = spec["rows"], hc * hidden
    # This checkpoint's statistics: low = silu(.) of the bottleneck (|x| < ~3), the up
    # weight ~N(0, 0.068) (gate logits within about +-8), the normed stream ~+-30.
    low = torch.nn.functional.silu(torch.randn(rows, rank, generator=g, device=DEV) * 1.5).to(
        torch.bfloat16
    )
    up_w = (torch.randn(width, rank, generator=g, device=DEV) * 0.068).to(torch.bfloat16)
    normed = (torch.randn(rows, width, generator=g, device=DEV) * 6).to(torch.bfloat16)
    return low, up_w.t(), normed, hc


def _rstd(rows, hc, seed):
    """A deferred-rstd form's rstd, `[rows rounded up to 128, C]` fp32, the site's range (the
    stream before its rstd then has the normed stream's scale over 1 / rstd)."""
    g = torch.Generator(device=DEV).manual_seed(seed + 1)
    pad = -(-rows // 128) * 128
    return torch.rand(pad, hc, generator=g, device=DEV) * 0.5 + 0.05


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    certifying(op)
    seed = zlib.crc32(cell.why.encode()) % (2**31)
    args = _build(cell.spec, seed=seed)
    kw = {k: cell.spec[k] for k in ("release_early", "tm") if k in cell.spec}
    if cell.spec.get("ss"):
        kw["rstd"] = _rstd(cell.spec["rows"], args[3], seed)
    mixed = op(*args, **kw)
    assert mixed.shape == (cell.spec["rows"], cell.spec.get("hidden", 2560))
    # The answer came from the CuTe DSL kernel, JIT-compiled for this device.
    key = (_BLOCK_H, args[3], mixed.shape[1], args[0].shape[1], False, False)
    key += (kw.get("release_early", False), kw.get("tm", 128), "rstd" in kw)
    assert key in _COMPILED
    _compare(mixed, op.reference(*args, **kw))


def test_guard_refuses_a_contiguous_up() -> None:
    low, up, normed, c = _build(dict(rows=4), seed=4)
    with validating(op), pytest.raises(AssertionError):
        op(low, up.contiguous(), normed, c)


def test_cuda_graph_capture_and_replay() -> None:
    low, up, normed, c = _build(dict(rows=8), seed=5)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        op(low, up, normed, c)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_mixed = op(low, up, normed, c)
    fresh = _build(dict(rows=8), seed=6)
    low.copy_(fresh[0])
    normed.copy_(fresh[2])
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_mixed, op(fresh[0], up, fresh[2], c))


@pytest.mark.parametrize("rows", [1, 17, 96, 129, 192, 288, 384, 480])
def test_wide_epilogue_is_bitwise_the_four_warp_one(rows) -> None:
    """`wide=True` gives the four-warp epilogue's bits, eagerly and replayed from a CUDA graph."""
    low, up, normed, hc = _build(dict(rows=rows), seed=4100 + rows)
    four = op(low, up, normed, hc)
    eight = op(low, up, normed, hc, wide=True)
    torch.cuda.synchronize()
    assert torch.equal(four, eight)
    static = low.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(static, up, normed, hc, wide=True)
    fresh, _, _, _ = _build(dict(rows=rows), seed=4200 + rows)
    static.copy_(fresh)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, op(fresh, up, normed, hc))


@pytest.mark.parametrize("rows", [5, 17, 36, 63, 64, 65, 96, 105, 127, 128])
@pytest.mark.parametrize("release_early", [False, True])
def test_tile64_is_bitwise_the_128_row_kernel(rows, release_early) -> None:
    """`tm=64` (one tile up to 64 rows, two above) and `release_early` give the default
    kernel's bits, eagerly and replayed from a CUDA graph; the output is `[rows, H]` with
    unit column stride whatever its padded allocation."""
    low, up, normed, hc = _build(dict(rows=rows), seed=4300 + rows)
    ref = op(low, up, normed, hc)
    got = op(low, up, normed, hc, release_early=release_early, tm=64)
    torch.cuda.synchronize()
    assert got.shape == ref.shape and got.is_contiguous()
    assert torch.equal(ref, got)
    static = low.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(static, up, normed, hc, release_early=release_early, tm=64)
    fresh, _, _, _ = _build(dict(rows=rows), seed=4400 + rows)
    static.copy_(fresh)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, op(fresh, up, normed, hc))


@pytest.mark.parametrize("rows, tm", [(20, 64), (80, 64), (144, 128)])
def test_rstd_form_is_the_default_kernel_on_the_normed_stream(rows, tm) -> None:
    """With `rstd` all ones the deferred-rstd form is the default kernel bit for bit (one fp32
    multiply by 1.0 is exact)."""
    low, up, normed, c = _build(dict(rows=rows), seed=rows)
    ones = torch.ones(-(-rows // 128) * 128, c, device=DEV)
    assert torch.equal(op(low, up, normed, c, tm=tm, rstd=ones), op(low, up, normed, c, tm=tm))


def test_rstd_form_graph_replay() -> None:
    low, up, normed, c = _build(dict(rows=48), seed=9)
    rstd = _rstd(48, c, 9)
    op(low, up, normed, c, tm=64, rstd=rstd)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(low, up, normed, c, tm=64, rstd=rstd)
    rstd.copy_(_rstd(48, c, 10))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, op(low, up, normed, c, tm=64, rstd=rstd))


@pytest.mark.parametrize("tm", [64, 128])
@pytest.mark.parametrize("rows", list(range(4, 145, 4)))
def test_rstd_form_release_is_bitwise(rows, tm) -> None:
    """The deferred-rstd form with `release_early` gives the non-releasing form's bits at every
    row count the site-B fold serves (4 rows a request up to 144), on either tile, eagerly and
    replayed from a CUDA graph on fresh operands; replays of one input agree."""
    if tm == 64 and rows > 128:
        pytest.skip("64-row tiles serve up to 128 rows")
    low, up, normed, c = _build(dict(rows=rows), seed=4500 + rows)
    rstd = _rstd(rows, c, 4500 + rows)
    ref = op(low, up, normed, c, tm=tm, rstd=rstd)
    got = op(low, up, normed, c, release_early=True, tm=tm, rstd=rstd)
    torch.cuda.synchronize()
    assert torch.equal(ref, got)
    static = [low.clone(), normed.clone(), rstd.clone()]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(static[0], up, static[1], c, release_early=True, tm=tm, rstd=static[2])
    for k in range(3):
        fresh, _, fresh_n, _ = _build(dict(rows=rows), seed=4600 + 4 * rows + k)
        for t, f in zip(static, (fresh, fresh_n, _rstd(rows, c, 4600 + 4 * rows + k))):
            t.copy_(f)
        graph.replay()
        torch.cuda.synchronize()
        first = out.clone()
        assert torch.equal(first, op(static[0], up, static[1], c, tm=tm, rstd=static[2]))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(first, out)
