# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the low_m_bf16_mm entry.

Every cell names the branch `plan` must pick, and a host-only check pins the
branch of the table's other shapes and M buckets, so a table edit that moves a
shape to another kernel fails here before it can change a number silently.
Beyond the cells: CUDA-graph capture and replay after warmup (the way the
decode forward runs it), and the guard against a padded `mat_b`, which the
cuBLAS branch would read as dense.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.low_m_bf16_mm import (  # noqa: E501
    low_m_bf16_mm as op,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.low_m_bf16_mm import (  # noqa: E501
    plan,
)

__extra_import_path__ = ["../../../.."]
from _validating import (  # noqa: E402,F401 — path above; fixture by name
    ULP,
    assert_within_ulp,
    certifying,
    validating,
)

assert torch.cuda.is_available(), "low_m_bf16_mm requires a CUDA device"


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """Accumulation order only: 4 bf16 ulp element-wise against the row scale,
    2 ulp of relative RMS -- the band `cublas_mm` uses, for the same reason.
    Every branch sums the same bf16 products in fp32 and rounds once; what is
    left between kernel and fp32 reference is the final bf16 rounding (half an
    ulp) plus the summation order."""
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0, ulp=ULP[torch.bfloat16])


def _build(m, n, k, seed):
    """`mat_b` is a `[N, K]` weight's `.t()`, as a target stores its projections."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    mat_a = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    weight = (torch.randn(n, k, generator=g, device="cuda") * k**-0.5).to(torch.bfloat16)
    return mat_a, weight.t()


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    picked = plan(s["m"], s["n"], s["k"], s["wide"])
    assert picked.kind == s["kind"], picked
    mat_a, mat_b = _build(s["m"], s["n"], s["k"], seed=zlib.crc32(cell.why.encode()) % 2**31)
    out = op(mat_a, mat_b, s["pdl"], s["wide"])
    assert out.shape == (s["m"], s["n"]) and out.dtype == torch.bfloat16 and out.is_contiguous()
    _compare(out, op.reference(mat_a, mat_b, s["pdl"], s["wide"]))


#: `(M, N, K, branch)` of the table's shapes and M buckets the cells do not drive:
#: what `plan` picks for each, held without a launch.
_PLAN_PINS = (
    (1, 10240, 2560, "direct"),
    (1, 48, 2560, "direct"),
    (32, 48, 2560, "direct"),
    (8, 2560, 6144, "splitk"),
    (2, 16480, 2560, "cublas"),
    (1, 2560, 6144, "direct"),
    (3, 12288, 2560, "splitk"),
    (8, 12288, 2560, "splitk"),
    (16, 12288, 2560, "cublas"),
    (16, 512, 2560, "direct"),
    (24, 512, 2560, "splitk"),
    (16, 640, 2560, "splitk"),
    (4, 1280, 2560, "direct"),
    (8, 1296, 2560, "splitk"),
    (1, 1, 2560, "direct"),
    (1, 16480, 2560, "direct"),
    (2, 14080, 2560, "direct"),
    (3, 14080, 2560, "splitk"),
    (8, 14080, 2560, "splitk"),
    (16, 14080, 2560, "cublas"),
    (1, 2560, 2560, "direct"),
    (4, 2560, 2560, "direct"),
    (8, 2560, 2560, "splitk"),
    (1, 2560, 640, "cublas"),
    (8192, 2560, 6144, "cublas"),
    (1, 1024, 2048, "cublas"),
    (3, 4120, 2560, "splitk"),
    (9, 4120, 2560, "cublas"),
    (2, 4352, 2560, "direct"),
    (3, 4352, 2560, "splitk"),
    (9, 4352, 2560, "cublas"),
    (2, 2560, 1536, "direct"),
    (5, 2560, 1536, "splitk"),
    (9, 2560, 1536, "cublas"),
    (33, 512, 2560, "cublas"),
)


def test_plan_pins_the_branch_of_the_other_table_shapes() -> None:
    picked = [(m, n, k, want, plan(m, n, k).kind) for m, n, k, want in _PLAN_PINS]
    wrong = [p for p in picked if p[3] != p[4]]
    assert not wrong, f"(M, N, K, pinned, picked): {wrong}"


#: `(M, N, K, wide, branch)`: the rows `wide` adds and those it leaves alone.
_WIDE_PINS = (
    (12, 4120, 2560, 1, "splitk"),
    (16, 4352, 2560, 1, "splitk"),
    (9, 2560, 1536, 1, "splitk"),
    (33, 4352, 2560, 1, "cublas"),  # past WIDE_MAX_ROWS=32
    (12, 2560, 2560, 1, "cublas"),  # not in _WIDE: wide 1 adds no default tactic
    (4, 4352, 2560, 1, "splitk"),  # the table's own row first
    (2, 4352, 2560, 1, "direct"),
    (12, 10240, 2560, 0, "cublas"),
    (32, 328, 2560, 2, "splitk"),  # tep4 shared quarter gate|up at M=32
    (20, 2560, 640, 2, "splitk"),  # shared expert down at M=20
    (33, 2560, 640, 2, "cublas"),  # past WIDE_MAX_ROWS=32
    (4, 1296, 2560, 2, "splitk"),  # _WIDE_DEFAULT_FIRST: ahead of the table's direct row
    (8, 1280, 2560, 2, "splitk"),
    (4, 1296, 2560, 1, "direct"),  # wide 0 / 1 keep the table's row
    (24, 1296, 2560, 2, "splitk"),  # _WIDE_DEFAULT_FIRST up to WIDE_MAX_ROWS=32
    (33, 1296, 2560, 2, "cublas"),  # past WIDE_MAX_ROWS=32
)


def test_plan_wide_2_runs_the_shared_gate_up_on_the_default_tactic() -> None:
    """The measured form: split-K's own default tactic, not the table's (64, 8, 4, 10) row."""
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as fi_splitk

    for m in (4, 8, 12, 16):
        picked = plan(m, 1296, 2560, 2)
        assert picked.kind == "splitk", m
        assert picked.tactic == fi_splitk.default_tactic(m, 1296, 2560), m


def test_plan_wide_2_falls_back_to_cublas_when_split_k_refuses(monkeypatch) -> None:
    """`wide` 2 at an unlisted shape of up to `WIDE_MAX_ROWS` rows tries split-K's default
    tactic; when split-K refuses the shape, `plan` keeps it on cuBLAS."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm import low_m_bf16_mm as mod

    shape = (2560, 640)  # the shared expert's down projection: in no table
    assert shape not in mod._TABLE and shape not in mod._WIDE
    assert shape not in mod._WIDE_DEFAULT_FIRST

    def refuse(*args, **kwargs):
        raise ValueError("split-K refused the shape")

    plan.cache_clear()
    try:
        monkeypatch.setattr(mod._fi_splitk, "validate_tactic", refuse)
        for m in (1, 12, mod.WIDE_MAX_ROWS):
            assert plan(m, *shape, 2).kind == "cublas", m
    finally:
        plan.cache_clear()


def test_plan_pins_the_wide_rows() -> None:
    picked = [(m, n, k, w, want, plan(m, n, k, w).kind) for m, n, k, w, want in _WIDE_PINS]
    wrong = [p for p in picked if p[4] != p[5]]
    assert not wrong, f"(M, N, K, wide, pinned, picked): {wrong}"


def test_graph_replay_after_warmup() -> None:
    """Decode runs this under CUDA graphs, with PDL: compile in warmup, capture,
    then replay with new activations copied into the captured input. One call per
    branch, in a chain, so a FlashInfer kernel follows cuBLAS and vice versa."""
    pdl = True
    shapes = [(1, 10240, 2560), (8, 2560, 6144), (1, 2560, 640), (8, 12288, 2560)]
    assert [plan(*s).kind for s in shapes] == ["direct", "splitk", "cublas", "splitk"]
    ins = [_build(m, n, k, seed=i) for i, (m, n, k) in enumerate(shapes)]
    static = [a.clone() for a, _ in ins]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            [op(a, b, pdl) for a, (_, b) in zip(static, ins)]
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = [op(a, b, pdl) for a, (_, b) in zip(static, ins)]
    for trial in range(3):
        g = torch.Generator(device="cuda").manual_seed(100 + trial)
        for a in static:
            a.copy_(torch.randn(a.shape, generator=g, device="cuda").to(a.dtype))
        graph.replay()
        torch.cuda.synchronize()
        for a, (_, b), out in zip(static, ins, outs):
            _compare(out, op.reference(a, b))


#: `(M, N, K, wide, branch)`: the rows `wide` 3 / 4 add at 17..32 (`_WIDE32`) and those
#: they leave alone.
_WIDE32_PINS = (
    (17, 4352, 2560, 3, "splitk"),
    (20, 4120, 2560, 3, "splitk"),
    (32, 2560, 1536, 3, "splitk"),
    (24, 1288, 2560, 4, "splitk"),  # wide 4 delegates to wide 2 (up to WIDE_MAX_ROWS=32)
    (20, 2560, 640, 4, "splitk"),  # shared expert down on split-K default tactic
    (20, 2560, 2560, 4, "splitk"),  # PLE projection on split-K default tactic
    (33, 4352, 2560, 3, "cublas"),  # past WIDE32_MAX_ROWS
    (33, 1288, 2560, 4, "cublas"),  # past WIDE_MAX_ROWS=32
    (20, 4352, 2560, 1, "splitk"),  # wide 1 serves up to WIDE_MAX_ROWS=32 for tep4/tep8
    (24, 1296, 2560, 2, "splitk"),  # wide 2 serves up to WIDE_MAX_ROWS=32
    (33, 1296, 2560, 2, "cublas"),  # past WIDE_MAX_ROWS=32
)


def test_plan_pins_the_wide32_rows() -> None:
    picked = [(m, n, k, w, want, plan(m, n, k, w).kind) for m, n, k, w, want in _WIDE32_PINS]
    wrong = [p for p in picked if p[4] != p[5]]
    assert not wrong, f"(M, N, K, wide, pinned, picked): {wrong}"
    # wide 3 pins the no-split 9-stage tactic at 17..32 rows, distinct from wide 1's split-2 tactic.
    assert plan(20, 4352, 2560, 3).tactic != plan(20, 4352, 2560, 1).tactic


@pytest.mark.parametrize("m", [1, 2, 4, 8, 9, 12, 16])
@pytest.mark.parametrize(
    "nk", [(4352, 2560), (4120, 2560), (2560, 1536), (1288, 2560), (1296, 2560), (2560, 640)]
)
def test_plan_wide32_keeps_the_rows_up_to_16(m, nk) -> None:
    """`wide` 3 / 4 change nothing at up to 16 rows: they are `wide` 1 / 2 there."""
    assert plan(m, *nk, 3) == plan(m, *nk, 1)
    assert plan(m, *nk, 4) == plan(m, *nk, 2)


@pytest.mark.parametrize("m", [17, 20, 24, 28, 32])
def test_wide32_rows_eager_and_replayed(m) -> None:
    """The `_WIDE32` rows of a tep4 step (attention and GDN input, o / GDN out) in one chain:
    eagerly within the band of the fp32 reference, then captured with PDL and replayed over
    fresh activations; the replay is bitwise the eager call on the same activations (same
    kernel, same tactic, one fixed summation order)."""
    pdl = True
    shapes = [((4352, 2560), 3), ((4120, 2560), 3), ((2560, 1536), 3)]
    assert all(plan(m, n, k, w).kind == "splitk" for (n, k), w in shapes)
    ins = [_build(m, n, k, seed=1000 + 10 * m + i) for i, ((n, k), _) in enumerate(shapes)]
    eager = [op(a, b, pdl, w) for (a, b), (_, w) in zip(ins, shapes)]
    torch.cuda.synchronize()
    for (a, b), out in zip(ins, eager):
        _compare(out, op.reference(a, b))
    static = [a.clone() for a, _ in ins]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            [op(a, b, pdl, w) for a, (_, b), (_, w) in zip(static, ins, shapes)]
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = [op(a, b, pdl, w) for a, (_, b), (_, w) in zip(static, ins, shapes)]
    for trial in range(3):
        g = torch.Generator(device="cuda").manual_seed(200 + trial)
        for a in static:
            a.copy_(torch.randn(a.shape, generator=g, device="cuda").to(a.dtype))
        graph.replay()
        torch.cuda.synchronize()
        for a, (_, b), (_, w), out in zip(static, ins, shapes, outs):
            _compare(out, op.reference(a, b))
            assert torch.equal(out, op(a, b, pdl, w))


def _padded(m, n, k):
    """A row-padded mat_a and a column-padded mat_b: dense along K, leading
    dimension 2K. Both are views a caller gets by slicing a wider tensor."""
    a = torch.randn(m, 2 * k, dtype=torch.bfloat16, device="cuda")[:, :k]
    w = (torch.randn(n, 2 * k, device="cuda") * k**-0.5).to(torch.bfloat16)[:, :k]
    return a, w.t()


def test_guard_refuses_a_padded_mat_b() -> None:
    """Why the guard exists: the cuBLAS branch ignores mat_b's leading dimension
    and silently computes a different product."""
    a, b = _padded(4, 640, 640)
    a = a.contiguous()
    assert plan(4, 640, 640).kind == "cublas" and b.stride() == (1, 1280)
    with pytest.raises(AssertionError):
        _compare(op(a, b), op.reference(a, b))
    with pytest.raises(AssertionError, match="column-major"):
        with validating(op):
            op(a, b)
