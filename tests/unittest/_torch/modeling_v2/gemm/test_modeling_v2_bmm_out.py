# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the bmm_out catalog entry."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.catalog.gemm.bmm_out import bmm_out as op  # noqa: E501

__extra_import_path__ = [".."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import (  # noqa: E402,F401 — path above; certifying is a pytest fixture
    assert_within_ulp,
    certifying,
    validating,
)

assert torch.cuda.is_available(), "bmm_out requires a CUDA device"


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """One GEMM's worth of accumulation-order difference.

    Kernel and reference consume bit-identical operands and differ only in
    the order cuBLAS and torch sum over K. Over random operands a few
    outputs land near zero, where that reordering shows up as a relative
    difference of 10 on an absolute difference of 1.5e-4 -- which is what
    torch's default band rejects, and what no bf16 result could represent
    anyway: one ulp at these rows' scale is about 6e-1.

    So: 4 half-ULPs (ULP=2^-8) element-wise against the row scale, 2 half-ULPs
    of relative RMS. Measured worst case across this entry's cells is 1.9845
    half-ULPs (<= 1 bf16 LSB) element-wise and 0.0254 half-ULPs relative RMS,
    leaving 2x element-wise and 78x RMS margin while rejecting wrong products
    by orders of magnitude.
    """
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0)


def _build(spec, seed):
    """Materialize one cell.

    `transposed_out` is the part a spec cannot express as a plain `empty`: the
    targets hand the op a transposed view of a buffer the forward already
    holds, so the product lands in place. The parent buffer comes back too,
    because "did it land there" is the thing worth asserting.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    b, m, k, n, dt = spec["batch"], spec["m"], spec["k"], spec["n"], spec["dtype"]
    a = torch.randn(b, m, k, generator=g, device="cuda").to(dt)
    w = torch.randn(b, k, n, generator=g, device="cuda").to(dt)
    if spec["transposed_out"]:
        parent = torch.zeros(m, b, n, dtype=dt, device="cuda")
        out = torch.transpose(parent, 0, 1)
        # Only a decode-shaped cell escapes this: transposing a dim of extent 1
        # leaves a tensor torch still calls contiguous, so the assertion would
        # be about the shape rather than about the view.
        assert m == 1 or not out.is_contiguous()
    else:
        parent = torch.zeros(b, m, n, dtype=dt, device="cuda")
        out = parent
    return a, w, out, parent


# The shapes each shipped target calls this entry with, by target directory
# under `models/`. The entry's own `CELLS` are the op's whoever calls it.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "deepseek_v3/r1_0528_nvfp4__sm_10x__default": (
        Cell(
            why="deepseek default at attention TP8, decode absorb: 16 heads per rank",
            spec=dict(batch=16, m=1, k=128, n=512, dtype=torch.bfloat16, transposed_out=True),
        ),
        Cell(
            why="deepseek default at attention TP4, decode expand: 32 heads per rank",
            spec=dict(batch=32, m=1, k=512, n=128, dtype=torch.bfloat16, transposed_out=True),
        ),
        Cell(
            why="deepseek default at attention TP2, prefill-height absorb: 64 heads per rank",
            spec=dict(batch=64, m=2048, k=128, n=512, dtype=torch.bfloat16, transposed_out=True),
        ),
    ),
    "mistral_large4/mistral_large_4_nvfp4__sm_103__tep": (
        Cell(
            why="ML4 tep4 absorb: 16 heads per rank, qk_nope 64 -> kv_lora 512",
            spec=dict(batch=16, m=16, k=64, n=512, dtype=torch.bfloat16, transposed_out=True),
        ),
        Cell(
            why="ML4 tep4 expand: 16 heads per rank, kv_lora 512 -> v_head 128",
            spec=dict(batch=16, m=16, k=512, n=128, dtype=torch.bfloat16, transposed_out=True),
        ),
    ),
}

CELLS = certified_cells(op, TARGET_CELLS)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    a, w, out, parent = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    parent_ptr = parent.data_ptr()
    # Identity, not equality: the op must have written this very buffer and
    # returned it, not produced a copy that happens to match.
    assert op(a, w, out) is out, "the op writes in place and returns what it wrote"
    # The product has to be in the caller's buffer, not in a replacement the op
    # allocated: that is the whole reason this op exists over torch.bmm.
    assert parent.data_ptr() == parent_ptr
    _compare(out, op.reference(a, w, out))


@pytest.mark.parametrize(
    ("batch", "m"),
    [(8, 6), (8, 384), (16, 64), (64, 64)],
    ids=lambda v: str(v),
)
def test_mla_fused_query_strided_views_and_overwrite(batch, m, certifying) -> None:  # noqa: F811
    """MLA absorb into fused_q[:, :, :512] from q[:, :, :192]: in-place, no clobber, overwrites."""
    certifying(op)
    g = torch.Generator(device="cuda").manual_seed(42 + batch * 1000 + m)
    q_buf = torch.randn(m, batch, 256, generator=g, device="cuda").to(torch.bfloat16)
    a = q_buf[:, :, :192].transpose(0, 1)
    w_t = (
        torch.randn(batch, 512, 192, generator=g, device="cuda").to(torch.bfloat16).transpose(1, 2)
    )
    w_c = w_t.contiguous()
    fq = torch.full((m, batch, 576), 3.25, dtype=torch.bfloat16, device="cuda")
    rope_orig = fq[:, :, 512:].clone()
    out = fq[:, :, :512].transpose(0, 1)
    fq_ptr = fq.data_ptr()

    assert op(a, w_t, out) is out
    assert fq.data_ptr() == fq_ptr
    assert torch.equal(fq[:, :, 512:], rope_orig), "trailing RoPE slice was modified"
    out_from_t = out.clone()

    fq[:, :, :512].fill_(-7.5)
    assert op(a, w_c, out) is out
    assert torch.equal(out, out_from_t), "transposed-view b diverged from contiguous b"
    _compare(out, op.reference(a, w_c, out))


@pytest.mark.parametrize(
    ("batch", "m", "k", "n"),
    [
        (8, 1, 192, 512),
        (8, 6, 192, 512),
        (8, 384, 192, 512),
        (8, 6, 512, 256),
        (64, 64, 512, 256),
    ],
)
def test_cuda_graph_capture_replay(batch, m, k, n) -> None:
    """Captured replay on fresh inputs is bitwise equal to eager execution."""
    g = torch.Generator(device="cuda").manual_seed(99 + batch * 1000 + m + k)
    a = torch.randn(batch, m, k, generator=g, device="cuda").to(torch.bfloat16)
    w = torch.randn(batch, k, n, generator=g, device="cuda").to(torch.bfloat16)
    parent = torch.zeros(m, batch, n, dtype=torch.bfloat16, device="cuda")
    out = parent.transpose(0, 1)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        op(a, w, out)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        op(a, w, out)

    a_new = torch.randn(batch, m, k, generator=g, device="cuda").to(torch.bfloat16)
    a.copy_(a_new)
    parent.fill_(9.0)
    graph.replay()
    torch.cuda.synchronize()

    parent_eager = torch.full((m, batch, n), 9.0, dtype=torch.bfloat16, device="cuda")
    out_eager = parent_eager.transpose(0, 1)
    op(a_new, w, out_eager)
    assert torch.equal(out, out_eager)


def test_empty_m_is_noop() -> None:
    a = torch.empty(8, 0, 192, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(8, 192, 512, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(0, 8, 512, dtype=torch.bfloat16, device="cuda").transpose(0, 1)
    with validating(op):
        assert op(a, w, out) is out


def test_compare_rejects_wrong_head_mapping() -> None:
    """Negative control: permuting head batches fails the comparison band."""
    a, w, out, _ = _build(
        dict(batch=8, m=64, k=192, n=512, dtype=torch.bfloat16, transposed_out=True), seed=7
    )
    op(a, w, out)
    ref = op.reference(a, w, out)
    with pytest.raises(AssertionError):
        _compare(out.roll(1, dims=0), ref)


def _ok(dtype=torch.bfloat16):
    a = torch.randn(4, 8, 16, dtype=dtype, device="cuda")
    w = torch.randn(4, 16, 32, dtype=dtype, device="cuda")
    out = torch.zeros(4, 8, 32, dtype=dtype, device="cuda")
    return a, w, out


def test_guard_refuses_a_wrong_shaped_out() -> None:
    """The op silently reallocates it, detaching the caller's buffer."""
    a, w, _ = _ok()
    with pytest.raises(AssertionError, match=r"out must be \[B, M, N\]"):
        with validating(op):
            op(a, w, torch.zeros(4, 8, 31, dtype=torch.bfloat16, device="cuda"))


def test_guard_refuses_a_2d_operand() -> None:
    a, w, out = _ok()
    with pytest.raises(AssertionError, match="must be 3D"):
        with validating(op):
            op(a[0], w, out)


def test_guard_refuses_mixed_dtypes() -> None:
    """Promoted rather than rejected, which changes the required out dtype."""
    a, w, out = _ok()
    with pytest.raises(AssertionError, match="share one dtype"):
        with validating(op):
            op(a, w.to(torch.float16), out)
