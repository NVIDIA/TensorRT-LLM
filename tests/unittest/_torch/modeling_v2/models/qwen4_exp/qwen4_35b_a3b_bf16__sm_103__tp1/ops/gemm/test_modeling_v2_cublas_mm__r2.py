# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for qwen4_35b_a3b_bf16's variant of the cublas_mm entry.

The variant's `CELLS` are the shared entry's own cell and this target's projections, so the test
drives `op.CELLS` directly; the other targets' shapes stay with the catalog entry's test, which
certifies them against the shared entry they call.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen4_35b_a3b_bf16__sm_103__tp1.ops.gemm.cublas_mm__r2 import (  # noqa: E501
    cublas_mm as op,
)

__extra_import_path__ = ["../../../../.."]
from _validating import (  # noqa: E402,F401 — path above; fixture by name
    ULP,
    assert_within_ulp,
    certifying,
    validating,
)

assert torch.cuda.is_available(), "cublas_mm requires a CUDA device"

_BF16_ULP = ULP[torch.bfloat16]


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """One GEMM's worth of accumulation-order difference.

    Kernel and reference consume bit-identical operands and differ only in
    the order cuBLAS and torch sum over K, then in the final rounding. So: 4
    bf16 ulp element-wise against the row scale, 2 ulp of relative RMS, the
    shared entry's band. Scored in bf16 ulp even when the output is fp32: the
    operands are bf16, so the fp32 out_dtype the HC first projection asks for
    is a wider container for a bf16-limited product, not a more precise one.

    Measured on sm_103 over the cells: worst element 1.98 ulp (a bf16 output
    rounding flip next to a row's maximum is up to 2), worst relative RMS 0.045
    ulp. `test_the_band_refuses_a_wrong_product` puts a sum short of 16 products
    of K at 11-22 ulp of RMS and a dropped bias at 5.8: at least 2.9x past the
    RMS band, against 44x of margin for the kernel.
    """
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0, ulp=_BF16_ULP)


def _ulps(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    """`_compare`'s two figures in bf16 ulp: the worst element against its row's scale, and
    the relative RMS."""
    o = out.float().reshape(-1, out.shape[-1])
    r = ref.float().reshape(-1, ref.shape[-1])
    scale = r.abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
    element = ((o - r).abs() / scale).max().item() / _BF16_ULP
    rms = ((o - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt().clamp_min(1e-9)).item()
    return element, rms / _BF16_ULP


def _build(spec, seed):
    """Materialize one cell.

    `mat_b` is built as [N, K] and transposed, because that is the one thing a
    spec cannot say: the op reads it column-major, and a stored weight's `.t()`
    already is that, which is why no transpose kernel runs in a target. With
    `rows`, the weight is `[rows, K]` and `mat_b` the first N columns of its
    `.t()` (column stride still K); rows from `live` on are zero.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    m, k, n, dt = spec["m"], spec["k"], spec["n"], spec["dtype"]
    mat_a = torch.randn(m, k, generator=g, device="cuda").to(dt)
    w = torch.randn(spec.get("rows", n), k, generator=g, device="cuda").to(dt)
    if "live" in spec:
        w[spec["live"] :] = 0
    mat_b = w.t()[:, :n]
    out_dtype = spec["out_dtype"]
    bias = None
    if spec["bias"]:
        bias = torch.randn(n, generator=g, device="cuda").to(out_dtype or dt)
    return mat_a, mat_b, bias, out_dtype


def _cell_id(cell) -> str:
    s = cell.spec
    tail = ("-bias" if s["bias"] else "") + ("-fp32" if s["out_dtype"] is torch.float32 else "")
    return f"m{s['m']}-n{s['n']}-k{s['k']}{tail}"


@pytest.mark.parametrize("cell", op.CELLS, ids=[_cell_id(c) for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    certifying(op)
    mat_a, mat_b, bias, out_dtype = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    out = op(mat_a, mat_b, bias, out_dtype)
    assert out.shape == (mat_a.shape[0], mat_b.shape[1])
    assert out.dtype is (out_dtype or mat_a.dtype)
    ref = op.reference(mat_a, mat_b, bias, out_dtype)
    element, rms = _ulps(out, ref)
    print(f"[{_cell_id(cell)}] element {element:.3e} ulp, relative RMS {rms:.3e} ulp")
    _compare(out, ref)


@pytest.mark.parametrize(
    "spec",
    [
        dict(m=64, k=2048, n=2048, dtype=torch.bfloat16, bias=True, out_dtype=None),
        dict(m=64, k=8192, n=260, dtype=torch.bfloat16, bias=False, out_dtype=torch.float32),
    ],
    ids=["bf16-bias-k2048", "fp32-out-k8192"],
)
def test_the_band_refuses_a_wrong_product(spec) -> None:
    """The band is wide enough for accumulation order and narrow enough for a wrong product.

    Two near-misses a projection could make: the sum missing its last 16 products of K (one
    MMA k-step), and, with a bias, the bias left off. Each must fail `_compare`; the kernel on
    the same operands must pass it.
    """
    mat_a, mat_b, bias, out_dtype = _build(spec, seed=7)
    ref = op.reference(mat_a, mat_b, bias, out_dtype)
    out = op(mat_a, mat_b, bias, out_dtype)
    _compare(out, ref)
    wrong = {
        "short K": op.reference(mat_a[:, :-16].contiguous(), mat_b[:-16], bias, out_dtype),
    }
    if bias is not None:
        wrong["no bias"] = op.reference(mat_a, mat_b, None, out_dtype)
    print(f"[{spec['k']}] kernel: element %.3e ulp, RMS %.3e ulp" % _ulps(out, ref))
    for name, value in wrong.items():
        print(f"[{spec['k']}] {name}: element %.3e ulp, RMS %.3e ulp" % _ulps(value, ref))
        with pytest.raises(AssertionError):
            _compare(value, ref)


def _ok(dtype=torch.bfloat16):
    a = torch.randn(8, 64, dtype=dtype, device="cuda")
    b = torch.randn(32, 64, dtype=dtype, device="cuda").t()
    return a, b


def test_guard_refuses_a_row_major_mat_b() -> None:
    """Read column-major regardless; a row-major b is a different product."""
    a, _ = _ok()
    b = torch.randn(64, 32, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="column-major"):
        with validating(op):
            op(a, b)


def test_guard_refuses_a_strided_mat_a() -> None:
    a = torch.randn(8, 128, dtype=torch.bfloat16, device="cuda")[:, :64]
    _, b = _ok()
    with pytest.raises(AssertionError, match="row-major"):
        with validating(op):
            op(a, b)


def test_guard_refuses_a_bias_in_the_wrong_dtype() -> None:
    """Accepted by the op, and the result is silently wrong."""
    a, b = _ok()
    bias = torch.randn(32, dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="bias dtype"):
        with validating(op):
            op(a, b, bias)


def test_guard_refuses_a_bias_on_fp32_inputs() -> None:
    """The op takes it and never adds it."""
    a, b = _ok(torch.float32)
    bias = torch.randn(32, dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="silently ignored"):
        with validating(op):
            op(a, b, bias)
