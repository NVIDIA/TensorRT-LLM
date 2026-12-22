# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the cublas_scaled_mm catalog entry."""

from __future__ import annotations

import zlib
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_scaled_mm import CublasScaledMm
from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_scaled_mm import cublas_scaled_mm as op
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import GemmWeights

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "cublas_scaled_mm requires a CUDA device"

_E4M3_MAX = 448.0


def _build(spec: dict, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    m, n, k = spec["m"], spec["n"], spec["k"]
    a = torch.randn(m, k, generator=g, device="cuda")
    w = torch.randn(n, k, generator=g, device="cuda") * 0.05
    scale_a = (a.abs().amax() / _E4M3_MAX).clamp_min(1e-6).reshape(1)
    scale_b = (w.abs().amax() / _E4M3_MAX).clamp_min(1e-6).reshape(1)
    mat_a = (a / scale_a).to(torch.float8_e4m3fn)
    mat_b = (w / scale_b).to(torch.float8_e4m3fn).t()
    bias = (torch.randn(n, generator=g, device="cuda") * 0.1).bfloat16() if spec["bias"] else None
    out_dtype = spec["out_dtype"]
    d_scale = None
    if out_dtype == torch.float8_e4m3fn:
        raw = op.reference(
            mat_a, mat_b, scale_a, scale_b, bias, torch.bfloat16, epilogue=spec["epilogue"]
        )
        d_scale = (_E4M3_MAX / raw.float().abs().amax().clamp_min(1e-6)).reshape(1)
    return mat_a, mat_b, scale_a, scale_b, bias, out_dtype, 0, None, spec["epilogue"], d_scale


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    out = op(*args)
    ref = op.reference(*args)
    assert out.shape == (cell.spec["m"], cell.spec["n"])
    assert out.dtype == cell.spec["out_dtype"]
    if out.dtype == torch.float8_e4m3fn:
        d_scale = args[9]
        out_f = out.float() / d_scale
        ref_f = ref.float() / d_scale
        assert F.cosine_similarity(out_f.flatten(), ref_f.flatten(), dim=0).item() > 0.99
        rel_l2 = ((out_f - ref_f).norm() / ref_f.norm().clamp_min(1e-6)).item()
        assert rel_l2 < 0.08
    else:
        ulp = ULP[torch.float16] if out.dtype == torch.float16 else ULP[torch.bfloat16]
        assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0, ulp=ulp)


def test_guards_refuse_vector_scales_and_strided_k() -> None:
    args = list(_build(op.CELLS[3].spec, seed=5))
    bad_scale = list(args)
    bad_scale[2] = torch.ones(args[0].shape[0], dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="scalar"):
        with validating(op):
            op(*bad_scale)

    bad_stride = list(args)
    wide_a = torch.randn(args[0].shape[0], args[0].shape[1] + 64, device="cuda").to(
        torch.float8_e4m3fn
    )
    bad_stride[0] = wide_a[:, : args[0].shape[1]]
    with pytest.raises(AssertionError, match="outer stride"):
        with validating(op):
            op(*bad_stride)

    spec = op.CELLS[3].spec
    layout = CublasScaledMm.weight_layout(bias_dtype=torch.bfloat16)
    bundle = GemmWeights(
        weight=args[1],
        alpha=args[3],
        bias=args[4],
        hidden_size=spec["k"],
        out_features=spec["n"],
        layout=layout,
    )
    with validating(op):
        out_b = op(args[0], None, args[2], None, None, spec["out_dtype"], weights=bundle)
    assert_within_ulp(
        out_b, op.reference(*args), element_ulp=4.0, rms_ulp=2.0, ulp=ULP[torch.bfloat16]
    )

    bad_bundle = replace(bundle, layout=replace(layout, weight_order="row_major"))
    with pytest.raises(AssertionError, match="GEMM weight layout mismatch"):
        with validating(op):
            op(args[0], None, args[2], None, None, spec["out_dtype"], weights=bad_bundle)
