# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the mxfp8_mxfp8_gemm_autotuned catalog entry."""

from __future__ import annotations

import zlib
from dataclasses import replace

import pytest
import torch

from tensorrt_llm._torch.autotuner import autotune
from tensorrt_llm._torch.modeling_v2.catalog.gemm.mxfp8_mxfp8_gemm_autotuned import (
    Mxfp8Mxfp8GemmAutotuned,
)
from tensorrt_llm._torch.modeling_v2.catalog.gemm.mxfp8_mxfp8_gemm_autotuned import (
    mxfp8_mxfp8_gemm_autotuned as op,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.gemm import GemmWeights
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

if not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107):
    pytest.skip("mxfp8_mxfp8_gemm_autotuned requires SM100/SM103/SM107", allow_module_level=True)


def _quantize_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.trtllm.mxfp8_quantize(x, True, 32)


def _build(spec: dict, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    m, n, k = spec["m"], spec["n"], spec["k"]
    x_bf16 = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    w_bf16 = (torch.randn(n, k, generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    act, act_scale = _quantize_mxfp8(x_bf16)
    weight, weight_scale = _quantize_mxfp8(w_bf16)
    global_scale = torch.tensor([spec["scale"]], dtype=torch.float32, device="cuda")
    return act, act_scale, weight, weight_scale, global_scale, spec["output_dtype"]


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    out = op(*args)
    ref = op.reference(*args)
    assert out.shape == (cell.spec["m"], cell.spec["n"])
    assert out.dtype == cell.spec["output_dtype"]
    if out.dtype == torch.float32:
        assert_within_ulp(out, ref, element_ulp=64.0, rms_ulp=16.0, ulp=ULP[torch.float32])
    elif out.dtype == torch.float16:
        assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=1.0, ulp=ULP[torch.float16])
    else:
        assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=1.0, ulp=ULP[torch.bfloat16])


def test_autotuned_cache_matches_fallback() -> None:
    args = _build(op.CELLS[1].spec, seed=99)
    cold = op(*args)
    with autotune():
        op(*args)
    warm = op(*args)
    assert_within_ulp(warm, cold, element_ulp=4.0, rms_ulp=1.0, ulp=ULP[torch.bfloat16])

    spec = op.CELLS[1].spec
    layout = Mxfp8Mxfp8GemmAutotuned.weight_layout()
    bundle = GemmWeights(
        weight=args[2],
        weight_scale=args[3],
        alpha=args[4],
        hidden_size=spec["k"],
        out_features=spec["n"],
        layout=layout,
    )
    with validating(op):
        out_b = op(args[0], args[1], None, None, None, spec["output_dtype"], weights=bundle)
    assert_within_ulp(out_b, cold, element_ulp=4.0, rms_ulp=1.0, ulp=ULP[torch.bfloat16])

    bad_bundle = replace(bundle, layout=replace(layout, weight_order="col_major"))
    with pytest.raises(AssertionError, match="GEMM weight layout mismatch"):
        with validating(op):
            op(args[0], args[1], None, None, None, spec["output_dtype"], weights=bad_bundle)


def test_guards_refuse_wrong_scale_layout_and_global_scale() -> None:
    args = list(_build(op.CELLS[1].spec, seed=7))
    bad_scale = list(args)
    bad_scale[1] = args[1][:-4]
    with pytest.raises(AssertionError, match="act_scale must be 1-D swizzled"):
        with validating(op):
            op(*bad_scale)

    bad_global = list(args)
    bad_global[4] = torch.ones(2, dtype=torch.float32, device="cuda")
    with pytest.raises(AssertionError, match="global_scale must have 1 element"):
        with validating(op):
            op(*bad_global)
