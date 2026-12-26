# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the flashinfer_mm_mxfp8 catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.flashinfer_mm_mxfp8 import (
    flashinfer_mm_mxfp8 as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

if (
    not torch.cuda.is_available()
    or get_sm_version() not in (100, 103, 107)
    or getattr(torch.ops.trtllm, "flashinfer_mm_mxfp8", None) is None
):
    pytest.skip(
        "flashinfer_mm_mxfp8 requires SM100/SM103/SM107 and trtllm::flashinfer_mm_mxfp8",
        allow_module_level=True,
    )


def _build(spec: dict, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    m, n, k = spec["m"], spec["n"], spec["k"]
    x_bf16 = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    w_bf16 = (torch.randn(n, k, generator=g, device="cuda") * 0.05).to(torch.bfloat16)
    act, act_scale = torch.ops.trtllm.mxfp8_quantize(x_bf16, True, 32)
    weight, weight_scale = torch.ops.trtllm.mxfp8_quantize(w_bf16, True, 32)
    return act, act_scale, weight, weight_scale, spec["output_dtype"]


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    out = op(*args)
    ref = op.reference(*args)
    assert out.shape == (cell.spec["m"], cell.spec["n"])
    assert out.dtype == cell.spec["output_dtype"]
    ulp = ULP[torch.float16] if out.dtype == torch.float16 else ULP[torch.bfloat16]
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=1.0, ulp=ulp)


def test_guard_refuses_bad_scale_and_strided() -> None:
    args = list(_build(op.CELLS[0].spec, seed=13))
    bad_scale = list(args)
    bad_scale[1] = args[1][:-4]
    with pytest.raises(AssertionError, match="act_scale must be 1-D swizzled"):
        with validating(op):
            op(*bad_scale)

    bad_act = list(args)
    bad_act[0] = args[0][:, ::2]
    with pytest.raises(AssertionError, match="must match weight K|contiguous"):
        with validating(op):
            op(*bad_act)
