# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the silu_and_mul_fp8_quantize_1x128_packed_ue8m0 catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.silu_and_mul_fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    silu_and_mul_fp8_quantize_1x128_packed_ue8m0 as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

if not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107):
    pytest.skip(
        "silu_and_mul_fp8_quantize_1x128_packed_ue8m0 requires SM100/SM103/SM107",
        allow_module_level=True,
    )


def _r128c4_valid_mask(m: int, k: int, total_size: int) -> torch.Tensor:
    """Boolean mask of valid live-row slots inside a 1-D R128c4 scale buffer."""
    num_sf_k = k // 32
    num_packed_sf_k = (num_sf_k + 3) // 4
    valid = torch.zeros(total_size, dtype=torch.bool, device="cuda")
    m_idx = torch.arange(m, device="cuda", dtype=torch.int64).view(-1, 1)
    sf_k_idx = torch.arange(num_sf_k, device="cuda", dtype=torch.int64).view(1, -1)
    offsets = (
        ((m_idx // 128 * num_packed_sf_k + sf_k_idx // 4) * 32 + m_idx % 32) * 4
        + (m_idx % 128) // 32
    ) * 4 + sf_k_idx % 4
    valid[offsets.flatten()] = True
    return valid


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = (torch.randn(s["m"], 2 * s["n"], generator=g, device="cuda") * 2.0).to(torch.bfloat16)

    codes, scale = op(x, s["swiglu_limit"], s["use_r128c4_layout"])
    ref_codes, ref_scale = op.reference(x, s["swiglu_limit"], s["use_r128c4_layout"])

    assert codes.shape == ref_codes.shape and codes.dtype == torch.float8_e4m3fn
    # __expf in the kernel's SiLU can differ by 1 e4m3 step at rare midpoints.
    mismatch_rate = (codes.view(torch.uint8) != ref_codes.view(torch.uint8)).float().mean().item()
    assert mismatch_rate < 0.005, f"code mismatch rate {mismatch_rate:.4f}"

    if s["use_r128c4_layout"]:
        assert scale.shape == ref_scale.shape and scale.dtype == torch.uint8
        valid = _r128c4_valid_mask(s["m"], s["n"], scale.numel())
        assert torch.equal(scale[valid], ref_scale[valid])
    else:
        assert scale.shape == ref_scale.shape and scale.stride() == ref_scale.stride()
        assert torch.equal(scale, ref_scale)


def test_guards_refuse_non_positive_limit_and_empty() -> None:
    x = torch.randn(4, 256, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="swiglu_limit"):
        with validating(op):
            op(x, 0.0, True)

    empty = torch.empty(0, 256, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="M must be positive"):
        with validating(op):
            op(empty, None, False)
