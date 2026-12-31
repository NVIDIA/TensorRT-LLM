# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the kimi_k3_attn_res_moe_add_rmsnorm catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.kernels.blackwell import kimi_k3_attn_res as _k3_ar
from tensorrt_llm._torch.modeling_v2.catalog.residual.kimi_k3_attn_res_moe_add_rmsnorm import (
    kimi_k3_attn_res_moe_add_rmsnorm as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "kimi_k3_attn_res_moe_add_rmsnorm requires CUDA"
if not _k3_ar.is_supported_device(torch.cuda.current_device()):
    pytest.skip("requires supported Blackwell SM100/SM103/SM107", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    m, n, h, eps = s["m"], s["n"], s["h"], s["eps"]
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    residual = (torch.randn((m, h), generator=g, device="cuda") * 0.5).bfloat16()
    routed = (torch.randn((m, h), generator=g, device="cuda") * 0.25).bfloat16()
    shared = (torch.randn((m, h), generator=g, device="cuda") * 0.25).bfloat16()
    block = (torch.randn((n - 1, m, h), generator=g, device="cuda") * 0.5).bfloat16()
    res_w = (torch.randn((h,), generator=g, device="cuda") * 0.05).bfloat16()
    rms_w = (1.0 + 0.1 * torch.randn((h,), generator=g, device="cuda")).bfloat16()
    out_w = (1.0 + 0.1 * torch.randn((h,), generator=g, device="cuda")).bfloat16()

    got_pfx, got_out = op(residual, routed, shared, block, res_w, rms_w, out_w, eps, eps)
    ref_pfx, ref_out = op.reference(residual, routed, shared, block, res_w, rms_w, out_w, eps, eps)
    assert torch.equal(got_pfx, ref_pfx)
    assert_within_ulp(got_out, ref_out, element_ulp=6.0, rms_ulp=2.0, ulp=ULP[torch.bfloat16])


def test_guards_refuse_bad_shared_shape_and_hidden() -> None:
    r = torch.empty((4, 7168), dtype=torch.bfloat16, device="cuda")
    b = torch.empty((3, 4, 7168), dtype=torch.bfloat16, device="cuda")
    w = torch.ones((7168,), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="unsupported inputs"):
        with validating(op):
            op(r, r, r[:, :4096].contiguous(), b, w, w, w, 1e-6, 1e-6)
    with pytest.raises(AssertionError, match="unsupported inputs"):
        with validating(op):
            op(
                torch.empty((4, 384), dtype=torch.bfloat16, device="cuda"),
                torch.empty((4, 384), dtype=torch.bfloat16, device="cuda"),
                torch.empty((4, 384), dtype=torch.bfloat16, device="cuda"),
                torch.empty((3, 4, 384), dtype=torch.bfloat16, device="cuda"),
                w[:384],
                w[:384],
                w[:384],
                1e-6,
                1e-6,
            )
