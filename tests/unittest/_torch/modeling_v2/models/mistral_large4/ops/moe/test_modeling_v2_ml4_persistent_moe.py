# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for SM103 ml4_persistent_moe OpWrappers."""

from __future__ import annotations

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.moe.ml4_persistent_moe import (
    fused_add_shared_residual_rmsnorm_op,
    fused_fp8_shared_expert_low_m_op,
    fused_router_topk_nvfp4_quant_op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires GB300/SM103",
)


@pytest.mark.parametrize(
    "cell",
    fused_router_topk_nvfp4_quant_op.CELLS,
    ids=[c.why[:44] for c in fused_router_topk_nvfp4_quant_op.CELLS],
)
def test_router_topk_nvfp4_cells(cell, certifying) -> None:  # noqa: F811
    certifying(fused_router_topk_nvfp4_quant_op)
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    m, h, e = cell.spec["rows"], cell.spec["hidden"], cell.spec["experts"]
    o = (torch.randn(m, h, device="cuda", generator=g) * 0.25).to(torch.bfloat16)
    router_rm = (torch.randn(e, h, device="cuda", generator=g) * 0.05).to(torch.bfloat16)
    gs = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    ids, rw, xq, xs = fused_router_topk_nvfp4_quant_op(
        o, router_rm, gs, weights_dtype=torch.bfloat16
    )
    r_ids, r_rw, r_xq, r_xs = fused_router_topk_nvfp4_quant_op.reference(
        o, router_rm, gs, weights_dtype=torch.bfloat16
    )
    assert ids.shape == r_ids.shape and rw.shape == r_rw.shape
    assert xq.shape == r_xq.shape and xs.numel() == r_xs.numel()


@pytest.mark.parametrize(
    "cell",
    fused_add_shared_residual_rmsnorm_op.CELLS,
    ids=[c.why[:44] for c in fused_add_shared_residual_rmsnorm_op.CELLS],
)
def test_add_shared_res_norm_cells(cell, certifying) -> None:  # noqa: F811
    certifying(fused_add_shared_residual_rmsnorm_op)
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    m, h, eps = cell.spec["rows"], cell.spec["hidden"], cell.spec["eps"]
    routed = torch.randn(m, h, device="cuda", generator=g).to(torch.bfloat16)
    shared = torch.randn(m, h, device="cuda", generator=g).to(torch.bfloat16)
    residual = torch.randn(m, h, device="cuda", generator=g).to(torch.bfloat16)
    weight = torch.randn(h, device="cuda", generator=g).to(torch.bfloat16)
    ref_out, ref_res = fused_add_shared_residual_rmsnorm_op.reference(
        routed, shared, residual, weight, eps
    )
    out = fused_add_shared_residual_rmsnorm_op(routed, shared, residual, weight, eps)
    torch.testing.assert_close(residual, ref_res, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    "cell",
    fused_fp8_shared_expert_low_m_op.CELLS,
    ids=[c.why[:44] for c in fused_fp8_shared_expert_low_m_op.CELLS],
)
def test_fp8_shared_low_m_cells(cell, certifying) -> None:  # noqa: F811
    certifying(fused_fp8_shared_expert_low_m_op)
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    m, inter, h = cell.spec["m"], cell.spec["inter"], cell.spec["hidden"]
    x = (torch.randn(m, h, device="cuda", generator=g) * 0.2).to(torch.bfloat16)
    w_gu = (torch.randn(2 * inter, h, device="cuda", generator=g) * 0.2).to(torch.float8_e4m3fn)
    w_dn = (torch.randn(h, inter, device="cuda", generator=g) * 0.2).to(torch.float8_e4m3fn)
    ws_gu = torch.full(
        (2 * inter, math.ceil(h / 512)), 0x7F7F7F7F, device="cuda", dtype=torch.int32
    )
    ws_dn = torch.full((h, math.ceil(inter / 512)), 0x7F7F7F7F, device="cuda", dtype=torch.int32)
    out = fused_fp8_shared_expert_low_m_op(x, w_gu, ws_gu, w_dn, ws_dn)
    ref = fused_fp8_shared_expert_low_m_op.reference(x, w_gu, ws_gu, w_dn, ws_dn)
    torch.testing.assert_close(out, ref, rtol=3e-2, atol=3e-2)
