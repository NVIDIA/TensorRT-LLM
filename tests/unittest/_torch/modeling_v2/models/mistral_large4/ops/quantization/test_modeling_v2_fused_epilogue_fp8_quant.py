# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for SM103 fused_epilogue_fp8_quant entries."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fused_epilogue_fp8_quant import (  # noqa: E501
    add_rmsnorm_dual_nvfp4_fp8_quant,
    add_rmsnorm_fp8_quant,
    layer_norm_fp8_quant,
    silu_and_mul_fp8_quant,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires GB300/SM103",
)


def _dequant_1x128(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    rows, k = codes.shape
    nb = k // 128
    bytes_u8 = scale.contiguous().view(torch.uint8).reshape(rows, -1)[:, :nb]
    fp32_scales = torch.bitwise_left_shift(bytes_u8.to(torch.int32), 23).view(torch.float32)
    return (codes.float().view(rows, nb, 128) * fp32_scales.unsqueeze(-1)).view(rows, k)


@pytest.mark.parametrize(
    "cell", silu_and_mul_fp8_quant.CELLS, ids=[c.why[:44] for c in silu_and_mul_fp8_quant.CELLS]
)
def test_silu_mul_fp8_cells(cell, certifying) -> None:  # noqa: F811
    certifying(silu_and_mul_fp8_quant)
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    gu = (torch.randn(cell.spec["rows"], 2 * cell.spec["k"], device="cuda", generator=g) * 0.5).to(
        torch.bfloat16
    )
    codes, scale = silu_and_mul_fp8_quant(gu)
    ref_codes, ref_scale = silu_and_mul_fp8_quant.reference(gu)
    assert codes.shape == ref_codes.shape and scale.shape == ref_scale.shape
    dq_out = _dequant_1x128(codes, scale)
    dq_ref = _dequant_1x128(ref_codes, ref_scale)
    torch.testing.assert_close(dq_out, dq_ref, rtol=1.5e-1, atol=2e-2)
    cos = torch.nn.functional.cosine_similarity(dq_out.flatten(), dq_ref.flatten(), dim=0).item()
    assert cos >= 0.9995


@pytest.mark.parametrize(
    "cell", layer_norm_fp8_quant.CELLS, ids=[c.why[:44] for c in layer_norm_fp8_quant.CELLS]
)
def test_layer_norm_fp8_cells(cell, certifying) -> None:  # noqa: F811
    certifying(layer_norm_fp8_quant)
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    rows, h, eps = cell.spec["rows"], cell.spec["hidden"], cell.spec["eps"]
    x = torch.randn(rows, h, device="cuda", generator=g).to(torch.bfloat16)
    w = (torch.randn(h, device="cuda", generator=g) * 0.1 + 1.0).to(torch.bfloat16)
    b = (torch.randn(h, device="cuda", generator=g) * 0.05).to(torch.bfloat16)
    codes, scale = layer_norm_fp8_quant(x, w, b, eps)
    ref_codes, ref_scale = layer_norm_fp8_quant.reference(x, w, b, eps)
    assert codes.shape == ref_codes.shape and scale.shape == ref_scale.shape
    dq_out = _dequant_1x128(codes, scale)
    dq_ref = _dequant_1x128(ref_codes, ref_scale)
    torch.testing.assert_close(dq_out, dq_ref, rtol=1.5e-1, atol=3e-2)
    cos = torch.nn.functional.cosine_similarity(dq_out.flatten(), dq_ref.flatten(), dim=0).item()
    assert cos >= 0.9995


@pytest.mark.parametrize(
    "cell", add_rmsnorm_fp8_quant.CELLS, ids=[c.why[:44] for c in add_rmsnorm_fp8_quant.CELLS]
)
def test_add_rmsnorm_fp8_cells(cell, certifying) -> None:  # noqa: F811
    certifying(add_rmsnorm_fp8_quant)
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    rows, h, eps = cell.spec["rows"], cell.spec["hidden"], cell.spec["eps"]
    a = torch.randn(rows, h, device="cuda", generator=g).to(torch.bfloat16)
    res = torch.randn(rows, h, device="cuda", generator=g).to(torch.bfloat16)
    w = torch.randn(h, device="cuda", generator=g).to(torch.bfloat16)
    bf16_ref, res_ref, ref_codes, ref_scale = add_rmsnorm_fp8_quant.reference(a, res, w, eps)
    bf16_out, res_out, codes, scale = add_rmsnorm_fp8_quant(a, res, w, eps)
    torch.testing.assert_close(res_out, res_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(bf16_out, bf16_ref, rtol=2e-2, atol=2e-2)
    dq_out = _dequant_1x128(codes, scale)
    dq_ref = _dequant_1x128(ref_codes, ref_scale)
    torch.testing.assert_close(dq_out, dq_ref, rtol=1.5e-1, atol=3e-2)
    cos = torch.nn.functional.cosine_similarity(dq_out.flatten(), dq_ref.flatten(), dim=0).item()
    assert cos >= 0.9995


@pytest.mark.parametrize(
    "cell",
    add_rmsnorm_dual_nvfp4_fp8_quant.CELLS,
    ids=[c.why[:44] for c in add_rmsnorm_dual_nvfp4_fp8_quant.CELLS],
)
def test_add_rmsnorm_dual_cells(cell, certifying) -> None:  # noqa: F811
    certifying(add_rmsnorm_dual_nvfp4_fp8_quant)
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    rows, h, eps = cell.spec["rows"], cell.spec["hidden"], cell.spec["eps"]
    a = torch.randn(rows, h, device="cuda", generator=g).to(torch.bfloat16)
    res = torch.randn(rows, h, device="cuda", generator=g).to(torch.bfloat16)
    w = torch.randn(h, device="cuda", generator=g).to(torch.bfloat16)
    gs = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    bf16_ref, res_ref, ref_fp8, ref_fp8_s, ref_fp4, _ = add_rmsnorm_dual_nvfp4_fp8_quant.reference(
        a, res, w, gs, eps
    )
    bf16_out, res_out, fp8_codes, fp8_s, fp4_codes, _ = add_rmsnorm_dual_nvfp4_fp8_quant(
        a, res, w, gs, eps
    )
    torch.testing.assert_close(res_out, res_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(bf16_out, bf16_ref, rtol=2e-2, atol=2e-2)
    assert fp8_codes.shape == ref_fp8.shape and fp4_codes.shape == ref_fp4.shape
    cos = torch.nn.functional.cosine_similarity(
        _dequant_1x128(fp8_codes, fp8_s).flatten(),
        _dequant_1x128(ref_fp8, ref_fp8_s).flatten(),
        dim=0,
    ).item()
    assert cos >= 0.9995
