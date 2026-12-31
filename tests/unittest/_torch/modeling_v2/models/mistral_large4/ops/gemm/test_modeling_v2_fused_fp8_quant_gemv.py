# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the SM103 fused_fp8_quant_gemv and fused_swiglu_fp8_quant_gemv entries."""

from __future__ import annotations

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fused_fp8_quant_gemv import (
    fused_fp8_quant_gemv,
    fused_swiglu_fp8_quant_gemv,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires GB300/SM103",
)


def _rand_scales(n: int, k: int, gen: torch.Generator) -> torch.Tensor:
    k_words = math.ceil(k / 512)
    exps = torch.randint(125, 129, (k_words, n, 4), device="cuda", generator=gen, dtype=torch.uint8)
    return exps.view(torch.int32).squeeze(-1).t()


@pytest.mark.parametrize(
    "cell",
    fused_fp8_quant_gemv.CELLS,
    ids=[c.why[:44] for c in fused_fp8_quant_gemv.CELLS],
)
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(fused_fp8_quant_gemv)
    m, n, k = cell.spec["m"], cell.spec["n"], cell.spec["k"]
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    x = (torch.randn(m, k, device="cuda", generator=g) * 0.25).to(torch.bfloat16)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.25).to(torch.float8_e4m3fn)
    ws = _rand_scales(n, k, g)
    out = fused_fp8_quant_gemv(x, w, ws)
    ref = fused_fp8_quant_gemv.reference(x, w, ws)
    torch.testing.assert_close(out, ref, rtol=3e-2, atol=3e-2)
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
    assert float(cos.item()) >= 0.9999


@pytest.mark.parametrize(
    "cell",
    fused_swiglu_fp8_quant_gemv.CELLS,
    ids=[c.why[:44] for c in fused_swiglu_fp8_quant_gemv.CELLS],
)
def test_swiglu_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(fused_swiglu_fp8_quant_gemv)
    m, n, k = cell.spec["m"], cell.spec["n"], cell.spec["k"]
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    gu = (torch.randn(m, 2 * k, device="cuda", generator=g) * 0.25).to(torch.bfloat16)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.25).to(torch.float8_e4m3fn)
    ws = _rand_scales(n, k, g)
    out = fused_swiglu_fp8_quant_gemv(gu, w, ws)
    ref = fused_swiglu_fp8_quant_gemv.reference(gu, w, ws)
    torch.testing.assert_close(out, ref, rtol=1e-1, atol=1e-1)
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
    assert float(cos.item()) >= 0.9995
