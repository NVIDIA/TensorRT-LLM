# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify Nvfp4FiGemm against its plain-Torch reference."""

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4_fi_gemm import (
    nvfp4_fi_gemm,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="Nvfp4FiGemm requires Blackwell SM100/SM103",
)


@pytest.mark.parametrize("cell", nvfp4_fi_gemm.CELLS, ids=lambda cell: cell.why)
def test_nvfp4_fi_gemm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows = cell.spec["rows"]
    in_features = cell.spec["in_features"]
    out_features = cell.spec["out_features"]
    gen = torch.Generator(device="cuda").manual_seed(505 + rows)
    x = torch.randn((rows, in_features), device="cuda", dtype=torch.bfloat16, generator=gen)
    w_bf16 = torch.randn(
        (out_features, in_features), device="cuda", dtype=torch.bfloat16, generator=gen
    )
    inv_in = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    inv_w = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    alpha = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    packed, scales = fp4_quantize(x, inv_in, 16)
    weight, block_scales = fp4_quantize(w_bf16, inv_w, 16)
    args = (packed, weight, scales, block_scales, alpha, torch.bfloat16)
    certifying(nvfp4_fi_gemm)
    with true_fp32_matmul():
        actual = nvfp4_fi_gemm(*args)
        expected = nvfp4_fi_gemm.reference(*args)
    torch.testing.assert_close(actual, expected, rtol=0.015625, atol=0.015625)


def test_nvfp4_fi_gemm_forwards_enable_pdl(monkeypatch: pytest.MonkeyPatch) -> None:
    import tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4_fi_gemm as mod

    seen: list[bool] = []
    orig_mm = mod._fi_mm_fp4
    if orig_mm is None:
        pytest.skip("flashinfer.gemm.mm_fp4 unavailable")

    def _spy(*args, **kwargs):
        seen.append(bool(kwargs.get("enable_pdl")))
        return orig_mm(*args, **kwargs)

    monkeypatch.setattr(mod, "_fi_mm_fp4", _spy)
    gen = torch.Generator(device="cuda").manual_seed(509)
    x = torch.randn((32, 256), device="cuda", dtype=torch.bfloat16, generator=gen)
    w_bf16 = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16, generator=gen)
    unit = torch.tensor([1.0], device="cuda", dtype=torch.float32)
    packed, scales = fp4_quantize(x, unit, 16)
    weight, block_scales = fp4_quantize(w_bf16, unit, 16)
    nvfp4_fi_gemm(packed, weight, scales, block_scales, unit, torch.bfloat16, enable_pdl=False)
    nvfp4_fi_gemm(packed, weight, scales, block_scales, unit, torch.bfloat16, enable_pdl=True)
    assert seen == [False, True]
