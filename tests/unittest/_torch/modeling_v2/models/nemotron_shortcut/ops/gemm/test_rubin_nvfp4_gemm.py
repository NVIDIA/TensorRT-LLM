# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference tests for RubinNvfp4Gemm across its certified CELLS."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels import rubin_tcgen05
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.gemm import (
    nvfp4_preq_relu2_quant as fused,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4_preq_relu2_quant_gemm import (
    nvfp4_preq_relu2_quant_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.rubin_nvfp4_gemm import (
    rubin_nvfp4_gemm,
)


@pytest.mark.cpu_only
def test_disabled_cute_preserves_cudnn_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the backend that receives the call, including capture before and after warmup."""
    fi = Mock(spec=["mm_fp4"])
    monkeypatch.setattr(rubin_tcgen05, "_flashinfer", fi)
    local = Mock()
    monkeypatch.setattr(rubin_tcgen05, "_nvfp4_local_leaf", local)
    monkeypatch.setattr(rubin_tcgen05, "_RUBIN_CUTE_DSL_FP4", False)
    monkeypatch.setattr(rubin_tcgen05, "_RUBIN_CUDNN_FP4", True)
    monkeypatch.setattr(rubin_tcgen05, "_RUBIN_CUDNN_FP4_MIN_M", 24)
    monkeypatch.setattr(rubin_tcgen05, "_RUBIN_CUDNN_EAGER", False)
    monkeypatch.setattr(rubin_tcgen05, "_CUDNN_FP4_WARMED", set())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    capturing = True
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    packed = torch.empty((32, 128), dtype=torch.uint8)
    weight = torch.empty((128, 128), dtype=torch.uint8)
    sf = torch.empty((128, 16), dtype=torch.uint8)
    inputs = [packed, weight, sf, sf, torch.ones(1)]
    runners, _ = rubin_tcgen05._get_sm107_nvfp4_mm_tuning()
    by_name = {runner.unique_id()[-1]: runner for runner in runners}
    assert not by_name["cute-dsl"].get_valid_tactics(inputs, None)
    cudnn = by_name["cudnn"]
    assert cudnn.get_valid_tactics(inputs, None)
    assert cudnn(inputs, tactic=0) is local.return_value
    assert by_name["cute-dsl"](inputs, tactic=-1) is local.return_value
    fi.mm_fp4.assert_not_called()
    for capturing, preparing in ((False, True), (False, False), (True, False)):
        cudnn(inputs, tactic=0, do_preparation=preparing)
        assert fi.mm_fp4.call_args.kwargs["backend"] == "cudnn"
        fi.mm_fp4.reset_mock()
    capturing = False
    monkeypatch.setattr(rubin_tcgen05, "_RUBIN_CUTE_DSL_FP4", True)
    cudnn(inputs, tactic=0)
    assert fi.mm_fp4.call_args.kwargs["backend"] == "cute-dsl"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", rubin_nvfp4_gemm.CELLS, ids=lambda c: c.why)
def test_rubin_nvfp4_gemm_matches_reference(cell) -> None:
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("SM107 required")
    spec = cell.spec
    rows, k, n = spec["rows"], spec["in_features"], spec["out_features"]
    torch.manual_seed(0)
    dev = torch.device("cuda")
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=dev) * 0.5
    w_bf16 = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.25
    inv_s = torch.tensor([1.0], dtype=torch.float32, device=dev)
    alpha = torch.tensor([1.0], dtype=torch.float32, device=dev)
    packed, scales = fp4_quantize(x, inv_s, 16)
    w_q, w_sf = fp4_quantize(w_bf16, inv_s, 16)
    rubin_nvfp4_gemm.is_valid(packed, w_q, scales, w_sf, alpha, torch.bfloat16)
    got = rubin_nvfp4_gemm(packed, w_q, scales, w_sf, alpha, torch.bfloat16)
    ref = rubin_nvfp4_gemm.reference(packed, w_q, scales, w_sf, alpha, torch.bfloat16)
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cell", nvfp4_preq_relu2_quant_gemm.CELLS, ids=lambda c: c.why)
def test_nvfp4_preq_relu2_quant_gemm_matches_reference(
    cell, monkeypatch: pytest.MonkeyPatch
) -> None:
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("SM107 required")
    spec = cell.spec
    rows, in_f, out_f, clamp = (
        spec["rows"],
        spec["in_features"],
        spec["out_features"],
        spec["clamp"],
    )
    g = torch.Generator(device="cuda").manual_seed(2026 + rows)
    x = torch.randn((rows, in_f), generator=g, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn((out_f, in_f), generator=g, device="cuda", dtype=torch.bfloat16) * 0.25
    inv_in = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    inv_out = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    alpha = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    x_q, x_sf = fp4_quantize(x, inv_in, 16)
    w_q, w_sf = fp4_quantize(w, inv_in, 16)
    op = nvfp4_preq_relu2_quant_gemm
    args = x_q, x_sf, w_q, w_sf, alpha, inv_out
    assert op.is_valid(*args, clamp, tuned=False) is None
    got = op(*args, clamp, tuned=False)
    assert got is not None
    ref = op.reference(*args, clamp)
    assert got[0].shape == ref[0].shape and got[1].shape == ref[1].shape
    if rows == 1:
        # A positive clamp can fail the BF16 probe. Do not depend on a specific GPU's tanh.
        monkeypatch.setattr(fused, "_relu2_exact", lambda value, device: value != 3.5)
        for tuned in (False, True):
            for rejected in (-1.0, float("inf"), 3.5):
                with pytest.raises(AssertionError, match="clamp"):
                    op.is_valid(*args, rejected, tuned=tuned)
                assert op(*args, rejected, tuned=tuned) is None
            empty = (x_q[:0], x_sf[:0], *args[2:])
            op.is_valid(*empty, clamp, tuned=tuned)
            data, scales = op(*empty, clamp, tuned=tuned)
            assert data.shape == (0, out_f // 2) and scales.numel() == 0
