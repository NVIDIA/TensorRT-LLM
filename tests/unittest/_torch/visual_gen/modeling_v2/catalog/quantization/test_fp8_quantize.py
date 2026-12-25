# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.quantization import fp8_quantize
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.quantization.fp8_quantize import (
    native_fp8_per_tensor_quantize,
    native_static_fp8_per_tensor_quantize,
    quantize_e4m3_per_tensor,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA FP8 quantization"
)


@pytest.mark.parametrize("cell", native_fp8_per_tensor_quantize.CELLS, ids=lambda cell: cell.why)
def test_dynamic_fp8(cell):
    x = torch.arange(1, 193, device="cuda", dtype=torch.bfloat16).reshape(cell.spec["shape"])
    native = native_fp8_per_tensor_quantize(x)
    expected = native_fp8_per_tensor_quantize.reference(x)
    assert torch.equal(native[0].view(torch.uint8), expected[0].view(torch.uint8))
    torch.testing.assert_close(native[1], expected[1], rtol=0, atol=0)


@pytest.mark.parametrize("tactic", ["trtllm", "te"])
@pytest.mark.parametrize("cell", quantize_e4m3_per_tensor.CELLS, ids=lambda cell: cell.why)
def test_tuned_fp8(cell, tactic, monkeypatch):
    x = torch.arange(1, 193, device="cuda", dtype=torch.bfloat16).reshape(cell.spec["shape"])
    te = None
    if tactic == "te":
        quantizer = fp8_quantize._te_quantizer()
        if quantizer is None:
            pytest.skip("requires Transformer Engine current-scaling quantization")
        te = Mock(wraps=quantizer)
        monkeypatch.setattr(fp8_quantize, "_te_quantizer", lambda: te)
    monkeypatch.setattr(
        AutoTuner.get(),
        "choose_one",
        lambda op, runners, config, inputs: (runners[0], tactic),
    )
    actual, scale = quantize_e4m3_per_tensor(x)
    assert scale.dtype == torch.float32
    if te is not None:
        te.quantize.assert_called_once()
    reference_codes, reference_scale = quantize_e4m3_per_tensor.reference(x)
    assert reference_scale.dtype == torch.float32
    torch.testing.assert_close(
        actual.float() * scale, reference_codes.float() * reference_scale, rtol=0.13, atol=0.02
    )
    matched, matched_scale = torch.ops.trtllm.quantize_e4m3_per_tensor(x)
    assert matched_scale.dtype == torch.float32
    assert torch.equal(actual.view(torch.uint8), matched.view(torch.uint8))
    torch.testing.assert_close(scale, matched_scale, rtol=0, atol=0)


@pytest.mark.parametrize("tactic", ["trtllm", "te"])
def test_tuned_fp8_preserves_scale_between_bf16_values(
    tactic: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both tactics return an FP32 descale consistent with the FP8 codes they produced."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from tensorrt_llm._torch.visual_gen.attention.backends import cudnn as v1_cudnn
    from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl import fmha as v1_fmha
    from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.attention import (
        _cudnn_sdpa,
        _cute_fmha_launcher,
    )

    # 450 is exact in BF16; 450 / 448 = 1.0044643 lies strictly between BF16 1.0 and 1.0078125.
    x = torch.full((1, 4, 2, 16), 450.0, device="cuda", dtype=torch.bfloat16)
    x[0, 0, 0, 0] = -225.0
    expected_te_scale: torch.Tensor | None = None
    if tactic == "te":
        quantizer = fp8_quantize._te_quantizer()
        if quantizer is None:
            pytest.skip("requires Transformer Engine current-scaling quantization")
        expected_te_scale = quantizer.quantize(x)._scale_inv.to(torch.float32).reshape(1, 1, 1, 1)
    monkeypatch.setattr(
        AutoTuner.get(),
        "choose_one",
        lambda op, runners, config, inputs: (runners[0], tactic),
    )

    v2_codes, v2_scale = quantize_e4m3_per_tensor(x)
    shared_codes, shared_scale = torch.ops.trtllm.quantize_e4m3_per_tensor(x)
    assert v2_scale.dtype == shared_scale.dtype == torch.float32
    assert torch.equal(v2_codes.view(torch.uint8), shared_codes.view(torch.uint8))
    torch.testing.assert_close(v2_scale, shared_scale, rtol=0, atol=0)
    if tactic == "te":
        assert expected_te_scale is not None
        torch.testing.assert_close(v2_scale, expected_te_scale, rtol=0, atol=0)
        assert not torch.equal(v2_scale, v2_scale.to(torch.bfloat16).float())
        torch.testing.assert_close(v2_codes.float() * v2_scale, x.float(), rtol=1e-2, atol=1e-2)
    else:
        _, native_scale = native_fp8_per_tensor_quantize(x)
        torch.testing.assert_close(v2_scale, native_scale.to(torch.float32), rtol=0, atol=0)

    # Fake implementations report the same FP32 scale dtype for torch.compile.
    with FakeTensorMode():
        fake_x = torch.empty((1, 4, 2, 16), device="cuda", dtype=torch.bfloat16)
        _, fake_v2_scale = quantize_e4m3_per_tensor(fake_x)
        _, fake_shared_scale = torch.ops.trtllm.quantize_e4m3_per_tensor(fake_x)
        assert fake_v2_scale.dtype == fake_shared_scale.dtype == torch.float32

    # Downstream V2 and shared attention consumers receive the exact FP32 scale.
    _, v2_cudnn_scale = _cudnn_sdpa._quantize_fp8(x)
    _, v2_cute_scale, _ = _cute_fmha_launcher._quantize_fp8(x)
    _, v1_cudnn_scale = v1_cudnn._quantize_fp8(x)
    _, v1_cute_scale, _ = v1_fmha._quantize_fp8(x)
    for consumer_scale in (v2_cudnn_scale, v2_cute_scale, v1_cudnn_scale, v1_cute_scale):
        assert isinstance(consumer_scale, torch.Tensor)
        assert consumer_scale.dtype == torch.float32
        torch.testing.assert_close(consumer_scale.reshape_as(v2_scale), v2_scale, rtol=0, atol=0)


def test_te_tactic_keeps_fp32_scale_inv_without_bf16_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both shared and V2 TE tactics preserve FP32 _scale_inv instead of casting to BF16."""
    from types import SimpleNamespace

    from tensorrt_llm._torch.custom_ops import torch_custom_ops

    x = torch.full((1, 4, 2, 16), 450.0, device="cuda", dtype=torch.bfloat16)
    exact_scale = torch.tensor(450.0 / 448.0, device="cuda", dtype=torch.float32)
    assert not torch.equal(exact_scale, exact_scale.to(torch.bfloat16).float())
    fake_data = torch.zeros(x.shape, device="cuda", dtype=torch.uint8)
    stub = SimpleNamespace(
        quantize=lambda tensor: SimpleNamespace(_data=fake_data, _scale_inv=exact_scale)
    )
    monkeypatch.setattr(fp8_quantize, "_te_quantizer", lambda: stub)
    monkeypatch.setattr(torch_custom_ops.QuantizeE4M3PerTensorRunner, "_te_available", True)
    monkeypatch.setattr(torch_custom_ops.QuantizeE4M3PerTensorRunner, "_te_quantizer", stub)
    monkeypatch.setattr(
        AutoTuner.get(),
        "choose_one",
        lambda op, runners, config, inputs: (runners[0], "te"),
    )

    _, v2_scale = quantize_e4m3_per_tensor(x)
    _, shared_scale = torch.ops.trtllm.quantize_e4m3_per_tensor(x)
    for scale in (v2_scale, shared_scale):
        assert scale.dtype == torch.float32
        assert scale.shape == (1, 1, 1, 1)
        torch.testing.assert_close(scale, exact_scale.reshape(1, 1, 1, 1), rtol=0, atol=0)


@pytest.mark.parametrize(
    "cell", native_static_fp8_per_tensor_quantize.CELLS, ids=lambda cell: cell.why
)
def test_static_fp8(cell):
    x = torch.arange(-48, 48, device="cuda", dtype=torch.bfloat16).reshape(cell.spec["shape"])
    scale = torch.tensor(0.0625, device="cuda")
    expected = native_static_fp8_per_tensor_quantize.reference(x, scale)
    actual = native_static_fp8_per_tensor_quantize(x, scale)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
