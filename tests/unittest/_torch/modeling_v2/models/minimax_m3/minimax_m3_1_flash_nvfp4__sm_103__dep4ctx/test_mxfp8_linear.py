# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep4ctx target's MXFP8 linear method (mxfp8_linear.py).

CPU: the offered-input hand-off, the method install and the small-M tuning rows. GPU (sm_100 family with the MXFP8
GEMM op): the method's outputs against main's MXFP8LinearMethod, with and without an offered input, at a row count
on the native GEMM and one on cuBLASLt.
"""

import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.modules.linear import MXFP8LinearMethod

_REPO = Path(__file__).resolve().parents[7]
_TARGET = (
    _REPO
    / "tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx"
)


def _load():
    """mxfp8_linear.py by path, so the CPU tests do not load the target's native library."""
    spec = importlib.util.spec_from_file_location(
        "_dep4ctx_mxfp8_linear", _TARGET / "mxfp8_linear.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mxfp8_linear = _load()


class _Holder(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.quant_method = method


def _bare_method(cls):
    """A method object without running its constructor (no device query)."""
    return object.__new__(cls)


@pytest.mark.cpu_only
def test_offer_is_taken_only_by_the_same_tensor():
    method_cls = mxfp8_linear.Dep4ctxMXFP8LinearMethod
    module = nn.Module()
    x = torch.zeros(4, 64)
    xq = torch.zeros(4, 64, dtype=torch.uint8)
    xsf = torch.zeros(16, dtype=torch.uint8)
    method_cls.offer_quantized_input(module, x, xq, xsf)
    taken = method_cls._take_offered_input(module, x)
    assert taken is not None and taken[0].shape == (4, 64) and taken[1] is xsf
    # Single use.
    assert method_cls._take_offered_input(module, x) is None
    # Another tensor (a copy, a view) quantizes itself.
    method_cls.offer_quantized_input(module, x, xq, xsf)
    assert method_cls._take_offered_input(module, x.clone()) is None
    method_cls.offer_quantized_input(module, x, xq, xsf)
    method_cls.withdraw_quantized_input(module)
    assert method_cls._take_offered_input(module, x) is None


@pytest.mark.cpu_only
def test_install_switches_only_main_mxfp8_methods():
    model = nn.Module()
    model.a = _Holder(_bare_method(MXFP8LinearMethod))
    model.b = _Holder(_bare_method(MXFP8LinearMethod))
    model.c = _Holder(None)
    assert mxfp8_linear.install(model) == 2
    assert type(model.a.quant_method) is mxfp8_linear.Dep4ctxMXFP8LinearMethod
    assert isinstance(model.b.quant_method, MXFP8LinearMethod)
    # Idempotent: the target method is not main's class any more.
    assert mxfp8_linear.install(model) == 0


@pytest.mark.cpu_only
def test_small_m_rows_follow_max_num_tokens():
    assert mxfp8_linear.small_m_rows(16384) == (256, 512, 1024, 2048)
    assert mxfp8_linear.small_m_rows(1024) == (256, 512, 1024)
    assert mxfp8_linear.small_m_rows(100) == ()


def _sm100_family_with_mxfp8() -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 10
        and hasattr(torch.ops.trtllm, "mxfp8_mxfp8_gemm")
    )


@pytest.mark.skipif(
    not _sm100_family_with_mxfp8(), reason="needs an sm_100 family GPU with the MXFP8 GEMM"
)
@pytest.mark.parametrize("rows", [256, 1024])
@pytest.mark.parametrize("offer", [False, True])
def test_matches_main_method(rows, offer):
    from tensorrt_llm._torch.modules.linear import Linear
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    n, k = 512, 1024
    linear = Linear(
        k, n, bias=False, dtype=torch.bfloat16, quant_config=QuantConfig(quant_algo=QuantAlgo.MXFP8)
    ).cuda()
    if (
        not isinstance(linear.quant_method, MXFP8LinearMethod)
        or not linear.quant_method.use_cutlass
    ):
        pytest.skip("the MXFP8 linear method is not on its CUTLASS path here")
    gen = torch.Generator(device="cuda").manual_seed(0)
    w = torch.randn(n, k, device="cuda", generator=gen).to(torch.bfloat16)
    wq, wsf = torch.ops.trtllm.mxfp8_quantize(w, True)
    linear.weight.data.copy_(wq.view(n, k))
    linear.weight_scale.data.copy_(wsf.view(-1)[: linear.weight_scale.numel()])
    x = torch.randn(rows, k, device="cuda", generator=gen).to(torch.bfloat16)
    ref = linear.quant_method.apply(linear, x, None)
    linear.quant_method.__class__ = mxfp8_linear.Dep4ctxMXFP8LinearMethod
    if offer:
        xq, xsf = torch.ops.trtllm.mxfp8_quantize(x, True)
        mxfp8_linear.Dep4ctxMXFP8LinearMethod.offer_quantized_input(linear, x, xq, xsf)
    out = linear.quant_method.apply(linear, x, None)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
