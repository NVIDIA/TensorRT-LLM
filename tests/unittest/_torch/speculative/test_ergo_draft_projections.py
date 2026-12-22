# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Check the Ergo draft projection hooks with CPU tensors and stub kernel launches."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modules.linear import Linear, UnquantizedLinearMethod
from tensorrt_llm._torch.modules.low_m_gemm import prepare_low_m_gemm
from tensorrt_llm._torch.speculative.ergo_draft_projections import _Projection, bind_projections

pytestmark = pytest.mark.cpu_only


def test_draft_projection_dispatch(monkeypatch):
    """Only a capture of the required geometry can replace a bias-free linear operation."""
    x = torch.arange(128, dtype=torch.bfloat16).view(8, 16)
    weight = torch.eye(16, dtype=x.dtype)[:4]
    calls = []

    def kernel(a, b):
        calls.append((a.shape, b.stride()))
        return a @ b

    hook = _Projection(8, tuple(weight.shape), x.device, kernel)
    module = _linear(4, 16)
    module.weight = weight
    module.use_cute_dsl_bf16_gemm = False
    module._low_m_gemm_dispatcher = hook
    prepare_low_m_gemm(module, force=True)
    assert module._low_m_gemm_dispatcher is hook
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert not hook.takes_rows(None, 8)
    torch.testing.assert_close(hook(x, weight, None), F.linear(x, weight))
    assert hook.apply(None, x, weight, None, force_active=True) is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    bias = torch.ones(4, dtype=x.dtype)
    torch.testing.assert_close(hook(x, weight, bias), F.linear(x, weight, bias))
    assert hook.apply(None, x.float(), weight, None) is None
    assert hook.apply(None, x, weight.float(), None) is None
    assert hook.apply(None, x[:7], weight, None) is None
    assert hook.apply(None, x, weight[:3], None) is None
    assert hook.apply(None, x.t().contiguous().t(), weight, None) is None
    assert hook.apply(None, x, weight.t().contiguous().t(), None) is None
    assert not calls
    assert hook.takes_rows(None, 8)
    torch.testing.assert_close(hook(x, weight, None), F.linear(x, weight))
    batched = x.unsqueeze(0)
    torch.testing.assert_close(
        module.quant_method.apply(module, batched, None), F.linear(batched, weight)
    )
    assert calls == [((8, 16), (1, 16))] * 2


def _linear(out_features, in_features):
    layer = object.__new__(Linear)
    torch.nn.Module.__init__(layer)
    layer.weight = torch.empty(out_features, in_features, dtype=torch.bfloat16, device="meta")
    layer.bias = None
    layer.use_custom_cublas_mm = False
    layer.quant_method = UnquantizedLinearMethod()
    return layer


def _layer():
    return SimpleNamespace(
        self_attn=SimpleNamespace(qkv_proj=_linear(768, 8192), o_proj=_linear(8192, 512)),
        mlp=SimpleNamespace(gate_up_proj=_linear(4096, 8192), down_proj=_linear(8192, 2048)),
    )


def test_bind_eligible_ergo_projections(monkeypatch):
    """Check both cluster tactics, the default BF16 kernel and existing dispatcher ownership."""
    calls = []

    def split(x, weight, bias, out, pdl, tactic):
        assert bias is None and out.shape == (x.shape[0], weight.shape[1])
        calls.append((tactic, pdl))
        return out

    def small(x, weight, pdl, backend):
        calls.append((backend, pdl))
        return x.new_empty((x.shape[0], weight.shape[1]))

    monkeypatch.setitem(sys.modules, "flashinfer.gemm", SimpleNamespace(mm_bf16=small))
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk",
        SimpleNamespace(SplitKTactic=lambda *args: args, run_splitk_dense=split),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    layers = [_layer() for _ in range(5)]
    mapping = SimpleNamespace(tp_size=8, enable_attention_dp=False)
    draft = SimpleNamespace(
        model_config=SimpleNamespace(mapping=mapping),
        config=SimpleNamespace(hidden_size=8192, intermediate_size=32768),
        model=SimpleNamespace(layers=layers),
        block_size=8,
        shift_label=True,
        fc=SimpleNamespace(weight=SimpleNamespace(device=torch.device("cuda:0"))),
    )
    assert bind_projections(draft, enable_pdl=True) is None
    mapping.tp_size = 16
    mapping.enable_attention_dp = True
    assert bind_projections(draft, enable_pdl=True) is None
    mapping.enable_attention_dp = False
    other = object()
    layers[1].self_attn.qkv_proj._low_m_gemm_dispatcher = other
    layers[1].self_attn.o_proj.use_custom_cublas_mm = True
    layers[1].mlp.down_proj.bias = torch.empty(8192, device="meta")
    layers[1].mlp.gate_up_proj.quant_method = None
    context = bind_projections(draft, enable_pdl=False)
    assert context is not None and context.rows == 9 and context.shape == (1280, 8192)
    assert layers[1].self_attn.qkv_proj._low_m_gemm_dispatcher is other
    for module in (layers[1].self_attn.o_proj, layers[1].mlp.gate_up_proj, layers[1].mlp.down_proj):
        assert getattr(module, "_low_m_gemm_dispatcher", None) is None
    for layer in (layers[0], *layers[2:]):
        projections = (
            layer.self_attn.qkv_proj,
            layer.self_attn.o_proj,
            layer.mlp.gate_up_proj,
            layer.mlp.down_proj,
        )
        for module in projections:
            hook = module._low_m_gemm_dispatcher
            assert hook.rows == 8 and hook.shape == tuple(module.weight.shape)
            hook.kernel(module.weight.new_empty((8, hook.shape[1])), module.weight.t())
    context.kernel(torch.empty(9, 8192, device="meta"), torch.empty(8192, 1280, device="meta"))
    assert calls == ([((64, 8, 4, 11), False)] + [("cute-dsl", False)] * 3) * 4 + [
        ((64, 16, 4, 10), False)
    ]

    logger = Mock()
    monkeypatch.setitem(sys.modules, "tensorrt_llm.logger", SimpleNamespace(logger=logger))
    monkeypatch.setitem(sys.modules, "flashinfer.gemm", SimpleNamespace())
    assert bind_projections(draft, enable_pdl=True) is None
    logger.warning_once.assert_called_once()
