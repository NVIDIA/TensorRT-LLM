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

"""Gate/block quantization values, layout and projection-boundary fallback."""

from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.attention.kernels.fused_qk_norm_rope_gate import fused_sigmoid_mul_inplace
from tensorrt_llm._torch.kernels.fused_ops.fp8_block_quant import sigmoid_mul_fp8_block_quant
from tensorrt_llm._torch.models.modeling_qwen3_next import Qwen3NextAttention
from tensorrt_llm._torch.modules.linear import (
    Fp8BlockScaleLowMGemmRange,
    FP8BlockScalesLinearMethod,
    Linear,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Blackwell block-FP8 contract",
)


@pytest.mark.parametrize("rows", [0, 7, 1025])
@torch.inference_mode()
def test_gate_block_quant_matches_separate_gate_and_legacy_quant(rows: int) -> None:
    torch.manual_seed(42)
    strided = rows == 7
    x = torch.randn(rows, 6144 + (8 if strided else 0), device="cuda", dtype=torch.bfloat16)[
        :, :6144
    ]
    gate = torch.randn(rows, 24, 512 if strided else 256, device="cuda", dtype=torch.bfloat16)[
        :, :, :256
    ]
    if rows:
        x[0].zero_()
    before = x.clone()
    quant, scales = sigmoid_mul_fp8_block_quant(x, gate)
    assert scales.shape == (rows, 12)
    assert scales.stride() == (1, (rows + 3) // 4 * 4)
    if rows:
        gated = x.clone()
        fused_sigmoid_mul_inplace(gated, gate)
        expected, expected_scales = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(gated, False)
        assert torch.equal(quant.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(scales, expected_scales)
    else:
        assert quant.shape == (0, 6144) and quant.dtype == torch.float8_e4m3fn
    assert torch.equal(x, before)


def test_gate_block_quant_fake_layout() -> None:
    with FakeTensorMode():
        x = torch.empty((7, 6144), dtype=torch.bfloat16, device="cuda")
        gate = torch.empty((7, 24, 256), dtype=torch.bfloat16, device="cuda")
        quant, scale = sigmoid_mul_fp8_block_quant(x, gate)
        assert quant.shape == x.shape and quant.dtype == torch.float8_e4m3fn
        assert scale.shape == (7, 12) and scale.stride() == (1, 8)


def _attention(x: torch.Tensor) -> Qwen3NextAttention:
    module = object.__new__(Qwen3NextAttention)
    nn.Module.__init__(module)
    module.mapping = Mapping()
    module.num_heads, module.num_key_value_heads, module.head_dim = 24, 4, 256
    module._fuse_qk_norm_rope_gate = True
    module.use_gqa_decode_fmha = False
    module.fp8_output_gate = False
    module.sparse_attn_hooks = None
    module.expert_prefetch = None
    projection = object.__new__(Linear)
    nn.Module.__init__(projection)
    projection.quant_method = FP8BlockScalesLinearMethod()
    projection.tp_size, projection.dtype = 1, torch.bfloat16
    projection.disable_deep_gemm = projection.use_cute_dsl_blockscaling_mm = False
    projection._locality_domain_weight_shards = None
    projection.fp8_low_m_gemm = Fp8BlockScaleLowMGemmRange()
    projection.weight = nn.Parameter(
        torch.zeros((128, 6144), device="cuda", dtype=torch.float8_e4m3fn), requires_grad=False
    )
    projection.weight_scale = nn.Parameter(
        torch.empty_strided((128, 12), (1, 128), device="cuda", dtype=torch.int32).zero_(),
        requires_grad=False,
    )
    module.o_proj = projection
    module._use_custom_inplace_op = lambda _: False
    module._attn_impl = lambda *args, **kwargs: (x.clone(), None)
    return module


def _forward(
    module: Qwen3NextAttention,
    x: torch.Tensor,
    gate: torch.Tensor,
    *,
    has_lora: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    return module.forward_impl(
        x,
        None,
        None,
        None,
        PredefinedAttentionMask.CAUSAL,
        None,
        None,
        None,
        has_lora=has_lora,
        output_gate=gate,
    )


@torch.inference_mode()
def test_projection_boundary_preserves_fusion_and_lora_backend_lowm_fallback() -> None:
    x = torch.randn((1025, 6144), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((1025, 24, 256), device="cuda", dtype=torch.bfloat16)
    module = _attention(x)
    expected = x.clone()
    fused_sigmoid_mul_inplace(expected, gate)
    expected_quant, expected_sf = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(expected, False)
    actual = _forward(module, x, gate)
    assert isinstance(actual, tuple)
    assert torch.equal(actual[0].view(torch.uint8), expected_quant.view(torch.uint8))
    assert torch.equal(actual[1], expected_sf)
    torch.testing.assert_close(_forward(module, x, gate, has_lora=True), expected, atol=0, rtol=0)
    module.o_proj.use_cute_dsl_blockscaling_mm = True
    torch.testing.assert_close(_forward(module, x, gate), expected, atol=0, rtol=0)
    module.o_proj.use_cute_dsl_blockscaling_mm = False
    module.o_proj.fp8_low_m_gemm = Fp8BlockScaleLowMGemmRange(max_m=2048)
    torch.testing.assert_close(_forward(module, x, gate), expected, atol=0, rtol=0)


@torch.inference_mode()
def test_attention_forward_passes_block_quant_to_output_projection() -> None:
    x = torch.randn((1025, 6144), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((1025, 24, 256), device="cuda", dtype=torch.bfloat16)
    module = _attention(x)
    module.layer_idx = 0
    module.mapping_o = module.mapping
    module.rope_fusion = True
    module.qkv_proj = nn.Identity()
    module.preprocess_qkv = Mock(return_value=(x, None, None, gate, None))
    module.convert_qkv = Mock(return_value=(x, None, None))
    project = Mock(return_value=x)
    module.o_proj.forward = project

    assert module(None, x, None) is x
    project.assert_called_once()
    (value,) = project.call_args.args
    assert isinstance(value, tuple)
    quant, scales = value
    assert quant.dtype == torch.float8_e4m3fn and scales.dtype == torch.int32
    expected, expected_sf = sigmoid_mul_fp8_block_quant(x, gate)
    assert torch.equal(quant.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(scales, expected_sf)


@torch.inference_mode()
def test_projection_boundary_cuda_graph_keeps_native_gate() -> None:
    x = torch.randn((1025, 6144), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((1025, 24, 256), device="cuda", dtype=torch.bfloat16)
    module = _attention(x)
    expected = _forward(module, x, gate, has_lora=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _forward(module, x, gate)
    assert isinstance(captured, torch.Tensor) and captured.dtype == torch.bfloat16
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, expected, atol=0, rtol=0)
