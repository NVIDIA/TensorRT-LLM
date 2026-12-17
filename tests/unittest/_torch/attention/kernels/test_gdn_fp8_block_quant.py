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

"""GDN block quantization rounding, scale layout and consumer-local fallback."""

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode

from tensorrt_llm._torch.kernels.fused_ops.fp8_block_quant import gdn_norm_fp8_block_quant
from tensorrt_llm._torch.modules.linear import (
    Fp8BlockScaleLowMGemmRange,
    FP8BlockScalesLinearMethod,
    Linear,
)
from tensorrt_llm._torch.modules.mamba.gdn_mixer import Qwen3NextGatedDeltaNet
from tensorrt_llm._torch.modules.mamba.layernorm_gated import rms_norm_gated_token_major
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Blackwell block-FP8 contract",
)


def _inputs(rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(42)
    x = torch.randn((rows * 48, 128), dtype=torch.bfloat16, device="cuda")
    z = torch.randn((rows, 16384), dtype=torch.bfloat16, device="cuda")[:, :6144]
    weight = torch.randn((128,), dtype=torch.bfloat16, device="cuda")
    if rows:
        x[:48].zero_()
    return x, z.view(rows, 48, 128), weight


@pytest.mark.parametrize("rows", [0, 769, 1025])
@torch.inference_mode()
def test_gdn_block_quant_matches_native_norm_and_legacy_quant(rows: int) -> None:
    x, z, weight = _inputs(rows)
    quant, scales = gdn_norm_fp8_block_quant(x, z, weight, 1e-6)
    assert quant.shape == (rows, 6144) and quant.dtype == torch.float8_e4m3fn
    assert scales.shape == (rows, 12) and scales.stride() == (1, (rows + 3) // 4 * 4)
    if rows:
        norm = rms_norm_gated_token_major(x, z, weight, 1e-6).view(rows, 6144)
        expected, expected_sf = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(norm, False)
        assert torch.equal(quant.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(scales, expected_sf)


def test_gdn_block_quant_fake_layout() -> None:
    with FakeTensorMode():
        x = torch.empty((769 * 48, 128), device="cuda", dtype=torch.bfloat16)
        z = torch.empty_strided(
            (769, 48, 128), (16384, 128, 1), device="cuda", dtype=torch.bfloat16
        )
        weight = torch.empty((128,), device="cuda", dtype=torch.bfloat16)
        quant, scales = gdn_norm_fp8_block_quant(x, z, weight, 1e-6)
        assert quant.shape == (769, 6144) and quant.dtype == torch.float8_e4m3fn
        assert scales.shape == (769, 12) and scales.stride() == (1, 772)


@torch.inference_mode()
def test_gdn_postprocess_boundary_and_native_fallback() -> None:
    x, z, weight = _inputs(769)
    module = object.__new__(Qwen3NextGatedDeltaNet)
    nn.Module.__init__(module)
    module.mapping = Mapping()
    module.head_v_dim, module.value_dim_per_tp = 128, 6144
    module._out_proj_fp8_per_token = False
    module.norm = nn.Module()
    module.norm.weight = nn.Parameter(weight, requires_grad=False)
    module.norm.eps, module.norm.fp8_scale = 1e-6, None
    projection = object.__new__(Linear)
    nn.Module.__init__(projection)
    projection.quant_method = FP8BlockScalesLinearMethod()
    projection.tp_size, projection.dtype = 1, torch.bfloat16
    projection.disable_deep_gemm = projection.use_cute_dsl_blockscaling_mm = False
    projection._locality_domain_weight_shards = None
    projection.fp8_low_m_gemm = Fp8BlockScaleLowMGemmRange()
    projection.lora = None
    projection.weight = nn.Parameter(
        torch.empty((5120, 6144), device="cuda", dtype=torch.float8_e4m3fn), requires_grad=False
    )
    projection.weight_scale = nn.Parameter(
        torch.empty_strided((5120, 12), (1, 5120), device="cuda", dtype=torch.int32),
        requires_grad=False,
    )
    seen = []

    def consume(value, *, all_reduce_params=None):
        seen.append(all_reduce_params)
        return value

    projection.forward = consume
    module.out_proj = projection
    expected = rms_norm_gated_token_major(x, z, weight, 1e-6).view(769, 6144)
    expected_quant, expected_sf = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(expected, False)
    marker = object()
    actual = module._postprocess_gdn_output(x, z, all_reduce_params=marker)
    assert seen[-1] is marker
    assert isinstance(actual, tuple)
    assert torch.equal(actual[0].view(torch.uint8), expected_quant.view(torch.uint8))
    assert torch.equal(actual[1], expected_sf)
    projection.use_cute_dsl_blockscaling_mm = True
    torch.testing.assert_close(module._postprocess_gdn_output(x, z), expected, atol=0, rtol=0)
    projection.use_cute_dsl_blockscaling_mm = False
    for low_m in (
        Fp8BlockScaleLowMGemmRange(max_m=1024),
        Fp8BlockScaleLowMGemmRange(max_m=0, kernel_max_m=769),
    ):
        projection.fp8_low_m_gemm = low_m
        torch.testing.assert_close(module._postprocess_gdn_output(x, z), expected, atol=0, rtol=0)
    projection.fp8_low_m_gemm = Fp8BlockScaleLowMGemmRange()
    projection.lora = object()
    torch.testing.assert_close(module._postprocess_gdn_output(x, z), expected, atol=0, rtol=0)
    projection.lora = None
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = module._postprocess_gdn_output(x, z)
    assert isinstance(captured, torch.Tensor) and captured.dtype == torch.bfloat16
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, expected, atol=0, rtol=0)
