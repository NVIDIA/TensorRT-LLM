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

"""B300 Gate/Up epilogue values, packed scales, reload and dispatch ownership."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from transformers import Qwen3NextConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models.modeling_qwen3_5 import Qwen35ConfigCompat
from tensorrt_llm._torch.modules.fp8_block_gate_up import Fp8BlockGateUp
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm._torch.modules.linear import (
    Fp8BlockScaleLowMGemmRange,
    FP8BlockScalesLinearMethod,
    Linear,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="B300 Gate/Up specialization",
)


@pytest.fixture(scope="module")
def projection():
    torch.manual_seed(42)
    module = object.__new__(Linear)
    nn.Module.__init__(module)
    module.quant_method = FP8BlockScalesLinearMethod()
    module.tp_size, module.dtype = 1, torch.bfloat16
    module.disable_deep_gemm = module.use_cute_dsl_blockscaling_mm = False
    module._locality_domain_weight_shards = None
    module.lora = module.bias = None
    module._weights_transformed = True
    module.fp8_low_m_gemm = Fp8BlockScaleLowMGemmRange()
    module.weight = nn.Parameter(
        (torch.randn((34816, 5120), device="cuda", dtype=torch.bfloat16) * 0.02).to(
            torch.float8_e4m3fn
        ),
        requires_grad=False,
    )
    exponents = torch.randint(124, 129, (272, 10, 4), device="cuda", dtype=torch.int64)
    packed = (exponents << (torch.arange(4, device="cuda") * 8)).sum(-1).to(torch.int32)
    scale = torch.empty_strided((34816, 10), (1, 34816), device="cuda", dtype=torch.int32)
    scale.copy_(packed.repeat_interleave(128, 0))
    module.weight_scale = nn.Parameter(scale, requires_grad=False)
    return module


def _dequant(quant, scales):
    exponent = scales.contiguous().view(torch.uint8).to(torch.int32)
    scale = torch.exp2(exponent.float() - 127).repeat_interleave(128, -1)
    return quant.float() * scale


class _RecordedDownProjection(nn.Module):
    has_fp8_block_scales = True
    use_cute_dsl_blockscaling_mm = disable_deep_gemm = False

    def forward(self, value, *, all_reduce_params, layer_idx):
        self.received = (all_reduce_params, layer_idx)
        return value


@torch.inference_mode()
def test_native_epilogue_against_gemm_swiglu_block_quant(projection) -> None:
    component = Fp8BlockGateUp()
    component.refresh(projection)
    x = torch.randn((1025, 5120), device="cuda", dtype=torch.bfloat16)
    amplitude = torch.exp2(torch.arange(40, device="cuda").remainder(3).float() - 1)
    x *= amplitude.repeat_interleave(128).to(torch.bfloat16)
    qa, sfa = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(x, False)
    h1 = torch.ops.trtllm.fp8_prequantized_swap_ab_gemm(
        qa, sfa, projection.weight, projection.weight_scale, disable_ue8m0_cast=True
    )
    expected, expected_sf = torch.ops.trtllm.silu_and_mul_fp8_quantize_1x128_packed_ue8m0(
        h1, None, False
    )
    actual, actual_sf = component(projection, x)
    assert actual.shape == (1025, 17408) and actual.dtype == torch.float8_e4m3fn
    assert actual_sf.shape == (1025, 34) and actual_sf.stride() == (1, 1028)
    actual_dequant, expected_dequant = _dequant(actual, actual_sf), _dequant(expected, expected_sf)
    # The two GEMM schedules may round BF16 ties differently before the same
    # BF16 SwiGLU and block quantization. Check both local and aggregate error.
    torch.testing.assert_close(actual_dequant, expected_dequant, rtol=0.15, atol=3e-3)
    relative_rmse = (
        (actual_dequant - expected_dequant).square().mean() / expected_dequant.square().mean()
    ).sqrt()
    assert relative_rmse.item() < 0.01
    mlp = object.__new__(GatedMLP)
    nn.Module.__init__(mlp)
    mlp.split_gate_up = False
    mlp.swiglu_limit = mlp.swiglu_alpha = mlp.swiglu_beta = None
    mlp.activation = F.silu
    mlp.gate_up_proj = projection
    mlp.down_proj = _RecordedDownProjection()
    mlp.layer_idx = 0
    mlp._fp8_block_gate_up = component
    marker = object()
    padded_sfa = torch.zeros((10, 1028), device="cuda", dtype=torch.int32).T
    padded_sfa[:1025].copy_(sfa)
    direct, direct_sf = GatedMLP.forward(
        mlp, (qa, padded_sfa[:1025]), final_all_reduce_params=marker
    )
    assert mlp.down_proj.received == (marker, 0)
    assert torch.equal(direct.view(torch.uint8), actual.view(torch.uint8))
    assert torch.equal(direct_sf, actual_sf)

    # A slice with unit stride can be contiguous without satisfying TMA alignment.
    storage = torch.empty(qa.numel() + 1, device=qa.device, dtype=qa.dtype)
    offset_qa = storage[1:].view_as(qa)
    offset_qa.copy_(qa)
    assert offset_qa.is_contiguous() and offset_qa.data_ptr() % 16 == 1
    offset_out, offset_sf = torch.ops.trtllm.fp8_block_gate_up_swiglu(
        offset_qa, padded_sfa[:1025], component.weight, component.scales
    )
    assert torch.equal(offset_out.view(torch.uint8), direct.view(torch.uint8))
    assert torch.equal(offset_sf, direct_sf)


def test_native_epilogue_fake_layout() -> None:
    text = Qwen35ConfigCompat.normalize(
        {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "vision_config": {},
            "text_config": {
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "use_fp8_block_gate_up": True,
            },
        }
    )
    config = ModelConfig(
        pretrained_config=Qwen3NextConfig(**text), skip_create_weights_in_init=True
    )
    enabled = GatedMLP(
        hidden_size=32, intermediate_size=64, bias=False, dtype=torch.bfloat16, config=config
    )
    assert enabled._fp8_block_gate_up is not None
    config.pretrained_config.update({"use_fp8_block_gate_up": False})
    disabled = GatedMLP(
        hidden_size=32, intermediate_size=64, bias=False, dtype=torch.bfloat16, config=config
    )
    assert disabled._fp8_block_gate_up is None
    config.pretrained_config.update({"use_fp8_block_gate_up": "true"})
    with pytest.raises(ValueError, match="must be a bool"):
        GatedMLP(
            hidden_size=32, intermediate_size=64, bias=False, dtype=torch.bfloat16, config=config
        )
    with FakeTensorMode():
        qa = torch.empty((1025, 5120), device="cuda", dtype=torch.float8_e4m3fn)
        sfa = torch.empty_strided((1025, 10), (1, 1028), device="cuda", dtype=torch.int32)
        weight = torch.empty((34816, 5120), device="cuda", dtype=torch.float8_e4m3fn)
        sfw = torch.empty_strided((34816, 10), (1, 34816), device="cuda", dtype=torch.int32)
        quant, scales = torch.ops.trtllm.fp8_block_gate_up_swiglu(qa, sfa, weight, sfw)
        assert quant.shape == (1025, 17408) and quant.dtype == qa.dtype
        assert scales.shape == (1025, 34) and scales.stride() == (1, 1028)


@torch.inference_mode()
def test_layout_refresh_and_model_reload_hooks(projection) -> None:
    mlp = object.__new__(GatedMLP)
    nn.Module.__init__(mlp)
    mlp.split_gate_up = False
    mlp.gate_up_proj = projection
    mlp._fp8_block_gate_up = component = Fp8BlockGateUp()
    mlp.activation = F.silu
    mlp.swiglu_alpha = mlp.swiglu_beta = None
    mlp.down_proj = _RecordedDownProjection()
    mlp.swiglu_limit = 7.0
    mlp.post_load_weights()
    assert component.weight is None
    mlp.swiglu_limit = None
    mlp.down_proj.has_fp8_block_scales = False
    mlp.post_load_weights()
    assert component.weight is None
    mlp.down_proj.has_fp8_block_scales = True
    mlp.post_load_weights()
    assert component.weight is not None
    assert not component.state_dict()
    source_pointer = projection.weight.data_ptr()
    projection.weight.view(torch.uint8).bitwise_xor_(128)
    projection.weight_scale.bitwise_xor_(1)
    GatedMLP.cache_derived_state(mlp)
    assert projection.weight.data_ptr() == source_pointer
    first = torch.arange(17408, device="cuda").reshape(-1, 128)
    permutation = torch.cat((first, first + 17408), 1).flatten()
    assert torch.equal(
        component.weight.view(torch.uint8), projection.weight.view(torch.uint8)[permutation]
    )
    assert torch.equal(component.scales, projection.weight_scale[permutation])
    x = torch.zeros((1025, 5120), device="cuda", dtype=torch.bfloat16)
    assert component(projection, x[:1023]) is None
    projection.use_cute_dsl_blockscaling_mm = True
    assert component(projection, x) is None
    projection.use_cute_dsl_blockscaling_mm = False
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        declined = component(projection, x)
    assert declined is None
    graph.replay()
    GatedMLP.pre_reload_weights(mlp)
    assert component.weight is None and component.scales is None
    assert component(projection, x) is None
    GatedMLP.post_load_weights(mlp)
    assert component.weight is not None
