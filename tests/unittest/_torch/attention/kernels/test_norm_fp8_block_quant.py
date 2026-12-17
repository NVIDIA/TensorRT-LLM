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

"""Residual norm values and direct packed-FP8 delivery to the dense MLP."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode

from tensorrt_llm._torch.kernels.fused_ops.fp8_block_quant import (
    gemma_residual_norm_fp8_block_quant,
)
from tensorrt_llm._torch.models.modeling_qwen3_next import (
    Qwen3NextLinearDecoderLayer,
    Qwen3NextMTP,
    _DenseMlpAdapter,
    _Qwen3NextDecoderLayerBase,
)
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm._torch.modules.linear import (
    Fp8BlockScaleLowMGemmRange,
    FP8BlockScalesLinearMethod,
    Linear,
)
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Blackwell block-FP8 contract",
)


@pytest.mark.parametrize("rows", [0, 1025])
@torch.inference_mode()
def test_residual_norm_rounding_and_packed_quant(rows: int) -> None:
    torch.manual_seed(42)
    x = torch.randn((rows, 5120), device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    norm = RMSNorm(hidden_size=5120, eps=1e-6, device="cuda", dtype=torch.bfloat16, use_gemma=True)
    norm.weight.copy_(torch.randn_like(norm.weight) * 0.1)
    x_ref, residual_ref = x.clone(), residual.clone()
    if rows:
        x[0].zero_()
        residual[0].zero_()
        x_ref[0].zero_()
        residual_ref[0].zero_()
        x_ref, residual_ref = norm(x_ref, residual_ref)
    quant, scales = gemma_residual_norm_fp8_block_quant(x, residual, norm.weight, 1e-6)
    assert quant.shape == x.shape and quant.dtype == torch.float8_e4m3fn
    assert scales.shape == (rows, 10) and scales.stride() == (1, (rows + 3) // 4 * 4)
    if rows:
        # Different reduction trees may round a BF16 normalization tie differently.
        torch.testing.assert_close(x, x_ref, rtol=8e-3, atol=0)
        torch.testing.assert_close(residual, residual_ref, rtol=0, atol=0)
        expected, expected_sf = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(x, False)
        assert torch.equal(quant.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(scales, expected_sf)


def test_residual_norm_fake_layout() -> None:
    with FakeTensorMode():
        x = torch.empty((1025, 5120), device="cuda", dtype=torch.bfloat16)
        weight = torch.empty((5120,), device="cuda", dtype=torch.bfloat16)
        quant, scales = gemma_residual_norm_fp8_block_quant(x, x.clone(), weight, 1e-6)
        assert quant.shape == x.shape and quant.dtype == torch.float8_e4m3fn
        assert scales.shape == (1025, 10) and scales.stride() == (1, 1028)


class _RecordingMLP(nn.Module):
    _can_fuse_swiglu_fp8_quant = GatedMLP._can_fuse_swiglu_fp8_quant
    _is_plain_swiglu = GatedMLP._is_plain_swiglu

    def __init__(self, projection: Linear) -> None:
        super().__init__()
        self.gate_up_proj = projection
        self.split_gate_up = False
        self.swiglu_limit = self.swiglu_alpha = self.swiglu_beta = None
        self.activation = F.silu
        self.down_proj = SimpleNamespace(
            has_fp8_block_scales=True, use_cute_dsl_blockscaling_mm=False, disable_deep_gemm=False
        )
        self.received = None
        self.calls = 0

    def forward(self, value, **kwargs):
        self.calls += 1
        self.received = value
        tensor = value[0] if isinstance(value, tuple) else value
        return torch.zeros(tensor.shape, device=tensor.device, dtype=torch.bfloat16)


@torch.inference_mode()
def test_dense_decoder_forwards_tuple_once_and_preserves_fallback() -> None:
    layer = object.__new__(Qwen3NextLinearDecoderLayer)
    nn.Module.__init__(layer)
    layer.mapping = Mapping()
    layer.enable_attention_dp = False
    layer.layer_idx = 0
    layer.hidden_size = 5120
    layer.disable_attn_allreduce = True
    layer.post_moe_norm_fold = False
    layer.next_layer_layernorm = None
    layer.fusion_config = SimpleNamespace(PRE_MOE_FUSION=False, POST_MOE_FUSION=False)
    layer.post_attention_layernorm = RMSNorm(
        hidden_size=5120, eps=1e-6, device="cuda", dtype=torch.bfloat16, use_gemma=True
    )
    projection = object.__new__(Linear)
    nn.Module.__init__(projection)
    projection.quant_method = FP8BlockScalesLinearMethod()
    projection.tp_size, projection.dtype = 1, torch.bfloat16
    projection.disable_deep_gemm = projection.use_cute_dsl_blockscaling_mm = False
    projection._locality_domain_weight_shards = None
    projection.lora = projection.bias = None
    projection.fp8_low_m_gemm = Fp8BlockScaleLowMGemmRange()
    projection.weight = nn.Parameter(
        torch.empty((34816, 5120), dtype=torch.float8_e4m3fn, device="cuda"), requires_grad=False
    )
    projection.weight_scale = nn.Parameter(
        torch.empty_strided((34816, 10), (1, 34816), device="cuda", dtype=torch.int32),
        requires_grad=False,
    )
    mlp = _RecordingMLP(projection)
    layer.mlp = _DenseMlpAdapter(mlp, layer.mapping)
    layer.mixer_forward = lambda _pos, hidden, *args, **kwargs: hidden
    x = torch.randn((1025, 5120), device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x)

    def forward(*, lora_params=None):
        return _Qwen3NextDecoderLayerBase.forward(
            layer, None, x.clone(), None, residual.clone(), lora_params=lora_params
        )

    norm = layer.post_attention_layernorm
    expected_q, expected_sf = gemma_residual_norm_fp8_block_quant(
        x.clone(), residual.clone(), norm.weight, norm.variance_epsilon
    )
    _, residual_out = forward()
    assert mlp.calls == 1
    assert isinstance(mlp.received, tuple)
    q, sf = mlp.received
    assert torch.equal(q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(sf, expected_sf)
    native, native_residual = layer.post_attention_layernorm(x.clone(), residual.clone())
    torch.testing.assert_close(residual_out, native_residual, rtol=0, atol=0)
    assert q.shape == (1025, 5120) and sf.stride() == (1, 1028)
    forward(lora_params={"active": True})
    assert isinstance(mlp.received, torch.Tensor) and mlp.received.dtype == torch.bfloat16
    torch.testing.assert_close(mlp.received, native, rtol=0, atol=0)
    assert not layer._can_fuse_post_attention_block_quant(x, residual, None, object(), None)
    assert not layer._can_fuse_post_attention_block_quant(x, x, None, None, None)
    mtp = object.__new__(Qwen3NextMTP)
    assert not _Qwen3NextDecoderLayerBase._can_fuse_post_attention_block_quant(
        mtp, x, residual, None, None, None
    )
    projection.use_cute_dsl_blockscaling_mm = True
    assert not layer._can_fuse_post_attention_block_quant(x, residual, None, None, None)
    projection.use_cute_dsl_blockscaling_mm = False
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = forward()
    assert isinstance(mlp.received, torch.Tensor) and mlp.received.dtype == torch.bfloat16
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured[1], native_residual, rtol=0, atol=0)
