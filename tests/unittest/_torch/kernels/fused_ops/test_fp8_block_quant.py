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

"""Block-FP8 prefill producers and projection fallbacks for dense Qwen layers."""

from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.attention.backends import AttentionMetadata
from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.attention.kernels.fused_qk_norm_rope_gate import fused_sigmoid_mul_inplace
from tensorrt_llm._torch.kernels.fused_ops.fp8_block_quant import (
    gdn_norm_fp8_block_quant,
    gemma_residual_norm_fp8_block_quant,
    sigmoid_mul_fp8_block_quant,
)
from tensorrt_llm._torch.models.modeling_qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextLinearDecoderLayer,
    Qwen3NextMTP,
    _DenseMlpAdapter,
    _Qwen3NextDecoderLayerBase,
)
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm._torch.modules.linear import Fp8BlockScaleLowMGemmRange, Linear
from tensorrt_llm._torch.modules.mamba.gdn_mixer import Qwen3NextGatedDeltaNet
from tensorrt_llm._torch.modules.mamba.layernorm_gated import rms_norm_gated_token_major
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Blackwell block-FP8 contract",
)


_DISABLE = "TRTLLM_QWEN3_EAGER_FUSION_DISABLED"
_LinearFactory = Callable[[int, int, str], Linear]


@pytest.mark.parametrize("rows", [0, 1, 7, 1025])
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
    if rows == 1:
        gate = gate.flatten(1)
    if rows:
        x[0].zero_()
    before, gate_before = x.clone(), gate.clone()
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
    assert torch.equal(gate, gate_before)
    ld = scales.stride(1)
    assert torch.count_nonzero(scales.as_strided((ld, 12), (1, ld))[rows:]) == 0


def _attention(x: torch.Tensor, projection: Linear) -> Qwen3NextAttention:
    module = object.__new__(Qwen3NextAttention)
    nn.Module.__init__(module)
    module.mapping = Mapping()
    module.hidden_size = projection.weight.shape[0]
    module.num_heads, module.num_key_value_heads, module.head_dim = 24, 4, 256
    module._fuse_qk_norm_rope_gate = True
    module.use_gqa_decode_fmha = False
    module.fp8_output_gate = False
    module.sparse_attn_hooks = None
    module.expert_prefetch = None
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
def test_projection_boundary_checks_fusion_and_layout(
    monkeypatch: pytest.MonkeyPatch, make_fp8_block_linear: _LinearFactory
) -> None:
    monkeypatch.delenv(_DISABLE, raising=False)
    x = torch.randn((1025, 6144), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((1025, 24, 256), device="cuda", dtype=torch.bfloat16)
    projection = make_fp8_block_linear(5120, 6144, "cuda")
    module = _attention(x, projection)
    expected = x.clone()
    fused_sigmoid_mul_inplace(expected, gate)
    expected_quant, expected_sf = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(expected, False)
    actual = _forward(module, x, gate)
    assert isinstance(actual, tuple)
    assert torch.equal(actual[0].view(torch.uint8), expected_quant.view(torch.uint8))
    assert torch.equal(actual[1], expected_sf)
    monkeypatch.setenv(_DISABLE, "1")
    torch.testing.assert_close(_forward(module, x, gate), expected, atol=0, rtol=0)
    monkeypatch.delenv(_DISABLE)
    module.num_heads = 16
    assert isinstance(_forward(module, x, gate), torch.Tensor)
    module.num_heads = 24
    module.o_proj = make_fp8_block_linear(128, 6144, "cuda")
    assert isinstance(_forward(module, x, gate), torch.Tensor)
    module.o_proj = projection
    module.mapping = Mapping(world_size=2, tp_size=2)
    assert isinstance(_forward(module, x, gate), torch.Tensor)


@pytest.mark.parametrize("heads,kv_heads,hidden", [(24, 4, 5120), (16, 2, 4096)])
@torch.inference_mode()
def test_attention_forward_passes_block_quant_to_output_projection(
    monkeypatch: pytest.MonkeyPatch,
    make_fp8_block_linear: _LinearFactory,
    heads: int,
    kv_heads: int,
    hidden: int,
) -> None:
    monkeypatch.delenv(_DISABLE, raising=False)
    x = torch.randn((1025, heads * 256), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((1025, heads, 256), device="cuda", dtype=torch.bfloat16)
    module = _attention(x, make_fp8_block_linear(hidden, x.shape[1], "cuda"))
    module.num_heads, module.num_key_value_heads = heads, kv_heads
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
    gated = x.clone()
    fused_sigmoid_mul_inplace(gated, gate)
    expected, expected_sf = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(gated, False)
    assert torch.equal(quant.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(scales, expected_sf)


@pytest.mark.parametrize("reason", ["lora", "cute_dsl", "low_m", "capture"])
@torch.inference_mode()
def test_projection_boundary_keeps_native_gate(
    monkeypatch: pytest.MonkeyPatch, make_fp8_block_linear: _LinearFactory, reason: str
) -> None:
    monkeypatch.delenv(_DISABLE, raising=False)
    x = torch.randn((1025, 6144), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((1025, 24, 256), device="cuda", dtype=torch.bfloat16)
    module = _attention(x, make_fp8_block_linear(5120, 6144, "cuda"))
    expected = x.clone()
    fused_sigmoid_mul_inplace(expected, gate)

    if reason == "cute_dsl":
        module.o_proj.use_cute_dsl_blockscaling_mm = True
    elif reason == "low_m":
        module.o_proj.fp8_low_m_gemm = Fp8BlockScaleLowMGemmRange(max_m=2048)

    if reason == "capture":
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = _forward(module, x, gate)
        graph.replay()
        torch.cuda.synchronize()
    else:
        actual = _forward(module, x, gate, has_lora=reason == "lora")

    assert isinstance(actual, torch.Tensor) and actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _inputs(rows: int, stride: int = 16384) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(42)
    x = torch.randn((rows * 48, 128), dtype=torch.bfloat16, device="cuda")
    z = torch.randn((rows, stride), dtype=torch.bfloat16, device="cuda")[:, 10240:16384]
    weight = torch.randn((128,), dtype=torch.bfloat16, device="cuda")
    if rows:
        x[:48].zero_()
    return x, z.view(rows, 48, 128), weight


@pytest.mark.parametrize("rows", [0, 768, 769, 900, 1023, 1024, 1025])
@torch.inference_mode()
def test_gdn_block_quant_matches_native_norm_and_legacy_quant(rows: int) -> None:
    x, z, weight = _inputs(rows, 16480 if rows == 900 else 16384)
    if rows:
        assert z.storage_offset() == 10240
    quant, scales = gdn_norm_fp8_block_quant(x, z, weight, 1e-6)
    assert quant.shape == (rows, 6144) and quant.dtype == torch.float8_e4m3fn
    assert scales.shape == (rows, 12) and scales.stride() == (1, (rows + 3) // 4 * 4)
    if rows:
        norm = rms_norm_gated_token_major(x, z, weight, 1e-6).view(rows, 6144)
        expected, expected_sf = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(norm, False)
        assert torch.equal(quant.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(scales, expected_sf)


@torch.inference_mode()
def test_gdn_postprocess_boundary_and_native_fallback(
    monkeypatch: pytest.MonkeyPatch, make_fp8_block_linear: _LinearFactory
) -> None:
    monkeypatch.delenv(_DISABLE, raising=False)
    x, z, weight = _inputs(769)
    module = object.__new__(Qwen3NextGatedDeltaNet)
    nn.Module.__init__(module)
    module.mapping = Mapping()
    module.head_v_dim, module.value_dim_per_tp = 128, 6144
    module.num_v_heads_per_tp, module.hidden_size = 48, 5120
    module._out_proj_fp8_per_token = False
    module.norm = nn.Module()
    module.norm.weight = nn.Parameter(weight, requires_grad=False)
    module.norm.eps, module.norm.fp8_scale = 1e-6, None
    projection = make_fp8_block_linear(5120, 6144, "cuda")
    seen = []

    def consume(
        value: torch.Tensor | tuple[torch.Tensor, torch.Tensor], *, all_reduce_params: object = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        seen.append(all_reduce_params)
        return value

    projection.forward = consume
    module.out_proj = projection
    marker = object()
    # Cover QKVZ, merged QKVZ+b+a, padded rows and a broadcast gate.
    for stride in (16384, 16480, 16496, 16497, 0):
        if stride == 0:
            gate = z[:1].expand_as(z)
        else:
            gate = z if stride == 16384 else _inputs(769, stride)[1]
        assert gate.stride() == (stride, 128, 1) and gate.storage_offset() == 10240
        reference = rms_norm_gated_token_major(x, gate.contiguous(), weight, 1e-6).view(769, 6144)
        for rows in (767, 768, 769):
            actual = module._postprocess_gdn_output(
                x[: rows * 48], gate[:rows], all_reduce_params=marker
            )
            assert seen[-1] is marker
            if rows < 768:
                torch.testing.assert_close(actual, reference[:rows], atol=0, rtol=0)
                continue
            quant, scales = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(
                reference[:rows], False
            )
            assert isinstance(actual, tuple)
            assert torch.equal(actual[0].view(torch.uint8), quant.view(torch.uint8))
            assert torch.equal(actual[1], scales)
        monkeypatch.setenv(_DISABLE, "1")
        torch.testing.assert_close(
            module._postprocess_gdn_output(x, gate), reference, atol=0, rtol=0
        )
        monkeypatch.delenv(_DISABLE)

    # Padding between heads still requires the standard path.
    padded = F.pad(z, (0, 1))[:, :, :128]
    assert padded.stride()[1:] == (129, 1)
    other_expected = rms_norm_gated_token_major(x, padded, weight, 1e-6).view(769, 6144)
    torch.testing.assert_close(
        module._postprocess_gdn_output(x, padded), other_expected, atol=0, rtol=0
    )
    expected = rms_norm_gated_token_major(x, z, weight, 1e-6).view(769, 6144)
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


@pytest.mark.parametrize("heads", [32, 36, 30])
@torch.inference_mode()
def test_gdn_head_groups_and_incomplete_scale_word(
    monkeypatch: pytest.MonkeyPatch, make_fp8_block_linear: _LinearFactory, heads: int
) -> None:
    monkeypatch.delenv(_DISABLE, raising=False)
    rows, width = 769, heads * 128
    module = object.__new__(Qwen3NextGatedDeltaNet)
    nn.Module.__init__(module)
    module.mapping = Mapping()
    module.head_v_dim, module.value_dim_per_tp = 128, width
    module.num_v_heads_per_tp, module.hidden_size = heads, 4096
    module._out_proj_fp8_per_token = False
    module.norm = nn.Module()
    weight = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    module.norm.weight = nn.Parameter(weight, requires_grad=False)
    module.norm.eps, module.norm.fp8_scale = 1e-5, None
    module.out_proj = make_fp8_block_linear(module.hidden_size, width, "cuda")
    module.out_proj.forward = lambda value, **kwargs: value
    x = torch.randn(rows * heads, 128, device="cuda", dtype=torch.bfloat16)
    z = torch.randn(rows, width + 7, device="cuda", dtype=torch.bfloat16)[:, :width]
    z = z.view(rows, heads, 128)
    actual = module._postprocess_gdn_output(x, z)
    reference = rms_norm_gated_token_major(x, z, weight, module.norm.eps).view(rows, width)
    if heads % 4:
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        return
    quant, scales = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(reference, False)
    assert isinstance(actual, tuple)
    assert torch.equal(actual[0].view(torch.uint8), quant.view(torch.uint8))
    assert actual[1].shape == (rows, heads // 4)
    assert torch.equal(actual[1], scales)


@pytest.mark.parametrize("rows", [0, 1, 1024, 1025])
@torch.inference_mode()
def test_residual_norm_rounding_and_packed_quant(rows: int) -> None:
    torch.manual_seed(42)
    # Multiples of 1/8 keep both reduction orders exact in FP32.
    x = torch.randint(-16, 17, (rows, 5120), device="cuda").to(torch.bfloat16) / 8
    residual = torch.randint_like(x, -16, 17) / 8
    norm = RMSNorm(hidden_size=5120, eps=1e-6, device="cuda", dtype=torch.bfloat16, use_gemma=True)
    norm.weight.copy_(torch.randn_like(norm.weight) * 0.1)
    x_ref, residual_ref = x.clone(), residual.clone()
    if rows:
        x[0].zero_()
        residual[0].zero_()
        x_ref[0].zero_()
        residual_ref[0].zero_()
        x_ref, residual_ref = norm(x_ref, residual_ref)
    before = x.clone()
    quant, scales = gemma_residual_norm_fp8_block_quant(x, residual, norm.weight, 1e-6)
    assert torch.equal(x, before)
    assert quant.shape == x.shape and quant.dtype == torch.float8_e4m3fn
    assert scales.shape == (rows, 10) and scales.stride() == (1, (rows + 3) // 4 * 4)
    ld = scales.stride(1)
    assert torch.count_nonzero(scales.as_strided((ld, 10), (1, ld))[rows:]) == 0
    if rows:
        torch.testing.assert_close(residual, residual_ref, rtol=0, atol=0)
        expected, expected_sf = torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(x_ref, False)
        # Independent BF16 and FP8 reductions can round a tie in opposite directions.
        assert torch.equal(scales, expected_sf)
        torch.testing.assert_close(quant.float(), expected.float(), rtol=0.125, atol=2**-9)


class _RecordingMLP(nn.Module):
    _can_fuse_swiglu_fp8_quant = GatedMLP._can_fuse_swiglu_fp8_quant
    _is_plain_swiglu = GatedMLP._is_plain_swiglu

    def __init__(self, projection: Linear) -> None:
        super().__init__()
        self.gate_up_proj = projection
        self.hidden_size = projection.weight.shape[1]
        self.intermediate_size = projection.weight.shape[0] // 2
        self.split_gate_up = False
        self.swiglu_limit = self.swiglu_alpha = self.swiglu_beta = None
        self.activation = F.silu
        self.down_proj = SimpleNamespace(
            has_fp8_block_scales=True, use_cute_dsl_blockscaling_mm=False, disable_deep_gemm=False
        )
        self.received = None
        self.calls = 0

    def forward(
        self, value: torch.Tensor | tuple[torch.Tensor, torch.Tensor], **kwargs: object
    ) -> torch.Tensor:
        self.calls += 1
        self.received = value
        tensor = value[0] if isinstance(value, tuple) else value
        return torch.zeros(tensor.shape, device=tensor.device, dtype=torch.bfloat16)


@pytest.mark.parametrize("hidden,intermediate", [(5120, 17408), (4096, 12288)])
@torch.inference_mode()
def test_dense_decoder_forwards_tuple_once_and_preserves_fallback(
    monkeypatch: pytest.MonkeyPatch,
    make_fp8_block_linear: _LinearFactory,
    hidden: int,
    intermediate: int,
) -> None:
    monkeypatch.delenv(_DISABLE, raising=False)
    layer = object.__new__(Qwen3NextLinearDecoderLayer)
    nn.Module.__init__(layer)
    layer.mapping = Mapping()
    layer.enable_attention_dp = False
    layer.layer_idx = 0
    layer.hidden_size = hidden
    layer.disable_attn_allreduce = True
    layer.post_moe_norm_fold = False
    layer.next_layer_layernorm = None
    layer.fusion_config = SimpleNamespace(PRE_MOE_FUSION=False, POST_MOE_FUSION=False)
    layer.post_attention_layernorm = RMSNorm(
        hidden_size=hidden, eps=1e-6, device="cuda", dtype=torch.bfloat16, use_gemma=True
    )
    projection = make_fp8_block_linear(2 * intermediate, hidden, "cuda")
    mlp = _RecordingMLP(projection)
    layer.mlp = _DenseMlpAdapter(mlp, layer.mapping)
    layer.mixer_forward = lambda _pos, hidden, *args, **kwargs: hidden
    x = torch.randn((1025, hidden), device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    prefill = Mock(
        spec=AttentionMetadata, num_contexts=1, num_generations=0, all_rank_num_tokens=None
    )

    def forward(
        metadata: AttentionMetadata = prefill, *, lora_params: dict | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _Qwen3NextDecoderLayerBase.forward(
            layer, None, x.clone(), metadata, residual.clone(), lora_params=lora_params
        )

    norm = layer.post_attention_layernorm
    _, residual_out = forward()
    assert mlp.calls == 1
    native, native_residual = norm(x.clone(), residual.clone())
    torch.testing.assert_close(residual_out, native_residual, rtol=0, atol=0)
    if torch.cuda.get_device_capability() == (10, 7):
        # SM107 requires CuTe DSL for fused SwiGLU quantization. This fixture selects DeepGEMM.
        assert isinstance(mlp.received, torch.Tensor) and mlp.received.dtype == torch.bfloat16
        torch.testing.assert_close(mlp.received, native, rtol=0, atol=0)
    else:
        assert isinstance(mlp.received, tuple)
        q, sf = mlp.received
        expected_q, expected_sf = gemma_residual_norm_fp8_block_quant(
            x.clone(), residual.clone(), norm.weight, norm.variance_epsilon
        )
        assert torch.equal(q.view(torch.uint8), expected_q.view(torch.uint8))
        assert torch.equal(sf, expected_sf)
        assert q.shape == (1025, hidden) and sf.stride() == (1, 1028)
        mixed = Mock(
            spec=AttentionMetadata, num_contexts=1, num_generations=1, all_rank_num_tokens=None
        )
        forward(mixed)
        assert isinstance(mlp.received, tuple)
    decode = Mock(
        spec=AttentionMetadata, num_contexts=0, num_generations=x.shape[0], all_rank_num_tokens=None
    )
    _, decode_residual = forward(decode)
    torch.testing.assert_close(mlp.received, native, rtol=0, atol=0)
    torch.testing.assert_close(decode_residual, native_residual, rtol=0, atol=0)
    monkeypatch.setenv(_DISABLE, "1")
    forward()
    torch.testing.assert_close(mlp.received, native, rtol=0, atol=0)
    monkeypatch.delenv(_DISABLE)
    forward(lora_params={"active": True})
    assert isinstance(mlp.received, torch.Tensor) and mlp.received.dtype == torch.bfloat16
    torch.testing.assert_close(mlp.received, native, rtol=0, atol=0)
    assert not layer._can_fuse_post_attention_block_quant(
        x, residual, None, object(), None, prefill
    )
    assert not layer._can_fuse_post_attention_block_quant(x, x, None, None, None, prefill)
    mtp = object.__new__(Qwen3NextMTP)
    assert not _Qwen3NextDecoderLayerBase._can_fuse_post_attention_block_quant(
        mtp, x, residual, None, None, None, prefill
    )
    projection.use_cute_dsl_blockscaling_mm = True
    assert not layer._can_fuse_post_attention_block_quant(x, residual, None, None, None, prefill)
    projection.use_cute_dsl_blockscaling_mm = False
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = forward()
    assert isinstance(mlp.received, torch.Tensor) and mlp.received.dtype == torch.bfloat16
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured[1], native_residual, rtol=0, atol=0)
