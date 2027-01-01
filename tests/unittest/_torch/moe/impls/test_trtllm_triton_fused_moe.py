# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TritonFusedMoE MXFP4 weight layouts and BF16 forward accuracy."""

import pytest
import torch
from _torch.moe.quantize_utils import RefMLPFusedMoE
from triton_kernels.tensor import FP4, convert_layout, wrap_torch_tensor
from triton_kernels.tensor import Tensor as TritonTensor
from triton_kernels.tensor_details.layout import HopperMXScaleLayout, HopperMXValueLayout
from utils.util import check_accuracy, skip_no_hopper

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod, TritonFusedMoE
from tensorrt_llm._torch.moe.fused_moe.fused_moe_triton import (
    convert_layout_expert_chunked,
    update_weight_stride,
)
from tensorrt_llm._utils import mpi_rank
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig


def _assert_tensors_identical(chunked: TritonTensor, reference: TritonTensor) -> None:
    assert chunked.storage.data.shape == reference.storage.data.shape
    assert chunked.storage.data.stride() == reference.storage.data.stride()
    assert chunked.storage.data.dtype == reference.storage.data.dtype
    assert torch.equal(chunked.storage.data, reference.storage.data)
    assert type(chunked.storage.layout) is type(reference.storage.layout)
    assert chunked.dtype == reference.dtype
    assert list(chunked.shape) == list(reference.shape)
    assert list(chunked.shape_max) == list(reference.shape_max)


# Shapes: (num_experts, in_dim // 2, out_dim). The last two trigger the
# 64-alignment padding inside HopperMXValueLayout.swizzle_data.
@pytest.mark.parametrize("shape", [(8, 64, 128), (5, 128, 64), (3, 72, 96), (8, 40, 200)])
@pytest.mark.parametrize("max_chunk_bytes", [1, 16 * 1024])
def test_chunked_value_swizzle_matches_one_shot(
    shape: tuple[int, int, int], max_chunk_bytes: int
) -> None:
    torch.manual_seed(1234)
    w = torch.randint(0, 256, shape, dtype=torch.uint8)
    # Match the (num_experts, K, N) stride layout used at the real call site.
    w = update_weight_stride(w)

    value_layout = HopperMXValueLayout(mx_axis=-2, mma_version=3)
    reference = convert_layout(wrap_torch_tensor(w, dtype=FP4), value_layout)
    chunked = convert_layout_expert_chunked(w, FP4, value_layout, max_chunk_bytes=max_chunk_bytes)
    _assert_tensors_identical(chunked, reference)


@pytest.mark.parametrize("shape", [(8, 4, 128), (5, 6, 64), (3, 5, 96)])
@pytest.mark.parametrize("num_warps", [4, 8])
@pytest.mark.parametrize("max_chunk_bytes", [1, 4 * 1024])
def test_chunked_scale_swizzle_matches_one_shot(
    shape: tuple[int, int, int], num_warps: int, max_chunk_bytes: int
) -> None:
    torch.manual_seed(1234)
    w_scale = torch.randint(0, 256, shape, dtype=torch.uint8)

    scale_layout = HopperMXScaleLayout(mx_axis=-2, num_warps=num_warps)
    reference = convert_layout(wrap_torch_tensor(w_scale), scale_layout)
    chunked = convert_layout_expert_chunked(
        w_scale,
        None,
        scale_layout,
        max_chunk_bytes=max_chunk_bytes,
    )
    _assert_tensors_identical(chunked, reference)


@skip_no_hopper
@pytest.mark.parametrize("experts", [8, 128])
@pytest.mark.parametrize(
    "hidden_size, intermediate_size",
    [
        (2880, 2880),
        (2880, 1440),
        (2880, 720),
        (2880, 360),
    ],
)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("dynamic_quant", [True, False])
def test_fused_moe_triton_mxfp4(
    experts: int, hidden_size: int, intermediate_size: int, bias: bool, dynamic_quant: bool
) -> None:
    """Compare Triton MXFP4 on Hopper against BF16 experts with dequantized weights."""
    mapping = Mapping()
    mapping.rank = mpi_rank()

    with torch.device(f"cuda:{mapping.rank}"):
        dtype = torch.bfloat16
        SEQ_LEN = 8
        HIDDEN_SIZE = hidden_size
        INTERMEDIATE_SIZE = intermediate_size
        NUM_EXPERTS = experts
        TOP_K = 4
        routing_method = RenormalizeMoeRoutingMethod(top_k=TOP_K)
        torch.manual_seed(0)
        torch.cuda.manual_seed(0)
        x = torch.randn((SEQ_LEN, HIDDEN_SIZE), dtype=dtype).cuda()
        router_logits = torch.randn((SEQ_LEN, NUM_EXPERTS), dtype=dtype).cuda()

        w1_weight = torch.randn((NUM_EXPERTS, INTERMEDIATE_SIZE, HIDDEN_SIZE), dtype=dtype).cuda()
        w2_weight = torch.randn((NUM_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE), dtype=dtype).cuda()
        w3_weight = torch.randn((NUM_EXPERTS, INTERMEDIATE_SIZE, HIDDEN_SIZE), dtype=dtype).cuda()
        w1_bias = torch.randn((NUM_EXPERTS, INTERMEDIATE_SIZE), dtype=dtype).cuda()
        w2_bias = torch.randn((NUM_EXPERTS, HIDDEN_SIZE), dtype=dtype).cuda()
        w3_bias = torch.randn((NUM_EXPERTS, INTERMEDIATE_SIZE), dtype=dtype).cuda()

        # The fast conversion kernels require a 32-aligned quantization axis.
        # Pad and slice to cover unaligned intermediate sizes.
        from triton_kernels.numerics_details.mxfp import downcast_to_mxfp, upcast_from_mxfp

        def _pad_quant_axis(tensor: torch.Tensor, k: int) -> torch.Tensor:
            padded_k = (k + 31) // 32 * 32
            if padded_k != k:
                tensor = torch.nn.functional.pad(tensor, (0, 0, 0, padded_k - k))
            return tensor

        def fp32_to_mxfp4(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            tensor = tensor.transpose(1, 2).contiguous()
            k = tensor.shape[1]
            # MXFP4 packs two values per byte along the quantization axis.
            assert k % 2 == 0, f"quantization axis must be even, got {k}"
            tensor_fp4, tensor_scales = downcast_to_mxfp(
                _pad_quant_axis(tensor, k), torch.uint8, axis=1
            )
            # Slice the packed values back to the unpadded logical size; the
            # scale count (ceil(k / 32)) is unchanged by the padding.
            tensor_fp4 = tensor_fp4[:, : k // 2]
            tensor_fp4 = tensor_fp4.transpose(1, 2).contiguous()
            tensor_scales = tensor_scales.transpose(1, 2).contiguous()
            return tensor_fp4, tensor_scales

        def mxfp4_to_fp32(tensor: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
            tensor = tensor.transpose(1, 2).contiguous()
            scales = scales.transpose(1, 2).contiguous()
            k = tensor.shape[1] * 2
            # Zero-pad the packed values so the logical size matches the
            # scale blocks (scales.shape[1] * 32); zero nibbles decode to
            # 0.0 and are sliced away below.
            padded_packed = scales.shape[1] * 16
            if padded_packed != tensor.shape[1]:
                tensor = torch.nn.functional.pad(tensor, (0, 0, 0, padded_packed - tensor.shape[1]))
            tensor = upcast_from_mxfp(tensor, scales, torch.float32, axis=1)
            return tensor[:, :k].transpose(1, 2).contiguous()

        w1_weight_fp4, w1_weight_scale = fp32_to_mxfp4(w1_weight)
        w2_weight_fp4, w2_weight_scale = fp32_to_mxfp4(w2_weight)
        w3_weight_fp4, w3_weight_scale = fp32_to_mxfp4(w3_weight)
        w1_weight_qdq = mxfp4_to_fp32(w1_weight_fp4, w1_weight_scale)
        w2_weight_qdq = mxfp4_to_fp32(w2_weight_fp4, w2_weight_scale)
        w3_weight_qdq = mxfp4_to_fp32(w3_weight_fp4, w3_weight_scale)

        weights = {}
        for expert_id in range(NUM_EXPERTS):
            weights[f"{expert_id}.w1.weight"] = w1_weight_qdq[expert_id]
            weights[f"{expert_id}.w2.weight"] = w2_weight_qdq[expert_id]
            weights[f"{expert_id}.w3.weight"] = w3_weight_qdq[expert_id]
            if bias:
                weights[f"{expert_id}.w1.bias"] = w1_bias[expert_id]
                weights[f"{expert_id}.w2.bias"] = w2_bias[expert_id]
                weights[f"{expert_id}.w3.bias"] = w3_bias[expert_id]

        ref_fused_moe = RefMLPFusedMoE(
            num_experts=NUM_EXPERTS,
            routing_method=routing_method,
            hidden_size=HIDDEN_SIZE,
            intermediate_size=INTERMEDIATE_SIZE,
            dtype=dtype,
            model_config=ModelConfig(),
            bias=bias,
        )
        ref_fused_moe.load_weights([weights])
        ref_fused_moe.cuda()

        with torch.inference_mode():
            ref_output = ref_fused_moe.forward(x, router_logits)
        torch.cuda.synchronize()

        # Now we run the TritonFusedMoE with MXFP4 weights
        weights = {}

        for expert_id in range(NUM_EXPERTS):
            if dynamic_quant:
                weights[f"{expert_id}.w1.weight"] = w1_weight_qdq[expert_id]
                weights[f"{expert_id}.w2.weight"] = w2_weight_qdq[expert_id]
                weights[f"{expert_id}.w3.weight"] = w3_weight_qdq[expert_id]
            else:
                weights[f"{expert_id}.w1.weight"] = w1_weight_fp4[expert_id]
                weights[f"{expert_id}.w2.weight"] = w2_weight_fp4[expert_id]
                weights[f"{expert_id}.w3.weight"] = w3_weight_fp4[expert_id]
                weights[f"{expert_id}.w1.weight_scale"] = w1_weight_scale[expert_id]
                weights[f"{expert_id}.w2.weight_scale"] = w2_weight_scale[expert_id]
                weights[f"{expert_id}.w3.weight_scale"] = w3_weight_scale[expert_id]
            if bias:
                weights[f"{expert_id}.w1.bias"] = w1_bias[expert_id]
                weights[f"{expert_id}.w2.bias"] = w2_bias[expert_id]
                weights[f"{expert_id}.w3.bias"] = w3_bias[expert_id]

        quant_config = QuantConfig(quant_algo=QuantAlgo.W4A16_MXFP4)
        fused_moe = TritonFusedMoE(
            num_experts=NUM_EXPERTS,
            routing_method=routing_method,
            hidden_size=HIDDEN_SIZE,
            intermediate_size=INTERMEDIATE_SIZE,
            dtype=dtype,
            reduce_results=True,
            bias=bias,
            model_config=ModelConfig(quant_config=quant_config, mapping=mapping),
        )
        fused_moe.load_weights([weights])
        fused_moe.cuda()

        with torch.inference_mode():
            output = fused_moe.forward(x, router_logits)
        torch.cuda.synchronize()

        # Evaluate outputs

        # There can be one off mismatch in the outputs due to different kernel implementations
        # Here we check certain percent of the outputs are within the tolerance
        check_accuracy(output, ref_output, rtol=0.6, atol=0.6, percent=0.945)
