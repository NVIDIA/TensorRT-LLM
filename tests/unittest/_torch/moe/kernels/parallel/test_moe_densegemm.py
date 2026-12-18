# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Dense GEMM with SwiGLU fusion (FC1 kernel).

This module tests the NVFP4 dense GEMM with SwiGLU fusion kernel used in MoE FC1 layers.
The kernel performs: C = alpha_post * SwiGLU(alpha * (A @ B.T))
"""

import pytest
import torch

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.core.cutedsl.experts.dense_gemm.nvfp4 import (
    pack_dense_gemm_fc2_scales,
    pack_dense_gemm_fc2_weight,
)
from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod
from tensorrt_llm._torch.moe.fused_moe.cutedsl import TrtllmCutedslDenseGemmNvfp4Impl
from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoEEnvironment
from tensorrt_llm._torch.moe.fused_moe.impl_environment import MoEEnvFlag, override_moe_environment
from tensorrt_llm._torch.moe.fused_moe.quantization import interleave_linear_and_gate
from tensorrt_llm._torch.utils import swizzle_sf, unswizzle_sf
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.math_utils import pad_up
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig


@pytest.mark.cpu_only
def test_dense_fc2_packs_experts_across_k() -> None:
    """Each hidden row contains the K slice of every local expert, for weights and scales."""
    num_experts, hidden, intermediate = 2, 128, 256
    generator = torch.Generator().manual_seed(42)
    weights = torch.randint(
        256, (num_experts, hidden, intermediate // 2), dtype=torch.uint8, generator=generator
    )
    scales = torch.randint(
        256, (num_experts, hidden, intermediate // 16), dtype=torch.uint8, generator=generator
    )
    expected_weights = torch.cat(weights.unbind(), dim=1)
    expected_scales = swizzle_sf(
        torch.cat(scales.unbind(), dim=1), hidden, num_experts * intermediate
    )
    swizzled = swizzle_sf(scales, hidden, intermediate).view_as(scales)

    packed = pack_dense_gemm_fc2_weight(weights)
    packed_scales = pack_dense_gemm_fc2_scales(swizzled, num_experts, hidden, intermediate, 16)
    assert packed.shape == weights.shape and packed_scales.shape == swizzled.shape
    assert torch.equal(packed.view_as(expected_weights), expected_weights)
    assert torch.equal(packed_scales.flatten(), expected_scales.flatten())


@pytest.mark.skipif(get_sm_version() not in (100, 103), reason="DenseGEMM requires Blackwell")
def test_densegemm_scalar_alpha_tp2_shard() -> None:
    """Run rank zero's 384-wide shard. Only the combined FC2 K spans whole 256 tiles."""
    hidden, intermediate = 256, 768
    env = MoEEnvironment(sm=get_sm_version(), env_flags=((MoEEnvFlag.FUSED_FC2_ALPHA.value, "1"),))
    config = ModelConfig(
        moe_backend="DENSEGEMM",
        quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4),
        mapping=Mapping(world_size=2, rank=0, tp_size=2, moe_tp_size=2, moe_ep_size=1),
    )
    with torch.device("cuda"), override_moe_environment(env):
        backend = TrtllmCutedslDenseGemmNvfp4Impl(
            routing_method=RenormalizeMoeRoutingMethod(top_k=2),
            num_experts=2,
            hidden_size=hidden,
            intermediate_size=intermediate,
            dtype=torch.bfloat16,
            model_config=config,
        )
        assert backend.use_fused_fc2_alpha and backend.intermediate_size_per_partition == 384
        # E2M1 code 2 and unit block scales encode ones. Each expert writes a different
        # half of the output so that exchanging their routing weights cannot cancel out.
        weights = {}
        for expert, alpha in enumerate((0.125, 0.25)):
            for proj in ("w1", "w2", "w3"):
                down = proj == "w2"
                rows, k = (hidden, intermediate) if down else (intermediate, hidden)
                prefix = f"{expert}.{proj}"
                packed = torch.full((rows, k // 2), 0x22, dtype=torch.uint8)
                if down:
                    packed.chunk(2)[1 - expert].zero_()
                weights[f"{prefix}.weight"] = packed
                weights[f"{prefix}.weight_scale"] = torch.ones(rows, k // 16).to(
                    torch.float8_e4m3fn
                )
                weights[f"{prefix}.input_scale"] = torch.tensor(1.0)
                weights[f"{prefix}.weight_scale_2"] = torch.tensor(alpha if down else 12 / hidden)
        backend.load_weights([weights])
        backend.post_load_weights()
        torch.testing.assert_close(backend.fc2_alpha_max, torch.tensor([0.25]))
        output = backend.run_moe_nvfp4(
            x=torch.full((1, hidden // 2), 0x22, dtype=torch.uint8),
            x_sf=torch.ones(1, hidden // 16).to(torch.float8_e4m3fn).view(torch.uint8),
            token_selected_experts=torch.tensor([[1, 0]], dtype=torch.int32),
            token_final_scales=torch.tensor([[0.75, 0.25]]),
        )
        # SwiGLU(12, 12) rounds to 144. After normalization FC1 requantizes 18 and 108,
        # both exact NVFP4 blocks (value 6 with block scales 3 and 18). FC2 uses one alpha.
        expected = torch.tensor([18.0, 108.0]).repeat_interleave(hidden // 2) * (384 * 0.25)
        torch.testing.assert_close(output, expected[None].bfloat16(), rtol=0, atol=0)


def swiglu_ref(x: torch.Tensor) -> torch.Tensor:
    """Reference SwiGLU implementation: x * silu(gate) where [x, gate] = chunk(input, 2)."""
    x, gate = x.chunk(2, dim=-1)
    return x * torch.nn.functional.silu(gate)


def nvfp4_dense_gemm_ref(
    a: torch.Tensor,
    b: torch.Tensor,
    a_sf: torch.Tensor,
    b_sf: torch.Tensor,
    alpha: torch.Tensor,
    output_dtype: torch.dtype,
    scaling_vector_size: int = 16,
) -> torch.Tensor:
    """Reference implementation for dense GEMM using nvfp4_gemm op.

    Args:
        a: Input activation (M, K//2) in fp4 packed format
        b: Weight tensor (num_expert, weight_per_expert, K//2) in fp4 packed format
        a_sf: Scale factor for a (swizzled)
        b_sf: Scale factor for b (num_expert, weight_per_expert, scale_k)
        alpha: Per-expert alpha scale (num_expert,)
        output_dtype: Output data type
        scaling_vector_size: Vector size for block scaling

    Returns:
        Output tensor (M, num_expert * weight_per_expert) in output_dtype
    """
    assert a.dtype == torch.float4_e2m1fn_x2
    assert b.dtype == torch.float4_e2m1fn_x2

    m = a.size(0)
    num_expert = b.size(0)
    weight_per_expert = b.size(1)
    n = num_expert * weight_per_expert

    # Compute reference output by calling nvfp4_gemm for each expert
    ref = torch.empty(m, n, dtype=output_dtype, device="cuda")

    for expert_idx in range(num_expert):
        start_col = expert_idx * weight_per_expert
        end_col = (expert_idx + 1) * weight_per_expert

        # Get expert's weight and scale factor
        b_expert = b[expert_idx]  # (weight_per_expert, k//2)
        b_sf_expert = b_sf[expert_idx]  # (weight_per_expert, scale_k)

        # Call nvfp4_gemm for this expert
        ref[:, start_col:end_col] = torch.ops.trtllm.nvfp4_gemm(
            a.view(torch.uint8),
            b_expert.view(torch.uint8),
            a_sf,
            b_sf_expert,
            alpha[expert_idx],
            output_dtype,
        )

    return ref


@pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="This test is only supported on SM 100 and SM 103 GPUs",
)
@pytest.mark.parametrize("num_expert", [1, 4, 8, 32])
@pytest.mark.parametrize("weight_per_expert", [256, 512, 1024, 2816])
@pytest.mark.parametrize("num_tokens", [1, 8, 127, 256])
@pytest.mark.parametrize("hidden_size", [256, 512, 2048])
@pytest.mark.parametrize("enable_alpha_post", [True, False])
def test_nvfp4_dense_gemm_swiglu_blackwell(
    num_tokens: int,
    hidden_size: int,
    num_expert: int,
    weight_per_expert: int,
    enable_alpha_post: bool,
):
    """Test Dense GEMM with SwiGLU fusion for FC1 layer.

    This test validates the dense GEMM kernel which:
    1. Performs GEMM: C = A @ B.T with per-expert alpha scaling
    2. Applies SwiGLU fusion: output = up * silu(gate) where [up, gate] = chunk(C, 2)
    3. Optionally applies post-SwiGLU alpha scaling (when enable_alpha_post=True)
    4. Quantizes output to NVFP4 format with scale factor generation
    """
    sf_vec_size = 16
    m = num_tokens
    k = hidden_size
    n = num_expert * weight_per_expert  # Full N before SwiGLU

    # Create input tensors in bfloat16, then quantize to fp4
    a_bf16 = torch.randint(-5, 5, (m, k), dtype=torch.int32, device="cuda").to(torch.bfloat16)
    b_bf16 = torch.randint(
        -5, 5, (num_expert, weight_per_expert, k), dtype=torch.int32, device="cuda"
    ).to(torch.bfloat16)

    # Compute global scale factors
    a_global_sf = a_bf16.abs().max().float() / (448 * 6)
    b_global_sf = b_bf16.abs().amax(dim=(1, 2)).float() / (448 * 6)

    # Quantize to fp4
    a, a_sf = torch.ops.trtllm.fp4_quantize(a_bf16, 1 / a_global_sf, sf_vec_size, False)
    a = a.view(torch.float4_e2m1fn_x2)

    b, b_sf = torch.ops.trtllm.fp4_quantize(b_bf16, 1 / b_global_sf, sf_vec_size, False)
    b = b.view(torch.float4_e2m1fn_x2)
    b_sf = b_sf.view(num_expert, weight_per_expert, k // sf_vec_size)

    # Per-expert alpha = a_global_sf * b_global_sf
    alpha = a_global_sf * b_global_sf

    # Interleave weights for SwiGLU (linear and gate interleaved at group_size=64)
    b_interleaved = interleave_linear_and_gate(b.view(torch.uint8), group_size=64, dim=1).view(
        torch.float4_e2m1fn_x2
    )

    # Interleave scale factors
    b_sf_unswizzled = unswizzle_sf(b_sf, weight_per_expert, k).view(
        num_expert, weight_per_expert, k // sf_vec_size
    )
    b_sf_unswizzled_interleaved = interleave_linear_and_gate(b_sf_unswizzled, group_size=64, dim=1)
    b_sf_interleaved = swizzle_sf(b_sf_unswizzled_interleaved, weight_per_expert, k).view(
        num_expert, weight_per_expert, k // sf_vec_size
    )

    # Compute reference using nvfp4_gemm (simulates fp4 precision)
    c_ref = nvfp4_dense_gemm_ref(
        a,
        b,
        a_sf,
        b_sf,
        alpha,
        output_dtype=torch.bfloat16,
        scaling_vector_size=sf_vec_size,
    )

    # Apply SwiGLU separately for each expert: reshape -> swiglu -> flatten
    c_ref = swiglu_ref(c_ref.view(m, num_expert, weight_per_expert))  # (m, num_expert, wpe//2)

    # Conditionally apply alpha_post scaling
    alpha_post = None
    if enable_alpha_post:
        # Create per-token per-expert alpha_post scale (m, num_expert)
        # Use values close to 1.0 to minimize numerical variation while testing functionality
        alpha_post = torch.rand(m, num_expert, dtype=torch.float32, device="cuda") * 0.4 + 0.8
        # Apply alpha_post: (m, num_expert, wpe//2) * (m, num_expert, 1) -> (m, num_expert, wpe//2)
        c_ref = c_ref * alpha_post.unsqueeze(-1)

    c_ref = c_ref.to(torch.bfloat16)
    c_ref = c_ref.view(m, -1)  # Flatten to (m, n_out)

    # Output N after SwiGLU
    n_out = n // 2

    # Create norm_const tensor for fp4 output quantization
    global_sf = c_ref.abs().max().float() / (448 * 6)
    norm_const = torch.tensor([1 / global_sf], dtype=torch.float32, device="cuda")

    # Quantize reference output to fp4
    c_ref_quantized, c_sf_ref = torch.ops.trtllm.fp4_quantize(
        c_ref, 1 / global_sf, sf_vec_size, False
    )

    # Call the kernel with fp4 output
    c, c_sf = torch.ops.trtllm.cute_dsl_nvfp4_dense_gemm_swiglu_moe_blackwell(
        a,
        b_interleaved,
        a_sf,
        b_sf_interleaved,
        alpha,
        alpha_post,  # None when enable_alpha_post=False
        norm_const,
        expert_count=num_expert,
        weight_per_expert=weight_per_expert,
        output_dtype=torch.float4_e2m1fn_x2,
        scaling_vector_size=sf_vec_size,
    )

    # Verify output shape (fp4 packed: n_out // 2 bytes)
    assert c.shape == (m, n_out // 2), f"Expected shape {(m, n_out // 2)}, got {c.shape}"
    assert c.dtype == torch.float4_e2m1fn_x2, f"Expected dtype float4_e2m1fn_x2, got {c.dtype}"

    # Verify output values by comparing fp4 nibbles.
    # The kernel and fp4_quantize reference may round differently, so allow ±1 per nibble.
    # Each uint8 byte packs two fp4 values: high nibble [7:4] and low nibble [3:0].
    c_u8 = c.view(torch.uint8).flatten().int()
    ref_u8 = c_ref_quantized.view(torch.uint8).flatten().int()
    lo_diff = ((c_u8 & 0xF) - (ref_u8 & 0xF)).abs()
    hi_diff = ((c_u8 >> 4) - (ref_u8 >> 4)).abs()
    num_fp4_elements = c_u8.numel() * 2
    close_count = (lo_diff <= 1).sum().item() + (hi_diff <= 1).sum().item()
    nibble_close_ratio = close_count / num_fp4_elements
    assert nibble_close_ratio > 0.95, (
        f"Only {nibble_close_ratio * 100:.2f}% fp4 elements within ±1, expected >= 95%"
    )

    # Verify scale factor shape
    scale_n_out = n_out // sf_vec_size
    expected_c_sf_shape = (32, 4, pad_up(m, 128) // 128, 4, scale_n_out // 4, 1)
    assert c_sf.shape == expected_c_sf_shape, (
        f"Expected c_sf shape {expected_c_sf_shape}, got {c_sf.shape}"
    )
    assert c_sf.dtype == torch.uint8, f"Expected c_sf dtype uint8, got {c_sf.dtype}"

    # Verify scale factor values
    # Unswizzle both c_sf and c_sf_ref for comparison (both are padded to 128)
    c_sf_unswizzled = unswizzle_sf(c_sf.view(-1), pad_up(m, 128), n_out)
    c_sf_ref_unswizzled = unswizzle_sf(c_sf_ref.view(-1), pad_up(m, 128), n_out)

    # Compare only the valid region (first m rows)
    c_sf_valid = c_sf_unswizzled[:m, :].view(torch.uint8)
    c_sf_ref_valid = c_sf_ref_unswizzled[:m, :].view(torch.uint8)

    # Allow off-by-1 rounding differences between kernel and fp4_quantize reference.
    # Both compute scale factors independently; ±1 in uint8 is expected FP rounding.
    sf_diff = (c_sf_valid.int() - c_sf_ref_valid.int()).abs()
    sf_close_ratio = (sf_diff <= 1).sum().item() / c_sf_valid.numel()
    assert sf_close_ratio > 0.95, (
        f"Scale factor: only {sf_close_ratio * 100:.2f}% within ±1, expected >= 95%"
    )


@pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="This test is only supported on SM 100 and SM 103 GPUs",
)
def test_nvfp4_dense_gemm_swiglu_cluster_padded_n_tiles():
    """N tiles that the cluster shape pads past the last expert leave every output byte as is."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import CuteDSLNVFP4DenseGemmSwigluRunner

    sf_vec_size = 16
    # 7 experts x 1536 columns are 42 N tiles of 256: cluster N 4 pads two of them, cluster N 2
    # none. 1024 tokens take several persistent waves, so padded tiles run after valid ones.
    num_expert, weight_per_expert, m, k = 7, 1536, 1024, 256
    a_bf16 = torch.randint(-1, 2, (m, k), dtype=torch.int32, device="cuda").to(torch.bfloat16)
    b_bf16 = torch.randint(
        -1, 2, (num_expert, weight_per_expert, k), dtype=torch.int32, device="cuda"
    ).to(torch.bfloat16)
    a_global_sf = a_bf16.abs().max().float() / (448 * 6)
    b_global_sf = b_bf16.abs().amax(dim=(1, 2)).float() / (448 * 6)
    a, a_sf = torch.ops.trtllm.fp4_quantize(a_bf16, 1 / a_global_sf, sf_vec_size, False)
    b, b_sf = torch.ops.trtllm.fp4_quantize(b_bf16, 1 / b_global_sf, sf_vec_size, False)
    inputs = [
        a.view(torch.float4_e2m1fn_x2),
        b.view(torch.float4_e2m1fn_x2),
        a_sf,
        b_sf.view(num_expert, weight_per_expert, k // sf_vec_size),
        a_global_sf * b_global_sf,
        torch.rand(m, num_expert, dtype=torch.float32, device="cuda") * 0.4 + 0.8,
        # |up * silu(gate)| <= k * k for entries in [-1, 1].
        torch.tensor([448 * 6 / k**2], dtype=torch.float32, device="cuda"),
    ]
    runner = CuteDSLNVFP4DenseGemmSwigluRunner(
        num_expert, weight_per_expert, torch.float4_e2m1fn_x2, sf_vec_size
    )
    padded_c, padded_sf = runner(inputs, tactic=((128, 256), (1, 4)))
    c, c_sf = runner(inputs, tactic=((128, 256), (1, 2)))

    assert torch.equal(padded_c.view(torch.uint8), c.view(torch.uint8))
    assert torch.equal(padded_sf, c_sf), (
        f"{(padded_sf != c_sf).sum().item()} scale-factor bytes differ"
    )


def nvfp4_dense_gemm_fc2_ref(
    a: torch.Tensor,
    b: torch.Tensor,
    a_sf: torch.Tensor,
    b_sf: torch.Tensor,
    alpha_scale: torch.Tensor,
    output_dtype: torch.dtype,
    expert_count: int,
    weight_per_expert: int,
    scaling_vector_size: int = 16,
) -> torch.Tensor:
    """Reference implementation for FC2 dense GEMM.

    For each expert, compute GEMM with corresponding A slice and B slice,
    multiply by alpha_scale, then accumulate results.

    C = sum_i(alpha_scale[:, i] * (A[:, i*wpe:(i+1)*wpe] @ B[:, i*wpe:(i+1)*wpe].T))

    Args:
        a: Input activation (M, K//2) in fp4 packed format, K = expert_count * weight_per_expert
        b: Weight tensor (N, K//2) in fp4 packed format
        a_sf: Scale factor for a (swizzled)
        b_sf: Scale factor for b (swizzled)
        alpha_scale: Per-token-per-expert scale (M, expert_count)
        output_dtype: Output data type
        expert_count: Number of experts
        weight_per_expert: Number of weights per expert
        scaling_vector_size: Vector size for block scaling

    Returns:
        Output tensor (M, N) in output_dtype
    """
    assert a.dtype == torch.float4_e2m1fn_x2
    assert b.dtype == torch.float4_e2m1fn_x2

    m = a.size(0)
    k = a.size(1) * 2
    n = b.size(0)

    # Unswizzle scale factors for slicing
    a_sf_unswizzled = unswizzle_sf(a_sf.view(-1), pad_up(m, 128), k)[:m, :]  # (m, scale_k)
    b_sf_unswizzled = unswizzle_sf(b_sf.view(-1), n, k)  # (n, scale_k)

    # Initialize output accumulator
    c_ref = torch.zeros(m, n, dtype=output_dtype, device=a.device)

    # For each expert, compute partial GEMM and accumulate
    wpe = weight_per_expert
    scale_wpe = wpe // scaling_vector_size
    alpha_one = torch.tensor([1.0], dtype=torch.float32, device=a.device)

    for expert_idx in range(expert_count):
        # Slice A for this expert (in packed fp4 format, so divide by 2)
        a_expert = a.view(torch.uint8)[
            :, expert_idx * wpe // 2 : (expert_idx + 1) * wpe // 2
        ].contiguous()
        a_sf_expert = a_sf_unswizzled[:, expert_idx * scale_wpe : (expert_idx + 1) * scale_wpe]
        a_sf_expert_swizzled = swizzle_sf(a_sf_expert.contiguous(), m, wpe)

        # Slice B for this expert
        b_expert = b.view(torch.uint8)[
            :, expert_idx * wpe // 2 : (expert_idx + 1) * wpe // 2
        ].contiguous()
        b_sf_expert = b_sf_unswizzled[:, expert_idx * scale_wpe : (expert_idx + 1) * scale_wpe]
        b_sf_expert_swizzled = swizzle_sf(b_sf_expert.contiguous(), n, wpe)

        # Compute GEMM for this expert
        c_expert = torch.ops.trtllm.nvfp4_gemm(
            a_expert,
            b_expert,
            a_sf_expert_swizzled,
            b_sf_expert_swizzled,
            alpha_one,
            output_dtype,
        )

        # Apply alpha_scale and accumulate
        c_ref += c_expert * alpha_scale[:, expert_idx : expert_idx + 1]

    return c_ref


@pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="This test is only supported on SM 100 and SM 103 GPUs",
)
@pytest.mark.parametrize("num_expert", [1, 4, 8, 32, 256])
@pytest.mark.parametrize("weight_per_expert", [256, 512, 1024])
@pytest.mark.parametrize("num_tokens", [1, 8, 127, 256])
@pytest.mark.parametrize("output_hidden_size", [256, 512, 2048])
def test_nvfp4_dense_gemm_fc2_blackwell(
    num_tokens: int, output_hidden_size: int, num_expert: int, weight_per_expert: int
):
    """Test Dense GEMM FC2 for MoE second projection.

    This test validates the FC2 dense GEMM kernel which:
    1. Performs GEMM: C = A @ B.T with per-token-per-expert alpha scaling
    2. Each token has independent alpha values for each expert
    """
    sf_vec_size = 16
    m = num_tokens
    k = num_expert * weight_per_expert  # Input dimension from FC1 output
    n = output_hidden_size  # Output hidden dimension

    # Create input tensors in bfloat16, then quantize to fp4
    a_bf16 = torch.randint(-5, 5, (m, k), dtype=torch.int32, device="cuda").to(torch.bfloat16)
    b_bf16 = torch.randint(-5, 5, (n, k), dtype=torch.int32, device="cuda").to(torch.bfloat16)

    # Compute global scale factors
    a_global_sf = a_bf16.abs().max().float() / (448 * 6)
    b_global_sf = b_bf16.abs().max().float() / (448 * 6)

    # Quantize to fp4
    a, a_sf = torch.ops.trtllm.fp4_quantize(a_bf16, 1 / a_global_sf, sf_vec_size, False)
    a = a.view(torch.float4_e2m1fn_x2)

    b, b_sf = torch.ops.trtllm.fp4_quantize(b_bf16, 1 / b_global_sf, sf_vec_size, False)
    b = b.view(torch.float4_e2m1fn_x2)

    # Create per-token-per-expert alpha scale (m, expert_count)
    # Each token has different alpha values for each expert
    alpha_scale = torch.rand(m, num_expert, dtype=torch.float32, device="cuda") * 2.0

    # Compute reference
    c_ref = nvfp4_dense_gemm_fc2_ref(
        a,
        b,
        a_sf,
        b_sf,
        alpha_scale,
        output_dtype=torch.bfloat16,
        expert_count=num_expert,
        weight_per_expert=weight_per_expert,
        scaling_vector_size=sf_vec_size,
    )

    # Call the kernel
    c = torch.ops.trtllm.cute_dsl_nvfp4_dense_gemm_fc2_blackwell(
        a,
        b,
        a_sf,
        b_sf,
        alpha_scale,
        expert_count=num_expert,
        weight_per_expert=weight_per_expert,
        output_dtype=torch.bfloat16,
        scaling_vector_size=sf_vec_size,
    )

    # Verify output shape
    assert c.shape == (m, n), f"Expected shape {(m, n)}, got {c.shape}"
    assert c.dtype == torch.bfloat16, f"Expected dtype bfloat16, got {c.dtype}"

    # Verify output values
    # Use relative tolerance for floating point comparison
    rtol = 0.1  # 10% relative tolerance
    atol = 0.05  # Small absolute tolerance for values near zero

    is_close = torch.isclose(c.float(), c_ref.float(), rtol=rtol, atol=atol)
    match_ratio = is_close.sum().item() / c.numel()

    assert match_ratio > 0.90, f"Only {match_ratio * 100:.2f}% elements match, expected >= 90%"
