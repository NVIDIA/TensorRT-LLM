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

import gc
import itertools
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Callable, Optional
from unittest.mock import Mock, patch

import pytest
import torch
from _torch.moe.moe_test_utils import MXFP8_FUSED_FC12_EXPECTED_SMS, requires_mxfp8_fused_fc12
from utils.util import check_accuracy

from tensorrt_llm._torch.autotuner import (
    AutoTuner,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
    autotune,
)
from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops
from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
    SITU_BETA_DISABLED,
    SWIGLU_LIMIT_SCALAR_DISABLED,
    GroupedGemmInputsHelper,
    _get_sm107_nvfp4_default_mma_config,
)
from tensorrt_llm._torch.cute_dsl_utils import (
    IS_CUTLASS_DSL_AVAILABLE,
    IS_CUTLASS_DSL_MXFP8_FUSED_FC12_BLACKWELL_AVAILABLE,
    IS_CUTLASS_DSL_MXFP8_FUSED_FC12_RUBIN_AVAILABLE,
    IS_CUTLASS_DSL_RUBIN_AVAILABLE,
)
from tensorrt_llm._torch.locality_domain.autotune import LocalityDomainConcurrentTunableRunner
from tensorrt_llm._torch.locality_domain_utils import (
    end_for_all_locality_domain,
    get_locality_domain_stream,
    is_locality_domain_enabled,
    locality_domain_device,
    start_for_all_locality_domain,
)
from tensorrt_llm._torch.moe.core.cutedsl import output as cutedsl_output
from tensorrt_llm._torch.moe.core.cutedsl.autotune import runners as cutedsl_runners
from tensorrt_llm._torch.moe.core.cutedsl.autotune.capture import _runner_tactics_match_tile_size
from tensorrt_llm._torch.moe.core.cutedsl.autotune.runners import nvfp4 as nvfp4_runners
from tensorrt_llm._torch.moe.fused_moe.cutedsl import (
    TrtllmCutedslFusedFc12Mxfp8Impl,
    TrtllmCutedslGroupedGemmBf16Impl,
    TrtllmCutedslGroupedGemmNvfp4Impl,
)
from tensorrt_llm._torch.moe.fused_moe.fused_moe_cute_dsl import CuteDslFusedMoE
from tensorrt_llm._torch.moe.fused_moe.quantization import (
    MXFP8CutlassFusedMoEMethod,
    interleave_gate_and_linear,
    interleave_linear_and_gate,
)
from tensorrt_llm._torch.nccl_window_graph import defer_capture_gc
from tensorrt_llm._torch.utils import (
    ActivationType,
    Fp4QuantizedTensor,
    is_gated_activation,
    relu2,
    swizzle_sf,
    unswizzle_sf,
)
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.models.modeling_utils import QuantAlgo


def _nvfp4_quantize_fp32_ref(
    x: torch.Tensor, inverse_global_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize without the BF16 rounding absent from the fused FP32 epilogue."""
    m, n = x.shape
    blocks = x.reshape(m, n // 16, 16)
    scales = (blocks.abs().amax(dim=-1) / 6 * inverse_global_scale).to(torch.float8_e4m3fn)
    inverse_scales = (inverse_global_scale / scales.float()).clamp(
        max=torch.finfo(torch.float32).max
    )
    normalized = (blocks * inverse_scales.unsqueeze(-1)).reshape(m, n)
    magnitudes = normalized.abs().contiguous()
    # E2M1 magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4, 6. At midpoint ties,
    # choose the even code, matching round-to-nearest-even conversion.
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device)
    codes = torch.bucketize(magnitudes, midpoints)
    for index in (1, 3, 5):
        codes += (magnitudes == midpoints[index]).to(codes.dtype)
    codes = codes.to(torch.uint8) | (torch.signbit(normalized).to(torch.uint8) << 3)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed, swizzle_sf(scales.view(torch.uint8), m, n)


def swiglu_ref(x: torch.Tensor, swiglu_limit: float = float("inf")) -> torch.Tensor:
    x, gate = x.chunk(2, dim=-1)
    if swiglu_limit != float("inf"):
        gate = gate.clamp(max=swiglu_limit)
        x = x.clamp(min=-swiglu_limit, max=swiglu_limit)
    return x * torch.nn.functional.silu(gate)


# Kimi K3 SiTU constants; deliberately non-unit and unequal, so that a swapped
# beta / linear_beta or a dropped constant cannot pass the test.
SITU_BETA = 2.5
SITU_LINEAR_BETA = 0.7


def situ_ref(
    x: torch.Tensor, beta: float = SITU_BETA, linear_beta: float = SITU_LINEAR_BETA
) -> torch.Tensor:
    """SiTU reference, in this kernel's ``[linear | gate]`` chunk order.

    ``tensorrt_llm._torch.modules.kimi_k3_moe._mlp.SituAndMul`` is the golden
    definition, but it consumes the model's ``[gate | up]`` packing -- the two
    halves in the opposite order from ``swiglu_ref`` and from the interleaved
    FC1 weight this kernel reads. Keep the order explicit: silently swapping
    the halves still produces plausible-looking numbers.
    """
    up, gate = x.chunk(2, dim=-1)
    gate = gate.to(torch.float32)
    up = up.to(torch.float32)
    situ_a = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    up = linear_beta * torch.tanh(up / linear_beta)
    return (situ_a * up).to(x.dtype)


def apply_activation_ref(
    x: torch.Tensor, activation_type: ActivationType, swiglu_limit: float = float("inf")
) -> torch.Tensor:
    if activation_type == ActivationType.Swiglu:
        return swiglu_ref(x, swiglu_limit)
    if activation_type == ActivationType.Relu2:
        return relu2(x)
    if activation_type == ActivationType.SiTu:
        return situ_ref(x)
    raise ValueError(f"Unsupported activation_type: {activation_type}")


def cute_dsl_nvfp4_grouped_gemm_ref(
    a: torch.Tensor,
    b: torch.Tensor,
    a_sf: torch.Tensor,
    b_sf: torch.Tensor,
    alpha: torch.Tensor,
    tile_idx_to_group_idx: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    tile_size: int,
    output_dtype: torch.dtype,
    scaling_vector_size: int = 16,
):
    assert a.dtype == torch.float4_e2m1fn_x2
    assert a.dim() == 2
    assert b.dtype == torch.float4_e2m1fn_x2
    assert b.dim() == 3
    assert a_sf.dtype == torch.uint8
    assert a_sf.dim() == 1
    assert b_sf.dtype == torch.uint8
    assert b_sf.dim() == 3
    assert alpha.dtype == torch.float32
    assert alpha.dim() == 1

    m, k = a.size(0), a.size(1) * 2
    num_groups, n = b.size(0), b.size(1)
    scale_k = k // scaling_vector_size
    assert m % tile_size == 0
    assert k % (scaling_vector_size * 4) == 0
    assert b.size(2) * 2 == k
    assert a_sf.size(0) == m * scale_k
    assert b_sf.size(0) == num_groups
    assert b_sf.size(1) == n
    assert b_sf.size(2) == scale_k
    assert alpha.size(0) == num_groups

    num_tiles = m // tile_size
    assert tile_idx_to_group_idx.dtype == torch.int32
    assert tile_idx_to_group_idx.size() == (num_tiles,)
    assert num_non_exiting_tiles.dtype == torch.int32
    assert num_non_exiting_tiles.size() == (1,)

    num_tiles_per_expert = torch.bincount(
        tile_idx_to_group_idx[: num_non_exiting_tiles[0].item()], minlength=num_groups
    )
    offsets = [0] + num_tiles_per_expert.cumsum(dim=0).tolist()

    ref = torch.empty(m, n, dtype=output_dtype, device="cuda")
    for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        if end <= start:
            continue
        a_sliced = a[start * tile_size : end * tile_size]
        a_sf_sliced = a_sf[
            start * tile_size * k // scaling_vector_size : end
            * tile_size
            * k
            // scaling_vector_size
        ]
        ref[start * tile_size : end * tile_size] = torch.ops.trtllm.nvfp4_gemm(
            a_sliced.view(torch.uint8),
            b[i].view(torch.uint8),
            a_sf_sliced,
            b_sf[i],
            alpha[i],
            output_dtype,
        )

    return ref


@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize("ep_size", [1, 8, 32])
@pytest.mark.parametrize("top_k", [1, 2, 6, 8])
def test_grouped_gemm_inputs_helper(top_k: int, ep_size: int, tile_size: int):
    num_experts = 256
    num_local_experts = num_experts // ep_size

    helper = GroupedGemmInputsHelper(num_experts, top_k, num_local_experts, 0, tile_size)
    max_num_tokens = 8192
    num_tokens_list = list(range(1, max_num_tokens + 1))
    max_num_permuted_tokens_list = [helper.get_max_num_permuted_tokens(x) for x in num_tokens_list]
    num_inferred_tokens_list = [helper.infer_num_tokens(x) for x in max_num_permuted_tokens_list]

    for i in range(max_num_tokens):
        assert num_inferred_tokens_list[i] >= num_tokens_list[i]
        assert num_inferred_tokens_list[i] < num_tokens_list[i] + tile_size
        if i > 0:
            assert num_inferred_tokens_list[i] >= num_inferred_tokens_list[i - 1]

    buckets = helper.gen_tuning_buckets(max_num_permuted_tokens_list[-1])
    assert set([helper.map_to_tuning_buckets(x) for x in max_num_permuted_tokens_list]) == set(
        buckets
    )


@pytest.mark.parametrize("tile_size", [128, 256])
def test_grouped_gemm_inputs_helper_fixed_expert_capacity(tile_size: int):
    helper = GroupedGemmInputsHelper(
        num_experts=256,
        top_k=1,
        num_local_experts=8,
        local_expert_offset=0,
        tile_size=tile_size,
    )

    assert helper.get_expert_capacity_num_permuted_tokens(1) == 8 * tile_size
    assert helper.get_expert_capacity_num_permuted_tokens(tile_size) == 8 * tile_size
    assert helper.get_expert_capacity_num_permuted_tokens(tile_size + 1) == 16 * tile_size
    rows = 8 * (tile_size + 1)
    assert helper.map_to_expert_capacity_tuning_bucket(rows) == 8 * tile_size
    assert helper.gen_expert_capacity_tuning_buckets(rows)[-1] == 8 * tile_size
    input_shapes = [torch.Size([1])] * 5 + [torch.Size([rows])]
    assert helper.infer_shape_padded_rows_from_input5(input_shapes) == 16 * tile_size
    with pytest.raises(ValueError, match="capacity must be positive"):
        helper.get_expert_capacity_num_permuted_tokens(0)


@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize("ep_size", [1, 8, 32])
@pytest.mark.parametrize("top_k", [1, 2, 8])
@pytest.mark.parametrize("num_tokens", [128, 515, 1024, 8192])
def test_moe_sort(num_tokens: int, top_k: int, ep_size: int, tile_size: int):
    num_experts = 256
    num_local_experts = num_experts // ep_size

    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    token_final_scales, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    token_final_scales = token_final_scales.softmax(dim=-1).to(torch.bfloat16)

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_local_experts,
        tile_tokens_dim=tile_size,
    )

    num_tokens_per_expert = torch.bincount(token_selected_experts.flatten(), minlength=num_experts)
    num_tokens_per_expert = num_tokens_per_expert[:num_local_experts]
    num_tiles_per_expert = (num_tokens_per_expert + tile_size - 1) // tile_size
    num_tokens_per_expert = num_tokens_per_expert.cpu()
    num_tiles_per_expert = num_tiles_per_expert.cpu()

    helper = GroupedGemmInputsHelper(num_experts, top_k, num_local_experts, 0, tile_size)
    max_num_tiles = helper.get_max_num_tiles(num_tokens)
    max_num_permuted_tokens = helper.get_max_num_permuted_tokens(num_tokens)
    num_valid_tiles = num_tiles_per_expert.sum().item()
    num_valid_permuted_tokens = num_valid_tiles * tile_size
    assert 0 <= num_valid_tiles <= max_num_tiles
    assert 0 <= num_valid_permuted_tokens <= max_num_permuted_tokens

    tile_idx_to_group_idx = tile_idx_to_group_idx.cpu()
    tile_idx_to_mn_limit = tile_idx_to_mn_limit.cpu()
    assert tile_idx_to_group_idx.size() == (max_num_tiles,)
    assert tile_idx_to_mn_limit.size() == (max_num_tiles,)
    tile_idx = 0
    for expert_idx in range(num_local_experts):
        num_remaining_tokens = num_tokens_per_expert[expert_idx].item()
        for i in range(num_tiles_per_expert[expert_idx].item()):
            mn_limit = tile_idx * tile_size
            if i < num_tiles_per_expert[expert_idx].item() - 1:
                assert num_remaining_tokens > tile_size
                num_remaining_tokens -= tile_size
                mn_limit += tile_size
            else:
                assert 0 < num_remaining_tokens <= tile_size
                mn_limit += num_remaining_tokens
            assert tile_idx_to_group_idx[tile_idx].item() == expert_idx
            assert tile_idx_to_mn_limit[tile_idx].item() == mn_limit
            tile_idx += 1

    token_selected_experts = token_selected_experts.cpu()
    expanded_idx_to_permuted_idx = expanded_idx_to_permuted_idx.cpu()
    permuted_idx_to_expanded_idx = permuted_idx_to_expanded_idx.cpu()
    assert expanded_idx_to_permuted_idx.size() == (num_tokens, top_k)
    assert permuted_idx_to_expanded_idx.size() == (max_num_permuted_tokens,)
    for i in range(num_tokens):
        for k in range(top_k):
            expert_idx = token_selected_experts[i, k].item()
            expanded_idx = i * top_k + k
            permuted_idx = expanded_idx_to_permuted_idx[i, k].item()
            if expert_idx >= num_local_experts:
                assert permuted_idx == -1
            else:
                assert permuted_idx >= 0
                assert permuted_idx_to_expanded_idx[permuted_idx].item() == expanded_idx
                tile_idx = permuted_idx // tile_size
                assert tile_idx_to_group_idx[tile_idx].item() == expert_idx

    for i in range(num_valid_permuted_tokens):
        tile_idx = i // tile_size
        if i < tile_idx_to_mn_limit[tile_idx].item():
            expanded_idx = permuted_idx_to_expanded_idx[i].item()
            token_idx = expanded_idx // top_k
            topk_idx = expanded_idx % top_k
            assert expanded_idx_to_permuted_idx[token_idx, topk_idx].item() == i

    assert total_num_padded_tokens.size() == (1,)
    assert total_num_padded_tokens[0].item() == num_valid_permuted_tokens
    assert num_non_exiting_tiles.size() == (1,)
    assert num_non_exiting_tiles[0].item() == num_valid_tiles


@pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="This test is only supported on SM 100 and SM 103 GPUs",
)
@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="cutlass-dsl is not available")
@pytest.mark.parametrize("tile_size", [128, 256])
def test_count_native_cutedsl_matches_legacy_sort_bitwise(tile_size: int):
    """Exercise count-native FC1/FC2 against the legacy sort path on the GPU."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner,
        Sm100BlockScaledContiguousGroupedGemmFinalizeFusionRunner,
    )

    torch.manual_seed(20260727 + tile_size)
    sf_vec_size = 16
    ep_size = 32
    num_local_experts = 4
    num_experts = ep_size * num_local_experts
    capacity = tile_size + 1
    hidden_size = 4096
    interm_size = 256
    counts = torch.tensor(
        [0, 1, tile_size, capacity],
        dtype=torch.int32,
        device="cuda",
    )
    num_input_rows = num_local_experts * capacity

    row_in_expert = torch.arange(capacity, dtype=torch.int32, device="cuda")
    mask = row_in_expert.unsqueeze(0) < counts.unsqueeze(1)
    local_slots = torch.arange(num_local_experts, dtype=torch.int32, device="cuda").unsqueeze(1)
    token_selected_slots = torch.where(mask, local_slots, num_experts).reshape(-1, 1)
    token_final_scales = torch.ones_like(token_selected_slots, dtype=torch.float32)

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        _,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_slots,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=1,
        local_expert_offset=0,
        local_num_experts=num_local_experts,
        tile_tokens_dim=tile_size,
    )

    input_bf16 = torch.randint(
        -2,
        3,
        (num_input_rows, hidden_size),
        dtype=torch.int32,
        device="cuda",
    ).to(torch.bfloat16)
    fc1_weight_bf16 = torch.randint(
        -2,
        3,
        (num_local_experts, 2 * interm_size, hidden_size),
        dtype=torch.int32,
        device="cuda",
    ).to(torch.bfloat16)

    input_global_sf = input_bf16.abs().max().float() / (448 * 6)
    input_fp4, input_sf_swizzled = torch.ops.trtllm.fp4_quantize(
        input_bf16,
        1 / input_global_sf,
        sf_vec_size,
        False,
    )
    input_fp4 = input_fp4.view(torch.float4_e2m1fn_x2)
    padded_input_rows = (num_input_rows + 127) // 128 * 128
    input_sf = unswizzle_sf(
        input_sf_swizzled,
        padded_input_rows,
        hidden_size,
        sf_vec_size,
    )[:num_input_rows]

    fc1_weight_global_sf = fc1_weight_bf16.abs().amax(dim=(1, 2)).float() / (448 * 6)
    fc1_weight_fp4, fc1_weight_sf = torch.ops.trtllm.fp4_quantize(
        fc1_weight_bf16,
        1 / fc1_weight_global_sf,
        sf_vec_size,
        False,
    )
    fc1_weight_fp4 = fc1_weight_fp4.view(torch.float4_e2m1fn_x2)
    fc1_weight_sf = fc1_weight_sf.view(
        num_local_experts,
        2 * interm_size,
        hidden_size // sf_vec_size,
    )
    fc1_weight_fp4 = interleave_linear_and_gate(
        fc1_weight_fp4.view(torch.uint8),
        group_size=64,
        dim=1,
    ).view(torch.float4_e2m1fn_x2)
    fc1_weight_sf = unswizzle_sf(
        fc1_weight_sf,
        2 * interm_size,
        hidden_size,
        sf_vec_size,
    ).view(num_local_experts, 2 * interm_size, hidden_size // sf_vec_size)
    fc1_weight_sf = interleave_linear_and_gate(fc1_weight_sf, group_size=64, dim=1)
    fc1_weight_sf = swizzle_sf(
        fc1_weight_sf,
        2 * interm_size,
        hidden_size,
        sf_vec_size,
    ).view(num_local_experts, 2 * interm_size, hidden_size // sf_vec_size)
    fc1_alpha = input_global_sf * fc1_weight_global_sf
    fc2_input_global_sf = torch.tensor([1.0], dtype=torch.float32, device="cuda")

    direct_fc1_runner = Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner(
        num_experts=num_experts,
        top_k=1,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        scaling_vector_size=sf_vec_size,
        activation_type=ActivationType.Swiglu,
    )
    count_native_fc1_runner = Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner(
        num_experts=num_experts,
        top_k=1,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        scaling_vector_size=sf_vec_size,
        activation_type=ActivationType.Swiglu,
        use_expert_counts=True,
    )
    direct_fc1_inputs = [
        input_fp4,
        fc1_weight_fp4,
        input_sf,
        fc1_weight_sf,
        fc1_alpha,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        fc2_input_global_sf,
    ]
    count_native_fc1_inputs = [
        input_fp4,
        fc1_weight_fp4,
        input_sf,
        fc1_weight_sf,
        fc1_alpha,
        counts,
        counts,
        counts,
        counts,
        fc2_input_global_sf,
    ]
    direct_fc1, direct_fc1_sf = direct_fc1_runner.forward(direct_fc1_inputs, tactic=None)
    count_native_fc1, count_native_fc1_sf = count_native_fc1_runner.forward(
        count_native_fc1_inputs,
        tactic=None,
    )

    max_num_permuted_tokens = permuted_idx_to_expanded_idx.numel()
    row_indices = torch.arange(max_num_permuted_tokens, device="cuda")
    valid_rows = row_indices < tile_idx_to_mn_limit[row_indices // tile_size]
    assert valid_rows.any()

    fc2_weight_bf16 = torch.randint(
        -2,
        3,
        (num_local_experts, hidden_size, interm_size),
        dtype=torch.int32,
        device="cuda",
    ).to(torch.bfloat16)
    fc2_weight_global_sf = fc2_weight_bf16.abs().amax(dim=(1, 2)).float() / (448 * 6)
    fc2_weight_fp4, fc2_weight_sf = torch.ops.trtllm.fp4_quantize(
        fc2_weight_bf16,
        1 / fc2_weight_global_sf,
        sf_vec_size,
        False,
    )
    fc2_weight_fp4 = fc2_weight_fp4.view(torch.float4_e2m1fn_x2)
    fc2_weight_sf = fc2_weight_sf.view(
        num_local_experts,
        hidden_size,
        interm_size // sf_vec_size,
    )
    fc2_alpha = fc2_input_global_sf * fc2_weight_global_sf
    direct_output = torch.full(
        (num_input_rows, hidden_size),
        3.25,
        dtype=torch.bfloat16,
        device="cuda",
    )
    count_native_output = direct_output.clone()
    torch.ops.trtllm.moe_output_memset_inplace(
        input=direct_output,
        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
        num_non_exiting_tiles=num_non_exiting_tiles,
        tile_tokens_dim=tile_size,
        top_k=1,
        ep_size=ep_size,
        enable_alltoall=True,
    )
    torch.ops.trtllm.moe_output_memset_from_expert_counts_inplace(
        input=count_native_output,
        expert_counts=counts,
        expert_capacity=capacity,
        ep_size=ep_size,
        enable_alltoall=True,
    )
    assert torch.equal(direct_output, count_native_output)

    direct_fc2_runner = Sm100BlockScaledContiguousGroupedGemmFinalizeFusionRunner(
        num_experts=num_experts,
        top_k=1,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        output_dtype=torch.bfloat16,
        scaling_vector_size=sf_vec_size,
    )
    count_native_fc2_runner = Sm100BlockScaledContiguousGroupedGemmFinalizeFusionRunner(
        num_experts=num_experts,
        top_k=1,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        output_dtype=torch.bfloat16,
        scaling_vector_size=sf_vec_size,
        use_expert_counts=True,
    )
    direct_fc2_inputs = [
        direct_fc1,
        fc2_weight_fp4,
        direct_fc1_sf,
        fc2_weight_sf,
        fc2_alpha,
        direct_output,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        token_final_scales,
    ]
    count_native_fc2_inputs = [
        count_native_fc1,
        fc2_weight_fp4,
        count_native_fc1_sf,
        fc2_weight_sf,
        fc2_alpha,
        count_native_output,
        counts,
        counts,
        counts,
        counts,
        token_final_scales,
    ]
    direct_fc2_runner.forward(direct_fc2_inputs, tactic=None)
    count_native_fc2_runner.forward(count_native_fc2_inputs, tactic=None)
    torch.cuda.synchronize()

    assert torch.equal(direct_output, count_native_output)


@pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="This test is only supported on SM 100 and SM 103 GPUs",
)
@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="cutlass-dsl is not available")
def test_grouped_gemm_runners_build_from_shapes_the_kernels_they_run(monkeypatch):
    """The gather (FC1) and finalize (FC2) runners compile from meta tensors of their inputs, as a
    worker process builds them (``TunableRunner.builds_from_shapes``), the kernels their calls
    run: the calls compile nothing, and their outputs are bitwise those of kernels compiled from
    the inputs themselves."""
    from tensorrt_llm._torch.autotuner import _TensorSpec
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner,
        Sm100BlockScaledContiguousGroupedGemmFinalizeFusionRunner,
    )

    torch.manual_seed(0)
    tile_size, sf_vec_size, top_k, num_experts = 128, 16, 1, 8
    num_tokens, hidden_size, interm_size = 256, 4096, 256
    token_final_scales, token_selected_experts = torch.randn(
        num_tokens, num_experts, device="cuda"
    ).topk(top_k, dim=-1)
    token_final_scales = token_final_scales.softmax(dim=-1)
    tile_idx_to_group_idx, tile_idx_to_mn_limit, _, permuted_idx_to_expanded_idx, _, num_tiles = (
        torch.ops.trtllm.moe_sort(
            token_selected_experts=token_selected_experts.to(torch.int32),
            token_final_scales=token_final_scales,
            num_experts=num_experts,
            top_k=top_k,
            local_expert_offset=0,
            local_num_experts=num_experts,
            tile_tokens_dim=tile_size,
        )
    )
    routing = [tile_idx_to_group_idx, tile_idx_to_mn_limit, permuted_idx_to_expanded_idx, num_tiles]
    rows = permuted_idx_to_expanded_idx.numel()
    row_indices = torch.arange(rows, device="cuda")
    valid_rows = row_indices < tile_idx_to_mn_limit[row_indices // tile_size]

    # Small values (0, +-0.5, +-1 in e2m1) and unit scales keep every output finite.
    codes = torch.tensor([0, 1, 2, 9, 10], dtype=torch.uint8, device="cuda")

    def fp4(*shape):
        nibbles = codes[torch.randint(0, len(codes), (*shape, 2), device="cuda")]
        return (nibbles[..., 0] | nibbles[..., 1] << 4).view(torch.float4_e2m1fn_x2)

    def sf(*shape):
        return torch.full(shape, 0x38, dtype=torch.uint8, device="cuda")  # 1.0 in e4m3

    alpha = torch.full((num_experts,), 1 / 64, device="cuda")
    fc1_inputs = [
        fp4(num_tokens, hidden_size // 2),
        fp4(num_experts, 2 * interm_size, hidden_size // 2),
        sf(num_tokens, hidden_size // sf_vec_size),
        sf(num_experts, 2 * interm_size, hidden_size // sf_vec_size),
        alpha,
        *routing,
        torch.ones(1, device="cuda"),
    ]
    fc2_weight = fp4(num_experts, hidden_size, interm_size // 2)
    fc2_weight_sf = sf(num_experts, hidden_size, interm_size // sf_vec_size)
    runner_args = dict(
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        scaling_vector_size=sf_vec_size,
    )
    fc1 = Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner(**runner_args)
    fc2 = Sm100BlockScaledContiguousGroupedGemmFinalizeFusionRunner(
        output_dtype=torch.bfloat16, **runner_args
    )

    def fc2_inputs(c, c_sf, output):
        return [c, fc2_weight, c_sf, fc2_weight_sf, alpha, output, *routing, token_final_scales]

    def run():
        c, c_sf = fc1.forward(fc1_inputs, tactic=None)
        output = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
        fc2.forward(fc2_inputs(c, c_sf, output), tactic=None)
        torch.cuda.synchronize()
        return c.view(torch.uint8)[valid_rows], output

    def kernels():
        return [len(type(runner).kernel_cache) for runner in (fc1, fc2)]

    def meta(tensor):
        return _TensorSpec.make_meta(_TensorSpec.of(tensor, keep_values=False))

    for runner in (fc1, fc2):
        monkeypatch.setattr(type(runner), "kernel_cache", {})
    fc1.build([meta(t) for t in fc1_inputs])
    c = torch.empty(rows, interm_size // 2, dtype=torch.uint8, device="meta")
    c_sf = torch.empty(rows * interm_size // sf_vec_size, dtype=torch.uint8, device="meta")
    output = torch.empty(num_tokens, hidden_size, dtype=torch.bfloat16, device="meta")
    fc2_meta = fc2_inputs(c.view(torch.float4_e2m1fn_x2), c_sf, output)
    fc2.build([meta(t) for t in fc2_meta])
    assert kernels() == [1, 1]
    built_from_shapes = run()
    assert kernels() == [1, 1]

    for runner in (fc1, fc2):
        monkeypatch.setattr(type(runner), "kernel_cache", {})
    compiled_here = run()
    assert all(torch.equal(a, b) for a, b in zip(built_from_shapes, compiled_here))


@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize("top_k", [1, 2, 8])
@pytest.mark.parametrize("num_tokens", [128, 515, 1024])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float8", "float4"])
def test_moe_permute(dtype: str, num_tokens: int, top_k: int, tile_size: int):
    sf_vec_size = 16
    hidden_size = 4096
    num_experts = 256
    num_local_experts = num_experts // 32
    x = torch.randint(-100, 100, (num_tokens, hidden_size), dtype=torch.int32, device="cuda")
    x_sf = None
    if dtype == "float4":
        x = x[:, : hidden_size // 2].to(torch.int8).view(torch.float4_e2m1fn_x2)
        x_sf = torch.randint(
            -100, 100, (num_tokens, hidden_size // sf_vec_size), dtype=torch.int32, device="cuda"
        )
        x_sf = x_sf.to(torch.float8_e4m3fn).view(torch.uint8)
    elif dtype == "float8":
        x = x.to(torch.float8_e4m3fn)
    else:
        x = x.to(getattr(torch, dtype))

    helper = GroupedGemmInputsHelper(num_experts, top_k, num_local_experts, 0, tile_size)
    max_num_tiles = helper.get_max_num_tiles(num_tokens)
    max_num_permuted_tokens = helper.get_max_num_permuted_tokens(num_tokens)
    tile_idx_to_mn_limit = (
        torch.arange(1, max_num_tiles + 1, dtype=torch.int32, device="cuda") * tile_size
    )
    permuted_idx_to_expanded_idx = torch.randint(
        0, num_tokens * top_k, (max_num_permuted_tokens,), dtype=torch.int32, device="cuda"
    )
    num_non_exiting_tiles_val = (num_tokens * top_k + tile_size - 1) // tile_size
    num_non_exiting_tiles = torch.tensor(
        [num_non_exiting_tiles_val], dtype=torch.int32, device="cuda"
    )
    permuted_x, permuted_sf = torch.ops.trtllm.moe_permute(
        x,
        x_sf,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        tile_size,
        top_k,
    )
    if dtype == "float4":
        assert permuted_sf is not None
        permuted_sf = unswizzle_sf(permuted_sf, max_num_permuted_tokens, hidden_size, sf_vec_size)
    else:
        assert permuted_sf is None

    for i in range(max_num_permuted_tokens):
        if i >= num_non_exiting_tiles_val * tile_size:
            break
        expanded_idx = permuted_idx_to_expanded_idx[i].item()
        if expanded_idx < 0:
            continue
        token_idx = expanded_idx // top_k
        if dtype == "float4":
            torch.testing.assert_close(
                permuted_x[i].view(torch.uint8), x[token_idx].view(torch.uint8)
            )
            torch.testing.assert_close(permuted_sf[i], x_sf[token_idx])
        else:
            torch.testing.assert_close(permuted_x[i], x[token_idx])


@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize("top_k", [1, 2, 8])
@pytest.mark.parametrize("num_tokens", [128, 515, 1024])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_moe_unpermute(dtype: str, num_tokens: int, top_k: int, tile_size: int):
    dtype = getattr(torch, dtype)
    hidden_size = 4096
    num_experts = 256
    num_local_experts = num_experts // 32
    helper = GroupedGemmInputsHelper(num_experts, top_k, num_local_experts, 0, tile_size)
    max_num_permuted_tokens = helper.get_max_num_permuted_tokens(num_tokens)
    permuted_x = torch.randint(
        -100, 100, (max_num_permuted_tokens, hidden_size), dtype=torch.int32, device="cuda"
    ).to(dtype)

    expanded_idx_to_permuted_idx = torch.randint(
        0, max_num_permuted_tokens, (num_tokens, top_k), dtype=torch.int32, device="cuda"
    )
    topk_scales = torch.randn(num_tokens, top_k, dtype=torch.float32, device="cuda").softmax(dim=-1)
    x = torch.ops.trtllm.moe_unpermute(permuted_x, expanded_idx_to_permuted_idx, topk_scales)

    x_ref = (
        (permuted_x[expanded_idx_to_permuted_idx] * topk_scales.unsqueeze(-1)).sum(dim=1).to(dtype)
    )
    torch.testing.assert_close(x, x_ref)


@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize("ep_size", [1, 8, 32])
@pytest.mark.parametrize("top_k", [1, 2, 8])
@pytest.mark.parametrize("num_tokens", [128, 515, 1024])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_moe_output_memset_inplace(
    dtype: str, num_tokens: int, top_k: int, ep_size: int, tile_size: int
):
    dtype = getattr(torch, dtype)
    hidden_size = 4096
    num_experts = 256
    num_local_experts = num_experts // ep_size
    enable_alltoall = True

    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    token_final_scales, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    token_final_scales = token_final_scales.softmax(dim=-1).to(torch.float32)

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_local_experts,
        tile_tokens_dim=tile_size,
    )

    x = torch.ones(num_tokens, hidden_size, dtype=dtype, device="cuda")
    torch.ops.trtllm.moe_output_memset_inplace(
        x,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        tile_size,
        top_k,
        ep_size,
        enable_alltoall=enable_alltoall,
    )
    x_ref = torch.zeros_like(x)
    if enable_alltoall and ep_size > top_k:
        x_ref[(expanded_idx_to_permuted_idx < 0).all(dim=-1)] = 1
    torch.testing.assert_close(x, x_ref)


@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize("top_k", [1, 2, 8])
@pytest.mark.parametrize("num_tokens", [128, 515, 1024])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_moe_swiglu(dtype: str, num_tokens: int, top_k: int, tile_size: int):
    dtype = getattr(torch, dtype)
    interm_size = 4096
    num_experts = 256
    num_local_experts = num_experts // 32
    helper = GroupedGemmInputsHelper(num_experts, top_k, num_local_experts, 0, tile_size)
    max_num_tiles = helper.get_max_num_tiles(num_tokens)
    max_num_permuted_tokens = helper.get_max_num_permuted_tokens(num_tokens)

    x = torch.randint(
        -100, 100, (max_num_permuted_tokens, interm_size * 2), dtype=torch.int32, device="cuda"
    ).to(dtype)
    tile_idx_to_mn_limit = (
        torch.arange(1, max_num_tiles + 1, dtype=torch.int32, device="cuda") * tile_size
    )
    num_non_exiting_tiles_val = (num_tokens * top_k + tile_size - 1) // tile_size
    num_non_exiting_tiles = torch.tensor(
        [num_non_exiting_tiles_val], dtype=torch.int32, device="cuda"
    )
    num_permuted_tokens = num_non_exiting_tiles_val * tile_size

    y = torch.ops.trtllm.moe_swiglu(x, tile_idx_to_mn_limit, num_non_exiting_tiles, tile_size)
    y_ref = swiglu_ref(x)
    torch.testing.assert_close(y[:num_permuted_tokens], y_ref[:num_permuted_tokens])


@pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="This test is only supported on SM 100 and SM 103 GPUs",
)
@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize("top_k", [1, 2, 8])
@pytest.mark.parametrize("num_tokens", [128, 515, 1024])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_moe_swiglu_nvfp4_quantize(dtype: str, num_tokens: int, top_k: int, tile_size: int):
    dtype = getattr(torch, dtype)
    sf_vec_size = 16
    interm_size = 4096
    num_experts = 256
    num_local_experts = num_experts // 32
    helper = GroupedGemmInputsHelper(num_experts, top_k, num_local_experts, 0, tile_size)
    max_num_tiles = helper.get_max_num_tiles(num_tokens)
    max_num_permuted_tokens = helper.get_max_num_permuted_tokens(num_tokens)

    x = torch.randint(
        -100, 100, (max_num_permuted_tokens, interm_size * 2), dtype=torch.int32, device="cuda"
    ).to(dtype)
    tile_idx_to_mn_limit = (
        torch.arange(1, max_num_tiles + 1, dtype=torch.int32, device="cuda") * tile_size
    )
    num_non_exiting_tiles_val = (num_tokens * top_k + tile_size - 1) // tile_size
    num_non_exiting_tiles = torch.tensor(
        [num_non_exiting_tiles_val], dtype=torch.int32, device="cuda"
    )
    num_permuted_tokens = num_non_exiting_tiles_val * tile_size

    global_sf = swiglu_ref(x).abs().max().float() / (448 * 6)
    global_sf = 1 / global_sf
    y, y_sf = torch.ops.trtllm.moe_swiglu_nvfp4_quantize(
        x, global_sf, tile_idx_to_mn_limit, num_non_exiting_tiles, tile_size
    )
    y_ref, y_sf_ref = torch.ops.trtllm.fp4_quantize(swiglu_ref(x), global_sf, sf_vec_size, False)
    match_ratio = (
        y[:num_permuted_tokens].view(torch.uint8) == y_ref[:num_permuted_tokens]
    ).sum().item() / y[:num_permuted_tokens].numel()
    assert match_ratio > 0.999

    num_sf_elements = num_permuted_tokens * interm_size // sf_vec_size
    match_ratio = (
        y_sf[:num_sf_elements] == y_sf_ref[:num_sf_elements]
    ).sum().item() / num_sf_elements
    assert match_ratio > 0.999


@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize("top_k", [1, 2, 8])
@pytest.mark.parametrize("num_tokens", [128, 515, 1024])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_moe_gelu(dtype: str, num_tokens: int, top_k: int, tile_size: int):
    dtype = getattr(torch, dtype)
    interm_size = 4096
    num_experts = 256
    num_local_experts = num_experts // 32
    helper = GroupedGemmInputsHelper(num_experts, top_k, num_local_experts, 0, tile_size)
    max_num_tiles = helper.get_max_num_tiles(num_tokens)
    max_num_permuted_tokens = helper.get_max_num_permuted_tokens(num_tokens)

    x = torch.randint(
        -100, 100, (max_num_permuted_tokens, interm_size), dtype=torch.int32, device="cuda"
    ).to(dtype)
    tile_idx_to_mn_limit = (
        torch.arange(1, max_num_tiles + 1, dtype=torch.int32, device="cuda") * tile_size
    )
    num_non_exiting_tiles_val = (num_tokens * top_k + tile_size - 1) // tile_size
    num_non_exiting_tiles = torch.tensor(
        [num_non_exiting_tiles_val], dtype=torch.int32, device="cuda"
    )
    num_permuted_tokens = num_non_exiting_tiles_val * tile_size

    y = torch.ops.trtllm.moe_gelu(x, tile_idx_to_mn_limit, num_non_exiting_tiles, tile_size)
    y_ref = torch.nn.functional.gelu(x)
    torch.testing.assert_close(y[:num_permuted_tokens], y_ref[:num_permuted_tokens])


@pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="This test is only supported on SM 100 and SM 103 GPUs",
)
@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="cutlass-dsl is not available")
@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize("ep_size", [1, 8, 32])
@pytest.mark.parametrize("top_k", [1, 2, 8])
@pytest.mark.parametrize("num_tokens", [128, 515, 1024, 8192])
def test_nvfp4_grouped_gemm_blackwell(num_tokens: int, top_k: int, ep_size: int, tile_size: int):
    sf_vec_size = 16
    hidden_size = 4096
    interm_size = 8192
    num_experts = 256
    num_local_experts = num_experts // ep_size

    helper = GroupedGemmInputsHelper(num_experts, top_k, num_local_experts, 0, tile_size)
    max_num_tiles = helper.get_max_num_tiles(num_tokens)
    max_num_permuted_tokens = helper.get_max_num_permuted_tokens(num_tokens)
    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    _, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    num_tokens_per_expert = torch.bincount(token_selected_experts.flatten(), minlength=num_experts)
    num_tokens_per_expert = num_tokens_per_expert[:num_local_experts]
    # Ensure at least one valid token
    if num_tokens_per_expert.sum().item() == 0:
        num_tokens_per_expert[0] = 1
    num_tiles_per_expert = (num_tokens_per_expert + tile_size - 1) // tile_size
    num_tokens_per_expert = num_tokens_per_expert.cpu()
    num_tiles_per_expert = num_tiles_per_expert.cpu()
    num_valid_tiles = num_tiles_per_expert.sum().item()
    num_valid_permuted_tokens = num_valid_tiles * tile_size
    assert 0 <= num_valid_tiles <= max_num_tiles
    assert 0 <= num_valid_permuted_tokens <= max_num_permuted_tokens

    num_non_exiting_tiles = torch.tensor([num_valid_tiles], dtype=torch.int32, device="cuda")
    tile_idx_to_group_idx = torch.empty(max_num_tiles, dtype=torch.int32)
    # Note: Fill -2e9 for invalid tiles.
    tile_idx_to_group_idx.fill_(-2e9)
    tile_idx = 0
    for expert_idx in range(num_local_experts):
        for i in range(num_tiles_per_expert[expert_idx].item()):
            tile_idx_to_group_idx[tile_idx] = expert_idx
            tile_idx += 1
    tile_idx_to_group_idx = tile_idx_to_group_idx.cuda()

    # Draw straight into bfloat16: an int32 staging buffer would double the
    # footprint of `b`, which is already 16 GiB at ep_size=1.
    a = torch.randint(
        -5, 5, (max_num_permuted_tokens, hidden_size), dtype=torch.bfloat16, device="cuda"
    )
    b = torch.randint(
        -5,
        5,
        (num_local_experts, interm_size, hidden_size),
        dtype=torch.bfloat16,
        device="cuda",
    )

    a_global_sf = a.abs().max().float() / (448 * 6)
    b_global_sf = b.abs().amax(dim=(1, 2)).float() / (448 * 6)
    a, a_sf = torch.ops.trtllm.fp4_quantize(a, 1 / a_global_sf, sf_vec_size, False)
    a = a.view(torch.float4_e2m1fn_x2)
    b, b_sf = torch.ops.trtllm.fp4_quantize(b, 1 / b_global_sf, sf_vec_size, False)
    b = b.view(torch.float4_e2m1fn_x2)
    b_sf = b_sf.view(num_local_experts, interm_size, hidden_size // sf_vec_size)
    alpha = a_global_sf * b_global_sf

    c = torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_blackwell(
        a,
        b,
        a_sf,
        b_sf,
        alpha,
        tile_idx_to_group_idx,
        num_non_exiting_tiles,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        output_dtype=torch.bfloat16,
        scaling_vector_size=sf_vec_size,
    )
    c_ref = cute_dsl_nvfp4_grouped_gemm_ref(
        a,
        b,
        a_sf,
        b_sf,
        alpha,
        tile_idx_to_group_idx,
        num_non_exiting_tiles,
        tile_size=tile_size,
        output_dtype=torch.bfloat16,
        scaling_vector_size=sf_vec_size,
    )
    torch.testing.assert_close(c[:num_valid_permuted_tokens], c_ref[:num_valid_permuted_tokens])


@pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="This test is only supported on SM 100 and SM 103 GPUs",
)
@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="cutlass-dsl is not available")
@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize("ep_size", [1, 8, 32])
@pytest.mark.parametrize("top_k", [1, 2, 8])
@pytest.mark.parametrize("num_tokens", [128, 515, 1024, 8192])
def test_nvfp4_grouped_gemm_finalize_blackwell(
    num_tokens: int, top_k: int, ep_size: int, tile_size: int
):
    sf_vec_size = 16
    hidden_size = 4096
    interm_size = 8192
    num_experts = 256
    num_local_experts = num_experts // ep_size

    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    token_final_scales, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    token_final_scales = token_final_scales.softmax(dim=-1).to(torch.float32)

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_local_experts,
        tile_tokens_dim=tile_size,
    )

    max_num_permuted_tokens = permuted_idx_to_expanded_idx.size(0)
    # Draw straight into bfloat16: an int32 staging buffer would double the
    # footprint of `b`, which is already 16 GiB at ep_size=1.
    a = torch.randint(
        -5, 5, (max_num_permuted_tokens, hidden_size), dtype=torch.bfloat16, device="cuda"
    )
    b = torch.randint(
        -5,
        5,
        (num_local_experts, interm_size, hidden_size),
        dtype=torch.bfloat16,
        device="cuda",
    )

    a_global_sf = a.abs().max().float() / (448 * 6)
    b_global_sf = b.abs().amax(dim=(1, 2)).float() / (448 * 6)
    a, a_sf = torch.ops.trtllm.fp4_quantize(a, 1 / a_global_sf, sf_vec_size, False)
    a = a.view(torch.float4_e2m1fn_x2)
    b, b_sf = torch.ops.trtllm.fp4_quantize(b, 1 / b_global_sf, sf_vec_size, False)
    b = b.view(torch.float4_e2m1fn_x2)
    b_sf = b_sf.view(num_local_experts, interm_size, hidden_size // sf_vec_size)
    alpha = a_global_sf * b_global_sf

    c = torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_finalize_blackwell(
        a,
        b,
        a_sf,
        b_sf,
        alpha,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        output_dtype=torch.bfloat16,
        scaling_vector_size=sf_vec_size,
    )

    c_ref = cute_dsl_nvfp4_grouped_gemm_ref(
        a,
        b,
        a_sf,
        b_sf,
        alpha,
        tile_idx_to_group_idx,
        num_non_exiting_tiles,
        tile_size=tile_size,
        output_dtype=torch.bfloat16,
        scaling_vector_size=sf_vec_size,
    )
    c_ref = torch.ops.trtllm.moe_unpermute(
        permuted_input=c_ref,
        expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
        topk_scales=token_final_scales,
    )
    match_ratio = torch.isclose(c, c_ref, rtol=1.6e-2, atol=1e-5).sum().item() / c.numel()
    assert match_ratio > 0.99


@pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="This test is only supported on SM 100 and SM 103 GPUs",
)
@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="cutlass-dsl is not available")
@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("num_tokens", [7, 48 * 7, 4 * 52 * 7])
def test_nvfp4_grouped_gemm_finalize_weights_evict_first_bitwise(num_tokens: int, top_k: int):
    """The L2 evict_first policy on the FC2 weight loads leaves every output bit unchanged (top-k <= 2: the
    finalize's scatter-add is order-independent)."""
    sf_vec_size, tile_size = 16, 128
    hidden_size, interm_size = 4096, 1024
    num_experts, num_local_experts = 512, 128

    torch.manual_seed(0)
    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    # Token 0 picks local expert 0 first, so the output is never all zero (no local pick at all).
    routing_logits[0, 0] = routing_logits.max() + 1
    token_final_scales, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    token_final_scales = token_final_scales.softmax(dim=-1).to(torch.float32)
    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        _,
        permuted_idx_to_expanded_idx,
        _,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_local_experts,
        tile_tokens_dim=tile_size,
    )
    a = torch.randn(permuted_idx_to_expanded_idx.size(0), interm_size, device="cuda").bfloat16()
    b = torch.randn(num_local_experts, hidden_size, interm_size, device="cuda").bfloat16()
    a_global_sf = a.abs().max().float() / (448 * 6)
    b_global_sf = b.abs().amax(dim=(1, 2)).float() / (448 * 6)
    a, a_sf = torch.ops.trtllm.fp4_quantize(a, 1 / a_global_sf, sf_vec_size, False)
    b, b_sf = torch.ops.trtllm.fp4_quantize(b, 1 / b_global_sf, sf_vec_size, False)
    b_sf = b_sf.view(num_local_experts, hidden_size, interm_size // sf_vec_size)

    def run(weights_evict_first):
        out = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
        torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_finalize_inplace_blackwell(
            a.view(torch.float4_e2m1fn_x2),
            b.view(torch.float4_e2m1fn_x2),
            a_sf,
            b_sf,
            a_global_sf * b_global_sf,
            out,
            tile_idx_to_group_idx,
            tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx,
            num_non_exiting_tiles,
            token_final_scales,
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_local_experts,
            local_expert_offset=0,
            tile_size=tile_size,
            output_dtype=torch.bfloat16,
            scaling_vector_size=sf_vec_size,
            weights_evict_first=weights_evict_first,
        )
        return out

    expected = run(False)
    assert expected.abs().sum().item() > 0
    assert torch.equal(run(True).view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="This test is only supported on SM 100 and SM 103 GPUs",
)
@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="cutlass-dsl is not available")
@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize("ep_size", [1, 8, 32])
@pytest.mark.parametrize("top_k", [1, 2, 8])
@pytest.mark.parametrize("num_tokens", [128, 515, 1024, 8192])
def test_nvfp4_grouped_gemm_swiglu_blackwell(
    num_tokens: int, top_k: int, ep_size: int, tile_size: int
):
    sf_vec_size = 16
    swiglu_limit = 1.0
    hidden_size = 4096
    interm_size = 8192
    num_experts = 256
    num_local_experts = num_experts // ep_size

    helper = GroupedGemmInputsHelper(num_experts, top_k, num_local_experts, 0, tile_size)
    max_num_tiles = helper.get_max_num_tiles(num_tokens)
    max_num_permuted_tokens = helper.get_max_num_permuted_tokens(num_tokens)
    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    _, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    num_tokens_per_expert = torch.bincount(token_selected_experts.flatten(), minlength=num_experts)
    num_tokens_per_expert = num_tokens_per_expert[:num_local_experts]
    # Ensure at least one valid token
    if num_tokens_per_expert.sum().item() == 0:
        num_tokens_per_expert[0] = 1
    num_tiles_per_expert = (num_tokens_per_expert + tile_size - 1) // tile_size
    num_tokens_per_expert = num_tokens_per_expert.cpu()
    num_tiles_per_expert = num_tiles_per_expert.cpu()
    num_valid_tiles = num_tiles_per_expert.sum().item()
    num_valid_permuted_tokens = num_valid_tiles * tile_size
    assert 0 <= num_valid_tiles <= max_num_tiles
    assert 0 <= num_valid_permuted_tokens <= max_num_permuted_tokens

    num_non_exiting_tiles = torch.tensor([num_valid_tiles], dtype=torch.int32, device="cuda")
    tile_idx_to_group_idx = torch.empty(max_num_tiles, dtype=torch.int32)
    # Note: Fill -2e9 for invalid tiles.
    tile_idx_to_group_idx.fill_(-2e9)
    tile_idx = 0
    for expert_idx in range(num_local_experts):
        for i in range(num_tiles_per_expert[expert_idx].item()):
            tile_idx_to_group_idx[tile_idx] = expert_idx
            tile_idx += 1
    tile_idx_to_group_idx = tile_idx_to_group_idx.cuda()

    # Draw straight into bfloat16: an int32 staging buffer would double the
    # footprint of `b`, which is already 32 GiB at ep_size=1.
    a = torch.randint(
        -5, 5, (max_num_permuted_tokens, hidden_size), dtype=torch.bfloat16, device="cuda"
    )
    b = torch.randint(
        -5,
        5,
        (num_local_experts, interm_size * 2, hidden_size),
        dtype=torch.bfloat16,
        device="cuda",
    )

    a_global_sf = a.abs().max().float() / (448 * 6)
    b_global_sf = b.abs().amax(dim=(1, 2)).float() / (448 * 6)
    a, a_sf = torch.ops.trtllm.fp4_quantize(a, 1 / a_global_sf, sf_vec_size, False)
    a = a.view(torch.float4_e2m1fn_x2)
    b, b_sf = torch.ops.trtllm.fp4_quantize(b, 1 / b_global_sf, sf_vec_size, False)
    b = b.view(torch.float4_e2m1fn_x2)
    b_sf = b_sf.view(num_local_experts, interm_size * 2, hidden_size // sf_vec_size)
    alpha = a_global_sf * b_global_sf

    b_interleaved = interleave_linear_and_gate(b.view(torch.uint8), group_size=64, dim=1).view(
        torch.float4_e2m1fn_x2
    )
    b_sf_unswizzled = unswizzle_sf(b_sf, interm_size * 2, hidden_size).view(
        num_local_experts, interm_size * 2, hidden_size // sf_vec_size
    )
    b_sf_unswizzled_interleaved = interleave_linear_and_gate(b_sf_unswizzled, group_size=64, dim=1)
    b_sf_interleaved = swizzle_sf(b_sf_unswizzled_interleaved, interm_size * 2, hidden_size).view(
        num_local_experts, interm_size * 2, hidden_size // sf_vec_size
    )

    c_ref = cute_dsl_nvfp4_grouped_gemm_ref(
        a,
        b,
        a_sf,
        b_sf,
        alpha,
        tile_idx_to_group_idx,
        num_non_exiting_tiles,
        tile_size=tile_size,
        output_dtype=torch.bfloat16,
        scaling_vector_size=sf_vec_size,
    )
    c_ref = swiglu_ref(c_ref, swiglu_limit)
    global_sf = c_ref[:num_valid_permuted_tokens].abs().max().float() / (448 * 6)
    c_ref, c_sf_ref = torch.ops.trtllm.fp4_quantize(c_ref, 1 / global_sf, sf_vec_size, False)

    c, c_sf = torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_swiglu_blackwell(
        a,
        b_interleaved,
        a_sf,
        b_sf_interleaved,
        alpha,
        tile_idx_to_group_idx,
        num_non_exiting_tiles,
        1 / global_sf,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        scaling_vector_size=sf_vec_size,
        swiglu_limit_scalar=swiglu_limit,
    )

    match_ratio = (
        c[:num_valid_permuted_tokens].view(torch.uint8) == c_ref[:num_valid_permuted_tokens]
    ).sum().item() / c[:num_valid_permuted_tokens].numel()
    assert match_ratio > 0.95

    num_sf_elements = num_valid_permuted_tokens * interm_size // sf_vec_size
    match_ratio = (
        c_sf[:num_sf_elements] == c_sf_ref[:num_sf_elements]
    ).sum().item() / num_sf_elements
    assert match_ratio > 0.95


@pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="This test is only supported on SM 100 and SM 103 GPUs",
)
@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="cutlass-dsl is not available")
@pytest.mark.parametrize(
    "activation_type",
    [ActivationType.Swiglu, ActivationType.Relu2, ActivationType.SiTu],
    ids=["swiglu", "relu2", "situ"],
)
@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize("ep_size", [1, 8, 32])
@pytest.mark.parametrize("top_k", [1, 2, 8])
@pytest.mark.parametrize("num_tokens", [128, 515, 1024, 8192])
def test_nvfp4_gather_grouped_gemm_act_fusion_blackwell(
    num_tokens: int,
    top_k: int,
    ep_size: int,
    tile_size: int,
    activation_type: ActivationType,
) -> None:
    """Test gather-based grouped GEMM with fused activation.

    This test validates the gather kernel which:
    1. Uses LDGSTS for A/SFA loading with permuted_idx_to_expanded_idx
    2. Performs GEMM with (interleaved for gated) weights
    3. Applies the fused activation (SwiGLU / SiTU for gated, Relu2 for
       non-gated)
    4. Quantizes output to FP4 with scale factor generation
    """
    torch.manual_seed(143)
    is_gated = is_gated_activation(activation_type)
    is_situ = activation_type == ActivationType.SiTu
    # SiTU rejects the SwiGLU clamp (matching MegaMoE and DeepGEMM).
    swiglu_limit = 1.0 if (is_gated and not is_situ) else float("inf")
    weight_n_multiplier = 2 if is_gated else 1
    sf_vec_size = 16
    hidden_size = 4096
    interm_size = 8192
    num_experts = 256
    num_local_experts = num_experts // ep_size

    # Generate routing information
    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    token_final_scales, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    token_final_scales = token_final_scales.softmax(dim=-1).to(torch.float32)
    # Ensure at least one valid token
    token_selected_experts[0] = 0

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_local_experts,
        tile_tokens_dim=tile_size,
    )

    max_num_permuted_tokens = permuted_idx_to_expanded_idx.size(0)
    num_valid_permuted_tokens = total_num_padded_tokens.item()

    # Create input tensors (original size, not permuted)
    # Draw straight into bfloat16: the int32 staging buffer for `b` is twice
    # the size of the tensor it produces, and at ep_size=1 the pair is ~100 GB
    # live at once, which is what makes this grid OOM.
    a = torch.randint(-5, 5, (num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
    b = torch.randint(
        -5,
        5,
        (num_local_experts, interm_size * weight_n_multiplier, hidden_size),
        dtype=torch.bfloat16,
        device="cuda",
    )

    # Quantize inputs to FP4
    a_global_sf = a.abs().max().float() / (448 * 6)
    b_global_sf = b.abs().amax(dim=(1, 2)).float() / (448 * 6)
    a, a_sf = torch.ops.trtllm.fp4_quantize(a, 1 / a_global_sf, sf_vec_size, False)
    a = a.view(torch.float4_e2m1fn_x2)
    a_sf_unswizzled = unswizzle_sf(a_sf, (num_tokens + 127) // 128 * 128, hidden_size)[:num_tokens]
    b, b_sf = torch.ops.trtllm.fp4_quantize(b, 1 / b_global_sf, sf_vec_size, False)
    b = b.view(torch.float4_e2m1fn_x2)
    b_sf = b_sf.view(
        num_local_experts, interm_size * weight_n_multiplier, hidden_size // sf_vec_size
    )
    alpha = a_global_sf * b_global_sf

    # Interleave weights for gated activations (SwiGLU); non-gated uses plain weights.
    if is_gated:
        b_kernel = interleave_linear_and_gate(b.view(torch.uint8), group_size=64, dim=1).view(
            torch.float4_e2m1fn_x2
        )
        b_sf_unswizzled = unswizzle_sf(b_sf, interm_size * weight_n_multiplier, hidden_size).view(
            num_local_experts, interm_size * weight_n_multiplier, hidden_size // sf_vec_size
        )
        b_sf_unswizzled_interleaved = interleave_linear_and_gate(
            b_sf_unswizzled, group_size=64, dim=1
        )
        b_sf_kernel = swizzle_sf(
            b_sf_unswizzled_interleaved, interm_size * weight_n_multiplier, hidden_size
        ).view(num_local_experts, interm_size * weight_n_multiplier, hidden_size // sf_vec_size)
    else:
        b_kernel = b
        b_sf_kernel = b_sf.view(
            num_local_experts, interm_size * weight_n_multiplier, hidden_size // sf_vec_size
        )

    # Compute reference: manually gather, compute GEMM, apply fused activation, then quantize
    permuted_idx_to_expanded_idx_list = permuted_idx_to_expanded_idx.cpu().tolist()
    tile_idx_to_mn_limit_list = tile_idx_to_mn_limit.cpu().tolist()

    # Zero-initialise: rows past a tile's mn_limit stay unwritten, and a stray
    # NaN scale byte would poison the reference and ``global_sf``.
    # ``torch.zeros`` has no CPU FP4 fill kernel, hence the uint8 view.
    a_gathered = torch.zeros(max_num_permuted_tokens, hidden_size // 2, dtype=torch.uint8).view(
        a.dtype
    )
    a_sf_gathered = torch.zeros(
        max_num_permuted_tokens, hidden_size // sf_vec_size, dtype=a_sf.dtype
    )
    for i in range(num_valid_permuted_tokens):
        if i >= tile_idx_to_mn_limit_list[i // tile_size]:
            continue
        expanded_idx = permuted_idx_to_expanded_idx_list[i]
        token_id = expanded_idx // top_k
        a_gathered[i] = a[token_id]
        a_sf_gathered[i] = a_sf_unswizzled[token_id]
    a_gathered = a_gathered.to(a.device)
    a_sf_gathered = a_sf_gathered.to(a.device)

    # Swizzle a_sf_gathered for reference GEMM
    a_sf_gathered_swizzled = swizzle_sf(
        a_sf_gathered.view(max_num_permuted_tokens, hidden_size // sf_vec_size),
        max_num_permuted_tokens,
        hidden_size,
    )

    # Match the fused epilogue's FP32 GEMM and activation computation.
    c_ref = cute_dsl_nvfp4_grouped_gemm_ref(
        a_gathered,
        b,
        a_sf_gathered_swizzled,
        b_sf,
        alpha,
        tile_idx_to_group_idx,
        num_non_exiting_tiles,
        tile_size=tile_size,
        output_dtype=torch.float32,
        scaling_vector_size=sf_vec_size,
    )
    # The standalone FP4 quantizer requires a half-precision input.
    c_ref = apply_activation_ref(c_ref, activation_type, swiglu_limit).to(torch.bfloat16)
    global_sf = c_ref[:num_valid_permuted_tokens].abs().max().float() / (448 * 6)
    c_ref, c_sf_ref = torch.ops.trtllm.fp4_quantize(c_ref, 1 / global_sf, sf_vec_size, False)

    # Call gather kernel (single-B)
    c, c_sf = torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_blackwell(
        a,
        b_kernel,
        a_sf_unswizzled,
        b_sf_kernel,
        alpha,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        torch.tensor([1 / global_sf], dtype=torch.float32, device="cuda"),
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        scaling_vector_size=sf_vec_size,
        activation_type=activation_type,
        swiglu_limit_scalar=swiglu_limit,
        situ_beta=SITU_BETA if is_situ else None,
        situ_linear_beta=SITU_LINEAR_BETA if is_situ else None,
    )

    # Verify output (only compare valid tokens, skip padding tokens where permuted_idx_to_expanded_idx == -1)
    # Create mask for valid tokens
    valid_token_mask = torch.zeros(num_valid_permuted_tokens, dtype=torch.bool, device="cuda")
    for i in range(num_valid_permuted_tokens):
        if i >= tile_idx_to_mn_limit_list[i // tile_size]:
            continue
        valid_token_mask[i] = True

    num_valid_tokens = valid_token_mask.sum().item()
    if num_valid_tokens > 0:
        # Compare output values only for valid tokens
        c_valid = c[:num_valid_permuted_tokens].view(torch.uint8)[valid_token_mask]
        c_ref_valid = c_ref[:num_valid_permuted_tokens][valid_token_mask]
        check_accuracy(c_valid, c_ref_valid, atol=1e-4, rtol=1e-4, percent=0.95)

        c_sf_unswizzled = unswizzle_sf(c_sf, max_num_permuted_tokens, interm_size, sf_vec_size)
        c_sf_ref_unswizzled = unswizzle_sf(
            c_sf_ref, max_num_permuted_tokens, interm_size, sf_vec_size
        )

        # Compare scale factors only for valid tokens
        c_sf_valid = []
        c_sf_ref_valid = []
        for i in range(num_valid_permuted_tokens):
            if i >= tile_idx_to_mn_limit_list[i // tile_size]:
                continue
            c_sf_valid.append(c_sf_unswizzled[i])
            c_sf_ref_valid.append(c_sf_ref_unswizzled[i])

        c_sf_valid = torch.cat(c_sf_valid)
        c_sf_ref_valid = torch.cat(c_sf_ref_valid)
        # The kernel computes the activation and each block's amax in fp32, while the
        # reference rounds the GEMM output and the activation to bf16 before
        # fp4_quantize, so blocks whose scale sits near an E4M3 rounding midpoint can
        # round to the adjacent code. This affects a few percent of the blocks for
        # unclamped Relu2; SwiGLU and SiTu saturate, so their block amax match exactly.
        check_accuracy(
            c_sf_valid,
            c_sf_ref_valid,
            atol=1e-4,
            rtol=1e-4,
            percent=0.9 if activation_type == ActivationType.Relu2 else 0.95,
        )


@pytest.mark.cpu_only
@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="cutlass-dsl is not available")
def test_sm100_gather_grouped_gemm_default_mma_tiler_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate untuned default MMA N tile selection across threshold, EP, and alignment cases."""
    import cutlass

    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner,
    )

    monkeypatch.setattr(cute_dsl_custom_ops, "get_sm_version", lambda: 100)

    def make_runner(
        *,
        activation_type: ActivationType = ActivationType.Relu2,
        tile_size: int = 128,
        scaling_vector_size: int = 16,
        num_experts: int = 4,
        num_local_experts: int = 4,
        top_k: int = 2,
        use_expert_counts: bool = False,
    ) -> Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner:
        return Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner(
            num_experts=num_experts,
            top_k=1 if use_expert_counts else top_k,
            num_local_experts=num_local_experts,
            local_expert_offset=0,
            tile_size=tile_size,
            scaling_vector_size=scaling_vector_size,
            activation_type=activation_type,
            use_expert_counts=use_expert_counts,
        )

    relu2_runner = make_runner()
    assert relu2_runner._default_mma_tiler_mn(1023, 256, 256) == (128, 128)
    assert relu2_runner._default_mma_tiler_mn(1024, 256, 256) == (128, 256)
    assert relu2_runner._default_mma_tiler_mn(1024, 384, 256) == (128, 128)
    assert relu2_runner._default_mma_tiler_mn(1024, 256, 240) == (128, 128)

    swiglu_runner = make_runner(activation_type=ActivationType.Swiglu)
    assert swiglu_runner._default_mma_tiler_mn(1024, 256, 256) == (128, 128)

    count_runner = make_runner(use_expert_counts=True)
    assert count_runner._default_mma_tiler_mn(1024, 256, 256) == (128, 128)

    # Expert-sharded rank scales the threshold by num_experts / num_local_experts.
    ep8_runner = make_runner(num_experts=8, num_local_experts=1, top_k=1)
    assert ep8_runner._default_mma_tiler_mn(1024, 256, 256) == (128, 128)
    assert ep8_runner._default_mma_tiler_mn(8192, 256, 256) == (128, 256)

    # Verify policy guard matches kernel_class.can_implement across tile heights and scale sizes.
    for tile_size in (128, 256):
        for sf_vec_size in (16, 32):
            runner = make_runner(tile_size=tile_size, scaling_vector_size=sf_vec_size)
            expected_wide = runner.__class__.kernel_class.can_implement(
                ab_dtype=cutlass.Float4E2M1FN,
                sf_dtype=cutlass.Float8E4M3FN,
                sf_vec_size=sf_vec_size,
                c_dtype=cutlass.Float4E2M1FN,
                mma_tiler_mn=(tile_size, 256),
                cluster_shape_mn=(tile_size // 128, 1),
                m=2560,
                n=256,
                k=256,
                l=4,
                a_major="k",
                b_major="k",
                c_major="n",
            )
            expected_n = 256 if expected_wide else 128
            assert runner._default_mma_tiler_mn(1024, 256, 256) == (tile_size, expected_n)


@pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="This test is only supported on SM 100 and SM 103 GPUs",
)
@pytest.mark.skipif(not IS_CUTLASS_DSL_AVAILABLE, reason="cutlass-dsl is not available")
@pytest.mark.parametrize(
    ("num_tokens", "interm_size", "use_row_scales", "expected_default_n"),
    [
        (128, 256, False, 128),
        (1024, 256, True, 256),
    ],
    ids=["m128_unscaled_n128", "m1024_scaled_n256"],
)
def test_nvfp4_gather_grouped_gemm_clamped_relu2_and_default_tiler_blackwell(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    interm_size: int,
    use_row_scales: bool,
    expected_default_n: int,
) -> None:
    """Validate packed BF16x2 clamped-ReLU2 epilogue and untuned large-M MMA N tile selection."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner,
    )

    torch.manual_seed(2026)
    sf_vec_size = 16
    hidden_size = 256
    num_experts = 4
    num_local_experts = 4
    top_k = 2
    tile_size = 128
    relu2_clamp = 7.0

    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    token_final_scales, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32).contiguous()
    token_final_scales = token_final_scales.softmax(dim=-1).to(torch.float32).contiguous()

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        _,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_local_experts,
        tile_tokens_dim=tile_size,
    )

    max_num_permuted_tokens = permuted_idx_to_expanded_idx.size(0)
    num_valid_permuted_tokens = int(total_num_padded_tokens.item())

    # Span negative, mid-range, and above-clamp magnitudes to exercise tanh clamp saturation.
    a_bf16 = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda") * 2.5
    b_bf16 = (
        torch.randn(
            num_local_experts, interm_size, hidden_size, dtype=torch.bfloat16, device="cuda"
        )
        * 0.5
    )

    a_global_sf = a_bf16.abs().max().float() / (448 * 6)
    b_global_sf = b_bf16.abs().amax(dim=(1, 2)).float() / (448 * 6)
    a, a_sf = torch.ops.trtllm.fp4_quantize(a_bf16, 1 / a_global_sf, sf_vec_size, False)
    a = a.view(torch.float4_e2m1fn_x2)
    a_sf_unswizzled = unswizzle_sf(a_sf, (num_tokens + 127) // 128 * 128, hidden_size)[:num_tokens]
    b, b_sf = torch.ops.trtllm.fp4_quantize(b_bf16, 1 / b_global_sf, sf_vec_size, False)
    b = b.view(torch.float4_e2m1fn_x2)
    b_sf = b_sf.view(num_local_experts, interm_size, hidden_size // sf_vec_size)
    alpha = a_global_sf * b_global_sf

    row_idx = torch.arange(num_valid_permuted_tokens, device="cuda")
    valid_mask = row_idx < tile_idx_to_mn_limit[row_idx // tile_size]
    valid_rows = row_idx[valid_mask]
    expanded_valid = permuted_idx_to_expanded_idx[valid_rows].long()
    tok_ids = expanded_valid // top_k
    a_gathered_u8 = torch.zeros(
        max_num_permuted_tokens, hidden_size // 2, dtype=torch.uint8, device="cuda"
    )
    a_sf_gathered = torch.zeros(
        max_num_permuted_tokens, hidden_size // sf_vec_size, dtype=a_sf.dtype, device="cuda"
    )
    a_gathered_u8[valid_rows] = a.view(torch.uint8)[tok_ids]
    a_gathered = a_gathered_u8.view(a.dtype)
    a_sf_gathered[valid_rows] = a_sf_unswizzled[tok_ids]
    row_scales_gathered = torch.ones(max_num_permuted_tokens, 1, dtype=torch.float32, device="cuda")
    if use_row_scales:
        row_scales_gathered[valid_rows, 0] = token_final_scales[tok_ids, expanded_valid % top_k]

    a_sf_gathered_swizzled = swizzle_sf(a_sf_gathered, max_num_permuted_tokens, hidden_size)
    c_gemm = cute_dsl_nvfp4_grouped_gemm_ref(
        a_gathered,
        b,
        a_sf_gathered_swizzled,
        b_sf,
        alpha,
        tile_idx_to_group_idx,
        num_non_exiting_tiles,
        tile_size=tile_size,
        output_dtype=torch.float32,
        scaling_vector_size=sf_vec_size,
    )
    val = c_gemm.to(torch.bfloat16).float().clamp_min(0.0)
    val = (relu2_clamp * torch.tanh(val / relu2_clamp)).clamp_min(0.0).to(torch.bfloat16)
    val = (val * val).to(torch.bfloat16)
    if use_row_scales:
        val = (val.float() * row_scales_gathered).to(torch.bfloat16)
    global_sf = val[:num_valid_permuted_tokens][valid_mask].abs().max().float() / (448 * 6)
    c_ref, c_sf_ref = torch.ops.trtllm.fp4_quantize(val, 1 / global_sf, sf_vec_size, False)

    runner = Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner(
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        scaling_vector_size=sf_vec_size,
        activation_type=ActivationType.Relu2,
        relu2_clamp=relu2_clamp,
        has_row_scales=use_row_scales,
    )

    class _TrackingCache(dict):
        def __init__(self, backing: dict[tuple[Any, ...], Any]) -> None:
            super().__init__()
            self._backing = backing
            self.dispatched_keys: list[tuple[Any, ...]] = []

        def __contains__(self, key: object) -> bool:
            return key in self._backing

        def __getitem__(self, key: tuple[Any, ...]) -> Any:
            self.dispatched_keys.append(key)
            return self._backing[key]

        def __setitem__(self, key: tuple[Any, ...], value: Any) -> None:
            self.dispatched_keys.append(key)
            self._backing[key] = value

    tracking_cache = _TrackingCache(runner.__class__.kernel_cache)
    monkeypatch.setattr(runner.__class__, "kernel_cache", tracking_cache)
    inputs = [
        a,
        b,
        a_sf_unswizzled.contiguous(),
        b_sf,
        alpha,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        torch.tensor([1 / global_sf], dtype=torch.float32, device="cuda"),
    ]
    if use_row_scales:
        inputs.append(token_final_scales)
    c, c_sf = runner.forward(inputs, tactic=-1)
    assert len(tracking_cache.dispatched_keys) == 1
    assert tracking_cache.dispatched_keys[0][3] == (tile_size, expected_default_n)

    c_valid = c[:num_valid_permuted_tokens].view(torch.uint8)[valid_mask]
    c_ref_valid = c_ref[:num_valid_permuted_tokens][valid_mask]
    check_accuracy(c_valid, c_ref_valid, atol=1e-4, rtol=1e-4, percent=0.99)

    c_sf_unswizzled = unswizzle_sf(c_sf, max_num_permuted_tokens, interm_size, sf_vec_size)
    c_sf_ref_unswizzled = unswizzle_sf(c_sf_ref, max_num_permuted_tokens, interm_size, sf_vec_size)
    check_accuracy(
        c_sf_unswizzled[:num_valid_permuted_tokens][valid_mask],
        c_sf_ref_unswizzled[:num_valid_permuted_tokens][valid_mask],
        atol=1e-4,
        rtol=1e-4,
        percent=0.99,
    )


# ============================================================================
# Rubin (SM107) Tests
# ============================================================================


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on SM 107 (Rubin) GPUs",
)
@pytest.mark.parametrize(
    "activation_type",
    [ActivationType.Swiglu, ActivationType.Relu2],
    ids=["swiglu", "relu2"],
)
@pytest.mark.parametrize("swiglu_limit", [float("inf"), 1.0], ids=["nolimit", "limit1"])
@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize("ep_size", [1, 8, 32])
@pytest.mark.parametrize("top_k", [1, 2, 8])
@pytest.mark.parametrize("num_tokens", [128, 515, 1024, 8192])
def test_nvfp4_gather_grouped_gemm_act_fusion_rubin(
    num_tokens: int,
    top_k: int,
    ep_size: int,
    tile_size: int,
    activation_type: ActivationType,
    swiglu_limit: float,
):
    """Test gather-based grouped GEMM with fused activation on Rubin (SM107).

    This test validates the gather kernel which:
    1. Uses gather for A/SFA loading with permuted_idx_to_expanded_idx
    2. Performs GEMM with (interleaved for gated) weights
    3. Applies the fused activation (SwiGLU for gated, Relu2 for non-gated)
    4. Quantizes output to FP4 with scale factor generation
    """
    if swiglu_limit != float("inf") and activation_type != ActivationType.Swiglu:
        pytest.skip("swiglu_limit applies to SwiGLU only")
    is_gated = is_gated_activation(activation_type)
    weight_n_multiplier = 2 if is_gated else 1
    sf_vec_size = 16
    hidden_size = 4096
    interm_size = 8192
    num_experts = 256
    num_local_experts = num_experts // ep_size

    # Generate routing information
    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    token_final_scales, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    token_final_scales = token_final_scales.softmax(dim=-1).to(torch.float32)
    # Ensure at least one valid token
    token_selected_experts[0] = 0

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_local_experts,
        tile_tokens_dim=tile_size,
    )

    max_num_permuted_tokens = permuted_idx_to_expanded_idx.size(0)
    num_valid_permuted_tokens = total_num_padded_tokens.item()

    # Create input tensors (original size, not permuted)
    a = torch.randint(-5, 5, (num_tokens, hidden_size), dtype=torch.int32, device="cuda").to(
        torch.bfloat16
    )
    b = torch.randint(
        -5,
        5,
        (num_local_experts, interm_size * weight_n_multiplier, hidden_size),
        dtype=torch.int32,
        device="cuda",
    ).to(torch.bfloat16)

    # Quantize inputs to FP4
    a_global_sf = a.abs().max().float() / (448 * 6)
    b_global_sf = b.abs().amax(dim=(1, 2)).float() / (448 * 6)
    a, a_sf = torch.ops.trtllm.fp4_quantize(a, 1 / a_global_sf, sf_vec_size, False)
    a = a.view(torch.float4_e2m1fn_x2)
    a_sf_unswizzled = unswizzle_sf(a_sf, (num_tokens + 127) // 128 * 128, hidden_size)[:num_tokens]
    b, b_sf = torch.ops.trtllm.fp4_quantize(b, 1 / b_global_sf, sf_vec_size, False)
    b = b.view(torch.float4_e2m1fn_x2)
    weight_n = interm_size * weight_n_multiplier
    b_sf = b_sf.view(num_local_experts, weight_n, hidden_size // sf_vec_size)
    alpha = a_global_sf * b_global_sf

    b_kernel = b
    b_sf_kernel = b_sf
    if is_gated:
        b_kernel = interleave_gate_and_linear(b.view(torch.uint8), group_size=16, dim=1).view(
            torch.float4_e2m1fn_x2
        )
        b_sf_unswizzled = unswizzle_sf(b_sf, weight_n, hidden_size).view(
            num_local_experts, weight_n, hidden_size // sf_vec_size
        )
        b_sf_unswizzled = interleave_gate_and_linear(b_sf_unswizzled, group_size=16, dim=1)
        b_sf_kernel = swizzle_sf(b_sf_unswizzled, weight_n, hidden_size).view(
            num_local_experts, weight_n, hidden_size // sf_vec_size
        )

    # Compute reference: manually gather, compute GEMM, apply activation, then quantize
    permuted_idx_to_expanded_idx_list = permuted_idx_to_expanded_idx.cpu().tolist()
    tile_idx_to_mn_limit_list = tile_idx_to_mn_limit.cpu().tolist()

    # Zero-initialise: rows past a tile's mn_limit stay unwritten, and a stray
    # NaN scale byte would poison the reference and ``global_sf``.
    # ``torch.zeros`` has no CPU FP4 fill kernel, hence the uint8 view.
    a_gathered = torch.zeros(max_num_permuted_tokens, hidden_size // 2, dtype=torch.uint8).view(
        a.dtype
    )
    a_sf_gathered = torch.zeros(
        max_num_permuted_tokens, hidden_size // sf_vec_size, dtype=a_sf.dtype
    )
    for i in range(num_valid_permuted_tokens):
        if i >= tile_idx_to_mn_limit_list[i // tile_size]:
            continue
        expanded_idx = permuted_idx_to_expanded_idx_list[i]
        token_id = expanded_idx // top_k
        a_gathered[i] = a[token_id]
        a_sf_gathered[i] = a_sf_unswizzled[token_id]
    a_gathered = a_gathered.to(a.device)
    a_sf_gathered = a_sf_gathered.to(a.device)

    a_sf_gathered_swizzled = swizzle_sf(
        a_sf_gathered.view(max_num_permuted_tokens, hidden_size // sf_vec_size),
        max_num_permuted_tokens,
        hidden_size,
    )

    c_ref = cute_dsl_nvfp4_grouped_gemm_ref(
        a_gathered,
        b,
        a_sf_gathered_swizzled,
        b_sf,
        alpha,
        tile_idx_to_group_idx,
        num_non_exiting_tiles,
        tile_size=tile_size,
        output_dtype=torch.float32 if activation_type == ActivationType.Relu2 else torch.bfloat16,
        scaling_vector_size=sf_vec_size,
    )
    c_ref = apply_activation_ref(c_ref, activation_type, swiglu_limit)
    global_sf = c_ref[:num_valid_permuted_tokens].abs().max().float() / (448 * 6)
    if activation_type == ActivationType.Relu2:
        c_ref, c_sf_ref = _nvfp4_quantize_fp32_ref(c_ref, 1 / global_sf)
    else:
        c_ref, c_sf_ref = torch.ops.trtllm.fp4_quantize(c_ref, 1 / global_sf, sf_vec_size, False)

    # Call Rubin gather kernel
    c, c_sf = torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_rubin(
        a,
        b_kernel,
        a_sf_unswizzled,
        b_sf_kernel,
        alpha,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        torch.tensor([1 / global_sf], dtype=torch.float32, device="cuda"),
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        output_tensor=None,
        output_sf_tensor=None,
        scaling_vector_size=sf_vec_size,
        activation_type=activation_type,
        swiglu_limit_scalar=swiglu_limit,
    )

    # Verify output (only compare valid tokens, skip padding)
    valid_token_mask = torch.zeros(num_valid_permuted_tokens, dtype=torch.bool, device="cuda")
    for i in range(num_valid_permuted_tokens):
        if i >= tile_idx_to_mn_limit_list[i // tile_size]:
            continue
        valid_token_mask[i] = True

    num_valid_tokens = valid_token_mask.sum().item()
    if num_valid_tokens > 0:
        c_valid = c[:num_valid_permuted_tokens].view(torch.uint8)[valid_token_mask]
        c_ref_valid = c_ref[:num_valid_permuted_tokens][valid_token_mask]
        check_accuracy(c_valid, c_ref_valid, atol=1e-4, rtol=1e-4, percent=0.95)

        c_sf_unswizzled = unswizzle_sf(c_sf, max_num_permuted_tokens, interm_size, sf_vec_size)
        c_sf_ref_unswizzled = unswizzle_sf(
            c_sf_ref, max_num_permuted_tokens, interm_size, sf_vec_size
        )

        c_sf_valid = []
        c_sf_ref_valid = []
        for i in range(num_valid_permuted_tokens):
            if i >= tile_idx_to_mn_limit_list[i // tile_size]:
                continue
            c_sf_valid.append(c_sf_unswizzled[i])
            c_sf_ref_valid.append(c_sf_ref_unswizzled[i])

        c_sf_valid = torch.cat(c_sf_valid)
        c_sf_ref_valid = torch.cat(c_sf_ref_valid)
        check_accuracy(c_sf_valid, c_sf_ref_valid, atol=1e-4, rtol=1e-4, percent=0.95)


@pytest.mark.skipif(
    not IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    reason="the installed CuTe DSL package has no Rubin (SM107) helpers",
)
@pytest.mark.parametrize(
    "activation_type,situ_kwargs",
    [
        (ActivationType.Relu2, {}),
        (ActivationType.SiTu, dict(situ_beta=SITU_BETA, situ_linear_beta=SITU_LINEAR_BETA)),
    ],
    ids=["relu2", "situ"],
)
def test_rubin_act_fusion_kernel_rejects_finite_swiglu_limit_for_non_swiglu(
    activation_type, situ_kwargs
):
    # Host-only: the constructor validates its arguments before any DSL work,
    # so this pins the guard without a GPU.
    from tensorrt_llm._torch.moe.kernels.rubin.rubin_contiguous_gather_grouped_blockscaled_gemm_act_fusion import (  # noqa: E501
        Sm107BlockScaledContiguousGatherGroupedGemmActFusionKernel as Kernel,
    )

    kwargs = dict(
        sf_vec_size=16,
        mma_inst_shape=(128, 128, 128),
        mma_tiler=(128, 128, 256),
        cluster_shape_mn=(1, 1),
        vectorized_f32=True,
        topk=1,
        activation_type=activation_type,
        **situ_kwargs,
    )
    with pytest.raises(ValueError, match="swiglu_limit applies to ActivationType.Swiglu only"):
        Kernel(swiglu_limit=1.0, **kwargs)
    # No limit, and the op-level "disabled" sentinel, both construct.
    assert not Kernel(**kwargs).has_swiglu_limit
    assert not Kernel(swiglu_limit=-1.0, **kwargs).has_swiglu_limit


@pytest.mark.skipif(
    get_sm_version() not in (100, 103, 107)
    or not IS_CUTLASS_DSL_AVAILABLE
    or (get_sm_version() == 107 and not IS_CUTLASS_DSL_RUBIN_AVAILABLE),
    reason="Requires Blackwell or Rubin NVFP4 CuTe DSL",
)
def test_nvfp4_fc1_tanh_clamped_relu2() -> None:
    """Check BF16 rounding before tanh and reuse the unclamped kernel after both clamps."""
    rows, width = 128, 512
    ids = torch.zeros((rows, 1), device="cuda", dtype=torch.int32)
    groups, limits, _, permutation, _, tiles = torch.ops.trtllm.moe_sort(
        ids, torch.ones_like(ids, dtype=torch.float32), 1, 1, 0, 1, rows
    )
    # Packed E2M1 pairs: 1, -1, 0.5 and 2. E4M3 block scales are all 1.
    a = torch.full((rows, width // 2), 0x22, device="cuda", dtype=torch.uint8)
    b = torch.tensor([0x22, 0xAA, 0x11, 0x44], device="cuda", dtype=torch.uint8)
    b = b.view(1, 4, 1).repeat(1, width // 4, width // 2)
    a_sf = torch.full((rows, width // 16), 0x38, device="cuda", dtype=torch.uint8)
    b_sf = torch.full((1, width, width // 16), 0x38, device="cuda", dtype=torch.uint8)
    global_sf = torch.full((1,), 0.5, device="cuda")
    acc = width * torch.tensor([1.0, -1.0, 0.5, 2.0], device="cuda").repeat(rows, width // 4)
    rubin = get_sm_version() == 107
    op = (
        torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_rubin
        if rubin
        else torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_blackwell
    )
    kwargs = dict(output_tensor=None, output_sf_tensor=None) if rubin else {}
    for scale in (None, 16.0, 8.0, None):
        # BF16 rounds 26.3125 to 26.25. Skipping this step changes the FP4 codes for both clamps.
        alpha = torch.tensor([(32.0 if scale is None else 26.3125) / width], device="cuda")
        out, sf = op(
            a.view(torch.float4_e2m1fn_x2),
            b.view(torch.float4_e2m1fn_x2),
            a_sf,
            b_sf,
            alpha,
            groups,
            limits,
            permutation,
            tiles,
            global_sf,
            1,
            1,
            1,
            0,
            rows,
            activation_type=int(ActivationType.Relu2),
            relu2_clamp=scale,
            **kwargs,
        )
        x = acc * alpha
        capped = x if scale is None else scale * torch.tanh(x.bfloat16().float() / scale)
        ref = capped.bfloat16().relu().square()
        expected, expected_sf = torch.ops.trtllm.fp4_quantize(ref, global_sf, 16, False)
        assert torch.equal(out[:rows].view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(sf.flatten()[: expected_sf.numel()], expected_sf.flatten())


@pytest.mark.skipif(
    get_sm_version() != 107 or not IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    reason="This test requires an SM 107 GPU and Rubin CuTe DSL helpers",
)
@pytest.mark.parametrize("swiglu_limit", [1.0, float("inf")], ids=["clamp", "no_clamp"])
def test_nvfp4_gather_grouped_gemm_act_fusion_rubin_propagates_nan_through_clamp(swiglu_limit):
    """A NaN accumulator must reach the output, clamp or not.

    FP4 has no NaN encoding, so the NaN is injected through one E4M3 block
    scale of one token's activation row. Every accumulator column of that row
    becomes NaN; with the SwiGLU clamp enabled the gate and up clamps must
    propagate it (``fmin.NaN`` / ``min.NaN.xorsign.abs``) rather than turn it
    into ``+-limit``, so the row's output block scales are NaN while every
    other row stays finite.
    """
    sf_vec_size = 16
    tile_size = 128
    num_tokens = 128
    hidden_size = 512
    interm_size = 512
    weight_n = 2 * interm_size
    nan_token = 37

    torch.manual_seed(0)
    token_selected_experts = torch.zeros(num_tokens, 1, dtype=torch.int32, device="cuda")
    token_final_scales = torch.ones(num_tokens, 1, dtype=torch.float32, device="cuda")
    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        _expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=1,
        top_k=1,
        local_expert_offset=0,
        local_num_experts=1,
        tile_tokens_dim=tile_size,
    )
    max_num_permuted_tokens = permuted_idx_to_expanded_idx.size(0)
    num_valid_permuted_tokens = total_num_padded_tokens.item()

    a = torch.randint(-5, 5, (num_tokens, hidden_size), dtype=torch.int32, device="cuda").to(
        torch.bfloat16
    )
    b = torch.randint(-5, 5, (1, weight_n, hidden_size), dtype=torch.int32, device="cuda").to(
        torch.bfloat16
    )
    probe = a.float() @ b[0].float().T
    probe_up, probe_gate = probe.chunk(2, dim=-1)
    if swiglu_limit != float("inf"):
        probe_gate = probe_gate.clamp(max=swiglu_limit)
        probe_up = probe_up.clamp(min=-swiglu_limit, max=swiglu_limit)
    global_sf = 2 * (probe_up * torch.nn.functional.silu(probe_gate)).abs().max() / (448 * 6)
    global_sf_tensor = torch.tensor([1 / global_sf], dtype=torch.float32, device="cuda")

    a_global_sf = a.abs().max().float() / (448 * 6)
    b_global_sf = b.abs().amax(dim=(1, 2)).float() / (448 * 6)
    a, a_sf = torch.ops.trtllm.fp4_quantize(a, 1 / a_global_sf, sf_vec_size, False)
    a = a.view(torch.float4_e2m1fn_x2)
    a_sf_unswizzled = unswizzle_sf(a_sf, num_tokens, hidden_size)[:num_tokens].contiguous()
    # E4M3 NaN (0x7F) in the first K block of the chosen token's scale row.
    a_sf_unswizzled.view(torch.uint8).view(num_tokens, -1)[nan_token, 0] = 0x7F
    b, b_sf = torch.ops.trtllm.fp4_quantize(b, 1 / b_global_sf, sf_vec_size, False)
    b_sf = b_sf.view(1, weight_n, hidden_size // sf_vec_size)
    alpha = a_global_sf * b_global_sf
    b_kernel = interleave_gate_and_linear(b, group_size=16, dim=1).view(torch.float4_e2m1fn_x2)
    b_sf_kernel = swizzle_sf(
        interleave_gate_and_linear(
            unswizzle_sf(b_sf, weight_n, hidden_size).view(1, weight_n, hidden_size // sf_vec_size),
            group_size=16,
            dim=1,
        ),
        weight_n,
        hidden_size,
    ).view(1, weight_n, hidden_size // sf_vec_size)

    _c, c_sf = torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_rubin(
        a,
        b_kernel,
        a_sf_unswizzled,
        b_sf_kernel,
        alpha,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        global_sf_tensor,
        num_experts=1,
        top_k=1,
        num_local_experts=1,
        local_expert_offset=0,
        tile_size=tile_size,
        output_tensor=None,
        output_sf_tensor=None,
        scaling_vector_size=sf_vec_size,
        activation_type=int(ActivationType.Swiglu),
        swiglu_limit_scalar=swiglu_limit,
    )

    c_sf_rows = (
        unswizzle_sf(c_sf, max_num_permuted_tokens, interm_size, sf_vec_size)
        .view(torch.uint8)
        .view(max_num_permuted_tokens, -1)
    )
    # E4M3 NaN is exponent and mantissa all ones, either sign.
    is_nan = (c_sf_rows & 0x7F) == 0x7F
    permuted_idx = permuted_idx_to_expanded_idx[:num_valid_permuted_tokens]
    nan_rows = (permuted_idx == nan_token).nonzero().flatten()
    assert nan_rows.numel() == 1
    assert is_nan[nan_rows].all(), "the NaN accumulator row did not reach the output scales"
    other_rows = ((permuted_idx != nan_token) & (permuted_idx != -1)).nonzero().flatten()
    assert not is_nan[other_rows].any(), "NaN leaked into rows without a NaN input"


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on SM 107 (Rubin) GPUs",
)
@pytest.mark.parametrize("tile_size", [128, 256])
def test_nvfp4_gather_grouped_gemm_situ_rubin(tile_size: int):
    """SiTU epilogue on the Rubin NVFP4 gather+grouped GEMM kernel.

    Reduced grid vs the SwiGLU test: enough to compile both tile sizes and
    catch a dropped / swapped beta. The Blackwell test documents why the
    swap check is restricted to (128 tokens, top_k=1, ep=1).
    """
    num_tokens = 128
    top_k = 1
    ep_size = 1
    sf_vec_size = 16
    hidden_size = 4096
    interm_size = 8192
    num_experts = 256
    num_local_experts = num_experts // ep_size

    torch.manual_seed(20260727 + tile_size)
    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    token_final_scales, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    token_final_scales = token_final_scales.softmax(dim=-1).to(torch.float32)
    token_selected_experts[0] = 0

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_local_experts,
        tile_tokens_dim=tile_size,
    )

    max_num_permuted_tokens = permuted_idx_to_expanded_idx.size(0)
    num_valid_permuted_tokens = total_num_padded_tokens.item()

    a = torch.randint(-5, 5, (num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
    b = torch.randint(
        -5,
        5,
        (num_local_experts, interm_size * 2, hidden_size),
        dtype=torch.bfloat16,
        device="cuda",
    )

    a_global_sf = a.abs().max().float() / (448 * 6)
    b_global_sf = b.abs().amax(dim=(1, 2)).float() / (448 * 6)
    a, a_sf = torch.ops.trtllm.fp4_quantize(a, 1 / a_global_sf, sf_vec_size, False)
    a = a.view(torch.float4_e2m1fn_x2)
    a_sf_unswizzled = unswizzle_sf(a_sf, (num_tokens + 127) // 128 * 128, hidden_size)[:num_tokens]
    b, b_sf = torch.ops.trtllm.fp4_quantize(b, 1 / b_global_sf, sf_vec_size, False)
    b = b.view(torch.float4_e2m1fn_x2)
    b_sf = b_sf.view(num_local_experts, interm_size * 2, hidden_size // sf_vec_size)
    alpha = a_global_sf * b_global_sf

    b_interleaved = interleave_gate_and_linear(b.view(torch.uint8), group_size=16, dim=1).view(
        torch.float4_e2m1fn_x2
    )
    b_sf_unswizzled = unswizzle_sf(b_sf, interm_size * 2, hidden_size).view(
        num_local_experts, interm_size * 2, hidden_size // sf_vec_size
    )
    b_sf_unswizzled_interleaved = interleave_gate_and_linear(b_sf_unswizzled, group_size=16, dim=1)
    b_sf_interleaved = swizzle_sf(b_sf_unswizzled_interleaved, interm_size * 2, hidden_size).view(
        num_local_experts, interm_size * 2, hidden_size // sf_vec_size
    )

    permuted_idx_to_expanded_idx_list = permuted_idx_to_expanded_idx.cpu().tolist()
    tile_idx_to_mn_limit_list = tile_idx_to_mn_limit.cpu().tolist()

    # Zero-initialise: rows past a tile's mn_limit stay unwritten, and a stray
    # NaN scale byte would poison the reference and ``global_sf``.
    # ``torch.zeros`` has no CPU FP4 fill kernel, hence the uint8 view.
    a_gathered = torch.zeros(max_num_permuted_tokens, hidden_size // 2, dtype=torch.uint8).view(
        a.dtype
    )
    a_sf_gathered = torch.zeros(
        max_num_permuted_tokens, hidden_size // sf_vec_size, dtype=a_sf.dtype
    )
    for i in range(num_valid_permuted_tokens):
        if i >= tile_idx_to_mn_limit_list[i // tile_size]:
            continue
        expanded_idx = permuted_idx_to_expanded_idx_list[i]
        token_id = expanded_idx // top_k
        a_gathered[i] = a[token_id]
        a_sf_gathered[i] = a_sf_unswizzled[token_id]
    a_gathered = a_gathered.to(a.device)
    a_sf_gathered = a_sf_gathered.to(a.device)

    a_sf_gathered_swizzled = swizzle_sf(
        a_sf_gathered.view(max_num_permuted_tokens, hidden_size // sf_vec_size),
        max_num_permuted_tokens,
        hidden_size,
    )

    c_ref = cute_dsl_nvfp4_grouped_gemm_ref(
        a_gathered,
        b,
        a_sf_gathered_swizzled,
        b_sf,
        alpha,
        tile_idx_to_group_idx,
        num_non_exiting_tiles,
        tile_size=tile_size,
        output_dtype=torch.bfloat16,
        scaling_vector_size=sf_vec_size,
    )
    c_ref = situ_ref(c_ref)
    global_sf = c_ref[:num_valid_permuted_tokens].abs().max().float() / (448 * 6)
    c_ref, c_sf_ref = torch.ops.trtllm.fp4_quantize(c_ref, 1 / global_sf, sf_vec_size, False)

    op_kwargs = dict(
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        output_tensor=None,
        output_sf_tensor=None,
        scaling_vector_size=sf_vec_size,
        activation_type=ActivationType.SiTu,
        situ_beta=SITU_BETA,
        situ_linear_beta=SITU_LINEAR_BETA,
    )
    c, c_sf = torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_rubin(
        a,
        b_interleaved,
        a_sf_unswizzled,
        b_sf_interleaved,
        alpha,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        torch.tensor([1 / global_sf], dtype=torch.float32, device="cuda"),
        **op_kwargs,
    )

    valid_token_mask = torch.zeros(num_valid_permuted_tokens, dtype=torch.bool, device="cuda")
    for i in range(num_valid_permuted_tokens):
        if i >= tile_idx_to_mn_limit_list[i // tile_size]:
            continue
        valid_token_mask[i] = True

    num_valid_tokens = valid_token_mask.sum().item()
    if num_valid_tokens > 0:
        c_valid = c[:num_valid_permuted_tokens].view(torch.uint8)[valid_token_mask]
        c_ref_valid = c_ref[:num_valid_permuted_tokens][valid_token_mask]
        check_accuracy(c_valid, c_ref_valid, atol=1e-4, rtol=1e-4, percent=0.95)

        c_sf_unswizzled = unswizzle_sf(c_sf, max_num_permuted_tokens, interm_size, sf_vec_size)
        c_sf_ref_unswizzled = unswizzle_sf(
            c_sf_ref, max_num_permuted_tokens, interm_size, sf_vec_size
        )

        c_sf_valid = []
        c_sf_ref_valid = []
        for i in range(num_valid_permuted_tokens):
            if i >= tile_idx_to_mn_limit_list[i // tile_size]:
                continue
            c_sf_valid.append(c_sf_unswizzled[i])
            c_sf_ref_valid.append(c_sf_ref_unswizzled[i])

        c_sf_valid = torch.cat(c_sf_valid)
        c_sf_ref_valid = torch.cat(c_sf_ref_valid)
        check_accuracy(c_sf_valid, c_sf_ref_valid, atol=1e-4, rtol=1e-4, percent=0.95)

        c_swapped, _ = torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_rubin(
            a,
            b_interleaved,
            a_sf_unswizzled,
            b_sf_interleaved,
            alpha,
            tile_idx_to_group_idx,
            tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx,
            num_non_exiting_tiles,
            torch.tensor([1 / global_sf], dtype=torch.float32, device="cuda"),
            **{
                **op_kwargs,
                "situ_beta": SITU_LINEAR_BETA,
                "situ_linear_beta": SITU_BETA,
            },
        )
        swapped_valid = c_swapped[:num_valid_permuted_tokens].view(torch.uint8)[valid_token_mask]
        assert not torch.equal(c_valid, swapped_valid), (
            "Swapping situ_beta and situ_linear_beta produced a bit-identical "
            "output; the kernel is ignoring one of the SiTU constants."
        )


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on SM 107 (Rubin) GPUs",
)
@pytest.mark.parametrize(
    "num_tokens, num_experts, top_k, hidden_size, interm_size, tile_size",
    [
        # DeepSeek V3 Lite-like: small tokens with tile_size=128 and 256
        (16, 72, 6, 2560, 1536, 128),
        (16, 72, 6, 2560, 1536, 256),
        (8, 72, 6, 2560, 1536, 128),
        (8, 72, 6, 2560, 1536, 256),
        # Qwen3-30B-A3B-like: hidden_size=2048 (triggered Fix 7)
        (8, 128, 8, 2048, 1536, 128),
        (8, 128, 8, 2048, 1536, 256),
        # Very small: 1 token, tile_size=256 (triggered Fix 9)
        (1, 72, 6, 2560, 1536, 128),
        (1, 72, 6, 2560, 1536, 256),
        # Small tokens, high padding ratio
        (4, 72, 6, 2560, 1536, 256),
        (2, 128, 8, 2048, 1536, 256),
    ],
)
def test_nvfp4_gather_grouped_gemm_swiglu_rubin_small_tokens(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    interm_size: int,
    tile_size: int,
):
    """Test FC1 gather+SwiGLU kernel on Rubin with small num_tokens (high padding ratio).

    Covers configurations that triggered Fix 9 (pad_val crash with tile_size=256)
    and Qwen3-30B-A3B shapes (hidden_size=2048, Fix 7). Uses real moe_sort routing
    metadata (not synthetic).
    """
    sf_vec_size = 16
    num_local_experts = num_experts  # ep_size=1

    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    token_final_scales, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    token_final_scales = token_final_scales.softmax(dim=-1).to(torch.float32)

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_local_experts,
        tile_tokens_dim=tile_size,
    )

    max_num_permuted_tokens = permuted_idx_to_expanded_idx.size(0)
    n_tiles = num_non_exiting_tiles.item()

    a = torch.randint(-5, 5, (num_tokens, hidden_size), dtype=torch.int32, device="cuda").to(
        torch.bfloat16
    )
    b = torch.randint(
        -5,
        5,
        (num_local_experts, interm_size * 2, hidden_size),
        dtype=torch.int32,
        device="cuda",
    ).to(torch.bfloat16)

    a_global_sf = a.abs().max().float() / (448 * 6)
    b_global_sf = b.abs().amax(dim=(1, 2)).float() / (448 * 6)
    a, a_sf = torch.ops.trtllm.fp4_quantize(a, 1 / a_global_sf, sf_vec_size, False)
    a = a.view(torch.float4_e2m1fn_x2)
    a_sf_unswizzled = unswizzle_sf(a_sf, (num_tokens + 127) // 128 * 128, hidden_size)[:num_tokens]
    b, b_sf = torch.ops.trtllm.fp4_quantize(b, 1 / b_global_sf, sf_vec_size, False)
    b = b.view(torch.float4_e2m1fn_x2)
    b_sf = b_sf.view(num_local_experts, interm_size * 2, hidden_size // sf_vec_size)
    alpha = a_global_sf * b_global_sf

    b_interleaved = interleave_gate_and_linear(b.view(torch.uint8), group_size=16, dim=1).view(
        torch.float4_e2m1fn_x2
    )
    b_sf_unswizzled = unswizzle_sf(b_sf, interm_size * 2, hidden_size).view(
        num_local_experts, interm_size * 2, hidden_size // sf_vec_size
    )
    b_sf_unswizzled_interleaved = interleave_gate_and_linear(b_sf_unswizzled, group_size=16, dim=1)
    b_sf_interleaved = swizzle_sf(b_sf_unswizzled_interleaved, interm_size * 2, hidden_size).view(
        num_local_experts, interm_size * 2, hidden_size // sf_vec_size
    )

    # Compute reference: gather A using permuted_idx, then grouped GEMM + SwiGLU
    # Use uint8 + view because torch.zeros doesn't support Float4_e2m1fn_x2
    a_gathered = torch.zeros(
        max_num_permuted_tokens, hidden_size // 2, dtype=torch.uint8, device=a.device
    ).view(torch.float4_e2m1fn_x2)
    a_sf_gathered = torch.zeros(
        max_num_permuted_tokens, hidden_size // sf_vec_size, dtype=a_sf.dtype, device=a_sf.device
    )
    num_valid_permuted_tokens = n_tiles * tile_size
    tile_idx_to_mn_limit_list = tile_idx_to_mn_limit[:n_tiles].tolist()
    valid_token_mask = torch.zeros(num_valid_permuted_tokens, dtype=torch.bool, device="cuda")
    for i in range(min(num_valid_permuted_tokens, max_num_permuted_tokens)):
        # Routing metadata defines valid rows; expanded index zero is valid.
        if i >= tile_idx_to_mn_limit_list[i // tile_size]:
            continue
        valid_token_mask[i] = True
        expanded_idx = permuted_idx_to_expanded_idx[i].item()
        token_id = expanded_idx // top_k
        a_gathered[i] = a[token_id]
        a_sf_gathered[i] = a_sf_unswizzled[token_id]

    a_sf_gathered_swizzled = swizzle_sf(
        a_sf_gathered.view(max_num_permuted_tokens, hidden_size // sf_vec_size),
        max_num_permuted_tokens,
        hidden_size,
    )

    c_ref = cute_dsl_nvfp4_grouped_gemm_ref(
        a_gathered,
        b,
        a_sf_gathered_swizzled,
        b_sf,
        alpha,
        tile_idx_to_group_idx,
        num_non_exiting_tiles,
        tile_size=tile_size,
        output_dtype=torch.bfloat16,
        scaling_vector_size=sf_vec_size,
    )
    c_ref = swiglu_ref(c_ref)
    global_sf = c_ref[:num_valid_permuted_tokens].abs().max().float() / (448 * 6)
    if global_sf == 0:
        global_sf = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    c_ref, c_sf_ref = torch.ops.trtllm.fp4_quantize(c_ref, 1 / global_sf, sf_vec_size, False)

    c, c_sf = torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_rubin(
        a,
        b_interleaved,
        a_sf_unswizzled,
        b_sf_interleaved,
        alpha,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        torch.tensor([1 / global_sf], dtype=torch.float32, device="cuda"),
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        output_tensor=None,
        output_sf_tensor=None,
        scaling_vector_size=sf_vec_size,
        activation_type=ActivationType.Swiglu,
    )

    # Verify output for valid (non-padding) tokens from per-tile routing limits.
    num_valid_tokens = valid_token_mask.sum().item()
    assert num_valid_tokens == num_tokens * top_k
    c_valid = c[:num_valid_permuted_tokens].view(torch.uint8)[valid_token_mask]
    c_ref_valid = c_ref[:num_valid_permuted_tokens][valid_token_mask]
    check_accuracy(c_valid, c_ref_valid, atol=1e-4, rtol=1e-4, percent=0.95)


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on SM 107 (Rubin) GPUs",
)
@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize("ep_size", [1, 8, 32])
@pytest.mark.parametrize("top_k", [1, 2, 8])
@pytest.mark.parametrize("num_tokens", [128, 515, 1024, 8192])
def test_nvfp4_grouped_gemm_finalize_rubin(
    num_tokens: int, top_k: int, ep_size: int, tile_size: int
):
    """Test grouped GEMM with finalize fusion on Rubin (SM107).

    Same test logic as test_nvfp4_grouped_gemm_finalize_blackwell
    but calls the Rubin-specific custom op.
    """
    sf_vec_size = 16
    hidden_size = 4096
    interm_size = 8192
    num_experts = 256
    num_local_experts = num_experts // ep_size

    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    token_final_scales, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    token_final_scales = token_final_scales.softmax(dim=-1).to(torch.float32)

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_local_experts,
        tile_tokens_dim=tile_size,
    )

    max_num_permuted_tokens = permuted_idx_to_expanded_idx.size(0)
    a = torch.randint(
        -5, 5, (max_num_permuted_tokens, hidden_size), dtype=torch.int32, device="cuda"
    ).to(torch.bfloat16)
    b = torch.randint(
        -5,
        5,
        (num_local_experts, interm_size, hidden_size),
        dtype=torch.int32,
        device="cuda",
    ).to(torch.bfloat16)

    a_global_sf = a.abs().max().float() / (448 * 6)
    b_global_sf = b.abs().amax(dim=(1, 2)).float() / (448 * 6)
    a, a_sf = torch.ops.trtllm.fp4_quantize(a, 1 / a_global_sf, sf_vec_size, False)
    a = a.view(torch.float4_e2m1fn_x2)
    b, b_sf = torch.ops.trtllm.fp4_quantize(b, 1 / b_global_sf, sf_vec_size, False)
    b = b.view(torch.float4_e2m1fn_x2)
    b_sf = b_sf.view(num_local_experts, interm_size, hidden_size // sf_vec_size)
    alpha = a_global_sf * b_global_sf

    # Call Rubin finalize kernel
    c = torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_finalize_rubin(
        a,
        b,
        a_sf,
        b_sf,
        alpha,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        output_dtype=torch.bfloat16,
        scaling_vector_size=sf_vec_size,
    )

    # Compute reference for test_nvfp4_grouped_gemm_finalize_rubin
    c_ref = cute_dsl_nvfp4_grouped_gemm_ref(
        a,
        b,
        a_sf,
        b_sf,
        alpha,
        tile_idx_to_group_idx,
        num_non_exiting_tiles,
        tile_size=tile_size,
        output_dtype=torch.bfloat16,
        scaling_vector_size=sf_vec_size,
    )
    c_ref = torch.ops.trtllm.moe_unpermute(
        permuted_input=c_ref,
        expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
        topk_scales=token_final_scales,
    )
    match_ratio = torch.isclose(c, c_ref, rtol=1.6e-2, atol=1e-5).sum().item() / c.numel()
    assert match_ratio > 0.99


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on SM 107 (Rubin) GPUs",
)
@pytest.mark.parametrize(
    "num_tokens, num_experts, top_k, hidden_size, interm_size, tile_size",
    [
        # DeepSeek V3 Lite-like: 16 tokens, 72 experts, top_k=6, tile_size=128
        (16, 72, 6, 2560, 1536, 128),
        # DeepSeek V3 Lite-like: 16 tokens, 72 experts, top_k=6, tile_size=256 (CRASHES in e2e)
        (16, 72, 6, 2560, 1536, 256),
        # DeepSeek V3 Lite-like: 8 tokens
        (8, 72, 6, 2560, 1536, 128),
        (8, 72, 6, 2560, 1536, 256),
        # Qwen3-30B-A3B-like: 8 tokens, 128 experts, top_k=8
        (8, 128, 8, 2048, 1536, 128),
        (8, 128, 8, 2048, 1536, 256),
        # Very small: 1 token
        (1, 72, 6, 2560, 1536, 128),
        (1, 72, 6, 2560, 1536, 256),
        # Small tokens, high padding ratio
        (4, 72, 6, 2560, 1536, 256),
        (2, 128, 8, 2048, 1536, 256),
    ],
)
def test_nvfp4_grouped_gemm_finalize_rubin_small_tokens(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    interm_size: int,
    tile_size: int,
):
    """Test FC2 finalize kernel on Rubin with small num_tokens (high padding ratio).

    This reproduces the crashing e2e configuration where num_tokens is small
    relative to num_experts, causing most tile rows to be padding. Uses real
    moe_sort routing metadata (not synthetic).
    """
    sf_vec_size = 16
    num_local_experts = num_experts  # ep_size=1

    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    token_final_scales, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    token_final_scales = token_final_scales.softmax(dim=-1).to(torch.float32)

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_local_experts,
        tile_tokens_dim=tile_size,
    )

    max_num_permuted_tokens = permuted_idx_to_expanded_idx.size(0)
    n_tiles = num_non_exiting_tiles.item()
    print(
        f"\n[test_small_tokens] num_tokens={num_tokens}, num_experts={num_experts}, "
        f"top_k={top_k}, tile_size={tile_size}, "
        f"total_padded={max_num_permuted_tokens}, num_tiles={n_tiles}"
    )

    a = torch.randint(
        -5, 5, (max_num_permuted_tokens, hidden_size), dtype=torch.int32, device="cuda"
    ).to(torch.bfloat16)
    b = torch.randint(
        -5,
        5,
        (num_local_experts, interm_size, hidden_size),
        dtype=torch.int32,
        device="cuda",
    ).to(torch.bfloat16)

    a_global_sf = a.abs().max().float() / (448 * 6)
    b_global_sf = b.abs().amax(dim=(1, 2)).float() / (448 * 6)
    a, a_sf = torch.ops.trtllm.fp4_quantize(a, 1 / a_global_sf, sf_vec_size, False)
    a = a.view(torch.float4_e2m1fn_x2)
    b, b_sf = torch.ops.trtllm.fp4_quantize(b, 1 / b_global_sf, sf_vec_size, False)
    b = b.view(torch.float4_e2m1fn_x2)
    b_sf = b_sf.view(num_local_experts, interm_size, hidden_size // sf_vec_size)
    alpha = a_global_sf * b_global_sf

    # Call Rubin finalize kernel with real moe_sort routing data
    c = torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_finalize_rubin(
        a,
        b,
        a_sf,
        b_sf,
        alpha,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        output_dtype=torch.bfloat16,
        scaling_vector_size=sf_vec_size,
    )

    # Compute reference for test_nvfp4_grouped_gemm_finalize_rubin_small_tokens
    c_ref = cute_dsl_nvfp4_grouped_gemm_ref(
        a,
        b,
        a_sf,
        b_sf,
        alpha,
        tile_idx_to_group_idx,
        num_non_exiting_tiles,
        tile_size=tile_size,
        output_dtype=torch.bfloat16,
        scaling_vector_size=sf_vec_size,
    )
    c_ref = torch.ops.trtllm.moe_unpermute(
        permuted_input=c_ref,
        expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
        topk_scales=token_final_scales,
    )
    match_ratio = torch.isclose(c, c_ref, rtol=1.6e-2, atol=1e-5).sum().item() / c.numel()
    assert match_ratio > 0.99


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on SM 107 (Rubin) GPUs",
)
@pytest.mark.parametrize("tile_size", [64, 128, 256])
@pytest.mark.parametrize("ep_size", [1, 8, 32])
@pytest.mark.parametrize("top_k", [1, 2, 8])
@pytest.mark.parametrize("num_tokens", [128, 515, 1024, 8192])
def test_bf16_gather_grouped_gemm_swiglu_rubin(
    num_tokens: int,
    top_k: int,
    ep_size: int,
    tile_size: int,
):
    """Test BF16 gather-based grouped GEMM with SwiGLU fusion on Rubin (SM107).

    Uses torch.ops.trtllm.cute_dsl_bf16_gather_grouped_gemm_swiglu_rubin.
    No scale factors or quantization — direct BF16 inputs/outputs.
    """
    hidden_size = 4096
    interm_size = 8192
    num_experts = 256
    num_local_experts = num_experts // ep_size
    interleave_granularity = 32

    # Generate routing information
    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    token_final_scales, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    token_final_scales = token_final_scales.softmax(dim=-1).to(torch.float32)
    token_selected_experts[0] = 0

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_local_experts,
        tile_tokens_dim=tile_size,
    )

    max_num_permuted_tokens = permuted_idx_to_expanded_idx.size(0)
    num_valid_permuted_tokens = total_num_padded_tokens.item()

    # Create BF16 input tensors
    a = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(
        num_local_experts, interm_size * 2, hidden_size, dtype=torch.bfloat16, device="cuda"
    )
    alpha = torch.ones(num_local_experts, dtype=torch.float32, device="cuda")

    # Interleave weights for SwiGLU: [up_0:64, gate_64:128, ...]
    b_interleaved = interleave_linear_and_gate(
        b.view(torch.uint8), group_size=interleave_granularity, dim=1
    ).view(torch.bfloat16)

    # Compute reference: gather A, GEMM per group, SwiGLU
    permuted_idx_list = permuted_idx_to_expanded_idx.cpu().tolist()
    tile_group_list = tile_idx_to_group_idx.cpu().tolist()
    tile_mn_limit_list = tile_idx_to_mn_limit.cpu().tolist()

    c_ref = torch.zeros(max_num_permuted_tokens, interm_size, dtype=torch.float32, device="cuda")
    for tile_idx in range(num_non_exiting_tiles.item()):
        group_idx = tile_group_list[tile_idx]
        mn_limit = tile_mn_limit_list[tile_idx]
        start = tile_idx * tile_size
        end = min(start + tile_size, mn_limit)

        for i in range(start, end):
            token_id = permuted_idx_list[i] // top_k
            a_row = a[token_id].float()
            gemm_row = a_row @ b_interleaved[group_idx].float().T * alpha[group_idx].item()
            # SwiGLU on interleaved result
            out_row = torch.zeros(interm_size, dtype=torch.float32, device="cuda")
            for n_block in range(0, interm_size * 2, 2 * interleave_granularity):
                up = gemm_row[n_block : n_block + interleave_granularity]
                gate = gemm_row[
                    n_block + interleave_granularity : n_block + 2 * interleave_granularity
                ]
                out_start = n_block // 2
                out_row[out_start : out_start + interleave_granularity] = up * (
                    gate * torch.sigmoid(gate)
                )
            c_ref[i] = out_row

    # Build valid mask for accuracy checking
    valid_mask = torch.zeros(num_valid_permuted_tokens, dtype=torch.bool, device="cuda")
    for i in range(num_valid_permuted_tokens):
        if i < tile_mn_limit_list[i // tile_size]:
            valid_mask[i] = True
    c_ref_valid = c_ref[:num_valid_permuted_tokens][valid_mask]

    # Test all valid autotuner candidate tactics via direct runner call
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        Sm107ContiguousGatherGroupedGemmSwigluFusionRunner,
    )

    runner = Sm107ContiguousGatherGroupedGemmSwigluFusionRunner(
        num_experts, top_k, num_local_experts, 0, tile_size
    )
    inputs = [
        a,
        b_interleaved,
        alpha,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
    ]
    tactics = runner.get_valid_tactics(inputs, None)
    assert len(tactics) > 0, f"No valid tactics for tile_size={tile_size}"

    failed = []
    for tactic in tactics:
        mma_tiler, _, cluster, _ = tactic
        label = f"mma={mma_tiler[:2]} cluster={cluster}"
        with torch.inference_mode():
            c = runner.forward(inputs, tactic=tactic)
        c_valid = c[:num_valid_permuted_tokens].float()[valid_mask]
        if c_ref_valid.numel() > 0:
            match = (
                torch.isclose(c_valid, c_ref_valid, rtol=1e-2, atol=0.5).sum().item()
                / c_ref_valid.numel()
            )
            if match < 0.95:
                failed.append(f"{label}: match={match:.4f}")
    assert not failed, (
        f"tile_size={tile_size}: {len(failed)}/{len(tactics)} tactics failed:\n  "
        + "\n  ".join(failed)
    )


def _skip_if_no_locality_domain():
    is_locality_domain_enabled.cache_clear()
    if not is_locality_domain_enabled():
        pytest.skip("locality domain localization is not enabled/supported on this system")


def _setup_locality_domain_routing(num_tokens, num_experts, num_local_experts, top_k, tile_size):
    torch.manual_seed(42)
    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    token_final_scales, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    token_final_scales = token_final_scales.softmax(dim=-1).to(torch.float32)
    token_selected_experts[0] = 0

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_local_experts,
        tile_tokens_dim=tile_size,
    )

    return (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
        token_final_scales,
    )


def _valid_permuted_token_mask(tile_idx_to_mn_limit, num_valid, tile_size):
    tile_idx_to_mn_limit_list = tile_idx_to_mn_limit.cpu().tolist()
    valid_mask = torch.zeros(num_valid, dtype=torch.bool, device=tile_idx_to_mn_limit.device)
    for row_idx in range(num_valid):
        if row_idx < tile_idx_to_mn_limit_list[row_idx // tile_size]:
            valid_mask[row_idx] = True
    return valid_mask


def _create_quantized_locality_domain_inputs(num_tokens, hidden_size, sf_vec_size=16, seed=42):
    torch.manual_seed(seed)
    a = torch.randint(-5, 5, (num_tokens, hidden_size), dtype=torch.int32, device="cuda").to(
        torch.bfloat16
    )
    a_global_sf = a.abs().max().float() / (448 * 6)
    a_fp4, a_sf = torch.ops.trtllm.fp4_quantize(a, 1 / a_global_sf, sf_vec_size, False)
    a_fp4 = a_fp4.view(torch.float4_e2m1fn_x2)
    a_sf_unswizzled = unswizzle_sf(a_sf, (num_tokens + 127) // 128 * 128, hidden_size)[:num_tokens]
    return a_fp4, a_sf_unswizzled, a_global_sf


def _create_quantized_locality_domain_weights(
    num_local_experts, interm_size, hidden_size, sf_vec_size=16, seed=123
):
    torch.manual_seed(seed)
    weight = torch.randint(
        -5, 5, (num_local_experts, interm_size * 2, hidden_size), dtype=torch.int32, device="cuda"
    ).to(torch.bfloat16)
    weight_global_sf = weight.abs().amax(dim=(1, 2)).float() / (448 * 6)
    weight_fp4, weight_sf = torch.ops.trtllm.fp4_quantize(
        weight, 1 / weight_global_sf, sf_vec_size, False
    )
    weight_fp4 = weight_fp4.view(torch.float4_e2m1fn_x2)
    weight_sf = weight_sf.view(num_local_experts, interm_size * 2, hidden_size // sf_vec_size)

    weight_interleaved = interleave_gate_and_linear(
        weight_fp4.view(torch.uint8), group_size=16, dim=1
    ).view(torch.float4_e2m1fn_x2)
    weight_sf_unswizzled = unswizzle_sf(weight_sf, interm_size * 2, hidden_size).view(
        num_local_experts, interm_size * 2, hidden_size // sf_vec_size
    )
    weight_sf_unswizzled_interleaved = interleave_gate_and_linear(
        weight_sf_unswizzled, group_size=16, dim=1
    )
    weight_sf_interleaved = swizzle_sf(
        weight_sf_unswizzled_interleaved, interm_size * 2, hidden_size
    ).view(num_local_experts, interm_size * 2, hidden_size // sf_vec_size)

    return weight_interleaved, weight_sf_interleaved, weight_global_sf


def test_moe_output_memset_aux_stream_guard_requires_full_aux_state():
    from tensorrt_llm._torch.utils import AuxStreamType, EventType

    backend = SimpleNamespace(event_dict={EventType.Main: object()}, aux_stream_dict={})

    assert not CuteDslFusedMoE._has_moe_output_memset_aux_stream(backend)

    backend.event_dict[EventType.MoeOutputMemset] = object()
    backend.aux_stream_dict[AuxStreamType.MoeOutputMemset] = object()

    assert CuteDslFusedMoE._has_moe_output_memset_aux_stream(backend)


def test_runner_tactics_match_tile_size_unwraps_locality_domain_runner():
    class OuterRunner:
        pass

    class FakeOpRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile, **kwargs):
            return []

        def forward(self, inputs, tactic):
            return None

    op_runner = FakeOpRunner()
    runner = LocalityDomainConcurrentTunableRunner(
        op_runner,
        SimpleNamespace(num_partitions=2),
        2,
        lambda *_: None,
    )
    outer_runner = OuterRunner()
    matching_tactic = ((128, 128, 64), (128, 128, 16), (1, 1), False)
    mismatched_tactic = ((64, 128, 64), (64, 128, 16), (1, 1), False)
    assert _runner_tactics_match_tile_size(
        [(outer_runner, 128), (runner, matching_tactic)],
        OuterRunner,
        (FakeOpRunner,),
    )
    assert not _runner_tactics_match_tile_size(
        [(outer_runner, 128), (runner, mismatched_tactic)],
        OuterRunner,
        (FakeOpRunner,),
    )


@pytest.mark.cpu_only
def test_fc1_failure_joins_output_clear() -> None:
    main, side, fork, done = Mock(), Mock(), Mock(), Mock()
    output = Mock(is_cuda=True)
    with (
        patch.object(torch.cuda, "current_stream", return_value=main),
        patch.object(torch.cuda, "stream"),
        patch.object(cutedsl_output, "clear_expert_output") as clear,
        pytest.raises(RuntimeError, match="FC1 failed"),
        cutedsl_output.clear_output_during_fc1(output, Mock(), 128, 1, 1, False, side, fork, done),
    ):
        clear.assert_called_once()
        done.record.assert_called_once_with(side)
        done.wait.assert_not_called()
        raise RuntimeError("FC1 failed")
    done.wait.assert_called_once_with(main)


@pytest.mark.cpu_only
def test_fc12_capture_matches_each_chunks_own_routing_tile(monkeypatch: pytest.MonkeyPatch) -> None:
    class InnerRunner(TunableRunner):
        def get_valid_tactics(self, inputs, profile, **kwargs):
            return [((128, 128, 256),), ((256, 128, 256),)]

        def forward(self, inputs, tactic):
            return inputs[0]

    # Capture two FC12 launches as in a chunked forward. Only tile choice is
    # needed here, so stand in for the SM107-only inner MMA runner.
    monkeypatch.setattr(nvfp4_runners, "_TILE_SIZE_CHECKED_RUNNERS", (InnerRunner,))
    geometry = dict(num_experts=1, top_k=1, num_local_experts=1, local_expert_offset=0)
    outer = cutedsl_runners.CuteDslFc12FusedMoENvfp4Runner(lambda *args: None, **geometry)
    inner = InnerRunner()
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "SM107")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 7))
    monkeypatch.setenv("TLLM_PROFILING_TIMER", "cuda_event")
    tuner = AutoTuner()
    inputs = [torch.empty(0)]
    with tuner.capture() as capture:
        for _ in range(2):
            tuner.choose_one("outer", [outer], TuningConfig(), inputs)
            tuner.choose_one("inner", [inner], TuningConfig(), inputs)
    actual = {
        (outer_a[1], inner_a[1][0][0], outer_b[1], inner_b[1][0][0])
        for outer_a, inner_a, outer_b, inner_b in capture
    }
    assert actual == {(a, a, b, b) for a in (128, 256) for b in (128, 256)}

    # Another format ends the NVFP4 invocation, even if both select the same tile.
    standalone = (inner, ((256, 128, 256),))
    assert not outer.runner_tactic_comb_checker([(outer, 128), standalone])
    for runner_cls in (
        cutedsl_runners.CuteDslFusedMoEBF16Runner,
        cutedsl_runners.CuteDslFusedMoEMxfp8Runner,
    ):
        other = runner_cls(lambda *args: None, **geometry)
        assert outer.runner_tactic_comb_checker([(outer, 128), (other, 128), standalone])

    # A fixed FC12 tile constrains its own replay, not a later standalone grouped kernel.
    outer.executed_tile = 128
    assert outer.runner_tactic_comb_checker([(outer, 128), standalone])
    assert not outer.runner_tactic_comb_checker([(outer, 256), standalone])


def test_locality_domain_concurrent_tunable_runner_delegates_and_launches_all_partitions():
    class FakeOpRunner(TunableRunner):
        def __init__(self):
            self.tactics_call = None

        def unique_id(self):
            return ("fake-op", 7)

        def get_valid_tactics(self, inputs, profile, **kwargs):
            self.tactics_call = (id(inputs), profile, kwargs)
            return [-1, ("fast", 128)]

        def forward(self, /, inputs, *, tactic=-1, **kwargs):
            raise AssertionError("the wrapper must call launch_fn, not the op runner")

    class FakeRuntime:
        def __init__(self, topology):
            self.topology = topology
            self.events = []

        def topology_identity(self):
            return self.topology

        def fork(self):
            self.events.append(("fork",))

        @contextmanager
        def partition_context(self, partition_id):
            self.events.append(("enter", partition_id))
            yield
            self.events.append(("exit", partition_id))

        def join(self):
            self.events.append(("join",))

    op_runner = FakeOpRunner()
    runtime = FakeRuntime(((100, 212), (100, 212), (12, 212)))
    inputs = [torch.empty(1)]

    def launch(partition_id, launch_inputs, tactic):
        runtime.events.append(("launch", partition_id, id(launch_inputs), tactic))

    runner = LocalityDomainConcurrentTunableRunner(op_runner, runtime, 3, launch)
    profile = OptimizationProfile()

    assert runner.get_valid_tactics(inputs, profile, marker="x") == [-1, ("fast", 128)]
    assert op_runner.tactics_call == (id(inputs), profile, {"marker": "x"})
    assert runner.unique_id()[0] == op_runner.unique_id()
    assert runner.op_runner is op_runner

    other_runtime = FakeRuntime(((106, 212), (106, 212), (0, 212)))
    other_runner = LocalityDomainConcurrentTunableRunner(op_runner, other_runtime, 3, launch)
    assert runner.unique_id() != other_runner.unique_id()

    tactic = ("chosen", 256)
    assert runner(inputs, tactic=tactic) is None
    assert runtime.events == [
        ("fork",),
        ("enter", 0),
        ("launch", 0, id(inputs), tactic),
        ("exit", 0),
        ("enter", 1),
        ("launch", 1, id(inputs), tactic),
        ("exit", 1),
        ("enter", 2),
        ("launch", 2, id(inputs), tactic),
        ("exit", 2),
        ("join",),
    ]


@pytest.mark.parametrize(
    "runner_cls,num_inputs,output_idx,tile_sizes",
    [
        (cutedsl_runners.CuteDslFusedMoENvfp4Runner, 5, 4, [128, 256, 512]),
        (cutedsl_runners.CuteDslFusedMoEBF16Runner, 4, 3, [64, 128, 256]),
    ],
)
def test_locality_domain_outer_preparation_disables_memset_overlap(
    monkeypatch: pytest.MonkeyPatch,
    runner_cls: type[
        cutedsl_runners.CuteDslFusedMoENvfp4Runner | cutedsl_runners.CuteDslFusedMoEBF16Runner
    ],
    num_inputs: int,
    output_idx: int,
    tile_sizes: list[int],
) -> None:
    monkeypatch.setattr(nvfp4_runners, "get_sm_version", lambda: 107)
    preparation_calls = []

    def forward_impl(*args: torch.Tensor, **kwargs: int | bool) -> torch.Tensor:
        preparation_calls.append((args, kwargs))
        return args[output_idx]

    runner = runner_cls(
        forward_impl,
        num_experts=1,
        top_k=1,
        num_local_experts=1,
        local_expert_offset=0,
        workload_identity=("locality_domain",),
        prime_inner_tactics=True,
    )
    inputs = [torch.empty(0) for _ in range(num_inputs)]

    result = runner(inputs, tactic=-1, do_preparation=True)

    assert result is inputs[output_idx]
    assert [kwargs["tile_size"] for _, kwargs in preparation_calls] == tile_sizes
    for args, kwargs in preparation_calls:
        assert args == tuple(inputs)
        assert kwargs["enable_alltoall"] is False
        assert kwargs["overlap_moe_output_memset"] is False


@pytest.mark.parametrize(
    "module_name,runner_name,num_inputs,output_idx",
    [
        ("cutedsl.runners", "CuteDslFusedMoENvfp4Runner", 5, 4),
        ("cutedsl.runners", "CuteDslFusedMoEBF16Runner", 4, 3),
        # The subclass production instantiates for CUTEDSL_FC12. It overrides
        # _tile_sizes, so a green result on the parent is not evidence about it.
        ("cutedsl.fused_fc12.nvfp4", "CuteDslFc12FusedMoENvfp4Runner", 5, 4),
    ],
)
def test_workload_identity_alone_does_not_prime_inner_tactics(
    monkeypatch,
    module_name: str,
    runner_name: str,
    num_inputs: int,
    output_idx: int,
):
    """workload_identity is a cache key, not a "forward_impl nests tuning" flag.

    Non-locality-domain backends (e.g. CuteDslFc12FusedMoE, which keys the outer
    tactic on the activation epilogue) pass a workload_identity, but their
    ``run_moe_*_impl`` has no ``overlap_moe_output_memset`` parameter; priming
    them raises TypeError during autotuner warmup.
    """
    import importlib

    monkeypatch.setattr(nvfp4_runners, "get_sm_version", lambda: 107)
    preparation_calls = []

    def forward_impl(*args, enable_alltoall=False, tile_size=128):
        # Mirrors the single-op signature: no ``overlap_moe_output_memset``,
        # so any priming call is a TypeError.
        preparation_calls.append((args, tile_size))
        return args[output_idx]

    module = importlib.import_module(f"tensorrt_llm._torch.moe.fused_moe.{module_name}")
    runner_cls = getattr(module, runner_name)
    runner = runner_cls(
        forward_impl,
        num_experts=1,
        top_k=1,
        num_local_experts=1,
        local_expert_offset=0,
        workload_identity=(int(ActivationType.SiTu), 1.0, 0.5),
    )
    assert runner.prime_inner_tactics is False
    inputs = [torch.empty(0) for _ in range(num_inputs)]

    result = runner(inputs, tactic=-1, do_preparation=True)

    assert result is inputs[output_idx]
    assert preparation_calls == []


@pytest.mark.parametrize("reason", ["disabled", "no_aux_stream", "too_many_tokens"])
def test_quantize_input_async_falls_back_to_sync(monkeypatch, reason: str):
    """Without an aux stream, with the kill switch off, or for a batch above
    the token cap (prefill), the async quantization is the synchronous one and
    hands back no event to join."""
    from tensorrt_llm._torch.moe.fused_moe.cutedsl.grouped_gemm import nvfp4

    monkeypatch.setattr(nvfp4, "ASYNC_INPUT_QUANT", reason != "disabled")
    monkeypatch.setattr(
        nvfp4, "ASYNC_INPUT_QUANT_MAX_TOKENS", 1 if reason == "too_many_tokens" else 2
    )
    calls = []
    backend = SimpleNamespace(
        quantize_input=lambda x, post_quant_comm: calls.append(post_quant_comm) or (x, None),
        _has_moe_output_memset_aux_stream=lambda: reason != "no_aux_stream",
    )
    x = torch.empty(2, 4)

    x_q, x_sf, event = TrtllmCutedslGroupedGemmNvfp4Impl.quantize_input_async(backend, x)

    assert x_q is x and x_sf is None and event is None
    assert calls == [False]


@pytest.mark.parametrize("num_tokens, reaches_aux_stream_check", [(1024, True), (1025, False)])
def test_quantize_input_async_token_cap_boundary(
    monkeypatch, num_tokens: int, reaches_aux_stream_check: bool
):
    """With the production cap, a 1024-token batch is still eligible for the
    aux stream and a 1025-token batch (prefill) is quantized synchronously."""
    from tensorrt_llm._torch.moe.fused_moe.cutedsl.grouped_gemm import nvfp4

    monkeypatch.setattr(nvfp4, "ASYNC_INPUT_QUANT", True)
    assert nvfp4.ASYNC_INPUT_QUANT_MAX_TOKENS == 1024
    aux_stream_checks = []
    backend = SimpleNamespace(
        quantize_input=lambda x, post_quant_comm: (x, None),
        # Declining the aux stream keeps the test on CPU; whether the check is
        # reached shows which side of the cap the batch is on.
        _has_moe_output_memset_aux_stream=lambda: aux_stream_checks.append(1) or False,
    )
    x = torch.empty(num_tokens, 4)

    x_q, x_sf, event = TrtllmCutedslGroupedGemmNvfp4Impl.quantize_input_async(backend, x)

    assert x_q is x and x_sf is None and event is None
    assert bool(aux_stream_checks) == reaches_aux_stream_check


def test_bf16_leaf_offers_no_async_input_quantization():
    """The scheduler forks input quantization only for a backend that defines
    ``quantize_input_async``; BF16 input has nothing to quantize."""
    assert not hasattr(TrtllmCutedslGroupedGemmBf16Impl, "quantize_input_async")


def test_join_pending_x_ready_waits_once():
    waits = []
    backend = SimpleNamespace(_pending_x_ready_event=SimpleNamespace(wait=lambda: waits.append(1)))
    join = TrtllmCutedslGroupedGemmNvfp4Impl._join_pending_x_ready

    join(backend)
    join(backend)

    assert waits == [1]
    assert backend._pending_x_ready_event is None


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() < 100,
    reason="NVFP4 quantization needs SM100+",
)
def test_quantize_input_async_matches_sync():
    """The aux-stream quantization produces the same bytes as the main-stream one."""
    from tensorrt_llm._torch.utils import AuxStreamType, EventType

    hidden = 256
    backend = SimpleNamespace(
        hidden_size=hidden,
        scaling_vector_size=16,
        fc31_input_scale=torch.tensor([1.0], device="cuda"),
        aux_stream_dict={AuxStreamType.MoeOutputMemset: torch.cuda.Stream()},
        event_dict={
            EventType.Main: torch.cuda.Event(),
            EventType.MoeOutputMemset: torch.cuda.Event(),
        },
        _x_quant_event=torch.cuda.Event(),
    )
    cls = TrtllmCutedslGroupedGemmNvfp4Impl
    backend.quantize_input = cls.quantize_input.__get__(backend)
    backend._has_moe_output_memset_aux_stream = cls._has_moe_output_memset_aux_stream.__get__(
        backend
    )
    x = torch.randn(8, hidden, dtype=torch.bfloat16, device="cuda")

    ref_q, ref_sf = backend.quantize_input(x, post_quant_comm=False)
    x_q, x_sf, event = cls.quantize_input_async(backend, x)
    assert event is backend._x_quant_event
    event.wait()

    assert torch.equal(x_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(x_sf.view(torch.uint8), ref_sf.view(torch.uint8))


def test_fc12_warmup_preparation_does_not_call_the_fused_impl(monkeypatch):
    """Drive the real FC12 runner through do_preparation, on CPU.

    The runner is built through ``CuteDslFc12FusedMoE.run_moe_nvfp4`` so the
    workload_identity and the forward_impl are production's. Priming the
    fused impl would raise ``TypeError: ... unexpected keyword argument
    'overlap_moe_output_memset'`` at kwarg binding, before any CUDA work.
    """
    import inspect

    from tensorrt_llm._torch.moe.fused_moe.cutedsl.fused_fc12 import nvfp4 as fc12

    captured = {}

    class _SpyRunner(fc12.CuteDslFc12FusedMoENvfp4Runner):
        def __init__(self, **kwargs):
            captured.update(kwargs)
            captured["runner"] = self
            super().__init__(**kwargs)

        def forward(self, inputs, tactic, do_preparation=False):
            if do_preparation:
                return super().forward(inputs, tactic=tactic, do_preparation=True)
            # The steady-state launch needs a GPU and is not on trial.
            return inputs[4]

    monkeypatch.setattr(fc12, "CuteDslFc12FusedMoENvfp4Runner", _SpyRunner)
    monkeypatch.setattr(
        fc12.AutoTuner,
        "get",
        staticmethod(
            lambda: SimpleNamespace(choose_one=lambda op, runners, cfg, inputs: (runners[0], 128))
        ),
    )

    num_tokens, hidden = 4, 16
    impl_calls = []
    backend = SimpleNamespace(
        has_nvfp4=True,
        num_slots=8,
        hidden_size=hidden,
        use_fused_finalize=True,
        activation_type=ActivationType.SiTu,
        act_alpha=4.0,
        act_beta=25.0,
        routing_method=None,
    )
    for name in ("_situ_betas", "_epilogue_identity"):
        setattr(backend, name, getattr(fc12.TrtllmCutedslFusedFc12Nvfp4Impl, name).__get__(backend))
    # Bound, like production's ``self.run_moe_nvfp4_impl``.
    real_impl = fc12.TrtllmCutedslFusedFc12Nvfp4Impl.run_moe_nvfp4_impl.__get__(backend)

    def tracking_impl(*args, **kwargs):
        impl_calls.append(kwargs)
        return real_impl(*args, **kwargs)

    backend.run_moe_nvfp4_impl = tracking_impl
    weight_view = SimpleNamespace(expert_size_per_partition=8, slot_start=0)

    inputs = dict(
        x=torch.empty(num_tokens, hidden, dtype=torch.bfloat16),
        token_selected_experts=torch.zeros(num_tokens, 2, dtype=torch.int32),
        token_final_scales=torch.ones(num_tokens, 2),
        x_sf=torch.empty(0),
        moe_output=torch.empty(num_tokens, hidden, dtype=torch.bfloat16),
        weight_view=weight_view,
    )
    out = fc12.TrtllmCutedslFusedFc12Nvfp4Impl.run_moe_nvfp4(backend, **inputs)
    assert out.shape == (num_tokens, hidden)

    # Positive control: the activation-keyed identity is non-None.
    assert captured["workload_identity"] == (int(ActivationType.SiTu), 4.0, 25.0)

    runner = captured["runner"]
    assert runner.prime_inner_tactics is False
    ordered = [
        inputs[k]
        for k in (
            "x",
            "token_selected_experts",
            "token_final_scales",
            "x_sf",
            "moe_output",
            "weight_view",
        )
    ]
    assert runner(ordered, tactic=-1, do_preparation=True) is ordered[4]
    assert impl_calls == [], f"warmup priming reached the fused impl with {impl_calls}"
    # And the reason it must not: the impl cannot take that kwarg.
    assert (
        "overlap_moe_output_memset"
        not in inspect.signature(fc12.TrtllmCutedslFusedFc12Nvfp4Impl.run_moe_nvfp4_impl).parameters
    )


def _cute_dsl_eligibility(activation: str = "Swiglu", **deployment_kwargs):
    """``can_implement`` verdict for NVFP4 on an SM107 machine with Rubin DSL."""
    from tensorrt_llm._torch.moe.fused_moe.impl_contract import (
        MoEDeployment,
        MoEEnvironment,
        MoEProblem,
    )
    from tensorrt_llm._torch.moe.fused_moe.impl_environment import MoEDep

    problem = MoEProblem(quant="NVFP4", dtype_act=torch.bfloat16, activation=activation)
    deployment = MoEDeployment(
        ep_size=1,
        tp_size=1,
        parallel_size=1,
        use_dp=False,
        num_slots=8,
        env=MoEEnvironment(
            sm=107,
            available_deps=(MoEDep.CUTEDSL_RUBIN.value, MoEDep.LOCALITY_DOMAIN.value),
        ),
        **deployment_kwargs,
    )
    return TrtllmCutedslGroupedGemmNvfp4Impl.can_implement(problem, deployment)


@pytest.mark.parametrize(
    ("intermediate_size_per_partition", "hidden_size", "enabled"),
    [
        pytest.param(768, 2048, True, id="halves-are-128-multiples"),
        # Qwen3-235B-A22B / GLM-4.5 at moe_tp_size=8: 2 * 192 = 384 splits into 192.
        pytest.param(192, 4096, False, id="fc1-half-not-128-multiple"),
        # GPT-OSS-120B hidden size: FC2 halves of 1440.
        pytest.param(2880, 2880, False, id="fc2-half-not-128-multiple"),
    ],
)
def test_locality_domain_plan_vetoes_shards_the_kernels_cannot_tile(
    intermediate_size_per_partition, hidden_size, enabled
):
    """The default split halves FC1 N and FC2 N; a half that is not a 128-row
    multiple falls back to the full-GPU kernels instead of failing at warmup."""
    from tensorrt_llm._torch.locality_domain.policy import PartitionPlan
    from tensorrt_llm._torch.moe.fused_moe.cutedsl.locality_domain import CuteDslLocalityDomainMixin

    host = SimpleNamespace(
        intermediate_size_per_partition=intermediate_size_per_partition,
        hidden_size=hidden_size,
    )
    plan = PartitionPlan(enabled=True, num_partitions=2)
    adjusted = CuteDslLocalityDomainMixin._adjust_locality_domain_plan(host, plan)
    assert adjusted.enabled is enabled
    if enabled:
        assert adjusted is plan
    else:
        assert "multiple of 128" in adjusted.reason_if_disabled
    disabled = PartitionPlan(enabled=False, reason_if_disabled="policy off")
    assert CuteDslLocalityDomainMixin._adjust_locality_domain_plan(host, disabled) is disabled


@pytest.mark.parametrize(
    ("fc1_n", "fc2_n"),
    [
        pytest.param(384, 4096, id="fc1-half-odd-multiple-of-64"),
        pytest.param(1536, 2880, id="fc2-half-not-128-multiple"),
    ],
)
def test_locality_domain_split_rejects_shards_the_kernels_cannot_tile(fc1_n, fc2_n):
    """The split checks the stored widths itself, so a weight padded past what
    the plan veto saw fails at load instead of at warmup."""
    from tensorrt_llm._torch.locality_domain.policy import PartitionPlan
    from tensorrt_llm._torch.moe.fused_moe.cutedsl.locality_domain import CuteDslLocalityDomainMixin

    host = SimpleNamespace(
        _locality_domain_plan=PartitionPlan(enabled=True, num_partitions=2),
        w3_w1_weight=torch.empty(1, fc1_n, 8),
        w2_weight=torch.empty(1, fc2_n, 8),
    )
    with pytest.raises(ValueError, match="multiple of 128"):
        CuteDslLocalityDomainMixin._split_weights_for_locality_domain(host)


def test_locality_domain_mixin_precedes_moe_impl_base():
    """The mixin's lifecycle overrides chain to super(), so with the bases
    swapped MoEImplBase's defaults would silently win; every host must list
    the mixin first."""
    import tensorrt_llm._torch.moe.fused_moe  # noqa: F401  (registers every leaf)
    from tensorrt_llm._torch.moe.fused_moe.cutedsl.locality_domain import CuteDslLocalityDomainMixin
    from tensorrt_llm._torch.moe.fused_moe.impl_base import MoEImplBase

    hosts = []
    pending = list(CuteDslLocalityDomainMixin.__subclasses__())
    while pending:
        cls = pending.pop()
        hosts.append(cls)
        pending.extend(cls.__subclasses__())
    assert hosts
    for cls in hosts:
        mro = cls.__mro__
        if MoEImplBase in mro:
            assert mro.index(CuteDslLocalityDomainMixin) < mro.index(MoEImplBase), cls


def test_cute_dsl_locality_domain_rejects_eplb():
    """Localized shards cannot follow EPLB migration, so selection declines."""
    from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoERejectReason

    verdict = _cute_dsl_eligibility(locality_domain_requested=True, eplb_enabled=True)
    assert not verdict.eligible
    assert verdict.reject_reason is MoERejectReason.EPLB_UNSUPPORTED
    assert _cute_dsl_eligibility(locality_domain_requested=True).eligible
    assert _cute_dsl_eligibility(eplb_enabled=True).eligible


def test_cute_dsl_sm107_requires_fused_finalize():
    """SM107 has no unfused FC2, so disabling finalize fusion declines."""
    from tensorrt_llm._torch.moe.fused_moe.impl_contract import MoERejectReason

    verdict = _cute_dsl_eligibility(fused_finalize_enabled=False)
    assert not verdict.eligible
    assert verdict.reject_reason is MoERejectReason.FINALIZE_FUSION_REQUIRED


def test_cute_dsl_nvfp4_admits_relu2_on_rubin():
    """The NVFP4 FC1 fuses Relu2 too; only the BF16 leaf is SwiGLU-only."""
    verdict = _cute_dsl_eligibility(activation="Relu2")
    assert verdict.eligible, verdict.detail


def test_cute_dsl_locality_domain_disables_dwdp():
    """DWDP rebinds parameters, so it stays off rather than raising."""
    from tensorrt_llm._torch.moe.fused_moe.configurable_moe import ConfigurableMoE

    moe = SimpleNamespace(
        backend=SimpleNamespace(
            capabilities=SimpleNamespace(supports_dwdp=True),
            uses_locality_domain=True,
        )
    )
    assert ConfigurableMoE._should_enable_dwdp(moe) is False


@pytest.mark.parametrize("quantized", [True, False], ids=["nvfp4", "bf16"])
def test_cute_dsl_moe_zero_tokens_short_circuits_autotune(quantized: bool):
    hidden_size = 8
    top_k = 2
    token_selected_experts = torch.empty((0, top_k), dtype=torch.int32)
    token_final_scales = torch.empty((0, top_k), dtype=torch.float32)
    moe_output = torch.empty((0, hidden_size), dtype=torch.bfloat16)

    if quantized:
        backend = SimpleNamespace(
            activation_type=ActivationType.Swiglu,
            _locality_domain_runtime=object(),
            hidden_size=hidden_size,
            scaling_vector_size=4,
        )
        x, x_sf = TrtllmCutedslGroupedGemmNvfp4Impl.quantize_input(
            backend,
            Fp4QuantizedTensor(
                fp4_tensor=torch.empty((0, hidden_size // 2), dtype=torch.uint8),
                scaling_factor=torch.empty(0, dtype=torch.uint8),
                is_sf_swizzled=False,
            ),
        )
        assert x_sf.shape == (0, hidden_size // backend.scaling_vector_size)
        output = TrtllmCutedslGroupedGemmNvfp4Impl.run_moe_nvfp4(
            backend,
            x,
            token_selected_experts,
            token_final_scales,
            x_sf=x_sf,
            moe_output=moe_output,
            weight_view=object(),
        )
    else:
        backend = SimpleNamespace(
            hidden_size=hidden_size,
            use_fused_finalize=True,
        )
        output = TrtllmCutedslGroupedGemmBf16Impl.run_moe_bf16(
            backend,
            torch.empty((0, hidden_size), dtype=torch.bfloat16),
            token_selected_experts,
            token_final_scales,
            moe_output=moe_output,
        )

    assert output is moe_output


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on Rubin (SM 107) GPUs",
)
def test_cute_dsl_nvfp4_quantize_empty_input_rubin():
    hidden_size = 32
    scaling_vector_size = 16
    backend = SimpleNamespace(
        fc31_input_scale=torch.ones(1, dtype=torch.float32, device="cuda"),
        hidden_size=hidden_size,
        scaling_vector_size=scaling_vector_size,
    )

    x, x_sf = TrtllmCutedslGroupedGemmNvfp4Impl.quantize_input(
        backend,
        torch.empty((0, hidden_size), dtype=torch.bfloat16, device="cuda"),
    )

    assert x.shape == (0, hidden_size // 2)
    assert x_sf.shape == (0, hidden_size // scaling_vector_size)
    # The empty input must not leave a pending CUDA error for the next launch.
    torch.ones(1, device="cuda").add_(1)
    torch.cuda.synchronize()


def test_sm107_nvfp4_tile512_fallback_uses_two_cta_cluster():
    mma_tiler, mma_inst_shape, cluster_shape_mn = _get_sm107_nvfp4_default_mma_config(512)

    assert mma_tiler == (512, 128, 256)
    assert mma_inst_shape == (256, 128, 128)
    assert cluster_shape_mn == (2, 1)


def _make_sm107_nvfp4_finalize_inputs(n: int = 384) -> list[torch.Tensor]:
    m = 128
    packed_k = 32
    scale_k = packed_k * 2 // 16
    num_tokens = 2
    return [
        torch.empty((m, packed_k), dtype=torch.float4_e2m1fn_x2),
        torch.empty((1, n, packed_k), dtype=torch.float4_e2m1fn_x2),
        torch.empty(m * scale_k, dtype=torch.uint8),
        torch.empty((1, n, scale_k), dtype=torch.uint8),
        torch.empty(1, dtype=torch.float32),
        torch.empty((num_tokens, n), dtype=torch.bfloat16),
        torch.empty(1, dtype=torch.int32),
        torch.empty(1, dtype=torch.int32),
        torch.empty(m, dtype=torch.int32),
        torch.empty(1, dtype=torch.int32),
        torch.empty((num_tokens, 1), dtype=torch.float32),
    ]


def _make_sm107_nvfp4_finalize_runner(monkeypatch):
    monkeypatch.setattr(cute_dsl_custom_ops, "get_sm_version", lambda: 107)
    runner_cls = cute_dsl_custom_ops.Sm107BlockScaledContiguousGroupedGemmFinalizeFusionRunner
    return runner_cls(
        num_experts=1,
        top_k=1,
        num_local_experts=1,
        local_expert_offset=0,
        tile_size=128,
        output_dtype=torch.bfloat16,
    )


@pytest.mark.skipif(
    not IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    reason="This test requires the public Rubin CuTe DSL package",
)
def test_sm107_nvfp4_finalize_get_valid_tactics_filters_n_tiling(monkeypatch):
    runner = _make_sm107_nvfp4_finalize_runner(monkeypatch)
    monkeypatch.setattr(runner.kernel_class, "can_implement", lambda **_: True)

    tactics = runner.get_valid_tactics(_make_sm107_nvfp4_finalize_inputs(), OptimizationProfile())

    assert tactics
    assert all(384 % (tactic[0][1] * tactic[2][1]) == 0 for tactic in tactics)


@pytest.mark.skipif(
    not IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    reason="This test requires the public Rubin CuTe DSL package",
)
def test_sm107_nvfp4_finalize_forward_rejects_incompatible_n_tiling(monkeypatch):
    runner = _make_sm107_nvfp4_finalize_runner(monkeypatch)
    incompatible_tactic = ((128, 128, 256), (128, 128, 128), (1, 2), False)

    with pytest.raises(ValueError, match="incompatible with N=384"):
        runner(_make_sm107_nvfp4_finalize_inputs(), tactic=incompatible_tactic)


@pytest.mark.skipif(
    not IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    reason="This test requires the public Rubin CuTe DSL package",
)
def test_sm107_nvfp4_finalize_accepts_two_cta_n_tiling():
    runner_cls = cute_dsl_custom_ops.Sm107BlockScaledContiguousGroupedGemmFinalizeFusionRunner

    assert runner_cls._is_n_tiling_compatible(n=256, mma_n=128, cluster_n=2)


@pytest.mark.cpu_only
@pytest.mark.skipif(
    not IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    reason="This test requires the public Rubin CuTe DSL package",
)
def test_sm107_nvfp4_gather_act_fusion_cache_key_ignores_inplace_output_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cute_dsl_custom_ops, "get_sm_version", lambda: 107)
    runner = cute_dsl_custom_ops.Sm107BlockScaledContiguousGatherGroupedGemmActFusionRunner(
        num_experts=1, top_k=1, num_local_experts=1, local_expert_offset=0, tile_size=128
    )
    tuning_config = runner.get_tuning_config()
    shard_n, packed_k, tile_size = 512, 128, 128

    def input_shapes(m: int) -> tuple[torch.Size, ...]:
        num_tiles, num_tokens, scale_k = m // tile_size, m // 2, packed_k * 2 // 16
        return (
            torch.Size((num_tokens, packed_k)),
            torch.Size((1, shard_n, packed_k)),
            torch.Size((num_tokens, scale_k)),
            torch.Size((1, shard_n, scale_k)),
            torch.Size((1,)),
            torch.Size((num_tiles,)),
            torch.Size((num_tiles,)),
            torch.Size((m,)),
            torch.Size((1,)),
            torch.Size((1,)),
            # Inplace output and output scale factors, sized from the actual m.
            torch.Size((m, shard_n // 2)),
            torch.Size((m * shard_n // 16,)),
        )

    def cache_key(m: int) -> tuple[tuple[int, ...], ...]:
        return AutoTuner._find_nearest_profile(
            input_shapes(m),
            tuning_config.dynamic_tensor_specs,
            tuning_config.constraint_specs,
            tuning_config.tune_max_num_tokens,
            True,
        )

    # Two permuted-token counts in one tuning bucket must share a cache entry.
    bucket_map = tuning_config.dynamic_tensor_specs[0].map_to_tuning_buckets
    assert bucket_map(1024) == bucket_map(1152)
    assert cache_key(1024) == cache_key(1152)

    # Profiling sizes the output and scale-factor buffers as the kernel asserts them.
    # A shape-only tuner: constructing AutoTuner queries the CUDA device.
    tuner = object.__new__(AutoTuner)
    tuner.skip_dynamic_tuning_buckets = False
    tuner._debug_logger = lambda *_: None
    inputs = [torch.empty(shape, dtype=torch.uint8, device="meta") for shape in input_shapes(1152)]
    for profile in tuner._optimization_profiles(tuning_config, inputs):
        shapes = profile.get_opt_shapes()
        assert shapes[10] == (shapes[7][0], shard_n // 2)
        assert shapes[11] == (shapes[7][0] * shard_n // 16,)


@pytest.mark.cpu_only
@pytest.mark.skipif(
    not IS_CUTLASS_DSL_RUBIN_AVAILABLE,
    reason="This test requires the public Rubin CuTe DSL package",
)
def test_sm107_nvfp4_gather_act_fusion_n_and_k_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cute_dsl_custom_ops, "get_sm_version", lambda: 107)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=0))
    runner = cute_dsl_custom_ops.Sm107BlockScaledContiguousGatherGroupedGemmActFusionRunner(
        num_experts=1, top_k=1, num_local_experts=1, local_expert_offset=0, tile_size=128
    )

    def make_inputs(n: int, k: int) -> list:
        m, orig_m, scale_k = 128, 4, k // 16
        return [
            torch.empty((orig_m, k // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
            torch.empty((1, n, k // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
            torch.empty((orig_m, scale_k), dtype=torch.uint8),
            torch.empty((1, n, scale_k), dtype=torch.uint8),
            torch.empty((1,), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.int32),
            torch.zeros((1,), dtype=torch.int32),
            torch.zeros((m,), dtype=torch.int32),
            torch.zeros((1,), dtype=torch.int32),
            torch.ones((1,), dtype=torch.float32),
            None,
            None,
        ]

    # Candidate pruning: partial K excludes every A path (SFA uses 16 B cp.async.cg),
    # while K=256 keeps both cpasync and tma.
    assert runner.get_valid_tactics(make_inputs(n=512, k=384), OptimizationProfile()) == []
    tactics_k256 = runner.get_valid_tactics(make_inputs(n=512, k=256), OptimizationProfile())
    assert any(t[4] == "cpasync" for t in tactics_k256)
    assert any(t[4] == "tma" for t in tactics_k256)

    tactic = ((128, 256, 256), (128, 256, 128), (1, 1), False, "cpasync")
    tma_tactic = ((128, 256, 256), (128, 256, 128), (1, 1), False, "tma")
    with pytest.raises(ValueError, match="incompatible with N=384"):
        runner.forward(make_inputs(n=384, k=256), tactic=tactic)
    for bad_k_tactic in (tactic, tma_tactic):
        with pytest.raises(ValueError, match="incompatible with K=384"):
            runner.forward(make_inputs(n=512, k=384), tactic=bad_k_tactic)

    # Compatible control (N=256, K=256) passes both guards before kernel lookup.
    class _PassedValidation(Exception):
        pass

    monkeypatch.setattr(
        cute_dsl_custom_ops,
        "get_max_activate_clusters",
        lambda *_: (_ for _ in ()).throw(_PassedValidation()),
    )
    with pytest.raises(_PassedValidation):
        runner.forward(make_inputs(n=256, k=256), tactic=tactic)


def _get_registered_rubin_moe_op(name: str):
    try:
        return getattr(torch.ops.trtllm, name)
    except AttributeError:
        pytest.skip("public Rubin CuTe DSL MoE ops are not registered")


def _assert_rubin_moe_op_schema(
    op_name: str,
    argument_names: tuple[str, ...],
    default_values: dict[str, bool | int | None],
    mutated_arguments: set[str],
    return_types: tuple[str, ...],
) -> None:
    schema = _get_registered_rubin_moe_op(op_name).default._schema

    assert tuple(argument.name for argument in schema.arguments) == argument_names
    assert {
        argument.name: argument.default_value
        for argument in schema.arguments
        if argument.has_default_value()
    } == default_values
    assert {
        argument.name
        for argument in schema.arguments
        if argument.alias_info is not None and argument.alias_info.is_write
    } == mutated_arguments
    assert tuple(str(result.type) for result in schema.returns) == return_types


@pytest.mark.parametrize(
    "op_name,argument_names,default_values,mutated_arguments,return_types",
    [
        pytest.param(
            "cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_rubin",
            (
                "input",
                "weight",
                "input_scale",
                "weight_scale",
                "alpha",
                "tile_idx_to_group_idx",
                "tile_idx_to_mn_limit",
                "permuted_idx_to_expanded_idx",
                "num_non_exiting_tiles",
                "global_sf",
                "num_experts",
                "top_k",
                "num_local_experts",
                "local_expert_offset",
                "tile_size",
                "output_tensor",
                "output_sf_tensor",
                "scaling_vector_size",
                "partition_id",
                "activation_type",
                "situ_beta",
                "situ_linear_beta",
                "swiglu_limit_scalar",
                "precomputed_tactic",
                "relu2_clamp",
            ),
            {
                "scaling_vector_size": 16,
                "partition_id": -1,
                "activation_type": int(ActivationType.Swiglu),
                "situ_beta": SITU_BETA_DISABLED,
                "situ_linear_beta": SITU_BETA_DISABLED,
                "swiglu_limit_scalar": SWIGLU_LIMIT_SCALAR_DISABLED,
                "precomputed_tactic": None,
                "relu2_clamp": None,
            },
            {"output_tensor", "output_sf_tensor"},
            ("Optional[Tensor]", "Optional[Tensor]"),
            id="nvfp4_fc1",
        ),
        pytest.param(
            "cute_dsl_nvfp4_grouped_gemm_finalize_inplace_rubin",
            (
                "input",
                "weight",
                "input_scale",
                "weight_scale",
                "alpha",
                "output",
                "tile_idx_to_group_idx",
                "tile_idx_to_mn_limit",
                "permuted_idx_to_expanded_idx",
                "num_non_exiting_tiles",
                "token_final_scales",
                "num_experts",
                "top_k",
                "num_local_experts",
                "local_expert_offset",
                "tile_size",
                "output_dtype",
                "scaling_vector_size",
                "precomputed_tactic",
            ),
            {"scaling_vector_size": 16, "precomputed_tactic": None},
            {"output"},
            (),
            id="nvfp4_fc2",
        ),
        pytest.param(
            "cute_dsl_bf16_gather_grouped_gemm_swiglu_rubin",
            (
                "input",
                "weight",
                "alpha",
                "tile_idx_to_group_idx",
                "tile_idx_to_mn_limit",
                "permuted_idx_to_expanded_idx",
                "num_non_exiting_tiles",
                "num_experts",
                "top_k",
                "num_local_experts",
                "local_expert_offset",
                "tile_size",
                "output_tensor",
                "partition_id",
                "precomputed_tactic",
            ),
            {"precomputed_tactic": None},
            {"output_tensor"},
            ("Optional[Tensor]",),
            id="bf16_fc1",
        ),
        pytest.param(
            "cute_dsl_bf16_grouped_gemm_finalize_inplace_rubin",
            (
                "input",
                "weight",
                "output",
                "tile_idx_to_group_idx",
                "tile_idx_to_mn_limit",
                "permuted_idx_to_expanded_idx",
                "num_non_exiting_tiles",
                "token_final_scales",
                "num_experts",
                "top_k",
                "num_local_experts",
                "local_expert_offset",
                "tile_size",
                "output_dtype",
                "precomputed_tactic",
            ),
            {"precomputed_tactic": None},
            {"output"},
            (),
            id="bf16_fc2",
        ),
    ],
)
def test_rubin_moe_leaf_schema(
    op_name: str,
    argument_names: tuple[str, ...],
    default_values: dict[str, bool | int | None],
    mutated_arguments: set[str],
    return_types: tuple[str, ...],
) -> None:
    _assert_rubin_moe_op_schema(
        op_name,
        argument_names,
        default_values,
        mutated_arguments,
        return_types,
    )


def _make_fake_rubin_moe_tensors(quantized: bool) -> SimpleNamespace:
    dtype = torch.uint8 if quantized else torch.bfloat16
    fc1_n = 32 if quantized else 8
    fc2_n = 32 if quantized else 4
    output_n = 32 if quantized else 8
    return SimpleNamespace(
        input=torch.empty((2, 4), dtype=dtype, device="cuda"),
        fc1_weight=torch.empty((1, fc1_n, 4), dtype=dtype, device="cuda"),
        fc2_weight=torch.empty((1, fc2_n, 4), dtype=dtype, device="cuda"),
        input_scale=torch.empty(2, dtype=torch.uint8, device="cuda"),
        fc1_weight_scale=torch.empty((1, fc1_n, 1), dtype=torch.uint8, device="cuda"),
        fc2_weight_scale=torch.empty((1, fc2_n, 1), dtype=torch.uint8, device="cuda"),
        alpha=torch.empty(1, dtype=torch.float32, device="cuda"),
        tile_idx_to_group_idx=torch.empty(1, dtype=torch.int32, device="cuda"),
        tile_idx_to_mn_limit=torch.empty(1, dtype=torch.int32, device="cuda"),
        expanded_idx_to_permuted_idx=torch.empty((2, 1), dtype=torch.int32, device="cuda"),
        permuted_idx_to_expanded_idx=torch.empty(2, dtype=torch.int32, device="cuda"),
        num_non_exiting_tiles=torch.empty(1, dtype=torch.int32, device="cuda"),
        global_sf=torch.empty(1, dtype=torch.float32, device="cuda"),
        token_final_scales=torch.empty((2, 1), dtype=torch.float32, device="cuda"),
        fc1_output=torch.empty((2, 8), dtype=dtype, device="cuda"),
        fc1_output_sf=torch.empty(2, dtype=torch.uint8, device="cuda"),
        output=torch.empty((2, output_n), dtype=torch.bfloat16, device="cuda"),
    )


def test_rubin_moe_precomputed_tactic_fake_signatures():
    try:
        from torch._subclasses.fake_tensor import FakeTensorMode
    except ImportError:
        pytest.skip("FakeTensorMode is not available")

    fc1_op = _get_registered_rubin_moe_op("cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_rubin")
    fc2_op = _get_registered_rubin_moe_op("cute_dsl_nvfp4_grouped_gemm_finalize_inplace_rubin")

    with FakeTensorMode():
        tensors = _make_fake_rubin_moe_tensors(quantized=True)

        output, output_sf = fc1_op(
            input=tensors.input,
            weight=tensors.fc1_weight,
            input_scale=tensors.input_scale,
            weight_scale=tensors.fc1_weight_scale,
            alpha=tensors.alpha,
            tile_idx_to_group_idx=tensors.tile_idx_to_group_idx,
            tile_idx_to_mn_limit=tensors.tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx=tensors.permuted_idx_to_expanded_idx,
            num_non_exiting_tiles=tensors.num_non_exiting_tiles,
            global_sf=tensors.global_sf,
            num_experts=1,
            top_k=1,
            num_local_experts=1,
            local_expert_offset=0,
            tile_size=128,
            output_tensor=None,
            output_sf_tensor=None,
            scaling_vector_size=16,
            partition_id=-1,
            activation_type=int(ActivationType.Swiglu),
            precomputed_tactic=repr(-1),
        )
        assert output.shape == (2, 8)
        assert output_sf.shape == (2,)

        result = fc2_op(
            input=tensors.input,
            weight=tensors.fc2_weight,
            input_scale=tensors.input_scale,
            weight_scale=tensors.fc2_weight_scale,
            alpha=tensors.alpha,
            output=tensors.output,
            tile_idx_to_group_idx=tensors.tile_idx_to_group_idx,
            tile_idx_to_mn_limit=tensors.tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx=tensors.permuted_idx_to_expanded_idx,
            num_non_exiting_tiles=tensors.num_non_exiting_tiles,
            token_final_scales=tensors.token_final_scales,
            num_experts=1,
            top_k=1,
            num_local_experts=1,
            local_expert_offset=0,
            tile_size=128,
            output_dtype=torch.bfloat16,
            scaling_vector_size=16,
            precomputed_tactic=repr(-1),
        )
        assert result is None


def test_rubin_bf16_moe_precomputed_tactic_fake_signatures():
    try:
        from torch._subclasses.fake_tensor import FakeTensorMode
    except ImportError:
        pytest.skip("FakeTensorMode is not available")

    fc1_op = _get_registered_rubin_moe_op("cute_dsl_bf16_gather_grouped_gemm_swiglu_rubin")
    fc2_op = _get_registered_rubin_moe_op("cute_dsl_bf16_grouped_gemm_finalize_inplace_rubin")

    with FakeTensorMode():
        tensors = _make_fake_rubin_moe_tensors(quantized=False)

        result = fc1_op(
            input=tensors.input,
            weight=tensors.fc1_weight,
            alpha=tensors.alpha,
            tile_idx_to_group_idx=tensors.tile_idx_to_group_idx,
            tile_idx_to_mn_limit=tensors.tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx=tensors.permuted_idx_to_expanded_idx,
            num_non_exiting_tiles=tensors.num_non_exiting_tiles,
            num_experts=1,
            top_k=1,
            num_local_experts=1,
            local_expert_offset=0,
            tile_size=128,
            output_tensor=tensors.fc1_output,
            partition_id=0,
            precomputed_tactic=repr(-1),
        )
        assert result is None

        result = fc2_op(
            input=tensors.input,
            weight=tensors.fc2_weight,
            output=tensors.output,
            tile_idx_to_group_idx=tensors.tile_idx_to_group_idx,
            tile_idx_to_mn_limit=tensors.tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx=tensors.permuted_idx_to_expanded_idx,
            num_non_exiting_tiles=tensors.num_non_exiting_tiles,
            token_final_scales=tensors.token_final_scales,
            num_experts=1,
            top_k=1,
            num_local_experts=1,
            local_expert_offset=0,
            tile_size=128,
            output_dtype=torch.bfloat16,
            precomputed_tactic=repr(-1),
        )
        assert result is None


@pytest.mark.parametrize(
    "op_name,argument_names,default_values,mutated_arguments",
    [
        pytest.param(
            "cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_locality_domain_inplace_rubin",
            (
                "input",
                "weight_0",
                "weight_1",
                "input_scale",
                "weight_scale_0",
                "weight_scale_1",
                "alpha",
                "tile_idx_to_group_idx",
                "tile_idx_to_mn_limit",
                "permuted_idx_to_expanded_idx",
                "num_non_exiting_tiles",
                "global_sf",
                "num_experts",
                "top_k",
                "num_local_experts",
                "local_expert_offset",
                "tile_size",
                "output_tensor",
                "output_sf_tensor",
                "scaling_vector_size",
                "activation_type",
                "situ_beta",
                "situ_linear_beta",
                "swiglu_limit_scalar",
            ),
            {
                "scaling_vector_size": 16,
                "activation_type": int(ActivationType.Swiglu),
                "situ_beta": SITU_BETA_DISABLED,
                "situ_linear_beta": SITU_BETA_DISABLED,
                "swiglu_limit_scalar": SWIGLU_LIMIT_SCALAR_DISABLED,
            },
            {"output_tensor", "output_sf_tensor"},
            id="nvfp4_fc1",
        ),
        pytest.param(
            "cute_dsl_nvfp4_grouped_gemm_finalize_locality_domain_inplace_rubin",
            (
                "input",
                "weight_0",
                "weight_1",
                "input_scale",
                "weight_scale_0",
                "weight_scale_1",
                "alpha",
                "output",
                "tile_idx_to_group_idx",
                "tile_idx_to_mn_limit",
                "expanded_idx_to_permuted_idx",
                "permuted_idx_to_expanded_idx",
                "num_non_exiting_tiles",
                "token_final_scales",
                "num_experts",
                "top_k",
                "num_local_experts",
                "local_expert_offset",
                "tile_size",
                "output_dtype",
                "ep_size",
                "enable_alltoall",
                "scaling_vector_size",
            ),
            {"enable_alltoall": False, "scaling_vector_size": 16},
            {"output"},
            id="nvfp4_fc2",
        ),
        pytest.param(
            "cute_dsl_bf16_gather_grouped_gemm_swiglu_locality_domain_inplace_rubin",
            (
                "input",
                "weight_0",
                "weight_1",
                "alpha",
                "tile_idx_to_group_idx",
                "tile_idx_to_mn_limit",
                "permuted_idx_to_expanded_idx",
                "num_non_exiting_tiles",
                "num_experts",
                "top_k",
                "num_local_experts",
                "local_expert_offset",
                "tile_size",
                "output_tensor",
            ),
            {},
            {"output_tensor"},
            id="bf16_fc1",
        ),
        pytest.param(
            "cute_dsl_bf16_grouped_gemm_finalize_locality_domain_inplace_rubin",
            (
                "input",
                "weight_0",
                "weight_1",
                "output",
                "tile_idx_to_group_idx",
                "tile_idx_to_mn_limit",
                "expanded_idx_to_permuted_idx",
                "permuted_idx_to_expanded_idx",
                "num_non_exiting_tiles",
                "token_final_scales",
                "num_experts",
                "top_k",
                "num_local_experts",
                "local_expert_offset",
                "tile_size",
                "output_dtype",
                "ep_size",
                "enable_alltoall",
            ),
            {"enable_alltoall": False},
            {"output"},
            id="bf16_fc2",
        ),
        pytest.param(
            "cute_dsl_mxfp8_fused_fc12_moe_locality_domain_inplace_rubin",
            (
                "input",
                "fc1_weight_0",
                "fc1_weight_1",
                "input_scale",
                "fc1_weight_scale_0",
                "fc1_weight_scale_1",
                "fc1_alpha",
                "tile_idx_to_group_idx",
                "tile_idx_to_mn_limit",
                "permuted_idx_to_expanded_idx",
                "num_non_exiting_tiles",
                "fc1_norm_const",
                "fc2_weight_0",
                "fc2_weight_1",
                "fc2_weight_scale_0",
                "fc2_weight_scale_1",
                "fc2_alpha",
                "output",
                "token_final_scales",
                "num_experts",
                "top_k",
                "num_local_experts",
                "local_expert_offset",
                "tile_size",
                "swiglu_limit",
                "zero_output",
            ),
            {"swiglu_limit": -1.0, "zero_output": False},
            {"output"},
            id="mxfp8_fused_fc12",
            marks=pytest.mark.skipif(
                not IS_CUTLASS_DSL_MXFP8_FUSED_FC12_RUBIN_AVAILABLE,
                reason="MXFP8 fused FC12 MoE requires a CuTe DSL build that supports the fused FC12 kernel",
            ),
        ),
    ],
)
def test_rubin_moe_locality_domain_composite_schema(
    op_name: str,
    argument_names: tuple[str, ...],
    default_values: dict[str, bool | int | None],
    mutated_arguments: set[str],
) -> None:
    _assert_rubin_moe_op_schema(
        op_name,
        argument_names,
        default_values,
        mutated_arguments,
        (),
    )


def test_rubin_nvfp4_moe_locality_domain_composite_fake_signatures():
    try:
        from torch._subclasses.fake_tensor import FakeTensorMode
    except ImportError:
        pytest.skip("FakeTensorMode is not available")

    fc1_op = _get_registered_rubin_moe_op(
        "cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_locality_domain_inplace_rubin"
    )
    fc2_op = _get_registered_rubin_moe_op(
        "cute_dsl_nvfp4_grouped_gemm_finalize_locality_domain_inplace_rubin"
    )

    with FakeTensorMode():
        tensors = _make_fake_rubin_moe_tensors(quantized=True)

        result = fc1_op(
            input=tensors.input,
            weight_0=tensors.fc1_weight,
            weight_1=tensors.fc1_weight,
            input_scale=tensors.input_scale,
            weight_scale_0=tensors.fc1_weight_scale,
            weight_scale_1=tensors.fc1_weight_scale,
            alpha=tensors.alpha,
            tile_idx_to_group_idx=tensors.tile_idx_to_group_idx,
            tile_idx_to_mn_limit=tensors.tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx=tensors.permuted_idx_to_expanded_idx,
            num_non_exiting_tiles=tensors.num_non_exiting_tiles,
            global_sf=tensors.global_sf,
            num_experts=1,
            top_k=1,
            num_local_experts=1,
            local_expert_offset=0,
            tile_size=128,
            output_tensor=tensors.fc1_output,
            output_sf_tensor=tensors.fc1_output_sf,
            scaling_vector_size=16,
            activation_type=int(ActivationType.Swiglu),
        )
        assert result is None

        result = fc2_op(
            input=tensors.input,
            weight_0=tensors.fc2_weight,
            weight_1=tensors.fc2_weight,
            input_scale=tensors.input_scale,
            weight_scale_0=tensors.fc2_weight_scale,
            weight_scale_1=tensors.fc2_weight_scale,
            alpha=tensors.alpha,
            output=tensors.output,
            tile_idx_to_group_idx=tensors.tile_idx_to_group_idx,
            tile_idx_to_mn_limit=tensors.tile_idx_to_mn_limit,
            expanded_idx_to_permuted_idx=tensors.expanded_idx_to_permuted_idx,
            permuted_idx_to_expanded_idx=tensors.permuted_idx_to_expanded_idx,
            num_non_exiting_tiles=tensors.num_non_exiting_tiles,
            token_final_scales=tensors.token_final_scales,
            num_experts=1,
            top_k=1,
            num_local_experts=1,
            local_expert_offset=0,
            tile_size=128,
            output_dtype=torch.bfloat16,
            ep_size=1,
            enable_alltoall=False,
            scaling_vector_size=16,
        )
        assert result is None


def test_rubin_bf16_moe_locality_domain_composite_fake_signatures():
    try:
        from torch._subclasses.fake_tensor import FakeTensorMode
    except ImportError:
        pytest.skip("FakeTensorMode is not available")

    fc1_op = _get_registered_rubin_moe_op(
        "cute_dsl_bf16_gather_grouped_gemm_swiglu_locality_domain_inplace_rubin"
    )
    fc2_op = _get_registered_rubin_moe_op(
        "cute_dsl_bf16_grouped_gemm_finalize_locality_domain_inplace_rubin"
    )

    with FakeTensorMode():
        tensors = _make_fake_rubin_moe_tensors(quantized=False)

        result = fc1_op(
            input=tensors.input,
            weight_0=tensors.fc1_weight,
            weight_1=tensors.fc1_weight,
            alpha=tensors.alpha,
            tile_idx_to_group_idx=tensors.tile_idx_to_group_idx,
            tile_idx_to_mn_limit=tensors.tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx=tensors.permuted_idx_to_expanded_idx,
            num_non_exiting_tiles=tensors.num_non_exiting_tiles,
            num_experts=1,
            top_k=1,
            num_local_experts=1,
            local_expert_offset=0,
            tile_size=128,
            output_tensor=tensors.fc1_output,
        )
        assert result is None

        result = fc2_op(
            input=tensors.input,
            weight_0=tensors.fc2_weight,
            weight_1=tensors.fc2_weight,
            output=tensors.output,
            tile_idx_to_group_idx=tensors.tile_idx_to_group_idx,
            tile_idx_to_mn_limit=tensors.tile_idx_to_mn_limit,
            expanded_idx_to_permuted_idx=tensors.expanded_idx_to_permuted_idx,
            permuted_idx_to_expanded_idx=tensors.permuted_idx_to_expanded_idx,
            num_non_exiting_tiles=tensors.num_non_exiting_tiles,
            token_final_scales=tensors.token_final_scales,
            num_experts=1,
            top_k=1,
            num_local_experts=1,
            local_expert_offset=0,
            tile_size=128,
            output_dtype=torch.bfloat16,
            ep_size=1,
            enable_alltoall=False,
        )
        assert result is None


@pytest.mark.parametrize(
    "composite_name,leaf_name,runner_name,quantized,is_fc1",
    [
        (
            "cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_locality_domain_inplace_rubin",
            "cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_rubin",
            "Sm107BlockScaledContiguousGatherGroupedGemmActFusionRunner",
            True,
            True,
        ),
        (
            "cute_dsl_nvfp4_grouped_gemm_finalize_locality_domain_inplace_rubin",
            "cute_dsl_nvfp4_grouped_gemm_finalize_inplace_rubin",
            "Sm107BlockScaledContiguousGroupedGemmFinalizeFusionRunner",
            True,
            False,
        ),
        (
            "cute_dsl_bf16_gather_grouped_gemm_swiglu_locality_domain_inplace_rubin",
            "cute_dsl_bf16_gather_grouped_gemm_swiglu_rubin",
            "Sm107ContiguousGatherGroupedGemmSwigluFusionRunner",
            False,
            True,
        ),
        (
            "cute_dsl_bf16_grouped_gemm_finalize_locality_domain_inplace_rubin",
            "cute_dsl_bf16_grouped_gemm_finalize_inplace_rubin",
            "Sm107ContiguousGroupedGemmFinalizeFusionRunner",
            False,
            False,
        ),
    ],
)
def test_rubin_moe_locality_domain_composite_owns_concurrent_tuning(
    monkeypatch,
    composite_name: str,
    leaf_name: str,
    runner_name: str,
    quantized: bool,
    is_fc1: bool,
):
    composite_op = getattr(cute_dsl_custom_ops, composite_name, None)
    if composite_op is None:
        pytest.skip("public Rubin CuTe DSL MoE composite op is not registered")

    tuning_config = object()
    chosen_tactic = ("chosen", 128)
    runner_instances = []
    runtime_instances = []
    tune_calls = []
    concurrent_calls = []
    leaf_calls = []
    memset_calls = []
    execution_order = []
    tuner_state = SimpleNamespace(is_tuning_mode=not is_fc1)

    class FakeOpRunner:
        def __init__(self, *args, **kwargs):
            self.init_call = (args, kwargs)
            self.tuning_config_calls = []
            runner_instances.append(self)

        def get_tuning_config(self, *args, **kwargs):
            self.tuning_config_calls.append((args, kwargs))
            return tuning_config

    class FakeRuntime:
        def __init__(self, num_partitions: int):
            self.num_partitions = num_partitions
            runtime_instances.append(self)

    class FakeConcurrentRunner:
        def __init__(self, launch_partition):
            self.launch_partition = launch_partition

        def __call__(self, inputs, *, tactic):
            execution_order.append("launch")
            concurrent_calls.append((inputs, tactic))
            for partition_id in range(2):
                self.launch_partition(partition_id, inputs, tactic)

    def fake_tune_locality_domain_concurrent(
        op_name,
        op_runner,
        runtime,
        num_partitions,
        launch_partition,
        inputs,
        actual_tuning_config,
    ):
        execution_order.append("tune")
        tune_calls.append(
            (
                op_name,
                op_runner,
                runtime,
                num_partitions,
                launch_partition,
                inputs,
                actual_tuning_config,
            )
        )
        return FakeConcurrentRunner(launch_partition), chosen_tactic

    def fake_leaf_op(*args, **kwargs):
        leaf_calls.append((args, kwargs))

    def fake_moe_output_memset(*args, **kwargs):
        execution_order.append("reset")
        memset_calls.append((args, kwargs))

    monkeypatch.setattr(cute_dsl_custom_ops, runner_name, FakeOpRunner)
    monkeypatch.setattr(cute_dsl_custom_ops, "LocalityDomainRuntime", FakeRuntime)
    monkeypatch.setattr(
        cute_dsl_custom_ops,
        "tune_locality_domain_concurrent",
        fake_tune_locality_domain_concurrent,
    )
    monkeypatch.setattr(cute_dsl_custom_ops, "get_sm_version", lambda: 107)
    monkeypatch.setattr(
        AutoTuner,
        "get",
        staticmethod(lambda: tuner_state),
    )
    monkeypatch.setattr(torch.ops.trtllm, leaf_name, fake_leaf_op)
    monkeypatch.setattr(
        torch.ops.trtllm,
        "moe_output_memset_inplace",
        fake_moe_output_memset,
    )

    dtype = torch.uint8 if quantized else torch.bfloat16
    input_tensor = torch.empty((2, 4), dtype=dtype)
    weight_0 = torch.empty((1, 8, 4), dtype=dtype)
    weight_1 = torch.empty_like(weight_0)
    alpha = torch.empty((1,), dtype=torch.float32)
    tile_idx_to_group_idx = torch.empty((1,), dtype=torch.int32)
    tile_idx_to_mn_limit = torch.empty((1,), dtype=torch.int32)
    expanded_idx_to_permuted_idx = torch.empty((2, 1), dtype=torch.int32)
    permuted_idx_to_expanded_idx = torch.empty((2,), dtype=torch.int32)
    num_non_exiting_tiles = torch.empty((1,), dtype=torch.int32)
    token_final_scales = torch.empty((2, 1), dtype=torch.float32)
    output = torch.empty((2, 16), dtype=torch.bfloat16)

    common_kwargs = {
        "input": input_tensor,
        "weight_0": weight_0,
        "weight_1": weight_1,
        "tile_idx_to_group_idx": tile_idx_to_group_idx,
        "tile_idx_to_mn_limit": tile_idx_to_mn_limit,
        "permuted_idx_to_expanded_idx": permuted_idx_to_expanded_idx,
        "num_non_exiting_tiles": num_non_exiting_tiles,
        "num_experts": 1,
        "top_k": 1,
        "num_local_experts": 1,
        "local_expert_offset": 0,
        "tile_size": 128,
    }
    if is_fc1:
        call_kwargs = {
            **common_kwargs,
            "alpha": alpha,
            "output_tensor": output if not quantized else torch.empty((2, 8), dtype=torch.uint8),
        }
        if quantized:
            weight_scale_0 = torch.empty((1, 8, 1), dtype=torch.uint8)
            weight_scale_1 = torch.empty_like(weight_scale_0)
            call_kwargs.update(
                {
                    "input_scale": torch.empty((2,), dtype=torch.uint8),
                    "weight_scale_0": weight_scale_0,
                    "weight_scale_1": weight_scale_1,
                    "global_sf": torch.empty((1,), dtype=torch.float32),
                    "output_sf_tensor": torch.empty((2,), dtype=torch.uint8),
                    "scaling_vector_size": 16,
                    "activation_type": int(ActivationType.Swiglu),
                    "swiglu_limit_scalar": 1.0,
                }
            )
    else:
        call_kwargs = {
            **common_kwargs,
            "output": output,
            "expanded_idx_to_permuted_idx": expanded_idx_to_permuted_idx,
            "token_final_scales": token_final_scales,
            "output_dtype": torch.bfloat16,
            "ep_size": 4,
            "enable_alltoall": True,
        }
        if quantized:
            weight_scale_0 = torch.empty((1, 8, 1), dtype=torch.uint8)
            weight_scale_1 = torch.empty_like(weight_scale_0)
            call_kwargs.update(
                {
                    "input_scale": torch.empty((2,), dtype=torch.uint8),
                    "weight_scale_0": weight_scale_0,
                    "weight_scale_1": weight_scale_1,
                    "alpha": alpha,
                    "scaling_vector_size": 16,
                }
            )

    # Exercise the registered Python implementation directly; dispatcher and
    # fake contracts are covered separately by the schema/fake tests above.
    assert composite_op._init_fn(**call_kwargs) is None

    assert len(runner_instances) == 1
    assert len(runtime_instances) == 1
    assert runtime_instances[0].num_partitions == 2
    assert len(tune_calls) == 1
    (
        tune_key,
        tuned_op_runner,
        tuned_runtime,
        num_partitions,
        _,
        tuned_inputs,
        actual_tuning_config,
    ) = tune_calls[0]
    assert tune_key == f"trtllm::{leaf_name}"
    assert tuned_op_runner is runner_instances[0]
    assert tuned_runtime is runtime_instances[0]
    assert num_partitions == 2
    assert actual_tuning_config is tuning_config
    assert len(runner_instances[0].tuning_config_calls) == 1
    runner_args, runner_kwargs = runner_instances[0].init_call
    if quantized and is_fc1:
        assert runner_args == (1, 1, 1, 0, 128, 16)
        # The disabled SiTu sentinels canonicalize to None before the runner
        # sees them; a finite SwiGLU limit is forwarded unchanged.
        assert runner_kwargs == {
            "activation_type": ActivationType.Swiglu,
            "situ_beta": None,
            "situ_linear_beta": None,
            "swiglu_limit_scalar": 1.0,
        }
    elif quantized:
        assert runner_args == (1, 1, 1, 0, 128, torch.bfloat16, 16)
        assert not runner_kwargs
    elif is_fc1:
        assert runner_args == (1, 1, 1, 0, 128)
        assert runner_kwargs == {"input_dtype": torch.bfloat16}
        assert runner_instances[0].tuning_config_calls == [((), {"has_output_tensor": True})]
    else:
        assert runner_args == (1, 1, 1, 0, 128, torch.bfloat16)
        assert runner_kwargs == {"input_dtype": torch.bfloat16}
    if quantized or not is_fc1:
        assert runner_instances[0].tuning_config_calls == [((), {})]
    assert len(concurrent_calls) == 1
    assert concurrent_calls[0][0] is tuned_inputs
    assert concurrent_calls[0][1] == chosen_tactic

    assert len(leaf_calls) == 2
    assert leaf_calls[0][1]["weight"] is weight_0
    assert leaf_calls[1][1]["weight"] is weight_1
    for _, leaf_kwargs in leaf_calls:
        assert leaf_kwargs["input"] is input_tensor
        assert leaf_kwargs["tile_idx_to_group_idx"] is tile_idx_to_group_idx
        assert leaf_kwargs["tile_idx_to_mn_limit"] is tile_idx_to_mn_limit
        assert leaf_kwargs["permuted_idx_to_expanded_idx"] is permuted_idx_to_expanded_idx
        assert leaf_kwargs["num_non_exiting_tiles"] is num_non_exiting_tiles
        assert leaf_kwargs["num_experts"] == 1
        assert leaf_kwargs["top_k"] == 1
        assert leaf_kwargs["num_local_experts"] == 1
        assert leaf_kwargs["local_expert_offset"] == 0
        assert leaf_kwargs["tile_size"] == 128
        assert leaf_kwargs["precomputed_tactic"] == repr(chosen_tactic)
    if is_fc1:
        assert [kwargs["partition_id"] for _, kwargs in leaf_calls] == [0, 1]
        assert all(kwargs["alpha"] is alpha for _, kwargs in leaf_calls)
        assert all(
            kwargs["output_tensor"] is call_kwargs["output_tensor"] for _, kwargs in leaf_calls
        )
        if quantized:
            assert all(kwargs["swiglu_limit_scalar"] == 1.0 for _, kwargs in leaf_calls)
        assert not memset_calls
        assert execution_order == ["tune", "launch"]
    else:
        assert all("partition_id" not in kwargs for _, kwargs in leaf_calls)
        assert all(kwargs["output"] is output for _, kwargs in leaf_calls)
        assert all(kwargs["token_final_scales"] is token_final_scales for _, kwargs in leaf_calls)
        assert all(kwargs["output_dtype"] == torch.bfloat16 for _, kwargs in leaf_calls)
        assert execution_order == ["tune", "reset", "launch"]
        assert len(memset_calls) == 1
        reset_args, reset_kwargs = memset_calls[0]
        assert not reset_args
        assert reset_kwargs == {
            "input": output,
            "tile_idx_to_mn_limit": tile_idx_to_mn_limit,
            "expanded_idx_to_permuted_idx": expanded_idx_to_permuted_idx,
            "permuted_idx_to_expanded_idx": permuted_idx_to_expanded_idx,
            "num_non_exiting_tiles": num_non_exiting_tiles,
            "tile_tokens_dim": 128,
            "top_k": 1,
            "ep_size": 4,
            "enable_alltoall": True,
        }
        execution_order.clear()
        memset_calls.clear()
        tuner_state.is_tuning_mode = False
        assert composite_op._init_fn(**call_kwargs) is None
        assert execution_order == ["tune", "launch"]
        assert not memset_calls
    if quantized:
        assert leaf_calls[0][1]["weight_scale"] is call_kwargs["weight_scale_0"]
        assert leaf_calls[1][1]["weight_scale"] is call_kwargs["weight_scale_1"]
        assert all(kwargs["input_scale"] is call_kwargs["input_scale"] for _, kwargs in leaf_calls)
        assert all(kwargs["alpha"] is alpha for _, kwargs in leaf_calls)
        assert all(kwargs["scaling_vector_size"] == 16 for _, kwargs in leaf_calls)
        if is_fc1:
            assert all(kwargs["global_sf"] is call_kwargs["global_sf"] for _, kwargs in leaf_calls)
            assert all(
                kwargs["output_sf_tensor"] is call_kwargs["output_sf_tensor"]
                for _, kwargs in leaf_calls
            )
            assert all(
                kwargs["activation_type"] == int(ActivationType.Swiglu) for _, kwargs in leaf_calls
            )


def _fc12_fused_rubin_tactic(tile_size: int, mma_n: int) -> str:
    """The fused FC12 runner's tactic for a routing tile and an N tile.

    Mirrors ``Sm107BlockScaledContiguousGroupedGemmFusedFc12Runner.get_valid_tactics``:
    MMA M equals the routing tile, the cluster M is ``tile_size // 128`` and K
    is fixed (tiler 256, instruction 128).
    """
    return repr(((tile_size, mma_n, 256), (tile_size, mma_n, 128), (tile_size // 128, 1)))


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on Rubin (SM 107) GPUs",
)
@pytest.mark.parametrize("mma_n", [256, 128], ids=["overlay", "no_overlay"])
def test_nvfp4_fc12_fused_rubin_matches_two_op_path(mma_n: int):
    """Fused FC1+FC2 against the standalone FC1 and FC2 ops at a fixed geometry.

    ``mma_n=256`` with the 2-CTA 256-row tile is the configuration whose shared
    memory aliases the FC2 C block-reduce buffer onto the drained FC1 operand
    tail (``overlay_fc2_c_on_fc1_ab_tail``), so
    an aliasing or reuse-ordering bug shows up as wrong FC2 values here while
    the stage/offset contracts still hold. ``mma_n=128`` keeps separate regions
    and is the control. The problem is sized so every persistent CTA processes
    several FC2 tiles. The standalone ops are checked against float references
    in their own tests above; both paths quantize FC1 with the same scale, so
    only the FC2 accumulation order may differ and the comparison is tight.
    """
    sf_vec_size = 16
    tile_size = 256
    num_tokens = 4096
    num_experts = 8
    top_k = 2
    hidden_size = 2048
    interm_size = 1536
    fc1_n = 2 * interm_size

    torch.manual_seed(0)
    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    token_final_scales, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    token_final_scales = token_final_scales.softmax(dim=-1).to(torch.float32)
    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        _total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_experts,
        tile_tokens_dim=tile_size,
    )
    # More FC2 tiles than 2-CTA clusters on the device, so every persistent
    # CTA owns several FC2 tiles and reuses its C buffer.
    num_clusters = torch.cuda.get_device_properties(0).multi_processor_count // 2
    assert num_non_exiting_tiles.item() * (hidden_size // mma_n) > num_clusters

    # Integer-valued activations and weights (FC1 rows are [up | gate]) so the
    # FP4 quantization of the inputs is exact, as in the other NVFP4 op tests.
    a = torch.randint(-5, 5, (num_tokens, hidden_size), dtype=torch.int32, device="cuda").to(
        torch.bfloat16
    )
    b1 = torch.randint(
        -5, 5, (num_experts, fc1_n, hidden_size), dtype=torch.int32, device="cuda"
    ).to(torch.bfloat16)
    b2 = torch.randint(
        -5, 5, (num_experts, hidden_size, interm_size), dtype=torch.int32, device="cuda"
    ).to(torch.bfloat16)
    # FC1 output scale from a float probe of one expert; both kernel paths use
    # the same value, so it only has to keep the FP4 output in range.
    probe = a[:512].float() @ b1[0].float().T
    probe_up, probe_gate = probe.chunk(2, dim=-1)
    fc1_absmax = (probe_up * torch.nn.functional.silu(probe_gate)).abs().max()
    global_sf = 2 * fc1_absmax / (448 * 6)
    global_sf_tensor = torch.tensor([1 / global_sf], dtype=torch.float32, device="cuda")

    a_global_sf = a.abs().max().float() / (448 * 6)
    b1_global_sf = b1.abs().amax(dim=(1, 2)).float() / (448 * 6)
    b2_global_sf = b2.abs().amax(dim=(1, 2)).float() / (448 * 6)
    a, a_sf = torch.ops.trtllm.fp4_quantize(a, 1 / a_global_sf, sf_vec_size, False)
    a = a.view(torch.float4_e2m1fn_x2)
    a_sf_unswizzled = unswizzle_sf(a_sf, (num_tokens + 127) // 128 * 128, hidden_size)[:num_tokens]
    b1, b1_sf = torch.ops.trtllm.fp4_quantize(b1, 1 / b1_global_sf, sf_vec_size, False)
    b1_sf = b1_sf.view(num_experts, fc1_n, hidden_size // sf_vec_size)
    b2, b2_sf = torch.ops.trtllm.fp4_quantize(b2, 1 / b2_global_sf, sf_vec_size, False)
    b2 = b2.view(torch.float4_e2m1fn_x2)
    b2_sf = b2_sf.view(num_experts, hidden_size, interm_size // sf_vec_size)
    fc1_alpha = a_global_sf * b1_global_sf
    fc2_alpha = global_sf * b2_global_sf

    # FC1 weights in the interleaved layout both kernels read.
    b1_kernel = interleave_gate_and_linear(b1, group_size=16, dim=1).view(torch.float4_e2m1fn_x2)
    b1_sf_kernel = swizzle_sf(
        interleave_gate_and_linear(
            unswizzle_sf(b1_sf, fc1_n, hidden_size).view(
                num_experts, fc1_n, hidden_size // sf_vec_size
            ),
            group_size=16,
            dim=1,
        ),
        fc1_n,
        hidden_size,
    ).view(num_experts, fc1_n, hidden_size // sf_vec_size)

    # Reference: the standalone FC1 act-fusion op followed by the standalone
    # FC2 finalize op (the two-op CUTEDSL backend path).
    fc1_c, fc1_c_sf = torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_rubin(
        a,
        b1_kernel,
        a_sf_unswizzled,
        b1_sf_kernel,
        fc1_alpha,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        global_sf_tensor,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        output_tensor=None,
        output_sf_tensor=None,
        scaling_vector_size=sf_vec_size,
        activation_type=int(ActivationType.Swiglu),
    )
    out_two_op = torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_finalize_rubin(
        fc1_c,
        b2,
        fc1_c_sf,
        b2_sf,
        fc2_alpha,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        output_dtype=torch.bfloat16,
        scaling_vector_size=sf_vec_size,
    )

    out_fused = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
    torch.ops.trtllm.cute_dsl_nvfp4_fc12_fused_rubin(
        input=a,
        fc1_weight=b1_kernel,
        input_scale=a_sf_unswizzled.view(torch.uint8),
        fc1_weight_scale=b1_sf_kernel.view(torch.uint8),
        fc1_alpha=fc1_alpha,
        tile_idx_to_group_idx=tile_idx_to_group_idx,
        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
        num_non_exiting_tiles=num_non_exiting_tiles,
        global_sf=global_sf_tensor,
        fc2_weight=b2,
        fc2_weight_scale=b2_sf.view(torch.uint8),
        fc2_alpha=fc2_alpha,
        output=out_fused,
        token_final_scales=token_final_scales,
        expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        swiglu_limit=float("inf"),
        ep_size=1,
        enable_alltoall=False,
        scaling_vector_size=sf_vec_size,
        precomputed_tactic=_fc12_fused_rubin_tactic(tile_size, mma_n),
    )

    assert torch.isfinite(out_fused).all()
    # Guard against both paths degenerating to zeros, which would make the
    # comparison below vacuous.
    assert out_two_op.abs().mean() > 0
    match = torch.isclose(out_fused, out_two_op, rtol=1.6e-2, atol=1e-5).float().mean()
    assert match > 0.999, f"fused vs two-op match ratio {match:.5f}"


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on Rubin (SM 107) GPUs",
)
@pytest.mark.parametrize("num_tokens", [6144, 49152])
def test_nvfp4_fc12_fused_rubin_tactics_agree_bitwise(num_tokens: int):
    """Every fused FC12 tactic writes the same output bytes when each output row receives at most one addend."""
    hidden, inter_dim, num_experts, num_local, top_k = 5120, 2304, 384, 192, 6
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(num_tokens)

    def rand_bytes(shape, lo=0, hi=256):
        return torch.randint(lo, hi, shape, device=dev, dtype=torch.uint8, generator=g)

    fc1_w = rand_bytes((num_local, 2 * inter_dim, hidden // 2))
    fc1_s = rand_bytes((num_local, 2 * inter_dim, hidden // 16), 0x30, 0x40)
    fc2_w = rand_bytes((num_local, hidden, inter_dim // 2))
    fc2_s = rand_bytes((num_local, hidden, inter_dim // 16), 0x30, 0x40)
    # one local expert per token (5 % of the tokens: none), the other picks remote
    local = torch.randint(0, num_local, (num_tokens, 1), device=dev, generator=g)
    remote = (
        torch.multinomial(
            torch.ones(num_tokens, num_experts - num_local, device=dev), top_k, generator=g
        )
        + num_local
    )
    no_local = torch.rand(num_tokens, device=dev, generator=g) < 0.05
    ids = torch.cat([local, remote[:, : top_k - 1]], 1)
    ids[no_local] = remote[no_local]
    ids = ids.to(torch.int32).contiguous()
    scales = (torch.rand(num_tokens, top_k, device=dev, generator=g) * 0.3 + 0.05).contiguous()
    # 512 rows past the view, NaN-poisoned (E4M3 0xFF), as are the rows of tokens without a local expert
    x_rows = rand_bytes((num_tokens + 512, hidden // 2))
    x_sf_rows = rand_bytes((num_tokens + 512, hidden // 16), 0x30, 0x40)
    x_rows[num_tokens:] = 0xFF
    x_sf_rows[num_tokens:] = 0xFF
    x, x_sf = x_rows[:num_tokens], x_sf_rows[:num_tokens]
    x[no_local] = 0xFF
    x_sf[no_local] = 0xFF

    outputs = {}
    for tile_size, mma_n in ((256, 256), (256, 128), (128, 128)):
        (
            tile_to_group,
            tile_to_mn_limit,
            expanded_to_permuted,
            permuted_to_expanded,
            _,
            num_tiles,
        ) = torch.ops.trtllm.moe_sort(
            token_selected_experts=ids,
            token_final_scales=scales,
            num_experts=num_experts,
            top_k=top_k,
            local_expert_offset=0,
            local_num_experts=num_local,
            tile_tokens_dim=tile_size,
        )
        out = torch.full((num_tokens, hidden), float("nan"), dtype=torch.bfloat16, device=dev)
        torch.ops.trtllm.cute_dsl_nvfp4_fc12_fused_rubin(
            input=x.view(torch.float4_e2m1fn_x2),
            fc1_weight=fc1_w.view(torch.float4_e2m1fn_x2),
            input_scale=x_sf,
            fc1_weight_scale=fc1_s,
            fc1_alpha=torch.full((num_local,), 1e-3, device=dev),
            tile_idx_to_group_idx=tile_to_group,
            tile_idx_to_mn_limit=tile_to_mn_limit,
            permuted_idx_to_expanded_idx=permuted_to_expanded,
            num_non_exiting_tiles=num_tiles,
            global_sf=torch.ones(1, device=dev),
            fc2_weight=fc2_w.view(torch.float4_e2m1fn_x2),
            fc2_weight_scale=fc2_s,
            fc2_alpha=torch.full((num_local,), 1e-3, device=dev),
            output=out,
            token_final_scales=scales,
            expanded_idx_to_permuted_idx=expanded_to_permuted,
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_local,
            local_expert_offset=0,
            tile_size=tile_size,
            swiglu_limit=10.0,
            ep_size=1,
            enable_alltoall=False,
            scaling_vector_size=16,
            precomputed_tactic=_fc12_fused_rubin_tactic(tile_size, mma_n),
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out.float()).all(), f"tactic {tile_size}x{mma_n}: non-finite output"
        assert not out[no_local].any(), f"tactic {tile_size}x{mma_n}: rows without a local expert"
        assert out[~no_local].abs().sum(1).gt(0).float().mean() > 0.99
        outputs[(tile_size, mma_n)] = out
    ref = outputs[(128, 128)].view(torch.int16)
    for key, out in outputs.items():
        assert torch.equal(out.view(torch.int16), ref), f"tactic {key} differs from 128x128"


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on Rubin (SM 107) GPUs",
)
@pytest.mark.parametrize(
    "tile_size,mma_n",
    [(256, 256), (256, 128), (128, 256)],
    ids=["2cta_n256", "2cta_n128", "1cta_n256"],
)
@pytest.mark.parametrize(
    "num_tokens,num_experts",
    [(4096, 8), (1300, 5), (257, 1), (5000, 64)],
    ids=["long_experts", "partial_tiles", "single_tile", "short_experts"],
)
@pytest.mark.parametrize(
    "sfa_blocked,token_smem",
    [(True, False), (False, True), (True, True)],
    ids=["sfa_blocked", "token_smem", "both"],
)
def test_nvfp4_fc12_fused_rubin_gather_staging_is_bitwise(
    monkeypatch, tile_size, mma_n, num_tokens, num_experts, sfa_blocked, token_smem
):
    """The FC1 gather's staging options give bitwise the unstaged result."""
    from tensorrt_llm._torch.moe.kernels.rubin.rubin_contiguous_grouped_blockscaled_gemm_fused_fc12 import (
        fc12_sfa_block,
    )

    sf_vec_size, top_k = 16, 1
    hidden_size, interm_size = 2048, 1536
    fc1_n = 2 * interm_size
    torch.manual_seed(3)
    token_selected_experts = torch.randint(
        0, num_experts, (num_tokens, top_k), dtype=torch.int32, device="cuda"
    )
    token_final_scales = torch.rand(num_tokens, top_k, device="cuda", dtype=torch.float32) + 0.5
    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        _total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_experts,
        tile_tokens_dim=tile_size,
    )
    a = torch.randint(0, 256, (num_tokens, hidden_size // 2), dtype=torch.uint8, device="cuda")
    a_sf = torch.randint(
        0x30, 0x41, (num_tokens, hidden_size // sf_vec_size), dtype=torch.uint8, device="cuda"
    )
    b1 = torch.randint(
        0, 256, (num_experts, fc1_n, hidden_size // 2), dtype=torch.uint8, device="cuda"
    )
    b1_sf = torch.randint(
        0x30,
        0x41,
        (num_experts, fc1_n, hidden_size // sf_vec_size),
        dtype=torch.uint8,
        device="cuda",
    )
    b2 = torch.randint(
        0, 256, (num_experts, hidden_size, interm_size // 2), dtype=torch.uint8, device="cuda"
    )
    b2_sf = torch.randint(
        0x30,
        0x41,
        (num_experts, hidden_size, interm_size // sf_vec_size),
        dtype=torch.uint8,
        device="cuda",
    )
    fc1_alpha = torch.full((num_experts,), 0.003, dtype=torch.float32, device="cuda")
    fc2_alpha = torch.full((num_experts,), 0.003, dtype=torch.float32, device="cuda")
    global_sf = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    fp4 = torch.float4_e2m1fn_x2
    cluster_m = tile_size // 128

    # the blocked copy against a torch reference on the live tiles
    m = permuted_idx_to_expanded_idx.numel()
    scale_k = hidden_size // sf_vec_size
    blk = torch.full((m * scale_k,), 0xFF, dtype=torch.uint8, device="cuda")
    fc12_sfa_block(
        a_sf,
        permuted_idx_to_expanded_idx,
        tile_idx_to_mn_limit,
        num_non_exiting_tiles,
        blk,
        top_k=top_k,
        tile_size=tile_size,
        orig_m=num_tokens,
        scale_k=scale_k,
    )
    nt = int(num_non_exiting_tiles.item())
    rows = torch.arange(nt * tile_size, device="cuda")
    valid = rows < tile_idx_to_mn_limit[:nt].long().repeat_interleave(tile_size)
    tok = torch.where(valid, permuted_idx_to_expanded_idx[: nt * tile_size].long() // top_k, 0)
    ref_blk = a_sf[tok].view(nt * tile_size // 128, 128, scale_k // 16, 16).clone()
    ref_blk[~valid.view(-1, 128)] = 0
    assert torch.equal(blk[: nt * tile_size * scale_k], ref_blk.permute(0, 2, 1, 3).reshape(-1))

    def run(blocked: bool, staged: bool) -> torch.Tensor:
        monkeypatch.setattr(cute_dsl_custom_ops, "_FC12_SFA_BLOCKED", blocked)
        monkeypatch.setattr(cute_dsl_custom_ops, "_FC12_TOKEN_SMEM", staged)
        out = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
        torch.ops.trtllm.cute_dsl_nvfp4_fc12_fused_rubin(
            input=a.view(fp4),
            fc1_weight=b1.view(fp4),
            input_scale=a_sf,
            fc1_weight_scale=b1_sf,
            fc1_alpha=fc1_alpha,
            tile_idx_to_group_idx=tile_idx_to_group_idx,
            tile_idx_to_mn_limit=tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
            num_non_exiting_tiles=num_non_exiting_tiles,
            global_sf=global_sf,
            fc2_weight=b2.view(fp4),
            fc2_weight_scale=b2_sf,
            fc2_alpha=fc2_alpha,
            output=out,
            token_final_scales=token_final_scales,
            expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_experts,
            local_expert_offset=0,
            tile_size=tile_size,
            swiglu_limit=10.0,
            ep_size=1,
            enable_alltoall=False,
            scaling_vector_size=sf_vec_size,
            precomputed_tactic=repr(
                ((tile_size, mma_n, 256), (tile_size, mma_n, 128), (cluster_m, 1))
            ),
        )
        return out

    ref = run(False, False)
    assert torch.isfinite(ref.float()).all() and ref.float().abs().mean() > 0
    out = run(sfa_blocked, token_smem)
    assert torch.equal(out, ref), f"{int((out != ref).sum())} of {ref.numel()} elements differ"
    assert torch.equal(run(sfa_blocked, token_smem), ref)


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on Rubin (SM 107) GPUs",
)
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(
    "num_tokens,num_experts",
    [(8192, 32), (12000, 48), (3001, 7)],
    ids=["t8192_e32", "t12000_e48", "t3001_e7"],
)
def test_nvfp4_fc12_fused_rubin_1cta_token_staging_is_bitwise(
    monkeypatch, seed, num_tokens, num_experts
):
    """The 1-CTA fused FC12 must not overwrite the gather's staged FC1 token indices with the first FC2 tile's metadata
    (odd FC1 task counts), at production shapes."""
    sf_vec_size, top_k, tile_size, mma_n = 16, 1, 128, 256
    hidden_size, interm_size = 5120, 2304
    fc1_n = 2 * interm_size
    torch.manual_seed(100 + seed)
    token_selected_experts = torch.randint(
        0, num_experts, (num_tokens, top_k), dtype=torch.int32, device="cuda"
    )
    token_final_scales = torch.rand(num_tokens, top_k, device="cuda", dtype=torch.float32) + 0.5
    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        _total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_experts,
        tile_tokens_dim=tile_size,
    )
    a = torch.randint(0, 256, (num_tokens, hidden_size // 2), dtype=torch.uint8, device="cuda")
    a_sf = torch.randint(
        0x30, 0x41, (num_tokens, hidden_size // sf_vec_size), dtype=torch.uint8, device="cuda"
    )
    b1 = torch.randint(
        0, 256, (num_experts, fc1_n, hidden_size // 2), dtype=torch.uint8, device="cuda"
    )
    b1_sf = torch.randint(
        0x30,
        0x41,
        (num_experts, fc1_n, hidden_size // sf_vec_size),
        dtype=torch.uint8,
        device="cuda",
    )
    b2 = torch.randint(
        0, 256, (num_experts, hidden_size, interm_size // 2), dtype=torch.uint8, device="cuda"
    )
    b2_sf = torch.randint(
        0x30,
        0x41,
        (num_experts, hidden_size, interm_size // sf_vec_size),
        dtype=torch.uint8,
        device="cuda",
    )
    fc1_alpha = torch.full((num_experts,), 0.003, dtype=torch.float32, device="cuda")
    fc2_alpha = torch.full((num_experts,), 0.003, dtype=torch.float32, device="cuda")
    global_sf = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    fp4 = torch.float4_e2m1fn_x2

    def run(staged: bool) -> torch.Tensor:
        monkeypatch.setattr(cute_dsl_custom_ops, "_FC12_SFA_BLOCKED", False)
        monkeypatch.setattr(cute_dsl_custom_ops, "_FC12_TOKEN_SMEM", staged)
        out = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
        torch.ops.trtllm.cute_dsl_nvfp4_fc12_fused_rubin(
            input=a.view(fp4),
            fc1_weight=b1.view(fp4),
            input_scale=a_sf,
            fc1_weight_scale=b1_sf,
            fc1_alpha=fc1_alpha,
            tile_idx_to_group_idx=tile_idx_to_group_idx,
            tile_idx_to_mn_limit=tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
            num_non_exiting_tiles=num_non_exiting_tiles,
            global_sf=global_sf,
            fc2_weight=b2.view(fp4),
            fc2_weight_scale=b2_sf,
            fc2_alpha=fc2_alpha,
            output=out,
            token_final_scales=token_final_scales,
            expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_experts,
            local_expert_offset=0,
            tile_size=tile_size,
            swiglu_limit=10.0,
            ep_size=1,
            enable_alltoall=False,
            scaling_vector_size=sf_vec_size,
            precomputed_tactic=repr(((tile_size, mma_n, 256), (tile_size, mma_n, 128), (1, 1))),
        )
        torch.cuda.synchronize()
        return out

    ref = run(False)
    assert torch.isfinite(ref.float()).all() and ref.float().abs().mean() > 0
    for rep in range(4):
        out = run(True)
        assert torch.equal(out, ref), (
            f"repeat {rep}: {int((out != ref).sum())} of {ref.numel()} elements differ"
        )


@pytest.mark.parametrize("locality_domain", [False, True], ids=["leaf", "locality_domain"])
def test_rubin_nvfp4_fc1_ops_reject_nan_swiglu_limit(locality_domain: bool):
    # The Python implementation is exercised directly on CPU tensors: both ops
    # canonicalize the clamp before constructing the runner, so no GPU work runs.
    op_name = (
        "cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_locality_domain_inplace_rubin"
        if locality_domain
        else "cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_rubin"
    )
    op = getattr(cute_dsl_custom_ops, op_name, None)
    if op is None:
        pytest.skip("public Rubin CuTe DSL MoE op is not registered")

    weight = torch.empty((1, 8, 4), dtype=torch.uint8)
    weight_scale = torch.empty((1, 8, 1), dtype=torch.uint8)
    call_kwargs = {
        "input": torch.empty((2, 4), dtype=torch.uint8),
        "input_scale": torch.empty((2,), dtype=torch.uint8),
        "alpha": torch.empty((1,), dtype=torch.float32),
        "tile_idx_to_group_idx": torch.empty((1,), dtype=torch.int32),
        "tile_idx_to_mn_limit": torch.empty((1,), dtype=torch.int32),
        "permuted_idx_to_expanded_idx": torch.empty((2,), dtype=torch.int32),
        "num_non_exiting_tiles": torch.empty((1,), dtype=torch.int32),
        "global_sf": torch.empty((1,), dtype=torch.float32),
        "num_experts": 1,
        "top_k": 1,
        "num_local_experts": 1,
        "local_expert_offset": 0,
        "tile_size": 128,
        "scaling_vector_size": 16,
        "activation_type": int(ActivationType.Swiglu),
        "swiglu_limit_scalar": float("nan"),
    }
    if locality_domain:
        call_kwargs.update(
            {
                "weight_0": weight,
                "weight_1": weight,
                "weight_scale_0": weight_scale,
                "weight_scale_1": weight_scale,
                "output_tensor": torch.empty((2, 8), dtype=torch.uint8),
                "output_sf_tensor": torch.empty((2,), dtype=torch.uint8),
            }
        )
    else:
        call_kwargs.update(
            {
                "weight": weight,
                "weight_scale": weight_scale,
                "output_tensor": None,
                "output_sf_tensor": None,
            }
        )

    with pytest.raises(ValueError, match="must not be NaN"):
        op._init_fn(**call_kwargs)


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on Rubin (SM 107) GPUs",
)
@pytest.mark.parametrize("tile_size", [128])
@pytest.mark.parametrize("ep_size", [1, 8])
@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("num_tokens", [128, 515])
def test_nvfp4_gather_grouped_gemm_swiglu_locality_domain_rubin(
    num_tokens: int, top_k: int, ep_size: int, tile_size: int
):
    _skip_if_no_locality_domain()

    sf_vec_size = 16
    hidden_size = 2048
    interm_size = 1536
    num_experts = 256
    num_local_experts = num_experts // ep_size

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
        _,
    ) = _setup_locality_domain_routing(num_tokens, num_experts, num_local_experts, top_k, tile_size)
    max_num_permuted_tokens = permuted_idx_to_expanded_idx.size(0)

    a_fp4, a_sf_unswizzled, a_global_sf = _create_quantized_locality_domain_inputs(
        num_tokens, hidden_size, sf_vec_size
    )
    weight, weight_sf, weight_global_sf = _create_quantized_locality_domain_weights(
        num_local_experts, interm_size, hidden_size, sf_vec_size
    )
    alpha = a_global_sf * weight_global_sf
    global_sf = torch.tensor([1.0], dtype=torch.float32, device="cuda")

    c_ref, c_sf_ref = torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_rubin(
        a_fp4,
        weight,
        a_sf_unswizzled,
        weight_sf,
        alpha,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        global_sf,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        scaling_vector_size=sf_vec_size,
        output_tensor=None,
        output_sf_tensor=None,
        partition_id=-1,
        activation_type=ActivationType.Swiglu,
    )

    half_weight_n = weight.size(1) // 2
    c_locality_domain = torch.empty(
        max_num_permuted_tokens, interm_size // 2, dtype=a_fp4.dtype, device=a_fp4.device
    )
    c_sf_locality_domain = torch.empty(
        max_num_permuted_tokens * interm_size // sf_vec_size, dtype=torch.uint8, device=a_fp4.device
    )

    start_for_all_locality_domain()
    try:
        for locality_domain_id in range(2):
            with locality_domain_device(locality_domain_id):
                with torch.cuda.stream(get_locality_domain_stream(locality_domain_id)):
                    weight_shard = weight.view(torch.uint8)[
                        :,
                        locality_domain_id * half_weight_n : (locality_domain_id + 1)
                        * half_weight_n,
                    ]
                    weight_shard = weight_shard.contiguous().view(torch.float4_e2m1fn_x2)
                    weight_sf_shard = weight_sf[
                        :,
                        locality_domain_id * half_weight_n : (locality_domain_id + 1)
                        * half_weight_n,
                    ].contiguous()
                    torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_rubin(
                        a_fp4,
                        weight_shard,
                        a_sf_unswizzled,
                        weight_sf_shard,
                        alpha,
                        tile_idx_to_group_idx,
                        tile_idx_to_mn_limit,
                        permuted_idx_to_expanded_idx,
                        num_non_exiting_tiles,
                        global_sf,
                        num_experts=num_experts,
                        top_k=top_k,
                        num_local_experts=num_local_experts,
                        local_expert_offset=0,
                        tile_size=tile_size,
                        scaling_vector_size=sf_vec_size,
                        output_tensor=c_locality_domain,
                        output_sf_tensor=c_sf_locality_domain,
                        partition_id=locality_domain_id,
                        activation_type=ActivationType.Swiglu,
                    )
    finally:
        end_for_all_locality_domain()
    torch.cuda.synchronize()

    num_valid = total_num_padded_tokens.item()
    valid_mask = _valid_permuted_token_mask(tile_idx_to_mn_limit, num_valid, tile_size)
    c_valid = c_locality_domain.view(torch.uint8)[:num_valid][valid_mask]
    c_ref_valid = c_ref.view(torch.uint8)[:num_valid][valid_mask]
    assert c_valid.any()
    torch.testing.assert_close(c_valid, c_ref_valid)

    c_sf_locality_domain = unswizzle_sf(
        c_sf_locality_domain, max_num_permuted_tokens, interm_size, sf_vec_size
    )
    c_sf_ref = unswizzle_sf(c_sf_ref, max_num_permuted_tokens, interm_size, sf_vec_size)
    torch.testing.assert_close(
        c_sf_locality_domain[:num_valid][valid_mask], c_sf_ref[:num_valid][valid_mask]
    )


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on Rubin (SM 107) GPUs",
)
@pytest.mark.parametrize("tile_size", [128])
@pytest.mark.parametrize("ep_size", [1, 8])
@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("num_tokens", [128, 515])
def test_nvfp4_grouped_gemm_finalize_locality_domain_rubin(
    num_tokens: int, top_k: int, ep_size: int, tile_size: int
):
    _skip_if_no_locality_domain()

    sf_vec_size = 16
    hidden_size = 2048
    interm_size = 1536
    num_experts = 256
    num_local_experts = num_experts // ep_size

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        _,
        num_non_exiting_tiles,
        token_final_scales,
    ) = _setup_locality_domain_routing(num_tokens, num_experts, num_local_experts, top_k, tile_size)
    max_num_permuted_tokens = permuted_idx_to_expanded_idx.size(0)

    torch.manual_seed(99)
    fc2_input_bf16 = (
        torch.randn(max_num_permuted_tokens, interm_size, dtype=torch.bfloat16, device="cuda")
        * 0.05
    )
    fc2_global_sf = fc2_input_bf16.abs().max().float() / (448 * 6)
    fc2_input, fc2_input_sf = torch.ops.trtllm.fp4_quantize(
        fc2_input_bf16, 1 / fc2_global_sf, sf_vec_size, False
    )
    fc2_input = fc2_input.view(torch.float4_e2m1fn_x2)

    fc2_weight_bf16 = (
        torch.randn(
            num_local_experts, hidden_size, interm_size, dtype=torch.bfloat16, device="cuda"
        )
        * 0.05
    )
    fc2_weight_global_sf = fc2_weight_bf16.abs().amax(dim=(1, 2)).float() / (448 * 6)
    fc2_weight, fc2_weight_sf = torch.ops.trtllm.fp4_quantize(
        fc2_weight_bf16, 1 / fc2_weight_global_sf, sf_vec_size, False
    )
    fc2_weight = fc2_weight.view(torch.float4_e2m1fn_x2)
    fc2_weight_sf = fc2_weight_sf.view(num_local_experts, hidden_size, interm_size // sf_vec_size)
    fc2_alpha = fc2_global_sf * fc2_weight_global_sf

    output_ref = torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_finalize_rubin(
        input=fc2_input,
        weight=fc2_weight,
        input_scale=fc2_input_sf.view(torch.uint8),
        weight_scale=fc2_weight_sf.view(torch.uint8),
        alpha=fc2_alpha,
        tile_idx_to_group_idx=tile_idx_to_group_idx,
        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
        num_non_exiting_tiles=num_non_exiting_tiles,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        output_dtype=torch.bfloat16,
    )

    output = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
    half_hidden = hidden_size // 2
    start_for_all_locality_domain()
    try:
        for locality_domain_id in range(2):
            with locality_domain_device(locality_domain_id):
                with torch.cuda.stream(get_locality_domain_stream(locality_domain_id)):
                    weight_shard = fc2_weight.view(torch.uint8)[
                        :, locality_domain_id * half_hidden : (locality_domain_id + 1) * half_hidden
                    ]
                    weight_shard = weight_shard.contiguous().view(torch.float4_e2m1fn_x2)
                    weight_sf_shard = fc2_weight_sf[
                        :, locality_domain_id * half_hidden : (locality_domain_id + 1) * half_hidden
                    ]
                    torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_finalize_inplace_rubin(
                        input=fc2_input,
                        weight=weight_shard,
                        input_scale=fc2_input_sf.view(torch.uint8),
                        weight_scale=weight_sf_shard.contiguous().view(torch.uint8),
                        alpha=fc2_alpha,
                        output=output,
                        tile_idx_to_group_idx=tile_idx_to_group_idx,
                        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
                        permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
                        num_non_exiting_tiles=num_non_exiting_tiles,
                        token_final_scales=token_final_scales,
                        num_experts=num_experts,
                        top_k=top_k,
                        num_local_experts=num_local_experts,
                        local_expert_offset=0,
                        tile_size=tile_size,
                        output_dtype=torch.bfloat16,
                    )
    finally:
        end_for_all_locality_domain()
    torch.cuda.synchronize()

    assert output[:, :half_hidden].any()
    assert output[:, half_hidden:].any()
    torch.testing.assert_close(output, output_ref, rtol=1e-2, atol=0.15)


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on Rubin (SM 107) GPUs",
)
@pytest.mark.parametrize("tile_size", [128])
@pytest.mark.parametrize("ep_size", [1, 8])
@pytest.mark.parametrize("top_k", [1, 2])
def test_bf16_gather_grouped_gemm_swiglu_locality_domain_rubin(
    top_k: int, ep_size: int, tile_size: int
):
    _skip_if_no_locality_domain()

    num_tokens = 128
    hidden_size = 2048
    interm_size = 1536
    num_experts = 256
    num_local_experts = num_experts // ep_size

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
        _,
    ) = _setup_locality_domain_routing(num_tokens, num_experts, num_local_experts, top_k, tile_size)
    max_num_permuted_tokens = permuted_idx_to_expanded_idx.size(0)

    torch.manual_seed(7)
    input_tensor = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda") * 0.05
    weight = (
        torch.randn(
            num_local_experts, interm_size * 2, hidden_size, dtype=torch.bfloat16, device="cuda"
        )
        * 0.05
    )
    weight = interleave_linear_and_gate(weight, group_size=32, dim=1)
    alpha = torch.ones(num_local_experts, dtype=torch.float32, device="cuda")

    output_ref = torch.ops.trtllm.cute_dsl_bf16_gather_grouped_gemm_swiglu_rubin(
        input=input_tensor,
        weight=weight,
        alpha=alpha,
        tile_idx_to_group_idx=tile_idx_to_group_idx,
        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
        num_non_exiting_tiles=num_non_exiting_tiles,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        output_tensor=None,
        partition_id=-1,
    )

    output = torch.empty(max_num_permuted_tokens, interm_size, dtype=torch.bfloat16, device="cuda")
    half_weight_n = weight.size(1) // 2
    start_for_all_locality_domain()
    try:
        for locality_domain_id in range(2):
            with locality_domain_device(locality_domain_id):
                with torch.cuda.stream(get_locality_domain_stream(locality_domain_id)):
                    torch.ops.trtllm.cute_dsl_bf16_gather_grouped_gemm_swiglu_rubin(
                        input=input_tensor,
                        weight=weight[
                            :,
                            locality_domain_id * half_weight_n : (locality_domain_id + 1)
                            * half_weight_n,
                        ].contiguous(),
                        alpha=alpha,
                        tile_idx_to_group_idx=tile_idx_to_group_idx,
                        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
                        permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
                        num_non_exiting_tiles=num_non_exiting_tiles,
                        num_experts=num_experts,
                        top_k=top_k,
                        num_local_experts=num_local_experts,
                        local_expert_offset=0,
                        tile_size=tile_size,
                        output_tensor=output,
                        partition_id=locality_domain_id,
                    )
    finally:
        end_for_all_locality_domain()
    torch.cuda.synchronize()

    num_valid = total_num_padded_tokens.item()
    valid_mask = _valid_permuted_token_mask(tile_idx_to_mn_limit, num_valid, tile_size)
    torch.testing.assert_close(
        output[:num_valid][valid_mask], output_ref[:num_valid][valid_mask], rtol=1e-2, atol=0.15
    )


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on Rubin (SM 107) GPUs",
)
@pytest.mark.parametrize("tile_size", [128])
@pytest.mark.parametrize("ep_size", [1, 8])
@pytest.mark.parametrize("top_k", [1, 2])
def test_bf16_grouped_gemm_finalize_locality_domain_rubin(top_k: int, ep_size: int, tile_size: int):
    _skip_if_no_locality_domain()

    num_tokens = 128
    hidden_size = 2048
    interm_size = 1536
    num_experts = 256
    num_local_experts = num_experts // ep_size

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        _,
        num_non_exiting_tiles,
        token_final_scales,
    ) = _setup_locality_domain_routing(num_tokens, num_experts, num_local_experts, top_k, tile_size)
    max_num_permuted_tokens = permuted_idx_to_expanded_idx.size(0)

    torch.manual_seed(11)
    input_tensor = (
        torch.randn(max_num_permuted_tokens, interm_size, dtype=torch.bfloat16, device="cuda")
        * 0.05
    )
    weight = (
        torch.randn(
            num_local_experts, hidden_size, interm_size, dtype=torch.bfloat16, device="cuda"
        )
        * 0.05
    )

    output_ref = torch.ops.trtllm.cute_dsl_bf16_grouped_gemm_finalize_rubin(
        input=input_tensor,
        weight=weight,
        tile_idx_to_group_idx=tile_idx_to_group_idx,
        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
        num_non_exiting_tiles=num_non_exiting_tiles,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        output_dtype=torch.bfloat16,
    )

    output = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
    half_hidden = hidden_size // 2
    start_for_all_locality_domain()
    try:
        for locality_domain_id in range(2):
            with locality_domain_device(locality_domain_id):
                with torch.cuda.stream(get_locality_domain_stream(locality_domain_id)):
                    torch.ops.trtllm.cute_dsl_bf16_grouped_gemm_finalize_inplace_rubin(
                        input=input_tensor,
                        weight=weight[
                            :,
                            locality_domain_id * half_hidden : (locality_domain_id + 1)
                            * half_hidden,
                        ].contiguous(),
                        output=output,
                        tile_idx_to_group_idx=tile_idx_to_group_idx,
                        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
                        permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
                        num_non_exiting_tiles=num_non_exiting_tiles,
                        token_final_scales=token_final_scales,
                        num_experts=num_experts,
                        top_k=top_k,
                        num_local_experts=num_local_experts,
                        local_expert_offset=0,
                        tile_size=tile_size,
                        output_dtype=torch.bfloat16,
                    )
    finally:
        end_for_all_locality_domain()
    torch.cuda.synchronize()

    assert output[:, :half_hidden].any()
    assert output[:, half_hidden:].any()
    torch.testing.assert_close(output, output_ref, rtol=1e-2, atol=0.15)


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on Rubin (SM 107) GPUs",
)
@pytest.mark.parametrize("num_tokens", [128])
@pytest.mark.parametrize("top_k", [1, 2])
def test_moe_module_locality_domain_correctness_rubin(num_tokens: int, top_k: int):
    _skip_if_no_locality_domain()

    from _torch.moe.quantize_utils import get_test_quant_params
    from transformers.configuration_utils import PretrainedConfig

    from tensorrt_llm._torch.locality_domain.policy import LocalityDomainPolicy
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod
    from tensorrt_llm._torch.moe.fused_moe.create_moe import create_moe
    from tensorrt_llm._utils import mpi_rank
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantAlgo

    hidden_size = 2048
    intermediate_size = 1536
    num_experts = 256
    dtype = torch.bfloat16

    mapping = Mapping()
    mapping.rank = mpi_rank()

    with torch.device(f"cuda:{mapping.rank}"):
        torch.manual_seed(0)
        torch.cuda.manual_seed(0)

        routing_method = RenormalizeMoeRoutingMethod(top_k=top_k)
        input_tensor = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")
        router_logits = torch.randn((num_tokens, num_experts), dtype=dtype, device="cuda")

        quantize_util_cls, quant_config, quant_kwargs = get_test_quant_params(
            QuantAlgo.NVFP4, input_tensor, "CUTEDSL"
        )
        quantize_util = quantize_util_cls(
            num_experts=num_experts,
            dtype=dtype,
            intermediate_size=intermediate_size,
            hidden_size=hidden_size,
            quant_config=quant_config,
            bias=False,
            swiglu_gptoss_style=False,
        )
        weights = quantize_util.create_weights(**quant_kwargs)

        pretrained_config = PretrainedConfig()
        pretrained_config.num_experts = num_experts
        pretrained_config.hidden_size = hidden_size
        pretrained_config.intermediate_size = intermediate_size
        pretrained_config.torch_dtype = dtype

        def create_module(enable_locality_domains: bool):
            model_config = ModelConfig(
                pretrained_config=pretrained_config,
                quant_config=quant_config,
                mapping=mapping,
                moe_backend="CUTEDSL",
                locality_domain_policy=LocalityDomainPolicy(enabled=enable_locality_domains),
            )
            moe = create_moe(
                routing_method=routing_method,
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                dtype=dtype,
                reduce_results=True,
                model_config=model_config,
                allow_backend_degradation=False,
            )
            backend = moe.backend
            moe.create_weights()
            moe.load_weights([weights])
            source_storage_ptrs = {}
            if enable_locality_domains and top_k == 2:
                source_storage_ptrs = {
                    "w3_w1_weight": backend.w3_w1_weight.untyped_storage().data_ptr(),
                    "w2_weight": backend.w2_weight.untyped_storage().data_ptr(),
                    "fc1_weight_block": backend.quant_scales.fc1_weight_block.untyped_storage().data_ptr(),
                    "fc2_weight_block": backend.quant_scales.fc2_weight_block.untyped_storage().data_ptr(),
                }
            moe.post_load_weights()
            moe.cuda()
            return moe, source_storage_ptrs

        base_moe, _ = create_module(False)
        locality_domain_moe, source_storage_ptrs = create_module(True)
        locality_domain_backend = locality_domain_moe.backend

        if top_k == 2:
            assert locality_domain_backend._locality_domain_runtime is not None
            assert locality_domain_backend._locality_domain_weight_shards is not None
            assert hasattr(locality_domain_backend, "_cached_reserved_moe_output_memset_stream")
            for shard in locality_domain_backend._locality_domain_weight_shards:
                for name, source_storage_ptr in source_storage_ptrs.items():
                    assert shard[name].untyped_storage().data_ptr() != source_storage_ptr
            for param_name in (
                "w3_w1_weight",
                "w2_weight",
                "w3_w1_weight_scale",
                "w2_weight_scale",
            ):
                assert getattr(locality_domain_backend, param_name).numel() == 0
            assert locality_domain_backend.quant_scales.fc1_weight_block.numel() == 0
            assert locality_domain_backend.quant_scales.fc2_weight_block.numel() == 0

        with torch.inference_mode():
            base_output = base_moe.forward(input_tensor, router_logits)
            locality_domain_output = locality_domain_moe.forward(input_tensor, router_logits)

        torch.cuda.synchronize()
        torch.testing.assert_close(base_output, locality_domain_output, rtol=1e-2, atol=0.15)


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on Rubin (SM 107) GPUs",
)
@pytest.mark.parametrize(
    ("quant_algo", "rtol", "atol"),
    [
        pytest.param(None, 1e-2, 2e-2, id="bf16"),
        pytest.param(QuantAlgo.NVFP4, 1e-2, 0.15, id="nvfp4"),
    ],
)
def test_moe_module_locality_domain_lifecycle_and_forward_rubin(quant_algo, rtol, atol):
    _skip_if_no_locality_domain()

    from _torch.moe.quantize_utils import get_test_quant_params
    from transformers.configuration_utils import PretrainedConfig

    from tensorrt_llm._torch.locality_domain.policy import LocalityDomainPolicy
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod
    from tensorrt_llm._torch.moe.fused_moe.create_moe import create_moe
    from tensorrt_llm._utils import mpi_rank
    from tensorrt_llm.mapping import Mapping

    hidden_size = 2048
    intermediate_size = 1536
    num_experts = 256
    num_tokens = 128
    top_k = 2
    dtype = torch.bfloat16

    mapping = Mapping()
    mapping.rank = mpi_rank()

    with torch.device(f"cuda:{mapping.rank}"):
        torch.manual_seed(0)
        torch.cuda.manual_seed(0)

        routing_method = RenormalizeMoeRoutingMethod(top_k=top_k)
        input_tensor = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")
        router_logits = torch.randn((num_tokens, num_experts), dtype=dtype, device="cuda")

        quantize_util_cls, quant_config, quant_kwargs = get_test_quant_params(
            quant_algo, input_tensor, "CUTEDSL"
        )
        quantize_util = quantize_util_cls(
            num_experts=num_experts,
            dtype=dtype,
            intermediate_size=intermediate_size,
            hidden_size=hidden_size,
            quant_config=quant_config,
            bias=False,
            swiglu_gptoss_style=False,
        )
        weights = quantize_util.create_weights(**quant_kwargs)

        pretrained_config = PretrainedConfig()
        pretrained_config.num_experts = num_experts
        pretrained_config.hidden_size = hidden_size
        pretrained_config.intermediate_size = intermediate_size
        pretrained_config.torch_dtype = dtype

        def create_module(enable_locality_domains: bool, post_load: bool = True):
            model_config = ModelConfig(
                pretrained_config=pretrained_config,
                quant_config=quant_config,
                mapping=mapping,
                moe_backend="CUTEDSL",
                locality_domain_policy=LocalityDomainPolicy(enabled=enable_locality_domains),
            )
            moe = create_moe(
                routing_method=routing_method,
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                dtype=dtype,
                reduce_results=True,
                model_config=model_config,
                allow_backend_degradation=False,
            )
            backend = moe.backend
            moe.create_weights()
            moe.load_weights([weights])
            full_w3_w1 = None
            full_w2 = None
            source_storage_ptrs = ()
            if enable_locality_domains:
                full_w3_w1 = backend.w3_w1_weight.data.clone()
                full_w2 = backend.w2_weight.data.clone()
                source_storage_ptrs = (
                    backend.w3_w1_weight.untyped_storage().data_ptr(),
                    backend.w2_weight.untyped_storage().data_ptr(),
                )
            if post_load:
                moe.transform_weights()
                moe.cache_derived_state()
            moe.cuda()
            return moe, full_w3_w1, full_w2, source_storage_ptrs

        base_module, _, _, _ = create_module(False)
        locality_module, full_w3_w1, full_w2, source_storage_ptrs = create_module(True)
        locality_domain_backend = locality_module.backend

        assert locality_domain_backend._locality_domain_runtime is not None
        assert locality_domain_backend._locality_domain_weight_shards is not None
        assert hasattr(locality_domain_backend, "_cached_reserved_moe_output_memset_stream")

        shards = locality_domain_backend._locality_domain_weight_shards
        # Repeated reader walks must preserve already-localized storage.
        locality_module.cache_derived_state()
        assert locality_domain_backend._locality_domain_weight_shards is shards
        for shard in shards:
            assert shard["w3_w1_weight"].untyped_storage().data_ptr() != source_storage_ptrs[0]
            assert shard["w2_weight"].untyped_storage().data_ptr() != source_storage_ptrs[1]
        assert torch.equal(torch.cat([s["w3_w1_weight"] for s in shards], dim=1), full_w3_w1)
        assert torch.equal(torch.cat([s["w2_weight"] for s in shards], dim=1), full_w2)
        assert locality_domain_backend.w3_w1_weight.numel() == 0
        assert locality_domain_backend.w2_weight.numel() == 0

        # A second transform must preserve the localized shards.
        locality_module.transform_weights()
        assert locality_domain_backend._locality_domain_weight_shards is shards

        # Check the public MoE forward path; backend accuracy is covered elsewhere.
        with torch.inference_mode():
            base_output = base_module(input_tensor, router_logits)
            locality_domain_output = locality_module(input_tensor, router_logits)

        torch.cuda.synchronize()
        torch.testing.assert_close(base_output, locality_domain_output, rtol=rtol, atol=atol)

        # A staged load skips transform_weights and only refreshes derived state.
        staged_moe, _, _, _ = create_module(True, post_load=False)
        with pytest.raises(NotImplementedError, match="staged loads"):
            staged_moe.cache_derived_state()

        # Direct updates and explicit reload hooks both rebuild released weights.
        for explicit_pre_reload in (False, True):
            shards = locality_domain_backend._locality_domain_weight_shards
            if explicit_pre_reload:
                locality_module.pre_reload_weights()
            locality_module.load_weights([weights])
            locality_module.transform_weights()
            locality_module.cache_derived_state()
            assert locality_domain_backend._locality_domain_weight_shards is not shards
            with torch.inference_mode():
                reloaded_output = locality_module(input_tensor, router_logits)
            torch.cuda.synchronize()
            torch.testing.assert_close(reloaded_output, base_output, rtol=rtol, atol=atol)


@requires_mxfp8_fused_fc12("cute_dsl_mxfp8_fused_fc12_moe_inplace_rubin")
@pytest.mark.parametrize("num_tokens", [16, 4096])
def test_moe_module_mxfp8_locality_domain_static_split_rubin(
    num_tokens: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the opt-in, locality domains for an MXFP8 layer are a static planner decision.

    ``transform_weights`` shards the weights onto the two partitions and
    releases the full parameters and block scales (the shards are the only
    copy), and every shape runs the split, prefill-sized rows included. A
    refit rebuilds the full parameters from the shards, so a refit that
    rewrites only one projection keeps the rest, and the next transform
    refreshes the same shard tensors in place.
    """
    _skip_if_no_locality_domain()
    monkeypatch.setenv("TRTLLM_LOCALITY_DOMAIN_MXFP8_MOE", "1")

    from _torch.moe.quantize_utils import get_test_quant_params
    from transformers.configuration_utils import PretrainedConfig

    from tensorrt_llm._torch.locality_domain.policy import LocalityDomainPolicy
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod
    from tensorrt_llm._torch.moe.fused_moe.create_moe import create_moe
    from tensorrt_llm._utils import mpi_rank
    from tensorrt_llm.mapping import Mapping

    hidden_size, intermediate_size, num_experts, top_k = 2048, 1536, 64, 4
    dtype = torch.bfloat16
    mapping = Mapping()
    mapping.rank = mpi_rank()
    with torch.device(f"cuda:{mapping.rank}"):
        torch.manual_seed(0)
        torch.cuda.manual_seed(0)
        routing_method = RenormalizeMoeRoutingMethod(top_k=top_k)
        x = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")
        router_logits = torch.randn((num_tokens, num_experts), dtype=dtype, device="cuda")
        quantize_util_cls, quant_config, quant_kwargs = get_test_quant_params(
            QuantAlgo.MXFP8, x, "CUTEDSL"
        )
        quantize_util = quantize_util_cls(
            num_experts=num_experts,
            dtype=dtype,
            intermediate_size=intermediate_size,
            hidden_size=hidden_size,
            quant_config=quant_config,
        )
        weights = quantize_util.create_weights(**quant_kwargs)
        pretrained_config = PretrainedConfig()
        pretrained_config.num_experts = num_experts
        pretrained_config.hidden_size = hidden_size
        pretrained_config.intermediate_size = intermediate_size
        pretrained_config.torch_dtype = dtype

        def create_module(enable_locality_domains: bool, module_weights=None):
            model_config = ModelConfig(
                pretrained_config=pretrained_config,
                quant_config=quant_config,
                mapping=mapping,
                moe_backend="CUTEDSL",
                locality_domain_policy=LocalityDomainPolicy(enabled=enable_locality_domains),
            )
            moe = create_moe(
                routing_method=routing_method,
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                dtype=dtype,
                reduce_results=True,
                model_config=model_config,
                allow_backend_degradation=False,
            )
            assert isinstance(moe.backend, TrtllmCutedslFusedFc12Mxfp8Impl)
            moe.create_weights()
            moe.load_weights([weights if module_weights is None else module_weights])
            moe.transform_weights()
            moe.cache_derived_state()
            moe.cuda()
            return moe

        base_module = create_module(False)
        split_module = create_module(True)
        base_backend = base_module.backend
        split_backend = split_module.backend
        assert base_backend._locality_domain_weight_shards is None
        shards = split_backend._locality_domain_weight_shards
        assert shards is not None and len(shards) == 2

        def assert_released(backend):
            for name in ("w3_w1_weight", "w2_weight", "w3_w1_weight_scale", "w2_weight_scale"):
                assert getattr(backend, name).numel() == 0, name
            assert backend.quant_scales.fc31_weight_block_scale.numel() == 0
            assert backend.quant_scales.fc2_weight_block_scale.numel() == 0

        assert_released(split_backend)
        # The shards together are exactly one copy of the full weights.
        assert torch.equal(
            torch.cat([s["w3_w1_weight"] for s in shards], dim=1).view(torch.uint8),
            base_backend.w3_w1_weight.view(torch.uint8),
        )
        assert torch.equal(
            torch.cat([s["w2_weight"] for s in shards], dim=2).view(torch.uint8),
            base_backend.w2_weight.view(torch.uint8),
        )

        # The test weights drive outputs to ~1e5, where one BF16 ulp is 512-1024.
        # Each shard rounds its partial FC2 sum to BF16 before the atomic add,
        # one more rounding than the single kernel, and the two shards' atomic
        # accumulation order moves some elements by one ulp between runs.
        # Compare on the scale of the output rather than elementwise.
        def assert_matches(out, ref, label):
            out, ref = out.float(), ref.float()
            rms_rel = ((out - ref).norm() / ref.norm()).item()
            cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
            assert rms_rel <= 1e-2 and cos >= 0.9999, (
                f"{label}: rms_rel={rms_rel:.5f} cos={cos:.6f}"
            )

        with torch.inference_mode():
            out_base = base_module(x, router_logits)
            out_split = split_module(x, router_logits)
        torch.cuda.synchronize()
        assert_matches(out_split, out_base, "static split vs full GPU")

        # Refit after the release: the reload re-creates the full parameters,
        # the next transform re-shards and releases them again.
        split_module.load_weights([weights])
        split_module.transform_weights()
        split_module.cache_derived_state()
        assert_released(split_backend)
        assert len(split_backend._locality_domain_weight_shards) == 2
        with torch.inference_mode():
            out_refit = split_module(x, router_logits)
        torch.cuda.synchronize()
        assert_matches(out_refit, out_base, "static split after refit vs full GPU")

        # Refits refresh the shard tensors in place, so captured CUDA graphs
        # keep valid addresses.
        def shard_ptrs():
            return [
                {name: t.data_ptr() for name, t in shard.items()}
                for shard in split_backend._locality_domain_weight_shards
            ]

        ptrs = shard_ptrs()

        # A refit with different weights must reach the shards.
        torch.manual_seed(1)
        weights2 = quantize_util.create_weights(**quant_kwargs)
        split_module.load_weights([weights2])
        split_module.transform_weights()
        split_module.cache_derived_state()
        assert_released(split_backend)
        assert shard_ptrs() == ptrs
        with torch.inference_mode():
            out_new = split_module(x, router_logits)
            out_new_ref = create_module(False, weights2)(x, router_logits)
        torch.cuda.synchronize()
        assert_matches(out_new, out_new_ref, "static split after refit with new weights")

        # A refit that rewrites only one projection (w1 of every expert, with
        # its scales) keeps w3, w2 and their scales from the shards.
        torch.manual_seed(2)
        weights3 = quantize_util.create_weights(**quant_kwargs)
        w1_only = {k: v for k, v in weights3.items() if ".w1." in k}
        assert w1_only
        # As the RLHF finalize walk does: a partial load defers
        # process_weights_after_loading, and the transform then re-splits.
        split_module.load_weights([w1_only], allow_partial_loading=True)
        for mod in split_module.modules():
            if hasattr(mod, "process_weights_after_loading"):
                mod.process_weights_after_loading()
        split_module.transform_weights()
        split_module.cache_derived_state()
        assert_released(split_backend)
        assert shard_ptrs() == ptrs
        merged = dict(weights2)
        merged.update(w1_only)
        with torch.inference_mode():
            out_partial = split_module(x, router_logits)
            out_partial_ref = create_module(False, merged)(x, router_logits)
        torch.cuda.synchronize()
        assert_matches(out_partial, out_partial_ref, "static split after a w1-only refit")


@requires_mxfp8_fused_fc12("cute_dsl_mxfp8_fused_fc12_moe_inplace_rubin")
def test_moe_module_mxfp8_locality_domain_refit_under_cuda_graph_rubin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CUDA graph captured before a refit must compute with the refit weights.

    The refit flow keeps captured graphs (it never recaptures), so decode
    replays after ``update_weights`` go through the addresses captured at
    warmup. Capture the split MXFP8 layer's forward once, then refit with new
    weights and with ``w1`` only, and replay the original graph each time
    against a full-GPU module built from the same weights.
    """
    _skip_if_no_locality_domain()
    monkeypatch.setenv("TRTLLM_LOCALITY_DOMAIN_MXFP8_MOE", "1")

    from _torch.moe.quantize_utils import get_test_quant_params
    from transformers.configuration_utils import PretrainedConfig

    from tensorrt_llm._torch.locality_domain.policy import LocalityDomainPolicy
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod
    from tensorrt_llm._torch.moe.fused_moe.create_moe import create_moe
    from tensorrt_llm._utils import mpi_rank
    from tensorrt_llm.mapping import Mapping

    num_tokens, hidden_size, intermediate_size, num_experts, top_k = 16, 2048, 1536, 64, 4
    dtype = torch.bfloat16
    mapping = Mapping()
    mapping.rank = mpi_rank()
    with torch.device(f"cuda:{mapping.rank}"):
        torch.manual_seed(0)
        torch.cuda.manual_seed(0)
        routing_method = RenormalizeMoeRoutingMethod(top_k=top_k)
        x = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")
        router_logits = torch.randn((num_tokens, num_experts), dtype=dtype, device="cuda")
        quantize_util_cls, quant_config, quant_kwargs = get_test_quant_params(
            QuantAlgo.MXFP8, x, "CUTEDSL"
        )
        quantize_util = quantize_util_cls(
            num_experts=num_experts,
            dtype=dtype,
            intermediate_size=intermediate_size,
            hidden_size=hidden_size,
            quant_config=quant_config,
        )
        weights = quantize_util.create_weights(**quant_kwargs)
        pretrained_config = PretrainedConfig()
        pretrained_config.num_experts = num_experts
        pretrained_config.hidden_size = hidden_size
        pretrained_config.intermediate_size = intermediate_size
        pretrained_config.torch_dtype = dtype

        def create_module(enable_locality_domains: bool, module_weights):
            model_config = ModelConfig(
                pretrained_config=pretrained_config,
                quant_config=quant_config,
                mapping=mapping,
                moe_backend="CUTEDSL",
                locality_domain_policy=LocalityDomainPolicy(enabled=enable_locality_domains),
            )
            moe = create_moe(
                routing_method=routing_method,
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                dtype=dtype,
                reduce_results=True,
                model_config=model_config,
                allow_backend_degradation=False,
            )
            moe.create_weights()
            moe.load_weights([module_weights])
            moe.transform_weights()
            moe.cache_derived_state()
            moe.cuda()
            return moe

        def reference(module_weights):
            with torch.inference_mode():
                out = create_module(False, module_weights)(x, router_logits)
            torch.cuda.synchronize()
            return out

        # Same tolerance rationale as the static-split test: outputs are ~1e5
        # and the two shards round and accumulate in a different order.
        def rms_rel(out, ref):
            out, ref = out.float(), ref.float()
            return ((out - ref).norm() / ref.norm()).item()

        def assert_matches(out, ref, label):
            cos = torch.nn.functional.cosine_similarity(
                out.float().flatten(), ref.float().flatten(), dim=0
            ).item()
            err = rms_rel(out, ref)
            assert err <= 1e-2 and cos >= 0.9999, f"{label}: rms_rel={err:.5f} cos={cos:.6f}"

        split_module = create_module(True, weights)
        assert split_module.backend._locality_domain_weight_shards is not None

        # Warm up on a side stream (initializes the partition streams, the
        # tactics and the allocator pools), then capture.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.inference_mode():
            for _ in range(2):
                split_module(x, router_logits)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.inference_mode(), defer_capture_gc(), torch.cuda.graph(graph):
                assert not gc.isenabled()
                graph_out = split_module(x, router_logits)

            graph.replay()
            torch.cuda.synchronize()
            out_before = graph_out.clone()
            assert_matches(out_before, reference(weights), "graph replay before refit")

            # A full refit with different weights, without recapturing.
            torch.manual_seed(1)
            weights2 = quantize_util.create_weights(**quant_kwargs)
            split_module.load_weights([weights2])
            split_module.transform_weights()
            split_module.cache_derived_state()
            graph.replay()
            torch.cuda.synchronize()
            out_after = graph_out.clone()
            # A stale graph would still match the old weights.
            assert rms_rel(out_after, out_before) > 0.1, (
                "replay after refit still sees the old weights"
            )
            assert_matches(out_after, reference(weights2), "graph replay after a full refit")

            # A partial refit (w1 of every expert, with its scales), finalized as
            # the RLHF walk does, again without recapturing.
            torch.manual_seed(2)
            weights3 = quantize_util.create_weights(**quant_kwargs)
            w1_only = {k: v for k, v in weights3.items() if ".w1." in k}
            assert w1_only
            split_module.load_weights([w1_only], allow_partial_loading=True)
            for mod in split_module.modules():
                if hasattr(mod, "process_weights_after_loading"):
                    mod.process_weights_after_loading()
            split_module.transform_weights()
            split_module.cache_derived_state()
            graph.replay()
            torch.cuda.synchronize()
            merged = dict(weights2)
            merged.update(w1_only)
            assert_matches(graph_out, reference(merged), "graph replay after a w1-only refit")
        finally:
            graph.reset()


@pytest.mark.skipif(
    get_sm_version() != 107,
    reason="This test is only supported on SM 107 (Rubin) GPUs",
)
@pytest.mark.parametrize("tile_size", [64, 128, 256])
@pytest.mark.parametrize("ep_size", [1, 8])
@pytest.mark.parametrize("top_k", [1, 2, 8])
@pytest.mark.parametrize("num_tokens", [128, 515, 1024])
def test_bf16_grouped_gemm_finalize_rubin(
    num_tokens: int, top_k: int, ep_size: int, tile_size: int
):
    """Test BF16 grouped GEMM with finalize fusion on Rubin (SM107).

    Uses torch.ops.trtllm.cute_dsl_bf16_grouped_gemm_finalize_rubin.
    No scale factors or quantization — direct BF16 inputs/outputs.
    """
    hidden_size = 4096
    interm_size = 8192
    num_experts = 256
    num_local_experts = num_experts // ep_size

    # Generate routing information
    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    token_final_scales, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    token_final_scales = token_final_scales.softmax(dim=-1).to(torch.float32)

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_local_experts,
        tile_tokens_dim=tile_size,
    )

    max_num_permuted_tokens = permuted_idx_to_expanded_idx.size(0)

    # Create BF16 input tensors (FC2: interm_size -> hidden_size)
    a = torch.randn(max_num_permuted_tokens, interm_size, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(
        num_local_experts, hidden_size, interm_size, dtype=torch.bfloat16, device="cuda"
    )
    # Compute reference: per-group GEMM + scatter-add finalize
    tile_group_list = tile_idx_to_group_idx.cpu().tolist()
    tile_mn_limit_list = tile_idx_to_mn_limit.cpu().tolist()
    permuted_idx_list = permuted_idx_to_expanded_idx.cpu().tolist()

    c_permuted = torch.zeros(
        max_num_permuted_tokens, hidden_size, dtype=torch.float32, device="cuda"
    )
    for tile_idx in range(num_non_exiting_tiles.item()):
        group_idx = tile_group_list[tile_idx]
        mn_limit = tile_mn_limit_list[tile_idx]
        start = tile_idx * tile_size
        end = min(start + tile_size, mn_limit)

        for i in range(start, end):
            a_row = a[i].float()
            gemm_row = a_row @ b[group_idx].float().T
            c_permuted[i] = gemm_row

    # Scatter-add with token_final_scales
    c_ref = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
    for tile_idx in range(num_non_exiting_tiles.item()):
        mn_limit = tile_mn_limit_list[tile_idx]
        start = tile_idx * tile_size
        end = min(start + tile_size, mn_limit)
        for i in range(start, end):
            expanded_idx = permuted_idx_list[i]
            token_idx = expanded_idx // top_k
            topk_idx = expanded_idx % top_k
            scale = token_final_scales[token_idx, topk_idx].item()
            c_ref[token_idx] += (c_permuted[i] * scale).to(torch.bfloat16)

    # Test all valid autotuner candidate tactics via direct runner call
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        Sm107ContiguousGroupedGemmFinalizeFusionRunner,
    )

    runner = Sm107ContiguousGroupedGemmFinalizeFusionRunner(
        num_experts, top_k, num_local_experts, 0, tile_size, torch.bfloat16
    )

    tactics = runner.get_valid_tactics(
        [
            a,
            b,
            torch.zeros_like(c_ref),
            tile_idx_to_group_idx,
            tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx,
            num_non_exiting_tiles,
            token_final_scales,
        ],
        None,
    )
    assert len(tactics) > 0, f"No valid tactics for tile_size={tile_size}"

    failed = []
    for tactic in tactics:
        mma_tiler, _, cluster, _ = tactic
        label = f"mma={mma_tiler[:2]} cluster={cluster}"
        output = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
        inputs = [
            a,
            b,
            output,
            tile_idx_to_group_idx,
            tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx,
            num_non_exiting_tiles,
            token_final_scales,
        ]
        with torch.inference_mode():
            c = runner.forward(inputs, tactic=tactic)
        match = torch.isclose(c, c_ref, rtol=1.6e-2, atol=1e-1).sum().item() / c_ref.numel()
        if match < 0.95:
            failed.append(f"{label}: match={match:.4f}")
    assert not failed, (
        f"tile_size={tile_size}: {len(failed)}/{len(tactics)} tactics failed:\n  "
        + "\n  ".join(failed)
    )


# ============================================================================
# Rubin MXFP8 fused FC12 MoE (gather + FC1 + SwiGLU + requant + FC2 + finalize)
# ============================================================================


def _mxfp8_dequant(w_e4m3: torch.Tensor, sf_ue8m0: torch.Tensor) -> torch.Tensor:
    """[O, K] e4m3 + [O, K/32] UE8M0 -> [O, K] float32."""
    from tensorrt_llm._torch.modules.mxfp8_utils import dequant_mxfp8_weight

    return dequant_mxfp8_weight(w_e4m3, sf_ue8m0, block_size=32)


def _mxfp8_quant_weights(w: torch.Tensor):
    """[L, N, K] bf16 -> ([L, N, K] e4m3, [L, N, K/32] UE8M0) with 1x32 blocks."""
    from tensorrt_llm._torch.modules.mxfp8_utils import quant_bf16_to_mxfp8

    num_groups, n, k = w.shape
    w_q, w_sf = quant_bf16_to_mxfp8(w.reshape(num_groups * n, k), 32)
    return w_q.view(num_groups, n, k), w_sf.view(num_groups, n, k // 32)


def _mxfp8_fused_fc12_reference(
    a_deq: torch.Tensor,
    w31_q: torch.Tensor,
    w31_sf: torch.Tensor,
    w2_q: torch.Tensor,
    w2_sf: torch.Tensor,
    token_final_scales: torch.Tensor,
    tile_idx_to_group_idx: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    permuted_idx_to_expanded_idx: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    tile_size: int,
    top_k: int,
    swiglu_limit: float,
) -> torch.Tensor:
    """Float32 oracle following the kernel's data flow, expert by expert.

    The FC1 intermediate is requantized to MXFP8 (1x32 UE8M0 blocks) before FC2
    exactly like the fused kernel does; the reference uses the power-of-two
    scale picked by ``quant_bf16_to_mxfp8`` (ceil), so blocks whose scale the
    kernel rounds differently contribute a small per-element mismatch.
    """
    from tensorrt_llm._torch.modules.mxfp8_utils import quant_bf16_to_mxfp8

    num_tokens, hidden = a_deq.shape
    out = torch.zeros(num_tokens, hidden, dtype=torch.float32, device=a_deq.device)

    num_valid_tiles = num_non_exiting_tiles.item()
    groups = tile_idx_to_group_idx[:num_valid_tiles].cpu().tolist()
    limits = tile_idx_to_mn_limit[:num_valid_tiles].cpu().tolist()
    permuted = permuted_idx_to_expanded_idx.cpu()
    rows_per_expert = {}
    for tile_idx, (group, limit) in enumerate(zip(groups, limits)):
        start = tile_idx * tile_size
        if limit > start:
            rows_per_expert.setdefault(group, []).append(permuted[start:limit])

    for expert, chunks in rows_per_expert.items():
        expanded = torch.cat(chunks).to(torch.long)
        tokens = expanded // top_k
        slots = expanded % top_k
        w31 = _mxfp8_dequant(w31_q[expert], w31_sf[expert])  # [2I, H]
        w2 = _mxfp8_dequant(w2_q[expert], w2_sf[expert])  # [H, I]
        h = a_deq[tokens.to(a_deq.device)] @ w31.t()  # [n, 2I]
        act = swiglu_ref(h, swiglu_limit)  # up * silu(gate)
        act_q, act_sf = quant_bf16_to_mxfp8(act, 32)
        act_deq = _mxfp8_dequant(act_q, act_sf)
        y = act_deq @ w2.t()  # [n, H]
        scale = token_final_scales[tokens.to(a_deq.device), slots.to(a_deq.device)]
        out.index_add_(0, tokens.to(a_deq.device), y * scale[:, None])
    return out


# Bounds on the fused kernel's error against the float oracle (which requantizes
# the FC1 intermediate like the kernel): over the whole output, and for the
# worst routed row. Measured on GB300 and Rubin over the cases below, every
# tactic and gather variant included: at most 0.29% RMS and 0.51% for the worst
# row. The oracle without one M tile is at least 10% RMS and 92% worst row.
_MXFP8_FUSED_FC12_MAX_RMS_REL = 0.01
_MXFP8_FUSED_FC12_MAX_ROW_REL = 0.02


def _mxfp8_fused_fc12_failed_bounds(
    out: torch.Tensor, out_ref: torch.Tensor
) -> tuple[list[str], str]:
    """The accuracy bounds ``out`` fails against the float oracle ``out_ref``, and
    the measured values.

    Element-wise and cosine agreement alone still pass when a whole M tile's
    routes are lost (1024 tokens, top-k 10), so every routed row is also held to
    a relative error bound, and rows with no local route must stay zero. A
    row's error is relative to its own norm, floored at a tenth of the mean
    routed row norm so near-cancelling rows do not dominate.
    """
    out_f32 = out.float()
    ref_row_norm = out_ref.norm(dim=1)
    routed = ref_row_norm > 0
    row_norm_floor = 0.1 * ref_row_norm[routed].mean()
    match = torch.isclose(out_f32, out_ref, rtol=1e-1, atol=1e-1).sum().item() / out_ref.numel()
    cos = torch.nn.functional.cosine_similarity(out_f32.flatten(), out_ref.flatten(), dim=0).item()
    diff = out_f32 - out_ref
    rms_rel = (diff.norm() / out_ref.norm()).item()
    row_rel = diff[routed].norm(dim=1) / torch.clamp(ref_row_norm[routed], min=row_norm_floor)
    worst_row = row_rel.max().item()
    unrouted_max = diff[~routed].abs().max().item() if (~routed).any() else 0.0
    failed_bounds = [
        name
        for name, ok in (
            ("match", match >= 0.95),
            ("cosine", cos >= 0.99),
            ("rms_rel", rms_rel <= _MXFP8_FUSED_FC12_MAX_RMS_REL),
            ("worst_row_rel", worst_row <= _MXFP8_FUSED_FC12_MAX_ROW_REL),
            ("unrouted_max", unrouted_max == 0.0),
        )
        if not ok
    ]
    return failed_bounds, (
        f"match={match:.4f} cosine={cos:.5f} rms_rel={rms_rel:.4f} "
        f"worst_row_rel={worst_row:.4f} (row {row_rel.argmax().item()} of the routed rows) "
        f"unrouted_max={unrouted_max}"
    )


def _check_mxfp8_fused_fc12_accuracy(out: torch.Tensor, out_ref: torch.Tensor, label: str) -> None:
    """``out`` has no NaN and passes every bound of ``_mxfp8_fused_fc12_failed_bounds``."""
    assert not torch.isnan(out.float()).any(), f"{label}: NaN in the output"
    failed_bounds, metrics = _mxfp8_fused_fc12_failed_bounds(out, out_ref)
    assert not failed_bounds, f"{label}: failed {failed_bounds}: {metrics}"


_MXFP8_FUSED_FC12_CASES = [
    (128, 2, 1, 1024, 512, 16),
    (515, 8, 8, 1024, 512, 64),
    # Qwen3.5-397B expert geometry: hidden 4096, inner 1024, 512 experts,
    # top-k 10; EP4 large batch and EP16 decode-shaped.
    (1024, 10, 4, 4096, 1024, 512),
    (32, 10, 16, 4096, 1024, 512),
]


@requires_mxfp8_fused_fc12()
def test_moe_module_mxfp8_chunked_forward_with_aux_stream():
    """A layer whose ``moe_max_num_tokens`` is below the batch gets an aux
    stream for chunk overlap. The persistent MXFP8 fused FC12 grid needs all
    its CTAs resident, so the scheduler must run the chunks one after another
    on the main stream; the chunked forward then finishes and matches an
    unchunked one."""
    from _torch.moe.quantize_utils import get_test_quant_params
    from transformers.configuration_utils import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod
    from tensorrt_llm._torch.moe.fused_moe.create_moe import create_moe
    from tensorrt_llm._utils import mpi_rank
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.models.modeling_utils import QuantAlgo

    num_tokens, chunk_tokens, top_k = 1024, 256, 8
    hidden_size, intermediate_size, num_experts = 2048, 1536, 64
    dtype = torch.bfloat16

    mapping = Mapping()
    mapping.rank = mpi_rank()

    with torch.device(f"cuda:{mapping.rank}"):
        torch.manual_seed(0)
        torch.cuda.manual_seed(0)

        routing_method = RenormalizeMoeRoutingMethod(top_k=top_k)
        input_tensor = torch.randn((num_tokens, hidden_size), dtype=dtype, device="cuda")
        router_logits = torch.randn((num_tokens, num_experts), dtype=dtype, device="cuda")

        quantize_util_cls, quant_config, quant_kwargs = get_test_quant_params(
            QuantAlgo.MXFP8, input_tensor, "CUTEDSL"
        )
        quantize_util = quantize_util_cls(
            num_experts=num_experts,
            dtype=dtype,
            intermediate_size=intermediate_size,
            hidden_size=hidden_size,
            quant_config=quant_config,
        )
        weights = quantize_util.create_weights(**quant_kwargs)

        pretrained_config = PretrainedConfig()
        pretrained_config.num_experts = num_experts
        pretrained_config.hidden_size = hidden_size
        pretrained_config.intermediate_size = intermediate_size
        pretrained_config.torch_dtype = dtype

        def create_module(moe_max_num_tokens: int):
            model_config = ModelConfig(
                pretrained_config=pretrained_config,
                quant_config=quant_config,
                mapping=mapping,
                moe_backend="CUTEDSL",
                max_num_tokens=num_tokens,
                moe_max_num_tokens=moe_max_num_tokens,
            )
            moe = create_moe(
                routing_method=routing_method,
                num_experts=num_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                dtype=dtype,
                reduce_results=True,
                model_config=model_config,
                allow_backend_degradation=False,
            )
            assert type(moe.backend).__name__ == "TrtllmCutedslFusedFc12Mxfp8Impl"
            moe.create_weights()
            moe.load_weights([weights])
            moe.post_load_weights()
            moe.cuda()
            return moe

        full_moe = create_module(num_tokens)
        chunked_moe = create_module(chunk_tokens)
        assert full_moe.aux_stream is None
        assert chunked_moe.aux_stream is not None

        with torch.inference_mode():
            full_output = full_moe.forward(input_tensor, router_logits)
            chunked_output = chunked_moe.forward(input_tensor, router_logits)
            torch.cuda.synchronize()

        # Each token's routing and MXFP8 input quantization do not depend on
        # the other tokens. The finalize scatter-adds the top-k contributions
        # in no fixed order, so two unchunked runs already differ by about
        # 0.25% RMS (0.45% on the worst row) at outputs of order 1e5; compare
        # relative errors, not elements.
        diff = (chunked_output.float() - full_output.float()).norm(dim=1)
        row_rel = diff / full_output.float().norm(dim=1).clamp_min(1e-6)
        rms_rel = (diff.norm() / full_output.float().norm()).item()
        cos = torch.nn.functional.cosine_similarity(
            chunked_output.float().flatten(), full_output.float().flatten(), dim=0
        ).item()
        assert rms_rel < 1e-2, f"chunked vs unchunked RMS error {rms_rel:.4%}"
        assert row_rel.max().item() < 2e-2, (
            f"worst row error {row_rel.max().item():.4%} at row {row_rel.argmax().item()}"
        )
        assert cos > 0.9999, f"cosine {cos}"


@requires_mxfp8_fused_fc12("cute_dsl_mxfp8_fused_fc12_moe_inplace_rubin")
@pytest.mark.parametrize("swiglu_limit", [float("inf"), 0.5], ids=["nolimit", "limit0.5"])
@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize(
    "num_tokens,top_k,ep_size,hidden_size,interm_size,num_experts", _MXFP8_FUSED_FC12_CASES
)
def test_mxfp8_fused_fc12_moe_rubin(
    num_tokens: int,
    top_k: int,
    ep_size: int,
    hidden_size: int,
    interm_size: int,
    num_experts: int,
    tile_size: int,
    swiglu_limit: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rubin (SM107) fused MXFP8 FC1+FC2 MoE op against a float oracle."""
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import Sm107Mxfp8FusedFc12MoeRunner

    _run_mxfp8_fused_fc12_moe_case(
        torch.ops.trtllm.cute_dsl_mxfp8_fused_fc12_moe_inplace_rubin,
        Sm107Mxfp8FusedFc12MoeRunner,
        num_tokens,
        top_k,
        ep_size,
        hidden_size,
        interm_size,
        num_experts,
        tile_size,
        swiglu_limit,
        monkeypatch,
        is_rubin=True,
        validate_tactics=_validate_rubin_mxfp8_fused_fc12_tactics,
    )


@requires_mxfp8_fused_fc12("cute_dsl_mxfp8_fused_fc12_moe_inplace_blackwell")
@pytest.mark.parametrize("swiglu_limit", [float("inf"), 0.5], ids=["nolimit", "limit0.5"])
@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize(
    "num_tokens,top_k,ep_size,hidden_size,interm_size,num_experts", _MXFP8_FUSED_FC12_CASES
)
def test_mxfp8_fused_fc12_moe_blackwell(
    num_tokens: int,
    top_k: int,
    ep_size: int,
    hidden_size: int,
    interm_size: int,
    num_experts: int,
    tile_size: int,
    swiglu_limit: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blackwell (SM100/SM103) port of the fused MXFP8 FC1+FC2 MoE op against a float oracle.

    Same adapter contract as the Rubin op; the tactic additionally carries the
    weight-streaming, L2-prefetch and sparse-gather policies (every enumerated
    tactic is run on the 16-expert shape).
    """
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import Sm100Mxfp8FusedFc12MoeRunner

    _run_mxfp8_fused_fc12_moe_case(
        torch.ops.trtllm.cute_dsl_mxfp8_fused_fc12_moe_inplace_blackwell,
        Sm100Mxfp8FusedFc12MoeRunner,
        num_tokens,
        top_k,
        ep_size,
        hidden_size,
        interm_size,
        num_experts,
        tile_size,
        swiglu_limit,
        monkeypatch,
        is_rubin=False,
        validate_tactics=_validate_blackwell_mxfp8_fused_fc12_tactics,
    )


# ``runner`` below is an Sm107 or Sm100 MXFP8 fused FC12 runner: both classes
# exist only when their CuTe DSL build imports, so the annotation is ``Any``.
def _check_mxfp8_fused_fc12_tactic_geometry(runner: Any, tactic: tuple) -> None:
    """The geometry both runners share: ``(mma_tiler, mma_inst_shape,
    cluster_shape_mn, scheduler)``, with the M tile equal to the routing tile
    and each field drawn from the runner's candidates."""
    mma_tiler, mma_inst_shape, cluster_shape_mn, scheduler = tactic[:4]
    assert mma_tiler[0] == mma_inst_shape[0] == runner.tile_size, tactic
    assert mma_tiler[1] == mma_inst_shape[1] and mma_tiler[1] in runner.mma_n_candidates, tactic
    assert mma_tiler[2] in runner.mma_tiler_k_candidates, tactic
    assert mma_inst_shape[2] == runner.mma_inst_k, tactic
    assert cluster_shape_mn == (runner.cta_group, 1), tactic
    assert scheduler in runner.scheduler_candidates, tactic
    # The tactic survives the AutoTuner cache's normalization unchanged.
    assert runner._normalize_tactic(tactic) == tactic


def _validate_rubin_mxfp8_fused_fc12_tactics(runner: Any, tactics: list) -> None:
    """Rubin: ``geometry + (stream_weights,)``, both weight cache policies tuned."""
    for tactic in tactics:
        assert len(tactic) == 5, tactic
        _check_mxfp8_fused_fc12_tactic_geometry(runner, tactic)
    assert {t[4] for t in tactics} == set(runner.stream_weights_candidates)


def _validate_blackwell_mxfp8_fused_fc12_tactics(runner: Any, tactics: list) -> None:
    """Blackwell: ``geometry + policy``, the policy tail ``(stream_weights,
    fc1_prefetch_ktiles, fc2_prefetch_ktiles, sparse_gather)`` one of the
    enumerated policies, and every policy tuned."""
    for tactic in tactics:
        assert len(tactic) == 8, tactic
        _check_mxfp8_fused_fc12_tactic_geometry(runner, tactic)
        assert tactic[4:] in runner.policy_candidates, tactic
    assert {t[4:] for t in tactics} == set(runner.policy_candidates)


def _run_mxfp8_fused_fc12_moe_case(
    fused_op: Callable[..., None],
    runner_cls: type,
    num_tokens: int,
    top_k: int,
    ep_size: int,
    hidden_size: int,
    interm_size: int,
    num_experts: int,
    tile_size: int,
    swiglu_limit: float,
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_rubin: bool,
    validate_tactics: Callable[[object, list], None],
) -> None:
    """End-to-end check of a fused MXFP8 FC1+FC2 MoE op against a float oracle.

    Exercises the full adapter contract: linear per-token activation scales,
    swizzled + gate/up-interleaved FC1 weights and scales, swizzled FC2 scales,
    unit alphas / norm const, moe_sort metadata, and the scatter-add finalize
    into a pre-zeroed output. The smallest shape additionally runs every
    tactic the runner enumerates for the routing tile. A finite
    ``swiglu_limit`` (smallest shape only) clamps a large share of the FC1
    gate and up values, which are O(1) here. ``is_rubin`` (set by the SM107
    test) adds the checks that only the Rubin runner supports: forced gather
    variants, CUDA-graph replay and the shared tuner key. ``validate_tactics``
    checks the runner's enumerated tactics against its own tactic layout.
    """
    if swiglu_limit != float("inf") and num_experts != 16:
        pytest.skip("The clamp runs on the smallest shape only")
    torch.manual_seed(0)
    sf_vec_size = 32
    num_local_experts = num_experts // ep_size

    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    token_final_scales, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    token_final_scales = token_final_scales.softmax(dim=-1).to(torch.float32)
    # Ensure at least one route lands on a local expert.
    token_selected_experts[0, 0] = 0

    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        total_num_padded_tokens,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_local_experts,
        tile_tokens_dim=tile_size,
    )

    # Activations: dynamic MXFP8 with LINEAR per-token scales (what the backend
    # produces in quantize_input for this path).
    a = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
    a_q, a_sf = torch.ops.trtllm.mxfp8_quantize(a, False, alignment=128)
    a_sf = a_sf.view(num_tokens, hidden_size // sf_vec_size)
    a_deq = _mxfp8_dequant(a_q, a_sf)

    # Weights: [up(w3); gate(w1)] stacked along N for FC1, plain for FC2. Scale
    # to keep the MoE output O(1) so absolute tolerances are meaningful.
    w31 = torch.randn(
        num_local_experts, 2 * interm_size, hidden_size, dtype=torch.bfloat16, device="cuda"
    ) / (hidden_size**0.5)
    w2 = torch.randn(
        num_local_experts, hidden_size, interm_size, dtype=torch.bfloat16, device="cuda"
    ) / (interm_size**0.5)
    w31_q, w31_sf = _mxfp8_quant_weights(w31)
    w2_q, w2_sf = _mxfp8_quant_weights(w2)

    # Kernel-side layouts: gate/up interleave (granularity 64) of the FC1
    # weight and scales, then the 128x4 block-scale swizzle for both GEMMs.
    w31_kernel = interleave_linear_and_gate(w31_q.view(torch.uint8), group_size=64, dim=1).view(
        torch.float8_e4m3fn
    )
    w31_sf_interleaved = interleave_linear_and_gate(w31_sf, group_size=64, dim=1)
    w31_sf_kernel = swizzle_sf(w31_sf_interleaved, 2 * interm_size, hidden_size, sf_vec_size).view(
        num_local_experts, 2 * interm_size, hidden_size // sf_vec_size
    )
    w2_sf_kernel = swizzle_sf(w2_sf, hidden_size, interm_size, sf_vec_size).view(
        num_local_experts, hidden_size, interm_size // sf_vec_size
    )
    unit_alpha = torch.ones(num_local_experts, dtype=torch.float32, device="cuda")
    unit_norm_const = torch.ones(1, dtype=torch.float32, device="cuda")

    out_ref = _mxfp8_fused_fc12_reference(
        a_deq,
        w31_q,
        w31_sf,
        w2_q,
        w2_sf,
        token_final_scales,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        tile_size,
        top_k,
        swiglu_limit,
    )

    case = f"tile_size={tile_size}, tokens={num_tokens}, top_k={top_k}, ep={ep_size}"

    def check(out: torch.Tensor, label: str) -> None:
        _check_mxfp8_fused_fc12_accuracy(out, out_ref, f"{label} ({case})")

    # Negative control: the oracle with one M tile's routes dropped must fail.
    dropped_mn_limit = tile_idx_to_mn_limit.clone()
    tile_rows = (
        tile_idx_to_mn_limit[: num_non_exiting_tiles.item()].cpu()
        - torch.arange(num_non_exiting_tiles.item()) * tile_size
    )
    dropped_tile = int(tile_rows.argmax())
    dropped_mn_limit[dropped_tile] = dropped_tile * tile_size
    out_dropped = _mxfp8_fused_fc12_reference(
        a_deq,
        w31_q,
        w31_sf,
        w2_q,
        w2_sf,
        token_final_scales,
        tile_idx_to_group_idx,
        dropped_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        tile_size,
        top_k,
        swiglu_limit,
    )
    # Require the row bound itself to trip: the RMS bound alone also catches
    # this tile, so a message match would pass with the row bound removed.
    dropped_failed, dropped_metrics = _mxfp8_fused_fc12_failed_bounds(
        out_dropped.to(torch.bfloat16), out_ref
    )
    assert "worst_row_rel" in dropped_failed, (
        f"oracle without tile {dropped_tile} ({case}): the worst-row bound did not "
        f"fail (failed {dropped_failed}): {dropped_metrics}"
    )

    # The FC1 intermediate and its scales are scratch the kernel must write
    # before FC2 reads them: start every launch from NaN (E4M3 0x7F, UE8M0
    # 0xFF) instead of the previous launch's rows the caching allocator hands
    # back, so a read of an unwritten byte shows up as NaN in the output.
    # monkeypatch.setattr raises if the runner loses ``new_fc1_scratch``.
    poisoned_launches = []
    new_fc1_scratch = runner_cls.new_fc1_scratch

    def new_poisoned_fc1_scratch(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
        fc1_c, fc1_sfc = new_fc1_scratch(*args)
        poisoned_launches.append(fc1_c.shape)
        fc1_c.view(torch.uint8).fill_(0x7F)
        fc1_sfc.view(torch.uint8).fill_(0xFF)
        return fc1_c, fc1_sfc

    monkeypatch.setattr(runner_cls, "new_fc1_scratch", new_poisoned_fc1_scratch)

    common_kwargs = dict(
        input=a_q,
        fc1_weight=w31_kernel,
        input_scale=a_sf,
        fc1_weight_scale=w31_sf_kernel,
        fc1_alpha=unit_alpha,
        tile_idx_to_group_idx=tile_idx_to_group_idx,
        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
        num_non_exiting_tiles=num_non_exiting_tiles,
        fc1_norm_const=unit_norm_const,
        fc2_weight=w2_q,
        fc2_weight_scale=w2_sf_kernel,
        fc2_alpha=unit_alpha,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        # A negative limit disables the clamp.
        swiglu_limit=swiglu_limit if swiglu_limit != float("inf") else -1.0,
    )

    # 1. Public op with the default tactic; the output must be pre-zeroed.
    output = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        fused_op(output=output, **common_kwargs)
    torch.cuda.synchronize()
    check(output, "default tactic")
    assert poisoned_launches, "the op never allocated its FC1 scratch through new_fc1_scratch"

    # 1b. zero_output=True: the op clears the output itself (inside its
    #     workspace reset launch on SM107, with a separate memset on
    #     SM100/SM103), so a garbage-filled buffer must give the same result.
    output_dirty = torch.full(
        (num_tokens, hidden_size), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    with torch.inference_mode():
        fused_op(output=output_dirty, zero_output=True, **common_kwargs)
    torch.cuda.synchronize()
    assert not torch.isnan(output_dirty).any(), "zero_output left rows uncleared"
    check(output_dirty, "default tactic, zero_output=True")
    # The finalize's atomic scatter-add order differs between runs, so allow
    # bf16 rounding noise between the two launches.
    torch.testing.assert_close(output_dirty.float(), output.float(), rtol=2e-2, atol=2e-2)

    # Raw BF16 input: the op quantizes it (inside the workspace reset on
    # SM107, with a separate mxfp8_quantize launch on SM100/SM103). A
    # poisoned scale placeholder must stay unread and unmodified by the op.
    input_scale = torch.full_like(a_sf, 255)
    raw_kwargs = dict(common_kwargs, input=a, input_scale=input_scale)
    raw_output = torch.empty_like(output)
    with torch.inference_mode():
        fused_op(output=raw_output, zero_output=True, **raw_kwargs)
    torch.cuda.synchronize()
    check(raw_output, "raw BF16 input, zero_output=True")
    assert (input_scale == 255).all()
    torch.testing.assert_close(raw_output.float(), output.float(), rtol=2e-2, atol=2e-2)

    # Raw input without zero_output, as after a dispatch with ep > top_k: the
    # caller clears the output, and the op only quantizes the input.
    raw_output_prezeroed = torch.zeros_like(output)
    with torch.inference_mode():
        fused_op(output=raw_output_prezeroed, zero_output=False, **raw_kwargs)
    torch.cuda.synchronize()
    check(raw_output_prezeroed, "raw BF16 input, zero_output=False")
    assert (input_scale == 255).all()
    torch.testing.assert_close(raw_output_prezeroed.float(), output.float(), rtol=2e-2, atol=2e-2)

    # The Blackwell tactic carries its gather variant; the Rubin runner picks
    # it at the tuning bucket's shape.
    if is_rubin and num_experts == 16 and swiglu_limit == float("inf"):
        # 1c. Each FC1 A gather variant. The bucket rule picks the sparse
        #     gather for every shape here, so force each variant once and check
        #     that it is the one compiled.
        for sparse_gather in (False, True):
            chosen = []

            def use_sparse_gather(self, num_rows: int, padded_routes: int, v=sparse_gather) -> bool:
                chosen.append(v)
                return v

            forced_output = torch.zeros_like(output)
            with monkeypatch.context() as m, torch.inference_mode():
                m.setattr(runner_cls, "_use_sparse_gather", use_sparse_gather)
                # Start from an empty cache, so the keys afterwards are the
                # kernels this call compiled and ran.
                m.setattr(runner_cls, "kernel_cache", {})
                fused_op(output=forced_output, **common_kwargs)
                compiled = list(runner_cls.kernel_cache)
            torch.cuda.synchronize()
            # Reclaim dropped CuTe DSL modules before later CUDA graph captures.
            gc.collect()
            label = f"forced sparse_gather={sparse_gather}"
            assert chosen == [sparse_gather], label
            # The compile key's ninth element is the gather variant.
            assert len(compiled) == 1 and compiled[0][8] is sparse_gather, (label, compiled)
            check(forced_output, label)
            torch.testing.assert_close(forced_output.float(), output.float(), rtol=2e-2, atol=2e-2)

        # 1d. The whole op (workspace reset + fused GEMM) twice in one CUDA
        #     graph, on one output, replayed back to back with no host sync.
        #     The second reset clears the output while the first GEMM may
        #     still scatter-add into it unless its PDL wait orders them.
        #     Capture with the unpoisoned scratch: the poison fills are
        #     non-PDL kernels between the first GEMM and the second reset,
        #     which would serialize them and hide a missing PDL wait.
        graph_output = torch.full_like(output, float("nan"))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        try:
            with (
                monkeypatch.context() as m,
                torch.cuda.stream(stream),
                torch.inference_mode(),
            ):
                m.setattr(runner_cls, "new_fc1_scratch", new_fc1_scratch)
                fused_op(output=graph_output, zero_output=True, **raw_kwargs)
                with defer_capture_gc(), torch.cuda.graph(graph, stream=stream):
                    assert not gc.isenabled()
                    for _ in range(2):
                        fused_op(output=graph_output, zero_output=True, **raw_kwargs)
            torch.cuda.current_stream().wait_stream(stream)
            graph_output.fill_(float("nan"))
            for _ in range(8):
                graph.replay()
            torch.cuda.synchronize()
        finally:
            graph.reset()
        assert not torch.isnan(graph_output).any(), "graph replay left rows uncleared"
        check(graph_output, "graph replay, raw BF16 input")
        torch.testing.assert_close(graph_output.float(), output.float(), rtol=2e-2, atol=2e-2)
        assert (input_scale == 255).all()

        # 1e. One tuner key for both input dtypes: tuning with E4M3 input
        #     (a warmup whose input is too large for the fused quantization)
        #     also tunes the decode-sized lookups with raw BF16 input.
        tuner = AutoTuner.get()
        with torch.inference_mode(), autotune():
            fused_op(output=torch.zeros_like(output), zero_output=True, **common_kwargs)
        decode_sort = torch.ops.trtllm.moe_sort(
            token_selected_experts=token_selected_experts[:1],
            token_final_scales=token_final_scales[:1],
            num_experts=num_experts,
            top_k=top_k,
            local_expert_offset=0,
            local_num_experts=num_local_experts,
            tile_tokens_dim=tile_size,
        )
        decode_inputs = [
            a[:1],
            w31_kernel,
            a_sf[:1],
            w31_sf_kernel,
            unit_alpha,
            decode_sort[0],
            decode_sort[1],
            decode_sort[3],
            decode_sort[5],
            unit_norm_const,
            w2_q,
            w2_sf_kernel,
            unit_alpha,
            output[:1],
            token_final_scales[:1],
        ]
        decode_runner = runner_cls(
            num_experts, top_k, num_local_experts, 0, tile_size, zero_output=True
        )
        hit, *_ = tuner.profiling_cache.search_cache(
            "trtllm::cute_dsl_mxfp8_fused_fc12_moe_inplace_rubin",
            [decode_runner],
            tuple(t.shape for t in decode_inputs),
            decode_runner.get_tuning_config(),
        )
        assert hit, "a raw BF16 decode lookup missed the tuning done with E4M3 input"

    # 2. Every tactic the runner enumerates (the 16-expert shape only: each
    #    distinct geometry and top_k is a DSL compile).
    if num_experts != 16 or swiglu_limit != float("inf"):
        return
    runner = runner_cls(
        num_experts, top_k, num_local_experts, 0, tile_size, swiglu_limit=swiglu_limit
    )
    inputs = [
        a_q,
        w31_kernel,
        a_sf,
        w31_sf_kernel,
        unit_alpha,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        unit_norm_const,
        w2_q,
        w2_sf_kernel,
        unit_alpha,
        output,
        token_final_scales,
    ]
    tactics = runner.get_valid_tactics(inputs, OptimizationProfile())
    assert len(tactics) > 0, f"No valid tactics for tile_size={tile_size}"
    validate_tactics(runner, tactics)
    failed_tactics = []
    for tactic in tactics:
        # Rubin: (mma_tiler, mma_inst, cluster, scheduler, stream_weights);
        # Blackwell: (mma_tiler, mma_inst, cluster, scheduler, stream_weights,
        # fc1_prefetch, fc2_prefetch, sparse_gather).
        label = "tactic=" + " ".join(str(v) for v in tactic)
        output.zero_()
        with torch.inference_mode():
            runner.forward(inputs, tactic=tactic)
        torch.cuda.synchronize()
        try:
            check(output, label)
        except AssertionError as e:  # collect every failing geometry
            failed_tactics.append(str(e))
    assert not failed_tactics, (
        f"tile_size={tile_size}: {len(failed_tactics)}/{len(tactics)} tactics failed:\n  "
        + "\n  ".join(failed_tactics)
    )


@pytest.mark.cpu_only
@pytest.mark.skipif(
    not IS_CUTLASS_DSL_MXFP8_FUSED_FC12_RUBIN_AVAILABLE,
    reason="Needs a CuTe DSL build that supports the Rubin MXFP8 fused FC12 kernel",
)
def test_mxfp8_fused_fc12_tactic_roundtrips_through_autotuner_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tactics must survive the AutoTuner's JSON/repr round trip.

    Host-only: the runner checks the SM version only at construction.
    """
    import ast
    import json

    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import Sm107Mxfp8FusedFc12MoeRunner

    monkeypatch.setattr(cute_dsl_custom_ops, "get_sm_version", lambda: 107)
    runner = Sm107Mxfp8FusedFc12MoeRunner(64, 8, 8, 0, 128)
    tactic = runner._default_tactic()
    assert tactic == ((128, 128, 128), (128, 128, 64), (1, 1), "l2_atomic", False)
    assert ast.literal_eval(repr(tactic)) == tactic
    assert runner._normalize_tactic(json.loads(json.dumps(tactic))) == tactic
    runner_2cta = Sm107Mxfp8FusedFc12MoeRunner(64, 8, 8, 0, 256)
    assert runner_2cta._default_tactic() == (
        (256, 128, 128),
        (256, 128, 64),
        (2, 1),
        "l2_atomic",
        False,
    )
    streamed = ((128, 256, 256), (128, 256, 64), (1, 1), "static", True)
    assert runner._normalize_tactic(json.loads(json.dumps(streamed))) == streamed
    # A tactic of another length is rejected, not padded.
    for wrong in (streamed[:4], streamed + (False,)):
        with pytest.raises(ValueError, match="needs 5 elements"):
            runner._normalize_tactic(ast.literal_eval(repr(wrong)))


@pytest.mark.cpu_only
@pytest.mark.skipif(
    not IS_CUTLASS_DSL_MXFP8_FUSED_FC12_BLACKWELL_AVAILABLE,
    reason="Needs a CuTe DSL build that supports the Blackwell MXFP8 fused FC12 kernel",
)
@pytest.mark.parametrize("sm", [100, 103])
def test_blackwell_mxfp8_fused_fc12_tactic_roundtrips_through_autotuner_cache(
    monkeypatch: pytest.MonkeyPatch, sm: int
) -> None:
    """Blackwell tactics, policy tail included, survive the AutoTuner's JSON/repr
    round trip.

    Host-only: the runner checks the SM version only at construction.
    """
    import ast
    import json

    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import Sm100Mxfp8FusedFc12MoeRunner

    monkeypatch.setattr(cute_dsl_custom_ops, "get_sm_version", lambda: sm)
    runner = Sm100Mxfp8FusedFc12MoeRunner(64, 8, 8, 0, 128)
    runner_2cta = Sm100Mxfp8FusedFc12MoeRunner(64, 8, 8, 0, 256)
    assert runner._default_tactic() == (
        (128, 128, 128),
        (128, 128, 64),
        (1, 1),
        "l2_atomic",
        True,
        2,
        2,
        True,
    )
    assert runner_2cta._default_tactic()[:3] == ((256, 128, 128), (256, 128, 64), (2, 1))
    # Every enumerated policy, on both MMA N tiles and both schedulers.
    for r in (runner, runner_2cta):
        m = r.tile_size
        for mma_n, scheduler, policy in itertools.product(
            r.mma_n_candidates, r.scheduler_candidates, r.policy_candidates
        ):
            tactic = ((m, mma_n, 128), (m, mma_n, 64), (r.cta_group, 1), scheduler, *policy)
            assert ast.literal_eval(repr(tactic)) == tactic
            assert r._normalize_tactic(json.loads(json.dumps(tactic))) == tactic
            _check_mxfp8_fused_fc12_tactic_geometry(r, tactic)
    # A tactic of another length, a Rubin one included, is rejected, not padded.
    tactic = runner._default_tactic()
    for wrong in (tactic[:5], tactic[:7], tactic + (False,)):
        with pytest.raises(ValueError, match="needs 8 elements"):
            runner._normalize_tactic(ast.literal_eval(repr(wrong)))
    # The runner refuses an SM outside its kernel's.
    monkeypatch.setattr(cute_dsl_custom_ops, "get_sm_version", lambda: 107)
    with pytest.raises(ValueError, match="data-center Blackwell"):
        Sm100Mxfp8FusedFc12MoeRunner(64, 8, 8, 0, 128)


@pytest.mark.cpu_only
@pytest.mark.skipif(
    not IS_CUTLASS_DSL_MXFP8_FUSED_FC12_RUBIN_AVAILABLE,
    reason="Needs a CuTe DSL build that supports the Rubin MXFP8 fused FC12 kernel",
)
def test_mxfp8_fused_fc12_sparse_gather_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gather variant follows the tuning bucket, scaled by the rank's expert share.

    Qwen3.5-397B geometry: 512 experts, top-k 10, tile 128. ``padded_routes``
    is the ``permuted_idx_to_expanded_idx`` length moe_sort allocates for
    ``num_rows`` tokens, so the per-expert threshold (about 6.5K tokens) is the
    same at every EP size. Host-only: the runner checks the SM version only at
    construction.
    """
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import Sm107Mxfp8FusedFc12MoeRunner

    monkeypatch.setattr(cute_dsl_custom_ops, "get_sm_version", lambda: 107)

    def sparse(num_local_experts: int, num_rows: int) -> bool:
        runner = Sm107Mxfp8FusedFc12MoeRunner(512, 10, num_local_experts, 0, 128)
        helper = GroupedGemmInputsHelper(512, 10, num_local_experts, 0, 128)
        return runner._use_sparse_gather(
            num_rows=num_rows, padded_routes=helper.get_max_num_permuted_tokens(num_rows)
        )

    # Decode: a handful of routes per local expert -> sparse.
    assert sparse(32, 32)  # EP16
    assert sparse(512, 1)  # EP1, fewer routes than local experts
    # EP16, 2048 tokens: ~1280 local routes against 32 x 127 padding rows.
    assert sparse(32, 2048)
    # Below and above the threshold, at EP1 and EP4 alike.
    assert sparse(512, 4096) and not sparse(512, 8192)
    assert sparse(128, 4096) and not sparse(128, 8192)
    # EP4 / EP8 prefill: routes dominate the padding -> static.
    assert not sparse(128, 16384)
    assert not sparse(64, 8192)
    # The estimate never drops below one route per arriving row (alltoall).
    assert sparse(1, 4)
    assert not sparse(1, 100)

    # The op decides the variant at the tuning bucket's shape, so every row
    # count of a bucket runs the kernel tuning and priming compiled for it.
    # At EP4 the threshold lies between 4096 and 8192 tokens: 7000 tokens
    # share the 4096-token bucket and its sparse gather.
    for num_local_experts in (512, 128, 32):
        runner = Sm107Mxfp8FusedFc12MoeRunner(512, 10, num_local_experts, 0, 128)
        helper = GroupedGemmInputsHelper(512, 10, num_local_experts, 0, 128)
        for num_rows in range(1, 20000, 97):
            padded_routes = helper.get_max_num_permuted_tokens(num_rows)
            bucket = helper.map_to_tuning_buckets(padded_routes)
            assert runner._sparse_gather_for_bucket(
                padded_routes
            ) is runner._sparse_gather_for_bucket(bucket), (num_local_experts, num_rows)
    runner = Sm107Mxfp8FusedFc12MoeRunner(512, 10, 128, 0, 128)
    helper = GroupedGemmInputsHelper(512, 10, 128, 0, 128)
    assert not sparse(128, 7000)
    assert runner._sparse_gather_for_bucket(helper.get_max_num_permuted_tokens(7000))


@pytest.mark.skipif(
    not IS_CUTLASS_DSL_MXFP8_FUSED_FC12_RUBIN_AVAILABLE,
    reason="MXFP8 fused FC12 MoE requires a CuTe DSL build that supports the fused FC12 kernel",
)
def test_rubin_mxfp8_fused_fc12_locality_domain_composite_fake_signature():
    try:
        from torch._subclasses.fake_tensor import FakeTensorMode
    except ImportError:
        pytest.skip("FakeTensorMode is not available")

    op = _get_registered_rubin_moe_op("cute_dsl_mxfp8_fused_fc12_moe_locality_domain_inplace_rubin")
    with FakeTensorMode():
        tensors = _make_fake_rubin_moe_tensors(quantized=True)
        kwargs = dict(
            fc1_weight_0=tensors.fc1_weight,
            fc1_weight_1=tensors.fc1_weight,
            input_scale=tensors.input_scale,
            fc1_weight_scale_0=tensors.fc1_weight_scale,
            fc1_weight_scale_1=tensors.fc1_weight_scale,
            fc1_alpha=tensors.alpha,
            tile_idx_to_group_idx=tensors.tile_idx_to_group_idx,
            tile_idx_to_mn_limit=tensors.tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx=tensors.permuted_idx_to_expanded_idx,
            num_non_exiting_tiles=tensors.num_non_exiting_tiles,
            fc1_norm_const=tensors.global_sf,
            fc2_weight_0=tensors.fc2_weight,
            fc2_weight_1=tensors.fc2_weight,
            fc2_weight_scale_0=tensors.fc2_weight_scale,
            fc2_weight_scale_1=tensors.fc2_weight_scale,
            fc2_alpha=tensors.alpha,
            output=tensors.output,
            token_final_scales=tensors.token_final_scales,
            num_experts=1,
            top_k=1,
            num_local_experts=1,
            local_expert_offset=0,
            tile_size=128,
        )
        assert op(input=tensors.input, **kwargs) is None
        # Raw BF16 input, which the parent reset quantizes, with the output
        # cleared inside the op.
        raw_input = torch.empty(tensors.input.shape, dtype=torch.bfloat16, device="cuda")
        assert op(input=raw_input, zero_output=True, **kwargs) is None


@pytest.mark.skipif(
    not IS_CUTLASS_DSL_MXFP8_FUSED_FC12_RUBIN_AVAILABLE,
    reason="MXFP8 fused FC12 MoE requires a CuTe DSL build that supports the fused FC12 kernel",
)
def test_rubin_mxfp8_fused_fc12_locality_domain_composite_owns_concurrent_tuning(monkeypatch):
    """The composite tunes one skip-reset runner concurrently, registers the parent-reset prologue
    and launches the runner directly with shard-specific weights and the per-call workspace the
    parent reset cleared for each shard."""
    composite_op = getattr(
        cute_dsl_custom_ops, "cute_dsl_mxfp8_fused_fc12_moe_locality_domain_inplace_rubin", None
    )
    if composite_op is None:
        pytest.skip("internal CuteDSL Rubin MoE composite op is not registered")

    runner_instances = []
    tune_calls = []
    leaf_calls = []
    reset_calls = []
    workspaces = [object(), object()]
    chosen_tactic = ((128, 128, 128), (128, 128, 64), (1, 1), "l2_atomic", True)

    class FakeOpRunner:
        def __init__(self, *args, **kwargs):
            self.init_call = (args, kwargs)
            runner_instances.append(self)

        def get_tuning_config(self):
            return "tuning-config"

        @staticmethod
        def launch_locality_domain_parent_reset(inputs, zero_output):
            reset_calls.append((list(inputs), zero_output))
            return workspaces, None

        def __call__(self, inputs, *, tactic, sync_workspace=None):
            leaf_calls.append((list(inputs), tactic, sync_workspace))

    class FakeRuntime:
        def __init__(self, num_partitions: int):
            self.num_partitions = num_partitions

    class FakeConcurrentRunner:
        def __init__(self, launch_partition, prologue_fn):
            self.launch_partition = launch_partition
            self.prologue_fn = prologue_fn

        def __call__(self, inputs, *, tactic):
            # As LocalityDomainConcurrentTunableRunner: the prologue runs on the
            # parent stream before the partitions launch.
            self.prologue_fn(inputs, tactic)
            for partition_id in range(2):
                self.launch_partition(partition_id, inputs, tactic)

    def fake_tune(
        op_name, op_runner, runtime, num_partitions, launch_partition, inputs, cfg, prologue_fn
    ):
        tune_calls.append((op_name, op_runner, runtime, num_partitions, inputs, cfg, prologue_fn))
        return FakeConcurrentRunner(launch_partition, prologue_fn), chosen_tactic

    monkeypatch.setattr(cute_dsl_custom_ops, "Sm107Mxfp8FusedFc12MoeRunner", FakeOpRunner)
    monkeypatch.setattr(cute_dsl_custom_ops, "LocalityDomainRuntime", FakeRuntime)
    monkeypatch.setattr(cute_dsl_custom_ops, "tune_locality_domain_concurrent", fake_tune)

    def shard(shape, dtype=torch.float8_e4m3fn):
        return torch.empty(shape, dtype=dtype, device="cuda")

    fc1_w = [shard((2, 512, 1024)) for _ in range(2)]
    fc1_s = [shard((2, 512, 32), torch.uint8) for _ in range(2)]
    fc2_w = [shard((2, 1024, 256)) for _ in range(2)]
    fc2_s = [shard((2, 1024, 8), torch.uint8) for _ in range(2)]
    output = torch.zeros(4, 1024, dtype=torch.bfloat16, device="cuda")
    meta = torch.empty(1, dtype=torch.int32, device="cuda")
    composite_op(
        input=shard((4, 1024)),
        fc1_weight_0=fc1_w[0],
        fc1_weight_1=fc1_w[1],
        input_scale=shard((4, 32), torch.uint8),
        fc1_weight_scale_0=fc1_s[0],
        fc1_weight_scale_1=fc1_s[1],
        fc1_alpha=torch.ones(2, device="cuda"),
        tile_idx_to_group_idx=meta,
        tile_idx_to_mn_limit=meta,
        permuted_idx_to_expanded_idx=torch.empty(128, dtype=torch.int32, device="cuda"),
        num_non_exiting_tiles=meta,
        fc1_norm_const=torch.ones(1, device="cuda"),
        fc2_weight_0=fc2_w[0],
        fc2_weight_1=fc2_w[1],
        fc2_weight_scale_0=fc2_s[0],
        fc2_weight_scale_1=fc2_s[1],
        fc2_alpha=torch.ones(2, device="cuda"),
        output=output,
        token_final_scales=torch.ones(4, 2, device="cuda"),
        num_experts=16,
        top_k=2,
        num_local_experts=2,
        local_expert_offset=0,
        tile_size=128,
    )

    assert len(runner_instances) == 1
    args, kwargs = runner_instances[0].init_call
    assert args == (16, 2, 2, 0, 128)
    # The parent reset owns output clearing and the workspaces of both shards.
    assert kwargs["zero_output"] is False
    assert kwargs["skip_reset"] is True
    assert len(tune_calls) == 1
    op_name, op_runner, runtime, num_partitions, inputs, cfg, prologue_fn = tune_calls[0]
    assert op_name.endswith("::locality_domain")
    assert op_runner is runner_instances[0]
    assert runtime.num_partitions == 2 and num_partitions == 2
    assert cfg == "tuning-config"
    assert callable(prologue_fn)
    assert inputs[1] is fc1_w[0] and inputs[10] is fc2_w[0]
    # Both partitions launch the same skip-reset runner directly (no nested
    # custom op, no per-shard tuning) with their own shards, the chosen
    # tactic, the shared output and the already-E4M3 input.
    # One parent reset per call; it allocates both shards' workspaces and each
    # shard launch receives its own.
    assert len(reset_calls) == 1 and reset_calls[0][1] is False
    assert len(leaf_calls) == 2
    for partition_id, (shard_inputs, tactic, sync_workspace) in enumerate(leaf_calls):
        assert sync_workspace is workspaces[partition_id]
        assert tactic == chosen_tactic
        assert shard_inputs[0] is inputs[0] and shard_inputs[2] is inputs[2]
        assert shard_inputs[1] is fc1_w[partition_id]
        assert shard_inputs[3] is fc1_s[partition_id]
        assert shard_inputs[10] is fc2_w[partition_id]
        assert shard_inputs[11] is fc2_s[partition_id]
        assert shard_inputs[13] is output


def _split_mxfp8_fused_fc12_shards(w31_kernel, w31_sf_kernel, w2_q, w2_sf_kernel):
    """Slice kernel-layout MXFP8 weights the way TrtllmCutedslFusedFc12Mxfp8Impl shards them.

    Weights slice directly (FC1 along N, FC2 along K). The swizzled scales are
    unswizzled, sliced like their weights and swizzled again per shard.
    """
    sf_vec = 32
    num_experts, hidden, inner = w2_q.shape
    half = inner // 2
    fc1_n = w31_kernel.size(1)
    w31_sf_linear = unswizzle_sf(w31_sf_kernel, fc1_n, hidden, sf_vec).view(
        num_experts, fc1_n, hidden // sf_vec
    )
    w2_sf_linear = unswizzle_sf(w2_sf_kernel, hidden, inner, sf_vec).view(
        num_experts, hidden, inner // sf_vec
    )
    shards = []
    for pid in range(2):
        n = slice(pid * 2 * half, (pid + 1) * 2 * half)
        k = slice(pid * half, (pid + 1) * half)
        sk = slice(pid * half // sf_vec, (pid + 1) * half // sf_vec)
        shards.append(
            dict(
                fc1_weight=w31_kernel[:, n].contiguous(),
                fc1_weight_scale=swizzle_sf(
                    w31_sf_linear[:, n].contiguous(), 2 * half, hidden, sf_vec
                ).view(num_experts, 2 * half, hidden // sf_vec),
                fc2_weight=w2_q[:, :, k].contiguous(),
                fc2_weight_scale=swizzle_sf(
                    w2_sf_linear[:, :, sk].contiguous(), hidden, half, sf_vec
                ).view(num_experts, hidden, half // sf_vec),
            )
        )
    return shards


@requires_mxfp8_fused_fc12("cute_dsl_mxfp8_fused_fc12_moe_inplace_rubin")
@pytest.mark.parametrize("tile_size", [128, 256])
@pytest.mark.parametrize(
    "num_tokens,top_k,ep_size,hidden_size,interm_size,num_experts",
    [
        (128, 2, 1, 1024, 512, 16),
        # Qwen3.5-397B expert geometry, TEP8-shaped decode.
        (32, 10, 8, 4096, 1024, 512),
        # Far more FC1/FC2 tiles than a partition holds persistent clusters,
        # so every cluster claims later tiles while FC2 waits on FC1.
        (1024, 8, 1, 4096, 1024, 64),
    ],
)
def test_mxfp8_fused_fc12_locality_domain_op_matches_full_gpu(
    num_tokens: int,
    top_k: int,
    ep_size: int,
    hidden_size: int,
    interm_size: int,
    num_experts: int,
    tile_size: int,
) -> None:
    """The inner-channel split across two locality domains reproduces the full-GPU op.

    The shards slice the kernel-layout FC1 weights and scales along N (whole
    gate/up pairs and 128-row scale atoms) and the FC2 weights and scales
    along K, exactly as ``TrtllmCutedslFusedFc12Mxfp8Impl._split_weights_for_locality_domain``
    does, then both accumulate into one pre-zeroed output. FC2's accumulation
    order changes, so the comparison uses the MoE tolerances, not bitwise
    equality. A second split call feeds raw BF16 activations and a dirty
    output with ``zero_output``: the parent reset must quantize once for both
    shards and clear the output, matching the E4M3-input split within the
    split tolerance.
    """
    _skip_if_no_locality_domain()
    torch.manual_seed(0)
    sf_vec_size = 32
    num_local_experts = num_experts // ep_size

    routing_logits = torch.randn(num_tokens, num_experts, device="cuda")
    token_final_scales, token_selected_experts = routing_logits.topk(top_k, dim=-1)
    token_selected_experts = token_selected_experts.to(torch.int32)
    token_final_scales = token_final_scales.softmax(dim=-1).to(torch.float32)
    token_selected_experts[0, 0] = 0
    (
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        _,
        permuted_idx_to_expanded_idx,
        _,
        num_non_exiting_tiles,
    ) = torch.ops.trtllm.moe_sort(
        token_selected_experts=token_selected_experts,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        local_num_experts=num_local_experts,
        tile_tokens_dim=tile_size,
    )

    a = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
    a_q, a_sf = torch.ops.trtllm.mxfp8_quantize(a, False, alignment=128)
    a_sf = a_sf.view(num_tokens, hidden_size // sf_vec_size)
    a_deq = _mxfp8_dequant(a_q, a_sf)
    w31 = torch.randn(
        num_local_experts, 2 * interm_size, hidden_size, dtype=torch.bfloat16, device="cuda"
    ) / (hidden_size**0.5)
    w2 = torch.randn(
        num_local_experts, hidden_size, interm_size, dtype=torch.bfloat16, device="cuda"
    ) / (interm_size**0.5)
    w31_q, w31_sf = _mxfp8_quant_weights(w31)
    w2_q, w2_sf = _mxfp8_quant_weights(w2)
    w31_kernel = interleave_linear_and_gate(w31_q.view(torch.uint8), group_size=64, dim=1).view(
        torch.float8_e4m3fn
    )
    w31_sf_kernel = swizzle_sf(
        interleave_linear_and_gate(w31_sf, group_size=64, dim=1),
        2 * interm_size,
        hidden_size,
        sf_vec_size,
    ).view(num_local_experts, 2 * interm_size, hidden_size // sf_vec_size)
    w2_sf_kernel = swizzle_sf(w2_sf, hidden_size, interm_size, sf_vec_size).view(
        num_local_experts, hidden_size, interm_size // sf_vec_size
    )
    unit_alpha = torch.ones(num_local_experts, dtype=torch.float32, device="cuda")
    unit_norm_const = torch.ones(1, dtype=torch.float32, device="cuda")
    out_ref = _mxfp8_fused_fc12_reference(
        a_deq,
        w31_q,
        w31_sf,
        w2_q,
        w2_sf,
        token_final_scales,
        tile_idx_to_group_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        tile_size,
        top_k,
        float("inf"),
    )
    common = dict(
        input=a_q,
        input_scale=a_sf,
        fc1_alpha=unit_alpha,
        tile_idx_to_group_idx=tile_idx_to_group_idx,
        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
        num_non_exiting_tiles=num_non_exiting_tiles,
        fc1_norm_const=unit_norm_const,
        fc2_alpha=unit_alpha,
        token_final_scales=token_final_scales,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_local_experts,
        local_expert_offset=0,
        tile_size=tile_size,
        swiglu_limit=-1.0,
    )

    full = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        torch.ops.trtllm.cute_dsl_mxfp8_fused_fc12_moe_inplace_rubin(
            fc1_weight=w31_kernel,
            fc1_weight_scale=w31_sf_kernel,
            fc2_weight=w2_q,
            fc2_weight_scale=w2_sf_kernel,
            output=full,
            **common,
        )
    torch.cuda.synchronize()

    shards = _split_mxfp8_fused_fc12_shards(w31_kernel, w31_sf_kernel, w2_q, w2_sf_kernel)
    # Weight shards are exact slices of the kernel-layout tensors; the FC1
    # scale shards are the swizzle of the row halves, i.e. byte halves of the
    # swizzled tensor (whole 128-row atoms).
    assert torch.equal(
        torch.cat([s["fc1_weight"] for s in shards], dim=1).view(torch.uint8),
        w31_kernel.view(torch.uint8),
    )
    assert torch.equal(torch.cat([s["fc1_weight_scale"] for s in shards], dim=1), w31_sf_kernel)
    split = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda")
    AutoTuner.get().clear_cache()
    with torch.inference_mode():
        torch.ops.trtllm.cute_dsl_mxfp8_fused_fc12_moe_locality_domain_inplace_rubin(
            fc1_weight_0=shards[0]["fc1_weight"],
            fc1_weight_1=shards[1]["fc1_weight"],
            fc1_weight_scale_0=shards[0]["fc1_weight_scale"],
            fc1_weight_scale_1=shards[1]["fc1_weight_scale"],
            fc2_weight_0=shards[0]["fc2_weight"],
            fc2_weight_1=shards[1]["fc2_weight"],
            fc2_weight_scale_0=shards[0]["fc2_weight_scale"],
            fc2_weight_scale_1=shards[1]["fc2_weight_scale"],
            output=split,
            **common,
        )
    torch.cuda.synchronize()
    # Raw BF16 input and a dirty output: the parent reset quantizes (matching
    # mxfp8_quantize byte for byte, so the shard GEMMs see identical operands)
    # and clears the output before both shards accumulate into it.
    # The two shards scatter-add concurrently with BF16 atomics, so even two
    # E4M3 runs differ in accumulation order; compare within the split
    # tolerance (an uncleared output would carry the 3.0 fill and fail it).
    split_raw = torch.full((num_tokens, hidden_size), 3.0, dtype=torch.bfloat16, device="cuda")
    raw_common = dict(common, input=a, input_scale=torch.empty_like(a_sf))
    with torch.inference_mode():
        torch.ops.trtllm.cute_dsl_mxfp8_fused_fc12_moe_locality_domain_inplace_rubin(
            fc1_weight_0=shards[0]["fc1_weight"],
            fc1_weight_1=shards[1]["fc1_weight"],
            fc1_weight_scale_0=shards[0]["fc1_weight_scale"],
            fc1_weight_scale_1=shards[1]["fc1_weight_scale"],
            fc2_weight_0=shards[0]["fc2_weight"],
            fc2_weight_1=shards[1]["fc2_weight"],
            fc2_weight_scale_0=shards[0]["fc2_weight_scale"],
            fc2_weight_scale_1=shards[1]["fc2_weight_scale"],
            output=split_raw,
            zero_output=True,
            **raw_common,
        )
    torch.cuda.synchronize()

    # All three are held to the oracle bounds, so a tile every launch loses
    # fails, and so does a raw-input row the parent reset quantizes or clears
    # wrongly (the pairwise comparisons below only need agreement within 2e-2).
    for out, label in (
        (full, "full GPU"),
        (split, "locality domain split"),
        (split_raw, "locality domain split, raw input"),
    ):
        _check_mxfp8_fused_fc12_accuracy(out, out_ref, f"{label} (tile_size={tile_size})")
    torch.testing.assert_close(split.float(), full.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(split_raw.float(), split.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(split_raw.float(), full.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.cpu_only
def test_mxfp8_moe_tuning_buckets_cover_decode_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    """The MXFP8 MoE tuning buckets must not depend on the warmup forward's token count.

    The engine's autotuner warmup runs one forward at whatever token count the
    KV cache allows. With ``tune_max_num_tokens`` the module anchors its
    power-of-two token buckets to the saturation token count, so decode shapes
    (a few tokens per DP rank) are profiled regardless of that warmup shape.
    Profile generation only reads tensor shapes, so this runs on CPU tensors,
    with a tuner of its own: the profiling cache reads the device name and
    capability at construction, which a GPU-less node cannot answer.
    """
    from tensorrt_llm._torch.moe.fused_moe.cutedsl.runners import CuteDslFusedMoEMxfp8Runner

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "cpu")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (0, 0))
    tuner = AutoTuner()

    num_experts, top_k, hidden = 128, 10, 4096
    warmup_tokens = 3  # an odd shape: last_positive_power_of_2(3) == 2

    def profiled_token_counts(tune_max_num_tokens: int) -> set:
        runner = CuteDslFusedMoEMxfp8Runner(
            forward_impl=None,
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_experts,
            local_expert_offset=0,
            tune_max_num_tokens=tune_max_num_tokens,
        )
        inputs = [
            torch.empty(warmup_tokens, hidden, dtype=torch.float8_e4m3fn),
            torch.empty(warmup_tokens, top_k, dtype=torch.int32),
            torch.empty(warmup_tokens, top_k, dtype=torch.float32),
            torch.empty(warmup_tokens, hidden // 32, dtype=torch.uint8),
            torch.empty(warmup_tokens, hidden, dtype=torch.bfloat16),
        ]
        profiles = tuner._optimization_profiles(runner.get_tuning_config(), inputs)
        return {p.get_opt_shapes()[0][0] for p in profiles}

    anchored = profiled_token_counts(tune_max_num_tokens=8192)
    assert {1, 2, 4, 8, 32, 128, 1024, 8192} <= anchored, anchored


_MXFP8_FUSED_FC12_OP_NAMES = (
    "cute_dsl_mxfp8_fused_fc12_moe_inplace_rubin",
    "cute_dsl_mxfp8_fused_fc12_moe_inplace_blackwell",
    "cute_dsl_mxfp8_fused_fc12_moe_locality_domain_inplace_rubin",
)


def _stub_fallback_tuner(
    monkeypatch: pytest.MonkeyPatch,
    choose_one: Optional[Callable[..., tuple]] = None,
) -> None:
    """Make ``AutoTuner.get()`` a tuner of its own whose ``choose_one`` returns
    the fallback tactic (or runs ``choose_one``). The profiling cache reads the
    device name and capability at construction, which a GPU-less node cannot
    answer."""
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "cpu")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (0, 0))
    tuner = AutoTuner()
    monkeypatch.setattr(
        tuner,
        "choose_one",
        choose_one or (lambda key, runners, config, inputs: (runners[0], -1)),
    )
    monkeypatch.setattr(AutoTuner, "get", classmethod(lambda cls: tuner))


def _mxfp8_host_leaf(
    monkeypatch: pytest.MonkeyPatch, sm: int, hidden: int = 512, moe_ep_size: int = 1
) -> tuple[TrtllmCutedslFusedFc12Mxfp8Impl, list]:
    """A host-only MXFP8 fused FC12 leaf on ``sm``, built without ``__init__``,
    and the list every fused FC12 op launch appends ``(op_name, kwargs)`` to.

    ``moe_sort`` and the fused FC12 ops are stubbed; the weights are empty and
    the locality-domain shards are set but unused unless a test calls the
    split path.
    """
    impl = TrtllmCutedslFusedFc12Mxfp8Impl
    leaf = impl.__new__(impl)
    torch.nn.Module.__init__(leaf)
    leaf.hidden_size = hidden
    leaf.num_slots = 4
    leaf.expert_size_per_partition = 4
    leaf.slot_start = 0
    leaf.tune_max_num_tokens = 64
    leaf.mapping = SimpleNamespace(moe_ep_size=moe_ep_size)
    leaf.quant_method = SimpleNamespace(
        BLOCK_SIZE=32, weight_alignment=MXFP8CutlassFusedMoEMethod.weight_alignment
    )
    leaf._sm_version = sm
    leaf._locality_domain_runtime = None
    leaf.act_clamp = float("inf")
    leaf.w3_w1_weight = torch.empty(0)
    leaf.w2_weight = torch.empty(0)
    leaf.quant_scales = SimpleNamespace(
        fc31_weight_block_scale=torch.empty(0, dtype=torch.int32),
        fc2_weight_block_scale=torch.empty(0, dtype=torch.int32),
    )
    leaf._locality_domain_weight_shards = [
        {
            "w3_w1_weight": torch.empty(0),
            "fc31_weight_block_scale": torch.empty(0, dtype=torch.int32),
            "w2_weight": torch.empty(0),
            "fc2_weight_block_scale": torch.empty(0, dtype=torch.int32),
        }
        for _ in range(2)
    ]
    op_calls = []
    monkeypatch.setattr(
        torch.ops.trtllm,
        "moe_sort",
        lambda **kwargs: tuple(torch.empty(1, dtype=torch.int32) for _ in range(6)),
        raising=False,
    )
    for op_name in _MXFP8_FUSED_FC12_OP_NAMES:
        monkeypatch.setattr(
            torch.ops.trtllm,
            op_name,
            lambda op_name=op_name, **kwargs: op_calls.append((op_name, kwargs)),
            raising=False,
        )
    return leaf, op_calls


@pytest.mark.cpu_only
# Only SM107 fuses the quantization, so only it depends on the hidden size and
# dtype; one SM100 case covers the quantize-always branch SM103 shares.
@pytest.mark.parametrize(
    "sm,hidden,dtype",
    [
        (107, hidden, dtype)
        for hidden in (2048, 4096, 7168)
        for dtype in (torch.bfloat16, torch.float16)
    ]
    + [(100, 4096, torch.bfloat16)],
)
def test_mxfp8_local_input_quantization_deferred(
    monkeypatch: pytest.MonkeyPatch, sm: int, hidden: int, dtype: torch.dtype
) -> None:
    """On SM107, quantization is deferred whenever ``post_quant_comm`` is False.

    That covers no communication and a pre-quant dispatch of unquantized
    activations; a result that is dispatched after quantization needs bytes.

    The cutoff is an element count, so the largest deferred row count follows
    from the hidden size rather than being tied to one model. Only the Rubin
    op fuses the quantization, so on SM100/SM103 every input is quantized here.
    """
    impl = TrtllmCutedslFusedFc12Mxfp8Impl
    leaf, _ = _mxfp8_host_leaf(monkeypatch, sm, hidden=hidden)
    max_rows = impl.FUSED_INPUT_QUANT_MAX_ELEMENTS // hidden
    scale_cols = hidden // 32
    calls = []

    def native_quantize(
        tensor: torch.Tensor, swizzled: bool, alignment: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append((tensor, swizzled, alignment))
        return (
            torch.empty_like(tensor, dtype=torch.float8_e4m3fn),
            torch.empty((tensor.size(0), scale_cols), dtype=torch.uint8),
        )

    monkeypatch.setattr(torch.ops.trtllm, "mxfp8_quantize", native_quantize)
    if not MXFP8_FUSED_FC12_EXPECTED_SMS[sm].defers_input_quant:
        for rows in (0, 1, max_rows):
            x = torch.empty((rows, hidden), dtype=dtype)
            quantized, sf = impl.quantize_input(leaf, x, post_quant_comm=False)
            assert quantized.dtype == torch.float8_e4m3fn and sf.shape == (rows, scale_cols)
            assert calls[-1][0] is x
        assert len(calls) == 3
        return
    for rows in (0, 1, max_rows):
        x = torch.empty((rows, hidden), dtype=dtype)
        raw, sf = impl.quantize_input(leaf, x, post_quant_comm=False)
        assert raw is x and sf is None
    assert not calls
    x = torch.empty((max_rows, hidden), dtype=dtype)
    quantized, sf = impl.quantize_input(leaf, x, post_quant_comm=True)
    assert quantized.dtype == torch.float8_e4m3fn and len(calls) == 1
    assert calls[0][0] is x and calls[0][1:] == (
        False,
        MXFP8CutlassFusedMoEMethod.weight_alignment,
    )
    assert sf.shape == (max_rows, scale_cols)
    larger = torch.empty((max_rows + 1, hidden), dtype=dtype)
    quantized, _ = impl.quantize_input(leaf, larger, post_quant_comm=False)
    assert quantized.dtype == torch.float8_e4m3fn and len(calls) == 2
    # Non-contiguous rows cannot be vector-loaded by the reset kernel.
    strided = torch.empty((2, hidden * 2), dtype=dtype)[:, :hidden]
    quantized, _ = impl.quantize_input(leaf, strided, post_quant_comm=False)
    assert quantized.dtype == torch.float8_e4m3fn and len(calls) == 3


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm", sorted(MXFP8_FUSED_FC12_EXPECTED_SMS))
def test_mxfp8_leaf_quantizes_and_dispatches_per_sm(
    monkeypatch: pytest.MonkeyPatch, sm: int
) -> None:
    """A local forward (no communication) on each SM, through ``quantize_input``
    and ``run_moe_mxfp8``. SM107 leaves the BF16 input raw and the Rubin op
    gets it with a shape-only scale placeholder; SM100/SM103 quantize it with
    ``mxfp8_quantize`` and launch the Blackwell op. Each op clears the dense
    output itself (``zero_output=True``)."""
    impl = TrtllmCutedslFusedFc12Mxfp8Impl
    expected = MXFP8_FUSED_FC12_EXPECTED_SMS[sm]
    hidden, num_tokens, top_k = 512, 4, 2
    leaf, op_calls = _mxfp8_host_leaf(monkeypatch, sm, hidden=hidden)
    monkeypatch.setattr(
        torch.ops.trtllm,
        "moe_output_memset_inplace",
        lambda **kwargs: pytest.fail("the dense output needs no row memset"),
    )

    quantized = []

    def native_quantize(
        tensor: torch.Tensor, swizzled: bool, alignment: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        quantized.append(tensor)
        return (
            torch.empty_like(tensor, dtype=torch.float8_e4m3fn),
            torch.empty(tensor.size(0) * hidden // 32, dtype=torch.uint8),
        )

    monkeypatch.setattr(torch.ops.trtllm, "mxfp8_quantize", native_quantize)
    _stub_fallback_tuner(monkeypatch)

    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    x_in, x_sf = impl.quantize_input(leaf, x, post_quant_comm=False)
    defers = expected.defers_input_quant
    assert (x_sf is None) is defers
    assert len(quantized) == (0 if defers else 1)
    assert (x_in is x) is defers
    moe_output = impl.run_moe_mxfp8(
        leaf,
        x=x_in,
        token_selected_experts=torch.zeros((num_tokens, top_k), dtype=torch.int32),
        token_final_scales=torch.ones((num_tokens, top_k)),
        x_sf=x_sf,
    )

    assert [name for name, _ in op_calls] == [expected.op_name]
    kwargs = op_calls[0][1]
    assert kwargs["zero_output"] is True
    assert kwargs["output"] is moe_output
    if defers:
        assert kwargs["input"] is x
        assert kwargs["input_scale"].shape == (num_tokens, hidden // 32)
    else:
        assert kwargs["input"].dtype == torch.float8_e4m3fn
        assert kwargs["input_scale"] is x_sf


def _mxfp8_leaf_stub(monkeypatch: pytest.MonkeyPatch) -> tuple:
    """A host-only SM107 MXFP8 fused FC12 leaf for ``run_moe_mxfp8``.

    ``run_moe_mxfp8_impl`` records its inputs instead of launching, and the
    AutoTuner's ``choose_one`` records ``(key, tuning_config, inputs)`` and
    returns the fallback tactic.
    """
    leaf, _ = _mxfp8_host_leaf(monkeypatch, 107)
    impl_calls, tuned = [], []

    def run_moe_mxfp8_impl(*inputs: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        impl_calls.append(inputs)
        return inputs[4]

    def choose_one(key: str, runners: list, config: TuningConfig, inputs: list) -> tuple:
        tuned.append((key, config, inputs))
        return runners[0], -1

    leaf.run_moe_mxfp8_impl = run_moe_mxfp8_impl
    _stub_fallback_tuner(monkeypatch, choose_one)
    return leaf, impl_calls, tuned


@pytest.mark.cpu_only
def test_mxfp8_deferred_input_runs_with_shape_only_scales(monkeypatch: pytest.MonkeyPatch) -> None:
    """``run_moe_mxfp8`` builds the op's scale placeholder when ``x_sf`` is None.

    A deferred ``quantize_input`` returns ``(x, None)``; the tuner and the op
    still see a ``[num_tokens, hidden // 32]`` uint8 scale input. Missing
    scales with E4M3 input, or scales with raw input, are rejected.
    """
    impl = TrtllmCutedslFusedFc12Mxfp8Impl
    leaf, impl_calls, tuned = _mxfp8_leaf_stub(monkeypatch)
    num_tokens, hidden, top_k = 3, leaf.hidden_size, 2
    routing = dict(
        token_selected_experts=torch.zeros((num_tokens, top_k), dtype=torch.int32),
        token_final_scales=torch.ones((num_tokens, top_k)),
    )
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16)
    impl.run_moe_mxfp8(leaf, x=x, x_sf=None, **routing)
    x_sf = tuned[0][2][3]
    assert impl_calls[0][3] is x_sf and impl_calls[0][0] is x
    assert x_sf.shape == (num_tokens, hidden // 32) and x_sf.dtype == torch.uint8

    x_q = torch.empty((num_tokens, hidden), dtype=torch.float8_e4m3fn)
    with pytest.raises(AssertionError, match="without block scales"):
        impl.run_moe_mxfp8(leaf, x=x_q, x_sf=None, **routing)
    with pytest.raises(AssertionError, match="come with E4M3 input"):
        impl.run_moe_mxfp8(leaf, x=x, x_sf=x_sf, **routing)


@pytest.mark.cpu_only
# The zero-output rule has no SM branch: one row per op (SM103 launches SM100's).
# The locality-domain split runs only the Rubin kernel.
@pytest.mark.parametrize(
    "sm,locality_domain",
    [(100, False), (107, False), (107, True)],
    ids=["sm100", "sm107", "sm107_locality_domain"],
)
@pytest.mark.parametrize("over_limit", [False, True])
@pytest.mark.parametrize(
    "enable_alltoall,moe_ep_size,top_k,dense",
    [
        (False, 8, 2, True),
        (True, 1, 2, True),
        (True, 2, 2, True),
        (True, 3, 2, False),
        (True, 8, 2, False),
    ],
    ids=[
        "no_alltoall",
        "alltoall_ep_lt_topk",
        "alltoall_ep_eq_topk",
        "alltoall_ep_topk_plus_1",
        "alltoall_ep_gt_topk",
    ],
)
def test_mxfp8_output_past_int32_falls_back_to_memset(
    monkeypatch: pytest.MonkeyPatch,
    over_limit: bool,
    sm: int,
    locality_domain: bool,
    enable_alltoall: bool,
    moe_ep_size: int,
    top_k: int,
    dense: bool,
) -> None:
    """The op clears the output inside its workspace reset only in the dense
    case (no alltoall, or ep <= top_k), and only while the output fits the
    reset kernel's Int32 extent; otherwise the leaf runs the row memset. This
    holds for each SM's full-GPU op and for the locality-domain path."""
    impl = TrtllmCutedslFusedFc12Mxfp8Impl
    leaf, op_calls = _mxfp8_host_leaf(monkeypatch, sm, moe_ep_size=moe_ep_size)
    memsets = []
    monkeypatch.setattr(
        torch.ops.trtllm, "moe_output_memset_inplace", lambda **kw: memsets.append(kw)
    )
    num_tokens, hidden = 8, 64
    moe_output = torch.empty((num_tokens, hidden), dtype=torch.bfloat16)
    limit = moe_output.numel() - 1 if over_limit else moe_output.numel()
    monkeypatch.setattr(impl, "_ZERO_OUTPUT_MAX_ELEMENTS", limit)

    run = impl._run_moe_mxfp8_locality_domain if locality_domain else impl.run_moe_mxfp8_impl
    run(
        leaf,
        x=torch.empty((num_tokens, hidden), dtype=torch.float8_e4m3fn),
        token_selected_experts=torch.zeros((num_tokens, top_k), dtype=torch.int32),
        token_final_scales=torch.ones((num_tokens, top_k)),
        x_sf=torch.empty((num_tokens, hidden // 32), dtype=torch.uint8),
        moe_output=moe_output,
        enable_alltoall=enable_alltoall,
    )

    zero_in_op = dense and not over_limit
    assert len(op_calls) == 1
    op_name, kwargs = op_calls[0]
    expected_op = (
        "cute_dsl_mxfp8_fused_fc12_moe_locality_domain_inplace_rubin"
        if locality_domain
        else MXFP8_FUSED_FC12_EXPECTED_SMS[sm].op_name
    )
    assert op_name == expected_op
    assert kwargs["zero_output"] is zero_in_op
    assert len(memsets) == (0 if zero_in_op else 1)


def _mxfp8_fused_fc12_op_tensors(tokens: int = 4, hidden: int = 512, top_k: int = 2) -> dict:
    """The tensors the MXFP8 fused FC12 ops take, on the CPU, valid by default.

    The intermediate size 1408 makes the FC2 scale rows 44 bytes wide, which
    the swizzled scale layout allows."""
    experts, intermediate, rows = 2, 1408, 128
    return {
        "input": torch.zeros(tokens, hidden, dtype=torch.uint8),
        "input_scale": torch.zeros(tokens, hidden // 32, dtype=torch.uint8),
        "fc1_weight": torch.zeros(experts, 2 * intermediate, hidden, dtype=torch.uint8),
        "fc1_weight_scale": torch.zeros(experts, 2 * intermediate, hidden // 32, dtype=torch.uint8),
        "fc2_weight": torch.zeros(experts, hidden, intermediate, dtype=torch.uint8),
        "fc2_weight_scale": torch.zeros(experts, hidden, intermediate // 32, dtype=torch.uint8),
        "output": torch.zeros(tokens, hidden, dtype=torch.bfloat16),
        "fc1_alpha": torch.ones(experts),
        "fc2_alpha": torch.ones(experts),
        "fc1_norm_const": torch.ones(1),
        "tile_idx_to_group_idx": torch.zeros(1, dtype=torch.int32),
        "tile_idx_to_mn_limit": torch.zeros(1, dtype=torch.int32),
        "permuted_idx_to_expanded_idx": torch.zeros(rows, dtype=torch.int32),
        "num_non_exiting_tiles": torch.zeros(1, dtype=torch.int32),
        "token_final_scales": torch.zeros(tokens, top_k),
    }


def _validate_mxfp8_fused_fc12_op_tensors(tensors: dict, top_k: int = 2) -> None:
    aligned_names = (
        "input",
        "input_scale",
        "fc1_weight",
        "fc1_weight_scale",
        "fc2_weight",
        "fc2_weight_scale",
        "output",
    )
    cute_dsl_custom_ops._validate_mxfp8_fused_fc12_op_inputs(
        {name: tensors[name] for name in aligned_names},
        {name: t for name, t in tensors.items() if name not in aligned_names},
        tensors["input"],
        tensors["fc1_weight"],
        tensors["output"],
        tensors["token_final_scales"],
        top_k,
        512,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case, message",
    [
        ("strided_routing_scales", "token_final_scales must be contiguous"),
        ("misaligned_input", "input data pointer must be 16-byte aligned"),
        ("strided_output", "output must be contiguous"),
        ("hidden_not_multiple", "hidden size 256 must be a multiple of 512"),
        ("fp32_output", "output must be bfloat16"),
        ("routing_scales_shape", "token_final_scales must be float32"),
    ],
)
def test_mxfp8_fused_fc12_op_rejects_inputs_the_kernel_misreads(case: str, message: str) -> None:
    """The MXFP8 fused FC12 ops build dense layouts from raw pointers, so a
    strided view, a misaligned slice or a shape mismatch must raise
    ``ValueError`` (not an ``assert`` that ``python -O`` drops) before any
    launch. A valid set passes."""
    _validate_mxfp8_fused_fc12_op_tensors(_mxfp8_fused_fc12_op_tensors())
    tensors = _mxfp8_fused_fc12_op_tensors()
    if case == "strided_routing_scales":
        tensors["token_final_scales"] = torch.zeros(2, 4).t()
    elif case == "misaligned_input":
        tensors["input"] = torch.zeros(4 * 512 + 1, dtype=torch.uint8)[1:].view(4, 512)
    elif case == "strided_output":
        tensors["output"] = torch.zeros(4, 1024, dtype=torch.bfloat16)[:, :512]
    elif case == "hidden_not_multiple":
        tensors = _mxfp8_fused_fc12_op_tensors(hidden=256)
    elif case == "fp32_output":
        tensors["output"] = torch.zeros(4, 512)
    elif case == "routing_scales_shape":
        tensors["token_final_scales"] = torch.zeros(4, 3)
    with pytest.raises(ValueError, match=message):
        _validate_mxfp8_fused_fc12_op_tensors(tensors)


@pytest.mark.cpu_only
def test_mxfp8_leaf_tunes_raw_and_quantized_input_under_one_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raw and E4M3 input reach the AutoTuner under one key and one tuning config.

    A warmup whose input is past ``FUSED_INPUT_QUANT_MAX_ELEMENTS`` is
    quantized natively and tunes with E4M3 input; the decode forwards that
    follow pass raw BF16. Both must look up the same entries, with the
    buckets anchored to the module's ``tune_max_num_tokens``.
    """
    leaf, _, tuned = _mxfp8_leaf_stub(monkeypatch)
    impl = TrtllmCutedslFusedFc12Mxfp8Impl
    _run_mxfp8_leaf_on_raw_and_e4m3_input(leaf)
    assert [key for key, _, _ in tuned] == [impl._TUNER_KEY] * 3
    assert {config.tune_max_num_tokens for _, config, _ in tuned} == {leaf.tune_max_num_tokens}
    assert len({id(config) for _, config, _ in tuned}) == 1


def _run_mxfp8_leaf_on_raw_and_e4m3_input(leaf: SimpleNamespace) -> None:
    """Run ``run_moe_mxfp8`` on raw BF16, E4M3 and raw FP16 input in turn."""
    hidden, top_k = leaf.hidden_size, 2
    for num_tokens, dtype in ((3, torch.bfloat16), (5, torch.float8_e4m3fn), (1, torch.float16)):
        routing = dict(
            token_selected_experts=torch.zeros((num_tokens, top_k), dtype=torch.int32),
            token_final_scales=torch.ones((num_tokens, top_k)),
        )
        x = torch.empty((num_tokens, hidden), dtype=dtype)
        x_sf = (
            torch.empty((num_tokens, hidden // 32), dtype=torch.uint8)
            if dtype == torch.float8_e4m3fn
            else None
        )
        TrtllmCutedslFusedFc12Mxfp8Impl.run_moe_mxfp8(leaf, x=x, x_sf=x_sf, **routing)


@pytest.mark.cpu_only
def test_mxfp8_locality_domain_leaf_tunes_raw_and_quantized_input_under_one_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The locality-domain split keeps one tuning entry for raw and E4M3 input.

    The runner's workload identity is part of the AutoTuner cache key. It
    names the partitions, their topology and the shard shapes, but not the
    input dtype, since the composite op quantizes raw input itself; and it is
    computed once per split, not on every forward.
    """
    from tensorrt_llm._torch.moe.fused_moe.cutedsl.locality_domain import CuteDslLocalityDomainMixin

    leaf, _, tuned = _mxfp8_leaf_stub(monkeypatch)
    impl = TrtllmCutedslFusedFc12Mxfp8Impl
    topology_queries = []

    def topology_identity() -> tuple:
        topology_queries.append(True)
        return ((64, 0), (64, 0))

    leaf._locality_domain_runtime = SimpleNamespace(topology_identity=topology_identity)
    leaf._locality_domain_plan = SimpleNamespace(num_partitions=2)
    leaf._locality_domain_weight_shards = [
        {
            "w3_w1_weight": torch.empty((8, 256, 512), dtype=torch.float8_e4m3fn),
            "w2_weight": torch.empty((8, 512, 128), dtype=torch.float8_e4m3fn),
        }
        for _ in range(2)
    ]
    leaf._locality_domain_workload_identity = (
        CuteDslLocalityDomainMixin._locality_domain_workload_identity.__get__(leaf)
    )
    leaf._locality_domain_tuning_identity = impl._locality_domain_tuning_identity.__get__(leaf)
    split_calls = []

    def run_split(*inputs: torch.Tensor, **kwargs) -> torch.Tensor:
        split_calls.append(inputs)
        return inputs[4]

    leaf._run_moe_mxfp8_locality_domain = run_split
    tuner = AutoTuner.get()
    record = tuner.choose_one
    runner_ids = []

    def choose_one(key: str, runners: list, config: TuningConfig, inputs: list) -> tuple:
        runner_ids.append(runners[0].unique_id())
        return record(key, runners, config, inputs)

    monkeypatch.setattr(tuner, "choose_one", choose_one)

    _run_mxfp8_leaf_on_raw_and_e4m3_input(leaf)

    assert [key for key, _, _ in tuned] == [impl._TUNER_KEY + "::locality_domain"] * 3
    assert len(set(runner_ids)) == 1
    assert str(torch.float8_e4m3fn) in runner_ids[0][-1]
    assert len({id(config) for _, config, _ in tuned}) == 1
    assert len(split_calls) == 3
    assert len(topology_queries) == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("intermediate_size_per_partition", "partition_sm_counts", "reason"),
    [
        pytest.param(512, ((64, 0), (64, 0)), None, id="accepted"),
        # 384 channels split into 192 per shard, not a multiple of 128.
        pytest.param(384, ((64, 0), (64, 0)), "multiples of 128", id="inner-not-128-multiple"),
        pytest.param(512, ((64, 0), (63, 1)), "partition 1 to hold whole", id="odd-sm-count"),
        pytest.param(512, (None, (64, 0)), "partition 0 to hold whole", id="no-sm-count"),
    ],
)
def test_mxfp8_locality_domain_plan_vetoes_shards_the_fused_kernel_cannot_run(
    monkeypatch: pytest.MonkeyPatch,
    intermediate_size_per_partition: int,
    partition_sm_counts: tuple,
    reason: str | None,
) -> None:
    """The MXFP8 leaf runs the split only when each shard takes whole
    128-channel groups and each partition holds whole 2-CTA clusters (an even
    SM count); otherwise the layer runs the full-GPU fused FC12 kernel."""
    from tensorrt_llm._torch.locality_domain.policy import PartitionPlan
    from tensorrt_llm._torch.moe.fused_moe.cutedsl.fused_fc12 import mxfp8 as fc12_mxfp8

    impl = TrtllmCutedslFusedFc12Mxfp8Impl
    monkeypatch.setattr(
        fc12_mxfp8,
        "get_locality_domain_compute_sm_counts",
        lambda partition_id: partition_sm_counts[partition_id],
    )
    host = SimpleNamespace(
        intermediate_size_per_partition=intermediate_size_per_partition,
        _INTERMEDIATE_ALIGNMENT=impl._INTERMEDIATE_ALIGNMENT,
    )
    plan = PartitionPlan(enabled=True, num_partitions=2)
    adjusted = impl._adjust_locality_domain_plan(host, plan)
    if reason is None:
        assert adjusted is plan
    else:
        assert not adjusted.enabled
        assert reason in adjusted.reason_if_disabled
        assert "full-GPU fused FC12 kernel" in adjusted.reason_if_disabled
    disabled = PartitionPlan(enabled=False, reason_if_disabled="policy off")
    assert impl._adjust_locality_domain_plan(host, disabled) is disabled


def test_locality_domain_reload_drops_stale_shards():
    """A reload without pre_reload_weights must not leave shards built from old weights.

    The full weights were released after the split, so load_weights goes
    through pre_reload_weights, which re-creates them and drops the shards;
    the next transform_weights rebuilds them.
    """
    from tensorrt_llm._torch.moe.fused_moe.cutedsl.locality_domain import CuteDslLocalityDomainMixin

    calls = []

    class _Owner:
        def load_weights(self, weights, allow_partial_loading=False):
            calls.append("load")

        def pre_reload_weights(self):
            calls.append("pre_reload")

    class _Leaf(CuteDslLocalityDomainMixin, _Owner):
        pass

    leaf = _Leaf()
    leaf._locality_domain_weight_shards = [{}, {}]
    leaf._weights_transformed = True

    leaf.load_weights([{}], allow_partial_loading=True)

    assert leaf._locality_domain_weight_shards is None
    assert leaf._weights_transformed is False
    assert calls == ["pre_reload", "load"]
