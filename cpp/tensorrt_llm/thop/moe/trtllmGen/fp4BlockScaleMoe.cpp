/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/kernels/moe/trtllmGen/runner.h"
#include "tensorrt_llm/kernels/quantization.h"
#include "tensorrt_llm/runtime/torchUtils.h"
#include "tensorrt_llm/thop/thUtils.h"
#include <ATen/cuda/EmptyTensor.h>
#include <ATen/ops/index_select.h>

#include <initializer_list>
#include <map>
#include <mutex>

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{
namespace btg = batchedGemm::trtllm::gen;
using tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::RoutingMethodType;
using MoeRunnerType = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::MoE::Runner;
using tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::computeSelectedTileN;

std::vector<torch::Tensor> run_fp4_block_scale_moe_runner(torch::optional<torch::Tensor> const& routing_logits,
    torch::optional<torch::Tensor> const& routing_bias, torch::Tensor const& hidden_states,
    torch::optional<torch::Tensor> const& hidden_states_scale, torch::Tensor const& gemm1_weights,
    torch::Tensor const& gemm1_weights_scale, std::optional<torch::Tensor> const& gemm1_bias,
    std::optional<torch::Tensor> const& gemm1_alpha, std::optional<torch::Tensor> const& gemm1_beta,
    std::optional<torch::Tensor> const& gemm1_clamp_limit, torch::Tensor const& gemm2_weights,
    torch::Tensor const& gemm2_weights_scale, std::optional<torch::Tensor> const& gemm2_bias,
    torch::Tensor const& output1_scales_scalar, torch::Tensor const& output1_scales_gate_scalar,
    torch::Tensor const& output2_scales_scalar, int64_t const num_experts, int64_t const top_k,
    std::optional<int64_t> const n_group, std::optional<int64_t> const topk_group, int64_t const intermediate_size,
    int64_t const local_expert_offset, int64_t const local_num_experts,
    std::optional<double> const routed_scaling_factor, int64_t const tile_tokens_dim, int64_t const routing_method_type,
    bool const do_finalize, btg::Dtype const dtype, MoeRunnerType& moe_runner, int64_t const moeConfigIndex,
    torch::optional<torch::Tensor> const& topk_weights, torch::optional<torch::Tensor> const& topk_ids,
    torch::optional<torch::Tensor> const& out_tensor = torch::nullopt)
{
    TORCH_CHECK(dtype == btg::Dtype::E4m3 || dtype == btg::Dtype::E2m1, "dtype can only be e4m3 or e2m1.");
    TORCH_CHECK(tensorrt_llm::common::isSM100Family(), "Only SM100f is supported by FP4 block scale MOE");
    TORCH_CHECK(tile_tokens_dim == 8 || tile_tokens_dim == 16 || tile_tokens_dim == 32 || tile_tokens_dim == 64
            || tile_tokens_dim == 128 || tile_tokens_dim == 256,
        "tile_tokens_dim must be 8, 16, 32, 64, 128, 256");

    if (topk_ids.has_value() && topk_weights.has_value())
    {
        TORCH_CHECK(topk_ids.value().scalar_type() == at::ScalarType::Int, "topk_ids must be int");
        TORCH_CHECK(topk_weights.value().scalar_type() == at::ScalarType::BFloat16, "topk_weights must be bfloat16.");
        TORCH_CHECK(topk_ids.value().dim() == 2, "topk_ids must be 2D.");
        TORCH_CHECK(topk_ids.value().sizes()[0] == hidden_states.sizes()[0],
            "topk_ids and hidden_states must have the same number of tokens.");
        TORCH_CHECK(topk_ids.value().sizes()[1] == top_k, "topk_ids dim1 must match top_k.");
        TORCH_CHECK(topk_weights.value().dim() == 2, "topk_weights must be 2D.");
        TORCH_CHECK(topk_weights.value().sizes()[0] == hidden_states.sizes()[0],
            "topk_weights and hidden_states must have the same number of tokens.");
        TORCH_CHECK(topk_weights.value().sizes()[1] == top_k, "topk_weights dim1 must match top_k.");
    }
    else if (routing_logits.has_value())
    {
        TORCH_CHECK(routing_logits.value().scalar_type() == at::ScalarType::BFloat16
                || routing_logits.value().scalar_type() == at::ScalarType::Float,
            "routing_logits must be bfloat16 or float32");
        TORCH_CHECK(routing_logits.value().dim() == 2, "routing_logits must be 2D.");
        TORCH_CHECK(routing_logits.value().sizes()[1] == num_experts, "routing_logits has incorrect shape.");
    }
    else
    {
        TORCH_CHECK(false, "routing_logits or (topk_ids and topk_weights) must be provided.");
    }

    if (topk_ids.has_value() && topk_weights.has_value() && routing_logits.has_value())
    {
        TLLM_LOG_WARNING(
            "When logits and (topk_ids and topk_weights) are both provided, we only use (topk_ids and topk_weights).");
    }

    if (topk_ids.has_value())
    {
        TORCH_CHECK(topk_ids.value().sizes()[0] == hidden_states.sizes()[0],
            "topk_ids and hidden_states must have the same number of tokens.");
    }
    else
    {
        TORCH_CHECK(routing_logits.value().sizes()[0] == hidden_states.sizes()[0],
            "routing_logits and hidden_states must have the same number of tokens.");
    }

    if (routing_bias.has_value())
    {
        TORCH_CHECK(routing_bias.value().scalar_type() == at::ScalarType::BFloat16
                || routing_bias.value().scalar_type() == at::ScalarType::Float,
            "routing_bias must be bfloat16 or float32.");
        TORCH_CHECK(routing_bias.value().dim() == 1, "routing_bias must be 1D.");
        TORCH_CHECK(routing_bias.value().sizes()[0] == num_experts, "routing_bias has incorrect shape.");
    }

    if (n_group.has_value() && n_group.value() > 1)
    {
        TORCH_CHECK(static_cast<RoutingMethodType>(routing_method_type) == RoutingMethodType::DeepSeekV3,
            "Routing kernel with groups implies DeepSeekV3 routing method.");
        TORCH_CHECK(topk_group.has_value(), "if n_group is given, topk_group must be given");
        TORCH_CHECK(num_experts % n_group.value() == 0, "num_experts must be divisible by n_group");
        TORCH_CHECK(top_k <= 8 && top_k > 0, "Current routing kernel (with groups) only supports top_k<=8 && top_k>0.");
        TORCH_CHECK(topk_group.value() <= 4 && topk_group.value() > 0,
            "Current routing kernel only (with groups) supports topk_group<=4 && topk_group > 0.");
        TORCH_CHECK(topk_group.value() <= n_group.value(), "n_group must not be smaller than topk_group.");
        // This check ensures we have enough experts in the selected groups to handle the top_k routing
        TORCH_CHECK(top_k < (topk_group.value() * num_experts / n_group.value()),
            "top_k must be less than total number of experts in selected groups");
    }
    else if (static_cast<RoutingMethodType>(routing_method_type) == RoutingMethodType::Renormalize
        || static_cast<RoutingMethodType>(routing_method_type) == RoutingMethodType::RenormalizeNaive)
    {
        TORCH_CHECK(top_k <= 32 && top_k > 0,
            "Current routing kernel (no groups, renormalize) only supports top_k<=32 && top_k>0.");
    }
    else if (static_cast<RoutingMethodType>(routing_method_type) == RoutingMethodType::Llama4)
    {
        TORCH_CHECK(top_k == 1, "Current routing kernel (no groups, Llama4) only supports top_k=1.");
    }

    TORCH_CHECK(num_experts > top_k, "num_experts must be greater than top_k");
    TORCH_CHECK(num_experts <= 2048, "num_experts must be less than or equal to 2048");

    // If both routing inputs are provided, they must be on the same device
    if (routing_logits.has_value() && topk_ids.has_value())
    {
        TORCH_CHECK(
            routing_logits->device() == topk_ids->device(), "routing_logits and topk_ids must be on the same device");
    }

    tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::MoE::MoERunnerArgs args;
    tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::MoE::MoEWorkspace workspace;

    // setup args
    // note: the assumption is that output data type is always Bfloat16 (the default)
    auto const routing_bias_dtype
        = routing_bias.has_value() ? routing_bias.value().scalar_type() : at::ScalarType::BFloat16;
    args.mDtypeElt = dtype;
    args.mDtypeBias = routing_bias_dtype == at::ScalarType::Float ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16;
    args.routing_logits = routing_logits.has_value() ? routing_logits.value().data_ptr() : nullptr;
    args.routing_bias = routing_bias.has_value() ? routing_bias.value().data_ptr() : nullptr;
    args.hidden_states = hidden_states.data_ptr();
    args.hidden_states_scale = hidden_states_scale.has_value() ? hidden_states_scale.value().data_ptr() : nullptr;

    args.topk_weights = topk_weights.has_value() ? topk_weights.value().data_ptr() : nullptr;
    args.topk_ids = topk_ids.has_value() ? static_cast<int32_t*>(topk_ids.value().data_ptr()) : nullptr;

    args.gemm1_weights = gemm1_weights.data_ptr();
    args.gemm1_weights_scale = gemm1_weights_scale.data_ptr();
    args.gemm1_bias = gemm1_bias.has_value() ? gemm1_bias.value().data_ptr<float>() : nullptr;
    args.gemm1_alpha = gemm1_alpha.has_value() ? gemm1_alpha.value().data_ptr<float>() : nullptr;
    args.gemm1_beta = gemm1_beta.has_value() ? gemm1_beta.value().data_ptr<float>() : nullptr;
    args.gemm1_clamp_limit = gemm1_clamp_limit.has_value() ? gemm1_clamp_limit.value().data_ptr<float>() : nullptr;
    args.gemm2_weights = gemm2_weights.data_ptr();
    args.gemm2_weights_scale = gemm2_weights_scale.data_ptr();
    args.gemm2_bias = gemm2_bias.has_value() ? gemm2_bias.value().data_ptr<float>() : nullptr;
    args.num_tokens = hidden_states.sizes()[0];
    args.num_experts = num_experts;
    if (dtype == btg::Dtype::E4m3)
    {
        args.hidden_size = hidden_states.sizes()[1];
    }
    else // E2m1
    {
        // * 2 to compensate for the fact that sizeof(hidden_states.dtype) is 1 because we pack 2 e2m1 into 1 byte.
        args.hidden_size = hidden_states.sizes()[1] * 2;
    }
    args.top_k = top_k;
    args.n_group = n_group.value_or(0);
    args.topk_group = topk_group.value_or(0);
    args.local_expert_offset = local_expert_offset;
    args.local_num_experts = local_num_experts;
    args.routed_scaling_factor = routed_scaling_factor.value_or(1.0);
    args.intermediate_size = intermediate_size;

    // allocate workspace for routing kernel
    if (routing_logits.has_value() && topk_ids.has_value())
    {
        TORCH_CHECK(routing_logits.value().device() == topk_ids.value().device(),
            "routing_logits and topk_ids must be on the same device");
    }
    auto routing_device = routing_logits.has_value() ? routing_logits.value().device() : topk_ids.value().device();
    at::Tensor num_tokens_per_expert
        = at::detail::empty_cuda({num_experts}, at::ScalarType::Int, routing_device, std::nullopt);
    // The routing domain uses global expert IDs, but expert-parallel GEMMs only materialize rows for the experts owned
    // by this rank. Padding intermediate buffers for every global expert over-allocates by up to the EP size, which can
    // exhaust memory for large-token prefill shapes.
    int32_t max_num_padded_tokens
        = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::getMaxPermutedPaddedCount(
            args.num_tokens, top_k, local_num_experts, tile_tokens_dim);
    int32_t max_num_padded_tokens_gemm1
        = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::maybeGetMinTokenCount(
            max_num_padded_tokens, args.intermediate_size, btg::dtypeGetNumBits(args.mDtypeElt));
    int32_t max_num_padded_tokens_gemm2
        = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::maybeGetMinTokenCount(
            max_num_padded_tokens, args.hidden_size, btg::dtypeGetNumBits(args.mDtypeOut));
    at::Tensor total_num_padded_tokens
        = at::empty({}, at::TensorOptions().device(routing_device).dtype(at::ScalarType::Int));
    at::Tensor expanded_idx_to_permuted_idx
        = at::detail::empty_cuda({args.num_tokens, args.top_k}, at::ScalarType::Int, routing_device, std::nullopt);

    // Sized via getRouteMapAllocCount: the gemm1 cubins read one element past the end of the route
    // map, see the comment on that helper.
    at::Tensor permuted_idx_to_token_idx = at::detail::empty_cuda(
        {tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::getRouteMapAllocCount(max_num_padded_tokens)},
        at::ScalarType::Int, routing_device, std::nullopt);
    // expert_weights is the routing kernel's topk-weights output and is consumed by moe_finalize,
    // which requires `dtype == scale_dtype` against gemm2_output. Track args.mDtypeOut so the two
    // buffers stay in lock-step automatically; do NOT tie this to the bias dtype, which is allowed
    // to differ.
    auto const expert_weights_scalar_type = [&]()
    {
        switch (args.mDtypeOut)
        {
        case btg::Dtype::Bfloat16: return at::ScalarType::BFloat16;
        case btg::Dtype::Fp16: return at::ScalarType::Half;
        case btg::Dtype::Fp32: return at::ScalarType::Float;
        default:
            TORCH_CHECK(false,
                "Unsupported MoE output dtype for expert_weights allocation: ", btg::dtypeToString(args.mDtypeOut),
                ". Expected Bfloat16/Fp16/Fp32.");
        }
    }();
    at::Tensor expert_weights = at::detail::empty_cuda(
        {args.num_tokens, args.top_k}, expert_weights_scalar_type, routing_device, std::nullopt);
    at::Tensor expert_indexes
        = at::detail::empty_cuda({args.num_tokens, args.top_k}, at::ScalarType::Int, routing_device, std::nullopt);
    int64_t const size_of_expert_count_histogram = std::max(num_experts * 2, int64_t(256 * 2));
    at::Tensor expert_count_histogram
        = at::detail::empty_cuda({size_of_expert_count_histogram}, at::ScalarType::Int, routing_device, std::nullopt);

    // allocate workspace for activation/gemm/finalize kernels
    at::Tensor gemm1_output;
    at::Tensor gemm1_output_scale;
    if (dtype == btg::Dtype::E4m3)
    {
        gemm1_output = at::detail::empty_cuda({max_num_padded_tokens_gemm1, intermediate_size},
            at::ScalarType::Float8_e4m3fn, hidden_states.device(), std::nullopt);
    }
    else
    {
        gemm1_output = at::detail::empty_cuda({max_num_padded_tokens_gemm1, intermediate_size / 2},
            at::ScalarType::Float8_e4m3fn, routing_device, std::nullopt);

        int64_t sf_size
            = tensorrt_llm::computeSwizzledLayoutSFSize(max_num_padded_tokens_gemm1, intermediate_size / 16);
        gemm1_output_scale
            = at::detail::empty_cuda({sf_size}, at::ScalarType::Float8_e4m3fn, routing_device, std::nullopt);
    }

    at::Tensor gemm2_output = at::detail::empty_cuda(
        {max_num_padded_tokens_gemm2, args.hidden_size}, at::ScalarType::BFloat16, routing_device, std::nullopt);

    int32_t max_num_ctas = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::getMaxNumCtasInBatchDim(
        args.num_tokens, args.top_k, args.local_num_experts, tile_tokens_dim);
    at::Tensor cta_idx_xy_to_batch_idx
        = at::detail::empty_cuda({max_num_ctas}, at::ScalarType::Int, routing_device, std::nullopt);
    at::Tensor cta_idx_xy_to_mn_limit
        = at::detail::empty_cuda({max_num_ctas}, at::ScalarType::Int, routing_device, std::nullopt);
    at::Tensor num_non_exiting_ctas
        = at::empty({}, at::TensorOptions().device(routing_device).dtype(at::ScalarType::Int));

    // Set the optional pointer to the expert weights and expert ids
    void* expert_weights_ptr = args.topk_weights ? args.topk_weights : expert_weights.data_ptr();

    //
    // TopK routing
    //

    tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::Runner routing_runner(tile_tokens_dim);
    auto const& stream = at::cuda::getCurrentCUDAStream(
        routing_logits.has_value() ? routing_logits.value().get_device() : topk_ids.value().get_device());
    auto const dtypeRoutingLogits = routing_logits.has_value()
        ? (routing_logits.value().scalar_type() == at::ScalarType::Float ? btg::Dtype::Fp32 : btg::Dtype::Bfloat16)
        : btg::Dtype::Bfloat16;
    routing_runner.run(args.routing_logits, args.routing_bias, args.num_tokens, args.num_experts, args.top_k,
        /* num_fused_shared_expert */ 0, args.n_group, args.topk_group, args.local_expert_offset,
        args.local_num_experts, args.routed_scaling_factor, expert_indexes.data_ptr<int>(),
        expert_count_histogram.data_ptr<int>(), total_num_padded_tokens.data_ptr<int>(),
        expanded_idx_to_permuted_idx.data_ptr<int>(), nullptr, /*permuted_idx_to_expanded_idx.data_ptr<int>(),*/
        permuted_idx_to_token_idx.data_ptr<int>(), expert_weights_ptr, args.topk_ids,
        num_tokens_per_expert.data_ptr<int>(), cta_idx_xy_to_batch_idx.data_ptr<int>(),
        cta_idx_xy_to_mn_limit.data_ptr<int>(), num_non_exiting_ctas.data_ptr<int>(), args.mDtypeElt,
        false /* use_routing_scales_on_input */, false /* use_deep_seek_fp8 */,
        static_cast<RoutingMethodType>(routing_method_type), stream, dtypeRoutingLogits, args.mDtypeBias);

    //
    // FC13 (gemm1) + FC2 (gemm2)
    //

    if (dtype == btg::Dtype::E4m3)
    {
        TORCH_CHECK(hidden_states.scalar_type() == at::ScalarType::Float8_e4m3fn, "hidden_states must be e4m3.");
        TORCH_CHECK(!hidden_states_scale.has_value(), "hidden_states_scale must be nullopt.");
        TORCH_CHECK(gemm1_weights.sizes()[2] * 2 == hidden_states.sizes()[1],
            "the third dimension of weights must be equal to hidden_size.");
        TORCH_CHECK(
            gemm1_weights_scale.sizes()[2] == args.hidden_size / 32, "gemm1_weights_scale has incorrect dim 2.");
        TORCH_CHECK(
            gemm2_weights_scale.sizes()[2] == intermediate_size / 32, "gemm2_weights_scale has incorrect dim 2.");
    }
    else
    {
        TORCH_CHECK(hidden_states.scalar_type() == FLOAT4_E2M1X2, "hidden_states must be byte.");
        TORCH_CHECK(hidden_states_scale.value().scalar_type() == at::ScalarType::Float8_e4m3fn,
            "hidden_states_scale must be fp8.");

        TORCH_CHECK(hidden_states_scale.value().dim() == 1, "hidden_states_scale must be 1D.");
        TORCH_CHECK(hidden_states_scale.value().sizes()[0]
                == tensorrt_llm::computeLinearLayoutSFSize(args.num_tokens, args.hidden_size / 16),
            "hidden_states_scale has incorrect size");
        // This check passes even though the actual shape of the weights[2] and hidden_states[1] is
        // 2 times larger due to the fact that 2 e2m1 are packed into 1 byte.
        TORCH_CHECK(gemm1_weights.sizes()[2] == hidden_states.sizes()[1],
            "the third dimension of weights must be equal to hidden_size.");
        TORCH_CHECK(
            gemm1_weights_scale.sizes()[2] == args.hidden_size / 16, "gemm1_weights_scale has incorrect dim 2.");
        TORCH_CHECK(
            gemm2_weights_scale.sizes()[2] == intermediate_size / 16, "gemm2_weights_scale has incorrect dim 2.");
    }
    TORCH_CHECK(gemm1_weights.scalar_type() == FLOAT4_E2M1X2, "gemm1_weights must be byte.");

    TORCH_CHECK(gemm1_weights.dim() == 3, "gemm1_weights must be 3D.");
    TORCH_CHECK(gemm1_weights.sizes()[1] % 2 == 0, "the second dimension of weights must be even.");
    // For gated activations (SwiGLU): gemm1_weights dim 1 = 2 * intermediate_size
    // For non-gated activations (ReLU2): gemm1_weights dim 1 = intermediate_size
    TORCH_CHECK(intermediate_size == gemm1_weights.sizes()[1] || 2 * intermediate_size == gemm1_weights.sizes()[1],
        "intermediate_size has incorrect dim 1 (expected: ", intermediate_size, " or ", 2 * intermediate_size,
        ", got: ", gemm1_weights.sizes()[1], ").");

    bool const is_gated_activation = (gemm1_weights.sizes()[1] == 2 * intermediate_size);

    TORCH_CHECK(gemm1_weights_scale.scalar_type() == at::ScalarType::Float8_e4m3fn, "gemm1_weights_scale must be fp8.");

    TORCH_CHECK(gemm1_weights_scale.dim() == 3, "gemm1_weights_scale must be 3D.");
    TORCH_CHECK(gemm1_weights_scale.sizes()[0] == local_num_experts, "gemm1_weights_scale has incorrect dim 0.");
    TORCH_CHECK(intermediate_size % 16 == 0, "the second dimension of weights must be a multiple of 16.");
    TORCH_CHECK(gemm1_weights_scale.sizes()[1] == (is_gated_activation ? 2 * intermediate_size : intermediate_size),
        "gemm1_weights_scale has incorrect dim 1.");

    if (gemm1_bias.has_value())
    {
        TORCH_CHECK(gemm1_bias.value().scalar_type() == at::ScalarType::Float, "gemm1_bias must be float, got %s.",
            c10::toString(gemm1_bias.value().scalar_type()));
        TORCH_CHECK(gemm1_bias.value().dim() == 2, "gemm1_bias must be 2D.");
        TORCH_CHECK(gemm1_bias.value().sizes()[0] == local_num_experts, "gemm1_bias has incorrect dim 0.");
        TORCH_CHECK(gemm1_bias.value().sizes()[1] == (is_gated_activation ? 2 * intermediate_size : intermediate_size),
            "gemm1_bias has incorrect dim 1.");
    }

    if (gemm1_alpha.has_value())
    {
        TORCH_CHECK(gemm1_alpha.value().scalar_type() == at::ScalarType::Float, "gemm1_alpha must be float, got %s.",
            c10::toString(gemm1_alpha.value().scalar_type()));
        TORCH_CHECK(gemm1_alpha.value().dim() == 1, "gemm1_alpha must be 1D.");
        TORCH_CHECK(gemm1_alpha.value().sizes()[0] == local_num_experts, "gemm1_alpha has incorrect dim 0.");
    }
    if (gemm1_beta.has_value())
    {
        TORCH_CHECK(gemm1_beta.value().scalar_type() == at::ScalarType::Float, "gemm1_beta must be float, got %s.",
            c10::toString(gemm1_beta.value().scalar_type()));
        TORCH_CHECK(gemm1_beta.value().dim() == 1, "gemm1_beta must be 1D.");
        TORCH_CHECK(gemm1_beta.value().sizes()[0] == local_num_experts, "gemm1_beta has incorrect dim 0.");
    }
    if (gemm1_clamp_limit.has_value())
    {
        TORCH_CHECK(gemm1_clamp_limit.value().scalar_type() == at::ScalarType::Float,
            "gemm1_clamp_limit must be float, got %s.", c10::toString(gemm1_clamp_limit.value().scalar_type()));
        TORCH_CHECK(gemm1_clamp_limit.value().dim() == 1, "gemm1_clamp_limit must be 1D.");
        TORCH_CHECK(
            gemm1_clamp_limit.value().sizes()[0] == local_num_experts, "gemm1_clamp_limit has incorrect dim 0.");
    }

    TORCH_CHECK(gemm2_weights.scalar_type() == FLOAT4_E2M1X2, "gemm2_weights must be byte.");

    TORCH_CHECK(gemm2_weights.dim() == 3, "gemm2_weights must be 3D.");
    // / 2 to compensate for the fact that we pack 2 e2m1 into 1 byte.
    TORCH_CHECK(gemm2_weights.sizes()[2] == intermediate_size / 2,
        "the third dimension of weights must be equal to intermediate_size.");

    TORCH_CHECK(gemm2_weights_scale.scalar_type() == at::ScalarType::Float8_e4m3fn, "gemm2_weights_scale must be fp8.");

    if (gemm2_bias.has_value())
    {
        TORCH_CHECK(gemm2_bias.value().scalar_type() == at::ScalarType::Float, "gemm2_bias must be float, got %s.",
            c10::toString(gemm2_bias.value().scalar_type()));
        TORCH_CHECK(gemm2_bias.value().dim() == 2, "gemm2_bias must be 2D.");
        TORCH_CHECK(gemm2_bias.value().sizes()[0] == local_num_experts, "gemm2_bias has incorrect dim 0.");
        TORCH_CHECK(gemm2_bias.value().sizes()[1] == args.hidden_size, "gemm2_bias has incorrect dim 1.");
    }

    TORCH_CHECK(gemm2_weights_scale.dim() == 3, "gemm2_weights_scale must be 3D.");
    TORCH_CHECK(gemm2_weights_scale.sizes()[0] == local_num_experts, "gemm2_weights_scale has incorrect dim 0.");
    TORCH_CHECK(gemm2_weights_scale.sizes()[1] == args.hidden_size, "gemm2_weights_scale has incorrect dim 1.");

    TORCH_CHECK(output1_scales_scalar.scalar_type() == at::ScalarType::Float, "output1_scales_scalar must be float.");
    TORCH_CHECK(output1_scales_scalar.dim() == 1, "output1_scales_scalar must be 1D.");
    TORCH_CHECK(output1_scales_scalar.sizes()[0] == local_num_experts, "output1_scales_scalar has incorrect dim 0.");

    TORCH_CHECK(
        output1_scales_gate_scalar.scalar_type() == at::ScalarType::Float, "output1_scales_gate_scalar must be float.");
    TORCH_CHECK(output1_scales_gate_scalar.dim() == 1, "output1_scales_gate_scalar must be 1D.");
    TORCH_CHECK(
        output1_scales_gate_scalar.sizes()[0] == local_num_experts, "output1_scales_gate_scalar has incorrect dim 0.");

    TORCH_CHECK(output2_scales_scalar.scalar_type() == at::ScalarType::Float, "output2_scales_scalar must be float.");
    TORCH_CHECK(output2_scales_scalar.dim() == 1, "output2_scales_scalar must be 1D.");
    TORCH_CHECK(output2_scales_scalar.sizes()[0] == local_num_experts, "output2_scales_scalar has incorrect dim 0.");

    // allocate or use provided output
    at::Tensor output;
    if (out_tensor.has_value())
    {
        TORCH_CHECK(do_finalize, "out_tensor is only supported when do_finalize=true.");
        TORCH_CHECK(out_tensor->scalar_type() == at::ScalarType::BFloat16, "out_tensor must be bfloat16.");
        TORCH_CHECK(out_tensor->dim() == 2, "out_tensor must be 2D.");
        TORCH_CHECK(out_tensor->sizes()[0] == args.num_tokens, "out_tensor dim0 must match num_tokens.");
        TORCH_CHECK(out_tensor->device() == hidden_states.device(), "out_tensor must be on the same device as inputs.");
        auto const out_hidden = out_tensor->sizes()[1];
        if (out_hidden < args.hidden_size)
        {
            // out_tensor has unpadded hidden dim (e.g., nvfp4 with padding).
            // Set valid_hidden_size so the finalize kernel writes only the needed columns
            // directly into out_tensor. Keep output_hidden_size at the full hidden_size so
            // Gemm2 still computes at the padded width (its cubin config requires it).
            args.valid_hidden_size = out_hidden;
            args.output_hidden_size = args.hidden_size;
        }
        else
        {
            TORCH_CHECK(out_hidden == args.hidden_size, "out_tensor hidden dim must match hidden_size.");
        }
        output = out_tensor.value();
    }
    else
    {
        output = at::detail::empty_cuda(
            {args.num_tokens, args.hidden_size}, at::ScalarType::BFloat16, hidden_states.device(), std::nullopt);
    }

    // setup workspace
    workspace.total_num_padded_tokens = total_num_padded_tokens.data_ptr<int>();
    workspace.total_max_padded_tokens = std::max(max_num_padded_tokens_gemm1, max_num_padded_tokens_gemm2);
    workspace.routing_expert_indexes = expert_indexes.data_ptr<int>();
    workspace.permuted_idx_size = total_num_padded_tokens.data_ptr<int>();
    workspace.expanded_idx_to_permuted_idx
        = expanded_idx_to_permuted_idx.data_ptr<int>(); // Needed by permute/finalize kernels
    workspace.permuted_idx_to_token_idx = permuted_idx_to_token_idx.data_ptr<int>(); // Needed by permuteGemm1 kernel

    workspace.expert_weights = expert_weights_ptr;                                   // Consumed by finalize kernel

    workspace.cta_idx_xy_to_batch_idx = cta_idx_xy_to_batch_idx.data_ptr<int>();
    workspace.cta_idx_xy_to_mn_limit = cta_idx_xy_to_mn_limit.data_ptr<int>();
    workspace.num_non_exiting_ctas = num_non_exiting_ctas.data_ptr<int>();

    // gemm1 intermediate ws
    workspace.gemm1_output = gemm1_output.data_ptr();
    if (dtype == btg::Dtype::E4m3)
    {
        workspace.gemm1_output_scale = nullptr;
    }
    else // E2m1
    {
        workspace.gemm1_output_scale = reinterpret_cast<float*>(gemm1_output_scale.data_ptr());
    }

    // gemm2 intermediate ws
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.gemm2_output_scale = nullptr;
    args.output = output.data_ptr();
    args.output_scale = nullptr;
    args.output1_scales_scalar = output1_scales_scalar.data_ptr<float>();
    args.output1_scales_gate_scalar = output1_scales_gate_scalar.data_ptr<float>();
    args.output2_scales_scalar = output2_scales_scalar.data_ptr<float>();
    args.do_finalize = do_finalize;

    auto const workspace_sizes = moe_runner.getWorkspaceSizeInBytes(args, moeConfigIndex);

    at::Tensor workspace_fc1 = at::detail::empty_cuda(
        {std::get<0>(workspace_sizes)}, at::ScalarType::Char, hidden_states.device(), std::nullopt);
    at::Tensor workspace_fc2 = at::detail::empty_cuda(
        {std::get<1>(workspace_sizes)}, at::ScalarType::Char, hidden_states.device(), std::nullopt);
    workspace.bmm1_workspace = workspace_fc1.data_ptr();
    workspace.bmm2_workspace = workspace_fc2.data_ptr();
    auto const& moe_stream = at::cuda::getCurrentCUDAStream(hidden_states.get_device());
    moe_runner.run(args, workspace, hidden_states.get_device(), moe_stream, moeConfigIndex);

    if (!do_finalize)
    {
        return {gemm2_output, expert_weights, expanded_idx_to_permuted_idx};
    }

    return {output};
}

// FC13 (gemm1) + FC2 (gemm2) of the FP4 block-scale MoE (E2m1 activations and weights, do_finalize=false) on
// routing tables the caller built: run_fp4_block_scale_moe_runner's path for pre-routed ids, statement for
// statement, without its routing kernel (Routing::Runner::run). The tables are the ones that kernel writes for
// (topk_ids, local_expert_offset, local_num_experts, tile_tokens_dim), except that an expert's rows may sit in any
// order inside its tiles of the permuted space (the routing kernel's own order is atomic arrival):
//   expanded_idx_to_permuted_idx [num_tokens, top_k]: a slot's permuted row, -1 where no local expert runs it;
//   permuted_idx_to_token_idx: a permuted row's token (padding rows are never read);
//   cta_idx_xy_to_batch_idx / cta_idx_xy_to_mn_limit: each CTA's local expert and exclusive row limit;
//   num_non_exiting_ctas [1]: the CTAs with rows; total_num_padded_tokens [1]: those CTAs x tile_tokens_dim.
// A placement kernel that already knows the step's routing writes them (the MuseSpark modeling_v2 target's
// ring_buddy_assign at TP8 and pool_direct_route at TP4). expert_indexes [>= num_tokens * top_k] stands in for the
// routing kernel's expert-index output; pass zeros. Returns run_fp4_block_scale_moe_runner's do_finalize=false
// triple {gemm2_output, topk_weights, expanded_idx_to_permuted_idx}: the row of gemm2_output a slot's
// expanded_idx_to_permuted_idx names holds the stock op's bits for that slot.
std::vector<torch::Tensor> run_fp4_block_scale_moe_prerouted(torch::Tensor const& hidden_states,
    torch::Tensor const& hidden_states_scale, torch::Tensor const& gemm1_weights,
    torch::Tensor const& gemm1_weights_scale, torch::Tensor const& gemm2_weights,
    torch::Tensor const& gemm2_weights_scale, torch::Tensor const& output1_scales_scalar,
    torch::Tensor const& output1_scales_gate_scalar, torch::Tensor const& output2_scales_scalar,
    torch::Tensor const& topk_ids, torch::Tensor const& topk_weights, torch::Tensor const& expanded_idx_to_permuted_idx,
    torch::Tensor const& permuted_idx_to_token_idx, torch::Tensor const& cta_idx_xy_to_batch_idx,
    torch::Tensor const& cta_idx_xy_to_mn_limit, torch::Tensor const& num_non_exiting_ctas,
    torch::Tensor const& total_num_padded_tokens, torch::Tensor const& expert_indexes, int64_t const num_experts,
    int64_t const top_k, int64_t const intermediate_size, int64_t const local_expert_offset,
    int64_t const local_num_experts, int64_t const tile_tokens_dim, MoeRunnerType& moe_runner,
    int64_t const moeConfigIndex)
{
    TORCH_CHECK(tensorrt_llm::common::isSM100Family(), "Only SM100f is supported by FP4 block scale MOE");
    TORCH_CHECK(tile_tokens_dim == 8 || tile_tokens_dim == 16 || tile_tokens_dim == 32 || tile_tokens_dim == 64
            || tile_tokens_dim == 128 || tile_tokens_dim == 256,
        "tile_tokens_dim must be 8, 16, 32, 64, 128, 256");
    TORCH_CHECK(topk_ids.scalar_type() == at::ScalarType::Int, "topk_ids must be int");
    TORCH_CHECK(topk_weights.scalar_type() == at::ScalarType::BFloat16, "topk_weights must be bfloat16.");
    TORCH_CHECK(topk_ids.dim() == 2, "topk_ids must be 2D.");
    TORCH_CHECK(topk_ids.sizes()[0] == hidden_states.sizes()[0],
        "topk_ids and hidden_states must have the same number of tokens.");
    TORCH_CHECK(topk_ids.sizes()[1] == top_k, "topk_ids dim1 must match top_k.");
    TORCH_CHECK(topk_weights.sizes() == topk_ids.sizes(), "topk_weights must have topk_ids' shape.");
    TORCH_CHECK(num_experts > top_k, "num_experts must be greater than top_k");
    TORCH_CHECK(num_experts <= 2048, "num_experts must be less than or equal to 2048");
    for (torch::Tensor const* table :
        {&expanded_idx_to_permuted_idx, &permuted_idx_to_token_idx, &cta_idx_xy_to_batch_idx, &cta_idx_xy_to_mn_limit,
            &num_non_exiting_ctas, &total_num_padded_tokens, &expert_indexes})
    {
        TORCH_CHECK(table->scalar_type() == at::ScalarType::Int && table->is_contiguous()
                && table->device() == hidden_states.device(),
            "the routing tables must be contiguous int32 tensors on the hidden states' device");
    }
    TORCH_CHECK(expanded_idx_to_permuted_idx.numel() == hidden_states.sizes()[0] * top_k,
        "expanded_idx_to_permuted_idx must hold num_tokens * top_k entries");
    TORCH_CHECK(expert_indexes.numel() >= hidden_states.sizes()[0] * top_k,
        "expert_indexes must hold at least num_tokens * top_k entries");
    TORCH_CHECK(num_non_exiting_ctas.numel() >= 1 && total_num_padded_tokens.numel() >= 1,
        "num_non_exiting_ctas and total_num_padded_tokens must hold one entry each");

    tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::MoE::MoERunnerArgs args;
    tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::MoE::MoEWorkspace workspace;

    // As run_fp4_block_scale_moe_runner sets them up for pre-routed ids: no routing logits, no routing bias, no
    // GEMM biases or activation parameters.
    args.mDtypeElt = btg::Dtype::E2m1;
    args.mDtypeBias = btg::Dtype::Bfloat16;
    args.routing_logits = nullptr;
    args.routing_bias = nullptr;
    args.hidden_states = hidden_states.data_ptr();
    args.hidden_states_scale = hidden_states_scale.data_ptr();
    args.topk_weights = topk_weights.data_ptr();
    args.topk_ids = static_cast<int32_t*>(topk_ids.data_ptr());
    args.gemm1_weights = gemm1_weights.data_ptr();
    args.gemm1_weights_scale = gemm1_weights_scale.data_ptr();
    args.gemm1_bias = nullptr;
    args.gemm1_alpha = nullptr;
    args.gemm1_beta = nullptr;
    args.gemm1_clamp_limit = nullptr;
    args.gemm2_weights = gemm2_weights.data_ptr();
    args.gemm2_weights_scale = gemm2_weights_scale.data_ptr();
    args.gemm2_bias = nullptr;
    args.num_tokens = hidden_states.sizes()[0];
    args.num_experts = num_experts;
    // * 2 to compensate for the fact that sizeof(hidden_states.dtype) is 1 because we pack 2 e2m1 into 1 byte.
    args.hidden_size = hidden_states.sizes()[1] * 2;
    args.top_k = top_k;
    args.n_group = 0;
    args.topk_group = 0;
    args.local_expert_offset = local_expert_offset;
    args.local_num_experts = local_num_experts;
    args.routed_scaling_factor = 1.0;
    args.intermediate_size = intermediate_size;

    auto const device = hidden_states.device();
    int32_t max_num_padded_tokens
        = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::getMaxPermutedPaddedCount(
            args.num_tokens, top_k, local_num_experts, tile_tokens_dim);
    int32_t max_num_padded_tokens_gemm1
        = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::maybeGetMinTokenCount(
            max_num_padded_tokens, args.intermediate_size, btg::dtypeGetNumBits(args.mDtypeElt));
    int32_t max_num_padded_tokens_gemm2
        = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::maybeGetMinTokenCount(
            max_num_padded_tokens, args.hidden_size, btg::dtypeGetNumBits(args.mDtypeOut));

    TORCH_CHECK(hidden_states.scalar_type() == FLOAT4_E2M1X2, "hidden_states must be byte.");
    TORCH_CHECK(hidden_states_scale.scalar_type() == at::ScalarType::Float8_e4m3fn, "hidden_states_scale must be fp8.");
    TORCH_CHECK(hidden_states_scale.dim() == 1, "hidden_states_scale must be 1D.");
    TORCH_CHECK(hidden_states_scale.sizes()[0]
            == tensorrt_llm::computeLinearLayoutSFSize(args.num_tokens, args.hidden_size / 16),
        "hidden_states_scale has incorrect size");
    TORCH_CHECK(gemm1_weights.sizes()[2] == hidden_states.sizes()[1],
        "the third dimension of weights must be equal to hidden_size.");
    TORCH_CHECK(gemm1_weights_scale.sizes()[2] == args.hidden_size / 16, "gemm1_weights_scale has incorrect dim 2.");
    TORCH_CHECK(gemm2_weights_scale.sizes()[2] == intermediate_size / 16, "gemm2_weights_scale has incorrect dim 2.");
    TORCH_CHECK(gemm1_weights.scalar_type() == FLOAT4_E2M1X2, "gemm1_weights must be byte.");
    TORCH_CHECK(gemm1_weights.dim() == 3, "gemm1_weights must be 3D.");
    TORCH_CHECK(gemm1_weights.sizes()[1] % 2 == 0, "the second dimension of weights must be even.");
    TORCH_CHECK(intermediate_size == gemm1_weights.sizes()[1] || 2 * intermediate_size == gemm1_weights.sizes()[1],
        "intermediate_size has incorrect dim 1 (expected: ", intermediate_size, " or ", 2 * intermediate_size,
        ", got: ", gemm1_weights.sizes()[1], ").");
    bool const is_gated_activation = (gemm1_weights.sizes()[1] == 2 * intermediate_size);
    TORCH_CHECK(gemm1_weights_scale.scalar_type() == at::ScalarType::Float8_e4m3fn, "gemm1_weights_scale must be fp8.");
    TORCH_CHECK(gemm1_weights_scale.dim() == 3, "gemm1_weights_scale must be 3D.");
    TORCH_CHECK(gemm1_weights_scale.sizes()[0] == local_num_experts, "gemm1_weights_scale has incorrect dim 0.");
    TORCH_CHECK(intermediate_size % 16 == 0, "the second dimension of weights must be a multiple of 16.");
    TORCH_CHECK(gemm1_weights_scale.sizes()[1] == (is_gated_activation ? 2 * intermediate_size : intermediate_size),
        "gemm1_weights_scale has incorrect dim 1.");
    TORCH_CHECK(gemm2_weights.scalar_type() == FLOAT4_E2M1X2, "gemm2_weights must be byte.");
    TORCH_CHECK(gemm2_weights.dim() == 3, "gemm2_weights must be 3D.");
    TORCH_CHECK(gemm2_weights.sizes()[2] == intermediate_size / 2,
        "the third dimension of weights must be equal to intermediate_size.");
    TORCH_CHECK(gemm2_weights_scale.scalar_type() == at::ScalarType::Float8_e4m3fn, "gemm2_weights_scale must be fp8.");
    TORCH_CHECK(gemm2_weights_scale.dim() == 3, "gemm2_weights_scale must be 3D.");
    TORCH_CHECK(gemm2_weights_scale.sizes()[0] == local_num_experts, "gemm2_weights_scale has incorrect dim 0.");
    TORCH_CHECK(gemm2_weights_scale.sizes()[1] == args.hidden_size, "gemm2_weights_scale has incorrect dim 1.");
    TORCH_CHECK(output1_scales_scalar.scalar_type() == at::ScalarType::Float && output1_scales_scalar.dim() == 1
            && output1_scales_scalar.sizes()[0] == local_num_experts,
        "output1_scales_scalar must be float [local_num_experts].");
    TORCH_CHECK(output1_scales_gate_scalar.scalar_type() == at::ScalarType::Float
            && output1_scales_gate_scalar.dim() == 1 && output1_scales_gate_scalar.sizes()[0] == local_num_experts,
        "output1_scales_gate_scalar must be float [local_num_experts].");
    TORCH_CHECK(output2_scales_scalar.scalar_type() == at::ScalarType::Float && output2_scales_scalar.dim() == 1
            && output2_scales_scalar.sizes()[0] == local_num_experts,
        "output2_scales_scalar must be float [local_num_experts].");

    // allocate workspace for activation/gemm kernels (as the stock op does)
    at::Tensor gemm1_output = at::detail::empty_cuda(
        {max_num_padded_tokens_gemm1, intermediate_size / 2}, at::ScalarType::Float8_e4m3fn, device, std::nullopt);
    int64_t sf_size = tensorrt_llm::computeSwizzledLayoutSFSize(max_num_padded_tokens_gemm1, intermediate_size / 16);
    at::Tensor gemm1_output_scale
        = at::detail::empty_cuda({sf_size}, at::ScalarType::Float8_e4m3fn, device, std::nullopt);
    at::Tensor gemm2_output = at::detail::empty_cuda(
        {max_num_padded_tokens_gemm2, args.hidden_size}, at::ScalarType::BFloat16, device, std::nullopt);
    // Unused with do_finalize=false; allocated as the stock op allocates it.
    at::Tensor output
        = at::detail::empty_cuda({args.num_tokens, args.hidden_size}, at::ScalarType::BFloat16, device, std::nullopt);

    // setup workspace: the caller's routing tables where the stock op passes its routing kernel's outputs
    workspace.total_num_padded_tokens = total_num_padded_tokens.data_ptr<int>();
    workspace.total_max_padded_tokens = std::max(max_num_padded_tokens_gemm1, max_num_padded_tokens_gemm2);
    workspace.routing_expert_indexes = expert_indexes.data_ptr<int>();
    workspace.permuted_idx_size = total_num_padded_tokens.data_ptr<int>();
    workspace.expanded_idx_to_permuted_idx = expanded_idx_to_permuted_idx.data_ptr<int>();
    workspace.permuted_idx_to_token_idx = permuted_idx_to_token_idx.data_ptr<int>();
    workspace.expert_weights = topk_weights.data_ptr();
    workspace.cta_idx_xy_to_batch_idx = cta_idx_xy_to_batch_idx.data_ptr<int>();
    workspace.cta_idx_xy_to_mn_limit = cta_idx_xy_to_mn_limit.data_ptr<int>();
    workspace.num_non_exiting_ctas = num_non_exiting_ctas.data_ptr<int>();
    workspace.gemm1_output = gemm1_output.data_ptr();
    workspace.gemm1_output_scale = reinterpret_cast<float*>(gemm1_output_scale.data_ptr());
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.gemm2_output_scale = nullptr;
    args.output = output.data_ptr();
    args.output_scale = nullptr;
    args.output1_scales_scalar = output1_scales_scalar.data_ptr<float>();
    args.output1_scales_gate_scalar = output1_scales_gate_scalar.data_ptr<float>();
    args.output2_scales_scalar = output2_scales_scalar.data_ptr<float>();
    args.do_finalize = false;

    auto const workspace_sizes = moe_runner.getWorkspaceSizeInBytes(args, moeConfigIndex);
    at::Tensor workspace_fc1
        = at::detail::empty_cuda({std::get<0>(workspace_sizes)}, at::ScalarType::Char, device, std::nullopt);
    at::Tensor workspace_fc2
        = at::detail::empty_cuda({std::get<1>(workspace_sizes)}, at::ScalarType::Char, device, std::nullopt);
    workspace.bmm1_workspace = workspace_fc1.data_ptr();
    workspace.bmm2_workspace = workspace_fc2.data_ptr();
    auto const& moe_stream = at::cuda::getCurrentCUDAStream(hidden_states.get_device());
    moe_runner.run(args, workspace, hidden_states.get_device(), moe_stream, moeConfigIndex);

    return {gemm2_output, topk_weights, expanded_idx_to_permuted_idx};
}

// The routing kernel of run_fp4_block_scale_moe_runner for pre-routed ids (E2m1 activations, no routing logits, no
// routing bias), statement for statement, without FC13 / FC2: the same tables, allocated as that op allocates them
// for num_tokens = topk_ids.size(0) rows at tile tile_tokens_dim, written by the same Routing::Runner::run call.
// Returns {expanded_idx_to_permuted_idx, permuted_idx_to_token_idx, cta_idx_xy_to_batch_idx, cta_idx_xy_to_mn_limit,
// num_non_exiting_ctas, total_num_padded_tokens, expert_indexes}, the routing tables run_fp4_block_scale_moe_prerouted
// takes, so a caller can build the tables of an expert call before its activations exist.
std::vector<torch::Tensor> run_fp4_block_scale_moe_route(torch::Tensor const& topk_ids,
    torch::Tensor const& topk_weights, int64_t const num_experts, int64_t const top_k,
    std::optional<int64_t> const n_group, std::optional<int64_t> const topk_group, int64_t const local_expert_offset,
    int64_t const local_num_experts, std::optional<double> const routed_scaling_factor, int64_t const tile_tokens_dim,
    int64_t const routing_method_type)
{
    TORCH_CHECK(tensorrt_llm::common::isSM100Family(), "Only SM100f is supported by FP4 block scale MOE");
    TORCH_CHECK(tile_tokens_dim == 8 || tile_tokens_dim == 16 || tile_tokens_dim == 32 || tile_tokens_dim == 64
            || tile_tokens_dim == 128 || tile_tokens_dim == 256,
        "tile_tokens_dim must be 8, 16, 32, 64, 128, 256");
    TORCH_CHECK(topk_ids.scalar_type() == at::ScalarType::Int, "topk_ids must be int");
    TORCH_CHECK(topk_weights.scalar_type() == at::ScalarType::BFloat16, "topk_weights must be bfloat16.");
    TORCH_CHECK(topk_ids.dim() == 2, "topk_ids must be 2D.");
    TORCH_CHECK(topk_ids.sizes()[1] == top_k, "topk_ids dim1 must match top_k.");
    TORCH_CHECK(topk_weights.sizes() == topk_ids.sizes(), "topk_weights must have topk_ids' shape.");
    TORCH_CHECK(
        topk_ids.is_contiguous() && topk_weights.is_contiguous(), "topk_ids and topk_weights must be contiguous");
    TORCH_CHECK(topk_ids.device() == topk_weights.device(), "topk_ids and topk_weights must be on the same device");
    TORCH_CHECK(num_experts > top_k, "num_experts must be greater than top_k");
    TORCH_CHECK(num_experts <= 2048, "num_experts must be less than or equal to 2048");
    TORCH_CHECK(local_expert_offset >= 0 && local_expert_offset + local_num_experts <= num_experts,
        "the local expert window must lie inside num_experts");

    // As run_fp4_block_scale_moe_runner sets up its routing for pre-routed ids at dtype E2m1.
    auto const num_tokens = static_cast<int32_t>(topk_ids.sizes()[0]);
    auto const routing_device = topk_ids.device();
    at::Tensor num_tokens_per_expert
        = at::detail::empty_cuda({num_experts}, at::ScalarType::Int, routing_device, std::nullopt);
    int32_t max_num_padded_tokens
        = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::getMaxPermutedPaddedCount(
            num_tokens, top_k, local_num_experts, tile_tokens_dim);
    at::Tensor total_num_padded_tokens
        = at::empty({}, at::TensorOptions().device(routing_device).dtype(at::ScalarType::Int));
    at::Tensor expanded_idx_to_permuted_idx
        = at::detail::empty_cuda({num_tokens, top_k}, at::ScalarType::Int, routing_device, std::nullopt);
    at::Tensor permuted_idx_to_token_idx = at::detail::empty_cuda(
        {tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::getRouteMapAllocCount(max_num_padded_tokens)},
        at::ScalarType::Int, routing_device, std::nullopt);
    at::Tensor expert_indexes
        = at::detail::empty_cuda({num_tokens, top_k}, at::ScalarType::Int, routing_device, std::nullopt);
    int64_t const size_of_expert_count_histogram = std::max(num_experts * 2, int64_t(256 * 2));
    at::Tensor expert_count_histogram
        = at::detail::empty_cuda({size_of_expert_count_histogram}, at::ScalarType::Int, routing_device, std::nullopt);
    int32_t max_num_ctas = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::getMaxNumCtasInBatchDim(
        num_tokens, top_k, local_num_experts, tile_tokens_dim);
    at::Tensor cta_idx_xy_to_batch_idx
        = at::detail::empty_cuda({max_num_ctas}, at::ScalarType::Int, routing_device, std::nullopt);
    at::Tensor cta_idx_xy_to_mn_limit
        = at::detail::empty_cuda({max_num_ctas}, at::ScalarType::Int, routing_device, std::nullopt);
    at::Tensor num_non_exiting_ctas
        = at::empty({}, at::TensorOptions().device(routing_device).dtype(at::ScalarType::Int));

    tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::Runner routing_runner(tile_tokens_dim);
    auto const& stream = at::cuda::getCurrentCUDAStream(topk_ids.get_device());
    routing_runner.run(nullptr, nullptr, num_tokens, num_experts, top_k,
        /* num_fused_shared_expert */ 0, n_group.value_or(0), topk_group.value_or(0), local_expert_offset,
        local_num_experts, routed_scaling_factor.value_or(1.0), expert_indexes.data_ptr<int>(),
        expert_count_histogram.data_ptr<int>(), total_num_padded_tokens.data_ptr<int>(),
        expanded_idx_to_permuted_idx.data_ptr<int>(), nullptr, /*permuted_idx_to_expanded_idx.data_ptr<int>(),*/
        permuted_idx_to_token_idx.data_ptr<int>(), topk_weights.data_ptr(), static_cast<int32_t*>(topk_ids.data_ptr()),
        num_tokens_per_expert.data_ptr<int>(), cta_idx_xy_to_batch_idx.data_ptr<int>(),
        cta_idx_xy_to_mn_limit.data_ptr<int>(), num_non_exiting_ctas.data_ptr<int>(), btg::Dtype::E2m1,
        false /* use_routing_scales_on_input */, false /* use_deep_seek_fp8 */,
        static_cast<RoutingMethodType>(routing_method_type), stream, btg::Dtype::Bfloat16, btg::Dtype::Bfloat16);

    return {expanded_idx_to_permuted_idx, permuted_idx_to_token_idx, cta_idx_xy_to_batch_idx, cta_idx_xy_to_mn_limit,
        num_non_exiting_ctas, total_num_padded_tokens, expert_indexes};
}

// Wrapped the TRTLLM-Gen kernel runner in a Torch custom class to allow
// use with the torch workflow autotuner class.
class FP4BlockScaleMoeRunner : public torch::CustomClassHolder
{
private:
    using RunnerType = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::MoE::Runner;

public:
    explicit FP4BlockScaleMoeRunner(int64_t actType)
        // Update this as new cubins come in
        // Non-FineGrained cubins (sm100f, run on SM100/SM107) are tuned over these tiles. FineGrained
        // (sm107a) cubins exist for a subset; availability is discovered per tile at runtime.
        : mSupportedTileN{8, 16, 32, 64, 128, 256}
        , mActType{actType}
    {
    }

    // Returns nullptr (cached) when no cubin exists for that (tileN, useFineGrained).
    RunnerType* getRunnerOrNull(int32_t tileN, bool useFineGrained)
    {
        auto key = std::make_tuple(tileN, useFineGrained);
        auto it = mRunners.find(key);
        if (it == mRunners.end())
        {
            std::unique_ptr<RunnerType> runner;
            try
            {
                runner = std::make_unique<RunnerType>(mDtypeAct, mDtypeWeights, mUseDeepSeekFp8, tileN,
                    static_cast<tensorrt_llm::kernels::ActType>(mActType), useFineGrained);
            }
            catch (std::exception const& e)
            {
                TLLM_LOG_DEBUG("No %s FP4BlockScaleMoe runner for tileN=%d: %s",
                    useFineGrained ? "FineGrained" : "non-FineGrained", tileN, e.what());
            }
            it = mRunners.emplace(std::move(key), std::move(runner)).first;
        }
        return it->second.get();
    }

    RunnerType& getRunner(int32_t tileN, bool useFineGrained)
    {
        auto* runner = getRunnerOrNull(tileN, useFineGrained);
        TLLM_CHECK_WITH_INFO(runner != nullptr, "No %s FP4BlockScaleMoe runner available for tileN=%d",
            useFineGrained ? "FineGrained" : "non-FineGrained", tileN);
        return *runner;
    }

    // Tuned over the non-fine-grained tile set only: the fine-grained kernels are never profiled,
    // so they reuse the tuned tile with their own default config.
    [[nodiscard]] std::vector<std::vector<int64_t>> getValidConfigs(
        int64_t topK, int64_t hiddenSize, int64_t intermediateSize, int64_t numLocalExperts, int64_t numTokens)
    {
        auto chosen = computeSelectedTileN(mSupportedTileN, numTokens, topK, numLocalExperts);

        std::vector<std::vector<int64_t>> result;
        for (int32_t tileN : mSupportedTileN)
        {
            if (chosen.find(tileN) == chosen.end())
                continue;
            auto* nlRunner = getRunnerOrNull(tileN, /* useFineGrained */ false);
            if (nlRunner == nullptr)
                continue;
            for (auto cfg :
                nlRunner->getValidConfigIndices(topK, hiddenSize, intermediateSize, numLocalExperts, numTokens))
                result.push_back({static_cast<int64_t>(tileN), cfg});
        }
        return result;
    }

    [[nodiscard]] std::vector<torch::Tensor> run(torch::optional<torch::Tensor> const& routing_logits,
        torch::optional<torch::Tensor> const& routing_bias, torch::Tensor const& hidden_states,
        torch::Tensor const& hidden_states_scale, torch::Tensor const& gemm1_weights,
        torch::Tensor const& gemm1_weights_scale, std::optional<torch::Tensor> const& gemm1_bias,
        std::optional<torch::Tensor> const& gemm1_alpha, std::optional<torch::Tensor> const& gemm1_beta,
        std::optional<torch::Tensor> const& gemm1_clamp_limit, torch::Tensor const& gemm2_weights,
        torch::Tensor const& gemm2_weights_scale, std::optional<torch::Tensor> const& gemm2_bias,
        torch::Tensor const& output1_scales_scalar, torch::Tensor const& output1_scales_gate_scalar,
        torch::Tensor const& output2_scales_scalar, int64_t const num_experts, int64_t const top_k,
        std::optional<int64_t> const n_group, std::optional<int64_t> const topk_group, int64_t const intermediate_size,
        int64_t const local_expert_offset, int64_t const local_num_experts,
        std::optional<double> const routed_scaling_factor, int64_t const routing_method_type, bool const do_finalize,
        std::vector<int64_t> moeConfigIndex, torch::optional<torch::Tensor> const& topk_weights,
        torch::optional<torch::Tensor> const& topk_ids, torch::optional<torch::Tensor> const& output = torch::nullopt)
    {
        int64_t tileN = moeConfigIndex[0];
        int64_t config = moeConfigIndex[1];
        bool const useFineGrained = tensorrt_llm::common::getEnvUseFineGrainedSync();

        auto const num_tokens = hidden_states.sizes()[0];
        // 2x FP4 per byte element
        auto const hidden_size = 2 * hidden_states.sizes()[1];

        // No autotuner: select the tile and its default config from the full set.
        if (tileN == -1 || config == -1)
        {
            float const avg_tokens_per_expert = static_cast<float>(num_tokens * top_k) / local_num_experts;
            tileN = std::clamp(nextPowerOfTwo(avg_tokens_per_expert), mSupportedTileN.front(), mSupportedTileN.back());
            config
                = getRunner(tileN, /* useFineGrained */ false)
                      .getDefaultValidConfigIndex(top_k, hidden_size, intermediate_size, local_num_experts, num_tokens);
        }

        // Prefer the fine-grained runner for the tuned tile when it has a valid config for this shape.
        RunnerType* runner = nullptr;
        int64_t configToRun = config;
        if (useFineGrained)
        {
            auto* fineGrainedRunner = getRunnerOrNull(tileN, /* useFineGrained */ true);
            if (fineGrainedRunner != nullptr)
            {
                try
                {
                    configToRun = fineGrainedRunner->getDefaultValidConfigIndex(
                        top_k, hidden_size, intermediate_size, local_num_experts, num_tokens);
                    runner = fineGrainedRunner;
                }
                catch (std::exception const&)
                {
                    runner = nullptr; // no valid config for this shape; fall back to the tuned tactic
                }
            }
        }
        if (runner == nullptr)
        {
            runner = &getRunner(tileN, /* useFineGrained */ false);
            configToRun = config;
        }
        return run_fp4_block_scale_moe_runner(routing_logits, routing_bias, hidden_states, hidden_states_scale,
            gemm1_weights, gemm1_weights_scale, gemm1_bias, gemm1_alpha, gemm1_beta, gemm1_clamp_limit, gemm2_weights,
            gemm2_weights_scale, gemm2_bias, output1_scales_scalar, output1_scales_gate_scalar, output2_scales_scalar,
            num_experts, top_k, n_group, topk_group, intermediate_size, local_expert_offset, local_num_experts,
            routed_scaling_factor, tileN, routing_method_type, do_finalize, mDtypeElt, *runner, configToRun,
            topk_weights, topk_ids, output);
    }

    // run_moe (pre-routed ids, do_finalize=false) on caller-provided routing tables built for tile moeConfigIndex[0]
    // (see run_fp4_block_scale_moe_prerouted): the same tile, config and runner run_moe would use for
    // moeConfigIndex, including its fallback ([-1, -1]) and its fine-grained choice.
    [[nodiscard]] std::vector<torch::Tensor> runPrerouted(torch::Tensor const& hidden_states,
        torch::Tensor const& hidden_states_scale, torch::Tensor const& gemm1_weights,
        torch::Tensor const& gemm1_weights_scale, torch::Tensor const& gemm2_weights,
        torch::Tensor const& gemm2_weights_scale, torch::Tensor const& output1_scales_scalar,
        torch::Tensor const& output1_scales_gate_scalar, torch::Tensor const& output2_scales_scalar,
        torch::Tensor const& topk_ids, torch::Tensor const& topk_weights,
        torch::Tensor const& expanded_idx_to_permuted_idx, torch::Tensor const& permuted_idx_to_token_idx,
        torch::Tensor const& cta_idx_xy_to_batch_idx, torch::Tensor const& cta_idx_xy_to_mn_limit,
        torch::Tensor const& num_non_exiting_ctas, torch::Tensor const& total_num_padded_tokens,
        torch::Tensor const& expert_indexes, int64_t const num_experts, int64_t const top_k,
        int64_t const intermediate_size, int64_t const local_expert_offset, int64_t const local_num_experts,
        std::vector<int64_t> moeConfigIndex)
    {
        TORCH_CHECK(moeConfigIndex.size() == 2, "moeConfigIndex must be (tile_tokens_dim, config)");
        int64_t tileN = moeConfigIndex[0];
        int64_t config = moeConfigIndex[1];
        bool const useFineGrained = tensorrt_llm::common::getEnvUseFineGrainedSync();

        auto const num_tokens = hidden_states.sizes()[0];
        // 2x FP4 per byte element
        auto const hidden_size = 2 * hidden_states.sizes()[1];

        // No autotuner: select the tile and its default config from the full set (as run).
        if (tileN == -1 || config == -1)
        {
            float const avg_tokens_per_expert = static_cast<float>(num_tokens * top_k) / local_num_experts;
            tileN = std::clamp(nextPowerOfTwo(avg_tokens_per_expert), mSupportedTileN.front(), mSupportedTileN.back());
            config
                = getRunner(tileN, /* useFineGrained */ false)
                      .getDefaultValidConfigIndex(top_k, hidden_size, intermediate_size, local_num_experts, num_tokens);
        }

        // Prefer the fine-grained runner for the tile when it has a valid config for this shape (as run).
        RunnerType* runner = nullptr;
        int64_t configToRun = config;
        if (useFineGrained)
        {
            auto* fineGrainedRunner = getRunnerOrNull(tileN, /* useFineGrained */ true);
            if (fineGrainedRunner != nullptr)
            {
                try
                {
                    configToRun = fineGrainedRunner->getDefaultValidConfigIndex(
                        top_k, hidden_size, intermediate_size, local_num_experts, num_tokens);
                    runner = fineGrainedRunner;
                }
                catch (std::exception const&)
                {
                    runner = nullptr;
                }
            }
        }
        if (runner == nullptr)
        {
            runner = &getRunner(tileN, /* useFineGrained */ false);
            configToRun = config;
        }
        return run_fp4_block_scale_moe_prerouted(hidden_states, hidden_states_scale, gemm1_weights, gemm1_weights_scale,
            gemm2_weights, gemm2_weights_scale, output1_scales_scalar, output1_scales_gate_scalar,
            output2_scales_scalar, topk_ids, topk_weights, expanded_idx_to_permuted_idx, permuted_idx_to_token_idx,
            cta_idx_xy_to_batch_idx, cta_idx_xy_to_mn_limit, num_non_exiting_ctas, total_num_padded_tokens,
            expert_indexes, num_experts, top_k, intermediate_size, local_expert_offset, local_num_experts, tileN,
            *runner, configToRun);
    }

    // The config run_moe's fallback runs at tile tileN: the non-fine-grained runner's default for the shapes.
    [[nodiscard]] int64_t getDefaultConfig(int64_t tileN, int64_t topK, int64_t hiddenSize, int64_t intermediateSize,
        int64_t numLocalExperts, int64_t numTokens)
    {
        return getRunner(tileN, /* useFineGrained */ false)
            .getDefaultValidConfigIndex(topK, hiddenSize, intermediateSize, numLocalExperts, numTokens);
    }

    // Every config of tile tileN the runner accepts for the shapes. getValidConfigs offers only tiles near
    // numTokens * topK / numLocalExperts, as if every routed slot were local; under expert parallelism a caller may
    // pin a smaller tile, which the run path accepts.
    [[nodiscard]] std::vector<int64_t> getValidConfigsForTile(int64_t tileN, int64_t topK, int64_t hiddenSize,
        int64_t intermediateSize, int64_t numLocalExperts, int64_t numTokens)
    {
        auto* runner = getRunnerOrNull(tileN, /* useFineGrained */ false);
        if (runner == nullptr)
        {
            return {};
        }
        return runner->getValidConfigIndices(topK, hiddenSize, intermediateSize, numLocalExperts, numTokens);
    }

private:
    std::vector<int32_t> const mSupportedTileN;
    int64_t mActType;
    // Keyed on (tileN, useFineGrained); a null value means "no cubin for that combination".
    std::map<std::tuple<int32_t, bool>, std::unique_ptr<RunnerType>> mRunners;

    btg::Dtype mDtypeElt{btg::Dtype::E2m1};
    btg::Dtype mDtypeAct{btg::Dtype::E2m1};
    btg::Dtype mDtypeWeights{btg::Dtype::E2m1};
    bool mUseDeepSeekFp8{false};
};

// Wrapped the TRTLLM-Gen kernel runner in a Torch custom class to allow
// use with the torch workflow autotuner class.
class FP8FP4BlockScaleMoeRunner : public torch::CustomClassHolder
{
public:
    explicit FP8FP4BlockScaleMoeRunner(int64_t actType)
        // Update this as new cubins come in
        : mSupportedTileN{8, 16, 32, 64}
    {
        for (int tileN : mSupportedTileN)
        {
            mRunners.emplace(tileN,
                std::make_unique<RunnerType>(mDtypeAct, mDtypeWeights, mUseDeepSeekFp8, tileN,
                    static_cast<tensorrt_llm::kernels::ActType>(actType)));
        }
    }

    [[nodiscard]] std::vector<std::vector<int64_t>> getValidConfigs(
        int64_t topK, int64_t hiddenSize, int64_t intermediateSize, int64_t numLocalExperts, int64_t numTokens) const
    {
        // returns (tileN, config)
        std::vector<std::vector<int64_t>> tactics;
        for (auto& [tileN, runner] : mRunners)
        {
            auto chosen = computeSelectedTileN(mSupportedTileN, numTokens, topK, numLocalExperts);
            if (chosen.find(tileN) == chosen.end())
            {
                continue;
            }
            auto config_indices_per_runner
                = runner->getValidConfigIndices(topK, hiddenSize, intermediateSize, numLocalExperts, numTokens);
            for (auto cfg : config_indices_per_runner)
            {
                tactics.push_back({tileN, cfg});
            }
        }
        return tactics;
    }

    [[nodiscard]] std::vector<torch::Tensor> run(torch::optional<torch::Tensor> const& routing_logits,
        torch::optional<torch::Tensor> const& routing_bias, torch::Tensor const& hidden_states,
        torch::Tensor const& gemm1_weights, torch::Tensor const& gemm1_weights_scale,
        torch::Tensor const& gemm2_weights, torch::Tensor const& gemm2_weights_scale,
        torch::Tensor const& output1_scales_scalar, torch::Tensor const& output1_scales_gate_scalar,
        torch::Tensor const& output2_scales_scalar, int64_t const num_experts, int64_t const top_k,
        std::optional<int64_t> const n_group, std::optional<int64_t> const topk_group, int64_t const intermediate_size,
        int64_t const local_expert_offset, int64_t const local_num_experts,
        std::optional<double> const routed_scaling_factor, int64_t const routing_method_type, bool const do_finalize,
        std::vector<int64_t> moeConfigIndex, torch::optional<torch::Tensor> const& topk_weights,
        torch::optional<torch::Tensor> const& topk_ids, torch::optional<torch::Tensor> const& output = torch::nullopt)
    {
        // moeConfigIndex corresponds to pair (tileN, config)
        auto [tileN, config] = std::tie(moeConfigIndex[0], moeConfigIndex[1]);
        // Autotuner has requested a default or 'fallback' config index
        if (tileN == -1 || config == -1)
        {
            auto const num_tokens = hidden_states.sizes()[0];

            auto const hidden_size = hidden_states.sizes()[1];

            float const avg_tokens_per_expert = static_cast<float>(num_tokens * top_k) / local_num_experts;
            tileN = std::clamp(nextPowerOfTwo(avg_tokens_per_expert), mSupportedTileN.front(), mSupportedTileN.back());

            config = mRunners[tileN]->getDefaultValidConfigIndex(
                top_k, hidden_size, intermediate_size, local_num_experts, num_tokens);
        }

        return run_fp4_block_scale_moe_runner(routing_logits, routing_bias, hidden_states,
            std::nullopt /*hidden_states_scale*/, gemm1_weights, gemm1_weights_scale, std::nullopt, std::nullopt,
            std::nullopt, std::nullopt, gemm2_weights, gemm2_weights_scale, std::nullopt, output1_scales_scalar,
            output1_scales_gate_scalar, output2_scales_scalar, num_experts, top_k, n_group, topk_group,
            intermediate_size, local_expert_offset, local_num_experts, routed_scaling_factor, tileN,
            routing_method_type, do_finalize, mDtypeAct, *mRunners[tileN], config, topk_weights, topk_ids, output);
    }

private:
    using RunnerType = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::MoE::Runner;

    std::vector<int32_t> const mSupportedTileN;
    std::unordered_map<int32_t, std::unique_ptr<RunnerType>> mRunners;

    btg::Dtype mDtypeAct{btg::Dtype::E4m3};
    btg::Dtype mDtypeWeights{btg::Dtype::E2m1};
    bool mUseDeepSeekFp8{false};
};

namespace
{

// One FP4BlockScaleMoeRunner per activation type for the free prerouted ops (lazy, never destroyed).
FP4BlockScaleMoeRunner& preroutedRunner(int64_t actType)
{
    static std::mutex mutex;
    static std::map<int64_t, c10::intrusive_ptr<FP4BlockScaleMoeRunner>> runners;
    std::lock_guard<std::mutex> lock(mutex);
    auto& runner = runners[actType];
    if (!runner)
    {
        runner = c10::make_intrusive<FP4BlockScaleMoeRunner>(actType);
    }
    return *runner;
}

} // namespace

std::vector<torch::Tensor> fp4BlockScaleMoePrerouted(torch::Tensor const& hidden_states,
    torch::Tensor const& hidden_states_scale, torch::Tensor const& gemm1_weights,
    torch::Tensor const& gemm1_weights_scale, torch::Tensor const& gemm2_weights,
    torch::Tensor const& gemm2_weights_scale, torch::Tensor const& output1_scales_scalar,
    torch::Tensor const& output1_scales_gate_scalar, torch::Tensor const& output2_scales_scalar,
    torch::Tensor const& topk_ids, torch::Tensor const& topk_weights, torch::Tensor const& expanded_idx_to_permuted_idx,
    torch::Tensor const& permuted_idx_to_token_idx, torch::Tensor const& cta_idx_xy_to_batch_idx,
    torch::Tensor const& cta_idx_xy_to_mn_limit, torch::Tensor const& num_non_exiting_ctas,
    torch::Tensor const& total_num_padded_tokens, torch::Tensor const& expert_indexes, int64_t num_experts,
    int64_t top_k, int64_t intermediate_size, int64_t local_expert_offset, int64_t local_num_experts,
    int64_t tile_tokens_dim, int64_t config, int64_t act_type)
{
    return preroutedRunner(act_type).runPrerouted(hidden_states, hidden_states_scale, gemm1_weights,
        gemm1_weights_scale, gemm2_weights, gemm2_weights_scale, output1_scales_scalar, output1_scales_gate_scalar,
        output2_scales_scalar, topk_ids, topk_weights, expanded_idx_to_permuted_idx, permuted_idx_to_token_idx,
        cta_idx_xy_to_batch_idx, cta_idx_xy_to_mn_limit, num_non_exiting_ctas, total_num_padded_tokens, expert_indexes,
        num_experts, top_k, intermediate_size, local_expert_offset, local_num_experts, {tile_tokens_dim, config});
}

std::vector<torch::Tensor> fp4BlockScaleMoeRoute(torch::Tensor const& topk_ids, torch::Tensor const& topk_weights,
    int64_t num_experts, int64_t top_k, std::optional<int64_t> n_group, std::optional<int64_t> topk_group,
    int64_t local_expert_offset, int64_t local_num_experts, std::optional<double> routed_scaling_factor,
    int64_t tile_tokens_dim, int64_t routing_method_type)
{
    return run_fp4_block_scale_moe_route(topk_ids, topk_weights, num_experts, top_k, n_group, topk_group,
        local_expert_offset, local_num_experts, routed_scaling_factor, tile_tokens_dim, routing_method_type);
}

int64_t fp4BlockScaleMoeDefaultConfig(int64_t tile_tokens_dim, int64_t top_k, int64_t hidden_size,
    int64_t intermediate_size, int64_t local_num_experts, int64_t num_tokens, int64_t act_type)
{
    return preroutedRunner(act_type).getDefaultConfig(
        tile_tokens_dim, top_k, hidden_size, intermediate_size, local_num_experts, num_tokens);
}

std::vector<int64_t> fp4BlockScaleMoeValidConfigsForTile(int64_t tile_tokens_dim, int64_t top_k, int64_t hidden_size,
    int64_t intermediate_size, int64_t local_num_experts, int64_t num_tokens, int64_t act_type)
{
    return preroutedRunner(act_type).getValidConfigsForTile(
        tile_tokens_dim, top_k, hidden_size, intermediate_size, local_num_experts, num_tokens);
}

torch::Tensor shuffleMatrix(torch::Tensor matrix, torch::Tensor permuteIndices)
{
    return torch::index_select(matrix, 0, permuteIndices);
}

// See common::setFineGrainedSyncDisabledOverride.
void setFineGrainedSyncDisabledOverride(bool disabled)
{
    tensorrt_llm::common::setFineGrainedSyncDisabledOverride(disabled);
}

} // namespace torch_ext

TRTLLM_NAMESPACE_END

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.class_<tensorrt_llm::torch_ext::FP4BlockScaleMoeRunner>("FP4BlockScaleMoERunner")
        .def(torch::init<int64_t>())
        .def("get_valid_configs", &tensorrt_llm::torch_ext::FP4BlockScaleMoeRunner::getValidConfigs)
        .def("run_moe", &tensorrt_llm::torch_ext::FP4BlockScaleMoeRunner::run)
        .def("run_moe_prerouted", &tensorrt_llm::torch_ext::FP4BlockScaleMoeRunner::runPrerouted)
        .def("get_default_config", &tensorrt_llm::torch_ext::FP4BlockScaleMoeRunner::getDefaultConfig)
        .def("get_valid_configs_for_tile", &tensorrt_llm::torch_ext::FP4BlockScaleMoeRunner::getValidConfigsForTile);
    m.class_<tensorrt_llm::torch_ext::FP8FP4BlockScaleMoeRunner>("FP8FP4BlockScaleMoERunner")
        .def(torch::init<int64_t>())
        .def("get_valid_configs", &tensorrt_llm::torch_ext::FP8FP4BlockScaleMoeRunner::getValidConfigs)
        .def("run_moe", &tensorrt_llm::torch_ext::FP8FP4BlockScaleMoeRunner::run);
    m.def("set_fine_grained_sync_disabled_override(bool disabled) -> ()",
        &tensorrt_llm::torch_ext::setFineGrainedSyncDisabledOverride);
    // FC13 / FC2 of the FP4 block-scale MoE on caller-provided routing tables (run_fp4_block_scale_moe_prerouted),
    // through one FP4BlockScaleMoERunner per act_type; (tile_tokens_dim, config) as run_moe takes them.
    m.def(
        "fp4_block_scale_moe_prerouted(Tensor hidden_states, Tensor hidden_states_scale, Tensor gemm1_weights, "
        "Tensor gemm1_weights_scale, Tensor gemm2_weights, Tensor gemm2_weights_scale, Tensor output1_scales_scalar, "
        "Tensor output1_scales_gate_scalar, Tensor output2_scales_scalar, Tensor topk_ids, Tensor topk_weights, "
        "Tensor expanded_idx_to_permuted_idx, Tensor permuted_idx_to_token_idx, Tensor cta_idx_xy_to_batch_idx, "
        "Tensor cta_idx_xy_to_mn_limit, Tensor num_non_exiting_ctas, Tensor total_num_padded_tokens, "
        "Tensor expert_indexes, int num_experts, int top_k, int intermediate_size, int local_expert_offset, "
        "int local_num_experts, int tile_tokens_dim, int config, int act_type) -> Tensor[]",
        &tensorrt_llm::torch_ext::fp4BlockScaleMoePrerouted);
    // The routing tables fp4_block_scale_moe_prerouted takes, written by the stock op's routing kernel for pre-routed
    // ids (run_fp4_block_scale_moe_route) at tile tile_tokens_dim.
    m.def(
        "fp4_block_scale_moe_route(Tensor topk_ids, Tensor topk_weights, int num_experts, int top_k, int? n_group, "
        "int? topk_group, int local_expert_offset, int local_num_experts, float? routed_scaling_factor, "
        "int tile_tokens_dim, int routing_method_type) -> Tensor[]",
        &tensorrt_llm::torch_ext::fp4BlockScaleMoeRoute);
    m.def(
        "fp4_block_scale_moe_default_config(int tile_tokens_dim, int top_k, int hidden_size, int intermediate_size, "
        "int local_num_experts, int num_tokens, int act_type) -> int",
        &tensorrt_llm::torch_ext::fp4BlockScaleMoeDefaultConfig);
    m.def(
        "fp4_block_scale_moe_valid_configs_for_tile(int tile_tokens_dim, int top_k, int hidden_size, "
        "int intermediate_size, int local_num_experts, int num_tokens, int act_type) -> int[]",
        &tensorrt_llm::torch_ext::fp4BlockScaleMoeValidConfigsForTile);
}

// Accepts both CPU and CUDA tensors
static auto shuffle_matrix
    = torch::RegisterOperators("trtllm::shuffle_matrix", &tensorrt_llm::torch_ext::shuffleMatrix);
