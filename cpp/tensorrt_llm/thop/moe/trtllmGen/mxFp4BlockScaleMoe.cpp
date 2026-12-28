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

#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/kernels/moe/trtllmGen/runner.h"
#include "tensorrt_llm/kernels/quantization.h"
#include "tensorrt_llm/runtime/torchUtils.h"
#include "tensorrt_llm/thop/thUtils.h"
#include <ATen/cuda/EmptyTensor.h>
#include <ATen/ops/index_select.h>
#include <c10/util/Exception.h>
#include <cstdint>
#include <memory>
#include <optional>

TRTLLM_NAMESPACE_BEGIN

namespace torch_ext
{
namespace btg = batchedGemm::trtllm::gen;
using tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::RoutingMethodType;
using MoeRunnerType = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::MoE::Runner;
using tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::computeSelectedTileN;

// The routing kernel's int32 outputs for the given topk_ids, computed by the caller (local experts numbered from 0);
// when supplied, the routing kernel is not launched.
struct MxPreRoutedBuffers
{
    torch::Tensor expanded_idx_to_permuted_idx; //!< [num_tokens * top_k]
    torch::Tensor permuted_idx_to_token_idx;    //!< >= getRouteMapAllocCount(max permuted padded count)
    torch::Tensor cta_idx_xy_to_batch_idx;      //!< >= getMaxNumCtasInBatchDim(...)
    torch::Tensor cta_idx_xy_to_mn_limit;       //!< >= getMaxNumCtasInBatchDim(...)
    torch::Tensor num_non_exiting_ctas;         //!< [1]
    torch::Tensor total_num_padded_tokens;      //!< [1]
};

// Returns {output}; un-finalized {gemm2 output, expert weights, expanded -> permuted index}; fc1_only, leaving FC2 to
// the caller, {gemm1 output, its scales, those three, CTA -> batch, CTA -> row limit, number of CTAs}.
std::vector<torch::Tensor> run_mxe2m1_block_scale_moe(torch::optional<torch::Tensor> const& routing_logits,
    torch::optional<torch::Tensor> const& routing_bias, torch::Tensor const& hidden_states,
    std::optional<torch::Tensor> const& hidden_states_scale, torch::Tensor const& gemm1_weights,
    torch::Tensor const& gemm1_weights_scale, std::optional<torch::Tensor> const& gemm1_bias,
    std::optional<torch::Tensor> const& gemm1_alpha, std::optional<torch::Tensor> const& gemm1_beta,
    std::optional<torch::Tensor> const& gemm1_clamp_limit, torch::Tensor const& gemm2_weights,
    torch::Tensor const& gemm2_weights_scale, std::optional<torch::Tensor> const& gemm2_bias,
    std::optional<torch::Tensor> const& output1_scale_scalar,
    std::optional<torch::Tensor> const& output1_scale_gate_scalar,
    std::optional<torch::Tensor> const& output2_scale_scalar, int64_t const num_experts, int64_t const top_k,
    std::optional<int64_t> const n_group, std::optional<int64_t> const topk_group, int64_t const intermediate_size,
    std::optional<int64_t> const valid_hidden_size, std::optional<int64_t> const valid_intermediate_size,
    int64_t const local_expert_offset, int64_t const local_num_experts,
    std::optional<double> const routed_scaling_factor, int64_t const tile_tokens_dim, int64_t const routing_method_type,
    btg::Dtype const dtype, MoeRunnerType& moe_runner, int64_t moeConfigIndex,
    torch::optional<torch::Tensor> const& topk_weights, torch::optional<torch::Tensor> const& topk_ids,
    torch::optional<torch::Tensor> const& out_tensor, bool const do_finalize = true,
    MxPreRoutedBuffers const* prerouted = nullptr, bool const fc1_only = false)
{
    TORCH_CHECK(tensorrt_llm::common::isSM100Family(), "Only SM100f is supported by MXFP4 block scale MOE");
    TORCH_CHECK(!fc1_only || (!do_finalize && !out_tensor.has_value() && dtype == btg::Dtype::MxE4m3),
        "fc1_only requires do_finalize == false and MxE4m3 activations.");
    TORCH_CHECK(do_finalize || !out_tensor.has_value(), "out_tensor is only supported when do_finalize=true.");
    TORCH_CHECK(tile_tokens_dim == 8 || tile_tokens_dim == 16 || tile_tokens_dim == 32 || tile_tokens_dim == 64
            || tile_tokens_dim == 128 || tile_tokens_dim == 256,
        "tile_tokens_dim must be 8, 16, 32, 64, 128, 256");

    if (topk_ids.has_value() && topk_weights.has_value())
    {
        TORCH_CHECK(topk_ids.value().scalar_type() == at::ScalarType::Int, "topk_ids must be int.");
        TORCH_CHECK(topk_weights.value().scalar_type() == at::ScalarType::BFloat16, "topk_weights must be bfloat.");
        TORCH_CHECK(topk_ids.value().dim() == 2, "topk_ids must be 2D.");
        TORCH_CHECK(topk_weights.value().dim() == 2, "topk_weights must be 2D.");
        TORCH_CHECK(
            topk_ids.value().sizes()[0] == hidden_states.sizes()[0], "topk_ids dim0 must match hidden_states dim0.");
        TORCH_CHECK(topk_ids.value().sizes()[1] == top_k, "topk_ids dim1 must match top_k.");
        TORCH_CHECK(topk_weights.value().sizes()[0] == hidden_states.sizes()[0],
            "topk_weights dim0 must match hidden_states dim0.");
        TORCH_CHECK(topk_weights.value().sizes()[1] == top_k, "topk_weights dim1 must match top_k.");
    }
    else if (routing_logits.has_value())
    {
        TORCH_CHECK(routing_logits.value().scalar_type() == at::ScalarType::BFloat16
                || routing_logits.value().scalar_type() == at::ScalarType::Float,
            "routing_logits must be bfloat16 or float32");

        TORCH_CHECK(routing_logits.value().dim() == 2, "routing_logits must be 2D.");
        TORCH_CHECK(routing_logits.value().sizes()[1] == num_experts, "routing_logits dim1 must match num_experts.");
    }
    else
    {
        TORCH_CHECK(false, "routing_logits or (topk_ids and topk_weights) must be provided.");
    }

    if (topk_ids.has_value() && topk_weights.has_value() && routing_logits.has_value())
    {
        TLLM_LOG_DEBUG(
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

    TORCH_CHECK(num_experts > top_k, "num_experts must be greater than top_k");

    // If both routing inputs are provided, they must be on the same device
    if (routing_logits.has_value() && topk_ids.has_value())
    {
        TORCH_CHECK(
            routing_logits->device() == topk_ids->device(), "routing_logits and topk_ids must be on the same device");
    }

    tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::MoE::MoERunnerArgs args;
    tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::MoE::MoEWorkspace workspace;

    // setup args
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
    args.gemm2_weights = gemm2_weights.data_ptr();
    args.gemm2_weights_scale = gemm2_weights_scale.data_ptr();
    args.gemm1_bias = gemm1_bias.has_value() ? gemm1_bias.value().data_ptr<float>() : nullptr;
    args.gemm1_alpha = gemm1_alpha.has_value() ? gemm1_alpha.value().data_ptr<float>() : nullptr;
    args.gemm1_beta = gemm1_beta.has_value() ? gemm1_beta.value().data_ptr<float>() : nullptr;
    args.gemm1_clamp_limit = gemm1_clamp_limit.has_value() ? gemm1_clamp_limit.value().data_ptr<float>() : nullptr;
    args.gemm2_bias = gemm2_bias.has_value() ? gemm2_bias.value().data_ptr<float>() : nullptr;
    args.output1_scales_scalar
        = output1_scale_scalar.has_value() ? output1_scale_scalar.value().data_ptr<float>() : nullptr;
    args.output1_scales_gate_scalar
        = output1_scale_gate_scalar.has_value() ? output1_scale_gate_scalar.value().data_ptr<float>() : nullptr;
    args.output2_scales_scalar
        = output2_scale_scalar.has_value() ? output2_scale_scalar.value().data_ptr<float>() : nullptr;
    args.num_tokens = hidden_states.sizes()[0];
    args.num_experts = num_experts;
    // Hidden dimension input of MoE block. It might be padded.
    args.hidden_size = hidden_states.sizes()[1];
    args.output_hidden_size = valid_hidden_size.has_value()
        ? tensorrt_llm::common::roundUp(valid_hidden_size.value(), 128)
        : args.hidden_size;
    // Unpadded size.
    args.valid_hidden_size = valid_hidden_size;
    args.top_k = top_k;
    args.n_group = n_group.value_or(0);
    args.topk_group = topk_group.value_or(0);
    args.local_expert_offset = local_expert_offset;
    args.local_num_experts = local_num_experts;
    args.routed_scaling_factor = routed_scaling_factor.value_or(1.0);
    args.intermediate_size = intermediate_size;
    args.valid_intermediate_size = valid_intermediate_size;

    // allocate workspace for routing kernel
    if (routing_logits.has_value() && topk_ids.has_value())
    {
        TORCH_CHECK(routing_logits.value().device() == topk_ids.value().device(),
            "routing_logits and topk_ids must be on the same device");
    }
    auto routing_device = routing_logits.has_value() ? routing_logits.value().device() : topk_ids.value().device();
    at::Tensor num_tokens_per_expert
        = at::detail::empty_cuda({num_experts}, at::ScalarType::Int, routing_device, std::nullopt);
    int32_t max_num_padded_tokens
        = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::getMaxPermutedPaddedCount(
            args.num_tokens, top_k, num_experts, tile_tokens_dim);
    int32_t max_num_padded_tokens_gemm1
        = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::maybeGetMinTokenCount(
            max_num_padded_tokens, args.intermediate_size, btg::dtypeGetNumBits(args.mDtypeElt));
    int32_t max_num_padded_tokens_gemm2
        = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::maybeGetMinTokenCount(
            max_num_padded_tokens, args.hidden_size, btg::dtypeGetNumBits(args.mDtypeOut));
    int64_t const route_map_alloc_count
        = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::getRouteMapAllocCount(max_num_padded_tokens);
    int32_t const max_num_ctas = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::Routing::getMaxNumCtasInBatchDim(
        args.num_tokens, args.top_k, args.num_experts, tile_tokens_dim);
    if (prerouted != nullptr)
    {
        auto check = [&hidden_states](torch::Tensor const& t, int64_t min_numel, char const* name)
        {
            TORCH_CHECK(t.is_cuda() && t.scalar_type() == at::ScalarType::Int && t.is_contiguous(), name,
                " must be a contiguous int32 CUDA tensor.");
            TORCH_CHECK(t.device() == hidden_states.device(), name, " must be on the device of hidden_states.");
            TORCH_CHECK(t.numel() >= min_numel, name, " has ", t.numel(), " elements, needs ", min_numel, ".");
        };
        TORCH_CHECK(topk_ids.has_value() && topk_weights.has_value() && !routing_logits.has_value(),
            "pre-routed buffers require topk_ids, topk_weights and no routing_logits.");
        TORCH_CHECK(args.local_num_experts == args.num_experts && args.local_expert_offset == 0,
            "pre-routed buffers require the problem to be run with all experts local (EP: local numbering).");
        check(prerouted->expanded_idx_to_permuted_idx, args.num_tokens * args.top_k, "expanded_idx_to_permuted_idx");
        check(prerouted->permuted_idx_to_token_idx, route_map_alloc_count, "permuted_idx_to_token_idx");
        check(prerouted->cta_idx_xy_to_batch_idx, max_num_ctas, "cta_idx_xy_to_batch_idx");
        check(prerouted->cta_idx_xy_to_mn_limit, max_num_ctas, "cta_idx_xy_to_mn_limit");
        check(prerouted->num_non_exiting_ctas, 1, "num_non_exiting_ctas");
        check(prerouted->total_num_padded_tokens, 1, "total_num_padded_tokens");
    }
    at::Tensor total_num_padded_tokens = prerouted != nullptr
        ? prerouted->total_num_padded_tokens
        : at::empty({}, at::TensorOptions().device(routing_device).dtype(at::ScalarType::Int));
    at::Tensor expanded_idx_to_permuted_idx = prerouted != nullptr
        ? prerouted->expanded_idx_to_permuted_idx.narrow(0, 0, args.num_tokens * args.top_k)
        : at::Tensor(
            at::detail::empty_cuda({args.num_tokens * args.top_k}, at::ScalarType::Int, routing_device, std::nullopt));

    // Sized via getRouteMapAllocCount: the gemm1 cubins read one element past the end of the route
    // map, see the comment on that helper.
    at::Tensor permuted_idx_to_token_idx = prerouted != nullptr
        ? prerouted->permuted_idx_to_token_idx
        : at::Tensor(
            at::detail::empty_cuda({route_map_alloc_count}, at::ScalarType::Int, routing_device, std::nullopt));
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
    at::Tensor expert_weights = topk_weights.has_value()
        ? topk_weights.value()
        : at::Tensor(at::detail::empty_cuda(
            {args.num_tokens, args.top_k}, expert_weights_scalar_type, routing_device, std::nullopt));
    at::Tensor expert_indexes
        = at::detail::empty_cuda({args.num_tokens, args.top_k}, at::ScalarType::Int, routing_device, std::nullopt);

    int64_t const size_of_expert_count_histogram = std::max(num_experts * 2, int64_t(256 * 2));
    at::Tensor expert_count_histogram
        = at::detail::empty_cuda({size_of_expert_count_histogram}, at::ScalarType::Int, routing_device, std::nullopt);
    void* expert_weights_ptr = expert_weights.data_ptr();

    int32_t const sf_block_size = 32;
    TORCH_CHECK(args.valid_hidden_size.value_or(args.hidden_size) % sf_block_size == 0,
        "valid_hidden_size must be a multiple of 32.");
    // allocate workspace for activation/gemm/finalize kernels
    auto const gemm1_output_type
        = dtype == btg::Dtype::Bfloat16 ? at::ScalarType::BFloat16 : at::ScalarType::Float8_e4m3fn;
    at::Tensor gemm1_output = at::detail::empty_cuda(
        {max_num_padded_tokens_gemm1, intermediate_size}, gemm1_output_type, routing_device, std::nullopt);

    std::optional<at::Tensor> gemm1_output_scale;
    if (dtype == btg::Dtype::MxE4m3)
    {
        int64_t sf_size
            = tensorrt_llm::computeSwizzledLayoutSFSize(max_num_padded_tokens_gemm1, intermediate_size / sf_block_size);
        gemm1_output_scale = at::detail::empty_cuda({sf_size}, SF_DTYPE, routing_device, std::nullopt);
    }

    at::Tensor gemm2_output = at::detail::empty_cuda(
        {max_num_padded_tokens_gemm2, args.hidden_size}, at::ScalarType::BFloat16, routing_device, std::nullopt);

    at::Tensor cta_idx_xy_to_batch_idx = prerouted != nullptr
        ? prerouted->cta_idx_xy_to_batch_idx
        : at::Tensor(at::detail::empty_cuda({max_num_ctas}, at::ScalarType::Int, routing_device, std::nullopt));
    at::Tensor cta_idx_xy_to_mn_limit = prerouted != nullptr
        ? prerouted->cta_idx_xy_to_mn_limit
        : at::Tensor(at::detail::empty_cuda({max_num_ctas}, at::ScalarType::Int, routing_device, std::nullopt));
    at::Tensor num_non_exiting_ctas = prerouted != nullptr
        ? prerouted->num_non_exiting_ctas
        : at::empty({}, at::TensorOptions().device(routing_device).dtype(at::ScalarType::Int));

    // FIXME: check shape
    TORCH_CHECK(dtype == btg::Dtype::MxE4m3 || dtype == btg::Dtype::Bfloat16 || dtype == btg::Dtype::E4m3,
        "dtype must be MxE4m3 or Bfloat16 or E4m3.");
    if (dtype == btg::Dtype::MxE4m3)
    {
        TORCH_CHECK(hidden_states_scale.has_value(), "hidden_states_scale must be provided for MxE4m3.");
    }
    else
    {
        TORCH_CHECK(
            !hidden_states_scale.has_value(), "hidden_states_scale must not be provided for Bfloat16 and E4m3.");
    }

    //
    // TopK routing
    //

    if (prerouted == nullptr)
    {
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
    }

    //
    // FC13 (gemm1) + FC2 (gemm2)
    //

    if (dtype == btg::Dtype::MxE4m3 || dtype == btg::Dtype::E4m3)
    {
        TORCH_CHECK(hidden_states.scalar_type() == at::ScalarType::Float8_e4m3fn,
            "hidden_states must be Float8_e4m3fn, got %s.", c10::toString(hidden_states.scalar_type()));
    }
    else
    {
        TORCH_CHECK(hidden_states.scalar_type() == at::ScalarType::BFloat16, "hidden_states must be BFloat16, got %s.",
            c10::toString(hidden_states.scalar_type()));
    }
    if (dtype == btg::Dtype::MxE4m3)
    {
        TORCH_CHECK(hidden_states_scale->scalar_type() == SF_DTYPE, "hidden_states_scale must be UInt8, got %s.",
            c10::toString(hidden_states_scale->scalar_type()));

        TORCH_CHECK(hidden_states_scale->dim() == 1, "hidden_states_scale must be 1D.");
        TORCH_CHECK(hidden_states_scale->sizes()[0]
                == tensorrt_llm::computeLinearLayoutSFSize(args.num_tokens, args.hidden_size / sf_block_size),
            "hidden_states_scale has incorrect size");
    }

    TORCH_CHECK(gemm1_weights.scalar_type() == FLOAT4_E2M1X2, "gemm1_weights must be byte, got %s.",
        c10::toString(gemm1_weights.scalar_type()));

    TORCH_CHECK(gemm1_weights.dim() == 3, "gemm1_weights must be 3D.");
    TORCH_CHECK(gemm1_weights.sizes()[1] % 2 == 0, "the second dimension of weights must be even.");
    TORCH_CHECK(2 * intermediate_size == gemm1_weights.sizes()[1],
        "intermediate_size has incorrect dim 1 (lhs = ", 2 * intermediate_size, ", rhs = ", gemm1_weights.sizes()[1],
        ")");
    // The actual shape of the weights[2] is 2 times larger than and hidden_states[1]
    // due to the fact that 2 e2m1 are packed into 1 byte for FP4 weights.
    TORCH_CHECK(gemm1_weights.sizes()[2] * 2 == hidden_states.sizes()[1],
        "the third dimension of weights must be equal to hidden_size (lhs = ", gemm1_weights.sizes()[2] * 2,
        ", rhs = ", hidden_states.sizes()[1], ")");

    TORCH_CHECK(gemm1_weights_scale.scalar_type() == SF_DTYPE, "gemm1_weights_scale must be UInt8, got %s.",
        c10::toString(gemm1_weights_scale.scalar_type()));

    TORCH_CHECK(gemm1_weights_scale.dim() == 3, "gemm1_weights_scale must be 3D.");
    TORCH_CHECK(gemm1_weights_scale.sizes()[0] == local_num_experts, "gemm1_weights_scale has incorrect dim 0.");
    TORCH_CHECK(intermediate_size % sf_block_size == 0, "the second dimension of weights must be a multiple of 32.");
    TORCH_CHECK(gemm1_weights_scale.sizes()[1] == 2 * intermediate_size, "gemm1_weights_scale has incorrect dim 1.");
    TORCH_CHECK(gemm1_weights_scale.sizes()[2] == args.hidden_size / sf_block_size,
        "gemm1_weights_scale has incorrect dim 2 (lhs = ", gemm1_weights_scale.sizes()[2],
        ", rhs = ", args.hidden_size / sf_block_size, ")");

    if (gemm1_bias.has_value())
    {
        TORCH_CHECK(gemm1_bias.value().scalar_type() == at::ScalarType::Float, "gemm1_bias must be float, got %s.",
            c10::toString(gemm1_bias.value().scalar_type()));
        TORCH_CHECK(gemm1_bias.value().dim() == 2, "gemm1_bias must be 2D.");
        TORCH_CHECK(gemm1_bias.value().sizes()[0] == local_num_experts, "gemm1_bias has incorrect dim 0.");
        TORCH_CHECK(gemm1_bias.value().sizes()[1] == 2 * intermediate_size, "gemm1_bias has incorrect dim 1.");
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

    TORCH_CHECK(gemm2_weights.scalar_type() == FLOAT4_E2M1X2, "gemm2_weights must be byte, got %s.",
        c10::toString(gemm2_weights.scalar_type()));

    TORCH_CHECK(gemm2_weights.dim() == 3, "gemm2_weights must be 3D.");
    // / 2 to compensate for the fact that we pack 2 e2m1 into 1 byte.
    TORCH_CHECK(gemm2_weights.sizes()[2] == intermediate_size / 2,
        "the third dimension of weights must be equal to intermediate_size.");

    TORCH_CHECK(gemm2_weights_scale.scalar_type() == SF_DTYPE, "gemm2_weights_scale must be UInt8, got %s.",
        c10::toString(gemm2_weights_scale.scalar_type()));

    TORCH_CHECK(gemm2_weights_scale.dim() == 3, "gemm2_weights_scale must be 3D.");
    TORCH_CHECK(gemm2_weights_scale.sizes()[0] == local_num_experts, "gemm2_weights_scale has incorrect dim 0.");
    TORCH_CHECK(gemm2_weights_scale.sizes()[1] == args.output_hidden_size,
        "gemm2_weights_scale has incorrect dim 1. (lhs = ", gemm2_weights_scale.sizes()[1],
        ", rhs = ", args.output_hidden_size, ")");
    TORCH_CHECK(gemm2_weights_scale.sizes()[2] == intermediate_size / sf_block_size,
        "gemm2_weights_scale has incorrect dim 2.");

    if (gemm2_bias.has_value())
    {
        TORCH_CHECK(gemm2_bias.value().scalar_type() == at::ScalarType::Float, "gemm2_bias must be float, got %s.",
            c10::toString(gemm2_bias.value().scalar_type()));
        TORCH_CHECK(gemm2_bias.value().dim() == 2, "gemm2_bias must be 2D.");
        TORCH_CHECK(gemm2_bias.value().sizes()[0] == local_num_experts, "gemm2_bias has incorrect dim 0.");
        TORCH_CHECK(gemm2_bias.value().sizes()[1] == args.output_hidden_size,
            "gemm2_bias has incorrect dim 1 (lhs = ", gemm2_bias.value().sizes()[1],
            ", rhs = ", args.output_hidden_size, ")");
    }

    if (dtype == btg::Dtype::E4m3)
    {
        TORCH_CHECK(output1_scale_scalar.has_value(), "output1_scale_scalar must be provided for MxE4m3.");
        TORCH_CHECK(output1_scale_gate_scalar.has_value(), "output1_scale_gate_scalar must be provided for MxE4m3.");
        TORCH_CHECK(output2_scale_scalar.has_value(), "output2_scale_scalar must be provided for MxE4m3.");

        TORCH_CHECK(
            output1_scale_scalar->scalar_type() == at::ScalarType::Float, "output1_scales_scalar must be float.");
        TORCH_CHECK(output1_scale_scalar->dim() == 1, "output1_scales_scalar must be 1D.");
        TORCH_CHECK(
            output1_scale_scalar->sizes()[0] == local_num_experts, "output1_scales_scalar has incorrect dim 0.");

        TORCH_CHECK(output1_scale_gate_scalar->scalar_type() == at::ScalarType::Float,
            "output1_scales_gate_scalar must be float.");
        TORCH_CHECK(output1_scale_gate_scalar->dim() == 1, "output1_scales_gate_scalar must be 1D.");
        TORCH_CHECK(output1_scale_gate_scalar->sizes()[0] == local_num_experts,
            "output1_scales_gate_scalar has incorrect dim 0.");

        TORCH_CHECK(
            output2_scale_scalar->scalar_type() == at::ScalarType::Float, "output2_scales_scalar must be float.");
        TORCH_CHECK(output2_scale_scalar->dim() == 1, "output2_scales_scalar must be 1D.");
        TORCH_CHECK(
            output2_scale_scalar->sizes()[0] == local_num_experts, "output2_scales_scalar has incorrect dim 0.");
    }

    // allocate or use provided output
    at::Tensor output;
    if (out_tensor.has_value())
    {
        TORCH_CHECK(out_tensor->scalar_type() == at::ScalarType::BFloat16, "out_tensor must be bfloat16.");
        TORCH_CHECK(out_tensor->dim() == 2, "out_tensor must be 2D.");
        TORCH_CHECK(out_tensor->sizes()[0] == args.num_tokens
                && out_tensor->sizes()[1] == args.valid_hidden_size.value_or(args.hidden_size),
            "out_tensor has incorrect shape.");
        TORCH_CHECK(out_tensor->device() == hidden_states.device(), "out_tensor must be on the same device as inputs.");
        output = out_tensor.value();
    }
    else
    {
        output = at::detail::empty_cuda({args.num_tokens, args.valid_hidden_size.value_or(args.hidden_size)},
            at::ScalarType::BFloat16, hidden_states.device(), std::nullopt);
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
    workspace.gemm1_output_scale
        = gemm1_output_scale.has_value() ? reinterpret_cast<float*>(gemm1_output_scale->data_ptr()) : nullptr;

    // gemm2 intermediate ws
    workspace.gemm2_output = gemm2_output.data_ptr();
    workspace.gemm2_output_scale = nullptr;
    args.output = output.data_ptr();
    args.output_scale = nullptr;
    args.do_finalize = do_finalize;
    args.skip_gemm2 = fc1_only;

    auto workspace_sizes = moe_runner.getWorkspaceSizeInBytes(args, moeConfigIndex);
    at::Tensor workspace_fc1 = at::detail::empty_cuda(
        {std::get<0>(workspace_sizes)}, at::ScalarType::Char, hidden_states.device(), std::nullopt);
    at::Tensor workspace_fc2 = at::detail::empty_cuda(
        {std::get<1>(workspace_sizes)}, at::ScalarType::Char, hidden_states.device(), std::nullopt);
    workspace.bmm1_workspace = workspace_fc1.data_ptr();
    workspace.bmm2_workspace = workspace_fc2.data_ptr();
    auto const& moe_stream = at::cuda::getCurrentCUDAStream(hidden_states.get_device());
    moe_runner.run(args, workspace, hidden_states.get_device(), moe_stream, moeConfigIndex);
    if (fc1_only)
    {
        return {gemm1_output, gemm1_output_scale.value(), gemm2_output, expert_weights, expanded_idx_to_permuted_idx,
            cta_idx_xy_to_batch_idx, cta_idx_xy_to_mn_limit, num_non_exiting_ctas};
    }
    if (!do_finalize)
    {
        return {gemm2_output, expert_weights, expanded_idx_to_permuted_idx};
    }
    return {output};
}

torch::Tensor dtype_mxe2m1_block_scale_moe_runner(torch::optional<torch::Tensor> const& routing_logits,
    torch::optional<torch::Tensor> const& routing_bias, torch::Tensor const& hidden_states,
    std::optional<torch::Tensor> const& hidden_states_scale, torch::Tensor const& gemm1_weights,
    torch::Tensor const& gemm1_weights_scale, std::optional<torch::Tensor> const& gemm1_bias,
    std::optional<torch::Tensor> const& gemm1_alpha, std::optional<torch::Tensor> const& gemm1_beta,
    std::optional<torch::Tensor> const& gemm1_clamp_limit, torch::Tensor const& gemm2_weights,
    torch::Tensor const& gemm2_weights_scale, std::optional<torch::Tensor> const& gemm2_bias,
    std::optional<torch::Tensor> const& output1_scale_scalar,
    std::optional<torch::Tensor> const& output1_scale_gate_scalar,
    std::optional<torch::Tensor> const& output2_scale_scalar, int64_t const num_experts, int64_t const top_k,
    std::optional<int64_t> const n_group, std::optional<int64_t> const topk_group, int64_t const intermediate_size,
    std::optional<int64_t> const valid_hidden_size, std::optional<int64_t> const valid_intermediate_size,
    int64_t const local_expert_offset, int64_t const local_num_experts,
    std::optional<double> const routed_scaling_factor, int64_t const tile_tokens_dim, int64_t const routing_method_type,
    btg::Dtype const dtype, MoeRunnerType& moe_runner, int64_t moeConfigIndex,
    torch::optional<torch::Tensor> const& topk_weights, torch::optional<torch::Tensor> const& topk_ids,
    torch::optional<torch::Tensor> const& out_tensor)
{
    return run_mxe2m1_block_scale_moe(routing_logits, routing_bias, hidden_states, hidden_states_scale, gemm1_weights,
        gemm1_weights_scale, gemm1_bias, gemm1_alpha, gemm1_beta, gemm1_clamp_limit, gemm2_weights, gemm2_weights_scale,
        gemm2_bias, output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar, num_experts, top_k, n_group,
        topk_group, intermediate_size, valid_hidden_size, valid_intermediate_size, local_expert_offset,
        local_num_experts, routed_scaling_factor, tile_tokens_dim, routing_method_type, dtype, moe_runner,
        moeConfigIndex, topk_weights, topk_ids, out_tensor)[0];
}

// Wrapped the TRTLLM-Gen kernel runner in a Torch custom class to allow
// use with the torch workflow autotuner class.
class Bf16MxE2m1BlockScaleMoeRunner : public torch::CustomClassHolder
{
private:
    using RunnerType = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::MoE::Runner;

public:
    explicit Bf16MxE2m1BlockScaleMoeRunner(int64_t actType)
        // sm100f cubins (non-FineGrained): tileN 8, 16, 32, 64
        // sm107a cubins (FineGrained, SM107 only): tileN 8, 16, 32
        : mSupportedTileN{8, 16, 32, 64}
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
                TLLM_LOG_WARNING("No %s Bf16MxE2m1 runner for tileN=%d: %s",
                    useFineGrained ? "FineGrained" : "non-FineGrained", tileN, e.what());
            }
            it = mRunners.emplace(std::move(key), std::move(runner)).first;
        }
        return it->second.get();
    }

    RunnerType& getRunner(int32_t tileN, bool useFineGrained)
    {
        auto* runner = getRunnerOrNull(tileN, useFineGrained);
        TLLM_CHECK_WITH_INFO(runner != nullptr, "No %s Bf16MxE2m1 runner available for tileN=%d",
            useFineGrained ? "FineGrained" : "non-FineGrained", tileN);
        return *runner;
    }

    // Tuned over the non-fine-grained tile set only: the fine-grained kernels are never profiled,
    // so they reuse the tuned tile with their own default config.
    [[nodiscard]] std::vector<std::vector<int64_t>> getValidConfigs(int64_t topK, int64_t hiddenSize,
        int64_t intermediateSize, int64_t numLocalExperts, int64_t numTokens, int64_t validHiddenSize,
        int64_t validIntermediateSize, int64_t tileSelectNumExperts = -1)
    {
        int64_t const numExpertsForTile = tileSelectNumExperts > 0 ? tileSelectNumExperts : numLocalExperts;
        auto chosen = computeSelectedTileN(mSupportedTileN, numTokens, topK, numExpertsForTile);

        std::vector<std::vector<int64_t>> result;
        for (int32_t tileN : mSupportedTileN)
        {
            if (chosen.find(tileN) == chosen.end())
                continue;
            auto* nlRunner = getRunnerOrNull(tileN, /* useFineGrained */ false);
            if (nlRunner == nullptr)
                continue;
            for (auto cfg : nlRunner->getValidConfigIndices(topK, hiddenSize, intermediateSize, numLocalExperts,
                     numTokens, validHiddenSize, validIntermediateSize))
                result.push_back({static_cast<int64_t>(tileN), cfg});
        }
        return result;
    }

    // BF16 run does not use hidden_states_scale
    [[nodiscard]] torch::Tensor run(torch::optional<torch::Tensor> const& routing_logits,
        std::optional<torch::Tensor> const& routing_bias, torch::Tensor const& hidden_states,
        torch::Tensor const& gemm1_weights, torch::Tensor const& gemm1_weights_scale,
        std::optional<torch::Tensor> const& gemm1_bias, std::optional<torch::Tensor> const& gemm1_alpha,
        std::optional<torch::Tensor> const& gemm1_beta, std::optional<torch::Tensor> const& gemm1_clamp_limit,
        torch::Tensor const& gemm2_weights, torch::Tensor const& gemm2_weights_scale,
        std::optional<torch::Tensor> const& gemm2_bias, int64_t num_experts, int64_t top_k,
        std::optional<int64_t> const n_group, std::optional<int64_t> const topk_group, int64_t intermediate_size,
        std::optional<int64_t> const valid_hidden_size, std::optional<int64_t> const valid_intermediate_size,
        int64_t local_expert_offset, int64_t local_num_experts, std::optional<double> routed_scaling_factor,
        int64_t routing_method_type, std::vector<int64_t> moeConfigIndex,
        torch::optional<torch::Tensor> const& topk_weights, torch::optional<torch::Tensor> const& topk_ids,
        torch::optional<torch::Tensor> const& output = torch::nullopt)
    {
        int64_t tileN = moeConfigIndex[0];
        int64_t config = moeConfigIndex[1];
        bool const useFineGrained = tensorrt_llm::common::getEnvUseFineGrainedSync();

        auto const num_tokens = hidden_states.sizes()[0];
        auto const hidden_size = hidden_states.sizes()[1];
        auto const validHidden = valid_hidden_size.value_or(hidden_size);
        auto const validInter = valid_intermediate_size.value_or(intermediate_size);

        // No autotuner: select the tile and its default config from the full set.
        if (tileN == -1 || config == -1)
        {
            float const avg_tokens_per_expert = static_cast<float>(num_tokens * top_k) / local_num_experts;
            tileN = std::clamp(nextPowerOfTwo(avg_tokens_per_expert), mSupportedTileN.front(), mSupportedTileN.back());
            config = getRunner(tileN, /* useFineGrained */ false)
                         .getDefaultValidConfigIndex(top_k, hidden_size, intermediate_size, local_num_experts,
                             num_tokens, validHidden, validInter);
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
                        top_k, hidden_size, intermediate_size, local_num_experts, num_tokens, validHidden, validInter);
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
        return dtype_mxe2m1_block_scale_moe_runner(routing_logits, routing_bias, hidden_states, std::nullopt,
            gemm1_weights, gemm1_weights_scale, gemm1_bias, gemm1_alpha, gemm1_beta, gemm1_clamp_limit, gemm2_weights,
            gemm2_weights_scale, gemm2_bias, std::nullopt, std::nullopt, std::nullopt, num_experts, top_k, n_group,
            topk_group, intermediate_size, valid_hidden_size, valid_intermediate_size, local_expert_offset,
            local_num_experts, routed_scaling_factor, tileN, routing_method_type, mDtypeAct, *runner, configToRun,
            topk_weights, topk_ids, output);
    }

private:
    std::vector<int32_t> const mSupportedTileN;
    int64_t mActType;
    // Keyed on (tileN, useFineGrained); a null value means "no cubin for that combination".
    std::map<std::tuple<int32_t, bool>, std::unique_ptr<RunnerType>> mRunners;

    btg::Dtype mDtypeAct{btg::Dtype::Bfloat16};
    btg::Dtype mDtypeWeights{btg::Dtype::MxE2m1};
    bool mUseDeepSeekFp8{false};
};

class MxE4m3MxE2m1BlockScaleMoeRunner : public torch::CustomClassHolder
{
private:
    using RunnerType = tensorrt_llm::kernels::trtllmGenFp8BlockScaleMoe::MoE::Runner;

public:
    explicit MxE4m3MxE2m1BlockScaleMoeRunner(int64_t actType, bool isMxFp8)
        // sm100f cubins (non-FineGrained): tileN 8..256 (MxFp8) or 8..64 (E4m3)
        // sm107a cubins (FineGrained, SM107 only): tileN 8, 16, 32
        : mSupportedTileN(isMxFp8 ? std::vector<int32_t>{8, 16, 32, 64, 128, 256} : std::vector<int32_t>{8, 16, 32, 64})
        , mDtypeAct(isMxFp8 ? btg::Dtype::MxE4m3 : btg::Dtype::E4m3)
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
                TLLM_LOG_WARNING("No %s MxE4m3MxE2m1 runner for tileN=%d: %s",
                    useFineGrained ? "FineGrained" : "non-FineGrained", tileN, e.what());
            }
            it = mRunners.emplace(std::move(key), std::move(runner)).first;
        }
        return it->second.get();
    }

    RunnerType& getRunner(int32_t tileN, bool useFineGrained)
    {
        auto* runner = getRunnerOrNull(tileN, useFineGrained);
        TLLM_CHECK_WITH_INFO(runner != nullptr, "No %s MxE4m3MxE2m1 runner available for tileN=%d",
            useFineGrained ? "FineGrained" : "non-FineGrained", tileN);
        return *runner;
    }

    // Tuned over the non-fine-grained tile set only: the fine-grained kernels are never profiled,
    // so they reuse the tuned tile with their own default config.
    [[nodiscard]] std::vector<std::vector<int64_t>> getValidConfigs(int64_t topK, int64_t hiddenSize,
        int64_t intermediateSize, int64_t numLocalExperts, int64_t numTokens, int64_t validHiddenSize,
        int64_t validIntermediateSize, int64_t tileSelectNumExperts = -1)
    {
        int64_t const numExpertsForTile = tileSelectNumExperts > 0 ? tileSelectNumExperts : numLocalExperts;
        auto chosen = computeSelectedTileN(mSupportedTileN, numTokens, topK, numExpertsForTile);

        std::vector<std::vector<int64_t>> result;
        for (int32_t tileN : mSupportedTileN)
        {
            if (chosen.find(tileN) == chosen.end())
                continue;
            auto* nlRunner = getRunnerOrNull(tileN, /* useFineGrained */ false);
            if (nlRunner == nullptr)
                continue;
            for (auto cfg : nlRunner->getValidConfigIndices(topK, hiddenSize, intermediateSize, numLocalExperts,
                     numTokens, validHiddenSize, validIntermediateSize))
                result.push_back({static_cast<int64_t>(tileN), cfg});
        }
        return result;
    }

    [[nodiscard]] torch::Tensor run(torch::optional<torch::Tensor> const& routing_logits,
        std::optional<torch::Tensor> const& routing_bias, torch::Tensor const& hidden_states,
        std::optional<torch::Tensor> const& hidden_states_scale, torch::Tensor const& gemm1_weights,
        torch::Tensor const& gemm1_weights_scale, std::optional<torch::Tensor> const& gemm1_bias,
        std::optional<torch::Tensor> const& gemm1_alpha, std::optional<torch::Tensor> const& gemm1_beta,
        std::optional<torch::Tensor> const& gemm1_clamp_limit, torch::Tensor const& gemm2_weights,
        torch::Tensor const& gemm2_weights_scale, std::optional<torch::Tensor> const& gemm2_bias,
        std::optional<torch::Tensor> const& output1_scale_scalar,
        std::optional<torch::Tensor> const& output1_scale_gate_scalar,
        std::optional<torch::Tensor> const& output2_scale_scalar, int64_t num_experts, int64_t top_k,
        std::optional<int64_t> const n_group, std::optional<int64_t> const topk_group, int64_t intermediate_size,
        std::optional<int64_t> const valid_hidden_size, std::optional<int64_t> const valid_intermediate_size,
        int64_t local_expert_offset, int64_t local_num_experts, std::optional<double> routed_scaling_factor,
        int64_t routing_method_type, std::vector<int64_t> tile_config_pair,
        torch::optional<torch::Tensor> const& topk_weights, torch::optional<torch::Tensor> const& topk_ids,
        torch::optional<torch::Tensor> const& output)
    {
        return runImpl(routing_logits, routing_bias, hidden_states, hidden_states_scale, gemm1_weights,
            gemm1_weights_scale, gemm1_bias, gemm1_alpha, gemm1_beta, gemm1_clamp_limit, gemm2_weights,
            gemm2_weights_scale, gemm2_bias, output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar,
            num_experts, top_k, n_group, topk_group, intermediate_size, valid_hidden_size, valid_intermediate_size,
            local_expert_offset, local_num_experts, routed_scaling_factor, routing_method_type, tile_config_pair,
            topk_weights, topk_ids, output, /*do_finalize=*/true, /*prerouted=*/nullptr, /*routing_tile_n=*/0,
            /*fc1_only=*/false)[0];
    }

    // run() with do_finalize, fc1_only and pre-routed tables used in place of the routing kernel for tile
    // routing_tile_n; returns as run_mxe2m1_block_scale_moe.
    [[nodiscard]] std::vector<torch::Tensor> runExt(torch::optional<torch::Tensor> const& routing_logits,
        std::optional<torch::Tensor> const& routing_bias, torch::Tensor const& hidden_states,
        std::optional<torch::Tensor> const& hidden_states_scale, torch::Tensor const& gemm1_weights,
        torch::Tensor const& gemm1_weights_scale, std::optional<torch::Tensor> const& gemm1_bias,
        std::optional<torch::Tensor> const& gemm1_alpha, std::optional<torch::Tensor> const& gemm1_beta,
        std::optional<torch::Tensor> const& gemm1_clamp_limit, torch::Tensor const& gemm2_weights,
        torch::Tensor const& gemm2_weights_scale, std::optional<torch::Tensor> const& gemm2_bias,
        std::optional<torch::Tensor> const& output1_scale_scalar,
        std::optional<torch::Tensor> const& output1_scale_gate_scalar,
        std::optional<torch::Tensor> const& output2_scale_scalar, int64_t num_experts, int64_t top_k,
        std::optional<int64_t> const n_group, std::optional<int64_t> const topk_group, int64_t intermediate_size,
        std::optional<int64_t> const valid_hidden_size, std::optional<int64_t> const valid_intermediate_size,
        int64_t local_expert_offset, int64_t local_num_experts, std::optional<double> routed_scaling_factor,
        int64_t routing_method_type, std::vector<int64_t> tile_config_pair,
        torch::optional<torch::Tensor> const& topk_weights, torch::optional<torch::Tensor> const& topk_ids,
        torch::optional<torch::Tensor> const& output, bool do_finalize,
        torch::optional<torch::Tensor> const& expanded_idx_to_permuted_idx,
        torch::optional<torch::Tensor> const& permuted_idx_to_token_idx,
        torch::optional<torch::Tensor> const& cta_idx_xy_to_batch_idx,
        torch::optional<torch::Tensor> const& cta_idx_xy_to_mn_limit,
        torch::optional<torch::Tensor> const& num_non_exiting_ctas,
        torch::optional<torch::Tensor> const& total_num_padded_tokens, int64_t routing_tile_n, bool fc1_only)
    {
        bool const has_tables = expanded_idx_to_permuted_idx.has_value();
        TORCH_CHECK(!has_tables
                || (permuted_idx_to_token_idx.has_value() && cta_idx_xy_to_batch_idx.has_value()
                    && cta_idx_xy_to_mn_limit.has_value() && num_non_exiting_ctas.has_value()
                    && total_num_padded_tokens.has_value()),
            "pre-routed tables must be given together.");
        MxPreRoutedBuffers prerouted;
        if (has_tables)
        {
            prerouted = MxPreRoutedBuffers{expanded_idx_to_permuted_idx.value(), permuted_idx_to_token_idx.value(),
                cta_idx_xy_to_batch_idx.value(), cta_idx_xy_to_mn_limit.value(), num_non_exiting_ctas.value(),
                total_num_padded_tokens.value()};
        }
        return runImpl(routing_logits, routing_bias, hidden_states, hidden_states_scale, gemm1_weights,
            gemm1_weights_scale, gemm1_bias, gemm1_alpha, gemm1_beta, gemm1_clamp_limit, gemm2_weights,
            gemm2_weights_scale, gemm2_bias, output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar,
            num_experts, top_k, n_group, topk_group, intermediate_size, valid_hidden_size, valid_intermediate_size,
            local_expert_offset, local_num_experts, routed_scaling_factor, routing_method_type, tile_config_pair,
            topk_weights, topk_ids, output, do_finalize, has_tables ? &prerouted : nullptr, routing_tile_n, fc1_only);
    }

    // Arithmetic options of the FC2 cubin a tactic [tileN, config] runs (non-FineGrained runner), as strings
    // (TrtllmGenBatchedGemmRunner::getKernelOptionsFromConfigIndex).
    [[nodiscard]] c10::Dict<std::string, std::string> getGemm2KernelOptions(int64_t tileN, int64_t config)
    {
        c10::Dict<std::string, std::string> result;
        for (auto const& [key, value] :
            getRunner(static_cast<int32_t>(tileN), /*useFineGrained=*/false).getGemm2KernelOptions(config))
        {
            result.insert(key, value);
        }
        return result;
    }

    // Whether a call of this shape on tile tileN runs the fine-grained-sync FC1 / FC2 pair instead of the tuned
    // tactic: TLLM_USE_FINE_GRAINED_SYNC is set and a fine-grained cubin with a valid config exists for it.
    [[nodiscard]] bool usesFineGrainedSync(int64_t tileN, int64_t topK, int64_t hiddenSize, int64_t intermediateSize,
        int64_t numLocalExperts, int64_t numTokens, int64_t validHiddenSize, int64_t validIntermediateSize)
    {
        int64_t config = -1;
        return fineGrainedRunner(tileN, topK, hiddenSize, intermediateSize, numLocalExperts, numTokens, validHiddenSize,
                   validIntermediateSize, config)
            != nullptr;
    }

private:
    // The fine-grained-sync runner a call of this shape prefers on tile tileN, with its default config in
    // configOut, or nullptr (TLLM_USE_FINE_GRAINED_SYNC unset, no fine-grained cubin for the tile, or none valid for
    // the shape): the call then runs the tuned tactic on the non-fine-grained runner.
    RunnerType* fineGrainedRunner(int64_t tileN, int64_t topK, int64_t hiddenSize, int64_t intermediateSize,
        int64_t numLocalExperts, int64_t numTokens, int64_t validHiddenSize, int64_t validIntermediateSize,
        int64_t& configOut)
    {
        if (!tensorrt_llm::common::getEnvUseFineGrainedSync())
        {
            return nullptr;
        }
        auto* runner = getRunnerOrNull(static_cast<int32_t>(tileN), /*useFineGrained=*/true);
        if (runner == nullptr)
        {
            return nullptr;
        }
        try
        {
            configOut = runner->getDefaultValidConfigIndex(
                topK, hiddenSize, intermediateSize, numLocalExperts, numTokens, validHiddenSize, validIntermediateSize);
            return runner;
        }
        catch (std::exception const&)
        {
            return nullptr; // no valid config for this shape
        }
    }

    std::vector<torch::Tensor> runImpl(torch::optional<torch::Tensor> const& routing_logits,
        std::optional<torch::Tensor> const& routing_bias, torch::Tensor const& hidden_states,
        std::optional<torch::Tensor> const& hidden_states_scale, torch::Tensor const& gemm1_weights,
        torch::Tensor const& gemm1_weights_scale, std::optional<torch::Tensor> const& gemm1_bias,
        std::optional<torch::Tensor> const& gemm1_alpha, std::optional<torch::Tensor> const& gemm1_beta,
        std::optional<torch::Tensor> const& gemm1_clamp_limit, torch::Tensor const& gemm2_weights,
        torch::Tensor const& gemm2_weights_scale, std::optional<torch::Tensor> const& gemm2_bias,
        std::optional<torch::Tensor> const& output1_scale_scalar,
        std::optional<torch::Tensor> const& output1_scale_gate_scalar,
        std::optional<torch::Tensor> const& output2_scale_scalar, int64_t num_experts, int64_t top_k,
        std::optional<int64_t> const n_group, std::optional<int64_t> const topk_group, int64_t intermediate_size,
        std::optional<int64_t> const valid_hidden_size, std::optional<int64_t> const valid_intermediate_size,
        int64_t local_expert_offset, int64_t local_num_experts, std::optional<double> routed_scaling_factor,
        int64_t routing_method_type, std::vector<int64_t> const& tile_config_pair,
        torch::optional<torch::Tensor> const& topk_weights, torch::optional<torch::Tensor> const& topk_ids,
        torch::optional<torch::Tensor> const& output, bool do_finalize, MxPreRoutedBuffers const* prerouted,
        int64_t routing_tile_n, bool fc1_only)
    {
        int64_t tileN = tile_config_pair[0];
        int64_t config = tile_config_pair[1];

        auto const num_tokens = hidden_states.sizes()[0];
        auto const hidden_size = hidden_states.sizes()[1];
        auto const validHidden = valid_hidden_size.value_or(hidden_size);
        auto const validInter = valid_intermediate_size.value_or(intermediate_size);

        // No autotuner: select the tile and its default config from the full set.
        if (tileN == -1 || config == -1)
        {
            float const avg_tokens_per_expert = static_cast<float>(num_tokens * top_k) / local_num_experts;
            tileN = std::clamp(nextPowerOfTwo(avg_tokens_per_expert), mSupportedTileN.front(), mSupportedTileN.back());
            config = getRunner(tileN, /* useFineGrained */ false)
                         .getDefaultValidConfigIndex(top_k, hidden_size, intermediate_size, local_num_experts,
                             num_tokens, validHidden, validInter);
        }

        TORCH_CHECK(prerouted == nullptr || tileN == routing_tile_n, "pre-routed call built for tile ", routing_tile_n,
            " cannot run with tile ", tileN);
        // Prefer the fine-grained runner for the tuned tile when it has a valid config for this shape; only that
        // pair has no FC1-only entry.
        int64_t configToRun = config;
        RunnerType* runner = fineGrainedRunner(tileN, top_k, hidden_size, intermediate_size, local_num_experts,
            num_tokens, validHidden, validInter, configToRun);
        TORCH_CHECK(!fc1_only || runner == nullptr, "fc1_only does not support FineGrained sync.");
        if (runner == nullptr)
        {
            runner = &getRunner(tileN, /* useFineGrained */ false);
            configToRun = config;
        }
        return run_mxe2m1_block_scale_moe(routing_logits, routing_bias, hidden_states, hidden_states_scale,
            gemm1_weights, gemm1_weights_scale, gemm1_bias, gemm1_alpha, gemm1_beta, gemm1_clamp_limit, gemm2_weights,
            gemm2_weights_scale, gemm2_bias, output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar,
            num_experts, top_k, n_group, topk_group, intermediate_size, valid_hidden_size, valid_intermediate_size,
            local_expert_offset, local_num_experts, routed_scaling_factor, tileN, routing_method_type, mDtypeAct,
            *runner, configToRun, topk_weights, topk_ids, output, do_finalize, prerouted, fc1_only);
    }

    std::vector<int32_t> const mSupportedTileN;
    btg::Dtype mDtypeAct{btg::Dtype::MxE4m3};
    btg::Dtype mDtypeWeights{btg::Dtype::MxE2m1};
    bool mUseDeepSeekFp8{false};
    int64_t mActType;
    // Keyed on (tileN, useFineGrained); a null value means "no cubin for that combination".
    std::map<std::tuple<int32_t, bool>, std::unique_ptr<RunnerType>> mRunners;
};

} // namespace torch_ext

TRTLLM_NAMESPACE_END

// Accepts CUDA tensor only
TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.class_<tensorrt_llm::torch_ext::Bf16MxE2m1BlockScaleMoeRunner>("Bf16MxE2m1BlockScaleMoERunner")
        .def(torch::init<int64_t>())
        .def("get_valid_configs", &tensorrt_llm::torch_ext::Bf16MxE2m1BlockScaleMoeRunner::getValidConfigs, "",
            {torch::arg("top_k"), torch::arg("hidden_size"), torch::arg("intermediate_size"),
                torch::arg("num_local_experts"), torch::arg("num_tokens"), torch::arg("valid_hidden_size"),
                torch::arg("valid_intermediate_size"), torch::arg("tile_select_num_experts") = int64_t{-1}})
        .def("run_moe", &tensorrt_llm::torch_ext::Bf16MxE2m1BlockScaleMoeRunner::run);

    m.class_<tensorrt_llm::torch_ext::MxE4m3MxE2m1BlockScaleMoeRunner>("MxE4m3MxE2m1BlockScaleMoERunner")
        .def(torch::init<int64_t, bool>())
        .def("get_valid_configs", &tensorrt_llm::torch_ext::MxE4m3MxE2m1BlockScaleMoeRunner::getValidConfigs, "",
            {torch::arg("top_k"), torch::arg("hidden_size"), torch::arg("intermediate_size"),
                torch::arg("num_local_experts"), torch::arg("num_tokens"), torch::arg("valid_hidden_size"),
                torch::arg("valid_intermediate_size"), torch::arg("tile_select_num_experts") = int64_t{-1}})
        .def("run_moe", &tensorrt_llm::torch_ext::MxE4m3MxE2m1BlockScaleMoeRunner::run)
        .def("run_moe_ext", &tensorrt_llm::torch_ext::MxE4m3MxE2m1BlockScaleMoeRunner::runExt)
        .def("get_gemm2_kernel_options",
            &tensorrt_llm::torch_ext::MxE4m3MxE2m1BlockScaleMoeRunner::getGemm2KernelOptions)
        .def("uses_fine_grained_sync", &tensorrt_llm::torch_ext::MxE4m3MxE2m1BlockScaleMoeRunner::usesFineGrainedSync);
}
