/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

#include "torchFamilyRegistration.h"

namespace
{

constexpr TorchRegistration kRegistrations[]
    = {{"tensorrt_llm::update_kv_cache_draft_token_location", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"tensorrt_llm::update_kv_cache_draft_token_location_2d", c10::DispatchKey::CompositeImplicitAutograd, true},
#if defined(TLLM_TEST_HAS_DSPARK_MARKOV)
        {"trtllm::dspark_markov_chain_sm103", c10::DispatchKey::CUDA, true},
#endif
        {"trtllm::build_dynamic_tree_op", c10::DispatchKey::CUDA, true},
        {"trtllm::chain_speculative_sampling", c10::DispatchKey::CUDA, true},
        {"trtllm::chain_speculative_sampling_slots", c10::DispatchKey::CUDA, true},
        {"trtllm::compressor_paged_kv_compress", c10::DispatchKey::CUDA, true},
        {"trtllm::compressor_postprocess_scatter", c10::DispatchKey::CUDA, true},
        {"trtllm::compressor_prefill_reduction", c10::DispatchKey::CUDA, true},
        {"trtllm::engram_adp_hash_exchange", c10::DispatchKey::CUDA, true},
        {"trtllm::engram_adp_owner_push", c10::DispatchKey::CUDA, true},
        {"trtllm::engram_adp_receive_wait", c10::DispatchKey::CUDA, true},
        {"trtllm::engram_fused_gate_collapse_norm", c10::DispatchKey::CUDA, true},
        {"trtllm::engram_gate_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::engram_sm103_supported", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::ep2_engram_lookup_direct_p2p", c10::DispatchKey::CUDA, true},
        {"trtllm::ep2_p2p_exchange_v256", c10::DispatchKey::CUDA, true},
        {"trtllm::ep2_p2p_release", c10::DispatchKey::CompositeExplicitAutograd, true},
        {"trtllm::ep2_p2p_wait", c10::DispatchKey::CompositeExplicitAutograd, true},
        {"trtllm::fused_compute_probs_from_logits", c10::DispatchKey::CUDA, true},
        {"trtllm::fused_sample_from_logits", c10::DispatchKey::CUDA, true},
        {"trtllm::fused_sample_from_logits_into_slots", c10::DispatchKey::CUDA, true},
        {"trtllm::fused_sample_from_logits_with_probs", c10::DispatchKey::CUDA, true},
        {"trtllm::globaltimer_stamp", c10::DispatchKey::CUDA, true},
        {"trtllm::low_m_router_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::mhc_coef_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::mhc_post_collapse_norm_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::mhc_rms_norm_mxfp8_1280_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::mhc_fused_qnorm_mxfp8_swa_scatter_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::mhc_mxfp8_quantize_v256_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::mhc_sm103_supported", c10::DispatchKey::CompositeExplicitAutograd, true},
        {"trtllm::inplace_slice_copy", c10::DispatchKey::CUDA, true},
        {"trtllm::logits_bitmask", c10::DispatchKey::CUDA, true},
        {"trtllm::lora_group_gemm_param_fill_row_reorder_fusion", c10::DispatchKey::CUDA, true},
        {"trtllm::lora_grouped_gemm", c10::DispatchKey::CUDA, true},
        {"trtllm::lora_grouped_gemm_cuda_graph", c10::DispatchKey::CUDA, true},
        {"trtllm::lora_grouped_gemm_supports_fp8", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::mhc_big_fuse", c10::DispatchKey::CUDA, true}, {"trtllm::mhc_fused_hc", c10::DispatchKey::CUDA, true},
        {"trtllm::mhc_fused_hc_mma_enabled", c10::DispatchKey::CompositeExplicitAutograd, true},
        {"trtllm::mhc_gemm_sqrsum_fma", c10::DispatchKey::CUDA, true},
        {"trtllm::mhc_hc_head_apply", c10::DispatchKey::CUDA, true},
        {"trtllm::mhc_post_mapping", c10::DispatchKey::CUDA, true},
        {"trtllm::mtp_prepare_drafter_inputs_op", c10::DispatchKey::CUDA, true},
        {"trtllm::mtp_relaxed_acceptance_op", c10::DispatchKey::CUDA, true},
        {"trtllm::mtp_sampling_and_accepted_draft_tokens_op", c10::DispatchKey::CUDA, true},
        {"trtllm::mtp_update_hidden_states_op", c10::DispatchKey::CUDA, true},
        {"trtllm::verify_dynamic_tree_greedy_out_packed_op", c10::DispatchKey::CUDA, true},
        {"trtllm::verify_dynamic_tree_rejection_out_op", c10::DispatchKey::CUDA, true}};

} // namespace

TEST(TorchDecodingRegistration, SchemasAndDispatchKernels)
{
    expectTorchRegistrations(kRegistrations);
}

TEST(TorchDecodingRegistration, ExcludesUnrelatedOperators)
{
    expectOnlyTorchFamily(kRegistrations);
}
