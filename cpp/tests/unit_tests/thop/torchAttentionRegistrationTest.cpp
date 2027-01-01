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
    = {{"tensorrt_llm::pack_fmha_mask_by_input", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"tensorrt_llm::pack_fmha_mask_by_type", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"tensorrt_llm::relative_attention_bias", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::attention_supports_nvfp4_output", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::attention_supports_variable_window", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::attn_res_add_rmsnorm_fwd", c10::DispatchKey::CUDA, true},
        {"trtllm::attn_res_add_rmsnorm_persistent_fwd", c10::DispatchKey::CUDA, true},
        {"trtllm::attn_res_fwd", c10::DispatchKey::CUDA, true},
        {"trtllm::attn_res_rmsnorm_fwd", c10::DispatchKey::CUDA, true},
        {"trtllm::convert_req_index_to_global", c10::DispatchKey::CUDA, true},
        {"trtllm::convert_req_index_to_global_grouped", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_aux_sm103_supported", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::csa2_cand_bucketed_topk_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_fp4_paged_sparse_mqa_logits_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_fp4_paged_sparse_mqa_schedule_bytes", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::csa2_index_rope_pack_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_prefix_gather_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_shared_compact_worklist_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_shared_decode_worklist_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_gather_rmsnorm_bf16_d512_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_h8_sparse_decode", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_invrope_mxfp8_4096", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_rms_norm_mxfp8_1280", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_sm103_kernels_supported", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::csa2_indexer_sm103_supported", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::csa2_block_select_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_mapped_radix_topk_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_pre_mqa_metadata_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_reindex_select_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_sparse_topk_blocks_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_stage_compact_dedup_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_stage_dequant_sm103", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_sparse_context", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_sparse_context_supported", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::csa2_sparse_context_prepare", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::csa2_sparse_decode", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_sparse_decode_supported", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::csa2_sparse_decode_workspace_size", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::csa2_sparse_gen_fmha", c10::DispatchKey::CUDA, true},
        {"trtllm::csa2_sparse_gen_fmha_supported", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::dspark_stage0_sm103_supported", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::dspark_stage0_sm103", c10::DispatchKey::CUDA, true},
#if defined(TLLM_TEST_HAS_DSPARK_ATTENTION_H8)
        {"trtllm::try_dspark_attention_h8_sm103", c10::DispatchKey::CUDA, true},
#endif
        {"trtllm::deepseek_v4_compute_sliding_block_tables", c10::DispatchKey::CUDA, true},
        {"trtllm::deepseek_v4_compute_sliding_block_tables_with_scratch", c10::DispatchKey::CUDA, true},
        {"trtllm::fmha_paged_context_fp8", c10::DispatchKey::CUDA, true},
        {"trtllm::fused_inv_rope_fp8_quant_vllm_port", c10::DispatchKey::CUDA, true},
        {"trtllm::fused_qk_norm_rope", c10::DispatchKey::CUDA, true},
        {"trtllm::fused_qk_norm_rope_to_fp8", c10::DispatchKey::CUDA, true},
        {"trtllm::indexer_k_cache_gather_op", c10::DispatchKey::CUDA, true},
        {"trtllm::indexer_k_cache_scatter_op", c10::DispatchKey::CUDA, true},
        {"trtllm::indexer_topk_decode", c10::DispatchKey::CUDA, true},
        {"trtllm::indexer_topk_prefill", c10::DispatchKey::CUDA, true},
        {"trtllm::kda_decode", c10::DispatchKey::CUDA, true},
        {"trtllm::load_chunked_kv_cache_for_mla", c10::DispatchKey::CUDA, true},
        {"trtllm::load_paged_kv_cache_for_mla", c10::DispatchKey::CUDA, true},
        {"trtllm::merge_chunked_attention_for_mla", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_attn_c1", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_attn_mega", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_capture_norm", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_chunk_norm", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_draft_input", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_draft_step", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_fp8_indexer_qk_norm_rope", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_fp8_qk_norm_rope_kv_insert", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_fp8_qkv_indexer_norm_rope_kv_insert", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_fused_decode_attn", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_msa_kv_update", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_producer_pw", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_router_gemv", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_router_gemv_fp4", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_router_tc", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_router_tc_cluster16", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::minimax_m3_sampled_accept", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sampled_accept_ws_words", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::minimax_m3_select_blocks", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_select_long", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_shard_accept", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_slot_scatter", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp2_dense_qk_norm_rope_fp8", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp2_dense_qk_norm_rope_fp8_kv", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp2_fold_tail", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp2_fullctx_reduce", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp2_producer_pw", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp2_select_long", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp2_silu_and_mul", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp2_spec_offsets", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp2_step_prologue", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp2_swiglu_oai", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp4_fold_tail", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp4_fold_tail_one_warp", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp4_producer_pw", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp4_select_long", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp4_silu_and_mul", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp4_sparse_decode_lc", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp4_spec_offsets", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp4_step_prologue", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp4_swiglu_oai", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp8_fold_tail", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp8_fold_tail_one_warp", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp8_producer_pw", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp8_silu_and_mul", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp8_sparse_decode_lc8", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp8_spec_offsets", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp8_step_prologue", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107_tp8_swiglu_oai", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107tp2_draft_step", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107tp2_drafter_rope_fp8_kv", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107tp2_sampled_accept", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107tp2_sampled_accept_ws_words", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::minimax_m3_sm107tp4_dense_qk_norm_rope_fp8", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107tp4_dense_qk_norm_rope_fp8_kv", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107tp4_draft_step", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107tp4_drafter_rope_fp8_kv", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107tp4_fullctx_reduce", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107tp4_sampled_accept", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107tp4_sampled_accept_ws_words", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::minimax_m3_sm107tp8_draft_step", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107tp8_drafter_rope_fp8_kv", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107tp8_fullctx_reduce", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107tp8_sampled_accept", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_sm107tp8_sampled_accept_ws_words", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::minimax_m3_sparse_decode_lc", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_step_gather", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_target_head", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_tp8_fused_score_select", c10::DispatchKey::CUDA, true},
        {"trtllm::minimax_m3_tp8_sparse_decode_lc8", c10::DispatchKey::CUDA, true},
        {"trtllm::mla_context_preprocess", c10::DispatchKey::CUDA, true},
        {"trtllm::mla_rope_append_paged_kv_assign_q", c10::DispatchKey::CUDA, true},
        {"trtllm::mla_rope_generation", c10::DispatchKey::CUDA, true},
        {"trtllm::mla_rope_hadamard_enabled", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::mla_rope_inplace", c10::DispatchKey::CUDA, true},
        {"trtllm::nvfp4_mla_context_kv_cache_gather", c10::DispatchKey::CUDA, true},
        {"trtllm::nvfp4_mla_context_kv_cache_gather_direct", c10::DispatchKey::CUDA, true},
        {"trtllm::nvfp4_mla_kv_cache_gather", c10::DispatchKey::CUDA, true},
        {"trtllm::nvfp4_mla_kv_cache_gather_direct", c10::DispatchKey::CUDA, true},
        {"trtllm::reorder_helix_mla_kv", c10::DispatchKey::CUDA, true},
        {"trtllm::sparse_kv_cache_compact_layers", c10::DispatchKey::CUDA, true},
        {"trtllm::spec_dec_tree_custom_mask_capacity", c10::DispatchKey::CompositeImplicitAutograd, true},
        {"trtllm::step_inputs_scatter", c10::DispatchKey::CUDA, true}};

} // namespace

TEST(TorchAttentionRegistration, SchemasAndDispatchKernels)
{
    expectTorchRegistrations(kRegistrations);
}

TEST(TorchAttentionRegistration, ExcludesUnrelatedOperators)
{
    expectOnlyTorchFamily(kRegistrations);
}
