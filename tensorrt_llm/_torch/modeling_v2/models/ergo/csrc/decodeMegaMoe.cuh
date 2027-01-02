// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-License-Identifier: MIT
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Modified copy of the kernel in DeepGEMM's deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh, at the commit that
// 3rdparty/fetch_content.json pins and with the DeepGEMM patches of 3rdparty/patches applied (sha256
// d6e0eefcaa8fc62c6917f5c681906bb83667f181c598143e28d019e30e36c2c7, which ergo/csrc/CMakeLists.txt checks).
// When that header changes, apply the changes below to its new kernel again and update the hash in both files.
// DEP16 and DEP32 decode variant of DeepGEMM's sm100_fp8_fp4_mega_moe_impl: with kNumSharedExperts == 1 the launch
// also runs this rank's 4096-wide half of the paired BF16 shared expert over both ranks' gathered rows (2 x num_tokens)
// as tasks of its scheduler: up projection tiles (BF16 rounding, then relu(x)^2 in FP32, rounded once) first, down
// projection tiles interleaved with the routed tasks. Both write BF16 rows to the caller's buffers through TMA; the
// routed tasks, the combine and the routed output are unchanged. With kPairReturn the down projection instead stores
// this rank's rows into its pair partials and the partner's rows into the partner's, before the readiness signal the
// combine acquires. The counted combine readiness (kCountReady) also runs at 32 ranks, and with more than 256 expert
// slots (replica slots) the per-slot token counts in shared memory are 16-bit, added through a 32-bit atomic on their
// word (add_count16).
#pragma once

#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh>

namespace deep_gemm
{

//! Down projection placement of the decode kernel's shared expert half (DecodeSharedScheduler's kDownEvery).
inline constexpr uint32_t kDownAtTail = 0xffffffffu;
// One down tile after every 4 routed tasks fills capacity the routed schedule leaves idle (best at B10-B12).
inline constexpr uint32_t kDecodeSharedDownEvery = 4;

//! DeepGEMM's MegaMoE schedule with the paired BF16 shared expert: its up projections first (they need no dispatch).
//! Its down projections follow kDownEvery: 0 before the routed tasks when one wave of clusters holds them, else after
//! them; kDownAtTail after the routed tasks; N one after every N routed tasks of this scheduler, the rest after them.
//! The shared tasks cover both ranks' rows of the pair.
template <typename Base, uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumSMs, uint32_t kDownEvery>
struct DecodeSharedScheduler : Base
{
    using Base::Base;
    using task_info_t = typename Base::task_info_t;

    template <sched::BlockPhase kPhase>
    CUTLASS_DEVICE void shared_tasks(uint32_t const& num_shared_tokens, uint32_t const& lane_idx)
    {
        if constexpr (kPhase == sched::BlockPhase::SharedLinear1)
            this->template shared_mainloop<kPhase, Base::SHARED_L1_SHAPE_N, Base::SHARED_L1_SHAPE_K>(
                num_shared_tokens, lane_idx, this->workspace.get_shared_l1_task_count_ptr());
        else
            this->template shared_mainloop<kPhase, Base::SHARED_L2_SHAPE_N, Base::SHARED_L2_SHAPE_K>(
                num_shared_tokens, lane_idx, this->workspace.get_shared_l2_task_count_ptr());
    }

    //! Publish one shared down projection tile if one is left.
    CUTLASS_DEVICE void shared_down_once(uint32_t const& num_shared_tokens, uint32_t const& lane_idx)
    {
        constexpr uint32_t kNumNClusters = Base::SHARED_L2_SHAPE_N / BLOCK_N / 2;
        uint32_t const num_tasks = math::ceil_div(num_shared_tokens, BLOCK_M) * kNumNClusters;
        this->task_info_empty_barriers[this->sched_stage_idx].wait(this->sched_phase ^ 1);
        uint32_t const task_idx = Base::get_next_task_idx(this->workspace.get_shared_l2_task_count_ptr());
        if (task_idx >= num_tasks)
            return;
        uint32_t const m_block_idx = task_idx / kNumNClusters;
        uint32_t const valid_m = cute::min(num_shared_tokens - m_block_idx * BLOCK_M, BLOCK_M);
        this->publish_task(
            task_info_t(sched::BlockPhase::SharedLinear2, 0, m_block_idx, task_idx % kNumNClusters, m_block_idx,
                valid_m, uint32_t{Base::SHARED_L2_SHAPE_N}, uint32_t{Base::SHARED_L2_SHAPE_K}),
            lane_idx);
    }

    CUTLASS_DEVICE void mainloop(uint32_t const& num_tokens)
    {
        auto const lane_idx = ptx::get_lane_idx();
        constexpr uint32_t kNumSharedL2Clusters = Base::SHARED_L2_SHAPE_N / BLOCK_N / 2;
        const uint32_t num_shared_tokens = 2 * num_tokens;
        bool const early
            = kDownEvery == 0 and math::ceil_div(num_shared_tokens, BLOCK_M) * kNumSharedL2Clusters <= kNumSMs / 2;
        shared_tasks<sched::BlockPhase::SharedLinear1>(num_shared_tokens, lane_idx);
        if (early)
            shared_tasks<sched::BlockPhase::SharedLinear2>(num_shared_tokens, lane_idx);
        this->fetch_expert_recv_count();

        // Keep the base schedule's wait -> claim -> publish order.
        task_info_t task_info;
        uint32_t num_routed = 0;
        do
        {
            this->task_info_empty_barriers[this->sched_stage_idx].wait(this->sched_phase ^ 1);
            task_info = this->get_next_task();
            if (task_info.is_valid())
            {
                this->publish_task(task_info, lane_idx);
                if constexpr (kDownEvery != 0 and kDownEvery != kDownAtTail)
                {
                    if (++num_routed % kDownEvery == 0)
                        shared_down_once(num_shared_tokens, lane_idx);
                }
            }
        } while (task_info.is_valid());
        if (not early)
            shared_tasks<sched::BlockPhase::SharedLinear2>(num_shared_tokens, lane_idx);

        // Sentinel.
        this->task_info_empty_barriers[this->sched_stage_idx].wait(this->sched_phase ^ 1);
        this->publish_task(task_info_t(sched::BlockPhase::None, 0, 0, 0, 0, 0, 0, 0), lane_idx);
    }
};

// One more token of 16-bit count `index`, by a 32-bit add on its word: the old count. Counts stay below 65536, so the
// low half never carries into the high one.
CUTLASS_DEVICE uint32_t add_count16(uint16_t* counts, int const& index)
{
    uint32_t const shift = 16 * (index & 1);
    return (atomicAdd_block(reinterpret_cast<uint32_t*>(counts) + index / 2, 1u << shift) >> shift) & 0xffffu;
}

template <uint32_t kNumMaxTokensPerRank, uint32_t kHidden, uint32_t kIntermediateHidden, uint32_t kNumExperts,
    uint32_t kNumSharedExperts, uint32_t kNumTopk, uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M, uint32_t SF_BLOCK_M, uint32_t SF_BLOCK_N, uint32_t kNumRingTokens,
    uint32_t kNumSFRingTokens, uint32_t kNumStages, uint32_t kNumBytesPerPull, uint32_t kNumDispatchThreads,
    uint32_t kNumNonEpilogueThreads, uint32_t kNumEpilogueThreads, uint32_t kNumSMs, uint32_t kNumRanks,
    float kActivationClamp, bool kFastMath, bool kUseSiTU, float kSiTUBeta, float kSiTULinearBeta,
    typename weight_dtype_t, bool kZeroSkip = false, bool kHasShared = (kNumSharedExperts > 0), bool kRelu2 = false,
    bool kTrtllmWeights = false, bool kPairReturn = false, uint32_t L1_SHAPE_N = kIntermediateHidden*(kRelu2 ? 1 : 2),
    uint32_t L1_SHAPE_K = kHidden, uint32_t L2_SHAPE_N = kHidden, uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t SHARED_L2_SHAPE_K = L2_SHAPE_K* kNumSharedExperts, uint32_t kNumDispatchWarps = kNumDispatchThreads / 32,
    uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32, uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4,
    uint32_t kNumThreads = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumTokensPerWarp = 32 / kNumTopk, uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks,
    uint32_t kNumRingBlocks = kNumRingTokens / BLOCK_M,
    uint32_t kNumSharedSFTokens = layout::get_num_max_shared_sf_tokens(kNumMaxTokensPerRank),
    typename task_info_t = sched::TaskInfo<kHasShared>>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void sm100_fp8_fp4_decode_mega_moe_impl(void* y,
    cute::conditional_t<kRelu2, ExpertNormParams, int*> stats_or_norm, const uint32_t num_tokens,
    const uint32_t barrier_timeout_seconds, const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_output,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights,
    const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights_sf,
    const __grid_constant__ cute::TmaDescriptor tensor_map_bf16_shared_acts,
    const __grid_constant__ cute::TmaDescriptor tensor_map_bf16_shared_up,
    const __grid_constant__ cute::TmaDescriptor tensor_map_bf16_shared_inter_store,
    const __grid_constant__ cute::TmaDescriptor tensor_map_bf16_shared_inter_load,
    const __grid_constant__ cute::TmaDescriptor tensor_map_bf16_shared_out,
    const __grid_constant__ cute::TmaDescriptor tensor_map_bf16_shared_down, void* pair_partials)
{
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using Allocator = cute::TMEM::Allocator2Sm;

    // Template checks
    DG_STATIC_ASSERT(kNumDispatchThreads % 128 == 0, "Invalid number of dispatch threads");
    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid number of MMA non-epilogue threads");
    DG_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid number of MMA epilogue and combine threads");
    DG_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");

    DG_STATIC_ASSERT(
        not kRelu2 or (BLOCK_N == 128 and kHidden % BLOCK_N == 0), "Expert RMS requires full 128-column tiles");

    // The ReLU squared kernel takes this rank's half of the paired shared expert in BF16, outside the routed workspace.
    constexpr bool kBf16Shared = kRelu2 and kHasShared;
    constexpr uint32_t kSharedBlockK = BLOCK_K / 2;
    using shared_dtype_t = cutlass::bfloat16_t;
    constexpr uint32_t kNumSharedL1BlockNs = SHARED_L2_SHAPE_K / BLOCK_N;
    DG_STATIC_ASSERT(not kHasShared or (kBf16Shared and kNumSharedExperts == 1),
        "The decode kernel's shared expert is one BF16 half of the pair");

    // The readiness counter takes one signal per peer; the cooperative decode workers run 16 or 32 ranks.
    constexpr bool kCountReady = kRelu2 and kTrtllmWeights and (kNumRanks == 16 or kNumRanks == 32);
    // `pair_partials` [2 x num_tokens, kHidden] BF16 sits at the same offset of every rank's symmetric buffer.
    DG_STATIC_ASSERT(not kPairReturn or (kBf16Shared and kCountReady), "The pair return needs the paired shared half");

    // Thread indices
    bool const is_leader_cta = cute::block_rank_in_cluster() == 0;
    const uint32_t sm_idx = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();

    // Prefetch TMA descriptors at the very beginning
    if (warp_idx == 0)
    {
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights_sf);
        if constexpr (kHasShared)
        {
            cute::prefetch_tma_descriptor(&tensor_map_bf16_shared_acts);
            cute::prefetch_tma_descriptor(&tensor_map_bf16_shared_up);
            cute::prefetch_tma_descriptor(&tensor_map_bf16_shared_inter_store);
            cute::prefetch_tma_descriptor(&tensor_map_bf16_shared_inter_load);
            cute::prefetch_tma_descriptor(&tensor_map_bf16_shared_out);
            cute::prefetch_tma_descriptor(&tensor_map_bf16_shared_down);
        }
    }

    // Workspaces and Buffer
    auto const buffer = layout::MegaMoEBuffer(sym_buffer.get_base_ptr(), kHidden, kIntermediateHidden, kNumRanks,
        kNumExperts, kNumMaxTokensPerRank, kNumTopk, kNumRingTokens, kNumSFRingTokens,
        /*with_sf=*/true,
        /*num_shared_experts=*/0);
    auto const workspace = buffer.workspace;

    // An ungated projection feeds a whole K tile per producer. Gate/up consumes two.
    constexpr uint32_t L1_OUT_BLOCK_N = kRelu2 ? BLOCK_N : BLOCK_N / 2;
    using L2KBlockDependency = sched::L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K, L1_OUT_BLOCK_N>;
    DG_STATIC_ASSERT(
        not kRelu2 or (not kUseSiTU and L1_SHAPE_N == L2_SHAPE_K), "ReLU squared needs a single FC1 projection");

    // SF and its buffer configs
    constexpr uint32_t kGranK = 32;
    constexpr uint32_t kNumUTCCPAlignedElems = 128;
    DG_STATIC_ASSERT(SF_BLOCK_M == math::constexpr_align(BLOCK_M, kNumUTCCPAlignedElems), "Invalid SF_BLOCK_M");
    DG_STATIC_ASSERT(SF_BLOCK_N == BLOCK_N, "No padding is needed for SFB");

    // UTCCP 4x32 transpose index mapping within each 128-element group
    auto const transform_sf_token_idx = [](uint32_t const& token_idx_in_expert)
    {
        const uint32_t idx = token_idx_in_expert % BLOCK_M;
        return token_idx_in_expert / BLOCK_M * SF_BLOCK_M + (idx & ~127u) + (idx & 31u) * 4 + ((idx >> 5) & 3u);
    };

    // Data types
    // NOTES: activations and shared weights are FP8 (e4m3); routed weights may be FP8 or FP4 (e2m1)
    using a_dtype_t = cutlass::float_e4m3_t;
    using shared_b_dtype_t = cutlass::float_e4m3_t;
    constexpr bool kIsWeightFP8 = cute::is_same_v<weight_dtype_t, cutlass::float_e4m3_t>;
    DG_STATIC_ASSERT(kIsWeightFP8 or cute::is_same_v<weight_dtype_t, cutlass::detail::float_e2m1_unpacksmem_t>,
        "Invalid routed weight type");
    DG_STATIC_ASSERT(not kUseSiTU or not kIsWeightFP8, "SiTU requires FP8xFP4");
    DG_STATIC_ASSERT(not kUseSiTU
            or (kSiTUBeta > 0 and kSiTUBeta < cute::numeric_limits<float>::infinity() and kSiTULinearBeta > 0
                and kSiTULinearBeta < cute::numeric_limits<float>::infinity()),
        "Invalid SiTU beta");
    DG_STATIC_ASSERT(not kUseSiTU or kActivationClamp == cute::numeric_limits<float>::infinity(), "SiTU cannot clamp");

    // MMA configs
    // NOTES: always swap A/B, 2-CTA MMA, and matrices are K-major
    constexpr uint32_t LAYOUT_AD_M = 128;
    constexpr uint32_t UMMA_M = LAYOUT_AD_M * 2;
    constexpr uint32_t UMMA_N = BLOCK_M; // Swap AB
    constexpr uint32_t UMMA_BLOCK_K = 128;
    constexpr uint32_t UMMA_K = 32;
    constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2; // Multicast on A
    constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
    DG_STATIC_ASSERT(BLOCK_M % 16 == 0, "Invalid block M");
    DG_STATIC_ASSERT(BLOCK_N == LAYOUT_AD_M, "Invalid block N");

    // Swizzle configs
    constexpr uint32_t kSwizzleAMode = 128;
    constexpr uint32_t kSwizzleBMode = 128;
    constexpr uint32_t kSwizzleCDMode = 128;
    DG_STATIC_ASSERT(BLOCK_N % kSwizzleCDMode == 0, "Invalid block N");

    // Epilogue configs
    constexpr uint32_t kNumEpilogueStages = 2;
    constexpr uint32_t kNumTMAStoreStages = 2;

    // Shared memory
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    // Scheduler configs
    constexpr uint32_t kNumScheduleStages = 2;
    constexpr uint32_t kNumScheduleConsumerThreads = 2 * kNumEpilogueThreads;

    // Shared memory sizes
    // Two full-width FP8 stages fit in the same union as one BF16 output stage.
    constexpr uint32_t AMAX_REDUCTION_WARP_BUFFER_SIZE = STORE_BLOCK_M / 2; // float2

    // More than 256 slots (replica groups) keep 16-bit token counts, so the counts still fill one aligned kilobyte.
    using count_t = cute::conditional_t<kNumExperts <= 256, uint32_t, uint16_t>;
    DG_STATIC_ASSERT(kNumExperts * sizeof(count_t) <= kSharedMemoryAlignment, "Expert counts exceed one kilobyte");
    DG_STATIC_ASSERT(sizeof(count_t) == sizeof(uint32_t) or kNumMaxTokensPerRank * kNumTopk < 65536,
        "16-bit expert counts overflow");

    struct SharedStorage
    {
        alignas(kSharedMemoryAlignment) count_t expert_token_count[kNumExperts];
        alignas(kSharedMemoryAlignment) uint8_t dispatch_send_buffer[kNumDispatchWarps][kNumBytesPerPull];

        union
        {
            alignas(kSharedMemoryAlignment)
                cutlass::float_e4m3_t l1[kNumEpilogueWarpgroups][kNumTMAStoreStages][STORE_BLOCK_M * L1_OUT_BLOCK_N];
            alignas(kSharedMemoryAlignment) nv_bfloat16 l2[kNumEpilogueWarpgroups][STORE_BLOCK_M * BLOCK_N];
        } smem_d;

        alignas(kSharedMemoryAlignment) a_dtype_t smem_a[kNumStages][LOAD_BLOCK_M * BLOCK_K];
        alignas(kSharedMemoryAlignment) weight_dtype_t smem_b[kNumStages][LOAD_BLOCK_N * BLOCK_K];
        uint32_t smem_sfa[kNumStages][SF_BLOCK_M * (BLOCK_K / 128)];
        uint32_t smem_sfb[kNumStages][SF_BLOCK_N * (BLOCK_K / 128)];
        float2 amax_reduction[kNumEpilogueWarps][AMAX_REDUCTION_WARP_BUFFER_SIZE];
        task_info_t task_infos[kNumScheduleStages];
        Barrier dispatch_barriers[kNumDispatchWarps];
        Barrier full_barriers[kNumStages];
        Barrier empty_barriers[kNumStages];
        Barrier tmem_full_barriers[kNumEpilogueStages];
        Barrier tmem_empty_barriers[kNumEpilogueStages];
        Barrier combine_barriers[kNumEpilogueWarps * 2];
        Barrier task_info_full_barriers[kNumScheduleStages];
        Barrier task_info_empty_barriers[kNumScheduleStages];
        uint32_t tmem_ptr_in_smem;
    };

    static_assert(not kCountReady or sizeof(SharedStorage) == 226 * 1024);
    constexpr uint32_t kNumReusableSmemBytes = offsetof(SharedStorage, dispatch_barriers);
    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buffer);

    // Send buffers
    constexpr auto pull_layout = layout::Data(kNumBytesPerPull);
    auto const smem_send_buffers
        = layout::Buffer(pull_layout, kNumDispatchWarps, 1, static_cast<void*>(shared_storage.dispatch_send_buffer));

    // Tensor memory size
    constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumEpilogueStages;
    constexpr uint32_t kNumSFATmemCols = SF_BLOCK_M / 32;
    constexpr uint32_t kNumSFBTmemCols = SF_BLOCK_N / 32;
    constexpr uint32_t kNumTmemCols
        = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFATmemCols + kNumSFBTmemCols>();
    constexpr uint32_t kTmemStartColOfSFA = kNumAccumTmemCols;
    constexpr uint32_t kTmemStartColOfSFB = kNumAccumTmemCols + kNumSFATmemCols;
    DG_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512, "Invalid tensor memory columns");

    // A cluster sync is essential for 2CTA tensor memory allocation
    comm::cluster_sync_with_relaxed_arrive();

    // Initialization
    if (warp_idx == 0)
    {
        // Clean shared memory
        if (cute::elect_one_sync())
        {
            // The bytes must be 8 bytes aligned
            ptx::st_shared_bulk(shared_storage.expert_token_count,
                math::constexpr_align<uint32_t>(kNumExperts * sizeof(count_t), kSharedMemoryAlignment));
        }
    }
    else if (warp_idx == 1)
    {
// Init m-barriers for dispatch
#pragma unroll
        for (uint32_t i = lane_idx; i < kNumDispatchWarps; i += 32)
            shared_storage.dispatch_barriers[i].init(1);
        cutlass::arch::fence_barrier_init();
    }
    else if (warp_idx == 2)
    {
        // Init GEMM barriers
        if (cute::elect_one_sync())
        {
#pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++i)
            {
                // Arrive at 2 CTAs, A + B
                shared_storage.full_barriers[i].init(2 * 2);
                shared_storage.empty_barriers[i].init(1);
            }
#pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueStages; ++i)
            {
                // Arrive at all CTAs
                shared_storage.tmem_full_barriers[i].init(1);
                // Arrive only at the leader CTA
                shared_storage.tmem_empty_barriers[i].init(2 * kNumEpilogueThreads);
            }
#pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++i)
                shared_storage.combine_barriers[i].init(1);
#pragma unroll
            for (uint32_t i = 0; i < kNumScheduleStages; ++i)
            {
                shared_storage.task_info_full_barriers[i].init(1);
                shared_storage.task_info_empty_barriers[i].init(kNumScheduleConsumerThreads);
            }
        }
        cutlass::arch::fence_barrier_init();
    }
    else if (warp_idx == 3)
    {
        // Allocate tensor memory
        Allocator().allocate(kNumTmemCols, &shared_storage.tmem_ptr_in_smem);
    }
    cute::cluster_sync();

    // Wait for primary kernel completion
    cudaGridDependencySynchronize();

    // Task scheduler
    using base_scheduler_t = sched::MegaMoEScheduler<BLOCK_M, BLOCK_N, BLOCK_K, L1_SHAPE_N, L1_SHAPE_K, L2_SHAPE_N,
        L2_SHAPE_K, kNumExpertsPerRank, kNumSMs, kNumRanks, kNumRingBlocks, kNumSharedExperts>;
    using scheduler_t = cute::conditional_t<kBf16Shared,
        DecodeSharedScheduler<base_scheduler_t, BLOCK_M, BLOCK_N, kNumSMs, kDecodeSharedDownEvery>, base_scheduler_t>;
    auto scheduler = scheduler_t(workspace, shared_storage.task_info_full_barriers,
        shared_storage.task_info_empty_barriers, shared_storage.task_infos);

    // MMA pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx)
    {
        ++k_block_idx;

        // Flip phases only if reach the next first stage
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // Intra-SM Barrier indices
    constexpr uint32_t kDispatchBarrierIdx = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx = 3;

    // NVLink barrier tags
    constexpr uint32_t kBeforeDispatchPullBarrierTag = 1;
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag = 2;

    // Adjust registers
    // NOTES: more experts per rank will cost more schedulers' registers
    constexpr bool kUseMoreEpilogueRegisters = kNumExpertsPerRank <= 64;
    constexpr uint32_t kNumDispatchRegisters = kUseMoreEpilogueRegisters ? 48 : 96;
    constexpr uint32_t kNumNonEpilogueRegisters = kUseMoreEpilogueRegisters ? 40 : 88;
    constexpr uint32_t kNumEpilogueRegisters = kUseMoreEpilogueRegisters ? 208 : 160;
    DG_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads + kNumNonEpilogueRegisters * kNumNonEpilogueThreads
                + kNumEpilogueRegisters * kNumEpilogueThreads
            <= 64512,
        "Too many registers");

    // Grid sync index assignments (dispatch and epilogue use separate counters to avoid conflicts)
    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kEpilogueGridSyncIndex = 1;

    // Different warp roles
    if (warp_idx < kNumDispatchWarps)
    {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();

        // Dispatch warps
        DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
        constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;
        auto const read_topk_idx = [&](auto const& process)
        {
// TODO: figure out better unrolling
// Now, `unroll` is better than `unroll 8`
#pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp; i < num_tokens;
                 i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp)
            {
                // Allocate slots for each token-topk
                int expert_idx = -1;
                if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes)
                {
                    expert_idx = static_cast<int>(
                        buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[i * kNumTopk + lane_idx]);
                    if (expert_idx >= 0)
                        process(i * kNumTopk + lane_idx, expert_idx);
                }
                __syncwarp();
            }
        };

        if (not kZeroSkip or sm_idx * kNumDispatchWarps * kNumTokensPerWarp < num_tokens)
        {
            // Count experts' tokens
            read_topk_idx(
                [&](uint32_t const& token_topk_idx, int const& expert_idx)
                {
                    if constexpr (sizeof(count_t) == sizeof(uint32_t))
                        atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);
                    else
                        add_count16(shared_storage.expert_token_count, expert_idx);
                });
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

// Get SM offset (~6.5 us)
#pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
            {
                const uint32_t count = shared_storage.expert_token_count[i];
                if (not kZeroSkip or count != 0)
                {
                    const uint64_t send_value = (kZeroSkip ? 0ull : (1ull << 32)) | count;
                    shared_storage.expert_token_count[i]
                        = static_cast<count_t>(ptx::atomic_add(workspace.get_expert_send_count_ptr(i), send_value));
                }
            }
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

            // Write source indices (~2 us with 512 tokens)
            read_topk_idx(
                [&](uint32_t const& token_topk_idx, int const& expert_idx)
                {
                    const auto dst_rank_idx = expert_idx / kNumExpertsPerRank;
                    uint32_t dst_slot_idx;
                    if constexpr (sizeof(count_t) == sizeof(uint32_t))
                        dst_slot_idx = atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);
                    else
                        dst_slot_idx = add_count16(shared_storage.expert_token_count, expert_idx);
                    const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                        expert_idx % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
                    *sym_buffer.map(dst_ptr, dst_rank_idx) = token_topk_idx;
                });
        }

        // Grid sync
        comm::grid_sync<kNumSMs, kDispatchGridSyncIndex>(workspace, sm_idx, thread_idx, barrier_timeout_seconds,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); });

        // Write expert count
        if (sm_idx == 0)
        {
            // Push this launch's grid index to every peer for tagging combine readiness; +1 differs from a zeroed
            // workspace
            DG_STATIC_ASSERT(kNumRanks <= kNumDispatchThreads, "Insufficient threads for the grid index push");
            if (not kCountReady and thread_idx < kNumRanks)
                *sym_buffer.map(workspace.get_peer_grid_idx_ptr(sym_buffer.rank_idx), thread_idx)
                    = ptx::get_grid_idx() + 1;
            __syncwarp();

#pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
            {
                auto const dst_rank_idx = i / kNumExpertsPerRank;
                auto const dst_local_expert_idx = i % kNumExpertsPerRank;
                // The grid sync accounts for all CTAs, including those that skipped zero counts.
                auto const sent = *workspace.get_expert_send_count_ptr(i);
                auto const expert_status = kZeroSkip ? (static_cast<uint64_t>(kNumSMs) << 32) | sent : sent;
                *sym_buffer.map(
                    workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx), dst_rank_idx)
                    = expert_status & 0xffffffff;
                ptx::atomic_add_sys(
                    sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
                    expert_status);
            }
        }
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        // Barrier before pulling
        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads, kDispatchGridSyncIndex,
            kBeforeDispatchPullBarrierTag>(
            workspace, sym_buffer, sm_idx, thread_idx, barrier_timeout_seconds,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            /* After the grid sync above, there is no more writes by other SMs (except 0) */ false,
            /* After the NVLink barrier, there is a grid sync */ true);

        // Ensure the epilogue barrier cannot run with the pull barrier
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Pull token data and SF from remote ranks into local L1 buffer
        uint32_t pull_mbarrier_phase = 0;
        auto const pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(0);
        auto const pull_mbarrier = &shared_storage.dispatch_barriers[warp_idx];

        // Per-rank counts for current expert (re-loaded when expert changes)
        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        int current_expert_idx = -1;
        uint32_t stored_rank_count[kNumRanksPerLane] = {};
        uint32_t expert_start_idx = 0, expert_end_idx = 0;
        uint32_t expert_pool_block_offset = 0;

        // Wait token data arrival
        scheduler.fetch_expert_recv_count();

        constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumDispatchWarps;
        for (uint32_t token_idx = sm_idx * kNumDispatchWarps + warp_idx;; token_idx += kNumGlobalWarps)
        {
            // Advance expert until within the range
            int old_expert_idx = current_expert_idx;
            while (token_idx >= expert_end_idx)
            {
                if (++current_expert_idx >= kNumExpertsPerRank)
                    break;

                // Update pool block offset for the new expert
                expert_pool_block_offset += math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M);

                // Move start and end to the next expert
                expert_start_idx = expert_end_idx;
                expert_end_idx += scheduler.get_num_tokens(current_expert_idx);
            }

            // Finish all tokens
            if (current_expert_idx >= kNumExpertsPerRank)
                break;

            // Load per-rank counts when expert changes
            if (old_expert_idx != current_expert_idx)
            {
                old_expert_idx = current_expert_idx;
#pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++i)
                {
                    const uint32_t j = i * 32 + lane_idx;
                    // TODO: this is not coalesced
                    stored_rank_count[i] = j < kNumRanks
                        ? static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(j, current_expert_idx))
                        : 0;
                }
            }

            // Round-robin rank selection via iterative min-peeling
            uint32_t current_rank_in_expert_idx;
            uint32_t remaining[kNumRanksPerLane];
#pragma unroll
            for (uint32_t i = 0; i < kNumRanksPerLane; ++i)
                remaining[i] = stored_rank_count[i];
            uint32_t offset = 0;
            uint32_t token_idx_in_expert = token_idx - expert_start_idx;
            uint32_t slot_idx = token_idx_in_expert;
            uint32_t token_idx_in_rank;
            while (true)
            {
                // Compute active count and min across all ranks
                // NOTES: reduce within each lane first, then warp-reduce once
                uint32_t num_actives_in_lane = 0;
                uint32_t min_in_lane = 0xffffffff;
#pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++i)
                {
                    num_actives_in_lane += remaining[i] > 0;
                    if (remaining[i] > 0)
                        min_in_lane = cute::min(min_in_lane, remaining[i]);
                }
                const uint32_t num_active_ranks = __reduce_add_sync(0xffffffff, num_actives_in_lane);
                const uint32_t length = __reduce_min_sync(0xffffffff, min_in_lane);

                // Hit in the current round
                const uint32_t num_round_tokens = length * num_active_ranks;
                if (slot_idx < num_round_tokens)
                {
                    const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
                    uint32_t num_seen_ranks = 0;
                    current_rank_in_expert_idx = 0;
#pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++i)
                    {
                        const uint32_t mask = __ballot_sync(0xffffffff, remaining[i] > 0);
                        const uint32_t num_active_lanes = __popc(mask);
                        if (slot_idx_in_round >= num_seen_ranks
                            and slot_idx_in_round < num_seen_ranks + num_active_lanes)
                            current_rank_in_expert_idx
                                = i * 32 + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
                        num_seen_ranks += num_active_lanes;
                    }
                    token_idx_in_rank = offset + (slot_idx / num_active_ranks);
                    break;
                }

                // Move into the next round
                slot_idx -= num_round_tokens;
                offset += length;
#pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++i)
                    remaining[i] -= cute::min(remaining[i], length);
            }

            // Read source token-topk index (written by remote dispatch via NVLink)
            const uint32_t src_token_topk_idx = *workspace.get_src_token_topk_idx_ptr(
                current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx = src_token_topk_idx % kNumTopk;

            // Hidden bytes are divided into chunks
            constexpr uint32_t kNumChunks = kHidden / kNumBytesPerPull;
            DG_STATIC_ASSERT(kNumChunks * kNumBytesPerPull == kHidden, "kNumBytesPerPull must divide hidden");

            // TMA load token from remote rank and store into local
            const uint32_t pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
            const uint32_t pool_block_idx = pool_token_idx / BLOCK_M;

            // Wait for ring buffer slot to be available (previous consumer must have finished all N blocks)
            constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
            auto const l1_empty_count_target = (pool_block_idx / kNumRingBlocks) * kNumL1BlockNs;
            if (l1_empty_count_target > 0)
            {
                auto const empty_ptr = workspace.get_l1_empty_count_ptr(pool_block_idx % kNumRingBlocks);
                while (ptx::ld_acq(empty_ptr) < l1_empty_count_target)
                    ;
            }

            auto const src_base_ptr = sym_buffer.map(
                buffer.input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), current_rank_in_expert_idx);
            auto const dst_base_ptr
                = buffer.l1_token_buffer.get_data_buffer(pool_token_idx % kNumRingTokens).get_base_ptr();
            auto const issue_and_wait_pull_store = [&](uint32_t const& i)
            {
                ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
                ptx::tma_store_1d(math::advance_ptr(dst_base_ptr, i * kNumBytesPerPull), pull_buffer.get_base_ptr(),
                    kNumBytesPerPull);
                cute::tma_store_arrive();
                ptx::tma_store_wait<0>();
            };
            if (cute::elect_one_sync())
            {
#pragma unroll
                for (uint32_t i = 0; i < kNumChunks; ++i)
                {
                    ptx::tma_load_1d(pull_buffer.get_base_ptr(), math::advance_ptr(src_base_ptr, i * kNumBytesPerPull),
                        pull_mbarrier, kNumBytesPerPull);
                    ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumBytesPerPull);
                    i != (kNumChunks - 1) ? issue_and_wait_pull_store(i) : void();
                }
            }
            __syncwarp();

            // Load the weight first, so that its remote latency overlaps with the SF copy below
            auto const weight = kRelu2
                ? 1.0f
                : *sym_buffer.map(buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx,
                    current_rank_in_expert_idx);

            // Load and store SF (overlaps with last chunk's TMA load from remote)
            constexpr uint32_t kNumSFUint32 = kHidden / 128;
            DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % 128 == 0, "Invalid SF");
            auto const remote_sf_ptr
                = sym_buffer.map(buffer.input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>(),
                    current_rank_in_expert_idx);
            auto const local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t token_idx_in_block = token_idx_in_expert % BLOCK_M;
            auto const sf_ring_token_idx = ring_block_idx * SF_BLOCK_M + transform_sf_token_idx(token_idx_in_block);
#pragma unroll
            for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFUint32, 32u); ++i)
            {
                const uint32_t j = i * 32 + lane_idx;
                if (j < kNumSFUint32)
                    local_sf_ptr[j * kNumSFRingTokens + sf_ring_token_idx] = remote_sf_ptr[j];
            }
            __syncwarp();

            // Store weights and metadata
            if (cute::elect_one_sync())
            {
                if constexpr (not kRelu2)
                    *buffer.l1_topk_weights_buffer.get_data_buffer(pool_token_idx % kNumRingTokens)
                         .template get_base_ptr<float>()
                        = weight;

                // Write source metadata for combine write-back (logical pool token)
                *workspace.get_token_src_metadata_ptr(pool_token_idx)
                    = {current_rank_in_expert_idx, src_token_idx, src_topk_idx};

                // Complete last chunk's store
                issue_and_wait_pull_store(kNumChunks - 1);
                bool const is_last_token = (token_idx == expert_end_idx - 1);
                ptx::red_add_rel(workspace.get_l1_full_count_ptr(pool_block_idx % kNumRingBlocks),
                    is_last_token ? BLOCK_M - (token_idx_in_expert % BLOCK_M) : 1u);
            }
            __syncwarp();
        }

        // Clean workspace for the next usage, and also do cumulative stats
        // NOTES: it is overlapped with combine reduction epilogue
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        DG_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
        if (sm_idx == 0)
        {
// SM 0: clear expert send count and schedule task counters
#pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
                *workspace.get_expert_send_count_ptr(i) = 0;
            if (warp_idx == 0 and cute::elect_one_sync())
            {
                *workspace.get_l1_task_count_ptr() = 0;
                *workspace.get_l2_task_count_ptr() = 0;
                *workspace.get_shared_l1_task_count_ptr() = 0;
                *workspace.get_shared_l2_task_count_ptr() = 0;
            }
            __syncwarp();
            for (uint32_t i = thread_idx; i < workspace.num_shared_l2_pool_blocks; i += kNumDispatchThreads)
                *workspace.get_shared_l2_full_count_ptr(i) = 0;
            __syncwarp();
        }
        else
        {
            // Other SMs: clean blocks
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1)
            {
                // Read expert token count before clearing
                auto const num_recv_tokens = static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(i));
                auto const num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);

                // Compute expert pool block offset
                expert_pool_block_offset = scheduler.get_pool_block_offset(i);

                // Wait read count ready
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

                // Clean expert token count, and add cumulative results
                DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
                if (warp_idx == 0)
                {
                    *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                }
                else if (warp_idx == 1)
                {
                    if constexpr (not kRelu2)
                    {
                        if (cute::elect_one_sync() and stats_or_norm != nullptr)
                            ptx::red_add(stats_or_norm + i, static_cast<int>(num_recv_tokens));
                    }
                    __syncwarp();
                }

                // Clean per-rank token count
                for (uint32_t j = thread_idx; j < kNumRanks; j += kNumDispatchThreads)
                    *workspace.get_expert_recv_count_ptr(j, i) = 0;
                __syncwarp();

                // Clean L1 and L2 full stuffs and ring buffer counts
                for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads)
                {
                    *workspace.get_l1_full_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l1_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l2_full_mask_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                    *workspace.get_l2_empty_count_ptr((expert_pool_block_offset + j) % kNumRingBlocks) = 0;
                }
                __syncwarp();
            }
        }

        // Wait for all ranks to finish cleaning
        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads, kDispatchGridSyncIndex,
            kAfterWorkspaceCleanBarrierTag>(
            workspace, sym_buffer, sm_idx, thread_idx, barrier_timeout_seconds,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            /* Before the NVLink barrier, there is a grid sync */ true,
            /* At the end of kernel does not need to sync */ false);
    }
    else if (warp_idx == kNumDispatchWarps)
    {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for tokens with SFA
        task_info_t task_info;
        while (scheduler.get_next_task(task_info))
        {
            if constexpr (kBf16Shared)
            {
                if (task_info.is_shared())
                {
                    // BF16 rows of 64 channels fill the same 128-byte swizzled stage rows as FP8 rows of 128.
                    bool const up = task_info.block_phase == sched::BlockPhase::SharedLinear1;
                    auto const* tensor_map = up ? &tensor_map_bf16_shared_acts : &tensor_map_bf16_shared_inter_load;
                    const uint32_t block_idx = task_info.pool_block_idx;
                    if (not up)
                    {
                        // Every up projection tile of this M block is stored.
                        auto const ptr = workspace.get_shared_l2_full_count_ptr(block_idx);
                        while (ptx::ld_acq(ptr) != kNumSharedL1BlockNs)
                            ;
                        asm volatile("fence.proxy.async.global;" ::: "memory");
                    }
                    uint32_t m_idx = block_idx * BLOCK_M;
                    if (not is_leader_cta)
                        m_idx += task_info.get_umma_aligned_valid_m() / 2;
                    const uint32_t num_k_blocks = task_info.shape_k / kSharedBlockK;
                    for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx))
                    {
                        shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);
                        if (cute::elect_one_sync())
                        {
                            tma::copy<kSharedBlockK, LOAD_BLOCK_M, kSwizzleAMode, shared_dtype_t>(tensor_map,
                                &shared_storage.full_barriers[stage_idx],
                                reinterpret_cast<shared_dtype_t*>(shared_storage.smem_a[stage_idx]),
                                k_block_idx * kSharedBlockK, m_idx, 2);
                            if (is_leader_cta)
                            {
                                shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                                    2 * LOAD_BLOCK_M * kSharedBlockK * sizeof(shared_dtype_t));
                            }
                            else
                            {
                                shared_storage.full_barriers[stage_idx].arrive(0u);
                            }
                        }
                        __syncwarp();
                    }
                    continue;
                }
            }
            auto tensor_map_a_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_acts
                : task_info.block_phase == sched::BlockPhase::Linear2                   ? &tensor_map_l2_acts
                : task_info.block_phase == sched::BlockPhase::SharedLinear1
                ? &tensor_map_shared_l1_acts
                :
                /*task_info.block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts;
            uint32_t load_rows = LOAD_BLOCK_M;
            if constexpr (kCountReady)
            {
                static_assert(BLOCK_M == 128 and (not kHasShared or kBf16Shared));
                // Each spare descriptor maps a shorter transfer for an expert tail.
                auto const half = task_info.get_umma_aligned_valid_m() / 2;
                bool const first = task_info.block_phase == sched::BlockPhase::Linear1;
                load_rows = half <= 8 ? 8u : ((half + 15u) & ~15u);
                if (half <= 16)
                {
                    auto const* small = first ? &tensor_map_shared_l1_acts : &tensor_map_shared_l2_acts;
                    auto const* medium = first ? &tensor_map_shared_l1_acts_sf : &tensor_map_shared_l2_acts_sf;
                    tensor_map_a_ptr = half <= 8 ? small : medium;
                }
                else if (half <= 48)
                {
                    auto const* large = first ? &tensor_map_shared_l1_weights : &tensor_map_shared_l2_weights;
                    auto const* larger = first ? &tensor_map_shared_l1_weights_sf : &tensor_map_shared_l2_weights_sf;
                    tensor_map_a_ptr = half <= 32 ? large : larger;
                }
            }
            auto const tensor_map_sfa_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_acts_sf
                : task_info.block_phase == sched::BlockPhase::Linear2                           ? &tensor_map_l2_acts_sf
                : task_info.block_phase == sched::BlockPhase::SharedLinear1
                ? &tensor_map_shared_l1_acts_sf
                :
                /*task_info.block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts_sf;
            auto const num_k_blocks = math::ceil_div(task_info.shape_k, BLOCK_K);

            // Compute pool block offset for this expert
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;

            // Wait the entire token arrival
            if (task_info.block_phase == sched::BlockPhase::Linear1)
            {
                auto const ptr = workspace.get_l1_full_count_ptr(block_idx);
                auto const num_expected_tokens = BLOCK_M * (pool_block_idx / kNumRingBlocks + 1);
                while (ptx::ld_acq(ptr) != num_expected_tokens)
                    ;
                if constexpr (kCountReady)
                    asm volatile("fence.proxy.async.global;" ::: "memory");
            }
            else if (task_info.block_phase == sched::BlockPhase::SharedLinear2)
            {
                auto const ptr = workspace.get_shared_l2_full_count_ptr(block_idx);
                auto const num_expected_blocks = (SHARED_L2_SHAPE_K / BLOCK_N) * 2;
                while (ptx::ld_acq(ptr) != num_expected_blocks)
                    ;
            }

            L2KBlockDependency l2_k_block_dependency(
                workspace.get_l2_full_mask_ptr(ring_block_idx), pool_block_idx / kNumRingBlocks);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx))
            {
                if (task_info.block_phase == sched::BlockPhase::Linear2)
                {
                    l2_k_block_dependency.wait(k_block_idx);
                    // L1 emits each scale with generic stores. The consumer uses TMA.
                    if constexpr (kCountReady)
                        asm volatile("fence.proxy.async.global;" ::: "memory");
                }

                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Compute token offsets from block index
                uint32_t m_idx = block_idx * BLOCK_M;
                uint32_t k_idx = k_block_idx * BLOCK_K;
                const uint32_t sfa_m_idx = block_idx * SF_BLOCK_M;
                uint32_t sfa_k_idx = k_block_idx * (BLOCK_K / 128);

                // Add 2 CTA offsets for non-leader CTA
                if (not is_leader_cta)
                    m_idx += task_info.get_umma_aligned_valid_m() / 2;

                // TMA copy tokens and SFA, then arrive at full barrier
                if (cute::elect_one_sync())
                {
                    tma::copy<BLOCK_K, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(tensor_map_a_ptr,
                        &shared_storage.full_barriers[stage_idx], shared_storage.smem_a[stage_idx], k_idx, m_idx, 2);
                    tma::copy<SF_BLOCK_M, 1, 0>(tensor_map_sfa_ptr, &shared_storage.full_barriers[stage_idx],
                        shared_storage.smem_sfa[stage_idx], sfa_m_idx, sfa_k_idx, 2);
                    if (is_leader_cta)
                    {
                        shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                            2 * (load_rows * BLOCK_K * sizeof(a_dtype_t) + sizeof(SharedStorage::smem_sfa[0])));
                    }
                    else
                    {
                        shared_storage.full_barriers[stage_idx].arrive(0u);
                    }
                }
                __syncwarp();
            }
        }
    }
    else if (warp_idx == kNumDispatchWarps + 1)
    {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for weights with SF
        task_info_t task_info;
        while (scheduler.get_next_task(task_info))
        {
            if constexpr (kBf16Shared)
            {
                if (task_info.is_shared())
                {
                    bool const up = task_info.block_phase == sched::BlockPhase::SharedLinear1;
                    auto const* tensor_map = up ? &tensor_map_bf16_shared_up : &tensor_map_bf16_shared_down;
                    const uint32_t n_idx = (task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u)) * BLOCK_N;
                    const uint32_t num_k_blocks = task_info.shape_k / kSharedBlockK;
                    for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx))
                    {
                        shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);
                        if (cute::elect_one_sync())
                        {
                            tma::copy<kSharedBlockK, LOAD_BLOCK_N, kSwizzleBMode, shared_dtype_t>(tensor_map,
                                &shared_storage.full_barriers[stage_idx],
                                reinterpret_cast<shared_dtype_t*>(shared_storage.smem_b[stage_idx]),
                                k_block_idx * kSharedBlockK, n_idx, 2);
                            if (is_leader_cta)
                            {
                                shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                                    2 * LOAD_BLOCK_N * kSharedBlockK * sizeof(shared_dtype_t));
                            }
                            else
                            {
                                shared_storage.full_barriers[stage_idx].arrive(0u);
                            }
                        }
                        __syncwarp();
                    }
                    continue;
                }
            }
            auto const tensor_map_b_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_weights
                : task_info.block_phase == sched::BlockPhase::Linear2                         ? &tensor_map_l2_weights
                : task_info.block_phase == sched::BlockPhase::SharedLinear1
                ? &tensor_map_shared_l1_weights
                :
                /*task_info.block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights;
            auto const tensor_map_sfb_ptr = task_info.block_phase == sched::BlockPhase::Linear1
                ? &tensor_map_l1_weights_sf
                : task_info.block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_weights_sf
                : task_info.block_phase == sched::BlockPhase::SharedLinear1
                ? &tensor_map_shared_l1_weights_sf
                :
                /*task_info.block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights_sf;

            auto const shape_k = task_info.shape_k;
            auto const shape_n = task_info.shape_n;
            auto const shape_sfb_k = math::ceil_div(shape_k, kGranK * 4u);
            auto const n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            auto const num_k_blocks = math::ceil_div(shape_k, BLOCK_K);

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx))
            {
                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Compute weight offset
                uint32_t n_idx = task_info.is_shared() ? n_block_idx * BLOCK_N
                                                       : task_info.local_expert_idx * shape_n + n_block_idx * BLOCK_N;
                uint32_t k_idx = k_block_idx * BLOCK_K;
                uint32_t sfb_n_idx = n_block_idx * BLOCK_N;
                uint32_t sfb_k_idx = task_info.is_shared()
                    ? k_block_idx * (BLOCK_K / 128)
                    : task_info.local_expert_idx * shape_sfb_k + k_block_idx * (BLOCK_K / 128);

                // TMA copy weights with SF
                if (cute::elect_one_sync())
                {
                    if (task_info.is_shared())
                    {
                        tma::copy<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, shared_b_dtype_t>(tensor_map_b_ptr,
                            &shared_storage.full_barriers[stage_idx],
                            reinterpret_cast<shared_b_dtype_t*>(shared_storage.smem_b[stage_idx]), k_idx, n_idx, 2);
                        tma::copy<BLOCK_N, 1, 0>(tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx],
                            shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                        if (is_leader_cta)
                        {
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                                sizeof(SharedStorage::smem_b[0]) * 2 + sizeof(SharedStorage::smem_sfb[0]) * 2);
                        }
                        else
                        {
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                        }
                    }
                    else
                    {
                        if constexpr (kTrtllmWeights)
                        {
                            DG_STATIC_ASSERT(kRelu2 and BLOCK_N == 128 and BLOCK_K == 128 and not kIsWeightFP8,
                                "Expected MXFP4 128x128 weight tiles");
                            // The tensor maps expose TRTLLM-Gen rows in logical output order.
                            constexpr auto hint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
                            auto* mbar = reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]);
                            cute::SM100_TMA_2SM_LOAD_4D::copy(tensor_map_b_ptr, mbar, hint,
                                shared_storage.smem_b[stage_idx], k_idx, 0, 0, n_idx / 32);
                            cute::SM100_TMA_2SM_LOAD_4D::copy(tensor_map_sfb_ptr, mbar, hint,
                                shared_storage.smem_sfb[stage_idx], 0, 0, 0, (n_idx / 128) * shape_sfb_k + k_block_idx);
                        }
                        else
                        {
                            tma::copy<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t>(tensor_map_b_ptr,
                                &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], k_idx,
                                n_idx, 2);
                            tma::copy<BLOCK_N, 1, 0>(tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx],
                                shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                        }
                        if (is_leader_cta)
                        {
                            constexpr uint32_t kNumWeightBytes
                                = sizeof(SharedStorage::smem_b[0]) * 2 / (kIsWeightFP8 ? 1 : 2);
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                                kNumWeightBytes + sizeof(SharedStorage::smem_sfb[0]) * 2);
                        }
                        else
                        {
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                        }
                    }
                }
                __syncwarp();
            }
        }
    }
    else if (warp_idx == kNumDispatchWarps + 2)
    {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM MMA issue warp (only the leader CTA will run)
        if (is_leader_cta)
        {
            // Make instruction descriptor with block scaling
            // NOTES: always swap A/B
            auto routed_instr_desc = cute::UMMA::make_instr_desc_block_scaled<weight_dtype_t, a_dtype_t, float,
                cutlass::float_ue8m0_t, UMMA_M, UMMA_N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
            auto shared_instr_desc = cute::UMMA::make_instr_desc_block_scaled<shared_b_dtype_t, a_dtype_t, float,
                cutlass::float_ue8m0_t, UMMA_M, UMMA_N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
            auto sf_desc = mma::sm100::make_sf_desc(nullptr);

            DG_STATIC_ASSERT(sizeof(weight_dtype_t) == sizeof(shared_b_dtype_t),
                "Weight SMEM descriptors must use identical addressing");
            DG_STATIC_ASSERT(kNumStages <= 32, "Too many stages");
            auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_M, UMMA_BLOCK_K, kSwizzleAMode>(
                shared_storage.smem_a[0], 0, 0);
            auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, UMMA_BLOCK_K, kSwizzleBMode>(
                shared_storage.smem_b[0], 0, 0);
            const uint32_t a_desc_lo = a_desc.lo;
            const uint32_t b_desc_lo = b_desc.lo;

            // Checks for MMA instructions
            DG_STATIC_ASSERT((UMMA_M == 64 and UMMA_N % 8 == 0 and 8 <= UMMA_N and UMMA_N <= 256)
                    or (UMMA_M == 128 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256)
                    or (UMMA_M == 256 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256),
                "Invalid MMA instruction shape");

            // Persistently schedule over blocks
            uint32_t current_iter_idx = 0;
            task_info_t task_info;
            while (scheduler.get_next_task(task_info))
            {
                if constexpr (kBf16Shared)
                {
                    if (task_info.is_shared())
                    {
                        // BF16 x BF16 -> FP32: four K = 16 instructions per 128-byte stage row.
                        auto instr = cute::UMMA::make_instr_desc<shared_dtype_t, shared_dtype_t, float, UMMA_M, UMMA_N,
                            cute::UMMA::Major::K, cute::UMMA::Major::K>();
                        mma::sm100::update_instr_desc_with_umma_n(instr, task_info.get_umma_aligned_valid_m());
                        auto shared_a = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_M, kSharedBlockK,
                            kSwizzleAMode>(reinterpret_cast<shared_dtype_t*>(shared_storage.smem_a[0]), 0, 0);
                        auto shared_b = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, kSharedBlockK,
                            kSwizzleBMode>(reinterpret_cast<shared_dtype_t*>(shared_storage.smem_b[0]), 0, 0);
                        const uint32_t shared_a_lo = shared_a.lo;
                        const uint32_t shared_b_lo = shared_b.lo;
                        auto const accum_stage_idx = current_iter_idx % kNumEpilogueStages;
                        auto const accum_phase = (current_iter_idx++ / kNumEpilogueStages) & 1;
                        shared_storage.tmem_empty_barriers[accum_stage_idx].wait(accum_phase ^ 1);
                        ptx::tcgen05_after_thread_sync();
                        const uint32_t num_k_blocks = task_info.shape_k / kSharedBlockK;
                        for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx))
                        {
                            shared_storage.full_barriers[stage_idx].wait(phase);
                            ptx::tcgen05_after_thread_sync();
                            const uint32_t a_base = shared_a_lo + stage_idx * sizeof(SharedStorage::smem_a[0]) / 16;
                            const uint32_t b_base = shared_b_lo + stage_idx * sizeof(SharedStorage::smem_b[0]) / 16;
                            if (cute::elect_one_sync())
                            {
#pragma unroll
                                for (uint32_t k = 0; k < kSharedBlockK / 16; ++k)
                                {
                                    shared_a.lo = mma::sm100::advance_umma_desc_lo<cute::UMMA::Major::K, LOAD_BLOCK_M,
                                        kSwizzleAMode, shared_dtype_t>(a_base, 0, k * 16);
                                    shared_b.lo = mma::sm100::advance_umma_desc_lo<cute::UMMA::Major::K, LOAD_BLOCK_N,
                                        kSwizzleBMode, shared_dtype_t>(b_base, 0, k * 16);
                                    ptx::SM100_MMA_F16BF16_2x1SM_SS::fma(shared_b, shared_a, accum_stage_idx * UMMA_N,
                                        k_block_idx > 0 or k > 0,
                                        static_cast<uint64_t>(static_cast<uint32_t>(instr)) << 32);
                                }
                            }
                            __syncwarp();
                            constexpr uint16_t kCTAMask = (1 << 2) - 1;
                            cutlass::arch::umma_arrive_multicast_2x1SM(
                                reinterpret_cast<uint64_t*>(&shared_storage.empty_barriers[stage_idx]), kCTAMask);
                            if (k_block_idx == num_k_blocks - 1)
                                cutlass::arch::umma_arrive_multicast_2x1SM(
                                    reinterpret_cast<uint64_t*>(&shared_storage.tmem_full_barriers[accum_stage_idx]),
                                    kCTAMask);
                            __syncwarp();
                        }
                        continue;
                    }
                }
                auto const num_k_blocks = task_info.shape_k / BLOCK_K;

                // Dynamic update of UMMA N based on effective M
                auto& instr_desc = task_info.is_shared() ? shared_instr_desc : routed_instr_desc;
                mma::sm100::update_instr_desc_with_umma_n(instr_desc, task_info.get_umma_aligned_valid_m());

                // Wait tensor memory empty barrier arrival
                auto const accum_stage_idx = current_iter_idx % kNumEpilogueStages;
                auto const accum_phase = (current_iter_idx++ / kNumEpilogueStages) & 1;
                shared_storage.tmem_empty_barriers[accum_stage_idx].wait(accum_phase ^ 1);
                ptx::tcgen05_after_thread_sync();

                // Empty barrier arrival
                auto empty_barrier_arrive = [&](bool const& do_tmem_full_arrive)
                {
                    auto umma_arrive = [](const uint64_t* barrier)
                    {
                        constexpr uint16_t kCTAMask = (1 << 2) - 1;
                        cutlass::arch::umma_arrive_multicast_2x1SM(barrier, kCTAMask);
                    };
                    umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.empty_barriers[stage_idx]));

                    // NOTES: the tensor memory accumulator pipeline has nothing to do with multicasting
                    if (do_tmem_full_arrive)
                        umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.tmem_full_barriers[accum_stage_idx]));
                    __syncwarp();
                };

// Launch MMAs
#pragma unroll 2
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx))
                {
                    // Wait TMA load completion
                    shared_storage.full_barriers[stage_idx].wait(phase);
                    ptx::tcgen05_after_thread_sync();

                    const uint32_t a_desc_base_lo = a_desc_lo + stage_idx * sizeof(SharedStorage::smem_a[0]) / 16;
                    const uint32_t b_desc_base_lo = b_desc_lo + stage_idx * sizeof(SharedStorage::smem_b[0]) / 16;
                    if (cute::elect_one_sync())
                    {
#pragma unroll
                        for (uint32_t umma_k_block_idx = 0; umma_k_block_idx < BLOCK_K / UMMA_BLOCK_K;
                             ++umma_k_block_idx)
                        {
                            // UTCCP copy SFA and SFB to TMEM
                            using cute_utccp_t = cute::SM100_UTCCP_4x32dp128bit_2cta;
#pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_M / kNumUTCCPAlignedElems; ++i)
                            {
                                auto smem_ptr = shared_storage.smem_sfa[stage_idx] + umma_k_block_idx * SF_BLOCK_M
                                    + i * kNumUTCCPAlignedElems;
                                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFA + i * 4);
                            }
#pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_N / kNumUTCCPAlignedElems; ++i)
                            {
                                auto smem_ptr = shared_storage.smem_sfb[stage_idx] + umma_k_block_idx * SF_BLOCK_N
                                    + i * kNumUTCCPAlignedElems;
                                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFB + i * 4);
                            }

// Issue UMMA
#pragma unroll
                            for (uint32_t k = 0; k < UMMA_BLOCK_K / UMMA_K; ++k)
                            {
                                auto const runtime_instr_desc
                                    = mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, k, k);
                                a_desc.lo = mma::sm100::advance_umma_desc_lo<cute::UMMA::Major::K, LOAD_BLOCK_M,
                                    kSwizzleAMode, a_dtype_t>(a_desc_base_lo,
                                    umma_k_block_idx * UMMA_BLOCK_K * LOAD_BLOCK_M * sizeof(a_dtype_t), k * UMMA_K);
                                b_desc.lo = mma::sm100::advance_umma_desc_lo<cute::UMMA::Major::K, LOAD_BLOCK_N,
                                    kSwizzleBMode, weight_dtype_t>(b_desc_base_lo,
                                    umma_k_block_idx * UMMA_BLOCK_K * LOAD_BLOCK_N * sizeof(weight_dtype_t),
                                    k * UMMA_K);
                                ptx::SM100_MMA_MXF8F6F4_2x1SM_SS::fma(b_desc, a_desc, accum_stage_idx * UMMA_N,
                                    k_block_idx > 0 or umma_k_block_idx > 0 or k > 0, runtime_instr_desc,
                                    kTmemStartColOfSFB, kTmemStartColOfSFA);
                            }
                        }
                    }
                    __syncwarp();

                    // Commit to the mbarrier object
                    // No explicit `tcgen05.fence::before_thread_sync` is needed, as this is implicitly performed by
                    // `tcgen05.commit`
                    empty_barrier_arrive(k_block_idx == num_k_blocks - 1);
                }
            }

            // To safely deconstruct barriers, we need another round of waits
            if (current_iter_idx > 0)
            {
                auto const accum_phase_idx = ((current_iter_idx - 1) / kNumEpilogueStages) & 1;
                shared_storage.tmem_empty_barriers[(current_iter_idx - 1) % kNumEpilogueStages].wait(accum_phase_idx);
            }
        }
    }
    else if (warp_idx == kNumDispatchWarps + 3)
    {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // Do mainloop by the leader CTA
        if (is_leader_cta)
            scheduler.mainloop(num_tokens);
    }
    else if (warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps)
    {
        // Adjust registers
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();

        // NOTES: tensor memory addresses are simplified, as the hardware will ignore the warp index bits,
        // i.e., no need for `tmem_ptr |= (epilogue_warp_idx * 32) << 16`.
        // NOTES: we also forbid two CTAs to share the same SM and its tensor memory
        DG_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(&shared_storage.tmem_ptr_in_smem) == 0);

        // GEMM epilogue warps
        auto const epilogue_warp_idx = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
        auto const epilogue_wg_idx = epilogue_warp_idx / 4;
        auto const epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
        auto const warp_idx_in_wg = epilogue_warp_idx % 4;
        DG_STATIC_ASSERT((kNumDispatchWarps + kNumMMANonEpilogueWarps) % 4 == 0 and kNumEpilogueWarps % 4 == 0,
            "Invalid epilogue warps");

        // TODO: support effective block M
        // NOTES:
        //  - 2 warpgroups divide the whole BM into BM / 2
        //  - 4 warps divide the whole BN into BN / 4
        //  - BM / 2 is further divided into stored blocks, i.e. with `STORE_BLOCK_M` size
        //  - `STORE_BLOCK_M` in further divided into `ATOM_M`
        constexpr uint32_t WG_BLOCK_M = BLOCK_M / kNumEpilogueWarpgroups;
        constexpr uint32_t ATOM_M = 8;
        constexpr uint32_t kNumBankGroupBytes = 16u;
        constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M / ATOM_M;
        DG_STATIC_ASSERT(BLOCK_M % kNumEpilogueWarpgroups == 0, "Invalid block M");
        DG_STATIC_ASSERT(WG_BLOCK_M % STORE_BLOCK_M == 0, "Invalid warpgroup block M");
        DG_STATIC_ASSERT(STORE_BLOCK_M % ATOM_M == 0, "Invalid store block M");

        // Charge one signal from each rank before the local epilogue grid can complete.
        // Both updates are system-scope atomics, so either peer may arrive first.
        if constexpr (kCountReady)
        {
            if (sm_idx == 0 and epilogue_thread_idx < kNumRanks)
            {
                auto* local = workspace.get_combine_ready_grid_idx_ptr(epilogue_thread_idx);
                asm volatile("red.release.sys.global.add.u64 [%0], %1;" ::"l"(local), "l"(~uint64_t{0}) : "memory");
            }
        }
        DG_STATIC_ASSERT(BLOCK_N == 128, "Invalid block N");

        // Ensure the epilogue barrier cannot run with the pull barrier
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Persistently schedule over blocks
        uint32_t current_iter_idx = 0;
        task_info_t task_info;
        while (scheduler.get_next_task(task_info))
        {
            // Wait UMMA arrival
            auto const accum_stage_idx = current_iter_idx % kNumEpilogueStages;
            auto const accum_phase = (current_iter_idx++ / kNumEpilogueStages) & 1;
            shared_storage.tmem_full_barriers[accum_stage_idx].wait(accum_phase);
            ptx::tcgen05_after_thread_sync();

            // Now we can release the task
            scheduler.release_task_info();

            // Compute offsets
            // NOTES: use shuffle here to let NVCC know warp divergence won't happen
            const uint32_t valid_m = ptx::exchange(task_info.valid_m, 0);
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = pool_block_idx % kNumRingBlocks;
            const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;
            const uint32_t ring_m_idx = ring_block_idx * BLOCK_M; // Ring-buffer offset for reusable data buffers
            const uint32_t m_idx = block_idx * BLOCK_M;
            const uint32_t pool_m_idx = pool_block_idx * BLOCK_M; // Full-pool offset for non-ring metadata
            const uint32_t n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            uint32_t n_idx = n_block_idx * BLOCK_N;

            if constexpr (kBf16Shared)
            {
                if (task_info.is_shared())
                {
                    // Rounded to BF16 like a BF16 GEMM's output; the up projection then takes relu(x)^2 in FP32 and
                    // rounds once. Each warpgroup stores its row blocks through TMA, one 64-column half at a time.
                    bool const up = task_info.block_phase == sched::BlockPhase::SharedLinear1;
                    auto const* tensor_map_out = up ? &tensor_map_bf16_shared_inter_store : &tensor_map_bf16_shared_out;
                    auto* tile = shared_storage.smem_d.l2[epilogue_wg_idx];
#pragma unroll
                    for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++s)
                    {
                        if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m)
                        {
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                            break;
                        }

                        // The previous store from this tile has completed.
                        ptx::tma_store_wait<0>();
                        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
#pragma unroll
                        for (uint32_t i = 0; i < STORE_BLOCK_M / ATOM_M; ++i)
                        {
                            const uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M
                                + s * STORE_BLOCK_M + i * ATOM_M;
                            uint32_t values[ATOM_M];
                            cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                                tmem_addr, values[0], values[1], values[2], values[3]);
                            cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                                tmem_addr | 0x00100000, values[4], values[5], values[6], values[7]);
                            cutlass::arch::fence_view_async_tmem_load();
                            if (s == WG_BLOCK_M / STORE_BLOCK_M - 1 and i == STORE_BLOCK_M / ATOM_M - 1)
                            {
                                ptx::tcgen05_before_thread_sync();
                                shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                            }

                            nv_bfloat162 rows[ATOM_M / 2];
#pragma unroll
                            for (uint32_t j = 0; j < ATOM_M / 2; ++j)
                            {
                                rows[j] = math::cast_into_bf16x2(values[2 * j], values[2 * j + 1]);
                                if (up)
                                {
                                    // NaN passes through the max, as in torch.relu.
                                    auto const positive
                                        = __bfloat1622float2(__hmax2_nan(rows[j], __float2bfloat162_rn(0.f)));
                                    rows[j] = __float22bfloat162_rn(__fmul2_rn(positive, positive));
                                }
                            }
                            const uint32_t row = lane_idx % 8;
                            const uint32_t col = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
                            auto const smem_ptr = reinterpret_cast<uint8_t*>(tile)
                                + (warp_idx_in_wg / 2) * STORE_BLOCK_M * kSwizzleCDMode + i * ATOM_M * kSwizzleCDMode
                                + row * (kNumBankGroupBytes * 8) + (col ^ row) * kNumBankGroupBytes;
                            ptx::SM90_U32x4_STSM_T<nv_bfloat162>::copy(rows[0], rows[1], rows[2], rows[3], smem_ptr);
                        }
                        cutlass::arch::fence_view_async_shared();
                        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                        if constexpr (kPairReturn)
                        {
                            if (not up)
                            {
                                // A half-warp stores one 256-byte row: this rank's rows into its own partials, the
                                // partner's rows over NVLink into the partner's, as the block of this rank's half.
                                // The gathered rows are the even rank's, then the odd rank's.
                                bool const odd = sym_buffer.rank_idx & 1;
                                const uint32_t chunk = lane_idx % 16;
#pragma unroll
                                for (uint32_t j = 0; j < STORE_BLOCK_M / 8; ++j)
                                {
                                    const uint32_t row_in_store = j * 8 + warp_idx_in_wg * 2 + lane_idx / 16;
                                    const uint32_t m_idx_in_block
                                        = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + row_in_store;
                                    if (m_idx_in_block >= valid_m)
                                        break;
                                    auto const smem_ptr = reinterpret_cast<uint8_t*>(tile)
                                        + (chunk / 8) * STORE_BLOCK_M * kSwizzleCDMode + row_in_store * kSwizzleCDMode
                                        + ((chunk % 8) ^ (row_in_store % 8)) * kNumBankGroupBytes;
                                    auto const packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));
                                    const uint32_t row = m_idx + m_idx_in_block;
                                    bool const own = (row >= num_tokens) == odd;
                                    const uint32_t dst_row = own ? row : (odd ? row + num_tokens : row - num_tokens);
                                    auto* dst = math::advance_ptr<float4>(pair_partials,
                                        (static_cast<uint64_t>(dst_row) * kHidden + n_idx) * sizeof(nv_bfloat16)
                                            + chunk * sizeof(float4));
                                    *(own ? dst : sym_buffer.map(dst, sym_buffer.rank_idx ^ 1)) = packed;
                                }
                                __syncwarp();
                                continue;
                            }
                        }
                        if (warp_idx_in_wg == 0 and cute::elect_one_sync())
                        {
                            const uint32_t row_idx = m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M;
                            cute::SM90_TMA_STORE_2D::copy(tensor_map_out, tile, n_idx, row_idx);
                            cute::SM90_TMA_STORE_2D::copy(
                                tensor_map_out, tile + STORE_BLOCK_M * BLOCK_N / 2, n_idx + BLOCK_N / 2, row_idx);
                            cute::tma_store_arrive();
                        }
                        __syncwarp();
                    }

                    // The rows are in memory before the tile is reused or the down projection reads them.
                    ptx::tma_store_wait<0>();
                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                    if (up and epilogue_warp_idx == 0 and cute::elect_one_sync())
                        ptx::red_add_rel(workspace.get_shared_l2_full_count_ptr(pool_block_idx), 1u);
                    __syncwarp();
                    continue;
                }
            }

            if (task_info.block_phase == sched::BlockPhase::Linear1
                or task_info.block_phase == sched::BlockPhase::SharedLinear1)
            {
                if (not task_info.is_shared())
                {
                    // Wait L2 block empty
                    auto const l2_empty_ptr = workspace.get_l2_empty_count_ptr(ring_block_idx);
                    auto const num_expected_blocks = (L2_SHAPE_N / BLOCK_N) * (pool_block_idx / kNumRingBlocks);
                    while (ptx::ld_acq(l2_empty_ptr) != num_expected_blocks)
                        ;
                }

                // Each lane receives two tokens at four channel offsets separated by eight rows.
                constexpr uint32_t values_per_lane = kRelu2 ? 4 : 2;
                float stored_cached_weight = 1.0f;

#pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++s)
                {
                    // Early break if the entire store block is beyond the valid token range
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m)
                    {
                        ptx::tcgen05_before_thread_sync();
                        shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        break;
                    }

                    // Iterate all atoms in the store block
                    float2 activation_values[kNumAtomsPerStore][values_per_lane];
                    float2 amax_values[kNumAtomsPerStore];
#pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++i)
                    {
                        const uint32_t j = s * kNumAtomsPerStore + i;

                        // Load weights from global into register cache per 32 tokens
                        DG_STATIC_ASSERT(32 % ATOM_M == 0, "Invalid block size");
                        if (not kRelu2 and not task_info.is_shared() and (j * ATOM_M) % 32 == 0
                            and (WG_BLOCK_M % 32 == 0 or j * ATOM_M + lane_idx < WG_BLOCK_M))
                        {
                            stored_cached_weight = *buffer.l1_topk_weights_buffer
                                                        .get_data_buffer(ring_m_idx + epilogue_wg_idx * WG_BLOCK_M
                                                            + j * ATOM_M + lane_idx)
                                                        .template get_base_ptr<float>();
                        }

                        // Load weights from register cache
                        const float2 weights
                            = {ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 0),
                                ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 1)};

                        // Load from TMEM
                        uint2 raw_values[4];
                        uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M;
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                            tmem_addr, raw_values[0].x, raw_values[0].y, raw_values[1].x, raw_values[1].y);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                            tmem_addr | 0x00100000, raw_values[2].x, raw_values[2].y, raw_values[3].x, raw_values[3].y);
                        cutlass::arch::fence_view_async_tmem_load();

                        // Signal tensor memory consumed on the last atom
                        if (j == WG_BLOCK_M / ATOM_M - 1)
                        {
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        }

                        // Ungated rows keep the FP32 accumulator through the square. Combine applies the routing
                        // weight.
                        auto fp32_values = reinterpret_cast<float2*>(raw_values);
#pragma unroll
                        for (uint32_t k = 0; k < 2; ++k)
                        {
                            if constexpr (kRelu2)
                            {
#pragma unroll
                                for (uint32_t v = 2 * k; v < 2 * k + 2; ++v)
                                {
                                    auto const x = fp32_values[v];
                                    const float2 positive = {fmaxf(x.x, 0.f), fmaxf(x.y, 0.f)};
                                    activation_values[i][v] = __fmul2_rn(positive, positive);
                                }
                                continue;
                            }
                            auto bf16_gate = __float22bfloat162_rn(fp32_values[k * 2 + 0]);
                            auto bf16_up = __float22bfloat162_rn(fp32_values[k * 2 + 1]);

                            // Clamp
                            if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
                            {
                                bf16_gate = __hmin2(bf16_gate, {kActivationClamp, kActivationClamp});
                                bf16_up = __hmax2(bf16_up, {-kActivationClamp, -kActivationClamp});
                                bf16_up = __hmin2(bf16_up, {kActivationClamp, kActivationClamp});
                            }

                            if constexpr (kUseSiTU)
                            {
                                auto const raw_gate = __bfloat1622float2(bf16_gate);
                                auto const raw_up = __bfloat1622float2(bf16_up);
                                auto neg_gate_exp = make_float2(kFastMath ? __expf(-raw_gate.x) : expf(-raw_gate.x),
                                    kFastMath ? __expf(-raw_gate.y) : expf(-raw_gate.y));
                                auto const denom = __fadd2_rn({1.0f, 1.0f}, neg_gate_exp);
                                float2 sigmoid;
                                if constexpr (kFastMath)
                                {
                                    sigmoid = {math::fast_rcp(denom.x), math::fast_rcp(denom.y)};
                                }
                                else
                                {
                                    sigmoid = {1.0f / denom.x, 1.0f / denom.y};
                                }
                                auto const gate = __fmul2_rn(sigmoid,
                                    {kSiTUBeta * tanhf(raw_gate.x / kSiTUBeta),
                                        kSiTUBeta * tanhf(raw_gate.y / kSiTUBeta)});
                                auto const up = make_float2(kSiTULinearBeta * tanhf(raw_up.x / kSiTULinearBeta),
                                    kSiTULinearBeta * tanhf(raw_up.y / kSiTULinearBeta));
                                activation_values[i][k] = __fmul2_rn(__fmul2_rn(gate, up), weights);
                                continue;
                            }

                            // SwiGLU
                            auto gate = __bfloat1622float2(bf16_gate);
                            auto neg_gate_exp = make_float2(kFastMath ? __expf(-gate.x) : expf(-gate.x),
                                kFastMath ? __expf(-gate.y) : expf(-gate.y));
                            auto const denom = __fadd2_rn({1.0f, 1.0f}, neg_gate_exp);
                            if constexpr (kFastMath)
                            {
                                gate = __fmul2_rn(gate, {math::fast_rcp(denom.x), math::fast_rcp(denom.y)});
                            }
                            else
                            {
                                gate = {gate.x / denom.x, gate.y / denom.y};
                            }
                            auto const up = __bfloat1622float2(bf16_up);
                            activation_values[i][k] = __fmul2_rn(__fmul2_rn(gate, up), weights);
                        }

                        // Amax reduction (thread-level)
                        float2 thread_local_amax = {0.f, 0.f};
#pragma unroll
                        for (uint32_t k = 0; k < values_per_lane; ++k)
                        {
                            thread_local_amax.x = fmaxf(thread_local_amax.x, fabsf(activation_values[i][k].x));
                            thread_local_amax.y = fmaxf(thread_local_amax.y, fabsf(activation_values[i][k].y));
                        }

                        // Amax reduction (warp-level)
                        amax_values[i].x = math::warp_reduce<4, true>(thread_local_amax.x, math::ReduceMax<float>());
                        amax_values[i].y = math::warp_reduce<4, true>(thread_local_amax.y, math::ReduceMax<float>());

                        // Reduce amax (warp-pair-level)
                        if (not kRelu2 and lane_idx < 4)
                            shared_storage.amax_reduction[epilogue_warp_idx][i * (ATOM_M / 2) + lane_idx]
                                = amax_values[i];
                        __syncwarp();
                    }

                    // Wait shared memory release from previous TMA store
                    // And fence `shared_storage.amax_reduction`
                    const uint32_t tma_stage_idx = s % kNumTMAStoreStages;
                    ptx::tma_store_wait<kNumTMAStoreStages - 1>();
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

// Cast to FP8 E4M3 and store into shared memory
#pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++i)
                    {
                        // A ReLU warp covers a full group of 32 channels. Gated warps cover 16 each.
                        if constexpr (not kRelu2)
                        {
                            const float2 wp_amax
                                = shared_storage.amax_reduction[epilogue_warp_idx ^ 1][i * (ATOM_M / 2) + lane_idx % 4];
                            amax_values[i].x = fmaxf(amax_values[i].x, wp_amax.x);
                            amax_values[i].y = fmaxf(amax_values[i].y, wp_amax.y);
                        }

                        // Calculate SF
                        const uint2 sf_exp
                            = {math::get_ue8m0_sf_exp(amax_values[i].x), math::get_ue8m0_sf_exp(amax_values[i].y)};
                        const float2 sf_inv
                            = {math::get_ue8m0_sf_inv<float>(sf_exp.x), math::get_ue8m0_sf_inv<float>(sf_exp.y)};

                        // Cast
                        const float2 upper = __fmul2_rn(activation_values[i][0], sf_inv);
                        const float2 lower = __fmul2_rn(activation_values[i][1], sf_inv);
                        auto const fp8x4_values = __nv_fp8x4_e4m3(make_float4(upper.x, upper.y, lower.x, lower.y));

                        // Consecutive groups of eight lanes name the 16-byte rows of each stmatrix tile.
                        const uint32_t row = kRelu2 ? lane_idx % ATOM_M : lane_idx;
                        const uint32_t col = kRelu2 ? 2 * warp_idx_in_wg + (lane_idx / 8) % 2 : warp_idx_in_wg;
                        const uint32_t swizzled = col ^ (kRelu2 ? row : row / 2);
                        auto* tile = shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx];
                        auto* dst = tile + (i * ATOM_M + row) * L1_OUT_BLOCK_N + swizzled * kNumBankGroupBytes;
                        if constexpr (kRelu2)
                        {
                            auto const a = __fmul2_rn(activation_values[i][2], sf_inv);
                            auto const b = __fmul2_rn(activation_values[i][3], sf_inv);
                            auto const second = __nv_fp8x4_e4m3(make_float4(a.x, a.y, b.x, b.y));
                            ptx::SM100_U8x8_STSM_T<__nv_fp8x4_e4m3>::copy(fp8x4_values, second, dst);
                        }
                        else
                        {
                            ptx::SM100_U8x4_STSM_T<__nv_fp8x4_e4m3>::copy(fp8x4_values, dst);
                        }

                        // Each writing warp supplies one UE8M0 scale per token in this 32-column group.
                        if ((kRelu2 or warp_idx_in_wg % 2 == 0) and lane_idx < 4)
                        {
                            const uint32_t k_idx = n_block_idx * (L1_OUT_BLOCK_N / kGranK)
                                + (kRelu2 ? warp_idx_in_wg : warp_idx_in_wg / 2);
                            const uint32_t k_uint_idx = k_idx / 4, byte_idx = k_idx % 4;
                            const uint32_t mn_stride
                                = (task_info.is_shared() ? kNumSharedSFTokens : kNumSFRingTokens) * sizeof(uint32_t);
                            auto const sf_base_ptr = task_info.is_shared()
                                ? buffer.shared_l2_sf_buffer.get_base_ptr<uint8_t>()
                                : buffer.l2_sf_buffer.get_base_ptr<uint8_t>();
                            // NOTES: consecutive tokens (t, t + 1) are in the same 32-group, so `sf_idx` differs by 4
                            // NOTES: originally there was:
                            //   - `const uint32_t token_idx_in_expert = task_info.m_block_idx * BLOCK_M +
                            //   epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M + lane_idx * 2
                            //   - `task_info.pool_block_idx * SF_BLOCK_M + transform_sf_token_idx(token_idx_in_expert)`
                            // We find out that
                            //   1. `task_info.m_block_idx * BLOCK_M` mod `BLOCK_M` is 0, and `epilogue_wg_idx *
                            //   WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M + lane_idx * 2` is always < `BLOCK_M`, so
                            //   we can put `task_info.m_block_idx * BLOCK_M` outside
                            //   2. `lane_idx * 2` controls the lowest 3 bit of `token_idx_in_expert`, and
                            //   `transform_sf_token_idx` is a bitwise-independent transformation if the input is less
                            //   than `BLOCK_M`, so we can put `lane_idx * 2` outside
                            // This reduce the number of computation instructions.
                            const uint32_t token_base_idx
                                = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M;
                            __builtin_assume(token_base_idx < BLOCK_M);
                            auto const sf_token_idx
                                = block_idx * SF_BLOCK_M + transform_sf_token_idx(token_base_idx) + (lane_idx * 2) * 4;
                            auto const sf_addr = k_uint_idx * mn_stride
                                + sf_token_idx * static_cast<uint32_t>(sizeof(uint32_t)) + byte_idx;
                            sf_base_ptr[sf_addr] = static_cast<uint8_t>(sf_exp.x);
                            sf_base_ptr[sf_addr + 4 * static_cast<uint32_t>(sizeof(uint32_t))]
                                = static_cast<uint8_t>(sf_exp.y);
                        }
                        __syncwarp();
                    }
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Issue TMA store after all atoms in this store block
                    if (warp_idx_in_wg == 0 and cute::elect_one_sync())
                    {
                        uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N;
                        auto const tensor_map_l1_output_ptr
                            = task_info.is_shared() ? &tensor_map_shared_l1_output : &tensor_map_l1_output;
                        cute::tma_store_fence();
                        cute::SM90_TMA_STORE_2D::copy(tensor_map_l1_output_ptr,
                            shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx], out_n_idx,
                            m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }

                // Notify L2 and increment L1 empty count
                // TODO: less epilogue sync scope
                ptx::tma_store_wait<0>();
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                {
                    if (task_info.is_shared())
                    {
                        ptx::red_add_rel(workspace.get_shared_l2_full_count_ptr(pool_block_idx), 1u);
                    }
                    else
                    {
                        L2KBlockDependency::arrive(workspace.get_l2_full_mask_ptr(ring_block_idx), n_block_idx);

                        // Increment L1 empty count for this physical slot (one per N block)
                        ptx::red_add(workspace.get_l1_empty_count_ptr(ring_block_idx), 1u);
                    }
                }
                __syncwarp();
            }
            else
            {
                // Increment L2 empty count for this physical slot (one per N block)
                if (not task_info.is_shared())
                {
                    if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                    {
                        ptx::red_add(workspace.get_l2_empty_count_ptr(ring_block_idx), 1u);
                    }
                    __syncwarp();
                }

                DG_STATIC_ASSERT(STORE_BLOCK_M % 8 == 0, "Invalid store M");
                constexpr uint32_t kNumRowsPerWarp = STORE_BLOCK_M / 8;

// L2 BF16 epilogue: write GEMM output to remote combine buffer via NVLink
#pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++s)
                {
                    // Early break if the entire store block is beyond the valid token range
                    // TODO: check performance
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m)
                    {
                        ptx::tcgen05_before_thread_sync();
                        shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        break;
                    }

                    // Read the source metadata of this warp's rows before the TMEM loads to overlap the latency
                    layout::TokenSrcMetadata cached_src_metadata[kNumRowsPerWarp];
#pragma unroll
                    for (uint32_t j = 0; j < kNumRowsPerWarp; ++j)
                    {
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + j * 8
                            + warp_idx_in_wg * 2 + lane_idx / 16;
                        if (m_idx_in_block < valid_m)
                            cached_src_metadata[j] = task_info.is_shared()
                                ? layout::TokenSrcMetadata(sym_buffer.rank_idx, pool_m_idx + m_idx_in_block, kNumTopk)
                                : *workspace.get_token_src_metadata_ptr(pool_m_idx + m_idx_in_block);
                    }
                    __syncwarp();

#pragma unroll
                    for (uint32_t i = 0; i < STORE_BLOCK_M / ATOM_M; ++i)
                    {
                        // Load from TMEM using .16x256b shape to satisfy STSM layout requirements
                        // Start from lane index 0 and 16
                        uint32_t tmem_addr
                            = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M;
                        uint32_t values[ATOM_M];
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr, values[0], values[1], values[2], values[3]);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                            tmem_addr | 0x00100000, values[4], values[5], values[6], values[7]);
                        cutlass::arch::fence_view_async_tmem_load();

                        // Wait shared memory release from previous NVLink store
                        // NOTES: skip for the first store block since the prior full barrier already ensures completion
                        if (i == 0 and s > 0)
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        // Signal tensor memory consumed
                        if (s == WG_BLOCK_M / STORE_BLOCK_M - 1 and i == STORE_BLOCK_M / ATOM_M - 1)
                        {
                            ptx::tcgen05_before_thread_sync();
                            shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
                        }

                        // Store into shared memory
                        // NOTES: each lane provides its own address for stmatrix; 2 warps share a BF16 swizzle atom
                        uint32_t row = lane_idx % 8;
                        uint32_t col = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
                        auto const smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx])
                            + (warp_idx_in_wg / 2) * STORE_BLOCK_M * kSwizzleCDMode + i * ATOM_M * kSwizzleCDMode
                            + row * (kNumBankGroupBytes * 8) + (col ^ row) * kNumBankGroupBytes;
                        ptx::SM90_U32x4_STSM_T<uint32_t>::copy(math::cast_into_bf16_and_pack(values[0], values[1]),
                            math::cast_into_bf16_and_pack(values[2], values[3]),
                            math::cast_into_bf16_and_pack(values[4], values[5]),
                            math::cast_into_bf16_and_pack(values[6], values[7]), smem_ptr);
                    }

                    // Wait shared memory ready
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Write into remote buffers
                    // Each warp writes 2 rows (lane_idx/16 splits the warp into two halves, one per row)
                    const uint32_t row_in_atom = (warp_idx_in_wg * 2 + lane_idx / 16) % ATOM_M;
                    const uint32_t bank_group_idx = lane_idx % 8;

#pragma unroll
                    for (uint32_t j = 0; j < kNumRowsPerWarp; ++j)
                    {
                        const uint32_t row_in_store = j * 8 + warp_idx_in_wg * 2 + lane_idx / 16;
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + row_in_store;

                        // Skip padding rows beyond the actual token count for this expert
                        if (m_idx_in_block >= valid_m)
                            break;

                        auto const& [dst_rank_idx, dst_token_idx, dst_topk_idx] = cached_src_metadata[j];

                        // Read from shared memory
                        auto const smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx])
                            + (lane_idx % 16 / 8) * STORE_BLOCK_M * kSwizzleCDMode + row_in_store * kSwizzleCDMode
                            + (bank_group_idx ^ row_in_atom) * kNumBankGroupBytes;
                        auto packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));
                        if constexpr (kRelu2)
                        {
                            // One half-warp owns 128 columns of one unweighted BF16 FC2 row.
                            // Send the scaled payload but compute the norm before applying gamma.
                            auto const col = n_idx + (lane_idx % 16) * 8;
                            auto const gamma = reinterpret_cast<float2 const*>(
                                stats_or_norm.gamma + task_info.local_expert_idx * kHidden + col);
                            auto pairs = reinterpret_cast<nv_bfloat162*>(&packed);
                            float2 sum = {};
#pragma unroll
                            for (uint32_t z = 0; z < 4; ++z)
                            {
                                ptx::accumulate_square(sum, pairs[z]);
                                auto const y2 = __bfloat1622float2(pairs[z]);
                                pairs[z] = __float22bfloat162_rn(__fmul2_rn(y2, gamma[z]));
                            }

                            // At a partial store boundary the other half-warp can be inactive.
                            float partial = sum.x + sum.y;
                            const uint32_t mask = 0xffffu << (lane_idx & 16u);
#pragma unroll
                            for (int delta = 8; delta > 0; delta >>= 1)
                                partial += __shfl_xor_sync(mask, partial, delta, 16);
                            if (lane_idx % 16 == 0)
                            {
                                // The symmetric allocation includes [topk, max tokens, hidden / 128]
                                // FP32 partials immediately after the BF16 combine payload.
                                auto sums = static_cast<float*>(buffer.combine_token_buffer.get_end_ptr());
                                auto const row
                                    = static_cast<uint64_t>(dst_topk_idx) * kNumMaxTokensPerRank + dst_token_idx;
                                *sym_buffer.map(sums + row * (kHidden / BLOCK_N) + n_block_idx, dst_rank_idx) = partial;
                            }
                        }

                        // Write into remote
                        auto const dst_token
                            = buffer.combine_token_buffer.get_rank_buffer(dst_topk_idx).get_data_buffer(dst_token_idx);
                        auto const dst_ptr = math::advance_ptr<float4>(dst_token.get_base_ptr(),
                            n_idx * static_cast<uint32_t>(sizeof(nv_bfloat16))
                                + (lane_idx % 16) * static_cast<uint32_t>(sizeof(float4)));
                        *sym_buffer.map(dst_ptr, dst_rank_idx) = packed;
                    }
                }

                // Ensure the next epilogue safe to use shared memory
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
            }
        }

        // Deallocate tensor memory
        // NOTES: must be called by the same logical warp ID on both CTAs
        if (epilogue_warp_idx == 0)
            Allocator().free(0, kNumTmemCols);

        // Combine: reduce top-k results and write back
        // NOTES: reuse shared memory from start up to the barriers
        constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
        constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);

        // 3 slots of chunk is needed: 2 load stages and 1 store
        constexpr uint32_t kNumChunkSlots = 3;
        constexpr uint32_t kNumMaxRegistersForBuffer = 128;

        // NOTES: either 1 or 2 chunks for simplicity
        // NOTES: Restrict on both smem and register
        constexpr uint32_t kNumChunks = kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes <= kNumReusableSmemBytes
                and kHidden <= 32 * kNumMaxRegistersForBuffer
            ? 1
            : 2;
        constexpr uint32_t kNumChunkBytes = kNumHiddenBytes / kNumChunks;
        constexpr uint32_t kNumChunkUint4 = kNumChunkBytes / sizeof(uint4);
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
        DG_STATIC_ASSERT(kHidden % kNumChunks == 0, "Hidden must be divisible by number of chunks");
        DG_STATIC_ASSERT(kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes / kNumChunks <= kNumReusableSmemBytes,
            "Hidden is too large");
        DG_STATIC_ASSERT(kNumChunkBytes % 16 == 0, "Combine chunk must be TMA-aligned (16 bytes)");
        DG_STATIC_ASSERT(kNumChunkBytes % sizeof(uint4) == 0, "Combine chunk must be divisible by 16 bytes");
        DG_STATIC_ASSERT(
            kNumChunkUint4 % 32 == 0, "Combine chunk must be a multiple of 32 16-byte elements (one per lane)");
        DG_STATIC_ASSERT(
            kNumTopk + (kNumSharedExperts > 0 ? 1u : 0u) <= 32u, "Top-k + shared must fit in a single warp");

        // Verify combined shared memory budget at runtime
        DG_DEVICE_ASSERT(kNumChunkSlots * kNumEpilogueWarps * kNumChunkBytes <= kNumReusableSmemBytes);

        // Per-warp buffer: 2 stage load buffers + 1 store buffer
        auto const combine_load_buffer = utils::PatternVisitor(
            [&](uint32_t const& i) {
                return math::advance_ptr<uint4>(
                    smem_buffer, (epilogue_warp_idx + i * kNumEpilogueWarps) * kNumChunkBytes);
            });
        auto const combine_store_buffer
            = math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + kNumEpilogueWarps * 2) * kNumChunkBytes);

        // Per-warp barriers
        auto combine_load_barriers = utils::PatternVisitor(
            [&](uint32_t const& i) { return &shared_storage.combine_barriers[i + epilogue_warp_idx * 2]; });

        uint32_t combine_phase = 0;
        uint32_t load_stage_idx = 0;

        // Peers' grid indices for tagging their combine readiness; the load overlaps with the grid sync
        DG_STATIC_ASSERT(kNumRanks <= kNumEpilogueThreads, "Insufficient threads for combine readiness");
        uint64_t peer_grid_idx = 0;
        if (not kCountReady and sm_idx == 0 and epilogue_thread_idx < kNumRanks)
            peer_grid_idx = *workspace.get_peer_grid_idx_ptr(epilogue_thread_idx);

        // All local L2 writes are done after this grid sync
        comm::grid_sync<kNumSMs, kEpilogueGridSyncIndex>(workspace, sm_idx, epilogue_thread_idx,
            barrier_timeout_seconds, [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); });

        // Notify remote ranks; ordered before the cleanup barrier by the dispatch/epilogue sync below
        if (sm_idx == 0 and epilogue_thread_idx < kNumRanks)
        {
            auto* remote
                = sym_buffer.map(workspace.get_combine_ready_grid_idx_ptr(sym_buffer.rank_idx), epilogue_thread_idx);
            if constexpr (kCountReady)
            {
                asm volatile("red.release.sys.global.add.u64 [%0], %1;" ::"l"(remote), "l"(uint64_t{1}) : "memory");
            }
            else
            {
                ptx::st_rel_sys(remote, peer_grid_idx);
            }
        }

        // Barrier with dispatch warps, so that they can do clean workspace
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Iterate over all token chunks, 1 token 1 topk latency: ~3 us
        auto const grid_idx = kCountReady ? uint64_t{0} : ptx::get_grid_idx() + 1;
        for (uint32_t token_chunk_idx = epilogue_warp_idx * kNumSMs + sm_idx; token_chunk_idx < num_tokens * kNumChunks;
             token_chunk_idx += kNumSMs * kNumEpilogueWarps)
        {
            const uint32_t token_idx = token_chunk_idx / kNumChunks;
            const uint32_t chunk_idx = token_chunk_idx % kNumChunks;

            // Read top-k slot indices: each lane reads one slot, then broadcast via exchange
            int const stored_topk_slot_idx = lane_idx < kNumTopk
                ? static_cast<int>(
                    buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_idx * kNumTopk + lane_idx])
                : (not kBf16Shared and kNumSharedExperts > 0 and lane_idx == kNumTopk ? static_cast<int>(kNumTopk)
                                                                                      : -1);
            const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);

            // Wait for the ranks of the selected experts to finish their L2 writes
            bool const is_routed = lane_idx < kNumTopk and stored_topk_slot_idx >= 0;
            auto const peer_ready_ptr = workspace.get_combine_ready_grid_idx_ptr(
                is_routed ? static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank : 0);
            comm::wait_until(
                barrier_timeout_seconds,
                [&]() { return __all_sync(0xffffffff, not is_routed or ptx::ld_acq_sys(peer_ready_ptr) == grid_idx); },
                [&]()
                {
                    printf("DeepGEMM combine peers timeout (%llds): rank=%u, token=%u\n",
                        comm::get_timeout_seconds_for_print(barrier_timeout_seconds), sym_buffer.rank_idx, token_idx);
                });

            if constexpr (kCountReady)
                asm volatile("fence.proxy.async.global;" ::: "memory");
            const uint32_t chunk_byte_offset = chunk_idx * kNumChunkBytes;

            // Move mask and load
            uint32_t mask = total_mask;
            uint32_t loaded_slot = 0;
            auto const move_mask_and_load = [&](uint32_t const& i)
            {
                if (mask)
                {
                    // Move
                    const uint32_t slot_idx = __ffs(mask) - 1;
                    mask ^= 1 << slot_idx;
                    if constexpr (kRelu2)
                        loaded_slot = slot_idx;

                    // Load
                    __syncwarp();
                    if (cute::elect_one_sync())
                    {
                        const auto src_ptr
                            = math::advance_ptr<uint8_t>(buffer.combine_token_buffer.get_rank_buffer(slot_idx)
                                                             .get_data_buffer(token_idx)
                                                             .get_base_ptr(),
                                chunk_byte_offset);
                        ptx::tma_load_1d(combine_load_buffer[i], src_ptr, combine_load_barriers[i], kNumChunkBytes);
                        ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[i], kNumChunkBytes);
                    }
                    __syncwarp();
                    return true;
                }
                return false;
            };

            // Load the first selection
            bool do_reduce = move_mask_and_load(load_stage_idx);

            // Accumulate all top-k contributions for this chunk in float registers
            float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
            while (do_reduce)
            {
                // Save the active slot before prefetch advances the mask past skipped routes.
                auto const slot = loaded_slot;
                do_reduce = move_mask_and_load(load_stage_idx ^ 1);

                float scale = 1.0f;
                if constexpr (kRelu2)
                {
                    // Both output chunks use the same full-row RMS. The peer-ready acquire
                    // covers the sums and the BF16 data from the corresponding expert.
                    auto const sums = static_cast<float const*>(buffer.combine_token_buffer.get_end_ptr());
                    auto const row = static_cast<uint64_t>(slot) * kNumMaxTokensPerRank + token_idx;
                    float ss = 0.0f;
#pragma unroll
                    for (uint32_t col = lane_idx; col < kHidden / BLOCK_N; col += 32)
                        ss += sums[row * (kHidden / BLOCK_N) + col];
                    ss = math::warp_reduce_sum(ss);
                    auto const weights = buffer.input_topk_weights_buffer.get_base_ptr<float>();
                    scale = weights[token_idx * kNumTopk + slot] * rsqrtf(ss / kHidden + stats_or_norm.epsilon);
                }

                // Accumulate
                combine_load_barriers[load_stage_idx]->wait(combine_phase);
#pragma unroll
                for (uint32_t j = 0; j < kNumUint4PerLane; ++j)
                {
                    auto const uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                    auto const bf16_values = reinterpret_cast<nv_bfloat162 const*>(&uint4_values);
#pragma unroll
                    for (uint32_t l = 0; l < kNumElemsPerUint4; ++l)
                    {
                        auto& acc = reduced[j * kNumElemsPerUint4 + l];
                        if constexpr (kRelu2)
                        {
                            auto const value = __bfloat1622float2(bf16_values[l]);
                            acc.x = fmaf(value.x, scale, acc.x);
                            acc.y = fmaf(value.y, scale, acc.y);
                        }
                        else
                        {
                            ptx::accumulate(acc, bf16_values[l]);
                        }
                    }
                }
                cutlass::arch::fence_view_async_shared();
                combine_phase ^= load_stage_idx;
                load_stage_idx ^= 1;
            }

// Cast
#pragma unroll
            for (uint32_t j = 0; j < kNumUint4PerLane; ++j)
            {
                uint4 casted;
                auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
#pragma unroll
                for (uint32_t l = 0; l < kNumElemsPerUint4; ++l)
                    casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumElemsPerUint4 + l]);

                // Wait share memory release and write
                if (j == 0)
                {
                    ptx::tma_store_wait<0>();
                    __syncwarp();
                }
                ptx::st_shared(combine_store_buffer + j * 32 + lane_idx, casted.x, casted.y, casted.z, casted.w);
            }
            __syncwarp();

            // TMA store the token chunk
            if (cute::elect_one_sync())
            {
                cute::tma_store_fence();
                ptx::tma_store_1d(
                    math::advance_ptr(y, static_cast<uint64_t>(token_idx) * kNumHiddenBytes + chunk_byte_offset),
                    combine_store_buffer, kNumChunkBytes);
                cute::tma_store_arrive();
            }
            __syncwarp();
        }

        if constexpr (kPairReturn)
        {
            // The next kernel reads the partner's rows of this rank's partials, stored before the partner's readiness
            // signal. The combine acquires only the ranks its tokens route to; the cleanup barrier also orders them,
            // and this acquire keeps the join's order explicit. The last warp has no combine chunk. A timeout traps
            // like the combine's wait, without a message: a new string shifts every kernel's constants.
            if (sm_idx == 0 and epilogue_thread_idx == kNumEpilogueThreads - 32)
            {
                auto const partner_ready_ptr = workspace.get_combine_ready_grid_idx_ptr(sym_buffer.rank_idx ^ 1);
                comm::wait_until(
                    barrier_timeout_seconds, [&]() { return ptx::ld_acq_sys(partner_ready_ptr) == grid_idx; }, []() {});
            }
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only support sm_100f");
#endif
}

} // namespace deep_gemm
