/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once
#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include <cstdint>
#include <cuda_runtime.h>
#include <optional>
#include <string>

TRTLLM_NAMESPACE_BEGIN

namespace common
{
// Useful when you want to inject some debug code controllable with env var.
std::optional<int32_t> getIntEnv(char const* name);

std::optional<size_t> getUInt64Env(char const* name);

std::optional<float> getFloatEnv(char const* name);

bool getBoolEnv(char const* name);

// XQA kernels (optimized kernels for generation phase).
bool forceXQAKernels();

// 0 means to use heuristics.
std::optional<int32_t> getEnvXqaBlocksPerSequence();

// Whether use tileSizeKv64 for multiCtasKvMode of trtllm-gen kernels.
bool getEnvUseTileSizeKv64ForTrtllmGen();

// TRTLLM_GEN_XQA_DECODE_SM_SCALE: the factor k by which the SM count reported to the trtllm-gen generation
// FMHA of the XQA dispatcher is multiplied for full-attention decode launches, so that each sequence's KV is
// split over about k times more CTAs. Unset, empty, "0" or "1" keeps the real SM count (returns 1); "auto"
// picks k per launch (returns -1); an integer k >= 2 fixes it (returns k).
int getEnvTrtllmGenXqaDecodeSmScale();

// Whether trtllm-gen context FMHA uses the static tile scheduler instead of the persistent one.
bool getEnvUseStaticTileSchedulerForTrtllmGenContextFmha();

// Tune the number of blocks per sequence for accuracy/performance purpose.
bool getEnvMmhaMultiblockDebug();

int getEnvMmhaBlocksPerSequence();

int getEnvMmhaKernelBlockSize();

// Whether PDL is enabled.
bool getEnvEnablePDL();

// Whether the experimental cascade attention kernel is enabled (replaces
// masked_multihead_attention_kernel for beam-search decoding).
// Controlled by env var TRTLLM_ENABLE_CASCADE_MMHA (default: false).
bool getEnvEnableCascadeMmha();

// Whether PDL is enabled for MoE Renormalize routing kernel.
// Disabled by default to avoid NaN corruption (https://nvbugs/5955170).
// Set TRTLLM_ENABLE_TRTLLMGEN_MOE_ROUTING_RENORM_PDL=1 to re-enable.
bool getEnvEnableTrtllmgenMoeRoutingRenormPDL();

// Set TLLM_USE_FINE_GRAINED_SYNC=1 to select fine-grained sync MoE kernel variants on SM107.
bool getEnvUseFineGrainedSync();

// Forces getEnvUseFineGrainedSync() to false while set; used by the autotuner during profiling.
void setFineGrainedSyncDisabledOverride(bool disabled);

template <typename KernelFn, typename... Args>
inline void launchWithPdl(char const* name, bool enablePdl, KernelFn kernelFn, dim3 grid, dim3 block,
    size_t dynamicShmSize, cudaStream_t stream, Args&&... args)
{
    TLLM_LOG_DEBUG("PDL in %s: %s", name, enablePdl ? "enabled" : "disabled");
    cudaLaunchConfig_t kernelConfig;
    kernelConfig.gridDim = grid;
    kernelConfig.blockDim = block;
    kernelConfig.dynamicSmemBytes = dynamicShmSize;
    kernelConfig.stream = stream;

    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = enablePdl;
    kernelConfig.attrs = attrs;
    kernelConfig.numAttrs = 1;

    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&kernelConfig, kernelFn, std::forward<Args>(args)...));
}

template <typename KernelFn, typename... Args>
inline void launchWithPdlWhenEnabled(char const* name, KernelFn kernelFn, dim3 grid, dim3 block, size_t dynamicShmSize,
    cudaStream_t stream, Args&&... args)
{
    launchWithPdl(name, getEnvEnablePDL(), kernelFn, grid, block, dynamicShmSize, stream, std::forward<Args>(args)...);
}

bool getEnvUseUCXKvCache();

bool getEnvUseMPIKvCache();

bool getEnvUseNixlKvCache();

bool getEnvUseMooncakeKvCache();

std::string getEnvUCXInterface();

std::string getEnvNixlInterface();

std::string getEnvNixlBackend();

std::string getEnvMooncakeInterface();

bool getEnvDisaggLayerwise();

bool getEnvParallelCacheSend();

bool getEnvRequestKVCacheConcurrent();

bool getEnvDisableKVCacheTransferOverlap();

bool getEnvEnableReceiveKVCacheParallel();

std::string const& getEnvKVCacheTimeOutputPath();

bool getEnvTryZCopyForKVCacheTransfer();

// Opt-in for disaggregated KV transfer in-flight cancellation and fail-closed transfer-buffer quarantine.
bool getEnvDisaggEnableInflightCancel();

// Force deterministic behavior for all kernels.
bool getEnvForceDeterministic();

// Force deterministic behavior for MoE plugin.
bool getEnvForceDeterministicMOE();

// Disable finalize fusion in MoE plugin
bool getEnvMOEDisableFinalizeFusion();

// Force deterministic behavior for attention plugin.
bool getEnvForceDeterministicAttention();

// Force deterministic behavior for all reduce plugin.
bool getEnvForceDeterministicAllReduce();

// Return the workspace size for custom all reduce kernels.
// This only works when force deterministic is enabled.
size_t getEnvAllReduceWorkspaceSize();

size_t getEnvKVCacheRecvBufferCount();

bool getEnvKVCacheTransferUseAsyncBuffer();

bool getEnvKVCacheTransferUseSyncBuffer();

size_t getEnvKVCacheSendMaxConcurrenceNum();

size_t getEnvMemSizeForKVCacheTransferBuffer();

bool getEnvKVCachePoolUseFabricMemory();

// Whether to disable coalescing of contiguous NIXL transfer descriptors (coalescing is on by default).
bool getEnvNixlDisableCoalesce();

bool getEnvDisaggBenchmarkGenOnly();

// Whether to disable the chunked-attention in the generation phase.
bool getEnvDisableChunkedAttentionInGenPhase();

// TODO: For DEV purpose temporarily.
// Block size (threads per block) for MoE A2A Dispatch kernels (default 256 if unset or invalid)
int getEnvMoeA2ADispatchBlockSize();
// Block size (threads per block) for MoE A2A Combine kernels (default 256 if unset or invalid)
int getEnvMoeA2ACombineBlockSize();

bool getEnvKVCacheTransferAllBlocksForWindow();

bool getEnvEplbForceGdrcopy();

bool getEnvPrintSkipSoftmaxStat();

} // namespace common

TRTLLM_NAMESPACE_END
