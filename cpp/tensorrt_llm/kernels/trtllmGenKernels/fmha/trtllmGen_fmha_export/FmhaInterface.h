/*
 * Copyright (c) 2011-2026, NVIDIA CORPORATION.  All rights reserved.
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

#pragma once

#include "FmhaOptions.h"
#include <climits>
#include <filesystem>
#include <unordered_map>

#ifdef TLLM_GEN_EXPORT_INTERFACE
#ifdef TLLM_GEN_EXPORT_FLASHINFER
#include "flashinferMetaInfo.h"
#endif // TLLM_GEN_EXPORT_FLASHINFER
#endif // TLLM_GEN_EXPORT_INTERFACE

namespace fmha {
////////////////////////////////////////////////////////////////////////////////////////////////////
//
// FmhaData
//
////////////////////////////////////////////////////////////////////////////////////////////////////

struct FmhaData {
  struct MetaData {
    // The cumulative sequence lengths for Q. The shape is [batchSize + 1].
    int32_t const* cumSeqLensQPtrD;

    // The cumulative sequence lengths for K/V. The shape is [batchSize + 1], or [numHeadsKv *
    // (batchSize + 1)] for sparse attention.
    int32_t const* cumSeqLensKvPtrD;

    // The first sparseMask tile offset in the Kv sequence dimension, and adjusted to multiple
    // of tileSizeKvPerCta. The shape is [batchSize]
    int32_t const* firstSparseMaskOffsetsKvPtrD;

    // The value added to the new maximum value in case it is larger than the previous maximum.
    // This way we artificially inflate the maximum value (without additional compute cost)
    // to increase the probability of skip correction at next iterations of the pipeline loop.
    // [0..8] is a reasonable range of values for this.
    float inflateMax;

    // Freeze a running row max when its increase in the base-2 softmax domain does not exceed this
    // threshold. A value of 0 disables threshold-based freezing; 8 is recommended for E4M3 BMM2.
    float skipCorrThreshold{0.f};

    // page indexes of Kv. The shape is [batchSize, 2, maxNumPagesPerSeqKv], or [numHeadsKv *
    // batchSize, 2, maxNumPagesPerSeqKv] for sparse attention.
    int32_t const* kvPageIdxD;

    // The sequence lengths of K/V. The shape is [batchSize], or [numHeadsKv * batchSize] for sparse
    // attention.
    int32_t const* seqLensKvD;

    // VariableWindow bounds for each Q token. Each start/end pair gives
    // the inclusive K/V token range that the corresponding Q token may attend to.
    // Example: start = 32 and end = 95 means that Q token may attend only to K/V tokens 32..95 in
    // its batch. These positions are in the full per-batch K/V sequence, including cached/prefix
    // tokens before the current Q chunk. Starts and ends must be nondecreasing within each sequence.
    // Invalid bounds are caller error.
    int32_t const* variableWindowTokenStartsD{nullptr};
    int32_t const* variableWindowTokenEndsD{nullptr};

    // Start token index in the O scaling-factor tensor. Used for FP4 SF offset in generation when
    // inflight batching is enabled (TRT-LLM). Context uses 0.
    int32_t startTokenIdxSfO{0};

    // The variable sparseMla topK lengths with shape of [numTokensQ]
    //  where each tokenQ has a corresponding topK length.
    int32_t const* sparseMlaTopKLensPtrD;
  };

  struct Scales {
    // DSv4 inverse-RoPE + 1x128 FP8 quant fusion output scale tensor.
    float* dsv4OScaleD{nullptr};

    // FP4 scaling factors for KV cache
    void const* kSfBasePtr;
    void const* vSfBasePtr;

    // FP4 scaling factors for input/output
    float kvSfScale;
    float oSfScale;
    float const* kvSfScaleD;
    float const* oSfScaleD;

    // output scale for FP8 per tensor attention
    float const* outputScaleD;

    // Sage Attn scaling factors for Q, K, P, V
    float const* sageAttnSfsQPtrD;
    float const* sageAttnSfsKPtrD;
    float const* sageAttnSfsPPtrD;
    float const* sageAttnSfsVPtrD;

    // The scaling factor applied after Q*K^T (i.e. 1/sqrt(headDim).
    float softmaxScale;
    float const* scaleSoftmaxLog2D;

    // FP4 scaling factors for O
    void* oSfPtrD;
  };

  struct InputBuffers {
    // The input tensor for Q. The shape is [sumOfSeqLensQ, hiddenDimQ]
    void const* qBasePtr;

    // The input tensor for K, V. The shape is [sumOfSeqLensKv, hiddenDimKv] or
    // [sumOfSeqLensKv * numHeadsKv, hiddenDimKv] for sparse attention.
    void const* kBasePtr;
    void const* vBasePtr;

    // DSv4 inverse-RoPE metadata inputs.
    float const* dsv4InvRopeCosSinCacheD{nullptr};

    // Base pointer for the DSv4 sparse MLA sliding-window KV pool.
    void const* slidingWindowKvPoolBasePtr{nullptr};

    // Attention sinks
    float const* attentionSinksPtrD;

    // Custom mask
    uint32_t const* customMaskPtrD;
    int64_t const* customMaskOffsetsPtrD;
  };

  struct OutputBuffers {
    // Device counters used to synchronize CTAs before the final reduction in multiCtasKvMode.
    int32_t* multiCtasKvCounterPtrD;

    // Partial output and softmaxStats for each CtaKv when the multiCtasKv mode is enabled.
    void* partialOPtrD;
    float2* partialStatsPtrD;

    // Skip-softmax statistics.
    int* skipSoftmaxStatsPtrD;

    // Softmax stats.
    float2* softmaxStatsD;

    // Debug
    void* oDebugPtrD;

    // The output tensor for O. The shape is [sum(seqLensQ), hiddenDimO]
    void* oPtrD;

#ifdef TLLM_RUBIN_FEATURES
#ifdef TLLM_TEST
    // The output pointer used for invalidation to test FineGrained producer.
    void* invalidatePtrD;
#endif // TLLM_TEST
#endif // TLLM_RUBIN_FEATURES
  };

  MetaData mMetaData;
  Scales mScales;
  InputBuffers mInputBuffers;
  OutputBuffers mOutputBuffers;
};

////////////////////////////////////////////////////////////////////////////////////////////////////
//
// FmhaInterface
//
////////////////////////////////////////////////////////////////////////////////////////////////////

class FmhaInterface {
public:
  using ModuleCache = std::unordered_map<std::string, std::tuple<CUmodule, CUfunction>>;
  enum class KernelCacheStatus { Unknown, CacheHit, CacheMiss };

  FmhaInterface(std::string const& execDir,
                bool exportsCubin = false,
                int32_t numRotations = 1,
                bool verbose = false,
                bool enableDiskCache = false)
    : mExecDir(resolveExecDir(execDir))
    , mExportsCubin(exportsCubin)
    , mNumRotations(numRotations)
    , mVerbose(verbose) {
    setVerbose(verbose);
    TLLM_CHECK_ERROR(std::filesystem::is_directory(mExecDir), "JIT execDir is not a directory");
    mEnableDiskCache = enableDiskCache && initializeJitCache();
  }

  KernelCacheStatus generateAndCompileKernel(FmhaConfig& fmhaConfig);

  std::string getKernelNameFromConfigs(FmhaConfig const& fmhaConfig) const;

  // Optional disk caching uses $HOME/.cache/trtllm-gen by default, overridden by
  // TRTLLM_GEN_JIT_CACHE_DIR. No total size limit or automatic cleanup is provided;
  // cache size and cleanup of old signature directories must be managed manually.
  bool isDiskCacheEnabled() const { return mEnableDiskCache; }

  int32_t run(FmhaConfig const& config,
              FmhaData& data,
              cudaStream_t cudaStream,
              int32_t multiProcessorCount,
              int32_t rotatedKernelInstanceIdx) const;

  // Set the verbosity level for logging. When false, TLLM_LOG_INFO messages are suppressed.
  void setVerbose(bool verbose);

  // Canonicalize execDir when nested header paths fit within PATH_MAX. Only a
  // kernel-pinned directory descriptor (/proc/self/fd/<fd>) is preserved as-is
  // near or above PATH_MAX; relative paths and mutable symlinks are always
  // canonicalized so installation identity stays bound to construction time.
  static std::string resolveExecDir(std::string const& execDir) {
    auto const isPinnedProcSelfFdDir = [](std::string const& candidate) -> bool {
      constexpr char const kPrefix[] = "/proc/self/fd/";
      constexpr std::size_t kPrefixLen = sizeof(kPrefix) - 1U;
      if (candidate.size() <= kPrefixLen || candidate.compare(0U, kPrefixLen, kPrefix) != 0) {
        return false;
      }
      for (std::size_t idx = kPrefixLen; idx < candidate.size(); ++idx) {
        if (candidate[idx] < '0' || candidate[idx] > '9') {
          return false;
        }
      }
      std::error_code dirError;
      return std::filesystem::is_directory(candidate, dirError) && !dirError;
    };

    std::error_code errorCode;
    auto const canonicalDir = std::filesystem::canonical(execDir, errorCode);
    if (!errorCode && !canonicalDir.empty()) {
      auto const canonicalStr = canonicalDir.string();
#ifdef PATH_MAX
      constexpr std::size_t kPathLimit = static_cast<std::size_t>(PATH_MAX);
#else
      constexpr std::size_t kPathLimit = 4096U;
#endif
      constexpr std::size_t kNestedHeaderHeadroom = 160U;
      if (canonicalStr.size() + kNestedHeaderHeadroom >= kPathLimit && isPinnedProcSelfFdDir(execDir)) {
        return execDir;
      }
      return canonicalStr;
    }
    if (errorCode == std::errc::filename_too_long && isPinnedProcSelfFdDir(execDir)) {
      return execDir;
    }
    throw std::filesystem::filesystem_error("cannot make canonical path", execDir, errorCode);
  }

private:

  // Prepare the cache directory and signatures. Returns false if the disk cache cannot be used.
  bool initializeJitCache();

  // Whether the disk cache is currently in use.
  bool mEnableDiskCache{false};
  // The SHA-256 identifying the CUDA, CUTLASS and NVRTC versions.
  std::string mEnvironmentSignature;
  // The canonical directory that holds external header dependencies.
  std::string mExecDir;
  // Whether to export the cubin file.
  bool mExportsCubin;
  // The cache directory for this library and environment signature pair.
  std::filesystem::path mJitCacheDirectory;
  // The SHA-256 identifying the FMHA library build.
  std::string mLibrarySignature;
  // The number of rotations
  int32_t mNumRotations;
  // Whether to log info messages.
  bool mVerbose;
};

} // namespace fmha
