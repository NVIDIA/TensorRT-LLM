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

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaDriverWrapper.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/logger.h"
#include "tensorrt_llm/kernels/csa2SparseContext/csa2SparseContext.h"
#include "tensorrt_llm/kernels/csa2SparseContext/csa2SparseContextKernel.cuh"
#include "tensorrt_llm/kernels/csa2SparseContext/csa2SparseMlaSm103Kernel.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cuda.h>

TRTLLM_NAMESPACE_BEGIN

namespace kernels::csa2SparseContext
{

namespace
{

constexpr int64_t kMaxTmaRows = int64_t{1} << 31;
constexpr int kMaxDevices = 64;

CUtensorMap encodeTensorMap(int rank, uint64_t const* dims, uint64_t const* strideBytes, uint32_t const* box,
    void const* base, CUtensorMapDataType dataType, CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2Promotion)
{
    CUtensorMap tensorMap{};
    uint32_t const elementStrides[5] = {1, 1, 1, 1, 1};
    auto const driver = common::CUDADriverWrapper::getInstance();
    TLLM_CU_CHECK(driver->cuTensorMapEncodeTiled(&tensorMap, dataType, rank, const_cast<void*>(base), dims, strideBytes,
        box, elementStrides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2Promotion, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return tensorMap;
}

// Bank rows of 512 E4M3 channels, read 128 channels x boxRows rows at a time (1 row for gather4, 128 for windows).
CUtensorMap makeBankMap(void const* bank, int64_t rows, uint32_t boxRows)
{
    uint64_t const dims[2] = {kHeadDim, static_cast<uint64_t>(std::max<int64_t>(rows, 1))};
    uint64_t const strides[1] = {kHeadDim};
    uint32_t const box[2] = {128, boxRows};
    return encodeTensorMap(2, dims, strides, box, bank, CU_TENSOR_MAP_DATA_TYPE_UINT8, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
}

// [tokens, 64, 512] with strides in elements of elementBytes.
CUtensorMap makeTokenMap(void const* base, int64_t tokens, int64_t tokenStride, int64_t headStride, int elementBytes,
    uint32_t boxChannels, uint32_t boxHeads, CUtensorMapDataType dataType, CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2Promotion)
{
    uint64_t const dims[3] = {kHeadDim, kNumHeads, static_cast<uint64_t>(tokens)};
    uint64_t const effTokenStride = tokens > 1 ? static_cast<uint64_t>(tokenStride)
                                               : static_cast<uint64_t>(kNumHeads) * static_cast<uint64_t>(headStride);
    uint64_t const strides[2] = {static_cast<uint64_t>(headStride) * static_cast<uint64_t>(elementBytes),
        effTokenStride * static_cast<uint64_t>(elementBytes)};
    uint32_t const box[3] = {boxChannels, boxHeads, 1};
    return encodeTensorMap(3, dims, strides, box, base, dataType, swizzle, l2Promotion);
}

// The FP8 o_a input [groups][tokens][8 heads][4 blocks][128] of the four-slot ring's TMA stores: one box is block b of
// 8 heads x 4 groups (an epilogue warp's 32 heads) for one token.
CUtensorMap makeFp8OutMap(Csa2SparseContextParams const& p)
{
    uint64_t const dims[5] = {128, 4, static_cast<uint64_t>(p.headsPerGroup),
        static_cast<uint64_t>(kNumHeads / p.headsPerGroup), static_cast<uint64_t>(p.numTokens)};
    uint64_t const strides[4]
        = {128, kHeadDim, static_cast<uint64_t>(p.fp8GroupStride), static_cast<uint64_t>(p.fp8TokenStride)};
    uint32_t const box[5] = {128, 1, 8, 4, 1};
    return encodeTensorMap(5, dims, strides, box, p.fp8Out, CU_TENSOR_MAP_DATA_TYPE_UINT8, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE);
}

bool isAligned(void const* pointer, size_t alignment)
{
    return reinterpret_cast<uintptr_t>(pointer) % alignment == 0;
}

constexpr int kMaxTokens = 1 << 24;
constexpr int kMaxKeys = 1 << 28;
constexpr uint64_t kMaxTmaStrideBytes = (uint64_t{1} << 40) - 16;

bool validTmaStride(int64_t elements, int64_t minElements, int elementBytes)
{
    if (elements < minElements)
    {
        return false;
    }
    uint64_t const bytes = static_cast<uint64_t>(elements) * static_cast<uint64_t>(elementBytes);
    return bytes % 16 == 0 && bytes <= kMaxTmaStrideBytes;
}

bool nonOverlapping2D(int64_t n0, int64_t s0, int64_t n1, int64_t s1, int64_t elemSpan)
{
    if ((n0 > 1 && s0 < elemSpan) || (n1 > 1 && s1 < elemSpan))
    {
        return false;
    }
    if (n0 <= 1 || n1 <= 1)
    {
        return true;
    }
    // Fast paths for standard group-major or token/block-major non-overlapping layouts.
    if (s0 >= (n1 - 1) * s1 + elemSpan || s1 >= (n0 - 1) * s0 + elemSpan)
    {
        return true;
    }
    // Exact check for arbitrary disjoint interleaved 2D views (n0 <= kNumHeads == 64):
    // spans (i0, i1) and (j0, j1) with dg = j0 - i0 in [1, n0 - 1] overlap iff
    // |dg * s0 - k * s1| < elemSpan for some k in [0, n1 - 1].
    for (int64_t dg = 1; dg < n0; ++dg)
    {
        int64_t const off = dg * s0;
        int64_t const kLo = std::min(n1 - 1, off / s1);
        if (std::abs(off - kLo * s1) < elemSpan)
        {
            return false;
        }
        int64_t const kHi = std::min(n1 - 1, kLo + 1);
        if (std::abs(off - kHi * s1) < elemSpan)
        {
            return false;
        }
    }
    return true;
}

OutputMode resolveOutputMode(Csa2SparseContextParams const& p)
{
    if (p.outputMode != OutputMode::kBf16)
    {
        return p.outputMode;
    }
    return p.mxfp8Out != nullptr ? OutputMode::kMxfp8
                                 : (p.fp8Out != nullptr ? OutputMode::kFp8Block128 : OutputMode::kBf16);
}

void checkParams(Csa2SparseContextParams const& p, OutputMode mode)
{
    TLLM_CHECK_WITH_INFO(
        p.numTokens > 0 && p.numTokens <= kMaxTokens, "CSA2 sparse context numTokens must be in [1, 2^24]");
    int const qBytes = p.qBf16 ? 2 : 1;
    TLLM_CHECK_WITH_INFO(p.q != nullptr && isAligned(p.q, 16) && validTmaStride(p.qHeadStride, kHeadDim, qBytes)
            && (p.numTokens <= 1 || validTmaStride(p.qTokenStride, kNumHeads * p.qHeadStride, qBytes)),
        "CSA2 sparse context Q must be 16-B aligned with valid non-overlapping 16-B multiple strides");
    TLLM_CHECK_WITH_INFO(!p.qBf16 || p.qScale != nullptr, "CSA2 sparse context BF16 Q needs its quant scale");
    TLLM_CHECK_WITH_INFO(p.bank != nullptr && isAligned(p.bank, 16) && p.bankRows > 0 && p.bankRows < kMaxTmaRows,
        "CSA2 sparse context bank must be 16-B aligned with 1 to 2^31 - 1 rows");
    TLLM_CHECK_WITH_INFO(p.indices != nullptr && isAligned(p.indices, 16) && p.maxKeys > 0 && p.maxKeys <= kMaxKeys
            && (p.numTokens <= 1 || (p.indexStride >= p.maxKeys && p.indexStride % 4 == 0)),
        "CSA2 sparse context indices must be 16-B aligned rows with valid 4-element-multiple row stride");
    TLLM_CHECK_WITH_INFO(p.lens != nullptr && p.bmm1Scale != nullptr && p.bmm2Scale != nullptr,
        "CSA2 sparse context needs key counts and BMM scales");
    if (mode == OutputMode::kFp8Block128)
    {
        int const groups = p.headsPerGroup > 0 ? kNumHeads / p.headsPerGroup : 0;
        int64_t const rowBytes = static_cast<int64_t>(p.headsPerGroup) * kHeadDim;
        TLLM_CHECK_WITH_INFO(p.fp8Out != nullptr && isAligned(p.fp8Out, 32) && p.headsPerGroup > 0
                && kNumHeads % p.headsPerGroup == 0 && p.fp8TokenStride % 32 == 0 && p.fp8GroupStride % 32 == 0
                && nonOverlapping2D(groups, p.fp8GroupStride, p.numTokens, p.fp8TokenStride, rowBytes),
            "CSA2 sparse context FP8 output must be 32-B aligned with non-overlapping 32-B multiple strides");
        TLLM_CHECK_WITH_INFO(p.fp8ScaleTokenStride == 1 || p.fp8ScaleBlockStride == 1,
            "CSA2 sparse context FP8 output scales need a unit token or block stride");
        int const blocksPerGroup = p.headsPerGroup * 4;
        bool const scalesDisjoint = p.fp8ScaleTokenStride == 1
            ? nonOverlapping2D(groups, p.fp8ScaleGroupStride, blocksPerGroup, p.fp8ScaleBlockStride, p.fp8ScaleRows)
            : nonOverlapping2D(groups, p.fp8ScaleGroupStride, p.fp8ScaleRows, p.fp8ScaleTokenStride, blocksPerGroup);
        TLLM_CHECK_WITH_INFO(p.fp8Scale != nullptr && p.fp8ScaleRows == (p.numTokens + 3) / 4 * 4 && scalesDisjoint
                && p.positions != nullptr && p.ropeCosSin != nullptr && isAligned(p.ropeCosSin, 16)
                && p.ropeCosSinRows > 0,
            "CSA2 sparse context FP8 output needs non-overlapping scales, positions and non-empty RoPE cos/sin");
    }
    else if (mode == OutputMode::kMxfp8)
    {
        TLLM_CHECK_WITH_INFO(p.mxfp8Out != nullptr && isAligned(p.mxfp8Out, 32) && p.mxfp8Scale != nullptr
                && isAligned(p.mxfp8Scale, 16) && p.positions != nullptr && p.ropeCosSin != nullptr
                && isAligned(p.ropeCosSin, 16) && p.ropeCosSinRows > 0,
            "CSA2 sparse MLA MXFP8 output needs 32-B aligned output, 16-B aligned scales, positions and non-empty "
            "RoPE cos/sin");
    }
    else
    {
        TLLM_CHECK_WITH_INFO(p.out != nullptr && isAligned(p.out, 16) && validTmaStride(p.outHeadStride, kHeadDim, 2)
                && (p.numTokens <= 1 || validTmaStride(p.outTokenStride, kNumHeads * p.outHeadStride, 2)),
            "CSA2 sparse context output must be 16-B aligned with non-overlapping 8-element-multiple strides");
    }
}

// Returns the unique generation ID of the current CUDA context, initializing a primary context lazily on a cold query.
uint64_t currentContextId(int& device)
{
    CUcontext ctx = nullptr;
    CUresult err = cuCtxGetCurrent(&ctx);
    if (err == CUDA_ERROR_NOT_INITIALIZED || ctx == nullptr)
    {
        TLLM_CUDA_CHECK(cudaFree(nullptr));
        err = cuCtxGetCurrent(&ctx);
    }
    TLLM_CHECK_WITH_INFO(err == CUDA_SUCCESS && ctx != nullptr, "cuCtxGetCurrent failed with error %d", err);
    unsigned long long ctxId = 0;
    err = cuCtxGetId(ctx, &ctxId);
    TLLM_CHECK_WITH_INFO(err == CUDA_SUCCESS && ctxId != 0, "cuCtxGetId failed with error %d", err);
    TLLM_CUDA_CHECK(cudaGetDevice(&device));
    return static_cast<uint64_t>(ctxId);
}

// The kernel needs more than the default 48 KB of dynamic shared memory; renewed automatically if the CUDA context
// generation changes on this device.
template <auto KernelFn>
void ensureDynamicSmemAttribute(size_t smemBytes, int device, uint64_t ctxId)
{
    static std::array<std::atomic<uint64_t>, kMaxDevices> configuredCtx{};
    if (device >= 0 && device < kMaxDevices && configuredCtx[device].load(std::memory_order_acquire) == ctxId)
    {
        return;
    }
    TLLM_CUDA_CHECK(
        cudaFuncSetAttribute(KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smemBytes)));
    if (device >= 0 && device < kMaxDevices)
    {
        configuredCtx[device].store(ctxId, std::memory_order_release);
    }
}

template <auto KernelFn>
void ensureDynamicSmemAttribute(size_t smemBytes)
{
    int device = 0;
    uint64_t const ctxId = currentContextId(device);
    ensureDynamicSmemAttribute<KernelFn>(smemBytes, device, ctxId);
}

// The kernel needs more than the default 48 KB of dynamic shared memory; the attributes are set once per CUDA context
// generation of a device. The four-slot ring also needs the oversized shared memory mode, set through the driver API
// (some CUDA runtimes reject the attribute); returns false when the device or driver refuses it.
template <bool kBf16Q, OutputMode kOutputMode, int kSlots>
bool ensureSharedMemoryAttribute()
{
    constexpr auto fn = &csa2SparseContextKernel<kBf16Q, kOutputMode, kSlots>;
    if constexpr (kSlots == 3)
    {
        ensureDynamicSmemAttribute<fn>(detail::kSmemBytes<kSlots>);
        return true;
    }
    else
    {
        static std::array<std::atomic<uint64_t>, kMaxDevices> setCtx{};
        static std::array<std::atomic<uint64_t>, kMaxDevices> refusedCtx{};
        int device = 0;
        uint64_t const ctxId = currentContextId(device);
        if (device >= 0 && device < kMaxDevices)
        {
            if (setCtx[device].load(std::memory_order_acquire) == ctxId)
            {
                return true;
            }
            if (refusedCtx[device].load(std::memory_order_acquire) == ctxId)
            {
                return false;
            }
        }
        // CU_DEVICE_ATTRIBUTE 150: the oversized shared memory available to one block; CU_FUNC_ATTRIBUTE 17: the shared
        // memory mode, 3 = allow oversized (the maximum dynamic size stays at the opt-in; launches may exceed it).
        constexpr auto kOversizedPerBlock = static_cast<CUdevice_attribute>(150);
        constexpr auto kSharedMemoryMode = static_cast<CUfunction_attribute>(17);
        constexpr int kAllowOversized = 3;
        auto const driver = common::CUDADriverWrapper::getInstance();
        cudaFuncAttributes attributes{};
        CUdevice cuDevice = 0;
        int oversized = 0;
        CUfunction function = nullptr;
        TLLM_CUDA_CHECK(cudaFuncGetAttributes(&attributes, fn));
        TLLM_CUDA_CHECK(cudaGetFuncBySymbol(&function, reinterpret_cast<void const*>(fn)));
        bool const ok = driver->cuCtxGetDevice(&cuDevice) == CUDA_SUCCESS
            && driver->cuDeviceGetAttribute(&oversized, kOversizedPerBlock, cuDevice) == CUDA_SUCCESS
            && attributes.sharedSizeBytes + detail::kSmemBytes<kSlots> <= static_cast<size_t>(oversized)
            && driver->cuFuncSetAttribute(
                   function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, common::getMaxSharedMemoryPerBlockOptin())
                == CUDA_SUCCESS
            && driver->cuFuncSetAttribute(function, kSharedMemoryMode, kAllowOversized) == CUDA_SUCCESS;
        if (!ok)
        {
            TLLM_LOG_WARNING("CSA2 sparse context: oversized shared memory unavailable; using the three-slot ring");
        }
        if (device >= 0 && device < kMaxDevices)
        {
            (ok ? setCtx : refusedCtx)[device].store(ctxId, std::memory_order_release);
        }
        return ok;
    }
}

bool isSm103EngineSupportedImpl(int& device, uint64_t& ctxId)
{
#if defined(PLACEHOLDER_KERNELS) || !defined(CSA2_SPARSE_MLA_HAS_SM103_IMAGE)
    static_cast<void>(device);
    static_cast<void>(ctxId);
    return false;
#else
    static std::array<std::atomic<uint64_t>, kMaxDevices> supportedCtx{};
    static std::array<std::atomic<uint64_t>, kMaxDevices> unsupportedCtx{};
    ctxId = currentContextId(device);
    if (device >= 0 && device < kMaxDevices)
    {
        if (supportedCtx[device].load(std::memory_order_acquire) == ctxId)
        {
            return true;
        }
        if (unsupportedCtx[device].load(std::memory_order_acquire) == ctxId)
        {
            return false;
        }
    }
    bool supported = false;
    if (common::getSMVersion() == 103)
    {
        size_t const maxSmem = static_cast<size_t>(common::getMaxSharedMemoryPerBlockOptin());
        auto checkVariant = [&](auto kernelFn, size_t dynSmem) -> bool
        {
            cudaFuncAttributes attr{};
            cudaError_t const status = cudaFuncGetAttributes(&attr, kernelFn);
            if (status == cudaErrorInvalidDeviceFunction || status == cudaErrorNoKernelImageForDevice)
            {
                static_cast<void>(cudaGetLastError());
                return false;
            }
            if (status != cudaSuccess)
            {
                // Propagate transient driver/runtime errors instead of caching false.
                TLLM_CUDA_CHECK(status);
            }
            // Require a real sm_103a image (not an sm_100f family fallback whose SM103 body traps).
            return attr.binaryVersion == 103 && attr.sharedSizeBytes + dynSmem <= maxSmem;
        };
        supported
            = checkVariant(csa2Sm103Swa2EpiKernel<OutputMode::kFp8Block128, false>, sm103Detail::kSmemBytesSwaStat)
            && checkVariant(
                csa2Sm103Swa2EpiKernel<OutputMode::kFp8Block128, false, true>, sm103Detail::kSmemBytesSwaStat)
            && checkVariant(csa2Sm103Swa2EpiKernel<OutputMode::kMxfp8, false>, sm103Detail::kSmemBytesSwaStat)
            && checkVariant(csa2Sm103Swa2EpiKernel<OutputMode::kBf16, true>, sm103Detail::kSmemBytesSwaStat)
            && checkVariant(csa2Sm103Swa2EpiKernel<OutputMode::kMxfp8, true>, sm103Detail::kSmemBytesSwaStat)
            && checkVariant(csa2Sm103HalfRingKernel<OutputMode::kBf16, false>, sm103Detail::kSmemBytesHalfRing)
            && checkVariant(csa2Sm103HalfRingKernel<OutputMode::kBf16, true>, sm103Detail::kSmemBytesHalfRing)
            && checkVariant(csa2Sm103HalfRingKernel<OutputMode::kMxfp8, false>, sm103Detail::kSmemBytesHalfRing)
            && checkVariant(csa2Sm103HalfRingKernel<OutputMode::kMxfp8, true>, sm103Detail::kSmemBytesHalfRing);
    }
    if (device >= 0 && device < kMaxDevices)
    {
        (supported ? supportedCtx : unsupportedCtx)[device].store(ctxId, std::memory_order_release);
    }
    return supported;
#endif
}

KernelParams makeKernelParams(Csa2SparseContextParams const& p)
{
    KernelParams kp{};
    kp.indices = p.indices;
    kp.indexStride = p.indexStride;
    kp.maxKeys = p.maxKeys;
    kp.lens = p.lens;
    kp.bmm1Scale = p.bmm1Scale;
    kp.bmm2Scale = p.bmm2Scale;
    kp.qScale = p.qScale;
    kp.attnSinks = p.attnSinks;
    kp.numTokens = p.numTokens;
    kp.bankRows = static_cast<int>(p.bankRows);
    kp.out = static_cast<uint16_t*>(p.out);
    kp.outTokenStride = p.outTokenStride;
    kp.outHeadStride = p.outHeadStride;
    kp.fp8Out = static_cast<uint8_t*>(p.fp8Out);
    kp.fp8GroupStride = p.fp8GroupStride;
    kp.fp8TokenStride = p.fp8TokenStride;
    kp.fp8Scale = p.fp8Scale;
    kp.fp8ScaleGroupStride = p.fp8ScaleGroupStride;
    kp.fp8ScaleBlockStride = p.fp8ScaleBlockStride;
    kp.fp8ScaleTokenStride = p.fp8ScaleTokenStride;
    kp.fp8ScaleRows = p.fp8ScaleRows;
    kp.headsPerGroup = p.headsPerGroup;
    kp.positions = p.positions;
    kp.positions64 = p.positions64;
    kp.ropeCosSin = p.ropeCosSin;
    kp.ropeCosSinRows = p.ropeCosSinRows;
    kp.mxfp8Out = static_cast<uint8_t*>(p.mxfp8Out);
    kp.mxfp8Scale = static_cast<uint8_t*>(p.mxfp8Scale);
    kp.mxfp8ScaleRows = (p.numTokens + 127) / 128 * 128;
    return kp;
}

template <auto KernelFn>
void launchSm103Variant(int grid, int threads, size_t smemBytes, cudaStream_t stream, bool enablePdl, int device,
    uint64_t ctxId, CUtensorMap const& tmapBank, CUtensorMap const& tmapQ, CUtensorMap const& tmapTile,
    KernelParams const& kp)
{
    ensureDynamicSmemAttribute<KernelFn>(smemBytes, device, ctxId);
    if (enablePdl)
    {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{dim3(grid, 1, 1), dim3(threads, 1, 1), smemBytes, stream, attr, 1};
        TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, KernelFn, tmapBank, tmapQ, tmapTile, kp));
    }
    else
    {
        KernelFn<<<grid, threads, smemBytes, stream>>>(tmapBank, tmapQ, tmapTile, kp);
    }
    TLLM_CUDA_CHECK(cudaGetLastError());
}

template <OutputMode kOutputMode, bool kZeroOnEmpty>
void launchSm103(
    Csa2SparseContextParams const& p, CUtensorMap const& tmapQ, cudaStream_t stream, int device, uint64_t ctxId)
{
    CUtensorMap const tmapBank = makeBankMap(p.bank, p.bankRows, 1);
    CUtensorMap const tmapTile = makeBankMap(p.bank, p.bankRows, detail::kBlockKeys);
    KernelParams const kp = makeKernelParams(p);
    int const grid = std::min(p.numTokens, common::getMultiProcessorCount());

    if (p.maxKeys <= detail::kBlockKeys)
    {
        // Only grouped FP8 uses window reuse. Static scheduling keeps the MXFP8 epilogue fused.
        if constexpr (kOutputMode == OutputMode::kFp8Block128 && !kZeroOnEmpty)
        {
            constexpr int kMinRingTokens = 3072;
            if (p.fullSwaWindow && p.maxKeys == detail::kBlockKeys && p.numTokens >= kMinRingTokens)
            {
                launchSm103Variant<&csa2Sm103Swa2EpiKernel<kOutputMode, false, true>>(grid, 512,
                    sm103Detail::kSmemBytesSwaStat, stream, p.enablePdl, device, ctxId, tmapBank, tmapQ, tmapTile, kp);
                return;
            }
        }
        launchSm103Variant<&csa2Sm103Swa2EpiKernel<kOutputMode, kZeroOnEmpty>>(grid, 512,
            sm103Detail::kSmemBytesSwaStat, stream, p.enablePdl, device, ctxId, tmapBank, tmapQ, tmapTile, kp);
        return;
    }
    if constexpr (kZeroOnEmpty)
    {
        if (p.numTokens < p.highBatchMinTokens)
        {
            launchSm103Variant<&csa2Sm103HalfRingKernel<kOutputMode, false>>(grid, 640, sm103Detail::kSmemBytesHalfRing,
                stream, p.enablePdl, device, ctxId, tmapBank, tmapQ, tmapTile, kp);
            return;
        }
        launchSm103Variant<&csa2Sm103HalfRingKernel<kOutputMode, true>>(grid, 768, sm103Detail::kSmemBytesHalfRing,
            stream, p.enablePdl, device, ctxId, tmapBank, tmapQ, tmapTile, kp);
    }
}

template <bool kBf16Q, OutputMode kOutputMode, int kSlots>
void launchLegacySm100(Csa2SparseContextParams const& p, CUtensorMap const& tmapQ, cudaStream_t stream)
{
    CUtensorMap const tmapBank = makeBankMap(p.bank, p.bankRows, 1);
    CUtensorMap const tmapTile = makeBankMap(p.bank, p.bankRows, detail::kBlockKeys);
    // The three-slot FP8 outputs leave through plain stores; their launches pass the bank map in the unused output
    // slot.
    CUtensorMap tmapOut = tmapBank;
    if constexpr (kSlots == 4)
    {
        tmapOut = makeFp8OutMap(p);
    }
    else if constexpr (kOutputMode == OutputMode::kBf16)
    {
        tmapOut = makeTokenMap(p.out, p.numTokens, p.outTokenStride, p.outHeadStride, 2, 32, 32,
            CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE);
    }
    KernelParams const kp = makeKernelParams(p);
    int const grid = std::min(p.numTokens, common::getMultiProcessorCount());
    csa2SparseContextKernel<kBf16Q, kOutputMode, kSlots>
        <<<grid, detail::kNumThreads<kBf16Q, kSlots>, detail::kSmemBytes<kSlots>, stream>>>(
            tmapBank, tmapQ, tmapTile, tmapOut, kp);
    TLLM_CUDA_CHECK(cudaGetLastError());
}

template <bool kBf16Q>
void launchFp8Output(Csa2SparseContextParams const& p, CUtensorMap const& tmapQ, cudaStream_t stream)
{
    // Queries of several KV blocks wait on their row gathers; SM107's oversized shared memory holds a fourth ring slot
    // for them. Single-block (sliding-window only) launches keep three slots.
    if (p.maxKeys > detail::kBlockKeys && p.headsPerGroup == 8 && common::getSMVersion() == 107
        && ensureSharedMemoryAttribute<kBf16Q, OutputMode::kFp8Block128, 4>())
    {
        launchLegacySm100<kBf16Q, OutputMode::kFp8Block128, 4>(p, tmapQ, stream);
        return;
    }
    ensureSharedMemoryAttribute<kBf16Q, OutputMode::kFp8Block128, 3>();
    launchLegacySm100<kBf16Q, OutputMode::kFp8Block128, 3>(p, tmapQ, stream);
}

template <bool kBf16Q>
void launchLegacyOutput(
    Csa2SparseContextParams const& p, OutputMode mode, CUtensorMap const& tmapQ, cudaStream_t stream)
{
    switch (mode)
    {
    case OutputMode::kBf16:
        ensureSharedMemoryAttribute<kBf16Q, OutputMode::kBf16, 3>();
        launchLegacySm100<kBf16Q, OutputMode::kBf16, 3>(p, tmapQ, stream);
        break;
    case OutputMode::kFp8Block128: launchFp8Output<kBf16Q>(p, tmapQ, stream); break;
    case OutputMode::kMxfp8:
        ensureSharedMemoryAttribute<kBf16Q, OutputMode::kMxfp8, 3>();
        launchLegacySm100<kBf16Q, OutputMode::kMxfp8, 3>(p, tmapQ, stream);
        break;
    }
}

} // namespace

bool isSupported()
{
#if defined(PLACEHOLDER_KERNELS)
    return false;
#else
    static std::array<std::atomic<uint64_t>, kMaxDevices> supportedCtx{};
    static std::array<std::atomic<uint64_t>, kMaxDevices> unsupportedCtx{};
    int device = 0;
    uint64_t const ctxId = currentContextId(device);
    if (device >= 0 && device < kMaxDevices)
    {
        if (supportedCtx[device].load(std::memory_order_acquire) == ctxId)
        {
            return true;
        }
        if (unsupportedCtx[device].load(std::memory_order_acquire) == ctxId)
        {
            return false;
        }
    }
    bool supported = false;
    if (common::isSM100Family())
    {
        // The family builds carry no image for some members; ask the runtime for one.
        cudaFuncAttributes attributes{};
        cudaError_t const status
            = cudaFuncGetAttributes(&attributes, csa2SparseContextKernel<true, OutputMode::kBf16, 3>);
        if (status == cudaSuccess)
        {
            supported = attributes.sharedSizeBytes + detail::kSmemBytes<3>
                <= static_cast<size_t>(common::getMaxSharedMemoryPerBlockOptin());
        }
        else if (status == cudaErrorInvalidDeviceFunction || status == cudaErrorNoKernelImageForDevice)
        {
            static_cast<void>(cudaGetLastError());
            supported = false;
        }
        else
        {
            // Propagate transient driver/runtime errors instead of caching false.
            TLLM_CUDA_CHECK(status);
        }
    }
    if (device >= 0 && device < kMaxDevices)
    {
        (supported ? supportedCtx : unsupportedCtx)[device].store(ctxId, std::memory_order_release);
    }
    return supported;
#endif
}

bool prepare()
{
#if defined(PLACEHOLDER_KERNELS)
    return false;
#else
    if (!isSupported())
    {
        return false;
    }
    ensureSharedMemoryAttribute<true, OutputMode::kBf16, 3>();
    ensureSharedMemoryAttribute<false, OutputMode::kBf16, 3>();
    ensureSharedMemoryAttribute<true, OutputMode::kFp8Block128, 3>();
    ensureSharedMemoryAttribute<false, OutputMode::kFp8Block128, 3>();
    ensureSharedMemoryAttribute<true, OutputMode::kMxfp8, 3>();
    ensureSharedMemoryAttribute<false, OutputMode::kMxfp8, 3>();
    if (common::getSMVersion() != 107)
    {
        return false;
    }
    bool const bf16Q = ensureSharedMemoryAttribute<true, OutputMode::kFp8Block128, 4>();
    bool const fp8Q = ensureSharedMemoryAttribute<false, OutputMode::kFp8Block128, 4>();
    return bf16Q && fp8Q;
#endif
}

bool isSm103EngineSupported()
{
    int device = 0;
    uint64_t ctxId = 0;
    return isSm103EngineSupportedImpl(device, ctxId);
}

void run(Csa2SparseContextParams const& params, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(params.numTokens >= 0, "CSA2 sparse context needs a non-negative token count");
    if (params.numTokens == 0)
    {
        return;
    }
    OutputMode const mode = resolveOutputMode(params);
    checkParams(params, mode);

    // Preserve the projection format. Full grouped-FP8 and BF16 context keep the overlapped rescale kernel, and so do
    // grouped-FP8 scales stored token-major (the SM103 engine writes them with unit token stride).
    // MXFP8 context tiles of more than 128 keys, with BF16 Q or without the engine take the SM100-family kernel.
    bool const useSm103Context = mode != OutputMode::kBf16 && params.maxKeys <= detail::kBlockKeys
        && (mode != OutputMode::kFp8Block128 || params.fp8ScaleTokenStride == 1);
    int device = 0;
    uint64_t ctxId = 0;
    if (!params.qBf16 && (params.zeroOnEmpty || useSm103Context) && isSm103EngineSupportedImpl(device, ctxId))
    {
        CUtensorMap const tmapQ
            = makeTokenMap(params.q, params.numTokens, params.qTokenStride, params.qHeadStride, 1, 128, kNumHeads,
                CU_TENSOR_MAP_DATA_TYPE_UINT8, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
        if (params.zeroOnEmpty)
        {
            switch (mode)
            {
            case OutputMode::kBf16: launchSm103<OutputMode::kBf16, true>(params, tmapQ, stream, device, ctxId); break;
            case OutputMode::kMxfp8: launchSm103<OutputMode::kMxfp8, true>(params, tmapQ, stream, device, ctxId); break;
            case OutputMode::kFp8Block128:
                TLLM_THROW("CSA2 sparse MLA decode zero-on-empty mode does not support FP8 block-128 output");
            }
        }
        else if (mode == OutputMode::kMxfp8)
        {
            launchSm103<OutputMode::kMxfp8, false>(params, tmapQ, stream, device, ctxId);
        }
        else
        {
            launchSm103<OutputMode::kFp8Block128, false>(params, tmapQ, stream, device, ctxId);
        }
        return;
    }

    TLLM_CHECK_WITH_INFO(!params.zeroOnEmpty, "CSA2 sparse MLA decode zero-on-empty mode requires SM103 build and GPU");
    if (params.qBf16)
    {
        // Q quantization reads 64 BF16 channels (128 B) per box; the converted E4M3 chunk replaces the first box.
        CUtensorMap const tmapQ
            = makeTokenMap(params.q, params.numTokens, params.qTokenStride, params.qHeadStride, 2, 64, kNumHeads,
                CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
        launchLegacyOutput<true>(params, mode, tmapQ, stream);
    }
    else
    {
        CUtensorMap const tmapQ
            = makeTokenMap(params.q, params.numTokens, params.qTokenStride, params.qHeadStride, 1, 128, kNumHeads,
                CU_TENSOR_MAP_DATA_TYPE_UINT8, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
        launchLegacyOutput<false>(params, mode, tmapQ, stream);
    }
}

} // namespace kernels::csa2SparseContext

TRTLLM_NAMESPACE_END
