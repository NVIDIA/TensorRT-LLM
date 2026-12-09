/*
 * Copyright (c) 2019-2026, NVIDIA CORPORATION.  All rights reserved.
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
#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/common/cudaTypeUtils.cuh"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/common/envUtils.h"
#include "tensorrt_llm/common/quantTypeUtils.cuh"
#include "tensorrt_llm/common/reduceKernelUtils.cuh"
#include "tensorrt_llm/kernels/quantization.cuh"
#include "tensorrt_llm/kernels/quantization.h"
#include <float.h>

using namespace tensorrt_llm::common;

TRTLLM_NAMESPACE_BEGIN

namespace kernels
{

__global__ static void quantizedKernel(char4* dst, float4 const* src, int64_t const sizeDiv4, float const* scalePtr)
{
    for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < sizeDiv4; idx += blockDim.x * gridDim.x)
    {
        float const scale = __ldg(scalePtr);
        char4 tmp;
        float4 const floatTmp = __ldg(src + idx);
        tmp.x = cuda_cast<int8_t>(floatTmp.x * scale);
        tmp.y = cuda_cast<int8_t>(floatTmp.y * scale);
        tmp.z = cuda_cast<int8_t>(floatTmp.z * scale);
        tmp.w = cuda_cast<int8_t>(floatTmp.w * scale);
        dst[idx] = tmp;
    }
}

__global__ static void quantizedKernel(char4* dst, half2 const* src, int64_t const sizeDiv4, float const* scalePtr)
{
    for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < sizeDiv4; idx += blockDim.x * gridDim.x)
    {
        float const scale = __ldg(scalePtr);
        char4 tmp;
        int srcId = idx << 1;

        uint2 const h2 = __ldg(reinterpret_cast<uint2 const*>(src + srcId));

        half2 const half2Tmp = reinterpret_cast<half2 const&>(h2.x);
        half2 const half2Tmp2 = reinterpret_cast<half2 const&>(h2.y);

        tmp.x = cuda_cast<int8_t>(cuda_cast<float>(half2Tmp.x) * scale);
        tmp.y = cuda_cast<int8_t>(cuda_cast<float>(half2Tmp.y) * scale);
        tmp.z = cuda_cast<int8_t>(cuda_cast<float>(half2Tmp2.x) * scale);
        tmp.w = cuda_cast<int8_t>(cuda_cast<float>(half2Tmp2.y) * scale);
        dst[idx] = tmp;
    }
}

#ifdef ENABLE_BF16
__global__ static void quantizedKernel(
    char4* dst, __nv_bfloat162 const* src, int64_t const sizeDiv4, float const* scalePtr)
{
    for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < sizeDiv4; idx += blockDim.x * gridDim.x)
    {
        float const scale = __ldg(scalePtr);
        char4 tmp;
        int srcId = idx << 1;

        uint2 const h2 = __ldg(reinterpret_cast<uint2 const*>(src + srcId));

        __nv_bfloat162 const bfloat162Tmp = reinterpret_cast<__nv_bfloat162 const&>(h2.x);
        __nv_bfloat162 const bfloat162Tmp2 = reinterpret_cast<__nv_bfloat162 const&>(h2.y);

        tmp.x = cuda_cast<int8_t>(cuda_cast<float>(bfloat162Tmp.x) * scale);
        tmp.y = cuda_cast<int8_t>(cuda_cast<float>(bfloat162Tmp.y) * scale);
        tmp.z = cuda_cast<int8_t>(cuda_cast<float>(bfloat162Tmp2.x) * scale);
        tmp.w = cuda_cast<int8_t>(cuda_cast<float>(bfloat162Tmp2.y) * scale);

        dst[idx] = tmp;
    }
}
#endif

template <typename T>
void invokeQuantization(
    int8_t* dst, T const* src, int64_t const size, float const* scalePtr, cudaStream_t stream, int maxGridSize)
{
    TLLM_CHECK_WITH_INFO(size % 4 == 0, "[ERROR][invokeQuantization] size should be a multiple of 4.\n");

    int numBlocks{static_cast<int>((size + 255) / 256)};
    dim3 grid(std::min(numBlocks, maxGridSize));
    TLLM_CHECK_WITH_INFO(grid.x <= maxGridSize, "[ERROR][invokeQuantization] grid max size is exceeded\n");
    dim3 block(64);
    if (std::is_same_v<T, float>)
    {
        quantizedKernel<<<grid, block, 0, stream>>>((char4*) dst, (float4 const*) src, size / 4, scalePtr);
    }
    else if (std::is_same_v<T, half>)
    {
        quantizedKernel<<<grid, block, 0, stream>>>((char4*) dst, (half2 const*) src, size / 4, scalePtr);
    }
#ifdef ENABLE_BF16
    else if (std::is_same_v<T, __nv_bfloat16>)
    {
        quantizedKernel<<<grid, block, 0, stream>>>((char4*) dst, (__nv_bfloat162 const*) src, size / 4, scalePtr);
    }
#endif
}

template void invokeQuantization<float>(
    int8_t* dst, float const* src, int64_t const size, float const* scalePtr, cudaStream_t stream, int maxGridSize);

template void invokeQuantization<half>(
    int8_t* dst, half const* src, int64_t const size, float const* scalePtr, cudaStream_t stream, int maxGridSize);

#ifdef ENABLE_BF16
template void invokeQuantization<__nv_bfloat16>(int8_t* dst, __nv_bfloat16 const* src, int64_t const size,
    float const* scalePtr, cudaStream_t stream, int maxGridSize);
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

// Do per-token (row) quantization from fp16/bf16/fp32 to int8/fp8_e4m3.
template <typename T, typename QuantT>
void invokePerTokenQuantization(QuantT* dst, T const* src, int64_t const numRows, int64_t const numCols,
    float const* clampPtr, float* scalePtr, float* sumPtr, QuantMode quantMode, cudaStream_t stream)
{
    // each block is responsible for a single row
    dim3 const block(512);
    dim3 const grid(numRows);

    // The number of elements in the packed uint4 vec.
    static constexpr int NUM_ELTS_PER_VEC = sizeof(uint4) / sizeof(T);
    TLLM_CHECK_WITH_INFO(numCols % NUM_ELTS_PER_VEC == 0, "Not supported.");

    // Cache vectors to smem to avoid reloading.
    size_t const dynamicSmemSz = numCols * sizeof(T);
    // Need to check if smem capacity is enough.
    bool useSmem = true;
    if (dynamicSmemSz >= 48 * 1024)
    {
        cudaError_t res = cudaFuncSetAttribute(
            perTokenQuantization<T, QuantT, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamicSmemSz);
        // Fall back to reloading-reversion if smem is not enough.
        useSmem = (res == cudaSuccess);
    }

    // Enable min_scaling_factor if it is fp8 rowwise per-token quantization.
    bool hasFp8MinScaling = quantMode.hasFp8RowWise();
    // Do we use smem ?
    if (useSmem)
    {
        perTokenQuantization<T, QuantT, true><<<grid, block, dynamicSmemSz, stream>>>(
            dst, src, numRows, numCols, clampPtr, scalePtr, sumPtr, hasFp8MinScaling);
    }
    else
    {
        perTokenQuantization<T, QuantT, false>
            <<<grid, block, 0, stream>>>(dst, src, numRows, numCols, clampPtr, scalePtr, sumPtr, hasFp8MinScaling);
    }
}

#define INSTANTIATE_INVOKE_PER_TOKEN_QUANTIZATION(T, QuantT)                                                           \
    template void invokePerTokenQuantization(QuantT* dst, const T* src, const int64_t numRows, const int64_t numCols,  \
        float const* clampPtr, float* scalePtr, float* sumPtr, QuantMode quantMode, cudaStream_t stream)

INSTANTIATE_INVOKE_PER_TOKEN_QUANTIZATION(float, int8_t);
INSTANTIATE_INVOKE_PER_TOKEN_QUANTIZATION(half, int8_t);
#ifdef ENABLE_BF16
INSTANTIATE_INVOKE_PER_TOKEN_QUANTIZATION(__nv_bfloat16, int8_t);
#endif

#ifdef ENABLE_FP8
INSTANTIATE_INVOKE_PER_TOKEN_QUANTIZATION(float, __nv_fp8_e4m3);
INSTANTIATE_INVOKE_PER_TOKEN_QUANTIZATION(half, __nv_fp8_e4m3);
#ifdef ENABLE_BF16
INSTANTIATE_INVOKE_PER_TOKEN_QUANTIZATION(__nv_bfloat16, __nv_fp8_e4m3);
#endif
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////
// FP4 Quantization

template <typename T, int SF_VEC_SIZE>
void invokeFP4Quantization(int b, int m, int n, T const* input, float const* SFScale, int64_t* output, int32_t* SFOuput,
    bool useUE8M0, QuantizationSFLayout layout, int multiProcessorCount, cudaStream_t stream)
{
    if (b == 0 || m == 0 || n == 0)
    {
        return;
    }

#ifdef ENABLE_FP8
    if constexpr (std::is_same_v<T, __nv_fp8_e4m3>)
    {
        // Grid, Block size.
        // Each thread converts 16 values.
        dim3 block(std::min(int(n / CVT_FP8_TO_FP4_ELTS_PER_THREAD), 512));
        // Get number of blocks per SM (assume we can fully utilize the SM).
        int const numBlocksPerSM = std::max(1u, 2048u / block.x);
        // The number of blocks for m. The m dimension will be padded to 128 for swizzled layout.
        int numBlocksForM = layout == QuantizationSFLayout::SWIZZLED ? PadUpFn(m, 128) : m;
        dim3 grid(std::min(numBlocksForM, multiProcessorCount * numBlocksPerSM));

        // Launch the cvt kernel.
        auto* kernel_instance = useUE8M0
            ? &quantize_with_block_size<BlockScaleQuantizationType::FP8_TO_FP4, T, SF_VEC_SIZE, true>
            : &quantize_with_block_size<BlockScaleQuantizationType::FP8_TO_FP4, T, SF_VEC_SIZE, false>;
        kernel_instance<<<grid, block, 0, stream>>>(b, m, n, n, input, SFScale, reinterpret_cast<uint32_t*>(output),
            reinterpret_cast<uint32_t*>(SFOuput), layout);
    }
    else
#endif
    {
        // Grid, Block size.
        // Each thread converts 8 values.
        dim3 block(std::min(int(n / CVT_ELTS_PER_THREAD), 512));
        // Get number of blocks per SM (assume we can fully utilize the SM).
        int const numBlocksPerSM = std::max(1u, 2048u / block.x);
        // The number of blocks for m. The m dimension will be padded to 128 for swizzled layout.
        int numBlocksForM = layout == QuantizationSFLayout::SWIZZLED ? PadUpFn(m, 128) : m;
        dim3 grid(std::min(numBlocksForM, multiProcessorCount * numBlocksPerSM));

        // Launch the cvt kernel.
        auto* kernel_instance = useUE8M0
            ? &quantize_with_block_size<BlockScaleQuantizationType::FP16_TO_FP4, T, SF_VEC_SIZE, true>
            : &quantize_with_block_size<BlockScaleQuantizationType::FP16_TO_FP4, T, SF_VEC_SIZE, false>;
        cudaLaunchConfig_t config;
        config.gridDim = grid;
        config.blockDim = block;
        config.dynamicSmemBytes = 0;
        config.stream = stream;
        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = tensorrt_llm::common::getEnvEnablePDL();
        config.numAttrs = 1;
        config.attrs = attrs;
        TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel_instance, b, m, n, n, input, SFScale,
            reinterpret_cast<uint32_t*>(output), reinterpret_cast<uint32_t*>(SFOuput), layout));
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// MXFP8 quantization of a few rows with swizzled scale factors

namespace
{

// One CTA converts 1024 columns (eight 128-column scale-factor atoms) of one row.
constexpr int kMxfp8SmallMThreads = 128;
// Rows 0..31 of a swizzled 128x4 atom are the first entries of its 32 16-byte slots.
constexpr int kMxfp8SmallMMaxRows = 32;

// MXFP8 quantization (K32 UE8M0 scales, swizzled 128x4 layout) of one unpadded [numRows, numCols] matrix with
// numRows <= 32 and numCols % 128 == 0.
//
// quantize_with_block_size gives each CTA one padded row, so a few rows launch 128 CTAs and most of them only write
// zero padding scale factors one byte at a time. Here each thread converts one 8-element vector with
// cvt_warp_fp16_to_mxfp8, the function that quantize_with_block_size uses, so the values and scale factors are bitwise
// the same. The grid is (ceil(numCols / 1024), numRows), and the scale factors are written in 16-byte stores:
//
// A 128-column atom of the swizzled layout has 32 slots of 16 bytes. Slot r holds the four K32 scales of rows r,
// r + 32, r + 64 and r + 96. For r < numRows the slot is [four scales of row r, 12 zero bytes]; the other slots are
// zero. Every byte of the scale-factor buffer is written.
template <typename T>
__global__ void __launch_bounds__(kMxfp8SmallMThreads)
    quantize_mxfp8_small_m_swizzled(int32_t numRows, int32_t numCols, T const* in, uint64_t* out, uint4* SFout)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    // 16 threads convert the 128 columns of one atom.
    constexpr int kVecsPerAtom = 4 * 32 / CVT_ELTS_PER_THREAD;
    constexpr int kAtomsPerCta = kMxfp8SmallMThreads / kVecsPerAtom;
    constexpr int kSlotsPerAtom = 32;

    int const numVecs = numCols / CVT_ELTS_PER_THREAD;
    int const rowIdx = blockIdx.y;
    int const vecIdx = blockIdx.x * kMxfp8SmallMThreads + threadIdx.x;
    // numCols % 128 == 0, so the 16 threads of an atom are all active or all inactive.
    bool const active = vecIdx < numVecs;
    int64_t const offset = static_cast<int64_t>(rowIdx) * numVecs + vecIdx;

    cudaGridDependencySynchronize();

    // Inactive threads convert zeros, so that every lane takes part in the shuffles below.
    PackedVec<T> vec{};
    if (active)
    {
        vec = reinterpret_cast<PackedVec<T> const*>(in)[offset];
    }
    uint8_t sf = 0;
    uint64_t const values = cvt_warp_fp16_to_mxfp8<T, 32>(vec, &sf);
    if (active)
    {
        out[offset] = values;
    }

    // The first lane of each 16-lane group stores the slot of this row: its own scale and those of lanes +4, +8, +12.
    int const lane = threadIdx.x % 32;
    int const groupLane = lane & ~(kVecsPerAtom - 1);
    uint32_t const sf1 = __shfl_sync(0xffffffffU, static_cast<uint32_t>(sf), groupLane + 4);
    uint32_t const sf2 = __shfl_sync(0xffffffffU, static_cast<uint32_t>(sf), groupLane + 8);
    uint32_t const sf3 = __shfl_sync(0xffffffffU, static_cast<uint32_t>(sf), groupLane + 12);
    if (active && lane == groupLane)
    {
        int const atomIdx = vecIdx / kVecsPerAtom;
        SFout[atomIdx * kSlotsPerAtom + rowIdx]
            = make_uint4(static_cast<uint32_t>(sf) | (sf1 << 8) | (sf2 << 16) | (sf3 << 24), 0U, 0U, 0U);
    }

    // The CTAs of one column chunk share the zero slots of the rows numRows..31 of its atoms.
    int const firstAtom = blockIdx.x * kAtomsPerCta;
    int const numAtoms = min(kAtomsPerCta, numCols / 128 - firstAtom);
    int const numPadRows = kSlotsPerAtom - numRows;
    for (int i = rowIdx * kMxfp8SmallMThreads + threadIdx.x; i < numAtoms * numPadRows;
         i += numRows * kMxfp8SmallMThreads)
    {
        SFout[(firstAtom + i / numPadRows) * kSlotsPerAtom + numRows + i % numPadRows] = make_uint4(0U, 0U, 0U, 0U);
    }

    // The PDL contract of quantize_with_block_size: every store is visible before any thread triggers completion.
    __threadfence();
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Runs quantize_mxfp8_small_m_swizzled when the problem fits it. Returns false when the caller must run
// quantize_with_block_size.
template <typename T>
bool launchMxFP8SmallMSwizzled(int b, int m, int n, int padded_n, T const* input, int64_t* output, int32_t* SFOuput,
    QuantizationSFLayout layout, cudaStream_t stream)
{
    // Up to 2048 columns both kernels run at the launch latency on B200, and quantize_with_block_size is not slower.
    constexpr int kMinCols = 2048;
    static int const smVersion = tensorrt_llm::common::getSMVersion();
    bool const fits = (smVersion == 100 || smVersion == 103) && b == 1 && layout == QuantizationSFLayout::SWIZZLED
        && m >= 1 && m <= kMxfp8SmallMMaxRows && n > kMinCols && n == padded_n && n % 128 == 0
        && reinterpret_cast<uintptr_t>(input) % 16 == 0 && reinterpret_cast<uintptr_t>(SFOuput) % 16 == 0;
    if (!fits)
    {
        return false;
    }

    int const numVecs = n / CVT_ELTS_PER_THREAD;
    cudaLaunchConfig_t config;
    config.gridDim = dim3((numVecs + kMxfp8SmallMThreads - 1) / kMxfp8SmallMThreads, m);
    config.blockDim = dim3(kMxfp8SmallMThreads);
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = tensorrt_llm::common::getEnvEnablePDL();
    config.numAttrs = 1;
    config.attrs = attrs;
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, quantize_mxfp8_small_m_swizzled<T>, m, n, input,
        reinterpret_cast<uint64_t*>(output), reinterpret_cast<uint4*>(SFOuput)));
    return true;
}

} // namespace

////////////////////////////////////////////////////////////////////////////////////////////////////
// MXFP8 Quantization

// Kill switch for the SM107 quantize_mxfp8_rows path of invokeMxFP8Quantization.
constexpr bool kMxfp8QuantSm107Rows = true;

template <typename T, int SF_VEC_SIZE, int SF_OUTPUT_VEC_SIZE>
void invokeMxFP8Quantization(int b, int m, int n, int padded_n, T const* input, int64_t* output, int32_t* SFOuput,
    QuantizationSFLayout layout, int multiProcessorCount, cudaStream_t stream)
{
    static_assert(SF_VEC_SIZE == 32 || SF_VEC_SIZE == 128, "MXFP8 quantization supports SF vector sizes 32 and 128.");
    static_assert(SF_OUTPUT_VEC_SIZE == 32 || SF_OUTPUT_VEC_SIZE == SF_VEC_SIZE,
        "MXFP8 output SF vector size must be 32 or match the quantization SF vector size.");

    if constexpr (SF_VEC_SIZE == 32 && SF_OUTPUT_VEC_SIZE == 32)
    {
        if (launchMxFP8SmallMSwizzled(b, m, n, padded_n, input, output, SFOuput, layout, stream))
        {
            return;
        }
    }

    if (b == 0 || m == 0 || n == 0)
    {
        return;
    }

    // SM107: one unpadded matrix with swizzled K32 scales runs quantize_mxfp8_rows (same math, one column chunk per
    // thread, 8 rows in flight); bitwise the same output.
    if constexpr (SF_VEC_SIZE == 32 && SF_OUTPUT_VEC_SIZE == 32)
    {
        int const colThreads = n / CVT_ELTS_PER_THREAD;
        if (kMxfp8QuantSm107Rows && tensorrt_llm::common::getSMVersion() == 107 && b == 1 && n == padded_n
            && layout == QuantizationSFLayout::SWIZZLED && n % 128 == 0 && colThreads <= 1024 && colThreads % 32 == 0)
        {
            constexpr int kRows = 8;
            int const ctasPerSm = colThreads > 512 ? 1 : 2;
            dim3 grid(std::min(int(PadUpFn(m, 128) + kRows - 1) / kRows, multiProcessorCount * ctasPerSm));
            cudaLaunchConfig_t config;
            config.gridDim = grid;
            config.blockDim = dim3(colThreads);
            config.dynamicSmemBytes = 0;
            config.stream = stream;
            cudaLaunchAttribute attrs[1];
            attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attrs[0].val.programmaticStreamSerializationAllowed = tensorrt_llm::common::getEnvEnablePDL();
            config.numAttrs = 1;
            config.attrs = attrs;
            TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config, quantize_mxfp8_rows<T, kRows>, m, n, input,
                reinterpret_cast<uint64_t*>(output), reinterpret_cast<uint32_t*>(SFOuput)));
            return;
        }
    }

    // Grid, Block size.
    // Each thread converts 8 values.
    dim3 block(std::min(int(padded_n / CVT_ELTS_PER_THREAD), 512));
    // Get number of blocks per SM (assume we can fully utilize the SM).
    int const numBlocksPerSM = std::max(1u, 2048u / block.x);
    // The number of blocks for m. The m dimension will be padded to 128 for swizzled layout.
    int numBlocksForM = layout == QuantizationSFLayout::SWIZZLED ? PadUpFn(m, 128) : m;
    dim3 grid(std::min(numBlocksForM, multiProcessorCount * numBlocksPerSM));

    // Launch the cvt kernel.
    cudaLaunchConfig_t config;
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = tensorrt_llm::common::getEnvEnablePDL();
    config.numAttrs = 1;
    config.attrs = attrs;
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&config,
        quantize_with_block_size<BlockScaleQuantizationType::FP16_TO_MXFP8, T, SF_VEC_SIZE, true, SF_OUTPUT_VEC_SIZE>,
        b, m, n, padded_n, input, nullptr, reinterpret_cast<uint32_t*>(output), reinterpret_cast<uint32_t*>(SFOuput),
        layout));
}

////////////////////////////////////////////////////////////////////////////////////////////////////

__global__ void block_scale_interleave_kernel(int numBatches, int numRows, int numRowsPadded, int numCols,
    int numColsPadded, uint8_t const* SFIn, uint8_t* SFOutput)
{
    for (int rowIdx = blockIdx.x; rowIdx < numRowsPadded; rowIdx += gridDim.x)
    {
        for (int batchIdx = 0; batchIdx < numBatches; batchIdx++)
        {
            for (int colIdx = threadIdx.x; colIdx < numColsPadded; colIdx += blockDim.x)
            {
                uint8_t sf = 0;
                if (rowIdx < numRows && colIdx < numCols)
                {
                    int64_t inOffset = batchIdx * numRows * numCols + rowIdx * numCols + colIdx;
                    sf = SFIn[inOffset];
                }

                std::optional<int> batchIdxOpt = batchIdx;
                std::optional<int> numRowsOpt = numRows;

                // Without batching, the math in get_sf_out_offset is the same as
                // int const numSfTilesK = (numCols + 4 - 1) / 4;
                // int const tileOffset = ((mi / 128) * numSfTilesK + ki / 4) * 512;
                // int const dstIdx = tileOffset + (mi % 32) * 16 + ((mi % 128) / 32) * 4 + ki % 4;
                auto dstIdx = get_sf_out_offset_128x4(batchIdxOpt, rowIdx, colIdx, numRowsOpt, numCols);
                SFOutput[dstIdx] = sf;
            }
        }
    }
}

__global__ void block_scale_interleave_reverse_kernel(
    int numBatches, int numRows, int numCols, uint8_t const* SFIn, uint8_t* SFOutput)
{
    for (int rowIdx = blockIdx.x; rowIdx < numRows; rowIdx += gridDim.x)
    {
        for (int batchIdx = 0; batchIdx < numBatches; batchIdx++)
        {
            for (int colIdx = threadIdx.x; colIdx < numCols; colIdx += blockDim.x)
            {
                std::optional<int> batchIdxOpt = batchIdx;
                std::optional<int> numRowsOpt = numRows;

                // Get the swizzled input index using the same swizzling pattern
                auto srcIdx = get_sf_out_offset_128x4(batchIdxOpt, rowIdx, colIdx, numRowsOpt, numCols);
                auto sf = SFIn[srcIdx];

                // Output goes to linear layout
                int64_t outOffset = batchIdx * numRows * numCols + rowIdx * numCols + colIdx;
                SFOutput[outOffset] = sf;
            }
        }
    }
}

// This is intended for weight loading, so m and n are large, b <= 256
void invokeBlockScaleInterleave(int b, int m, int m_padded, int n, int n_padded, uint8_t const* SFIn, uint8_t* SFOutput,
    int multiProcessorCount, cudaStream_t stream)
{
    // Each thread reads 1 int8 value
    dim3 block(std::min(n_padded, 1024));
    // Get number of blocks per SM (assume we can fully utilize the SM).
    int const numBlocksPerSM = std::max(1u, 4096u / block.x);
    dim3 grid(std::min(m_padded, multiProcessorCount * numBlocksPerSM));

    block_scale_interleave_kernel<<<grid, block, 0, stream>>>(b, m, m_padded, n, n_padded, SFIn, SFOutput);
}

// This is intended for weight loading, so m and n are large, b <= 256
void invokeBlockScaleInterleaveReverse(
    int b, int m, int n, uint8_t const* SFIn, uint8_t* SFOutput, int multiProcessorCount, cudaStream_t stream)
{
    // Each thread reads 1 int8 value
    dim3 block(std::min(n, 1024));
    // Get number of blocks per SM (assume we can fully utilize the SM).
    int const numBlocksPerSM = std::max(1u, 4096u / block.x);
    dim3 grid(std::min(m, multiProcessorCount * numBlocksPerSM));

    block_scale_interleave_reverse_kernel<<<grid, block, 0, stream>>>(b, m, n, SFIn, SFOutput);
}

template <typename T>
struct VecTypeImpl
{
    using type = T;
};

template <>
struct VecTypeImpl<half>
{
    using type = half2;
};

template <>
struct VecTypeImpl<__nv_bfloat16>
{
    using type = __nv_bfloat162;
};

template <typename T>
using VecType = typename VecTypeImpl<T>::type;

template <typename T>
__device__ float getMaxAbs(float4& vec)
{
    auto absMaxVec = cuda_abs(reinterpret_cast<VecType<T>*>(&vec)[0]);
    for (int i = 1; i < 4; ++i)
    {
        absMaxVec = cuda_max(absMaxVec, cuda_abs(reinterpret_cast<VecType<T>*>(&vec)[i]));
    }
    float absMaxVal;
    if constexpr (sizeof(T) == 4)
    {
        absMaxVal = static_cast<float>(absMaxVec);
    }
    else
    {
        absMaxVal = static_cast<float>(cuda_max(absMaxVec.x, absMaxVec.y));
    }
    tensorrt_llm::common::blockReduceMaxV2<float, 1>(&absMaxVal);
    return absMaxVal;
}

template <typename T>
__global__ void computePerTokenGlobalScaleForFP4QuantizationKernel(
    int b, int m, int n, T const* input, int const* tokensPerBatch, float* globalScale)
{
    static constexpr int ElemsPerVec = 16 / sizeof(T);
    int batchIdx = blockIdx.x;
    int realTokensNum = (tokensPerBatch == nullptr) ? m : tokensPerBatch[batchIdx];
    input += batchIdx * m * n;
    globalScale += batchIdx * m;
    for (int tokenIdx = blockIdx.y; tokenIdx < realTokensNum; tokenIdx += gridDim.y)
    {
        float perTokenMaxAbsVal = 0.f;
        for (int vecIdx = threadIdx.x; vecIdx < n / ElemsPerVec; vecIdx += blockDim.x)
        {
            float4 vec = reinterpret_cast<float4 const*>(input + tokenIdx * n)[vecIdx];
            float maxAbsVal = getMaxAbs<T>(vec);
            perTokenMaxAbsVal = cuda_max(perTokenMaxAbsVal, maxAbsVal);
        }
        float globalScaleVal = 448.f * 6.f / perTokenMaxAbsVal;
        if (threadIdx.x == 0)
        {
            globalScale[tokenIdx] = globalScaleVal;
        }
    }
}

template <typename T>
void computePerTokenGlobalScaleForFP4Quantization(int b, int m, int n, T const* input, int const* tokensPerBatch,
    float* globalScale, int multiProcessorCount, cudaStream_t stream)
{

    static constexpr int ElemsPerVec = 16 / sizeof(T);
    TLLM_CHECK(n % (ElemsPerVec * 32) == 0 and b > 0);
    dim3 block(std::min(n / ElemsPerVec, 1024));
    dim3 grid(b, std::max(1, std::min(m, multiProcessorCount / b)));

    cudaLaunchConfig_t config;
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = tensorrt_llm::common::getEnvEnablePDL();
    config.numAttrs = 1;
    config.attrs = attrs;
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(
        &config, computePerTokenGlobalScaleForFP4QuantizationKernel<T>, b, m, n, input, tokensPerBatch, globalScale));
}

// Instantiate the function.
template void invokeFP4Quantization<half, 16>(int b, int m, int n, half const* input, float const* SFScale,
    int64_t* output, int32_t* SFOuput, bool useUE8M0, QuantizationSFLayout layout, int multiProcessorCount,
    cudaStream_t stream);
template void invokeFP4Quantization<half, 32>(int b, int m, int n, half const* input, float const* SFScale,
    int64_t* output, int32_t* SFOuput, bool useUE8M0, QuantizationSFLayout layout, int multiProcessorCount,
    cudaStream_t stream);
template void invokeMxFP8Quantization<half, 32, 32>(int b, int m, int n, int padded_n, half const* input,
    int64_t* output, int32_t* SFOuput, QuantizationSFLayout layout, int multiProcessorCount, cudaStream_t stream);
template void computePerTokenGlobalScaleForFP4Quantization<half>(int b, int m, int n, half const* input,
    int const* tokensPerBatch, float* globalScale, int multiProcessorCount, cudaStream_t stream);
#ifdef ENABLE_BF16
template void invokeFP4Quantization<__nv_bfloat16, 16>(int b, int m, int n, __nv_bfloat16 const* input,
    float const* SFScale, int64_t* output, int32_t* SFOuput, bool useUE8M0, QuantizationSFLayout layout,
    int multiProcessorCount, cudaStream_t stream);
template void invokeFP4Quantization<__nv_bfloat16, 32>(int b, int m, int n, __nv_bfloat16 const* input,
    float const* SFScale, int64_t* output, int32_t* SFOuput, bool useUE8M0, QuantizationSFLayout layout,
    int multiProcessorCount, cudaStream_t stream);
template void invokeMxFP8Quantization<__nv_bfloat16, 32, 32>(int b, int m, int n, int padded_n,
    __nv_bfloat16 const* input, int64_t* output, int32_t* SFOuput, QuantizationSFLayout layout, int multiProcessorCount,
    cudaStream_t stream);
template void invokeMxFP8Quantization<__nv_bfloat16, 128, 32>(int b, int m, int n, int padded_n,
    __nv_bfloat16 const* input, int64_t* output, int32_t* SFOuput, QuantizationSFLayout layout, int multiProcessorCount,
    cudaStream_t stream);
template void computePerTokenGlobalScaleForFP4Quantization<__nv_bfloat16>(int b, int m, int n,
    __nv_bfloat16 const* input, int const* tokensPerBatch, float* globalScale, int multiProcessorCount,
    cudaStream_t stream);
#endif

#ifdef ENABLE_FP8
template void invokeFP4Quantization<__nv_fp8_e4m3, 16>(int b, int m, int n, __nv_fp8_e4m3 const* input,
    float const* SFScale, int64_t* output, int32_t* SFOuput, bool useUE8M0, QuantizationSFLayout layout,
    int multiProcessorCount, cudaStream_t stream);
template void invokeFP4Quantization<__nv_fp8_e4m3, 32>(int b, int m, int n, __nv_fp8_e4m3 const* input,
    float const* SFScale, int64_t* output, int32_t* SFOuput, bool useUE8M0, QuantizationSFLayout layout,
    int multiProcessorCount, cudaStream_t stream);
#endif

__global__ void unpackInt4PackedTensorToInt8Kernel(int8_t* output, int8_t const* input, int64_t numPacked)
{
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < numPacked;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        int8_t const packed = input[idx];
        // The double shift sign-extends the low nibble; the high nibble uses an arithmetic shift.
        int8_t const elt0 = static_cast<int8_t>(packed << 4) >> 4;
        int8_t const elt1 = static_cast<int8_t>(packed >> 4);
        output[2 * idx] = elt0;
        output[2 * idx + 1] = elt1;
    }
}

__global__ void mxfp4DequantizeUnswizzledKernel(float* output, uint8_t const* weight, uint8_t const* scale,
    int64_t numPacked, int64_t k, int64_t scaleStride, int64_t groupSize)
{
    // Keep the LUT identical to the CPU reference implementation in weightOnlyQuantOp.cpp.
    float const fp4Lut[16]
        = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, 0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    auto const* scaleE8m0 = reinterpret_cast<__nv_fp8_e8m0 const*>(scale);

    for (int64_t packedIdx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; packedIdx < numPacked;
         packedIdx += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        uint8_t const packed = weight[packedIdx];
        uint8_t const low = packed & 0xF;
        uint8_t const high = (packed & 0xF0) >> 4;

        int64_t const scaleNIdx = packedIdx / (k / 2);
        int64_t const scaleKIdx = ((packedIdx * 2) % k) / groupSize;
        // static_cast<float>(__nv_fp8_e8m0) decodes the e8m0 scale, matching the CPU reference exactly.
        float const scaleValue = static_cast<float>(scaleE8m0[scaleNIdx * scaleStride + scaleKIdx]);

        output[2 * packedIdx] = fp4Lut[low] * scaleValue;
        output[2 * packedIdx + 1] = fp4Lut[high] * scaleValue;
    }
}

void invokeUnpackInt4PackedTensorToInt8(int8_t* output, int8_t const* input, int64_t numPacked, cudaStream_t stream)
{
    if (numPacked <= 0)
    {
        return;
    }
    constexpr int block = 256;
    int64_t const numBlocks = (numPacked + block - 1) / block;
    dim3 const grid(static_cast<unsigned int>(std::min<int64_t>(numBlocks, 65535)));
    unpackInt4PackedTensorToInt8Kernel<<<grid, block, 0, stream>>>(output, input, numPacked);
}

void invokeMxfp4DequantizeUnswizzled(float* output, uint8_t const* weight, uint8_t const* scale, int64_t numPacked,
    int64_t k, int64_t scaleStride, int64_t groupSize, cudaStream_t stream)
{
    if (numPacked <= 0)
    {
        return;
    }
    constexpr int block = 256;
    int64_t const numBlocks = (numPacked + block - 1) / block;
    dim3 const grid(static_cast<unsigned int>(std::min<int64_t>(numBlocks, 65535)));
    mxfp4DequantizeUnswizzledKernel<<<grid, block, 0, stream>>>(
        output, weight, scale, numPacked, k, scaleStride, groupSize);
}

} // namespace kernels

TRTLLM_NAMESPACE_END
