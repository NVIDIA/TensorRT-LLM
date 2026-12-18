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
#include "KernelParamsDecl.h"
#include <trtllm/gen/DtypeDecl.h>

#ifdef TLLM_ENABLE_CUDA
#include <cutlass/cutlass.h>
#include <cutlass/half.h>
#include <cute/tensor.hpp>
#else
// Fake Cutlass data types for compilation (on Mac).
namespace cutlass {
struct float_e4m3_t {};
struct half_t {};
struct bfloat16_t {};
} // namespace cutlass
#endif

namespace fmha {

////////////////////////////////////////////////////////////////////////////////////////////////////

namespace tg = trtllm::gen;

////////////////////////////////////////////////////////////////////////////////////////////////////

namespace KernelParamsSetup {
#ifdef TLLM_ENABLE_CUDA
static CUtensorMap buildNdTmaDescriptor(tg::Dtype dtypeElt,
                                        const std::vector<uint64_t>& shapes,
                                        const std::vector<uint64_t>& strides,
                                        const std::vector<uint32_t>& tileShapes,
                                        void* gmemAddr,
                                        bool swizzled = true,
                                        bool unpack4b = false) {
  CUtensorMap desc{};
  // The data type.
  CUtensorMapDataType tmaDataFormat{CU_TENSOR_MAP_DATA_TYPE_FLOAT32};
  if (dtypeElt == tg::Dtype::E2m1) {
    tmaDataFormat =
      unpack4b ? CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B : CU_TENSOR_MAP_DATA_TYPE_UINT8;
  } else if (dtypeElt == tg::Dtype::E4m3 || dtypeElt == tg::Dtype::Int8) {
    tmaDataFormat = CU_TENSOR_MAP_DATA_TYPE_UINT8;
  } else if (dtypeElt == tg::Dtype::Fp16) {
    tmaDataFormat = CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
  } else if (dtypeElt == tg::Dtype::Bfloat16) {
    tmaDataFormat = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  } else {
    std::cerr << "Unexpected dtype " << static_cast<int32_t>(dtypeElt) << std::endl;
    assert(false);
  }

  // The swizzle type.
  CUtensorMapSwizzle swizzleType{CU_TENSOR_MAP_SWIZZLE_NONE};
  int32_t numBytesInLeadingDim = tileShapes[0] * tg::dtypeGetNumBits(dtypeElt) / 8 /*bits*/;
  if (!swizzled) {
    swizzleType = CU_TENSOR_MAP_SWIZZLE_NONE;
  } else if (tmaDataFormat == CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B) {
    swizzleType = CU_TENSOR_MAP_SWIZZLE_128B;
  } else if ((numBytesInLeadingDim % 128) == 0) {
    swizzleType = CU_TENSOR_MAP_SWIZZLE_128B;
  } else if ((numBytesInLeadingDim % 64) == 0) {
    swizzleType = CU_TENSOR_MAP_SWIZZLE_64B;
  } else if ((numBytesInLeadingDim % 32) == 0) {
    swizzleType = CU_TENSOR_MAP_SWIZZLE_32B;
  } else {
    std::cerr << "Unexpected numBytesInLeadingDim " << numBytesInLeadingDim << std::endl;
    assert(false);
  }

  // Check gmem address must be 16B-aligned
  assert((reinterpret_cast<uint64_t>(gmemAddr) & 0b1111) == 0);

  // Check shape must be in range [1, 2^32]
  int32_t dim = shapes.size();
  // Max five dimension and min 2 dimension.
  assert((dim <= 5) && (dim >= 2));
  // Check shape range.
  for (int32_t ii = 0; ii < dim; ++ii) {
    assert(shapes[ii] >= (uint64_t(1)));       // Size must be min 1
    assert(shapes[ii] <= (uint64_t(1) << 32)); // Size must be max 2^32
  }

  // TMA descriptor does not store the zeroth stride and assumes it is 1.
  assert(static_cast<int32_t>(strides.size()) == dim);
  assert(strides[0] == 1);

  // Build strides in bytes.
  // cuTensorMapEncodeTiled ignores the stride of the first dimention (implicitly 1).
  std::vector<uint64_t> stridesInBytes(dim - 1);
  for (int32_t ii = 0; ii < dim - 1; ++ii) {
    stridesInBytes[ii] = strides[ii + 1] * std::max(tg::dtypeGetNumBits(dtypeElt), 8) / 8;
  }

  // Set tile strides to 0;
  std::vector<uint32_t> tileStrides(dim, 1);

  // Build the descriptor.
  CUresult result = cuTensorMapEncodeTiled(&desc,
                                           tmaDataFormat,
                                           /*tensorRank=*/dim,
                                           /*globalAddress=*/gmemAddr,
                                           /*globalDim=*/shapes.data(),
                                           /*globalStrides=*/stridesInBytes.data(),
                                           /*boxDim=*/tileShapes.data(),
                                           /*elementStrides=*/tileStrides.data(),
                                           /*interleave=*/CU_TENSOR_MAP_INTERLEAVE_NONE,
                                           /*swizzle=*/swizzleType,
                                           /*l2Promotion=*/CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                           /*oobFill=*/CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

  if (result != CUDA_SUCCESS) {
    // Get the error string.
    const char* errStr = nullptr;
    cuGetErrorString(result, &errStr);
    std::cerr << "Error: Failed to initialize the TMA descriptor " << errStr << std::endl;
    std::cerr << "tmaFormat: " << static_cast<int>(tmaDataFormat) << " dim: " << dim
              << " gmem: " << gmemAddr << std::endl;
    std::cerr << "Shape: " << shapes[0] << " " << shapes[1] << " " << shapes[2] << " " << shapes[3]
              << std::endl;
    std::cerr << "Stride: " << stridesInBytes[0] << " " << stridesInBytes[1] << " "
              << stridesInBytes[2] << std::endl;
    std::cerr << "tileShapes: " << tileShapes[0] << " " << tileShapes[1] << " " << tileShapes[2]
              << " " << tileShapes[3] << std::endl;
    std::cerr << "tileStrides: " << tileStrides[0] << " " << tileStrides[1] << " " << tileStrides[2]
              << " " << tileStrides[3] << std::endl;
    std::cerr << "swizzleType: " << int(swizzleType) << std::endl;
    assert(false);
  }

  return desc;
}

// Create the TMA shape/stride for Q.
template <class FmhaOptions, class KernelTraits_>
static auto makeTmaShapeStrideQ(FmhaOptions const& options, KernelTraits_ const& kernelTraits) {

  //
  // The Q has shape of [numTokens * numHeadsQPerKv, numHeadsKv * 1, headDim]
  // when grouping headsQ, otherwise it would be [numTokens, numHeadsQPerKv * numHeadsKv,
  // headDim].

  // The headDim for Q and K.
  int headDimQk{options.mHeadDimQk};
  // The headDim for V.
  int headDimV{options.mHeadDimV};

  // The number of grouped heads for the A matrix of MMA.
  int32_t numGroupedHeads{1};
  if (options.mGroupsHeadsQ) {
    numGroupedHeads = std::min(options.mTileSizeQ, options.mNumHeadsQPerKv);
  }

  // The number of heads.
  int32_t numHeads{options.mNumHeadsQ};
  if (options.mGroupsHeadsQ) {
    numHeads /= numGroupedHeads;
  }
  // Make sure the math works.
  assert(numHeads * numGroupedHeads == options.mNumHeadsQ && "internal error");

  // The number of tokens.
  int32_t numTokens{options.mSumOfSeqLensQ};

  // This maps to flattened TMA shape for Q: (headDim, numTokens, numHeads).
  auto shape = std::vector<uint64_t>{static_cast<uint64_t>(headDimQk),
                                     static_cast<uint64_t>(numGroupedHeads),
                                     static_cast<uint64_t>(numHeads),
                                     static_cast<uint64_t>(numTokens)};

  // The hidden dimension when the tensor contains only Q (i.e. not QKV packed).
  int32_t const hiddenDimQ{options.mNumHeadsQ * headDimQk};

  // The hidden dimension when the Q, K and V tensors are packed.
  int32_t hiddenDimQkv{hiddenDimQ};
  if (isPackedQkv(options.mQkvLayout)) {
    assert(!options.mGroupsHeadsQ && "internal error");
    hiddenDimQkv += options.mNumHeadsKv * (headDimQk + headDimV);
  }

  // The stride between grouped heads.
  int32_t strideGroupedHeads{headDimQk};
  // The stride between heads.
  int32_t strideHeads{numGroupedHeads * strideGroupedHeads};
  // The stride between tokens.
  int32_t strideTokens{hiddenDimQkv};

  // Assemble the stride (1, strideTokens, strideHeads).
  // Swap the first two dimension as mentioned before.
  auto stride = std::vector<uint64_t>{1,
                                      static_cast<uint64_t>(strideGroupedHeads),
                                      static_cast<uint64_t>(strideHeads),
                                      static_cast<uint64_t>(strideTokens)};

  // The tile shape for TMA.
  auto tileShapes =
    std::vector<uint32_t>{static_cast<uint32_t>(kernelTraits.mNumEltsInClampedHeadDimQ),
                          1,
                          1,
                          static_cast<uint32_t>(options.mTileSizeQ)};
  // The tileSizePerCtaQ.
  int32_t tileSizePerCtaQ{options.mTileSizeQ * options.mNumInstsQ};
  // The number of tokensQ per CTA.
  int32_t numTokensPerCtaQ{tileSizePerCtaQ};
  // The number of tokensQ loaded by one Q tile instance.
  int32_t numTokensPerTileQ{options.mTileSizeQ};
  // Re-compute the number of tokensQ per CTA if groupsHeadsQ is enabled.
  if (options.mGroupsHeadsQ) {
    if (options.mGroupsTokensHeadsQ) {
      // Currently, it requires each CTA to process complete headsQ (i.e. numGroupedHeads) at a
      // time, so it allows paddings in the end. Removing paddings needs re-organizing the Q
      // tensor to [numTokensQ, numGroupedHeads, numHeads, headDimQ] and we might want to revisit
      // this in the future.
      numTokensPerCtaQ = static_cast<int32_t>(numTokensPerCtaQ / numGroupedHeads);
      numTokensPerTileQ = static_cast<int32_t>(numTokensPerTileQ / numGroupedHeads);
    } else {
      // Single-token-per-CTA kernels (SwapsMmaAb generation): the generated kernel expects a
      // one-token TMA box per Q tile instance (see getNumTokensPerTileQ), so both counts reset
      // to 1 here.
      numGroupedHeads = tileSizePerCtaQ;
      numTokensPerCtaQ = 1;
      numTokensPerTileQ = 1;
    }
    tileShapes =
      std::vector<uint32_t>{static_cast<uint32_t>(kernelTraits.mNumEltsInClampedHeadDimQ),
                            static_cast<uint32_t>(numGroupedHeads),
                            1,
                            static_cast<uint32_t>(numTokensPerTileQ)};
  }

  return std::make_tuple(shape, stride, tileShapes, numTokensPerCtaQ);
}

// Create the TMA shape/stride for O.
template <class FmhaOptions> static auto makeTmaShapeStrideO(FmhaOptions const& options) {

  // The TmaO (i.e. mFuseEpilogueIntoCorr = true) should not be used when mGroupsHeadsQ is true.
  assert((!options.mGroupsHeadsQ || options.mFuseEpilogueIntoCorr) &&
         "GroupsHeadsQ is not supported");

  // The number of tokens.
  int32_t numTokens{options.mMaxSeqLenQ};
  if (options.mSupportsVarSeqLens) {
    numTokens = options.mSumOfSeqLensQ;
  }

  // The batch dimension.
  int32_t batchSize{options.mBatchSize};
  if (options.mSupportsVarSeqLens) {
    batchSize = 1;
  }

  // The shape for O is [batchSize/1, numTokens, numHeads, 1] (fastest-moving dim on the right).
  auto shape = std::vector<uint64_t>{static_cast<uint64_t>(options.mHeadDimV),
                                     static_cast<uint64_t>(options.mNumHeadsQ),
                                     static_cast<uint64_t>(numTokens),
                                     static_cast<uint64_t>(batchSize)};

  // The strides.
  std::vector<uint64_t> strides(4, uint64_t{0});
  // The inner-most stride must be 1.
  strides[0] = 1;
  // The stride between heads.
  strides[1] = strides[0] * options.mHeadDimV;
  // The stride between tokens.
  strides[2] = strides[1] * options.mNumHeadsQ;
  // The stride between sequences.
  strides[3] = options.mSupportsVarSeqLens ? uint64_t{0} : strides[2] * options.mMaxSeqLenQ;

  return std::make_tuple(shape, strides);
}

// Create the shape for K and V.
template <class FmhaOptions>
static auto makeShapeKv(FmhaOptions const& options, KernelParams const& params) {

  // The number of keys/vals. WARNING: The if/else-if are sorted by priority.
  int32_t numKeysVals{options.mMaxSeqLenKv};
  if (isPagedKv(options.mQkvLayout)) {
    numKeysVals = options.mNumTokensPerPage;
  } else if (isContiguousKv(options.mQkvLayout)) {
    numKeysVals = options.mMaxSeqLenKv;
  } else if (options.mSupportsVarSeqLens) {
    numKeysVals = options.mSumOfSeqLensKv;
  }

  // The number of heads per K/V head (packed in the sequence length for mGroupsHeadsQ).
  int32_t numHeadsKv{options.mNumHeadsKv};

  // The batch dimension. WARNING: The if/else-if are sorted by priority.
  int32_t batchSize{options.mBatchSize};
  if (isPagedKv(options.mQkvLayout)) {
    batchSize = params.mNumPagesInMemPool;
  } else if (isContiguousKv(options.mQkvLayout)) {
    batchSize = options.mBatchSize;
  } else if (options.mSupportsVarSeqLens) {
    batchSize = 1;
  }

  // Return the number of keys and batch.
  return std::make_tuple(numKeysVals, numHeadsKv, batchSize);
}

// Compute the strides for K and V.
template <class FmhaOptions>
static auto makeStrideKv(FmhaOptions const& options, bool isK, int32_t vTokenStrideElements = 0) {

  // The headDim for Q and K.
  int headDimQk{options.mHeadDimQk};
  // The headDim for V.
  int headDimV{options.mHeadDimV};
  // The maximumal head size in bytes for K and V.
  int32_t const headSizeBytesK = headDimQk * tg::dtypeGetNumBits(options.mDtypeK) / 8;
  int32_t const headSizeBytesV = headDimV * tg::dtypeGetNumBits(options.mDtypeV) / 8;
  int32_t const maxHeadSizeBytesKv = std::max(headSizeBytesK, headSizeBytesV);
  // The standalone runner stores K and V in one synthetic pool with equal byte-width slots. Thus
  // an H128 E2m1 V row is padded to 256 logical FP4 elements when paired with H128 E4m3 K. Runtime
  // integrations with separate K/V tensors build descriptors from each tensor's actual strides, so
  // their V cache remains compact while K and V share only the logical page indices.
  // The padded head size expressed as element count in dtypeK and dtypeV.
  int32_t const paddedHeadDimK = maxHeadSizeBytesKv * 8 / tg::dtypeGetNumBits(options.mDtypeK);
  int32_t const paddedHeadDimV = maxHeadSizeBytesKv * 8 / tg::dtypeGetNumBits(options.mDtypeV);
  int32_t const paddedHeadDimKv = isK ? paddedHeadDimK : paddedHeadDimV;
  // The hidden dimension for the K or V tensor currently described.
  int32_t const hiddenDimKv{options.mNumHeadsKv * paddedHeadDimKv};

  // The hidden dimension when Q, K and V are packed together.
  int32_t const hiddenDimQkv{(options.mNumHeadsQ + options.mNumHeadsKv) * headDimQk +
                             options.mNumHeadsKv * headDimV};

  int32_t strideKeysVals{};
  int32_t strideHeads{};
  int32_t strideBatch{};

  if (options.mIsTrtllmLayout && isPagedKv(options.mQkvLayout) &&
      options.mUsesSharedPagedKvIdx && isFp8KNvFp4V(options)) {
    // Each shared page contains dense HND planes [K | packed V | V scales].
    // makeTmaShapeStrideKv converts the V strides from FP4 elements to bytes.
    int32_t const rows = options.mNumTokensPerPage * options.mNumHeadsKv;
    int32_t const pageBytes = rows * (headDimQk + headDimV / 2 + headDimV / 16);
    int32_t const dim = isK ? headDimQk : headDimV;
    return std::make_tuple(dim, options.mNumTokensPerPage * dim, pageBytes * (isK ? 1 : 2));
  }

  if (options.mIsTrtllmLayout) {
    // TRT-LLM KV cache layout: K/V token strides differ; context MLA uses non-contiguous V layout.
    int32_t const hiddenDimK{options.mNumHeadsKv * headDimQk};
    int32_t const hiddenDimV{options.mNumHeadsKv * headDimV};

    strideKeysVals = isK ? hiddenDimK : hiddenDimV;
    if (isPagedKv(options.mQkvLayout)) {
      strideKeysVals = paddedHeadDimKv;
    } else if (isPackedQkv(options.mQkvLayout)) {
      strideKeysVals = hiddenDimQkv;
    } else if (isContiguousKv(options.mQkvLayout)) {
      strideKeysVals = paddedHeadDimKv;
    } else if (isSeparateQkv(options.mQkvLayout) && !isK) {
      if (vTokenStrideElements > 0) {
        strideKeysVals = vTokenStrideElements;
      } else if (options.mHeadDimQk != options.mHeadDimV && options.mDtypeKv != tg::Dtype::E4m3) {
        // Callers without an explicit stride can use the packed MLA layout.
        strideKeysVals = options.mNumHeadsKv * (options.mHeadDimQk - 64 + options.mHeadDimV);
      }
    }

    strideHeads = isK ? headDimQk : headDimV;
    if (isPagedKv(options.mQkvLayout)) {
      strideHeads = options.mNumTokensPerPage * paddedHeadDimKv;
    } else if (isContiguousKv(options.mQkvLayout)) {
      strideHeads = options.mMaxSeqLenKv * paddedHeadDimKv;
    }

    strideBatch = options.mMaxSeqLenKv * hiddenDimKv;
    if (isPagedKv(options.mQkvLayout)) {
      strideBatch = options.mNumTokensPerPage * hiddenDimKv;
    } else if (isContiguousKv(options.mQkvLayout)) {
      strideBatch = 2 * options.mMaxSeqLenKv * hiddenDimKv;
    } else if (options.mSupportsVarSeqLens) {
      strideBatch = 0;
    } else if (isPackedQkv(options.mQkvLayout)) {
      strideBatch = options.mMaxSeqLenKv * hiddenDimQkv;
    }
  } else {
    // Default (trtllm-gen internal test): HeadDim * dtype is padded to maxHeadSizeBytesKv.
    strideKeysVals = hiddenDimKv;
    if (isPagedKv(options.mQkvLayout)) {
      strideKeysVals = paddedHeadDimKv;
    } else if (isPackedQkv(options.mQkvLayout)) {
      strideKeysVals = hiddenDimQkv;
    } else if (isContiguousKv(options.mQkvLayout)) {
      strideKeysVals = paddedHeadDimKv;
    }

    strideHeads = isK ? headDimQk : headDimV;
    if (isPagedKv(options.mQkvLayout)) {
      strideHeads = options.mNumTokensPerPage * paddedHeadDimKv;
    } else if (isContiguousKv(options.mQkvLayout)) {
      strideHeads = options.mMaxSeqLenKv * paddedHeadDimKv;
    } else if (isSeparateQkv(options.mQkvLayout)) {
      strideHeads = paddedHeadDimKv;
    }

    strideBatch = options.mMaxSeqLenKv * hiddenDimKv;
    if (isPagedKv(options.mQkvLayout)) {
      strideBatch = options.mNumTokensPerPage * hiddenDimKv;
    } else if (isContiguousKv(options.mQkvLayout)) {
      strideBatch = 2 * options.mMaxSeqLenKv * hiddenDimKv;
    } else if (options.mSupportsVarSeqLens) {
      strideBatch = 0;
    } else if (isPackedQkv(options.mQkvLayout)) {
      strideBatch = options.mMaxSeqLenKv * hiddenDimQkv;
    }
  }

  return std::make_tuple(strideKeysVals, strideHeads, strideBatch);
}

// Create the TMA shape/stride for K.
template <class FmhaOptions>
static auto makeTmaShapeStrideKv(FmhaOptions const& options,
                                 KernelParams const& params,
                                 bool isK,
                                 bool storeTransformedKvInTmem,
                                 int reshapeFactor,
                                 int32_t vTokenStrideElements = 0) {
  // The shape elements.
  auto [numKeys, numHeadsQPerKv, batchSize] = makeShapeKv(options, params);
  // The stride elements.
  auto [strideKeys, strideHeads, strideBatch] =
    makeStrideKv(options, isK, vTokenStrideElements);

  // The TMA layout is 4D:
  // Shape:  (headDim, numKeys, numHeadsKv, batchSize)
  // Stride: (1, strideKeys, strideHeads, strideBatch)
  //
  // We reshape by a factor r so the headDim is 128B+, reducing the number of TMA read requests:
  // Shape:  (headDim * r, numKeys / r, numHeadsKv, batchSize)
  // Stride: (1, strideKeys * r, strideHeads, strideBatch)

  // For K the headDim may include extra RoPE coefficients.
  auto headDim = isK ? options.mHeadDimQk : options.mHeadDimV;
  // Note that for FP4 KV input, elements are stored as uint8_t, each packs 2 FP4 elements.
  // The column index and strides needs to divide by 2.
  auto const dtypeKv = isK ? options.mDtypeK : options.mDtypeV;
  auto const colIdxDivisor = dtypeKv == tg::Dtype::E2m1 ? 2 : 1;
  // When mStoreTransformedKvInTmem is true, the dimensions reflect FP4 element dimensions, thus
  // no need to divide.
  auto shape = std::vector<uint64_t>{
    static_cast<uint64_t>((storeTransformedKvInTmem ? headDim : headDim / colIdxDivisor) *
                          reshapeFactor),
    static_cast<uint64_t>(numKeys / reshapeFactor),
    static_cast<uint64_t>(options.mNumHeadsKv),
    static_cast<uint64_t>(batchSize)};
  auto stride =
    std::vector<uint64_t>{1,
                          static_cast<uint64_t>(strideKeys / colIdxDivisor * reshapeFactor),
                          static_cast<uint64_t>(strideHeads / colIdxDivisor),
                          static_cast<uint64_t>(strideBatch / colIdxDivisor)};

  return std::make_tuple(shape, stride);
}

// Check whether reshaping the K/V TMA box can merge consecutive token rows without changing which
// elements are loaded. This requires the token stride, in descriptor element units, to be exactly
// one descriptor head row. NHD paged-cache views fail this check because the next contiguous row is
// the next head at the same token, not the next token for the same head.
template <class FmhaOptions>
static bool canUseTmaKvReshape(FmhaOptions const& options,
                              bool isK,
                              int32_t vTokenStrideElements = 0) {
  int32_t const strideKeys =
    std::get<0>(makeStrideKv(options, isK, vTokenStrideElements));
  // For K the headDim may include extra RoPE coefficients.
  int32_t const headDim = isK ? options.mHeadDimQk : options.mHeadDimV;
  // Note that for FP4 KV input, elements are stored as uint8_t, each packs 2 FP4 elements.
  auto const dtypeKv = isK ? options.mDtypeK : options.mDtypeV;
  int32_t const colIdxDivisor = dtypeKv == tg::Dtype::E2m1 ? 2 : 1;
  int32_t const physicalHeadDim = headDim / colIdxDivisor;
  return strideKeys / colIdxDivisor == physicalHeadDim;
}

// Create the TMA shape/stride for KV scaling factors.
template <class FmhaOptions, class KernelTraits_>
static auto makeTmaShapeStrideKvSf(FmhaOptions const& options,
                                   KernelTraits_ const& kernelTraits,
                                   KernelParams const& params,
                                   bool isK,
                                   int reshapeFactor) {
  // The shape elements.
  auto [numKeys, numHeadsQPerKv, batchSize] = makeShapeKv(options, params);
  // The stride elements.
  auto [strideKeys, strideHeads, strideBatch] = makeStrideKv(options, isK);

  // The number of elements per SF.
  int32_t NumEltsPerSf = kernelTraits.mNumEltsPerSf;

  // The KV shape is:    (headDim, numKeys, numHeadsKv, batchSize)
  // The KV SF shape is: (headDim / NumEltsPerSf, numKeys, numHeadsKv, batchSize).
  // Considering the TMA requires box width to be multiple of 16B, and ideally >= 128B, we reshape
  // with a factor into: (headDim / NumEltsPerSf * r, numKeys / r, numHeadsKv, batchSize)

  // Note that it only works for pagedKv layout.
  assert(isPagedKv(options.mQkvLayout));

  // For K the headDim may include extra RoPE coefficients.
  auto headDim = isK ? options.mHeadDimQk : options.mHeadDimV;

  auto shape = std::vector<uint64_t>{static_cast<uint64_t>(headDim / NumEltsPerSf * reshapeFactor),
                                     static_cast<uint64_t>(numKeys / reshapeFactor),
                                     static_cast<uint64_t>(options.mNumHeadsKv),
                                     static_cast<uint64_t>(batchSize)};
  // A packed V scale plane advances by the full page, not by one scale per
  // sixteen elements of the enclosing K + V + scales allocation.
  bool const packedV = !isK && options.mIsTrtllmLayout && options.mUsesSharedPagedKvIdx &&
                       isFp8KNvFp4V(options);
  auto stride = std::vector<uint64_t>{1,
                                      static_cast<uint64_t>(headDim / NumEltsPerSf * reshapeFactor),
                                      static_cast<uint64_t>(strideHeads / NumEltsPerSf),
                                      static_cast<uint64_t>(strideBatch / (packedV ? 2 : NumEltsPerSf))};

  return std::make_tuple(shape, stride);
}

// Build the TMA descriptor for K or V block scaling factors.
template <class FmhaOptions, class KernelTraits_>
static CUtensorMap buildTmaDescriptorKvSf(FmhaOptions const& options,
                                          KernelTraits_ const& kernelTraits,
                                          KernelParams const& params,
                                          bool isK,
                                          void const* sfBasePtr) {
  auto [shapeSf, strideSf] =
    makeTmaShapeStrideKvSf(options, kernelTraits, params, isK, kernelTraits.mReshapeFactorKvSf);

  // The tile shape has one SF per NumEltsPerSf K/V elements in the head dimension.
  std::vector<uint32_t> tileShapeSf(shapeSf.size(), 1);
  int32_t const headDim = isK ? options.mHeadDimQk : options.mHeadDimV;
  tileShapeSf[0] = headDim / kernelTraits.mNumEltsPerSf * kernelTraits.mReshapeFactorKvSf;
  // The token dimension is reduced by the same reshape factor used by the descriptor shape.
  tileShapeSf[1] = kernelTraits.mNumKeysPerTile / kernelTraits.mReshapeFactorKvSf;

  return buildNdTmaDescriptor(tg::Dtype::E4m3,
                              shapeSf,
                              strideSf,
                              tileShapeSf,
                              const_cast<void*>(sfBasePtr),
                              /*swizzled=*/false);
}

// Update the kernel parameters.
template <class FmhaOptions_>
static KernelParams updateKernelParams(FmhaOptions_ const& options,
                                       KernelParams const& params,
                                       void const* qBasePtr,
                                       void const* kBasePtr,
                                       void const* vBasePtr,
                                       void* oBasePtr,
                                       void const* kSfBasePtr,
                                       void const* vSfBasePtr,
                                       void const* slidingWindowKvPoolBasePtr = nullptr) {
  return setKernelParams(options,
                         params.logicalGridDimX,
                         params.logicalGridDimY,
                         params.logicalGridDimZ,
                         params.ptrCumSeqLensQ,
                         params.ptrCumSeqLensKv,
                         params.ptrSeqLensKv,
                         qBasePtr,
                         kBasePtr,
                         vBasePtr,
                         kSfBasePtr,
                         vSfBasePtr,
                         slidingWindowKvPoolBasePtr,
                         params.ptrPageIdxKv,
                         params.ptrOutputScale,
                         params.ptrDsv4InvRopeCosSinCache,
                         params.ptrDsv4OScale,
                         params.ptrScaleSoftmaxLog2,
                         params.ptrScaleSfKv,
                         params.ptrScaleSfO,
                         params.ptrCustomMask,
                         params.ptrCustomMaskOffsets,
                         params.ptrFirstSparseMaskOffsetsKv,
                         params.ptrSparseMlaTopKLens,
                         params.ptrVariableWindowTokenStarts,
                         params.ptrVariableWindowTokenEnds,
                         params.ptrSageAttnSfsQ,
                         params.ptrSageAttnSfsK,
                         params.ptrSageAttnSfsP,
                         params.ptrSageAttnSfsV,
                         params.ptrAttentionSinks,
                         oBasePtr,
                         params.ptrSfO,
                         params.ptrMultiCtasKvCounter,
                         params.ptrPartialO,
                         params.ptrPartialStats,
                         params.ptrSkipSoftmaxStats,
                         params.ptrSoftmaxStats,
                         params.ptrDebugO,
#ifdef TLLM_RUBIN_FEATURES
#ifdef TLLM_TEST
                         params.ptrInvalidate,
#endif // TLLM_TEST
#endif // TLLM_RUBIN_FEATURES
                         params.mScaleSoftmaxLog2,
                         params.mInflateMax,
                         params.mSkipCorrThreshold,
                         params.mScaleSfKv,
                         params.mScaleSfO,
                         params.mStartTokenIdxSfO,
                         params.mUseBlockSparseAttention,
                         params.mUsesSharedPagedKvIdx);
}

// Setup the kernel parameters.
template <class FmhaOptions_>
static KernelParams setKernelParams(FmhaOptions_ const& options,
                                    int32_t logicalGridDimX,
                                    int32_t logicalGridDimY,
                                    int32_t logicalGridDimZ,
                                    int const* cumSeqLensQPtrD,
                                    int const* cumSeqLensKvPtrD,
                                    int const* seqLensKvPtrD,
                                    void const* qBasePtr,
                                    void const* kBasePtr,
                                    void const* vBasePtr,
                                    void const* kSfBasePtr,
                                    void const* vSfBasePtr,
                                    void const* slidingWindowKvPoolBasePtr,
                                    int const* kvPageIdxD,
                                    float const* outputScaleD,
                                    float const* dsv4InvRopeCosSinCacheD,
                                    float* dsv4OScaleD,
                                    float const* scaleSoftmaxLog2D,
                                    float const* kvSfScaleD,
                                    float const* oSfScaleD,
                                    uint32_t const* customMaskPtrD,
                                    int64_t const* customMaskOffsetsPtrD,
                                    int32_t const* firstSparseMaskOffsetsKvPtrD,
                                    int32_t const* sparseMlaTopKLensPtrD,
                                    int32_t const* variableWindowTokenStartsD,
                                    int32_t const* variableWindowTokenEndsD,
                                    float const* ptrSageAttnSfsQ,
                                    float const* ptrSageAttnSfsK,
                                    float const* ptrSageAttnSfsP,
                                    float const* ptrSageAttnSfsV,
                                    float const* ptrAttentionSinks,
                                    void* oPtrD,
                                    void* oSfPtrD,
                                    int* multiCtasKvCounterPtrD,
                                    void* partialOPtrD,
                                    float2* partialStatsPtrD,
                                    int* skipSoftmaxStatsPtrD,
                                    float2* softmaxStatsD,
                                    void* oDebugPtrD,
#ifdef TLLM_RUBIN_FEATURES
#ifdef TLLM_TEST
                                    void* ptrInvalidate,
#endif // TLLM_TEST
#endif // TLLM_RUBIN_FEATURES
                                    float softmaxScale,
                                    float inflateMax,
                                    float skipCorrThreshold,
                                    float kvSfScale,
                                    float oSfScale,
                                    int32_t startTokenIdxSfO,
                                    bool useBlockSparseAttention,
                                    bool usesSharedPagedKvIdx,
                                    int32_t vTokenStrideElements = 0) {

  // Create the return struct.
  KernelParams params{};

  params.logicalGridDimX = logicalGridDimX;
  params.logicalGridDimY = logicalGridDimY;
  params.logicalGridDimZ = logicalGridDimZ;

  // Set the number of pages in the memory pool for paged K/V cache.
  if (isPagedKv(options.mQkvLayout)) {
    params.mNumPagesInMemPool = options.mNumPagesInMemPool == 0
                                  ? options.mMaxNumPagesPerSeqKv * 2 * options.mBatchSize
                                  : options.mNumPagesInMemPool;
  }

  // Get the kernel traits from options.
  auto kernelTraits = getKernelTraitsFromOptions(options);

  // Shape/stride for gmem tensor Q.
  auto [shapeQ, strideQ, tileShapeQ, numTokensPerCtaQ] = makeTmaShapeStrideQ(options, kernelTraits);
  // Build tma descriptor for Q.
  params.tmaQ_ =
    buildNdTmaDescriptor(options.mDtypeQ, shapeQ, strideQ, tileShapeQ, const_cast<void*>(qBasePtr));

  // Build tma descriptor for K.
  // Whether store transformed K/V in TMEM.
  bool const storeTransformedKvInTmem{kernelTraits.mStoreTransformedKvInTmem};
  // Note that for FP4 KV input, elements are stored as uint8_t, each packs 2 FP4 elements.
  // Use the compile-time factor as an upper bound. Descriptor setup lowers the launch-time factor
  // when the input strides do not make consecutive token rows contiguous for a widened TMA box.
  int32_t reshapeFactorKv{kernelTraits.mReshapeFactorKv};
  if (reshapeFactorKv > 1 &&
      (!canUseTmaKvReshape(options, /*isK*/ true) ||
       !canUseTmaKvReshape(options, /*isK*/ false, vTokenStrideElements))) {
    reshapeFactorKv = 1;
  }
  params.mReshapeFactorKv = reshapeFactorKv;

  // Shape/stride for gmem tensor Kv.
  auto [shapeK, strideK] = makeTmaShapeStrideKv(options,
                                                params,
                                                /*isK*/ true,
                                                storeTransformedKvInTmem,
                                                reshapeFactorKv);

  // The tileShapes for K/V.
  std::vector<uint32_t> tileShapeK(shapeK.size(), 1);
  std::vector<uint32_t> tileShapeV(shapeK.size(), 1);
  int32_t const numEltsDivisorK =
    options.mDtypeK == tg::Dtype::E2m1 && !storeTransformedKvInTmem ? 2 : 1;
  int32_t const numEltsDivisorV =
    options.mDtypeV == tg::Dtype::E2m1 && !storeTransformedKvInTmem ? 2 : 1;
  tileShapeK[0] = kernelTraits.mNumEltsInClampedHeadDimKv / numEltsDivisorK * reshapeFactorKv;
  tileShapeV[0] = kernelTraits.mNumEltsInClampedHeadDimKv / numEltsDivisorV * reshapeFactorKv;
  tileShapeK[1] = tileShapeV[1] = kernelTraits.mNumKeysPerTile / reshapeFactorKv;
  if (!storeTransformedKvInTmem && !kernelTraits.mSeparateSmemKv &&
      options.mDtypeK != options.mDtypeV) {
    // tileShapeKv is in dtypeK elements. When dtypeV != dtypeK, we need to express tileShapeV in
    // terms of dtypeV elements so the V TMA descriptor transfers the same number of bytes as K to
    // match barrier expectations.
    tileShapeV[0] =
      tileShapeK[0] * tg::dtypeGetNumBits(options.mDtypeK) / tg::dtypeGetNumBits(options.mDtypeV);
  }
  // If there is only one page per tile, each CTA will only load half of NumKeysPerTile for K.
  if (options.mClusterDimX == 2 && kernelTraits.mNumKeysPerTile == kernelTraits.mTileSizeKv) {
    tileShapeK[1] /= 2;
  }

  // If sparse attention is enabled, the shape and stride for K need to be updated for 2D layout
  // (numTokensKvInPagedKv, headDimQk). Use INT_MAX to better align with other cache layouts.
  if (isTokenSparse(options.mSparseType)) {
    shapeK = std::vector<uint64_t>{static_cast<uint64_t>(options.mHeadDimQk),
                                   static_cast<uint64_t>(INT_MAX)};
    strideK = std::vector<uint64_t>{1, static_cast<uint64_t>(options.mHeadDimQk)};
    tileShapeK[1] = 1;
  }

  // Create the TMA descriptor.
  params.tmaK_ = buildNdTmaDescriptor(options.mDtypeK,
                                      shapeK,
                                      strideK,
                                      tileShapeK,
                                      const_cast<void*>(kBasePtr),
                                      /*swizzled=*/kernelTraits.mSwizzleK,
                                      /*unpack4b=*/storeTransformedKvInTmem);

  // Build the TMA descriptor for the DSv4 sparse MLA sliding-window KV pool.
  // Same shape/stride and dtype as tmaK_, but with a different base pointer.
  if (options.mHasSlidingWindowKvPool && isTokenSparse(options.mSparseType) &&
      slidingWindowKvPoolBasePtr != nullptr) {
    params.tmaKSlidingWindowKvPool_ =
      buildNdTmaDescriptor(options.mDtypeK,
                           shapeK,
                           strideK,
                           tileShapeK,
                           const_cast<void*>(slidingWindowKvPoolBasePtr),
                           /*swizzled = */ kernelTraits.mSwizzleK,
                           /*unpack4b=*/storeTransformedKvInTmem);
  }

  // Shape/stride for gmem tensor V.
  auto [shapeV, strideV] = makeTmaShapeStrideKv(options,
                                                params,
                                                /*isK*/ false,
                                                storeTransformedKvInTmem,
                                                reshapeFactorKv,
                                                vTokenStrideElements);
  // For sparse MQA/GQA (not MLA), V also needs 2D flattened descriptor with separate base pointer.
  if (isTokenSparse(options.mSparseType) && !options.mIsMlaGen) {
    shapeV = std::vector<uint64_t>{static_cast<uint64_t>(options.mHeadDimV),
                                   static_cast<uint64_t>(INT_MAX)};
    strideV = std::vector<uint64_t>{1, static_cast<uint64_t>(options.mHeadDimV)};
    tileShapeV[1] = 1;
  }
  // Build the tma descriptor for V.
  params.tmaV_ = buildNdTmaDescriptor(options.mDtypeV,
                                      shapeV,
                                      strideV,
                                      tileShapeV,
                                      // MlaGen kernels reuse the same buffer for K and V.
                                      const_cast<void*>(options.mIsMlaGen ? kBasePtr : vBasePtr),
                                      /*swizzled=*/kernelTraits.mSwizzleV,
                                      /*unpack4b=*/storeTransformedKvInTmem);

  // E2m1 inputs need additional scaling factors for dequantization.
  if (options.mDtypeK == tg::Dtype::E2m1 || options.mDtypeV == tg::Dtype::E2m1) {
    if (options.mDtypeK == tg::Dtype::E2m1) {
      params.tmaKSf_ =
        buildTmaDescriptorKvSf(options, kernelTraits, params, /*isK=*/true, kSfBasePtr);
    }
    if (options.mDtypeV == tg::Dtype::E2m1) {
      params.tmaVSf_ =
        buildTmaDescriptorKvSf(options, kernelTraits, params, /*isK=*/false, vSfBasePtr);
    }
  }

  // Shape/stride for gmem tensor O.
  auto [shapeO, strideO] = makeTmaShapeStrideO(options);

  // The tileShapes for O (in the inner-most dimension and in the token dimension).
  std::vector<uint32_t> tileShapeO(shapeO.size(), 1);
  tileShapeO[0] = kernelTraits.mNumEltsInClampedHeadDimQ;
  tileShapeO[2] = options.mTileSizeQ;

  // Build tma descriptor for O.
  params.tmaO_ =
    buildNdTmaDescriptor(options.mDtypeQ, shapeO, strideO, tileShapeO, const_cast<void*>(oPtrD));

  // Set the attention sinks pointer.
  params.ptrAttentionSinks = ptrAttentionSinks;

  // The cumulative sequence lengths for Q.
  params.ptrCumSeqLensQ = cumSeqLensQPtrD;
  // The cumulative sequence lengths for K/V.
  params.ptrCumSeqLensKv = cumSeqLensKvPtrD;

  // The packed custom mask.
  params.ptrCustomMask = customMaskPtrD;
  // The packed custom mask's offsets of each sequence.
  params.ptrCustomMaskOffsets = customMaskOffsetsPtrD;
  // The first sparseMask offsets in the Kv sequence dimension.
  params.ptrFirstSparseMaskOffsetsKv = firstSparseMaskOffsetsKvPtrD;

  // The debug buffers.
  params.ptrDebugO = static_cast<float*>(oDebugPtrD);

  // The skip softmax stats buffer.
  params.ptrSkipSoftmaxStats = skipSoftmaxStatsPtrD;

  // The softmax stats buffer.
  params.ptrSoftmaxStats = options.mStoresSoftmaxStats ? softmaxStatsD : nullptr;

  // The variable sparseMla topK lengths.
  params.ptrSparseMlaTopKLens = sparseMlaTopKLensPtrD;

  // The output buffer.
  params.ptrO = oPtrD;
  params.ptrSfO = oSfPtrD;

  // TRT-LLM restrictions: the quantization scales must be on the device. It will only be loaded
  // when -loadsScalesFromGmem true -dtypeElt e4m3 are specified.
  params.ptrOutputScale = outputScaleD;
  params.ptrDsv4InvRopeCosSinCache = dsv4InvRopeCosSinCacheD;
  params.ptrDsv4OScale = dsv4OScaleD;

  // The partial buffers' pointers when the multiCtasKv mode is enabled.
  params.ptrMultiCtasKvCounter = multiCtasKvCounterPtrD;
  params.ptrPartialO = partialOPtrD;
  params.ptrPartialStats = partialStatsPtrD;
  params.ptrPageIdxKv = kvPageIdxD;
  params.ptrSageAttnSfsK = ptrSageAttnSfsK;
  params.ptrSageAttnSfsP = ptrSageAttnSfsP;
  params.ptrSageAttnSfsQ = ptrSageAttnSfsQ;
  params.ptrSageAttnSfsV = ptrSageAttnSfsV;
  params.ptrScaleSoftmaxLog2 = scaleSoftmaxLog2D;
  params.ptrScaleSfKv = kvSfScaleD;
  params.ptrScaleSfO = oSfScaleD;

  // The sequence lengths for K/V.
  params.ptrSeqLensKv = seqLensKvPtrD;

#ifdef TLLM_RUBIN_FEATURES
#ifdef TLLM_TEST
  params.ptrInvalidate = ptrInvalidate;
#endif // TLLM_TEST
#endif // TLLM_RUBIN_FEATURES

  // The sliding-window reaches forwarded to the kernel: query q attends to K in
  // [q - leftSlidingWindow, q + rightSlidingWindow].
  params.mLeftSlidingWindow = options.mLeftSlidingWindow;
  params.mRightSlidingWindow = options.mRightSlidingWindow;
  // VariableWindow bounds are launch metadata: int32[sumSeqLensQ], indexed by
  // cumSeqLensQ[b] + localQ. They are not part of the cubin cache key.
  params.ptrVariableWindowTokenStarts = variableWindowTokenStartsD;
  params.ptrVariableWindowTokenEnds = variableWindowTokenEndsD;
  if (options.mChunkedAttentionSize > 0) {
    // The chunked attention size is a power of 2 (verified in FmhaOptions.h).
    params.mChunkedAttentionSizeLog2 = std::log2(options.mChunkedAttentionSize);
  } else {
    params.mChunkedAttentionSizeLog2 = 0;
  }
  params.mBatchSize = options.mBatchSize;

  params.mInflateMax = inflateMax;
  params.mSkipCorrThreshold = skipCorrThreshold;

  // Compute the logs for the numbers of elements in the Sage Attention blocks.
  int32_t logNumEltsPerSageAttnBlkK{-1};
  if (options.mNumEltsPerSageAttnBlkK == -1) {
    logNumEltsPerSageAttnBlkK = 32;
  } else if (options.mNumEltsPerSageAttnBlkK != 0) {
    logNumEltsPerSageAttnBlkK = (int)log2f((float)options.mNumEltsPerSageAttnBlkK);
  }
  int32_t logNumEltsPerSageAttnBlkP{-1};
  if (options.mNumEltsPerSageAttnBlkP == -1) {
    logNumEltsPerSageAttnBlkP = 32;
  } else if (options.mNumEltsPerSageAttnBlkP != 0) {
    logNumEltsPerSageAttnBlkP = (int)log2f((float)options.mNumEltsPerSageAttnBlkP);
  }
  int32_t logNumEltsPerSageAttnBlkQ{-1};
  if (options.mNumEltsPerSageAttnBlkQ == -1) {
    logNumEltsPerSageAttnBlkQ = 32;
  } else if (options.mNumEltsPerSageAttnBlkQ != 0) {
    logNumEltsPerSageAttnBlkQ = (int)log2f((float)options.mNumEltsPerSageAttnBlkQ);
  }
  int32_t logNumEltsPerSageAttnBlkV{-1};
  if (options.mNumEltsPerSageAttnBlkV == -1) {
    logNumEltsPerSageAttnBlkV = 32;
  } else if (options.mNumEltsPerSageAttnBlkV != 0) {
    logNumEltsPerSageAttnBlkV = (int)log2f((float)options.mNumEltsPerSageAttnBlkV);
  }

  // Set the Sage Attention params.
  params.mLogNumEltsPerSageAttnBlkK = logNumEltsPerSageAttnBlkK;
  params.mLogNumEltsPerSageAttnBlkQ = logNumEltsPerSageAttnBlkQ;
  params.mLogNumEltsPerSageAttnBlkP = logNumEltsPerSageAttnBlkP;
  params.mLogNumEltsPerSageAttnBlkV = logNumEltsPerSageAttnBlkV;

  // Compute the log of numTokensPerPage
  int32_t numTokensPerPageLog2{-1};
  if (options.mDynamicNumTokensPerPage) {
    TLLM_CHECK_ERROR((options.mNumTokensPerPage & (options.mNumTokensPerPage - 1)) == 0,
                     "NumTokensPerPage must be power of 2");
    numTokensPerPageLog2 = (int)log2f((float)options.mNumTokensPerPage);
  }
  params.mNumTokensPerPageLog2 = numTokensPerPageLog2;

  params.mMaxSeqLenQ = options.mMaxSeqLenQ;
  params.mMaxSeqLenKv = options.mMaxSeqLenKv;
  params.mMaxNumCtasQ = options.mMaxNumCtasQ;
  params.mMaxNumCtasKv = options.mMaxNumCtasKv;
  params.mMaxNumPagesPerSeqKv = options.mMaxNumPagesPerSeqKv;
  params.mNumHeadsKv = options.mNumHeadsKv;
  params.mNumHeadsQ = options.mNumHeadsQ;
  params.mNumHeadsQPerKv = options.mNumHeadsQPerKv;
  params.mNumHeadsQPerKvDivisor = trtllm::dev::fast_mod_div(options.mNumHeadsQPerKv);
  params.mNumHiddenEltsO = options.mNumHeadsQ * options.mHeadDimV;
  params.mNumTokensPerCtaQ = numTokensPerCtaQ;
  params.mOutputScale = options.mOutputScale;
  params.mDsv4ScaleBufM = options.mDsv4ScaleBufM;
  params.mScaleSoftmaxLog2 = softmaxScale;
  // Unit-scale kernels use a softmax scale of 1 in every stage, the separate reduction kernel
  // included, whatever the caller passes.
  if (options.mSkipsSoftmaxScale) {
    params.mScaleSoftmaxLog2 = 1.f;
  }
  params.mScaleSfKv = kvSfScale;
  params.mScaleSfO = oSfScale;
  params.mStartTokenIdxSfO = startTokenIdxSfO;
  params.mSumOfSeqLensQ = options.mSumOfSeqLensQ;
  params.mSumOfSeqLensKv = options.mSumOfSeqLensKv;
  params.mSkipSoftmaxThresholdScaleFactor = options.mSkipSoftmaxThresholdScaleFactor;
  params.mSparseAttnTopK = options.mSparseAttnTopK;

  // Set the block sparse attention flag.
  params.mUseBlockSparseAttention = useBlockSparseAttention;
  // Set the shared paged KV index flag.
  params.mUsesSharedPagedKvIdx = usesSharedPagedKvIdx;
  return params;
}
#else
// Update the kernel parameters.
template <class FmhaOptions_>
static KernelParams updateKernelParams(FmhaOptions_ const&,
                                       KernelParams const&,
                                       void const*,
                                       void const*,
                                       void const*,
                                       void*,
                                       void const*,
                                       void const*,
                                       void const*) {
  return KernelParams{};
}

// Setup the kernel parameters.
template <class FmhaOptions_>
static KernelParams setKernelParams(FmhaOptions_ const&,
                                    int32_t,
                                    int32_t,
                                    int32_t,
                                    int const*,
                                    int const*,
                                    int const*,
                                    void const*,
                                    void const*,
                                    void const*,
                                    void const*,
                                    void const*,
                                    void const*,
                                    int const*,
                                    float const*,
                                    float const*,
                                    float*,
                                    float const*,
                                    float const*,
                                    float const*,
                                    uint32_t const*,
                                    int64_t const*,
                                    int32_t const*,
                                    int32_t const*,
                                    int32_t const*,
                                    int32_t const*,
                                    float const*,
                                    float const*,
                                    float const*,
                                    float const*,
                                    float const*,
                                    void*,
                                    void*,
                                    int*,
                                    void*,
                                    float2*,
                                    int*,
                                    float2*,
                                    void*,
#ifdef TLLM_RUBIN_FEATURES
#ifdef TLLM_TEST
                                    void*,
#endif // TLLM_TEST
#endif // TLLM_RUBIN_FEATURES
                                    float,
                                    float,
                                    float,
                                    float,
                                    int32_t,
                                    bool,
                                    bool,
                                    int32_t = 0) {
  return KernelParams{};
}
#endif
} // namespace KernelParamsSetup

////////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace fmha
