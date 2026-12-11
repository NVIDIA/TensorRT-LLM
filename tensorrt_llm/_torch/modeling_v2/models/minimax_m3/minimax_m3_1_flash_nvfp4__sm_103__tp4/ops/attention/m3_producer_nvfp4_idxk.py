# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sparse layers' QKV + indexer norm / RoPE / KV-insert producer writing NVFP4 index-K, with the TP4 producer's
PDL schedule.

``kernels/minimaxM3/producerPw.cu``'s producer (constant loads before the grid-dependency wait, independent loads after
it, an early dependents trigger) writes FP8 index-K only. This module compiles its kernel at run time (``load_inline``,
``--use_fast_math`` as the library) with the NVFP4 QKV insert's NVFP4 index-K branch (``fusedQKNormRopeKernel.cu``:
``quantizeMinimaxM3Fp4x4`` at a unit global scale; packed E2M1 rows 64 bytes apart, then the page's 128 x 8 E4M3 scales
at byte 8192). Q, index-Q, K and V are the producer's (bit for bit the QKV insert's); index-K is the insert's NVFP4
bytes. Registered as ``torch.ops.trtllm.minimax_m31_tp4_producer_nvfp4_idxk``.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict

import torch

from tensorrt_llm.logger import logger

OP_NAME = "minimax_m31_tp4_producer_nvfp4_idxk"

_CUDA_SRC = r"""
// kernels/minimaxM3/producerPw.cu's producer (16 query heads, 1 KV head, 1 index head, head_dim 128, rotary 64,
// page 128, NVFP4 main KV), verbatim but for the index-K store, which is fusedQKNormRopeKernel.cu's NVFP4 branch.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace m31_tp4_producer_nvfp4_idxk
{

constexpr int kHeadDim = 128;
constexpr int kRotaryDim = 64;
constexpr int kPageSize = 128;
constexpr int kElems = kHeadDim / 32;
constexpr int kHeadsKV = 1;
constexpr int kHeadsIndex = 1;
constexpr int kBlock = 256;
constexpr int64_t kIndexTokenStride = kHeadDim / 2;              // packed E2M1 bytes per token
constexpr int64_t kIndexScaleOffset = kPageSize * (kHeadDim / 2); // scales after the page's 128 rows

struct Params
{
    __nv_bfloat16 const* packed;
    __nv_fp8_e4m3* qOut;
    __nv_fp8_e4m3* indexQOut;
    uint8_t* kvData;
    uint8_t* kvScale;
    uint8_t* indexK;
    int const* outCacheLoc;
    float const* kvQuantScale;
    int64_t dataPageStride, dataPlaneStride, dataHeadStride, dataTokenStride;
    int64_t scalePageStride, scalePlaneStride, scaleHeadStride;
    int64_t indexPageStride, numPages;
    int numTokens;
    float eps;
    __nv_bfloat16 const* qWeight;
    __nv_bfloat16 const* kWeight;
    __nv_bfloat16 const* indexQWeight;
    __nv_bfloat16 const* indexKWeight;
    float const* rotaryCosSin;
    int const* positionIds;
};

__device__ __forceinline__ float rcp_approx_ftz(float a)
{
    float b;
    asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(b) : "f"(a));
    return b;
}

__device__ __forceinline__ uint32_t sf_group_mask4()
{
    uint32_t laneId;
    asm("mov.u32 %0, %%laneid;" : "=r"(laneId));
    return 0xFu << (laneId & ~3u);
}

__device__ __forceinline__ uint32_t fp32x8_to_e2m1(float (&a)[8])
{
    uint32_t val;
    asm volatile(
        "{\n"
        ".reg .b8 byte0;\n"
        ".reg .b8 byte1;\n"
        ".reg .b8 byte2;\n"
        ".reg .b8 byte3;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte3, %8, %7;\n"
        "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
        "}"
        : "=r"(val)
        : "f"(a[0]), "f"(a[1]), "f"(a[2]), "f"(a[3]), "f"(a[4]), "f"(a[5]), "f"(a[6]), "f"(a[7]));
    return val;
}

__device__ __forceinline__ void store_fp8x4(__nv_fp8_e4m3* out, int64_t off, float const (&e)[kElems])
{
    __nv_fp8x2_e4m3 const low(make_float2(e[0], e[1]));
    __nv_fp8x2_e4m3 const high(make_float2(e[2], e[3]));
    *reinterpret_cast<uint32_t*>(out + off) = static_cast<uint32_t>(low.__x) | (static_cast<uint32_t>(high.__x) << 16);
}

__device__ __forceinline__ uint16_t quantize_fp4x4(float const (&e)[4], float secondLevelScale, uint8_t* scaleOut)
{
    __nv_bfloat16 rounded[4];
    float localMax = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        rounded[i] = __float2bfloat16_rn(e[i]);
        localMax = fmaxf(localMax, fabsf(__bfloat162float(rounded[i])));
    }
    uint32_t const groupMask = sf_group_mask4();
    localMax = fmaxf(localMax, __shfl_xor_sync(groupMask, localMax, 1));
    localMax = fmaxf(localMax, __shfl_xor_sync(groupMask, localMax, 2));
    float const scaleValue = secondLevelScale * (localMax * rcp_approx_ftz(6.0F));
    __nv_fp8_e4m3 const encodedScale(scaleValue);
    if (scaleOut != nullptr)
        *scaleOut = encodedScale.__x;
    float const narrowedScale = static_cast<float>(encodedScale);
    float const outputScale
        = localMax != 0.0F ? rcp_approx_ftz(narrowedScale * rcp_approx_ftz(secondLevelScale)) : 0.0F;
    float q[8] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i)
        q[i] = __bfloat162float(rounded[i]) * outputScale;
    return static_cast<uint16_t>(fp32x8_to_e2m1(q));
}

template <int kHeadsQ, bool kEarly>
__global__ void __launch_bounds__(kBlock) producer_kernel(Params p)
{
    constexpr int kTotalHeads = kHeadsQ + 2 * kHeadsKV + kHeadsIndex + 1;
    if constexpr (kEarly)
    {
        asm volatile("griddepcontrol.launch_dependents;");
    }
    int const warpId = threadIdx.x / 32;
    int const laneId = threadIdx.x % 32;
    int const globalWarp = blockIdx.x * (kBlock / 32) + warpId;
    int const tokenIdx = globalWarp / kTotalHeads;
    int const localHead = globalWarp % kTotalHeads;
    if (tokenIdx >= p.numTokens)
        return;

    constexpr int kBegin = kHeadsQ;
    constexpr int vBegin = kBegin + kHeadsKV;
    constexpr int indexQBegin = vBegin + kHeadsKV;
    constexpr int indexKHead = indexQBegin + kHeadsIndex;
    bool const isQ = localHead < kBegin;
    bool const isK = localHead >= kBegin && localHead < vBegin;
    bool const isV = localHead >= vBegin && localHead < indexQBegin;
    bool const isIndexQ = localHead >= indexQBegin && localHead < indexKHead;
    bool const isIndexK = localHead == indexKHead;

    float w[kElems] = {};
    float quantScale = 0.0F;
    __nv_bfloat16 const* normWeight
        = isQ ? p.qWeight : (isK ? p.kWeight : (isIndexQ ? p.indexQWeight : p.indexKWeight));
    if (!isV)
    {
        uint2 const wv = *reinterpret_cast<uint2 const*>(normWeight + laneId * kElems);
        float2 const w01 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&wv.x));
        float2 const w23 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&wv.y));
        w[0] = w01.x;
        w[1] = w01.y;
        w[2] = w23.x;
        w[3] = w23.y;
    }
    if (isK || isV)
    {
        quantScale = p.kvQuantScale[isV ? 2 : 1];
    }

    int64_t const inputOffset = (static_cast<int64_t>(tokenIdx) * kTotalHeads + localHead) * kHeadDim + laneId * kElems;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    uint2 const packed = *reinterpret_cast<uint2 const*>(p.packed + inputOffset);
    bool const rotates = !isV && laneId * kElems < kRotaryDim;
    int const positionId = rotates ? p.positionIds[tokenIdx] : 0;
    int const slot = (isK || isV || isIndexK) ? p.outCacheLoc[tokenIdx] : 0;
    float cosine[kElems] = {};
    float sine[kElems] = {};
    if (rotates)
    {
        int64_t const ropeRow = static_cast<int64_t>(positionId) * kRotaryDim;
        int const coefficient = (laneId * kElems) % (kRotaryDim / 2);
        float4 const c = *reinterpret_cast<float4 const*>(p.rotaryCosSin + ropeRow + coefficient);
        float4 const s = *reinterpret_cast<float4 const*>(p.rotaryCosSin + ropeRow + kRotaryDim / 2 + coefficient);
        cosine[0] = c.x;
        cosine[1] = c.y;
        cosine[2] = c.z;
        cosine[3] = c.w;
        sine[0] = s.x;
        sine[1] = s.y;
        sine[2] = s.z;
        sine[3] = s.w;
    }

    float e[kElems];
    float sumSquares = 0.0F;
#pragma unroll
    for (int pair = 0; pair < 2; ++pair)
    {
        float2 const v = __bfloat1622float2(
            *reinterpret_cast<__nv_bfloat162 const*>(reinterpret_cast<uint const*>(&packed) + pair));
        e[2 * pair] = v.x;
        e[2 * pair + 1] = v.y;
        if (!isV)
            sumSquares += v.x * v.x + v.y * v.y;
    }

    if (!isV)
    {
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            sumSquares += __shfl_xor_sync(0xffffffff, sumSquares, mask, 32);
        float const rmsReciprocal = rsqrtf(sumSquares / static_cast<float>(kHeadDim) + p.eps);
#pragma unroll
        for (int i = 0; i < kElems; ++i)
        {
            e[i] *= rmsReciprocal * (1.0F + w[i]);
        }
        constexpr int kPairOffset = (kRotaryDim / 2) / kElems;
#pragma unroll
        for (int i = 0; i < kElems; ++i)
        {
            int const dim = laneId * kElems + i;
            float paired = __shfl_xor_sync(0xffffffff, e[i], kPairOffset);
            if (dim < kRotaryDim)
            {
                if (dim < kRotaryDim / 2)
                    paired = -paired;
                e[i] = __fmaf_rn(paired, sine[i], __fmul_rn(e[i], cosine[i]));
            }
        }
    }

    if (isQ)
    {
        store_fp8x4(p.qOut, (static_cast<int64_t>(tokenIdx) * kHeadsQ + localHead) * kHeadDim + laneId * kElems, e);
        return;
    }
    if (isIndexQ)
    {
        store_fp8x4(p.indexQOut,
            (static_cast<int64_t>(tokenIdx) * kHeadsIndex + localHead - indexQBegin) * kHeadDim + laneId * kElems, e);
        return;
    }

    if (slot < 0)
        return;
    int const page = slot / kPageSize;
    if (page >= p.numPages)
        return;
    int const withinPage = slot & (kPageSize - 1);
    if (isIndexK)
    {
        // fusedQKNormRopeKernel.cu, minimaxM3Nvfp4QKVIndexerNormRopeKVInsertKernel's NVFP4 index-K branch.
        int64_t const pageOffset = static_cast<int64_t>(page) * p.indexPageStride;
        uint8_t* scaleOut = laneId % 4 == 0
            ? p.indexK + pageOffset + kIndexScaleOffset + static_cast<int64_t>(withinPage) * 8 + laneId / 4
            : nullptr;
        uint16_t const packedFp4 = quantize_fp4x4(e, 1.0F, scaleOut);
        *reinterpret_cast<uint16_t*>(p.indexK + pageOffset + static_cast<int64_t>(withinPage) * kIndexTokenStride
            + laneId * 2)
            = packedFp4;
        return;
    }

    int const plane = isV ? 1 : 0;
    int const scaleColumn = laneId / 4;
    int64_t const scaleWithinPage = isV
        ? static_cast<int64_t>(withinPage / 4) * 32 + static_cast<int64_t>(scaleColumn) * 4 + withinPage % 4
        : static_cast<int64_t>(withinPage) * 8 + scaleColumn;
    int64_t const scaleOffset = static_cast<int64_t>(page) * p.scalePageStride
        + static_cast<int64_t>(plane) * p.scalePlaneStride + scaleWithinPage;
    uint8_t* scaleOut = laneId % 4 == 0 ? p.kvScale + scaleOffset : nullptr;
    uint16_t const packedFp4 = quantize_fp4x4(e, quantScale, scaleOut);
    int64_t const dataOffset = static_cast<int64_t>(page) * p.dataPageStride
        + static_cast<int64_t>(plane) * p.dataPlaneStride + static_cast<int64_t>(withinPage) * p.dataTokenStride
        + laneId * 2;
    *reinterpret_cast<uint16_t*>(p.kvData + dataOffset) = packedFp4;
}

template <bool kEarly>
cudaError_t launch(Params const& p, int numTokens, bool pdl, cudaStream_t stream)
{
    constexpr int kHeadsQ = 16;
    constexpr int kTotalHeads = kHeadsQ + 2 * kHeadsKV + kHeadsIndex + 1;
    int const warps = numTokens * kTotalHeads;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((warps + kBlock / 32 - 1) / (kBlock / 32));
    cfg.blockDim = dim3(kBlock);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, producer_kernel<kHeadsQ, kEarly>, p);
}

} // namespace m31_tp4_producer_nvfp4_idxk

std::vector<torch::Tensor> minimax_m31_tp4_producer_nvfp4_idxk(torch::Tensor const& packed, torch::Tensor& kvData,
    torch::Tensor& kvScale, torch::Tensor& indexK, torch::Tensor const& outCacheLoc, torch::Tensor const& kvQuantScale,
    double eps, torch::Tensor const& qWeight, torch::Tensor const& kWeight, torch::Tensor const& indexQWeight,
    torch::Tensor const& indexKWeight, torch::Tensor const& rotaryCosSin, torch::Tensor const& positionIds, bool pdl,
    bool early)
{
    namespace ns = m31_tp4_producer_nvfp4_idxk;
    constexpr int64_t kHeadsQ = 16;
    TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == at::kBFloat16 && packed.dim() == 2
            && packed.size(1) == (kHeadsQ + 4) * ns::kHeadDim && packed.is_contiguous()
            && reinterpret_cast<uintptr_t>(packed.data_ptr()) % 8 == 0,
        "producer_nvfp4_idxk: packed must be contiguous BF16 [T, 20 * 128]");
    TORCH_CHECK(kvData.scalar_type() == at::kByte && kvData.dim() == 5 && kvData.size(0) > 0 && kvData.size(1) == 2
            && kvData.size(2) == 1 && kvData.size(3) == ns::kPageSize && kvData.size(4) == ns::kHeadDim / 2
            && kvData.stride(4) == 1 && kvData.stride(3) == kvData.size(4)
            && kvData.stride(2) == kvData.size(3) * kvData.stride(3) && kvData.stride(1) >= kvData.stride(2)
            && kvData.stride(0) >= 2 * kvData.stride(1) && kvData.stride(0) % 2 == 0 && kvData.stride(1) % 2 == 0,
        "producer_nvfp4_idxk: kv_data must be the NVFP4 pool [pages, 2, 1, 128, 64] uint8");
    TORCH_CHECK(kvScale.scalar_type() == at::kByte && kvScale.dim() == 5 && kvScale.size(0) == kvData.size(0)
            && kvScale.size(1) == 2 && kvScale.size(2) == 1 && kvScale.size(3) == ns::kPageSize
            && kvScale.size(4) == ns::kHeadDim / 16 && kvScale.stride(4) == 1 && kvScale.stride(3) == kvScale.size(4)
            && kvScale.stride(2) == kvScale.size(3) * kvScale.stride(3) && kvScale.stride(1) >= kvScale.stride(2)
            && kvScale.stride(0) >= 2 * kvScale.stride(1),
        "producer_nvfp4_idxk: kv_scale must be the E4M3 scale pool [pages, 2, 1, 128, 8] uint8");
    TORCH_CHECK(indexK.scalar_type() == at::kByte && indexK.dim() == 4 && indexK.size(0) == kvData.size(0)
            && indexK.size(1) == 1 && indexK.size(2) == ns::kPageSize && indexK.size(3) == 72 && indexK.stride(3) == 1
            && indexK.stride(2) == 72 && indexK.stride(0) >= ns::kPageSize * 72 && indexK.stride(0) % 4 == 0
            && reinterpret_cast<uintptr_t>(indexK.data_ptr()) % 4 == 0,
        "producer_nvfp4_idxk: index_k must be the raw NVFP4 page [pages, 1, 128, 72] uint8");
    int64_t const numTokens = packed.size(0);
    TORCH_CHECK(outCacheLoc.scalar_type() == at::kInt && outCacheLoc.is_contiguous() && outCacheLoc.numel() >= numTokens,
        "producer_nvfp4_idxk: out_cache_loc must be int32 [>= T]");
    TORCH_CHECK(positionIds.scalar_type() == at::kInt && positionIds.is_contiguous() && positionIds.numel() >= numTokens,
        "producer_nvfp4_idxk: position_ids must be int32 [>= T]");
    TORCH_CHECK(kvQuantScale.scalar_type() == at::kFloat && kvQuantScale.is_contiguous() && kvQuantScale.numel() >= 3,
        "producer_nvfp4_idxk: kv_quant_scale must be fp32 [>= 3]");
    TORCH_CHECK(rotaryCosSin.scalar_type() == at::kFloat && rotaryCosSin.is_contiguous() && rotaryCosSin.dim() == 3
            && rotaryCosSin.size(1) == 2 && rotaryCosSin.size(2) == 32
            && reinterpret_cast<uintptr_t>(rotaryCosSin.data_ptr()) % 16 == 0,
        "producer_nvfp4_idxk: rotary_cos_sin must be fp32 [positions, 2, 32], 16-byte aligned");
    for (auto const* w : {&qWeight, &kWeight, &indexQWeight, &indexKWeight})
    {
        TORCH_CHECK(w->scalar_type() == at::kBFloat16 && w->is_contiguous() && w->numel() == ns::kHeadDim
                && reinterpret_cast<uintptr_t>(w->data_ptr()) % 8 == 0,
            "producer_nvfp4_idxk: norm weights must be BF16 [128], 8-byte aligned");
    }
    c10::cuda::CUDAGuard const deviceGuard{packed.device()};
    auto const fp8 = packed.options().dtype(at::kFloat8_e4m3fn);
    auto qOut = torch::empty({numTokens, kHeadsQ, ns::kHeadDim}, fp8);
    auto indexQOut = torch::empty({numTokens, 1, ns::kHeadDim}, fp8);
    if (numTokens == 0)
        return {qOut, indexQOut};
    ns::Params p{};
    p.packed = reinterpret_cast<__nv_bfloat16 const*>(packed.data_ptr());
    p.qOut = reinterpret_cast<__nv_fp8_e4m3*>(qOut.data_ptr());
    p.indexQOut = reinterpret_cast<__nv_fp8_e4m3*>(indexQOut.data_ptr());
    p.kvData = kvData.data_ptr<uint8_t>();
    p.kvScale = kvScale.data_ptr<uint8_t>();
    p.indexK = indexK.data_ptr<uint8_t>();
    p.outCacheLoc = outCacheLoc.data_ptr<int>();
    p.kvQuantScale = kvQuantScale.data_ptr<float>();
    p.dataPageStride = kvData.stride(0);
    p.dataPlaneStride = kvData.stride(1);
    p.dataHeadStride = kvData.stride(2);
    p.dataTokenStride = kvData.stride(3);
    p.scalePageStride = kvScale.stride(0);
    p.scalePlaneStride = kvScale.stride(1);
    p.scaleHeadStride = kvScale.stride(2);
    p.indexPageStride = indexK.stride(0);
    p.numPages = kvData.size(0);
    p.numTokens = static_cast<int>(numTokens);
    p.eps = static_cast<float>(eps);
    p.qWeight = reinterpret_cast<__nv_bfloat16 const*>(qWeight.data_ptr());
    p.kWeight = reinterpret_cast<__nv_bfloat16 const*>(kWeight.data_ptr());
    p.indexQWeight = reinterpret_cast<__nv_bfloat16 const*>(indexQWeight.data_ptr());
    p.indexKWeight = reinterpret_cast<__nv_bfloat16 const*>(indexKWeight.data_ptr());
    p.rotaryCosSin = rotaryCosSin.data_ptr<float>();
    p.positionIds = positionIds.data_ptr<int>();
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream(packed.get_device());
    cudaError_t const err = early ? ns::launch<true>(p, static_cast<int>(numTokens), pdl, stream)
                                  : ns::launch<false>(p, static_cast<int>(numTokens), pdl, stream);
    if (err != cudaSuccess)
    {
        cudaGetLastError();
        TORCH_CHECK(false, "producer_nvfp4_idxk launch: ", cudaGetErrorString(err));
    }
    return {qOut, indexQOut};
}

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def(
        "minimax_m31_tp4_producer_nvfp4_idxk(Tensor packed, Tensor(a!) kv_data, Tensor(b!) kv_scale, "
        "Tensor(c!) index_k, Tensor out_cache_loc, Tensor kv_quant_scale, float eps, Tensor q_weight, "
        "Tensor k_weight, Tensor index_q_weight, Tensor index_k_weight, Tensor rotary_cos_sin, Tensor position_ids, "
        "bool pdl, bool early) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("minimax_m31_tp4_producer_nvfp4_idxk", &minimax_m31_tp4_producer_nvfp4_idxk);
}
"""  # noqa: E501

_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {}


def load() -> bool:
    """Compile (once per process; a matching build in TORCH_EXTENSIONS_DIR is reused) and register the op; whether it
    is available. Must run outside CUDA-graph capture."""
    with _LOCK:
        if "ok" in _STATE:
            return bool(_STATE["ok"])
        if hasattr(torch.ops.trtllm, OP_NAME):
            _STATE["ok"] = True
            return True
        started = time.time()
        try:
            from torch.utils.cpp_extension import load_inline

            load_inline(
                name="m31_tp4_producer_nvfp4_idxk",
                cpp_sources="",
                cuda_sources=_CUDA_SRC,
                extra_cuda_cflags=[
                    "-O3",
                    "-std=c++20",
                    "--use_fast_math",
                    "-gencode=arch=compute_103a,code=sm_103a",
                    "-gencode=arch=compute_100a,code=sm_100a",
                ],
                is_python_module=False,
                verbose=False,
            )
            ok = hasattr(torch.ops.trtllm, OP_NAME)
        except Exception as exc:  # compile or load failure: reported as not built
            logger.warning(f"[M3 dispatch] NVFP4 index-K producer: run-time build failed: {exc}")
            ok = False
        _STATE["ok"] = ok
        if ok:
            logger.info(
                "[M3 dispatch] NVFP4 index-K producer: run-time compiled producer ready in "
                f"{time.time() - started:.1f}s"
            )
        return ok


def ready() -> bool:
    return bool(_STATE.get("ok"))


def m3_producer_nvfp4_idxk(
    packed,
    kv_data,
    kv_scale,
    index_k,
    out_cache_loc,
    kv_quant_scale,
    eps,
    q_weight,
    k_weight,
    index_q_weight,
    index_k_weight,
    rotary_cos_sin,
    position_ids,
    pdl=True,
    early=True,
):
    """(q FP8 [T, 16, 128], index_q FP8 [T, 1, 128]); writes K / V (NVFP4) and index-K (NVFP4, raw 72-byte rows) into
    each token's slot. ``m3_producer``'s arguments, with the raw NVFP4 index-K page."""
    return getattr(torch.ops.trtllm, OP_NAME)(
        packed,
        kv_data,
        kv_scale,
        index_k,
        out_cache_loc,
        kv_quant_scale,
        float(eps),
        q_weight,
        k_weight,
        index_q_weight,
        index_k_weight,
        rotary_cos_sin,
        position_ids,
        bool(pdl),
        bool(early),
    )
