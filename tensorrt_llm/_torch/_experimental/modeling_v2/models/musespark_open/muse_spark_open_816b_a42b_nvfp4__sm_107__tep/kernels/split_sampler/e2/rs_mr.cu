/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// rs_e2 torch binding: torch.ops.<RS_MR_NS>.fold / .collect / .decide / .self_test (see rs_mr_kernels.cuh). JIT-built by rs_mr.py with
// -O3 and no fast-math; rs_common.cuh comes from the installed tensorrt_llm package (include path set at build time).

#include "rs_mr_kernels.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#ifndef RS_MR_NS
#define RS_MR_NS rs_mr
#endif

namespace
{

using namespace rsmr;

void checkCuda(at::Tensor const& t, char const* name)
{
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
}

//! The rows' record source (per-row layout without `slots`, store layout with it).
RowSrc makeRowSrc(at::Tensor const& ids, at::Tensor const& q, at::Tensor const& valid, at::Tensor const& draft,
    std::optional<at::Tensor> const& slots, std::optional<at::Tensor> const& pad, int64_t dummySlot, int64_t rows)
{
    TORCH_CHECK(rows % kRowsPerRequest == 0, "rows must be a multiple of 8");
    int64_t const B = rows / kRowsPerRequest;
    for (auto const* t : {&ids, &q, &valid, &draft})
    {
        checkCuda(*t, "record tensor");
        TORCH_CHECK(t->is_contiguous(), "record tensors must be contiguous");
    }
    TORCH_CHECK(ids.scalar_type() == at::kInt && q.scalar_type() == at::kFloat && valid.scalar_type() == at::kInt
            && draft.scalar_type() == at::kInt,
        "ids int32, q fp32, valid int32, draft int32");
    TORCH_CHECK(ids.sizes() == q.sizes(), "ids and q must have the same shape");
    RowSrc s;
    s.ids = ids.data_ptr<int32_t>();
    s.q = q.data_ptr<float>();
    s.valid = valid.data_ptr<int32_t>();
    s.draft = draft.data_ptr<int32_t>();
    if (pad.has_value())
    {
        auto const& pd = pad.value();
        checkCuda(pd, "pad");
        TORCH_CHECK(pd.scalar_type() == at::kInt && pd.is_contiguous() && pd.dim() == 1 && pd.size(0) >= B,
            "pad must be int32 [>= B]");
        s.pad = pd.data_ptr<int32_t>();
    }
    s.dummySlot = dummySlot;
    if (!slots.has_value())
    {
        TORCH_CHECK(ids.dim() == 2 && ids.size(0) == rows && ids.size(1) == kLanes, "per-row ids must be [rows, 16]");
        TORCH_CHECK(valid.dim() == 1 && valid.size(0) == rows, "per-row valid must be [rows]");
        TORCH_CHECK(draft.dim() == 1 && draft.size(0) == rows, "per-row draft must be [rows]");
        return s;
    }
    auto const& sl = slots.value();
    checkCuda(sl, "slots");
    TORCH_CHECK(sl.scalar_type() == at::kLong && sl.is_contiguous() && sl.dim() == 1 && sl.size(0) >= B,
        "slots must be int64 [>= B]");
    TORCH_CHECK(ids.dim() == 3 && ids.size(1) >= kPos && ids.size(2) == kLanes, "store ids must be [S, >= 7, 16]");
    TORCH_CHECK(valid.dim() == 1 && valid.size(0) == ids.size(0), "store valid must be [S]");
    TORCH_CHECK(draft.dim() == 2 && draft.size(0) >= B && draft.size(1) >= kPos, "draft tokens must be [>= B, >= 7]");
    s.slots = sl.data_ptr<int64_t>();
    s.numSlots = static_cast<int>(ids.size(0));
    s.storeK = static_cast<int>(ids.size(1));
    s.draftStride = static_cast<int>(draft.size(1));
    return s;
}

void checkRowVec(at::Tensor const& t, at::ScalarType st, int64_t rows, char const* name)
{
    checkCuda(t, name);
    TORCH_CHECK(t.scalar_type() == st && t.is_contiguous() && t.dim() == 1 && t.size(0) >= rows, name,
        " has the wrong dtype / shape");
}

//! The rows' sampling filters (top_ks int32, top_ps / min_ps fp32, each [>= rows] or absent) into raw pointers.
void filterPointers(std::optional<at::Tensor> const& topKs, std::optional<at::Tensor> const& topPs,
    std::optional<at::Tensor> const& minPs, int64_t rows, int32_t const*& k, float const*& p, float const*& m)
{
    k = nullptr;
    p = nullptr;
    m = nullptr;
    if (topKs.has_value())
    {
        checkRowVec(topKs.value(), at::kInt, rows, "top_ks");
        k = topKs.value().data_ptr<int32_t>();
    }
    if (topPs.has_value())
    {
        checkRowVec(topPs.value(), at::kFloat, rows, "top_ps");
        p = topPs.value().data_ptr<float>();
    }
    if (minPs.has_value())
    {
        checkRowVec(minPs.value(), at::kFloat, rows, "min_ps");
        m = minPs.value().data_ptr<float>();
    }
}

void checkKcap(int64_t kcap)
{
    TORCH_CHECK(kcap >= 0 && kcap <= kMaxKcap, "kcap must be in [0, 128]");
}

void fold(at::Tensor const& local, int64_t shardBase, int64_t vocab, double multiplier, double invCap, double cap,
    at::Tensor const& temperatures, at::Tensor const& seeds, at::Tensor const& offsets, at::Tensor const& ids,
    at::Tensor const& q, at::Tensor const& valid, at::Tensor const& draft, std::optional<at::Tensor> const& slots,
    std::optional<at::Tensor> const& pad, int64_t dummySlot, int64_t chunks, int64_t screen, at::Tensor& partials,
    at::Tensor& words, std::optional<at::Tensor> const& topKs, std::optional<at::Tensor> const& topPs,
    std::optional<at::Tensor> const& minPs, int64_t kcap)
{
    checkKcap(kcap);
    checkCuda(local, "local");
    TORCH_CHECK(local.scalar_type() == at::kBFloat16 && local.dim() == 2 && local.stride(1) == 1,
        "local must be BF16 [rows, shard] with unit column stride");
    int64_t const rows = local.size(0);
    TORCH_CHECK(rows > 0 && rows % kRowsPerRequest == 0, "rows must be a positive multiple of 8");
    TORCH_CHECK(vocab > 0 && vocab < (int64_t{1} << 31), "vocab out of range");
    TORCH_CHECK(shardBase >= 0 && shardBase < vocab, "shard_base out of range");
    TORCH_CHECK(chunks >= 1 && chunks <= kMaxChunks, "chunks must be in [1, 64]");
    int64_t const shard = std::min<int64_t>(local.size(1), vocab - shardBase);
    TORCH_CHECK(shard > 0, "empty shard");
    checkRowVec(temperatures, at::kFloat, rows, "temperatures");
    checkRowVec(seeds, at::kLong, rows, "seeds");
    checkRowVec(offsets, at::kLong, rows, "offsets");
    checkCuda(partials, "partials");
    checkCuda(words, "words");
    TORCH_CHECK(partials.scalar_type() == at::kFloat && partials.is_contiguous() && partials.numel() >= rows * chunks * 4,
        "partials must be fp32 with >= rows * chunks * 4 elements");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(partials.data_ptr()) % 16 == 0, "partials must be 16-byte aligned");
    TORCH_CHECK(words.scalar_type() == at::kFloat && words.is_contiguous() && words.dim() == 2 && words.size(0) == rows
            && words.size(1) == kWords,
        "words must be fp32 [rows, 24]");
    at::cuda::CUDAGuard guard(local.device());
    FoldArgs a;
    a.local = reinterpret_cast<__nv_bfloat16 const*>(local.data_ptr<at::BFloat16>());
    a.ldLocal = local.stride(0);
    a.rows = static_cast<int>(rows);
    a.shardBase = shardBase;
    a.shard = shard;
    a.vocab = vocab;
    a.cap = Cap{static_cast<float>(multiplier), static_cast<float>(invCap), static_cast<float>(cap)};
    a.temperatures = temperatures.data_ptr<float>();
    a.seeds = seeds.data_ptr<int64_t>();
    a.offsets = offsets.data_ptr<int64_t>();
    a.src = makeRowSrc(ids, q, valid, draft, slots, pad, dummySlot, rows);
    a.chunks = static_cast<int>(chunks);
    a.screen = screen != 0 ? 1 : 0;
    a.partials = reinterpret_cast<float4*>(partials.data_ptr<float>());
    a.words = words.data_ptr<float>();
    if (kcap > 0)
    {
        filterPointers(topKs, topPs, minPs, rows, a.topKs, a.topPs, a.minPs);
        a.kcap = static_cast<int>(kcap);
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    rsMrFoldPartialKernel<kFoldThreads><<<dim3(static_cast<unsigned>(rows), static_cast<unsigned>(chunks)), kFoldThreads,
        0, stream>>>(a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    rsMrFoldCombineKernel<<<static_cast<unsigned>((rows + kCombineWarps - 1) / kCombineWarps), kCombineWarps * 32, 0,
        stream>>>(a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void collect(at::Tensor const& local, int64_t shardBase, int64_t vocab, double multiplier, double invCap, double cap,
    at::Tensor const& temperatures, at::Tensor const& seeds, at::Tensor const& offsets, at::Tensor const& ids,
    at::Tensor const& q, at::Tensor const& valid, at::Tensor const& draft, std::optional<at::Tensor> const& slots,
    std::optional<at::Tensor> const& pad, int64_t dummySlot, std::optional<at::Tensor> const& topKs,
    std::optional<at::Tensor> const& topPs, std::optional<at::Tensor> const& minPs, int64_t kcap,
    at::Tensor const& gathered, at::Tensor& out)
{
    checkCuda(local, "local");
    TORCH_CHECK(local.scalar_type() == at::kBFloat16 && local.dim() == 2 && local.stride(1) == 1,
        "local must be BF16 [rows, shard] with unit column stride");
    TORCH_CHECK(kcap >= 1 && kcap <= kMaxKcap, "collect needs kcap in [1, 128]");
    int64_t const rows = local.size(0);
    TORCH_CHECK(rows > 0 && rows % kRowsPerRequest == 0, "rows must be a positive multiple of 8");
    TORCH_CHECK(vocab > 0 && vocab < (int64_t{1} << 31), "vocab out of range");
    TORCH_CHECK(shardBase >= 0 && shardBase < vocab, "shard_base out of range");
    int64_t const shard = std::min<int64_t>(local.size(1), vocab - shardBase);
    TORCH_CHECK(shard > 0, "empty shard");
    checkRowVec(temperatures, at::kFloat, rows, "temperatures");
    checkRowVec(seeds, at::kLong, rows, "seeds");
    checkRowVec(offsets, at::kLong, rows, "offsets");
    checkCuda(gathered, "gathered");
    TORCH_CHECK(gathered.scalar_type() == at::kFloat && gathered.is_contiguous() && gathered.dim() == 3
            && gathered.size(1) == rows && gathered.size(2) == kWords,
        "gathered must be the first round's fp32 [world, rows, 24]");
    int64_t const world = gathered.size(0);
    TORCH_CHECK(world >= 1 && world <= kMaxWorld, "world must be in [1, 32]");
    checkCuda(out, "out");
    TORCH_CHECK(out.scalar_type() == at::kFloat && out.is_contiguous() && out.dim() == 2 && out.size(0) == rows
            && out.size(1) == collectWords(static_cast<int>(kcap)),
        "out must be fp32 [rows, collect_words(kcap)]");
    at::cuda::CUDAGuard guard(local.device());
    CollectArgs a;
    a.local = reinterpret_cast<__nv_bfloat16 const*>(local.data_ptr<at::BFloat16>());
    a.ldLocal = local.stride(0);
    a.rows = static_cast<int>(rows);
    a.shardBase = shardBase;
    a.shard = shard;
    a.vocab = vocab;
    a.cap = Cap{static_cast<float>(multiplier), static_cast<float>(invCap), static_cast<float>(cap)};
    a.temperatures = temperatures.data_ptr<float>();
    a.seeds = seeds.data_ptr<int64_t>();
    a.offsets = offsets.data_ptr<int64_t>();
    a.src = makeRowSrc(ids, q, valid, draft, slots, pad, dummySlot, rows);
    filterPointers(topKs, topPs, minPs, rows, a.topKs, a.topPs, a.minPs);
    a.kcap = static_cast<int>(kcap);
    a.gathered = gathered.data_ptr<float>();
    a.world = static_cast<int>(world);
    a.out = out.data_ptr<float>();
    auto stream = at::cuda::getCurrentCUDAStream();
    rsMrCollectKernel<kCollectThreads><<<static_cast<unsigned>(rows), kCollectThreads, 0, stream>>>(a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void decide(at::Tensor const& gathered, int64_t vocab, at::Tensor const& ids, at::Tensor const& q,
    at::Tensor const& valid, at::Tensor const& draft, std::optional<at::Tensor> const& slots,
    std::optional<at::Tensor> const& pad, int64_t dummySlot, at::Tensor const& seeds, at::Tensor const& offsets,
    std::optional<at::Tensor> const& topKs, std::optional<at::Tensor> const& topPs,
    std::optional<at::Tensor> const& minPs, std::optional<at::Tensor> const& forceUa, int64_t maskTail,
    at::Tensor& outTokens, at::Tensor& emit, std::optional<at::Tensor> const& rowInfo,
    std::optional<at::Tensor> const& counters, std::optional<at::Tensor> const& gathered2, int64_t kcap,
    std::optional<at::Tensor> const& filtInfo)
{
    checkKcap(kcap);
    checkCuda(gathered, "gathered");
    TORCH_CHECK(gathered.scalar_type() == at::kFloat && gathered.is_contiguous() && gathered.dim() == 3
            && gathered.size(2) == kWords,
        "gathered must be fp32 [world, rows, 24]");
    int64_t const world = gathered.size(0);
    int64_t const rows = gathered.size(1);
    TORCH_CHECK(world >= 1 && world <= kMaxWorld, "world must be in [1, 32]");
    TORCH_CHECK(rows > 0 && rows % kRowsPerRequest == 0, "rows must be a positive multiple of 8");
    TORCH_CHECK(vocab > 0 && vocab < (int64_t{1} << 31), "vocab out of range");
    int64_t const B = rows / kRowsPerRequest;
    checkRowVec(seeds, at::kLong, rows, "seeds");
    checkRowVec(offsets, at::kLong, rows, "offsets");
    checkCuda(outTokens, "out_tokens");
    checkCuda(emit, "emit");
    TORCH_CHECK(outTokens.scalar_type() == at::kInt && outTokens.is_contiguous() && outTokens.dim() == 2
            && outTokens.size(0) == B && outTokens.size(1) == kRowsPerRequest,
        "out_tokens must be int32 [B, 8]");
    TORCH_CHECK(emit.scalar_type() == at::kInt && emit.is_contiguous() && emit.dim() == 1 && emit.size(0) == B,
        "emit must be int32 [B]");
    at::cuda::CUDAGuard guard(gathered.device());
    DecideArgs a;
    a.gathered = gathered.data_ptr<float>();
    a.world = static_cast<int>(world);
    a.rows = static_cast<int>(rows);
    a.vocab = vocab;
    a.src = makeRowSrc(ids, q, valid, draft, slots, pad, dummySlot, rows);
    a.seeds = seeds.data_ptr<int64_t>();
    a.offsets = offsets.data_ptr<int64_t>();
    filterPointers(topKs, topPs, minPs, rows, a.topKs, a.topPs, a.minPs);
    if (forceUa.has_value())
    {
        checkRowVec(forceUa.value(), at::kFloat, rows, "force_ua");
        a.forceUa = forceUa.value().data_ptr<float>();
    }
    a.maskTail = maskTail != 0 ? 1 : 0;
    a.outTokens = outTokens.data_ptr<int32_t>();
    a.emit = emit.data_ptr<int32_t>();
    if (rowInfo.has_value())
    {
        auto const& ri = rowInfo.value();
        checkCuda(ri, "row_info");
        TORCH_CHECK(ri.scalar_type() == at::kInt && ri.is_contiguous() && ri.numel() >= rows * 4,
            "row_info must be int32 [rows, 4]");
        a.rowInfo = ri.data_ptr<int32_t>();
    }
    if (counters.has_value())
    {
        auto const& c = counters.value();
        checkCuda(c, "counters");
        TORCH_CHECK(c.scalar_type() == at::kLong && c.is_contiguous() && c.numel() >= kCounterWords,
            "counters must be int64 [>= 32]");
        a.counters = reinterpret_cast<unsigned long long*>(c.data_ptr<int64_t>());
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    at::Tensor rowF;
    if (kcap > 0)
    {
        TORCH_CHECK(gathered2.has_value(), "kcap > 0 needs the collect round's gathered words");
        auto const& g2 = gathered2.value();
        checkCuda(g2, "gathered2");
        TORCH_CHECK(g2.scalar_type() == at::kFloat && g2.is_contiguous() && g2.dim() == 3 && g2.size(0) == world
                && g2.size(1) == rows && g2.size(2) == collectWords(static_cast<int>(kcap)),
            "gathered2 must be fp32 [world, rows, collect_words(kcap)]");
        a.gathered2 = g2.data_ptr<float>();
        a.kcap = static_cast<int>(kcap);
        a.candCap = filtCandidates(static_cast<int>(world), static_cast<int>(kcap));
        if (filtInfo.has_value())
        {
            // Tests: the filtered decision's per-row results, [rows, 8] fp32 (see rsMrFiltDecideKernel).
            auto const& fi = filtInfo.value();
            checkCuda(fi, "filt_info");
            TORCH_CHECK(fi.scalar_type() == at::kFloat && fi.is_contiguous() && fi.numel() == rows * 8
                    && reinterpret_cast<uintptr_t>(fi.data_ptr()) % 16 == 0,
                "filt_info must be fp32 [rows, 8], 16-byte aligned");
            rowF = fi;
        }
        else
        {
            rowF = at::empty({rows * 2 * 4}, gathered.options());
        }
        a.rowF = reinterpret_cast<float4*>(rowF.data_ptr<float>());
        size_t const smem = filtDecideSmem(a.candCap);
        static size_t configured = 0;
        if (smem > configured)
        {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                rsMrFiltDecideKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
            configured = smem;
        }
        rsMrFiltDecideKernel<<<static_cast<unsigned>(rows), kFiltDecideThreads, smem, stream>>>(a);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    rsMrDecideKernel<<<static_cast<unsigned>(B), kDecideThreads, 0, stream>>>(a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

//! Tests: w = __expf(x - M[row]) of every logit, with the kernels' statements (x = capOf(logit) * tempInv).
__global__ void weightsKernel(
    __nv_bfloat16 const* local, int64_t ld, int64_t cols, Cap const c, float const* temps, float const* M, float* out)
{
    int const row = blockIdx.y;
    float const tempInv = tempInvOf(temps[row]);
    for (int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; j < cols;
         j += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        out[row * cols + j] = __expf(__fsub_rn(xOf(local[row * ld + j], c, tempInv), M[row]));
    }
}

at::Tensor weights(at::Tensor const& local, double multiplier, double invCap, double cap, at::Tensor const& temps,
    at::Tensor const& M)
{
    checkCuda(local, "local");
    TORCH_CHECK(local.scalar_type() == at::kBFloat16 && local.dim() == 2 && local.stride(1) == 1, "local BF16 [rows, n]");
    int64_t const rows = local.size(0);
    checkRowVec(temps, at::kFloat, rows, "temperatures");
    checkRowVec(M, at::kFloat, rows, "M");
    at::cuda::CUDAGuard guard(local.device());
    auto out = at::empty({rows, local.size(1)}, local.options().dtype(at::kFloat));
    Cap const c{static_cast<float>(multiplier), static_cast<float>(invCap), static_cast<float>(cap)};
    weightsKernel<<<dim3(64, static_cast<unsigned>(rows)), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<__nv_bfloat16 const*>(local.data_ptr<at::BFloat16>()), local.stride(0), local.size(1), c,
        temps.data_ptr<float>(), M.data_ptr<float>(), out.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

//! Setup facts the collect's pruning relies on, counted over every input (0 = holds):
//!   [0] capOf (then * tempInv > 0) non-decreasing over the 65536 BF16 logits in key order (NaN excluded);
//!   [1] __expf(d) non-decreasing over every float d in [-inf, 0] (consecutive floats);
//!   [2] __expf(0) != 1 (the argmax's w must be exactly 1).
__global__ void selfTestKernel(Cap const c, unsigned long long* bad)
{
    uint64_t const stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint64_t const i0 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned long long n0 = 0, n1 = 0;
    for (uint64_t key = i0; key + 1 < 65536u; key += stride)
    {
        uint16_t const b0 = bitsOfKey(static_cast<int>(key));
        uint16_t const b1 = bitsOfKey(static_cast<int>(key + 1));
        if (keyOf(b0) < 0 || keyOf(b1) < 0)
        {
            continue;
        }
        float const x0 = capOf(__bfloat162float(__ushort_as_bfloat16(b0)), c);
        float const x1 = capOf(__bfloat162float(__ushort_as_bfloat16(b1)), c);
        n0 += x0 <= x1 ? 0ull : 1ull;
    }
    // Negative floats in increasing value: bit patterns 0xFF800000 (-inf) down to 0x80000000 (-0), then +0.
    for (uint64_t p = i0; p < 0x7F800000ull; p += stride)
    {
        float const lo = __uint_as_float(static_cast<uint32_t>(0xFF800000u - p));
        float const hi = __uint_as_float(static_cast<uint32_t>(0xFF800000u - p - 1u));
        n1 += __expf(lo) <= __expf(hi) ? 0ull : 1ull;
    }
    if (n0 != 0)
    {
        atomicAdd(bad, n0);
    }
    if (n1 != 0)
    {
        atomicAdd(bad + 1, n1);
    }
    if (i0 == 0 && __expf(0.0f) != 1.0f)
    {
        atomicAdd(bad + 2, 1ull);
    }
}

at::Tensor selfTest(double multiplier, double invCap, double cap, int64_t device)
{
    at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    auto bad = at::zeros({3}, at::TensorOptions().dtype(at::kLong).device(at::kCUDA, device));
    Cap const c{static_cast<float>(multiplier), static_cast<float>(invCap), static_cast<float>(cap)};
    selfTestKernel<<<1024, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        c, reinterpret_cast<unsigned long long*>(bad.data_ptr<int64_t>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return bad;
}

//! The layout constants, for the Python mirror check.
std::vector<int64_t> constants()
{
    return {kWords, kWordM, kWordZ, kWordKey, kWordId, kWordX, kWordRsv, kWordOwn, kWordHD, kWordHQ, kMaxWorld,
        kMaxChunks, kFoldThreads, kCounterWords, kMaxKcap, kCWordList, kCollectThreads, kCollectBuf, RS_MR_DEBUG,
        RS_MR_TRAP};
}

} // namespace

// TORCH_LIBRARY stringifies / pastes its namespace argument; one level of indirection expands RS_MR_NS first.
#define RS_MR_LIBRARY(ns, m) TORCH_LIBRARY(ns, m)
#define RS_MR_LIBRARY_IMPL(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)

RS_MR_LIBRARY(RS_MR_NS, m)
{
    m.def(
        "fold(Tensor local, int shard_base, int vocab, float multiplier, float inv_cap, float cap, "
        "Tensor temperatures, Tensor seeds, Tensor offsets, Tensor ids, Tensor q, Tensor valid, Tensor draft, "
        "Tensor? slots, Tensor? pad, int dummy_slot, int chunks, int screen, Tensor(a!) partials, Tensor(b!) words, "
        "Tensor? top_ks=None, Tensor? top_ps=None, Tensor? min_ps=None, int kcap=0) -> ()");
    m.def(
        "collect(Tensor local, int shard_base, int vocab, float multiplier, float inv_cap, float cap, "
        "Tensor temperatures, Tensor seeds, Tensor offsets, Tensor ids, Tensor q, Tensor valid, Tensor draft, "
        "Tensor? slots, Tensor? pad, int dummy_slot, Tensor? top_ks, Tensor? top_ps, Tensor? min_ps, int kcap, "
        "Tensor gathered, Tensor(a!) out) -> ()");
    m.def(
        "decide(Tensor gathered, int vocab, Tensor ids, Tensor q, Tensor valid, Tensor draft, Tensor? slots, "
        "Tensor? pad, int dummy_slot, Tensor seeds, Tensor offsets, Tensor? top_ks, Tensor? top_ps, Tensor? min_ps, Tensor? force_ua, "
        "int mask_tail, Tensor(a!) out_tokens, Tensor(b!) emit, Tensor(c!)? row_info, Tensor(d!)? counters, "
        "Tensor? gathered2=None, int kcap=0, Tensor(e!)? filt_info=None) -> ()");
    m.def("constants() -> int[]", &constants);
    m.def("self_test(float multiplier, float inv_cap, float cap, int device) -> Tensor", &selfTest);
    m.def("weights(Tensor local, float multiplier, float inv_cap, float cap, Tensor temperatures, Tensor M) -> Tensor");
}

RS_MR_LIBRARY_IMPL(RS_MR_NS, CUDA, m)
{
    m.impl("fold", &fold);
    m.impl("collect", &collect);
    m.impl("decide", &decide);
    m.impl("weights", &weights);
}
