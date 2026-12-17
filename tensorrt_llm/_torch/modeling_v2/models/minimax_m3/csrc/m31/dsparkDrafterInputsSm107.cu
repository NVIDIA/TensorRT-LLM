/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// The DSpark / DFlash drafter's step inputs (ops/dspark/dspark_drafter_inputs): CUDA C++ replacement of its
// former Triton kernels (NO TRITON in served paths), bit for bit. Measured (on
// R1): EXACT on every input class (table dtypes, odd row widths, int32 / int64 indices, invalid bonus ids, the refresh
// plane incl. non-power-of-two and > 2^31 divisors); 4 warps + PDL = median -0.19 us / call vs the Triton kernel.
// Grid (n, blockSize [+ 1 refresh plane], Z chunks): a copy CTA moves blockDim units, one per thread, in the widest
// unit the alignment allows; mask rows copy without the accepted-token chain; the table row CTA issues the slot ->
// ctxLen chain beside nacc -> accepted; CTA (r, 0, 0) writes r's scalars. The refresh plane decodes int32 offsets in
// int32 (a power-of-two divisor by shift; a divisor > 2^31 - 1 gives 0), counts per row in chunk 0 with its loads
// issued together with its decode loads, and STORES counts[r].

#include "minimax_m3/csrc/m31/dsparkDrafterInputsSm107.h"
#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <type_traits>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace minimaxM31
{

namespace
{
constexpr int kMaxWarps = 8;
constexpr int kRefItems = 8; // refresh decode entries per thread
constexpr int kCnt = 32;     // refresh count entries per thread per pass (chunk 0)

struct InArgs
{
    void const* acc;
    int acc_i64;
    int64_t acc_stride;
    void const* nacc;
    int nacc_i64;
    int64_t const* slots;
    int64_t const* ctx_len;
    int64_t max_ctx;
    unsigned char const* table;
    unsigned char const* mask;
    int64_t* bonus;
    int64_t* qpos;
    int64_t* cpos;
    unsigned char* noise;
    int64_t row_bytes;
    int64_t vocab;
    int bq;
    int kp1;
    // refresh plane (refresh != 0)
    int refresh;
    void const* src;
    int src_i64;
    int64_t src_stride_row, src_stride_col;
    int32_t* tables;
    int64_t tables_stride;
    int64_t* counts;
    int width;
    int64_t divisor;
    int shift; // log2(divisor) for a power of two (31 for an int32 source with divisor > 2^31 - 1), else -1
};

__device__ __forceinline__ int64_t ld_i(void const* p, int i64, int64_t idx)
{
    return i64 ? static_cast<int64_t const*>(p)[idx] : static_cast<int64_t>(static_cast<int32_t const*>(p)[idx]);
}

template <typename T>
__device__ __forceinline__ int32_t decode(T v, int shift, T divisor)
{
    T const c = v > 0 ? v : T(0);
    if (shift >= 0)
        return static_cast<int32_t>(c >> shift);
    using UT = typename std::conditional<sizeof(T) == 8, uint64_t, uint32_t>::type;
    return static_cast<int32_t>(static_cast<T>(static_cast<UT>(c) / static_cast<UT>(divisor)));
}

template <typename T>
__device__ void refresh_chunk_t(InArgs const& a, int64_t r, int z)
{
    __shared__ int32_t warp_cnt[kMaxWarps];
    int const nthr = blockDim.x;
    int const tid = threadIdx.x;
    T const* srow = static_cast<T const*>(a.src) + r * a.src_stride_row;
    int32_t* trow = a.tables + r * a.tables_stride;
    T const divisor = static_cast<T>(a.shift >= 0 ? 1 : a.divisor);
    int const chunk = nthr * kRefItems;
    int const c0 = z * chunk;
    bool const counter = z == 0;
    T v[kRefItems];
#pragma unroll
    for (int i = 0; i < kRefItems; ++i)
    {
        int const o = c0 + i * nthr + tid;
        v[i] = o < a.width ? srow[static_cast<int64_t>(o) * a.src_stride_col] : T(-1);
    }
    T w[kCnt];
    if (counter)
    {
#pragma unroll
        for (int i = 0; i < kCnt; ++i)
        {
            int const o = chunk + i * nthr + tid;
            w[i] = o < a.width ? srow[static_cast<int64_t>(o) * a.src_stride_col] : T(-1);
        }
    }
#pragma unroll
    for (int i = 0; i < kRefItems; ++i)
    {
        int const o = c0 + i * nthr + tid;
        if (o < a.width)
            trow[o] = decode(v[i], a.shift, divisor);
    }
    if (!counter)
        return;
    int32_t cnt = 0;
#pragma unroll
    for (int i = 0; i < kRefItems; ++i)
        cnt += v[i] >= 0 ? 1 : 0;
#pragma unroll
    for (int i = 0; i < kCnt; ++i)
        cnt += w[i] >= 0 ? 1 : 0;
    for (int base = chunk + nthr * kCnt; base < a.width; base += nthr * kCnt)
    {
#pragma unroll
        for (int i = 0; i < kCnt; ++i)
        {
            int const o = base + i * nthr + tid;
            w[i] = o < a.width ? srow[static_cast<int64_t>(o) * a.src_stride_col] : T(-1);
        }
#pragma unroll
        for (int i = 0; i < kCnt; ++i)
            cnt += w[i] >= 0 ? 1 : 0;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        cnt += __shfl_xor_sync(0xffffffffu, cnt, off);
    if ((tid & 31) == 0)
        warp_cnt[tid >> 5] = cnt;
    __syncthreads();
    if (tid == 0)
    {
        int32_t total = 0;
        for (int w2 = 0; w2 < (nthr >> 5); ++w2)
            total += warp_cnt[w2];
        a.counts[r] = static_cast<int64_t>(total);
    }
}

template <typename U>
__global__ void __launch_bounds__(32 * kMaxWarps) dspark_inputs_kernel(InArgs a)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    int64_t const r = blockIdx.x;
    int const j = blockIdx.y;
    int const z = blockIdx.z;
    if (a.refresh && j == a.bq)
    {
        int const chunk = blockDim.x * kRefItems;
        int const ref_chunks = a.width > 0 ? (a.width + chunk - 1) / chunk : 1;
        if (z < ref_chunks)
        {
            if (a.src_i64)
                refresh_chunk_t<int64_t>(a, r, z);
            else
                refresh_chunk_t<int32_t>(a, r, z);
        }
        return;
    }
    int64_t const units = a.row_bytes / static_cast<int64_t>(sizeof(U));
    int64_t const u = static_cast<int64_t>(z) * blockDim.x + threadIdx.x;
    bool const scalars = j == 0 && z == 0;
    if (static_cast<int64_t>(z) * blockDim.x >= units && !scalars)
        return; // a chunk past this row's units
    U* dst = reinterpret_cast<U*>(a.noise + (r * a.bq + j) * a.row_bytes);
    if (j > 0)
    {
        // a mask row: no dependency on the request's accepted tokens
        if (u < units)
            dst[u] = reinterpret_cast<U const*>(a.mask)[u];
        return;
    }
    // j == 0: both chains in flight together (slot -> ctx_len only on the scalar CTA)
    int64_t const slot = scalars ? a.slots[r] : 0;
    int64_t const nacc = ld_i(a.nacc, a.nacc_i64, r);
    int64_t const ctx = scalars ? a.ctx_len[slot] : 0;
    int64_t const k = nacc - 1 > 0 ? nacc - 1 : 0;
    int64_t const bonus = ld_i(a.acc, a.acc_i64, r * a.acc_stride + k);
    if (u < units)
    {
        bool const valid = bonus >= 0 && bonus < a.vocab;
        dst[u] = valid ? reinterpret_cast<U const*>(a.table + bonus * a.row_bytes)[u] : U{};
    }
    if (scalars)
    {
        int64_t now = ctx + nacc;
        now = now < a.max_ctx ? now : a.max_ctx;
        if (threadIdx.x == 0)
            a.bonus[r] = bonus;
        for (int q = threadIdx.x; q < a.bq; q += blockDim.x)
            a.qpos[r * a.bq + q] = now + q;
        for (int c = threadIdx.x; c < a.kp1; c += blockDim.x)
            a.cpos[r * a.kp1 + c] = ctx + c;
    }
}

template <typename U>
int launch_t(InArgs const& a, int n, int pdl, int wpc, void* stream)
{
    int const thr = 32 * wpc;
    int64_t const units = a.row_bytes / static_cast<int64_t>(sizeof(U));
    int z = static_cast<int>((units + thr - 1) / thr);
    if (z < 1)
        z = 1;
    if (a.refresh)
    {
        int const ref = a.width > 0 ? (a.width + thr * kRefItems - 1) / (thr * kRefItems) : 1;
        z = z > ref ? z : ref;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n, a.bq + (a.refresh ? 1 : 0), z);
    cfg.blockDim = dim3(thr);
    cfg.stream = static_cast<cudaStream_t>(stream);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return static_cast<int>(cudaLaunchKernelEx(&cfg, dspark_inputs_kernel<U>, a));
}

int pick_and_launch(InArgs const& a, int n, int pdl, int wpc, void* stream)
{
    uintptr_t const al = reinterpret_cast<uintptr_t>(a.table) | reinterpret_cast<uintptr_t>(a.mask)
        | reinterpret_cast<uintptr_t>(a.noise) | static_cast<uintptr_t>(a.row_bytes);
    if ((al & 15) == 0)
        return launch_t<uint4>(a, n, pdl, wpc, stream);
    if ((al & 7) == 0)
        return launch_t<uint2>(a, n, pdl, wpc, stream);
    if ((al & 3) == 0)
        return launch_t<uint32_t>(a, n, pdl, wpc, stream);
    if ((al & 1) == 0)
        return launch_t<uint16_t>(a, n, pdl, wpc, stream);
    return launch_t<uint8_t>(a, n, pdl, wpc, stream);
}

int pow2_shift(int64_t d)
{
    if (d <= 0 || (d & (d - 1)) != 0)
        return -1;
    int s = 0;
    while ((int64_t(1) << s) != d)
        ++s;
    return s;
}

InArgs base_args(void const* acc, int acc_i64, int64_t acc_stride, void const* nacc, int nacc_i64, void const* slots,
    void const* ctx_len, int64_t max_ctx, void const* table, void const* mask, void* bonus, void* qpos, void* cpos,
    void* noise, int64_t row_bytes, int64_t vocab, int bq, int kp1)
{
    InArgs a = {};
    a.acc = acc;
    a.acc_i64 = acc_i64;
    a.acc_stride = acc_stride;
    a.nacc = nacc;
    a.nacc_i64 = nacc_i64;
    a.slots = static_cast<int64_t const*>(slots);
    a.ctx_len = static_cast<int64_t const*>(ctx_len);
    a.max_ctx = max_ctx;
    a.table = static_cast<unsigned char const*>(table);
    a.mask = static_cast<unsigned char const*>(mask);
    a.bonus = static_cast<int64_t*>(bonus);
    a.qpos = static_cast<int64_t*>(qpos);
    a.cpos = static_cast<int64_t*>(cpos);
    a.noise = static_cast<unsigned char*>(noise);
    a.row_bytes = row_bytes;
    a.vocab = vocab;
    a.bq = bq;
    a.kp1 = kp1;
    a.shift = -1;
    return a;
}
} // namespace

namespace
{
constexpr int kLaunchWarps = 4; // the measured variant (p1w4)

// The step bookkeeping the scalar CTA of dspark_inputs_bk_kernel runs beside the inputs (see the header).
struct BkArgs
{
    int64_t* ctx_len; // the lengths the refresh updates (InArgs::ctx_len, writable)
    bool const* stored;
    void const* pos;
    int pos_i64;
    int64_t num_ctx_tokens;
    int64_t pos_stride;
    int64_t max_ctx;
    int64_t num_slots;
    void* kv_lens;  // nullptr: no KV-length rewind
    int kv_i64;
    void* rewind;   // num_accepted's dtype
    void* seq_lens; // nullptr: no sequence-length store
    int seq_i64;
    int64_t seq_value;
};

// Request r's context length as the inputs read it after the refresh: the refresh walks the requests in order, so a
// slot ends with the value of the LAST request naming it (a negative slot counts from the end; one outside [-S, S) is
// skipped). The CTA finds that request, stores the value when it is r, and returns what ctxLen[raw] then holds: the
// refreshed value for an in-range raw slot, else the raw entry (no refresh writes there). Every thread of the CTA calls
// this (barriers inside).
__device__ __forceinline__ int64_t refreshed_ctx_len(InArgs const& a, BkArgs const& b, int64_t r, int64_t raw)
{
    __shared__ int s_last;
    __shared__ int64_t s_pos;
    int64_t const num_slots = b.num_slots;
    int64_t const s = raw < 0 ? raw + num_slots : raw;
    bool const valid = s >= 0 && s < num_slots;
    int64_t const old = a.ctx_len[raw];
    bool const st = valid && b.stored[s];
    if (threadIdx.x == 0)
        s_last = -1;
    __syncthreads();
    int best = -1;
    int64_t best_pos = 0;
    if (valid)
    {
        int const n = static_cast<int>(gridDim.x);
        for (int g = static_cast<int>(r) + static_cast<int>(threadIdx.x); g < n; g += static_cast<int>(blockDim.x))
        {
            int64_t v = a.slots[g];
            v = v < 0 ? v + num_slots : v;
            int64_t const p = ld_i(b.pos, b.pos_i64, b.num_ctx_tokens + b.pos_stride * g);
            if (v == s)
            {
                best = g;
                best_pos = p;
            }
        }
        if (best >= 0)
            atomicMax(&s_last, best);
    }
    __syncthreads();
    int const last = s_last;
    if (best >= 0 && best == last)
        s_pos = best_pos;
    __syncthreads();
    if (!st)
        return old;
    int64_t const p = s_pos;
    int64_t const now = p < b.max_ctx ? p : b.max_ctx;
    if (threadIdx.x == 0 && last == r)
        b.ctx_len[s] = now;
    return raw == s ? now : old;
}

template <typename U>
__global__ void __launch_bounds__(32 * kMaxWarps) dspark_inputs_bk_kernel(InArgs a, BkArgs b)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    int64_t const r = blockIdx.x;
    int const j = blockIdx.y;
    int const z = blockIdx.z;
    int64_t const units = a.row_bytes / static_cast<int64_t>(sizeof(U));
    int64_t const u = static_cast<int64_t>(z) * blockDim.x + threadIdx.x;
    bool const scalars = j == 0 && z == 0;
    if (static_cast<int64_t>(z) * blockDim.x >= units && !scalars)
        return;
    U* dst = reinterpret_cast<U*>(a.noise + (r * a.bq + j) * a.row_bytes);
    if (j > 0)
    {
        if (u < units)
            dst[u] = reinterpret_cast<U const*>(a.mask)[u];
        return;
    }
    int64_t const nacc = ld_i(a.nacc, a.nacc_i64, r);
    int64_t const k = nacc - 1 > 0 ? nacc - 1 : 0;
    int64_t const bonus = ld_i(a.acc, a.acc_i64, r * a.acc_stride + k);
    if (u < units)
    {
        bool const valid = bonus >= 0 && bonus < a.vocab;
        dst[u] = valid ? reinterpret_cast<U const*>(a.table + bonus * a.row_bytes)[u] : U{};
    }
    if (!scalars)
        return;
    int64_t const ctx = refreshed_ctx_len(a, b, r, a.slots[r]);
    int64_t now = ctx + nacc;
    now = now < a.max_ctx ? now : a.max_ctx;
    if (threadIdx.x == 0)
        a.bonus[r] = bonus;
    for (int q = threadIdx.x; q < a.bq; q += blockDim.x)
        a.qpos[r * a.bq + q] = now + q;
    for (int c = threadIdx.x; c < a.kp1; c += blockDim.x)
        a.cpos[r * a.kp1 + c] = ctx + c;
    if (threadIdx.x == blockDim.x - 1 && b.kv_lens != nullptr)
    {
        // Two's-complement int64 arithmetic stored in each buffer's width, as the in-tree lines compute it.
        uint64_t const rw = uint64_t{1} - static_cast<uint64_t>(nacc);
        if (a.nacc_i64)
            static_cast<int64_t*>(b.rewind)[r] = static_cast<int64_t>(rw);
        else
            static_cast<int32_t*>(b.rewind)[r] = static_cast<int32_t>(static_cast<uint32_t>(rw));
        if (b.kv_i64)
        {
            int64_t* kv = static_cast<int64_t*>(b.kv_lens) + r;
            *kv = static_cast<int64_t>(static_cast<uint64_t>(*kv) + 1);
        }
        else
        {
            int32_t* kv = static_cast<int32_t*>(b.kv_lens) + r;
            *kv = static_cast<int32_t>(static_cast<uint32_t>(*kv) + 1u);
        }
    }
    if (threadIdx.x == 32 % blockDim.x && b.seq_lens != nullptr)
    {
        if (b.seq_i64)
            static_cast<int64_t*>(b.seq_lens)[r] = b.seq_value;
        else
            static_cast<int32_t*>(b.seq_lens)[r] = static_cast<int32_t>(b.seq_value);
    }
}

template <typename U>
int launch_bk_t(InArgs const& a, BkArgs const& b, int n, int wpc, void* stream)
{
    int const thr = 32 * wpc;
    int64_t const units = a.row_bytes / static_cast<int64_t>(sizeof(U));
    int z = static_cast<int>((units + thr - 1) / thr);
    if (z < 1)
        z = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n, a.bq, z);
    cfg.blockDim = dim3(thr);
    cfg.stream = static_cast<cudaStream_t>(stream);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return static_cast<int>(cudaLaunchKernelEx(&cfg, dspark_inputs_bk_kernel<U>, a, b));
}

int pick_and_launch_bk(InArgs const& a, BkArgs const& b, int n, int wpc, void* stream)
{
    uintptr_t const al = reinterpret_cast<uintptr_t>(a.table) | reinterpret_cast<uintptr_t>(a.mask)
        | reinterpret_cast<uintptr_t>(a.noise) | static_cast<uintptr_t>(a.row_bytes);
    if ((al & 15) == 0)
        return launch_bk_t<uint4>(a, b, n, wpc, stream);
    if ((al & 7) == 0)
        return launch_bk_t<uint2>(a, b, n, wpc, stream);
    if ((al & 3) == 0)
        return launch_bk_t<uint32_t>(a, b, n, wpc, stream);
    if ((al & 1) == 0)
        return launch_bk_t<uint16_t>(a, b, n, wpc, stream);
    return launch_bk_t<uint8_t>(a, b, n, wpc, stream);
}
} // namespace

void invokeDsparkDrafterInputs(void const* accepted, bool acceptedIs64, int64_t acceptedStride, void const* nacc,
    bool naccIs64, int64_t const* slots, int64_t const* ctxLen, int64_t maxCtx, void const* table, void const* maskRow,
    int64_t* bonus, int64_t* qpos, int64_t* cpos, void* noise, int64_t rowBytes, int64_t vocab, int32_t n,
    int32_t blockSize, int32_t tokensPerRequest, cudaStream_t stream)
{
    if (n <= 0)
        return;
    TLLM_CHECK_WITH_INFO(blockSize >= 1 && tokensPerRequest >= 1 && rowBytes >= 0, "dspark drafter inputs: bad sizes");
    InArgs a = base_args(accepted, acceptedIs64 ? 1 : 0, acceptedStride, nacc, naccIs64 ? 1 : 0, slots, ctxLen, maxCtx,
        table, maskRow, bonus, qpos, cpos, noise, rowBytes, vocab, blockSize, tokensPerRequest);
    TLLM_CUDA_CHECK(static_cast<cudaError_t>(pick_and_launch(a, n, 1, kLaunchWarps, stream)));
}

void invokeDsparkDrafterInputsRefresh(void const* accepted, bool acceptedIs64, int64_t acceptedStride, void const* nacc,
    bool naccIs64, int64_t const* slots, int64_t const* ctxLen, int64_t maxCtx, void const* table, void const* maskRow,
    int64_t* bonus, int64_t* qpos, int64_t* cpos, void* noise, int64_t rowBytes, int64_t vocab, int32_t n,
    int32_t blockSize, int32_t tokensPerRequest, void const* src, bool srcIs64, int64_t srcStrideRow,
    int64_t srcStrideCol, int32_t* tables, int64_t tablesStride, int64_t* counts, int32_t width, int64_t divisor,
    cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(
        n >= 1 && blockSize >= 1 && tokensPerRequest >= 1 && rowBytes >= 0 && divisor >= 1 && width >= 0,
        "dspark drafter inputs + refresh: bad sizes");
    InArgs a = base_args(accepted, acceptedIs64 ? 1 : 0, acceptedStride, nacc, naccIs64 ? 1 : 0, slots, ctxLen, maxCtx,
        table, maskRow, bonus, qpos, cpos, noise, rowBytes, vocab, blockSize, tokensPerRequest);
    a.refresh = 1;
    a.src = src;
    a.src_i64 = srcIs64 ? 1 : 0;
    a.src_stride_row = srcStrideRow;
    a.src_stride_col = srcStrideCol;
    a.tables = tables;
    a.tables_stride = tablesStride;
    a.counts = counts;
    a.width = width;
    a.divisor = divisor;
    a.shift = pow2_shift(divisor);
    if (!srcIs64 && divisor > 2147483647LL)
        a.shift = 31; // every clamped int32 value < 2^31 <= divisor: quotient 0, as the int64 decode
    TLLM_CUDA_CHECK(static_cast<cudaError_t>(pick_and_launch(a, n, 1, kLaunchWarps, stream)));
}

void invokeDsparkDrafterInputsBookkeep(void const* accepted, bool acceptedIs64, int64_t acceptedStride,
    void const* nacc, bool naccIs64, int64_t const* slots, int64_t* ctxLen, int64_t maxCtx, void const* table,
    void const* maskRow, int64_t* bonus, int64_t* qpos, int64_t* cpos, void* noise, int64_t rowBytes, int64_t vocab,
    int32_t n, int32_t blockSize, int32_t tokensPerRequest, bool const* stored, int64_t numSlots,
    void const* positionIds, bool posIs64, int64_t numCtxTokens, int64_t posStride, int64_t refreshMaxCtx, void* kvLens,
    bool kvIs64, void* rewind, void* seqLens, bool seqIs64, int64_t seqValue, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(n >= 1 && blockSize >= 1 && tokensPerRequest >= 1 && rowBytes >= 0 && numSlots >= 1
            && (kvLens == nullptr || rewind != nullptr),
        "dspark drafter inputs + bookkeeping: bad sizes");
    InArgs a = base_args(accepted, acceptedIs64 ? 1 : 0, acceptedStride, nacc, naccIs64 ? 1 : 0, slots, ctxLen, maxCtx,
        table, maskRow, bonus, qpos, cpos, noise, rowBytes, vocab, blockSize, tokensPerRequest);
    BkArgs b = {};
    b.ctx_len = ctxLen;
    b.stored = stored;
    b.pos = positionIds;
    b.pos_i64 = posIs64 ? 1 : 0;
    b.num_ctx_tokens = numCtxTokens;
    b.pos_stride = posStride;
    b.max_ctx = refreshMaxCtx;
    b.num_slots = numSlots;
    b.kv_lens = kvLens;
    b.kv_i64 = kvIs64 ? 1 : 0;
    b.rewind = rewind;
    b.seq_lens = seqLens;
    b.seq_i64 = seqIs64 ? 1 : 0;
    b.seq_value = seqValue;
    TLLM_CUDA_CHECK(static_cast<cudaError_t>(pick_and_launch_bk(a, b, n, kLaunchWarps, stream)));
}

} // namespace minimaxM31
} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
