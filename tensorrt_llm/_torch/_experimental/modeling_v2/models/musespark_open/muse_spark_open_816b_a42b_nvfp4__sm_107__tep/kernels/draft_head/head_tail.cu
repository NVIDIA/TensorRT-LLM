/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The DFlash 2 draft head's tail after the vocab-sharded LM-head GEMM, for B requests (``head_tail.py``).
 *
 * The served chain after the draft LM head of a B-request draft step is ``draft_shard_topk`` (Triton, with the
 * drafter transform's canonical-key table) -> the MNNVL FP32 all-reduce of the packed key halves -> the selector's
 * ``hidden_projection`` (cuBLAS) -> ``draft_topk_merge`` (Triton, with the transform's values table) -> the TF32
 * einsum (cuBLAS) -> ``draft_path_sample``. Here the first two and the merge are two launches:
 *
 * * ``htSelectPublishKernel`` (one CTA per (row, 4096-column chunk), rows = B x K): ``dr_draft_tail.cu``'s select
 *   (``draft_shard_topk``'s keys and per-chunk top 16, the same set in the same order), plus the CANON branch of
 *   ``draft_shard_topk``: a key16 outside the identity band ``[canon_lo, canon_hi]`` of an in-shard column is replaced
 *   by ``canon[key16]``. The 16 keys are published to every rank (one-shot multicast LL pairs, below) instead of
 *   being all-reduced as FP32 halves.
 * * ``htMergeKernel`` (``kMergeParts`` = 4 CTAs per row): ``dr_draft_tail.cu``'s merge for row ``b * K + t``
 *   (request ``b``'s gate rows and anchor id); every CTA of a row polls and selects, part ``p`` writes the operands of
 *   candidates ``4p .. 4p + 3`` (part 0 also ids and unary), plus the TRANSFORM branch of ``draft_topk_merge``: the unary value of a candidate is
 *   ``values[key16]`` of its (canonical) key. Integer selection, torch's arrangement and bitonic network, exact
 *   products: ids, unary and the einsum operands equal the Triton merge's bit for bit.
 *
 * Transport and epochs: ``dr_draft_tail.cu``'s (LL pairs ``(epoch << 32) | key`` at ``row * world * keysPerRank + rank
 * * keysPerRank + chunk * 16 + j`` of the area of the call's epoch parity; relaxed system-scope 16-byte polls). The
 * area is sized for the largest row count and the layout of a row does not depend on B. Every select CTA (row, chunk)
 * and each merge CTA (row, part) keep their own counter, indexed by the global row, and run on exactly the calls
 * whose B x K covers the row; every rank runs the same calls, so all CTAs that exchange a row agree on its epoch, and
 * the parity argument of ``dr_draft_tail.cu`` holds row by row.
 *
 * PDL: the select kernel waits before its first global access and releases the merge after its publish. The merge
 * reads its counter, the gate, the anchor ids, the codebooks and the values table before its wait (each final
 * before the select kernel passed its own wait: the caller joins the gate's producer before the select launch),
 * polls, then waits for the select grid before any global store.
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>
#include <optional>

namespace
{

//! Candidates kept per chunk and per block position (``selector_top_k``).
constexpr int kTopK = 16;
//! Columns per select CTA (``draft_shard_topk``'s ``CHUNK``).
constexpr int kChunk = 4096;
constexpr int kSelectThreads = 256;
constexpr int kSelectWarps = kSelectThreads / 32;
constexpr int kColumnsPerThread = kChunk / kSelectThreads;
static_assert(kColumnsPerThread == 16, "the select kernel loads two 16-byte vectors per thread");
//! Selector rank (codebook columns): one merge thread per column.
constexpr int kRankDim = 256;
constexpr int kMergeThreads = kRankDim;
constexpr int kMaxWorld = 8;
//! A shard of at most 65536 columns has at most 16 chunks.
constexpr int kMaxKeysPerRank = 16 * kTopK;
//! Rows (B x K) of one call: up to 64 requests at K = 7 (the merge's grid is one CTA per row).
constexpr int kMaxRows = 448;
//! Merge CTAs per row: each selects the row's candidates and writes the operands of kTopK / kMergeParts of them.
constexpr int kMergeParts = 4;
constexpr int kPartCandidates = 16 / kMergeParts;
//! ``torch.topk``'s bitonic slots for k <= 32.
constexpr int kSlots = 32;
//! Area vectors (two 64-bit elements) one merge thread polls at most.
constexpr int kPollPerThread = kMaxWorld * kMaxKeysPerRank / 2 / kMergeThreads;
constexpr int32_t kEmptyKey = INT32_MIN;
constexpr unsigned kFullMask = 0xFFFFFFFFu;

__device__ __forceinline__ void gridDependencyWait()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void launchDependents()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ unsigned long long globalTimer()
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void pollPair(uint64_t address, unsigned long long& a, unsigned long long& b)
{
    asm volatile("ld.relaxed.sys.global.v2.b64 {%0, %1}, [%2];" : "=l"(a), "=l"(b) : "l"(address) : "memory");
}

__device__ __forceinline__ void publishPair(uint64_t address, unsigned long long a, unsigned long long b)
{
    asm volatile("st.global.v2.b64 [%0], {%1, %2};" ::"l"(address), "l"(a), "l"(b) : "memory");
}

__device__ __forceinline__ float bf16Bits(uint16_t bits)
{
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// ---- sorted top-16 lists, largest first (a sorting network and bitonic merges) ----

template <typename T>
__device__ __forceinline__ void orderDescending(T& a, T& b)
{
    T const hi = a > b ? a : b;
    T const lo = a > b ? b : a;
    a = hi;
    b = lo;
}

//! Sort 16 values largest first (bitonic sorting network).
template <typename T>
__device__ __forceinline__ void sort16(T (&v)[kTopK])
{
#pragma unroll
    for (int k = 2; k <= kTopK; k <<= 1)
    {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1)
        {
#pragma unroll
            for (int i = 0; i < kTopK; ++i)
            {
                int const l = i ^ j;
                if (l > i)
                {
                    if ((i & k) == 0)
                    {
                        orderDescending(v[i], v[l]);
                    }
                    else
                    {
                        orderDescending(v[l], v[i]);
                    }
                }
            }
        }
    }
}

//! ``v`` := the 16 largest of ``v`` and ``p`` (both sorted largest first), sorted largest first.
template <typename T>
__device__ __forceinline__ void mergeTop16(T (&v)[kTopK], T const (&p)[kTopK])
{
#pragma unroll
    for (int i = 0; i < kTopK; ++i)
    {
        T const q = p[kTopK - 1 - i];
        v[i] = v[i] > q ? v[i] : q;
    }
    // ``v`` is now bitonic and holds the 16 largest of the union; the half cleaners sort it.
#pragma unroll
    for (int j = kTopK >> 1; j > 0; j >>= 1)
    {
#pragma unroll
        for (int i = 0; i < kTopK; ++i)
        {
            int const l = i ^ j;
            if (l > i)
            {
                orderDescending(v[i], v[l]);
            }
        }
    }
}

//! Merge every lane's list with its partners' over the lanes ``1 .. width - 1`` apart: the group's top 16.
template <typename T>
__device__ __forceinline__ void mergeAcrossLanes(T (&v)[kTopK], int width)
{
    for (int m = 1; m < width; m <<= 1)
    {
        T p[kTopK];
#pragma unroll
        for (int i = 0; i < kTopK; ++i)
        {
            p[i] = __shfl_xor_sync(kFullMask, v[i], m);
        }
        mergeTop16(v, p);
    }
}


// ---- merge helpers (dr_draft_tail.cu) ----

//! fp32 value of a 16-bit radix key (``draft_topk_merge``'s ``_decode_value``).
__device__ __forceinline__ float decodeKey16(long long key)
{
    uint32_t const k = static_cast<uint32_t>(key) & 0xFFFFu;
    uint32_t const bits = (k & 0x8000u) != 0 ? (k ^ 0x8000u) : (k ^ 0xFFFFu);
    return __uint_as_float(bits << 16);
}

//! One ``bitonicSwap`` round of torch's ``bitonicSort`` over 32 slots, slot ``lane`` in ``s`` (``_bitonic_step``).
template <int kStride, int kSize, bool kFinal>
__device__ __forceinline__ long long bitonicStep(long long s, int lane)
{
    long long const other = __shfl_xor_sync(kFullMask, s, kStride);
    bool const lowSide = (lane & kStride) == 0;
    long long const a = lowSide ? s : other;
    long long const b = lowSide ? other : s;
    int const pos = lane & ~kStride;
    bool const flag = kFinal ? false : ((pos & kSize) != 0);
    float const fa = decodeKey16(a);
    float const fb = decodeKey16(b);
    bool const greater = ((fa != fa) && (fb == fb)) || (fa > fb);
    bool const swap = (greater && a >= 0) || (b < 0);
    bool const exchange = swap == flag;
    long long const low = exchange ? b : a;
    long long const high = exchange ? a : b;
    return lowSide ? low : high;
}


// ---- select + publish (draft_shard_topk's keys of every request's rows, with its canonical-key table) ----

struct SelectParams
{
    uint16_t const* logits; // [rows][rowStride] BF16 bits
    int64_t rowStride;      // elements
    int shard;
    int chunks;
    uint64_t mcArea;    // multicast address of the two areas
    uint64_t areaBytes; // bytes of one area
    uint32_t* counters; // [rows * chunks]
    int rank;
    int world;
    int keysPerRank;
    int32_t const* canon; // [65536] or nullptr
    int canonLo;
    int canonHi;
};

__global__ void __launch_bounds__(kSelectThreads, 1) htSelectPublishKernel(SelectParams const p)
{
    __shared__ int32_t sWarpTop[kSelectWarps][kTopK];
    __shared__ int32_t sTop[kTopK];
    __shared__ uint32_t sEpoch;
    gridDependencyWait();
    int const row = blockIdx.x / p.chunks;
    int const chunk = blockIdx.x - row * p.chunks;
    int const lane = threadIdx.x % 32;
    int const warp = threadIdx.x / 32;
    if (threadIdx.x == 0)
    {
        sEpoch = p.counters[blockIdx.x] + 1u;
    }

    // This thread's 16 columns (two 16-byte vectors; the shard is a whole number of 8-column vectors).
    int const local0 = chunk * kChunk + threadIdx.x * kColumnsPerThread;
    uint16_t const* src = p.logits + static_cast<int64_t>(row) * p.rowStride + local0;
    bool const ok0 = local0 < p.shard;
    bool const ok1 = local0 + 8 < p.shard;
    uint4 v0 = make_uint4(0, 0, 0, 0);
    uint4 v1 = make_uint4(0, 0, 0, 0);
    if (ok0)
    {
        v0 = *reinterpret_cast<uint4 const*>(src);
    }
    if (ok1)
    {
        v1 = *reinterpret_cast<uint4 const*>(src + 8);
    }
    uint32_t const words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    int32_t key[kTopK];
#pragma unroll
    for (int e = 0; e < kTopK; ++e)
    {
        bool const in = e < 8 ? ok0 : ok1;
        uint32_t const bits = (words[e / 2] >> (16 * (e % 2))) & 0xFFFFu;
        uint32_t key16 = (bits & 0x8000u) != 0 ? (bits ^ 0xFFFFu) : (bits ^ 0x8000u);
        bool const isNan = (bits & 0x7F80u) == 0x7F80u && (bits & 0x7Fu) != 0;
        key16 = isNan ? 0xFFFFu : key16;
        // draft_shard_topk's CANON branch: only a key outside the identity band reads the table.
        if (p.canon != nullptr && in
            && (static_cast<int>(key16) < p.canonLo || static_cast<int>(key16) > p.canonHi))
        {
            key16 = static_cast<uint32_t>(__ldg(p.canon + key16));
        }
        uint32_t const local = static_cast<uint32_t>(local0 + e);
        uint32_t const packed = ((key16 ^ 0x8000u) << 16) | (0xFFFFu - local);
        key[e] = in ? static_cast<int32_t>(packed) : kEmptyKey;
    }
    sort16(key);
    mergeAcrossLanes(key, 32);
    if (lane == 0)
    {
#pragma unroll
        for (int i = 0; i < kTopK; ++i)
        {
            sWarpTop[warp][i] = key[i];
        }
    }
    __syncthreads();
    if (warp == 0)
    {
#pragma unroll
        for (int i = 0; i < kTopK; ++i)
        {
            key[i] = lane < kSelectWarps ? sWarpTop[lane][i] : kEmptyKey;
        }
        mergeAcrossLanes(key, kSelectWarps);
        if (lane == 0)
        {
#pragma unroll
            for (int i = 0; i < kTopK; ++i)
            {
                sTop[i] = key[i];
            }
        }
        __syncwarp();
        if (lane < kTopK / 2)
        {
            uint32_t const epoch = sEpoch;
            unsigned long long const tag = static_cast<unsigned long long>(epoch) << 32;
            uint64_t const element = (static_cast<uint64_t>(row) * p.world + p.rank) * p.keysPerRank
                + static_cast<uint64_t>(chunk) * kTopK + 2 * lane;
            uint64_t const address = p.mcArea + static_cast<uint64_t>(epoch & 1u) * p.areaBytes + element * 8u;
            publishPair(
                address, tag | static_cast<uint32_t>(sTop[2 * lane]), tag | static_cast<uint32_t>(sTop[2 * lane + 1]));
        }
    }
    launchDependents();
    if (threadIdx.x == 0)
    {
        p.counters[blockIdx.x] = sEpoch;
    }
}

// ---- merge (draft_topk_merge of B requests x K positions, with its values table) ----

struct MergeParams
{
    uint64_t ucArea; // this rank's copy of the two areas
    uint64_t areaBytes;
    uint32_t* counters; // [rows * kMergeParts]
    int world;
    int shard;
    int chunks;
    int keysPerRank;
    int positions;        // K
    uint16_t const* gate; // [B][K][256] BF16 bits
    int64_t gateStrideB;
    int64_t gateStrideK;
    void const* anchor; // [B] int32 or int64
    int anchorIs64;
    uint16_t const* predCodebook;
    int64_t predStride;
    uint16_t const* succCodebook;
    int64_t succStride;
    float const* values; // [65536] or nullptr (the drafter transform's table)
    int64_t* ids;        // [rows][16]
    float* unary;        // [rows][16]
    float* preds;        // [rows][16][256]
    float* succs;        // [rows][16][256]
    unsigned long long timeoutNs;
};

__global__ void __launch_bounds__(kMergeThreads, 1) htMergeKernel(MergeParams const p)
{
    __shared__ int32_t sKeys[kMaxWorld * kMaxKeysPerRank];
    __shared__ long long sChosen[kTopK];
    __shared__ long long sSlot[kSlots];
    __shared__ long long sIds[kTopK];
    __shared__ uint32_t sEpoch;
    int const row = blockIdx.x / kMergeParts;
    int const part = blockIdx.x - row * kMergeParts;
    int const b = row / p.positions;
    int const t = row - b * p.positions;
    int const d = threadIdx.x;
    int const lane = d % 32;
    int const warp = d / 32;
    if (d == 0)
    {
        sEpoch = p.counters[blockIdx.x] + 1u;
    }
    // Inputs that do not depend on the keys (final before the select kernel passed its wait).
    uint16_t const* gateRow = p.gate + static_cast<int64_t>(b) * p.gateStrideB;
    bool const hasNext = t + 1 < p.positions;
    float const gateNext = hasNext ? bf16Bits(gateRow[static_cast<int64_t>(t + 1) * p.gateStrideK + d]) : 0.0f;
    float gate0 = 0.0f;
    float pred0 = 0.0f;
    if (t == 0)
    {
        long long const anchor = p.anchorIs64 ? static_cast<long long const*>(p.anchor)[b]
                                              : static_cast<long long>(static_cast<int32_t const*>(p.anchor)[b]);
        gate0 = bf16Bits(gateRow[d]);
        pred0 = bf16Bits(p.predCodebook[anchor * p.predStride + d]);
    }
    __syncthreads();
    uint32_t const epoch = sEpoch;

    // Poll this row's keys of every rank: all vectors in flight together, then the stale ones again.
    int const elements = p.world * p.keysPerRank;
    int const vectors = elements / 2;
    uint64_t const rowBase = p.ucArea + static_cast<uint64_t>(epoch & 1u) * p.areaBytes
        + static_cast<uint64_t>(row) * static_cast<uint64_t>(elements) * 8u;
    unsigned long long lo[kPollPerThread];
    unsigned long long hi[kPollPerThread];
    uint32_t stale = 0;
#pragma unroll
    for (int k = 0; k < kPollPerThread; ++k)
    {
        int const v = d + k * kMergeThreads;
        lo[k] = 0;
        hi[k] = 0;
        if (v < vectors)
        {
            pollPair(rowBase + static_cast<uint64_t>(v) * 16u, lo[k], hi[k]);
            bool const old = static_cast<uint32_t>(lo[k] >> 32) != epoch || static_cast<uint32_t>(hi[k] >> 32) != epoch;
            stale |= old ? (1u << k) : 0u;
        }
    }
    if (stale != 0)
    {
        unsigned long long const start = globalTimer();
        while (stale != 0)
        {
            uint32_t const polled = stale;
            stale = 0;
#pragma unroll
            for (int k = 0; k < kPollPerThread; ++k)
            {
                if ((polled >> k) & 1u)
                {
                    int const v = d + k * kMergeThreads;
                    pollPair(rowBase + static_cast<uint64_t>(v) * 16u, lo[k], hi[k]);
                    bool const old
                        = static_cast<uint32_t>(lo[k] >> 32) != epoch || static_cast<uint32_t>(hi[k] >> 32) != epoch;
                    stale |= old ? (1u << k) : 0u;
                }
            }
            if (stale != 0 && p.timeoutNs != 0 && globalTimer() - start > p.timeoutNs)
            {
                __trap();
            }
        }
    }
#pragma unroll
    for (int k = 0; k < kPollPerThread; ++k)
    {
        int const v = d + k * kMergeThreads;
        if (v < vectors)
        {
            sKeys[2 * v] = static_cast<int32_t>(static_cast<uint32_t>(lo[k]));
            sKeys[2 * v + 1] = static_cast<int32_t>(static_cast<uint32_t>(hi[k]));
        }
    }
    // The select grid has completed before any store of this kernel.
    gridDependencyWait();
    __syncthreads();

    if (warp == 0)
    {
        // Selection over the ranks' chunk lists (each sorted largest first in the 64-bit order too):
        // list L = rank * chunks + chunk; lane l folds lists l, l + 32, ..., then the lanes merge.
        int const lists = p.world * p.chunks;
        long long v[kTopK];
#pragma unroll
        for (int i = 0; i < kTopK; ++i)
        {
            v[i] = -1;
        }
        for (int list = lane; list < lists; list += 32)
        {
            int const r = list / p.chunks;
            int const c = list - r * p.chunks;
            long long q[kTopK];
#pragma unroll
            for (int i = 0; i < kTopK; ++i)
            {
                int32_t const key = sKeys[r * p.keysPerRank + c * kTopK + i];
                long long const key16 = static_cast<long long>(((key >> 16) & 0xFFFF) ^ 0x8000);
                long long const vocab = static_cast<long long>(r) * p.shard + (0xFFFF - (key & 0xFFFF));
                q[i] = key != kEmptyKey ? ((key16 << 32) | (0xFFFFFFFFLL - vocab)) : -1;
            }
            mergeTop16(v, q);
        }
        mergeAcrossLanes(v, 32);
        if (lane == 0)
        {
#pragma unroll
            for (int i = 0; i < kTopK; ++i)
            {
                sChosen[i] = v[i];
            }
        }
        __syncwarp();
        // Arrangement: above the k-th value by ascending id, then equal to it by ascending id.
        if (lane < kTopK)
        {
            long long const kth16 = sChosen[kTopK - 1] >> 32;
            long long const chosen = sChosen[lane];
            long long const chosen16 = chosen >> 32;
            long long const chosenId = 0xFFFFFFFFLL - (chosen & 0xFFFFFFFFLL);
            long long const order = (static_cast<long long>(chosen16 == kth16) << 40) | chosenId;
            int position = 0;
#pragma unroll
            for (int i = 0; i < kTopK; ++i)
            {
                long long const other = sChosen[i];
                long long const otherOrder
                    = (static_cast<long long>((other >> 32) == kth16) << 40) | (0xFFFFFFFFLL - (other & 0xFFFFFFFFLL));
                position += otherOrder < order ? 1 : 0;
            }
            sSlot[position] = (chosenId << 16) | chosen16;
        }
        else
        {
            sSlot[lane] = -1;
        }
        __syncwarp();
        long long s = sSlot[lane];
        // torch's bitonicSort<32>: sizes 2..16 with the thread-index direction, then the final merge.
        s = bitonicStep<1, 2, false>(s, lane);
        s = bitonicStep<2, 4, false>(s, lane);
        s = bitonicStep<1, 4, false>(s, lane);
        s = bitonicStep<4, 8, false>(s, lane);
        s = bitonicStep<2, 8, false>(s, lane);
        s = bitonicStep<1, 8, false>(s, lane);
        s = bitonicStep<8, 16, false>(s, lane);
        s = bitonicStep<4, 16, false>(s, lane);
        s = bitonicStep<2, 16, false>(s, lane);
        s = bitonicStep<1, 16, false>(s, lane);
        s = bitonicStep<16, 0, true>(s, lane);
        s = bitonicStep<8, 0, true>(s, lane);
        s = bitonicStep<4, 0, true>(s, lane);
        s = bitonicStep<2, 0, true>(s, lane);
        s = bitonicStep<1, 0, true>(s, lane);
        if (lane < kTopK)
        {
            long long const id = s >> 16;
            sIds[lane] = id;
        }
        if (lane < kTopK && part == 0)
        {
            long long const id = s >> 16;
            p.ids[row * kTopK + lane] = id;
            // draft_topk_merge's TRANSFORM branch: the table's value of the (canonical) key; else the bf16 value.
            p.unary[row * kTopK + lane] = p.values != nullptr ? __ldg(p.values + (s & 0xFFFF)) : decodeKey16(s);
        }
    }
    __syncthreads();

    // Selector operands: this row's successors, the next row's predecessors (and row 0's from the anchor).
    // This part's candidates k = part * kPartCandidates + j.
    uint16_t succRaw[kPartCandidates];
    uint16_t predRaw[kPartCandidates];
#pragma unroll
    for (int j = 0; j < kPartCandidates; ++j)
    {
        long long const id = sIds[part * kPartCandidates + j];
        succRaw[j] = p.succCodebook[id * p.succStride + d];
        predRaw[j] = hasNext ? p.predCodebook[id * p.predStride + d] : static_cast<uint16_t>(0);
    }
#pragma unroll
    for (int j = 0; j < kPartCandidates; ++j)
    {
        int const k = part * kPartCandidates + j;
        int64_t const outRow = static_cast<int64_t>(row * kTopK + k) * kRankDim;
        p.succs[outRow + d] = bf16Bits(succRaw[j]);
        if (hasNext)
        {
            p.preds[outRow + kTopK * kRankDim + d] = __fmul_rn(bf16Bits(predRaw[j]), gateNext);
        }
        if (t == 0)
        {
            p.preds[outRow + d] = __fmul_rn(pred0, gate0);
        }
    }
    if (d == 0)
    {
        p.counters[blockIdx.x] = epoch;
    }
}

__global__ void htDryKernel() {}

cudaLaunchConfig_t launchConfig(int grid, int block, bool pdl, cudaLaunchAttribute* attribute)
{
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(grid);
    config.blockDim = dim3(block);
    config.dynamicSmemBytes = 0;
    config.stream = at::cuda::getCurrentCUDAStream();
    attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    config.attrs = attribute;
    config.numAttrs = 1;
    return config;
}

bool aligned(void const* pointer, uintptr_t bytes)
{
    return reinterpret_cast<uintptr_t>(pointer) % bytes == 0;
}

void selectPublishOp(at::Tensor const& logits, at::Tensor const& counters, int64_t mcArea, int64_t areaBytes,
    int64_t rank, int64_t world, std::optional<at::Tensor> const& canon, int64_t canonLo, int64_t canonHi, bool pdl,
    bool dry)
{
    c10::cuda::CUDAGuard guard(counters.device());
    cudaLaunchAttribute attribute[1];
    if (dry)
    {
        cudaLaunchConfig_t config = launchConfig(1, 32, pdl, attribute);
        C10_CUDA_CHECK(cudaLaunchKernelEx(&config, htDryKernel));
        return;
    }
    TORCH_CHECK(logits.is_cuda() && counters.is_cuda(), "draft head tail: CUDA tensors only");
    TORCH_CHECK(logits.scalar_type() == at::kBFloat16 && logits.dim() == 2 && logits.stride(1) == 1,
        "draft head tail: logits must be a [rows, shard] BF16 tensor with unit column stride");
    int64_t const rows = logits.size(0);
    int64_t const shard = logits.size(1);
    TORCH_CHECK(rows >= 1 && rows <= kMaxRows, "draft head tail: 1..", kMaxRows, " rows");
    TORCH_CHECK(shard >= kTopK && shard <= 65536 && shard % 8 == 0,
        "draft head tail: a shard of 16..65536 columns, a multiple of 8");
    TORCH_CHECK(logits.stride(0) % 8 == 0 && aligned(logits.data_ptr(), 16), "draft head tail: misaligned logits");
    TORCH_CHECK(world >= 1 && world <= kMaxWorld && rank >= 0 && rank < world, "draft head tail: bad rank / world");
    int64_t const chunks = (shard + kChunk - 1) / kChunk;
    TORCH_CHECK(counters.scalar_type() == at::kInt && counters.is_contiguous() && counters.numel() >= rows * chunks,
        "draft head tail: select counters must be a contiguous int32 tensor of at least rows * chunks entries");
    TORCH_CHECK(mcArea % 16 == 0 && areaBytes % 16 == 0 && areaBytes >= rows * world * chunks * kTopK * 8,
        "draft head tail: the area does not hold rows x world x keys");
    SelectParams p{};
    if (canon.has_value())
    {
        auto const& c = canon.value();
        TORCH_CHECK(c.is_cuda() && c.device() == logits.device() && c.scalar_type() == at::kInt && c.is_contiguous()
                && c.numel() == 65536 && canonLo >= 0 && canonLo <= canonHi && canonHi < 65536,
            "draft head tail: canon must be a contiguous [65536] int32 table with a band inside 0..65535");
        p.canon = c.data_ptr<int32_t>();
    }
    p.logits = reinterpret_cast<uint16_t const*>(logits.data_ptr());
    p.rowStride = logits.stride(0);
    p.shard = static_cast<int>(shard);
    p.chunks = static_cast<int>(chunks);
    p.mcArea = static_cast<uint64_t>(mcArea);
    p.areaBytes = static_cast<uint64_t>(areaBytes);
    p.counters = reinterpret_cast<uint32_t*>(counters.data_ptr());
    p.rank = static_cast<int>(rank);
    p.world = static_cast<int>(world);
    p.keysPerRank = static_cast<int>(chunks * kTopK);
    p.canonLo = static_cast<int>(canonLo);
    p.canonHi = static_cast<int>(canonHi);
    cudaLaunchConfig_t config = launchConfig(static_cast<int>(rows * chunks), kSelectThreads, pdl, attribute);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, htSelectPublishKernel, p));
}

void mergeOp(at::Tensor const& counters, int64_t ucArea, int64_t areaBytes, int64_t world, int64_t shard,
    at::Tensor const& gate, at::Tensor const& anchor, at::Tensor const& predCodebook, at::Tensor const& succCodebook,
    std::optional<at::Tensor> const& values, at::Tensor const& ids, at::Tensor const& unary, at::Tensor const& preds,
    at::Tensor const& succs, bool pdl, int64_t timeoutNs)
{
    c10::cuda::CUDAGuard guard(counters.device());
    TORCH_CHECK(gate.scalar_type() == at::kBFloat16 && gate.dim() == 3 && gate.size(2) == kRankDim
            && gate.stride(2) == 1,
        "draft head tail: gate must be a [B, K, 256] BF16 tensor with unit column stride");
    int64_t const requests = gate.size(0);
    int64_t const positions = gate.size(1);
    int64_t const rows = requests * positions;
    TORCH_CHECK(requests >= 1 && positions >= 1 && rows <= kMaxRows, "draft head tail: 1..", kMaxRows, " rows");
    TORCH_CHECK(world >= 1 && world <= kMaxWorld && shard >= kTopK && shard <= 65536, "draft head tail: bad geometry");
    int64_t const chunks = (shard + kChunk - 1) / kChunk;
    TORCH_CHECK(counters.scalar_type() == at::kInt && counters.is_contiguous() && counters.numel() >= rows * kMergeParts,
        "draft head tail: merge counters must be a contiguous int32 tensor of at least rows x 4 entries");
    TORCH_CHECK(ucArea % 16 == 0 && areaBytes % 16 == 0 && areaBytes >= rows * world * chunks * kTopK * 8,
        "draft head tail: the area does not hold rows x world x keys");
    TORCH_CHECK((anchor.scalar_type() == at::kLong || anchor.scalar_type() == at::kInt) && anchor.numel() >= requests
            && anchor.is_contiguous(),
        "draft head tail: anchor must be a contiguous int32 / int64 tensor of B entries");
    for (at::Tensor const* cb : {&predCodebook, &succCodebook})
    {
        TORCH_CHECK(cb->scalar_type() == at::kBFloat16 && cb->dim() == 2 && cb->size(1) == kRankDim
                && cb->stride(1) == 1 && cb->size(0) == world * shard,
            "draft head tail: codebooks must be [vocab, 256] BF16 with unit column stride");
    }
    TORCH_CHECK(ids.scalar_type() == at::kLong && ids.is_contiguous() && ids.numel() == rows * kTopK
            && unary.scalar_type() == at::kFloat && unary.is_contiguous() && unary.numel() == rows * kTopK,
        "draft head tail: ids / unary must be contiguous [B, K, 16] int64 / fp32");
    TORCH_CHECK(preds.scalar_type() == at::kFloat && preds.is_contiguous() && preds.numel() == rows * kTopK * kRankDim
            && succs.scalar_type() == at::kFloat && succs.is_contiguous()
            && succs.numel() == rows * kTopK * kRankDim,
        "draft head tail: preds / succs must be contiguous [B, K, 16, 256] fp32");
    MergeParams p{};
    if (values.has_value())
    {
        auto const& v = values.value();
        TORCH_CHECK(v.is_cuda() && v.device() == gate.device() && v.scalar_type() == at::kFloat && v.is_contiguous()
                && v.numel() == 65536,
            "draft head tail: values must be a contiguous [65536] fp32 table");
        p.values = v.data_ptr<float>();
    }
    p.ucArea = static_cast<uint64_t>(ucArea);
    p.areaBytes = static_cast<uint64_t>(areaBytes);
    p.counters = reinterpret_cast<uint32_t*>(counters.data_ptr());
    p.world = static_cast<int>(world);
    p.shard = static_cast<int>(shard);
    p.chunks = static_cast<int>(chunks);
    p.keysPerRank = static_cast<int>(chunks * kTopK);
    p.positions = static_cast<int>(positions);
    p.gate = reinterpret_cast<uint16_t const*>(gate.data_ptr());
    p.gateStrideB = gate.stride(0);
    p.gateStrideK = gate.stride(1);
    p.anchor = anchor.data_ptr();
    p.anchorIs64 = anchor.scalar_type() == at::kLong ? 1 : 0;
    p.predCodebook = reinterpret_cast<uint16_t const*>(predCodebook.data_ptr());
    p.predStride = predCodebook.stride(0);
    p.succCodebook = reinterpret_cast<uint16_t const*>(succCodebook.data_ptr());
    p.succStride = succCodebook.stride(0);
    p.ids = ids.data_ptr<int64_t>();
    p.unary = unary.data_ptr<float>();
    p.preds = preds.data_ptr<float>();
    p.succs = succs.data_ptr<float>();
    p.timeoutNs = static_cast<unsigned long long>(timeoutNs);
    cudaLaunchAttribute attribute[1];
    cudaLaunchConfig_t config = launchConfig(static_cast<int>(rows * kMergeParts), kMergeThreads, pdl, attribute);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, htMergeKernel, p));
}

} // namespace

TORCH_LIBRARY(musespark_open_head_tail, m)
{
    m.def(
        "select(Tensor logits, Tensor(a!) counters, int mc_area, int area_bytes, int rank, int world, Tensor? canon, "
        "int canon_lo, int canon_hi, bool pdl, bool dry) -> ()");
    m.def(
        "merge(Tensor(a!) counters, int uc_area, int area_bytes, int world, int shard, Tensor gate, Tensor anchor, "
        "Tensor pred_codebook, Tensor succ_codebook, Tensor? values, Tensor(b!) ids, Tensor(c!) unary, "
        "Tensor(d!) preds, Tensor(e!) succs, bool pdl, int timeout_ns) -> ()");
}

TORCH_LIBRARY_IMPL(musespark_open_head_tail, CUDA, m)
{
    m.impl("select", &selectPublishOp);
    m.impl("merge", &mergeOp);
}
