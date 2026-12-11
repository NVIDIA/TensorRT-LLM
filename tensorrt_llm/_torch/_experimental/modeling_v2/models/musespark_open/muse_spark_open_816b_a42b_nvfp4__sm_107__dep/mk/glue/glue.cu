/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The glue region's kernels: the step-level launches outside the layer regions of a DEP rank's
// decode step, in fewer kernels.
//
// depMkShardTopk (class V): the draft head's per-chunk top-k sort keys (the TEP target's
// draft_shard_topk, int32 layout) by one exact threshold select per warp instead of top_k
// block-wide max passes. Every key is unique per row (its low 16 bits are the column), so the
// top-k keys of a chunk are one set in one order: any exact selection gives the same words.
//
// depMkFixup (class N, sub-lever dep_mk_glue_draft): the built-in drafter's
// block_upper_triangle_fixup (modeling_dflash.py) in one kernel: the later block keys' scores
// on BF16 tensor-core MMAs with an FP32 accumulator (the built-in einsum is a TF32 GEMM of the
// same BF16 values), a masked softmax, its probabilities rounded to BF16, P V on BF16 MMAs
// rounded to BF16 (as the built-in einsum's output), the log-sum-exp merge with the paged
// kernel's base-2 LSE and torch.lerp's formula. The accumulation orders of the scores, the
// softmax sum and P V differ from the built-in's, so the drafter's outputs are not its bits.

#include "common/lamport.cuh"
#include "common/pdl.cuh"
#include "common/ptx.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace
{

// ------------------------------------------------------------------------------------------------
// Draft-head shard top-k: one warp per (row, chunk of kChunk columns), no CTA barrier.
//
// Lane l holds the chunk's 16-byte groups l, l + 32, ..., l + 480 (8 columns each, 128 columns,
// all loaded at once). Every step is exact on every input, and its cost does not depend on where
// the values sit on the BF16 number line:
//  1. 16-bit value keys, two per word, and the maximum of every group and of the lane.
//  2. L = the topK-th largest lane maximum (a ballot bit search over 16 bits). topK lanes hold
//     a key >= L, so no key below L can rank; on random rows about 1.4 topK keys are >= L.
//  3. The keys >= L (only in groups whose maximum is >= L) go to the warp's shared slots with
//     their column (32-bit keys, unique per row) and are ranked by count. With more than
//     kTkRank of them, the topK-th largest 32-bit key by a bit search over the slots comes
//     first.
// A chunk with a NaN or (with a canonical-key table) a key outside the table's identity band,
// or with more than kTkCap candidates (rows of many equal values), runs the same steps on
// element-wise keys, re-reading the chunk from L2 (selectSlow), with a bit search over every
// key when the candidates overflow. Only the common path holds the chunk in registers.
// ------------------------------------------------------------------------------------------------
constexpr int kTkWarps = 4;
constexpr int kTkThreads = kTkWarps * 32;
constexpr int kTkMinBlocks = 4;
constexpr int kChunk = 4096;
constexpr int kTkLoads = kChunk / (32 * 8); // 16 groups of 8 columns per lane
constexpr int kTkCap = 256;                 // shared candidate slots per warp
constexpr int kTkRank = 64;                 // the largest candidate count ranked directly
constexpr int kTkMaxTopK = 32;              // step 2 needs topK lanes
constexpr uint32_t kEmptyU = 0u;            // no key (a column past the shard)

//! Path counters (optional, for tests): items ranked directly, after the slot
//! search, after the whole-chunk search; items on the element-wise key path.
enum TkStat : int
{
    kTkStatRank = 0,
    kTkStatSlots = 1,
    kTkStatChunk = 2,
    kTkStatExact = 3,
    kTkStats = 4
};

__device__ __forceinline__ uint32_t radixKey16(uint32_t bits)
{
    uint32_t key = (bits & 0x8000u) ? (bits ^ 0xFFFFu) : (bits ^ 0x8000u);
    bool const nan = ((bits & 0x7F80u) == 0x7F80u) && ((bits & 0x7Fu) != 0u);
    return nan ? 0xFFFFu : key;
}

__device__ __forceinline__ uint32_t maxU16x2(uint32_t a, uint32_t b)
{
    uint32_t d;
    asm("max.u16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ uint32_t minU16x2(uint32_t a, uint32_t b)
{
    uint32_t d;
    asm("min.u16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

// Columns [c0, c0 + 8) of a row as 8 BF16 bit patterns (one 16-byte load when in the shard and
// aligned; columns past the shard read as 0, their keys are dropped by the caller).
__device__ __forceinline__ uint4 fetch8(uint16_t const* src, int c0, int shard)
{
    if (c0 + 8 <= shard && (reinterpret_cast<uintptr_t>(src + c0) & 15u) == 0u)
    {
        return dep_mk::ldnc128(src + c0);
    }
    uint32_t w[4];
#pragma unroll
    for (int e = 0; e < 4; ++e)
    {
        uint32_t const lo = (c0 + 2 * e < shard) ? src[c0 + 2 * e] : 0u;
        uint32_t const hi = (c0 + 2 * e + 1 < shard) ? src[c0 + 2 * e + 1] : 0u;
        w[e] = lo | (hi << 16);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ uint32_t word(uint4 const& v, int x)
{
    return x == 0 ? v.x : (x == 1 ? v.y : (x == 2 ? v.z : v.w));
}

// The two 16-bit value keys of a word (the low half is the even column): radixKey16 per half
// for a pair with no NaN.
__device__ __forceinline__ uint32_t packedKeys(uint32_t w)
{
    return w ^ (0x80008000u | (((w >> 15) & 0x00010001u) * 0x7FFFu));
}

// The 16-bit value key of half `e` of word `w` at column `col`: 0 past the shard; with kExact,
// radixKey16 (NaN -> 0xFFFF) and the canonical-key table outside its identity band.
template <bool kExact, bool kCanon>
__device__ __forceinline__ uint32_t key16(uint32_t w, int e, int col, int shard, int32_t const* canon, int lo, int hi)
{
    if (col >= shard)
    {
        return kEmptyU;
    }
    if (!kExact)
    {
        return (packedKeys(w) >> (16 * e)) & 0xFFFFu;
    }
    uint32_t k = radixKey16((w >> (16 * e)) & 0xFFFFu);
    if (kCanon && (static_cast<int>(k) < lo || static_cast<int>(k) > hi))
    {
        k = static_cast<uint32_t>(__ldg(canon + k));
    }
    return k;
}

// The 32-bit key of a column: its value key, then 0xFFFF - its column in the shard (smaller
// columns first among equal values, the TEP op's order; the shard has at most 65536 columns).
__device__ __forceinline__ uint32_t key32(uint32_t k16, int col)
{
    return (k16 << 16) | (0xFFFFu - static_cast<uint32_t>(col));
}

// Ranks the warp's n slot keys (unique), n <= kTkCap: with more than kTkRank, first the topK-th
// largest by a 32-bit bit search over the slots, keeping only the keys >= it (exactly topK). Then
// out[rank] = key for rank < topK, largest first, and EMPTY_KEY past n. Returns the path.
__device__ __forceinline__ int rankSlots(
    uint32_t* slots, uint32_t* cnt, uint32_t n, int topK, int lane, int32_t* dst, int path)
{
    if (n > static_cast<uint32_t>(kTkRank))
    {
        uint32_t t = 0u;
        for (int bit = 31; bit >= 0; --bit)
        {
            uint32_t const c = t | (1u << bit);
            uint32_t m = 0u;
            for (uint32_t s = lane; s < n; s += 32)
            {
                m += (slots[s] >= c) ? 1u : 0u;
            }
            if (__reduce_add_sync(0xffffffffu, m) >= static_cast<uint32_t>(topK))
            {
                t = c;
            }
        }
        uint32_t keep[kTkCap / 32];
#pragma unroll
        for (int s = 0; s < kTkCap / 32; ++s)
        {
            uint32_t const slot = static_cast<uint32_t>(s * 32 + lane);
            keep[s] = (slot < n && slots[slot] >= t) ? slots[slot] : 0u;
        }
        __syncwarp();
        if (lane == 0)
        {
            *cnt = 0u;
        }
        __syncwarp();
#pragma unroll
        for (int s = 0; s < kTkCap / 32; ++s)
        {
            if (keep[s] != 0u)
            {
                slots[atomicAdd(cnt, 1u)] = keep[s];
            }
        }
        __syncwarp();
        n = *cnt;
        path = path == kTkStatRank ? kTkStatSlots : path;
    }
    int const nn = static_cast<int>(n);
#pragma unroll
    for (int s = 0; s < kTkRank / 32; ++s)
    {
        int const slot = s * 32 + lane;
        if (slot < nn)
        {
            uint32_t const key = slots[slot];
            int rank = 0;
            for (int j = 0; j < nn; ++j)
            {
                rank += (slots[j] > key) ? 1 : 0;
            }
            if (rank < topK)
            {
                dst[rank] = static_cast<int32_t>(key ^ 0x80000000u);
            }
        }
    }
    if (lane >= nn && lane < topK)
    {
        dst[lane] = static_cast<int32_t>(0x80000000u);
    }
    return path;
}

// L = the topK-th largest lane maximum (a ballot bit search); 1 (every key) when fewer than topK
// lanes hold a key.
__device__ __forceinline__ uint32_t laneThreshold(uint32_t lm, int topK)
{
    if (__popc(__ballot_sync(0xffffffffu, lm != kEmptyU)) < topK)
    {
        return 1u;
    }
    uint32_t l16 = 0u;
    for (int bit = 15; bit >= 0; --bit)
    {
        uint32_t const c = l16 | (1u << bit);
        if (__popc(__ballot_sync(0xffffffffu, lm >= c)) >= topK)
        {
            l16 = c;
        }
    }
    return l16;
}

// The element-wise path, re-reading the chunk from global memory (L2): a chunk with a NaN or a key
// outside the canonical table's identity band, and any chunk whose candidates overflow the slots
// (rows of many equal values). Exact on every chunk; it is not the common case.
template <bool kCanon>
__device__ __noinline__ int selectSlow(uint16_t const* __restrict__ src, int base, int lane, int shard,
    int32_t const* __restrict__ canon, int lo, int hi, int topK, uint32_t* slots, uint32_t* cnt, int32_t* dst)
{
    // Pass 1: the lane maximum.
    uint32_t lm = 0u;
    for (int j = 0; j < kTkLoads; ++j)
    {
        int const c0 = base + (j * 32 + lane) * 8;
        uint4 const v = fetch8(src, c0, shard);
#pragma unroll
        for (int e = 0; e < 8; ++e)
        {
            lm = max(lm, key16<true, kCanon>(word(v, e >> 1), e & 1, c0 + e, shard, canon, lo, hi));
        }
    }
    uint32_t const l16 = laneThreshold(lm, topK);
    // Pass 2: the keys >= L into the slots. When they overflow, the topK-th largest 32-bit key by
    // a bit search (one pass per bit), then pass 2 again for the keys >= it: exactly topK.
    uint32_t t32 = 0u;
    int path = kTkStatRank;
    for (int round = 0; round < 2; ++round)
    {
        __syncwarp();
        if (lane == 0)
        {
            *cnt = 0u;
        }
        __syncwarp();
        for (int j = 0; j < kTkLoads; ++j)
        {
            int const c0 = base + (j * 32 + lane) * 8;
            uint4 const v = fetch8(src, c0, shard);
#pragma unroll
            for (int e = 0; e < 8; ++e)
            {
                uint32_t const k = key16<true, kCanon>(word(v, e >> 1), e & 1, c0 + e, shard, canon, lo, hi);
                uint32_t const key = key32(k, c0 + e);
                if (k != kEmptyU && k >= l16 && key >= t32)
                {
                    uint32_t const slot = atomicAdd(cnt, 1u);
                    if (slot < static_cast<uint32_t>(kTkCap))
                    {
                        slots[slot] = key;
                    }
                }
            }
        }
        __syncwarp();
        if (*cnt <= static_cast<uint32_t>(kTkCap))
        {
            break;
        }
        path = kTkStatChunk;
        t32 = 0u;
        for (int bit = 31; bit >= 0; --bit)
        {
            uint32_t const c = t32 | (1u << bit);
            uint32_t n = 0u;
            for (int j = 0; j < kTkLoads; ++j)
            {
                int const c0 = base + (j * 32 + lane) * 8;
                uint4 const v = fetch8(src, c0, shard);
#pragma unroll
                for (int e = 0; e < 8; ++e)
                {
                    uint32_t const k = key16<true, kCanon>(word(v, e >> 1), e & 1, c0 + e, shard, canon, lo, hi);
                    n += (k != kEmptyU && key32(k, c0 + e) >= c) ? 1u : 0u;
                }
            }
            if (__reduce_add_sync(0xffffffffu, n) >= static_cast<uint32_t>(topK))
            {
                t32 = c;
            }
        }
    }
    return rankSlots(slots, cnt, min(*cnt, static_cast<uint32_t>(kTkCap)), topK, lane, dst, path);
}

template <bool kCanon>
__global__ void __launch_bounds__(kTkThreads, kTkMinBlocks) shardTopkKernel(uint16_t const* __restrict__ bits,
    int64_t rowStride, int shard, int32_t* __restrict__ keys, int64_t keysRowStride, int32_t const* __restrict__ canon,
    int canonLo, int canonHi, int topK, int chunks, int items, int* __restrict__ stats)
{
    __shared__ uint32_t slots[kTkWarps][kTkCap];
    __shared__ uint32_t cnt[kTkWarps];
    int const warp = threadIdx.x >> 5;
    int const lane = threadIdx.x & 31;
    int const item = blockIdx.x * kTkWarps + warp;
    dep_mk::gridDepWait();
    if (item < items)
    {
        int const row = item / chunks;
        int const chunk = item % chunks;
        int const base = chunk * kChunk;
        uint16_t const* src = bits + static_cast<int64_t>(row) * rowStride;
        int32_t* dst = keys + static_cast<int64_t>(row) * keysRowStride + static_cast<int64_t>(chunk) * topK;
        uint32_t* mySlots = slots[warp];
        uint32_t* myCnt = &cnt[warp];
        uint4 raw[kTkLoads];
#pragma unroll
        for (int j = 0; j < kTkLoads; ++j)
        {
            raw[j] = fetch8(src, base + (j * 32 + lane) * 8, shard);
        }
        // Step 1 on packed keys: the group maxima (two per word), the NaN test and, with a
        // canonical table, the band test. Past the shard: key 0 (0xFFFF for the band minimum).
        bool const tail = base + kChunk > shard;
        uint32_t gm2[kTkLoads / 2];
        uint32_t nanBits = 0u;
        uint32_t n2 = 0xFFFFFFFFu;
        uint32_t m2 = 0u;
#pragma unroll
        for (int j = 0; j < kTkLoads; ++j)
        {
            uint32_t g2 = 0u;
#pragma unroll
            for (int x = 0; x < 4; ++x)
            {
                uint32_t const w = word(raw[j], x);
                // A half is NaN when its magnitude bits exceed 0x7F80: adding 0x7F carries into bit 15.
                nanBits |= ((w & 0x7FFF7FFFu) + 0x007F007Fu) & 0x80008000u;
                uint32_t k = packedKeys(w);
                uint32_t kmin = k;
                if (tail)
                {
                    int const c = base + (j * 32 + lane) * 8 + 2 * x;
                    uint32_t const live = (c < shard ? 0x0000FFFFu : 0u) | (c + 1 < shard ? 0xFFFF0000u : 0u);
                    k &= live;
                    kmin = k | ~live;
                }
                g2 = maxU16x2(g2, k);
                if (kCanon)
                {
                    n2 = minU16x2(n2, kmin);
                }
            }
            m2 = maxU16x2(m2, g2);
            uint32_t const g = max(g2 & 0xFFFFu, g2 >> 16);
            gm2[j >> 1] = (j & 1) ? (gm2[j >> 1] | (g << 16)) : g;
        }
        uint32_t const lm = max(m2 & 0xFFFFu, m2 >> 16);
        bool special = nanBits != 0u;
        if (kCanon)
        {
            uint32_t const tmin = min(n2 & 0xFFFFu, n2 >> 16);
            special |= static_cast<int>(tmin) < canonLo || static_cast<int>(lm) > canonHi;
        }
        int path = kTkStatRank;
        bool exact = __any_sync(0xffffffffu, special);
        if (!exact)
        {
            // Steps 2 and 3 on the registers.
            uint32_t const l16 = laneThreshold(lm, topK);
            if (lane == 0)
            {
                *myCnt = 0u;
            }
            __syncwarp();
#pragma unroll
            for (int j = 0; j < kTkLoads; ++j)
            {
                if (((gm2[j >> 1] >> (16 * (j & 1))) & 0xFFFFu) >= l16)
                {
                    int const c0 = base + (j * 32 + lane) * 8;
#pragma unroll
                    for (int x = 0; x < 4; ++x)
                    {
                        uint32_t const k2 = packedKeys(word(raw[j], x));
#pragma unroll
                        for (int e = 0; e < 2; ++e)
                        {
                            uint32_t const k = (k2 >> (16 * e)) & 0xFFFFu;
                            int const col = c0 + 2 * x + e;
                            if (col < shard && k >= l16)
                            {
                                uint32_t const slot = atomicAdd(myCnt, 1u);
                                if (slot < static_cast<uint32_t>(kTkCap))
                                {
                                    mySlots[slot] = key32(k, col);
                                }
                            }
                        }
                    }
                }
            }
            __syncwarp();
            uint32_t const n = *myCnt;
            exact = n > static_cast<uint32_t>(kTkCap);
            if (!exact)
            {
                path = rankSlots(mySlots, myCnt, n, topK, lane, dst, kTkStatRank);
            }
        }
        if (exact)
        {
            path = selectSlow<kCanon>(src, base, lane, shard, canon, canonLo, canonHi, topK, mySlots, myCnt, dst);
        }
        if (stats != nullptr && lane == 0)
        {
            atomicAdd(stats + path, 1);
            if (exact)
            {
                atomicAdd(stats + kTkStatExact, 1);
            }
        }
    }
    dep_mk::launchDependents();
}

// ------------------------------------------------------------------------------------------------
// Drafter block fix-up on BF16 tensor-core MMAs: one CTA per (b, kv head h) and kFixWarps tiles
// of 16 rows (row r = query i * G + group head g); one warp per tile.
//
// Scores = Q K^T (m16n8k16, K = the 128 head dims in 8 steps, N = the block keys in tiles of 8),
// FP32 accumulator. The head dims enter the MMA in a permuted order, the same for Q and K: lane
// (gid = lane / 4, tig = lane % 4) loads dims [32 p + 8 tig, + 8) of its rows for k-steps 2p and
// 2p + 1, so every load is 16 bytes. The score accumulator of a tile is the A operand of P V
// (m16n8k16, K = the block keys, zero-padded to 16), N = the head dims in 16 tiles of 8, with
// the output dims permuted so that lane holds dims [32 q + 8 tig, + 8) of its two rows for
// output quarter q: out / result move as 16-byte loads and stores. V sits in shared memory
// transposed ([dim][key], padded pitch) for the B operand.
// ------------------------------------------------------------------------------------------------
constexpr int kFixWarps = 4;
constexpr int kMaxS = 16;
constexpr int kHeadDim = 128;
constexpr int kVtPitch = kMaxS / 2 + 1; // words per transposed V row: 16 keys + one pad word

struct FixArgs
{
    __nv_bfloat16 const* out; // [B, S, H, G, D]
    float const* lse;         // [B, S, H, G] base-2
    __nv_bfloat16 const* q;   // [B, S, H, G, D]
    __nv_bfloat16 const* k;   // [B, S, H, D]
    __nv_bfloat16 const* v;   // [B, S, H, D]
    uint8_t const* later;     // [S, S] bool
    __nv_bfloat16* res;       // [B, S, H, G, D] contiguous
    int64_t outS[4];          // element strides of out over (B, S, H, G)
    int64_t lseS[4];
    int64_t qS[4];
    int64_t kS[3]; // over (B, S, H)
    int64_t vS[3];
    int B, S, H, G;
    float scale;
};

__device__ __forceinline__ uint4 ldg128(__nv_bfloat16 const* p)
{
    return *reinterpret_cast<uint4 const*>(p);
}

// Output dim of PV n-tile nt, column c (0..7): lane tig's columns 2 tig, 2 tig + 1 of the four
// n-tiles of quarter nt / 4 are dims [32 (nt / 4) + 8 tig, + 8).
__device__ __forceinline__ int pvDim(int nt, int c)
{
    return 32 * (nt >> 2) + 8 * (c >> 1) + 2 * (nt & 3) + (c & 1);
}

template <int kMaxBlock>
__global__ void __launch_bounds__(kFixWarps * 32) fixupKernel(FixArgs a)
{
    constexpr int kNT = kMaxBlock / 8; // score n-tiles (8 keys each)
    __shared__ uint32_t vt[kHeadDim][kVtPitch];

    int const bh = blockIdx.x;
    int const b = bh / a.H;
    int const h = bh % a.H;
    int const warp = threadIdx.x / 32;
    int const lane = threadIdx.x % 32;
    int const gid = lane >> 2;
    int const tig = lane & 3;
    int const rows = a.S * a.G;
    int const r0 = (blockIdx.y * kFixWarps + warp) * 16;
    dep_mk::gridDepWait();

    // V^T of this (b, h) in shared memory, keys >= S zero: thread t moves 8 dims of one key.
    __nv_bfloat16* vth = reinterpret_cast<__nv_bfloat16*>(&vt[0][0]);
    for (int t = threadIdx.x; t < kMaxS * (kHeadDim / 8); t += kFixWarps * 32)
    {
        int const j = t / (kHeadDim / 8);
        int const c = (t % (kHeadDim / 8)) * 8;
        uint4 w = make_uint4(0u, 0u, 0u, 0u);
        if (j < a.S)
        {
            w = ldg128(a.v + b * a.vS[0] + j * a.vS[1] + h * a.vS[2] + c);
        }
        uint32_t const ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            __nv_bfloat16_raw lo, hi;
            lo.x = static_cast<unsigned short>(ws[e] & 0xFFFFu);
            hi.x = static_cast<unsigned short>(ws[e] >> 16);
            vth[(c + 2 * e) * (2 * kVtPitch) + j] = lo;
            vth[(c + 2 * e + 1) * (2 * kVtPitch) + j] = hi;
        }
    }
    __syncthreads();
    if (r0 >= rows)
    {
        dep_mk::launchDependents();
        return;
    }

    // This lane's two rows: r0 + gid and r0 + gid + 8.
    int rr[2], ri[2];
    bool rv[2];
    int64_t qo[2], oo[2];
    float lsev[2];
#pragma unroll
    for (int u = 0; u < 2; ++u)
    {
        rr[u] = r0 + gid + 8 * u;
        rv[u] = rr[u] < rows;
        int const rc = rv[u] ? rr[u] : r0; // in-range address for a dead row
        ri[u] = rc / a.G;
        int const g = rc % a.G;
        qo[u] = b * a.qS[0] + ri[u] * a.qS[1] + h * a.qS[2] + g * a.qS[3];
        oo[u] = b * a.outS[0] + ri[u] * a.outS[1] + h * a.outS[2] + g * a.outS[3];
        lsev[u] = a.lse[b * a.lseS[0] + ri[u] * a.lseS[1] + h * a.lseS[2] + g * a.lseS[3]];
    }

    // Scores: acc[nt][0..1] = row gid, keys 8 nt + 2 tig + {0, 1}; [2..3] = row gid + 8.
    float acc[kNT][4];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt)
    {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
    }
#pragma unroll
    for (int p = 0; p < kHeadDim / 32; ++p)
    {
        int const d = 32 * p + 8 * tig;
        uint4 qa = ldg128(a.q + qo[0] + d);
        uint4 qb = ldg128(a.q + qo[1] + d);
        if (!rv[0])
        {
            qa = make_uint4(0u, 0u, 0u, 0u);
        }
        if (!rv[1])
        {
            qb = make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt)
        {
            int const key = nt * 8 + gid;
            uint4 kb = make_uint4(0u, 0u, 0u, 0u);
            if (key < a.S)
            {
                kb = ldg128(a.k + b * a.kS[0] + key * a.kS[1] + h * a.kS[2] + d);
            }
            dep_mk::mmaBf16(acc[nt], qa.x, qb.x, qa.y, qb.y, kb.x, kb.y);
            dep_mk::mmaBf16(acc[nt], qa.z, qb.z, qa.w, qb.w, kb.z, kb.w);
        }
    }

    // Masked softmax per row over the S keys (4 lanes per row), log-sum-exp, BF16 probabilities.
    float const ln2 = 0.693147182464599609375f; // fp32(math.log(2.0))
    float m[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt)
    {
#pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            int const u = e >> 1;
            int const key = nt * 8 + 2 * tig + (e & 1);
            bool const live = key < a.S && a.later[ri[u] * a.S + key] != 0;
            acc[nt][e] = live ? dep_mk::mulRn(acc[nt][e], a.scale) : -CUDART_INF_F;
            m[u] = fmaxf(m[u], acc[nt][e]);
        }
    }
#pragma unroll
    for (int u = 0; u < 2; ++u)
    {
        m[u] = fmaxf(m[u], __shfl_xor_sync(0xffffffffu, m[u], 1));
        m[u] = fmaxf(m[u], __shfl_xor_sync(0xffffffffu, m[u], 2));
    }
    float sum[2] = {0.f, 0.f};
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt)
    {
#pragma unroll
        for (int e = 0; e < 4; ++e)
        {
            int const u = e >> 1;
            float const x = (m[u] == -CUDART_INF_F) ? 0.f : expf(dep_mk::subRn(acc[nt][e], m[u]));
            acc[nt][e] = x;
            sum[u] = dep_mk::addRn(sum[u], x);
        }
    }
    float wgt[2];
#pragma unroll
    for (int u = 0; u < 2; ++u)
    {
        sum[u] = dep_mk::addRn(sum[u], __shfl_xor_sync(0xffffffffu, sum[u], 1));
        sum[u] = dep_mk::addRn(sum[u], __shfl_xor_sync(0xffffffffu, sum[u], 2));
        // No later key: probabilities NaN (nan_to_num: 0), P V = 0, log-sum-exp -inf.
        float const lseS = (m[u] == -CUDART_INF_F) ? -CUDART_INF_F : dep_mk::addRn(m[u], logf(sum[u]));
        float const x = dep_mk::subRn(lseS, dep_mk::mulRn(lsev[u], ln2));
        wgt[u] = 1.f / (1.f + expf(-x));
    }
    // P as the A operand of P V (keys 0..15 = k; keys past the block are zero).
    uint32_t pa[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt)
    {
#pragma unroll
        for (int u = 0; u < 2; ++u)
        {
            float p0 = 0.f, p1 = 0.f;
            if (m[u] != -CUDART_INF_F)
            {
                p0 = __fdiv_rn(acc[nt][2 * u], sum[u]);
                p1 = __fdiv_rn(acc[nt][2 * u + 1], sum[u]);
            }
            pa[2 * nt + u] = dep_mk::packBf16(p0, p1);
        }
    }

    // P V per output quarter (4 n-tiles of 8 dims), then torch.lerp(out, P V, w) in BF16 out.
#pragma unroll
    for (int qq = 0; qq < kHeadDim / 32; ++qq)
    {
        float pv[4][4];
#pragma unroll
        for (int n4 = 0; n4 < 4; ++n4)
        {
            int const nt = qq * 4 + n4;
            pv[n4][0] = pv[n4][1] = pv[n4][2] = pv[n4][3] = 0.f;
            uint32_t const* row = vt[pvDim(nt, gid)];
            dep_mk::mmaBf16(pv[n4], pa[0], pa[1], pa[2], pa[3], row[tig], row[tig + 4]);
        }
        int const d0 = 32 * qq + 8 * tig;
#pragma unroll
        for (int u = 0; u < 2; ++u)
        {
            if (!rv[u])
            {
                continue;
            }
            uint4 const ow = ldg128(a.out + oo[u] + d0);
            uint32_t const owv[4] = {ow.x, ow.y, ow.z, ow.w};
            uint32_t rw[4];
            float const w = wgt[u];
#pragma unroll
            for (int n4 = 0; n4 < 4; ++n4)
            {
                // dims d0 + 2 n4, d0 + 2 n4 + 1 = n-tile qq * 4 + n4, columns 2 tig, 2 tig + 1.
                float res2[2];
#pragma unroll
                for (int e = 0; e < 2; ++e)
                {
                    float const o = e ? dep_mk::bf16Hi(owv[n4]) : dep_mk::bf16Lo(owv[n4]);
                    float const ol = dep_mk::bf16Round(pv[n4][2 * u + e]);
                    float const diff = dep_mk::subRn(ol, o);
                    res2[e] = (w < 0.5f) ? dep_mk::fmaRn(w, diff, o) : dep_mk::subRn(ol, dep_mk::mulRn(diff, 1.f - w));
                }
                rw[n4] = dep_mk::packBf16(res2[0], res2[1]);
            }
            int64_t const off
                = ((((static_cast<int64_t>(b) * a.S + ri[u]) * a.H + h) * a.G + (rr[u] % a.G)) * kHeadDim) + d0;
            *reinterpret_cast<uint4*>(a.res + off) = make_uint4(rw[0], rw[1], rw[2], rw[3]);
        }
    }
    dep_mk::launchDependents();
}

} // namespace

// stats: null, or int32[4] of path counters (TkStat), accumulated.
extern "C" int depMkShardTopk(uint16_t const* bits, int64_t rowStride, int rows, int shard, int32_t* keys,
    int64_t keysRowStride, int32_t const* canon, int canonLo, int canonHi, int topK, int* stats, int pdl,
    cudaStream_t stream)
{
    if (topK > kTkMaxTopK || topK < 1)
    {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    int const chunks = (shard + kChunk - 1) / kChunk;
    int const items = rows * chunks;
    if (items <= 0)
    {
        return 0;
    }
    dim3 const grid((items + kTkWarps - 1) / kTkWarps);
    if (canon != nullptr)
    {
        return static_cast<int>(dep_mk::launchPdl(shardTopkKernel<true>, grid, dim3(kTkThreads), 0, stream, pdl != 0,
            bits, rowStride, shard, keys, keysRowStride, canon, canonLo, canonHi, topK, chunks, items, stats));
    }
    return static_cast<int>(dep_mk::launchPdl(shardTopkKernel<false>, grid, dim3(kTkThreads), 0, stream, pdl != 0, bits,
        rowStride, shard, keys, keysRowStride, canon, canonLo, canonHi, topK, chunks, items, stats));
}

extern "C" int depMkFixup(void const* out, int64_t const* outS, float const* lse, int64_t const* lseS, void const* q,
    int64_t const* qS, void const* k, int64_t const* kS, void const* v, int64_t const* vS, uint8_t const* later,
    void* res, int B, int S, int H, int G, float scale, int pdl, cudaStream_t stream)
{
    if (S > kMaxS || S < 1)
    {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    FixArgs a;
    a.out = static_cast<__nv_bfloat16 const*>(out);
    a.lse = lse;
    a.q = static_cast<__nv_bfloat16 const*>(q);
    a.k = static_cast<__nv_bfloat16 const*>(k);
    a.v = static_cast<__nv_bfloat16 const*>(v);
    a.later = later;
    a.res = static_cast<__nv_bfloat16*>(res);
    for (int i = 0; i < 4; ++i)
    {
        a.outS[i] = outS[i];
        a.lseS[i] = lseS[i];
        a.qS[i] = qS[i];
    }
    for (int i = 0; i < 3; ++i)
    {
        a.kS[i] = kS[i];
        a.vS[i] = vS[i];
    }
    a.B = B;
    a.S = S;
    a.H = H;
    a.G = G;
    a.scale = scale;
    int const tiles = (S * G + 15) / 16;
    dim3 const grid(B * H, (tiles + kFixWarps - 1) / kFixWarps);
    if (S <= 8)
    {
        return static_cast<int>(dep_mk::launchPdl(fixupKernel<8>, grid, dim3(kFixWarps * 32), 0, stream, pdl != 0, a));
    }
    return static_cast<int>(dep_mk::launchPdl(fixupKernel<kMaxS>, grid, dim3(kFixWarps * 32), 0, stream, pdl != 0, a));
}
