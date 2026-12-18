// Vocabulary-parallel rejection verify of unfiltered rows (ops/spec/vp_rejection.py; knob
// MUSESPARK_OPEN_TEP8_VP_DENSE, default off): fused_compute_probs_from_logits + flashinfer 0.6.18
// ChainSpeculativeSampling (deterministic) on the gathered capped row, reproduced bit for bit from the TP shards.
// Checked for 8-rank exactness and timing, with the draft
// probabilities read from the slot-indexed buffer (strides) and the Philox seed / offset from element 0 of the
// per-request arrays (as flashinfer). See vp_rejection.py for the rounds.
// TP16: -DVP_RANKS=16 builds the same rounds on 16 shards of 12628. The <= 32-row split keeps the probs
// kernel's 8 slices of 25256, so a slice is two shards: the even rank folds its half per thread and hands the 512
// thread states to the odd rank, which continues them over its half and reduces the slice.
#include <cfloat>
#include <cuda/std/functional>
#include <flashinfer/sampling.cuh>

#include <c10/cuda/CUDAStream.h>
#include <cstdio>
#include <cuda.h>
#include <torch/extension.h>

namespace vpdense
{

// -DVP_STAMPS: globaltimer stamps g_st[kernel][cta][k] (k 0 = CTA start, 1.. = phases)
__device__ unsigned long long g_st[8][384][8];

__device__ __forceinline__ unsigned long long gtime()
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
#ifdef VP_STAMPS
#define ST(kern, k)                                                                                                    \
    if (threadIdx.x == 0 && blockIdx.y == 0)                                                                           \
    g_st[kern][blockIdx.x][k] = gtime()
#else
#define ST(kern, k)
#endif

using namespace flashinfer;
using namespace flashinfer::sampling;

#ifndef VP_RANKS
#define VP_RANKS 8
#endif
constexpr int RANKS = VP_RANKS;
static_assert(RANKS == 8 || RANKS == 16, "vp_dense: TP8 or TP16");
constexpr int SHARD = 202048 / RANKS;
constexpr int VOCAB = RANKS * SHARD;
constexpr int CT = 1024;
constexpr int VEC = 4;
constexpr int CHUNK = CT * VEC;
constexpr int NCHUNK = (VOCAB + CHUNK - 1) / CHUNK;

// a shard's whole chunks: at most NFULL (6 at TP8, 3 at TP16); a chunk straddles at most two shards
constexpr int nfull_of(int r)
{
    int const start = r * SHARD, end = start + SHARD, c0 = start / CHUNK, c1 = (end - 1) / CHUNK;
    int const full0 = start % CHUNK != 0 ? c0 + 1 : c0;
    return ((r < RANKS - 1 && end % CHUNK != 0) ? c1 - 1 : c1) - full0 + 1;
}

constexpr int nfull_max()
{
    int m = 0;
    for (int r = 0; r < RANKS; ++r)
        m = nfull_of(r) > m ? nfull_of(r) : m;
    return m;
}

constexpr int NFULL = nfull_max();
static_assert(SHARD > CHUNK && (RANKS != 8 || NFULL == 6) && (RANKS != 16 || NFULL == 3), "vp_dense: chunk layout");
constexpr int SIDE = 66;
constexpr int REC = (1 + 2 * NFULL + 2 * SIDE + 3) / 4 * 4; // 148 at TP8, 140 at TP16
constexpr int OFF_FULL = 1, OFF_LO = 1 + 2 * NFULL, OFF_HI = OFF_LO + SIDE;
constexpr int SPLIT_BLOCK = 512;
// the probs kernel's <= 32-row split: SPLITS slices of VOCAB / SPLITS, PER shards each
constexpr int SPLITS = 8;
constexpr int PER = RANKS / SPLITS;
constexpr int SLICE = VOCAB / SPLITS;
constexpr int MAX_ROWS = 384;
constexpr int MAX_B = 48;
constexpr uint32_t SENT = 0xffffffffu;
// word offsets of one parity region
constexpr size_t P_SPLIT = 0;                                      // [RANKS][MAX_ROWS][4]
constexpr size_t P_FINAL = P_SPLIT + size_t(RANKS) * MAX_ROWS * 4; // [MAX_ROWS][2]
constexpr size_t P_RING = P_FINAL + size_t(MAX_ROWS) * 2;          // [MAX_ROWS][1024][2]
constexpr size_t P_REC = P_RING + size_t(MAX_ROWS) * 1024 * 2;     // [RANKS][MAX_ROWS][REC]
constexpr size_t P_STOP = P_REC + size_t(RANKS) * MAX_ROWS * REC;  // [MAX_B][CHUNK]
constexpr size_t P_QD = P_STOP + size_t(MAX_B) * CHUNK;            // [MAX_B][8]
constexpr size_t P_WORDS = P_QD + size_t(MAX_B) * 8;

struct OnlineSoftmax
{
    float max;
    float sum;
    int argmax;
};

__device__ inline OnlineSoftmax combineOnlineSoftmax(OnlineSoftmax a, OnlineSoftmax b)
{
    if (a.max >= b.max)
    {
        return OnlineSoftmax{a.max, a.sum + b.sum * __expf(b.max - a.max), a.argmax};
    }
    return OnlineSoftmax{b.max, b.sum + a.sum * __expf(a.max - b.max), b.argmax};
}

struct OnlineSoftmaxOp
{
    __device__ inline OnlineSoftmax operator()(OnlineSoftmax const& a, OnlineSoftmax const& b) const
    {
        return combineOnlineSoftmax(a, b);
    }
};

__device__ __forceinline__ float capOf(float x, float m, float invCap, float cap)
{
    float y = __fmul_rn(x, m);
    y = __fmul_rn(y, invCap);
    y = tanhf(y);
    return __fmul_rn(cap, y);
}

__device__ __forceinline__ float tinv(float const* temps, int row)
{
    float const t = temps[row];
    return t > 0.0f ? 1.0f / t : 1.0f / 1e-6f;
}

__device__ __forceinline__ float scaled(__nv_bfloat16 const* lrow, int j, float m, float invCap, float cap, float ti)
{
    return __fmul_rn(capOf(__bfloat162float(lrow[j]), m, invCap, cap), ti);
}

__device__ __forceinline__ void st_mc(uint32_t* p, uint32_t v)
{
    asm volatile("st.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t poll(uint32_t* p)
{
    uint32_t v;
    do
    {
        asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    } while (v == SENT);
    asm volatile("st.global.b32 [%0], %1;" ::"l"(p), "r"(SENT) : "memory");
    return v;
}

struct ShardChunks
{
    int start, end, c0, c1;
    bool lo_shared, hi_shared;
    int full0, nfull;
};

__host__ __device__ inline ShardChunks shard_chunks(int r)
{
    ShardChunks s;
    s.start = r * SHARD;
    s.end = s.start + SHARD;
    s.c0 = s.start / CHUNK;
    s.c1 = (s.end - 1) / CHUNK;
    s.lo_shared = (s.start % CHUNK) != 0;
    s.hi_shared = r < RANKS - 1 && (s.end % CHUNK) != 0;
    s.full0 = s.lo_shared ? s.c0 + 1 : s.c0;
    s.nfull = (s.hi_shared ? s.c1 - 1 : s.c1) - s.full0 + 1;
    return s;
}

__host__ __device__ inline int split_thread(int r)
{
    return (r * SHARD % CHUNK) / VEC;
}

// ---- round 0 ------------------------------------------------------------------------------------------------------
// rows <= 32: slice k's 512-thread fold (element j of the slice on thread j % 512, in order) and BlockReduce; at TP8 a
// slice is the rank's shard, at TP16 the shards of ranks 2k (first half) and 2k + 1 (second half)
__global__ void __launch_bounds__(SPLIT_BLOCK)
    vpd_split_kernel(__nv_bfloat16 const* __restrict__ local, float const* __restrict__ temps, float m, float invCap,
        float cap, int rank, uint32_t* own, uint32_t* next_uc, uint32_t* mc, float* sbuf)
{
    int const row = blockIdx.x, tid = threadIdx.x;
    ST(0, 0);
    float const ti = tinv(temps, row);
    __nv_bfloat16 const* lrow = local + static_cast<size_t>(row) * SHARD;
    int const slice = rank / PER, half = rank % PER;
    int const begin = slice * SLICE;
    OnlineSoftmax s{-FLT_MAX, 0.0f, begin};
    float* srow = sbuf + static_cast<size_t>(row) * SHARD;
    if (half == 0)
    {
        for (int j = tid; j < SHARD; j += SPLIT_BLOCK)
        {
            float const x = scaled(lrow, j, m, invCap, cap, ti);
            srow[j] = x;
            s = combineOnlineSoftmax(s, OnlineSoftmax{x, 1.0f, begin + j});
        }
        if constexpr (PER == 2)
        {
            // the thread's state continues on rank + 1 (its P_RING words, as the ring's)
            uint32_t* out = next_uc + P_RING + (static_cast<size_t>(row) * 1024 + tid) * 2;
            st_mc(out, __float_as_uint(s.max));
            st_mc(out + 1, __float_as_uint(s.sum));
            ST(0, 1);
            return;
        }
    }
    else
    {
        // second half: slice element SHARD + i is thread (SHARD + i) % 512's, so this thread's first i is i0
        constexpr int NV = (SHARD + SPLIT_BLOCK - 1) / SPLIT_BLOCK;
        int const i0 = ((tid - SHARD % SPLIT_BLOCK) % SPLIT_BLOCK + SPLIT_BLOCK) % SPLIT_BLOCK;
        float xs[NV];
#pragma unroll
        for (int k = 0; k < NV; ++k)
        {
            int const i = i0 + k * SPLIT_BLOCK;
            if (i < SHARD)
            {
                xs[k] = scaled(lrow, i, m, invCap, cap, ti);
                srow[i] = xs[k];
            }
        }
        uint32_t* in = own + P_RING + (static_cast<size_t>(row) * 1024 + tid) * 2;
        s.max = __uint_as_float(poll(in));
        s.sum = __uint_as_float(poll(in + 1));
        ST(0, 2);
#pragma unroll
        for (int k = 0; k < NV; ++k)
        {
            int const i = i0 + k * SPLIT_BLOCK;
            if (i < SHARD)
                s = combineOnlineSoftmax(s, OnlineSoftmax{xs[k], 1.0f, begin + SHARD + i});
        }
    }
    using BR = cub::BlockReduce<OnlineSoftmax, SPLIT_BLOCK>;
    __shared__ typename BR::TempStorage temp;
    const OnlineSoftmax p = BR(temp).Reduce(s, OnlineSoftmaxOp());
    if (tid == 0)
    {
        uint32_t* d = mc + P_SPLIT + (static_cast<size_t>(slice) * MAX_ROWS + row) * 4;
        st_mc(d, __float_as_uint(p.max));
        st_mc(d + 1, __float_as_uint(p.sum));
        st_mc(d + 2, static_cast<uint32_t>(p.argmax));
        st_mc(d + 3, 0u);
    }
    ST(0, 1);
}

template <int BLOCK>
__global__ void __launch_bounds__(BLOCK)
    vpd_ring_kernel(__nv_bfloat16 const* __restrict__ local, float const* __restrict__ temps, float m, float invCap,
        float cap, int rank, uint32_t* own, uint32_t* next_uc, uint32_t* mc, float* sbuf)
{
    int const row = blockIdx.x, tid = threadIdx.x;
    ST(0, 0);
    float const ti = tinv(temps, row);
    __nv_bfloat16 const* lrow = local + static_cast<size_t>(row) * SHARD;
    float* srow = sbuf + static_cast<size_t>(row) * SHARD;
    constexpr int VPS = SHARD / 4;
    constexpr int NV = (VPS + BLOCK - 1) / BLOCK; // vectors per thread (upper bound)
    int const v0 = rank * VPS, v1 = v0 + VPS;
    int const vfirst = v0 + ((tid - v0) % BLOCK + BLOCK) % BLOCK;
    float xs[NV][4];
#pragma unroll
    for (int k = 0; k < NV; ++k)
    {
        int const v = vfirst + k * BLOCK;
        if (v < v1)
        {
            int const j0 = (v - v0) * 4;
            float4 o;
            float* op = reinterpret_cast<float*>(&o);
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                xs[k][j] = scaled(lrow, j0 + j, m, invCap, cap, ti);
                op[j] = xs[k][j];
            }
            reinterpret_cast<float4*>(srow)[v - v0] = o;
        }
    }
    OnlineSoftmax s{-FLT_MAX, 0.0f, 0};
    if (rank > 0)
    {
        uint32_t* in = own + P_RING + (static_cast<size_t>(row) * 1024 + tid) * 2;
        s.max = __uint_as_float(poll(in));
        s.sum = __uint_as_float(poll(in + 1));
    }
    ST(0, 2);
#pragma unroll
    for (int k = 0; k < NV; ++k)
    {
        int const v = vfirst + k * BLOCK;
        if (v < v1)
        {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                s = combineOnlineSoftmax(s, OnlineSoftmax{xs[k][j], 1.0f, v * 4 + j});
        }
    }
    if (rank < RANKS - 1)
    {
        uint32_t* out = next_uc + P_RING + (static_cast<size_t>(row) * 1024 + tid) * 2;
        st_mc(out, __float_as_uint(s.max));
        st_mc(out + 1, __float_as_uint(s.sum));
        ST(0, 1);
        return;
    }
    using BR = cub::BlockReduce<OnlineSoftmax, BLOCK>;
    __shared__ typename BR::TempStorage temp;
    const OnlineSoftmax f = BR(temp).Reduce(s, OnlineSoftmaxOp());
    if (tid == 0)
    {
        st_mc(mc + P_FINAL + 2 * row, __float_as_uint(f.max));
        st_mc(mc + P_FINAL + 2 * row + 1, __float_as_uint(f.sum));
    }
    ST(0, 1);
}

// every rank: its rows' (M, S)
__global__ void vpd_merge_kernel(uint32_t* own, int rows, float* stats)
{
    int const row = blockIdx.x * blockDim.x + threadIdx.x;
    ST(1, 0);
    if (row >= rows)
        return;
    if (rows <= 32)
    {
        OnlineSoftmax s{};
        for (int k = 0; k < SPLITS; ++k)
        {
            uint32_t* d = own + P_SPLIT + (static_cast<size_t>(k) * MAX_ROWS + row) * 4;
            OnlineSoftmax p{__uint_as_float(poll(d)), __uint_as_float(poll(d + 1)), static_cast<int>(poll(d + 2))};
            poll(d + 3);
            s = k == 0 ? p : combineOnlineSoftmax(s, p);
        }
        stats[2 * row] = s.max;
        stats[2 * row + 1] = s.sum;
    }
    else
    {
        stats[2 * row] = __uint_as_float(poll(own + P_FINAL + 2 * row));
        stats[2 * row + 1] = __uint_as_float(poll(own + P_FINAL + 2 * row + 1));
    }
    ST(1, 1);
}

// ---- round 1 ------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float relu_local(float const* srow, int j, float M, float scale, float const* prow, int gidx)
{
    // q is the probs kernel's stored product: __fmul_rn keeps `q - p` from contracting into an FMA
    float const q = __fmul_rn(__expf(srow[j] - M), scale);
    float const p = prow != nullptr ? prow[gidx] : 0.0f;
    return max(q - p, 0.0f);
}

// owners publish q at the drafts: P_QD[b][i] (one writer per word)
__global__ void vpd_qdraft_kernel(float const* __restrict__ sbuf, int rank, float const* __restrict__ stats,
    int const* __restrict__ draft_ids, int S, uint32_t* mc)
{
    int const b = blockIdx.x, i = threadIdx.x;
    ST(2, 0);
    if (i < S)
    {
        int const id = draft_ids[b * S + i];
        if (id / SHARD == rank)
        {
            int const row = b * (S + 1) + i;
            float const q
                = __fmul_rn(__expf(sbuf[static_cast<size_t>(row) * SHARD + id - rank * SHARD] - stats[2 * row]),
                    1.0f / stats[2 * row + 1]);
            st_mc(mc + P_QD + b * 8 + i, __float_as_uint(q));
        }
    }
    ST(2, 1);
}

// every rank, one warp per request: the chain's draws and accept loop; dec[b] = (pos, final uniform)
__global__ void vpd_accept_kernel(uint32_t* own, float const* __restrict__ draft_probs,
    int const* __restrict__ slot_ids, int64_t dp_s0, int64_t dp_s1, int const* __restrict__ draft_ids, int S,
    uint64_t const* __restrict__ seed_arr, uint64_t const* __restrict__ offset_arr, int* out_tokens, int* out_accepted,
    int* out_emitted, float* dec)
{
    int const bx = blockIdx.x, lane = threadIdx.x;
    const uint64_t seed = seed_arr[0], offset = offset_arr[0];
    float const* dprow = draft_probs + static_cast<int64_t>(slot_ids[bx]) * dp_s0;
    ST(3, 0);
    __shared__ float s_draw[10], s_pd[8], s_qd[8];
    __shared__ int s_id[8];
    if (lane < S)
    {
        int const id = draft_ids[bx * S + lane];
        s_id[lane] = id;
        s_pd[lane] = dprow[lane * dp_s1 + id];
        s_qd[lane] = __uint_as_float(poll(own + P_QD + bx * 8 + lane));
    }
    if (lane <= S + 1)
    {
        curandStatePhilox4_32_10_t st;
        curand_init(seed, bx, offset + static_cast<uint64_t>(lane), &st);
        s_draw[lane] = curand_uniform(&st);
    }
    __syncwarp();
    if (lane == 0)
    {
        int pos = S;
        for (int i = 0; i < S; ++i)
        {
            if (s_draw[i] * s_pd[i] < s_qd[i])
                out_tokens[bx * (S + 1) + i] = s_id[i];
            else
            {
                pos = i;
                break;
            }
        }
        int acc = pos;
        for (int i = pos; i < S; ++i)
            if (s_draw[i + 1] * s_pd[i] < s_qd[i])
                ++acc;
        out_accepted[bx] += acc;
        out_emitted[bx] += pos;
        dec[2 * bx] = __int_as_float(pos);
        dec[2 * bx + 1] = s_draw[pos < S ? S + 1 : S];
    }
    ST(3, 1);
}

// records of each request's row pos: grid (B, 8 slots); (word 0 unused)
__global__ void __launch_bounds__(CT) vpd_rowspos_kernel(float const* __restrict__ sbuf, int rank,
    float const* __restrict__ stats, float const* __restrict__ draft_probs, int const* __restrict__ slot_ids,
    int64_t dp_s0, int64_t dp_s1, int S, float const* __restrict__ dec, uint32_t* mc)
{
    int const b = blockIdx.x, slot = blockIdx.y, tx = threadIdx.x, lane = tx & 31, warp = tx >> 5;
    ST(4, 0);
    const ShardChunks sc = shard_chunks(rank);
    int const pos = __float_as_int(dec[2 * b]);
    int const row = b * (S + 1) + pos;
    float const M = stats[2 * row], scale = 1.0f / stats[2 * row + 1];
    float const* srow = sbuf + static_cast<size_t>(row) * SHARD;
    float const* prow = pos < S ? draft_probs + static_cast<int64_t>(slot_ids[b]) * dp_s0 + pos * dp_s1 : nullptr;
    uint32_t* rec = mc + P_REC + (static_cast<size_t>(rank) * MAX_B + b) * REC;
    using BRF = cub::BlockReduce<float, CT, BLOCK_REDUCE_WARP_REDUCTIONS>;
    using BRI = cub::BlockReduce<int, CT, BLOCK_REDUCE_WARP_REDUCTIONS>;
    using WRF = cub::WarpReduce<float>;
    __shared__ typename BRF::TempStorage tf;
    __shared__ typename BRI::TempStorage ti_;
    __shared__ typename WRF::TempStorage tw[CT / 32];
    if (slot == 0 && tx == 0)
    {
        st_mc(rec, 0u);
        for (int w = 1 + 2 * NFULL + 2 * SIDE; w < REC; ++w)
            st_mc(rec + w, 0u);
    }
    int chunk, side = 0;
    if (slot < NFULL)
    {
        if (slot >= sc.nfull)
        {
            if (tx == 0)
            {
                st_mc(rec + OFF_FULL + 2 * slot, 0u);
                st_mc(rec + OFF_FULL + 2 * slot + 1, 0u);
            }
            return;
        }
        chunk = sc.full0 + slot;
    }
    else
    {
        side = slot == NFULL ? 1 : 2;
        chunk = side == 1 ? sc.c0 : sc.c1;
        if (!(side == 1 ? sc.lo_shared : sc.hi_shared))
        {
            for (int w = tx; w < SIDE; w += CT)
                st_mc(rec + (side == 1 ? OFF_LO : OFF_HI) + w, 0u);
            return;
        }
    }
    float v[VEC];
    int vi[VEC];
    int const base = chunk * CHUNK + tx * VEC;
    bool const mine = base >= sc.start && base < sc.end;
#pragma unroll
    for (int j = 0; j < VEC; ++j)
    {
        int const g = base + j;
        v[j] = mine ? relu_local(srow, g - sc.start, M, scale, prow, g) : 0.0f;
        vi[j] = mine && v[j] > 0.0f ? g : -1;
    }
    int const mv = BRI(ti_).Reduce(vi, MaxReduceOp{});
    if (side == 0)
    {
        float const sum = BRF(tf).Sum<VEC>(v);
        if (tx == 0)
        {
            st_mc(rec + OFF_FULL + 2 * slot, __float_as_uint(sum));
            st_mc(rec + OFF_FULL + 2 * slot + 1, static_cast<uint32_t>(mv + 1));
        }
        ST(4, 1);
        return;
    }
    int const tb = side == 1 ? split_thread(rank) : split_thread(rank + 1);
    float const part = cub::ThreadReduce(v, ::cuda::std::plus<>{});
    uint32_t* blk = rec + (side == 1 ? OFF_LO : OFF_HI);
    int const ws = tb / 32, ls = tb % 32;
    bool const warp_mine = side == 1 ? warp > ws || (warp == ws && ls == 0) : warp < ws;
    float const wagg = WRF(tw[warp]).Sum(part);
    if (lane == 0)
        st_mc(blk + warp, __float_as_uint(warp_mine ? wagg : 0.0f));
    if (warp == ws && ls != 0)
        st_mc(blk + 32 + lane, __float_as_uint(mine ? part : 0.0f));
    else if (ls == 0 && warp == 0)
        st_mc(blk + 32 + lane, 0u);
    if (tx == 0)
    {
        st_mc(blk + 64, static_cast<uint32_t>(mv + 1));
        st_mc(blk + 65, 0u);
    }
}

// one CTA per request on every rank: chunk sums of row pos -> total, u, stop chunk -> its values -> the sample
__global__ void __launch_bounds__(CT) vpd_final_kernel(uint32_t* own, uint32_t* mc, float const* __restrict__ sbuf,
    int rank, float const* __restrict__ stats, float const* __restrict__ draft_probs, int const* __restrict__ slot_ids,
    int64_t dp_s0, int64_t dp_s1, int S, float const* __restrict__ dec, int* out_tokens)
{
    int const bx = blockIdx.x, tx = threadIdx.x, lane = tx & 31, warp = tx >> 5;
    ST(5, 0);
    using WRF = cub::WarpReduce<float>;
    using Temp = SamplingTempStorage<CT, BLOCK_SCAN_WARP_SCANS, BLOCK_REDUCE_WARP_REDUCTIONS>;
    __shared__ Temp temp_storage;
    __shared__ typename WRF::TempStorage tw[RANKS];
    __shared__ int s_stop;
    __shared__ float s_u, s_agg;
    __shared__ float s_cs[NCHUNK];
    __shared__ int s_cmv[NCHUNK];
    __shared__ uint32_t s_r[RANKS * REC];
    int const pos = __float_as_int(dec[2 * bx]);
    constexpr int REC4 = REC / 4;
    for (int w = tx; w < RANKS * REC4; w += CT)
    {
        int const r = w / REC4, o4 = w % REC4;
        uint32_t* p = own + P_REC + (static_cast<size_t>(r) * MAX_B + bx) * REC + 4 * o4;
        uint32_t a, bb, c, d;
        do
        {
            asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(a), "=r"(bb), "=r"(c), "=r"(d)
                         : "l"(p)
                         : "memory");
        } while (a == SENT || bb == SENT || c == SENT || d == SENT);
        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};" ::"l"(p), "r"(SENT) : "memory");
        uint32_t* q = s_r + r * REC + 4 * o4;
        q[0] = a;
        q[1] = bb;
        q[2] = c;
        q[3] = d;
    }
    __syncthreads();
    ST(5, 1);
    for (int r = 0; r < RANKS; ++r)
    {
        const ShardChunks sc = shard_chunks(r);
        uint32_t const* rec = s_r + r * REC;
        for (int k = tx; k < sc.nfull; k += CT)
        {
            s_cs[sc.full0 + k] = __uint_as_float(rec[OFF_FULL + 2 * k]);
            s_cmv[sc.full0 + k] = static_cast<int>(rec[OFF_FULL + 2 * k + 1]) - 1;
        }
    }
    if (warp < RANKS - 1)
    {
        int const r = warp;
        const ShardChunks sc = shard_chunks(r);
        uint32_t const* lo = s_r + r * REC + OFF_HI;
        uint32_t const* hi = s_r + (r + 1) * REC + OFF_LO;
        int const tb = split_thread(r + 1), ws = tb / 32, ls = tb % 32;
        float const lp = __uint_as_float(lane < ls ? lo[32 + lane] : hi[32 + lane]);
        float const wst = WRF(tw[warp]).Sum(lp);
        if (lane == 0)
        {
            float acc = 0.0f;
            for (int w = 0; w < 32; ++w)
            {
                float a;
                if (w < ws)
                    a = __uint_as_float(lo[w]);
                else if (w == ws && ls != 0)
                    a = wst;
                else
                    a = __uint_as_float(hi[w]);
                acc = w == 0 ? a : acc + a;
            }
            s_cs[sc.c1] = acc;
            s_cmv[sc.c1] = max(static_cast<int>(lo[64]), static_cast<int>(hi[64])) - 1;
        }
    }
    __syncthreads();
    if (tx == 0)
    {
        float total = 0.0f;
        for (int c = 0; c < NCHUNK; ++c)
            total += s_cs[c];
        float const u = dec[2 * bx + 1] * total;
        float aggregate = 0.0f;
        int stop = -1, lv = -1;
        for (int c = 0; c < NCHUNK; ++c)
        {
            if (aggregate + s_cs[c] > u)
            {
                stop = c;
                break;
            }
            if (s_cmv[c] != -1)
                lv = s_cmv[c];
            aggregate += s_cs[c];
        }
        s_stop = stop;
        s_u = u;
        s_agg = aggregate;
        temp_storage.sampled_id = VOCAB;
        temp_storage.last_valid_id = lv;
    }
    __syncthreads();
    ST(5, 2);
    int const stop = s_stop;
    if (stop >= 0)
    {
        int const row = bx * (S + 1) + pos;
        float const M = stats[2 * row], scale = 1.0f / stats[2 * row + 1];
        float const* srow = sbuf + static_cast<size_t>(row) * SHARD;
        float const* prow = pos < S ? draft_probs + static_cast<int64_t>(slot_ids[bx]) * dp_s0 + pos * dp_s1 : nullptr;
        const ShardChunks sc = shard_chunks(rank);
        uint32_t* dst = mc + P_STOP + static_cast<size_t>(bx) * CHUNK;
#pragma unroll
        for (int j = 0; j < VEC; ++j)
        {
            int const e = tx * VEC + j, g = stop * CHUNK + e;
            bool const own_it = (g >= sc.start && g < sc.end) || (rank == RANKS - 1 && g >= VOCAB);
            if (own_it)
            {
                float const x = g < VOCAB ? relu_local(srow, g - sc.start, M, scale, prow, g) : 0.0f;
                st_mc(dst + e, __float_as_uint(x));
            }
        }
        vec_t<float, VEC> pv;
        {
            uint32_t* p = own + P_STOP + static_cast<size_t>(bx) * CHUNK + tx * VEC;
            uint32_t a, bb, c, d;
            do
            {
                asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a), "=r"(bb), "=r"(c), "=r"(d)
                             : "l"(p)
                             : "memory");
            } while (a == SENT || bb == SENT || c == SENT || d == SENT);
            asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};" ::"l"(p), "r"(SENT) : "memory");
            pv[0] = __uint_as_float(a);
            pv[1] = __uint_as_float(bb);
            pv[2] = __uint_as_float(c);
            pv[3] = __uint_as_float(d);
        }
        __syncthreads();
        ST(5, 3);
        float aggregate = s_agg;
        DeviceSamplingFromProb<VEC, CT, BLOCK_SCAN_WARP_SCANS, BLOCK_REDUCE_WARP_REDUCTIONS, true>(
            stop, VOCAB, [&](float x) { return x > 0; }, s_u, pv, aggregate, &temp_storage);
    }
    __syncthreads();
    if (tx == 0)
    {
        int sampled = temp_storage.sampled_id;
        if (sampled == VOCAB)
            sampled = temp_storage.last_valid_id;
        int p = pos;
        out_tokens[bx * (S + 1) + p] = sampled;
        for (++p; p < S + 1; ++p)
            out_tokens[bx * (S + 1) + p] = -1;
    }
    ST(5, 4);
}

} // namespace vpdense

// ---- progress markers: one 32-bit stage word in mapped pinned host memory, written by stream memory
// operations between the kernels (no extra kernels; captured into CUDA graphs as memop nodes). 1 = verify entered,
// 2 = after split / ring, 3 merge, 4 qdraft, 5 accept, 6 rowspos, 7 final. Read on the host without a sync, so a hang
// names the kernel it is in. Silently off where stream memops are unavailable.
namespace vpprog
{
using WriteValue32 = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
static uint32_t* g_host = nullptr;
static CUdeviceptr g_dev = 0;
static WriteValue32 g_wv = nullptr;
static bool g_init = false;

static void init()
{
    if (g_init)
        return;
    g_init = true;
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuStreamWriteValue32", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess
        || q != cudaDriverEntryPointSuccess || fn == nullptr)
        return;
    void* h = nullptr;
    if (cudaHostAlloc(&h, 64 * sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)
        return;
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess)
        return;
    g_host = static_cast<uint32_t*>(h);
    g_host[0] = 7;
    g_dev = reinterpret_cast<CUdeviceptr>(d);
    g_wv = reinterpret_cast<WriteValue32>(fn);
}

static void mark(cudaStream_t s, uint32_t stage)
{
    if (g_wv && g_wv(reinterpret_cast<CUstream>(s), g_dev, stage, 0) != CUDA_SUCCESS)
        g_wv = nullptr;
}
} // namespace vpprog

// ---- bindings -----------------------------------------------------------------------------------------------------
int64_t vpd_parity_words()
{
    return static_cast<int64_t>(vpdense::P_WORDS);
}

void vpd_verify(torch::Tensor local, torch::Tensor temps, double m, double invCap, double cap, int64_t rank,
    int64_t own_ptr, int64_t mc_ptr, int64_t next_ptr, torch::Tensor stats, torch::Tensor sbuf,
    torch::Tensor draft_probs, torch::Tensor slot_ids, int64_t /*max_draft*/, torch::Tensor draft_ids,
    torch::Tensor tokens, torch::Tensor accepted, torch::Tensor emitted, torch::Tensor seed, torch::Tensor offset,
    int64_t progress)
{
    using namespace vpdense;
    int const rows = local.size(0), B = draft_ids.size(0), S = draft_ids.size(1);
    TORCH_CHECK(rows == B * (S + 1) && rows <= MAX_ROWS && B <= MAX_B && S <= 7, "vp_dense: shape");
    TORCH_CHECK(
        draft_probs.dim() == 3 && draft_probs.stride(2) == 1 && draft_probs.size(2) >= VOCAB, "vp_dense: draft probs");
    TORCH_CHECK(slot_ids.numel() >= B && seed.numel() >= 1 && offset.numel() >= 1, "vp_dense: slots / rng");
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto* own = reinterpret_cast<uint32_t*>(own_ptr);
    auto* mc = reinterpret_cast<uint32_t*>(mc_ptr);
    auto* nxt = reinterpret_cast<uint32_t*>(next_ptr);
    auto const* L = reinterpret_cast<__nv_bfloat16 const*>(local.data_ptr());
    float* sb = sbuf.data_ptr<float>();
    float const fm = (float) m, fi = (float) invCap, fc = (float) cap;
    const int64_t s0 = draft_probs.stride(0), s1 = draft_probs.stride(1);
    float const* dp = draft_probs.data_ptr<float>();
    int const* sid = slot_ids.data_ptr<int>();
    // progress marks (memops between the kernels) only when asked: MUSESPARK_OPEN_TEP8_VP_DENSE_PROGRESS
    bool const pm = progress != 0;
    if (pm)
        vpprog::init();
    if (pm)
        vpprog::mark(stream, 1);
    if (rows <= 32)
        vpd_split_kernel<<<rows, SPLIT_BLOCK, 0, stream>>>(
            L, temps.data_ptr<float>(), fm, fi, fc, (int) rank, own, nxt, mc, sb);
    else if (rows <= 128)
        vpd_ring_kernel<1024>
            <<<rows, 1024, 0, stream>>>(L, temps.data_ptr<float>(), fm, fi, fc, (int) rank, own, nxt, mc, sb);
    else
        vpd_ring_kernel<512>
            <<<rows, 512, 0, stream>>>(L, temps.data_ptr<float>(), fm, fi, fc, (int) rank, own, nxt, mc, sb);
    if (pm)
        vpprog::mark(stream, 2);
    vpd_merge_kernel<<<(rows + 63) / 64, 64, 0, stream>>>(own, rows, stats.data_ptr<float>());
    if (pm)
        vpprog::mark(stream, 3);
    auto dec = torch::empty({B, 2}, stats.options());
    vpd_qdraft_kernel<<<B, 32, 0, stream>>>(sb, (int) rank, stats.data_ptr<float>(), draft_ids.data_ptr<int>(), S, mc);
    if (pm)
        vpprog::mark(stream, 4);
    vpd_accept_kernel<<<B, 32, 0, stream>>>(own, dp, sid, s0, s1, draft_ids.data_ptr<int>(), S,
        reinterpret_cast<uint64_t const*>(seed.data_ptr()), reinterpret_cast<uint64_t const*>(offset.data_ptr()),
        tokens.data_ptr<int>(), accepted.data_ptr<int>(), emitted.data_ptr<int>(), dec.data_ptr<float>());
    if (pm)
        vpprog::mark(stream, 5);
    vpd_rowspos_kernel<<<dim3(B, NFULL + 2), CT, 0, stream>>>(
        sb, (int) rank, stats.data_ptr<float>(), dp, sid, s0, s1, S, dec.data_ptr<float>(), mc);
    if (pm)
        vpprog::mark(stream, 6);
    vpd_final_kernel<<<B, CT, 0, stream>>>(own, mc, sb, (int) rank, stats.data_ptr<float>(), dp, sid, s0, s1, S,
        dec.data_ptr<float>(), tokens.data_ptr<int>());
    if (pm)
        vpprog::mark(stream, 7);
}

int64_t vpd_progress()
{
    return vpprog::g_host ? static_cast<int64_t>(*(uint32_t volatile*) vpprog::g_host) : -1;
}

std::vector<int64_t> vpd_ring_occupancy()
{
    int dev = 0, sms = 0, o512 = 0, o1024 = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o512, vpdense::vpd_ring_kernel<512>, 512, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o1024, vpdense::vpd_ring_kernel<1024>, 1024, 0);
    return {sms, o512, o1024};
}

torch::Tensor vpd_stamps()
{
    auto t = torch::empty({8, 384, 8}, torch::TensorOptions().dtype(torch::kInt64));
    cudaMemcpyFromSymbol(t.data_ptr(), vpdense::g_st, sizeof(unsigned long long) * 8 * 384 * 8);
    return t;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("vpd_stamps", &vpd_stamps);
    m.def("vpd_parity_words", &vpd_parity_words);
    m.def("vpd_verify", &vpd_verify);
    m.def("vpd_progress", &vpd_progress);
    m.def("vpd_ring_occupancy", &vpd_ring_occupancy);
}
