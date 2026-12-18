// as_kernels.cuh -- composed decode MoE A2A stack for Muse Spark DEP8.
//
// One chain per MoE layer:  lxm dispatch (lx2 + META)  ->  TRTLLM-Gen FC1/FC2 via
// MoE::Runner on the dispatch-written routing metadata  ->  post-expert-norm finalize (CUDA port of the Triton
// kernel, bitwise target) that pushes each finalized row into the source's combine-in buffer (shf) and
// resets the consumed dispatch slots (lx2)  ->  a2a_hop shc combine (poll + production reduce tree, GDS at its end).
//
// LX region (symmetric MNNVL, one copy per layer parity, every 32-bit word 0x80000000 = SENT unless it holds the
// current layer's payload).  Rows are s * rmax + c (source s, source token c), n = ep * rmax rows this round, so the
// arrays are the expert input with the same row count as the v2 receive buffer:
//   x [n][2048] | sf [n][256] | scales [n][8 bf16] | ids [n][8 int32] | wr [n][8 u16] (META) | hist [ep][32 u16] (META)
// Parity `par` is supplied by the host (layer counter) because the expert kernels take fixed pointers; the dispatch
// checks it against the epoch words of the a2a_hop hop region ((epochC + 1) >> 1 & 1) and traps on a mismatch.
//
// META (#11) on the lx layout: the sender CTA (c, j) also ships, for a routed row, the within-source ranks of its 8
// experts (rank of token c among this source's tokens that chose the same expert) in one more 16-B chunk, and CTA (0,
// j) ships this source's histogram of j's 32 local experts (64 B).  Every receiving CTA polls all histograms, computes
// the counts, padded CTA offsets and per-source offsets, and writes the TRTLLM-Gen routing metadata of its row
// (expanded_idx_to_permuted_idx, permuted_idx_to_token_idx); CTAs with j == 0 write the CTA tables, CTA (0, 0) the
// totals.  Expanded order: perm = ctaoff[e] * tile + srcoff[s][e] + rank-within-source (the order p2/fused_send proved
// against TRTLLM-Gen's deterministic fields).  Values written are < 0x80000000 by construction (ranks <= 255, counts <=
// 256), so the in-band validity needs no canonicalisation for META words.
#pragma once
#include "hop_kernels.cuh"
#include <cuda_bf16.h>
#include <stdint.h>

namespace astk
{
using namespace hop;

constexpr uint32_t kW = 0x80000000u;
constexpr int kLXMaxTok = 256;
constexpr int kQSc = 144, kQIds = 145, kQWr = 147;
constexpr int kMaxLocal = 32;

__host__ __device__ inline int64_t lx_par_bytes(int ep)
{
    return hy_round((int64_t) ep * kLXMaxTok * 2368 + (int64_t) ep * 64, 65536);
}

__host__ __device__ inline int64_t lx_bytes(int ep)
{
    return 2 * lx_par_bytes(ep);
}

// byte offset inside one parity copy of chunk q of row `row` (n rows this round)
__host__ __device__ inline int64_t lx_off(int64_t n, int64_t row, int q)
{
    if (q < 128)
        return row * 2048 + (int64_t) q * 16;
    if (q < 144)
        return n * 2048 + row * 256 + (int64_t) (q - 128) * 16;
    if (q == 144)
        return n * 2304 + row * 16;
    if (q < 147)
        return n * 2320 + row * 32 + (int64_t) (q - 145) * 16;
    return n * 2352 + row * 16; // q == 147 (META within-source ranks)
}

__host__ __device__ inline int64_t lx_hist_off(int64_t n, int s, int h)
{
    return n * 2368 + (int64_t) s * 64 + (int64_t) h * 16;
}

struct LXMArgs
{
    int32_t const* experts; // [L, 8] local top-k ids
    uint8_t const* q;       // [L, 2048] fp4 payload (local)
    uint8_t const* qs;      // [L, 256] sf
    uint8_t const* sc;      // [L, 16 B] bf16 x 8 routing weights
    uint8_t* lx0;           // LX row 0 (rank r at lx0 + r * lx_stride)
    int64_t lx_stride;
    uint8_t* ws0;           // NVLinkOneSided workspace row 0 (topk_target / topk_send)
    int64_t ws_stride;
    uint8_t* sy0;           // hop region row 0 (epoch words, CIN)
    int64_t sy_stride;
    int64_t off_topk_target, off_topk_send;
    int32_t* e2p; // META outputs
    int32_t* p2t;
    int32_t* cta_batch;
    int32_t* cta_mnlim;
    int32_t* num_nonexit;
    int32_t* perm_size;
    int64_t timeout;
    int64_t spin_pre_ns;  // gate test: spin before the META stores
    int64_t spin_post_ns; // gate test: spin between the META stores and the (late) trigger
    uint64_t* stamps;
    int ep, me, L, rmax, ep_base, ep_rem, par, loc_off, nloc, tile_log2, trig_mode, pad_;
};

struct FinArgs
{
    __nv_bfloat16 const* g2; // gemm2 output [g2_rows, g2_rs] bf16
    int64_t g2_rs;
    int32_t const* e2p;      // [n * 8]
    __nv_bfloat16 const* w;  // [n * 8] routing weights
    __nv_bfloat16 const* nw; // [4096] post-expert norm weight (stored gamma - 1)
    __nv_bfloat16* out;      // local mode output [n, 4096]
    uint8_t* lx0;
    int64_t lx_stride;
    uint8_t* sy0;
    int64_t sy_stride;
    float eps;
    int g2_rows, me, ep, rmax, par, flags, trig_mode, meta, pad_;
};

DEP8_DI bool w_ok(uint4 v)
{
    return v.x != kW && v.y != kW && v.z != kW && v.w != kW;
}

DEP8_DI uint32_t canon_w(uint32_t x)
{
    return x == kW ? 0u : x;
}

DEP8_DI uint4 ldv4(void const* p)
{
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

DEP8_DI void stv4(void* p, uint4 v)
{
    asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

DEP8_DI void spin_ns(int64_t ns)
{
    if (ns <= 0)
        return;
    uint64_t const t0 = gtime();
    while (gtime() - t0 < (uint64_t) ns)
    {
    }
}

DEP8_DI void lx_trap(char const* what, int me, int peer, int slot)
{
    printf("[a2a_stack] %s: rank %d peer %d slot %d\n", what, me, peer, slot);
    asm volatile("trap;");
}

// lean dispatch: sources per receive group of lxm_dispatch_tok_kernel<..., LEAN = true> (L1). 4 sources keep
// vq + v0 (8 registers each) in flight under launch_bounds(160, 5); a compile-only build may try 6 / 8.
#ifndef AS_LEAN_RX_BATCH
#define AS_LEAN_RX_BATCH 4
#endif

// lab-only role stamps of the token-grid dispatch's STAMP builds: slot i written by thread t
#define AS_STAMP_T(i, t)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        if (STAMP && tid == (t))                                                                                       \
            st[(i)] = gtime();                                                                                         \
    } while (0)

#define AS_STAMP(i)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (STAMP && tid == 0)                                                                                         \
            st[(i)] = gtime();                                                                                         \
    } while (0)

// ==================================================================================================================
// lxm dispatch: grid = rmax * ep CTAs, CTA b: c = b / ep (source token / slot), j = b % ep (target / source peer);
// block 160.  Thread roles: 0-1 ids chunks, 2-146 data chunks 0-144, 147 META wr chunk, 148-159 META histograms.
// ==================================================================================================================
template <bool META, bool STAMP>
__global__ void __launch_bounds__(160, 5) lxm_dispatch_kernel(const LXMArgs a)
{
    __shared__ int s_wcnt[5][8];
    __shared__ int s_hloc[kMaxLocal];
    __shared__ int s_hist[8][kMaxLocal];
    __shared__ int s_srcoff[8][kMaxLocal];
    __shared__ int s_ctaoff[kMaxLocal];
    __shared__ int s_rids[8];
    __shared__ int s_rwr[8];
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int const c = blockIdx.x / a.ep, j = blockIdx.x - (blockIdx.x / a.ep) * a.ep;
    int64_t const n = (int64_t) a.ep * a.rmax;
    uint64_t* st = STAMP ? a.stamps + (size_t) blockIdx.x * 32 : nullptr;
    bool const has_tok = c < a.L;
    uint8_t* const my_sy = a.sy0 + (int64_t) a.me * a.sy_stride;
    if (META)
    {
        if (tid < kMaxLocal)
            s_hloc[tid] = 0;
        if (tid < 40)
            s_wcnt[tid >> 3][tid & 7] = 0;
        __syncthreads();
    }
    AS_STAMP(0);
    cudaGridDependencySynchronize();
    AS_STAMP(1);
    if (a.trig_mode == 0)
        cudaTriggerProgrammaticLaunchCompletion();
    // ---- concurrent loads after the wait: epoch, token c's ids (lanes 0-7 of every warp), the payload chunk, and
    //      (META) token tid's ids ----
    uint32_t const e = *reinterpret_cast<uint32_t const volatile*>(my_sy + kHyOffEpochC) + 1u;
    int const q2 = tid < 2 ? kQIds + tid : tid - 2;
    int const id2 = (has_tok && lane < 8) ? a.experts[c * 8 + lane] : -1;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (has_tok && tid >= 2 && tid < 147)
    {
        uint8_t const* sp;
        if (q2 < 128)
            sp = a.q + (int64_t) c * 2048 + q2 * 16;
        else if (q2 < 144)
            sp = a.qs + (int64_t) c * 256 + (q2 - 128) * 16;
        else
            sp = a.sc + (int64_t) c * 16;
        v = *reinterpret_cast<uint4 const*>(sp);
    }
    int4 ta = make_int4(-1, -1, -1, -1), tb = make_int4(-1, -1, -1, -1);
    if (META && tid < a.L)
    {
        ta = reinterpret_cast<int4 const*>(a.experts)[tid * 2];
        tb = reinterpret_cast<int4 const*>(a.experts)[tid * 2 + 1];
    }
    if ((int) ((e >> 1) & 1u) != a.par)
        lx_trap("parity mismatch (host layer counter vs epoch words)", a.me, (int) e, a.par);
    int64_t const pbase = (int64_t) a.par * lx_par_bytes(a.ep);
    int const r = id2 >= 0 ? v2_target_rank(id2, a.ep_base, a.ep_rem) : -1000 - lane;
    bool const routed = __ballot_sync(0xffffffffu, lane < 8 && id2 >= 0 && r == j) != 0u;
    if (tid < 32 && j == 0 && has_tok)
    {
        unsigned const same = __match_any_sync(0xffffffffu, r);
        bool const keep = id2 >= 0 && (__ffs(same) - 1) == lane;
        if (lane < 8)
        {
            reinterpret_cast<int*>(a.ws0 + (int64_t) a.me * a.ws_stride + a.off_topk_target)[c * 8 + lane]
                = keep ? r : -1;
            reinterpret_cast<int*>(a.ws0 + (int64_t) a.me * a.ws_stride + a.off_topk_send)[c * 8 + lane]
                = keep ? c : -1;
        }
    }
    int const bsel = (q2 >= kQIds && q2 < kQWr) ? 4 * (q2 - kQIds) : 0;
    int const i0 = __shfl_sync(0xffffffffu, id2, bsel), i1 = __shfl_sync(0xffffffffu, id2, bsel + 1);
    int const i2 = __shfl_sync(0xffffffffu, id2, bsel + 2), i3 = __shfl_sync(0xffffffffu, id2, bsel + 3);
    int64_t const my_row = (int64_t) a.me * a.rmax + c; // row of my token c at target j
    uint8_t* const tgt = a.lx0 + (int64_t) j * a.lx_stride + pbase;
    AS_STAMP(2);
    // ---- send ids + payload (sends never depend on receives) ----
    if (tid < 147 && (q2 >= kQIds || routed))
    {
        if (q2 >= kQIds)
            v = routed ? make_uint4((uint32_t) i0, (uint32_t) i1, (uint32_t) i2, (uint32_t) i3)
                       : make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
        v = make_uint4(canon_w(v.x), canon_w(v.y), canon_w(v.z), canon_w(v.w));
        uint8_t* dp = tgt + lx_off(n, my_row, q2);
        if (j == a.me)
            *reinterpret_cast<uint4*>(dp) = v;
        else
            stv4(dp, v);
    }
    // ---- META sender: within-source ranks of token c's experts; CTA c == 0: histogram of j's local experts ----
    if (META)
    {
        bool const tv = tid < a.L;
        int const t_ids[8] = {ta.x, ta.y, ta.z, ta.w, tb.x, tb.y, tb.z, tb.w};
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            int const idk = __shfl_sync(0xffffffffu, id2, k);
            bool hit = false;
#pragma unroll
            for (int u = 0; u < 8; ++u)
                hit |= t_ids[u] == idk;
            bool const m = tv && has_tok && tid < c && idk >= 0 && hit;
            unsigned const bm = __ballot_sync(0xffffffffu, m);
            if (lane == 0 && bm)
                s_wcnt[warp][k] += __popc(bm);
        }
        if (c == 0 && tv)
        {
            int const lo = j * a.ep_base;
#pragma unroll
            for (int u = 0; u < 8; ++u)
                if (t_ids[u] >= lo && t_ids[u] < lo + a.nloc)
                    atomicAdd(&s_hloc[t_ids[u] - lo], 1);
        }
        // Rounds of more tokens than threads (verify steps: up to kLXMaxTok = 256 rows per rank, block 160): the same
        // two counts over tokens t = base + tid, base = 160, 320, ...; a uniform loop, so every warp's ballots are
        // full-warp. Not entered when L <= blockDim.x (the band up to 160 tokens runs the code above alone).
        for (int base = blockDim.x; base < a.L; base += blockDim.x)
        {
            int const t = base + tid;
            bool const tv2 = t < a.L;
            int4 ua = make_int4(-1, -1, -1, -1), ub = make_int4(-1, -1, -1, -1);
            if (tv2)
            {
                ua = reinterpret_cast<int4 const*>(a.experts)[t * 2];
                ub = reinterpret_cast<int4 const*>(a.experts)[t * 2 + 1];
            }
            int const u_ids[8] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
#pragma unroll
            for (int k = 0; k < 8; ++k)
            {
                int const idk = __shfl_sync(0xffffffffu, id2, k);
                bool hit = false;
#pragma unroll
                for (int u = 0; u < 8; ++u)
                    hit |= u_ids[u] == idk;
                bool const m = tv2 && has_tok && t < c && idk >= 0 && hit;
                unsigned const bm = __ballot_sync(0xffffffffu, m);
                if (lane == 0 && bm)
                    s_wcnt[warp][k] += __popc(bm);
            }
            if (c == 0 && tv2)
            {
                int const lo = j * a.ep_base;
#pragma unroll
                for (int u = 0; u < 8; ++u)
                    if (u_ids[u] >= lo && u_ids[u] < lo + a.nloc)
                        atomicAdd(&s_hloc[u_ids[u] - lo], 1);
            }
        }
        __syncthreads();
        if (tid == kQWr && routed && j != a.me)
        {
            uint32_t w[8];
#pragma unroll
            for (int k = 0; k < 8; ++k)
                w[k] = (uint32_t) (s_wcnt[0][k] + s_wcnt[1][k] + s_wcnt[2][k] + s_wcnt[3][k] + s_wcnt[4][k]);
            stv4(tgt + lx_off(n, my_row, kQWr),
                make_uint4(w[0] | (w[1] << 16), w[2] | (w[3] << 16), w[4] | (w[5] << 16), w[6] | (w[7] << 16)));
        }
        if (c == 0 && tid >= 148 && tid < 152)
        {
            int const h = tid - 148;
            uint32_t const* hl = reinterpret_cast<uint32_t const*>(s_hloc) + 8 * h;
            stv4(tgt + lx_hist_off(n, a.me, h),
                make_uint4(hl[0] | (hl[1] << 16), hl[2] | (hl[3] << 16), hl[4] | (hl[5] << 16), hl[6] | (hl[7] << 16)));
        }
        if (j == a.me && tid < 8)
        {
            s_rids[tid] = routed ? __shfl_sync(0x000000ffu, id2, tid) : -1;
            s_rwr[tid] = s_wcnt[0][tid] + s_wcnt[1][tid] + s_wcnt[2][tid] + s_wcnt[3][tid] + s_wcnt[4][tid];
        }
    }
    AS_STAMP(3);
    // ---- receive slot c from source j (poll in place: the arrays are the expert input) ----
    uint8_t* const mine = a.lx0 + (int64_t) a.me * a.lx_stride + pbase;
    if (j != a.me && (tid < 147 || (META && tid == kQWr)))
    {
        int64_t const row = (int64_t) j * a.rmax + c;
        int const q = tid < 147 ? q2 : kQWr;
        uint8_t const* pq = mine + lx_off(n, row, q);
        uint8_t const* p0 = mine + lx_off(n, row, kQIds);
        long long const t0 = clock64();
        uint4 vq, v0;
        while (true)
        {
            vq = ldv4(pq);
            if (q == kQIds || q == kQIds + 1)
            {
                if (w_ok(vq))
                    break;
            }
            else
            {
                v0 = ldv4(p0);
                if (w_ok(v0) && ((int) v0.x == -1 || w_ok(vq)))
                    break;
            }
            if (clock64() - t0 > a.timeout)
                v2_timeout_trap("lxm dispatch", a.me, j, c);
        }
        if (META)
        {
            if (q == kQIds || q == kQIds + 1)
            {
                int const o = 4 * (q - kQIds);
                s_rids[o] = (int) vq.x;
                s_rids[o + 1] = (int) vq.y;
                s_rids[o + 2] = (int) vq.z;
                s_rids[o + 3] = (int) vq.w;
            }
            else if (q == kQWr && (int) v0.x != -1)
            {
                s_rwr[0] = (int) (vq.x & 0xffffu);
                s_rwr[1] = (int) (vq.x >> 16);
                s_rwr[2] = (int) (vq.y & 0xffffu);
                s_rwr[3] = (int) (vq.y >> 16);
                s_rwr[4] = (int) (vq.z & 0xffffu);
                s_rwr[5] = (int) (vq.z >> 16);
                s_rwr[6] = (int) (vq.w & 0xffffu);
                s_rwr[7] = (int) (vq.w >> 16);
            }
        }
    }
    if (META && tid >= 148)
    {
        for (int i = tid - 148; i < a.ep * 4; i += 12)
        {
            int const s = i >> 2, h = i & 3;
            uint8_t const* ph = mine + lx_hist_off(n, s, h);
            long long const t0 = clock64();
            uint4 vh = ldv4(ph);
            while (!w_ok(vh))
            {
                if (clock64() - t0 > a.timeout)
                    v2_timeout_trap("lxm histogram", a.me, s, h);
                vh = ldv4(ph);
            }
            int* hs = &s_hist[s][8 * h];
            hs[0] = (int) (vh.x & 0xffffu);
            hs[1] = (int) (vh.x >> 16);
            hs[2] = (int) (vh.y & 0xffffu);
            hs[3] = (int) (vh.y >> 16);
            hs[4] = (int) (vh.z & 0xffffu);
            hs[5] = (int) (vh.z >> 16);
            hs[6] = (int) (vh.w & 0xffffu);
            hs[7] = (int) (vh.w >> 16);
        }
    }
    AS_STAMP(4);
    if (META)
    {
        __syncthreads();
        if (warp == 0)
        {
            int const el = lane;
            int tot = 0;
            if (el < a.nloc)
                for (int s = 0; s < a.ep; ++s)
                {
                    s_srcoff[s][el] = tot;
                    tot += s_hist[s][el];
                }
            int const tile = 1 << a.tile_log2;
            int const ncta = el < a.nloc ? (tot + tile - 1) >> a.tile_log2 : 0;
            int inc = ncta;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1)
            {
                int const nn = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off)
                    inc += nn;
            }
            int const off0 = inc - ncta;
            int const total = __shfl_sync(0xffffffffu, inc, 31);
            if (el < a.nloc)
                s_ctaoff[el] = off0;
            if (a.spin_pre_ns > 0 && lane == 0)
                spin_ns(a.spin_pre_ns);
            __syncwarp();
            if (j == 0 && el < a.nloc && (el % a.rmax) == c)
                for (int jj = 0; jj < ncta; ++jj)
                {
                    a.cta_batch[off0 + jj] = el;
                    int const lim1 = (off0 + jj + 1) << a.tile_log2;
                    int const lim2 = (off0 << a.tile_log2) + tot;
                    a.cta_mnlim[off0 + jj] = lim1 < lim2 ? lim1 : lim2;
                }
            if (c == 0 && j == 0 && lane == 0)
            {
                *a.num_nonexit = total;
                *a.perm_size = total << a.tile_log2;
            }
            if (lane < 8)
            {
                int const k = lane;
                int64_t const row = (int64_t) j * a.rmax + c;
                int perm = -1;
                int const id = s_rids[k];
                if (s_rids[0] != -1)
                {
                    int const e2 = id - a.loc_off;
                    if (id >= 0 && e2 >= 0 && e2 < a.nloc)
                    {
                        perm = (s_ctaoff[e2] << a.tile_log2) + s_srcoff[j][e2] + s_rwr[k];
                        a.p2t[perm] = (int) row;
                    }
                }
                a.e2p[row * 8 + k] = perm;
            }
        }
    }
    if (blockIdx.x == 0 && tid == 0)
        *reinterpret_cast<uint32_t volatile*>(my_sy + kHyOffEpochD) = e;
    if (a.trig_mode == 1)
    {
        if (a.spin_post_ns > 0 && tid == 0)
            spin_ns(a.spin_post_ns);
        __syncthreads(); // the CTA triggers only after warp 0's META stores
        cudaTriggerProgrammaticLaunchCompletion();
    }
    if (STAMP)
    {
        __syncthreads();
        AS_STAMP(6);
    }
}

// ==================================================================================================================
// lxm dispatch, token grid: the same one-hop dispatch with the same global writes as
// lxm_dispatch_kernel, decomposed as grid = rmax CTAs, CTA c = source token / slot c, looping over the ep peers j on
// both sides (block 160, the same thread roles). Token c's within-source ranks are computed once (the rmax * ep grid
// recomputes them in each of the ep CTAs of token c), the source histograms of all targets are built by CTA 0 in one
// pass, the receive side polls the ep histograms once per CTA (not once per (c, j)), and the grid is one wave.
// Every write keeps its address, value and writer condition with j looped (checked by a CPU emulation).
// EP-generalized: <MAX_SRC, MAX_LOC> bounds every [source][local expert] array; the EP x local
// product is the model's 256 experts at every size, so the arrays keep their 256 ints. <8, 32> serves EP <= 8 and is
// the pre-stack16 kernel (the same source with the literals named); <16, 16> serves EP 9..16; <32, 8> serves EP 17..32
// (one histogram chunk per source). A source's META
// histogram is MAX_LOC / 8 chunks of 8 u16 counts: the sender threads 148.., the receiver's chunk loop and the layout
// [ep][64 B] agree on it, and fin2's reset of 4 chunks per source covers both sizes (checked by a CPU
// emulation).
// ==================================================================================================================
template <int MAX_SRC, int MAX_LOC, bool META, bool STAMP, bool LEAN = false>
__global__ void __launch_bounds__(160, 5) lxm_dispatch_tok_kernel(const LXMArgs a)
{
    static_assert(MAX_SRC * MAX_LOC == 256, "the [source][local expert] arrays hold the model's 256 experts");
    static_assert(MAX_LOC % 8 == 0 && MAX_LOC <= 32, "the warp-0 table holds one expert per lane; 8 counts per chunk");
    // <32, 8>: the per-source arrays s_rids / s_rwr ([MAX_SRC][8]) are initialised by a block-stride
    // loop, so MAX_SRC * 8 may exceed the 160 threads (<32, 8>: 256 entries); the fixed roles (ids 0-1, data 2-146,
    // META wr 147, histograms 148..) do not depend on MAX_SRC.
    static_assert(148 + MAX_LOC / 8 <= 160, "thread roles of the 160-thread block");
    constexpr int kHistChunks = MAX_LOC / 8; // 16-B chunks of 8 u16 counts per source
    constexpr int kHistLog2 = kHistChunks == 4 ? 2 : (kHistChunks == 2 ? 1 : 0);
    static_assert((1 << kHistLog2) == kHistChunks, "the chunk count is a power of two");
    // lean (LEAN = true): sources per receive group (L1) and histogram chunks per META thread (L2)
    constexpr int kRxBatch = AS_LEAN_RX_BATCH;
    constexpr int kHistPer = (MAX_SRC * kHistChunks + 11) / 12;
    static_assert(kRxBatch >= 1 && kRxBatch <= 16 && 12 * kHistPer >= MAX_SRC * kHistChunks && kHistPer <= 8,
        "lean receive groups");
    __shared__ int s_wcnt[5][8];
    __shared__ int s_hloc[MAX_SRC][MAX_LOC];
    __shared__ int s_hist[MAX_SRC][MAX_LOC];
    __shared__ int s_srcoff[MAX_SRC][MAX_LOC];
    __shared__ int s_ctaoff[MAX_LOC];
    __shared__ int s_rids[MAX_SRC][8];
    __shared__ int s_rwr[MAX_SRC][8];
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int const c = blockIdx.x;
    int64_t const n = (int64_t) a.ep * a.rmax;
    uint64_t* st = STAMP ? a.stamps + (size_t) blockIdx.x * 32 : nullptr;
    bool const has_tok = c < a.L;
    uint8_t* const my_sy = a.sy0 + (int64_t) a.me * a.sy_stride;
    if (META)
    {
        for (int i = tid; i < MAX_SRC * MAX_LOC; i += blockDim.x)
            (&s_hloc[0][0])[i] = 0;
        if (tid < 40)
            s_wcnt[tid >> 3][tid & 7] = 0;
        for (int i = tid; i < MAX_SRC * 8; i += blockDim.x)
        {
            (&s_rids[0][0])[i] = -1;
            (&s_rwr[0][0])[i] = 0;
        }
        __syncthreads();
    }
    AS_STAMP(0);
    cudaGridDependencySynchronize();
    AS_STAMP(1);
    if (a.trig_mode == 0)
        cudaTriggerProgrammaticLaunchCompletion();
    // ---- loads after the wait: epoch, token c's ids (lanes 0-7 of every warp), the payload chunk, (META) token tid's
    // ids
    uint32_t const e = *reinterpret_cast<uint32_t const volatile*>(my_sy + kHyOffEpochC) + 1u;
    int const q2 = tid < 2 ? kQIds + tid : tid - 2;
    int const id2 = (has_tok && lane < 8) ? a.experts[c * 8 + lane] : -1;
    uint4 vpay = make_uint4(0, 0, 0, 0);
    if (has_tok && tid >= 2 && tid < 147)
    {
        uint8_t const* sp;
        if (q2 < 128)
            sp = a.q + (int64_t) c * 2048 + q2 * 16;
        else if (q2 < 144)
            sp = a.qs + (int64_t) c * 256 + (q2 - 128) * 16;
        else
            sp = a.sc + (int64_t) c * 16;
        vpay = *reinterpret_cast<uint4 const*>(sp);
    }
    int4 ta = make_int4(-1, -1, -1, -1), tb = make_int4(-1, -1, -1, -1);
    if (META && tid < a.L)
    {
        ta = reinterpret_cast<int4 const*>(a.experts)[tid * 2];
        tb = reinterpret_cast<int4 const*>(a.experts)[tid * 2 + 1];
    }
    // lean (L3): the second META pass's ids (tokens blockDim.x + tid) load here, with the first pass's, instead of
    // after the first pass's ballots (one dependent load round trip less; the same addresses, values and condition)
    int4 ua0 = make_int4(-1, -1, -1, -1), ub0 = make_int4(-1, -1, -1, -1);
    if (LEAN && META && (int) blockDim.x + tid < a.L)
    {
        ua0 = reinterpret_cast<int4 const*>(a.experts)[((int) blockDim.x + tid) * 2];
        ub0 = reinterpret_cast<int4 const*>(a.experts)[((int) blockDim.x + tid) * 2 + 1];
    }
    if ((int) ((e >> 1) & 1u) != a.par)
        lx_trap("parity mismatch (host layer counter vs epoch words)", a.me, (int) e, a.par);
    int64_t const pbase = (int64_t) a.par * lx_par_bytes(a.ep);
    int const r = id2 >= 0 ? v2_target_rank(id2, a.ep_base, a.ep_rem) : -1000 - lane;
    // the combine's tables (the j == 0 CTAs of the rmax * ep grid)
    if (tid < 32 && has_tok)
    {
        unsigned const same = __match_any_sync(0xffffffffu, r);
        bool const keep = id2 >= 0 && (__ffs(same) - 1) == lane;
        if (lane < 8)
        {
            reinterpret_cast<int*>(a.ws0 + (int64_t) a.me * a.ws_stride + a.off_topk_target)[c * 8 + lane]
                = keep ? r : -1;
            reinterpret_cast<int*>(a.ws0 + (int64_t) a.me * a.ws_stride + a.off_topk_send)[c * 8 + lane]
                = keep ? c : -1;
        }
    }
    int const bsel = (q2 >= kQIds && q2 < kQWr) ? 4 * (q2 - kQIds) : 0;
    int const i0 = __shfl_sync(0xffffffffu, id2, bsel), i1 = __shfl_sync(0xffffffffu, id2, bsel + 1);
    int const i2 = __shfl_sync(0xffffffffu, id2, bsel + 2), i3 = __shfl_sync(0xffffffffu, id2, bsel + 3);
    int64_t const my_row = (int64_t) a.me * a.rmax + c; // row of my token c at every target
    // ---- META, once per token: within-source ranks of token c's experts; CTA 0: the histograms of every target ----
    if (META)
    {
        bool const tv = tid < a.L;
        int const t_ids[8] = {ta.x, ta.y, ta.z, ta.w, tb.x, tb.y, tb.z, tb.w};
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            int const idk = __shfl_sync(0xffffffffu, id2, k);
            bool hit = false;
#pragma unroll
            for (int u = 0; u < 8; ++u)
                hit |= t_ids[u] == idk;
            bool const m = tv && has_tok && tid < c && idk >= 0 && hit;
            unsigned const bm = __ballot_sync(0xffffffffu, m);
            if (lane == 0 && bm)
                s_wcnt[warp][k] += __popc(bm);
        }
        if (c == 0 && tv)
        {
#pragma unroll
            for (int u = 0; u < 8; ++u)
                if (t_ids[u] >= 0)
                {
                    int const jj = v2_target_rank(t_ids[u], a.ep_base, a.ep_rem);
                    int const el = t_ids[u] - jj * a.ep_base;
                    if (jj >= 0 && jj < a.ep && el >= 0 && el < a.nloc)
                        atomicAdd(&s_hloc[jj][el], 1);
                }
        }
        for (int base = blockDim.x; base < a.L; base += blockDim.x)
        {
            int const t = base + tid;
            bool const tv2 = t < a.L;
            int4 ua = make_int4(-1, -1, -1, -1), ub = make_int4(-1, -1, -1, -1);
            if (LEAN && base == (int) blockDim.x)
            {
                ua = ua0;
                ub = ub0;
            }
            else if (tv2)
            {
                ua = reinterpret_cast<int4 const*>(a.experts)[t * 2];
                ub = reinterpret_cast<int4 const*>(a.experts)[t * 2 + 1];
            }
            int const u_ids[8] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
#pragma unroll
            for (int k = 0; k < 8; ++k)
            {
                int const idk = __shfl_sync(0xffffffffu, id2, k);
                bool hit = false;
#pragma unroll
                for (int u = 0; u < 8; ++u)
                    hit |= u_ids[u] == idk;
                bool const m = tv2 && has_tok && t < c && idk >= 0 && hit;
                unsigned const bm = __ballot_sync(0xffffffffu, m);
                if (lane == 0 && bm)
                    s_wcnt[warp][k] += __popc(bm);
            }
            if (c == 0 && tv2)
            {
#pragma unroll
                for (int u = 0; u < 8; ++u)
                    if (u_ids[u] >= 0)
                    {
                        int const jj = v2_target_rank(u_ids[u], a.ep_base, a.ep_rem);
                        int const el = u_ids[u] - jj * a.ep_base;
                        if (jj >= 0 && jj < a.ep && el >= 0 && el < a.nloc)
                            atomicAdd(&s_hloc[jj][el], 1);
                    }
            }
        }
        __syncthreads();
    }
    AS_STAMP(2);
    // ---- send: ids + payload (+ META wr chunk, + CTA 0's histogram) to every peer j (sends never depend on receives)
    uint32_t wr4[4] = {0u, 0u, 0u, 0u};
    if (META && tid == kQWr)
    {
        uint32_t w[8];
#pragma unroll
        for (int k = 0; k < 8; ++k)
            w[k] = (uint32_t) (s_wcnt[0][k] + s_wcnt[1][k] + s_wcnt[2][k] + s_wcnt[3][k] + s_wcnt[4][k]);
        wr4[0] = w[0] | (w[1] << 16);
        wr4[1] = w[2] | (w[3] << 16);
        wr4[2] = w[4] | (w[5] << 16);
        wr4[3] = w[6] | (w[7] << 16);
    }
    for (int j = 0; j < a.ep; ++j)
    {
        bool const routed = __ballot_sync(0xffffffffu, lane < 8 && id2 >= 0 && r == j) != 0u;
        uint8_t* const tgt = a.lx0 + (int64_t) j * a.lx_stride + pbase;
        if (tid < 147 && (q2 >= kQIds || routed))
        {
            uint4 v = vpay;
            if (q2 >= kQIds)
                v = routed ? make_uint4((uint32_t) i0, (uint32_t) i1, (uint32_t) i2, (uint32_t) i3)
                           : make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
            v = make_uint4(canon_w(v.x), canon_w(v.y), canon_w(v.z), canon_w(v.w));
            uint8_t* dp = tgt + lx_off(n, my_row, q2);
            if (j == a.me)
                *reinterpret_cast<uint4*>(dp) = v;
            else
                stv4(dp, v);
        }
        if (META)
        {
            if (c == 0 && tid >= 148 && tid < 148 + kHistChunks)
            {
                int const h = tid - 148;
                uint32_t const* hl = reinterpret_cast<uint32_t const*>(&s_hloc[j][0]) + 8 * h;
                stv4(tgt + lx_hist_off(n, a.me, h),
                    make_uint4(
                        hl[0] | (hl[1] << 16), hl[2] | (hl[3] << 16), hl[4] | (hl[5] << 16), hl[6] | (hl[7] << 16)));
            }
            if (tid == kQWr && routed && j != a.me)
                stv4(tgt + lx_off(n, my_row, kQWr), make_uint4(wr4[0], wr4[1], wr4[2], wr4[3]));
            if (j == a.me && tid < 8)
            {
                s_rids[j][tid] = routed ? __shfl_sync(0x000000ffu, id2, tid) : -1;
                s_rwr[j][tid] = s_wcnt[0][tid] + s_wcnt[1][tid] + s_wcnt[2][tid] + s_wcnt[3][tid] + s_wcnt[4][tid];
            }
        }
    }
    AS_STAMP(3);
    // ---- receive slot c from every source j != me (poll in place: the arrays are the expert input) ----
    uint8_t* const mine = a.lx0 + (int64_t) a.me * a.lx_stride + pbase;
    if (tid < 147 || (META && tid == kQWr))
    {
        if constexpr (LEAN)
        {
            // lean (L1): the sources in groups of kRxBatch. Every pending source's loads of the group (this thread's
            // chunk, and the ids chunk it is gated on) are issued before any is tested, so a group whose rows have
            // landed costs one load round trip (the served loop pays one per source). Per source: the served break
            // condition, the served META captures (values as loaded when the condition first holds), the same trap.
            int const q = tid < 147 ? q2 : kQWr;
            bool const idq = q == kQIds || q == kQIds + 1;
            // lx_off(n, row, q) is affine in row for a fixed chunk q (n is the round's), so row j * rmax + c of source
            // j is the source-0 address + j x (the address step of rmax rows): the same addresses as lx_off per source,
            // without recomputing its chunk-dependent expression for every source of every group.
            uint8_t const* const pq0 = mine + lx_off(n, c, q);
            uint8_t const* const p00 = mine + lx_off(n, c, kQIds);
            int64_t const sq = lx_off(n, (int64_t) a.rmax + c, q) - lx_off(n, c, q);
            int64_t const s0 = lx_off(n, (int64_t) a.rmax + c, kQIds) - lx_off(n, c, kQIds);
            for (int jb = 0; jb < a.ep; jb += kRxBatch)
            {
                unsigned pend = 0u;
#pragma unroll
                for (int u = 0; u < kRxBatch; ++u)
                    if (jb + u < a.ep && jb + u != a.me)
                        pend |= 1u << u;
                long long const t0 = clock64();
                while (pend != 0u)
                {
                    uint4 vq[kRxBatch], v0[kRxBatch];
#pragma unroll
                    for (int u = 0; u < kRxBatch; ++u)
                        if ((pend >> u) & 1u)
                        {
                            vq[u] = ldv4(pq0 + (int64_t) (jb + u) * sq);
                            if (!idq)
                                v0[u] = ldv4(p00 + (int64_t) (jb + u) * s0);
                        }
#pragma unroll
                    for (int u = 0; u < kRxBatch; ++u)
                    {
                        if (!((pend >> u) & 1u))
                            continue;
                        bool const ok = idq ? w_ok(vq[u]) : (w_ok(v0[u]) && ((int) v0[u].x == -1 || w_ok(vq[u])));
                        if (!ok)
                            continue;
                        pend &= ~(1u << u);
                        if (META)
                        {
                            int const j = jb + u;
                            if (idq)
                            {
                                int const o = 4 * (q - kQIds);
                                s_rids[j][o] = (int) vq[u].x;
                                s_rids[j][o + 1] = (int) vq[u].y;
                                s_rids[j][o + 2] = (int) vq[u].z;
                                s_rids[j][o + 3] = (int) vq[u].w;
                            }
                            else if (q == kQWr && (int) v0[u].x != -1)
                            {
                                s_rwr[j][0] = (int) (vq[u].x & 0xffffu);
                                s_rwr[j][1] = (int) (vq[u].x >> 16);
                                s_rwr[j][2] = (int) (vq[u].y & 0xffffu);
                                s_rwr[j][3] = (int) (vq[u].y >> 16);
                                s_rwr[j][4] = (int) (vq[u].z & 0xffffu);
                                s_rwr[j][5] = (int) (vq[u].z >> 16);
                                s_rwr[j][6] = (int) (vq[u].w & 0xffffu);
                                s_rwr[j][7] = (int) (vq[u].w >> 16);
                            }
                        }
                    }
                    if (pend != 0u && clock64() - t0 > a.timeout)
                        v2_timeout_trap("lxm dispatch", a.me, jb + __ffs((int) pend) - 1, c);
                }
            }
        }
        else
        {
            for (int j = 0; j < a.ep; ++j)
            {
                if (j == a.me)
                    continue;
                int64_t const row = (int64_t) j * a.rmax + c;
                int const q = tid < 147 ? q2 : kQWr;
                uint8_t const* pq = mine + lx_off(n, row, q);
                uint8_t const* p0 = mine + lx_off(n, row, kQIds);
                long long const t0 = clock64();
                uint4 vq, v0;
                while (true)
                {
                    vq = ldv4(pq);
                    if (q == kQIds || q == kQIds + 1)
                    {
                        if (w_ok(vq))
                            break;
                    }
                    else
                    {
                        v0 = ldv4(p0);
                        if (w_ok(v0) && ((int) v0.x == -1 || w_ok(vq)))
                            break;
                    }
                    if (clock64() - t0 > a.timeout)
                        v2_timeout_trap("lxm dispatch", a.me, j, c);
                }
                if (META)
                {
                    if (q == kQIds || q == kQIds + 1)
                    {
                        int const o = 4 * (q - kQIds);
                        s_rids[j][o] = (int) vq.x;
                        s_rids[j][o + 1] = (int) vq.y;
                        s_rids[j][o + 2] = (int) vq.z;
                        s_rids[j][o + 3] = (int) vq.w;
                    }
                    else if (q == kQWr && (int) v0.x != -1)
                    {
                        s_rwr[j][0] = (int) (vq.x & 0xffffu);
                        s_rwr[j][1] = (int) (vq.x >> 16);
                        s_rwr[j][2] = (int) (vq.y & 0xffffu);
                        s_rwr[j][3] = (int) (vq.y >> 16);
                        s_rwr[j][4] = (int) (vq.z & 0xffffu);
                        s_rwr[j][5] = (int) (vq.z >> 16);
                        s_rwr[j][6] = (int) (vq.w & 0xffffu);
                        s_rwr[j][7] = (int) (vq.w >> 16);
                    }
                }
            }
        }
    }
    AS_STAMP_T(7, 2);
    AS_STAMP_T(8, kQWr);
    if (META && tid >= 148)
    {
        if constexpr (LEAN)
        {
            // lean (L2): this thread's (<= kHistPer) histogram chunks loaded together, then only the pending ones
            // re-polled; the served unpack into s_hist and the same trap.
            unsigned pend = 0u;
#pragma unroll
            for (int k = 0; k < kHistPer; ++k)
                if (tid - 148 + 12 * k < a.ep * kHistChunks)
                    pend |= 1u << k;
            long long const t0 = clock64();
            while (pend != 0u)
            {
                uint4 vh[kHistPer];
#pragma unroll
                for (int k = 0; k < kHistPer; ++k)
                    if ((pend >> k) & 1u)
                    {
                        int const i = tid - 148 + 12 * k;
                        vh[k] = ldv4(mine + lx_hist_off(n, i >> kHistLog2, i & (kHistChunks - 1)));
                    }
#pragma unroll
                for (int k = 0; k < kHistPer; ++k)
                    if (((pend >> k) & 1u) && w_ok(vh[k]))
                    {
                        int const i = tid - 148 + 12 * k;
                        int* hs = &s_hist[i >> kHistLog2][8 * (i & (kHistChunks - 1))];
                        hs[0] = (int) (vh[k].x & 0xffffu);
                        hs[1] = (int) (vh[k].x >> 16);
                        hs[2] = (int) (vh[k].y & 0xffffu);
                        hs[3] = (int) (vh[k].y >> 16);
                        hs[4] = (int) (vh[k].z & 0xffffu);
                        hs[5] = (int) (vh[k].z >> 16);
                        hs[6] = (int) (vh[k].w & 0xffffu);
                        hs[7] = (int) (vh[k].w >> 16);
                        pend &= ~(1u << k);
                    }
                if (pend != 0u && clock64() - t0 > a.timeout)
                {
                    int const i = tid - 148 + 12 * (__ffs((int) pend) - 1);
                    v2_timeout_trap("lxm histogram", a.me, i >> kHistLog2, i & (kHistChunks - 1));
                }
            }
        }
        else
        {
            for (int i = tid - 148; i < a.ep * kHistChunks; i += 12)
            {
                int const s = i >> kHistLog2, h = i & (kHistChunks - 1);
                uint8_t const* ph = mine + lx_hist_off(n, s, h);
                long long const t0 = clock64();
                uint4 vh = ldv4(ph);
                while (!w_ok(vh))
                {
                    if (clock64() - t0 > a.timeout)
                        v2_timeout_trap("lxm histogram", a.me, s, h);
                    vh = ldv4(ph);
                }
                int* hs = &s_hist[s][8 * h];
                hs[0] = (int) (vh.x & 0xffffu);
                hs[1] = (int) (vh.x >> 16);
                hs[2] = (int) (vh.y & 0xffffu);
                hs[3] = (int) (vh.y >> 16);
                hs[4] = (int) (vh.z & 0xffffu);
                hs[5] = (int) (vh.z >> 16);
                hs[6] = (int) (vh.w & 0xffffu);
                hs[7] = (int) (vh.w >> 16);
            }
        }
    }
    AS_STAMP_T(9, 148);
    AS_STAMP(4);
    if (META)
    {
        __syncthreads();
        AS_STAMP(10);
        if (warp == 0)
        {
            int const el = lane;
            int tot = 0;
            if (el < a.nloc)
                for (int s = 0; s < a.ep; ++s)
                {
                    s_srcoff[s][el] = tot;
                    tot += s_hist[s][el];
                }
            int const tile = 1 << a.tile_log2;
            int const ncta = el < a.nloc ? (tot + tile - 1) >> a.tile_log2 : 0;
            int inc = ncta;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1)
            {
                int const nn = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off)
                    inc += nn;
            }
            int const off0 = inc - ncta;
            int const total = __shfl_sync(0xffffffffu, inc, 31);
            if (el < a.nloc)
                s_ctaoff[el] = off0;
            if (a.spin_pre_ns > 0 && lane == 0)
                spin_ns(a.spin_pre_ns);
            __syncwarp();
            if (el < a.nloc && (el % a.rmax) == c)
                for (int jj = 0; jj < ncta; ++jj)
                {
                    a.cta_batch[off0 + jj] = el;
                    int const lim1 = (off0 + jj + 1) << a.tile_log2;
                    int const lim2 = (off0 << a.tile_log2) + tot;
                    a.cta_mnlim[off0 + jj] = lim1 < lim2 ? lim1 : lim2;
                }
            if (c == 0 && lane == 0)
            {
                *a.num_nonexit = total;
                *a.perm_size = total << a.tile_log2;
            }
            __syncwarp();
            // rows (j, c) for every source j: lane = 8 j' + k covers 4 sources per pass
            for (int jb = 0; jb < a.ep; jb += 4)
            {
                int const j = jb + (lane >> 3), k = lane & 7;
                if (j < a.ep)
                {
                    int64_t const row = (int64_t) j * a.rmax + c;
                    int perm = -1;
                    int const id = s_rids[j][k];
                    if (s_rids[j][0] != -1)
                    {
                        int const e2 = id - a.loc_off;
                        if (id >= 0 && e2 >= 0 && e2 < a.nloc)
                        {
                            perm = (s_ctaoff[e2] << a.tile_log2) + s_srcoff[j][e2] + s_rwr[j][k];
                            a.p2t[perm] = (int) row;
                        }
                    }
                    a.e2p[row * 8 + k] = perm;
                }
            }
        }
    }
    if (blockIdx.x == 0 && tid == 0)
        *reinterpret_cast<uint32_t volatile*>(my_sy + kHyOffEpochD) = e;
    if (a.trig_mode == 1)
    {
        if (a.spin_post_ns > 0 && tid == 0)
            spin_ns(a.spin_post_ns);
        __syncthreads(); // the CTA triggers only after warp 0's META stores
        cudaTriggerProgrammaticLaunchCompletion();
    }
    if (STAMP)
    {
        __syncthreads();
        AS_STAMP(6);
    }
}

// ==================================================================================================================
// post-expert-norm finalize, CUDA port.  Triton reference: _dep_post_expert_norm_combine_sparse_hoisted_kernel
// (BLOCK_H 4096, num_warps 4): per token program, per local slot k in order: scaled = f32(row) * (f32(nw) + 1),
// var = sum(scaled^2) / 4096, normed = scaled * rsqrt(var + eps), acc += normed * w_k; out = bf16(acc).
// Thread t of 128 holds elements 1024 m + 8 t + v (m 0..3, v 0..7: Triton blocked layout sizePerThread 8, 4 reps), in
// register order i = 8 m + v.  The reduction tree is selected by `flags` (pre-declared hypotheses, chosen by the 1-GPU
// bitwise test against the Triton kernel):
//   bit 0: within-thread pairwise tree (else sequential in register order)
//   bit 1: first pair contracted as fma(s1, s1, s0*s0) (else fma(s0, s0, s1*s1))
//   bit 2: butterfly xor 1,2,4,8,16 (else 16,8,4,2,1)
//   bits 3-4: cross-warp 0: (w0+w2)+(w1+w3), 1: (w0+w1)+(w2+w3), 2: ((w0+w1)+w2)+w3
//   bit 5: var = sum * 2^-12 (else div.full.f32 sum, 4096)
//   bit 6: rsqrt.approx.f32 (else rsqrt.approx.ftz.f32)
//   bit 7: acc = acc + normed * w unfused (else fma)
//   bit 8: sum of squares unfused (mul then add)
//   bit 9: two interleaved chains (even / odd register), added at the end (packed f32x2 lowering)
//   bit 10: Triton 3.8 lowering as read from its PTX: per pair lane L (0 = even, 1 = odd
//           element of each bf16x2 word), per rep m: q(m,a) = fma(s[8m+4a+L], s[8m+4a+L], s[8m+4a+2+L]^2), a = 0, 1;
//           t(m) = q(m,0) + q(m,1); u_L = (t0 + t1) + (t2 + t3); partial = u_0 + u_1 (fma/add.f32x2 lanes = scalar ops)
//   bit 12: ignored by the arithmetic (selects the runtime-flag kernel for the same tree)
// PUSH 0: writes every row to out (as the Triton kernel).  PUSH 1: pushes rows with a local expert into the source's
// CIN[par][me][c] (64-bit sentinel protocol), then resets the row's LX chunks (lx2: trigger first, then reset).
// ==================================================================================================================
DEP8_DI float div_full(float a, float b)
{
    float d;
    asm("div.full.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

DEP8_DI float rsqrt_ftz(float a)
{
    float d;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(d) : "f"(a));
    return d;
}

DEP8_DI float rsqrt_noftz(float a)
{
    float d;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(d) : "f"(a));
    return d;
}

DEP8_DI float bfe(uint4 const& u, int v)
{
    uint32_t const w = v < 2 ? u.x : (v < 4 ? u.y : (v < 6 ? u.z : u.w));
    return __uint_as_float((v & 1) ? (w & 0xffff0000u) : (w << 16));
}

template <int PUSH, int FLAGS>
__global__ void __launch_bounds__(128) fin_kernel(const FinArgs a)
{
    __shared__ float s_part[8][4];
    int const t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int const row = blockIdx.x;
    int const fl = FLAGS >= 0 ? FLAGS : a.flags;
    uint4 graw[4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
        graw[m] = *reinterpret_cast<uint4 const*>(a.nw + 1024 * m + 8 * t); // immutable weights: before the wait
    cudaGridDependencySynchronize();
    if (PUSH == 0 && a.trig_mode == 0) // local mode: trig_mode 1 = no explicit trigger (at exit, as the Triton kernel)
        cudaTriggerProgrammaticLaunchCompletion();
    int idx[8];
    float wk[8];
    bool any = false;
#pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        idx[k] = a.e2p[(int64_t) row * 8 + k];
        if (!(idx[k] >= 0 && idx[k] < a.g2_rows))
            idx[k] = -1;
        any |= idx[k] >= 0;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k)
        wk[k] = __bfloat162float(a.w[(int64_t) row * 8 + k]);
    uint4 rr[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
        for (int m = 0; m < 4; ++m)
            rr[k][m] = idx[k] >= 0
                ? *reinterpret_cast<uint4 const*>(a.g2 + (int64_t) idx[k] * a.g2_rs + 1024 * m + 8 * t)
                : make_uint4(0, 0, 0, 0);
    bool const tree = fl & 1, fB = fl & 2, asc = fl & 4, divmul = fl & 32, noftz = fl & 64, nofw = fl & 128,
               nofs = fl & 256, pair = fl & 512, tri = fl & 1024;
    int const xw = (fl >> 3) & 3;
    // ---- pass 1: per-slot partial sums of squares, warp butterfly, per-warp partial to smem ----
#pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        if (idx[k] < 0)
            continue;
        float s[32];
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int vv = 0; vv < 8; ++vv)
                s[8 * m + vv] = __fmul_rn(bfe(rr[k][m], vv), __fadd_rn(bfe(graw[m], vv), 1.0f));
        auto first = [&](float x0, float x1) -> float
        {
            if (nofs)
                return __fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1));
            return fB ? __fmaf_rn(x1, x1, __fmul_rn(x0, x0)) : __fmaf_rn(x0, x0, __fmul_rn(x1, x1));
        };
        auto step = [&](float acc, float x) -> float
        { return nofs ? __fadd_rn(acc, __fmul_rn(x, x)) : __fmaf_rn(x, x, acc); };
        float p;
        if (tri)
        {
            float u[2];
#pragma unroll
            for (int L = 0; L < 2; ++L)
            {
                float tm[4];
#pragma unroll
                for (int m = 0; m < 4; ++m)
                {
                    float const* sm = s + 8 * m;
                    float const q0 = __fmaf_rn(sm[L], sm[L], __fmul_rn(sm[2 + L], sm[2 + L]));
                    float const q1 = __fmaf_rn(sm[4 + L], sm[4 + L], __fmul_rn(sm[6 + L], sm[6 + L]));
                    tm[m] = __fadd_rn(q0, q1);
                }
                u[L] = __fadd_rn(__fadd_rn(tm[0], tm[1]), __fadd_rn(tm[2], tm[3]));
            }
            p = __fadd_rn(u[0], u[1]);
        }
        else if (tree)
        {
            float qv[16];
#pragma unroll
            for (int i = 0; i < 16; ++i)
                qv[i] = first(s[2 * i], s[2 * i + 1]);
#pragma unroll
            for (int w = 16; w > 1; w >>= 1)
#pragma unroll
                for (int i = 0; i < w / 2; ++i)
                    qv[i] = __fadd_rn(qv[2 * i], qv[2 * i + 1]);
            p = qv[0];
        }
        else if (pair)
        {
            float ev = __fmul_rn(s[0], s[0]), od = __fmul_rn(s[1], s[1]);
#pragma unroll
            for (int i = 1; i < 16; ++i)
            {
                ev = step(ev, s[2 * i]);
                od = step(od, s[2 * i + 1]);
            }
            p = __fadd_rn(ev, od);
        }
        else
        {
            p = first(s[0], s[1]);
#pragma unroll
            for (int i = 2; i < 32; ++i)
                p = step(p, s[i]);
        }
        if (asc)
        {
#pragma unroll
            for (int off = 1; off < 32; off <<= 1)
                p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, off));
        }
        else
        {
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1)
                p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, off));
        }
        if (lane == 0)
            s_part[k][warp] = p;
    }
    __syncthreads();
    // ---- pass 2: normalise, weight, accumulate in slot order ----
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i)
        acc[i] = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        if (idx[k] < 0)
            continue;
        float const w0 = s_part[k][0], w1 = s_part[k][1], w2 = s_part[k][2], w3 = s_part[k][3];
        float tot;
        if (xw == 0)
            tot = __fadd_rn(__fadd_rn(w0, w2), __fadd_rn(w1, w3));
        else if (xw == 1)
            tot = __fadd_rn(__fadd_rn(w0, w1), __fadd_rn(w2, w3));
        else
            tot = __fadd_rn(__fadd_rn(__fadd_rn(w0, w1), w2), w3);
        float const var = divmul ? __fmul_rn(tot, 0x1p-12f) : div_full(tot, 4096.0f);
        float const ve = __fadd_rn(var, a.eps);
        float const rs = noftz ? rsqrt_noftz(ve) : rsqrt_ftz(ve);
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int vv = 0; vv < 8; ++vv)
            {
                float const sc = __fmul_rn(bfe(rr[k][m], vv), __fadd_rn(bfe(graw[m], vv), 1.0f));
                float const nm = __fmul_rn(sc, rs);
                int const i = 8 * m + vv;
                acc[i] = nofw ? __fadd_rn(acc[i], __fmul_rn(nm, wk[k])) : __fmaf_rn(nm, wk[k], acc[i]);
            }
    }
    uint4 o[4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
    {
        __nv_bfloat162 h[4];
#pragma unroll
        for (int u = 0; u < 4; ++u)
            h[u] = __float22bfloat162_rn(make_float2(acc[8 * m + 2 * u], acc[8 * m + 2 * u + 1]));
        o[m] = *reinterpret_cast<uint4*>(h);
    }
    if (PUSH == 0)
    {
#pragma unroll
        for (int m = 0; m < 4; ++m)
            *reinterpret_cast<uint4*>(a.out + (int64_t) row * 4096 + 1024 * m + 8 * t) = o[m];
        return;
    }
    int const s = row / a.rmax, c = row - (row / a.rmax) * a.rmax;
    if (any)
    {
        uint8_t* dst
            = a.sy0 + (int64_t) s * a.sy_stride + hy_cin_off(a.par, a.ep) + ((int64_t) a.me * kHyMaxTok + c) * kHyCRow;
#pragma unroll
        for (int m = 0; m < 4; ++m)
            st_v2u64(dst + (int64_t) (1024 * m + 8 * t) * 2, canon(((uint64_t) o[m].y << 32) | o[m].x),
                canon(((uint64_t) o[m].w << 32) | o[m].z));
    }
    __syncthreads(); // every read of this row's LX chunks (weights) is done
    if (a.trig_mode == 0)
        cudaTriggerProgrammaticLaunchCompletion();
    int64_t const n = (int64_t) a.ep * a.rmax;
    uint8_t* const base = a.lx0 + (int64_t) a.me * a.lx_stride + (int64_t) a.par * lx_par_bytes(a.ep);
    uint4 const sv = make_uint4(kW, kW, kW, kW);
    int const nq = any ? (a.meta ? 146 : 145) : 0; // data chunks 0..144 (+ wr chunk 147 with META)
    for (int q = t; q < 2 + nq; q += 128)
    {
        int const qq = q < 2 ? kQIds + q : (q - 2 < 145 ? q - 2 : kQWr);
        *reinterpret_cast<uint4*>(base + lx_off(n, row, qq)) = sv;
    }
    if (a.meta && c == 0 && t < 4)
        *reinterpret_cast<uint4*>(base + lx_hist_off(n, s, t)) = sv;
    if (a.trig_mode == 1)
    {
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();
    }
}

// ==================================================================================================================
// fin2: the same arithmetic as fin_kernel<*, 1024> (the Triton 3.8 tree), written the way Triton lowers it: packed
// f32x2 operations on (even, odd) element pairs (per-lane IEEE results identical to the scalar ops), `scaled` kept in
// registers per slot, slots processed in order with one CTA barrier per local slot.  Iteration 2 (measured
// the scalar port 1.6-1.9 us/layer slower than the Triton kernel in situ).
// ==================================================================================================================
DEP8_DI uint64_t pk2(float lo, float hi)
{
    uint64_t d;
    asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "f"(lo), "f"(hi));
    return d;
}

DEP8_DI void upk2(uint64_t v, float& lo, float& hi)
{
    asm("mov.b64 {%0, %1}, %2;" : "=f"(lo), "=f"(hi) : "l"(v));
}

DEP8_DI uint64_t f2mul(uint64_t a, uint64_t b)
{
    uint64_t d;
    asm("mul.f32x2 %0, %1, %2;" : "=l"(d) : "l"(a), "l"(b));
    return d;
}

DEP8_DI uint64_t f2add(uint64_t a, uint64_t b)
{
    uint64_t d;
    asm("add.f32x2 %0, %1, %2;" : "=l"(d) : "l"(a), "l"(b));
    return d;
}

DEP8_DI uint64_t f2fma(uint64_t a, uint64_t b, uint64_t c)
{
    uint64_t d;
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(d) : "l"(a), "l"(b), "l"(c));
    return d;
}

DEP8_DI uint64_t bf2pair(uint32_t w)
{
    return pk2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}

DEP8_DI uint32_t u4w(uint4 const& u, int w)
{
    return w == 0 ? u.x : (w == 1 ? u.y : (w == 2 ? u.z : u.w));
}

template <int PUSH>
__global__ void __launch_bounds__(128) fin2_kernel(const FinArgs a)
{
    __shared__ float s_part[8][4];
    int const t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int const row = blockIdx.x;
    uint4 graw[4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
        graw[m] = *reinterpret_cast<uint4 const*>(a.nw + 1024 * m + 8 * t); // immutable weights: before the wait
    uint64_t const one2 = pk2(1.0f, 1.0f);
    uint64_t gp[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        gp[i] = f2add(bf2pair(u4w(graw[i >> 2], i & 3)), one2);
    cudaGridDependencySynchronize();
    if (PUSH == 0 && a.trig_mode == 0)
        cudaTriggerProgrammaticLaunchCompletion();
    int idx[8];
    bool any = false;
#pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        idx[k] = a.e2p[(int64_t) row * 8 + k];
        if (!(idx[k] >= 0 && idx[k] < a.g2_rows))
            idx[k] = -1;
        any |= idx[k] >= 0;
    }
    float wk[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
        wk[k] = __bfloat162float(a.w[(int64_t) row * 8 + k]);
    uint4 rr[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
        for (int m = 0; m < 4; ++m)
            rr[k][m] = idx[k] >= 0
                ? *reinterpret_cast<uint4 const*>(a.g2 + (int64_t) idx[k] * a.g2_rs + 1024 * m + 8 * t)
                : make_uint4(0, 0, 0, 0);
    uint64_t acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        acc[i] = pk2(0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        if (idx[k] < 0)
            continue;
        uint64_t sp[16];
#pragma unroll
        for (int i = 0; i < 16; ++i)
            sp[i] = f2mul(gp[i], bf2pair(u4w(rr[k][i >> 2], i & 3)));
        uint64_t tm[4];
#pragma unroll
        for (int m = 0; m < 4; ++m)
        {
            uint64_t const q0 = f2fma(sp[4 * m], sp[4 * m], f2mul(sp[4 * m + 1], sp[4 * m + 1]));
            uint64_t const q1 = f2fma(sp[4 * m + 2], sp[4 * m + 2], f2mul(sp[4 * m + 3], sp[4 * m + 3]));
            tm[m] = f2add(q0, q1);
        }
        uint64_t const u = f2add(f2add(tm[0], tm[1]), f2add(tm[2], tm[3]));
        float ul, uh;
        upk2(u, ul, uh);
        float p = __fadd_rn(ul, uh);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1)
            p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, off));
        if (lane == 0)
            s_part[k][warp] = p;
        __syncthreads();
        float const tot = __fadd_rn(__fadd_rn(s_part[k][0], s_part[k][2]), __fadd_rn(s_part[k][1], s_part[k][3]));
        float const rs = rsqrt_ftz(__fadd_rn(div_full(tot, 4096.0f), a.eps));
        uint64_t const rp = pk2(rs, rs), wp = pk2(wk[k], wk[k]);
#pragma unroll
        for (int i = 0; i < 16; ++i)
            acc[i] = f2fma(f2mul(sp[i], rp), wp, acc[i]);
    }
    uint4 o[4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
    {
        uint32_t ow[4];
#pragma unroll
        for (int w = 0; w < 4; ++w)
        {
            float lo, hi;
            upk2(acc[4 * m + w], lo, hi);
            __nv_bfloat162 const h = __float22bfloat162_rn(make_float2(lo, hi));
            ow[w] = *reinterpret_cast<uint32_t const*>(&h);
        }
        o[m] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
    if (PUSH == 0)
    {
#pragma unroll
        for (int m = 0; m < 4; ++m)
            *reinterpret_cast<uint4*>(a.out + (int64_t) row * 4096 + 1024 * m + 8 * t) = o[m];
        return;
    }
    int const s = row / a.rmax, c = row - (row / a.rmax) * a.rmax;
    if (any)
    {
        uint8_t* dst
            = a.sy0 + (int64_t) s * a.sy_stride + hy_cin_off(a.par, a.ep) + ((int64_t) a.me * kHyMaxTok + c) * kHyCRow;
#pragma unroll
        for (int m = 0; m < 4; ++m)
            st_v2u64(dst + (int64_t) (1024 * m + 8 * t) * 2, canon(((uint64_t) o[m].y << 32) | o[m].x),
                canon(((uint64_t) o[m].w << 32) | o[m].z));
    }
    __syncthreads(); // every read of this row's LX chunks (weights) is done
    if (a.trig_mode == 0)
        cudaTriggerProgrammaticLaunchCompletion();
    int64_t const n = (int64_t) a.ep * a.rmax;
    uint8_t* const base = a.lx0 + (int64_t) a.me * a.lx_stride + (int64_t) a.par * lx_par_bytes(a.ep);
    uint4 const sv = make_uint4(kW, kW, kW, kW);
    int const nq = any ? (a.meta ? 146 : 145) : 0;
    for (int q = t; q < 2 + nq; q += 128)
    {
        int const qq = q < 2 ? kQIds + q : (q - 2 < 145 ? q - 2 : kQWr);
        *reinterpret_cast<uint4*>(base + lx_off(n, row, qq)) = sv;
    }
    if (a.meta && c == 0 && t < 4)
        *reinterpret_cast<uint4*>(base + lx_hist_off(n, s, t)) = sv;
    if (a.trig_mode == 1)
    {
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();
    }
}

// ==================================================================================================================
// producers / helpers
// ==================================================================================================================
__device__ __forceinline__ uint32_t hash3(uint32_t a, uint32_t b, uint32_t c)
{
    uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u ^ (c + 0x165667B1u) * 0xC2B2AE3Du;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    h *= 0x297A2D39u;
    h ^= h >> 15;
    return h;
}

// pooled bf16 rows [L, 4096] (approx. N(0, amp^2) via sum of uniforms; every 61st element of a row exactly 0),
// ids [L, 8] (8 distinct slots; route_mode 0 uniform, 1 hot = slots 0..63, 2 alternate per *iter parity),
// routing weights bf16 [L, 8] in [0.05, 1.05).  grid = L, block 256.
__global__ void k_produce_x(__nv_bfloat16* x, int32_t* ids, __nv_bfloat16* scales, int const* iter, int layer, int rank,
    int route_mode, int nslots, float amp)
{
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    int const t = blockIdx.x;
    uint32_t const it = (uint32_t) *iter;
    uint32_t const seed = hash3(it, (uint32_t) layer, 0xF5u + (uint32_t) rank * 977u);
    for (int i = threadIdx.x; i < 4096; i += blockDim.x)
    {
        uint32_t const h1 = hash3(seed, (uint32_t) t, (uint32_t) i),
                       h2 = hash3(seed ^ 0xA5A5u, (uint32_t) i, (uint32_t) t);
        float const u
            = ((float) (h1 & 0xffffu) + (float) (h1 >> 16) + (float) (h2 & 0xffffu) - 98302.5f) * (1.0f / 32768.f);
        x[(size_t) t * 4096 + i] = __float2bfloat16_rn((i % 61 == 7) ? 0.0f : u * amp);
    }
    if (threadIdx.x == 0)
    {
        int const mode = route_mode == 2 ? (int) (it & 1u) : route_mode;
        int32_t e[8];
        int nn = 0;
        uint32_t k = 0;
        while (nn < 8)
        {
            uint32_t const h = hash3(seed, 0x51A7u + (uint32_t) t, k++);
            int const cand = mode == 1 ? (int) (h % 64u) : (int) (h % (uint32_t) nslots);
            bool dup = false;
            for (int i = 0; i < nn; ++i)
                dup |= e[i] == cand;
            if (!dup)
                e[nn++] = cand;
        }
        for (int i = 0; i < 8; ++i)
        {
            ids[t * 8 + i] = e[i];
            float const w = 0.05f + (float) (hash3(seed, 0xBEEFu + (uint32_t) t, (uint32_t) i) % 1000u) * 1e-3f;
            scales[t * 8 + i] = __float2bfloat16_rn(w);
        }
    }
}

// Route stand-in (in situ, aux stream): one warp per token, sigmoid(logit) + bias -> top 8.
__global__ void k_route(__nv_bfloat16 const* logits, float const* bias, int32_t* ids, __nv_bfloat16* scales, int L)
{
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    int const t = blockIdx.x, lane = threadIdx.x;
    if (t >= L)
        return;
    float sc[8], rk[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int const ex = lane + 32 * i;
        float const z = __bfloat162float(logits[(size_t) t * 256 + ex]);
        sc[i] = 1.0f / (1.0f + __expf(-z));
        rk[i] = sc[i] + bias[ex];
    }
    int sel[8];
    float sw[8], sum = 0.f;
    for (int k = 0; k < 8; ++k)
    {
        float best = -1e30f;
        int bid = 1 << 30;
        for (int i = 0; i < 8; ++i)
        {
            int const ex = lane + 32 * i;
            if (rk[i] > best || (rk[i] == best && ex < bid))
            {
                best = rk[i];
                bid = ex;
            }
        }
        for (int off = 16; off >= 1; off >>= 1)
        {
            float const ob = __shfl_xor_sync(0xffffffffu, best, off);
            int const oi = __shfl_xor_sync(0xffffffffu, bid, off);
            if (ob > best || (ob == best && oi < bid))
            {
                best = ob;
                bid = oi;
            }
        }
        sel[k] = bid;
        float s = 0.f;
        for (int i = 0; i < 8; ++i)
            if (lane + 32 * i == bid)
            {
                s = sc[i];
                rk[i] = -2e30f;
            }
        for (int off = 16; off >= 1; off >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, off);
        sw[k] = s;
        sum += s;
    }
    if (lane < 8)
    {
        ids[t * 8 + lane] = sel[lane];
        scales[t * 8 + lane] = __float2bfloat16_rn(sw[lane] / (sum + 1e-20f));
    }
}

__global__ void k_mark(int64_t ns)
{
    cudaGridDependencySynchronize();
    uint64_t const t0 = gtime();
    cudaTriggerProgrammaticLaunchCompletion();
    if (threadIdx.x == 0 && ns > 0)
        while (gtime() - t0 < (uint64_t) ns)
        {
        }
}

__global__ void k_fill32(uint32_t* p, int64_t n, uint32_t v)
{
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        p[i] = v;
}

__global__ void k_count_ne32(uint32_t const* p, int64_t n, uint32_t v, unsigned long long* out)
{
    unsigned long long cnt = 0;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        cnt += p[i] != v;
    if (cnt)
        atomicAdd(out, cnt);
}

__global__ void k_fill64(uint64_t* p, int64_t n, uint64_t v)
{
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        p[i] = v;
}

__global__ void k_count_ne64(uint64_t const* p, int64_t n, uint64_t v, unsigned long long* out)
{
    unsigned long long cnt = 0;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        cnt += p[i] != v;
    if (cnt)
        atomicAdd(out, cnt);
}

// garbage for the reset test: hash words, never all-sentinel
__global__ void k_garbage(uint32_t* p, int64_t n, uint32_t seed)
{
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        p[i] = hash3(seed, (uint32_t) i, (uint32_t) (i >> 32)) | 1u;
}

} // namespace astk
