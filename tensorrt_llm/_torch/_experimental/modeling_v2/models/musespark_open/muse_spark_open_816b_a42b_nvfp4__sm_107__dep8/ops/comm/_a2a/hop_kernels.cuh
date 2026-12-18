// hop_kernels.cuh -- single-hop MoE all-to-all per phase for Muse DEP8 decode.
//
// Baseline (a2a_v2.cuh, read-only include): LL dispatch (rows + per-(src,slot) count header as LL16 words, one
// one-way hop, then unpack) and PULL combine (CTA 0 stores a readiness flag to every peer -> one-way hop; every CTA
// waits for all peers' flags -> full barrier; then remote loads of <= 8 contributions -> request + response hops).
// The combine therefore has three serial one-way latencies; the dispatch has one, plus its header/row poll.
//
// This file: the same data layouts at both ends (receive payload layout, topk_target / topk_send, combine output, the
// production reduction tree), different transport and synchronisation, in a separate symmetric "hop" region:
//
//   shd dispatch  = v2ll dispatch with (a) the LL header sent right after the routing counts (before the rows) and
//                   (b) LL header/row regions double-buffered by layer parity (dispatch epoch e = E_c + 1, par =
//                   (e>>1)&1). (b) is what allows a combine without a full barrier: a rank can now be one dispatch
//                   ahead of a peer (it cannot be two: its dispatch(l+1) needs the peer's header(l+1), sent only after
//                   the peer's dispatch(l) completed), so a fast rank never overwrites a header/row a slow peer still
//                   polls.
//   PUSH combine  = the expert rank stores each finalized row (src s, slot j) straight into s's combine-in buffer
//                   CIN[par][me][j] with 16-B relaxed.sys stores (st.volatile.v2.u64) -- one one-way hop, no flag, no
//                   readiness barrier, no remote load.  "Payload + flag in one store": CIN is pre-filled with the
//                   sentinel 0xFFFF'FFFF'FFFF'FFFF (four bf16 -NaN with full payload, a pattern cvt.rn.bf16x2.f32 never
//                   produces); the receiver polls each aligned 64-bit element (single-copy atomic) until it is not
//                   the sentinel, reduces with exactly the production tree, and stores the sentinel back (local).
//                   A finalized 64-bit element that equals the sentinel (only possible from NaN inputs) is stored as
//                   0x7FFF x4 instead; the reduced output is the canonical NaN either way, so the output is unchanged.
//                   CIN is double-buffered by parity too (margin; single buffering is already safe, see README).
//     shf: the push is fused into the finalize stand-in (k_stub8<1>), the combine kernel only polls + reduces and
//          does not wait on its predecessor (no griddepcontrol.wait at start: it reads nothing the finalize writes
//          except through the sentinel protocol).
//     shk: unchanged finalize (k_stub8<0> writes the local combine region as today); the combine kernel has npush
//          CTAs that copy local rows to the sources' CIN (after griddepcontrol.wait) + reduce CTAs as in shf.
//
// Ordering argument (rank r, layer l, all relaxed; same single-copy-atomicity assumption as the v2 LL protocol):
//  * dispatch: LL epochs; parity buffers (above).
//  * combine-in WAR: expert rank p pushes into r's CIN[par(l+1)] only after p's dispatch(l+1) completed, which needs
//    r's header(l+1), sent after r's combine(l) (and, with parity, combine(l-1)) completed -- including its sentinel
//    resets of that buffer.
//  * a combine completes only when every contribution of its own tokens arrived; it needs no other peer.
#pragma once
#include "a2a_v2.cuh"
#include <cuda_bf16.h>
#include <stdint.h>

namespace hop
{
using namespace dep8a2a;

constexpr int kH = 4096;
constexpr int kTopK = 8;
constexpr int kXB = kH / 2;
constexpr int kSFB = kH / 16;
constexpr int kRowB = kXB + kSFB + kTopK * 4 + kTopK * 2; // 2352
constexpr int kHyMaxTok = kV2MaxTokens;                   // 256
constexpr int64_t kHyLLRow = 4736;                        // >= 2 * 2352, multiple of 128
constexpr int64_t kHyCRow = 8192;                         // bf16 x 4096
constexpr int64_t kHyOffEpochD = kSyOffEpochD;            // 0   (same words as v2, so v2 pull combine runs here too)
constexpr int64_t kHyOffEpochC = kSyOffEpochC;            // 128
constexpr int64_t kHyOffHdr = 16384;                      // v2 cflag lines end at 1024 + 128 * 64 = 9216
constexpr uint64_t kSent = ~0ull;
constexpr uint64_t kCanon = 0x7FFF7FFF7FFF7FFFull;

__host__ __device__ inline int64_t hy_round(int64_t x, int64_t a)
{
    return (x + a - 1) / a * a;
}

__host__ __device__ inline int64_t hy_hdr_off(int par, int ep)
{
    return kHyOffHdr + (int64_t) par * ep * kHyMaxTok * 16;
}

__host__ __device__ inline int64_t hy_rows_base(int ep)
{
    return hy_round(kHyOffHdr + 2 * (int64_t) ep * kHyMaxTok * 16, 4096);
}

__host__ __device__ inline int64_t hy_rows_off(int par, int ep)
{
    return hy_rows_base(ep) + (int64_t) par * ep * kHyMaxTok * kHyLLRow;
}

__host__ __device__ inline int64_t hy_cin_base(int ep)
{
    return hy_round(hy_rows_base(ep) + 2 * (int64_t) ep * kHyMaxTok * kHyLLRow, 4096);
}

__host__ __device__ inline int64_t hy_cin_off(int par, int ep)
{
    return hy_cin_base(ep) + (int64_t) par * ep * kHyMaxTok * kHyCRow;
}

__host__ __device__ inline int64_t hy_bytes(int ep)
{
    return hy_cin_off(2, ep);
}

DEP8_DI void ld_v2u64(void const* p, uint64_t& lo, uint64_t& hi)
{
    asm volatile("ld.volatile.v2.u64 {%0, %1}, [%2];" : "=l"(lo), "=l"(hi) : "l"(p) : "memory");
}

DEP8_DI void st_v2u64(void* p, uint64_t lo, uint64_t hi)
{
    asm volatile("st.volatile.v2.u64 [%0], {%1, %2};" ::"l"(p), "l"(lo), "l"(hi) : "memory");
}

DEP8_DI uint64_t canon(uint64_t x)
{
    return x == kSent ? kCanon : x;
}

// ==================================================================================================================
// shd: v2ll dispatch + early header + parity-double-buffered LL regions (hop region)
// ==================================================================================================================
// split K: CTA b = c * K + k owns token/slot c and chunk range [k * per, min(nchunk, (k + 1) * per)) of its rows, both
// for the send and for the receive unpack (K = 1: the v2ll mapping).  Routing is recomputed by every CTA.
template <bool STAMP>
__global__ void __launch_bounds__(512) shd_dispatch_kernel(const V2DispatchArgs a, int split)
{
    constexpr int TOPK = kV2TopK;
    __shared__ int8_t s_rk[kV2MaxTokens * TOPK];
    __shared__ unsigned long long s_mask[kV2MaxTokens];
    __shared__ int s_sidx[kV2MaxEp];
    __shared__ int s_cnt[kV2MaxEp];
    __shared__ int s_rcnt[kV2MaxEp];

    int const c = blockIdx.x / split, ks = blockIdx.x - (blockIdx.x / split) * split;
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    uint64_t* st = STAMP ? a.stamps + (size_t) blockIdx.x * 32 : nullptr;
    if (STAMP && tid == 0)
        V2_STAMP(0);
    cudaGridDependencySynchronize();
    if (STAMP && tid == 0)
        V2_STAMP(1);
    cudaTriggerProgrammaticLaunchCompletion();

    uint8_t* const my_ws = a.ws0 + (int64_t) a.me * a.ws_stride;
    uint8_t* const my_sy = a.sy0 + (int64_t) a.me * a.sy_stride;
    bool const has_tok = c < a.L;
    uint32_t const e = *reinterpret_cast<uint32_t const volatile*>(my_sy + kHyOffEpochC) + 1u;
    int const par = (int) ((e >> 1) & 1u);
    int64_t const hdr_off = hy_hdr_off(par, a.ep);
    int64_t const rows_off = hy_rows_off(par, a.ep);
    int const nchunk_all = 2 * a.vec_begin[a.np];
    int const per = (nchunk_all + split - 1) / split;
    int const q0 = ks * per;
    int const nchunk = min(nchunk_all, q0 + per); // loops run q in [q0 + tid, nchunk)
    auto chunk_payload = [&](int q)
    {
        int p = 0;
#pragma unroll
        for (int i = 1; i < kV2MaxPayloads; ++i)
            p += (i < a.np && q >= 2 * a.vec_begin[i]) ? 1 : 0;
        return p;
    };
    uint2 d0 = make_uint2(0, 0);
    int p0 = 0;
    if (has_tok && q0 + tid < nchunk)
    {
        p0 = chunk_payload(q0 + tid);
        d0 = *reinterpret_cast<uint2 const*>(
            a.src[p0] + (int64_t) c * a.bytes[p0] + (int64_t) (q0 + tid - 2 * a.vec_begin[p0]) * 8);
    }

    int const nids = a.L * TOPK;
    for (int base = 0; base < nids; base += blockDim.x)
    {
        int const i = base + tid;
        int r = -1 - lane;
        if (i < nids)
            r = v2_target_rank(a.experts[i], a.ep_base, a.ep_rem);
        if (STAMP && base == 0 && tid == 0)
        {
            asm volatile("" ::"r"(r));
            st[24] = gtime();
        }
        unsigned const same = __match_any_sync(0xffffffffu, r);
        unsigned const grp = ((1u << TOPK) - 1u) << (lane & ~(TOPK - 1));
        bool const keep = (i < nids) && ((__ffs(same & grp) - 1) == lane);
        if (i < nids)
            s_rk[i] = keep ? (int8_t) r : (int8_t) -1;
        unsigned long long m = keep ? (1ull << r) : 0ull;
#pragma unroll
        for (int off = 1; off < TOPK; off <<= 1)
            m |= __shfl_xor_sync(0xffffffffu, m, off);
        if (i < nids && (lane & (TOPK - 1)) == 0)
            s_mask[i / TOPK] = m;
    }
    __syncthreads();
    if (STAMP && tid == 0)
        V2_STAMP(25);
    for (int r = warp; r < a.ep; r += nwarps)
    {
        int before = 0, total = 0;
        for (int t0 = 0; t0 < a.L; t0 += 32)
        {
            int const t = t0 + lane;
            bool const b = t < a.L && ((s_mask[t] >> r) & 1ull);
            unsigned const bal = __ballot_sync(0xffffffffu, b);
            total += __popc(bal);
            if (c >= t0 + 32)
                before += __popc(bal);
            else if (c > t0)
                before += __popc(bal & ((1u << (c - t0)) - 1u));
        }
        if (lane == 0)
        {
            s_sidx[r] = before;
            s_cnt[r] = total;
        }
    }
    __syncthreads();
    if (STAMP && tid == 0)
        V2_STAMP(2);

    // early header: the last warp of sub-CTA 0 sends the per-(source, slot) count before its row stores
    if (ks == 0 && warp == nwarps - 1)
    {
        for (int r = lane; r < a.ep; r += 32)
        {
            if (r == a.me)
                continue;
            uint8_t* h = a.sy0 + (int64_t) r * a.sy_stride + hdr_off + ((int64_t) a.me * kHyMaxTok + c) * 16;
            st_ll16(h, (uint32_t) s_cnt[r], (uint32_t) s_cnt[r], e);
        }
        if (STAMP && lane == 0)
            V2_STAMP(7);
    }
    if (has_tok)
    {
        if (ks == 0 && tid < TOPK)
        {
            int const r = s_rk[c * TOPK + tid];
            reinterpret_cast<int*>(my_ws + a.off_topk_target)[c * TOPK + tid] = r;
            reinterpret_cast<int*>(my_ws + a.off_topk_send)[c * TOPK + tid] = r >= 0 ? s_sidx[r] : -1;
        }
        unsigned long long const mask = s_mask[c];
        for (int q = q0 + tid; q < nchunk; q += blockDim.x)
        {
            int p = p0;
            uint2 d = d0;
            if (q != q0 + tid)
            {
                p = chunk_payload(q);
                d = *reinterpret_cast<uint2 const*>(
                    a.src[p] + (int64_t) c * a.bytes[p] + (int64_t) (q - 2 * a.vec_begin[p]) * 8);
            }
            unsigned long long m = mask;
            while (m)
            {
                int const r = __ffsll((long long) m) - 1;
                m &= m - 1;
                if (r == a.me)
                {
                    *reinterpret_cast<uint2*>(my_ws + a.recv_off[p] + ((int64_t) a.me * a.rmax + s_sidx[r]) * a.bytes[p]
                        + (int64_t) (q - 2 * a.vec_begin[p]) * 8)
                        = d;
                }
                else
                {
                    uint8_t* row = a.sy0 + (int64_t) r * a.sy_stride + rows_off
                        + ((int64_t) a.me * kHyMaxTok + s_sidx[r]) * kHyLLRow;
                    st_ll16(row + (int64_t) q * 16, d.x, d.y, e);
                }
            }
        }
    }
    if (STAMP && tid == 0)
        V2_STAMP(3);

    if (warp == 0)
    {
        for (int s = lane; s < a.ep; s += 32)
        {
            int cnt;
            if (s == a.me)
                cnt = s_cnt[a.me];
            else
            {
                uint8_t const* h = my_sy + hdr_off + ((int64_t) s * kHyMaxTok + c) * 16;
                uint4 v = ld_ll16(h);
                long long const t0 = clock64();
                while (!ll_ok(v, e))
                {
                    if (clock64() - t0 > a.timeout)
                        v2_timeout_trap("hop dispatch header", a.me, s, c);
                    v = ld_ll16(h);
                }
                cnt = (int) v.x;
                if (STAMP && s < 16)
                    st[8 + s] = gtime();
            }
            s_rcnt[s] = cnt;
            if (ks == 0 && c >= cnt)
            {
                int4* ids = reinterpret_cast<int4*>(
                    my_ws + a.recv_off[a.expert_payload] + ((int64_t) s * a.rmax + c) * a.bytes[a.expert_payload]);
                int4 const inv = make_int4(a.invalid_id, a.invalid_id, a.invalid_id, a.invalid_id);
                ids[0] = inv;
                ids[1] = inv;
            }
        }
    }
    __syncthreads();
    if (STAMP && tid == 0)
        V2_STAMP(4);
    for (int s0 = 0; s0 < a.ep; s0 += 8)
    {
        for (int q = q0 + tid; q < nchunk; q += blockDim.x)
        {
            int const p = chunk_payload(q);
            int64_t const inrow = (int64_t) (q - 2 * a.vec_begin[p]) * 8;
            uint4 w[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                int const s = s0 + j;
                w[j] = make_uint4(0, 0, 0, 0);
                if (s < a.ep && s != a.me && c < s_rcnt[s])
                    w[j] = ld_ll16(my_sy + rows_off + ((int64_t) s * kHyMaxTok + c) * kHyLLRow + (int64_t) q * 16);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                int const s = s0 + j;
                if (s < a.ep && s != a.me && c < s_rcnt[s])
                {
                    uint8_t const* src = my_sy + rows_off + ((int64_t) s * kHyMaxTok + c) * kHyLLRow + (int64_t) q * 16;
                    long long const t0 = clock64();
                    while (!ll_ok(w[j], e))
                    {
                        if (clock64() - t0 > a.timeout)
                            v2_timeout_trap("hop dispatch row", a.me, s, c);
                        w[j] = ld_ll16(src);
                    }
                    *reinterpret_cast<uint2*>(my_ws + a.recv_off[p] + ((int64_t) s * a.rmax + c) * a.bytes[p] + inrow)
                        = make_uint2(w[j].x, w[j].z);
                }
            }
        }
    }
    if (STAMP && tid == 0)
        V2_STAMP(27);
    if (blockIdx.x == 0 && tid == 0)
        *reinterpret_cast<uint32_t volatile*>(my_sy + kHyOffEpochD) = e;
    if (STAMP)
    {
        __syncthreads();
        if (tid == 0)
            V2_STAMP(6);
    }
}

// ==================================================================================================================
// Reduce part of the push combine (shared by shf and shk): CTA rb of the reduce grid owns 16-B vector v of token c's
// output row; it polls its <= 8 contributions in CIN[par] until no 64-bit half is the sentinel, reduces with the
// production tree and puts the sentinel back.
// ==================================================================================================================
template <bool STAMP>
DEP8_DI void hop_reduce(
    V2CombineArgs const& a, int rb, int par, uint8_t* my_ws, uint8_t* my_sy, int* s_tg, int* s_ix, uint64_t* st)
{
    constexpr int TOPK = kV2TopK;
    int const tid = threadIdx.x;
    int const c = rb / a.split;
    if (a.L <= 0)
        return;
    if (tid < 2 * TOPK)
    {
        int const tk = reinterpret_cast<int const*>(
            my_ws + (tid < TOPK ? a.off_topk_target : a.off_topk_send))[c * TOPK + (tid & (TOPK - 1))];
        if (tid < TOPK)
            s_tg[tid] = tk;
        else
            s_ix[tid - TOPK] = tk;
    }
    __syncthreads();
    if (STAMP && tid == 0)
        V2_STAMP(2);
    int const part = rb - c * a.split;
    int const v = part * blockDim.x + tid;
    int64_t const row_bytes = (int64_t) a.hidden * 2;
    if ((int64_t) v * 16 >= row_bytes)
        return;
    uint8_t* const cin = my_sy + hy_cin_off(par, a.ep);
    uint64_t lo[TOPK], hi[TOPK];
    uint8_t* ptr[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
    {
        int const ix = s_ix[k];
        lo[k] = 0;
        hi[k] = 0;
        ptr[k] = nullptr;
        if (ix >= 0)
        {
            ptr[k] = cin + ((int64_t) s_tg[k] * kHyMaxTok + ix) * kHyCRow + (int64_t) v * 16;
            ld_v2u64(ptr[k], lo[k], hi[k]);
        }
    }
    long long const t0 = clock64();
    while (true)
    {
        bool all = true;
#pragma unroll
        for (int k = 0; k < TOPK; ++k)
        {
            if (ptr[k] != nullptr && (lo[k] == kSent || hi[k] == kSent))
            {
                all = false;
                ld_v2u64(ptr[k], lo[k], hi[k]);
            }
        }
        if (all)
            break;
        if (clock64() - t0 > a.timeout)
            v2_timeout_trap("hop combine", a.me, s_tg[0], c);
    }
    if (STAMP && tid == 0)
        V2_STAMP(3);
    uint4 raw[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
        raw[k] = make_uint4((uint32_t) lo[k], (uint32_t) (lo[k] >> 32), (uint32_t) hi[k], (uint32_t) (hi[k] >> 32));
    reduce_store_bf16x8<TOPK>(raw, a.out + (int64_t) c * a.hidden + (int64_t) v * 8);
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
        if (ptr[k] != nullptr)
            st_v2u64(ptr[k], kSent, kSent);
}

// shf combine: poll + reduce only (the finalize pushed).  gds_mode 0: no griddepcontrol.wait; 1: at start; 2: at end.
template <bool STAMP>
__global__ void __launch_bounds__(512) shc_combine_kernel(const V2CombineArgs a, int gds_mode)
{
    __shared__ int s_tg[kV2TopK], s_ix[kV2TopK];
    int const b = blockIdx.x;
    uint64_t* st = STAMP ? a.stamps + (size_t) b * 32 : nullptr;
    if (STAMP && threadIdx.x == 0)
        V2_STAMP(0);
    if (gds_mode == 1)
        cudaGridDependencySynchronize();
    if (STAMP && threadIdx.x == 0)
        V2_STAMP(1);
    cudaTriggerProgrammaticLaunchCompletion();
    uint8_t* const my_ws = a.ws0 + (int64_t) a.me * a.ws_stride;
    uint8_t* const my_sy = a.sy0 + (int64_t) a.me * a.sy_stride;
    uint32_t const ed = *reinterpret_cast<uint32_t const volatile*>(my_sy + kHyOffEpochD);
    int const par = (int) ((ed >> 1) & 1u);
    if (b == 0 && threadIdx.x == 0)
        *reinterpret_cast<uint32_t volatile*>(my_sy + kHyOffEpochC) = ed + 1u;
    hop_reduce<STAMP>(a, b, par, my_ws, my_sy, s_tg, s_ix, st);
    if (gds_mode == 2)
        cudaGridDependencySynchronize();
    if (STAMP)
    {
        __syncthreads();
        if (threadIdx.x == 0)
            V2_STAMP(6);
    }
}

// shk combine: CTAs [0, npush) copy this rank's finalized rows (local combine region) into the sources' CIN after
// griddepcontrol.wait; CTAs [npush, ...) reduce as shc (no wait).
template <bool STAMP>
__global__ void __launch_bounds__(512) shk_combine_kernel(const V2CombineArgs a, int npush, int64_t ids_off)
{
    __shared__ int s_tg[kV2TopK], s_ix[kV2TopK];
    int const b = blockIdx.x, tid = threadIdx.x;
    uint64_t* st = STAMP ? a.stamps + (size_t) b * 32 : nullptr;
    uint8_t* const my_ws = a.ws0 + (int64_t) a.me * a.ws_stride;
    uint8_t* const my_sy = a.sy0 + (int64_t) a.me * a.sy_stride;
    if (b < npush)
    {
        cudaGridDependencySynchronize();
        cudaTriggerProgrammaticLaunchCompletion();
        uint32_t const ed = *reinterpret_cast<uint32_t const volatile*>(my_sy + kHyOffEpochD);
        int const par = (int) ((ed >> 1) & 1u);
        int64_t const row_bytes = (int64_t) a.hidden * 2;
        int const nvec = (int) (row_bytes / 16);
        int const nitems = a.ep * a.rmax * nvec;
        int const per = npush * blockDim.x;
        int64_t const cin = hy_cin_off(par, a.ep);
        for (int i0 = b * blockDim.x + tid; i0 < nitems; i0 += 4 * per)
        {
            uint4 val[4];
            uint8_t* dst[4];
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                int const i = i0 + u * per;
                dst[u] = nullptr;
                if (i < nitems)
                {
                    int const row = i / nvec, v = i - (i / nvec) * nvec;
                    int const s = row / a.rmax, j = row - (row / a.rmax) * a.rmax;
                    if (*reinterpret_cast<int32_t const*>(my_ws + ids_off + (int64_t) row * 32) != -1)
                    {
                        val[u] = *reinterpret_cast<uint4 const*>(
                            my_ws + a.comb_off + (int64_t) row * row_bytes + (int64_t) v * 16);
                        dst[u] = a.sy0 + (int64_t) s * a.sy_stride + cin + ((int64_t) a.me * kHyMaxTok + j) * kHyCRow
                            + (int64_t) v * 16;
                    }
                }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u)
                if (dst[u] != nullptr)
                    st_v2u64(dst[u], canon(((uint64_t) val[u].y << 32) | val[u].x),
                        canon(((uint64_t) val[u].w << 32) | val[u].z));
        }
        return;
    }
    cudaTriggerProgrammaticLaunchCompletion();
    int const rb = b - npush;
    uint32_t const ed = *reinterpret_cast<uint32_t const volatile*>(my_sy + kHyOffEpochD);
    int const par = (int) ((ed >> 1) & 1u);
    if (rb == 0 && tid == 0)
        *reinterpret_cast<uint32_t volatile*>(my_sy + kHyOffEpochC) = ed + 1u;
    hop_reduce<STAMP>(a, rb, par, my_ws, my_sy, s_tg, s_ix, st);
}

// ==================================================================================================================
// Finalize stand-in (row = src * rmax + slot of the receive buffer): deterministic function of the received fp4 bytes,
// ids and scales, 8 output columns per thread.  PUSH 0: local combine region (the
// FINALIZE_IN_WORKSPACE); PUSH 1: the source's CIN[par][me][slot] (shf).  trig_end: PDL trigger after the stores.
// ==================================================================================================================
template <int PUSH>
__global__ void __launch_bounds__(256)
    k_stub8(uint8_t const* rx, int32_t const* rids, __nv_bfloat16 const* rsc, __nv_bfloat16* out, uint8_t* sy0,
        int64_t sy_stride, int me, int ep, int rmax, int ep_base, int spin_ns, int trig_end)
{
    cudaGridDependencySynchronize();
    if (!trig_end)
        cudaTriggerProgrammaticLaunchCompletion();
    int const row = blockIdx.x;
    if (spin_ns > 0 && threadIdx.x == 0)
    {
        uint64_t t0 = gtime();
        while (gtime() - t0 < (uint64_t) spin_ns)
        {
        }
    }
    __syncthreads();
    int32_t const* id = rids + (size_t) row * 8;
    if (id[0] != -1)
    {
        uint8_t* dst;
        if (PUSH)
        {
            int const s = row / rmax, j = row - (row / rmax) * rmax;
            uint32_t const ed
                = *reinterpret_cast<uint32_t const volatile*>(sy0 + (int64_t) me * sy_stride + kHyOffEpochD);
            int const par = (int) ((ed >> 1) & 1u);
            dst = sy0 + (int64_t) s * sy_stride + hy_cin_off(par, ep) + ((int64_t) me * kHyMaxTok + j) * kHyCRow;
        }
        else
            dst = reinterpret_cast<uint8_t*>(out + (size_t) row * kH);
        int idk[8];
        float wk[8];
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            idk[k] = id[k];
            wk[k] = __bfloat162float(rsc[(size_t) row * 8 + k]);
        }
        for (int v = threadIdx.x; v < kH / 8; v += blockDim.x)
        {
            uint32_t const xb = *reinterpret_cast<uint32_t const*>(rx + (size_t) row * kXB + (size_t) v * 4);
            float acc[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[i] = 0.f;
            for (int k = 0; k < 8; ++k)
            {
                if (idk[k] >= 0 && idk[k] / ep_base == me)
                {
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                    {
                        int const val
                            = (int) ((((xb >> (8 * (i >> 1))) & 0xFFu) ^ (uint8_t) (idk[k] * 13)) & 0xFF) - 128;
                        acc[i] += wk[k] * (float) val * (1.0f / 128.0f);
                    }
                }
            }
            uint32_t wd[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                __nv_bfloat16 const l = __float2bfloat16_rn(acc[2 * i]);
                __nv_bfloat16 const h = __float2bfloat16_rn(acc[2 * i + 1]);
                wd[i] = (uint32_t) __bfloat16_as_ushort(l) | ((uint32_t) __bfloat16_as_ushort(h) << 16);
            }
            if (PUSH)
                st_v2u64(dst + (size_t) v * 16, canon(((uint64_t) wd[1] << 32) | wd[0]),
                    canon(((uint64_t) wd[3] << 32) | wd[2]));
            else
                *reinterpret_cast<uint4*>(dst + (size_t) v * 16) = make_uint4(wd[0], wd[1], wd[2], wd[3]);
        }
    }
    if (trig_end)
    {
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();
    }
}

} // namespace hop
