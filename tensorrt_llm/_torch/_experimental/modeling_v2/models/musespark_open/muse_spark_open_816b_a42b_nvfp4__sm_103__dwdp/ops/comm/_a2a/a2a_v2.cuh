// a2a_v2.cuh -- "dep8 a2a v2": a lower-latency NVLinkOneSided MoE all-to-all protocol for small decode batches.
//
// Drop-in for the fence-based NVLinkOneSided path of the installed TRT-LLM (moeA2APrepareDispatchKernel +
// moeA2ADispatchKernel + moeA2ASanitizeExpertIdsKernel, and moeA2APrepareCombineKernel + moeA2ACombineKernel) when
// runtime_max_tokens_per_rank <= kV2MaxTokens, top_k == 8, ep_size <= kV2MaxEp, every dispatch payload row is a
// multiple of 16 B, no EPLB / rank mask / CFT / low-precision combine.  It reads and writes the same workspace
// buffers (receive payload regions, topk_target_ranks / topk_send_indices, combine region), so everything around it
// is unchanged.  Synchronisation uses a separate small symmetric region ("sync region", kSyBytes per rank):
//
//   epoch words  E_d (written by dispatch, read by combine), E_c (written by combine, read by dispatch).  A kernel
//                only reads the word the other kernel type writes, so all CTAs of one launch see the same epoch.
//                dispatch epoch = E_c + 1, combine epoch = E_d + 1 (odd / even, like the production flag_val).
//   dflag[src][slot]  u64 = (epoch << 32) | (number of tokens src sends to this rank), written by CTA `slot` of
//                rank `src` after its payload stores (bar.sync + fence.acq_rel.sys), polled by CTA `slot` of the
//                receiver with ld.acquire.sys.  Every rank launches exactly runtime_max CTAs (uniform over ranks).
//   cflag[src]   u32 = combine epoch, one 128-B line per source.
//
// Dispatch (one kernel): every CTA recomputes the routing of all local tokens in shared memory (dedup of top-k targets
// per token exactly like route_dispatch_token; send index = number of earlier tokens to the same target, i.e. token
// order, deterministic -- no global atomics, no send_counters, no last-CTA election), copies its token's 4 payloads
// (one 16-B vector per thread, loads issued before the routing math), writes topk_target_ranks / topk_send_indices
// for the combine, signals its slot on every target, waits for its slot from every source and sanitises that slot
// (expert ids := invalid) when the source sent fewer tokens.  This replaces the prepare kernel, the send-counter
// atomics, the counter election, the recv-counter exchange and the separate sanitize kernel.
//
// Combine (one kernel): CTA 0 signals readiness (cflag) to every peer and every CTA waits for all peers (full barrier,
// required by the workspace-reuse argument of the fence protocol), then pulls the <=8 contributions of its token
// slice and reduces them with exactly the production tree (bitwise-identical output).  `split` CTAs per token reduce
// the bytes in flight per SM.  This replaces the prepare-combine kernel (whose only job here was flag_val += 1).
//
// Ordering invariants kept from the fence protocol (rank r, layer l):
//  * dispatch(l) on r completes only after every peer's dispatch(l) signals, each sent after that peer's GDS, i.e.
//    after its combine(l-1) completed => no peer still reads r's combine region of l-1 when r's finalize(l) writes it.
//  * combine(l) on r completes only after every peer's combine(l) readiness, sent after the peer's GDS, i.e. after its
//    expert GEMMs(l) => no peer still reads its dispatch receive buffers of l when r's dispatch(l+1) overwrites them.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

namespace dep8a2a
{
#define DEP8_DI __device__ __forceinline__

DEP8_DI uint64_t gtime()
{
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

DEP8_DI uint32_t ld_relaxed_sys_u32(uint32_t const* p)
{
    uint32_t v;
    asm volatile("ld.relaxed.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

DEP8_DI uint32_t ld_acquire_sys_u32(uint32_t const* p)
{
    uint32_t v;
    asm volatile("ld.acquire.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

DEP8_DI uint64_t ld_acquire_sys_u64(uint64_t const* p)
{
    uint64_t v;
    asm volatile("ld.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

DEP8_DI void st_relaxed_sys_u32(uint32_t* p, uint32_t v)
{
    asm volatile("st.relaxed.sys.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

DEP8_DI void st_release_sys_u32(uint32_t* p, uint32_t v)
{
    asm volatile("st.release.sys.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

DEP8_DI void st_relaxed_sys_u64(uint64_t* p, uint64_t v)
{
    asm volatile("st.relaxed.sys.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

DEP8_DI void fence_acqrel_sys()
{
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

DEP8_DI void fence_release_sys()
{
    asm volatile("fence.release.sys;" ::: "memory");
}

DEP8_DI void fence_sc_sys()
{
    asm volatile("fence.sc.sys;" ::: "memory");
}

// Production combine reduction for TOP_K == 8 (vectorized_combine_impl<16, 8, bf16, bf16>): load raw bf16x8 per k
// (zero for dropped k), widen to fp32, tree (0+1,2+3,4+5,6+7),(01+23,45+67),(0123+4567), RNE back to bf16, 16-B store.
template <int TOP_K>
DEP8_DI void reduce_store_bf16x8(uint4 const (&raw)[TOP_K], __nv_bfloat16* dst)
{
    static_assert(TOP_K == 8, "only the top_k == 8 production tree is replicated");
    float acc[TOP_K][8];
#pragma unroll
    for (int k = 0; k < TOP_K; ++k)
    {
        __nv_bfloat16 const* b = reinterpret_cast<__nv_bfloat16 const*>(&raw[k]);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[k][j] = __bfloat162float(b[j]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        acc[0][j] += acc[1][j];
        acc[2][j] += acc[3][j];
        acc[4][j] += acc[5][j];
        acc[6][j] += acc[7][j];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        acc[0][j] += acc[2][j];
        acc[4][j] += acc[6][j];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
        acc[0][j] += acc[4][j];
    uint4 o;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j)
        op[j] = __float22bfloat162_rn(make_float2(acc[0][2 * j], acc[0][2 * j + 1]));
    *reinterpret_cast<uint4*>(dst) = o;
}

// ------------------------------------------------------------------------------------------------------------------
// sync region layout (bytes, per rank)
// ------------------------------------------------------------------------------------------------------------------
constexpr int kV2TopK = 8;
constexpr int kV2MaxEp = 64;
constexpr int kV2MaxTokens = 256;
constexpr int kV2MaxPayloads = 4;
constexpr int64_t kSyOffEpochD = 0;
constexpr int64_t kSyOffEpochC = 128;
constexpr int64_t kSyOffCFlag = 1024;                         // [kV2MaxEp] u32, 128-B line each
constexpr int64_t kSyOffDFlag = kSyOffCFlag + 128 * kV2MaxEp; // [kV2MaxEp][kV2MaxTokens] u64
constexpr int64_t kSyBytes = kSyOffDFlag + (int64_t) kV2MaxEp * kV2MaxTokens * 8;
// LL ("flag in every 8 bytes") variants: payload words are sent as 16-B stores {d0, epoch, d1, epoch}; NVLink keeps
// each aligned 8-B half intact, so a receiver that sees both epochs in a 16-B word has its 8 payload bytes without
// any sender-side fence.  Region sizes depend on ep (see sy_bytes_ll).
constexpr int64_t kSyOffRecvCnt = 512; // [kV2MaxEp] int32: rows received from each source (LL combine push)
constexpr int64_t kSyOffLLHdr
    = 256 * 1024;                      // [kV2MaxEp src][kV2MaxTokens slot] 16-B LL header {cnt,e,cnt,e}
                                       // (after the fence protocol's dflag words: kSyBytes = 140,288 at 256 tokens)
constexpr int64_t kSyOffLLRows = 512 * 1024; // [ep src][kV2MaxTokens slot][kLLRowBytes] (header: 64 x 256 x 16 B)
constexpr int64_t kLLRowBytes = 8192;        // dispatch rows <= 4096 B of payload
constexpr int64_t kLLCRowBytes = 16384;      // combine rows <= 8192 B (hidden <= 4096 bf16)
static_assert(kSyBytes <= kSyOffLLHdr, "layout overlap");
static_assert(kSyOffLLHdr + (int64_t) kV2MaxEp * kV2MaxTokens * 16 <= kSyOffLLRows, "LL header overlap");

__host__ __device__ inline int64_t sy_ll_comb_off(int ep)
{
    return kSyOffLLRows + (int64_t) ep * kV2MaxTokens * kLLRowBytes;
}

__host__ __device__ inline int64_t sy_bytes_ll(int ep)
{
    return sy_ll_comb_off(ep) + (int64_t) ep * kV2MaxTokens * kLLCRowBytes;
}

// One LL16 word = two aligned 64-bit elements {data_lo32 | epoch << 32, data_hi32 | epoch << 32}; each 64-bit element
// is written and read as a single access (v2.u64), so a reader that sees the epoch also sees its 4 data bytes.
DEP8_DI void st_ll16(void* p, uint32_t d0, uint32_t d1, uint32_t f)
{
    uint64_t const lo = ((uint64_t) f << 32) | d0;
    uint64_t const hi = ((uint64_t) f << 32) | d1;
    asm volatile("st.volatile.v2.u64 [%0], {%1, %2};" ::"l"(p), "l"(lo), "l"(hi) : "memory");
}

DEP8_DI uint4 ld_ll16(void const* p)
{
    uint64_t lo, hi;
    asm volatile("ld.volatile.v2.u64 {%0, %1}, [%2];" : "=l"(lo), "=l"(hi) : "l"(p) : "memory");
    return make_uint4((uint32_t) lo, (uint32_t) (lo >> 32), (uint32_t) hi, (uint32_t) (hi >> 32));
}

DEP8_DI bool ll_ok(uint4 const& v, uint32_t e)
{
    return v.y == e && v.w == e;
}

struct V2DispatchArgs
{
    int32_t const* experts; // [L, 8] int32, local
    uint8_t const* src[kV2MaxPayloads];
    int bytes[kV2MaxPayloads];
    int vec_begin[kV2MaxPayloads + 1];      // prefix sums of 16-B vectors per payload row
    int64_t recv_off[kV2MaxPayloads];       // receive region offset of each payload (same on every rank)
    uint8_t* ws0;                           // workspace row 0 (rank r at ws0 + r * ws_stride)
    int64_t ws_stride;
    uint8_t* sy0;                           // sync region row 0
    int64_t sy_stride;
    int64_t off_topk_target, off_topk_send; // local int32 [maxNumTokens, 22] regions (index t*8+k)
    int np, ep, me, L, rmax, ep_base, ep_rem, expert_payload;
    int32_t invalid_id;
    int64_t timeout; // clock64 cycles
    uint64_t* stamps;
    // gen lever gen_pad_route (nullptr: off): device word, the rank's real rows of the step (a prefix of the L rows).
    // A row at or past it -- a CUDA-graph padding row -- has no target: it is sent nowhere, its combine row is zero.
    int32_t const* real_rows;
};

// The rows of the round that route: L, or the real-row prefix gen_pad_route names (read after the grid dependency).
DEP8_DI int v2_routed_rows(V2DispatchArgs const& a)
{
    if (a.real_rows == nullptr)
        return a.L;
    int const r = *a.real_rows;
    return r < 0 ? 0 : (r < a.L ? r : a.L);
}

struct V2CombineArgs
{
    uint8_t* ws0;
    int64_t ws_stride;
    uint8_t* sy0;
    int64_t sy_stride;
    int64_t comb_off;   // combine region offset (same on every rank), rows [src, rmax, hidden] bf16
    int64_t off_topk_target, off_topk_send;
    __nv_bfloat16* out; // [L, hidden]
    int ep, me, L, rmax, hidden, split, sig_fence;
    int64_t timeout;
    uint64_t* stamps;
};

DEP8_DI int v2_target_rank(int expert_id, int base, int remainder)
{
    if (remainder == 0)
        return expert_id / base;
    int const split = remainder * (base + 1);
    if (expert_id < split)
        return expert_id / (base + 1);
    return remainder + (expert_id - split) / base;
}

DEP8_DI void v2_timeout_trap(char const* what, int me, int peer, int slot)
{
    printf("[dep8 a2a v2] %s: rank %d timed out waiting for rank %d (slot %d)\n", what, me, peer, slot);
    asm volatile("trap;");
}

#define V2_STAMP(i)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (STAMP)                                                                                                     \
            st[(i)] = gtime();                                                                                         \
    } while (0)

template <bool STAMP>
__global__ void __launch_bounds__(256) v2_dispatch_kernel(const V2DispatchArgs a)
{
    constexpr int TOPK = kV2TopK;
    __shared__ int8_t s_rk[kV2MaxTokens * TOPK]; // kept target rank of (t, k) or -1
    __shared__ unsigned long long s_mask[kV2MaxTokens];
    __shared__ int s_sidx[kV2MaxEp];
    __shared__ int s_cnt[kV2MaxEp];

    int const c = blockIdx.x;
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    uint64_t* st = STAMP ? a.stamps + (size_t) c * 32 : nullptr;
    if (STAMP && tid == 0)
        V2_STAMP(0);
    cudaGridDependencySynchronize();
    if (STAMP && tid == 0)
        V2_STAMP(1);
    cudaTriggerProgrammaticLaunchCompletion();

    uint8_t* const my_ws = a.ws0 + (int64_t) a.me * a.ws_stride;
    uint8_t* const my_sy = a.sy0 + (int64_t) a.me * a.sy_stride;
    bool const has_tok = c < a.L;

    // independent loads first: epoch (warp 0), this thread's first payload vector
    uint32_t e = 0;
    if (warp == 0)
        e = *reinterpret_cast<uint32_t const volatile*>(my_sy + kSyOffEpochC) + 1u;
    int const nvec = a.vec_begin[a.np];
    uint4 v0 = make_uint4(0, 0, 0, 0);
    int p0 = -1;
    if (has_tok && tid < nvec)
    {
        p0 = 0;
#pragma unroll
        for (int p = 1; p < kV2MaxPayloads; ++p)
            p0 += (p < a.np && tid >= a.vec_begin[p]) ? 1 : 0;
        v0 = *reinterpret_cast<uint4 const*>(
            a.src[p0] + (int64_t) c * a.bytes[p0] + (int64_t) (tid - a.vec_begin[p0]) * 16);
    }

    // routing of all local tokens (dedup per token like route_dispatch_token: keep the first k per target rank)
    int const nids = a.L * TOPK;
    int const nrouted = v2_routed_rows(a) * TOPK; // gen_pad_route: padding rows route nowhere
    for (int base = 0; base < nids; base += blockDim.x)
    {
        int const i = base + tid;
        int r = -1 - lane;
        if (i < nrouted)
            r = v2_target_rank(a.experts[i], a.ep_base, a.ep_rem);
        if (STAMP && base == 0 && tid == 0)
        {
            asm volatile("" ::"r"(r)); // the expert-id load has returned
            st[24] = gtime();
        }
        unsigned const same = __match_any_sync(0xffffffffu, r);
        unsigned const grp = ((1u << TOPK) - 1u) << (lane & ~(TOPK - 1));
        bool const keep = (i < nrouted) && ((__ffs(same & grp) - 1) == lane);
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
    // per target: send index of token c (= earlier tokens to the same target) and total count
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

    if (has_tok)
    {
        if (tid < TOPK)
        {
            int const r = s_rk[c * TOPK + tid];
            reinterpret_cast<int*>(my_ws + a.off_topk_target)[c * TOPK + tid] = r;
            reinterpret_cast<int*>(my_ws + a.off_topk_send)[c * TOPK + tid] = r >= 0 ? s_sidx[r] : -1;
        }
        unsigned long long const mask = s_mask[c];
        for (int vi = tid; vi < nvec; vi += blockDim.x)
        {
            int p = p0;
            uint4 v = v0;
            if (vi != tid)
            {
                p = 0;
#pragma unroll
                for (int q = 1; q < kV2MaxPayloads; ++q)
                    p += (q < a.np && vi >= a.vec_begin[q]) ? 1 : 0;
                v = *reinterpret_cast<uint4 const*>(
                    a.src[p] + (int64_t) c * a.bytes[p] + (int64_t) (vi - a.vec_begin[p]) * 16);
            }
            int64_t const inrow = (int64_t) (vi - a.vec_begin[p]) * 16;
            unsigned long long m = mask;
            while (m)
            {
                int const r = __ffsll((long long) m) - 1;
                m &= m - 1;
                uint8_t* dst = a.ws0 + (int64_t) r * a.ws_stride + a.recv_off[p]
                    + ((int64_t) a.me * a.rmax + s_sidx[r]) * a.bytes[p] + inrow;
                *reinterpret_cast<uint4*>(dst) = v;
            }
        }
    }
    __syncthreads();
    if (STAMP && tid == 0)
        V2_STAMP(3);

    if (warp == 0)
    {
        fence_acqrel_sys(); // release this CTA's payload stores (ordered before by bar.sync) at system scope
        if (STAMP && lane == 0)
            V2_STAMP(4);
        for (int r = lane; r < a.ep; r += 32)
        {
            uint64_t* f = reinterpret_cast<uint64_t*>(a.sy0 + (int64_t) r * a.sy_stride + kSyOffDFlag)
                + (int64_t) a.me * kV2MaxTokens + c;
            st_relaxed_sys_u64(f, ((uint64_t) e << 32) | (uint32_t) s_cnt[r]);
        }
        if (STAMP && lane == 0)
            V2_STAMP(5);
        for (int s = lane; s < a.ep; s += 32)
        {
            uint64_t const* f = reinterpret_cast<uint64_t const*>(my_sy + kSyOffDFlag) + (int64_t) s * kV2MaxTokens + c;
            uint64_t val;
            long long const t0 = clock64();
            while (true)
            {
                val = ld_acquire_sys_u64(f);
                if ((uint32_t) (val >> 32) == e)
                    break;
                if (clock64() - t0 > a.timeout)
                    v2_timeout_trap("dispatch", a.me, s, c);
            }
            if (STAMP && s < 16)
                st[8 + s] = gtime();
            int const cnt = (int) (uint32_t) val;
            if (c == 0)
                reinterpret_cast<int volatile*>(my_sy + kSyOffRecvCnt)[s] = cnt;
            if (c >= cnt)
            {
                int4* ids = reinterpret_cast<int4*>(
                    my_ws + a.recv_off[a.expert_payload] + ((int64_t) s * a.rmax + c) * a.bytes[a.expert_payload]);
                int4 const inv = make_int4(a.invalid_id, a.invalid_id, a.invalid_id, a.invalid_id);
                ids[0] = inv;
                ids[1] = inv;
            }
        }
        if (c == 0 && lane == 0)
            *reinterpret_cast<uint32_t volatile*>(my_sy + kSyOffEpochD) = e;
    }
    if (STAMP)
    {
        __syncthreads();
        if (tid == 0)
            V2_STAMP(6);
    }
}

template <bool STAMP>
__global__ void __launch_bounds__(512) v2_combine_kernel(const V2CombineArgs a)
{
    constexpr int TOPK = kV2TopK;
    __shared__ int s_tg[TOPK], s_ix[TOPK];
    int const b = blockIdx.x;
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint64_t* st = STAMP ? a.stamps + (size_t) b * 32 : nullptr;
    if (STAMP && tid == 0)
        V2_STAMP(0);
    cudaGridDependencySynchronize();
    if (STAMP && tid == 0)
        V2_STAMP(1);
    uint8_t* const my_ws = a.ws0 + (int64_t) a.me * a.ws_stride;
    uint8_t* const my_sy = a.sy0 + (int64_t) a.me * a.sy_stride;
    int const c = b / a.split;
    if (warp == 0)
    {
        // independent loads: epoch and this token's top-k routing (written by the dispatch kernel)
        uint32_t const e = *reinterpret_cast<uint32_t const volatile*>(my_sy + kSyOffEpochD) + 1u;
        int tk = -1;
        if (a.L > 0 && lane < 2 * TOPK)
            tk = reinterpret_cast<int const*>(
                my_ws + (lane < TOPK ? a.off_topk_target : a.off_topk_send))[c * TOPK + (lane & (TOPK - 1))];
        if (b == 0)
        {
            if (a.sig_fence)
                fence_acqrel_sys();
            for (int r = lane; r < a.ep; r += 32)
                st_relaxed_sys_u32(
                    reinterpret_cast<uint32_t*>(a.sy0 + (int64_t) r * a.sy_stride + kSyOffCFlag + 128 * a.me), e);
            if (lane == 0)
                *reinterpret_cast<uint32_t volatile*>(my_sy + kSyOffEpochC) = e;
        }
        if (STAMP && lane == 0)
            V2_STAMP(2);
        for (int r = lane; r < a.ep; r += 32)
        {
            uint32_t const* f = reinterpret_cast<uint32_t const*>(my_sy + kSyOffCFlag + 128 * r);
            long long const t0 = clock64();
            while (ld_acquire_sys_u32(f) != e)
            {
                if (clock64() - t0 > a.timeout)
                    v2_timeout_trap("combine", a.me, r, b);
            }
            if (STAMP && r < 16)
                st[8 + r] = gtime();
        }
        if (lane < TOPK)
            s_tg[lane] = tk;
        else if (lane < 2 * TOPK)
            s_ix[lane - TOPK] = tk;
    }
    __syncthreads();
    if (STAMP && tid == 0)
        V2_STAMP(3);
    cudaTriggerProgrammaticLaunchCompletion();
    if (a.L == 0)
        return;
    int const part = b - c * a.split;
    int const vpc = blockDim.x; // 16-B vectors per CTA
    int const v = part * vpc + tid;
    int64_t const row_bytes = (int64_t) a.hidden * 2;
    if ((int64_t) v * 16 < row_bytes)
    {
        uint4 raw[TOPK];
#pragma unroll
        for (int k = 0; k < TOPK; ++k)
        {
            int const ix = s_ix[k];
            if (ix < 0)
            {
                raw[k] = make_uint4(0, 0, 0, 0);
                continue;
            }
            uint8_t const* p = a.ws0 + (int64_t) s_tg[k] * a.ws_stride + a.comb_off
                + ((int64_t) a.me * a.rmax + ix) * row_bytes + (int64_t) v * 16;
            raw[k] = *reinterpret_cast<uint4 const*>(p);
        }
        reduce_store_bf16x8<TOPK>(raw, a.out + (int64_t) c * a.hidden + (int64_t) v * 8);
    }
    if (STAMP)
    {
        __syncthreads();
        if (tid == 0)
            V2_STAMP(4);
    }
}

// ==================================================================================================================
// LL dispatch: routing as v2_dispatch_kernel; payload rows go to peers as LL16 words (no fence, no separate flag);
// per (source, slot) an LL16 header carries the token count.  Rows for this rank itself are written straight into the
// receive buffer (no LL, no cross-CTA wait).  CTA c receives slot c of every peer source: waits for the header, then
// for every LL word of row (s, c) and unpacks the 8 payload bytes into the standard receive layout.
// ==================================================================================================================
template <bool STAMP>
__global__ void __launch_bounds__(512) v2ll_dispatch_kernel(const V2DispatchArgs a)
{
    constexpr int TOPK = kV2TopK;
    __shared__ int8_t s_rk[kV2MaxTokens * TOPK];
    __shared__ unsigned long long s_mask[kV2MaxTokens];
    __shared__ int s_sidx[kV2MaxEp];
    __shared__ int s_cnt[kV2MaxEp];
    __shared__ int s_rcnt[kV2MaxEp];

    int const c = blockIdx.x;
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    uint64_t* st = STAMP ? a.stamps + (size_t) c * 32 : nullptr;
    if (STAMP && tid == 0)
        V2_STAMP(0);
    cudaGridDependencySynchronize();
    if (STAMP && tid == 0)
        V2_STAMP(1);
    cudaTriggerProgrammaticLaunchCompletion();

    uint8_t* const my_ws = a.ws0 + (int64_t) a.me * a.ws_stride;
    uint8_t* const my_sy = a.sy0 + (int64_t) a.me * a.sy_stride;
    bool const has_tok = c < a.L;
    uint32_t const e = *reinterpret_cast<uint32_t const volatile*>(my_sy + kSyOffEpochC) + 1u;
    int const nchunk = 2 * a.vec_begin[a.np]; // 8-byte chunks per row
    // payload index of chunk q: number of p >= 1 with 2*vec_begin[p] <= q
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
    if (has_tok && tid < nchunk)
    {
        p0 = chunk_payload(tid);
        d0 = *reinterpret_cast<uint2 const*>(
            a.src[p0] + (int64_t) c * a.bytes[p0] + (int64_t) (tid - 2 * a.vec_begin[p0]) * 8);
    }

    int const nids = a.L * TOPK;
    int const nrouted = v2_routed_rows(a) * TOPK; // gen_pad_route: padding rows route nowhere
    for (int base = 0; base < nids; base += blockDim.x)
    {
        int const i = base + tid;
        int r = -1 - lane;
        if (i < nrouted)
            r = v2_target_rank(a.experts[i], a.ep_base, a.ep_rem);
        if (STAMP && base == 0 && tid == 0)
        {
            asm volatile("" ::"r"(r));
            st[24] = gtime();
        }
        unsigned const same = __match_any_sync(0xffffffffu, r);
        unsigned const grp = ((1u << TOPK) - 1u) << (lane & ~(TOPK - 1));
        bool const keep = (i < nrouted) && ((__ffs(same & grp) - 1) == lane);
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

    if (has_tok)
    {
        if (tid < TOPK)
        {
            int const r = s_rk[c * TOPK + tid];
            reinterpret_cast<int*>(my_ws + a.off_topk_target)[c * TOPK + tid] = r;
            reinterpret_cast<int*>(my_ws + a.off_topk_send)[c * TOPK + tid] = r >= 0 ? s_sidx[r] : -1;
        }
        unsigned long long const mask = s_mask[c];
        for (int q = tid; q < nchunk; q += blockDim.x)
        {
            int p = p0;
            uint2 d = d0;
            if (q != tid)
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
                    uint8_t* row = a.sy0 + (int64_t) r * a.sy_stride + kSyOffLLRows
                        + ((int64_t) a.me * kV2MaxTokens + s_sidx[r]) * kLLRowBytes;
                    st_ll16(row + (int64_t) q * 16, d.x, d.y, e);
                }
            }
        }
    }
    if (warp == 0)
    {
        for (int r = lane; r < a.ep; r += 32)
        {
            if (r == a.me)
                continue;
            uint8_t* h = a.sy0 + (int64_t) r * a.sy_stride + kSyOffLLHdr + ((int64_t) a.me * kV2MaxTokens + c) * 16;
            st_ll16(h, (uint32_t) s_cnt[r], (uint32_t) s_cnt[r], e);
        }
        if (STAMP && lane == 0)
            V2_STAMP(7);
    }
    if (STAMP && tid == 0)
        V2_STAMP(3);

    // ---- receive slot c from every source ----
    if (warp == 0)
    {
        for (int s = lane; s < a.ep; s += 32)
        {
            int cnt;
            if (s == a.me)
                cnt = s_cnt[a.me];
            else
            {
                uint8_t const* h = my_sy + kSyOffLLHdr + ((int64_t) s * kV2MaxTokens + c) * 16;
                uint4 v = ld_ll16(h);
                long long const t0 = clock64();
                while (!ll_ok(v, e))
                {
                    if (clock64() - t0 > a.timeout)
                        v2_timeout_trap("ll dispatch header", a.me, s, c);
                    v = ld_ll16(h);
                }
                cnt = (int) v.x;
                if (STAMP && s < 16)
                    st[8 + s] = gtime();
            }
            s_rcnt[s] = cnt;
            if (c == 0)
                reinterpret_cast<int volatile*>(my_sy + kSyOffRecvCnt)[s] = cnt;
            if (c >= cnt)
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
        for (int q = tid; q < nchunk; q += blockDim.x)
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
                    w[j] = ld_ll16(
                        my_sy + kSyOffLLRows + ((int64_t) s * kV2MaxTokens + c) * kLLRowBytes + (int64_t) q * 16);
            }
            if (STAMP && tid == 0 && s0 == 0)
            {
                asm volatile("" ::"r"(w[0].y), "r"(w[1].y), "r"(w[2].y), "r"(w[3].y), "r"(w[4].y), "r"(w[5].y),
                    "r"(w[6].y), "r"(w[7].y));
                st[26] = gtime();
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                int const s = s0 + j;
                if (s < a.ep && s != a.me && c < s_rcnt[s])
                {
                    uint8_t const* src
                        = my_sy + kSyOffLLRows + ((int64_t) s * kV2MaxTokens + c) * kLLRowBytes + (int64_t) q * 16;
                    long long const t0 = clock64();
                    while (!ll_ok(w[j], e))
                    {
                        if (clock64() - t0 > a.timeout)
                            v2_timeout_trap("ll dispatch row", a.me, s, c);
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
    if (c == 0 && tid == 0)
        *reinterpret_cast<uint32_t volatile*>(my_sy + kSyOffEpochD) = e;
    if (STAMP)
    {
        __syncthreads();
        if (tid == 0)
            V2_STAMP(6);
    }
}

// ==================================================================================================================
// LL combine (push): CTAs [0, npush) push this rank's finalized expert rows (s, j), j < rows received from s, to
// source s as LL16 words; CTAs [npush, npush + nred) reduce: token c's contributions come from the LL rows pushed by
// the other ranks and, for this rank's own experts, straight from the local combine region.  Every reduce CTA also
// waits for the readiness flag (cflag) of every peer, so combine stays a full barrier.
// ==================================================================================================================
template <bool STAMP>
__global__ void __launch_bounds__(512) v2ll_combine_kernel(const V2CombineArgs a, int npush)
{
    constexpr int TOPK = kV2TopK;
    __shared__ int s_tg[TOPK], s_ix[TOPK];
    int const b = blockIdx.x;
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint64_t* st = STAMP ? a.stamps + (size_t) b * 32 : nullptr;
    if (STAMP && tid == 0)
        V2_STAMP(0);
    cudaGridDependencySynchronize();
    if (STAMP && tid == 0)
        V2_STAMP(1);
    cudaTriggerProgrammaticLaunchCompletion();
    uint8_t* const my_ws = a.ws0 + (int64_t) a.me * a.ws_stride;
    uint8_t* const my_sy = a.sy0 + (int64_t) a.me * a.sy_stride;
    uint32_t const e = *reinterpret_cast<uint32_t const volatile*>(my_sy + kSyOffEpochD) + 1u;
    int64_t const row_bytes = (int64_t) a.hidden * 2;
    int const nvec = (int) (row_bytes / 16);
    int64_t const llc = sy_ll_comb_off(a.ep);

    if (b < npush)
    {
        if (b == 0 && warp == 0)
        {
            for (int r = lane; r < a.ep; r += 32)
                st_relaxed_sys_u32(
                    reinterpret_cast<uint32_t*>(a.sy0 + (int64_t) r * a.sy_stride + kSyOffCFlag + 128 * a.me), e);
            if (lane == 0)
                *reinterpret_cast<uint32_t volatile*>(my_sy + kSyOffEpochC) = e;
        }
        int const nrows = a.ep * a.rmax;
        for (int rho0 = b; rho0 < nrows; rho0 += 4 * npush)
        {
            uint4 v[4];
            bool ok[4];
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                int const rho = rho0 + u * npush;
                int const s = rho / a.rmax, j = rho - (rho / a.rmax) * a.rmax;
                ok[u] = rho < nrows && s != a.me && j < reinterpret_cast<int const volatile*>(my_sy + kSyOffRecvCnt)[s]
                    && tid < nvec;
                if (ok[u])
                    v[u] = *reinterpret_cast<uint4 const*>(my_ws + a.comb_off + (int64_t) rho * row_bytes + tid * 16);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                if (!ok[u])
                    continue;
                int const rho = rho0 + u * npush;
                int const s = rho / a.rmax, j = rho - (rho / a.rmax) * a.rmax;
                uint8_t* dst = a.sy0 + (int64_t) s * a.sy_stride + llc
                    + ((int64_t) a.me * kV2MaxTokens + j) * kLLCRowBytes + (int64_t) tid * 32;
                st_ll16(dst, v[u].x, v[u].y, e);
                st_ll16(dst + 16, v[u].z, v[u].w, e);
            }
        }
        if (STAMP)
        {
            __syncthreads();
            if (tid == 0)
                V2_STAMP(4);
        }
        return;
    }

    int const rb = b - npush;
    int const c = rb / a.split;
    if (warp == 0)
    {
        int tk = -1;
        if (a.L > 0 && lane < 2 * TOPK)
            tk = reinterpret_cast<int const*>(
                my_ws + (lane < TOPK ? a.off_topk_target : a.off_topk_send))[c * TOPK + (lane & (TOPK - 1))];
        if (lane < TOPK)
            s_tg[lane] = tk;
        else if (lane < 2 * TOPK)
            s_ix[lane - TOPK] = tk;
    }
    __syncthreads();
    if (a.L > 0)
    {
        int const part = rb - c * a.split;
        int const vpc = nvec / a.split;
        int const v = part * vpc + tid;
        if (tid < vpc)
        {
            uint4 w0[TOPK], w1[TOPK];
            uint4 raw[TOPK];
#pragma unroll
            for (int k = 0; k < TOPK; ++k)
            {
                int const ix = s_ix[k], tg = s_tg[k];
                if (ix < 0)
                    raw[k] = make_uint4(0, 0, 0, 0);
                else if (tg == a.me)
                    raw[k] = *reinterpret_cast<uint4 const*>(
                        my_ws + a.comb_off + ((int64_t) a.me * a.rmax + ix) * row_bytes + (int64_t) v * 16);
                else
                {
                    uint8_t const* src
                        = my_sy + llc + ((int64_t) tg * kV2MaxTokens + ix) * kLLCRowBytes + (int64_t) v * 32;
                    w0[k] = ld_ll16(src);
                    w1[k] = ld_ll16(src + 16);
                }
            }
#pragma unroll
            for (int k = 0; k < TOPK; ++k)
            {
                int const ix = s_ix[k], tg = s_tg[k];
                if (ix < 0 || tg == a.me)
                    continue;
                uint8_t const* src = my_sy + llc + ((int64_t) tg * kV2MaxTokens + ix) * kLLCRowBytes + (int64_t) v * 32;
                long long const t0 = clock64();
                while (!ll_ok(w0[k], e) || !ll_ok(w1[k], e))
                {
                    if (clock64() - t0 > a.timeout)
                        v2_timeout_trap("ll combine row", a.me, tg, ix);
                    w0[k] = ld_ll16(src);
                    w1[k] = ld_ll16(src + 16);
                }
                raw[k] = make_uint4(w0[k].x, w0[k].z, w1[k].x, w1[k].z);
            }
            reduce_store_bf16x8<TOPK>(raw, a.out + (int64_t) c * a.hidden + (int64_t) v * 8);
        }
    }
    if (STAMP)
    {
        __syncthreads();
        if (tid == 0)
            V2_STAMP(2);
    }
    // full barrier: every peer has entered this combine (its expert GEMMs of this layer are done)
    if (warp == 0)
    {
        for (int r = lane; r < a.ep; r += 32)
        {
            uint32_t const* f = reinterpret_cast<uint32_t const*>(my_sy + kSyOffCFlag + 128 * r);
            long long const t0 = clock64();
            while (ld_acquire_sys_u32(f) != e)
            {
                if (clock64() - t0 > a.timeout)
                    v2_timeout_trap("ll combine barrier", a.me, r, rb);
            }
        }
    }
    if (STAMP)
    {
        __syncthreads();
        if (tid == 0)
            V2_STAMP(3);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// host launchers
// ------------------------------------------------------------------------------------------------------------------
template <typename... KArgs, typename... Args>
static inline int v2_launch(void (*k)(KArgs...), dim3 g, dim3 b, cudaStream_t s, Args... args)
{
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = g;
    cfg.blockDim = b;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    return (int) cudaLaunchKernelEx(&cfg, k, static_cast<KArgs>(args)...);
}

// Returns 0 on success, a cudaError_t, or a negative code when the arguments are outside the supported envelope.
static inline int v2_dispatch_launch(V2DispatchArgs const& a, int block, int stamp, cudaStream_t s)
{
    if (a.ep < 1 || a.ep > kV2MaxEp || a.rmax < 1 || a.rmax > kV2MaxTokens || a.L < 0 || a.L > a.rmax)
        return -1;
    if (a.np < 1 || a.np > kV2MaxPayloads || a.expert_payload < 0 || a.expert_payload >= a.np
        || a.bytes[a.expert_payload] != kV2TopK * 4)
        return -2;
    for (int p = 0; p < a.np; ++p)
        if (a.bytes[p] <= 0 || a.bytes[p] % 16 != 0 || a.recv_off[p] % 16 != 0)
            return -3;
    if (block < 64 || block > 256 || block % 32 != 0)
        return -4;
    if (stamp)
        return v2_launch(v2_dispatch_kernel<true>, dim3(a.rmax), dim3(block), s, a);
    return v2_launch(v2_dispatch_kernel<false>, dim3(a.rmax), dim3(block), s, a);
}

static inline int v2_combine_launch(V2CombineArgs const& a, int stamp, cudaStream_t s)
{
    if (a.ep < 1 || a.ep > kV2MaxEp || a.rmax < 1 || a.rmax > kV2MaxTokens || a.L < 0 || a.L > a.rmax)
        return -1;
    int64_t const row_bytes = (int64_t) a.hidden * 2;
    if (a.hidden <= 0 || row_bytes % 16 != 0 || a.split < 1 || a.comb_off % 16 != 0)
        return -2;
    int64_t const nvec = row_bytes / 16;
    if (nvec % a.split != 0)
        return -3;
    int const block = (int) (nvec / a.split);
    if (block < 32 || block > 512 || block % 32 != 0)
        return -4;
    int const grid = (a.L > 0 ? a.L : 1) * a.split;
    if (stamp)
        return v2_launch(v2_combine_kernel<true>, dim3(grid), dim3(block), s, a);
    return v2_launch(v2_combine_kernel<false>, dim3(grid), dim3(block), s, a);
}

// LL variants: same argument structs; the sync region must hold sy_bytes_ll(ep) bytes per rank.
static inline int v2ll_dispatch_launch(V2DispatchArgs const& a, int stamp, cudaStream_t s)
{
    if (a.ep < 1 || a.ep > kV2MaxEp || a.rmax < 1 || a.rmax > kV2MaxTokens || a.L < 0 || a.L > a.rmax)
        return -1;
    if (a.np < 1 || a.np > kV2MaxPayloads || a.expert_payload < 0 || a.expert_payload >= a.np
        || a.bytes[a.expert_payload] != kV2TopK * 4)
        return -2;
    int row = 0;
    for (int p = 0; p < a.np; ++p)
    {
        if (a.bytes[p] <= 0 || a.bytes[p] % 16 != 0 || a.recv_off[p] % 16 != 0)
            return -3;
        row += a.bytes[p];
    }
    if (2 * (int64_t) row > kLLRowBytes)
        return -5;
    int const nchunk = row / 8;
    int block = ((nchunk + 31) / 32) * 32;
    block = block < 256 ? 256 : (block > 512 ? 512 : block);
    if (stamp)
        return v2_launch(v2ll_dispatch_kernel<true>, dim3(a.rmax), dim3(block), s, a);
    return v2_launch(v2ll_dispatch_kernel<false>, dim3(a.rmax), dim3(block), s, a);
}

static inline int v2ll_combine_launch(V2CombineArgs const& a, int npush, int stamp, cudaStream_t s)
{
    if (a.ep < 1 || a.ep > kV2MaxEp || a.rmax < 1 || a.rmax > kV2MaxTokens || a.L < 0 || a.L > a.rmax)
        return -1;
    int64_t const row_bytes = (int64_t) a.hidden * 2;
    if (a.hidden <= 0 || row_bytes % 16 != 0 || 2 * row_bytes > kLLCRowBytes || a.comb_off % 16 != 0)
        return -2;
    int64_t const nvec = row_bytes / 16;
    if (nvec > 512 || a.split < 1 || nvec % a.split != 0)
        return -3;
    int const rblock = (int) (nvec / a.split);
    // push CTAs need nvec threads; reduce CTAs nvec/split -> one block size for both
    int const block = (int) nvec;
    if (block % 32 != 0 || rblock < 32)
        return -4;
    if (npush < 1)
        npush = 1;
    int const nred = (a.L > 0 ? a.L : 1) * a.split;
    if (stamp)
        return v2_launch(v2ll_combine_kernel<true>, dim3(npush + nred), dim3(block), s, a, npush);
    return v2_launch(v2ll_combine_kernel<false>, dim3(npush + nred), dim3(block), s, a, npush);
}

} // namespace dep8a2a
