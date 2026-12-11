/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * dep_mk_front gemm core: the DEP decode step's dense BF16 projection Y[rows, N] = X[rows, K] W[N, K]^T on sm_107a,
 * rows <= 256, one CTA per SM, compiled by NVRTC (no C++ build).
 *
 * Shape of the work. The rows (8 per request, <= 256) are the UMMA M side: HALVES (1 or 2) accumulators of 128 rows
 * each; the weight rows are the N side, NT per CTA (a multiple of 16), so the grid is ceil(N / NT) CTAs and every CTA
 * streams its NT x K weight slab once from HBM. K runs in order over 64-wide k-blocks, four K = 16 MMAs per k-block,
 * no split-K: every output element accumulates the same products in the same order as a split-K-1 cuBLAS algorithm
 * with the same K step (dense_pin.py's pins), which is what the bitwise test checks.
 *
 * The activation block X (rows x K, read by every CTA) is the shared operand. CTAs are launched in clusters of CL
 * along N; within a cluster each CTA loads 1 / CL of a stage's X rows and multicasts it to the cluster, so the
 * L2 -> SM traffic of X is divided by CL.
 *
 * Warp roles (192 threads): warp 0 = TMA producer, warp 1 = TMEM owner + MMA issuer, warps 2-5 = epilogue (warp w
 * reads TMEM lanes 32 (w % 4) .. +31, so the four cover the 128 lanes).
 *
 * Ownership and progress:
 *  - smem stage s (X part of every CTA of the cluster + this CTA's W slab): written by TMA (this CTA's producer for
 *    W and its X share, the peers' producers for their X shares), published by full[s] (1 arrival + tx bytes of the
 *    whole stage), read by this CTA's MMAs, released by empty[s], which counts CL arrivals: one tcgen05.commit
 *    multicast from the MMA issuer of every CTA of the cluster, so a producer refills stage s in every peer only
 *    after every peer's MMAs on it completed. The commits of the last STAGES k-blocks are not issued (no producer
 *    waits for them), so no arrival reaches a CTA after it exits.
 *  - TMEM accumulators: written by the MMAs, published by acc (one commit after the last k-block), read once by the
 *    epilogue warps; allocated and freed by warp 1 (512 columns with two halves at column 0 and 256).
 *  - Y: written once per element by the epilogue (rows < M, columns < N).
 *  - Tensor maps are kernel parameters (__grid_constant__), so a launch captured in a CUDA graph carries them by
 *    value and nothing is copied to the device per call.
 *  - PDL: W (a weight) is requested before griddepcontrol.wait for the first STAGES k-blocks; X and every global
 *    store come after it. launch_dependents is issued when the epilogue starts (performance only).
 *  - Cluster: barriers are initialized and the cluster synchronized before any multicast or commit targets a peer;
 *    the cluster synchronizes again before TMEM is freed and the CTA exits.
 */

#ifndef DEP_MK_FRONT_NT
#define DEP_MK_FRONT_NT 96
#endif
#ifndef DEP_MK_FRONT_HALVES
#define DEP_MK_FRONT_HALVES 2
#endif
#ifndef DEP_MK_FRONT_CL
#define DEP_MK_FRONT_CL 2
#endif
#ifndef DEP_MK_FRONT_STAGES
#define DEP_MK_FRONT_STAGES 6
#endif
#ifndef DEP_MK_FRONT_XMC
#define DEP_MK_FRONT_XMC 1
#endif
#ifndef DEP_MK_FRONT_PROBE
#define DEP_MK_FRONT_PROBE 0
#endif
#ifndef DEP_MK_FRONT_GROUP
#define DEP_MK_FRONT_GROUP 1
#endif
#ifndef DEP_MK_FRONT_PF
#define DEP_MK_FRONT_PF 0
#endif
#ifndef DEP_MK_FRONT_KS
#define DEP_MK_FRONT_KS 1
#endif
#ifndef DEP_MK_FRONT_WLAYOUT
#define DEP_MK_FRONT_WLAYOUT 0
#endif
#ifndef DEP_MK_FRONT_STAMP
#define DEP_MK_FRONT_STAMP 0
#endif

typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned short u16;

namespace depmk
{
constexpr int kNt = DEP_MK_FRONT_NT;
constexpr int kHalves = DEP_MK_FRONT_HALVES;
constexpr int kCl = DEP_MK_FRONT_CL;
constexpr int kStages = DEP_MK_FRONT_STAGES;
static_assert(kNt % 16 == 0 && kNt >= 16 && kNt <= 256, "UMMA M = 128 needs N % 16 == 0, 16..256");
static_assert(kHalves == 1 || kHalves == 2, "1 or 2 row halves");
static_assert(kCl == 1 || kCl == 2 || kCl == 4 || kCl == 8, "cluster 1, 2, 4 or 8 (8: the pair kernel over 4 pairs)");
constexpr int kARowsPerCta = kHalves * 128 / kCl; // X rows one CTA loads (and multicasts) per stage
static_assert(kARowsPerCta % 8 == 0, "SW128 atoms are 8 rows");
constexpr u32 kABytes = kHalves * 128 * 128;      // X bytes of one stage (64 BF16 = 128 B per row)
constexpr u32 kBBytes = kNt * 128;                // W bytes of one stage
constexpr u32 kBAlloc = (kBBytes + 1023) / 1024 * 1024;
constexpr u32 kStageBytes = kABytes + kBAlloc;
constexpr u32 kSmemBytes = kStages * kStageBytes + 1024; // + 1024 for the alignment of the dynamic base
constexpr u32 kTmemCols = kHalves == 2 ? 512 : (kNt <= 32 ? 32 : kNt <= 64 ? 64 : kNt <= 128 ? 128 : 256);
// kind::f16 instruction descriptor: D FP32 (bit 4), A / B BF16 (bits 7 / 10), K-major, N >> 3 at 17, M >> 4 at 24.
constexpr u32 kIdesc = (1u << 4) | (1u << 7) | (1u << 10) | ((u32(kNt) >> 3) << 17) | ((128u >> 4) << 24);
// K-major SWIZZLE_128B smem descriptor without its start address: 8-row x 128 B atoms 1024 B apart, version 1.
constexpr u64 kDescSw128 = (1ull << 16) | (u64(1024 >> 4) << 32) | (1ull << 46) | (2ull << 61);
constexpr u32 kDescHi = u32(kDescSw128 >> 32);
constexpr u32 kDescLo = u32(kDescSw128);

// A CUtensorMap passed by value (param space, __grid_constant__): 128 B, 64-byte aligned.
struct __align__(64) TmapParam
{
    u64 opaque[16];
};

__device__ __forceinline__ u32 smemU32(void const* p)
{
    return static_cast<u32>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbarInit(u32 bar, u32 count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarExpectTx(u32 bar, u32 tx)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

__device__ __forceinline__ void mbarWait(u32 bar, u32 parity)
{
    asm volatile(
        "{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
        "@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}" ::"r"(bar),
        "r"(parity)
        : "memory");
}

__device__ __forceinline__ void clusterSync()
{
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ u32 clusterRank()
{
    u32 r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}

__device__ __forceinline__ u64 policyEvictFirst()
{
    u64 p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ u64 policyEvictLast()
{
    u64 p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ void tmaLoad2d(u32 dst, void const* tmap, int x, int y, u32 bar, u64 policy)
{
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst),
        "l"(tmap), "r"(x), "r"(y), "r"(bar), "l"(policy)
        : "memory");
}

__device__ __forceinline__ void tmaLoad2dMc(u32 dst, void const* tmap, int x, int y, u32 bar, u16 mask, u64 policy)
{
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5, %6;" ::"r"(dst),
        "l"(tmap), "r"(x), "r"(y), "r"(bar), "h"(mask), "l"(policy)
        : "memory");
}

// L2 prefetch of one 2-D tensor box (no shared memory, no barrier).
__device__ __forceinline__ void prefetchBoxL2(void const* tmap, int x, int y)
{
    asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" ::"l"(tmap), "r"(x), "r"(y)
                 : "memory");
}

__device__ __forceinline__ void prefetchTmap(void const* tmap)
{
    asm volatile("prefetch.tensormap [%0];" ::"l"(tmap) : "memory");
}

__device__ __forceinline__ void tcFenceBefore()
{
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tcFenceAfter()
{
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tmemAlloc(u32 dst, u32 cols)
{
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(dst), "r"(cols) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tmemDealloc(u32 taddr, u32 cols)
{
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(cols) : "memory");
}

// D (+)= A B for one K = 16 step; aLo / bLo are the low descriptor words (start address >> 4 | constant bits).
__device__ __forceinline__ void mmaBf16(u32 d, u32 aLo, u32 bLo, u32 acc)
{
    asm volatile(
        "{\n\t.reg .pred p;\n\t.reg .b64 da, db;\n\t"
        "mov.b64 da, {%1, %3};\n\tmov.b64 db, {%2, %3};\n\t"
        "setp.ne.b32 p, %5, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], da, db, %4, p;\n\t}\n" ::"r"(d),
        "r"(aLo), "r"(bLo), "r"(kDescHi), "r"(kIdesc), "r"(acc)
        : "memory");
}

__device__ __forceinline__ void commitLocal(u32 bar)
{
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar) : "memory");
}

__device__ __forceinline__ void commitMc(u32 bar, u16 mask)
{
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;" ::"r"(bar),
        "h"(mask)
        : "memory");
}

__device__ __forceinline__ u32 descLo(u32 smemAddr)
{
    return kDescLo | ((smemAddr & 0x3ffffu) >> 4);
}

// 16 columns of the warp's TMEM lane quarter (lane = row) into registers, not waited.
__device__ __forceinline__ void tmemLd16(u32 taddr, u32 (&r)[16])
{
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, "
        "%15}, [%16];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), "=r"(r[8]),
        "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
        : "r"(taddr)
        : "memory");
}

// 16 registers into 16 columns of the warp's TMEM lane quarter (lane = row), not waited.
__device__ __forceinline__ void tmemSt16(u32 taddr, u32 const (&r)[16])
{
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, "
        "%15, %16};" ::"r"(taddr),
        "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), "r"(r[8]), "r"(r[9]),
        "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15])
        : "memory");
}

__device__ __forceinline__ void tmemWaitLd()
{
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

// Two FP32 -> one BF16x2 word, round to nearest even (lo in the low half).
__device__ __forceinline__ u32 packBf16(u32 lo, u32 hi)
{
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(__uint_as_float(hi)), "f"(__uint_as_float(lo)));
    return r;
}

__device__ __forceinline__ void stGlobal128(void* p, u32 a, u32 b, u32 c, u32 d)
{
    asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}

} // namespace depmk

extern "C" __global__ void __launch_bounds__(192, 1) dep_mk_gemm_core(const __grid_constant__ depmk::TmapParam tmapXp,
    const __grid_constant__ depmk::TmapParam tmapWp, unsigned short* y, int m, int n, int k, int ldy)
{
    using namespace depmk;
    extern __shared__ __align__(1024) unsigned char dynSmem[];
    __shared__ __align__(8) u64 fullBar[kStages];
    __shared__ __align__(8) u64 emptyBar[kStages];
    __shared__ __align__(8) u64 accBar;
    __shared__ u32 tmemSlot;

    void const* tmapX = &tmapXp;
    void const* tmapW = &tmapWp;
    u32 const base = (smemU32(dynSmem) + 1023u) & ~1023u;
    int const warp = threadIdx.x >> 5;
    int const lane = threadIdx.x & 31;
    int const tile = blockIdx.x;
    int const n0 = tile * kNt;
    int const kb = k / 64;
    u32 const rank = kCl > 1 ? clusterRank() : 0u;

    if (threadIdx.x == 0)
    {
        for (int s = 0; s < kStages; ++s)
        {
            mbarInit(smemU32(&fullBar[s]), 1);
            mbarInit(smemU32(&emptyBar[s]), kCl);
        }
        mbarInit(smemU32(&accBar), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        prefetchTmap(tmapX);
        prefetchTmap(tmapW);
    }
    if (warp == 1)
    {
        tmemAlloc(smemU32(&tmemSlot), kTmemCols);
    }
    tcFenceBefore();
    __syncthreads();
    if (kCl > 1)
    {
        clusterSync();
    }
    tcFenceAfter();
    u32 const tmem = tmemSlot;

    if (warp == 0)
    {
        if (lane == 0)
        {
            u64 const polW = policyEvictFirst();
            u64 const polX = policyEvictLast();
            int const pre = kb < kStages ? kb : kStages;
            // Weights before the wait: the first stages' W slabs stream while the predecessor finishes.
            for (int i = 0; i < pre; ++i)
            {
                u32 const st = base + i * kStageBytes;
                u32 const full = smemU32(&fullBar[i]);
                mbarExpectTx(full, kABytes + kBBytes);
                tmaLoad2d(st + kABytes, tmapW, i * 64, n0, full, polW);
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            for (int i = 0; i < kb; ++i)
            {
                int const s = i % kStages;
                u32 const st = base + s * kStageBytes;
                u32 const full = smemU32(&fullBar[s]);
                if (i >= kStages)
                {
                    mbarWait(smemU32(&emptyBar[s]), ((i / kStages) - 1) & 1);
                    mbarExpectTx(full, kABytes + kBBytes);
                    tmaLoad2d(st + kABytes, tmapW, i * 64, n0, full, polW);
                }
                u32 const dstX = st + rank * (kARowsPerCta * 128);
                if (kCl > 1)
                {
                    tmaLoad2dMc(dstX, tmapX, i * 64, int(rank) * kARowsPerCta, full, u16((1u << kCl) - 1u), polX);
                }
                else
                {
                    tmaLoad2d(dstX, tmapX, i * 64, 0, full, polX);
                }
            }
        }
    }
    else if (warp == 1)
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        if (lane == 0)
        {
            for (int i = 0; i < kb; ++i)
            {
                int const s = i % kStages;
                u32 const st = base + s * kStageBytes;
                mbarWait(smemU32(&fullBar[s]), (i / kStages) & 1);
                tcFenceAfter();
#pragma unroll
                for (int kk = 0; kk < 4; ++kk)
                {
                    u32 const bLo = descLo(st + kABytes + kk * 32);
#pragma unroll
                    for (int h = 0; h < kHalves; ++h)
                    {
                        mmaBf16(tmem + h * 256, descLo(st + h * 16384 + kk * 32), bLo, (i | kk) != 0);
                    }
                }
                if (i < kb - kStages)
                {
                    if (kCl > 1)
                    {
                        commitMc(smemU32(&emptyBar[s]), u16((1u << kCl) - 1u));
                    }
                    else
                    {
                        commitLocal(smemU32(&emptyBar[s]));
                    }
                }
            }
            commitLocal(smemU32(&accBar));
        }
        __syncwarp();
    }
    else
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        int const q = warp & 3; // TMEM lane quarter of this warp
        mbarWait(smemU32(&accBar), 0);
        tcFenceAfter();
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
        for (int h = 0; h < kHalves; ++h)
        {
            int const row = h * 128 + q * 32 + lane;
#pragma unroll
            for (int c = 0; c < kNt; c += 16)
            {
                u32 r[16];
                tmemLd16(tmem + (u32(q * 32) << 16) + h * 256 + c, r);
                tmemWaitLd();
                int const col = n0 + c;
                if (row < m && col < n)
                {
                    unsigned short* p = y + static_cast<long long>(row) * ldy + col;
                    stGlobal128(
                        p, packBf16(r[0], r[1]), packBf16(r[2], r[3]), packBf16(r[4], r[5]), packBf16(r[6], r[7]));
                    if (col + 8 < n)
                    {
                        stGlobal128(p + 8, packBf16(r[8], r[9]), packBf16(r[10], r[11]), packBf16(r[12], r[13]),
                            packBf16(r[14], r[15]));
                    }
                }
            }
        }
    }
    tcFenceBefore();
    __syncthreads();
    if (kCl > 1)
    {
        clusterSync();
    }
    if (warp == 1)
    {
        tcFenceAfter();
        tmemDealloc(tmem, kTmemCols);
    }
}

__device__ __forceinline__ u64 globalTimer()
{
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// ---- the 2-CTA (cta_group::2) variant ----------------------------------------------------------------------------
//
// A CTA pair (cluster of 2, rank 0 = leader) computes rows 0..255 (rank r owns rows 128 r .. +127 as its UMMA half)
// x kNt weight rows: each CTA loads its 128 X rows and kNt / 2 W rows per stage; the leader issues
// tcgen05.mma.cta_group::2 M = 256, N = kNt, which reads both CTAs' halves. The per-SM tensor work of a pair is the
// same as one CTA doing two 128-row halves of kNt / 2 columns, but N is cut in steps of 8 per SM instead of 16, so
// the grid fills the 212 SMs (QKV: 105 pairs of N = 176; unpool: 103 pairs of N = 80).
//
// Ownership and progress (in addition to the 1-CTA rules above):
//  - full[s] lives in the leader only: one arrive.expect_tx of both CTAs' stage bytes by the leader; the peer's TMA
//    loads complete their bytes on the leader's barrier (.cta_group::2 with the peer bit cleared, CUTLASS's
//    Sm100MmaPeerBitMask). empty[s] lives in both CTAs (count 1): one multicast commit by the leader's MMA issuer.
//  - acc lives in both CTAs (count 1): one multicast commit after the last k-block; each CTA's epilogue reads its own
//    TMEM half (lanes = its 128 rows, columns 0..kNt-1).
//  - TMEM: both CTAs allocate with cta_group::2 and free after the closing cluster barrier.

__device__ __forceinline__ void tmaLoad2dPair(u32 dst, void const* tmap, int x, int y, u32 leaderBar, u64 policy)
{
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint.cta_group::2 "
        "[%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst),
        "l"(tmap), "r"(x), "r"(y), "r"(leaderBar & 0xFEFFFFFFu), "l"(policy)
        : "memory");
}

// The X box of the CTAs of rank-in-pair r of every pair in the cluster (ctaMask), each CTA loading one slice of it.
__device__ __forceinline__ void tmaLoad2dPairMc(
    u32 dst, void const* tmap, int x, int y, u32 leaderBar, unsigned short ctaMask, u64 policy)
{
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster.cta_group:"
        ":2"
        ".L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5, %6;" ::"r"(dst),
        "l"(tmap), "r"(x), "r"(y), "r"(leaderBar & 0xFEFFFFFFu), "h"(ctaMask), "l"(policy)
        : "memory");
}

__device__ __forceinline__ void mmaBf16Pair(u32 d, u32 aLo, u32 bLo, u32 idesc, u32 acc)
{
    asm volatile(
        "{\n\t.reg .pred p;\n\t.reg .b64 da, db;\n\t"
        "mov.b64 da, {%1, %3};\n\tmov.b64 db, {%2, %3};\n\t"
        "setp.ne.b32 p, %5, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::f16 [%0], da, db, %4, p;\n\t}\n" ::"r"(d),
        "r"(aLo), "r"(bLo), "r"(depmk::kDescHi), "r"(idesc), "r"(acc)
        : "memory");
}

__device__ __forceinline__ void commitPairMc(u32 bar, unsigned short mask)
{
    asm volatile(
        "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;" ::"r"(bar),
        "h"(mask)
        : "memory");
}

__device__ __forceinline__ void tmemAllocPair(u32 dst, u32 cols)
{
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(dst), "r"(cols) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tmemDeallocPair(u32 taddr, u32 cols)
{
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(cols) : "memory");
}

namespace depmk
{
constexpr u32 kPairBRows = kNt / 2;
constexpr u32 kPairABytes = 128 * 128;
constexpr u32 kPairBBytes = kPairBRows * 128;
constexpr u32 kPairBAlloc = (kPairBBytes + 1023) / 1024 * 1024;
// K-blocks of 64 per stage (pair kernel): a stage holds kKs X boxes, then kKs W boxes; one full barrier, one wait and
// 4 kKs MMAs per stage, so the per-stage synchronization is paid once per kKs k-blocks.
constexpr int kKs = DEP_MK_FRONT_KS;
static_assert(kKs == 1 || kKs == 2 || kKs == 4, "1, 2 or 4 k-blocks per stage");
constexpr u32 kPairBOff = kKs * kPairABytes;
constexpr u32 kPairStageBytes = kKs * (kPairABytes + kPairBAlloc);
constexpr u32 kPairTmemCols = kNt <= 32 ? 32 : kNt <= 64 ? 64 : kNt <= 128 ? 128 : 256;
// Pairs per cluster that share one X box by multicast (cluster = 2 x kXmc CTAs): CTA (pair j, rank r) loads X rows
// 128 r + j (128 / kXmc) .. + 128 / kXmc - 1 and multicasts them to rank r of every pair of the cluster.
constexpr int kXmc = DEP_MK_FRONT_XMC;
static_assert(kXmc == 1 || kXmc == 2 || kXmc == 4, "X multicast over 1, 2 or 4 pairs");
constexpr int kXRows = 128 / kXmc;
// Profiling builds only (values wrong, never installed): 1 = X loaded for the first ring only, 2 = W likewise,
// 4 = no MMA issued, 8 = no prep epilogue work (dep_mk_gemm_core2e with DEP_MK_FRONT_PREP), 16 = the prep's per-row
// global stores skipped (behind a predicate the host never meets, so the arithmetic stays), 32 = the q / k head
// arithmetic and the E4M3 conversions skipped (raw words stored).
constexpr int kProbe = DEP_MK_FRONT_PROBE;
// Issue-loop grouping: the stages are freed G at a time (one empty barrier and one commit per G consecutive stages),
// and the MMA issuer builds no descriptor and issues no tcgen05 fence per stage (TMA writes and MMA reads are both in
// the async proxy, ordered by the full barrier's complete_tx). G = 1: one commit per stage.
constexpr int kGroup = DEP_MK_FRONT_GROUP;
static_assert(kGroup == 1 || kGroup == 2 || kGroup == 4, "group 1, 2 or 4");
static_assert(kStages % kGroup == 0, "stages: a multiple of the group");
constexpr int kGroups = kStages / kGroup;
// W boxes requested into L2 this many k-blocks ahead of the ring (0: none).
constexpr int kPf = DEP_MK_FRONT_PF;
// Weight layout in HBM (the smem stage bytes, hence the MMAs and the bits, are the same for every layout):
//  0 = row-major W[N, K] (box: kPairBRows rows x 64 K, rows 16 K x 2 B apart);
//  1 = k-blocked W'[K / 64][ld][64] (ld >= the padded N; the box of k-block kb is the contiguous kPairBRows x 128 B at
//      row kb * ld + wRow of the 2-D view [K / 64 * ld, 64]);
//  2 = CTA-tiled W''[2 * pairs][K / 64][kPairBRows][64] (each CTA streams one contiguous slab, k-block after k-block).
constexpr int kWLayout = DEP_MK_FRONT_WLAYOUT;
static_assert(kWLayout >= 0 && kWLayout <= 2, "W layout 0, 1 or 2");
// Per-CTA stamps (globaltimer ns / clock64 cycles) when compiled with DEP_MK_FRONT_STAMP and given a buffer.
constexpr int kStamp = DEP_MK_FRONT_STAMP;
constexpr int kStampWords = 16;
// kind::f16, D FP32, A / B BF16, K-major, N = kNt, M = 256 (the pair).
constexpr u32 kIdescPair = (1u << 4) | (1u << 7) | (1u << 10) | ((u32(kNt) >> 3) << 17) | ((256u >> 4) << 24);
} // namespace depmk

// The coordinates of the W box of k-block kb (64 K) for this CTA's weight rows wRow .. + kPairBRows - 1.
__device__ __forceinline__ int wBoxX(int kb)
{
    return depmk::kWLayout == 0 ? kb * 64 : 0;
}

__device__ __forceinline__ int wBoxY(int kb, int wRow, int cta, int kbs, int ld)
{
    return depmk::kWLayout == 0 ? wRow
        : depmk::kWLayout == 1  ? kb * ld + wRow
                                : (cta * kbs + kb) * int(depmk::kPairBRows);
}

extern "C" __global__ void __launch_bounds__(192, 1)
    dep_mk_gemm_core2(const __grid_constant__ depmk::TmapParam tmapXp, const __grid_constant__ depmk::TmapParam tmapWp,
        unsigned short* y, int m, int n, int k, int ldy, int wld, u64* stamps)
{
    using namespace depmk;
    extern __shared__ __align__(1024) unsigned char dynSmem[];
    __shared__ __align__(8) u64 fullBar[kStages];
    __shared__ __align__(8) u64 emptyBar[kGroups];
    __shared__ __align__(8) u64 accBar;
    __shared__ u32 tmemSlot;

    void const* tmapX = &tmapXp;
    void const* tmapW = &tmapWp;
    u32 const base = (smemU32(dynSmem) + 1023u) & ~1023u;
    int const warp = threadIdx.x >> 5;
    int const lane = threadIdx.x & 31;
    u32 const crank = clusterRank();
    u32 const rank = crank & 1u;      // rank in the pair: 0 = leader, 1 = peer
    u32 const pairBase = crank & ~1u; // the cluster rank of this pair's leader
    int const pair = blockIdx.x >> 1;
    int const n0 = pair * kNt;
    int const kb = k / (64 * kKs); // stages of the stream
    int const kbs = k / 64;        // 64-wide k-blocks
    bool const leader = rank == 0;
    u64* const stamp = (kStamp && stamps != nullptr) ? stamps + blockIdx.x * kStampWords : nullptr;
    if (stamp != nullptr && threadIdx.x == 0)
    {
        stamp[0] = globalTimer();
        u32 smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        stamp[11] = smid;
    }

    if (threadIdx.x == 0)
    {
        for (int s = 0; s < kStages; ++s)
        {
            mbarInit(smemU32(&fullBar[s]), 1);
        }
        for (int g = 0; g < kGroups; ++g)
        {
            mbarInit(smemU32(&emptyBar[g]), kXmc); // every pair of the cluster frees the stages (it multicasts X)
        }
        mbarInit(smemU32(&accBar), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        prefetchTmap(tmapX);
        prefetchTmap(tmapW);
    }
    if (warp == 1)
    {
        tmemAllocPair(smemU32(&tmemSlot), kPairTmemCols);
    }
    tcFenceBefore();
    __syncthreads();
    clusterSync();
    tcFenceAfter();
    u32 const tmem = tmemSlot;
    if (stamp != nullptr && threadIdx.x == 0)
    {
        stamp[1] = globalTimer();
    }

    if (warp == 0)
    {
        if (lane == 0)
        {
            u64 const polW = policyEvictFirst();
            u64 const polX = policyEvictLast();
            int const pre = kb < kStages ? kb : kStages;
            int const cta = int(blockIdx.x);
            long long waitCycles = 0;
            int const wRow = n0 + int(rank) * int(kPairBRows);
            int const slice = int(crank >> 1); // this CTA's slice of the shared X box
            unsigned short const xMask
                = kXmc == 1 ? 0 : static_cast<unsigned short>(((kXmc == 2 ? 0x5u : 0x55u)) << rank);
            for (int i = 0; i < pre; ++i)
            {
                u32 const st = base + i * kPairStageBytes;
                u32 const full = smemU32(&fullBar[i]);
                if (leader)
                {
                    mbarExpectTx(full, 2u * kKs * (kPairABytes + kPairBBytes));
                }
#pragma unroll
                for (int b = 0; b < kKs; ++b)
                {
                    tmaLoad2dPair(st + kPairBOff + b * kPairBAlloc, tmapW, wBoxX(i * kKs + b),
                        wBoxY(i * kKs + b, wRow, cta, kbs, wld), full, polW);
                }
            }
            for (int i = pre; i < pre + kPf && i < kb; ++i)
            {
#pragma unroll
                for (int b = 0; b < kKs; ++b)
                {
                    prefetchBoxL2(tmapW, wBoxX(i * kKs + b), wBoxY(i * kKs + b, wRow, cta, kbs, wld));
                }
            }
            asm volatile("griddepcontrol.wait;" ::: "memory");
            if (stamp != nullptr)
            {
                stamp[10] = globalTimer();
            }
            // Rounds of the ring, the stages unrolled: stage index, addresses and barriers are immediates, the parity
            // is the round's bit.
            for (int r = 0; r * kStages < kb; ++r)
#pragma unroll
                for (int s = 0; s < kStages; ++s)
                {
                    int const i = r * kStages + s;
                    if (i >= kb)
                    {
                        break;
                    }
                    u32 const st = base + s * kPairStageBytes;
                    u32 const full = smemU32(&fullBar[s]);
                    bool const loadX = !(kProbe & 1) || i < kStages;
                    if (i >= kStages)
                    {
                        bool const loadW = !(kProbe & 2);
                        if (s % kGroup == 0)
                        {
                            long long const c0 = kStamp ? clock64() : 0;
                            mbarWait(smemU32(&emptyBar[s / kGroup]), (r - 1) & 1);
                            if (kStamp)
                            {
                                waitCycles += clock64() - c0;
                            }
                        }
                        if (kPf > 0 && i + kPf < kb)
                        {
#pragma unroll
                            for (int b = 0; b < kKs; ++b)
                            {
                                prefetchBoxL2(
                                    tmapW, wBoxX((i + kPf) * kKs + b), wBoxY((i + kPf) * kKs + b, wRow, cta, kbs, wld));
                            }
                        }
                        if (leader)
                        {
                            mbarExpectTx(full, 2u * kKs * ((loadX ? kPairABytes : 0u) + (loadW ? kPairBBytes : 0u)));
                        }
                        if (loadW)
                        {
#pragma unroll
                            for (int b = 0; b < kKs; ++b)
                            {
                                tmaLoad2dPair(st + kPairBOff + b * kPairBAlloc, tmapW, wBoxX(i * kKs + b),
                                    wBoxY(i * kKs + b, wRow, cta, kbs, wld), full, polW);
                            }
                        }
                    }
                    if (loadX)
                    {
#pragma unroll
                        for (int b = 0; b < kKs; ++b)
                        {
                            if (kXmc == 1)
                            {
                                tmaLoad2dPair(
                                    st + b * kPairABytes, tmapX, (i * kKs + b) * 64, int(rank) * 128, full, polX);
                            }
                            else
                            {
                                tmaLoad2dPairMc(st + b * kPairABytes + u32(slice * kXRows * 128), tmapX,
                                    (i * kKs + b) * 64, int(rank) * 128 + slice * kXRows, full, xMask, polX);
                            }
                        }
                    }
                }
            if (stamp != nullptr)
            {
                stamp[9] = u64(waitCycles);
            }
        }
    }
    else if (warp == 1)
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        if (leader && lane == 0)
        {
            u32 const aLo0 = descLo(base);
            u32 const bLo0 = descLo(base + kPairBOff);
            long long waitCycles = 0;
            for (int r = 0; r * kStages < kb; ++r)
#pragma unroll
                for (int s = 0; s < kStages; ++s)
                {
                    int const i = r * kStages + s;
                    if (i >= kb)
                    {
                        break;
                    }
                    long long const c0 = kStamp ? clock64() : 0;
                    mbarWait(smemU32(&fullBar[s]), r & 1);
                    if (kStamp && stamp != nullptr)
                    {
                        long long const c1 = clock64();
                        if (i == 0)
                        {
                            stamp[2] = globalTimer();
                            stamp[3] = u64(c1);
                        }
                        else
                        {
                            waitCycles += c1 - c0;
                        }
                    }
                    if (kGroup == 1)
                    {
                        tcFenceAfter();
                    }
                    if (!(kProbe & 4))
                    {
                        u32 const off = u32(s) * (kPairStageBytes >> 4);
#pragma unroll
                        for (int b = 0; b < kKs; ++b)
                        {
#pragma unroll
                            for (int kk = 0; kk < 4; ++kk)
                            {
                                mmaBf16Pair(tmem, aLo0 + off + b * (kPairABytes >> 4) + 2 * kk,
                                    bLo0 + off + b * (kPairBAlloc >> 4) + 2 * kk, kIdescPair, (i | b | kk) != 0);
                            }
                        }
                    }
                    // The group ending at this stage is refilled in the next round only if that round exists.
                    if (s % kGroup == kGroup - 1 && i - (kGroup - 1) + kStages < kb)
                    {
                        commitPairMc(
                            smemU32(&emptyBar[s / kGroup]), static_cast<unsigned short>((1u << (2 * kXmc)) - 1u));
                    }
                }
            if (stamp != nullptr)
            {
                stamp[4] = globalTimer();
                stamp[5] = u64(clock64());
                stamp[8] = u64(waitCycles);
            }
            commitPairMc(smemU32(&accBar), static_cast<unsigned short>(3u << pairBase));
        }
        __syncwarp();
    }
    else
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        int const q = warp & 3;
        mbarWait(smemU32(&accBar), 0);
        tcFenceAfter();
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        if (stamp != nullptr && warp == 2 && lane == 0)
        {
            stamp[6] = globalTimer();
        }
        int const row = int(rank) * 128 + q * 32 + lane;
#pragma unroll
        for (int c = 0; c < kNt; c += 16)
        {
            u32 r[16];
            tmemLd16(tmem + (u32(q * 32) << 16) + c, r);
            tmemWaitLd();
            int const col = n0 + c;
            if (row < m && col < n)
            {
                unsigned short* p = y + static_cast<long long>(row) * ldy + col;
                stGlobal128(p, packBf16(r[0], r[1]), packBf16(r[2], r[3]), packBf16(r[4], r[5]), packBf16(r[6], r[7]));
                if (col + 8 < n)
                {
                    stGlobal128(p + 8, packBf16(r[8], r[9]), packBf16(r[10], r[11]), packBf16(r[12], r[13]),
                        packBf16(r[14], r[15]));
                }
            }
        }
        if (stamp != nullptr && warp == 2 && lane == 0)
        {
            stamp[7] = globalTimer();
        }
    }
    tcFenceBefore();
    __syncthreads();
    clusterSync();
    if (stamp != nullptr && threadIdx.x == 0)
    {
        stamp[12] = globalTimer();
    }
    if (warp == 1)
    {
        tcFenceAfter();
        tmemDeallocPair(tmem, kPairTmemCols);
    }
}

// ---- the elected pair kernel (dep_mk_gemm_core2e) ------------------------------------------------------------------
//
// The pair GEMM of dep_mk_gemm_core2 (the same TMA boxes, the same MMAs in the same order, the same FP32 accumulation
// and BF16 rounding, hence the same bits), with the producer (warp 0) and the MMA issuer (warp 1 of the leader) run as
// whole converged warps. Each TMA, expect_tx, MMA and commit is issued by one elect.sync lane inside its own asm block,
// so its operands stay warp-uniform and live in uniform registers. A single-lane caller (dep_mk_gemm_core2's
// `lane == 0` regions) compiles every such instruction into an ELECT / BRA.U.ANY lane loop with R2UR moves around it;
// at narrow N that loop, not the tensor pipe, bounds the issue rate.
//
// DEP_MK_FRONT_PREP = 1: the epilogue is the attention's decode prep instead of the BF16 store of Y. It writes what the
// TEP op multi_request_prep_append writes for the projection Y = X W^T, byte for byte:
//  - fused operand qkvOut [rows, (HQ + 2 HKV) 64] BF16: q and k heads weightless-RMS-normalized (q also pre-scaled,
//    and with DEP_MK_FRONT_PREP_ROPE rotated), v heads copied; gateOut [rows, HQ 64] BF16: the gate heads copied;
//  - Q in E4M3 [rows, HQ, 64] and K / V in E4M3 into the paged pool [pages, HKV, P, 64] at the row's cache position;
//  - CTA 0: the FMHA's two scale words and the cumulative query lengths.
// Every pair tile is NT = 64 c columns, i.e. c whole heads of the projection (each 64-wide chunk is one q, gate, k or
// v head in the projection's layout: q / gate interleaved per head then k then v, or with DEP_MK_FRONT_PREP_PERMUTED
// q, k, v, gate). The epilogue thread owns one row (its TMEM lane), so a head's 64 values are in its registers and
// the op's per-head arithmetic needs no exchange:
//  - inputs: the accumulator rounded to BF16 (cvt.rn, the GEMM's own store rounding), read back as FP32;
//  - inverse RMS: eight 8-element lanes, each the in-order add.rn of its squares, then lane bit 0, 1, 2 single adds
//    (the op's _inverse_rms_per_item tree), rsqrt.approx.ftz(total / 64 + eps);
//  - normalize: bf16(x * inv), then bf16(that * scale) (scale = q pre-scale on q heads, 1 on k heads);
//  - RoPE (GPT-J pairs 2p, 2p + 1, fp32 table row [cos 32 | sin 32] of the row's position):
//    even' = fma.rn.ftz(even, cos, mul.rn.ftz(-odd, sin)), odd' = fma.rn.ftz(odd, cos, mul.rn.ftz(even, sin)), then
//    BF16;
//  - E4M3: e4m3_rn_satfinite(bf16(b * bf16(orig_quant))) of the BF16 value written to the fused operand.
// Row r of sequence b = r / Q (t = r % Q) sits at position p = seq_lens[b] - Q + t; its K / V go to
// pool[block_tables[b][kv][p >> log2 P], kv_head, p & (P - 1), :].
//
// Ownership and progress (in addition to dep_mk_gemm_core2's): every byte the prep writes has one writer, the thread
// of its row in the CTA whose tile holds its head; the scale words and cu_seqlens have one writer (CTA 0, thread 64).
// Every global read and write of the epilogue follows griddepcontrol.wait. The row's metadata (sequence length, page
// ids) is read after that wait and before the accumulator barrier, while the mainloop runs.

#ifndef DEP_MK_FRONT_PREP
#define DEP_MK_FRONT_PREP 0
#endif
#ifndef DEP_MK_FRONT_PREP_PERMUTED
#define DEP_MK_FRONT_PREP_PERMUTED 0
#endif
#ifndef DEP_MK_FRONT_PREP_ROPE
#define DEP_MK_FRONT_PREP_ROPE 0
#endif
#ifndef DEP_MK_FRONT_PREP_HQ
#define DEP_MK_FRONT_PREP_HQ 128
#endif
#ifndef DEP_MK_FRONT_PREP_HKV
#define DEP_MK_FRONT_PREP_HKV 16
#endif
// The prep epilogue's instruction forms (the same operations on the same values in the same order, hence the same
// bits): 0 = scalar FP32 -> BF16 conversions (cvt.rn.bf16.f32, one value each); 1 = every FP32 -> BF16 rounding of a
// head's adjacent element pair done by one cvt.rn.bf16x2.f32; 2 = 1, plus the element pairs' FP32 multiplies, adds and
// FMAs as .f32x2 instructions (two IEEE operations, each rounded as the scalar one). Off (0) by default.
#ifndef DEP_MK_FRONT_PREP_X2
#define DEP_MK_FRONT_PREP_X2 0
#endif
// The prep epilogue's stores: 0 = each thread stores its row's segments (16 B per store, 32 rows per warp store);
// 1 = staged: each warp writes its rows' segments to its smem slot and stores them row-contiguous (8 rows x 64 B
// of BF16, 16 rows x 32 B of E4M3 Q per warp store), the K / V pool copies per row as with 0; 2 = 1, and the K / V
// pool copies staged too (16 rows x 32 B per warp store, each row's page address taken from its owner lane). The same
// bytes to the same addresses. Off (0) by default.
#ifndef DEP_MK_FRONT_PREP_STG
#define DEP_MK_FRONT_PREP_STG 0
#endif

__device__ __forceinline__ void mbarExpectTxE(u32 bar, u32 tx)
{
    asm volatile(
        "{\n\t.reg .b32 r;\n\t.reg .pred e;\n\telect.sync r|e, 0xffffffff;\n\t"
        "@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n\t}" ::"r"(bar),
        "r"(tx)
        : "memory");
}

__device__ __forceinline__ void tmaLoad2dPairE(u32 dst, void const* tmap, int x, int y, u32 leaderBar, u64 policy)
{
    asm volatile(
        "{\n\t.reg .b32 r;\n\t.reg .pred e;\n\telect.sync r|e, 0xffffffff;\n\t"
        "@e "
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint.cta_group::2"
        " [%0], [%1, {%2, %3}], [%4], %5;\n\t}" ::"r"(dst),
        "l"(tmap), "r"(x), "r"(y), "r"(leaderBar & 0xFEFFFFFFu), "l"(policy)
        : "memory");
}

__device__ __forceinline__ void tmaLoad2dPairMcE(
    u32 dst, void const* tmap, int x, int y, u32 leaderBar, unsigned short ctaMask, u64 policy)
{
    asm volatile(
        "{\n\t.reg .b32 r;\n\t.reg .pred e;\n\telect.sync r|e, 0xffffffff;\n\t"
        "@e cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster"
        ".cta_group::2.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5, %6;\n\t}" ::"r"(dst),
        "l"(tmap), "r"(x), "r"(y), "r"(leaderBar & 0xFEFFFFFFu), "h"(ctaMask), "l"(policy)
        : "memory");
}

__device__ __forceinline__ void mmaBf16PairE(u32 d, u32 aLo, u32 bLo, u32 idesc, u32 acc)
{
    asm volatile(
        "{\n\t.reg .pred p, e;\n\t.reg .b32 r;\n\t.reg .b64 da, db;\n\t"
        "mov.b64 da, {%1, %3};\n\tmov.b64 db, {%2, %3};\n\t"
        "setp.ne.b32 p, %5, 0;\n\telect.sync r|e, 0xffffffff;\n\t"
        "@e tcgen05.mma.cta_group::2.kind::f16 [%0], da, db, %4, p;\n\t}\n" ::"r"(d),
        "r"(aLo), "r"(bLo), "r"(depmk::kDescHi), "r"(idesc), "r"(acc)
        : "memory");
}

__device__ __forceinline__ void commitPairMcE(u32 bar, unsigned short mask)
{
    asm volatile(
        "{\n\t.reg .b32 r;\n\t.reg .pred e;\n\telect.sync r|e, 0xffffffff;\n\t"
        "@e tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n\t}" ::
            "r"(bar),
        "h"(mask)
        : "memory");
}

namespace depmk
{
// The prep epilogue's arguments (one by-value kernel parameter; gemm_core.py PrepParam has the same layout).
struct PrepParam
{
    unsigned short* qkvOut;  // BF16 [rows, (HQ + 2 HKV) 64]
    unsigned short* gateOut; // BF16 [rows, HQ 64]
    unsigned char* q8;       // E4M3 [rows, HQ, 64]
    unsigned char* pool;     // E4M3 [pages, HKV, P, 64]
    int const* blockTables;  // int32 [>= seqs, 2, max pages]
    int const* seqLens;      // int32 [>= seqs]: the sequence's length including this step's rows
    int const* positions;    // int32 [rows]: RoPE positions (DEP_MK_FRONT_PREP_ROPE)
    float const* cosSin;     // fp32 [positions, 64] = [cos 32 | sin 32] (DEP_MK_FRONT_PREP_ROPE)
    float const* origQuant;  // the cache's quant scale (1 word)
    float const* quantOrig;  // the cache's dequant scale (1 word)
    float* bmm1;             // 2 words
    float* bmm2;             // 1 word
    int* cuSeqlens;          // seqs + 1 words (written when rowsPerSeq > 1)
    long long btStrideSeq;
    long long btStrideKv;
    int qkvOutStride;
    int gateOutStride;
    int numSeqs;
    int rowsPerSeq;
    int log2P;
    float eps;
    float qScale;
    float bmm1Host;
    float oScale;
    int pad;
};

constexpr int kPrep = DEP_MK_FRONT_PREP;
constexpr int kHq = DEP_MK_FRONT_PREP_HQ;
constexpr int kHkv = DEP_MK_FRONT_PREP_HKV;
constexpr int kPrepPermuted = DEP_MK_FRONT_PREP_PERMUTED;
constexpr int kPrepRope = DEP_MK_FRONT_PREP_ROPE;
constexpr int kPrepX2 = DEP_MK_FRONT_PREP_X2;
constexpr int kPrepStg = DEP_MK_FRONT_PREP_STG;
// Staged stores: each epilogue warp's smem slot (in the stage ring, free once the accumulator barrier completes):
// [0, 2048) one BF16 half-head of its 32 rows, [2048, 3072) its E4M3 copy.
constexpr u32 kStgSlot = 4096;
static_assert(kPrepX2 >= 0 && kPrepX2 <= 2, "prep epilogue form 0, 1 or 2");
static_assert(!kPrep || kNt % 64 == 0, "the prep epilogue needs whole 64-wide heads per pair tile");
// RoPE prep: each epilogue warp keeps its rows' table rows [cos 32 | sin 32] in TMEM columns kRopeTmemCol + 64 w2
// (w2 = 0 / 1: the first / second warp of the lane quarter), next to the accumulator (columns 0 .. NT - 1 <= 255).
constexpr u32 kRopeTmemCol = 256;
constexpr u32 kTmemCols2e = kPrepRope ? 512 : kPairTmemCols;
constexpr int kChunkQ = 0;
constexpr int kChunkGate = 1;
constexpr int kChunkK = 2;
constexpr int kChunkV = 3;
} // namespace depmk

// The kind and head of 64-wide chunk c of the projection.
__device__ __forceinline__ void prepChunk(int c, int& kind, int& head)
{
    using namespace depmk;
    if (kPrepPermuted)
    {
        kind = c < kHq ? kChunkQ : c < kHq + kHkv ? kChunkK : c < kHq + 2 * kHkv ? kChunkV : kChunkGate;
        head = c < kHq ? c : c < kHq + kHkv ? c - kHq : c < kHq + 2 * kHkv ? c - kHq - kHkv : c - kHq - 2 * kHkv;
    }
    else
    {
        kind = c < 2 * kHq ? (c & 1 ? kChunkGate : kChunkQ) : c < 2 * kHq + kHkv ? kChunkK : kChunkV;
        head = c < 2 * kHq ? c >> 1 : c < 2 * kHq + kHkv ? c - 2 * kHq : c - 2 * kHq - kHkv;
    }
}

__device__ __forceinline__ float pMulRn(float a, float b)
{
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float pAddRn(float a, float b)
{
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float pMulFtz(float a, float b)
{
    float r;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float pFmaFtz(float a, float b, float c)
{
    float r;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

__device__ __forceinline__ float pRsqrtFtz(float x)
{
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// FP32 -> BF16 bits, round to nearest even.
__device__ __forceinline__ u32 pBf16(float x)
{
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ float pBf16Val(u32 h)
{
    return __uint_as_float(h << 16);
}

// Two FP32 -> E4M3 RN satfinite, lo in the low byte.
__device__ __forceinline__ u32 pE4m3x2(float lo, float hi)
{
    unsigned short d;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(hi), "f"(lo));
    return d;
}

// Element e of a head held as packed BF16 pairs (hp[e / 2], element 2 i in the low half), as FP32.
__device__ __forceinline__ float pElem(u32 const (&hp)[32], int e)
{
    return __uint_as_float(e & 1 ? hp[e >> 1] & 0xffff0000u : hp[e >> 1] << 16);
}

// Two FP32 -> one packed BF16 pair, round to nearest even (lo in the low half).
__device__ __forceinline__ u32 pPack2(float lo, float hi)
{
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

// The 32 BF16 values of half `hf` of a head (packed pairs hp[16 hf ..]) to `dst` (64 B, 16 B aligned).
__device__ __forceinline__ void pStoreBf16Half(unsigned short* dst, u32 const (&hp)[32], int hf)
{
#pragma unroll
    for (int i = 0; i < 16; i += 4)
    {
        int const e = 16 * hf + i;
        depmk::stGlobal128(dst + 2 * i, hp[e], hp[e + 1], hp[e + 2], hp[e + 3]);
    }
}

// The E4M3 copies of half `hf` of a head: e4m3(bf16(b * scale)) of each BF16 value b, to `dst` (32 B, 16 B aligned).
__device__ __forceinline__ void pStoreE4m3Half(unsigned char* dst, u32 const (&hp)[32], int hf, float scale)
{
#pragma unroll
    for (int i = 0; i < 32; i += 16)
    {
        u32 w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            int const e = 32 * hf + i + 4 * j;
            float const f0 = pBf16Val(pBf16(pMulRn(pElem(hp, e + 0), scale)));
            float const f1 = pBf16Val(pBf16(pMulRn(pElem(hp, e + 1), scale)));
            float const f2 = pBf16Val(pBf16(pMulRn(pElem(hp, e + 2), scale)));
            float const f3 = pBf16Val(pBf16(pMulRn(pElem(hp, e + 3), scale)));
            w[j] = pE4m3x2(f0, f1) | (pE4m3x2(f2, f3) << 16);
        }
        depmk::stGlobal128(dst + i, w[0], w[1], w[2], w[3]);
    }
}

// One q / k head (packed BF16 pairs, in place): the inverse RMS over all 64 values, then the prep's operand value of
// the halves this warp owns (`own` bit 0: elements 0..31, bit 1: 32..63). RoPE: the row's table row is at TMEM
// address tcs (columns 0..31 cosine, 32..63 sine of pairs 0..31; warp-collective loads).
__device__ __forceinline__ void pNormHead(u32 (&hp)[32], float eps, float scale, int own, u32 tcs)
{
    float s[8];
#pragma unroll
    for (int l = 0; l < 8; ++l)
    {
        float const x0 = pElem(hp, 8 * l);
        float const x1 = pElem(hp, 8 * l + 1);
        float a = pAddRn(pMulRn(x0, x0), pMulRn(x1, x1));
#pragma unroll
        for (int j = 2; j < 8; ++j)
        {
            float const x = pElem(hp, 8 * l + j);
            a = pAddRn(a, pMulRn(x, x));
        }
        s[l] = a;
    }
    float const total
        = pAddRn(pAddRn(pAddRn(s[0], s[1]), pAddRn(s[2], s[3])), pAddRn(pAddRn(s[4], s[5]), pAddRn(s[6], s[7])));
    float const inv = pRsqrtFtz(pAddRn(pMulRn(total, 0.015625f), eps));
#pragma unroll
    for (int hf = 0; hf < 2; ++hf)
    {
        if (!(own & (1 << hf)))
        {
            continue;
        }
        u32 c4[16];
        u32 s4[16];
        if (depmk::kPrepRope)
        {
            depmk::tmemLd16(tcs + 16 * hf, c4);
            depmk::tmemLd16(tcs + 32 + 16 * hf, s4);
            depmk::tmemWaitLd();
        }
#pragma unroll
        for (int p = 0; p < 16; ++p)
        {
            int const e = 32 * hf + 2 * p;
            float ev = pBf16Val(pBf16(pMulRn(pBf16Val(pBf16(pMulRn(pElem(hp, e), inv))), scale)));
            float od = pBf16Val(pBf16(pMulRn(pBf16Val(pBf16(pMulRn(pElem(hp, e + 1), inv))), scale)));
            if (depmk::kPrepRope)
            {
                float const c = __uint_as_float(c4[p]);
                float const sn = __uint_as_float(s4[p]);
                float const e2 = pFmaFtz(ev, c, pMulFtz(-od, sn));
                od = pFmaFtz(od, c, pMulFtz(ev, sn));
                ev = e2;
            }
            hp[e >> 1] = pPack2(ev, od);
        }
    }
}

// ---- the paired prep forms (DEP_MK_FRONT_PREP_X2 = 1 / 2) ----
// A packed BF16 pair w (element 2 i in the low half) as two FP32 values; a value rounded by cvt.rn.bf16x2.f32 and
// read back this way is the scalar form's pBf16Val(pBf16(x)) of each element.
__device__ __forceinline__ float pLo(u32 w)
{
    return __uint_as_float(w << 16);
}

__device__ __forceinline__ float pHi(u32 w)
{
    return __uint_as_float(w & 0xffff0000u);
}

// (a0, a1) * (b0, b1), each product mul.rn.f32 (form 2: one mul.rn.f32x2).
__device__ __forceinline__ void p2Mul(float& d0, float& d1, float a0, float a1, float b0, float b1)
{
    if (depmk::kPrepX2 >= 2)
    {
        asm("{\n\t.reg .b64 a, b, d;\n\tmov.b64 a, {%2, %3};\n\tmov.b64 b, {%4, %5};\n\t"
            "mul.rn.f32x2 d, a, b;\n\tmov.b64 {%0, %1}, d;\n\t}"
            : "=f"(d0), "=f"(d1)
            : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
    }
    else
    {
        d0 = pMulRn(a0, b0);
        d1 = pMulRn(a1, b1);
    }
}

// (a0, a1) + (b0, b1), each add.rn.f32 (form 2: one add.rn.f32x2).
__device__ __forceinline__ void p2Add(float& d0, float& d1, float a0, float a1, float b0, float b1)
{
    if (depmk::kPrepX2 >= 2)
    {
        asm("{\n\t.reg .b64 a, b, d;\n\tmov.b64 a, {%2, %3};\n\tmov.b64 b, {%4, %5};\n\t"
            "add.rn.f32x2 d, a, b;\n\tmov.b64 {%0, %1}, d;\n\t}"
            : "=f"(d0), "=f"(d1)
            : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
    }
    else
    {
        d0 = pAddRn(a0, b0);
        d1 = pAddRn(a1, b1);
    }
}

// (a0, a1) * (b0, b1), each mul.rn.ftz.f32 (form 2: one mul.rn.ftz.f32x2).
__device__ __forceinline__ void p2MulFtz(float& d0, float& d1, float a0, float a1, float b0, float b1)
{
    if (depmk::kPrepX2 >= 2)
    {
        asm("{\n\t.reg .b64 a, b, d;\n\tmov.b64 a, {%2, %3};\n\tmov.b64 b, {%4, %5};\n\t"
            "mul.rn.ftz.f32x2 d, a, b;\n\tmov.b64 {%0, %1}, d;\n\t}"
            : "=f"(d0), "=f"(d1)
            : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
    }
    else
    {
        d0 = pMulFtz(a0, b0);
        d1 = pMulFtz(a1, b1);
    }
}

// (a0, a1) * (b0, b1) + (c0, c1), each fma.rn.ftz.f32 (form 2: one fma.rn.ftz.f32x2).
__device__ __forceinline__ void p2FmaFtz(
    float& d0, float& d1, float a0, float a1, float b0, float b1, float c0, float c1)
{
    if (depmk::kPrepX2 >= 2)
    {
        asm("{\n\t.reg .b64 a, b, c, d;\n\tmov.b64 a, {%2, %3};\n\tmov.b64 b, {%4, %5};\n\tmov.b64 c, {%6, %7};\n\t"
            "fma.rn.ftz.f32x2 d, a, b, c;\n\tmov.b64 {%0, %1}, d;\n\t}"
            : "=f"(d0), "=f"(d1)
            : "f"(a0), "f"(a1), "f"(b0), "f"(b1), "f"(c0), "f"(c1));
    }
    else
    {
        d0 = pFmaFtz(a0, b0, c0);
        d1 = pFmaFtz(a1, b1, c1);
    }
}

// pNormHead in the paired forms: the same inverse RMS (lanes l = 2 m, 2 m + 1 run as one pair: elements 16 m + j and
// 16 m + 8 + j), the same two roundings per element (x * inv, then * scale, each to BF16) and the same RoPE.
//  - RoPE even' = fma(even, cos, mul(-odd, sin)) = fma(even, cos, mul(odd, -sin)) (mul.rn is sign-symmetric), so the
//    pair (even', odd') = fma((even, odd), (cos, cos), mul((odd, even), (-sin, sin))).
__device__ __forceinline__ void pNormHeadX2(u32 (&hp)[32], float eps, float scale, int own, u32 tcs)
{
    float s[8];
#pragma unroll
    for (int m = 0; m < 4; ++m)
    {
        float a0, a1, b0, b1;
        p2Mul(a0, a1, pElem(hp, 16 * m), pElem(hp, 16 * m + 8), pElem(hp, 16 * m), pElem(hp, 16 * m + 8));
        p2Mul(b0, b1, pElem(hp, 16 * m + 1), pElem(hp, 16 * m + 9), pElem(hp, 16 * m + 1), pElem(hp, 16 * m + 9));
        p2Add(a0, a1, a0, a1, b0, b1);
#pragma unroll
        for (int j = 2; j < 8; ++j)
        {
            float const x0 = pElem(hp, 16 * m + j);
            float const x1 = pElem(hp, 16 * m + 8 + j);
            p2Mul(b0, b1, x0, x1, x0, x1);
            p2Add(a0, a1, a0, a1, b0, b1);
        }
        s[2 * m] = a0;
        s[2 * m + 1] = a1;
    }
    float const total
        = pAddRn(pAddRn(pAddRn(s[0], s[1]), pAddRn(s[2], s[3])), pAddRn(pAddRn(s[4], s[5]), pAddRn(s[6], s[7])));
    float const inv = pRsqrtFtz(pAddRn(pMulRn(total, 0.015625f), eps));
#pragma unroll
    for (int hf = 0; hf < 2; ++hf)
    {
        if (!(own & (1 << hf)))
        {
            continue;
        }
        u32 c4[16];
        u32 s4[16];
        if (depmk::kPrepRope)
        {
            depmk::tmemLd16(tcs + 16 * hf, c4);
            depmk::tmemLd16(tcs + 32 + 16 * hf, s4);
            depmk::tmemWaitLd();
        }
#pragma unroll
        for (int p = 0; p < 16; ++p)
        {
            u32 const w = hp[16 * hf + p];
            float t0, t1;
            p2Mul(t0, t1, pLo(w), pHi(w), inv, inv);
            u32 const b = pPack2(t0, t1);
            p2Mul(t0, t1, pLo(b), pHi(b), scale, scale);
            u32 const v = pPack2(t0, t1);
            if (depmk::kPrepRope)
            {
                float const ev = pLo(v);
                float const od = pHi(v);
                float const c = __uint_as_float(c4[p]);
                float const sn = __uint_as_float(s4[p]);
                float m0, m1;
                p2MulFtz(m0, m1, od, ev, -sn, sn);
                p2FmaFtz(t0, t1, ev, od, c, c, m0, m1);
                hp[16 * hf + p] = pPack2(t0, t1);
            }
            else
            {
                hp[16 * hf + p] = v; // pPack2 of two BF16-exact values is the pair itself
            }
        }
    }
}

// pStoreE4m3Half in the paired forms: e4m3(bf16(b * scale)) of each BF16 value b, two elements per rounding.
__device__ __forceinline__ void pStoreE4m3HalfX2(unsigned char* dst, u32 const (&hp)[32], int hf, float scale)
{
#pragma unroll
    for (int i = 0; i < 32; i += 16)
    {
        u32 w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            int const e = 32 * hf + i + 4 * j;
            u32 const wa = hp[e >> 1];
            u32 const wb = hp[(e >> 1) + 1];
            float t0, t1, t2, t3;
            p2Mul(t0, t1, pLo(wa), pHi(wa), scale, scale);
            p2Mul(t2, t3, pLo(wb), pHi(wb), scale, scale);
            u32 const ba = pPack2(t0, t1);
            u32 const bb = pPack2(t2, t3);
            w[j] = pE4m3x2(pLo(ba), pHi(ba)) | (pE4m3x2(pLo(bb), pHi(bb)) << 16);
        }
        depmk::stGlobal128(dst + i, w[0], w[1], w[2], w[3]);
    }
}

// The E4M3 words of half `hf` of a head (pStoreE4m3Half's / pStoreE4m3HalfX2's values, w[0..7] = its 32 bytes).
__device__ __forceinline__ void pE4m3HalfWords(u32 (&w)[8], u32 const (&hp)[32], int hf, float scale)
{
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        int const e = 32 * hf + 4 * j;
        if (depmk::kPrepX2)
        {
            u32 const wa = hp[e >> 1];
            u32 const wb = hp[(e >> 1) + 1];
            float t0, t1, t2, t3;
            p2Mul(t0, t1, pLo(wa), pHi(wa), scale, scale);
            p2Mul(t2, t3, pLo(wb), pHi(wb), scale, scale);
            u32 const ba = pPack2(t0, t1);
            u32 const bb = pPack2(t2, t3);
            w[j] = pE4m3x2(pLo(ba), pHi(ba)) | (pE4m3x2(pLo(bb), pHi(bb)) << 16);
        }
        else
        {
            float const f0 = pBf16Val(pBf16(pMulRn(pElem(hp, e + 0), scale)));
            float const f1 = pBf16Val(pBf16(pMulRn(pElem(hp, e + 1), scale)));
            float const f2 = pBf16Val(pBf16(pMulRn(pElem(hp, e + 2), scale)));
            float const f3 = pBf16Val(pBf16(pMulRn(pElem(hp, e + 3), scale)));
            w[j] = pE4m3x2(f0, f1) | (pE4m3x2(f2, f3) << 16);
        }
    }
}

__device__ __forceinline__ void stShared128(u32 a, u32 x, u32 y, u32 z, u32 w)
{
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}

__device__ __forceinline__ uint4 ldShared128(u32 a)
{
    uint4 v;
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(a)
                 : "memory");
    return v;
}

// DEP_MK_FRONT_PREP_STG: the owned halves of one head of the warp's 32 rows (rows rowW .. rowW + 31; this lane's
// row = rowW + lane, live = row < m). BF16: lane t's 4 x 16 B of a half go to slot row t, 16-B chunk c at
// c ^ ((t >> 1) & 3) (each 8 lanes cover all banks); then lane l stores row 8 k + l / 4, chunk l % 4 (8 whole 64-B
// row segments per warp store) to col16 + row * stride16 + 32 hf. E4M3 Q (q8, or nullptr): slot rows of 32 B,
// chunk c at c ^ ((t >> 2) & 1); lane l stores row 16 k + l / 2, chunk l % 2 to q8 + row * kHq * 64 + 32 hf.
// pool (or nullptr): this row's paged K / V destination; stored per row (DEP_MK_FRONT_PREP_STG 1), or staged as
// the E4M3 Q copy with row rr's address shuffled from lane rr (2).
__device__ __forceinline__ void pStagedStores(u32 slot, u32 const (&hp)[32], int own, int lane, long long rowW, int m,
    unsigned short* col16, long long stride16, unsigned char* q8, unsigned char* pool, bool live, float scale)
{
    using namespace depmk;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf)
    {
        if (!(own & (1 << hf)))
        {
            continue;
        }
#pragma unroll
        for (int c = 0; c < 4; ++c)
        {
            stShared128(slot + u32(lane) * 64u + 16u * u32(c ^ ((lane >> 1) & 3)), hp[16 * hf + 4 * c],
                hp[16 * hf + 4 * c + 1], hp[16 * hf + 4 * c + 2], hp[16 * hf + 4 * c + 3]);
        }
        if (q8 != nullptr || pool != nullptr)
        {
            u32 w[8];
            pE4m3HalfWords(w, hp, hf, scale);
            if (q8 != nullptr || kPrepStg >= 2)
            {
#pragma unroll
                for (int c = 0; c < 2; ++c)
                {
                    stShared128(slot + 2048u + u32(lane) * 32u + 16u * u32(c ^ ((lane >> 2) & 1)), w[4 * c],
                        w[4 * c + 1], w[4 * c + 2], w[4 * c + 3]);
                }
            }
            else if (live)
            {
                stGlobal128(pool + 32 * hf, w[0], w[1], w[2], w[3]);
                stGlobal128(pool + 32 * hf + 16, w[4], w[5], w[6], w[7]);
            }
        }
        __syncwarp();
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            int const rr = 8 * k + (lane >> 2);
            int const c = lane & 3;
            uint4 const v = ldShared128(slot + u32(rr) * 64u + 16u * u32(c ^ ((rr >> 1) & 3)));
            if (rowW + rr < m)
            {
                stGlobal128(col16 + (rowW + rr) * stride16 + 32 * hf + 8 * c, v.x, v.y, v.z, v.w);
            }
        }
        if (q8 != nullptr || (kPrepStg >= 2 && pool != nullptr))
        {
#pragma unroll
            for (int k = 0; k < 2; ++k)
            {
                int const rr = 16 * k + (lane >> 1);
                int const c = lane & 1;
                uint4 const v = ldShared128(slot + 2048u + u32(rr) * 32u + 16u * u32(c ^ ((rr >> 2) & 1)));
                unsigned char* const dst = q8 != nullptr ? q8 + (rowW + rr) * (kHq * 64)
                                                         : reinterpret_cast<unsigned char*>(__shfl_sync(0xffffffffu,
                                                             reinterpret_cast<unsigned long long>(pool), rr));
                if (rowW + rr < m)
                {
                    stGlobal128(dst + 32 * hf + 16 * c, v.x, v.y, v.z, v.w);
                }
            }
        }
        __syncwarp();
    }
}

namespace depmk
{
// Epilogue warps: 4 (plain BF16 store) or, with the prep, 8: two per TMEM lane quarter, the first owning the first
// NT / 64 halves (32 columns each) of the tile and the second the rest.
constexpr int kEpiWarps = kPrep ? 8 : 4;
constexpr int kThreads2e = 64 + 32 * kEpiWarps;
} // namespace depmk

extern "C" __global__ void __launch_bounds__(depmk::kThreads2e, 1) dep_mk_gemm_core2e(
    const __grid_constant__ depmk::TmapParam tmapXp, const __grid_constant__ depmk::TmapParam tmapWp, unsigned short* y,
    int m, int n, int k, int ldy, int wld, u64* stamps, const __grid_constant__ depmk::PrepParam prep)
{
    using namespace depmk;
    extern __shared__ __align__(1024) unsigned char dynSmem[];
    __shared__ __align__(8) u64 fullBar[kStages];
    __shared__ __align__(8) u64 emptyBar[kGroups];
    __shared__ __align__(8) u64 accBar;
    __shared__ u32 tmemSlot;

    void const* tmapX = &tmapXp;
    void const* tmapW = &tmapWp;
    u32 const base = (smemU32(dynSmem) + 1023u) & ~1023u;
    int const warp = threadIdx.x >> 5;
    int const lane = threadIdx.x & 31;
    u32 const crank = clusterRank();
    u32 const rank = crank & 1u;
    u32 const pairBase = crank & ~1u;
    int const pair = blockIdx.x >> 1;
    int const n0 = pair * kNt;
    int const kb = k / (64 * kKs);
    int const kbs = k / 64;
    bool const leader = rank == 0;
    u64* const stamp = (kStamp && stamps != nullptr) ? stamps + blockIdx.x * kStampWords : nullptr;
    if (stamp != nullptr && threadIdx.x == 0)
    {
        stamp[0] = globalTimer();
        u32 smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        stamp[11] = smid;
    }

    if (threadIdx.x == 0)
    {
        for (int s = 0; s < kStages; ++s)
        {
            mbarInit(smemU32(&fullBar[s]), 1);
        }
        for (int g = 0; g < kGroups; ++g)
        {
            mbarInit(smemU32(&emptyBar[g]), kXmc);
        }
        mbarInit(smemU32(&accBar), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        prefetchTmap(tmapX);
        prefetchTmap(tmapW);
    }
    if (warp == 1)
    {
        tmemAllocPair(smemU32(&tmemSlot), kTmemCols2e);
    }
    tcFenceBefore();
    __syncthreads();
    clusterSync();
    tcFenceAfter();
    u32 const tmem = tmemSlot;
    if (stamp != nullptr && threadIdx.x == 0)
    {
        stamp[1] = globalTimer();
    }

    if (warp == 0)
    {
        // The whole warp runs the producer loop; one elected lane issues each instruction.
        u64 const polW = policyEvictFirst();
        u64 const polX = policyEvictLast();
        int const pre = kb < kStages ? kb : kStages;
        int const cta = int(blockIdx.x);
        long long waitCycles = 0;
        int const wRow = n0 + int(rank) * int(kPairBRows);
        int const slice = int(crank >> 1);
        unsigned short const xMask = kXmc == 1 ? 0 : static_cast<unsigned short>(((kXmc == 2 ? 0x5u : 0x55u)) << rank);
        for (int i = 0; i < pre; ++i)
        {
            u32 const st = base + i * kPairStageBytes;
            u32 const full = smemU32(&fullBar[i]);
            if (leader)
            {
                mbarExpectTxE(full, 2u * kKs * (kPairABytes + kPairBBytes));
            }
#pragma unroll
            for (int b = 0; b < kKs; ++b)
            {
                tmaLoad2dPairE(st + kPairBOff + b * kPairBAlloc, tmapW, wBoxX(i * kKs + b),
                    wBoxY(i * kKs + b, wRow, cta, kbs, wld), full, polW);
            }
        }
        asm volatile("griddepcontrol.wait;" ::: "memory");
        if (stamp != nullptr && lane == 0)
        {
            stamp[10] = globalTimer();
        }
        for (int r = 0; r * kStages < kb; ++r)
#pragma unroll
            for (int s = 0; s < kStages; ++s)
            {
                int const i = r * kStages + s;
                if (i >= kb)
                {
                    break;
                }
                u32 const st = base + s * kPairStageBytes;
                u32 const full = smemU32(&fullBar[s]);
                bool const loadX = !(kProbe & 1) || i < kStages;
                if (i >= kStages)
                {
                    bool const loadW = !(kProbe & 2);
                    if (s % kGroup == 0)
                    {
                        long long const c0 = kStamp ? clock64() : 0;
                        mbarWait(smemU32(&emptyBar[s / kGroup]), (r - 1) & 1);
                        if (kStamp)
                        {
                            waitCycles += clock64() - c0;
                        }
                    }
                    if (leader)
                    {
                        mbarExpectTxE(full, 2u * kKs * ((loadX ? kPairABytes : 0u) + (loadW ? kPairBBytes : 0u)));
                    }
                    if (loadW)
                    {
#pragma unroll
                        for (int b = 0; b < kKs; ++b)
                        {
                            tmaLoad2dPairE(st + kPairBOff + b * kPairBAlloc, tmapW, wBoxX(i * kKs + b),
                                wBoxY(i * kKs + b, wRow, cta, kbs, wld), full, polW);
                        }
                    }
                }
                if (loadX)
                {
#pragma unroll
                    for (int b = 0; b < kKs; ++b)
                    {
                        if (kXmc == 1)
                        {
                            tmaLoad2dPairE(
                                st + b * kPairABytes, tmapX, (i * kKs + b) * 64, int(rank) * 128, full, polX);
                        }
                        else
                        {
                            tmaLoad2dPairMcE(st + b * kPairABytes + u32(slice * kXRows * 128), tmapX,
                                (i * kKs + b) * 64, int(rank) * 128 + slice * kXRows, full, xMask, polX);
                        }
                    }
                }
            }
        if (stamp != nullptr && lane == 0)
        {
            stamp[9] = u64(waitCycles);
        }
    }
    else if (warp == 1)
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        if (leader)
        {
            // The whole warp runs the issue loop; one elected lane issues each MMA and commit.
            u32 const aLo0 = descLo(base);
            u32 const bLo0 = descLo(base + kPairBOff);
            long long waitCycles = 0;
            for (int r = 0; r * kStages < kb; ++r)
#pragma unroll
                for (int s = 0; s < kStages; ++s)
                {
                    int const i = r * kStages + s;
                    if (i >= kb)
                    {
                        break;
                    }
                    long long const c0 = kStamp ? clock64() : 0;
                    mbarWait(smemU32(&fullBar[s]), r & 1);
                    if (kStamp && stamp != nullptr)
                    {
                        long long const c1 = clock64();
                        if (i == 0)
                        {
                            if (lane == 0)
                            {
                                stamp[2] = globalTimer();
                                stamp[3] = u64(c1);
                            }
                        }
                        else
                        {
                            waitCycles += c1 - c0;
                        }
                    }
                    if (kGroup == 1)
                    {
                        tcFenceAfter();
                    }
                    if (!(kProbe & 4))
                    {
                        u32 const off = u32(s) * (kPairStageBytes >> 4);
#pragma unroll
                        for (int b = 0; b < kKs; ++b)
                        {
#pragma unroll
                            for (int kk = 0; kk < 4; ++kk)
                            {
                                mmaBf16PairE(tmem, aLo0 + off + b * (kPairABytes >> 4) + 2 * kk,
                                    bLo0 + off + b * (kPairBAlloc >> 4) + 2 * kk, kIdescPair, (i | b | kk) != 0);
                            }
                        }
                    }
                    if (s % kGroup == kGroup - 1 && i - (kGroup - 1) + kStages < kb)
                    {
                        commitPairMcE(
                            smemU32(&emptyBar[s / kGroup]), static_cast<unsigned short>((1u << (2 * kXmc)) - 1u));
                    }
                }
            if (stamp != nullptr && lane == 0)
            {
                stamp[4] = globalTimer();
                stamp[5] = u64(clock64());
                stamp[8] = u64(waitCycles);
            }
            commitPairMcE(smemU32(&accBar), static_cast<unsigned short>(3u << pairBase));
        }
        __syncwarp();
    }
    else
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        int const q = warp & 3;
        int const row = int(rank) * 128 + q * 32 + lane;
        bool const live = row < m;
#if DEP_MK_FRONT_PREP
        // The row's cache position, pages and RoPE table row, read while the mainloop runs.
        int const second = (warp - 2) >= 4; // the second warp of this lane quarter
        int const halves = kNt / 32;
        int const h0 = second ? halves / 2 : 0;
        int const h1 = second ? halves : halves / 2;
        int const rowC = live ? row : 0;
        int const seq = rowC / prep.rowsPerSeq;
        int const position = prep.seqLens[seq] - prep.rowsPerSeq + (rowC - seq * prep.rowsPerSeq);
        int const* const table = prep.blockTables + seq * prep.btStrideSeq + (position >> prep.log2P);
        bool tileKv = false;
#pragma unroll
        for (int j = 0; j < kNt / 64; ++j)
        {
            int kind, head;
            prepChunk(n0 / 64 + j, kind, head);
            tileKv |= kind == kChunkK || kind == kChunkV;
        }
        long long const pageK = tileKv ? (long long) table[0] : 0;
        long long const pageV = tileKv ? (long long) table[prep.btStrideKv] : 0;
        int const slotRow = position & ((1 << prep.log2P) - 1);
        float const scaleBf = pBf16Val(pBf16(prep.origQuant[0]));
        // RoPE: the row's 256-B table row, read while the mainloop runs into this warp's TMEM table columns (lane =
        // row), read back by the same thread per head.
        u32 const tcs = tmem + (u32(q * 32) << 16) + kRopeTmemCol + 64u * u32(second);
        if (kPrepRope)
        {
            uint4 const* const src
                = reinterpret_cast<uint4 const*>(prep.cosSin + (long long) prep.positions[rowC] * 64);
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                u32 v[16];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    uint4 const t = src[4 * c + i];
                    v[4 * i] = t.x;
                    v[4 * i + 1] = t.y;
                    v[4 * i + 2] = t.z;
                    v[4 * i + 3] = t.w;
                }
                tmemSt16(tcs + 16 * c, v);
            }
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }
        long long const pageBytes = (long long) kHkv << (prep.log2P + 6);
        if (blockIdx.x == 0 && threadIdx.x == 64)
        {
            // The FMHA's scale words, in the built-in kernel's operation order, and the cumulative query lengths.
            float const s = prep.quantOrig[0];
            float const b1 = pMulRn(pMulRn(s, s), prep.bmm1Host);
            prep.bmm1[0] = b1;
            prep.bmm1[1] = pMulRn(b1, 1.4426950408889634f);
            prep.bmm2[0] = pMulRn(prep.oScale, s);
            if (prep.rowsPerSeq > 1)
            {
                for (int i = 0; i <= prep.numSeqs; ++i)
                {
                    prep.cuSeqlens[i] = i * prep.rowsPerSeq;
                }
            }
        }
#endif
        mbarWait(smemU32(&accBar), 0);
        tcFenceAfter();
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        if (stamp != nullptr && warp == 2 && lane == 0)
        {
            stamp[6] = globalTimer();
        }
#if DEP_MK_FRONT_PREP
#pragma unroll 1
        for (int j = h0 / 2; j * 2 < h1 && !(kProbe & 8); ++j)
        {
            int const own = (2 * j >= h0 && 2 * j < h1 ? 1 : 0) | (2 * j + 1 >= h0 && 2 * j + 1 < h1 ? 2 : 0);
            int kind, head;
            prepChunk(n0 / 64 + j, kind, head);
            bool const norm = kind == kChunkQ || kind == kChunkK;
            u32 h[32];
#pragma unroll
            for (int hf = 0; hf < 2; ++hf)
            {
                if (norm || (own & (1 << hf)))
                {
                    u32 r[2][16];
                    tmemLd16(tmem + (u32(q * 32) << 16) + 64 * j + 32 * hf, r[0]);
                    tmemLd16(tmem + (u32(q * 32) << 16) + 64 * j + 32 * hf + 16, r[1]);
                    tmemWaitLd();
#pragma unroll
                    for (int i = 0; i < 16; ++i)
                    {
                        h[16 * hf + i] = packBf16(r[i >> 3][(2 * i) & 15], r[i >> 3][(2 * i + 1) & 15]);
                    }
                }
            }
            long long const rowL = row;
            unsigned short* dst16;
            unsigned char* dst8 = nullptr;
            if (kind == kChunkGate)
            {
                dst16 = prep.gateOut + rowL * prep.gateOutStride + head * 64;
            }
            else if (kind == kChunkV)
            {
                dst16 = prep.qkvOut + rowL * prep.qkvOutStride + (kHq + kHkv + head) * 64;
                dst8 = prep.pool + pageV * pageBytes + ((long long) (head << prep.log2P) + slotRow) * 64;
            }
            else
            {
                bool const isQ = kind == kChunkQ;
                if (kProbe & 32)
                {
                }
                else if (kPrepX2)
                {
                    pNormHeadX2(h, prep.eps, isQ ? prep.qScale : 1.0f, own, tcs);
                }
                else
                {
                    pNormHead(h, prep.eps, isQ ? prep.qScale : 1.0f, own, tcs);
                }
                dst16 = prep.qkvOut + rowL * prep.qkvOutStride + ((isQ ? 0 : kHq) + head) * 64;
                dst8 = isQ ? prep.q8 + (rowL * kHq + head) * 64
                           : prep.pool + pageK * pageBytes + ((long long) (head << prep.log2P) + slotRow) * 64;
            }
            if (kPrepStg)
            {
                // Staged stores: the warp's 32 rows of each owned half go through its smem slot, then out as whole
                // 64-B (BF16) / 32-B (E4M3) row segments, 8 / 16 rows per warp store. The paged K / V copies keep
                // the per-row stores (their rows land on per-sequence pages).
                bool const q8 = kind == kChunkQ;
                long long const rowW = int(rank) * 128 + q * 32;
                unsigned short* const col16 = kind == kChunkGate ? prep.gateOut + head * 64
                    : kind == kChunkV                            ? prep.qkvOut + (kHq + kHkv + head) * 64
                                                                 : prep.qkvOut + ((q8 ? 0 : kHq) + head) * 64;
                long long const stride16 = kind == kChunkGate ? prep.gateOutStride : prep.qkvOutStride;
                pStagedStores(base + u32(warp - 2) * kStgSlot, h, own, lane, rowW, m, col16, stride16,
                    q8 ? prep.q8 + head * 64 : nullptr, dst8 != nullptr && !q8 ? dst8 : nullptr, live, scaleBf);
            }
            else if (live && (!(kProbe & 16) || prep.pad == 0x5a5a5a5a))
            {
#pragma unroll
                for (int hf = 0; hf < 2; ++hf)
                {
                    if (own & (1 << hf))
                    {
                        pStoreBf16Half(dst16 + 32 * hf, h, hf);
                        if (dst8 != nullptr)
                        {
                            if (kProbe & 32)
                            {
                                depmk::stGlobal128(
                                    dst8 + 32 * hf, h[16 * hf], h[16 * hf + 1], h[16 * hf + 2], h[16 * hf + 3]);
                                depmk::stGlobal128(dst8 + 32 * hf + 16, h[16 * hf + 4], h[16 * hf + 5], h[16 * hf + 6],
                                    h[16 * hf + 7]);
                            }
                            else if (kPrepX2)
                            {
                                pStoreE4m3HalfX2(dst8 + 32 * hf, h, hf, scaleBf);
                            }
                            else
                            {
                                pStoreE4m3Half(dst8 + 32 * hf, h, hf, scaleBf);
                            }
                        }
                    }
                }
            }
        }
#else
#pragma unroll
        for (int c = 0; c < kNt; c += 16)
        {
            u32 r[16];
            tmemLd16(tmem + (u32(q * 32) << 16) + c, r);
            tmemWaitLd();
            int const col = n0 + c;
            if (live && col < n)
            {
                unsigned short* p = y + static_cast<long long>(row) * ldy + col;
                stGlobal128(p, packBf16(r[0], r[1]), packBf16(r[2], r[3]), packBf16(r[4], r[5]), packBf16(r[6], r[7]));
                if (col + 8 < n)
                {
                    stGlobal128(p + 8, packBf16(r[8], r[9]), packBf16(r[10], r[11]), packBf16(r[12], r[13]),
                        packBf16(r[14], r[15]));
                }
            }
        }
#endif
        if (stamp != nullptr && warp == 2 && lane == 0)
        {
            stamp[7] = globalTimer();
        }
        if (stamp != nullptr && warp == kEpiWarps + 1 && lane == 0)
        {
            stamp[13] = globalTimer(); // the last epilogue warp's stores issued
        }
        if (stamp != nullptr && lane == 0)
        {
            atomicMax(reinterpret_cast<unsigned long long*>(stamp + 14), globalTimer()); // the latest epilogue warp
        }
    }
    tcFenceBefore();
    __syncthreads();
    clusterSync();
    if (stamp != nullptr && threadIdx.x == 0)
    {
        stamp[12] = globalTimer();
    }
    if (warp == 1)
    {
        tcFenceAfter();
        tmemDeallocPair(tmem, kTmemCols2e);
    }
}
