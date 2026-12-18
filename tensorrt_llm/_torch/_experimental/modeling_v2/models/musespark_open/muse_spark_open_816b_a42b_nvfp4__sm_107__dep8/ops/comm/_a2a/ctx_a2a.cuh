// ctx_a2a.cuh -- "dep8 ctx a2a": NVLinkOneSided MoE combine for large (prefill) rounds.
//
// Drop-in for the fence-based NVLinkOneSided combine of the installed TRT-LLM when runtime_max_tokens_per_rank is large
// (prefill / mixed rounds; DEP8 ctx step = 8,000 tokens per rank, bf16 rows of 4,096, top-8, EP8):
//   moeA2APrepareCombineKernel (payload already in the workspace: only flag_val += 1)
//   + moeA2ACombineKernel<bf16, 8, false, false>          -> ctx_prepare_combine_kernel + ctx_combine_kernel
// The new kernels read and write exactly the workspace words the stock ones use (flag_val, combine completion flags,
// topk_target_ranks / topk_send_indices, the combine region) with the same values and the same synchronisation
// instructions (st.relaxed.sys signal by CTA 0, ld.relaxed.sys polls, fence.acquire.sys), so rounds combined by these
// kernels interleave freely with rounds combined by the stock kernels or by the dep8 a2a v2 kernels.
// What changes is only the work distribution:
//
//   stock combine : one CTA per token (8,000 CTAs of 512 threads at 96 registers -> 1 CTA per SM); every CTA
//                   repeats GDS, the readiness poll + fence.acquire.sys, the routing loads, then ONE round of <= 8
//                   remote 16-B loads per thread (~43 KB per SM in flight), then drains before the next CTA can start.
//   ctx_combine   : persistent grid (resident CTAs only: 2 per SM at 256 threads, <= 128 registers), one readiness
//                   barrier per CTA, then a loop over tokens with all <= 8 x 2 remote 16-B loads per thread in flight
//                   (ld.global.cg) and the next token's routing prefetched.
// Per output element the reduction is the stock tree in fp32 (vectorized_combine_impl<16, 8, bf16, bf16>: dropped k
// contribute +0.0f; (0+1),(2+3),(4+5),(6+7) -> (01+23),(45+67) -> sum), RNE to bf16 -> bitwise identical output.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

namespace dep8ctx
{
#define CTX_DI __device__ __forceinline__

constexpr int kTopK = 8;
constexpr int kMaxEp = 64;

CTX_DI uint64_t gtime()
{
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

CTX_DI uint32_t ld_relaxed_sys_u32(uint32_t const* p)
{
    uint32_t v;
    asm volatile("ld.relaxed.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

CTX_DI void st_relaxed_sys_u32(uint32_t* p, uint32_t v)
{
    asm volatile("st.relaxed.sys.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// 16-B load of peer (or local) workspace data. LMODE 0: plain ld.global (what the stock kernel's vec_t::load
// compiles to); 1: ld.global.cg (L2 only; the shipped configuration); 2: ld.global.L1::no_allocate.
template <int LMODE>
CTX_DI uint4 ld16(void const* p)
{
    uint4 v;
    if constexpr (LMODE == 1)
    {
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    }
    else if constexpr (LMODE == 2)
    {
        asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p));
    }
    else
    {
        v = *reinterpret_cast<uint4 const*>(p);
    }
    return v;
}

// Stock combine reduction for TOP_K == 8 (vectorized_combine_impl<16, 8, bf16, bf16> of the stock kernel): widen each
// bf16x8 to fp32 (a dropped k is +0.0f), tree (0+1,2+3,4+5,6+7) -> (01+23, 45+67) -> (0123+4567), RNE to bf16 (the
// vec_t cast_store), one 16-B store.
CTX_DI void reduce_store_bf16x8(uint4 const (&raw)[kTopK], __nv_bfloat16* dst)
{
    float acc[kTopK][8];
#pragma unroll
    for (int k = 0; k < kTopK; ++k)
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
        op[j] = __floats2bfloat162_rn(acc[0][2 * j], acc[0][2 * j + 1]);
    *reinterpret_cast<uint4*>(dst) = o;
}

CTX_DI uint32_t round_parity(uint32_t flag_val)
{
    return ((flag_val - 1U) >> 1U) & 1U;
}

CTX_DI void timeout_trap(char const* what, int me, int peer)
{
    printf("[dep8 ctx a2a] %s: rank %d timed out waiting for rank %d\n", what, me, peer);
    asm volatile("trap;");
}

struct CtxCombineArgs
{
    uint8_t* ws0;       // workspace row of rank 0; rank r row = ws0 + r * ws_stride (MNNVL symmetric mapping)
    int64_t ws_stride;  // bytes
    int64_t comb_off;   // combine region offset in every rank's row ([ep][rmax][hidden] bf16, payload in workspace)
    int64_t off_flag_val, off_combine_flags, off_topk_target, off_topk_send;
    __nv_bfloat16* out; // [L, hidden]
    int ep, me, L, rmax, hidden;
    int64_t timeout;    // clock64 cycles, then trap
    uint64_t* stamps;   // lab only: 4 x u64 per CTA (start, GDS, barrier done, data done) or nullptr
};

// moeA2APrepareCombineKernel with prepare_num_tokens == 0 (payload already in the workspace): flag_val += 1.
__global__ void ctx_prepare_combine_kernel(uint32_t* flag_val)
{
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    if (blockIdx.x == 0 && threadIdx.x == 0)
        *flag_val = *flag_val + 1;
}

// __launch_bounds__(256, 2): at most 128 registers, so two 256-thread CTAs fit per SM. Without the bound ptxas
// picked 119 registers in one build of this kernel and 171 (-> 1 CTA/SM) in another; 2 CTAs/SM keep twice the
// remote loads in flight at the ctx shape.
template <int TPB, int VPT, int LMODE>
__global__ void __launch_bounds__(TPB, TPB == 256 ? 2 : 1) ctx_combine_kernel(const CtxCombineArgs a)
{
    uint8_t* const my_ws = a.ws0 + (int64_t) a.me * a.ws_stride;
    uint64_t* const st = a.stamps ? a.stamps + (int64_t) blockIdx.x * 4 : nullptr;
    if (st && threadIdx.x == 0)
        st[0] = gtime();
    cudaGridDependencySynchronize();
    if (st && threadIdx.x == 0)
        st[1] = gtime();

    // Readiness barrier: the moeA2ACombineKernel protocol (CTA 0 signals every peer with the round's flag value; every
    // CTA's first warp waits for every peer's signal, then fence.acquire.sys), once per CTA instead of once per token.
    if (threadIdx.x < 32)
    {
        int const lane = threadIdx.x;
        uint32_t const expected = *reinterpret_cast<uint32_t const*>(my_ws + a.off_flag_val);
        if (blockIdx.x == 0)
        {
#pragma unroll 1
            for (int p = lane; p < a.ep; p += 32)
                st_relaxed_sys_u32(
                    reinterpret_cast<uint32_t*>(a.ws0 + (int64_t) p * a.ws_stride + a.off_combine_flags) + a.me,
                    expected);
        }
#pragma unroll 1
        for (int p = lane; p < a.ep; p += 32)
        {
            uint32_t const* f = reinterpret_cast<uint32_t const*>(my_ws + a.off_combine_flags) + p;
            bool ok = false;
            long long const s = clock64();
            do
            {
                ok = ld_relaxed_sys_u32(f) == expected;
            } while (!ok && (clock64() - s) <= a.timeout);
            if (!ok)
            {
                timeout_trap("combine", a.me, p);
                return;
            }
        }
        asm volatile("fence.acquire.sys;" ::: "memory");
    }
    __syncthreads();
    if (st && threadIdx.x == 0)
        st[2] = gtime();
    if (a.L == 0)
        return;

    int const nvec = a.hidden >> 3; // 16-B vectors per row
    constexpr int kVecPerItem = TPB * VPT;
    int const parts = (nvec + kVecPerItem - 1) / kVecPerItem;
    int64_t const items = (int64_t) a.L * parts;
    int64_t const row_bytes = (int64_t) a.hidden * 2;
    int const* const tt = reinterpret_cast<int const*>(my_ws + a.off_topk_target);
    int const* const ts = reinterpret_cast<int const*>(my_ws + a.off_topk_send);
    uint8_t const* const comb0 = a.ws0 + a.comb_off;
    int64_t const my_row0 = (int64_t) a.me * a.rmax;

    int64_t item = blockIdx.x;
    int nr[kTopK], nj[kTopK];
    if (item < items)
    {
        int const t = (int) (item / parts);
#pragma unroll
        for (int k = 0; k < kTopK; ++k)
        {
            nr[k] = tt[t * kTopK + k];
            nj[k] = ts[t * kTopK + k];
        }
    }
    for (; item < items; item += gridDim.x)
    {
        int const t = (int) (item / parts);
        int const part = (int) (item - (int64_t) t * parts);
        uint8_t const* src[kTopK];
#pragma unroll
        for (int k = 0; k < kTopK; ++k)
            src[k] = nj[k] < 0 ? nullptr : comb0 + (int64_t) nr[k] * a.ws_stride + (my_row0 + nj[k]) * row_bytes;
        int const v0 = part * kVecPerItem + (int) threadIdx.x;
        uint4 raw[VPT][kTopK];
#pragma unroll
        for (int u = 0; u < VPT; ++u)
        {
            int const v = v0 + u * TPB;
#pragma unroll
            for (int k = 0; k < kTopK; ++k)
                raw[u][k] = (src[k] != nullptr && v < nvec) ? ld16<LMODE>(src[k] + (int64_t) v * 16)
                                                            : make_uint4(0u, 0u, 0u, 0u);
        }
        int64_t const nxt = item + gridDim.x;
        if (nxt < items)
        {
            int const tn = (int) (nxt / parts);
#pragma unroll
            for (int k = 0; k < kTopK; ++k)
            {
                nr[k] = tt[tn * kTopK + k];
                nj[k] = ts[tn * kTopK + k];
            }
        }
        __nv_bfloat16* const orow = a.out + (int64_t) t * a.hidden;
#pragma unroll
        for (int u = 0; u < VPT; ++u)
        {
            int const v = v0 + u * TPB;
            if (v < nvec)
                reduce_store_bf16x8(raw[u], orow + (int64_t) v * 8);
        }
    }
    if (st)
    {
        __syncthreads();
        if (threadIdx.x == 0)
            st[3] = gtime();
    }
    cudaTriggerProgrammaticLaunchCompletion();
}

// ------------------------------------------------------------------------------------------------------------------
// host launchers (PDL attribute like launchWithPdlWhenEnabled; pdl = TRTLLM_ENABLE_PDL decision of the caller)
// ------------------------------------------------------------------------------------------------------------------
template <typename... KArgs, typename... Args>
static cudaError_t ctx_launch(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t s, int pdl, Args... args)
{
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = g;
    cfg.blockDim = b;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, k, static_cast<KArgs>(args)...);
}

static int ctx_num_sms()
{
    static int n = 0;
    if (n == 0)
    {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    }
    return n;
}

// Grid = min(work units, resident CTAs (capped at ctas_per_sm_cap per SM if > 0)) x grid_mult.
template <typename K>
static int ctx_grid(K kernel, int tpb, int64_t units, int ctas_per_sm_cap, int grid_mult)
{
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, tpb, 0);
    if (occ < 1)
        occ = 1;
    if (ctas_per_sm_cap > 0 && occ > ctas_per_sm_cap)
        occ = ctas_per_sm_cap;
    int64_t g = (int64_t) ctx_num_sms() * occ * (grid_mult > 0 ? grid_mult : 1);
    if (units < g)
        g = units;
    return (int) (g > 0 ? g : 1);
}

// Prepare-combine + ctx_combine_kernel<TPB, VPT, LMODE>. Returns 0, a cudaError_t, or -1 outside the supported set.
template <int TPB, int VPT, int LMODE>
static int ctx_combine_launch_cfg(
    CtxCombineArgs const& a, int ctas_per_sm_cap, int grid_mult, int pdl, cudaStream_t s, int* grid_out)
{
    if (a.hidden <= 0 || (a.hidden & 7) != 0 || a.ep <= 0 || a.ep > kMaxEp || a.L < 0 || (a.L > 0 && !a.out))
        return -1;
    cudaError_t e = ctx_launch(ctx_prepare_combine_kernel, dim3(1), dim3(32), 0, s, pdl,
        reinterpret_cast<uint32_t*>(a.ws0 + (int64_t) a.me * a.ws_stride + a.off_flag_val));
    if (e != cudaSuccess)
        return (int) e;
    auto k = ctx_combine_kernel<TPB, VPT, LMODE>;
    int const nvec = a.hidden >> 3;
    int64_t const parts = (nvec + TPB * VPT - 1) / (TPB * VPT);
    int const g = a.L > 0 ? ctx_grid(k, TPB, (int64_t) a.L * parts, ctas_per_sm_cap, grid_mult) : 1;
    if (grid_out)
        *grid_out = g;
    return (int) ctx_launch(k, dim3(g), dim3(TPB), 0, s, pdl, a);
}

// The shipped configuration: 256 threads x 2 vectors (one 8-KB bf16 row per item at hidden 4096), ld.global.cg,
// every resident CTA (2 per SM under __launch_bounds__(256, 2)); the best of the variants tried.
static int ctx_combine_launch(CtxCombineArgs const& a, int pdl, cudaStream_t s, int* grid_out)
{
    return ctx_combine_launch_cfg<256, 2, 1>(a, 0, 1, pdl, s, grid_out);
}

} // namespace dep8ctx
