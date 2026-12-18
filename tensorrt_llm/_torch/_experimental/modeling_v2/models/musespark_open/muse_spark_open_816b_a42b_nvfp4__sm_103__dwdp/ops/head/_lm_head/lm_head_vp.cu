// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Muse Spark Open dep8 target, fast path vocab_parallel_head: the vocab-parallel LM head under attention DP,
// communication kernels (gather, pull and push exchange). Built by library.py with torch.utils.cpp_extension.
//
// Each of the tp ranks keeps vocab rows [me*Vs, (me+1)*Vs) of the LM-head weight. One round (one "epoch" e):
//   gather  : every rank copies its `rows` (<= S) hidden rows into slot `me` of every rank's X region
//             (symmetric MNNVL memory, [tp][S][H] bf16), then signals per (source, chunk) flags; the kernel ends when
//             every source's chunks have arrived here.
//   GEMM    : (caller, torch) Y = X[tp*S, H] @ W_shard^T -> Y region of this rank ([tp*S][Vs] bf16).
//   exchange, one of
//     push  : CTA (c, j) pushes chunk c of Y row-block j (the rows of rank j) into Z[me] of rank j ([tp][S][Vs] bf16,
//             posted NVLink stores) and flags it; then it waits for chunk c of source j in its own Z (own block: read
//             from the local Y) and writes this rank's full-vocab rows (columns [j*Vs, (j+1)*Vs)).
//     pull  : signals "Y ready" to every rank, waits for every source's "Y ready", then reads rows
//             [me*S, me*S + rows) of every source's Y over NVLink (remote loads) and writes the full-vocab rows.
//   Output: fp32 through a 65536-entry table (the production soft-cap epilogue evaluated on every bf16 value, so the
//   output is the production function by construction) or raw bf16.
//
// Synchronisation (per rank segment; all words zeroed at allocation):
//   E_a  epoch written by gather (end), read by the exchange;  E_c  epoch written by the exchange (end), read by
//   gather. A kernel only reads the epoch word the *other* kernel writes, so all CTAs of a launch agree on e without
//   atomics (stream order: gather(e) -> GEMM(e) -> exchange(e) -> gather(e+1)). gflag[src][chunk] = e : written by
//   `src` into this rank after its gather chunk rows. zflag[src][chunk] = e : (push) written by `src` into this rank
//   after its pushed Z chunk. rflag[src]        = e : (pull) written by `src` into this rank once its Y(e) is complete
//   (its GEMM finished). Every flag store is preceded by bar.sync + fence.acq_rel.sys; every remote-data read follows
//   an ld.acquire.sys of the flag + bar.sync (the production NVLinkOneSided combine / dep8_a2a_protocol pattern).
// Reuse safety (rank r, epoch e):
//   X: r writes peer d's X slot in gather(e) only after r's exchange(e-1) completed, which waited for d's data of
//      epoch e-1 (push: d's zflag, pull: d's rflag), which d sends after its GEMM(e-1) finished reading X.
//   Y: (push) local only: GEMM(e) runs after r's push(e-1) (stream order). (pull) r's GEMM(e) overwrites Y only after
//      r's gather(e) saw every peer's gflag(e), which each peer sends after its pull(e-1) completed.
//   Z: (push) d pushes into r's Z in push(e) only after d's gather(e) saw r's gflag(e), which r sends after its
//      push(e-1) (which read Z) completed.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

#define DI __device__ __forceinline__

namespace
{
constexpr int kAbi = 2;
constexpr int64_t kOffEA = 0;
constexpr int64_t kOffEC = 128;
constexpr int kMaxTp = 64;
constexpr int kMaxChunks = 32;
constexpr int kMaxRowsPerChunk = 64;
constexpr int64_t kOffGFlag = 4096;                                   // [kMaxTp][kMaxChunks] u32
constexpr int64_t kOffRFlag = kOffGFlag + kMaxTp * kMaxChunks * 4;    // [kMaxTp] u32, 128 B apart
constexpr int64_t kOffZFlag = kOffRFlag + kMaxTp * 128;               // [kMaxTp][kMaxChunks] u32
constexpr int64_t kHeaderBytes = kOffZFlag + kMaxTp * kMaxChunks * 4; // 28672

DI uint32_t ld_acquire_sys_u32(uint32_t const* p)
{
    uint32_t v;
    asm volatile("ld.acquire.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

DI void st_relaxed_sys_u32(uint32_t* p, uint32_t v)
{
    asm volatile("st.relaxed.sys.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

DI void fence_acqrel_sys()
{
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

DI void timeout_trap(char const* what, int me, int peer, int idx)
{
    printf("[dep8 lm_head vp] %s: rank %d timed out waiting for rank %d (%d)\n", what, me, peer, idx);
    asm volatile("trap;");
}

DI void wait_flag(uint32_t const* f, uint32_t e, int64_t timeout, char const* what, int me, int peer, int idx)
{
    long long const t0 = clock64();
    while ((int32_t) (ld_acquire_sys_u32(f) - e) < 0)
    {
        if (timeout > 0 && clock64() - t0 > timeout)
            timeout_trap(what, me, peer, idx);
    }
}

// 8 bf16 -> 8 fp32 through the epilogue table (out_mode 0) or 8 bf16 (out_mode 1), stored at `dst` (16/32 B aligned)
DI void emit8(uint4 raw, void* dst, float const* lut, int out_mode)
{
    if (out_mode == 0)
    {
        uint32_t const q[4] = {raw.x, raw.y, raw.z, raw.w};
        float f[8];
#pragma unroll
        for (int h = 0; h < 4; ++h)
        {
            f[2 * h] = __ldg(lut + (q[h] & 0xffffu));
            f[2 * h + 1] = __ldg(lut + (q[h] >> 16));
        }
        float4* o = reinterpret_cast<float4*>(dst);
        o[0] = make_float4(f[0], f[1], f[2], f[3]);
        o[1] = make_float4(f[4], f[5], f[6], f[7]);
    }
    else
    {
        *reinterpret_cast<uint4*>(dst) = raw;
    }
}
} // namespace

extern "C"
{

    struct Dep8LmvpGatherArgs
    {
        void const* hidden;  // [*, H] bf16 (row stride hidden_ld elements)
        int64_t hidden_ld;   // elements
        int const* seq_lens; // mode 1
        int64_t const* idx;  // mode 2
        int64_t row_off;     // first row (mode 0) / first sequence (modes 1, 2) of this call
        int mode;            // 0: row_off + i ; 1: inclusive_prefix(seq_lens)[row_off + i] - 1 ; 2: idx[row_off + i]
        int rows;            // rows this rank contributes (0 <= rows <= S)
        int S;               // slot stride in rows (same on every rank)
        int H;               // hidden size (elements, multiple of 8)
        void* ws0;           // segment of rank 0
        int64_t ws_stride;   // bytes between rank segments
        int64_t x_off;       // byte offset of X in a segment
        int tp, me, nchunk;
        int pad;
        int64_t timeout; // clock64 cycles, 0 = none
    };

    struct Dep8LmvpPullArgs
    {
        void* ws0;
        int64_t ws_stride;
        int64_t y_off;  // byte offset of Y in a segment
        void* out;      // [rows, tp*Vs] fp32 (out_mode 0) or bf16 (out_mode 1)
        int64_t out_ld; // elements
        float const* lut;
        int S, Vs, tp, me, rows, out_mode, sig_fence, ctas_per_src;
        int64_t timeout;
    };

    struct Dep8LmvpPushArgs
    {
        void* ws0;
        int64_t ws_stride;
        int64_t y_off;  // byte offset of Y ([tp*S][Vs] bf16) in a segment
        int64_t z_off;  // byte offset of Z ([tp][S][Vs] bf16) in a segment
        void* out;      // [rows, tp*Vs] fp32 (out_mode 0) or bf16 (out_mode 1)
        int64_t out_ld; // elements
        float const* lut;
        int S, Vs, tp, me, rows, out_mode, nchunk, pad;
        int64_t timeout;
    };
}

__global__ void __launch_bounds__(256) lmvp_gather_kernel(const Dep8LmvpGatherArgs a)
{
    __shared__ int64_t s_row[kMaxRowsPerChunk];
    __shared__ uint32_t s_e;
    int const c = blockIdx.x, d = blockIdx.y, tid = threadIdx.x;
    uint8_t* const my = static_cast<uint8_t*>(a.ws0) + (int64_t) a.me * a.ws_stride;
    uint8_t* const dst_seg = static_cast<uint8_t*>(a.ws0) + (int64_t) d * a.ws_stride;
    int const rpc = (a.S + a.nchunk - 1) / a.nchunk;
    int const r0 = c * rpc;
    int const r1 = min(a.rows, r0 + rpc);
    if (tid == 0)
        s_e = *reinterpret_cast<uint32_t const volatile*>(my + kOffEC) + 1u;
    if (tid < r1 - r0)
    {
        int64_t const j = a.row_off + r0 + tid;
        int64_t src;
        if (a.mode == 0)
            src = j;
        else if (a.mode == 1)
        {
            int64_t acc = 0;
            for (int64_t t = 0; t <= j; ++t)
                acc += a.seq_lens[t];
            src = acc - 1;
        }
        else
            src = a.idx[j];
        s_row[tid] = src;
    }
    __syncthreads();
    uint32_t const e = s_e;
    int const nvec = a.H / 8;
    for (int r = r0; r < r1; ++r)
    {
        uint4 const* src
            = reinterpret_cast<uint4 const*>(static_cast<__nv_bfloat16 const*>(a.hidden) + s_row[r - r0] * a.hidden_ld);
        uint4* dst = reinterpret_cast<uint4*>(dst_seg + a.x_off + ((int64_t) a.me * a.S + r) * (int64_t) a.H * 2);
        for (int v = tid; v < nvec; v += blockDim.x)
            dst[v] = src[v];
    }
    __syncthreads();
    if (tid == 0)
    {
        fence_acqrel_sys();
        st_relaxed_sys_u32(reinterpret_cast<uint32_t*>(dst_seg + kOffGFlag) + a.me * kMaxChunks + c, e);
        // the mirror flag: source d's chunk c has arrived here
        wait_flag(
            reinterpret_cast<uint32_t const*>(my + kOffGFlag) + d * kMaxChunks + c, e, a.timeout, "gather", a.me, d, c);
        *reinterpret_cast<uint32_t volatile*>(my + kOffEA) = e;
    }
}

__global__ void __launch_bounds__(256) lmvp_pull_kernel(const Dep8LmvpPullArgs a)
{
    __shared__ uint32_t s_e;
    int const s = blockIdx.y, tid = threadIdx.x;
    uint8_t* const my = static_cast<uint8_t*>(a.ws0) + (int64_t) a.me * a.ws_stride;
    if (tid < 32)
    {
        uint32_t const e = *reinterpret_cast<uint32_t const volatile*>(my + kOffEA);
        if (blockIdx.x == 0 && s == 0)
        {
            if (a.sig_fence)
                fence_acqrel_sys();
            for (int r = tid; r < a.tp; r += 32)
                st_relaxed_sys_u32(reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(a.ws0) + (int64_t) r * a.ws_stride
                                       + kOffRFlag + 128 * a.me),
                    e);
        }
        if (tid == 0)
        {
            wait_flag(reinterpret_cast<uint32_t const*>(my + kOffRFlag + 128 * s), e, a.timeout, "pull", a.me, s, 0);
            s_e = e;
        }
    }
    __syncthreads();
    int const nvec = a.Vs / 8;
    int64_t const total = (int64_t) a.rows * nvec;
    uint8_t const* const ysrc
        = static_cast<uint8_t const*>(a.ws0) + (int64_t) s * a.ws_stride + a.y_off + (int64_t) a.me * a.S * a.Vs * 2;
    int64_t const step = (int64_t) a.ctas_per_src * blockDim.x;
    constexpr int U = 4;
    for (int64_t base = (int64_t) blockIdx.x * blockDim.x + tid; base < total; base += step * U)
    {
        uint4 raw[U];
        int64_t w[U];
#pragma unroll
        for (int u = 0; u < U; ++u)
        {
            w[u] = base + u * step;
            if (w[u] < total)
            {
                int64_t const i = w[u] / nvec, v = w[u] - i * nvec;
                raw[u] = *reinterpret_cast<uint4 const*>(ysrc + (i * a.Vs + v * 8) * 2);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u)
        {
            if (w[u] >= total)
                continue;
            int64_t const i = w[u] / nvec, v = w[u] - i * nvec;
            int64_t const col = (int64_t) s * a.Vs + v * 8;
            if (a.out_mode == 0)
                emit8(raw[u], static_cast<float*>(a.out) + i * a.out_ld + col, a.lut, 0);
            else
                emit8(raw[u], static_cast<__nv_bfloat16*>(a.out) + i * a.out_ld + col, a.lut, 1);
        }
    }
    if (tid == 0)
        *reinterpret_cast<uint32_t volatile*>(my + kOffEC) = s_e;
}

// grid (nchunk, tp), 512 threads. Requires all CTAs co-resident (nchunk * tp <= #SMs, checked by the caller): a CTA
// waits for its incoming chunk only after it has pushed its outgoing chunk.
__global__ void __launch_bounds__(512) lmvp_push_kernel(const Dep8LmvpPushArgs a)
{
    __shared__ uint32_t s_e;
    int const c = blockIdx.x, j = blockIdx.y, tid = threadIdx.x;
    uint8_t* const ws0 = static_cast<uint8_t*>(a.ws0);
    uint8_t* const my = ws0 + (int64_t) a.me * a.ws_stride;
    if (tid == 0)
        s_e = *reinterpret_cast<uint32_t const volatile*>(my + kOffEA);
    __syncthreads();
    uint32_t const e = s_e;
    int const nvr = a.Vs / 8;                     // uint4 per row
    int64_t const blk = (int64_t) a.S * a.Vs * 2; // bytes of one [S][Vs] block
    int64_t const nvec = (int64_t) a.S * nvr;
    int64_t const per = (nvec + a.nchunk - 1) / a.nchunk;
    int64_t const v0 = (int64_t) c * per;
    int64_t const v1 = min(nvec, v0 + per);
    constexpr int U = 4;
    // 1. push: chunk c of my Y rows of rank j -> Z[me] of rank j
    if (j != a.me)
    {
        uint4 const* src = reinterpret_cast<uint4 const*>(my + a.y_off + (int64_t) j * blk);
        uint4* dst = reinterpret_cast<uint4*>(ws0 + (int64_t) j * a.ws_stride + a.z_off + (int64_t) a.me * blk);
        int64_t const step = blockDim.x;
        for (int64_t base = v0 + tid; base < v1; base += step * U)
        {
            uint4 raw[U];
#pragma unroll
            for (int u = 0; u < U; ++u)
                if (base + u * step < v1)
                    raw[u] = src[base + u * step];
#pragma unroll
            for (int u = 0; u < U; ++u)
                if (base + u * step < v1)
                    dst[base + u * step] = raw[u];
        }
        __syncthreads();
        if (tid == 0)
        {
            fence_acqrel_sys();
            st_relaxed_sys_u32(
                reinterpret_cast<uint32_t*>(ws0 + (int64_t) j * a.ws_stride + kOffZFlag) + a.me * kMaxChunks + c, e);
        }
    }
    // 2. receive: chunk c of source j (columns [j*Vs, (j+1)*Vs)) -> my output rows
    uint4 const* zsrc;
    if (j == a.me)
        zsrc = reinterpret_cast<uint4 const*>(my + a.y_off + (int64_t) a.me * blk);
    else
    {
        if (tid == 0)
            wait_flag(reinterpret_cast<uint32_t const*>(my + kOffZFlag) + j * kMaxChunks + c, e, a.timeout, "push",
                a.me, j, c);
        __syncthreads();
        zsrc = reinterpret_cast<uint4 const*>(my + a.z_off + (int64_t) j * blk);
    }
    int64_t const vlim = min(v1, (int64_t) a.rows * nvr);
    int64_t const step = blockDim.x;
    for (int64_t base = v0 + tid; base < vlim; base += step * U)
    {
        uint4 raw[U];
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (base + u * step < vlim)
                raw[u] = __ldcg(zsrc + base + u * step);
#pragma unroll
        for (int u = 0; u < U; ++u)
        {
            int64_t const w = base + u * step;
            if (w >= vlim)
                continue;
            int64_t const i = w / nvr, v = w - i * nvr;
            int64_t const col = (int64_t) j * a.Vs + v * 8;
            if (a.out_mode == 0)
                emit8(raw[u], static_cast<float*>(a.out) + i * a.out_ld + col, a.lut, 0);
            else
                emit8(raw[u], static_cast<__nv_bfloat16*>(a.out) + i * a.out_ld + col, a.lut, 1);
        }
    }
    if (tid == 0)
        *reinterpret_cast<uint32_t volatile*>(my + kOffEC) = e;
}

extern "C"
{

    int dep8_lmvp_abi()
    {
        return kAbi;
    }

    // out[0] = sizeof(GatherArgs), out[1] = sizeof(PullArgs), out[2] = header bytes, out[3] = max tp,
    // out[4] = max chunks, out[5] = max rows per chunk, out[6] = sizeof(PushArgs)
    int dep8_lmvp_layout(int64_t* out, int n)
    {
        int64_t const v[7] = {(int64_t) sizeof(Dep8LmvpGatherArgs), (int64_t) sizeof(Dep8LmvpPullArgs), kHeaderBytes,
            kMaxTp, kMaxChunks, kMaxRowsPerChunk, (int64_t) sizeof(Dep8LmvpPushArgs)};
        for (int i = 0; i < n && i < 7; ++i)
            out[i] = v[i];
        return 0;
    }

    int dep8_lmvp_gather(Dep8LmvpGatherArgs const* a, void* stream)
    {
        if (a->tp > kMaxTp || a->nchunk > kMaxChunks || a->nchunk < 1 || a->H % 8
            || (a->S + a->nchunk - 1) / a->nchunk > kMaxRowsPerChunk || a->rows > a->S || a->rows < 0)
            return -1;
        lmvp_gather_kernel<<<dim3(a->nchunk, a->tp), 256, 0, static_cast<cudaStream_t>(stream)>>>(*a);
        return (int) cudaGetLastError();
    }

    int dep8_lmvp_pull(Dep8LmvpPullArgs const* a, void* stream)
    {
        if (a->tp > kMaxTp || a->Vs % 8 || a->rows > a->S || a->rows < 0 || a->ctas_per_src < 1)
            return -1;
        lmvp_pull_kernel<<<dim3(a->ctas_per_src, a->tp), 256, 0, static_cast<cudaStream_t>(stream)>>>(*a);
        return (int) cudaGetLastError();
    }

    int dep8_lmvp_push(Dep8LmvpPushArgs const* a, void* stream)
    {
        if (a->tp > kMaxTp || a->Vs % 8 || a->rows > a->S || a->rows < 0 || a->nchunk < 1 || a->nchunk > kMaxChunks)
            return -1;
        lmvp_push_kernel<<<dim3(a->nchunk, a->tp), 512, 0, static_cast<cudaStream_t>(stream)>>>(*a);
        return (int) cudaGetLastError();
    }
}
