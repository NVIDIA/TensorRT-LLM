# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode GEMV of the DSpark drafter's row-parallel projections (o_proj, down_proj) in cuBLAS's summation order, with an
optional push of its rows into the drafter's multicast all-reduce.

``y[M, N] = x[M, K] @ W[N, K]^T`` for M <= 8 bf16 rows and K in {1024, 1536}. cuBLAS serves these shapes with
``nvjet_sm103_tst_64x8_64x16_4x1_v_bz_TNT``: no split-K, one fp32 accumulator per output fed by k16 MMA steps in K
order from zero. This kernel issues the same steps (``mma.sync`` m16n8k16 bf16 -> fp32, one accumulator, k ascending),
so every output is cuBLAS's bit for bit. Inside one MMA step the 16 k may be permuted (the same way on both operands):
lane (g, t) takes k 4t..4t+3 of the step as fragment k {2t, 2t+1, 2t+8, 2t+9}, which gives 8-byte fragment loads.

One warp (one CTA) per 16 output columns. Its weight rows are bulk-copied into shared memory before the grid dependency
wait (one copy per row), so they stream while the predecessor runs; the activation follows the wait (cp.async, two
halves). The weight is the bf16 tensor, or its exact MXFP8 form (E4M3 codes and one UE8M0 byte per 32 columns,
rebuilt as ``code * 2^(e - 127)``, which is the bf16 weight bit for bit) at half the bytes.

``push`` (the drafter's fused all-reduce + norm, ``m3_mc_allreduce_b1`` ordered build): the bf16 rows also go straight
into every rank's exchange slot of the all-reduce that follows (multicast address, the call parity of the all-reduce's
CTA ``token * 8 + column slice``, read after the grid wait; -0.0 halves canonicalized as the all-reduce's own push
does), which then runs with ``prepushed = 2``. Dependents are released after the pushes (``release = 0``) or right after
the grid wait (``release = 1``; the all-reduce at ``prepushed = 2`` reads only the parity, the residual and the norm
weight before polling, all final once this grid's own wait returned).

Compiled at run time with ``torch.utils.cpp_extension.load_inline`` (outside CUDA-graph capture) and registered as
``torch.ops.trtllm.minimax_m3_draft_od_seq``.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

_OP_NAME = "minimax_m3_draft_od_seq"
MAX_ROWS = 8  # capacity: fixed: the MMA's token columns (n8)
KS = (1024, 1536)  # capacity: fixed: compiled K (drafter o_proj / down_proj shards at TP8)

_CUDA_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <optional>

namespace
{

__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t smemU32(void const* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint2 lds64(uint32_t a)
{
    uint2 r;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(a));
    return r;
}

__device__ __forceinline__ uint32_t lds32(uint32_t a)
{
    uint32_t r;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a));
    return r;
}

__device__ __forceinline__ uint32_t lds8(uint32_t a)
{
    uint32_t r;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(r) : "r"(a));
    return r;
}

__device__ __forceinline__ void mbarWait(uint32_t bar, uint32_t parity)
{
    asm volatile(
        "{\n\t.reg .pred p;\n\tLAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra LAB_WAIT;\n\t}" ::"r"(bar),
        "r"(parity)
        : "memory");
}

__device__ __forceinline__ int ldVolatileS32(int const* p)
{
    int r;
    asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

// UE8M0 byte -> 2^(e - 127) (e = 0 is 2^-127, a float subnormal).
__device__ __forceinline__ float ue8m0(uint32_t e)
{
    return e ? __uint_as_float(e << 23) : __uint_as_float(0x00400000u);
}

// Two E4M3 codes (low byte -> low half) times a power of two, as bf16x2: the bf16 weight bit for bit (an E4M3 value
// times 2^s is exact in fp32, and its bf16 rounding is the stored weight's).
__device__ __forceinline__ uint32_t deq2(uint32_t two, float s)
{
    uint32_t h2;
    asm("{\n\t.reg .b16 lo;\n\tcvt.u16.u32 lo, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, lo;\n\t}" : "=r"(h2) : "r"(two));
    __half2 h = *reinterpret_cast<__half2*>(&h2);
    float2 f = __half22float2(h);
    __nv_bfloat162 b = __floats2bfloat162_rn(__fmul_rn(f.x, s), __fmul_rn(f.y, s));
    return *reinterpret_cast<uint32_t*>(&b);
}

__device__ __forceinline__ uint32_t canonBf16x2(uint32_t w)
{
    if ((w & 0xFFFFu) == 0x8000u)
        w &= 0xFFFF0000u;
    if ((w >> 16) == 0x8000u)
        w &= 0x0000FFFFu;
    return w;
}

__device__ __forceinline__ uint32_t packBf16(float lo, float hi)
{
    __nv_bfloat162 const b = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t const*>(&b);
}

struct PushArgs
{
    int* wsMc;       // the all-reduce's exchange (multicast mapping), int32 words
    int const* flags; // its per-CTA call counters (parity = flag & 1)
    int rank;
    int world;
    int maxt;
};

// Shared memory: weight rows [16][RSW] (bf16: 2K + 32 bytes; MXFP8 codes: K + 16 bytes), MXFP8 scale rows [16][K/32],
// activation rows [8][2K + 32], NB mbarriers. The strides make the fragment loads conflict-free.
template <int K, bool MX>
struct Smem
{
    static constexpr int RSW = MX ? K + 16 : 2 * K + 32;
    static constexpr int RSX = 2 * K + 32;
    static constexpr int W = 16 * RSW;
    static constexpr int S = MX ? 16 * (K / 32) : 0;
    static constexpr int X = 8 * RSX;
    static constexpr int BYTES_NO_BAR = W + S + X;
};

template <int K, int NB, bool MX, bool PUSH, bool REL_EARLY>
__global__ void __launch_bounds__(32) draftOdSeqKernel(void const* __restrict__ w, uint8_t const* __restrict__ sf,
    __nv_bfloat16 const* x, __nv_bfloat16* __restrict__ y, int m, int n, PushArgs pa)
{
    using L = Smem<K, MX>;
    constexpr int KB = K / NB;                // k per block
    constexpr int WB = MX ? KB : 2 * KB;      // weight bytes per row per block
    constexpr int SPB = KB / 16;              // MMA steps per block
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* ws = smem;
    uint8_t* ss = smem + L::W;
    uint8_t* xs = smem + L::W + L::S;
    uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BYTES_NO_BAR);
    int const lane = threadIdx.x;
    int const g = lane >> 2;
    int const t = lane & 3;
    int const row0 = blockIdx.x * 16;

    if (lane == 0)
    {
        for (int j = 0; j < NB; ++j)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smemU32(bars + j)));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int j = 0; j < NB; ++j)
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smemU32(bars + j)),
                "r"(j == 0 ? 16 * NB * WB + (MX ? 16 * (K / 32) : 0) : 0)
                : "memory");
    }
    __syncwarp();
    // The weight rows (constant): one bulk copy per row before the grid dependency wait, all on barrier 0 (the other
    // barriers complete at once). Whole rows: small copies throttle the copy engine (16 x NB copies per CTA).
    if (lane < 16)
    {
        uint8_t const* src = static_cast<uint8_t const*>(w) + size_t(row0 + lane) * (MX ? K : 2 * K);
        asm volatile(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                smemU32(ws + lane * L::RSW)),
            "l"(src), "r"(NB * WB), "r"(smemU32(bars))
            : "memory");
        if constexpr (MX)
            asm volatile(
                "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                    smemU32(ss + lane * (K / 32))),
                "l"(sf + size_t(row0 + lane) * (K / 32)), "r"(K / 32), "r"(smemU32(bars))
                : "memory");
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if constexpr (!PUSH || REL_EARLY)
        asm volatile("griddepcontrol.launch_dependents;");
#endif
    // The all-reduce parities of this lane's two tokens (column slice row0 / (n / 8)), read after the wait.
    int par0 = 0, par1 = 0;
    if constexpr (PUSH)
    {
        int const slice = row0 / (n / 8);
        if (2 * t < m)
            par0 = ldVolatileS32(pa.flags + (2 * t) * 8 + slice) & 1;
        if (2 * t + 1 < m)
            par1 = ldVolatileS32(pa.flags + (2 * t + 1) * 8 + slice) & 1;
    }
    // The activation (rows >= m zero-filled): two cp.async groups, the first and second half of K.
    {
        constexpr int CPR = 2 * K / 16; // 16-byte chunks per row
#pragma unroll
        for (int h = 0; h < 2; ++h)
        {
#pragma unroll
            for (int i = 0; i < 8 * (CPR / 2) / 32; ++i)
            {
                int const q = i * 32 + lane;
                int const r = q / (CPR / 2);
                int const c = h * (CPR / 2) + q % (CPR / 2);
                int const bytes = r < m ? 16 : 0;
                uint8_t const* src = reinterpret_cast<uint8_t const*>(x + size_t(r < m ? r : 0) * K) + c * 16;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smemU32(xs + r * L::RSX + c * 16)),
                    "l"(src), "r"(bytes)
                    : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
    }
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t const xa = smemU32(xs + g * L::RSX + 8 * t);
    uint32_t const wa0 = smemU32(ws + g * L::RSW + (MX ? 4 : 8) * t);
    uint32_t const wa1 = wa0 + 8 * L::RSW;
    uint32_t const sa0 = smemU32(ss + g * (K / 32));
    uint32_t const sa1 = sa0 + 8 * (K / 32);
#pragma unroll
    for (int j = 0; j < NB; ++j)
    {
        if (j == 0)
        {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncwarp();
        }
        if (j == NB / 2)
        {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
        }
        mbarWait(smemU32(bars + j), 0);
#pragma unroll
        for (int s = j * SPB; s < (j + 1) * SPB; ++s)
        {
            uint2 const b = lds64(xa + 32 * s);
            uint32_t a0, a1, a2, a3;
            if constexpr (MX)
            {
                uint32_t const q0 = lds32(wa0 + 16 * s);
                uint32_t const q1 = lds32(wa1 + 16 * s);
                float const s0 = ue8m0(lds8(sa0 + s / 2));
                float const s1 = ue8m0(lds8(sa1 + s / 2));
                a0 = deq2(q0 & 0xFFFFu, s0);
                a2 = deq2(q0 >> 16, s0);
                a1 = deq2(q1 & 0xFFFFu, s1);
                a3 = deq2(q1 >> 16, s1);
            }
            else
            {
                uint2 const a02 = lds64(wa0 + 32 * s);
                uint2 const a13 = lds64(wa1 + 32 * s);
                a0 = a02.x;
                a2 = a02.y;
                a1 = a13.x;
                a3 = a13.y;
            }
            mma16816(acc, a0, a1, a2, a3, b.x, b.y);
        }
    }
    // acc: column row0 + g (c0: token 2t, c1: token 2t + 1) and row0 + g + 8 (c2, c3).
    int const t0 = 2 * t;
    int const t1 = 2 * t + 1;
    if (t0 < m)
    {
        y[size_t(t0) * n + row0 + g] = __float2bfloat16_rn(acc[0]);
        y[size_t(t0) * n + row0 + g + 8] = __float2bfloat16_rn(acc[2]);
    }
    if (t1 < m)
    {
        y[size_t(t1) * n + row0 + g] = __float2bfloat16_rn(acc[1]);
        y[size_t(t1) * n + row0 + g + 8] = __float2bfloat16_rn(acc[3]);
    }
    if constexpr (PUSH)
    {
        // Column pairs (2c, 2c + 1) live in lanes g and g ^ 1 (lane ^ 4): an even-g lane writes token 2t's words, an
        // odd-g lane token 2t + 1's, each for rows row0 + (g & ~1) and row0 + (g & ~1) + 8.
        float const p0 = __shfl_xor_sync(0xffffffffu, acc[0], 4);
        float const p1 = __shfl_xor_sync(0xffffffffu, acc[1], 4);
        float const p2 = __shfl_xor_sync(0xffffffffu, acc[2], 4);
        float const p3 = __shfl_xor_sync(0xffffffffu, acc[3], 4);
        bool const odd = (g & 1) != 0;
        int const tok = odd ? t1 : t0;
        if (tok < m)
        {
            uint32_t const wlo = odd ? packBf16(p1, acc[1]) : packBf16(acc[0], p0);
            uint32_t const whi = odd ? packBf16(p3, acc[3]) : packBf16(acc[2], p2);
            int const par = odd ? par1 : par0;
            int64_t const half = int64_t(pa.maxt) * pa.world * (n / 2);
            int64_t const base = par * half + (int64_t(tok) * pa.world + pa.rank) * (n / 2);
            int const c = row0 + (g & ~1);
            pa.wsMc[base + c / 2] = static_cast<int>(canonBf16x2(wlo));
            pa.wsMc[base + (c + 8) / 2] = static_cast<int>(canonBf16x2(whi));
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if constexpr (!REL_EARLY)
            asm volatile("griddepcontrol.launch_dependents;");
#endif
    }
}

template <int K, int NB, bool MX, bool PUSH, bool REL>
void launchK(void const* w, uint8_t const* sf, __nv_bfloat16 const* x, __nv_bfloat16* y, int m, int n, PushArgs pa,
    bool pdl, cudaStream_t stream)
{
    using L = Smem<K, MX>;
    int const smem = L::BYTES_NO_BAR + 8 * NB;
    static bool attr = false;
    if (!attr)
    {
        cudaError_t const e = cudaFuncSetAttribute(
            draftOdSeqKernel<K, NB, MX, PUSH, REL>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        TORCH_CHECK(e == cudaSuccess, "minimax_m3_draft_od_seq smem attribute: ", cudaGetErrorString(e));
        attr = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n / 16);
    cfg.blockDim = dim3(32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    cudaError_t const err = cudaLaunchKernelEx(&cfg, draftOdSeqKernel<K, NB, MX, PUSH, REL>, w, sf, x, y, m, n, pa);
    TORCH_CHECK(err == cudaSuccess, "minimax_m3_draft_od_seq launch: ", cudaGetErrorString(err));
}

template <int K, int NB>
void dispatchK(bool mx, int push, void const* w, uint8_t const* sf, __nv_bfloat16 const* x, __nv_bfloat16* y, int m,
    int n, PushArgs pa, bool pdl, cudaStream_t s)
{
    if (mx)
    {
        if (push == 0) launchK<K, NB, true, false, false>(w, sf, x, y, m, n, pa, pdl, s);
        else if (push == 1) launchK<K, NB, true, true, false>(w, sf, x, y, m, n, pa, pdl, s);
        else launchK<K, NB, true, true, true>(w, sf, x, y, m, n, pa, pdl, s);
    }
    else
    {
        if (push == 0) launchK<K, NB, false, false, false>(w, sf, x, y, m, n, pa, pdl, s);
        else if (push == 1) launchK<K, NB, false, true, false>(w, sf, x, y, m, n, pa, pdl, s);
        else launchK<K, NB, false, true, true>(w, sf, x, y, m, n, pa, pdl, s);
    }
}

} // namespace

// push: 0 store y only; 1 store y and push into the all-reduce, release after the pushes; 2 the same, release at the
// grid wait.
void minimax_m3_draft_od_seq(torch::Tensor x, torch::Tensor w, std::optional<torch::Tensor> sf, torch::Tensor y,
    bool pdl, int64_t push, int64_t ws_mc, std::optional<torch::Tensor> flags, int64_t rank, int64_t world,
    int64_t maxt)
{
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(), "x");
    TORCH_CHECK(w.is_cuda() && w.dim() == 2 && w.is_contiguous(), "w");
    int64_t const m = x.size(0);
    int64_t const k = x.size(1);
    int64_t const n = w.size(0);
    bool const mx = sf.has_value();
    TORCH_CHECK(m >= 1 && m <= 8 && w.size(1) == k && (k == 1024 || k == 1536) && n % 128 == 0, "shape");
    TORCH_CHECK(y.is_cuda() && y.scalar_type() == at::kBFloat16 && y.is_contiguous() && y.size(0) == m
            && y.size(1) == n,
        "y");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0
            && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
        "alignment");
    if (mx)
    {
        TORCH_CHECK(w.element_size() == 1 && sf->is_cuda() && sf->is_contiguous() && sf->numel() == n * (k / 32)
                && sf->element_size() == 1,
            "MXFP8 codes [N, K] and scales [N, K / 32]");
    }
    else
    {
        TORCH_CHECK(w.scalar_type() == at::kBFloat16, "bf16 weight");
    }
    PushArgs pa{nullptr, nullptr, 0, 1, 8};
    if (push != 0)
    {
        TORCH_CHECK(ws_mc != 0 && flags.has_value() && flags->numel() >= m * 8 && world >= 1 && world <= 8
                && m <= maxt,
            "push operands");
        pa = PushArgs{reinterpret_cast<int*>(ws_mc), flags->data_ptr<int>(), static_cast<int>(rank),
            static_cast<int>(world), static_cast<int>(maxt)};
    }
    c10::cuda::CUDAGuard const deviceGuard{x.device()};
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream(x.get_device());
    auto const* xp = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr());
    auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    uint8_t const* sp = mx ? reinterpret_cast<uint8_t const*>(sf->data_ptr()) : nullptr;
    if (k == 1024)
        dispatchK<1024, 4>(mx, int(push), w.data_ptr(), sp, xp, yp, int(m), int(n), pa, pdl, stream);
    else
        dispatchK<1536, 6>(mx, int(push), w.data_ptr(), sp, xp, yp, int(m), int(n), pa, pdl, stream);
}

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def(
        "minimax_m3_draft_od_seq(Tensor x, Tensor w, Tensor? sf, Tensor(a!) y, bool pdl, int push, int ws_mc, "
        "Tensor? flags, int rank, int world, int maxt) -> ()");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("minimax_m3_draft_od_seq", &minimax_m3_draft_od_seq);
}
"""

_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {}


def load(strict: bool = False) -> bool:
    """Compile (once per process) and register the op; whether it is available (``strict``: raise the build error
    instead). Must run outside CUDA-graph capture."""
    with _LOCK:
        if "ok" in _STATE:
            return bool(_STATE["ok"])
        if hasattr(torch.ops.trtllm, _OP_NAME):
            _STATE["ok"] = True
            return True
        started = time.time()
        try:
            from torch.utils.cpp_extension import load_inline

            load_inline(
                name="m31_tp8_draft_od_seq",
                cpp_sources="",
                cuda_sources=_CUDA_SRC,
                extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_103a,code=sm_103a"],
                is_python_module=False,
                verbose=False,
            )
            ok = hasattr(torch.ops.trtllm, _OP_NAME)
        except Exception as exc:  # compile or load failure: the caller keeps cuBLAS
            if strict:
                raise
            logger.warning(f"[M3 dispatch] DRAFT_OD_SEQ: JIT build failed: {exc}")
            ok = False
        _STATE["ok"] = ok
        if ok:
            logger.info(
                f"[M3 dispatch] DRAFT_OD_SEQ: drafter o/down GEMV JIT kernel ready in {time.time() - started:.1f}s"
            )
        return ok


def serves(n: int, k: int, m: int) -> bool:
    """Whether an [m, k] x [n, k]^T call has a compiled kernel."""
    return 1 <= m <= MAX_ROWS and n % 128 == 0 and k in KS


def gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: Optional[torch.Tensor] = None,
    use_pdl: bool = True,
    out: Optional[torch.Tensor] = None,
    push: Optional[Tuple[int, torch.Tensor, int, int, int, int]] = None,
) -> Optional[torch.Tensor]:
    """``x @ weight^T`` in cuBLAS's order for bf16 ``x`` [M <= 8, K] (contiguous) and a bf16 ``weight`` [N, K], or its
    MXFP8 form (``weight`` E4M3 codes [N, K], ``scales`` UE8M0 bytes [N, K / 32]). ``push``: (multicast exchange
    address, call flags, rank, world, max tokens, release) of the all-reduce that follows (release 1: after the pushes,
    2: at the grid wait). Returns bf16 [M, N], or None when the call is not served (or before ``load()``)."""
    if not _STATE.get("ok"):
        return None
    if (
        x.dtype != torch.bfloat16
        or x.dim() != 2
        or not x.is_contiguous()
        or x.data_ptr() % 16 != 0
        or weight.dim() != 2
        or weight.shape[1] != x.shape[1]
        or not serves(weight.shape[0], x.shape[1], x.shape[0])
    ):
        return None
    if scales is None and weight.dtype != torch.bfloat16:
        return None
    y = (
        out
        if out is not None
        else torch.empty(x.shape[0], weight.shape[0], dtype=torch.bfloat16, device=x.device)
    )
    if push is None:
        torch.ops.trtllm.minimax_m3_draft_od_seq(
            x, weight, scales, y, bool(use_pdl), 0, 0, None, 0, 1, 8
        )
    else:
        ws_mc, flags, rank, world, maxt, release = push
        torch.ops.trtllm.minimax_m3_draft_od_seq(
            x,
            weight,
            scales,
            y,
            bool(use_pdl),
            int(release),
            int(ws_mc),
            flags,
            int(rank),
            int(world),
            int(maxt),
        )
    return y


# The rows this process pushed into the next all-reduce and not yet handed to it: (data_ptr, rows, cols) of the GEMV's
# output, set by the routed forward and taken by ``take_pushed`` (the drafter's all-reduce op), which then runs the
# all-reduce with ``prepushed = 2``. Set and taken on the host while the step is issued (eager or captured).
_PUSHED: list = [None]
_TAKEN: set = set()


def _log_once(what: str) -> None:
    if what not in _TAKEN:
        _TAKEN.add(what)
        logger.info(f"[M3 dispatch] {what}")


def take_pushed(partial: torch.Tensor) -> int:
    """The ``prepushed`` mode for the all-reduce of ``partial``: 2 when the GEMV that produced it pushed its rows into
    the exchange, else 0. Raises if pushed rows are pending for another tensor (their slots would go unread)."""
    pend = _PUSHED[0]
    if pend is None:
        return 0
    _PUSHED[0] = None
    if pend != (partial.data_ptr(), partial.shape[0], partial.shape[-1]):
        raise RuntimeError("DRAFT_OD_PUSH: the all-reduce after a pushing GEMV got another operand")
    return 2


def _push_target(mapping, rows: int, hidden: int, release: int):
    """The push operands of the drafter all-reduce an [rows, hidden] partial goes to, or None when that all-reduce
    would not take a prepushed call (it then loads and pushes the rows itself). Mirrors the checks of
    ``m3_mc_allreduce_b1.m3_mc_allreduce_norm_ordered``; the same on every rank."""
    from .. import m3_mc_allreduce
    from ..comm import m3_mc_allreduce_b1

    if not (m3_mc_allreduce_b1.loaded()):
        return None
    if not 1 <= rows <= min(MAX_ROWS, m3_mc_allreduce.max_rows()):
        return None
    ws = m3_mc_allreduce.get_workspace(mapping, hidden)
    if ws is None:
        return None
    bucket = m3_mc_allreduce._bucket(ws, rows)
    if bucket is None or bucket.hidden != hidden:
        return None
    flags = bucket.flags_for(8)
    if flags is None:
        return None
    return (bucket.mc.data_ptr(), flags, bucket.rank, bucket.world_size, bucket.max_tokens, release)


def self_check(
    weight: torch.Tensor, w: torch.Tensor, s: Optional[torch.Tensor], trials: int = 3
) -> Tuple[bool, str]:
    """This GEMV against ``F.linear`` (the stock call, cuBLAS) on the projection's own bf16 ``weight``: every row count
    1..8, a few activation scales, bit for bit. The match holds while cuBLAS serves the shape without split-K (the k16
    steps in order); a library or heuristic that splits K fails here and the projection keeps the stock GEMM."""
    import torch.nn.functional as F

    gen = torch.Generator(device=weight.device).manual_seed(20261112)
    k = weight.shape[1]
    for m in range(1, MAX_ROWS + 1):
        for t in range(trials):
            x = torch.randn(m, k, device=weight.device, generator=gen) * (0.05, 1.0, 8.0)[t % 3]
            if t == trials - 1:
                x = x * torch.exp(torch.randn(m, k, device=weight.device, generator=gen))
            x = x.to(torch.bfloat16).contiguous()
            y = gemv(x, w, s, False)
            ref = F.linear(x, weight)
            if y is None or not torch.equal(y.view(torch.int16), ref.view(torch.int16)):
                bad = -1 if y is None else int((y.view(torch.int16) != ref.view(torch.int16)).sum())
                return False, f"{bad} of {ref.numel()} outputs differ from F.linear at {m} rows"
    return True, f"rows 1..{MAX_ROWS} x {trials} bitwise"


def _projections(draft_model):
    for layer in getattr(getattr(draft_model, "model", None), "layers", []) or []:
        for lin in (
            getattr(getattr(layer, "self_attn", None), "o_proj", None),
            getattr(getattr(layer, "mlp", None), "down_proj", None),
        ):
            if lin is not None:
                yield lin


def route(
    draft_model,
    mapping,
    use_pdl: bool,
    mx_weight: bool,
    push: bool,
    release: int = 1,
    combine_release: bool = True,
) -> int:
    """Route each drafter o_proj / down_proj call that leaves its partial sum to the fused all-reduce + norm
    (``all_reduce_params.enable_allreduce`` False) with at most 8 bf16 rows to this GEMV (cuBLAS's bits); every other
    call runs the Linear unchanged. ``mx_weight``: read the exact MXFP8 form of the weight (half the bytes) where the
    bf16 weight is one. ``push``: also push the rows into that all-reduce, which ``take_pushed`` then tells to skip its
    own load and push. ``combine_release``: the drafter attention's combine (o_proj's predecessor) releases the GEMV at
    its entry, so the weight streams during the combine. Builds the kernel now (outside capture). Returns how many
    projections were routed."""
    if not load():
        return 0
    from ...mxdraft import mxfp8_from_bf16

    n_routed = 0
    for lin in _projections(draft_model):
        weight = getattr(lin, "weight", None)
        if (
            weight is None
            or getattr(lin, "bias", None) is not None
            or getattr(lin, "_m31_od_seq", None) is not None
            or getattr(lin, "_locality_domain_weight_shards", None) is not None
            or weight.dtype != torch.bfloat16
            or weight.dim() != 2
            or not weight.is_contiguous()
            or not serves(weight.shape[0], weight.shape[1], 1)
        ):
            continue
        w, s = weight.data, None
        if mx_weight:
            rec = mxfp8_from_bf16(weight.data)
            if rec is not None:
                codes = rec[0]
                mxd = getattr(lin, "_m31_mxdraft", None)
                if mxd is not None and mxd[0].shape == codes.shape and torch.equal(mxd[0], codes):
                    codes = mxd[0]  # MXDRAFT's copy holds the same codes
                w, s = codes.view(torch.uint8), rec[1]
        ok, detail = self_check(weight.data, w, s)
        if not ok:
            logger.warning(
                f"DRAFT_OD_SEQ: {tuple(weight.shape)} keeps the stock GEMM: load-time check failed ({detail})"
            )
            continue
        original = lin.forward
        hidden = weight.shape[0]

        def forward(
            input,
            *,
            all_reduce_params=None,
            lora_params=None,
            layer_idx=None,
            _o=original,
            _w=w,
            _s=s,
            _n=hidden,
        ):
            if (
                all_reduce_params is not None
                and not all_reduce_params.enable_allreduce
                and not lora_params
                and isinstance(input, torch.Tensor)
                and input.dim() == 2
                and 1 <= input.shape[0] <= MAX_ROWS
            ):
                tgt = _push_target(mapping, input.shape[0], _n, release) if push else None
                if tgt is not None and _PUSHED[0] is not None:
                    raise RuntimeError(
                        "DRAFT_OD_PUSH: a pushing GEMV ran before the previous push was reduced"
                    )
                out = gemv(input, _w, _s, use_pdl, push=tgt)
                if out is not None:
                    if tgt is not None:
                        _PUSHED[0] = (out.data_ptr(), out.shape[0], out.shape[1])
                    push_txt = ""
                    if tgt is not None:
                        when = "at the grid wait" if release == 2 else "after the pushes"
                        push_txt = f", pushed into the all-reduce, release {when}"
                    _log_once(
                        f"DRAFT_OD_SEQ taken: drafter o_proj / down_proj in cuBLAS's order "
                        f"({'MXFP8' if _s is not None else 'bf16'} weight, {input.shape[0]} rows{push_txt})"
                    )
                    return out
            return _o(
                input,
                all_reduce_params=all_reduce_params,
                lora_params=lora_params,
                layer_idx=layer_idx,
            )

        lin._m31_od_seq = (w, s)
        lin.forward = forward
        n_routed += 1
    if n_routed and use_pdl and combine_release:
        from ..attention import m3_draft_swa_decode

        m3_draft_swa_decode.COMBINE_EARLY_RELEASE[0] = True
    return n_routed


__all__ = ["gemv", "load", "route", "self_check", "serves", "take_pushed", "MAX_ROWS"]
