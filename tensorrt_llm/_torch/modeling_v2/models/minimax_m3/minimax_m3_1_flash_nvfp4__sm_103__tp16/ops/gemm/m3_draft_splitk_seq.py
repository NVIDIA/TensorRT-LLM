# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark drafter's fused context K / V projection in cuBLAS's split-K summation order, with the split-K reduce in
the GEMM's own launch.

``y[M, N] = x[M, K] @ W[N, K]^T`` for M <= 8 bf16 rows, K 6144, N 1280 per rank at TP8. cuBLAS serves it with
``nvjet_sm103_tst_64x8_64x16_4x1_v_bz_splitK_TNT`` (3 splits of 2048) + ``splitKreduce_kernel``: each split is one fp32
accumulator fed by k16 MMA steps in K order from zero over its K range, and the reduce adds the splits' partials in
split order (p0 + p1 + p2) and rounds once to bf16. This kernel issues the same steps (``mma.sync`` m16n8k16 bf16 ->
fp32; inside one step the 16 k are permuted the same way on both operands, which does not change the bits) and the same
additions, so every output is cuBLAS's bit for bit, in one launch instead of two.

One warp (one CTA) per (16 output columns, split); the S CTAs of a column group form a cluster. A CTA's weight rows
(its split's K range, in two halves on two barriers) are bulk-copied into shared memory before the grid dependency wait;
the activation's rows follow the wait (bulk copies). Each CTA runs its split's chain; the CTAs of splits 1..S-1 write
their fp32 partials into the split-0 CTA's shared memory (distributed shared memory), and after the cluster barrier the
split-0 CTA adds them in split order and stores the bf16 outputs.

Compiled at run time with ``torch.utils.cpp_extension.load_inline`` (outside CUDA-graph capture) and registered as
``torch.ops.trtllm.minimax_m3_draft_splitk_seq``. Callers route a GEMM here only after ``self_check`` showed this
kernel equal to the GEMM it replaces on the device, so a library whose heuristic or split points differ keeps cuBLAS.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

_OP_NAME = "minimax_m3_draft_splitk_seq"
MAX_ROWS = 8  # capacity: fixed: the MMA's token columns (n8)
# capacity: fixed: compiled (K, split) shapes: the drafter's context K / V projection at TP8.
SHAPES = ((6144, 2048),)

_CUDA_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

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

__device__ __forceinline__ void mbarWait(uint32_t bar, uint32_t parity)
{
    asm volatile(
        "{\n\t.reg .pred p;\n\tLAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra LAB_WAIT;\n\t}" ::"r"(bar),
        "r"(parity)
        : "memory");
}

// Shared memory for a split of SK k: weight rows [16][2 SK + 32] bytes, activation rows [8][2 SK + 32] bytes, the
// other splits' partials [S - 1][32 lanes][4] fp32 (used in the split-0 CTA), NB + 1 mbarriers. The 32-byte pad makes
// the 8-byte fragment loads conflict-free.
template <int SK, int S, int NB>
struct Smem
{
    static constexpr int RS = 2 * SK + 32;
    static constexpr int W = 16 * RS;
    static constexpr int X = 8 * RS;
    static constexpr int RED = (S - 1) * 32 * 16;
    static constexpr int BYTES = W + X + RED + 8 * (NB + 1);
};

// grid (N / 16, S), cluster (1, S, 1): CTA (c, s) computes columns 16c..16c+15 over k in [s * SK, (s + 1) * SK).
template <int K, int SK, int NB>
__global__ void __launch_bounds__(32) splitkSeqKernel(
    __nv_bfloat16 const* __restrict__ w, __nv_bfloat16 const* x, __nv_bfloat16* __restrict__ y, int m, int n)
{
    constexpr int S = K / SK;
    static_assert(K % SK == 0 && SK % (16 * NB) == 0, "equal splits of whole MMA steps");
    using L = Smem<SK, S, NB>;
    constexpr int CB = 2 * SK / NB; // weight bytes per row per barrier
    constexpr int SPB = SK / 16 / NB; // MMA steps per barrier
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* ws = smem;
    uint8_t* xs = smem + L::W;
    float* red = reinterpret_cast<float*>(smem + L::W + L::X);
    uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::W + L::X + L::RED);
    uint64_t* xbar = bars + NB;
    int const lane = threadIdx.x;
    int const g = lane >> 2;
    int const t = lane & 3;
    int const col0 = blockIdx.x * 16;
    uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    int const k0 = int(rank) * SK;

    if (lane == 0)
    {
        for (int j = 0; j <= NB; ++j)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smemU32(bars + j)));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int j = 0; j < NB; ++j)
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smemU32(bars + j)), "r"(16 * CB)
                         : "memory");
    }
    __syncwarp();
    // The weight rows (constant), NB pieces per row, before the grid dependency wait.
    if (lane < 16)
    {
        uint8_t const* src = reinterpret_cast<uint8_t const*>(w + size_t(col0 + lane) * K + k0);
#pragma unroll
        for (int j = 0; j < NB; ++j)
            asm volatile(
                "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                    smemU32(ws + lane * L::RS + j * CB)),
                "l"(src + j * CB), "r"(CB), "r"(smemU32(bars + j))
                : "memory");
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    // The activation rows' K range (one bulk copy per row); rows >= m read as zeros.
    if (lane == 0)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smemU32(xbar)), "r"(m * 2 * SK)
                     : "memory");
    __syncwarp();
    if (lane < m)
        asm volatile(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                smemU32(xs + lane * L::RS)),
            "l"(reinterpret_cast<uint8_t const*>(x + size_t(lane) * K + k0)), "r"(2 * SK), "r"(smemU32(xbar))
            : "memory");
    for (int q = m * (2 * SK / 16) + lane; q < 8 * (2 * SK / 16); q += 32)
    {
        int const r = q / (2 * SK / 16);
        int const c = q - r * (2 * SK / 16);
        *reinterpret_cast<uint4*>(xs + r * L::RS + c * 16) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncwarp();
    mbarWait(smemU32(xbar), 0);
    // Lane (g, t) takes k 4t..4t+3 of each 16-k step as fragment k {2t, 2t+1, 2t+8, 2t+9} on both operands.
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t const xa = smemU32(xs + g * L::RS + 8 * t);
    uint32_t const wa0 = smemU32(ws + g * L::RS + 8 * t);
    uint32_t const wa1 = wa0 + 8 * L::RS;
#pragma unroll
    for (int j = 0; j < NB; ++j)
    {
        mbarWait(smemU32(bars + j), 0);
#pragma unroll 16
        for (int st = j * SPB; st < (j + 1) * SPB; ++st)
        {
            uint2 const b = lds64(xa + 32 * st);
            uint2 const a02 = lds64(wa0 + 32 * st);
            uint2 const a13 = lds64(wa1 + 32 * st);
            mma16816(acc, a02.x, a13.x, a02.y, a13.y, b.x, b.y);
        }
    }
    // acc: column col0 + g (c0: token 2t, c1: token 2t + 1) and col0 + g + 8 (c2, c3).
    if constexpr (S > 1)
    {
        if (rank != 0)
        {
            uint32_t const local = smemU32(red + ((rank - 1) * 32 + lane) * 4);
            uint32_t remote;
            asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(remote) : "r"(local));
            asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(remote), "f"(acc[0]), "f"(acc[1]),
                "f"(acc[2]), "f"(acc[3])
                : "memory");
        }
        asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
        asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        if (rank != 0)
            return;
        // Split order: p0 + p1, then + p2, ...; one rounding to bf16 below.
#pragma unroll
        for (int j = 1; j < S; ++j)
        {
            float4 const p = *reinterpret_cast<float4 const*>(red + ((j - 1) * 32 + lane) * 4);
            acc[0] = __fadd_rn(acc[0], p.x);
            acc[1] = __fadd_rn(acc[1], p.y);
            acc[2] = __fadd_rn(acc[2], p.z);
            acc[3] = __fadd_rn(acc[3], p.w);
        }
    }
    int const t0 = 2 * t;
    int const t1 = 2 * t + 1;
    if (t0 < m)
    {
        y[size_t(t0) * n + col0 + g] = __float2bfloat16_rn(acc[0]);
        y[size_t(t0) * n + col0 + g + 8] = __float2bfloat16_rn(acc[2]);
    }
    if (t1 < m)
    {
        y[size_t(t1) * n + col0 + g] = __float2bfloat16_rn(acc[1]);
        y[size_t(t1) * n + col0 + g + 8] = __float2bfloat16_rn(acc[3]);
    }
}

template <int K, int SK, int NB>
void launchK(__nv_bfloat16 const* w, __nv_bfloat16 const* x, __nv_bfloat16* y, int m, int n, bool pdl,
    cudaStream_t stream)
{
    constexpr int S = K / SK;
    using L = Smem<SK, S, NB>;
    static bool attr = false;
    if (!attr)
    {
        cudaError_t const e = cudaFuncSetAttribute(
            splitkSeqKernel<K, SK, NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, L::BYTES);
        TORCH_CHECK(e == cudaSuccess, "minimax_m3_draft_splitk_seq smem attribute: ", cudaGetErrorString(e));
        attr = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n / 16, S);
    cfg.blockDim = dim3(32);
    cfg.dynamicSmemBytes = L::BYTES;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = 1;
    attrs[0].val.clusterDim.y = S;
    attrs[0].val.clusterDim.z = 1;
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    cudaError_t const err = cudaLaunchKernelEx(&cfg, splitkSeqKernel<K, SK, NB>, w, x, y, m, n);
    TORCH_CHECK(err == cudaSuccess, "minimax_m3_draft_splitk_seq launch: ", cudaGetErrorString(err));
}

} // namespace

void minimax_m3_draft_splitk_seq(torch::Tensor x, torch::Tensor w, torch::Tensor y, int64_t split, bool pdl)
{
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(), "x");
    TORCH_CHECK(w.is_cuda() && w.dim() == 2 && w.scalar_type() == at::kBFloat16 && w.is_contiguous(), "w");
    int64_t const m = x.size(0);
    int64_t const k = x.size(1);
    int64_t const n = w.size(0);
    TORCH_CHECK(m >= 1 && m <= 8 && w.size(1) == k && n % 16 == 0, "shape");
    TORCH_CHECK(y.is_cuda() && y.scalar_type() == at::kBFloat16 && y.is_contiguous() && y.size(0) == m
            && y.size(1) == n,
        "y");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0
            && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
        "alignment");
    c10::cuda::CUDAGuard const deviceGuard{x.device()};
    cudaStream_t const stream = at::cuda::getCurrentCUDAStream(x.get_device());
    auto const* xp = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr());
    auto const* wp = reinterpret_cast<__nv_bfloat16 const*>(w.data_ptr());
    auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    if (k == 6144 && split == 2048)
        launchK<6144, 2048, 2>(wp, xp, yp, int(m), int(n), pdl, stream);
    else
        TORCH_CHECK(false, "minimax_m3_draft_splitk_seq: no kernel for K ", k, " split ", split);
}

TORCH_LIBRARY_FRAGMENT(trtllm, m)
{
    m.def(
        "minimax_m3_draft_splitk_seq(Tensor x, Tensor w, Tensor(a!) y, int split, bool pdl) -> ()");
}

TORCH_LIBRARY_IMPL(trtllm, CUDA, m)
{
    m.impl("minimax_m3_draft_splitk_seq", &minimax_m3_draft_splitk_seq);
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
                name="m31_tp8_draft_splitk_seq",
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
            logger.warning(f"[M3 dispatch] DRAFT_PREP_SPLITK: JIT build failed: {exc}")
            ok = False
        _STATE["ok"] = ok
        if ok:
            logger.info(
                f"[M3 dispatch] DRAFT_PREP_SPLITK: split-K GEMM JIT kernel ready in {time.time() - started:.1f}s"
            )
        return ok


def serves(n: int, k: int, m: int, split: int) -> bool:
    """Whether an [m, k] x [n, k]^T call with K split every ``split`` has a compiled kernel."""
    return 1 <= m <= MAX_ROWS and n % 16 == 0 and (k, split) in SHAPES


def gemm(
    x: torch.Tensor, weight: torch.Tensor, split: int, use_pdl: bool = True
) -> Optional[torch.Tensor]:
    """``x @ weight^T`` (bf16 [M <= 8, K] contiguous, bf16 weight [N, K] contiguous) as cuBLAS's split-K GEMM with K
    split every ``split`` computes it, in one launch; None when the call is not served (or before ``load()``)."""
    if not _STATE.get("ok"):
        return None
    if (
        x.dtype != torch.bfloat16
        or x.dim() != 2
        or not x.is_contiguous()
        or x.data_ptr() % 16 != 0
        or weight.dtype != torch.bfloat16
        or weight.dim() != 2
        or not weight.is_contiguous()
        or weight.shape[1] != x.shape[1]
        or not serves(weight.shape[0], x.shape[1], x.shape[0], split)
    ):
        return None
    y = torch.empty(x.shape[0], weight.shape[0], dtype=torch.bfloat16, device=x.device)
    torch.ops.trtllm.minimax_m3_draft_splitk_seq(x, weight, y, int(split), bool(use_pdl))
    return y


def self_check(
    weight: torch.Tensor,
    split: int,
    reference: Callable[[torch.Tensor], torch.Tensor],
    scale=None,
    trials: int = 4,
) -> Tuple[Tuple[int, ...], str]:
    """The row counts 1..8 at which this kernel equals ``reference(x)`` (the GEMM it replaces, run as served) bit for
    bit on every probe: normal, heavy-tailed and 2^+-12 block-scaled activations (times ``scale`` [K] when given, e.g.
    the norm weight in front of the GEMM). A row count whose cuBLAS heuristic splits K another way fails here and keeps
    the stock GEMM."""
    dev = weight.device
    k = weight.shape[1]
    gen = torch.Generator(device="cpu").manual_seed(20261112 + k)
    ok_rows = []
    worst = ""
    for m in range(1, MAX_ROWS + 1):
        good = True
        for t in range(trials):
            x = torch.randn(m, k, generator=gen)
            if t % 4 == 1:
                x = x * torch.exp(1.5 * torch.randn(m, k, generator=gen))
            elif t % 4 == 2:
                e = torch.randint(-12, 13, (m, (k + 127) // 128), generator=gen).float()
                x = x * torch.pow(2.0, e).repeat_interleave(128, dim=1)[:, :k]
            elif t % 4 == 3:
                x = x * 0.05
            if scale is not None:
                x = x * scale.detach().float().cpu()
            x = x.to(torch.bfloat16).to(dev).contiguous()
            y = gemm(x, weight, split, use_pdl=False)
            ref = reference(x)
            if y is None or not torch.equal(y.view(torch.int16), ref.view(torch.int16)):
                bad = -1 if y is None else int((y.view(torch.int16) != ref.view(torch.int16)).sum())
                worst = f"{bad} of {ref.numel()} outputs differ at {m} rows"
                good = False
                break
        if good:
            ok_rows.append(m)
    torch.cuda.synchronize(dev)
    return tuple(ok_rows), worst


__all__ = ["gemm", "load", "self_check", "serves", "MAX_ROWS", "SHAPES"]
