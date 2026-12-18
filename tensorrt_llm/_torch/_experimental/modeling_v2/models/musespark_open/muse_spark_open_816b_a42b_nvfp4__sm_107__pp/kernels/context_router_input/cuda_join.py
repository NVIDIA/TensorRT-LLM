# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vectorized, fully coalesced sm_107 NVRTC CUDA residual joins for the stage's context steps.

Replaces both the attention-side
residual join + router FP32 widening (``join_router_rows``) and the FFN-side residual join +
next pre-QKV norm (``join_rows``) on ``HIDDEN = 8192``, ``T >= 512`` BF16/FP32 context steps.

Each CTA (512 threads = 16 warps) processes one token with fully coalesced ``int2`` (BF16x4) and
``float4`` (FP32x4) warp indexing and overlaps loading the FP32 residual stream with the branch
RMSNorm reduction.
"""

from __future__ import annotations

import ctypes
from typing import Dict, Optional, Tuple

import torch

_MIN_ROWS = 512
_HIDDEN = 8192

_CUDA_SRC = r"""
#include <cuda_bf16.h>
typedef long long int64_t;
typedef int int32_t;
typedef unsigned int uint32_t;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_sum_16(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 16) ? smem[lane] : 0.0f;
        w = warp_sum(w);
        if (lane == 0) smem[0] = w;
    }
    __syncthreads();
    return smem[0];
}

template <bool HAS_GAIN, bool NORM_FP32, bool WRITE_ROUTER>
__device__ __forceinline__ void gated_res_h8192_impl(
    float* __restrict__ out_res,
    const float* __restrict__ residual,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ gain_ptr,
    const float* __restrict__ alpha_ptr,
    const float* __restrict__ beta_ptr,
    float eps,
    __nv_bfloat16* __restrict__ next_out,
    const __nv_bfloat16* __restrict__ next_weight,
    float next_eps,
    float* __restrict__ router_out
) {
    const int token = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t row_f4 = (int64_t)token * 2048;

    __shared__ float s_red[16];

    const int2* bp = reinterpret_cast<const int2*>(branch) + row_f4;
    const float4* rp = reinterpret_cast<const float4*>(residual) + row_f4;

    int2 bv[4];
    float4 rv[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        bv[k] = bp[k * 512 + tid];
        rv[k] = rp[k * 512 + tid];
    }

    float4 sc[4];
    float lsum = 0.0f;
    if constexpr (HAS_GAIN) {
        const int2* gp = reinterpret_cast<const int2*>(gain_ptr);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int2 g = __ldg(gp + k * 512 + tid);
            __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&bv[k]);
            __nv_bfloat162* g2 = reinterpret_cast<__nv_bfloat162*>(&g);
            float2 fb0 = __bfloat1622float2(b2[0]), fg0 = __bfloat1622float2(g2[0]);
            float2 fb1 = __bfloat1622float2(b2[1]), fg1 = __bfloat1622float2(g2[1]);
            float2 p0 = __bfloat1622float2(__float22bfloat162_rn(make_float2(fb0.x * fg0.x, fb0.y * fg0.y)));
            float2 p1 = __bfloat1622float2(__float22bfloat162_rn(make_float2(fb1.x * fg1.x, fb1.y * fg1.y)));
            sc[k] = make_float4(p0.x, p0.y, p1.x, p1.y);
            lsum = fmaf(p0.x, p0.x, fmaf(p0.y, p0.y, fmaf(p1.x, p1.x, fmaf(p1.y, p1.y, lsum))));
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&bv[k]);
            float2 fb0 = __bfloat1622float2(b2[0]);
            float2 fb1 = __bfloat1622float2(b2[1]);
            sc[k] = make_float4(fb0.x, fb0.y, fb1.x, fb1.y);
            lsum = fmaf(fb0.x, fb0.x, fmaf(fb0.y, fb0.y, fmaf(fb1.x, fb1.x, fmaf(fb1.y, fb1.y, lsum))));
        }
    }

    float rstd = rsqrtf(block_sum_16(lsum, s_red) * (1.0f / 8192.0f) + eps);

    const float4* ap = reinterpret_cast<const float4*>(alpha_ptr);
    const float4* betap = reinterpret_cast<const float4*>(beta_ptr);
    float4* outp = reinterpret_cast<float4*>(out_res) + row_f4;

    float4 upd[4];
    float nsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = k * 512 + tid;
        float4 a = __ldg(ap + idx);
        float4 b = __ldg(betap + idx);
        float4 r = rv[k];
        float2 n01 = __bfloat1622float2(__float22bfloat162_rn(make_float2(sc[k].x * rstd, sc[k].y * rstd)));
        float2 n23 = __bfloat1622float2(__float22bfloat162_rn(make_float2(sc[k].z * rstd, sc[k].w * rstd)));
        float4 u;
        u.x = fmaf(a.x, r.x, b.x * n01.x);
        u.y = fmaf(a.y, r.y, b.y * n01.y);
        u.z = fmaf(a.z, r.z, b.z * n23.x);
        u.w = fmaf(a.w, r.w, b.w * n23.y);
        outp[idx] = u;
        if constexpr (NORM_FP32) {
            upd[k] = u;
            nsum = fmaf(u.x, u.x, fmaf(u.y, u.y, fmaf(u.z, u.z, fmaf(u.w, u.w, nsum))));
        } else {
            float2 u01 = __bfloat1622float2(__float22bfloat162_rn(make_float2(u.x, u.y)));
            float2 u23 = __bfloat1622float2(__float22bfloat162_rn(make_float2(u.z, u.w)));
            upd[k] = make_float4(u01.x, u01.y, u23.x, u23.y);
            nsum = fmaf(u01.x, u01.x, fmaf(u01.y, u01.y, fmaf(u23.x, u23.x, fmaf(u23.y, u23.y, nsum))));
        }
    }

    float nrstd = rsqrtf(block_sum_16(nsum, s_red) * (1.0f / 8192.0f) + next_eps);
    const int2* nwp = reinterpret_cast<const int2*>(next_weight);
    int2* nop = reinterpret_cast<int2*>(next_out) + row_f4;
    float4* rtp = WRITE_ROUTER ? (reinterpret_cast<float4*>(router_out) + row_f4) : nullptr;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = k * 512 + tid;
        int2 nw = __ldg(nwp + idx);
        __nv_bfloat162* nw2 = reinterpret_cast<__nv_bfloat162*>(&nw);
        float2 w0 = __bfloat1622float2(nw2[0]);
        float2 w1 = __bfloat1622float2(nw2[1]);
        __nv_bfloat162 r0 = __float22bfloat162_rn(
            make_float2(upd[k].x * nrstd * (w0.x + 1.0f), upd[k].y * nrstd * (w0.y + 1.0f)));
        __nv_bfloat162 r1 = __float22bfloat162_rn(
            make_float2(upd[k].z * nrstd * (w1.x + 1.0f), upd[k].w * nrstd * (w1.y + 1.0f)));
        int2 no;
        __nv_bfloat162* no2 = reinterpret_cast<__nv_bfloat162*>(&no);
        no2[0] = r0;
        no2[1] = r1;
        nop[idx] = no;
        if constexpr (WRITE_ROUTER) {
            float2 rf0 = __bfloat1622float2(r0);
            float2 rf1 = __bfloat1622float2(r1);
            rtp[idx] = make_float4(rf0.x, rf0.y, rf1.x, rf1.y);
        }
    }
}

#define DEF_KERNEL(NAME, G, F, R) \
extern "C" __global__ void NAME( \
    float* out_res, const float* residual, const __nv_bfloat16* branch, \
    const __nv_bfloat16* gain_ptr, const float* alpha_ptr, const float* beta_ptr, \
    float eps, __nv_bfloat16* next_out, const __nv_bfloat16* next_weight, \
    float next_eps, float* router_out) { \
    gated_res_h8192_impl<G, F, R>( \
        out_res, residual, branch, gain_ptr, alpha_ptr, beta_ptr, \
        eps, next_out, next_weight, next_eps, router_out); \
}

DEF_KERNEL(join_g0_f0_r0, false, false, false)
DEF_KERNEL(join_g0_f1_r0, false, true,  false)
DEF_KERNEL(join_g1_f0_r0, true,  false, false)
DEF_KERNEL(join_g1_f1_r0, true,  true,  false)
DEF_KERNEL(join_g0_f0_r1, false, false, true)
DEF_KERNEL(join_g0_f1_r1, false, true,  true)
DEF_KERNEL(join_g1_f0_r1, true,  false, true)
DEF_KERNEL(join_g1_f1_r1, true,  true,  true)
"""

_KERNEL_NAMES = tuple(f"join_g{g}_f{f}_r{r}" for g in (0, 1) for f in (0, 1) for r in (0, 1))
_CACHE: Dict[int, Tuple[object, Dict[str, object]]] = {}


def _get_funcs(device_idx: int) -> Dict[str, object]:
    cached = _CACHE.get(device_idx)
    if cached is not None:
        return cached[1]
    from cuda.bindings import driver as cuda_drv
    from cuda.bindings import nvrtc

    with torch.cuda.device(device_idx):
        _ = torch.empty(1, device=f"cuda:{device_idx}")
        err, prog = nvrtc.nvrtcCreateProgram(_CUDA_SRC.encode(), b"pp_cuda_join.cu", 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"nvrtcCreateProgram failed: {err}")
        opts = [
            b"--gpu-architecture=sm_107",
            b"--std=c++17",
            b"-I/usr/local/cuda/include",
            b"--use_fast_math",
        ]
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, log_sz = nvrtc.nvrtcGetProgramLogSize(prog)
            buf = bytearray(log_sz)
            nvrtc.nvrtcGetProgramLog(prog, buf)
            nvrtc.nvrtcDestroyProgram(prog)
            raise RuntimeError(buf.decode("utf-8", errors="replace"))
        _, cubin_sz = nvrtc.nvrtcGetCUBINSize(prog)
        cubin = bytearray(cubin_sz)
        nvrtc.nvrtcGetCUBIN(prog, cubin)
        nvrtc.nvrtcDestroyProgram(prog)

        err, mod = cuda_drv.cuModuleLoadData(bytes(cubin))
        if err != cuda_drv.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleLoadData failed: {err}")
        funcs: Dict[str, object] = {}
        for name in _KERNEL_NAMES:
            err, fn = cuda_drv.cuModuleGetFunction(mod, name.encode())
            if err != cuda_drv.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed: {err}")
            funcs[name] = fn
        _CACHE[device_idx] = (mod, funcs)
        return funcs


def precompile(device_idx: Optional[int] = None) -> None:
    """Compile and load the sm_107 NVRTC module ahead of CUDA graph capture."""
    idx = torch.cuda.current_device() if device_idx is None else device_idx
    _get_funcs(idx)


def launch_join(
    residual: torch.Tensor,
    branch: torch.Tensor,
    gain: Optional[torch.Tensor],
    alpha: torch.Tensor,
    beta: torch.Tensor,
    eps: float,
    next_weight: torch.Tensor,
    next_eps: float,
    norm_fp32: bool,
    write_router: bool,
) -> Optional[Tuple[torch.Tensor, ...]]:
    """Run vectorized sm_107 CUDA join; returns None if the shape does not match."""
    num_tokens, hidden_size = residual.shape
    if hidden_size != _HIDDEN or num_tokens < _MIN_ROWS:
        return None
    from cuda.bindings import driver as cuda_drv

    updated = torch.empty_like(residual)
    next_input = torch.empty_like(branch)
    router_input = torch.empty_like(residual) if write_router else None

    g_flag = 1 if gain is not None else 0
    f_flag = 1 if norm_fp32 else 0
    r_flag = 1 if write_router else 0
    fn = _get_funcs(residual.device.index)[f"join_g{g_flag}_f{f_flag}_r{r_flag}"]

    args = [
        ctypes.c_uint64(updated.data_ptr()),
        ctypes.c_uint64(residual.data_ptr()),
        ctypes.c_uint64(branch.data_ptr()),
        ctypes.c_uint64(gain.data_ptr() if gain is not None else 0),
        ctypes.c_uint64(alpha.data_ptr()),
        ctypes.c_uint64(beta.data_ptr()),
        ctypes.c_float(eps),
        ctypes.c_uint64(next_input.data_ptr()),
        ctypes.c_uint64(next_weight.data_ptr()),
        ctypes.c_float(next_eps),
        ctypes.c_uint64(router_input.data_ptr() if router_input is not None else 0),
    ]
    ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    stream = torch.cuda.current_stream(residual.device).cuda_stream
    (err,) = cuda_drv.cuLaunchKernel(fn, num_tokens, 1, 1, 512, 1, 1, 0, stream, ptrs, 0)
    if err != cuda_drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuLaunchKernel(pp_cuda_join) failed: {err}")
    if write_router:
        return updated, next_input, router_input
    return updated, next_input
