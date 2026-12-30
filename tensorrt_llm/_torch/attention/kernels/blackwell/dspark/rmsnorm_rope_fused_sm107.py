# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501  (long lines in the kernel source below)
"""SM107 NVRTC DSpark draft-block RMSNorm + RoPE for the attention-TP draft, in place of the CuTe DSL op; its sum of
squares runs in another order, so an output may differ by one BF16 rounding (draft-only)."""

from __future__ import annotations

import ctypes
import threading
from typing import Optional

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

# TRTLLM_ENABLE_PDL, read once at import: no per-call environment read on the forward path (P0.2).
_ENABLE_PDL = get_env_enable_pdl()

HEAD_DIM = 512
ROPE_DIM = 64
STORAGE = (
    8  # the draft block's row capacity (the CuTe op's `_DSV4_DSPARK_DRAFT_BLOCK_STORAGE_SIZE`)
)

_SRC = r"""
typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef long long int64_t;

__device__ __forceinline__ float add_rn(float a, float b) {
  float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
__device__ __forceinline__ float mul_rn(float a, float b) {
  float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
__device__ __forceinline__ float fma_rn(float a, float b, float c) {
  float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r;
}
__device__ __forceinline__ float rsqrt_approx(float x) {
  float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r;
}
__device__ __forceinline__ uint32_t pk_bf16x2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float b2_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float b2_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint2 ldg_ro_u2(const void* p) {
  uint2 r; asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r;
}
__device__ __forceinline__ uint2 ldg_u2(const void* p) {
  uint2 r; asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r;
}
__device__ __forceinline__ float4 ldg_f4(const void* p) {
  float4 r;
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void stg_u2(void* p, uint32_t a, uint32_t b) {
  asm volatile("st.global.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(a), "r"(b) : "memory");
}
__device__ __forceinline__ void stg_zero_v8_na(void* p) {
  asm volatile("{\n.reg .b32 z;\nmov.b32 z, 0;\n"
               "st.global.L1::no_allocate.v8.b32 [%0], {z,z,z,z,z,z,z,z};\n}" :: "l"(p) : "memory");
}
__device__ __forceinline__ float warp_reduce_sum(float v) {
  v = add_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
  v = add_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
  v = add_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
  v = add_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
  v = add_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
  return v;
}
// (x * inv_rms) * w of two BF16, rounded to BF16
__device__ __forceinline__ uint32_t norm_pair(uint32_t xw, uint32_t ww, float inv_rms) {
  return pk_bf16x2(mul_rn(mul_rn(b2_lo(xw), inv_rms), b2_lo(ww)), mul_rn(mul_rn(b2_hi(xw), inv_rms), b2_hi(ww)));
}
// the scaled pair (re, im) rotated by (c, s): (re c - im s, im c + re s)
__device__ __forceinline__ uint32_t norm_rope_pair(uint32_t xw, uint32_t ww, float inv_rms, float c, float s) {
  const float re = mul_rn(mul_rn(b2_lo(xw), inv_rms), b2_lo(ww));
  const float im = mul_rn(mul_rn(b2_hi(xw), inv_rms), b2_hi(ww));
  return pk_bf16x2(fma_rn(re, c, -mul_rn(im, s)), fma_rn(im, c, mul_rn(re, s)));
}

// Grid G * BLOCK_SIZE CTAs (one per real row) x 128 threads; thread t holds columns 4t .. 4t + 3.
extern "C" __global__ void __launch_bounds__(128)
dspark_draft_block_sm107_kernel(const uint8_t* __restrict__ x, const uint8_t* __restrict__ weight,
                                const float* __restrict__ freqs, uint8_t* __restrict__ out, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = row / BLOCK_SIZE;
  const int b = row - g * BLOCK_SIZE;
  __shared__ float s_warp[4];

  const uint2 wv = ldg_ro_u2(weight + tid * 8);  // the norm weight: static, before the wait
#if USE_PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  float4 fq = make_float4(0.f, 0.f, 0.f, 0.f);
  if (tid >= 112) {  // columns 448..511: pairs 2(t - 112), 2(t - 112) + 1
    fq = ldg_f4(freqs + (int64_t)row * 64 + (tid - 112) * 4);
  }
  if (BLOCK_SIZE < 8 && b == 0) {
    uint8_t* pad = out + ((int64_t)g * 8 + BLOCK_SIZE) * 1024;
#pragma unroll
    for (int c = tid; c < (8 - BLOCK_SIZE) * 32; c += 128) {
      stg_zero_v8_na(pad + c * 32);
    }
  }
  const uint2 xv = ldg_u2(x + (int64_t)row * 1024 + tid * 8);
  const float v0 = b2_lo(xv.x), v1 = b2_hi(xv.x), v2 = b2_lo(xv.y), v3 = b2_hi(xv.y);
  float sq = fma_rn(v0, v0, 0.0f);
  sq = fma_rn(v1, v1, sq);
  sq = fma_rn(v2, v2, sq);
  sq = fma_rn(v3, v3, sq);
  sq = warp_reduce_sum(sq);
  if (lane == 0) s_warp[warp] = sq;
  __syncthreads();
  const float total = add_rn(add_rn(s_warp[0], s_warp[1]), add_rn(s_warp[2], s_warp[3]));
  const float inv_rms = rsqrt_approx(fma_rn(total, 1.0f / 512.0f, eps));
  uint32_t o0, o1;
  if (tid < 112) {
    o0 = norm_pair(xv.x, wv.x, inv_rms);
    o1 = norm_pair(xv.y, wv.y, inv_rms);
  } else {
    o0 = norm_rope_pair(xv.x, wv.x, inv_rms, fq.x, fq.y);
    o1 = norm_rope_pair(xv.y, wv.y, inv_rms, fq.z, fq.w);
  }
  stg_u2(out + ((int64_t)g * 8 + b) * 1024 + tid * 8, o0, o1);
#if USE_PDL
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
"""

_LOCK = threading.Lock()
_KERNELS: dict = {}
_LOGGED: set = set()


def _build(device_index: int, block: int, use_pdl: bool) -> tuple:
    """The (module, function) of one NVRTC build; a failed build raises."""
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    err, prog = nvrtc.nvrtcCreateProgram(_SRC.encode(), b"dspark_draft_block_sm107.cu", 0, [], [])
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError(f"nvrtcCreateProgram failed: {err}")
    opts = [
        b"--gpu-architecture=sm_107a",
        b"--std=c++17",
        b"--fmad=false",
        f"-DBLOCK_SIZE={block}".encode(),
        f"-DUSE_PDL={int(use_pdl)}".encode(),
    ]
    try:
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, lsz = nvrtc.nvrtcGetProgramLogSize(prog)
            log = bytearray(lsz)
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(f"NVRTC compile failed: {log.decode(errors='replace')}")
        _, sz = nvrtc.nvrtcGetCUBINSize(prog)
        cubin = bytearray(sz)
        nvrtc.nvrtcGetCUBIN(prog, cubin)
    finally:
        nvrtc.nvrtcDestroyProgram(prog)
    with torch.cuda.device(device_index):
        err, mod = cu.cuModuleLoadData(bytes(cubin))
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleLoadData failed: {err}")
        err, fn = cu.cuModuleGetFunction(mod, b"dspark_draft_block_sm107_kernel")
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuModuleGetFunction failed: {err}")
    return mod, fn


def _get_kernel(device_index: int, block: int, use_pdl: bool) -> tuple:
    """The build of these settings, made by its first eager call (the warm-up, on every rank); a failed build raises,
    and so does a CUDA-graph capture before that call."""
    key = (device_index, block, use_pdl)
    kern = _KERNELS.get(key)
    if kern is not None:
        return kern
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"dspark_draft_block_sm107: no kernel {key} in a CUDA-graph capture; an eager call builds it"
        )
    with _LOCK:
        kern = _KERNELS.get(key)
        if kern is None:
            kern = _KERNELS[key] = _build(device_index, block, use_pdl)
    return kern


def dspark_draft_block_sm107(
    x: torch.Tensor, weight: torch.Tensor, freqs: torch.Tensor, eps: float
) -> Optional[torch.Tensor]:
    """``cute_dsl_dspark_rmsnorm_rope_draft_block`` on the SM107 NVRTC kernel (``[G, block, 512]`` -> ``[G, 8, 512]``),
    or None where it does not apply (the caller runs the CuTe DSL op); a misaligned operand raises."""
    if get_sm_version() != 107:
        return None
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() == 3
        and x.shape[0] > 0
        and 1 <= x.shape[1] <= STORAGE
        and x.shape[2] == HEAD_DIM
        and x.is_contiguous()
        and weight.dtype == torch.bfloat16
        and tuple(weight.shape) == (HEAD_DIM,)
        and weight.is_contiguous()
        and weight.device == x.device
        and freqs.dtype == torch.float32
        and tuple(freqs.shape) == (x.shape[0] * x.shape[1], ROPE_DIM // 2, 2)
        and freqs.is_contiguous()
        and freqs.device == x.device
    ):
        return None

    g, block = int(x.shape[0]), int(x.shape[1])
    use_pdl = _ENABLE_PDL
    kern = _get_kernel(x.device.index, block, use_pdl)
    out = torch.empty((g, STORAGE, HEAD_DIM), dtype=torch.bfloat16, device=x.device)
    # Allocations and row views of them are aligned, so a misaligned operand is a caller error, not a kernel choice.
    for name, t, align in (
        ("x", x, 8),
        ("weight", weight, 8),
        ("freqs", freqs, 16),
        ("out", out, 32),
    ):
        if t.data_ptr() % align:
            raise ValueError(f"dspark_draft_block_sm107: {name} is not {align}-byte aligned")
    from cuda.bindings import driver as cu

    args = [
        ctypes.c_uint64(x.data_ptr()),
        ctypes.c_uint64(weight.data_ptr()),
        ctypes.c_uint64(freqs.data_ptr()),
        ctypes.c_uint64(out.data_ptr()),
        ctypes.c_float(float(eps)),
    ]
    ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    cfg = cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = g * block, 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 128, 1, 1
    cfg.sharedMemBytes = 0
    cfg.hStream = cu.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    if use_pdl:
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        cfg.attrs = [attr]
        cfg.numAttrs = 1
    else:
        cfg.numAttrs = 0
    (err,) = cu.cuLaunchKernelEx(cfg, kern[1], ctypes.addressof(ptrs), 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"dspark_draft_block_sm107 launch failed: {err}")
    if block not in _LOGGED:
        _LOGGED.add(block)
        logger.info(
            f"DSpark draft block ({g} x {block} rows): the SM107 NVRTC RMSNorm/RoPE kernel (pdl={int(use_pdl)}; "
            "draft-only)"
        )
    return out
