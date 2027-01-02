# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 LDG.256 BF16 low-M router GEMM (NVRTC) of the tep16 one-request decode; with the keys it also writes the
routing fold's per-(row, expert) score and ordered ``score + bias`` bits and bumps the layer's call generation."""

from __future__ import annotations

import ctypes
import functools
import os
import threading

import torch

K_EXTENT = 5120
MAX_ROWS = 8


@functools.lru_cache(maxsize=1)
def _cuda_home() -> str:
    return os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"


_SRC = r"""
#include <cuda_bf16.h>

#define K_EXTENT 5120
#define K_WARPS 16
#define THREADS (32 * K_WARPS)
#define CHUNK 64
#define CHUNKS (K_EXTENT / (CHUNK * K_WARPS))
#ifndef MAX_ROWS
#define MAX_ROWS 8
#endif
#define ROW_TILES ((MAX_ROWS + 15) / 16)
#define RED_ROWS (ROW_TILES * 16)
#define COLS 8
#define RED_STRIDE (COLS + 1)
#define RED_WARP_STRIDE (RED_ROWS * RED_STRIDE)
#ifndef OUT_FP32
#define OUT_FP32 1
#endif
#ifndef KEYS
#define KEYS 0
#endif

__device__ __forceinline__ void ld_cs_v8(const void* p, uint4& a, uint4& b) {
  asm volatile("ld.global.cs.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w), "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
               : "l"(p));
}
__device__ __forceinline__ void ld_ca_v8(const void* p, uint4& a, uint4& b) {
  asm volatile("ld.global.ca.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w), "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
               : "l"(p));
}
__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float add_rn(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

#if KEYS
// the route's per-element math (dsv4_route_one.py, verbatim): the routing fold's keys
namespace route {
__device__ __forceinline__ int ordered_bits(float v) {
  const int bits = __float_as_int(v);
  return bits < 0 ? (bits ^ 0x7FFFFFFF) : bits;
}
__device__ __forceinline__ float route_score(float l) {
  float s;
  asm("{\n\t"
      ".reg .pred p1, p2, p3, p4;\n\t"
      ".reg .b32 c1, c2, c3, c4, c5, c6, t5, t6, t9, t10, t11, t13, t15, t16, t17, e, t19, t20, t21, t22, t23, t26;\n\t"
      ".reg .b32 t27, t28, t29, t32, t34, t36, t38, t40, t42, t44, t46, t47, t48, lp, t51, t52, t53, sp;\n\t"
      "mov.b32 c1, 0f3F000000;\n\t"
      "mov.b32 c2, 0f3BBB989D;\n\t"
      "fma.rn.ftz.f32 t5, %1, c2, c1;\n\t"
      "cvt.ftz.sat.f32.f32 t6, t5;\n\t"
      "mov.b32 c3, 0f4B400001;\n\t"
      "mov.b32 c4, 0f437C0000;\n\t"
      "fma.rm.ftz.f32 t9, t6, c4, c3;\n\t"
      "add.rn.ftz.f32 t10, t9, 0fCB40007F;\n\t"
      "neg.ftz.f32 t11, t10;\n\t"
      "mov.b32 c5, 0f3FB8AA3B;\n\t"
      "fma.rn.ftz.f32 t13, %1, c5, t11;\n\t"
      "mov.b32 c6, 0f32A57060;\n\t"
      "fma.rn.ftz.f32 t15, %1, c6, t13;\n\t"
      "shl.b32 t16, t9, 23;\n\t"
      "ex2.approx.ftz.f32 t17, t15;\n\t"
      "mul.rn.ftz.f32 e, t17, t16;\n\t"
      "mov.b32 c1, 0f3F800000;\n\t"
      "add.rz.ftz.f32 t19, e, c1;\n\t"
      "add.s32 t20, t19, -1061158912;\n\t"
      "and.b32 t21, t20, -8388608;\n\t"
      "sub.s32 t22, e, t21;\n\t"
      "sub.s32 t23, 1082130432, t21;\n\t"
      "mov.b32 c1, 0fBF800000;\n\t"
      "mov.b32 c2, 0f3E800000;\n\t"
      "fma.rn.ftz.f32 t26, c2, t23, c1;\n\t"
      "add.rn.ftz.f32 t27, t26, t22;\n\t"
      "cvt.rn.f32.s32 t28, t21;\n\t"
      "mul.rn.ftz.f32 t29, t28, 0f34000000;\n\t"
      "mov.b32 c1, 0f3DD80012;\n\t"
      "mov.b32 c2, 0fBD39BF78;\n\t"
      "fma.rn.ftz.f32 t32, c2, t27, c1;\n\t"
      "mov.b32 c1, 0fBE0778E0;\n\t"
      "fma.rn.ftz.f32 t34, t32, t27, c1;\n\t"
      "mov.b32 c1, 0f3E146475;\n\t"
      "fma.rn.ftz.f32 t36, t34, t27, c1;\n\t"
      "mov.b32 c1, 0fBE2A68DD;\n\t"
      "fma.rn.ftz.f32 t38, t36, t27, c1;\n\t"
      "mov.b32 c1, 0f3E4CAF9E;\n\t"
      "fma.rn.ftz.f32 t40, t38, t27, c1;\n\t"
      "mov.b32 c1, 0fBE800042;\n\t"
      "fma.rn.ftz.f32 t42, t40, t27, c1;\n\t"
      "mov.b32 c1, 0f3EAAAAE6;\n\t"
      "fma.rn.ftz.f32 t44, t42, t27, c1;\n\t"
      "mov.b32 c1, 0fBF000000;\n\t"
      "fma.rn.ftz.f32 t46, t44, t27, c1;\n\t"
      "mul.rn.ftz.f32 t47, t27, t46;\n\t"
      "fma.rn.ftz.f32 t48, t47, t27, t27;\n\t"
      "mov.b32 c1, 0f3F317218;\n\t"
      "fma.rn.ftz.f32 lp, t29, c1, t48;\n\t"
      "setp.lt.u32 p2, e, 2139095040;\n\t"
      "setp.gt.s32 p3, e, -1082130432;\n\t"
      "mov.b32 c1, 0f7F800000;\n\t"
      "fma.rn.ftz.f32 t51, e, c1, c1;\n\t"
      "selp.f32 t52, t51, lp, p3;\n\t"
      "setp.eq.ftz.f32 p4, e, 0f00000000;\n\t"
      "selp.f32 t53, 0f80000000, t52, p4;\n\t"
      "selp.f32 lp, lp, t53, p2;\n\t"
      "setp.gt.ftz.f32 p1, %1, 0f41A00000;\n\t"
      "selp.f32 sp, %1, lp, p1;\n\t"
      "sqrt.rn.f32 %0, sp;\n\t"
      "}"
      : "=f"(s)
      : "f"(l));
  return s;
}

}  // namespace route
#endif

extern "C" __global__ void __launch_bounds__(THREADS, 1) bf16_lowm_v256_k5120(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    void* __restrict__ out,
    long long stride_x, int m, int n
#if KEYS
    , const float* __restrict__ bias, float* __restrict__ sc_out, int* __restrict__ hi_out, int* __restrict__ gen
#endif
    ) {
  __shared__ float s_red[K_WARPS * RED_WARP_STRIDE];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r = lane >> 2, q = lane & 3;
  const int n0 = blockIdx.x * COLS;
  const int k_warp0 = warp * (CHUNKS * CHUNK);

  unsigned wreg[CHUNKS][8];
  const int brow = n0 + r;
#pragma unroll
  for (int c = 0; c < CHUNKS; ++c) {
    const int k0 = k_warp0 + c * CHUNK + 16 * q;
    uint4 a, b;
    ld_cs_v8(weight + (long long)brow * K_EXTENT + k0, a, b);
    wreg[c][0] = a.x; wreg[c][1] = a.y; wreg[c][2] = a.z; wreg[c][3] = a.w;
    wreg[c][4] = b.x; wreg[c][5] = b.y; wreg[c][6] = b.z; wreg[c][7] = b.w;
  }
#if KEYS
  const float my_bias = bias[n0 + (tid % COLS)];  // static: before the dependency wait
#endif
#if USE_PDL
#if RELEASE_AFTER_WAIT
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#else
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
#endif
#if KEYS
  // the routing fold's per-layer call generation (moe_route_fold): one writer; the folded FC1 / FC2 read it after
  // this grid completes (FC1's wait) and compare the FC1 writer's flag with it
  if (blockIdx.x == 0 && tid == 0) gen[0] = gen[0] + 1;
#endif

  float acc[ROW_TILES][4];
#pragma unroll
  for (int t = 0; t < ROW_TILES; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
#pragma unroll
  for (int c = 0; c < CHUNKS; ++c) {
    const int ka = k_warp0 + c * CHUNK + 16 * q;
#pragma unroll
    for (int t = 0; t < ROW_TILES; ++t) {
      const int rlo = 16 * t + r, rhi = rlo + 8;
      uint4 lo0 = {0u, 0u, 0u, 0u}, lo1 = {0u, 0u, 0u, 0u};
      uint4 hi0 = {0u, 0u, 0u, 0u}, hi1 = {0u, 0u, 0u, 0u};
      if (rlo < m) ld_ca_v8(x + (long long)rlo * stride_x + ka, lo0, lo1);
      if (16 * t + 8 < MAX_ROWS && rhi < m) ld_ca_v8(x + (long long)rhi * stride_x + ka, hi0, hi1);
      mma_m16n8k16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], lo0.x, hi0.x, lo0.y, hi0.y, wreg[c][0], wreg[c][1]);
      mma_m16n8k16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], lo0.z, hi0.z, lo0.w, hi0.w, wreg[c][2], wreg[c][3]);
      mma_m16n8k16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], lo1.x, hi1.x, lo1.y, hi1.y, wreg[c][4], wreg[c][5]);
      mma_m16n8k16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], lo1.z, hi1.z, lo1.w, hi1.w, wreg[c][6], wreg[c][7]);
    }
  }
  float* const my_red = s_red + warp * RED_WARP_STRIDE;
#pragma unroll
  for (int t = 0; t < ROW_TILES; ++t) {
    const int rlo = 16 * t + r, rhi = rlo + 8;
    const int c0 = 2 * q;
    my_red[rlo * RED_STRIDE + c0] = acc[t][0];
    my_red[rlo * RED_STRIDE + c0 + 1] = acc[t][1];
    if (16 * t + 8 < MAX_ROWS) {
      my_red[rhi * RED_STRIDE + c0] = acc[t][2];
      my_red[rhi * RED_STRIDE + c0 + 1] = acc[t][3];
    }
  }
  __syncthreads();
  for (int idx = tid; idx < m * COLS; idx += THREADS) {
    const int row = idx / COLS;
    const int col = idx % COLS;
    const float* p = s_red + row * RED_STRIDE + col;
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < K_WARPS; ++w) sum = add_rn(sum, p[w * RED_WARP_STRIDE]);
#if OUT_FP32
    reinterpret_cast<float*>(out)[(long long)row * n + (n0 + col)] = sum;
#if KEYS
    {
      const float sc = route::route_score(sum);
      sc_out[(long long)row * n + (n0 + col)] = sc;
      hi_out[(long long)row * n + (n0 + col)] = route::ordered_bits(add_rn(sc, my_bias));
    }
#endif
#else
    reinterpret_cast<__nv_bfloat16*>(out)[(long long)row * n + (n0 + col)] = __float2bfloat16_rn(sum);
#endif
  }
}
"""


class _Kernel:
    def __init__(
        self,
        device_index: int,
        pdl: bool,
        release_after_wait: bool,
        max_rows: int,
        out_fp32: bool,
        keys: bool = False,
    ):
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        self._cu = cu
        self.pdl = pdl
        cuda_home = _cuda_home()
        major, minor = torch.cuda.get_device_capability(device_index)
        opts = [
            f"--gpu-architecture=sm_{major}{minor}a".encode(),
            b"-std=c++17",
            f"--include-path={cuda_home}/include".encode(),
            f"-DMAX_ROWS={max_rows}".encode(),
            f"-DOUT_FP32={1 if out_fp32 else 0}".encode(),
            f"-DUSE_PDL={1 if pdl else 0}".encode(),
            f"-DRELEASE_AFTER_WAIT={1 if release_after_wait else 0}".encode(),
            f"-DKEYS={1 if keys else 0}".encode(),
        ]
        err, prog = nvrtc.nvrtcCreateProgram(_SRC.encode(), b"router_v256_sm107.cu", 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"nvrtcCreateProgram failed: {err}")
        try:
            (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                _, lsz = nvrtc.nvrtcGetProgramLogSize(prog)
                log = bytearray(lsz)
                nvrtc.nvrtcGetProgramLog(prog, log)
                raise RuntimeError(f"NVRTC compile failed: {log.decode(errors='replace')}")
            _, sz = nvrtc.nvrtcGetCUBINSize(prog)
            buf = bytearray(sz)
            nvrtc.nvrtcGetCUBIN(prog, buf)
            cubin = bytes(buf)
        finally:
            nvrtc.nvrtcDestroyProgram(prog)
        with torch.cuda.device(device_index):
            err, self.mod = cu.cuModuleLoadData(cubin)
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuModuleLoadData failed: {err}")
            err, self.fn = cu.cuModuleGetFunction(self.mod, b"bf16_lowm_v256_k5120")
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuModuleGetFunction failed: {err}")
            _, self.regs = cu.cuFuncGetAttribute(
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, self.fn
            )
            _, self.lmem = cu.cuFuncGetAttribute(
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.fn
            )

    def launch(self, grid: int, args) -> None:
        cu = self._cu
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 512, 1, 1
        cfg.sharedMemBytes = 0
        cfg.hStream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
        if self.pdl:
            attr = cu.CUlaunchAttribute()
            attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            attr.value.programmaticStreamSerializationAllowed = 1
            cfg.attrs = [attr]
            cfg.numAttrs = 1
        else:
            cfg.numAttrs = 0
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        (err,) = cu.cuLaunchKernelEx(cfg, self.fn, ctypes.addressof(ptrs), 0)
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"router_v256_sm107 launch failed: {err}")


_KERNELS: dict = {}
_LOCK = threading.Lock()


def _kernel(device_index: int, pdl: bool) -> _Kernel:
    key = (device_index, bool(pdl), False, MAX_ROWS, True, True)
    kern = _KERNELS.get(key)
    if kern is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("compile the router keys kernel before CUDA graph capture")
        with _LOCK:
            kern = _KERNELS.get(key)
            if kern is None:
                kern = _Kernel(*key)
                _KERNELS[key] = kern
    return kern


def router_keys_fits(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether the kernel takes these operands (shapes, dtypes, 32-byte aligned contiguous rows)."""
    return (
        x.dim() == 2
        and weight.dim() == 2
        and x.shape[1] == K_EXTENT
        and weight.shape[1] == K_EXTENT
        and 0 < x.shape[0] <= MAX_ROWS
        and weight.shape[0] % 8 == 0
        and x.dtype == weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 32 == 0
        and weight.data_ptr() % 32 == 0
    )


def router_keys(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, gen: torch.Tensor, *, pdl: bool
) -> tuple:
    """``(logits [M, N] fp32, scores [M, N] fp32, keys [M, N] int32)``; ``gen`` (int32, one element) gets +1."""
    m, n = x.shape[0], weight.shape[0]
    kern = _kernel(x.device.index, pdl)
    logits = torch.empty((m, n), dtype=torch.float32, device=x.device)
    scores = torch.empty((m, n), dtype=torch.float32, device=x.device)
    keys = torch.empty((m, n), dtype=torch.int32, device=x.device)
    kern.launch(
        n // 8,
        [
            ctypes.c_uint64(x.data_ptr()),
            ctypes.c_uint64(weight.data_ptr()),
            ctypes.c_uint64(logits.data_ptr()),
            ctypes.c_int64(x.stride(0)),
            ctypes.c_int32(m),
            ctypes.c_int32(n),
            ctypes.c_uint64(bias.data_ptr()),
            ctypes.c_uint64(scores.data_ptr()),
            ctypes.c_uint64(keys.data_ptr()),
            ctypes.c_uint64(gen.data_ptr()),
        ],
    )
    return logits, scores, keys
