# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 NVRTC shared expert over a column range of the decode piece: gate | up with SwiGLU, then down."""

from __future__ import annotations

import ctypes
import struct
import threading
from typing import Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

#: The row counts it serves (an op shape boundary: one request with five drafts).
ROWS = (6,)
HIDDEN = 5120
W13_K_WARPS = 20  # 256 K columns per warp
W2_N_TILES = 16  # 8-column MMA tiles per CTA: 128 output columns
_ENABLE_PDL = get_env_enable_pdl()

_COMMON_SRC = r"""
typedef unsigned short bf16_t;
typedef unsigned char u8_t;
typedef unsigned int u32_t;
typedef long long i64_t;

__device__ __forceinline__ void fp8x4_to_bf16x4_s2(u32_t x, u32_t s2, u32_t& o0, u32_t& o1) {
  asm("{\n\t"
      ".reg .b16 lo, hi;\n\t"
      "mov.b32 {lo, hi}, %2;\n\t"
      "cvt.rn.bf16x2.e4m3x2 %0, lo;\n\t"
      "cvt.rn.bf16x2.e4m3x2 %1, hi;\n\t"
      "mul.rn.bf16x2 %0, %0, %3;\n\t"
      "mul.rn.bf16x2 %1, %1, %3;\n\t"
      "}"
      : "=r"(o0), "=r"(o1) : "r"(x), "r"(s2));
}

__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    u32_t a0, u32_t a1, u32_t a2, u32_t a3, u32_t b0, u32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float f_add(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ u32_t pack_bf16x2(float lo, float hi) {
  u32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
"""

_W13_SRC = (
    _COMMON_SRC
    + r"""
#define CHUNK 64
#define GROUP 32
#define COLS 8
#define CHUNKS_PER_WARP (K_EXTENT / (K_WARPS * CHUNK))
#define BLOCK_THREADS (32 * K_WARPS)
#define RED_STRIDE (COLS + 1)
#define SCALE_K (K_EXTENT / GROUP)

__device__ __forceinline__ void ld_cs_v4(const void* p, u32_t& a, u32_t& b, u32_t& c, u32_t& d) {
  asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(p));
}

__device__ __forceinline__ u32_t ld_nc_u32(const void* p) {
  u32_t r;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}

__device__ __forceinline__ void ld_ca_v8(
    const void* p,
    u32_t& r0, u32_t& r1, u32_t& r2, u32_t& r3,
    u32_t& r4, u32_t& r5, u32_t& r6, u32_t& r7) {
  asm volatile("ld.global.ca.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
                 "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7) : "l"(p));
}

__device__ __forceinline__ u32_t swiglu_bf16x2(u32_t gate, u32_t up) {
  u32_t out;
  asm("{\n\t"
      ".reg .b16 g0, g1, u0, u1;\n\t"
      ".reg .b32 lim, gm;\n\t"
      ".reg .f32 a0, a1, b0, b1, t0, t1, s0, s1, one;\n\t"
      "mov.b32 lim, " LIMIT_BF16X2_STR ";\n\t"
      "min.bf16x2 gm, %1, lim;\n\t"
      "mov.b32 {g0, g1}, gm;\n\t"
      "mov.b32 {u0, u1}, %2;\n\t"
      "cvt.f32.bf16 a0, g0;\n\t"
      "cvt.f32.bf16 a1, g1;\n\t"
      "cvt.f32.bf16 b0, u0;\n\t"
      "cvt.f32.bf16 b1, u1;\n\t"
      "min.xorsign.abs.f32 b0, b0, " LIMIT_F32_STR ";\n\t"
      "min.xorsign.abs.f32 b1, b1, " LIMIT_F32_STR ";\n\t"
      "mul.f32 t0, a0, 0fBFB8AA3B;\n\t"
      "mul.f32 t1, a1, 0fBFB8AA3B;\n\t"
      "ex2.approx.f32 t0, t0;\n\t"
      "ex2.approx.f32 t1, t1;\n\t"
      "add.f32 t0, t0, 0f3F800000;\n\t"
      "add.f32 t1, t1, 0f3F800000;\n\t"
      "mov.f32 one, 0f3F800000;\n\t"
      "div.full.f32 s0, one, t0;\n\t"
      "div.full.f32 s1, one, t1;\n\t"
      "mul.f32 s0, a0, s0;\n\t"
      "mul.f32 s1, a1, s1;\n\t"
      "add.f32 b0, b0, 0f00000000;\n\t"
      "add.f32 b1, b1, 0f00000000;\n\t"
      "mul.f32 s0, b0, s0;\n\t"
      "mul.f32 s1, b1, s1;\n\t"
      "cvt.rn.bf16x2.f32 %0, s1, s0;\n\t"
      "}"
      : "=r"(out) : "r"(gate), "r"(up));
  return out;
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, 1)
shared_expert_split_w13_kernel(
    const bf16_t* __restrict__ gA,
    const u8_t*   __restrict__ gB,
    const u8_t*   __restrict__ gS,
    bf16_t*       __restrict__ gC,
    int g_row_off,
    int u_row_off,
    int i_out) {
  const int tid = threadIdx.x;
  const int kw = tid >> 5;
  const int lane = tid & 31;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int n0 = blockIdx.x * COLS;
  const int k_warp0 = kw * (CHUNKS_PER_WARP * CHUNK);
  const u32_t q_shift = (u32_t)((q >> 1) * 8);

  __shared__ __align__(16) float red_g[K_WARPS][M_ROWS][RED_STRIDE];
  __shared__ __align__(16) float red_u[K_WARPS][M_ROWS][RED_STRIDE];

  u32_t bg_raw[CHUNKS_PER_WARP][4];
  u32_t bu_raw[CHUNKS_PER_WARP][4];
  u32_t sg_reg[CHUNKS_PER_WARP];
  u32_t su_reg[CHUNKS_PER_WARP];

  {
    const int g_row = g_row_off + n0 + r;
    const int u_row = u_row_off + n0 + r;
    const u8_t* bg_ptr = gB + (i64_t)g_row * K_EXTENT + k_warp0 + 16 * q;
    const u8_t* bu_ptr = gB + (i64_t)u_row * K_EXTENT + k_warp0 + 16 * q;
    const u8_t* sg_ptr = gS + (i64_t)g_row * SCALE_K + (k_warp0 >> 5);
    const u8_t* su_ptr = gS + (i64_t)u_row * SCALE_K + (k_warp0 >> 5);
#pragma unroll
    for (int p = 0; p < CHUNKS_PER_WARP / 2; ++p) {
      const int c0 = 2 * p;
      const int c1 = 2 * p + 1;
      ld_cs_v4(bg_ptr + c0 * CHUNK, bg_raw[c0][0], bg_raw[c0][1], bg_raw[c0][2], bg_raw[c0][3]);
      ld_cs_v4(bg_ptr + c1 * CHUNK, bg_raw[c1][0], bg_raw[c1][1], bg_raw[c1][2], bg_raw[c1][3]);
      ld_cs_v4(bu_ptr + c0 * CHUNK, bu_raw[c0][0], bu_raw[c0][1], bu_raw[c0][2], bu_raw[c0][3]);
      ld_cs_v4(bu_ptr + c1 * CHUNK, bu_raw[c1][0], bu_raw[c1][1], bu_raw[c1][2], bu_raw[c1][3]);
      // a scale per 32 K columns: four scale bytes cover this warp's chunks c0 and c1
      const u32_t wg4 = ld_nc_u32(sg_ptr + p * 4);
      const u32_t sg0 = ((wg4 >> q_shift) & 0xFFu) << 23;
      const u32_t sg1 = ((wg4 >> (q_shift + 16u)) & 0xFFu) << 23;
      sg_reg[c0] = sg0 | (sg0 >> 16);
      sg_reg[c1] = sg1 | (sg1 >> 16);
      const u32_t wu4 = ld_nc_u32(su_ptr + p * 4);
      const u32_t su0 = ((wu4 >> q_shift) & 0xFFu) << 23;
      const u32_t su1 = ((wu4 >> (q_shift + 16u)) & 0xFFu) << 23;
      su_reg[c0] = su0 | (su0 >> 16);
      su_reg[c1] = su1 | (su1 >> 16);
    }
  }

#if USE_PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  const bool row_valid = (r < M_ROWS);
  const bf16_t* a_base = gA + (i64_t)(row_valid ? r : 0) * K_EXTENT + k_warp0 + 16 * q;

  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
  for (int c = 0; c < CHUNKS_PER_WARP; ++c) {
    u32_t a_vec[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (row_valid) {
      ld_ca_v8(a_base + c * CHUNK,
               a_vec[0], a_vec[1], a_vec[2], a_vec[3], a_vec[4], a_vec[5], a_vec[6], a_vec[7]);
    }
    u32_t wg[8], wu[8];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      fp8x4_to_bf16x4_s2(bg_raw[c][w], sg_reg[c], wg[2 * w], wg[2 * w + 1]);
      fp8x4_to_bf16x4_s2(bu_raw[c][w], su_reg[c], wu[2 * w], wu[2 * w + 1]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      mma_m16n8k16(acc0, acc1, acc2, acc3,
                   wg[2 * j], wu[2 * j], wg[2 * j + 1], wu[2 * j + 1],
                   a_vec[2 * j], a_vec[2 * j + 1]);
    }
  }

  if (2 * q < M_ROWS) {
    red_g[kw][2 * q][r] = acc0;
    red_u[kw][2 * q][r] = acc2;
  }
  if (2 * q + 1 < M_ROWS) {
    red_g[kw][2 * q + 1][r] = acc1;
    red_u[kw][2 * q + 1][r] = acc3;
  }
  __syncthreads();

  constexpr int HALF_COLS = COLS / 2;
  for (int idx = tid; idx < M_ROWS * HALF_COLS; idx += BLOCK_THREADS) {
    const int row = idx / HALF_COLS;
    const int col2 = 2 * (idx % HALF_COLS);
    float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
#pragma unroll
    for (int w = 0; w < K_WARPS; ++w) {
      g0 = f_add(g0, red_g[w][row][col2]);
      g1 = f_add(g1, red_g[w][row][col2 + 1]);
      u0 = f_add(u0, red_u[w][row][col2]);
      u1 = f_add(u1, red_u[w][row][col2 + 1]);
    }
    const u32_t out_bf2 = swiglu_bf16x2(pack_bf16x2(g0, g1), pack_bf16x2(u0, u1));
    asm volatile("st.global.b32 [%0], %1;"
                 :: "l"(gC + (i64_t)row * i_out + (n0 + col2)), "r"(out_bf2) : "memory");
  }
}
"""
)

_W2_SRC = (
    _COMMON_SRC
    + r"""
#define CHUNK 32
#define N_TILE 8
#define COLS (N_TILE * N_TILES)
#define CHUNKS_PER_WARP (K_EXTENT / (K_WARPS * CHUNK))
#define BLOCK_THREADS (32 * K_WARPS)
#define RED_STRIDE (COLS + 1)

__device__ __forceinline__ void ld_cs_v2(const void* p, u32_t& a, u32_t& b) {
  asm volatile("ld.global.cs.v2.b32 {%0,%1}, [%2];" : "=r"(a), "=r"(b) : "l"(p));
}

__device__ __forceinline__ u32_t ld_nc_u8(const void* p) {
  u32_t r;
  asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}

__device__ __forceinline__ void ld_ca_v4(const void* p, u32_t& r0, u32_t& r1, u32_t& r2, u32_t& r3) {
  asm volatile("ld.global.ca.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "l"(p));
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, 1)
shared_expert_split_w2_kernel(
    const bf16_t* __restrict__ gA,
    const u8_t*   __restrict__ gB,
    const u8_t*   __restrict__ gS,
    bf16_t*       __restrict__ gC,
    int n_total,
    int k_col_off,
    int w2_k_stride,
    int s2_k_stride) {
  const int tid = threadIdx.x;
  const int kw = tid >> 5;
  const int lane = tid & 31;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int n0 = blockIdx.x * COLS;
  const int k_warp0 = kw * (CHUNKS_PER_WARP * CHUNK);
  const int s_col_base = (k_col_off + k_warp0) >> 5;

  __shared__ __align__(16) float red[K_WARPS][M_ROWS][RED_STRIDE];

  u32_t b_raw[N_TILES][CHUNKS_PER_WARP][2];
  u32_t s2_reg[N_TILES][CHUNKS_PER_WARP];

#pragma unroll
  for (int nt = 0; nt < N_TILES; ++nt) {
    const int b_row = n0 + N_TILE * nt + r;
    const u8_t* brow_ptr = gB + (i64_t)b_row * w2_k_stride + k_col_off + k_warp0 + 8 * q;
    const u8_t* srow_ptr = gS + (i64_t)b_row * s2_k_stride + s_col_base;
#pragma unroll
    for (int c = 0; c < CHUNKS_PER_WARP; ++c) {
      ld_cs_v2(brow_ptr + c * CHUNK, b_raw[nt][c][0], b_raw[nt][c][1]);
      const u32_t sb = (ld_nc_u8(srow_ptr + c) & 0xFFu) << 23;
      s2_reg[nt][c] = sb | (sb >> 16);
    }
  }

#if USE_PDL
#if !RELEASE_AT_EXIT
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  const bool row_valid = (r < M_ROWS);
  const bf16_t* a_base = gA + (i64_t)(row_valid ? r : 0) * K_EXTENT + k_warp0 + 8 * q;
  u32_t a_reg[CHUNKS_PER_WARP][4];
#pragma unroll
  for (int c = 0; c < CHUNKS_PER_WARP; ++c) {
    if (row_valid) {
      ld_ca_v4(a_base + c * CHUNK, a_reg[c][0], a_reg[c][1], a_reg[c][2], a_reg[c][3]);
    } else {
      a_reg[c][0] = 0; a_reg[c][1] = 0; a_reg[c][2] = 0; a_reg[c][3] = 0;
    }
  }

  float acc[N_TILES / 2][4];
#pragma unroll
  for (int tp = 0; tp < N_TILES / 2; ++tp) {
    acc[tp][0] = 0.f; acc[tp][1] = 0.f; acc[tp][2] = 0.f; acc[tp][3] = 0.f;
  }

#pragma unroll
  for (int c = 0; c < CHUNKS_PER_WARP; ++c) {
#pragma unroll
    for (int tp = 0; tp < N_TILES / 2; ++tp) {
      u32_t wa[4], wb[4];
      fp8x4_to_bf16x4_s2(b_raw[2 * tp][c][0],     s2_reg[2 * tp][c],     wa[0], wa[1]);
      fp8x4_to_bf16x4_s2(b_raw[2 * tp][c][1],     s2_reg[2 * tp][c],     wa[2], wa[3]);
      fp8x4_to_bf16x4_s2(b_raw[2 * tp + 1][c][0], s2_reg[2 * tp + 1][c], wb[0], wb[1]);
      fp8x4_to_bf16x4_s2(b_raw[2 * tp + 1][c][1], s2_reg[2 * tp + 1][c], wb[2], wb[3]);
      mma_m16n8k16(acc[tp][0], acc[tp][1], acc[tp][2], acc[tp][3],
                   wa[0], wb[0], wa[1], wb[1], a_reg[c][0], a_reg[c][1]);
      mma_m16n8k16(acc[tp][0], acc[tp][1], acc[tp][2], acc[tp][3],
                   wa[2], wb[2], wa[3], wb[3], a_reg[c][2], a_reg[c][3]);
    }
  }

#pragma unroll
  for (int tp = 0; tp < N_TILES / 2; ++tp) {
    const int col0 = 16 * tp + r;
    if (2 * q < M_ROWS) {
      red[kw][2 * q][col0]     = acc[tp][0];
      red[kw][2 * q][col0 + 8] = acc[tp][2];
    }
    if (2 * q + 1 < M_ROWS) {
      red[kw][2 * q + 1][col0]     = acc[tp][1];
      red[kw][2 * q + 1][col0 + 8] = acc[tp][3];
    }
  }
  __syncthreads();

  constexpr int HALF_COLS = COLS / 2;
  for (int idx = tid; idx < M_ROWS * HALF_COLS; idx += BLOCK_THREADS) {
    const int row = idx / HALF_COLS;
    const int col2 = 2 * (idx % HALF_COLS);
    float t0 = 0.f, t1 = 0.f;
#pragma unroll
    for (int w = 0; w < K_WARPS; ++w) {
      t0 = f_add(t0, red[w][row][col2]);
      t1 = f_add(t1, red[w][row][col2 + 1]);
    }
    asm volatile("st.global.b32 [%0], %1;"
                 :: "l"(gC + (i64_t)row * n_total + (n0 + col2)), "r"(pack_bf16x2(t0, t1)) : "memory");
  }
#if USE_PDL && RELEASE_AT_EXIT
  // A dependent may load the output before its own wait, and only a fence ahead of the trigger makes the stores
  // visible to it (a release at exit does not): every thread fences, then the CTA triggers.
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
"""
)


class _Kernel:
    """One NVRTC build of a source for one set of defines, loaded on one device."""

    def __init__(self, src: str, name: str, defines: dict, device_index: int) -> None:
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        self._cu = cu
        opts = [b"--gpu-architecture=sm_107a", b"--std=c++17", b"--fmad=false"]
        opts += [f"-D{k}={v}".encode() for k, v in defines.items()]
        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), f"{name}.cu".encode(), 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"nvrtcCreateProgram failed: {err}")
        try:
            (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                _, size = nvrtc.nvrtcGetProgramLogSize(prog)
                log = bytearray(size)
                nvrtc.nvrtcGetProgramLog(prog, log)
                raise RuntimeError(
                    f"NVRTC compile of {name} failed: {log.decode(errors='replace')}"
                )
            _, size = nvrtc.nvrtcGetCUBINSize(prog)
            cubin = bytearray(size)
            nvrtc.nvrtcGetCUBIN(prog, cubin)
        finally:
            nvrtc.nvrtcDestroyProgram(prog)
        with torch.cuda.device(device_index):
            err, self.mod = cu.cuModuleLoadData(bytes(cubin))
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuModuleLoadData failed: {err}")
            err, self.fn = cu.cuModuleGetFunction(self.mod, name.encode())
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuModuleGetFunction failed: {err}")

    def launch(self, grid: int, threads: int, args: list, stream: int, use_pdl: bool) -> None:
        cu = self._cu
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = threads, 1, 1
        cfg.sharedMemBytes = 0
        cfg.hStream = cu.CUstream(stream)
        if use_pdl:
            attr = cu.CUlaunchAttribute()
            attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            attr.value.programmaticStreamSerializationAllowed = 1
            cfg.attrs = [attr]
            cfg.numAttrs = 1
        else:
            cfg.numAttrs = 0
        (err,) = cu.cuLaunchKernelEx(cfg, self.fn, ctypes.addressof(ptrs), 0)
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"shared_expert_split_sm107 launch failed: {err}")


_KERNELS: dict = {}
_LOCK = threading.Lock()


def _limit_strings(limit: float) -> Tuple[str, str]:
    """The clamp as PTX FP32 and BF16-pair literals (the limit is a BF16 value)."""
    bits = struct.unpack("<I", struct.pack("<f", float(limit)))[0]
    return f'"0f{bits:08X}"', f'"0x{bits >> 16:04X}{bits >> 16:04X}"'


def _is_bf16_value(value: float) -> bool:
    return not struct.unpack("<I", struct.pack("<f", float(value)))[0] & 0xFFFF


def _key(device_index: int, rows: int, width: int, limit: float) -> tuple:
    return device_index, rows, width, struct.pack("<f", float(limit))


def shared_expert_split_sm107_fits(rows: int, hidden: int, width: int, limit: float) -> bool:
    """Whether the kernels take `rows` tokens of width `hidden` over `width` piece columns with clamp `limit`
    (shapes only, so every rank decides alike)."""
    return (
        rows in ROWS
        and hidden == HIDDEN
        and 0 < width <= 32 * 32
        and width % 32 == 0
        and limit > 0
        and _is_bf16_value(limit)
    )


def shared_expert_split_sm107_prime(device_index: int, rows: int, width: int, limit: float) -> None:
    """Compile the kernels of `rows` tokens over `width` columns, down in both release forms (load time, never under
    capture)."""
    key = _key(device_index, rows, width, limit)
    with _LOCK:
        if key in _KERNELS:
            return
        f32, bf16x2 = _limit_strings(limit)
        common = dict(M_ROWS=rows, USE_PDL=int(_ENABLE_PDL))
        w13 = _Kernel(
            _W13_SRC,
            "shared_expert_split_w13_kernel",
            dict(
                common,
                K_EXTENT=HIDDEN,
                K_WARPS=W13_K_WARPS,
                LIMIT_F32_STR=f32,
                LIMIT_BF16X2_STR=bf16x2,
            ),
            device_index,
        )
        w2 = [
            _Kernel(
                _W2_SRC,
                "shared_expert_split_w2_kernel",
                dict(
                    common,
                    K_EXTENT=width,
                    K_WARPS=width // 32,
                    N_TILES=W2_N_TILES,
                    RELEASE_AT_EXIT=int(at_exit),
                ),
                device_index,
            )
            for at_exit in (False, True)
        ]
        _KERNELS[key] = (w13, *w2)


def shared_expert_split_sm107(
    x: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    limit: float,
    start: int,
    width: int,
    release_at_exit: bool = False,
) -> torch.Tensor:
    """This range's partial output `[rows, H]` bf16 (see the module docstring); the kernels must be primed.
    `release_at_exit`: the down launch releases its dependents only after its fenced stores (the same bits)."""
    rows, hidden = x.shape
    device_index = x.device.index if x.device.index is not None else torch.cuda.current_device()
    kernels = _KERNELS.get(_key(device_index, rows, width, limit))
    if kernels is None:
        raise RuntimeError(
            f"shared_expert_split_sm107 is not compiled for {rows} rows over {width} columns: prime it at load"
        )
    w13_kernel, w2_kernel = kernels[0], kernels[2 if release_at_exit else 1]
    piece = w13.shape[0] // 2
    h = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((rows, w2.shape[0]), dtype=torch.bfloat16, device=x.device)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    w13_kernel.launch(
        width // 8,
        32 * W13_K_WARPS,
        [
            ctypes.c_uint64(x.data_ptr()),
            ctypes.c_uint64(w13.data_ptr()),
            ctypes.c_uint64(s13.data_ptr()),
            ctypes.c_uint64(h.data_ptr()),
            ctypes.c_int32(start),
            ctypes.c_int32(piece + start),
            ctypes.c_int32(width),
        ],
        stream,
        _ENABLE_PDL,
    )
    w2_kernel.launch(
        w2.shape[0] // (8 * W2_N_TILES),
        32 * (width // 32),
        [
            ctypes.c_uint64(h.data_ptr()),
            ctypes.c_uint64(w2.data_ptr()),
            ctypes.c_uint64(s2.data_ptr()),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_int32(w2.shape[0]),
            ctypes.c_int32(start),
            ctypes.c_int32(w2.shape[1]),
            ctypes.c_int32(s2.shape[1]),
        ],
        stream,
        _ENABLE_PDL,
    )
    return out


__all__ = [
    "ROWS",
    "shared_expert_split_sm107",
    "shared_expert_split_sm107_fits",
    "shared_expert_split_sm107_prime",
]
