# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 low-M FP8 warp-MMA kernel (NVRTC) for the q_a | kv projection of a one-request decode step, bit for bit the
CuTe ``LowMFp8MmaGemmKernel``'s output; returns None until the first eager call of a shape compiles it."""

from __future__ import annotations

import ctypes
import functools
import threading
from typing import Optional, Tuple

import torch

from tensorrt_llm.logger import logger

from .lowm_decode_sm107 import swizzled_scale_bytes

#: The row counts it serves (an op shape boundary: the 6-row target and 5-row draft calls of one request).
ROWS = (5, 6)
K_EXTENT, N_TOTAL, SPLIT_N = 5120, 1792, 1280

_KERNEL_SRC = r"""
typedef unsigned short bf16_t;
typedef unsigned char u8_t;
typedef unsigned int u32_t;

#define CHUNK 64
#define GROUP 32
#define N_TILE 8
#define COLS (N_TILE * N_TILES)
#define ROW_TILES ((M_ROWS + 15) / 16)
#define RED_ROWS (ROW_TILES * 16)
#define RED_STRIDE (COLS + 1)
#define CHUNKS_PER_WARP (K_EXTENT / (K_WARPS * CHUNK))
#define BLOCK_THREADS (32 * K_WARPS)
#define SF_K_TILES (((K_EXTENT / GROUP) + 3) / 4)

__device__ __forceinline__ void ld_cs_v4(
    const void* p, u32_t& a, u32_t& b, u32_t& c, u32_t& d) {
  asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
               : "l"(p));
}

__device__ __forceinline__ void ld_ca_v8(
    const void* p,
    u32_t& r0, u32_t& r1, u32_t& r2, u32_t& r3,
    u32_t& r4, u32_t& r5, u32_t& r6, u32_t& r7) {
  asm volatile("ld.global.ca.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
                 "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
               : "l"(p));
}

__device__ __forceinline__ u32_t ld_nc_u32(const void* p) {
  u32_t r;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}

__device__ __forceinline__ void fp8x4_to_bf16x4_s2(
    u32_t x, u32_t s2, u32_t& o0, u32_t& o1) {
  asm("{\n\t"
      ".reg .b16 lo, hi;\n\t"
      "mov.b32 {lo, hi}, %2;\n\t"
      "cvt.rn.bf16x2.e4m3x2 %0, lo;\n\t"
      "cvt.rn.bf16x2.e4m3x2 %1, hi;\n\t"
      "mul.rn.bf16x2 %0, %0, %3;\n\t"
      "mul.rn.bf16x2 %1, %1, %3;\n\t"
      "}"
      : "=r"(o0), "=r"(o1)
      : "r"(x), "r"(s2));
}

__device__ __forceinline__ void st_bf16x2(void* p, float lo, float hi) {
  u32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  asm volatile("st.global.b32 [%0], %1;" :: "l"(p), "r"(r) : "memory");
}

__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    u32_t a0, u32_t a1, u32_t a2, u32_t a3, u32_t b0, u32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, 1)
lowm_qkva_sm107_kernel(
    const bf16_t* __restrict__ gA,
    const u8_t*   __restrict__ gB,
    const u8_t*   __restrict__ gS,
    bf16_t*       __restrict__ gC,
    bf16_t*       __restrict__ gC2,
    int n_total,
    int split_n) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = lane >> 2;
  const int q = lane & 3;
  const int n0 = blockIdx.x * COLS;
  const int k_warp0 = warp * (CHUNKS_PER_WARP * CHUNK);

  u32_t b_raw[N_TILES][CHUNKS_PER_WARP][4];
  u32_t s2_reg[N_TILES][CHUNKS_PER_WARP];
  const u32_t q_shift = (q >> 1) * 8;

#pragma unroll
  for (int nt = 0; nt < N_TILES; ++nt) {
    const int b_row = n0 + N_TILE * nt + r;
    const u8_t* b_ptr = gB + (long long)b_row * K_EXTENT;
#if SF_LINEAR
    // linear [N, K/32] UE8M0 scales: the 4 scales of a 128-wide K block are 4 consecutive bytes of the row.
    const long long row_sf_base = (long long)b_row * (K_EXTENT / GROUP);
#define SF_BLK_STRIDE 4
#else
    const long long row_sf_base =
        (long long)(b_row >> 7) * ((long long)SF_K_TILES * 512) +
        (long long)(b_row & 31) * 16 +
        (long long)((b_row & 127) >> 5) * 4;
#define SF_BLK_STRIDE 512
#endif
#pragma unroll
    for (int p = 0; p < CHUNKS_PER_WARP / 2; ++p) {
      const int c0 = 2 * p;
      const int c1 = 2 * p + 1;
      const int k0_0 = k_warp0 + c0 * CHUNK + 16 * q;
      const int k0_1 = k_warp0 + c1 * CHUNK + 16 * q;
      u32_t r0, r1, r2, r3, r4, r5, r6, r7;
      ld_cs_v4(b_ptr + k0_0, r0, r1, r2, r3);
      ld_cs_v4(b_ptr + k0_1, r4, r5, r6, r7);
      const int blk_grp = (k_warp0 >> 7) + p;
      const u32_t w4 = ld_nc_u32(gS + row_sf_base + (long long)blk_grp * SF_BLK_STRIDE);
      const u32_t sb0 = ((w4 >> q_shift) & 0xFFu) << 23;
      const u32_t sb1 = ((w4 >> (q_shift + 16)) & 0xFFu) << 23;
      b_raw[nt][c0][0] = r0;
      b_raw[nt][c0][1] = r1;
      b_raw[nt][c0][2] = r2;
      b_raw[nt][c0][3] = r3;
      b_raw[nt][c1][0] = r4;
      b_raw[nt][c1][1] = r5;
      b_raw[nt][c1][2] = r6;
      b_raw[nt][c1][3] = r7;
      s2_reg[nt][c0] = sb0 | (sb0 >> 16);
      s2_reg[nt][c1] = sb1 | (sb1 >> 16);
    }
  }

#if USE_PDL
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

  float acc[N_TILES / 2][4];
#pragma unroll
  for (int tp = 0; tp < N_TILES / 2; ++tp) {
    acc[tp][0] = 0.0f;
    acc[tp][1] = 0.0f;
    acc[tp][2] = 0.0f;
    acc[tp][3] = 0.0f;
  }

#pragma unroll
  for (int c = 0; c < CHUNKS_PER_WARP; ++c) {
    const int ka = k_warp0 + c * CHUNK + 16 * q;
    u32_t alo[8] = {0, 0, 0, 0, 0, 0, 0, 0};  // codespell:ignore alo
    if (r < M_ROWS) {
      ld_ca_v8(gA + (long long)r * K_EXTENT + ka,
               alo[0], alo[1], alo[2], alo[3],  // codespell:ignore alo
               alo[4], alo[5], alo[6], alo[7]);  // codespell:ignore alo
    }
#pragma unroll
    for (int tp = 0; tp < N_TILES / 2; ++tp) {
      u32_t wa[8], wb[8];
      const u32_t sa = s2_reg[2 * tp][c];
      const u32_t sb = s2_reg[2 * tp + 1][c];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        fp8x4_to_bf16x4_s2(b_raw[2 * tp][c][w], sa, wa[2 * w], wa[2 * w + 1]);
        fp8x4_to_bf16x4_s2(b_raw[2 * tp + 1][c][w], sb, wb[2 * w], wb[2 * w + 1]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        mma_m16n8k16(acc[tp][0], acc[tp][1], acc[tp][2], acc[tp][3],
                     wa[2 * j], wb[2 * j], wa[2 * j + 1], wb[2 * j + 1],
                     alo[2 * j], alo[2 * j + 1]);  // codespell:ignore alo
      }
    }
  }

  __shared__ float s_red[K_WARPS][RED_ROWS][RED_STRIDE];
#pragma unroll
  for (int tp = 0; tp < N_TILES / 2; ++tp) {
    const int col0 = 16 * tp + r;
    s_red[warp][2 * q][col0] = acc[tp][0];
    s_red[warp][2 * q + 1][col0] = acc[tp][1];
    s_red[warp][2 * q][col0 + 8] = acc[tp][2];
    s_red[warp][2 * q + 1][col0 + 8] = acc[tp][3];
  }
  __syncthreads();

  const int half_cols = COLS >> 1;
  for (int idx = tid; idx < M_ROWS * half_cols; idx += BLOCK_THREADS) {
    const int row = idx / half_cols;
    const int col2 = 2 * (idx % half_cols);
    float t0 = 0.0f;
    float t1 = 0.0f;
#pragma unroll
    for (int w = 0; w < K_WARPS; ++w) {
      t0 += s_red[w][row][col2];
      t1 += s_red[w][row][col2 + 1];
    }
    const int out_col = n0 + col2;
    if (split_n == 0) {
      st_bf16x2(gC + (long long)row * n_total + out_col, t0, t1);
    } else if (out_col < split_n) {
      st_bf16x2(gC + (long long)row * split_n + out_col, t0, t1);
    } else {
      st_bf16x2(gC2 + (long long)row * (n_total - split_n) + (out_col - split_n), t0, t1);
    }
  }
}
"""


class _Kernel:
    def __init__(
        self,
        device_index: int,
        m_rows: int,
        k_extent: int,
        n_tiles: int,
        k_warps: int,
        use_pdl: bool,
        sf_linear: bool,
    ) -> None:
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        self._cu = cu
        self.n_tiles = n_tiles
        self.k_warps = k_warps
        self.use_pdl = use_pdl
        opts = [
            b"--gpu-architecture=sm_107a",
            b"--std=c++17",
            f"-DM_ROWS={m_rows}".encode(),
            f"-DK_EXTENT={k_extent}".encode(),
            f"-DN_TILES={n_tiles}".encode(),
            f"-DK_WARPS={k_warps}".encode(),
            f"-DUSE_PDL={1 if use_pdl else 0}".encode(),
            f"-DSF_LINEAR={1 if sf_linear else 0}".encode(),
        ]
        err, prog = nvrtc.nvrtcCreateProgram(_KERNEL_SRC.encode(), b"lowm_qkva_sm107.cu", 0, [], [])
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
            err, self.fn = cu.cuModuleGetFunction(self.mod, b"lowm_qkva_sm107_kernel")
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuModuleGetFunction failed: {err}")
            _, self.regs = cu.cuFuncGetAttribute(
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, self.fn
            )
            _, self.lmem = cu.cuFuncGetAttribute(
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.fn
            )

    def launch(self, x, weight, scale, out, out2, n_total: int, split_n: int) -> None:
        cu = self._cu
        args = [
            ctypes.c_uint64(x.data_ptr()),
            ctypes.c_uint64(weight.data_ptr()),
            ctypes.c_uint64(scale.data_ptr()),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_uint64(out2.data_ptr()),
            ctypes.c_int32(n_total),
            ctypes.c_int32(split_n),
        ]
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = n_total // (8 * self.n_tiles), 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 32 * self.k_warps, 1, 1
        cfg.sharedMemBytes = 0
        cfg.hStream = cu.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        if self.use_pdl:
            attr = cu.CUlaunchAttribute()
            attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            attr.value.programmaticStreamSerializationAllowed = 1
            cfg.attrs = [attr]
            cfg.numAttrs = 1
        else:
            cfg.numAttrs = 0
        (err,) = cu.cuLaunchKernelEx(cfg, self.fn, ctypes.addressof(ptrs), 0)
        if err != cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"lowm_qkva_sm107 launch failed: {err}")


_KERNELS: dict = {}
_LOCK = threading.Lock()
_UNAVAILABLE: list = []


@functools.lru_cache(maxsize=None)
def _sm107(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (10, 7)


def _get_kernel(key: tuple) -> Optional[_Kernel]:
    kern = _KERNELS.get(key)
    if kern is not None or _UNAVAILABLE or torch.cuda.is_current_stream_capturing():
        return kern
    with _LOCK:
        kern = _KERNELS.get(key)
        if kern is None and not _UNAVAILABLE:
            try:
                kern = _Kernel(*key)
            except Exception as exc:
                _UNAVAILABLE.append(True)
                logger.warning(
                    f"lowm_qkva_sm107: the SM107 q_a | kv kernel is unavailable ({exc}); not used"
                )
                return None
            _KERNELS[key] = kern
    return kern


def lowm_qkva_sm107_fits(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, split_n: int, scale_swizzled: bool
) -> bool:
    """Whether the kernel takes these operands (the q_a | kv shape and rows, dtypes, scale storage, alignment,
    an SM107 device)."""
    if x.dim() != 2 or weight.dim() != 2 or not x.is_cuda:
        return False
    m, k = x.shape
    n = weight.shape[0]
    return (
        m in ROWS
        and k == K_EXTENT
        and n == N_TOTAL
        and split_n == SPLIT_N
        and weight.shape[1] == k
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 32 == 0
        and weight.dtype == torch.float8_e4m3fn
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and scale.dtype == torch.uint8
        and scale.is_contiguous()
        and scale.data_ptr() % 4 == 0
        and (
            scale.numel() >= swizzled_scale_bytes(n, k)
            if scale_swizzled
            else tuple(scale.shape) == (n, k // 32)
        )
        and _sm107(x.device.index if x.device.index is not None else torch.cuda.current_device())
    )


def lowm_qkva_sm107_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    split_n: int,
    scale_swizzled: bool,
    use_pdl: bool,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """``(y[:, :split_n], y[:, split_n:])`` of the q_a | kv projection on the SM107 kernel, or None (the caller's
    kernel runs: operands it does not take, no compiled kernel during capture, or none buildable)."""
    if not lowm_qkva_sm107_fits(x, weight, scale, split_n, scale_swizzled):
        return None
    m, k = x.shape
    n = weight.shape[0]
    key = (x.device.index, m, k, 2, 8, bool(use_pdl), not scale_swizzled)
    kern = _get_kernel(key)
    if kern is None:
        return None
    out = torch.empty((m, split_n), dtype=torch.bfloat16, device=x.device)
    out2 = torch.empty((m, n - split_n), dtype=torch.bfloat16, device=x.device)
    kern.launch(x, weight, scale, out, out2, n, split_n)
    logger.info_once(
        f"lowm_qkva_sm107: q_a | kv on the SM107 kernel (M={m}, N={n}, K={k}, two tiles, 8 K warps, "
        f"{'swizzled' if scale_swizzled else 'linear'} scales, pdl={bool(use_pdl)}, "
        f"regs={kern.regs}, lmem={kern.lmem})",
        key=f"lowm_qkva_sm107_{m}_{int(scale_swizzled)}_{int(bool(use_pdl))}",
    )
    return out, out2


__all__ = ["ROWS", "lowm_qkva_sm107_fits", "lowm_qkva_sm107_gemm"]
