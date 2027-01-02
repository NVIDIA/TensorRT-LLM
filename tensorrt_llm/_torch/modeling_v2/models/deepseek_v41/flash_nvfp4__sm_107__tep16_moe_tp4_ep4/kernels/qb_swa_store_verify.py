# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tep16 Reuse layer's Q-B and its SWA cache write in one NVRTC launch at the 6-row verify step (SM107, ``ROWS``):
the Q-B splits K over 20 warps (another FP32 order than the CuTe kernel); the SWA rows are the cache write's bytes."""

from __future__ import annotations

import ctypes
import threading
from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.kernels.blackwell.lowm_decode_sm107 import (
    DECODE_CHAIN_SMEM_CARVEOUT,
    GEMM_SRC,
    NvrtcKernel,
    gemm_defines,
)
from tensorrt_llm.logger import logger

#: The rows it serves (an op shape boundary): the verify step of one request, the token and its five drafts.
ROWS = (6,)
N, K = 4096, 1280  # a TP8 attention rank's q_b: 8 heads of 512 over the q_a latent
HEAD_DIM, SWA_ROW = 512, 528  # kv channels of a SWA row; its bytes (512 E4M3 + 16 UE8M0 scales)
_N_TILES, _K_WARPS = 4, 20  # 128 Q-B CTAs of 20 warps; the SWA CTA's warps hold one row each
_ENABLE_PDL = get_env_enable_pdl()

_SWA_SRC = r"""
#define HEAD_DIM 512
#define SWA_ROW 528
#define SWA_ROPE 64

__device__ __forceinline__ float f_rsqrt_approx(float a) {
  float r;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

__device__ __forceinline__ u32_t f32x2_to_e4m3x2(float lo, float hi) {
  u32_t r;
  asm("{\n\t.reg .b16 h;\n\tcvt.rn.satfinite.e4m3x2.f32 h, %2, %1;\n\tcvt.u32.u16 %0, h;\n\t}"
      : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}

// ceil(log2(v)) of a positive normal float; +inf maps to 128.
__device__ __forceinline__ int ceil_log2_bits(float v) {
  const u32_t bits = __float_as_uint(v);
  int e = (int)((bits >> 23) & 255u) - 127;
  if ((bits & 0x7FFFFFu) != 0u) e += 1;
  return e > 128 ? 128 : e;
}

// 2^(byte - 127); byte 0 is the FP32 subnormal 2^-127.
__device__ __forceinline__ float ue8m0_to_f32(int val) {
  const int byte = val & 255;
  return __uint_as_float(byte == 0 ? 0x00400000u : ((u32_t)byte << 23));
}

// SWA row `warp` as QuantizeScatterKernel writes it: RMSNorm, RoPE of the last 64 channels, E4M3 + UE8M0 per 32.
__device__ __forceinline__ void swa_rows_cta(
    const bf16_t* __restrict__ gKv,
    const bf16_t* __restrict__ gKvGamma,
    const i64_t*  __restrict__ gSlots,
    u8_t*         __restrict__ gPool,
    const int*    __restrict__ gSwaPos,
    const float*  __restrict__ gSwaCs,
    i64_t pool_rows,
    float swa_eps) {
  const int row = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int first = lane * 16;
  u32_t g_p[8];
  if (row < M_ROWS) {
    ld_ca_v8(gKvGamma + first, g_p[0], g_p[1], g_p[2], g_p[3], g_p[4], g_p[5], g_p[6], g_p[7]);
  }
  pdl_wait();
  if (row >= M_ROWS) return;
  const i64_t slot = gSlots[row];
  if (slot < 0 || slot >= pool_rows) return;

  u32_t kv_p[8];
  ld_ca_v8(gKv + (i64_t)row * HEAD_DIM + first, kv_p[0], kv_p[1], kv_p[2], kv_p[3], kv_p[4], kv_p[5], kv_p[6],
           kv_p[7]);
  float x[16], gamma[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    x[2 * i] = __uint_as_float(kv_p[i] << 16);
    x[2 * i + 1] = __uint_as_float(kv_p[i] & 0xFFFF0000u);
    gamma[2 * i] = __uint_as_float(g_p[i] << 16);
    gamma[2 * i + 1] = __uint_as_float(g_p[i] & 0xFFFF0000u);
  }
  float parts[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float sumsq = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      // (the square of a BF16 value is exact in FP32: the same sum whether or not a build contracts it)
      sumsq = f_fma(x[4 * j + c], x[4 * j + c], sumsq);
    }
    parts[j] = sumsq;
  }
  float total = f_add(f_add(parts[0], parts[1]), f_add(parts[2], parts[3]));
  total = f_add(total, __shfl_xor_sync(0xFFFFFFFFu, total, 1));
  total = f_add(total, __shfl_xor_sync(0xFFFFFFFFu, total, 2));
  total = f_add(total, __shfl_xor_sync(0xFFFFFFFFu, total, 4));
  float across = 0.f;
#pragma unroll
  for (int w = 0; w < HEAD_DIM / 128; ++w) {
    across = f_add(across, __shfl_sync(0xFFFFFFFFu, total, 8 * w));
  }
  const float inv = f_rsqrt_approx(f_add(f_div(across, (float)HEAD_DIM), swa_eps));
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    x[c] = f_round_bf16(f_mul(f_mul(x[c], inv), gamma[c]));
  }
  if (first >= HEAD_DIM - SWA_ROPE) {
    const i64_t pos = gSwaPos[row];
    const int pair0 = (first - (HEAD_DIM - SWA_ROPE)) >> 1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float cs = gSwaCs[pos * SWA_ROPE + pair0 + i];
      const float sn = gSwaCs[pos * SWA_ROPE + SWA_ROPE / 2 + pair0 + i];
      const float a = x[2 * i];
      const float b = x[2 * i + 1];
      x[2 * i] = f_round_bf16(f_fma(cs, a, -f_mul(sn, b)));
      x[2 * i + 1] = f_round_bf16(f_fma(sn, a, f_mul(cs, b)));
    }
  }
  float local_max = 0.f;
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    local_max = f_max_nan(local_max, fmaxf(x[c], -x[c]));
  }
  local_max = f_max_nan(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, 1));
  const bool group_nan = local_max != local_max;
  const float clamped = local_max < 1.0e-4f ? 1.0e-4f : local_max;
  const int exponent = ceil_log2_bits(f_div(clamped, 448.0f));
  const int scale_byte = group_nan ? 0 : ((exponent + 127) & 255);
  const float inv_scale = exponent >= 128 ? 0.f : ue8m0_to_f32((127 - exponent) & 255);
  u32_t words[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const u32_t word = f32x2_to_e4m3x2(f_mul(x[4 * j], inv_scale), f_mul(x[4 * j + 1], inv_scale)) |
                       (f32x2_to_e4m3x2(f_mul(x[4 * j + 2], inv_scale), f_mul(x[4 * j + 3], inv_scale)) << 16);
    words[j] = group_nan ? 0x7F7F7F7Fu : word;
  }
  u8_t* dst = gPool + slot * SWA_ROW;
  if ((((unsigned long long)dst) & 15ull) == 0ull) {
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst + first), "r"(words[0]), "r"(words[1]), "r"(words[2]), "r"(words[3]) : "memory");
  } else {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      dst[first + j] = (u8_t)((words[j >> 2] >> (8 * (j & 3))) & 255u);
    }
  }
  if ((lane & 1) == 0) {
    dst[HEAD_DIM + (lane >> 1)] = (u8_t)scale_byte;
  }
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, 1)
qb_swa_store_verify_kernel(
    const bf16_t* __restrict__ gA,
    const u8_t*   __restrict__ gB,
    const u8_t*   __restrict__ gS,
    const bf16_t* __restrict__ gGamma,
    bf16_t*       __restrict__ gC,
    const bf16_t* __restrict__ gKv,
    const bf16_t* __restrict__ gKvGamma,
    const i64_t*  __restrict__ gSlots,
    u8_t*         __restrict__ gPool,
    const int*    __restrict__ gSwaPos,
    const float*  __restrict__ gSwaCs,
    int n_total,
    int gemm_ctas,
    i64_t pool_rows,
    float rms_eps,
    float swa_eps) {
  if ((int)blockIdx.x < gemm_ctas) {
    lowm_v4_cta(blockIdx.x, gA, gB, gS, gGamma, nullptr, nullptr, gC, gC, n_total, 0, K_EXTENT, rms_eps);
  } else {
    swa_rows_cta(gKv, gKvGamma, gSlots, gPool, gSwaPos, gSwaCs, pool_rows, swa_eps);
  }
}
"""

_KERNELS: dict = {}
_LOCK = threading.Lock()


def _get_kernel(key: tuple) -> NvrtcKernel:
    """The kernel of ``key``, built at its first eager call (the warm-up, on every rank); a failed build raises, and
    so does a CUDA-graph capture before that call."""
    kern = _KERNELS.get(key)
    if kern is not None:
        return kern
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"qb_swa_store_verify: no kernel {key} in a CUDA-graph capture; an eager call builds it"
        )
    with _LOCK:
        kern = _KERNELS.get(key)
        if kern is None:
            device_index, m, release_after_wait = key
            defines = gemm_defines(
                m,
                K,
                _N_TILES,
                1,
                _K_WARPS,
                rms=True,
                use_pdl=_ENABLE_PDL,
                release_after_wait=release_after_wait,
            )
            kern = _KERNELS[key] = NvrtcKernel(
                device_index,
                GEMM_SRC + _SWA_SRC,
                "qb_swa_store_verify_kernel",
                defines,
                carveout=DECODE_CHAIN_SMEM_CARVEOUT,
            )
    return kern


def qb_swa_store_verify(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    rms_norm: Tuple[torch.Tensor, float],
    swa_pool: torch.Tensor,
    swa_slots: torch.Tensor,
    kv: torch.Tensor,
    kv_norm: torch.Tensor,
    kv_eps: float,
    pos: torch.Tensor,
    cos_sin: torch.Tensor,
    release_after_wait: bool = False,
) -> Optional[torch.Tensor]:
    """``qb_swa_store``'s query and SWA rows on this kernel for ``ROWS`` rows (the caller checks the shared shape rule,
    ``qb_swa_store_fits``, and the device), or None for other rows, dtypes or layouts; a misaligned operand raises."""
    m, k = x.shape
    gamma, rms_eps = rms_norm
    kv_gamma = kv_norm.reshape(-1)
    slots = swa_slots.reshape(-1)
    if not (
        m in ROWS
        and tuple(weight.shape) == (N, K)
        and k == K
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and scale.dtype == torch.uint8
        and tuple(scale.shape) == (N, K // 32)
        and scale.is_contiguous()
        and gamma.dtype == torch.bfloat16
        and gamma.numel() == K
        and gamma.is_contiguous()
        and kv_gamma.dtype == torch.bfloat16
        and kv_gamma.numel() == HEAD_DIM
        and kv_gamma.is_contiguous()
        and slots.dtype == torch.int64
        and slots.numel() == m
        and slots.is_contiguous()
        and cos_sin.dtype == torch.float32
        and cos_sin.dim() == 2
        and cos_sin.shape[1] == 64
        and cos_sin.is_contiguous()
    ):
        return None
    # Allocations and row views of them are aligned, so a misaligned operand is a caller error, not a kernel choice.
    for name, t, align in (
        ("x", x, 32),
        ("weight", weight, 16),
        ("q_norm", gamma, 32),
        ("kv", kv, 32),
        ("kv_norm", kv_gamma, 32),
    ):
        if t.data_ptr() % align:
            raise ValueError(f"qb_swa_store_verify: {name} is not {align}-byte aligned")
    kern = _get_kernel((x.device.index, m, bool(release_after_wait)))
    swa_pos = pos.reshape(-1)
    if swa_pos.dtype != torch.int32 or not swa_pos.is_contiguous():
        swa_pos = swa_pos.to(torch.int32).contiguous()
    out = torch.empty((m, N), dtype=torch.bfloat16, device=x.device)
    gemm_ctas = N // (8 * _N_TILES)
    kern.launch(
        gemm_ctas + 1,
        32 * _K_WARPS,
        [
            ctypes.c_uint64(x.data_ptr()),
            ctypes.c_uint64(weight.data_ptr()),
            ctypes.c_uint64(scale.data_ptr()),
            ctypes.c_uint64(gamma.data_ptr()),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_uint64(kv.data_ptr()),
            ctypes.c_uint64(kv_gamma.data_ptr()),
            ctypes.c_uint64(slots.data_ptr()),
            ctypes.c_uint64(swa_pool.data_ptr()),
            ctypes.c_uint64(swa_pos.data_ptr()),
            ctypes.c_uint64(cos_sin.data_ptr()),
            ctypes.c_int32(N),
            ctypes.c_int32(gemm_ctas),
            ctypes.c_int64(int(swa_pool.shape[0])),
            ctypes.c_float(float(rms_eps)),
            ctypes.c_float(float(kv_eps)),
        ],
        x.device,
        _ENABLE_PDL,
    )
    logger.info_once(
        f"qb_swa_store_verify: a Reuse layer's Q-B (M={m}, K over {_K_WARPS} warps) and its SWA rows in one SM107 "
        f"launch (release_after_wait={bool(release_after_wait)}, regs={kern.regs}, lmem={kern.lmem})",
        key=f"qb_swa_store_verify_{m}_{int(bool(release_after_wait))}",
    )
    return out
