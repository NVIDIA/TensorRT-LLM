# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Engram gate and the attention entry's collapse norm of a tep16 split step in one NVRTC launch (SM107, 1..8 rows):
the same instructions as ``engram_gate_fused`` then ``hc_post_collapse_norm``; only the FP32 sum order differs."""

from __future__ import annotations

import ctypes
import struct

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.kernels.blackwell.lowm_decode_sm107 import NvrtcKernel

MAX_ROWS = 8
HC = 4
DIM = 5120
_CLUSTER = 8
_THREADS = 320
_ENABLE_PDL = get_env_enable_pdl()

_SRC = r"""
#define HC 4
#define DIM 5120
#define HALF_DIM 2560
#define KV_WORDS (5 * HALF_DIM)
#define CL 8
#define BT 320
#define NWARPS (BT / 32)

__device__ __forceinline__ float f_add(float a, float b) {
  float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
__device__ __forceinline__ float f_mul(float a, float b) {
  float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
__device__ __forceinline__ float f_fma(float a, float b, float c) {
  float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r;
}
__device__ __forceinline__ float f_div_rn(float a, float b) {
  float r; asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
__device__ __forceinline__ float f_div_full(float a, float b) {
  float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
__device__ __forceinline__ float f_rsqrt(float a) {
  float r; asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(a)); return r;
}
__device__ __forceinline__ float f_rsqrt_ftz(float a) {
  float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r;
}
__device__ __forceinline__ float f_sqrt_ftz(float a) {
  float r; asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r;
}
__device__ __forceinline__ float f_ex2(float a) {
  float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(a)); return r;
}
// coherent loads (a non-coherent one may be scheduled above griddepcontrol.wait)
__device__ __forceinline__ unsigned ld_u32(const unsigned* p) {
  unsigned r; asm volatile("ld.global.b32 %0, [%1];" : "=r"(r) : "l"(p)); return r;
}
__device__ __forceinline__ float4 ld_f32x4(const float* p) {
  float4 r;
  asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ unsigned pack_bf16x2(float lo, float hi) {
  unsigned r; asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi)); return r;
}
__device__ __forceinline__ float lo_f(unsigned u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float hi_f(unsigned u) { return __uint_as_float(u & 0xFFFF0000u); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v = f_add(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  return v;
}
__device__ __forceinline__ unsigned smem_u32(const void* p) {
  unsigned r;
  asm("{ .reg .u64 a; cvta.to.shared.u64 a, %1; cvt.u32.u64 %0, a; }" : "=r"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ unsigned cluster_addr(unsigned local, unsigned rank) {
  unsigned r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(local), "r"(rank)); return r;
}
__device__ __forceinline__ void push_f32(unsigned local_dst, unsigned local_bar, unsigned rank, float v) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
               :: "r"(cluster_addr(local_dst, rank)), "f"(v), "r"(cluster_addr(local_bar, rank)) : "memory");
}
__device__ __forceinline__ void wait_bar(unsigned bar) {
  asm volatile("{\n\t.reg .pred p;\n\tW_%=:\n\t"
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n\t@!p bra W_%=;\n\t}"
               :: "r"(bar) : "memory");
}
// tl.sigmoid(x) as Triton lowers it: 1 / (1 + 2^(x * -log2(e)))
__device__ __forceinline__ float sigmoid_f(float x) {
  return f_div_full(1.0f, f_add(f_ex2(f_mul(x, -1.4426950408889634f)), 1.0f));
}

extern "C" __global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(BT, 1)
engram_gate_collapse_norm_sm107(
    const unsigned* __restrict__ hidden,   // [n, 4, 5120] bf16 pairs
    const unsigned* __restrict__ kv,       // [n, 25600] bf16 pairs: 4 keys, then the value
    const float* __restrict__ nwp,         // [4, 5120] q_weight * k_weight
    const float* __restrict__ pre_mix,     // [n, 4]
    const unsigned* __restrict__ ln_w,     // [5120] bf16 pairs
    unsigned* __restrict__ res_out,        // [n, 4, 5120] bf16 pairs
    unsigned* __restrict__ norm_out,       // [n, 5120] bf16 pairs
    float eg_eps,
    float ln_eps) {
  __shared__ float s_wred[12][NWARPS];
  __shared__ float s_cred[CL][12];
  __shared__ float s_wsq[NWARPS];
  __shared__ float s_csq[CL];
  __shared__ __align__(8) unsigned long long s_bar0;
  __shared__ __align__(8) unsigned long long s_bar1;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int token = blockIdx.x / CL;
  const int cl_rank = blockIdx.x % CL;
  const int half0 = cl_rank * BT + tid;
  const int d0 = half0 * 2;

  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&s_bar0)));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_u32(&s_bar0)), "r"(CL * 12 * 4) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&s_bar1)));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_u32(&s_bar1)), "r"(CL * 4) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

  float2 wv[HC];
#pragma unroll
  for (int h = 0; h < HC; ++h) wv[h] = *reinterpret_cast<const float2*>(nwp + (long long)h * DIM + d0);
  const unsigned lw = ln_w[half0];

#if USE_PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  const float4 pre = ld_f32x4(pre_mix + token * 4);
  const unsigned v_bf = ld_u32(kv + (long long)token * KV_WORDS + HC * HALF_DIM + half0);
  unsigned h_bf[HC];
#pragma unroll
  for (int h = 0; h < HC; ++h) {
    const unsigned kb = ld_u32(kv + (long long)token * KV_WORDS + h * HALF_DIM + half0);
    h_bf[h] = ld_u32(hidden + ((long long)token * HC + h) * HALF_DIM + half0);
    const float k0 = lo_f(kb), k1 = hi_f(kb), h0 = lo_f(h_bf[h]), h1 = hi_f(h_bf[h]);
    float hs = f_add(f_mul(h0, h0), f_mul(h1, h1));
    float ks = f_add(f_mul(k0, k0), f_mul(k1, k1));
    float dt = f_add(f_mul(f_mul(h0, wv[h].x), k0), f_mul(f_mul(h1, wv[h].y), k1));
    hs = warp_sum(hs);
    ks = warp_sum(ks);
    dt = warp_sum(dt);
    if (lane == 0) {
      s_wred[h][warp] = ks;
      s_wred[4 + h][warp] = hs;
      s_wred[8 + h][warp] = dt;
    }
  }
  __syncthreads();
  if (tid < 12) {
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < NWARPS; ++w) s = f_add(s, s_wred[tid][w]);
#pragma unroll
    for (int p = 0; p < CL; ++p) push_f32(smem_u32(&s_cred[cl_rank][tid]), smem_u32(&s_bar0), p, s);
  }
  if (tid == 0) wait_bar(smem_u32(&s_bar0));
  __syncthreads();

  float gates[HC];
#pragma unroll
  for (int h = 0; h < HC; ++h) {
    float sk = 0.0f, sh = 0.0f, sd = 0.0f;
#pragma unroll
    for (int p = 0; p < CL; ++p) {
      sk = f_add(sk, s_cred[p][h]);
      sh = f_add(sh, s_cred[p][4 + h]);
      sd = f_add(sd, s_cred[p][8 + h]);
    }
    const float hr = f_rsqrt_ftz(f_add(f_div_full(sh, (float)DIM), eg_eps));
    const float kr = f_rsqrt_ftz(f_add(f_div_full(sk, (float)DIM), eg_eps));
    const float dot = f_mul(f_mul(f_mul(hr, kr), sd), __uint_as_float(INV_SQRT_D_BITS));
    const float root = copysignf(f_sqrt_ftz(fmaxf(fabsf(dot), 1.0e-6f)), dot);
    gates[h] = sigmoid_f(root);
  }

  const float v0 = lo_f(v_bf), v1 = hi_f(v_bf);
  float li0 = 0.0f, li1 = 0.0f;
  const float pre_h[HC] = {pre.x, pre.y, pre.z, pre.w};
#pragma unroll
  for (int h = 0; h < HC; ++h) {
    const float h0 = lo_f(h_bf[h]), h1 = hi_f(h_bf[h]);
    const unsigned pk = pack_bf16x2(f_add(h0, f_mul(gates[h], v0)), f_add(h1, f_mul(gates[h], v1)));
    res_out[((long long)token * HC + h) * HALF_DIM + half0] = pk;
    if (h == 0) {
      li0 = f_mul(pre_h[0], lo_f(pk));
      li1 = f_mul(pre_h[0], hi_f(pk));
    } else {
      li0 = f_fma(pre_h[h], lo_f(pk), li0);
      li1 = f_fma(pre_h[h], hi_f(pk), li1);
    }
  }
  const unsigned li_pk = pack_bf16x2(li0, li1);
  const float f0 = lo_f(li_pk), f1 = hi_f(li_pk);
  float sq = f_fma(f1, f1, f_fma(f0, f0, 0.0f));
  sq = warp_sum(sq);
  if (lane == 0) s_wsq[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < NWARPS; ++w) s = f_add(s, s_wsq[w]);
#pragma unroll
    for (int p = 0; p < CL; ++p) push_f32(smem_u32(&s_csq[cl_rank]), smem_u32(&s_bar1), p, s);
    wait_bar(smem_u32(&s_bar1));
  }
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (int p = 0; p < CL; ++p) tot = f_add(tot, s_csq[p]);
  const float rstd = f_rsqrt(f_add(f_div_rn(tot, (float)DIM), ln_eps));
  norm_out[(long long)token * HALF_DIM + half0] =
      pack_bf16x2(f_mul(f_mul(f0, rstd), lo_f(lw)), f_mul(f_mul(f1, rstd), hi_f(lw)));
}
"""

_KERNELS: dict = {}


def engram_gate_collapse_norm_fits(n: int, hc: int, dim: int) -> bool:
    """Whether a step of `n` rows of `hc` copies of `dim` takes the kernel (shapes only)."""
    return 0 < n <= MAX_ROWS and (hc, dim) == (HC, DIM)


def engram_gate_collapse_norm_prime(device_index: int) -> None:
    """Build the kernel for a device (load time, never under graph capture)."""
    if device_index not in _KERNELS:
        inv_sqrt_d = struct.unpack("<I", struct.pack("<f", DIM**-0.5))[0]
        defines = {"USE_PDL": int(_ENABLE_PDL), "INV_SQRT_D_BITS": f"0x{inv_sqrt_d:08x}u"}
        _KERNELS[device_index] = NvrtcKernel(
            device_index, _SRC, "engram_gate_collapse_norm_sm107", defines
        )


def engram_gate_collapse_norm_sm107(
    h: torch.Tensor,
    kv: torch.Tensor,
    weight_product: torch.Tensor,
    eps: float,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(residual [n, 4, 5120], layer_input [n, 5120])` BF16 from `h`, `kv`, `weight_product`, `pre_mix`, `norm_weight`;
    all inputs contiguous and 16-byte aligned on one SM107 device."""
    n = h.shape[0]
    if not (
        h.dim() == 3
        and engram_gate_collapse_norm_fits(n, h.shape[1], h.shape[2])
        and h.dtype == kv.dtype == norm_weight.dtype == torch.bfloat16
        and weight_product.dtype == pre_mix.dtype == torch.float32
        and tuple(kv.shape) == (n, (HC + 1) * DIM)
        and tuple(weight_product.shape) == (HC, DIM)
        and tuple(pre_mix.shape) == (n, HC)
        and norm_weight.numel() == DIM
        and all(
            t.is_contiguous() and t.data_ptr() % 16 == 0 and t.device == h.device
            for t in (h, kv, weight_product, pre_mix, norm_weight)
        )
    ):
        raise ValueError("engram_gate_collapse_norm_sm107: unsupported operands")
    index = h.device.index if h.device.index is not None else torch.cuda.current_device()
    if index not in _KERNELS:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Build the Engram gate + collapse norm kernel before CUDA graph capture"
            )
        engram_gate_collapse_norm_prime(index)
    res = torch.empty_like(h)
    out = torch.empty((n, DIM), dtype=torch.bfloat16, device=h.device)
    _KERNELS[index].launch(
        n * _CLUSTER,
        _THREADS,
        [
            ctypes.c_uint64(h.data_ptr()),
            ctypes.c_uint64(kv.data_ptr()),
            ctypes.c_uint64(weight_product.data_ptr()),
            ctypes.c_uint64(pre_mix.data_ptr()),
            ctypes.c_uint64(norm_weight.data_ptr()),
            ctypes.c_uint64(res.data_ptr()),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_float(float(eps)),
            ctypes.c_float(float(norm_eps)),
        ],
        h.device,
        _ENABLE_PDL,
    )
    return res, out


__all__ = [
    "MAX_ROWS",
    "engram_gate_collapse_norm_fits",
    "engram_gate_collapse_norm_prime",
    "engram_gate_collapse_norm_sm107",
]
