# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501  (long lines in the kernel source below)
"""SM107 fused BF16 draft router GEMM + top-3 route + MXFP8 quant + routing tables in one 8-CTA cluster launch for the
attention-TP DSpark draft MoE on the CuTe MXFP8 x MXFP4 pair (``trtllm_w4a8_mxfp4_mxfp8.draft_cute_plan``)."""

import functools
from typing import Optional

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

from .draft_routing import MXFP8_BLOCK, ROUTING_TABLES_MAX_TOKENS, _max_ctas

# TRTLLM_ENABLE_PDL, read once at import: no per-call environment read on the forward path (P0.2).
_ENABLE_PDL = get_env_enable_pdl()

_DRAFT_FUSED_SRC = r"""
#include <cuda_bf16.h>

#define K_EXTENT 5120
#define K_WARPS 16
#define THREADS (32 * K_WARPS)
#define CHUNK 64
#define CHUNKS (K_EXTENT / (CHUNK * K_WARPS))
#define NEXP 128
#define TOPK 3
#define KPAD 256
#define FULL 0xFFFFFFFFu
#define KEY_NONE ((long long)0x8000000000000000ll)
#define N_TILES 2
#define COLS 16
#define CLUSTER 8
#define CAND_PER_ROW (CLUSTER * TOPK)

#define NUM_ROWS_MAX 8
#define ROW_TILES ((NUM_ROWS_MAX + 15) / 16)

namespace dr {
__device__ __forceinline__ float add_rn(float a, float b) {
  float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
__device__ __forceinline__ float mul_rn(float a, float b) {
  float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
__device__ __forceinline__ float div_rn(float a, float b) {
  float r; asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
__device__ __forceinline__ float rcp_approx_ftz(float v) {
  float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v)); return r;
}
__device__ __forceinline__ unsigned short to_bf16_rn(float v) {
  unsigned short b; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(v)); return b;
}
__device__ __forceinline__ int ordered_bits(float v) {
  if (v != v) return 0x7F800001;
  const int bits = __float_as_int(v);
  return bits < 0 ? (bits ^ 0x7FFFFFFF) : bits;
}
__device__ __forceinline__ float score(float l) {
  float sp = (l <= 20.0f) ? log1pf(expf(l)) : l;
  float r; asm("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(sp)); return r;
}
__device__ __forceinline__ unsigned to_e4m3x4(float v0, float v1, float v2, float v3) {
  unsigned r;
  asm("{\n\t.reg .b16 lo, hi;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n\t"
      "mov.b32 %0, {lo, hi};\n\t}"
      : "=r"(r) : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
  return r;
}
__device__ __forceinline__ unsigned ue8m0_round_up(float v) {
  unsigned r;
  asm("{\n\t.reg .b16 pair;\n\t"
      "cvt.rp.satfinite.ue8m0x2.f32 pair, %1, %1;\n\t"
      "cvt.u32.u16 %0, pair;\n\t}"
      : "=r"(r) : "f"(v));
  return r & 0xFFu;
}
__device__ __forceinline__ void quant32(const __nv_bfloat16* x_blk, unsigned* out_fp8, unsigned char* out_sf) {
  const uint4* src = reinterpret_cast<const uint4*>(x_blk);
  const uint4 u0 = src[0], u1 = src[1], u2 = src[2], u3 = src[3];
  const unsigned ws[16] = {
    u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w,
    u2.x, u2.y, u2.z, u2.w, u3.x, u3.y, u3.z, u3.w
  };
  float el[32];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    el[2*i]   = __uint_as_float(ws[i] << 16);
    el[2*i+1] = __uint_as_float(ws[i] & 0xFFFF0000u);
    amax = fmaxf(amax, fabsf(el[2*i]));
    amax = fmaxf(amax, fabsf(el[2*i+1]));
  }
  const unsigned code = ue8m0_round_up(mul_rn(amax, rcp_approx_ftz(448.0f)));
  float out_scale = 0.0f;
  if (amax != 0.0f) {
    const int bits = (code == 0u) ? 0x00400000 : (int)(code << 23);
    out_scale = rcp_approx_ftz(__int_as_float(bits));
  }
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    out_fp8[w] = to_e4m3x4(
        mul_rn(el[4*w], out_scale), mul_rn(el[4*w+1], out_scale),
        mul_rn(el[4*w+2], out_scale), mul_rn(el[4*w+3], out_scale));
  }
  *out_sf = (unsigned char)code;
}
} // namespace dr

__device__ __forceinline__ uint4 ld_cs_v4(const void* p) {
  uint4 v; asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 ld_ca_v4(const void* p) {
  uint4 v; asm volatile("ld.global.ca.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ unsigned cluster_addr(unsigned local, unsigned rank) {
  unsigned r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(local), "r"(rank)); return r;
}
__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ long long warp_max_key(long long key) {
  const int hi = (int)(key >> 32);
  const int top = __reduce_max_sync(FULL, hi);
  const unsigned low = __reduce_max_sync(FULL, hi == top ? (unsigned)(key & 0xFFFFFFFFll) : 0u);
  return ((long long)top << 32) | low;
}

extern "C" __global__ void __cluster_dims__(CLUSTER, 1, 1) __launch_bounds__(THREADS, 1) dspark_fused_draft_router_route(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight, const float* __restrict__ bias,
    int* __restrict__ indices, void* __restrict__ weights_out,
    unsigned* __restrict__ x_fp8, unsigned char* __restrict__ x_sf, int* __restrict__ tables,
    float rsf, int m, int weights_bf16, int width, int tile, int local_start, int num_local) {
  extern __shared__ __align__(16) unsigned char dyn_smem[];
  float* const s_red = reinterpret_cast<float*>(dyn_smem);
  constexpr int RED_BYTES = ((K_WARPS * ROW_TILES * 16 * 17 * 4 + 15) & ~15);
  constexpr int CAND_OFF = RED_BYTES;
  long long* const s_cand_key = reinterpret_cast<long long*>(dyn_smem + CAND_OFF);
  float* const s_cand_sc = reinterpret_cast<float*>(dyn_smem + CAND_OFF + NUM_ROWS_MAX * CAND_PER_ROW * 8);

  __shared__ float s_bias[COLS];
  __shared__ __align__(8) unsigned long long s_bar;
  __shared__ int s_pick[32 * TOPK];
  __shared__ int s_cnt[NEXP];
  __shared__ int s_wsum[K_WARPS];

  const int tid = threadIdx.x, cta = blockIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r = lane >> 2, q = lane & 3, n0 = cta * COLS, k_warp0 = warp * (CHUNKS * CHUNK);

  if (cta == 0) {
    if (tid < NEXP) s_cnt[tid] = 0;
    if (tid == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&s_bar)));
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&s_bar)), "r"(m * CAND_PER_ROW * 12) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  if (tid < COLS) s_bias[tid] = bias[n0 + tid];
  unsigned w0[CHUNKS][8];
  unsigned w1[CHUNKS][8];
#pragma unroll
  for (int c = 0; c < CHUNKS; ++c) {
    const int k0 = k_warp0 + c * CHUNK + 16 * q;
    const __nv_bfloat16* r0 = weight + (long long)(n0 + r) * K_EXTENT + k0;
    const uint4 a0 = ld_cs_v4(r0), a1 = ld_cs_v4(r0 + 8);
    w0[c][0] = a0.x; w0[c][1] = a0.y; w0[c][2] = a0.z; w0[c][3] = a0.w;
    w0[c][4] = a1.x; w0[c][5] = a1.y; w0[c][6] = a1.z; w0[c][7] = a1.w;
    const __nv_bfloat16* r1 = weight + (long long)(n0 + 8 + r) * K_EXTENT + k0;
    const uint4 b0 = ld_cs_v4(r1), b1 = ld_cs_v4(r1 + 8);
    w1[c][0] = b0.x; w1[c][1] = b0.y; w1[c][2] = b0.z; w1[c][3] = b0.w;
    w1[c][4] = b1.x; w1[c][5] = b1.y; w1[c][6] = b1.z; w1[c][7] = b1.w;
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

#ifdef USE_PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

  constexpr int RED_ROW_STRIDE = 17;
  constexpr int RED_WARP_STRIDE = ROW_TILES * 16 * RED_ROW_STRIDE;

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
  for (int c = 0; c < CHUNKS; ++c) {
    const int ka = k_warp0 + c * CHUNK + 16 * q;
    uint4 a0 = {0u,0u,0u,0u}, a1 = {0u,0u,0u,0u};
    if (r < m) { const __nv_bfloat16* xr = x + (long long)r * K_EXTENT + ka; a0 = ld_ca_v4(xr); a1 = ld_ca_v4(xr + 8); }
    mma_m16n8k16(d0, d1, d2, d3, w0[c][0], w1[c][0], w0[c][1], w1[c][1], a0.x, a0.y);
    mma_m16n8k16(d0, d1, d2, d3, w0[c][2], w1[c][2], w0[c][3], w1[c][3], a0.z, a0.w);
    mma_m16n8k16(d0, d1, d2, d3, w0[c][4], w1[c][4], w0[c][5], w1[c][5], a1.x, a1.y);
    mma_m16n8k16(d0, d1, d2, d3, w0[c][6], w1[c][6], w0[c][7], w1[c][7], a1.z, a1.w);
  }
  float* const mr = s_red + warp * RED_WARP_STRIDE;
  mr[(2*q)*RED_ROW_STRIDE + r] = d0; mr[(2*q+1)*RED_ROW_STRIDE + r] = d1;
  mr[(2*q)*RED_ROW_STRIDE + r + 8] = d2; mr[(2*q+1)*RED_ROW_STRIDE + r + 8] = d3;
  __syncthreads();

  for (int row = warp; row < m; row += K_WARPS) {
    long long key = KEY_NONE;
    float sc = 0.0f;
    if (lane < COLS) {
      float lg = 0.0f;
      const int off = row * RED_ROW_STRIDE + lane;
#pragma unroll
      for (int w = 0; w < K_WARPS; ++w) lg = dr::add_rn(lg, s_red[w * RED_WARP_STRIDE + off]);
      sc = dr::score(lg);
      const int hi = dr::ordered_bits(dr::add_rn(sc, s_bias[lane]));
      key = ((long long)hi << 32) | ((unsigned)(KPAD - 1 - (n0 + lane)) << 8) | (unsigned)lane;
    }
    long long my_win = KEY_NONE;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const long long win = warp_max_key(key);
      if (lane == k) my_win = win;
      key = (key == win) ? KEY_NONE : key;
    }
    const int wl = (int)((unsigned)my_win & 0xFFu);
    const float wsc = __shfl_sync(FULL, sc, wl);
    if (lane < TOPK) {
      const int cidx = cta * TOPK + lane;
      const long long ok = (my_win & ~0xFFll) | (long long)cidx;
      const unsigned dk = cluster_addr(smem_u32(&s_cand_key[row * CAND_PER_ROW + cidx]), 0);
      const unsigned ds = cluster_addr(smem_u32(&s_cand_sc[row * CAND_PER_ROW + cidx]), 0);
      const unsigned bar = cluster_addr(smem_u32(&s_bar), 0);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.s64 [%0], %1, [%2];" :: "r"(dk), "l"(ok), "r"(bar) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" :: "r"(ds), "f"(wsc), "r"(bar) : "memory");
    }
  }

  if (cta > 0) {
    const int nblocks = K_EXTENT / 32;
    const int total_blks = m * nblocks;
    for (int idx = (cta - 1) * THREADS + tid; idx < total_blks; idx += (CLUSTER - 1) * THREADS) {
      const int row = idx / nblocks, blk = idx - row * nblocks;
      dr::quant32(x + (long long)row * K_EXTENT + blk * 32,
                  x_fp8 + (long long)row * (K_EXTENT / 4) + blk * 8,
                  x_sf + (long long)row * nblocks + blk);
    }
    return;
  }

  asm volatile("{\n\t.reg .pred p;\n\tW_%=:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n\t@!p bra W_%=;\n\t}"
               :: "r"(smem_u32(&s_bar)) : "memory");

  for (int row = warp; row < m; row += K_WARPS) {
    long long c0 = (lane < CAND_PER_ROW) ? s_cand_key[row * CAND_PER_ROW + lane] : KEY_NONE;
    const float* rsc = s_cand_sc + row * CAND_PER_ROW;
    int ek[TOPK]; float pk[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const long long win = warp_max_key(c0);
      const unsigned lo = (unsigned)(win & 0xFFFFFFFFll);
      ek[k] = (KPAD - 1) - (int)(lo >> 8);
      pk[k] = rsc[lo & 0xFFu];
      c0 = (c0 == win) ? KEY_NONE : c0;
    }
    if (lane < TOPK) {
      int e = (lane == 0) ? ek[0] : ((lane == 1) ? ek[1] : ek[2]);
      float sk = (lane == 0) ? pk[0] : ((lane == 1) ? pk[1] : pk[2]);
      const float total = dr::add_rn(dr::add_rn(dr::add_rn(pk[0], pk[2]), pk[1]), 1e-20f);
      const float w = dr::mul_rn(dr::div_rn(sk, total), rsf);
      s_pick[row * TOPK + lane] = e;
      indices[row * TOPK + lane] = e;
      if (weights_bf16) reinterpret_cast<unsigned short*>(weights_out)[row * TOPK + lane] = dr::to_bf16_rn(w);
      else reinterpret_cast<float*>(weights_out)[row * TOPK + lane] = w;
    }
  }
  __syncthreads();
  const int n = m * TOPK;
  int e = -1, rank = -1;
  if (tid < n) { e = s_pick[tid]; const int loc = e - local_start; if (loc >= 0 && loc < num_local) rank = atomicAdd(&s_cnt[loc], 1); }
  __syncthreads();
  const int sh = __ffs(tile) - 1;
  const int count = tid < num_local ? s_cnt[tid] : 0;
  const int own = (count + tile - 1) >> sh;
  int scan = own;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(FULL, scan, o); scan += lane >= o ? v : 0; }
  if (lane == 31) s_wsum[warp] = scan;
  __syncthreads();
  int first = scan - own, total_c = 0;
#pragma unroll
  for (int w = 0; w < K_WARPS; ++w) { const int v = s_wsum[w]; first += w < warp ? v : 0; total_c += v; }
  int* const e2p = tables; int* const p2t = e2p + width;
  int* const cta_expert = e2p + 2 * width; int* const cta_limit = e2p + 3 * width; int* const totals = e2p + 4 * width;
  if (tid < num_local) {
    s_cnt[tid] = first;
    for (int c = 0; c < own; ++c) { const int ci = first + c; cta_expert[ci] = tid; cta_limit[ci] = min((ci + 1) << sh, (first << sh) + count); }
  }
  if (tid == 0) { totals[0] = total_c; totals[1] = total_c << sh; }
  __syncthreads();
  if (tid < n) {
    if (rank >= 0) { const int perm = (s_cnt[e - local_start] << sh) + rank; e2p[tid] = perm; p2t[perm] = tid / TOPK; }
    else e2p[tid] = -1;
  }
}
"""


_draft_fused_kernels: dict = {}
#: The router GEMM shape the fused launch is compiled for: 128 experts over hidden 5120 (the DSpark draft bank).
FUSED_DRAFT_ROUTER_SHAPE = (128, 5120)


@functools.lru_cache(maxsize=1)
def _cuda_home() -> str:
    import os as _os

    return _os.environ.get("CUDA_HOME") or _os.environ.get("CUDA_PATH") or "/usr/local/cuda"


class _DraftFusedKernel:
    """The NVRTC build of ``_DRAFT_FUSED_SRC`` for one device and PDL setting."""

    def __init__(self, device_index: int, pdl: bool):
        import ctypes as _ct

        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        def check(res):
            err = res[0]
            ok = (
                err == cu.CUresult.CUDA_SUCCESS
                if isinstance(err, cu.CUresult)
                else err == nvrtc.nvrtcResult.NVRTC_SUCCESS
            )
            if not ok:
                raise RuntimeError(f"dspark_fused_draft_router_route: {err}")
            return res[1] if len(res) == 2 else res[1:]

        self._cu, self._check, self._ct = cu, check, _ct
        # the warps' reduction tiles, then 24 candidates (12 bytes each) of each of the 8 rows
        self.dyn_smem = ((16 * 16 * 17 * 4 + 15) & ~15) + 8 * 24 * 12
        prog = check(
            nvrtc.nvrtcCreateProgram(_DRAFT_FUSED_SRC.encode(), b"dspark_fused_dr.cu", 0, [], [])
        )
        major, minor = torch.cuda.get_device_capability(device_index)
        opts = [
            f"--gpu-architecture=sm_{major}{minor}a".encode(),
            b"-std=c++17",
            f"--include-path={_cuda_home()}/include".encode(),
        ]
        if pdl:
            opts.append(b"-DUSE_PDL")
        if nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0] != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            size = check(nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(
                "dspark_fused_draft_router_route: NVRTC failed:\n" + log.decode(errors="replace")
            )
        cubin = b" " * check(nvrtc.nvrtcGetCUBINSize(prog))
        check(nvrtc.nvrtcGetCUBIN(prog, cubin))
        nvrtc.nvrtcDestroyProgram(prog)
        self.cubin = cubin
        torch.zeros(1, device=torch.device("cuda", device_index))
        self.module = check(cu.cuModuleLoadData(cubin))
        self.fn = check(cu.cuModuleGetFunction(self.module, b"dspark_fused_draft_router_route"))
        self.pdl = pdl

    def launch(self, args) -> None:
        cu, _ct = self._cu, self._ct
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = 8, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 512, 1, 1
        cfg.sharedMemBytes = self.dyn_smem
        cfg.hStream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
        cfg.numAttrs = 0
        if self.pdl:
            attr = cu.CUlaunchAttribute()
            attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            attr.value.programmaticStreamSerializationAllowed = 1
            cfg.attrs = [attr]
            cfg.numAttrs = 1
        ptrs = (_ct.c_void_p * len(args))(*[_ct.addressof(a) for a in args])
        self._check(cu.cuLaunchKernelEx(cfg, self.fn, _ct.addressof(ptrs), 0))


def draft_tables_width(num_tokens: int, top_k: int, num_local: int, tile: int) -> int:
    """Columns of one tile's routing tables ([5, width]): every expanded pick, and the route maps read one past their
    padded rows (TRTLLM-Gen's getMaxNumCtasInBatchDim), as ``dspark_draft_route_mxfp8`` sizes them."""
    return max(num_tokens * top_k, _max_ctas(num_tokens, top_k, num_local, tile) * tile + 1)


def _get_draft_fused_kernel(device_index: int, pdl: bool) -> _DraftFusedKernel:
    """The build for up to 8 rows, made by its first eager call (the warm-up, on every rank); a failed build raises,
    and so does a CUDA-graph capture before that call."""
    key = (device_index, pdl)
    kernel = _draft_fused_kernels.get(key)
    if kernel is not None:
        return kernel
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"dspark_fused_draft_router_route: no kernel {key} in a CUDA-graph capture; an eager call builds it"
        )
    kernel = _draft_fused_kernels[key] = _DraftFusedKernel(*key)
    return kernel


def fused_draft_router_route_mxfp8_tables(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    weights_dtype: torch.dtype,
    local_start: int,
    num_local: int,
    tile: int = 8,
) -> Optional[tuple]:
    """SM107 router GEMM, biased top-3, MXFP8 quant and local tile tables in one launch: the bits of
    ``bf16_lowm_linear`` then ``dspark_draft_route_mxfp8`` (up to row order in an expert); None past 8 tokens."""
    from tensorrt_llm._utils import get_sm_version

    num_tokens = x.shape[0] if x.dim() == 2 else 0
    if (
        get_sm_version() != 107
        or not 0 < num_tokens <= ROUTING_TABLES_MAX_TOKENS
        or x.dtype != torch.bfloat16
        or x.shape[1] != FUSED_DRAFT_ROUTER_SHAPE[1]
        or not x.is_contiguous()
        or router_weight.dtype != torch.bfloat16
        or tuple(router_weight.shape) != FUSED_DRAFT_ROUTER_SHAPE
        or not router_weight.is_contiguous()
        or bias.dtype != torch.float32
        or tuple(bias.shape) != (FUSED_DRAFT_ROUTER_SHAPE[0],)
        or not bias.is_contiguous()
        or top_k != 3
        or weights_dtype not in (torch.float32, torch.bfloat16)
        or not 0 < num_local <= FUSED_DRAFT_ROUTER_SHAPE[0]
        or not (0 <= local_start and local_start + num_local <= FUSED_DRAFT_ROUTER_SHAPE[0])
        or tile <= 0
        or (tile & (tile - 1)) != 0
    ):
        return None
    # Allocations and row views of them are aligned, so a misaligned operand is a caller error, not a kernel choice.
    for name, t in (("x", x), ("router_weight", router_weight)):
        if t.data_ptr() % 16:
            raise ValueError(f"dspark_fused_draft_router_route: {name} is not 16-byte aligned")
    import ctypes as _ct

    kernel = _get_draft_fused_kernel(x.device.index or 0, _ENABLE_PDL)
    from tensorrt_llm.logger import logger

    logger.info_once(
        "DSpark draft MoE: SM107 fused draft router GEMM + route + MXFP8 quant + tables launch engaged "
        f"({num_tokens} tokens, {num_local} local experts from {local_start}, tile {tile})",
        key=("dspark_fused_draft_router", num_tokens, local_start),
    )
    hidden = x.shape[1]
    device = x.device
    width = draft_tables_width(num_tokens, top_k, num_local, tile)
    tables = torch.empty((5, width), dtype=torch.int32, device=device)
    indices = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
    weights = torch.empty((num_tokens, top_k), dtype=weights_dtype, device=device)
    x_fp8 = torch.empty((num_tokens, hidden // 4), dtype=torch.int32, device=device)
    x_sf = torch.empty((num_tokens, hidden // MXFP8_BLOCK), dtype=torch.uint8, device=device)
    args = [
        _ct.c_uint64(x.data_ptr()),
        _ct.c_uint64(router_weight.data_ptr()),
        _ct.c_uint64(bias.data_ptr()),
        _ct.c_uint64(indices.data_ptr()),
        _ct.c_uint64(weights.data_ptr()),
        _ct.c_uint64(x_fp8.data_ptr()),
        _ct.c_uint64(x_sf.data_ptr()),
        _ct.c_uint64(tables.data_ptr()),
        _ct.c_float(routed_scaling_factor),
        _ct.c_int32(num_tokens),
        _ct.c_int32(1 if weights_dtype == torch.bfloat16 else 0),
        _ct.c_int32(width),
        _ct.c_int32(tile),
        _ct.c_int32(local_start),
        _ct.c_int32(num_local),
    ]
    kernel.launch(args)
    return indices, weights, x_fp8.view(torch.float8_e4m3fn), x_sf, tables
