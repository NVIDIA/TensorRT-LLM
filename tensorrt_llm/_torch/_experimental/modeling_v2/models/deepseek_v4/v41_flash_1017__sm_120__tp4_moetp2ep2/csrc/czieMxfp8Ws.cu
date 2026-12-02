/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Dense MXFP8 GEMM for sm_120 (cz-inference-engine idea 761, landing 430; recipes/deepseek_v41/kernels/mxfp8_ws.cu at
// main 217fcdc4): out[M, N] (BF16) = xq[M, K] (E4M3, 1x32 UE8M0 scales) @ w[N, K]^T (E4M3, 32x32 UE8M0 block
// scales), persistent and warp-specialized. Device code is czie's, line for line (Prob / Params are the header's
// CzieMxfp8WsProblem / CzieMxfp8WsParams); the host side (tensor-map encoding, checks) is in czieMxfp8WsOp.cpp.
//
// Per element: ONE FP32 chain, starting at 0, the K = 32
//   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
// in ascending k, then BF16 RNE: the chain FlashInfer mm_mxfp8's CUTLASS / b12x arms run (czie dp_arms_check job 4765:
// their outputs are bitwise each other's; czie job 5171: this kernel torch.equal the CUTLASS arm). The k-step size BK
// (64 or 128) only groups the same MMA sequence into smem stages. No transcendental math: the output does not depend
// on --use_fast_math.
//
// Schedule:
//   * persistent grid (<= one CTA per SM); CTA b runs tiles b, b + grid, ... of a concatenated tile list of up to
//     MAXP problems (each its own A / W / scales / out / M / N / K); inside a problem tiles are M-fastest;
//   * warp NCW (lane 0) is the producer: per k-step one TMA for the A tile [128, BK] and one for the W tile [BN, BK]
//     (SWIZZLE_128B for BK 128, SWIZZLE_64B for BK 64; OOB rows zero), and per 128 of k one 512-byte bulk copy of the
//     activation-scale chunk (the 128x4 swizzled layout: a tile's 128 rows x 4 k-blocks are contiguous) into a small
//     scale ring, all on the k-step's FULL mbarrier (expect_tx);
//   * warps 0..7 (2 along M x 4 along N, warp tile 64 x BN/4) consume: wait FULL by parity, ldmatrix + MMAs, then one
//     arrive per warp on the slot's EMPTY mbarrier after the slot's last MMA consumed its ldmatrix registers. The
//     ring runs across tiles, so the next tile's first slots land during this tile's last k-steps and its epilogue;
//     m16 sub-tiles past M are skipped;
//   * the weight block scale (one UE8M0 byte per 32 rows x 32 k) is read from the raw [N/32, K/32] scale tensor:
//     one u32 (4 k-blocks) per 32 columns per 128 of k, prefetched a chunk ahead.
// TMA destinations are .shared::cta (czie idea 480: the .shared::cluster form lowers to CALL.ABS on sm_120a); czie job
// 5155 (cuobjdump): <128, 128, 3> 163 registers, no stack / local / spills, 0 CALL.ABS, 100912 B dynamic smem.

#include "deepseek_v4/v41_flash_1017__sm_120__tp4_moetp2ep2/csrc/czieMxfp8Ws.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// mma kind::mxf8f6f4.block_scale needs an sm_120 arch- or family-specific target (120a / 120f); the target builds
// ARCHS 120f.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200)                                                                  \
    && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || defined(__CUDA_ARCH_SPECIFIC__))
#define CZIE_MXFP8_WS_ENABLED 1
#else
#define CZIE_MXFP8_WS_ENABLED 0
#endif

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

namespace
{

constexpr int BM = kCzieMxfp8WsBM;
constexpr int NCW = 8;                               // consumer warps
constexpr int THREADS = (NCW + 1) * 32;              // + 1 producer warp
constexpr int MAXP = kCzieMxfp8WsMaxProblems;        // problems per launch
constexpr int SFA_BYTES = kCzieMxfp8WsSfaChunkBytes; // 128 rows x 4 k-blocks (one 128x4 swizzle chunk)
static_assert(BM == 128 && SFA_BYTES == 512, "mxfp8_ws: the scale chunk is 128 rows x 4 k-blocks");

using Prob = CzieMxfp8WsProblem;
using Params = CzieMxfp8WsParams;

template <int BN, int BK, int STAGES, bool EPI>
struct Cfg {
  static constexpr int STG = EPI ? BM * BN * 2 : 0;  // BF16 staging tile for the TMA-store epilogue
  static constexpr int WN = 4, WM = 2;               // consumer warps along N / M
  static constexpr int MI = BM / WM / 16;            // m16 tiles per warp (4)
  static constexpr int WNC = BN / WN;                // columns per warp (32 or 64)
  static constexpr int NT = WNC / 8;                 // n8 tiles per warp
  static constexpr int NSB = WNC / 32;               // weight row blocks per warp
  static constexpr int KS = BK / 32;                 // K = 32 MMAs per k-step
  static constexpr int R = 128 / BK;                 // k-steps per scale chunk
  static constexpr int SST = (STAGES + 2 * R - 2) / R;   // scale-ring slots: SST * R >= STAGES + R - 1
  static constexpr int A_BYTES = BM * BK;
  static constexpr int B_BYTES = BN * BK;
  static constexpr int STAGE = A_BYTES + B_BYTES;
  static constexpr int SMEM = 1024 + STAGES * STAGE + STG + SST * SFA_BYTES + 16 * STAGES;
  static constexpr bool DB = NT <= 4;                // double-buffer fragments (register budget)
  static_assert(WN * WM == NCW && NT % 2 == 0 && (BK == 64 || BK == 128), "config");
  static_assert(!EPI || BN % 64 == 0, "epilogue stores 64-column halves");
  static_assert(SMEM <= 101376, "mxfp8_ws: shared memory");
};

#if CZIE_MXFP8_WS_ENABLED

// byte offset of 16-byte chunk ch of row r in a [rows, BK] tile written by TMA with SWIZZLE_{BK}B
template <int BK>
__device__ __forceinline__ uint32_t soff(int r, int ch) {
  if constexpr (BK == 128) return (uint32_t)(r * 128 + ((ch ^ (r & 7)) << 4));
  else return (uint32_t)(r * 64 + ((ch ^ ((r >> 1) & 3)) << 4));
}

__device__ __forceinline__ void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], const uint32_t b0, const uint32_t b1,
                                         uint32_t sfa, uint32_t sfb, uint16_t bid) {
  const uint16_t z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(bid), "h"(z), "r"(sfb),
        "h"(bid), "h"(z));
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ uint32_t ld_shared_u32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr) : "memory");
  return v;
}

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}

__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  // bounded: a copy that never lands (bad map / tx count) traps instead of hanging the stream
  for (uint32_t it = 0;; ++it) {
    uint32_t done;
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(done)
        : "r"(bar), "r"(parity)
        : "memory");
    if (done) return;
    if (it > (1u << 26)) __trap();
  }
}

// .shared::cta destinations (idea 480: the .shared::cluster form lowers to CALL.ABS on sm_120a)
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* tm, int c0, int c1, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
      "l"(tm), "r"(c0), "r"(c1), "r"(bar)
      : "memory");
}

__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar)
               : "memory");
}

__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "r"(r0), "r"(r1),
               "r"(r2), "r"(r3)
               : "memory");
}

__device__ __forceinline__ void tma_store_2d(const CUtensorMap* tm, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n" ::"l"(tm), "r"(src),
               "r"(c0), "r"(c1)
               : "memory");
}

__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
__device__ __forceinline__ void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void consumers_sync() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

__device__ __forceinline__ uint32_t pk_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ int find_prob(const Params& P, int t) {
  int p = 0;
#pragma unroll 1
  while (p + 1 < P.np && t >= P.p[p + 1].tile0) ++p;
  return p;
}

template <class C>
__device__ __forceinline__ void load_frags(int ks, uint32_t (&fa)[C::MI][4], uint32_t (&fb)[C::NT][2], uint32_t a_s,
                                           uint32_t b_s, int lane, int row0, int wn, int rows) {
  const int lj = lane >> 3, lr = lane & 7;
#pragma unroll
  for (int mi = 0; mi < C::MI; ++mi) {
    if (mi == 0 || row0 + mi * 16 < rows) {
      const int r = row0 + mi * 16 + (lj & 1) * 8 + lr;
      ldsm_x4(fa[mi], a_s + soff<C::KS * 32>(r, 2 * ks + (lj >> 1)));
    }
  }
#pragma unroll
  for (int np = 0; np < C::NT / 2; ++np) {
    const int r = wn * C::WNC + (2 * np + (lj >> 1)) * 8 + lr;
    uint32_t q[4];
    ldsm_x4(q, b_s + soff<C::KS * 32>(r, 2 * ks + (lj & 1)));
    fb[2 * np][0] = q[0]; fb[2 * np][1] = q[1]; fb[2 * np + 1][0] = q[2]; fb[2 * np + 1][1] = q[3];
  }
}

// one k-step: its KS K = 32 MMAs ascending; kb0 = index of its first k-block inside the 4-block scale chunk
template <class C>
__device__ __forceinline__ void compute_slot(float (&acc)[C::MI][C::NT][4], uint32_t a_s, uint32_t b_s, uint32_t sf_s,
                                             const uint32_t (&sfb)[C::NSB], int kb0, int lane, int wm, int wn,
                                             int rows) {
  constexpr int MI = C::MI, NT = C::NT;
  const int g = lane >> 2;
  const int row0 = wm * MI * 16;
  if (row0 >= rows) return;
  uint32_t sfa[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int r = row0 + mi * 16 + (lane & 1) * 8 + g;
    sfa[mi] = ld_shared_u32(sf_s + (r & 31) * 16 + (r >> 5) * 4);
  }
  if constexpr (C::DB) {
    // fragments double-buffered: ks + 1's ldmatrix are issued before ks's MMAs (every asm here is volatile, so
    // program order is issue order). The MMA sequence per accumulator is unchanged (ks ascending).
    uint32_t a[2][MI][4];
    uint32_t b[2][NT][2];
    load_frags<C>(0, a[0], b[0], a_s, b_s, lane, row0, wn, rows);
#pragma unroll
    for (int ks = 0; ks < C::KS; ++ks) {
      if (ks + 1 < C::KS) load_frags<C>(ks + 1, a[(ks + 1) & 1], b[(ks + 1) & 1], a_s, b_s, lane, row0, wn, rows);
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        if (mi == 0 || row0 + mi * 16 < rows) {
#pragma unroll
          for (int nt = 0; nt < NT; ++nt)
            mma_e4m3(acc[mi][nt], a[ks & 1][mi], b[ks & 1][nt][0], b[ks & 1][nt][1], sfa[mi], sfb[nt / 4],
                     (uint16_t)(kb0 + ks));
        }
      }
    }
  } else {
    // register-lean order (128 accumulators under the 168-register cap of 9 warps): all A fragments of ks, then
    // one n16 pair of B fragments at a time. Each accumulator still sees its MMAs in ks order.
    const int lj = lane >> 3, lr = lane & 7;
#pragma unroll
    for (int ks = 0; ks < C::KS; ++ks) {
      uint32_t a[MI][4];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        if (mi == 0 || row0 + mi * 16 < rows) {
          const int r = row0 + mi * 16 + (lj & 1) * 8 + lr;
          ldsm_x4(a[mi], a_s + soff<C::KS * 32>(r, 2 * ks + (lj >> 1)));
        }
      }
#pragma unroll
      for (int np = 0; np < NT / 2; ++np) {
        const int r = wn * C::WNC + (2 * np + (lj >> 1)) * 8 + lr;
        uint32_t q[4];
        ldsm_x4(q, b_s + soff<C::KS * 32>(r, 2 * ks + (lj & 1)));
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          if (mi == 0 || row0 + mi * 16 < rows) {
            mma_e4m3(acc[mi][2 * np], a[mi], q[0], q[1], sfa[mi], sfb[np / 2], (uint16_t)(kb0 + ks));
            mma_e4m3(acc[mi][2 * np + 1], a[mi], q[2], q[3], sfa[mi], sfb[np / 2], (uint16_t)(kb0 + ks));
          }
        }
      }
    }
  }
}

#endif // CZIE_MXFP8_WS_ENABLED

template <int BN, int BK, int STAGES, bool EPI>
__global__ void __launch_bounds__(THREADS, 1) mxfp8_ws_kernel(const __grid_constant__ Params P) {
#if CZIE_MXFP8_WS_ENABLED
  using C = Cfg<BN, BK, STAGES, EPI>;
  constexpr int MI = C::MI, NT = C::NT, R = C::R, SST = C::SST;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  const uint32_t sA = base;                                   // [STAGES][BM][BK], 1024-aligned
  const uint32_t sB = sA + STAGES * C::A_BYTES;               // [STAGES][BN][BK]
  const uint32_t sStg = sB + STAGES * C::B_BYTES;             // [BN / 64][BM][128 B] BF16 staging (EPI), swizzled
  const uint32_t sSF = sStg + C::STG;                         // [SST][512]
  const uint32_t sFull = sSF + SST * SFA_BYTES;               // [STAGES] u64
  const uint32_t sEmpty = sFull + 8 * STAGES;                 // [STAGES] u64

  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(sFull + 8 * s, 1);           // the producer's expect_tx arrive (+ the copies' tx bytes)
      mbar_init(sEmpty + 8 * s, NCW);        // one arrive per consumer warp
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::);
    asm volatile("fence.proxy.async.shared::cta;\n" ::);
  }
  __syncthreads();

  if (warp == NCW) {
    // ---------------- producer (lane 0) ----------------
    if (lane != 0) return;
    uint32_t it = 0;                                          // k-steps issued by this CTA (all tiles)
    for (int t = blockIdx.x; t < P.total; t += gridDim.x) {
      const int p = find_prob(P, t);
      const Prob& q = P.p[p];
      const int local = t - q.tile0;
      const int mt = local % q.MT, nt = local / q.MT;
      const int KT = q.K / BK;
      const uint8_t* sfa = q.sfa + (size_t)mt * (q.K / 128) * SFA_BYTES;
      for (int kt = 0; kt < KT; ++kt, ++it) {
        const uint32_t slot = it % STAGES;
        const uint32_t use = it / STAGES;
        if (use > 0) mbar_wait(sEmpty + 8 * slot, (use - 1) & 1);
        const uint32_t full = sFull + 8 * slot;
        const bool chunk = (kt % R) == 0;                    // tiles start at it % R == 0 (K % 128 == 0)
        mbar_expect_tx(full, C::STAGE + (chunk ? SFA_BYTES : 0));
        tma_2d(sA + slot * C::A_BYTES, &P.ma[p], kt * BK, mt * BM, full);
        tma_2d(sB + slot * C::B_BYTES, &P.mb[p], kt * BK, nt * BN, full);
        if (chunk) bulk_g2s(sSF + ((it / R) % SST) * SFA_BYTES, sfa + (size_t)(kt / R) * SFA_BYTES, SFA_BYTES, full);
      }
    }
    return;
  }

  // ---------------- consumer warps 0..NCW-1 ----------------
  const int wm = warp / C::WN, wn = warp % C::WN;
  const int g = lane >> 2, tq = lane & 3;
  uint32_t it = 0;
  for (int t = blockIdx.x; t < P.total; t += gridDim.x) {
    const int p = find_prob(P, t);
    const Prob& q = P.p[p];
    const int local = t - q.tile0;
    const int mt = local % q.MT, nt = local / q.MT;
    const int KT = q.K / BK;
    const int KC = q.K / 128;
    const int rows = q.M - mt * BM;
    const uint32_t* sfb_p[C::NSB];
    uint32_t sfb[C::NSB], sfb_next[C::NSB];
#pragma unroll
    for (int sb = 0; sb < C::NSB; ++sb) {
      sfb_p[sb] = reinterpret_cast<const uint32_t*>(q.sfb + (long long)(nt * (BN / 32) + wn * C::NSB + sb) * q.sfb_ld);
      sfb_next[sb] = __ldg(sfb_p[sb]);
      sfb[sb] = 0;
    }
    float acc[MI][NT][4];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;
    for (int kt = 0; kt < KT; ++kt, ++it) {
      const uint32_t slot = it % STAGES;
      if (kt % R == 0) {
        const int c = kt / R;
#pragma unroll
        for (int sb = 0; sb < C::NSB; ++sb) {
          sfb[sb] = sfb_next[sb];
          if (c + 1 < KC) sfb_next[sb] = __ldg(sfb_p[sb] + c + 1);
        }
      }
      mbar_wait(sFull + 8 * slot, (it / STAGES) & 1);
      compute_slot<C>(acc, sA + slot * C::A_BYTES, sB + slot * C::B_BYTES, sSF + ((it / R) % SST) * SFA_BYTES, sfb,
                      (kt % R) * C::KS, lane, wm, wn, rows);
      __syncwarp();
      if (lane == 0) mbar_arrive(sEmpty + 8 * slot);
    }
    if constexpr (EPI) {
      // epilogue: BF16 RNE into the swizzled staging tile (stmatrix), then TMA stores of its 64-column halves
      // (rows >= M clipped by the map); the consumers go straight on to the next tile's MMAs. The staging tile is
      // reused only after the previous tile's stores have read it (wait_group.read by the issuing thread + barrier).
      if (warp == 0 && lane == 0) bulk_wait_read0();
      consumers_sync();
      const int lj = lane >> 3, lr = lane & 7;
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int n8 = 0; n8 < NT; n8 += 2) {
          const int row = wm * MI * 16 + mi * 16 + (lj & 1) * 8 + lr;
          const int col = wn * C::WNC + (n8 + (lj >> 1)) * 8;
          const uint32_t addr = sStg + (col >> 6) * (BM * 128) + row * 128 + ((((col & 63) >> 3) ^ (row & 7)) << 4);
          stsm_x4(addr, pk_bf16(acc[mi][n8][0], acc[mi][n8][1]), pk_bf16(acc[mi][n8][2], acc[mi][n8][3]),
                  pk_bf16(acc[mi][n8 + 1][0], acc[mi][n8 + 1][1]), pk_bf16(acc[mi][n8 + 1][2], acc[mi][n8 + 1][3]));
        }
      fence_async_smem();
      consumers_sync();
      if (warp == 0 && lane == 0) {
#pragma unroll
        for (int h = 0; h < BN / 64; ++h) tma_store_2d(&P.mo[p], sStg + h * (BM * 128), nt * BN + h * 64, mt * BM);
        bulk_commit();
      }
    } else {
      // epilogue: BF16 RNE, bf16x2 stores straight from the accumulators
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const int lrow = wm * MI * 16 + mi * 16 + hr * 8 + g;
          if (lrow < rows) {
            __nv_bfloat16* orow = q.out + (long long)(mt * BM + lrow) * q.ldo + nt * BN + wn * C::WNC + tq * 2;
#pragma unroll
            for (int n8 = 0; n8 < NT; ++n8)
              *reinterpret_cast<__nv_bfloat162*>(orow + n8 * 8) =
                  __floats2bfloat162_rn(acc[mi][n8][hr * 2], acc[mi][n8][hr * 2 + 1]);
          }
        }
    }
  }
  if constexpr (EPI) {
    if (warp == 0 && lane == 0) bulk_wait0();                // stores complete before the CTA's smem goes away
  }
#endif // CZIE_MXFP8_WS_ENABLED (other targets: empty body; the op checks SM12x on the host)
}

template <int BN, int BK, int STAGES, bool EPI>
void launch(Params const& P, int32_t numCtas, cudaStream_t st)
{
    constexpr int SM = Cfg<BN, BK, STAGES, EPI>::SMEM;
    auto kernel = mxfp8_ws_kernel<BN, BK, STAGES, EPI>;
    // a host-side function attribute (legal during stream capture): set on every launch so each device / context of
    // the process has it
    TLLM_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
    int64_t grid = numCtas > 0 ? numCtas : 1;
    if (grid > P.total)
    {
        grid = P.total;
    }
    kernel<<<static_cast<unsigned>(grid), THREADS, SM, st>>>(P);
    TLLM_CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool czieMxfp8WsConfigSupported(int32_t bn, int32_t bk, int32_t stages, bool epi)
{
    return (bn == 128 && bk == 128 && stages == 3 && !epi) || (bn == 128 && bk == 64 && stages == 4 && epi)
        || (bn == 128 && bk == 128 && stages == 2 && epi) || (bn == 256 && bk == 128 && stages == 2 && !epi);
}

void invokeCzieMxfp8Ws(
    CzieMxfp8WsParams const& params, int32_t bn, int32_t bk, int32_t stages, bool epi, int32_t numCtas,
    cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(params.np >= 1 && params.np <= MAXP, "mxfp8_ws: 1..8 problems");
    if (params.total <= 0)
    {
        return;
    }
    if (bn == 128 && bk == 128 && stages == 3 && !epi)
    {
        launch<128, 128, 3, false>(params, numCtas, stream);
    }
    else if (bn == 128 && bk == 64 && stages == 4 && epi)
    {
        launch<128, 64, 4, true>(params, numCtas, stream);
    }
    else if (bn == 128 && bk == 128 && stages == 2 && epi)
    {
        launch<128, 128, 2, true>(params, numCtas, stream);
    }
    else if (bn == 256 && bk == 128 && stages == 2 && !epi)
    {
        launch<256, 128, 2, false>(params, numCtas, stream);
    }
    else
    {
        TLLM_CHECK_WITH_INFO(false,
            "mxfp8_ws: (bn, bk, stages, epi) in (128,128,3,0), (128,64,4,1), (128,128,2,1), (256,128,2,0)");
    }
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
