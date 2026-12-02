# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Lamport reduce-scatter and attention-input all-gather for the row-sharded decode step of the Muse Spark Open TEP4 layer.

``musespark_open_decode_collectives`` moves the decode step's data with peer-push kernels whose readiness is a fence, a flag
store and a poll per tile. The two reduce-scatters of a layer (the output projection's ``[rows, 8192]`` partials and the experts'
``[rows, 4096]`` partials, ``rows = 4 m``) run here instead as one NVRTC CUDA launch each in which the data is its own flag
(Lamport): a rank stores its partial of every other owner's rows into that owner's receive area, then polls its own receive area
for the three other ranks' partials of its rows. The attention-input all-gather (``[m, 8192]`` BF16 shard rows to every rank) can run
the same way (``ag_attn``).

Protocol of a reduce-scatter launch (``rs_attn`` / ``rs_moe``; one block per ``ROWS`` rows of the shard, ``THREADS`` threads, each thread
owns ``VPR / THREADS`` 16-byte vectors of every row; the rank is a compile-time constant of the build):

1. A thread loads its vectors of the three peer-bound partial rows, replaces every 32-bit word equal to the sentinel
   ``0x80000000`` by ``0`` and stores the vector into slot ``(source = this rank, row)`` of the owner's receive area
   (``st.relaxed.sys.global.v4``).
2. It polls the three slots ``(source, row)`` of its own receive area (``ld.relaxed.sys.global.v4``) until none of the four words
   of a vector is the sentinel; after a round only the vectors still holding a sentinel word are read again, all loads of a round in
   flight together. A vector the hardware delivers in pieces is re-read until every word has arrived.
3. It sums the four ranks' vectors, this rank's own partial row read from its input, in rank order in FP32 from ``+0`` and rounds
   once to BF16 (``cvt.rn.bf16x2.f32``): the arithmetic of the MNNVL reduce-scatter and of the peer-push kernel this replaces. A
   word replaced in step 1 held BF16 ``-0`` in its high half and ``+0`` in its low half; an addend ``-0`` and an addend ``+0`` give the
   same sum from ``+0``, so the sums are bitwise those of the unsanitized inputs and a sum is never ``-0``.
4. It stores the sum to the output and writes the sentinel back into the slots it consumed (``st.global.v4``).

Protocol of the gather launch (``ag_attn``): a thread stores its shard vectors, with the same replacement (BF16 ``-0`` over ``+0``
arrives as ``+0``, on every rank alike, the sender's own copy included), into rows ``me * m + row`` of every rank's receive area, then
polls rows ``s * m + row`` of its own area for the three other sources. The rows are read by the QKV projection and the attention after the
launch; the sentinel goes back into the rows of the step in the next ``rs_attn`` launch of the layer (its ``gclear`` argument), which
runs after those readers.

Why one receive slot per source and kind is enough (no double buffer). Every slot has one writer (the source rank's thread of that
vector) and one reader (the owner's thread of that vector). The next write into a slot is the same kind's launch of the next layer
(or step). Between the owner's retire in launch ``n`` and a peer's store of launch ``n + 1`` into that slot lies, on the peer, the
peer's three other collectives of the layer, each of which waits for data this owner stores only in a later kernel of its own
stream than the retire (kernels of one stream complete in order; none of these kernels is launched with programmatic dependent
launch behind this one). A peer can therefore not store into a slot of launch ``n + 1`` before the owner's launch ``n`` retired it;
the same chain holds for the gather rows, re-armed by the layer's ``rs_attn``. The contract is that of the peer-push collectives: no two
calls of one kind without a collective that needs every rank's data between them; two adjacent calls of one kind under skew can lose a
slot (the tests of the build show it).

Progress. A block stores before it polls and polls only slots written by the same block index of the peers; with blocks dispatched
in grid order on every rank, the lowest unfinished block is resident on every rank, stores and finishes, so every block finishes even
when the grid exceeds what is resident at once.

Default off. Nothing here is reached unless ``MUSESPARK_OPEN_DECODE_SEQUENCE_PARALLEL`` is set (see ``musespark_open_decode_collectives``).

Prior art: the transport is the one of ``finalize_allreduce_transport`` (sentinel word, stale-only polls, retire by the reader) and
of ``ops/allreduce/post_attn_hop_wide`` of this target, here with one fixed slot per source, in a row-major reduce-scatter and gather. The
open upstream change https://github.com/NVIDIA/TensorRT-LLM/pull/22537 runs the same two collectives of another model's attention-DP MoE
round trip as Lamport launches (rotating slots in place of the reader's retire, a device slot counter).
"""

from __future__ import annotations

import ctypes
from typing import Dict, Tuple

import torch

WORLD = 4
#: ``[rows, W]`` BF16 rows in 16-byte vectors: the output projection (W = 8192) and the experts (W = 4096).
VPR_ATTN = 8192 * 2 // 16
VPR_MOE = 4096 * 2 // 16
MAX_SHARD = 256
SENTINEL = 0x80000000

SRC = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
#define WORLD 4
#define SENT 0x80000000u
#ifndef ME
#error "ME (this rank) is a build constant"
#endif
#ifndef POLL_BOUND
#define POLL_BOUND 0
#endif
#ifndef MAXSHARD
#define MAXSHARD 256
#endif
#ifndef NC_NO_SANITIZE
#define NC_NO_SANITIZE 0
#endif
#ifndef NC_NO_RETIRE
#define NC_NO_RETIRE 0
#endif
#ifndef NC_SLOT_COLLIDE
#define NC_SLOT_COLLIDE 0
#endif
#ifndef NC_FIRST_WORD_ONLY
#define NC_FIRST_WORD_ONLY 0
#endif
#ifndef ATTN_THREADS
#define ATTN_THREADS 256
#endif
#ifndef ATTN_ROWS
#define ATTN_ROWS 1
#endif
#ifndef MOE_THREADS
#define MOE_THREADS 256
#endif
#ifndef MOE_ROWS
#define MOE_ROWS 1
#endif
#if NC_SLOT_COLLIDE
#define SLOT(s) ((s) & 1)
#else
#define SLOT(s) (s)
#endif

__device__ __forceinline__ uint4 ld_poll(const uint4* p) {
  uint4 q;
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w) : "l"(p) : "memory");
  return q;
}
__device__ __forceinline__ void st_peer(uint4* p, uint4 q) {
  asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w) : "memory");
}
__device__ __forceinline__ void st_plain(uint4* p, uint4 q) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w) : "memory");
}
__device__ __forceinline__ bool stale4(uint4 q) {
#if NC_FIRST_WORD_ONLY
  return q.x == SENT;
#else
  return (q.x == SENT) | (q.y == SENT) | (q.z == SENT) | (q.w == SENT);
#endif
}
__device__ __forceinline__ uint4 clean4(uint4 q) {
#if !NC_NO_SANITIZE
  q.x = (q.x == SENT) ? 0u : q.x;
  q.y = (q.y == SENT) ? 0u : q.y;
  q.z = (q.z == SENT) ? 0u : q.z;
  q.w = (q.w == SENT) ? 0u : q.w;
#endif
  return q;
}
__device__ __forceinline__ float bf_lo(u32 w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(u32 w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ u32 pack_bf16x2(float lo, float hi) {
  u32 d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ void nap(u32 ns) {
  while (ns) { const u32 t = ns > 500000u ? 500000u : ns; __nanosleep(t); ns -= t; }
}

template <int VPR, int THREADS, int ROWS>
__device__ __forceinline__ void rs_body(const uint4* __restrict__ x, uint4* __restrict__ out,
                                        uint4* s0, uint4* s1, uint4* s2, uint4* s3, int m,
                                        u32 skew_a, u32 skew_b, int* fail, uint4* gclear, int gvecs) {
  static_assert(VPR % THREADS == 0, "a thread owns whole vectors");
  constexpr int VPT = VPR / THREADS;
  uint4* slab[WORLD] = {s0, s1, s2, s3};
  const int tid = threadIdx.x;
  const int row0 = blockIdx.x * ROWS;
  const uint4 sentvec = make_uint4(SENT, SENT, SENT, SENT);

  // The attention gather's receive area was consumed before this launch (the QKV projection and the attention come between the gather and
  // the output projection): arm it again for the next layer's gather.
  for (int i = blockIdx.x * THREADS + tid; i < gvecs; i += gridDim.x * THREADS) st_plain(gclear + i, sentvec);

  uint4 own[ROWS][VPT];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int k = 0; k < VPT; ++k)
      own[r][k] = x[(size_t)(ME * m + row0 + r) * VPR + tid + k * THREADS];

  // 1. every peer-bound vector loaded first, then stored (sanitized) into the owner's slot of this source
  uint4 q[WORLD - 1][ROWS][VPT];
#pragma unroll
  for (int d = 1; d < WORLD; ++d) {
    const int p = (ME + d) & 3;
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
      for (int k = 0; k < VPT; ++k)
        q[d - 1][r][k] = x[(size_t)(p * m + row0 + r) * VPR + tid + k * THREADS];
  }
#pragma unroll
  for (int d = 1; d < WORLD; ++d) {
    const int p = (ME + d) & 3;
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
      for (int k = 0; k < VPT; ++k)
        st_peer(slab[p] + (size_t)(SLOT(ME) * MAXSHARD + row0 + r) * VPR + tid + k * THREADS, clean4(q[d - 1][r][k]));
  }
  if (skew_a) nap(skew_a);

  // 2. poll this rank's slots for the three other sources, stale vectors only
  uint4 v[WORLD - 1][ROWS][VPT];
#pragma unroll
  for (int d = 0; d < WORLD - 1; ++d)
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
      for (int k = 0; k < VPT; ++k) v[d][r][k] = sentvec;
  int rounds = 0;
  bool pending = true;
  while (pending) {
#pragma unroll
    for (int d = 1; d < WORLD; ++d) {
      const int s = (ME + d) & 3;
#pragma unroll
      for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int k = 0; k < VPT; ++k)
          if (stale4(v[d - 1][r][k]))
            v[d - 1][r][k] = ld_poll(slab[ME] + (size_t)(SLOT(s) * MAXSHARD + row0 + r) * VPR + tid + k * THREADS);
    }
    pending = false;
#pragma unroll
    for (int d = 0; d < WORLD - 1; ++d)
#pragma unroll
      for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int k = 0; k < VPT; ++k) pending |= stale4(v[d][r][k]);
#if POLL_BOUND
    if (pending && ++rounds >= POLL_BOUND) { atomicAdd(fail, 1); break; }
#endif
  }
  if (skew_b) nap(skew_b);

  // 3. rank-order FP32 sums from +0, one rounding to BF16; 4. the sums out, the sentinel back into the consumed slots
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int k = 0; k < VPT; ++k) {
      uint4 srcv[WORLD];
#pragma unroll
      for (int s = 0; s < WORLD; ++s) {
        const int dd = (s - ME) & 3;
        srcv[s] = (dd == 0) ? own[r][k] : v[dd > 0 ? dd - 1 : 0][r][k];
      }
      u32 res[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float lo = 0.0f, hi = 0.0f;
#pragma unroll
        for (int s = 0; s < WORLD; ++s) {
          const u32 w = (&srcv[s].x)[c];
          lo = lo + bf_lo(w);
          hi = hi + bf_hi(w);
        }
        res[c] = pack_bf16x2(lo, hi);
      }
      st_plain(out + (size_t)(row0 + r) * VPR + tid + k * THREADS, make_uint4(res[0], res[1], res[2], res[3]));
    }
#if !NC_NO_RETIRE
#pragma unroll
  for (int d = 1; d < WORLD; ++d) {
    const int s = (ME + d) & 3;
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
      for (int k = 0; k < VPT; ++k)
        st_plain(slab[ME] + (size_t)(SLOT(s) * MAXSHARD + row0 + r) * VPR + tid + k * THREADS, sentvec);
  }
#endif
}

extern "C" __global__ void __launch_bounds__(ATTN_THREADS)
rs_attn(const uint4* __restrict__ x, uint4* __restrict__ out, uint4* s0, uint4* s1, uint4* s2, uint4* s3, int m,
        u32 skew_a, u32 skew_b, int* fail, uint4* gclear, int gvecs) {
  rs_body<1024, ATTN_THREADS, ATTN_ROWS>(x, out, s0, s1, s2, s3, m, skew_a, skew_b, fail, gclear, gvecs);
}
extern "C" __global__ void __launch_bounds__(MOE_THREADS)
rs_moe(const uint4* __restrict__ x, uint4* __restrict__ out, uint4* s0, uint4* s1, uint4* s2, uint4* s3, int m,
       u32 skew_a, u32 skew_b, int* fail) {
  rs_body<512, MOE_THREADS, MOE_ROWS>(x, out, s0, s1, s2, s3, m, skew_a, skew_b, fail, (uint4*)0, 0);
}

// The attention-input all-gather as a Lamport launch: this rank's [m, 8192] BF16 shard rows (-0 as +0) into rows (ME * m + row) of every
// rank's receive area, own included, then a poll of the three other ranks' rows of this rank's area. The sentinel goes back into the
// area in the next rs_attn launch (its gclear), which runs after the readers of the gathered rows.
#ifndef AG_THREADS
#define AG_THREADS 256
#endif
#ifndef AG_ROWS
#define AG_ROWS 1
#endif
extern "C" __global__ void __launch_bounds__(AG_THREADS)
ag_attn(const uint4* __restrict__ shard, uint4* r0, uint4* r1, uint4* r2, uint4* r3, int m, u32 skew_a, int* fail) {
  constexpr int VPR = 1024;
  constexpr int VPT = VPR / AG_THREADS;
  static_assert(VPR % AG_THREADS == 0, "a thread owns whole vectors");
  uint4* recv[WORLD] = {r0, r1, r2, r3};
  const int tid = threadIdx.x;
  const int row0 = blockIdx.x * AG_ROWS;
  const uint4 sentvec = make_uint4(SENT, SENT, SENT, SENT);
  uint4 q[AG_ROWS][VPT];
#pragma unroll
  for (int r = 0; r < AG_ROWS; ++r)
#pragma unroll
    for (int k = 0; k < VPT; ++k) q[r][k] = clean4(shard[(size_t)(row0 + r) * VPR + tid + k * AG_THREADS]);
#pragma unroll
  for (int d = 1; d < WORLD; ++d) {
    const int p = (ME + d) & 3;
#pragma unroll
    for (int r = 0; r < AG_ROWS; ++r)
#pragma unroll
      for (int k = 0; k < VPT; ++k) st_peer(recv[p] + (size_t)(ME * m + row0 + r) * VPR + tid + k * AG_THREADS, q[r][k]);
  }
#pragma unroll
  for (int r = 0; r < AG_ROWS; ++r)
#pragma unroll
    for (int k = 0; k < VPT; ++k) st_plain(recv[ME] + (size_t)(ME * m + row0 + r) * VPR + tid + k * AG_THREADS, q[r][k]);
  if (skew_a) nap(skew_a);
  uint4 v[WORLD - 1][AG_ROWS][VPT];
#pragma unroll
  for (int d = 0; d < WORLD - 1; ++d)
#pragma unroll
    for (int r = 0; r < AG_ROWS; ++r)
#pragma unroll
      for (int k = 0; k < VPT; ++k) v[d][r][k] = sentvec;
  int rounds = 0;
  bool pending = true;
  while (pending) {
#pragma unroll
    for (int d = 1; d < WORLD; ++d) {
      const int s = (ME + d) & 3;
#pragma unroll
      for (int r = 0; r < AG_ROWS; ++r)
#pragma unroll
        for (int k = 0; k < VPT; ++k)
          if (stale4(v[d - 1][r][k])) v[d - 1][r][k] = ld_poll(recv[ME] + (size_t)(s * m + row0 + r) * VPR + tid + k * AG_THREADS);
    }
    pending = false;
#pragma unroll
    for (int d = 0; d < WORLD - 1; ++d)
#pragma unroll
      for (int r = 0; r < AG_ROWS; ++r)
#pragma unroll
        for (int k = 0; k < VPT; ++k) pending |= stale4(v[d][r][k]);
#if POLL_BOUND
    if (pending && ++rounds >= POLL_BOUND) { atomicAdd(fail, 1); break; }
#endif
  }
}
"""


def _chk(result):
    if int(result[0]) != 0:
        raise RuntimeError(f"decode Lamport: CUDA/NVRTC error {result!r}")
    return result[1] if len(result) == 2 else result[1:]


class DecodeLamportKernels:
    """One compiled build of the Lamport reduce-scatter kernels for one rank of the TP4 group.

    ``attn`` and ``moe`` are ``(threads, rows)`` of the two kernels (a block handles ``rows`` rows of the shard and a thread
    ``vectors_per_row / threads`` 16-byte vectors of each). ``poll_bound`` (test builds only, 0 = unbounded) ends a poll after that many
    rounds, counting the block in ``fail``. ``defines`` are extra ``-D`` options: the negative-control builds of the tests."""

    def __init__(
        self,
        device_index: int,
        rank: int,
        attn: Tuple[int, int] = (256, 1),
        moe: Tuple[int, int] = (256, 1),
        poll_bound: int = 0,
        defines: Tuple[str, ...] = (),
        gather: Tuple[int, int] = (256, 1),
    ) -> None:
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        if not 0 <= rank < WORLD:
            raise ValueError(f"rank {rank} is not in the group of {WORLD}")
        if VPR_ATTN % attn[0] or VPR_MOE % moe[0]:
            raise ValueError(f"threads {attn[0]} / {moe[0]} do not divide the rows' vectors")
        self.cu = cu
        self.rank = rank
        self.attn, self.moe, self.gather = tuple(attn), tuple(moe), tuple(gather)
        self.poll_bound = int(poll_bound)
        major, minor = torch.cuda.get_device_capability(device_index)
        prog = _chk(nvrtc.nvrtcCreateProgram(SRC.encode(), b"decode_lamport_rs.cu", 0, [], []))
        opts = [
            f"--gpu-architecture=sm_{major}{minor}".encode(),
            b"-std=c++17",
            b"-default-device",
            f"-DME={int(rank)}".encode(),
            f"-DPOLL_BOUND={self.poll_bound}".encode(),
            f"-DMAXSHARD={MAX_SHARD}".encode(),
            f"-DATTN_THREADS={attn[0]}".encode(),
            f"-DATTN_ROWS={attn[1]}".encode(),
            f"-DMOE_THREADS={moe[0]}".encode(),
            f"-DMOE_ROWS={moe[1]}".encode(),
            f"-DAG_THREADS={gather[0]}".encode(),
            f"-DAG_ROWS={gather[1]}".encode(),
        ] + [d.encode() for d in defines]
        result = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(result[0]) != 0:
            size = _chk(nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(
                "decode Lamport NVRTC compile failed:\n" + log.decode(errors="replace")
            )
        size = _chk(nvrtc.nvrtcGetCUBINSize(prog))
        self.cubin = b" " * size
        _chk(nvrtc.nvrtcGetCUBIN(prog, self.cubin))
        self.resources: Dict[str, Tuple[int, int, int]] = {}
        with torch.cuda.device(device_index):
            self.module = _chk(cu.cuModuleLoadData(self.cubin))
            self.fn = {
                k: _chk(cu.cuModuleGetFunction(self.module, k.encode()))
                for k in ("rs_attn", "rs_moe", "ag_attn")
            }
            attr = cu.CUfunction_attribute
            for name, fn in self.fn.items():
                self.resources[name] = (
                    int(_chk(cu.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_NUM_REGS, fn))),
                    int(_chk(cu.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn))),
                    int(_chk(cu.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn))),
                )
        self._cfg: Dict[Tuple[str, int, int], object] = {}

    def _config(self, kernel: str, grid: int, stream: int):
        key = (kernel, grid, stream)
        cfg = self._cfg.get(key)
        if cfg is None:
            cu = self.cu
            cfg = cu.CUlaunchConfig()
            cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
            threads = {"rs_attn": self.attn[0], "rs_moe": self.moe[0], "ag_attn": self.gather[0]}[
                kernel
            ]
            cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = threads, 1, 1
            cfg.sharedMemBytes = 0
            cfg.hStream = cu.CUstream(stream)
            cfg.numAttrs = 0
            self._cfg[key] = cfg
        return cfg

    def reduce_scatter(
        self,
        kind: str,
        x: torch.Tensor,
        out: torch.Tensor,
        slabs: Tuple[int, int, int, int],
        shard: int,
        skew: Tuple[int, int] = (0, 0),
        fail: int = 0,
        clear: int = 0,
        clear_vectors: int = 0,
    ) -> None:
        """``out = sum over ranks of x[rank * shard : (rank + 1) * shard]`` for this rank's rows, one launch on the current stream.

        ``clear`` (attention kind only) is the address of the attention gather's receive area, ``clear_vectors`` the 16-byte vectors of the
        gathered rows of this step: the launch writes the sentinel into them."""
        kernel = "rs_attn" if kind == "attn" else "rs_moe"
        rows_per_block = self.attn[1] if kind == "attn" else self.moe[1]
        grid = shard // rows_per_block
        vp, ii, uu = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint
        stream = torch.cuda.current_stream().cuda_stream
        cfg = self._config(kernel, grid, stream)
        values = (
            x.data_ptr(),
            out.data_ptr(),
            *slabs,
            int(shard),
            int(skew[0]),
            int(skew[1]),
            int(fail),
        )
        types = (vp, vp, vp, vp, vp, vp, ii, uu, uu, vp)
        if kind == "attn":
            values += (int(clear), int(clear_vectors))
            types += (vp, ii)
        _chk((self.cu.cuLaunchKernelEx(cfg, self.fn[kernel], (values, types), 0)[0], None))

    def gather_attn(
        self,
        shard_rows: torch.Tensor,
        receive: Tuple[int, int, int, int],
        shard: int,
        skew: int = 0,
        fail: int = 0,
    ) -> None:
        """The attention-input all-gather of this rank's ``[shard, 8192]`` BF16 rows into every rank's receive area, one launch."""
        grid = shard // self.gather[1]
        vp, ii, uu = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint
        stream = torch.cuda.current_stream().cuda_stream
        cfg = self._config("ag_attn", grid, stream)
        values = (shard_rows.data_ptr(), *receive, int(shard), int(skew), int(fail))
        types = (vp, vp, vp, vp, vp, ii, uu, vp)
        _chk((self.cu.cuLaunchKernelEx(cfg, self.fn["ag_attn"], (values, types), 0)[0], None))

    def rows_per_block_gather(self) -> int:
        return self.gather[1]

    def rows_per_block(self, kind: str) -> int:
        return self.attn[1] if kind == "attn" else self.moe[1]
