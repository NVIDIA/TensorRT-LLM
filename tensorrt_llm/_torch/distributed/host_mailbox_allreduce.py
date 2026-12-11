# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-shot all-reduce through pinned host-memory mailboxes, for PCIe-only TP groups.

On hosts without NVLink, thread-issued peer-GPU access is far slower than NCCL's host
shared-memory transport. Each rank writes 8-byte {bf16x2 data, sequence} words into its own
slot of a host-registered shared buffer and polls the other ranks' slots for the same
sequence; the sum is taken in rank order, so every rank gets bitwise-identical results.
Enabled with ``host_allreduce_config`` in the LLM args. The shared file is named by a key that rank 0
draws and broadcasts over the TP group.
"""
import ctypes
import mmap
import os
import shutil
import tempfile
import uuid
import weakref
from typing import TYPE_CHECKING

import torch

from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import HostAllReduceConfig

_CUDA_SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint2 ld_vol(const uint2* p) {
  uint2 v; asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_vol(uint2* p, uint32_t a, uint32_t b) {
  asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(a), "r"(b) : "memory"); }
__device__ __forceinline__ float2 unpack(uint32_t w) {
  __nv_bfloat162 h = *reinterpret_cast<__nv_bfloat162*>(&w); return __bfloat1622float2(h); }
__device__ __forceinline__ uint32_t pack(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }

template <int W>
__global__ void ar_kernel(const uint32_t* __restrict__ x, uint32_t* __restrict__ out, uint8_t* mail, int rank,
                          int nwords, long slot_stride, long rank_stride, uint32_t* ctr, uint32_t* done, volatile int* err) {
  uint32_t seq = *((volatile uint32_t*)ctr) + 1;
  int slot = seq % 3;
  uint2* mine = (uint2*)(mail + rank * rank_stride + slot * slot_stride);
  for (int w = blockIdx.x * blockDim.x + threadIdx.x; w < nwords; w += gridDim.x * blockDim.x) {
    uint32_t v = x[w];
    st_vol(mine + w, v, seq);
    float2 acc = make_float2(0.f, 0.f);
#pragma unroll
    for (int p = 0; p < W; ++p) {
      uint32_t pv;
      if (p == rank) pv = v;
      else {
        const uint2* src = (const uint2*)(mail + p * rank_stride + slot * slot_stride) + w;
        uint2 t = ld_vol(src);
        long it = 0;
        for (; t.y != seq && it < 100000000L; ++it) t = ld_vol(src);
        if (t.y != seq) {  // peer never arrived: report through the host-visible flag, then abort the context
          *err = 1 + p; __threadfence_system(); __trap();
        }
        pv = t.x;
      }
      float2 f = unpack(pv); acc.x += f.x; acc.y += f.y;
    }
    out[w] = pack(acc.x, acc.y);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    uint32_t prev = atomicAdd(done, 1u);
    if (prev == gridDim.x - 1) { *done = 0; __threadfence(); *((volatile uint32_t*)ctr) = seq; }
  }
}

void host_ar(torch::Tensor x, torch::Tensor out, int64_t mail, int64_t rank, int64_t world, int64_t slot_stride,
             int64_t rank_stride, torch::Tensor ctr, torch::Tensor done, int64_t err, int64_t blocks) {
  int nwords = x.numel() * 2 / 4;
  auto s = at::cuda::getCurrentCUDAStream();
  dim3 g(blocks), b(512);
  TORCH_CHECK(world == 4, "host mailbox all-reduce supports TP4 only");
  ar_kernel<4><<<g, b, 0, s>>>((const uint32_t*)x.data_ptr(), (uint32_t*)out.data_ptr(), (uint8_t*)mail, (int)rank, nwords,
      slot_stride, rank_stride, (uint32_t*)ctr.data_ptr(), (uint32_t*)done.data_ptr(), (volatile int*)err);
}
'''
_CPP_SRC = ('void host_ar(torch::Tensor x, torch::Tensor out, int64_t mail, int64_t rank, int64_t world, '
            'int64_t slot_stride, int64_t rank_stride, torch::Tensor ctr, torch::Tensor done, int64_t err, int64_t blocks);')


class HostMailboxAllReduce:
    """Host-memory all-reduce of one TP4 group; built collectively by :meth:`create` at model-load time
    (never in the forward path) and handed to the ``AllReduce`` modules, so no module-level state is kept.
    The mailbox counters are shared by all calls, so every call must be issued on one CUDA stream (validated
    on dense Qwen3.5 only). If a peer never arrives, the kernel spins for about 1e8 volatile PCIe loads
    (minutes), then writes the peer's rank into the host-visible ``error_flag`` and traps the CUDA context,
    so the failure is loud instead of a silently wrong sum."""

    @classmethod
    def create(cls, mapping, config: "HostAllReduceConfig", hidden_size: int) -> "HostMailboxAllReduce":
        """Collective over the TP group. The caller has validated SM120 / TP4 / PP1 / no attention DP /
        single node (``sm120_decode_gate``); raises on any rank's failure instead of falling back."""
        from tensorrt_llm._torch.distributed.communicator import Distributed
        from tensorrt_llm._torch.sm120_decode_gate import host_allreduce_topology_error, is_sm120
        error = host_allreduce_topology_error(mapping)
        if error is not None or not is_sm120():
            raise ValueError(f"host all-reduce unavailable: {error or 'needs SM120'}")
        dist = Distributed.get(mapping)
        key = dist.tp_broadcast(uuid.uuid4().hex if mapping.tp_rank == 0 else None, root=0)
        return cls(mapping, config, hidden_size, key, dist)

    def __init__(self, mapping, config: "HostAllReduceConfig", hidden_size: int, key: str, dist):
        self.rank = mapping.tp_rank
        self.world = mapping.tp_size
        self.hidden = hidden_size
        self._dist = dist
        self.max_tokens = config.max_tokens
        self.blocks = config.num_blocks
        self.slot_stride = self.max_tokens * hidden_size // 2 * 8
        self.rank_stride = 3 * self.slot_stride
        total = self.rank_stride * self.world
        path = f"/dev/shm/trtllm_hostmail_ar_{key}"
        self._holder = []  # [mmap, ctypes buffer]; released by close()
        self._registered = False
        fd = -1
        try:
            # Every stage ends in a collective success check, so a failure on any rank raises on all
            # ranks instead of leaving the others waiting in a barrier.
            error = None
            try:
                self.mod = self._build_extension()
                if self.rank == 0:  # owner-only, never follows or reuses an existing file
                    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                    os.ftruncate(fd, total)
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
            self._all_ranks_ok(error, "building the extension and creating the shared file")
            error = None
            try:
                if fd < 0:
                    fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
                mm = mmap.mmap(fd, total)
                self._holder.append(mm)
                self._holder.append((ctypes.c_char * total).from_buffer(mm))
                del mm
                self.addr = ctypes.addressof(self._holder[1])
                err = torch.cuda.cudart().cudaHostRegister(self.addr, total, 3)  # portable | mapped
                if int(err) != 0:
                    raise RuntimeError(f"cudaHostRegister failed: {err}")
                self._registered = True
                self.ctr = torch.zeros(1, dtype=torch.int32, device="cuda")
                self.done = torch.zeros(1, dtype=torch.int32, device="cuda")
                self.error_flag = torch.zeros(1, dtype=torch.int32).pin_memory()
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
            self._all_ranks_ok(error, "mapping and registering the shared file")  # every rank has mapped it
        except BaseException:
            self.close()
            raise
        finally:
            if fd >= 0:
                os.close(fd)
            if self.rank == 0:
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
        logger.info(f"HostMailboxAllReduce enabled: key={key} max_tokens={self.max_tokens} blocks={self.blocks}")
        self._finalizer = weakref.finalize(self, HostMailboxAllReduce._release, self._holder, self.addr)

    def _build_extension(self):
        """JIT-compile the kernel for this rank (cached in a private per-user directory under $TMPDIR)."""
        from torch.utils.cpp_extension import CUDA_HOME, load_inline
        nvcc = os.path.join(CUDA_HOME, "bin", "nvcc") if CUDA_HOME else None
        if shutil.which("ninja") is None or nvcc is None or not os.path.exists(nvcc):
            raise RuntimeError("host_allreduce_config.enabled builds a CUDA extension and needs ninja and nvcc "
                               "(CUDA_HOME with CUDA >= 12.8, for -arch=sm_120) on every rank")
        build_dir = os.path.join(tempfile.gettempdir(), f"hm_ar_build_{os.getuid()}_{self.rank}")
        os.makedirs(build_dir, mode=0o700, exist_ok=True)
        st = os.stat(build_dir)  # a pre-existing directory must be ours and private
        if st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise RuntimeError(f"host_allreduce_config.enabled: {build_dir} must be owned by the current user "
                               "and not group/world accessible")
        try:
            return load_inline(f"hostmail_ar_{self.rank}", cpp_sources=_CPP_SRC, cuda_sources=_CUDA_SRC,
                               functions=["host_ar"], extra_cuda_cflags=["-O3", "-arch=sm_120"],
                               build_directory=build_dir, verbose=False)
        except Exception as e:
            raise RuntimeError(f"host_allreduce_config.enabled: building the host all-reduce extension failed "
                               f"(nvcc from CUDA >= 12.8 is required): {e}") from e

    def _all_ranks_ok(self, error, stage: str) -> None:
        """Collective: raise on every rank if any rank reports an error for ``stage``."""
        errors = self._dist.tp_allgather(error)
        failed = {rank: err for rank, err in enumerate(errors) if err is not None}
        if failed:
            detail = "; ".join(f"TP rank {rank}: {err}" for rank, err in failed.items())
            raise RuntimeError(f"host_allreduce_config.enabled failed while {stage}: {detail}")

    @staticmethod
    def _unmap(holder: list) -> None:
        mm = holder[0] if holder else None
        holder.clear()  # drops the ctypes buffer, which is the mapping's only export
        if mm is not None:
            try:
                mm.close()
            except BufferError:
                pass

    @staticmethod
    def _release(holder: list, addr: int) -> None:
        if not holder:
            return
        try:
            torch.cuda.cudart().cudaHostUnregister(addr)
        except Exception:
            pass
        HostMailboxAllReduce._unmap(holder)

    def close(self) -> None:
        """Unregister and unmap the mailbox; the module must not be called afterwards."""
        finalizer = getattr(self, "_finalizer", None)
        if finalizer is not None:
            finalizer.detach()
        if self._registered:
            self._registered = False
            try:
                torch.cuda.cudart().cudaHostUnregister(self.addr)
            except Exception:
                pass
        self._unmap(self._holder)

    def has_error(self) -> bool:
        """True if a kernel reported a peer that never arrived (the CUDA context is aborted by then)."""
        return bool(self.error_flag.item())

    def supports(self, x: torch.Tensor) -> bool:
        return (x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[1] == self.hidden
                and x.shape[0] <= self.max_tokens and x.is_contiguous())

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        self.mod.host_ar(x, out, self.addr, self.rank, self.world, self.slot_stride, self.rank_stride, self.ctr,
                         self.done, self.error_flag.data_ptr(), self.blocks)
        return out
