# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-shot all-reduce through pinned host-memory mailboxes for a PCIe-only SM120 TP4 group.

Each rank writes 8-byte {bf16x2 data, sequence} words into its own slot of a host-registered
shared buffer and polls the other ranks' slots for the same sequence. The sum is taken in
rank order, so every rank obtains bitwise-identical results (not bit-identical to NCCL).

The mailbox (:class:`HostMailbox`) is built once after weight loading with
:meth:`HostMailbox.create` and passed to every call of the op (:class:`HostMailboxAllReduce`).
The op picks the kernel by the input's row count against ``mailbox.max_tokens``, fixed at load:
up to that many rows the mailbox kernel runs, more rows run the mailbox's ``fallback`` (the
caller's NCCL sum). A bounded poll that times out sets a device-side error flag (see
:meth:`HostMailbox.has_error`) instead of silently returning stale data.
"""

import ctypes
import mmap
import os
import uuid
from typing import Callable, Optional, Sequence

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint2 ld_vol(const uint2* p) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v; }
__device__ __forceinline__ void st_vol(uint2* p, uint32_t a, uint32_t b) {
  asm volatile("st.volatile.global.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(a), "r"(b) : "memory"); }
__device__ __forceinline__ float2 unpack(uint32_t w) {
  __nv_bfloat162 h = *reinterpret_cast<__nv_bfloat162*>(&w); return __bfloat1622float2(h); }
__device__ __forceinline__ uint32_t pack(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }

template <int W>
__global__ void ar_kernel(const uint32_t* __restrict__ x, uint32_t* __restrict__ out, uint8_t* mail, int rank,
                          int nwords, long slot_stride, long rank_stride, uint32_t* ctr, uint32_t* done,
                          uint32_t* err, long max_spin) {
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
        for (; t.y != seq && it < max_spin; ++it) t = ld_vol(src);
        if (t.y != seq) atomicOr(err, 1u);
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
             int64_t rank_stride, torch::Tensor ctr, torch::Tensor done, torch::Tensor err, int64_t blocks,
             int64_t max_spin) {
  int nwords = x.numel() * 2 / 4;
  auto s = at::cuda::getCurrentCUDAStream();
  dim3 g(blocks), b(512);
  TORCH_CHECK(world == 4, "host mailbox all-reduce supports TP4 only");
  ar_kernel<4><<<g, b, 0, s>>>((const uint32_t*)x.data_ptr(), (uint32_t*)out.data_ptr(), (uint8_t*)mail, (int)rank,
      nwords, slot_stride, rank_stride, (uint32_t*)ctr.data_ptr(), (uint32_t*)done.data_ptr(),
      (uint32_t*)err.data_ptr(), (long)max_spin);
}
"""
_CPP_SRC = (
    "void host_ar(torch::Tensor x, torch::Tensor out, int64_t mail, int64_t rank, int64_t world, "
    "int64_t slot_stride, int64_t rank_stride, torch::Tensor ctr, torch::Tensor done, "
    "torch::Tensor err, int64_t blocks, int64_t max_spin);"
)

_MAX_SPIN = 100_000_000


def is_supported(mapping, enable_attention_dp: bool = False) -> Optional[str]:
    """Return None when the host all-reduce may be used, else the reason it may not."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        return "requires compute capability 12.0 (SM120)"
    if mapping.tp_size != 4 or mapping.pp_size != 1 or getattr(mapping, "cp_size", 1) != 1:
        return "requires TP4 with PP1/CP1"
    if mapping.world_size != 4:
        return "requires world_size == 4"
    if enable_attention_dp or getattr(mapping, "enable_attention_dp", False):
        return "not supported with attention data parallelism"
    if getattr(mapping, "node_rank", 0) != 0 or mapping.world_size > getattr(
        mapping, "gpus_per_node", mapping.world_size
    ):
        return "requires a single node"
    return None


class HostMailbox:
    """The pinned shared mailbox, counters and sizes of one TP group; calls are ordered on the current
    CUDA stream. Owned by the caller and passed to every :class:`HostMailboxAllReduce` call."""

    def __init__(self):
        raise TypeError("use HostMailbox.create(...)")

    @classmethod
    def create(
        cls,
        mapping,
        hidden_size: int,
        max_tokens: int,
        num_blocks: int,
        broadcast: Callable[[object], object],
        barrier: Callable[[], None],
        fallback: Callable[[torch.Tensor], torch.Tensor],
        enable_attention_dp: bool = False,
    ) -> "HostMailbox":
        """Build the mailbox; every TP rank must call this collectively after weights are loaded.

        ``broadcast(obj)`` returns rank 0's ``obj`` on every rank; ``barrier()`` syncs the
        TP group; ``fallback(x)`` is the TP sum the op runs for more than ``max_tokens`` rows.
        Raises ``RuntimeError`` when the topology is unsupported.
        """
        reason = is_supported(mapping, enable_attention_dp)
        if reason is not None:
            raise RuntimeError(f"host all-reduce unavailable: {reason}")
        if hidden_size % 2 or max_tokens < 1 or num_blocks < 1:
            raise ValueError("invalid host all-reduce sizes")
        self = object.__new__(cls)
        self._init(
            mapping, hidden_size, max_tokens, num_blocks, broadcast(uuid.uuid4().hex), barrier
        )
        self.fallback = fallback
        return self

    def _init(self, mapping, hidden_size, max_tokens, num_blocks, key, barrier):
        from torch.utils.cpp_extension import load_inline

        self.rank = mapping.tp_rank
        self.world = mapping.tp_size
        self.hidden = hidden_size
        self.max_tokens = max_tokens
        self.blocks = num_blocks
        self._registered = False
        self._mm = None
        self._buf = None
        self.mod = load_inline(
            f"v2_hostmail_ar_{self.rank}",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["host_ar"],
            extra_cuda_cflags=["-O3", "-arch=sm_120"],
            build_directory=self._build_dir(),
            verbose=False,
        )
        self.slot_stride = max_tokens * hidden_size // 2 * 8
        self.rank_stride = 3 * self.slot_stride
        total = self.rank_stride * self.world
        path = f"/dev/shm/trtllm_v2_hostmail_ar_{key}"
        if self.rank == 0:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                os.ftruncate(fd, total)
            finally:
                os.close(fd)
        barrier()
        try:
            fd = os.open(path, os.O_RDWR)
            try:
                st = os.fstat(fd)
                if st.st_uid != os.getuid() or (st.st_mode & 0o077) or st.st_size != total:
                    raise RuntimeError("host all-reduce shared file has unexpected owner/mode/size")
                self._mm = mmap.mmap(fd, total)
            finally:
                os.close(fd)
            self._buf = (ctypes.c_char * total).from_buffer(self._mm)
            self.addr = ctypes.addressof(self._buf)
            err = torch.cuda.cudart().cudaHostRegister(self.addr, total, 3)  # portable | mapped
            if int(err) != 0:
                raise RuntimeError(f"cudaHostRegister failed: {err}")
            self._registered = True
            self.ctr = torch.zeros(1, dtype=torch.int32, device="cuda")
            self.done = torch.zeros(1, dtype=torch.int32, device="cuda")
            self.err = torch.zeros(1, dtype=torch.int32, device="cuda")
        except BaseException:
            self.close()
            raise
        finally:
            barrier()
            if self.rank == 0:
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass

    @staticmethod
    def _build_dir() -> str:
        d = os.path.join(os.path.expanduser("~"), ".cache", "trtllm_v2_hostmail_ar_build")
        os.makedirs(d, mode=0o700, exist_ok=True)
        return d

    def has_error(self) -> bool:
        """True if any poll timed out (synchronizes; call outside CUDA-graph capture)."""
        return bool(self.err.item())

    def close(self) -> None:
        if getattr(self, "_registered", False):
            torch.cuda.cudart().cudaHostUnregister(self.addr)
            self._registered = False
        self._buf = None
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None


class HostMailboxAllReduce(OpWrapper):
    """Sum of ``x`` ``[rows, hidden]`` BF16 over the TP4 group, in rank order in fp32 with one BF16 rounding.

    ``mailbox`` is the caller's :class:`HostMailbox` for this group. Up to ``mailbox.max_tokens`` rows
    (dense input) the mailbox kernel runs; any other input runs ``mailbox.fallback``. Every rank gets
    bitwise-identical results; they are not bit-identical to NCCL.
    """

    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        Cell(why="decode, one token", spec=dict(rows=1)),
        Cell(why="MTP-3 verify of two requests, odd row count", spec=dict(rows=5)),
        Cell(why="the mailbox's last row (max_tokens=16)", spec=dict(rows=16)),
        Cell(why="one row past max_tokens runs the fallback", spec=dict(rows=17)),
    )

    note = """
    Metadata consumed: none.

    Preconditions: SM120, TP4 in one node (PP1, CP1, no attention DP), BF16 `x` of the mailbox's hidden
    size, every rank calling in the same order. Checked once by `is_supported` and `HostMailbox.create`.

    Numerics: fp32 sum in rank order, one BF16 rounding; NCCL's order differs, so results differ from it by
    at most a few bf16 ulps. A timed-out poll sets `HostMailbox.has_error`.
    """

    def __call__(self, x: torch.Tensor, mailbox: HostMailbox) -> torch.Tensor:
        if x.shape[0] > mailbox.max_tokens or not x.is_contiguous():
            return mailbox.fallback(x)
        out = torch.empty_like(x)
        mailbox.mod.host_ar(
            x,
            out,
            mailbox.addr,
            mailbox.rank,
            mailbox.world,
            mailbox.slot_stride,
            mailbox.rank_stride,
            mailbox.ctr,
            mailbox.done,
            mailbox.err,
            mailbox.blocks,
            _MAX_SPIN,
        )
        return out

    def reference(
        self, x: Sequence[torch.Tensor], mailbox: Optional[HostMailbox] = None
    ) -> torch.Tensor:
        """A collective: ``x`` is the group's inputs in rank order (this is not ``__call__``'s ``x``).
        Returns the fp32 rank-order sum rounded once to BF16. ``mailbox`` is ignored."""
        acc = x[0].float()
        for t in x[1:]:
            acc = acc + t.float()
        return acc.to(x[0].dtype)

    def is_valid(self, x: torch.Tensor, mailbox: HostMailbox) -> None:
        assert x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[1] == mailbox.hidden, (
            "x must be BF16 [rows, hidden] with the mailbox's hidden size"
        )


host_mailbox_allreduce = HostMailboxAllReduce()
