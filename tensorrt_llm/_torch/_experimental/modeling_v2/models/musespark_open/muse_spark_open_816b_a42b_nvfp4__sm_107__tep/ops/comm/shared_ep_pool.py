# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pool exchange of the shared expert-parallel MoE (``shared_ep``): every rank gathers the pooled rows of all
``d`` attention groups (``G`` ranks each, ``G`` 4, 8 or 16).

Rank ``r`` of group ``g`` computes its ``4096 / G``-column slice of its group's pooled rows (the column-sharded pool
GEMM of TEP``G``) and publishes it into a transport laid out as ``projection_publish``'s TP8 pool transport, widened
to the shared expert-parallel domain: ``[BUFFERS, 8 slots, d * group_rows rows, 512]`` BF16 on every domain rank,
written through the domain's multicast address, group ``g``'s rows at ``g * group_rows``. The layout is the TP8 one
for every ``G``: slot ``s`` holds columns ``[512 s, 512 s + 512)``; a rank of a TEP4 group fills two slots, a rank of
a TEP16 group half of one (each 16-byte vector has exactly one writer either way). The consumer is
``pool_publish_fp4quant`` unchanged (flashinfer's RMSNorm + NVFP4 quantization on the gathered row, bit for bit, at
its ``world`` 8), run over all ``d * group_rows`` rows: every rank quantizes every group's rows with the same bits.

``publish`` stores a slice of ``rows`` valid rows and zero rows up to ``group_rows`` (a padded row must arrive too:
the consumer polls every row; its selection is ``-1`` in ``shared_ep_router``, so its quantized values are never
read). Payload-as-flag protocol, ownership, reuse (``buffer_sequence``) and progress are ``projection_publish``'s;
the transport only spans more ranks and more rows.
"""

from __future__ import annotations

import ctypes

import torch

from .projection_publish import BUFFERS, CONTROL_WORDS, POOL_HIDDEN, local_columns
from .shared_ep_domain import GROUP, GROUP_SIZES, group_size_of

_SENTINEL_I16 = 0xFFFE - (1 << 16)
#: The transport's slots: the TP8 pool transport's (``world`` 8, 512 columns each) for every group size.
SLOTS = 8
COLUMNS = local_columns(POOL_HIDDEN, SLOTS)

SRC = r"""
typedef unsigned short u16;
typedef unsigned int u32;
// One CTA of (4096 / G) / 8 threads per row of the group: a valid row's slice (one 16-byte vector per thread) into the
// slot(s) holding its columns, at row offset row_off; a padded row as zeros. Column c of the row lies in slot c / 512
// at
// column c % 512. Plain stores through the multicast address (the publication).
extern "C" __global__ void __launch_bounds__(128)
shared_ep_pool_publish(const u16* __restrict__ slice, long long slice_stride, char* buffer_mc, int rows, int row_off,
                       int columns, int col0, long long slot_bytes) {
  const int r = blockIdx.x, i = threadIdx.x;
  uint4 q = make_uint4(0u, 0u, 0u, 0u);
  if (r < rows) q = *reinterpret_cast<const uint4*>(slice + (long long)r * slice_stride + i * 8);
  const int c = col0 + i * 8;
  char* dst = buffer_mc + (long long)(c / columns) * slot_bytes
      + ((long long)(row_off + r) * columns + c % columns) * 2;
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "r"(q.x), "r"(q.y), "r"(q.z), "r"(q.w)
               : "memory");
}
"""


def _chk(r):
    if int(r[0]) != 0:
        raise RuntimeError(f"shared_ep_pool: CUDA/NVRTC error {r!r}")
    return r[1] if len(r) == 2 else r[1:]


class SharedEpPoolTransport:
    """The pool transport over a shared expert-parallel domain; quacks as ``PublishTransport`` for
    ``pool_publish_rmsnorm_fp4quant`` (``world`` = the 8 column slots, ``max_rows`` = ``d * group_rows``).
    ``group_size``: ranks per attention group (default: the domain's own, else 8).

    Collective over the domain (fabric allocation, sentinel fill, kernel build).
    """

    def __init__(self, domain_comm, group_rows: int, group_size: int = 0):
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc
        from cuda.bindings import runtime as cudart

        from tensorrt_llm._utils import prefer_pinned

        from .shared_ep_domain import mcast_buffer

        self.cu = cu
        gs = int(group_size) or group_size_of(domain_comm, GROUP)
        assert gs in GROUP_SIZES, f"shared_ep_pool: attention groups of {gs} ranks"
        self.group_size = gs
        self.n = domain_comm.Get_size()
        self.rank_in_domain = domain_comm.Get_rank()
        assert self.n % gs == 0
        self.groups = self.n // gs
        self.g, self.gr = divmod(self.rank_in_domain, gs)
        self.world = SLOTS
        self.columns = COLUMNS
        # this rank's columns of the pooled row: [col0, col0 + slice_columns)
        self.slice_columns = POOL_HIDDEN // gs
        self.col0 = self.gr * self.slice_columns
        self.rank = (
            self.col0 // COLUMNS
        )  # the (first) slot this rank publishes (``PublishTransport.rank``)
        self.group_rows = int(group_rows)
        self.max_rows = self.groups * self.group_rows
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.nbytes = BUFFERS * SLOTS * self.max_rows * self.columns * 2
        self._handle = mcast_buffer(domain_comm, self.nbytes)
        shape = (BUFFERS, SLOTS, self.max_rows, self.columns)
        self._receive = self._handle.get_uc_buffer(self.rank_in_domain, shape, torch.int16, 0)
        self._slots = self._handle.get_mc_buffer(shape, torch.bfloat16, 0)
        self._receive.fill_(_SENTINEL_I16)
        self.control = torch.zeros(CONTROL_WORDS, dtype=torch.int32, pin_memory=prefer_pinned())
        status, pointer = cudart.cudaHostGetDevicePointer(self.control.data_ptr(), 0)
        if status != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaHostGetDevicePointer of the guard words: {status}")
        self._control_ptr = int(pointer)
        major, minor = torch.cuda.get_device_capability(self.device)
        prog = _chk(nvrtc.nvrtcCreateProgram(SRC.encode(), b"shared_ep_pool.cu", 0, [], []))
        opts = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"-std=c++17", b"-default-device"]
        r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(r[0]) != 0:
            n = _chk(nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * n
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(
                "shared_ep_pool NVRTC compile failed:\n" + log.decode(errors="replace")
            )
        n = _chk(nvrtc.nvrtcGetCUBINSize(prog))
        cubin = b" " * n
        _chk(nvrtc.nvrtcGetCUBIN(prog, cubin))
        self.module = _chk(cu.cuModuleLoadData(cubin))
        self.fn = _chk(cu.cuModuleGetFunction(self.module, b"shared_ep_pool_publish"))
        torch.cuda.synchronize()
        domain_comm.Barrier()

    def receive(self) -> torch.Tensor:
        return self._receive

    def control_ptr(self) -> int:
        return self._control_ptr

    def publish(self, slice_rows: torch.Tensor, buffer: int, rows: int) -> None:
        """Store this rank's ``[rows, 4096 / G]`` BF16 slice (and zero rows up to ``group_rows``) into the slot(s) of
        ``buffer`` holding its columns at the group's row offset, through the multicast address."""
        assert slice_rows.dtype == torch.bfloat16 and slice_rows.shape[-1] == self.slice_columns
        assert slice_rows.stride(-1) == 1 and 0 <= rows <= self.group_rows
        cu = self.cu
        base = self._slots[buffer]
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = self.group_rows, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = self.slice_columns // 8, 1, 1
        cfg.sharedMemBytes = 0
        cfg.hStream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
        cfg.attrs = []
        cfg.numAttrs = 0
        vp, ll, ii = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int
        stride = slice_rows.stride(0) if slice_rows.dim() == 2 and rows > 1 else self.slice_columns
        slot_bytes = self.max_rows * self.columns * 2
        vals = (
            slice_rows.data_ptr(),
            int(stride),
            base.data_ptr(),
            int(rows),
            self.g * self.group_rows,
            self.columns,
            self.col0,
            slot_bytes,
        )
        _chk(
            (
                cu.cuLaunchKernelEx(cfg, self.fn, (vals, (vp, ll, vp, ii, ii, ii, ii, ll)), 0)[0],
                None,
            )
        )

    def slot_rows(self, buffer: int, rows: int) -> torch.Tensor:
        """This rank's slice rows ``[g * group_rows, g * group_rows + rows)`` of ``buffer`` on the multicast address
        (write-only): a GEMM given it as its output publishes the group's rows."""
        assert self.slice_columns == self.columns, "a TEP8 group's slice is one slot"
        off = self.g * self.group_rows
        return self._slots[buffer, self.rank, off : off + rows]

    def publish_padding(self, buffer: int, rows: int) -> None:
        """Zero rows ``[rows, group_rows)`` of this rank's slice of ``buffer`` (the padded rows the consumer polls)."""
        n = self.group_rows - rows
        if n <= 0:
            return
        cu = self.cu
        base = self._slots[buffer]
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = n, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = self.slice_columns // 8, 1, 1
        cfg.sharedMemBytes = 0
        cfg.hStream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
        cfg.attrs = []
        cfg.numAttrs = 0
        vp, ll, ii = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int
        vals = (
            base.data_ptr(),
            int(self.slice_columns),
            base.data_ptr(),
            0,
            self.g * self.group_rows + rows,
            self.columns,
            self.col0,
            self.max_rows * self.columns * 2,
        )
        _chk(
            (
                cu.cuLaunchKernelEx(cfg, self.fn, (vals, (vp, ll, vp, ii, ii, ii, ii, ll)), 0)[0],
                None,
            )
        )

    def publish_gemm(self, x: torch.Tensor, weight: torch.Tensor, buffer: int, rows: int) -> bool:
        """``x @ weight^T`` published straight from TEP8's certified split-K producer into this rank's slot rows
        (``projection_publish.publish_projection``: at 33..64 rows, and above 64 rows its one-launch split-K
        publication, with the producer, tactic, pool tile and bits TEP8's ``projection_publish`` uses for the same
        rows); nothing launched and False when the producer does not take the call (then the caller publishes a
        computed slice)."""
        from . import projection_publish as _pp

        if (
            rows < _pp.SPLITK_MIN_ROWS
            or rows > self.group_rows
            or self.slice_columns != self.columns
        ):
            return False
        slot = self.slot_rows(buffer, rows)
        # Above 64 rows: TEP8's one-launch split-K publication of 65..SPLITK_WIDE_MAX_ROWS rows
        # (``publish_projection`` -> ``_run_splitk_wide`` / the wide pool tile it selects).
        if _pp._splitk_tactic(x, weight, slot) is None:
            return False
        _pp.publish_projection(x, weight, slot)
        return True
