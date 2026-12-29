# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TP16 gather of the BF16 vocabulary shards of the six-row verification head and the five-row draft head over
an MNNVL multicast buffer on SM103.

Each shape has two slots and a device counter. Each 32-bit packet carries one BF16 value and a 16-bit tag. A sender
reuses slot e only after it received every sender's e+1 packets, and each sender finishes reading slot e before it
publishes e+1, which also protects the local multicast loopback. Every call rewrites its whole shape, and the previous
occupant of a slot has another tag, also at wraparound. All ranks issue the same calls in the same order.

With row flags (`Tp16LogitGather.enable_row_flags`), each six-row call also publishes the rank's int32 flag as one
packet group of the slot's flag area, and the reader writes the OR of the 16 flags; the same slots and tags apply.
"""

from __future__ import annotations

import ctypes
import functools
from typing import Optional

import torch

from tensorrt_llm._torch.distributed import ops
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

VOCAB = 129280
RANKS = 16
WIDTH = VOCAB // RANKS  # one rank's vocabulary shard
ROWS = (5, 6)  # the draft head's rows, the verification head's
_FLAG_ROWS = 6  # the verification head's calls carry the row flags
_FLAGS = 22 * VOCAB  # the flag area's first word, after both shapes' two slots
_BYTES = 12 * 1024**2
_SOURCE = r"""
constexpr int kVocabulary = 129280;
constexpr int kRanks = 16;
constexpr int kShard = kVocabulary / kRanks;
static_assert(kShard == 8080 && kShard % 16 == 0);
__device__ __forceinline__ void publish(unsigned* dst, unsigned a, unsigned b, unsigned c, unsigned d)
{
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
        :: "l"(dst), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ void finish(unsigned* state, unsigned epoch)
{
    // This stream launches the next producer only after all CTAs of this consumer return.
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(state + 1, 1u) == gridDim.x - 1)
    {
        state[1] = 0;
        state[0] = epoch + 1;
    }
}
extern "C" __global__ void __launch_bounds__(128, 1)
publishTp16Logits(unsigned short const* logits, unsigned* multicast, unsigned const* state, unsigned const* flag,
    unsigned* flags, int rows, int offset, int stride)
{
    unsigned const epoch = state[0];
    unsigned const tag = epoch << 16;
    int const i = (blockDim.x * blockIdx.x + threadIdx.x) * 4;
    if (i < kShard * rows)
    {
        int const row = i / kShard;
        int const col = i % kShard;
        unsigned short const* src = logits + row * stride + col;
        unsigned* dst = multicast + (epoch & 1) * rows * kVocabulary + row * kVocabulary + offset + col;
        publish(dst, tag | src[0], tag | src[1], tag | src[2], tag | src[3]);
    }
    if (flag != nullptr && i == 0)
    {
        unsigned* dst = flags + ((epoch & 1) * kRanks + offset / kShard) * 4;
        publish(dst, tag | (flag[0] != 0u ? 1u : 0u), tag, tag, tag);
    }
}

extern "C" __global__ void __launch_bounds__(256, 1)
readTp16Logits(unsigned const* local, unsigned short* logits, unsigned* state, unsigned const* flags, int* any,
    int rows)
{
    unsigned const epoch = state[0];
    unsigned const tag = epoch << 16;
    int const step = gridDim.x * blockDim.x;
    unsigned const* base = local + (epoch & 1) * rows * kVocabulary;
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < rows * (kVocabulary / 4); i += step)
    {
        unsigned a, b, c, d;
        unsigned n = 0;
        do
        {
            asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(base + 4 * i) : "memory");
            if (++n == (1u << 27))
            {
                asm volatile("trap;" ::: "memory");
            }
        } while ((((a ^ tag) | (b ^ tag) | (c ^ tag) | (d ^ tag)) >> 16) != 0u);
        reinterpret_cast<uint2*>(logits)[i] = make_uint2((a & 65535) | (b << 16), (c & 65535) | (d << 16));
    }
    if (flags != nullptr && blockIdx.x == 0 && threadIdx.x < 32)
    {
        // Lane r waits for rank r's flag of this epoch; the warp ORs them.
        unsigned a = 0, b, c, d;
        if (threadIdx.x < kRanks)
        {
            unsigned const* src = flags + ((epoch & 1) * kRanks + threadIdx.x) * 4;
            unsigned n = 0;
            do
            {
                asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(src) : "memory");
                if (++n == (1u << 27))
                {
                    asm volatile("trap;" ::: "memory");
                }
            } while ((((a ^ tag) | (b ^ tag) | (c ^ tag) | (d ^ tag)) >> 16) != 0u);
        }
        unsigned const set = __ballot_sync(0xffffffffu, (a & 65535u) != 0u);
        if (threadIdx.x == 0)
        {
            *any = set != 0u ? 1 : 0;
        }
    }

    finish(state, epoch);
}
"""


def logical_shard(rank: int) -> int:
    """The vocabulary shard of TP16 rank `rank`: the two attention replicas' ranks interleave."""
    return 2 * (rank % 8) + rank // 8


def _check(result):
    if int(result[0]):
        raise RuntimeError(f"TP16 logit gather CUDA error {result[0]}")
    return result[1] if len(result) > 1 else None


@functools.cache
def _compile(device: int):
    """(module, publish, read) on `device`; the module stays loaded for every captured graph."""
    from cuda.bindings import driver, nvrtc

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("The TP16 logit gather compiles at load, not during a capture")
    program = _check(nvrtc.nvrtcCreateProgram(_SOURCE.encode(), b"tp16_logit_gather.cu", 0, [], []))
    try:
        opts = [b"--std=c++17", b"--gpu-architecture=sm_103a"]
        status = nvrtc.nvrtcCompileProgram(program, len(opts), opts)
        if int(status[0]):
            log = bytearray(_check(nvrtc.nvrtcGetProgramLogSize(program)))
            _check(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.decode(errors="replace"))
        binary = bytearray(_check(nvrtc.nvrtcGetCUBINSize(program)))
        _check(nvrtc.nvrtcGetCUBIN(program, binary))
    finally:
        _check(nvrtc.nvrtcDestroyProgram(program))
    module = _check(driver.cuModuleLoadData(bytes(binary)))
    return (
        module,
        _check(driver.cuModuleGetFunction(module, b"publishTp16Logits")),
        _check(driver.cuModuleGetFunction(module, b"readTp16Logits")),
    )


def _launch(fn, grid: int, threads: int, pointers: tuple, dimensions: tuple) -> None:
    from cuda.bindings import driver

    values = [ctypes.c_uint64(p) for p in pointers] + [ctypes.c_int32(i) for i in dimensions]
    args = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
    stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
    _check(
        driver.cuLaunchKernel(fn, grid, 1, 1, threads, 1, 1, 0, stream, ctypes.addressof(args), 0)
    )


class Tp16LogitGather:
    """One rank's multicast buffer, slots and counters for one ordered sequence of five- and six-row gathers
    (`prepare_tp16_logit_gather`)."""

    def __init__(self, handle, comm, physical: int, logical: int, kernels):
        self.handle = handle
        self.comm = comm
        self.offset = logical * WIDTH
        self._module, self._send, self._read = kernels
        shape = (_BYTES // 4,)
        local = handle.get_uc_buffer(physical, shape, torch.int32, 0)
        multicast = handle.get_mc_buffer(shape, torch.int32, 0)
        self.device = torch.device("cuda", torch.cuda.current_device())
        if (
            not handle.is_mapped()
            or local.data_ptr() == multicast.data_ptr()
            or any(
                x.device != self.device
                or x.data_ptr() % 16
                or x.nbytes < _BYTES
                or not x.is_contiguous()
                for x in (local, multicast)
            )
        ):
            raise RuntimeError("Invalid multicast logit mapping")
        self.slots = {}
        for rows, base in ((5, 0), (6, 10 * VOCAB)):
            state = torch.tensor([1, 0], dtype=torch.int32, device=self.device)
            self.slots[rows] = (local[base:], multicast[base:], state)
        self._flag_area = (local[_FLAGS:], multicast[_FLAGS:])
        # (flag, any) once enable_row_flags ran
        self.row_flags: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        local.zero_()
        torch.cuda.synchronize()

    def enable_row_flags(self) -> tuple[torch.Tensor, torch.Tensor]:
        """`(flag, any)`, int32 `[1]` each: from now on every six-row gather also publishes `flag[0]` (non-zero: set)
        and writes the OR of the 16 ranks' flags into `any[0]`. Every rank enables it between the same two calls."""
        if self.row_flags is None:
            self.row_flags = tuple(
                torch.zeros(1, dtype=torch.int32, device=self.device) for _ in range(2)
            )
        return self.row_flags

    def _flags(self, rows: int) -> tuple[int, int, int]:
        """(flag, multicast flag area, local flag area) addresses of a call of `rows`, zeros without flags."""
        if rows != _FLAG_ROWS or self.row_flags is None:
            return 0, 0, 0
        local, multicast = self._flag_area
        return self.row_flags[0].data_ptr(), multicast.data_ptr(), local.data_ptr()

    def _publish(self, x: torch.Tensor) -> None:
        rows = x.shape[0]
        _, dst, state = self.slots[rows]
        flag, flags, _ = self._flags(rows)
        _launch(
            self._send,
            (rows * WIDTH + 511) // 512,
            128,
            (x.data_ptr(), dst.data_ptr(), state.data_ptr(), flag, flags),
            (rows, self.offset, WIDTH),
        )

    def _receive(self, out: torch.Tensor) -> None:
        rows = out.shape[0]
        src, _, state = self.slots[rows]
        _, _, flags = self._flags(rows)
        any_ptr = self.row_flags[1].data_ptr() if flags else 0
        _launch(
            self._read,
            152,
            256,
            (src.data_ptr(), out.data_ptr(), state.data_ptr(), flags, any_ptr),
            (rows,),
        )

    def gather(self, shard: torch.Tensor) -> torch.Tensor:
        """The `[rows, VOCAB]` logits of every rank's contiguous `[rows, WIDTH]` BF16 shard."""
        if not (
            shard.shape in ((5, WIDTH), (6, WIDTH))
            and shard.dtype == torch.bfloat16
            and shard.device == self.device
            and shard.is_contiguous()
            and shard.data_ptr() % 16 == 0
            and torch.cuda.current_device() == self.device.index
        ):
            raise ValueError("The TP16 logit gather takes an aligned [5 or 6, 8080] BF16 shard")
        rows = shard.shape[0]
        out = shard.new_empty((rows, VOCAB))
        self._publish(shard)
        self._receive(out)
        if torch.cuda.is_current_stream_capturing():
            logger.info_once(
                f"[DSpark] captured TP16 multicast logits for {rows} rows",
                key=f"tp16_multicast_logits_{rows}",
            )
        return out

    def check_packets(self, expected: torch.Tensor) -> bool:
        """Whether both shapes' first slots hold `expected`'s packets."""
        return all(
            torch.equal(src[rows * VOCAB : 2 * rows * VOCAB].view(rows, VOCAB), expected[:rows])
            for rows, (src, _, _) in self.slots.items()
        )


def prepare_tp16_logit_gather(mapping: Mapping, logical: int) -> Optional[Tp16LogitGather]:
    """At load, collectively on the 16 ranks of `mapping`: the gather of rank `mapping.rank` holding vocabulary
    shard `logical`, after a verified round trip of both shapes; None on every rank if any rank cannot take it."""
    from tensorrt_llm._torch.distributed.ops import _mnnvl_workspace_all_succeeded

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("The TP16 logit gather is prepared at load, not during a capture")
    comm = ops._get_mnnvl_workspace_comm(mapping)
    placed = mapping.tp_size == RANKS and logical == logical_shard(mapping.tp_rank)
    if not _mnnvl_workspace_all_succeeded(comm, placed):
        logger.warning("Unexpected TP16 logit rank order")
        return None

    kernels = None
    try:
        if ops.use_mnnvl_fabric_handle(mapping) and ops.MNNVLAllReduce.is_mnnvl(
            mapping, torch.bfloat16
        ):
            kernels = _compile(torch.cuda.current_device())
    except (RuntimeError, ImportError, ValueError, OSError, AttributeError) as exc:
        logger.warning(f"Cannot prepare TP16 logit kernels on rank {mapping.rank} ({exc})")
    if not _mnnvl_workspace_all_succeeded(comm, kernels is not None):
        return None

    transport = None
    try:
        handle = ops._make_mnnvl_mcast_buffer(comm, _BYTES, mapping, True)
        candidate = Tp16LogitGather(handle, comm, mapping.tp_rank, logical, kernels)
        # Every BF16 payload, both signed zeros included; the first epoch has tag one.
        expected = torch.arange(6 * VOCAB, device=candidate.device, dtype=torch.int32).view(
            6, VOCAB
        )
        expected.bitwise_and_(65535).bitwise_or_(65536)
        bits = expected.short()
        shard = (
            bits[:, candidate.offset : candidate.offset + WIDTH].contiguous().view(torch.bfloat16)
        )
        out = torch.empty_like(bits, dtype=torch.bfloat16)
        transport = candidate
    except (RuntimeError, ValueError, OSError, AttributeError) as exc:
        logger.warning(f"Cannot allocate TP16 logit buffers on rank {mapping.rank} ({exc})")
    if not _mnnvl_workspace_all_succeeded(comm, transport is not None):
        return None
    # Every rank's mapping, counters and probe tensors are ready before any peer writes.
    published = False
    try:
        for rows in ROWS:
            transport._publish(shard[:rows])
        published = True
    except (RuntimeError, TypeError, ValueError) as exc:
        logger.warning(f"Cannot start the TP16 multicast sender on rank {mapping.rank} ({exc})")
    torch.cuda.synchronize()
    if not _mnnvl_workspace_all_succeeded(comm, published):
        return None
    if not _mnnvl_workspace_all_succeeded(comm, transport.check_packets(expected)):
        logger.warning("TP16 multicast packet verification failed")
        return None
    valid = True
    try:
        for rows in ROWS:
            transport._receive(out[:rows])
            valid &= torch.equal(out[:rows].view(torch.int16), bits[:rows])
    except (RuntimeError, TypeError, ValueError) as exc:
        logger.warning(f"Cannot start the TP16 multicast reader on rank {mapping.rank} ({exc})")
        valid = False
    if not _mnnvl_workspace_all_succeeded(comm, valid):
        logger.warning("TP16 multicast logit readout verification failed")
        return None
    logger.info(
        f"[DSpark] TP16 multicast logits ready (physical {mapping.rank}, logical {logical})"
    )
    return transport
