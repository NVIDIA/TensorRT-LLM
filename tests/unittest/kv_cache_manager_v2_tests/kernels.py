# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import array
import contextlib
import ctypes
import os
import struct
import sys
import threading
import time
from collections.abc import Sequence
from functools import lru_cache
from importlib.util import find_spec
from typing import TYPE_CHECKING, Iterator

import cuda.bindings.driver as drv

try:
    from cuda.core import Kernel, ObjectCode, Program, ProgramOptions
except ImportError:
    from cuda.core.experimental import Kernel, Program, ProgramOptions
    from cuda.core.experimental._module import ObjectCode

if not TYPE_CHECKING and find_spec("kv_cache_manager_v2") is not None:
    from kv_cache_manager_v2 import CudaStream, LayerId, MemAddress, MmItemContext, TokenIdExt
else:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        CudaStream,
        LayerId,
        MemAddress,
        MmItemContext,
        TokenIdExt,
    )

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
# cuda_test_utils supplies temporary_sys_path, so its own path entry is added and
# removed by hand here; every later sibling import goes through that helper.
_ADDED_TEST_DIR = _TEST_DIR not in sys.path
if _ADDED_TEST_DIR:
    sys.path.insert(0, _TEST_DIR)
try:
    from cuda_test_utils import _unwrap, div_up, exact_div  # noqa: E402
finally:
    if _ADDED_TEST_DIR:
        sys.path.remove(_TEST_DIR)

_SLEEP_TIME_NS: int = 0


@contextlib.contextmanager
def enable_kernel_delay() -> Iterator[None]:
    global _SLEEP_TIME_NS
    _SLEEP_TIME_NS = 30_000
    yield
    _SLEEP_TIME_NS = 0


@lru_cache(maxsize=None)
def get_program(debug: bool, max_tokens: int) -> ObjectCode:
    assert max_tokens > 0 and (max_tokens & (max_tokens - 1)) == 0, (
        "max_tokens must be a power of 2"
    )
    code = r"""
#if !defined(__CUDACC_RTC__)
#include <cassert>
#include <cstdio>
#endif

#ifdef NDEBUG
__device__ inline void check(bool condition) {
    if (!condition) {
        asm volatile("trap;" ::: "memory");
    }
}
#else
#define check assert
#endif

using uint32_t = unsigned int;
using uint16_t = unsigned short;
using uint64_t = unsigned long long;

struct alignas(16) Value {
    uint32_t token;
    uint32_t layer;
    uint32_t role;
    uint32_t beam;

    __device__ inline bool operator==(Value const& other) const {
        return token == other.token && layer == other.layer && role == other.role && beam == other.beam;
    }
    __device__ inline bool operator!=(Value const& other) const {
        return !(*this == other);
    }
};

constexpr uint32_t kMAX_TOKENS = MAX_TOKENS;

struct Tokens {
    uint32_t tokens[kMAX_TOKENS];
};

extern "C" __global__ void fillValues(Value* data, uint32_t valuesPerHead, uint32_t numHeads,
        uint32_t maxNumTokens, uint32_t layer, uint32_t buf_id, uint32_t beam,
        __grid_constant__ const Tokens tokens, uint32_t numTokens, uint32_t sleepTime)
{
    check(numTokens <= kMAX_TOKENS);
    auto const tid = (static_cast<uint32_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    auto const valuesPerHeadSeq = valuesPerHead * maxNumTokens;
    auto const idxHead = tid / valuesPerHeadSeq;
    auto const idxToken = tid % valuesPerHeadSeq / valuesPerHead;
    if (idxToken < numTokens && idxHead < numHeads) {
        auto const token = tokens.tokens[idxToken];
        auto const value = Value{token, layer, buf_id, beam};
        data[tid] = value;
    }
    if (sleepTime > 0 && tid == 0) {
        __nanosleep(sleepTime);
    }
}

__device__ inline void assertEq(Value const& a, Value const& b, uint32_t idxToken) {
#ifndef NDEBUG
    if (a != b) {
        printf("idxToken %03d:(%d, %d, %d, %d) != (%d, %d, %d, %d), ctaId=%d, thrdId=%d\n",
                idxToken, a.token, a.layer, a.role, a.beam,
                b.token, b.layer, b.role, b.beam,
                blockIdx.x, threadIdx.x);
    }
#endif
    check(a == b);
}

extern "C" __global__ void checkValues(Value const* data, uint32_t valuesPerHead, uint32_t numHeads,
        uint32_t maxNumTokens, uint32_t layer, uint32_t buf_id, uint32_t beam,
        __grid_constant__ const Tokens tokens, uint32_t numTokens, uint32_t sleepTime)
{
    check(numTokens <= kMAX_TOKENS);
    auto const tid = (static_cast<uint32_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    auto const valuesPerHeadSeq = valuesPerHead * maxNumTokens;
    auto const idxHead = tid / valuesPerHeadSeq;
    auto const idxToken = tid % valuesPerHeadSeq / valuesPerHead;
    if (idxToken < numTokens && idxHead < numHeads) {
        auto const token = tokens.tokens[idxToken];
        auto const value = Value{token, layer, buf_id, beam};
        assertEq(data[tid], value, idxToken);
    }
    if (sleepTime > 0 && tid == 0) {
        __nanosleep(sleepTime);
    }
}

// Spin until the host sets *flag to non-zero (or a bail-out iteration budget is
// exhausted so a buggy/leaked gate cannot hang the GPU forever). Used to keep a
// stream deterministically busy from the host side in ordering tests.
extern "C" __global__ void spinUntilFlag(volatile uint32_t const* flag, uint64_t maxIters)
{
    for (uint64_t i = 0; *flag == 0u && i < maxIters; ++i) {
        __nanosleep(1'000'000u);
    }
}
    """
    macros = [("MAX_TOKENS", str(max_tokens))]
    program_options = ProgramOptions(std="c++17", lineinfo=True, debug=debug, define_macro=macros)  # type: ignore[arg-type]
    if not debug:
        program_options.use_fast_math = True
    prog = Program(code, code_type="c++", options=program_options)
    mod = prog.compile("cubin", name_expressions=("fillValues", "checkValues", "spinUntilFlag"))
    return mod


@lru_cache(maxsize=None)
def _get_kernel_impl(name: str, max_tokens: int) -> Kernel:
    assert name in ("fillValues", "checkValues", "spinUntilFlag")
    assert max_tokens != 0 and (max_tokens & (max_tokens - 1)) == 0, (
        "max_tokens must be a power of 2"
    )
    debug = False
    # debug = not NDEBUG
    return get_program(debug, max_tokens).get_kernel(name)


def get_kernel(name: str, num_tokens: int) -> tuple[Kernel, int]:
    assert num_tokens > 0
    # Round up to the next power of two
    max_tokens = 2 ** ((num_tokens - 1).bit_length())
    return _get_kernel_impl(name, max_tokens), max_tokens


@lru_cache(maxsize=None)
def _get_batch_program(debug: bool) -> ObjectCode:
    code = r"""
#if !defined(__CUDACC_RTC__)
#include <cassert>
#include <cstdio>
#endif

#ifdef NDEBUG
__device__ inline void check(bool condition) {
    if (!condition) {
        asm volatile("trap;" ::: "memory");
    }
}
#else
#define check assert
#endif

using uint32_t = unsigned int;
using uint64_t = unsigned long long;

struct alignas(16) Value {
    uint32_t token;
    uint32_t layer;
    uint32_t role;
    uint32_t beam;

    __device__ inline bool operator==(Value const& other) const {
        return token == other.token && layer == other.layer && role == other.role && beam == other.beam;
    }
    __device__ inline bool operator!=(Value const& other) const {
        return !(*this == other);
    }
};

struct alignas(8) ValueTask {
    uint64_t data;
    uint32_t valuesPerHead;
    uint32_t numHeads;
    uint32_t maxNumTokens;
    uint32_t layer;
    uint32_t bufId;
    uint32_t beam;
    uint32_t tokenOffset;
    uint32_t numTokens;
};

extern "C" __global__ void fillValuesBatch(
    ValueTask const* tasks, uint32_t const* tokens, uint32_t sleepTime)
{
    ValueTask const task = tasks[blockIdx.x];
    auto* data = reinterpret_cast<Value*>(task.data);
    auto const valuesPerHeadSeq = task.valuesPerHead * task.maxNumTokens;
    auto const totalVals = valuesPerHeadSeq * task.numHeads;
    for (uint32_t tid = threadIdx.x; tid < totalVals; tid += blockDim.x) {
        auto const idxToken = (tid % valuesPerHeadSeq) / task.valuesPerHead;
        if (idxToken < task.numTokens) {
            auto const token = tokens[task.tokenOffset + idxToken];
            data[tid] = Value{token, task.layer, task.bufId, task.beam};
        }
    }
    if (sleepTime > 0 && blockIdx.x == 0 && threadIdx.x == 0) {
        __nanosleep(sleepTime);
    }
}

extern "C" __global__ void checkValuesBatch(
    ValueTask const* tasks, uint32_t const* tokens, uint32_t sleepTime)
{
    ValueTask const task = tasks[blockIdx.x];
    auto const* data = reinterpret_cast<Value const*>(task.data);
    auto const valuesPerHeadSeq = task.valuesPerHead * task.maxNumTokens;
    auto const totalVals = valuesPerHeadSeq * task.numHeads;
    for (uint32_t tid = threadIdx.x; tid < totalVals; tid += blockDim.x) {
        auto const idxToken = (tid % valuesPerHeadSeq) / task.valuesPerHead;
        if (idxToken < task.numTokens) {
            auto const token = tokens[task.tokenOffset + idxToken];
            auto const expected = Value{token, task.layer, task.bufId, task.beam};
            check(data[tid] == expected);
        }
    }
    if (sleepTime > 0 && blockIdx.x == 0 && threadIdx.x == 0) {
        __nanosleep(sleepTime);
    }
}
    """
    program_options = ProgramOptions(std="c++17", lineinfo=True, debug=debug)
    if not debug:
        program_options.use_fast_math = True
    prog = Program(code, code_type="c++", options=program_options)
    return prog.compile("cubin", name_expressions=("fillValuesBatch", "checkValuesBatch"))


@lru_cache(maxsize=None)
def _get_batch_kernel(name: str) -> Kernel:
    assert name in ("fillValuesBatch", "checkValuesBatch")
    return _get_batch_program(False).get_kernel(name)


VALUE_TASK_STRUCT = struct.Struct("<QIIIIIIII")
assert VALUE_TASK_STRUCT.size == 40


class _BatchScratchSlot:
    """Pinned host + device staging buffer guarded by a CUDA completion event."""

    __slots__ = ("capacity", "dev_ptr", "event", "host_ptr")

    def __init__(self, initial_bytes: int) -> None:
        self.capacity = 0
        self.host_ptr = 0
        self.dev_ptr = 0
        self.event = _unwrap(drv.cuEventCreate(drv.CUevent_flags.CU_EVENT_DISABLE_TIMING))
        try:
            self._alloc(initial_bytes)
        except BaseException:
            self.close()
            raise

    def _alloc(self, num_bytes: int) -> None:
        cap = max(num_bytes, 256 << 10)
        host_ptr = int(_unwrap(drv.cuMemAllocHost(cap)))
        try:
            dev_ptr = int(_unwrap(drv.cuMemAlloc(cap)))
        except BaseException:
            drv.cuMemFreeHost(host_ptr)
            raise
        self.host_ptr = host_ptr
        self.dev_ptr = dev_ptr
        self.capacity = cap

    def close(self) -> None:
        host_ptr, dev_ptr, event = self.host_ptr, self.dev_ptr, self.event
        self.host_ptr = 0
        self.dev_ptr = 0
        self.capacity = 0
        self.event = None
        if host_ptr:
            drv.cuMemFreeHost(host_ptr)
        if dev_ptr:
            drv.cuMemFree(dev_ptr)
        if event is not None:
            drv.cuEventDestroy(event)

    def ensure(self, num_bytes: int) -> None:
        if num_bytes <= self.capacity:
            return
        old_host, old_dev = self.host_ptr, self.dev_ptr
        self.host_ptr = 0
        self.dev_ptr = 0
        self.capacity = 0
        if old_host:
            _unwrap(drv.cuMemFreeHost(old_host))
        if old_dev:
            _unwrap(drv.cuMemFree(old_dev))
        self._alloc(max(num_bytes * 2, 256 << 10))

    def is_ready(self) -> bool:
        (res,) = drv.cuEventQuery(self.event)
        if res == drv.CUresult.CUDA_SUCCESS:
            return True
        if res == drv.CUresult.CUDA_ERROR_NOT_READY:
            return False
        _unwrap((res,))
        return False


_BATCH_SCRATCH_COND = threading.Condition()
_BATCH_SCRATCH_POOL: list[_BatchScratchSlot] = []
_BATCH_ARG_TYPES = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32)
_MAX_BATCH_SLEEP_NS = 1_000_000
_MAX_SCRATCH_SLOTS = 8
_NUM_SCRATCH_SLOTS = 0
_SCRATCH_WAIT_TIMEOUT_S = 30.0


def _drop_scratch_reservation() -> None:
    global _NUM_SCRATCH_SLOTS
    with _BATCH_SCRATCH_COND:
        _NUM_SCRATCH_SLOTS -= 1
        _BATCH_SCRATCH_COND.notify()


def _return_scratch(slot: _BatchScratchSlot) -> None:
    with _BATCH_SCRATCH_COND:
        _BATCH_SCRATCH_POOL.append(slot)
        _BATCH_SCRATCH_COND.notify()


def _acquire_scratch(num_bytes: int) -> _BatchScratchSlot:
    global _NUM_SCRATCH_SLOTS
    deadline = time.monotonic() + _SCRATCH_WAIT_TIMEOUT_S
    slot: _BatchScratchSlot | None = None
    wait_slot: _BatchScratchSlot | None = None
    with _BATCH_SCRATCH_COND:
        while True:
            for idx, candidate in enumerate(_BATCH_SCRATCH_POOL):
                if candidate.is_ready():
                    slot = _BATCH_SCRATCH_POOL.pop(idx)
                    break
            else:
                if _NUM_SCRATCH_SLOTS < _MAX_SCRATCH_SLOTS:
                    _NUM_SCRATCH_SLOTS += 1
                    break
                if _BATCH_SCRATCH_POOL:
                    wait_slot = _BATCH_SCRATCH_POOL.pop(0)
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Timed out waiting for a batch scratch slot")
                _BATCH_SCRATCH_COND.wait(remaining)
                continue
            break

    if wait_slot is not None:
        try:
            _unwrap(drv.cuEventSynchronize(wait_slot.event))
            wait_slot.ensure(num_bytes)
        except BaseException:
            if drv.cuEventQuery(wait_slot.event) == (drv.CUresult.CUDA_SUCCESS,):
                wait_slot.close()
            _drop_scratch_reservation()
            raise
        return wait_slot

    if slot is None:
        try:
            return _BatchScratchSlot(num_bytes)
        except BaseException:
            _drop_scratch_reservation()
            raise

    try:
        slot.ensure(num_bytes)
    except BaseException:
        slot.close()
        _drop_scratch_reservation()
        raise
    return slot


def encode_token(token: TokenIdExt) -> int:
    if isinstance(token, int):
        return token & 0xFFFFFFFF
    raw = token.digest[:4] if isinstance(token, MmItemContext) else token[:4]
    return int.from_bytes(raw, "little", signed=False)


def _launch_values_batch(
    kernel_name: str,
    task_bytes: bytes | bytearray,
    num_tasks: int,
    tokens: array.array,
    stream: CudaStream,
) -> None:
    if num_tasks == 0:
        return
    kernel = _get_batch_kernel(kernel_name)
    t_len = len(task_bytes)
    tok_bytes = tokens.tobytes()
    tok_offset = (t_len + 7) & ~7
    total_bytes = tok_offset + len(tok_bytes)

    slot = _acquire_scratch(total_bytes)
    queued = False
    try:
        src = (
            (ctypes.c_char * t_len).from_buffer(task_bytes)
            if isinstance(task_bytes, bytearray)
            else task_bytes
        )
        ctypes.memmove(slot.host_ptr, src, t_len)
        if tok_bytes:
            ctypes.memmove(slot.host_ptr + tok_offset, tok_bytes, len(tok_bytes))
        queued = True
        _unwrap(drv.cuMemcpyHtoDAsync(slot.dev_ptr, slot.host_ptr, total_bytes, stream))

        sleep_ns = min(_SLEEP_TIME_NS * num_tasks, _MAX_BATCH_SLEEP_NS) if _SLEEP_TIME_NS else 0
        args = (slot.dev_ptr, slot.dev_ptr + tok_offset, sleep_ns)
        _unwrap(
            drv.cuLaunchKernel(
                kernel._handle,
                num_tasks,
                1,
                1,
                256,
                1,
                1,
                0,
                stream,
                (args, _BATCH_ARG_TYPES),
                0,
            )
        )
        _unwrap(drv.cuEventRecord(slot.event, stream))
    except BaseException:
        if not queued:
            _return_scratch(slot)
        else:
            if drv.cuStreamSynchronize(stream) == (drv.CUresult.CUDA_SUCCESS,):
                slot.close()
            _drop_scratch_reservation()
        raise
    _return_scratch(slot)


def fill_values_batch(
    task_bytes: bytes | bytearray,
    num_tasks: int,
    tokens: array.array,
    stream: CudaStream,
) -> None:
    _launch_values_batch("fillValuesBatch", task_bytes, num_tasks, tokens, stream)


def check_values_batch(
    task_bytes: bytes | bytearray,
    num_tasks: int,
    tokens: array.array,
    stream: CudaStream,
) -> None:
    _launch_values_batch("checkValuesBatch", task_bytes, num_tasks, tokens, stream)


class Value(ctypes.Structure):
    _fields_ = [
        ("token", ctypes.c_uint32),
        ("layer", ctypes.c_uint32),
        ("buf_id", ctypes.c_uint32),
        ("beam", ctypes.c_uint32),
    ]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Value):
            return NotImplemented
        return (
            self.token == other.token
            and self.layer == other.layer
            and self.buf_id == other.buf_id
            and self.beam == other.beam
        )

    def __str__(self) -> str:
        return (
            f"Value(token={self.token}, layer={self.layer}, buf_id={self.buf_id}, beam={self.beam})"
        )


@lru_cache(maxsize=None)
def _get_ctypes_struct(max_tokens: int) -> type[ctypes.Structure]:
    class Tokens(ctypes.Structure):
        _fields_ = [
            ("tokens", ctypes.c_uint32 * max_tokens),
        ]

    Tokens.__name__ = f"Tokens_{max_tokens}"
    return Tokens


def _make_tokens(tokens: Sequence[TokenIdExt], max_tokens: int) -> ctypes.Structure:
    assert len(tokens) <= max_tokens
    padded = list(tokens) + [0] * (max_tokens - len(tokens))
    Tokens = _get_ctypes_struct(max_tokens)
    return Tokens(
        tokens=(ctypes.c_uint32 * max_tokens)(
            *[
                t
                if isinstance(t, int)
                else int.from_bytes(
                    t.digest[:4] if isinstance(t, MmItemContext) else t[:4],
                    "little",
                    signed=False,
                )
                for t in padded
            ]
        )
    )


def fill_values(
    address: MemAddress,
    bytes_per_head: int,
    num_heads: int,
    max_num_tokens: int,
    layer: LayerId,
    buf_id: int,
    beam: int,
    tokens: Sequence[TokenIdExt],
    stream: CudaStream,
):
    values_per_head = exact_div(bytes_per_head, ctypes.sizeof(Value))
    num_tokens = len(tokens)
    if num_tokens == 0:
        return
    kernel, max_tokens = get_kernel("fillValues", len(tokens))
    args = (
        address,
        values_per_head,
        num_heads,
        max_num_tokens,
        layer,
        buf_id,
        beam,
        _make_tokens(tokens, max_tokens),
        num_tokens,
        _SLEEP_TIME_NS,
    )
    arg_types = (
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        None,
        ctypes.c_uint32,
        ctypes.c_uint32,
    )
    num_threads = values_per_head * num_heads * max_num_tokens
    cta_size = 256
    _unwrap(
        drv.cuLaunchKernel(
            kernel._handle,
            div_up(num_threads, cta_size),
            1,
            1,
            cta_size,
            1,
            1,
            0,
            stream,
            (args, arg_types),
            0,
        )
    )


def check_values(
    address: MemAddress,
    bytes_per_head: int,
    num_heads: int,
    max_num_tokens: int,
    layer: LayerId,
    buf_id: int,
    beam: int,
    tokens: Sequence[TokenIdExt],
    stream: CudaStream,
):
    values_per_head = exact_div(bytes_per_head, ctypes.sizeof(Value))
    num_tokens = len(tokens)
    if num_tokens == 0:
        return
    kernel, max_tokens = get_kernel("checkValues", len(tokens))
    args = (
        address,
        values_per_head,
        num_heads,
        max_num_tokens,
        layer,
        buf_id,
        beam,
        _make_tokens(tokens, max_tokens),
        num_tokens,
        _SLEEP_TIME_NS,
    )
    arg_types = (
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        None,
        ctypes.c_uint32,
        ctypes.c_uint32,
    )
    num_threads = values_per_head * num_heads * max_num_tokens
    cta_size = 256
    _unwrap(
        drv.cuLaunchKernel(
            kernel._handle,
            div_up(num_threads, cta_size),
            1,
            1,
            cta_size,
            1,
            1,
            0,
            stream,
            (args, arg_types),
            0,
        )
    )


def debug_dump_tokens(
    addr: MemAddress, token_bytes: int, num_tokens: int, stream: CudaStream
) -> Iterator[Value]:
    if num_tokens == 0:
        return
    val_size = ctypes.sizeof(Value)
    values_per_token = exact_div(token_bytes, val_size)
    host_buf = (Value * values_per_token * num_tokens)()
    ptr = ctypes.addressof(host_buf)
    _unwrap(drv.cuMemcpyDtoHAsync(ptr, addr, num_tokens * token_bytes, stream))
    _unwrap(drv.cuStreamSynchronize(stream))
    for i in range(num_tokens):
        token = host_buf[i]
        value = Value.from_buffer_copy(token[0])
        for j in range(1, values_per_token):
            assert token[j] == token[0]
        yield value


class HostGate:
    """Deterministically blocks CUDA streams until the host calls release().

    Enqueues a device-side spin kernel that polls a host-mapped flag. Work
    enqueued on a gated stream after block_stream() cannot start until
    release() is called (or the kernel's bail-out iteration budget expires,
    which makes dependent ordering assertions fail loudly instead of hanging).
    """

    def __init__(self) -> None:
        result, ptr = drv.cuMemHostAlloc(4, drv.CU_MEMHOSTALLOC_DEVICEMAP)
        _unwrap(result)
        self._host_ptr = int(ptr)
        ctypes.c_uint32.from_address(self._host_ptr).value = 0
        result, device_ptr = drv.cuMemHostGetDevicePointer(self._host_ptr, 0)
        _unwrap(result)
        self._device_ptr = int(device_ptr)

    def block_stream(self, stream: CudaStream, max_iters: int = 100_000) -> None:
        kernel, _ = get_kernel("spinUntilFlag", 1)
        args = (self._device_ptr, max_iters)
        arg_types = (ctypes.c_void_p, ctypes.c_uint64)
        _unwrap(
            drv.cuLaunchKernel(kernel._handle, 1, 1, 1, 1, 1, 1, 0, stream, (args, arg_types), 0)
        )

    def release(self) -> None:
        ctypes.c_uint32.from_address(self._host_ptr).value = 1

    def close(self) -> None:
        if self._host_ptr:
            self.release()
            _unwrap(drv.cuMemFreeHost(self._host_ptr))
            self._host_ptr = 0
