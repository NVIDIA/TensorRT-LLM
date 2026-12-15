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

from __future__ import annotations

import array
import contextlib
import ctypes
import os
import struct
import sys
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Iterator

import cuda.bindings.driver as drv

try:
    from cuda.core import Kernel, ObjectCode, Program, ProgramOptions
except ImportError:
    from cuda.core.experimental import Kernel, Program, ProgramOptions
    from cuda.core.experimental._module import ObjectCode

if TYPE_CHECKING:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CudaStream, LayerId, MemAddress, TokenIdExt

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
    """Queue artificial GPU work on the engine stream for overlap tests."""
    global _SLEEP_TIME_NS
    previous_sleep = _SLEEP_TIME_NS
    _SLEEP_TIME_NS = 30_000
    try:
        yield
    finally:
        _SLEEP_TIME_NS = previous_sleep


_VALUE_PRELUDE = r"""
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

"""


@lru_cache(maxsize=None)
def get_program(debug: bool, max_tokens: int) -> ObjectCode:
    assert max_tokens > 0 and (max_tokens & (max_tokens - 1)) == 0, (
        "max_tokens must be a power of 2"
    )
    code = (
        _VALUE_PRELUDE
        + r"""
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
    )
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
def _get_batch_program(payload_size: int, arch: str) -> ObjectCode:
    code = (
        _VALUE_PRELUDE
        + r"""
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

static_assert(sizeof(ValueTask) == 40);
static_assert(__builtin_offsetof(ValueTask, data) == 0);
static_assert(__builtin_offsetof(ValueTask, valuesPerHead) == 8);
static_assert(__builtin_offsetof(ValueTask, numHeads) == 12);
static_assert(__builtin_offsetof(ValueTask, maxNumTokens) == 16);
static_assert(__builtin_offsetof(ValueTask, layer) == 20);
static_assert(__builtin_offsetof(ValueTask, bufId) == 24);
static_assert(__builtin_offsetof(ValueTask, beam) == 28);
static_assert(__builtin_offsetof(ValueTask, tokenOffset) == 32);
static_assert(__builtin_offsetof(ValueTask, numTokens) == 36);

struct alignas(8) BatchPayload {
    unsigned char bytes[PAYLOAD_SIZE];
};

template <bool Check>
__device__ void processValueTask(BatchPayload const& payload, uint32_t tokenBytesOffset)
{
    ValueTask task;
    memcpy(&task, payload.bytes + blockIdx.x * sizeof(ValueTask), sizeof(ValueTask));
    auto const* tokens = reinterpret_cast<uint32_t const*>(payload.bytes + tokenBytesOffset);
    auto* data = reinterpret_cast<Value*>(task.data);
    auto const valuesPerHeadSeq = task.valuesPerHead * task.maxNumTokens;
    auto const totalVals = valuesPerHeadSeq * task.numHeads;
    for (uint32_t tid = threadIdx.x; tid < totalVals; tid += blockDim.x) {
        auto const idxToken = (tid % valuesPerHeadSeq) / task.valuesPerHead;
        if (idxToken < task.numTokens) {
            auto const token = tokens[task.tokenOffset + idxToken];
            Value const expected{token, task.layer, task.bufId, task.beam};
            if constexpr (Check) {
                assertEq(data[tid], expected, idxToken);
            } else {
                data[tid] = expected;
            }
        }
    }
}

extern "C" __global__ void fillValuesBatch(
    __grid_constant__ BatchPayload const payload, uint32_t tokenBytesOffset)
{
    processValueTask<false>(payload, tokenBytesOffset);
}

extern "C" __global__ void checkValuesBatch(
    __grid_constant__ BatchPayload const payload, uint32_t tokenBytesOffset)
{
    processValueTask<true>(payload, tokenBytesOffset);
}

extern "C" __global__ void delayValuesBatch(uint64_t durationNs)
{
    uint64_t start, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
        __nanosleep(30'000u);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now - start < durationNs);
}
    """
    )
    options = ProgramOptions(
        std="c++17",
        arch=arch,
        lineinfo=True,
        use_fast_math=True,
        define_macro=[("PAYLOAD_SIZE", str(payload_size))],
    )
    prog = Program(code, code_type="c++", options=options)
    return prog.compile(
        "cubin", name_expressions=("fillValuesBatch", "checkValuesBatch", "delayValuesBatch")
    )


@lru_cache(maxsize=None)
def _get_batch_kernel(name: str, payload_size: int, context: int, arch: str) -> Kernel:
    return _get_batch_program(payload_size, arch).get_kernel(name)


@lru_cache(maxsize=None)
def _batch_arch(device_id: int) -> str:
    device = drv.CUdevice(device_id)
    attrs = drv.CUdevice_attribute
    major = _unwrap(
        drv.cuDeviceGetAttribute(attrs.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device)
    )
    minor = _unwrap(
        drv.cuDeviceGetAttribute(attrs.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device)
    )
    return f"sm_{major}{minor}"


def _batch_target() -> tuple[int, str]:
    context = _unwrap(drv.cuCtxGetCurrent())
    device = _unwrap(drv.cuCtxGetDevice())
    return int(context), _batch_arch(int(device))


_VALUE_TASK_STRUCT = struct.Struct("<Q8I")
assert _VALUE_TASK_STRUCT.size == 40
# The payload and its offset argument must fit in CUDA's 32,764-byte parameter area.
_SMALL_PAYLOAD_SIZE = 4088
_LARGE_PAYLOAD_SIZE = 32752
_MAX_BATCH_DELAY_NS = 50_000_000


@lru_cache(maxsize=None)
def _payload_type(size: int) -> type[ctypes.Structure]:
    class Payload(ctypes.Structure):
        _fields_ = [("bytes", ctypes.c_ubyte * size)]

    return Payload


def encode_token(token: TokenIdExt) -> int:
    """Encode a token ID or multimodal token digest as an unsigned 32-bit value."""
    if isinstance(token, int):
        return token & 0xFFFFFFFF
    raw = token[:4] if isinstance(token, (bytes, bytearray)) else token.digest[:4]
    return int.from_bytes(raw, "little", signed=False)


class ValueBatch:
    """Pack 40-byte page tasks and unsigned 32-bit tokens into CUDA launch arguments.

    Args:
        source_tokens: An `array('I')` of encoded tokens, indexed by each task's token offset.
    """

    def __init__(self, source_tokens: array.array) -> None:
        self._source_tokens = source_tokens
        self._chunks: list[tuple[bytearray, array.array]] = []
        self._tasks = bytearray()
        self._tokens = array.array("I")
        self._offsets: dict[tuple[int, int], int] = {}

    def _finish_chunk(self) -> None:
        if self._tasks:
            self._chunks.append((self._tasks, self._tokens))
            self._tasks = bytearray()
            self._tokens = array.array("I")
            self._offsets.clear()

    @property
    def task_count(self) -> int:
        return (
            sum(len(tasks) for tasks, _ in self._chunks) + len(self._tasks)
        ) // _VALUE_TASK_STRUCT.size

    def add(
        self,
        *,
        address: int,
        values_per_head: int,
        num_heads: int,
        page_tokens: int,
        layer: int,
        buffer: int,
        beam: int,
        token_offset: int,
        token_count: int,
    ) -> None:
        """Append a fill/check task for one page slice, splitting if needed to fit the payload.

        Args:
            address: Base device address of the first token in head 0 for this task.
            values_per_head: Number of 16-byte `Value` entries per token in one head.
            num_heads: Number of attention heads stored in the page.
            page_tokens: Token stride per head in the page (`maxNumTokens`).
            layer: Layer index encoded into each `Value`.
            buffer: Buffer index within the layer encoded into each `Value`.
            beam: Beam index encoded into each `Value`.
            token_offset: Start index in `source_tokens` for the task's tokens.
            token_count: Number of consecutive tokens to fill or check.
        """
        # A very wide page can span multiple launches. Each head still uses the
        # original page stride, and the next task starts at the next token.
        token_size = self._tokens.itemsize
        max_tokens = (_LARGE_PAYLOAD_SIZE - _VALUE_TASK_STRUCT.size) // token_size
        while token_count:
            count = min(token_count, max_tokens)
            key = (token_offset, count)
            offset = self._offsets.get(key)
            extra_tokens = count if offset is None else 0
            if (
                len(self._tasks)
                + _VALUE_TASK_STRUCT.size
                + (len(self._tokens) + extra_tokens) * token_size
                > _LARGE_PAYLOAD_SIZE
            ):
                self._finish_chunk()
                offset = None
            if offset is None:
                offset = len(self._tokens)
                tokens = self._source_tokens[token_offset : token_offset + count]
                assert len(tokens) == count
                self._tokens.extend(tokens)
                self._offsets[key] = offset

            self._tasks.extend(
                _VALUE_TASK_STRUCT.pack(
                    address,
                    values_per_head,
                    num_heads,
                    page_tokens,
                    layer,
                    buffer,
                    beam,
                    offset,
                    count,
                )
            )
            token_count -= count
            token_offset += count
            address += count * values_per_head * ctypes.sizeof(Value)

    def launch(self, stream: CudaStream, *, check: bool, consume: bool = True) -> None:
        """Enqueue all pending tasks, clearing them afterwards when `consume` is true.

        Args:
            stream: CUDA stream that orders the tasks with the caller's other work.
            check: Compare existing values when true, or fill them when false.
                A mismatch raises a device assertion and leaves the CUDA context unusable.
            consume: Clear the queued chunks after launching. Set false to launch the same
                batch again (for example, pre- and post-write verification).
        """
        self._finish_chunk()
        if not self._chunks:
            return
        name = "checkValuesBatch" if check else "fillValuesBatch"
        target = _batch_target()
        kernels: dict[int, Kernel] = {}
        for tasks, tokens in self._chunks:
            data = tasks + tokens.tobytes()
            size = _SMALL_PAYLOAD_SIZE if len(data) <= _SMALL_PAYLOAD_SIZE else _LARGE_PAYLOAD_SIZE
            if size not in kernels:
                kernels[size] = _get_batch_kernel(name, size, *target)
            payload = _payload_type(size)()
            ctypes.memmove(
                ctypes.addressof(payload), (ctypes.c_char * len(data)).from_buffer(data), len(data)
            )
            _unwrap(
                drv.cuLaunchKernel(
                    kernels[size]._handle,
                    len(tasks) // _VALUE_TASK_STRUCT.size,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream,
                    ((payload, len(tasks)), (None, ctypes.c_uint32)),
                    0,
                )
            )
        if consume:
            self._chunks.clear()


def delay_value_batches(task_count: int, stream: CudaStream) -> None:
    """Keep stream work pending for overlap tests, with a bounded delay per step."""
    if not _SLEEP_TIME_NS or not task_count:
        return
    target = _batch_target()
    # Compile and load the workers before starting the stream's delay.
    for size in (_SMALL_PAYLOAD_SIZE, _LARGE_PAYLOAD_SIZE):
        for name in ("fillValuesBatch", "checkValuesBatch"):
            _get_batch_kernel(name, size, *target)
    kernel = _get_batch_kernel("delayValuesBatch", _SMALL_PAYLOAD_SIZE, *target)
    duration = min(_SLEEP_TIME_NS * task_count, _MAX_BATCH_DELAY_NS)
    _unwrap(
        drv.cuLaunchKernel(
            kernel._handle, 1, 1, 1, 1, 1, 1, 0, stream, ((duration,), (ctypes.c_uint64,)), 0
        )
    )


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
    Tokens = _get_ctypes_struct(max_tokens)
    return Tokens(tokens=(ctypes.c_uint32 * max_tokens)(*(encode_token(t) for t in tokens)))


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
