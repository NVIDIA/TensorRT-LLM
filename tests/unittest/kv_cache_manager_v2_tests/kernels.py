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

import contextlib
import ctypes
import os
import sys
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
    from kv_cache_manager_v2 import CudaStream, LayerId, MemAddress, TokenIdExt
else:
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

// Keep the stream busy for about `ns` nanoseconds of %globaltimer, with no host involvement: for setup
// steps that need pending events but must not wait for the host.
extern "C" __global__ void spinForNs(uint64_t ns)
{
    uint64_t t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < ns);
}
    """
    macros = [("MAX_TOKENS", str(max_tokens))]
    program_options = ProgramOptions(std="c++17", lineinfo=True, debug=debug, define_macro=macros)  # type: ignore[arg-type]
    if not debug:
        program_options.use_fast_math = True
    prog = Program(code, code_type="c++", options=program_options)
    mod = prog.compile(
        "cubin", name_expressions=("fillValues", "checkValues", "spinUntilFlag", "spinForNs")
    )
    return mod


def get_kernel(name: str, num_tokens: int) -> tuple[Kernel, int]:
    assert num_tokens > 0

    @lru_cache(maxsize=None)
    def impl(name: str, max_tokens: int) -> Kernel:
        assert name in ("fillValues", "checkValues", "spinUntilFlag", "spinForNs")
        assert max_tokens != 0 and (max_tokens & (max_tokens - 1)) == 0, (
            "max_tokens must be a power of 2"
        )
        debug = False
        # debug = not NDEBUG
        return get_program(debug, max_tokens).get_kernel(name)

    # Round up to the next power of two
    max_tokens = 2 ** ((num_tokens - 1).bit_length())
    return impl(name, max_tokens), max_tokens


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
                t if isinstance(t, int) else int.from_bytes(t[:4], "little", signed=False)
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


def keep_stream_busy(stream: CudaStream, ns: int) -> None:
    """Enqueue a kernel that keeps ``stream`` busy for about ``ns`` nanoseconds (no host involvement)."""
    kernel, _ = get_kernel("spinForNs", 1)
    _unwrap(
        drv.cuLaunchKernel(
            kernel._handle, 1, 1, 1, 1, 1, 1, 0, stream, ((ns,), (ctypes.c_uint64,)), 0
        )
    )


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
