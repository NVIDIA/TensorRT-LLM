# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""Helpers the PLP attention kernels share."""

from dataclasses import replace

import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import Float32, Int32, Int64

# Leading modes of a tensor that are one tile for a TMA copy: a tile in the shape that the tensor
# cores take, and a box of rows and columns.
MMA_TILE_MODES = 3
BOX_MODES = 2


def tma_partition_tiles(atom, smem, gmem, tile_modes: int, gmem_tile_modes: int | None = None):
    """The tiles of `smem` and of `gmem` for copies with the TMA atom `atom`, without multicast.

    The first `tile_modes` modes of each tensor are one tile, and the copy of a tile moves all
    of them. `gmem_tile_modes` is the number of these modes of `gmem` when it is not
    `tile_modes`. The function returns the tensor in shared memory and the tensor in global
    memory, each with the tile as its first mode.
    """
    if gmem_tile_modes is None:
        gmem_tile_modes = tile_modes
    return cute.nvgpu.cpasync.tma_partition(
        atom,
        0,
        cute.make_layout(1),
        cute.group_modes(smem, 0, tile_modes),
        cute.group_modes(gmem, 0, gmem_tile_modes),
    )


def select_pipeline(index, pipe0, pipe1):
    """`pipe0` when `index` is 0, `pipe1` when it is 1, selected at run time.

    The two pipelines must be of the same kind and have the same agents. The result is a handle
    to the barriers of the selected pipeline. The address of a barrier is the address in `pipe0`
    plus `index` times the distance to the address in `pipe1`. The function copies the pipeline
    object, because the constructor of a pipeline initializes its barriers, and these barriers
    are initialized already.
    """

    def select_barriers(barriers0, barriers1):
        pointer0 = barriers0.barrier_storage
        distance = barriers1.barrier_storage.toint() - pointer0.toint()
        pointer = cute.make_ptr(
            pointer0.dtype,
            pointer0.toint() + Int32(index) * distance,
            pointer0.memspace,
            assumed_align=pointer0.alignment,
        )
        return barriers0.__new_from_mlir_values__([pointer])

    return replace(
        pipe0,
        sync_object_full=select_barriers(pipe0.sync_object_full, pipe1.sync_object_full),
        sync_object_empty=select_barriers(pipe0.sync_object_empty, pipe1.sync_object_empty),
    )


@cute.jit
def _busy_poll_free_slot(producer, sleep_ns):
    free = producer.try_acquire()
    while not free:
        cute.arch.inline_ptx(f"nanosleep.u32 {sleep_ns};")
        free = producer.try_acquire()
    return free


@cute.jit
def _busy_poll_ready_data(consumer, sleep_ns):
    ready = consumer.try_wait()
    while not ready:
        cute.arch.inline_ptx(f"nanosleep.u32 {sleep_ns};")
        ready = consumer.try_wait()
    return ready


def acquire_and_advance_busy_poll(producer, sleep_ns):
    """Acquire the next free buffer of `producer` and return its handle.

    The thread sleeps `sleep_ns` nanoseconds between the checks for a free buffer. It does not
    wake on each barrier event of the CTA, as a thread in a blocking wait does. With `sleep_ns`
    None the wait is a blocking wait.
    """
    if sleep_ns is None:
        return producer.acquire_and_advance()
    return producer.acquire_and_advance(_busy_poll_free_slot(producer, sleep_ns))


def wait_and_advance_busy_poll(consumer, sleep_ns):
    """Wait for the data in the next buffer of `consumer` and return its handle.

    The thread sleeps `sleep_ns` nanoseconds between the checks for the data. It does not wake
    on each barrier event of the CTA, as a thread in a blocking wait does. With `sleep_ns` None
    the wait is a blocking wait.
    """
    if sleep_ns is None:
        return consumer.wait_and_advance()
    return consumer.wait_and_advance(_busy_poll_ready_data(consumer, sleep_ns))


def acquire_next_slot(producer, stage: int, stages: int):
    """Acquire the next buffer of `stage` in a pipeline that `stages` stages share, and return
    its handle.

    The buffers of the pipeline go to the stages in turn: stage 0 has the first buffer, stage 1
    the second, and so on. The function steps over the buffers of the stages before `stage`,
    acquires the buffer of `stage`, and steps over the buffers of the stages after it.
    """
    for _ in range(stage):
        producer.advance()
    handle = producer.acquire_and_advance()
    for _ in range(stages - 1 - stage):
        producer.advance()
    return handle


def wait_next_slot(consumer, stage: int, stages: int):
    """Wait for the data in the next buffer of `stage` in a pipeline that `stages` stages share,
    and return its handle.

    The buffers of the pipeline go to the stages in turn, as for `acquire_next_slot`.
    """
    for _ in range(stage):
        consumer.advance()
    handle = consumer.wait_and_advance()
    for _ in range(stages - 1 - stage):
        consumer.advance()
    return handle


def subgroup_sync(barrier):
    cute.arch.inline_ptx(f"barrier.cta.sync {barrier.barrier_id}, {barrier.num_threads};")


def _tmem_acquire():
    cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;")


def _tmem_release():
    cute.arch.inline_ptx("tcgen05.fence::before_thread_sync;")


@cute.jit
def cp_async_bulk_1d_global2shared(dst, src, size: int, barrier):
    """Start an asynchronous copy of `size` bytes from `src` in global memory to `dst` in the
    shared memory of this CTA.

    The copy moves the bytes as they are. It does not use a TMA descriptor and it does not
    swizzle. When the copy is complete, the byte count of `barrier` decreases by `size`. One
    thread of the calling warp issues the copy. The two addresses and `size` must be multiples
    of 16 bytes.
    """
    with cute.arch.elect_one():
        cute.arch.inline_ptx(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
            "[{$r0}], [{$r1}], {$r2}, [{$r3}];",
            read_only_args=[
                Int32(dst.toint()),
                Int64(src.toint()),
                Int32(size),
                Int32(barrier.toint()),
            ],
        )


def select_ternary(cond, if_value, else_value, dtype):
    """`if_value` when `cond` is true, `else_value` when it is not, as `dtype`, without a branch.

    `cond` can be a run-time value or a Python `bool`. The library function `cutlass.select_`
    accepts only a run-time condition, thus a Python `bool` selects the value at compile time.
    """
    if isinstance(cond, bool):
        return dtype(if_value if cond else else_value)
    return dtype(cutlass.select_(cond, dtype(if_value), dtype(else_value)))


def thread_fmax(values) -> Float32:
    """The largest of the FP32 values that one thread holds in registers.

    `values` is a Python list of register values. The function emits a tree of three-input
    `max.f32` instructions, which is half the instruction count of a tree of two-input ones.
    """
    while len(values) > 2:
        groups = len(values) // 3
        values = [
            cute.arch.inline_ptx(
                "max.f32 {$w0}, {$r0}, {$r1}, {$r2};",
                write_only_types=[Float32],
                read_only_args=values[group * 3 : group * 3 + 3],
            )
            for group in range(groups)
        ] + values[groups * 3 :]
    return cute.arch.fmax(*values) if len(values) == 2 else values[0]


def _pack_float8_codes(pair01, pair23) -> Int32:
    """Four 8-bit float codes in one 32-bit word, from four FP32 numbers.

    A code is the bit pattern of an 8-bit float, read as an integer. Each input is the code that
    the caller wants, as a real number. The function rounds it to the nearest integer, limits it
    to 0..255 and puts it in one byte. `pair01` holds inputs 0 and 1. `pair23` holds inputs 2
    and 3. Input 0 goes to the lowest byte.

    The code increases by a constant each time the value of the float doubles, because the
    lowest exponent bit has that weight: 4 for E5M2, 8 for E4M3. Thus a code that is a linear
    function of a score is a float that is an exponential function of the score. The softmax
    uses this to make probabilities without an exponential instruction. The caller selects the
    format with the slope and the offset of its linear function. Code 0 is the value 0.0.
    """
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .s32 a, b, c, d;\n"
        "  .reg .b32 tail;\n"
        # Round each input to the nearest integer.
        "  cvt.rni.s32.f32 a, {$r0}; cvt.rni.s32.f32 b, {$r1};\n"
        "  cvt.rni.s32.f32 c, {$r2}; cvt.rni.s32.f32 d, {$r3};\n"
        # Limit c and d to 0..255 and put them in the two low bytes of `tail`.
        "  cvt.pack.sat.u8.s32.b32 tail, d, c, 0;\n"
        # Limit a and b to 0..255. The result is the bytes a, b, c, d from the lowest byte.
        "  cvt.pack.sat.u8.s32.b32 {$w0}, b, a, tail;\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[*pair01, *pair23],
    )


def make_aligned_tensor(pointer, dtype, space, size: int) -> cute.Tensor:
    """A 1-D tensor of `size` elements of `dtype` at an address in the address space `space`.
    The address is a multiple of 16 bytes, so that a load or a store of 16 bytes is one
    128-bit instruction."""
    aligned = cute.make_ptr(dtype, pointer.toint(), space, assumed_align=16)
    return cute.make_tensor(aligned, cute.make_layout(size))


def tcgen05_mma_f8f6f4(
    d_tmem: Int32, a_tmem: Int32, b_desc: Int64, idesc: int, accumulate: Int32
) -> None:
    """D = A @ B, or D += A @ B when `accumulate` is not zero.

    D and A are tensor-memory addresses. B is in shared memory; `b_desc` is its descriptor
    (`tcgen05.make_umma_smem_desc`) as an integer. `idesc` gives the operand formats and the
    matrix sizes. The calling thread issues the multiply.
    """
    cute.arch.inline_ptx(
        "{\n"
        "  .reg .pred acc;\n"
        "  .reg .b32 id;\n"
        f"  mov.b32 id, {idesc};\n"
        # The multiply adds to D when `acc` is set and overwrites D when it is not.
        "  setp.ne.b32 acc, {$r3}, 0;\n"
        # One CTA, 8/6/4-bit float operands; A is not kept for a following multiply.
        "  tcgen05.mma.cta_group::1.kind::f8f6f4.collector::a::discard"
        " [{$r0}], [{$r1}], {$r2}, id, acc;\n"
        "}",
        read_only_args=[d_tmem, a_tmem, b_desc, accumulate],
    )
