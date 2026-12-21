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

# Rows and columns of a tile.
TILE = 128
# BF16 elements of a partial row of the last wave of work tiles: 128 values, then the FP32
# denominator, softmax reference and scale of the reference.
PARTIAL_ROW_PITCH = 136
# Rows a query head has in a packed query tail.
PACKED_QUERY_ROWS_PER_HEAD = 32


def select_ternary_pipeline(cond, if_pipe, else_pipe):
    """`if_pipe` when `cond` is true, `else_pipe` when it is not, selected at run time.

    The two pipelines must be of the same kind and have the same agents. The result is a handle
    to the barriers of the selected pipeline. The function copies the pipeline object, because
    the constructor of a pipeline initializes its barriers, and these barriers are initialized
    already.
    """

    def select_barriers(if_barriers, else_barriers):
        if_pointer = if_barriers.barrier_storage
        address = select_ternary(
            cond, if_pointer.toint(), else_barriers.barrier_storage.toint(), Int32
        )
        pointer = cute.make_ptr(
            if_pointer.dtype, address, if_pointer.memspace, assumed_align=if_pointer.alignment
        )
        return if_barriers.__new_from_mlir_values__([pointer])

    return replace(
        if_pipe,
        sync_object_full=select_barriers(if_pipe.sync_object_full, else_pipe.sync_object_full),
        sync_object_empty=select_barriers(if_pipe.sync_object_empty, else_pipe.sync_object_empty),
    )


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
