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
import cutlass.pipeline as pipeline
from cutlass.cute.typing import Float32, Int32, Int64

# Rows and columns of a tile.
TILE = 128
# BF16 elements of a partial row of the last wave of work tiles: 128 values, then the FP32
# denominator, softmax reference and scale of the reference.
PARTIAL_ROW_PITCH = 136
# Rows a query head has in a packed query tail.
PACKED_QUERY_ROWS_PER_HEAD = 32


def make_thread_cooperative_group(size: int):
    return pipeline.CooperativeGroup(pipeline.Agent.Thread, size)


def offset_pipeline(pipe, offset):
    full = pipe.sync_object_full
    empty = pipe.sync_object_empty
    return replace(
        pipe,
        sync_object_full=full.__new_from_mlir_values__([full.barrier_storage + offset]),
        sync_object_empty=empty.__new_from_mlir_values__([empty.barrier_storage + offset]),
    )


def subgroup_sync(barrier):
    cute.arch.inline_ptx(f"barrier.cta.sync {barrier.barrier_id}, {barrier.num_threads};")


def _tmem_acquire():
    cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;")


def _tmem_release():
    cute.arch.inline_ptx("tcgen05.fence::before_thread_sync;")


@cute.jit
def _copy_packed_kv(dst, src, size: int, barrier):
    """Start the bulk copy of `size` bytes at `src` in global memory to `dst` in shared memory;
    `barrier` counts the bytes."""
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


def _select_f32(cond, if_value, else_value) -> Float32:
    if isinstance(cond, bool):
        return Float32(if_value if cond else else_value)
    return Float32(cutlass.select_(cond, Float32(if_value), Float32(else_value)))


def _select_i32(cond, if_value, else_value) -> Int32:
    if isinstance(cond, bool):
        return Int32(if_value if cond else else_value)
    return Int32(cutlass.select_(cond, Int32(if_value), Int32(else_value)))


def _tile_max_f32x3(values) -> Float32:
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


def _pack_fp8_linear_codes(low, high) -> Int32:
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .s32 a, b, c, d;\n"
        "  .reg .b32 tail;\n"
        "  cvt.rni.s32.f32 a, {$r0}; cvt.rni.s32.f32 b, {$r1};\n"
        "  cvt.rni.s32.f32 c, {$r2}; cvt.rni.s32.f32 d, {$r3};\n"
        "  cvt.pack.sat.u8.s32.b32 tail, d, c, 0;\n"
        "  cvt.pack.sat.u8.s32.b32 {$w0}, b, a, tail;\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[*low, *high],
    )


def _smem_vector(pointer, size: int) -> cute.Tensor:
    """`size` BF16 elements at a shared-memory address that is a multiple of 16 bytes."""
    aligned = cute.make_ptr(
        cutlass.BFloat16, pointer.toint(), cute.AddressSpace.smem, assumed_align=16
    )
    return cute.make_tensor(aligned, cute.make_layout(size))


def _vector_view(pointer, dtype, size: int) -> cute.Tensor:
    """`size` elements at a global-memory address that is a multiple of 16 bytes, typed so
    that they are loaded and stored 128 bits at a time."""
    aligned = cute.make_ptr(dtype, pointer.toint(), cute.AddressSpace.gmem, assumed_align=16)
    return cute.make_tensor(aligned, cute.make_layout(size))


def tcgen05_mma_f8f6f4_swB32(
    d_tmem: Int32, a_tmem: Int32, b_desc_lo: Int32, idesc: int, accumulate: Int32
) -> None:
    """D = A @ B, or D += A @ B when `accumulate` is not zero.

    D and A are tensor-memory addresses. B is in shared memory in the 32-byte swizzle layout
    with a stride byte offset of 256 bytes; `b_desc_lo` is the low word of its descriptor.
    `idesc` gives the operand formats and the matrix sizes. The calling thread issues the
    multiply.
    """
    # High word of the descriptor of B: stride byte offset / 16, descriptor version 1,
    # 32-byte swizzle.
    b_desc_hi = (256 >> 4) | (1 << 14) | (6 << 29)
    cute.arch.inline_ptx(
        "{\n"
        "  .reg .pred acc;\n"
        "  .reg .b32 hi, id;\n"
        "  .reg .b64 desc;\n"
        # The 64-bit descriptor of B from its two words.
        f"  mov.b32 hi, {b_desc_hi};\n"
        "  mov.b64 desc, {{$r2}, hi};\n"
        f"  mov.b32 id, {idesc};\n"
        # The multiply adds to D when `acc` is set and overwrites D when it is not.
        "  setp.ne.b32 acc, {$r3}, 0;\n"
        # One CTA, 8/6/4-bit float operands; A is not kept for a following multiply.
        "  tcgen05.mma.cta_group::1.kind::f8f6f4.collector::a::discard"
        " [{$r0}], [{$r1}], desc, id, acc;\n"
        "}",
        read_only_args=[d_tmem, a_tmem, b_desc_lo, accumulate],
    )
