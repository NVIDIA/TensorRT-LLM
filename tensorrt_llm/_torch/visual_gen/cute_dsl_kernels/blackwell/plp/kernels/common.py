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


def _pv_sw32_with_sums(
    o_addr: Int32, p_addr: Int32, descriptor_low: Int32, accumulate: Int32, idesc: int
) -> None:
    """Build the descriptor for a 32-key panel of a K-major SW32 value tile."""
    high = (256 >> 4) | (1 << 14) | (6 << 29)
    cute.arch.inline_ptx(
        "{\n"
        "  .reg .pred acc;\n"
        "  .reg .b32 hi, id;\n"
        "  .reg .b64 desc;\n"
        f"  mov.b32 hi, {high};\n"
        "  mov.b64 desc, {{$r2}, hi};\n"
        f"  mov.b32 id, {idesc};\n"
        "  setp.ne.b32 acc, {$r3}, 0;\n"
        "  tcgen05.mma.cta_group::1.kind::f8f6f4.collector::a::discard"
        " [{$r0}], [{$r1}], desc, id, acc;\n"
        "}",
        read_only_args=[o_addr, p_addr, descriptor_low, accumulate],
    )


@cute.jit
def _partial_row(partials, offset):
    return partials.iterator + cute.assume(offset, divby=8)


@cute.jit
def _read_partial_stats(partials, offset):
    pointer = _partial_row(partials, offset) + 128
    stats = cute.make_tensor(cute.recast_ptr(pointer, dtype=Float32), cute.make_layout(4))
    values = cute.make_rmem_tensor(4, Float32)
    values.store(stats.load())
    return values[0], values[1], values[2]
