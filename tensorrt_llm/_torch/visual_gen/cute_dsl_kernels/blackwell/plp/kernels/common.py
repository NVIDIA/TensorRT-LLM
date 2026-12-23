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

from ..constants import FP32_EXPONENT_BIAS, FP32_EXPONENT_MASK, FP32_MANTISSA_BITS

# Leading modes of a tensor that are one tile for a TMA copy: a tile in the shape that the tensor
# cores take, and a box of rows and columns.
MMA_TILE_MODES = 3
BOX_MODES = 2

# The tensor cores address a shared-memory operand in core matrices of 8 rows by 16 bytes.
CORE_MATRIX_ROWS = 8
CORE_MATRIX_BYTES = 16
CORE_MATRIX_BYTES_LOG2 = CORE_MATRIX_BYTES.bit_length() - 1

# The shared-memory descriptor of a tensor-core operand has 64 bits. The unit of its address
# and offset fields is `CORE_MATRIX_BYTES`. The low word has the start address in bits 0 to 13
# and the leading-dimension byte offset in bits 16 to 29. The functions below give the
# descriptor that `tcgen05.make_umma_smem_desc` gives for a K-major swizzled operand.
SMEM_DESC_ADDRESS_MASK = (1 << 14) - 1
SMEM_DESC_LEADING_OFFSET_SHIFT = 16


def smem_descriptor_units(num_bytes: int) -> int:
    """A number of bytes in the unit of the address and offset fields of a shared-memory
    descriptor."""
    if num_bytes % CORE_MATRIX_BYTES:
        raise ValueError(f"{num_bytes} bytes is not a multiple of {CORE_MATRIX_BYTES}")
    return num_bytes >> CORE_MATRIX_BYTES_LOG2


# The next core matrix of a row starts `CORE_MATRIX_BYTES` after the current one.
SMEM_DESC_LEADING_OFFSET = (
    smem_descriptor_units(CORE_MATRIX_BYTES) << SMEM_DESC_LEADING_OFFSET_SHIFT
)
# Codes of the swizzle layouts in the high word, by the swizzle width in bytes.
_SMEM_DESC_SWIZZLE_CODE = {128: 2, 32: 6}


def smem_descriptor_high(swizzle_bytes: int) -> int:
    """High word of the shared-memory descriptor of a K-major tensor-core operand.

    `swizzle_bytes` is the width of the swizzle layout, 128 or 32. A row of the operand has
    this number of bytes. The stride-dimension byte offset is the distance to the core matrix
    below: `CORE_MATRIX_ROWS` rows. The descriptor version is 1.
    """
    stride_bytes = CORE_MATRIX_ROWS * swizzle_bytes
    return (
        smem_descriptor_units(stride_bytes)
        | (1 << 14)
        | (_SMEM_DESC_SWIZZLE_CODE[swizzle_bytes] << 29)
    )


def smem_descriptor_low_ptx(register: str, address: str) -> str:
    """PTX lines that write the low word of a shared-memory descriptor to `register`.

    `address` is the PTX operand that has the shared-memory address of the operand. The last
    line has no line break.
    """
    return (
        f"  shr.u32 {register}, {address}, {CORE_MATRIX_BYTES_LOG2};\n"
        f"  and.b32 {register}, {register}, {SMEM_DESC_ADDRESS_MASK};\n"
        f"  or.b32 {register}, {register}, {SMEM_DESC_LEADING_OFFSET};"
    )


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


def subgroup_sync(barrier):
    cute.arch.inline_ptx(f"barrier.cta.sync {barrier.barrier_id}, {barrier.num_threads};")


def tcgen05_fence_after_thread_sync():
    """Order the tensor-core operations that follow after a synchronization with other threads.
    Call it after the barrier or the wait, before the thread uses tensor memory."""
    cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;")


def tcgen05_fence_before_thread_sync():
    """Order the tensor-core operations of the thread before a synchronization with other
    threads. Call it after the thread used tensor memory, before it signals other threads."""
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
    lowest exponent bit has that place value: 4 for E5M2, 8 for E4M3. Thus a code that is a linear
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


# Codes of the formats in the instruction descriptor of a `tcgen05.mma.kind::f8f6f4` product.
_MMA_OUTPUT_FORMAT_CODE = {cutlass.Float16: 0, cutlass.Float32: 1}
_MMA_INPUT_FORMAT_CODE = {
    cutlass.Float8E4M3FN: 0,
    cutlass.Float8E5M2: 1,
    cutlass.Float6E2M3FN: 3,
}
# The unit of the two size fields of the instruction descriptor.
_MMA_COLUMNS_UNIT = 8
_MMA_ROWS_UNIT = 16


def mma_instruction_descriptor(*, output, a_format, b_format, rows: int, columns: int) -> int:
    """Instruction descriptor of a `tcgen05.mma.kind::f8f6f4` product D = A @ B.

    `output` is the data type of D: `cutlass.Float16` or `cutlass.Float32`. `a_format` and
    `b_format` are the data types of A and B: `cutlass.Float8E4M3FN`, `cutlass.Float8E5M2` or
    `cutlass.Float6E2M3FN`. D has `rows` rows and `columns` columns. A and B are K-major.
    """
    if rows % _MMA_ROWS_UNIT or columns % _MMA_COLUMNS_UNIT:
        raise ValueError(f"The tensor cores do not have a {rows} x {columns} product")
    return (
        (_MMA_OUTPUT_FORMAT_CODE[output] << 4)
        | (_MMA_INPUT_FORMAT_CODE[a_format] << 7)
        | (_MMA_INPUT_FORMAT_CODE[b_format] << 10)
        | ((columns // _MMA_COLUMNS_UNIT) << 17)
        | ((rows // _MMA_ROWS_UNIT) << 24)
    )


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


def _pairs(values):
    """Consecutive values as pairs, the operands of the packed FP32 instructions."""
    return [(values[i], values[i + 1]) for i in range(0, len(values), 2)]


def _flat(pairs):
    return [pair[lane] for pair in pairs for lane in range(2)]


def _times(values, factor: Float32):
    """Every value times `factor`."""
    return _flat([cute.arch.mul_packed_f32x2(pair, (factor, factor)) for pair in _pairs(values)])


def _cvt_rn_f32_to_e4m3(x: Float32) -> Int32:
    """Convert an FP32 value to E4M3 with the `cvt.rn.satfinite` instruction.

    `x` is the value. The result is an Int32 whose lowest byte is the bit pattern of the E4M3
    value. The other bytes are zero. The conversion rounds to the nearest E4M3 value, ties to
    even. A magnitude above the largest E4M3 value gives the largest E4M3 value with the sign
    of `x`.
    """
    packed = cute.arch.inline_ptx(
        "{\n"
        "  .reg .b16 a;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 a, {$r0}, {$r0};\n"
        "  cvt.u32.u16 {$w0}, a;\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[x],
    )
    return packed & 0xFF


def _cvt_rn_f32x2_to_e4m3x2(low: Float32, high: Float32) -> Int32:
    """Convert two FP32 values to E4M3 with the `cvt.rn.satfinite` instruction.

    The result is an Int32 that holds the bit patterns of the two E4M3 values, `low` in the
    lowest byte and `high` in the second byte. The other bytes are zero. The conversion rounds
    and saturates as `_cvt_rn_f32_to_e4m3` does.
    """
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b16 packed;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 packed, {$r1}, {$r0};\n"
        "  cvt.u32.u16 {$w0}, packed;\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[low, high],
    )


def _cvt_rn_f32x4_to_e4m3x4(v0: Float32, v1: Float32, v2: Float32, v3: Float32) -> Int32:
    """Convert four FP32 values to E4M3 with the `cvt.rn.satfinite` instruction.

    The result is an Int32 that holds the bit patterns of the four E4M3 values, `v0` in the
    lowest byte and `v3` in the highest byte. The conversion rounds to the nearest E4M3 value,
    ties to even. A magnitude above the largest E4M3 value gives the largest E4M3 value with
    the sign of the input.
    """
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b16 lo, hi;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0};\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2};\n"
        "  mov.b32 {$w0}, {lo, hi};\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[v0, v1, v2, v3],
    )


def _pow2_of_biased(biased_exponent: Int32) -> Float32:
    """The FP32 power of two whose exponent field is `biased_exponent`, 1 to 254: the value
    2^(`biased_exponent` - FP32_EXPONENT_BIAS)."""
    return Int32(biased_exponent << FP32_MANTISSA_BITS).bitcast(Float32)


def _pow2(exponent: Int32) -> Float32:
    """2^`exponent` as FP32, made from its bit pattern. `exponent` must be in the range of the
    normal FP32 values, -126 to 127."""
    return _pow2_of_biased(FP32_EXPONENT_BIAS + exponent)


def _fp32_exponent(x: Float32) -> Int32:
    """The exponent of the FP32 value `x`, read from its bit pattern: floor(log2(|x|)) for a
    normal `x`."""
    return ((x.bitcast(Int32) >> FP32_MANTISSA_BITS) & FP32_EXPONENT_MASK) - FP32_EXPONENT_BIAS
