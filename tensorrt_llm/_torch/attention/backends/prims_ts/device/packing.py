# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Modified by TensorRT-LLM (see 3rdparty/vendor_patches/flashinfer-prims-ts.patch).
# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Register packing and descriptor helpers shared by the PrimTS kernels."""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64
from cutlass.base_dsl.arch import Arch
from cutlass.cutlass_dsl import BaseDSL
from flashinfer.cute_dsl.availability import is_rubin_cute_dsl_available

# Probed once at import: the NVFP4 converter selection is traced inside task
# bodies, where CuTe DSL 4.9 rejects calls to memoized functions.
RUBIN_CUTE_DSL_AVAILABLE = is_rubin_cute_dsl_available()


@cute.jit
def cvt_e2m1_word_to_e4m3_words(
    packed_word: Int32, sf_byte: Int32
) -> tuple[Int32, Int32]:
    """Scale eight dense-packed E2M1 values and return two E4M3 words."""
    sf_pair = (sf_byte & Int32(0xFF)) * Int32(0x101)
    return cute.arch.inline_ptx(
        """
        {
            .reg .b16 sf;
            .reg .b32 sfFp16x2;
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 h0, h1, h2, h3;
            .reg .b16 e0, e1, e2, e3;
            mov.b32 {sf, _}, {$r1};
            cvt.rn.f16x2.e4m3x2 sfFp16x2, sf;
            mov.b32 {b0, b1, b2, b3}, {$r0};
            cvt.rn.f16x2.e2m1x2 h0, b0;
            cvt.rn.f16x2.e2m1x2 h1, b1;
            cvt.rn.f16x2.e2m1x2 h2, b2;
            cvt.rn.f16x2.e2m1x2 h3, b3;
            mul.rn.f16x2 h0, h0, sfFp16x2;
            mul.rn.f16x2 h1, h1, sfFp16x2;
            mul.rn.f16x2 h2, h2, sfFp16x2;
            mul.rn.f16x2 h3, h3, sfFp16x2;
            cvt.rn.satfinite.e4m3x2.f16x2 e0, h0;
            cvt.rn.satfinite.e4m3x2.f16x2 e1, h1;
            cvt.rn.satfinite.e4m3x2.f16x2 e2, h2;
            cvt.rn.satfinite.e4m3x2.f16x2 e3, h3;
            mov.b32 {$w0}, {e0, e1};
            mov.b32 {$w1}, {e2, e3};
        }
        """,
        write_only_types=[Int32, Int32],
        read_only_args=[packed_word, sf_pair],
    )


@cute.jit
def freeze_smem_descriptor(desc):
    """Copy an SMEM descriptor through a register to prevent rematerialization."""
    return cute.arch.inline_ptx(
        "mov.b64 {$w0}, {$r0};",
        write_only_types=[Int64],
        read_only_args=[desc],
    )


def has_packed_e4m3_e2m1_mul() -> bool:
    """Whether the compile target has the packed E4M3 x E2M1 multiply.

    PTX 9.4 (CUDA 13.4) adds it for SM100 and SM103; ptxas rejects it for
    SM107, which takes the f16x2 path instead.
    """
    if not cutlass.target_version(min_version="13.4"):
        return False
    if not RUBIN_CUTE_DSL_AVAILABLE:
        return True
    arch = BaseDSL._get_dsl().get_arch_enum()
    return not (Arch.sm_107 <= arch <= Arch.sm_107f)


def has_direct_bf16_fp4_fp8_cvt() -> bool:
    """Whether PTX converts E2M1x2 and E4M3x2 directly to BF16x2 (CUDA 13.2+)."""
    return cutlass.target_version(min_version="13.2")


@cute.jit
def byte_permute(a: Int32, b: Int32, selector: cutlass.Constexpr[int]) -> Int32:
    """Pick four bytes of the pair (``a`` = bytes 0-3, ``b`` = bytes 4-7).

    Nibble i of ``selector`` (least significant first) names the source byte
    of result byte i, as in PTX ``prmt.b32``. For example ``0x5140`` packs
    a0, b0, a1, b1: it interleaves the even/odd E4M3 products of two words.
    """
    return cute.arch.inline_ptx(
        f"prmt.b32 {{$w0}}, {{$r0}}, {{$r1}}, {selector:#x};",
        write_only_types=[Int32],
        read_only_args=[a, b],
    )


@cute.jit
def e4m3x2_to_bf16x2(packed_pair: Int32) -> Int32:
    """Convert the low two E4M3 bytes of a word to BF16x2 exactly."""
    if cutlass.const_expr(has_direct_bf16_fp4_fp8_cvt()):
        return cute.arch.inline_ptx(
            "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, {$r0}; "
            "cvt.rn.bf16x2.e4m3x2 {$w0}, lo; }",
            write_only_types=[Int32],
            read_only_args=[packed_pair],
        )
    return cute.arch.inline_ptx(
        "{ .reg .b16 lo, hi, h0, h1, b0, b1; .reg .b32 half2; "
        "mov.b32 {lo, hi}, {$r0}; cvt.rn.f16x2.e4m3x2 half2, lo; "
        "mov.b32 {h0, h1}, half2; cvt.rn.bf16.f16 b0, h0; cvt.rn.bf16.f16 b1, h1; "
        "mov.b32 {$w0}, {b0, b1}; }",
        write_only_types=[Int32],
        read_only_args=[packed_pair],
    )


@cute.jit
def mul_e2m1x4_e4m3x4(packed_fp4: Int32, packed_sf: Int32) -> Int32:
    """Apply four E4M3 scale factors to four unpacked E2M1 values.

    Each FP4 value occupies the low nibble of one byte in the 32-bit input;
    byte i scales by byte i of ``packed_sf`` and the products round to E4M3.
    Both paths ignore the high nibble of every input byte: the packed
    ``e2m1p4`` operand defines it as padding (checked exhaustively on SM103
    for all byte and scale values), and the f16x2 fallback masks it off.
    Callers may therefore pass packed payload bytes, or the same word shifted
    right by four, without masking.
    """
    if cutlass.const_expr(has_packed_e4m3_e2m1_mul()):
        return cute.arch.inline_ptx(
            "mul.e4m3x4.e2m1p4x4.e4m3x4.satfinite {$w0}, {$r0}, {$r1};",
            write_only_types=[Int32],
            read_only_args=[packed_fp4, packed_sf],
        )
    else:
        # Keep each byte's low nibble, then OR with a four-bit shift to pack
        # adjacent values into bytes 0 and 2 without scalar extraction.
        return cute.arch.inline_ptx(
            """
            {
                .reg .b8 fp4_01, fp4_23, unused0, unused1;
                .reg .b16 sf_01, sf_23, e4m3_01, e4m3_23;
                .reg .b32 lo, tmp, h_01, h_23, sf_h_01, sf_h_23;
                and.b32 lo, {$r0}, 0x0F0F0F0F;
                shr.u32 tmp, lo, 4;
                or.b32 tmp, tmp, lo;
                mov.b32 {fp4_01, unused0, fp4_23, unused1}, tmp;
                mov.b32 {sf_01, sf_23}, {$r1};
                cvt.rn.f16x2.e2m1x2 h_01, fp4_01;
                cvt.rn.f16x2.e2m1x2 h_23, fp4_23;
                cvt.rn.f16x2.e4m3x2 sf_h_01, sf_01;
                cvt.rn.f16x2.e4m3x2 sf_h_23, sf_23;
                mul.rn.f16x2 h_01, h_01, sf_h_01;
                mul.rn.f16x2 h_23, h_23, sf_h_23;
                cvt.rn.satfinite.e4m3x2.f16x2 e4m3_01, h_01;
                cvt.rn.satfinite.e4m3x2.f16x2 e4m3_23, h_23;
                mov.b32 {$w0}, {e4m3_01, e4m3_23};
            }
            """,
            write_only_types=[Int32],
            read_only_args=[packed_fp4, packed_sf],
        )


@cute.jit
def scale_e2m1x8_to_e4m3x8(packed_fp4: Int32, packed_sf: Int32):
    """Scale eight dense-packed E2M1 values; return two E4M3 words in order.

    ``packed_fp4`` holds values 0-7 in nibble order (byte k: value 2k low,
    2k+1 high); every byte of ``packed_sf`` is the block's E4M3 scale. With the
    packed multiply, the dense ``e2m1x4`` operand takes four consecutive
    nibbles per 16-bit half, so each half is one multiply and the products are
    already in order. Otherwise the padded form scales even and odd nibbles
    separately and two byte permutes interleave them back.
    """
    if cutlass.const_expr(has_packed_e4m3_e2m1_mul()):
        return cute.arch.inline_ptx(
            "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, {$r0}; "
            "mul.rn.e4m3x4.e2m1x4.e4m3x4.satfinite {$w0}, lo, {$r1}; "
            "mul.rn.e4m3x4.e2m1x4.e4m3x4.satfinite {$w1}, hi, {$r1}; }",
            write_only_types=[Int32, Int32],
            read_only_args=[packed_fp4, packed_sf],
        )
    even = mul_e2m1x4_e4m3x4(packed_fp4, packed_sf)
    odd = mul_e2m1x4_e4m3x4(packed_fp4 >> Int32(4), packed_sf)
    return byte_permute(even, odd, 0x5140), byte_permute(even, odd, 0x7362)


@cute.jit
def pack_float2_to_bf16(v0: Float32, v1: Float32) -> Int32:
    """Pack two FP32 values into one BF16x2 register."""
    return (
        cutlass.Vector.from_elements((v0, v1), Float32).to(BFloat16).bitcast(Int32)[0]
    )


@cute.jit
def pack_float2_to_fp16(v0: Float32, v1: Float32) -> Int32:
    """Pack two FP32 values into one FP16x2 register."""
    return cutlass.Vector.from_elements((v0, v1), Float32).to(Float16).bitcast(Int32)[0]


@cute.jit
def pack_float4_to_fp8_e4m3(
    v0: Float32, v1: Float32, v2: Float32, v3: Float32
) -> Int32:
    """Pack four FP32 values into one FP8 E4M3x4 register.

    Two b16 conversions are joined by mov.b32, which ptxas emits as F2FP pairs
    with no PRMT.
    """
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .b16 lo;\n"
        "  .reg .b16 hi;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0};\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2};\n"
        "  mov.b32 {$w0}, {lo, hi};\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[v0, v1, v2, v3],
    )
