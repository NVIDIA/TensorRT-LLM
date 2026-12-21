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

"""K/V transform intrinsics of the decode kernel.

Decode-specific NVFP4 fragment conversions, byte permutations, and shared-memory
accesses for the transformed-K/V resources.
"""

import cutlass.cute as cute
import cutlass
from cutlass import Int32
from .....device.packing import (
    byte_permute,
    has_direct_bf16_fp4_fp8_cvt,
    mul_e2m1x4_e4m3x4,
)
from .common import Constexpr


@cute.jit
def broadcast_byte(word: Int32, byte_idx: Int32) -> Int32:
    """Replicate byte ``byte_idx`` (runtime, 0..3) of ``word`` into all bytes."""
    return cute.arch.inline_ptx(
        "prmt.b32 {$w0}, {$r0}, {$r0}, {$r1};",
        write_only_types=[Int32],
        read_only_args=[word, byte_idx * Int32(0x1111)],
    )


@cute.jit
def broadcast_byte_const(word: Int32, byte_idx: Constexpr[int]) -> Int32:
    """``broadcast_byte`` with a compile-time byte, as an immediate selector."""
    imm = ("0x0000", "0x1111", "0x2222", "0x3333")[byte_idx]
    return cute.arch.inline_ptx(
        f"prmt.b32 {{$w0}}, {{$r0}}, {{$r0}}, {imm};",
        write_only_types=[Int32],
        read_only_args=[word],
    )


@cute.jit
def byte_permute_runtime(a: Int32, b: Int32, selector: Int32) -> Int32:
    """``byte_permute`` with a runtime ``selector``."""
    return cute.arch.inline_ptx(
        "prmt.b32 {$w0}, {$r0}, {$r1}, {$r2};",
        write_only_types=[Int32],
        read_only_args=[a, b, selector],
    )


@cute.jit
def ld_shared_b32(addr: Int32) -> Int32:
    """Load one 32-bit word from a 4-byte-aligned shared address."""
    return cute.arch.inline_ptx(
        "ld.shared.b32 {$w0}, [{$r0}];",
        write_only_types=[Int32],
        read_only_args=[addr],
    )


@cute.jit
def ld_shared_v2_b32(addr: Int32):
    """Load two 32-bit words from an 8-byte-aligned shared address."""
    return cute.arch.inline_ptx(
        "ld.shared.v2.b32 {{$w0}, {$w1}}, [{$r0}];",
        write_only_types=[Int32, Int32],
        read_only_args=[addr],
    )


# The shared-memory helpers below take 32-bit shared-window byte addresses.
# Transform loops compute per-token row addresses arithmetically (fragment
# slots, token rows, swizzled segments), so raw vector loads and stores avoid
# building a CuTe tensor view per row inside the rolled loops.


@cute.jit
def ld_shared_v4_b32(addr: Int32):
    """Load four 32-bit words from a 16-byte-aligned shared address."""
    return cute.arch.inline_ptx(
        "ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[addr],
    )


@cute.jit
def ldsm_m16n16_trans_b8(addr: Int32):
    """Transposing 16x16-byte LDSM: thread t gets byte columns t/4 and t/4+8
    for rows 4*(t%4) .. 4*(t%4)+3 (rows are supplied by threads 0..15)."""
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8 {{$w0}, {$w1}}, [{$r0}];",
        write_only_types=[Int32, Int32],
        read_only_args=[addr],
    )


@cute.jit
def mul_e2m1x4_e4m3x4_bx(
    packed_fp4: Int32, packed_sf: Int32, sf_byte_idx: Constexpr[int]
) -> Int32:
    """Apply one selected E4M3 scale byte to four unpacked E2M1 values."""
    return mul_e2m1x4_e4m3x4(packed_fp4, broadcast_byte_const(packed_sf, sf_byte_idx))


@cute.jit
def scale_e2m1_token_quad_to_bf16x2x4(word: Int32, sf01: Int32, sf23: Int32):
    """Scale a byte column of four tokens into token-pair BF16x2 words.

    Byte i of ``word`` is token i, holding head-dim rows d (low nibble) and
    d+1 (high nibble). Returns (row d: tokens 0/1, row d: tokens 2/3,
    row d+1: tokens 0/1, row d+1: tokens 2/3); ``sf01``/``sf23`` are the
    per-token BF16 scale pairs. Two byte-selects pair the tokens' nibbles of
    each row so one conversion yields a token pair; products are exact.
    """
    return cute.arch.inline_ptx(
        """{
            .reg .b32 s4, s8, lo, hi;
            .reg .b8 l0, l1, l2, l3, h0, h1, h2, h3;
            shr.u32 s4, {$r0}, 4;
            shr.u32 s8, {$r0}, 8;
            lop3.b32 lo, {$r0}, s4, 0x0F0F0F0F, 0xE4;
            lop3.b32 hi, s4, s8, 0x0F0F0F0F, 0xE4;
            mov.b32 {l0, l1, l2, l3}, lo;
            mov.b32 {h0, h1, h2, h3}, hi;
            cvt.rn.bf16x2.e2m1x2 {$w0}, l0;
            cvt.rn.bf16x2.e2m1x2 {$w1}, l2;
            cvt.rn.bf16x2.e2m1x2 {$w2}, h0;
            cvt.rn.bf16x2.e2m1x2 {$w3}, h2;
            mul.rn.bf16x2 {$w0}, {$w0}, {$r1};
            mul.rn.bf16x2 {$w1}, {$w1}, {$r2};
            mul.rn.bf16x2 {$w2}, {$w2}, {$r1};
            mul.rn.bf16x2 {$w3}, {$w3}, {$r2};
        }""",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[word, sf01, sf23],
    )


@cute.jit
def scale_e2m1x4_unpacked_to_bf16x2x2(
    unpacked_fp4: Int32, sf_lo: Int32, sf_hi: Int32
) -> tuple[Int32, Int32]:
    """Scale four unpacked E2M1 values into two exact BF16x2 words.

    ``unpacked_fp4`` holds one E2M1 value in the low nibble of each byte (the
    ``B4X16_P64`` LDSM output). Values 0/1 use ``sf_lo`` and values 2/3 use
    ``sf_hi``. Every E2M1 x E4M3 product has at most five significant bits,
    so the BF16 multiply is exact; nothing is rounded through E4M3.
    """
    if cutlass.const_expr(has_direct_bf16_fp4_fp8_cvt()):
        return cute.arch.inline_ptx(
            """{
                .reg .b32 x, y;
                .reg .b8 b0, b1, b2, b3;
                and.b32 x, {$r0}, 0x0F0F0F0F;
                shr.u32 y, x, 4;
                or.b32 x, x, y;
                mov.b32 {b0, b1, b2, b3}, x;
                cvt.rn.bf16x2.e2m1x2 {$w0}, b0;
                cvt.rn.bf16x2.e2m1x2 {$w1}, b2;
                mul.rn.bf16x2 {$w0}, {$w0}, {$r1};
                mul.rn.bf16x2 {$w1}, {$w1}, {$r2};
            }""",
            write_only_types=[Int32, Int32],
            read_only_args=[unpacked_fp4, sf_lo, sf_hi],
        )
    return cute.arch.inline_ptx(
        """{
            .reg .b32 x, y, h01, h23;
            .reg .b8 b0, b1, b2, b3;
            .reg .b16 a0, a1, a2, a3, c0, c1, c2, c3;
            and.b32 x, {$r0}, 0x0F0F0F0F;
            shr.u32 y, x, 4;
            or.b32 x, x, y;
            mov.b32 {b0, b1, b2, b3}, x;
            cvt.rn.f16x2.e2m1x2 h01, b0;
            cvt.rn.f16x2.e2m1x2 h23, b2;
            mov.b32 {a0, a1}, h01;
            mov.b32 {a2, a3}, h23;
            cvt.rn.bf16.f16 c0, a0;
            cvt.rn.bf16.f16 c1, a1;
            cvt.rn.bf16.f16 c2, a2;
            cvt.rn.bf16.f16 c3, a3;
            mov.b32 {$w0}, {c0, c1};
            mov.b32 {$w1}, {c2, c3};
            mul.rn.bf16x2 {$w0}, {$w0}, {$r1};
            mul.rn.bf16x2 {$w1}, {$w1}, {$r2};
        }""",
        write_only_types=[Int32, Int32],
        read_only_args=[unpacked_fp4, sf_lo, sf_hi],
    )


@cute.jit
def scale_e2m1x8_packed_to_bf16x2x4(packed: Int32, sf_pair: Int32):
    """Scale eight packed E2M1 values (two per byte) into four exact BF16x2."""
    if cutlass.const_expr(has_direct_bf16_fp4_fp8_cvt()):
        return cute.arch.inline_ptx(
            """{
                .reg .b8 b0, b1, b2, b3;
                mov.b32 {b0, b1, b2, b3}, {$r0};
                cvt.rn.bf16x2.e2m1x2 {$w0}, b0;
                cvt.rn.bf16x2.e2m1x2 {$w1}, b1;
                cvt.rn.bf16x2.e2m1x2 {$w2}, b2;
                cvt.rn.bf16x2.e2m1x2 {$w3}, b3;
                mul.rn.bf16x2 {$w0}, {$w0}, {$r1};
                mul.rn.bf16x2 {$w1}, {$w1}, {$r1};
                mul.rn.bf16x2 {$w2}, {$w2}, {$r1};
                mul.rn.bf16x2 {$w3}, {$w3}, {$r1};
            }""",
            write_only_types=[Int32, Int32, Int32, Int32],
            read_only_args=[packed, sf_pair],
        )
    lo = scale_e2m1x4_unpacked_to_bf16x2x2(packed & Int32(0x0F0F0F0F), sf_pair, sf_pair)
    hi = scale_e2m1x4_unpacked_to_bf16x2x2(
        (packed >> Int32(4)) & Int32(0x0F0F0F0F), sf_pair, sf_pair
    )
    # Unpacked order is (b0lo, b1lo), (b2lo, b3lo); restore (lo, hi) per byte.
    return (
        byte_permute(lo[0], hi[0], 0x5410),
        byte_permute(lo[0], hi[0], 0x7632),
        byte_permute(lo[1], hi[1], 0x5410),
        byte_permute(lo[1], hi[1], 0x7632),
    )


@cute.jit
def st_shared_v4_b32(addr: Int32, w0: Int32, w1: Int32, w2: Int32, w3: Int32) -> None:
    """Store four 32-bit words to a 16-byte-aligned shared address."""
    cute.arch.inline_ptx(
        "st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[addr, w0, w1, w2, w3],
    )
