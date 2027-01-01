# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exponent-offset codes of NVFP4 weight scale factors: per-16 E4M3 scales equal in pairs and powers of two within 15
octaves pack exactly into one 4-bit offset (2^(n - 6)) per 32 weights, with the base exponent in alpha."""

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, T, dsl_user_op

CTA_ROWS = 128
K_TILE = 256
CHUNK_BYTES = CTA_ROWS * 4
# A tile's E4M3 scale-factor stage; its chunk lands in the tail and expands in place.
SF_STAGE_BYTES = CTA_ROWS * K_TILE // 16
CHUNK_OFFSET = SF_STAGE_BYTES - CHUNK_BYTES
# E4M3 byte of 2^(n - 6): offsets 0..14 are the normal bytes 0x08..0x78.
SF_BYTE_BASE = 0x08
MAX_EXPONENT_OFFSET = 14


def _asm(result_type, operands, text, constraints, loc, ip):
    return llvm.inline_asm(
        result_type,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_shared_u32(address: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int32(address).ir_value(loc=loc, ip=ip)],
            "ld.shared.b32 $0, [$1];",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def expand_scale_row(code_word: Int32, sf_address: Int32, *, loc=None, ip=None) -> None:
    """Write one row's 16 E4M3 scales (each nibble twice) as four 32-bit words, one per 128x4 atom 512 bytes apart."""
    lines = [
        "{",
        ".reg .b32 lo4, hi4, pair, scales;",
        "and.b32 lo4, $0, 0x0F0F0F0F;",
        "shr.b32 hi4, $0, 4;",
        "and.b32 hi4, hi4, 0x0F0F0F0F;",
    ]
    for atom in range(4):
        # Nibbles 2*atom (byte atom of lo4) and 2*atom + 1 (byte atom of hi4), each for its two scales.
        selector = atom | (atom << 4) | ((4 + atom) << 8) | ((4 + atom) << 12)
        lines.append(f"prmt.b32 pair, lo4, hi4, {selector};")
        lines.append(f"mad.lo.u32 scales, pair, 8, {SF_BYTE_BASE * 0x01010101};")
        lines.append(f"st.shared.b32 [$1+{512 * atom}], scales;")
    lines.append("}")
    _asm(
        None,
        [Int32(code_word).ir_value(loc=loc, ip=ip), Int32(sf_address).ir_value(loc=loc, ip=ip)],
        "\n".join(lines),
        "r,r",
        loc,
        ip,
    )
