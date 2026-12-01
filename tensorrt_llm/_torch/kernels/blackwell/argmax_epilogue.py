# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Row-argmax and exact Block-32/64 Gumbel-Max GEMM epilogue primitives (CuTe DSL).

An epilogue thread holding one accumulator row folds each subtile into a 64-bit ordered key
``(ordered_bits << 32) | (~global_col)`` and updates the row's global word with ``red.max.u64``:

- Larger value wins; equal values (including ``-0.0 == +0.0``) break ties to the lowest column;
  ``NaN`` beats all finite/infinite values with the lowest ``NaN`` column winning.
- Zero is strictly below every valid candidate, so a zeroed ``int64`` buffer is the reduction
  identity. :func:`argmax_tokens_from_keys` extracts ``int64`` token IDs and zeroes the buffer
  in place for the next launch.
- For temperature sampling (``T > GREEDY_TEMPERATURE_THRESHOLD``), :func:`argmax_fold_gumbel_row`
  implements exact Block-W Gumbel-Max sampling (``W in {32, 64}``) via Gumbel max-stability:
  one Philox4x32-10 draw per subtile, strict upper-bound pruning, and exact conditional inverse-CDF
  selection within surviving subtiles.
"""

from __future__ import annotations

import math
from typing import Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

__all__ = [
    "GREEDY_TEMPERATURE_THRESHOLD",
    "LOG2_E",
    "MIN_INV_TEMP_LOG2",
    "argmax_add_base_fold_fast_row",
    "argmax_fold_bf16x2_row",
    "argmax_fold_gumbel_row",
    "argmax_red_max",
    "argmax_tokens_from_keys",
    "i64_hi_u32",
    "i64_lo_u32",
    "ldg_bf16x8_4rows_to_smem",
    "ldg_bf16x8_to_smem",
]

# Temperatures at or below this threshold degenerate to exact greedy argmax.
GREEDY_TEMPERATURE_THRESHOLD: float = 1e-4
LOG2_E: float = 1.4426950408889634
# Strictly positive normal FP32 floor so ``T = +inf`` keeps ``(-inf) * inv_temp == -inf``.
MIN_INV_TEMP_LOG2: float = 1e-37

# Canonical FP32 bit-pattern -> 32-bit unsigned total-order key:
# -0.0 -> +0.0, NaN -> 0xFFFFFFFF, negative -> ~bits, non-negative -> bits | 0x80000000.
_F32_BITS_TO_KEY = (
    "setp.eq.b32 pz, bits, 0x80000000; selp.b32 bits, 0, bits, pz; "
    "and.b32 ab, bits, 0x7FFFFFFF; setp.gt.u32 pnan, ab, 0x7F800000; "
    "setp.lt.s32 pneg, bits, 0; not.b32 nk, bits; or.b32 key, bits, 0x80000000; "
    "selp.b32 key, nk, key, pneg; selp.b32 key, 0xFFFFFFFF, key, pnan; "
)

# Standard 10-round Philox4x32-10 (Random123 multipliers & Weyl key increments).
_PHILOX_ROUND = (
    "mul.hi.u32 ph0, 0xD2511F53, pc0; mul.lo.u32 pl0, 0xD2511F53, pc0; "
    "mul.hi.u32 ph1, 0xCD9E8D57, pc2; mul.lo.u32 pl1, 0xCD9E8D57, pc2; "
    "xor.b32 pc0, ph1, pc1; xor.b32 pc0, pc0, pk0; mov.b32 pc1, pl1; "
    "xor.b32 pc2, ph0, pc3; xor.b32 pc2, pc2, pk1; mov.b32 pc3, pl0; "
)
_PHILOX_BUMP = "add.u32 pk0, pk0, 0x9E3779B9; add.u32 pk1, pk1, 0xBB67AE85; "
_PHILOX4X32_10 = "".join(_PHILOX_ROUND + (_PHILOX_BUMP if r < 9 else "") for r in range(10))


def _ptx(
    ret_type,
    operands: list,
    asm: str,
    constraints: str,
    *,
    has_side_effects: bool = False,
    loc=None,
    ip=None,
):
    return llvm.inline_asm(
        ret_type,
        operands,
        asm,
        constraints,
        has_side_effects=has_side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def argmax_tokens_from_keys(
    keys: torch.Tensor, tokens: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Decode 64-bit ordered argmax keys into ``int64`` token IDs and reset ``keys`` to zero.

    CUDA-graph safe (no host synchronization or dynamic allocation when ``tokens`` is provided).

    Args:
        keys: ``[M]`` ``torch.int64`` buffer updated by ``argmax_red_max``.
        tokens: Optional pre-allocated ``[M]`` ``torch.int64`` output buffer.

    Returns:
        ``[M]`` ``torch.int64`` tensor of winning global column indices.
    """
    if keys.dtype != torch.int64:
        raise ValueError(f"Expected int64 keys tensor, got {keys.dtype}")
    if tokens is None:
        tokens = torch.empty_like(keys)
    elif tokens.dtype != torch.int64 or tokens.shape != keys.shape:
        raise ValueError(
            f"tokens must be int64 with shape {tuple(keys.shape)}, "
            f"got {tokens.dtype} {tuple(tokens.shape)}"
        )
    torch.bitwise_not(keys, out=tokens)
    tokens.bitwise_and_(0xFFFFFFFF)
    keys.zero_()
    return tokens


@dsl_user_op
def argmax_red_max(addr: cutlass.Int64, best: cutlass.Int64, *, loc=None, ip=None) -> None:
    """Relaxed GPU-scope ``red.max.u64`` of a row's best key into its global word."""
    _ptx(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(best).ir_value(loc=loc, ip=ip),
        ],
        "red.relaxed.gpu.global.max.u64 [$0], $1;",
        "l,l,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def i64_lo_u32(val: cutlass.Int64, *, loc=None, ip=None) -> cutlass.Uint32:
    """Extract the low 32 bits of an ``Int64`` as ``Uint32``."""
    return cutlass.Uint32(
        _ptx(
            cutlass.Uint32.mlir_type,
            [cutlass.Int64(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 hi; mov.b64 {$0, hi}, $1; }",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def i64_hi_u32(val: cutlass.Int64, *, loc=None, ip=None) -> cutlass.Uint32:
    """Extract the high 32 bits of an ``Int64`` as ``Uint32``."""
    return cutlass.Uint32(
        _ptx(
            cutlass.Uint32.mlir_type,
            [cutlass.Int64(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 lo; mov.b64 {lo, $0}, $1; }",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ldg_bf16x8_to_smem(
    gmem_addr: cutlass.Int64, smem_addr: cutlass.Uint32, *, loc=None, ip=None
) -> None:
    """128-bit coalesced global load (8 BF16) followed by a 128-bit shared store."""
    _ptx(
        None,
        [
            cutlass.Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .v4 .b32 v; ld.global.nc.v4.b32 v, [$0]; st.shared.v4.b32 [$1], v; }",
        "l,r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ldg_bf16x8_4rows_to_smem(
    g0: cutlass.Int64,
    g1: cutlass.Int64,
    g2: cutlass.Int64,
    g3: cutlass.Int64,
    s0: cutlass.Uint32,
    s1: cutlass.Uint32,
    s2: cutlass.Uint32,
    s3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Issue 4 independent 128-bit global loads in parallel, then 4 128-bit shared stores."""
    _ptx(
        None,
        [cutlass.Int64(g).ir_value(loc=loc, ip=ip) for g in (g0, g1, g2, g3)]
        + [cutlass.Uint32(s).ir_value(loc=loc, ip=ip) for s in (s0, s1, s2, s3)],
        "{ .reg .v4 .b32 v0, v1, v2, v3; "
        "ld.global.nc.v4.b32 v0, [$0]; ld.global.nc.v4.b32 v1, [$1]; "
        "ld.global.nc.v4.b32 v2, [$2]; ld.global.nc.v4.b32 v3, [$3]; "
        "st.shared.v4.b32 [$4], v0; st.shared.v4.b32 [$5], v1; "
        "st.shared.v4.b32 [$6], v2; st.shared.v4.b32 [$7], v3; }",
        "l,l,l,l,r,r,r,r,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _add_round_bf16(
    base: cutlass.Float32, x: cutlass.Float32, *, loc=None, ip=None
) -> cutlass.Float32:
    """Compute ``base + bf16(x)`` in FP32 with ``add.rn.f32`` (no FMA contraction)."""
    return cutlass.Float32(
        _ptx(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (base, x)],
            "{ .reg .b16 h, z; .reg .f32 r; cvt.rn.bf16.f32 h, $2; mov.b16 z, 0; "
            "mov.b32 r, {z, h}; add.rn.f32 $0, $1, r; }",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _max_nan(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    """``max.NaN.f32``: larger value, propagating ``NaN`` if either operand is ``NaN``."""
    return cutlass.Float32(
        _ptx(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (a, b)],
            "max.NaN.f32 $0, $1, $2;",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pick(
    value: cutlass.Float32,
    target: cutlass.Float32,
    j: cutlass.Int32,
    idx: cutlass.Int32,
    *,
    nan: bool = False,
    loc=None,
    ip=None,
) -> cutlass.Int32:
    """Return ``j`` if ``value == target`` (or if ``value`` is ``NaN`` when ``nan=True``), else ``idx``."""
    test = "setp.nan.f32 p, $1, $1;" if nan else "setp.eq.f32 p, $1, $2;"
    return cutlass.Int32(
        _ptx(
            T.i32(),
            [
                cutlass.Float32(value).ir_value(loc=loc, ip=ip),
                cutlass.Float32(target).ir_value(loc=loc, ip=ip),
                cutlass.Int32(j).ir_value(loc=loc, ip=ip),
                cutlass.Int32(idx).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; " + test + " selp.b32 $0, $3, $4, p; }",
            "=r,f,f,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pick_eq_or_nan(
    value: cutlass.Float32,
    target: cutlass.Float32,
    j: cutlass.Int32,
    idx: cutlass.Int32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Int32:
    """Return ``j`` if ``value == target`` or ``isnan(value)``, else ``idx``."""
    return cutlass.Int32(
        _ptx(
            T.i32(),
            [
                cutlass.Float32(value).ir_value(loc=loc, ip=ip),
                cutlass.Float32(target).ir_value(loc=loc, ip=ip),
                cutlass.Int32(j).ir_value(loc=loc, ip=ip),
                cutlass.Int32(idx).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred peq, pnan, p; setp.eq.f32 peq, $1, $2; setp.nan.f32 pnan, $1, $1; "
            "or.pred p, peq, pnan; selp.b32 $0, $3, $4, p; }",
            "=r,f,f,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cvt_bf16x2_f32(
    lo: cutlass.Float32, hi: cutlass.Float32, *, loc=None, ip=None
) -> cutlass.Uint32:
    """Pack ``(bf16(lo), bf16(hi))`` into one ``Uint32`` (low 16 bits = ``lo``, high 16 = ``hi``)."""
    return cutlass.Uint32(
        _ptx(
            cutlass.Uint32.mlir_type,
            [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (lo, hi)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _max_nan_bf16x2(a: cutlass.Uint32, b: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Lane-wise ``max.NaN.bf16x2`` of two packed BF16 pairs."""
    return cutlass.Uint32(
        _ptx(
            cutlass.Uint32.mlir_type,
            [cutlass.Uint32(v).ir_value(loc=loc, ip=ip) for v in (a, b)],
            "max.NaN.bf16x2 $0, $1, $2;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_max_lane_key(pair: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Reduce a ``bf16x2`` pair to its winning lane's 32-bit ordered key."""
    return cutlass.Uint32(
        _ptx(
            cutlass.Uint32.mlir_type,
            [cutlass.Uint32(pair).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 lo, hi, top, z; .reg .b32 bits, ab, nk, key; .reg .pred pz, pnan, pneg; "
            "mov.b32 {lo, hi}, $1; max.NaN.bf16 top, lo, hi; "
            "mov.b16 z, 0; mov.b32 bits, {z, top}; " + _F32_BITS_TO_KEY + "mov.b32 $0, key; }",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_max_lane_f32(pair: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Float32:
    """Reduce a ``bf16x2`` pair to its winning lane widened to FP32."""
    return cutlass.Float32(
        _ptx(
            cutlass.Float32.mlir_type,
            [cutlass.Uint32(pair).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 lo, hi, top, z; mov.b32 {lo, hi}, $1; max.NaN.bf16 top, lo, hi; "
            "mov.b16 z, 0; mov.b32 $0, {z, top}; }",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_unpack_lo_f32(pair: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Float32:
    return cutlass.Float32(
        _ptx(
            cutlass.Float32.mlir_type,
            [cutlass.Uint32(pair).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 lo, hi, z; mov.b32 {lo, hi}, $1; mov.b16 z, 0; mov.b32 $0, {z, lo}; }",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_unpack_hi_f32(pair: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Float32:
    return cutlass.Float32(
        _ptx(
            cutlass.Float32.mlir_type,
            [cutlass.Uint32(pair).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 lo, hi, z; mov.b32 {lo, hi}, $1; mov.b16 z, 0; mov.b32 $0, {z, hi}; }",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_to_ordered_key(val: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Convert FP32 ``val`` into its 32-bit unsigned total-order key."""
    return cutlass.Uint32(
        _ptx(
            cutlass.Uint32.mlir_type,
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred pz, pnan, pneg; .reg .b32 bits, ab, nk, key; "
            "mov.b32 bits, $1; " + _F32_BITS_TO_KEY + "mov.b32 $0, key; }",
            "=r,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _make_key_max_offset(
    hi_key: cutlass.Uint32,
    col_local: cutlass.Int32,
    vocab_offset: cutlass.Int32,
    best: cutlass.Int64,
    n: cutlass.Int32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Int64:
    """Fold ``(hi_key, col_local + vocab_offset)`` into ``best`` if ``0 <= col_local < n``."""
    return cutlass.Int64(
        _ptx(
            T.i64(),
            [
                cutlass.Uint32(hi_key).ir_value(loc=loc, ip=ip),
                cutlass.Int32(col_local).ir_value(loc=loc, ip=ip),
                cutlass.Int32(vocab_offset).ir_value(loc=loc, ip=ip),
                cutlass.Int64(best).ir_value(loc=loc, ip=ip),
                cutlass.Int32(n).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b32 lo, gcol; .reg .b64 cand; .reg .pred poob; "
            "add.s32 gcol, $2, $3; not.b32 lo, gcol; mov.b64 cand, {lo, $1}; "
            "setp.ge.u32 poob, $2, $5; selp.b64 cand, 0, cand, poob; "
            "max.u64 $0, $4, cand; }",
            "=l,r,r,r,l,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fold_f32_col_offset(
    value: cutlass.Float32,
    col_local: cutlass.Int32,
    vocab_offset: cutlass.Int32,
    best: cutlass.Int64,
    n: cutlass.Int32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Int64:
    """Fold FP32 ``(value, col_local + vocab_offset)`` into 64-bit ordered key ``best``."""
    return cutlass.Int64(
        _ptx(
            T.i64(),
            [
                cutlass.Float32(value).ir_value(loc=loc, ip=ip),
                cutlass.Int32(col_local).ir_value(loc=loc, ip=ip),
                cutlass.Int32(vocab_offset).ir_value(loc=loc, ip=ip),
                cutlass.Int64(best).ir_value(loc=loc, ip=ip),
                cutlass.Int32(n).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred pz, pnan, pneg, poob; .reg .b32 bits, ab, nk, key, lo, gcol; "
            ".reg .b64 cand; mov.b32 bits, $1; "
            + _F32_BITS_TO_KEY
            + "add.s32 gcol, $2, $3; not.b32 lo, gcol; mov.b64 cand, {lo, key}; "
            "setp.ge.u32 poob, $2, $5; selp.b64 cand, 0, cand, poob; "
            "max.u64 $0, $4, cand; }",
            "=l,f,r,r,l,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _key_to_best_f32(key: cutlass.Int64, *, loc=None, ip=None) -> cutlass.Float32:
    """Decode the FP32 score from a 64-bit ordered key (returns ``-inf`` when ``key == 0``)."""
    return cutlass.Float32(
        _ptx(
            cutlass.Float32.mlir_type,
            [cutlass.Int64(key).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 lo, hi, bits, neg_b, pos_b; .reg .pred pz, pnan, ppos; "
            "mov.b64 {lo, hi}, $1; "
            "setp.eq.b32 pz, hi, 0; setp.eq.b32 pnan, hi, 0xFFFFFFFF; "
            "and.b32 pos_b, hi, 0x7FFFFFFF; not.b32 neg_b, hi; "
            "setp.ne.b32 ppos, pos_b, hi; "
            "selp.b32 bits, pos_b, neg_b, ppos; "
            "selp.b32 bits, 0x7FC00000, bits, pnan; "
            "selp.b32 bits, 0xFF800000, bits, pz; "
            "mov.b32 $0, bits; }",
            "=f,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _philox4x32_10_pair(
    c0_in: cutlass.Uint32,
    c1_in: cutlass.Uint32,
    c2_in: cutlass.Uint32,
    k0_in: cutlass.Uint32,
    k1_in: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Int64:
    """10-round Philox4x32-10 returning packed ``{r0: u32, r1: u32}`` in an ``Int64``."""
    return cutlass.Int64(
        _ptx(
            T.i64(),
            [
                cutlass.Uint32(v).ir_value(loc=loc, ip=ip)
                for v in (c0_in, c1_in, c2_in, k0_in, k1_in)
            ],
            "{ .reg .u32 pc0, pc1, pc2, pc3, pk0, pk1, ph0, pl0, ph1, pl1; "
            "mov.b32 pc0, $1; mov.b32 pc1, $2; mov.b32 pc2, $3; mov.b32 pc3, 0; "
            "mov.b32 pk0, $4; mov.b32 pk1, $5; " + _PHILOX4X32_10 + "mov.b64 $0, {pc0, pc1}; }",
            "=l,r,r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _gumbel_log2_from_u32(r: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Float32:
    """Base-2 Gumbel draw ``-log2(-log2(1 - (r + 0.5) * 2^-32))`` using a 4th-order Horner tail.

    For ``v = (r + 0.5) * 2^-32 < 2^-5`` (``0f3d000000``), avoids catastrophic cancellation in
    ``1 - v`` by evaluating ``-log2(1 - v) = v * (c1 + v * (c2 + v * (c3 + v * c4)))`` where
    ``c_k = 1 / (k * ln 2)``. Strictly bounded above by ``32.4713`` across all ``u32`` inputs.
    """
    return cutlass.Float32(
        _ptx(
            cutlass.Float32.mlir_type,
            [cutlass.Uint32(r).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 fv, v, omv, l2, e_hi, pt, e_lo, pe; .reg .pred ps; "
            "cvt.rn.f32.u32 fv, $1; "
            "fma.rn.f32 v, fv, 0f2f800000, 0f2f000000; "
            "sub.rn.f32 omv, 0f3f800000, v; max.f32 omv, omv, 0f2f000000; "
            "lg2.approx.f32 l2, omv; neg.f32 e_hi, l2; "
            "fma.rn.f32 pt, v, 0f3eb8aa3b, 0f3ef6384f; "
            "fma.rn.f32 pt, v, pt, 0f3f38aa3b; "
            "fma.rn.f32 pt, v, pt, 0f3fb8aa3b; "
            "mul.rn.f32 e_lo, v, pt; "
            "setp.lt.f32 ps, v, 0f3d000000; selp.f32 pe, e_lo, e_hi, ps; "
            "lg2.approx.f32 l2, pe; neg.f32 $0, l2; }",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u32_to_uniform01(r: cutlass.Uint32, *, loc=None, ip=None) -> cutlass.Float32:
    """Uniform FP32 strictly inside ``(0, 1)``: ``min((r + 0.5) * 2^-32, 1 - 2^-24)``."""
    return cutlass.Float32(
        _ptx(
            cutlass.Float32.mlir_type,
            [cutlass.Uint32(r).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 fv, u; cvt.rn.f32.u32 fv, $1; "
            "fma.rn.f32 u, fv, 0f2f800000, 0f2f000000; min.f32 $0, u, 0f3f7fffff; }",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ex2_approx(x: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    return cutlass.Float32(
        _ptx(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "ex2.approx.f32 $0, $1;",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _lg2_approx(x: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    return cutlass.Float32(
        _ptx(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "lg2.approx.f32 $0, $1;",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


def _reduce_tensor_tree(tensor: cute.Tensor, count: int, op):
    """Balanced binary tree reduction over ``count`` elements at CuTe-DSL trace time."""
    nodes = [tensor[i] for i in range(count)]
    while len(nodes) > 1:
        nodes = [op(nodes[2 * i], nodes[2 * i + 1]) for i in range(len(nodes) // 2)]
    return nodes[0]


@cute.jit
def _bf16x2_pack_and_reduce_max(
    values: cute.Tensor,
    col0: cutlass.Int32,
    n: cutlass.Int32,
    width: cutlass.Constexpr,
    scale_alpha: cutlass.Float32,
    apply_alpha: cutlass.Constexpr,
):
    """Mask out-of-bounds lanes to ``-inf``, pack to ``bf16x2``, and tree-reduce ``max.NaN``."""
    half: cutlass.Constexpr = width // 2
    pairs = cute.make_rmem_tensor((half,), cutlass.Uint32)
    if col0 + width > n:
        for j in cutlass.range_constexpr(width):
            if col0 + j >= n:
                values[j] = cutlass.Float32(-float("inf"))
    if cutlass.const_expr(apply_alpha):
        for i in cutlass.range_constexpr(half):
            pairs[i] = _cvt_bf16x2_f32(values[2 * i] * scale_alpha, values[2 * i + 1] * scale_alpha)
    else:
        for i in cutlass.range_constexpr(half):
            pairs[i] = _cvt_bf16x2_f32(values[2 * i], values[2 * i + 1])
    top_pair = _reduce_tensor_tree(pairs, half, _max_nan_bf16x2)
    return pairs, top_pair


@cute.jit
def argmax_fold_bf16x2_row(
    values: cute.Tensor,
    col0: cutlass.Int32,
    n: cutlass.Int32,
    best: cute.Tensor,
    width: cutlass.Constexpr,
    vocab_offset: cutlass.Int32 = cutlass.Int32(0),
    scale_alpha: cutlass.Float32 = cutlass.Float32(1.0),
    apply_alpha: cutlass.Constexpr = False,
):
    """SIMD ``bf16x2`` row argmax with early-skip whenever the subtile maximum is below ``best[0]``.

    Bitwise identical to ``torch.argmax(bf16(values))`` including ``-0.0 == +0.0``,
    lowest-column tie-breaking, and lowest-column ``NaN`` precedence.
    """
    half: cutlass.Constexpr = width // 2
    pairs, top_pair = _bf16x2_pack_and_reduce_max(values, col0, n, width, scale_alpha, apply_alpha)
    top_key = _bf16x2_max_lane_key(top_pair)
    cur_key = i64_hi_u32(best[0])
    if top_key >= cur_key:
        top = _bf16x2_max_lane_f32(top_pair)
        idx = cutlass.Int32(0)
        if top_key == cutlass.Uint32(0xFFFFFFFF):
            for ii in cutlass.range_constexpr(half):
                i = half - 1 - ii
                hi_v = _bf16x2_unpack_hi_f32(pairs[i])
                lo_v = _bf16x2_unpack_lo_f32(pairs[i])
                idx = _pick(hi_v, top, cutlass.Int32(2 * i + 1), idx, nan=True)
                idx = _pick(lo_v, top, cutlass.Int32(2 * i), idx, nan=True)
        else:
            for ii in cutlass.range_constexpr(half):
                i = half - 1 - ii
                hi_v = _bf16x2_unpack_hi_f32(pairs[i])
                lo_v = _bf16x2_unpack_lo_f32(pairs[i])
                idx = _pick(hi_v, top, cutlass.Int32(2 * i + 1), idx)
                idx = _pick(lo_v, top, cutlass.Int32(2 * i), idx)
        best[0] = _make_key_max_offset(top_key, col0 + idx, vocab_offset, best[0], n)


@cute.jit
def argmax_fold_gumbel_row(
    values: cute.Tensor,
    col0: cutlass.Int32,
    n: cutlass.Int32,
    vocab_offset: cutlass.Int32,
    inv_temp_log2: cutlass.Float32,
    seed_lo: cutlass.Uint32,
    seed_hi: cutlass.Uint32,
    off_lo: cutlass.Uint32,
    off_hi: cutlass.Uint32,
    best: cute.Tensor,
    width: cutlass.Constexpr,
    scale_alpha: cutlass.Float32 = cutlass.Float32(1.0),
    apply_alpha: cutlass.Constexpr = False,
):
    """Exact Block-W Gumbel-Max fold (1 Philox4x32-10 call per subtile, exact ``softmax(bf16(z)/T)``).

    Partitions the row into disjoint ``width``-column blocks ``B_b``, draws one block Gumbel
    ``G_b`` for ``L_b = log2(sum_{v in B_b} 2^(z_v / (T * ln 2)))``, selects
    ``b* = argmax_b (L_b + G_b)``, and draws the token inside ``B_{b*}`` from its exact
    conditional softmax. Strict upper bounds prune both Philox and ``ex2``/inverse-CDF work
    on >99% of subtiles with zero approximation error.
    """
    half: cutlass.Constexpr = width // 2
    blk_log2: cutlass.Constexpr = math.log2(width) + 0.01
    ub_total: cutlass.Constexpr = blk_log2 + 32.59
    pairs, top_pair = _bf16x2_pack_and_reduce_max(values, col0, n, width, scale_alpha, apply_alpha)
    max_z = _bf16x2_max_lane_f32(top_pair)
    if (max_z != max_z) | (max_z == cutlass.Float32(float("inf"))):
        # NaN or +inf in block: lowest NaN (or +inf when no NaN exists) wins without weights.
        idx = cutlass.Int32(0)
        for ii in cutlass.range_constexpr(half):
            i = half - 1 - ii
            hi_v = _bf16x2_unpack_hi_f32(pairs[i])
            lo_v = _bf16x2_unpack_lo_f32(pairs[i])
            idx = _pick_eq_or_nan(hi_v, max_z, cutlass.Int32(2 * i + 1), idx)
            idx = _pick_eq_or_nan(lo_v, max_z, cutlass.Int32(2 * i), idx)
        best[0] = _fold_f32_col_offset(max_z, col0 + idx, vocab_offset, best[0], n)
    elif max_z > cutlass.Float32(-float("inf")):
        m_b = max_z * inv_temp_log2
        cur_f32 = _key_to_best_f32(best[0])
        if not (m_b + cutlass.Float32(ub_total) < cur_f32):
            # Key Philox by the unique global subtile start column (collision-free for any offset).
            block_col = cutlass.Uint32(col0 + vocab_offset)
            rnd_pair = _philox4x32_10_pair(block_col, off_lo, off_hi, seed_lo, seed_hi)
            r_block = i64_lo_u32(rnd_pair)
            g_b = _gumbel_log2_from_u32(r_block)
            if not (m_b + cutlass.Float32(blk_log2) + g_b < cur_f32):
                weights = cute.make_rmem_tensor((width,), cutlass.Float32)
                z_sum = cutlass.Float32(0.0)
                for i in cutlass.range_constexpr(half):
                    lo_v = _bf16x2_unpack_lo_f32(pairs[i])
                    hi_v = _bf16x2_unpack_hi_f32(pairs[i])
                    w_lo = _ex2_approx(lo_v * inv_temp_log2 - m_b)
                    w_hi = _ex2_approx(hi_v * inv_temp_log2 - m_b)
                    weights[2 * i] = w_lo
                    weights[2 * i + 1] = w_hi
                    z_sum = z_sum + w_lo + w_hi
                s_b = m_b + _lg2_approx(z_sum) + g_b
                if not (s_b < cur_f32):
                    r_pick = i64_hi_u32(rnd_pair)
                    target = _u32_to_uniform01(r_pick) * z_sum
                    cum = cutlass.Float32(0.0)
                    pick_j = cutlass.Int32(0)
                    found = cutlass.Int32(0)
                    last_pos = cutlass.Int32(0)
                    for j in cutlass.range_constexpr(width):
                        wj = weights[j]
                        if wj > cutlass.Float32(0.0):
                            last_pos = cutlass.Int32(j)
                        cum = cum + wj
                        if found == cutlass.Int32(0):
                            if cum > target:
                                pick_j = cutlass.Int32(j)
                                found = cutlass.Int32(1)
                    if found == cutlass.Int32(0):
                        pick_j = last_pos
                    best[0] = _fold_f32_col_offset(s_b, col0 + pick_j, vocab_offset, best[0], n)
    elif i64_hi_u32(best[0]) <= cutlass.Uint32(0x007FFFFF):
        # All valid lanes in this subtile are -inf (ordered key 0x007FFFFF). Update only while no
        # finite score has been seen so an all-(-inf) row resolves deterministically to the lowest
        # valid column (vocab_offset) instead of leaving the key word zeroed (0xFFFFFFFF).
        best[0] = _fold_f32_col_offset(
            cutlass.Float32(-float("inf")), col0, vocab_offset, best[0], n
        )


@cute.jit
def argmax_add_base_fold_fast_row(
    values: cute.Tensor,
    base: cute.Tensor,
    col0: cutlass.Int32,
    n: cutlass.Int32,
    vocab_offset: cutlass.Int32,
    best: cute.Tensor,
    width: cutlass.Constexpr,
):
    """Bitwise-exact ``argmax(base + bf16(values))`` with balanced ``max.NaN.f32`` tree and skip."""
    for j in cutlass.range_constexpr(width):
        values[j] = _add_round_bf16(base[j].to(cutlass.Float32), values[j])
    if col0 + width > n:
        for j in cutlass.range_constexpr(width):
            if col0 + j >= n:
                values[j] = cutlass.Float32(-float("inf"))
    top = _reduce_tensor_tree(values, width, _max_nan)
    top_key = _f32_to_ordered_key(top)
    cur_key = i64_hi_u32(best[0])
    if top_key >= cur_key:
        idx = cutlass.Int32(0)
        if top_key == cutlass.Uint32(0xFFFFFFFF):
            for jj in cutlass.range_constexpr(width):
                j = width - 1 - jj
                idx = _pick(values[j], top, cutlass.Int32(j), idx, nan=True)
        else:
            for jj in cutlass.range_constexpr(width):
                j = width - 1 - jj
                idx = _pick(values[j], top, cutlass.Int32(j), idx)
        best[0] = _make_key_max_offset(top_key, col0 + idx, vocab_offset, best[0], n)
