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

import contextlib
import math
import threading
from typing import Any, Callable, Iterator, Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from ...cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from ...cute_dsl_utils import gmem_ptr as _gmem_ptr
from ...pyexecutor.sampler.ops.vanilla import GREEDY_TEMPERATURE_THRESHOLD

try:
    import triton
    import triton.language as tl

    _TRITON_OK = True
except ImportError:
    triton = None
    tl = None
    _TRITON_OK = False

__all__ = [
    "GREEDY_TEMPERATURE_THRESHOLD",
    "LOG2_E",
    "argmax_add_base_fold_fast_row",
    "argmax_fold_bf16x2_row",
    "argmax_fold_gumbel_row",
    "argmax_red_max",
    "argmax_tokens_from_keys",
    "bf16_argmax_bucket_rows",
    "bf16_head_argmax",
    "bf16_head_argmax_add_base",
    "bf16_head_argmax_keys",
    "bf16_head_gumbel",
    "bf16_head_gumbel_keys",
    "i64_hi_u32",
    "i64_lo_u32",
    "is_bf16_argmax_ready",
    "is_mxfp8_argmax_ready",
    "ldg_bf16x8_4rows_to_smem",
    "ldg_bf16x8_to_smem",
    "mxfp8_argmax_bucket_rows",
    "mxfp8_head_argmax",
    "mxfp8_head_argmax_add_base",
    "mxfp8_head_argmax_keys",
    "mxfp8_head_gumbel",
    "mxfp8_head_gumbel_keys",
    "select_add_base_tile",
    "supports_bf16_argmax_head",
    "supports_blackwell_fused_argmax",
    "supports_mxfp8_argmax_head",
]

LOG2_E: float = 1.4426950408889634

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
    ret_type: Any,
    operands: list[Any],
    asm: str,
    constraints: str,
    *,
    has_side_effects: bool = False,
    loc: Any = None,
    ip: Any = None,
) -> Any:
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


if _TRITON_OK:

    @triton.jit
    def _decode_and_zero_u64_keys_kernel(keys_ptr, tokens_ptr, n_rows, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_rows
        packed = tl.load(keys_ptr + offs, mask=mask, other=0)
        tl.store(tokens_ptr + offs, (~packed) & 0xFFFFFFFF, mask=mask)
        tl.store(keys_ptr + offs, tl.zeros((BLOCK,), dtype=tl.int64), mask=mask)


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a_start = a.data_ptr()
    b_start = b.data_ptr()
    a_end = a_start + a.numel() * a.element_size()
    b_end = b_start + b.numel() * b.element_size()
    if not a.is_contiguous():
        a_end = (
            a_start
            + (sum((s - 1) * st for s, st in zip(a.shape, a.stride())) + 1) * a.element_size()
        )
    if not b.is_contiguous():
        b_end = (
            b_start
            + (sum((s - 1) * st for s, st in zip(b.shape, b.stride())) + 1) * b.element_size()
        )
    return a_start < b_end and b_start < a_end


def _validate_keys_buf(keys: torch.Tensor, rows: int, device: torch.device) -> None:
    if (
        keys.dim() != 1
        or keys.dtype != torch.int64
        or not keys.is_contiguous()
        or keys.device != device
        or keys.numel() < rows
    ):
        raise ValueError(
            f"keys must be 1D contiguous int64 on {device} with at least {rows} elements, "
            f"got {keys.dtype} {tuple(keys.shape)} on {keys.device}"
        )


def _validate_tokens_out(
    tokens: Optional[torch.Tensor],
    shape: tuple[int, ...],
    device: torch.device,
    keys: Optional[torch.Tensor] = None,
) -> None:
    if tokens is None:
        return
    if (
        tokens.dtype != torch.int64
        or tuple(tokens.shape) != shape
        or tokens.device != device
        or not tokens.is_contiguous()
    ):
        raise ValueError(
            f"tokens must be contiguous int64 on {device} with shape {shape}, "
            f"got {tokens.dtype} {tuple(tokens.shape)} on {tokens.device}"
        )
    if keys is not None and _tensors_overlap(tokens, keys):
        raise ValueError("tokens output buffer must not overlap the keys workspace")


def _prepare_tokens_out(
    tokens: Optional[torch.Tensor], rows: int, device: torch.device, keys: torch.Tensor
) -> torch.Tensor:
    _validate_tokens_out(tokens, (rows,), device, keys=keys)
    if tokens is not None:
        return tokens
    with torch.cuda.device(device):
        return torch.empty((rows,), dtype=torch.int64, device=device)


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
    if keys.dim() != 1 or keys.dtype != torch.int64:
        raise ValueError(f"Expected 1D int64 keys tensor, got {keys.dtype} {tuple(keys.shape)}")
    _validate_tokens_out(tokens, tuple(keys.shape), keys.device, keys=keys)
    if keys.is_cuda:
        with torch.cuda.device(keys.device):
            if tokens is None:
                tokens = torch.empty_like(keys)
            n_rows = keys.numel()
            if _TRITON_OK and n_rows > 0 and keys.is_contiguous():
                block = 256
                _decode_and_zero_u64_keys_kernel[(triton.cdiv(n_rows, block),)](
                    keys, tokens, n_rows, BLOCK=block
                )
            else:
                torch.bitwise_not(keys, out=tokens)
                tokens.bitwise_and_(0xFFFFFFFF)
                keys.zero_()
            return tokens
    if tokens is None:
        tokens = torch.empty_like(keys)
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
def _extreme_bf16_ordered_key(max_z: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Uint32:
    """Map an extreme finite nonzero BF16 ``max_z`` (whose scaled score has ``|m_b| >= 3.39e38``)
    into the reserved finite sub-ranges ``[0xFF7F8001, 0xFF7FFF7F]`` (positive) or
    ``[0x00800080, 0x00807FFE]`` (negative) so distinct finite extreme blocks stay strictly
    ordered against each other, normal blocks (``[0x00808000, 0xFF7F7FFF]``), and true ``+-inf``."""
    return cutlass.Uint32(
        _ptx(
            cutlass.Uint32.mlir_type,
            [cutlass.Float32(max_z).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred pneg; .reg .b32 bits, hi16, key; "
            "mov.b32 bits, $1; "
            "setp.lt.s32 pneg, bits, 0; "
            "shr.u32 hi16, bits, 16; "
            "@pneg not.b32 hi16, hi16; "
            "@pneg and.b32 hi16, hi16, 0x0000FFFF; "
            "selp.b32 key, 0x00800000, 0xFF7F8000, pneg; "
            "or.b32 $0, key, hi16; }",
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
def _gumbel_weight(
    val: cutlass.Float32,
    inv_temp_log2: cutlass.Float32,
    m_b: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Float32:
    """Branchless ``2**(round(val * inv_temp_log2) - m_b)`` with exact ``T=+inf`` and ``-inf`` handling.

    Separately rounding ``mul.rn.f32`` before subtracting ``m_b = round(max_z * inv_temp_log2)``
    guarantees ``d <= 0.0`` for every finite lane (no FMA rounding overflow on huge equal logits).
    At ``inv_temp_log2 == 0.0`` (``T = +inf``, ``m_b == 0.0``), finite logits get ``0.0`` (weight
    ``1.0``) while masked ``-inf`` lanes are overridden to ``-inf`` (weight ``0.0``).
    """
    return cutlass.Float32(
        _ptx(
            cutlass.Float32.mlir_type,
            [
                cutlass.Float32(val).ir_value(loc=loc, ip=ip),
                cutlass.Float32(inv_temp_log2).ir_value(loc=loc, ip=ip),
                cutlass.Float32(m_b).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred pninf; .reg .f32 d; "
            "mul.rn.f32 d, $1, $2; "
            "sub.rn.f32 d, d, $3; "
            "setp.eq.f32 pninf, $1, 0fFF800000; "
            "selp.f32 d, 0fFF800000, d, pninf; "
            "ex2.approx.f32 $0, d; }",
            "=f,f,f,f",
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


def _reduce_tensor_tree(tensor: cute.Tensor, count: int, op: Callable[[Any, Any], Any]) -> Any:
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
    """Scale valid lanes, mask out-of-bounds lanes to ``-inf``, pack to ``bf16x2``, and reduce."""
    half: cutlass.Constexpr = width // 2
    pairs = cute.make_rmem_tensor((half,), cutlass.Uint32)
    if cutlass.const_expr(apply_alpha):
        # Match the ordinary NVFP4 epilogue rounding: alpha.to(bf16) * acc.to(bf16).
        alpha_bf16 = cutlass.BFloat16(scale_alpha).to(cutlass.Float32)
        for j in cutlass.range_constexpr(width):
            values[j] = cutlass.BFloat16(values[j]).to(cutlass.Float32) * alpha_bf16
    if col0 + width > n:
        for j in cutlass.range_constexpr(width):
            if col0 + j >= n:
                values[j] = cutlass.Float32(-float("inf"))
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
    """Exact-in-distribution Block-W Gumbel-Max fold (1 Philox4x32-10 call per subtile).

    Partitions the row into disjoint ``width``-column blocks ``B_b``, draws one block Gumbel
    ``G_b`` for ``L_b = log2(sum_{v in B_b} 2^(z_v / (T * ln 2)))``, selects
    ``b* = argmax_b (L_b + G_b)``, and draws the token inside ``B_{b*}`` from its exact
    conditional softmax. Strict upper bounds prune both Philox and ``ex2``/inverse-CDF work
    on >99% of subtiles with zero distributional approximation error.

    Notes:
        - Exact in distribution, **not** RNG-stream-compatible with ``VocabShardedSampler``
          (``_gumbel_scores``), ``GroupShardedVerify`` (``_row_uniform``), or stock
          ``_sample_from_logits``: a fallback draws a different token for the same
          ``(seed, offset)``, which is intended for unseeded rows.
        - Emits log2-unit block scores packed into 64-bit ordered keys. Never max-combine these
          keys with natural-log per-entry ``_gumbel_scores`` keys or across shards with different
          block widths.
        - At extreme finite logits where ``|max_z * LOG2_E / T| >= 3.39e38`` (near-max BF16),
          ties within a block are sampled via the block Philox draw, while equal-``max_z``
          extreme blocks share an ordered key so the lowest-column block wins across blocks.
    """
    # Exact-in-distribution pruning bounds via Gumbel max-stability (Yellott 1977; Maddison et al. 2014):
    #   max_{v in B_b} (z_v / (T ln 2) + G_v) =^d log2(sum_{v in B_b} 2^(z_v / (T ln 2))) + G_b.
    # - Bound 2 (blk_log2): each normalized weight 2^(z_v*inv_temp_log2 - m_b) <= 1 over <= width lanes,
    #   so log2(Z_b) <= log2(width); +0.01 absorbs FP32 ex2.approx/lg2.approx rounding (<= 2^-21).
    # - Bound 1 (ub_total): uniform u = (r + 0.5) * 2^-32 >= 2^-33 gives -log2(1 - u) >= 2^-33 / ln 2,
    #   so G_b = -log2(-log2(1 - u)) <= 33 + log2(ln 2) ~= 32.47123; 32.59 adds >0.11 margin over
    #   lg2.approx and Horner-tail error so strict `<` pruning never drops a winning block.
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
        # max_z is finite here, so max_z * 0.0 is exact 0.0 when T = +inf (inv_temp_log2 == 0.0).
        m_b = max_z * inv_temp_log2
        if (m_b >= cutlass.Float32(3.39e38)) | (m_b <= cutlass.Float32(-3.39e38)):
            # Finite max_z overflowed (or approached) FP32 limits (|m_b| >= 3.39e38): non-maximal
            # BF16 lanes differ by >= 2^107 so probability mass concentrates uniformly on lanes
            # equal to max_z without inf-inf NaN. Encode max_z into the reserved extreme finite
            # key bands so distinct extreme blocks stay strictly ordered against each other,
            # normal blocks, and +-inf, while sampling among tied maxima via the block Philox draw.
            eq_cnt = cutlass.Float32(0.0)
            idx = cutlass.Int32(0)
            for i in cutlass.range_constexpr(half):
                lo_v = _bf16x2_unpack_lo_f32(pairs[i])
                hi_v = _bf16x2_unpack_hi_f32(pairs[i])
                if lo_v == max_z:
                    eq_cnt = eq_cnt + cutlass.Float32(1.0)
                    idx = cutlass.Int32(2 * i)
                if hi_v == max_z:
                    eq_cnt = eq_cnt + cutlass.Float32(1.0)
                    idx = cutlass.Int32(2 * i + 1)
            if eq_cnt > cutlass.Float32(1.0):
                block_col = cutlass.Uint32(col0 + vocab_offset)
                rnd_pair = _philox4x32_10_pair(block_col, off_lo, off_hi, seed_lo, seed_hi)
                r_pick = i64_hi_u32(rnd_pair)
                target = _u32_to_uniform01(r_pick) * eq_cnt
                cum = cutlass.Float32(0.0)
                found = cutlass.Int32(0)
                for i in cutlass.range_constexpr(half):
                    lo_v = _bf16x2_unpack_lo_f32(pairs[i])
                    hi_v = _bf16x2_unpack_hi_f32(pairs[i])
                    if lo_v == max_z:
                        cum = cum + cutlass.Float32(1.0)
                        if found == cutlass.Int32(0):
                            if cum > target:
                                idx = cutlass.Int32(2 * i)
                                found = cutlass.Int32(1)
                    if hi_v == max_z:
                        cum = cum + cutlass.Float32(1.0)
                        if found == cutlass.Int32(0):
                            if cum > target:
                                idx = cutlass.Int32(2 * i + 1)
                                found = cutlass.Int32(1)
            best[0] = _make_key_max_offset(
                _extreme_bf16_ordered_key(max_z), col0 + idx, vocab_offset, best[0], n
            )
        else:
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
                        w_lo = _gumbel_weight(lo_v, inv_temp_log2, m_b)
                        w_hi = _gumbel_weight(hi_v, inv_temp_log2, m_b)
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
    scale_alpha: cutlass.Float32 = cutlass.Float32(1.0),
    apply_alpha: cutlass.Constexpr = False,
):
    """Bitwise-exact ``argmax(base + bf16(values) * bf16(alpha))`` with balanced ``max.NaN.f32`` tree."""
    if cutlass.const_expr(apply_alpha):
        # Match the ordinary NVFP4 epilogue rounding: alpha.to(bf16) * acc.to(bf16).
        alpha_bf16 = cutlass.BFloat16(scale_alpha).to(cutlass.Float32)
        for j in cutlass.range_constexpr(width):
            val = cutlass.BFloat16(values[j]).to(cutlass.Float32) * alpha_bf16
            values[j] = _add_round_bf16(base[j].to(cutlass.Float32), val)
    else:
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


# ------------------------------------------------------------------------------
# Cached persistent-GEMM fused head launchers (zero logits writeback)
# ------------------------------------------------------------------------------


class _StreamKeySlot:
    __slots__ = ("lock", "active")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active = 0


_COMPILED_HEADS: dict = {}
# Per-(device_index, stream_ptr) eager key workspaces and pinned locks so concurrent host threads
# on one stream serialize their (GEMM, decode) pair while distinct streams execute in parallel.
_KEY_SCRATCH: dict[tuple[int, int], torch.Tensor] = {}
_KEY_SCRATCH_SLOTS: dict[tuple[int, int], _StreamKeySlot] = {}
_KEY_SCRATCH_META_LOCK = threading.Lock()
_MAX_STREAM_SCRATCH_ENTRIES = 32


def _pad(x: int, align: int) -> int:
    return (x + align - 1) // align * align


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _evict_inactive_key_scratch_locked(keep_key: Optional[tuple[int, int]] = None) -> None:
    """Evict oldest inactive stream scratch entries while over capacity (caller holds META_LOCK)."""
    if len(_KEY_SCRATCH) <= _MAX_STREAM_SCRATCH_ENTRIES:
        return
    for evicted in list(_KEY_SCRATCH):
        if len(_KEY_SCRATCH) <= _MAX_STREAM_SCRATCH_ENTRIES:
            break
        if evicted == keep_key:
            continue
        slot = _KEY_SCRATCH_SLOTS.get(evicted)
        if slot is not None and slot.active > 0:
            continue
        _KEY_SCRATCH.pop(evicted, None)
        _KEY_SCRATCH_SLOTS.pop(evicted, None)


def _key_scratch(rows: int, device: torch.device) -> torch.Tensor:
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            # Allocate from this CUDA graph's private memory pool so concurrently replayed
            # graphs never share mutable reduction key storage.
            return torch.zeros((rows,), dtype=torch.int64, device=device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        cache_key = (_device_index(device), stream_ptr)
        with _KEY_SCRATCH_META_LOCK:
            keys = _KEY_SCRATCH.get(cache_key)
            if keys is None or keys.numel() < rows:
                prev = keys.numel() if keys is not None else 0
                cap = max(rows, prev * 2, 4096)
                keys = torch.zeros((cap,), dtype=torch.int64, device=device)
                _KEY_SCRATCH.pop(cache_key, None)
                _KEY_SCRATCH[cache_key] = keys
                _evict_inactive_key_scratch_locked(keep_key=cache_key)
            return keys


@contextlib.contextmanager
def _key_workspace(
    rows: int, device: torch.device, keys: Optional[torch.Tensor]
) -> Iterator[torch.Tensor]:
    if keys is not None:
        yield keys
        return
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            yield _key_scratch(rows, device)
            return
        cache_key = (_device_index(device), torch.cuda.current_stream(device).cuda_stream)
        with _KEY_SCRATCH_META_LOCK:
            slot = _KEY_SCRATCH_SLOTS.get(cache_key)
            if slot is None:
                slot = _KEY_SCRATCH_SLOTS[cache_key] = _StreamKeySlot()
            slot.active += 1
    try:
        with slot.lock:
            yield _key_scratch(rows, device)
    finally:
        with _KEY_SCRATCH_META_LOCK:
            slot.active -= 1
            if slot.active == 0:
                if cache_key not in _KEY_SCRATCH:
                    _KEY_SCRATCH_SLOTS.pop(cache_key, None)
                _evict_inactive_key_scratch_locked()


def supports_blackwell_fused_argmax(device: torch.device) -> bool:
    """Return True when ``device`` supports CuTe-DSL Blackwell fused argmax / Gumbel-Max kernels."""
    return (
        IS_CUTLASS_DSL_AVAILABLE
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) in ((10, 0), (10, 3))
    )


def _supports_blackwell_cuda(device: torch.device) -> bool:
    return supports_blackwell_fused_argmax(device)


def bf16_argmax_bucket_rows(max_rows: int, n: int, *, add_base: bool = False) -> list[int]:
    """Return the minimal representative row count for each distinct BF16 compile bucket <= max_rows."""
    if max_rows <= 0:
        return []
    candidates = (1, 129, 256, 257) if add_base else (1, 64, 129, 257, 2049)
    seen: set[tuple[tuple[int, int], tuple[int, int], bool, int]] = set()
    reps: list[int] = []
    for rows in candidates:
        if rows > max_rows:
            break
        spec = _select_bf16_spec(rows, n, add_base=add_base)
        if spec not in seen:
            seen.add(spec)
            reps.append(rows)
    return reps


def mxfp8_argmax_bucket_rows(
    max_rows: int, n: int, *, gumbel: bool = False, add_base: bool = False, min_rows: int = 1
) -> list[int]:
    """Return the minimal representative row count for each distinct MXFP8 compile bucket in range."""
    if max_rows < min_rows or max_rows <= 0:
        return []
    candidates = (
        (min_rows, 129, 257)
        if add_base
        else (min_rows, 64, 129, 257, 449, 513, 897, 1153, 1665, 2049)
    )
    seen: set[tuple[tuple[int, int], tuple[int, int], bool, bool, int]] = set()
    reps: list[int] = []
    for rows in candidates:
        if rows < min_rows:
            continue
        if rows > max_rows:
            break
        spec = _select_mxfp8_spec(rows, n, gumbel=gumbel, add_base=add_base)
        if spec not in seen:
            seen.add(spec)
            reps.append(rows)
    return reps


def select_add_base_tile(
    rows: int, device: torch.device | None = None
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Select the BF16 single-step draft head tile and cluster."""
    if rows <= 128:
        return (128, 128), (1, 1)
    if (
        rows >= 256
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device) == (10, 3)
    ):
        return (256, 256), (2, 1)
    return (256, 128), (2, 1)


def _select_bf16_spec(
    rows: int, n: int, *, add_base: bool = False, device: torch.device | None = None
) -> tuple[tuple[int, int], tuple[int, int], bool, int]:
    """Return ``(mma_tiler_mn, cluster_shape_mn, use_2cta, argmax_mslots)`` for BF16 heads."""
    if add_base:
        tiler, cluster = select_add_base_tile(rows, device)
        return tiler, cluster, cluster[0] == 2, 0 if rows <= 256 else 8
    if rows <= 128:
        cluster = (1, 1) if (rows >= 64 or n < 256) else (1, 2)
        return (128, 128), cluster, False, 0
    if n <= 40000:
        return (256, 128), (2, 1), True, 0 if rows <= 256 else 8
    mslots = 0 if rows <= 256 else (16 if rows > 2048 else 8)
    return (256, 256), (2, 1), True, mslots


def _select_mxfp8_spec(
    rows: int, n: int, *, gumbel: bool = False, add_base: bool = False
) -> tuple[tuple[int, int], tuple[int, int], bool, bool, int]:
    """Return ``(mma_tiler_mn, cluster_shape_mn, b_evict_first, wide_argmax_epi, argmax_mslots)``."""
    if add_base:
        if rows <= 128:
            return (128, 128), (1, 1), True, False, 0
        return (256, 128), (2, 1), False, False, 0 if rows <= 256 else 8
    wide64 = (not gumbel) or (n % 64 == 0)
    if n <= 40000:
        if rows <= 128:
            tiler, cluster, evict = (128, 128), (1, 1 if (rows >= 64 or n < 256) else 2), True
        elif rows <= 512:
            tiler, cluster, evict = (256, 128), (2, 1), True
        elif rows <= 896:
            tiler, cluster, evict = (256, 192), (2, 1), False
        else:
            tiler, cluster, evict = (256, 256), (2, 1), False
    else:
        if rows <= 128:
            tiler, cluster, evict = (128, 128), (1, 1 if (rows >= 64 or n < 256) else 2), True
        elif rows <= 256:
            tiler, cluster, evict = (256, 256), (2, 1), True
        elif rows <= 448:
            tiler, cluster, evict = (128, 256), (1, 1), True
        elif rows <= 896:
            tiler, cluster, evict = (256, 256), (2, 1), True
        elif rows <= 1152:
            tiler, cluster, evict = (256, 256), (2, 1), False
        elif rows <= 1664:
            tiler, cluster, evict = (256, 256), (2, 1), True
        else:
            tiler, cluster, evict = (256, 256), (2, 1), False
    mslots = 0 if rows <= tiler[0] else (16 if rows > 8 * tiler[0] else 8)
    return tiler, cluster, evict, wide64, mslots


def supports_bf16_argmax_head(
    rows: int,
    n: int,
    k: int,
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    vocab_offset: int = 0,
) -> bool:
    """Whether the BF16 persistent GEMM argmax/Gumbel epilogue accepts these operands."""
    return (
        rows > 0
        and n > 0
        and k > 0
        and vocab_offset >= 0
        and vocab_offset + n < (1 << 31)
        and x.dim() == 2
        and weight.dim() == 2
        and x.shape == (rows, k)
        and weight.shape[0] >= n
        and weight.shape[1] == k
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and k % 8 == 0
        and x.device == weight.device
        and _supports_blackwell_cuda(x.device)
    )


def supports_mxfp8_argmax_head(
    rows: int,
    n: int,
    k: int,
    act: torch.Tensor,
    weight: torch.Tensor,
    *,
    vocab_offset: int = 0,
) -> bool:
    """Whether the MXFP8 persistent GEMM argmax/Gumbel epilogue accepts these operands."""
    return (
        rows > 0
        and n > 0
        and k > 0
        and vocab_offset >= 0
        and vocab_offset + n < (1 << 31)
        and act.dim() == 2
        and weight.dim() == 2
        and act.shape == (rows, k)
        and weight.shape[0] >= n
        and weight.shape[1] == k
        and act.dtype == torch.float8_e4m3fn
        and weight.dtype == torch.float8_e4m3fn
        and act.is_contiguous()
        and weight.is_contiguous()
        and act.data_ptr() % 32 == 0
        and weight.data_ptr() % 32 == 0
        and k % 128 == 0
        and act.device == weight.device
        and _supports_blackwell_cuda(act.device)
    )


def _bf16_cache_key(
    mode: str, rows: int, n: int, device: torch.device
) -> tuple[str, str, tuple[int, int], tuple[int, int], bool, int, int]:
    tiler, cluster, use_2cta, mslots = _select_bf16_spec(
        rows, n, add_base=(mode == "base"), device=device
    )
    return ("bf16", mode, tiler, cluster, use_2cta, mslots, _device_index(device))


def _mxfp8_cache_key(
    mode: str, rows: int, n: int, device: torch.device
) -> tuple[str, str, tuple[int, int], tuple[int, int], bool, bool, int, int]:
    tiler, cluster, evict, wide64, mslots = _select_mxfp8_spec(
        rows, n, gumbel=(mode == "gumbel"), add_base=(mode == "base")
    )
    return ("mxfp8", mode, tiler, cluster, evict, wide64, mslots, _device_index(device))


def is_bf16_argmax_ready(
    rows: int,
    n: int,
    device: torch.device,
    *,
    gumbel: bool = False,
    add_base: bool = False,
) -> bool:
    """Return True when the compiled BF16 kernel is cached and ready for CUDA graph capture."""
    mode = "gumbel" if gumbel else ("base" if add_base else "argmax")
    return _bf16_cache_key(mode, rows, n, device) in _COMPILED_HEADS


def is_mxfp8_argmax_ready(
    rows: int,
    n: int,
    device: torch.device,
    *,
    gumbel: bool = False,
    add_base: bool = False,
) -> bool:
    """Return True when the compiled MXFP8 kernel is cached and ready for CUDA graph capture."""
    mode = "gumbel" if gumbel else ("base" if add_base else "argmax")
    return _mxfp8_cache_key(mode, rows, n, device) in _COMPILED_HEADS


def _compile_bf16_head(
    mode: str,
    rows: int,
    n: int,
    device: torch.device,
    dims: tuple[Any, ...],
    ptrs: tuple[cute.Pointer, ...],
) -> Any:
    import cuda.bindings.driver as cuda

    from .dense_gemm_persistent import PersistentDenseGemmKernel

    key = _bf16_cache_key(mode, rows, n, device)
    compiled = _COMPILED_HEADS.get(key)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Compile the BF16 fused argmax GEMM before CUDA graph capture")
        _, _, tiler, cluster, use_2cta, mslots, _ = key
        PersistentDenseGemmKernel.kernel.set_name_prefix(
            PersistentDenseGemmKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
        )
        gemm = PersistentDenseGemmKernel(
            cutlass.Float32,
            use_2cta,
            tiler,
            cluster,
            use_tma_store=True,
            argmax_out=True,
            argmax_add_base=(mode == "base"),
            argmax_gumbel=(mode == "gumbel"),
            argmax_mslots=mslots,
        )
        max_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(cluster[0] * cluster[1])
        wrapper = {
            "argmax": gemm.wrapper_argmax,
            "base": gemm.wrapper_argmax_base,
            "gumbel": gemm.wrapper_argmax_gumbel,
        }[mode]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled = cute.compile(
            wrapper, *dims, *ptrs, max_clusters, stream, options="--opt-level 2"
        )
        _COMPILED_HEADS[key] = compiled
    return compiled


def _compile_mxfp8_head(
    mode: str,
    rows: int,
    n: int,
    device: torch.device,
    dims: tuple[Any, ...],
    ptrs: tuple[cute.Pointer, ...],
) -> tuple[Any, torch.Tensor, Any]:
    import cuda.bindings.driver as cuda

    from .dense_blockscaled_gemm_persistent import Sm100BlockScaledPersistentDenseGemmKernel

    key = _mxfp8_cache_key(mode, rows, n, device)
    entry = _COMPILED_HEADS.get(key)
    if entry is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Compile the MXFP8 fused argmax GEMM before CUDA graph capture")
        _, _, tiler, cluster, evict, wide64, mslots, _ = key
        alpha = torch.ones(1, dtype=torch.float32, device=device)
        alpha_cute = cute.runtime.from_dlpack(alpha)
        gemm = Sm100BlockScaledPersistentDenseGemmKernel(
            32,
            tiler,
            cluster,
            False,
            argmax_out=True,
            argmax_add_base=(mode == "base"),
            argmax_gumbel=(mode == "gumbel"),
            wide_argmax_epi=wide64,
            b_evict_first=evict,
            argmax_mslots=mslots,
        )
        max_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(cluster[0] * cluster[1])
        wrapper = {
            "argmax": gemm.wrapper_argmax,
            "base": gemm.wrapper_argmax_base,
            "gumbel": gemm.wrapper_argmax_gumbel,
        }[mode]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled = cute.compile(
            wrapper, *dims, 1, *ptrs, alpha_cute, max_clusters, stream, options="--opt-level 2"
        )
        entry = _COMPILED_HEADS[key] = (compiled, alpha, alpha_cute)
    return entry


def _ensure_bf16_aligned(x: torch.Tensor) -> torch.Tensor:
    if not x.is_contiguous() or x.data_ptr() % 16 != 0:
        return x.clone(memory_format=torch.contiguous_format)
    return x


def bf16_head_argmax_keys(
    x: torch.Tensor,
    weight: torch.Tensor,
    keys: torch.Tensor,
    *,
    valid_n: Optional[int] = None,
    vocab_offset: int = 0,
) -> torch.Tensor:
    """Fold greedy BF16 LM-head argmax keys into pre-zeroed ``keys`` ``[>=M]`` ``int64``."""
    import cuda.bindings.driver as cuda

    x = _ensure_bf16_aligned(x)
    rows, k = x.shape
    n = weight.shape[0] if valid_n is None else int(valid_n)
    if not supports_bf16_argmax_head(rows, n, k, x, weight, vocab_offset=vocab_offset):
        raise ValueError(
            f"Unsupported BF16 head argmax operands: x={tuple(x.shape)} {x.dtype}, "
            f"weight={tuple(weight.shape)} {weight.dtype}, valid_n={n}, vocab_offset={vocab_offset}"
        )
    _validate_keys_buf(keys, rows, x.device)
    dims = (cutlass.Int32(rows), cutlass.Int32(n), cutlass.Int32(k), cutlass.Int32(vocab_offset))
    ptrs = (
        _gmem_ptr(x, cutlass.BFloat16, 16),
        _gmem_ptr(weight, cutlass.BFloat16, 16),
        _gmem_ptr(keys, cutlass.Int64, 8),
    )
    with torch.cuda.device(x.device):
        compiled = _compile_bf16_head("argmax", rows, n, x.device, dims, ptrs)
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled(*dims, *ptrs, stream)
    return keys[:rows]


def bf16_head_argmax(
    x: torch.Tensor,
    weight: torch.Tensor,
    tokens: Optional[torch.Tensor] = None,
    *,
    valid_n: Optional[int] = None,
    vocab_offset: int = 0,
    keys: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact ``int64`` greedy tokens of ``bf16(x @ weight[:valid_n].T)`` with zero logits."""
    rows = x.shape[0]
    with _key_workspace(rows, x.device, keys) as key_buf:
        _validate_keys_buf(key_buf, rows, x.device)
        tokens_out = _prepare_tokens_out(tokens, rows, x.device, key_buf[:rows])
        bf16_head_argmax_keys(x, weight, key_buf, valid_n=valid_n, vocab_offset=vocab_offset)
        return argmax_tokens_from_keys(key_buf[:rows], tokens_out)


def bf16_head_gumbel_keys(
    x: torch.Tensor,
    weight: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    keys: torch.Tensor,
    *,
    valid_n: Optional[int] = None,
    vocab_offset: int = 0,
) -> torch.Tensor:
    """Fold Block-32 Gumbel-Max BF16 keys into pre-zeroed ``keys`` ``[>=M]`` ``int64``.

    Exact in distribution, not stream-compatible with ``VocabShardedSampler`` (``_gumbel_scores``),
    ``GroupShardedVerify`` (``_row_uniform``), or stock ``_sample_from_logits``. Keys store
    log2-unit Block-32 scores and must never be max-combined with natural-log per-entry
    ``_gumbel_scores`` keys from a fallback rank.
    """
    import cuda.bindings.driver as cuda

    x = _ensure_bf16_aligned(x)
    rows, k = x.shape
    n = weight.shape[0] if valid_n is None else int(valid_n)
    if (
        not supports_bf16_argmax_head(rows, n, k, x, weight, vocab_offset=vocab_offset)
        or temperatures.dtype != torch.float32
        or seeds.dtype != torch.int64
        or offsets.dtype != torch.int64
        or not (temperatures.is_contiguous() and seeds.is_contiguous() and offsets.is_contiguous())
        or temperatures.device != x.device
        or seeds.device != x.device
        or offsets.device != x.device
        or min(temperatures.numel(), seeds.numel(), offsets.numel()) < rows
    ):
        raise ValueError(
            f"Unsupported BF16 head Gumbel operands: x={tuple(x.shape)} {x.dtype}, "
            f"weight={tuple(weight.shape)} {weight.dtype}, valid_n={n}, vocab_offset={vocab_offset}"
        )
    _validate_keys_buf(keys, rows, x.device)
    dims = (cutlass.Int32(rows), cutlass.Int32(n), cutlass.Int32(k), cutlass.Int32(vocab_offset))
    ptrs = (
        _gmem_ptr(x, cutlass.BFloat16, 16),
        _gmem_ptr(weight, cutlass.BFloat16, 16),
        _gmem_ptr(keys, cutlass.Int64, 8),
        _gmem_ptr(temperatures, cutlass.Float32, 4),
        _gmem_ptr(seeds, cutlass.Int64, 8),
        _gmem_ptr(offsets, cutlass.Int64, 8),
    )
    with torch.cuda.device(x.device):
        compiled = _compile_bf16_head("gumbel", rows, n, x.device, dims, ptrs)
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled(*dims, *ptrs, stream)
    return keys[:rows]


def bf16_head_gumbel(
    x: torch.Tensor,
    weight: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    tokens: Optional[torch.Tensor] = None,
    *,
    valid_n: Optional[int] = None,
    vocab_offset: int = 0,
    keys: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sample ``int64`` tokens from ``softmax(bf16(x @ weight[:valid_n].T) / T)`` via Block-32 Gumbel-Max.

    Exact in distribution, not stream-compatible with ``VocabShardedSampler`` (``_gumbel_scores``),
    ``GroupShardedVerify`` (``_row_uniform``), or stock ``_sample_from_logits``; a fallback step
    draws a different token for the same ``(seed, offset)`` (intended for unseeded rows).
    """
    rows = x.shape[0]
    with _key_workspace(rows, x.device, keys) as key_buf:
        _validate_keys_buf(key_buf, rows, x.device)
        tokens_out = _prepare_tokens_out(tokens, rows, x.device, key_buf[:rows])
        bf16_head_gumbel_keys(
            x,
            weight,
            temperatures,
            seeds,
            offsets,
            key_buf,
            valid_n=valid_n,
            vocab_offset=vocab_offset,
        )
        return argmax_tokens_from_keys(key_buf[:rows], tokens_out)


def bf16_head_argmax_add_base(
    x: torch.Tensor,
    weight: torch.Tensor,
    base: torch.Tensor,
    tokens: Optional[torch.Tensor] = None,
    *,
    valid_n: Optional[int] = None,
    vocab_offset: int = 0,
    keys: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact ``int64`` ``argmax(base + bf16(x @ weight[:valid_n].T))`` with zero logits."""
    import cuda.bindings.driver as cuda

    x = _ensure_bf16_aligned(x)
    rows, k = x.shape
    n = weight.shape[0] if valid_n is None else int(valid_n)
    if (
        not supports_bf16_argmax_head(rows, n, k, x, weight, vocab_offset=vocab_offset)
        or base.dim() != 2
        or base.dtype != torch.bfloat16
        or base.device != x.device
        or base.shape[0] != rows
        or base.shape[1] < n
        or base.stride(1) != 1
    ):
        raise ValueError(
            f"Unsupported BF16 head add-base operands: x={tuple(x.shape)}, "
            f"weight={tuple(weight.shape)}, base={tuple(base.shape)} {base.dtype}, valid_n={n}"
        )
    with _key_workspace(rows, x.device, keys) as key_buf:
        _validate_keys_buf(key_buf, rows, x.device)
        tokens_out = _prepare_tokens_out(tokens, rows, x.device, key_buf[:rows])
        dims = (
            cutlass.Int32(rows),
            cutlass.Int32(n),
            cutlass.Int32(k),
            cutlass.Int64(base.stride(0)),
            cutlass.Int32(vocab_offset),
        )
        ptrs = (
            _gmem_ptr(x, cutlass.BFloat16, 16),
            _gmem_ptr(weight, cutlass.BFloat16, 16),
            _gmem_ptr(base, cutlass.BFloat16, 2),
            _gmem_ptr(key_buf, cutlass.Int64, 8),
        )
        with torch.cuda.device(x.device):
            compiled = _compile_bf16_head("base", rows, n, x.device, dims, ptrs)
            stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            compiled(*dims, *ptrs, stream)
        return argmax_tokens_from_keys(key_buf[:rows], tokens_out)


def _validate_mxfp8_scales(
    rows: int,
    weight_rows: int,
    k: int,
    act_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    device: torch.device,
) -> tuple[int, int, int]:
    sf_m, sf_n, sf_k = _pad(rows, 128) // 128, _pad(weight_rows, 128) // 128, _pad(k // 32, 4) // 4
    valid_dtypes = (torch.uint8, torch.float8_e8m0fnu)
    if (
        act_scale.dtype not in valid_dtypes
        or weight_scale.dtype not in valid_dtypes
        or not (act_scale.is_contiguous() and weight_scale.is_contiguous())
        or act_scale.device != device
        or weight_scale.device != device
        or act_scale.data_ptr() % 16 != 0
        or weight_scale.data_ptr() % 16 != 0
        or act_scale.numel() < sf_m * 128 * sf_k * 4
        or weight_scale.numel() < sf_n * 128 * sf_k * 4
    ):
        raise ValueError(
            f"Unsupported MXFP8 scale tensors: act_scale={tuple(act_scale.shape)} "
            f"{act_scale.dtype}, weight_scale={tuple(weight_scale.shape)} {weight_scale.dtype}"
        )
    return sf_m, sf_n, sf_k


def mxfp8_head_argmax_keys(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    keys: torch.Tensor,
    *,
    valid_n: Optional[int] = None,
    vocab_offset: int = 0,
) -> torch.Tensor:
    """Fold greedy MXFP8 LM-head argmax keys into pre-zeroed ``keys`` ``[>=M]`` ``int64``."""
    import cuda.bindings.driver as cuda

    rows, k = act.shape
    n = weight.shape[0] if valid_n is None else int(valid_n)
    if not supports_mxfp8_argmax_head(rows, n, k, act, weight, vocab_offset=vocab_offset):
        raise ValueError(
            f"Unsupported MXFP8 head argmax operands: act={tuple(act.shape)} {act.dtype}, "
            f"weight={tuple(weight.shape)} {weight.dtype}, valid_n={n}, vocab_offset={vocab_offset}"
        )
    _validate_keys_buf(keys, rows, act.device)
    sf_m, sf_n, sf_k = _validate_mxfp8_scales(
        rows, weight.shape[0], k, act_scale, weight_scale, act.device
    )
    dims = (rows, n, k, sf_m, sf_n, sf_k, cutlass.Int32(vocab_offset))
    ptrs = (
        _gmem_ptr(act, cutlass.Float8E4M3FN, 32),
        _gmem_ptr(weight, cutlass.Float8E4M3FN, 32),
        _gmem_ptr(act_scale, cutlass.Float8E8M0FNU, 16),
        _gmem_ptr(weight_scale, cutlass.Float8E8M0FNU, 16),
        _gmem_ptr(keys, cutlass.Int64, 8),
    )
    with torch.cuda.device(act.device):
        compiled, _, alpha_cute = _compile_mxfp8_head("argmax", rows, n, act.device, dims, ptrs)
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled(*dims, *ptrs, alpha_cute, stream)
    return keys[:rows]


def mxfp8_head_argmax(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    tokens: Optional[torch.Tensor] = None,
    *,
    valid_n: Optional[int] = None,
    vocab_offset: int = 0,
    keys: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact ``int64`` greedy tokens of an MXFP8 LM head with zero logits writeback."""
    rows = act.shape[0]
    with _key_workspace(rows, act.device, keys) as key_buf:
        _validate_keys_buf(key_buf, rows, act.device)
        tokens_out = _prepare_tokens_out(tokens, rows, act.device, key_buf[:rows])
        mxfp8_head_argmax_keys(
            act,
            act_scale,
            weight,
            weight_scale,
            key_buf,
            valid_n=valid_n,
            vocab_offset=vocab_offset,
        )
        return argmax_tokens_from_keys(key_buf[:rows], tokens_out)


def mxfp8_head_gumbel_keys(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    keys: torch.Tensor,
    *,
    valid_n: Optional[int] = None,
    vocab_offset: int = 0,
) -> torch.Tensor:
    """Fold Block-32/64 Gumbel-Max MXFP8 keys into pre-zeroed ``keys`` ``[>=M]`` ``int64``.

    Exact in distribution, not stream-compatible with ``VocabShardedSampler`` (``_gumbel_scores``),
    ``GroupShardedVerify`` (``_row_uniform``), or stock ``_sample_from_logits``. Block width is 64
    when ``valid_n % 64 == 0`` and 32 otherwise. Keys store log2-unit block scores and must never
    be max-combined with natural-log per-entry ``_gumbel_scores`` keys (e.g. from a fallback rank)
    or across shards using different block widths.
    """
    import cuda.bindings.driver as cuda

    rows, k = act.shape
    n = weight.shape[0] if valid_n is None else int(valid_n)
    if (
        not supports_mxfp8_argmax_head(rows, n, k, act, weight, vocab_offset=vocab_offset)
        or temperatures.dtype != torch.float32
        or seeds.dtype != torch.int64
        or offsets.dtype != torch.int64
        or not (temperatures.is_contiguous() and seeds.is_contiguous() and offsets.is_contiguous())
        or temperatures.device != act.device
        or seeds.device != act.device
        or offsets.device != act.device
        or min(temperatures.numel(), seeds.numel(), offsets.numel()) < rows
    ):
        raise ValueError(
            f"Unsupported MXFP8 head Gumbel operands: act={tuple(act.shape)} {act.dtype}, "
            f"weight={tuple(weight.shape)} {weight.dtype}, valid_n={n}, vocab_offset={vocab_offset}"
        )
    _validate_keys_buf(keys, rows, act.device)
    sf_m, sf_n, sf_k = _validate_mxfp8_scales(
        rows, weight.shape[0], k, act_scale, weight_scale, act.device
    )
    dims = (rows, n, k, sf_m, sf_n, sf_k, cutlass.Int32(vocab_offset))
    ptrs = (
        _gmem_ptr(act, cutlass.Float8E4M3FN, 32),
        _gmem_ptr(weight, cutlass.Float8E4M3FN, 32),
        _gmem_ptr(act_scale, cutlass.Float8E8M0FNU, 16),
        _gmem_ptr(weight_scale, cutlass.Float8E8M0FNU, 16),
        _gmem_ptr(keys, cutlass.Int64, 8),
        _gmem_ptr(temperatures, cutlass.Float32, 4),
        _gmem_ptr(seeds, cutlass.Int64, 8),
        _gmem_ptr(offsets, cutlass.Int64, 8),
    )
    with torch.cuda.device(act.device):
        compiled, _, alpha_cute = _compile_mxfp8_head("gumbel", rows, n, act.device, dims, ptrs)
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        compiled(*dims, *ptrs, alpha_cute, stream)
    return keys[:rows]


def mxfp8_head_gumbel(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    temperatures: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    tokens: Optional[torch.Tensor] = None,
    *,
    valid_n: Optional[int] = None,
    vocab_offset: int = 0,
    keys: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sample ``int64`` tokens from an MXFP8 LM head via Block-32/64 Gumbel-Max.

    Exact in distribution, not stream-compatible with ``VocabShardedSampler`` (``_gumbel_scores``),
    ``GroupShardedVerify`` (``_row_uniform``), or stock ``_sample_from_logits``; block width is 64
    when ``valid_n % 64 == 0`` and 32 otherwise, so a fallback step or different shard width draws
    a different token for the same ``(seed, offset)`` (intended for unseeded rows).
    """
    rows = act.shape[0]
    with _key_workspace(rows, act.device, keys) as key_buf:
        _validate_keys_buf(key_buf, rows, act.device)
        tokens_out = _prepare_tokens_out(tokens, rows, act.device, key_buf[:rows])
        mxfp8_head_gumbel_keys(
            act,
            act_scale,
            weight,
            weight_scale,
            temperatures,
            seeds,
            offsets,
            key_buf,
            valid_n=valid_n,
            vocab_offset=vocab_offset,
        )
        return argmax_tokens_from_keys(key_buf[:rows], tokens_out)


def mxfp8_head_argmax_add_base(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    base: torch.Tensor,
    tokens: Optional[torch.Tensor] = None,
    *,
    valid_n: Optional[int] = None,
    vocab_offset: int = 0,
    keys: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact ``int64`` ``argmax(base + bf16(mxfp8_gemm))`` with zero logits writeback."""
    import cuda.bindings.driver as cuda

    rows, k = act.shape
    n = weight.shape[0] if valid_n is None else int(valid_n)
    if (
        not supports_mxfp8_argmax_head(rows, n, k, act, weight, vocab_offset=vocab_offset)
        or base.dim() != 2
        or base.dtype != torch.bfloat16
        or base.device != act.device
        or base.shape[0] != rows
        or base.shape[1] < n
        or base.stride(1) != 1
    ):
        raise ValueError(
            f"Unsupported MXFP8 head add-base operands: act={tuple(act.shape)}, "
            f"weight={tuple(weight.shape)}, base={tuple(base.shape)} {base.dtype}, valid_n={n}"
        )
    sf_m, sf_n, sf_k = _validate_mxfp8_scales(
        rows, weight.shape[0], k, act_scale, weight_scale, act.device
    )
    with _key_workspace(rows, act.device, keys) as key_buf:
        _validate_keys_buf(key_buf, rows, act.device)
        tokens_out = _prepare_tokens_out(tokens, rows, act.device, key_buf[:rows])
        dims = (
            rows,
            n,
            k,
            sf_m,
            sf_n,
            sf_k,
            cutlass.Int64(base.stride(0)),
            cutlass.Int32(vocab_offset),
        )
        ptrs = (
            _gmem_ptr(act, cutlass.Float8E4M3FN, 32),
            _gmem_ptr(weight, cutlass.Float8E4M3FN, 32),
            _gmem_ptr(act_scale, cutlass.Float8E8M0FNU, 16),
            _gmem_ptr(weight_scale, cutlass.Float8E8M0FNU, 16),
            _gmem_ptr(base, cutlass.BFloat16, 2),
            _gmem_ptr(key_buf, cutlass.Int64, 8),
        )
        with torch.cuda.device(act.device):
            compiled, _, alpha_cute = _compile_mxfp8_head("base", rows, n, act.device, dims, ptrs)
            stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
            compiled(*dims, *ptrs, alpha_cute, stream)
        return argmax_tokens_from_keys(key_buf[:rows], tokens_out)
