# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Low-M MXFP8 GEMM for decode rows (M <= 64) on SM100-family GPUs (SM100 / SM103 / SM107).

``out[M, N] (bf16) = dequant(xq, xsf)[M, K] @ dequant(w, wsf)[N, K]^T`` with both operands MXFP8: E4M3 codes and
one UE8M0 exponent per 1x32 block, the scales in the 128x4-swizzled layout of ``mxfp8_quantize(t, True)``
(``xsf`` is the scale buffer of the activation's rows, whole 128-row tiles; ``wsf`` the weight's).

Structure (swap-AB): the weight is the UMMA A operand (128 weight rows a CTA, ``MMA_M``), the tokens the UMMA B
operand (``mma_n`` = M padded to 8 / 16 / 32 / 64); ``tcgen05.mma.kind::mxf8f6f4.block_scale`` with SFA = the weight
scales and SFB = the activation scales of each 128-wide K tile. A cluster of ``split_k`` CTAs splits a 128-row weight
tile's K tiles; the partials meet in a fixed order (each rank owns 4-token chunks ``c % split_k == rank`` and adds its
own partial, then the peers' in rank order), so the output is deterministic.

Warp roles: warp 0 streams the weight ring and the weight scales of every K tile of the CTA (the weights never depend
on the previous kernel, so it releases the dependent grid at once and starts before ``griddepcontrol.wait``: the
programmatic head start); warp 1 issues the MMAs (and copies each K tile's scales into tensor memory before its
MMAs); warp 2 loads the activation tiles after ``griddepcontrol.wait``; warp 3 loads the activation scales of each K
tile after it; warps 4-7 run the epilogue (TMEM -> registers -> split-K partials pushed with ``st.async`` into the
owner's dead weight ring -> token-major staging -> 16-byte BF16 stores).

Tensor-memory weight staging (``LowMMxTactic.tmem_tiles`` = ``t > 0``): the MMA warp copies the first ``t`` weight K
tiles of its slice from the ring into tensor memory (``tcgen05.cp`` 128x256b) as they land and releases their ring
stages, so the weight warp refills them before ``griddepcontrol.wait``; their MMAs read A from tensor memory in the
same K-tile and K-block order as the ring MMAs (the same bits as the unstaged kernel).

Numerics: the MMA is the block-scaled tensor-core MMA of FlashInfer's CuTe DSL MXFP8 GEMM; split-K changes the FP32
summation order (partials of disjoint K ranges added in rank order), so the output is not bitwise a full-K GEMM's.
"""

from __future__ import annotations

import dataclasses
import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.megamoe.mxfp8_rows import (
    _abs_f32,
    _e4m3x2,
    _f32_from_bits,
    _ue8m0_rp,
    rcp_approx_ftz,
)

#: K extent of one pipeline stage (one 128x128 E4M3 weight tile, four scale blocks).
CTA_K = 128
#: Weight rows per CTA tile (UMMA M).
MMA_M = 128
#: MXFP8 scale vector length.
SF_VEC = 32
#: Bytes of one 128-row x 4-block scale tile in the 128x4-swizzled layout (one K tile of 128 rows).
SF_TILE_BYTES = 512
#: Token tiles (UMMA N); M is padded up to one of these.
SUPPORTED_MMA_N = (8, 16, 32, 64)
#: Largest M.
MAX_M = SUPPORTED_MMA_N[-1]

_TMA_WARP = 0
_MMA_WARP = 1
_X_WARP = 2
_SF_WARP = 3
_EPI_WARP0 = 4
_THREADS = 256
_EPI_BARRIER_ID = 3
_TMEM_COLS = 128
_SF_TMEM_COLS = 16
#: L2 eviction hint for the streamed weight (CacheHintSm90::EVICT_FIRST).
_EVICT_FIRST = 0x12F0000000000000
_SMEM_CAPACITY = utils.get_smem_capacity_in_bytes("sm_100")
#: First tensor-memory column of the staged weight tiles (the accumulator and the scale-factor slots use the columns
#: below it).
_A_TMEM_COL0 = _TMEM_COLS
#: Tensor-memory columns of one staged 128 x 128 E4M3 weight tile (four codes per column).
_A_TMEM_TILE_COLS = CTA_K // 4
_TMEM_MAX_COLS = 512
#: Most weight K tiles that fit in tensor memory next to the accumulator and scale factors.
MAX_TMEM_TILES = (_TMEM_MAX_COLS - _A_TMEM_COL0) // _A_TMEM_TILE_COLS
#: Upper 32 bits of the shared-memory matrix descriptor of a 128B-swizzled K-major weight stage (stride between 8-row
#: groups 1024 B, descriptor version 1, 128-byte swizzle), the source of ``tcgen05.cp``; the lower word is the 16-byte
#: start address with a leading offset of one.
_A_DESC_HI = 0x40004040
_A_DESC_LO_LBO = 0x10000
#: Shared memory of a staged CTA (:func:`staged_tactic`): room for a small predecessor CTA on the same SM.
STAGED_SMEM_BYTES = 220 * 1024
#: Weight-ring depth :func:`default_tactic` keeps before it shortens the activation ring.
_MIN_A_STAGES = 6
#: Epilogue kinds (``LowMMxTactic.epi``): the plain BF16 output; NORM_FOLD (the output, plus the residual add +
#: RMSNorm hand-off of the next norm without its row scale, see :func:`run_fold`); ROW_RSTD (each output row scaled
#: by the RMSNorm row scale of a NORM_FOLD producer's partials, see :func:`run_rstd`).
EPI_PLAIN, EPI_NORM_FOLD, EPI_ROW_RSTD = 0, 1, 2
#: NORM_FOLD adds no shared memory (it runs on the staged output tile, so the tactic keeps its weight stages).
#: ROW_RSTD: one FP32 row scale a token (64 tokens) of its own (the ring is live while it is computed).
_RSTD_SMEM_BYTES = 64 * 4 + 16


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align_up(a: int, b: int) -> int:
    return _ceil_div(a, b) * b


# ---------------------------------------------------------------------------
# PTX helpers
# ---------------------------------------------------------------------------


def _asm(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _iv(value, *, loc=None, ip=None):
    return Int32(value).ir_value(loc=loc, ip=ip)


@dsl_user_op
def _lds_v4_b32(addr, *, loc=None, ip=None):
    """Load 16 bytes from shared memory as four 32-bit words."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(addr, loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _lds_v4_f32(addr, *, loc=None, ip=None):
    """Load four FP32 values from shared memory."""
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_iv(addr, loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _sts_u16(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
        "st.shared.u16 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_v4_b32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)] + [_iv(v, loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _f32_to_bf16_bits(value, *, loc=None, ip=None):
    """Round-to-nearest-even FP32 -> BF16, returned in the low 16 bits of an Int32."""
    return Int32(
        _asm(
            T.i32(),
            [cutlass.Float32(value).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b16 h;\ncvt.rn.bf16.f32 h, $1;\ncvt.u32.u16 $0, h;\n}",
            "=r,f",
            loc=loc,
            ip=ip,
        )
    )


def _pure(res, operands, text, constraints, *, loc=None, ip=None):
    """Inline asm without side effects (register-only arithmetic the compiler may schedule freely)."""
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bf16_round(value, *, loc=None, ip=None):
    """Round-to-nearest-even FP32 -> BF16 bits in the low 16 bits of an Int32 (no side effects)."""
    return Int32(
        _pure(
            T.i32(),
            [cutlass.Float32(value).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b16 h;\ncvt.rn.bf16.f32 h, $1;\ncvt.u32.u16 $0, h;\n}",
            "=r,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16_value(bits, *, loc=None, ip=None):
    """The FP32 value of the BF16 bits in the low 16 bits of an Int32 (no side effects)."""
    return cutlass.Float32(
        _pure(
            T.f32(),
            [_iv(bits, loc=loc, ip=ip)],
            "{\n.reg .b32 t;\nshl.b32 t, $1, 16;\nmov.b32 $0, t;\n}",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_bf16x2(lo, hi, *, loc=None, ip=None):
    """bf16(lo) in the low and bf16(hi) in the high 16 bits (RN; no side effects)."""
    return Int32(
        _pure(
            T.i32(),
            [
                cutlass.Float32(hi).ir_value(loc=loc, ip=ip),
                cutlass.Float32(lo).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16_hi_value(word, *, loc=None, ip=None):
    """The FP32 value of the BF16 in the high 16 bits of a word (no side effects)."""
    return cutlass.Float32(
        _pure(
            T.f32(),
            [_iv(word, loc=loc, ip=ip)],
            "{\n.reg .b32 t;\nand.b32 t, $1, 0xFFFF0000;\nmov.b32 $0, t;\n}",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldg_v4_b32(addr, *, loc=None, ip=None):
    """Load 16 bytes from global memory as four 32-bit words."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _stg_v2_b32(addr, v0, v1, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), _iv(v0, loc=loc, ip=ip), _iv(v1, loc=loc, ip=ip)],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_u16(addr, *, loc=None, ip=None):
    """Load 2 bytes from global memory into the low 16 bits of an Int32."""
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b16 h;\nld.global.b16 h, [$1];\ncvt.u32.u16 $0, h;\n}",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldg_f32(addr, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _stg_u16(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
        "{\n.reg .b16 h;\ncvt.u16.u32 h, $1;\nst.global.b16 [$0], h;\n}",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_u8(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
        "st.global.u8 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_f32(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), cutlass.Float32(value).ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_f32(addr, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            T.f32(),
            [_iv(addr, loc=loc, ip=ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sts_f32(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), cutlass.Float32(value).ir_value(loc=loc, ip=ip)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bulk_load_g2s(dst_smem, src_gmem, nbytes, mbar, *, loc=None, ip=None):
    """Bulk-copy ``nbytes`` from global memory into local shared memory, crediting ``mbar``."""
    _asm(
        None,
        [
            _iv(dst_smem, loc=loc, ip=ip),
            Int64(src_gmem).ir_value(loc=loc, ip=ip),
            _iv(nbytes, loc=loc, ip=ip),
            _iv(mbar, loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _prefetch_l2(src_gmem, nbytes, *, loc=None, ip=None):
    """L2 prefetch hint of ``nbytes`` (a multiple of 16) from global memory; no data reaches the issuing CTA."""
    _asm(
        None,
        [Int64(src_gmem).ir_value(loc=loc, ip=ip), _iv(nbytes, loc=loc, ip=ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_async_v4_f32(local_addr, v0, v1, v2, v3, local_mbar, peer, *, loc=None, ip=None):
    """Store four FP32 values into a peer CTA's shared memory, crediting its mbarrier."""
    _asm(
        None,
        [
            _iv(local_addr, loc=loc, ip=ip),
            *(cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)),
            _iv(local_mbar, loc=loc, ip=ip),
            _iv(peer, loc=loc, ip=ip),
        ],
        "{\n"
        ".reg .b32 ra, rb;\n"
        "mapa.shared::cluster.u32 ra, $0, $6;\n"
        "mapa.shared::cluster.u32 rb, $5, $6;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [ra], {$1, $2, $3, $4}, [rb];\n"
        "}",
        "r,f,f,f,f,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_arrive_remote(local_mbar, peer, *, loc=None, ip=None):
    """Relaxed arrive on the mbarrier at the same shared-memory offset in a peer CTA."""
    _asm(
        None,
        [_iv(local_mbar, loc=loc, ip=ip), _iv(peer, loc=loc, ip=ip)],
        "{\n"
        ".reg .b32 rb;\n"
        "mapa.shared::cluster.u32 rb, $0, $1;\n"
        "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [rb];\n"
        "}",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _griddepcontrol_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _griddepcontrol_launch_dependents(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.launch_dependents;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _tmem_cp_128x256b(taddr, smem_addr, *, loc=None, ip=None):
    """``tcgen05.cp`` of 128 rows x 32 bytes (one K block of E4M3 codes) of the 128B-swizzled K-major tile at shared
    address ``smem_addr`` into eight tensor-memory columns at ``taddr`` (row r -> lane r)."""
    _asm(
        None,
        [_iv(taddr, loc=loc, ip=ip), _iv(smem_addr, loc=loc, ip=ip)],
        "{\n"
        ".reg .b32 lo, hi;\n"
        ".reg .b64 desc;\n"
        "shr.u32 lo, $1, 4;\n"
        "and.b32 lo, lo, 0x3FFF;\n"
        f"or.b32 lo, lo, {_A_DESC_LO_LBO};\n"
        f"mov.b32 hi, {_A_DESC_HI};\n"
        "mov.b64 desc, {lo, hi};\n"
        "tcgen05.cp.cta_group::1.128x256b [$0], desc;\n"
        "}",
        "r,r",
        loc=loc,
        ip=ip,
    )


def _s2t_partition_sf(sSF: cute.Tensor, tSF: cute.Tensor):
    """S2T (shared -> tensor memory) copy of a scale-factor operand, partitioned for one thread."""
    tCsSF_compact = cute.filter_zeros(sSF)
    tCtSF_compact = cute.filter_zeros(tSF)
    copy_atom = cute.make_copy_atom(
        tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), cutlass.Float8E8M0FNU
    )
    tiled_copy = tcgen05.make_s2t_copy(copy_atom, tCtSF_compact)
    thr_copy = tiled_copy.get_slice(0)
    tCsSF_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy, thr_copy.partition_S(tCsSF_compact))
    tCtSF_s2t = thr_copy.partition_D(tCtSF_compact)
    return tiled_copy, tCsSF_s2t, tCtSF_s2t


# ---------------------------------------------------------------------------
# Tactics
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class LowMMxTactic:
    """``mma_n`` padded tokens, cluster ``split_k``, weight ring ``a_stages`` and activation ring ``b_stages``;
    ``tmem_tiles``: the first weight K tiles of the slice staged in tensor memory (0: none); ``late_trigger``: with PDL,
    release the dependent grid after the epilogue's last store instead of when the weight warp starts (the dependent
    grid's CTAs then do not launch while this grid streams; the output is the same); ``epi`` the epilogue kind
    (EPI_PLAIN, EPI_NORM_FOLD, EPI_ROW_RSTD) and ``eps`` the RMSNorm epsilon of EPI_ROW_RSTD."""

    mma_n: int
    split_k: int
    a_stages: int
    b_stages: int
    tmem_tiles: int = 0
    late_trigger: bool = False
    l2_prefetch: bool = False
    epi: int = EPI_PLAIN
    eps: float = 0.0


def _mailbox_bytes(t: LowMMxTactic) -> int:
    if t.split_k == 1:
        return 0
    return (t.split_k - 1) * _ceil_div(t.mma_n // 4, t.split_k) * MMA_M * 16


def smem_bytes(n: int, k: int, t: LowMMxTactic) -> int:
    """Conservative host-side mirror of the kernel's shared-memory footprint."""
    kt_max = _ceil_div(k // CTA_K, t.split_k)
    a_st = min(t.a_stages, kt_max)
    b_st = min(t.b_stages, kt_max)
    total = 8 * (2 * (a_st + b_st) + 6) + 4
    total = _align_up(total, 1024) + max(a_st * MMA_M * CTA_K, _mailbox_bytes(t))
    total = _align_up(total, 1024) + max(b_st * t.mma_n * CTA_K, t.mma_n * MMA_M * 2)
    total = _align_up(total, 128) + kt_max * SF_TILE_BYTES  # SFA: every K tile of the slice
    total = _align_up(total, 128) + b_st * SF_TILE_BYTES
    if t.epi == EPI_ROW_RSTD:
        total += _RSTD_SMEM_BYTES
    return total + 1024


def validate_tactic(n: int, k: int, t: LowMMxTactic) -> None:
    if t.mma_n not in SUPPORTED_MMA_N:
        raise ValueError(f"mma_n must be one of {SUPPORTED_MMA_N}, got {t.mma_n}")
    if n % MMA_M or k % CTA_K:
        raise ValueError(f"N={n} must be a multiple of {MMA_M} and K={k} of {CTA_K}")
    if not 1 <= t.split_k <= min(16, k // CTA_K):
        raise ValueError(f"split_k={t.split_k} invalid for K={k}")
    if t.a_stages < 1 or t.b_stages < 1:
        raise ValueError("a_stages and b_stages must be >= 1")
    if t.epi not in (EPI_PLAIN, EPI_NORM_FOLD, EPI_ROW_RSTD):
        raise ValueError(f"epi={t.epi} invalid")
    if t.epi == EPI_ROW_RSTD and not t.eps > 0.0:
        raise ValueError(f"EPI_ROW_RSTD needs eps > 0, got {t.eps}")
    # Every rank of the cluster owns at least k // CTA_K // split_k K tiles; the staged tiles must be K tiles of
    # every rank.
    if not 0 <= t.tmem_tiles <= min(MAX_TMEM_TILES, (k // CTA_K) // t.split_k):
        raise ValueError(f"tmem_tiles={t.tmem_tiles} invalid for K={k}, split_k={t.split_k}")
    need = smem_bytes(n, k, t)
    if need > _SMEM_CAPACITY:
        raise ValueError(f"tactic {t} needs {need} B of shared memory > {_SMEM_CAPACITY} B")


def tmem_alloc_cols(t: LowMMxTactic) -> int:
    """Tensor-memory columns a CTA of tactic ``t`` allocates (a power of two)."""
    need = _A_TMEM_COL0 + t.tmem_tiles * _A_TMEM_TILE_COLS
    cols = _TMEM_COLS
    while cols < need:
        cols *= 2
    return cols


def mma_n_for(m: int) -> int:
    for mma_n in SUPPORTED_MMA_N:
        if m <= mma_n:
            return mma_n
    raise ValueError(f"M={m} exceeds {MAX_M}")


@functools.cache
def _num_sms() -> int:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


@functools.cache
def _max_active_clusters(cluster_size: int) -> int:
    return utils.HardwareInfo().get_max_active_clusters(cluster_size)


def heuristic_split(n: int, k: int) -> int:
    """Largest cluster split-K that still runs every cluster in a single wave."""
    kt_total = k // CTA_K
    n_tiles = _ceil_div(n, MMA_M)
    best, split = 0, 1
    for s in range(1, min(8, kt_total) + 1):
        if n_tiles > _max_active_clusters(s) or n_tiles * s > _num_sms():
            continue
        if s > 1 and kt_total // s < 3:
            continue
        if n_tiles * s > best:
            best, split = n_tiles * s, s
    return split


@functools.cache
def default_tactic(m: int, n: int, k: int, split_k: int = 0) -> LowMMxTactic:
    """``mma_n`` for ``m``, cluster split-K (``split_k``, or :func:`heuristic_split` for 0) and the deepest weight
    ring that fits next to the activation ring. The activation ring holds every K tile of the CTA unless that leaves
    fewer than ``_MIN_A_STAGES`` weight stages; then it is the deepest ring that does."""
    mma_n = mma_n_for(m)
    split = split_k or heuristic_split(n, k)
    kt_max = _ceil_div(k // CTA_K, split)
    best = None
    for b_stages in range(kt_max, 0, -1):
        t = LowMMxTactic(mma_n=mma_n, split_k=split, a_stages=1, b_stages=b_stages)
        fits = [
            a
            for a in range(1, kt_max + 1)
            if smem_bytes(n, k, dataclasses.replace(t, a_stages=a)) <= _SMEM_CAPACITY
        ]
        if fits:
            t = dataclasses.replace(t, a_stages=max(fits))
            best = best or t
            if t.a_stages >= min(_MIN_A_STAGES, kt_max):
                return t
    if best is None:
        raise ValueError(f"no tactic fits for M={m}, N={n}, K={k}, split_k={split}")
    return best


#: Activation-ring depth of :func:`deep_ring_tactic` (the activation tiles are small and come from L2).
DEEP_RING_B_STAGES = 4


@functools.cache
def deep_ring_tactic(m: int, n: int, k: int, late_trigger: bool = True) -> LowMMxTactic:
    """Split-K 1 (one FP32 accumulator over K in MMA order: bit for bit FlashInfer's CuTe DSL GEMM) with the deepest
    unstaged weight ring next to a :data:`DEEP_RING_B_STAGES`-stage activation ring. :func:`default_tactic` at split-K 1
    keeps every activation K tile and leaves the weight ring a few stages (too few bytes in flight for one CTA per 128
    weight rows); this keeps the weight ring as deep as the shared memory allows, and the whole ring is issued before
    ``griddepcontrol.wait``. ``late_trigger`` (default): the dependent grid is released after the last store."""
    mma_n = mma_n_for(m)
    kt = k // CTA_K
    b_stages = min(DEEP_RING_B_STAGES, kt)
    fits = [
        a
        for a in range(1, kt + 1)
        if smem_bytes(n, k, LowMMxTactic(mma_n, 1, a, b_stages)) <= _SMEM_CAPACITY
    ]
    if not fits:
        raise ValueError(f"no deep-ring tactic fits for M={m}, N={n}, K={k}")
    tactic = LowMMxTactic(
        mma_n=mma_n, split_k=1, a_stages=max(fits), b_stages=b_stages, late_trigger=late_trigger
    )
    validate_tactic(n, k, tactic)
    return tactic


@functools.cache
def staged_tactic(m: int, n: int, k: int, split_k: int = 0) -> LowMMxTactic:
    """:func:`default_tactic`'s ``mma_n``, split-K and activation ring (so the same bits) with the weight ring cut to
    :data:`STAGED_SMEM_BYTES` and as many weight K tiles staged in tensor memory as the ring cannot hold."""
    base = default_tactic(m, n, k, split_k)
    kt_max = _ceil_div(k // CTA_K, base.split_k)
    budget = min(STAGED_SMEM_BYTES, _SMEM_CAPACITY)
    a_stages = base.a_stages
    while a_stages > 1 and smem_bytes(n, k, dataclasses.replace(base, a_stages=a_stages)) > budget:
        a_stages -= 1
    tiles = min(max(kt_max - a_stages, 0), MAX_TMEM_TILES, (k // CTA_K) // base.split_k)
    tactic = dataclasses.replace(base, a_stages=a_stages, tmem_tiles=tiles)
    validate_tactic(n, k, tactic)
    return tactic


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------


class LowMMxGemmKernel:
    """Swap-AB MXFP8 x MXFP8 GEMM on an upstream-quantized activation (``M <= 64``), cluster split-K."""

    def __init__(self, n: int, k: int, tactic: LowMMxTactic, use_pdl: bool):
        validate_tactic(n, k, tactic)
        self.n = n
        self.k = k
        self.mma_n = tactic.mma_n
        self.split_k = tactic.split_k
        self.kt_total = k // CTA_K
        self.kt_max = _ceil_div(self.kt_total, self.split_k)
        self.a_stages = min(tactic.a_stages, self.kt_max)
        self.b_stages = min(tactic.b_stages, self.kt_max)
        self.n_tiles = n // MMA_M
        self.use_pdl = use_pdl
        self.mma_tiler = (MMA_M, self.mma_n, CTA_K)
        self.a_stage_bytes = MMA_M * CTA_K
        self.b_stage_bytes = self.mma_n * CTA_K
        self.chunks = self.mma_n // 4
        self.chunks_cap = _ceil_div(self.chunks, self.split_k)
        self.a_region_bytes = max(self.a_stages * self.a_stage_bytes, _mailbox_bytes(tactic))
        self.out_stage_bytes = self.mma_n * MMA_M * 2
        self.blk = min(32, self.mma_n)
        self.tmem_tiles = tactic.tmem_tiles
        self.tmem_cols = tmem_alloc_cols(tactic)
        self.late_trigger = tactic.late_trigger
        self.l2_prefetch = tactic.l2_prefetch
        #: K tiles a CTA's weight warp can load before the MMAs consume any (ring + tensor-memory staging).
        self.prewait_tiles = self.a_stages + self.tmem_tiles
        self.epi = tactic.epi
        self.eps = float(tactic.eps)
        # ROW_RSTD: the row's partial sums of squares (one per 128-column tile of the producer's K-wide output).
        self.rstd_parts = k // MMA_M
        # NORM_FOLD: this output's partials per row (one per 128-row weight tile); the tokens a CTA finishes
        # (all of them at split-K 1, its owned 4-token chunks otherwise) and the passes of 128 (token, 8 columns) items.
        self.fold_parts = self.n_tiles
        self.fold_tokens = self.mma_n if self.split_k == 1 else self.chunks_cap * 4
        self.fold_passes = _ceil_div(self.fold_tokens * (MMA_M // 8), MMA_M)

    @cute.jit
    def __call__(
        self,
        w_ptr: cute.Pointer,
        xq_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        ws_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        m: Int32,
        stream: cuda.CUstream,
        aux0: cute.Pointer,
        aux1: cute.Pointer,
        aux2: cute.Pointer,
        aux3: cute.Pointer,
        aux4: cute.Pointer,
        aux5: cute.Pointer,
    ):
        """``aux0..aux5`` (byte pointers): NORM_FOLD the residual (BF16 [m, n]), gamma (BF16 [n]), the residual
        sum out (BF16 [m, n]), the E4M3 rows out ([m, n]), their swizzled scales out and the partials out (FP32
        [m, n / 128]); ROW_RSTD aux0 the partials in (FP32 [m, k / 128]); unused ones any pointer."""
        n, k = self.n, self.k
        mW = cute.make_tensor(w_ptr, cute.make_layout((n, k, 1), stride=(k, 1, n * k)))
        mXq = cute.make_tensor(xq_ptr, cute.make_layout((m, k, 1), stride=(k, 1, m * k)))
        mOut = cute.make_tensor(out_ptr, cute.make_layout((m, n), stride=(n, 1)))

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float8E8M0FNU,
            SF_VEC,
            tcgen05.CtaGroup.ONE,
            (MMA_M, self.mma_n),
        )
        a_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.a_stages
        )
        # The same MMA with A in tensor memory for the staged weight tiles (unused without them).
        tiled_mma_ts = tiled_mma
        a_tmem_layout = a_layout
        if cutlass.const_expr(self.tmem_tiles > 0):
            tiled_mma_ts = sm100_utils.make_blockscaled_trivial_tiled_mma(
                cutlass.Float8E4M3FN,
                cutlass.Float8E4M3FN,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float8E8M0FNU,
                SF_VEC,
                tcgen05.CtaGroup.ONE,
                (MMA_M, self.mma_n),
                tcgen05.OperandSource.TMEM,
            )
            a_tmem_layout = sm100_utils.make_smem_layout_a(
                tiled_mma_ts, self.mma_tiler, cutlass.Float8E4M3FN, 1
            )
        b_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.b_stages
        )
        # One SFA stage per K tile of the CTA's slice (all loaded before the wait), a SFB stage per activation stage.
        sfa_layout = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, SF_VEC, self.kt_max
        )
        sfb_layout = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, SF_VEC, self.b_stages
        )
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            mW,
            cute.slice_(a_layout, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            mXq,
            cute.slice_(b_layout, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )

        @cute.struct
        class SharedStorage:
            a_full: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            a_empty: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            b_full: cute.struct.MemRange[cutlass.Int64, self.b_stages]
            b_empty: cute.struct.MemRange[cutlass.Int64, self.b_stages]
            sfa_full: cutlass.Int64
            acc_full: cutlass.Int64
            tmem_ready: cutlass.Int64
            tmem_free: cutlass.Int64
            mbox_full: cutlass.Int64
            peers_done: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            # Weight ring; the split-K mailbox once every CTA of the cluster is done with it.
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, self.a_region_bytes], 1024
            ]
            # Activation ring; stages the BF16 output tile token-major after the mainloop.
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float8E4M3FN, max(cute.cosize(b_layout.outer), self.out_stage_bytes)
                ],
                1024,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfa_layout)], 128
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfb_layout)], 128
            ]
            # NORM_FOLD: per token the four epilogue warps' sums of squares; ROW_RSTD: per token its row scale.
            sEpi: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, 64 if self.epi == EPI_ROW_RSTD else 1],
                16,
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            tiled_mma,
            tiled_mma_ts,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            xs_ptr,
            ws_ptr,
            w_ptr,
            mOut,
            m,
            a_layout,
            a_tmem_layout,
            b_layout,
            sfa_layout,
            sfb_layout,
            aux0,
            aux1,
            aux2,
            aux3,
            aux4,
            aux5,
        ).launch(
            grid=(self.n_tiles * self.split_k, 1, 1),
            block=(_THREADS, 1, 1),
            cluster=(self.split_k, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_ts: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB: cute.Tensor,
        xs_ptr: cute.Pointer,
        ws_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        mOut: cute.Tensor,
        m: Int32,
        a_layout: cute.ComposedLayout,
        a_tmem_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
        aux0: cute.Pointer,
        aux1: cute.Pointer,
        aux2: cute.Pointer,
        aux3: cute.Pointer,
        aux4: cute.Pointer,
        aux5: cute.Pointer,
    ):
        S = self.split_k
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        rank = Int32(0)
        if cutlass.const_expr(S > 1):
            rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_tile = bidx // S

        kt_base = self.kt_total // S
        kt_rem = self.kt_total % S
        kt_count = Int32(kt_base)
        kt_start = rank * kt_base
        if cutlass.const_expr(kt_rem > 0):
            if rank < kt_rem:
                kt_count = kt_count + 1
                kt_start = kt_start + rank
            else:
                kt_start = kt_start + kt_rem

        storage = utils.SmemAllocator().allocate(self.shared_storage)
        a_full = storage.a_full.data_ptr()
        a_empty = storage.a_empty.data_ptr()
        b_full = storage.b_full.data_ptr()
        b_empty = storage.b_empty.data_ptr()

        if warp_idx == _TMA_WARP:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.a_stages):
                    cute.arch.mbarrier_init(a_full + i, 1)
                    cute.arch.mbarrier_init(a_empty + i, 1)
                for i in cutlass.range_constexpr(self.b_stages):
                    # the E4M3 tile (warp 2) and its scales (warp 3), both bulk copies with expect_tx
                    cute.arch.mbarrier_init(b_full + i, 2)
                    cute.arch.mbarrier_init(b_empty + i, 1)
                cute.arch.mbarrier_init(storage.sfa_full, 1)
                cute.arch.mbarrier_init(storage.acc_full, 1)
                cute.arch.mbarrier_init(storage.tmem_ready, 1)
                cute.arch.mbarrier_init(storage.tmem_free, 4)
                cute.arch.mbarrier_init(storage.mbox_full, 1)
                cute.arch.mbarrier_init(storage.peers_done, max(S - 1, 1))
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if cutlass.const_expr(S > 1):
            cute.arch.cluster_arrive_relaxed()

        if warp_idx == _TMA_WARP:
            # Weight producer: never waits on the previous grid (weights are static), so the dependent grid may
            # launch at once (unless the tactic releases it after the epilogue).
            if cutlass.const_expr(self.use_pdl and not self.late_trigger):
                _griddepcontrol_launch_dependents()
            sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
            # The weight scales of every K tile of the slice: one 512-byte tile each in the 128x4-swizzled layout
            # (128 rows x 4 blocks, contiguous), the SFA shared-memory layout of the tile.
            sfa_full = storage.sfa_full
            sfa_bar = storage.sfa_full.toint()
            sfa_base = storage.sSFA.data_ptr().toint()
            ws_base = ws_ptr.toint() + Int64(n_tile * self.kt_total + kt_start) * SF_TILE_BYTES
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(sfa_full, kt_count * SF_TILE_BYTES)
                for kt in cutlass.range(kt_count, unroll=1):
                    _bulk_load_g2s(
                        sfa_base + kt * SF_TILE_BYTES,
                        ws_base + Int64(kt) * SF_TILE_BYTES,
                        SF_TILE_BYTES,
                        sfa_bar,
                    )
            gA = cute.local_tile(
                mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            tCgA = tiled_mma.get_slice(0).partition_A(gA)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            for kt in cutlass.range(kt_count, unroll=1):
                stage = kt % self.a_stages
                if kt >= self.a_stages:
                    cute.arch.mbarrier_wait(a_empty + stage, ((kt // self.a_stages) & 1) ^ 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(a_full + stage, self.a_stage_bytes)
                cute.copy(
                    tma_atom_a,
                    tAgA[(None, n_tile, kt_start + kt, 0)],
                    tAsA[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                    cache_policy=Int64(_EVICT_FIRST),
                )
        elif warp_idx == _X_WARP:
            # Activation producer: the E4M3 tiles of every K tile (128B swizzle = UMMA B layout).
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()
            sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
            gB = cute.local_tile(
                mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
            )
            tCgB = tiled_mma.get_slice(0).partition_B(gB)
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b,
                0,
                cute.make_layout(1),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(tCgB, 0, 3),
            )
            for kt in cutlass.range(kt_count, unroll=1):
                stage = kt % self.b_stages
                if kt >= self.b_stages:
                    cute.arch.mbarrier_wait(b_empty + stage, ((kt // self.b_stages) & 1) ^ 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(b_full + stage, self.b_stage_bytes)
                cute.copy(
                    tma_atom_b,
                    tBgB[(None, 0, kt_start + kt, 0)],
                    tBsB[(None, stage)],
                    tma_bar_ptr=b_full + stage,
                )
        elif warp_idx == _SF_WARP:
            self.scale_warp(storage, xs_ptr, kt_start, kt_count)
        elif warp_idx == _MMA_WARP:
            self.mma_warp(
                tiled_mma, tiled_mma_ts, storage, kt_count, a_layout, a_tmem_layout, b_layout,
                sfa_layout, sfb_layout,
            )  # fmt: skip
        elif warp_idx >= _EPI_WARP0:
            if cutlass.const_expr(self.use_pdl and self.l2_prefetch):
                # The weight rows of this CTA past the pre-wait tiles: one range per row (thread q owns row q).
                q_row = tidx - 32 * _EPI_WARP0
                pf_first = kt_start + Int32(self.prewait_tiles)
                pf_end = kt_start + kt_count
                if pf_first < pf_end:
                    _prefetch_l2(
                        w_ptr.toint()
                        + Int64(n_tile * MMA_M + q_row) * self.k
                        + Int64(pf_first) * CTA_K,
                        (pf_end - pf_first) * CTA_K,
                    )
            self.epilogue(
                tiled_mma,
                storage,
                mOut,
                m,
                tidx - 32 * _EPI_WARP0,
                n_tile,
                rank,
                (aux0, aux1, aux2, aux3, aux4, aux5),
            )

    @cute.jit
    def scale_warp(self, storage, xs_ptr: cute.Pointer, kt_start: Int32, kt_count: Int32):
        """SFB of every K tile: the activation's 512-byte scale tile of the K tile (its rows 0..127 in the
        128x4-swizzled layout, the SFB shared-memory layout), one bulk copy per stage after ``griddepcontrol.wait``.
        Rows past M hold the buffer's padding; they scale zero codes (TMA zero-fills rows past M) of outputs that are
        not stored."""
        b_full = storage.b_full.data_ptr()
        b_full_base = b_full.toint()
        b_empty = storage.b_empty.data_ptr()
        sf_base = storage.sSFB.data_ptr().toint()
        if cutlass.const_expr(self.use_pdl):
            _griddepcontrol_wait()
        xs_base = xs_ptr.toint() + Int64(kt_start) * SF_TILE_BYTES
        for kt in cutlass.range(kt_count, unroll=1):
            stage = kt % self.b_stages
            if kt >= self.b_stages:
                cute.arch.mbarrier_wait(b_empty + stage, ((kt // self.b_stages) & 1) ^ 1)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(b_full + stage, SF_TILE_BYTES)
                _bulk_load_g2s(
                    sf_base + stage * SF_TILE_BYTES,
                    xs_base + Int64(kt) * SF_TILE_BYTES,
                    SF_TILE_BYTES,
                    b_full_base + stage * 8,
                )

    @cute.jit
    def mma_warp(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_ts: cute.TiledMma,
        storage,
        kt_count: Int32,
        a_layout: cute.ComposedLayout,
        a_tmem_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
    ):
        a_full = storage.a_full.data_ptr()
        a_empty = storage.a_empty.data_ptr()
        b_full = storage.b_full.data_ptr()
        b_empty = storage.b_empty.data_ptr()
        cute.arch.alloc_tmem(self.tmem_cols, storage.tmem_holding_buf)
        cute.arch.relinquish_tmem_alloc_permit()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(storage.tmem_ready)
        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
            cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding_buf
        )
        staged = self.tmem_tiles
        if cutlass.const_expr(staged > 0):
            # Weight K tiles 0 .. staged - 1 into tensor memory as they land (tile j at columns
            # _A_TMEM_COL0 + 32 j, one tcgen05.cp per 32-byte K block); their ring stages are released at once, so
            # the weight warp refills them before griddepcontrol.wait. tcgen05.commit tracks the copies like MMAs,
            # and the MMAs below that read the tiles are issued after them by the same thread.
            tmem_base = storage.tmem_holding_buf.load()
            sa_base = storage.sA.data_ptr().toint()
            for j in cutlass.range_constexpr(staged):
                stage = j % self.a_stages
                cute.arch.mbarrier_wait(a_full + stage, (j // self.a_stages) & 1)
                with cute.arch.elect_one():
                    for kb in cutlass.range_constexpr(CTA_K // SF_VEC):
                        _tmem_cp_128x256b(
                            tmem_base + _A_TMEM_COL0 + j * _A_TMEM_TILE_COLS + kb * 8,
                            sa_base + stage * self.a_stage_bytes + kb * SF_VEC,
                        )
                    if cutlass.const_expr(j + self.a_stages < self.kt_max):
                        tcgen05.commit(a_empty + stage)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc = cute.make_tensor(acc_tmem_ptr, tiled_mma.make_fragment_C(acc_shape).layout)
        # SFA: TMEM columns [mma_n, +16), one K tile's weight scales at a time (copied before that tile's MMAs).
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(acc_tmem_ptr + self.mma_n, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma, self.mma_tiler, SF_VEC, cute.slice_(sfa_layout, (None, None, None, 0))
            ),
        )
        s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = _s2t_partition_sf(
            storage.sSFA.get_tensor(sfa_layout), tCtSFA
        )
        # SFB: TMEM columns [mma_n + 16, +16).
        sSFB = storage.sSFB.get_tensor(sfb_layout)
        tmem_sfb = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma, self.mma_tiler, SF_VEC, cute.slice_(sfb_layout, (None, None, None, 0))
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(
                acc_tmem_ptr + self.mma_n + _SF_TMEM_COLS,
                dtype=cutlass.Float8E8M0FNU,
            ),
            tmem_sfb,
        )
        s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = _s2t_partition_sf(sSFB, tCtSFB)

        sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        num_kphases = cute.size(tCrA, mode=[2])
        # A operands of the staged tiles: tile j's fragment at its tensor-memory columns.
        tCtA_tiles = []
        if cutlass.const_expr(staged > 0):
            tCtA_frag = tiled_mma_ts.make_fragment_A(
                cute.make_tensor(acc_tmem_ptr, a_tmem_layout.outer)
            )[None, None, None, 0]
            for j in cutlass.range_constexpr(staged):
                tCtA_tiles.append(
                    cute.make_tensor(
                        cute.recast_ptr(
                            acc_tmem_ptr + _A_TMEM_COL0 + j * _A_TMEM_TILE_COLS,
                            dtype=tCtA_frag.element_type,
                        ),
                        tCtA_frag.layout,
                    )
                )

        # Every K tile's weight scales are in shared memory before the first MMA.
        cute.arch.mbarrier_wait(storage.sfa_full, 0)
        tiled_mma.set(tcgen05.Field.ACCUMULATE, staged > 0)
        tiled_mma_ts.set(tcgen05.Field.ACCUMULATE, False)
        # Fully unrolled over the largest K-tile count; the MMA descriptor fields are set outside the per-tile
        # predicate (a rank with one K tile fewer skips the last tile's work). The staged tiles are K tiles of every
        # rank (``validate_tactic``).
        for kt in cutlass.range_constexpr(self.kt_max):
            a_stage = kt % self.a_stages
            b_stage = kt % self.b_stages
            live = kt < kt_count
            if live:
                if cutlass.const_expr(kt >= staged):
                    cute.arch.mbarrier_wait(a_full + a_stage, (kt // self.a_stages) & 1)
                cute.arch.mbarrier_wait(b_full + b_stage, (kt // self.b_stages) & 1)
                cute.copy(s2t_sfa, tCsSFA_s2t[(None, None, None, None, kt)], tCtSFA_s2t)
                cute.copy(s2t_sfb, tCsSFB_s2t[(None, None, None, None, b_stage)], tCtSFB_s2t)
            for kp in cutlass.range_constexpr(num_kphases):
                if cutlass.const_expr(kt < staged):
                    tiled_mma_ts.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                    tiled_mma_ts.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                    if live:
                        cute.gemm(
                            tiled_mma_ts,
                            tCtAcc,
                            tCtA_tiles[kt][(None, None, kp)],
                            tCrB[(None, None, kp, b_stage)],
                            tCtAcc,
                        )
                    tiled_mma_ts.set(tcgen05.Field.ACCUMULATE, True)
                else:
                    tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                    tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                    if live:
                        cute.gemm(
                            tiled_mma,
                            tCtAcc,
                            tCrA[(None, None, kp, a_stage)],
                            tCrB[(None, None, kp, b_stage)],
                            tCtAcc,
                        )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            if live:
                with cute.arch.elect_one():
                    if cutlass.const_expr(kt >= staged and kt + self.a_stages < self.kt_max):
                        tcgen05.commit(a_empty + a_stage)
                    if cutlass.const_expr(kt + self.b_stages < self.kt_max):
                        tcgen05.commit(b_empty + b_stage)
        with cute.arch.elect_one():
            tcgen05.commit(storage.acc_full)
        cute.arch.mbarrier_wait(storage.tmem_free, 0)
        cute.arch.dealloc_tmem(acc_tmem_ptr, self.tmem_cols)

    @cute.jit
    def epilogue(
        self,
        tiled_mma: cute.TiledMma,
        storage,
        mOut: cute.Tensor,
        m: Int32,
        q: Int32,
        n_tile: Int32,
        rank: Int32,
        aux: tuple,
    ):
        """TMEM -> registers -> token-major shared-memory tile -> 16-byte stores; with ``split_k > 1`` rank ``r``
        reduces every 4-token chunk ``c`` with ``c % split_k == r`` (its own partial, then the peers' in rank
        order). Thread ``q`` holds output column ``q`` of the tile, so epilogue warp ``w`` holds the 32-column block
        ``w``. ROW_RSTD scales the finished token values of the owner; NORM_FOLD (:meth:`_fold_stage`) runs on the
        staged token-major BF16 tile."""
        S = self.split_k
        FOLD = self.epi == EPI_NORM_FOLD
        RSTD = self.epi == EPI_ROW_RSTD
        if cutlass.const_expr(self.use_pdl):
            _griddepcontrol_wait()
        epi_base = storage.sEpi.data_ptr().toint()
        if cutlass.const_expr(RSTD):
            # Every token's row scale from its producer's partials (in tile order), while the MMAs run.
            if q < m:
                part = aux[0].toint() + Int64(q * self.rstd_parts) * 4
                total = cutlass.Float32(0.0)
                for jp in cutlass.range_constexpr(self.rstd_parts):
                    total = total + _ldg_f32(part + jp * 4)
                _sts_f32(
                    epi_base + q * 4,
                    cute.math.rsqrt(total * (1.0 / self.k) + self.eps, fastmath=True),
                )
            cute.arch.barrier(barrier_id=_EPI_BARRIER_ID, number_of_threads=MMA_M)
        cute.arch.mbarrier_wait(storage.tmem_ready, 0)
        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
            cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc = cute.make_tensor(acc_tmem_ptr, tiled_mma.make_fragment_C(acc_shape).layout)
        tAcc = tCtAcc[((None, None), 0, 0)]
        cAcc = cute.make_identity_tensor((MMA_M, self.mma_n))
        blk = self.blk
        tiled_t2r = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(blk)), cutlass.Float32),
            cute.local_tile(tAcc, (MMA_M, blk), (0, 0)),
        )
        thr_t2r = tiled_t2r.get_slice(q)
        out_base = storage.sB.data_ptr().toint()
        out_gmem = mOut.iterator.toint() + Int64(n_tile * MMA_M * 2)
        row_stride = Int64(self.n * 2)
        store_cols = Int32(16)

        active = (m + 3) >> 2
        my_chunks = Int32(0)
        if active > rank:
            my_chunks = (active - rank + S - 1) // S
        # NORM_FOLD: thread q takes columns 8 (q % 16) .. + 7 of finished token q // 16 + 8 pass (pass < fold_passes);
        # its gamma words and each pass's residual words are loaded before the accumulator is ready.
        fold_gamma = ()
        fold_res = []
        if cutlass.const_expr(FOLD):
            fcol = Int64(n_tile * MMA_M + (q & 15) * 8)
            fold_gamma = _ldg_v4_b32(aux[1].toint() + fcol * 2)
            for ps in cutlass.range_constexpr(self.fold_passes):
                tr = self._fold_token_of((q >> 4) + ps * (MMA_M // 16), rank)
                if tr >= m:
                    tr = m - 1
                fold_res.append(_ldg_v4_b32(aux[0].toint() + (Int64(tr) * self.n + fcol) * 2))

        cute.arch.mbarrier_wait(storage.acc_full, 0)
        if cutlass.const_expr(S > 1):
            # Every CTA's weight ring is dead once its MMAs completed: it becomes the mailbox.
            cute.arch.cluster_wait()
            if q == 0:
                for p in cutlass.range_constexpr(1, S):
                    _mbarrier_arrive_remote(storage.peers_done.toint(), (rank + p) % S)
            cute.arch.mbarrier_wait(storage.peers_done, 0)

        mbox_base = storage.sA.data_ptr().toint()
        mbar_addr = storage.mbox_full.toint()
        slot_bytes = self.chunks_cap * MMA_M * 16
        rOwn = cute.make_rmem_tensor((self.chunks_cap * 4,), cutlass.Float32)
        nblk = self.mma_n // blk
        tTR_cAcc0 = thr_t2r.partition_D(cute.local_tile(cAcc, (MMA_M, blk), (0, 0)))
        rBuf = [cute.make_rmem_tensor(tTR_cAcc0.shape, cutlass.Float32) for _ in range(2)]
        cute.copy(
            tiled_t2r, thr_t2r.partition_S(cute.local_tile(tAcc, (MMA_M, blk), (0, 0))), rBuf[0]
        )
        for j in cutlass.range_constexpr(nblk):
            cute.arch.fence_view_async_tmem_load()
            rAcc = rBuf[j % 2]
            if cutlass.const_expr(j + 1 < nblk):
                cute.copy(
                    tiled_t2r,
                    thr_t2r.partition_S(cute.local_tile(tAcc, (MMA_M, blk), (0, j + 1))),
                    rBuf[(j + 1) % 2],
                )
            for c4 in cutlass.range_constexpr(blk // 4):
                c = j * (blk // 4) + c4
                if cutlass.const_expr(S == 1):
                    if 4 * c < m:
                        for v in cutlass.range_constexpr(4):
                            value = rAcc[4 * c4 + v]
                            if cutlass.const_expr(RSTD):
                                value = value * _lds_f32(epi_base + (4 * c + v) * 4)
                            bits = _f32_to_bf16_bits(value)
                            _sts_u16(out_base + (4 * c + v) * (MMA_M * 2) + q * 2, bits)
                else:
                    if rank == c % S:
                        for v in cutlass.range_constexpr(4):
                            rOwn[(c // S) * 4 + v] = rAcc[4 * c4 + v]
                    else:
                        if 4 * c < m:
                            slot = rank
                            if rank > c % S:
                                slot = rank - 1
                            _st_async_v4_f32(
                                mbox_base + slot * slot_bytes + ((c // S) * MMA_M + q) * 16,
                                rAcc[4 * c4],
                                rAcc[4 * c4 + 1],
                                rAcc[4 * c4 + 2],
                                rAcc[4 * c4 + 3],
                                mbar_addr,
                                c % S,
                            )
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(storage.tmem_free)

        if cutlass.const_expr(S == 1):
            cute.arch.barrier(barrier_id=_EPI_BARRIER_ID, number_of_threads=MMA_M)
            if cutlass.const_expr(FOLD):
                self._fold_stage(
                    out_base, fold_gamma, fold_res, q, n_tile, rank, m, Int32(self.mma_n), aux
                )
            for p in cutlass.range(q, m * store_cols, MMA_M, unroll=1):
                t = p >> 4
                col = (p & 15) * 16
                w0, w1, w2, w3 = _lds_v4_b32(out_base + t * (MMA_M * 2) + col)
                _stg_v4_b32(out_gmem + Int64(t) * row_stride + col, w0, w1, w2, w3)
        else:
            if my_chunks > 0:
                if q == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        storage.mbox_full, my_chunks * ((S - 1) * MMA_M * 16)
                    )
                cute.arch.mbarrier_wait(storage.mbox_full, 0)
                for i in cutlass.range_constexpr(self.chunks_cap):
                    if i < my_chunks:
                        acc = [rOwn[i * 4 + v] for v in range(4)]
                        for p in cutlass.range_constexpr(S - 1):
                            v0, v1, v2, v3 = _lds_v4_f32(
                                mbox_base + p * slot_bytes + (i * MMA_M + q) * 16
                            )
                            acc[0] = acc[0] + v0
                            acc[1] = acc[1] + v1
                            acc[2] = acc[2] + v2
                            acc[3] = acc[3] + v3
                        for v in cutlass.range_constexpr(4):
                            tv = 4 * (rank + i * S) + v
                            value = acc[v]
                            if cutlass.const_expr(RSTD):
                                value = value * _lds_f32(epi_base + tv * 4)
                            bits = _f32_to_bf16_bits(value)
                            _sts_u16(out_base + tv * (MMA_M * 2) + q * 2, bits)
                cute.arch.barrier(barrier_id=_EPI_BARRIER_ID, number_of_threads=MMA_M)
                if cutlass.const_expr(FOLD):
                    self._fold_stage(
                        out_base, fold_gamma, fold_res, q, n_tile, rank, m, my_chunks * 4, aux
                    )
                for p in cutlass.range(q, my_chunks * 4 * store_cols, MMA_M, unroll=1):
                    r = p >> 4
                    t = 4 * (rank + (r >> 2) * S) + (r & 3)
                    if t < m:
                        col = (p & 15) * 16
                        w0, w1, w2, w3 = _lds_v4_b32(out_base + t * (MMA_M * 2) + col)
                        _stg_v4_b32(out_gmem + Int64(t) * row_stride + col, w0, w1, w2, w3)
        if cutlass.const_expr(self.use_pdl and self.late_trigger):
            _griddepcontrol_launch_dependents()

    @cute.jit
    def _fold_token_of(self, r, rank):
        """The token of the ``r``-th token this CTA finishes (all at split-K 1; the owned 4-token chunks otherwise)."""
        t = Int32(r)
        if cutlass.const_expr(self.split_k > 1):
            t = 4 * (rank + (r >> 2) * self.split_k) + (r & 3)
        return t

    @cute.jit
    def _fold_stage(
        self,
        out_base: Int32,
        gamma: tuple,
        res: list,
        q: Int32,
        n_tile: Int32,
        rank: Int32,
        m: Int32,
        finished: Int32,
        aux: tuple,
    ):
        """NORM_FOLD on the staged BF16 output tile (token-major, after the epilogue barrier). Item (r, j) = columns
        8 j .. 8 j + 7 of the r-th finished token (``finished`` of them), one per thread a pass: s = bf16(y +
        residual) (the norm's add, rounded as it rounds the residual) to the residual sum; u = bf16(s * gamma) as MXFP8
        (32 columns = the 4 lanes of a quad: amax over the quad, UE8M0 scale rounded toward +inf, E4M3 RN satfinite, as
        ``mxfp8_rows``); the tile's sum of s^2 over its 16 lanes to the partials. Every lane runs every pass (the
        shuffles); stores are predicated on the item."""
        j = q & 15
        col = Int64(n_tile * MMA_M + j * 8)
        g = []
        for w in cutlass.range_constexpr(4):
            g.append(_bf16_value(gamma[w]))
            g.append(_bf16_hi_value(gamma[w]))
        rcp_448 = rcp_approx_ftz(cutlass.Float32(448.0))
        for ps in cutlass.range_constexpr(self.fold_passes):
            r = (q >> 4) + ps * (MMA_M // 16)
            t = self._fold_token_of(r, rank)
            ts = t
            if ts >= m:
                ts = m - 1
            yw = _lds_v4_b32(out_base + ts * (MMA_M * 2) + j * 16)
            sw, sv, uv = [], [], []
            for w in cutlass.range_constexpr(4):
                rw = res[ps][w]
                word = _pack_bf16x2(
                    _bf16_value(yw[w]) + _bf16_value(rw), _bf16_hi_value(yw[w]) + _bf16_hi_value(rw)
                )
                sw.append(word)
                sv.append(_bf16_value(word))
                sv.append(_bf16_hi_value(word))
            sq = cutlass.Float32(0.0)
            amax = cutlass.Float32(0.0)
            for e in cutlass.range_constexpr(4):
                uw = _pack_bf16x2(sv[2 * e] * g[2 * e], sv[2 * e + 1] * g[2 * e + 1])
                uv.append(_bf16_value(uw))
                uv.append(_bf16_hi_value(uw))
            for e in cutlass.range_constexpr(8):
                sq = sq + sv[e] * sv[e]
                amax = cute.arch.fmax(amax, _abs_f32(uv[e]))
            for lvl in cutlass.range_constexpr(2):
                amax = cute.arch.fmax(
                    amax,
                    cute.arch.shuffle_sync_bfly(amax, offset=1 << lvl, mask=-1, mask_and_clamp=31),
                )
            for lvl in cutlass.range_constexpr(4):
                sq = sq + cute.arch.shuffle_sync_bfly(
                    sq, offset=1 << lvl, mask=-1, mask_and_clamp=31
                )
            scale_byte = _ue8m0_rp(amax * rcp_448) & cutlass.Uint32(0xFF)
            out_scale = cutlass.Float32(0.0)
            if scale_byte != cutlass.Uint32(0):
                out_scale = rcp_approx_ftz(_f32_from_bits(scale_byte << cutlass.Uint32(23)))
            c0 = _e4m3x2(uv[0] * out_scale, uv[1] * out_scale) | (
                _e4m3x2(uv[2] * out_scale, uv[3] * out_scale) << cutlass.Uint32(16)
            )
            c1 = _e4m3x2(uv[4] * out_scale, uv[5] * out_scale) | (
                _e4m3x2(uv[6] * out_scale, uv[7] * out_scale) << cutlass.Uint32(16)
            )
            if r < finished:
                if t < m:
                    row = Int64(t) * self.n + col
                    _stg_v4_b32(aux[2].toint() + row * 2, sw[0], sw[1], sw[2], sw[3])
                    _stg_v2_b32(aux[3].toint() + row, Int32(c0), Int32(c1))
                    if (j & 3) == 0:
                        # 128x4-swizzled scale byte of (row t < 128, block 4 n_tile + j / 4)
                        _stg_u8(
                            aux[4].toint()
                            + Int64(
                                n_tile * SF_TILE_BYTES + (t % 32) * 16 + (t // 32) * 4 + (j >> 2)
                            ),
                            Int32(scale_byte),
                        )
                    if j == 0:
                        _stg_f32(
                            aux[5].toint() + (Int64(t) * self.fold_parts + Int64(n_tile)) * 4, sq
                        )


# ---------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------


@functools.cache
def compiled_kernel(n: int, k: int, tactic: LowMMxTactic, use_pdl: bool):
    """The compiled kernel of ``(N, K, tactic, use_pdl)`` (compiled once per process, outside graph capture)."""
    kernel = LowMMxGemmKernel(n, k, tactic, use_pdl)
    dummy = 1 << 20
    ptrs = [
        make_ptr(dtype, dummy, cute.AddressSpace.gmem, assumed_align=16)
        for dtype in (
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            cutlass.Uint8,
            cutlass.Uint8,
            cutlass.BFloat16,
        )
    ]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    aux = [
        make_ptr(cutlass.Uint8, dummy, cute.AddressSpace.gmem, assumed_align=16) for _ in range(6)
    ]
    return cute.compile(kernel, *ptrs, Int32(1), stream, *aux)


def _byte_ptr(t: torch.Tensor):
    return make_ptr(cutlass.Uint8, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


def epi_tactic(base: LowMMxTactic, n: int, k: int, epi: int, eps: float = 0.0) -> LowMMxTactic:
    """``base`` (same MMA order, split-K and staging, so the same accumulator bits) with epilogue ``epi``; the weight
    ring loses stages while the epilogue's shared memory does not fit."""
    t = dataclasses.replace(base, epi=epi, eps=float(eps))
    while t.a_stages > 1 and smem_bytes(n, k, t) > _SMEM_CAPACITY:
        t = dataclasses.replace(t, a_stages=t.a_stages - 1)
    validate_tactic(n, k, t)
    return t


def scale_bytes(rows: int, k: int) -> int:
    """Bytes of the 128x4-swizzled UE8M0 scales of ``rows`` rows of ``k`` columns (whole 128-row tiles)."""
    return _ceil_div(rows, 128) * 128 * _ceil_div(k // SF_VEC, 4) * 4


def is_supported_device(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) in ((10, 0), (10, 3), (10, 7))


def decline_reason(
    xq: torch.Tensor, xsf: torch.Tensor, w: torch.Tensor, wsf: torch.Tensor
) -> str | None:
    """Why :func:`run` does not take these operands, or None: E4M3 ``xq [M, K]`` (1 <= M <= 64) and ``w [N, K]``,
    contiguous and 16-byte aligned, N a multiple of 128 and K of 128, ``xsf`` / ``wsf`` the uint8 swizzled scales of
    their rows (16-byte aligned, at least whole 128-row tiles), an SM100-family device."""
    if xq.dim() != 2 or w.dim() != 2 or not xq.is_cuda:
        return "operands are not 2-D CUDA tensors"
    if not is_supported_device(xq.device.index):
        return "not an SM100 / SM103 / SM107 device"
    m, k = xq.shape
    n = w.shape[0]
    if w.shape[1] != k or n % MMA_M or k % CTA_K:
        return f"shape N={n} K={k} (N, K multiples of {MMA_M} / {CTA_K})"
    if not 1 <= m <= MAX_M:
        return f"M={m} outside 1..{MAX_M}"
    if xq.dtype != torch.float8_e4m3fn or w.dtype != torch.float8_e4m3fn:
        return "codes are not E4M3"
    if not (
        xq.is_contiguous() and w.is_contiguous() and xsf.is_contiguous() and wsf.is_contiguous()
    ):
        return "operands are not contiguous"
    if xsf.view(torch.uint8).numel() < scale_bytes(m, k) or wsf.view(
        torch.uint8
    ).numel() < scale_bytes(n, k):
        return "scale buffers smaller than the swizzled scales of whole 128-row tiles"
    if any(t.data_ptr() % 16 for t in (xq, w, xsf, wsf)):
        return "operands are not 16-byte aligned"
    return None


def run(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    w: torch.Tensor,
    wsf: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    tactic: LowMMxTactic | None = None,
    use_pdl: bool = True,
    stage_weights: bool = True,
    aux: tuple | None = None,
) -> torch.Tensor:
    """``out = dequant(xq, xsf) @ dequant(w, wsf)^T`` (bf16 ``[M, N]``, allocated when ``out`` is None) on the
    current stream (inputs are not re-validated; see :func:`decline_reason`). Without ``tactic``:
    :func:`staged_tactic` (``stage_weights``) or :func:`default_tactic`, which compute the same bits."""
    m, k = xq.shape
    n = w.shape[0]
    if tactic is None:
        tactic = staged_tactic(m, n, k) if stage_weights else default_tactic(m, n, k)
    if m > tactic.mma_n:
        raise ValueError(f"M={m} exceeds tactic.mma_n={tactic.mma_n}")
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=xq.device)
    compiled = compiled_kernel(n, k, tactic, use_pdl)
    compiled(
        make_ptr(cutlass.Float8E4M3FN, w.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float8E4M3FN, xq.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, xsf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Uint8, wsf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        Int32(m),
        cuda.CUstream(torch.cuda.current_stream(xq.device).cuda_stream),
        *(_byte_ptr(t) for t in (aux if aux else (out,) * 6)),
    )
    return out


def fold_buffers_ok(m: int, n: int, res, gamma, sum_out, q8, qsf, partials, device) -> str | None:
    """Why :func:`run_fold` does not take these buffers, or None."""
    want = (
        (res, torch.bfloat16, (m, n)),
        (sum_out, torch.bfloat16, (m, n)),
        (q8, torch.float8_e4m3fn, (m, n)),
        (partials, torch.float32, (m, n // MMA_M)),
    )
    for t, dtype, shape in want:
        if t.dtype != dtype or tuple(t.shape) != shape or not t.is_contiguous():
            return f"a fold buffer is not a contiguous {dtype} {shape}"
    if gamma.dtype != torch.bfloat16 or gamma.numel() != n or not gamma.is_contiguous():
        return "gamma is not a contiguous BF16 vector of N"
    if qsf.dtype != torch.uint8 or qsf.numel() < scale_bytes(m, n) or not qsf.is_contiguous():
        return "the scale buffer is smaller than the swizzled scales of the rows"
    if any(
        t.device != device or t.data_ptr() % 16 for t in (res, gamma, sum_out, q8, qsf, partials)
    ):
        return "a fold buffer is not 16-byte aligned on the operands' device"
    return None


def run_fold(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    w: torch.Tensor,
    wsf: torch.Tensor,
    res: torch.Tensor,
    gamma: torch.Tensor,
    sum_out: torch.Tensor,
    q8: torch.Tensor,
    qsf: torch.Tensor,
    partials: torch.Tensor,
    *,
    tactic: LowMMxTactic,
    out: torch.Tensor | None = None,
    use_pdl: bool = True,
) -> torch.Tensor:
    """NORM_FOLD (``tactic.epi``, :func:`epi_tactic`): :func:`run`'s output y (the same bits) and, of the next
    add + RMSNorm without its row scale (m <= 128 rows): ``sum_out = bf16(y + res)``; the MXFP8 rows of
    ``u = bf16(sum_out * gamma)`` (E4M3 ``q8``, swizzled scales ``qsf`` of rows 0..m-1; the padding rows are not
    written); ``partials[t, j]`` = the sum of ``sum_out[t]^2`` over columns 128 j .. 128 j + 127 (FP32, in a fixed
    order). The consumer scales its output rows by rsqrt(sum_j partials / N + eps) (:func:`run_rstd`); ``res`` is only
    read."""
    return run(
        xq,
        xsf,
        w,
        wsf,
        out,
        tactic=tactic,
        use_pdl=use_pdl,
        aux=(res, gamma, sum_out, q8, qsf, partials),
    )


def run_rstd(
    xq: torch.Tensor,
    xsf: torch.Tensor,
    w: torch.Tensor,
    wsf: torch.Tensor,
    partials: torch.Tensor,
    *,
    tactic: LowMMxTactic,
    out: torch.Tensor | None = None,
    use_pdl: bool = True,
) -> torch.Tensor:
    """ROW_RSTD (``tactic.epi``, ``tactic.eps``): ``out[t] = bf16(acc[t] * rsqrt(sum_j partials[t, j] / K +
    eps))``, where ``acc`` is :func:`run`'s FP32 accumulator and ``partials`` [m, K / 128] a NORM_FOLD producer's
    (summed in index order)."""
    if partials.dtype != torch.float32 or not partials.is_contiguous():
        raise ValueError("partials must be contiguous FP32")
    return run(xq, xsf, w, wsf, out, tactic=tactic, use_pdl=use_pdl, aux=(partials,) * 6)
