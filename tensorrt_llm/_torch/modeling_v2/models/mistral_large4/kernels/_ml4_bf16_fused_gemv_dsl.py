# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-launch SM103 BF16 Tensor-Core cluster split-K GEMV + fused cache-update CuTe DSL kernels.

Contains two 1-wave BF16 Tensor-Core cluster split-K GEMV kernels (256 threads / 8 warps,
``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32``, 16-byte ``ld.global.cs`` weight
prefetch across ``griddepcontrol_wait`` with double-buffered activation loads) using hardware
cluster DSMEM (``st.async.shared::cluster``) for split-K reduction and a single L2 atomic
for the final normalization + cache-update epilogue on Mistral Large 4 decode
(``1 <= M <= max_tokens``, supporting ``max_tokens in {8, 16}``):
1. ``Ml4WkvARmsnormRopeAppendKernel``:
   Fuses ``low_m_cublas_mm(x, L.wkv_a)`` + ``flashinfer_rmsnorm(c_kv, L.kv_norm, eps)``
   + ``ds_mla_rope_append(..., latent_pool, ...)`` into 1 launch (default ``grid = 72`` RoPE /
   ``64`` NoPE, ``cluster = (2, 1, 1)`` for concurrent side-stream overlap with the indexer). Tiles
   32..35 apply RoPE and scatter ``k_pe`` directly in parallel without touching the global barrier;
   tiles 0..31 synchronize via 1 L2 atomic so the last arriving CTA runs RMSNorm + UE8M0 FP8
   quantization + ``latent_pool`` scatter across 8 warps (1 token/warp for ``max_tokens=8``,
   2 tokens/warp for ``max_tokens=16``).
2. ``Ml4IxWkWpCacheUpdateKernel``:
   Fuses ``low_m_cublas_mm(x, ix.wk_wp)`` + ``cute_dsl_indexer_k_cache_update(...)`` into 1
   launch (``grid = 80``, ``cluster = (8, 1, 1)`` when ``include_wp=True``; or ``grid = 16``,
   ``cluster = (2, 1, 1)`` when ``include_wp=False`` for 1-wave overlap alongside 128-CTA
   ``ml4_ix_q_fused``). When ``include_wp=True``, tiles 8..9 write ``out_kw_w[M, 32]`` directly
   after cluster DSMEM reduction with zero global atomics; tiles 0..7 synchronize via 1 L2 atomic
   so the last arriving CTA executes LayerNorm + RoPE + UE8M0 FP8 scatter across 4 warps
   (``max_tokens=8``) or 8 warps (``max_tokens=16``).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm as _llvm
from cutlass.cutlass_dsl import T as _T
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims

from ._ml4_mx_gemv_dsl import (
    _absmax,
    _add_rn,
    _bf16_round,
    _bf16x2_word,
    _div_rn,
    _e4m3x4,
    _ld_global_pos_i64_clamped,
    _ld_global_s32,
    _ld_shared_v4_f32,
    _mapa_u32,
    _mul_rn,
    _st_async_v4,
    _test_wait_cluster,
)
from ._ml4_mx_gemv_q_absorb_dsl import _mma_m16n8k16_bf16, _st_global_v2_i32

THREADS = 256
NUM_WARPS = 8
N_TILE = 16
K_STEP = 32
MAX_TOKENS = 8
SUPPORTED_MAX_TOKENS = (8, 16)
DIM_NOPE = 512
DIM_ROPE = 64
TOKEN_BYTES = 656
SCALE_OFFSET = 512
ROPE_OFFSET = 528
FP8_MAX = 448.0
MLA_SCALE_FLOOR = 1.0e-4
IX_K_NORM_EPS = 1.0e-6
IX_MIN_AMAX = 1.0e-12
IX_INV_FP8_MAX = 1.0 / 448.0
VALID_CLUSTER_SPLITS = (1, 2, 3, 4, 8)


@dsl_user_op
def _fma_rn(a, b, c, *, loc=None, ip=None):
    return cutlass.Float32(
        _llvm.inline_asm(
            _T.f32(),
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
                cutlass.Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _unpack_bf16x2_lo_f32(word, *, loc=None, ip=None):
    return cutlass.Float32(
        _llvm.inline_asm(
            _T.f32(),
            [cutlass.Int32(word).ir_value(loc=loc, ip=ip)],
            "shl.b32 $0, $1, 16;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _unpack_bf16x2_hi_f32(word, *, loc=None, ip=None):
    return cutlass.Float32(
        _llvm.inline_asm(
            _T.f32(),
            [cutlass.Int32(word).ir_value(loc=loc, ip=ip)],
            "and.b32 $0, $1, 0xffff0000;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_cs_v4_i32(addr, *, loc=None, ip=None):
    out = _llvm.inline_asm(
        _llvm.StructType.get_literal([_T.i32()] * 4),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Int32(_llvm.extractvalue(_T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _ld_global_ca_v4_i32(addr, *, loc=None, ip=None):
    out = _llvm.inline_asm(
        _llvm.StructType.get_literal([_T.i32()] * 4),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.ca.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Int32(_llvm.extractvalue(_T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _ld_global_cg_v4_i32(addr, *, loc=None, ip=None):
    out = _llvm.inline_asm(
        _llvm.StructType.get_literal([_T.i32()] * 4),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Int32(_llvm.extractvalue(_T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _ld_global_cg_v2_i32(addr, *, loc=None, ip=None):
    out = _llvm.inline_asm(
        _llvm.StructType.get_literal([_T.i32()] * 2),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(_llvm.extractvalue(_T.i32(), out, [0], loc=loc, ip=ip)),
        cutlass.Int32(_llvm.extractvalue(_T.i32(), out, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_v2_i32(addr, *, loc=None, ip=None):
    out = _llvm.inline_asm(
        _llvm.StructType.get_literal([_T.i32()] * 2),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(_llvm.extractvalue(_T.i32(), out, [0], loc=loc, ip=ip)),
        cutlass.Int32(_llvm.extractvalue(_T.i32(), out, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_i64(addr, *, loc=None, ip=None):
    return cutlass.Int64(
        _llvm.inline_asm(
            _T.i64(),
            [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.s64 $0, [$1];",
            "=l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_v4_i32(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    _llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_i32(addr, val, *, loc=None, ip=None):
    _llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_f32(addr, val, *, loc=None, ip=None):
    _llvm.inline_asm(
        None,
        [
            cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.global.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_acq_rel_gpu_u32(addr, inc, *, loc=None, ip=None):
    return cutlass.Int32(
        _llvm.inline_asm(
            _T.i32(),
            [
                cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
                cutlass.Int32(inc).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sqrt_rn_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _llvm.inline_asm(
            _T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "sqrt.rn.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rsqrt_approx_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _llvm.inline_asm(
            _T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_bfly_f32_mask(val, offset, mask, *, loc=None, ip=None):
    return cutlass.Float32(
        _llvm.inline_asm(
            _T.f32(),
            [
                cutlass.Float32(val).ir_value(loc=loc, ip=ip),
                cutlass.Int32(offset).ir_value(loc=loc, ip=ip),
                cutlass.Int32(mask).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, $3;",
            "=f,f,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _warp_reduce_sum(v):
    v = _add_rn(v, _shfl_bfly_f32_mask(v, 16, -1))
    v = _add_rn(v, _shfl_bfly_f32_mask(v, 8, -1))
    v = _add_rn(v, _shfl_bfly_f32_mask(v, 4, -1))
    v = _add_rn(v, _shfl_bfly_f32_mask(v, 2, -1))
    return _add_rn(v, _shfl_bfly_f32_mask(v, 1, -1))


def _pow2_ceil_f32(x):
    bits = x.bitcast(cutlass.Int32)
    exp = (bits >> cutlass.Int32(23)) & cutlass.Int32(0xFF)
    exp = exp + cutlass.select_(
        (bits & cutlass.Int32(0x7FFFFF)) != cutlass.Int32(0),
        cutlass.Int32(1),
        cutlass.Int32(0),
    )
    return (exp << cutlass.Int32(23)).bitcast(cutlass.Float32)


def _strided_4d_offset(flat_idx, d1, d2, d3, s0, s1, s2, s3):
    d3_64 = cutlass.Int64(d3)
    d2_64 = cutlass.Int64(d2)
    d1_64 = cutlass.Int64(d1)
    rem = flat_idx
    c3 = rem % d3_64
    rem = rem // d3_64
    c2 = rem % d2_64
    rem = rem // d2_64
    c1 = rem % d1_64
    c0 = rem // d1_64
    return c0 * s0 + c1 * s1 + c2 * s2 + c3 * s3


def _sum8_smem(s_part, tok_col_off, warp_stride: int = 128):
    a0 = _add_rn(
        s_part.load(idx=tok_col_off),
        s_part.load(idx=tok_col_off + cutlass.Int32(warp_stride)),
    )
    a1 = _add_rn(
        s_part.load(idx=tok_col_off + cutlass.Int32(2 * warp_stride)),
        s_part.load(idx=tok_col_off + cutlass.Int32(3 * warp_stride)),
    )
    a2 = _add_rn(
        s_part.load(idx=tok_col_off + cutlass.Int32(4 * warp_stride)),
        s_part.load(idx=tok_col_off + cutlass.Int32(5 * warp_stride)),
    )
    a3 = _add_rn(
        s_part.load(idx=tok_col_off + cutlass.Int32(6 * warp_stride)),
        s_part.load(idx=tok_col_off + cutlass.Int32(7 * warp_stride)),
    )
    return _add_rn(_add_rn(a0, a1), _add_rn(a2, a3))


@cute.jit
def _tc_splitk_gemv_to_smem(
    x_ptr,
    w_ptr,
    num_rows,
    s_part,
    mbar,
    tidx,
    n_tile,
    k_split,
    warp_id,
    lane,
    k_in: cutlass.Constexpr[int],
    split_k: cutlass.Constexpr[int],
    use_pdl: cutlass.Constexpr[bool],
    max_tokens: cutlass.Constexpr[int] = MAX_TOKENS,
) -> None:
    """8-warp m16n8k16 BF16 Tensor-Core GEMV with overlapped cluster init & SMEM warp reduce."""
    k_per_cta: cutlass.Constexpr[int] = k_in // split_k
    k_per_warp: cutlass.Constexpr[int] = k_per_cta // NUM_WARPS
    iters: cutlass.Constexpr[int] = k_per_warp // K_STEP
    prefetch_depth: cutlass.Constexpr[int] = 4 if iters >= 4 else iters
    tile_elems: cutlass.Constexpr[int] = max_tokens * N_TILE

    if cutlass.const_expr(split_k > 1):
        if tidx == cutlass.Int32(0):
            prims.mbarrier_init(mbar, 1)
            if k_split == cutlass.Int32(0):
                prims.mbarrier_arrive_expect_tx(mbar, (split_k - 1) * tile_elems * 4)
        prims.fence_mbarrier_init()
        prims.barrier_cluster_arrive_relaxed()

    gid = lane >> cutlass.Int32(2)
    tid4 = lane & cutlass.Int32(3)
    n_base = n_tile * cutlass.Int32(N_TILE)
    k_warp_base = k_split * cutlass.Int32(k_per_cta) + warp_id * cutlass.Int32(k_per_warp)

    w_lo_base = w_ptr + (
        cutlass.Int64(n_base + gid) * cutlass.Int64(k_in)
        + cutlass.Int64(k_warp_base + tid4 * cutlass.Int32(8))
    ) * cutlass.Int64(2)
    w_hi_base = w_lo_base + cutlass.Int64(8 * k_in * 2)

    # Prefetch cold HBM weight tiles before PDL WAIT to overlap with prior kernel tail & cluster init.
    w_lo_buf = [
        _ld_global_cs_v4_i32(w_lo_base + cutlass.Int64(p * 64)) for p in range(prefetch_depth)
    ]
    w_hi_buf = [
        _ld_global_cs_v4_i32(w_hi_base + cutlass.Int64(p * 64)) for p in range(prefetch_depth)
    ]

    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_wait()

    tok_safe = cutlass.select_(gid < num_rows, gid, cutlass.Int32(0))
    x_base = x_ptr + (
        cutlass.Int64(tok_safe) * cutlass.Int64(k_in)
        + cutlass.Int64(k_warp_base + tid4 * cutlass.Int32(8))
    ) * cutlass.Int64(2)
    xv_cur = _ld_global_ca_v4_i32(x_base)
    d0 = cutlass.Float32(0.0)
    d1 = cutlass.Float32(0.0)
    d2 = cutlass.Float32(0.0)
    d3 = cutlass.Float32(0.0)

    if cutlass.const_expr(max_tokens == 16):
        tok_hi = gid + cutlass.Int32(8)
        tok_safe_hi = cutlass.select_(tok_hi < num_rows, tok_hi, cutlass.Int32(0))
        x_base_hi = x_ptr + (
            cutlass.Int64(tok_safe_hi) * cutlass.Int64(k_in)
            + cutlass.Int64(k_warp_base + tid4 * cutlass.Int32(8))
        ) * cutlass.Int64(2)
        xv_hi_cur = _ld_global_ca_v4_i32(x_base_hi)
        e0 = cutlass.Float32(0.0)
        e1 = cutlass.Float32(0.0)
        e2 = cutlass.Float32(0.0)
        e3 = cutlass.Float32(0.0)

        for it in cutlass.range_constexpr(iters):
            slot: cutlass.Constexpr[int] = it % prefetch_depth
            cur_lo = w_lo_buf[slot]
            cur_hi = w_hi_buf[slot]
            if cutlass.const_expr(it + 1 < iters):
                xv_nxt = _ld_global_ca_v4_i32(x_base + cutlass.Int64((it + 1) * 64))
                xv_hi_nxt = _ld_global_ca_v4_i32(x_base_hi + cutlass.Int64((it + 1) * 64))
            if cutlass.const_expr(it + prefetch_depth < iters):
                nxt_off: cutlass.Constexpr[int] = (it + prefetch_depth) * 64
                w_lo_buf[slot] = _ld_global_cs_v4_i32(w_lo_base + cutlass.Int64(nxt_off))
                w_hi_buf[slot] = _ld_global_cs_v4_i32(w_hi_base + cutlass.Int64(nxt_off))
            d0, d1, d2, d3 = _mma_m16n8k16_bf16(
                cur_lo[0], cur_hi[0], cur_lo[1], cur_hi[1], xv_cur[0], xv_cur[1], d0, d1, d2, d3
            )
            e0, e1, e2, e3 = _mma_m16n8k16_bf16(
                cur_lo[0],
                cur_hi[0],
                cur_lo[1],
                cur_hi[1],
                xv_hi_cur[0],
                xv_hi_cur[1],
                e0,
                e1,
                e2,
                e3,
            )
            d0, d1, d2, d3 = _mma_m16n8k16_bf16(
                cur_lo[2], cur_hi[2], cur_lo[3], cur_hi[3], xv_cur[2], xv_cur[3], d0, d1, d2, d3
            )
            e0, e1, e2, e3 = _mma_m16n8k16_bf16(
                cur_lo[2],
                cur_hi[2],
                cur_lo[3],
                cur_hi[3],
                xv_hi_cur[2],
                xv_hi_cur[3],
                e0,
                e1,
                e2,
                e3,
            )
            if cutlass.const_expr(it + 1 < iters):
                xv_cur = xv_nxt
                xv_hi_cur = xv_hi_nxt

        t_even = tid4 * cutlass.Int32(2)
        t_odd = t_even + cutlass.Int32(1)
        w_off = warp_id * cutlass.Int32(tile_elems)
        s_part.store(d0, idx=w_off + t_even * cutlass.Int32(16) + gid)
        s_part.store(d1, idx=w_off + t_odd * cutlass.Int32(16) + gid)
        s_part.store(d2, idx=w_off + t_even * cutlass.Int32(16) + gid + cutlass.Int32(8))
        s_part.store(d3, idx=w_off + t_odd * cutlass.Int32(16) + gid + cutlass.Int32(8))
        s_part.store(e0, idx=w_off + (t_even + cutlass.Int32(8)) * cutlass.Int32(16) + gid)
        s_part.store(e1, idx=w_off + (t_odd + cutlass.Int32(8)) * cutlass.Int32(16) + gid)
        s_part.store(
            e2, idx=w_off + (t_even + cutlass.Int32(8)) * cutlass.Int32(16) + gid + cutlass.Int32(8)
        )
        s_part.store(
            e3, idx=w_off + (t_odd + cutlass.Int32(8)) * cutlass.Int32(16) + gid + cutlass.Int32(8)
        )
    else:
        for it in cutlass.range_constexpr(iters):
            slot: cutlass.Constexpr[int] = it % prefetch_depth
            cur_lo = w_lo_buf[slot]
            cur_hi = w_hi_buf[slot]
            if cutlass.const_expr(it + 1 < iters):
                xv_nxt = _ld_global_ca_v4_i32(x_base + cutlass.Int64((it + 1) * 64))
            if cutlass.const_expr(it + prefetch_depth < iters):
                nxt_off: cutlass.Constexpr[int] = (it + prefetch_depth) * 64
                w_lo_buf[slot] = _ld_global_cs_v4_i32(w_lo_base + cutlass.Int64(nxt_off))
                w_hi_buf[slot] = _ld_global_cs_v4_i32(w_hi_base + cutlass.Int64(nxt_off))
            d0, d1, d2, d3 = _mma_m16n8k16_bf16(
                cur_lo[0], cur_hi[0], cur_lo[1], cur_hi[1], xv_cur[0], xv_cur[1], d0, d1, d2, d3
            )
            d0, d1, d2, d3 = _mma_m16n8k16_bf16(
                cur_lo[2], cur_hi[2], cur_lo[3], cur_hi[3], xv_cur[2], xv_cur[3], d0, d1, d2, d3
            )
            if cutlass.const_expr(it + 1 < iters):
                xv_cur = xv_nxt

        t_even = tid4 * cutlass.Int32(2)
        t_odd = t_even + cutlass.Int32(1)
        w_off = warp_id * cutlass.Int32(tile_elems)
        s_part.store(d0, idx=w_off + t_even * cutlass.Int32(16) + gid)
        s_part.store(d1, idx=w_off + t_odd * cutlass.Int32(16) + gid)
        s_part.store(d2, idx=w_off + t_even * cutlass.Int32(16) + gid + cutlass.Int32(8))
        s_part.store(d3, idx=w_off + t_odd * cutlass.Int32(16) + gid + cutlass.Int32(8))

    cute.arch.sync_threads()

    if tidx < cutlass.Int32(tile_elems):
        s_part.store(_sum8_smem(s_part, tidx, tile_elems), idx=tidx)

    cute.arch.sync_threads()

    if cutlass.const_expr(split_k > 1):
        prims.barrier_cluster_wait()


class Ml4WkvARmsnormRopeAppendKernel:
    """Single-launch 63L BF16 Tensor-Core cluster split-K wkv_a + RMSNorm + RoPE + append."""

    def __init__(
        self,
        k_in: int,
        split_k: int,
        is_rope: bool,
        tpb: int,
        pos_i64: bool,
        use_pdl: bool,
        max_tokens: int = MAX_TOKENS,
    ):
        assert split_k in VALID_CLUSTER_SPLITS
        assert k_in % (split_k * NUM_WARPS * K_STEP) == 0
        assert max_tokens in SUPPORTED_MAX_TOKENS
        self.k_in = k_in
        self.split_k = split_k
        self.is_rope = is_rope
        self.tpb = tpb
        self.pos_i64 = pos_i64
        self.use_pdl = use_pdl
        self.max_tokens = max_tokens

    @cute.kernel
    def kernel(
        self,
        x_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        num_rows: cutlass.Int32,
        kv_norm_ptr: cutlass.Int64,
        eps: cutlass.Float32,
        pos_ptr: cutlass.Int64,
        table_ptr: cutlass.Int64,
        max_pos: cutlass.Int32,
        req_ptr: cutlass.Int64,
        bt_ptr: cutlass.Int64,
        bt_stride: cutlass.Int32,
        bt_rows: cutlass.Int32,
        bt_cols: cutlass.Int32,
        pool_ptr: cutlass.Int64,
        num_blocks: cutlass.Int32,
        owners: cutlass.Int32,
        pool_row: cutlass.Int32,
        red_ptr: cutlass.Int64,
        bar_ptr: cutlass.Int64,
    ) -> None:
        k_in: cutlass.Constexpr[int] = self.k_in
        split_k: cutlass.Constexpr[int] = self.split_k
        is_rope: cutlass.Constexpr[bool] = self.is_rope
        tpb: cutlass.Constexpr[int] = self.tpb
        pos_i64: cutlass.Constexpr[bool] = self.pos_i64
        max_tokens: cutlass.Constexpr[int] = self.max_tokens
        tile_elems: cutlass.Constexpr[int] = max_tokens * N_TILE
        tile_v4: cutlass.Constexpr[int] = tile_elems // 4
        tok_passes: cutlass.Constexpr[int] = max_tokens // NUM_WARPS
        mb_elems: cutlass.Constexpr[int] = (split_k - 1) * tile_elems if split_k > 1 else 4

        tidx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        warp_id = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)
        n_tile = bx // cutlass.Int32(split_k)
        k_split = bx % cutlass.Int32(split_k)
        n_base = n_tile * cutlass.Int32(N_TILE)

        s_part = cutlass.Array(
            cutlass.Float32,
            NUM_WARPS * tile_elems,
            space=cutlass.AddressSpace.smem,
            alignment=16,
        )
        s_mb = cutlass.Array(
            cutlass.Float32,
            mb_elems,
            space=cutlass.AddressSpace.smem,
            alignment=16,
        )
        mbar = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
        s_flag = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem, alignment=4)

        _tc_splitk_gemv_to_smem(
            x_ptr,
            w_ptr,
            num_rows,
            s_part,
            mbar,
            tidx,
            n_tile,
            k_split,
            warp_id,
            lane,
            k_in,
            split_k,
            self.use_pdl,
            max_tokens,
        )

        # Level-1 hardware cluster DSMEM reduction: non-zero ranks fire 1 st.async.v4 and exit.
        if k_split != cutlass.Int32(0):
            if cutlass.const_expr(split_k > 1):
                if tidx < cutlass.Int32(tile_v4):
                    v0, v1, v2, v3 = _ld_shared_v4_f32(
                        s_part.subview(tidx * cutlass.Int32(4)).data_ptr()
                    )
                    dst = _mapa_u32(
                        s_mb.subview(
                            (k_split - cutlass.Int32(1)) * cutlass.Int32(tile_elems)
                            + tidx * cutlass.Int32(4)
                        ).data_ptr(),
                        cutlass.Int32(0),
                    )
                    mb = _mapa_u32(mbar.data_ptr(), cutlass.Int32(0))
                    _st_async_v4(
                        dst,
                        v0.bitcast(cutlass.Int32),
                        v1.bitcast(cutlass.Int32),
                        v2.bitcast(cutlass.Int32),
                        v3.bitcast(cutlass.Int32),
                        mb,
                    )
        else:
            if cutlass.const_expr(is_rope) and (n_tile >= cutlass.Int32(32)):
                # Tiles 32..35 (k_pe, 64 cols): rotate and scatter directly without global barrier.
                if tidx < cutlass.Int32(tile_v4):
                    v0, v1, v2, v3 = _ld_shared_v4_f32(
                        s_part.subview(tidx * cutlass.Int32(4)).data_ptr()
                    )
                    if cutlass.const_expr(split_k > 1):
                        while not _test_wait_cluster(mbar.data_ptr(), 0):
                            pass
                        for ks in cutlass.range_constexpr(1, split_k):
                            p0, p1, p2, p3 = _ld_shared_v4_f32(
                                s_mb.subview(
                                    cutlass.Int32((ks - 1) * tile_elems) + tidx * cutlass.Int32(4)
                                ).data_ptr()
                            )
                            v0 = _add_rn(v0, p0)
                            v1 = _add_rn(v1, p1)
                            v2 = _add_rn(v2, p2)
                            v3 = _add_rn(v3, p3)
                    tok = tidx >> cutlass.Int32(2)
                    g4 = tidx & cutlass.Int32(3)
                    if tok < num_rows:
                        if cutlass.const_expr(pos_i64):
                            pos_raw_64 = _ld_global_i64(
                                pos_ptr + cutlass.Int64(tok) * cutlass.Int64(8)
                            )
                            pos_nonneg = pos_raw_64 >= cutlass.Int64(0)
                            pos_i32 = _ld_global_pos_i64_clamped(
                                pos_ptr + cutlass.Int64(tok) * cutlass.Int64(8)
                            )
                        else:
                            pos_s32 = _ld_global_s32(
                                pos_ptr + cutlass.Int64(tok) * cutlass.Int64(4)
                            )
                            pos_nonneg = pos_s32 >= cutlass.Int32(0)
                            pos_i32 = cutlass.select_(pos_nonneg, pos_s32, cutlass.Int32(0))
                        req_i32 = _ld_global_s32(req_ptr + cutlass.Int64(tok) * cutlass.Int64(4))
                        page_idx = pos_i32 // cutlass.Int32(tpb)
                        in_bt = (
                            (req_i32 >= cutlass.Int32(0))
                            & (req_i32 < bt_rows)
                            & pos_nonneg
                            & (page_idx < bt_cols)
                        )
                        block_i32 = cutlass.Int32(-1)
                        if in_bt:
                            block_i32 = _ld_global_s32(
                                bt_ptr
                                + (
                                    cutlass.Int64(req_i32) * cutlass.Int64(bt_stride)
                                    + cutlass.Int64(page_idx)
                                )
                                * cutlass.Int64(4)
                            )
                        if in_bt & (block_i32 >= cutlass.Int32(0)) & (block_i32 < num_blocks):
                            k0_v = _bf16_round(v0)
                            k1_v = _bf16_round(v1)
                            k2_v = _bf16_round(v2)
                            k3_v = _bf16_round(v3)
                            safe_pos = cutlass.select_(pos_i32 > max_pos, max_pos, pos_i32)
                            pair0 = (n_tile - cutlass.Int32(32)) * cutlass.Int32(
                                8
                            ) + g4 * cutlass.Int32(2)
                            t_base = cutlass.Int64(safe_pos) * cutlass.Int64(64) + cutlass.Int64(
                                pair0
                            )
                            c0_i, c1_i = _ld_global_v2_i32(table_ptr + t_base * cutlass.Int64(4))
                            s0_i, s1_i = _ld_global_v2_i32(
                                table_ptr + (t_base + cutlass.Int64(32)) * cutlass.Int64(4)
                            )
                            cos0 = c0_i.bitcast(cutlass.Float32)
                            cos1 = c1_i.bitcast(cutlass.Float32)
                            sin0 = s0_i.bitcast(cutlass.Float32)
                            sin1 = s1_i.bitcast(cutlass.Float32)
                            y0 = _add_rn(
                                _mul_rn(k0_v, cos0),
                                _mul_rn(cutlass.Float32(-1.0), _mul_rn(k1_v, sin0)),
                            )
                            y1 = _add_rn(_mul_rn(k0_v, sin0), _mul_rn(k1_v, cos0))
                            y2 = _add_rn(
                                _mul_rn(k2_v, cos1),
                                _mul_rn(cutlass.Float32(-1.0), _mul_rn(k3_v, sin1)),
                            )
                            y3 = _add_rn(_mul_rn(k2_v, sin1), _mul_rn(k3_v, cos1))
                            base_b = (
                                (
                                    cutlass.Int64(block_i32) * cutlass.Int64(owners)
                                    + cutlass.Int64(pool_row)
                                )
                                * cutlass.Int64(tpb)
                                + cutlass.Int64(pos_i32 % cutlass.Int32(tpb))
                            ) * cutlass.Int64(TOKEN_BYTES)
                            r_off = (
                                (n_tile - cutlass.Int32(32)) * cutlass.Int32(16)
                                + g4 * cutlass.Int32(4)
                            ) * cutlass.Int32(2)
                            _st_global_v2_i32(
                                pool_ptr
                                + base_b
                                + cutlass.Int64(ROPE_OFFSET)
                                + cutlass.Int64(r_off),
                                _bf16x2_word(y0, y1),
                                _bf16x2_word(y2, y3),
                            )
            else:
                # Tiles 0..31 (c_kv, 512 cols): write BF16 red_ptr[max_tokens, 512], single L2 atomic.
                if tidx < cutlass.Int32(tile_v4):
                    v0, v1, v2, v3 = _ld_shared_v4_f32(
                        s_part.subview(tidx * cutlass.Int32(4)).data_ptr()
                    )
                    if cutlass.const_expr(split_k > 1):
                        while not _test_wait_cluster(mbar.data_ptr(), 0):
                            pass
                        for ks in cutlass.range_constexpr(1, split_k):
                            p0, p1, p2, p3 = _ld_shared_v4_f32(
                                s_mb.subview(
                                    cutlass.Int32((ks - 1) * tile_elems) + tidx * cutlass.Int32(4)
                                ).data_ptr()
                            )
                            v0 = _add_rn(v0, p0)
                            v1 = _add_rn(v1, p1)
                            v2 = _add_rn(v2, p2)
                            v3 = _add_rn(v3, p3)
                    tok = tidx >> cutlass.Int32(2)
                    g4 = tidx & cutlass.Int32(3)
                    if tok < num_rows:
                        col4 = n_base + g4 * cutlass.Int32(4)
                        _st_global_v2_i32(
                            red_ptr
                            + (cutlass.Int64(tok) * cutlass.Int64(DIM_NOPE) + cutlass.Int64(col4))
                            * cutlass.Int64(2),
                            _bf16x2_word(v0, v1),
                            _bf16x2_word(v2, v3),
                        )
                cute.arch.sync_threads()
                if tidx == cutlass.Int32(0):
                    old_n = _atom_add_acq_rel_gpu_u32(bar_ptr, cutlass.Int32(1))
                    is_last = (old_n + cutlass.Int32(1)) == cutlass.Int32(32)
                    if is_last:
                        _st_global_i32(bar_ptr, cutlass.Int32(0))
                    s_flag.store(
                        cutlass.select_(is_last, cutlass.Int32(2), cutlass.Int32(0)), idx=0
                    )
                cute.arch.sync_threads()

                # Final CTA: 8 warps read BF16 red_ptr[max_tokens, 512] -> RMSNorm -> FP8 -> scatter.
                if s_flag.load(idx=0) == cutlass.Int32(2):
                    for tp in cutlass.range_constexpr(tok_passes):
                        t_cur = warp_id + cutlass.Int32(tp * NUM_WARPS)
                        if t_cur < num_rows:
                            if cutlass.const_expr(pos_i64):
                                pos_raw_64 = _ld_global_i64(
                                    pos_ptr + cutlass.Int64(t_cur) * cutlass.Int64(8)
                                )
                                pos_nonneg = pos_raw_64 >= cutlass.Int64(0)
                                pos_i32 = _ld_global_pos_i64_clamped(
                                    pos_ptr + cutlass.Int64(t_cur) * cutlass.Int64(8)
                                )
                            else:
                                pos_s32 = _ld_global_s32(
                                    pos_ptr + cutlass.Int64(t_cur) * cutlass.Int64(4)
                                )
                                pos_nonneg = pos_s32 >= cutlass.Int32(0)
                                pos_i32 = cutlass.select_(pos_nonneg, pos_s32, cutlass.Int32(0))
                            req_i32 = _ld_global_s32(
                                req_ptr + cutlass.Int64(t_cur) * cutlass.Int64(4)
                            )
                            page_idx = pos_i32 // cutlass.Int32(tpb)
                            in_bt = (
                                (req_i32 >= cutlass.Int32(0))
                                & (req_i32 < bt_rows)
                                & pos_nonneg
                                & (page_idx < bt_cols)
                            )
                            block_i32 = cutlass.Int32(-1)
                            if in_bt:
                                block_i32 = _ld_global_s32(
                                    bt_ptr
                                    + (
                                        cutlass.Int64(req_i32) * cutlass.Int64(bt_stride)
                                        + cutlass.Int64(page_idx)
                                    )
                                    * cutlass.Int64(4)
                                )
                            if in_bt & (block_i32 >= cutlass.Int32(0)) & (block_i32 < num_blocks):
                                tile_idx = lane >> cutlass.Int32(3)
                                sub8 = lane & cutlass.Int32(7)
                                col0 = tile_idx * cutlass.Int32(128) + sub8 * cutlass.Int32(16)

                                r_base = red_ptr + (
                                    cutlass.Int64(t_cur) * cutlass.Int64(DIM_NOPE)
                                    + cutlass.Int64(col0)
                                ) * cutlass.Int64(2)
                                rv0 = _ld_global_cg_v4_i32(r_base)
                                rv1 = _ld_global_cg_v4_i32(r_base + cutlass.Int64(16))
                                c_f32 = []
                                lsq = cutlass.Float32(0.0)
                                for ci in cutlass.range_constexpr(4):
                                    b0 = _unpack_bf16x2_lo_f32(rv0[ci])
                                    b1 = _unpack_bf16x2_hi_f32(rv0[ci])
                                    c_f32.append(b0)
                                    c_f32.append(b1)
                                    lsq = _fma_rn(b0, b0, lsq)
                                    lsq = _fma_rn(b1, b1, lsq)
                                for ci in cutlass.range_constexpr(4):
                                    b0 = _unpack_bf16x2_lo_f32(rv1[ci])
                                    b1 = _unpack_bf16x2_hi_f32(rv1[ci])
                                    c_f32.append(b0)
                                    c_f32.append(b1)
                                    lsq = _fma_rn(b0, b0, lsq)
                                    lsq = _fma_rn(b1, b1, lsq)

                                total_ssq = _warp_reduce_sum(lsq)
                                mean_sq = _mul_rn(total_ssq, cutlass.Float32(1.0 / 512.0))
                                rstd = _div_rn(
                                    cutlass.Float32(1.0), _sqrt_rn_f32(_add_rn(mean_sq, eps))
                                )

                                w_base = kv_norm_ptr + cutlass.Int64(col0) * cutlass.Int64(2)
                                nw0 = _ld_global_ca_v4_i32(w_base)
                                nw1 = _ld_global_ca_v4_i32(w_base + cutlass.Int64(16))

                                nv = []
                                amax = cutlass.Float32(0.0)
                                for ci in cutlass.range_constexpr(4):
                                    v0 = _bf16_round(
                                        _mul_rn(
                                            _mul_rn(c_f32[ci * 2], rstd),
                                            _unpack_bf16x2_lo_f32(nw0[ci]),
                                        )
                                    )
                                    v1 = _bf16_round(
                                        _mul_rn(
                                            _mul_rn(c_f32[ci * 2 + 1], rstd),
                                            _unpack_bf16x2_hi_f32(nw0[ci]),
                                        )
                                    )
                                    nv.append(v0)
                                    nv.append(v1)
                                    amax = _absmax(_absmax(amax, v0), v1)
                                for ci in cutlass.range_constexpr(4):
                                    v0 = _bf16_round(
                                        _mul_rn(
                                            _mul_rn(c_f32[8 + ci * 2], rstd),
                                            _unpack_bf16x2_lo_f32(nw1[ci]),
                                        )
                                    )
                                    v1 = _bf16_round(
                                        _mul_rn(
                                            _mul_rn(c_f32[8 + ci * 2 + 1], rstd),
                                            _unpack_bf16x2_hi_f32(nw1[ci]),
                                        )
                                    )
                                    nv.append(v0)
                                    nv.append(v1)
                                    amax = _absmax(_absmax(amax, v0), v1)

                                amax = cute.arch.fmax(amax, _shfl_bfly_f32_mask(amax, 1, -1))
                                amax = cute.arch.fmax(amax, _shfl_bfly_f32_mask(amax, 2, -1))
                                amax = cute.arch.fmax(amax, _shfl_bfly_f32_mask(amax, 4, -1))
                                ratio = cute.arch.fmax(
                                    _div_rn(amax, cutlass.Float32(FP8_MAX)),
                                    cutlass.Float32(MLA_SCALE_FLOOR),
                                )
                                scale = _pow2_ceil_f32(ratio)
                                inv_scale = _div_rn(cutlass.Float32(1.0), scale)
                                q0 = _e4m3x4(
                                    _mul_rn(nv[0], inv_scale),
                                    _mul_rn(nv[1], inv_scale),
                                    _mul_rn(nv[2], inv_scale),
                                    _mul_rn(nv[3], inv_scale),
                                )
                                q1 = _e4m3x4(
                                    _mul_rn(nv[4], inv_scale),
                                    _mul_rn(nv[5], inv_scale),
                                    _mul_rn(nv[6], inv_scale),
                                    _mul_rn(nv[7], inv_scale),
                                )
                                q2 = _e4m3x4(
                                    _mul_rn(nv[8], inv_scale),
                                    _mul_rn(nv[9], inv_scale),
                                    _mul_rn(nv[10], inv_scale),
                                    _mul_rn(nv[11], inv_scale),
                                )
                                q3 = _e4m3x4(
                                    _mul_rn(nv[12], inv_scale),
                                    _mul_rn(nv[13], inv_scale),
                                    _mul_rn(nv[14], inv_scale),
                                    _mul_rn(nv[15], inv_scale),
                                )
                                base_b = (
                                    (
                                        cutlass.Int64(block_i32) * cutlass.Int64(owners)
                                        + cutlass.Int64(pool_row)
                                    )
                                    * cutlass.Int64(tpb)
                                    + cutlass.Int64(pos_i32 % cutlass.Int32(tpb))
                                ) * cutlass.Int64(TOKEN_BYTES)
                                _st_global_v4_i32(
                                    pool_ptr + base_b + cutlass.Int64(col0), q0, q1, q2, q3
                                )
                                if sub8 == cutlass.Int32(0):
                                    _st_global_f32(
                                        pool_ptr
                                        + base_b
                                        + cutlass.Int64(SCALE_OFFSET)
                                        + cutlass.Int64(tile_idx * cutlass.Int32(4)),
                                        scale,
                                    )
                                if cutlass.const_expr(not is_rope):
                                    _st_global_i32(
                                        pool_ptr
                                        + base_b
                                        + cutlass.Int64(ROPE_OFFSET)
                                        + cutlass.Int64(lane * cutlass.Int32(4)),
                                        cutlass.Int32(0),
                                    )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            if tidx == cutlass.Int32(0):
                cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        x_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        num_rows: cutlass.Int32,
        kv_norm_ptr: cutlass.Int64,
        eps: cutlass.Float32,
        pos_ptr: cutlass.Int64,
        table_ptr: cutlass.Int64,
        max_pos: cutlass.Int32,
        req_ptr: cutlass.Int64,
        bt_ptr: cutlass.Int64,
        bt_stride: cutlass.Int32,
        bt_rows: cutlass.Int32,
        bt_cols: cutlass.Int32,
        pool_ptr: cutlass.Int64,
        num_blocks: cutlass.Int32,
        owners: cutlass.Int32,
        pool_row: cutlass.Int32,
        red_ptr: cutlass.Int64,
        bar_ptr: cutlass.Int64,
        stream: cuda_driver.CUstream,
    ) -> None:
        n_cols = (DIM_NOPE + DIM_ROPE) if self.is_rope else DIM_NOPE
        grid_x = (n_cols // N_TILE) * self.split_k
        self.kernel(
            x_ptr,
            w_ptr,
            num_rows,
            kv_norm_ptr,
            eps,
            pos_ptr,
            table_ptr,
            max_pos,
            req_ptr,
            bt_ptr,
            bt_stride,
            bt_rows,
            bt_cols,
            pool_ptr,
            num_blocks,
            owners,
            pool_row,
            red_ptr,
            bar_ptr,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(self.split_k, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=1,
        )


Ml4WkvARmsnormRopeAppendKernel.kernel.set_name_prefix(
    Ml4WkvARmsnormRopeAppendKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class Ml4IxWkWpCacheUpdateKernel:
    """Single-launch 44L BF16 Tensor-Core cluster split-K ix_wk_wp + K-cache update."""

    def __init__(
        self,
        k_in: int,
        split_k: int,
        cache_contiguous: bool,
        pos_i64: bool,
        use_pdl: bool,
        include_wp: bool = True,
        max_tokens: int = MAX_TOKENS,
    ):
        assert split_k in VALID_CLUSTER_SPLITS
        assert k_in % (split_k * NUM_WARPS * K_STEP) == 0
        assert max_tokens in SUPPORTED_MAX_TOKENS
        self.k_in = k_in
        self.split_k = split_k
        self.cache_contiguous = cache_contiguous
        self.pos_i64 = pos_i64
        self.use_pdl = use_pdl
        self.include_wp = include_wp
        self.max_tokens = max_tokens

    @cute.kernel
    def kernel(
        self,
        x_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        num_rows: cutlass.Int32,
        k_norm_w_ptr: cutlass.Int64,
        k_norm_b_ptr: cutlass.Int64,
        pos_ptr: cutlass.Int64,
        table_ptr: cutlass.Int64,
        max_pos: cutlass.Int32,
        k_cache_ptr: cutlass.Int64,
        slot_fp8_ptr: cutlass.Int64,
        slot_scale_ptr: cutlass.Int64,
        kw_w_ptr: cutlass.Int64,
        cache_d1: cutlass.Int32,
        cache_d2: cutlass.Int32,
        cache_d3: cutlass.Int32,
        cache_s0: cutlass.Int64,
        cache_s1: cutlass.Int64,
        cache_s2: cutlass.Int64,
        cache_s3: cutlass.Int64,
        red_ptr: cutlass.Int64,
        bar_ptr: cutlass.Int64,
    ) -> None:
        k_in: cutlass.Constexpr[int] = self.k_in
        split_k: cutlass.Constexpr[int] = self.split_k
        cache_contiguous: cutlass.Constexpr[bool] = self.cache_contiguous
        pos_i64: cutlass.Constexpr[bool] = self.pos_i64
        include_wp: cutlass.Constexpr[bool] = self.include_wp
        max_tokens: cutlass.Constexpr[int] = self.max_tokens
        tile_elems: cutlass.Constexpr[int] = max_tokens * N_TILE
        tile_v4: cutlass.Constexpr[int] = tile_elems // 4
        epilogue_warps: cutlass.Constexpr[int] = max_tokens // 2
        mb_elems: cutlass.Constexpr[int] = (split_k - 1) * tile_elems if split_k > 1 else 4

        tidx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        warp_id = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)
        n_tile = bx // cutlass.Int32(split_k)
        k_split = bx % cutlass.Int32(split_k)
        n_base = n_tile * cutlass.Int32(N_TILE)

        s_part = cutlass.Array(
            cutlass.Float32,
            NUM_WARPS * tile_elems,
            space=cutlass.AddressSpace.smem,
            alignment=16,
        )
        s_mb = cutlass.Array(
            cutlass.Float32,
            mb_elems,
            space=cutlass.AddressSpace.smem,
            alignment=16,
        )
        mbar = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem, alignment=8)
        s_flag = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem, alignment=4)

        _tc_splitk_gemv_to_smem(
            x_ptr,
            w_ptr,
            num_rows,
            s_part,
            mbar,
            tidx,
            n_tile,
            k_split,
            warp_id,
            lane,
            k_in,
            split_k,
            self.use_pdl,
            max_tokens,
        )

        # Level-1 hardware cluster DSMEM reduction: non-zero ranks fire 1 st.async.v4 and exit.
        if k_split != cutlass.Int32(0):
            if cutlass.const_expr(split_k > 1):
                if tidx < cutlass.Int32(tile_v4):
                    v0, v1, v2, v3 = _ld_shared_v4_f32(
                        s_part.subview(tidx * cutlass.Int32(4)).data_ptr()
                    )
                    dst = _mapa_u32(
                        s_mb.subview(
                            (k_split - cutlass.Int32(1)) * cutlass.Int32(tile_elems)
                            + tidx * cutlass.Int32(4)
                        ).data_ptr(),
                        cutlass.Int32(0),
                    )
                    mb = _mapa_u32(mbar.data_ptr(), cutlass.Int32(0))
                    _st_async_v4(
                        dst,
                        v0.bitcast(cutlass.Int32),
                        v1.bitcast(cutlass.Int32),
                        v2.bitcast(cutlass.Int32),
                        v3.bitcast(cutlass.Int32),
                        mb,
                    )
        else:
            if cutlass.const_expr(include_wp) and (n_tile >= cutlass.Int32(8)):
                # Tiles 8..9 (kw_w, 32 cols): write out_kw_w directly with zero global atomics.
                if tidx < cutlass.Int32(tile_v4):
                    v0, v1, v2, v3 = _ld_shared_v4_f32(
                        s_part.subview(tidx * cutlass.Int32(4)).data_ptr()
                    )
                    if cutlass.const_expr(split_k > 1):
                        while not _test_wait_cluster(mbar.data_ptr(), 0):
                            pass
                        for ks in cutlass.range_constexpr(1, split_k):
                            p0, p1, p2, p3 = _ld_shared_v4_f32(
                                s_mb.subview(
                                    cutlass.Int32((ks - 1) * tile_elems) + tidx * cutlass.Int32(4)
                                ).data_ptr()
                            )
                            v0 = _add_rn(v0, p0)
                            v1 = _add_rn(v1, p1)
                            v2 = _add_rn(v2, p2)
                            v3 = _add_rn(v3, p3)
                    tok = tidx >> cutlass.Int32(2)
                    g4 = tidx & cutlass.Int32(3)
                    if tok < num_rows:
                        kw_col = (n_tile - cutlass.Int32(8)) * cutlass.Int32(
                            16
                        ) + g4 * cutlass.Int32(4)
                        _st_global_v2_i32(
                            kw_w_ptr
                            + (cutlass.Int64(tok) * cutlass.Int64(32) + cutlass.Int64(kw_col))
                            * cutlass.Int64(2),
                            _bf16x2_word(v0, v1),
                            _bf16x2_word(v2, v3),
                        )
            else:
                # Tiles 0..7 (k_cache, 128 cols): write BF16 red_ptr[max_tokens, 128], 1 L2 atomic.
                if tidx < cutlass.Int32(tile_v4):
                    v0, v1, v2, v3 = _ld_shared_v4_f32(
                        s_part.subview(tidx * cutlass.Int32(4)).data_ptr()
                    )
                    if cutlass.const_expr(split_k > 1):
                        while not _test_wait_cluster(mbar.data_ptr(), 0):
                            pass
                        for ks in cutlass.range_constexpr(1, split_k):
                            p0, p1, p2, p3 = _ld_shared_v4_f32(
                                s_mb.subview(
                                    cutlass.Int32((ks - 1) * tile_elems) + tidx * cutlass.Int32(4)
                                ).data_ptr()
                            )
                            v0 = _add_rn(v0, p0)
                            v1 = _add_rn(v1, p1)
                            v2 = _add_rn(v2, p2)
                            v3 = _add_rn(v3, p3)
                    tok = tidx >> cutlass.Int32(2)
                    g4 = tidx & cutlass.Int32(3)
                    if tok < num_rows:
                        col4 = n_base + g4 * cutlass.Int32(4)
                        _st_global_v2_i32(
                            red_ptr
                            + (cutlass.Int64(tok) * cutlass.Int64(128) + cutlass.Int64(col4))
                            * cutlass.Int64(2),
                            _bf16x2_word(v0, v1),
                            _bf16x2_word(v2, v3),
                        )
                cute.arch.sync_threads()
                if tidx == cutlass.Int32(0):
                    old_n = _atom_add_acq_rel_gpu_u32(bar_ptr, cutlass.Int32(1))
                    is_last = (old_n + cutlass.Int32(1)) == cutlass.Int32(8)
                    if is_last:
                        _st_global_i32(bar_ptr, cutlass.Int32(0))
                    s_flag.store(
                        cutlass.select_(is_last, cutlass.Int32(2), cutlass.Int32(0)), idx=0
                    )
                cute.arch.sync_threads()

                # Final CTA (from tiles 0..7): warps 0..epilogue_warps-1 update k_cache from red_ptr.
                if s_flag.load(idx=0) == cutlass.Int32(2):
                    if warp_id < cutlass.Int32(epilogue_warps):
                        row_in_block = warp_id * cutlass.Int32(2) + (lane >> cutlass.Int32(4))
                        lane16 = lane & cutlass.Int32(15)
                        t_safe = cutlass.select_(
                            row_in_block < num_rows, row_in_block, cutlass.Int32(0)
                        )
                        base_col = lane16 * cutlass.Int32(4)
                        sec_col = base_col + cutlass.Int32(64)

                        px0, px1 = _ld_global_cg_v2_i32(
                            red_ptr
                            + (cutlass.Int64(t_safe) * cutlass.Int64(128) + cutlass.Int64(base_col))
                            * cutlass.Int64(2)
                        )
                        py0, py1 = _ld_global_cg_v2_i32(
                            red_ptr
                            + (cutlass.Int64(t_safe) * cutlass.Int64(128) + cutlass.Int64(sec_col))
                            * cutlass.Int64(2)
                        )
                        x0 = _unpack_bf16x2_lo_f32(px0)
                        x1 = _unpack_bf16x2_hi_f32(px0)
                        x2 = _unpack_bf16x2_lo_f32(px1)
                        x3 = _unpack_bf16x2_hi_f32(px1)
                        y0 = _unpack_bf16x2_lo_f32(py0)
                        y1 = _unpack_bf16x2_hi_f32(py0)
                        y2 = _unpack_bf16x2_lo_f32(py1)
                        y3 = _unpack_bf16x2_hi_f32(py1)

                        lsum = _add_rn(
                            _add_rn(_add_rn(x0, x1), _add_rn(x2, x3)),
                            _add_rn(_add_rn(y0, y1), _add_rn(y2, y3)),
                        )
                        lsum = _add_rn(lsum, _shfl_bfly_f32_mask(lsum, 8, -1))
                        lsum = _add_rn(lsum, _shfl_bfly_f32_mask(lsum, 4, -1))
                        lsum = _add_rn(lsum, _shfl_bfly_f32_mask(lsum, 2, -1))
                        lsum = _add_rn(lsum, _shfl_bfly_f32_mask(lsum, 1, -1))
                        mean = _mul_rn(lsum, cutlass.Float32(1.0 / 128.0))

                        neg_mean = _mul_rn(cutlass.Float32(-1.0), mean)
                        d0 = _add_rn(x0, neg_mean)
                        d1 = _add_rn(x1, neg_mean)
                        d2 = _add_rn(x2, neg_mean)
                        d3 = _add_rn(x3, neg_mean)
                        e0 = _add_rn(y0, neg_mean)
                        e1 = _add_rn(y1, neg_mean)
                        e2 = _add_rn(y2, neg_mean)
                        e3 = _add_rn(y3, neg_mean)
                        lsq = _add_rn(
                            _fma_rn(d0, d0, _fma_rn(d1, d1, _fma_rn(d2, d2, _mul_rn(d3, d3)))),
                            _fma_rn(e0, e0, _fma_rn(e1, e1, _fma_rn(e2, e2, _mul_rn(e3, e3)))),
                        )
                        lsq = _add_rn(lsq, _shfl_bfly_f32_mask(lsq, 8, -1))
                        lsq = _add_rn(lsq, _shfl_bfly_f32_mask(lsq, 4, -1))
                        lsq = _add_rn(lsq, _shfl_bfly_f32_mask(lsq, 2, -1))
                        lsq = _add_rn(lsq, _shfl_bfly_f32_mask(lsq, 1, -1))
                        var = _mul_rn(lsq, cutlass.Float32(1.0 / 128.0))
                        inv_std = _rsqrt_approx_f32(_add_rn(var, cutlass.Float32(IX_K_NORM_EPS)))

                        nw_x = _ld_global_ca_v4_i32(
                            k_norm_w_ptr + cutlass.Int64(base_col) * cutlass.Int64(4)
                        )
                        nb_x = _ld_global_ca_v4_i32(
                            k_norm_b_ptr + cutlass.Int64(base_col) * cutlass.Int64(4)
                        )
                        x0 = _bf16_round(
                            _fma_rn(
                                _mul_rn(d0, inv_std),
                                nw_x[0].bitcast(cutlass.Float32),
                                nb_x[0].bitcast(cutlass.Float32),
                            )
                        )
                        x1 = _bf16_round(
                            _fma_rn(
                                _mul_rn(d1, inv_std),
                                nw_x[1].bitcast(cutlass.Float32),
                                nb_x[1].bitcast(cutlass.Float32),
                            )
                        )
                        x2 = _bf16_round(
                            _fma_rn(
                                _mul_rn(d2, inv_std),
                                nw_x[2].bitcast(cutlass.Float32),
                                nb_x[2].bitcast(cutlass.Float32),
                            )
                        )
                        x3 = _bf16_round(
                            _fma_rn(
                                _mul_rn(d3, inv_std),
                                nw_x[3].bitcast(cutlass.Float32),
                                nb_x[3].bitcast(cutlass.Float32),
                            )
                        )

                        nw_y = _ld_global_ca_v4_i32(
                            k_norm_w_ptr + cutlass.Int64(sec_col) * cutlass.Int64(4)
                        )
                        nb_y = _ld_global_ca_v4_i32(
                            k_norm_b_ptr + cutlass.Int64(sec_col) * cutlass.Int64(4)
                        )
                        y0 = _bf16_round(
                            _fma_rn(
                                _mul_rn(e0, inv_std),
                                nw_y[0].bitcast(cutlass.Float32),
                                nb_y[0].bitcast(cutlass.Float32),
                            )
                        )
                        y1 = _bf16_round(
                            _fma_rn(
                                _mul_rn(e1, inv_std),
                                nw_y[1].bitcast(cutlass.Float32),
                                nb_y[1].bitcast(cutlass.Float32),
                            )
                        )
                        y2 = _bf16_round(
                            _fma_rn(
                                _mul_rn(e2, inv_std),
                                nw_y[2].bitcast(cutlass.Float32),
                                nb_y[2].bitcast(cutlass.Float32),
                            )
                        )
                        y3 = _bf16_round(
                            _fma_rn(
                                _mul_rn(e3, inv_std),
                                nw_y[3].bitcast(cutlass.Float32),
                                nb_y[3].bitcast(cutlass.Float32),
                            )
                        )

                        if cutlass.const_expr(pos_i64):
                            pos_i32 = _ld_global_pos_i64_clamped(
                                pos_ptr + cutlass.Int64(t_safe) * cutlass.Int64(8)
                            )
                        else:
                            pos_s32 = _ld_global_s32(
                                pos_ptr + cutlass.Int64(t_safe) * cutlass.Int64(4)
                            )
                            pos_i32 = cutlass.select_(
                                pos_s32 < cutlass.Int32(0), cutlass.Int32(0), pos_s32
                            )
                        safe_pos = cutlass.select_(pos_i32 > max_pos, max_pos, pos_i32)
                        t_base = cutlass.Int64(safe_pos) * cutlass.Int64(64)
                        td0 = cutlass.Int64(lane16 * cutlass.Int32(2))
                        c0_i, c1_i = _ld_global_v2_i32(
                            table_ptr + (t_base + td0) * cutlass.Int64(4)
                        )
                        s0_i, s1_i = _ld_global_v2_i32(
                            table_ptr + (t_base + cutlass.Int64(32) + td0) * cutlass.Int64(4)
                        )
                        cos0 = c0_i.bitcast(cutlass.Float32)
                        cos1 = c1_i.bitcast(cutlass.Float32)
                        sin0 = s0_i.bitcast(cutlass.Float32)
                        sin1 = s1_i.bitcast(cutlass.Float32)
                        rx0 = _bf16_round(
                            _add_rn(
                                _mul_rn(x0, cos0),
                                _mul_rn(cutlass.Float32(-1.0), _mul_rn(x1, sin0)),
                            )
                        )
                        rx1 = _bf16_round(_add_rn(_mul_rn(x1, cos0), _mul_rn(x0, sin0)))
                        rx2 = _bf16_round(
                            _add_rn(
                                _mul_rn(x2, cos1),
                                _mul_rn(cutlass.Float32(-1.0), _mul_rn(x3, sin1)),
                            )
                        )
                        rx3 = _bf16_round(_add_rn(_mul_rn(x3, cos1), _mul_rn(x2, sin1)))

                        lmax = _absmax(
                            _absmax(_absmax(_absmax(cutlass.Float32(0.0), rx0), rx1), rx2), rx3
                        )
                        lmax = _absmax(_absmax(_absmax(_absmax(lmax, y0), y1), y2), y3)
                        lmax = cute.arch.fmax(lmax, _shfl_bfly_f32_mask(lmax, 8, -1))
                        lmax = cute.arch.fmax(lmax, _shfl_bfly_f32_mask(lmax, 4, -1))
                        lmax = cute.arch.fmax(lmax, _shfl_bfly_f32_mask(lmax, 2, -1))
                        lmax = cute.arch.fmax(lmax, _shfl_bfly_f32_mask(lmax, 1, -1))
                        safe_amax = cute.arch.fmax(lmax, cutlass.Float32(IX_MIN_AMAX))

                        raw_scale = _mul_rn(safe_amax, cutlass.Float32(IX_INV_FP8_MAX))
                        sbits = raw_scale.bitcast(cutlass.Int32)
                        mant = sbits & cutlass.Int32(0x007FFFFF)
                        exp_b = (sbits & cutlass.Int32(0x7F800000)) + cutlass.select_(
                            mant != cutlass.Int32(0),
                            cutlass.Int32(0x00800000),
                            cutlass.Int32(0),
                        )
                        scale_f32 = exp_b.bitcast(cutlass.Float32)
                        inv_scale = (cutlass.Int32(0x7F000000) - exp_b).bitcast(cutlass.Float32)

                        p0 = _e4m3x4(
                            _mul_rn(rx0, inv_scale),
                            _mul_rn(rx1, inv_scale),
                            _mul_rn(rx2, inv_scale),
                            _mul_rn(rx3, inv_scale),
                        )
                        p1 = _e4m3x4(
                            _mul_rn(y0, inv_scale),
                            _mul_rn(y1, inv_scale),
                            _mul_rn(y2, inv_scale),
                            _mul_rn(y3, inv_scale),
                        )

                        if row_in_block < num_rows:
                            flat_fp8 = _ld_global_i64(
                                slot_fp8_ptr + cutlass.Int64(row_in_block) * cutlass.Int64(8)
                            )
                            flat_sc = _ld_global_i64(
                                slot_scale_ptr + cutlass.Int64(row_in_block) * cutlass.Int64(8)
                            )
                            if (flat_fp8 >= cutlass.Int64(0)) & (flat_sc >= cutlass.Int64(0)):
                                if cutlass.const_expr(cache_contiguous):
                                    off0 = flat_fp8 + cutlass.Int64(base_col)
                                    off1 = flat_fp8 + cutlass.Int64(sec_col)
                                else:
                                    off0 = _strided_4d_offset(
                                        flat_fp8 + cutlass.Int64(base_col),
                                        cache_d1,
                                        cache_d2,
                                        cache_d3,
                                        cache_s0,
                                        cache_s1,
                                        cache_s2,
                                        cache_s3,
                                    )
                                    off1 = _strided_4d_offset(
                                        flat_fp8 + cutlass.Int64(sec_col),
                                        cache_d1,
                                        cache_d2,
                                        cache_d3,
                                        cache_s0,
                                        cache_s1,
                                        cache_s2,
                                        cache_s3,
                                    )
                                _st_global_i32(k_cache_ptr + off0, p0)
                                _st_global_i32(k_cache_ptr + off1, p1)
                                if lane16 == cutlass.Int32(0):
                                    if cutlass.const_expr(cache_contiguous):
                                        off_sc = flat_sc
                                    else:
                                        off_sc = _strided_4d_offset(
                                            flat_sc,
                                            cache_d1,
                                            cache_d2,
                                            cache_d3,
                                            cache_s0,
                                            cache_s1,
                                            cache_s2,
                                            cache_s3,
                                        )
                                    _st_global_f32(k_cache_ptr + off_sc, scale_f32)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            if tidx == cutlass.Int32(0):
                cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        x_ptr: cutlass.Int64,
        w_ptr: cutlass.Int64,
        num_rows: cutlass.Int32,
        k_norm_w_ptr: cutlass.Int64,
        k_norm_b_ptr: cutlass.Int64,
        pos_ptr: cutlass.Int64,
        table_ptr: cutlass.Int64,
        max_pos: cutlass.Int32,
        k_cache_ptr: cutlass.Int64,
        slot_fp8_ptr: cutlass.Int64,
        slot_scale_ptr: cutlass.Int64,
        kw_w_ptr: cutlass.Int64,
        cache_d1: cutlass.Int32,
        cache_d2: cutlass.Int32,
        cache_d3: cutlass.Int32,
        cache_s0: cutlass.Int64,
        cache_s1: cutlass.Int64,
        cache_s2: cutlass.Int64,
        cache_s3: cutlass.Int64,
        red_ptr: cutlass.Int64,
        bar_ptr: cutlass.Int64,
        stream: cuda_driver.CUstream,
    ) -> None:
        n_tiles = 10 if self.include_wp else 8
        grid_x = n_tiles * self.split_k
        self.kernel(
            x_ptr,
            w_ptr,
            num_rows,
            k_norm_w_ptr,
            k_norm_b_ptr,
            pos_ptr,
            table_ptr,
            max_pos,
            k_cache_ptr,
            slot_fp8_ptr,
            slot_scale_ptr,
            kw_w_ptr,
            cache_d1,
            cache_d2,
            cache_d3,
            cache_s0,
            cache_s1,
            cache_s2,
            cache_s3,
            red_ptr,
            bar_ptr,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(THREADS, 1, 1),
            cluster=(self.split_k, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=1,
        )


Ml4IxWkWpCacheUpdateKernel.kernel.set_name_prefix(
    Ml4IxWkWpCacheUpdateKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)
