# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cluster-8 tcgen05 Markov W2+local-Gumbel-argmax with direct MNNVL Lamport epilogue push (SM100/SM103).

Serves DSpark ancestral temperature-only vanilla-Markov drafting (``1 <= B <= 16``, ``K`` steps,
``rank = 512``, ``shard_width % 1024 == 0``, ``tp_size * (shard_width // 1024) <= 256``) with a
zero-Triton full-PDL CuTe DSL pipeline:

1. :class:`K31MarkovInitEmbedKernel`: PDL-enabled anchor ``markov_w1[first_prev_tokens] -> emb``
   gather releasing step 0's weight preload immediately.
2. :class:`K31MarkovW2ClusterPushKernel` (``cta_m = 128``, ``cluster = (8, 1, 1)``,
   ``ab_stages = 3``, ``L2::EVICT_LAST``): Blackwell ``tcgen05`` TMA-pipelined GEMM whose
   epilogue stages FP32 ``bias`` into idle ``sA`` SMEM (zero extra SMEM for ``bias``), runs a
   unified vectorized 4-element-per-lane (``lds.v4`` / ``ld.v2`` / ``st.v4``) 1-warp-per-request
   local Gumbel-max (exact 64-bit Philox4x32-10 + ``_gumbel_fine``) and online softmax pass,
   reduces the 8 cluster CTAs into CTA 0 via ``st.async.shared::cluster``, and directly issues
   ``multimem.st.relaxed.sys.global.v4.f32`` into the MNNVL Lamport workspace (160 total slots
   for Kimi K3.1 across TP4/TP8/TP16/TP32).
3. :class:`LamportMarkovFinishKernel` (``grid = (B + 1, 1, 1)``, 256 threads, early-poll PDL):
   Polls the self-validating Lamport slots while clearing dirty stages in parallel on idle warps,
   reduces to the global token and ``(row_max, row_sum)``, waits for producer completion, releases
   the next step's weight preload, writes outputs, and gathers ``markov_w1[token] -> emb``.
4. :class:`K31MarkovNormalizeKernel`: PDL-enabled vectorized FP32 probability shard normalizer.
"""

from __future__ import annotations

import functools
import os
from typing import Optional

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm import lamport_allgather as _ag
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm import lamport_ar as _lam
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import splitk_chunked as _skc
from tensorrt_llm._torch.pyexecutor.sampler.ops.vanilla import GREEDY_TEMPERATURE_THRESHOLD

from . import lamport_markov_reduce as _lmr

#: Markov low-rank factor dimension (Kimi K3.1 DSpark).
MARKOV_RANK = 512
#: CacheHintSm90::EVICT_LAST (pins markov_w2_shard in L2 across all K draft steps).
_EVICT_LAST = 0x14F0000000000000
_CLUSTER_SIZE = 8
_CTA_M = 128
_DEFAULT_AB_STAGES = 3
_INT32_MAX = 0x7FFFFFFF
_EMPTY_INDEX_F32 = 2147483520.0
_PHILOX_M0 = "0xD2511F53"
_PHILOX_M1 = "0xCD9E8D57"
_PHILOX_W0 = "0x9E3779B9"
_PHILOX_W1 = "0xBB67AE85"
_INV_2_23 = "0f34000000"  # 2^-23 = 1 / 8388608.0
_NEG_LN2 = "0fBF317218"  # -ln(2)
_ENV_CLUSTER_PUSH_MARKOV = "TRTLLM_K31_MARKOV_CLUSTER_PUSH"

_SmemAllocator = getattr(getattr(cutlass, "memory", None), "SmemAllocator", utils.SmemAllocator)


def markov_cluster_push_enabled() -> bool:
    """Whether the fused Cluster-8 epilogue-push Markov chain is enabled (default True)."""
    return os.environ.get(_ENV_CLUSTER_PUSH_MARKOV, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


# ---------------------------------------------------------------------------
# Inline PTX helpers (0 try_wait, 0 nanosleep, 0 spills)
# ---------------------------------------------------------------------------


def _asm(res, operands, text, constraints, *, se: bool = False, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=se,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _iv(v, *, loc=None, ip=None):
    return Int32(v).ir_value(loc=loc, ip=ip)


def _lv(v, *, loc=None, ip=None):
    return Int64(v).ir_value(loc=loc, ip=ip)


def _fv(v, *, loc=None, ip=None):
    return Float32(v).ir_value(loc=loc, ip=ip)


@dsl_user_op
def _ld_i32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(), [_lv(addr, loc=loc, ip=ip)], "ld.global.s32 $0, [$1];", "=r,l", loc=loc, ip=ip
        )
    )


@dsl_user_op
def _ld_i64(addr, *, loc=None, ip=None):
    return Int64(
        _asm(
            T.i64(), [_lv(addr, loc=loc, ip=ip)], "ld.global.s64 $0, [$1];", "=l,l", loc=loc, ip=ip
        )
    )


@dsl_user_op
def _ld_f32(addr, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(), [_lv(addr, loc=loc, ip=ip)], "ld.global.f32 $0, [$1];", "=f,l", loc=loc, ip=ip
        )
    )


@dsl_user_op
def _ld_nc_f32(addr, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_lv(addr, loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_v2_b32(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [_lv(addr, loc=loc, ip=ip)],
        "ld.global.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _lds_v4_b32(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(addr, loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        se=True,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _sts_v4_b32(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(v, loc=loc, ip=ip) for v in (addr, w0, w1, w2, w3)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        se=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _unpack_bf16x2_f32(word, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [_iv(word, loc=loc, ip=ip)],
        "{\n.reg .b32 lo, hi;\n"
        "shl.b32 lo, $2, 16;\n"
        "and.b32 hi, $2, 0xffff0000;\n"
        "mov.b32 $0, lo; mov.b32 $1, hi;\n}",
        "=f,=f,r",
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _round_bf16_to_f32(val, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(val, loc=loc, ip=ip)],
            "{\n.reg .b16 h;\n.reg .b32 b;\n"
            "cvt.rn.bf16.f32 h, $1;\ncvt.u32.u16 b, h;\nshl.b32 b, b, 16;\nmov.b32 $0, b;\n}",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _div_rn_f32(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _i32_to_f32_rn(a, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [_iv(a, loc=loc, ip=ip)], "cvt.rn.f32.s32 $0, $1;", "=f,r", loc=loc, ip=ip)
    )


@dsl_user_op
def _le_f32_i32(a, b, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.le.f32 p, $1, $2;\nselp.u32 $0, 1, 0, p;\n}",
            "=r,f,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _gt_neg_inf_f32(a, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_fv(a, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.gt.f32 p, $1, 0fFF800000;\nselp.u32 $0, 1, 0, p;\n}",
            "=r,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _eq_i32_i32(a, b, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(a, loc=loc, ip=ip), _iv(b, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.eq.s32 p, $1, $2;\nselp.u32 $0, 1, 0, p;\n}",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _split_i64_u32(val, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [_lv(val, loc=loc, ip=ip)],
        "mov.b64 {$0, $1}, $2;",
        "=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _philox4x32_gumbel_pair(seed_lo, seed_hi, c0, c1, c2, *, loc=None, ip=None):
    """Exact 10-round Philox4x32-10 + 64-bit ``_gumbel_fine`` returning two FP32 Gumbel variates."""
    round_ptx = (
        f"mul.hi.u32 ha, rc0, {_PHILOX_M0}; mul.lo.u32 la, rc0, {_PHILOX_M0};\n"
        f"mul.hi.u32 hb, rc2, {_PHILOX_M1}; mul.lo.u32 lb, rc2, {_PHILOX_M1};\n"
        "xor.b32 t0, hb, rc1; xor.b32 rc0, t0, k0;\n"
        "xor.b32 t1, ha, rc3; xor.b32 rc2, t1, k1;\n"
        "mov.u32 rc1, lb; mov.u32 rc3, la;\n"
        f"add.u32 k0, k0, {_PHILOX_W0}; add.u32 k1, k1, {_PHILOX_W1};\n"
    )
    gumbel_template = (
        "shr.u32 t0, {rb}, 9; cvt.rn.f32.u32 fb, t0;\n"
        "add.rn.f32 fb, fb, 0f3f000000;\n"
        f"mul.rn.f32 fb, fb, {_INV_2_23};\n"
        "shr.u32 t1, {ra}, 9; cvt.rn.f32.u32 fa, t1;\n"
        "add.rn.f32 w, fa, fb;\n"
        f"mul.rn.f32 w, w, {_INV_2_23};\n"
        "min.f32 w, w, 0f3f7fffff;\n"
        "mov.f32 poly, 0f3e2aaaab;\n"
        "fma.rn.f32 poly, poly, w, 0f3e4ccccd;\n"
        "fma.rn.f32 poly, poly, w, 0f3e800000;\n"
        "fma.rn.f32 poly, poly, w, 0f3eaaaaab;\n"
        "fma.rn.f32 poly, poly, w, 0f3f000000;\n"
        "fma.rn.f32 poly, poly, w, 0f3f800000;\n"
        "mul.rn.f32 poly, poly, w;\n"
        "sub.rn.f32 omw, 0f3f800000, w;\n"
        "lg2.approx.ftz.f32 lgv, omw;\n"
        f"mul.rn.f32 nlg, lgv, {_NEG_LN2};\n"
        "setp.lt.f32 psmall, w, 0f3d800000;\n"
        "selp.f32 ev, poly, nlg, psmall;\n"
        "lg2.approx.ftz.f32 lgv, ev;\n"
        f"mul.rn.f32 {{out}}, lgv, {_NEG_LN2};\n"
    )
    ptx = (
        "{\n"
        ".reg .u32 k0, k1, rc0, rc1, rc2, rc3, ha, la, hb, lb, t0, t1;\n"
        ".reg .f32 fa, fb, w, poly, omw, lgv, nlg, ev;\n"
        ".reg .pred psmall;\n"
        "mov.u32 k0, $2; mov.u32 k1, $3;\n"
        "mov.u32 rc0, $4; mov.u32 rc1, $5; mov.u32 rc2, $6; mov.u32 rc3, 0;\n"
        + round_ptx * 10
        + gumbel_template.format(ra="rc0", rb="rc1", out="$0")
        + gumbel_template.format(ra="rc2", rb="rc3", out="$1")
        + "}"
    )
    res = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [_iv(v, loc=loc, ip=ip) for v in (seed_lo, seed_hi, c0, c1, c2)],
        ptx,
        "=f,=f,r,r,r,r,r",
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_async_cluster_v4(local_addr, mbar_addr, peer_rank, w0, w1, w2, w3, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(v, loc=loc, ip=ip) for v in (local_addr, mbar_addr, peer_rank, w0, w1, w2, w3)],
        "{\n.reg .b32 dst, mb;\n"
        "mapa.shared::cluster.u32 dst, $0, $2;\n"
        "mapa.shared::cluster.u32 mb, $1, $2;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [dst], {$3, $4, $5, $6}, [mb];\n}",
        "r,r,r,r,r,r,r",
        se=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbar_init_cta(addr, count: int, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip)],
        f"mbarrier.init.shared::cta.b64 [$0], {count};",
        "r",
        se=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbar_arrive_expect_tx_cta(addr, tx_bytes, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _iv(tx_bytes, loc=loc, ip=ip)],
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [$0], $1;",
        "r,r",
        se=True,
        loc=loc,
        ip=ip,
    )


_CL_WAIT_ID = [0]


@dsl_user_op
def _mbar_wait_cluster_phase0(addr, *, loc=None, ip=None):
    _CL_WAIT_ID[0] += 1
    lab = f"K3MK_CLW_{_CL_WAIT_ID[0]}"
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip)],
        "{\n.reg .pred p;\n"
        f"{lab}:\n"
        "mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], 0;\n"
        f"@!p bra {lab};\n}}",
        "r",
        se=True,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# 1. Cluster-8 tcgen05 Markov W2 + Local Gumbel-Argmax + Direct Lamport Push
# ---------------------------------------------------------------------------


@cute.jit
def _tile_noise(
    seed_ptr: Int64,
    offset_ptr: Int64,
    offset_delta: Int64,
    req: Int32,
    col_base: Int32,
    v_c0: Int32,
    is_greedy: Int32,
) -> tuple[Float32, Float32, Float32, Float32]:
    n0, n1, n2, n3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    if is_greedy == Int32(0):
        seed_lo, seed_hi = _split_i64_u32(_ld_i64(seed_ptr + Int64(req) * Int64(8)))
        off_lo, off_hi = _split_i64_u32(_ld_i64(offset_ptr + Int64(req) * Int64(8)) + offset_delta)
        pair_base = (col_base + v_c0) >> Int32(1)
        n0, n1 = _philox4x32_gumbel_pair(seed_lo, seed_hi, pair_base, off_lo, off_hi)
        n2, n3 = _philox4x32_gumbel_pair(seed_lo, seed_hi, pair_base + Int32(1), off_lo, off_hi)

    return n0, n1, n2, n3


@dsl_user_op
def _warp_winner(value: Float32, token: Int32, *, loc=None, ip=None):
    """NaNs rank first, ties use the lower token. Broadcast the original FP32 bits."""
    # Float-flip is a total order on the nonzero, non-NaN values. Use a common
    # key for both zeros and another above +inf for every NaN payload.
    result = _asm(
        llvm.StructType.get_literal([T.f32(), T.i32()]),
        [_fv(value, loc=loc, ip=ip), _iv(token, loc=loc, ip=ip)],
        """{
        .reg .b32 raw, mag, flip, key, best, candidate, winner, votes, src;
        .reg .pred p, selected;
        mov.b32 raw, $2;
        and.b32 mag, raw, 0x7fffffff;
        shr.s32 flip, raw, 31;
        or.b32 flip, flip, 0x80000000;
        xor.b32 key, raw, flip;
        setp.eq.u32 p, mag, 0;
        selp.b32 key, 0x80000000, key, p;
        setp.gt.u32 p, mag, 0x7f800000;
        selp.b32 key, 0xffffffff, key, p;
        redux.sync.max.u32 best, key, 0xffffffff;
        setp.eq.b32 p, best, key;
        selp.b32 candidate, $3, 0x7fffffff, p;
        redux.sync.min.s32 winner, candidate, 0xffffffff;
        setp.eq.and.b32 selected, winner, $3, p;
        vote.sync.ballot.b32 votes, selected, 0xffffffff;
        brev.b32 votes, votes;
        clz.b32 src, votes;
        shfl.sync.idx.b32 $0, raw, src, 31, 0xffffffff;
        mov.b32 $1, winner;
        }""",
        "=&f,=&r,f,r",
        se=True,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@cute.jit
def _score_warp(
    b0,
    b1,
    b2,
    b3,
    base_row_ptr,
    out_row_ptr,
    seed_ptr,
    offset_ptr,
    offset_delta,
    req,
    v_c0,
    col_base,
    is_pad,
    is_greedy,
    inv_t,
    logits_bf16: cutlass.Constexpr,
    store_scaled: cutlass.Constexpr,
    prepared_noise=None,
    prepared_logits=None,
):
    """Score four adjacent tokens per lane and reduce one 128-token vocabulary tile."""
    x0, x1, x2, x3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    if cutlass.const_expr(prepared_logits is not None):
        x0, x1, x2, x3 = prepared_logits
    elif is_pad == Int32(0):
        if cutlass.const_expr(logits_bf16):
            lw0, lw1 = _ld_v2_b32(base_row_ptr + Int64(v_c0) * Int64(2))
            x0, x1 = _unpack_bf16x2_f32(lw0)
            x2, x3 = _unpack_bf16x2_f32(lw1)
        else:
            lw = _lam.ld_v4(base_row_ptr + Int64(v_c0) * Int64(4))
            x0 = _lmr._i32_to_f32_bits(lw[0])
            x1 = _lmr._i32_to_f32_bits(lw[1])
            x2 = _lmr._i32_to_f32_bits(lw[2])
            x3 = _lmr._i32_to_f32_bits(lw[3])

    s0 = _lmr._mul_f32(_lmr._add_f32(x0, b0), inv_t)
    s1 = _lmr._mul_f32(_lmr._add_f32(x1, b1), inv_t)
    s2 = _lmr._mul_f32(_lmr._add_f32(x2, b2), inv_t)
    s3 = _lmr._mul_f32(_lmr._add_f32(x3, b3), inv_t)
    if cutlass.const_expr(store_scaled):
        _lam.st_v4(
            out_row_ptr + Int64(v_c0) * Int64(4),
            _lmr._f32_to_i32_bits(s0),
            _lmr._f32_to_i32_bits(s1),
            _lmr._f32_to_i32_bits(s2),
            _lmr._f32_to_i32_bits(s3),
        )

    cta_max = _lmr._neg_inf_f32()
    if is_greedy == Int32(0):
        cta_max = _lmr._max_f32(_lmr._max_f32(s0, s1), _lmr._max_f32(s2, s3))
        for off in cutlass.range_constexpr(5):
            cta_max = _lmr._max_f32(cta_max, _lmr._shfl_xor_f32(cta_max, 16 >> off))

    if cutlass.const_expr(prepared_noise is None):
        n0, n1, n2, n3 = _tile_noise(
            seed_ptr, offset_ptr, offset_delta, req, col_base, v_c0, is_greedy
        )
    else:
        n0, n1, n2, n3 = prepared_noise

    bv, bi, rs = _lmr._neg_inf_f32(), Int32(_INT32_MAX), Float32(0.0)
    for e_i, (sv, nv) in enumerate(((s0, n0), (s1, n1), (s2, n2), (s3, n3))):
        cv = sv
        if is_greedy == Int32(0):
            vs = _gt_neg_inf_f32(sv)
            shf = _lmr._selp_f32(vs, _lmr._sub_f32(sv, cta_max), _lmr._neg_inf_f32())
            cv = _lmr._selp_f32(vs, _lmr._add_f32(shf, nv), _lmr._neg_inf_f32())
            rs = _lmr._add_f32(rs, _lmr._selp_f32(vs, _lmr._ex2_scaled_f32(shf), Float32(0.0)))
        bv, bi = _lmr._argmax_combine_pair(bv, bi, cv, col_base + v_c0 + Int32(e_i))

    if cutlass.const_expr(prepared_logits is not None):
        bv, bi = _warp_winner(bv, bi)
    for off in cutlass.range_constexpr(5):
        sh = 16 >> off
        if cutlass.const_expr(prepared_logits is None):
            ov = _lmr._shfl_xor_f32(bv, sh)
            oi = _lmr._shfl_xor_i32(bi, sh)
            bv, bi = _lmr._argmax_combine_pair(bv, bi, ov, oi)
        rs = _lmr._add_f32(rs, _lmr._shfl_xor_f32(rs, sh))

    return bv, bi, cta_max, rs


@cute.jit
def _merge_eight(pv, pi, pmax, psum, single: cutlass.Constexpr = False):
    """Merge eight vocabulary tiles in the cluster's FP32 reduction order."""
    grm = pmax
    grm = _lmr._max_f32(grm, _lmr._shfl_xor_f32(grm, 4))
    grm = _lmr._max_f32(grm, _lmr._shfl_xor_f32(grm, 2))
    grm = _lmr._max_f32(grm, _lmr._shfl_xor_f32(grm, 1))
    is_ni = _lmr._is_neg_inf_f32(pmax)
    gsh = _lmr._selp_f32(is_ni, Float32(0.0), _lmr._sub_f32(pmax, grm))
    gadj = _lmr._add_f32(pv, gsh)
    gsc = _lmr._selp_f32(is_ni, Float32(0.0), _lmr._ex2_scaled_f32(gsh))
    gterm = _lmr._mul_f32(psum, gsc)

    gbv, gbi, grs = gadj, pi, gterm
    if cutlass.const_expr(single):
        gbv, gbi = _warp_winner(gbv, gbi)
    for sh_i in cutlass.range_constexpr(3):
        sh = 4 >> sh_i
        if cutlass.const_expr(not single):
            ov = _lmr._shfl_xor_f32(gbv, sh)
            oi = _lmr._shfl_xor_i32(gbi, sh)
            gbv, gbi = _lmr._argmax_combine_pair(gbv, gbi, ov, oi)
        grs = _lmr._add_f32(grs, _lmr._shfl_xor_f32(grs, sh))

    return gbv, gbi, grm, grs


class K31MarkovW2ClusterPushKernel:
    """Cluster-8 ``tcgen05`` Markov W2 GEMM + vectorized local Gumbel-max + direct Lamport push."""

    def __init__(
        self,
        world: int,
        cta_n: int,
        *,
        ab_stages: int = _DEFAULT_AB_STAGES,
        logits_bf16: bool = True,
        greedy_only: bool = False,
        has_slots: bool = False,
        slots_i64: bool = False,
        has_dummy_slot: bool = False,
        pad_slots_i64: bool = False,
        store_scaled: bool = True,
        use_pdl: bool = True,
        arch: str = "sm_100",
    ):
        if cta_n not in (8, 16):
            raise ValueError(f"cta_n must be 8 or 16; got {cta_n}")
        if ab_stages not in (2, 3, 4):
            raise ValueError(f"ab_stages must be 2, 3, or 4; got {ab_stages}")
        self.W = world
        self.cta_m = _CTA_M
        self.cta_n = cta_n
        self.cta_k = _skc._CTA_K  # 128
        self.num_ab_stage = ab_stages
        self.tactic = _skc.SplitKTactic(_CTA_M, cta_n, 1, ab_stages)
        self.acc_dtype = cutlass.Float32
        self.arch = arch
        self.use_pdl = use_pdl
        self.logits_bf16 = logits_bf16
        self.greedy_only = greedy_only
        self.has_slots = has_slots
        self.slots_i64 = slots_i64
        self.has_dummy_slot = has_dummy_slot
        self.pad_slots_i64 = pad_slots_i64
        self.store_scaled = store_scaled
        # Dedicated cl_mbox (cta_n * 8 * 16 B) so non-leader CTAs never alias CTA 0's live sA.
        extra_smem = cta_n * _CLUSTER_SIZE * 16 + 256
        raw_smem = _skc.smem_bytes(self.tactic, ab_stages, has_bias=False) + extra_smem
        self.smem_bytes = min(
            _skc._align_up(raw_smem, 1024) + 1024,
            utils.get_smem_capacity_in_bytes(arch),
        )
        self.num_tmem_cols = _skc.num_tmem_cols_for(cta_n)
        self.threads_per_cta = 256
        self.epilog_threads = 128
        self.mma_tiler_mn = (_CTA_M, cta_n)
        self.cta_group = tcgen05.CtaGroup.ONE

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c_dummy: cute.Tensor,
        base_ptr: Int64,
        stride_base_req: Int64,
        out_ptr: Int64,
        stride_out_slot: Int64,
        slots_ptr: Int64,
        pad_slots_ptr: Int64,
        temp_ptr: Int64,
        seed_ptr: Int64,
        offset_ptr: Int64,
        offset_delta: Int64,
        mc_base: Int64,
        flags_ptr: Int64,
        num_reqs: Int32,
        shard_width: Int32,
        col_base: Int32,
        rank: Int32,
        dummy_slot_row: Int32,
        greedy_threshold: Float32,
        stream: _cuda.CUstream,
    ):
        ab_dtype = a.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(a).mma_major_mode(),
            utils.LayoutEnum.from_tensor(b).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, mnk_tiler, ab_dtype, self.num_ab_stage
        )
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(),
            a,
            a_smem_layout,
            mnk_tiler,
            tiled_mma,
            (1, 1, 1, 1),
        )
        b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, mnk_tiler, ab_dtype, self.num_ab_stage
        )
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(),
            b,
            b_smem_layout,
            mnk_tiler,
            tiled_mma,
            (1, 1, 1, 1),
        )
        grid_m = cute.ceil_div(a.layout.shape[0], self.cta_m)
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            c_dummy,
            a_smem_layout_staged,
            b_smem_layout_staged,
            base_ptr,
            stride_base_req,
            out_ptr,
            stride_out_slot,
            slots_ptr,
            pad_slots_ptr,
            temp_ptr,
            seed_ptr,
            offset_ptr,
            offset_delta,
            mc_base,
            flags_ptr,
            num_reqs,
            shard_width,
            col_base,
            rank,
            dummy_slot_row,
            greedy_threshold,
        ).launch(
            grid=(grid_m, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            cluster=(_CLUSTER_SIZE, 1, 1),
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB: cute.Tensor,
        mC: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        base_ptr: Int64,
        stride_base_req: Int64,
        out_ptr: Int64,
        stride_out_slot: Int64,
        slots_ptr: Int64,
        pad_slots_ptr: Int64,
        temp_ptr: Int64,
        seed_ptr: Int64,
        offset_ptr: Int64,
        offset_delta: Int64,
        mc_base: Int64,
        flags_ptr: Int64,
        num_reqs: Int32,
        shard_width: Int32,
        col_base: Int32,
        rank: Int32,
        dummy_slot_row: Int32,
        greedy_threshold: Float32,
    ):
        stages = self.num_ab_stage
        ab_dtype = mC.element_type
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        bidx, _, _ = cute.arch.block_idx()
        cl_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            a_smem_layout_staged,
            alignment=_skc._AB_BUFFER_ALIGN_BYTES,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            b_smem_layout_staged,
            alignment=_skc._AB_BUFFER_ALIGN_BYTES,
        )
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)

        bar_full = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=8
        ).iterator
        bar_empty = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=8
        ).iterator
        bar_mma_epilog = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
        ).iterator
        bar_tmem_alloc = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
        ).iterator
        bar_cl = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=8
        ).iterator
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=4
        ).iterator
        cl_mbox_buf = cute_ext.allocate(
            cutlass.Int32,
            cute.AddressSpace.smem,
            cute.make_layout(self.cta_n * _CLUSTER_SIZE * 4),
            alignment=16,
        )

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                _mbar_init_cta(bar_cl.toint(), 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()

        k_tile_count = Int32(4)  # MARKOV_RANK = 512 = 4 x 128

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            gA = cute.local_tile(mA, cute.slice_(mnk_tiler, (None, 0, None)), (None, None, None))
            tCgA = tiled_mma.get_slice(0).partition_A(gA)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            tx_bytes = cute.size_in_bytes(
                ab_dtype, cute.slice_(a_smem_layout_staged, (None, None, None, 0))
            )
            empty_phase = Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % stages
                _skc._mbarrier_test_wait_cta(bar_empty + stage, empty_phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, tx_bytes)
                cute.copy(
                    tma_atom_a,
                    tAgA[(None, bidx, k_tile, Int32(0))],
                    tAsA[(None, stage)],
                    tma_bar_ptr=bar_full + stage,
                    cache_policy=Int64(_EVICT_LAST),
                )
                if stage == stages - 1:
                    empty_phase = empty_phase ^ 1
            for tail in cutlass.range_constexpr(stages):
                st_t = (tail + 4) % stages
                _skc._mbarrier_test_wait_cta(bar_empty + st_t, empty_phase)
                if st_t == stages - 1:
                    empty_phase = empty_phase ^ 1
        elif warp_idx == 1:
            cpasync.prefetch_descriptor(tma_atom_b)
            gB = cute.local_tile(mB, cute.slice_(mnk_tiler, (0, None, None)), (None, None, None))
            tCgB = tiled_mma.get_slice(0).partition_B(gB)
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b,
                0,
                cute.make_layout(1),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(tCgB, 0, 3),
            )
            tx_b = cute.size_in_bytes(
                ab_dtype, cute.slice_(b_smem_layout_staged, (None, None, None, 0))
            )
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                # Release LamportMarkovFinishKernel immediately after ACQBULK so its worker CTAs
                # begin self-validating polling the instant cluster leaders multicast.
                cute.arch.griddepcontrol_launch_dependents()
            empty_phase = Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % stages
                _skc._mbarrier_test_wait_cta(bar_empty + stage, empty_phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, tx_b)
                cute.copy(
                    tma_atom_b,
                    tBgB[(None, Int32(0), k_tile, Int32(0))],
                    tBsB[(None, stage)],
                    tma_bar_ptr=bar_full + stage,
                )
                if stage == stages - 1:
                    empty_phase = empty_phase ^ 1
            for tail in cutlass.range_constexpr(stages):
                st_t = (tail + 4) % stages
                _skc._mbarrier_test_wait_cta(bar_empty + st_t, empty_phase)
                if st_t == stages - 1:
                    empty_phase = empty_phase ^ 1
        elif warp_idx == 2:
            num_tmem_cols = self.num_tmem_cols
            cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
            _skc._tcgen05_fence(before=True)
            cute.arch.mbarrier_arrive(bar_tmem_alloc)
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)

            tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
            accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
            mma_atom = cute.make_mma_atom(tiled_mma.op)
            mma_inst_tile_k = self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2])
            full_phase = Int32(0)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % stages
                _skc._mbarrier_test_wait_cta(bar_full + stage, full_phase)
                _skc._tcgen05_fence(before=False)
                for k_block in range(mma_inst_tile_k):
                    if k_block == 0:
                        mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                    else:
                        mma_atom.set(tcgen05.Field.ACCUMULATE, True)
                    cute_ext.dot(
                        mma_atom,
                        cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                        cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                        accumulator,
                    )
                with cute.arch.elect_one():
                    tcgen05.commit(bar_empty + stage, None, self.cta_group)
                if stage == stages - 1:
                    full_phase = full_phase ^ 1
            with cute.arch.elect_one():
                tcgen05.commit(bar_mma_epilog, None, self.cta_group)
            _skc._mbarrier_test_wait_cta(bar_tmem_alloc, Int32(0))
            cute.arch.mbarrier_arrive(bar_tmem_alloc)
            _skc._mbarrier_test_wait_cta(bar_tmem_alloc, Int32(1))
            _skc._tcgen05_fence(before=False)
            cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)
        elif warp_idx >= 4:
            self.epilog_warp_cluster_push(
                bar_mma_epilog,
                bar_tmem_alloc,
                bar_cl,
                cl_mbox_buf.iterator.toint(),
                tmem_base_ptr,
                acc_layout,
                sA,
                bidx,
                cl_rank,
                cute.arch.thread_idx()[0] - Int32(128),
                mC.element_type,
                utils.LayoutEnum.from_tensor(mC),
                base_ptr,
                stride_base_req,
                out_ptr,
                stride_out_slot,
                slots_ptr,
                pad_slots_ptr,
                temp_ptr,
                seed_ptr,
                offset_ptr,
                offset_delta,
                mc_base,
                flags_ptr,
                num_reqs,
                shard_width,
                col_base,
                rank,
                dummy_slot_row,
                greedy_threshold,
            )

        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()

    @cute.experimental.jit
    def epilog_warp_cluster_push(
        self,
        bar_mma_epilog,
        bar_tmem_alloc,
        bar_cl,
        cl_mbox: Int32,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        sA: cute.Tensor,
        bidx: Int32,
        cl_rank: Int32,
        epi_tid: Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        base_ptr: Int64,
        stride_base_req: Int64,
        out_ptr: Int64,
        stride_out_slot: Int64,
        slots_ptr: Int64,
        pad_slots_ptr: Int64,
        temp_ptr: Int64,
        seed_ptr: Int64,
        offset_ptr: Int64,
        offset_delta: Int64,
        mc_base: Int64,
        flags_ptr: Int64,
        num_reqs: Int32,
        shard_width: Int32,
        col_base: Int32,
        rank: Int32,
        dummy_slot_row: Int32,
        greedy_threshold: Float32,
    ):
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        _skc._mbarrier_test_wait_cta(bar_tmem_alloc, Int32(0))
        _skc._tcgen05_fence(before=False)

        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr), acc_layout
        )[((None, None), 0, 0, 0)]

        sOut_ptr = cute.recast_ptr(sA.iterator, dtype=self.acc_dtype)
        sOut = cute.make_tensor(
            sOut_ptr, cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m))
        )
        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                c_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_view,
        )
        sOut_epi = cute.flat_divide(sOut, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, sOut_epi, epi_tid)
        rAcc = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        _skc._mbarrier_test_wait_cta(bar_mma_epilog, Int32(0))
        _skc._tcgen05_fence(before=False)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        _skc._tcgen05_fence(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)

        # Stage FP32 bias into idle sA SMEM (zero extra SMEM bytes).
        cute_ext.partition_and_copy(thr_t2r, rAcc, sOut_epi[None, None, 0, 0])
        _skc._epilog_bar_sync()

        ewarp = epi_tid >> Int32(5)  # 0..3
        elane = epi_tid & Int32(31)  # 0..31
        smem_bias = sOut_ptr.toint()
        v0 = bidx * Int32(_CTA_M)
        base_elem_bytes = 2 if self.logits_bf16 else 4

        # Unified vectorized 1-warp-per-request path (serves all 1 <= num_reqs <= cta_n):
        # each lane owns 4 contiguous vocab cols -> 1x lds.v4, 1x ld.v2/v4, 1x st.v4, 2x Philox.
        for req_off in cutlass.range_constexpr(0, self.cta_n, 4):
            req = Int32(req_off) + ewarp
            if req < num_reqs:
                if cutlass.const_expr(self.greedy_only):
                    is_greedy = Int32(1)
                    inv_t = Float32(1.0)
                else:
                    temp = _ld_nc_f32(temp_ptr + Int64(req) * Int64(4))
                    is_greedy = _le_f32_i32(temp, greedy_threshold)
                    inv_t = _div_rn_f32(Float32(1.0), _lmr._selp_f32(is_greedy, Float32(1.0), temp))
                is_pad = Int32(0)
                if cutlass.const_expr(self.has_dummy_slot):
                    ps = Int32(0)
                    if cutlass.const_expr(self.pad_slots_i64):
                        ps = Int32(_ld_i64(pad_slots_ptr + Int64(req) * Int64(8)))
                    else:
                        ps = _ld_i32(pad_slots_ptr + Int64(req) * Int64(4))
                    if ps == dummy_slot_row:
                        is_pad = Int32(1)
                out_row_ptr = Int64(0)
                if cutlass.const_expr(self.store_scaled):
                    slot_id = Int64(req)
                    if cutlass.const_expr(self.has_slots):
                        if cutlass.const_expr(self.slots_i64):
                            slot_id = _ld_i64(slots_ptr + Int64(req) * Int64(8))
                        else:
                            slot_id = Int64(_ld_i32(slots_ptr + Int64(req) * Int64(4)))
                    out_row_ptr = out_ptr + slot_id * stride_out_slot * Int64(4)
                base_row_ptr = base_ptr + Int64(req) * stride_base_req * Int64(base_elem_bytes)

                c4 = elane * Int32(4)
                v_c0 = v0 + c4
                bw_s = _lds_v4_b32(smem_bias + (req * Int32(_CTA_M) + c4) * Int32(4))
                b0 = _round_bf16_to_f32(_lmr._i32_to_f32_bits(bw_s[0]))
                b1 = _round_bf16_to_f32(_lmr._i32_to_f32_bits(bw_s[1]))
                b2 = _round_bf16_to_f32(_lmr._i32_to_f32_bits(bw_s[2]))
                b3 = _round_bf16_to_f32(_lmr._i32_to_f32_bits(bw_s[3]))

                bv, bi, cta_max, rs = _score_warp(
                    b0,
                    b1,
                    b2,
                    b3,
                    base_row_ptr,
                    out_row_ptr,
                    seed_ptr,
                    offset_ptr,
                    offset_delta,
                    req,
                    v_c0,
                    col_base,
                    is_pad,
                    is_greedy,
                    inv_t,
                    self.logits_bf16,
                    self.store_scaled,
                )
                if elane == Int32(0):
                    gidx_f = _lmr._selp_f32(
                        _eq_i32_i32(bi, Int32(_INT32_MAX)),
                        Float32(_EMPTY_INDEX_F32),
                        _i32_to_f32_rn(bi),
                    )
                    w0 = _lmr._f32_to_i32_bits(bv)
                    w1 = _lmr._f32_to_i32_bits(gidx_f)
                    w2 = _lmr._f32_to_i32_bits(cta_max)
                    w3 = _lmr._f32_to_i32_bits(rs)
                    dst_m = cl_mbox + (req * Int32(_CLUSTER_SIZE) + cl_rank) * Int32(16)
                    if cl_rank == Int32(0):
                        _sts_v4_b32(dst_m, w0, w1, w2, w3)
                    else:
                        _st_async_cluster_v4(dst_m, bar_cl.toint(), Int32(0), w0, w1, w2, w3)

        _skc._epilog_bar_sync()
        if cl_rank == Int32(0) and epi_tid == Int32(0):
            _mbar_arrive_expect_tx_cta(bar_cl.toint(), num_reqs * Int32((_CLUSTER_SIZE - 1) * 16))

        # Cluster leader (CTA 0): reduce 8 cluster CTAs per request and multicast directly to MNNVL.
        if cl_rank == Int32(0):
            _mbar_wait_cluster_phase0(bar_cl.toint())
            req_cl = epi_tid >> Int32(3)  # 0..15
            sub = epi_tid & Int32(7)  # 0..7
            pv = _lmr._neg_inf_f32()
            pi = Int32(_INT32_MAX)
            pmax = _lmr._neg_inf_f32()
            psum = Float32(0.0)
            if req_cl < num_reqs:
                pw = _lds_v4_b32(cl_mbox + (req_cl * Int32(_CLUSTER_SIZE) + sub) * Int32(16))
                pv = _lmr._i32_to_f32_bits(pw[0])
                pi = _lmr._f32_to_i32_rz(_lmr._i32_to_f32_bits(pw[1]))
                pmax = _lmr._i32_to_f32_bits(pw[2])
                psum = _lmr._i32_to_f32_bits(pw[3])

            gbv, gbi, grm, grs = _merge_eight(pv, pi, pmax, psum)
            if req_cl < num_reqs and sub == Int32(0):
                cur, _d, nbytes, _s = _lam.ld_volatile_v4(flags_ptr)
                gidx_f = _lmr._selp_f32(
                    _eq_i32_i32(gbi, Int32(_INT32_MAX)),
                    Float32(_EMPTY_INDEX_F32),
                    _i32_to_f32_rn(gbi),
                )
                s0 = _ag.sanitize_f32(_lmr._f32_to_i32_bits(gbv))
                s1 = _ag.sanitize_f32(_lmr._f32_to_i32_bits(gidx_f))
                s2 = _ag.sanitize_f32(_lmr._f32_to_i32_bits(grm))
                s3 = _ag.sanitize_f32(_lmr._f32_to_i32_bits(grs))
                cl_id = bidx >> Int32(3)
                n_cl = shard_width >> Int32(10)
                row_bytes = Int64(self.W) * Int64(n_cl) * Int64(16)
                mc_row = (
                    _lam.stage_addr(mc_base, cur, Int32(0), 1, nbytes) + Int64(req_cl) * row_bytes
                )
                slot_off = Int64(rank * n_cl + cl_id) * Int64(16)
                _lam.multimem_st_v4(mc_row + slot_off, s0, s1, s2, s3)


if hasattr(K31MarkovW2ClusterPushKernel.kernel, "set_name_prefix"):
    K31MarkovW2ClusterPushKernel.kernel.set_name_prefix(
        K31MarkovW2ClusterPushKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )


# ---------------------------------------------------------------------------
# 2. Early-Poll Self-Validating LamportMarkovFinishKernel
# ---------------------------------------------------------------------------


class LamportMarkovFinishKernel:
    """Finishes an epilogue-pushed MNNVL Markov Lamport exchange (early-poll PDL)."""

    def __init__(
        self,
        total_slots: int,
        row_bytes_emb: int,
        use_pdl: bool,
        write_emb: bool,
        early_launch: bool = True,
    ):
        if not 1 <= total_slots <= 256:
            raise ValueError(f"total_slots={total_slots} must be in [1, 256]")
        if write_emb and (row_bytes_emb <= 0 or row_bytes_emb % 16 != 0):
            raise ValueError(f"row_bytes_emb={row_bytes_emb}")
        self.total_slots = total_slots
        self.poll_threads = ((total_slots + 31) // 32) * 32
        self.helper_clear = self.poll_threads <= 192
        self.threads = 256
        self.warps = self.poll_threads // 32
        self.helper_threads = self.threads - self.poll_threads
        self.row_bytes_emb = row_bytes_emb
        self.copy_vecs = row_bytes_emb // 16 if write_emb else 0
        self.use_pdl = use_pdl
        self.write_emb = write_emb
        self.early_launch = early_launch and use_pdl

    @cute.jit
    def __call__(
        self,
        uc_local: Int64,
        flags: Int64,
        w1_ptr: Int64,
        emb_ptr: Int64,
        tokens_ptr: Int64,
        norm_ptr: Int64,
        m: Int32,
        stride_tokens: Int32,
        stride_norm: Int32,
        vocab: Int32,
        step: Int32,
        stream: _cuda.CUstream,
    ):
        @cute.struct
        class SharedStorageFin:
            wmax: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 16]
            wval: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 16]
            widx: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 8], 16]
            wsum: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, 8], 16]
            tok_out: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]

        self.shared_storage = SharedStorageFin
        self.kernel(
            uc_local,
            flags,
            w1_ptr,
            emb_ptr,
            tokens_ptr,
            norm_ptr,
            m,
            stride_tokens,
            stride_norm,
            vocab,
            step,
        ).launch(
            grid=(m + Int32(1), 1, 1),
            block=(self.threads, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        uc_local: Int64,
        flags: Int64,
        w1_ptr: Int64,
        emb_ptr: Int64,
        tokens_ptr: Int64,
        norm_ptr: Int64,
        m: Int32,
        stride_tokens: Int32,
        stride_norm: Int32,
        vocab: Int32,
        step: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        storage = _SmemAllocator().allocate(self.shared_storage)
        smem_max = storage.wmax.data_ptr().toint()
        smem_val = storage.wval.data_ptr().toint()
        smem_idx = storage.widx.data_ptr().toint()
        smem_sum = storage.wsum.data_ptr().toint()
        smem_tok = storage.tok_out.data_ptr().toint()

        arrivals = _lam.arrivals_addr(flags)
        row_bytes = self.total_slots * 16

        if bidx == m:
            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_wait()
                if cutlass.const_expr(self.early_launch):
                    _lam.griddepcontrol_launch_dependents()
            if tidx == 0:
                cur, _, nbytes, _, _, _, _, _ = _lam.lamport_state(flags)
                arrived = _lam.ld_acquire_u32(arrivals)
                while arrived < m:
                    arrived = _lam.ld_acquire_u32(arrivals)
                _lam.st_v4(flags, (cur + 1) % _lam.NUM_BUFFERS, cur, nbytes, Int32(1))
                _lam.st_v4(flags + Int64(16), m * row_bytes, Int32(0), Int32(0), Int32(0))
                _lam.st_u32(arrivals, Int32(0))
        else:
            req = bidx
            cur, dirty, nbytes, dstages, c0, c1, c2, c3 = _lam.lamport_state(flags)
            cute.arch.barrier()
            if tidx == 0:
                _lam.red_release_add(arrivals, Int32(1))

            val = _lmr._neg_inf_f32()
            gidx = Int32(_INT32_MAX)
            smax = _lmr._neg_inf_f32()
            ssum = Float32(0.0)

            if cutlass.const_expr(self.helper_clear):
                if tidx >= self.poll_threads:
                    h_tid = tidx - Int32(self.poll_threads)
                    _lam.clear_dirty_stages(
                        uc_local,
                        dirty,
                        nbytes,
                        dstages,
                        c0,
                        c1,
                        c2,
                        c3,
                        bidx * Int32(self.helper_threads) + h_tid,
                        m * Int32(self.helper_threads),
                    )
                else:
                    if tidx < self.total_slots:
                        off = Int64(req) * Int64(row_bytes) + Int64(tidx) * Int64(16)
                        w = _lam.poll_v4(_lam.stage_addr(uc_local, cur, Int32(0), 1, nbytes) + off)
                        val = _lmr._i32_to_f32_bits(w[0])
                        gidx = _lmr._f32_to_i32_rz(_lmr._i32_to_f32_bits(w[1]))
                        smax = _lmr._i32_to_f32_bits(w[2])
                        ssum = _lmr._i32_to_f32_bits(w[3])
            else:
                if tidx < self.total_slots:
                    off = Int64(req) * Int64(row_bytes) + Int64(tidx) * Int64(16)
                    w = _lam.poll_v4(_lam.stage_addr(uc_local, cur, Int32(0), 1, nbytes) + off)
                    val = _lmr._i32_to_f32_bits(w[0])
                    gidx = _lmr._f32_to_i32_rz(_lmr._i32_to_f32_bits(w[1]))
                    smax = _lmr._i32_to_f32_bits(w[2])
                    ssum = _lmr._i32_to_f32_bits(w[3])

            rm = smax
            for off in cutlass.range_constexpr(5):
                rm = _lmr._max_f32(rm, _lmr._shfl_xor_f32(rm, 16 >> off))
            if lane == 0 and warp < self.warps:
                _lmr._sts_f32(smem_max + warp * 4, rm)
            cute.arch.barrier()
            if warp == 0:
                wm = _lmr._neg_inf_f32()
                if lane < self.warps:
                    wm = _lmr._lds_f32(smem_max + lane * 4)
                for off in cutlass.range_constexpr(3):
                    wm = _lmr._max_f32(wm, _lmr._shfl_xor_f32(wm, 4 >> off))
                if lane == 0:
                    _lmr._sts_f32(smem_max, wm)
            cute.arch.barrier()
            row_max = _lmr._lds_f32(smem_max)

            is_ni = _lmr._is_neg_inf_f32(smax)
            shift = _lmr._selp_f32(is_ni, Float32(0.0), _lmr._sub_f32(smax, row_max))
            adj_val = _lmr._add_f32(val, shift)
            scale = _lmr._selp_f32(is_ni, Float32(0.0), _lmr._ex2_scaled_f32(shift))
            term = _lmr._mul_f32(ssum, scale)

            bv, bi, rs = adj_val, gidx, term
            for off in cutlass.range_constexpr(5):
                sh = 16 >> off
                ov = _lmr._shfl_xor_f32(bv, sh)
                oi = _lmr._shfl_xor_i32(bi, sh)
                bv, bi = _lmr._argmax_combine_pair(bv, bi, ov, oi)
                rs = _lmr._add_f32(rs, _lmr._shfl_xor_f32(rs, sh))
            if lane == 0 and warp < self.warps:
                _lmr._sts_f32(smem_val + warp * 4, bv)
                _lmr._sts_i32(smem_idx + warp * 4, bi)
                _lmr._sts_f32(smem_sum + warp * 4, rs)
            cute.arch.barrier()

            # Wait for producer completion before releasing next step and writing outputs/emb.
            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_wait()
                if cutlass.const_expr(self.early_launch):
                    _lam.griddepcontrol_launch_dependents()

            if warp == 0:
                wv = _lmr._neg_inf_f32()
                wi = Int32(_INT32_MAX)
                ws = Float32(0.0)
                if lane < self.warps:
                    wv = _lmr._lds_f32(smem_val + lane * 4)
                    wi = _lmr._lds_i32(smem_idx + lane * 4)
                    ws = _lmr._lds_f32(smem_sum + lane * 4)
                for off in cutlass.range_constexpr(3):
                    sh = 4 >> off
                    ov = _lmr._shfl_xor_f32(wv, sh)
                    oi = _lmr._shfl_xor_i32(wi, sh)
                    wv, wi = _lmr._argmax_combine_pair(wv, wi, ov, oi)
                    ws = _lmr._add_f32(ws, _lmr._shfl_xor_f32(ws, sh))
                if lane == 0:
                    _lmr._stg_i32(
                        tokens_ptr + (Int64(req) * stride_tokens + Int64(step)) * Int64(4), wi
                    )
                    norm_base = norm_ptr + (Int64(req) * stride_norm + Int64(2 * step)) * Int64(4)
                    _lmr._stg_f32(norm_base, row_max)
                    _lmr._stg_f32(norm_base + Int64(4), ws)
                    if cutlass.const_expr(self.write_emb):
                        _lmr._sts_i32(smem_tok, wi)

            if cutlass.const_expr(self.write_emb):
                cute.arch.barrier()
                tok = _lmr._lds_i32(smem_tok)
                dst_row = emb_ptr + Int64(req) * Int64(self.row_bytes_emb)
                src_row = w1_ptr + Int64(tok) * Int64(self.row_bytes_emb)
                for v in cutlass.range(tidx, self.copy_vecs, self.threads, unroll=1):
                    voff = Int64(v) * Int64(16)
                    if tok >= Int32(0) and tok < vocab:
                        d0, d1, d2, d3 = _lmr._ldg_nc_v4(src_row + voff)
                        _lam.st_v4(dst_row + voff, d0, d1, d2, d3)
                    else:
                        _lam.st_v4(dst_row + voff, Int32(0), Int32(0), Int32(0), Int32(0))

            if cutlass.const_expr(not self.helper_clear):
                _lam.clear_dirty_stages(
                    uc_local,
                    dirty,
                    nbytes,
                    dstages,
                    c0,
                    c1,
                    c2,
                    c3,
                    bidx * Int32(self.threads) + tidx,
                    m * Int32(self.threads),
                )

        if cutlass.const_expr(self.use_pdl and not self.early_launch):
            cute.arch.barrier()
            _lam.griddepcontrol_launch_dependents()


LamportMarkovFinishKernel.kernel.set_name_prefix(
    LamportMarkovFinishKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


# ---------------------------------------------------------------------------
# 3. PDL Init-Embed & Final Probability-Shard Normalize Kernels
# ---------------------------------------------------------------------------


class K31MarkovInitEmbedKernel:
    """PDL-enabled anchor ``markov_w1[first_prev_tokens] -> emb`` gather (64 threads/req)."""

    def __init__(self, row_bytes_emb: int, prev_i64: bool, use_pdl: bool):
        self.row_bytes_emb = row_bytes_emb
        self.copy_vecs = row_bytes_emb // 16
        self.prev_i64 = prev_i64
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        first_prev_ptr: Int64,
        w1_ptr: Int64,
        emb_ptr: Int64,
        num_reqs: Int32,
        vocab: Int32,
        stream: _cuda.CUstream,
    ):
        self.kernel(first_prev_ptr, w1_ptr, emb_ptr, vocab).launch(
            grid=(num_reqs, 1, 1),
            block=(64, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(self, first_prev_ptr: Int64, w1_ptr: Int64, emb_ptr: Int64, vocab: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        req, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.use_pdl):
            _lam.griddepcontrol_wait()
            _lam.griddepcontrol_launch_dependents()
        tok = Int32(0)
        if cutlass.const_expr(self.prev_i64):
            tok = Int32(_ld_i64(first_prev_ptr + Int64(req) * Int64(8)))
        else:
            tok = _ld_i32(first_prev_ptr + Int64(req) * Int64(4))
        dst_row = emb_ptr + Int64(req) * Int64(self.row_bytes_emb)
        src_row = w1_ptr + Int64(tok) * Int64(self.row_bytes_emb)
        for v in cutlass.range(tidx, self.copy_vecs, 64, unroll=1):
            voff = Int64(v) * Int64(16)
            if tok >= Int32(0) and tok < vocab:
                d0, d1, d2, d3 = _lmr._ldg_nc_v4(src_row + voff)
                _lam.st_v4(dst_row + voff, d0, d1, d2, d3)
            else:
                _lam.st_v4(dst_row + voff, Int32(0), Int32(0), Int32(0), Int32(0))


K31MarkovInitEmbedKernel.kernel.set_name_prefix(
    K31MarkovInitEmbedKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class K31MarkovNormalizeKernel:
    """PDL-enabled vectorized FP32 shard softmax / greedy one-hot normalizer."""

    def __init__(self, has_slots: bool, slots_i64: bool, use_pdl: bool):
        self.has_slots = has_slots
        self.slots_i64 = slots_i64
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        out_ptr: Int64,
        stride_out_slot: Int64,
        stride_out_step: Int64,
        slots_ptr: Int64,
        temp_ptr: Int64,
        norm_ptr: Int64,
        stride_norm: Int64,
        tokens_ptr: Int64,
        stride_tokens: Int64,
        num_reqs: Int32,
        num_steps: Int32,
        shard_width: Int32,
        col_base: Int32,
        greedy_threshold: Float32,
        stream: _cuda.CUstream,
    ):
        grid_v = (shard_width + Int32(1023)) // Int32(1024)
        self.kernel(
            out_ptr,
            stride_out_slot,
            stride_out_step,
            slots_ptr,
            temp_ptr,
            norm_ptr,
            stride_norm,
            tokens_ptr,
            stride_tokens,
            num_steps,
            shard_width,
            col_base,
            greedy_threshold,
        ).launch(
            grid=(grid_v, num_reqs * num_steps, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        out_ptr: Int64,
        stride_out_slot: Int64,
        stride_out_step: Int64,
        slots_ptr: Int64,
        temp_ptr: Int64,
        norm_ptr: Int64,
        stride_norm: Int64,
        tokens_ptr: Int64,
        stride_tokens: Int64,
        num_steps: Int32,
        shard_width: Int32,
        col_base: Int32,
        greedy_threshold: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        req = by // num_steps
        step = by - req * num_steps

        if cutlass.const_expr(self.use_pdl):
            _lam.griddepcontrol_wait()
            _lam.griddepcontrol_launch_dependents()

        slot_id = Int64(req)
        if cutlass.const_expr(self.has_slots):
            if cutlass.const_expr(self.slots_i64):
                slot_id = _ld_i64(slots_ptr + Int64(req) * Int64(8))
            else:
                slot_id = Int64(_ld_i32(slots_ptr + Int64(req) * Int64(4)))
        row_ptr = out_ptr + (slot_id * stride_out_slot + Int64(step) * stride_out_step) * Int64(4)
        temp = _ld_nc_f32(temp_ptr + Int64(req) * Int64(4))
        is_greedy = _le_f32_i32(temp, greedy_threshold)
        norm_base = norm_ptr + (Int64(req) * stride_norm + Int64(2 * step)) * Int64(4)
        row_max = _ld_f32(norm_base)
        inv_sum = _div_rn_f32(Float32(1.0), _ld_f32(norm_base + Int64(4)))
        tok = _ld_i32(tokens_ptr + (Int64(req) * stride_tokens + Int64(step)) * Int64(4))

        c0 = bx * Int32(1024) + tidx * Int32(4)
        if c0 + Int32(3) < shard_width:
            if is_greedy != Int32(0):
                p0 = _lmr._selp_f32(_eq_i32_i32(col_base + c0, tok), Float32(1.0), Float32(0.0))
                p1 = _lmr._selp_f32(
                    _eq_i32_i32(col_base + c0 + Int32(1), tok), Float32(1.0), Float32(0.0)
                )
                p2 = _lmr._selp_f32(
                    _eq_i32_i32(col_base + c0 + Int32(2), tok), Float32(1.0), Float32(0.0)
                )
                p3 = _lmr._selp_f32(
                    _eq_i32_i32(col_base + c0 + Int32(3), tok), Float32(1.0), Float32(0.0)
                )
                _lam.st_v4(
                    row_ptr + Int64(c0) * Int64(4),
                    _lmr._f32_to_i32_bits(p0),
                    _lmr._f32_to_i32_bits(p1),
                    _lmr._f32_to_i32_bits(p2),
                    _lmr._f32_to_i32_bits(p3),
                )
            else:
                sw = _lam.ld_v4(row_ptr + Int64(c0) * Int64(4))
                p0 = _lmr._mul_f32(
                    _lmr._ex2_scaled_f32(_lmr._sub_f32(_lmr._i32_to_f32_bits(sw[0]), row_max)),
                    inv_sum,
                )
                p1 = _lmr._mul_f32(
                    _lmr._ex2_scaled_f32(_lmr._sub_f32(_lmr._i32_to_f32_bits(sw[1]), row_max)),
                    inv_sum,
                )
                p2 = _lmr._mul_f32(
                    _lmr._ex2_scaled_f32(_lmr._sub_f32(_lmr._i32_to_f32_bits(sw[2]), row_max)),
                    inv_sum,
                )
                p3 = _lmr._mul_f32(
                    _lmr._ex2_scaled_f32(_lmr._sub_f32(_lmr._i32_to_f32_bits(sw[3]), row_max)),
                    inv_sum,
                )
                _lam.st_v4(
                    row_ptr + Int64(c0) * Int64(4),
                    _lmr._f32_to_i32_bits(p0),
                    _lmr._f32_to_i32_bits(p1),
                    _lmr._f32_to_i32_bits(p2),
                    _lmr._f32_to_i32_bits(p3),
                )
        else:
            for e in cutlass.range_constexpr(4):
                col = c0 + Int32(e)
                if col < shard_width:
                    p = Float32(0.0)
                    if is_greedy != Int32(0):
                        p = _lmr._selp_f32(
                            _eq_i32_i32(col_base + col, tok), Float32(1.0), Float32(0.0)
                        )
                    else:
                        s_v = _ld_f32(row_ptr + Int64(col) * Int64(4))
                        p = _lmr._mul_f32(
                            _lmr._ex2_scaled_f32(_lmr._sub_f32(s_v, row_max)), inv_sum
                        )
                    _lmr._stg_f32(row_ptr + Int64(col) * Int64(4), p)


K31MarkovNormalizeKernel.kernel.set_name_prefix(
    K31MarkovNormalizeKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


# ---------------------------------------------------------------------------
# Compilation caches & host entry points
# ---------------------------------------------------------------------------


@cute.experimental.jit
def _launch_cluster_push(
    gemm_op: cutlass.Constexpr,
    a: cute.Tensor,
    b: cute.Tensor,
    c: cute.Tensor,
    base_ptr: Int64,
    stride_base_req: Int64,
    out_ptr: Int64,
    stride_out_slot: Int64,
    slots_ptr: Int64,
    pad_slots_ptr: Int64,
    temp_ptr: Int64,
    seed_ptr: Int64,
    offset_ptr: Int64,
    offset_delta: Int64,
    mc_base: Int64,
    flags_ptr: Int64,
    num_reqs: Int32,
    shard_width: Int32,
    col_base: Int32,
    rank: Int32,
    dummy_slot_row: Int32,
    greedy_threshold: Float32,
    stream: _cuda.CUstream,
):
    a_t = cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0]))
    b_t = cute.make_tensor(b.iterator, cute.select(b.layout, mode=[2, 1, 0]))
    c_t = cute.make_tensor(c.iterator, cute.select(c.layout, mode=[1, 2, 0]))
    gemm_op(
        a_t,
        b_t,
        c_t,
        base_ptr,
        stride_base_req,
        out_ptr,
        stride_out_slot,
        slots_ptr,
        pad_slots_ptr,
        temp_ptr,
        seed_ptr,
        offset_ptr,
        offset_delta,
        mc_base,
        flags_ptr,
        num_reqs,
        shard_width,
        col_base,
        rank,
        dummy_slot_row,
        greedy_threshold,
        stream,
    )


@functools.cache
def _compiled_cluster_push(
    world: int,
    cta_n: int,
    ab_stages: int,
    logits_bf16: bool,
    has_slots: bool,
    slots_i64: bool,
    has_dummy_slot: bool,
    pad_slots_i64: bool,
    store_scaled: bool,
    use_pdl: bool,
    device_index: int,
    dump_dir: Optional[str] = None,
    greedy_only: bool = False,
):
    dev = torch.device("cuda", device_index)
    kern = K31MarkovW2ClusterPushKernel(
        world,
        cta_n,
        ab_stages=ab_stages,
        logits_bf16=logits_bf16,
        greedy_only=greedy_only,
        has_slots=has_slots,
        slots_i64=slots_i64,
        has_dummy_slot=has_dummy_slot,
        pad_slots_i64=pad_slots_i64,
        store_scaled=store_scaled,
        use_pdl=use_pdl,
    )
    emb_fake = torch.empty((cta_n, MARKOV_RANK), dtype=torch.bfloat16, device=dev)
    w2_t_fake = torch.empty((10240, MARKOV_RANK), dtype=torch.bfloat16, device=dev).t()
    out_fake = torch.empty((cta_n, 10240), dtype=torch.bfloat16, device=dev)
    a_t, b_t, c_t, _ = _skc._to_cute_swap(emb_fake, w2_t_fake, out_fake)
    addr = Int64(1 << 20)
    opts = f"--gpu-arch sm_103a --keep-cubin --keep-ptx --dump-dir {dump_dir}" if dump_dir else None
    kw = {"options": opts} if opts else {}
    return cute_ext.compile(
        _launch_cluster_push,
        kern,
        a_t,
        b_t,
        c_t,
        addr,
        Int64(10240),
        addr,
        Int64(71680),
        addr,
        addr,
        addr,
        addr,
        addr,
        Int64(0),
        addr,
        addr,
        Int32(1),
        Int32(10240),
        Int32(0),
        Int32(0),
        Int32(0),
        Float32(GREEDY_TEMPERATURE_THRESHOLD),
        _cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
        **kw,
    )


@functools.cache
def _compiled_finish(
    total_slots: int,
    row_bytes_emb: int,
    use_pdl: bool,
    write_emb: bool,
    early_launch: bool = True,
    dump_dir: Optional[str] = None,
):
    kern = LamportMarkovFinishKernel(total_slots, row_bytes_emb, use_pdl, write_emb, early_launch)
    a = Int64(1 << 20)
    opts = "--opt-level 2"
    if dump_dir is not None:
        opts = f"--gpu-arch sm_103a --keep-cubin --keep-ptx --dump-dir {dump_dir} --opt-level 2"
    return cute.compile(
        kern,
        a,
        a,
        a,
        a,
        a,
        a,
        Int32(1),
        Int32(7),
        Int32(14),
        Int32(163840),
        Int32(0),
        _cuda.CUstream(0),
        options=opts,
    )


@functools.cache
def _compiled_init_embed(
    row_bytes_emb: int, prev_i64: bool, use_pdl: bool, dump_dir: Optional[str] = None
):
    kern = K31MarkovInitEmbedKernel(row_bytes_emb, prev_i64, use_pdl)
    a = Int64(1 << 20)
    opts = "--opt-level 2"
    if dump_dir is not None:
        opts = f"--gpu-arch sm_103a --keep-cubin --keep-ptx --dump-dir {dump_dir} --opt-level 2"
    return cute.compile(kern, a, a, a, Int32(1), Int32(163840), _cuda.CUstream(0), options=opts)


@functools.cache
def _compiled_normalize(
    has_slots: bool, slots_i64: bool, use_pdl: bool, dump_dir: Optional[str] = None
):
    kern = K31MarkovNormalizeKernel(has_slots, slots_i64, use_pdl)
    a = Int64(1 << 20)
    opts = "--opt-level 2"
    if dump_dir is not None:
        opts = f"--gpu-arch sm_103a --keep-cubin --keep-ptx --dump-dir {dump_dir} --opt-level 2"
    return cute.compile(
        kern,
        a,
        Int64(71680),
        Int64(10240),
        a,
        a,
        a,
        Int64(14),
        a,
        Int64(7),
        Int32(1),
        Int32(7),
        Int32(10240),
        Int32(0),
        Float32(GREEDY_TEMPERATURE_THRESHOLD),
        _cuda.CUstream(0),
        options=opts,
    )


def can_use_cluster_push(
    local_block_logits: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2_shard: torch.Tensor,
    tp_size: int,
    stage_probs: Optional[torch.Tensor] = None,
) -> bool:
    """Whether the Cluster-8 epilogue-push Markov pipeline serves this shape and layout."""
    if not markov_cluster_push_enabled():
        return False
    if local_block_logits.ndim != 3:
        return False
    num_reqs, num_steps, shard_width = local_block_logits.shape
    if not (1 <= num_reqs <= 16 and num_steps >= 1 and tp_size > 1):
        return False
    if shard_width <= 0 or shard_width % 1024 != 0:
        return False
    total_slots = tp_size * (shard_width // 1024)
    if not 1 <= total_slots <= 256:
        return False
    if (
        not local_block_logits.is_cuda
        or local_block_logits.dtype not in (torch.bfloat16, torch.float32)
        or local_block_logits.stride(-1) != 1
        or (
            local_block_logits.data_ptr()
            % (8 if local_block_logits.dtype == torch.bfloat16 else 16)
        )
        != 0
        or (local_block_logits.stride(0) % 4) != 0
        or (local_block_logits.stride(1) % 4) != 0
        or not markov_w1.is_cuda
        or not markov_w2_shard.is_cuda
        or markov_w1.dtype != torch.bfloat16
        or markov_w2_shard.dtype != torch.bfloat16
        or markov_w1.ndim != 2
        or markov_w2_shard.ndim != 2
        or markov_w1.shape[1] != MARKOV_RANK
        or markov_w2_shard.shape[1] != MARKOV_RANK
        or not markov_w1.is_contiguous()
        or not markov_w2_shard.is_contiguous()
        or markov_w1.data_ptr() % 16 != 0
        or markov_w2_shard.data_ptr() % 32 != 0
    ):
        return False
    if stage_probs is not None:
        if (
            not stage_probs.is_cuda
            or stage_probs.dtype != torch.float32
            or stage_probs.stride(-1) != 1
            or stage_probs.data_ptr() % 16 != 0
            or (stage_probs.stride(0) % 4) != 0
            or (stage_probs.stride(1) % 4) != 0
        ):
            return False
    return torch.cuda.get_device_capability(markov_w1.device) in ((10, 0), (10, 3))


def run_markov_cluster_push_chain(
    local_block_logits: torch.Tensor,
    first_prev_tokens: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2_shard: torch.Tensor,
    temperatures: Optional[torch.Tensor],
    seeds: Optional[torch.Tensor],
    offsets: Optional[torch.Tensor],
    stage_probs: Optional[torch.Tensor],
    slots: Optional[torch.Tensor],
    tokens_out: torch.Tensor,
    norm_out: torch.Tensor,
    *,
    ws: "_lam.LamportWorkspace",
    tp_size: int,
    tp_rank: int,
    ab_stages: int = _DEFAULT_AB_STAGES,
    greedy_threshold: float = GREEDY_TEMPERATURE_THRESHOLD,
    dummy_slot_row: int = 0,
    pad_slots: Optional[torch.Tensor] = None,
    offset_base_delta: int = 0,
    offset_step_span: int = 0,
    use_pdl: bool = True,
    transition_bias: Optional[torch.Tensor] = None,
    parent_input: Optional[torch.Tensor] = None,
    parent_workspace=None,
) -> torch.Tensor:
    """Run the K-step Cluster-8 epilogue-push + early-poll Lamport Markov chain."""
    num_reqs, num_steps, shard_width = local_block_logits.shape
    store_scaled = stage_probs is not None
    greedy_only = temperatures is None
    if (
        greedy_only != (seeds is None)
        or greedy_only != (offsets is None)
        or (greedy_only and store_scaled)
    ):
        raise ValueError("The greedy Markov chain takes no sampling state or probability output")
    if (
        transition_bias is not None
        and (num_reqs, num_steps, shard_width, tp_size) == (1, 7, 10240, 16)
        and temperatures is not None
    ):
        from .lookup_markov import run_lookup_chain

        return run_lookup_chain(
            local_block_logits,
            first_prev_tokens,
            transition_bias,
            temperatures,
            seeds,
            offsets,
            stage_probs,
            slots,
            tokens_out,
            norm_out,
            ws=ws,
            tp_rank=tp_rank,
            greedy_threshold=greedy_threshold,
            dummy_slot_row=dummy_slot_row,
            pad_slots=pad_slots,
            offset_base_delta=offset_base_delta,
            offset_step_span=offset_step_span,
            use_pdl=use_pdl,
            parent_input=parent_input,
            parent_workspace=parent_workspace,
        )
    vocab = shard_width * tp_size
    col_base = tp_rank * shard_width
    device = local_block_logits.device
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)

    cta_n = 8 if num_reqs <= 8 else 16
    total_slots = tp_size * (shard_width // 1024)
    row_bytes_emb = markov_w1.shape[1] * markov_w1.element_size()

    emb = torch.empty((num_reqs, MARKOV_RANK), dtype=torch.bfloat16, device=device)
    dummy_c = torch.empty((num_reqs, shard_width), dtype=torch.bfloat16, device=device)
    w2_t = markov_w2_shard.detach().t()
    a_arg, b_arg, c_arg, _ = _skc._to_cute_swap(emb, w2_t, dummy_c)

    logits_bf16 = local_block_logits.dtype == torch.bfloat16
    prev_i64 = first_prev_tokens.dtype == torch.int64
    has_slots = stage_probs is not None and slots is not None
    slots_i64 = has_slots and slots.dtype == torch.int64
    has_dummy_slot = dummy_slot_row > 0 and pad_slots is not None
    pad_slots_i64 = has_dummy_slot and pad_slots.dtype == torch.int64
    offsets_1d = offsets is not None and offsets.ndim == 1

    init_fn = _compiled_init_embed(row_bytes_emb, prev_i64, use_pdl)
    init_fn(
        Int64(first_prev_tokens.data_ptr()),
        Int64(markov_w1.data_ptr()),
        Int64(emb.data_ptr()),
        Int32(num_reqs),
        Int32(vocab),
        stream,
    )

    push_fn = _compiled_cluster_push(
        tp_size,
        cta_n,
        ab_stages,
        logits_bf16,
        has_slots,
        slots_i64,
        has_dummy_slot,
        pad_slots_i64,
        store_scaled,
        use_pdl,
        dev_idx,
        greedy_only=greedy_only,
    )
    fin_emb_fn = _compiled_finish(total_slots, row_bytes_emb, use_pdl, True, True)
    fin_last_fn = _compiled_finish(total_slots, 0, use_pdl, False, False)

    uc_local = Int64(ws.uc_local)
    mc_base = Int64(ws.mc_base)
    flags_ptr = Int64(ws.flags.data_ptr())
    eff_rank = Int32(ws.rank)

    for step in range(num_steps):
        step_logits = local_block_logits[:, step]
        step_out_ptr = Int64(stage_probs[:, step].data_ptr()) if store_scaled else Int64(0)
        stride_out_slot = Int64(stage_probs.stride(0)) if store_scaled else Int64(0)
        step_offsets = offsets if offsets_1d or offsets is None else offsets[step]
        step_off_delta = Int64(offset_base_delta + step * offset_step_span if offsets_1d else 0)

        push_fn(
            a_arg,
            b_arg,
            c_arg,
            Int64(step_logits.data_ptr()),
            Int64(step_logits.stride(0)),
            step_out_ptr,
            stride_out_slot,
            Int64(slots.data_ptr() if has_slots else 0),
            Int64(pad_slots.data_ptr() if has_dummy_slot else 0),
            Int64(temperatures.data_ptr() if temperatures is not None else 0),
            Int64(seeds.data_ptr() if seeds is not None else 0),
            Int64(step_offsets.data_ptr() if step_offsets is not None else 0),
            step_off_delta,
            mc_base,
            flags_ptr,
            Int32(num_reqs),
            Int32(shard_width),
            Int32(col_base),
            eff_rank,
            Int32(dummy_slot_row),
            Float32(float(greedy_threshold)),
            stream,
        )
        write_emb = step + 1 < num_steps
        f_fn = fin_emb_fn if write_emb else fin_last_fn
        f_fn(
            uc_local,
            flags_ptr,
            Int64(markov_w1.data_ptr() if write_emb else 0),
            Int64(emb.data_ptr() if write_emb else 0),
            Int64(tokens_out.data_ptr()),
            Int64(norm_out.data_ptr()),
            Int32(num_reqs),
            Int32(tokens_out.stride(0)),
            Int32(norm_out.stride(0)),
            Int32(vocab),
            Int32(step),
            stream,
        )

    if store_scaled:
        norm_fn = _compiled_normalize(has_slots, slots_i64, use_pdl)
        norm_fn(
            Int64(stage_probs.data_ptr()),
            Int64(stage_probs.stride(0)),
            Int64(stage_probs.stride(1)),
            Int64(slots.data_ptr() if has_slots else 0),
            Int64(temperatures.data_ptr()),
            Int64(norm_out.data_ptr()),
            Int64(norm_out.stride(0)),
            Int64(tokens_out.data_ptr()),
            Int64(tokens_out.stride(0)),
            Int32(num_reqs),
            Int32(num_steps),
            Int32(shard_width),
            Int32(col_base),
            Float32(float(greedy_threshold)),
            stream,
        )

    return tokens_out


__all__ = [
    "MARKOV_RANK",
    "K31MarkovInitEmbedKernel",
    "K31MarkovNormalizeKernel",
    "K31MarkovW2ClusterPushKernel",
    "LamportMarkovFinishKernel",
    "can_use_cluster_push",
    "markov_cluster_push_enabled",
    "run_markov_cluster_push_chain",
]
