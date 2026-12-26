# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-launch fused GDN conv1d + SiLU + xsave + cached-replay + gated RMSNorm (CuTe DSL).

Replaces the two-launch Track T4 verify chain (`gdn_conv_lean_v4` + `cached_replay_norm_update`)
with ONE kernel launch per GDN layer at low batch (b=1..2 / b=1..4 on TEP8 2k/6v and TEP4 4k/12v),
eliminating 36 kernel launches/step, 36 inter-kernel PDL stalls, and 36 `[n*T, C]` global round-trips
of the post-conv `q|k|v` tensor (`mq_out`).

Architecture:
- Each CTA owns a contiguous slice of one v-head (`V_CTA = tpc * 16` channels, `tpc in {1, 2, 4, 8}`,
  `CLUSTER = 8 // tpc` CTAs per v-head; `tpc=8` is a whole v-head with `cluster=1` and zero DSMEM
  cluster barriers).
- Pre-wait (before `griddepcontrol_wait`, overlapping with the preceding `in_proj` GEMM):
  * Cycle 0 (no pointer dependencies): loads static `conv_w` (Q/K and V), `A_log`, `dt_bias`, and
    streams `norm_weight` into SMEM via `cp.async`, alongside `slot`, `xrow`, and `rslot`.
  * Immediately after `slot`/`rslot`: issues `p`/`rb`, `ssm_states` (register-direct `pf=1` or TMA
    bulk copy `pf=0` with `L2::evict_first`), `conv_state` (Q/K and V), and history `old_u`/`old_k`/
    `old_G` via `cp.async` (optionally speculative across both halves via `spec_hist=True` to remove
    the second HBM pointer-chase RTT).
- Post-wait (after `griddepcontrol_wait`, reading `proj` hot in L2 from `in_proj`):
  * Issues `cp.async` for gate input `z` (overlapped via `cp.async.wait_group 1` so Step 4 never
    stalls on `z`).
  * Loads raw `x` for Q, K (and V), writes raw `x` to `xsave` (`sp == 0` owns Q/K; every CTA owns
    its unique V slice) so post-step `promote_x` stays 100% unchanged and bitwise identical.
  * Computes bitwise-exact width-4 depthwise conv1d + SiLU (`_conv4_silu_bf16`) on Q & K into a
    bank-conflict-free SMEM buffer (`s_qk`, row pitch `320` bytes = 2.5 KB for `T=4`) and on V
    directly into `s_v` (optionally scheduled in Step 4 on warps disjoint from `hk_warp` to hide V
    conv completely behind Warp 1's `s_kh @ bq` MMA!).
  * Runs the exact `_Replay` recurrence, in-kernel checkpoint commit on wrap (`p + T > 16`), and
    exact Triton-order gated RMSNorm (`_n_mul`/`_n_add`/`_n_div`/`_n_sqrt`/`_np_ex2`), writing final
    `y` `[n, T, HV, V]` bf16 with 0 bit mismatches against T4 (`conv_lean_v4` + `cached_replay_norm_update`)
    and stock.

Gated behind default-off `TRTLLM_QWEN4_EXP_GDN_1LAUNCH=1`.
"""

from __future__ import annotations

import os
from typing import Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass import const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T as _ty
from cutlass.cutlass_dsl import dsl_user_op

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Default-off opt-in switch for single-launch fused GDN conv1d+SiLU+replay+norm on TEP4/8 (max_n=12).
GDN_1LAUNCH_ENV = "TRTLLM_QWEN4_EXP_GDN_1LAUNCH"

K, V, HIST = 128, 128, 16
GRP = 3
GEOMETRIES = ((16, 48), (8, 24), (4, 12), (2, 6))
TILES = GRP * (V // 16)  # 24 m-tiles per (request, k-head)
PU = 272
PK = 320
PK_QK = 320  # 256B payload + 64B pad -> 16-bank shift per row -> 0 bank conflicts on ld.shared.v4
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


def gdn_1launch_enabled() -> bool:
    """Whether default-off `TRTLLM_QWEN4_EXP_GDN_1LAUNCH=1` is enabled."""
    return os.environ.get(GDN_1LAUNCH_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def gdn_1launch_supported(
    n: int,
    t: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int = K,
    head_v_dim: int = V,
    history_size: int = HIST,
    *,
    max_n: int = 12,
) -> bool:
    """Whether single-launch fused GDN conv+replay+norm supports this verify geometry."""
    eff_max_n = max_n if num_k_heads <= 4 else min(max_n, 4)
    return (
        1 <= n <= eff_max_n
        and 2 <= t <= 8
        and t % 2 == 0
        and head_k_dim == K
        and head_v_dim == V
        and history_size == HIST
        and (num_k_heads, num_v_heads) in GEOMETRIES
    )


# ---------------------------------------------------------------------------------------
# inline PTX helpers
# ---------------------------------------------------------------------------------------


def _ir(x, cls, loc, ip):
    return cls(x).ir_value(loc=loc, ip=ip)


def _asm(ret, args, text, cons, loc, ip, side=False):
    return llvm.inline_asm(
        ret,
        args,
        text,
        cons,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _unpack(res, n, ty, loc, ip):
    return [
        ty(
            llvm.extractvalue(
                _ty.i32() if ty is cutlass.Int32 else _ty.f32(), res, [i], loc=loc, ip=ip
            )
        )
        for i in range(n)
    ]


@dsl_user_op
def _policy_evict_first(*, loc=None, ip=None):
    return cutlass.Int64(
        _asm(_ty.i64(), [], "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;", "=l", loc, ip)
    )


@dsl_user_op
def _ldg4_hint_c(gaddr, pol, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([_ty.i32()] * 4),
        [_ir(gaddr, cutlass.Int64, loc, ip), _ir(pol, cutlass.Int64, loc, ip)],
        "ld.global.L1::no_allocate.L2::cache_hint.v4.b32 {$0, $1, $2, $3}, [$4], $5;",
        "=r,=r,=r,=r,l,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Int32, loc, ip)


@dsl_user_op
def _ldg4_hint_c_256b(gaddr, pol, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([_ty.i32()] * 4),
        [_ir(gaddr, cutlass.Int64, loc, ip), _ir(pol, cutlass.Int64, loc, ip)],
        "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.b32 {$0, $1, $2, $3}, [$4], $5;",
        "=r,=r,=r,=r,l,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Int32, loc, ip)


@dsl_user_op
def _ldg4_plain(gaddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([_ty.i32()] * 4),
        [_ir(gaddr, cutlass.Int64, loc, ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Int32, loc, ip)


@dsl_user_op
def _ldg4_nc(gaddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([_ty.i32()] * 4),
        [_ir(gaddr, cutlass.Int64, loc, ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Int32, loc, ip)


@dsl_user_op
def _ldg2_plain(gaddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([_ty.i32()] * 2),
        [_ir(gaddr, cutlass.Int64, loc, ip)],
        "ld.global.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 2, cutlass.Int32, loc, ip)


@dsl_user_op
def _ldg2_nc(gaddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([_ty.i32()] * 2),
        [_ir(gaddr, cutlass.Int64, loc, ip)],
        "ld.global.nc.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 2, cutlass.Int32, loc, ip)


@dsl_user_op
def _ldg_u32(gaddr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            _ty.i32(),
            [_ir(gaddr, cutlass.Int64, loc, ip)],
            "ld.global.b32 $0, [$1];",
            "=r,l",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _ldg_u16(gaddr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            _ty.i32(),
            [_ir(gaddr, cutlass.Int64, loc, ip)],
            "{ .reg .u16 h; ld.global.u16 h, [$1]; cvt.u32.u16 $0, h; }",
            "=r,l",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _stg4(gaddr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(gaddr, cutlass.Int64, loc, ip)]
        + [_ir(x, cutlass.Int32, loc, ip) for x in (a, b, c, d)],
        "{ st.global.v4.b32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }",
        "=r,l,r,r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg4_cs(gaddr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(gaddr, cutlass.Int64, loc, ip)]
        + [_ir(x, cutlass.Int32, loc, ip) for x in (a, b, c, d)],
        "{ st.global.cs.v4.b32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }",
        "=r,l,r,r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg2(gaddr, a, b, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [
            _ir(gaddr, cutlass.Int64, loc, ip),
            _ir(a, cutlass.Int32, loc, ip),
            _ir(b, cutlass.Int32, loc, ip),
        ],
        "{ st.global.v2.b32 [$1], {$2, $3}; mov.u32 $0, 0; }",
        "=r,l,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg_u32(gaddr, a, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(gaddr, cutlass.Int64, loc, ip), _ir(a, cutlass.Int32, loc, ip)],
        "{ st.global.b32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg_u16(gaddr, a, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(gaddr, cutlass.Int64, loc, ip), _ir(a, cutlass.Int32, loc, ip)],
        "{ .reg .u16 h; cvt.u16.u32 h, $2; st.global.u16 [$1], h; mov.u32 $0, 0; }",
        "=r,l,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg_bf16(gaddr, x, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(gaddr, cutlass.Int64, loc, ip), _ir(x, cutlass.Float32, loc, ip)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $2; st.global.b16 [$1], h; mov.u32 $0, 0; }",
        "=r,l,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _stg_f32(gaddr, x, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(gaddr, cutlass.Int64, loc, ip), _ir(x, cutlass.Float32, loc, ip)],
        "{ st.global.f32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _ldg_i32(gaddr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            _ty.i32(),
            [_ir(gaddr, cutlass.Int64, loc, ip)],
            "ld.global.b32 $0, [$1];",
            "=r,l",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _ldg_f32p(gaddr, pred, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _ty.f32(),
            [_ir(gaddr, cutlass.Int64, loc, ip), _ir(pred, cutlass.Int32, loc, ip)],
            "{ .reg .pred q; setp.ne.b32 q, $2, 0; mov.f32 $0, 0f00000000; @q ld.global.f32 $0, [$1]; }",
            "=f,l,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _ldg_f32p_nc(gaddr, pred, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _ty.f32(),
            [_ir(gaddr, cutlass.Int64, loc, ip), _ir(pred, cutlass.Int32, loc, ip)],
            "{ .reg .pred q; setp.ne.b32 q, $2, 0; mov.f32 $0, 0f00000000; @q ld.global.nc.f32 $0, [$1]; }",
            "=f,l,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _ldg_b16p(gaddr, pred, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            _ty.i32(),
            [_ir(gaddr, cutlass.Int64, loc, ip), _ir(pred, cutlass.Int32, loc, ip)],
            "{ .reg .pred q; setp.ne.b32 q, $2, 0; mov.b32 $0, 0; @q ld.global.u16 $0, [$1]; }",
            "=r,l,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _b16_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _ty.f32(),
            [_ir(x, cutlass.Int32, loc, ip)],
            "{ .reg .b32 t; shl.b32 t, $1, 16; mov.b32 $0, t; }",
            "=f,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _conv4_silu_bf16(c0, c1, c2, c3, w01, w23, *, loc=None, ip=None):
    """Bitwise-exact width-4 conv + SiLU matching `gdn_conv_lean_v4._conv4_silu_bf16`."""
    return cutlass.Int32(
        _asm(
            _ty.i32(),
            [_ir(v, cutlass.Int32, loc, ip) for v in (c0, c1, c2, c3, w01, w23)],
            """{
                .reg .b32 p01, p23, m0, m1;
                .reg .f32 f0, f1, f2, f3, acc, neg, ex, den, y;
                .reg .b16 h0, h1, h2, h3, yh;
                prmt.b32 p01, $1, $2, 0x5410;
                prmt.b32 p23, $3, $4, 0x5410;
                mul.rn.bf16x2 m0, p01, $5;
                mul.rn.bf16x2 m1, p23, $6;
                mov.b32 {h0, h1}, m0;
                mov.b32 {h2, h3}, m1;
                cvt.f32.bf16 f0, h0;
                cvt.f32.bf16 f1, h1;
                cvt.f32.bf16 f2, h2;
                cvt.f32.bf16 f3, h3;
                add.rn.f32 acc, f0, 0f00000000;
                add.rn.f32 acc, acc, f1;
                add.rn.f32 acc, acc, f2;
                add.rn.f32 acc, acc, f3;
                mul.rn.f32 neg, acc, 0fBFB8AA3B;
                ex2.approx.ftz.f32 ex, neg;
                add.rn.f32 den, ex, 0f3F800000;
                div.approx.f32 y, acc, den;
                cvt.rn.bf16.f32 yh, y;
                mov.b32 $0, {yh, 0};
            }""",
            "=r,r,r,r,r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _cp16z(saddr, gaddr, nbytes, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [
            _ir(saddr, cutlass.Int32, loc, ip),
            _ir(gaddr, cutlass.Int64, loc, ip),
            _ir(nbytes, cutlass.Int32, loc, ip),
        ],
        "{ cp.async.cg.shared.global [$1], [$2], 16, $3; mov.u32 $0, 0; }",
        "=r,r,l,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _cp_commit(*, loc=None, ip=None):
    _asm(_ty.i32(), [], "{ cp.async.commit_group; mov.u32 $0, 0; }", "=r", loc, ip, side=True)


@dsl_user_op
def _cp_wait_all(*, loc=None, ip=None):
    _asm(_ty.i32(), [], "{ cp.async.wait_all; mov.u32 $0, 0; }", "=r", loc, ip, side=True)


@dsl_user_op
def _cp_wait_group_1(*, loc=None, ip=None):
    _asm(_ty.i32(), [], "{ cp.async.wait_group 1; mov.u32 $0, 0; }", "=r", loc, ip, side=True)


@dsl_user_op
def _cp_wait_group_0(*, loc=None, ip=None):
    _asm(_ty.i32(), [], "{ cp.async.wait_group 0; mov.u32 $0, 0; }", "=r", loc, ip, side=True)


@dsl_user_op
def _sts_u16(saddr, a, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(saddr, cutlass.Int32, loc, ip), _ir(a, cutlass.Int32, loc, ip)],
        "{ .reg .u16 h; cvt.u16.u32 h, $2; st.shared.u16 [$1], h; mov.u32 $0, 0; }",
        "=r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _sts_i32(saddr, a, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(saddr, cutlass.Int32, loc, ip), _ir(a, cutlass.Int32, loc, ip)],
        "{ st.shared.b32 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _sts_v2(saddr, a, b, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [
            _ir(saddr, cutlass.Int32, loc, ip),
            _ir(a, cutlass.Int32, loc, ip),
            _ir(b, cutlass.Int32, loc, ip),
        ],
        "{ st.shared.v2.b32 [$1], {$2, $3}; mov.u32 $0, 0; }",
        "=r,r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _sts_v4(saddr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(saddr, cutlass.Int32, loc, ip)]
        + [_ir(x, cutlass.Int32, loc, ip) for x in (a, b, c, d)],
        "{ st.shared.v4.b32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }",
        "=r,r,r,r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _sts_f32(saddr, a, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(saddr, cutlass.Int32, loc, ip), _ir(a, cutlass.Float32, loc, ip)],
        "{ st.shared.f32 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _sts2_f32(saddr, a, b, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [
            _ir(saddr, cutlass.Int32, loc, ip),
            _ir(a, cutlass.Float32, loc, ip),
            _ir(b, cutlass.Float32, loc, ip),
        ],
        "{ st.shared.v2.f32 [$1], {$2, $3}; mov.u32 $0, 0; }",
        "=r,r,f,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _sts_bf16(saddr, a, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(saddr, cutlass.Int32, loc, ip), _ir(a, cutlass.Float32, loc, ip)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $2; st.shared.b16 [$1], h; mov.u32 $0, 0; }",
        "=r,r,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _lds_i32(saddr, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            _ty.i32(),
            [_ir(saddr, cutlass.Int32, loc, ip)],
            "ld.shared.b32 $0, [$1];",
            "=r,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _lds_f32(saddr, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _ty.f32(),
            [_ir(saddr, cutlass.Int32, loc, ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _lds_bf16(saddr, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _ty.f32(),
            [_ir(saddr, cutlass.Int32, loc, ip)],
            "{ .reg .b16 h; ld.shared.b16 h, [$1]; cvt.f32.bf16 $0, h; }",
            "=f,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _lds4_i32(saddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([_ty.i32()] * 4),
        [_ir(saddr, cutlass.Int32, loc, ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Int32, loc, ip)


@dsl_user_op
def _lds4_f32(saddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([_ty.f32()] * 4),
        [_ir(saddr, cutlass.Int32, loc, ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Float32, loc, ip)


@dsl_user_op
def _ldsm4t(saddr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([_ty.i32()] * 4),
        [_ir(saddr, cutlass.Int32, loc, ip)],
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
        side=True,
    )
    return _unpack(res, 4, cutlass.Int32, loc, ip)


@dsl_user_op
def _mma(a, b, c, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([_ty.f32()] * 4),
        [_ir(v, cutlass.Int32, loc, ip) for v in a]
        + [_ir(v, cutlass.Int32, loc, ip) for v in b]
        + [_ir(v, cutlass.Float32, loc, ip) for v in c],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        loc,
        ip,
    )
    return _unpack(res, 4, cutlass.Float32, loc, ip)


@dsl_user_op
def _bf2_pack(lo, hi, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            _ty.i32(),
            [_ir(lo, cutlass.Float32, loc, ip), _ir(hi, cutlass.Float32, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _bf2_lo_v(w, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _ty.f32(),
            [_ir(w, cutlass.Int32, loc, ip)],
            "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $1; cvt.f32.bf16 $0, lo; }",
            "=f,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _bf2_hi_v(w, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _ty.f32(),
            [_ir(w, cutlass.Int32, loc, ip)],
            "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $1; cvt.f32.bf16 $0, hi; }",
            "=f,r",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _bf2_lo(w, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _ty.f32(),
            [_ir(w, cutlass.Int32, loc, ip)],
            "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $1; cvt.f32.bf16 $0, lo; }",
            "=f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _bf2_hi(w, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _ty.f32(),
            [_ir(w, cutlass.Int32, loc, ip)],
            "{ .reg .b16 lo, hi; mov.b32 {lo, hi}, $1; cvt.f32.bf16 $0, hi; }",
            "=f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _ex2(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _ty.f32(),
            [_ir(x, cutlass.Float32, loc, ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _lg2(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _ty.f32(),
            [_ir(x, cutlass.Float32, loc, ip)],
            "lg2.approx.ftz.f32 $0, $1;",
            "=f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _div_approx(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _ty.f32(),
            [_ir(a, cutlass.Float32, loc, ip), _ir(b, cutlass.Float32, loc, ip)],
            "div.approx.ftz.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _div_rn(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _ty.f32(),
            [_ir(a, cutlass.Float32, loc, ip), _ir(b, cutlass.Float32, loc, ip)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _sqrt_rn(x, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(_ty.f32(), [_ir(x, cutlass.Float32, loc, ip)], "sqrt.rn.f32 $0, $1;", "=f,f", loc, ip)
    )


@dsl_user_op
def _mbar_init(saddr, count, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(saddr, cutlass.Int32, loc, ip), _ir(count, cutlass.Int32, loc, ip)],
        "{ mbarrier.init.shared::cta.b64 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _fence_mbar_init(*, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [],
        "{ fence.mbarrier_init.release.cluster; mov.u32 $0, 0; }",
        "=r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _bulk_g2s(saddr, gaddr, nbytes, mbar, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [
            _ir(saddr, cutlass.Int32, loc, ip),
            _ir(gaddr, cutlass.Int64, loc, ip),
            _ir(nbytes, cutlass.Int32, loc, ip),
            _ir(mbar, cutlass.Int32, loc, ip),
        ],
        "{ mbarrier.arrive.expect_tx.shared::cta.b64 _, [$4], $3; "
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$1], [$2], $3, [$4]; "
        "mov.u32 $0, 0; }",
        "=r,r,l,r,r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _bulk_g2s_hint(saddr, gaddr, nbytes, mbar, pol, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [
            _ir(saddr, cutlass.Int32, loc, ip),
            _ir(gaddr, cutlass.Int64, loc, ip),
            _ir(nbytes, cutlass.Int32, loc, ip),
            _ir(mbar, cutlass.Int32, loc, ip),
            _ir(pol, cutlass.Int64, loc, ip),
        ],
        "{ mbarrier.arrive.expect_tx.shared::cta.b64 _, [$4], $3; "
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [$1], [$2], $3, [$4], $5; "
        "mov.u32 $0, 0; }",
        "=r,r,l,r,r,l",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _mbar_wait(mbar, phase, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(mbar, cutlass.Int32, loc, ip), _ir(phase, cutlass.Int32, loc, ip)],
        "{ .reg .pred P1; LAB_WAIT: mbarrier.try_wait.parity.shared::cta.b64 P1, [$1], $2; "
        "@P1 bra DONE; bra LAB_WAIT; DONE: mov.u32 $0, 0; }",
        "=r,r,r",
        loc,
        ip,
        side=True,
    )


def _n_unary(text, side=False):
    @dsl_user_op
    def op(x, *, loc=None, ip=None):
        return cutlass.Float32(
            _asm(_ty.f32(), [_ir(x, cutlass.Float32, loc, ip)], text, "=f,f", loc, ip, side=side)
        )

    return op


def _n_binary(text, side=False):
    @dsl_user_op
    def op(a, b, *, loc=None, ip=None):
        return cutlass.Float32(
            _asm(
                _ty.f32(),
                [_ir(a, cutlass.Float32, loc, ip), _ir(b, cutlass.Float32, loc, ip)],
                text,
                "=f,f,f",
                loc,
                ip,
                side=side,
            )
        )

    return op


_n_round_bf16 = _n_unary("{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.f32.bf16 $0, h; }")
_n_mul = _n_binary("mul.rn.f32 $0, $1, $2;")
_n_add = _n_binary("add.rn.f32 $0, $1, $2;")
_n_div = _n_binary("div.full.f32 $0, $1, $2;")
_n_sqrt = _n_unary("sqrt.approx.ftz.f32 $0, $1;")
_np_mul = _n_binary("mul.rn.f32 $0, $1, $2;", True)
_np_add = _n_binary("add.rn.f32 $0, $1, $2;", True)
_np_round_bf16 = _n_unary("{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.f32.bf16 $0, h; }", True)
_np_div = _n_binary("div.full.f32 $0, $1, $2;", True)
_np_ex2 = _n_unary("ex2.approx.f32 $0, $1;", True)


@dsl_user_op
def _mapa(saddr, rank, *, loc=None, ip=None):
    return cutlass.Int32(
        _asm(
            _ty.i32(),
            [_ir(saddr, cutlass.Int32, loc, ip), _ir(rank, cutlass.Int32, loc, ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_dsmem_f32(saddr, val, *, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [_ir(saddr, cutlass.Int32, loc, ip), _ir(val, cutlass.Float32, loc, ip)],
        "{ st.shared::cluster.f32 [$1], $2; mov.u32 $0, 0; }",
        "=r,r,f",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _cluster_arrive_relaxed(*, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [],
        "{ barrier.cluster.arrive.relaxed.aligned; mov.u32 $0, 0; }",
        "=r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _cluster_arrive_release(*, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [],
        "{ barrier.cluster.arrive.release.aligned; mov.u32 $0, 0; }",
        "=r",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _cluster_wait(*, loc=None, ip=None):
    _asm(
        _ty.i32(), [], "{ barrier.cluster.wait.aligned; mov.u32 $0, 0; }", "=r", loc, ip, side=True
    )


@dsl_user_op
def _cluster_wait_acquire(*, loc=None, ip=None):
    _asm(
        _ty.i32(),
        [],
        "{ barrier.cluster.wait.acquire.aligned; mov.u32 $0, 0; }",
        "=r",
        loc,
        ip,
        side=True,
    )


def _exp(x):
    return _ex2(x * LOG2E)


def _shfl_xor(x, m):
    return cute.arch.shuffle_sync_bfly(x, offset=m)


@dsl_user_op
def _shfl_idx_f32(x, src_lane, *, loc=None, ip=None):
    return cutlass.Float32(
        _asm(
            _ty.f32(),
            [_ir(x, cutlass.Float32, loc, ip), _ir(src_lane, cutlass.Int32, loc, ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            loc,
            ip,
        )
    )


# ---------------------------------------------------------------------------------------
# Fused single-launch kernel
# ---------------------------------------------------------------------------------------


class _FusedConvReplayNorm:
    def __init__(
        self,
        *,
        T: int,
        h: int,
        hv: int,
        tpc: int = 8,
        warps: int = 8,
        pf: int = 1,
        minb: int = 1,
        commit: bool = True,
        pdl: bool = True,
        l2norm: bool = True,
        gating: bool = True,
        g_f32: bool = False,
        b_f32: bool = False,
        rsep: bool = False,
        evict_first: bool = True,
        early_acc: bool = True,
        spec_hist: bool = False,
        v_in_step4: bool = True,
        trigger_top: bool = False,
        split_cp_wait: bool = True,
        lo_split: bool = True,
        defer_non_qk: bool = True,
        defer_prb: bool = False,
        cs_first: bool = True,
        ld_256b: bool = False,
        commit_cs: bool = False,
        prefetch_skh: bool = True,
        balance_warps: bool = True,
    ):
        assert 2 <= T <= 8 and T % 2 == 0, f"even T in 2..8 required, got {T}"
        assert (h, hv) in GEOMETRIES, f"unsupported geometry {(h, hv)}"
        assert (
            tpc in (1, 2, 4, 8)
            and warps in (1, 2, 4, 8)
            and tpc % warps == 0
            and (tpc * 16) // (32 * warps) <= 2
        ), f"unsupported (tpc={tpc}, warps={warps})"
        self.T = T
        self.TP = 4 if T <= 4 else 8
        self.NT = self.TP // 4
        self.H, self.HV = h, hv
        self.C = 2 * h * K + hv * V
        self.tpc, self.W = tpc, warps
        self.tpw = tpc // warps
        self.S = TILES // tpc
        self.v_cta = tpc * 16
        self.v_chunks = self.v_cta // 8
        self.pu_act = self.v_cta * 2 + 16
        self.cluster = 8 // tpc
        self.commit, self.pdl = bool(commit), bool(pdl)
        self.pf = max(0, min(int(pf), self.tpw))
        self.nsm = self.tpw - self.pf
        self.minb = int(minb)
        self.l2norm = bool(l2norm)
        self.gating = bool(gating)
        self.g_f32, self.b_f32 = bool(g_f32), bool(b_f32)
        self.rsep = bool(rsep)
        self.evict_first = bool(evict_first)
        self.use_early = bool(early_acc)
        self.spec_hist = bool(spec_hist)
        self.v_in_step4 = bool(v_in_step4)
        self.trigger_top = bool(trigger_top)
        self.split_cp_wait = bool(split_cp_wait)
        self.lo_split = bool(lo_split)
        self.defer_non_qk = bool(defer_non_qk)
        self.defer_prb = bool(defer_prb and defer_non_qk and spec_hist)
        self.cs_first = bool(cs_first)
        self.ld_256b = bool(ld_256b)
        self.commit_cs = bool(commit_cs)
        self.prefetch_skh = bool(prefetch_skh)
        self.balance_warps = bool(
            balance_warps
            and warps >= 4
            and self.tpw == 1
            and self.NT == 1
            and self.pf == 1
            and self.use_early
        )

        # Q+K conv channel assignment: all NTHR threads cover 256 channels (128 Q + 128 K).
        nthr = 32 * warps
        self.cpth_qk = 256 // nthr
        assert self.cpth_qk in (1, 2, 4, 8)

        # V conv channel assignment: warp-uniform & disjoint from hk_warp (=1 when W>=2) whenever possible.
        if warps >= 4 and self.v_cta <= (warps - 2) * 32:
            self.v_tid0 = 64
            self.cpth_v = 1
            self.v_n_thr = self.v_cta
        elif warps == 4 and self.v_cta == 128:
            self.v_tid0 = 64
            self.cpth_v = 2
            self.v_n_thr = 64
        elif warps == 2 and self.v_cta <= 32:
            self.v_tid0 = 0
            self.cpth_v = 1
            self.v_n_thr = self.v_cta
        elif warps == 2 and self.v_cta == 64:
            self.v_tid0 = 0
            self.cpth_v = 2
            self.v_n_thr = 32
        else:
            self.v_tid0 = 0
            self.cpth_v = max(1, self.v_cta // nthr)
            self.v_n_thr = self.v_cta // self.cpth_v
        assert self.cpth_v in (1, 2) and self.v_n_thr * self.cpth_v == self.v_cta

        nset = 2 if self.spec_hist else 1
        self.nset = nset
        self.RP = (2 * self.TP + 4) * 4

        # Shared memory layout (all base offsets 16B aligned).
        o = 0
        self.o_st = o
        o += warps * self.nsm * 4096
        self.o_mb = o
        o += -(-(warps * self.nsm * 8) // 16) * 16
        self.o_u = o
        o += nset * 16 * self.pu_act
        self.o_kh = o
        o += nset * 16 * PK
        self.o_kp = o
        o += 16 * PU if self.commit else 0
        self.o_qk = o
        o += 2 * T * PK_QK
        self.o_v = o
        o += T * (self.v_cta * 2)
        self.o_x = o
        o += warps * 16 * self.RP
        self.o_kk = o
        o += 16 * 8 * 4
        self.o_cf = o
        o += 16 * 16 * 2
        self.o_gh = o
        o += nset * 16 * 4
        self.o_dec = o
        o += 16 * 4
        self.o_g = o
        o += 8 * 4
        self.o_eg = o
        o += 8 * 4
        self.o_beta = o
        o += 8 * 4
        self.o_a = o
        o += 64 * 4
        self.o_cq = o
        o += 64 * 4
        self.o_egs = o
        o += 16
        self.o_nz = o
        o += T * (self.v_cta * 2)
        self.o_ngw = o
        o += self.v_cta * 2
        self.o_sq = o
        o += T * 32 * 4
        self.smem = -(-o // 128) * 128 + 128

    @cute.jit
    def __call__(
        self,
        sidx_t: cute.Tensor,
        x_ptr: cutlass.Int64,
        x_stride: cutlass.Int64,
        cw_ptr: cutlass.Int64,
        cs_ptr: cutlass.Int64,
        cs_stride: cutlass.Int64,
        xr_ptr: cutlass.Int64,
        xs_ptr: cutlass.Int64,
        g_ptr: cutlass.Int64,
        g_st: cutlass.Int64,
        b_ptr: cutlass.Int64,
        b_st: cutlass.Int64,
        alog_ptr: cutlass.Int64,
        dtb_ptr: cutlass.Int64,
        h_ptr: cutlass.Int64,
        h_ss: cutlass.Int64,
        pnat_ptr: cutlass.Int64,
        buf_ptr: cutlass.Int64,
        ou_ptr: cutlass.Int64,
        ok_ptr: cutlass.Int64,
        og_ptr: cutlass.Int64,
        ridx_ptr: cutlass.Int64,
        u_ss: cutlass.Int64,
        k_ss: cutlass.Int64,
        g_ss: cutlass.Int64,
        pnat_ss: cutlass.Int64,
        buf_ss: cutlass.Int64,
        z_ptr: cutlass.Int64,
        z_st: cutlass.Int64,
        gw_ptr: cutlass.Int64,
        y_ptr: cutlass.Int64,
        n_rows: cutlass.Int32,
        pad_slot: cutlass.Int32,
        scale: cutlass.Float32,
        eps: cutlass.Float32,
        stream,
    ):
        k_call = self.kernel(
            sidx_t.iterator.toint(),
            x_ptr,
            x_stride,
            cw_ptr,
            cs_ptr,
            cs_stride,
            xr_ptr,
            xs_ptr,
            g_ptr,
            g_st,
            b_ptr,
            b_st,
            alog_ptr,
            dtb_ptr,
            h_ptr,
            h_ss,
            pnat_ptr,
            buf_ptr,
            ou_ptr,
            ok_ptr,
            og_ptr,
            ridx_ptr,
            u_ss,
            k_ss,
            g_ss,
            pnat_ss,
            buf_ss,
            z_ptr,
            z_st,
            gw_ptr,
            y_ptr,
            pad_slot,
            scale,
            eps,
        )
        if const_expr(self.cluster > 1):
            k_call.launch(
                grid=[n_rows * (self.H * self.S), 1, 1],
                block=[32 * self.W, 1, 1],
                cluster=[self.cluster, 1, 1],
                smem=self.smem,
                stream=stream,
                use_pdl=self.pdl,
                min_blocks_per_mp=self.minb,
            )
        else:
            k_call.launch(
                grid=[n_rows * (self.H * self.S), 1, 1],
                block=[32 * self.W, 1, 1],
                smem=self.smem,
                stream=stream,
                use_pdl=self.pdl,
                min_blocks_per_mp=self.minb,
            )

    # -- inline traced helpers ----------------------------------------------------------------

    def _tile_addr(self, h_ptr, slot64, h_ss, h, sp, warp, i, g, c):
        mt = sp * self.tpc + warp + self.W * i
        hv = h * GRP + mt // 8
        v0 = (mt % 8) * 16
        base = h_ptr + (slot64 * h_ss + cutlass.Int64(hv * V + v0) * K) * 2
        return base + cutlass.Int64(g * 256 + c * 16)

    def _load_tile(self, addr, pol=None):
        regs = []
        ld_fn = _ldg4_hint_c_256b if self.ld_256b else _ldg4_hint_c
        for jj in range(4):
            for off in (jj * 64, 2048 + jj * 64):
                if pol is not None:
                    regs.extend(ld_fn(addr + off, pol))
                else:
                    regs.extend(_ldg4_plain(addr + off))
        return regs

    def _smem_tile(self, s_st, s_mb, i, g, c, zi):
        kslot = i - self.pf
        _mbar_wait(s_mb + kslot * 8, zi)
        tb = s_st + kslot * 4096 + g * 256 + c * 16
        godd = (g % 2) == 1
        raw = []
        for ii in range(4):
            jsw = (g % 2) ^ ii
            raw.append(_lds4_i32(tb + jsw * 64))
            raw.append(_lds4_i32(tb + 2048 + jsw * 64))
        cur = []
        for jj in range(4):
            for rr in range(2):
                for e in range(4):
                    cur.append(
                        cutlass.Int32(
                            cutlass.select_(godd, raw[2 * (jj ^ 1) + rr][e], raw[2 * jj + rr][e])
                        )
                    )
        return cur

    def _tile_dots(self, cur, bq, zf):
        NT = self.NT
        acc0 = [[zf, zf, zf, zf] for _ in range(NT)]
        acc1 = [[zf, zf, zf, zf] for _ in range(NT)]
        for jj in range(4):
            for s in range(2):
                a = (
                    cur[8 * jj + 2 * s],
                    cur[8 * jj + 4 + 2 * s],
                    cur[8 * jj + 2 * s + 1],
                    cur[8 * jj + 4 + 2 * s + 1],
                )
                for nt in range(NT):
                    bfr = (bq[nt][4 * jj + 2 * s], bq[nt][4 * jj + 2 * s + 1])
                    if s == 0:
                        acc0[nt] = _mma(a, bfr, acc0[nt])
                    else:
                        acc1[nt] = _mma(a, bfr, acc1[nt])
        return [[acc0[nt][e] + acc1[nt][e] for e in range(4)] for nt in range(NT)]

    def _qk_raw_smem(self, nt, s_qk, g, c, scale):
        """Read post-conv Q or K column from conflict-free SMEM `s_qk` (stride `PK_QK`)."""
        T, TP = self.T, self.TP
        zi = cutlass.Int32(0)
        t = g % 4 if TP == 4 else g
        tc = cutlass.min(t, T - 1)
        if TP == 4:
            is_q = g >= 4
            row = cutlass.Int32(cutlass.select_(is_q, T + tc, tc))
            mult = cutlass.Float32(cutlass.select_(is_q, scale, cutlass.Float32(1.0)))
        elif nt == 1:
            is_q = g >= 0
            row = T + tc
            mult = scale
        else:
            is_q = g < 0
            row = tc
            mult = cutlass.Float32(1.0)
        base = s_qk + row * PK_QK + c * 16
        raw = []
        for jj in range(4):
            w4 = _lds4_i32(base + jj * 64)
            if const_expr(T == TP):
                raw.extend(w4)
            else:
                valid = t < T
                for w in w4:
                    raw.append(cutlass.Int32(cutlass.select_(valid, w, zi)))
        return raw, is_q, mult

    def _qk_frag(self, raw, is_q, mult):
        ss = cutlass.Float32(0.0)
        fl = []
        for e in range(16):
            lo = _bf2_lo_v(raw[e])
            hi = _bf2_hi_v(raw[e])
            fl.append(lo)
            fl.append(hi)
            ss = ss + lo * lo + hi * hi
        if self.l2norm:
            ss = ss + _shfl_xor(ss, 1)
            ss = ss + _shfl_xor(ss, 2)
            inv = _div_rn(mult, _sqrt_rn(ss + 1e-6))
            return [_bf2_pack(fl[2 * e] * inv, fl[2 * e + 1] * inv) for e in range(16)]
        return [
            cutlass.Int32(
                cutlass.select_(is_q, _bf2_pack(fl[2 * e] * mult, fl[2 * e + 1] * mult), raw[e])
            )
            for e in range(16)
        ]

    def _load_conv_w(self, cw_ptr, ch0, cpth: int):
        w_addr = cw_ptr + cutlass.Int64(ch0) * 8
        if cpth == 8:
            wv0 = _ldg4_nc(w_addr)
            wv1 = _ldg4_nc(w_addr + 16)
            wv2 = _ldg4_nc(w_addr + 32)
            wv3 = _ldg4_nc(w_addr + 48)
            return list(wv0) + list(wv1) + list(wv2) + list(wv3)
        if cpth == 4:
            wv0 = _ldg4_nc(w_addr)
            wv1 = _ldg4_nc(w_addr + 16)
            return list(wv0) + list(wv1)
        if cpth == 2:
            return list(_ldg4_nc(w_addr))
        return list(_ldg2_nc(w_addr))

    def _load_conv_cs(self, cs_ptr, slot64, cs_stride, ch0, cpth: int):
        cs_addr = cs_ptr + (slot64 * cs_stride + cutlass.Int64(ch0) * 3) * 2
        if cpth == 8:
            sv0 = _ldg4_plain(cs_addr)
            sv1 = _ldg4_plain(cs_addr + 16)
            sv2 = _ldg4_plain(cs_addr + 32)
            return list(sv0) + list(sv1) + list(sv2)
        if cpth == 4:
            sv0 = _ldg2_plain(cs_addr)
            sv1 = _ldg2_plain(cs_addr + 8)
            sv2 = _ldg2_plain(cs_addr + 16)
            return list(sv0) + list(sv1) + list(sv2)
        if cpth == 2:
            return [_ldg_u32(cs_addr), _ldg_u32(cs_addr + 4), _ldg_u32(cs_addr + 8)]
        return [_ldg_u16(cs_addr), _ldg_u16(cs_addr + 2), _ldg_u16(cs_addr + 4)]

    def _load_x_toks(self, x_ptr, n64, x_stride, ch0, cpth: int):
        xs = []
        for t in range(self.T):
            xa = x_ptr + ((n64 * self.T + cutlass.Int64(t)) * x_stride + cutlass.Int64(ch0)) * 2
            if cpth == 8:
                xs.append(_ldg4_plain(xa))
            elif cpth == 4:
                xs.append(_ldg2_plain(xa))
            elif cpth == 2:
                xs.append((_ldg_u32(xa),))
            else:
                xs.append((_ldg_u16(xa),))
        return xs

    def _store_xsave_toks(self, xs_ptr, xrow64, ch0, xs, cpth: int):
        C = self.C
        for t in range(self.T):
            xsa = xs_ptr + ((xrow64 * self.T + cutlass.Int64(t)) * C + cutlass.Int64(ch0)) * 2
            v = xs[t]
            if cpth == 8:
                _stg4(xsa, v[0], v[1], v[2], v[3])
            elif cpth == 4:
                _stg2(xsa, v[0], v[1])
            elif cpth == 2:
                _stg_u32(xsa, v[0])
            else:
                _stg_u16(xsa, v[0])

    def _conv_silu_to_smem(
        self, pw, tw, xs, s_base_row0, row_pitch_bytes: int, col_byte_off, cpth: int
    ):
        T = self.T
        mask16 = cutlass.Int32(0xFFFF)
        out_r = [[] for _ in range(T)]
        if cpth == 1:
            cc0, cc1, cc2 = pw[0], pw[1], pw[2]
            w01, w23 = tw[0], tw[1]
            for t in range(T):
                xv = xs[t][0]
                y = _conv4_silu_bf16(cc0, cc1, cc2, xv, w01, w23)
                out_r[t].append(y)
                cc0, cc1, cc2 = cc1, cc2, xv
        else:
            for j in range(cpth):
                h0 = 3 * j
                h1 = 3 * j + 1
                h2 = 3 * j + 2
                cc0 = (pw[h0 // 2] >> cutlass.Int32(16 * (h0 % 2))) & mask16
                cc1 = (pw[h1 // 2] >> cutlass.Int32(16 * (h1 % 2))) & mask16
                cc2 = (pw[h2 // 2] >> cutlass.Int32(16 * (h2 % 2))) & mask16
                w01 = tw[2 * j]
                w23 = tw[2 * j + 1]
                for t in range(T):
                    xv = (xs[t][j // 2] >> cutlass.Int32(16 * (j % 2))) & mask16
                    y = _conv4_silu_bf16(cc0, cc1, cc2, xv, w01, w23)
                    out_r[t].append(y)
                    cc0, cc1, cc2 = cc1, cc2, xv
        for t in range(T):
            dst = s_base_row0 + t * row_pitch_bytes + col_byte_off
            if cpth == 8:
                ow = [
                    out_r[t][2 * i] | (out_r[t][2 * i + 1] << cutlass.Int32(16)) for i in range(4)
                ]
                _sts_v4(dst, ow[0], ow[1], ow[2], ow[3])
            elif cpth == 4:
                ow0 = out_r[t][0] | (out_r[t][1] << cutlass.Int32(16))
                ow1 = out_r[t][2] | (out_r[t][3] << cutlass.Int32(16))
                _sts_v2(dst, ow0, ow1)
            elif cpth == 2:
                ow0 = out_r[t][0] | (out_r[t][1] << cutlass.Int32(16))
                _sts_i32(dst, ow0)
            else:
                _sts_u16(dst, out_r[t][0])

    def _g_f32(self, x):
        return x if self.g_f32 else _b16_f32(x)

    def _b_f32(self, x):
        return x if self.b_f32 else _b16_f32(x)

    @cute.kernel
    def kernel(
        self,
        sidx_ptr: cutlass.Int64,
        x_ptr: cutlass.Int64,
        x_stride: cutlass.Int64,
        cw_ptr: cutlass.Int64,
        cs_ptr: cutlass.Int64,
        cs_stride: cutlass.Int64,
        xr_ptr: cutlass.Int64,
        xs_ptr: cutlass.Int64,
        g_ptr: cutlass.Int64,
        g_st: cutlass.Int64,
        b_ptr: cutlass.Int64,
        b_st: cutlass.Int64,
        alog_ptr: cutlass.Int64,
        dtb_ptr: cutlass.Int64,
        h_ptr: cutlass.Int64,
        h_ss: cutlass.Int64,
        pnat_ptr: cutlass.Int64,
        buf_ptr: cutlass.Int64,
        ou_ptr: cutlass.Int64,
        ok_ptr: cutlass.Int64,
        og_ptr: cutlass.Int64,
        ridx_ptr: cutlass.Int64,
        u_ss: cutlass.Int64,
        k_ss: cutlass.Int64,
        g_ss: cutlass.Int64,
        pnat_ss: cutlass.Int64,
        buf_ss: cutlass.Int64,
        z_ptr: cutlass.Int64,
        z_st: cutlass.Int64,
        gw_ptr: cutlass.Int64,
        y_ptr: cutlass.Int64,
        pad_slot: cutlass.Int32,
        scale: cutlass.Float32,
        eps: cutlass.Float32,
    ):
        T: cutlass.Constexpr = self.T
        TP: cutlass.Constexpr = self.TP
        NT: cutlass.Constexpr = self.NT
        W: cutlass.Constexpr = self.W
        TPW: cutlass.Constexpr = self.tpw
        TPC: cutlass.Constexpr = self.tpc
        S: cutlass.Constexpr = self.S
        NTHR: cutlass.Constexpr = 32 * self.W
        RP: cutlass.Constexpr = self.RP
        H: cutlass.Constexpr = self.H
        HV: cutlass.Constexpr = self.HV
        V_CTA: cutlass.Constexpr = self.v_cta
        V_CHUNKS: cutlass.Constexpr = self.v_chunks
        PU_ACT: cutlass.Constexpr = self.pu_act
        CLUSTER: cutlass.Constexpr = self.cluster
        NSM: cutlass.Constexpr = self.nsm
        CPTH_QK: cutlass.Constexpr = self.cpth_qk
        CPTH_V: cutlass.Constexpr = self.cpth_v
        V_TID0: cutlass.Constexpr = self.v_tid0
        V_N_THR: cutlass.Constexpr = self.v_n_thr

        if const_expr(self.pdl and self.trigger_top):
            cute.arch.griddepcontrol_launch_dependents()

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        g = lane // 4
        c = lane % 4
        sp = bidx % S
        nh = bidx // S
        h = nh % H
        n = nh // H
        n64 = cutlass.Int64(n)
        zf = cutlass.Float32(0.0)
        zi = cutlass.Int32(0)

        smem = cutlass.utils.SmemAllocator()
        base_t = smem.allocate_tensor(
            cutlass.Int8, cute.make_layout((self.smem - 128,), stride=(1,)), byte_alignment=128
        )
        sbase = cutlass.Int32(base_t.iterator.toint())
        s_st = sbase + self.o_st + warp * (NSM * 4096)
        s_mb = sbase + self.o_mb + warp * (NSM * 8)
        s_u = sbase + self.o_u
        s_kh = sbase + self.o_kh
        s_kp = sbase + self.o_kp
        s_qk = sbase + self.o_qk
        s_v = sbase + self.o_v
        s_x = sbase + self.o_x + warp * (16 * RP)
        s_kk = sbase + self.o_kk
        s_cf = sbase + self.o_cf
        s_gh = sbase + self.o_gh
        s_dec = sbase + self.o_dec
        s_g = sbase + self.o_g
        s_eg = sbase + self.o_eg
        s_beta = sbase + self.o_beta
        s_a = sbase + self.o_a
        s_cq = sbase + self.o_cq
        s_egs = sbase + self.o_egs
        s_nz = sbase + self.o_nz
        s_ngw = sbase + self.o_ngw
        s_sq = sbase + self.o_sq

        if const_expr(NSM > 0):
            if lane == 0:
                for k_ in cutlass.range_constexpr(NSM):
                    _mbar_init(s_mb + k_ * 8, cutlass.Int32(1))
                _fence_mbar_init()

        hv_first = (sp * TPC) // 8
        hv0 = h * GRP + hv_first
        v_start = ((sp * TPC) % 8) * 16 if const_expr(TPC < 8) else zi
        gi = tidx - (32 * (W - 1) if W > 1 else 0)
        gpred = gi == 0
        gpred_i = cutlass.Int32(cutlass.select_(gpred, cutlass.Int32(1), zi))

        # ---- Cycle 0 (BEFORE slot returns, BEFORE griddepcontrol_wait): static weights + indices ----
        # 1. Indices
        slot = _ldg_i32(sidx_ptr + n64 * 4)
        xrow = _ldg_i32(xr_ptr + n64 * 4)
        rslot = slot
        if const_expr(self.rsep):
            rslot = _ldg_i32(ridx_ptr + n64 * 4)

        # 2. Static norm_weight into s_ngw via cp.async (Group 1)
        if tidx < V_CHUNKS:
            _cp16z(
                s_ngw + tidx * 16,
                gw_ptr + cutlass.Int64((v_start + tidx * 8) * 2),
                cutlass.Int32(16),
            )
        _cp_commit()

        # 3. Static A_log / dt_bias for this v-head
        alv = zf
        dtb = zf
        if const_expr(self.gating):
            alv = _ldg_f32p_nc(alog_ptr + cutlass.Int64(hv0) * 4, gpred_i)
            dtb = _ldg_f32p_nc(dtb_ptr + cutlass.Int64(hv0) * 4, gpred_i)

        # 4. Static conv_w for Q & K (all NTHR threads, 0 divergence)
        is_q_th = tidx < (NTHR // 2)
        qk_local_c = (tidx % (NTHR // 2)) * CPTH_QK
        qk_ch0 = cutlass.Int32(
            cutlass.select_(is_q_th, h * K + qk_local_c, H * K + h * K + qk_local_c)
        )
        qk_tw = self._load_conv_w(cw_ptr, qk_ch0, CPTH_QK)

        # 5. Static conv_w for V (warp-uniform subset disjoint from hk_warp)
        v_active = (tidx >= V_TID0) & (tidx < (V_TID0 + V_N_THR))
        v_local_c = (tidx - V_TID0) * CPTH_V
        v_ch0 = 2 * H * K + hv0 * V + v_start + v_local_c
        v_ch_safe = cutlass.Int32(cutlass.select_(v_active, v_ch0, zi))
        # Use uniform branch when warp-aligned (all W >= 2), else predicated safe index.
        v_tw0 = zi
        v_tw1 = zi
        v_tw2 = zi
        v_tw3 = zi
        if v_active:
            _vtw = self._load_conv_w(cw_ptr, v_ch_safe, CPTH_V)
            v_tw0 = _vtw[0]
            v_tw1 = _vtw[1]
            if const_expr(CPTH_V == 2):
                v_tw2 = _vtw[2]
                v_tw3 = _vtw[3]

        live_slot = (slot >= 0) & (slot != pad_slot)
        if live_slot:
            if const_expr(CLUSTER > 1):
                _cluster_arrive_relaxed()
            slot64 = cutlass.Int64(slot)
            rs64 = cutlass.Int64(rslot)
            xrow64 = cutlass.Int64(xrow)

            # ---- 1. Issue p / rb FIRST (critical path for history loads) ----
            p = _ldg_i32(pnat_ptr + rs64 * pnat_ss)
            rb = _ldg_i32(buf_ptr + rs64 * buf_ss)

            pol = _policy_evict_first() if const_expr(self.evict_first) else None
            u_sl = ou_ptr + rs64 * u_ss
            k_sl = ok_ptr + rs64 * k_ss
            g_sl = og_ptr + rs64 * g_ss
            n_u: cutlass.Constexpr = 16 * V_CHUNKS

            if const_expr(self.cs_first):
                # Put tiny Q/K conv_state (6B/thr) at HEAD of HBM request FIFO before 32KB ssm_states!
                qk_pw = self._load_conv_cs(cs_ptr, slot64, cs_stride, qk_ch0, CPTH_QK)

            if const_expr(self.cs_first and self.spec_hist):
                # Stream both history halves BEFORE 32KB ssm_states so s_kh/s_u arrive early at Barrier B.
                for hb in cutlass.range_constexpr(2):
                    u_h = u_sl + hb * (HIST * HV * V * 2)
                    k_h = k_sl + hb * (HIST * H * K * 2)
                    g_h = g_sl + hb * (HV * HIST * 4)
                    for it in cutlass.range_constexpr(-(-n_u // NTHR)):
                        e = tidx + it * NTHR
                        if e < n_u:
                            j = e // V_CHUNKS
                            qq = e % V_CHUNKS
                            src = u_h + cutlass.Int64(((j * HV + hv0) * V + v_start + qq * 8) * 2)
                            _cp16z(
                                s_u + hb * (16 * PU_ACT) + j * PU_ACT + qq * 16,
                                src,
                                cutlass.Int32(16),
                            )
                    for it in cutlass.range_constexpr(-(-256 // NTHR)):
                        e = tidx + it * NTHR
                        if e < 256:
                            j = e // 16
                            qq = e % 16
                            src = k_h + cutlass.Int64(((j * H + h) * K + qq * 8) * 2)
                            _cp16z(s_kh + hb * (16 * PK) + j * PK + qq * 16, src, cutlass.Int32(16))
                    if tidx < 4:
                        src = g_h + cutlass.Int64((hv0 * HIST + tidx * 4) * 4)
                        _cp16z(s_gh + hb * 64 + tidx * 16, src, cutlass.Int32(16))
                _cp_commit()

            # ---- 2. Issue ssm_states (TMA bulk copy or register-direct, evict_first) ----
            if const_expr(NSM > 0):
                if lane == 0:
                    for k_ in cutlass.range_constexpr(NSM):
                        if const_expr(self.evict_first):
                            _bulk_g2s_hint(
                                s_st + k_ * 4096,
                                self._tile_addr(
                                    h_ptr, slot64, h_ss, h, sp, warp, self.pf + k_, 0, 0
                                ),
                                cutlass.Int32(4096),
                                s_mb + k_ * 8,
                                pol,
                            )
                        else:
                            _bulk_g2s(
                                s_st + k_ * 4096,
                                self._tile_addr(
                                    h_ptr, slot64, h_ss, h, sp, warp, self.pf + k_, 0, 0
                                ),
                                cutlass.Int32(4096),
                                s_mb + k_ * 8,
                            )
            tiles = []
            for i in cutlass.range_constexpr(self.pf):
                tiles.append(
                    self._load_tile(self._tile_addr(h_ptr, slot64, h_ss, h, sp, warp, i, g, c), pol)
                )

            # ---- 3. Issue remaining conv_state loads (before griddepcontrol_wait!) ----
            if const_expr(not self.cs_first):
                qk_pw = self._load_conv_cs(cs_ptr, slot64, cs_stride, qk_ch0, CPTH_QK)
            v_pw0 = zi
            v_pw1 = zi
            v_pw2 = zi
            if v_active:
                _vpw = self._load_conv_cs(cs_ptr, slot64, cs_stride, v_ch_safe, CPTH_V)
                v_pw0 = _vpw[0]
                v_pw1 = _vpw[1]
                v_pw2 = _vpw[2]

            # ---- 4. Issue history loads (old_u, old_k, old_G) via cp.async (Group 2) ----
            if const_expr(self.spec_hist):
                if const_expr(not self.cs_first):
                    for hb in cutlass.range_constexpr(2):
                        u_h = u_sl + hb * (HIST * HV * V * 2)
                        k_h = k_sl + hb * (HIST * H * K * 2)
                        g_h = g_sl + hb * (HV * HIST * 4)
                        for it in cutlass.range_constexpr(-(-n_u // NTHR)):
                            e = tidx + it * NTHR
                            if e < n_u:
                                j = e // V_CHUNKS
                                qq = e % V_CHUNKS
                                src = u_h + cutlass.Int64(
                                    ((j * HV + hv0) * V + v_start + qq * 8) * 2
                                )
                                _cp16z(
                                    s_u + hb * (16 * PU_ACT) + j * PU_ACT + qq * 16,
                                    src,
                                    cutlass.Int32(16),
                                )
                        for it in cutlass.range_constexpr(-(-256 // NTHR)):
                            e = tidx + it * NTHR
                            if e < 256:
                                j = e // 16
                                qq = e % 16
                                src = k_h + cutlass.Int64(((j * H + h) * K + qq * 8) * 2)
                                _cp16z(
                                    s_kh + hb * (16 * PK) + j * PK + qq * 16, src, cutlass.Int32(16)
                                )
                        if tidx < 4:
                            src = g_h + cutlass.Int64((hv0 * HIST + tidx * 4) * 4)
                            _cp16z(s_gh + hb * 64 + tidx * 16, src, cutlass.Int32(16))
                    _cp_commit()
                if const_expr(not self.defer_prb):
                    wrap = (p + T) > HIST
                    wb = cutlass.Int32(cutlass.select_(wrap, 1 - rb, rb))
                    woff = cutlass.Int32(cutlass.select_(wrap, zi, p))
                    g_rd = g_sl + cutlass.Int64(rb) * (HV * HIST * 4)
                    u_wr = u_sl + cutlass.Int64(wb) * (HIST * HV * V * 2)
                    k_wr = k_sl + cutlass.Int64(wb) * (HIST * H * K * 2)
                    g_wr = g_sl + cutlass.Int64(wb) * (HV * HIST * 4)
                    s_u = s_u + rb * (16 * PU_ACT)
                    s_kh = s_kh + rb * (16 * PK)
                    s_gh = s_gh + rb * 64
                    gs = _ldg_f32p(
                        g_rd + cutlass.Int64(hv0 * HIST + p - 1) * 4,
                        cutlass.Int32(cutlass.select_(gpred & (p > 0), cutlass.Int32(1), zi)),
                    )
            else:
                wrap = (p + T) > HIST
                wb = cutlass.Int32(cutlass.select_(wrap, 1 - rb, rb))
                woff = cutlass.Int32(cutlass.select_(wrap, zi, p))
                g_rd = g_sl + cutlass.Int64(rb) * (HV * HIST * 4)
                u_rd = u_sl + cutlass.Int64(rb) * (HIST * HV * V * 2)
                k_rd = k_sl + cutlass.Int64(rb) * (HIST * H * K * 2)
                u_wr = u_sl + cutlass.Int64(wb) * (HIST * HV * V * 2)
                k_wr = k_sl + cutlass.Int64(wb) * (HIST * H * K * 2)
                g_wr = g_sl + cutlass.Int64(wb) * (HV * HIST * 4)
                for it in cutlass.range_constexpr(-(-n_u // NTHR)):
                    e = tidx + it * NTHR
                    if e < n_u:
                        j = e // V_CHUNKS
                        qq = e % V_CHUNKS
                        jc = cutlass.min(j, cutlass.max(p - 1, zi))
                        src = u_rd + cutlass.Int64(((jc * HV + hv0) * V + v_start + qq * 8) * 2)
                        _cp16z(
                            s_u + j * PU_ACT + qq * 16,
                            src,
                            cutlass.Int32(cutlass.select_(j < p, cutlass.Int32(16), zi)),
                        )
                for it in cutlass.range_constexpr(-(-256 // NTHR)):
                    e = tidx + it * NTHR
                    if e < 256:
                        j = e // 16
                        qq = e % 16
                        jc = cutlass.min(j, cutlass.max(p - 1, zi))
                        src = k_rd + cutlass.Int64(((jc * H + h) * K + qq * 8) * 2)
                        _cp16z(
                            s_kh + j * PK + qq * 16,
                            src,
                            cutlass.Int32(cutlass.select_(j < p, cutlass.Int32(16), zi)),
                        )
                if tidx < 4:
                    src = g_rd + cutlass.Int64((hv0 * HIST + tidx * 4) * 4)
                    _cp16z(s_gh + tidx * 16, src, cutlass.Int32(16))
                _cp_commit()
                gs = _ldg_f32p(
                    g_rd + cutlass.Int64(hv0 * HIST + p - 1) * 4,
                    cutlass.Int32(cutlass.select_(gpred & (p > 0), cutlass.Int32(1), zi)),
                )

            aexp = _exp(alv) if const_expr(self.gating) else zf

            # ---- PDL WAIT: wait for predecessor `in_proj` GEMM to finish writing `proj` ----
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
                if const_expr(not self.trigger_top):
                    cute.arch.griddepcontrol_launch_dependents()

            # ---- 5. Post-wait critical path ----
            n_z: cutlass.Constexpr = T * V_CHUNKS
            qk_s_base = s_qk + cutlass.Int32(cutlass.select_(is_q_th, cutlass.Int32(T * PK_QK), zi))
            v_x0 = zi
            v_x1 = zi
            v_x2 = zi
            v_x3 = zi
            v_x4 = zi
            v_x5 = zi
            v_x6 = zi
            v_x7 = zi

            if const_expr(self.defer_non_qk):
                # Ultra-lean Barrier A critical path: ONLY raw Q/K load -> 4 SiLUs -> s_qk -> sync!
                qk_xs = self._load_x_toks(x_ptr, n64, x_stride, qk_ch0, CPTH_QK)
                self._conv_silu_to_smem(
                    qk_pw, qk_tw, qk_xs, qk_s_base, PK_QK, qk_local_c * 2, CPTH_QK
                )
                if const_expr(W > 1):
                    cute.arch.sync_threads()
                else:
                    cute.arch.sync_warp()

                # Load bq immediately from s_qk
                bq = []
                for nt in cutlass.range_constexpr(NT):
                    rq = self._qk_raw_smem(nt, s_qk, g, c, scale)
                    bq.append(self._qk_frag(rq[0], rq[1], rq[2]))

                # Now issue non-Q/K loads & xsave stores overlapped with MMA/history!
                for itz in cutlass.range_constexpr(-(-n_z // NTHR)):
                    ez = tidx + itz * NTHR
                    if ez < n_z:
                        tz = ez // V_CHUNKS
                        qz = ez % V_CHUNKS
                        _cp16z(
                            s_nz + tz * (V_CTA * 2) + qz * 16,
                            z_ptr
                            + (
                                (n64 * T + cutlass.Int64(tz)) * z_st
                                + cutlass.Int64(hv0 * V + v_start + qz * 8)
                            )
                            * 2,
                            cutlass.Int32(16),
                        )
                _cp_commit()

                graws, braws = [], []
                for t in cutlass.range_constexpr(T):
                    if const_expr(self.g_f32):
                        graws.append(
                            _ldg_f32p(
                                g_ptr + (n64 * T + t) * g_st * 4 + cutlass.Int64(hv0) * 4, gpred_i
                            )
                        )
                    else:
                        graws.append(
                            _ldg_b16p(
                                g_ptr + (n64 * T + t) * g_st * 2 + cutlass.Int64(hv0) * 2, gpred_i
                            )
                        )
                    if const_expr(self.b_f32):
                        braws.append(
                            _ldg_f32p(
                                b_ptr + (n64 * T + t) * b_st * 4 + cutlass.Int64(hv0) * 4, gpred_i
                            )
                        )
                    else:
                        braws.append(
                            _ldg_b16p(
                                b_ptr + (n64 * T + t) * b_st * 2 + cutlass.Int64(hv0) * 2, gpred_i
                            )
                        )

                if sp == 0:
                    self._store_xsave_toks(xs_ptr, xrow64, qk_ch0, qk_xs, CPTH_QK)

                if v_active:
                    _vxs = self._load_x_toks(x_ptr, n64, x_stride, v_ch_safe, CPTH_V)
                    self._store_xsave_toks(xs_ptr, xrow64, v_ch_safe, _vxs, CPTH_V)
                    if const_expr(not self.v_in_step4):
                        _vtw_l = (
                            [v_tw0, v_tw1]
                            if const_expr(CPTH_V == 1)
                            else [v_tw0, v_tw1, v_tw2, v_tw3]
                        )
                        self._conv_silu_to_smem(
                            [v_pw0, v_pw1, v_pw2],
                            _vtw_l,
                            _vxs,
                            s_v,
                            V_CTA * 2,
                            v_local_c * 2,
                            CPTH_V,
                        )
                    else:
                        v_x0 = _vxs[0][0]
                        v_x1 = _vxs[1][0]
                        if const_expr(T >= 4):
                            v_x2 = _vxs[2][0]
                            v_x3 = _vxs[3][0]
                        if const_expr(T >= 6):
                            v_x4 = _vxs[4][0]
                            v_x5 = _vxs[5][0]
                        if const_expr(T >= 8):
                            v_x6 = _vxs[6][0]
                            v_x7 = _vxs[7][0]

                if const_expr(self.defer_prb):
                    # Consume p, rb ONLY NOW (hundreds of cycles after launch; zero pre-wait stall!)
                    wrap = (p + T) > HIST
                    wb = cutlass.Int32(cutlass.select_(wrap, 1 - rb, rb))
                    woff = cutlass.Int32(cutlass.select_(wrap, zi, p))
                    g_rd = g_sl + cutlass.Int64(rb) * (HV * HIST * 4)
                    u_wr = u_sl + cutlass.Int64(wb) * (HIST * HV * V * 2)
                    k_wr = k_sl + cutlass.Int64(wb) * (HIST * H * K * 2)
                    g_wr = g_sl + cutlass.Int64(wb) * (HV * HIST * 4)
                    s_u = s_u + rb * (16 * PU_ACT)
                    s_kh = s_kh + rb * (16 * PK)
                    s_gh = s_gh + rb * 64
                    gs = _ldg_f32p(
                        g_rd + cutlass.Int64(hv0 * HIST + p - 1) * 4,
                        cutlass.Int32(cutlass.select_(gpred & (p > 0), cutlass.Int32(1), zi)),
                    )
            else:
                for itz in cutlass.range_constexpr(-(-n_z // NTHR)):
                    ez = tidx + itz * NTHR
                    if ez < n_z:
                        tz = ez // V_CHUNKS
                        qz = ez % V_CHUNKS
                        _cp16z(
                            s_nz + tz * (V_CTA * 2) + qz * 16,
                            z_ptr
                            + (
                                (n64 * T + cutlass.Int64(tz)) * z_st
                                + cutlass.Int64(hv0 * V + v_start + qz * 8)
                            )
                            * 2,
                            cutlass.Int32(16),
                        )
                _cp_commit()

                graws, braws = [], []
                for t in cutlass.range_constexpr(T):
                    if const_expr(self.g_f32):
                        graws.append(
                            _ldg_f32p(
                                g_ptr + (n64 * T + t) * g_st * 4 + cutlass.Int64(hv0) * 4, gpred_i
                            )
                        )
                    else:
                        graws.append(
                            _ldg_b16p(
                                g_ptr + (n64 * T + t) * g_st * 2 + cutlass.Int64(hv0) * 2, gpred_i
                            )
                        )
                    if const_expr(self.b_f32):
                        braws.append(
                            _ldg_f32p(
                                b_ptr + (n64 * T + t) * b_st * 4 + cutlass.Int64(hv0) * 4, gpred_i
                            )
                        )
                    else:
                        braws.append(
                            _ldg_b16p(
                                b_ptr + (n64 * T + t) * b_st * 2 + cutlass.Int64(hv0) * 2, gpred_i
                            )
                        )

                qk_xs = self._load_x_toks(x_ptr, n64, x_stride, qk_ch0, CPTH_QK)

                if v_active:
                    _vxs = self._load_x_toks(x_ptr, n64, x_stride, v_ch_safe, CPTH_V)
                    self._store_xsave_toks(xs_ptr, xrow64, v_ch_safe, _vxs, CPTH_V)
                    if const_expr(not self.v_in_step4):
                        _vtw_l = (
                            [v_tw0, v_tw1]
                            if const_expr(CPTH_V == 1)
                            else [v_tw0, v_tw1, v_tw2, v_tw3]
                        )
                        self._conv_silu_to_smem(
                            [v_pw0, v_pw1, v_pw2],
                            _vtw_l,
                            _vxs,
                            s_v,
                            V_CTA * 2,
                            v_local_c * 2,
                            CPTH_V,
                        )
                    else:
                        v_x0 = _vxs[0][0]
                        v_x1 = _vxs[1][0]
                        if const_expr(T >= 4):
                            v_x2 = _vxs[2][0]
                            v_x3 = _vxs[3][0]
                        if const_expr(T >= 6):
                            v_x4 = _vxs[4][0]
                            v_x5 = _vxs[5][0]
                        if const_expr(T >= 8):
                            v_x6 = _vxs[6][0]
                            v_x7 = _vxs[7][0]

                if sp == 0:
                    self._store_xsave_toks(xs_ptr, xrow64, qk_ch0, qk_xs, CPTH_QK)

                self._conv_silu_to_smem(
                    qk_pw, qk_tw, qk_xs, qk_s_base, PK_QK, qk_local_c * 2, CPTH_QK
                )

                if const_expr(W > 1):
                    cute.arch.sync_threads()
                else:
                    cute.arch.sync_warp()

                bq = []
                for nt in cutlass.range_constexpr(NT):
                    rq = self._qk_raw_smem(nt, s_qk, g, c, scale)
                    bq.append(self._qk_frag(rq[0], rq[1], rq[2]))

            if sp == 0:
                if warp == 0:
                    if g < T:
                        kfr = bq[0]
                        dst = k_wr + cutlass.Int64((((woff + g) * H + h) * K + c * 8) * 2)
                        for jj in cutlass.range_constexpr(4):
                            _stg4(
                                dst + jj * 64,
                                kfr[4 * jj],
                                kfr[4 * jj + 1],
                                kfr[4 * jj + 2],
                                kfr[4 * jj + 3],
                            )

            if gpred:
                owns = hv_first * 8 >= sp * TPC
                gl = zf
                for t in cutlass.range_constexpr(T):
                    graw = self._g_f32(graws[t])
                    braw = self._b_f32(braws[t])
                    if const_expr(self.gating):
                        xv = graw + dtb
                        spl = cutlass.Float32(
                            cutlass.select_(xv <= 20.0, LN2 * _lg2(1.0 + _ex2(xv * LOG2E)), xv)
                        )
                        gt = -aexp * spl
                        beta_v = _div_approx(cutlass.Float32(1.0), 1.0 + _ex2(-braw * LOG2E))
                    else:
                        gt = graw
                        beta_v = braw
                    gl = gl + gt
                    gabs = gs + gl
                    _sts_f32(s_g + t * 4, gabs)
                    _sts_f32(s_eg + t * 4, _exp(gabs))
                    _sts_f32(s_beta + t * 4, beta_v)
                    if owns:
                        _stg_f32(
                            g_wr + cutlass.Int64((hv0 * HIST + woff + t) * 4),
                            cutlass.Float32(cutlass.select_(wrap, gl, gabs)),
                        )
                _sts_f32(s_egs, _exp(gs))

            if warp == 0:
                d = [zf, zf, zf, zf]
                for jj in cutlass.range_constexpr(4):
                    for s in cutlass.range_constexpr(2):
                        b0 = bq[0][4 * jj + 2 * s]
                        b1 = bq[0][4 * jj + 2 * s + 1]
                        if const_expr(NT == 1):
                            a = (b0, zi, b1, zi)
                        else:
                            a = (b0, bq[1][4 * jj + 2 * s], b1, bq[1][4 * jj + 2 * s + 1])
                        d = _mma(a, (b0, b1), d)
                _sts2_f32(s_kk + (g * 8 + 2 * c) * 4, d[0], d[1])
                _sts2_f32(s_kk + ((g + 8) * 8 + 2 * c) * 4, d[2], d[3])

            early = []
            bw_e0 = zf
            bw_e1 = zf
            bw_e2 = zf
            bw_e3 = zf
            if const_expr(self.balance_warps):
                # Warp 0 just ran k_wr+s_kk and Warp W-1 just ran gating; defer their h0@bq into Step 4
                # (hidden underneath Warp 1's s_kh@bq) so every warp hits Barrier B at <= 8 MMAs!
                if (warp != 0) & (warp != (W - 1)):
                    _ed = self._tile_dots(tiles[0], bq, zf)[0]
                    bw_e0, bw_e1, bw_e2, bw_e3 = _ed[0], _ed[1], _ed[2], _ed[3]
            elif const_expr(self.use_early):
                for i in cutlass.range_constexpr(TPW):
                    if const_expr(i < self.pf or NSM == 0):
                        early.append(self._tile_dots(tiles[i], bq, zf))
                    else:
                        early.append(
                            self._tile_dots(self._smem_tile(s_st, s_mb, i, g, c, zi), bq, zf)
                        )

            # Barrier B: wait for history (Groups 1 & 2) while letting z (Group 3) keep streaming!
            if const_expr(self.split_cp_wait):
                _cp_wait_group_1()
            else:
                _cp_wait_all()
            if const_expr(W > 1):
                cute.arch.sync_threads()
            else:
                cute.arch.sync_warp()

            # ---- 7. Step 4: history-key dots (Warp 1), V conv1d (Warps 2..5), deferred h0@bq (Warps 0, W-1) ----
            hk_warp: cutlass.Constexpr = 1 if W > 1 else 0
            if warp == hk_warp:
                dh = [[zf, zf, zf, zf] for _ in range(NT)]
                if const_expr(self.prefetch_skh):
                    gh_g = _lds_f32(s_gh + g * 4)
                    gh_h = _lds_f32(s_gh + (g + 8) * 4)
                    rgs = [_lds4_i32(s_kh + g * PK + jj * 64 + c * 16) for jj in range(4)]
                    rhs = [_lds4_i32(s_kh + (g + 8) * PK + jj * 64 + c * 16) for jj in range(4)]
                    # Pre-issue SFU _exp(gtt - gh) to overlap SFU pipe with the 8 Tensor Core MMAs!
                    eg_cf = []
                    eh_cf = []
                    for nt in cutlass.range_constexpr(NT):
                        eg_row, eh_row = [], []
                        for e in cutlass.range_constexpr(2):
                            tt = (2 * c + e) % 4 if const_expr(TP == 4) else (2 * c + e)
                            gtt = _lds_f32(s_g + tt * 4)
                            eg_row.append(_exp(gtt - gh_g))
                            eh_row.append(_exp(gtt - gh_h))
                        eg_cf.append(eg_row)
                        eh_cf.append(eh_row)
                    for jj in cutlass.range_constexpr(4):
                        rg, rh = rgs[jj], rhs[jj]
                        for s in cutlass.range_constexpr(2):
                            a = (rg[2 * s], rh[2 * s], rg[2 * s + 1], rh[2 * s + 1])
                            for nt in cutlass.range_constexpr(NT):
                                dh[nt] = _mma(
                                    a, (bq[nt][4 * jj + 2 * s], bq[nt][4 * jj + 2 * s + 1]), dh[nt]
                                )
                    for nt in cutlass.range_constexpr(NT):
                        for e in cutlass.range_constexpr(2):
                            col = nt * 8 + 2 * c + e
                            tt = (2 * c + e) % 4 if const_expr(TP == 4) else (2 * c + e)
                            tv = tt < T
                            vg = cutlass.Float32(
                                cutlass.select_((g < p) & tv, dh[nt][e] * eg_cf[nt][e], zf)
                            )
                            vh = cutlass.Float32(
                                cutlass.select_(
                                    ((g + 8) < p) & tv, dh[nt][2 + e] * eh_cf[nt][e], zf
                                )
                            )
                            _sts_bf16(s_cf + (col * 16 + g) * 2, vg)
                            _sts_bf16(s_cf + (col * 16 + g + 8) * 2, vh)
                else:
                    for jj in cutlass.range_constexpr(4):
                        rg = _lds4_i32(s_kh + g * PK + jj * 64 + c * 16)
                        rh = _lds4_i32(s_kh + (g + 8) * PK + jj * 64 + c * 16)
                        for s in cutlass.range_constexpr(2):
                            a = (rg[2 * s], rh[2 * s], rg[2 * s + 1], rh[2 * s + 1])
                            for nt in cutlass.range_constexpr(NT):
                                dh[nt] = _mma(
                                    a, (bq[nt][4 * jj + 2 * s], bq[nt][4 * jj + 2 * s + 1]), dh[nt]
                                )
                    gh_g = _lds_f32(s_gh + g * 4)
                    gh_h = _lds_f32(s_gh + (g + 8) * 4)
                    for nt in cutlass.range_constexpr(NT):
                        for e in cutlass.range_constexpr(2):
                            col = nt * 8 + 2 * c + e
                            tt = (2 * c + e) % 4 if const_expr(TP == 4) else (2 * c + e)
                            tv = tt < T
                            gtt = _lds_f32(s_g + tt * 4)
                            vg = cutlass.Float32(
                                cutlass.select_((g < p) & tv, dh[nt][e] * _exp(gtt - gh_g), zf)
                            )
                            vh = cutlass.Float32(
                                cutlass.select_(
                                    ((g + 8) < p) & tv, dh[nt][2 + e] * _exp(gtt - gh_h), zf
                                )
                            )
                            _sts_bf16(s_cf + (col * 16 + g) * 2, vg)
                            _sts_bf16(s_cf + (col * 16 + g + 8) * 2, vh)

            if const_expr(self.balance_warps):
                # Warps 0 and W-1 run their 8-MMA h0@bq hidden inside Warp 1's s_kh@bq shadow!
                if (warp == 0) | (warp == (W - 1)):
                    _ed = self._tile_dots(tiles[0], bq, zf)[0]
                    bw_e0, bw_e1, bw_e2, bw_e3 = _ed[0], _ed[1], _ed[2], _ed[3]

            # Hidden V conv1d + SiLU -> s_v on warps disjoint from hk_warp!
            if const_expr(self.v_in_step4):
                if v_active:
                    _vxs_l = [(v_x0,), (v_x1,)]
                    if const_expr(T >= 4):
                        _vxs_l.extend([(v_x2,), (v_x3,)])
                    if const_expr(T >= 6):
                        _vxs_l.extend([(v_x4,), (v_x5,)])
                    if const_expr(T >= 8):
                        _vxs_l.extend([(v_x6,), (v_x7,)])
                    _vtw_l = (
                        [v_tw0, v_tw1] if const_expr(CPTH_V == 1) else [v_tw0, v_tw1, v_tw2, v_tw3]
                    )
                    self._conv_silu_to_smem(
                        [v_pw0, v_pw1, v_pw2],
                        _vtw_l,
                        _vxs_l,
                        s_v,
                        V_CTA * 2,
                        v_local_c * 2,
                        CPTH_V,
                    )

            if const_expr(self.commit):
                if wrap:
                    for it in cutlass.range_constexpr(-(-256 // NTHR)):
                        e = tidx + it * NTHR
                        if e < 256:
                            j = e // 16
                            jj = (e // 4) % 4
                            aa = e % 4
                            w4 = _lds4_i32(s_kh + j * PK + jj * 64 + aa * 16)
                            for s4 in cutlass.range_constexpr(4):
                                wv = w4[s4]
                                if const_expr(self.spec_hist):
                                    wv = cutlass.Int32(cutlass.select_(j < p, wv, zi))
                                _sts_i32(s_kp + j * PU + (16 * jj + 4 * s4 + aa) * 4, wv)

            n_ts: cutlass.Constexpr = T * T
            if const_expr(self.balance_warps and W == 8 and T <= 4):
                # Put s_a/s_cq (lanes 0..n_ts-1) and s_dec (lanes 16..31) on dedicated idle Warp 6!
                if warp == 6:
                    if lane < n_ts:
                        t = lane // T
                        s = lane % T
                        gt = _lds_f32(s_g + t * 4)
                        gsv = _lds_f32(s_g + s * 4)
                        bt = _lds_f32(s_beta + t * 4)
                        dec = _exp(gt - gsv)
                        kk = _lds_f32(s_kk + (t * 8 + s) * 4)
                        qk = _lds_f32(s_kk + ((TP + t) * 8 + s) * 4)
                        av = cutlass.Float32(cutlass.select_(s < t, bt * kk * dec, zf))
                        cv = cutlass.Float32(cutlass.select_(s <= t, qk * dec, zf))
                        _sts_f32(s_a + (t * 8 + s) * 4, av)
                        _sts_f32(s_cq + (t * 8 + s) * 4, cv)
                    if const_expr(self.commit):
                        if lane >= 16:
                            j = lane - 16
                            gsv = zf
                            if p > 0:
                                gsv = _lds_f32(s_gh + (p - 1) * 4)
                            ghj = _lds_f32(s_gh + j * 4)
                            _sts_f32(
                                s_dec + j * 4,
                                cutlass.Float32(cutlass.select_(j < p, _exp(gsv - ghj), zf)),
                            )
            else:
                for it in cutlass.range_constexpr(-(-n_ts // NTHR)):
                    e = tidx + it * NTHR
                    if e < n_ts:
                        t = e // T
                        s = e % T
                        gt = _lds_f32(s_g + t * 4)
                        gsv = _lds_f32(s_g + s * 4)
                        bt = _lds_f32(s_beta + t * 4)
                        dec = _exp(gt - gsv)
                        kk = _lds_f32(s_kk + (t * 8 + s) * 4)
                        qk = _lds_f32(s_kk + ((TP + t) * 8 + s) * 4)
                        av = cutlass.Float32(cutlass.select_(s < t, bt * kk * dec, zf))
                        cv = cutlass.Float32(cutlass.select_(s <= t, qk * dec, zf))
                        _sts_f32(s_a + (t * 8 + s) * 4, av)
                        _sts_f32(s_cq + (t * 8 + s) * 4, cv)

                if const_expr(self.commit):
                    if tidx < 16:
                        j = tidx
                        gsv = zf
                        if p > 0:
                            gsv = _lds_f32(s_gh + (p - 1) * 4)
                        ghj = _lds_f32(s_gh + j * 4)
                        _sts_f32(
                            s_dec + j * 4,
                            cutlass.Float32(cutlass.select_(j < p, _exp(gsv - ghj), zf)),
                        )

            # Barrier C: s_cf, s_v, s_a, s_cq, s_dec, s_kp all visible
            if const_expr(W > 1):
                cute.arch.sync_threads()
            else:
                cute.arch.sync_warp()

            # ---- 8. Step 5: the warp's m-tiles (exact `_Replay` arithmetic) ----
            jrow = (lane % 8) + 8 * (lane // 16)
            v8 = 8 * ((lane // 8) % 2)
            r = lane % 16
            hf = lane // 16
            mask01 = cutlass.Int32(
                cutlass.select_(2 * c < p, cutlass.Int32(0xFFFF), zi)
            ) | cutlass.Int32(cutlass.select_(2 * c + 1 < p, cutlass.Int32(-65536), zi))
            mask89 = cutlass.Int32(
                cutlass.select_(2 * c + 8 < p, cutlass.Int32(0xFFFF), zi)
            ) | cutlass.Int32(cutlass.select_(2 * c + 9 < p, cutlass.Int32(-65536), zi))
            nxb = []
            for i in cutlass.range_constexpr(TPW):
                if const_expr(i < self.pf or NSM == 0):
                    cur = tiles[i]
                elif const_expr(self.use_early):
                    cur = None
                else:
                    cur = self._smem_tile(s_st, s_mb, i, g, c, zi)
                mt = sp * TPC + warp + W * i
                v0 = (mt % 8) * 16

                if const_expr(self.balance_warps):
                    acc = [[bw_e0, bw_e1, bw_e2, bw_e3]]
                elif const_expr(self.use_early):
                    acc = early[i]
                else:
                    acc = self._tile_dots(cur, bq, zf)

                au = _ldsm4t(s_u + jrow * PU_ACT + (v0 - v_start + v8) * 2)
                if const_expr(self.spec_hist):
                    au = [cutlass.Int32(au[q4] & (mask01 if q4 < 2 else mask89)) for q4 in range(4)]
                hacc = []
                for nt in cutlass.range_constexpr(NT):
                    cfa = s_cf + ((nt * 8 + g) * 16 + 2 * c) * 2
                    bc = (_lds_i32(cfa), _lds_i32(cfa + 16))
                    hacc.append(_mma(au, bc, [zf, zf, zf, zf]))

                for nt in cutlass.range_constexpr(NT):
                    col0 = nt * 8 + 2 * c
                    t0 = (2 * c) % 4 if const_expr(TP == 4) else (2 * c)
                    eg0 = _lds_f32(s_eg + t0 * 4)
                    eg1 = _lds_f32(s_eg + (t0 + 1) * 4)
                    _sts2_f32(
                        s_x + g * RP + col0 * 4,
                        eg0 * acc[nt][0] + hacc[nt][0],
                        eg1 * acc[nt][1] + hacc[nt][1],
                    )
                    _sts2_f32(
                        s_x + (g + 8) * RP + col0 * 4,
                        eg0 * acc[nt][2] + hacc[nt][2],
                        eg1 * acc[nt][3] + hacc[nt][3],
                    )
                cute.arch.sync_warp()

                xs_r = []
                ys_r = []
                for q4 in cutlass.range_constexpr(TP // 4):
                    xs_r.extend(_lds4_f32(s_x + r * RP + q4 * 16))
                    ys_r.extend(_lds4_f32(s_x + r * RP + (TP + 4 * q4) * 4))
                us = []
                for t in cutlass.range_constexpr(T):
                    vt = _lds_bf16(s_v + (t * V_CTA + (v0 - v_start) + r) * 2)
                    bt = _lds_f32(s_beta + t * 4)
                    u = bt * (vt - xs_r[t])
                    for s in cutlass.range_constexpr(t):
                        u = u - _lds_f32(s_a + (t * 8 + s) * 4) * us[s]
                    us.append(u)

                xb = []
                for t in cutlass.range_constexpr(T):
                    o = ys_r[t]
                    for s in cutlass.range_constexpr(t + 1):
                        o = o + _lds_f32(s_cq + (t * 8 + s) * 4) * us[s]
                    xb.append(_n_round_bf16(o))
                nxb.append(xb)

                if hf != 0:
                    for t in cutlass.range_constexpr(T):
                        _stg_bf16(
                            u_wr + cutlass.Int64((((woff + t) * HV + hv0) * V + v0 + r) * 2), us[t]
                        )

                if const_expr(CLUSTER == 1):
                    gidx = (mt % 8) * 4 + (r // 4)
                    for t in cutlass.range_constexpr(T):
                        sq0 = _n_mul(xb[t], xb[t])
                        sq2 = _n_add(sq0, _shfl_xor(sq0, 2))
                        sq4 = _n_add(sq2, _shfl_xor(sq2, 1))
                        if (hf == 0) & ((r % 4) == 0):
                            _sts_f32(s_sq + (t * 32 + gidx) * 4, sq4)
                else:
                    if const_expr(i == 0):
                        _cluster_wait()
                    gidx = (mt % 8) * 4 + (r // 4)
                    dst_rank = hf * 4 + (r % 4)
                    for t in cutlass.range_constexpr(T):
                        sq0 = _n_mul(xb[t], xb[t])
                        sq2 = _n_add(sq0, _shfl_xor(sq0, 2))
                        sq4 = _n_add(sq2, _shfl_xor(sq2, 1))
                        if dst_rank < CLUSTER:
                            _st_dsmem_f32(_mapa(s_sq + (t * 32 + gidx) * 4, dst_rank), sq4)
                    if const_expr(i == TPW - 1):
                        _cluster_arrive_release()

                cute.arch.sync_warp()

                # In-kernel checkpoint commit on wrap
                if const_expr(self.commit):
                    if wrap:
                        dc = [_lds_f32(s_dec + (2 * c + jx) * 4) for jx in [0, 1, 8, 9]]
                        egs = _lds_f32(s_egs)
                        a_hi = []
                        a_lo = []
                        for q4 in cutlass.range_constexpr(4):
                            dl = dc[0] if q4 < 2 else dc[2]
                            dhh = dc[1] if q4 < 2 else dc[3]
                            x0 = _bf2_lo(au[q4]) * dl
                            x1 = _bf2_hi(au[q4]) * dhh
                            hw = _bf2_pack(x0, x1)
                            a_hi.append(hw)
                            a_lo.append(_bf2_pack(x0 - _bf2_lo(hw), x1 - _bf2_hi(hw)))
                        if const_expr(cur is None):
                            curc = self._smem_tile(s_st, s_mb, i, g, c, zi)
                        else:
                            curc = cur
                        taddr = self._tile_addr(h_ptr, slot64, h_ss, h, sp, warp, i, g, c)
                        kp_row = (
                            s_kp + ((lane % 8) + 8 * ((lane // 8) % 2)) * PU + 16 * (lane // 16)
                        )
                        for jj in cutlass.range_constexpr(4):
                            bb0 = _ldsm4t(kp_row + (4 * jj) * 16)
                            bb1 = _ldsm4t(kp_row + (4 * jj + 2) * 16)
                            ng = []
                            nh8 = []
                            for s4 in cutlass.range_constexpr(4):
                                bsrc = bb0 if s4 < 2 else bb1
                                bf = (bsrc[2 * (s4 % 2)], bsrc[2 * (s4 % 2) + 1])
                                dcm = _mma(a_hi, bf, [zf, zf, zf, zf])
                                if const_expr(self.lo_split):
                                    dcm = _mma(a_lo, bf, dcm)
                                wg = curc[8 * jj + s4]
                                wh = curc[8 * jj + 4 + s4]
                                ng.append(
                                    _bf2_pack(
                                        egs * _bf2_lo(wg) + dcm[0], egs * _bf2_hi(wg) + dcm[1]
                                    )
                                )
                                nh8.append(
                                    _bf2_pack(
                                        egs * _bf2_lo(wh) + dcm[2], egs * _bf2_hi(wh) + dcm[3]
                                    )
                                )
                            if const_expr(self.commit_cs):
                                _stg4_cs(taddr + jj * 64, ng[0], ng[1], ng[2], ng[3])
                                _stg4_cs(taddr + (2048 + jj * 64), nh8[0], nh8[1], nh8[2], nh8[3])
                            else:
                                _stg4(taddr + jj * 64, ng[0], ng[1], ng[2], ng[3])
                                _stg4(taddr + (2048 + jj * 64), nh8[0], nh8[1], nh8[2], nh8[3])

            # ---- 9. Step 6: exact gated RMSNorm -> store final y ----
            if const_expr(self.split_cp_wait):
                _cp_wait_group_0()
            if const_expr(CLUSTER > 1):
                _cluster_wait_acquire()
                if const_expr(self.split_cp_wait):
                    cute.arch.sync_threads()
            else:
                cute.arch.sync_threads()

            one = cutlass.Float32(1.0)
            sq_tots = []
            for t_n in cutlass.range_constexpr(T):
                sq = _lds_f32(s_sq + (t_n * 32 + lane) * 4)
                sq = _n_add(sq, _shfl_xor(sq, 16))
                sq = _n_add(sq, _shfl_xor(sq, 8))
                sq = _n_add(sq, _shfl_xor(sq, 4))
                sq = _n_add(sq, _shfl_xor(sq, 2))
                sq = _n_add(sq, _shfl_xor(sq, 1))
                sq_tots.append(sq)
            sq_sel = sq_tots[0]
            for t_n in cutlass.range_constexpr(1, T):
                sq_sel = cutlass.Float32(cutlass.select_((lane % T) == t_n, sq_tots[t_n], sq_sel))
            var_sel = _n_div(sq_sel, cutlass.Float32(V))
            rstd_sel = _n_div(one, _n_sqrt(_n_add(var_sel, eps)))
            rstd_half = []
            for tt in cutlass.range_constexpr(T // 2):
                td = tt + (T // 2) * hf
                rstd_half.append(_shfl_idx_f32(rstd_sel, td))

            nl2e = cutlass.Float32(-LOG2E)
            kx, krs, kad, kz, kw = [], [], [], [], []
            for i2 in cutlass.range_constexpr(TPW):
                mt2 = sp * TPC + warp + W * i2
                v02 = (mt2 % 8) * 16
                gw2 = _lds_bf16(s_ngw + (v02 - v_start + r) * 2)
                for tt in cutlass.range_constexpr(T // 2):
                    td = tt + (T // 2) * hf
                    kx.append(
                        cutlass.Float32(cutlass.select_(hf == 0, nxb[i2][tt], nxb[i2][tt + T // 2]))
                    )
                    krs.append(rstd_half[tt])
                    kad.append(
                        y_ptr + (((n64 * T + cutlass.Int64(td)) * HV + hv0) * V + v02 + r) * 2
                    )
                    kz.append(_lds_bf16(s_nz + (td * V_CTA + (v02 - v_start) + r) * 2))
                    kw.append(gw2)
            ky = [_np_mul(x_, r_) for x_, r_ in zip(kx, krs)]
            ky = [_np_mul(y_, w_) for y_, w_ in zip(ky, kw)]
            kg = [_np_mul(z_, nl2e) for z_ in kz]
            kg = [_np_ex2(g_) for g_ in kg]
            kg = [_np_add(g_, one) for g_ in kg]
            kg = [_np_div(one, g_) for g_ in kg]
            ky = [_np_mul(y_, g_) for y_, g_ in zip(ky, kg)]
            ky = [_np_round_bf16(y_) for y_ in ky]
            for k_ in cutlass.range_constexpr(TPW * (T // 2)):
                _stg_bf16(kad[k_], ky[k_])
        else:
            _cp_wait_group_0()
            if const_expr(self.pdl):
                cute.arch.griddepcontrol_wait()
                if const_expr(not self.trigger_top):
                    cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------------------
# Host dispatch & precompile
# ---------------------------------------------------------------------------------------

_COMPILED: dict = {}


def default_config(n: int, t: int, h: int, commit: bool = True) -> dict:
    """Default tuned launch configuration for single-launch fused GDN conv+replay+norm.

    Tuned on GB300 (SM103) across TEP8 (2k/6v) & TEP4 (4k/12v), n=1..4, cold-L2 & hot-proj
    36-layer chained PDL=1 ABBA:
    - Whole v-head per 8-warp CTA (`tpc=8, warps=8, pf=1, minb=1, early_acc=True`, cluster=1)
    - Speculative history (`spec_hist=True`) + conv_state first (`cs_first=True`) before 32KB state
    - Lean Barrier A (`defer_non_qk=True, defer_prb=False`): only Q/K load+conv precedes Barrier A
    - Hidden V conv (`v_in_step4=True`) on idle Warps 2..5 + SFU/MMA overlap (`prefetch_skh=True`)
    - Split cp.async wait (`split_cp_wait=True`): Step 4 never stalls on gate input `z`.
    """
    del n, t, h, commit
    return dict(
        tpc=8,
        warps=8,
        pf=1,
        minb=1,
        early_acc=True,
        spec_hist=True,
        v_in_step4=True,
        trigger_top=False,
        split_cp_wait=True,
        defer_non_qk=True,
        defer_prb=False,
        cs_first=True,
        ld_256b=False,
        commit_cs=False,
        prefetch_skh=True,
        balance_warps=False,
    )


def _kernel_kw(
    n: int,
    t: int,
    h: int,
    hv: int,
    *,
    commit: bool,
    pdl: bool,
    l2norm: bool,
    gating: bool,
    g_f32: bool,
    b_f32: bool,
    rsep: bool,
    config: Optional[dict] = None,
) -> dict:
    cfg = dict(default_config(n, t, h, commit))
    if config:
        cfg.update(config)
    return dict(
        T=t,
        h=h,
        hv=hv,
        commit=commit,
        pdl=pdl,
        l2norm=l2norm,
        gating=gating,
        g_f32=g_f32,
        b_f32=b_f32,
        rsep=rsep,
        **cfg,
    )


def _compile(key, kern, device=None):
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    cache_key = (dev_idx,) + key
    fn = _COMPILED.get(cache_key)
    if fn is None:
        with torch.cuda.device(dev):
            dummy = torch.zeros(4, dtype=torch.int32, device=dev)
            i64 = cutlass.Int64(0)
            fn = cute.compile(
                kern,
                from_dlpack(dummy, assumed_align=4).mark_layout_dynamic(leading_dim=0),
                *([i64] * 30),
                cutlass.Int32(1),
                cutlass.Int32(-1),
                cutlass.Float32(1.0),
                cutlass.Float32(1.0),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--opt-level 2 --enable-tvm-ffi",
            )
        _COMPILED[cache_key] = fn
    return fn


def precompile(
    t: int,
    h: int,
    hv: int,
    max_requests: int = 12,
    *,
    pdl: bool = True,
    separate_replay_slots: bool = True,
    commit: bool = True,
    configs: Optional[dict] = None,
    device=None,
) -> int:
    """Compile fused kernels for `1..max_requests` at bind time so graph capture incurs no JIT."""
    pdl_eff = bool(pdl) and bool(get_env_enable_pdl())
    keys = set()
    configs = configs or {}
    for n in range(1, max_requests + 1):
        kw = _kernel_kw(
            n,
            t,
            h,
            hv,
            commit=commit,
            pdl=pdl_eff,
            l2norm=True,
            gating=True,
            g_f32=False,
            b_f32=False,
            rsep=separate_replay_slots,
            config=configs.get(n),
        )
        key = tuple(sorted(kw.items()))
        if key not in keys:
            keys.add(key)
            _compile(key, _FusedConvReplayNorm(**kw), device=device)
    return len(keys)


def gdn_conv_replay_norm_fused(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    xrows: torch.Tensor,
    xsave: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    state_indices: torch.Tensor,
    old_u: torch.Tensor,
    old_k: torch.Tensor,
    old_G: torch.Tensor,
    cache_buf_idx: torch.Tensor,
    prev_num_accepted_tokens: torch.Tensor,
    history_size: int = HIST,
    *,
    num_k_heads: Optional[int] = None,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = True,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    launch_with_pdl: bool = True,
    replay_indices: Optional[torch.Tensor] = None,
    pad_slot_id: int = -1,
    in_kernel_commit: bool = True,
    output: Optional[torch.Tensor] = None,
    config: Optional[dict] = None,
) -> torch.Tensor:
    """Single-launch fused GDN conv1d + SiLU + xsave + cached-replay + gated RMSNorm.

    Bitwise-identical drop-in replacement for `conv_lean` + `cached_replay_norm_update`:
    - Writes raw `x` into `xsave[xrows[b], t, :]` (so post-step `promote_x` is unchanged).
    - Leaves `conv_state` untouched until `promote_x` runs after sampling.
    - Updates `old_u`, `old_k`, `old_G`, and (on wrap when `in_kernel_commit=True`) `ssm_states`.
    - Returns gated-RMSNorm output `[N, T, HV, V]` bf16.
    """
    N, T, HV = g.shape
    H = HV // GRP if num_k_heads is None else int(num_k_heads)
    C = 2 * H * K + HV * V
    assert (H, HV) in GEOMETRIES and history_size == HIST
    assert 2 <= T <= 8 and T % 2 == 0
    assert x.dtype == torch.bfloat16 and x.shape == (N * T, C) and x.stride(1) == 1
    assert (
        conv_weight.dtype == torch.bfloat16
        and tuple(conv_weight.shape) == (C, 4)
        and conv_weight.is_contiguous()
    )
    assert conv_state.dtype == torch.bfloat16 and tuple(conv_state.shape[1:]) == (C, 3)
    assert conv_state.stride()[1:] == (3, 1)
    assert (
        xsave.dtype == torch.bfloat16 and xsave.is_contiguous() and tuple(xsave.shape[1:]) == (T, C)
    )
    assert z.dtype == torch.bfloat16 and tuple(z.shape) == (N * T, HV, V)
    assert z.stride(2) == 1 and z.stride(1) == V
    assert (
        z.data_ptr() % 16 == 0 and (z.stride(0) * 2) % 16 == 0 and norm_weight.data_ptr() % 16 == 0
    )
    assert (
        norm_weight.dtype == torch.bfloat16
        and norm_weight.numel() == V
        and norm_weight.is_contiguous()
    )
    assert ssm_states.dtype == torch.bfloat16 and ssm_states.stride()[1:] == (V * K, K, 1)
    assert (
        old_u.dtype == torch.bfloat16
        and old_k.dtype == torch.bfloat16
        and old_G.dtype == torch.float32
    )
    for _name, _t, _rows in (
        ("old_u", old_u, (2, HIST, HV, V)),
        ("old_k", old_k, (2, HIST, H, K)),
        ("old_G", old_G, (2, HV, HIST)),
    ):
        assert tuple(_t.shape[1:]) == _rows and (_t.shape[0] == 0 or _t[0].is_contiguous()), (
            f"{_name} is {tuple(_t.shape)} with strides {_t.stride()}; expected packed "
            f"[slots, {', '.join(map(str, _rows))}] rows"
        )
        assert _t.data_ptr() % 16 == 0 and (_t.stride(0) * _t.element_size()) % 16 == 0, (
            f"{_name}: base and slot stride must be 16-byte aligned"
        )
    assert g.stride(2) == 1 and beta.stride(2) == 1
    assert g.stride(0) == T * g.stride(1) and beta.stride(0) == T * beta.stride(1)
    assert g.dtype in (torch.bfloat16, torch.float32) and beta.dtype in (
        torch.bfloat16,
        torch.float32,
    )
    assert prev_num_accepted_tokens.dim() == 1 and prev_num_accepted_tokens.dtype == torch.int32
    assert cache_buf_idx.dim() == 1 and cache_buf_idx.dtype == torch.int32

    if output is None:
        output = torch.empty((N, T, HV, V), dtype=torch.bfloat16, device=x.device)
    assert (
        output.is_contiguous()
        and output.dtype == torch.bfloat16
        and tuple(output.shape) == (N, T, HV, V)
    )
    if N == 0:
        return output

    if scale is None:
        scale = K**-0.5
    gating = A_log is not None
    if gating:
        assert dt_bias is not None
        A_log = A_log.float().contiguous()
        dt_bias = dt_bias.float().contiguous()
        ap, dp = A_log.data_ptr(), dt_bias.data_ptr()
    else:
        ap = dp = 0

    sidx = state_indices if state_indices.dtype == torch.int32 else state_indices.to(torch.int32)
    xr = xrows if xrows.dtype == torch.int32 else xrows.to(torch.int32)
    assert sidx.is_contiguous() and xr.is_contiguous()
    rsep = replay_indices is not None and replay_indices.data_ptr() != sidx.data_ptr()
    if rsep:
        ridx = (
            replay_indices
            if replay_indices.dtype == torch.int32
            else replay_indices.to(torch.int32)
        )
        assert ridx.is_contiguous()
        ridx_ptr = ridx.data_ptr()
    else:
        ridx_ptr = 0

    pdl_eff = bool(launch_with_pdl) and bool(get_env_enable_pdl())
    kw = _kernel_kw(
        N,
        T,
        H,
        HV,
        commit=bool(in_kernel_commit),
        pdl=pdl_eff,
        l2norm=bool(use_qk_l2norm_in_kernel),
        gating=gating,
        g_f32=g.dtype == torch.float32,
        b_f32=beta.dtype == torch.float32,
        rsep=rsep,
        config=config,
    )
    # Verify vectorization alignment for chosen CPTH_QK / CPTH_V
    cpth_qk = 256 // (32 * kw["warps"])
    assert conv_weight.data_ptr() % (8 if cpth_qk == 1 else 16) == 0, (
        f"conv_weight alignment violation for warps={kw['warps']} (cpth_qk={cpth_qk})"
    )
    if cpth_qk > 1:
        ab = cpth_qk * 2
        assert (
            x.data_ptr() % ab == 0
            and x.stride(0) % cpth_qk == 0
            and conv_state.data_ptr() % ab == 0
            and conv_state.stride(0) % cpth_qk == 0
            and xsave.data_ptr() % ab == 0
        ), f"alignment violation for warps={kw['warps']} (cpth_qk={cpth_qk})"

    key = tuple(sorted(kw.items()))
    dev_idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    fn = _COMPILED.get((dev_idx,) + key)
    if fn is None:
        fn = _compile(key, _FusedConvReplayNorm(**kw), device=x.device)

    fn(
        sidx,
        x.data_ptr(),
        x.stride(0),
        conv_weight.data_ptr(),
        conv_state.data_ptr(),
        conv_state.stride(0),
        xr.data_ptr(),
        xsave.data_ptr(),
        g.data_ptr(),
        g.stride(1),
        beta.data_ptr(),
        beta.stride(1),
        ap,
        dp,
        ssm_states.data_ptr(),
        ssm_states.stride(0),
        prev_num_accepted_tokens.data_ptr(),
        cache_buf_idx.data_ptr(),
        old_u.data_ptr(),
        old_k.data_ptr(),
        old_G.data_ptr(),
        ridx_ptr,
        old_u.stride(0) * old_u.element_size(),
        old_k.stride(0) * old_k.element_size(),
        old_G.stride(0) * old_G.element_size(),
        prev_num_accepted_tokens.stride(0) * prev_num_accepted_tokens.element_size(),
        cache_buf_idx.stride(0) * cache_buf_idx.element_size(),
        z.data_ptr(),
        z.stride(0),
        norm_weight.data_ptr(),
        output.data_ptr(),
        N,
        int(pad_slot_id),
        float(scale),
        float(eps),
    )
    return output


class GdnConvReplayNormFused(OpWrapper):
    """Single-launch SM103 PDL kernel fusing GDN conv1d + SiLU + xsave + cached replay + norm."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="TEP8 (2k/6v) b=1 T=4 MTP-3 verify", spec=dict(n=1, t=4, h=2, hv=6)),
        Cell(why="TEP8 (2k/6v) b=2 T=4 MTP-3 verify", spec=dict(n=2, t=4, h=2, hv=6)),
        Cell(why="TEP4 (4k/12v) b=1 T=4 MTP-3 verify", spec=dict(n=1, t=4, h=4, hv=12)),
        Cell(why="TEP4 (4k/12v) b=2 T=4 MTP-3 verify", spec=dict(n=2, t=4, h=4, hv=12)),
        Cell(why="TEP4 (4k/12v) b=4 T=4 MTP-3 verify", spec=dict(n=4, t=4, h=4, hv=12)),
    )

    note = """
    Single-launch CuTeDSL GDN verify kernel replacing `gdn_conv_lean_v4` +
    `cached_replay_norm_update` for low-batch TEP4/TEP8 decode (`n <= 12` for `H <= 4`, `n <= 4`
    for `H > 4`, `T = 4`), eliminating 36 kernel launches and 36 `[n*T, C]` global round-trips.
    """

    def __call__(
        self,
        x: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state: torch.Tensor,
        xrows: torch.Tensor,
        xsave: torch.Tensor,
        z: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        g: torch.Tensor,
        beta: torch.Tensor,
        ssm_states: torch.Tensor,
        state_indices: torch.Tensor,
        old_u: torch.Tensor,
        old_k: torch.Tensor,
        old_G: torch.Tensor,
        cache_buf_idx: torch.Tensor,
        prev_num_accepted_tokens: torch.Tensor,
        history_size: int = HIST,
        *,
        num_k_heads: Optional[int] = None,
        scale: Optional[float] = None,
        use_qk_l2norm_in_kernel: bool = True,
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        launch_with_pdl: bool = True,
        replay_indices: Optional[torch.Tensor] = None,
        pad_slot_id: int = -1,
        in_kernel_commit: bool = True,
        output: Optional[torch.Tensor] = None,
        config: Optional[dict] = None,
    ) -> torch.Tensor:
        return gdn_conv_replay_norm_fused(
            x,
            conv_weight,
            conv_state,
            xrows,
            xsave,
            z,
            norm_weight,
            eps,
            g,
            beta,
            ssm_states,
            state_indices,
            old_u,
            old_k,
            old_G,
            cache_buf_idx,
            prev_num_accepted_tokens,
            history_size=history_size,
            num_k_heads=num_k_heads,
            scale=scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            A_log=A_log,
            dt_bias=dt_bias,
            launch_with_pdl=launch_with_pdl,
            replay_indices=replay_indices,
            pad_slot_id=pad_slot_id,
            in_kernel_commit=in_kernel_commit,
            output=output,
            config=config,
        )

    def reference(
        self,
        x: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state: torch.Tensor,
        xrows: torch.Tensor,
        xsave: torch.Tensor,
        z: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        g: torch.Tensor,
        beta: torch.Tensor,
        ssm_states: torch.Tensor,
        state_indices: torch.Tensor,
        old_u: torch.Tensor,
        old_k: torch.Tensor,
        old_G: torch.Tensor,
        cache_buf_idx: torch.Tensor,
        prev_num_accepted_tokens: torch.Tensor,
        history_size: int = HIST,
        *,
        num_k_heads: Optional[int] = None,
        scale: Optional[float] = None,
        use_qk_l2norm_in_kernel: bool = True,
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        launch_with_pdl: bool = True,
        replay_indices: Optional[torch.Tensor] = None,
        pad_slot_id: int = -1,
        in_kernel_commit: bool = True,
        output: Optional[torch.Tensor] = None,
        config: Optional[dict] = None,
    ) -> torch.Tensor:
        """Plain-PyTorch FP32 reference for causal conv1d + SiLU + xsave + cached-replay GDN +
        gated RMSNorm, updating `xsave`, `old_u`, `old_k`, `old_G`, and wrapping `ssm_states`."""
        del launch_with_pdl, config
        N, T, HV = g.shape
        H = HV // GRP if num_k_heads is None else int(num_k_heads)
        C = 2 * H * K + HV * V
        sc = (K**-0.5) if scale is None else float(scale)
        out = (
            torch.empty((N, T, HV, V), dtype=torch.bfloat16, device=x.device)
            if output is None
            else output
        )
        if N == 0:
            return out
        x_nt = x.reshape(N, T, C)
        z_nt = z.reshape(N, T, HV, V).float()
        nw = norm_weight.float()
        w_f = conv_weight.float()  # [C, 4]
        for b in range(N):
            slot = int(state_indices[b].item())
            if slot < 0 or slot == pad_slot_id:
                continue
            rslot = slot if replay_indices is None else int(replay_indices[b].item())
            xr = int(xrows[b].item())
            xsave[xr].copy_(x_nt[b])
            # 1. Causal depthwise conv1d (width 4) + SiLU
            hist_x = conv_state[slot].float()  # [C, 3]
            seq_x = torch.cat([hist_x, x_nt[b].float().t()], dim=1)  # [C, 3 + T]
            conv_out = torch.empty((T, C), dtype=torch.float32, device=x.device)
            for t in range(T):
                acc = (seq_x[:, t : t + 4] * w_f).sum(dim=1)
                conv_out[t] = acc * torch.sigmoid(acc)
            conv_bf = conv_out.to(torch.bfloat16).float()
            q_b, k_b, v_b = torch.split(conv_bf, [H * K, H * K, HV * V], dim=1)
            q_b = q_b.reshape(T, H, K)
            k_b = k_b.reshape(T, H, K)
            v_b = v_b.reshape(T, HV, V)
            if use_qk_l2norm_in_kernel:
                q_b = q_b * torch.rsqrt((q_b * q_b).sum(dim=-1, keepdim=True) + 1e-6)
                k_b = k_b * torch.rsqrt((k_b * k_b).sum(dim=-1, keepdim=True) + 1e-6)
            q_b = q_b * sc

            # 2. Gating
            g_b = g[b].float()  # [T, HV]
            beta_b = beta[b].float()
            if A_log is not None:
                assert dt_bias is not None
                g_b = -A_log.float().exp() * torch.nn.functional.softplus(g_b + dt_bias.float())
                beta_b = torch.sigmoid(beta_b)

            # 3. Cached-replay history rebuild + gated delta rule over T new tokens
            p = int(prev_num_accepted_tokens[rslot].item())
            rb = int(cache_buf_idx[rslot].item())
            S = ssm_states[slot].float().clone()  # [HV, V, K]
            if p > 0:
                p_use = min(p, history_size)
                hu = old_u[rslot, rb, :p_use].float()  # [p, HV, V]
                hk = old_k[rslot, rb, :p_use].float()  # [p, H, K]
                hG = old_G[rslot, rb, :, :p_use].float()  # [HV, p]
                g_end = hG[:, p_use - 1]  # [HV]
                S = S * g_end.exp()[:, None, None]
                for i in range(p_use):
                    decay = (g_end - hG[:, i]).exp()[:, None, None]  # [HV, 1, 1]
                    hk_v = hk[i].repeat_interleave(GRP, dim=0)  # [HV, K]
                    S = S + decay * hu[i, :, :, None] * hk_v[:, None, :]

            wrap = p + T > history_size
            if wrap and in_kernel_commit:
                ssm_states[slot].copy_(S.to(torch.bfloat16))
            wb = (1 - rb) if wrap else rb
            base_pos = 0 if wrap else p
            g_prev = (
                old_G[rslot, rb, :, p - 1].float()
                if (not wrap and p > 0)
                else torch.zeros(HV, dtype=torch.float32, device=x.device)
            )
            y_b = torch.empty((T, HV, V), dtype=torch.float32, device=x.device)
            for t in range(T):
                k_v = k_b[t].repeat_interleave(GRP, dim=0)  # [HV, K]
                q_v = q_b[t].repeat_interleave(GRP, dim=0)  # [HV, K]
                S = S * g_b[t].exp()[:, None, None]
                pred = (S * k_v[:, None, :]).sum(dim=-1)  # [HV, V]
                u_t = beta_b[t][:, None] * (v_b[t] - pred)
                S = S + u_t[:, :, None] * k_v[:, None, :]
                y_b[t] = (S * q_v[:, None, :]).sum(dim=-1)
                g_prev = g_prev + g_b[t]
                pos_w = base_pos + t
                if pos_w < history_size:
                    old_u[rslot, wb, pos_w].copy_(u_t.to(torch.bfloat16))
                    old_k[rslot, wb, pos_w].copy_(k_b[t].to(torch.bfloat16))
                    old_G[rslot, wb, :, pos_w].copy_(g_prev)

            # 4. Gated RMSNorm -> bf16
            rstd = torch.rsqrt((y_b * y_b).mean(dim=-1, keepdim=True) + float(eps))
            y_norm = y_b * rstd * nw * (z_nt[b] * torch.sigmoid(z_nt[b]))
            out[b].copy_(y_norm.to(torch.bfloat16))
        return out

    def is_valid(
        self,
        x: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_state: torch.Tensor,
        xrows: torch.Tensor,
        xsave: torch.Tensor,
        z: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        g: torch.Tensor,
        beta: torch.Tensor,
        ssm_states: torch.Tensor,
        state_indices: torch.Tensor,
        old_u: torch.Tensor,
        old_k: torch.Tensor,
        old_G: torch.Tensor,
        cache_buf_idx: torch.Tensor,
        prev_num_accepted_tokens: torch.Tensor,
        history_size: int = HIST,
        *,
        num_k_heads: Optional[int] = None,
        scale: Optional[float] = None,
        use_qk_l2norm_in_kernel: bool = True,
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        launch_with_pdl: bool = True,
        replay_indices: Optional[torch.Tensor] = None,
        pad_slot_id: int = -1,
        in_kernel_commit: bool = True,
        output: Optional[torch.Tensor] = None,
        config: Optional[dict] = None,
    ) -> None:
        _ = (
            conv_weight,
            conv_state,
            xrows,
            xsave,
            norm_weight,
            eps,
            beta,
            ssm_states,
            state_indices,
            old_u,
            old_k,
            old_G,
            cache_buf_idx,
            prev_num_accepted_tokens,
            scale,
            use_qk_l2norm_in_kernel,
            A_log,
            dt_bias,
            launch_with_pdl,
            replay_indices,
            pad_slot_id,
            in_kernel_commit,
            output,
            config,
        )
        n, t, hv = g.shape
        h = (hv // GRP) if num_k_heads is None else int(num_k_heads)
        assert x.dtype == torch.bfloat16 and z.dtype == torch.bfloat16
        assert gdn_1launch_supported(n, t, h, hv, K, V, history_size)


gdn_conv_replay_norm_fused_op = GdnConvReplayNormFused()
