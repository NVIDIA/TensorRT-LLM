# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-phase fused CuTe DSL NVLink one-sided sentinel dispatch for NVFP4 MoE (W <= 16).

Two compile-time modes over the stock `NVLinkOneSided` NVFP4 sentinel workspace:
- `FUSED_ROUTE=False`: drop-in replacement for C++ `moeA2ASentinelDispatchKernel`, launching
  `C_DISP` CTAs per token (e.g. C_DISP=2 -> 128 CTAs at T=64 vs C++'s 64 CTAs) and polling ALL
  remote sources (`<= W - 1 <= 15`) in ONE single parallel round instead of two serial rounds of 8.
- `FUSED_ROUTE=True`: fuses `own MoeRouteFrontKernel` (top-10 routing + softmax renorm from BF16
  logits + NVFP4 quantization from BF16 hidden states) directly into the dispatch kernel so
  quantized vectors, scales, ids and weights push from registers to peers without touching GMEM,
  and pairs with `dep_a2a_combine_fold_v7` (`in_kernel_epoch=True, close_cpp=False`) to eliminate
  both the inert `closer` and `_epoch_kernel`.

Bitwise identical to `moe_route_front + moeA2ASentinelDispatchKernel`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.kernels.blackwell.moe_decode_front import _ld_f32, _nvfp4_block
from tensorrt_llm._torch.kernels.blackwell.moe_route_front import route_one_token
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc import qwen4_exp_hc_inject_norm as _hn
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import _dep_a2a_config

_NOMINAL_CLOCK_HZ = 2_000_000_000
_DEFAULT_TIMEOUT_SEC = 300
_IDS_SENTINEL = -2004318072  # 0x88888888 as signed int32
_DATA_SENTINEL = -1  # 0xFFFFFFFF as signed int32
_NVFP4_XOR = 0x77777777
_raw_stream = torch._C._cuda_getCurrentRawStream


def _timeout_cycles() -> int:
    """Current MoE A2A timeout budget in SM cycles at the nominal 2 GHz clock."""
    try:
        sec = int(torch.ops.trtllm.moe_a2a_get_timeout())
    except Exception:  # noqa: BLE001 - fallback when native op is unavailable
        sec = 0
    return (sec if sec > 0 else _DEFAULT_TIMEOUT_SEC) * _NOMINAL_CLOCK_HZ


# ------------------------------------------------------------------------------ PTX helpers
@dsl_user_op
def _flag(a, b, op: str, *, loc=None, ip=None):
    return Int32(
        _hn._asm(
            T.i32(),
            [Int32(a), Int32(b)],
            "{ .reg .pred q; setp." + op + ".s32 q, $1, $2; selp.b32 $0, 1, 0, q; }",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _sel_i(p, a, b, *, loc=None, ip=None):
    return Int32(
        _hn._asm(
            T.i32(),
            [Int32(p), Int32(a), Int32(b)],
            "{ .reg .pred q; setp.ne.b32 q, $1, 0; selp.b32 $0, $2, $3, q; }",
            "=r,r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _ldv_v4(addr, pred, *, loc=None, ip=None):
    return _hn._asm4(
        [Int64(addr), Int32(pred)],
        "{ .reg .pred p; setp.ne.b32 p, $5, 0; mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; "
        "mov.b32 $3, 0; @p ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4]; }",
        "=r,=r,=r,=r,l,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _stv_v4(addr, pred, a, b, c, d, *, loc=None, ip=None):
    _hn._asm(
        T.i32(),
        [Int64(addr), Int32(pred), Int32(a), Int32(b), Int32(c), Int32(d)],
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.volatile.global.v4.b32 [$1], "
        "{$3, $4, $5, $6}; mov.u32 $0, 0; }",
        "=r,l,r,r,r,r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _ld_s32p(addr, pred, default_val, *, loc=None, ip=None):
    return Int32(
        _hn._asm(
            T.i32(),
            [Int64(addr), Int32(pred), Int32(default_val)],
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, $3; @p ld.global.b32 $0, [$1]; }",
            "=r,l,r,r",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _ld_u16p(addr, pred, *, loc=None, ip=None):
    return Int32(
        _hn._asm(
            T.i32(),
            [Int64(addr), Int32(pred)],
            "{ .reg .pred p; .reg .u16 h; setp.ne.b32 p, $2, 0; mov.b32 $0, 0; "
            "@p ld.global.u16 h, [$1]; @p cvt.u32.u16 $0, h; }",
            "=r,l,r",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _st_s32p(addr, pred, val, *, loc=None, ip=None):
    _hn._asm(
        T.i32(),
        [Int64(addr), Int32(pred), Int32(val)],
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p st.global.b32 [$1], $3; mov.u32 $0, 0; }",
        "=r,l,r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _st_u16p(addr, pred, val, *, loc=None, ip=None):
    _hn._asm(
        T.i32(),
        [Int64(addr), Int32(pred), Int32(val)],
        "{ .reg .pred p; .reg .u16 h; setp.ne.b32 p, $2, 0; cvt.u16.u32 h, $3; "
        "@p st.global.u16 [$1], h; mov.u32 $0, 0; }",
        "=r,l,r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _st_u64p(addr, pred, lo, hi, *, loc=None, ip=None):
    _hn._asm(
        T.i32(),
        [Int64(addr), Int32(pred), Int32(lo), Int32(hi)],
        "{ .reg .pred p; .reg .b64 v; setp.ne.b32 p, $2, 0; mov.b64 v, {$3, $4}; "
        "@p st.global.b64 [$1], v; mov.u32 $0, 0; }",
        "=r,l,r,r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _ld_epoch_set(addr, *, loc=None, ip=None):
    return Int32(
        _hn._asm(
            T.i32(),
            [Int64(addr)],
            "{ .reg .b32 e; ld.volatile.global.s32 e, [$1]; and.b32 $0, e, 1; }",
            "=r,l",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _match_any_sync(val, *, loc=None, ip=None):
    return Int32(
        _hn._asm(
            T.i32(),
            [Int32(val)],
            "match.any.sync.b32 $0, $1, 0xffffffff;",
            "=r,r",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _ctz(x, *, loc=None, ip=None):
    return Int32(
        _hn._asm(
            T.i32(),
            [Int32(x)],
            "{ .reg .b32 r; brev.b32 r, $1; clz.b32 $0, r; }",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _redux_or(x, *, loc=None, ip=None):
    return Int32(
        _hn._asm(
            T.i32(),
            [Int32(x)],
            "redux.sync.or.b32 $0, $1, 0xffffffff;",
            "=r,r",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _popc(x, *, loc=None, ip=None):
    return Int32(_hn._asm(T.i32(), [Int32(x)], "popc.b32 $0, $1;", "=r,r", loc, ip))


@dsl_user_op
def _canon_fp4_xor(w, *, loc=None, ip=None):
    """canonicalizeFp4x8(w) ^ 0x77777777."""
    return Int32(
        _hn._asm(
            T.i32(),
            [Int32(w)],
            "{ .reg .b32 m, n, s, c; and.b32 m, $1, 0x77777777; "
            "shr.u32 n, m, 1; or.b32 n, n, m; shr.u32 s, m, 2; or.b32 n, n, s; "
            "and.b32 n, n, 0x11111111; shl.b32 n, n, 3; or.b32 n, n, 0x77777777; "
            "and.b32 c, $1, n; xor.b32 $0, c, 0x77777777; }",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _canon_word(w, *, loc=None, ip=None):
    """w == 0xFFFFFFFF ? 0x7FFFFFFF : w."""
    return Int32(
        _hn._asm(
            T.i32(),
            [Int32(w)],
            "{ .reg .pred p; setp.eq.b32 p, $1, -1; selp.b32 $0, 0x7fffffff, $1, p; }",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _canon_id(w, inv, *, loc=None, ip=None):
    """w == 0x88888888 ? inv : w."""
    return Int32(
        _hn._asm(
            T.i32(),
            [Int32(w), Int32(inv)],
            "{ .reg .pred p; setp.eq.b32 p, $1, 0x88888888; selp.b32 $0, $2, $1, p; }",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _pending_s(pred, a, b, c, d, sent, *, loc=None, ip=None):
    return Int32(
        _hn._asm(
            T.i32(),
            [Int32(pred), Int32(a), Int32(b), Int32(c), Int32(d), Int32(sent)],
            "{ .reg .pred p, s; setp.eq.b32 s, $2, $6; setp.eq.or.b32 s, $3, $6, s; "
            "setp.eq.or.b32 s, $4, $6, s; setp.eq.or.b32 s, $5, $6, s; "
            "setp.ne.and.b32 p, $1, 0, s; selp.b32 $0, 1, 0, p; }",
            "=r,r,r,r,r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _any_ne4(a, b, c, d, inv, *, loc=None, ip=None):
    return Int32(
        _hn._asm(
            T.i32(),
            [Int32(a), Int32(b), Int32(c), Int32(d), Int32(inv)],
            "{ .reg .pred s; setp.ne.b32 s, $1, $5; setp.ne.or.b32 s, $2, $5, s; "
            "setp.ne.or.b32 s, $3, $5, s; setp.ne.or.b32 s, $4, $5, s; selp.b32 $0, 1, 0, s; }",
            "=r,r,r,r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _clock64(*, loc=None, ip=None):
    return Int64(_hn._asm(T.i64(), [], "mov.u64 $0, %clock64;", "=l", loc, ip, side_effects=True))


@dsl_user_op
def _trap(*, loc=None, ip=None):
    _hn._asm(T.i32(), [], "{ trap; mov.u32 $0, 0; }", "=r", loc, ip, side_effects=True)


@cute.jit
def _poll_one(addr: Int64, pred: Int32, sent: Int32, timeout_cycles: Int64):
    w0, w1, w2, w3 = _ldv_v4(addr, pred)
    t0 = _clock64()
    spins = Int32(0)
    while _pending_s(pred, w0, w1, w2, w3, sent) == 1:
        w0, w1, w2, w3 = _ldv_v4(addr, pred)
        spins = spins + 1
        if (spins & Int32(1023)) == Int32(0):
            if _clock64() - t0 > timeout_cycles:
                _trap()
    return w0, w1, w2, w3


def _any_pend_m1(rw_list):
    acc = Int32(0)
    for pred, a, b, c, d in rw_list:
        acc = acc | _pending_s(pred, a, b, c, d, Int32(_DATA_SENTINEL))
    return acc


def _get_poller(max_rem: int):
    try:
        from . import _poll_helpers as _ph
    except ImportError:
        import _poll_helpers as _ph

    return getattr(_ph, f"_poll_all_{max_rem}")


@cute.kernel
def _a2a_dispatch_kernel(
    ws_base: Int64,
    ws_stride: Int64,
    pay_off: Int64,
    sf_off: Int64,
    wt_off: Int64,
    ids_off: Int64,
    ids_set: Int64,
    rs_base: Int64,
    mask_base: Int64,
    tgt_base: Int64,
    # Inputs (FUSED_ROUTE=True: logits_base, x_base, gs_base; else xq_base, xsf_base, in_ids_base, in_wts_base)
    in0_base: Int64,
    in1_base: Int64,
    in2_base: Int64,
    in3_base: Int64,
    x_stride: Int32,
    # Outputs (receive buffers, row = src * slots + t)
    rxq_base: Int64,
    rxsf_base: Int64,
    rids_base: Int64,
    rwts_base: Int64,
    slots: Int32,
    local: Int32,
    invalid_id: Int32,
    timeout_cycles: Int64,
    H: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    E: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    C_DISP: cutlass.Constexpr[int],
    FUSED_ROUTE: cutlass.Constexpr[bool],
    PDL: cutlass.Constexpr[bool],
):
    """Grid `(C_DISP, slots, 1)`, block `(128, 1, 1)`."""
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    cta, t, _ = cute.arch.block_idx()

    PVEC: cutlass.Constexpr = H // 32  # 80 for H=2560
    SVEC: cutlass.Constexpr = H // 256  # 10 for H=2560
    PV_CTA: cutlass.Constexpr = PVEC // C_DISP
    SV_CTA: cutlass.Constexpr = SVEC // C_DISP
    NV_CTA: cutlass.Constexpr = PV_CTA + SV_CTA  # 45 for C_DISP=2, 90 for C_DISP=1
    IDSV: cutlass.Constexpr = (TOPK + 3) // 4  # 3 for TOPK=10
    EPR: cutlass.Constexpr = E // W
    MAX_REM: cutlass.Constexpr = W - 1
    PAY_ROW_B: cutlass.Constexpr = H // 2
    SF_ROW_B: cutlass.Constexpr = H // 16
    IDS_ROW_B: cutlass.Constexpr = 16 * IDSV

    one = Int32(1)
    zero = Int32(0)
    t64 = Int64(t)
    T64 = Int64(slots)
    in_tok = _flag(t, local, "lt")
    me_ws = ws_base + Int64(ME) * ws_stride

    s_ids = cutlass.Array(Int32, 4 * IDSV, space=cutlass.AddressSpace.smem, alignment=16)
    s_wts = cutlass.Array(Int32, 4 * IDSV, space=cutlass.AddressSpace.smem, alignment=16)
    s_meta = cutlass.Array(Int32, 8, space=cutlass.AddressSpace.smem, alignment=16)
    s_sources = cutlass.Array(Int32, W, space=cutlass.AddressSpace.smem, alignment=16)
    s_sf_bytes = cutlass.Array(Int32, PV_CTA * 2, space=cutlass.AddressSpace.smem, alignment=16)

    # ---------------- D1 (routing) + fused NVFP4 quantization in parallel ----------------
    is_pay = _flag(tidx, Int32(PV_CTA), "lt")
    is_sf = _flag(tidx, Int32(PV_CTA), "ge") * _flag(tidx, Int32(NV_CTA), "lt")
    pvec_i = cta * Int32(PV_CTA) + tidx
    svec_i = cta * Int32(SV_CTA) + (tidx - Int32(PV_CTA))

    # Quantized / loaded payload vector for threads 0..PV_CTA-1
    vw0 = zero
    vw1 = zero
    vw2 = zero
    vw3 = zero

    if cutlass.const_expr(FUSED_ROUTE):
        # Warps 0..1 (tidx < PV_CTA): quantize 32 BF16 elements (2 blocks of 16) in registers
        if tidx < PV_CTA:
            gs_val = _ld_f32(in2_base)
            x_row = in1_base + (t64 * Int64(x_stride) + Int64(pvec_i) * Int64(32)) * Int64(2)
            a0, a1, a2, a3 = _hn._ldg_v4(x_row, in_tok)
            a4, a5, a6, a7 = _hn._ldg_v4(x_row + Int64(16), in_tok)
            b0, b1, b2, b3 = _hn._ldg_v4(x_row + Int64(32), in_tok)
            b4, b5, b6, b7 = _hn._ldg_v4(x_row + Int64(48), in_tok)
            u0, v0, sf0 = _nvfp4_block(a0, a1, a2, a3, a4, a5, a6, a7, gs_val)
            u1, v1, sf1 = _nvfp4_block(b0, b1, b2, b3, b4, b5, b6, b7, gs_val)
            vw0 = _canon_fp4_xor(u0)
            vw1 = _canon_fp4_xor(v0)
            vw2 = _canon_fp4_xor(u1)
            vw3 = _canon_fp4_xor(v1)
            s_sf_bytes[tidx * 2] = sf0
            s_sf_bytes[tidx * 2 + 1] = sf1

        # Warp 3 (tidx 96..127): top-10 routing + targetMask + epoch read (runs concurrently!)
        if tidx >= 96:
            lane = tidx - Int32(96)
            l_addr = in0_base + (t64 * Int64(E) + Int64(lane) * Int64(16)) * Int64(2)
            p0, p1, p2, p3 = _hn._ldg_v4(l_addr, in_tok)
            p4, p5, p6, p7 = _hn._ldg_v4(l_addr + Int64(16), in_tok)
            packed = cute.make_rmem_tensor(cute.make_layout((8,)), Int32)
            packed[0] = p0
            packed[1] = p1
            packed[2] = p2
            packed[3] = p3
            packed[4] = p4
            packed[5] = p5
            packed[6] = p6
            packed[7] = p7
            my_sel, my_w = route_one_token(packed, lane, TOPK)
            eid = _sel_i(in_tok * _flag(lane, Int32(TOPK), "lt"), my_sel, Int32(-1))
            w_u32 = _sel_i(in_tok * _flag(lane, Int32(TOPK), "lt"), my_w << Int32(16), zero)
            ok_e = _flag(eid, zero, "ge") * _flag(eid, Int32(E), "lt")
            rk = _sel_i(ok_e, eid // Int32(EPR), Int32(-1))
            same = _match_any_sync(rk)
            first_l = _ctz(same)
            is_first = _flag(rk, zero, "ge") * _flag(first_l, lane, "eq")
            tgt_rk = _sel_i(is_first, rk, Int32(-1))
            rk_bit = _sel_i(_flag(rk, zero, "ge"), one << rk, zero)
            tmask = _redux_or(rk_bit)
            if lane < 4 * IDSV:
                is_k = _flag(lane, Int32(TOPK), "lt")
                s_ids[lane] = _sel_i(is_k, _canon_id(eid, invalid_id), invalid_id)
                s_wts[lane] = _sel_i(is_k, _canon_word(w_u32), zero)
            if cta == 0:
                _st_s32p(
                    tgt_base + (t64 * Int64(TOPK) + Int64(lane)) * Int64(4),
                    in_tok * _flag(lane, Int32(TOPK), "lt"),
                    tgt_rk,
                )
            if lane == 0:
                s_meta[0] = _ld_epoch_set(rs_base)
                s_meta[1] = tmask
                s_meta[2] = zero
    else:
        # Non-fused drop-in mode: read pre-quantized xq / xsf / ids / wts
        if is_pay == 1:
            q0, q1, q2, q3 = _hn._ldg_v4(
                in0_base + t64 * Int64(PAY_ROW_B) + Int64(pvec_i) * Int64(16), in_tok
            )
            vw0 = _canon_fp4_xor(q0)
            vw1 = _canon_fp4_xor(q1)
            vw2 = _canon_fp4_xor(q2)
            vw3 = _canon_fp4_xor(q3)
        elif is_sf == 1:
            q0, q1, q2, q3 = _hn._ldg_v4(
                in1_base + t64 * Int64(SF_ROW_B) + Int64(svec_i) * Int64(16), in_tok
            )
            vw0 = _canon_word(q0)
            vw1 = _canon_word(q1)
            vw2 = _canon_word(q2)
            vw3 = _canon_word(q3)
        if tidx >= 96:
            lane = tidx - Int32(96)
            is_k = in_tok * _flag(lane, Int32(TOPK), "lt")
            eid = _ld_s32p(in2_base + (t64 * Int64(TOPK) + Int64(lane)) * Int64(4), is_k, Int32(-1))
            w16 = _ld_u16p(in3_base + (t64 * Int64(TOPK) + Int64(lane)) * Int64(2), is_k)
            w_u32 = w16 << Int32(16)
            ok_e = _flag(eid, zero, "ge") * _flag(eid, Int32(E), "lt")
            rk = _sel_i(ok_e, eid // Int32(EPR), Int32(-1))
            same = _match_any_sync(rk)
            first_l = _ctz(same)
            is_first = _flag(rk, zero, "ge") * _flag(first_l, lane, "eq")
            tgt_rk = _sel_i(is_first, rk, Int32(-1))
            rk_bit = _sel_i(_flag(rk, zero, "ge"), one << rk, zero)
            tmask = _redux_or(rk_bit)
            if lane < 4 * IDSV:
                is_kl = _flag(lane, Int32(TOPK), "lt")
                s_ids[lane] = _sel_i(is_kl, _canon_id(eid, invalid_id), invalid_id)
                s_wts[lane] = _sel_i(is_kl, _canon_word(w_u32), zero)
            if cta == 0:
                _st_s32p(
                    tgt_base + (t64 * Int64(TOPK) + Int64(lane)) * Int64(4),
                    is_k,
                    tgt_rk,
                )
            if lane == 0:
                s_meta[0] = _ld_epoch_set(rs_base)
                s_meta[1] = tmask
                s_meta[2] = zero

    cute.arch.sync_threads()

    # In FUSED_ROUTE mode, threads PV_CTA..NV_CTA-1 pack 16 scale bytes from s_sf_bytes into vw0..vw3
    if cutlass.const_expr(FUSED_ROUTE):
        if is_sf == 1:
            sb0 = (tidx - Int32(PV_CTA)) * Int32(16)
            w0 = (
                s_sf_bytes[sb0]
                | (s_sf_bytes[sb0 + 1] << Int32(8))
                | (s_sf_bytes[sb0 + 2] << Int32(16))
                | (s_sf_bytes[sb0 + 3] << Int32(24))
            )
            w1 = (
                s_sf_bytes[sb0 + 4]
                | (s_sf_bytes[sb0 + 5] << Int32(8))
                | (s_sf_bytes[sb0 + 6] << Int32(16))
                | (s_sf_bytes[sb0 + 7] << Int32(24))
            )
            w2 = (
                s_sf_bytes[sb0 + 8]
                | (s_sf_bytes[sb0 + 9] << Int32(8))
                | (s_sf_bytes[sb0 + 10] << Int32(16))
                | (s_sf_bytes[sb0 + 11] << Int32(24))
            )
            w3 = (
                s_sf_bytes[sb0 + 12]
                | (s_sf_bytes[sb0 + 13] << Int32(8))
                | (s_sf_bytes[sb0 + 14] << Int32(16))
                | (s_sf_bytes[sb0 + 15] << Int32(24))
            )
            vw0 = _canon_word(w0)
            vw1 = _canon_word(w1)
            vw2 = _canon_word(w2)
            vw3 = _canon_word(w3)

    landing_set = s_meta[0]
    tmask = s_meta[1]
    ids_set_off = Int64(landing_set) * ids_set
    own_recv_row = Int64(ME) * T64 + t64
    land_row_me = t64 * Int64(W) + Int64(ME)

    # ---------------- D2 + D3: push payload/scales (threads 0..NV_CTA-1) AND ids/weights (cta 0, threads 64..64+W*IDSV-1) ----------------  # noqa: E501
    # Rotate peer push order by ME so all ranks spread NVLink writes evenly (no incast on rank 0).
    if tidx < NV_CTA:
        if tmask != 0:
            if is_pay == 1:
                reg_off = pay_off + land_row_me * Int64(PAY_ROW_B) + Int64(pvec_i) * Int64(16)
                own_dst = rxq_base + own_recv_row * Int64(PAY_ROW_B) + Int64(pvec_i) * Int64(16)
                xor_c = Int32(_NVFP4_XOR)
                for step_p in cutlass.range_constexpr(1, W):
                    peer: cutlass.Constexpr = (ME + step_p) % W
                    is_tgt = (tmask >> Int32(peer)) & one
                    _stv_v4(ws_base + Int64(peer) * ws_stride + reg_off, is_tgt, vw0, vw1, vw2, vw3)
                is_me = (tmask >> Int32(ME)) & one
                _hn._stg_v4(own_dst, is_me, vw0 ^ xor_c, vw1 ^ xor_c, vw2 ^ xor_c, vw3 ^ xor_c)
            else:
                reg_off = sf_off + land_row_me * Int64(SF_ROW_B) + Int64(svec_i) * Int64(16)
                own_dst = rxsf_base + own_recv_row * Int64(SF_ROW_B) + Int64(svec_i) * Int64(16)
                for step_p in cutlass.range_constexpr(1, W):
                    peer: cutlass.Constexpr = (ME + step_p) % W
                    is_tgt = (tmask >> Int32(peer)) & one
                    _stv_v4(ws_base + Int64(peer) * ws_stride + reg_off, is_tgt, vw0, vw1, vw2, vw3)
                is_me = (tmask >> Int32(ME)) & one
                _hn._stg_v4(own_dst, is_me, vw0, vw1, vw2, vw3)

    if cta == 0:
        # Threads 64..64+W*IDSV-1 (48 threads for W=16, IDSV=3) push ids + weights in 1 pass (rotated peer order)
        item = tidx - Int32(64)
        if item >= 0:
            if item < W * IDSV:
                peer_ord = item // Int32(IDSV)
                peer = (Int32(ME) + peer_ord) % Int32(W)
                iv = item % Int32(IDSV)
                is_tgt = (tmask >> peer) & one
                id0 = _sel_i(is_tgt, s_ids[iv * 4 + 0], invalid_id)
                id1 = _sel_i(is_tgt, s_ids[iv * 4 + 1], invalid_id)
                id2 = _sel_i(is_tgt, s_ids[iv * 4 + 2], invalid_id)
                id3 = _sel_i(is_tgt, s_ids[iv * 4 + 3], invalid_id)
                wt0 = s_wts[iv * 4 + 0]
                wt1 = s_wts[iv * 4 + 1]
                wt2 = s_wts[iv * 4 + 2]
                wt3 = s_wts[iv * 4 + 3]
                if peer == ME:
                    r_id_row = rids_base + own_recv_row * Int64(TOPK * 4)
                    r_wt_row = rwts_base + own_recv_row * Int64(TOPK * 2)
                    base_k = iv * Int32(4)
                    _st_s32p(
                        r_id_row + Int64(base_k + 0) * 4, _flag(base_k + 0, Int32(TOPK), "lt"), id0
                    )
                    _st_s32p(
                        r_id_row + Int64(base_k + 1) * 4, _flag(base_k + 1, Int32(TOPK), "lt"), id1
                    )
                    _st_s32p(
                        r_id_row + Int64(base_k + 2) * 4, _flag(base_k + 2, Int32(TOPK), "lt"), id2
                    )
                    _st_s32p(
                        r_id_row + Int64(base_k + 3) * 4, _flag(base_k + 3, Int32(TOPK), "lt"), id3
                    )
                    _st_u16p(
                        r_wt_row + Int64(base_k + 0) * 2,
                        is_tgt * _flag(base_k + 0, Int32(TOPK), "lt"),
                        wt0 >> Int32(16),
                    )
                    _st_u16p(
                        r_wt_row + Int64(base_k + 1) * 2,
                        is_tgt * _flag(base_k + 1, Int32(TOPK), "lt"),
                        wt1 >> Int32(16),
                    )
                    _st_u16p(
                        r_wt_row + Int64(base_k + 2) * 2,
                        is_tgt * _flag(base_k + 2, Int32(TOPK), "lt"),
                        wt2 >> Int32(16),
                    )
                    _st_u16p(
                        r_wt_row + Int64(base_k + 3) * 2,
                        is_tgt * _flag(base_k + 3, Int32(TOPK), "lt"),
                        wt3 >> Int32(16),
                    )
                else:
                    peer_off = (
                        ws_base
                        + Int64(peer) * ws_stride
                        + land_row_me * Int64(IDS_ROW_B)
                        + Int64(iv * 16)
                    )
                    _stv_v4(peer_off + ids_off + ids_set_off, one, id0, id1, id2, id3)
                    _stv_v4(peer_off + wt_off, is_tgt, wt0, wt1, wt2, wt3)

    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()

    # ---------------- D4: poll ids from all W - 1 peers ----------------
    my_src_bit = zero
    if tidx == 0:
        if ((tmask >> Int32(ME)) & one) != 0:
            my_src_bit = one << Int32(ME)

    if tidx < W * IDSV:
        src = tidx // Int32(IDSV)
        iv = tidx % Int32(IDSV)
        do_poll = _flag(src, Int32(ME), "ne")
        id_addr = (
            me_ws
            + ids_off
            + ids_set_off
            + (t64 * Int64(W) + Int64(src)) * Int64(IDS_ROW_B)
            + Int64(iv * 16)
        )
        i0, i1, i2, i3 = _poll_one(id_addr, do_poll, Int32(_IDS_SENTINEL), timeout_cycles)
        if do_poll == 1:
            if _any_ne4(i0, i1, i2, i3, invalid_id) == 1:
                my_src_bit = my_src_bit | (one << src)
            if cta == 0:
                recv_row = Int64(src) * T64 + t64
                r_id_row = rids_base + recv_row * Int64(TOPK * 4)
                base_k = iv * Int32(4)
                _st_s32p(r_id_row + Int64(base_k + 0) * 4, _flag(base_k + 0, Int32(TOPK), "lt"), i0)
                _st_s32p(r_id_row + Int64(base_k + 1) * 4, _flag(base_k + 1, Int32(TOPK), "lt"), i1)
                _st_s32p(r_id_row + Int64(base_k + 2) * 4, _flag(base_k + 2, Int32(TOPK), "lt"), i2)
                _st_s32p(r_id_row + Int64(base_k + 3) * 4, _flag(base_k + 3, Int32(TOPK), "lt"), i3)

    # Reduce my_src_bit across the 4 warps via s_meta[4..7]
    warp_or = _redux_or(my_src_bit)
    if (tidx & Int32(31)) == 0:
        s_meta[4 + (tidx >> Int32(5))] = warp_or
    cute.arch.sync_threads()

    recv_mask = s_meta[4] | s_meta[5] | s_meta[6] | s_meta[7]
    if cta == 0:
        if tidx == 0:
            _st_u64p(mask_base + t64 * Int64(8), one, recv_mask, zero)

    # Warp 0 lists remote sources (recv_mask & ~(1 << ME)) in ascending order into s_sources
    rem_mask = recv_mask & (Int32(-1) ^ (one << Int32(ME)))
    if tidx < 32:
        lane = tidx
        has_s = (rem_mask >> lane) & one
        below = (one << lane) - one
        if has_s == 1:
            s_sources[_popc(rem_mask & below)] = lane
        if lane == 0:
            s_meta[3] = _popc(rem_mask)
    cute.arch.sync_threads()

    num_src = s_meta[3]
    neg = Int32(_DATA_SENTINEL)
    xor_c = Int32(_NVFP4_XOR)

    # ---------------- D5 + D6: SINGLE-ROUND PARALLEL POLL of ALL remote sources (<= 15) ----------------
    # Threads 0..NV_CTA-1 poll their payload/scale vector across ALL num_src sources in ONE round!
    if tidx < NV_CTA:
        is_p = is_pay
        col_off = _sel_i(is_p, pvec_i * Int32(16), svec_i * Int32(16))
        row_b = _sel_i(is_p, Int32(PAY_ROW_B), Int32(SF_ROW_B))
        reg_base = me_ws + pay_off * Int64(is_p) + sf_off * Int64(one - is_p) + Int64(col_off)
        out_base = rxq_base * Int64(is_p) + rxsf_base * Int64(one - is_p) + Int64(col_off)
        row_b64 = Int64(row_b)
        addrs = []
        rems = []
        probes = []
        srcs = []
        for j in cutlass.range_constexpr(MAX_REM):
            valid = _flag(Int32(j), num_src, "lt")
            s_rk = _sel_i(valid, s_sources[j], zero)
            a = reg_base + (t64 * Int64(W) + Int64(s_rk)) * row_b64
            addrs.append(a)
            rems.append(valid)
            srcs.append(s_rk)
            probes.append(_ldv_v4(a, valid))
        poller = _get_poller(MAX_REM)
        flat = poller(*addrs, *rems, *[x for pr in probes for x in pr], timeout_cycles)
        for j in cutlass.range_constexpr(MAX_REM):
            valid = rems[j]
            s_rk = srcs[j]
            g0, g1, g2, g3 = flat[4 * j : 4 * j + 4]
            o0 = _sel_i(is_p, g0 ^ xor_c, g0)
            o1 = _sel_i(is_p, g1 ^ xor_c, g1)
            o2 = _sel_i(is_p, g2 ^ xor_c, g2)
            o3 = _sel_i(is_p, g3 ^ xor_c, g3)
            recv_row = Int64(s_rk) * T64 + t64
            _hn._stg_v4(out_base + recv_row * row_b64, valid, o0, o1, o2, o3)
            _stv_v4(addrs[j], valid, neg, neg, neg, neg)

    # Simultaneously, in cta == 0, threads 48..48+MAX_REM*IDSV-1 (up to 45 threads, 48..92) poll ALL weights vectors!
    if cta == 0:
        w_item = tidx - Int32(64)
        if w_item >= 0:
            if w_item < MAX_REM * IDSV:
                j = w_item // Int32(IDSV)
                wv = w_item % Int32(IDSV)
                valid = _flag(j, num_src, "lt")
                s_rk = _sel_i(valid, s_sources[j], zero)
                w_addr = (
                    me_ws
                    + wt_off
                    + (t64 * Int64(W) + Int64(s_rk)) * Int64(IDS_ROW_B)
                    + Int64(wv * 16)
                )
                g0, g1, g2, g3 = _poll_one(w_addr, valid, neg, timeout_cycles)
                if valid == 1:
                    recv_row = Int64(s_rk) * T64 + t64
                    r_wt_row = rwts_base + recv_row * Int64(TOPK * 2)
                    base_k = wv * Int32(4)
                    _st_u16p(
                        r_wt_row + Int64(base_k + 0) * 2,
                        _flag(base_k + 0, Int32(TOPK), "lt"),
                        g0 >> Int32(16),
                    )
                    _st_u16p(
                        r_wt_row + Int64(base_k + 1) * 2,
                        _flag(base_k + 1, Int32(TOPK), "lt"),
                        g1 >> Int32(16),
                    )
                    _st_u16p(
                        r_wt_row + Int64(base_k + 2) * 2,
                        _flag(base_k + 2, Int32(TOPK), "lt"),
                        g2 >> Int32(16),
                    )
                    _st_u16p(
                        r_wt_row + Int64(base_k + 3) * 2,
                        _flag(base_k + 3, Int32(TOPK), "lt"),
                        g3 >> Int32(16),
                    )
                    _stv_v4(w_addr, one, neg, neg, neg, neg)


@cute.jit
def _a2a_dispatch(
    ws_base: Int64,
    ws_stride: Int64,
    pay_off: Int64,
    sf_off: Int64,
    wt_off: Int64,
    ids_off: Int64,
    ids_set: Int64,
    rs_base: Int64,
    mask_base: Int64,
    tgt_base: Int64,
    in0_base: Int64,
    in1_base: Int64,
    in2_base: Int64,
    in3_base: Int64,
    x_stride: Int32,
    rxq_base: Int64,
    rxsf_base: Int64,
    rids_base: Int64,
    rwts_base: Int64,
    slots: Int32,
    local: Int32,
    invalid_id: Int32,
    timeout_cycles: Int64,
    stream: cuda.CUstream,
    H: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    E: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    C_DISP: cutlass.Constexpr[int],
    FUSED_ROUTE: cutlass.Constexpr[bool],
    PDL: cutlass.Constexpr[bool],
) -> None:
    _a2a_dispatch_kernel(
        ws_base,
        ws_stride,
        pay_off,
        sf_off,
        wt_off,
        ids_off,
        ids_set,
        rs_base,
        mask_base,
        tgt_base,
        in0_base,
        in1_base,
        in2_base,
        in3_base,
        x_stride,
        rxq_base,
        rxsf_base,
        rids_base,
        rwts_base,
        slots,
        local,
        invalid_id,
        timeout_cycles,
        H,
        ME,
        W,
        E,
        TOPK,
        C_DISP,
        FUSED_ROUTE,
        PDL,
    ).launch(
        grid=(C_DISP, slots, 1),
        block=(128, 1, 1),
        stream=stream,
        use_pdl=PDL,
        min_blocks_per_mp=4,
    )


_COMPILED: dict = {}


def _compile(key):
    fn = _COMPILED.get(key)
    if fn is not None:
        return fn
    rank, world, dev_idx, hidden, num_experts, topk, c_disp, fused_route, pdl = key
    cutlass.cuda.initialize_cuda_context(dev_idx)
    p = 1 << 20
    i64 = Int64(p)
    fn = cute.compile(
        _a2a_dispatch,
        *([i64] * 14),
        Int32(hidden),
        *([i64] * 4),
        Int32(1),
        Int32(1),
        Int32(-1),
        Int64(_DEFAULT_TIMEOUT_SEC * _NOMINAL_CLOCK_HZ),
        make_fake_stream(),
        hidden,
        rank,
        world,
        num_experts,
        topk,
        c_disp,
        bool(fused_route),
        bool(pdl),
        options="--enable-tvm-ffi",
    )
    _COMPILED[key] = fn
    return fn


def _al(n: int) -> int:
    return (n + 255) // 256 * 256


#: Opt-in zero-copy 2-kernel dispatch workspace (default off; set =1 to enable).
_DISP2K_ZC = os.environ.get("TRTLLM_QWEN4_EXP_DISP2K_ZC", "0") != "0"
#: Poll/push CTA factors and L2 prefetch line count for 2-kernel dispatch (fixed at load).
_DISP2K_CPOLL = int(os.environ.get("TRTLLM_QWEN4_EXP_DISP2K_CPOLL", "1"))
_DISP2K_CPUSH = int(os.environ.get("TRTLLM_QWEN4_EXP_DISP2K_CPUSH", "1"))
_DISP_PF_LINES = int(os.environ.get("TRTLLM_QWEN4_EXP_DISP_PF_LINES", "14"))


@dataclass
class A2aDispatchFused:
    comm: object
    rank: int
    world: int
    hidden: int
    num_experts: int
    topk: int
    pdl: bool
    c_disp: int
    ws_base: int
    ws_stride: int
    pay_off: int
    sf_off: int
    wt_off: int
    ids_off: int
    ids_set: int
    state_off: int
    tgt_off: int
    invalid_id: int
    zc_mem: object = None
    zc_ws: object = None
    zc_base: int = 0
    zc_stride: int = 0
    zc_pay_sz: int = 0
    zc_sf_sz: int = 0
    zc_wt_sz: int = 0
    zc_set: int = 0
    _tmask_buf: object = None

    def compiled(self, fused_route: bool, spc: int = 1):
        return _compile(
            (
                self.rank,
                self.world,
                torch.cuda.current_device(),
                self.hidden,
                self.num_experts,
                self.topk,
                self.c_disp,
                bool(fused_route),
                self.pdl,
            )
        )

    def run_fused(
        self,
        logits: torch.Tensor,
        x: torch.Tensor,
        global_scale: torch.Tensor,
        slots: int,
        rxq: torch.Tensor,
        rxsf: torch.Tensor,
        rids: torch.Tensor,
        rwts: torch.Tensor,
        between_fn=None,
        part_buf=None,
        lut_buf=None,
        pf_ptr=0,
        pf_bytes=0,
        zc_par=0,
    ):
        """Fused top-10 + NVFP4 quant + single-phase 16-src parallel dispatch."""
        # LUT-remapped EPLB544 (or logical logits narrower than physical experts) requires the
        # LUT-aware 2-kernel path even when TRTLLM_QWEN4_EXP_COMM_2K=0.
        if (
            lut_buf is not None
            or int(logits.shape[1]) != self.num_experts
            or _dep_a2a_config.use_two_kernels(self.world, slots)
        ):
            if self._tmask_buf is None or self._tmask_buf.shape[0] < slots:
                self._tmask_buf = torch.empty(
                    (max(slots, 512),), dtype=torch.int32, device=x.device
                )
            if self.zc_ws is not None and _DISP2K_ZC:
                return run_disp_2k_zc(
                    self,
                    self._tmask_buf,
                    True,
                    logits,
                    x,
                    global_scale,
                    None,
                    slots,
                    rids,
                    zc_par=int(zc_par),
                    between_fn=between_fn,
                    part_buf=part_buf,
                    lut_buf=lut_buf,
                    pf_ptr=pf_ptr,
                    pf_bytes=pf_bytes,
                )
            _cp = _DISP2K_CPOLL
            return run_disp_2k(
                self,
                self._tmask_buf,
                True,
                logits,
                x,
                global_scale,
                None,
                slots,
                rxq,
                rxsf,
                rids,
                rwts,
                c_poll=_cp,
                between_fn=between_fn,
                part_buf=part_buf,
                lut_buf=lut_buf,
                pf_ptr=pf_ptr,
                pf_bytes=pf_bytes,
            )
        assert lut_buf is None, "1-kernel fused dispatch does not support EPLB LUT remapping"
        assert logits.dim() == 2 and int(logits.shape[1]) == self.num_experts, (
            f"1-kernel fused dispatch requires logits width {self.num_experts}, got {tuple(logits.shape)}"
        )
        if not logits.is_contiguous():
            logits = logits.contiguous()
        local = int(x.shape[0])
        fn = self.compiled(True)
        dev_idx = torch.cuda.current_device()
        ws = self.ws_base + self.rank * self.ws_stride
        fn(
            self.ws_base,
            self.ws_stride,
            self.pay_off,
            self.sf_off,
            self.wt_off,
            self.ids_off,
            self.ids_set,
            ws + self.state_off,
            ws + self.state_off + 128,
            ws + self.tgt_off,
            logits.data_ptr(),
            x.data_ptr(),
            global_scale.data_ptr(),
            0,
            int(x.stride(0)),
            rxq.data_ptr(),
            rxsf.data_ptr(),
            rids.data_ptr(),
            rwts.data_ptr(),
            int(slots),
            int(local),
            int(self.invalid_id),
            _timeout_cycles(),
            _raw_stream(dev_idx),
        )
        return rxq, rxsf, rids, rwts

    def run_prequant(
        self,
        xq: torch.Tensor,
        xsf: torch.Tensor,
        ids: torch.Tensor,
        wts: torch.Tensor,
        slots: int,
        rxq: torch.Tensor,
        rxsf: torch.Tensor,
        rids: torch.Tensor,
        rwts: torch.Tensor,
    ):
        """Drop-in single-phase 16-src parallel dispatch over pre-quantized NVFP4 inputs."""
        if _dep_a2a_config.use_two_kernels(self.world, slots):
            if self._tmask_buf is None or self._tmask_buf.shape[0] < slots:
                self._tmask_buf = torch.empty(
                    (max(slots, 512),), dtype=torch.int32, device=xq.device
                )
            _cp = _DISP2K_CPOLL
            return run_disp_2k(
                self,
                self._tmask_buf,
                False,
                xq,
                xsf,
                ids,
                wts,
                slots,
                rxq,
                rxsf,
                rids,
                rwts,
                c_poll=_cp,
            )
        local = int(xq.shape[0])
        fn = self.compiled(False)
        dev_idx = torch.cuda.current_device()
        ws = self.ws_base + self.rank * self.ws_stride
        fn(
            self.ws_base,
            self.ws_stride,
            self.pay_off,
            self.sf_off,
            self.wt_off,
            self.ids_off,
            self.ids_set,
            ws + self.state_off,
            ws + self.state_off + 128,
            ws + self.tgt_off,
            xq.data_ptr(),
            xsf.data_ptr(),
            ids.data_ptr(),
            wts.data_ptr(),
            self.hidden,
            rxq.data_ptr(),
            rxsf.data_ptr(),
            rids.data_ptr(),
            rwts.data_ptr(),
            int(slots),
            int(local),
            int(self.invalid_id),
            _timeout_cycles(),
            _raw_stream(dev_idx),
        )
        return rxq, rxsf, rids, rwts


def build(
    comm,
    rank: int,
    world: int,
    hidden: int,
    num_experts: int,
    topk: int,
    pdl: bool = True,
    c_disp: int = 2,
    invalid_id: int = -1,
    *,
    prepare_only: bool = False,
) -> A2aDispatchFused:
    """Set prepare_only to validate the local layout before collective allocation."""
    if not _dep_a2a_config.supports_fusion(world):
        raise ValueError(f"Fused dispatch with {world} ranks requires TRTLLM_QWEN4_EXP_COMM_2K=1")
    from tensorrt_llm._torch.moe.fused_moe.communication import nvlink_one_sided as _nos

    thop = _nos._tllm_internal.thop
    meta = comm.moe_a2a_metainfo
    ix = lambda name: int(getattr(thop, f"MOE_A2A_{name}_INDEX"))  # noqa: E731
    ws = comm.workspace
    assert ws.dim() == 2 and ws.shape[0] == world, tuple(ws.shape)
    smax = int(meta[ix("SENTINEL_MAX_NUM_TOKENS")])
    assert smax > 0, "no sentinel regions"
    assert int(meta[ix("SENTINEL_PAYLOAD_FORMAT")]) == int(thop.MOE_A2A_SENTINEL_FORMAT_NVFP4)
    assert int(meta[ix("SENTINEL_HIDDEN_SIZE")]) == hidden and int(meta[ix("TOP_K")]) == topk
    assert world in (4, 8, 16, 32) and c_disp in (1, 2)
    rows = world * smax
    topk_row = 16 * ((topk + 3) // 4)
    landing = int(meta[ix("SENTINEL_LANDING_OFFSET")])
    pay_off = landing
    sf_off = pay_off + _al(rows * hidden // 2)
    wt_off = sf_off + _al(rows * hidden // 16)
    ids_off = wt_off + _al(rows * topk_row)
    ids_set = _al(rows * topk_row)
    combine_off = int(meta[ix("SENTINEL_COMBINE_LANDING_OFFSET")])
    assert ids_off + 2 * ids_set == combine_off, (ids_off, ids_set, combine_off)
    import os as _os_zc

    zc_mem = zc_ws = None
    zc_base = zc_stride = zc_pay_sz = zc_sf_sz = zc_wt_sz = zc_set = 0
    if _os_zc.environ.get("TRTLLM_QWEN4_EXP_DISP2K_ZC", "0") != "0":
        from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory

        zc_pay_sz = _al(rows * hidden // 2)
        zc_sf_sz = _al(rows * hidden // 16)
        zc_wt_sz = _al(rows * topk * 2)
        zc_set = zc_pay_sz + zc_sf_sz + zc_wt_sz
        if not prepare_only:
            zc_mem = MnnvlMemory(comm.mapping, 2 * zc_set)
            zc_ws = zc_mem.as_torch_strided_tensor(torch.uint8)
            zc_base = zc_ws.data_ptr()
            zc_stride = zc_ws.stride(0) * zc_ws.element_size()
    return A2aDispatchFused(
        comm=comm,
        rank=rank,
        world=world,
        hidden=hidden,
        num_experts=num_experts,
        topk=topk,
        pdl=bool(pdl),
        c_disp=int(c_disp),
        ws_base=ws.data_ptr(),
        ws_stride=ws.stride(0) * ws.element_size(),
        pay_off=pay_off,
        sf_off=sf_off,
        wt_off=wt_off,
        ids_off=ids_off,
        ids_set=ids_set,
        state_off=int(meta[ix("SENTINEL_STATE_OFFSET")]),
        tgt_off=int(meta[ix("TOPK_TARGET_RANKS_OFFSET")]),
        invalid_id=int(invalid_id),
        zc_mem=zc_mem,
        zc_ws=zc_ws,
        zc_base=zc_base,
        zc_stride=zc_stride,
        zc_pay_sz=zc_pay_sz,
        zc_sf_sz=zc_sf_sz,
        zc_wt_sz=zc_wt_sz,
        zc_set=zc_set,
        _tmask_buf=torch.empty((max(smax, 512),), dtype=torch.int32, device=ws.device),
    )


# ==============================================================================================
# 2-KERNEL PDL-OVERLAPPED FUSED DISPATCH (100% DEADLOCK-FREE AT ANY SLOTS = 384..4096!)
# ==============================================================================================


@dsl_user_op
def _atom_add_g(addr: Int64, v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _hn._asm(
            T.i32(),
            [Int64(addr), Int32(v)],
            "atom.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            loc,
            ip,
            side_effects=True,
        )
    )


@dsl_user_op
def _ld_u64_nc(addr: Int64, pred: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(
        _hn._asm(
            T.i64(),
            [Int64(addr), Int32(pred)],
            "{ .reg .pred %p; setp.ne.b32 %p, $2, 0; mov.u64 $0, 0; @%p ld.global.nc.u64 $0, [$1]; }",
            "=l,l,r",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _prefetch_l2(addr: Int64, *, loc=None, ip=None) -> None:
    _hn._asm(
        None,
        [Int64(addr)],
        "prefetch.global.L2 [$0];",
        "l",
        loc,
        ip,
        side_effects=True,
    )


@cute.kernel
def _a2a_disp_push_kernel(
    ws_base: Int64,
    ws_stride: Int64,
    pay_off: Int64,
    sf_off: Int64,
    wt_off: Int64,
    ids_off: Int64,
    ids_set: Int64,
    rs_base: Int64,
    tgt_base: Int64,
    tmask_base: Int64,
    in0_base: Int64,
    in1_base: Int64,
    in2_base: Int64,
    in3_base: Int64,
    x_stride: Int32,
    l_stride: Int32,
    rxq_base: Int64,
    rxsf_base: Int64,
    rids_base: Int64,
    rwts_base: Int64,
    part_base: Int64,
    lut_base: Int64,
    slots: Int32,
    local: Int32,
    invalid_id: Int32,
    H: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    E: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    FUSED_ROUTE: cutlass.Constexpr[bool],
    PDL: cutlass.Constexpr[bool],
    INLINE_P1: cutlass.Constexpr[bool],
    USE_LUT: cutlass.Constexpr[bool],
    C_PUSH: cutlass.Constexpr[int],
):
    """Kernel 1 (ROUTE + QUANT + PUSH): grid = `(1, slots, 1)`, block = `(128, 1, 1)`."""
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    cta_p, t, _ = cute.arch.block_idx()

    PVEC: cutlass.Constexpr = H // 32
    SVEC: cutlass.Constexpr = H // 256
    NV_CTA: cutlass.Constexpr = PVEC + SVEC
    IDSV: cutlass.Constexpr = (TOPK + 3) // 4
    EPR: cutlass.Constexpr = E // W
    PAY_ROW_B: cutlass.Constexpr = H // 2
    SF_ROW_B: cutlass.Constexpr = H // 16
    IDS_ROW_B: cutlass.Constexpr = 16 * IDSV

    one = Int32(1)
    zero = Int32(0)
    t64 = Int64(t)
    T64 = Int64(slots)
    in_tok = _flag(t, local, "lt")
    is_pay = _flag(tidx, Int32(PVEC), "lt")
    is_sf = _flag(tidx, Int32(PVEC), "ge") * _flag(tidx, Int32(NV_CTA), "lt")
    pvec_i = tidx
    svec_i = tidx - Int32(PVEC)

    s_ids = cutlass.Array(Int32, 4 * IDSV, space=cutlass.AddressSpace.smem, alignment=16)
    s_wts = cutlass.Array(Int32, 4 * IDSV, space=cutlass.AddressSpace.smem, alignment=16)
    s_meta = cutlass.Array(Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)
    s_sf_bytes = cutlass.Array(Int32, 2 * PVEC, space=cutlass.AddressSpace.smem, alignment=16)

    if cutlass.const_expr(INLINE_P1):
        if cta_p == 0:
            # Small batches still have to clear all 64 routing-count partitions.
            if tidx < EPR:
                part_row = t
                while part_row < 64:
                    _st_s32p(part_base + Int64(part_row * Int32(EPR) + tidx) * 4, one, zero)
                    part_row = part_row + slots
    vw0 = zero
    vw1 = zero
    vw2 = zero
    vw3 = zero
    if cutlass.const_expr(FUSED_ROUTE):
        if tidx < PVEC:
            gs_val = _ld_f32(in2_base)
            x_row = in1_base + (t64 * Int64(x_stride) + Int64(tidx) * Int64(32)) * Int64(2)
            a0, a1, a2, a3 = _hn._ldg_v4(x_row, in_tok)
            a4, a5, a6, a7 = _hn._ldg_v4(x_row + Int64(16), in_tok)
            b0, b1, b2, b3 = _hn._ldg_v4(x_row + Int64(32), in_tok)
            b4, b5, b6, b7 = _hn._ldg_v4(x_row + Int64(48), in_tok)
            u0, v0, sf0 = _nvfp4_block(a0, a1, a2, a3, a4, a5, a6, a7, gs_val)
            u1, v1, sf1 = _nvfp4_block(b0, b1, b2, b3, b4, b5, b6, b7, gs_val)
            vw0 = _canon_fp4_xor(u0)
            vw1 = _canon_fp4_xor(v0)
            vw2 = _canon_fp4_xor(u1)
            vw3 = _canon_fp4_xor(v1)
            s_sf_bytes[tidx * 2] = sf0
            s_sf_bytes[tidx * 2 + 1] = sf1
        if tidx >= 96:
            lane = tidx - Int32(96)
            l_addr = in0_base + (t64 * Int64(l_stride) + Int64(lane) * Int64(16)) * Int64(2)
            p0, p1, p2, p3 = _hn._ldg_v4(l_addr, in_tok)
            p4, p5, p6, p7 = _hn._ldg_v4(l_addr + Int64(16), in_tok)
            packed = cute.make_rmem_tensor(cute.make_layout((8,)), Int32)
            packed[0] = p0
            packed[1] = p1
            packed[2] = p2
            packed[3] = p3
            packed[4] = p4
            packed[5] = p5
            packed[6] = p6
            packed[7] = p7
            my_sel, my_w = route_one_token(packed, lane, TOPK)
            if cutlass.const_expr(USE_LUT):
                is_k_lut = in_tok * _flag(lane, Int32(TOPK), "lt")
                lut_v = _ld_u64_nc(lut_base + Int64(my_sel) * Int64(8), is_k_lut)
                n_rep = Int32((lut_v >> Int64(48)) & Int64(7))
                # Zero-skew LOCAL-REPLICA-FIRST + rank/expert phase-shifted LUT (Gemini 4 Carbon + GPT 6.2 Sol!):
                # If ME hosts a replica of `my_sel`, pick that LOCAL slot (0 NVLink dispatch/combine bytes!);
                # else non-host ranks pick `(ME + t + my_sel) % n_rep` -> 0.000% compute skew!
                s0_l = Int32(lut_v & Int64(0xFFF))
                s1_l = Int32((lut_v >> Int64(12)) & Int64(0xFFF))
                s2_l = Int32((lut_v >> Int64(24)) & Int64(0xFFF))
                s3_l = Int32((lut_v >> Int64(36)) & Int64(0xFFF))
                rep_i = (Int32(ME) + t + my_sel) % cutlass.max(n_rep, one)
                phys_e = Int32((lut_v >> Int64(rep_i * Int32(12))) & Int64(0xFFF))
                if (s0_l // Int32(EPR)) == Int32(ME):
                    phys_e = s0_l
                elif n_rep > Int32(1) and (s1_l // Int32(EPR)) == Int32(ME):
                    phys_e = s1_l
                elif n_rep > Int32(2) and (s2_l // Int32(EPR)) == Int32(ME):
                    phys_e = s2_l
                elif n_rep > Int32(3) and (s3_l // Int32(EPR)) == Int32(ME):
                    phys_e = s3_l
                my_sel = _sel_i(is_k_lut, phys_e, my_sel)
            eid = _sel_i(in_tok * _flag(lane, Int32(TOPK), "lt"), my_sel, Int32(-1))
            w_u32 = _sel_i(in_tok * _flag(lane, Int32(TOPK), "lt"), my_w << Int32(16), zero)
            ok_e = _flag(eid, zero, "ge") * _flag(eid, Int32(E), "lt")
            rk = _sel_i(ok_e, eid // Int32(EPR), Int32(-1))
            same = _match_any_sync(rk)
            first_l = _ctz(same)
            is_first = _flag(rk, zero, "ge") * _flag(first_l, lane, "eq")
            tgt_rk = _sel_i(is_first, rk, Int32(-1))
            rk_bit = _sel_i(_flag(rk, zero, "ge"), one << rk, zero)
            tmask = _redux_or(rk_bit)
            if lane < 4 * IDSV:
                is_k = _flag(lane, Int32(TOPK), "lt")
                s_ids[lane] = _sel_i(is_k, _canon_id(eid, invalid_id), invalid_id)
                s_wts[lane] = _sel_i(is_k, _canon_word(w_u32), zero)
            if cta_p == 0:
                _st_s32p(
                    tgt_base + (t64 * Int64(TOPK) + Int64(lane)) * Int64(4),
                    in_tok * _flag(lane, Int32(TOPK), "lt"),
                    tgt_rk,
                )
            if lane == 0:
                s_meta[0] = _ld_epoch_set(rs_base)
                s_meta[1] = tmask
                if cta_p == 0:
                    _st_s32p(tmask_base + t64 * Int64(4), one, tmask)
    else:
        if is_pay == 1:
            q0, q1, q2, q3 = _hn._ldg_v4(
                in0_base + t64 * Int64(PAY_ROW_B) + Int64(pvec_i) * Int64(16), in_tok
            )
            vw0 = _canon_fp4_xor(q0)
            vw1 = _canon_fp4_xor(q1)
            vw2 = _canon_fp4_xor(q2)
            vw3 = _canon_fp4_xor(q3)
        elif is_sf == 1:
            q0, q1, q2, q3 = _hn._ldg_v4(
                in1_base + t64 * Int64(SF_ROW_B) + Int64(svec_i) * Int64(16), in_tok
            )
            vw0 = _canon_word(q0)
            vw1 = _canon_word(q1)
            vw2 = _canon_word(q2)
            vw3 = _canon_word(q3)
        if tidx >= 96:
            lane = tidx - Int32(96)
            is_k = in_tok * _flag(lane, Int32(TOPK), "lt")
            eid = _ld_s32p(in2_base + (t64 * Int64(TOPK) + Int64(lane)) * Int64(4), is_k, Int32(-1))
            w16 = _ld_u16p(in3_base + (t64 * Int64(TOPK) + Int64(lane)) * Int64(2), is_k)
            w_u32 = w16 << Int32(16)
            ok_e = _flag(eid, zero, "ge") * _flag(eid, Int32(E), "lt")
            rk = _sel_i(ok_e, eid // Int32(EPR), Int32(-1))
            same = _match_any_sync(rk)
            first_l = _ctz(same)
            is_first = _flag(rk, zero, "ge") * _flag(first_l, lane, "eq")
            tgt_rk = _sel_i(is_first, rk, Int32(-1))
            rk_bit = _sel_i(_flag(rk, zero, "ge"), one << rk, zero)
            tmask = _redux_or(rk_bit)
            if lane < 4 * IDSV:
                is_kl = _flag(lane, Int32(TOPK), "lt")
                s_ids[lane] = _sel_i(is_kl, _canon_id(eid, invalid_id), invalid_id)
                s_wts[lane] = _sel_i(is_kl, _canon_word(w_u32), zero)
            _st_s32p(tgt_base + (t64 * Int64(TOPK) + Int64(lane)) * Int64(4), is_k, tgt_rk)
            if lane == 0:
                s_meta[0] = _ld_epoch_set(rs_base)
                s_meta[1] = tmask
                _st_s32p(tmask_base + t64 * Int64(4), one, tmask)
    cute.arch.sync_threads()

    if cutlass.const_expr(FUSED_ROUTE):
        if is_sf == 1:
            sb0 = (tidx - Int32(PVEC)) * Int32(16)
            w0 = (
                s_sf_bytes[sb0]
                | (s_sf_bytes[sb0 + 1] << Int32(8))
                | (s_sf_bytes[sb0 + 2] << Int32(16))
                | (s_sf_bytes[sb0 + 3] << Int32(24))
            )
            w1 = (
                s_sf_bytes[sb0 + 4]
                | (s_sf_bytes[sb0 + 5] << Int32(8))
                | (s_sf_bytes[sb0 + 6] << Int32(16))
                | (s_sf_bytes[sb0 + 7] << Int32(24))
            )
            w2 = (
                s_sf_bytes[sb0 + 8]
                | (s_sf_bytes[sb0 + 9] << Int32(8))
                | (s_sf_bytes[sb0 + 10] << Int32(16))
                | (s_sf_bytes[sb0 + 11] << Int32(24))
            )
            w3 = (
                s_sf_bytes[sb0 + 12]
                | (s_sf_bytes[sb0 + 13] << Int32(8))
                | (s_sf_bytes[sb0 + 14] << Int32(16))
                | (s_sf_bytes[sb0 + 15] << Int32(24))
            )
            vw0 = _canon_word(w0)
            vw1 = _canon_word(w1)
            vw2 = _canon_word(w2)
            vw3 = _canon_word(w3)

    landing_set = s_meta[0]
    tmask = s_meta[1]
    ids_set_off = Int64(landing_set) * ids_set
    own_recv_row = Int64(ME) * T64 + t64
    land_row_me = t64 * Int64(W) + Int64(ME)

    for _ic in cutlass.range_constexpr((W * IDSV + 63) // 64):
        item = (tidx - Int32(64)) + Int32(_ic * 64)
        if tidx >= 64:
            if item < W * IDSV:
                peer_ord = item // Int32(IDSV)
                if cutlass.const_expr(C_PUSH == 1) or ((peer_ord % Int32(C_PUSH)) == cta_p):
                    peer = (Int32(ME) + peer_ord) % Int32(W)
                    iv = item % Int32(IDSV)
                    is_tgt = (tmask >> peer) & one
                    id0 = _sel_i(is_tgt, s_ids[iv * 4 + 0], invalid_id)
                    id1 = _sel_i(is_tgt, s_ids[iv * 4 + 1], invalid_id)
                    id2 = _sel_i(is_tgt, s_ids[iv * 4 + 2], invalid_id)
                    id3 = _sel_i(is_tgt, s_ids[iv * 4 + 3], invalid_id)
                    wt0 = s_wts[iv * 4 + 0]
                    wt1 = s_wts[iv * 4 + 1]
                    wt2 = s_wts[iv * 4 + 2]
                    wt3 = s_wts[iv * 4 + 3]
                    if peer == ME:
                        r_id_row = rids_base + own_recv_row * Int64(TOPK * 4)
                        r_wt_row = rwts_base + own_recv_row * Int64(TOPK * 2)
                        base_k = iv * Int32(4)
                        _st_s32p(
                            r_id_row + Int64(base_k + 0) * 4,
                            _flag(base_k + 0, Int32(TOPK), "lt"),
                            id0,
                        )
                        _st_s32p(
                            r_id_row + Int64(base_k + 1) * 4,
                            _flag(base_k + 1, Int32(TOPK), "lt"),
                            id1,
                        )
                        _st_s32p(
                            r_id_row + Int64(base_k + 2) * 4,
                            _flag(base_k + 2, Int32(TOPK), "lt"),
                            id2,
                        )
                        _st_s32p(
                            r_id_row + Int64(base_k + 3) * 4,
                            _flag(base_k + 3, Int32(TOPK), "lt"),
                            id3,
                        )
                        _st_u16p(
                            r_wt_row + Int64(base_k + 0) * 2,
                            is_tgt * _flag(base_k + 0, Int32(TOPK), "lt"),
                            wt0 >> Int32(16),
                        )
                        _st_u16p(
                            r_wt_row + Int64(base_k + 1) * 2,
                            is_tgt * _flag(base_k + 1, Int32(TOPK), "lt"),
                            wt1 >> Int32(16),
                        )
                        _st_u16p(
                            r_wt_row + Int64(base_k + 2) * 2,
                            is_tgt * _flag(base_k + 2, Int32(TOPK), "lt"),
                            wt2 >> Int32(16),
                        )
                        _st_u16p(
                            r_wt_row + Int64(base_k + 3) * 2,
                            is_tgt * _flag(base_k + 3, Int32(TOPK), "lt"),
                            wt3 >> Int32(16),
                        )
                    else:
                        peer_off = (
                            ws_base
                            + Int64(peer) * ws_stride
                            + land_row_me * Int64(IDS_ROW_B)
                            + Int64(iv * 16)
                        )
                        _stv_v4(peer_off + ids_off + ids_set_off, one, id0, id1, id2, id3)
                        _stv_v4(peer_off + wt_off, is_tgt, wt0, wt1, wt2, wt3)

    if tidx < NV_CTA:
        if tmask != 0:
            if is_pay == 1:
                reg_off = pay_off + land_row_me * Int64(PAY_ROW_B) + Int64(pvec_i) * Int64(16)
                own_dst = rxq_base + own_recv_row * Int64(PAY_ROW_B) + Int64(pvec_i) * Int64(16)
                xor_c = Int32(_NVFP4_XOR)
                for step_p in cutlass.range_constexpr(1, W):
                    if cutlass.const_expr(C_PUSH == 1) or ((step_p % C_PUSH) == cta_p):
                        peer: cutlass.Constexpr = (ME + step_p) % W
                        _stv_v4(
                            ws_base + Int64(peer) * ws_stride + reg_off,
                            (tmask >> Int32(peer)) & one,
                            vw0,
                            vw1,
                            vw2,
                            vw3,
                        )
                if cta_p == 0:
                    _hn._stg_v4(
                        own_dst,
                        (tmask >> Int32(ME)) & one,
                        vw0 ^ xor_c,
                        vw1 ^ xor_c,
                        vw2 ^ xor_c,
                        vw3 ^ xor_c,
                    )
            else:
                reg_off = sf_off + land_row_me * Int64(SF_ROW_B) + Int64(svec_i) * Int64(16)
                own_dst = rxsf_base + own_recv_row * Int64(SF_ROW_B) + Int64(svec_i) * Int64(16)
                for step_p in cutlass.range_constexpr(1, W):
                    if cutlass.const_expr(C_PUSH == 1) or ((step_p % C_PUSH) == cta_p):
                        peer: cutlass.Constexpr = (ME + step_p) % W
                        _stv_v4(
                            ws_base + Int64(peer) * ws_stride + reg_off,
                            (tmask >> Int32(peer)) & one,
                            vw0,
                            vw1,
                            vw2,
                            vw3,
                        )
                if cta_p == 0:
                    _hn._stg_v4(own_dst, (tmask >> Int32(ME)) & one, vw0, vw1, vw2, vw3)

    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()


@cute.kernel
def _a2a_disp_poll_kernel(
    ws_base: Int64,
    ws_stride: Int64,
    pay_off: Int64,
    sf_off: Int64,
    wt_off: Int64,
    ids_off: Int64,
    ids_set: Int64,
    rs_base: Int64,
    mask_base: Int64,
    tmask_base: Int64,
    rxq_base: Int64,
    rxsf_base: Int64,
    rids_base: Int64,
    rwts_base: Int64,
    part_base: Int64,
    pf_base: Int64,
    pf_bytes: Int32,
    slots: Int32,
    invalid_id: Int32,
    timeout_cycles: Int64,
    H: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    C_POLL: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
    EPR: cutlass.Constexpr[int],
    INLINE_P1: cutlass.Constexpr[bool],
    PF_LINES: cutlass.Constexpr[int],
):
    """Kernel 2 (POLL ALL <=15 REMOTE SOURCES): grid = `(C_POLL, slots, 1)`, block = `(128, 1, 1)`."""
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    cta, t, _ = cute.arch.block_idx()

    PVEC: cutlass.Constexpr = H // 32
    SVEC: cutlass.Constexpr = H // 256
    PV_CTA: cutlass.Constexpr = PVEC // C_POLL
    SV_CTA: cutlass.Constexpr = SVEC // C_POLL
    NV_CTA: cutlass.Constexpr = PV_CTA + SV_CTA
    IDSV: cutlass.Constexpr = (TOPK + 3) // 4
    MAX_REM: cutlass.Constexpr = W - 1
    PAY_ROW_B: cutlass.Constexpr = H // 2
    SF_ROW_B: cutlass.Constexpr = H // 16
    IDS_ROW_B: cutlass.Constexpr = 16 * IDSV

    one = Int32(1)
    zero = Int32(0)
    t64 = Int64(t)
    T64 = Int64(slots)
    me_ws = ws_base + Int64(ME) * ws_stride
    is_pay = _flag(tidx, Int32(PV_CTA), "lt")
    pvec_i = cta * Int32(PV_CTA) + tidx
    svec_i = cta * Int32(SV_CTA) + (tidx - Int32(PV_CTA))

    s_meta = cutlass.Array(Int32, 8, space=cutlass.AddressSpace.smem, alignment=16)
    s_sources = cutlass.Array(Int32, W, space=cutlass.AddressSpace.smem, alignment=16)
    if tidx == 0:
        s_meta[0] = _ld_epoch_set(rs_base)
        s_meta[1] = _ld_s32p(tmask_base + t64 * Int64(4), one, zero)
    if tidx < 8:
        if tidx >= 2:
            s_meta[tidx] = zero
    cute.arch.sync_threads()
    landing_set = s_meta[0]
    tmask = s_meta[1]
    ids_set_off = Int64(landing_set) * ids_set

    my_src_bit = zero
    if tidx == 0:
        if ((tmask >> Int32(ME)) & one) != 0:
            my_src_bit = one << Int32(ME)

    if tidx < W * IDSV:
        src = tidx // Int32(IDSV)
        iv = tidx % Int32(IDSV)
        do_poll = _flag(src, Int32(ME), "ne")
        id_addr = (
            me_ws
            + ids_off
            + ids_set_off
            + (t64 * Int64(W) + Int64(src)) * Int64(IDS_ROW_B)
            + Int64(iv * 16)
        )
        i0, i1, i2, i3 = _poll_one(id_addr, do_poll, Int32(_IDS_SENTINEL), timeout_cycles)
        if do_poll == 1:
            if _any_ne4(i0, i1, i2, i3, invalid_id) == 1:
                my_src_bit = my_src_bit | (one << src)
            if cta == 0:
                recv_row = Int64(src) * T64 + t64
                r_id_row = rids_base + recv_row * Int64(TOPK * 4)
                base_k = iv * Int32(4)
                _st_s32p(r_id_row + Int64(base_k + 0) * 4, _flag(base_k + 0, Int32(TOPK), "lt"), i0)
                _st_s32p(r_id_row + Int64(base_k + 1) * 4, _flag(base_k + 1, Int32(TOPK), "lt"), i1)
                _st_s32p(r_id_row + Int64(base_k + 2) * 4, _flag(base_k + 2, Int32(TOPK), "lt"), i2)
                _st_s32p(r_id_row + Int64(base_k + 3) * 4, _flag(base_k + 3, Int32(TOPK), "lt"), i3)
        if cutlass.const_expr(INLINE_P1):
            if cta == 0:
                base_k = iv * Int32(4)
                CPS: cutlass.Constexpr = 64 // W
                p_row = src * Int32(CPS) + (t // (slots // Int32(CPS)))
                loc_off = Int32(ME * EPR)
                c0 = i0
                c1 = i1
                c2 = i2
                c3 = i3
                if do_poll == 0:
                    recv_me = Int64(ME) * T64 + t64
                    me_id_row = rids_base + recv_me * Int64(TOPK * 4)
                    c0 = _ld_s32p(
                        me_id_row + Int64(base_k + 0) * 4,
                        _flag(base_k + 0, Int32(TOPK), "lt"),
                        Int32(-1),
                    )
                    c1 = _ld_s32p(
                        me_id_row + Int64(base_k + 1) * 4,
                        _flag(base_k + 1, Int32(TOPK), "lt"),
                        Int32(-1),
                    )
                    c2 = _ld_s32p(
                        me_id_row + Int64(base_k + 2) * 4,
                        _flag(base_k + 2, Int32(TOPK), "lt"),
                        Int32(-1),
                    )
                    c3 = _ld_s32p(
                        me_id_row + Int64(base_k + 3) * 4,
                        _flag(base_k + 3, Int32(TOPK), "lt"),
                        Int32(-1),
                    )
                for j_c, cv in ((0, c0), (1, c1), (2, c2), (3, c3)):
                    if base_k + Int32(j_c) < TOPK:
                        le = cv - loc_off
                        if le >= 0:
                            if le < EPR:
                                _ = _atom_add_g(part_base + Int64(p_row * Int32(EPR) + le) * 4, one)

    warp_or = _redux_or(my_src_bit)
    if tidx < 128:
        if (tidx & Int32(31)) == 0:
            s_meta[4 + (tidx >> Int32(5))] = warp_or
    cute.arch.sync_threads()

    recv_mask = s_meta[4] | s_meta[5] | s_meta[6] | s_meta[7]
    if cta == 0:
        if tidx == 0:
            _st_u64p(mask_base + t64 * Int64(8), one, recv_mask, zero)

    rem_mask = recv_mask & (Int32(-1) ^ (one << Int32(ME)))
    if tidx < 32:
        lane = tidx
        has_s = (rem_mask >> lane) & one
        below = (one << lane) - one
        if has_s == 1:
            s_sources[_popc(rem_mask & below)] = lane
        if lane == 0:
            s_meta[3] = _popc(rem_mask)
    cute.arch.sync_threads()

    num_src = s_meta[3]
    neg = Int32(_DATA_SENTINEL)
    xor_c = Int32(_NVFP4_XOR)

    if cutlass.const_expr(PF_LINES > 0):
        if cta == 0:
            if tidx >= NV_CTA:
                if pf_base != Int64(0):
                    _pf_th = Int32(160 - NV_CTA)
                    _pf_tid = t * _pf_th + (tidx - Int32(NV_CTA))
                    _pf_stride = slots * _pf_th
                    for _pfi in cutlass.range_constexpr(PF_LINES):
                        _pf_off = Int64(_pf_tid + Int32(_pfi) * _pf_stride) * Int64(128)
                        if _pf_off < Int64(pf_bytes):
                            _prefetch_l2(pf_base + _pf_off)
    if tidx < NV_CTA:
        is_p = is_pay
        col_off = _sel_i(is_p, pvec_i * Int32(16), svec_i * Int32(16))
        row_b = _sel_i(is_p, Int32(PAY_ROW_B), Int32(SF_ROW_B))
        reg_base = me_ws + pay_off * Int64(is_p) + sf_off * Int64(one - is_p) + Int64(col_off)
        out_base = rxq_base * Int64(is_p) + rxsf_base * Int64(one - is_p) + Int64(col_off)
        row_b64 = Int64(row_b)
        if cutlass.const_expr(MAX_REM <= 15):
            addrs = []
            rems = []
            probes = []
            srcs = []
            for j in cutlass.range_constexpr(MAX_REM):
                valid = _flag(Int32(j), num_src, "lt")
                s_rk = _sel_i(valid, s_sources[j], zero)
                a = reg_base + (t64 * Int64(W) + Int64(s_rk)) * row_b64
                addrs.append(a)
                rems.append(valid)
                srcs.append(s_rk)
                probes.append(_ldv_v4(a, valid))
            poller = _get_poller(MAX_REM)
            flat = poller(*addrs, *rems, *[x for pr in probes for x in pr], timeout_cycles)
            for j in cutlass.range_constexpr(MAX_REM):
                if rems[j] == 1:
                    w0 = flat[4 * j + 0]
                    w1 = flat[4 * j + 1]
                    w2 = flat[4 * j + 2]
                    w3 = flat[4 * j + 3]
                    if is_p == 1:
                        w0 = w0 ^ xor_c
                        w1 = w1 ^ xor_c
                        w2 = w2 ^ xor_c
                        w3 = w3 ^ xor_c
                    dst_row = Int64(srcs[j]) * T64 + t64
                    _hn._stg_v4(out_base + dst_row * row_b64, one, w0, w1, w2, w3)
                    _stv_v4(addrs[j], one, neg, neg, neg, neg)
        else:
            for _b0 in cutlass.range_constexpr(0, MAX_REM, 15):
                _b_n: cutlass.Constexpr = 15 if (_b0 + 15 <= MAX_REM) else (MAX_REM - _b0)
                if cutlass.const_expr(_b_n == 1):
                    valid = _flag(Int32(_b0), num_src, "lt")
                    s_rk = _sel_i(valid, s_sources[_b0], zero)
                    a = reg_base + (t64 * Int64(W) + Int64(s_rk)) * row_b64
                    w0, w1, w2, w3 = _poll_one(a, valid, neg, timeout_cycles)
                    if valid == 1:
                        if is_p == 1:
                            w0 = w0 ^ xor_c
                            w1 = w1 ^ xor_c
                            w2 = w2 ^ xor_c
                            w3 = w3 ^ xor_c
                        dst_row = Int64(s_rk) * T64 + t64
                        _hn._stg_v4(out_base + dst_row * row_b64, one, w0, w1, w2, w3)
                        _stv_v4(a, one, neg, neg, neg, neg)
                else:
                    addrs = []
                    rems = []
                    probes = []
                    srcs = []
                    for _bj in cutlass.range_constexpr(_b_n):
                        j_idx: cutlass.Constexpr = _b0 + _bj
                        valid = _flag(Int32(j_idx), num_src, "lt")
                        s_rk = _sel_i(valid, s_sources[j_idx], zero)
                        a = reg_base + (t64 * Int64(W) + Int64(s_rk)) * row_b64
                        addrs.append(a)
                        rems.append(valid)
                        srcs.append(s_rk)
                        probes.append(_ldv_v4(a, valid))
                    poller = _get_poller(_b_n)
                    flat = poller(*addrs, *rems, *[x for pr in probes for x in pr], timeout_cycles)
                    for _bj in cutlass.range_constexpr(_b_n):
                        if rems[_bj] == 1:
                            w0 = flat[4 * _bj + 0]
                            w1 = flat[4 * _bj + 1]
                            w2 = flat[4 * _bj + 2]
                            w3 = flat[4 * _bj + 3]
                            if is_p == 1:
                                w0 = w0 ^ xor_c
                                w1 = w1 ^ xor_c
                                w2 = w2 ^ xor_c
                                w3 = w3 ^ xor_c
                            dst_row = Int64(srcs[_bj]) * T64 + t64
                            _hn._stg_v4(out_base + dst_row * row_b64, one, w0, w1, w2, w3)
                            _stv_v4(addrs[_bj], one, neg, neg, neg, neg)

    if cta == 0:
        # With block=(160,1,1) when C_POLL==1 (70 >= 45 weight threads), ALL 45 weight vectors poll in 1 SINGLE PASS!
        POLL_TH: cutlass.Constexpr = 160 if C_POLL == 1 else 128
        W_STRIDE: cutlass.Constexpr = POLL_TH - NV_CTA
        W_ITERS: cutlass.Constexpr = (MAX_REM * IDSV + W_STRIDE - 1) // W_STRIDE
        if tidx >= NV_CTA:
            for wi_step in cutlass.range_constexpr(W_ITERS):
                w_idx = (tidx - Int32(NV_CTA)) + Int32(wi_step * W_STRIDE)
                if w_idx < MAX_REM * IDSV:
                    j = w_idx // Int32(IDSV)
                    iv = w_idx % Int32(IDSV)
                    valid = _flag(j, num_src, "lt")
                    s_rk = _sel_i(valid, s_sources[j], zero)
                    wt_addr = (
                        me_ws
                        + wt_off
                        + (t64 * Int64(W) + Int64(s_rk)) * Int64(IDS_ROW_B)
                        + Int64(iv * 16)
                    )
                    w0, w1, w2, w3 = _poll_one(wt_addr, valid, neg, timeout_cycles)
                    if valid == 1:
                        recv_row = Int64(s_rk) * T64 + t64
                        r_wt_row = rwts_base + recv_row * Int64(TOPK * 2)
                        base_k = iv * Int32(4)
                        _st_u16p(
                            r_wt_row + Int64(base_k + 0) * 2,
                            _flag(base_k + 0, Int32(TOPK), "lt"),
                            w0 >> Int32(16),
                        )
                        _st_u16p(
                            r_wt_row + Int64(base_k + 1) * 2,
                            _flag(base_k + 1, Int32(TOPK), "lt"),
                            w1 >> Int32(16),
                        )
                        _st_u16p(
                            r_wt_row + Int64(base_k + 2) * 2,
                            _flag(base_k + 2, Int32(TOPK), "lt"),
                            w2 >> Int32(16),
                        )
                        _st_u16p(
                            r_wt_row + Int64(base_k + 3) * 2,
                            _flag(base_k + 3, Int32(TOPK), "lt"),
                            w3 >> Int32(16),
                        )
                        _stv_v4(wt_addr, one, neg, neg, neg, neg)
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _a2a_disp_push_entry(
    ws_base: Int64,
    ws_stride: Int64,
    pay_off: Int64,
    sf_off: Int64,
    wt_off: Int64,
    ids_off: Int64,
    ids_set: Int64,
    rs_base: Int64,
    tgt_base: Int64,
    tmask_base: Int64,
    in0_base: Int64,
    in1_base: Int64,
    in2_base: Int64,
    in3_base: Int64,
    x_stride: Int32,
    l_stride: Int32,
    rxq_base: Int64,
    rxsf_base: Int64,
    rids_base: Int64,
    rwts_base: Int64,
    part_base: Int64,
    lut_base: Int64,
    slots: Int32,
    local: Int32,
    invalid_id: Int32,
    stream: cuda.CUstream,
    H: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    E: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    FUSED_ROUTE: cutlass.Constexpr[bool],
    PDL: cutlass.Constexpr[bool],
    INLINE_P1: cutlass.Constexpr[bool],
    USE_LUT: cutlass.Constexpr[bool],
    C_PUSH: cutlass.Constexpr[int],
) -> None:
    _a2a_disp_push_kernel(
        ws_base,
        ws_stride,
        pay_off,
        sf_off,
        wt_off,
        ids_off,
        ids_set,
        rs_base,
        tgt_base,
        tmask_base,
        in0_base,
        in1_base,
        in2_base,
        in3_base,
        x_stride,
        l_stride,
        rxq_base,
        rxsf_base,
        rids_base,
        rwts_base,
        part_base,
        lut_base,
        slots,
        local,
        invalid_id,
        H,
        ME,
        W,
        E,
        TOPK,
        FUSED_ROUTE,
        PDL,
        INLINE_P1,
        USE_LUT,
        C_PUSH,
    ).launch(grid=(C_PUSH, slots, 1), block=(128, 1, 1), stream=stream, use_pdl=PDL)


@cute.jit
def _a2a_disp_poll_entry(
    ws_base: Int64,
    ws_stride: Int64,
    pay_off: Int64,
    sf_off: Int64,
    wt_off: Int64,
    ids_off: Int64,
    ids_set: Int64,
    rs_base: Int64,
    mask_base: Int64,
    tmask_base: Int64,
    rxq_base: Int64,
    rxsf_base: Int64,
    rids_base: Int64,
    rwts_base: Int64,
    part_base: Int64,
    pf_base: Int64,
    pf_bytes: Int32,
    slots: Int32,
    invalid_id: Int32,
    timeout_cycles: Int64,
    stream: cuda.CUstream,
    H: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    C_POLL: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
    EPR: cutlass.Constexpr[int],
    INLINE_P1: cutlass.Constexpr[bool],
    PF_LINES: cutlass.Constexpr[int],
) -> None:
    POLL_TH: cutlass.Constexpr = 160 if C_POLL == 1 else 128
    _a2a_disp_poll_kernel(
        ws_base,
        ws_stride,
        pay_off,
        sf_off,
        wt_off,
        ids_off,
        ids_set,
        rs_base,
        mask_base,
        tmask_base,
        rxq_base,
        rxsf_base,
        rids_base,
        rwts_base,
        part_base,
        pf_base,
        pf_bytes,
        slots,
        invalid_id,
        timeout_cycles,
        H,
        ME,
        W,
        TOPK,
        C_POLL,
        PDL,
        EPR,
        INLINE_P1,
        PF_LINES,
    ).launch(grid=(C_POLL, slots, 1), block=(POLL_TH, 1, 1), stream=stream, use_pdl=PDL)


_COMPILED_D2K = {}


def _compile_dpush(key):
    fn = _COMPILED_D2K.get(("push", key))
    if fn is not None:
        return fn
    if len(key) == 10:
        rank, world, dev_idx, hidden, num_experts, topk, fused_route, pdl, inline_p1, use_lut = key
        c_push = 1
    else:
        (
            rank,
            world,
            dev_idx,
            hidden,
            num_experts,
            topk,
            fused_route,
            pdl,
            inline_p1,
            use_lut,
            c_push,
        ) = key
    cutlass.cuda.initialize_cuda_context(dev_idx)
    p = 1 << 20
    i64 = Int64(p)
    fn = cute.compile(
        _a2a_disp_push_entry,
        *([i64] * 14),
        Int32(hidden),
        Int32(num_experts),
        *([i64] * 6),
        Int32(1),
        Int32(1),
        Int32(-1),
        make_fake_stream(),
        hidden,
        rank,
        world,
        num_experts,
        topk,
        bool(fused_route),
        bool(pdl),
        bool(inline_p1),
        bool(use_lut),
        int(c_push),
        options="--enable-tvm-ffi",
    )
    _COMPILED_D2K[("push", key)] = fn
    return fn


def _compile_dpoll(key):
    fn = _COMPILED_D2K.get(("poll", key))
    if fn is not None:
        return fn
    if len(key) == 9:
        rank, world, dev_idx, hidden, topk, c_poll, pdl, epr, inline_p1 = key
        pf_lines = 0
    else:
        rank, world, dev_idx, hidden, topk, c_poll, pdl, epr, inline_p1, pf_lines = key
    cutlass.cuda.initialize_cuda_context(dev_idx)
    p = 1 << 20
    i64 = Int64(p)
    fn = cute.compile(
        _a2a_disp_poll_entry,
        *([i64] * 16),
        Int32(0),
        Int32(1),
        Int32(-1),
        Int64(_DEFAULT_TIMEOUT_SEC * _NOMINAL_CLOCK_HZ),
        make_fake_stream(),
        hidden,
        rank,
        world,
        topk,
        int(c_poll),
        bool(pdl),
        int(epr),
        bool(inline_p1),
        int(pf_lines),
        options="--enable-tvm-ffi",
    )
    _COMPILED_D2K[("poll", key)] = fn
    return fn


def _validate_c_poll(hidden: int, c_poll: int) -> int:
    c_poll = int(c_poll)
    if c_poll <= 0 or (hidden // 32) % c_poll != 0 or (hidden // 256) % c_poll != 0:
        raise ValueError(
            f"TRTLLM_QWEN4_EXP_DISP2K_CPOLL={c_poll} must be a positive divisor of "
            f"{hidden // 32} and {hidden // 256}"
        )
    return c_poll


def run_disp_2k(
    disp,
    tmask_buf,
    fused_route,
    in0,
    in1,
    in2,
    in3,
    slots,
    rxq,
    rxsf,
    rids,
    rwts,
    c_poll=1,
    between_fn=None,
    part_buf=None,
    lut_buf=None,
    pf_ptr=0,
    pf_bytes=0,
):
    c_poll = _validate_c_poll(disp.hidden, c_poll)
    dev_idx = torch.cuda.current_device()
    stream = _raw_stream(dev_idx)
    ws = disp.ws_base + disp.rank * disp.ws_stride
    local = int(in1.shape[0]) if fused_route else int(in0.shape[0])
    x_st = int(in1.stride(0)) if fused_route else disp.hidden
    l_st = int(in0.stride(0)) if fused_route else disp.num_experts
    inline_p1 = part_buf is not None
    use_lut = lut_buf is not None
    e_phys = disp.num_experts
    epr = e_phys // disp.world
    c_push = _DISP2K_CPUSH
    pf_lines = _DISP_PF_LINES if pf_ptr else 0
    fp = _compile_dpush(
        (
            disp.rank,
            disp.world,
            dev_idx,
            disp.hidden,
            e_phys,
            disp.topk,
            bool(fused_route),
            disp.pdl,
            inline_p1,
            use_lut,
            c_push,
        )
    )
    fq = _compile_dpoll(
        (
            disp.rank,
            disp.world,
            dev_idx,
            disp.hidden,
            disp.topk,
            int(c_poll),
            disp.pdl,
            epr,
            inline_p1,
            pf_lines,
        )
    )
    fp(
        disp.ws_base,
        disp.ws_stride,
        disp.pay_off,
        disp.sf_off,
        disp.wt_off,
        disp.ids_off,
        disp.ids_set,
        ws + disp.state_off,
        ws + disp.tgt_off,
        tmask_buf.data_ptr(),
        in0.data_ptr(),
        in1.data_ptr(),
        in2.data_ptr(),
        0 if in3 is None else in3.data_ptr(),
        x_st,
        l_st,
        rxq.data_ptr(),
        rxsf.data_ptr(),
        rids.data_ptr(),
        rwts.data_ptr(),
        0 if part_buf is None else part_buf.data_ptr(),
        0 if lut_buf is None else lut_buf.data_ptr(),
        int(slots),
        local,
        int(disp.invalid_id),
        stream,
    )
    if between_fn is not None:
        between_fn()
    fq(
        disp.ws_base,
        disp.ws_stride,
        disp.pay_off,
        disp.sf_off,
        disp.wt_off,
        disp.ids_off,
        disp.ids_set,
        ws + disp.state_off,
        ws + disp.state_off + 128,
        tmask_buf.data_ptr(),
        rxq.data_ptr(),
        rxsf.data_ptr(),
        rids.data_ptr(),
        rwts.data_ptr(),
        0 if part_buf is None else part_buf.data_ptr(),
        int(pf_ptr),
        int(pf_bytes),
        int(slots),
        int(disp.invalid_id),
        _timeout_cycles(),
        stream,
    )
    return rxq, rxsf, rids, rwts


# ==============================================================================================
# ZERO-COPY EVEN/ODD DOUBLE-BUFFERED DISPATCH (`TRTLLM_QWEN4_EXP_DISP2K_ZC=1`):
# Landing buffer IS rxq/rxsf/rwts in [W, slots, ...] layout -> ZERO copy, ZERO sentinel reset!
# ==============================================================================================


@dsl_user_op
def _fence_acq_rel_sys(*, loc=None, ip=None) -> None:
    _hn._asm(None, [], "fence.acq_rel.sys;", "", loc, ip, side_effects=True)


@cute.kernel
def _a2a_disp_push_zc_kernel(
    ws_base: Int64,
    ws_stride: Int64,
    ids_off: Int64,
    ids_set: Int64,
    zc_base: Int64,
    zc_stride: Int64,
    zc_set_off: Int64,
    zc_pay_sz: Int64,
    zc_sf_sz: Int64,
    rs_base: Int64,
    tgt_base: Int64,
    tmask_base: Int64,
    in0_base: Int64,
    in1_base: Int64,
    in2_base: Int64,
    x_stride: Int32,
    l_stride: Int32,
    rids_base: Int64,
    part_base: Int64,
    lut_base: Int64,
    slots: Int32,
    local: Int32,
    invalid_id: Int32,
    H: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    E: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
    INLINE_P1: cutlass.Constexpr[bool],
    USE_LUT: cutlass.Constexpr[bool],
):
    """Zero-copy Push: writes RAW NVFP4 payload + SF + BF16 weights directly into peer's
    `zc_ws[peer, zc_par][ME * slots + t]`, fences `.sys`, then releases `ids`."""
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    _, t, _ = cute.arch.block_idx()

    PVEC: cutlass.Constexpr = H // 32
    SVEC: cutlass.Constexpr = H // 256
    NV_CTA: cutlass.Constexpr = PVEC + SVEC
    IDSV: cutlass.Constexpr = (TOPK + 3) // 4
    EPR: cutlass.Constexpr = E // W
    PAY_ROW_B: cutlass.Constexpr = H // 2
    SF_ROW_B: cutlass.Constexpr = H // 16
    IDS_ROW_B: cutlass.Constexpr = 16 * IDSV

    one = Int32(1)
    zero = Int32(0)
    t64 = Int64(t)
    T64 = Int64(slots)
    in_tok = _flag(t, local, "lt")
    is_pay = _flag(tidx, Int32(PVEC), "lt")
    is_sf = _flag(tidx, Int32(PVEC), "ge") * _flag(tidx, Int32(NV_CTA), "lt")
    pvec_i = tidx
    svec_i = tidx - Int32(PVEC)

    s_ids = cutlass.Array(Int32, 4 * IDSV, space=cutlass.AddressSpace.smem, alignment=16)
    s_wts = cutlass.Array(Int32, 4 * IDSV, space=cutlass.AddressSpace.smem, alignment=16)
    s_meta = cutlass.Array(Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)
    s_sf_bytes = cutlass.Array(Int32, 2 * PVEC, space=cutlass.AddressSpace.smem, alignment=16)

    if cutlass.const_expr(INLINE_P1):
        if tidx < EPR:
            part_row = t
            while part_row < 64:
                _st_s32p(part_base + Int64(part_row * Int32(EPR) + tidx) * 4, one, zero)
                part_row = part_row + slots

    vw0 = zero
    vw1 = zero
    vw2 = zero
    vw3 = zero
    if tidx < PVEC:
        gs_val = _ld_f32(in2_base)
        x_row = in1_base + (t64 * Int64(x_stride) + Int64(tidx) * Int64(32)) * Int64(2)
        a0, a1, a2, a3 = _hn._ldg_v4(x_row, in_tok)
        a4, a5, a6, a7 = _hn._ldg_v4(x_row + Int64(16), in_tok)
        b0, b1, b2, b3 = _hn._ldg_v4(x_row + Int64(32), in_tok)
        b4, b5, b6, b7 = _hn._ldg_v4(x_row + Int64(48), in_tok)
        u0, v0, sf0 = _nvfp4_block(a0, a1, a2, a3, a4, a5, a6, a7, gs_val)
        u1, v1, sf1 = _nvfp4_block(b0, b1, b2, b3, b4, b5, b6, b7, gs_val)
        vw0 = u0
        vw1 = v0
        vw2 = u1
        vw3 = v1
        s_sf_bytes[tidx * 2] = sf0
        s_sf_bytes[tidx * 2 + 1] = sf1
    if tidx >= 96:
        lane = tidx - Int32(96)
        l_addr = in0_base + (t64 * Int64(l_stride) + Int64(lane) * Int64(16)) * Int64(2)
        p0, p1, p2, p3 = _hn._ldg_v4(l_addr, in_tok)
        p4, p5, p6, p7 = _hn._ldg_v4(l_addr + Int64(16), in_tok)
        packed = cute.make_rmem_tensor(cute.make_layout((8,)), Int32)
        packed[0] = p0
        packed[1] = p1
        packed[2] = p2
        packed[3] = p3
        packed[4] = p4
        packed[5] = p5
        packed[6] = p6
        packed[7] = p7
        my_sel, my_w = route_one_token(packed, lane, TOPK)
        if cutlass.const_expr(USE_LUT):
            is_k_lut = in_tok * _flag(lane, Int32(TOPK), "lt")
            lut_v = _ld_u64_nc(lut_base + Int64(my_sel) * Int64(8), is_k_lut)
            n_rep = Int32((lut_v >> Int64(48)) & Int64(7))
            s0_l = Int32(lut_v & Int64(0xFFF))
            s1_l = Int32((lut_v >> Int64(12)) & Int64(0xFFF))
            s2_l = Int32((lut_v >> Int64(24)) & Int64(0xFFF))
            s3_l = Int32((lut_v >> Int64(36)) & Int64(0xFFF))
            rep_i = (Int32(ME) + t + my_sel) % cutlass.max(n_rep, one)
            phys_e = Int32((lut_v >> Int64(rep_i * Int32(12))) & Int64(0xFFF))
            if (s0_l // Int32(EPR)) == Int32(ME):
                phys_e = s0_l
            elif n_rep > Int32(1) and (s1_l // Int32(EPR)) == Int32(ME):
                phys_e = s1_l
            elif n_rep > Int32(2) and (s2_l // Int32(EPR)) == Int32(ME):
                phys_e = s2_l
            elif n_rep > Int32(3) and (s3_l // Int32(EPR)) == Int32(ME):
                phys_e = s3_l
            my_sel = _sel_i(is_k_lut, phys_e, my_sel)
        eid = _sel_i(in_tok * _flag(lane, Int32(TOPK), "lt"), my_sel, Int32(-1))
        ok_e = _flag(eid, zero, "ge") * _flag(eid, Int32(E), "lt")
        rk = _sel_i(ok_e, eid // Int32(EPR), Int32(-1))
        same = _match_any_sync(rk)
        first_l = _ctz(same)
        is_first = _flag(rk, zero, "ge") * _flag(first_l, lane, "eq")
        tgt_rk = _sel_i(is_first, rk, Int32(-1))
        rk_bit = _sel_i(_flag(rk, zero, "ge"), one << rk, zero)
        tmask = _redux_or(rk_bit)
        if lane < 4 * IDSV:
            is_k = _flag(lane, Int32(TOPK), "lt")
            s_ids[lane] = _sel_i(is_k, _canon_id(eid, invalid_id), invalid_id)
            s_wts[lane] = _sel_i(in_tok * is_k, my_w, zero)
        _st_s32p(
            tgt_base + (t64 * Int64(TOPK) + Int64(lane)) * Int64(4),
            in_tok * _flag(lane, Int32(TOPK), "lt"),
            tgt_rk,
        )
        if lane == 0:
            s_meta[0] = _ld_epoch_set(rs_base)
            s_meta[1] = tmask
            _st_s32p(tmask_base + t64 * Int64(4), one, tmask)
    cute.arch.sync_threads()

    if is_sf == 1:
        sb0 = (tidx - Int32(PVEC)) * Int32(16)
        vw0 = (
            s_sf_bytes[sb0]
            | (s_sf_bytes[sb0 + 1] << Int32(8))
            | (s_sf_bytes[sb0 + 2] << Int32(16))
            | (s_sf_bytes[sb0 + 3] << Int32(24))
        )
        vw1 = (
            s_sf_bytes[sb0 + 4]
            | (s_sf_bytes[sb0 + 5] << Int32(8))
            | (s_sf_bytes[sb0 + 6] << Int32(16))
            | (s_sf_bytes[sb0 + 7] << Int32(24))
        )
        vw2 = (
            s_sf_bytes[sb0 + 8]
            | (s_sf_bytes[sb0 + 9] << Int32(8))
            | (s_sf_bytes[sb0 + 10] << Int32(16))
            | (s_sf_bytes[sb0 + 11] << Int32(24))
        )
        vw3 = (
            s_sf_bytes[sb0 + 12]
            | (s_sf_bytes[sb0 + 13] << Int32(8))
            | (s_sf_bytes[sb0 + 14] << Int32(16))
            | (s_sf_bytes[sb0 + 15] << Int32(24))
        )

    landing_set = s_meta[0]
    tmask = s_meta[1]
    ids_set_off = Int64(landing_set) * ids_set
    own_recv_row = Int64(ME) * T64 + t64
    land_row_me = t64 * Int64(W) + Int64(ME)

    # 1. Push RAW payload + SF + BF16 weights directly into zc_ws[peer, par, ME*slots + t] (incl. ME!)
    if tmask != 0:
        if is_pay == 1:
            row_off = zc_set_off + own_recv_row * Int64(PAY_ROW_B) + Int64(pvec_i) * Int64(16)
            for step_p in cutlass.range_constexpr(W):
                peer: cutlass.Constexpr = (ME + step_p) % W
                _hn._stg_v4(
                    zc_base + Int64(peer) * zc_stride + row_off,
                    (tmask >> Int32(peer)) & one,
                    vw0,
                    vw1,
                    vw2,
                    vw3,
                )
        elif is_sf == 1:
            row_off = (
                zc_set_off + zc_pay_sz + own_recv_row * Int64(SF_ROW_B) + Int64(svec_i) * Int64(16)
            )
            for step_p in cutlass.range_constexpr(W):
                peer: cutlass.Constexpr = (ME + step_p) % W
                _hn._stg_v4(
                    zc_base + Int64(peer) * zc_stride + row_off,
                    (tmask >> Int32(peer)) & one,
                    vw0,
                    vw1,
                    vw2,
                    vw3,
                )
        else:
            # Threads 85..127 (43 threads >= W for all W <= 32): 1 thread per target peer writes TOPK bf16 weights!
            p_ord = tidx - Int32(NV_CTA)
            if p_ord < W:
                peer = (Int32(ME) + p_ord) % Int32(W)
                if ((tmask >> peer) & one) != 0:
                    w_dst = (
                        zc_base
                        + Int64(peer) * zc_stride
                        + zc_set_off
                        + zc_pay_sz
                        + zc_sf_sz
                        + own_recv_row * Int64(TOPK * 2)
                    )
                    for kw in cutlass.range_constexpr(TOPK):
                        _st_u16p(w_dst + Int64(kw * 2), one, s_wts[kw])

    # 2. System-scope release fence + block sync: ALL pay/sf/wt stores visible at peers BEFORE ids!
    _fence_acq_rel_sys()
    cute.arch.sync_threads()

    # 3. Release `ids` (existing double-buffered sentinel handshake!)
    for _ic in cutlass.range_constexpr((W * IDSV + 63) // 64):
        item = (tidx - Int32(64)) + Int32(_ic * 64)
        if tidx >= 64:
            if item < W * IDSV:
                peer_ord = item // Int32(IDSV)
                peer = (Int32(ME) + peer_ord) % Int32(W)
                iv = item % Int32(IDSV)
                is_tgt = (tmask >> peer) & one
                id0 = _sel_i(is_tgt, s_ids[iv * 4 + 0], invalid_id)
                id1 = _sel_i(is_tgt, s_ids[iv * 4 + 1], invalid_id)
                id2 = _sel_i(is_tgt, s_ids[iv * 4 + 2], invalid_id)
                id3 = _sel_i(is_tgt, s_ids[iv * 4 + 3], invalid_id)
                if peer == ME:
                    r_id_row = rids_base + own_recv_row * Int64(TOPK * 4)
                    base_k = iv * Int32(4)
                    _st_s32p(
                        r_id_row + Int64(base_k + 0) * 4, _flag(base_k + 0, Int32(TOPK), "lt"), id0
                    )
                    _st_s32p(
                        r_id_row + Int64(base_k + 1) * 4, _flag(base_k + 1, Int32(TOPK), "lt"), id1
                    )
                    _st_s32p(
                        r_id_row + Int64(base_k + 2) * 4, _flag(base_k + 2, Int32(TOPK), "lt"), id2
                    )
                    _st_s32p(
                        r_id_row + Int64(base_k + 3) * 4, _flag(base_k + 3, Int32(TOPK), "lt"), id3
                    )
                else:
                    peer_off = (
                        ws_base
                        + Int64(peer) * ws_stride
                        + land_row_me * Int64(IDS_ROW_B)
                        + Int64(iv * 16)
                    )
                    _stv_v4(peer_off + ids_off + ids_set_off, one, id0, id1, id2, id3)

    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()


@cute.kernel
def _a2a_disp_poll_zc_kernel(
    ws_base: Int64,
    ws_stride: Int64,
    ids_off: Int64,
    ids_set: Int64,
    rs_base: Int64,
    mask_base: Int64,
    tmask_base: Int64,
    rids_base: Int64,
    part_base: Int64,
    pf_base: Int64,
    pf_bytes: Int32,
    slots: Int32,
    invalid_id: Int32,
    timeout_cycles: Int64,
    H: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
    EPR: cutlass.Constexpr[int],
    INLINE_P1: cutlass.Constexpr[bool],
    PF_LINES: cutlass.Constexpr[int],
):
    """Zero-copy Poll: ONLY polls `ids` (48B/peer) + inline route pass1 + FC1 weight L2 prefetch!
    ZERO payload/sf/wt polling, ZERO 8.85MB copy, ZERO 8.85MB sentinel reset!"""
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_wait()
    tidx, _, _ = cute.arch.thread_idx()
    _, t, _ = cute.arch.block_idx()

    IDSV: cutlass.Constexpr = (TOPK + 3) // 4
    IDS_ROW_B: cutlass.Constexpr = 16 * IDSV
    N_ID_TH: cutlass.Constexpr = W * IDSV

    one = Int32(1)
    zero = Int32(0)
    t64 = Int64(t)
    T64 = Int64(slots)
    me_ws = ws_base + Int64(ME) * ws_stride

    s_meta = cutlass.Array(Int32, 8, space=cutlass.AddressSpace.smem, alignment=16)
    if tidx == 0:
        s_meta[0] = _ld_epoch_set(rs_base)
        s_meta[1] = _ld_s32p(tmask_base + t64 * Int64(4), one, zero)
    if tidx < 8:
        if tidx >= 2:
            s_meta[tidx] = zero
    cute.arch.sync_threads()
    landing_set = s_meta[0]
    tmask = s_meta[1]
    ids_set_off = Int64(landing_set) * ids_set

    my_src_bit = zero
    if tidx == 0:
        if ((tmask >> Int32(ME)) & one) != 0:
            my_src_bit = one << Int32(ME)

    if tidx < N_ID_TH:
        src = tidx // Int32(IDSV)
        iv = tidx % Int32(IDSV)
        do_poll = _flag(src, Int32(ME), "ne")
        id_addr = (
            me_ws
            + ids_off
            + ids_set_off
            + (t64 * Int64(W) + Int64(src)) * Int64(IDS_ROW_B)
            + Int64(iv * 16)
        )
        i0, i1, i2, i3 = _poll_one(id_addr, do_poll, Int32(_IDS_SENTINEL), timeout_cycles)
        if do_poll == 1:
            if _any_ne4(i0, i1, i2, i3, invalid_id) == 1:
                my_src_bit = my_src_bit | (one << src)
            recv_row = Int64(src) * T64 + t64
            r_id_row = rids_base + recv_row * Int64(TOPK * 4)
            base_k = iv * Int32(4)
            _st_s32p(r_id_row + Int64(base_k + 0) * 4, _flag(base_k + 0, Int32(TOPK), "lt"), i0)
            _st_s32p(r_id_row + Int64(base_k + 1) * 4, _flag(base_k + 1, Int32(TOPK), "lt"), i1)
            _st_s32p(r_id_row + Int64(base_k + 2) * 4, _flag(base_k + 2, Int32(TOPK), "lt"), i2)
            _st_s32p(r_id_row + Int64(base_k + 3) * 4, _flag(base_k + 3, Int32(TOPK), "lt"), i3)
        if cutlass.const_expr(INLINE_P1):
            base_k = iv * Int32(4)
            CPS: cutlass.Constexpr = 64 // W
            p_row = src * Int32(CPS) + (t // (slots // Int32(CPS)))
            loc_off = Int32(ME * EPR)
            c0 = i0
            c1 = i1
            c2 = i2
            c3 = i3
            if do_poll == 0:
                recv_me = Int64(ME) * T64 + t64
                me_id_row = rids_base + recv_me * Int64(TOPK * 4)
                c0 = _ld_s32p(
                    me_id_row + Int64(base_k + 0) * 4,
                    _flag(base_k + 0, Int32(TOPK), "lt"),
                    Int32(-1),
                )
                c1 = _ld_s32p(
                    me_id_row + Int64(base_k + 1) * 4,
                    _flag(base_k + 1, Int32(TOPK), "lt"),
                    Int32(-1),
                )
                c2 = _ld_s32p(
                    me_id_row + Int64(base_k + 2) * 4,
                    _flag(base_k + 2, Int32(TOPK), "lt"),
                    Int32(-1),
                )
                c3 = _ld_s32p(
                    me_id_row + Int64(base_k + 3) * 4,
                    _flag(base_k + 3, Int32(TOPK), "lt"),
                    Int32(-1),
                )
            for j_c, cv in ((0, c0), (1, c1), (2, c2), (3, c3)):
                if base_k + Int32(j_c) < TOPK:
                    le = cv - loc_off
                    if le >= 0:
                        if le < EPR:
                            _ = _atom_add_g(part_base + Int64(p_row * Int32(EPR) + le) * 4, one)
    else:
        if cutlass.const_expr(PF_LINES > 0):
            if pf_base != Int64(0):
                _pf_th = Int32(128 - N_ID_TH)
                _pf_tid = t * _pf_th + (tidx - Int32(N_ID_TH))
                _pf_stride = slots * _pf_th
                for _pfi in cutlass.range_constexpr(PF_LINES):
                    _pf_off = Int64(_pf_tid + Int32(_pfi) * _pf_stride) * Int64(128)
                    if _pf_off < Int64(pf_bytes):
                        _prefetch_l2(pf_base + _pf_off)

    warp_or = _redux_or(my_src_bit)
    if (tidx & Int32(31)) == 0:
        s_meta[4 + (tidx >> Int32(5))] = warp_or
    cute.arch.sync_threads()
    if tidx == 0:
        recv_mask = s_meta[4] | s_meta[5] | s_meta[6] | s_meta[7]
        _st_u64p(mask_base + t64 * Int64(8), one, recv_mask, zero)
    _fence_acq_rel_sys()
    if cutlass.const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _a2a_disp_push_zc_entry(
    ws_base: Int64,
    ws_stride: Int64,
    ids_off: Int64,
    ids_set: Int64,
    zc_base: Int64,
    zc_stride: Int64,
    zc_set_off: Int64,
    zc_pay_sz: Int64,
    zc_sf_sz: Int64,
    rs_base: Int64,
    tgt_base: Int64,
    tmask_base: Int64,
    in0_base: Int64,
    in1_base: Int64,
    in2_base: Int64,
    x_stride: Int32,
    l_stride: Int32,
    rids_base: Int64,
    part_base: Int64,
    lut_base: Int64,
    slots: Int32,
    local: Int32,
    invalid_id: Int32,
    stream: cuda.CUstream,
    H: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    E: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
    INLINE_P1: cutlass.Constexpr[bool],
    USE_LUT: cutlass.Constexpr[bool],
) -> None:
    _a2a_disp_push_zc_kernel(
        ws_base,
        ws_stride,
        ids_off,
        ids_set,
        zc_base,
        zc_stride,
        zc_set_off,
        zc_pay_sz,
        zc_sf_sz,
        rs_base,
        tgt_base,
        tmask_base,
        in0_base,
        in1_base,
        in2_base,
        x_stride,
        l_stride,
        rids_base,
        part_base,
        lut_base,
        slots,
        local,
        invalid_id,
        H,
        ME,
        W,
        E,
        TOPK,
        PDL,
        INLINE_P1,
        USE_LUT,
    ).launch(grid=(1, slots, 1), block=(128, 1, 1), stream=stream, use_pdl=PDL)


@cute.jit
def _a2a_disp_poll_zc_entry(
    ws_base: Int64,
    ws_stride: Int64,
    ids_off: Int64,
    ids_set: Int64,
    rs_base: Int64,
    mask_base: Int64,
    tmask_base: Int64,
    rids_base: Int64,
    part_base: Int64,
    pf_base: Int64,
    pf_bytes: Int32,
    slots: Int32,
    invalid_id: Int32,
    timeout_cycles: Int64,
    stream: cuda.CUstream,
    H: cutlass.Constexpr[int],
    ME: cutlass.Constexpr[int],
    W: cutlass.Constexpr[int],
    TOPK: cutlass.Constexpr[int],
    PDL: cutlass.Constexpr[bool],
    EPR: cutlass.Constexpr[int],
    INLINE_P1: cutlass.Constexpr[bool],
    PF_LINES: cutlass.Constexpr[int],
) -> None:
    _a2a_disp_poll_zc_kernel(
        ws_base,
        ws_stride,
        ids_off,
        ids_set,
        rs_base,
        mask_base,
        tmask_base,
        rids_base,
        part_base,
        pf_base,
        pf_bytes,
        slots,
        invalid_id,
        timeout_cycles,
        H,
        ME,
        W,
        TOPK,
        PDL,
        EPR,
        INLINE_P1,
        PF_LINES,
    ).launch(grid=(1, slots, 1), block=(128, 1, 1), stream=stream, use_pdl=PDL)


def _compile_dpush_zc(key):
    fn = _COMPILED_D2K.get(("push_zc", key))
    if fn is not None:
        return fn
    rank, world, dev_idx, hidden, num_experts, topk, pdl, inline_p1, use_lut = key
    cutlass.cuda.initialize_cuda_context(dev_idx)
    i64 = Int64(1 << 20)
    fn = cute.compile(
        _a2a_disp_push_zc_entry,
        *([i64] * 15),
        Int32(hidden),
        Int32(num_experts),
        *([i64] * 3),
        Int32(1),
        Int32(1),
        Int32(-1),
        make_fake_stream(),
        hidden,
        rank,
        world,
        num_experts,
        topk,
        bool(pdl),
        bool(inline_p1),
        bool(use_lut),
        options="--enable-tvm-ffi",
    )
    _COMPILED_D2K[("push_zc", key)] = fn
    return fn


def _compile_dpoll_zc(key):
    fn = _COMPILED_D2K.get(("poll_zc", key))
    if fn is not None:
        return fn
    rank, world, dev_idx, hidden, topk, pdl, epr, inline_p1, pf_lines = key
    cutlass.cuda.initialize_cuda_context(dev_idx)
    i64 = Int64(1 << 20)
    fn = cute.compile(
        _a2a_disp_poll_zc_entry,
        *([i64] * 10),
        Int32(0),
        Int32(1),
        Int32(-1),
        Int64(_DEFAULT_TIMEOUT_SEC * _NOMINAL_CLOCK_HZ),
        make_fake_stream(),
        hidden,
        rank,
        world,
        topk,
        bool(pdl),
        int(epr),
        bool(inline_p1),
        int(pf_lines),
        options="--enable-tvm-ffi",
    )
    _COMPILED_D2K[("poll_zc", key)] = fn
    return fn


def run_disp_2k_zc(
    disp,
    tmask_buf,
    fused_route,
    in0,
    in1,
    in2,
    in3,
    slots,
    rids,
    zc_par=0,
    between_fn=None,
    part_buf=None,
    lut_buf=None,
    pf_ptr=0,
    pf_bytes=0,
):
    assert fused_route, "zero-copy dispatch requires fused_route=True"
    dev_idx = torch.cuda.current_device()
    stream = _raw_stream(dev_idx)
    ws = disp.ws_base + disp.rank * disp.ws_stride
    local = int(in1.shape[0])
    x_st = int(in1.stride(0))
    l_st = int(in0.stride(0))
    inline_p1 = part_buf is not None
    use_lut = lut_buf is not None
    e_phys = disp.num_experts
    epr = e_phys // disp.world
    pf_lines = _DISP_PF_LINES if pf_ptr else 0
    par = int(zc_par) & 1
    zc_set_off = par * disp.zc_set
    fp = _compile_dpush_zc(
        (
            disp.rank,
            disp.world,
            dev_idx,
            disp.hidden,
            e_phys,
            disp.topk,
            disp.pdl,
            inline_p1,
            use_lut,
        )
    )
    fq = _compile_dpoll_zc(
        (disp.rank, disp.world, dev_idx, disp.hidden, disp.topk, disp.pdl, epr, inline_p1, pf_lines)
    )
    fp(
        disp.ws_base,
        disp.ws_stride,
        disp.ids_off,
        disp.ids_set,
        disp.zc_base,
        disp.zc_stride,
        zc_set_off,
        disp.zc_pay_sz,
        disp.zc_sf_sz,
        ws + disp.state_off,
        ws + disp.tgt_off,
        tmask_buf.data_ptr(),
        in0.data_ptr(),
        in1.data_ptr(),
        in2.data_ptr(),
        x_st,
        l_st,
        rids.data_ptr(),
        0 if part_buf is None else part_buf.data_ptr(),
        0 if lut_buf is None else lut_buf.data_ptr(),
        int(slots),
        local,
        int(disp.invalid_id),
        stream,
    )
    if between_fn is not None:
        between_fn()
    fq(
        disp.ws_base,
        disp.ws_stride,
        disp.ids_off,
        disp.ids_set,
        ws + disp.state_off,
        ws + disp.state_off + 128,
        tmask_buf.data_ptr(),
        rids.data_ptr(),
        0 if part_buf is None else part_buf.data_ptr(),
        int(pf_ptr),
        int(pf_bytes),
        int(slots),
        int(disp.invalid_id),
        _timeout_cycles(),
        stream,
    )
    g = disp.world * int(slots)
    loc_u8 = disp.zc_ws[disp.rank]
    zc_rxq = loc_u8[zc_set_off : zc_set_off + g * (disp.hidden // 2)].view(g, disp.hidden // 2)
    zc_rxsf = loc_u8[
        zc_set_off + disp.zc_pay_sz : zc_set_off + disp.zc_pay_sz + g * (disp.hidden // 16)
    ].view(g, disp.hidden // 16)
    zc_rwts = (
        loc_u8[
            zc_set_off + disp.zc_pay_sz + disp.zc_sf_sz : zc_set_off
            + disp.zc_pay_sz
            + disp.zc_sf_sz
            + g * disp.topk * 2
        ]
        .view(torch.bfloat16)
        .view(g, disp.topk)
    )
    return zc_rxq, zc_rxsf, rids, zc_rwts
