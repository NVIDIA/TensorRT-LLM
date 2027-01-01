# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Persistent tcgen05 NVFP4 decode MoE pipeline for Mistral Large 4 TP4 (5 <= M <= 24)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils.smem_allocator import SmemAllocator

from tensorrt_llm._torch.kernels.blackwell.moe_nvfp4_engine import moe_nvfp4_engine
from tensorrt_llm._torch.kernels.blackwell.moe_persistent_engine import new_state
from tensorrt_llm._torch.kernels.blackwell.utils import (
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)

from ._lamport import ensure_process_group
from ._ml4_sharp_allreduce import (
    _atom_add_gpu_i32,
    _bf16x2_to_f32x2,
    _f32x2_to_bf16x2,
    _fence_acq_rel_gpu,
    _fence_proxy_alias,
    _has_neg_zero_v4,
    _ld_v4_b32,
    _ld_v4_b32_volatile,
    _ld_volatile_i32,
    _multimem_st_v4,
    _row_res_norm_epilogue,
    _scrub_neg_zero_bf16x2,
    _shfl_xor_f32,
    _st_v4_b32_cg,
    _st_volatile_i32,
)

Int32 = cutlass.Int32
Int64 = cutlass.Int64
Uint8 = cutlass.Uint8
Float32 = cutlass.Float32
BFloat16 = cutlass.BFloat16

_HIDDEN = 6144
_NUM_EXPERTS = 128
_TOP_K = 4
_SF_VEC = 16
_TILE = 8
_MAX_M = 24


def max_num_tiles(num_tokens: int, top_k: int, num_local_experts: int, tile: int) -> int:
    """Return the upper bound on active expert tiles for ``num_tokens`` routed tokens."""
    remaining = num_tokens * top_k
    filled = min(num_local_experts, remaining)
    remaining -= filled
    tiles = filled
    if remaining > 0:
        tiles += remaining // tile
    return tiles


def prerouted_table_sizes(num_tokens: int, top_k: int, num_local: int, tile: int) -> list[int]:
    """Return element counts for the 6 pre-routed tables consumed by ``moe_nvfp4_engine``."""
    max_ctas = max_num_tiles(num_tokens, top_k, num_local, tile)
    return [num_tokens * top_k, (max_ctas + 1) * tile, max_ctas, max_ctas, 1, 1]


def prerouted_table_views(
    flat: torch.Tensor, num_tokens: int, top_k: int, num_local: int, tile: int
) -> list[torch.Tensor]:
    """Slice ``flat`` into ``(e2p, p2t, cta_batch, cta_limit, num_ctas, num_padded)``."""
    sizes = prerouted_table_sizes(num_tokens, top_k, num_local, tile)
    return list(torch.split(flat[: sum(sizes)], sizes))


def _asm(
    result_type, operands, code: str, constraints: str, loc, ip, *, side_effects: bool = False
):
    return llvm.inline_asm(
        result_type,
        [op.ir_value(loc=loc, ip=ip) for op in operands],
        code,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_v4_b32_noalloc(addr: Int64, *, loc=None, ip=None):
    st = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [addr],
        "ld.global.nc.L1::no_allocate.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side_effects=True,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), st, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _st_v2_b32(addr: Int64, w0: Int32, w1: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [addr, w0, w1],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _st_u8(addr: Int64, v: Int32, *, loc=None, ip=None):
    _asm(None, [addr, v], "st.global.u8 [$0], $1;", "l,r", loc, ip, side_effects=True)


@dsl_user_op
def _ld_i32_global(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(), [addr], "ld.global.s32 $0, [$1];", "=r,l,~{memory}", loc, ip, side_effects=True
        )
    )


@dsl_user_op
def _ld_f32_global(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(), [addr], "ld.global.f32 $0, [$1];", "=f,l,~{memory}", loc, ip, side_effects=True
        )
    )


@dsl_user_op
def _st_f32_global(addr: Int64, val: Float32, *, loc=None, ip=None):
    _asm(None, [addr, val], "st.global.f32 [$0], $1;", "l,f", loc, ip, side_effects=True)


@dsl_user_op
def _bf16x2_dot_f32(a: Int32, b: Int32, acc: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [a, b, acc],
            "{\n.reg .b32 a0, a1, b0, b1;\n.reg .f32 fa0, fa1, fb0, fb1, t;\n"
            "shl.b32 a0, $1, 16; and.b32 a1, $1, 0xffff0000;\n"
            "shl.b32 b0, $2, 16; and.b32 b1, $2, 0xffff0000;\n"
            "mov.b32 fa0, a0; mov.b32 fa1, a1; mov.b32 fb0, b0; mov.b32 fb1, b1;\n"
            "fma.rn.f32 t, fa0, fb0, $3;\nfma.rn.f32 $0, fa1, fb1, t;\n}",
            "=f,r,r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _abs_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [x], "abs.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _max_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [a, b], "max.f32 $0, $1, $2;", "=f,f,f", loc, ip))


@dsl_user_op
def _rcp_approx_ftz(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [x], "rcp.approx.ftz.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _ex2_approx(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [x], "ex2.approx.ftz.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _to_e4m3_u32(val: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [val],
            "{\n.reg .b16 p;\ncvt.rn.satfinite.e4m3x2.f32 p, 0f00000000, $1;\ncvt.u32.u16 $0, p;\n}",
            "=r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _e4m3_u32_to_f32(code: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [code],
            "{\n.reg .b16 p, lo, hi;\n.reg .b32 h;\ncvt.u16.u32 p, $1;\n"
            "cvt.rn.f16x2.e4m3x2 h, p;\nmov.b32 {lo, hi}, h;\ncvt.f32.f16 $0, lo;\n}",
            "=f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _to_e2m1x8(v0, v1, v2, v3, v4, v5, v6, v7, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Float32(v) for v in (v0, v1, v2, v3, v4, v5, v6, v7)],
            "{\n.reg .b8 b0, b1, b2, b3;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7;\n"
            "mov.b32 $0, {b0, b1, b2, b3};\n}",
            "=r,f,f,f,f,f,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _shfl_up_i32(val: Int32, delta: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [val, delta],
            "shfl.sync.up.b32 $0, $1, $2, 0x0, 0xffffffff;",
            "=r,r,r",
            loc,
            ip,
        )
    )


class ML4FastRouterQuant:
    """Single-wave router GEMV and NVFP4 quantization for up to ``max_m`` tokens."""

    def __init__(self, hidden: int = _HIDDEN, max_m: int = _MAX_M, use_pdl: bool = True):
        assert hidden == _HIDDEN
        self.hidden = hidden
        self.max_m = max_m
        self.use_pdl = bool(use_pdl)
        self.threads = 256

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        gscale: cute.Tensor,
        logits: cute.Tensor,
        xq: cute.Tensor,
        xsf: cute.Tensor,
        m_rows: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = SmemAllocator()
        s_warp = smem.allocate_tensor(
            Float32, cute.make_layout((self.max_m * 8,)), byte_alignment=16
        )

        x_base = x.iterator.toint()
        row_bytes = Int64(_HIDDEN * 2)

        if cta < Int32(_NUM_EXPERTS):
            w_row = w.iterator.toint() + Int64(cta) * row_bytes
            w0 = _ld_v4_b32_noalloc(w_row + Int64(tid * 16))
            w1 = _ld_v4_b32_noalloc(w_row + Int64((256 + tid) * 16))
            w2 = _ld_v4_b32_noalloc(w_row + Int64((512 + tid) * 16))

            for r in cutlass.range(m_rows, unroll=1):
                xr = x_base + Int64(r) * row_bytes
                x0 = _ld_v4_b32(xr + Int64(tid * 16))
                x1 = _ld_v4_b32(xr + Int64((256 + tid) * 16))
                x2 = _ld_v4_b32(xr + Int64((512 + tid) * 16))

                acc = Float32(0.0)
                for j in cutlass.range_constexpr(4):
                    acc = _bf16x2_dot_f32(x0[j], w0[j], acc)
                for j in cutlass.range_constexpr(4):
                    acc = _bf16x2_dot_f32(x1[j], w1[j], acc)
                for j in cutlass.range_constexpr(4):
                    acc = _bf16x2_dot_f32(x2[j], w2[j], acc)

                acc = acc + _shfl_xor_f32(acc, Int32(16))
                acc = acc + _shfl_xor_f32(acc, Int32(8))
                acc = acc + _shfl_xor_f32(acc, Int32(4))
                acc = acc + _shfl_xor_f32(acc, Int32(2))
                acc = acc + _shfl_xor_f32(acc, Int32(1))
                if lane == Int32(0):
                    s_warp[r * Int32(8) + warp] = acc

            cute.arch.barrier()

            log_base = logits.iterator.toint() + Int64(cta) * Int64(4)
            if tid < m_rows:
                tot = Float32(0.0)
                base_idx = tid * Int32(8)
                for wp in cutlass.range_constexpr(8):
                    tot = tot + s_warp[base_idx + Int32(wp)]
                _st_f32_global(log_base + Int64(tid) * Int64(_NUM_EXPERTS * 4), tot)
        else:
            tok = cta - Int32(_NUM_EXPERTS)
            if tok < m_rows:
                gs = gscale[Int32(0)]
                rcp6 = _rcp_approx_ftz(Float32(6.0))
                xr = x_base + Int64(tok) * row_bytes
                xqr = xq.iterator.toint() + Int64(tok) * Int64(_HIDDEN // 2)
                xsr = xsf.iterator.toint() + Int64(tok) * Int64(_HIDDEN // _SF_VEC)

                for p in cutlass.range_constexpr(2):
                    g = tid + Int32(p * 256)
                    if g < Int32(384):
                        v0 = _ld_v4_b32(xr + Int64(g * 32))
                        v1 = _ld_v4_b32(xr + Int64(g * 32 + 16))
                        f = []
                        amax = Float32(0.0)
                        for j in cutlass.range_constexpr(4):
                            a0, a1 = _bf16x2_to_f32x2(v0[j])
                            f.append(a0)
                            f.append(a1)
                            amax = _max_f32(amax, _max_f32(_abs_f32(a0), _abs_f32(a1)))
                        for j in cutlass.range_constexpr(4):
                            a0, a1 = _bf16x2_to_f32x2(v1[j])
                            f.append(a0)
                            f.append(a1)
                            amax = _max_f32(amax, _max_f32(_abs_f32(a0), _abs_f32(a1)))

                        sf_code = _to_e4m3_u32(gs * (amax * rcp6))
                        sf_val = _e4m3_u32_to_f32(sf_code)
                        osc = Float32(0.0)
                        if sf_val != Float32(0.0):
                            osc = gs * _rcp_approx_ftz(sf_val)

                        q0 = _to_e2m1x8(
                            f[0] * osc,
                            f[1] * osc,
                            f[2] * osc,
                            f[3] * osc,
                            f[4] * osc,
                            f[5] * osc,
                            f[6] * osc,
                            f[7] * osc,
                        )
                        q1 = _to_e2m1x8(
                            f[8] * osc,
                            f[9] * osc,
                            f[10] * osc,
                            f[11] * osc,
                            f[12] * osc,
                            f[13] * osc,
                            f[14] * osc,
                            f[15] * osc,
                        )
                        _st_v2_b32(xqr + Int64(g * 8), q0, q1)
                        _st_u8(xsr + Int64(g), sf_code)

        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        gscale: cute.Tensor,
        logits: cute.Tensor,
        xq: cute.Tensor,
        xsf: cute.Tensor,
        m_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(x, w, gscale, logits, xq, xsf, m_rows).launch(
            grid=(Int32(_NUM_EXPERTS) + m_rows, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )


ML4FastRouterQuant.kernel.set_name_prefix(
    ML4FastRouterQuant.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class ML4TopKAndPreRoute:
    """Single-CTA top-4 softmax-renorm and ``moe_nvfp4_engine`` routing table builder."""

    def __init__(self, num_local: int = 128, max_m: int = _MAX_M, use_pdl: bool = True):
        self.num_local = num_local
        self.max_m = max_m
        self.use_pdl = bool(use_pdl)
        self.threads = 128

    @cute.kernel
    def kernel(
        self,
        logits: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        e2p: cute.Tensor,
        p2t: cute.Tensor,
        cta_batch: cute.Tensor,
        cta_limit: cute.Tensor,
        num_ctas: cute.Tensor,
        num_padded: cute.Tensor,
        m_rows: Int32,
        local_start: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = SmemAllocator()
        s_wtot = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        s_id = smem.allocate_tensor(Int32, cute.make_layout((self.max_m * 4,)), byte_alignment=16)

        log_base = logits.iterator.toint()
        row = warp
        while row < m_rows:
            r_addr = log_base + Int64(row) * Int64(_NUM_EXPERTS * 4)
            v0 = _ld_f32_global(r_addr + Int64(lane * 4))
            v1 = _ld_f32_global(r_addr + Int64((32 + lane) * 4))
            v2 = _ld_f32_global(r_addr + Int64((64 + lane) * 4))
            v3 = _ld_f32_global(r_addr + Int64((96 + lane) * 4))
            i0 = lane
            i1 = lane + Int32(32)
            i2 = lane + Int32(64)
            i3 = lane + Int32(96)

            picked_i = []
            picked_v = []
            neg_inf = Float32(-3.4028235e38)
            for _k in cutlass.range_constexpr(4):
                bv = v0
                bi = i0
                if (v1 > bv) or (v1 == bv and i1 < bi):
                    bv = v1
                    bi = i1
                if (v2 > bv) or (v2 == bv and i2 < bi):
                    bv = v2
                    bi = i2
                if (v3 > bv) or (v3 == bv and i3 < bi):
                    bv = v3
                    bi = i3

                for step in cutlass.range_constexpr(5):
                    mask = Int32(16 >> step)
                    ov = _shfl_xor_f32(bv, mask)
                    oi = cute.arch.shuffle_sync_bfly(bi, mask)
                    if (ov > bv) or (ov == bv and oi < bi):
                        bv = ov
                        bi = oi

                picked_v.append(bv)
                picked_i.append(bi)

                if bi == i0:
                    v0 = neg_inf
                if bi == i1:
                    v1 = neg_inf
                if bi == i2:
                    v2 = neg_inf
                if bi == i3:
                    v3 = neg_inf

            if lane == Int32(0):
                vmax = picked_v[0]
                log2e = Float32(1.4426950408889634)
                e0 = _ex2_approx((picked_v[0] - vmax) * log2e)
                e1 = _ex2_approx((picked_v[1] - vmax) * log2e)
                e2 = _ex2_approx((picked_v[2] - vmax) * log2e)
                e3 = _ex2_approx((picked_v[3] - vmax) * log2e)
                inv_s = Float32(1.0) / (e0 + e1 + e2 + e3)
                ws = (e0 * inv_s, e1 * inv_s, e2 * inv_s, e3 * inv_s)
                for k in cutlass.range_constexpr(4):
                    ids[row, k] = picked_i[k]
                    weights[row, k] = ws[k]
                    s_id[row * Int32(4) + Int32(k)] = picked_i[k] - local_start
            row = row + Int32(4)

        cute.arch.barrier()

        total_exp = m_rows * Int32(4)
        cnt = Int32(0)
        if tid < Int32(self.num_local):
            for idx in cutlass.range(total_exp, unroll=1):
                if s_id[idx] == tid:
                    cnt = cnt + Int32(1)
        n_c = (cnt + Int32(_TILE - 1)) >> Int32(3)

        incl = n_c
        for d in cutlass.range_constexpr(5):
            step = Int32(1 << d)
            up = _shfl_up_i32(incl, step)
            if lane >= step:
                incl = incl + up
        if lane == Int32(31):
            s_wtot[warp] = incl
        cute.arch.barrier()

        w_off = Int32(0)
        if warp >= Int32(1):
            w_off = w_off + s_wtot[Int32(0)]
        if warp >= Int32(2):
            w_off = w_off + s_wtot[Int32(1)]
        if warp >= Int32(3):
            w_off = w_off + s_wtot[Int32(2)]
        base_cta = w_off + incl - n_c

        if tid == Int32(0):
            tot_ctas = s_wtot[Int32(0)] + s_wtot[Int32(1)] + s_wtot[Int32(2)] + s_wtot[Int32(3)]
            num_ctas[Int32(0)] = tot_ctas
            num_padded[Int32(0)] = tot_ctas * Int32(_TILE)

        if tid < Int32(self.num_local):
            exp_start = base_cta * Int32(_TILE)
            exp_lim = exp_start + cnt
            for j in cutlass.range(n_c, unroll=1):
                cta_idx = base_cta + j
                cta_batch[cta_idx] = tid
                end_row = (cta_idx + Int32(1)) * Int32(_TILE)
                if exp_lim < end_row:
                    end_row = exp_lim
                cta_limit[cta_idx] = end_row

            cur_p = exp_start
            for idx in cutlass.range(total_exp, unroll=1):
                if s_id[idx] == tid:
                    e2p[idx] = cur_p
                    p2t[cur_p] = idx >> Int32(2)
                    cur_p = cur_p + Int32(1)

        idx = tid
        while idx < total_exp:
            lid = s_id[idx]
            if lid < Int32(0) or lid >= Int32(self.num_local):
                e2p[idx] = Int32(-1)
            idx = idx + Int32(128)

        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        e2p: cute.Tensor,
        p2t: cute.Tensor,
        cta_batch: cute.Tensor,
        cta_limit: cute.Tensor,
        num_ctas: cute.Tensor,
        num_padded: cute.Tensor,
        m_rows: Int32,
        local_start: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            logits,
            ids,
            weights,
            e2p,
            p2t,
            cta_batch,
            cta_limit,
            num_ctas,
            num_padded,
            m_rows,
            local_start,
        ).launch(
            grid=(1, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )


ML4TopKAndPreRoute.kernel.set_name_prefix(
    ML4TopKAndPreRoute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class ML4FusedFinalizeSharedLamportARNorm:
    """Single-launch TP4 top-4 finalize, shared add, 3-slot Lamport all-reduce, and RMSNorm."""

    def __init__(
        self,
        eps: float,
        slot_bytes: int,
        rank_bytes: int,
        rank: int,
        use_pdl: bool = True,
    ):
        self.eps = float(eps)
        self.slot_bytes = slot_bytes
        self.rank_bytes = rank_bytes
        self.rank = rank
        self.use_pdl = bool(use_pdl)
        self.threads = 256

    @cute.kernel
    def kernel(
        self,
        fc2: cute.Tensor,
        e2p: cute.Tensor,
        weights: cute.Tensor,
        shared: cute.Tensor,
        residual: cute.Tensor,
        norm_w: cute.Tensor,
        out: cute.Tensor,
        lamp_mc_ptr: Int64,
        local_buf: Int64,
        state: cute.Tensor,
        m_rows: Int32,
        grid_sz: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = SmemAllocator()
        s_warp = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        s_meta = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)

        st_addr = state.iterator.toint()
        if tid == Int32(0):
            s_meta[Int32(0)] = _ld_volatile_i32(st_addr)
            s_meta[Int32(1)] = _ld_volatile_i32(st_addr + Int64(4))
        cute.arch.barrier()

        cur_slot = s_meta[Int32(0)]
        prev_m = s_meta[Int32(1)]
        prev_slot = cur_slot - Int32(1)
        if cur_slot == Int32(0):
            prev_slot = Int32(2)
        cur_off = Int64(cur_slot) * Int64(self.slot_bytes)
        prev_off = Int64(prev_slot) * Int64(self.slot_bytes)
        my_rank_off = Int64(self.rank) * Int64(self.rank_bytes)

        fc2_base = fc2.iterator.toint()
        e2p_base = e2p.iterator.toint()
        w_base_rt = weights.iterator.toint()
        sh_base = shared.iterator.toint()
        res_base = residual.iterator.toint()
        nw_base = norm_w.iterator.toint()
        out_base = out.iterator.toint()
        row_bytes = Int64(_HIDDEN * 2)

        # Combine top-4 unfinalized rows with shared partial and multicast to all 4 peers.
        row = cta
        while row < m_rows:
            p0 = _ld_i32_global(e2p_base + Int64(row * Int32(4)) * Int64(4))
            p1 = _ld_i32_global(e2p_base + Int64(row * Int32(4) + Int32(1)) * Int64(4))
            p2 = _ld_i32_global(e2p_base + Int64(row * Int32(4) + Int32(2)) * Int64(4))
            p3 = _ld_i32_global(e2p_base + Int64(row * Int32(4) + Int32(3)) * Int64(4))
            wt0 = _ld_f32_global(w_base_rt + Int64(row * Int32(4)) * Int64(4))
            wt1 = _ld_f32_global(w_base_rt + Int64(row * Int32(4) + Int32(1)) * Int64(4))
            wt2 = _ld_f32_global(w_base_rt + Int64(row * Int32(4) + Int32(2)) * Int64(4))
            wt3 = _ld_f32_global(w_base_rt + Int64(row * Int32(4) + Int32(3)) * Int64(4))

            rb = Int64(row) * row_bytes
            sh_r = sh_base + rb
            f0_r = fc2_base + Int64(p0) * row_bytes
            f1_r = fc2_base + Int64(p1) * row_bytes
            f2_r = fc2_base + Int64(p2) * row_bytes
            f3_r = fc2_base + Int64(p3) * row_bytes

            for v in cutlass.range_constexpr(3):
                off = Int64((v * 256 + tid) * 16)
                sv = _ld_v4_b32(sh_r + off)
                c0 = _ld_v4_b32(f0_r + off)
                c1 = _ld_v4_b32(f1_r + off)
                c2 = _ld_v4_b32(f2_r + off)
                c3 = _ld_v4_b32(f3_r + off)
                out_w = []
                for j in cutlass.range_constexpr(4):
                    s0, s1 = _bf16x2_to_f32x2(sv[j])
                    a0, a1 = _bf16x2_to_f32x2(c0[j])
                    b0, b1 = _bf16x2_to_f32x2(c1[j])
                    d0, d1 = _bf16x2_to_f32x2(c2[j])
                    e0, e1 = _bf16x2_to_f32x2(c3[j])
                    t0 = s0 + wt0 * a0 + wt1 * b0 + wt2 * d0 + wt3 * e0
                    t1 = s1 + wt0 * a1 + wt1 * b1 + wt2 * d1 + wt3 * e1
                    out_w.append(_scrub_neg_zero_bf16x2(_f32x2_to_bf16x2(t0, t1)))
                dst_mc = lamp_mc_ptr + cur_off + my_rank_off + rb + off
                _multimem_st_v4(dst_mc, out_w[0], out_w[1], out_w[2], out_w[3])
            row = row + grid_sz

        # Reset the previous local slot to -0.0 while peer multicast transfers are in flight.
        clr_rows = m_rows
        if prev_m > clr_rows:
            clr_rows = prev_m
        neg_zero = Int32(-2147450880)
        row = cta
        while row < clr_rows:
            rb = Int64(row) * row_bytes
            for v in cutlass.range_constexpr(3):
                off = Int64((v * 256 + tid) * 16)
                for r_id in cutlass.range_constexpr(4):
                    p_addr = local_buf + prev_off + Int64(r_id) * Int64(self.rank_bytes) + rb + off
                    _st_v4_b32_cg(p_addr, neg_zero, neg_zero, neg_zero, neg_zero)
            row = row + grid_sz

        _fence_proxy_alias()

        # Poll all 4 peer slices in local cur_slot and apply residual add + RMSNorm.
        row = cta
        while row < m_rows:
            rb = Int64(row) * row_bytes
            sum_vecs = []
            for v in cutlass.range_constexpr(3):
                off = Int64((v * 256 + tid) * 16)
                acc = [Float32(0.0)] * 8
                for r_id in cutlass.range_constexpr(4):
                    p_addr = local_buf + cur_off + Int64(r_id) * Int64(self.rank_bytes) + rb + off
                    vw = _ld_v4_b32_volatile(p_addr)
                    while _has_neg_zero_v4(vw[0], vw[1], vw[2], vw[3]) != Int32(0):
                        vw = _ld_v4_b32_volatile(p_addr)
                    for j in cutlass.range_constexpr(4):
                        x0, x1 = _bf16x2_to_f32x2(vw[j])
                        acc[2 * j] = acc[2 * j] + x0
                        acc[2 * j + 1] = acc[2 * j + 1] + x1
                sum_vecs.append(
                    tuple(_f32x2_to_bf16x2(acc[2 * j], acc[2 * j + 1]) for j in range(4))
                )
            _row_res_norm_epilogue(
                row, tid, lane, warp, s_warp, sum_vecs, res_base, nw_base, out_base, self.eps
            )
            row = row + grid_sz

        cute.arch.barrier()
        if tid == Int32(0):
            arr = _atom_add_gpu_i32(st_addr + Int64(8), Int32(1))
            if arr == grid_sz - Int32(1):
                next_slot = cur_slot + Int32(1)
                if cur_slot == Int32(2):
                    next_slot = Int32(0)
                _st_volatile_i32(st_addr + Int64(8), Int32(0))
                _st_volatile_i32(st_addr, next_slot)
                _st_volatile_i32(st_addr + Int64(4), m_rows)
                _fence_acq_rel_gpu()

        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        fc2: cute.Tensor,
        e2p: cute.Tensor,
        weights: cute.Tensor,
        shared: cute.Tensor,
        residual: cute.Tensor,
        norm_w: cute.Tensor,
        out: cute.Tensor,
        lamp_mc_ptr: Int64,
        local_buf: Int64,
        state: cute.Tensor,
        m_rows: Int32,
        grid_sz: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            fc2,
            e2p,
            weights,
            shared,
            residual,
            norm_w,
            out,
            lamp_mc_ptr,
            local_buf,
            state,
            m_rows,
            grid_sz,
        ).launch(
            grid=(grid_sz, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )


ML4FusedFinalizeSharedLamportARNorm.kernel.set_name_prefix(
    ML4FusedFinalizeSharedLamportARNorm.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@lru_cache(maxsize=8)
def _compile_fast_router_quant(max_m: int, use_pdl: bool, device: int):
    del device
    m = cute.sym_int32()
    x = make_fake_compact_tensor(BFloat16, (m, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    w = make_fake_compact_tensor(
        BFloat16, (_NUM_EXPERTS, _HIDDEN), stride_order=(1, 0), assumed_align=16
    )
    gs = make_fake_compact_tensor(Float32, (1,), stride_order=(0,), assumed_align=4)
    lg = make_fake_compact_tensor(Float32, (m, _NUM_EXPERTS), stride_order=(1, 0), assumed_align=16)
    xq = make_fake_compact_tensor(Uint8, (m, _HIDDEN // 2), stride_order=(1, 0), assumed_align=16)
    xs = make_fake_compact_tensor(
        Uint8, (m, _HIDDEN // _SF_VEC), stride_order=(1, 0), assumed_align=16
    )
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        ML4FastRouterQuant(_HIDDEN, max_m=max_m, use_pdl=use_pdl),
        x,
        w,
        gs,
        lg,
        xq,
        xs,
        Int32(1),
        stream,
        options="--enable-tvm-ffi",
    )


@lru_cache(maxsize=8)
def _compile_topk_preroute(num_local: int, max_m: int, use_pdl: bool, device: int):
    del device
    m = cute.sym_int32()
    e2p_n = cute.sym_int32()
    p2t_n = cute.sym_int32()
    cta_n = cute.sym_int32()
    lg = make_fake_compact_tensor(Float32, (m, _NUM_EXPERTS), stride_order=(1, 0), assumed_align=16)
    ids = make_fake_compact_tensor(Int32, (m, _TOP_K), stride_order=(1, 0), assumed_align=16)
    wts = make_fake_compact_tensor(Float32, (m, _TOP_K), stride_order=(1, 0), assumed_align=16)
    e2p = make_fake_compact_tensor(Int32, (e2p_n,), stride_order=(0,), assumed_align=4)
    p2t = make_fake_compact_tensor(Int32, (p2t_n,), stride_order=(0,), assumed_align=4)
    cb = make_fake_compact_tensor(Int32, (cta_n,), stride_order=(0,), assumed_align=4)
    cl = make_fake_compact_tensor(Int32, (cta_n,), stride_order=(0,), assumed_align=4)
    nc = make_fake_compact_tensor(Int32, (1,), stride_order=(0,), assumed_align=4)
    np = make_fake_compact_tensor(Int32, (1,), stride_order=(0,), assumed_align=4)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        ML4TopKAndPreRoute(num_local, max_m, use_pdl=use_pdl),
        lg,
        ids,
        wts,
        e2p,
        p2t,
        cb,
        cl,
        nc,
        np,
        Int32(1),
        Int32(0),
        stream,
        options="--enable-tvm-ffi",
    )


@lru_cache(maxsize=8)
def _compile_finalize_lamport(
    eps: float,
    slot_bytes: int,
    rank_bytes: int,
    rank: int,
    use_pdl: bool,
    device: int,
):
    del device
    cap = cute.sym_int32()
    m = cute.sym_int32()
    e2p_n = cute.sym_int32()
    fc2 = make_fake_compact_tensor(BFloat16, (cap, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    e2p = make_fake_compact_tensor(Int32, (e2p_n,), stride_order=(0,), assumed_align=4)
    wts = make_fake_compact_tensor(Float32, (m, _TOP_K), stride_order=(1, 0), assumed_align=16)
    sh = make_fake_compact_tensor(BFloat16, (m, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    rs = make_fake_compact_tensor(BFloat16, (m, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    nw = make_fake_compact_tensor(BFloat16, (_HIDDEN,), stride_order=(0,), assumed_align=16)
    out = make_fake_compact_tensor(BFloat16, (m, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    st = make_fake_compact_tensor(Int32, (4,), stride_order=(0,), assumed_align=16)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        ML4FusedFinalizeSharedLamportARNorm(eps, slot_bytes, rank_bytes, rank, use_pdl=use_pdl),
        fc2,
        e2p,
        wts,
        sh,
        rs,
        nw,
        out,
        Int64(0),
        Int64(0),
        st,
        Int32(1),
        Int32(1),
        stream,
        options="--enable-tvm-ffi",
    )


@dataclass
class ML4PersistentDecodeWorkspace:
    """Zero-allocation TP4 persistent MoE workspace with 3-slot Lamport multicast ring."""

    rank: int
    world: int
    num_local: int
    inter: int
    max_m: int
    eps: float
    use_pdl: bool
    num_sms: int
    engine_state: torch.Tensor
    h_buf: torch.Tensor
    hsf_buf: torch.Tensor
    fc2_buf: torch.Tensor
    tables_buf: torch.Tensor
    logits_buf: torch.Tensor
    xq_buf: torch.Tensor
    xsf_buf: torch.Tensor
    ids_buf: torch.Tensor
    w_buf: torch.Tensor
    lamport_buf: torch.Tensor
    lamport_mc_ptr: int
    local_lamport_ptr: int
    slot_bytes: int
    rank_bytes: int
    lamport_state: torch.Tensor
    fn_router_q: object
    fn_topk_pre: object
    fn_fin_lamp: object

    @classmethod
    def create(
        cls,
        *,
        rank: int,
        world: int,
        num_local: int,
        inter: int,
        max_m: int = _MAX_M,
        eps: float = 1e-5,
        use_pdl: bool = True,
        group=None,
        device: Optional[torch.device] = None,
    ) -> Optional["ML4PersistentDecodeWorkspace"]:
        """Allocate symmetric memory and compile TP4 persistent MoE kernels."""
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        from ._lamport_topology import check_lamport_topology

        if (
            world != 4
            or max_m <= 0
            or max_m > _MAX_M
            or torch.cuda.get_device_capability() != (10, 3)
        ):
            return None
        dev = device or torch.device("cuda", torch.cuda.current_device())
        num_sms = torch.cuda.get_device_properties(dev).multi_processor_count

        lamport_buf = None
        lamport_mc_ptr = 0
        rank_bytes = max_m * _HIDDEN * 2
        slot_bytes = world * rank_bytes
        try:
            ensure_process_group(rank, world)
            if group is None:
                group = dist.group.WORLD
            gname = getattr(group, "group_name", group)
            probe = symm_mem.empty((1,), dtype=torch.int32, device=dev)
            check_lamport_topology(probe, world)
            del probe
            lamport_buf = symm_mem.empty(
                (3, world, max_m, _HIDDEN), dtype=torch.bfloat16, device=dev
            )
            lamport_buf.view(torch.uint16).fill_(0x8000)
            hdl = symm_mem.rendezvous(lamport_buf, group=gname)
            lamport_mc_ptr = int(getattr(hdl, "multicast_ptr", 0) or 0)
        except Exception:
            lamport_mc_ptr = 0

        agreed = torch.tensor([1 if lamport_mc_ptr != 0 else 0], dtype=torch.int32, device=dev)
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
        if int(agreed.item()) == 0 or lamport_buf is None:
            return None

        local_lamport_ptr = int(lamport_buf.data_ptr())
        lamport_state = torch.zeros((4,), dtype=torch.int32, device=dev)
        dist.barrier(group=group)

        max_cap = max_num_tiles(max_m, _TOP_K, num_local, _TILE) * _TILE
        tbl_len = sum(prerouted_table_sizes(max_m, _TOP_K, num_local, _TILE))
        pdl = bool(use_pdl)

        return cls(
            rank=rank,
            world=world,
            num_local=num_local,
            inter=inter,
            max_m=max_m,
            eps=float(eps),
            use_pdl=pdl,
            num_sms=num_sms,
            engine_state=new_state(dev),
            h_buf=torch.empty((max_cap, inter // 2), dtype=torch.uint8, device=dev),
            hsf_buf=torch.empty((max_cap * inter // _SF_VEC,), dtype=torch.uint8, device=dev),
            fc2_buf=torch.empty((max_cap, _HIDDEN), dtype=torch.bfloat16, device=dev),
            tables_buf=torch.empty((tbl_len,), dtype=torch.int32, device=dev),
            logits_buf=torch.empty((max_m, _NUM_EXPERTS), dtype=torch.float32, device=dev),
            xq_buf=torch.empty((max_m, _HIDDEN // 2), dtype=torch.uint8, device=dev),
            xsf_buf=torch.empty((max_m, _HIDDEN // _SF_VEC), dtype=torch.uint8, device=dev),
            ids_buf=torch.empty((max_m, _TOP_K), dtype=torch.int32, device=dev),
            w_buf=torch.empty((max_m, _TOP_K), dtype=torch.float32, device=dev),
            lamport_buf=lamport_buf,
            lamport_mc_ptr=lamport_mc_ptr,
            local_lamport_ptr=local_lamport_ptr,
            slot_bytes=slot_bytes,
            rank_bytes=rank_bytes,
            lamport_state=lamport_state,
            fn_router_q=_compile_fast_router_quant(max_m, pdl, dev.index),
            fn_topk_pre=_compile_topk_preroute(num_local, max_m, pdl, dev.index),
            fn_fin_lamp=_compile_finalize_lamport(
                float(eps), slot_bytes, rank_bytes, rank, pdl, dev.index
            ),
        )

    def run_tp4(
        self,
        o: torch.Tensor,
        router_rm: torch.Tensor,
        gscale: torch.Tensor,
        w31: torch.Tensor,
        w31_sf: torch.Tensor,
        w2: torch.Tensor,
        w2_sf: torch.Tensor,
        scale_c: torch.Tensor,
        alpha1: torch.Tensor,
        alpha2: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        *,
        spare_sms: int = 8,
        shared_ready_event: torch.cuda.Event | None = None,
        shared_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """Run FastRouterQuant -> TopKPreRoute -> moe_nvfp4_engine -> FusedFinalizeLamport."""
        m = o.shape[0]
        e2p, p2t, batch, limit, nct, npad = prerouted_table_views(
            self.tables_buf, m, _TOP_K, self.num_local, _TILE
        )
        lg = self.logits_buf[:m]
        xq = self.xq_buf[:m]
        xsf = self.xsf_buf[:m]
        ids = self.ids_buf[:m]
        wts = self.w_buf[:m]

        self.fn_router_q(o, router_rm, gscale, lg, xq, xsf, m)
        self.fn_topk_pre(lg, ids, wts, e2p, p2t, batch, limit, nct, npad, m, 0)

        cap = max_num_tiles(m, _TOP_K, self.num_local, _TILE) * _TILE
        n_max = 16 if m <= 16 else 32
        fc2 = self.fc2_buf[:cap]
        eff_spare = 0 if m <= 16 else spare_sms
        moe_nvfp4_engine(
            xq,
            xsf,
            p2t,
            batch,
            limit,
            nct,
            w31.view(torch.uint8),
            w31_sf.view(torch.uint8),
            w2.view(torch.uint8),
            w2_sf.view(torch.uint8),
            scale_c,
            alpha1,
            alpha2,
            self.h_buf[:cap],
            self.hsf_buf[: cap * self.inter // _SF_VEC],
            fc2,
            self.engine_state,
            tile=_TILE,
            n_max=n_max,
            tile_k=512,
            release_after_wait=False,
            spare_sms=eff_spare,
        )

        cur_stream = torch.cuda.current_stream()
        if shared_ready_event is not None:
            cur_stream.wait_event(shared_ready_event)
        elif shared_stream is not None:
            cur_stream.wait_stream(shared_stream)
        shared.record_stream(cur_stream)

        grid_sz = min(m, min(self.num_sms, 128))
        self.fn_fin_lamp(
            fc2,
            e2p,
            wts,
            shared,
            residual,
            norm_w,
            out,
            self.lamport_mc_ptr,
            self.local_lamport_ptr,
            self.lamport_state,
            m,
            grid_sz,
        )
        return out


def build_persistent_tp4_workspace(
    rank: int,
    world: int,
    num_local: int,
    inter: int,
    *,
    max_m: int = _MAX_M,
    eps: float = 1e-5,
    use_pdl: bool = True,
    group=None,
    device: Optional[torch.device] = None,
) -> Optional[ML4PersistentDecodeWorkspace]:
    """Build the TP4 persistent MoE workspace for ``5 <= M <= 24`` decode steps."""
    return ML4PersistentDecodeWorkspace.create(
        rank=rank,
        world=world,
        num_local=num_local,
        inter=inter,
        max_m=max_m,
        eps=eps,
        use_pdl=use_pdl,
        group=group,
        device=device,
    )
