# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Persistent tcgen05 NVFP4 decode MoE pipeline for Mistral-Large-4 (TP4 Route T5 & DEP4 Route D5).

Combines:
1. `ML4FastRouterQuant`: single-wave 128+M CTA router GEMV + NVFP4 quantization (for M <= 64).
2. `ML4TopKAndPreRoute`: 1-CTA softmax-renorm top-4 + `moe_nvfp4_engine` segment table builder
   (zero `moe_sort` launch, zero global atomics).
3. `ML4IdsToEngineTables`: 1-CTA DEP4 local-expert segment table builder from dispatched `ids`.
4. `moe_nvfp4_engine`: single-launch persistent Blackwell tcgen05 FC1 -> SwiGLU -> NVFP4 -> FC2
   (zero extra weight memory, `tile_k=512`, `spare_sms=8` for zero-contention shared expert).
5. `ML4FusedFinalizeSharedLamportARNorm` (TP4): single-launch unfinalized top-4 weighted combine
   + shared expert + zero-barrier 3-slot `-0.0` Lamport AllReduce + residual + RMSNorm.
6. `ML4Dep4FinalizeSharpCombineNorm` (DEP4): single-launch local-expert finalize + NVSwitch
   SHARP `multimem.ld_reduce` combine + shared + residual + RMSNorm.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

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
    TRTLLM_ENABLE_PDL,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)
from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.decode_front import (
    max_num_tiles,
    prerouted_table_sizes,
    prerouted_table_views,
)

from ._lamport import ensure_process_group
from ._ml4_fused_ops import (
    _abs_f32,
    _bf16x2_dot_f32,
    _bf16x2_to_f32x2,
    _e4m3_u32_to_f32,
    _ex2_approx,
    _f32x2_to_bf16x2,
    _ld_v4_b32,
    _ld_v4_b32_noalloc,
    _max_f32,
    _rcp_approx_ftz,
    _shfl_xor_f32,
    _st_u8,
    _st_v2_b32,
    _st_v4_b32,
    _to_e2m1x8,
    _to_e4m3_u32,
    fused_router_topk_nvfp4_quant,
)
from ._ml4_sharp_allreduce import (
    _atom_add_gpu_i32,
    _fence_acq_rel_sys,
    _ld_acquire_sys_i32,
    _ld_v4_b32_volatile,
    _ld_volatile_i32,
    _multimem_ld_reduce_bf16x8,
    _multimem_red_add_release_sys,
    _multimem_st_v4,
    _row_res_norm_epilogue,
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
def _scrub_neg_zero_bf16x2(w: Int32, *, loc=None, ip=None) -> Int32:
    """Replace any BF16 `-0.0` (0x8000) half in `w` with `+0.0` (0x0000) for Lamport polling."""
    return Int32(
        _asm(
            T.i32(),
            [w],
            "{\n.reg .b32 lo, hi;\n.reg .pred plo, phi;\n"
            "and.b32 lo, $1, 0x0000ffff;\nand.b32 hi, $1, 0xffff0000;\n"
            "setp.eq.u32 plo, lo, 0x00008000;\nsetp.eq.u32 phi, hi, 0x80000000;\n"
            "selp.b32 lo, 0, lo, plo;\nselp.b32 hi, 0, hi, phi;\n"
            "or.b32 $0, lo, hi;\n}",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _has_neg_zero_v4(w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None) -> Int32:
    """Return non-zero iff any of the 8 BF16 halves in (w0..w3) equals `0x8000` (`-0.0`)."""
    return Int32(
        _asm(
            T.i32(),
            [w0, w1, w2, w3],
            "{\n.reg .b32 a, b, c, d, m;\n.reg .pred p0, p1, p2, p3, p4, p5, p6, p7;\n"
            "and.b32 a, $1, 0x0000ffff; setp.eq.u32 p0, a, 0x00008000;\n"
            "and.b32 b, $1, 0xffff0000; setp.eq.u32 p1, b, 0x80000000;\n"
            "and.b32 c, $2, 0x0000ffff; setp.eq.u32 p2, c, 0x00008000;\n"
            "and.b32 d, $2, 0xffff0000; setp.eq.u32 p3, d, 0x80000000;\n"
            "or.pred p0, p0, p1; or.pred p2, p2, p3; or.pred p0, p0, p2;\n"
            "and.b32 a, $3, 0x0000ffff; setp.eq.u32 p4, a, 0x00008000;\n"
            "and.b32 b, $3, 0xffff0000; setp.eq.u32 p5, b, 0x80000000;\n"
            "and.b32 c, $4, 0x0000ffff; setp.eq.u32 p6, c, 0x00008000;\n"
            "and.b32 d, $4, 0xffff0000; setp.eq.u32 p7, d, 0x80000000;\n"
            "or.pred p4, p4, p5; or.pred p6, p6, p7; or.pred p4, p4, p6;\n"
            "or.pred p0, p0, p4;\n"
            "selp.u32 $0, 1, 0, p0;\n}",
            "=r,r,r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_v4_b32_wt(addr: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32, *, loc=None, ip=None):
    _asm(
        None,
        [addr, w0, w1, w2, w3],
        "st.global.wt.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
        side_effects=True,
    )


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


# ---------------------------------------------------------------------------
# 1. Single-Wave Low-M Router GEMV + NVFP4 Quantization (128 + M CTAs)
# ---------------------------------------------------------------------------


class ML4FastRouterQuant:
    """Single-launch 1-wave router GEMV + NVFP4 quantization for `M <= 64`.

    - CTAs `0..127`: each CTA owns 1 expert `e` (256 threads = 8 warps), loads `w[e, :]`
      (12 KB) once into registers and dots against all `M` tokens' L1/L2-hot `x` rows,
      writing `logits[tok, e]` (fp32).
    - CTAs `128..128+M-1`: each CTA owns 1 token `tok`, 256 threads, computes exact Blackwell
      NVFP4 quantization (`xq[tok, 3072]`, linear `xsf[tok, 384]`) simultaneously!
    """

    def __init__(self, hidden: int = _HIDDEN):
        assert hidden == 6144
        self.hidden = hidden
        self.threads = 256

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,  # [M, 6144] bf16
        w: cute.Tensor,  # [128, 6144] bf16
        gscale: cute.Tensor,  # [1] fp32
        logits: cute.Tensor,  # [M, 128] fp32
        xq: cute.Tensor,  # [M, 3072] uint8
        xsf: cute.Tensor,  # [M, 384] uint8 (linear)
        m_rows: Int32,
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = SmemAllocator()
        s_warp = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)

        x_base = x.iterator.toint()
        row_bytes = Int64(_HIDDEN * 2)

        if cta < Int32(_NUM_EXPERTS):
            # Expert CTA: load 3 x 16B = 48 B (= 24 bf16) of w[cta, :] into registers ONCE
            w_row = w.iterator.toint() + Int64(cta) * row_bytes
            w0 = _ld_v4_b32_noalloc(w_row + Int64(tid * 16))
            w1 = _ld_v4_b32_noalloc(w_row + Int64((256 + tid) * 16))
            w2 = _ld_v4_b32_noalloc(w_row + Int64((512 + tid) * 16))

            log_base = logits.iterator.toint() + Int64(cta) * Int64(4)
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
                    s_warp[warp] = acc
                cute.arch.barrier()

                if tid == Int32(0):
                    tot = Float32(0.0)
                    for wp in cutlass.range_constexpr(8):
                        tot = tot + s_warp[wp]
                    _st_f32_global(log_base + Int64(r) * Int64(_NUM_EXPERTS * 4), tot)
                cute.arch.barrier()
        else:
            # Quant CTA: 1 CTA per token, 384 NVFP4 groups across 256 threads (groups 0..255 + 256..383)
            tok = cta - Int32(_NUM_EXPERTS)
            if tok < m_rows:
                gs = gscale[Int32(0)]
                rcp6 = _rcp_approx_ftz(Float32(6.0))
                rcpgs = _rcp_approx_ftz(gs)
                xr = x_base + Int64(tok) * row_bytes
                xqr = xq.iterator.toint() + Int64(tok) * Int64(_HIDDEN // 2)
                xsr = xsf.iterator.toint() + Int64(tok) * Int64(_HIDDEN // _SF_VEC)

                # Pass 0: group = tid (0..255); Pass 1: group = tid + 256 (for tid < 128)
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
                        osc = _rcp_approx_ftz(sf_val * rcpgs)
                        if amax == Float32(0.0):
                            osc = Float32(0.0)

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

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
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
            use_pdl=TRTLLM_ENABLE_PDL,
        )


ML4FastRouterQuant.kernel.set_name_prefix(
    ML4FastRouterQuant.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------
# 2. 1-CTA Exact Top-4 Softmax-Renorm + moe_nvfp4_engine Table Builder (TP4)
# ---------------------------------------------------------------------------


class ML4TopKAndPreRoute:
    """Single-CTA Top-4 softmax-renorm + `moe_nvfp4_engine` tile table builder (`M <= 512`).

    Reads `logits [M, 128]` fp32, computes exact `ids [M, 4]` int32 and `weights [M, 4]` fp32,
    and builds `(e2p, p2t, cta_batch, cta_limit, num_ctas, num_padded)` for `tile=8` directly
    in shared memory with zero `moe_sort` launch and zero global atomics.
    """

    def __init__(self, num_local: int = 128, max_m: int = 512):
        self.num_local = num_local
        self.max_m = max_m
        self.threads = 128

    @cute.kernel
    def kernel(
        self,
        logits: cute.Tensor,  # [M, 128] fp32
        ids: cute.Tensor,  # [M, 4] int32
        weights: cute.Tensor,  # [M, 4] fp32
        e2p: cute.Tensor,  # [M * 4] int32
        p2t: cute.Tensor,  # [(max_ctas + 1) * 8] int32
        cta_batch: cute.Tensor,  # [max_ctas] int32
        cta_limit: cute.Tensor,  # [max_ctas] int32
        num_ctas: cute.Tensor,  # [1] int32
        num_padded: cute.Tensor,  # [1] int32
        m_rows: Int32,
        local_start: Int32,
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = SmemAllocator()
        # Shared memory: warp prefix totals[4], per-expanded local expert id[max_m*4]
        s_wtot = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        s_id = smem.allocate_tensor(Int32, cute.make_layout((self.max_m * 4,)), byte_alignment=16)

        # Phase 1: 4 warps process tokens in parallel (1 warp per token -> 32 lanes x 4 experts = 128)
        log_base = logits.iterator.toint()
        row = warp
        while row < m_rows:
            r_addr = log_base + Int64(row) * Int64(_NUM_EXPERTS * 4)
            # Load 4 logits per lane -> 128 experts
            v0 = _ld_f32_global(r_addr + Int64(lane * 4))
            v1 = _ld_f32_global(r_addr + Int64((32 + lane) * 4))
            v2 = _ld_f32_global(r_addr + Int64((64 + lane) * 4))
            v3 = _ld_f32_global(r_addr + Int64((96 + lane) * 4))
            i0 = lane
            i1 = lane + Int32(32)
            i2 = lane + Int32(64)
            i3 = lane + Int32(96)

            # Store to per-warp shared slice? Simpler: 4 iterations of exact warp argmax!
            picked_i = []
            picked_v = []
            neg_inf = Float32(-3.4028235e38)
            for _k in cutlass.range_constexpr(4):
                # Local max among the 4 experts held by this lane (tie-break: lower id wins)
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

                # Warp reduction across 32 lanes (tie-break: lower id wins)
                for step in cutlass.range_constexpr(5):
                    mask = Int32(16 >> step)
                    ov = _shfl_xor_f32(bv, mask)
                    oi = cute.arch.shuffle_sync_bfly(bi, mask)
                    if (ov > bv) or (ov == bv and oi < bi):
                        bv = ov
                        bi = oi

                picked_v.append(bv)
                picked_i.append(bi)

                # Mask out the winning expert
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

        # Phase 2: All 128 threads build tables in parallel (thread `tid` owns local expert `tid`)
        total_exp = m_rows * Int32(4)
        cnt = Int32(0)
        if tid < Int32(self.num_local):
            for idx in cutlass.range(total_exp, unroll=1):
                if s_id[idx] == tid:
                    cnt = cnt + Int32(1)
        n_c = (cnt + Int32(_TILE - 1)) >> Int32(3)

        # Parallel warp + CTA exclusive prefix sum of n_c across 128 threads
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

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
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
            use_pdl=TRTLLM_ENABLE_PDL,
        )


ML4TopKAndPreRoute.kernel.set_name_prefix(
    ML4TopKAndPreRoute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------
# 3. 1-CTA DEP4 Local Segment Table Builder from Dispatched `ids [M_tot, 4]`
# ---------------------------------------------------------------------------


class ML4IdsToEngineTables:
    """1-CTA 128-thread parallel builder of `moe_nvfp4_engine` routing tables from `ids [M_tot, 4]`."""

    def __init__(self, num_local: int = 32, max_m: int = 512):
        self.num_local = num_local
        self.max_m = max_m
        self.threads = 128

    @cute.kernel
    def kernel(
        self,
        ids: cute.Tensor,  # [M_tot, 4] int32
        e2p: cute.Tensor,  # [M_tot * 4] int32
        p2t: cute.Tensor,  # [(max_ctas + 1) * 8] int32
        cta_batch: cute.Tensor,  # [max_ctas] int32
        cta_limit: cute.Tensor,  # [max_ctas] int32
        num_ctas: cute.Tensor,  # [1] int32
        num_padded: cute.Tensor,  # [1] int32
        m_rows: Int32,
        local_start: Int32,
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        smem = SmemAllocator()
        s_wtot = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        s_id = smem.allocate_tensor(Int32, cute.make_layout((self.max_m * 4,)), byte_alignment=16)

        ids_base = ids.iterator.toint()
        total_exp = m_rows * Int32(4)
        idx = tid
        while idx < total_exp:
            s_id[idx] = _ld_i32_global(ids_base + Int64(idx) * Int64(4)) - local_start
            idx = idx + Int32(128)
        cute.arch.barrier()

        cnt = Int32(0)
        if tid < Int32(self.num_local):
            for i in cutlass.range(total_exp, unroll=1):
                if s_id[i] == tid:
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
            for i in cutlass.range(total_exp, unroll=1):
                if s_id[i] == tid:
                    e2p[i] = cur_p
                    p2t[cur_p] = i >> Int32(2)
                    cur_p = cur_p + Int32(1)

        idx = tid
        while idx < total_exp:
            lid = s_id[idx]
            if lid < Int32(0) or lid >= Int32(self.num_local):
                e2p[idx] = Int32(-1)
            idx = idx + Int32(128)

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        ids: cute.Tensor,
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
            ids, e2p, p2t, cta_batch, cta_limit, num_ctas, num_padded, m_rows, local_start
        ).launch(
            grid=(1, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )


ML4IdsToEngineTables.kernel.set_name_prefix(
    ML4IdsToEngineTables.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------------
# 4. TP4 Single-Launch: Finalize Top-4 + Shared + Zero-Barrier 3-Slot Lamport AR + Res + RMSNorm
# ---------------------------------------------------------------------------


class ML4FusedFinalizeSharedLamportARNorm:
    """Single-launch TP4 closing kernel for Route T5 (`M <= 256`).

    Replaces `finalize` + `torch.add(routed, shared)` + `AllReduce` + `residual_add` + `RMSNorm`
    with ONE single zero-barrier 3-slot `-0.0` Lamport launch:
    1. Reads unfinalized `fc2[e2p[row, 0..3]]`, combines with `weights[row, 0..3]` + `shared[row]`.
    2. Scrubs `-0.0` -> `+0.0` and writes directly to all 4 peers' `slot = epoch % 3` slice.
    3. Polls all 4 peers' writes in local `slot = epoch % 3`, sums in FP32, fuses `+ residual`
       and `RMSNorm` -> `out`.
    4. Cleans `prev_slot = (epoch + 2) % 3` in local buffer (race-free by 3-slot ring invariant!).
    """

    def __init__(self, eps: float, slot_bytes: int, rank_bytes: int, rank: int):
        self.eps = float(eps)
        self.slot_bytes = slot_bytes
        self.rank_bytes = rank_bytes
        self.rank = rank
        self.threads = 256

    @cute.kernel
    def kernel(
        self,
        fc2: cute.Tensor,  # [cap, 6144] bf16
        e2p: cute.Tensor,  # [M * 4] int32
        weights: cute.Tensor,  # [M, 4] fp32
        shared: cute.Tensor,  # [M, 6144] bf16
        residual: cute.Tensor,  # [M, 6144] bf16 (in-place)
        norm_w: cute.Tensor,  # [6144] bf16
        out: cute.Tensor,  # [M, 6144] bf16
        lamp_mc_ptr: Int64,
        local_buf: Int64,
        state: cute.Tensor,  # [4] int32: [epoch, prev_m, arr_cnt, unused]
        m_rows: Int32,
        grid_sz: Int32,
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = SmemAllocator()
        s_warp = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        s_meta = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)

        if tid == Int32(0):
            s_meta[Int32(0)] = state[Int32(0)]  # epoch
            s_meta[Int32(1)] = state[Int32(1)]  # prev_m
        cute.arch.barrier()

        epoch = s_meta[Int32(0)]
        prev_m = s_meta[Int32(1)]
        cur_slot = epoch % Int32(3)
        prev_slot = (epoch + Int32(2)) % Int32(3)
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

        # Phase 1: Finalize top-4 + shared -> scrub -0.0 -> 1x NVSwitch hardware multicast to all 4 peers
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

        # Phase 2 (overlapped with NVSwitch flight RTT): Clean local prev_slot back to -0.0 (0x80008000)
        clr_rows = m_rows
        if prev_m > clr_rows:
            clr_rows = prev_m
        neg_zero = Int32(-2147450880)  # 0x80008000
        row = cta
        while row < clr_rows:
            rb = Int64(row) * row_bytes
            for v in cutlass.range_constexpr(3):
                off = Int64((v * 256 + tid) * 16)
                for r_id in cutlass.range_constexpr(4):
                    p_addr = local_buf + prev_off + Int64(r_id) * Int64(self.rank_bytes) + rb + off
                    _st_v4_b32_cg(p_addr, neg_zero, neg_zero, neg_zero, neg_zero)
            row = row + grid_sz

        # Phase 3: Poll all 4 peers' slices in local cur_slot, sum in FP32 -> Res + RMSNorm -> out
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

        # Last-CTA updates epoch & prev_m cleanly on device (zero host sync, CUDA Graph safe!)
        cute.arch.barrier()
        if tid == Int32(0):
            st_addr = state.iterator.toint()
            arr = _atom_add_gpu_i32(st_addr + Int64(8), Int32(1))
            if arr == grid_sz - Int32(1):
                _st_volatile_i32(st_addr + Int64(8), Int32(0))
                _st_volatile_i32(st_addr, epoch + Int32(1))
                _st_volatile_i32(st_addr + Int64(4), m_rows)

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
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
            use_pdl=TRTLLM_ENABLE_PDL,
        )


ML4FusedFinalizeSharedLamportARNorm.kernel.set_name_prefix(
    ML4FusedFinalizeSharedLamportARNorm.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


# ---------------------------------------------------------------------------
# 5. DEP4 Single-Launch: Local Finalize + NVSwitch SHARP Combine + Shared + Res + RMSNorm
# ---------------------------------------------------------------------------


class ML4Dep4FinalizeSharpCombineNorm:
    """Single-launch DEP4 closing kernel for Route D5 (`M_tot <= 512`).

    Phase 1: For each global row `tok in 0..M_tot-1`, sums ONLY this rank's active local experts
             (`p = e2p[tok*4 + k] >= 0`) from `fc2[p]` and writes directly into `symm_comb_uc[tok]`.
    Barrier: Single global NVLink barrier (`multimem.red.release.sys.add`).
    Phase 2: For each owned local row `r in 0..M_local-1`, `multimem.ld_reduce(symm_comb_mc[off+r])`
             + `shared[r]` + `residual[r]` -> `RMSNorm` -> `out[r]`.
    """

    def __init__(self, eps: float):
        self.eps = float(eps)
        self.threads = 256

    @cute.kernel
    def kernel(
        self,
        fc2: cute.Tensor,  # [cap, 6144] bf16
        e2p: cute.Tensor,  # [M_tot * 4] int32 (-1 for non-local experts)
        weights: cute.Tensor,  # [M_tot, 4] fp32
        shared: cute.Tensor,  # [M_local, 6144] bf16
        residual: cute.Tensor,  # [M_local, 6144] bf16
        norm_w: cute.Tensor,  # [6144] bf16
        out: cute.Tensor,  # [M_local, 6144] bf16
        comb_uc_ptr: Int64,
        comb_mc_ptr: Int64,
        flag_uc_ptr: Int64,
        flag_mc_ptr: Int64,
        state: cute.Tensor,  # [4] int32: [disp_ep, disp_arr, comb_ep, comb_arr]
        row_offset: Int32,
        m_local: Int32,
        m_tot: Int32,
        grid_sz: Int32,
    ):
        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
            griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = SmemAllocator()
        s_warp = smem.allocate_tensor(Float32, cute.make_layout((8,)), byte_alignment=16)
        s_done = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)

        st_addr = state.iterator.toint()
        if tid == Int32(0):
            s_done[Int32(0)] = _ld_volatile_i32(st_addr + Int64(8))
        cute.arch.barrier()
        ep = s_done[Int32(0)]

        fc2_base = fc2.iterator.toint()
        e2p_base = e2p.iterator.toint()
        w_base_rt = weights.iterator.toint()
        row_bytes = Int64(_HIDDEN * 2)

        # Phase 1: Finalize active local experts directly into symm_comb_uc[0..m_tot-1]
        tok = cta
        while tok < m_tot:
            p0 = _ld_i32_global(e2p_base + Int64(tok * Int32(4)) * Int64(4))
            p1 = _ld_i32_global(e2p_base + Int64(tok * Int32(4) + Int32(1)) * Int64(4))
            p2 = _ld_i32_global(e2p_base + Int64(tok * Int32(4) + Int32(2)) * Int64(4))
            p3 = _ld_i32_global(e2p_base + Int64(tok * Int32(4) + Int32(3)) * Int64(4))
            wt0 = _ld_f32_global(w_base_rt + Int64(tok * Int32(4)) * Int64(4))
            wt1 = _ld_f32_global(w_base_rt + Int64(tok * Int32(4) + Int32(1)) * Int64(4))
            wt2 = _ld_f32_global(w_base_rt + Int64(tok * Int32(4) + Int32(2)) * Int64(4))
            wt3 = _ld_f32_global(w_base_rt + Int64(tok * Int32(4) + Int32(3)) * Int64(4))

            dst_r = comb_uc_ptr + Int64(tok) * row_bytes
            if p0 < Int32(0) and p1 < Int32(0) and p2 < Int32(0) and p3 < Int32(0):
                z = Int32(0)
                for v in cutlass.range_constexpr(3):
                    off = Int64((v * 256 + tid) * 16)
                    _st_v4_b32(dst_r + off, z, z, z, z)
            else:
                for v in cutlass.range_constexpr(3):
                    off = Int64((v * 256 + tid) * 16)
                    acc = [Float32(0.0)] * 8
                    if p0 >= Int32(0):
                        c0 = _ld_v4_b32(fc2_base + Int64(p0) * row_bytes + off)
                        for j in cutlass.range_constexpr(4):
                            a0, a1 = _bf16x2_to_f32x2(c0[j])
                            acc[2 * j] = acc[2 * j] + wt0 * a0
                            acc[2 * j + 1] = acc[2 * j + 1] + wt0 * a1
                    if p1 >= Int32(0):
                        c1 = _ld_v4_b32(fc2_base + Int64(p1) * row_bytes + off)
                        for j in cutlass.range_constexpr(4):
                            a0, a1 = _bf16x2_to_f32x2(c1[j])
                            acc[2 * j] = acc[2 * j] + wt1 * a0
                            acc[2 * j + 1] = acc[2 * j + 1] + wt1 * a1
                    if p2 >= Int32(0):
                        c2 = _ld_v4_b32(fc2_base + Int64(p2) * row_bytes + off)
                        for j in cutlass.range_constexpr(4):
                            a0, a1 = _bf16x2_to_f32x2(c2[j])
                            acc[2 * j] = acc[2 * j] + wt2 * a0
                            acc[2 * j + 1] = acc[2 * j + 1] + wt2 * a1
                    if p3 >= Int32(0):
                        c3 = _ld_v4_b32(fc2_base + Int64(p3) * row_bytes + off)
                        for j in cutlass.range_constexpr(4):
                            a0, a1 = _bf16x2_to_f32x2(c3[j])
                            acc[2 * j] = acc[2 * j] + wt3 * a0
                            acc[2 * j + 1] = acc[2 * j + 1] + wt3 * a1
                    w_out = [_f32x2_to_bf16x2(acc[2 * j], acc[2 * j + 1]) for j in range(4)]
                    _st_v4_b32(dst_r + off, w_out[0], w_out[1], w_out[2], w_out[3])
            tok = tok + grid_sz

        # Race-free global NVLink barrier across all 4 ranks (updates comb_epoch at st_addr + 8)
        cute.arch.barrier()
        target = (ep + Int32(1)) * Int32(4)
        if tid == Int32(0):
            arr = _atom_add_gpu_i32(st_addr + Int64(12), Int32(1))
            if arr == grid_sz - Int32(1):
                _st_volatile_i32(st_addr + Int64(12), Int32(0))
                _st_volatile_i32(st_addr + Int64(8), ep + Int32(1))
                _fence_acq_rel_sys()
                _multimem_red_add_release_sys(flag_mc_ptr + Int64(4), Int32(1))
            cur = _ld_acquire_sys_i32(flag_uc_ptr + Int64(4))
            while cur < target:
                cur = _ld_acquire_sys_i32(flag_uc_ptr + Int64(4))
        cute.arch.barrier()

        # Phase 2: SHARP multimem.ld_reduce on owned rows + shared + residual + RMSNorm
        sh_base = shared.iterator.toint()
        res_base = residual.iterator.toint()
        nw_base = norm_w.iterator.toint()
        out_base = out.iterator.toint()

        r = cta
        while r < m_local:
            g_row = row_offset + r
            p_mc = comb_mc_ptr + Int64(g_row) * row_bytes
            p_sh = sh_base + Int64(r) * row_bytes
            sum_vecs = []
            for v in cutlass.range_constexpr(3):
                off = Int64((v * 256 + tid) * 16)
                rt = _multimem_ld_reduce_bf16x8(p_mc + off)
                sh = _ld_v4_b32(p_sh + off)
                packed = []
                for j in cutlass.range_constexpr(4):
                    a0, a1 = _bf16x2_to_f32x2(rt[j])
                    b0, b1 = _bf16x2_to_f32x2(sh[j])
                    packed.append(_f32x2_to_bf16x2(a0 + b0, a1 + b1))
                sum_vecs.append(tuple(packed))
            _row_res_norm_epilogue(
                r, tid, lane, warp, s_warp, sum_vecs, res_base, nw_base, out_base, self.eps
            )
            r = r + grid_sz

        if cutlass.const_expr(TRTLLM_ENABLE_PDL):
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
        comb_uc_ptr: Int64,
        comb_mc_ptr: Int64,
        flag_uc_ptr: Int64,
        flag_mc_ptr: Int64,
        state: cute.Tensor,
        row_offset: Int32,
        m_local: Int32,
        m_tot: Int32,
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
            comb_uc_ptr,
            comb_mc_ptr,
            flag_uc_ptr,
            flag_mc_ptr,
            state,
            row_offset,
            m_local,
            m_tot,
            grid_sz,
        ).launch(
            grid=(grid_sz, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=TRTLLM_ENABLE_PDL,
        )


ML4Dep4FinalizeSharpCombineNorm.kernel.set_name_prefix(
    ML4Dep4FinalizeSharpCombineNorm.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


# ---------------------------------------------------------------------------
# Compiled Kernel Caches & Persistent Decode Workspace
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _compile_fast_router_quant(device: int):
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
        ML4FastRouterQuant(_HIDDEN),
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
def _compile_topk_preroute(num_local: int, max_m: int, device: int):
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
        ML4TopKAndPreRoute(num_local, max_m),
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
def _compile_ids_to_tables(num_local: int, max_m: int, device: int):
    m = cute.sym_int32()
    e2p_n = cute.sym_int32()
    p2t_n = cute.sym_int32()
    cta_n = cute.sym_int32()
    ids = make_fake_compact_tensor(Int32, (m, _TOP_K), stride_order=(1, 0), assumed_align=16)
    e2p = make_fake_compact_tensor(Int32, (e2p_n,), stride_order=(0,), assumed_align=4)
    p2t = make_fake_compact_tensor(Int32, (p2t_n,), stride_order=(0,), assumed_align=4)
    cb = make_fake_compact_tensor(Int32, (cta_n,), stride_order=(0,), assumed_align=4)
    cl = make_fake_compact_tensor(Int32, (cta_n,), stride_order=(0,), assumed_align=4)
    nc = make_fake_compact_tensor(Int32, (1,), stride_order=(0,), assumed_align=4)
    np = make_fake_compact_tensor(Int32, (1,), stride_order=(0,), assumed_align=4)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        ML4IdsToEngineTables(num_local, max_m),
        ids,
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
def _compile_finalize_lamport(eps: float, slot_bytes: int, rank_bytes: int, rank: int, device: int):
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
        ML4FusedFinalizeSharedLamportARNorm(eps, slot_bytes, rank_bytes, rank),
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


@lru_cache(maxsize=8)
def _compile_dep4_finalize_sharp(eps: float, device: int):
    cap = cute.sym_int32()
    m_tot = cute.sym_int32()
    m_loc = cute.sym_int32()
    e2p_n = cute.sym_int32()
    fc2 = make_fake_compact_tensor(BFloat16, (cap, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    e2p = make_fake_compact_tensor(Int32, (e2p_n,), stride_order=(0,), assumed_align=4)
    wts = make_fake_compact_tensor(Float32, (m_tot, _TOP_K), stride_order=(1, 0), assumed_align=16)
    sh = make_fake_compact_tensor(BFloat16, (m_loc, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    rs = make_fake_compact_tensor(BFloat16, (m_loc, _HIDDEN), stride_order=(1, 0), assumed_align=16)
    nw = make_fake_compact_tensor(BFloat16, (_HIDDEN,), stride_order=(0,), assumed_align=16)
    out = make_fake_compact_tensor(
        BFloat16, (m_loc, _HIDDEN), stride_order=(1, 0), assumed_align=16
    )
    st = make_fake_compact_tensor(Int32, (4,), stride_order=(0,), assumed_align=16)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        ML4Dep4FinalizeSharpCombineNorm(eps),
        fc2,
        e2p,
        wts,
        sh,
        rs,
        nw,
        out,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        st,
        Int32(0),
        Int32(1),
        Int32(1),
        Int32(1),
        stream,
        options="--enable-tvm-ffi",
    )


def fast_router_quant(
    x: torch.Tensor,
    w_rm: torch.Tensor,
    gscale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-wave 128+M CTA router GEMV + NVFP4 quant (`M <= 64`)."""
    m = x.shape[0]
    dev = x.device
    logits = torch.empty((m, _NUM_EXPERTS), dtype=torch.float32, device=dev)
    xq = torch.empty((m, _HIDDEN // 2), dtype=torch.uint8, device=dev)
    xsf = torch.empty((m, _HIDDEN // _SF_VEC), dtype=torch.uint8, device=dev)
    if m > 0:
        _compile_fast_router_quant(dev.index)(x, w_rm, gscale, logits, xq, xsf, m)
    return logits, xq, xsf


@dataclass
class ML4PersistentDecodeWorkspace:
    """Zero-allocation persistent workspace for Route T5 (TP4) and Route D5 (DEP4)."""

    rank: int
    world: int
    num_local: int
    inter: int
    max_m: int
    eps: float
    num_sms: int
    # Engine persistent state & scratch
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
    # TP4 3-slot Lamport symmetric ring (allocated only when tp4=True)
    lamport_buf: Optional[torch.Tensor] = None
    lamport_mc_ptr: int = 0
    local_lamport_ptr: int = 0
    slot_bytes: int = 0
    rank_bytes: int = 0
    lamport_state: Optional[torch.Tensor] = None
    # Compiled kernels
    fn_router_q: object = None
    fn_topk_pre: object = None
    fn_ids_tbl: object = None
    fn_fin_lamp: object = None
    fn_dep4_fin: object = None

    @classmethod
    def create(
        cls,
        *,
        rank: int,
        world: int,
        num_local: int,
        inter: int,
        max_m: int = 256,
        eps: float = 1e-5,
        tp4: bool = True,
        group=None,
        device: Optional[torch.device] = None,
    ) -> Optional["ML4PersistentDecodeWorkspace"]:
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        from ._lamport_topology import check_lamport_topology

        if world != 4 or torch.cuda.get_device_capability() != (10, 3):
            return None
        dev = device or torch.device("cuda", torch.cuda.current_device())
        num_sms = torch.cuda.get_device_properties(dev).multi_processor_count

        lamport_buf = None
        lamport_mc_ptr = 0
        local_lamport_ptr = 0
        slot_bytes = 0
        rank_bytes = 0
        lamport_state = None
        fn_fin_lamp = None

        if tp4:
            try:
                ensure_process_group(rank, world)
                if group is None:
                    group = dist.group.WORLD
                gname = getattr(group, "group_name", group)
                probe = symm_mem.empty((1,), dtype=torch.int32, device=dev)
                check_lamport_topology(probe, world)
                del probe
                rank_bytes = max_m * _HIDDEN * 2
                slot_bytes = world * rank_bytes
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
            if int(agreed.item()) == 0:
                return None
            local_lamport_ptr = int(lamport_buf.data_ptr())
            lamport_state = torch.zeros((4,), dtype=torch.int32, device=dev)
            dist.barrier(group=group)
            fn_fin_lamp = _compile_finalize_lamport(eps, slot_bytes, rank_bytes, rank, dev.index)

        max_cap = max_num_tiles(max_m, _TOP_K, num_local, _TILE) * _TILE
        tbl_len = sum(prerouted_table_sizes(max_m, _TOP_K, num_local, _TILE))

        engine_state = new_state(dev)
        h_buf = torch.empty((max_cap, inter // 2), dtype=torch.uint8, device=dev)
        hsf_buf = torch.empty((max_cap * inter // _SF_VEC,), dtype=torch.uint8, device=dev)
        fc2_buf = torch.empty((max_cap, _HIDDEN), dtype=torch.bfloat16, device=dev)
        tables_buf = torch.empty((tbl_len,), dtype=torch.int32, device=dev)
        logits_buf = torch.empty((max_m, _NUM_EXPERTS), dtype=torch.float32, device=dev)
        xq_buf = torch.empty((max_m, _HIDDEN // 2), dtype=torch.uint8, device=dev)
        xsf_buf = torch.empty((max_m, _HIDDEN // _SF_VEC), dtype=torch.uint8, device=dev)
        ids_buf = torch.empty((max_m, _TOP_K), dtype=torch.int32, device=dev)
        w_buf = torch.empty((max_m, _TOP_K), dtype=torch.float32, device=dev)

        return cls(
            rank=rank,
            world=world,
            num_local=num_local,
            inter=inter,
            max_m=max_m,
            eps=eps,
            num_sms=num_sms,
            engine_state=engine_state,
            h_buf=h_buf,
            hsf_buf=hsf_buf,
            fc2_buf=fc2_buf,
            tables_buf=tables_buf,
            logits_buf=logits_buf,
            xq_buf=xq_buf,
            xsf_buf=xsf_buf,
            ids_buf=ids_buf,
            w_buf=w_buf,
            lamport_buf=lamport_buf,
            lamport_mc_ptr=lamport_mc_ptr,
            local_lamport_ptr=local_lamport_ptr,
            slot_bytes=slot_bytes,
            rank_bytes=rank_bytes,
            lamport_state=lamport_state,
            fn_router_q=_compile_fast_router_quant(dev.index),
            fn_topk_pre=_compile_topk_preroute(num_local, max_m, dev.index),
            fn_ids_tbl=_compile_ids_to_tables(num_local, max_m, dev.index),
            fn_fin_lamp=fn_fin_lamp,
            fn_dep4_fin=_compile_dep4_finalize_sharp(eps, dev.index),
        )

    def _pick_engine_cfg(self, m: int) -> Tuple[int, int]:
        if m <= 16:
            return 16, 512
        if m <= 224:
            return 32, 512
        return 64, 256

    def run_tp4(
        self,
        o: torch.Tensor,
        router_rm: torch.Tensor,
        router_col: torch.Tensor,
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
        shared_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """TP4 Route T5: FastRouterQuant -> TopKPreRoute -> moe_nvfp4_engine -> FusedFinalizeLamport."""
        m = o.shape[0]
        assert m <= self.max_m
        e2p, p2t, batch, limit, nct, npad = prerouted_table_views(
            self.tables_buf, m, _TOP_K, self.num_local, _TILE
        )
        if m <= 8:
            lg = self.logits_buf[:m]
            xq = self.xq_buf[:m]
            xsf = self.xsf_buf[:m]
            ids = self.ids_buf[:m]
            wts = self.w_buf[:m]
            self.fn_router_q(o, router_rm, gscale, lg, xq, xsf, m)
            self.fn_topk_pre(lg, ids, wts, e2p, p2t, batch, limit, nct, npad, m, 0)
        else:
            ids, wts, xq, xsf = fused_router_topk_nvfp4_quant(
                o, router_rm, gscale, swizzled_sf=False, weights_dtype=torch.float32
            )
            self.fn_ids_tbl(ids, e2p, p2t, batch, limit, nct, npad, m, 0)

        cap = max_num_tiles(m, _TOP_K, self.num_local, _TILE) * _TILE
        n_max, tile_k = self._pick_engine_cfg(m)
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
            tile_k=tile_k,
            release_after_wait=False,
            spare_sms=eff_spare,
        )

        if shared_stream is not None:
            torch.cuda.current_stream().wait_stream(shared_stream)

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

    def run_dep4_moe_and_combine(
        self,
        xq_all: torch.Tensor,
        xs_all: torch.Tensor,
        ids_all: torch.Tensor,
        w_all: torch.Tensor,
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
        dep_ws,
        row_offset: int,
        num_local_rows: int,
        slot: int,
        *,
        local_start: int,
        spare_sms: int = 8,
        shared_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """DEP4 Route D5: IdsToTables -> moe_nvfp4_engine (32 local experts) -> FusedFinalizeSharpCombineNorm."""
        m_tot = xq_all.shape[0]
        assert m_tot <= self.max_m
        e2p, p2t, batch, limit, nct, npad = prerouted_table_views(
            self.tables_buf, m_tot, _TOP_K, self.num_local, _TILE
        )
        self.fn_ids_tbl(ids_all, e2p, p2t, batch, limit, nct, npad, m_tot, local_start)

        cap = max_num_tiles(m_tot, _TOP_K, self.num_local, _TILE) * _TILE
        n_max, tile_k = self._pick_engine_cfg(m_tot)
        fc2 = self.fc2_buf[:cap]
        moe_nvfp4_engine(
            xq_all,
            xs_all,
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
            tile_k=tile_k,
            release_after_wait=False,
            spare_sms=spare_sms,
        )

        if shared_stream is not None:
            torch.cuda.current_stream().wait_stream(shared_stream)

        s = slot & 1
        comb_slot_bytes = dep_ws.max_total_rows * _HIDDEN * 2
        comb_uc = int(dep_ws.comb_buf.data_ptr()) + s * comb_slot_bytes
        comb_mc = dep_ws.comb_mc + s * comb_slot_bytes
        grid_sz = min(max(m_tot, num_local_rows, 1), min(dep_ws.num_sms, 128))
        self.fn_dep4_fin(
            fc2,
            e2p,
            w_all,
            shared,
            residual,
            norm_w,
            out,
            comb_uc,
            comb_mc,
            dep_ws.flag_uc,
            dep_ws.flag_mc,
            dep_ws.state,
            row_offset,
            num_local_rows,
            m_tot,
            grid_sz,
        )
        return out
