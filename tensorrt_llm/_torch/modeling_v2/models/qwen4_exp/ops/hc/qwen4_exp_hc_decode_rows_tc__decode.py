# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode hyper-connection site for 1..16 rows on warp tensor cores: two PDL launches, the
first emitting the bottleneck `low`, the second the up projection, gate and stream mean.
The NVFP4 tp1 target's `qwen4_exp_hc_decode_rows_tc` kernels, bf16 variants only (the routed
experts' output arrives finalized and summed; the mix feeds bf16 blocks).

first (`_First2`): a (2 K halves x 4 streams) cluster per 24-column chunk forms the injection,
the per-stream sums of squares and `y = bf16(x * (1 + w))` and multiplies `y` by the weight
rows on mma.sync; cluster rank o reduces rows (2o, 2o+1) into `rstd_s = (ss_s / H + eps)^-1/2`,
the logits `z = sum_s rstd_s (P_s,0 + P_s,1) / C`, `low = bf16(silu(z))` (columns < rank: 320 on
Qwen3.8-Flash-Next, 256 on Qwen4-35B-A3B) and the injection weights `2 sigmoid(z)` (the next C).
mix (`_Mix2`): the up projection of `low`, gate x normed, the stream mean.

`hc_out` is bitwise `qwen4_exp_hc_inject_norm`'s; the rest is bf16 operands on tensor cores
with fp32 accumulation (1-2 bf16 ulp of the float64 composition).
"""

from __future__ import annotations

import functools
import os

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass import const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_inject_norm import (
    _asm,
    _mapa,
    _sigmoid,
)

_PDL = bool(get_env_enable_pdl())

#: Qwen3.8-Flash-Next's hyper-connection bottleneck width (Qwen4-35B-A3B: 256, hidden 2048).
RANK = 320
#: (hidden, rank) pairs compiled for: Qwen3.8-Flash-Next and Qwen4-35B-A3B.
GEOMETRIES = ((2560, 320), (2048, 256))
#: Rows a launch serves (one m16 MMA tile).
MAX_ROWS = 16
M = 16
VEC = 8
PAD = 8
KH = 2  # K halves
KHW = 1280  # Qwen3.8's K half (`_First2.khw` = hidden / KH)
NC = 24  # columns a CTA
NCH = 14  # 14 x 24 = 336 >= 324 (`_First2.nch` = ceil(n_cols / NC))
WARPS = 8
THREADS = WARPS * 32
KW = KHW // WARPS  # K a warp (`_First2.kw`)
CL = KH * 4  # cluster size
RPO = M // CL
#: Item iterations a thread whose activation loads issue together (all of them at <= 16 rows).
GROUP_IT = 10
#: Rows of First2's A stage allocated at least; the footprint leaves an SM room for the mix CTAs.
A_MIN_ROWS = 8
BLOCK_H = 16
#: Opt-in Track T2 switches (default OFF = 0), matching `qwen4_exp_hc_decode_rows_tc.py`.
HC_MIX2_1WAVE_ENV = "TRTLLM_QWEN4_EXP_HC_MIX2_1WAVE"
HC_FIRST2_FAST_ENV = "TRTLLM_QWEN4_EXP_HC_FIRST2_FAST"
_FIRST2_SMEM_FLOOR = 115 * 1024


def _hc_mix2_1wave_enabled() -> bool:
    return os.environ.get(HC_MIX2_1WAVE_ENV, "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def _hc_first2_fast_enabled() -> bool:
    return os.environ.get(HC_FIRST2_FAST_ENV, "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


@dsl_user_op
def _mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, *, loc=None, ip=None):
    ty = T.f32()
    res = _asm(
        llvm.StructType.get_literal([ty] * 4),
        [
            cutlass.Int32(a0),
            cutlass.Int32(a1),
            cutlass.Int32(a2),
            cutlass.Int32(a3),
            cutlass.Int32(b0),
            cutlass.Int32(b1),
            cutlass.Float32(d0),
            cutlass.Float32(d1),
            cutlass.Float32(d2),
            cutlass.Float32(d3),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        loc,
        ip,
    )
    return [cutlass.Float32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _ldmatrix_x4(addr, *, loc=None, ip=None):
    ty = T.i32()
    res = _asm(
        llvm.StructType.get_literal([ty] * 4),
        [cutlass.Int32(addr)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
        side_effects=True,
    )
    return [cutlass.Int32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _ldmatrix_x2(addr, *, loc=None, ip=None):
    ty = T.i32()
    res = _asm(
        llvm.StructType.get_literal([ty] * 2),
        [cutlass.Int32(addr)],
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, [$2];",
        "=r,=r,r",
        loc,
        ip,
        side_effects=True,
    )
    return [cutlass.Int32(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(2)]


@dsl_user_op
def _cp_async_cg_16(smem_addr, gmem_addr, *, loc=None, ip=None):
    _asm(
        T.i32(),
        [cutlass.Int32(smem_addr), cutlass.Int64(gmem_addr)],
        "{ cp.async.cg.shared.global [$1], [$2], 16; mov.u32 $0, 0; }",
        "=r,r,l",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _st_async_f32(addr, val, mbar, *, loc=None, ip=None):
    """4 bytes into a cluster CTA's shared memory, completing on that CTA's mbarrier."""
    _asm(
        T.i32(),
        [cutlass.Int32(addr), cutlass.Float32(val), cutlass.Int32(mbar)],
        "{ st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [$1], $2, [$3]; "
        "mov.u32 $0, 0; }",
        "=r,r,f,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _mbar_init_tx(mbar, nbytes, *, loc=None, ip=None):
    """Init an mbarrier (one arrival), make it visible to the cluster, arrive expecting
    `nbytes` of transactions."""
    _asm(
        T.i32(),
        [cutlass.Int32(mbar), cutlass.Int32(nbytes)],
        "{ mbarrier.init.shared::cta.b64 [$1], 1; fence.mbarrier_init.release.cluster; "
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$1], $2; mov.u32 $0, 0; }",
        "=r,r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _mbar_wait0(mbar, *, loc=None, ip=None):
    """Wait (CTA scope) for phase 0 of an mbarrier that this CTA's own bulk copies complete."""
    _asm(
        T.i32(),
        [cutlass.Int32(mbar)],
        "{ .reg .pred p; WAIT: mbarrier.try_wait.parity.shared::cta.b64 p, [$1], 0; "
        "@!p bra WAIT; mov.u32 $0, 0; }",
        "=r,r",
        loc,
        ip,
        side_effects=True,
    )


@dsl_user_op
def _bulk_g2s(dst, src, nbytes: int, mbar, *, loc=None, ip=None):
    """One non-tensor bulk copy global -> this CTA's shared memory, completing on `mbar`."""
    _asm(
        T.i32(),
        [cutlass.Int32(dst), cutlass.Int64(src), cutlass.Int32(mbar)],
        "{ cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$1], [$2], "
        + str(nbytes)
        + ", [$3]; mov.u32 $0, 0; }",
        "=r,r,l,r",
        loc,
        ip,
        side_effects=True,
    )


def chunks(n_cols: int) -> int:
    """N chunks of NC columns a launch runs over `n_cols` columns (14 for Qwen3.8's 320 / 324)."""
    return -(-n_cols // NC)


class _First2:
    def __init__(self, *, hidden, rank, n_cols, rows, inject, combine, pdl, smem_floor=0):
        assert (hidden, rank) in GEOMETRIES and rows <= M
        assert inject or not combine, "the combine forms the injected block output"
        self.hidden, self.rank, self.n_cols, self.rows = hidden, rank, n_cols, rows
        self.inject, self.combine, self.pdl = inject, combine, pdl
        self.smem_floor = smem_floor
        self.khw = hidden // KH
        self.kw = self.khw // WARPS
        self.nch = chunks(n_cols)
        # A warp's K slice is whole m16n8k16 steps; 16 threads a row sum whole vectors.
        assert self.kw % 16 == 0 and (self.khw // VEC) % (THREADS // M) == 0
        self.ld = self.khw + PAD
        self.rld = NC + 2  # pushed slot: NC partials + the sum of squares (+pad)

    def smem_bytes(self):
        def r(n):
            return -(-n // 128) * 128

        assert WARPS * M * NC * 4 + M * NC * 4 <= NC * self.ld * 2
        b = r(max(self.rows, A_MIN_ROWS) * self.ld * 2) + r(NC * self.ld * 2)
        b += r(self.rows * (self.khw // VEC) * 4)
        b += r(CL * RPO * self.rld * 4) + r(M * 4)
        b += r(self.khw * 2)  # the norm-weight slice
        return max(b + 256 + 128, self.smem_floor)

    @cute.jit
    def __call__(
        self,
        mHc,
        mBlock,
        mInj,
        mShared,
        mGate,
        mNorm,
        mW,
        mHcOut,
        mLow,
        mInjOut,
        mRstd,
        eps: cutlass.Float32,
        stream: cuda_drv.CUstream,
    ):
        mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
            cute.make_layout((1, 1, 1)),
        )
        g2s = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.BFloat16, num_bits_per_copy=128)
        self.kernel(
            mHc,
            mBlock,
            mInj,
            mShared,
            mGate,
            mNorm,
            mW,
            mHcOut,
            mLow,
            mInjOut,
            mRstd,
            eps,
            mma,
            g2s,
        ).launch(
            grid=[KH, 4, self.nch],
            block=[THREADS, 1, 1],
            cluster=[KH, 4, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        mHc,
        mBlock,
        mInj,
        mShared,
        mGate,
        mNorm,
        mW,
        mHcOut,
        mLow,
        mInjOut,
        mRstd,
        eps: cutlass.Float32,
        mma: cute.TiledMma,
        g2s: cute.CopyAtom,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        kh, s, nc = cute.arch.block_idx()
        warp_i = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        rows: cutlass.Constexpr = self.rows
        hidden: cutlass.Constexpr = self.hidden
        rank: cutlass.Constexpr = self.rank
        n_cols: cutlass.Constexpr = self.n_cols
        ld: cutlass.Constexpr = self.ld
        rld: cutlass.Constexpr = self.rld
        khw: cutlass.Constexpr = self.khw
        kw: cutlass.Constexpr = self.kw
        nvec: cutlass.Constexpr = khw // VEC
        k0 = kh * khw
        n0 = nc * NC
        me = kh + KH * s  # cluster rank

        smem = cutlass.utils.SmemAllocator()
        # sA holds the R live rows only; the MMA's 16-row A view runs on into sW (rows past R
        # are garbage, their outputs discarded: the MMA's rows are independent).
        sA = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout((max(rows, A_MIN_ROWS), khw), stride=(ld, 1)),
            byte_alignment=128,
        )
        sW = smem.allocate_tensor(
            cutlass.BFloat16, cute.make_layout((NC, khw), stride=(ld, 1)), byte_alignment=128
        )
        sSs = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((rows, nvec), stride=(nvec, 1)), byte_alignment=128
        )
        # The warps' partials and their sum reuse sW once every warp holds its B fragment.
        wp_ptr = cute.recast_ptr(sW.iterator, dtype=cutlass.Float32)
        sWp = cute.make_tensor(wp_ptr, cute.make_layout((WARPS, M, NC), stride=(M * NC, NC, 1)))
        sAcc = cute.make_tensor(wp_ptr + WARPS * M * NC, cute.make_layout((M, NC), stride=(NC, 1)))
        sRed = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((CL, RPO, rld), stride=(RPO * rld, rld, 1)),
            byte_alignment=128,
        )
        sSsr = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((M,), stride=(1,)), byte_alignment=128
        )
        sNw = smem.allocate_tensor(
            cutlass.BFloat16, cute.make_layout((1, khw), stride=(khw, 1)), byte_alignment=128
        )
        sBar = smem.allocate_tensor(cutlass.Int64, cute.make_layout((2,)), byte_alignment=8)
        rbar = cutlass.Int32(sBar.iterator.toint())
        wbar = rbar + 8  # the weight rows' bulk copies
        rbar_ptr = sBar.iterator  # pointer form for the cluster-scope wait below
        # This CTA receives rows [me * RPO, me * RPO + RPO) of the cluster's partials from all CL
        # CTAs, by st.async on `rbar` (no cluster barrier after the pushes).
        rows_me = cutlass.max(cutlass.min(cutlass.Int32(RPO), rows - me * RPO), cutlass.Int32(0))
        if tidx == 0:
            _mbar_init_tx(rbar, rows_me * (CL * (NC + 1) * 4))
            _mbar_init_tx(wbar, NC * khw * 2)
        cute.arch.cluster_arrive()

        # 1. Before the wait: the norm weight's slice (its own cp.async group, waited on right
        # after the PDL wait), then the CTA's 24 weight rows over its K half.
        nw_vec = cute.logical_divide(mNorm, (None, VEC))
        snw_vec = cute.logical_divide(sNw, (None, VEC))
        if tidx < khw // VEC:
            cute.copy(
                g2s,
                nw_vec[0, (None, (s * hidden + k0) // VEC + tidx)],
                snw_vec[0, (None, tidx)],
            )
        cute.arch.cp_async_commit_group()
        # One bulk copy a weight row (khw bf16: 2560 B on Qwen3.8) into its padded shared row,
        # completing on `wbar`.
        col0 = (s * hidden + k0) // VEC
        if tidx == 0:
            w_base = mW.iterator.toint() + cutlass.Int64(col0 * VEC * 2)
            sw_base = cutlass.Int32(sW.iterator.toint())
            for n in cutlass.range_constexpr(NC):
                _bulk_g2s(
                    sw_base + n * (ld * 2),
                    w_base + cutlass.Int64(n0 + n) * (4 * hidden * 2),
                    khw * 2,
                    wbar,
                )
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        # 2. The K half's injection, sums of squares, y (bf16) into sA. A thread issues all
        # loads of a group of GROUP_IT items before using the first: one L2 round trip a group.
        hc_vec = cute.logical_divide(mHc, (None, VEC))
        b_vec = cute.logical_divide(mBlock, (None, VEC))
        sh_vec = cute.logical_divide(mShared, (None, VEC))
        o_vec = cute.logical_divide(mHcOut, (None, VEC))
        sa_vec = cute.logical_divide(sA, (None, VEC))
        items: cutlass.Constexpr = rows * nvec
        n_it: cutlass.Constexpr = -(-items // THREADS)
        cute.arch.cp_async_wait_group(0)  # the norm slice (the weights land on `wbar`)
        cute.arch.sync_threads()
        nwr = cute.make_rmem_tensor(cute.make_layout((VEC,), stride=(1,)), cutlass.BFloat16)
        outr = cute.make_rmem_tensor(cute.make_layout((VEC,), stride=(1,)), cutlass.BFloat16)
        yr = cute.make_rmem_tensor(cute.make_layout((VEC,), stride=(1,)), cutlass.BFloat16)
        for g0 in cutlass.range_constexpr(0, n_it, GROUP_IT):
            g_n: cutlass.Constexpr = min(GROUP_IT, n_it - g0)
            xg = cute.make_rmem_tensor(
                cute.make_layout((g_n, VEC), stride=(VEC, 1)), cutlass.BFloat16
            )
            bg = cute.make_rmem_tensor(
                cute.make_layout((g_n, VEC), stride=(VEC, 1)), cutlass.BFloat16
            )
            shg = cute.make_rmem_tensor(
                cute.make_layout((g_n, VEC), stride=(VEC, 1)), cutlass.BFloat16
            )
            ig = cute.make_rmem_tensor(cute.make_layout((g_n,), stride=(1,)), cutlass.Float32)
            zg = cute.make_rmem_tensor(cute.make_layout((g_n,), stride=(1,)), cutlass.Float32)
            for k in cutlass.range_constexpr(g_n):
                # Past the last item a thread reads the last item's operands (unused).
                c = cutlass.min(tidx + (g0 + k) * THREADS, cutlass.Int32(items - 1))
                r = c // nvec
                p = c % nvec
                cute.autovec_copy(hc_vec[r, (None, col0 + p)], xg[k, None])
                if const_expr(self.inject):
                    cute.autovec_copy(b_vec[r, (None, k0 // VEC + p)], bg[k, None])
                    ig[k] = mInj[r, s].to(cutlass.Float32)
                    if const_expr(self.combine):
                        cute.autovec_copy(sh_vec[r, (None, k0 // VEC + p)], shg[k, None])
                        zg[k] = mGate[r, 0].to(cutlass.Float32)
            for k in cutlass.range_constexpr(g_n):
                c = tidx + (g0 + k) * THREADS
                if c < items:
                    r = c // nvec
                    p = c % nvec
                    cute.autovec_copy(snw_vec[0, (None, p)], nwr)
                    ssum = cutlass.Float32(0.0)
                    if const_expr(self.inject):
                        g = ig[k]
                        if const_expr(self.combine):
                            # `tl.sigmoid`'s instructions, so the combine (and so `hc_out`)
                            # is bitwise `qwen4_exp_hc_inject_norm`'s.
                            sg = _sigmoid(zg[k])
                        for v in cutlass.range_constexpr(VEC):
                            bv = bg[k, v].to(cutlass.Float32)
                            if const_expr(self.combine):
                                # The MoE block output, rounded once.
                                bv = (
                                    cute.math.fma(sg, shg[k, v].to(cutlass.Float32), bv)
                                    .to(cutlass.BFloat16)
                                    .to(cutlass.Float32)
                                )
                            outr[v] = cute.math.fma(bv, g, xg[k, v].to(cutlass.Float32)).to(
                                cutlass.BFloat16
                            )
                        if nc == 0:
                            cute.autovec_copy(outr, o_vec[r, (None, col0 + p)])
                    else:
                        for v in cutlass.range_constexpr(VEC):
                            outr[v] = xg[k, v]
                    for v in cutlass.range_constexpr(VEC):
                        xv = outr[v].to(cutlass.Float32)
                        ssum = xv * xv + ssum
                        yr[v] = (xv * (1.0 + nwr[v].to(cutlass.Float32))).to(cutlass.BFloat16)
                    cute.autovec_copy(yr, sa_vec[r, (None, p)])
                    sSs[r, p] = ssum
        _mbar_wait0(wbar)
        cute.arch.sync_threads()

        # 3. Warp w: rows x its kw-wide K slice (160 on Qwen3.8, 128 on Qwen4) x the 24 columns;
        # the warps' partials summed in warp order; the K half's sums of squares per row.
        # The warp's K slice: kw * 2-byte offsets, so 16-byte aligned (ldmatrix rows).
        a_w = cute.make_tensor(
            cute.make_ptr(
                cutlass.BFloat16,
                sA.iterator.toint() + warp_i * (kw * 2),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((M, kw), stride=(ld, 1)),
        )
        b_w = cute.make_tensor(
            cute.make_ptr(
                cutlass.BFloat16,
                sW.iterator.toint() + warp_i * (kw * 2),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((NC, kw), stride=(ld, 1)),
        )
        thr = mma.get_slice(lane)
        tCsA = thr.partition_A(a_w)
        tCrA = thr.make_fragment_A(tCsA)
        tCsB = thr.partition_B(b_w)
        tCrB = thr.make_fragment_B(tCsB)
        # Fragments by ldmatrix (4 / 2 8x8 matrices an instruction).
        ldsm_a = cute.make_tiled_copy_A(
            cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16), mma
        )
        ldsm_b = cute.make_tiled_copy_B(
            cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 2), cutlass.BFloat16), mma
        )
        cpa = ldsm_a.get_slice(lane)
        cpb = ldsm_b.get_slice(lane)
        cute.copy(ldsm_a, cpa.partition_S(a_w), cpa.retile(tCrA))
        cute.copy(ldsm_b, cpb.partition_S(b_w), cpb.retile(tCrB))
        acc = cute.make_rmem_tensor(thr.partition_shape_C((M, NC)), cutlass.Float32)
        acc.fill(0.0)
        cute.gemm(mma, acc, tCrA, tCrB, acc)
        cute.arch.sync_threads()  # every warp's fragments are loaded: sW may be reused
        co = thr.partition_C(cute.make_identity_tensor((M, NC)))
        for j in cutlass.range_constexpr(cute.size(acc)):
            rr, nn = co[j]
            sWp[warp_i, rr, nn] = acc[j]
        # Sums of squares: 16 threads a row (nvec / 16 vectors each), then a 16-lane butterfly.
        segs: cutlass.Constexpr = THREADS // M
        per_seg: cutlass.Constexpr = nvec // segs
        rq = tidx // segs
        sq = tidx % segs
        t = cutlass.Float32(0.0)
        if rq < rows:
            for p in cutlass.range_constexpr(per_seg):
                t = t + sSs[rq, sq * per_seg + p]
        t = cute.arch.warp_reduction_sum(t, threads_in_group=segs)
        if sq == 0:
            if rq < rows:
                sSsr[rq] = t
        cute.arch.sync_threads()
        for i in cutlass.range_constexpr(-(-(M * NC) // THREADS)):
            e = tidx + i * THREADS
            if e < M * NC:
                rr = e // NC
                nn = e % NC
                t = cutlass.Float32(0.0)
                for w in cutlass.range_constexpr(WARPS):
                    t = t + sWp[w, rr, nn]
                sAcc[rr, nn] = t
        cute.arch.sync_threads()

        # 4. Push rows (2o, 2o+1) (and their sums of squares) to cluster rank o, slot `me`.
        cute.arch.cluster_wait()
        red_addr = cutlass.Int32(sRed.iterator.toint())
        per: cutlass.Constexpr = RPO * (NC + 1)
        for it in cutlass.range_constexpr(-(-(CL * per) // THREADS)):
            c = tidx + it * THREADS
            if c < CL * per:
                o = c // per
                rem = c % per
                rl = rem // (NC + 1)
                nn = rem % (NC + 1)
                rr = o * RPO + rl
                if rr < rows:
                    v = cutlass.Float32(0.0)
                    if nn < NC:
                        v = sAcc[rr, nn]
                    else:
                        v = sSsr[rr]
                    dst = red_addr + ((me * RPO + rl) * rld + nn) * 4
                    _st_async_f32(_mapa(dst, o), v, _mapa(rbar, o))
        # The cluster's partials for this rank's rows have landed: the peers pushed them by
        # st.async, whose complete-tx releases at cluster scope, so a relaxed cluster-scope wait
        # followed by an acquire fence restricted to shared::cluster is the ISA's acquire pattern
        # for it (and, unlike .acquire.cluster on the wait, costs no L1 invalidate).
        while not prims.mbarrier_try_wait_parity(
            rbar_ptr,
            0,
            scope=prims.MBarrierScope.CLUSTER,
            order=prims.MemOrder.RELAXED,
        ):
            pass
        prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)

        # 5. Rank `me` finishes rows (2 me, 2 me + 1): rstd per stream, the logits, low / injection.
        for it in cutlass.range_constexpr(-(-(RPO * NC) // THREADS)):
            c = tidx + it * THREADS
            if c < RPO * NC:
                rl = c // NC
                nn = c % NC
                rr = me * RPO + rl
                col = n0 + nn
                if rr < rows:
                    if col < n_cols:
                        z = cutlass.Float32(0.0)
                        for st in cutlass.range_constexpr(4):
                            ssv = sRed[KH * st, rl, NC] + sRed[KH * st + 1, rl, NC]
                            rs = cute.math.rsqrt(ssv / hidden + eps)
                            z = (sRed[KH * st, rl, nn] + sRed[KH * st + 1, rl, nn]) * rs + z
                        z = z * 0.25
                        sig = 1.0 / (1.0 + cute.math.exp(-z))
                        if col < rank:
                            mLow[rr, col] = (z * sig).to(cutlass.BFloat16)
                        else:
                            mInjOut[rr, col - rank] = (2.0 * sig).to(cutlass.BFloat16)
        if nc == 0:
            if tidx < RPO * 4:
                rl = tidx // 4
                st = tidx % 4
                rr = me * RPO + rl
                if rr < rows:
                    ssv = sRed[KH * st, rl, NC] + sRed[KH * st + 1, rl, NC]
                    mRstd[rr, st] = cute.math.rsqrt(ssv / hidden + eps)


def _dl(t: torch.Tensor, align: int = 16):
    return from_dlpack(t, assumed_align=align)


@functools.lru_cache(maxsize=None)
def _compiled_first(
    hidden,
    hc_count,
    rank,
    n_cols,
    n_wrows,
    rows,
    inject,
    combine,
    pdl,
    hc_stride,
    block_stride,
    gate_stride,
    smem_floor=0,
):
    kern = _First2(
        hidden=hidden,
        rank=rank,
        n_cols=n_cols,
        rows=rows,
        inject=inject,
        combine=combine,
        pdl=pdl,
        smem_floor=smem_floor,
    )
    dev, bf = "cuda", torch.bfloat16
    width = hidden * hc_count
    hc = torch.empty(rows, hc_stride, dtype=bf, device=dev)[:, :width]
    block = torch.empty(rows, block_stride, dtype=bf, device=dev)[:, :hidden]
    inj = torch.empty(rows, hc_count, dtype=bf, device=dev)
    shared = torch.empty(rows, hidden, dtype=bf, device=dev)
    gate = torch.empty(rows, gate_stride, dtype=bf, device=dev)[:, :1]
    norm = torch.empty(1, width, dtype=bf, device=dev)
    w = torch.empty(n_wrows, width, dtype=bf, device=dev)
    hc_out = torch.empty(rows, width, dtype=bf, device=dev)
    low = torch.empty(rows, rank, dtype=bf, device=dev)
    inj_out = torch.empty(rows, hc_count, dtype=bf, device=dev)
    rstd = torch.empty(rows, hc_count, dtype=torch.float32, device=dev)
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute_ext.compile(
        kern,
        _dl(hc),
        _dl(block),
        _dl(inj, 2),
        _dl(shared),
        _dl(gate, 2),
        _dl(norm),
        _dl(w),
        _dl(hc_out),
        _dl(low),
        _dl(inj_out, 2),
        _dl(rstd, 4),
        cutlass.Float32(1e-6),
        stream,
    )


def first_rows(
    hyper_input,
    block_out,
    inject,
    norm_weight,
    first,
    hc_count,
    n_cols,
    eps,
    shared=None,
    gate_logits=None,
    rank=None,
):
    """Returns `(hc_out, low [R, rank] bf16, inject_out [R, C] bf16 or None, rstd [R, C] fp32)`;
    `n_cols` = rank + C with the injection, rank without (the stack-final mixer)."""
    rows, width = hyper_input.shape
    hidden = width // hc_count
    if rank is None:
        rank = dict(GEOMETRIES)[hidden]
    dev = hyper_input.device
    has_inject = block_out is not None
    has_shared = shared is not None
    hc_out = (
        torch.empty((rows, width), dtype=hyper_input.dtype, device=dev)
        if has_inject
        else hyper_input
    )
    low = torch.empty((rows, rank), dtype=hyper_input.dtype, device=dev)
    inj_out = torch.empty((rows, hc_count), dtype=hyper_input.dtype, device=dev)
    rstd = torch.empty((rows, hc_count), dtype=torch.float32, device=dev)
    weight = first.t()
    assert weight.shape[0] >= NC * chunks(n_cols)
    blk = block_out if has_inject else hyper_input.new_empty(rows, hidden)
    inj = inject if has_inject else hyper_input.new_empty(rows, hc_count)
    sh = shared if has_shared else hyper_input.new_empty(rows, hidden)
    # The gate logit is a [R, 1] column (the shared expert's gate|up output carries it).
    gate = gate_logits.reshape(rows, 1) if has_shared else hyper_input.new_empty(rows, 1)
    first2_min_rows = 8 if _hc_mix2_1wave_enabled() else 1
    smem_floor = (
        _FIRST2_SMEM_FLOOR
        if (
            (hidden, rank) == (2560, 320)
            and _hc_first2_fast_enabled()
            and first2_min_rows <= rows <= MAX_ROWS
        )
        else 0
    )
    fn = _compiled_first(
        hidden,
        hc_count,
        rank,
        n_cols,
        weight.shape[0],
        rows,
        has_inject,
        has_shared,
        _PDL,
        hyper_input.stride(0),
        blk.stride(0),
        gate.stride(0),
        smem_floor,
    )
    stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    fn(
        _dl(hyper_input),
        _dl(blk),
        _dl(inj, 2),
        _dl(sh),
        _dl(gate, 2),
        _dl(norm_weight.reshape(1, -1)),
        _dl(weight),
        _dl(hc_out),
        _dl(low),
        _dl(inj_out, 2),
        _dl(rstd, 4),
        cutlass.Float32(eps),
        stream,
    )
    return hc_out, low, (inj_out if n_cols > rank else None), rstd


class _Mix2:
    def __init__(self, *, hidden, streams, rank, rows, pdl):
        assert streams * BLOCK_H == WARPS * 8 and rows <= M and rank % 16 == 0
        self.hidden, self.streams, self.rank, self.rows, self.pdl = hidden, streams, rank, rows, pdl
        self.ld = rank + PAD

    def smem_bytes(self):
        def r(n):
            return -(-n // 128) * 128

        nrow = self.streams * BLOCK_H
        b = r(nrow * self.ld * 2) + r(M * self.ld * 2)
        b += r(M * nrow * 4) + r(M * nrow * 2) + r(M * self.streams * 4) + r(nrow * 4)
        return b + 256

    @cute.jit
    def __call__(self, mLow, mRstd, mUp, mHc, mNorm, mMixed, stream: cuda_drv.CUstream):
        mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16)),
            cute.make_layout((1, WARPS, 1)),
        )
        g2s = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.BFloat16, num_bits_per_copy=128)
        self.kernel(mLow, mRstd, mUp, mHc, mNorm, mMixed, mma, g2s).launch(
            grid=[self.hidden // BLOCK_H, 1, 1],
            block=[THREADS, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=2,
        )

    @cute.kernel
    def kernel(
        self,
        mLow,
        mRstd,
        mUp,
        mHc,
        mNorm,
        mMixed,
        mma: cute.TiledMma,
        g2s: cute.CopyAtom,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_i = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        hidden: cutlass.Constexpr = self.hidden
        streams: cutlass.Constexpr = self.streams
        rank: cutlass.Constexpr = self.rank
        rows: cutlass.Constexpr = self.rows
        ld: cutlass.Constexpr = self.ld
        nrow: cutlass.Constexpr = streams * BLOCK_H
        i0 = bidx * BLOCK_H

        smem = cutlass.utils.SmemAllocator()
        sU = smem.allocate_tensor(
            cutlass.BFloat16, cute.make_layout((nrow, rank), stride=(ld, 1)), byte_alignment=128
        )
        sL = smem.allocate_tensor(
            cutlass.BFloat16, cute.make_layout((M, rank), stride=(ld, 1)), byte_alignment=128
        )
        sV = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((M, nrow), stride=(nrow, 1)), byte_alignment=128
        )
        sX = smem.allocate_tensor(
            cutlass.BFloat16, cute.make_layout((M, nrow), stride=(nrow, 1)), byte_alignment=128
        )
        sR = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((M, streams), stride=(streams, 1)), byte_alignment=128
        )
        sG = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((nrow,), stride=(1,)), byte_alignment=128
        )

        u_vec = cute.logical_divide(mUp, (None, VEC))
        su_vec = cute.logical_divide(sU, (None, VEC))
        pieces: cutlass.Constexpr = nrow * (rank // VEC)
        for i in cutlass.range_constexpr(-(-pieces // THREADS)):
            c = tidx + i * THREADS
            if c < pieces:
                n = c // (rank // VEC)
                p = c % (rank // VEC)
                jrow = (n // BLOCK_H) * hidden + i0 + n % BLOCK_H
                cute.copy(g2s, u_vec[jrow, (None, p)], su_vec[n, (None, p)])
        cute.arch.cp_async_commit_group()
        if tidx < nrow:
            sG[tidx] = 1.0 + mNorm[0, (tidx // BLOCK_H) * hidden + i0 + tidx % BLOCK_H].to(
                cutlass.Float32
            )
        # Rows of sL past R are never written (MMA rows are independent; discarded). Before the
        # wait the up rows land and every thread loads its B fragments into registers.
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        thr = mma.get_slice(tidx)
        tCsB = thr.partition_B(sU)
        tCrB = thr.make_fragment_B(tCsB)
        cute.autovec_copy(tCsB, tCrB)
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
        # low rows (16-byte pieces), rstd, this CTA's residual elements.
        l_vec = cute.logical_divide(mLow, (None, VEC))
        sl_vec = cute.logical_divide(sL, (None, VEC))
        lp: cutlass.Constexpr = rows * (rank // VEC)
        for i in cutlass.range_constexpr(-(-lp // THREADS)):
            c = tidx + i * THREADS
            if c < lp:
                rr = c // (rank // VEC)
                p = c % (rank // VEC)
                cute.copy(g2s, l_vec[rr, (None, p)], sl_vec[rr, (None, p)])
        cute.arch.cp_async_commit_group()
        if tidx < rows * streams:
            sR[tidx // streams, tidx % streams] = mRstd[tidx // streams, tidx % streams]
        h_vec = cute.logical_divide(mHc, (None, VEC))
        sx_vec = cute.logical_divide(sX, (None, VEC))
        xp: cutlass.Constexpr = rows * (nrow // VEC)
        if tidx < xp:
            rr = tidx // (nrow // VEC)
            q = tidx % (nrow // VEC)
            cute.copy(
                g2s,
                h_vec[
                    rr,
                    (
                        None,
                        ((q * VEC) // BLOCK_H) * (hidden // VEC)
                        + (i0 + (q * VEC) % BLOCK_H) // VEC,
                    ),
                ],
                sx_vec[rr, (None, q)],
            )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        tCsA = thr.partition_A(sL)
        tCrA = thr.make_fragment_A(tCsA)
        ldsm_a = cute.make_tiled_copy_A(
            cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16), mma
        )
        cpa = ldsm_a.get_slice(tidx)
        cute.copy(ldsm_a, cpa.partition_S(sL), cpa.retile(tCrA))
        acc = cute.make_rmem_tensor(thr.partition_shape_C((M, nrow)), cutlass.Float32)
        acc.fill(0.0)
        cute.gemm(mma, acc, tCrA, tCrB, acc)
        co = thr.partition_C(cute.make_identity_tensor((M, nrow)))
        for j in cutlass.range_constexpr(cute.size(acc)):
            rr, n = co[j]
            if rr < rows:
                gate = 1.0 / (1.0 + cute.math.exp(-acc[j]))
                x = sX[rr, n].to(cutlass.Float32)
                sV[rr, n] = gate * (x * sR[rr, n // BLOCK_H] * sG[n])
        cute.arch.sync_threads()

        for rb in cutlass.range_constexpr(0, rows, WARPS):
            r = rb + warp_i
            if r < rows:
                if lane < BLOCK_H:
                    tot = cutlass.Float32(0.0)
                    for t in cutlass.range_constexpr(streams):
                        tot = tot + sV[r, t * BLOCK_H + lane]
                    mMixed[r, i0 + lane] = (tot * (1.0 / streams)).to(cutlass.BFloat16)


class _Mix2Transposed4W:
    """Single-wave 4-warp transposed-MMA `_Mix2` (`TRTLLM_QWEN4_EXP_HC_MIX2_1WAVE=1`) for 1..16 rows
    (plain BF16 decode variant). Bitwise identical to stock `_Mix2`.
    """

    def __init__(self, *, hidden, streams, rank, rows, pdl, use_cg=True, k_chunk=64):
        assert streams == 4 and hidden % BLOCK_H == 0 and 1 <= rows <= MAX_ROWS
        assert rank % k_chunk == 0 and k_chunk % 16 == 0
        self.hidden = hidden
        self.streams = streams
        self.rank = rank
        self.rows = rows
        self.pdl = pdl
        self.use_cg = use_cg
        self.k_chunk = k_chunk
        self.n_row_tiles = 1 if rows <= 8 else 2
        self.ld = rank + PAD

    def smem_bytes(self):
        def r(n):
            return -(-n // 128) * 128

        nrow = self.streams * BLOCK_H
        s_u = r(nrow * self.ld * 2)
        s_post = r(self.rows * self.ld * 2) + r(self.rows * nrow * 2) + r(self.rows * nrow * 4)
        assert s_post <= s_u
        return s_u + r(self.rows * self.streams * 4) + r(nrow * 4) + 256

    @cute.jit
    def __call__(self, mLow, mRstd, mUp, mHc, mNorm, mMixed, stream: cuda_drv.CUstream):
        g2s = cute.make_copy_atom(cpasync.CopyG2SOp(), cutlass.BFloat16, num_bits_per_copy=128)
        self.kernel(mLow, mRstd, mUp, mHc, mNorm, mMixed, g2s).launch(
            grid=[self.hidden // BLOCK_H, 1, 1],
            block=[128, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=2,
        )

    @cute.kernel
    def kernel(self, mLow, mRstd, mUp, mHc, mNorm, mMixed, g2s: cute.CopyAtom):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_i = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        hidden: cutlass.Constexpr = self.hidden
        streams: cutlass.Constexpr = self.streams
        rank: cutlass.Constexpr = self.rank
        rows: cutlass.Constexpr = self.rows
        ld: cutlass.Constexpr = self.ld
        block_h: cutlass.Constexpr = BLOCK_H
        nrow: cutlass.Constexpr = streams * block_h
        threads: cutlass.Constexpr = 128
        nk16: cutlass.Constexpr = rank // 16
        kc_tiles: cutlass.Constexpr = self.k_chunk // 16
        n_chunks: cutlass.Constexpr = nk16 // kc_tiles
        two_rt: cutlass.Constexpr = self.n_row_tiles == 2
        i0 = bidx * block_h

        smem = cutlass.utils.SmemAllocator()
        sU = smem.allocate_tensor(
            cutlass.BFloat16, cute.make_layout((nrow, rank), stride=(ld, 1)), byte_alignment=128
        )
        off_x: cutlass.Constexpr = -(-(rows * ld * 2) // 128) * 128
        off_v: cutlass.Constexpr = off_x + (-(-(rows * nrow * 2) // 128) * 128)
        sL = cute.make_tensor(sU.iterator, cute.make_layout((rows, rank), stride=(ld, 1)))
        sX = cute.make_tensor(
            sU.iterator + (off_x // 2), cute.make_layout((rows, nrow), stride=(nrow, 1))
        )
        sV = cute.make_tensor(
            cute.recast_ptr(sU.iterator + (off_v // 2), dtype=cutlass.Float32),
            cute.make_layout((rows, nrow), stride=(nrow, 1)),
        )
        sR = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((rows, streams), stride=(streams, 1)),
            byte_alignment=128,
        )
        sG = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((nrow,), stride=(1,)), byte_alignment=128
        )

        # 1. Pre-PDL-wait: static `mUp` + `mNorm` only, then LDSM.x4 into `tCrA`.
        su_base = cutlass.Int32(sU.iterator.toint())
        up_base = mUp.iterator.toint()
        u_vec = cute.logical_divide(mUp, (None, VEC))
        su_vec = cute.logical_divide(sU, (None, VEC))
        pieces: cutlass.Constexpr = nrow * (rank // VEC)
        for i in cutlass.range_constexpr(-(-pieces // threads)):
            c = tidx + i * threads
            if c < pieces:
                n = c // (rank // VEC)
                p = c % (rank // VEC)
                jrow = (n // block_h) * hidden + i0 + n % block_h
                if const_expr(self.use_cg):
                    _cp_async_cg_16(
                        su_base + (n * ld + p * VEC) * 2,
                        up_base + (cutlass.Int64(jrow) * rank + p * VEC) * 2,
                    )
                else:
                    cute.copy(g2s, u_vec[jrow, (None, p)], su_vec[n, (None, p)])
        cute.arch.cp_async_commit_group()
        if tidx < nrow:
            sG[tidx] = 1.0 + mNorm[0, (tidx // block_h) * hidden + i0 + tidx % block_h].to(
                cutlass.Float32
            )
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        a_row = warp_i * block_h + (lane & 15)
        a_col_half = (lane >> 4) * 8
        a_off = (a_row * ld + a_col_half) * 2
        tCrA = cute.make_rmem_tensor(cute.make_layout((nk16, 4), stride=(4, 1)), cutlass.Int32)
        for kt in cutlass.range_constexpr(nk16):
            av = _ldmatrix_x4(su_base + a_off + kt * 32)
            tCrA[kt, 0], tCrA[kt, 1], tCrA[kt, 2], tCrA[kt, 3] = av[0], av[1], av[2], av[3]
        cute.arch.sync_threads()
        if const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()

        # 2. Post-wait: ONE commit group for `sL` + `sX`, plus `sR`.
        l_vec = cute.logical_divide(mLow, (None, VEC))
        sl_vec = cute.logical_divide(sL, (None, VEC))
        lp: cutlass.Constexpr = rows * (rank // VEC)
        for i in cutlass.range_constexpr(-(-lp // threads)):
            c = tidx + i * threads
            if c < lp:
                rr = c // (rank // VEC)
                p = c % (rank // VEC)
                cute.copy(g2s, l_vec[rr, (None, p)], sl_vec[rr, (None, p)])
        if tidx < rows * streams:
            sR[tidx // streams, tidx % streams] = mRstd[tidx // streams, tidx % streams]
        h_vec = cute.logical_divide(mHc, (None, VEC))
        sx_vec = cute.logical_divide(sX, (None, VEC))
        xp: cutlass.Constexpr = rows * (nrow // VEC)
        for i in cutlass.range_constexpr(-(-xp // threads)):
            c = tidx + i * threads
            if c < xp:
                rr = c // (nrow // VEC)
                q = c % (nrow // VEC)
                cute.copy(
                    g2s,
                    h_vec[
                        rr,
                        (
                            None,
                            ((q * VEC) // block_h) * (hidden // VEC)
                            + (i0 + (q * VEC) % block_h) // VEC,
                        ),
                    ],
                    sx_vec[rr, (None, q)],
                )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        # 3. Transposed MMA over `k_chunk`.
        sl_base = cutlass.Int32(sL.iterator.toint())
        b_col_half = ((lane >> 3) & 1) * 8
        b_row0 = cutlass.min(lane & 7, cutlass.Int32(rows - 1))
        b_off0 = (b_row0 * ld + b_col_half) * 2
        b_row1 = cutlass.min(8 + (lane & 7), cutlass.Int32(rows - 1))
        b_off1 = (b_row1 * ld + b_col_half) * 2

        d0 = cutlass.Float32(0.0)
        d1 = cutlass.Float32(0.0)
        d2 = cutlass.Float32(0.0)
        d3 = cutlass.Float32(0.0)
        e0 = cutlass.Float32(0.0)
        e1 = cutlass.Float32(0.0)
        e2 = cutlass.Float32(0.0)
        e3 = cutlass.Float32(0.0)

        b_buf0 = cute.make_rmem_tensor(
            cute.make_layout((kc_tiles, 2), stride=(2, 1)), cutlass.Int32
        )
        if const_expr(two_rt):
            b_buf1 = cute.make_rmem_tensor(
                cute.make_layout((kc_tiles, 2), stride=(2, 1)), cutlass.Int32
            )

        for ch in cutlass.range_constexpr(n_chunks):
            for kk in cutlass.range_constexpr(kc_tiles):
                kt = ch * kc_tiles + kk
                bv0 = _ldmatrix_x2(sl_base + b_off0 + kt * 32)
                b_buf0[kk, 0], b_buf0[kk, 1] = bv0[0], bv0[1]
                if const_expr(two_rt):
                    bv1 = _ldmatrix_x2(sl_base + b_off1 + kt * 32)
                    b_buf1[kk, 0], b_buf1[kk, 1] = bv1[0], bv1[1]
            for kk in cutlass.range_constexpr(kc_tiles):
                kt = ch * kc_tiles + kk
                d0, d1, d2, d3 = _mma_m16n8k16_bf16(
                    d0,
                    d1,
                    d2,
                    d3,
                    tCrA[kt, 0],
                    tCrA[kt, 1],
                    tCrA[kt, 2],
                    tCrA[kt, 3],
                    b_buf0[kk, 0],
                    b_buf0[kk, 1],
                )
                if const_expr(two_rt):
                    e0, e1, e2, e3 = _mma_m16n8k16_bf16(
                        e0,
                        e1,
                        e2,
                        e3,
                        tCrA[kt, 0],
                        tCrA[kt, 1],
                        tCrA[kt, 2],
                        tCrA[kt, 3],
                        b_buf1[kk, 0],
                        b_buf1[kk, 1],
                    )

        # 4. Gate x normed -> `sV`.
        col_lo = lane >> 2
        col_hi = col_lo + 8
        n_lo = warp_i * block_h + col_lo
        n_hi = warp_i * block_h + col_hi
        r0 = (lane & 3) * 2
        r1 = r0 + 1
        g_lo = sG[n_lo]
        g_hi = sG[n_hi]
        if r0 < rows:
            sV[r0, n_lo] = (1.0 / (1.0 + cute.math.exp(-d0))) * (
                sX[r0, n_lo].to(cutlass.Float32) * sR[r0, warp_i] * g_lo
            )
            sV[r0, n_hi] = (1.0 / (1.0 + cute.math.exp(-d2))) * (
                sX[r0, n_hi].to(cutlass.Float32) * sR[r0, warp_i] * g_hi
            )
        if r1 < rows:
            sV[r1, n_lo] = (1.0 / (1.0 + cute.math.exp(-d1))) * (
                sX[r1, n_lo].to(cutlass.Float32) * sR[r1, warp_i] * g_lo
            )
            sV[r1, n_hi] = (1.0 / (1.0 + cute.math.exp(-d3))) * (
                sX[r1, n_hi].to(cutlass.Float32) * sR[r1, warp_i] * g_hi
            )
        if const_expr(two_rt):
            r2 = 8 + r0
            r3 = 8 + r1
            if r2 < rows:
                sV[r2, n_lo] = (1.0 / (1.0 + cute.math.exp(-e0))) * (
                    sX[r2, n_lo].to(cutlass.Float32) * sR[r2, warp_i] * g_lo
                )
                sV[r2, n_hi] = (1.0 / (1.0 + cute.math.exp(-e2))) * (
                    sX[r2, n_hi].to(cutlass.Float32) * sR[r2, warp_i] * g_hi
                )
            if r3 < rows:
                sV[r3, n_lo] = (1.0 / (1.0 + cute.math.exp(-e1))) * (
                    sX[r3, n_lo].to(cutlass.Float32) * sR[r3, warp_i] * g_lo
                )
                sV[r3, n_hi] = (1.0 / (1.0 + cute.math.exp(-e3))) * (
                    sX[r3, n_hi].to(cutlass.Float32) * sR[r3, warp_i] * g_hi
                )
        cute.arch.sync_threads()

        # 5. 2-rows/warp epilogue.
        half_w = lane >> 4
        col = lane & 15
        for rb in cutlass.range_constexpr(0, rows, 8):
            r = rb + warp_i * 2 + half_w
            r_safe = cutlass.min(r, cutlass.Int32(rows - 1))
            tot = (
                sV[r_safe, col]
                + sV[r_safe, block_h + col]
                + sV[r_safe, 2 * block_h + col]
                + sV[r_safe, 3 * block_h + col]
            )
            if r < rows:
                mMixed[r, i0 + col] = (tot * 0.25).to(cutlass.BFloat16)


@functools.lru_cache(maxsize=None)
def _compiled_mix_1wave(hidden, streams, rank, rows, hc_stride, pdl, use_cg):
    kern = _Mix2Transposed4W(
        hidden=hidden, streams=streams, rank=rank, rows=rows, pdl=pdl, use_cg=use_cg
    )
    dev, bf = "cuda", torch.bfloat16
    width = hidden * streams
    low = torch.empty(rows, rank, dtype=bf, device=dev)
    rstd = torch.empty(rows, streams, dtype=torch.float32, device=dev)
    up = torch.empty(width, rank, dtype=bf, device=dev)
    hc = torch.empty(rows, hc_stride, dtype=bf, device=dev)[:, :width]
    norm = torch.empty(1, width, dtype=bf, device=dev)
    mixed = torch.empty(rows, hidden, dtype=bf, device=dev)
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute_ext.compile(
        kern,
        _dl(low),
        _dl(rstd, 4),
        _dl(up),
        _dl(hc, 16),
        _dl(norm, 2),
        _dl(mixed, 2),
        stream,
    )


@functools.lru_cache(maxsize=None)
def _compiled_mix(hidden, streams, rank, rows, hc_stride, pdl):
    kern = _Mix2(hidden=hidden, streams=streams, rank=rank, rows=rows, pdl=pdl)
    dev, bf = "cuda", torch.bfloat16
    width = hidden * streams
    low = torch.empty(rows, rank, dtype=bf, device=dev)
    rstd = torch.empty(rows, streams, dtype=torch.float32, device=dev)
    up = torch.empty(width, rank, dtype=bf, device=dev)
    hc = torch.empty(rows, hc_stride, dtype=bf, device=dev)[:, :width]
    norm = torch.empty(1, width, dtype=bf, device=dev)
    mixed = torch.empty(rows, hidden, dtype=bf, device=dev)
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute_ext.compile(
        kern,
        _dl(low),
        _dl(rstd, 4),
        _dl(up),
        _dl(hc, 16),
        _dl(norm, 2),
        _dl(mixed, 2),
        stream,
    )


def mix_rows(low, rstd, up, hc_out, norm_weight, hc_count):
    rows, width = hc_out.shape
    hidden = width // hc_count
    rank = up.shape[0]
    dev, dt = hc_out.device, hc_out.dtype
    mixed = torch.empty((rows, hidden), dtype=dt, device=dev)
    pdl = _PDL
    up_t = up.t()
    r128 = lambda n: -(-n // 128) * 128  # noqa: E731
    ld = rank + PAD
    nrow = hc_count * BLOCK_H
    use_1wave = (
        (hidden, rank) == (2560, 320)
        and _hc_mix2_1wave_enabled()
        and 1 <= rows <= MAX_ROWS
        and hc_count == 4
        and (hidden % BLOCK_H == 0)
        and (rank % 64 == 0)
        and up_t.is_contiguous()
        and (up_t.data_ptr() % 16 == 0)
        and (
            r128(rows * ld * 2) + r128(rows * nrow * 2) + r128(rows * nrow * 4)
            <= r128(nrow * ld * 2)
        )
    )
    if use_1wave:
        fn = _compiled_mix_1wave(hidden, hc_count, rank, rows, hc_out.stride(0), pdl, rows <= 12)
    else:
        fn = _compiled_mix(hidden, hc_count, rank, rows, hc_out.stride(0), pdl)
    stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    fn(
        _dl(low),
        _dl(rstd, 4),
        _dl(up_t),
        _dl(hc_out, 16),
        _dl(norm_weight.reshape(1, -1), 2),
        _dl(mixed, 2),
        stream,
    )
    return mixed


def _reference_first(
    hyper_input, block_out, inject, norm_weight, first, hc_count, n_cols, eps, shared, gate_logits
):
    """float64: the combine and the injection each rounded once as `qwen4_exp_hc_inject_norm`
    does, the grouped RMS, the projection operand `y = x * (1 + w)` rounded once to bf16 (the
    MMA's A operand), the logits `z = sum_s rstd_s (y_s @ W_s) / C`, `low = silu(z)` and
    `2 sigmoid(z)` each rounded once, rstd in fp32."""
    dt = hyper_input.dtype
    rows, width = hyper_input.shape
    hidden = width // hc_count
    if block_out is None:
        hc_out = hyper_input
    else:
        blk = block_out.double()
        if shared is not None:
            sg = torch.sigmoid(gate_logits.double().reshape(rows, 1))
            blk = (blk + sg * shared.double()).to(dt).double()
        streams = hyper_input.double().unflatten(-1, (hc_count, hidden))
        hc_out = (streams + blk.unsqueeze(-2) * inject.double().unsqueeze(-1)).flatten(-2).to(dt)
    x = hc_out.double().unflatten(-1, (hc_count, hidden))
    rstd = torch.rsqrt(x.pow(2).mean(-1) + eps)
    y = (x * (1.0 + norm_weight.double().unflatten(-1, (hc_count, hidden)))).to(dt).double()
    z = (y * rstd.unsqueeze(-1)).flatten(-2) @ first[:, :n_cols].double() / hc_count
    rank = dict(GEOMETRIES)[hidden]
    low = torch.nn.functional.silu(z[:, :rank]).to(dt)
    inj = (2.0 * torch.sigmoid(z[:, rank:])).to(dt) if n_cols > rank else None
    return hc_out, low, inj, rstd.float()


class Qwen4ExpHcDecodeRowsFirst(OpWrapper):
    """First launch of a 1..16-row decode hyper-connection site: the previous block's injection
    (and, with `shared` / `gate_logits`, the MoE block's combine `routed + sigmoid(gate) * shared`
    rounded once), the grouped RMS, the first projection over `[down; block_inject]`, the SiLU
    bottleneck and the injection weights. Returns `(hc_out, low [R, rank] bf16, inject_out [R, C]
    or None, rstd [R, C] fp32)`; `hc_out` *is* `hyper_input` without `block_out`.

    `hc_out` is bitwise `qwen4_exp_hc_inject_norm`'s; `low` and the injection weights are within
    one bf16 step of the float64 composition over `y = bf16(x * (1 + w))` (`reference`).

    Fusion boundary: `qwen4_exp_hc_inject_norm` + `qwen4_exp_hc_decode_tc_first`, with the rstd
    handed on instead of the `[R, C * H]` normed stream.
    """

    ARCHS = SERVED_ARCHS
    # spec: rows, site (combine: after a MoE block; inject: after an attention / GDN block or
    # the draft front's embedding add; norm: no pending block), cols (324, or 320 for the
    # stack-final / draft-head mixer); the checkpoint's geometry, bf16.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="1 row after a MoE block: a one-request decode step / draft pass",
            spec=dict(rows=1, site="combine", cols=324),
        ),
        Cell(
            why="1 row after an attention / GDN block: a draft pass's MoE site",
            spec=dict(rows=1, site="inject", cols=324),
        ),
        Cell(
            why="4 rows, the stack-final mixer after the last MoE block (320 cols)",
            spec=dict(rows=4, site="combine", cols=320),
        ),
        Cell(
            why="4 rows, norm only: the stack's first site (324 cols)",
            spec=dict(rows=4, site="norm", cols=324),
        ),
        Cell(
            why="16 rows after a MoE block: a 4-request MTP-3 verify step (MAX_ROWS)",
            spec=dict(rows=16, site="combine", cols=324),
        ),
        Cell(
            why="16 rows after an attention / GDN block: a 16-request rank graph's draft MoE site",
            spec=dict(rows=16, site="inject", cols=324),
        ),
        Cell(
            why="16 rows, norm only, 320 cols (MAX_ROWS)",
            spec=dict(rows=16, site="norm", cols=320),
        ),
        Cell(
            why="Qwen4-35B-A3B (hidden 2048, rank 256): 1 row after a MoE block (260 cols)",
            spec=dict(rows=1, site="combine", cols=260, hidden=2048),
        ),
        Cell(
            why="Qwen4-35B-A3B: 4 rows after an attention / GDN block (260 cols)",
            spec=dict(rows=4, site="inject", cols=260, hidden=2048),
        ),
        Cell(
            why="Qwen4-35B-A3B: 16 rows, the stack-final mixer after the last MoE block (256 cols)",
            spec=dict(rows=16, site="combine", cols=256, hidden=2048),
        ),
        Cell(
            why="Qwen4-35B-A3B: 16 rows, norm only (260 cols)",
            spec=dict(rows=16, site="norm", cols=260, hidden=2048),
        ),
    )
    note = """
    Source: `_First2` above (CuTe DSL). Grid (2 K halves, 4 streams, 14 N chunks), cluster
    (2, 4, 1); the norm slice and the CTA's 24 weight rows staged before the PDL wait,
    dependents released there. The gate logit is read through its row stride (a column of the
    shared expert's gate|up output). One compile per row count, variant and operand row
    strides (lru_cache, first use: compile before capture).
    Not certified: hc_count other than 4, (hidden, rank) other than `GEOMETRIES`.
    """

    def __call__(
        self,
        hyper_input,
        block_out,
        inject,
        norm_weight,
        first,
        hc_count,
        n_cols,
        eps,
        shared=None,
        gate_logits=None,
    ):
        return first_rows(
            hyper_input,
            block_out,
            inject,
            norm_weight,
            first,
            hc_count,
            n_cols,
            eps,
            shared,
            gate_logits,
        )

    def reference(
        self,
        hyper_input,
        block_out,
        inject,
        norm_weight,
        first,
        hc_count,
        n_cols,
        eps,
        shared=None,
        gate_logits=None,
    ):
        """float64 (`_reference_first`)."""
        return _reference_first(
            hyper_input,
            block_out,
            inject,
            norm_weight,
            first,
            hc_count,
            n_cols,
            eps,
            shared,
            gate_logits,
        )

    def is_valid(
        self,
        hyper_input,
        block_out,
        inject,
        norm_weight,
        first,
        hc_count,
        n_cols,
        eps,
        shared=None,
        gate_logits=None,
    ) -> None:
        rows, width = hyper_input.shape
        assert 1 <= rows <= MAX_ROWS, f"1..{MAX_ROWS} rows"
        assert hyper_input.dtype == torch.bfloat16 and hyper_input.stride(1) == 1
        hidden = width // hc_count
        assert hc_count == 4 and hidden in dict(GEOMETRIES), f"hc_count 4, hidden in {GEOMETRIES}"
        rank = dict(GEOMETRIES)[hidden]
        assert n_cols in (rank, rank + hc_count), "the bottleneck (+ the injection) columns"
        assert first.stride(0) == 1 and first.shape[1] >= NC * chunks(n_cols), (
            "the padded [width, 384] .t() view"
        )
        assert (block_out is None) == (inject is None)
        assert (shared is None) == (gate_logits is None)
        assert shared is None or block_out is not None, "the combine needs the routed rows"
        if block_out is not None:
            assert block_out.shape == (rows, width // hc_count) and block_out.stride(1) == 1
            assert inject.is_contiguous() and inject.shape == (rows, hc_count)
        if shared is not None:
            assert shared.is_contiguous() and shared.shape == block_out.shape
            assert gate_logits.numel() == rows and gate_logits.stride(-1) == 1
        for t in (hyper_input, block_out, shared, first):
            assert t is None or t.data_ptr() % 16 == 0, "16-byte aligned rows"
        assert hyper_input.stride(0) % VEC == 0, "16-byte aligned rows"
        assert block_out is None or block_out.stride(0) % VEC == 0, "16-byte aligned rows"


class Qwen4ExpHcDecodeRowsMix(OpWrapper):
    """Second launch of a 1..16-row decode hyper-connection site: the up projection of `low`,
    the sigmoid gate on the normed stream (`hc_out * rstd * (1 + w)`, fp32) and the stream
    mean, rounded once. Returns `mixed` `[R, hidden]`. Fusion boundary:
    `qwen4_exp_hc_up_gate_mean`, from `hc_out` and its rstd instead of the normed stream.
    """

    ARCHS = SERVED_ARCHS
    CELLS: tuple[Cell, ...] = (
        Cell(why="1 row: a one-request decode step / draft pass", spec=dict(rows=1)),
        Cell(why="16 rows: a 4-request MTP-3 verify step (MAX_ROWS)", spec=dict(rows=16)),
        Cell(why="Qwen4-35B-A3B (hidden 2048, rank 256): 1 row", spec=dict(rows=1, hidden=2048)),
        Cell(why="Qwen4-35B-A3B: 16 rows (MAX_ROWS)", spec=dict(rows=16, hidden=2048)),
    )
    note = """
    Source: `_Mix2` above (CuTe DSL), after `qwen4_exp_hc_decode_rows_first`. The up weight's
    64 rows staged and their B fragments loaded before the PDL wait; dependents released at
    the start.
    """

    def __call__(self, low, rstd, up, hc_out, norm_weight, hc_count):
        return mix_rows(low, rstd, up, hc_out, norm_weight, hc_count)

    def reference(self, low, rstd, up, hc_out, norm_weight, hc_count):
        """float64 mixed, rounded once."""
        hidden = hc_out.shape[1] // hc_count
        gate = torch.sigmoid(low.double() @ up.double())
        x = hc_out.double().unflatten(-1, (hc_count, hidden)) * rstd.double().unsqueeze(-1)
        normed = x.flatten(-2) * (1.0 + norm_weight.double())
        return (gate * normed).unflatten(-1, (hc_count, hidden)).mean(-2).to(hc_out.dtype)

    def is_valid(self, low, rstd, up, hc_out, norm_weight, hc_count) -> None:
        rows = hc_out.shape[0]
        hidden = hc_out.shape[1] // hc_count
        assert hc_count == 4 and hidden in dict(GEOMETRIES), f"hc_count 4, hidden in {GEOMETRIES}"
        rank = dict(GEOMETRIES)[hidden]
        assert 1 <= rows <= MAX_ROWS and low.shape == (rows, rank) and low.is_contiguous()
        assert rstd.shape == (rows, hc_count) and rstd.is_contiguous()
        assert up.shape == (rank, hc_out.shape[1]) and up.t().is_contiguous(), (
            "up the [R, width] view of a row-major [width, R] weight"
        )
        assert hc_out.stride(1) == 1 and hc_out.stride(0) % VEC == 0


qwen4_exp_hc_decode_rows_first = Qwen4ExpHcDecodeRowsFirst()
qwen4_exp_hc_decode_rows_mix = Qwen4ExpHcDecodeRowsMix()
