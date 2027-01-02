# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 attention-residual mix as a CuTe DSL kernel (sm_100 family, incl. SM107).

Computes, per token, over the N = K + 1 candidates ``v_0..v_{K-1} = bank[0..K-1], v_K = prefix``::

    q[h]    = f32(rms_w[h]) * f32(res_w[h])
    sigma_n = rsqrt(sum_h v_n[h]^2 / H + eps)
    logit_n = sigma_n * sum_h v_n[h] * q[h]
    w_n     = exp2((logit_n - max_n logit_n) * log2(e))
    mix[h]  = bf16((sum_n w_n * v_n[h]) * (1 / sum_n w_n))

which is ``torch.ops.trtllm.attn_res_fwd`` without its discarded diagnostics. Compile-time options:

* ``fuse_add``: the last candidate is ``bf16(f32(prefix) + f32(addend))``, also stored to ``updated``
  (bitwise equal to the ATen bf16 add).
* ``fuse_norm``: the output is the RMSNorm of the bf16 mix instead of the mix. ``norm_mode="flashinfer"``
  rounds once, ``bf16(x * rstd * w)``, like the FlashInfer RMSNorm on the unfused path;
  ``norm_mode="kimi"`` rounds twice, ``bf16(f32(bf16(x * rstd)) * w)``, like ``KimiK3RMSNorm`` and the
  C++ fused per-token kernels.

``AttnResMixKernel`` (few tokens): one token per cluster of ``cluster_n`` CTAs, each CTA owning
``H / cluster_n`` columns; every thread owns ``vecs_per_thread`` 16-byte vectors per candidate and keeps all N
of them in registers, so a token is one round of N independent loads. The per-candidate sums (2N floats) are
reduced once per token (warp shuffle, then shared memory, then DSMEM across the cluster). A grid smaller than
the token count makes the kernel persistent: each cluster strides over tokens with double-buffered reduction
slots.
``AttnResMixPipeKernel`` (many tokens) streams the rows through a shared-memory ring instead.

Fine-grained sync builds (see :func:`attn_res_mix`): ``fgs_consumer`` reads the attention output while its
producer still runs; the register kernel lands the attention row by a TMA load with ``report_valid`` (hardware
sentinel check, re-issued by warp 0 while it reads -0.0), the pipe kernel re-reads it in software.
``fgs_producer`` (register kernel) triggers its dependents at entry, never stores -0.0 and stages its outputs in
shared memory for TMA stores, so every 16-byte chunk lands whole. ``check_rows`` (register consumer) also reads the
bank and prefix rows as armed slots: one TMA load with ``report_valid``, re-issued like the attention row's.
``pzo_updated`` stores ``updated`` without -0.0, for an ``updated`` row in an armed slot.
"""

from __future__ import annotations

import functools
from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T, dsl_user_op

from ..fgs.wait_timeout import wait_timeout

_VEC = 8
_LOG2E = 1.4426950408889634
_MAX_CANDIDATES = 12
# A TMA box is at most 256 elements wide: a CTA's columns move as one (256, cols // 256) box.
_TMA_BOX = 256


# mapa / st.async helpers follow FlashInfer's norm utils (Apache-2.0).
@dsl_user_op
def _map_to_peer(smem_ptr: cute.Pointer, peer: Int32, *, loc=None, ip=None) -> Int32:
    ptr_i32 = smem_ptr.toint(loc=loc, ip=ip).ir_value()
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [ptr_i32, peer.ir_value()],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _store_remote_f32(
    val: Float32,
    smem_ptr: cute.Pointer,
    mbar_ptr: cute.Pointer,
    peer: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    remote_ptr = _map_to_peer(smem_ptr, peer, loc=loc, ip=ip).ir_value()
    remote_mbar = _map_to_peer(mbar_ptr, peer, loc=loc, ip=ip).ir_value()
    llvm.inline_asm(
        None,
        [remote_ptr, val.ir_value(loc=loc, ip=ip), remote_mbar],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [$0], $1, [$2];",
        "r,f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


class AttnResMixKernel:
    def __init__(
        self,
        num_candidates: int,
        hidden_size: int = 7168,
        cluster_n: int = 1,
        vecs_per_thread: int = 1,
        fuse_add: bool = False,
        fuse_norm: bool = False,
        norm_mode: str = "flashinfer",
        enable_pdl: bool = False,
        fgs_consumer: bool = False,
        fgs_producer: bool = False,
        rearm_prev: bool = False,
        spin_limit: int = 0,
        check_rows: bool = False,
        pzo_updated: bool = False,
    ):
        assert 2 <= num_candidates <= _MAX_CANDIDATES
        assert norm_mode in ("flashinfer", "kimi")
        assert not fgs_consumer or enable_pdl, "the FGS consumer must be launched with PDL"
        assert not check_rows or fgs_consumer, "check_rows needs the FGS consumer"
        cols_per_thread = _VEC * vecs_per_thread
        assert hidden_size % (cluster_n * cols_per_thread) == 0
        self.N = num_candidates
        self.H = hidden_size
        self.C = cluster_n
        self.V = vecs_per_thread
        self.threads = hidden_size // (cluster_n * cols_per_thread)
        assert self.threads % 32 == 0 and self.threads <= 1024, self.threads
        self.warps = self.threads // 32
        # Reduction slots hold one row of partials per (cluster CTA, warp); the final pass reads one
        # slot per lane, so a cluster may have at most 32 warps in total.
        self.slots = self.warps * cluster_n
        assert self.slots <= 32, self.slots
        self.nstat = 2 * num_candidates
        self.slot_stride = self.nstat + 1  # odd stride: conflict-free per-lane slot reads
        self.fuse_add = fuse_add
        self.fuse_norm = fuse_norm
        self.norm_kimi = norm_mode == "kimi"
        self.enable_pdl = enable_pdl
        self.fgs_consumer = fgs_consumer
        self.fgs_producer = fgs_producer
        self.spin_limit = spin_limit
        self.check_rows = check_rows
        self.pzo_updated = pzo_updated
        self.cols = self.threads * cols_per_thread
        self.tma_load = fgs_consumer
        self.tma_store = fgs_producer
        if self.tma_load or self.tma_store:
            assert self.cols % _TMA_BOX == 0 and self.cols // _TMA_BOX <= 256, self.cols
        self.boxes = self.cols // _TMA_BOX
        # check_rows: the K bank rows and, with fuse_add, the prefix row land on one barrier.
        self.rows_bytes = (num_candidates - 1 + int(fuse_add)) * self.cols * 2
        self.early_trigger = fgs_producer
        # rearm_prev: after its tokens each CTA stores -0.0 over its columns of the previous MoE layer's mix slot
        # (the rows it writes, or the previous slot's rows word when given) and CTA (0, 0) stores M into the rows
        # word of its own slot.
        self.rearm_prev = rearm_prev

    def smem_bytes(self) -> int:
        nbytes = 2 * self.slots * self.slot_stride * 4
        if self.fuse_norm:
            nbytes += 2 * self.slots * 4
        nbytes += 4 * 8 + 64
        if self.tma_load:
            nbytes += self.cols * 2 + 128 + 16
        if self.check_rows:
            nbytes += self.rows_bytes + 128 + 16
            if self.fuse_add:
                nbytes += 128
        if self.tma_store:
            nbytes += (self.cols * 2 + 128) * (2 if self.fuse_add else 1)
        return nbytes

    @cute.jit
    def __call__(
        self,
        mB: cute.Tensor,
        mP: cute.Tensor,
        mA: cute.Tensor,
        mR: cute.Tensor,
        mG: cute.Tensor,
        mW: cute.Tensor,
        mO: cute.Tensor,
        mU: cute.Tensor,
        M: Int32,
        grid_x: Int32,
        eps: Float32,
        eps_out: Float32,
        stream,
        mPrev: Optional[cute.Tensor] = None,
        mMineRows: Optional[cute.Tensor] = None,
        mPrevRows: Optional[cute.Tensor] = None,
    ):
        self._launch(
            mB,
            mP,
            mA,
            mR,
            mG,
            mW,
            mO,
            mU,
            M,
            grid_x,
            eps,
            eps_out,
            None,
            (mPrev, mMineRows, mPrevRows),
            stream,
        )

    @cute.jit
    def call_fgs(
        self,
        mB: cute.Tensor,
        mP: cute.Tensor,
        mA: cute.Tensor,
        mR: cute.Tensor,
        mG: cute.Tensor,
        mW: cute.Tensor,
        mO: cute.Tensor,
        mU: cute.Tensor,
        M: Int32,
        grid_x: Int32,
        eps: Float32,
        eps_out: Float32,
        mCnt: cute.Tensor,
        stream,
        mPrev: Optional[cute.Tensor] = None,
        mMineRows: Optional[cute.Tensor] = None,
        mPrevRows: Optional[cute.Tensor] = None,
    ):
        """Host entry of the ``fgs_consumer`` build: ``__call__`` plus the int32[4] counters."""
        self._launch(
            mB,
            mP,
            mA,
            mR,
            mG,
            mW,
            mO,
            mU,
            M,
            grid_x,
            eps,
            eps_out,
            mCnt,
            (mPrev, mMineRows, mPrevRows),
            stream,
        )

    def _tma_atom(self, op, m: cute.Tensor):
        """TMA atom over ``m`` [M, H] viewed as (256, H / 256, M); one box covers a CTA's columns of a row."""
        m3 = cute.make_tensor(
            m.iterator,
            cute.make_layout(
                (_TMA_BOX, self.H // _TMA_BOX, cute.size(m, mode=[0])),
                stride=(1, _TMA_BOX, self.H),
            ),
        )
        smem_layout = cute.make_layout((_TMA_BOX, self.boxes, 1), stride=(1, _TMA_BOX, self.cols))
        return cpasync.make_tiled_tma_atom(op, m3, smem_layout, (_TMA_BOX, self.boxes, 1))

    def _bank_tma_atom(self, mB: cute.Tensor, M: Int32):
        """TMA load atom over the bank [K * M, H] viewed as (256, H / 256, M, K); one box covers a CTA's columns
        of one token in all K slots."""
        K = self.N - 1
        m4 = cute.make_tensor(
            mB.iterator,
            cute.make_layout(
                (_TMA_BOX, self.H // _TMA_BOX, M, K), stride=(1, _TMA_BOX, self.H, M * self.H)
            ),
        )
        smem_layout = cute.make_layout(
            (_TMA_BOX, self.boxes, 1, K), stride=(1, _TMA_BOX, self.cols, self.cols)
        )
        return cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), m4, smem_layout, (_TMA_BOX, self.boxes, 1, K)
        )

    def _launch(
        self,
        mB,
        mP,
        mA,
        mR,
        mG,
        mW,
        mO,
        mU,
        M,
        grid_x,
        eps,
        eps_out,
        mCnt,
        rearm,
        stream,
    ):
        vec = (1, _VEC)
        tma_a = gA3 = tma_o = gO3 = tma_u = gU3 = tma_b = gB4 = tma_p = gP3 = None
        if self.tma_load:
            tma_a, gA3 = self._tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), mA if self.fuse_add else mP
            )
        if self.check_rows:
            tma_b, gB4 = self._bank_tma_atom(mB, M)
            if self.fuse_add:
                tma_p, gP3 = self._tma_atom(cpasync.CopyBulkTensorTileG2SOp(), mP)
        if self.tma_store:
            tma_o, gO3 = self._tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mO)
            if self.fuse_add:
                tma_u, gU3 = self._tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mU)
        self.kernel(
            cute.zipped_divide(mB, vec),
            cute.zipped_divide(mP, vec),
            cute.zipped_divide(mA, vec),
            cute.zipped_divide(mR, vec),
            cute.zipped_divide(mG, vec),
            cute.zipped_divide(mW, vec),
            cute.zipped_divide(mO, vec),
            cute.zipped_divide(mU, vec),
            M,
            eps,
            eps_out,
            mCnt,
            tma_a,
            gA3,
            tma_o,
            gO3,
            tma_u,
            gU3,
            tma_b,
            gB4,
            tma_p,
            gP3,
            *rearm,
        ).launch(
            grid=[grid_x, self.C, 1],
            block=[self.threads, 1, 1],
            cluster=[1, self.C, 1] if cutlass.const_expr(self.C > 1) else None,
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.jit
    def _allreduce(
        self,
        vals: cute.Tensor,
        count: cutlass.Constexpr[int],
        stride: cutlass.Constexpr[int],
        buf: cute.Tensor,
        mbar: cute.Pointer,
        parity: Int32,
        phase: Int32,
        rank: Int32,
    ):
        """Sum ``vals[0:count]`` over every thread of the cluster; every thread gets the totals."""
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        for k in cutlass.range_constexpr(count):
            v = vals[k]
            for i in cutlass.range_constexpr(5):
                v = v + cute.arch.shuffle_sync_bfly(v, offset=1 << i)
            vals[k] = v
        slot = rank * self.warps + warp
        if cutlass.const_expr(self.C == 1):
            if lane == 0:
                for k in cutlass.range_constexpr(count):
                    buf[parity, slot * stride + k] = vals[k]
            cute.arch.barrier()
        else:
            if cute.arch.thread_idx()[0] == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(mbar + parity, self.slots * count * 4)
            if lane < self.C:
                for k in cutlass.range_constexpr(count):
                    _store_remote_f32(
                        vals[k],
                        buf.iterator + cute.crd2idx((parity, slot * stride + k), buf.layout),
                        mbar + parity,
                        lane,
                    )
            cute.arch.mbarrier_wait(mbar + parity, phase)
        for k in cutlass.range_constexpr(count):
            v = Float32(0.0)
            if lane < self.slots:
                v = buf[parity, lane * stride + k]
            for i in cutlass.range_constexpr(5):
                v = v + cute.arch.shuffle_sync_bfly(v, offset=1 << i)
            vals[k] = v

    @cute.kernel
    def kernel(
        self,
        gB: cute.Tensor,
        gP: cute.Tensor,
        gA: cute.Tensor,
        gR: cute.Tensor,
        gG: cute.Tensor,
        gW: cute.Tensor,
        gO: cute.Tensor,
        gU: cute.Tensor,
        M: Int32,
        eps: Float32,
        eps_out: Float32,
        mCnt: Optional[cute.Tensor],
        tma_a: Optional[cute.CopyAtom],
        gA3: Optional[cute.Tensor],
        tma_o: Optional[cute.CopyAtom],
        gO3: Optional[cute.Tensor],
        tma_u: Optional[cute.CopyAtom],
        gU3: Optional[cute.Tensor],
        tma_b: Optional[cute.CopyAtom],
        gB4: Optional[cute.Tensor],
        tma_p: Optional[cute.CopyAtom],
        gP3: Optional[cute.Tensor],
        mPrev: Optional[cute.Tensor],
        mMineRows: Optional[cute.Tensor],
        mPrevRows: Optional[cute.Tensor],
    ):
        N = self.N
        K = N - 1
        H = self.H
        V = self.V
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if cutlass.const_expr(self.early_trigger):
            cute.arch.griddepcontrol_launch_dependents()

        rank = Int32(0)
        if cutlass.const_expr(self.C > 1):
            rank = cute.arch.block_idx_in_cluster()
        col0 = bidy * (self.threads * V) + tidx

        smem = cutlass.utils.SmemAllocator()
        stat_cols = self.slots * self.slot_stride
        stat_buf = smem.allocate_tensor(
            Float32, cute.make_layout((2, stat_cols), stride=(stat_cols, 1)), byte_alignment=16
        )
        norm_buf = stat_buf
        if cutlass.const_expr(self.fuse_norm):
            norm_buf = smem.allocate_tensor(
                Float32,
                cute.make_layout((2, self.slots), stride=(self.slots, 1)),
                byte_alignment=16,
            )
        mbar = smem.allocate_array(cutlass.Int64, num_elems=4)
        row_layout = cute.make_layout((1, self.cols), stride=(self.cols, 1))
        box_layout = cute.make_layout(
            (_TMA_BOX, self.boxes, 1, 1), stride=(1, _TMA_BOX, self.cols, self.cols)
        )
        sLv = tSa = tGa = land_bar = None
        if cutlass.const_expr(self.tma_load):
            sL = smem.allocate_tensor(BFloat16, row_layout, byte_alignment=128)
            sLv = cute.zipped_divide(sL, (1, _VEC))
            land_bar = smem.allocate_array(cutlass.Int64, num_elems=1)
        rows = None
        if cutlass.const_expr(self.check_rows):
            sB = smem.allocate_tensor(
                BFloat16,
                cute.make_layout((K, self.cols), stride=(self.cols, 1)),
                byte_alignment=128,
            )
            sP = sB
            if cutlass.const_expr(self.fuse_add):
                sP = smem.allocate_tensor(BFloat16, row_layout, byte_alignment=128)
            rows_bar = smem.allocate_array(cutlass.Int64, num_elems=1)
        sOv = tSo = tGo = sUv = tSu = tGu = None
        if cutlass.const_expr(self.tma_store):
            sO = smem.allocate_tensor(BFloat16, row_layout, byte_alignment=128)
            sOv = cute.zipped_divide(sO, (1, _VEC))
            if cutlass.const_expr(self.fuse_add):
                sU = smem.allocate_tensor(BFloat16, row_layout, byte_alignment=128)
                sUv = cute.zipped_divide(sU, (1, _VEC))

        if cutlass.const_expr(self.C > 1):
            if tidx == 0:
                for i in cutlass.range_constexpr(4):
                    cute.arch.mbarrier_init(mbar + i, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.cluster_arrive_relaxed()
        if cutlass.const_expr(self.tma_load):
            if tidx == 0:
                cute.arch.mbarrier_v1_init(land_bar, 1)
                cpasync.prefetch_descriptor(tma_a)
                if cutlass.const_expr(self.check_rows):
                    cute.arch.mbarrier_v1_init(rows_bar, 1)
                    cpasync.prefetch_descriptor(tma_b)
                    if cutlass.const_expr(self.fuse_add):
                        cpasync.prefetch_descriptor(tma_p)
            cute.arch.mbarrier_init_fence()
            cute.arch.barrier()
            tSa, tGa = cpasync.tma_partition(
                tma_a,
                0,
                cute.make_layout(1),
                cute.group_modes(cute.make_tensor(sL.iterator, box_layout), 0, 3),
                cute.group_modes(
                    cute.local_tile(gA3, (_TMA_BOX, self.boxes, 1), (0, bidy, None)), 0, 3
                ),
            )
        if cutlass.const_expr(self.check_rows):
            bank_box = cute.make_layout(
                (_TMA_BOX, self.boxes, 1, K, 1),
                stride=(1, _TMA_BOX, self.cols, self.cols, K * self.cols),
            )
            tSb, tGb = cpasync.tma_partition(
                tma_b,
                0,
                cute.make_layout(1),
                cute.group_modes(cute.make_tensor(sB.iterator, bank_box), 0, 4),
                cute.group_modes(
                    cute.local_tile(gB4, (_TMA_BOX, self.boxes, 1, K), (0, bidy, None, 0)), 0, 4
                ),
            )
            loads = [(tma_b, tGb, tSb)]
            if cutlass.const_expr(self.fuse_add):
                tSp, tGp = cpasync.tma_partition(
                    tma_p,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(cute.make_tensor(sP.iterator, box_layout), 0, 3),
                    cute.group_modes(
                        cute.local_tile(gP3, (_TMA_BOX, self.boxes, 1), (0, bidy, None)), 0, 3
                    ),
                )
                loads.append((tma_p, tGp, tSp))
            rows = (
                rows_bar,
                loads,
                cute.zipped_divide(sB, (1, _VEC)),
                cute.zipped_divide(sP, (1, _VEC)),
            )
        if cutlass.const_expr(self.tma_store):
            tSo, tGo = cpasync.tma_partition(
                tma_o,
                0,
                cute.make_layout(1),
                cute.group_modes(cute.make_tensor(sO.iterator, box_layout), 0, 3),
                cute.group_modes(
                    cute.local_tile(gO3, (_TMA_BOX, self.boxes, 1), (0, bidy, None)), 0, 3
                ),
            )
            if cutlass.const_expr(self.fuse_add):
                tSu, tGu = cpasync.tma_partition(
                    tma_u,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(cute.make_tensor(sU.iterator, box_layout), 0, 3),
                    cute.group_modes(
                        cute.local_tile(gU3, (_TMA_BOX, self.boxes, 1), (0, bidy, None)), 0, 3
                    ),
                )

        q = []
        w_out = []
        for v in cutlass.range_constexpr(V):
            col = col0 + v * self.threads
            q.append(
                gR[(None, (0, col))].load().to(Float32) * gG[(None, (0, col))].load().to(Float32)
            )
            if cutlass.const_expr(self.fuse_norm):
                w_out.append(gW[(None, (0, col))].load().to(Float32))

        if cutlass.const_expr(self.enable_pdl and not self.fgs_consumer):
            cute.arch.griddepcontrol_wait()

        stats = cute.make_rmem_tensor(cute.make_layout((self.nstat,)), Float32)
        nstats = cute.make_rmem_tensor(cute.make_layout((1,)), Float32)
        it = Int32(0)
        pphase = Int32(0)
        rphase = Int32(0)
        for tok in cutlass.range(bidx, M, gdim, unroll=1):
            parity = it & 1
            phase = (it >> 1) & 1
            if cutlass.const_expr(self.tma_store):
                # The previous token's TMA stores must finish reading the staging rows first.
                if it > 0:
                    if warp == 0:
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    cute.arch.barrier()

            xs = []
            if cutlass.const_expr(self.tma_load):
                pphase, rphase = self._fgs_token_tma(
                    xs,
                    gB,
                    gP,
                    gA,
                    gU,
                    sUv,
                    q,
                    stats,
                    tok,
                    M,
                    col0,
                    mCnt,
                    tma_a,
                    tGa,
                    tSa,
                    sLv,
                    land_bar,
                    pphase,
                    rows,
                    rphase,
                    it,
                    warp,
                )
            else:
                for n in cutlass.range_constexpr(K):
                    row = n * M + tok
                    xs.append([gB[(None, (row, col0 + v * self.threads))].load() for v in range(V)])
                last = [gP[(None, (tok, col0 + v * self.threads))].load() for v in range(V)]
                if cutlass.const_expr(self.fuse_add):
                    for v in cutlass.range_constexpr(V):
                        col = col0 + v * self.threads
                        a = gA[(None, (tok, col))].load()
                        last[v] = (last[v].to(Float32) + a.to(Float32)).to(BFloat16)
                        if cutlass.const_expr(self.fgs_producer):
                            self._emit(gU, sUv, tok, col, tidx + v * self.threads, _pzo(last[v]))
                        elif cutlass.const_expr(self.pzo_updated):
                            gU[(None, (tok, col))].store(_pzo(last[v]))
                        else:
                            gU[(None, (tok, col))].store(last[v])
                xs.append(last)

                for n in cutlass.range_constexpr(N):
                    ss = Float32(0.0)
                    dot = Float32(0.0)
                    for v in cutlass.range_constexpr(V):
                        xf = xs[n][v].to(Float32)
                        ss = ss + (xf * xf).reduce(
                            cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0
                        )
                        dot = dot + (xf * q[v]).reduce(
                            cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0
                        )
                    stats[n] = ss
                    stats[N + n] = dot

            if cutlass.const_expr(self.C > 1):
                if it == 0:
                    cute.arch.cluster_wait()
            self._allreduce(
                stats, self.nstat, self.slot_stride, stat_buf, mbar, parity, phase, rank
            )

            logits = []
            for n in cutlass.range_constexpr(N):
                rs = cute.math.rsqrt(stats[n] / Float32(H) + eps, fastmath=True)
                logits.append(stats[N + n] * rs)
            mx = logits[0]
            for n in cutlass.range_constexpr(1, N):
                mx = cutlass.max(mx, logits[n])
            wts = []
            wsum = Float32(0.0)
            for n in cutlass.range_constexpr(N):
                wn = cute.math.exp2((logits[n] - mx) * Float32(_LOG2E), fastmath=True)
                wts.append(wn)
                wsum = wsum + wn
            inv_s = Float32(1.0) / wsum

            mix = []
            for v in cutlass.range_constexpr(V):
                acc = xs[0][v].to(Float32) * wts[0]
                for n in cutlass.range_constexpr(1, N):
                    acc = acc + xs[n][v].to(Float32) * wts[n]
                mix.append((acc * inv_s).to(BFloat16))

            if cutlass.const_expr(self.fuse_norm):
                ss = Float32(0.0)
                for v in cutlass.range_constexpr(V):
                    mf = mix[v].to(Float32)
                    ss = ss + (mf * mf).reduce(
                        cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0
                    )
                nstats[0] = ss
                self._allreduce(nstats, 1, 1, norm_buf, mbar + 2, parity, phase, rank)
                rstd = cute.math.rsqrt(nstats[0] / Float32(H) + eps_out, fastmath=True)
                for v in cutlass.range_constexpr(V):
                    col = col0 + v * self.threads
                    mf = mix[v].to(Float32)
                    if cutlass.const_expr(self.norm_kimi):
                        y = ((mf * rstd).to(BFloat16).to(Float32) * w_out[v]).to(BFloat16)
                    else:
                        y = (mf * rstd * w_out[v]).to(BFloat16)
                    if cutlass.const_expr(self.fgs_producer):
                        y = _pzo(y)
                    self._emit(gO, sOv, tok, col, tidx + v * self.threads, y)
            else:
                for v in cutlass.range_constexpr(V):
                    col = col0 + v * self.threads
                    if cutlass.const_expr(self.fgs_producer):
                        self._emit(gO, sOv, tok, col, tidx + v * self.threads, _pzo(mix[v]))
                    else:
                        gO[(None, (tok, col))].store(mix[v])
            if cutlass.const_expr(self.tma_store):
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier()
                if warp == 0:
                    cute.copy(tma_o, tSo[(None, 0)], tGo[(None, tok)])
                    if cutlass.const_expr(self.fuse_add):
                        cute.copy(tma_u, tSu[(None, 0)], tGu[(None, tok)])
                    cute.arch.cp_async_bulk_commit_group()
            it = it + 1

        if cutlass.const_expr(self.rearm_prev):
            if bidx == 0:
                if bidy == 0:
                    if tidx == 0:
                        mMineRows[0] = M
            prev_rows = M
            if cutlass.const_expr(mPrevRows is not None):
                prev_rows = mPrevRows[0]
            prev_base = mPrev.iterator.toint()
            for r in cutlass.range(bidx, prev_rows, gdim, unroll=1):
                for v in cutlass.range_constexpr(V):
                    col = col0 + v * self.threads
                    _st_v4_word(
                        prev_base + (cutlass.Int64(r) * H + cutlass.Int64(col * _VEC)) * 2,
                        Int32(-0x7FFF8000),
                    )

        if cutlass.const_expr(self.C > 1):
            if it == 0:
                cute.arch.cluster_wait()
        if cutlass.const_expr(self.tma_store):
            if warp == 0:
                cute.arch.cp_async_bulk_wait_group(0)
        if cutlass.const_expr(self.enable_pdl and not self.early_trigger):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _emit(self, gT: cute.Tensor, sTv, tok: Int32, col: Int32, local: Int32, val):
        """Store an output vector: into the TMA staging row (``tma_store``) or straight to global memory."""
        if cutlass.const_expr(self.tma_store):
            sTv[(None, (0, local))].store(val)
        else:
            gT[(None, (tok, col))].store(val)

    @cute.jit
    def _row_stats(self, x: list, q: list, stats: cute.Tensor, n: cutlass.Constexpr[int]):
        ss = Float32(0.0)
        dot = Float32(0.0)
        for v in cutlass.range_constexpr(self.V):
            xf = x[v].to(Float32)
            ss = ss + (xf * xf).reduce(
                cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0
            )
            dot = dot + (xf * q[v]).reduce(
                cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0
            )
        stats[n] = ss
        stats[self.N + n] = dot

    @cute.jit
    def _finish_row(self, xs, row: list, last: list, gU, sUv, q, stats, tok, col0):
        """Fold the published attention row into the candidates (and the updated residual with ``fuse_add``)."""
        tidx, _, _ = cute.arch.thread_idx()
        for v in cutlass.range_constexpr(self.V):
            if cutlass.const_expr(self.fuse_add):
                col = col0 + v * self.threads
                last[v] = (last[v].to(Float32) + row[v].to(Float32)).to(BFloat16)
                if cutlass.const_expr(self.fgs_producer):
                    self._emit(gU, sUv, tok, col, tidx + v * self.threads, _pzo(last[v]))
                else:
                    gU[(None, (tok, col))].store(last[v])
            else:
                last.append(row[v])
        xs.append(last)
        self._row_stats(last, q, stats, self.N - 1)

    @cute.jit
    def _fgs_token_tma(
        self,
        xs: list,
        gB: cute.Tensor,
        gP: cute.Tensor,
        gA: cute.Tensor,
        gU: cute.Tensor,
        sUv,
        q: list,
        stats: cute.Tensor,
        tok: Int32,
        M: Int32,
        col0: Int32,
        cnt: cute.Tensor,
        tma_a: cute.CopyAtom,
        tGa: cute.Tensor,
        tSa: cute.Tensor,
        sLv: cute.Tensor,
        bar: cute.Pointer,
        pphase: Int32,
        rows,
        rphase: Int32,
        it: Int32,
        warp: Int32,
    ):
        """Consumer token body with the hardware check: warp 0 issues the TMA load of this CTA's part of the
        attention row with ``report_valid`` while every warp sums the bank rows; then warp 0 polls the primary
        phase and re-issues the load while it lands with the -0.0 sentinel, the other warps block on the
        conditional phase (complete and valid). With ``check_rows`` the bank and prefix rows land the same way
        on their own barrier (``rows``) before the sums. Returns the primary-phase parities to wait for next."""
        K = self.N - 1
        V = self.V
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        tx_bytes = self.cols * 2
        if warp == 0:
            if cutlass.const_expr(self.check_rows):
                self._issue_rows(rows, tok)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar, tx_bytes)
            cute.copy(
                tma_a,
                tGa[(None, tok)],
                tSa[(None, 0)],
                tma_bar_ptr=bar,
                report_valid=cpasync.SentinelPattern.PER_16BYTES_8000,
            )
        last = []
        if cutlass.const_expr(self.check_rows):
            rphase = self._land_rows(rows, rphase, tok, cnt, it, warp)
            _, _, sBv, sPv = rows
            for n in cutlass.range_constexpr(K):
                xs.append([sBv[(None, (n, tidx + v * self.threads))].load() for v in range(V)])
            if cutlass.const_expr(self.fuse_add):
                last = [sPv[(None, (0, tidx + v * self.threads))].load() for v in range(V)]
        else:
            for n in cutlass.range_constexpr(K):
                row = n * M + tok
                xs.append([gB[(None, (row, col0 + v * self.threads))].load() for v in range(V)])
            if cutlass.const_expr(self.fuse_add):
                last = [gP[(None, (tok, col0 + v * self.threads))].load() for v in range(V)]
        for n in cutlass.range_constexpr(K):
            self._row_stats(xs[n], q, stats, n)
        if warp == 0:
            retries = Int32(0)
            pending = Int32(1)
            while pending != 0:
                complete, invalid = cute.arch.mbarrier_try_wait_primary(bar, pphase)
                if cute.arch.vote_all_sync(complete):
                    pphase = pphase ^ 1
                    if cute.arch.vote_any_sync(invalid):
                        retries = retries + 1
                        if cutlass.const_expr(self.spin_limit > 0):
                            if retries > self.spin_limit:
                                wait_timeout("attention-residual mix input")
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(bar, tx_bytes)
                        cute.copy(
                            tma_a,
                            tGa[(None, tok)],
                            tSa[(None, 0)],
                            tma_bar_ptr=bar,
                            report_valid=cpasync.SentinelPattern.PER_16BYTES_8000,
                        )
                    else:
                        pending = Int32(0)
            if lane == 0:
                if retries > 0:
                    _red_add(cnt.iterator.toint(), Int32(1))
                    _red_add((cnt.iterator + 1).toint(), retries)
        else:
            cute.arch.mbarrier_wait_conditional(bar, it & 1)
        row = [sLv[(None, (0, tidx + v * self.threads))].load() for v in range(V)]
        self._finish_row(xs, row, last, gU, sUv, q, stats, tok, col0)
        return pphase, rphase

    @cute.jit
    def _issue_rows(self, rows, tok: Int32):
        """Warp 0: TMA loads of this CTA's columns of the K bank rows and, with ``fuse_add``, the prefix row."""
        bar, loads, _, _ = rows
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(bar, self.rows_bytes)
        for i in cutlass.range_constexpr(len(loads)):
            atom, tG, tS = loads[i]
            cute.copy(
                atom,
                tG[(None, tok)],
                tS[(None, 0)],
                tma_bar_ptr=bar,
                report_valid=cpasync.SentinelPattern.PER_16BYTES_8000,
            )

    @cute.jit
    def _land_rows(self, rows, rphase: Int32, tok: Int32, cnt: cute.Tensor, it: Int32, warp: Int32):
        """Wait until the bank and prefix rows land valid. Warp 0 re-issues them while they land with the
        sentinel and counts each re-issue in ``cnt[3]``; the other warps block on the conditional phase."""
        bar = rows[0]
        if warp == 0:
            retries = Int32(0)
            pending = Int32(1)
            while pending != 0:
                complete, invalid = cute.arch.mbarrier_try_wait_primary(bar, rphase)
                if cute.arch.vote_all_sync(complete):
                    rphase = rphase ^ 1
                    if cute.arch.vote_any_sync(invalid):
                        retries = retries + 1
                        if cutlass.const_expr(self.spin_limit > 0):
                            if retries > self.spin_limit:
                                wait_timeout("attention-residual mix bank or prefix row")
                        with cute.arch.elect_one():
                            _red_add((cnt.iterator + 3).toint(), Int32(1))
                        self._issue_rows(rows, tok)
                    else:
                        pending = Int32(0)
        else:
            cute.arch.mbarrier_wait_conditional(bar, it & 1)
        return rphase


@dsl_user_op
def _bulk_g2s(
    dst: cute.Pointer, src: cute.Pointer, mbar: cute.Pointer, nbytes: int, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            dst.toint(loc=loc, ip=ip).ir_value(),
            src.toint(loc=loc, ip=ip).ir_value(),
            Int32(nbytes).ir_value(loc=loc, ip=ip),
            mbar.toint(loc=loc, ip=ip).ir_value(),
        ],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


def _asm(result_type, operands, text, constraints, loc, ip, pure=False):
    return llvm.inline_asm(
        result_type,
        operands,
        text,
        constraints,
        has_side_effects=not pure,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_v4_word(addr: cutlass.Int64, w: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)] + [Int32(w).ir_value(loc=loc, ip=ip)] * 4,
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _ld_relaxed_v4(addr: cutlass.Int64, *, loc=None, ip=None):
    """16-B load that bypasses L1, so a re-read sees the producer's newest value."""
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.relaxed.gpu.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _unpublished(words, *, loc=None, ip=None) -> Int32:
    """Nonzero iff the 16-B chunk ``words`` still starts with the bf16 -0.0 sentinel."""
    return Int32(
        _asm(
            T.i32(),
            [Int32(words[0]).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b32 t;\nand.b32 t, $1, 0xFFFF;\nset.eq.u32.u32 $0, t, 0x8000;\n}",
            "=r,r",
            loc,
            ip,
            pure=True,
        )
    )


@dsl_user_op
def _ld_shared_b32(addr: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.b32 $0, [$1];",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_shared_v4(addr: Int32, words, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip)] + [Int32(w).ir_value(loc=loc, ip=ip) for w in words],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _mbarrier_test(mbar: cute.Pointer, parity: Int32, *, loc=None, ip=None) -> Int32:
    """1 if the phase with ``parity`` has completed (non-blocking ``mbarrier.test_wait``), else 0."""
    return Int32(
        _asm(
            T.i32(),
            [
                Int32(mbar.toint(loc=loc, ip=ip)).ir_value(),
                Int32(parity).ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            ".reg .pred p;\n"
            "mbarrier.test_wait.parity.shared::cta.b64 p, [$1], $2;\n"
            "selp.u32 $0, 1, 0, p;\n"
            "}",
            "=r,r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _fence_proxy_async_smem(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.proxy.async.shared::cta;", "", loc, ip)


@dsl_user_op
def _pzo_b32(w: Int32, *, loc=None, ip=None) -> Int32:
    """Turn each bf16 -0.0 half of ``w`` into +0.0: x + (+0) is x for every other value under round-to-nearest."""
    return Int32(
        _asm(
            T.i32(),
            [Int32(w).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b32 z;\nmov.b32 z, 0;\nadd.rn.bf16x2 $0, $1, z;\n}",
            "=r,r",
            loc,
            ip,
            pure=True,
        )
    )


@dsl_user_op
def _red_add(addr: cutlass.Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [cutlass.Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "red.relaxed.gpu.global.add.u32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def _nanosleep(ns: Int32, *, loc=None, ip=None) -> None:
    _asm(None, [Int32(ns).ir_value(loc=loc, ip=ip)], "nanosleep.u32 $0;", "r", loc, ip)


@cute.jit
def _pzo(val):
    chunk = cute.make_rmem_tensor(val.shape, BFloat16)
    chunk.store(val)
    words = cute.recast_tensor(chunk, Int32)
    for i in cutlass.range_constexpr(_VEC // 2):
        words[i] = _pzo_b32(words[i])
    return chunk.load()


@cute.jit
def _lamport_wait(
    words: list,
    addrs: list,
    cnt: cute.Tensor,
    max_spins: cutlass.Constexpr[int],
):
    """Re-read this thread's 16-B chunks ``words[i]`` (from ``addrs[i]``) until none starts with -0.0.

    Warp-uniform: the whole warp loops while any lane still holds a sentinel, so the warp leaves converged.
    After ``max_spins`` rounds it waits for the producer grid and takes the final values. Counters: warps that
    waited, re-read rounds, fallbacks.
    """
    lane = cute.arch.lane_idx()
    stale = Int32(0)
    for i in cutlass.range_constexpr(len(words)):
        if _unpublished([words[i][k] for k in range(4)]) != 0:
            stale = stale | (1 << i)
    if cute.arch.vote_any_sync(stale != 0):
        if lane == 0:
            _red_add(cnt.iterator.toint(), Int32(1))
        spins = Int32(0)
        delay = Int32(32)
        go = Int32(1)
        while go != 0:
            done = Int32(0)
            if spins == max_spins:
                if lane == 0:
                    _red_add((cnt.iterator + 2).toint(), Int32(1))
                cute.arch.griddepcontrol_wait()
                done = Int32(1)
            else:
                _nanosleep(delay)
                delay = cutlass.min(delay * 2, Int32(1024))
            for i in cutlass.range_constexpr(len(words)):
                if ((stale >> i) & 1) != 0:
                    w = _ld_relaxed_v4(addrs[i])
                    for k in cutlass.range_constexpr(4):
                        words[i][k] = w[k]
            stale = Int32(0)
            for i in cutlass.range_constexpr(len(words)):
                if _unpublished([words[i][k] for k in range(4)]) != 0:
                    stale = stale | (1 << i)
            if lane == 0:
                _red_add((cnt.iterator + 1).toint(), Int32(1))
            spins = spins + 1
            go = Int32(0)
            if cute.arch.vote_any_sync(stale != 0):
                go = Int32(1)
            if done != 0:
                go = Int32(0)
        cute.arch.sync_warp()


@cute.jit
def _lamport_patch(
    vals: list,
    addrs: list,
    cnt: cute.Tensor,
    max_spins: cutlass.Constexpr[int],
):
    """``vals``: this thread's chunks of an attention row as already loaded; returns them once published."""
    chunks, words = [], []
    for v in cutlass.range_constexpr(len(vals)):
        chunk = cute.make_rmem_tensor(vals[v].shape, BFloat16)
        chunk.store(vals[v])
        chunks.append(chunk)
        words.append(cute.recast_tensor(chunk, Int32))
    _lamport_wait(words, addrs, cnt, max_spins)
    return [c.load() for c in chunks]


def _split_candidates(num_candidates: int, max_chunk: int):
    nchunks = -(-num_candidates // max_chunk)
    sizes = [
        num_candidates // nchunks + (1 if i < num_candidates % nchunks else 0)
        for i in range(nchunks)
    ]
    chunks, start = [], 0
    for size in sizes:
        chunks.append(list(range(start, start + size)))
        start += size
    return chunks


class AttnResMixPipeKernel:
    """Many-token variant: persistent CTAs fed by a bulk-copy shared-memory ring.

    The last warp issues one ``cp.async.bulk`` per (token, row) into a ``stages``-deep ring of H-wide
    slots, so HBM reads run ``stages`` rows ahead of the consumers whatever N is. Consumer warps take the
    candidates in chunks of at most ``max_chunk`` rows, copy them to registers, release the slots and fold
    each chunk into an online softmax (the rescaling of stock online_v2).

    Lane 0 of every warp posts its warp's chunk sums to a reduction slot; lanes 0..2c-1 then sum one
    column each over the warps and broadcast. Without ``overlap`` a named barrier separates post and
    collect. With ``overlap`` the post arrives on a per-slot mbarrier and the warp loads and reduces the
    next chunk before collecting the previous one; a warp can then be at most two reductions ahead of
    another, so four slots make slot reuse safe. ``overlap`` keeps two chunks live and needs the registers.

    ``fgs_consumer`` reads the attention output (the last row of each token) while its producer is still
    running, on the same grid, token order and producer loop. Each consumer warp tests the attention-row
    chunks it took from the ring; a warp with a chunk that still starts with the bf16 -0.0 sentinel re-reads
    them from global memory together (warp-uniform backoff; after ``fgs_max_spins`` rounds it waits for the
    producer grid). With ``fgs_producer_check`` the producer warp does it instead: the attention row lands on a
    separate mbarrier and the warp, polling between issuing rows, checks the oldest landed row in shared memory
    (word 0 of each 16-B chunk), patches stale chunks and only then releases the row to the consumer warps.
    """

    RED_SLOTS = 4

    def __init__(
        self,
        num_candidates: int,
        hidden_size: int = 7168,
        vecs_per_thread: int = 2,
        stages: int = 12,
        max_chunk: int = 3,
        fuse_add: bool = False,
        fuse_norm: bool = False,
        norm_mode: str = "flashinfer",
        enable_pdl: bool = False,
        overlap: bool = False,
        fgs_consumer: bool = False,
        fgs_max_spins: int = 1 << 16,
        fgs_producer_check: bool = False,
    ):
        assert 2 <= num_candidates <= _MAX_CANDIDATES
        assert norm_mode in ("flashinfer", "kimi")
        assert hidden_size % (_VEC * vecs_per_thread) == 0
        self.N = num_candidates
        self.H = hidden_size
        self.V = vecs_per_thread
        self.stages = stages
        self.consumers = hidden_size // (_VEC * vecs_per_thread)
        assert self.consumers % 32 == 0 and self.consumers + 32 <= 1024, self.consumers
        self.cwarps = self.consumers // 32
        self.threads = self.consumers + 32
        self.fuse_add = fuse_add
        self.fuse_norm = fuse_norm
        self.norm_kimi = norm_mode == "kimi"
        self.enable_pdl = enable_pdl
        self.overlap = overlap
        self.rows_per_token = num_candidates + (1 if fuse_add else 0)
        self.chunks = _split_candidates(num_candidates, max_chunk)
        self.max_stat = 2 * max(len(c) for c in self.chunks)
        self.slot_stride = self.max_stat + 1
        self.reductions_per_token = len(self.chunks) + (1 if fuse_norm else 0)
        assert not fgs_consumer or enable_pdl, "the FGS consumer must be launched with PDL"
        # One bit per 16-B chunk a producer lane scans.
        assert not fgs_consumer or hidden_size // (_VEC * 32) <= 31
        self.fgs_consumer = fgs_consumer
        self.fgs_max_spins = fgs_max_spins
        self.fgs_producer_check = fgs_consumer and fgs_producer_check
        # A token's attention row is issued once its slot is free, i.e. at most S // R + 1 tokens after the
        # oldest one still unchecked, so this many landing barriers are never reused while armed.
        self.fgs_chk = stages // self.rows_per_token + 2

    def smem_bytes(self) -> int:
        red = self.RED_SLOTS * self.cwarps * self.slot_stride * 4
        nbytes = self.stages * self.H * 2 + red + (2 * self.stages + self.RED_SLOTS) * 8 + 256
        if self.fgs_producer_check:
            nbytes += self.fgs_chk * 8
        return nbytes

    @cute.jit
    def __call__(
        self,
        mB: cute.Tensor,
        mP: cute.Tensor,
        mA: cute.Tensor,
        mR: cute.Tensor,
        mG: cute.Tensor,
        mW: cute.Tensor,
        mO: cute.Tensor,
        mU: cute.Tensor,
        M: Int32,
        grid_x: Int32,
        eps: Float32,
        eps_out: Float32,
        stream,
    ):
        self._launch(mB, mP, mA, mR, mG, mW, mO, mU, M, grid_x, eps, eps_out, None, stream)

    @cute.jit
    def call_fgs(
        self,
        mB: cute.Tensor,
        mP: cute.Tensor,
        mA: cute.Tensor,
        mR: cute.Tensor,
        mG: cute.Tensor,
        mW: cute.Tensor,
        mO: cute.Tensor,
        mU: cute.Tensor,
        M: Int32,
        grid_x: Int32,
        eps: Float32,
        eps_out: Float32,
        mCnt: cute.Tensor,
        stream,
    ):
        """Host entry of the ``fgs_consumer`` build: ``__call__`` plus the int32[4] counters."""
        self._launch(mB, mP, mA, mR, mG, mW, mO, mU, M, grid_x, eps, eps_out, mCnt, stream)

    def _launch(self, mB, mP, mA, mR, mG, mW, mO, mU, M, grid_x, eps, eps_out, mCnt, stream):
        vec = (1, _VEC)
        self.kernel(
            mB,
            mP,
            mA,
            cute.zipped_divide(mR, vec),
            cute.zipped_divide(mG, vec),
            cute.zipped_divide(mW, vec),
            cute.zipped_divide(mO, vec),
            cute.zipped_divide(mU, vec),
            M,
            eps,
            eps_out,
            mCnt,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[self.threads, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.jit
    def _post(
        self,
        vals: cute.Tensor,
        count: cutlass.Constexpr[int],
        buf: cute.Tensor,
        red_bar: cute.Pointer,
        j: Int32,
    ):
        """Post this warp's sums of ``vals[0:count]`` for reduction ``j``."""
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        for k in cutlass.range_constexpr(count):
            v = vals[k]
            for i in cutlass.range_constexpr(5):
                v = v + cute.arch.shuffle_sync_bfly(v, offset=1 << i)
            vals[k] = v
        if lane == 0:
            slot = j % self.RED_SLOTS
            for k in cutlass.range_constexpr(count):
                buf[slot, warp * self.slot_stride + k] = vals[k]
            if cutlass.const_expr(self.overlap):
                cute.arch.mbarrier_arrive(red_bar + slot)
        if cutlass.const_expr(not self.overlap):
            cute.arch.barrier(barrier_id=1, number_of_threads=self.consumers)

    @cute.jit
    def _collect(
        self,
        vals: cute.Tensor,
        count: cutlass.Constexpr[int],
        buf: cute.Tensor,
        red_bar: cute.Pointer,
        j: Int32,
    ):
        """Wait for reduction ``j`` and leave its CTA totals in ``vals[0:count]``."""
        lane = cute.arch.lane_idx()
        slot = j % self.RED_SLOTS
        if cutlass.const_expr(self.overlap):
            cute.arch.mbarrier_wait(red_bar + slot, (j // self.RED_SLOTS) & 1)
        total = Float32(0.0)
        if lane < count:
            for w in cutlass.range_constexpr(self.cwarps):
                total = total + buf[slot, w * self.slot_stride + lane]
        for k in cutlass.range_constexpr(count):
            vals[k] = cute.arch.shuffle_sync(total, offset=k)

    @cute.jit
    def _fgs_produce(
        self,
        mB: cute.Tensor,
        mP: cute.Tensor,
        mA: cute.Tensor,
        M: Int32,
        ring: cute.Tensor,
        full: cute.Pointer,
        empty: cute.Pointer,
        chk: cute.Pointer,
        cnt: cute.Tensor,
    ):
        """Producer warp of the ``fgs_consumer`` build: issues rows like the default loop (each attention row
        onto its own ``chk`` barrier) and, whenever the oldest unchecked attention row has landed, checks and
        releases it. Neither waits for the other, so the ring stays as full as in the default build."""
        K = self.N - 1
        H = self.H
        S = self.stages
        R = self.rows_per_token
        C = self.fgs_chk
        row_bytes = H * 2
        lane = cute.arch.lane_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        attn = mA if self.fuse_add else mP
        rows = (M - bidx + gdim - 1) // gdim * R
        r = Int32(0)
        j = Int32(0)
        while j * R < rows:
            idle = Int32(1)
            if r < rows:
                slot = r % S
                parity = ((r // S) & 1) ^ 1
                if cute.arch.vote_any_sync(_mbarrier_test(empty + slot, parity) != 0):
                    idle = Int32(0)
                    if lane == 0:
                        cute.arch.mbarrier_wait(empty + slot, parity)
                        i = r % R
                        tok = bidx + r // R * gdim
                        if i == R - 1:
                            landed = chk + (r // R) % C
                            cute.arch.mbarrier_arrive_and_expect_tx(landed, row_bytes)
                            _bulk_g2s(
                                ring.iterator + slot * H,
                                attn.iterator + cutlass.Int64(tok) * H,
                                landed,
                                row_bytes,
                            )
                        else:
                            cute.arch.mbarrier_arrive_and_expect_tx(full + slot, row_bytes)
                            src = mP.iterator + cutlass.Int64(tok) * H
                            if i < K:
                                src = (
                                    mB.iterator
                                    + (cutlass.Int64(i) * cutlass.Int64(M) + cutlass.Int64(tok)) * H
                                )
                            _bulk_g2s(ring.iterator + slot * H, src, full + slot, row_bytes)
                    r = r + 1
            if j * R + R - 1 < r:
                if cute.arch.vote_any_sync(_mbarrier_test(chk + j % C, (j // C) & 1) != 0):
                    idle = Int32(0)
                    self._fgs_release(ring, full, chk, attn, j, bidx + j * gdim, cnt)
                    j = j + 1
            if idle != 0:
                _nanosleep(Int32(32))

    @cute.jit
    def _fgs_release(
        self,
        ring: cute.Tensor,
        full: cute.Pointer,
        chk: cute.Pointer,
        attn: cute.Tensor,
        j: Int32,
        tok: Int32,
        cnt: cute.Tensor,
    ):
        """Check the landed attention row of the ``j``-th token (``tok``), patch it, hand it to the consumers."""
        H = self.H
        R = self.rows_per_token
        NK = H // (_VEC * 32)
        lane = cute.arch.lane_idx()
        slot = (j * R + R - 1) % self.stages
        cute.arch.mbarrier_wait(chk + j % self.fgs_chk, (j // self.fgs_chk) & 1)
        dst = Int32((ring.iterator + slot * H).toint()) + lane * 16
        src = (attn.iterator + cutlass.Int64(tok) * H).toint() + lane * 16
        stale = Int32(0)
        for k0 in cutlass.range_constexpr(0, NK, 7):
            group = [_ld_shared_b32(dst + k * 512) for k in range(k0, min(k0 + 7, NK))]
            for k, w in enumerate(group, k0):
                if _unpublished([w]) != 0:
                    stale = stale | (1 << k)
        if cute.arch.vote_any_sync(stale != 0):
            if lane == 0:
                _red_add(cnt.iterator.toint(), Int32(1))
            spins = Int32(0)
            delay = Int32(32)
            go = Int32(1)
            while go != 0:
                done = Int32(0)
                if spins == self.fgs_max_spins:
                    if lane == 0:
                        _red_add((cnt.iterator + 2).toint(), Int32(1))
                    cute.arch.griddepcontrol_wait()
                    done = Int32(1)
                else:
                    _nanosleep(delay)
                    delay = cutlass.min(delay * 2, Int32(1024))
                for k in cutlass.range_constexpr(NK):
                    if ((stale >> k) & 1) != 0:
                        w = _ld_relaxed_v4(src + k * 512)
                        fresh = done
                        if _unpublished(w) == 0:
                            fresh = Int32(1)
                        if fresh != 0:
                            _st_shared_v4(dst + k * 512, w)
                            stale = stale & ~(1 << k)
                if lane == 0:
                    _red_add((cnt.iterator + 1).toint(), Int32(1))
                spins = spins + 1
                go = Int32(0)
                if cute.arch.vote_any_sync(stale != 0):
                    go = Int32(1)
            # Order these generic-proxy stores before the bulk copy that refills the slot.
            _fence_proxy_async_smem()
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(full + slot)

    @cute.jit
    def _fgs_patch(self, vals: list, attn: cute.Tensor, tok: Int32, cnt: cute.Tensor):
        """This thread's chunks of attention row ``tok``, re-read from global memory while unpublished."""
        tidx, _, _ = cute.arch.thread_idx()
        addrs = [
            (
                attn.iterator + (cutlass.Int64(tok) * self.H + (tidx + v * self.consumers) * _VEC)
            ).toint()
            for v in range(self.V)
        ]
        return _lamport_patch(vals, addrs, cnt, self.fgs_max_spins)

    @cute.jit
    def _consume_token(
        self,
        tok: Int32,
        it: Int32,
        sv: cute.Tensor,
        full: cute.Pointer,
        empty: cute.Pointer,
        red_buf: cute.Tensor,
        red_bar: cute.Pointer,
        q: list,
        w_out: list,
        acc: list,
        xf: cute.Tensor,
        stats: list,
        gO: cute.Tensor,
        gU: cute.Tensor,
        eps: Float32,
        eps_out: Float32,
        attn: Optional[cute.Tensor] = None,
        cnt: Optional[cute.Tensor] = None,
    ):
        N = self.N
        K = N - 1
        H = self.H
        V = self.V
        S = self.stages
        R = self.rows_per_token
        RED = self.reductions_per_token
        NCH = len(self.chunks)
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        m_run = Float32(0.0)
        s_run = Float32(0.0)
        pending = []

        for c in cutlass.range_constexpr(NCH + 1):
            if cutlass.const_expr(c < NCH):
                cand = self.chunks[c]
                nc = len(cand)
                st = stats[c % 2]
                xs = []
                for n in cand:
                    r = it * R + n
                    slot = r % S
                    cute.arch.mbarrier_wait(full + slot, (r // S) & 1)
                    vals = [sv[(None, (slot, tidx + v * self.consumers))].load() for v in range(V)]
                    if cutlass.const_expr(self.fuse_add and n == K):
                        slot_a = (r + 1) % S
                        cute.arch.mbarrier_wait(full + slot_a, ((r + 1) // S) & 1)
                        adds = [
                            sv[(None, (slot_a, tidx + v * self.consumers))].load() for v in range(V)
                        ]
                        cute.arch.sync_warp()
                        if lane == 0:
                            cute.arch.mbarrier_arrive(empty + slot_a)
                        if cutlass.const_expr(self.fgs_consumer and not self.fgs_producer_check):
                            adds = self._fgs_patch(adds, attn, tok, cnt)
                        for v in cutlass.range_constexpr(V):
                            vals[v] = (vals[v].to(Float32) + adds[v].to(Float32)).to(BFloat16)
                            gU[(None, (tok, tidx + v * self.consumers))].store(vals[v])
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(empty + slot)
                    if cutlass.const_expr(
                        self.fgs_consumer
                        and not self.fgs_producer_check
                        and not self.fuse_add
                        and n == K
                    ):
                        vals = self._fgs_patch(vals, attn, tok, cnt)
                    xs.append(vals)
                for jj in cutlass.range_constexpr(nc):
                    ss = (Float32(0.0), Float32(0.0))
                    dot = (Float32(0.0), Float32(0.0))
                    for v in cutlass.range_constexpr(V):
                        xf.store(xs[jj][v].to(Float32))
                        for i in cutlass.range_constexpr(0, _VEC, 2):
                            pair = (xf[i], xf[i + 1])
                            ss = cute.arch.fma_packed_f32x2(pair, pair, ss)
                            dot = cute.arch.fma_packed_f32x2(pair, (q[v][i], q[v][i + 1]), dot)
                    st[jj] = ss[0] + ss[1]
                    st[nc + jj] = dot[0] + dot[1]
                self._post(st, 2 * nc, red_buf, red_bar, it * RED + c)
                pending.append((c, nc, xs))
                if cutlass.const_expr(not self.overlap):
                    c_done = c
                else:
                    c_done = c - 1
            else:
                c_done = NCH - 1 if self.overlap else -1

            if cutlass.const_expr(c_done >= 0 and c_done == pending[0][0]):
                cd, nc, xs = pending.pop(0)
                st = stats[cd % 2]
                self._collect(st, 2 * nc, red_buf, red_bar, it * RED + cd)
                logits = []
                for jj in cutlass.range_constexpr(nc):
                    rs = cute.math.rsqrt(st[jj] / Float32(H) + eps, fastmath=True)
                    logits.append(st[nc + jj] * rs)
                m_new = logits[0]
                for jj in cutlass.range_constexpr(1, nc):
                    m_new = cutlass.max(m_new, logits[jj])
                if cutlass.const_expr(cd > 0):
                    m_new = cutlass.max(m_new, m_run)
                wts = []
                wsum = Float32(0.0)
                for jj in cutlass.range_constexpr(nc):
                    wj = cute.math.exp2((logits[jj] - m_new) * Float32(_LOG2E), fastmath=True)
                    wts.append(wj)
                    wsum = wsum + wj
                corr = Float32(0.0)
                if cutlass.const_expr(cd > 0):
                    corr = cute.math.exp2((m_run - m_new) * Float32(_LOG2E), fastmath=True)
                for v in cutlass.range_constexpr(V):
                    for jj in cutlass.range_constexpr(nc):
                        xf.store(xs[jj][v].to(Float32))
                        for i in cutlass.range_constexpr(0, _VEC, 2):
                            pair = (xf[i], xf[i + 1])
                            wpair = (wts[jj], wts[jj])
                            if cutlass.const_expr(jj == 0 and cd == 0):
                                out = cute.arch.mul_packed_f32x2(pair, wpair)
                            elif cutlass.const_expr(jj == 0):
                                old = cute.arch.mul_packed_f32x2(
                                    (acc[v][i], acc[v][i + 1]), (corr, corr)
                                )
                                out = cute.arch.fma_packed_f32x2(pair, wpair, old)
                            else:
                                out = cute.arch.fma_packed_f32x2(
                                    pair, wpair, (acc[v][i], acc[v][i + 1])
                                )
                            acc[v][i] = out[0]
                            acc[v][i + 1] = out[1]
                if cutlass.const_expr(cd == 0):
                    s_run = wsum
                else:
                    s_run = s_run * corr + wsum
                m_run = m_new

        inv_s = Float32(1.0) / s_run
        mix = [(acc[v].load() * inv_s).to(BFloat16) for v in range(V)]
        if cutlass.const_expr(self.fuse_norm):
            st = stats[0]
            ss = (Float32(0.0), Float32(0.0))
            for v in cutlass.range_constexpr(V):
                xf.store(mix[v].to(Float32))
                for i in cutlass.range_constexpr(0, _VEC, 2):
                    pair = (xf[i], xf[i + 1])
                    ss = cute.arch.fma_packed_f32x2(pair, pair, ss)
            st[0] = ss[0] + ss[1]
            self._post(st, 1, red_buf, red_bar, it * RED + RED - 1)
            self._collect(st, 1, red_buf, red_bar, it * RED + RED - 1)
            rstd = cute.math.rsqrt(st[0] / Float32(H) + eps_out, fastmath=True)
            for v in cutlass.range_constexpr(V):
                col = tidx + v * self.consumers
                mf = mix[v].to(Float32)
                w = w_out[v].load()
                if cutlass.const_expr(self.norm_kimi):
                    y = ((mf * rstd).to(BFloat16).to(Float32) * w).to(BFloat16)
                else:
                    y = (mf * rstd * w).to(BFloat16)
                gO[(None, (tok, col))].store(y)
        else:
            for v in cutlass.range_constexpr(V):
                gO[(None, (tok, tidx + v * self.consumers))].store(mix[v])

    @cute.kernel
    def kernel(
        self,
        mB: cute.Tensor,
        mP: cute.Tensor,
        mA: cute.Tensor,
        gR: cute.Tensor,
        gG: cute.Tensor,
        gW: cute.Tensor,
        gO: cute.Tensor,
        gU: cute.Tensor,
        M: Int32,
        eps: Float32,
        eps_out: Float32,
        mCnt: Optional[cute.Tensor],
    ):
        N = self.N
        K = N - 1
        H = self.H
        S = self.stages
        R = self.rows_per_token
        row_bytes = H * 2
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        smem = cutlass.utils.SmemAllocator()
        ring = smem.allocate_tensor(
            BFloat16, cute.make_layout((S, H), stride=(H, 1)), byte_alignment=128
        )
        red_cols = self.cwarps * self.slot_stride
        red_buf = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.RED_SLOTS, red_cols), stride=(red_cols, 1)),
            byte_alignment=16,
        )
        full = smem.allocate_array(cutlass.Int64, num_elems=S)
        empty = smem.allocate_array(cutlass.Int64, num_elems=S)
        red_bar = smem.allocate_array(cutlass.Int64, num_elems=self.RED_SLOTS)
        chk = None
        if cutlass.const_expr(self.fgs_producer_check):
            chk = smem.allocate_array(cutlass.Int64, num_elems=self.fgs_chk)
        if tidx == 0:
            for s in cutlass.range_constexpr(S):
                cute.arch.mbarrier_init(full + s, 1)
                cute.arch.mbarrier_init(empty + s, self.cwarps)
            for s in cutlass.range_constexpr(self.RED_SLOTS):
                cute.arch.mbarrier_init(red_bar + s, self.cwarps)
            if cutlass.const_expr(self.fgs_producer_check):
                for s in cutlass.range_constexpr(self.fgs_chk):
                    cute.arch.mbarrier_init(chk + s, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if cutlass.const_expr(self.enable_pdl and not self.fgs_consumer):
            cute.arch.griddepcontrol_wait()

        if warp == self.cwarps:
            if cutlass.const_expr(self.fgs_producer_check):
                self._fgs_produce(mB, mP, mA, M, ring, full, empty, chk, mCnt)
            elif lane == 0:
                it = Int32(0)
                for tok in cutlass.range(bidx, M, gdim, unroll=1):
                    for i in cutlass.range_constexpr(R):
                        r = it * R + i
                        slot = r % S
                        cute.arch.mbarrier_wait(empty + slot, ((r // S) & 1) ^ 1)
                        cute.arch.mbarrier_arrive_and_expect_tx(full + slot, row_bytes)
                        if cutlass.const_expr(i < K):
                            src = (
                                mB.iterator
                                + (cutlass.Int64(i) * cutlass.Int64(M) + cutlass.Int64(tok)) * H
                            )
                        elif cutlass.const_expr(i == K):
                            src = mP.iterator + cutlass.Int64(tok) * H
                        else:
                            src = mA.iterator + cutlass.Int64(tok) * H
                        _bulk_g2s(ring.iterator + slot * H, src, full + slot, row_bytes)
                    it = it + 1
        else:
            args = (ring, full, empty, red_buf, red_bar, gR, gG, gW, gO, gU)
            if cutlass.const_expr(self.fgs_consumer and not self.fgs_producer_check):
                self._consumers(*args, M, eps, eps_out, mA if self.fuse_add else mP, mCnt)
            else:
                self._consumers(*args, M, eps, eps_out)

        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _consumers(
        self,
        ring: cute.Tensor,
        full: cute.Pointer,
        empty: cute.Pointer,
        red_buf: cute.Tensor,
        red_bar: cute.Pointer,
        gR: cute.Tensor,
        gG: cute.Tensor,
        gW: cute.Tensor,
        gO: cute.Tensor,
        gU: cute.Tensor,
        M: Int32,
        eps: Float32,
        eps_out: Float32,
        attn: Optional[cute.Tensor] = None,
        cnt: Optional[cute.Tensor] = None,
    ):
        V = self.V
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        sv = cute.zipped_divide(ring, (1, _VEC))
        q = []
        for v in cutlass.range_constexpr(V):
            col = tidx + v * self.consumers
            qv = cute.make_rmem_tensor(cute.make_layout((1, _VEC)), Float32)
            qv.store(
                gR[(None, (0, col))].load().to(Float32) * gG[(None, (0, col))].load().to(Float32)
            )
            q.append(qv)
        w_out = []
        if cutlass.const_expr(self.fuse_norm):
            for v in cutlass.range_constexpr(V):
                wv = cute.make_rmem_tensor(cute.make_layout((1, _VEC)), Float32)
                wv.store(gW[(None, (0, tidx + v * self.consumers))].load().to(Float32))
                w_out.append(wv)
        acc = [cute.make_rmem_tensor(cute.make_layout((1, _VEC)), Float32) for _ in range(V)]
        xf = cute.make_rmem_tensor(cute.make_layout((1, _VEC)), Float32)
        stats = [
            cute.make_rmem_tensor(cute.make_layout((self.max_stat,)), Float32),
            cute.make_rmem_tensor(cute.make_layout((self.max_stat,)), Float32),
        ]
        args = (sv, full, empty, red_buf, red_bar, q, w_out, acc, xf, stats, gO, gU)
        it = Int32(0)
        for tok in cutlass.range(bidx, M, gdim, unroll=1):
            self._consume_token(tok, it, *args, eps, eps_out, attn, cnt)
            it = it + 1


for _kernel_cls in (AttnResMixKernel, AttnResMixPipeKernel):
    _kernel_cls.kernel.set_name_prefix(
        _kernel_cls.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
    )


# ("reg", cluster_n, vecs_per_thread) or ("pipe", vecs_per_thread, stages, max_chunk[, overlap]).
# Tuned on a 212-SM SM107: the register kernel wins up to 64 tokens, pipe V4 S14 c3 above that for every N.
SMALL_M_CONFIG = ("reg", 7, 1)
MID_M_CONFIG = ("reg", 4, 1)
PIPE_CONFIG = ("pipe", 4, 14, 3)


def default_config(num_tokens: int) -> Tuple:
    if num_tokens <= 16:
        return SMALL_M_CONFIG
    if num_tokens <= 64:
        return MID_M_CONFIG
    return PIPE_CONFIG


def _normalize_config(config: Tuple) -> Tuple:
    if len(config) == 2:
        return ("reg",) + tuple(config)
    if config[0] == "pipe" and len(config) == 4:
        return tuple(config) + (False,)
    return tuple(config)


@functools.lru_cache(maxsize=None)
def _compiled(
    num_candidates: int,
    hidden_size: int,
    config: Tuple,
    fuse_add: bool,
    fuse_norm: bool,
    norm_mode: str,
    enable_pdl: bool,
    fgs_consumer: bool = False,
    fgs_producer: bool = False,
    fgs_max_spins: int = 1 << 16,
    fgs_producer_check: bool = False,
    rearm: str = "",
    fgs_spin_limit: int = 0,
    check_rows: bool = False,
    pzo_updated: bool = False,
):
    """``rearm``: "" (no re-arm), "rows" (the previous slot's first M rows) or "word" (its rows word's rows)."""
    if config[0] == "pipe":
        _, vecs, stages, max_chunk, overlap = config
        kernel = AttnResMixPipeKernel(
            num_candidates,
            hidden_size,
            vecs,
            stages,
            max_chunk,
            fuse_add,
            fuse_norm,
            norm_mode,
            enable_pdl,
            overlap,
            fgs_consumer=fgs_consumer,
            fgs_max_spins=fgs_max_spins,
            fgs_producer_check=fgs_producer_check,
        )
    else:
        _, cluster_n, vecs = config
        kernel = AttnResMixKernel(
            num_candidates,
            hidden_size,
            cluster_n,
            vecs,
            fuse_add,
            fuse_norm,
            norm_mode,
            enable_pdl,
            fgs_consumer=fgs_consumer,
            fgs_producer=fgs_producer,
            rearm_prev=bool(rearm),
            spin_limit=fgs_spin_limit,
            check_rows=check_rows,
            pzo_updated=pzo_updated,
        )
    entry = kernel
    extra = []
    if fgs_consumer:
        entry = kernel.call_fgs
        extra = [cute.runtime.make_fake_compact_tensor(Int32, (4,), assumed_align=16)]
    rearm_args = []
    if rearm:
        rearm_args = [
            cute.runtime.make_fake_compact_tensor(
                BFloat16, (cute.sym_int(), hidden_size), stride_order=(1, 0), assumed_align=16
            )
        ] + [
            cute.runtime.make_fake_compact_tensor(Int32, (1,), assumed_align=4)
            for _ in range(2 if rearm == "word" else 1)
        ]
    act = cute.runtime.make_fake_compact_tensor(
        BFloat16, (cute.sym_int(), hidden_size), stride_order=(1, 0), assumed_align=16
    )
    bank = cute.runtime.make_fake_compact_tensor(
        BFloat16, (cute.sym_int(), hidden_size), stride_order=(1, 0), assumed_align=16
    )
    wgt = cute.runtime.make_fake_compact_tensor(
        BFloat16, (1, hidden_size), stride_order=(1, 0), assumed_align=16
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        entry,
        bank,
        act,
        act,
        wgt,
        wgt,
        wgt,
        act,
        act,
        Int32(1),
        Int32(1),
        Float32(1e-5),
        Float32(1e-5),
        *extra,
        stream,
        *rearm_args,
        options="--enable-tvm-ffi",
    )


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _producer_check(fgs_check: str, fuse_add: bool, num_candidates: int) -> bool:
    if fgs_check not in ("auto", "consumer", "producer"):
        raise ValueError(f"attn_res_mix: unknown fgs_check {fgs_check!r}")
    if fgs_check == "auto":
        return not fuse_add and num_candidates <= 4
    return fgs_check == "producer"


def make_fgs_counters(device=None) -> torch.Tensor:
    """Counters of ``fgs_consumer`` calls, never reset by the kernels.

    [warps that waited, re-read rounds, fallbacks, bank and prefix TMA re-issues (``fgs_check_rows``)].
    """
    return torch.zeros(4, dtype=torch.int32, device=device or "cuda")


def attn_res_mix(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    eps: float,
    *,
    addend: Optional[torch.Tensor] = None,
    out_norm_weight: Optional[torch.Tensor] = None,
    out_norm_eps: float = 1e-5,
    norm_mode: str = "flashinfer",
    config: Optional[Tuple] = None,
    grid_x: int = 0,
    enable_pdl: bool = False,
    out: Optional[torch.Tensor] = None,
    updated: Optional[torch.Tensor] = None,
    fgs_consumer: bool = False,
    fgs_producer: bool = False,
    fgs_counters: Optional[torch.Tensor] = None,
    fgs_max_spins: int = 1 << 16,
    fgs_check: str = "auto",
    fgs_attn_check: str = "tma",
    fgs_tma_store: bool = True,
    fgs_links_off: bool = False,
    fgs_trigger: str = "entry",
    rearm_prev: Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None,
    fgs_spin_limit: int = 0,
    fgs_check_rows: bool = False,
    fgs_pzo_updated: bool = False,
):
    """Attention-residual mix (+ optional fused add / output RMSNorm).

    prefix: bf16 [M, H]; bank: bf16 [K, M, H] (or anything viewable as [K * M, H]) with K = N - 1 >= 1;
    res_weight / rms_weight / out_norm_weight: bf16 [H].
    ``config`` defaults to :func:`default_config`. ``grid_x`` = number of token clusters (CTAs for
    "pipe") launched; 0 means one per token for "reg" and one per SM for "pipe".
    Returns ``out`` or, with ``addend``, ``(updated_prefix, out)``.

    ``fgs_consumer`` skips the PDL wait and reads the attention output -- ``addend``, or ``prefix`` when there is
    none -- while its producer still runs, re-reading 16-B chunks that hold a -0.0 (producers must never store
    -0.0; after ``fgs_max_spins`` rounds the kernel waits for the producer grid); the other inputs must already
    be complete, or come from armed slots with ``fgs_check_rows``. Counters go to ``fgs_counters``
    (:func:`make_fgs_counters`). ``out`` and
    ``updated`` must be given: the kernel may start before the producer ends, so its outputs must not share memory
    the producer still uses. ``fgs_producer`` ("reg" kernel) triggers its dependents at entry and never stores
    -0.0. Both launch with PDL. ``fgs_check`` ("pipe" kernel): "consumer" warps or the "producer" warp test the
    attention row; "auto" takes the producer warp for snapshot sites with N <= 4, where it measured faster.
    The "reg" consumer lands the row by a TMA load with ``report_valid`` and re-issues it while it reads -0.0 (no
    software poll, no grid-wait fallback); with ``fgs_spin_limit`` > 0 it traps after that many re-issues of one
    row. The "reg" producer writes its outputs through shared memory and TMA
    stores and triggers its dependents at entry. ``fgs_attn_check``, ``fgs_tma_store``, ``fgs_links_off`` and
    ``fgs_trigger`` accept only those builds ("tma", True, False, "entry").

    ``fgs_check_rows`` ("reg" ``fgs_consumer``): the bank rows and, with ``addend``, the prefix are armed slots. The
    kernel lands them by TMA loads with ``report_valid`` and re-issues them while a 16-B chunk starts with -0.0, so
    their producers store whole 16-B chunks; with ``fgs_spin_limit`` > 0 it traps after that many re-issues.
    ``fgs_pzo_updated`` ("reg", with ``addend``) stores ``updated`` with -0.0 mapped to +0.0, for an ``updated``
    row in an armed slot.

    ``rearm_prev`` (``(prev, rows, prev_rows)``, "reg" ``fgs_producer``): after its own stores the kernel re-arms the
    previous MoE layer's mix slot ``prev`` (bf16 [>= M, H]) with -0.0 over its first M rows, or ``prev_rows[0]`` rows
    when ``prev_rows`` (int32 [1]) is given, and stores M into ``rows`` (int32 [1]), its own slot's rows word.
    """
    M, H = prefix.shape
    K = bank.numel() // (M * H)
    N = K + 1
    if not 2 <= N <= _MAX_CANDIDATES or bank.numel() != K * M * H:
        raise ValueError(
            f"attn_res_mix: unsupported bank shape {tuple(bank.shape)} for prefix [{M}, {H}]"
        )
    tensors = [prefix, bank, res_weight, rms_weight, addend, out_norm_weight, out, updated]
    for t in tensors:
        if t is not None and (
            t.dtype != torch.bfloat16 or not t.is_contiguous() or t.data_ptr() % 16
        ):
            raise ValueError("attn_res_mix: tensors must be contiguous 16-byte aligned bf16")
    config = _normalize_config(config or default_config(M))
    fuse_add = addend is not None
    fuse_norm = out_norm_weight is not None
    extra = []
    if fgs_producer and config[0] != "reg":
        raise ValueError("attn_res_mix: fgs_producer needs the register kernel")
    if fgs_check_rows and (not fgs_consumer or config[0] != "reg"):
        raise ValueError("attn_res_mix: fgs_check_rows needs the register kernel's fgs_consumer")
    if fgs_pzo_updated and (not fuse_add or config[0] != "reg"):
        raise ValueError("attn_res_mix: fgs_pzo_updated needs the register kernel and addend")
    if (fgs_consumer and (fgs_links_off or (config[0] == "reg" and fgs_attn_check != "tma"))) or (
        fgs_producer and (not fgs_tma_store or fgs_trigger != "entry")
    ):
        raise ValueError(
            "attn_res_mix: only the TMA report_valid consumer, TMA-store producer and entry trigger are built"
        )
    if fgs_consumer:
        if fgs_counters is None or out is None or (fuse_add and updated is None):
            raise ValueError(
                "attn_res_mix: fgs_consumer needs fgs_counters, out and (with addend) updated"
            )
        if fgs_counters.numel() != 4 or fgs_counters.dtype != torch.int32:
            raise ValueError("attn_res_mix: fgs_counters must come from make_fgs_counters()")
        extra = [fgs_counters]
    rearm = ""
    if rearm_prev is not None:
        prev, rows, prev_rows = rearm_prev
        words = (rows,) if prev_rows is None else (rows, prev_rows)
        if (
            not fgs_producer
            or prev.dtype != torch.bfloat16
            or prev.dim() != 2
            or prev.shape[1] != H
            or not prev.is_contiguous()
            or prev.data_ptr() % 16
            or any(w.dtype != torch.int32 or w.numel() != 1 for w in words)
        ):
            raise ValueError(
                "attn_res_mix: rearm_prev needs fgs_producer, a contiguous 16-byte aligned bf16 [rows, H] slot"
                " and int32 [1] rows words"
            )
        rearm = "rows" if prev_rows is None else "word"
        extra += [prev, *words]
    if fgs_consumer or fgs_producer:
        enable_pdl = True
    fn = _compiled(
        N,
        H,
        config,
        fuse_add,
        fuse_norm,
        norm_mode,
        enable_pdl,
        fgs_consumer,
        fgs_producer,
        fgs_max_spins if fgs_consumer else 1 << 16,
        fgs_consumer and config[0] == "pipe" and _producer_check(fgs_check, fuse_add, N),
        rearm,
        fgs_spin_limit if fgs_consumer and config[0] != "pipe" else 0,
        fgs_check_rows,
        fgs_pzo_updated and not fgs_producer,
    )
    if grid_x <= 0:
        grid_x = min(M, _num_sms(prefix.device.index)) if config[0] == "pipe" else M
    if out is None:
        out = torch.empty_like(prefix)
    if fuse_add and updated is None:
        updated = torch.empty_like(prefix)
    r = res_weight.reshape(1, H)
    fn(
        bank.reshape(K * M, H),
        prefix,
        addend if fuse_add else prefix,
        r,
        rms_weight.reshape(1, H),
        out_norm_weight.reshape(1, H) if fuse_norm else r,
        out,
        updated if fuse_add else out,
        M,
        grid_x,
        eps,
        out_norm_eps,
        *extra,
    )
    return (updated, out) if fuse_add else out
