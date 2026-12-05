# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 block-scale low-M GEMM whose epilogue pushes its output into the next MNNVL all-reduce (SM100 / SM103).

``out[M, N] = x[M, K] @ (W[N, K] * S)^T`` for a row-parallel FP8 block-scale projection followed by an MNNVL
all-reduce (the Kimi K3.1 attention ``o_proj`` with FP8 weights). It is the low-M kernel of
:mod:`fp8_block_scale_low_m_gemm` (same operands, tactic, MMA and split-K reduce-scatter) with another epilogue:
instead of storing its BF16 rows, each CTA stages the token chunks it owns token-major in shared memory and stores
them as 16-byte vectors into the Lamport slots of the all-reduce (:mod:`k3_lamport_ar`), each token row to its
owner's scatter slot (two-shot) or to every rank's slot (one-shot, multicast), with ``-0`` sent as ``+0`` as the
C++ all-reduce sends it. The consumer then finishes the all-reduce (``k3_lamport_ar.run_lamport_finish`` or the
attention-residual mix with ``lamport_finish``). The result is bit for bit the plain kernel's output at the same
tactic followed by the all-reduce; the output reaches the network without a store, a reload and a copy kernel.

The staged tile lives in the quantized-activation ring, which is dead once the last MMA has completed.

Ordering (the rules of :mod:`k3_lamport_ar`): the weight warp streams before ``griddepcontrol.wait`` as in the
plain kernel, but the dependents are released by the activation warp right after its wait (not by the weight
warp), so a consumer that reads the workspace's rotation state as soon as it is resident sees this call's state.
The epilogue reads the state after its own wait.
"""

from __future__ import annotations

import functools
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import Int32, Int64
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05

from . import fp8_block_scale_low_m_gemm as _fp8
from . import k3_lamport_ar as _lam
from .fp8_block_scale_low_m_gemm import (
    CTA_K,
    MMA_M,
    SF_VEC,
    Fp8BlockScaleLowMGemmKernel,
    LowMTactic,
)
from .utils import griddepcontrol_launch_dependents, griddepcontrol_wait

#: Largest token count the kernel serves (the low-M kernel's).
MAX_M = _fp8.LOW_M_MAX
#: Output columns per pushed vector (16 bytes of BF16) and vectors per staged token row.
_VEC_COLS = 8
_VECS_PER_TOKEN = MMA_M // _VEC_COLS


def _staged_tokens(tactic: LowMTactic) -> int:
    """Token rows one CTA stages: its whole tile, or the 4-token chunks it owns of a split-K tile."""
    if tactic.split_k == 1:
        return tactic.mma_n
    return 4 * _fp8._ceil_div(tactic.mma_n // 4, tactic.split_k)


class Fp8ArPushLowMGemmKernel(Fp8BlockScaleLowMGemmKernel):
    """:class:`Fp8BlockScaleLowMGemmKernel` whose epilogue pushes the BF16 rows into the Lamport slots of an
    all-reduce of ``world`` ranks over ``n`` columns (see the module docstring)."""

    def __init__(
        self, n: int, k: int, tactic: LowMTactic, use_pdl: bool, *, world: int, one_shot: bool
    ):
        super().__init__(n, k, tactic, use_pdl)
        if n % MMA_M:
            raise ValueError(
                f"N={n} must be a multiple of {MMA_M}: the epilogue pushes whole tiles"
            )
        self.world = world
        self.one_shot = one_shot
        self.staged_tokens = _staged_tokens(tactic)
        if self.staged_tokens * MMA_M * 2 > self.b_stages * self.b_stage_bytes:
            raise ValueError(f"tactic {tactic}: the staged tile does not fit the activation ring")

    @cute.jit
    def __call__(
        self,
        w_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        ws_ptr: cute.Pointer,
        peer_ptrs: Int64,
        mc_base: Int64,
        flags: Int64,
        ar_rank: Int32,
        m: Int32,
        stream: cuda.CUstream,
    ):
        n, k = self.n, self.k
        mW = cute.make_tensor(w_ptr, cute.make_layout((n, k, 1), stride=(k, 1, n * k)))
        mX = cute.make_tensor(x_ptr, cute.make_layout((m, k), stride=(k, 1)))
        # DeepGEMM packed UE8M0 weight scale, as in the plain kernel.
        mWS = cute.make_tensor(
            ws_ptr,
            cute.make_layout(
                (_fp8._ceil_div(n, MMA_M), (4, _fp8._ceil_div(k // CTA_K, 4))),
                stride=(MMA_M * 4, (1, 4 * n)),
            ),
        )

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
        b_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.b_stages
        )
        sfa_layout = blockscaled_utils.make_smem_layout_sfa(tiled_mma, self.mma_tiler, SF_VEC, 1)
        sfb_layout = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, SF_VEC, self.b_stages
        )
        x_layout = cute.make_layout(
            (self.mma_n, CTA_K, self.x_stages), stride=(CTA_K, 1, self.mma_n * CTA_K)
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
        tma_atom_x, tma_tensor_x = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mX,
            cute.slice_(x_layout, (None, None, 0)),
            (self.mma_n, CTA_K),
        )

        @cute.struct
        class SharedStorage:
            a_full: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            a_empty: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            x_full: cute.struct.MemRange[cutlass.Int64, self.x_stages]
            x_empty: cute.struct.MemRange[cutlass.Int64, self.x_stages]
            b_full: cute.struct.MemRange[cutlass.Int64, self.b_stages]
            b_empty: cute.struct.MemRange[cutlass.Int64, self.b_stages]
            acc_full: cutlass.Int64
            tmem_ready: cutlass.Int64
            tmem_free: cutlass.Int64
            mbox_full: cutlass.Int64
            peers_quantized: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            w_exp: cute.struct.MemRange[cutlass.Int32, self.kt_max]
            # Weight ring; reused to stage outgoing split-K partials after the mainloop.
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float8E4M3FN, max(cute.cosize(a_layout.outer), self.staging_bytes)
                ],
                1024,
            ]
            # Quantized-activation ring; reused to stage the pushed BF16 tile after the mainloop.
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(b_layout.outer)], 1024
            ]
            # Activation ring; reused as the split-K reduction mailbox after quantization.
            sXM: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.xm_bytes], 128]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfa_layout)], 128
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfb_layout)], 128
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_x,
            tma_tensor_x,
            mWS,
            peer_ptrs,
            mc_base,
            flags,
            ar_rank,
            m,
            a_layout,
            b_layout,
            sfa_layout,
            sfb_layout,
            x_layout,
        ).launch(
            grid=(self.n_tiles * self.split_k, 1, 1),
            block=(self.threads, 1, 1),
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
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_x: cute.CopyAtom,
        mXt: cute.Tensor,
        mWS: cute.Tensor,
        peer_ptrs: Int64,
        mc_base: Int64,
        flags: Int64,
        ar_rank: Int32,
        m: Int32,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
        x_layout: cute.Layout,
    ):
        """The plain kernel's warp dispatch with the push arguments and the push kernel's release order."""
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
        x_full = storage.x_full.data_ptr()
        x_empty = storage.x_empty.data_ptr()
        b_full = storage.b_full.data_ptr()
        b_empty = storage.b_empty.data_ptr()
        acc_full = storage.acc_full
        tmem_ready = storage.tmem_ready
        tmem_free = storage.tmem_free
        mbox_full = storage.mbox_full
        peers_quantized = storage.peers_quantized
        tmem_holding_buf = storage.tmem_holding_buf

        if warp_idx == _fp8._TMA_WARP:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_x)
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.a_stages):
                    cute.arch.mbarrier_init(a_full + i, 1)
                    cute.arch.mbarrier_init(a_empty + i, 1)
                for i in cutlass.range_constexpr(self.x_stages):
                    cute.arch.mbarrier_init(x_full + i, 1)
                    cute.arch.mbarrier_init(x_empty + i, self.warps_per_group)
                for i in cutlass.range_constexpr(self.b_stages):
                    cute.arch.mbarrier_init(b_full + i, self.warps_per_group)
                    cute.arch.mbarrier_init(b_empty + i, 1)
                cute.arch.mbarrier_init(acc_full, 1)
                cute.arch.mbarrier_init(tmem_ready, 1)
                cute.arch.mbarrier_init(tmem_free, 4)
                cute.arch.mbarrier_init(mbox_full, 1)
                cute.arch.mbarrier_init(peers_quantized, max(S - 1, 1))
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if cutlass.const_expr(S > 1):
            cute.arch.cluster_arrive_relaxed()

        if warp_idx == _fp8._TMA_WARP:
            # Weight producer: never waits on the previous grid, and does not release the dependents.
            sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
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
                    cache_policy=Int64(_fp8._EVICT_FIRST),
                )
        elif warp_idx == _fp8._X_WARP:
            # Activation producer: the only TMA that depends on the previous grid.
            if cutlass.const_expr(self.use_pdl):
                griddepcontrol_wait()
                # The dependent (the consumer that finishes the all-reduce) reads the workspace's
                # rotation state as soon as it is resident: release it only once this grid has
                # passed its own wait, i.e. every earlier grid (the previous call included) is done.
                griddepcontrol_launch_dependents()
            sX = cute.make_tensor(
                cute.recast_ptr(storage.sXM.data_ptr(), dtype=cutlass.BFloat16), x_layout
            )
            gX = cute.local_tile(mXt, (self.mma_n, CTA_K), (0, None))
            tXsX, tXgX = cpasync.tma_partition(
                tma_atom_x,
                0,
                cute.make_layout(1),
                cute.group_modes(sX, 0, 2),
                cute.group_modes(gX, 0, 2),
            )
            for kt in cutlass.range(kt_count, unroll=1):
                stage = kt % self.x_stages
                if kt >= self.x_stages:
                    cute.arch.mbarrier_wait(x_empty + stage, ((kt // self.x_stages) & 1) ^ 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(x_full + stage, self.x_stage_bytes)
                cute.copy(
                    tma_atom_x,
                    tXgX[(None, kt_start + kt)],
                    tXsX[(None, stage)],
                    tma_bar_ptr=x_full + stage,
                )
        elif warp_idx == _fp8._MMA_WARP:
            self.mma_warp(
                tiled_mma,
                storage,
                a_layout,
                b_layout,
                sfa_layout,
                sfb_layout,
                a_full,
                a_empty,
                b_full,
                b_empty,
                acc_full,
                tmem_ready,
                tmem_free,
                tmem_holding_buf,
                kt_count,
            )
        elif warp_idx >= _fp8._QUANT_WARP0:
            q = tidx - _fp8._QUANT_WARP0 * 32
            self.quantize_activations(
                storage,
                mWS,
                q,
                n_tile,
                kt_start,
                kt_count,
                x_full,
                x_empty,
                b_full,
                b_empty,
            )
            if cutlass.const_expr(S > 1):
                # The activation ring becomes the split-K mailbox: tell every peer once
                # all quantization warps are done reading it.
                cute.arch.barrier(
                    barrier_id=_fp8._QUANT_DONE_BARRIER_ID, number_of_threads=self.quant_threads
                )
                if warp_idx < _fp8._QUANT_WARP0 + 4:
                    cute.arch.cluster_wait()
                    if q == 0:
                        for p in cutlass.range_constexpr(1, S):
                            _fp8._mbarrier_arrive_remote(peers_quantized.toint(), (rank + p) % S)
            if warp_idx < _fp8._QUANT_WARP0 + 4:
                self.push_epilogue(
                    tiled_mma,
                    storage,
                    peer_ptrs,
                    mc_base,
                    flags,
                    ar_rank,
                    m,
                    q,
                    n_tile,
                    rank,
                    acc_full,
                    tmem_ready,
                    tmem_free,
                    mbox_full,
                    peers_quantized,
                    tmem_holding_buf,
                )

    @cute.jit
    def push_epilogue(
        self,
        tiled_mma: cute.TiledMma,
        storage,
        peer_ptrs: Int64,
        mc_base: Int64,
        flags: Int64,
        ar_rank: Int32,
        m: Int32,
        q: Int32,
        n_tile: Int32,
        rank: Int32,
        acc_full,
        tmem_ready,
        tmem_free,
        mbox_full,
        peers_quantized,
        tmem_holding_buf,
    ):
        """The plain epilogue up to the reduced FP32 rows, then the staged tile and the push."""
        S = self.split_k
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()
        cute.arch.mbarrier_wait(tmem_ready, 0)
        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
            cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc = cute.make_tensor(acc_tmem_ptr, tiled_mma.make_fragment_C(acc_shape).layout)
        tAcc = tCtAcc[((None, None), 0, 0)]
        copy_atom_t2r = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(self.mma_n)), cutlass.Float32
        )
        tiled_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc)
        thr_t2r = tiled_t2r.get_slice(q)
        tTR_tAcc = thr_t2r.partition_S(tAcc)
        tTR_cAcc = thr_t2r.partition_D(cute.make_identity_tensor((MMA_M, self.mma_n)))
        rAcc = cute.make_rmem_tensor(tTR_cAcc.shape, cutlass.Float32)

        cute.arch.mbarrier_wait(acc_full, 0)
        cute.copy(tiled_t2r, tTR_tAcc, rAcc)
        cute.arch.fence_view_async_tmem_load()
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(tmem_free)

        n_base = n_tile * MMA_M
        nchunks = cute.size(rAcc) // 4
        # Every thread holds one accumulator row (one output column). The staged tile is token-major
        # BF16 [staged token][row] in the quantized-activation ring, dead since the last MMA.
        row, _ = tTR_cAcc[0]
        stage_base = storage.sB.data_ptr().toint()
        token_bytes = MMA_M * 2
        if cutlass.const_expr(S == 1):
            for i in cutlass.range_constexpr(nchunks * 4):
                _, col = tTR_cAcc[i]
                _fp8._sts_u16(
                    stage_base + col * token_bytes + row * 2, _fp8._f32_to_bf16_bits(rAcc[i])
                )
        else:
            # Reduce-scatter over 4-column chunks as in the plain kernel: chunk c is owned by rank
            # c % S and is staged as token rows 4 * (c // S) .. + 3 of its owner.
            mbox_base = storage.sXM.data_ptr().toint()
            part_base = storage.sA.data_ptr().toint()
            mbar_addr = mbox_full.toint()
            slot_bytes = self.chunks_cap * MMA_M * 16
            my_chunks = Int32(0)
            for c in cutlass.range_constexpr(nchunks):
                _, col0 = tTR_cAcc[4 * c]
                if col0 < m:
                    if rank == c % S:
                        my_chunks = my_chunks + 1
                    else:
                        _fp8._sts_v4_f32(
                            part_base + (c % S) * slot_bytes + ((c // S) * MMA_M + q) * 16,
                            rAcc[4 * c],
                            rAcc[4 * c + 1],
                            rAcc[4 * c + 2],
                            rAcc[4 * c + 3],
                        )
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(barrier_id=_fp8._EPI_BARRIER_ID, number_of_threads=MMA_M)
            if q == 0:
                cute.arch.mbarrier_wait(peers_quantized, 0)
                for o in cutlass.range_constexpr(S):
                    if rank != o:
                        sent = Int32(0)
                        for c in cutlass.range_constexpr(o, nchunks, S):
                            _, col0 = tTR_cAcc[4 * c]
                            if col0 < m:
                                sent = sent + 1
                        if sent > 0:
                            slot = rank
                            if rank > o:
                                slot = rank - 1
                            _fp8._bulk_copy_to_peer(
                                mbox_base + slot * slot_bytes,
                                part_base + o * slot_bytes,
                                sent * (MMA_M * 16),
                                mbar_addr,
                                o,
                            )
                _fp8._bulk_commit()
            if my_chunks > 0:
                if q == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        mbox_full, my_chunks * ((S - 1) * MMA_M * 16)
                    )
                cute.arch.mbarrier_wait(mbox_full, 0)
                for c in cutlass.range_constexpr(nchunks):
                    _, col0 = tTR_cAcc[4 * c]
                    if col0 < m:
                        if rank == c % S:
                            for p in cutlass.range_constexpr(S - 1):
                                v0, v1, v2, v3 = _fp8._lds_v4_f32(
                                    mbox_base + p * slot_bytes + ((c // S) * MMA_M + q) * 16
                                )
                                rAcc[4 * c] = rAcc[4 * c] + v0
                                rAcc[4 * c + 1] = rAcc[4 * c + 1] + v1
                                rAcc[4 * c + 2] = rAcc[4 * c + 2] + v2
                                rAcc[4 * c + 3] = rAcc[4 * c + 3] + v3
                            for j in cutlass.range_constexpr(4):
                                _fp8._sts_u16(
                                    stage_base + ((c // S) * 4 + j) * token_bytes + row * 2,
                                    _fp8._f32_to_bf16_bits(rAcc[4 * c + j]),
                                )
        # The staged tile is complete once every epilogue thread has stored its row.
        cute.arch.barrier(barrier_id=_fp8._EPI_BARRIER_ID, number_of_threads=MMA_M)

        # The rotation state of the workspace is this call's: every earlier grid is done (the wait above).
        cur, _d, nbytes, _s, _c0, _c1, _c2, _c3 = _lam.lamport_state(flags)
        vecs = self.staged_tokens * _VECS_PER_TOKEN
        for i in cutlass.range_constexpr(_fp8._ceil_div(vecs, MMA_M)):
            v = q + i * MMA_M
            staged = v // _VECS_PER_TOKEN
            vec = v - staged * _VECS_PER_TOKEN
            tok = staged
            if cutlass.const_expr(S > 1):
                tok = ((staged // 4) * S + rank) * 4 + (staged - (staged // 4) * 4)
            if staged < self.staged_tokens:
                if tok < m:
                    w0, w1, w2, w3 = _fp8._lds_v4_b32(stage_base + staged * token_bytes + vec * 16)
                    dst = _lam.push_slot(
                        peer_ptrs,
                        mc_base,
                        cur,
                        nbytes,
                        tok,
                        ar_rank,
                        n_base + vec * _VEC_COLS,
                        self.world,
                        self.n,
                        self.one_shot,
                    )
                    _lam.push_v4(dst, w0, w1, w2, w3, self.one_shot)
        if cutlass.const_expr(S > 1):
            if q == 0:
                # The partial staging buffer must stay valid until the copies have read it.
                _fp8._bulk_wait_read()


def tactic_for(m: int, n: int, k: int) -> Optional[LowMTactic]:
    """The plain low-M kernel's tactic for ``m`` rows of an ``[N, K]`` weight, or ``None`` where the low-M kernel
    does not serve them or the push epilogue does not apply."""
    if n % MMA_M or k % CTA_K or not 1 <= m <= min(MAX_M, _fp8.kernel_max_m_for(n, k)):
        return None
    tactic = _fp8.default_tactic(m, n, k)
    kt_max = _fp8._ceil_div(k // CTA_K, tactic.split_k)
    if _staged_tokens(tactic) * MMA_M * 2 > min(tactic.b_stages, kt_max) * tactic.mma_n * CTA_K:
        return None
    return tactic


@functools.cache
def _compiled(n: int, k: int, tactic: LowMTactic, use_pdl: bool, world: int, one_shot: bool):
    kernel = Fp8ArPushLowMGemmKernel(n, k, tactic, use_pdl, world=world, one_shot=one_shot)
    address = Int64(1 << 20)
    return cute.compile(
        kernel,
        _fp8._dummy_ptr(cutlass.Float8E4M3FN),
        _fp8._dummy_ptr(cutlass.BFloat16),
        _fp8._dummy_ptr(cutlass.Uint8),
        address,
        address,
        address,
        Int32(0),
        Int32(1),
        _fp8._current_stream(torch.device("cuda")),
    )


def can_push(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> bool:
    """Whether :func:`run_fp8_gemm_ar_push` serves ``x [M, K] @ weight[N, K]^T``: the operands of the low-M GEMM
    (BF16 rows, FP8 weight, DeepGEMM-packed scale) on SM100 / SM103, at a row count its low-M kernel runs."""
    if not x.is_cuda or torch.cuda.get_device_capability(x.device) not in ((10, 0), (10, 3)):
        return False
    try:
        _fp8.check_inputs(x, weight, weight_scale)
    except ValueError:
        return False
    return tactic_for(x.shape[0], weight.shape[0], weight.shape[1]) is not None


def run_fp8_gemm_ar_push(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    workspace: "_lam.LamportWorkspace",
    one_shot: bool,
    use_pdl: bool = True,
    tactic: Optional[LowMTactic] = None,
) -> None:
    """Push ``x @ dequant(weight, weight_scale)^T`` (BF16 ``[M, N]``) into the Lamport slots of the next
    all-reduce on ``workspace`` (two-shot or ``one_shot`` transport). Check :func:`can_push` first.
    ``tactic`` overrides the plain kernel's default (for tuning)."""
    m, k = x.shape
    n = weight.shape[0]
    if tactic is None:
        tactic = tactic_for(m, n, k)
    if tactic is None or not 1 <= m <= tactic.mma_n:
        raise ValueError(f"no tactic for M={m} N={n} K={k}")
    _lam._check(workspace, m, n, one_shot)
    _compiled(n, k, tactic, bool(use_pdl), workspace.world, bool(one_shot))(
        _fp8._gmem_ptr(cutlass.Float8E4M3FN, weight),
        _fp8._gmem_ptr(cutlass.BFloat16, x),
        _fp8._gmem_ptr(cutlass.Uint8, weight_scale),
        Int64(workspace.peer_ptrs.data_ptr()),
        Int64(workspace.mc_base),
        Int64(workspace.flags.data_ptr()),
        Int32(workspace.rank),
        Int32(m),
        _fp8._current_stream(x.device),
    )


__all__ = ["MAX_M", "can_push", "run_fp8_gemm_ar_push", "tactic_for"]
