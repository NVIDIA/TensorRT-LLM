# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Fold-X: the TEP8 router fold (``ops/moe/router_fold.py``) split at its row-tile barrier
into two kernels, bit for bit the fold (and so the served chain) at 129..512 rows.

Kernel A (``FoldA``): the fold's phase 1 statement for statement (the served pre-wait BF16x3 split-K GEMM: grid
(2 expert tiles, T row tiles, S = SMs // (2 T) K splits), the same K tiles per split, the same three BF16 terms and MMA order,
the staged 16-byte partial stores into ``[S, rows, 256]`` FP32), then EXIT: no row-tile counter, no spin. Its 2 T S CTAs (1 per SM:
the 512-column TMEM allocation) leave as soon as their partials are stored, so the side-stream pool GEMM gets the SMs
earlier than behind the fold's barrier + sum + routing tail.
Kernel B (``FoldB``): the fold's phase 3 statement for statement per row (the ``_router_gemm_sum_kernel`` tree over the S partials
(``sum_plan``), mul.rn by the multiplier, the logit store; ``_full_routing_kernel``'s routing bits: sigmoid, (ordered(score +
bias), 255 - id) keys, 8 redux rounds, the weight-sum xor tree of the routing launch (num_warps 4 below 512 rows: xor 1, 4, 2;
num_warps 1 at >= 512: xor 2, 1, 4), div.rn by sum + eps), launched as a PDL dependent of A: ``griddepcontrol.wait`` returns once
A's grid completed and its stores are visible, which replaces the barrier. Small CTAs (no TMEM).
Every value is produced by the same instruction sequence on the same inputs as in the fold: only the synchronization and the
CTA that does a row's phase-3 work change (Q1). B's VEC (words per thread) changes only load vectorization, not any arithmetic.

PDL: A waits as the fold (pre-wait W loads); ``a_trigger`` 0 = implicit at exit (B launches when A has left), 1 = at A's entry
(B's CTAs may become resident beside A's and wait in griddepcontrol.wait; safe: every A CTA has issued the trigger, i.e. is
resident, before any B CTA is scheduled, and B reads nothing before its wait). B's trigger is implicit at exit (the assign).
Default off (knob ``MUSESPARK_OPEN_LOWMOE_FOLDX``).
"""

from __future__ import annotations

import functools
import importlib
from typing import Optional

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, cute
from cutlass.cute.nvgpu import cpasync

from tensorrt_llm._torch.cute_dsl_kernels.blackwell import router_tcgen05 as _tcgen05
from tensorrt_llm._torch.cute_dsl_kernels.blackwell.cute_ptx_utils import simple_tma_copy

PKG = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
RF = importlib.import_module(PKG + ".ops.moe.router_fold")
_decompose = RF._decompose
_ld_cg_v, _mul_rn, _tree_eval, sum_plan = RF._ld_cg_v, RF._mul_rn, RF._tree_eval, RF.sum_plan
_st_shared_f32, _copy_s2g_v4, _stamp_at = RF._st_shared_f32, RF._copy_s2g_v4, RF._stamp_at
_sigmoid, _route_key, _sort8, _top8_by_redux = (
    RF._sigmoid,
    RF._route_key,
    RF._sort8,
    RF._top8_by_redux,
)
_add_rn, _div_rn, _f32_bits, _lo32 = RF._add_rn, RF._div_rn, RF._f32_bits, RF._lo32
_shfl_xor_b32, _sel, _lt_u = RF._shfl_xor_b32, RF._sel, RF._lt_u
_ld_shared_b32, _st_shared_b32, _st_global_b32, _ld_global_b32 = (
    RF._ld_shared_b32,
    RF._st_shared_b32,
    RF._st_global_b32,
    RF._ld_global_b32,
)
EXPERTS, HIDDEN, TOP_K, ROW_TILE, CTR_WORDS = (
    RF.EXPERTS,
    RF.HIDDEN,
    RF.TOP_K,
    RF.ROW_TILE,
    RF.CTR_WORDS,
)


class FoldA(RF.Sm100BF16x3RouterFold):
    """Phase 1 of the served fold (the same __init__ / TMA / grid), then exit."""

    def __init__(self, splits: int, a_trigger: int = 0, stamps: int = 0) -> None:
        super().__init__(splits, 0, stamps, 1, 0)
        self.a_trigger = int(a_trigger)

    @cute.jit
    def __call__(
        self, X: cute.Tensor, W: cute.Tensor, parts: cute.Tensor, ctr: cute.Tensor, stream
    ):
        BN, BM, BK = self.cta_tile
        W_tma = self._make_tma(W, BM, BK)
        X_tma = self._make_tma(X, BN, BK)
        grid_m = cute.ceil_div(W.shape[0], BM)
        grid_n = cute.ceil_div(X.shape[0], BN)
        self.kernel_a(X_tma, W_tma, parts, ctr).launch(
            grid=(grid_m, grid_n, self.splits),
            block=(self.num_warps * 32, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel_a(
        self, X_tma: cpasync.TmaInfo, W_tma: cpasync.TmaInfo, out: cute.Tensor, ctr: cute.Tensor
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid_m, bid_n, bid_k = cute.arch.block_idx()
        split_k = self.splits
        warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_id = cute.arch.lane_idx()
        BN, BM, BK = self.cta_tile
        num_stages = self.num_stages
        N, K = X_tma.tma_tensor.shape
        M, _ = W_tma.tma_tensor.shape
        k_tiles = cute.ceil_div(K, BK)

        if cutlass.const_expr(self.a_trigger == 1):
            cute.arch.griddepcontrol_launch_dependents()

        smem = cutlass.utils.SmemAllocator()
        sX = smem.allocate_tensor(
            BFloat16, X_tma.smem_layout.outer, byte_alignment=128, swizzle=X_tma.smem_layout.inner
        )
        sW = smem.allocate_tensor(
            Float32, W_tma.smem_layout.outer, byte_alignment=128, swizzle=W_tma.smem_layout.inner
        )
        tma_full_mbar = smem.allocate_array(cutlass.Int64, num_stages)
        tma_empty_mbar = smem.allocate_array(cutlass.Int64, num_stages)
        w_full_mbar = smem.allocate_array(cutlass.Int64, num_stages)
        mma_mbar = smem.allocate_array(cutlass.Int64, 1)
        taddr = smem.allocate(Int32, 4)
        x_full_mbar = smem.allocate_array(cutlass.Int64, num_stages)
        BAR_PREP = 2
        BAR_EPI = 3
        acc_main = 0
        acc_res = BN
        w_tmem_base = BN * 2

        if warp_id == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(num_stages):
                    cute.arch.mbarrier_init(tma_full_mbar + i, 1)
                    cute.arch.mbarrier_init(tma_empty_mbar + i, 1)
                    cute.arch.mbarrier_init(w_full_mbar + i, 128)
                    cute.arch.mbarrier_init(x_full_mbar + i, 1)
                cute.arch.mbarrier_init(mma_mbar, 1)
                cute.arch.mbarrier_init_fence()
            _tcgen05.alloc(taddr)
        elif warp_id == 1:
            cpasync.prefetch_descriptor(X_tma.atom)
            cpasync.prefetch_descriptor(W_tma.atom)
        cute.arch.sync_threads()
        cta_lin = (bid_k * cute.arch.grid_dim()[1] + bid_n) * 2 + bid_m
        st_base = ctr.iterator.toint() + Int64(1024) + Int64(cta_lin * 64)
        if cutlass.const_expr(self.stamps != 0):
            if tid == 0:
                _stamp_at(st_base)

        # ---------------- phase 1: the served pre-wait BF16x3 GEMM (router_fold.py, unchanged) ----------------
        if warp_id == 9:
            gW_tiles = cute.local_tile(W_tma.tma_tensor, (BM, BK), (bid_m, None))
            gX_tiles = cute.local_tile(X_tma.tma_tensor, (BN, BK), (bid_n, None))
            n_tiles = (k_tiles - bid_k + split_k - 1) // split_k
            n_pre = cutlass.min(n_tiles, num_stages)
            for i in cutlass.range(n_pre, unroll=1):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(tma_full_mbar + i, BM * BK * 4)
                simple_tma_copy(
                    W_tma.atom,
                    gW_tiles[None, None, bid_k + i * split_k],
                    sW[None, None, i],
                    tma_full_mbar + i,
                )
            cute.arch.griddepcontrol_wait()
            for i in cutlass.range(n_tiles, unroll=1):
                stage_id = i % num_stages
                tile_k = bid_k + i * split_k
                if i >= num_stages:
                    cute.arch.mbarrier_wait(tma_empty_mbar + stage_id, ((i // num_stages) + 1) % 2)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            tma_full_mbar + stage_id, BM * BK * 4
                        )
                    simple_tma_copy(
                        W_tma.atom,
                        gW_tiles[None, None, tile_k],
                        sW[None, None, stage_id],
                        tma_full_mbar + stage_id,
                    )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(x_full_mbar + stage_id, BN * BK * 2)
                simple_tma_copy(
                    X_tma.atom,
                    gX_tiles[None, None, tile_k],
                    sX[None, None, stage_id],
                    x_full_mbar + stage_id,
                )
        elif warp_id == 8:
            stage_id = 0
            parity = 0
            idesc = _tcgen05.make_bf16_idesc(BM, BN)
            sdesc = _tcgen05.make_sdesc_128B_swizzle(0)
            for tile_k in cutlass.range(bid_k, k_tiles, split_k, unroll=1):
                cute.arch.mbarrier_wait(x_full_mbar + stage_id, parity)
                cute.arch.mbarrier_wait(w_full_mbar + stage_id, parity)
                _tcgen05.fence_after_thread_sync()
                w_tmem = w_tmem_base + stage_id * (BK // 2 * 3)
                x_desc = sdesc | (sX[None, None, stage_id].iterator.toint() >> 4)
                for k in cutlass.range_constexpr(BK // 16):
                    enable_d = (tile_k > bid_k) or (k > 0)
                    _tcgen05.mma_ts_f16(acc_main, w_tmem + k * 8, x_desc, idesc, enable_d)
                    _tcgen05.mma_ts_f16(acc_res, w_tmem + 32 + k * 8, x_desc, idesc, enable_d)
                    _tcgen05.mma_ts_f16(acc_res, w_tmem + 64 + k * 8, x_desc, idesc, True)
                    x_desc += 32 >> 4
                _tcgen05.commit(tma_empty_mbar + stage_id)
                stage_id = (stage_id + 1) % self.num_stages
                if stage_id == 0:
                    parity ^= 1
            _tcgen05.commit(mma_mbar)
        elif warp_id >= 4:
            warp_id_ = warp_id % 4
            stage_id = 0
            parity = 0
            op = cute.nvgpu.CopyUniversalOp()
            cp_atom = cute.make_copy_atom(op, Float32, num_bits_per_copy=128)
            row = warp_id_ * 32 + lane_id
            sW_view = cute.zipped_divide(sW[row, None, None], (4, 1))
            for _ in cutlass.range(bid_k, k_tiles, split_k, unroll=1):
                if warp_id_ == 0:
                    cute.arch.mbarrier_wait(tma_full_mbar + stage_id, parity)
                cute.arch.barrier(barrier_id=BAR_PREP, number_of_threads=128)
                row = warp_id_ * 32 + lane_id
                w_tmem = w_tmem_base + stage_id * (BK // 2 * 3)
                for kblock in cutlass.range_constexpr(BK // 4):
                    w0 = cute.make_rmem_tensor(2, Uint32)
                    w1 = cute.make_rmem_tensor(2, Uint32)
                    w2 = cute.make_rmem_tensor(2, Uint32)
                    w_tmp = cute.make_rmem_tensor(4, Float32)
                    cute.copy(cp_atom, sW_view[None, (kblock, stage_id)], w_tmp)
                    w0[0], w1[0], w2[0] = _decompose(w_tmp[0], w_tmp[1])
                    w0[1], w1[1], w2[1] = _decompose(w_tmp[2], w_tmp[3])
                    tcol = kblock * 2
                    _tcgen05.st(warp_id_ * 32, w_tmem + 0 + tcol, "32x32b", 2, w0)
                    _tcgen05.st(warp_id_ * 32, w_tmem + 32 + tcol, "32x32b", 2, w1)
                    _tcgen05.st(warp_id_ * 32, w_tmem + 64 + tcol, "32x32b", 2, w2)
                _tcgen05.wait_st()
                _tcgen05.fence_before_thread_sync()
                cute.arch.mbarrier_arrive(w_full_mbar + stage_id)
                stage_id = (stage_id + 1) % self.num_stages
                if stage_id == 0:
                    parity ^= 1
        else:
            cute.arch.griddepcontrol_wait()
            if warp_id == 0:
                cute.arch.mbarrier_wait(mma_mbar, 0)
            cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
            _tcgen05.fence_after_thread_sync()
            if cutlass.const_expr(self.stamps != 0):
                if tid == 0:
                    _stamp_at(st_base + Int64(48))
            # Staged epilogue (the served epi 1): main + res into the free W stage buffer as [row][expert], 16-byte stores.
            stage_base = sW.iterator.toint()
            WIDTH = 32
            for i in cutlass.range_constexpr(BN // WIDTH):
                tcol = i * WIDTH
                main_regs = cute.make_rmem_tensor(WIDTH, Float32)
                res_regs = cute.make_rmem_tensor(WIDTH, Float32)
                main_regs.store(_tcgen05.ld(warp_id * 32, tcol, "32x32b", WIDTH))
                res_regs.store(_tcgen05.ld(warp_id * 32, BN + tcol, "32x32b", WIDTH))
                _tcgen05.wait_ld()
                for j in cutlass.range(WIDTH, vectorize=True):
                    main_regs[j] += res_regs[j]
                for j in cutlass.range_constexpr(WIDTH):
                    _st_shared_f32(stage_base + Int32(((tcol + j) * BM + tid) * 4), main_regs[j])
            cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
            q = tid % 32
            parts_g = out.iterator.toint()
            for it in cutlass.range_constexpr(BN // 4):
                r = it * 4 + warp_id
                x_row_idx = bid_n * BN + r
                if x_row_idx < N:
                    _copy_s2g_v4(
                        stage_base + Int32((r * BM + 4 * q) * 4),
                        parts_g
                        + Int64(((bid_k * N + x_row_idx) * EXPERTS + bid_m * BM + 4 * q) * 4),
                    )
            cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
            if warp_id == 0:
                _tcgen05.dealloc()
        if cutlass.const_expr(self.stamps != 0):
            cute.arch.sync_threads()
            if tid == 0:
                _stamp_at(st_base + Int64(8))


class FoldB:
    """Phase 3 of the served fold, RPC rows per CTA, TPR = 256 / VEC threads per row; PDL dependent of A."""

    def __init__(self, splits: int, vec: int = 0, rpc: int = 2, stamps: int = 0) -> None:
        self.splits = int(splits)
        if vec == 0:
            vec = 4 if 4 * self.splits <= 112 else 2
        self.vec = int(vec)
        self.rpc = int(rpc)
        self.tpr = EXPERTS // self.vec
        self.threads = self.tpr * self.rpc
        assert self.threads % 32 == 0 and self.threads <= 1024 and self.rpc <= self.threads // 32
        self.plan = sum_plan(self.splits)
        self.stamps = int(stamps)

    @cute.jit
    def __call__(
        self,
        parts: cute.Tensor,
        logits: cute.Tensor,
        sel: cute.Tensor,
        wts: cute.Tensor,
        bias: cute.Tensor,
        ctr: cute.Tensor,
        scale: Float32,
        eps: Float32,
        stream,
    ):
        N = parts.shape[1]
        self.kernel_b(parts, logits, sel, wts, bias, ctr, scale, eps).launch(
            grid=(cute.ceil_div(N, self.rpc), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel_b(
        self,
        out: cute.Tensor,
        logits: cute.Tensor,
        sel: cute.Tensor,
        wts: cute.Tensor,
        bias: cute.Tensor,
        ctr: cute.Tensor,
        scale: Float32,
        eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_id = cute.arch.lane_idx()
        N = out.shape[1]
        smem = cutlass.utils.SmemAllocator()
        sLg = smem.allocate_tensor(Uint32, cute.make_layout(self.rpc * EXPERTS), byte_alignment=16)
        cute.arch.griddepcontrol_wait()
        parts_base = out.iterator.toint()
        logits_base = logits.iterator.toint()
        scale_bits = _f32_bits(scale)
        VEC = self.vec
        TPR = self.tpr
        j = tid // TPR
        e0 = (tid % TPR) * VEC
        grow_raw = bid * self.rpc + j
        grow = cutlass.min(grow_raw, N - 1)
        vals = []
        for s_ in cutlass.range_constexpr(self.splits):
            vals.append(_ld_cg_v(parts_base + Int64(((s_ * N + grow) * EXPERTS + e0) * 4), VEC))
        for v in cutlass.range_constexpr(VEC):
            lg = _mul_rn(_tree_eval(self.plan, [vv[v] for vv in vals], self.splits), scale_bits)
            _st_shared_b32(sLg.iterator + (j * EXPERTS + e0 + v), lg)
            if grow_raw < N:
                _st_global_b32(logits_base + Int64((grow * EXPERTS + e0 + v) * 4), lg)
        cute.arch.sync_threads()
        if warp_id < self.rpc:
            jj = warp_id
            growj = bid * self.rpc + jj
            if growj < N:
                bias_base = bias.iterator.toint()
                keys = []
                for k in cutlass.range_constexpr(TOP_K):
                    expert = 32 * k + lane_id
                    lgb = _ld_shared_b32(sLg.iterator + (jj * EXPERTS + expert))
                    bb = _ld_global_b32(bias_base + Int64(expert * 4))
                    keys.append(_route_key(_sigmoid(lgb), bb, Uint32(255) - Uint32(expert)))
                picks, _w = _top8_by_redux([_sort8(keys)], lane_id)
                expert_id = (Uint32(255) - _lo32(picks[0])) & Uint32(255)
                score = _sigmoid(_ld_shared_b32(sLg.iterator + (jj * EXPERTS) + expert_id))
                a1 = _add_rn(score, _shfl_xor_b32(score, 1))
                a2 = _add_rn(a1, _shfl_xor_b32(a1, 4))
                t4 = _add_rn(a2, _shfl_xor_b32(a2, 2))
                b1 = _add_rn(score, _shfl_xor_b32(score, 2))
                b2 = _add_rn(b1, _shfl_xor_b32(b1, 1))
                t1 = _add_rn(b2, _shfl_xor_b32(b2, 4))
                total = _sel(_lt_u(Uint32(N), Uint32(512)), t4, t1)
                weight = _div_rn(score, _add_rn(total, _f32_bits(eps)))
                if lane_id < TOP_K:
                    off = Int64((growj * TOP_K + lane_id) * 4)
                    _st_global_b32(sel.iterator.toint() + off, expert_id)
                    _st_global_b32(wts.iterator.toint() + off, weight)


@functools.lru_cache(maxsize=None)
def _compiled_a(splits: int, a_trigger: int, stamps: int = 0):
    N = cute.sym_int()
    X = cute.runtime.make_fake_compact_tensor(
        BFloat16, (N, HIDDEN), stride_order=(1, 0), assumed_align=16
    )
    W = cute.runtime.make_fake_compact_tensor(
        Float32, (EXPERTS, HIDDEN), stride_order=(1, 0), assumed_align=16
    )
    P = cute.runtime.make_fake_compact_tensor(
        Float32, (splits, N, EXPERTS), stride_order=(2, 1, 0), assumed_align=16
    )
    Cn = cute.runtime.make_fake_compact_tensor(
        Int32, (CTR_WORDS,), stride_order=(0,), assumed_align=16
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        FoldA(splits, a_trigger, stamps), X, W, P, Cn, stream, options="--enable-tvm-ffi"
    )


@functools.lru_cache(maxsize=None)
def _compiled_b(splits: int, vec: int, rpc: int, stamps: int = 0):
    N = cute.sym_int()
    P = cute.runtime.make_fake_compact_tensor(
        Float32, (splits, N, EXPERTS), stride_order=(2, 1, 0), assumed_align=16
    )
    L = cute.runtime.make_fake_compact_tensor(
        Float32, (N, EXPERTS), stride_order=(1, 0), assumed_align=16
    )
    S_ = cute.runtime.make_fake_compact_tensor(
        Int32, (N, TOP_K), stride_order=(1, 0), assumed_align=16
    )
    Wt = cute.runtime.make_fake_compact_tensor(
        Float32, (N, TOP_K), stride_order=(1, 0), assumed_align=16
    )
    B = cute.runtime.make_fake_compact_tensor(
        Float32, (EXPERTS,), stride_order=(0,), assumed_align=16
    )
    Cn = cute.runtime.make_fake_compact_tensor(
        Int32, (CTR_WORDS,), stride_order=(0,), assumed_align=16
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        FoldB(splits, vec, rpc, stamps),
        P,
        L,
        S_,
        Wt,
        B,
        Cn,
        Float32(1.0),
        Float32(1e-20),
        stream,
        options="--enable-tvm-ffi",
    )


_PARTS = {}


def router_fold_x(
    x: torch.Tensor,
    w: torch.Tensor,
    scale: float,
    bias: torch.Tensor,
    eps: float,
    a_trigger: int = 0,
    sms: Optional[int] = None,
    out=None,
    vec: int = 0,
    rpc: int = 2,
    stamps: int = 0,
):
    """(logits [rows, 256] FP32, selected [rows, 8] int32, weights [rows, 8] FP32): kernel A then kernel B (PDL), bitwise the
    served fold ``router_fold`` (same splits)."""
    rows = x.shape[0]
    sms = sms or torch.cuda.get_device_properties(x.device).multi_processor_count
    S = RF.splits_for(rows, sms)
    key = (x.device.index, S, rows)
    parts = _PARTS.get(key)
    if parts is None:
        parts = _PARTS[key] = torch.empty((S, rows, EXPERTS), device=x.device, dtype=torch.float32)
    if out is None:
        out = (
            torch.empty((rows, EXPERTS), device=x.device, dtype=torch.float32),
            torch.empty((rows, TOP_K), device=x.device, dtype=torch.int32),
            torch.empty((rows, TOP_K), device=x.device, dtype=torch.float32),
        )
    lg, sl, wt = out
    ctr = RF.counters(x.device)
    _compiled_a(S, int(a_trigger), int(stamps))(x, w, parts, ctr)
    _compiled_b(S, int(vec), int(rpc), int(stamps))(
        parts, lg, sl, wt, bias, ctr, Float32(scale), Float32(eps)
    )
    return lg, sl, wt
