# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-CTA cluster Lamport all-reduce finish + optional residual add + RMSNorm (CuTe DSL).

Finishes a BF16 row-parallel projection whose partials every TP rank pushed into the MNNVL
Lamport workspace (``kernels/comm/bf16_ar_push_gemm``) with one cluster of ``c`` CTAs per token
(``c = 8`` for ``M <= 16``, ``c = 4`` for ``M > 16``), one 16-byte vector (8 BF16 elements) per
Group-0 thread:

* ``has_residual=True``: reads ``residual``, computes ``h = all_reduce(pushed) + residual``,
  writes ``res_out = bf16(h)`` (defaults to ``residual`` in-place; skipped when
  ``write_residual=False``), and writes ``out = bf16(rmsnorm(h, eps) * weight)``. Passing a
  separate ``res_out`` buffer allows layer 0 to consume an immutable ``noise_embedding`` without
  cloning it.
* ``has_residual=False``: writes ``out = bf16(rmsnorm(all_reduce(pushed), eps) * weight)``.

Supports one-shot (including ``two_shot_bits=True`` for bit-exact equivalence with two-shot) and
two-shot Lamport transport, programmatic dependent launch (PDL) with ``t = 0`` pre-clear dependent
release, ``_POLL_BATCH = 16`` single-wave polling at TP16, and branch-free multi-group helper
warps overlapping dirty-stage Lamport re-arm and parallel rank-slice polling with Group 0.
"""

from __future__ import annotations

import functools
import os
from typing import Optional

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm import lamport_ar as _lam
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.norm import attn_res as _ar

#: Hidden size specialized by :class:`DsparkLamportAddRMSNormKernel`.
HIDDEN_SIZE = 7168
#: Maximum token count served by the multi-CTA cluster Lamport finish kernel.
MAX_ROWS = 192
#: Maximum concurrent peer slots polled per batch (16 eliminates 2-wave serialized polling at TP16).
_POLL_BATCH = 16
#: Opt-out environment toggle for firing ``griddepcontrol.launch_dependents`` before NVLink
#: polling on PDL calls (default enabled).
_ENV_PRE_POLL_TRIGGER = "TRTLLM_K31_DSPARK_AR_PRE_POLL_TRIGGER"
#: Opt-out environment toggle for branch-free multi-group helper-clear & parallel polling.
_ENV_MULTIGROUP = "TRTLLM_K31_DSPARK_AR_MULTIGROUP"

_SmemAllocator = getattr(getattr(cutlass, "memory", None), "SmemAllocator", utils.SmemAllocator)


def dspark_ar_pre_poll_trigger_enabled() -> bool:
    """Whether PDL DSpark Lamport finish calls release dependent grids before NVLink polling."""
    return os.environ.get(_ENV_PRE_POLL_TRIGGER, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def dspark_ar_multigroup_enabled() -> bool:
    """Whether branch-free multi-group helper-clear / parallel polling is enabled (default True)."""
    return os.environ.get(_ENV_MULTIGROUP, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def cluster_for_rows(rows: int) -> int:
    """CTAs per token: 8 for ``rows <= 16`` (up to 128 CTAs in one wave), 4 above."""
    return 8 if rows <= 16 else 4


def lamport_finish_groups(cluster: int, world: int, one_shot: bool) -> tuple[int, bool]:
    """Select ``(poll_groups, helper_clear)`` tuned per ``(cluster, world, one_shot)``."""
    if not dspark_ar_multigroup_enabled():
        return 1, False
    if one_shot and cluster == 8:
        if world == 32:
            return 4, True
        if world == 8:
            return 1, True
        return 1, False
    return 1, True


@cute.jit
def _poll_reduce_v4_batched(
    base: Int64, slot_bytes: int, world: int, chunk: int, poll_batch: int = _POLL_BATCH
):
    """Poll and sum ``world`` 16-byte BF16 slots in exact rank order, ``chunk`` ranks per partial
    sum, keeping at most ``poll_batch`` peer loads live at once."""
    acc = [Float32(0.0)] * 8
    for c0 in cutlass.range_constexpr(0, world, chunk):
        c1 = min(c0 + chunk, world)
        part = [Float32(0.0)] * 8
        for b0 in cutlass.range_constexpr(c0, c1, poll_batch):
            b1 = min(b0 + poll_batch, c1)
            n = b1 - b0
            words = cute.make_rmem_tensor((n * 4,), Int32)
            ready = Int32(0)
            while ready == 0:
                ready = Int32(1)
                for r in cutlass.range_constexpr(n):
                    w = _lam.ld_volatile_v4(base + Int64((b0 + r) * slot_bytes))
                    for e in cutlass.range_constexpr(4):
                        words[r * 4 + e] = w[e]
                    ready = ready & _lam.clean4(*w)
            for r in cutlass.range_constexpr(n):
                for q in cutlass.range_constexpr(4):
                    part[2 * q], part[2 * q + 1] = _lam.acc_bf16x2(
                        words[r * 4 + q], part[2 * q], part[2 * q + 1]
                    )
        for i in cutlass.range_constexpr(8):
            acc[i] = _lam.add_f32(acc[i], part[i])
    return acc


@cute.jit
def _finish_two_shot_v4_batched(
    uc_local: Int64,
    mc_base: Int64,
    cur: Int32,
    nbytes: Int32,
    tok: Int32,
    byte_off: Int32,
    rank: Int32,
    store: Int32,
    world: int,
    chunk: int,
    hidden: int,
    poll_batch: int = _POLL_BATCH,
):
    """Two-shot Lamport finish for one 16-byte vector of ``tok`` using batched scatter polling."""
    w0 = Int32(0)
    w1 = Int32(0)
    w2 = Int32(0)
    w3 = Int32(0)
    if tok % Int32(world) == rank:
        scatter = _lam.stage_addr(uc_local, cur, Int32(0), 2, nbytes)
        acc = _poll_reduce_v4_batched(
            scatter + Int64(tok // Int32(world)) * Int64(world * hidden * 2) + Int64(byte_off),
            hidden * 2,
            world,
            chunk,
            poll_batch,
        )
        w0 = _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[0], acc[1]))
        w1 = _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[2], acc[3]))
        w2 = _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[4], acc[5]))
        w3 = _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[6], acc[7]))
        if store != 0:
            bcast_mc = _lam.stage_addr(mc_base, cur, Int32(1), 2, nbytes)
            _lam.multimem_st_v4(
                bcast_mc + Int64(tok * hidden) * 2 + Int64(byte_off), w0, w1, w2, w3
            )
    else:
        src = _lam.stage_addr(uc_local, cur, Int32(1), 2, nbytes) + Int64(tok * hidden) * 2
        w = _lam.ld_volatile_v4(src + Int64(byte_off))
        while _lam.clean4(*w) == 0:
            w = _lam.ld_volatile_v4(src + Int64(byte_off))
        w0 = w[0]
        w1 = w[1]
        w2 = w[2]
        w3 = w[3]
    return w0, w1, w2, w3


class DsparkLamportAddRMSNormKernel:
    """Cluster-8 / Cluster-4 Lamport all-reduce finish + optional residual add + RMSNorm."""

    def __init__(
        self,
        world: int,
        chunk: int,
        one_shot: bool,
        has_residual: bool,
        cluster: int = 8,
        use_pdl: bool = True,
        early_trigger: bool = True,
        pre_poll_trigger: bool = True,
        pre_clear_trigger: bool = True,
        poll_batch: int = _POLL_BATCH,
        poll_groups: int = 1,
        helper_clear: bool = False,
        two_shot_bits: bool = False,
        write_residual: bool = True,
    ):
        if cluster not in (4, 8):
            raise ValueError(f"cluster must be 4 or 8; got {cluster}")
        if not 2 <= world <= 64:
            raise ValueError(f"world {world} not served")
        if chunk < 1:
            raise ValueError(f"chunk must be >= 1; got {chunk}")
        if poll_batch < 1:
            raise ValueError(f"poll_batch must be >= 1; got {poll_batch}")
        if poll_groups not in (1, 2, 4):
            raise ValueError(f"poll_groups={poll_groups} not in (1, 2, 4)")
        if poll_groups > 1:
            if not one_shot or cluster != 8 or world % poll_groups != 0:
                raise ValueError(
                    f"poll_groups={poll_groups} requires one_shot=True, cluster=8, and "
                    f"world % poll_groups == 0 (got world={world}, one_shot={one_shot}, cluster={cluster})"
                )
            helper_clear = True
        if two_shot_bits and not one_shot:
            raise ValueError("two_shot_bits applies to one_shot=True")
        self.world = world
        self.chunk = chunk
        self.one_shot = one_shot
        self.has_residual = has_residual
        self.write_residual = write_residual and has_residual
        self.c = cluster
        self.use_pdl = use_pdl
        self.early_trigger = early_trigger and use_pdl
        self.pre_poll_trigger = pre_poll_trigger and self.early_trigger
        self.pre_clear_trigger = pre_clear_trigger and self.pre_poll_trigger
        self.poll_batch = poll_batch
        self.poll_groups = poll_groups
        self.helper_clear = helper_clear
        self.two_shot_bits = two_shot_bits
        self.vecs = HIDDEN_SIZE // 8 // cluster  # 112 for c=8, 224 for c=4
        self.g_threads = (self.vecs + 31) // 32 * 32  # 128 for c=8, 224 for c=4
        self.warps = self.g_threads // 32  # 4 for c=8, 7 for c=4
        self.parts = cluster * self.warps  # 32 for c=8, 28 for c=4
        if poll_groups > 1:
            self.helper_threads = (poll_groups - 1) * self.g_threads
            self.threads = poll_groups * self.g_threads
            self.slots_per_group = world // poll_groups
            self.raw_smem_words = (poll_groups - 1) * self.slots_per_group * self.g_threads * 4
        elif helper_clear:
            self.helper_threads = 128
            self.threads = self.g_threads + 128
            self.slots_per_group = world
            self.raw_smem_words = 0
        else:
            self.helper_threads = 0
            self.threads = self.g_threads
            self.slots_per_group = world
            self.raw_smem_words = 0

    @cute.jit
    def __call__(
        self,
        res_in_addr: Int64,
        res_out_addr: Int64,
        w_addr: Int64,
        out_addr: Int64,
        uc_local: Int64,
        mc_base: Int64,
        flags_addr: Int64,
        lam_rank: Int32,
        m: Int32,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ):
        parts = self.parts
        if cutlass.const_expr(self.poll_groups > 1):
            raw_words = self.raw_smem_words

            @cute.struct
            class SharedStorageMG:
                outsq: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, parts], 16]
                mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 16]
                raw: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, raw_words], 16]

            self.shared_storage = SharedStorageMG
        else:

            @cute.struct
            class SharedStorage:
                outsq: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, parts], 16]
                mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 2], 16]

            self.shared_storage = SharedStorage
        self.kernel(
            res_in_addr,
            res_out_addr,
            w_addr,
            out_addr,
            uc_local,
            mc_base,
            flags_addr,
            lam_rank,
            m,
            eps,
        ).launch(
            grid=(m * self.c, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(self.c, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        res_in_addr: Int64,
        res_out_addr: Int64,
        w_addr: Int64,
        out_addr: Int64,
        uc_local: Int64,
        mc_base: Int64,
        flags_addr: Int64,
        lam_rank: Int32,
        m: Int32,
        eps: Float32,
    ):
        c, parts = self.c, self.parts
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        storage = _SmemAllocator().allocate(self.shared_storage)
        outsq_smem = storage.outsq.data_ptr().toint()
        mbar_smem = storage.mbar.data_ptr().toint()
        raw_smem = Int32(0)
        if cutlass.const_expr(self.poll_groups > 1):
            raw_smem = storage.raw.data_ptr().toint()

        token = bidx // c
        rank = bidx - token * c
        if cutlass.const_expr(not self.one_shot):
            token = _lam.two_shot_token(token, m, lam_rank, self.world)

        if tidx == 0:
            _ar._mbar_init(mbar_smem, 1)
            _ar._mbar_arrive_expect_tx(mbar_smem, parts * 4)
            _ar._fence_mbar_init()
        _ar._cluster_arrive_relaxed()
        if cutlass.const_expr(self.pre_clear_trigger):
            _ar._griddepcontrol_launch_dependents()

        if cutlass.const_expr(self.helper_clear):
            if tidx >= self.g_threads:
                h_tid = tidx - Int32(self.g_threads)
                cur_h, dirty_h, nbytes_h, dstages_h, c0_h, c1_h, c2_h, c3_h = _lam.lamport_state(
                    flags_addr
                )
                _lam.clear_dirty_stages(
                    uc_local,
                    dirty_h,
                    nbytes_h,
                    dstages_h,
                    c0_h,
                    c1_h,
                    c2_h,
                    c3_h,
                    Int32(bidx * self.helper_threads + h_tid),
                    m * (c * self.helper_threads),
                )
                if cutlass.const_expr(self.poll_groups > 1):
                    W = self.world
                    g_other = h_tid // Int32(self.g_threads)
                    ltid = h_tid - g_other * Int32(self.g_threads)
                    first_rank = (g_other + Int32(1)) * Int32(self.slots_per_group)
                    if ltid < self.vecs:
                        base_g = (
                            _lam.stage_addr(uc_local, cur_h, Int32(0), 1, nbytes_h)
                            + Int64(token * W + first_rank) * (HIDDEN_SIZE * 2)
                            + Int64(rank * self.vecs + ltid) * 16
                        )
                        _ar._store_helper_slots_v4(
                            base_g,
                            raw_smem,
                            g_other,
                            ltid,
                            self.g_threads,
                            self.slots_per_group,
                        )
                _ar._bar_arrive(2, self.threads)
            else:
                self._group0_body(
                    bidx,
                    tidx,
                    warp,
                    lane,
                    rank,
                    token,
                    outsq_smem,
                    mbar_smem,
                    raw_smem,
                    res_in_addr,
                    res_out_addr,
                    w_addr,
                    out_addr,
                    uc_local,
                    mc_base,
                    flags_addr,
                    lam_rank,
                    m,
                    eps,
                )
        else:
            self._group0_body(
                bidx,
                tidx,
                warp,
                lane,
                rank,
                token,
                outsq_smem,
                mbar_smem,
                raw_smem,
                res_in_addr,
                res_out_addr,
                w_addr,
                out_addr,
                uc_local,
                mc_base,
                flags_addr,
                lam_rank,
                m,
                eps,
            )

    @cute.jit
    def _group0_body(
        self,
        bidx: Int32,
        tidx: Int32,
        warp: Int32,
        lane: Int32,
        rank: Int32,
        token: Int32,
        outsq_smem: Int32,
        mbar_smem: Int32,
        raw_smem: Int32,
        res_in_addr: Int64,
        res_out_addr: Int64,
        w_addr: Int64,
        out_addr: Int64,
        uc_local: Int64,
        mc_base: Int64,
        flags_addr: Int64,
        lam_rank: Int32,
        m: Int32,
        eps: Float32,
    ):
        c, parts, warps = self.c, self.parts, self.warps
        valid = Int32(1)
        if cutlass.const_expr(self.vecs != self.g_threads):
            valid = Int32(tidx < self.vecs)
        col = Int64(rank * self.vecs + tidx) * 16
        row = Int64(token) * (HIDDEN_SIZE * 2)

        def load(addr, nc):
            if cutlass.const_expr(self.vecs != self.g_threads):
                return _ar._ldg_v4_if(valid, addr, nc)
            return _ar._ldg_v4(addr, nc)

        def unpack(words):
            out = []
            for w in words:
                lo, hi = _ar._unpack_bf16x2(w)
                out.append(lo)
                out.append(hi)
            return out

        out_w = load(w_addr + col, True)
        pre_words = []
        if cutlass.const_expr(self.has_residual):
            pre_words = load(res_in_addr + row + col, False)

        W = self.world
        if cutlass.const_expr(self.helper_clear):
            cur, _d, nbytes, _s = _lam.ld_volatile_v4(flags_addr)
            if cutlass.const_expr(self.pre_poll_trigger and not self.pre_clear_trigger):
                _ar._griddepcontrol_launch_dependents()
        else:
            cur, dirty, nbytes, dstages, c0, c1, c2, c3 = _lam.lamport_state(flags_addr)
            if cutlass.const_expr(self.pre_poll_trigger and not self.pre_clear_trigger):
                _ar._griddepcontrol_launch_dependents()
            _lam.clear_dirty_stages(
                uc_local,
                dirty,
                nbytes,
                dstages,
                c0,
                c1,
                c2,
                c3,
                Int32(bidx * self.g_threads + tidx),
                m * (c * self.g_threads),
            )

        arr_old = Int32(0)
        if cutlass.const_expr(self.one_shot):
            if cutlass.const_expr(self.poll_groups > 1):
                S = self.slots_per_group
                w_g0 = cute.make_rmem_tensor((S, 4), Int32)
                for s_i in cutlass.range_constexpr(S):
                    for q_i in cutlass.range_constexpr(4):
                        w_g0[s_i, q_i] = Int32(0)
                if valid != 0:
                    base_0 = (
                        _lam.stage_addr(uc_local, cur, Int32(0), 1, nbytes)
                        + Int64(token * W) * (HIDDEN_SIZE * 2)
                        + Int64(rank * self.vecs + tidx) * 16
                    )
                    polled_0 = _ar._poll_raw_fast_v4(base_0, HIDDEN_SIZE * 2, S)
                    for s_i in cutlass.range_constexpr(S):
                        for q_i in cutlass.range_constexpr(4):
                            w_g0[s_i, q_i] = polled_0[s_i, q_i]
                _ar._bar_sync(2, self.threads)
                if tidx == 0:
                    arr_old = _lam.arrive_count(flags_addr)
                a0 = _ar._zero_f32()
                a1 = _ar._zero_f32()
                a2 = _ar._zero_f32()
                a3 = _ar._zero_f32()
                a4 = _ar._zero_f32()
                a5 = _ar._zero_f32()
                a6 = _ar._zero_f32()
                a7 = _ar._zero_f32()
                if valid != 0:
                    acc_v = _ar._reduce_multigroup_v4(
                        w_g0, raw_smem, tidx, self.g_threads, W, S, self.chunk
                    )
                    a0, a1, a2, a3 = acc_v[0], acc_v[1], acc_v[2], acc_v[3]
                    a4, a5, a6, a7 = acc_v[4], acc_v[5], acc_v[6], acc_v[7]
                acc = [a0, a1, a2, a3, a4, a5, a6, a7]
            else:
                a0 = _ar._zero_f32()
                a1 = _ar._zero_f32()
                a2 = _ar._zero_f32()
                a3 = _ar._zero_f32()
                a4 = _ar._zero_f32()
                a5 = _ar._zero_f32()
                a6 = _ar._zero_f32()
                a7 = _ar._zero_f32()
                if valid != 0:
                    acc_v = _poll_reduce_v4_batched(
                        _lam.stage_addr(uc_local, cur, Int32(0), 1, nbytes)
                        + Int64(token * W) * (HIDDEN_SIZE * 2)
                        + Int64(rank * self.vecs + tidx) * 16,
                        HIDDEN_SIZE * 2,
                        W,
                        self.chunk,
                        self.poll_batch,
                    )
                    a0, a1, a2, a3 = acc_v[0], acc_v[1], acc_v[2], acc_v[3]
                    a4, a5, a6, a7 = acc_v[4], acc_v[5], acc_v[6], acc_v[7]
                acc = [a0, a1, a2, a3, a4, a5, a6, a7]
                if cutlass.const_expr(self.helper_clear):
                    _ar._bar_sync(2, self.threads)
                else:
                    _ar._bar_sync(1, self.g_threads)
                if tidx == 0:
                    arr_old = _lam.arrive_count(flags_addr)
            if cutlass.const_expr(self.two_shot_bits):
                words = [
                    _ar._selp_b32(
                        valid,
                        _lam.sanitize_bf16x2(_lam.pack_bf16x2(acc[2 * i], acc[2 * i + 1])),
                        Int32(0),
                    )
                    for i in range(4)
                ]
                addend = unpack(words)
            else:
                addend = [_ar._selp(valid, _ar._round_bf16(a), _ar._zero_f32()) for a in acc]
        else:
            w0, w1, w2, w3 = Int32(0), Int32(0), Int32(0), Int32(0)
            if valid != 0:
                w0, w1, w2, w3 = _finish_two_shot_v4_batched(
                    uc_local,
                    mc_base,
                    cur,
                    nbytes,
                    token,
                    Int32(rank * self.vecs + tidx) * 16,
                    lam_rank,
                    Int32(1),
                    W,
                    self.chunk,
                    HIDDEN_SIZE,
                    self.poll_batch,
                )
            addend = unpack([w0, w1, w2, w3])
            if cutlass.const_expr(self.helper_clear):
                _ar._bar_sync(2, self.threads)
            else:
                _ar._bar_sync(1, self.g_threads)
            if tidx == 0:
                arr_old = _lam.arrive_count(flags_addr)

        if cutlass.const_expr(self.early_trigger and not self.pre_poll_trigger):
            _ar._griddepcontrol_launch_dependents()

        if cutlass.const_expr(self.has_residual):
            pre = unpack(pre_words)
            h = [_ar._add(pre[e], addend[e]) for e in range(8)]
            upd_words = (
                [_ar._pack_bf16x2(h[2 * i], h[2 * i + 1]) for i in range(4)]
                if cutlass.const_expr(self.write_residual)
                else []
            )
        else:
            h = addend
            upd_words = []

        out_sq = _ar._zero_f32()
        for e in cutlass.range_constexpr(8):
            out_sq = _ar._fma(h[e], h[e], out_sq)
        out_sq = _ar._warp_sum(out_sq)
        _ar._cluster_wait()
        if lane < c:
            _ar._st_async_b32(outsq_smem + (rank * warps + warp) * 4, lane, mbar_smem, out_sq)
        _ar._mbar_wait_cluster(mbar_smem)
        part = _ar._zero_f32()
        if lane < parts:
            part = _ar._lds_f32(outsq_smem + lane * 4)
        out_rs = _ar._rsigma(_ar._warp_sum(part), eps)

        w_out = unpack(out_w)
        y = [_ar._mul_ftz(_ar._mul_ftz(h[e], out_rs), w_out[e]) for e in range(8)]
        y_words = [_ar._pack_bf16x2(y[2 * i], y[2 * i + 1]) for i in range(4)]

        if cutlass.const_expr(self.use_pdl):
            _ar._griddepcontrol_wait()
        if cutlass.const_expr(self.write_residual):
            _ar._stg_v4_if(valid, res_out_addr + row + col, upd_words)
        _ar._stg_v4_if(valid, out_addr + row + col, y_words)
        if tidx == 0:
            _lam.arrive_rotate(
                flags_addr, arr_old, m * c, cur, nbytes, m, W, HIDDEN_SIZE, self.one_shot, 0
            )
        if cutlass.const_expr(self.use_pdl and not self.early_trigger):
            _ar._bar_sync(3, self.g_threads)
            _ar._griddepcontrol_launch_dependents()


DsparkLamportAddRMSNormKernel.kernel.set_name_prefix(
    DsparkLamportAddRMSNormKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compiled(
    world: int,
    chunk: int,
    one_shot: bool,
    has_residual: bool,
    cluster: int,
    use_pdl: bool,
    early_trigger: bool,
    pre_poll_trigger: bool = True,
    pre_clear_trigger: bool = True,
    poll_batch: int = _POLL_BATCH,
    poll_groups: int = 1,
    helper_clear: bool = False,
    two_shot_bits: bool = False,
    write_residual: bool = True,
    dump_dir: Optional[str] = None,
):
    kernel = DsparkLamportAddRMSNormKernel(
        world,
        chunk,
        one_shot,
        has_residual,
        cluster,
        use_pdl,
        early_trigger,
        pre_poll_trigger,
        pre_clear_trigger,
        poll_batch,
        poll_groups,
        helper_clear,
        two_shot_bits,
        write_residual,
    )
    stream_fake = cuda_drv.CUstream(0)
    addr = Int64(1 << 20)
    opts = "--opt-level 2"
    if dump_dir is not None:
        opts = f"--gpu-arch sm_103a --keep-cubin --keep-ptx --dump-dir {dump_dir} --opt-level 2"
    return cute.compile(
        kernel,
        addr,
        addr,
        addr,
        addr,
        addr,
        addr,
        addr,
        Int32(0),
        Int32(1),
        Float32(1e-6),
        stream_fake,
        options=opts,
    )


def dspark_lamport_add_rmsnorm(
    ws: "_lam.LamportWorkspace",
    rows: int,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor,
    *,
    one_shot: bool,
    use_pdl: bool = True,
    early_trigger: Optional[bool] = None,
    pre_poll_trigger: Optional[bool] = None,
    pre_clear_trigger: Optional[bool] = None,
    two_shot_bits: bool = False,
    res_out: Optional[torch.Tensor] = None,
    write_residual: bool = True,
) -> torch.Tensor:
    """Finish a pushed BF16 MNNVL all-reduce on ``ws`` and apply optional residual add + RMSNorm."""
    if rows == 0:
        return out
    if rows < 0 or rows > MAX_ROWS:
        raise ValueError(f"rows must be in [0, {MAX_ROWS}]; got {rows}")
    has_residual = residual is not None
    eff_write_res = bool(write_residual) and has_residual
    eff_res_out = residual if (res_out is None and has_residual) else res_out
    cluster = cluster_for_rows(rows)
    eff_two_shot_bits = bool(two_shot_bits) and bool(one_shot)
    chunk = _lam.reduce_chunk(ws.world, not eff_two_shot_bits if one_shot else False)
    eff_early = (bool(use_pdl) and rows <= 16) if early_trigger is None else bool(early_trigger)
    eff_pre_poll = (
        (eff_early and dspark_ar_pre_poll_trigger_enabled())
        if pre_poll_trigger is None
        else (eff_early and bool(pre_poll_trigger))
    )
    eff_pre_clear = (
        eff_pre_poll if pre_clear_trigger is None else (eff_pre_poll and bool(pre_clear_trigger))
    )
    poll_groups, helper_clear = lamport_finish_groups(cluster, ws.world, bool(one_shot))
    fn = _compiled(
        ws.world,
        chunk,
        bool(one_shot),
        has_residual,
        cluster,
        bool(use_pdl),
        eff_early,
        eff_pre_poll,
        eff_pre_clear,
        _POLL_BATCH,
        poll_groups,
        helper_clear,
        eff_two_shot_bits,
        eff_write_res,
    )
    fn(
        Int64(residual.data_ptr() if has_residual else 0),
        Int64(eff_res_out.data_ptr() if (eff_write_res and eff_res_out is not None) else 0),
        Int64(weight.data_ptr()),
        Int64(out.data_ptr()),
        Int64(ws.uc_local),
        Int64(ws.mc_base),
        Int64(ws.flags.data_ptr()),
        Int32(ws.rank),
        Int32(rows),
        Float32(float(eps)),
        cuda_drv.CUstream(torch.cuda.current_stream(out.device).cuda_stream),
    )
    return out


__all__ = [
    "HIDDEN_SIZE",
    "MAX_ROWS",
    "DsparkLamportAddRMSNormKernel",
    "cluster_for_rows",
    "dspark_ar_multigroup_enabled",
    "dspark_ar_pre_poll_trigger_enabled",
    "dspark_lamport_add_rmsnorm",
    "lamport_finish_groups",
]
