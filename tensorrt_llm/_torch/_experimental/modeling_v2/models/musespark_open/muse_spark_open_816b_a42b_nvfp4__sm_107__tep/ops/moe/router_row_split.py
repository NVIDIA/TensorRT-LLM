# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""Row-split router: the TEP8 MoE router of 257..512-row decode calls as a
row-split router (RRS) + one (sel, wts) exchange round, then the multi-CTA placement (``ops/moe/place512``).

Knob ``MUSESPARK_OPEN_LOWFRONT2_RRS_MODE`` = off (default; never imported) | separate | fused. Rows 257..512, rows % 8 == 0,
TP8, router fold trigger 0. Every other call keeps the fold (``router_fold`` / ``router_fold_x``).

Per call (rows R, share q = R / 8, this rank r):
  FoldA   = Fold-X kernel A on x[r q:(r+1) q] with the FULL call's split count S (``splits_for(R, SMs)``): same partials as the fold.
  FoldBRX = Fold-X kernel B (phase 3, statement for statement) with the weight-sum tree of the FULL call (FoldBR: num_warps 1 tree
            at R >= 512), PDL dependent of A; stores the share's logits, its (sel, wts) rows into this rank's routing-memo
            tensors (local copy) and multicasts the same rows (4 x 16 B per row) into every rank's gather slot.
  separate: Round (1 CTA, PDL) polls every row's words in this rank's gather slot (Lamport data-as-flag, sentinel 0xFFFFFFFF;
            ids are 0..255, a weight is never 0xFFFFFFFF: div.rn yields the canonical NaN 0x7FFFFFFF), copies them into the
            memo tensors; the assign call (ring_buddy_assign wide-META branch) then runs Place512 (PDL) on the memo tensors.
  fused:    Fused512X (8 CTAs x 512, PDL dependent of FoldBRX) = Place512's integer program with the receive fused in: census
            pass 0 = the local share from the memo copy (visible at wait-return), pass 1 polls the peers' landed words in the
            gather slot (detection merged with the census load); each CTA copies its own slot range's peer words into the memo
            tensors. Its (local_ids, weights_bf16, stats, meta) are handed to the layer's assign call, which then launches nothing.
Exchange protocol (this module's own MNNVL multicast workspace, created collectively at the first eager RRS call like the
router push's): 3 buffers x [sel 512 x 8 | wts 512 x 8] words; call c uses buffer c % 3; the consumer of call c (Round /
Fused512X) resets buffer (c + 2) % 3 (the previous call's, fully polled in an earlier grid), so a peer's next write into a
buffer (call c + 3) is ordered after the reset through two grid boundaries (as the served push's reset -> publish). The call
counter ``ctrl[0]`` is read after the PDL wait and advanced by the consumer (Round: thread 0; Fused512X: the last CTA to read
it, ``ctrl[1]`` arrival count). Every rank makes the same RRS calls (decisions read the row count only), so parities agree.
Bits: sel / wts == the served fold's (FoldBR; RRS == fold at 264..512); placement == Place512
(per-expert row order = slot order; served order already free). Q1.
Engagement: boot / first-call lines ``LOWFRONT2_RRS`` (per mode and row count, eager / capture) and a device call counter
(written to pinned host memory every 256 calls by the consumer kernel; a daemon thread logs ``LOWFRONT2_RRS_DEV``).
"""

from __future__ import annotations

import functools
import importlib
import os
from typing import Dict, Optional

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

PKG = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
FX = importlib.import_module(PKG + ".ops.moe.router_fold_x")
_SPIN = importlib.import_module(PKG + ".ops.spin_timeout")
P5 = importlib.import_module(PKG + ".ops.moe.place512")
RF = FX.RF

MODES = ("off", "separate", "fused")
MODE = os.environ.get("MUSESPARK_OPEN_LOWFRONT2_RRS_MODE", "off").strip() or "off"
if MODE not in MODES:
    raise ValueError(f"MUSESPARK_OPEN_LOWFRONT2_RRS_MODE must be one of {MODES}, got {MODE!r}")
MIN_ROWS, MAX_ROWS = 257, 512
RANKS, TOP_K, EXPERTS = 8, 8, 256
MAXR = 512
ROWB = TOP_K * 4  # bytes of one row of sel (or wts)
ARRB = MAXR * ROWB  # one array (sel or wts) of a buffer: 16 KiB
BUFB = 2 * ARRB  # one buffer [sel | wts]: 32 KiB
NBUF = 3
WS_BYTES = NBUF * BUFB  # 96 KiB per rank
NVEC = BUFB // 16  # 16-byte vectors of a buffer (2048)
SENT_I32 = -1
HOST_EVERY = 256
ATRIG = 0  # Fold-X kernel A: dependents launch at its exit

_asm = P5._asm


# ----------------------------------------------------------------------------------------------------------------- PTX
@dsl_user_op
def st_v4(addr: Int64, a: Uint32, b: Uint32, c: Uint32, d: Uint32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [Uint32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_f32(addr: Int64, x: Float32, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(x).ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_relaxed_gpu(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.u32 $0, [$1];",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def atom_add_gpu(addr: Int64, v: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(v).ir_value(loc=loc, ip=ip)],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            loc=loc,
            ip=ip,
        )
    )


#: The unbounded polls (the spin_timeout lever off: these exact texts are emitted).
_POLL4 = (
    "{\n.reg .pred p;\nLAB_POLL4:\nld.relaxed.sys.global.v4.b32 {$0, $1, $2, $3}, [$4];\n"
    "setp.eq.u32 p, $0, 0xFFFFFFFF;\nsetp.eq.or.u32 p, $1, 0xFFFFFFFF, p;\n"
    "setp.eq.or.u32 p, $2, 0xFFFFFFFF, p;\nsetp.eq.or.u32 p, $3, 0xFFFFFFFF, p;\n@p bra LAB_POLL4;\n}"
)
_POLL1 = (
    "{\n.reg .pred p;\nLAB_POLL1:\nld.relaxed.sys.global.b32 $0, [$1];\nsetp.eq.u32 p, $0, 0xFFFFFFFF;\n"
    "@p bra LAB_POLL1;\n}"
)


def _bounded(load: str, stalled: str, label: str, timeout_ns: int) -> str:
    """The poll ``load`` / ``stalled`` (sets predicate p while any word is the sentinel) with a %globaltimer bound: the
    first poll reads no timer; a wait longer than ``timeout_ns`` traps (ops/spin_timeout.py)."""
    return (
        "{\n.reg .pred p;\n.reg .u64 t0, t1;\n"
        f"{load}{stalled}@!p bra {label}_DONE;\n"
        "mov.u64 t0, %globaltimer;\n"
        f"{label}:\n{load}{stalled}@!p bra {label}_DONE;\n"
        "mov.u64 t1, %globaltimer;\nsub.u64 t1, t1, t0;\n"
        f"setp.gt.u64 p, t1, {int(timeout_ns)};\n@p trap;\nbra {label};\n"
        f"{label}_DONE:\n}}"
    )


def _poll4_text(timeout_ns: int) -> str:
    if timeout_ns <= 0:
        return _POLL4
    return _bounded(
        "ld.relaxed.sys.global.v4.b32 {$0, $1, $2, $3}, [$4];\n",
        "setp.eq.u32 p, $0, 0xFFFFFFFF;\nsetp.eq.or.u32 p, $1, 0xFFFFFFFF, p;\n"
        "setp.eq.or.u32 p, $2, 0xFFFFFFFF, p;\nsetp.eq.or.u32 p, $3, 0xFFFFFFFF, p;\n",
        "LAB_POLL4",
        timeout_ns,
    )


def _poll1_text(timeout_ns: int) -> str:
    if timeout_ns <= 0:
        return _POLL1
    return _bounded(
        "ld.relaxed.sys.global.b32 $0, [$1];\n",
        "setp.eq.u32 p, $0, 0xFFFFFFFF;\n",
        "LAB_POLL1",
        timeout_ns,
    )


@dsl_user_op
def poll_v4(addr: Int64, *, loc=None, ip=None):
    """Spin (relaxed.sys 16-byte loads) until none of the 4 words is the sentinel; returns the 4 words."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        _poll4_text(_SPIN.SPIN_TIMEOUT_NS),
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return [Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def poll_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Spin until the word is not the sentinel; returns it as FP32 (bits unchanged)."""
    u = _asm(
        T.i32(),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        _poll1_text(_SPIN.SPIN_TIMEOUT_NS),
        "=r,l",
        loc=loc,
        ip=ip,
    )
    return Float32(_asm(T.f32(), [u], "mov.b32 $0, $1;", "=f,r", pure=True, loc=loc, ip=ip))


SENT = 0xFFFFFFFF


# ------------------------------------------------------------------------------------------------------------- FoldBRX
class FoldBRX(FX.FoldB):
    """Fold-X kernel B on the share with the full call's weight-sum tree; stores local copies + multicasts (sel, wts)."""

    def __init__(self, splits: int, vec: int = 0, rpc: int = 2, ge512: bool = False) -> None:
        super().__init__(splits, vec, rpc, 0)
        self.ge512 = bool(ge512)

    @cute.jit
    def __call__(
        self,
        parts: cute.Tensor,
        logits: cute.Tensor,
        sel: cute.Tensor,
        wts: cute.Tensor,
        bias: cute.Tensor,
        ctrl: cute.Tensor,
        scale: Float32,
        eps: Float32,
        gmc: Int64,
        row0: Int32,
        stream,
    ):
        N = parts.shape[1]
        self.kernel_x(parts, logits, sel, wts, bias, ctrl, scale, eps, gmc, row0).launch(
            grid=(cute.ceil_div(N, self.rpc), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel_x(
        self,
        out: cute.Tensor,
        logits: cute.Tensor,
        sel: cute.Tensor,
        wts: cute.Tensor,
        bias: cute.Tensor,
        ctrl: cute.Tensor,
        scale: Float32,
        eps: Float32,
        gmc: Int64,
        row0: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_id = cute.arch.lane_idx()
        N = out.shape[1]
        EXP, TK = FX.EXPERTS, FX.TOP_K
        smem = cutlass.utils.SmemAllocator()
        sLg = smem.allocate_tensor(Uint32, cute.make_layout(self.rpc * EXP), byte_alignment=16)
        cute.arch.griddepcontrol_wait()
        parts_base = out.iterator.toint()
        logits_base = logits.iterator.toint()
        scale_bits = FX._f32_bits(scale)
        VEC = self.vec
        TPR = self.tpr
        j = tid // TPR
        e0 = (tid % TPR) * VEC
        grow_raw = bid * self.rpc + j
        grow = cutlass.min(grow_raw, N - 1)
        vals = []
        for s_ in cutlass.range_constexpr(self.splits):
            vals.append(FX._ld_cg_v(parts_base + Int64(((s_ * N + grow) * EXP + e0) * 4), VEC))
        for v in cutlass.range_constexpr(VEC):
            lg = FX._mul_rn(
                FX._tree_eval(self.plan, [vv[v] for vv in vals], self.splits), scale_bits
            )
            FX._st_shared_b32(sLg.iterator + (j * EXP + e0 + v), lg)
            if grow_raw < N:
                FX._st_global_b32(logits_base + Int64((grow * EXP + e0 + v) * 4), lg)
        cute.arch.sync_threads()
        if warp_id < self.rpc:
            jj = warp_id
            growj = bid * self.rpc + jj
            if growj < N:
                bias_base = bias.iterator.toint()
                keys = []
                for k in cutlass.range_constexpr(TK):
                    expert = 32 * k + lane_id
                    lgb = FX._ld_shared_b32(sLg.iterator + (jj * EXP + expert))
                    bb = FX._ld_global_b32(bias_base + Int64(expert * 4))
                    keys.append(FX._route_key(FX._sigmoid(lgb), bb, Uint32(255) - Uint32(expert)))
                picks, _w = FX._top8_by_redux([FX._sort8(keys)], lane_id)
                expert_id = (Uint32(255) - FX._lo32(picks[0])) & Uint32(255)
                score = FX._sigmoid(FX._ld_shared_b32(sLg.iterator + (jj * EXP) + expert_id))
                if cutlass.const_expr(self.ge512):
                    b1 = FX._add_rn(score, FX._shfl_xor_b32(score, 2))
                    b2 = FX._add_rn(b1, FX._shfl_xor_b32(b1, 1))
                    total = FX._add_rn(b2, FX._shfl_xor_b32(b2, 4))
                else:
                    a1 = FX._add_rn(score, FX._shfl_xor_b32(score, 1))
                    a2 = FX._add_rn(a1, FX._shfl_xor_b32(a1, 4))
                    total = FX._add_rn(a2, FX._shfl_xor_b32(a2, 2))
                weight = FX._div_rn(score, FX._add_rn(total, FX._f32_bits(eps)))
                gr = row0 + growj
                if lane_id < TK:
                    off = Int64((gr * TK + lane_id) * 4)
                    FX._st_global_b32(sel.iterator.toint() + off, expert_id)
                    FX._st_global_b32(wts.iterator.toint() + off, weight)
                # the exchange: lanes 0 / 1 = sel words 0-3 / 4-7, lanes 2 / 3 = wts words 0-3 / 4-7 (16-byte multicast stores)
                half = (lane_id % 2) * 4
                q4 = []
                for t in cutlass.range_constexpr(4):
                    si = P5.shfl_idx(Uint32(expert_id), Int32(half + t))
                    wi = P5.shfl_idx(Uint32(weight), Int32(half + t))
                    vv = si
                    if lane_id >= 2:
                        vv = wi
                    q4.append(vv)
                if lane_id < 4:
                    c = ld_relaxed_gpu(ctrl.iterator.toint())
                    buf = Int64(c % Uint32(NBUF))
                    arr = Int64(0)
                    if lane_id >= 2:
                        arr = Int64(ARRB)
                    dst = gmc + buf * BUFB + arr + Int64(gr) * ROWB + Int64(half * 4)
                    st_v4(dst, q4[0], q4[1], q4[2], q4[3])


# ------------------------------------------------------------------------------------------------------------- Round
class Round:
    """separate mode: 1 CTA polls every row's words of this call's gather buffer into the memo tensors, resets the previous
    call's buffer, advances the call counter (PDL; releases the placement right after its wait)."""

    def __init__(self, threads: int = 512) -> None:
        self.NT = int(threads)
        assert (4 * MAXR) % self.NT == 0 and NVEC % self.NT == 0

    @cute.jit
    def __call__(
        self,
        sel: cute.Tensor,
        wts: cute.Tensor,
        ctrl: cute.Tensor,
        guc: Int64,
        rows: Int32,
        host: Int64,
        stream,
    ):
        self.kernel(sel, wts, ctrl, guc, rows, host).launch(
            grid=(1, 1, 1), block=(self.NT, 1, 1), stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        sel: cute.Tensor,
        wts: cute.Tensor,
        ctrl: cute.Tensor,
        guc: Int64,
        rows: Int32,
        host: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        NT = self.NT
        smem = cutlass.utils.SmemAllocator()
        sC = smem.allocate_tensor(Uint32, cute.make_layout(4), byte_alignment=16)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        ctrl_a = ctrl.iterator.toint()
        sb = Int32(sC.iterator.toint())
        if tid == 0:
            P5.sts_u32(sb, ld_relaxed_gpu(ctrl_a))
        cute.arch.sync_threads()
        c = P5.lds_u32(sb)
        buf = Int64(c % Uint32(NBUF))
        prv = Int64((c + Uint32(NBUF - 1)) % Uint32(NBUF))
        rb = guc + prv * BUFB
        for i in cutlass.range_constexpr(NVEC // NT):
            st_v4(
                rb + Int64(tid + i * NT) * 16,
                Uint32(SENT),
                Uint32(SENT),
                Uint32(SENT),
                Uint32(SENT),
            )
        gb = guc + buf * BUFB
        nq = rows * 2  # 16-byte vectors per array
        sel_a = sel.iterator.toint()
        wts_a = wts.iterator.toint()
        for i in cutlass.range_constexpr((4 * MAXR) // NT):
            v = tid + i * NT
            if v < nq:
                qs = poll_v4(gb + Int64(v) * 16)
                st_v4(sel_a + Int64(v) * 16, qs[0], qs[1], qs[2], qs[3])
            if (v >= nq) & (v < 2 * nq):
                qw = poll_v4(gb + Int64(ARRB) + Int64(v - nq) * 16)
                st_v4(wts_a + Int64(v - nq) * 16, qw[0], qw[1], qw[2], qw[3])
        if tid == 0:
            n = c + Uint32(1)
            P5.st_u32(ctrl_a, n)
            if n % Uint32(HOST_EVERY) == Uint32(0):
                P5.st_u32(host, n)


# ------------------------------------------------------------------------------------------------------------- Fused512X
class Fused512X(P5.Place512):
    """Place512 with the in-server receive: polls the landed gather words (see module docstring)."""

    @cute.jit
    def __call__(
        self,
        sel: cute.Tensor,
        w: cute.Tensor,
        lid: cute.Tensor,
        wb: cute.Tensor,
        stats: cute.Tensor,
        e2p: cute.Tensor,
        p2t: cute.Tensor,
        c2b: cute.Tensor,
        c2m: cute.Tensor,
        nnc: cute.Tensor,
        tnp: cute.Tensor,
        srcm: cute.Tensor,
        ctrl: cute.Tensor,
        rank: Int32,
        rows: Int32,
        sl: Int32,
        lo: Int32,
        hi: Int32,
        guc: Int64,
        host: Int64,
        stream,
    ):
        self.kernel_r(
            sel,
            w,
            lid,
            wb,
            stats,
            e2p,
            p2t,
            c2b,
            c2m,
            nnc,
            tnp,
            srcm,
            ctrl,
            rank,
            rows,
            sl,
            lo,
            hi,
            guc,
            host,
        ).launch(grid=(self.G, 1, 1), block=(self.NT, 1, 1), stream=stream, use_pdl=self.PDL)

    @cute.jit
    def _census(
        self,
        i0: Uint32,
        i1: Uint32,
        i2: Uint32,
        i3: Uint32,
        s4: Int32,
        sb: Int32,
        base: Int32,
        own_n: Int32,
        sl: Int32,
    ):
        ids = [i0, i1, i2, i3]
        hrow = sb + (self.H0 + (s4 // sl) * EXPERTS) * 4
        d0 = s4 - base
        own = Int32(0)
        if (d0 >= 0) & (d0 < own_n):
            own = Int32(1)
        wrow = sb + (self.WH0 + (d0 >> 5) * EXPERTS) * 4
        for j in cutlass.range_constexpr(4):
            g = Int32(ids[j])
            P5.red_add_shared(hrow + g * 4, Uint32(1))
            if own != 0:
                P5.sts_u32(sb + (self.OWN0 + d0 + j) * 4, Uint32(g))
                P5.red_add_shared(wrow + g * 4, Uint32(1))

    @cute.kernel
    def kernel_r(
        self,
        sel: cute.Tensor,
        w: cute.Tensor,
        lid: cute.Tensor,
        wb: cute.Tensor,
        stats: cute.Tensor,
        e2p: cute.Tensor,
        p2t: cute.Tensor,
        c2b: cute.Tensor,
        c2m: cute.Tensor,
        nnc: cute.Tensor,
        tnp: cute.Tensor,
        srcm: cute.Tensor,
        ctrl: cute.Tensor,
        rank: Int32,
        rows: Int32,
        sl: Int32,
        lo: Int32,
        hi: Int32,
        guc: Int64,
        host: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        G, NT, TILE = self.G, self.NT, self.TILE
        BLOCK, WIN, RK = P5.BLOCK, P5.WIN, P5.RANKS
        smem = cutlass.utils.SmemAllocator()
        sW = smem.allocate_tensor(Uint32, cute.make_layout(self.WORDS), byte_alignment=16)
        sb = Int32(sW.iterator.toint())
        sel_a = sel.iterator.toint()
        w_a = w.iterator.toint()
        lid_a = lid.iterator.toint()
        wb_a = wb.iterator.toint()
        e2p_a = e2p.iterator.toint()
        p2t_a = p2t.iterator.toint()
        ctrl_a = ctrl.iterator.toint()
        slots = rows * TOP_K
        # 0. zero the histograms + window counts (own shared memory: before the wait)
        for i in cutlass.range_constexpr((self.ZERO // 4 + NT - 1) // NT):
            v = tid + i * NT
            if v < self.ZERO // 4:
                P5.sts_v4_zero(sb + v * 16)
        if cutlass.const_expr(self.PDL):
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.TRIG):
                cute.arch.griddepcontrol_launch_dependents()
        CSLOT = self.BLK0 + 60
        if tid == 0:
            c0 = ld_relaxed_gpu(ctrl_a)
            P5.sts_u32(sb + CSLOT * 4, c0)
            old = atom_add_gpu(ctrl_a + Int64(4), Uint32(1))
            if old == Uint32(G - 1):
                n = c0 + Uint32(1)
                P5.st_u32(ctrl_a + Int64(4), Uint32(0))
                P5.st_u32(ctrl_a, n)
                if n % Uint32(HOST_EVERY) == Uint32(0):
                    P5.st_u32(host, n)
        cute.arch.sync_threads()
        c = P5.lds_u32(sb + CSLOT * 4)
        buf = Int64(c % Uint32(NBUF))
        prv = Int64((c + Uint32(NBUF - 1)) % Uint32(NBUF))
        # reset the previous call's buffer (fully polled by the previous grid)
        rb = guc + prv * BUFB
        gi = cta * NT + tid
        for i in cutlass.range_constexpr((NVEC + G * NT - 1) // (G * NT)):
            v = gi + i * G * NT
            if v < NVEC:
                st_v4(rb + Int64(v) * 16, Uint32(SENT), Uint32(SENT), Uint32(SENT), Uint32(SENT))
        gsel = guc + buf * BUFB
        gwts = gsel + Int64(ARRB)
        base = cta * sl
        own_n = slots - base
        if own_n > sl:
            own_n = sl
        mine = Int32(0)
        if tid < own_n:
            mine = Int32(1)
        wf = Float32(0.0)
        # 1. census: ph 0 = the local share (memo copy, visible at wait-return), ph 1 = the peers' slots (polled)
        for ph in cutlass.range_constexpr(2):
            if cutlass.const_expr(ph == 1):
                if mine != 0:
                    sw = base + tid
                    wf = poll_f32(gwts + Int64(sw) * 4)
                    if (sw < lo) | (sw >= hi):
                        st_f32(w_a + Int64(sw) * 4, wf)
            for i in cutlass.range_constexpr(self.NV):
                v = tid + i * NT
                s4 = v * 4
                if cutlass.const_expr(ph == 0):
                    if (s4 < slots) & (s4 >= lo) & (s4 < hi):
                        ids = P5.ld_v4_u32(sel_a + Int64(v) * 16)
                        self._census(ids[0], ids[1], ids[2], ids[3], s4, sb, base, own_n, sl)
                else:
                    peer = Int32(0)
                    if (s4 < slots) & ((s4 < lo) | (s4 >= hi)):
                        peer = Int32(1)
                    inr = Int32(0)
                    if (s4 < slots) & (s4 >= base) & (s4 < base + own_n):
                        inr = Int32(1)
                    if (peer != 0) | (inr != 0):
                        ids = poll_v4(gsel + Int64(v) * 16)
                        if peer != 0:
                            self._census(ids[0], ids[1], ids[2], ids[3], s4, sb, base, own_n, sl)
                            if inr != 0:
                                st_v4(sel_a + Int64(v) * 16, ids[0], ids[1], ids[2], ids[3])
        cute.arch.sync_threads()
        # 2.. Place512 phases verbatim
        e = tid % EXPERTS
        b = warp % RK
        lead = Int32(0)
        if tid < EXPERTS:
            lead = Int32(1)
        cnt = Int32(0)
        bef = Int32(0)
        for k in cutlass.range_constexpr(G):
            h = Int32(P5.lds_u32(sb + (self.H0 + k * EXPERTS + e) * 4))
            cnt = cnt + h
            if k < cta:
                bef = bef + h
        pres = Int32(0)
        if cnt > 0:
            pres = Int32(1)
        word = P5.ballot(pres)
        cost = Int32(0)
        if cutlass.const_expr(self.TILEW):
            if pres != 0:
                cost = self.CA + self.CB * ((cnt + (self.CT - 1)) // self.CT - 1)
        wl = Int32(P5.redux_add(Uint32(cost)))
        if (lead != 0) & (lane == 0):
            P5.sts_u32(sb + (self.BLK0 + b) * 4, Uint32(P5.popc(word)))
            P5.sts_u32(sb + (self.BLK0 + RK + b) * 4, Uint32(wl))
        cute.arch.sync_threads()
        x_b = Int32(0)
        wx_b = Int32(0)
        move_c = Int32(0)
        move_t = Int32(0)
        if lead == 0:
            if tid < 2 * EXPERTS:
                P5.sts_u32(sb + (self.BEF0 + e) * 4, Uint32(bef))
                run = Int32(0)
                for q in cutlass.range_constexpr(self.WMAX):
                    hv = Int32(P5.lds_u32(sb + (self.WH0 + q * EXPERTS + e) * 4))
                    P5.sts_u32(sb + (self.WH0 + q * EXPERTS + e) * 4, Uint32(run))
                    run = run + hv
        else:
            x_b, wx_b = self._ring_lp(sb + self.BLK0 * 4, b, lane)
            above = P5.popc((word >> Uint32(lane)) >> Uint32(1))
            if (pres != 0) & (above < x_b):
                move_c = Int32(1)
            if cutlass.const_expr(self.TILEW):
                after = Uint32(cost)
                for d in cutlass.range_constexpr(5):
                    vd = P5.shfl_down(after, 1 << d)
                    if lane + (1 << d) < 32:
                        after = after + vd
                aft = Int32(after)
                if (cost > 0) & (aft - cost < wx_b) & (2 * wx_b >= 2 * aft - cost):
                    move_t = Int32(1)
                out_t = Int32(P5.redux_add(Uint32(cost * move_t)))
                out_c = Int32(P5.redux_add(Uint32(cost * move_c)))
                if lane == 0:
                    P5.sts_u32(sb + (self.BLK0 + 2 * RK + b) * 4, Uint32(out_t))
                    P5.sts_u32(sb + (self.BLK0 + 3 * RK + b) * 4, Uint32(out_c))
        if cutlass.const_expr(self.TILEW):
            cute.arch.sync_threads()
        if lead != 0:
            move = move_c
            if cutlass.const_expr(self.TILEW):
                rr = lane % RK
                rp = (rr + (RK - 1)) % RK
                wlr = Int32(P5.lds_u32(sb + (self.BLK0 + RK + rr) * 4))
                mt = (
                    wlr
                    - Int32(P5.lds_u32(sb + (self.BLK0 + 2 * RK + rr) * 4))
                    + Int32(P5.lds_u32(sb + (self.BLK0 + 2 * RK + rp) * 4))
                )
                mc = (
                    wlr
                    - Int32(P5.lds_u32(sb + (self.BLK0 + 3 * RK + rr) * 4))
                    + Int32(P5.lds_u32(sb + (self.BLK0 + 3 * RK + rp) * 4))
                )
                mt = P5.redux_max(mt)
                mc = P5.redux_max(mc)
                if mt < mc:
                    move = move_t
            xs = x_b
            if cutlass.const_expr(self.TILEW):
                xs = P5.popc(P5.ballot(move))
            runner = (b + move) % RK
            local = 2 * BLOCK + e % (EXPERTS - 2 * BLOCK)
            if runner == rank:
                local = lane
                if b != rank:
                    local = lane + BLOCK
            P5.sts_u32(sb + (self.RUN0 + e) * 4, Uint32(runner))
            P5.sts_u32(sb + (self.LOC0 + e) * 4, Uint32(local))
            if lane == 0:
                P5.sts_u32(sb + (self.BLK0 + 4 * RK + b) * 4, Uint32(xs))
            if (pres != 0) & (runner == rank):
                P5.sts_u32(sb + (self.WC0 + local) * 4, Uint32(cnt))
        cute.arch.sync_threads()
        # 3. every warp: the 64 window counts -> tiles and first tiles, in registers
        wlo = Int32(P5.lds_u32(sb + (self.WC0 + lane) * 4))
        whi = Int32(P5.lds_u32(sb + (self.WC0 + 32 + lane) * 4))
        tlo = (wlo + (TILE - 1)) // TILE
        thi = (whi + (TILE - 1)) // TILE  # codespell:ignore
        ilo = Uint32(tlo)
        ihi = Uint32(thi)  # codespell:ignore
        for d in cutlass.range_constexpr(5):
            vlo = P5.shfl_up(ilo, 1 << d)
            vhi = P5.shfl_up(ihi, 1 << d)
            if lane >= (1 << d):
                ilo = ilo + vlo
                ihi = ihi + vhi
        totlo = Int32(P5.shfl_idx(ilo, Int32(31)))
        olo = Int32(ilo) - tlo
        ohi = Int32(ihi) - thi + totlo  # codespell:ignore
        ntiles = Int32(P5.shfl_idx(ihi, Int32(31))) + totlo
        # 4. own slots
        g = Int32(0)
        if mine != 0:
            g = Int32(P5.lds_u32(sb + (self.OWN0 + tid) * 4))
        key = Uint32(0x10000) + Uint32(lane)
        if mine != 0:
            key = Uint32(g)
        mm = P5.match_any(key)
        inw = P5.popc(mm & P5.lanemask_lt())
        loc_g = Int32(P5.lds_u32(sb + (self.LOC0 + g) * 4))
        run_g = Int32(P5.lds_u32(sb + (self.RUN0 + g) * 4))
        oL = Int32(P5.shfl_idx(Uint32(olo), loc_g % 32))
        oH = Int32(P5.shfl_idx(Uint32(ohi), loc_g % 32))
        first = oL
        if loc_g >= BLOCK:
            first = oH
        valid = Int32(0)
        if (mine != 0) & (loc_g < WIN):
            valid = Int32(1)
        p = Int32(-1)
        if valid != 0:
            p = (
                first * TILE
                + Int32(P5.lds_u32(sb + (self.BEF0 + g) * 4))
                + Int32(P5.lds_u32(sb + (self.WH0 + warp * EXPERTS + g) * 4))
                + inw
            )
        s = base + tid
        if mine != 0:
            P5.st_u32(lid_a + Int64(s) * 4, Uint32(loc_g))
            P5.st_bf16_of_f32(wb_a + Int64(s) * 2, wf)
            P5.st_u32(e2p_a + Int64(s) * 4, Uint32(p))
        if valid != 0:
            P5.st_u32(p2t_a + Int64(p) * 4, Uint32(s // TOP_K))
        if cutlass.const_expr(self.SRC):
            bit = Uint32(0)
            if mine != 0:
                bit = Uint32(1) << Uint32(run_g)
            bit = bit | P5.shfl_bfly(bit, 1)
            bit = bit | P5.shfl_bfly(bit, 2)
            bit = bit | P5.shfl_bfly(bit, 4)
            if (mine != 0) & (lane % 8 == 0):
                P5.st_u32(srcm.iterator.toint() + Int64(s // TOP_K) * 4, bit)
        # 5. c2b / c2m over all CTAs
        for jj in cutlass.range_constexpr((WIN * self.MAXT + G * NT - 1) // (G * NT)):
            i = gi + jj * G * NT
            ev = i // self.MAXT
            tt = i % self.MAXT
            evl = ev % 32
            cL = Int32(P5.shfl_idx(Uint32(wlo), evl))
            cH = Int32(P5.shfl_idx(Uint32(whi), evl))
            fL = Int32(P5.shfl_idx(Uint32(olo), evl))
            fH = Int32(P5.shfl_idx(Uint32(ohi), evl))
            cn = cL
            fo = fL  # codespell:ignore
            if ev >= BLOCK:
                cn = cH
                fo = fH  # codespell:ignore
            tl_ = (cn + (TILE - 1)) // TILE
            if (ev < WIN) & (tt < tl_):
                ct = fo + tt  # codespell:ignore
                lim = (ct + 1) * TILE
                if fo * TILE + cn < lim:  # codespell:ignore
                    lim = fo * TILE + cn  # codespell:ignore
                P5.st_u32(c2b.iterator.toint() + Int64(ct) * 4, Uint32(ev))
                P5.st_u32(c2m.iterator.toint() + Int64(ct) * 4, Uint32(lim))
        if cutlass.const_expr(self.SPREAD):
            for jj in cutlass.range_constexpr((WIN * TILE + G * NT - 1) // (G * NT)):
                i = gi + jj * G * NT
                ev = i // TILE
                pr = i % TILE
                evl = ev % 32
                cL = Int32(P5.shfl_idx(Uint32(wlo), evl))
                cH = Int32(P5.shfl_idx(Uint32(whi), evl))
                fL = Int32(P5.shfl_idx(Uint32(olo), evl))
                fH = Int32(P5.shfl_idx(Uint32(ohi), evl))
                cn = cL
                fo = fL  # codespell:ignore
                if ev >= BLOCK:
                    cn = cH
                    fo = fH  # codespell:ignore
                tl_ = (cn + (TILE - 1)) // TILE
                if (ev < WIN) & (tl_ > 0):
                    if (tl_ - 1) * TILE + pr >= cn:
                        prow = (fo + tl_ - 1) * TILE + pr  # codespell:ignore
                        P5.st_u32(p2t_a + Int64(prow) * 4, Uint32(prow % rows))
        # 6. CTA 0: nnc, tnp, stats
        if cta == 0:
            if tid == 0:
                P5.st_u32(nnc.iterator.toint(), Uint32(ntiles))
                P5.st_u32(tnp.iterator.toint(), Uint32(ntiles * TILE))
            if tid < RK:
                ld_ = Int32(P5.lds_u32(sb + (self.BLK0 + tid) * 4))
                xr = Int32(P5.lds_u32(sb + (self.BLK0 + 4 * RK + tid) * 4))
                xp = Int32(P5.lds_u32(sb + (self.BLK0 + 4 * RK + (tid + RK - 1) % RK) * 4))
                P5.st_u32(stats.iterator.toint() + Int64(tid) * 4, Uint32(ld_))
                P5.st_u32(stats.iterator.toint() + Int64(RK + tid) * 4, Uint32(ld_ - xr + xp))


# --------------------------------------------------------------------------------------------------------------- compile
def _fake(dt, shape, al=4):
    return cute.runtime.make_fake_compact_tensor(
        dt, shape, stride_order=tuple(range(len(shape) - 1, -1, -1)), assumed_align=al
    )


@functools.lru_cache(maxsize=None)
def _compiled_brx(splits: int, ge512: bool):
    N, M = cute.sym_int(), cute.sym_int()
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        FoldBRX(splits, 0, 2, ge512),
        _fake(Float32, (splits, N, EXPERTS), 16),
        _fake(Float32, (N, EXPERTS), 16),
        _fake(Int32, (M, TOP_K), 16),
        _fake(Float32, (M, TOP_K), 16),
        _fake(Float32, (EXPERTS,), 16),
        _fake(Int32, (8,), 16),
        Float32(1.0),
        Float32(1e-20),
        Int64(0),
        Int32(0),
        stream,
        options="--enable-tvm-ffi",
    )


def _built_with(spin_ns: int) -> None:
    """A compiled-kernel cache below keys on the wait bound its polls are traced with (ops/spin_timeout.py): the key
    must be the bound of this moment."""
    if spin_ns != _SPIN.SPIN_TIMEOUT_NS:
        raise RuntimeError(
            f"router_row_split: built for spin bound {spin_ns}, configured {_SPIN.SPIN_TIMEOUT_NS}"
        )


@functools.lru_cache(maxsize=None)
def _compiled_round(threads: int = 512, spin_ns: int = 0):
    _built_with(spin_ns)
    M = cute.sym_int()
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        Round(threads),
        _fake(Int32, (M,), 16),
        _fake(Float32, (M,), 16),
        _fake(Int32, (8,), 16),
        Int64(0),
        Int32(0),
        Int64(0),
        stream,
        options="--enable-tvm-ffi",
    )


@functools.lru_cache(maxsize=None)
def _compiled_fused(
    ctas, threads, tile, tilew, cost, cost_tile, p2t_spread, srcmask, pdl, trigger, spin_ns=0
):
    _built_with(spin_ns)
    N8, P, C, R = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()

    def t1(dt, n, al=4):
        return cute.runtime.make_fake_compact_tensor(dt, (n,), stride_order=(0,), assumed_align=al)

    args = (
        t1(Int32, N8, 16),
        t1(Float32, N8, 16),
        t1(Int32, N8),
        t1(BFloat16, N8, 2),
        t1(Int32, 16),
        t1(Int32, N8),
        t1(Int32, P),
        t1(Int32, C),
        t1(Int32, C),
        t1(Int32, 1),
        t1(Int32, 1),
        t1(Int32, R),
        t1(Int32, 8, 16),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int64(0),
        Int64(0),
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        Fused512X(
            ctas, threads, tile, tilew, cost, cost_tile, p2t_spread, srcmask, pdl, trigger, False
        ),
        *args,
        stream,
        options="--enable-tvm-ffi",
    )


# --------------------------------------------------------------------------------------------------------------- transport
def _log(msg: str) -> None:
    print(f"[musespark_open] router_row_split {msg}", flush=True)


class Transport:
    """This rank's gather workspace (uc / mc pointers), call control words and the pinned engagement counter."""

    def __init__(self, rank: int, device: torch.device, uc_ptr: int, mc_ptr: int, keepalive=None):
        self.rank, self.device = int(rank), device
        self.uc, self.mc = int(uc_ptr), int(mc_ptr)
        self._keepalive = keepalive
        self.ctrl = torch.zeros(8, dtype=torch.int32, device=device)
        from tensorrt_llm._utils import prefer_pinned

        self.host = torch.zeros(4, dtype=torch.int32, pin_memory=prefer_pinned())
        self.host_ptr = int(self.host.data_ptr())
        self.parts: Dict = {}
        self._thread = None

    @classmethod
    def from_mapping(cls, mapping, device: torch.device) -> "Transport":
        """Collective over the TP group (as ``router_push.RouterPush.from_mapping``): the multicast gather buffer, sentinel-filled."""
        from tensorrt_llm._torch.distributed.ops import (
            _get_mnnvl_workspace_comm,
            _make_mnnvl_mcast_buffer,
        )

        rank = mapping.tp_rank
        comm = _get_mnnvl_workspace_comm(mapping)
        handle = _make_mnnvl_mcast_buffer(comm, WS_BYTES, mapping, mapping.is_multi_node())
        words = WS_BYTES // 4
        uc = handle.get_uc_buffer(rank, (words,), torch.int32, 0)
        mc = handle.get_mc_buffer((words,), torch.int32, 0)
        uc.fill_(SENT_I32)
        t = cls(rank, device, uc.data_ptr(), mc.data_ptr(), keepalive=(handle, uc, mc))
        t.local_words = uc
        torch.cuda.synchronize(device)
        comm.Barrier()
        return t

    @classmethod
    def loopback(
        cls, device: torch.device, rank: int = 0, words: Optional[torch.Tensor] = None
    ) -> "Transport":
        """1-GPU emulation (tests): uc == mc == one plain buffer (every emulated rank's multicast lands in it)."""
        if words is None:
            words = torch.full((WS_BYTES // 4,), SENT_I32, dtype=torch.int32, device=device)
        t = cls(rank, device, words.data_ptr(), words.data_ptr(), keepalive=(words,))
        t.local_words = words
        return t


_TRANSPORT: Dict[int, Transport] = {}
_PENDING: Dict[int, tuple] = {}  # sel.data_ptr() -> (sel, params, tables), insertion-ordered
_COUNTS: Dict[str, int] = {}
_REPORTED = set()
_SMS: Dict[int, int] = {}


def _count(key: str) -> None:
    _COUNTS[key] = _COUNTS.get(key, 0) + 1


def _report(key, msg: str) -> None:
    if key not in _REPORTED:
        _REPORTED.add(key)
        _log(msg)


def transport_for(mapping, device: torch.device) -> Optional[Transport]:
    t = _TRANSPORT.get(device.index)
    if t is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        t = Transport.from_mapping(mapping, device)
        _TRANSPORT[device.index] = t
        _log(
            f"ARMED rank {t.rank} mode {MODE}: {MIN_ROWS}..{MAX_ROWS}-row calls (rows % 8 == 0) route rows "
            f"[r q, (r+1) q) and exchange (sel, wts) through a {WS_BYTES // 1024} KiB multicast gather "
            f"({NBUF} buffers); placement {'Fused512X in the round' if MODE == 'fused' else 'Round -> Place512'}"
        )
    return t


# --------------------------------------------------------------------------------------------------------------- assign
_BR = None
_RB = None


def _br():
    global _BR
    if _BR is None:
        _BR = importlib.import_module(PKG + ".ops.moe.ring_buddy_assign")
    return _BR


def assign_params(rows: int, meta_tile: int, cost_tile: Optional[int]):
    """(tile, tilew, cost, cost_tile, p2t_spread, srcmask, pdl, trigger) of the served wide-META call, from the live
    ``ring_buddy_assign`` settings (as its ``__call__`` computes them for balance=True, half=False, ranks=8, bf16=False)."""
    BR = _br()
    rule = BR.tile_rule(rows, meta_tile, True, False, RANKS, False)
    tilew = rule is not None
    ca, cb, tile = rule if tilew else (*BR._TILE_COST, meta_tile)
    ctile = int(cost_tile) if cost_tile else int(tile)
    pdl = bool(BR._RB_PDL)
    return (
        int(tile),
        tilew,
        (int(ca), int(cb)),
        ctile,
        bool(BR._P2T_SPREAD),
        bool(BR._SRCMASK),
        pdl,
        bool(pdl and BR._RB_TRIGGER),
    )


def router_params(rows: int):
    """The assign call's table tiles for a rows-row TEP8 call, as ``ring_buddy._patch_routing.apply`` passes them."""
    global _RB
    if _RB is None:
        _RB = importlib.import_module(PKG + ".kernels.replicated_experts.ring_buddy")
    return assign_params(rows, _RB._prerouted_tile(rows), None)


def _alloc_tables(sel: torch.Tensor, tile: int, srcmask: bool):
    rows, dev = sel.shape[0], sel.device
    sizes = P5.meta_sizes(rows, P5.WIN, tile)
    meta = {k: torch.empty(n, dtype=torch.int32, device=dev) for k, n in sizes.items()}
    meta["e2p"] = meta["e2p"].view(rows, TOP_K)
    meta["rows"], meta["tile"] = rows, tile
    if srcmask:
        meta["srcmask"] = torch.empty(rows, dtype=torch.int32, device=dev)
    return (
        torch.empty_like(sel),
        torch.empty(sel.shape, dtype=torch.bfloat16, device=dev),
        torch.empty(2 * RANKS, dtype=torch.int32, device=dev),
        meta,
    )


_DUMMY: Dict[int, torch.Tensor] = {}


def _fused_launch(t: Transport, r: int, sel, wts, rows, params, ctas: int = 8, threads: int = 512):
    tile, tilew, cost, ctile, spread, src, pdl, trig = params
    out = _alloc_tables(sel, tile, src)
    lid, wb, stats, meta = out
    g, nt, sl = P5.geometry(rows, ctas, threads)
    dev = sel.device
    d = _DUMMY.get(dev.index)
    if d is None:
        d = _DUMMY[dev.index] = torch.zeros(1, dtype=torch.int32, device=dev)
    sm = meta["srcmask"] if src else d
    q = rows // RANKS
    lo = int(r) * q * TOP_K
    fn = _compiled_fused(
        g, nt, tile, tilew, cost, ctile, spread, src, True, trig, _SPIN.SPIN_TIMEOUT_NS
    )
    fn(
        sel.view(-1),
        wts.view(-1),
        lid.view(-1),
        wb.view(-1),
        stats,
        meta["e2p"].view(-1),
        meta["p2t"],
        meta["c2b"],
        meta["c2m"],
        meta["nnc"],
        meta["tnp"],
        sm,
        t.ctrl,
        Int32(int(r)),
        Int32(rows),
        Int32(sl),
        Int32(lo),
        Int32(lo + q * TOP_K),
        Int64(t.uc),
        Int64(t.host_ptr),
    )
    return out


def _armed_lines(BR, rank: int, rows: int, tile: int) -> None:
    """The served program's once-per-process lines (the in-server guards count them on every rank)."""
    try:
        from tensorrt_llm.logger import logger as _logger

        if BR._P2T_SPREAD and not BR._P2T_SPREAD_ARMED[0]:
            BR._P2T_SPREAD_ARMED[0] = True
            _logger.info(
                f"[musespark_open] {BR.P2T_SPREAD_ARMED_LINE} rank {rank}: the table writer fills "
                f"the padded p2t rows (first call {rows} rows, tile {tile})"
            )
        if not BR._WIDE_META_ARMED[0]:
            BR._WIDE_META_ARMED[0] = True
            _logger.info(
                f"[musespark_open] {BR.WIDE_META_ARMED_LINE} rank {rank}: the per-expert placement "
                f"program writes the tables (first call {rows} rows, tile {tile}; row-split router {MODE})"
            )
    except Exception:  # noqa: BLE001 - logging only
        pass


def _hooked_call(
    self,
    selected,
    weights,
    rank,
    balance=True,
    static_from=None,
    ranks=RANKS,
    half=False,
    meta_tile=None,
    bf16=False,
    ids_only=False,
):
    BR = _br()
    rows = int(selected.shape[0])
    block = BR.block_of(ranks)
    if (
        MODE != "off"
        and meta_tile is not None
        and ranks == RANKS
        and balance
        and not half
        and not bf16
        and not ids_only
        and (static_from is None or static_from == block)
        and MIN_ROWS <= rows <= MAX_ROWS
        and rows % RANKS == 0
        and BR._WIDE_META_MIN_ROWS
        and rows >= BR._WIDE_META_MIN_ROWS
        and not BR._CUDA_TABLES
        and selected.dtype == torch.int32
        and weights.dtype == torch.float32
        and selected.is_contiguous()
        and weights.is_contiguous()
        and selected.shape[1] == TOP_K
        and selected.data_ptr() % 16 == 0
    ):
        params = assign_params(rows, meta_tile, None)
        capturing = torch.cuda.is_current_stream_capturing()
        pend = _PENDING.pop(selected.data_ptr(), None)
        if MODE == "fused" and pend is not None and pend[0] is selected and pend[1] == params:
            out = pend[2]
            _count("assign_fused")
            _report(
                ("af", rows, capturing),
                f"assign rank {rank} rows {rows}: tables from the fused round "
                f"({'capture' if capturing else 'eager'}) params {params}",
            )
        else:
            if MODE == "fused":
                _count("assign_fused_miss")
                _report(
                    ("am", rows),
                    f"WARNING assign rank {rank} rows {rows}: no fused tables for this call "
                    f"(pending {'none' if pend is None else 'mismatch'}); Place512 runs",
                )
            else:
                _count("assign_place512")
                _report(
                    ("ap", rows, capturing),
                    f"assign rank {rank} rows {rows}: Place512 "
                    f"({'capture' if capturing else 'eager'}) params {params}",
                )
            tile, tilew, cost, ctile, spread, src, pdl, trig = params
            out = P5.place512(
                selected,
                weights,
                rank,
                tile,
                tilew=tilew,
                cost=cost,
                cost_tile=ctile,
                p2t_spread=spread,
                srcmask=src,
                pdl=pdl,
                trigger=trig,
            )
        _armed_lines(BR, rank, rows, params[0])
        lid, wb, stats, meta = out
        if "srcmask" in meta:
            from . import finalize_allreduce_transport as _fin

            _fin.register_srcmask(meta["e2p"], meta["srcmask"])
        return lid, wb, stats, meta
    return _ORIG_CALL(
        self, selected, weights, rank, balance, static_from, ranks, half, meta_tile, bf16, ids_only
    )


_ORIG_CALL = None


def install_assign_hook() -> None:
    global _ORIG_CALL
    BR = _br()
    if _ORIG_CALL is None:
        _ORIG_CALL = BR.RingBuddyAssign.__call__
        BR.RingBuddyAssign.__call__ = _hooked_call
        _log(
            f"assign hook installed (mode {MODE}): wide-META calls of {MIN_ROWS}..{MAX_ROWS} rows (rows % 8 == 0)"
        )


# --------------------------------------------------------------------------------------------------------------- router
def eligible(mapping, x: torch.Tensor, w: torch.Tensor) -> bool:
    rows = int(x.shape[0]) if x.dim() == 2 else 0
    return (
        MODE != "off"
        and getattr(mapping, "tp_size", None) == RANKS
        and MIN_ROWS <= rows <= MAX_ROWS
        and rows % RANKS == 0
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.shape[1] == FX.HIDDEN
        and w.dtype == torch.float32
        and w.is_contiguous()
        and tuple(w.shape) == (EXPERTS, FX.HIDDEN)
        and not torch.compiler.is_compiling()
    )


def produce(
    t: Transport,
    r: int,
    x: torch.Tensor,
    w: torch.Tensor,
    scale: float,
    bias: torch.Tensor,
    eps: float,
):
    """FoldA on rank r's share + FoldBRX (local copies + multicast). -> (logits, sel, wts) (memo tensors, filled by consume)."""
    dev = x.device
    rows = int(x.shape[0])
    q = rows // RANKS
    sms = _SMS.get(dev.index)
    if sms is None:
        sms = _SMS[dev.index] = torch.cuda.get_device_properties(dev).multi_processor_count
    S = RF.splits_for(rows, sms)
    key = (S, q)
    parts = t.parts.get(key)
    if parts is None:
        parts = t.parts[key] = torch.empty((S, q, EXPERTS), device=dev, dtype=torch.float32)
    lg = torch.empty((rows, EXPERTS), device=dev, dtype=torch.float32)
    sel = torch.empty((rows, TOP_K), device=dev, dtype=torch.int32)
    wts = torch.empty((rows, TOP_K), device=dev, dtype=torch.float32)
    FX._compiled_a(S, ATRIG, 0)(x[r * q : (r + 1) * q], w, parts, RF.counters(dev))
    _compiled_brx(S, rows >= 512)(
        parts,
        lg[r * q : (r + 1) * q],
        sel,
        wts,
        bias,
        t.ctrl,
        Float32(scale),
        Float32(eps),
        Int64(t.mc),
        Int32(r * q),
    )
    return lg, sel, wts, S


def consume(t: Transport, r: int, sel: torch.Tensor, wts: torch.Tensor):
    """separate: Round (memo tensors complete at its end); fused: Fused512X (tables pending for the layer's assign call)."""
    rows = int(sel.shape[0])
    if MODE == "fused":
        params = router_params(rows)
        out = _fused_launch(t, r, sel, wts, rows, params)
        _PENDING[sel.data_ptr()] = (sel, params, out)
        while len(_PENDING) > 8:
            _PENDING.pop(next(iter(_PENDING)))
        _count("route_fused")
    else:
        _compiled_round(512, _SPIN.SPIN_TIMEOUT_NS)(
            sel.view(-1), wts.view(-1), t.ctrl, Int64(t.uc), Int32(rows), Int64(t.host_ptr)
        )
        _count("route_separate")


def route(
    mapping,
    x: torch.Tensor,
    w: torch.Tensor,
    scale: float,
    bias: torch.Tensor,
    eps: float,
    rank: Optional[int] = None,
    transport: Optional[Transport] = None,
):
    """(logits [rows, 256] (only this rank's share rows written; consumers read the routing memo), selected [rows, 8] int32,
    weights [rows, 8] FP32 == the served fold's), or None (the caller runs the served path). ``rank`` / ``transport``: tests."""
    if not eligible(mapping, x, w):
        return None
    dev = x.device
    t = transport or transport_for(mapping, dev)
    capturing = torch.cuda.is_current_stream_capturing()
    rows = int(x.shape[0])
    if t is None:
        _report(
            ("nt", rows),
            f"WARNING {rows}-row call captured before the transport exists: served path kept",
        )
        _count("route_no_transport")
        return None
    install_assign_hook()
    r = t.rank if rank is None else int(rank)
    lg, sel, wts, S = produce(t, r, x, w, scale, bias, eps)
    consume(t, r, sel, wts)
    _report(
        ("r", rows, capturing),
        f"route rank {r} mode {MODE} rows {rows} share {rows // RANKS} S {S} "
        f"({'capture' if capturing else 'eager'})",
    )
    return lg, sel, wts
