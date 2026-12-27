# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel and local attention residual joins on SM103.

The tensor-parallel cluster kernel uses three regions: publish in the current region, clear the one two
steps ahead, and wait for every peer before advancing. One-shot transport broadcasts each
partial; two-shot transport assigns each column tile to an owner that broadcasts its sum.
The early-shared MoE join's one-shot routed slots are cleared by their reader on consumption.
The TP8 whole-row kernel uses two regions and clears each slot on consumption.
All ranks must run the tensor-parallel joins in the same order on the device.
The local attention join does not synchronize ranks.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.kernels.blackwell import mnnvl_allreduce_norm as _m
from tensorrt_llm._torch.kernels.blackwell import mnnvl_slot_allreduce_norm as _s
from tensorrt_llm._torch.kernels.blackwell.utils import (
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)

from .routed_experts import _rcp_approx, mxfp8_scale
from .sliding_attention_ptx import mbar_wait_cluster

HIDDEN = 8192
CTAS = 8
VEC = 8
ROW_THREADS = HIDDEN // VEC
ROW_GRID = 152
THREADS = ROW_THREADS // CTAS
WARPS = THREADS // 32
TOPK = 8
STATE_STRIDE = 128
NEG0 = -2147483648
KIND_ATTN = 0
KIND_MOE = 1
# `combine_routes`' program (`_COMBINE_WARPS`): thread t holds elements 8t.. and 4096 + 8t...
_FOLD_WARPS = 16
_FOLD_THREADS = 32 * _FOLD_WARPS
# Bytes of one L2 hint of the next grids' weights (16 KiB).
_PREFETCH_CHUNK = 16 * 1024

_add, _mul, _fma, _div_rn, _rsqrt = _m._add, _m._mul, _m._fma, _m._div_rn, _m._rsqrt
_lo, _hi, _pack_bf16, _sanitize, _e4m3x2 = _m._lo, _m._hi, _m._pack_bf16, _m._sanitize, _m._e4m3x2
_ld_v4, _ld_volatile_v4, _st_v4, _st_v2 = _m._ld_v4, _m._ld_volatile_v4, _m._st_v4, _m._st_v2
_ld_s32, _ld_s64, _st_s32 = _m._ld_s32, _m._ld_s64, _m._st_s32
_shfl_bfly, _smem_addr = _m._shfl_bfly, _m._smem_addr
_st_shared_f32, _ld_shared_f32, _cluster_sync = (
    _m._st_shared_f32,
    _m._ld_shared_f32,
    _m._cluster_sync,
)
_ld_cg_s32, _mbar_init, _mbar_expect_tx = _s._ld_cg_s32, _s._mbar_init, _s._mbar_expect_tx
_st_async_f32, _tree_sum_smem = _s._st_async_f32, _s._tree_sum_smem


def _asm(res, operands, text, constraints, side=True, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def as_f32(w: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Int32(w).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def as_i32(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fmax(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fabs(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "abs.f32 $0, $1;",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_u8(addr: Int64, value: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, $1;\n\tst.global.u8 [$0], h;\n\t}",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_cg_v4(addr: Int64, *, loc=None, ip=None) -> tuple[Int32, Int32, Int32, Int32]:
    """Four 32-bit words through L2 only (inputs of earlier grids read before the PDL wait)."""
    words = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), words, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def shfl_idx(x: Float32, src: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip), Int32(src).ir_value(loc=loc, ip=ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
            "=f,f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def globaltimer(*, loc=None, ip=None) -> Int64:
    return Int64(_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", loc=loc, ip=ip))


@dsl_user_op
def trap(*, loc=None, ip=None) -> None:
    _asm(None, [], "membar.sys;\n\ttrap;", "", loc=loc, ip=ip)


def ld8f(addr: Int64) -> list[Float32]:
    """Eight FP32 at a 16-byte aligned address."""
    a = _ld_v4(addr)
    b = _ld_v4(addr + Int64(16))
    return [as_f32(w) for w in a] + [as_f32(w) for w in b]


def ld8f_cg(addr: Int64) -> list[Float32]:
    """Eight FP32 through L2 only (an earlier grid's output read before the PDL wait)."""
    a = ld_cg_v4(addr)
    b = ld_cg_v4(addr + Int64(16))
    return [as_f32(w) for w in a] + [as_f32(w) for w in b]


def st8f(addr: Int64, v: list[Float32]) -> None:
    _st_v4(addr, as_i32(v[0]), as_i32(v[1]), as_i32(v[2]), as_i32(v[3]))
    _st_v4(addr + Int64(16), as_i32(v[4]), as_i32(v[5]), as_i32(v[6]), as_i32(v[7]))


def unpack8(words: list[Int32]) -> list[Float32]:
    out = []
    for w in words:
        out.append(_lo(w))
        out.append(_hi(w))
    return out


def pack8(v: list[Float32]) -> list[Int32]:
    return [_pack_bf16(v[2 * i], v[2 * i + 1]) for i in range(4)]


def sumsq(v: list[Float32]) -> Float32:
    """Sum of squares of this thread's elements in element order (FMA chain from +0.0)."""
    acc = Float32(0.0)
    for e in range(len(v)):
        acc = _fma(v[e], v[e], acc)
    return acc


def absmax(v: list[Float32]) -> Float32:
    m = fabs(v[0])
    for e in range(1, len(v)):
        m = fmax(m, fabs(v[e]))
    return m


def warp_sum(v: Float32) -> Float32:
    for k in range(5):
        v = _add(v, _shfl_bfly(v, Int32(16 >> k)))
    return v


@cute.jit
def _store_expert_input(
    yw: list[Int32], xq: Int64, xsf: Int64, rowe: Int64, tok: Int32, vi: Int32, tidx: Int32
) -> None:
    # Four adjacent threads quantize a block of 32 BF16 values.
    yb = unpack8(yw)
    amax = absmax(yb)
    amax = fmax(amax, _shfl_bfly(amax, Int32(1)))
    amax = fmax(amax, _shfl_bfly(amax, Int32(2)))
    code, inv = mxfp8_scale(amax, _rcp_approx(Float32(448.0)))
    # The saturating conversion preserves NaNs without changing the other lanes.
    q = [_mul(yb[e], inv) for e in range(VEC)]
    q01 = _e4m3x2(q[0], q[1])
    q23 = _e4m3x2(q[2], q[3])
    q45 = _e4m3x2(q[4], q[5])
    q67 = _e4m3x2(q[6], q[7])
    _st_v2(xq + rowe, q01 | (q23 << Int32(16)), q45 | (q67 << Int32(16)))
    if tidx % Int32(4) == Int32(0):
        st_u8(xsf + Int64(tok) * Int64(HIDDEN // 32) + Int64(vi // Int32(4)), code)


class ErgoCollectiveResidualKernel:
    """Exchange rank partials and join the FP32 residual, one cluster or one CTA per token."""

    def __init__(
        self,
        kind: int,
        two_shot: bool,
        fold: bool,
        quant: bool,
        eps: float,
        region_bytes: int,
        scatter_bytes: int,
        local_offset: int,
        local_experts: int,
        ranks: int,
        enable_pdl: bool = False,
        whole_rows: bool = False,
        short_pdl: bool = False,
        early_shared: bool = False,
        preload: bool = False,
        oneshot_offset: int = 0,
        owner_reduce: bool = False,
        prefetch: bool = False,
    ) -> None:
        assert ranks in (CTAS, 2 * CTAS)
        assert not whole_rows or (ranks == 8 and enable_pdl and two_shot)
        assert not (whole_rows and fold) or kind == KIND_MOE
        assert not owner_reduce or whole_rows
        # Owner CTAs reduce their own tokens' rows when the grid has no room for reducing CTAs.
        self.owner_reduce = owner_reduce
        # Whole-row joins: the CTAs with neither a token nor a message row hint the next grids'
        # weights into L2 once the previous grid has completed.
        self.prefetch = prefetch and whole_rows
        # TP8 MoE joins can send the shared partial before the routed rows; whole-row joins always do.
        self.early = (
            kind == KIND_MOE and two_shot and ranks == CTAS and (early_shared or whole_rows)
        )
        # Short early joins at `oneshot_offset` multicast the routed partial to every rank.
        self.oneshot_offset = oneshot_offset if self.early and not whole_rows else 0
        # Folds can read routing ids, weights and expert norms before the PDL wait; whole rows do.
        self.preload = fold and (preload or whole_rows)
        self.whole_rows = whole_rows
        self.warps = ROW_THREADS // 32 if whole_rows else WARPS
        self.ranks = ranks
        self.kind = kind
        self.nr = 1 if kind == KIND_ATTN else 2
        self.nph = 2 if kind == KIND_ATTN else 3
        self.two_shot = two_shot
        self.fold = fold
        self.quant = quant
        self.eps = eps
        self.region_bytes = region_bytes
        self.scatter_bytes = scatter_bytes
        self.local_offset = local_offset
        self.local_experts = local_experts
        self.use_pdl = enable_pdl and (whole_rows or (ranks == 16 and two_shot) or short_pdl)
        self.sink_words = THREADS if self.use_pdl else 0

    def smem_bytes(self) -> int:
        if self.whole_rows:
            fold = 4 * (ROW_THREADS + _FOLD_WARPS + 16 + 2 * TOPK) + 64 if self.fold else 0
            totals = 4 * self.nph * CTAS + 16
            return 4 * (self.nph * self.warps + ROW_THREADS) + 64 + fold + totals

        def up16(n: int) -> int:
            return (n + 15) // 16 * 16

        need = up16(4 * self.nph * WARPS) + up16(4 * self.nph * CTAS) + 32 + 8 * (self.nph + 1)
        need += 4 * self.sink_words
        if self.fold:
            need += up16(4 * TOPK * WARPS) + up16(4 * TOPK * CTAS)
        return max(1024, up16(need) + 64)

    @cute.jit
    def __call__(
        self,
        x: Int64,
        s: Int64,
        res: Int64,
        postw: Int64,
        bcw: Int64,
        rcw: Int64,
        nextw: Int64,
        sharedw: Int64,
        hout: Int64,
        xout: Int64,
        xq: Int64,
        xsf: Int64,
        rows: Int64,
        e2p: Int64,
        ids: Int64,
        topw: Int64,
        enorm: Int64,
        own: Int64,
        mcast: Int64,
        ctl: Int64,
        peers: Int64,
        pf0: Int64,
        pb0: Int64,
        pf1: Int64,
        pb1: Int64,
        pf2: Int64,
        pb2: Int64,
        timeout_ns: Int64,
        rank: Int32,
        num_rows: Int32,
        rows_stride: Int32,
        grid: Int32,
        stream: cuda.CUstream,
    ) -> None:
        if const_expr(self.whole_rows):
            self.row_kernel(
                x,
                s,
                res,
                postw,
                bcw,
                rcw,
                nextw,
                sharedw,
                hout,
                xout,
                xq,
                xsf,
                own,
                mcast,
                ctl,
                peers,
                timeout_ns,
                rank,
                num_rows,
                rows,
                e2p,
                ids,
                topw,
                enorm,
                rows_stride,
                grid,
                pf0,
                pb0,
                pf1,
                pb1,
                pf2,
                pb2,
            ).launch(
                grid=(ROW_GRID, 1, 1),
                block=(ROW_THREADS, 1, 1),
                smem=self.smem_bytes(),
                stream=stream,
                use_pdl=self.use_pdl,
                min_blocks_per_mp=1,
            )
        else:
            self.kernel(
                x,
                s,
                res,
                postw,
                bcw,
                rcw,
                nextw,
                sharedw,
                hout,
                xout,
                xq,
                xsf,
                rows,
                e2p,
                ids,
                topw,
                enorm,
                own,
                mcast,
                ctl,
                peers,
                timeout_ns,
                rank,
                num_rows,
                rows_stride,
            ).launch(
                grid=(grid, 1, 1),
                block=(THREADS, 1, 1),
                cluster=(CTAS, 1, 1),
                smem=self.smem_bytes(),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.jit
    def _release_inputs(self, fl, tidx, msg, res) -> None:
        """Consume each input before a dependent grid can reuse its storage."""
        sink = [res[i] ^ res[i + 4] ^ msg[i] for i in range(4)]
        if const_expr(self.kind == KIND_MOE):
            sink = [sink[i] ^ msg[4 + i] for i in range(4)]
        addr = _smem_addr(fl.iterator) + Int32(32) + Int32(4) * tidx
        _m._sink4(addr, sink[0], sink[1], sink[2], sink[3])
        cute.arch.sync_threads()
        griddepcontrol_launch_dependents()

    @cute.jit
    def creduce(
        self,
        v: Float32,
        red_addr: Int32,
        csum_addr: Int32,
        mbar_addr: Int32,
        part: Int32,
        tidx: Int32,
    ) -> Float32:
        """The cluster sum of one value per thread: warp butterfly, CTA butterfly over the warps (every thread),
        then the CTA sums in CTA order (st.async into every CTA's slot ``part``)."""
        lane = tidx % Int32(32)
        warp = tidx // Int32(32)
        v = warp_sum(v)
        if lane == Int32(0):
            _st_shared_f32(red_addr + Int32(4) * warp, v)
        cute.arch.sync_threads()
        if const_expr(self.whole_rows):
            # Each group of four warps has the same tree as one CTA of the cluster join. Lane p
            # of warp 0 builds group p's tree and lane 0 adds the trees in group order.
            if warp == Int32(0):
                tree = Float32(0.0)
                if lane < Int32(CTAS):
                    tree = _tree_sum_smem(red_addr + Int32(4 * WARPS) * lane, WARPS)
                total = Float32(0.0)
                for p in cutlass.range_constexpr(CTAS):
                    total = _add(total, shfl_idx(tree, p))
                if lane == Int32(0):
                    _st_shared_f32(csum_addr, total)
            cute.arch.sync_threads()
            out = _ld_shared_f32(csum_addr)
        else:
            total = _tree_sum_smem(red_addr, WARPS)
            if tidx < Int32(CTAS):
                _st_async_f32(csum_addr + Int32(4) * part, mbar_addr, tidx, total)
            mbar_wait_cluster(mbar_addr, Int32(0))
            out = Float32(0.0)
            for p in cutlass.range_constexpr(CTAS):
                out = _add(out, _ld_shared_f32(csum_addr + Int32(4 * p)))
        return out

    @cute.jit
    def poll(
        self,
        base: Int64,
        stride: Int64,
        count: cutlass.Constexpr,
        got: cute.Tensor,
        timeout_ns: Int64,
    ) -> None:
        """Spin until none of the ``count`` vectors at ``base + j * stride`` holds the sentinel word; their words
        land in ``got[4 j ..]``."""
        neg0 = Int32(NEG0)
        t0 = globaltimer()
        pending = Int32(1)
        while pending != Int32(0):
            pending = Int32(0)
            for j in cutlass.range_constexpr(count):
                a, b, c, d = _ld_volatile_v4(base + Int64(j) * stride)
                got[4 * j + 0] = a
                got[4 * j + 1] = b
                got[4 * j + 2] = c
                got[4 * j + 3] = d
                if a == neg0:
                    pending = Int32(1)
                if b == neg0:
                    pending = Int32(1)
                if c == neg0:
                    pending = Int32(1)
                if d == neg0:
                    pending = Int32(1)
            if pending != Int32(0):
                if globaltimer() - t0 > timeout_ns:
                    trap()
        if const_expr(self.whole_rows):
            # These slots have a single reader, which also clears them before reuse.
            for j in cutlass.range_constexpr(count):
                _st_v4(base + Int64(j) * stride, neg0, neg0, neg0, neg0)

    @cute.jit
    def poll_others(
        self,
        base: Int64,
        stride: Int64,
        count: cutlass.Constexpr,
        skip: Int32,
        got: cute.Tensor,
        timeout_ns: Int64,
    ) -> None:
        """``poll`` of every vector but ``skip``, the caller's own (its words are in registers)."""
        neg0 = Int32(NEG0)
        t0 = globaltimer()
        pending = Int32(1)
        while pending != Int32(0):
            pending = Int32(0)
            for j in cutlass.range_constexpr(count):
                if Int32(j) != skip:
                    a, b, c, d = _ld_volatile_v4(base + Int64(j) * stride)
                    got[4 * j + 0] = a
                    got[4 * j + 1] = b
                    got[4 * j + 2] = c
                    got[4 * j + 3] = d
                    if a == neg0:
                        pending = Int32(1)
                    if b == neg0:
                        pending = Int32(1)
                    if c == neg0:
                        pending = Int32(1)
                    if d == neg0:
                        pending = Int32(1)
            if pending != Int32(0):
                if globaltimer() - t0 > timeout_ns:
                    trap()

    @cute.jit
    def peek_others(
        self, base: Int64, stride: Int64, count: cutlass.Constexpr, skip: Int32, got: cute.Tensor
    ) -> Int32:
        """One pass of ``poll_others``: 1 when every vector but ``skip`` is present."""
        neg0 = Int32(NEG0)
        ready = Int32(1)
        for j in cutlass.range_constexpr(count):
            if Int32(j) != skip:
                a, b, c, d = _ld_volatile_v4(base + Int64(j) * stride)
                got[4 * j + 0] = a
                got[4 * j + 1] = b
                got[4 * j + 2] = c
                got[4 * j + 3] = d
                if (a == neg0) | (b == neg0) | (c == neg0) | (d == neg0):
                    ready = Int32(0)
        return ready

    @cute.jit
    def sum_ranks(self, got: cute.Tensor, own, rank: Int32, out: cute.Tensor) -> None:
        """BF16 words of the FP32 rank-order sums of ``got[4 r + i]``, with ``own`` as rank ``rank``'s."""
        for i in cutlass.range_constexpr(4):
            lo = Float32(0.0)
            hi = Float32(0.0)
            for r in cutlass.range_constexpr(self.ranks):
                w = cutlass.select_(Int32(r) == rank, own[i], got[r * 4 + i])
                lo = _add(lo, _lo(w))
                hi = _add(hi, _hi(w))
            out[i] = _sanitize(_pack_bf16(lo, hi))

    @cute.kernel
    def row_kernel(
        self,
        x: Int64,
        s: Int64,
        res: Int64,
        postw: Int64,
        bcw: Int64,
        rcw: Int64,
        nextw: Int64,
        sharedw: Int64,
        hout: Int64,
        xout: Int64,
        xq: Int64,
        xsf: Int64,
        own: Int64,
        mcast: Int64,
        ctl: Int64,
        peers: Int64,
        timeout_ns: Int64,
        rank: Int32,
        tokens: Int32,
        rows: Int64,
        e2p: Int64,
        ids: Int64,
        topw: Int64,
        enorm: Int64,
        rows_stride: Int32,
        route_rows: Int32,
        pf0: Int64,
        pb0: Int64,
        pf1: Int64,
        pb1: Int64,
        pf2: Int64,
        pb2: Int64,
    ) -> None:
        """One CTA per token pushes and joins; the last CTAs, or with `owner_reduce` each token's owner CTA,
        reduce the message rows. With `fold`, a token's CTA sums its routes' normalized expert rows."""
        nr: cutlass.Constexpr = self.nr
        w: cutlass.Constexpr = self.ranks
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        col = Int64(tid) * Int64(VEC)
        vec = Int64(tid) * Int64(16)
        row_bytes = Int64(2 * HIDDEN)
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(
            Float32, cute.make_layout((self.nph * self.warps,)), byte_alignment=16
        )
        flags = smem.allocate_tensor(Int32, cute.make_layout((8 + ROW_THREADS,)), byte_alignment=16)
        totals = smem.allocate_tensor(
            Float32, cute.make_layout((self.nph * CTAS,)), byte_alignment=16
        )
        totals_s = _smem_addr(totals.iterator)
        fold_s = Int32(0)
        if const_expr(self.fold):
            # The fold's scratch, then the token's routing ids and weights.
            fs = smem.allocate_tensor(
                Float32,
                cute.make_layout((ROW_THREADS + _FOLD_WARPS + 16 + 2 * TOPK,)),
                byte_alignment=16,
            )
            fold_s = _smem_addr(fs.iterator)
        # Every CTA toggles, even when its row is empty. Calls of either type use the same
        # two regions. Reaching call n+2 requires every peer to have pushed in n+1, after
        # draining and clearing all its slots in n. The kernel before each call releases it only
        # after its own wait, and every kernel waits before it ends, so the previous call has
        # completed when this grid launches: its phase word and the peer table load before the wait.
        word = ctl + Int64(bid) * Int64(STATE_STRIDE)
        if tid == Int32(0):
            flags[0] = _ld_cg_s32(word)
        peer = _ld_s64(peers + Int64(bid % Int32(w)) * Int64(8))
        pre_residual = cute.make_rmem_tensor((VEC,), Float32)
        pre_shared = cute.make_rmem_tensor((4,), Int32)
        if const_expr(self.early):
            # Each thread reads the phase itself, so the early push needs no barrier.
            early_offset = Int64(_ld_cg_s32(word)) * Int64(self.region_bytes) + vec
        if const_expr(self.early or self.preload):
            # The router, the shared projection and the previous join completed before this launch.
            # Every load is issued before the first use of any of them.
            if bid < tokens:
                first = Int64(bid) * Int64(HIDDEN) + col
                if const_expr(self.early):
                    words = ld_cg_v4(s + first * Int64(2))
                    for i in cutlass.range_constexpr(4):
                        pre_shared[i] = words[i]
                if const_expr(self.preload):
                    loaded = ld8f_cg(res + first * Int64(4))
                    for e in cutlass.range_constexpr(VEC):
                        pre_residual[e] = loaded[e]
                    self._preload_routes(bid, tid, col, ids, topw, enorm, fold_s)
        if const_expr(self.early):
            if bid < tokens:
                slot_row = (bid // Int32(w) * Int32(w) + rank) * Int32(nr) + Int32(1)
                _st_v4(
                    peer + early_offset + Int64(slot_row) * row_bytes,
                    *[_sanitize(pre_shared[i]) for i in range(4)],
                )
            else:
                if const_expr(not self.owner_reduce):
                    if (Int32(ROW_GRID - 1) - bid) % Int32(nr) == Int32(1):
                        self._reduce_row(
                            Int32(ROW_GRID - 1) - bid,
                            own,
                            mcast,
                            early_offset,
                            early_offset + Int64(self.scatter_bytes),
                            rank,
                            tokens,
                            timeout_ns,
                        )
        griddepcontrol_wait()
        cute.arch.sync_threads()
        phase = flags[0]
        if tid == Int32(0):
            _st_s32(word, Int32(1) - phase)
        offset = Int64(phase) * Int64(self.region_bytes) + vec
        broadcast = offset + Int64(self.scatter_bytes)
        if bid < tokens:
            idx = bid // Int32(w) * Int32(w) + rank
            rowe = Int64(bid) * Int64(HIDDEN) + col
            routed = []
            if const_expr(self.fold):
                routed = self._fold_routes(
                    bid, tid, col, rows, e2p, enorm, rows_stride, route_rows, fold_s
                )
            if const_expr(self.preload):
                residual = [pre_residual[e] for e in range(VEC)]
            else:
                residual = ld8f(res + rowe * Int64(4))
            # The first message row; a MoE join pushed its shared row before the wait.
            if const_expr(self.fold):
                a, b, c, d = routed
            else:
                a, b, c, d = _ld_v4(x + rowe * Int64(2))
            dst = peer + offset + Int64(idx * Int32(nr)) * row_bytes
            _st_v4(dst, _sanitize(a), _sanitize(b), _sanitize(c), _sanitize(d))
            # Dependents may recycle the residual's storage after the trigger.
            words = [as_i32(residual[i]) ^ as_i32(residual[i + 4]) for i in range(4)]
            _m._sink4(
                _smem_addr(flags.iterator) + Int32(32) + tid * Int32(4),
                words[0],
                words[1],
                words[2],
                words[3],
            )
            cute.arch.sync_threads()
            griddepcontrol_launch_dependents()
            if const_expr(self.owner_reduce):
                if bid % Int32(w) == rank:
                    # The shared row first: its normalization overlaps the routed sum's arrival.
                    for i in cutlass.range_constexpr(nr):
                        self._reduce_row(
                            bid // Int32(w) * Int32(nr) + Int32(nr - 1 - i),
                            own,
                            mcast,
                            offset,
                            broadcast,
                            rank,
                            tokens,
                            timeout_ns,
                        )

            pw = ld8f(postw + col * Int64(4))
            bcv = ld8f(bcw + col * Int64(4))
            rcv = ld8f(rcw + col * Int64(4))
            nwv = ld8f(nextw + col * Int64(4))
            swv = pw
            if const_expr(self.kind == KIND_MOE):
                swv = ld8f(sharedw + col * Int64(4))
            red_s = _smem_addr(red.iterator)
            sumw = cute.make_rmem_tensor((nr * 4,), Int32)
            scaled = None
            if const_expr(self.early):
                # The shared sum is normalized while the routed rows are in flight.
                self.poll(
                    own + broadcast + Int64(bid * Int32(nr) + Int32(1)) * row_bytes,
                    row_bytes,
                    1,
                    sumw,
                    timeout_ns,
                )
                scaled = self._scaled_shared(sumw, red_s, totals_s, Int32(0), Int32(0), tid)
                self.poll(
                    own + broadcast + Int64(bid * Int32(nr)) * row_bytes,
                    row_bytes,
                    1,
                    sumw,
                    timeout_ns,
                )
            else:
                self.poll(
                    own + broadcast + Int64(bid * Int32(nr)) * row_bytes,
                    row_bytes,
                    nr,
                    sumw,
                    timeout_ns,
                )
            self.join(
                sumw,
                residual,
                pw,
                bcv,
                rcv,
                nwv,
                swv,
                hout,
                xout,
                xq,
                xsf,
                rowe,
                bid,
                tid,
                red_s,
                totals_s,
                Int32(0),
                Int32(0),
                tid,
                scaled,
            )
        else:
            griddepcontrol_launch_dependents()
            if const_expr(not self.owner_reduce):
                pair = Int32(ROW_GRID - 1) - bid
                if const_expr(self.early):
                    if pair % Int32(nr) == Int32(0):
                        self._reduce_row(
                            pair, own, mcast, offset, broadcast, rank, tokens, timeout_ns
                        )
                else:
                    self._reduce_row(pair, own, mcast, offset, broadcast, rank, tokens, timeout_ns)
            if const_expr(self.prefetch):
                self._prefetch_next(bid, tid, tokens, pf0, pb0, pf1, pb1, pf2, pb2)

    @cute.jit
    def _reduce_row(
        self,
        pair: Int32,
        own: Int64,
        mcast: Int64,
        offset: Int64,
        broadcast: Int64,
        rank: Int32,
        tokens: Int32,
        timeout_ns: Int64,
    ) -> None:
        """A reducing CTA: one message row of a token this rank owns, summed over the ranks and
        multicast to every rank's broadcast slot."""
        nr: cutlass.Constexpr = self.nr
        w: cutlass.Constexpr = self.ranks
        row_bytes = Int64(2 * HIDDEN)
        slot = pair // Int32(nr)
        token = slot * Int32(w) + rank
        row_id = pair % Int32(nr)
        if token < tokens:
            start = own + offset + Int64(slot * Int32(w * nr) + row_id) * row_bytes
            stride = Int64(nr) * row_bytes
            # Poll two ranks at a time, accumulating BF16 inputs in FP32 in rank order.
            got = cute.make_rmem_tensor((8,), Int32)
            lo = [Float32(0.0)] * 4
            hi = [Float32(0.0)] * 4
            for group in cutlass.range_constexpr(w // 2):
                self.poll(start + Int64(group * 2) * stride, stride, 2, got, timeout_ns)
                for r in cutlass.range_constexpr(2):
                    for i in cutlass.range_constexpr(4):
                        value = got[r * 4 + i]
                        lo[i] = _add(lo[i], _lo(value))
                        hi[i] = _add(hi[i], _hi(value))
            packed = [_sanitize(_pack_bf16(lo[i], hi[i])) for i in range(4)]
            dst = mcast + broadcast + Int64(token * Int32(nr) + row_id) * row_bytes
            _st_v4(dst, packed[0], packed[1], packed[2], packed[3])

    @cute.jit
    def _prefetch_next(
        self,
        bid: Int32,
        tid: Int32,
        tokens: Int32,
        pf0: Int64,
        pb0: Int64,
        pf1: Int64,
        pb1: Int64,
        pf2: Int64,
        pb2: Int64,
    ) -> None:
        """The CTAs between the token CTAs and the reducing CTAs split the three byte ranges into
        chunks. The lanes of their first warp hint one chunk each into L2."""
        reducers = Int32(0)
        if const_expr(not self.owner_reduce):
            reducers = Int32(self.nr) * ((tokens + Int32(CTAS - 1)) // Int32(CTAS))
        spare = Int32(ROW_GRID) - reducers - tokens
        j = bid - tokens
        if (j < spare) & (tid < Int32(32)):
            chunk = Int64(_PREFETCH_CHUNK)
            n0 = (pb0 + chunk - Int64(1)) // chunk
            n1 = (pb1 + chunk - Int64(1)) // chunk
            n2 = (pb2 + chunk - Int64(1)) // chunk
            c = Int64(j) * Int64(32) + Int64(tid)
            while c < n0 + n1 + n2:
                base = pf0
                size = pb0
                k = c
                if c >= n0 + n1:
                    base = pf2
                    size = pb2
                    k = c - n0 - n1
                elif c >= n0:
                    base = pf1
                    size = pb1
                    k = c - n0
                left = size - k * chunk
                _prefetch_bulk(base + k * chunk, Int32(cutlass.min(left, chunk)))
                c += Int64(spare) * Int64(32)

    @cute.jit
    def _preload_routes(
        self,
        tok: Int32,
        tid: Int32,
        col: Int64,
        ids: Int64,
        topw: Int64,
        enorm: Int64,
        fold_s: Int32,
    ) -> None:
        """Before the PDL wait: the token's eight routing ids and weights into shared memory, and
        this thread's slice of each local expert's norm into L2."""
        pre = fold_s + Int32(4 * (ROW_THREADS + _FOLD_WARPS + 16))
        slots = [Int64(tok) * Int64(TOPK) + Int64(k) for k in range(TOPK)]
        experts = [_ld_cg_s32(ids + slot * Int64(4)) for slot in slots]
        weight = _ld_cg_s32(topw + (Int64(tok) * Int64(TOPK) + Int64(tid % Int32(TOPK))) * Int64(4))
        for k in cutlass.range_constexpr(TOPK):
            expert = experts[k] - Int32(self.local_offset)
            if tid == Int32(k):
                _st_shared_f32(pre + Int32(4 * k), as_f32(expert))
                _st_shared_f32(pre + Int32(4 * (TOPK + k)), as_f32(weight))
            if (expert >= Int32(0)) & (expert < Int32(self.local_experts)):
                _prefetch(enorm + (Int64(expert) * Int64(HIDDEN) + col) * Int64(4))

    @cute.jit
    def _fold_routes(
        self,
        tok: Int32,
        tid: Int32,
        col: Int64,
        rows: Int64,
        e2p: Int64,
        enorm: Int64,
        rows_stride: Int32,
        route_rows: Int32,
        fold_s: Int32,
    ) -> list[Int32]:
        """BF16 words of this thread's 8 elements of sum_k w_k * norm_k * rmsnorm(row_k) in route
        order. Thread t < 512 is the combine program's thread t; t + 512 holds its upper half."""
        xch = fold_s
        wsum = fold_s + Int32(4 * ROW_THREADS)
        total_s = wsum + Int32(4 * _FOLD_WARPS)
        pre = total_s + Int32(4 * 16)
        vt = tid % Int32(_FOLD_THREADS)
        lane = tid % Int32(32)
        acc = cute.make_rmem_tensor((VEC,), Float32)
        for e in cutlass.range_constexpr(VEC):
            acc[e] = Float32(0.0)
        # All eight route positions in flight at once.
        rids = [
            _ld_s32(e2p + (Int64(tok) * Int64(TOPK) + Int64(k)) * Int64(4)) for k in range(TOPK)
        ]
        for k in cutlass.range_constexpr(TOPK):
            rid = rids[k]
            if (rid >= Int32(0)) & (rid < route_rows):
                # `_preload_routes` staged the routing ids and weights before the PDL wait.
                expert = as_i32(_ld_shared_f32(pre + Int32(4 * k)))
                wk = _ld_shared_f32(pre + Int32(4 * (TOPK + k)))
                expert = cutlass.min(cutlass.max(expert, Int32(0)), Int32(self.local_experts - 1))
                words = _ld_v4(rows + (Int64(rid) * Int64(rows_stride) + col) * Int64(2))
                r = unpack8(list(words))
                nv = ld8f(enorm + (Int64(expert) * Int64(HIDDEN) + col) * Int64(4))
                lo = _add(_fma(r[0], r[0], _mul(r[2], r[2])), _fma(r[4], r[4], _mul(r[6], r[6])))
                hi = _add(_fma(r[1], r[1], _mul(r[3], r[3])), _fma(r[5], r[5], _mul(r[7], r[7])))
                if tid >= Int32(_FOLD_THREADS):
                    _st_shared_f32(xch + Int32(8) * vt, lo)
                    _st_shared_f32(xch + Int32(8) * vt + Int32(4), hi)
                cute.arch.sync_threads()
                if tid < Int32(_FOLD_THREADS):
                    lo_all = _add(lo, _ld_shared_f32(xch + Int32(8) * vt))
                    hi_all = _add(hi, _ld_shared_f32(xch + Int32(8) * vt + Int32(4)))
                    part = warp_sum(_add(lo_all, hi_all))
                    if lane == Int32(0):
                        _st_shared_f32(wsum + Int32(4) * (tid // Int32(32)), part)
                cute.arch.sync_threads()
                if tid < Int32(32):
                    w0 = _ld_shared_f32(wsum + Int32(4) * (tid % Int32(_FOLD_WARPS)))
                    w1 = _add(w0, _shfl_bfly(w0, Int32(8)))
                    w2 = _add(w1, _shfl_bfly(w1, Int32(4)))
                    w3 = _add(w2, _shfl_bfly(w2, Int32(2)))
                    w4 = _add(w3, _shfl_bfly(w3, Int32(1)))
                    if tid == Int32(0):
                        _st_shared_f32(total_s, w4)
                cute.arch.sync_threads()
                rs = _rsqrt_ftz(
                    _fma(Float32(1.0 / HIDDEN), _ld_shared_f32(total_s), Float32(self.eps))
                )
                for e in cutlass.range_constexpr(VEC):
                    acc[e] = _fma(_mul(_mul(rs, r[e]), nv[e]), wk, acc[e])
        return pack8([acc[e] for e in range(VEC)])

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        s: Int64,
        res: Int64,
        postw: Int64,
        bcw: Int64,
        rcw: Int64,
        nextw: Int64,
        sharedw: Int64,
        hout: Int64,
        xout: Int64,
        xq: Int64,
        xsf: Int64,
        rows: Int64,
        e2p: Int64,
        ids: Int64,
        topw: Int64,
        enorm: Int64,
        own: Int64,
        mcast: Int64,
        ctl: Int64,
        peers: Int64,
        timeout_ns: Int64,
        rank: Int32,
        num_rows: Int32,
        rows_stride: Int32,
    ) -> None:
        W: cutlass.Constexpr = self.ranks
        NR: cutlass.Constexpr = self.nr
        NPH: cutlass.Constexpr = self.nph
        REGION: cutlass.Constexpr = self.region_bytes
        SCATTER: cutlass.Constexpr = self.scatter_bytes
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        tok = bid // Int32(CTAS)
        part = bid % Int32(CTAS)
        vi = part * Int32(THREADS) + tidx
        col = Int64(vi) * Int64(VEC)
        rowe = (
            Int64(tok) * Int64(HIDDEN) + col
        )  # element offset of this thread's vector in a [T, H] tensor

        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate_tensor(Float32, cute.make_layout((NPH * WARPS,)), byte_alignment=16)
        csum = smem.allocate_tensor(Float32, cute.make_layout((NPH * CTAS,)), byte_alignment=16)
        fl = smem.allocate_tensor(
            Int32, cute.make_layout((8 + self.sink_words,)), byte_alignment=16
        )
        mb = smem.allocate_tensor(Int64, cute.make_layout((NPH + 1,)), byte_alignment=8)
        red_addr = _smem_addr(red.iterator)
        csum_addr = _smem_addr(csum.iterator)
        mb_addr = _smem_addr(mb.iterator)
        redf_addr = Int32(0)
        csumf_addr = Int32(0)
        if const_expr(self.fold):
            redf = smem.allocate_tensor(
                Float32, cute.make_layout((TOPK * WARPS,)), byte_alignment=16
            )
            csumf = smem.allocate_tensor(
                Float32, cute.make_layout((TOPK * CTAS,)), byte_alignment=16
            )
            redf_addr = _smem_addr(redf.iterator)
            csumf_addr = _smem_addr(csumf.iterator)
        # mbarrier j < NPH: cluster reduction j (4 * CTAS bytes); NPH: the fold's (4 * CTAS * TOPK bytes).
        # Initialized cluster-wide before any CTA can send.
        if tidx == Int32(0):
            for j in cutlass.range_constexpr(NPH + 1):
                _mbar_init(mb_addr + Int32(8 * j), Int32(1))
        _cluster_sync()
        if tidx == Int32(0):
            for j in cutlass.range_constexpr(NPH):
                _mbar_expect_tx(mb_addr + Int32(8 * j), Int32(4 * CTAS))
            if const_expr(self.fold):
                _mbar_expect_tx(mb_addr + Int32(8 * NPH), Int32(4 * CTAS * TOPK))

        # Static channel weights are independent of the token row.
        pw = ld8f(postw + col * Int64(4))
        bcv = ld8f(bcw + col * Int64(4))
        rcv = ld8f(rcw + col * Int64(4))
        nwv = ld8f(nextw + col * Int64(4))
        swv = pw
        if const_expr(self.kind == KIND_MOE):
            swv = ld8f(sharedw + col * Int64(4))
        vb = Int64(THREADS * 16)  # bytes per (rank, row) slot row of vectors

        # Before the PDL wait, only outputs of grids that completed before this launch are read:
        # the router's ids and weights, the shared projection and the previous join's phase word.
        # Every load is issued before the first use of any of them.
        if const_expr(self.early):
            if tidx == Int32(0):
                fl[0] = _ld_cg_s32(ctl + Int64(bid) * Int64(STATE_STRIDE))
            # Each thread reads the phase itself, so the push needs no barrier.
            n0 = _ld_cg_s32(ctl + Int64(bid) * Int64(STATE_STRIDE))
            hw = ld_cg_v4(s + rowe * Int64(2))
        if const_expr(self.preload):
            pid = cute.make_rmem_tensor((TOPK,), Int32)
            pwk = cute.make_rmem_tensor((TOPK,), Float32)
            en = cute.make_rmem_tensor((TOPK * VEC,), Float32)
            for k in cutlass.range_constexpr(TOPK):
                slot = Int64(tok) * Int64(TOPK) + Int64(k)
                pid[k] = _ld_cg_s32(ids + slot * Int64(4))
            for k in cutlass.range_constexpr(TOPK):
                slot = Int64(tok) * Int64(TOPK) + Int64(k)
                pwk[k] = as_f32(_ld_cg_s32(topw + slot * Int64(4)))
        shsum = cute.make_rmem_tensor((4,), Int32)
        shared_done = cute.make_rmem_tensor((1,), Int32)
        got_s = cute.make_rmem_tensor((W * 4,), Int32)
        if const_expr(self.early):
            # The shared partial goes to its column owner now; the owner sums and multicasts it
            # once every rank has pushed (here if they already have, else after its routed push).
            shared_done[0] = Int32(0)
            sc0 = (
                Int64(n0) * Int64(REGION)
                + (Int64(tok) * Int64(W * NR)) * vb
                + Int64(tidx) * Int64(16)
            )
            bc0 = (
                Int64(n0) * Int64(REGION)
                + Int64(SCATTER)
                + (Int64(bid) * Int64(NR)) * vb
                + Int64(tidx) * Int64(16)
            )
            peer0 = _ld_s64(peers + Int64(part) * Int64(8))
            mine_s = [_sanitize(v) for v in hw]
            _st_v4(peer0 + sc0 + (Int64(rank) * Int64(NR) + Int64(1)) * vb, *mine_s)
        if const_expr(self.preload):
            for k in cutlass.range_constexpr(TOPK):
                pid[k] = pid[k] - Int32(self.local_offset)
                for e in cutlass.range_constexpr(VEC):
                    en[VEC * k + e] = Float32(0.0)
                if (pid[k] >= Int32(0)) & (pid[k] < Int32(self.local_experts)):
                    ev = ld8f(enorm + (Int64(pid[k]) * Int64(HIDDEN) + col) * Int64(4))
                    for e in cutlass.range_constexpr(VEC):
                        en[VEC * k + e] = ev[e]
        if const_expr(self.early):
            if part == rank:
                # The owner's own slice is in registers. On the last rank to arrive, the others
                # are already here; elsewhere waiting would hold the cluster's fold.
                if self.peek_others(own + sc0 + vb, Int64(NR) * vb, W, rank, got_s) != Int32(0):
                    self.sum_ranks(got_s, mine_s, rank, shsum)
                    _st_v4(mcast + bc0 + vb, shsum[0], shsum[1], shsum[2], shsum[3])
                    shared_done[0] = Int32(1)

        if const_expr(self.use_pdl):
            griddepcontrol_wait()

        # ---- inputs (written by earlier kernels) ----
        r0, r1, r2, r3 = _ld_v4(res + rowe * Int64(4))
        r4, r5, r6, r7 = _ld_v4(res + rowe * Int64(4) + Int64(16))
        rsv = [as_f32(w) for w in (r0, r1, r2, r3, r4, r5, r6, r7)]
        if const_expr(not self.early):
            if tidx == Int32(0):
                fl[0] = _ld_cg_s32(ctl + Int64(bid) * Int64(STATE_STRIDE))
        msg = []  # this rank's message words: NR rows x 4 words
        if const_expr(self.kind == KIND_ATTN):
            a0, a1, a2, a3 = _ld_v4(x + rowe * Int64(2))
            msg = [a0, a1, a2, a3]
        else:
            if const_expr(self.early):
                h0, h1, h2, h3 = hw
            else:
                h0, h1, h2, h3 = _ld_v4(s + rowe * Int64(2))
            if const_expr(not self.fold):
                f0, f1, f2, f3 = _ld_v4(x + rowe * Int64(2))
                msg = [f0, f1, f2, f3, h0, h1, h2, h3]
            else:
                # ---- the MoE combine, folded: this rank's routes of the token ----
                rv = cute.make_rmem_tensor((TOPK * 4,), Int32)
                if const_expr(not self.preload):
                    en = cute.make_rmem_tensor((TOPK * VEC,), Float32)
                wk = cute.make_rmem_tensor((TOPK,), Float32)
                ok = cute.make_rmem_tensor((TOPK,), Int32)
                pos = cute.make_rmem_tensor((TOPK,), Int32)
                if const_expr(self.preload):
                    # All eight route positions in flight at once.
                    for k in cutlass.range_constexpr(TOPK):
                        pos[k] = _ld_s32(e2p + (Int64(tok) * Int64(TOPK) + Int64(k)) * Int64(4))
                for k in cutlass.range_constexpr(TOPK):
                    slot = Int64(tok) * Int64(TOPK) + Int64(k)
                    if const_expr(not self.preload):
                        pos[k] = _ld_s32(e2p + slot * Int64(4))
                    idx = pos[k]
                    ok[k] = Int32(0)
                    wk[k] = Float32(0.0)
                    for i in cutlass.range_constexpr(4):
                        rv[4 * k + i] = Int32(0)
                    if const_expr(not self.preload):
                        for e in cutlass.range_constexpr(VEC):
                            en[VEC * k + e] = Float32(0.0)
                    if idx >= Int32(0):
                        if idx < num_rows:
                            ok[k] = Int32(1)
                            if const_expr(self.preload):
                                wk[k] = pwk[k]
                                q0, q1, q2, q3 = _ld_v4(
                                    rows + (Int64(idx) * Int64(rows_stride) + col) * Int64(2)
                                )
                                rv[4 * k + 0] = q0
                                rv[4 * k + 1] = q1
                                rv[4 * k + 2] = q2
                                rv[4 * k + 3] = q3
                                # The experts place exactly the routes whose ids are local, so
                                # this reload of the clamped expert's norm never runs in practice.
                                if (pid[k] < Int32(0)) | (pid[k] >= Int32(self.local_experts)):
                                    ex = _m._max0(
                                        _m._min_s32(pid[k], Int32(self.local_experts - 1))
                                    )
                                    ev = ld8f(enorm + (Int64(ex) * Int64(HIDDEN) + col) * Int64(4))
                                    for e in cutlass.range_constexpr(VEC):
                                        en[VEC * k + e] = ev[e]
                            else:
                                ex = _ld_s32(ids + slot * Int64(4)) - Int32(self.local_offset)
                                ex = _m._max0(_m._min_s32(ex, Int32(self.local_experts - 1)))
                                wk[k] = as_f32(_ld_s32(topw + slot * Int64(4)))
                                q0, q1, q2, q3 = _ld_v4(
                                    rows + (Int64(idx) * Int64(rows_stride) + col) * Int64(2)
                                )
                                rv[4 * k + 0] = q0
                                rv[4 * k + 1] = q1
                                rv[4 * k + 2] = q2
                                rv[4 * k + 3] = q3
                                ev = ld8f(enorm + (Int64(ex) * Int64(HIDDEN) + col) * Int64(4))
                                for e in cutlass.range_constexpr(VEC):
                                    en[VEC * k + e] = ev[e]
                # per-route sums of squares over the cluster (one reduction for all routes)
                lane = tidx % Int32(32)
                warp = tidx // Int32(32)
                tk = []
                for k in cutlass.range_constexpr(TOPK):
                    v = unpack8([rv[4 * k + i] for i in range(4)])
                    tk.append(warp_sum(sumsq(v)))
                if lane == Int32(0):
                    for k in cutlass.range_constexpr(TOPK):
                        _st_shared_f32(redf_addr + Int32(4 * k * WARPS) + Int32(4) * warp, tk[k])
                cute.arch.sync_threads()
                if tidx < Int32(CTAS * TOPK):
                    kk = tidx % Int32(TOPK)
                    tot = _tree_sum_smem(redf_addr + Int32(4 * WARPS) * kk, WARPS)
                    _st_async_f32(
                        csumf_addr + Int32(4) * (part * Int32(TOPK) + kk),
                        mb_addr + Int32(8 * NPH),
                        tidx // Int32(TOPK),
                        tot,
                    )
                mbar_wait_cluster(mb_addr + Int32(8 * NPH), Int32(0))
                acc = [Float32(0.0)] * VEC
                for k in cutlass.range_constexpr(TOPK):
                    tot = Float32(0.0)
                    for p in cutlass.range_constexpr(CTAS):
                        tot = _add(tot, _ld_shared_f32(csumf_addr + Int32(4 * (p * TOPK + k))))
                    rk = _rsqrt(_add(_div_rn(tot, Float32(float(HIDDEN))), Float32(self.eps)))
                    v = unpack8([rv[4 * k + i] for i in range(4)])
                    keep = ok[k] - Int32(1)  # 0: a local route (take it), -1: not this rank's
                    for e in cutlass.range_constexpr(VEC):
                        t = _mul(_mul(v[e], rk), en[VEC * k + e])
                        acc[e] = _m._sel_ge0(keep, _fma(t, wk[k], acc[e]), acc[e])
                fw = pack8(acc)
                msg = [fw[0], fw[1], fw[2], fw[3], h0, h1, h2, h3]
        cute.arch.sync_threads()
        n = fl[0]
        pq = (n + Int32(2)) % Int32(3)
        neg0 = Int32(NEG0)
        got = cute.make_rmem_tensor((W * NR * 4,), Int32)
        sumw = cute.make_rmem_tensor((NR * 4,), Int32)
        words = [_sanitize(w) for w in msg]
        scaled = None

        if const_expr(not self.two_shot):
            # ---- one-shot: one multicast store into slot [cta][rank][row] of region n on every rank ----
            blk: cutlass.Constexpr = W * NR * THREADS * 16
            data = Int64(n) * Int64(REGION) + Int64(bid) * Int64(blk) + Int64(tidx) * Int64(16)
            for row in cutlass.range_constexpr(NR):
                _st_v4(
                    mcast + data + (Int64(rank) * Int64(NR) + Int64(row)) * vb,
                    words[4 * row],
                    words[4 * row + 1],
                    words[4 * row + 2],
                    words[4 * row + 3],
                )
            if const_expr(self.use_pdl):
                self._release_inputs(fl, tidx, msg, (r0, r1, r2, r3, r4, r5, r6, r7))
            if tidx == Int32(0):
                _st_s32(ctl + Int64(bid) * Int64(STATE_STRIDE), (n + Int32(1)) % Int32(3))
            clr = Int64(pq) * Int64(REGION) + Int64(bid) * Int64(blk) + Int64(tidx) * Int64(16)
            for j in cutlass.range_constexpr(W * NR):
                _st_v4(own + clr + Int64(j) * vb, neg0, neg0, neg0, neg0)
            self.poll(own + data, vb, W * NR, got, timeout_ns)
            for row in cutlass.range_constexpr(NR):
                for i in cutlass.range_constexpr(4):
                    lo = Float32(0.0)
                    hi = Float32(0.0)
                    for r in cutlass.range_constexpr(W):
                        w = got[(r * NR + row) * 4 + i]
                        lo = _add(lo, _lo(w))
                        hi = _add(hi, _hi(w))
                    sumw[4 * row + i] = _sanitize(_pack_bf16(lo, hi))
        else:
            # On TP16 the first and second halves of each CTA send to ranks 2p and
            # 2p+1. Only the owner of that half clears and polls its scatter slots.
            owners_per_cta: cutlass.Constexpr = W // CTAS
            owner = part * Int32(owners_per_cta) + tidx // Int32(THREADS // owners_per_cta)
            peer = _ld_s64(peers + Int64(owner) * Int64(8))
            sc = (
                Int64(n) * Int64(REGION)
                + (Int64(tok) * Int64(W * NR)) * vb
                + Int64(tidx) * Int64(16)
            )
            bc = (
                Int64(n) * Int64(REGION)
                + Int64(SCATTER)
                + (Int64(bid) * Int64(NR)) * vb
                + Int64(tidx) * Int64(16)
            )
            OS: cutlass.Constexpr = self.oneshot_offset
            if const_expr(OS > 0):
                # Slots [column part][rank] of every rank's routed slice for this CTA, in region n.
                osd = Int64(n) * Int64(REGION) + Int64(OS) + (Int64(bid) * Int64(W)) * vb
                osd = osd + Int64(tidx) * Int64(16)
                _st_v4(mcast + osd + Int64(rank) * vb, words[0], words[1], words[2], words[3])
            else:
                # With the shared row already sent, only the routed row remains.
                for row in cutlass.range_constexpr(1 if self.early else NR):
                    _st_v4(
                        peer + sc + (Int64(rank) * Int64(NR) + Int64(row)) * vb,
                        words[4 * row],
                        words[4 * row + 1],
                        words[4 * row + 2],
                        words[4 * row + 3],
                    )
            if const_expr(self.use_pdl):
                self._release_inputs(fl, tidx, msg, (r0, r1, r2, r3, r4, r5, r6, r7))
            if tidx == Int32(0):
                _st_s32(ctl + Int64(bid) * Int64(STATE_STRIDE), (n + Int32(1)) % Int32(3))
            bclr = (
                Int64(pq) * Int64(REGION)
                + Int64(SCATTER)
                + (Int64(bid) * Int64(NR)) * vb
                + Int64(tidx) * Int64(16)
            )
            for row in cutlass.range_constexpr(NR):
                _st_v4(own + bclr + Int64(row) * vb, neg0, neg0, neg0, neg0)
            if const_expr(self.early):
                if owner == rank:
                    sclr = (
                        Int64(pq) * Int64(REGION)
                        + (Int64(tok) * Int64(W * NR)) * vb
                        + Int64(tidx) * Int64(16)
                    )
                    for j in cutlass.range_constexpr(W * NR):
                        _st_v4(own + sclr + Int64(j) * vb, neg0, neg0, neg0, neg0)
                    if shared_done[0] == Int32(0):
                        self.poll_others(own + sc + vb, Int64(NR) * vb, W, rank, got_s, timeout_ns)
                        self.sum_ranks(got_s, mine_s, rank, shsum)
                        _st_v4(mcast + bc + vb, shsum[0], shsum[1], shsum[2], shsum[3])
                else:
                    self.poll(own + bc + vb, vb, 1, got, timeout_ns)
                    for j in cutlass.range_constexpr(4):
                        shsum[j] = got[j]
                # The shared norm runs while the routed rows are in flight.
                scaled = self._scaled_shared(shsum, red_addr, csum_addr, mb_addr, part, tidx)
                if const_expr(OS > 0):
                    # This rank's own slice is in registers; only the other ranks' are polled.
                    self.poll_others(own + osd, vb, W, rank, got, timeout_ns)
                    self.sum_ranks(got, words[:4], rank, sumw)
                    for j in cutlass.range_constexpr(W):
                        if Int32(j) != rank:
                            _st_v4(own + osd + Int64(j) * vb, neg0, neg0, neg0, neg0)
                else:
                    if owner == rank:
                        self.poll(own + sc, Int64(NR) * vb, W, got, timeout_ns)
                        for i in cutlass.range_constexpr(4):
                            lo = Float32(0.0)
                            hi = Float32(0.0)
                            for r in cutlass.range_constexpr(W):
                                lo = _add(lo, _lo(got[r * 4 + i]))
                                hi = _add(hi, _hi(got[r * 4 + i]))
                            sumw[i] = _sanitize(_pack_bf16(lo, hi))
                        _st_v4(mcast + bc, sumw[0], sumw[1], sumw[2], sumw[3])
                    else:
                        self.poll(own + bc, vb, 1, got, timeout_ns)
                        for j in cutlass.range_constexpr(4):
                            sumw[j] = got[j]
            else:
                if owner == rank:
                    sclr = (
                        Int64(pq) * Int64(REGION)
                        + (Int64(tok) * Int64(W * NR)) * vb
                        + Int64(tidx) * Int64(16)
                    )
                    for j in cutlass.range_constexpr(W * NR):
                        _st_v4(own + sclr + Int64(j) * vb, neg0, neg0, neg0, neg0)
                    self.poll(own + sc, vb, W * NR, got, timeout_ns)
                    for row in cutlass.range_constexpr(NR):
                        for i in cutlass.range_constexpr(4):
                            lo = Float32(0.0)
                            hi = Float32(0.0)
                            for r in cutlass.range_constexpr(W):
                                w = got[(r * NR + row) * 4 + i]
                                lo = _add(lo, _lo(w))
                                hi = _add(hi, _hi(w))
                            sumw[4 * row + i] = _sanitize(_pack_bf16(lo, hi))
                    for row in cutlass.range_constexpr(NR):
                        _st_v4(
                            mcast + bc + Int64(row) * vb,
                            sumw[4 * row],
                            sumw[4 * row + 1],
                            sumw[4 * row + 2],
                            sumw[4 * row + 3],
                        )
                else:
                    self.poll(own + bc, vb, NR, got, timeout_ns)
                    for j in cutlass.range_constexpr(NR * 4):
                        sumw[j] = got[j]

        self.join(
            sumw,
            rsv,
            pw,
            bcv,
            rcv,
            nwv,
            swv,
            hout,
            xout,
            xq,
            xsf,
            rowe,
            tok,
            vi,
            red_addr,
            csum_addr,
            mb_addr,
            part,
            tidx,
            scaled,
        )

    @cute.jit
    def _scaled_shared(self, shw, red_addr, csum_addr, mb_addr, part, tidx) -> list[Float32]:
        """The shared rank sum times its inverse RMS (the join's first reduction)."""
        sh = unpack8([shw[i] for i in range(4)])
        tS = self.creduce(
            sumsq(sh),
            red_addr + Int32(4 * self.warps * 2),
            csum_addr + Int32(4 * CTAS * 2),
            mb_addr + Int32(16),
            part,
            tidx,
        )
        rS = _rsqrt(_add(_div_rn(tS, Float32(float(HIDDEN))), Float32(self.eps)))
        return [_mul(sh[e], rS) for e in range(VEC)]

    @cute.jit
    def join(
        self,
        sumw,
        rsv,
        pw,
        bcv,
        rcv,
        nwv,
        swv,
        hout,
        xout,
        xq,
        xsf,
        rowe,
        tok,
        vi,
        red_addr,
        csum_addr,
        mb_addr,
        part,
        tidx,
        scaled=None,
    ):
        """Join the complete rank sums and optionally emit the next layer's MXFP8 input. ``scaled``:
        the normalized shared sum when it was computed before the routed sum arrived."""
        if const_expr(self.kind == KIND_MOE):
            rt = unpack8([sumw[i] for i in range(4)])
            if const_expr(scaled is None):
                scaled = self._scaled_shared(
                    [sumw[4 + i] for i in range(4)], red_addr, csum_addr, mb_addr, part, tidx
                )
            # (routed + rmsnorm(shared)) rounded to BF16, as the composition rounds it
            br = [_m._bf16r(_fma(scaled[e], swv[e], rt[e])) for e in range(VEC)]
        else:
            br = unpack8([sumw[i] for i in range(4)])
        t1 = self.creduce(sumsq(br), red_addr, csum_addr, mb_addr, part, tidx)
        r1 = _rsqrt(_add(_div_rn(t1, Float32(float(HIDDEN))), Float32(self.eps)))
        upd = [_fma(bcv[e], _mul(_mul(br[e], r1), pw[e]), _mul(rcv[e], rsv[e])) for e in range(VEC)]
        st8f(hout + rowe * Int64(4), upd)
        t2 = self.creduce(
            sumsq(upd),
            red_addr + Int32(4 * self.warps),
            csum_addr + Int32(4 * CTAS),
            mb_addr + Int32(8),
            part,
            tidx,
        )
        r2 = _rsqrt(_add(_div_rn(t2, Float32(float(HIDDEN))), Float32(self.eps)))
        y = [_mul(_mul(upd[e], r2), nwv[e]) for e in range(VEC)]
        yw = pack8(y)
        _st_v4(xout + rowe * Int64(2), yw[0], yw[1], yw[2], yw[3])
        if const_expr(self.quant):
            _store_expert_input(yw, xq, xsf, rowe, tok, vi, tidx)


ErgoCollectiveResidualKernel.kernel.set_name_prefix(
    ErgoCollectiveResidualKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)

ErgoCollectiveResidualKernel.row_kernel.set_name_prefix(
    ErgoCollectiveResidualKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@dsl_user_op
def _rsqrt_ftz(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.ftz.f32 $0, $1;",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _prefetch(addr: Int64, *, loc=None, ip=None) -> None:
    _asm(None, [addr.ir_value(loc=loc, ip=ip)], "prefetch.global.L2 [$0];", "l", loc=loc, ip=ip)


@dsl_user_op
def _prefetch_bulk(addr: Int64, size: Int32, *, loc=None, ip=None) -> None:
    """Hint ``size`` bytes (a multiple of 16) from ``addr`` into L2."""
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(size).ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


def _load_halves(ptr: Int64, col: Int64) -> list[Float32]:
    return ld8f(ptr + col * Int64(4)) + ld8f(ptr + (col + Int64(HIDDEN // 2)) * Int64(4))


class ErgoVerifyResidualKernel:
    """Join one local attention row per four-CTA cluster and emit linear MXFP8 expert inputs."""

    @cute.jit
    def __call__(self, branch: Int64, residual: Int64, norm: Int64, bc: Int64, rc: Int64,
                 next_norm: Int64, out: Int64, nxt: Int64, data: Int64, scales: Int64,
                 eps: Float32, rows: Int32, stream: cuda.CUstream) -> None:  # fmt: skip
        self.kernel(branch, residual, norm, bc, rc, next_norm, out, nxt, data, scales, eps).launch(
            grid=(rows * Int32(4), 1, 1),
            block=(128, 1, 1),
            cluster=(4, 1, 1),
            smem=2 * (64 + 8) + 64,
            stream=stream,
            use_pdl=True,
        )

    @cute.jit
    def _inverse_rms(
        self,
        x: list[Float32],
        warp: Int32,
        lane: Int32,
        sums: Int32,
        barrier: Int32,
        eps: Float32,
    ) -> Float32:
        # Match the 16-warp Triton reduction. Each thread owns eight contiguous
        # values in each half of the row. Preserve its pairings and FMA order.
        pairs = [_fma(x[i], x[i], _mul(x[i + 2], x[i + 2])) for i in (0, 1, 4, 5, 8, 9, 12, 13)]
        groups = [_add(pairs[i], pairs[i + 2]) for i in (0, 1, 4, 5)]
        subtotal = warp_sum(_add(_add(groups[0], groups[2]), _add(groups[1], groups[3])))
        if lane < Int32(4):
            _st_async_f32(sums + Int32(4) * warp, barrier, lane, subtotal)
        mbar_wait_cluster(barrier, Int32(0))
        return _rsqrt(_fma(Float32(1.0 / HIDDEN), _tree_sum_smem(sums, 16), eps))

    @cute.kernel
    def kernel(self, branch: Int64, residual: Int64, norm: Int64, bc: Int64, rc: Int64,
               next_norm: Int64, out: Int64, nxt: Int64, data: Int64, scales: Int64,
               eps: Float32) -> None:  # fmt: skip
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        row = bid // Int32(4)
        thread = bid % Int32(4) * Int32(128) + tid
        warp, lane = thread // Int32(32), tid % Int32(32)
        col = Int64(thread) * Int64(VEC)
        base = Int64(row) * Int64(HIDDEN) + col

        # Both reductions exchange all sixteen warp sums with each CTA.
        smem = cutlass.utils.SmemAllocator()
        parts = smem.allocate_tensor(Float32, cute.make_layout((32,)), byte_alignment=16)
        bars = smem.allocate_tensor(Int64, cute.make_layout((2,)), byte_alignment=8)
        sums, barrier = _smem_addr(parts.iterator), _smem_addr(bars.iterator)
        if tid == Int32(0):
            _mbar_init(barrier, Int32(1))
            _mbar_init(barrier + Int32(8), Int32(1))
            _mbar_expect_tx(barrier, Int32(64))
            _mbar_expect_tx(barrier + Int32(8), Int32(64))
        _cluster_sync()  # Publish both barriers and byte counts before any remote store.

        # Read only immutable weights before the wait. The residual hints
        # return no data. Both producer outputs are loaded after the wait.
        griddepcontrol_launch_dependents()
        pw = _load_halves(norm, col)
        b = _load_halves(bc, col)
        r = _load_halves(rc, col)
        nw = _load_halves(next_norm, col)
        _prefetch(residual + base * Int64(4))
        _prefetch(residual + (base + Int64(HIDDEN // 2)) * Int64(4))
        griddepcontrol_wait()
        raw = unpack8(_ld_v4(branch + base * Int64(2))) + unpack8(
            _ld_v4(branch + (base + Int64(HIDDEN // 2)) * Int64(2))
        )
        prior = _load_halves(residual, base)
        scale = self._inverse_rms(raw, warp, lane, sums, barrier, eps)
        updated = [
            _fma(_mul(_mul(scale, raw[i]), pw[i]), b[i], _mul(prior[i], r[i])) for i in range(16)
        ]
        st8f(out + base * Int64(4), updated[:8])
        st8f(out + (base + Int64(HIDDEN // 2)) * Int64(4), updated[8:])
        inv = self._inverse_rms(updated, warp, lane, sums + Int32(64), barrier + Int32(8), eps)
        for half in cutlass.range_constexpr(2):
            start = 8 * half
            words = pack8([_mul(_mul(updated[start + i], inv), nw[start + i]) for i in range(8)])
            offset = base + Int64(half * (HIDDEN // 2))
            _st_v4(nxt + offset * Int64(2), words[0], words[1], words[2], words[3])
            _store_expert_input(words, data, scales, offset, row, thread + Int32(half * 512), tid)
        _cluster_sync()


ErgoVerifyResidualKernel.kernel.set_name_prefix(
    ErgoVerifyResidualKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
