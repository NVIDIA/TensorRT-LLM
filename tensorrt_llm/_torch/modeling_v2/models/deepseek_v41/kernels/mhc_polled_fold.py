# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MegaMoE polled top-k reduce folded into the next attention-entry mHC boundary, in one launch (SM107); its
outputs match the two launches it replaces bit for bit."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

from tensorrt_llm._torch.kernels.blackwell.mhc.mhc_boundary import (
    bf16x2_hi,
    bf16x2_lo,
    l2_policy,
    ldg_v4_u32,
    ldg_v4_u32_l2,
    lds_v4_u32,
    pack_bf16x2,
    stg_v4_u32,
    stg_v4_u32_l2,
)
from tensorrt_llm._torch.kernels.blackwell.mhc.mhc_split_boundary import (
    HC,
    VEC,
    MhcPostCollapseNormKernel,
    _add,
    _asm,
    _fma,
    _ld_relaxed_s32,
    _mul,
    _st_v4,
)
from tensorrt_llm._torch.kernels.blackwell.utils import (
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)

CTAS = 4  # CTAs per row (one cluster)
MIN_CTAS_PER_SM = 6  # register budget that keeps six CTAs resident per SM


@dsl_user_op
def _ld_relaxed_sys_v4(addr: Int64, *, loc=None, ip=None):
    """Four 32-bit words at a 16-byte aligned global address, a system-scope relaxed load (peers'
    stores included), re-read every time."""
    words = _asm(
        ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.relaxed.sys.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), words, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ldg_coherent_v4_u32(addr: Int64, *, loc=None, ip=None):
    """Weak coherent 16B u32 load that stays ordered after ``griddepcontrol.wait``."""
    words = _asm(
        ir.Type.parse("!llvm.struct<(i32,i32,i32,i32)>"),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), words, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ldg_coherent_v4_f32(addr: Int64, *, loc=None, ip=None):
    """Weak coherent 16B f32 load that stays ordered after ``griddepcontrol.wait``."""
    words = _asm(
        ir.Type.parse("!llvm.struct<(f32,f32,f32,f32)>"),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), words, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _nanosleep(ns: int, *, loc=None, ip=None) -> None:
    _asm(None, [Int32(ns).ir_value(loc=loc, ip=ip)], "nanosleep.u32 $0;", "r", loc=loc, ip=ip)


def _zero_half(word: Int32) -> Int32:
    """Nonzero exactly when one of the word's two 16-bit halves is zero."""
    return (word - Int32(0x00010001)) & (word ^ Int32(-1)) & Int32(-0x7FFF8000)


@dsl_user_op
def _st_dsmem_v4(smem_addr: Int32, cta_rank: Int32, w0, w1, w2, w3, *, loc=None, ip=None) -> None:
    """Store four 32-bit words at this CTA's shared address ``smem_addr`` in cluster CTA ``cta_rank``."""
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip), Int32(cta_rank).ir_value(loc=loc, ip=ip)]
        + [Int32(w).ir_value(loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
        "{\n\t.reg .b32 ra;\n\tmapa.shared::cluster.u32 ra, $0, $1;\n\t"
        "st.shared::cluster.v4.b32 [ra], {$2, $3, $4, $5};\n\t}",
        "r,r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cluster_arrive_relaxed(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "barrier.cluster.arrive.relaxed.aligned;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cluster_wait(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "barrier.cluster.wait.aligned;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class PdlRelayKernel:
    """One warp that releases its programmatic dependents at entry and exits: between the MegaMoE main kernel (which
    releases at its tail) and the fold, so the fold's dependency wait covers this grid, not the main kernel's tail."""

    @cute.jit
    def __call__(self, anchor: cute.Tensor, stream) -> None:
        # `anchor`: an unused GPU tensor, from which the TVM-FFI entry takes the caller's device and stream
        self.kernel().launch(grid=[1, 1, 1], block=[32, 1, 1], stream=stream, use_pdl=True)

    @cute.kernel
    def kernel(self) -> None:
        griddepcontrol_launch_dependents()


PdlRelayKernel.kernel.set_name_prefix(
    PdlRelayKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class MhcPolledFoldKernel(MhcPostCollapseNormKernel):
    """Polled top-k reduce, shared add and ``MhcPostCollapseNormKernel(vectors=order_vectors)`` for ``M`` rows, one
    4-CTA cluster per row; ``rows_addr`` is the combine plane (inverted BF16 bits, zero = not arrived, cleared here)."""

    def __init__(
        self,
        *,
        hidden: int,
        norm_eps: float,
        use_pdl: bool,
        top_k: int,
        num_experts: int,
        order_vectors: int,
        quant: str | None = "mxfp8",
        close: bool = False,
    ):
        if order_vectors not in (1, 2, 4):
            raise ValueError(f"order_vectors must be 1, 2 or 4, got {order_vectors}")
        if hidden % (VEC * CTAS * 32) or hidden // VEC > 1024:
            raise ValueError(
                f"unsupported hidden size {hidden} (the row's vectors must split into 4 CTAs of warps)"
            )
        if quant not in (None, "mxfp8"):
            raise ValueError("the fold writes BF16 h and optionally its MXFP8 copy")
        if close and quant is not None:
            raise ValueError("the close form writes only the collapsed BF16 rows")
        self.close = close
        self.cluster_ctas = 1 if close else CTAS  # (the close shares nothing between a row's CTAs)
        super().__init__(
            hidden=hidden,
            norm_eps=norm_eps,
            use_pdl=use_pdl,
            post_update=True,
            quant=quant,
            l2_residual=True,
            vectors=order_vectors,
        )
        if not 0 < top_k <= 32:
            raise ValueError(f"unsupported top_k {top_k}")
        self.moe_cells = (top_k, num_experts)
        self.order_vectors = order_vectors
        self.vecs = hidden // VEC  # 640 vectors per row
        self.threads_cta = self.vecs // CTAS  # 160
        self.warps_cta = self.threads_cta // 32  # 5

    @cute.jit
    def _poll_routed(self, tok, vi, rows_addr: Int64, ids_addr: Int64) -> list:
        """Routed sum of vector ``vi`` from the combine plane with the polled reduce's arithmetic; clears the cells."""
        H = self.hidden
        top_k, num_experts = self.moe_cells
        cell = [
            rows_addr + ((Int64(tok) * top_k + k) * H + Int64(vi) * VEC) * 2 for k in range(top_k)
        ]
        got = cute.make_rmem_tensor(cute.make_layout((top_k, 4), stride=(4, 1)), Int32)
        for c in cutlass.range_constexpr(top_k):
            w0, w1, w2, w3 = _ld_relaxed_sys_v4(cell[c])
            got[c, 0] = w0
            got[c, 1] = w1
            got[c, 2] = w2
            got[c, 3] = w3
        lane = cute.arch.thread_idx()[0] % 32
        lane_valid = cutlass.Boolean(False)
        if lane < top_k:
            route = _ld_relaxed_s32(ids_addr + (Int64(tok) * top_k + Int64(lane)) * 4)
            lane_valid = cutlass.Uint32(route) < cutlass.Uint32(num_experts)
        valid = Int32(cute.arch.vote_ballot_sync(lane_valid))
        for c in cutlass.range_constexpr(top_k):
            if (valid >> Int32(c)) & Int32(1) == Int32(0):
                for i in cutlass.range_constexpr(4):
                    got[c, i] = Int32(-1)
        stale = Int32(0)
        for c in cutlass.range_constexpr(top_k):
            for i in cutlass.range_constexpr(4):
                stale = stale | _zero_half(got[c, i])
        while stale != Int32(0):
            _nanosleep(128)
            for c in cutlass.range_constexpr(top_k):
                pending = (
                    _zero_half(got[c, 0])
                    | _zero_half(got[c, 1])
                    | _zero_half(got[c, 2])
                    | _zero_half(got[c, 3])
                )
                if pending != Int32(0):
                    w0, w1, w2, w3 = _ld_relaxed_sys_v4(cell[c])
                    got[c, 0] = w0
                    got[c, 1] = w1
                    got[c, 2] = w2
                    got[c, 3] = w3
            stale = Int32(0)
            for c in cutlass.range_constexpr(top_k):
                for i in cutlass.range_constexpr(4):
                    stale = stale | _zero_half(got[c, i])
        acc = [Float32(0.0)] * VEC
        for k in cutlass.range_constexpr(top_k):
            score = Float32(1.0)
            if (valid >> Int32(k)) & Int32(1) == Int32(0):
                score = Float32(0.0)
            for p in cutlass.range_constexpr(VEC // 2):
                word = got[k, p] ^ Int32(-1)
                acc[2 * p], acc[2 * p + 1] = cute.arch.fma_packed_f32x2(
                    (bf16x2_lo(word), bf16x2_hi(word)), (score, score), (acc[2 * p], acc[2 * p + 1])
                )
        routed = [pack_bf16x2(acc[2 * p], acc[2 * p + 1]) for p in range(VEC // 2)]
        for c in cutlass.range_constexpr(top_k):
            if (valid >> Int32(c)) & Int32(1) != Int32(0):
                _st_v4(cell[c], Int32(0), Int32(0), Int32(0), Int32(0))
        return routed

    def _smem_bytes(self) -> int:
        if self.close:
            return 0
        # li of the whole row (CTAS x threads x 16 B) + the served partition's warp sums, each 16-byte aligned
        return CTAS * self.threads_cta * 16 + 16 + (self.vecs // self.order_vectors // 32) * 4 + 16

    @cute.jit
    def __call__(
        self,
        gX: cute.Tensor,
        gRes: cute.Tensor,
        gPost: cute.Tensor,
        gComb: cute.Tensor,
        gPre: cute.Tensor,
        gW: cute.Tensor,
        gResOut: cute.Tensor,
        gOut: cute.Tensor,
        q_addr: Int64,
        sf_addr: Int64,
        rows_addr: Int64,
        ids_addr: Int64,
        stream,
    ) -> None:
        m = cute.size(gRes, mode=[0])
        self.fold_kernel(
            gX, gRes, gPost, gComb, gPre, gW, gResOut, gOut, q_addr, sf_addr, rows_addr, ids_addr
        ).launch(
            grid=[m * CTAS, 1, 1],
            block=[self.threads_cta, 1, 1],
            cluster=[self.cluster_ctas, 1, 1],
            smem=self._smem_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
            max_number_threads=[self.threads_cta, 1, 1],
            min_blocks_per_mp=MIN_CTAS_PER_SM,
        )

    @cute.kernel
    def fold_kernel(
        self,
        gX: cute.Tensor,
        gRes: cute.Tensor,
        gPost: cute.Tensor,
        gComb: cute.Tensor,
        gPre: cute.Tensor,
        gW: cute.Tensor,
        gResOut: cute.Tensor,
        gOut: cute.Tensor,
        q_addr: Int64,
        sf_addr: Int64,
        rows_addr: Int64,
        ids_addr: Int64,
    ) -> None:
        H = self.hidden
        TC: cutlass.Constexpr = self.threads_cta
        V: cutlass.Constexpr = self.order_vectors
        G: cutlass.Constexpr = CTAS // self.order_vectors  # served threads per CTA thread index
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        tok = bid // CTAS
        me = bid % CTAS  # the CTA's rank in its cluster
        vi = me * TC + tidx
        warp = tidx // 32
        lane = tidx % 32

        if const_expr(self.use_pdl and not self.close):
            # The dependents wait for this grid before they read its outputs (the close's reader launches at its end).
            griddepcontrol_launch_dependents()
        if const_expr(not self.close):
            # Every CTA of the cluster has started before any writes into its shared memory (waited on before the push).
            _cluster_arrive_relaxed()
            smem = SmemAllocator()
            s_li = smem.allocate(CTAS * TC * 16, 16).toint()
            red = smem.allocate_tensor(
                Float32, cute.make_layout((G * self.warps_cta,)), byte_alignment=16
            )

        # The residual (the FFN-entry boundary's, complete before the MegaMoE kernel passed its wait; first to evict).
        row = Int64(tok) * (HC * H)
        first = l2_policy("evict_first")
        rbase = gRes.iterator.toint() + (row + Int64(vi) * VEC) * 2
        r = [ldg_v4_u32_l2(rbase + j * H * 2, first) for j in range(HC)]

        # The polled reduce of this vector's cells (self-validating: no dependency wait needed).
        routed = self._poll_routed(tok, vi, rows_addr, ids_addr)

        # The event-joined side streams' outputs: the shared expert's rows and the coefficients.
        if const_expr(self.use_pdl):
            griddepcontrol_wait()
        pre = _ldg_coherent_v4_f32(gPre.iterator.toint() + Int64(tok) * 16)
        post = _ldg_coherent_v4_f32(gPost.iterator.toint() + Int64(tok) * 16)
        comb = [
            _ldg_coherent_v4_f32(gComb.iterator.toint() + Int64(tok) * 64 + k * 16)
            for k in range(HC)
        ]
        shared = _ldg_coherent_v4_u32(gX.iterator.toint() + (Int64(tok) * H + Int64(vi) * VEC) * 2)
        x = []
        for p in cutlass.range_constexpr(VEC // 2):
            # torch.add(routed, shared): one IEEE add of the two BF16 values in FP32, one rounding
            lo = _add(bf16x2_lo(routed[p]), bf16x2_lo(shared[p]))
            hi = _add(bf16x2_hi(routed[p]), bf16x2_hi(shared[p]))
            x.append(pack_bf16x2(lo, hi))

        # Post update stream by stream (FP32 then BF16), stored; li = sum_j pre[j] * new_r[j] (FP32 then BF16).
        if const_expr(not self.close):
            last = l2_policy("evict_last")
        rf = [[bf16x2_lo(r[k][p]) for p in range(VEC // 2)] for k in range(HC)]
        rh = [[bf16x2_hi(r[k][p]) for p in range(VEC // 2)] for k in range(HC)]
        acc = [Float32(0.0)] * VEC
        for j in cutlass.range_constexpr(HC):
            words = []
            for p in cutlass.range_constexpr(VEC // 2):
                lo_x = bf16x2_lo(x[p])
                hi_x = bf16x2_hi(x[p])
                a_lo = _mul(post[j], lo_x)
                a_hi = _mul(post[j], hi_x)
                for k in cutlass.range_constexpr(HC):
                    a_lo = _fma(comb[k][j], rf[k][p], a_lo)
                    a_hi = _fma(comb[k][j], rh[k][p], a_hi)
                words.append(pack_bf16x2(a_lo, a_hi))
            if const_expr(not self.close):
                stg_v4_u32_l2(
                    gResOut.iterator.toint() + (row + j * H + Int64(vi) * VEC) * 2, words, last
                )
            for p in cutlass.range_constexpr(VEC // 2):
                for h in cutlass.range_constexpr(2):
                    vf = bf16x2_lo(words[p]) if h == 0 else bf16x2_hi(words[p])
                    if const_expr(j == 0):
                        acc[2 * p + h] = _mul(pre[0], vf)
                    else:
                        if const_expr(self.close):
                            # hc_collapse: the product rounded, then added (no contraction)
                            acc[2 * p + h] = _add(acc[2 * p + h], _mul(pre[j], vf))
                        else:
                            acc[2 * p + h] = _fma(pre[j], vf, acc[2 * p + h])
        li = [pack_bf16x2(acc[2 * p], acc[2 * p + 1]) for p in range(VEC // 2)]
        if const_expr(self.close):
            stg_v4_u32(gOut.iterator.toint() + (Int64(tok) * H + Int64(vi) * VEC) * 2, li)
        else:
            # The row's li into every CTA of the cluster: slot [me][tidx].
            slot = s_li + (me * TC + tidx) * 16
            _cluster_wait()
            for c in cutlass.range_constexpr(CTAS):
                _st_dsmem_v4(slot, Int32(c), li[0], li[1], li[2], li[3])
            w = ldg_v4_u32(
                gW.iterator.toint() + Int64(vi) * VEC * 2
            )  # the norm weight, under the barrier
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

            # The served partition: thread u = tidx + TC * g sums vectors u + i * (640 / V), i.e. li[g + i * G][tidx].
            for g in cutlass.range_constexpr(G):
                sum_sq = Float32(0.0)
                for i in cutlass.range_constexpr(V):
                    lw = lds_v4_u32(s_li + ((g + i * G) * TC + tidx) * 16)
                    for p in cutlass.range_constexpr(VEC // 2):
                        for h in cutlass.range_constexpr(2):
                            lf = bf16x2_lo(lw[p]) if h == 0 else bf16x2_hi(lw[p])
                            sum_sq = _fma(lf, lf, sum_sq)
                sum_sq = cute.arch.warp_reduction_sum(sum_sq)
                if lane == 0:
                    red[g * self.warps_cta + warp] = sum_sq
            cute.arch.sync_threads()
            total = Float32(0.0)
            for wi in cutlass.range_constexpr(G * self.warps_cta):
                total = total + red[wi]
            rstd = cute.math.rsqrt(total / Float32(H) + Float32(self.norm_eps))

            out_bf = cute.make_rmem_tensor(cute.make_layout((VEC,)), BFloat16)
            for p in cutlass.range_constexpr(VEC // 2):
                for h in cutlass.range_constexpr(2):
                    lf = bf16x2_lo(li[p]) if h == 0 else bf16x2_hi(li[p])
                    wf = bf16x2_lo(w[p]) if h == 0 else bf16x2_hi(w[p])
                    out_bf[2 * p + h] = _mul(_mul(lf, rstd), wf).to(BFloat16)
            o_words = cute.recast_tensor(out_bf, Int32)
            stg_v4_u32(
                gOut.iterator.toint() + (Int64(tok) * H + Int64(vi) * VEC) * 2,
                [o_words[p] for p in range(VEC // 2)],
            )
            if const_expr(self.quant == "mxfp8"):
                self._store_mxfp8(cute.size(gRes, mode=[0]), tok, vi, out_bf, q_addr, sf_addr)


MhcPolledFoldKernel.fold_kernel.set_name_prefix(
    MhcPolledFoldKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
