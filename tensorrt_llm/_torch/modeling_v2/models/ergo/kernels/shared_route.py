# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TEP8 shared-expert down projection with top-8 routing in one SM103 launch.

The first 64 CTAs run the shared-down projection of `ErgoSmallProjectionKernel`. Each later CTA
routes one token per warp from the joint projection's FP32 logits with `_ReplicaRouter`'s arithmetic
(the Triton router's bits): global expert ids and renormalized weights. The routing hides behind
the projection; the balancer that follows stays a light grid, so the cooperative expert launch
after it can become resident early. Given a `ready` counter, each routing CTA release-adds one
to it, and the balancer starts before the shared-down CTAs end.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.experimental.cuda import TensorMap

from .replica_router import (
    _NET8,
    EXPERTS,
    LOG2E,
    TOP_K,
    _sigmoid,
    _sum_top8,
    add_rn,
    bits_f32,
    ce64,
    div_rn,
    eq_i32,
    ex2_approx,
    griddep_wait,
    ld_g_cg_v4b32,
    ld_g_nc_v4b32,
    lt_i32,
    max_f32,
    mk_key,
    mul_rn,
    neg_f32,
    pop_keys,
    red_release_add_global,
    round64,
    sel_i32,
    shfl_idx_f32,
    shfl_idx_i32,
    shfl_xor_f32,
    st_g_f32,
    st_g_s32,
)
from .small_projection_kernel import OUTPUT_WIDTH, SHARED, TILE_M, ErgoSmallProjectionKernel

#: Token warps per routing CTA (the projection CTAs' 192 threads).
ROUTE_WARPS = 6
_THREADS = 32 * ROUTE_WARPS


class ErgoSharedRouteKernel(ErgoSmallProjectionKernel):
    """Shared-down projection CTAs, then routing CTAs of one token per warp."""

    def __init__(self, rows: int) -> None:
        super().__init__(True, rows, SHARED)
        self.route_ctas = (rows + ROUTE_WARPS - 1) // ROUTE_WARPS

    @cute.jit
    def __call__(
        self,
        x: Int64,
        weight: Int64,
        out: Int64,
        logits: Int64,
        bias: Int64,
        ids: Int64,
        wts: Int64,
        ready: Int64,
        scale: Float32,
        stream: cuda.CUstream,
    ) -> None:
        x_map = self._tensor_map(x, self.rows, self.tile_n)
        weight_map = self._tensor_map(weight, OUTPUT_WIDTH, TILE_M)
        self.route_kernel(x_map, weight_map, out, logits, bias, ids, wts, ready, scale).launch(
            grid=(self.tiles + self.route_ctas, 1, 1),
            block=(_THREADS, 1, 1),
            smem=self.smem_bytes,
            stream=stream,
            use_pdl=self.enable_pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def route_kernel(
        self,
        x_map: cutlass.GridConstant[TensorMap],
        weight_map: cutlass.GridConstant[TensorMap],
        out: Int64,
        logits: Int64,
        bias: Int64,
        ids: Int64,
        wts: Int64,
        ready: Int64,
        scale: Float32,
    ) -> None:
        bid, _, _ = cute.arch.block_idx()
        if ready != Int64(0):
            # The balancer that follows waits for `ready`, not for this grid: let it start now.
            cute.arch.griddepcontrol_launch_dependents()
        # Projection CTAs first: they stream weights before the wait and set the launch's length.
        if Int32(bid) < Int32(self.tiles):
            self._project(
                x_map, weight_map, weight_map, out, Int64(0), Int64(0), Int64(0), Int32(bid)
            )
        else:
            self._route(Int32(bid) - Int32(self.tiles), logits, bias, ids, wts, ready, scale)

    @cute.jit
    def _route(
        self,
        cta: Int32,
        logits: Int64,
        bias: Int64,
        ids: Int64,
        wts: Int64,
        ready: Int64,
        scale: Float32,
    ) -> None:
        tid_, _, _ = cute.arch.thread_idx()
        tid = Int32(tid_)
        w = tid // 32
        lane = tid % 32
        zero = Int32(0)
        # Router biases do not depend on the previous grid.
        b0, b1, b2, b3 = ld_g_nc_v4b32(bias + Int64(32) * Int64(lane))
        b4, b5, b6, b7 = ld_g_nc_v4b32(bias + Int64(32) * Int64(lane) + 16)
        bw = [b0, b1, b2, b3, b4, b5, b6, b7]
        griddep_wait()

        # One token per warp: keys, lane sort, eight redux rounds, then the weights (_ReplicaRouter).
        t = cta * Int32(ROUTE_WARPS) + w
        valid = lt_i32(t, Int32(self.rows))
        tr = sel_i32(valid, t, zero)
        row = logits + Int64(4) * (Int64(tr) * EXPERTS + Int64(8 * lane))
        la = ld_g_cg_v4b32(row)
        lb = ld_g_cg_v4b32(row + 16)
        raw = list(la) + list(lb)
        keys = []
        for c in cutlass.range_constexpr(8):
            ranked = add_rn(_sigmoid(bits_f32(raw[c])), bits_f32(bw[c]))
            keys.append(mk_key(ranked, Int32(255 - c) - 8 * lane))
        for a_, b_ in _NET8:
            keys[a_], keys[b_] = ce64(keys[a_], keys[b_])
        mine = zero
        for r in cutlass.range_constexpr(TOP_K):
            ml, win = round64(keys[0])
            mine = sel_i32(eq_i32(lane, Int32(r)), Int32(255) - ml, mine)
            if const_expr(r < TOP_K - 1):
                keys = pop_keys(keys, win)
        src = mine // 8
        cc = mine % 8
        xk = shfl_idx_i32(raw[0], src)
        for c in cutlass.range_constexpr(1, 8):
            xk = sel_i32(eq_i32(cc, Int32(c)), shfl_idx_i32(raw[c], src), xk)
        logit = bits_f32(xk)
        my_p = _sigmoid(logit)
        psum = _sum_top8(my_p)
        if shfl_idx_f32(psum, 0) < Float32(1.1754943508222875e-38):
            peak = max_f32(logit, shfl_xor_f32(logit, 1))
            peak = max_f32(peak, shfl_xor_f32(peak, 2))
            peak = max_f32(peak, shfl_xor_f32(peak, 4))
            my_p = ex2_approx(mul_rn(add_rn(logit, neg_f32(peak)), Float32(LOG2E)))
            psum = _sum_top8(my_p)
        wv = mul_rn(div_rn(my_p, psum), scale)
        if (valid & lt_i32(lane, Int32(TOP_K))) != zero:
            st_g_s32(ids + Int64(4) * Int64(t * TOP_K + lane), mine)
            st_g_f32(wts + Int64(4) * Int64(t * TOP_K + lane), wv)
        if ready != Int64(0):
            # One release per routing CTA, after all of its warps stored their routes.
            cute.arch.sync_threads()
            if tid == zero:
                red_release_add_global(ready, Int32(1))


ErgoSharedRouteKernel.route_kernel.set_name_prefix(
    ErgoSharedRouteKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
