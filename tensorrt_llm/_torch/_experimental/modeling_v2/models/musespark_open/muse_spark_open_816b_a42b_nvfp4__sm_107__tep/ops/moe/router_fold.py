# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501, E741
"""Router-chain fold: the TEP8 router logits AND the routing method's top-8 selection and
weights of a 129..512-row decode call in ONE CuTe DSL kernel, bit for bit the served chain
(``ops/moe/router_gemm`` BF16x3 split-K GEMM -> ``_router_gemm_sum_kernel`` -> ``_full_routing_kernel``, TORCH_ORDER off).

Phase 1 (GEMM, unchanged): the served pre-wait build of ``Sm100BF16x3RouterGemm`` statement for statement -- the same grid
``(2 expert tiles, T row tiles, S = SMs // (2 T) K splits)``, the same K tiles per split, the same three BF16 terms and MMA
order -- so every CTA's ``[128 rows, 128 experts]`` partial is the served partial bit for bit; it is stored into the same
``[S, rows, 256]`` FP32 partials layout.
Phase 2 (row-tile barrier): after its stores each CTA arrives (fence.acq_rel + red.release.gpu) on its row tile's counter
and waits (ld.acquire.gpu) for the tile's 2 S arrivals. Every CTA of the call is resident at once (1 CTA per SM: the
512-column TMEM allocation; grid 2 T S <= SMs), so the wait completes. The last CTA to leave resets the counters.
Phase 3 (sum + routing): CTA c = 2 bid_k + bid_m of row tile n owns rows n*128 + c + j*2S. Thread e (< 256) loads the S
partials of (row, e) (ld.global.cg) and adds them in ``_router_gemm_sum_kernel``'s tree (Triton's tl.sum over the
power-of-two padded split axis at num_warps 4: in-thread pairwise over 8 repetitions, then the lane pair, then the
warp butterfly 2, 1; padded splits add +0.0), times the multiplier (mul.rn), stores the logit; then warp j routes row j
with ``pool_gather_route``'s served routing primitives (``_full_routing_kernel`` bits: sigmoid as Triton lowers it,
(ordered(score + bias), 255 - id) keys, 8 redux rounds) and the weight sum's tree of the routing kernel's launch
(num_warps 4: xor 1, 4, 2; num_warps 1 at >= 512 rows: xor 2, 1, 4), div.rn by sum + eps.
PDL: waits as the pre-wait build; TRIGGER 0 = implicit at exit, 1 = after the MMAs (the GEMM's own point), 2 = right
after the epilogue warps' dependency wait (early assign launch: the ring-buddy placement's first statement is its wait).
"""

from __future__ import annotations

import functools
import importlib
from typing import Optional

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.cute_dsl_kernels.blackwell import router_tcgen05 as _tcgen05
from tensorrt_llm._torch.cute_dsl_kernels.blackwell.cute_ptx_utils import simple_tma_copy

PKG = "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
_b3 = importlib.import_module(PKG + ".ops.moe.bf16x3_router_gemm")
_pg = importlib.import_module(PKG + ".ops.comm.pool_gather_route")
_pi = importlib.import_module(PKG + ".ops.comm.projection_inbox")
_decompose = _b3._decompose_fp32x2_to_3xbf16x2
_asm, _i64, _u32 = _pi._asm, _pi._i64, _pi._u32
_sigmoid, _route_key, _sort8, _top8_by_redux = (
    _pg._sigmoid,
    _pg._route_key,
    _pg._sort8,
    _pg._top8_by_redux,
)
_add_rn, _div_rn, _f32_bits, _lo32 = _pg._add_rn, _pg._div_rn, _pg._f32_bits, _pg._lo32
_shfl_xor_b32, _sel, _lt_u, _eq = _pg._shfl_xor_b32, _pg._sel, _pg._lt_u, _pg._eq
_ld_shared_b32, _st_shared_b32, _st_global_b32 = (
    _pg._ld_shared_b32,
    _pg._st_shared_b32,
    _pg._st_global_b32,
)
_ld_global_b32 = _pg._ld_global_b32

EXPERTS, HIDDEN, TOP_K, ROW_TILE = 256, 8192, 8, 128
#: counter words: [0, 32) arrivals per row tile, [16, 48) departures (byte 64..), then (stamps build) 64 B per CTA at byte 1024
CTR_WORDS = 256 + 16 * 256


@dsl_user_op
def _ld_cg_b32(address, *, loc=None, ip=None):
    return Uint32(
        _asm(T.i32(), [_i64(address, loc, ip)], "ld.global.cg.b32 $0, [$1];", "=r,l", loc, ip)
    )


@dsl_user_op
def _stamp_at(address, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(address, loc, ip)],
        "{\n.reg .u64 c;\nmov.u64 c, %globaltimer;\nst.global.u64 [$0], c;\n}",
        "l",
        loc,
        ip,
    )


@dsl_user_op
def _st_shared_f32(address, value, *, loc=None, ip=None):
    _asm(
        None,
        [Int32(address).ir_value(loc=loc, ip=ip), Float32(value).ir_value(loc=loc, ip=ip)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        loc,
        ip,
    )


@dsl_user_op
def _copy_s2g_v4(saddr, gaddr, *, loc=None, ip=None):
    """16 bytes shared -> global (ld.shared.v4 + st.global.v4)."""
    _asm(
        None,
        [Int32(saddr).ir_value(loc=loc, ip=ip), _i64(gaddr, loc, ip)],
        "{\n.reg .b32 a, b, c, d;\nld.shared.v4.b32 {a, b, c, d}, [$0];\nst.global.v4.b32 [$1], {a, b, c, d};\n}",
        "r,l",
        loc,
        ip,
    )


@dsl_user_op
def _ld_cg_v(address, n: int, *, loc=None, ip=None):
    """n (2 or 4) consecutive 32-bit words, ld.global.cg.v{n}."""
    if n == 1:
        return (_ld_cg_b32(address, loc=loc, ip=ip),)
    regs = ", ".join(f"${i}" for i in range(n))
    res = _asm(
        ir.Type.parse("!llvm.struct<(" + ",".join(["i32"] * n) + ")>"),
        [_i64(address, loc, ip)],
        f"ld.global.cg.v{n}.b32 {{{regs}}}, [${n}];",
        ",".join(["=r"] * n) + ",l",
        loc,
        ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _mul_rn(a, b, *, loc=None, ip=None):
    return Uint32(
        _asm(
            T.i32(),
            [_u32(a, loc, ip), _u32(b, loc, ip)],
            "{\n.reg .f32 x, y, z;\nmov.b32 x, $1;\nmov.b32 y, $2;\nmul.rn.f32 z, x, y;\nmov.b32 $0, z;\n}",
            "=r,r,r",
            loc,
            ip,
            side_effects=False,
        )
    )


@dsl_user_op
def _arrive(address, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(address, loc, ip)],
        "fence.acq_rel.gpu;\nred.release.gpu.global.add.u32 [$0], 1;",
        "l",
        loc,
        ip,
    )


@dsl_user_op
def _wait_ge(address, target, *, loc=None, ip=None):
    """Spin until the word at ``address`` (acquire, GPU scope) is >= ``target``; returns it."""
    return Uint32(
        _asm(
            T.i32(),
            [_i64(address, loc, ip), _u32(target, loc, ip)],
            "{\n.reg .pred p;\n.reg .b32 v;\nRFW${:uid}:\nld.acquire.gpu.global.u32 v, [$1];\n"
            "setp.lt.u32 p, v, $2;\n@p bra RFW${:uid};\nmov.b32 $0, v;\n}",
            "=r,l,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _depart(address, *, loc=None, ip=None):
    return Uint32(
        _asm(
            T.i32(),
            [_i64(address, loc, ip)],
            "atom.relaxed.gpu.global.add.u32 $0, [$1], 1;",
            "=r,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def _st_relaxed_b32(address, value, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(address, loc, ip), _u32(value, loc, ip)],
        "st.relaxed.gpu.global.b32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


def sum_plan(splits: int):
    """``_router_gemm_sum_kernel``'s addition tree (Triton tl.sum, axis 0 of [SP2, 4096 / SP2], num_warps 4), as nested
    pairs of split indices (an index >= splits is a padded +0.0). Measured bitwise at 256 / 264 / 384 / 448 / 512 rows."""
    sp2 = 1 << (splits - 1).bit_length()
    block = 4096 // sp2
    lanes_d0 = 32 // min(32, block // 4)
    warps_d0 = 4
    reps = sp2 // (lanes_d0 * warps_d0)
    assert reps >= 1 and (reps & (reps - 1)) == 0

    def pair(xs):
        while len(xs) > 1:
            xs = [(xs[i], xs[i + 1]) for i in range(0, len(xs), 2)]
        return xs[0]

    def bfly(xs):  # lane 0's value of an xor butterfly, offset n/2 first
        vals = list(xs)
        off = len(vals) // 2
        while off >= 1:
            vals = [(vals[i], vals[i ^ off]) for i in range(len(vals))]
            off //= 2
        return vals[0]

    per_w = []
    for w in range(warps_d0):
        per_l = [
            pair([l + lanes_d0 * (w + warps_d0 * i) for i in range(reps)]) for l in range(lanes_d0)
        ]
        per_w.append(bfly(per_l) if lanes_d0 > 1 else per_l[0])
    return bfly(per_w)


def _tree_eval(node, vals, nsplits):
    """Trace-time walk of ``sum_plan``: add.rn of the children, +0.0 for a padded split."""
    if isinstance(node, tuple):
        return _add_rn(_tree_eval(node[0], vals, nsplits), _tree_eval(node[1], vals, nsplits))
    return vals[node] if node < nsplits else Uint32(0)


class Sm100BF16x3RouterFold:
    def __init__(
        self, splits: int, trigger: int = 0, stamps: int = 0, epi: int = 1, vec: int = 0
    ) -> None:
        self.stamps = int(stamps)
        self.epi = int(
            epi
        )  # 0: the served per-element stores; 1: staged in shared memory, 16-byte stores
        jm = -(-ROW_TILE // (2 * int(splits)))
        # phase 3 words per thread: 4 when the rows' threads fit (64 per row) and the registers allow, else 2, else 1
        if vec == 0:
            vec = (
                4 if (64 * jm <= 320 and 4 * int(splits) <= 112) else (2 if 128 * jm <= 320 else 1)
            )
        self.vec = int(vec)
        self.cta_tile = (128, 128, 64)  # (BN rows, BM experts, BK)
        self.num_stages = 2
        self.num_warps = 10
        self.splits = int(splits)
        self.trigger = int(trigger)
        self.plan = sum_plan(self.splits)
        self.jmax = -(-ROW_TILE // (2 * self.splits))

    @cute.jit
    def _make_tma(self, tensor: cute.Tensor, BM: int, BK: int):
        op = cpasync.CopyBulkTensorTileG2SOp()
        swizzle_128B = cute.make_swizzle(3, 4, 3)
        elems = 128 * 8 // tensor.element_type.width
        slayout = cute.make_layout(
            (BM, (elems, BK // elems), self.num_stages), stride=(elems, (1, BM * elems), BM * BK)
        )
        slayout = cute.make_composed_layout(swizzle_128B, 0, slayout)
        return cpasync.make_tiled_tma_atom(op, tensor, slayout, (BM, BK))

    @cute.jit
    def __call__(
        self,
        X: cute.Tensor,
        W: cute.Tensor,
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
        BN, BM, BK = self.cta_tile
        W_tma = self._make_tma(W, BM, BK)
        X_tma = self._make_tma(X, BN, BK)
        grid_m = cute.ceil_div(W.shape[0], BM)
        grid_n = cute.ceil_div(X.shape[0], BN)
        self.kernel(X_tma, W_tma, parts, logits, sel, wts, bias, ctr, scale, eps).launch(
            grid=(grid_m, grid_n, self.splits),
            block=(self.num_warps * 32, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        X_tma: cpasync.TmaInfo,
        W_tma: cpasync.TmaInfo,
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
        bid_m, bid_n, bid_k = cute.arch.block_idx()
        split_k = self.splits
        warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_id = cute.arch.lane_idx()
        BN, BM, BK = self.cta_tile
        num_stages = self.num_stages
        N, K = X_tma.tma_tensor.shape
        M, _ = W_tma.tma_tensor.shape
        k_tiles = cute.ceil_div(K, BK)

        smem = cutlass.utils.SmemAllocator()
        sX = smem.allocate_tensor(
            BFloat16, X_tma.smem_layout.outer, byte_alignment=128, swizzle=X_tma.smem_layout.inner
        )
        sW = smem.allocate_tensor(
            Float32, W_tma.smem_layout.outer, byte_alignment=128, swizzle=W_tma.smem_layout.inner
        )
        sLg = smem.allocate_tensor(Uint32, cute.make_layout(self.jmax * EXPERTS), byte_alignment=16)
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

        # ---------------- phase 1: the served pre-wait BF16x3 GEMM ----------------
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
            if cutlass.const_expr(self.trigger == 2):
                cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(self.stamps != 0):
                if tid == 0:
                    _stamp_at(st_base + Int64(40))
            if warp_id == 0:
                cute.arch.mbarrier_wait(mma_mbar, 0)
            cute.arch.barrier(barrier_id=BAR_EPI, number_of_threads=128)
            _tcgen05.fence_after_thread_sync()
            if cutlass.const_expr(self.stamps != 0):
                if tid == 0:
                    _stamp_at(st_base + Int64(48))
            if cutlass.const_expr(self.trigger == 1):
                cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(self.epi == 0):
                WIDTH = 8
                for i in cutlass.range_constexpr(BN // WIDTH):
                    tcol = i * WIDTH
                    main_regs = cute.make_rmem_tensor(WIDTH, Float32)
                    res_regs = cute.make_rmem_tensor(WIDTH, Float32)
                    main_regs.store(_tcgen05.ld(warp_id * 32, tcol, "32x32b", WIDTH))
                    res_regs.store(_tcgen05.ld(warp_id * 32, BN + tcol, "32x32b", WIDTH))
                    _tcgen05.wait_ld()
                    for j in cutlass.range(WIDTH, vectorize=True):
                        main_regs[j] += res_regs[j]
                    w_row_idx = bid_m * BM + tid
                    for j in cutlass.range_constexpr(WIDTH):
                        x_row_idx = bid_n * BN + i * WIDTH + j
                        if x_row_idx < N and w_row_idx < M:
                            out[bid_k, x_row_idx, w_row_idx] = main_regs[j]
            else:
                # Staged: the same sums (main + res) into the free W stage buffer as [row][expert], then 16-byte stores
                # (one 512-byte row segment per warp instruction).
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
                        _st_shared_f32(
                            stage_base + Int32(((tcol + j) * BM + tid) * 4), main_regs[j]
                        )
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

        # ---------------- phase 2: the row tile's barrier ----------------
        C2 = 2 * self.splits
        ctr_base = ctr.iterator.toint()
        arrive_at = ctr_base + Int64(bid_n * 4)
        depart_at = ctr_base + Int64(64 + bid_n * 4)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.stamps != 0):
            if tid == 0:
                _stamp_at(st_base + Int64(8))
        if tid == 0:
            _arrive(arrive_at)
            _wait_ge(arrive_at, Uint32(C2))
        cute.arch.sync_threads()
        if cutlass.const_expr(self.stamps != 0):
            if tid == 0:
                _stamp_at(st_base + Int64(16))

        # ---------------- phase 3: split sum (served tree) + routing ----------------
        c = bid_k * 2 + bid_m
        row0 = bid_n * BN
        nr_tile = cutlass.min(N - row0, BN)
        parts_base = out.iterator.toint()
        logits_base = logits.iterator.toint()
        scale_bits = _f32_bits(scale)
        VEC = self.vec
        TPR = EXPERTS // VEC  # threads per row
        if tid < TPR * self.jmax:
            j = tid // TPR
            e0 = (tid % TPR) * VEC
            rl = c + j * C2
            rl_c = cutlass.min(rl, nr_tile - 1)
            grow = row0 + rl_c
            vals = []
            for s_ in cutlass.range_constexpr(self.splits):
                vals.append(_ld_cg_v(parts_base + Int64(((s_ * N + grow) * EXPERTS + e0) * 4), VEC))
            for v in cutlass.range_constexpr(VEC):
                lg = _mul_rn(_tree_eval(self.plan, [vv[v] for vv in vals], self.splits), scale_bits)
                _st_shared_b32(sLg.iterator + (j * EXPERTS + e0 + v), lg)
                if rl < nr_tile:
                    _st_global_b32(logits_base + Int64((grow * EXPERTS + e0 + v) * 4), lg)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.stamps != 0):
            if tid == 0:
                _stamp_at(st_base + Int64(24))
        if warp_id < self.jmax:
            j = warp_id
            rl = c + j * C2
            if rl < nr_tile:
                grow = row0 + rl
                bias_base = bias.iterator.toint()
                keys = []
                for k in cutlass.range_constexpr(TOP_K):
                    expert = 32 * k + lane_id
                    lgb = _ld_shared_b32(sLg.iterator + (j * EXPERTS + expert))
                    bb = _ld_global_b32(bias_base + Int64(expert * 4))
                    keys.append(_route_key(_sigmoid(lgb), bb, Uint32(255) - Uint32(expert)))
                picks, _w = _top8_by_redux([_sort8(keys)], lane_id)
                expert_id = (Uint32(255) - _lo32(picks[0])) & Uint32(255)
                score = _sigmoid(_ld_shared_b32(sLg.iterator + (j * EXPERTS) + expert_id))
                # num_warps 4 (< 512 rows): xor 1, 4, 2; num_warps 1 (>= 512 rows): xor 2, 1, 4
                a1 = _add_rn(score, _shfl_xor_b32(score, 1))
                a2 = _add_rn(a1, _shfl_xor_b32(a1, 4))
                t4 = _add_rn(a2, _shfl_xor_b32(a2, 2))
                b1 = _add_rn(score, _shfl_xor_b32(score, 2))
                b2 = _add_rn(b1, _shfl_xor_b32(b1, 1))
                t1 = _add_rn(b2, _shfl_xor_b32(b2, 4))
                total = _sel(_lt_u(Uint32(N), Uint32(512)), t4, t1)
                weight = _div_rn(score, _add_rn(total, _f32_bits(eps)))
                if lane_id < TOP_K:
                    off = Int64((grow * TOP_K + lane_id) * 4)
                    _st_global_b32(sel.iterator.toint() + off, expert_id)
                    _st_global_b32(wts.iterator.toint() + off, weight)
        # ---------------- leave: the last CTA of the tile resets its counters ----------------
        cute.arch.sync_threads()
        if cutlass.const_expr(self.stamps != 0):
            if tid == 0:
                _stamp_at(st_base + Int64(32))
        if tid == 0:
            old = _depart(depart_at)
            if old == Uint32(C2 - 1):
                _st_relaxed_b32(arrive_at, Uint32(0))
                _st_relaxed_b32(depart_at, Uint32(0))


@functools.lru_cache(maxsize=None)
def _compiled(splits: int, trigger: int, stamps: int = 0, epi: int = 1, vec: int = 0):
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
    k = Sm100BF16x3RouterFold(splits, trigger, stamps, epi, vec)
    return cute.compile(
        k,
        X,
        W,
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


_COUNTERS = {}


def counters(device) -> torch.Tensor:
    key = torch.device(device).index
    if key not in _COUNTERS:
        _COUNTERS[key] = torch.zeros(CTR_WORDS, dtype=torch.int32, device=device)
    return _COUNTERS[key]


def splits_for(rows: int, sms: int) -> int:
    return sms // (2 * -(-rows // ROW_TILE))


def _router_fold_served(
    x: torch.Tensor,
    w: torch.Tensor,
    scale: float,
    bias: torch.Tensor,
    eps: float,
    trigger: int = 0,
    sms: Optional[int] = None,
    out=None,
    stamps: int = 0,
    epi: int = 1,
    vec: int = 0,
):
    """(logits [rows, 256] FP32, selected [rows, 8] int32, weights [rows, 8] FP32), bitwise the served chain."""
    rows = x.shape[0]
    sms = sms or torch.cuda.get_device_properties(x.device).multi_processor_count
    S = splits_for(rows, sms)
    parts = torch.empty((S, rows, EXPERTS), device=x.device, dtype=torch.float32)
    if out is None:
        out = (
            torch.empty((rows, EXPERTS), device=x.device, dtype=torch.float32),
            torch.empty((rows, TOP_K), device=x.device, dtype=torch.int32),
            torch.empty((rows, TOP_K), device=x.device, dtype=torch.float32),
        )
    lg, sl, wt = out
    _compiled(S, int(trigger), int(stamps), int(epi), int(vec))(
        x, w, parts, lg, sl, wt, bias, counters(x.device), Float32(scale), Float32(eps)
    )
    return lg, sl, wt


#: ``MUSESPARK_OPEN_LOWMOE_FOLDX=1`` (default off) runs the fold as two kernels (``ops/moe/router_fold_x``: A = phase 1
#: statement for statement, exits after its partial stores; B = phase 3 statement for statement as a PDL dependent of A), bit for bit
#: this fold, so the fold's 2 T S SMs are released before its barrier + sum + routing tail (the side-stream pool GEMM can start
#: earlier). Only the trigger-0 form is replaced (other triggers / stamps keep the fold).
import os as _os  # noqa: E402

_FOLDX = _os.environ.get("MUSESPARK_OPEN_LOWMOE_FOLDX", "0") == "1"
_FOLDX_ATRIG = 0  # kernel A's dependents launch at its exit
_foldx_mod = None
_foldx_reported = set()


def router_fold(
    x: torch.Tensor,
    w: torch.Tensor,
    scale: float,
    bias: torch.Tensor,
    eps: float,
    trigger: int = 0,
    sms: Optional[int] = None,
    out=None,
    stamps: int = 0,
    epi: int = 1,
    vec: int = 0,
):
    """(logits [rows, 256] FP32, selected [rows, 8] int32, weights [rows, 8] FP32), bitwise the served chain."""
    global _foldx_mod
    if _FOLDX and trigger == 0 and stamps == 0 and epi == 1:
        if _foldx_mod is None:
            _foldx_mod = importlib.import_module(PKG + ".ops.moe.router_fold_x")
        rows = int(x.shape[0])
        if rows not in _foldx_reported:
            _foldx_reported.add(rows)
            from tensorrt_llm.logger import logger

            logger.info(f"[musespark_open] LOWMOE_FOLDX router_fold: {rows}-row call runs A -> B")
        return _foldx_mod.router_fold_x(
            x, w, scale, bias, eps, a_trigger=_FOLDX_ATRIG, sms=sms, out=out
        )
    return _router_fold_served(x, w, scale, bias, eps, trigger, sms, out, stamps, epi, vec)
