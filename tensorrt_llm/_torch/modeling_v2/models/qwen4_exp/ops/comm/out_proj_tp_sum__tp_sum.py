# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused decode output projection and 4-rank TP sum in one CuTe DSL launch: `low_m_bf16_mm`
(`dense_bf16_gemm_warp_splitk`) with `lamport_tp_sum`'s IPC publish, poll and fp32 rank-order sum
in the reduce warp's epilogue.

At Qwen4-35B-A3B tp4 / tep4 (`hidden = 2048, k_in = 1024`), every decode step runs 43 output
projections (`10` trunk attention `L.o`, `30` trunk GDN `L.out`, `3` MTP `M.o`) through
`low_m_bf16_mm` and immediately sums each `[rows, 2048]` bf16 partial across the 4 TP ranks with
`core.tp_sum` (`lamport_tp_sum`): 43 extra kernel launches and 43 local HBM write/read round trips
per step. At `(2048, 1024)`, `low_m_bf16_mm` dispatches to FlashInfer's `CpAsyncWarpSplitKKernel`
with `(output_tile=16, token_tile=8)` at `rows = 1..8` (`grid = (128, 1, 1)`) and
`(output_tile=32, token_tile=8)` at `rows = 9..16` (`grid = (64, 2, 1)`): 128 CTAs in both regimes,
within `SMs - 4` on GB300 so every CTA is simultaneously resident on every rank and owns a disjoint
`(token_tile, output_tile)` output slice across all 4 ranks.

Arithmetic, per lane: identical to `low_m_bf16_mm` followed by `lamport_tp_sum` / `mnnvl_tp_sum`.
The GEMM body (`cp.async` + `mma.sync` + 4-warp split-K `partials` sum) is unchanged; the reduce
warp (`compute_warp_base`) rounds its fp32 accumulator to bf16 in shared memory (`xtile`), reads
16-byte (`v4.b32` = 8 bf16 lanes) vectors with -0.0 sanitized to +0.0, publishes them to the 3
peers' rotating IPC slot buffers, polls its own buffer for the peers' vectors, adds rank `0..3` in
fp32 starting from `+0.0`, rounds once to bf16, restores the `-0.0` marker in its 3 peer slots and
stores `v4.b32` directly to `out` (never writing the unsummed partial to HBM).

Counters and slots: dedicated CUDA IPC buffers (`3 * 4 * buf_rows * hidden * 2` bytes, 0.75 MiB per
rank at `16 x 2048`) and per-`(8-row block, 16-column block)` int32 slot counters, separate from
`lamport_tp_sum`'s buffers and counters so mixed calls never alias. Because every launch covers all
`hidden` columns of rows `0 .. rows - 1`, every 16-column sub-block of an active 8-row block steps
its counter together regardless of whether `output_tile` is 16 or 32 or `token_tile` is 8 or 16.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import warp
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims
from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as _fw

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.archs import SERVED_ARCHS

from ..gemm import low_m_bf16_mm__decode as _lowm
from .lamport_tp_sum__tp_sum import (
    _SENTINEL_U32,
    _SENTINEL_WORD,
    _SPARE_SMS,
    _SPIN_LIMIT,
    SLOTS,
    WORLD,
    _add,
    _asm,
    _ld_b32_volatile,
    _offset,
    _pack_bf16x2,
    _publish,
    _sanitize,
    _st_v4,
    _st_v4_volatile,
    _struct,
    _unpack,
    _unpack_bf16x2,
    _v,
    reference,
)

__all__ = [
    "MAX_ROWS",
    "OutProjTpSum",
    "OutProjTpSumOp",
    "build",
    "check_operands",
    "fused_tactic",
    "out_proj_tp_sum",
    "reachable_rows",
    "reference",
    "self_check",
]

#: Rows up to which `low_m_bf16_mm` serves `(2048, 1024)` on the warp split-K kernel (4 requests at
#: MTP-3 verify).
MAX_ROWS = 16


def _epilogue_smem_bytes(tactic: _fw.WarpSplitKTactic) -> int:
    return tactic.output_tile * tactic.token_tile * 2 + 64


def fused_tactic(rows: int, n_out: int, k_in: int, sms: int) -> _fw.WarpSplitKTactic | None:
    """The FlashInfer warp split-K tactic `low_m_bf16_mm` picks for `[rows, k_in] x [k_in, n_out]`
    when every CTA fits one resident wave (`ctas <= sms - _SPARE_SMS`), else None."""
    if not 1 <= rows <= MAX_ROWS or n_out <= 0 or k_in <= 0:
        return None
    p = _lowm.plan(rows, n_out, k_in)
    if p.kind != "warp":
        return None
    tactic = _fw.WarpSplitKTactic(*p.tactic)
    if tactic.output_tile not in (16, 32) or tactic.token_tile not in (8, 16):
        return None
    if n_out % tactic.output_tile != 0:
        return None
    ctas = (n_out // tactic.output_tile) * ((rows + tactic.token_tile - 1) // tactic.token_tile)
    if ctas > int(sms) - _SPARE_SMS:
        return None
    total_smem = _fw._smem_bytes(tactic) + _epilogue_smem_bytes(tactic) + _fw._CTA_RESERVED_SMEM
    if total_smem > _fw._SM_SMEM_BYTES:
        return None
    return tactic


def reachable_rows(
    hidden: int, k_ins: int | Sequence[int], sms: int, max_rows: int = MAX_ROWS
) -> dict[int, tuple[int, ...]]:
    """Row counts `1..max_rows` that `fused_tactic` serves per `k_in` on a device of `sms` SMs."""
    ks = (int(k_ins),) if isinstance(k_ins, int) else tuple(sorted({int(k) for k in k_ins}))
    limit = min(int(max_rows), MAX_ROWS)
    out: dict[int, tuple[int, ...]] = {}
    for k_in in ks:
        served = tuple(
            r for r in range(1, limit + 1) if fused_tactic(r, hidden, k_in, sms) is not None
        )
        if served:
            out[k_in] = served
    return out


# ---------------------------------------------------------------------------- inline PTX ---
@dsl_user_op
def _st_next_slot_lanes(
    addr: Int64, slot: Int32, lane_idx: Int32, active_lanes: int, *, loc=None, ip=None
) -> None:
    """Lanes `0 .. active_lanes - 1` store `(slot + 1) mod SLOTS` at `addr + lane_idx * 4`."""
    _asm(
        None,
        [_v(addr, loc, ip), _v(slot, loc, ip), _v(lane_idx, loc, ip)],
        "{\n.reg .pred p, q;\n.reg .b32 n;\n.reg .b64 a;\n"
        f"add.s32 n, $1, 1;\nsetp.ge.s32 q, n, {SLOTS};\n@q mov.b32 n, 0;\n"
        f"setp.lt.u32 p, $2, {int(active_lanes)};\n"
        "mad.wide.u32 a, $2, 4, $0;\n"
        "@p st.volatile.global.b32 [a], n;\n}\n",
        "l,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _ld_smem_v4(smem_ptr, *, loc=None, ip=None):
    res = _asm(
        _struct(4, T.i32()),
        [smem_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
    )
    return _unpack(res, 4, Int32, T.i32(), loc, ip)


@dsl_user_op
def _poll3(a0: Int64, a1: Int64, a2: Int64, iter_id: int, *, loc=None, ip=None):
    """Spin until the three 16-byte vectors at `a0 / a1 / a2` hold no `-0.0` marker in any 32-bit
    word's high bf16 lane; trap after `_SPIN_LIMIT` spins. Returns the 12 words."""
    lbl = f"OUT_PROJ_TP_SUM_POLL3_{int(iter_id)}"
    loads = "".join(
        f"ld.volatile.global.v4.b32 {{${4 * i}, ${4 * i + 1}, ${4 * i + 2}, ${4 * i + 3}}}, "
        f"[${12 + i}];\n"
        for i in range(3)
    )
    checks = []
    for g in range(3):
        w0 = 4 * g
        checks.append(f"and.b32 t, ${w0}, 0xFFFF0000;\nsetp.eq.u32 p{g}, t, 0x80000000;\n")
        for off in range(1, 4):
            checks.append(
                f"and.b32 t, ${w0 + off}, 0xFFFF0000;\nsetp.eq.or.u32 p{g}, t, 0x80000000, p{g};\n"
            )
    checks.append("or.pred p0, p0, p1;\nor.pred p0, p0, p2;\n")
    text = (
        "{\n.reg .pred p0, p1, p2, pt;\n.reg .b32 t;\n.reg .u32 sp;\n"
        "mov.u32 sp, 0;\n"
        f"{lbl}:\n" + loads + "".join(checks) + f"@!p0 bra {lbl}_DONE;\n"
        f"add.u32 sp, sp, 1;\nsetp.gt.u32 pt, sp, {_SPIN_LIMIT};\n@pt trap;\n"
        f"bra {lbl};\n{lbl}_DONE:\n}}\n"
    )
    res = _asm(
        _struct(12, T.i32()),
        [_v(a0, loc, ip), _v(a1, loc, ip), _v(a2, loc, ip)],
        text,
        ",".join(["=r"] * 12 + ["l"] * 3),
        loc,
        ip,
    )
    return _unpack(res, 12, Int32, T.i32(), loc, ip)


def _reduce_store_clean(k, local, bufs, slot, row, col, out_ptr, iter_id: int):
    """Poll the peers' 16-byte vectors, sum rank `0..3` in fp32 from `+0.0`, round once to bf16,
    restore the `-0.0` marker in the peers' vectors and store `v4.b32` to `out_ptr`."""
    peers = [p for p in range(k.world) if p != k.rank]
    addrs = [bufs[k.rank] + _offset(k, slot, p, row, col) for p in peers]
    got = _poll3(addrs[0], addrs[1], addrs[2], iter_id)
    words = {k.rank: list(local)}
    for i, p in enumerate(peers):
        words[p] = [got[4 * i + j] for j in range(4)]
    red = [Float32(0.0)] * 8
    for r in range(k.world):
        for j in range(4):
            v_lo, v_hi = _unpack_bf16x2(words[r][j])
            red[2 * j] = _add(red[2 * j], v_lo)
            red[2 * j + 1] = _add(red[2 * j + 1], v_hi)
    o = [_pack_bf16x2(red[2 * j], red[2 * j + 1]) for j in range(4)]
    s = Int32(_SENTINEL_WORD)
    for a in addrs:
        _st_v4_volatile(a, s, s, s, s)
    _st_v4(
        out_ptr + Int64(row) * Int64(k.hidden * 2) + Int64(col) * Int64(2), o[0], o[1], o[2], o[3]
    )


class _OutProjTpSumKernel(_fw.CpAsyncWarpSplitKKernel):
    """FlashInfer's warp split-K GEMM with the 4-rank Lamport TP sum in the reduce warp."""

    def __init__(self, tactic, use_pdl: bool, rank: int, hidden: int, buf_rows: int) -> None:
        super().__init__(tactic, use_pdl, False)
        assert self.output_tile in (16, 32) and hidden % self.output_tile == 0, (
            self.output_tile,
            hidden,
        )
        assert self.token_tile in (8, 16) and buf_rows % 8 == 0, (self.token_tile, buf_rows)
        assert 0 <= rank < WORLD, rank
        self.rank = int(rank)
        self.world = WORLD
        self.hidden = int(hidden)
        self.buf_rows = int(buf_rows)
        self.c16_cols = self.hidden // 16

    @cute.experimental.jit
    def __call__(
        self,
        weight,
        activation,
        out_ptr: cutlass.Int64,
        b0: cutlass.Int64,
        b1: cutlass.Int64,
        b2: cutlass.Int64,
        b3: cutlass.Int64,
        counters: cutlass.Int64,
        stream: _cuda.CUstream,
    ):
        sA_layout = _fw._make_smem_layout(
            weight.element_type, self.output_tile, self.k_tile, self.stages
        )
        sB_layout = _fw._make_smem_layout(
            activation.element_type, self.token_tile, self.k_tile, self.stages
        )
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(weight.element_type, cutlass.Float32, _fw._MMA_SHAPE),
            cute.make_layout((1, 1, _fw._COMPUTE_WARPS)),
            permutation_mnk=(self.output_tile, self.token_tile, self.k_tile),
        )
        self.kernel(
            weight,
            activation,
            sA_layout,
            sB_layout,
            tiled_mma,
            out_ptr,
            b0,
            b1,
            b2,
            b3,
            counters,
        ).launch(
            grid=(
                cute.ceil_div(weight.shape[0], self.output_tile),
                cute.ceil_div(activation.shape[0], self.token_tile),
                1,
            ),
            block=(self.threads, 1, 1),
            smem=cute.Int64(self.smem_bytes + self.output_tile * self.token_tile * 2 + 64),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        weight: cute.Tensor,
        activation: cute.Tensor,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        out_ptr: cutlass.Int64,
        b0: cutlass.Int64,
        b1: cutlass.Int64,
        b2: cutlass.Int64,
        b3: cutlass.Int64,
        counters: cutlass.Int64,
    ):
        # ---- FlashInfer's GEMM body, unchanged (`dense_bf16_gemm_warp_splitk.py`) ------------
        _COMPUTE_WARPS = _fw._COMPUTE_WARPS
        _A_LOADER_WARPS = _fw._A_LOADER_WARPS
        _MMA_SHAPE = _fw._MMA_SHAPE
        _MAILBOX_GROUP_VALUES = _fw._MAILBOX_GROUP_VALUES
        _MAILBOX_PADDED_GROUP_VALUES = _fw._MAILBOX_PADDED_GROUP_VALUES
        tidx, _, _ = cute.arch.thread_idx()
        output_tile_idx, token_tile_idx, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx % cute.arch.WARP_SIZE
        reuse_stages = cute.size(weight, mode=[1]) > self.stages * self.k_tile

        sA = cute_ext.allocate(
            weight.element_type, cute.AddressSpace.smem, sA_layout, alignment=1024
        )
        sB = cute_ext.allocate(
            activation.element_type, cute.AddressSpace.smem, sB_layout, alignment=1024
        )
        values_per_lane = self.output_tile * self.token_tile // cute.arch.WARP_SIZE
        partial_stride = (
            self.output_tile * self.token_tile // _MAILBOX_GROUP_VALUES
        ) * _MAILBOX_PADDED_GROUP_VALUES
        partials = cute_ext.allocate(
            cutlass.Float32,
            cute.AddressSpace.smem,
            cute.make_layout(_COMPUTE_WARPS * partial_stride),
            alignment=16,
        )
        bar_full_arr = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.stages), alignment=8
        )
        bar_empty_arr = cute_ext.allocate(
            cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(self.stages), alignment=8
        )
        # The reduced `[token_tile, output_tile]` bf16 tile for the Lamport TP sum epilogue.
        xtile = cute_ext.allocate(
            cutlass.BFloat16,
            cute.AddressSpace.smem,
            cute.make_layout(self.token_tile * self.output_tile),
            alignment=16,
        )
        bar_full = bar_full_arr.iterator
        bar_empty = bar_empty_arr.iterator

        k_tile_count = cute.size(weight, mode=[1]) // self.k_tile

        if warp_idx < _A_LOADER_WARPS:
            _fw._issue_weight_tile(
                sA,
                weight,
                tidx,
                output_tile_idx,
                0,
                0,
                cutlass.Int64(0),
                self.output_tile,
                self.k_tile,
                False,
            )
        if warp_idx == self.compute_warp_base:
            if lane_idx < self.stages:
                cute.arch.mbarrier_init(bar_full + lane_idx, self.load_threads)
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_init(bar_empty + lane_idx, _COMPUTE_WARPS)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if warp_idx < _A_LOADER_WARPS:
            weight_policy = _fw._l2_policy_evict_first()
            empty_phase = cutlass.Int32(1)
            prims.cp_async_mbarrier_arrive(bar_full.llvm_ptr, noinc=True)
            for k_tile in cutlass.range(1, k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                _fw._issue_weight_tile(
                    sA,
                    weight,
                    tidx,
                    output_tile_idx,
                    k_tile,
                    stage,
                    weight_policy,
                    self.output_tile,
                    self.k_tile,
                    True,
                )
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
        elif warp_idx < self.compute_warp_base:
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            b_loader_threads = self.b_loader_warps * 32
            local_tid = tidx - _A_LOADER_WARPS * 32
            copy_count = self.token_tile * self.k_tile // (8 * b_loader_threads)
            empty_phase = cutlass.Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                for copy_idx in cutlass.range_constexpr(copy_count):
                    linear = local_tid * 8 + copy_idx * b_loader_threads * 8
                    row = linear // self.k_tile
                    col = linear % self.k_tile
                    global_row = token_tile_idx * self.token_tile + row
                    if global_row < cute.size(activation, mode=[0]):
                        dst = (
                            sB.iterator.raw_ptr()
                            + stage * self.token_tile * self.k_tile
                            + row * self.k_tile
                            + (col ^ ((row % 8) * 8))
                        )
                        src = activation.iterator.raw_ptr() + activation.layout(
                            (global_row, k_tile * self.k_tile + col)
                        )
                        prims.cp_async_shared_global(dst, src, 16, "cg")
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
        else:
            mma_tid = tidx - self.compute_warp_base * cute.arch.WARP_SIZE
            compute_warp = warp_idx - self.compute_warp_base
            thr_mma = tiled_mma.get_slice(mma_tid)
            acc = cute.make_rmem_tensor(
                thr_mma.partition_shape_C((self.output_tile, self.token_tile)), cutlass.Float32
            )
            acc.fill(0.0)
            k_phases = self.k_tile // (_COMPUTE_WARPS * _MMA_SHAPE[2])
            m_iters = self.output_tile // _MMA_SHAPE[0]
            n_iters = self.token_tile // _MMA_SHAPE[1]
            a_offsets = tuple(
                tuple(
                    _fw._a_fragment_offset(lane_idx, compute_warp, m_iter, phase, self.k_tile)
                    for phase in range(k_phases)
                )
                for m_iter in range(m_iters)
            )
            b_offsets = tuple(
                tuple(
                    _fw._b_pair_offset(
                        lane_idx, compute_warp, n_iter, pair, self.token_tile, self.k_tile
                    )
                    for pair in range(k_phases // 2)
                )
                for n_iter in range(n_iters)
            )
            a_stage_elems = self.output_tile * self.k_tile
            b_stage_elems = self.token_tile * self.k_tile
            full_phase = cutlass.Int32(0)
            for k_tile in cutlass.range(k_tile_count, unroll_full=True):
                stage = k_tile % self.stages
                cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                a_base = stage * a_stage_elems
                b_base = stage * b_stage_elems
                a_registers = tuple(
                    tuple(
                        _fw._ldmatrix_x4(sA, a_base + a_offsets[m_iter][phase])
                        for phase in range(k_phases)
                    )
                    for m_iter in range(m_iters)
                )
                b_registers = tuple(
                    tuple(
                        _fw._ldmatrix_x4(sB, b_base + b_offsets[n_iter][pair])
                        for pair in range(k_phases // 2)
                    )
                    for n_iter in range(n_iters)
                )
                for phase in cutlass.range_constexpr(k_phases):
                    for n_iter in cutlass.range_constexpr(n_iters):
                        packed_b = b_registers[n_iter][phase // 2]
                        b_offset = (phase % 2) * 2
                        for m_iter in cutlass.range_constexpr(m_iters):
                            acc_base = (m_iter * n_iters + n_iter) * 4
                            result = prims.mma_sync(
                                llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 4),
                                shape=_MMA_SHAPE,
                                layout_a=prims.MMALayout.ROW,
                                layout_b=prims.MMALayout.COL,
                                operand_a=[
                                    a_registers[m_iter][phase][i].ir_value() for i in range(4)
                                ],
                                operand_b=[packed_b[b_offset + i].ir_value() for i in range(2)],
                                operand_c=[acc[acc_base + i].ir_value() for i in range(4)],
                                multiplicand_a_ptx_type=prims.MMAType.BF16,
                                multiplicand_b_ptx_type=prims.MMAType.BF16,
                            )
                            for i in cutlass.range_constexpr(4):
                                acc[acc_base + i] = cutlass.Float32(
                                    llvm.extractvalue(cutlass.Float32.mlir_type, result, [i])
                                )
                if const_expr(reuse_stages):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(bar_empty + stage)
                if stage == self.stages - 1:
                    full_phase = full_phase ^ 1
            for value in cutlass.range_constexpr(values_per_lane):
                atom = value % 4
                fragment = value // 4
                m_iter = fragment // n_iters
                n_iter = fragment % n_iters
                feature = lane_idx // 4 + 8 * (atom // 2) + m_iter * _MMA_SHAPE[0]
                token = 8 * n_iter + 2 * (lane_idx % 4) + atom % 2
                partials[
                    compute_warp * partial_stride
                    + _fw._partial_offset(feature, token, self.token_tile)
                ] = acc[value]
            prims.barrier_cta_sync(1, thread_count=_COMPUTE_WARPS * 32)

        # ---- Reduce warp: split-K sum, bf16 round in SMEM, Lamport 4-rank TP sum -------------
        if warp_idx == self.compute_warp_base:
            final_acc = cute.make_rmem_tensor(cute.make_layout(values_per_lane), cutlass.Float32)
            for value in cutlass.range_constexpr(values_per_lane):
                linear = value * cute.arch.WARP_SIZE + lane_idx
                feature = linear % self.output_tile
                token = linear // self.output_tile
                total = cutlass.Float32(0)
                for peer in cutlass.range_constexpr(_COMPUTE_WARPS):
                    total = (
                        total
                        + partials[
                            peer * partial_stride
                            + _fw._partial_offset(feature, token, self.token_tile)
                        ]
                    )
                final_acc[value] = total

            for value in cutlass.range_constexpr(values_per_lane):
                linear = value * cute.arch.WARP_SIZE + lane_idx
                xtile[linear] = final_acc[value].to(cutlass.BFloat16)
            cute.arch.sync_warp()

            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            num_rows = cute.size(activation, mode=[0])
            output_base = output_tile_idx * self.output_tile
            token_base = token_tile_idx * self.token_tile
            bufs = [b0, b1, b2, b3]

            r8_per_cta = self.token_tile // 8
            c16_per_cta = self.output_tile // 16
            r8_base = token_tile_idx * r8_per_cta
            c16_base = output_tile_idx * c16_per_cta

            slots = []
            for dr8 in cutlass.range_constexpr(r8_per_cta):
                r8 = r8_base + dr8
                s_val = cutlass.Int32(0)
                if r8 * 8 < num_rows:
                    cnt_addr = counters + cutlass.Int64(
                        r8 * self.c16_cols + c16_base
                    ) * cutlass.Int64(4)
                    s_val = _ld_b32_volatile(cnt_addr)
                slots.append(s_val)

            vecs_per_row = self.output_tile // 8
            total_vecs = self.token_tile * vecs_per_row
            vec_iters = (total_vecs + cute.arch.WARP_SIZE - 1) // cute.arch.WARP_SIZE

            local_vecs = []
            for vi in cutlass.range_constexpr(vec_iters):
                vec_idx = vi * cute.arch.WARP_SIZE + lane_idx
                safe_vec = vec_idx % total_vecs
                w = _ld_smem_v4(xtile.iterator + safe_vec * 8)
                local = [_sanitize(w[j]) for j in range(4)]
                local_vecs.append(local)
                if vec_idx < total_vecs:
                    token = vec_idx // vecs_per_row
                    vcol = (vec_idx % vecs_per_row) * 8
                    global_row = token_base + token
                    if global_row < num_rows:
                        slot = slots[0]
                        if const_expr(r8_per_cta > 1):
                            if token >= 8:
                                slot = slots[1]
                        _publish(self, local, bufs, slot, global_row, output_base + vcol)

            for vi in cutlass.range_constexpr(vec_iters):
                vec_idx = vi * cute.arch.WARP_SIZE + lane_idx
                local = local_vecs[vi]
                if vec_idx < total_vecs:
                    token = vec_idx // vecs_per_row
                    vcol = (vec_idx % vecs_per_row) * 8
                    global_row = token_base + token
                    if global_row < num_rows:
                        slot = slots[0]
                        if const_expr(r8_per_cta > 1):
                            if token >= 8:
                                slot = slots[1]
                        _reduce_store_clean(
                            self, local, bufs, slot, global_row, output_base + vcol, out_ptr, vi
                        )

            cute.arch.sync_warp()
            for dr8 in cutlass.range_constexpr(r8_per_cta):
                r8 = r8_base + dr8
                if r8 * 8 < num_rows:
                    cnt_addr = counters + cutlass.Int64(
                        r8 * self.c16_cols + c16_base
                    ) * cutlass.Int64(4)
                    _st_next_slot_lanes(cnt_addr, slots[dr8], lane_idx, c16_per_cta)


def _from_dlpack(tensor: torch.Tensor, *, dynamic_m: bool = False):
    return _fw._from_dlpack(tensor, dynamic_m=dynamic_m)


#: Compiled launches by `(device_index, rank, hidden, k_in, buf_rows, tactic, use_pdl)`; read by
#: the tests to verify zero compiles occur after `build`.
_COMPILED: dict = {}


def _compile(
    device_index: int,
    rank: int,
    hidden: int,
    k_in: int,
    buf_rows: int,
    tactic: _fw.WarpSplitKTactic,
    use_pdl: bool,
):
    key = (
        int(device_index),
        int(rank),
        int(hidden),
        int(k_in),
        int(buf_rows),
        tactic,
        bool(use_pdl),
    )
    fn = _COMPILED.get(key)
    if fn is None:
        with torch.cuda.device(device_index):
            z64 = cutlass.Int64(0)
            fn = cute_ext.compile(
                _OutProjTpSumKernel(tactic, use_pdl, rank, hidden, buf_rows),
                _from_dlpack(
                    torch.empty((hidden, k_in), device="cuda", dtype=torch.bfloat16),
                    dynamic_m=False,
                ),
                _from_dlpack(
                    torch.empty((_fw._MAX_M, k_in), device="cuda", dtype=torch.bfloat16),
                    dynamic_m=True,
                ),
                z64,
                z64,
                z64,
                z64,
                z64,
                z64,
                _cuda.CUstream(torch.cuda.current_stream().cuda_stream),
            )
        _COMPILED[key] = fn
    return fn


@dataclass
class OutProjTpSum:
    """One rank's dedicated IPC slot buffers, slot counters and precompiled `(k_in, tactic)`
    launches."""

    rank: int
    hidden: int
    k_ins: tuple[int, ...]
    max_rows: int
    buf_rows: int
    sms: int
    use_pdl: bool
    ipc: object
    peers: tuple[int, ...]
    counters: torch.Tensor
    compiled: dict

    def tactic(self, rows: int, k_in: int) -> _fw.WarpSplitKTactic | None:
        if not 1 <= rows <= self.max_rows or k_in not in self.k_ins:
            return None
        return fused_tactic(rows, self.hidden, k_in, self.sms)

    def takes(self, mat_a: torch.Tensor, mat_b: torch.Tensor) -> bool:
        """Whether the launch serves `mat_a @ mat_b`; host facts every rank of the group shares."""
        if not (
            mat_a.dtype == torch.bfloat16
            and mat_b.dtype == torch.bfloat16
            and mat_a.dim() == 2
            and mat_b.dim() == 2
        ):
            return False
        rows, k_in = int(mat_a.shape[0]), int(mat_a.shape[1])
        return (
            k_in in self.k_ins
            and mat_b.shape == (k_in, self.hidden)
            and mat_a.stride() == (k_in, 1)
            and mat_b.stride() == (1, k_in)
            and mat_a.data_ptr() % 32 == 0
            and mat_b.data_ptr() % 32 == 0
            and self.tactic(rows, k_in) is not None
        )

    @property
    def workspace_bytes(self) -> int:
        return SLOTS * WORLD * self.buf_rows * self.hidden * 2


def _launch(mat_a: torch.Tensor, mat_b: torch.Tensor, op: OutProjTpSum) -> torch.Tensor:
    rows, k_in = int(mat_a.shape[0]), int(mat_a.shape[1])
    tactic = op.tactic(rows, k_in)
    assert tactic is not None, (rows, k_in, op.hidden, op.sms)
    out = torch.empty((rows, op.hidden), dtype=torch.bfloat16, device=mat_a.device)
    fn = op.compiled[(k_in, tactic)]
    fn(
        _from_dlpack(mat_b.T),
        _from_dlpack(mat_a, dynamic_m=True),
        out.data_ptr(),
        *op.peers,
        op.counters.data_ptr(),
        _cuda.CUstream(torch.cuda.current_stream(mat_a.device).cuda_stream),
    )
    return out


def build(
    mapping,
    hidden: int,
    k_ins: int | Sequence[int],
    use_pdl: bool,
    max_rows: int = MAX_ROWS,
) -> OutProjTpSum:
    """Precompile every reachable `(k_in, tactic)` launch for this rank and open dedicated IPC slot
    buffers over `mapping`'s 4-rank TP group (before any CUDA graph capture)."""
    from tensorrt_llm._ipc_utils import IpcMemory, cuda
    from tensorrt_llm._torch.distributed.communicator import Distributed

    rank, world = mapping.tp_rank, mapping.tp_size
    assert world == WORLD, f"the launch sums over {WORLD} ranks, not {world}"
    dist = Distributed.get(mapping)
    dev = torch.device("cuda", torch.cuda.current_device())
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    limit = min(int(max_rows), MAX_ROWS)
    buf_rows = ((max(1, limit) + 7) // 8) * 8
    k_tuple = (int(k_ins),) if isinstance(k_ins, int) else tuple(sorted({int(k) for k in k_ins}))
    compiled: dict = {}
    served: dict[int, tuple[int, ...]] = {}
    err = None
    try:
        served = reachable_rows(hidden, k_tuple, sms, limit)
        for k_in, rows_list in served.items():
            for rows in rows_list:
                tactic = fused_tactic(rows, hidden, k_in, sms)
                if tactic is not None and (k_in, tactic) not in compiled:
                    compiled[(k_in, tactic)] = _compile(
                        dev.index, rank, hidden, k_in, buf_rows, tactic, use_pdl
                    )
    except Exception as exc:  # noqa: BLE001 - every rank learns it before the next collective
        err = f"{type(exc).__name__}: {exc}"
    votes = dist.tp_allgather((int(hidden), k_tuple, limit, int(sms), len(compiled), err))
    bad = [(r, v) for r, v in enumerate(votes) if v[5] is not None or v[:5] != votes[0][:5]]
    if bad:
        raise RuntimeError(f"out_proj tp_sum build: ranks disagree or failed: {bad}")
    if not compiled:
        return None
    nbytes = SLOTS * WORLD * buf_rows * hidden * 2
    ipc = IpcMemory(mapping, nbytes, open_ipc=True, label="out_proj tp_sum slots")
    init_err, counters, peers = None, None, ()
    try:
        assert ipc.open_ipc, "the TP group spans nodes: no CUDA IPC"
        (status,) = cuda.cuMemsetD32(ipc.local_ptr, _SENTINEL_U32, nbytes // 4)
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemsetD32 of the out_proj tp_sum slots: {status!r}")
        counters = torch.zeros((buf_rows // 8, hidden // 16), dtype=torch.int32, device=dev)
        peers = tuple(int(p) for p in ipc.peer_ptrs)
        assert all(p % 16 == 0 for p in peers), peers
        torch.cuda.synchronize(dev)
    except Exception as exc:  # noqa: BLE001 - coordinate failure before any rank falls back
        init_err = f"{type(exc).__name__}: {exc}"
    init_errs = dist.tp_allgather(init_err)
    bad_init = [(r, e) for r, e in enumerate(init_errs) if e is not None]
    if bad_init:
        raise RuntimeError(f"out_proj tp_sum init failed: {bad_init}")
    return OutProjTpSum(
        rank=rank,
        hidden=int(hidden),
        k_ins=tuple(served),
        max_rows=limit,
        buf_rows=buf_rows,
        sms=int(sms),
        use_pdl=bool(use_pdl),
        ipc=ipc,
        peers=peers,
        counters=counters,
        compiled=compiled,
    )


def check_operands(
    rows: int, k_in: int, hidden: int, rank: int, seed: int, device
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(mat_a, mat_b)` for `[rows, k_in] x [k_in, hidden]` (column-major `mat_b`) driving normal
    values across magnitudes, `-0.0` partials on one rank and on all 4 ranks, subnormal partials
    and cross-rank cancelling columns. Deterministic per `(rank, seed)`."""
    gen_shared = torch.Generator(device=device).manual_seed(seed * 7919 + 17)
    shared_a = torch.randn(rows, k_in, generator=gen_shared, device=device, dtype=torch.float32)
    shared_b = torch.randn(hidden, k_in, generator=gen_shared, device=device, dtype=torch.float32)

    gen = torch.Generator(device=device).manual_seed(seed * 7919 + rank + 1)
    a = torch.randn(rows, k_in, generator=gen, device=device, dtype=torch.float32)
    a *= torch.exp2(torch.randint(-6, 5, (rows, k_in), generator=gen, device=device).float())
    w_t = torch.randn(hidden, k_in, generator=gen, device=device, dtype=torch.float32)
    w_t *= torch.exp2(torch.randint(-6, 4, (hidden, k_in), generator=gen, device=device).float())

    # Columns that underflow to bf16 -0.0 on this rank only, and on every rank (the slot marker).
    a[:, :8] = -1.0
    w_t[rank::37, :] = 0.0
    w_t[rank::37, 0] = 2.0**-126
    a[:, 0] = -(2.0**-20)
    w_t[5::97, :] = 0.0
    w_t[5::97, 0] = 2.0**-126

    # Columns whose GEMM partial lands in the bf16 subnormal range.
    w_t[11::89, :] = 0.0
    w_t[11::89, 1] = (2.0**-126) * (rank + 1) * (1 - 2 * (rank % 2))
    a[:, 1] = 2.0**-4

    # Columns that cancel identically across rank pairs (0 with 1, 2 with 3).
    a[:, 2:10] = shared_a[:, 2:10]
    w_t[17::83, :] = 0.0
    sign = 1.0 if rank % 2 == 0 else -1.0
    w_t[17::83, 2:10] = sign * shared_b[17::83, 2:10]

    mat_a = a.to(torch.bfloat16).contiguous()
    mat_b = w_t.to(torch.bfloat16).contiguous().t()
    return mat_a, mat_b


def self_check(op: OutProjTpSum, stock, mapping, seed: int = 5151) -> dict:
    """Compare `out_proj_tp_sum` against `stock(mat_a, mat_b)` (`core.tp_sum(low_m_bf16_mm(...))`)
    across every reachable `(k_in, rows)` twice (wrapping the 3 rotating slots) and against
    `reference` over the 4 ranks' `low_m_bf16_mm` partials; a TP collective."""
    from tensorrt_llm._torch.distributed.communicator import Distributed

    dist = Distributed.get(mapping)
    dev = torch.device("cuda", torch.cuda.current_device())
    vs_stock, vs_reference, ref_points = [], [], []
    probe_rows = {1, 4, 8, 12, op.max_rows}
    for cycle in range(2):
        for k_in in op.k_ins:
            for rows in range(1, op.max_rows + 1):
                if op.tactic(rows, k_in) is None:
                    continue
                x, w = check_operands(
                    rows, k_in, op.hidden, op.rank, seed + 1000 * cycle + 31 * k_in + rows, dev
                )
                got = _launch(x, w, op)
                want = stock(x, w)
                vs_stock.append(int((got.view(torch.int16) != want.view(torch.int16)).sum()))
                if cycle == 0 and rows in probe_rows:
                    part = _lowm.low_m_bf16_mm(x, w, op.use_pdl)
                    parts = [p.to(dev) for p in dist.tp_allgather(part.cpu())]
                    ref = reference(parts)
                    vs_reference.append(int((got.view(torch.int16) != ref.view(torch.int16)).sum()))
                    ref_points.append((k_in, rows))
    torch.cuda.synchronize(dev)
    return {"stock": vs_stock, "reference": vs_reference, "reference_rows": ref_points}


class OutProjTpSumOp(OpWrapper):
    """`out = out_proj_tp_sum(mat_a, mat_b, op)`: `mat_a` (`[rows, k_in]` row-major bf16, 32-byte
    aligned) projected by `mat_b` (`[k_in, hidden]` column-major bf16, 32-byte aligned) and summed
    over `op`'s 4-rank TP group in one launch, bitwise equal to
    `lamport_tp_sum(low_m_bf16_mm(mat_a, mat_b, op.use_pdl))`."""

    ARCHS = SERVED_ARCHS

    CELLS: tuple[Cell, ...] = tuple(
        Cell(why=why, spec=dict(world=WORLD, hidden=hidden, k_in=k_in, rows=rows))
        for hidden, k_in, rows, why in (
            (2048, 1024, 1, "Qwen4-35B-A3B tp4: MTP M.o on 1 request (draft / draft-extend)"),
            (2048, 1024, 2, "Qwen4-35B-A3B tp4: MTP M.o on 2 requests"),
            (2048, 1024, 4, "Qwen4-35B-A3B tp4: trunk L.o / L.out at MTP-3 verify of 1 request"),
            (2048, 1024, 8, "Qwen4-35B-A3B tp4: trunk L.o / L.out at MTP-3 verify of 2 requests"),
            (
                2048,
                1024,
                12,
                "Qwen4-35B-A3B tp4: trunk L.o / L.out at 3 requests (32-wide tile, 2 token tiles)",
            ),
            (2048, 1024, MAX_ROWS, "Qwen4-35B-A3B tp4: trunk L.o / L.out at 4 requests (MAX_ROWS)"),
        )
    )

    note = """
    Source: `_OutProjTpSumKernel` subclassing FlashInfer's `CpAsyncWarpSplitKKernel` (CuTe DSL)
    with `lamport_tp_sum`'s 4-rank IPC publish/poll/reduce epilogue, precompiled per
    `(rank, hidden, k_in, tactic, use_pdl)` at `build` before CUDA graph capture. Certified on
    GB300 at the cells (bitwise `low_m_bf16_mm` + `lamport_tp_sum` / `mnnvl_tp_sum`, eager and
    graph-replayed across interleaved row counts).
    """

    def __call__(self, mat_a: torch.Tensor, mat_b: torch.Tensor, op: OutProjTpSum) -> torch.Tensor:
        return _launch(mat_a, mat_b, op)

    def reference(self, partials_in_rank_order: Sequence[torch.Tensor]) -> torch.Tensor:
        """Collective: every rank's `low_m_bf16_mm` bf16 partial in rank order; the sum every rank
        gets."""
        return reference(partials_in_rank_order)

    def is_valid(self, mat_a: torch.Tensor, mat_b: torch.Tensor, op: OutProjTpSum) -> None:
        assert op.takes(mat_a, mat_b), (
            mat_a.dtype,
            mat_b.dtype,
            tuple(mat_a.shape),
            tuple(mat_b.shape),
            tuple(mat_a.stride()),
            tuple(mat_b.stride()),
            op.max_rows,
        )


out_proj_tp_sum = OutProjTpSumOp()
