# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# Built on k31_w4a8_moe_gemm.py (W4A8MoeKernel): FC1 and FC2 of that kernel in one launch. The
# ``publish`` option of FC2 used here (the top-16 sum and its multicast in the epilogue) is adapted
# from vLLM (Apache-2.0), with TensorRT-LLM changes: the staged-row finalize of the routed experts in
# https://github.com/vllm-project/vllm/blob/dc2137cd398462c0b1bc5367aeb8d0c56c7ef007/vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/moe/experts.py
"""Kimi K3.1 routed experts: FC1 and FC2 of :mod:`.k31_w4a8_moe_gemm` in one launch.

The operands, the routing layout, the work units, the pipeline and the epilogues are those of
:class:`.k31_w4a8_moe_gemm.W4A8MoeKernel` (read its docstring first). Two launches leave time unused
that does not depend on the bytes read: a second launch with its own set-up, FC2 CTAs that start only
where an FC1 CTA has left its SM, and a last FC1 round in which only some SMs still have a unit while
FC2 cannot use the others (it may only fill its pipeline until the whole FC1 grid is done). Here a
CTA runs its FC1 units and then its FC2 units through the same pipeline:

* FC1 units are dealt as before (unit ``u`` to CTA ``u % G``), so ``r = units % G`` CTAs take one unit
  more than the others;
* an FC2 unit needs its tile's FC1 rows, which other CTAs compute. The ``n``-th FC1 unit of every CTA
  is FC1 round ``n``: its epilogue counts the unit on the round (after a ``membar`` of every storing
  thread, so the rows are visible to the grid), and the token gather of an FC2 unit waits until the
  rounds that hold its tile's FC1 units are complete. A CTA reads the round counters in one volley (a
  lane per round) and remembers how many leading rounds it has seen complete, so once FC1 is done its
  FC2 units cost no further read: an access to global memory takes 0.3 to 1 us while the grid streams
  weights. The grid's last CTA to get through its FC2 units clears the counters, so the workspace is
  zero again when the launch ends;
* FC2 units are dealt tile-major. Where FC1 has two full rounds or more, the CTAs with one FC1 unit
  less first take up to ``comp`` FC2 units each from the tiles whose FC1 units all lie before the last
  FC1 round, while the others still run that round; the rest is dealt round-robin over the grid. (With
  one full round the rows of those tiles only become visible when the others end their last FC1 unit:
  a head start would have nothing to run on.)

Per output element the K order and the arithmetic are the two-launch kernels': ``h``, ``h_sf`` and
``y`` are bitwise equal to FC1 followed by FC2 on the same routing, and ``publish`` is FC2's.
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
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

from . import k31_w4a8_moe_gemm as _pair
from .k31_w4a8_moe_gemm import (
    _EPI_BAR,
    _EPI_ROW,
    _EPI_WARPS,
    _EVICT_FIRST,
    _GATHER_WARP,
    _MMA_WARP,
    _PUB_LINE,
    _TMA_WARP,
    HIDDEN,
    KBLK,
    MMA_M,
    SF_STAGE_BYTES,
    SF_VEC,
    W4A8MoeKernel,
    _asm,
    _bar_sync,
    _cp_async_4,
    _cp_async_16,
    _fp4_ptr,
    _griddepcontrol_launch_dependents,
    _griddepcontrol_wait,
    _i32,
    _i32_arg,
    _i64,
    _nanosleep,
    _rcp_approx,
    _s2t_copy_and_partition,
    _sf_ptr,
    _smem_capacity,
    _stg_b32,
    publish_passes,
    workspace_layout,
)

#: Pause between two reads of the FC1 round counters by an FC2 unit that waits for its tile's FC1 rows.
_READY_POLL_NS = 64
#: Pipeline stages of an FC2 unit from which a read of its expert one unit ahead is back in time (a 768-wide
#: local layer's units); shorter units read it two units ahead.
_FC2_ONE_AHEAD_STAGES = 6


def default_comp(inter: int, hidden: int = HIDDEN) -> int:
    """FC2 units a CTA with one FC1 unit less takes first: as many as fill the pipeline stages of the FC1
    unit it does not have. An FC1 unit is ``hidden / 128`` stages and an FC2 unit ``inter / 128``: 4 units of
    6 stages for a 768-wide local layer, 9 units of 3 stages for a 384-wide one."""
    return max(1, hidden // inter)


@dsl_user_op
def _membar_gl(*, loc=None, ip=None):
    _asm(None, [], "membar.gl;", "", loc=loc, ip=ip)


@dsl_user_op
def _ldg_acquire_b32(addr, *, loc=None, ip=None):
    """Read a 32-bit word of global memory with GPU-scope acquire semantics."""
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip)],
            "ld.acquire.gpu.global.b32 $0, [$1];",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _atom_add_u32(addr, v, *, loc=None, ip=None):
    """Atomic add with GPU-scope acquire-release semantics on a 32-bit word of global memory; returns the
    old value."""
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip), _i32(v, loc, ip)],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _red_add_u32(addr, v, *, loc=None, ip=None):
    """Add to a 32-bit word of global memory without waiting for the old value."""
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "red.global.add.u32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


class W4A8MoeFc12Kernel(W4A8MoeKernel):
    """FC1 and FC2 of the K3.1 routed experts in one launch (see the module docstring).

    Args:
        n_tile: token rows per tile (UMMA N): 8, 16 or 32.
        inter / hidden / gate_cap / linear_cap / max_stages: as :class:`W4A8MoeKernel`.
        publish: FC2's ``(rank, ranks, capacity, buffers, passes)``, or ``None``.
        comp: FC2 units a CTA with one FC1 unit less takes first (0: plain round-robin; ``None``:
            :func:`default_comp`).
        release_before_publish: (with ``publish``) a CTA releases the dependents when its last unit is
            written, before it publishes, instead of after. The dependent is the one-kernel tail, which
            polls for the fragments: its launch then overlaps the publish. The values are the same.
    """

    def __init__(
        self,
        n_tile: int,
        inter: int,
        hidden: int = HIDDEN,
        gate_cap: float = 4.0,
        linear_cap: float = 25.0,
        max_stages: int = 16,
        publish: Optional[tuple] = None,
        comp: Optional[int] = None,
        release_before_publish: bool = False,
    ):
        super().__init__(
            n_tile, inter, hidden, False, gate_cap, linear_cap, True, max_stages, False, publish
        )
        self.release_before_publish = bool(release_before_publish) and publish is not None
        # One token-gather warp and one epilogue chunk per unit.
        assert n_tile <= 32, n_tile
        self.mt1, self.kt1 = 2 * inter // MMA_M, hidden // KBLK
        self.mt2, self.kt2 = hidden // MMA_M, inter // KBLK
        self.comp = default_comp(inter, hidden) if comp is None else int(comp)
        assert self.comp >= 0
        self.fc2_two_ahead = self.kt2 < _FC2_ONE_AHEAD_STAGES
        # epilogue staging: FC1 [epi_n][_EPI_ROW] FP32 and FC2 [epi_n][128] BF16 in the same bytes
        self.epi_floats = max(self.epi_n * _EPI_ROW, self.epi_n * MMA_M // 2)
        stage = MMA_M * KBLK + self.b_stage_bytes + 2 * SF_STAGE_BYTES
        reserve = 4096 + self.epi_floats * 4
        self.num_stages = max(2, min(max_stages, (_smem_capacity() - reserve) // stage))

    # ------------------------------------------------------------------ host
    @cute.jit
    def __call__(
        self,
        w1_ptr: cute.Pointer,
        w1_sf_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        w2_sf_ptr: cute.Pointer,
        num_experts: Int32,
        x_addr: Int64,
        x_sf_addr: Int64,
        h_addr: Int64,
        h_sf_addr: Int64,
        y_addr: Int64,
        tile_expert: cute.Tensor,
        tile_limit: cute.Tensor,
        p2t: cute.Tensor,
        num_tiles: cute.Tensor,
        rounds_addr: Int64,
        done_addr: Int64,
        pub_e2p: Int64,
        pub_weights: Int64,
        pub_state: Int64,
        pub_mc: Int64,
        pub_rows: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        S = self.num_stages
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float8E8M0FNU,
            SF_VEC,
            tcgen05.CtaGroup.ONE,
            self.mma_tiler[:2],
        )
        a_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.Int8, S)
        b_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, S
        )
        sfa_layout = blockscaled_utils.make_smem_layout_sfa(tiled_mma, self.mma_tiler, SF_VEC, S)
        sfb_layout = blockscaled_utils.make_smem_layout_sfb(tiled_mma, self.mma_tiler, SF_VEC, S)
        cl = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))
        tma_a1, tA1, tma_sfa1, tSFA1 = self._a_tensors(
            tiled_mma, a_layout, sfa_layout, cl, w1_ptr, w1_sf_ptr, 2 * self.inter, self.hidden, num_experts
        )  # fmt: skip
        tma_a2, tA2, tma_sfa2, tSFA2 = self._a_tensors(
            tiled_mma, a_layout, sfa_layout, cl, w2_ptr, w2_sf_ptr, self.hidden, self.inter, num_experts
        )  # fmt: skip
        a_one = cute.slice_(a_layout, (None, None, None, 0))
        sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
        self.tx_bytes = cute.size_in_bytes(cutlass.Float4E2M1FN, a_one) + cute.size_in_bytes(
            cutlass.Float8E8M0FNU, sfa_one
        )

        @cute.struct
        class SharedStorage:
            full: cute.struct.MemRange[cutlass.Int64, S]
            empty: cute.struct.MemRange[cutlass.Int64, S]
            acc_full: cute.struct.MemRange[cutlass.Int64, 2]
            acc_empty: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_ready: cutlass.Int64
            tmem_free: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int8, cute.cosize(a_layout.outer)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(b_layout.outer)], 1024
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfa_layout)], 128
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfb_layout)], 128
            ]
            sEpi: cute.struct.Align[cute.struct.MemRange[Float32, self.epi_floats], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            tiled_mma,
            tma_a1,
            tA1,
            tma_sfa1,
            tSFA1,
            tma_a2,
            tA2,
            tma_sfa2,
            tSFA2,
            x_addr,
            x_sf_addr,
            h_addr,
            h_sf_addr,
            y_addr,
            tile_expert,
            tile_limit,
            p2t,
            num_tiles,
            rounds_addr,
            done_addr,
            pub_e2p,
            pub_weights,
            pub_state,
            pub_mc,
            pub_rows,
            a_layout,
            b_layout,
            sfa_layout,
            sfb_layout,
            cl,
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=[self.threads, 1, 1],
            cluster=(1, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=True,
        )

    # ------------------------------------------------------------------ device
    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a1: cute.CopyAtom,
        mA1: cute.Tensor,
        tma_sfa1: cute.CopyAtom,
        mSFA1: cute.Tensor,
        tma_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        tma_sfa2: cute.CopyAtom,
        mSFA2: cute.Tensor,
        x_addr: Int64,
        x_sf_addr: Int64,
        h_addr: Int64,
        h_sf_addr: Int64,
        y_addr: Int64,
        tile_expert: cute.Tensor,
        tile_limit: cute.Tensor,
        p2t: cute.Tensor,
        num_tiles: cute.Tensor,
        rounds_addr: Int64,
        done_addr: Int64,
        pub_e2p: Int64,
        pub_weights: Int64,
        pub_state: Int64,
        pub_mc: Int64,
        pub_rows: Int32,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
        cl: cute.Layout,
    ):
        S = self.num_stages
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bid_, _, _ = cute.arch.block_idx()
        nctas_, _, _ = cute.arch.grid_dim()
        bid = Int32(bid_)
        nctas = Int32(nctas_)

        st = utils.SmemAllocator().allocate(self.shared_storage)
        if warp == _TMA_WARP:
            cpasync.prefetch_descriptor(tma_a1)
            cpasync.prefetch_descriptor(tma_sfa1)
            cpasync.prefetch_descriptor(tma_a2)
            cpasync.prefetch_descriptor(tma_sfa2)
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(S):
                    # the weight TMA's expect-tx arrival + one cp.async arrival per token-gather lane
                    cute.arch.mbarrier_init(st.full.data_ptr() + i, 1 + 32 * self.gather_warps)
                    cute.arch.mbarrier_init(st.empty.data_ptr() + i, 1)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(st.acc_full.data_ptr() + i, 1)
                    cute.arch.mbarrier_init(st.acc_empty.data_ptr() + i, _EPI_WARPS)
                cute.arch.mbarrier_init(st.tmem_ready, 1)
                cute.arch.mbarrier_init(st.tmem_free, _EPI_WARPS)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if warp == _MMA_WARP:
            cute.arch.alloc_tmem(self.tmem_cols, st.tmem_holding_buf)
            cute.arch.relinquish_tmem_alloc_permit()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(st.tmem_ready)
        _griddepcontrol_wait()
        nt = Int32(num_tiles[0])
        # The deal of the FC2 units (see _fc2_unit): r1 CTAs have one FC1 unit more than the others; with two
        # full FC1 rounds or more the others first take kc FC2 units each from the tiles whose FC1 units all
        # lie before the last FC1 round.
        units1 = nt * self.mt1
        r1 = units1 % nctas
        kc = Int32(0)
        if cutlass.const_expr(self.comp > 0):
            full_rounds = units1 // nctas
            if full_rounds >= 2:
                done_tiles = (full_rounds * nctas) // self.mt1
                kc = cutlass.min(Int32(self.comp), (done_tiles * self.mt2) // (nctas - r1))
        if warp == _TMA_WARP:
            self._weights12(st, tiled_mma, tma_a1, mA1, tma_sfa1, mSFA1, tma_a2, mA2, tma_sfa2, mSFA2, a_layout,
                            sfa_layout, cl, tile_expert, nt, bid, nctas, r1, kc)  # fmt: skip
        elif warp >= _GATHER_WARP:
            self._tokens12(st, x_addr, x_sf_addr, h_addr, h_sf_addr, tile_limit, p2t, rounds_addr, done_addr, nt,
                           bid, nctas, r1, kc)  # fmt: skip
        elif warp == _MMA_WARP:
            self._mma12(
                st, tiled_mma, a_layout, b_layout, sfa_layout, sfb_layout, nt, bid, nctas, r1, kc
            )
        elif warp < _EPI_WARPS:
            if cutlass.const_expr(self.publish is not None):
                # This warp's (first) line of the top-16 sum: its routing is loaded before the units.
                pub_index = cute.make_rmem_tensor((_pair._PUB_TOP_K,), Int32)
                pub_weight = cute.make_rmem_tensor((_pair._PUB_TOP_K // 2,), Int32)
                pub_line = bid * _EPI_WARPS + tidx // 32
                pub_slot = self._publish_routing(
                    pub_e2p, pub_weights, pub_state, pub_rows, pub_line, pub_index, pub_weight
                )
            self._epilogue12(st, tiled_mma, tile_limit, h_addr, h_sf_addr, y_addr, rounds_addr, nt, bid, nctas,
                             r1, kc, tidx)  # fmt: skip
            if cutlass.const_expr(self.publish is not None):
                # Only these warps release the dependents (the tail, which does not wait for this grid): they
                # waited for the grid before this one, so every grid before this one is complete by now.
                if cutlass.const_expr(self.release_before_publish):
                    # The tail polls for the fragments and turns the slot only when it has all of them, and
                    # this warp's slot was read before its units: the tail may start under the publish.
                    _griddepcontrol_launch_dependents()
                self._publish(
                    y_addr, pub_mc, pub_rows, pub_line, tidx, pub_index, pub_weight, pub_slot
                )
                for i in cutlass.range_constexpr(1, self.publish[4]):
                    # A further line of this warp (more lines than the grid has epilogue warps).
                    more = pub_line + i * nctas * _EPI_WARPS
                    self._publish_routing(
                        pub_e2p, pub_weights, pub_state, pub_rows, more, pub_index, pub_weight
                    )
                    self._publish(
                        y_addr, pub_mc, pub_rows, more, tidx, pub_index, pub_weight, pub_slot
                    )
                if cutlass.const_expr(not self.release_before_publish):
                    _griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.publish is None):
            _griddepcontrol_launch_dependents()

    @cute.jit
    def _fc2_unit(self, q: Int32, bid: Int32, nctas: Int32, r1: Int32, kc: Int32) -> Int32:
        """The ``q``-th FC2 unit of CTA ``bid`` (tile-major index; the CTA's units end at the first index past
        the launch's units). The ``nctas - r1`` CTAs with one FC1 unit less take the first
        ``kc * (nctas - r1)`` units, ``kc`` each; the rest goes round-robin over the grid."""
        light = nctas - r1
        j = light * kc + bid + q * nctas
        if bid >= r1:
            j = light * kc + bid + (q - kc) * nctas
            if q < kc:
                j = bid - r1 + q * light
        return j

    # ------------------------------------------------------------------ weight producer
    @cute.jit
    def _weights12(self, st, tiled_mma, tma_a1, mA1, tma_sfa1, mSFA1, tma_a2, mA2, tma_sfa2, mSFA2, a_layout,
                   sfa_layout, cl, tile_expert, nt: Int32, bid: Int32, nctas: Int32, r1: Int32,
                   kc: Int32):  # fmt: skip
        S = self.num_stages
        full, empty = st.full.data_ptr(), st.empty.data_ptr()
        tAsA, tAgA1, tAsSFA, tAgSFA1 = self._a_partition(
            st, tiled_mma, tma_a1, mA1, tma_sfa1, mSFA1, a_layout, sfa_layout, cl
        )
        _sa, tAgA2, _ssfa, tAgSFA2 = self._a_partition(
            st, tiled_mma, tma_a2, mA2, tma_sfa2, mSFA2, a_layout, sfa_layout, cl
        )
        last_tile = cute.size(tile_expert) - 1
        g = Int32(0)
        # each unit's expert is loaded one unit ahead (the first one together with the tile count)
        u = bid
        end = nt * self.mt1
        e_next = Int32(tile_expert[cutlass.min(u // self.mt1, last_tile)])
        while u < end:
            c = u // self.mt1
            mi = u - c * self.mt1
            e = e_next
            for kk in cutlass.range(0, self.kt1, 1, unroll=1):
                s = g % S
                if g >= S:
                    cute.arch.mbarrier_wait(empty + s, ((g // S) & 1) ^ 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + s, self.tx_bytes)
                cute.copy(tma_a1, tAgA1[(None, mi, kk, e)], tAsA[(None, s)], tma_bar_ptr=full + s,
                          cache_policy=Int64(_EVICT_FIRST))  # fmt: skip
                cute.copy(tma_sfa1, tAgSFA1[(None, mi, kk, e)], tAsSFA[(None, s)], tma_bar_ptr=full + s,
                          cache_policy=Int64(_EVICT_FIRST))  # fmt: skip
                g += 1
            u += nctas
            e_next = Int32(tile_expert[cutlass.min(u // self.mt1, last_tile)])
        # An FC2 unit's expert is loaded one unit ahead as well; two units ahead where a unit is so few stages
        # (3 for a 384-wide local layer) that the word would not be back when the unit before it has issued
        # its stages.
        q = Int32(0)
        j = self._fc2_unit(q, bid, nctas, r1, kc)
        end2 = nt * self.mt2
        e_next = Int32(tile_expert[cutlass.min(j // self.mt2, last_tile)])
        j_after = j
        e_after = e_next
        if cutlass.const_expr(self.fc2_two_ahead):
            j_after = self._fc2_unit(q + 1, bid, nctas, r1, kc)
            e_after = Int32(tile_expert[cutlass.min(j_after // self.mt2, last_tile)])
        while j < end2:
            c = j // self.mt2
            mi = j - c * self.mt2
            e = e_next
            if cutlass.const_expr(self.fc2_two_ahead):
                e_next = e_after
                j_after = self._fc2_unit(q + 2, bid, nctas, r1, kc)
                e_after = Int32(tile_expert[cutlass.min(j_after // self.mt2, last_tile)])
            for kk in cutlass.range(0, self.kt2, 1, unroll=1):
                s = g % S
                if g >= S:
                    cute.arch.mbarrier_wait(empty + s, ((g // S) & 1) ^ 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(full + s, self.tx_bytes)
                cute.copy(tma_a2, tAgA2[(None, mi, kk, e)], tAsA[(None, s)], tma_bar_ptr=full + s,
                          cache_policy=Int64(_EVICT_FIRST))  # fmt: skip
                cute.copy(tma_sfa2, tAgSFA2[(None, mi, kk, e)], tAsSFA[(None, s)], tma_bar_ptr=full + s,
                          cache_policy=Int64(_EVICT_FIRST))  # fmt: skip
                g += 1
            q += 1
            j = self._fc2_unit(q, bid, nctas, r1, kc)
            if cutlass.const_expr(not self.fc2_two_ahead):
                e_next = Int32(tile_expert[cutlass.min(j // self.mt2, last_tile)])

    # ------------------------------------------------------------------ token gather
    @cute.jit
    def _tokens12(self, st, x_addr: Int64, x_sf_addr: Int64, h_addr: Int64, h_sf_addr: Int64, tile_limit, p2t,
                  rounds_addr: Int64, done_addr: Int64, nt: Int32, bid: Int32, nctas: Int32, r1: Int32,
                  kc: Int32):  # fmt: skip
        """The token rows of the CTA's units (see ``W4A8MoeKernel._produce_tokens``): FC1 units gather the
        tile's tokens of ``x``; an FC2 unit gathers the tile's rows of ``h`` once the FC1 rounds that hold the
        tile's FC1 units are complete. The grid's last CTA to get through its units clears the counters."""
        S = self.num_stages
        n_tile = self.n_tile
        cpl = n_tile * (KBLK // 16) // 32  # 16-byte chunks per lane and stage
        full, empty = st.full.data_ptr(), st.empty.data_ptr()
        lane = cute.arch.lane_idx()
        # FC1 rounds: ``full_rounds`` of the whole grid, then one of r1 units (if any).
        full_rounds = nt * self.mt1 // nctas
        rounds = (nt * self.mt1 + nctas - 1) // nctas
        sb_base = st.sB.data_ptr().toint()
        sfb_base = st.sSFB.data_ptr().toint()
        src = cute.make_rmem_tensor((cpl,), Int64)
        ok = cute.make_rmem_tensor((cpl,), cutlass.Boolean)
        last_tile = cute.size(tile_limit) - 1
        g = Int32(0)
        # each FC1 unit's row sources are set up one unit ahead (the first one together with the tile count)
        u = bid
        end = nt * self.mt1
        sf_src, sf_ok = self._sources12(True, cutlass.min(u // self.mt1, last_tile), x_addr, x_sf_addr,
                                        tile_limit, p2t, lane, src, ok)  # fmt: skip
        while u < end:
            for kk in cutlass.range(0, self.kt1, 1, unroll=1):
                s = g % S
                if g >= S:
                    cute.arch.mbarrier_wait(empty + s, ((g // S) & 1) ^ 1)
                self._gather_stage(s, kk, sb_base, sfb_base, src, ok, sf_src, sf_ok, lane, full)
                g += 1
            u += nctas
            sf_src, sf_ok = self._sources12(True, cutlass.min(u // self.mt1, last_tile), x_addr, x_sf_addr,
                                            tile_limit, p2t, lane, src, ok)  # fmt: skip
        q = Int32(0)
        j = self._fc2_unit(q, bid, nctas, r1, kc)
        end2 = nt * self.mt2
        # The leading FC1 rounds this CTA has seen complete (a unit is counted after its rows of h were stored).
        known = Int32(0)
        while j < end2:
            c = j // self.mt2
            sf_src, sf_ok = self._sources12(
                False, c, h_addr, h_sf_addr, tile_limit, p2t, lane, src, ok
            )
            # The tile's rows of h: its FC1 units lie in the rounds up to ``need``.
            need = (c * self.mt1 + self.mt1 - 1) // nctas
            while known <= need:
                # One read per lane: lane i reads the count of round ``known + i``.
                r = known + lane
                size = nctas
                if r >= full_rounds:
                    size = r1
                count = _ldg_acquire_b32(rounds_addr + Int64(cutlass.min(r, rounds - 1)) * 4)
                complete = cute.arch.vote_ballot_sync((r < rounds) & (count == size)).bitcast(
                    Uint32
                )
                # The lanes below the first one whose round is not complete.
                first = (complete ^ Uint32(0xFFFFFFFF)) & (complete + Uint32(1))
                known += Int32(cute.arch.popc(first - Uint32(1)))
                if known <= need:
                    _nanosleep(_READY_POLL_NS)
            # Each lane acquired the rounds it read. The warp barrier orders those reads before the other
            # lanes' gathers, and the GPU-scope fence keeps the gathers (h_sf goes through L1) from reading
            # stale lines of rows that other CTAs stored.
            cute.arch.sync_warp()
            _membar_gl()
            for kk in cutlass.range(0, self.kt2, 1, unroll=1):
                s = g % S
                if g >= S:
                    cute.arch.mbarrier_wait(empty + s, ((g // S) & 1) ^ 1)
                self._gather_stage(s, kk, sb_base, sfb_base, src, ok, sf_src, sf_ok, lane, full)
                g += 1
            q += 1
            j = self._fc2_unit(q, bid, nctas, r1, kc)
        if lane == 0:
            # No unit of this CTA reads the round counters any more. The grid's last CTA to get here re-arms
            # them for the next launch: every FC1 unit is counted by then (an FC2 unit of the last tile has
            # seen every round complete).
            before = _atom_add_u32(done_addr, Int32(1))
            if before == nctas - 1:
                clear = Int32(0)
                while clear < rounds:
                    _stg_b32(rounds_addr + Int64(clear) * 4, Int32(0))
                    clear += 1
                _stg_b32(done_addr, Int32(0))

    @cute.jit
    def _gather_stage(self, s: Int32, kk: Int32, sb_base, sfb_base, src, ok, sf_src: Int64, sf_ok, lane: Int32,
                      full):  # fmt: skip
        """One pipeline stage of the token rows: K block ``kk`` of the unit's rows and their scales into
        stage ``s`` (see ``W4A8MoeKernel._produce_tokens``)."""
        cpl = self.n_tile * (KBLK // 16) // 32
        b_stage = sb_base + s * self.b_stage_bytes
        for i in cutlass.range_constexpr(cpl):
            if ok[i]:
                idx = lane + 32 * i
                n = idx // 8
                ch = idx % 8
                dst = b_stage + (n // 8) * 1024 + (n % 8) * 128 + ((ch ^ (n % 8)) * 16)
                _cp_async_16(dst, src[i] + Int64(kk * KBLK))
        if sf_ok:
            dst = sfb_base + s * SF_STAGE_BYTES + (lane % 32) * 16 + (lane // 32) * 4
            _cp_async_4(dst, sf_src + Int64(kk * (KBLK // SF_VEC)))
        # the stage's full barrier gets one arrival per lane once that lane's copies landed
        cute.arch.cp_async_mbarrier_arrive_noinc(full + s)

    @cute.jit
    def _sources12(self, fc1: cutlass.Constexpr, c: Int32, base: Int64, sf_base: Int64, tile_limit, p2t,
                   lane: Int32, src, ok):  # fmt: skip
        """The row sources of tile ``c`` (``W4A8MoeKernel._token_sources`` for FC1 or FC2 rows): ``src`` /
        ``ok`` (16-byte chunks per lane, in the tile's limit) and the lane's scale-row source and predicate
        (returned)."""
        n_tile = self.n_tile
        cpl = n_tile * (KBLK // 16) // 32
        row_bytes = self.hidden if fc1 else self.inter
        row0 = c * n_tile
        lim = Int32(tile_limit[c])
        for i in cutlass.range_constexpr(cpl):
            idx = lane + 32 * i
            p = row0 + idx // 8
            tok = p
            if cutlass.const_expr(fc1):
                tok = Int32(p2t[p])
            src[i] = base + Int64(tok) * row_bytes + Int64((idx % 8) * 16)
        p = row0 + lane
        tok = p
        if cutlass.const_expr(fc1):
            tok = Int32(p2t[cutlass.min(p, row0 + n_tile - 1)])
        sf_src = sf_base + Int64(tok) * (row_bytes // SF_VEC)
        for i in cutlass.range_constexpr(cpl):
            ok[i] = row0 + (lane + 32 * i) // 8 < lim
        sf_ok = (lane < n_tile) & (p < lim)
        return sf_src, sf_ok

    # ------------------------------------------------------------------ MMA
    @cute.jit
    def _mma12(self, st, tiled_mma, a_layout, b_layout, sfa_layout, sfb_layout, nt: Int32, bid: Int32,
               nctas: Int32, r1: Int32, kc: Int32):  # fmt: skip
        S = self.num_stages
        full, empty = st.full.data_ptr(), st.empty.data_ptr()
        acc_full, acc_empty = st.acc_full.data_ptr(), st.acc_empty.data_ptr()
        cute.arch.mbarrier_wait(st.tmem_ready, 0)
        acc_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tAcc_base = cute.make_tensor(
            acc_ptr, tiled_mma.make_fragment_C(cute.append(acc_shape, 2)).layout
        )
        sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
        sfb_one = cute.slice_(sfb_layout, (None, None, None, 0))
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(acc_ptr + self.acc_cols, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.make_tmem_layout_sfa(tiled_mma, self.mma_tiler, SF_VEC, sfa_one),
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(acc_ptr + self.acc_cols + 16, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.make_tmem_layout_sfb(tiled_mma, self.mma_tiler, SF_VEC, sfb_one),
        )
        s2t_sfa, tCsSFA, tCtSFA_s2t = _s2t_copy_and_partition(
            st.sSFA.get_tensor(sfa_layout), tCtSFA
        )
        s2t_sfb, tCsSFB, tCtSFB_s2t = _s2t_copy_and_partition(
            st.sSFB.get_tensor(sfb_layout), tCtSFB
        )
        tCrA = tiled_mma.make_fragment_A(st.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner))
        tCrB = tiled_mma.make_fragment_B(st.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner))
        nkp = cute.size(tCrA, mode=[2])

        g = Int32(0)
        n = Int32(0)
        u = bid
        end = nt * self.mt1
        while u < end:
            a = n % 2
            if n >= 2:
                cute.arch.mbarrier_wait(acc_empty + a, ((n // 2) & 1) ^ 1)
            tAcc = tAcc_base[(None, None, None, a)]
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for _kk in cutlass.range(0, self.kt1, 1, unroll=1):
                s = g % S
                cute.arch.mbarrier_wait(full + s, (g // S) & 1)
                # the token rows came through cp.async (generic proxy): order them before the MMA reads
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.copy(s2t_sfa, tCsSFA[(None, None, None, None, s)], tCtSFA_s2t)
                cute.copy(s2t_sfb, tCsSFB[(None, None, None, None, s)], tCtSFB_s2t)
                for kp in cutlass.range_constexpr(nkp):
                    tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                    tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                    cute.gemm(
                        tiled_mma,
                        tAcc[(None, 0, 0)],
                        tCrA[(None, 0, kp, s)],
                        tCrB[(None, 0, kp, s)],
                        tAcc[(None, 0, 0)],
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(empty + s)
                g += 1
            with cute.arch.elect_one():
                tcgen05.commit(acc_full + a)
            n += 1
            u += nctas
        q = Int32(0)
        j = self._fc2_unit(q, bid, nctas, r1, kc)
        end2 = nt * self.mt2
        while j < end2:
            a = n % 2
            if n >= 2:
                cute.arch.mbarrier_wait(acc_empty + a, ((n // 2) & 1) ^ 1)
            tAcc = tAcc_base[(None, None, None, a)]
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            for _kk in cutlass.range(0, self.kt2, 1, unroll=1):
                s = g % S
                cute.arch.mbarrier_wait(full + s, (g // S) & 1)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.copy(s2t_sfa, tCsSFA[(None, None, None, None, s)], tCtSFA_s2t)
                cute.copy(s2t_sfb, tCsSFB[(None, None, None, None, s)], tCtSFB_s2t)
                for kp in cutlass.range_constexpr(nkp):
                    tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                    tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                    cute.gemm(
                        tiled_mma,
                        tAcc[(None, 0, 0)],
                        tCrA[(None, 0, kp, s)],
                        tCrB[(None, 0, kp, s)],
                        tAcc[(None, 0, 0)],
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(empty + s)
                g += 1
            with cute.arch.elect_one():
                tcgen05.commit(acc_full + a)
            n += 1
            q += 1
            j = self._fc2_unit(q, bid, nctas, r1, kc)
        cute.arch.mbarrier_wait(st.tmem_free, 0)
        cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols)

    # ------------------------------------------------------------------ epilogue
    @cute.jit
    def _epilogue12(self, st, tiled_mma, tile_limit, h_addr: Int64, h_sf_addr: Int64, y_addr: Int64,
                    rounds_addr: Int64, nt: Int32, bid: Int32, nctas: Int32, r1: Int32, kc: Int32,
                    tidx):  # fmt: skip
        """Per unit: the accumulator (TMEM -> registers) through the FC1 (SiTU + MXFP8) or the FC2 (BF16 rows)
        epilogue. An FC1 unit is then counted on its FC1 round (the CTA's ``n``-th FC1 unit is unit
        ``bid + n * G``): every thread that stored rows makes them visible to the grid first (``membar``)."""
        n_tile = self.n_tile
        epi_n = self.epi_n
        acc_full, acc_empty = st.acc_full.data_ptr(), st.acc_empty.data_ptr()
        cute.arch.mbarrier_wait(st.tmem_ready, 0)
        acc_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tAcc_base = cute.make_tensor(
            acc_ptr, tiled_mma.make_fragment_C(cute.append(acc_shape, 2)).layout
        )
        copy_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(epi_n)), Float32)
        tAcc_epi = cute.flat_divide(tAcc_base[((None, None), 0, 0, None)], (MMA_M, epi_n))
        tiled_t2r = tcgen05.make_tmem_copy(copy_atom, tAcc_epi[(None, None, 0, 0, 0)])
        thr_t2r = tiled_t2r.get_slice(tidx)
        tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
        tTR_cAcc = thr_t2r.partition_D(cute.make_identity_tensor((MMA_M, epi_n)))
        rAcc = cute.make_rmem_tensor(tTR_cAcc.shape, Float32)
        epi_base = st.sEpi.data_ptr().toint()
        rcp448 = _rcp_approx(Float32(448.0))
        warp = tidx // 32
        lane = tidx % 32
        hidden_col = 32 * warp + 4 * (lane % 8) + lane // 8

        n = Int32(0)
        u = bid
        end = nt * self.mt1
        while u < end:
            c = u // self.mt1
            mi = u - c * self.mt1
            row0 = c * n_tile
            lim = Int32(tile_limit[c])
            a = n % 2
            cute.arch.mbarrier_wait(acc_full + a, (n // 2) & 1)
            cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, 0, a)], rAcc)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(acc_empty + a)
            self._epi_fc1(rAcc, tTR_cAcc, epi_base, rcp448, h_addr, h_sf_addr, row0, lim, mi, tidx)
            # The unit's rows of h are stored: make them visible to the grid, then count the unit on its round.
            _membar_gl()
            _bar_sync(_EPI_BAR, 32 * _EPI_WARPS)
            if tidx == 0:
                _red_add_u32(rounds_addr + Int64(n) * 4, Int32(1))
            n += 1
            u += nctas
        q = Int32(0)
        j = self._fc2_unit(q, bid, nctas, r1, kc)
        end2 = nt * self.mt2
        while j < end2:
            c = j // self.mt2
            mi = j - c * self.mt2
            row0 = c * n_tile
            lim = Int32(tile_limit[c])
            a = n % 2
            cute.arch.mbarrier_wait(acc_full + a, (n // 2) & 1)
            cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, 0, a)], rAcc)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(acc_empty + a)
            self._epi_fc2(rAcc, tTR_cAcc, epi_base, hidden_col, y_addr, row0, lim, mi, tidx)
            n += 1
            q += 1
            j = self._fc2_unit(q, bid, nctas, r1, kc)
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(st.tmem_free)


W4A8MoeFc12Kernel.kernel.set_name_prefix(
    W4A8MoeFc12Kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ---------------------------------------------------------------------- launch
@functools.cache
def _compiled(n_tile: int, inter: int, hidden: int, gate_cap: float, linear_cap: float, max_stages: int,
              comp: int, publish: Optional[tuple] = None, release_before_publish: bool = False):  # fmt: skip
    kernel = W4A8MoeFc12Kernel(
        n_tile,
        inter,
        hidden,
        gate_cap,
        linear_cap,
        max_stages,
        publish,
        comp,
        release_before_publish,
    )
    dev = torch.device("cuda")
    i32 = torch.zeros(64, dtype=torch.int32, device=dev)
    dummy = make_ptr(cutlass.Float4E2M1FN, 1 << 20, cute.AddressSpace.gmem, assumed_align=32)
    dummy_sf = make_ptr(cutlass.Float8E8M0FNU, 1 << 20, cute.AddressSpace.gmem, assumed_align=32)
    a = Int64(1 << 20)
    return cute.compile(
        kernel,
        dummy,
        dummy_sf,
        dummy,
        dummy_sf,
        Int32(1),
        a,
        a,
        a,
        a,
        a,
        _i32_arg(i32),
        _i32_arg(i32),
        _i32_arg(i32),
        _i32_arg(i32[:1]),
        a,
        a,
        a,
        a,
        a,
        a,
        Int32(1),
        Int32(1),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


def run_w4a8_moe_fc12(
    w1: torch.Tensor,
    w1_sf: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    x: torch.Tensor,
    x_sf: torch.Tensor,
    h: torch.Tensor,
    h_sf: torch.Tensor,
    y: torch.Tensor,
    tile_expert: torch.Tensor,
    tile_limit: torch.Tensor,
    p2t: torch.Tensor,
    num_tiles: torch.Tensor,
    workspace: torch.Tensor,
    n_tile: int,
    max_tiles: int,
    gate_cap: float = 4.0,
    linear_cap: float = 25.0,
    max_stages: int = 16,
    publish: Optional[dict] = None,
    comp: Optional[int] = None,
    release_before_publish: bool = False,
) -> None:
    """FC1 and FC2 of the routed experts in one launch on the current stream (inputs not validated): the
    operands of :func:`.k31_w4a8_moe_gemm.run_w4a8_moe`'s FC1 launch and FC2 launch, with the same results in
    ``h``, ``h_sf`` and ``y`` (and through ``publish``). ``workspace``: ``workspace_bytes`` zeroed bytes; the
    launch counts its FC1 rounds in it and leaves it zero. ``release_before_publish``: see
    :class:`W4A8MoeFc12Kernel`."""
    num_experts = w1.shape[0]
    inter, hidden = w1.shape[1] // 2, 2 * w1.shape[2]
    assert w2.shape[0] == num_experts and w2.shape[1] == hidden and 2 * w2.shape[2] == inter
    comp = default_comp(inter, hidden) if comp is None else comp
    compiled = _compiled(int(n_tile), int(inter), int(hidden), float(gate_cap), float(linear_cap),
                         int(max_stages), int(comp),
                         None if publish is None else (int(publish['rank']), int(publish['ranks']),
                                                       int(publish['capacity']),
                                                       int(publish['buffers']),
                                                       publish_passes(publish['capacity'], hidden)),
                         bool(release_before_publish) and publish is not None)  # fmt: skip
    pub = publish or {}
    grid = _pair.num_sms()
    if pub:
        # every 64-column line of a token has an epilogue warp and a pass
        assert int(pub["rows"]) <= int(pub["capacity"])
        assert int(pub["rows"]) * (int(hidden) // _PUB_LINE) <= (
            grid * _EPI_WARPS * publish_passes(pub["capacity"], hidden)
        )
    lay = workspace_layout(int(max_tiles), int(inter), int(hidden), int(n_tile), grid)
    assert workspace.numel() * workspace.element_size() >= lay["bytes"]
    # The FC1 rounds are counted in the per-tile words: no more rounds than tiles.
    assert grid >= 2 * int(inter) // MMA_M
    counters = workspace.data_ptr()
    compiled(
        _fp4_ptr(w1),
        _sf_ptr(w1_sf),
        _fp4_ptr(w2),
        _sf_ptr(w2_sf),
        Int32(num_experts),
        Int64(x.data_ptr()),
        Int64(x_sf.data_ptr()),
        Int64(h.data_ptr()),
        Int64(h_sf.data_ptr()),
        Int64(y.data_ptr()),
        _i32_arg(tile_expert),
        _i32_arg(tile_limit),
        _i32_arg(p2t),
        _i32_arg(num_tiles),
        Int64(counters + lay["off_ready"]),
        Int64(counters + lay["off_done2"]),
        Int64(pub["e2p"].data_ptr() if pub else 0),
        Int64(pub["weights"].data_ptr() if pub else 0),
        Int64(pub["state"].data_ptr() if pub else 0),
        Int64(int(pub["latent_mc"]) if pub else 0),
        Int32(int(pub["rows"]) if pub else 0),
        Int32(grid),
        cuda.CUstream(torch.cuda.current_stream(w1.device).cuda_stream),
    )


__all__ = ["W4A8MoeFc12Kernel", "default_comp", "run_w4a8_moe_fc12"]
