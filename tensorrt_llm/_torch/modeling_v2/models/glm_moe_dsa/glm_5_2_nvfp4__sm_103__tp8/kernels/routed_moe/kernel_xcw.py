# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Wide expert-cluster schedule of the routed_moe routed NVFP4 MoE: 9-24 rows per launch.

The same single-launch schedule as ``kernel_xc.RoutedMoeExpertClusterKernel`` (routing,
activation NVFP4 quantization, FC1, SwiGLU + intermediate NVFP4 quantization, FC2; raw tuple
out, finalized by ``RoutedMoeFinalizeKernel``) with the token tile ``ntok`` (the MMA N) and the
number of expert rounds per cluster ``max_rounds`` as compile-time parameters of the kernel
object: 16 rows and 4 rounds (9-16 rows; 32 four-CTA clusters cover 128 distinct experts) or 24
rows and 6 rounds (17-24 rows; 192 distinct experts). ``kernel_xc`` and its module constants are
untouched: calls of at most 8 rows keep running the 8-row kernels.

What differs from the 8-row kernel, and why (shared-memory budget of one CTA, 227 KB; the
prologue sits on the critical path of the weight stream, so it is split over warps; the code
of a round runs warm, so rounds are a run-time loop):

* the FC1 B operand of 16 rows is 24 x 2 KB and its compact scale stages 24 x 1 KB, twice the
  8-row size (24 rows: 24 x 3 KB and 24 x 1.5 KB), so the activation rows are not staged in
  shared memory: six warps each load one activation k-block of every row into registers after
  the dependency wait and quantize it with the same arithmetic (16 rows: warps 4, 6, 7 at once,
  routing warps 0-2 after the slot tables; 24 rows: warps 6, 7 at once, warps 0-3 after);
* the weight ring has 7 stages (126 KB in flight) instead of 8 (24 rows: 4 stages), and the
  TMEM accumulator 12 stages (24 rows: 8; the MMA runs ahead of the epilogue while it finishes
  the last FC1 round);
* routing is split over the cluster: CTA ``rk`` routes rows ``tpc rk .. tpc rk + tpc - 1``
  (``tpc`` = 4 or 6, one per warp: warps 0-3, or 0-5 with 24 rows; the 8-row kernel's
  arithmetic with each lane's candidates sorted first, the same selections in the same order)
  and stores their top-k IDs and weights into every cluster CTA with ``st.async``, completing a
  routing mbarrier;
* 24 rows: the rounds are interleaved (FC1 of round ``r``, then FC2 of round ``r - 1``) so the
  FC2 operand needs two stages instead of one per round; a stage is reused once every cluster
  CTA's ``tcgen05.commit`` for its previous round's FC2 MMAs has landed (that frees the shared
  memory of a fifth ring stage);
* the TMA warp starts round 0 as soon as the expert bitmap is complete (its round-0 expert is
  the ``cl``-th distinct expert); warps 0-3 build the slot tables and the round schedule in
  shared memory meanwhile;
* the FC2 operand (each CTA's SwiGLU + NVFP4 output of its FC1 tile) goes to the four cluster
  CTAs with ``st.async`` completing their per-round mbarriers (no GPU-scope release fence),
  from a double-buffered staging area;
* the per-(slot, token) top-k index table is packed (4 bits per token);
* the FC1 operand is the canonical 128-byte-swizzled K-major B tile of ``ntok`` rows (row ``n``
  at ``n * 128`` bytes, 16-byte chunk ``c`` at ``c ^ (n % 8)``), the compact scale chunk of a
  64-K MMA step holds rows ``0 .. ntok - 1`` (``16 * ntok`` bytes);
* rounds: round ``rho`` serves slots ``[rho * C, (rho + 1) * C)`` of the C working clusters;
  a partial last round spreads its experts over all clusters as the 8-row kernel does (each
  sharing cluster computes the whole FC1 of its expert, the repeated weight reads are L2 hits,
  and splits the FC2 tiles), at most ``tail_share`` clusters per expert when set (the others
  skip that round).

Arithmetic helpers come from ``ptx`` (the ``_p`` twins are the same PTX without the side-effect
flag, so independent rows interleave); the 8-row kernels' helpers are unchanged.

Numerics: every row's FC1, SwiGLU, intermediate quantization, FC2 and finalize use the same
instructions and the same order as the 8-row kernel, and no row's result depends on another
row's data (no split-K; MMA columns are independent), so each output row is bit for bit the
row the 8-row kernel produces for it in a call of at most 8 rows.
"""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.nvgpu import tcgen05
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32
from cutlass.experimental import primitives as prims

from . import ptx
from .kernel import (
    A_STAGE_BYTES,
    BAR_EPI,
    DEBUG_ROUTING,
    DEBUG_TIMELINE,
    EPI_WARPS,
    FC1_KB,
    FC2_MT,
    HIDDEN,
    KTILE,
    L2_EVICT_FIRST,
    MMA_WARP,
    NUM_EXPERTS,
    NUM_THREADS,
    ROUTED_SCALING,
    SFA_STAGE_BYTES,
    TL_BYTE_BASE,
    TL_SLOTS,
    TMA_WARP,
    TMEM_SFA_COL,
    TOP_K,
    W2_EXPERT_BYTES,
    W2_SF_EXPERT_BYTES,
    W2_SF_TILE_BYTES,
    W2_TILE_BYTES,
    W13_EXPERT_BYTES,
    W13_SF_EXPERT_BYTES,
    W13_SF_TILE_BYTES,
    X_ROW_BYTES,
    _stamp,
)
from .kernel_xc import (
    CLUSTER,
    FC1_TILE_BYTES,
    KB_PER_CTA,
    L2_EVICT_NORMAL,
    PF_FC1_CHUNK,
    XT_B2_READY,
    XT_ENTRY,
    XT_EPI_FC1_ACC,
    XT_EPI_FC1_ACC_R1,
    XT_EPI_FC1_PUB,
    XT_EPI_FC1_PUB_R1,
    XT_EPI_FC1_SWIGLU,
    XT_EPI_FC1_SWIGLU_R1,
    XT_EXIT,
    XT_FC2_DONE,
    XT_FC2_FIRST_ACC,
    XT_FC2_R0_DONE,
    XT_GT0,
    XT_MMA_FC1,
    XT_MMA_FC1_R0,
    XT_MMA_FC2,
    XT_PDL,
    XT_Q_DONE,
    XT_TMA_FC1,
    XT_TMA_FC1_R0,
    XT_TMA_FC2,
    RoutedMoeExpertClusterKernel,
)

# Batcher odd-even merge sort network for 8 keys (19 comparators)
_SORT8 = (
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (1, 2),
    (5, 6),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
    (2, 4),
    (3, 5),
    (1, 2),
    (3, 4),
    (5, 6),
)

# L2 prefetch bits of the wide kernel (``l2pf``): the TMA warp bulk-prefetches into L2, as
# contiguous ranges, weight bytes its ring then loads as strided 128-byte rows.
L2PFW_FC1 = 1  # each round's FC1 tile (and its scales), at the start of the round
L2PFW_FC1_NEXT = 2  # the next round's FC1 tile, at the start of the current round
L2PFW_FC2 = 4  # this CTA's FC2 tiles of each round, at the start of the FC2 phase

#: Rows (token tile, MMA N) and expert rounds per cluster of the served wide variant.
WIDE_NTOK = 16
WIDE_MAX_ROUNDS = 4
#: ... and of the 17-24-row variant: 24 rows, 6 rounds (32 clusters x 6 = 192 = 24 x top-8)
WIDE24_NTOK = 24
WIDE24_MAX_ROUNDS = 6
# Timeline slots of the wide kernel (debug builds only) beyond the 8-row kernel's XT_* slots
# it shares (stamps are SM clocks; XT_GT0 / XW_GT_EXIT are global-timer reads).
XW_MMA_FIRST = 27  # first FC1 k-block operand ready (MMA warp)
XW_TMA_FIRST = 28  # first FC1 weight TMA issued (TMA warp)
XW_Q_START = 29  # quantization entered (warp 4)
XW_X_ISSUED = 31  # activation loads issued (warp 4)
XW_EPI_FC1_PUB_LAST = 32  # last round's FC1 operand published
XW_B2_READY_LAST = 33  # last round's FC2 operand ready (MMA warp)
XW_FC1_ROUNDS = 34  # rounds this CTA ran (a value, not a clock)
XW_GT_EXIT = 35  # global timer at exit (with XT_GT0: this CTA's clock rate)
XW_R_LG = 36  # routing: logits arrived (warp 0)
XW_R_SENT = 37  # routing: this CTA's rows sent to the cluster (warp 0)
XW_R_RECV = 38  # routing: every row of the call received (thread 0)
XW_SLOTS = 39  # slot table and round schedule built (thread 0)
XW_SINK = TL_SLOTS - 2  # debug data sink (not a clock)
# Named barriers of the prologue (0: CTA, BAR_EPI 4: epilogue warps)
BAR_SLOTS = 6  # warps 0-3 + the TMA warp build the slot tables
BAR_SLOTS_MMA = 7  # warps 0-3 release the slot tables to the MMA warp
BAR_SLOTS_TMA = 8  # ... and to the TMA warp (separately: it waits after its first round)
PUB_THREADS = 32 * (EPI_WARPS + 1)
SLOT_THREADS = 32 * (EPI_WARPS + 1)
EPI_THREADS = 32 * EPI_WARPS
CLUSTER_MASK = (1 << CLUSTER) - 1  # every CTA of the cluster (tcgen05.commit multicast)
QR_WARPS = 3  # routing warps that also quantize one activation k-block each (16 rows)
# the warp that stamps the quantization timeline (debug builds), by ``route_mt``
_Q_STAMP_WARP = {False: MMA_WARP, True: TMA_WARP + 1}


class RoutedMoeWideExpertClusterKernel(RoutedMoeExpertClusterKernel):
    """Expert-cluster kernel for up to ``ntok`` rows (raw tuple; see the module docstring)."""

    def __init__(
        self,
        num_ctas: int,
        ntok: int = WIDE_NTOK,
        max_rounds: int = WIDE_MAX_ROUNDS,
        num_stages: int = 7,
        debug: int = 0,
        delay: int = 0,
        delay_ns: int = 2000,
        trigger: str = "late",
        min_clusters: int = 0,
        tail_share: int = 0,
        acc_stages: int = 12,
        evict_fc1: str = "auto",
        l2pf: int = 0,
        b2_stages: int = 0,
    ):
        assert ntok % 8 == 0 and 8 <= ntok <= 32
        # rows routed per CTA: one per warp, warps 0..tpc-1 (<= 6: the MMA and TMA warps route too)
        assert ntok % CLUSTER == 0 and ntok // CLUSTER <= EPI_WARPS + 2
        assert 1 <= max_rounds <= 8
        assert evict_fc1 in ("auto", "first", "normal")
        super().__init__(
            num_ctas,
            num_stages=num_stages,
            debug=debug,
            delay=delay,
            delay_ns=delay_ns,
            finalize=False,
            trigger=trigger,
            min_clusters=min_clusters,
            acc_stages=min(acc_stages, TMEM_SFA_COL // 8),
        )
        self.acc_stages = acc_stages
        self.ntok = ntok
        self.max_rounds = max_rounds
        # 0: a partial last round spreads its experts over every cluster (as the 8-row
        # kernel); n: at most n clusters per expert in that round, the others skip it.
        self.tail_share = tail_share
        self.evict_fc1 = evict_fc1
        # L2PFW_* bits: bulk L2 prefetches the TMA warp issues ahead of its ring loads
        self.l2pfw = l2pf
        self.mma_inst_mn = (128, ntok)
        self.mma_tiler = (128, ntok, KTILE)
        # TMEM: acc_stages x ntok accumulator columns, then the A and B scale columns
        self.tmem_sfa_col = acc_stages * ntok
        self.tmem_sfb_col = self.tmem_sfa_col + 16
        self.tmem_cols = 32
        while self.tmem_cols < self.tmem_sfb_col + 16:
            self.tmem_cols *= 2
        assert self.tmem_cols <= 512
        # Per-instance geometry (bytes)
        self.tpc = ntok // CLUSTER  # rows routed per cluster CTA (one per warp)
        # Activation k-block quantization (six k-blocks per CTA, one per warp):
        # * tpc <= 4 (16 rows): warps 4, 6, 7 right away (k-blocks 0-2), routing warps 0-2 after
        #   the slot tables (k-blocks 3-5);
        # * tpc > 4 (24 rows: warps 0-5 route): warps 6, 7 right away (k-blocks 0-1), warps 0-3
        #   after the slot tables (k-blocks 2-5).
        self.route_mt = self.tpc > EPI_WARPS
        self.n_late_q = 4 if self.route_mt else QR_WARPS
        assert self.n_late_q <= EPI_WARPS
        self.max_slots = ntok * TOP_K
        self.kwords = ntok // 8  # packed top-k index words per slot (4 bits per token)
        self.b_stage = ntok * (KTILE // 2)  # one B stage: ntok rows x 128 B FP4
        self.sfb_chunk = 16 * ntok  # compact scale chunk of one 64-K MMA step
        self.sfb_stage = 4 * self.sfb_chunk
        self.sfb_bytes = (FC1_KB - 1) * self.sfb_stage + 3 * self.sfb_chunk + 512
        # FC2 operand stages: one per round (FC1 of every round, then FC2 of every round), or
        # ``b2_stages`` (2) with the rounds interleaved (FC1(r), then FC2(r - 1)) and a per-stage
        # "free" barrier the cluster CTAs' MMA commits complete
        self.interleave = b2_stages > 0
        assert b2_stages in (0, 2)
        self.b2_stages = b2_stages if self.interleave else max_rounds
        self.sfb2_bytes = (self.b2_stages - 1) * self.sfb_stage + 3 * self.sfb_chunk + 512
        self.kb_tx = self.b_stage + self.sfb_stage
        self.hstage_sf = ntok * 32
        self.hstage_bytes = self.hstage_sf + ntok * 4
        assert self.hstage_bytes % 16 == 0
        # FC2 operand bytes one cluster CTA receives per round (st.async complete-tx)
        self.b2_tx = CLUSTER * self.hstage_bytes
        self.b2_bar = FC1_KB
        self.b2f_bar = FC1_KB + self.b2_stages
        self.r_bar = self.b2f_bar + (self.b2_stages if self.interleave else 0)
        self.num_bar = self.r_bar + 1

    def _setup(self):
        self.tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            cutlass.Float4E2M1FN,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            cutlass.Float8E4M3FN,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_mn,
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (self.tiled_mma.thr_id.shape,)
        )
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, cutlass.Float4E2M1FN, self.num_stages
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            self.tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_stages
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, cutlass.Float4E2M1FN, FC1_KB
        )
        self.sfb_smem_layout_std = blockscaled_utils.make_smem_layout_sfb(
            self.tiled_mma, self.mma_tiler, self.sf_vec_size, FC1_KB
        )
        self.sfb_smem_layout_staged = cute.make_layout(
            self.sfb_smem_layout_std.shape,
            stride=((((16, 4), 0), (0, 1)), 0, self.sfb_chunk, self.sfb_stage),
        )
        self.b2_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, cutlass.Float4E2M1FN, self.b2_stages
        )
        sfb2_std = blockscaled_utils.make_smem_layout_sfb(
            self.tiled_mma, self.mma_tiler, self.sf_vec_size, self.b2_stages
        )
        self.sfb2_smem_layout_staged = cute.make_layout(
            sfb2_std.shape,
            stride=((((16, 4), 0), (0, 1)), 0, self.sfb_chunk, self.sfb_stage),
        )
        self.num_tma_load_bytes = A_STAGE_BYTES + SFA_STAGE_BYTES

    @cute.jit
    def run(
        self,
        w13_ptr: cute.Pointer,
        w13_sf_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        w2_sf_ptr: cute.Pointer,
        x_addr: Int64,
        logits_addr: Int64,
        bias_addr: Int64,
        alpha1_addr: Int64,
        scale_c1_addr: Int64,
        alpha2_addr: Int64,
        xgs_addr: Int64,
        rows_addr: Int64,
        raw_scale_addr: Int64,
        raw_idx_addr: Int64,
        out_addr: Int64,
        counter_addr: Int64,
        dbg_addr: Int64,
        w13_addr: Int64,
        w13_sf_addr: Int64,
        w2_addr: Int64,
        w2_sf_addr: Int64,
        spec_ids_addr: Int64,
        num_tokens: Int32,
        stream,
    ):
        """Same argument list as the 8-row kernel's ``run`` (``out_addr``, ``counter_addr`` and
        ``spec_ids_addr`` are unused)."""
        self._setup()
        w13 = cute.make_tensor(
            w13_ptr, cute.make_ordered_layout((2 * 256, HIDDEN, NUM_EXPERTS), order=(1, 0, 2))
        )
        w2 = cute.make_tensor(
            w2_ptr, cute.make_ordered_layout((HIDDEN, 256, NUM_EXPERTS), order=(1, 0, 2))
        )
        w13_sf = cute.make_tensor(
            w13_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(w13.shape, self.sf_vec_size)
        )
        w2_sf = cute.make_tensor(
            w2_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(w2.shape, self.sf_vec_size)
        )
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), self.tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        tma_atom_a1, tma_a1 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, w13, a_smem_layout, self.mma_tiler, self.tiled_mma, self.cluster_layout_vmnk.shape
        )
        tma_atom_sfa1, tma_sfa1 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            w13_sf,
            sfa_smem_layout,
            self.mma_tiler,
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tma_atom_a2, tma_a2 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, w2, a_smem_layout, self.mma_tiler, self.tiled_mma, self.cluster_layout_vmnk.shape
        )
        tma_atom_sfa2, tma_sfa2 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            w2_sf,
            sfa_smem_layout,
            self.mma_tiler,
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )

        @cute.struct
        class SharedStorage:
            ring_mbar: cute.struct.MemRange[cutlass.Int64, 2 * self.num_stages]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, 2 * self.acc_stages]
            b_mbar: cute.struct.MemRange[cutlass.Int64, self.num_bar]
            tmem_holding: cutlass.Int32
            tl_buf: cute.struct.MemRange[cutlass.Int64, TL_SLOTS]
            hstage: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int64, 2 * self.hstage_bytes // 8], 16
            ]
            misc: cute.struct.MemRange[cutlass.Int32, 16]
            sched: cute.struct.MemRange[cutlass.Int32, 4 * self.max_rounds]
            bitmap: cute.struct.MemRange[cutlass.Uint32, 8]
            topk_id: cute.struct.MemRange[cutlass.Int32, self.ntok * TOP_K]
            topk_w: cute.struct.MemRange[cutlass.Float32, self.ntok * TOP_K]
            slot_expert: cute.struct.MemRange[cutlass.Int32, self.max_slots]
            slot_mask: cute.struct.MemRange[cutlass.Uint32, self.max_slots]
            slot_k: cute.struct.MemRange[cutlass.Uint32, self.max_slots * self.kwords]
            expert_slot: cute.struct.MemRange[cutlass.Int32, NUM_EXPERTS]
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float4E2M1FN, cute.cosize(self.a_smem_layout_staged.outer)
                ],
                1024,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float8E4M3FN, cute.cosize(self.sfa_smem_layout_staged)
                ],
                1024,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float4E2M1FN, cute.cosize(self.b_smem_layout_staged.outer)
                ],
                1024,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, self.sfb_bytes], 1024
            ]
            sB2: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float4E2M1FN, cute.cosize(self.b2_smem_layout_staged.outer)
                ],
                1024,
            ]
            sSFB2: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, self.sfb2_bytes], 1024
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            self.tiled_mma,
            tma_atom_a1,
            tma_a1,
            tma_atom_sfa1,
            tma_sfa1,
            tma_atom_a2,
            tma_a2,
            tma_atom_sfa2,
            tma_sfa2,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.sfb_smem_layout_std,
            self.b2_smem_layout_staged,
            self.sfb2_smem_layout_staged,
            x_addr,
            logits_addr,
            bias_addr,
            alpha1_addr,
            scale_c1_addr,
            alpha2_addr,
            xgs_addr,
            rows_addr,
            raw_scale_addr,
            raw_idx_addr,
            dbg_addr,
            w13_addr,
            w13_sf_addr,
            w2_addr,
            w2_sf_addr,
            num_tokens,
        ).launch(
            grid=[self.num_ctas, 1, 1],
            block=[NUM_THREADS, 1, 1],
            cluster=[CLUSTER, 1, 1],
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=True,
        )

    # ------------------------------------------------------------------
    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a1: cute.CopyAtom,
        mA1: cute.Tensor,
        tma_atom_sfa1: cute.CopyAtom,
        mSFA1: cute.Tensor,
        tma_atom_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        tma_atom_sfa2: cute.CopyAtom,
        mSFA2: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfb_smem_layout_staged: cute.Layout,
        sfb_smem_layout_std: cute.Layout,
        b2_smem_layout_staged: cute.ComposedLayout,
        sfb2_smem_layout_staged: cute.Layout,
        x_addr: Int64,
        logits_addr: Int64,
        bias_addr: Int64,
        alpha1_addr: Int64,
        scale_c1_addr: Int64,
        alpha2_addr: Int64,
        xgs_addr: Int64,
        rows_addr: Int64,
        raw_scale_addr: Int64,
        raw_idx_addr: Int64,
        dbg_addr: Int64,
        w13_addr: Int64,
        w13_sf_addr: Int64,
        w2_addr: Int64,
        w2_sf_addr: Int64,
        num_tokens: Int32,
    ):
        NT = self.ntok
        R = self.max_rounds
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        bidx, _, _ = cute.arch.block_idx()
        grid, _, _ = cute.arch.grid_dim()
        bidx = Int32(bidx)
        rk = ptx.cluster_ctarank()
        cl = bidx // CLUSTER
        ncl = Int32(grid) // CLUSTER

        if warp_idx == TMA_WARP:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a1)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_sfa1)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a2)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_sfa2)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        ring = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ring_mbar.data_ptr(),
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=A_STAGE_BYTES + SFA_STAGE_BYTES,
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=self.acc_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, EPI_WARPS),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        b_mbar = storage.b_mbar.data_ptr()
        if warp_idx == MMA_WARP:
            with cute.arch.elect_one():
                for kb in cutlass.range_constexpr(FC1_KB):
                    cute.arch.mbarrier_init(b_mbar + kb, 1)
                for rho in cutlass.range_constexpr(self.b2_stages):
                    cute.arch.mbarrier_init(b_mbar + self.b2_bar + rho, 1)
                if cutlass.const_expr(self.interleave):
                    for rho in cutlass.range_constexpr(self.b2_stages):
                        cute.arch.mbarrier_init(b_mbar + self.b2f_bar + rho, CLUSTER)
                cute.arch.mbarrier_init(b_mbar + self.r_bar, 1)
                # k-blocks quantized by a peer complete on its bulk copies
                for kb in cutlass.range_constexpr(FC1_KB):
                    if Int32(kb // KB_PER_CTA) != rk:
                        ptx.mbar_arrive_expect_tx(Int32((b_mbar + kb).toint()), Int32(self.kb_tx))
                # each round's FC2 operand: the four FC1 tiles of the cluster (st.async); with
                # interleaved rounds, a stage's later uses are armed by the MMA warp
                for rho in cutlass.range_constexpr(self.b2_stages):
                    ptx.mbar_arrive_expect_tx(
                        Int32((b_mbar + self.b2_bar + rho).toint()), Int32(self.b2_tx)
                    )
                # the routing of every row of the call: top-k IDs and weights (st.async)
                ptx.mbar_arrive_expect_tx(
                    Int32((b_mbar + self.r_bar).toint()), num_tokens * Int32(TOP_K * 8)
                )
        cute.arch.mbarrier_init_fence()
        # Peers store into this CTA's shared memory and complete its barriers: their
        # initialization must be visible cluster-wide first (cluster_wait below).
        cute.arch.cluster_arrive_relaxed()

        if warp_idx == 0:
            cute.arch.alloc_tmem(self.tmem_cols, storage.tmem_holding)

        s_misc = storage.misc.get_tensor(cute.make_layout(16))
        s_sched = storage.sched.get_tensor(cute.make_layout(4 * R))
        s_bitmap = storage.bitmap.get_tensor(cute.make_layout(8))
        s_topk_id = storage.topk_id.get_tensor(cute.make_layout(NT * TOP_K))
        s_topk_w = storage.topk_w.get_tensor(cute.make_layout(NT * TOP_K))
        s_slot_expert = storage.slot_expert.get_tensor(cute.make_layout(self.max_slots))
        s_slot_mask = storage.slot_mask.get_tensor(cute.make_layout(self.max_slots))
        s_slot_k = storage.slot_k.get_tensor(cute.make_layout(self.max_slots * self.kwords))
        s_expert_slot = storage.expert_slot.get_tensor(cute.make_layout(NUM_EXPERTS))

        s_expert_slot[tidx] = Int32(-1)
        for it in cutlass.range_constexpr(
            (self.max_slots * self.kwords + NUM_THREADS - 1) // NUM_THREADS
        ):
            q = tidx + it * NUM_THREADS
            if q < self.max_slots * self.kwords:
                s_slot_k[q] = Uint32(0)
        if tidx < self.max_slots:
            s_slot_mask[tidx] = Uint32(0)
        if tidx < 16:
            s_misc[tidx] = Int32(0)
        if cutlass.const_expr(self.debug & DEBUG_TIMELINE):
            if tidx < TL_SLOTS:
                ptx.sts_u64(Int32(storage.tl_buf.data_ptr().toint()) + tidx * 8, Int64(0))
        if tidx < 8:
            s_bitmap[tidx] = Uint32(0)
        bias_r = cute.make_rmem_tensor((8,), Float32)
        if warp_idx < self.tpc:
            for j in cutlass.range_constexpr(8):
                bias_r[j] = ptx.bf16x2_to_f32(ptx.ld_nc_u16(bias_addr + (lane + 32 * j) * 2), False)
        cute.arch.sync_threads()

        tl = cutlass.const_expr(self.debug & DEBUG_TIMELINE)
        tl_s = Int32(storage.tl_buf.data_ptr().toint())
        if tidx == 0:
            _stamp(tl, tl_s, XT_ENTRY)
            if cutlass.const_expr(tl):
                ptx.sts_u64(tl_s + XT_GT0 * 8, ptx.globaltimer_u64())
        cute.arch.griddepcontrol_wait()
        if tidx == 0:
            _stamp(tl, tl_s, XT_PDL)
        # Six warps quantize this CTA's six activation k-blocks, one each: warps 4, 6, 7 (k-blocks
        # 0-2) as soon as their rows arrive, warps 0-2 (k-blocks 3-5) after routing. Each loads
        # its k-block of every row into registers (the routing warps behind their logits). The
        # TMA warp (5) does not quantize: it starts the weight stream as soon as the expert bitmap
        # is known.
        if cutlass.const_expr(self.route_mt):
            is_q = warp_idx > TMA_WARP
            is_rq = warp_idx < self.n_late_q
            qi = warp_idx + (KB_PER_CTA - self.n_late_q)
            if warp_idx > TMA_WARP:
                qi = warp_idx - (TMA_WARP + 1)
        else:
            is_q = (warp_idx == MMA_WARP) | (warp_idx > TMA_WARP)
            is_rq = warp_idx < QR_WARPS
            qi = warp_idx + (KB_PER_CTA - QR_WARPS)
            if warp_idx == MMA_WARP:
                qi = Int32(0)
            if warp_idx > TMA_WARP:
                qi = warp_idx - TMA_WARP
        kb_q = rk * KB_PER_CTA + qi
        xa = cute.make_rmem_tensor((NT * 4,), Uint32)
        gs = Float32(0.0)
        if is_q:
            gs = ptx.ld_nc_f32(xgs_addr)
            self._load_x(xa, x_addr, kb_q, lane, num_tokens)
            if (warp_idx == _Q_STAMP_WARP[self.route_mt]) & (lane == 0):
                _stamp(tl, tl_s, XW_X_ISSUED)
        else:
            if is_rq:
                gs = ptx.ld_nc_f32(xgs_addr)
            # Every CTA of the cluster has initialized its barriers: remote stores, copies and
            # arrivals may start. (The quantizing warps wait right before their first copy.)
            cute.arch.cluster_wait()
        if cutlass.const_expr(self.trigger == "early"):
            cute.arch.griddepcontrol_launch_dependents()

        # -------- routing: CTA rk routes rows [rk * tpc, (rk + 1) * tpc), one per warp 0..tpc-1,
        # and stores each row's top-k IDs and weights into every cluster CTA --------
        if warp_idx < self.tpc:
            self._route_send(
                warp_idx,
                rk * self.tpc + warp_idx,
                lane,
                num_tokens,
                logits_addr,
                bias_r,
                storage,
                b_mbar,
                xa,
                x_addr,
                kb_q,
                is_rq,
            )
        # -------- quantization (warps 4, 6, 7; or 6, 7), concurrently --------
        if is_q:
            self._xcw_quantize_kb(
                warp_idx, lane, kb_q, xa, gs, num_tokens, storage, b_mbar, rk, True
            )
        else:
            # -------- slot tables + round schedule: warps 0-3 (the TMA warp joins the bitmap;
            # with 24 rows the MMA warp routes but does not take part) --------
            slot_args = (
                warp_idx,
                tidx,
                lane,
                num_tokens,
                cl,
                ncl,
                rk,
                storage,
                b_mbar,
                s_topk_id,
                s_bitmap,
                s_slot_expert,
                s_expert_slot,
                s_sched,
                s_misc,
                xa,
                kb_q,
                gs,
            )
            if cutlass.const_expr(self.route_mt):
                if warp_idx != MMA_WARP:
                    self._xcw_slot_tables(*slot_args)
            else:
                self._xcw_slot_tables(*slot_args)
        if warp_idx == MMA_WARP:
            ptx.bar_sync(BAR_SLOTS_MMA, PUB_THREADS)
        num_slots = s_misc[0]
        rounds = s_misc[1] - s_misc[2]

        if warp_idx == TMA_WARP:
            self._xcw_tma_producer(
                tma_atom_a1,
                mA1,
                tma_atom_sfa1,
                mSFA1,
                tma_atom_a2,
                mA2,
                tma_atom_sfa2,
                mSFA2,
                a_smem_layout_staged,
                sfa_smem_layout_staged,
                tiled_mma,
                cluster_layout_vmnk,
                storage,
                ring,
                s_slot_expert,
                s_sched,
                s_misc,
                s_bitmap,
                rk,
                cl,
                ncl,
                w13_addr,
                w13_sf_addr,
                w2_addr,
                w2_sf_addr,
            )
        if warp_idx == MMA_WARP:
            self._xcw_mma_issuer(
                tiled_mma,
                storage,
                ring,
                acc_pipe,
                b_mbar,
                a_smem_layout_staged,
                sfa_smem_layout_staged,
                b_smem_layout_staged,
                sfb_smem_layout_staged,
                sfb_smem_layout_std,
                b2_smem_layout_staged,
                sfb2_smem_layout_staged,
                s_sched,
                rounds,
            )

        if bidx == 0:
            for it in cutlass.range_constexpr((NT * TOP_K + NUM_THREADS - 1) // NUM_THREADS):
                q = tidx + it * NUM_THREADS
                if q < NT * TOP_K:
                    if q // TOP_K < num_tokens:
                        ptx.st_u16(raw_scale_addr + q * 2, ptx.bf16_bits(s_topk_w[q]))
                        ptx.st_u32(raw_idx_addr + q * 4, Uint32(q))
        if cutlass.const_expr(self.debug & DEBUG_ROUTING):
            if bidx == 0:
                if tidx < NT * TOP_K:
                    ptx.st_u32(dbg_addr + tidx * 4, Uint32(s_topk_id[tidx]))
                    ptx.st_f32(dbg_addr + 4 * NT * TOP_K + tidx * 4, s_topk_w[tidx])
                if tidx < self.max_slots:
                    ptx.st_u32(dbg_addr + 8 * NT * TOP_K + tidx * 4, Uint32(s_slot_expert[tidx]))
                    ptx.st_u32(dbg_addr + 12 * NT * TOP_K + tidx * 4, s_slot_mask[tidx])
                if tidx == 0:
                    ptx.st_u32(dbg_addr + 16 * NT * TOP_K, Uint32(num_slots))

        if warp_idx < EPI_WARPS:
            self._xcw_epilogue(
                tiled_mma,
                tidx,
                warp_idx,
                lane,
                storage,
                acc_pipe,
                b_mbar,
                s_slot_expert,
                s_slot_mask,
                s_slot_k,
                s_sched,
                rk,
                rounds,
                num_tokens,
                alpha1_addr,
                scale_c1_addr,
                alpha2_addr,
                rows_addr,
            )
        # No CTA leaves while a peer may still store into its shared memory.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp_idx < EPI_WARPS:
            if cutlass.const_expr(self.debug & DEBUG_TIMELINE):
                ptx.bar_sync(BAR_EPI, 32 * EPI_WARPS)
                if tidx == 0:
                    _stamp(tl, tl_s, XT_EXIT)
                    ptx.sts_u64(tl_s + XW_FC1_ROUNDS * 8, Int64(rounds))
                    ptx.sts_u64(tl_s + XW_GT_EXIT * 8, ptx.globaltimer_u64())
                ptx.bar_sync(BAR_EPI, 32 * EPI_WARPS)
                if tidx < TL_SLOTS:
                    ptx.st_u64(
                        dbg_addr + TL_BYTE_BASE + (bidx * TL_SLOTS + tidx) * 8,
                        ptx.lds_u64(tl_s + tidx * 8),
                    )
            if warp_idx == 0:
                tmem_ptr = cute.arch.retrieve_tmem_ptr(
                    Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding
                )
                cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)

    # ------------------------------------------------------------------
    @cute.jit
    def _xcw_slot_tables(
        self,
        warp_idx,
        tidx,
        lane,
        num_tokens,
        cl,
        ncl,
        rk,
        storage,
        b_mbar,
        s_topk_id,
        s_bitmap,
        s_slot_expert,
        s_expert_slot,
        s_sched,
        s_misc,
        xa,
        kb_q,
        gs,
    ):
        """Warps 0-3 and the TMA warp (``SLOT_THREADS`` threads, named barrier ``BAR_SLOTS``)
        wait for every row's routing (st.async from the cluster) and build the expert bitmap; the
        TMA warp then leaves (it starts its first round from the bitmap) and warps 0-3 (barrier
        ``BAR_EPI``) build the slot tables (slot -> expert, expert -> slot, per-slot token mask
        and packed top-k index) and this cluster's round schedule. The quantizing warps do not
        take part."""
        NT = self.ntok
        tl = cutlass.const_expr(self.debug & DEBUG_TIMELINE)
        tl_s = Int32(storage.tl_buf.data_ptr().toint())
        st = tidx
        if warp_idx == TMA_WARP:
            st = 32 * EPI_WARPS + lane
        # every row's routing has arrived (peers' st.async complete this barrier at cluster scope)
        while not prims.mbarrier_try_wait_parity(
            b_mbar + self.r_bar,
            0,
            scope=prims.MBarrierScope.CLUSTER,
            order=prims.MemOrder.RELAXED,
        ):
            pass
        prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)
        if st == 0:
            _stamp(tl, tl_s, XW_R_RECV)
        bitmap_s = Int32(storage.bitmap.data_ptr().toint())
        for it in cutlass.range_constexpr((NT * TOP_K + SLOT_THREADS - 1) // SLOT_THREADS):
            q = st + it * SLOT_THREADS
            if q < NT * TOP_K:
                if q // TOP_K < num_tokens:
                    e = s_topk_id[q]
                    ptx.atom_or_shared_u32(bitmap_s + (e // 32) * 4, Uint32(1) << Uint32(e % 32))
        ptx.bar_sync(BAR_SLOTS, SLOT_THREADS)
        if warp_idx != TMA_WARP:
            total = Int32(0)
            for w in cutlass.range_constexpr(8):
                total = total + ptx.popc_u32(s_bitmap[w])
            for it in cutlass.range_constexpr((NUM_EXPERTS + EPI_THREADS - 1) // EPI_THREADS):
                e = st + it * EPI_THREADS
                if e < NUM_EXPERTS:
                    bw = s_bitmap[e // 32]
                    prefix = Int32(0)
                    for w in cutlass.range_constexpr(8):
                        if w < e // 32:
                            prefix = prefix + ptx.popc_u32(s_bitmap[w])
                    below = bw & ((Uint32(1) << Uint32(e % 32)) - Uint32(1))
                    prefix = prefix + ptx.popc_u32(below)
                    if ((bw >> Uint32(e % 32)) & Uint32(1)) != Uint32(0):
                        s_slot_expert[prefix] = e
                        s_expert_slot[e] = prefix
            if st < self.max_rounds:
                # thread rho: this cluster's round rho
                self._round_schedule(st, total, cl, ncl, rk, s_sched, s_misc)
            if st == 0:
                s_misc[0] = total
            ptx.bar_sync(BAR_EPI, EPI_THREADS)
            slot_k_s = Int32(storage.slot_k.data_ptr().toint())
            slot_mask_s = Int32(storage.slot_mask.data_ptr().toint())
            for it in cutlass.range_constexpr((NT * TOP_K + EPI_THREADS - 1) // EPI_THREADS):
                q = st + it * EPI_THREADS
                if q < NT * TOP_K:
                    t = q // TOP_K
                    k = q % TOP_K
                    if t < num_tokens:
                        e = s_topk_id[q]
                        sl = s_expert_slot[e]
                        ptx.atom_or_shared_u32(
                            slot_k_s + (sl * self.kwords + t // 8) * 4,
                            Uint32(k) << Uint32(4 * (t % 8)),
                        )
                        ptx.atom_or_shared_u32(slot_mask_s + sl * 4, Uint32(1) << Uint32(t))
            ptx.bar_sync(BAR_EPI, EPI_THREADS)
            if st == 0:
                _stamp(tl, tl_s, XW_SLOTS)
            # release the tables to the MMA and TMA warps (named barriers, producer side)
            ptx.bar_arrive(BAR_SLOTS_MMA, PUB_THREADS)
            ptx.bar_arrive(BAR_SLOTS_TMA, PUB_THREADS)
            if warp_idx < self.n_late_q:
                # this routing warp's activation k-block
                self._xcw_quantize_kb(
                    warp_idx, lane, kb_q, xa, gs, num_tokens, storage, b_mbar, rk, False
                )

    # ------------------------------------------------------------------
    @cute.jit
    def _round_schedule(self, rho, num_slots, cl, ncl, rk, s_sched, s_misc):
        """Round ``rho`` of cluster ``cl`` (one thread per round): slots
        ``[rho * nact, (rho + 1) * nact)`` of the ``nact`` working clusters; a partial last round
        spreads its experts over the clusters (an expert served by r clusters splits its FC2 tiles
        r ways; at most ``tail_share`` when set, the other clusters skip the round). Writes
        ``(slot, share, t_lo, t_hi)`` to ``s_sched[4 rho ..]``; thread 0 writes the round count to
        ``s_misc[1]``, the last round's thread a skipped last round to ``s_misc[2]``."""
        nact = ncl
        if cutlass.const_expr(self.min_clusters > 0):
            if num_slots <= ncl:
                nact = cutlass.max(num_slots, Int32(self.min_clusters))
                nact = cutlass.min(nact, ncl)
        rounds = (num_slots + nact - 1) // nact
        if cl >= nact:
            rounds = Int32(0)
        base = rho * nact
        count = cutlass.min(num_slots - base, nact)
        count = cutlass.max(count, Int32(1))
        i = cl
        j = Int32(0)
        nshare = Int32(1)
        if count < nact:
            i = cl % count
            j = cl // count
            nshare = (nact - 1 - i) // count + 1
        drop = Int32(0)
        if cutlass.const_expr(self.tail_share > 0):
            nshare = cutlass.min(nshare, Int32(self.tail_share))
            if j >= nshare:
                if rho == rounds - 1:
                    drop = Int32(1)
                j = Int32(0)
        a = Int32(0)
        n = Int32(FC2_MT)
        if nshare > 1:
            a = (j * FC2_MT) // nshare
            n = ((j + 1) * FC2_MT) // nshare - a
        s_sched[4 * rho + 0] = base + i
        s_sched[4 * rho + 1] = nshare
        s_sched[4 * rho + 2] = a + (rk * n) // CLUSTER
        s_sched[4 * rho + 3] = a + ((rk + 1) * n) // CLUSTER
        if rho == 0:
            s_misc[1] = rounds
        if drop != 0:
            s_misc[2] = drop

    # ------------------------------------------------------------------
    @cute.jit
    def _route_send(
        self,
        w,
        t,
        lane,
        num_tokens,
        logits_addr,
        bias_r,
        storage,
        b_mbar,
        xa,
        x_addr,
        kb_q,
        is_rq,
    ):
        """Route row ``t`` (warp ``w``) with the 8-row kernel's ``_route_one`` arithmetic (native
        SigmoidBias + ScaledSumNormalize top-8; the same operations in the same order) and store
        its top-k IDs and weights into every cluster CTA's tables with ``st.async``, completing
        each CTA's routing barrier. A row at or beyond ``num_tokens`` sends nothing."""
        tl = cutlass.const_expr(self.debug & DEBUG_TIMELINE)
        tl_s = Int32(storage.tl_buf.data_ptr().toint())
        st0 = (w == 0) & (lane == 0)
        lg = cute.make_rmem_tensor((8,), Float32)
        if t < num_tokens:
            for j in cutlass.range_constexpr(8):
                lg[j] = ptx.ld_nc_f32(logits_addr + (t * NUM_EXPERTS + lane + 32 * j) * 4)
        if is_rq:
            # this warp's activation k-block, quantized after routing
            self._load_x(xa, x_addr, kb_q, lane, num_tokens)
        if t < num_tokens:
            hi = cute.make_rmem_tensor((8,), Uint32)
            sg = cute.make_rmem_tensor((8,), Float32)
            for j in cutlass.range_constexpr(8):
                s = Float32(0.5) * cute.math.tanh(Float32(0.5) * lg[j]) + Float32(0.5)
                score = s + bias_r[j]
                sg[j] = score - bias_r[j]
                bits = ptx.f32_bits(score)
                tw = bits ^ Uint32(0x80000000)
                if (bits >> Uint32(31)) != Uint32(0):
                    tw = bits ^ Uint32(0xFFFFFFFF)
                hi[j] = tw
            if cutlass.const_expr(tl):
                acc_dbg = Uint32(0)
                for j in cutlass.range_constexpr(8):
                    acc_dbg = acc_dbg ^ hi[j]
                ptx.sts_u32(tl_s + 8 * XW_SINK, acc_dbg)
                if st0:
                    _stamp(tl, tl_s, XW_R_LG)
            # The native selection takes, eight times, the largest key (hi, lo = 65535 - expert)
            # among the not yet taken candidates of the warp. Each lane first sorts its eight
            # candidates by key (descending; keys are unique), so its best available candidate is
            # always its head: every step is then two warp maxima over the heads and a pop of the
            # winner's head -- the same winners in the same order as the native scan.
            lo = cute.make_rmem_tensor((8,), Uint32)
            for j in cutlass.range_constexpr(8):
                lo[j] = Uint32(65535 - (lane + 32 * j))
            for ca, cb in _SORT8:
                swap = (hi[cb] > hi[ca]) | ((hi[cb] == hi[ca]) & (lo[cb] > lo[ca]))
                if swap:
                    th = hi[ca]
                    tlo = lo[ca]
                    tsg = sg[ca]
                    hi[ca] = hi[cb]
                    lo[ca] = lo[cb]
                    sg[ca] = sg[cb]
                    hi[cb] = th
                    lo[cb] = tlo
                    sg[cb] = tsg
            sel_e = cute.make_rmem_tensor((8,), Int32)
            sig = cute.make_rmem_tensor((8,), Float32)
            for k in cutlass.range_constexpr(8):
                bh = hi[0]
                bl = lo[0]
                bs = sg[0]
                mh = ptx.redux_max_u32(bh)
                lo_c = Uint32(0)
                if bh == mh:
                    lo_c = bl
                ml = ptx.redux_max_u32(lo_c)
                win = Int32(65535) - Int32(ml)
                if (win % 32) == lane:
                    # pop this lane's head; an exhausted lane's head is (0, 0), as the native
                    # scan's initial key
                    for j in cutlass.range_constexpr(7):
                        hi[j] = hi[j + 1]
                        lo[j] = lo[j + 1]
                        sg[j] = sg[j + 1]
                    hi[7] = Uint32(0)
                    lo[7] = Uint32(0)
                sel_e[k] = win
                sig[k] = cute.arch.shuffle_sync(bs, win % 32)
            # Butterfly order of the native warp reduction over lanes 0..7.
            total = ((sig[0] + sig[4]) + (sig[2] + sig[6])) + (
                (sig[1] + sig[5]) + (sig[3] + sig[7])
            )
            if lane < TOP_K:
                my_sig = sig[0]
                my_e = sel_e[0]
                for k in cutlass.range_constexpr(1, 8):
                    if lane == k:
                        my_sig = sig[k]
                        my_e = sel_e[k]
                wgt = ptx.bf16_round_p((my_sig * Float32(ROUTED_SCALING)) / total)
                id_s = Int32(storage.topk_id.data_ptr().toint()) + (t * TOP_K + lane) * 4
                w_s = Int32(storage.topk_w.data_ptr().toint()) + (t * TOP_K + lane) * 4
                rbar = Int32((b_mbar + self.r_bar).toint())
                for d in cutlass.range_constexpr(CLUSTER):
                    bar_d = ptx.mapa_u32(rbar, Int32(d))
                    ptx.st_async_b32(ptx.mapa_u32(id_s, Int32(d)), Uint32(my_e), bar_d)
                    ptx.st_async_b32(ptx.mapa_u32(w_s, Int32(d)), ptx.f32_bits(wgt), bar_d)
        if st0:
            _stamp(tl, tl_s, XW_R_SENT)

    # ------------------------------------------------------------------
    @cute.jit
    def _xcw_tma_producer(
        self,
        tma_atom_a1,
        mA1,
        tma_atom_sfa1,
        mSFA1,
        tma_atom_a2,
        mA2,
        tma_atom_sfa2,
        mSFA2,
        a_smem_layout_staged,
        sfa_smem_layout_staged,
        tiled_mma,
        cluster_layout_vmnk,
        storage,
        ring,
        s_slot_expert,
        s_sched,
        s_misc,
        s_bitmap,
        rk,
        cl,
        ncl,
        w13_addr,
        w13_sf_addr,
        w2_addr,
        w2_sf_addr,
    ):
        """TMA warp: FC1 tile ``rk`` of every round's expert (all k-blocks), then this CTA's FC2
        tiles of every round, through the weight ring. Rounds are a run-time loop over the
        schedule in shared memory (one copy of the code for every round)."""
        tl = cutlass.const_expr(self.debug & DEBUG_TIMELINE)
        tl_s = Int32(storage.tl_buf.data_ptr().toint())
        lane0 = cute.arch.lane_idx() == 0
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        thr_mma = tiled_mma.get_slice(0)
        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        gA1 = cute.local_tile(mA1, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSFA1 = cute.local_tile(
            mSFA1, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gA2 = cute.local_tile(mA2, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSFA2 = cute.local_tile(
            mSFA2, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        tAsA, tAgA1 = cute.nvgpu.cpasync.tma_partition(
            tma_atom_a1,
            0,
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gA1), 0, 3),
        )
        tAsSFA, tAgSFA1 = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfa1,
            0,
            a_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gSFA1), 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA1 = cute.filter_zeros(tAgSFA1)
        _, tAgA2 = cute.nvgpu.cpasync.tma_partition(
            tma_atom_a2,
            0,
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gA2), 0, 3),
        )
        _, tAgSFA2 = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfa2,
            0,
            a_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gSFA2), 0, 3),
        )
        tAgSFA2 = cute.filter_zeros(tAgSFA2)

        state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_stages)
        # With at least one distinct expert per cluster, round 0 of cluster cl serves slot cl
        # (the cl-th set bit of the expert bitmap), so its FC1 loads start before the slot
        # tables and the schedule are built; the schedule is read after round 0's FC1.
        lane = cute.arch.lane_idx()
        total = Int32(0)
        cum = Int32(0)
        e0 = Int32(0)
        for w in cutlass.range_constexpr(8):
            word = s_bitmap[w]
            c = ptx.popc_u32(word)
            r = cl - cum
            if (r >= 0) & (r < c):
                # lane l holds bit l: the r-th set bit of the word
                bit = (word >> Uint32(lane)) & Uint32(1)
                below = ptx.popc_u32(word & ((Uint32(1) << Uint32(lane)) - Uint32(1)))
                hit = Uint32(0)
                if (bit != Uint32(0)) & (below == r):
                    hit = Uint32(1)
                lanes = ptx.ballot_u32(hit)
                # one lane hits: its index is popc(lanes - 1)
                e0 = Int32(32 * w) + ptx.popc_u32(lanes - Uint32(1))
            cum = cum + c
            total = total + c
        fast = total >= ncl
        synced = Int32(1)
        rounds = Int32(1)
        if fast:
            synced = Int32(0)
        else:
            ptx.bar_sync(BAR_SLOTS_TMA, PUB_THREADS)
            rounds = s_misc[1] - s_misc[2]
        if cutlass.const_expr(self.interleave):
            # Rounds interleaved: FC1(it), then FC2(it - 1) (the FC2 operand ring has two stages).
            it = Int32(0)
            while it <= rounds:
                if it < rounds:
                    rho = it
                    expert = e0
                    if synced != 0:
                        expert = s_slot_expert[s_sched[4 * rho + 0]]
                    policy = Int64(L2_EVICT_FIRST)
                    if cutlass.const_expr(self.evict_fc1 == "normal"):
                        policy = Int64(L2_EVICT_NORMAL)
                    if cutlass.const_expr(self.evict_fc1 == "auto"):
                        if synced != 0:
                            if s_sched[4 * rho + 1] > 1:
                                policy = Int64(L2_EVICT_NORMAL)
                    kb = Int32(0)
                    while kb < FC1_KB:
                        ring.producer_acquire(state)
                        bar = ring.producer_get_barrier(state)
                        if (rho == 0) & (kb == 0):
                            if lane0:
                                _stamp(tl, tl_s, XW_TMA_FIRST)
                        cute.copy(
                            tma_atom_a1,
                            tAgA1[(None, rk, kb, expert)],
                            tAsA[(None, state.index)],
                            tma_bar_ptr=bar,
                            cache_policy=policy,
                        )
                        cute.copy(
                            tma_atom_sfa1,
                            tAgSFA1[(None, rk, kb, expert)],
                            tAsSFA[(None, state.index)],
                            tma_bar_ptr=bar,
                            cache_policy=policy,
                        )
                        state.advance()
                        kb = kb + 1
                    if rho == 0:
                        if lane0:
                            _stamp(tl, tl_s, XT_TMA_FC1_R0)
                    if synced == 0:
                        ptx.bar_sync(BAR_SLOTS_TMA, PUB_THREADS)
                        rounds = s_misc[1] - s_misc[2]
                        synced = Int32(1)
                if it >= 1:
                    j = it - 1
                    expert = s_slot_expert[s_sched[4 * j + 0]]
                    t = s_sched[4 * j + 2]
                    t_end = s_sched[4 * j + 3]
                    while t < t_end:
                        ring.producer_acquire(state)
                        bar = ring.producer_get_barrier(state)
                        cute.copy(
                            tma_atom_a2,
                            tAgA2[(None, t, 0, expert)],
                            tAsA[(None, state.index)],
                            tma_bar_ptr=bar,
                            cache_policy=Int64(L2_EVICT_FIRST),
                        )
                        cute.copy(
                            tma_atom_sfa2,
                            tAgSFA2[(None, t, 0, expert)],
                            tAsSFA[(None, state.index)],
                            tma_bar_ptr=bar,
                            cache_policy=Int64(L2_EVICT_FIRST),
                        )
                        state.advance()
                        t = t + 1
                it = it + 1
        else:
            # FC1: tile rk of each round's expert, all k-blocks. A weight read by several clusters
            # stays in L2 for the others (evict-normal).
            rho = Int32(0)
            while rho < rounds:
                expert = e0
                if synced != 0:
                    expert = s_slot_expert[s_sched[4 * rho + 0]]
                if cutlass.const_expr(self.l2pfw & L2PFW_FC1):
                    self._pf_fc1(expert, rk, w13_addr, w13_sf_addr)
                if cutlass.const_expr(self.l2pfw & L2PFW_FC1_NEXT):
                    if rho == 0:
                        self._pf_fc1(expert, rk, w13_addr, w13_sf_addr)
                    if synced != 0:
                        if rho + 1 < rounds:
                            self._pf_fc1(
                                s_slot_expert[s_sched[4 * (rho + 1) + 0]], rk, w13_addr, w13_sf_addr
                            )
                policy = Int64(L2_EVICT_FIRST)
                if cutlass.const_expr(self.evict_fc1 == "normal"):
                    policy = Int64(L2_EVICT_NORMAL)
                if cutlass.const_expr(self.evict_fc1 == "auto"):
                    if synced != 0:
                        if s_sched[4 * rho + 1] > 1:
                            policy = Int64(L2_EVICT_NORMAL)
                kb = Int32(0)
                while kb < FC1_KB:
                    ring.producer_acquire(state)
                    bar = ring.producer_get_barrier(state)
                    if (rho == 0) & (kb == 0):
                        if lane0:
                            _stamp(tl, tl_s, XW_TMA_FIRST)
                    cute.copy(
                        tma_atom_a1,
                        tAgA1[(None, rk, kb, expert)],
                        tAsA[(None, state.index)],
                        tma_bar_ptr=bar,
                        cache_policy=policy,
                    )
                    cute.copy(
                        tma_atom_sfa1,
                        tAgSFA1[(None, rk, kb, expert)],
                        tAsSFA[(None, state.index)],
                        tma_bar_ptr=bar,
                        cache_policy=policy,
                    )
                    state.advance()
                    kb = kb + 1
                if rho == 0:
                    if lane0:
                        _stamp(tl, tl_s, XT_TMA_FC1_R0)
                if synced == 0:
                    ptx.bar_sync(BAR_SLOTS_TMA, PUB_THREADS)
                    rounds = s_misc[1] - s_misc[2]
                    synced = Int32(1)
                rho = rho + 1
            if lane0:
                _stamp(tl, tl_s, XT_TMA_FC1)
            if cutlass.const_expr(self.l2pfw & L2PFW_FC2):
                rho = Int32(0)
                while rho < rounds:
                    e2 = Int64(s_slot_expert[s_sched[4 * rho + 0]])
                    t = s_sched[4 * rho + 2] + cute.arch.lane_idx()
                    if t < s_sched[4 * rho + 3]:
                        ptx.prefetch_l2_bulk(
                            w2_addr + e2 * W2_EXPERT_BYTES + Int64(t) * Int64(W2_TILE_BYTES),
                            Int32(W2_TILE_BYTES),
                        )
                        ptx.prefetch_l2_bulk(
                            w2_sf_addr
                            + e2 * W2_SF_EXPERT_BYTES
                            + Int64(t) * Int64(W2_SF_TILE_BYTES),
                            Int32(W2_SF_TILE_BYTES),
                        )
                    rho = rho + 1
            rho = Int32(0)
            while rho < rounds:
                expert = s_slot_expert[s_sched[4 * rho + 0]]
                t = s_sched[4 * rho + 2]
                t_end = s_sched[4 * rho + 3]
                while t < t_end:
                    ring.producer_acquire(state)
                    bar = ring.producer_get_barrier(state)
                    cute.copy(
                        tma_atom_a2,
                        tAgA2[(None, t, 0, expert)],
                        tAsA[(None, state.index)],
                        tma_bar_ptr=bar,
                        cache_policy=Int64(L2_EVICT_FIRST),
                    )
                    cute.copy(
                        tma_atom_sfa2,
                        tAgSFA2[(None, t, 0, expert)],
                        tAsSFA[(None, state.index)],
                        tma_bar_ptr=bar,
                        cache_policy=Int64(L2_EVICT_FIRST),
                    )
                    state.advance()
                    t = t + 1
                rho = rho + 1
        if lane0:
            _stamp(tl, tl_s, XT_TMA_FC2)
        ring.producer_tail(state)

    # ------------------------------------------------------------------
    @cute.jit
    def _pf_fc1(self, expert, rk, w13_addr, w13_sf_addr):
        """Bulk L2 prefetch of FC1 tile ``rk`` of ``expert`` (128 contiguous weight rows, one
        12 KB chunk per lane) and, by lane 0, the tile's scales."""
        lane = cute.arch.lane_idx()
        e1 = Int64(expert)
        base = w13_addr + e1 * W13_EXPERT_BYTES + Int64(rk) * Int64(FC1_TILE_BYTES)
        ptx.prefetch_l2_bulk(base + Int64(lane) * Int64(PF_FC1_CHUNK), Int32(PF_FC1_CHUNK))
        if lane == 0:
            ptx.prefetch_l2_bulk(
                w13_sf_addr + e1 * W13_SF_EXPERT_BYTES + Int64(rk) * Int64(W13_SF_TILE_BYTES),
                Int32(W13_SF_TILE_BYTES),
            )

    # ------------------------------------------------------------------
    @cute.jit
    def _xcw_mma_issuer(
        self,
        tiled_mma,
        storage,
        ring,
        acc_pipe,
        b_mbar,
        a_smem_layout_staged,
        sfa_smem_layout_staged,
        b_smem_layout_staged,
        sfb_smem_layout_staged,
        sfb_smem_layout_std,
        b2_smem_layout_staged,
        sfb2_smem_layout_staged,
        s_sched,
        rounds,
    ):
        """MMA warp: every round's FC1 tile (24 k-blocks into one accumulator stage), then this
        CTA's FC2 tiles of every round; rounds are a run-time loop over the schedule."""
        tl = cutlass.const_expr(self.debug & DEBUG_TIMELINE)
        tl_s = Int32(storage.tl_buf.data_ptr().toint())
        lane0 = cute.arch.lane_idx() == 0
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sB2 = storage.sB2.get_tensor(
            b2_smem_layout_staged.outer, swizzle=b2_smem_layout_staged.inner
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        sSFB2 = storage.sSFB2.get_tensor(sfb2_smem_layout_staged)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        tCrB2 = tiled_mma.make_fragment_B(sB2)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding
        )
        tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
        sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + self.tmem_sfa_col, dtype=cutlass.Float8E4M3FN)
        tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
        )
        tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
        sfb_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + self.tmem_sfb_col, dtype=cutlass.Float8E4M3FN)
        tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            cute.slice_(sfb_smem_layout_std, (None, None, None, 0)),
        )
        tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
        copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self._s2t_partition(sSFA, tCtSFA)
        copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self._s2t_partition(sSFB, tCtSFB)
        _, tCsSFB2_s2t, _ = self._s2t_partition(sSFB2, tCtSFB)

        ring_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_stages
        )
        acc_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.acc_stages
        )
        num_kphases = cute.size(tCrA, mode=[2])

        if cutlass.const_expr(self.interleave):
            # Rounds interleaved: FC1(it), then FC2(it - 1) on FC2 operand stage (it - 1) % 2.
            # After a round's FC2 MMAs, a tcgen05.commit multicast tells every cluster CTA that
            # this CTA has finished reading that stage (its b2free barrier counts four).
            it = Int32(0)
            while it <= rounds:
                if it < rounds:
                    rho = it
                    acc_pipe.producer_acquire(acc_state)
                    tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    kb = Int32(0)
                    while kb < FC1_KB:
                        # the peers' bulk copies of B / SFB complete this barrier with a
                        # cluster-scope release: relaxed cluster-scope wait + acquire fence
                        # restricted to shared::cluster (as the 8-row kernel)
                        while not prims.mbarrier_try_wait_parity(
                            b_mbar + kb,
                            0,
                            scope=prims.MBarrierScope.CLUSTER,
                            order=prims.MemOrder.RELAXED,
                        ):
                            pass
                        prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)
                        if (rho == 0) & (kb == 0):
                            if lane0:
                                _stamp(tl, tl_s, XW_MMA_FIRST)
                        ring.consumer_wait(ring_state)
                        cute.copy(
                            copy_s2t_sfa,
                            tCsSFA_s2t[(None, None, None, None, ring_state.index)],
                            tCtSFA_s2t,
                        )
                        cute.copy(
                            copy_s2t_sfb, tCsSFB_s2t[(None, None, None, None, kb)], tCtSFB_s2t
                        )
                        for kp in cutlass.range_constexpr(num_kphases):
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[(None, None, kp, ring_state.index)],
                                tCrB[(None, None, kp, kb)],
                                tCtAcc,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ring.consumer_release(ring_state)
                        ring_state.advance()
                        kb = kb + 1
                    acc_pipe.producer_commit(acc_state)
                    acc_state.advance()
                    if rho == 0:
                        if lane0:
                            _stamp(tl, tl_s, XT_MMA_FC1_R0)
                if it >= 1:
                    j = it - 1
                    stg = j % 2
                    # round j's FC2 operand (stage stg, use j // 2), stored by the cluster CTAs
                    # with st.async (complete-tx at cluster scope; same wait form as above)
                    while not prims.mbarrier_try_wait_parity(
                        b_mbar + self.b2_bar + stg,
                        (j // 2) % 2,
                        scope=prims.MBarrierScope.CLUSTER,
                        order=prims.MemOrder.RELAXED,
                    ):
                        pass
                    prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)
                    ptx.fence_proxy_async_shared()
                    if j + 2 < rounds:
                        # arm the stage's next use (round j + 2): this CTA's arrival and the bytes
                        # it expects from the cluster
                        with cute.arch.elect_one():
                            ptx.mbar_arrive_expect_tx(
                                Int32((b_mbar + self.b2_bar + stg).toint()), Int32(self.b2_tx)
                            )
                    if lane0:
                        if j == 0:
                            _stamp(tl, tl_s, XT_B2_READY)
                        if j == rounds - 1:
                            _stamp(tl, tl_s, XW_B2_READY_LAST)
                    t = s_sched[4 * j + 2]
                    t_end = s_sched[4 * j + 3]
                    while t < t_end:
                        acc_pipe.producer_acquire(acc_state)
                        tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        ring.consumer_wait(ring_state)
                        cute.copy(
                            copy_s2t_sfa,
                            tCsSFA_s2t[(None, None, None, None, ring_state.index)],
                            tCtSFA_s2t,
                        )
                        cute.copy(
                            copy_s2t_sfb, tCsSFB2_s2t[(None, None, None, None, stg)], tCtSFB_s2t
                        )
                        for kp in cutlass.range_constexpr(num_kphases):
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[(None, None, kp, ring_state.index)],
                                tCrB2[(None, None, kp, stg)],
                                tCtAcc,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ring.consumer_release(ring_state)
                        ring_state.advance()
                        acc_pipe.producer_commit(acc_state)
                        acc_state.advance()
                        t = t + 1
                    # this CTA no longer reads stage stg once these MMAs complete
                    with cute.arch.elect_one():
                        tcgen05.commit(b_mbar + self.b2f_bar + stg, CLUSTER_MASK, self.cta_group)
                it = it + 1
        else:
            rho = Int32(0)
            while rho < rounds:
                acc_pipe.producer_acquire(acc_state)
                tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                kb = Int32(0)
                while kb < FC1_KB:
                    # the peers' bulk copies of B / SFB complete this barrier with a cluster-scope
                    # release: relaxed cluster-scope wait + acquire fence restricted to
                    # shared::cluster (as the 8-row kernel)
                    while not prims.mbarrier_try_wait_parity(
                        b_mbar + kb,
                        0,
                        scope=prims.MBarrierScope.CLUSTER,
                        order=prims.MemOrder.RELAXED,
                    ):
                        pass
                    prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)
                    if (rho == 0) & (kb == 0):
                        if lane0:
                            _stamp(tl, tl_s, XW_MMA_FIRST)
                    ring.consumer_wait(ring_state)
                    cute.copy(
                        copy_s2t_sfa,
                        tCsSFA_s2t[(None, None, None, None, ring_state.index)],
                        tCtSFA_s2t,
                    )
                    cute.copy(copy_s2t_sfb, tCsSFB_s2t[(None, None, None, None, kb)], tCtSFB_s2t)
                    for kp in cutlass.range_constexpr(num_kphases):
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                        cute.gemm(
                            tiled_mma,
                            tCtAcc,
                            tCrA[(None, None, kp, ring_state.index)],
                            tCrB[(None, None, kp, kb)],
                            tCtAcc,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    ring.consumer_release(ring_state)
                    ring_state.advance()
                    kb = kb + 1
                acc_pipe.producer_commit(acc_state)
                acc_state.advance()
                if rho == 0:
                    if lane0:
                        _stamp(tl, tl_s, XT_MMA_FC1_R0)
                rho = rho + 1
            if lane0:
                _stamp(tl, tl_s, XT_MMA_FC1)

            rho = Int32(0)
            while rho < rounds:
                # this round's FC2 operand: the four FC1 tiles of the cluster, stored by the peers
                # with st.async (complete-tx at cluster scope; same wait form as the FC1 operand)
                while not prims.mbarrier_try_wait_parity(
                    b_mbar + self.b2_bar + rho,
                    0,
                    scope=prims.MBarrierScope.CLUSTER,
                    order=prims.MemOrder.RELAXED,
                ):
                    pass
                prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)
                ptx.fence_proxy_async_shared()
                if lane0:
                    if rho == 0:
                        _stamp(tl, tl_s, XT_B2_READY)
                    if rho == rounds - 1:
                        _stamp(tl, tl_s, XW_B2_READY_LAST)
                t = s_sched[4 * rho + 2]
                t_end = s_sched[4 * rho + 3]
                while t < t_end:
                    acc_pipe.producer_acquire(acc_state)
                    tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    ring.consumer_wait(ring_state)
                    cute.copy(
                        copy_s2t_sfa,
                        tCsSFA_s2t[(None, None, None, None, ring_state.index)],
                        tCtSFA_s2t,
                    )
                    cute.copy(copy_s2t_sfb, tCsSFB2_s2t[(None, None, None, None, rho)], tCtSFB_s2t)
                    for kp in cutlass.range_constexpr(num_kphases):
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                        cute.gemm(
                            tiled_mma,
                            tCtAcc,
                            tCrA[(None, None, kp, ring_state.index)],
                            tCrB2[(None, None, kp, rho)],
                            tCtAcc,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    ring.consumer_release(ring_state)
                    ring_state.advance()
                    acc_pipe.producer_commit(acc_state)
                    acc_state.advance()
                    t = t + 1
                rho = rho + 1
        if lane0:
            _stamp(tl, tl_s, XT_MMA_FC2)
        acc_pipe.producer_tail(acc_state)

    # ------------------------------------------------------------------
    @cute.jit
    def _load_x(self, xa, x_addr, kb, lane, num_tokens):
        """k-block ``kb`` of every activation row (16 bytes per lane per row) into ``xa``; rows at
        or beyond ``num_tokens`` read as zero."""
        for n in cutlass.range_constexpr(self.ntok):
            for c in cutlass.range_constexpr(4):
                xa[4 * n + c] = Uint32(0)
            if n < num_tokens:
                x4 = ptx.ld_nc_v4_u32(x_addr + Int64(n * X_ROW_BYTES) + Int64(kb * 512 + lane * 16))
                for c in cutlass.range_constexpr(4):
                    xa[4 * n + c] = x4[c]

    # ------------------------------------------------------------------
    @cute.jit
    def _xcw_quantize_kb(
        self, warp_idx, lane, kb, xr, gs, num_tokens, storage, b_mbar, rk, cluster_wait
    ):
        """NVFP4-quantize k-block ``kb`` of every row (the 8-row kernel's arithmetic, from
        registers, ``QROWS`` rows interleaved) into the FC1 B operand of every CTA of the cluster.

        The k-block is written to the local B / SFB stage and released on the local mbarrier,
        then bulk-copied into the same stage of the three peers, completing on their k-block
        mbarriers (which expect the bytes). Rows at or beyond ``num_tokens`` get zero data and
        zero scales.
        """
        QROWS = 4
        tl = cutlass.const_expr(self.debug & DEBUG_TIMELINE)
        tl_s = Int32(storage.tl_buf.data_ptr().toint())
        st0 = (warp_idx == _Q_STAMP_WARP[self.route_mt]) & (lane == 0)
        if st0:
            _stamp(tl, tl_s, XW_Q_START)
        sb_base = Int32(storage.sB.data_ptr().toint())
        sfb_base = Int32(storage.sSFB.data_ptr().toint())
        rgs = ptx.rcp_approx_ftz_p(gs)
        rcp6 = ptx.rcp_approx_ftz_p(Float32(6.0))
        blk = lane // 2
        sf_off = (blk // 4) * self.sfb_chunk + blk % 4
        sb_kb = sb_base + kb * self.b_stage + (lane % 4) * 4
        sfb_kb = sfb_base + kb * self.sfb_stage + sf_off
        vals = cute.make_rmem_tensor((QROWS * 8,), Float32)
        amax = cute.make_rmem_tensor((QROWS,), Float32)
        words = cute.make_rmem_tensor((QROWS,), Uint32)
        sfs = cute.make_rmem_tensor((QROWS,), Uint32)
        for g in cutlass.range_constexpr(self.ntok // QROWS):
            for r in cutlass.range_constexpr(QROWS):
                n = g * QROWS + r
                for i in cutlass.range_constexpr(4):
                    vals[8 * r + 2 * i] = ptx.bf16x2_to_f32_p(xr[4 * n + i], False)
                    vals[8 * r + 2 * i + 1] = ptx.bf16x2_to_f32_p(xr[4 * n + i], True)
            for r in cutlass.range_constexpr(QROWS):
                a = Float32(0.0)
                for i in cutlass.range_constexpr(8):
                    a = cute.arch.fmax(a, cute.math.absf(vals[8 * r + i]))
                amax[r] = a
            for r in cutlass.range_constexpr(QROWS):
                amax[r] = cute.arch.fmax(amax[r], cute.arch.shuffle_sync_bfly(amax[r], 1))
            for r in cutlass.range_constexpr(QROWS):
                n = g * QROWS + r
                sf = ptx.cvt_e4m3_rn_sat_p(gs * (amax[r] * rcp6))
                sf_f = ptx.e4m3_to_f32_p(sf)
                oscale = ptx.selp_f32(
                    ptx.ne0_f32(amax[r]), ptx.rcp_approx_ftz_p(sf_f * rgs), Float32(0.0)
                )
                word = ptx.cvt_e2m1x8_p(
                    vals[8 * r + 0] * oscale,
                    vals[8 * r + 1] * oscale,
                    vals[8 * r + 2] * oscale,
                    vals[8 * r + 3] * oscale,
                    vals[8 * r + 4] * oscale,
                    vals[8 * r + 5] * oscale,
                    vals[8 * r + 6] * oscale,
                    vals[8 * r + 7] * oscale,
                )
                live = Uint32(0)
                if n < num_tokens:
                    live = Uint32(1)
                words[r] = ptx.selp_u32(live, word, Uint32(0))
                sfs[r] = ptx.selp_u32(live, sf, Uint32(0))
            for r in cutlass.range_constexpr(QROWS):
                n = g * QROWS + r
                ptx.sts_u32(sb_kb + n * 128 + (((lane // 4) ^ (n % 8)) * 16), words[r])
            if lane % 2 == 0:
                for r in cutlass.range_constexpr(QROWS):
                    n = g * QROWS + r
                    ptx.sts_u8(sfb_kb + n * 16, sfs[r])
        ptx.fence_proxy_async_shared()
        cute.arch.sync_warp()
        kbar = Int32((b_mbar + kb).toint())
        if lane == 0:
            cute.arch.mbarrier_arrive(b_mbar + kb)
        if cutlass.const_expr(cluster_wait):
            # the peers' barriers are initialized (this warp skipped the earlier cluster wait)
            cute.arch.cluster_wait()
        # lanes 1..6: (peer, B or SFB) bulk copies into the other CTAs
        if (lane >= 1) & (lane <= 2 * (CLUSTER - 1)):
            peer = (lane - 1) // 2
            if peer >= rk:
                peer = peer + 1
            src = sb_base + kb * self.b_stage
            size = Int32(self.b_stage)
            if ((lane - 1) % 2) != 0:
                src = sfb_base + kb * self.sfb_stage
                size = Int32(self.sfb_stage)
            ptx.bulk_s2cluster(ptx.mapa_u32(src, peer), src, size, ptx.mapa_u32(kbar, peer))
        if st0:
            _stamp(tl, tl_s, XT_Q_DONE)

    # ------------------------------------------------------------------
    @cute.jit
    def _xcw_epilogue(
        self,
        tiled_mma,
        tidx,
        warp_idx,
        lane,
        storage,
        acc_pipe,
        b_mbar,
        s_slot_expert,
        s_slot_mask,
        s_slot_k,
        s_sched,
        rk,
        rounds,
        num_tokens,
        alpha1_addr,
        scale_c1_addr,
        alpha2_addr,
        rows_addr,
    ):
        NT = self.ntok
        tl = cutlass.const_expr(self.debug & DEBUG_TIMELINE)
        tl_s = Int32(storage.tl_buf.data_ptr().toint())
        hst = Int32(storage.hstage.data_ptr().toint())
        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))
        tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
        lane_off = (warp_idx * 32) << 16
        acc_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.acc_stages
        )
        v = cute.make_rmem_tensor((NT,), Float32)
        sb2 = Int32(storage.sB2.data_ptr().toint())
        ssfb2 = Int32(storage.sSFB2.data_ptr().toint())
        b2bar = Int32((b_mbar + self.b2_bar).toint())
        n_data = 4 * 2 * NT  # (CTA, row, half) 16-byte FP4 chunks of one FC1 tile
        n_tasks = 4 * 3 * NT  # + (CTA, row) scale words

        if cutlass.const_expr(self.interleave):
            # Rounds interleaved as the MMA issues them: FC1 epilogue of round it (into FC2
            # operand stage it % 2, once every cluster CTA has finished reading it for round
            # it - 2), then the FC2 tiles of round it - 1.
            hid = warp_idx * 32 + (lane % 8) * 4 + lane // 8
            first = Int32(1)
            kw = cute.make_rmem_tensor((self.kwords,), Uint32)
            roff = cute.make_rmem_tensor((NT,), Int32)
            live = cute.make_rmem_tensor((NT,), Uint32)
            yb = cute.make_rmem_tensor((NT,), Uint32)
            it = Int32(0)
            while it <= rounds:
                if it < rounds:
                    rho = it
                    stg = rho % 2
                    slot = s_sched[4 * rho + 0]
                    expert = s_slot_expert[slot]
                    mask = s_slot_mask[slot]
                    a_gate = ptx.ld_nc_f32(alpha1_addr + expert * 4)
                    s_up = ptx.ld_nc_f32(scale_c1_addr + expert * 4)
                    hbuf = hst + stg * self.hstage_bytes
                    acc_pipe.consumer_wait(acc_state)
                    if tidx == 0:
                        if rho == 0:
                            _stamp(tl, tl_s, XT_EPI_FC1_ACC)
                        else:
                            _stamp(tl, tl_s, XT_EPI_FC1_ACC_R1)
                    taddr = (
                        Int32(tCtAcc_base[(None, None, None, acc_state.index)].iterator.toint())
                        + lane_off
                    )
                    self._tmem_load_row(taddr, v)
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        acc_pipe.consumer_release(acc_state)
                    acc_state.advance()
                    self._swiglu_quant_to_stage_w(
                        v, warp_idx, lane, mask, a_gate, s_up, num_tokens, hbuf
                    )
                    ptx.bar_sync(BAR_EPI, 32 * EPI_WARPS)
                    if tidx == 0:
                        if rho == 0:
                            _stamp(tl, tl_s, XT_EPI_FC1_SWIGLU)
                        else:
                            _stamp(tl, tl_s, XT_EPI_FC1_SWIGLU_R1)
                    if rho >= 2:
                        # every cluster CTA has finished its round rho - 2 FC2 MMAs on stage stg
                        # (their tcgen05.commit multicasts complete this barrier)
                        while not prims.mbarrier_try_wait_parity(
                            b_mbar + self.b2f_bar + stg,
                            ((rho - 2) // 2) % 2,
                            scope=prims.MBarrierScope.CLUSTER,
                            order=prims.MemOrder.RELAXED,
                        ):
                            pass
                        prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)
                    sb2_r = sb2 + stg * self.b_stage
                    ssfb2_r = ssfb2 + stg * self.sfb_stage + rk * self.sfb_chunk
                    b2bar_r = b2bar + stg * 8
                    for itk in cutlass.range_constexpr((n_tasks + 127) // 128):
                        q0 = tidx + 128 * itk
                        if q0 < n_data:
                            # 16-byte FP4 chunk (row r, half h) for CTA d
                            d = q0 // (2 * NT)
                            q = q0 - d * (2 * NT)
                            r = q // 2
                            h = q - r * 2
                            c16 = 2 * rk + h
                            w = ptx.lds_v4_u32(hbuf + r * 32 + h * 16)
                            dst = ptx.mapa_u32(sb2_r + r * 128 + ((c16 ^ (r % 8)) * 16), d)
                            ptx.st_async_v4_b32(
                                dst, w[0], w[1], w[2], w[3], ptx.mapa_u32(b2bar_r, d)
                            )
                        if (q0 >= n_data) & (q0 < n_tasks):
                            # the tile's four scale bytes of row r for CTA d
                            q = q0 - n_data
                            d = q // NT
                            r = q - d * NT
                            w1 = ptx.lds_u32(hbuf + self.hstage_sf + r * 4)
                            dst = ptx.mapa_u32(ssfb2_r + r * 16, d)
                            ptx.st_async_b32(dst, w1, ptx.mapa_u32(b2bar_r, d))
                    if tidx == 0:
                        if rho == 0:
                            _stamp(tl, tl_s, XT_EPI_FC1_PUB)
                        else:
                            _stamp(tl, tl_s, XT_EPI_FC1_PUB_R1)
                        if rho == rounds - 1:
                            _stamp(tl, tl_s, XW_EPI_FC1_PUB_LAST)
                if it >= 1:
                    j = it - 1
                    slot = s_sched[4 * j + 0]
                    expert = s_slot_expert[slot]
                    mask = s_slot_mask[slot]
                    a2 = ptx.ld_nc_f32(alpha2_addr + expert * 4)
                    for q in cutlass.range_constexpr(self.kwords):
                        kw[q] = s_slot_k[slot * self.kwords + q]
                    for n in cutlass.range_constexpr(NT):
                        k = Int32((kw[n // 8] >> Uint32(4 * (n % 8))) & Uint32(7))
                        roff[n] = (n * TOP_K + k) * (HIDDEN * 2) + hid * 2
                        live[n] = (mask >> Uint32(n)) & Uint32(1)
                    t = s_sched[4 * j + 2]
                    t_end = s_sched[4 * j + 3]
                    while t < t_end:
                        acc_pipe.consumer_wait(acc_state)
                        if tidx == 0:
                            if first != 0:
                                _stamp(tl, tl_s, XT_FC2_FIRST_ACC)
                        first = Int32(0)
                        taddr = (
                            Int32(tCtAcc_base[(None, None, None, acc_state.index)].iterator.toint())
                            + lane_off
                        )
                        self._tmem_load_row(taddr, v)
                        cute.arch.fence_view_async_tmem_load()
                        with cute.arch.elect_one():
                            acc_pipe.consumer_release(acc_state)
                        acc_state.advance()
                        # bf16_bits(bf16_round(y)) == bf16_bits(y): one rounding, as the 8-row
                        # kernel
                        for n in cutlass.range_constexpr(NT):
                            yb[n] = ptx.bf16_bits_p(v[n] * a2)
                        tile = rows_addr + Int64(t * 256)
                        for n in cutlass.range_constexpr(NT):
                            ptx.st_u16_if(tile + Int64(roff[n]), yb[n], live[n])
                        t = t + 1
                    if j == 0:
                        if tidx == 0:
                            _stamp(tl, tl_s, XT_FC2_R0_DONE)
                it = it + 1
        else:
            # ---------------- FC1 tile epilogue -> cluster operand ----------------
            rho = Int32(0)
            while rho < rounds:
                slot = s_sched[4 * rho + 0]
                expert = s_slot_expert[slot]
                mask = s_slot_mask[slot]
                a_gate = ptx.ld_nc_f32(alpha1_addr + expert * 4)
                s_up = ptx.ld_nc_f32(scale_c1_addr + expert * 4)
                hbuf = hst + (rho % 2) * self.hstage_bytes
                acc_pipe.consumer_wait(acc_state)
                if tidx == 0:
                    if rho == 0:
                        _stamp(tl, tl_s, XT_EPI_FC1_ACC)
                    else:
                        _stamp(tl, tl_s, XT_EPI_FC1_ACC_R1)
                taddr = (
                    Int32(tCtAcc_base[(None, None, None, acc_state.index)].iterator.toint())
                    + lane_off
                )
                self._tmem_load_row(taddr, v)
                cute.arch.fence_view_async_tmem_load()
                with cute.arch.elect_one():
                    acc_pipe.consumer_release(acc_state)
                acc_state.advance()
                self._swiglu_quant_to_stage_w(
                    v, warp_idx, lane, mask, a_gate, s_up, num_tokens, hbuf
                )
                # the staged tile (all four warps' bytes) is complete; the other staging buffer is
                # the next round's, so no barrier is needed after the reads below
                ptx.bar_sync(BAR_EPI, 32 * EPI_WARPS)
                if tidx == 0:
                    if rho == 0:
                        _stamp(tl, tl_s, XT_EPI_FC1_SWIGLU)
                    else:
                        _stamp(tl, tl_s, XT_EPI_FC1_SWIGLU_R1)
                sb2_r = sb2 + rho * self.b_stage
                ssfb2_r = ssfb2 + rho * self.sfb_stage + rk * self.sfb_chunk
                b2bar_r = b2bar + rho * 8
                for it in cutlass.range_constexpr((n_tasks + 127) // 128):
                    q0 = tidx + 128 * it
                    if q0 < n_data:
                        # 16-byte FP4 chunk (row r, half h) for CTA d
                        d = q0 // (2 * NT)
                        q = q0 - d * (2 * NT)
                        r = q // 2
                        h = q - r * 2
                        c16 = 2 * rk + h
                        w = ptx.lds_v4_u32(hbuf + r * 32 + h * 16)
                        dst = ptx.mapa_u32(sb2_r + r * 128 + ((c16 ^ (r % 8)) * 16), d)
                        ptx.st_async_v4_b32(dst, w[0], w[1], w[2], w[3], ptx.mapa_u32(b2bar_r, d))
                    if (q0 >= n_data) & (q0 < n_tasks):
                        # the tile's four scale bytes of row r for CTA d
                        q = q0 - n_data
                        d = q // NT
                        r = q - d * NT
                        w1 = ptx.lds_u32(hbuf + self.hstage_sf + r * 4)
                        dst = ptx.mapa_u32(ssfb2_r + r * 16, d)
                        ptx.st_async_b32(dst, w1, ptx.mapa_u32(b2bar_r, d))
                if tidx == 0:
                    if rho == 0:
                        _stamp(tl, tl_s, XT_EPI_FC1_PUB)
                    else:
                        _stamp(tl, tl_s, XT_EPI_FC1_PUB_R1)
                    if rho == rounds - 1:
                        _stamp(tl, tl_s, XW_EPI_FC1_PUB_LAST)
                rho = rho + 1

            # ---------------- FC2 epilogue: raw rows t * 8 + k ----------------
            hid = warp_idx * 32 + (lane % 8) * 4 + lane // 8
            first = Int32(1)
            kw = cute.make_rmem_tensor((self.kwords,), Uint32)
            roff = cute.make_rmem_tensor((NT,), Int32)
            live = cute.make_rmem_tensor((NT,), Uint32)
            yb = cute.make_rmem_tensor((NT,), Uint32)
            rho = Int32(0)
            while rho < rounds:
                slot = s_sched[4 * rho + 0]
                expert = s_slot_expert[slot]
                mask = s_slot_mask[slot]
                a2 = ptx.ld_nc_f32(alpha2_addr + expert * 4)
                for q in cutlass.range_constexpr(self.kwords):
                    kw[q] = s_slot_k[slot * self.kwords + q]
                # byte offset of raw row t * 8 + k (this thread's column added per tile) and whether
                # token n is routed to this round's expert
                for n in cutlass.range_constexpr(NT):
                    k = Int32((kw[n // 8] >> Uint32(4 * (n % 8))) & Uint32(7))
                    roff[n] = (n * TOP_K + k) * (HIDDEN * 2) + hid * 2
                    live[n] = (mask >> Uint32(n)) & Uint32(1)
                t = s_sched[4 * rho + 2]
                t_end = s_sched[4 * rho + 3]
                while t < t_end:
                    acc_pipe.consumer_wait(acc_state)
                    if tidx == 0:
                        if first != 0:
                            _stamp(tl, tl_s, XT_FC2_FIRST_ACC)
                    first = Int32(0)
                    taddr = (
                        Int32(tCtAcc_base[(None, None, None, acc_state.index)].iterator.toint())
                        + lane_off
                    )
                    self._tmem_load_row(taddr, v)
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        acc_pipe.consumer_release(acc_state)
                    acc_state.advance()
                    # bf16_bits(bf16_round(y)) == bf16_bits(y): one rounding, as the 8-row kernel
                    for n in cutlass.range_constexpr(NT):
                        yb[n] = ptx.bf16_bits_p(v[n] * a2)
                    tile = rows_addr + Int64(t * 256)
                    for n in cutlass.range_constexpr(NT):
                        ptx.st_u16_if(tile + Int64(roff[n]), yb[n], live[n])
                    t = t + 1
                if rho == 0:
                    if tidx == 0:
                        _stamp(tl, tl_s, XT_FC2_R0_DONE)
                rho = rho + 1
        if tidx == 0:
            _stamp(tl, tl_s, XT_FC2_DONE)
        # the successor (finalize or the post-MoE hop) may start launching
        if cutlass.const_expr(self.trigger == "late"):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _tmem_load_row(self, taddr, v):
        """This thread's TMEM lane, accumulator columns 0..ntok-1, into ``v``."""
        for c in cutlass.range_constexpr(self.ntok // 16):
            vals = ptx.tmem_ld_32x32b_x16(taddr + 16 * c)
            for n in cutlass.range_constexpr(16):
                v[16 * c + n] = vals[n]
        if cutlass.const_expr(self.ntok % 16 != 0):
            c0 = (self.ntok // 16) * 16
            vals = ptx.tmem_ld_32x32b_x8(taddr + c0)
            for n in cutlass.range_constexpr(8):
                v[c0 + n] = vals[n]

    @cute.jit
    def _swiglu_quant_to_stage_w(self, v, warp_idx, lane, mask, a_gate, s_up, num_tokens, hst):
        """The 8-row kernel's ``_swiglu_quant_to_stage`` for ``ntok`` rows (the same operations
        per token, the tokens' independent steps issued back to back): SwiGLU + NVFP4
        quantization of one 128-row FC1 tile into the staging buffer, ``ntok`` rows x 32 FP4
        bytes, then ``ntok`` rows x 4 scale bytes. Tokens not routed to the expert get zero
        bytes and zero scales.

        Row ``32w + q`` of the stock layout holds intermediate index ``64*mt + 16*w + j`` with
        ``j = 2*(q % 8) + (q // 16)`` as the up row when ``q % 16 < 8`` and its gate row at lane
        ``q + 8``, so one warp owns exactly one 16-element scale block of the intermediate.
        """
        NT = self.ntok
        is_up = Uint32(0)
        if (lane % 16) < 8:
            is_up = Uint32(1)
        rcp6 = ptx.rcp_approx_ftz_p(Float32(6.0))
        h = cute.make_rmem_tensor((NT,), Float32)
        am = cute.make_rmem_tensor((NT,), Float32)
        byte = cute.make_rmem_tensor((NT,), Uint32)
        sfb = cute.make_rmem_tensor((NT,), Uint32)
        for n in cutlass.range_constexpr(NT):
            h[n] = cute.arch.shuffle_sync_down(v[n], 8)
        for n in cutlass.range_constexpr(NT):
            gr = h[n] * a_gate
            up = v[n] * s_up
            sig = ptx.rcp_approx_ftz_p(
                Float32(1.0) + ptx.ex2_approx_p(gr * Float32(-1.4426950408889634))
            )
            h[n] = ptx.selp_f32(is_up, up * (gr * sig), Float32(0.0))
            am[n] = cute.math.absf(h[n])
        for m in cutlass.range_constexpr(4):
            for n in cutlass.range_constexpr(NT):
                am[n] = cute.arch.fmax(am[n], cute.arch.shuffle_sync_bfly(am[n], (1, 2, 4, 16)[m]))
        for n in cutlass.range_constexpr(NT):
            sf = ptx.cvt_e4m3_rn_sat_p(am[n] * rcp6)
            sf_f = ptx.e4m3_to_f32_p(sf)
            osc = ptx.selp_f32(ptx.ne0_f32(am[n]), ptx.rcp_approx_ftz_p(sf_f), Float32(0.0))
            partner = cute.arch.shuffle_sync_down(h[n], 16)
            b = ptx.cvt_e2m1x2_p(h[n] * osc, partner * osc)
            routed = Uint32(0)
            if (((mask >> Uint32(n)) & Uint32(1)) != Uint32(0)) & (n < num_tokens):
                routed = Uint32(1)
            byte[n] = ptx.selp_u32(routed, b, Uint32(0))
            sfb[n] = ptx.selp_u32(routed, sf, Uint32(0))
        if lane < 8:
            for n in cutlass.range_constexpr(NT):
                ptx.sts_u8(hst + n * 32 + warp_idx * 8 + lane, byte[n])
        if lane == 0:
            for n in cutlass.range_constexpr(NT):
                ptx.sts_u8(hst + self.hstage_sf + n * 4 + warp_idx, sfb[n])
