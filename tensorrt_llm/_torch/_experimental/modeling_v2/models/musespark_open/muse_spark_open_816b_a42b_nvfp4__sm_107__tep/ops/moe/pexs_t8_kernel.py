# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""PEXS-T8: PEXS ported to the TEP8 257-512-row tile-64 tables (src_tile=64).
With src_tile=64 the kernel expands each tile-64 slot s into up to 4 virtual 16-row chunks (64 s + 16 j), compacts away the
empty ones in-kernel (CTA ballot prefix), and writes FC2 rows at the chunk's own permuted row (64 s + 16 j + n) = the served
unfinalized layout of the tile-64 TRTLLM-gen pair. Everything else (instructions, K order, epilogue arithmetic) is PEXS e3 = pex16.
src_tile=16 is byte-for-byte the PEXS behaviour (slot_row = 16 t).

PEXS: stream-once persistent NVFP4 expert kernel on the prerouted tile-16 tables (CuTe DSL, SM100 family / SM107).

Built from ``pex_kernel`` (rows=1, ntok=16, claim=1, die_tab, xshare-free) with ONE change of
identity: a tile is (expert GROUP, kind, 128-row weight tile mt) instead of (16-row slot, kind, mt).

* Group = a run of up to ``nch`` consecutive slots of the tile-16 table with the same local expert (the tables are
  expert-major, so an expert's slots are consecutive). Groups are found in-kernel from ``c2b`` (every CTA, in parallel).
* Each weight k-stage (128 x 256 FP4 + scales) is TMA-loaded ONCE per tile; the MMA warp issues, per 16-row chunk c
  of the group, pex16's exact instruction sequence (SFB copy, 4 x kind::mxf4nvf4 M128 N16 K64, K ascending, ACCUMULATE
  off on the tile's first instruction) into the chunk's own TMEM accumulator (16 columns). So every output element is
  the same single accumulator, same instruction, same K order as pex16: bits == pex16 (Q1), whichever CTA / group.
* B operand: a ring of ``ub`` units of one (k-block, chunk) each (2 KiB FP4 + 1 KiB compact SFB). FC1 units are
  gathered with cp.async (rows past the slot's last: zero fill) exactly as pex16's activation stages; FC2 units are
  bulk-copied from the slot's FC2 operand image (handoff 0 layout of pex), gated by per-(group, mt) flags.
* FC1 epilogue: per chunk TRTLLM-gen's SwiGLU + NVFP4 quantization (pex's code, unchanged) into a per-chunk staging
  area, then the image stores of all chunks and ONE flag per (group, mt). FC2 epilogue: pex16 rows mode (row 16 s + n of
  the unfinalized output, FMUL then cvt.rn.satfinite.bf16).
* Schedule: pex's claim queues (per die with ``die_tab``) over group tiles: every FC1 tile is claimed before any FC2 tile.

Warp roles: 0-3 epilogue, 4 MMA, 5 weight TMA + claimer, 6-7 B-unit loaders.
"""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.nvgpu import tcgen05
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32, dsl_user_op

from . import pex_ptx as ptx


@dsl_user_op
def prefetch_l2(addr: Int64, nbytes: Int32, *, loc=None, ip=None):
    """cp.async.bulk.prefetch.L2: a contiguous byte range into L2 (a hint; no completion, no SMEM)."""
    ptx._asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(nbytes).ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


HIDDEN = 4096
INTER = 4096
TOP_K = 8
NT = 16  # rows per chunk (= pex16's slot); MMA N
KTILE = 256
FC1_KB = HIDDEN // KTILE  # 16
FC2_KB = INTER // KTILE  # 16
FC1_MT = 2 * INTER // 128  # 64
FC2_MT = HIDDEN // 128  # 32

A_STAGE_BYTES = 128 * KTILE // 2
SFA_STAGE_BYTES = 128 * KTILE // 16
X_ROW_BYTES = HIDDEN // 2
X_SF_ROW_BYTES = HIDDEN // 16
B_UNIT_BYTES = NT * KTILE // 2  # 2048
SFB_CHUNK = 16 * NT  # 256: compact SFB, rows 0..15 of each 128-row scale chunk
SFB_UNIT = 4 * SFB_CHUNK  # 1024
UNIT_TX = B_UNIT_BYTES + SFB_UNIT
SFB_STD = 4 * 512  # standard SFB of one k-block (4 K64 chunks x 512 B), any N <= 128
IMG_B_BYTES = FC2_KB * B_UNIT_BYTES  # 32 KiB
IMG_SF_BYTES = FC2_KB * SFB_UNIT  # 16 KiB
IMG_BYTES = (
    IMG_B_BYTES + IMG_SF_BYTES
)  # one slot's FC2 operand image (pex handoff-0 layout, ntok 16)
HST_SF = NT * 32  # staged FC1 chunk: 16 rows x 32 code bytes, then 16 x 4 scale bytes
HST_BYTES = HST_SF + NT * 4  # 576

EPI_WARPS = 4
MMA_WARP = 4
TMA_WARP = 5
LD_WARP0 = 6
NUM_WARPS = 8
NUM_THREADS = 32 * NUM_WARPS
BAR_EPI = 1
BAR_LD = 2

CLAIM_RING = 8
CLAIM_CONSUMERS = 7  # MMA warp, warps 6 and 7, epilogue warps 0-3
CLAIM_EPOCHS = 3
CLAIM_PHASES = 4
CLAIM_KIND = 30
CLAIM_DIE = 29
CLAIM_IDX = (1 << CLAIM_DIE) - 1
MAX_CTAS = 1024
CLAIM_WORD0 = MAX_CTAS - 16

TMEM_COLS = 512
L2_EVICT_FIRST = 0x12F0000000000000
LOG2E_F32 = 1.44269502162933349609375
RCP6_F32 = 0.16666667163372039794921875


class PexsKernel:
    def __init__(
        self,
        num_ctas: int,
        num_local: int = 64,
        num_stages: int = 8,
        acc_stages: int = 3,
        nch: int = 8,
        ub: int = 4,
        ms: int = 256,
        die_tab: int = 0,
        l2w: int = 1,
        diag: int = 0,
        pf: int = 0,
        epg: int = 1,
        fcs: int = 0,
        src_tile: int = 16,
        ms64: int = 128,
    ):
        # fcs 1: FC2 rows staged in SMEM (16 rows x 128 BF16 per chunk and warpgroup), then 16-byte row-segment stores
        self.fcs = fcs
        assert src_tile in (16, 64)
        self.src_tile = src_tile
        self.ms64 = ms64  # max tile-64 slots read per launch (src_tile 64)
        # epg: epilogue warpgroups (1: warps 0-3, as pex; 2: + warps 8-11, the two groups take alternate chunks)
        assert epg in (1, 2, 3)
        self.epg = epg
        self.nwarps = 8 + 4 * (epg - 1)
        self.nthreads = 32 * self.nwarps
        self.epi_threads = 32 * EPI_WARPS * epg
        self.claim_consumers = CLAIM_CONSUMERS + EPI_WARPS * (epg - 1)
        # pf: claim-ahead depth of the weight TMA warp; each claimed tile's weights (256 KiB FP4 + 32 KiB scales,
        # contiguous) are prefetched into L2 when claimed, pf tiles before they stream (0 = off, as v2)
        assert pf in (0, 1, 2)
        self.pf = pf
        # diag (timing diagnosis only, bits invalid): 1 = no MMAs (commits only), 2 = no B-unit data movement
        self.diag = diag
        assert num_ctas <= CLAIM_WORD0
        assert nch in (1, 2, 4, 8)
        assert acc_stages * nch * 16 + 64 <= TMEM_COLS, (acc_stages, nch)
        assert ms <= 256 and ms % 128 == 0
        self.num_ctas = num_ctas
        self.num_local = num_local
        self.num_stages = num_stages
        self.acc_stages = acc_stages
        self.nch = nch
        self.ub = ub
        self.ms = ms
        self.die_tab = die_tab
        self.nd = 2 if die_tab != 0 else 1
        self.l2w = l2w  # 1: weight stream evict-first (as pex); 0: default policy
        self.acc_cols = acc_stages * nch * 16
        self.sfa_col = self.acc_cols
        self.sfb_col = self.acc_cols + 16
        # v2: a B unit = one k-block of the whole group: nmax rows (chunk c = rows 16 c ..) + the standard SFB (2 KiB:
        # 4 K64 chunks x one 128-row scale atom, row R at 16 (R % 32) + 4 (R // 32)); one MMA per K64 phase, N = 16..nmax
        self.nmax = nch * 16
        self.ns = [n_ for n_ in (16, 32, 64, 128) if n_ <= self.nmax]
        self.unit_b = self.nmax * 128
        self.gimg_b = FC2_KB * self.unit_b
        self.gimg = self.gimg_b + FC2_KB * SFB_STD
        self.sf_vec_size = 16
        self.cta_group = tcgen05.CtaGroup.ONE
        self.mma_inst_mn = (128, NT)
        self.mma_tiler = (128, NT, KTILE)
        # mbarriers: unit full (ub, 64 arrivals), unit empty (ub, 1), claim ring full / empty
        self.uf_bar = 0
        self.ue_bar = ub
        self.cf_bar = 2 * ub
        self.ce_bar = 2 * ub + CLAIM_RING
        self.num_bar = 2 * ub + 2 * CLAIM_RING

    def _tm(self, n):
        return sm100_utils.make_blockscaled_trivial_tiled_mma(
            cutlass.Float4E2M1FN,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            cutlass.Float8E4M3FN,
            self.sf_vec_size,
            self.cta_group,
            (128, n),
        )

    def _setup(self):
        self.tiled_mma = self._tm(16)
        self.tms = [self._tm(n_) for n_ in (16, 32, 64, 128)]
        tmx = self.tms[(16, 32, 64, 128).index(self.nmax)]
        tilx = (128, self.nmax, KTILE)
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
            tmx, tilx, cutlass.Float4E2M1FN, self.ub
        )
        self.sfb_smem_layout_std = blockscaled_utils.make_smem_layout_sfb(
            tmx, tilx, self.sf_vec_size, self.ub
        )
        self.sfb_smem_layout_staged = self.sfb_smem_layout_std

    @cute.jit
    def run(
        self,
        w13_ptr: cute.Pointer,
        w13_sf_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        w2_sf_ptr: cute.Pointer,
        x_addr: Int64,
        xsf_addr: Int64,
        ids_addr: Int64,
        scale_c_addr: Int64,
        alpha1_addr: Int64,
        alpha2_addr: Int64,
        rows_addr: Int64,
        index_addr: Int64,
        epoch_addr: Int64,
        flag_addr: Int64,
        img_addr: Int64,
        trace_addr: Int64,
        lim_addr: Int64,
        nne_addr: Int64,
        stream,
    ):
        self._setup()
        w13 = cute.make_tensor(
            w13_ptr, cute.make_ordered_layout((2 * INTER, HIDDEN, self.num_local), order=(1, 0, 2))
        )
        w2 = cute.make_tensor(
            w2_ptr, cute.make_ordered_layout((HIDDEN, INTER, self.num_local), order=(1, 0, 2))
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
            claim_q: cute.struct.MemRange[cutlass.Int32, CLAIM_RING]
            tmem_holding: cutlass.Int32
            hstage: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Int64, max(self.nch * HST_BYTES, self.epg * 4096 * self.fcs) // 8
                ],
                16,
            ]
            misc: cute.struct.MemRange[cutlass.Int32, 8]
            wsum: cute.struct.MemRange[cutlass.Int32, self.nwarps]
            slot_expert: cute.struct.MemRange[cutlass.Int32, self.ms]
            slot_mask: cute.struct.MemRange[cutlass.Uint32, self.ms]
            slot_row: cute.struct.MemRange[cutlass.Int32, self.ms]
            slot_k: cute.struct.MemRange[cutlass.Int32, self.ms * NT]
            grp_first: cute.struct.MemRange[cutlass.Int32, self.ms]
            grp_n: cute.struct.MemRange[cutlass.Int32, self.ms]
            slot_scalars: cute.struct.MemRange[cutlass.Float32, 3 * self.ms]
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
                cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(self.sfb_smem_layout_std)],
                1024,
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            self.tiled_mma,
            self.tms[0],
            self.tms[1],
            self.tms[2],
            self.tms[3],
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
            x_addr,
            xsf_addr,
            ids_addr,
            scale_c_addr,
            alpha1_addr,
            alpha2_addr,
            rows_addr,
            index_addr,
            epoch_addr,
            flag_addr,
            img_addr,
            lim_addr,
            nne_addr,
            w13_ptr.toint(),
            w13_sf_ptr.toint(),
            w2_ptr.toint(),
            w2_sf_ptr.toint(),
        ).launch(
            grid=[self.num_ctas, 1, 1],
            block=[self.nthreads, 1, 1],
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
        tm16: cute.TiledMma,
        tm32: cute.TiledMma,
        tm64: cute.TiledMma,
        tm128: cute.TiledMma,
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
        x_addr: Int64,
        xsf_addr: Int64,
        ids_addr: Int64,
        scale_c_addr: Int64,
        alpha1_addr: Int64,
        alpha2_addr: Int64,
        rows_addr: Int64,
        index_addr: Int64,
        epoch_addr: Int64,
        flag_addr: Int64,
        img_addr: Int64,
        lim_addr: Int64,
        nne_addr: Int64,
        w13a: Int64,
        w13s: Int64,
        w2a: Int64,
        w2s: Int64,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % 32
        cta, _, _ = cute.arch.block_idx()
        grid, _, _ = cute.arch.grid_dim()
        cta = Int32(cta)
        grid0 = Int32(grid)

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
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, EPI_WARPS * self.epg),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        b_mbar = storage.b_mbar.data_ptr()
        if warp_idx == MMA_WARP:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.ub):
                    cute.arch.mbarrier_init(b_mbar + self.uf_bar + i, 64)
                    cute.arch.mbarrier_init(b_mbar + self.ue_bar + i, 1)
                for i in cutlass.range_constexpr(CLAIM_RING):
                    cute.arch.mbarrier_init(b_mbar + self.cf_bar + i, 1)
                    cute.arch.mbarrier_init(b_mbar + self.ce_bar + i, self.claim_consumers)
        cute.arch.mbarrier_init_fence()
        if warp_idx == 0:
            cute.arch.alloc_tmem(TMEM_COLS, storage.tmem_holding)

        s_misc = storage.misc.get_tensor(cute.make_layout(8))
        s_wsum = storage.wsum.get_tensor(cute.make_layout(self.nwarps))
        s_slot_expert = storage.slot_expert.get_tensor(cute.make_layout(self.ms))
        s_slot_mask = storage.slot_mask.get_tensor(cute.make_layout(self.ms))
        s_slot_row = storage.slot_row.get_tensor(cute.make_layout(self.ms))
        s_slot_k = storage.slot_k.get_tensor(cute.make_layout(self.ms * NT))
        s_grp_first = storage.grp_first.get_tensor(cute.make_layout(self.ms))
        s_grp_n = storage.grp_n.get_tensor(cute.make_layout(self.ms))
        cute.arch.sync_threads()

        cute.arch.griddepcontrol_wait()
        # ONE epoch per CTA (no arithmetic change): thread 0 loads + increments, publishes it in s_misc[2], barrier, every
        # thread reads it. The tidx==0 write-back below is therefore after a barrier that every reader has passed (a
        # per-thread ld.relaxed would be unordered vs thread 0's store and could hang the FC1 -> FC2 handoff).
        if tidx == 0:
            s_misc[2] = Int32(self._next_epoch(epoch_addr, cta))
        cute.arch.sync_threads()
        epoch = Uint32(s_misc[2])

        # claim queues of this launch (set epoch % 3); the TMA warp pre-claims, CTA 0 zeroes the next epoch's set
        cnt = epoch_addr + Int64(CLAIM_WORD0 * 4) + Int64(epoch % Uint32(CLAIM_EPOCHS)) * 16
        die = Int32(0)
        pre = Uint32(0)
        if warp_idx == TMA_WARP:
            if cutlass.const_expr(self.die_tab != 0):
                die = (
                    Int32(ptx.ld_u32(Int64(self.die_tab) + Int64(Int32(ptx.smid_u32())) * 4)) >> 16
                )
            if lane == 0:
                pre = ptx.atom_add_relaxed_gpu_u32(cnt + Int64(die) * 4, Uint32(1))
        if (cta == 0) & (tidx == 0):
            nxt = epoch + Uint32(1)
            if nxt == Uint32(0):
                nxt = Uint32(1)
            nb = epoch_addr + Int64(CLAIM_WORD0 * 4) + Int64(nxt % Uint32(CLAIM_EPOCHS)) * 16
            for k in cutlass.range_constexpr(4):
                ptx.st_relaxed_gpu_u32(nb + k * 4, Uint32(0))

        # -------- tables: slots (pex16 rows mode), then groups of <= nch consecutive same-expert slots --------
        if tidx == 0:
            ptx.st_relaxed_gpu_u32(epoch_addr + cta * 4, epoch)
            nn = Int32(ptx.ld_u32(nne_addr))
            cap = self.ms
            if cutlass.const_expr(self.src_tile == 64):
                cap = self.ms64
            if nn > cap:
                # more table entries than the slots this launch holds: the rest would never run (their output rows
                # stay unwritten); trap instead of dropping them
                ptx.trap_if(Int32(1))
                nn = Int32(cap)
            s_misc[0] = nn
        cute.arch.sync_threads()
        if cutlass.const_expr(self.src_tile == 16):
            ns = s_misc[0]
            if tidx < ns:
                s_slot_expert[tidx] = Int32(ptx.ld_u32(index_addr + tidx * 4))
                nr = Int32(ptx.ld_u32(lim_addr + tidx * 4)) - tidx * NT
                s_slot_mask[tidx] = (Uint32(1) << Uint32(nr)) - Uint32(1)
                s_slot_row[tidx] = tidx * NT
        else:
            # tile-64 tables: virtual chunk v = 4 s + j covers permuted rows [64 s + 16 j, min(c2m[s], 64 s + 16 j + 16));
            # keep the non-empty ones, in order (expert-major order is preserved), via a CTA ballot prefix per pass
            n64 = s_misc[0]
            base = Int32(0)
            for it in cutlass.range_constexpr((4 * self.ms64 + self.nthreads - 1) // self.nthreads):
                v = tidx + it * self.nthreads
                sv = v // 4
                jv = v - sv * 4
                r0 = sv * 64 + jv * NT
                nr = Int32(0)
                ev = Int32(0)
                if sv < n64:
                    nr = Int32(ptx.ld_u32(lim_addr + sv * 4)) - r0
                    ev = Int32(ptx.ld_u32(index_addr + sv * 4))
                if nr > NT:
                    nr = Int32(NT)
                ok = Int32(0)
                if nr > 0:
                    ok = Int32(1)
                bal = ptx.ballot_u32(ok)
                if lane == 0:
                    s_wsum[warp_idx] = ptx.popc_u32(bal)
                cute.arch.sync_threads()
                before = Int32(0)
                tot = Int32(0)
                for w in cutlass.range_constexpr(self.nwarps):
                    if w < warp_idx:
                        before = before + s_wsum[w]
                    tot = tot + s_wsum[w]
                ci = base + before + ptx.popc_u32(bal & ((Uint32(1) << Uint32(lane)) - Uint32(1)))
                if (ok != 0) & (ci < self.ms):
                    s_slot_expert[ci] = ev
                    s_slot_mask[ci] = (Uint32(1) << Uint32(nr)) - Uint32(1)
                    s_slot_row[ci] = r0
                base = base + tot
                cute.arch.sync_threads()
            if tidx == 0:
                nb = base
                if nb > self.ms:
                    # more non-empty 16-row chunks than the ms slots: the chunks past ms would never run (their rows
                    # stay unwritten in the caller's torch.empty output); trap instead of dropping them
                    ptx.trap_if(Int32(1))
                    nb = Int32(self.ms)
                s_misc[1] = nb
            cute.arch.sync_threads()
            ns = s_misc[1]
        for i in cutlass.range_constexpr((self.ms * NT + self.nthreads - 1) // self.nthreads):
            idx = tidx + i * self.nthreads
            if idx < ns * NT:
                ck = idx // NT
                s_slot_k[idx] = Int32(ptx.ld_u32(ids_addr + (s_slot_row[ck] + (idx - ck * NT)) * 4))
        cute.arch.sync_threads()
        gs = Int32(0)
        if tidx < ns:
            e = s_slot_expert[tidx]
            p = tidx
            go = Int32(1)
            while go != 0:
                go = Int32(0)
                if p > 0:
                    if s_slot_expert[p - 1] == e:
                        p = p - 1
                        go = Int32(1)
            if ((tidx - p) % self.nch) == 0:
                gs = Int32(1)
        bal = ptx.ballot_u32(gs)
        if lane == 0:
            s_wsum[warp_idx] = ptx.popc_u32(bal)
        cute.arch.sync_threads()
        before = Int32(0)
        total_g = Int32(0)
        for w in cutlass.range_constexpr(self.nwarps):
            if w < warp_idx:
                before = before + s_wsum[w]
            total_g = total_g + s_wsum[w]
        gidx = before + ptx.popc_u32(bal & ((Uint32(1) << Uint32(lane)) - Uint32(1)))
        if gs != 0:
            s_grp_first[gidx] = tidx
        cute.arch.sync_threads()
        ng = total_g
        if tidx < ng:
            nx = ns
            if tidx + 1 < ng:
                nx = s_grp_first[tidx + 1]
            s_grp_n[tidx] = nx - s_grp_first[tidx]
        cute.arch.sync_threads()
        sq = Int32(storage.claim_q.data_ptr().toint())

        if warp_idx == TMA_WARP:
            self._tma_producer(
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
                s_grp_first,
                ng,
                b_mbar,
                sq,
                cnt,
                die,
                pre,
                w13a,
                w13s,
                w2a,
                w2s,
            )
        if warp_idx == MMA_WARP:
            self._mma_issuer(
                [tm16, tm32, tm64, tm128],
                storage,
                ring,
                acc_pipe,
                b_mbar,
                a_smem_layout_staged,
                sfa_smem_layout_staged,
                b_smem_layout_staged,
                sfb_smem_layout_staged,
                sfb_smem_layout_std,
                s_grp_n,
                ng,
                sq,
            )
        if (warp_idx >= LD_WARP0) & (warp_idx < LD_WARP0 + 2):
            self._loader(
                tidx - 32 * LD_WARP0,
                x_addr,
                xsf_addr,
                storage,
                b_mbar,
                s_slot_mask,
                s_slot_k,
                s_grp_first,
                s_grp_n,
                ng,
                sq,
                flag_addr,
                img_addr,
                epoch,
            )
        is_epi = Int32(0)
        if warp_idx < EPI_WARPS:
            is_epi = Int32(1)
        eg = Int32(0)
        et = Int32(tidx)
        if cutlass.const_expr(self.epg >= 2):
            if warp_idx >= LD_WARP0 + 2:
                is_epi = Int32(1)
                eg = (warp_idx - (LD_WARP0 + 2)) // EPI_WARPS + 1
                et = Int32(tidx) - 32 * (LD_WARP0 + 2 - EPI_WARPS)
        if is_epi != 0:
            if warp_idx < EPI_WARPS:
                self._retag_rotation(tidx, flag_addr, epoch, cta, grid0, ng)
            self._epilogue(
                tiled_mma,
                et,
                warp_idx % EPI_WARPS,
                eg,
                lane,
                storage,
                acc_pipe,
                s_slot_expert,
                s_slot_mask,
                s_slot_row,
                s_grp_first,
                s_grp_n,
                ns,
                ng,
                scale_c_addr,
                alpha1_addr,
                alpha2_addr,
                rows_addr,
                flag_addr,
                img_addr,
                epoch,
                b_mbar,
                sq,
            )
            cute.arch.griddepcontrol_launch_dependents()
            ptx.bar_sync(BAR_EPI, self.epi_threads)
            if warp_idx == 0:
                tmem_ptr = cute.arch.retrieve_tmem_ptr(
                    Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding
                )
                cute.arch.dealloc_tmem(tmem_ptr, TMEM_COLS)

    # ------------------------------------------------------------------
    @cute.jit
    def _next_epoch(self, epoch_addr, cta):
        epoch = ptx.ld_relaxed_gpu_u32(epoch_addr + cta * 4) + Uint32(1)
        if epoch == Uint32(0):
            epoch = Uint32(1)
        return epoch

    @cute.jit
    def _retag_rotation(self, tidx, flag_addr, epoch, cta, grid0, ng):
        """pex's rotation (handoff 0): group r = epoch % ms, when inactive, gets this launch's epoch on its 64 flags."""
        r = Int32(epoch % Uint32(self.ms))
        if r >= ng:
            i = Int32(tidx)
            while i * grid0 + cta < FC1_MT:
                w = i * grid0 + cta
                ptx.st_relaxed_gpu_u32(flag_addr + (r * FC1_MT + w) * 4, epoch)
                i = i + 32 * EPI_WARPS

    # ------------------------------------------------------------------ claim queues (pex PEXR, groups for slots)
    @cute.jit
    def _decode(self, code):
        kind = (code >> CLAIM_KIND) & 1
        dq = (code >> CLAIM_DIE) & 1
        i = code & CLAIM_IDX
        per = Int32(FC1_MT // self.nd)
        if kind != 0:
            per = Int32(FC2_MT // self.nd)
        g = i // per
        ii = i - g * per
        mt = ii
        if cutlass.const_expr(self.die_tab != 0):
            mt = (ii // 8) * 16 + dq * 8 + (ii % 8)
        return kind, g, mt

    @cute.jit
    def _claim_next(self, cnt, phase, die, ng, lane, pre, use_pre):
        code = Int32(-1)
        found = Int32(0)
        up = use_pre
        while (found == 0) & (phase < CLAIM_PHASES):
            kind = phase // 2
            dq = die
            if (phase % 2) != 0:
                dq = 1 - die
            n = ng * (FC1_MT // self.nd)
            if kind != 0:
                n = ng * (FC2_MT // self.nd)
            idx = Int32(0)
            if up != 0:
                idx = Int32(pre)
                up = Int32(0)
            else:
                v = Uint32(0)
                if lane == 0:
                    v = ptx.atom_add_relaxed_gpu_u32(cnt + Int64(kind * 2 + dq) * 4, Uint32(1))
                idx = Int32(ptx.shfl_idx0_u32(v))
            if (idx >= 0) & (idx < n):
                code = (kind << CLAIM_KIND) | (dq << CLAIM_DIE) | idx
                found = Int32(1)
            else:
                phase = phase + (3 - self.nd)
        return code, phase

    @cute.jit
    def _claim_put(self, b_mbar, sq, j, code, lane):
        i = j % CLAIM_RING
        if j >= CLAIM_RING:
            cute.arch.mbarrier_wait(b_mbar + self.ce_bar + i, (j // CLAIM_RING - 1) % 2)
        if lane == 0:
            ptx.sts_u32(sq + i * 4, Uint32(code))
            cute.arch.mbarrier_arrive(b_mbar + self.cf_bar + i)
        cute.arch.sync_warp()

    @cute.jit
    def _claim_get(self, b_mbar, sq, j, lane):
        i = j % CLAIM_RING
        cute.arch.mbarrier_wait(b_mbar + self.cf_bar + i, (j // CLAIM_RING) % 2)
        code = Int32(ptx.lds_u32(sq + i * 4))
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(b_mbar + self.ce_bar + i)
        return code

    # ------------------------------------------------------------------
    @cute.jit
    def _tma_producer(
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
        s_grp_first,
        ng,
        b_mbar,
        sq,
        cnt,
        die,
        pre,
        w13a,
        w13s,
        w2a,
        w2s,
    ):
        lane = cute.arch.lane_idx()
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
        pol = Int64(L2_EVICT_FIRST)

        state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_stages)
        phase = Int32(0)
        code, phase = self._claim_next(cnt, phase, die, ng, lane, ptx.shfl_idx0_u32(pre), Int32(1))
        n1 = Int32(-1)
        n2 = Int32(-1)
        if cutlass.const_expr(self.pf >= 1):
            self._prefetch(code, lane, s_slot_expert, s_grp_first, w13a, w13s, w2a, w2s)
            n1, phase = self._claim_next(cnt, phase, die, ng, lane, Uint32(0), Int32(0))
            self._prefetch(n1, lane, s_slot_expert, s_grp_first, w13a, w13s, w2a, w2s)
        if cutlass.const_expr(self.pf >= 2):
            n2, phase = self._claim_next(cnt, phase, die, ng, lane, Uint32(0), Int32(0))
            self._prefetch(n2, lane, s_slot_expert, s_grp_first, w13a, w13s, w2a, w2s)
        j = Int32(0)
        while code >= 0:
            self._claim_put(b_mbar, sq, j, code, lane)
            kind, g, mt = self._decode(code)
            expert = s_slot_expert[s_grp_first[g]]
            kb = Int32(0)
            while kb < FC1_KB:
                ring.producer_acquire(state)
                bar = ring.producer_get_barrier(state)
                if kind != 0:
                    if cutlass.const_expr(self.l2w != 0):
                        cute.copy(
                            tma_atom_a2,
                            tAgA2[(None, mt, kb, expert)],
                            tAsA[(None, state.index)],
                            tma_bar_ptr=bar,
                            cache_policy=pol,
                        )
                        cute.copy(
                            tma_atom_sfa2,
                            tAgSFA2[(None, mt, kb, expert)],
                            tAsSFA[(None, state.index)],
                            tma_bar_ptr=bar,
                            cache_policy=pol,
                        )
                    else:
                        cute.copy(
                            tma_atom_a2,
                            tAgA2[(None, mt, kb, expert)],
                            tAsA[(None, state.index)],
                            tma_bar_ptr=bar,
                        )
                        cute.copy(
                            tma_atom_sfa2,
                            tAgSFA2[(None, mt, kb, expert)],
                            tAsSFA[(None, state.index)],
                            tma_bar_ptr=bar,
                        )
                else:
                    if cutlass.const_expr(self.l2w != 0):
                        cute.copy(
                            tma_atom_a1,
                            tAgA1[(None, mt, kb, expert)],
                            tAsA[(None, state.index)],
                            tma_bar_ptr=bar,
                            cache_policy=pol,
                        )
                        cute.copy(
                            tma_atom_sfa1,
                            tAgSFA1[(None, mt, kb, expert)],
                            tAsSFA[(None, state.index)],
                            tma_bar_ptr=bar,
                            cache_policy=pol,
                        )
                    else:
                        cute.copy(
                            tma_atom_a1,
                            tAgA1[(None, mt, kb, expert)],
                            tAsA[(None, state.index)],
                            tma_bar_ptr=bar,
                        )
                        cute.copy(
                            tma_atom_sfa1,
                            tAgSFA1[(None, mt, kb, expert)],
                            tAsSFA[(None, state.index)],
                            tma_bar_ptr=bar,
                        )
                state.advance()
                kb = kb + 1
            j = j + 1
            if cutlass.const_expr(self.pf == 0):
                code, phase = self._claim_next(cnt, phase, die, ng, lane, Uint32(0), Int32(0))
            elif cutlass.const_expr(self.pf == 1):
                code = n1
                n1, phase = self._claim_next(cnt, phase, die, ng, lane, Uint32(0), Int32(0))
                self._prefetch(n1, lane, s_slot_expert, s_grp_first, w13a, w13s, w2a, w2s)
            else:
                code = n1
                n1 = n2
                n2, phase = self._claim_next(cnt, phase, die, ng, lane, Uint32(0), Int32(0))
                self._prefetch(n2, lane, s_slot_expert, s_grp_first, w13a, w13s, w2a, w2s)
        self._claim_put(b_mbar, sq, j, Int32(-1), lane)
        ring.producer_tail(state)

    @cute.jit
    def _prefetch(self, code, lane, s_slot_expert, s_grp_first, w13a, w13s, w2a, w2s):
        """Lanes 0-4: L2 prefetch of tile ``code``'s weights (4 x 64 KiB FP4 rows + 32 KiB scale atoms)."""
        if code >= 0:
            kind, g, mt = self._decode(code)
            e = Int64(s_slot_expert[s_grp_first[g]])
            base = w13a + e * (2 * INTER * HIDDEN // 2) + Int64(mt) * (128 * HIDDEN // 2)
            sfb = w13s + e * (2 * INTER * HIDDEN // 16) + Int64(mt) * (128 * HIDDEN // 16)
            if kind != 0:
                base = w2a + e * (HIDDEN * INTER // 2) + Int64(mt) * (128 * INTER // 2)
                sfb = w2s + e * (HIDDEN * INTER // 16) + Int64(mt) * (128 * INTER // 16)
            if lane < 4:
                prefetch_l2(base + Int64(lane) * 65536, Int32(65536))
            if lane == 4:
                prefetch_l2(sfb, Int32(32768))

    # ------------------------------------------------------------------
    def _s2t_partition(self, sSF, tSF):
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(self.cta_group), cutlass.Float8E4M3FN
        )
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_compact_s2t_)
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t

    @cute.jit
    def _mma_issuer(
        self,
        tms,
        storage,
        ring,
        acc_pipe,
        b_mbar,
        a_smem_layout_staged,
        sfa_smem_layout_staged,
        b_smem_layout_staged,
        sfb_smem_layout_staged,
        sfb_smem_layout_std,
        s_grp_n,
        ng,
        sq,
    ):
        """v2: per k-block ONE SFA copy, ONE SFB copy and 4 MMAs of N = 16 x 2^ceil(log2 n) (the group's chunks as one
        operand). Each output column is still one accumulator, K ascending, ACCUMULATE off on the tile's first
        instruction; columns past the group's rows are computed on stale operand rows and never read."""
        lane = cute.arch.lane_idx()
        nv = len(self.ns)
        tm0 = tms[0]
        tmx = tms[nv - 1]
        tilx = (128, self.nmax, KTILE)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_std)
        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding
        )
        sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + self.sfa_col, dtype=cutlass.Float8E4M3FN)
        tCtSFA = cute.make_tensor(
            sfa_tmem_ptr,
            blockscaled_utils.make_tmem_layout_sfa(
                tm0,
                (128, 16, KTILE),
                self.sf_vec_size,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            ),
        )
        sfb_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + self.sfb_col, dtype=cutlass.Float8E4M3FN)
        tCtSFBx = cute.make_tensor(
            sfb_tmem_ptr,
            blockscaled_utils.make_tmem_layout_sfb(
                tmx, tilx, self.sf_vec_size, cute.slice_(sfb_smem_layout_std, (None, None, None, 0))
            ),
        )
        copy_s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = self._s2t_partition(sSFA, tCtSFA)
        copy_s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = self._s2t_partition(sSFB, tCtSFBx)
        # per N: A / B fragments, accumulators (stage = nmax columns), SFB TMEM view
        frA = []
        frB = []
        accs = []
        sfbs = []
        for vi in cutlass.range_constexpr(nv):
            nn_ = self.ns[vi]
            tmv_ = tms[vi]
            tilv = (128, nn_, KTILE)
            rep_ = self.nmax // nn_
            bl = sm100_utils.make_smem_layout_b(tmv_, tilv, cutlass.Float4E2M1FN, self.ub * rep_)
            sBv = storage.sB.get_tensor(bl.outer, swizzle=bl.inner)
            frA.append(tmv_.make_fragment_A(sA))
            frB.append(tmv_.make_fragment_B(sBv))
            fake = tmv_.make_fragment_C(
                cute.append(tmv_.partition_shape_C((128, nn_)), self.acc_stages * rep_)
            )
            accs.append(cute.make_tensor(acc_tmem_ptr, fake.layout))
            sfl = blockscaled_utils.make_smem_layout_sfb(tmv_, tilv, self.sf_vec_size, 1)
            sfbs.append(
                cute.make_tensor(
                    sfb_tmem_ptr,
                    blockscaled_utils.make_tmem_layout_sfb(
                        tmv_, tilv, self.sf_vec_size, cute.slice_(sfl, (None, None, None, 0))
                    ),
                )
            )
        num_kphases = cute.size(frA[0], mode=[2])

        ring_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_stages
        )
        acc_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.acc_stages
        )
        u = Int32(0)  # B units (k-blocks) consumed so far
        j = Int32(0)
        code = self._claim_get(b_mbar, sq, j, lane)
        while code >= 0:
            kind, g, mt = self._decode(code)
            n = s_grp_n[g]
            vsel = Int32(0)
            for vi in cutlass.range_constexpr(1, nv):
                if n * 16 > self.ns[vi - 1]:
                    vsel = Int32(vi)
            acc_pipe.producer_acquire(acc_state)
            kb = Int32(0)
            while kb < FC1_KB:
                ring.consumer_wait(ring_state)
                ui = u % self.ub
                cute.arch.mbarrier_wait(b_mbar + self.uf_bar + ui, (u // self.ub) % 2)
                ptx.fence_proxy_async_shared()
                cute.copy(
                    copy_s2t_sfa, tCsSFA_s2t[(None, None, None, None, ring_state.index)], tCtSFA_s2t
                )
                cute.copy(copy_s2t_sfb, tCsSFB_s2t[(None, None, None, None, ui)], tCtSFB_s2t)
                if cutlass.const_expr(self.diag != 1):
                    for vi in cutlass.range_constexpr(nv):
                        if vsel == vi:
                            acc_v = accs[vi][
                                (None, None, None, acc_state.index * (self.nmax // self.ns[vi]))
                            ]
                            for kp in cutlass.range_constexpr(num_kphases):
                                tms[vi].set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                                tms[vi].set(tcgen05.Field.SFB, sfbs[vi][(None, None, kp)].iterator)
                                if cutlass.const_expr(kp == 0):
                                    tms[vi].set(tcgen05.Field.ACCUMULATE, kb != 0)
                                else:
                                    tms[vi].set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(
                                    tms[vi],
                                    acc_v,
                                    frA[vi][(None, None, kp, ring_state.index)],
                                    frB[vi][(None, None, kp, ui * (self.nmax // self.ns[vi]))],
                                    acc_v,
                                )
                with cute.arch.elect_one():
                    tcgen05.commit(b_mbar + self.ue_bar + ui)
                u = u + 1
                ring.consumer_release(ring_state)
                ring_state.advance()
                kb = kb + 1
            acc_pipe.producer_commit(acc_state)
            acc_state.advance()
            j = j + 1
            code = self._claim_get(b_mbar, sq, j, lane)
        acc_pipe.producer_tail(acc_state)

    # ------------------------------------------------------------------
    @cute.jit
    def _loader(
        self,
        q,
        x_addr,
        xsf_addr,
        storage,
        b_mbar,
        s_slot_mask,
        s_slot_k,
        s_grp_first,
        s_grp_n,
        ng,
        sq,
        flag_addr,
        img_addr,
        epoch,
    ):
        """Warps 6-7 (q = 0..63): one B unit per (tile, k-block), in the MMA's order.

        FC1 unit kb: for each chunk c < n, pex16's activation gather of slot s0 + c (thread q: rows q // 8 and + 8,
        16-byte chunk q % 8; scale word q % 4 of row q // 4) at rows 16 c + .. of the unit (cp.async, zero fill past the
        slot's rows), then ONE noinc arrival per thread. FC2 unit kb: thread 0 bulk-copies the group image's k-block
        (n x 2 KiB of rows + the 2 KiB standard SFB) once the group's flags 4 kb .. 4 kb + 3 carry the epoch."""
        lane = q % 32
        sb = Int32(storage.sB.data_ptr().toint())
        ssfb = Int32(storage.sSFB.data_ptr().toint())
        uf0 = Int32((b_mbar + self.uf_bar).toint())
        n_r = q // 8
        c16 = q - n_r * 8
        n2 = q // 4
        jj = q - n2 * 4
        off_c = n_r * 128 + ((c16 ^ (n_r % 8)) * 16)
        u = Int32(0)
        j = Int32(0)
        code = self._claim_get(b_mbar, sq, j, lane)
        while code >= 0:
            kind, g, mt = self._decode(code)
            n = s_grp_n[g]
            s0 = s_grp_first[g]
            if kind == 0:
                src0 = []
                src1 = []
                srcs = []
                okc = []
                for c in cutlass.range_constexpr(self.nch):
                    slot = s0 + c
                    if c >= n:
                        slot = s0
                    msk = s_slot_mask[slot]
                    base_k = slot * NT
                    tok0 = s_slot_k[base_k]
                    ok0 = Int32(0)
                    t0 = tok0
                    if ((msk >> Uint32(n_r)) & Uint32(1)) != Uint32(0):
                        ok0 = Int32(16)
                        t0 = s_slot_k[base_k + n_r]
                    ok1 = Int32(0)
                    t1 = tok0
                    if ((msk >> Uint32(n_r + 8)) & Uint32(1)) != Uint32(0):
                        ok1 = Int32(16)
                        t1 = s_slot_k[base_k + n_r + 8]
                    oks = Int32(0)
                    ts = tok0
                    if ((msk >> Uint32(n2)) & Uint32(1)) != Uint32(0):
                        oks = Int32(4)
                        ts = s_slot_k[base_k + n2]
                    src0.append(x_addr + Int64(t0) * X_ROW_BYTES + c16 * 16)
                    src1.append(x_addr + Int64(t1) * X_ROW_BYTES + c16 * 16)
                    srcs.append(xsf_addr + Int64(ts) * X_SF_ROW_BYTES + jj * 4)
                    okc.append(ok0 | (ok1 << 8) | (oks << 16))
                kb = Int32(0)
                while kb < FC1_KB:
                    ui = u % self.ub
                    if u >= self.ub:
                        cute.arch.mbarrier_wait(b_mbar + self.ue_bar + ui, (u // self.ub - 1) % 2)
                    if cutlass.const_expr(self.diag != 2):
                        for c in cutlass.range_constexpr(self.nch):
                            if c < n:
                                dst = sb + ui * self.unit_b + c * B_UNIT_BYTES + off_c
                                ok = okc[c]
                                ptx.cp_async_16(dst, src0[c] + kb * 128, ok & 0xFF)
                                ptx.cp_async_16(dst + 1024, src1[c] + kb * 128, (ok >> 8) & 0xFF)
                                ptx.cp_async_4(
                                    ssfb
                                    + ui * SFB_STD
                                    + jj * 512
                                    + (16 * (c % 2) + n2) * 16
                                    + (c // 2) * 4,
                                    srcs[c] + kb * 16,
                                    ok >> 16,
                                )
                        ptx.cp_async_mbar_arrive_noinc(uf0 + ui * 8)
                    else:
                        cute.arch.mbarrier_arrive(b_mbar + self.uf_bar + ui)
                    u = u + 1
                    kb = kb + 1
            else:
                fa = flag_addr + (g * FC1_MT + q) * 4
                seen = Int32(0)
                if ptx.ld_acquire_gpu_u32(fa) == epoch:
                    seen = Int32(1)
                gi = img_addr + Int64(g) * self.gimg
                kb = Int32(0)
                while kb < FC2_KB:
                    if (q // 4) == kb:
                        while seen == 0:
                            if ptx.ld_acquire_gpu_u32(fa) == epoch:
                                seen = Int32(1)
                    ptx.bar_sync(BAR_LD, 64)
                    ui = u % self.ub
                    if u >= self.ub:
                        cute.arch.mbarrier_wait(b_mbar + self.ue_bar + ui, (u // self.ub - 1) % 2)
                    dq0 = q == 0
                    if cutlass.const_expr(self.diag == 2):
                        dq0 = q < 0
                    if dq0:
                        ptx.fence_proxy_async_global()
                        bar = uf0 + ui * 8
                        ptx.mbar_arrive_expect_tx(bar, n * B_UNIT_BYTES + SFB_STD)
                        ptx.bulk_g2s(
                            sb + ui * self.unit_b, gi + kb * self.unit_b, n * B_UNIT_BYTES, bar
                        )
                        ptx.bulk_g2s(
                            ssfb + ui * SFB_STD,
                            gi + self.gimg_b + kb * SFB_STD,
                            Int32(SFB_STD),
                            bar,
                        )
                    else:
                        cute.arch.mbarrier_arrive(b_mbar + self.uf_bar + ui)
                    u = u + 1
                    kb = kb + 1
            j = j + 1
            code = self._claim_get(b_mbar, sq, j, lane)

    # ------------------------------------------------------------------
    @cute.jit
    def _epilogue(
        self,
        tiled_mma,
        tidx,
        warp_idx,
        eg,
        lane,
        storage,
        acc_pipe,
        s_slot_expert,
        s_slot_mask,
        s_slot_row,
        s_grp_first,
        s_grp_n,
        ns,
        ng,
        scale_c_addr,
        alpha1_addr,
        alpha2_addr,
        rows_addr,
        flag_addr,
        img_addr,
        epoch,
        b_mbar,
        sq,
    ):
        hst = Int32(storage.hstage.data_ptr().toint())
        s_scal = storage.slot_scalars.get_tensor(cute.make_layout(3 * self.ms))
        for part in cutlass.range_constexpr((self.ms + self.epi_threads - 1) // self.epi_threads):
            s = tidx + part * self.epi_threads
            if (s < ns) & (s < self.ms):
                e_t = s_slot_expert[s]
                s_scal[s] = ptx.ld_nc_f32(alpha1_addr + e_t * 4)
                s_scal[self.ms + s] = ptx.ld_nc_f32(scale_c_addr + e_t * 4)
                s_scal[2 * self.ms + s] = ptx.ld_nc_f32(alpha2_addr + e_t * 4)
        ptx.bar_sync(BAR_EPI, self.epi_threads)
        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages * self.nch))
        tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
        lane_off = (warp_idx * 32) << 16
        acc_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.acc_stages
        )
        v = cute.make_rmem_tensor((NT,), Float32)
        hid_in_tile = warp_idx * 32 + (lane % 8) * 4 + lane // 8
        j = Int32(0)
        code = self._claim_get(b_mbar, sq, j, lane)
        while code >= 0:
            kind, g, mt = self._decode(code)
            n = s_grp_n[g]
            s0 = s_grp_first[g]
            acc_pipe.consumer_wait(acc_state)
            a0 = acc_state.index * self.nch
            c = eg
            ne = n
            if cutlass.const_expr(self.diag == 3):
                ne = Int32(
                    0
                )  # diag 3: no epilogue work (accumulators released unread; FC1 flags still published)
            while c < ne:
                slot = s0 + c
                mask = s_slot_mask[slot]
                taddr = Int32(tCtAcc_base[(None, None, None, a0 + c)].iterator.toint()) + lane_off
                vals = ptx.tmem_ld_32x32b_xn(taddr, NT)
                for i in cutlass.range_constexpr(NT):
                    v[i] = vals[i]
                if kind != 0:
                    a2 = s_scal[2 * self.ms + slot]
                    col = mt * 128 + hid_in_tile
                    if cutlass.const_expr(self.fcs == 0):
                        for i in cutlass.range_constexpr(NT):
                            if ((mask >> Uint32(i)) & Uint32(1)) != Uint32(0):
                                ptx.st_u16(
                                    rows_addr + (Int64(s_slot_row[slot] + i) * HIDDEN + col) * 2,
                                    ptx.bf16_bits(ptx.mul_rn(v[i], a2)),
                                )
                    else:
                        # same values (FMUL then cvt.rn.satfinite.bf16) staged row-major, then 16-byte row segments
                        stg = hst + eg * 4096
                        for i in cutlass.range_constexpr(NT):
                            ptx.sts_u16(
                                stg + i * 256 + hid_in_tile * 2, ptx.bf16_bits(ptx.mul_rn(v[i], a2))
                            )
                        ptx.bar_sync(3 + eg, 32 * EPI_WARPS)
                        for k in cutlass.range_constexpr(2):
                            job = tidx - eg * 32 * EPI_WARPS + k * 32 * EPI_WARPS
                            row = job // 16
                            seg = job - row * 16
                            if ((mask >> Uint32(row)) & Uint32(1)) != Uint32(0):
                                d = ptx.lds_v4_u32(stg + row * 256 + seg * 16)
                                ptx.st_v4_u32(
                                    rows_addr
                                    + (Int64(s_slot_row[slot] + row) * HIDDEN + mt * 128 + seg * 8)
                                    * 2,
                                    d[0],
                                    d[1],
                                    d[2],
                                    d[3],
                                )
                        ptx.bar_sync(3 + eg, 32 * EPI_WARPS)
                else:
                    self._swiglu_quant_to_stage(
                        v,
                        warp_idx,
                        lane,
                        mask,
                        s_scal[slot],
                        s_scal[self.ms + slot],
                        Int32(NT),
                        hst + c * HST_BYTES,
                    )
                c = c + self.epg
            cute.arch.fence_view_async_tmem_load()
            with cute.arch.elect_one():
                acc_pipe.consumer_release(acc_state)
            acc_state.advance()
            if kind == 0:
                ptx.bar_sync(BAR_EPI, self.epi_threads)
                kbb = mt // 4
                jobs = ne * 48
                t = Int32(tidx)
                while t < jobs:
                    cc = t // 48
                    r = t - cc * 48
                    img = img_addr + Int64(g) * self.gimg
                    hb = hst + cc * HST_BYTES
                    if r < 32:
                        row = r // 2
                        half = r - row * 2
                        cq = 2 * (mt - kbb * 4) + half
                        d = ptx.lds_v4_u32(hb + row * 32 + half * 16)
                        ptx.st_v4_u32(
                            img
                            + kbb * self.unit_b
                            + (cc * NT + row) * 128
                            + ((cq ^ (row % 8)) * 16),
                            d[0],
                            d[1],
                            d[2],
                            d[3],
                        )
                    else:
                        row = r - 32
                        w1 = ptx.lds_u32(hb + HST_SF + row * 4)
                        ptx.st_u32(
                            img
                            + self.gimg_b
                            + kbb * SFB_STD
                            + (mt - kbb * 4) * 512
                            + (16 * (cc % 2) + row) * 16
                            + (cc // 2) * 4,
                            w1,
                        )
                    t = t + self.epi_threads
                ptx.fence_proxy_async_global()
                ptx.bar_sync(BAR_EPI, self.epi_threads)
                if tidx == 0:
                    ptx.fence_acq_rel_gpu()
                    ptx.st_relaxed_gpu_u32(flag_addr + (g * FC1_MT + mt) * 4, epoch)
            j = j + 1
            code = self._claim_get(b_mbar, sq, j, lane)

    # ------------------------------------------------------------------ pex's FC1 epilogue arithmetic, unchanged
    @cute.jit
    def _swiglu_quant_to_stage(self, v, warp_idx, lane, mask, s_gate, s_c, num_tokens, hst):
        is_up = (lane % 16) < 8
        t_neg = ptx.mul_ftz(s_gate, Float32(-LOG2E_F32))
        one = Float32(1.0)
        rcp6 = Float32(RCP6_F32)
        for p in cutlass.range_constexpr(NT // 2):
            n0 = 2 * p
            g0 = cute.arch.shuffle_sync_down(v[n0], 8)
            g1 = cute.arch.shuffle_sync_down(v[n0 + 1], 8)
            x = ptx.mul_rn_x2(g0, g1, t_neg, t_neg)
            d = ptx.add_rn_x2(ptx.ex2_approx(x[0]), ptx.ex2_approx(x[1]), one, one)
            gs = ptx.mul_rn_x2(g0, g1, ptx.rcp_approx_ftz(d[0]), ptx.rcp_approx_ftz(d[1]))
            u = ptx.fma_rn_zero_x2(v[n0], v[n0 + 1], s_gate, s_gate)
            hh = ptx.mul_rn_x2(u[0], u[1], gs[0], gs[1])
            h0 = Float32(0.0)
            h1 = Float32(0.0)
            if is_up:
                h0 = hh[0]
                h1 = hh[1]
            a = ptx.mul_rn_x2(self._block_amax(h0), self._block_amax(h1), s_c, s_c)
            qq = ptx.mul_rn_x2(a[0], a[1], rcp6, rcp6)
            self._quant_store(h0, qq[0], s_c, n0, mask, num_tokens, warp_idx, lane, hst)
            self._quant_store(h1, qq[1], s_c, n0 + 1, mask, num_tokens, warp_idx, lane, hst)

    @cute.jit
    def _block_amax(self, h):
        am = cute.math.absf(h)
        am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 1))
        am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 2))
        am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 4))
        am = cute.arch.fmax(am, cute.arch.shuffle_sync_bfly(am, 16))
        return am

    @cute.jit
    def _quant_store(self, h, q, s_c, n, mask, num_tokens, warp_idx, lane, hst):
        sf = ptx.cvt_e4m3_rn_sat(q)
        sf_f = ptx.e4m3_to_f32(sf)
        osc = Float32(0.0)
        if sf_f != Float32(0.0):
            osc = ptx.rcp_approx_ftz(sf_f)
        partner = cute.arch.shuffle_sync_down(h, 16)
        c = ptx.mul_rn_x2(ptx.mul_ftz(h, osc), ptx.mul_ftz(partner, osc), s_c, s_c)
        byte = ptx.cvt_e2m1x2(c[0], c[1])
        routed = (((mask >> Uint32(n)) & Uint32(1)) != Uint32(0)) & (n < num_tokens)
        if not routed:
            byte = Uint32(0)
            sf = Uint32(0)
        if lane < 8:
            ptx.sts_u8(hst + n * 32 + warp_idx * 8 + lane, byte)
        if lane == 0:
            ptx.sts_u8(hst + HST_SF + n * 4 + warp_idx, sf)
