# kf35p: a generated prefill MoE (kf_prefill_moe35) ported to
# DWDP TP1 / 256 experts with the served CUTEDSL FC1 arithmetic (exact gate / up split, global_sf quantization);
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# generated candidate (routing tile 256), verbatim except the
# integration block at the end of this file (size-independent compile cache + one bounded scratch per device).
# TEP4 ctx-prefill routed experts (NVFP4), own CuTe DSL kernels.
#
# sort_stage : 2 kernels  (per-chunk expert histogram -> stable scatter + tile tables), served moe_sort format, tile 256
# gemm_stage : gather kernel (x rows -> permuted A + swizzled SFA, expert tile ranges)
#              FC1 persistent grouped NVFP4 GEMM (tcgen05 mxf4nvf4) + SwiGLU + NVFP4 quant epilogue -> h, h_sf
#              FC2 persistent grouped NVFP4 GEMM + alpha -> BF16 epilogue (n-shuffle) -> gemm2_out rows
# The GEMM mainloop structure (TMA warp / MMA warp / epilogue warps, TMEM accumulators) follows the public CUTLASS
# CuTe DSL example examples/python/CuTeDSL/cute/blackwell/kernel/blockscaled_gemm/dense_blockscaled_gemm_persistent.py.

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_ptr
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

ACCEPTS_SERVED_SORT = True

LOCAL = 256
TOPK = 8
H = 4096
INTER = 4096
SF_VEC = 16
TILE = 256  # routing tile (rows per expert padded to a multiple of TILE) = MMA tile M (2-CTA)
SORT_TPB = 256  # tokens per sort CTA
SORT_NWARP = SORT_TPB // 32
SORT_PARTS = SORT_TPB // 64  # threads per expert in the chunk-prefix pass
GATHER_TPB = 512
# Expert tail tiles with <= 64 / <= 128 valid rows run in swapped orientation (weights = MMA M, tokens = MMA N with
# N = 64 / 128): same per-element K order / arithmetic, only less padding work.
SWAP_TAILS = True
# Dynamic persistent scheduling: after its first (static) work unit, each 2-CTA cluster claims the next unit from a
# global counter (reset by the gather kernel every call); the leader CTA's scheduler warp broadcasts the unit id to
# both CTAs through a small smem ring.
DYN_SCHED = False
# A/B timing harness (diagnostic definition only): odd T selects the AB_VARIANT feature set. Off in served runs.
AB_TEST = False
AB_VARIANT = dict()
SCHED_STAGES = 4
CTR_FC1 = LOCAL + 8  # counter slots inside the estart scratch buffer (LOCAL + 16 ints)
CTR_FC2 = LOCAL + 12


def max_num_tiles(T):
    ne = T * TOPK
    if ne <= LOCAL:
        return ne
    return (ne + (TILE - 1) * LOCAL) // TILE


# ----------------------------------------------------------------------------------------------------------------------
# Sort (moe_sort equivalent): stable by (local expert, expanded index), experts padded to TILE rows, ascending.
# ----------------------------------------------------------------------------------------------------------------------
@cute.jit
def _token_mask(ids: cute.Tensor, tok, T):
    lo = cutlass.Int32(0)
    hi = cutlass.Int32(0)
    if tok < T:
        for k in cutlass.range_constexpr(TOPK):
            e = ids[tok * TOPK + k]
            if e < LOCAL:
                if e < 32:
                    lo = lo | (cutlass.Int32(1) << e)
                else:
                    hi = hi | (cutlass.Int32(1) << (e - 32))
    return lo, hi


@cute.kernel
def _count_kernel(ids: cute.Tensor, counts: cute.Tensor, T: cutlass.Int32):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    smem = utils.SmemAllocator()
    s_cnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout(SORT_NWARP * LOCAL), 16)
    tok = bidx * SORT_TPB + tidx
    lo, hi = _token_mask(ids, tok, T)
    cute.arch.griddepcontrol_launch_dependents()
    for e in cutlass.range_constexpr(LOCAL):
        bit = cutlass.Int32(0)
        if cutlass.const_expr(e < 32):
            bit = (lo >> e) & 1
        else:
            bit = (hi >> (e - 32)) & 1
        b = cute.arch.vote_ballot_sync(bit != 0)
        if lane == 0:
            s_cnt[warp * LOCAL + e] = cute.arch.popc(b)
    cute.arch.sync_threads()
    if tidx < LOCAL:
        s = cutlass.Int32(0)
        for w in cutlass.range_constexpr(SORT_NWARP):
            s = s + s_cnt[w * LOCAL + tidx]
        counts[bidx * LOCAL + tidx] = s


@cute.kernel
def _scatter_kernel(
    ids: cute.Tensor,
    counts: cute.Tensor,
    e2p: cute.Tensor,
    p2e: cute.Tensor,
    t2e: cute.Tensor,
    t2lim: cute.Tensor,
    nnz: cute.Tensor,
    T: cutlass.Int32,
    nchunk: cutlass.Int32,
):
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    warp = tidx // 32
    lane = tidx % 32
    smem = utils.SmemAllocator()
    s_part = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * SORT_PARTS * LOCAL), 16)
    s_tot = smem.allocate_tensor(cutlass.Int32, cute.make_layout(LOCAL), 16)
    s_pre = smem.allocate_tensor(cutlass.Int32, cute.make_layout(LOCAL), 16)
    s_tcnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout(LOCAL), 16)
    s_tstart = smem.allocate_tensor(cutlass.Int32, cute.make_layout(LOCAL + 1), 16)
    s_ball = smem.allocate_tensor(cutlass.Int32, cute.make_layout(SORT_NWARP * LOCAL), 16)
    s_wpre = smem.allocate_tensor(cutlass.Int32, cute.make_layout(SORT_NWARP * LOCAL), 16)

    # expert totals over all chunks and prefix over the chunks before this one
    e_ = tidx % LOCAL
    part = tidx // LOCAL
    tot = cutlass.Int32(0)
    pre = cutlass.Int32(0)
    for c in cutlass.range(part, nchunk, SORT_PARTS, unroll=1):
        v = counts[c * LOCAL + e_]
        tot = tot + v
        if c < bidx:
            pre = pre + v
    s_part[part * LOCAL + e_] = tot
    s_part[SORT_PARTS * LOCAL + part * LOCAL + e_] = pre

    tok = bidx * SORT_TPB + tidx
    lo, hi = _token_mask(ids, tok, T)
    for e in cutlass.range_constexpr(LOCAL):
        bit = cutlass.Int32(0)
        if cutlass.const_expr(e < 32):
            bit = (lo >> e) & 1
        else:
            bit = (hi >> (e - 32)) & 1
        b = cute.arch.vote_ballot_sync(bit != 0)
        if lane == 0:
            s_ball[warp * LOCAL + e] = b
    cute.arch.sync_threads()

    if tidx < LOCAL:
        tt = cutlass.Int32(0)
        pp = cutlass.Int32(0)
        for p in cutlass.range_constexpr(SORT_PARTS):
            tt = tt + s_part[p * LOCAL + tidx]
            pp = pp + s_part[SORT_PARTS * LOCAL + p * LOCAL + tidx]
        s_tot[tidx] = tt
        s_pre[tidx] = pp
        s_tcnt[tidx] = (tt + (TILE - 1)) // TILE
        acc = cutlass.Int32(0)
        for w in cutlass.range_constexpr(SORT_NWARP):
            s_wpre[w * LOCAL + tidx] = acc
            acc = acc + cute.arch.popc(s_ball[w * LOCAL + tidx])
    cute.arch.sync_threads()
    if tidx == 0:
        acc = cutlass.Int32(0)
        for x in cutlass.range_constexpr(LOCAL):
            s_tstart[x] = acc
            acc = acc + s_tcnt[x]
        s_tstart[LOCAL] = acc
    cute.arch.sync_threads()

    if tok < T:
        lt = (cutlass.Int32(1) << lane) - 1
        for k in cutlass.range_constexpr(TOPK):
            e = ids[tok * TOPK + k]
            pos = cutlass.Int32(-1)
            if e < LOCAL:
                pos = (
                    s_tstart[e] * TILE
                    + s_pre[e]
                    + s_wpre[warp * LOCAL + e]
                    + cute.arch.popc(s_ball[warp * LOCAL + e] & lt)
                )
                p2e[pos] = tok * TOPK + k
            e2p[tok * TOPK + k] = pos

    if bidx == 0:
        total = s_tstart[LOCAL]
        for i in cutlass.range(tidx, total, SORT_TPB, unroll=1):
            ee = cutlass.Int32(0)
            for x in cutlass.range_constexpr(LOCAL):
                if s_tstart[x] <= i:
                    if s_tcnt[x] > 0:
                        ee = cutlass.Int32(x)
            st = s_tstart[ee] * TILE
            lim = (i + 1) * TILE
            end = st + s_tot[ee]
            if end < lim:
                lim = end
            t2e[i] = ee
            t2lim[i] = lim
        if tidx == 0:
            nnz[0] = total


@cute.jit
def _sort_launch(
    ids_ptr: cute.Pointer,
    counts_ptr: cute.Pointer,
    e2p_ptr: cute.Pointer,
    p2e_ptr: cute.Pointer,
    t2e_ptr: cute.Pointer,
    t2lim_ptr: cute.Pointer,
    nnz_ptr: cute.Pointer,
    T: cutlass.Int32,
    nchunk: cutlass.Int32,
    max_tiles: cutlass.Int32,
    stream: cuda.CUstream,
):
    ids = cute.make_tensor(ids_ptr, cute.make_layout(T * TOPK))
    counts = cute.make_tensor(counts_ptr, cute.make_layout(nchunk * LOCAL))
    e2p = cute.make_tensor(e2p_ptr, cute.make_layout(T * TOPK))
    p2e = cute.make_tensor(p2e_ptr, cute.make_layout(max_tiles * TILE))
    t2e = cute.make_tensor(t2e_ptr, cute.make_layout(max_tiles))
    t2lim = cute.make_tensor(t2lim_ptr, cute.make_layout(max_tiles))
    nnz = cute.make_tensor(nnz_ptr, cute.make_layout(1))
    _count_kernel(ids, counts, T).launch(grid=(nchunk, 1, 1), block=(SORT_TPB, 1, 1), stream=stream)
    _scatter_kernel(ids, counts, e2p, p2e, t2e, t2lim, nnz, T, nchunk).launch(
        grid=(nchunk, 1, 1), block=(SORT_TPB, 1, 1), stream=stream, use_pdl=True
    )


# ----------------------------------------------------------------------------------------------------------------------
# Gather: permuted A rows (+ swizzled 128x4 SFA) from x by permuted_idx_to_expanded_idx; padding rows -> 0.
# Block 0 also derives each expert's tile range (estart[e] = first tile of expert e) from t2e for the GEMM scheduler.
# ----------------------------------------------------------------------------------------------------------------------
@cute.jit
def _tile_rows_read(lim, m, swap_mode: cutlass.Constexpr):
    """Rows of routing tile m that the GEMMs read: a swapped tail tile (swap_mode 1: <= 64 valid rows; 2: also
    <= 128) reads only its first N = 64 / 128 token rows (and its first 128-row scale block)."""
    keep = cutlass.Int32(TILE)
    v = lim - m * TILE
    if cutlass.const_expr(swap_mode >= 2):
        if v <= 128:
            keep = cutlass.Int32(128)
    if cutlass.const_expr(swap_mode >= 1):
        if v <= 64:
            keep = cutlass.Int32(64)
    return keep


@cute.kernel
def _gather_kernel(
    x: cute.Tensor,  # ((4, 128), T) Int32 : 16-byte vectors of a 2048-byte row
    xsf: cute.Tensor,  # ((4, 16), T) Int32 : 16-byte vectors of a 256-byte scale row
    p2e: cute.Tensor,
    t2e: cute.Tensor,
    t2lim: cute.Tensor,
    nnz: cute.Tensor,
    xp: cute.Tensor,  # ((4, 128), M) Int32
    xpsf: cute.Tensor,  # ((4, 2048), M / 128) Int32 : 128x4-swizzled scale blocks of 128 rows
    estart: cute.Tensor,  # (LOCAL + 1) Int32
    swap_mode: cutlass.Constexpr,
):
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    ntile = nnz[0]
    if bidx == 0:
        if tidx == 0:
            estart[CTR_FC1] = 0
            estart[CTR_FC2] = 0
        if tidx <= LOCAL:
            # lower_bound of expert tidx in t2e[0:ntile] (sorted ascending); fixed trip count (ntile < 2^16)
            lo = cutlass.Int32(0)
            hi = ntile
            for _it in cutlass.range_constexpr(16):
                if lo < hi:
                    mid = (lo + hi) // 2
                    if t2e[mid] < tidx:
                        lo = mid + 1
                    else:
                        hi = mid
            estart[tidx] = lo
    gdim, _, _ = cute.arch.grid_dim()
    warp = tidx // 32
    lane = tidx % 32
    NW = GATHER_TPB // 32
    frag = cute.make_rmem_tensor((4, 4), cutlass.Int32)
    # rows of all active tiles split evenly over the CTAs (contiguous ranges)
    total = ntile * TILE
    per = (total + gdim - 1) // gdim
    per = ((per + NW - 1) // NW) * NW
    r0 = bidx * per
    r1 = r0 + per
    if r1 > total:
        r1 = total
    for p in cutlass.range(r0 + warp, r1, NW, unroll=4):
        lim = t2lim[p // TILE]
        # rows of a swapped tail tile past its MMA N are never read by the GEMMs
        if p % TILE < _tile_rows_read(lim, p // TILE, swap_mode):
            valid = p < lim
            t = cutlass.Int32(0)
            if valid:
                t = p2e[p] // TOPK
            for j in cutlass.range_constexpr(4):
                cute.autovec_copy(x[(None, lane + 32 * j), t], frag[None, j])
            if p >= lim:
                frag.fill(0)
            for j in cutlass.range_constexpr(4):
                cute.autovec_copy(frag[None, j], xp[(None, lane + 32 * j), p])

    # Scale factors, one 128-row block at a time, transposed through smem so that both the reads (x_sf rows) and the
    # writes (128x4 swizzle: word g*128 + (r % 32)*4 + r // 32 holds the 4 scale bytes of k-group g of row r) are
    # 16-byte coalesced.
    smem = utils.SmemAllocator()
    s_sf = smem.allocate_tensor(cutlass.Int32, cute.make_layout((128, 64), stride=(65, 1)), 16)
    fsf = cute.make_rmem_tensor((4,), cutlass.Int32)
    for b in cutlass.range(bidx, ntile * (TILE // 128), gdim, unroll=1):
        lim = t2lim[(b * 128) // TILE]
        # (a swapped tail tile reads only its first 128-row scale block; CTA-uniform condition)
        if (b * 128) % TILE < _tile_rows_read(lim, (b * 128) // TILE, swap_mode):
            for it in cutlass.range_constexpr(128 * 16 // GATHER_TPB):
                v = it * GATHER_TPB + tidx
                r = v // 16
                c = v % 16
                p = b * 128 + r
                if p < lim:
                    t = p2e[p] // TOPK
                    cute.autovec_copy(xsf[(None, c), t], fsf)
                else:
                    fsf.fill(0)
                for j in cutlass.range_constexpr(4):
                    s_sf[r, 4 * c + j] = fsf[j]
            cute.arch.sync_threads()
            for it in cutlass.range_constexpr(128 * 16 // GATHER_TPB):
                v = it * GATHER_TPB + tidx
                g = v // 32
                rr = v % 32
                for j in cutlass.range_constexpr(4):
                    fsf[j] = s_sf[rr + 32 * j, g]
                cute.autovec_copy(fsf, xpsf[(None, v), b])
            cute.arch.sync_threads()


@cute.jit
def _gather_launch(
    x_ptr: cute.Pointer,
    xsf_ptr: cute.Pointer,
    p2e_ptr: cute.Pointer,
    t2e_ptr: cute.Pointer,
    t2lim_ptr: cute.Pointer,
    nnz_ptr: cute.Pointer,
    xp_ptr: cute.Pointer,
    xpsf_ptr: cute.Pointer,
    estart_ptr: cute.Pointer,
    T: cutlass.Int32,
    max_tiles: cutlass.Int32,
    num_ctas: cutlass.Int32,
    swap_mode: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    M = max_tiles * TILE
    x = cute.make_tensor(x_ptr, cute.make_layout(((4, 128), T), stride=((1, 4), 512)))
    xsf = cute.make_tensor(xsf_ptr, cute.make_layout(((4, 16), T), stride=((1, 4), 64)))
    p2e = cute.make_tensor(p2e_ptr, cute.make_layout(M))
    t2e = cute.make_tensor(t2e_ptr, cute.make_layout(max_tiles))
    t2lim = cute.make_tensor(t2lim_ptr, cute.make_layout(max_tiles))
    nnz = cute.make_tensor(nnz_ptr, cute.make_layout(1))
    xp = cute.make_tensor(xp_ptr, cute.make_layout(((4, 128), M), stride=((1, 4), 512)))
    xpsf = cute.make_tensor(
        xpsf_ptr, cute.make_layout(((4, 2048), M // 128), stride=((1, 4), 8192))
    )
    estart = cute.make_tensor(estart_ptr, cute.make_layout(LOCAL + 16))
    _gather_kernel(x, xsf, p2e, t2e, t2lim, nnz, xp, xpsf, estart, swap_mode).launch(
        grid=(num_ctas, 1, 1),
        block=(GATHER_TPB, 1, 1),
        stream=stream,
        use_pdl=True,
        preferred_smem_carveout=100,
    )


# ----------------------------------------------------------------------------------------------------------------------
# Grouped NVFP4 GEMM (persistent, warp specialized). mode "fc1": SwiGLU + NVFP4 quant -> h/h_sf; "fc2": alpha -> BF16.
# ----------------------------------------------------------------------------------------------------------------------
class MoEGroupedGemm:
    def __init__(self, mode: str, num_a_stage: int, cfg: dict):
        """256x256 2-CTA (cluster 2x1) tiles. mode "fc1": SwiGLU + NVFP4 quant epilogue, h/h_sf stored from registers;
        "fc2": alpha -> BF16 epilogue through smem + TMA store."""
        assert mode in ("fc1", "fc2")
        mma_tiler_mn = (256, 256)
        self.mode = mode
        self.swap_tails = cfg["swap"]
        self.dyn_sched = cfg["dyn"]
        self.swap192 = cfg["s192"]
        self.swap128 = cfg["s128"]
        self.requested_num_a_stage = num_a_stage
        self.tma_store = mode == "fc2"
        self.acc_dtype = cutlass.Float32
        self.sf_vec_size = SF_VEC
        self.use_2cta_instrs = True
        self.cluster_shape_mn = (2, 1)
        self.mma_tiler = (*mma_tiler_mn, 1)
        self.cta_group = tcgen05.CtaGroup.TWO
        self.n_total = 2 * INTER if mode == "fc1" else H
        self.k_total = H if mode == "fc1" else INTER
        self.num_n_tiles = self.n_total // mma_tiler_mn[1]
        # FC1 persistent work units cover two adjacent N tiles for one M tile.
        # This preserves expert/N-major B cohorts across clusters while making
        # the second A/SFA traversal immediately follow the first on one CTA pair.
        self.n_group = cfg["ng"] if mode == "fc1" else 1
        self.num_n_groups = self.num_n_tiles // self.n_group
        self.occupancy = 1
        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5  # A / SFA producer
        self.tma_b_warp_id = 6  # B / SFB (weights) producer, deeper pipeline
        self.threads_per_warp = 32
        self.sched_warp_id = 7  # dynamic tile scheduler (leader CTA only)
        self.threads_per_cta = 32 * 8
        self.epilog_sync_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * 4)
        self.tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=32 * 5)
        self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        self.num_tmem_alloc_cols = cute.arch.get_max_tmem_alloc_cols("sm_100")
        self.epi_n = 32

    def _setup_attributes(self):
        self.mma_inst_shape_mn = (self.mma_tiler[0], self.mma_tiler[1])
        self.mma_inst_shape_mn_sfb = (
            self.mma_inst_shape_mn[0] // (2 if self.use_2cta_instrs else 1),
            cute.round_up(self.mma_inst_shape_mn[1], 128),
        )
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mn,
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.sf_dtype,
            self.sf_vec_size,
            tcgen05.CtaGroup.ONE,
            self.mma_inst_shape_mn_sfb,
        )
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4
        self.mma_tiler = (
            self.mma_inst_shape_mn[0],
            self.mma_inst_shape_mn[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )
        self.mma_tiler_sfb = (
            self.mma_inst_shape_mn_sfb[0],
            self.mma_inst_shape_mn_sfb[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma_sfb.thr_id.shape,)
        )
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        self.epi_tile = (self.cta_tile_shape_mnk[0], self.epi_n)

        # stages: no C smem (epilogue stores straight from registers)
        self.num_acc_stage = 1 if self.mma_tiler[1] == 256 else 2
        a1 = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, 1)
        b1 = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, 1)
        sfa1 = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, 1
        )
        sfb1 = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, 1
        )
        a_bytes = cute.size_in_bytes(self.a_dtype, a1) + cute.size_in_bytes(self.sf_dtype, sfa1)
        b_bytes = cute.size_in_bytes(self.b_dtype, b1) + cute.size_in_bytes(self.sf_dtype, sfb1)
        self.c_dtype = cutlass.BFloat16
        self.c_layout = utils.LayoutEnum.ROW_MAJOR
        c_bytes_stage = self.epi_tile[0] * self.epi_tile[1] * 2
        # FC2 experiment: use one store stage and spend the recovered 8 KiB on
        # an additional B/SFB stage (A5/B6/C1 instead of A5/B5/C2).
        num_c_stage = 1
        # activations (A, from L2) need few stages; the weight stream (B, from DRAM) gets the rest of smem
        reserved = 1024 * 2 + 1024 + 4096  # mbarriers etc., FC1 scale staging, alignment slack
        self.num_a_stage = self.requested_num_a_stage
        self.num_b_stage = (
            self.smem_capacity - reserved - c_bytes_stage * num_c_stage - a_bytes * self.num_a_stage
        ) // b_bytes
        if cutlass.const_expr(self.tma_store):
            num_c_stage += (
                self.smem_capacity
                - reserved
                - a_bytes * self.num_a_stage
                - b_bytes * self.num_b_stage
                - c_bytes_stage * num_c_stage
            ) // c_bytes_stage
        self.num_c_stage = num_c_stage
        self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.c_dtype, self.c_layout, self.epi_tile, self.num_c_stage
        )

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_a_stage
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_b_stage
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_a_stage
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_b_stage
        )
        self.overlapping_accum = self.num_acc_stage == 1
        sf_atom_mn = 32
        self.num_sfa_tmem_cols = (self.cta_tile_shape_mnk[0] // sf_atom_mn) * mma_inst_tile_k
        self.num_sfb_tmem_cols = (self.mma_tiler_sfb[1] // sf_atom_mn) * mma_inst_tile_k
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        self.num_accumulator_tmem_cols = (
            self.cta_tile_shape_mnk[1] * self.num_acc_stage
            if not self.overlapping_accum
            else self.cta_tile_shape_mnk[1] * 2 - self.num_sf_tmem_cols
        )
        # chunks of 2 epilogue subtiles (64 accumulator columns) are processed at once
        self.iter_acc_early_release_in_epilogue = (self.num_sf_tmem_cols + 63) // 64 - 1
        self.iter_acc_early_release_sub = (self.num_sf_tmem_cols + self.epi_n - 1) // self.epi_n - 1

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        sfb_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        osf_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        scalec_ptr: cute.Pointer,
        t2e_ptr: cute.Pointer,
        t2lim_ptr: cute.Pointer,
        nnz_ptr: cute.Pointer,
        estart_ptr: cute.Pointer,
        m_alloc: cutlass.Int32,
        out_rows: cutlass.Int32,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        self.a_dtype = a_ptr.value_type
        self.b_dtype = b_ptr.value_type
        self.sf_dtype = sfa_ptr.value_type
        self._setup_attributes()
        n = self.n_total
        k = self.k_total
        a_tensor = cute.make_tensor(
            a_ptr, cute.make_ordered_layout((cute.assume(m_alloc, 32), k, 1), order=(1, 0, 2))
        )
        b_tensor = cute.make_tensor(b_ptr, cute.make_ordered_layout((n, k, LOCAL), order=(1, 0, 2)))
        sfa_tensor = cute.make_tensor(
            sfa_ptr, blockscaled_utils.tile_atom_to_shape_SF(a_tensor.shape, SF_VEC)
        )
        sfb_tensor = cute.make_tensor(
            sfb_ptr, blockscaled_utils.tile_atom_to_shape_SF(b_tensor.shape, SF_VEC)
        )
        if cutlass.const_expr(self.mode == "fc1"):
            # h as u32 words: (rows, I / 8)
            out_t = cute.make_tensor(
                out_ptr, cute.make_layout(((4, INTER // 32), out_rows), stride=((1, 4), INTER // 8))
            )
            # h_sf as 16-byte vectors (128x4-swizzled blocks of 128 rows x 256 scale bytes)
            osf_t = cute.make_tensor(
                cute.recast_ptr(osf_ptr, dtype=cutlass.Int32),
                cute.make_layout((4, out_rows * (INTER // SF_VEC) // 16), stride=(1, 4)),
            )
        else:
            # gemm2_out as u32 words (2 bf16 each): (rows, H / 2)
            out_t = cute.make_tensor(
                out_ptr, cute.make_layout(((32, H // 64), out_rows), stride=((1, 32), H // 2))
            )
            osf_t = cute.make_tensor(osf_ptr, cute.make_layout(1))
        c_tensor = cute.make_tensor(
            cute.recast_ptr(out_ptr, dtype=self.c_dtype),
            cute.make_ordered_layout(
                (out_rows, H if self.mode == "fc2" else INTER // 4, 1), order=(1, 0, 2)
            ),
        )
        # one 32-row x 32-column box per epilogue warp (rows 32w..32w+31 of the CTA's 128-row epilogue tile)
        warp_box_layout = cute.make_composed_layout(
            self.c_smem_layout_staged.inner,
            0,
            cute.make_layout(((8, 4), (32, 1)), stride=((32, 256), (1, 0))),
        )
        tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), c_tensor, warp_box_layout, (32, 32)
        )
        alpha_t = cute.make_tensor(
            alpha_ptr, cute.make_layout(LOCAL + 1)
        )  # [gate / fc2 alpha | global_sf]
        scalec_t = cute.make_tensor(scalec_ptr, cute.make_layout(LOCAL))
        t2e_t = cute.make_tensor(t2e_ptr, cute.make_layout(m_alloc // TILE))
        t2lim_t = cute.make_tensor(t2lim_ptr, cute.make_layout(m_alloc // TILE))
        nnz_t = cute.make_tensor(nnz_ptr, cute.make_layout(1))
        estart_t = cute.make_tensor(estart_ptr, cute.make_layout(LOCAL + 1))
        ctr_t = cute.make_tensor(
            estart_ptr + (CTR_FC1 if self.mode == "fc1" else CTR_FC2), cute.make_layout(1)
        )

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mn,
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.sf_dtype,
            self.sf_vec_size,
            tcgen05.CtaGroup.ONE,
            self.mma_inst_shape_mn_sfb,
        )
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a_tensor, a_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b_tensor, b_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        sfa_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            sfa_op,
            sfa_tensor,
            sfa_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB(self.cluster_shape_mn, tiled_mma.thr_id)
        sfb_smem_layout = cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0))
        tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            sfb_tensor,
            sfb_smem_layout,
            self.mma_tiler_sfb,
            tiled_mma_sfb,
            self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        # ---- swapped tail tiles: weights as MMA A (+ SFA), tokens as MMA B with N = 64 / 128 (+ SFB, 128 rows)
        tiled_mma_s64 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            (256, 64),
        )
        tiled_mma_s128 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            (256, 128),
        )
        tiled_mma_sfb_s = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.sf_dtype,
            self.sf_vec_size,
            tcgen05.CtaGroup.ONE,
            (128, 128),
        )
        kt = self.mma_tiler[2]
        b_smem_layout_s64 = sm100_utils.make_smem_layout_b(
            tiled_mma_s64, (256, 64, kt), self.b_dtype, self.num_b_stage * 4
        )
        b_smem_layout_s128 = sm100_utils.make_smem_layout_b(
            tiled_mma_s128, (256, 128, kt), self.b_dtype, self.num_b_stage * 2
        )
        sfb_smem_layout_s = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma_s128, (256, 128, kt), self.sf_vec_size, self.num_b_stage * 2
        )
        tma_atom_wa, tma_tensor_wa = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, b_tensor, a_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        tma_atom_wsfa, tma_tensor_wsfa = cute.nvgpu.make_tiled_tma_atom_A(
            sfa_op,
            sfb_tensor,
            sfa_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tma_atom_xb64, tma_tensor_xb64 = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            a_tensor,
            cute.slice_(b_smem_layout_s64, (None, None, None, 0)),
            (256, 64, kt),
            tiled_mma_s64,
            self.cluster_layout_vmnk.shape,
        )
        tma_atom_xb128, tma_tensor_xb128 = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            a_tensor,
            cute.slice_(b_smem_layout_s128, (None, None, None, 0)),
            (256, 128, kt),
            tiled_mma_s128,
            self.cluster_layout_vmnk.shape,
        )
        tma_atom_xsfb, tma_tensor_xsfb = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            sfa_tensor,
            cute.slice_(sfb_smem_layout_s, (None, None, None, 0)),
            (128, 128, kt),
            tiled_mma_sfb_s,
            self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        # N = 192 tails: 96 token rows per CTA (12 KB inside each 16 KB B stage), token scales as a regular
        # 256-row SFB tile (the N = 192 SFB smem / TMEM layouts round up to the N = 256 ones)
        tiled_mma_s192 = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            (256, 192),
        )
        b1_s192 = sm100_utils.make_smem_layout_b(tiled_mma_s192, (256, 192, kt), self.b_dtype, 1)
        b_stage_elems = cute.cosize(self.b_smem_layout_staged.outer) // self.num_b_stage
        o1 = b1_s192.outer
        b_smem_layout_s192 = cute.make_composed_layout(
            b1_s192.inner,
            0,
            cute.make_layout(
                (*o1.shape[:-1], self.num_b_stage), stride=(*o1.stride[:-1], b_stage_elems)
            ),
        )
        tma_atom_xb192, tma_tensor_xb192 = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            a_tensor,
            cute.slice_(b_smem_layout_s192, (None, None, None, 0)),
            (256, 192, kt),
            tiled_mma_s192,
            self.cluster_layout_vmnk.shape,
        )
        tma_atom_xsfb256, tma_tensor_xsfb256 = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            sfa_tensor,
            sfb_smem_layout,
            self.mma_tiler_sfb,
            tiled_mma_sfb,
            self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )

        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        sfa_copy_size = cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
        sfb_copy_size = cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        self.num_tma_load_bytes_a = (a_copy_size + sfa_copy_size) * atom_thr_size
        self.num_tma_load_bytes_b = (b_copy_size + sfb_copy_size) * atom_thr_size

        cluster_size = self.cluster_shape_mn[0] * self.cluster_shape_mn[1]
        grid = (max_active_clusters * cluster_size, 1, 1)
        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            a_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_a_stage]
            a_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_a_stage]
            b_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_b_stage]
            b_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_b_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            sched_mbar: cute.struct.MemRange[cutlass.Int64, 2 * SCHED_STAGES]
            sched_ids: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, SCHED_STAGES], 16]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[self.c_dtype, cute.cosize(self.c_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sSFst: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 256], 128]

        self.shared_storage = SharedStorage

        self.kernel(
            tiled_mma,
            tiled_mma_sfb,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            out_t,
            osf_t,
            alpha_t,
            scalec_t,
            t2e_t,
            t2lim_t,
            nnz_t,
            estart_t,
            tma_atom_c,
            tma_tensor_c,
            self.cluster_layout_vmnk,
            self.cluster_layout_sfb_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.c_smem_layout_staged,
            tiled_mma_s64,
            tiled_mma_s128,
            tiled_mma_sfb_s,
            tma_atom_wa,
            tma_tensor_wa,
            tma_atom_wsfa,
            tma_tensor_wsfa,
            tma_atom_xb64,
            tma_tensor_xb64,
            tma_atom_xb128,
            tma_tensor_xb128,
            tma_atom_xsfb,
            tma_tensor_xsfb,
            b_smem_layout_s64,
            b_smem_layout_s128,
            sfb_smem_layout_s,
            ctr_t,
            tiled_mma_s192,
            tma_atom_xb192,
            tma_tensor_xb192,
            tma_atom_xsfb256,
            tma_tensor_xsfb256,
            b_smem_layout_s192,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(self.cluster_shape_mn[0] * self.cluster_shape_mn[1], 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=True,
        )
        return

    @cute.jit
    def work_coord(self, W, t2e_t: cute.Tensor, estart_t: cute.Tensor):
        """Persistent work id -> (m_tile, first_n_tile, expert).

        Work remains expert-major, then N-group, then M.  Thus concurrent
        clusters still share each B/SFB tile in L2, while FC1 executes the two
        adjacent N tiles of one M tile back-to-back on the same CTA pair.
        """
        ng = self.num_n_groups
        e = t2e_t[W // ng]
        st = estart_t[e]
        cnt = estart_t[e + 1] - st
        loc = W - st * ng
        n_group_idx = loc // cnt
        m_idx = st + loc - n_group_idx * cnt
        return m_idx, n_group_idx * self.n_group, e

    @cute.jit
    def swap_n_of(self, m_idx, t2lim_t: cute.Tensor):
        """MMA N of a swapped tail tile (64 / 128 valid-row bound), 0 for a regular 256-row token tile."""
        sn = cutlass.Int32(0)
        if cutlass.const_expr(self.swap_tails):
            v = t2lim_t[m_idx] - m_idx * self.mma_tiler[0]
            if cutlass.const_expr(self.swap192):
                if v <= 192:
                    sn = cutlass.Int32(192)
            if cutlass.const_expr(self.swap128):
                if v <= 128:
                    sn = cutlass.Int32(128)
            if v <= 64:
                sn = cutlass.Int32(64)
        return sn

    @cute.jit
    def work_coord_from_sort(self, W, t2e_t: cute.Tensor, nnz_t: cute.Tensor):
        """First grouped-work coordinate using only sort-owned metadata.

        FC1's weight producer can execute this before gather completes.  The
        fixed-trip lower bounds recover the expert tile interval that gather
        later writes to ``estart``; no gather-owned storage is touched.
        """
        ng = self.num_n_groups
        e = t2e_t[W // ng]
        lo = cutlass.Int32(0)
        hi = nnz_t[0]
        for _it in cutlass.range_constexpr(16):
            if lo < hi:
                mid = (lo + hi) // 2
                if t2e_t[mid] < e:
                    lo = mid + 1
                else:
                    hi = mid
        st = lo
        hi = nnz_t[0]
        for _it in cutlass.range_constexpr(16):
            if lo < hi:
                mid = (lo + hi) // 2
                if t2e_t[mid] <= e:
                    lo = mid + 1
                else:
                    hi = mid
        cnt = lo - st
        loc = W - st * ng
        n_group_idx = loc // cnt
        m_idx = st + loc - n_group_idx * cnt
        return m_idx, n_group_idx * self.n_group, e

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        out_t: cute.Tensor,
        osf_t: cute.Tensor,
        alpha_t: cute.Tensor,
        scalec_t: cute.Tensor,
        t2e_t: cute.Tensor,
        t2lim_t: cute.Tensor,
        nnz_t: cute.Tensor,
        estart_t: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: cute.ComposedLayout,
        tiled_mma_s64: cute.TiledMma,
        tiled_mma_s128: cute.TiledMma,
        tiled_mma_sfb_s: cute.TiledMma,
        tma_atom_wa: cute.CopyAtom,
        mWA_nkl: cute.Tensor,
        tma_atom_wsfa: cute.CopyAtom,
        mWSFA_nkl: cute.Tensor,
        tma_atom_xb64: cute.CopyAtom,
        mXB64: cute.Tensor,
        tma_atom_xb128: cute.CopyAtom,
        mXB128: cute.Tensor,
        tma_atom_xsfb: cute.CopyAtom,
        mXSFB: cute.Tensor,
        b_smem_layout_s64: cute.ComposedLayout,
        b_smem_layout_s128: cute.ComposedLayout,
        sfb_smem_layout_s: cute.Layout,
        ctr_t: cute.Tensor,
        tiled_mma_s192: cute.TiledMma,
        tma_atom_xb192: cute.CopyAtom,
        mXB192: cute.Tensor,
        tma_atom_xsfb256: cute.CopyAtom,
        mXSFB256: cute.Tensor,
        b_smem_layout_s192: cute.ComposedLayout,
    ):
        epi_tile = self.epi_tile
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            if cutlass.const_expr(self.swap_tails):
                cpasync.prefetch_descriptor(tma_atom_wa)
                cpasync.prefetch_descriptor(tma_atom_wsfa)
                cpasync.prefetch_descriptor(tma_atom_xb64)
                cpasync.prefetch_descriptor(tma_atom_xb128)
                cpasync.prefetch_descriptor(tma_atom_xsfb)
                if cutlass.const_expr(self.swap192):
                    cpasync.prefetch_descriptor(tma_atom_xb192)
                    cpasync.prefetch_descriptor(tma_atom_xsfb256)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2
        bidx, bidy, bidz = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )
        tidx, _, _ = cute.arch.thread_idx()

        cluster_size = self.cluster_shape_mn[0] * self.cluster_shape_mn[1]
        cluster_id = bidx // cluster_size
        num_clusters = gdimx // cluster_size
        total_work = nnz_t[0] * self.num_n_groups

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_tma_producer
        )
        a_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.a_full_mbar_ptr.data_ptr(),
            num_stages=self.num_a_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes_a,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        b_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.b_full_mbar_ptr.data_ptr(),
            num_stages=self.num_b_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes_b,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = 32 * len(self.epilog_warp_id) * (2 if use_2cta_instrs else 1)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_acc_consumer_threads
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        sched_pipeline = pipeline.PipelineClcFetchAsync.create(
            barrier_storage=storage.sched_mbar.data_ptr(),
            num_stages=SCHED_STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * 7 * 2),
            tx_count=4,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        sched_ids = storage.sched_ids.get_tensor(cute.make_layout(SCHED_STAGES))
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        sC = storage.sC.get_tensor(c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner)

        a_full_mcast_mask = None
        b_full_mcast_mask = None
        sfa_full_mcast_mask = None
        sfb_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )
            sfa_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_sfb_vmnk, block_in_cluster_coord_sfb_vmnk, mcast_mode=1
            )

        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        gSFA_mkl = cute.local_tile(
            mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gSFB_nkl = cute.local_tile(
            mSFB_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None)
        )
        k_tile_cnt = cute.size(gA_mkl, mode=[3])

        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)

        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        sfa_cta_layout = a_cta_layout
        tAsSFA, tAgSFA = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfa,
            block_in_cluster_coord_vmnk[2],
            sfa_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        sfb_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape
        )
        tBsSFB, tBgSFB = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfb,
            block_in_cluster_coord_sfb_vmnk[1],
            sfb_cta_layout,
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        # swapped tail tiles: weights (+SF) through the A ring, tokens (+SF, one 128-row block) through the B ring
        sB64 = storage.sB.get_tensor(b_smem_layout_s64.outer, swizzle=b_smem_layout_s64.inner)
        sB128 = storage.sB.get_tensor(b_smem_layout_s128.outer, swizzle=b_smem_layout_s128.inner)
        sSFBs = storage.sSFB.get_tensor(sfb_smem_layout_s)
        gWA = cute.local_tile(
            mWA_nkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        tWsA, tWgA = cpasync.tma_partition(
            tma_atom_wa,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gWA), 0, 3),
        )
        gWSFA = cute.local_tile(
            mWSFA_nkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        tWsSFA, tWgSFA = cpasync.tma_partition(
            tma_atom_wsfa,
            block_in_cluster_coord_vmnk[2],
            sfa_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(thr_mma.partition_A(gWSFA), 0, 3),
        )
        tWsSFA = cute.filter_zeros(tWsSFA)
        tWgSFA = cute.filter_zeros(tWgSFA)
        thr_mma_s64 = tiled_mma_s64.get_slice(mma_tile_coord_v)
        thr_mma_s128 = tiled_mma_s128.get_slice(mma_tile_coord_v)
        thr_mma_sfb_s = tiled_mma_sfb_s.get_slice(mma_tile_coord_v)
        gXB64 = cute.local_tile(mXB64, (64, self.mma_tiler[2]), (None, None, None))
        tXsB64, tXgB64 = cpasync.tma_partition(
            tma_atom_xb64,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB64, 0, 3),
            cute.group_modes(thr_mma_s64.partition_B(gXB64), 0, 3),
        )
        gXB128 = cute.local_tile(mXB128, (128, self.mma_tiler[2]), (None, None, None))
        tXsB128, tXgB128 = cpasync.tma_partition(
            tma_atom_xb128,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB128, 0, 3),
            cute.group_modes(thr_mma_s128.partition_B(gXB128), 0, 3),
        )
        gXSF = cute.local_tile(mXSFB, (128, self.mma_tiler[2]), (None, None, None))
        tXsSF, tXgSF = cpasync.tma_partition(
            tma_atom_xsfb,
            block_in_cluster_coord_sfb_vmnk[1],
            sfb_cta_layout,
            cute.group_modes(sSFBs, 0, 3),
            cute.group_modes(thr_mma_sfb_s.partition_B(gXSF), 0, 3),
        )
        tXsSF = cute.filter_zeros(tXsSF)
        tXgSF = cute.filter_zeros(tXgSF)
        sB192 = storage.sB.get_tensor(b_smem_layout_s192.outer, swizzle=b_smem_layout_s192.inner)
        thr_mma_s192 = tiled_mma_s192.get_slice(mma_tile_coord_v)
        gXSF256 = cute.local_tile(
            mXSFB256, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None)
        )
        tXsSF256, tXgSF256 = cpasync.tma_partition(
            tma_atom_xsfb256,
            block_in_cluster_coord_sfb_vmnk[1],
            sfb_cta_layout,
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(thr_mma_sfb.partition_B(gXSF256), 0, 3),
        )
        tXsSF256 = cute.filter_zeros(tXsSF256)
        tXgSF256 = cute.filter_zeros(tXgSF256)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        if cutlass.const_expr(self.overlapping_accum):
            num_acc_stage_overlapped = 2
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, num_acc_stage_overlapped)
            )
            tCtAcc_fake = cute.make_tensor(
                tCtAcc_fake.iterator,
                cute.make_layout(
                    tCtAcc_fake.shape,
                    stride=(
                        tCtAcc_fake.stride[0],
                        tCtAcc_fake.stride[1],
                        tCtAcc_fake.stride[2],
                        (256 - self.num_sf_tmem_cols) * tCtAcc_fake.stride[0][1],
                    ),
                ),
            )
        else:
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        # FC1's B/SFB warp may fill its first ring from immutable weights while
        # gather runs.  FC2 keeps the conservative full-grid dependency.
        if cutlass.const_expr(self.mode == "fc2"):
            cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        # TMEM allocation handshake at one code location for all participants (epilogue warps + MMA warp)
        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
        if warp_idx <= self.mma_warp_id:
            tmem.wait_for_alloc()
        tmem._num_allocated_columns = (
            self.num_tmem_alloc_cols
        )  # (allocation bookkeeping for tmem.free)

        # ------------------------------------------------------------------ scheduler warp (leader CTA)
        if cutlass.const_expr(self.dyn_sched):
            if warp_idx == self.sched_warp_id:
                if cta_rank_in_cluster == 0:
                    if cutlass.const_expr(self.mode == "fc1"):
                        cute.arch.griddepcontrol_wait()  # the counter is reset by gather
                    lane = tidx % 32
                    sched_pstate = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, SCHED_STAGES
                    )
                    cont = cluster_id < total_work
                    while cont:
                        sched_pipeline.producer_acquire(sched_pstate)
                        wid = cutlass.Int32(0)
                        if lane == 0:
                            wid = num_clusters + cute.arch.atomic_add(
                                ctr_t.iterator, cutlass.Int32(1)
                            )
                        wid = cute.arch.shuffle_sync(wid, 0)
                        if lane < 2:
                            cute.arch.store_async_dsmem(
                                sched_ids.iterator + sched_pstate.index,
                                wid,
                                sched_pipeline.producer_get_barrier(sched_pstate),
                                lane,
                            )
                        sched_pstate.advance()
                        cont = wid < total_work
                    sched_pipeline.producer_tail(sched_pstate)

        # ------------------------------------------------------------------ TMA load warps
        if warp_idx == self.tma_warp_id:
            if cutlass.const_expr(self.mode == "fc1"):
                cute.arch.griddepcontrol_wait()
            a_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_a_stage
            )
            sched_cstate = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, SCHED_STAGES
            )
            work_id = cluster_id
            while work_id < total_work:
                m_idx, n_base, e_idx = self.work_coord(work_id, t2e_t, estart_t)
                swap_n = self.swap_n_of(m_idx, t2lim_t)
                tAgA_slice = tAgA[(None, m_idx, None, 0)]
                tAgSFA_slice = tAgSFA[(None, m_idx, None, 0)]
                for n_sub in cutlass.range_constexpr(self.n_group):
                    # The second traversal reads the identical A/SFA panels
                    # immediately, so it can reuse the first traversal in L2.
                    a_producer_state.reset_count()
                    if swap_n == 0:
                        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                            a_pipeline.producer_acquire(a_producer_state)
                            cute.copy(
                                tma_atom_a,
                                tAgA_slice[(None, a_producer_state.count)],
                                tAsA[(None, a_producer_state.index)],
                                tma_bar_ptr=a_pipeline.producer_get_barrier(a_producer_state),
                                mcast_mask=a_full_mcast_mask,
                            )
                            cute.copy(
                                tma_atom_sfa,
                                tAgSFA_slice[(None, a_producer_state.count)],
                                tAsSFA[(None, a_producer_state.index)],
                                tma_bar_ptr=a_pipeline.producer_get_barrier(a_producer_state),
                                mcast_mask=sfa_full_mcast_mask,
                            )
                            a_producer_state.advance()
                    else:
                        # swapped tail tile: this CTA's 128 weight rows (+ their scale block) are the MMA A operand
                        tWgA_slice = tWgA[(None, n_base + n_sub, None, e_idx)]
                        tWgSFA_slice = tWgSFA[(None, n_base + n_sub, None, e_idx)]
                        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                            a_pipeline.producer_acquire(a_producer_state)
                            cute.copy(
                                tma_atom_wa,
                                tWgA_slice[(None, a_producer_state.count)],
                                tWsA[(None, a_producer_state.index)],
                                tma_bar_ptr=a_pipeline.producer_get_barrier(a_producer_state),
                                mcast_mask=a_full_mcast_mask,
                            )
                            cute.copy(
                                tma_atom_wsfa,
                                tWgSFA_slice[(None, a_producer_state.count)],
                                tWsSFA[(None, a_producer_state.index)],
                                tma_bar_ptr=a_pipeline.producer_get_barrier(a_producer_state),
                                mcast_mask=sfa_full_mcast_mask,
                            )
                            a_producer_state.advance()
                if cutlass.const_expr(self.dyn_sched):
                    sched_pipeline.consumer_wait(sched_cstate)
                    work_id = sched_ids[sched_cstate.index]
                    cute.arch.fence_proxy("async.shared", space="cta")
                    sched_pipeline.consumer_release(sched_cstate)
                    sched_cstate.advance()
                else:
                    work_id += num_clusters
            a_pipeline.producer_tail(a_producer_state)

        if warp_idx == self.tma_b_warp_id:
            b_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_b_stage
            )
            waited = cutlass.Int32(0)
            sched_cstate = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, SCHED_STAGES
            )
            work_id = cluster_id
            while work_id < total_work:
                m_idx = cutlass.Int32(0)
                n_base = cutlass.Int32(0)
                e_idx = cutlass.Int32(0)
                if cutlass.const_expr(self.mode == "fc1"):
                    if work_id == cluster_id:
                        m_idx, n_base, e_idx = self.work_coord_from_sort(work_id, t2e_t, nnz_t)
                    else:
                        # Cross the gather dependency exactly once, immediately
                        # before this warp's first read of gather-owned data.
                        if waited == 0:
                            cute.arch.griddepcontrol_wait()
                            waited = cutlass.Int32(1)
                        m_idx, n_base, e_idx = self.work_coord(work_id, t2e_t, estart_t)
                else:
                    m_idx, n_base, e_idx = self.work_coord(work_id, t2e_t, estart_t)
                swap_n = self.swap_n_of(m_idx, t2lim_t)
                if cutlass.const_expr(self.mode == "fc1"):
                    if swap_n != 0:
                        # a swapped tail tile streams gathered token rows through this ring
                        if waited == 0:
                            cute.arch.griddepcontrol_wait()
                            waited = cutlass.Int32(1)
                for n_sub in cutlass.range_constexpr(self.n_group):
                    n_idx = n_base + n_sub
                    b_producer_state.reset_count()
                    if swap_n == 0:
                        tBgB_slice = tBgB[(None, n_idx, None, e_idx)]
                        tBgSFB_slice = tBgSFB[(None, n_idx, None, e_idx)]
                        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                            b_pipeline.producer_acquire(b_producer_state)
                            cute.copy(
                                tma_atom_b,
                                tBgB_slice[(None, b_producer_state.count)],
                                tBsB[(None, b_producer_state.index)],
                                tma_bar_ptr=b_pipeline.producer_get_barrier(b_producer_state),
                                mcast_mask=b_full_mcast_mask,
                            )
                            cute.copy(
                                tma_atom_sfb,
                                tBgSFB_slice[(None, b_producer_state.count)],
                                tBsSFB[(None, b_producer_state.index)],
                                tma_bar_ptr=b_pipeline.producer_get_barrier(b_producer_state),
                                mcast_mask=sfb_full_mcast_mask,
                            )
                            b_producer_state.advance()
                    else:
                        # swapped tail tile: token rows of the tail (N/2 per CTA) + their 128-row scale block
                        tXgSF_slice = tXgSF[(None, (m_idx * self.mma_tiler[0]) // 128, None, 0)]
                        if swap_n == 192:
                            # 192-row token tile starting at the tail's first row (not 192-aligned)
                            gXB192 = cute.local_tile(
                                cute.domain_offset((m_idx * self.mma_tiler[0], 0, 0), mXB192),
                                (192, self.mma_tiler[2]),
                                (None, None, None),
                            )
                            tXsB192, tXgB192 = cpasync.tma_partition(
                                tma_atom_xb192,
                                block_in_cluster_coord_vmnk[1],
                                b_cta_layout,
                                cute.group_modes(sB192, 0, 3),
                                cute.group_modes(thr_mma_s192.partition_B(gXB192), 0, 3),
                            )
                            tXgB_slice = tXgB192[(None, 0, None, 0)]
                            tXgSF256_slice = tXgSF256[(None, m_idx, None, 0)]
                            for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                                b_pipeline.producer_acquire(
                                    b_producer_state, expected_tx=192 * 128 + 8192
                                )
                                cute.copy(
                                    tma_atom_xb192,
                                    tXgB_slice[(None, b_producer_state.count)],
                                    tXsB192[(None, b_producer_state.index)],
                                    tma_bar_ptr=b_pipeline.producer_get_barrier(b_producer_state),
                                    mcast_mask=b_full_mcast_mask,
                                )
                                cute.copy(
                                    tma_atom_xsfb256,
                                    tXgSF256_slice[(None, b_producer_state.count)],
                                    tXsSF256[(None, b_producer_state.index)],
                                    tma_bar_ptr=b_pipeline.producer_get_barrier(b_producer_state),
                                    mcast_mask=sfb_full_mcast_mask,
                                )
                                b_producer_state.advance()
                        elif swap_n == 64:
                            tXgB_slice = tXgB64[(None, (m_idx * self.mma_tiler[0]) // 64, None, 0)]
                            for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                                b_pipeline.producer_acquire(
                                    b_producer_state, expected_tx=64 * 128 + 4096
                                )
                                cute.copy(
                                    tma_atom_xb64,
                                    tXgB_slice[(None, b_producer_state.count)],
                                    tXsB64[(None, b_producer_state.index * 4)],
                                    tma_bar_ptr=b_pipeline.producer_get_barrier(b_producer_state),
                                    mcast_mask=b_full_mcast_mask,
                                )
                                cute.copy(
                                    tma_atom_xsfb,
                                    tXgSF_slice[(None, b_producer_state.count)],
                                    tXsSF[(None, b_producer_state.index * 2)],
                                    tma_bar_ptr=b_pipeline.producer_get_barrier(b_producer_state),
                                    mcast_mask=sfb_full_mcast_mask,
                                )
                                b_producer_state.advance()
                        else:
                            tXgB_slice = tXgB128[
                                (None, (m_idx * self.mma_tiler[0]) // 128, None, 0)
                            ]
                            for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                                b_pipeline.producer_acquire(
                                    b_producer_state, expected_tx=128 * 128 + 4096
                                )
                                cute.copy(
                                    tma_atom_xb128,
                                    tXgB_slice[(None, b_producer_state.count)],
                                    tXsB128[(None, b_producer_state.index * 2)],
                                    tma_bar_ptr=b_pipeline.producer_get_barrier(b_producer_state),
                                    mcast_mask=b_full_mcast_mask,
                                )
                                cute.copy(
                                    tma_atom_xsfb,
                                    tXgSF_slice[(None, b_producer_state.count)],
                                    tXsSF[(None, b_producer_state.index * 2)],
                                    tma_bar_ptr=b_pipeline.producer_get_barrier(b_producer_state),
                                    mcast_mask=sfb_full_mcast_mask,
                                )
                                b_producer_state.advance()
                if cutlass.const_expr(self.dyn_sched):
                    sched_pipeline.consumer_wait(sched_cstate)
                    work_id = sched_ids[sched_cstate.index]
                    cute.arch.fence_proxy("async.shared", space="cta")
                    sched_pipeline.consumer_release(sched_cstate)
                    sched_cstate.advance()
                else:
                    work_id += num_clusters
            b_pipeline.producer_tail(b_producer_state)

        # ------------------------------------------------------------------ MMA warp
        if warp_idx == self.mma_warp_id:
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
            sfa_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols, dtype=self.sf_dtype
            )
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            tiled_copy_s2t_sfa, tCsSFA_compact_s2t, tCtSFA_compact_s2t = (
                self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            )
            tiled_copy_s2t_sfb, tCsSFB_compact_s2t, tCtSFB_compact_s2t = (
                self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)
            )
            # swapped tail tiles: tokens (B) with N = 64 / 128, token scales as one 128-row SFB block
            tCrB64 = tiled_mma_s64.make_fragment_B(sB64)
            tCrB128 = tiled_mma_s128.make_fragment_B(sB128)
            tCrA64 = tiled_mma_s64.make_fragment_A(sA)
            tCrA128 = tiled_mma_s128.make_fragment_A(sA)
            tCtSFBs = cute.make_tensor(
                sfb_tmem_ptr,
                blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma_s128,
                    (256, 128, self.mma_tiler[2]),
                    self.sf_vec_size,
                    cute.slice_(sfb_smem_layout_s, (None, None, None, 0)),
                ),
            )
            tiled_copy_s2t_sfbs, tCsSFBs_compact_s2t, tCtSFBs_compact_s2t = (
                self.mainloop_s2t_copy_and_partition(sSFBs, tCtSFBs)
            )
            acc_s64_layout = tiled_mma_s64.make_fragment_C(
                tiled_mma_s64.partition_shape_C((256, 64))
            ).layout
            acc_s128_layout = tiled_mma_s128.make_fragment_C(
                tiled_mma_s128.partition_shape_C((256, 128))
            ).layout
            tCrB192 = tiled_mma_s192.make_fragment_B(sB192)
            tCrA192 = tiled_mma_s192.make_fragment_A(sA)
            acc_s192_layout = tiled_mma_s192.make_fragment_C(
                tiled_mma_s192.partition_shape_C((256, 192))
            ).layout
            a_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_a_stage
            )
            b_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_b_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            if cutlass.const_expr(self.mode == "fc1" and self.swap_tails):
                # the tile schedule reads gather-owned estart (the A ring is gather-gated anyway)
                cute.arch.griddepcontrol_wait()
            sched_cstate = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, SCHED_STAGES
            )
            work_id = cluster_id
            while work_id < total_work:
                swap_n = cutlass.Int32(0)
                if cutlass.const_expr(self.swap_tails):
                    m_idx_w, _nb, _e = self.work_coord(work_id, t2e_t, estart_t)
                    swap_n = self.swap_n_of(m_idx_w, t2lim_t)
                for n_sub in cutlass.range_constexpr(self.n_group):
                    if cutlass.const_expr(self.overlapping_accum):
                        acc_stage_index = acc_producer_state.phase ^ 1
                    else:
                        acc_stage_index = acc_producer_state.index
                    tCtAcc = tCtAcc_base[(None, None, None, acc_stage_index)]
                    # swapped tail tile: acc[weight row, token] over ascending K (64-deep MMA steps)
                    tAcc64 = cute.make_tensor(tCtAcc.iterator, acc_s64_layout)
                    tAcc128 = cute.make_tensor(tCtAcc.iterator, acc_s128_layout)
                    tAcc192 = cute.make_tensor(tCtAcc.iterator, acc_s192_layout)
                    tiled_mma_s64.set(tcgen05.Field.ACCUMULATE, False)
                    tiled_mma_s128.set(tcgen05.Field.ACCUMULATE, False)
                    tiled_mma_s192.set(tcgen05.Field.ACCUMULATE, False)
                    for k_tile in cutlass.range(k_tile_cnt if swap_n != 0 else 0, unroll=1):
                        if is_leader_cta:
                            a_pipeline.consumer_wait(a_consumer_state)
                            b_pipeline.consumer_wait(b_consumer_state)
                            cute.copy(
                                tiled_copy_s2t_sfa,
                                tCsSFA_compact_s2t[
                                    (None, None, None, None, a_consumer_state.index)
                                ],
                                tCtSFA_compact_s2t,
                            )
                            if swap_n == 192:
                                cute.copy(
                                    tiled_copy_s2t_sfb,
                                    tCsSFB_compact_s2t[
                                        (None, None, None, None, b_consumer_state.index)
                                    ],
                                    tCtSFB_compact_s2t,
                                )
                            else:
                                cute.copy(
                                    tiled_copy_s2t_sfbs,
                                    tCsSFBs_compact_s2t[
                                        (None, None, None, None, b_consumer_state.index * 2)
                                    ],
                                    tCtSFBs_compact_s2t,
                                )
                            if k_tile == 0:
                                acc_pipeline.producer_acquire(acc_producer_state)
                            if swap_n == 192:
                                tiled_mma_s192.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                                cute.gemm(
                                    tiled_mma_s192,
                                    tAcc192,
                                    [tCrA192[(None, None, None, a_consumer_state.index)], tCtSFA],
                                    [tCrB192[(None, None, None, b_consumer_state.index)], tCtSFB],
                                    tAcc192,
                                )
                            elif swap_n == 64:
                                tiled_mma_s64.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                                cute.gemm(
                                    tiled_mma_s64,
                                    tAcc64,
                                    [tCrA64[(None, None, None, a_consumer_state.index)], tCtSFA],
                                    [
                                        tCrB64[(None, None, None, b_consumer_state.index * 4)],
                                        tCtSFBs,
                                    ],
                                    tAcc64,
                                )
                            else:
                                tiled_mma_s128.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                                cute.gemm(
                                    tiled_mma_s128,
                                    tAcc128,
                                    [tCrA128[(None, None, None, a_consumer_state.index)], tCtSFA],
                                    [
                                        tCrB128[(None, None, None, b_consumer_state.index * 2)],
                                        tCtSFBs,
                                    ],
                                    tAcc128,
                                )
                            a_pipeline.consumer_release(a_consumer_state)
                            b_pipeline.consumer_release(b_consumer_state)
                        a_consumer_state.advance()
                        b_consumer_state.advance()
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for k_tile in cutlass.range(k_tile_cnt if swap_n == 0 else 0, unroll=1):
                        if is_leader_cta:
                            a_pipeline.consumer_wait(a_consumer_state)
                            b_pipeline.consumer_wait(b_consumer_state)
                            cute.copy(
                                tiled_copy_s2t_sfa,
                                tCsSFA_compact_s2t[
                                    (None, None, None, None, a_consumer_state.index)
                                ],
                                tCtSFA_compact_s2t,
                            )
                            cute.copy(
                                tiled_copy_s2t_sfb,
                                tCsSFB_compact_s2t[
                                    (None, None, None, None, b_consumer_state.index)
                                ],
                                tCtSFB_compact_s2t,
                            )
                            if k_tile == 0:
                                # Preserve the verified pre-wait ordering for
                                # each N tile in the paired FC1 work unit.
                                acc_pipeline.producer_acquire(acc_producer_state)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                [tCrA[(None, None, None, a_consumer_state.index)], tCtSFA],
                                [tCrB[(None, None, None, b_consumer_state.index)], tCtSFB],
                                tCtAcc,
                            )
                            a_pipeline.consumer_release(a_consumer_state)
                            b_pipeline.consumer_release(b_consumer_state)
                        a_consumer_state.advance()
                        b_consumer_state.advance()
                    if is_leader_cta:
                        acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
                if cutlass.const_expr(self.dyn_sched):
                    sched_pipeline.consumer_wait(sched_cstate)
                    work_id = sched_ids[sched_cstate.index]
                    cute.arch.fence_proxy("async.shared", space="cta")
                    sched_pipeline.consumer_release(sched_cstate)
                    sched_cstate.advance()
                else:
                    work_id += num_clusters
            acc_pipeline.producer_tail(acc_producer_state)

        # ------------------------------------------------------------------ epilogue warps
        if warp_idx < self.mma_warp_id:
            if cutlass.const_expr(self.mode == "fc1"):
                cute.arch.griddepcontrol_wait()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            copy_atom_t2r = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype
            )
            tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_tile)
            tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
            # (T2R, T2R_M, T2R_N, EPI_M, EPI_N, STAGE)
            tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)
            cEpi = cute.make_identity_tensor((self.cta_tile_shape_mnk[0], self.epi_n))
            tTR_cEpi = thr_copy_t2r.partition_D(cEpi)
            tTR_rA = cute.make_rmem_tensor(tTR_cEpi.shape, self.acc_dtype)
            tTR_rB = cute.make_rmem_tensor(tTR_cEpi.shape, self.acc_dtype)
            tTR_rS = cute.make_rmem_tensor(tTR_cEpi.shape, self.acc_dtype)

            if cutlass.const_expr(self.tma_store):
                tTR_rC = cute.make_rmem_tensor(tTR_cEpi.shape, self.c_dtype)
                copy_atom_r2s = sm100_utils.get_smem_store_op(
                    self.c_layout, self.c_dtype, self.acc_dtype, tiled_copy_t2r
                )
                tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
                thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                tRS_sC = thr_copy_r2s.partition_D(sC)
                tRS_rC = tiled_copy_r2s.retile(tTR_rC)
                # smem epilogue tile viewed as per-warp 32-row boxes: ((8,4),(32,1), warp, stage)
                sC_w = storage.sC.get_tensor(
                    cute.make_layout(
                        ((8, 4), (32, 1), 4, self.num_c_stage),
                        stride=((32, 256), (1, 0), 1024, 4096),
                    ),
                    swizzle=c_smem_layout_staged.inner,
                )
                gC_box = cute.local_tile(
                    mC_mnl, (32, 32), (None, None, None)
                )  # (32, 32, RB, CB, 1)
                bSG_sC, bSG_gC_box = cpasync.tma_partition(
                    tma_atom_c,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sC_w, 0, 2),
                    cute.group_modes(gC_box, 0, 2),
                )
                c_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=self.num_c_stage,
                    producer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread, 32 * len(self.epilog_warp_id)
                    ),
                )
                # gemm2_out as BF16 (rows, H) for the swapped tail tiles' direct column stores
                out16 = cute.make_tensor(
                    cute.recast_ptr(out_t.iterator, dtype=self.c_dtype),
                    cute.make_layout((cute.size(out_t, mode=[1]), H), stride=(H, 1)),
                )
            if cutlass.const_expr(not self.tma_store):
                # FC1 staging: h block reuses the (otherwise unused) 8 KB C buffer; 1 KB scale block
                sH = cute.make_tensor(
                    cute.recast_ptr(storage.sC.data_ptr(), dtype=cutlass.Int32),
                    cute.make_layout(((4, 4), 128), stride=((1, 4), 16)),
                )
                sSF16 = cute.make_tensor(
                    cute.recast_ptr(storage.sSFst.data_ptr(), dtype=cutlass.Uint16),
                    cute.make_layout(512),
                )
                sSFv = storage.sSFst.get_tensor(cute.make_layout((4, 64), stride=(1, 4)))
                fh = cute.make_rmem_tensor((4,), cutlass.Int32)
                # swapped tail tiles: per-token staging (32 h bytes + 4 scale bytes per token row)
                sSF8 = cute.make_tensor(
                    cute.recast_ptr(storage.sSFst.data_ptr(), dtype=cutlass.Uint8),
                    cute.make_layout(1024),
                )
                sSF32 = storage.sSFst.get_tensor(cute.make_layout(256))
                # swapped FC1 tiles: per-warp 32 token x 16 column fp32 transpose tile (16-byte chunks XOR-swizzled)
                sY4 = cute.make_tensor(
                    cute.recast_ptr(storage.sC.data_ptr(), dtype=cutlass.Float32),
                    cute.make_layout((4, 512), stride=(1, 4)),
                )
                # h rows as 8-byte vectors: ((2, I / 16), rows)
                out8 = cute.make_tensor(
                    out_t.iterator,
                    cute.make_layout(
                        ((2, INTER // 16), cute.size(out_t, mode=[1])), stride=((1, 2), INTER // 8)
                    ),
                )
                osf_w = cute.make_tensor(osf_t.iterator, cute.make_layout(cute.size(osf_t)))
            num_prev_subtiles = cutlass.Int32(0)
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            num_subtiles = self.cta_tile_shape_mnk[1] // self.epi_n
            num_chunks = num_subtiles // 2
            row_in_cta = tidx % 128

            sched_cstate = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, SCHED_STAGES
            )
            work_id = cluster_id
            while work_id < total_work:
                m_idx, n_base, e_idx = self.work_coord(work_id, t2e_t, estart_t)
                row = (
                    m_idx * self.mma_tiler[0]
                    + mma_tile_coord_v * self.cta_tile_shape_mnk[0]
                    + row_in_cta
                )
                row_lim = t2lim_t[(m_idx * self.mma_tiler[0]) // TILE]
                swap_n = self.swap_n_of(m_idx, t2lim_t)
                alpha_v = alpha_t[e_idx]
                scalec_v = cutlass.Float32(0.0)  # fc1: the up alpha (exact split)
                norm_v = cutlass.Float32(0.0)  # fc1: global_sf
                if cutlass.const_expr(self.mode == "fc1"):
                    scalec_v = scalec_t[e_idx]
                    norm_v = alpha_t[LOCAL]

                for n_sub in cutlass.range_constexpr(self.n_group):
                    n_idx = n_base + n_sub
                    reverse_subtile = cutlass.Boolean(False)
                    if cutlass.const_expr(self.overlapping_accum):
                        acc_stage_index = acc_consumer_state.phase
                        reverse_subtile = acc_stage_index == 0
                    else:
                        acc_stage_index = acc_consumer_state.index
                    tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_stage_index)]
                    acc_pipeline.consumer_wait(acc_consumer_state)
                    tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                    if swap_n != 0:
                        # swapped tail tile: lanes = this CTA's 128 weight rows, columns = swap_n tail tokens
                        tok0 = m_idx * self.mma_tiler[0]
                        wrow0 = (
                            n_idx * self.mma_tiler[1]
                            + mma_tile_coord_v * self.cta_tile_shape_mnk[0]
                        )
                        for chunk in cutlass.range(swap_n // 64, unroll=1):
                            s0 = chunk * 2
                            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, s0)], tTR_rA)
                            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, s0 + 1)], tTR_rB)
                            if cutlass.const_expr(self.overlapping_accum):
                                if chunk == 0:
                                    cute.arch.fence_view_async_tmem_load()
                                    acc_pipeline.consumer_release(acc_consumer_state)
                                    acc_consumer_state.advance()
                            for half in cutlass.range_constexpr(2):
                                src = tTR_rA if half == 0 else tTR_rB
                                sub = s0 + half
                                if cutlass.const_expr(self.tma_store):
                                    tokrow = tok0 + sub * 32
                                    if tokrow < row_lim:
                                        self.epi_fc2_swap(
                                            src,
                                            alpha_v,
                                            out16,
                                            tokrow,
                                            row_lim,
                                            wrow0 + 32 * warp_idx,
                                            tidx % 32,
                                        )
                                else:
                                    self.epi_fc1_swap(
                                        src,
                                        alpha_v,
                                        scalec_v,
                                        norm_v,
                                        sY4,
                                        sSF8,
                                        out8,
                                        warp_idx,
                                        tidx % 32,
                                        sub,
                                        tok0,
                                        n_idx * 8 + mma_tile_coord_v * 4,
                                    )
                        if cutlass.const_expr(not self.tma_store):
                            # scale write-out: one 4-byte word (this CTA's 4 blocks) per token row of the tile's 128-row
                            # scale block(s), zero past swap_n (h bytes were stored directly by the epilogue)
                            self.epilog_sync_barrier.arrive_and_wait()
                            for blk in cutlass.range((swap_n + 127) // 128, unroll=1):
                                trow = blk * 128 + row_in_cta
                                wsf = cutlass.Int32(0)
                                if trow < swap_n:
                                    wsf = sSF32[trow]
                                osf_w[
                                    (tok0 // 128 + blk) * 8192
                                    + (n_idx * 2 + mma_tile_coord_v) * 128
                                    + (row_in_cta % 32) * 4
                                    + (row_in_cta // 32) % 4
                                ] = wsf
                            self.epilog_sync_barrier.arrive_and_wait()
                    else:
                        if cutlass.const_expr(self.tma_store):
                            # FC2: per 32-column subtile: n-shuffle + alpha -> bf16 -> smem -> one TMA store per warp
                            # (its 32 rows; padding rows inside hold deterministic zeros from zero A rows)
                            warp_row0 = row - row_in_cta % 32
                            # subtiles in pairs: load both, release the accumulator (overlap region) right away, then
                            # convert + store; keeps the next tile's MMA from waiting on this tile's stores
                            for chunk in cutlass.range(num_subtiles // 2, unroll=1):
                                real_chunk = chunk
                                if cutlass.const_expr(self.overlapping_accum):
                                    if reverse_subtile:
                                        real_chunk = num_subtiles // 2 - 1 - chunk
                                s0 = real_chunk * 2
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, s0)], tTR_rA)
                                cute.copy(
                                    tiled_copy_t2r, tTR_tAcc[(None, None, None, s0 + 1)], tTR_rB
                                )
                                if cutlass.const_expr(self.overlapping_accum):
                                    if chunk == self.iter_acc_early_release_in_epilogue:
                                        cute.arch.fence_view_async_tmem_load()
                                        acc_pipeline.consumer_release(acc_consumer_state)
                                        acc_consumer_state.advance()
                                for half in cutlass.range_constexpr(2):
                                    c_buffer = num_prev_subtiles % self.num_c_stage
                                    num_prev_subtiles = num_prev_subtiles + 1
                                    if warp_row0 < row_lim:
                                        src = tTR_rA if half == 0 else tTR_rB
                                        for q in cutlass.range_constexpr(self.epi_n):
                                            g32 = (q // 32) * 32
                                            qq = q % 32
                                            tTR_rS[q] = src[g32 + 8 * (qq % 4) + qq // 4]
                                        acc_vec = tiled_copy_r2s.retile(tTR_rS).load()
                                        tRS_rC.store((alpha_v * acc_vec).to(self.c_dtype))
                                        cute.copy(
                                            tiled_copy_r2s,
                                            tRS_rC,
                                            tRS_sC[(None, None, None, c_buffer)],
                                        )
                                        cute.arch.fence_proxy("async.shared", space="cta")
                                        cute.arch.sync_warp()
                                        cute.copy(
                                            tma_atom_c,
                                            bSG_sC[(None, warp_idx, c_buffer)],
                                            bSG_gC_box[
                                                (None, warp_row0 // 32, n_idx * 8 + s0 + half, 0)
                                            ],
                                        )
                                    c_pipeline.producer_commit()
                                    c_pipeline.producer_acquire()
                                    cute.arch.sync_warp()
                        else:
                            for chunk in cutlass.range(num_chunks, unroll=1):
                                real_chunk = chunk
                                if cutlass.const_expr(self.overlapping_accum):
                                    if reverse_subtile:
                                        real_chunk = num_chunks - 1 - chunk
                                s0 = real_chunk * 2
                                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, s0)], tTR_rA)
                                cute.copy(
                                    tiled_copy_t2r, tTR_tAcc[(None, None, None, s0 + 1)], tTR_rB
                                )
                                if cutlass.const_expr(self.overlapping_accum):
                                    if chunk == self.iter_acc_early_release_in_epilogue:
                                        cute.arch.fence_view_async_tmem_load()
                                        acc_pipeline.consumer_release(acc_consumer_state)
                                        acc_consumer_state.advance()
                                if row < row_lim:
                                    self.epi_fc1(
                                        tTR_rA,
                                        tTR_rB,
                                        alpha_v,
                                        scalec_v,
                                        norm_v,
                                        sH,
                                        sSF16,
                                        row_in_cta,
                                        s0,
                                    )
                                else:
                                    # Padding rows have an exact-zero accumulator.  The served epilogue therefore emits
                                    # zero FP4 codes and zero E4M3 scales; materialize those bytes without exp2/rcp/cvt.
                                    fh.fill(0)
                                    cute.autovec_copy(fh, sH[(None, s0 // 2), row_in_cta])
                                    off = (
                                        (s0 // 4) * 512
                                        + (row_in_cta % 32) * 16
                                        + ((row_in_cta // 32) % 4) * 4
                                        + s0 % 4
                                    )
                                    sSF16[off // 2] = cutlass.Uint16(0)
                            # coalesced write-out of the tile's h block (128 rows x 64 B) and its 1 KB scale block
                            self.epilog_sync_barrier.arrive_and_wait()
                            row0 = row - row_in_cta
                            for k in cutlass.range_constexpr(4):
                                i = k * 128 + row_in_cta
                                cute.autovec_copy(sH[(None, i % 4), i // 4], fh)
                                cute.autovec_copy(
                                    fh, out_t[(None, n_idx * 4 + i % 4), row0 + i // 4]
                                )
                            if row_in_cta < 64:
                                cute.autovec_copy(sSFv[(None, row_in_cta)], fh)
                                cute.autovec_copy(
                                    fh,
                                    osf_t[(None, (row0 // 128) * 2048 + n_idx * 64 + row_in_cta)],
                                )
                            self.epilog_sync_barrier.arrive_and_wait()

                    if cutlass.const_expr(not self.overlapping_accum):
                        cute.arch.fence_view_async_tmem_load()
                        acc_pipeline.consumer_release(acc_consumer_state)
                        acc_consumer_state.advance()
                if cutlass.const_expr(self.dyn_sched):
                    sched_pipeline.consumer_wait(sched_cstate)
                    work_id = sched_ids[sched_cstate.index]
                    cute.arch.fence_proxy("async.shared", space="cta")
                    sched_pipeline.consumer_release(sched_cstate)
                    sched_cstate.advance()
                else:
                    work_id += num_clusters

            tmem.relinquish_alloc_permit()
            self.epilog_sync_barrier.arrive_and_wait()
            tmem.free(acc_tmem_ptr)
            if cutlass.const_expr(self.tma_store):
                c_pipeline.producer_tail()

    @cute.jit
    def epi_fc2_swap(self, src: cute.Tensor, alpha_v, out16, tokrow0, row_lim, col0, lane):
        """32 tokens of one weight row (= stored output column) -> alpha -> BF16, stored straight to gemm2_out at the
        column the n-shuffle assigns to this stored row; one warp store instruction covers 64 contiguous bytes of one
        token row. Rows past the expert's valid rows are not written."""
        tV = cute.make_rmem_tensor((32,), cutlass.Float32)
        for j in cutlass.range_constexpr(0, 32, 2):
            tV[j], tV[j + 1] = cute.arch.mul_packed_f32x2((src[j], src[j + 1]), (alpha_v, alpha_v))
        tVB = cute.make_rmem_tensor((32,), self.c_dtype)
        tVB.store(tV.load().to(self.c_dtype))
        col = col0 + 4 * (lane % 8) + lane // 8
        for j in cutlass.range_constexpr(32):
            if tokrow0 + j < row_lim:
                out16[tokrow0 + j, col] = tVB[j]

    @cute.jit
    def epi_fc1_swap(
        self,
        src: cute.Tensor,
        alpha_v,
        scalec_v,
        norm_v,
        sY4,
        sSF8,
        out8,
        warp,
        lane,
        sub,
        tok0,
        hvec0,
    ):
        """32 tokens of one stored FC1 row. Lane l holds row 32w + l of a 32-row gated block: lanes with l % 16 < 8 are
        up rows, l + 8 the matching gate rows, column 2 kk + o (kk = l % 8, o = l // 16) of the warp's 16-column NVFP4
        block. Up lanes finish even tokens and gate lanes odd tokens (one xor-8 exchange per token pair); the y values
        are transposed through a per-warp smem tile so that lane t then owns token t's whole block: amax, scale,
        quantization and packing in registers (served op order), 8 h bytes stored directly, scale byte staged."""
        is_up = (lane % 16) < 8
        c = 2 * (lane % 8) + lane // 16
        g = (lane // 8) % 2
        NEG_LOG2_E = -cutlass.Float32(1.4426950408889634)
        base = warp * 128
        for i in cutlass.range_constexpr(16):
            x0 = src[2 * i]
            x1 = src[2 * i + 1]
            send = cutlass.Float32(cutlass.select_(is_up, x1, x0))
            recv = cute.arch.shuffle_sync_bfly(send, offset=8)
            up = cutlass.Float32(cutlass.select_(is_up, x0, recv))
            gate = cutlass.Float32(cutlass.select_(is_up, recv, x1))
            # served CUTEDSL op order (exact split): gate_a = alpha * gate, up_a = alpha_up * up,
            # y = (rcp(exp2(-log2e * gate_a) + 1) * gate_a) * up_a
            gate_a, up_a = cute.arch.mul_packed_f32x2(
                (gate, up), (cutlass.Float32(alpha_v), cutlass.Float32(scalec_v))
            )
            arg = gate_a * NEG_LOG2_E
            den = cute.math.exp2(arg, fastmath=True) + cutlass.Float32(1.0)
            act = cute.arch.rcp_approx(den) * gate_a
            y = act * up_a
            tok = 2 * i + g
            sY4[(c % 4, base + tok * 4 + ((c // 4) ^ ((tok >> 1) & 3)))] = y
        cute.arch.sync_warp()
        t = lane
        tY = cute.make_rmem_tensor((16,), cutlass.Float32)
        for k in cutlass.range_constexpr(4):
            cute.autovec_copy(
                sY4[(None, base + t * 4 + (k ^ ((t >> 1) & 3)))],
                cute.make_tensor(tY.iterator + 4 * k, cute.make_layout(4)),
            )
        cute.arch.sync_warp()
        amax = cute.math.absf(tY.load()).reduce(cute.ReductionOp.MAX, cutlass.Float32(0.0), 0)
        # served CUTEDSL quantization: SF = e4m3((amax * 1/6) * global_sf); q = y * fmin(rcp(SF) * global_sf, FLT_MAX)
        tPv = cute.make_rmem_tensor((2,), cutlass.Float32)
        tPv[0], tPv[1] = cute.arch.mul_packed_f32x2((amax, amax), (1.0 / 6.0, 1.0 / 6.0))
        tPv[0], tPv[1] = cute.arch.mul_packed_f32x2((tPv[0], tPv[1]), (norm_v, norm_v))
        tSF = cute.make_rmem_tensor((2,), cutlass.Float8E4M3FN)
        tSF.store(tPv.load().to(cutlass.Float8E4M3FN))
        sf32 = tSF.load().to(cutlass.Float32)
        rr = cute.arch.rcp_approx(sf32[0]) * cutlass.Float32(norm_v)
        r = cute.arch.fmin(rr, cutlass.Float32(3.40282346638528859812e38), nan=True)
        for e in cutlass.range_constexpr(0, 16, 2):
            q0, q1 = cute.arch.mul_packed_f32x2((tY[e], tY[e + 1]), (r, r))
            tY[e] = q0
            tY[e + 1] = q1
        tQ = cute.make_rmem_tensor((16,), cutlass.Float4E2M1FN)
        tQ.store(tY.load().to(cutlass.Float4E2M1FN))
        cute.autovec_copy(
            cute.recast_tensor(tQ, cutlass.Uint32), out8[(None, hvec0 + warp), tok0 + sub * 32 + t]
        )
        sSF8[(sub * 32 + t) * 4 + warp] = cute.recast_tensor(tSF, cutlass.Uint8)[0]

    @cute.jit
    def epi_fc1(
        self, rA: cute.Tensor, rB: cute.Tensor, alpha_v, scalec_v, norm_v, sH, sSF16, row_in_cta, s0
    ):
        """Two 32-row B blocks (64 accumulator columns) -> 32 intermediate columns (2 NVFP4 blocks) of h."""
        # gated order inside every 32-row block: rows 0-7 up(even c), 8-15 gate(even c), 16-23 up(odd c),
        # 24-31 gate(odd c); output column j = 2 * kk + o of the block takes up = acc[16 o + kk], gate = +8
        tUp = cute.make_rmem_tensor((32,), cutlass.Float32)
        tGate = cute.make_rmem_tensor((32,), cutlass.Float32)
        for j in cutlass.range_constexpr(32):
            jj = j % 16
            kk = jj // 2
            o = jj % 2
            if cutlass.const_expr(j < 16):
                tUp[j] = rA[16 * o + kk]
                tGate[j] = rA[16 * o + kk + 8]
            else:
                tUp[j] = rB[16 * o + kk]
                tGate[j] = rB[16 * o + kk + 8]
        # SwiGLU, the served CUTEDSL op order (_apply_swiglu_epilogue, vectorized_f32, exact split):
        # up_a = alpha_up * up; gate_a = alpha * gate; t = exp2(-log2e * gate_a) + 1; t = rcp(t) * gate_a; y = t * up_a
        LOG2_E = cutlass.Float32(1.4426950408889634)
        tY = cute.make_rmem_tensor((16, 2), cutlass.Float32)
        for i in cutlass.range_constexpr(0, 32, 2):
            up_a = cute.arch.mul_packed_f32x2(
                (tUp[i], tUp[i + 1]), (cutlass.Float32(scalec_v), cutlass.Float32(scalec_v))
            )
            gate_a = cute.arch.mul_packed_f32x2(
                (tGate[i], tGate[i + 1]), (cutlass.Float32(alpha_v), cutlass.Float32(alpha_v))
            )
            arg = cute.arch.mul_packed_f32x2((gate_a[0], gate_a[1]), (-LOG2_E, -LOG2_E))
            den = cute.arch.add_packed_f32x2(
                (cute.math.exp2(arg[0], fastmath=True), cute.math.exp2(arg[1], fastmath=True)),
                (1.0, 1.0),
            )
            act = cute.arch.mul_packed_f32x2(
                (cute.arch.rcp_approx(den[0]), cute.arch.rcp_approx(den[1])), (gate_a[0], gate_a[1])
            )
            y0, y1 = cute.arch.mul_packed_f32x2(act, (up_a[0], up_a[1]))
            tY[i % 16, i // 16] = y0
            tY[(i + 1) % 16, (i + 1) // 16] = y1
        # NVFP4 quant, the served CUTEDSL order (vectorized_f32, global_sf = norm_const):
        # SF = e4m3((amax * 1/6) * global_sf); q = y * fmin(rcp(SF) * global_sf, FLT_MAX)
        y_frg = tY.load()
        abs_frg = cute.math.absf(y_frg)
        tPv = cute.make_rmem_tensor((2,), cutlass.Float32)
        for vi in cutlass.range_constexpr(2):
            tPv[vi] = abs_frg[None, vi].reduce(cute.ReductionOp.MAX, cutlass.Float32(0.0), 0)
        tPv[0], tPv[1] = cute.arch.mul_packed_f32x2((tPv[0], tPv[1]), (1.0 / 6.0, 1.0 / 6.0))
        tPv[0], tPv[1] = cute.arch.mul_packed_f32x2((tPv[0], tPv[1]), (norm_v, norm_v))
        tSF = cute.make_rmem_tensor((2,), cutlass.Float8E4M3FN)
        tSF.store(tPv.load().to(cutlass.Float8E4M3FN))
        sf_f32 = tSF.load().to(cutlass.Float32)
        fp32_max = cutlass.Float32(3.40282346638528859812e38)
        qs = cute.arch.mul_packed_f32x2(
            (cute.arch.rcp_approx(sf_f32[0]), cute.arch.rcp_approx(sf_f32[1])), (norm_v, norm_v)
        )
        r0 = cute.arch.fmin(qs[0], fp32_max, nan=True)
        r1 = cute.arch.fmin(qs[1], fp32_max, nan=True)
        for ei in cutlass.range_constexpr(16):
            q0, q1 = cute.arch.mul_packed_f32x2((tY[ei, 0], tY[ei, 1]), (r0, r1))
            tY[ei, 0] = q0
            tY[ei, 1] = q1
        tQ = cute.make_rmem_tensor((16, 2), cutlass.Float4E2M1FN)
        tQ.store(tY.load().to(cutlass.Float4E2M1FN))
        # store: 16 bytes of h (32 e2m1) + 2 SF bytes (128x4 swizzled)
        # staged in smem (16 bytes of this row's 64-byte h segment; 2 scale bytes at their 128x4-swizzled position
        # inside the tile's 1 KB scale block); written out coalesced once the tile is complete
        tQ32 = cute.recast_tensor(tQ, cutlass.Int32)
        cute.autovec_copy(tQ32, sH[(None, s0 // 2), row_in_cta])
        tSF16 = cute.recast_tensor(tSF, cutlass.Uint16)
        off = (s0 // 4) * 512 + (row_in_cta % 32) * 16 + ((row_in_cta // 32) % 4) * 4 + s0 % 4
        sSF16[off // 2] = tSF16[0]

    def mainloop_s2t_copy_and_partition(self, sSF: cute.Tensor, tSF: cute.Tensor):
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(self.cta_group), self.sf_dtype)
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_compact_s2t_)
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t


# ----------------------------------------------------------------------------------------------------------------------
# Host side
# ----------------------------------------------------------------------------------------------------------------------
_COMPILED = {}
_SCRATCH = {}


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _p(dtype, t_or_addr, align=16):
    addr = t_or_addr if isinstance(t_or_addr, int) else t_or_addr.data_ptr()
    return make_ptr(dtype, addr, cute.AddressSpace.gmem, assumed_align=align)


def _num_sms():
    key = "sms"
    if key not in _COMPILED:
        _COMPILED[key] = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
    return _COMPILED[key]


def compile_sort(T, stream=None, dummy=False):
    key = ("sort", T)
    fn = _COMPILED.get(key)
    if fn is None:
        nchunk = (T + SORT_TPB - 1) // SORT_TPB
        mt = max_num_tiles(T)
        a = 256
        args = [_p(cutlass.Int32, a) for _ in range(7)] + [T, nchunk, mt]
        fn = cute.compile(_sort_launch, *args, stream if stream is not None else _stream())
        _COMPILED[key] = fn
    return fn


def _swap_mode(cfg):
    """Gather-side view of the GEMM tail-tile swap rule (rows it may skip)."""
    return (2 if cfg["s128"] else 1) if (cfg["swap"] and cfg["gskip"]) else 0


def compile_gather(T, stream=None, swap_mode=None):
    swap_mode = _swap_mode(_cfg()) if swap_mode is None else swap_mode
    key = ("gather", T, swap_mode)
    fn = _COMPILED.get(key)
    if fn is None:
        mt = max_num_tiles(T)
        a = 256
        args = [_p(cutlass.Int32, a) for _ in range(9)] + [T, mt, 148, swap_mode]
        fn = cute.compile(_gather_launch, *args, stream if stream is not None else _stream())
        _COMPILED[key] = fn
    return fn


def _gemm_args(a, b, sfa, sfb, out, osf, alpha, scalec, t2e, t2lim, nnz, estart, m_alloc, out_rows):
    return [
        _p(cutlass.Float4E2M1FN, a, 32),
        _p(cutlass.Float4E2M1FN, b, 32),
        _p(cutlass.Float8E4M3FN, sfa, 16),
        _p(cutlass.Float8E4M3FN, sfb, 16),
        _p(cutlass.Uint32, out, 16),
        _p(cutlass.Uint16, osf, 16),
        _p(cutlass.Float32, alpha, 4),
        _p(cutlass.Float32, scalec, 4),
        _p(cutlass.Int32, t2e, 4),
        _p(cutlass.Int32, t2lim, 4),
        _p(cutlass.Int32, nnz, 4),
        _p(cutlass.Int32, estart, 4),
        m_alloc,
        out_rows,
    ]


def _max_clusters():
    key = "max_clusters"
    if key not in _COMPILED:
        _COMPILED[key] = utils.HardwareInfo().get_max_active_clusters(2)
    return _COMPILED[key]


def _cfg(variant=0):
    """GEMM feature set. variant != 0 is only used by the A/B timing harness (AB_TEST)."""
    cfg = dict(
        swap=SWAP_TAILS,
        dyn=DYN_SCHED,
        ng=2,
        a1_long=5,
        a1_short=5,
        a2=5,
        s192=False,
        s128=True,
        gskip=True,
    )
    if variant:
        cfg.update(AB_VARIANT)
    return cfg


def compile_gemm(mode, m_alloc, out_rows, max_clusters, num_a_stage, stream=None, cfg=None):
    cfg = cfg if cfg is not None else _cfg()
    key = ("gemm", mode, m_alloc, out_rows, max_clusters, num_a_stage, tuple(sorted(cfg.items())))
    fn = _COMPILED.get(key)
    if fn is None:
        g = MoEGroupedGemm(mode, num_a_stage, cfg)
        args = _gemm_args(*([256] * 12), m_alloc, out_rows)
        fn = cute.compile(g, *args, max_clusters, stream if stream is not None else _stream())
        _COMPILED[key] = fn
    return fn


def _scratch_sort(T, dev):
    key = ("sort", T, dev)
    sc = _SCRATCH.get(key)
    if sc is None:
        mt = max_num_tiles(T)
        nchunk = (T + SORT_TPB - 1) // SORT_TPB
        sc = dict(
            t2e=torch.empty(mt, dtype=torch.int32, device=dev),
            t2lim=torch.empty(mt, dtype=torch.int32, device=dev),
            p2e=torch.empty(mt * TILE, dtype=torch.int32, device=dev),
            nnz=torch.empty(1, dtype=torch.int32, device=dev),
            counts=torch.empty(nchunk * LOCAL, dtype=torch.int32, device=dev),
        )
        _SCRATCH[key] = sc
    return sc


def _scratch_gemm(m_alloc, dev):
    key = ("gemm", m_alloc, dev)
    sc = _SCRATCH.get(key)
    if sc is None:
        sc = dict(
            xp=torch.empty(m_alloc, H // 2, dtype=torch.uint8, device=dev),
            xpsf=torch.empty(m_alloc * (H // SF_VEC), dtype=torch.uint8, device=dev),
            h=torch.empty(m_alloc, INTER // 2, dtype=torch.uint8, device=dev),
            hsf=torch.empty(m_alloc * (INTER // SF_VEC), dtype=torch.uint8, device=dev),
            estart=torch.empty(LOCAL + 16, dtype=torch.int32, device=dev),
        )
        _SCRATCH[key] = sc
    return sc


def sort_stage(
    x_fp4,
    x_sf,
    topk_ids,
    topk_weights,
    w3_w1_weight,
    w3_w1_weight_scale,
    w2_weight,
    w2_weight_scale,
    fc31_alpha,
    fc31_scale_c,
    fc2_alpha,
    gemm2_out,
    expanded_idx_to_permuted_idx,
):
    """moe_sort equivalent at tile 256. Returns r = (tile_idx_to_expert_idx, tile_idx_to_mn_limit,
    expanded_idx_to_permuted_idx, permuted_idx_to_expanded_idx, num_non_exiting_tiles); writes e2p."""
    T = topk_ids.shape[0]
    dev = topk_ids.device
    sc = _scratch_sort(T, dev)
    nchunk = (T + SORT_TPB - 1) // SORT_TPB
    mt = max_num_tiles(T)
    stream = _stream()
    fn = compile_sort(T, stream)
    e2p = expanded_idx_to_permuted_idx
    fn(
        _p(cutlass.Int32, topk_ids),
        _p(cutlass.Int32, sc["counts"]),
        _p(cutlass.Int32, e2p),
        _p(cutlass.Int32, sc["p2e"]),
        _p(cutlass.Int32, sc["t2e"]),
        _p(cutlass.Int32, sc["t2lim"]),
        _p(cutlass.Int32, sc["nnz"]),
        T,
        nchunk,
        mt,
        stream,
    )
    return (sc["t2e"], sc["t2lim"], e2p, sc["p2e"], sc["nnz"])


def _variant(x_fp4):
    return (x_fp4.shape[0] % 2) if AB_TEST else 0


def _gemm_prep(r, x_fp4):
    t2e, t2lim, _e2p, p2e, nnz = r
    mt = t2e.shape[0]
    m_alloc = mt * TILE
    assert p2e.shape[0] >= m_alloc
    sc = _scratch_gemm(m_alloc, x_fp4.device)
    return t2e, t2lim, p2e, nnz, mt, m_alloc, sc


def _gather(r, x_fp4, x_sf):
    t2e, t2lim, p2e, nnz, mt, m_alloc, sc = _gemm_prep(r, x_fp4)
    T = x_fp4.shape[0]
    stream = _stream()
    g = compile_gather(T, stream, _swap_mode(_cfg(_variant(x_fp4))))
    g(
        _p(cutlass.Int32, x_fp4),
        _p(cutlass.Int32, x_sf),
        _p(cutlass.Int32, p2e),
        _p(cutlass.Int32, t2e),
        _p(cutlass.Int32, t2lim),
        _p(cutlass.Int32, nnz),
        _p(cutlass.Int32, sc["xp"]),
        _p(cutlass.Int32, sc["xpsf"]),
        _p(cutlass.Int32, sc["estart"]),
        T,
        mt,
        4 * _num_sms(),
        stream,
    )


def _fc1(r, x_fp4, w3_w1_weight, w3_w1_weight_scale, fc31_alpha, fc31_scale_c):
    t2e, t2lim, p2e, nnz, mt, m_alloc, sc = _gemm_prep(r, x_fp4)
    stream = _stream()
    # Short contexts have fewer persistent work items and benefit from one more
    # A/SFA stage; long contexts give the same shared-memory slot to B/SFB.
    cfg = _cfg(_variant(x_fp4))
    num_a_stage = cfg["a1_short"] if x_fp4.shape[0] <= 8193 else cfg["a1_long"]
    f1 = compile_gemm("fc1", m_alloc, m_alloc, _max_clusters(), num_a_stage, stream, cfg)
    f1(
        *_gemm_args(
            sc["xp"],
            w3_w1_weight,
            sc["xpsf"],
            w3_w1_weight_scale,
            sc["h"],
            sc["hsf"],
            fc31_alpha,
            fc31_scale_c,
            t2e,
            t2lim,
            nnz,
            sc["estart"],
            m_alloc,
            m_alloc,
        ),
        stream,
    )


def _fc2(r, x_fp4, w2_weight, w2_weight_scale, fc2_alpha, gemm2_out):
    t2e, t2lim, p2e, nnz, mt, m_alloc, sc = _gemm_prep(r, x_fp4)
    stream = _stream()
    cfg = _cfg(_variant(x_fp4))
    f2 = compile_gemm("fc2", m_alloc, gemm2_out.shape[0], _max_clusters(), cfg["a2"], stream, cfg)
    # (osf / scale_c operands are unused by the FC2 epilogue)
    f2(
        *_gemm_args(
            sc["h"],
            w2_weight,
            sc["hsf"],
            w2_weight_scale,
            gemm2_out,
            sc["hsf"],
            fc2_alpha,
            fc2_alpha,
            t2e,
            t2lim,
            nnz,
            sc["estart"],
            m_alloc,
            gemm2_out.shape[0],
        ),
        stream,
    )


def gemm_stage(
    r,
    x_fp4,
    x_sf,
    topk_ids,
    topk_weights,
    w3_w1_weight,
    w3_w1_weight_scale,
    w2_weight,
    w2_weight_scale,
    fc31_alpha,
    fc31_scale_c,
    fc2_alpha,
    gemm2_out,
    expanded_idx_to_permuted_idx,
):
    """Gather + FC1 + FC2 from served-format moe_sort routing r (tile 256)."""
    _gather(r, x_fp4, x_sf)
    _fc1(r, x_fp4, w3_w1_weight, w3_w1_weight_scale, fc31_alpha, fc31_scale_c)
    _fc2(r, x_fp4, w2_weight, w2_weight_scale, fc2_alpha, gemm2_out)


def run(
    x_fp4,
    x_sf,
    topk_ids,
    topk_weights,
    w3_w1_weight,
    w3_w1_weight_scale,
    w2_weight,
    w2_weight_scale,
    fc31_alpha,
    fc31_scale_c,
    fc2_alpha,
    gemm2_out,
    expanded_idx_to_permuted_idx,
):
    A = (
        x_fp4,
        x_sf,
        topk_ids,
        topk_weights,
        w3_w1_weight,
        w3_w1_weight_scale,
        w2_weight,
        w2_weight_scale,
        fc31_alpha,
        fc31_scale_c,
        fc2_alpha,
        gemm2_out,
        expanded_idx_to_permuted_idx,
    )
    r = sort_stage(*A)
    gemm_stage(r, *A)


# --- TRT-LLM integration. Every size (T, max_tiles, m_alloc, out_rows) is a cutlass.Int32 runtime argument, so one
# compile serves every prefill size; the candidate keyed its caches by size (a JIT compile per new size in serving) and
# allocated scratch per size (unbounded). Compiles are re-keyed without sizes; scratch is one reservation per device
# (prefix slices, tile-major layouts).
_orig_compile_sort, _orig_compile_gather, _orig_compile_gemm = (
    compile_sort,
    compile_gather,
    compile_gemm,
)


def compile_sort(T, stream=None, dummy=False):  # noqa: F811
    fn = _COMPILED.get(("sort*",))
    if fn is None:
        fn = _COMPILED[("sort*",)] = _orig_compile_sort(T, stream, dummy)
    return fn


def compile_gather(T, stream=None, swap_mode=None):  # noqa: F811
    swap_mode = _swap_mode(_cfg()) if swap_mode is None else swap_mode
    key = ("gather*", swap_mode)
    fn = _COMPILED.get(key)
    if fn is None:
        fn = _COMPILED[key] = _orig_compile_gather(T, stream, swap_mode)
    return fn


def compile_gemm(mode, m_alloc, out_rows, max_clusters, num_a_stage, stream=None, cfg=None):  # noqa: F811
    cfg = cfg if cfg is not None else _cfg()
    key = ("gemm*", mode, max_clusters, num_a_stage, tuple(sorted(cfg.items())))
    fn = _COMPILED.get(key)
    if fn is None:
        fn = _COMPILED[key] = _orig_compile_gemm(
            mode, m_alloc, out_rows, max_clusters, num_a_stage, stream, cfg
        )
    return fn


_BOUNDED = {}


def reserve(max_tokens: int, dev) -> int:
    """Scratch for calls of up to ``max_tokens`` tokens (call outside graph capture); returns the permuted-row
    capacity."""
    mt = max_num_tiles(max_tokens)
    m = mt * TILE
    nchunk = (max_tokens + SORT_TPB - 1) // SORT_TPB
    cur = _BOUNDED.get(dev)
    if cur is None or cur["m"] < m:
        _BOUNDED[dev] = dict(
            m=m,
            t=max_tokens,
            t2e=torch.empty(mt, dtype=torch.int32, device=dev),
            t2lim=torch.empty(mt, dtype=torch.int32, device=dev),
            p2e=torch.empty(m, dtype=torch.int32, device=dev),
            nnz=torch.empty(1, dtype=torch.int32, device=dev),
            counts=torch.empty(nchunk * LOCAL, dtype=torch.int32, device=dev),
            xp=torch.empty(m, H // 2, dtype=torch.uint8, device=dev),
            xpsf=torch.empty(m * (H // SF_VEC), dtype=torch.uint8, device=dev),
            h=torch.empty(m, INTER // 2, dtype=torch.uint8, device=dev),
            hsf=torch.empty(m * (INTER // SF_VEC), dtype=torch.uint8, device=dev),
            estart=torch.empty(LOCAL + 16, dtype=torch.int32, device=dev),
        )
    return _BOUNDED[dev]["m"]


def _bounded(dev, m):
    sc = _BOUNDED.get(dev)
    if sc is None or sc["m"] < m:
        raise RuntimeError(
            f"kf_prefill_moe35: scratch reserved for {sc['m'] if sc else 0} rows, call needs {m}"
        )
    return sc


def _scratch_sort(T, dev):  # noqa: F811
    mt = max_num_tiles(T)
    nchunk = (T + SORT_TPB - 1) // SORT_TPB
    sc = _bounded(dev, mt * TILE)
    return dict(
        t2e=sc["t2e"][:mt],
        t2lim=sc["t2lim"][:mt],
        p2e=sc["p2e"][: mt * TILE],
        nnz=sc["nnz"],
        counts=sc["counts"][: nchunk * LOCAL],
    )


def _scratch_gemm(m_alloc, dev):  # noqa: F811
    sc = _bounded(dev, m_alloc)
    return dict(
        xp=sc["xp"][:m_alloc],
        xpsf=sc["xpsf"][: m_alloc * (H // SF_VEC)],
        h=sc["h"][:m_alloc],
        hsf=sc["hsf"][: m_alloc * (INTER // SF_VEC)],
        estart=sc["estart"],
    )
