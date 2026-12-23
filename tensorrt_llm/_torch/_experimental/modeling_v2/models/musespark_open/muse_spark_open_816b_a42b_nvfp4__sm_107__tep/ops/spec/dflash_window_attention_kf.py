# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DFlash drafter sliding-window block attention + K/V append, one fused CuTe DSL kernel.

One 16-CTA cluster per (request, head group).  The request's keys are cut into 16 contiguous
slices counted back from L (144 keys per CTA with one head group, 160 with two), gathered with
cp.async from the paged pool (the block's own keys straight from qkv; pool rows >= L - 8 are
never read).  Each CTA packs its query heads x 8 block rows into 16-row tiles and runs
mma.sync m16n8k16 (bf16 operands, fp32 accumulate) with a one-shot masked base-2 softmax in
fp32 (P rounded to bf16 for P.V).  With two head groups per request (small batches) each CTA
holds 32 rows and splits its keys between two warp groups merged in fp32.  Each CTA's
normalized (O, LSE) rows are pushed to the row's owner CTA with bulk shared::cluster copies
(mbarrier complete_tx); the owner merges the 16 partials by LSE weights in fp32 and rounds once
to bf16.  The last CTA of head group 0 writes the block K/V into the pool at [L - 8, L).
"""

import math

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import warp
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

CL = 16  # CTAs per cluster; one cluster per (request, head group)
NTHR = 256  # 8 warps: 4 MMA warps + 4 warps that only help with the gather
NMMA = 128
ROWS = 64  # 8 heads x 8 block rows of one request
HD = 128
M = 8
WL = 2047
SPAN = WL + M  # keys of row 0's window
QS = 1280  # qkv row stride (elements)
PG = 32
KV_ELEMS = PG * HD  # one page's K (or V) plane
PAGE_ELEMS = 2 * KV_ELEMS
OP = 136  # fp32 row stride of the staging / receive buffers (128 + pad; column 128 = LSE)
# Two geometries (HS = head groups per request, KH = key tiles per CTA, GK = keys per tile):
#  HS=1: one cluster per request, each CTA 64 rows x 144 keys, 4 MMA warps (one per 16 rows);
#  HS=2: two clusters per request (4 heads each), each CTA 32 rows x 160 keys split into two
#        80-key tiles taken by two warp groups (2 row tiles each), merged in the CTA.
CFG = {1: (1, 1, 144), 2: (2, 2, 80)}
LOG2E = math.log2(math.e)
SCALE_LOG2 = (HD**-0.5) * LOG2E


@dsl_user_op
def ex2(x, *, loc=None, ip=None):
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def lg2(x, *, loc=None, ip=None):
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "lg2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def mapa_u32(addr, rank, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(addr).ir_value(loc=loc, ip=ip), Int32(rank).ir_value(loc=loc, ip=ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def bulk_s2cluster(dst, src, nbytes, mbar, *, loc=None, ip=None):
    """cp.async.bulk shared::cta -> shared::cluster, completing on the peer's mbarrier."""
    llvm.inline_asm(
        None,
        [
            Int32(dst).ir_value(loc=loc, ip=ip),
            Int32(src).ir_value(loc=loc, ip=ip),
            Int32(nbytes).ir_value(loc=loc, ip=ip),
            Int32(mbar).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


def _mn_view(acc):
    """View an mma.sync accumulator fragment ((2,2), MMA_M, MMA_N) as (rows, cols)."""
    lc = cute.make_layout(acc.layout.shape)
    mn = cute.make_layout(
        ((lc.shape[0][1], lc.shape[1]), (lc.shape[0][0], lc.shape[2])),
        stride=((lc.stride[0][1], lc.stride[1]), (lc.stride[0][0], lc.stride[2])),
    )
    return cute.make_tensor(acc.iterator, cute.composition(acc.layout, mn))


def _tree(vals, op):
    """Pairwise reduction (short dependency chains)."""
    while len(vals) > 1:
        nxt = [op(vals[i], vals[i + 1]) for i in range(0, len(vals) - 1, 2)]
        if len(vals) % 2:
            nxt.append(vals[-1])
        vals = nxt
    return vals[0]


def _quad(val, op):
    val = op(val, cute.arch.shuffle_sync_bfly(val, offset=2, mask=-1, mask_and_clamp=31))
    val = op(val, cute.arch.shuffle_sync_bfly(val, offset=1, mask=-1, mask_and_clamp=31))
    return val


@cute.kernel
def _attn_kernel(
    mQKV: cute.Tensor,
    mPool: cute.Tensor,
    mPT: cute.Tensor,
    mCB: cute.Tensor,
    mSeq: cute.Tensor,
    mOut: cute.Tensor,
    sQ_layout: cute.ComposedLayout,
    sKV_layout: cute.ComposedLayout,
    sV_layout: cute.ComposedLayout,
    tiled_mma: cute.TiledMma,
    SharedStorage: cutlass.Constexpr,
    HS: cutlass.Constexpr,
    KH: cutlass.Constexpr,
    GK: cutlass.Constexpr,
):
    ROWS_C = ROWS // HS  # packed rows of this CTA
    NRT = ROWS_C // 16  # 16-row tiles
    SLOTS = KH * GK  # keys of this CTA
    RPC = ROWS_C // CL  # output rows each CTA owns
    RECV_BYTES = (CL - 1) * RPC * OP * 4  # every peer's rows (this CTA's own are copied locally)
    TPG = NRT * 32  # threads per key group (NMMA = KH * TPG = 128 in both geometries)

    tidx, _, _ = cute.arch.thread_idx()
    rank, by, _ = cute.arch.block_idx()
    b = by // HS
    hg = by % HS

    smem = cutlass.utils.SmemAllocator()
    st = smem.allocate(SharedStorage)
    pQ = st.sQ.data_ptr()
    pK = st.sK.data_ptr()
    pV = st.sV.data_ptr()
    sQ = cute.make_tensor(pQ, sQ_layout)
    sK = cute.make_tensor(pK, sKV_layout)
    sV = cute.make_tensor(pV, sV_layout)
    sRecv = st.sRecv.get_tensor(cute.make_layout((CL * RPC, OP), stride=(OP, 1)))
    # The K tile is free once every Q K^T is done: it holds P (two key groups; padded rows of
    # 168 bf16 keep ldmatrix conflict-free) and then the staging tile of the outgoing partial.
    P_STRIDE = 168
    STAGE_OFF = 0 if KH == 1 else 6144  # bf16 elements (12 KB, past P)
    sP = cute.make_tensor(pK, cute.make_layout((ROWS_C, SLOTS), stride=(P_STRIDE, 1)))
    sStage = cute.make_tensor(
        cute.recast_ptr(pK + STAGE_OFF, dtype=Float32),
        cute.make_layout((ROWS_C, OP), stride=(OP, 1)),
    )
    sML = st.sML.get_tensor(cute.make_layout((2, ROWS_C), stride=(ROWS_C, 1)))  # row sums per group
    sMX = st.sMX.get_tensor(cute.make_layout((2, ROWS_C), stride=(ROWS_C, 1)))  # row maxima

    # The receive mbarrier: completes once all 16 CTAs' rows (o and LSE) have landed.
    mbar = st.mbar.data_ptr()
    if tidx == 0:
        cute.arch.mbarrier_init(mbar, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.mbarrier_arrive_and_expect_tx(mbar, RECV_BYTES)
    # Every CTA of the cluster must have started (and initialized its mbarrier) before a
    # peer writes its shared memory.
    cute.arch.cluster_arrive_relaxed()

    # PDL: q / k_new / v_new come from earlier kernels; nothing is read before this.
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()

    qkv_base = mQKV.iterator.toint()
    pool_base = mPool.iterator.toint()
    p = tidx % 16  # 16-byte piece of a 256-byte row
    sl0 = tidx // 16  # 0..15
    swz = (sl0 // 8) * 512 + (sl0 % 8) * 64 + 8 * ((p % 8) ^ (sl0 % 8))

    # the dependent chain (seqlen / table row -> page ids -> K, V) starts first; Q meanwhile
    L = mSeq[b]
    cb = mCB[b]
    # ---- Q: packed row hg * ROWS_C + R = head * 8 + block row; rows R = sl0 + 16 k ----
    q_src = qkv_base + Int64(
        ((b * M + sl0 % 8) * QS + (hg * (ROWS_C // 8) + sl0 // 8) * HD + p * 8) * 2
    )
    q_dst = pQ + (swz + (p // 8) * (ROWS_C // 8 * 512))
    for k in cutlass.range_constexpr(ROWS_C // 16):
        cute.arch.cp_async_shared_global(
            q_dst + k * 1024,
            cute.make_ptr(
                BFloat16, q_src + k * (2 * HD * 2), cute.AddressSpace.gmem, assumed_align=16
            ),
            16,
            "cg",
        )

    lo = L - SPAN
    lo = lo if lo > 0 else Int32(0)
    # CTA r holds keys [L - SLOTS * (CL - r), L - SLOTS * (CL - 1 - r)): every CTA but the
    # first one the window reaches is full, so only that one needs the mask.
    kbase = L - SLOTS * (CL - rank)  # key held by slot 0
    blk0 = L - M
    first_max = L - SPAN + (M - 1)
    first_max = first_max if first_max > lo else lo
    needs_mask = kbase < first_max

    # ---- K / V gather: slot sl0 + 16 k holds key kbase + slot; tiles are (GK, HD, KH) ----
    a_ks = []
    a_vs = []
    szs = []
    for k in cutlass.range_constexpr(SLOTS // 16):
        c = kbase + sl0 + 16 * k
        valid = c >= lo
        cc = c if c > 0 else Int32(0)
        page = mPT[cb, cc // PG]
        from_new = c >= blk0
        a_pool = pool_base + (Int64(page) * PAGE_ELEMS + (cc % PG) * HD + p * 8) * 2
        a_new = qkv_base + Int64(((b * M + (c - blk0)) * QS + 1024 + p * 8) * 2)
        a_k = a_new if from_new else a_pool
        a_vs.append(a_k + (Int64(HD * 2) if from_new else Int64(KV_ELEMS * 2)))
        a_ks.append(a_k)
        szs.append(Int32(16) if valid else Int32(0))
    kv_dst = swz + (p // 8) * (GK // 8 * 512)
    for k in cutlass.range_constexpr(SLOTS // 16):
        off = (k // (GK // 16)) * (GK * HD) + (k % (GK // 16)) * 1024
        cute.arch.cp_async_shared_global(
            pK + (kv_dst + off),
            cute.make_ptr(BFloat16, a_ks[k], cute.AddressSpace.gmem, assumed_align=16),
            16,
            "cg",
            cp_size=szs[k],
        )
    cute.arch.cp_async_commit_group()
    # V: one (SLOTS, HD) tile when two key groups share it (column halves), else like K
    v_dst = swz + (p // 8) * (SLOTS // 8 * 512) if KH == 2 else kv_dst
    for k in cutlass.range_constexpr(SLOTS // 16):
        off = k * 1024 if KH == 2 else (k // (GK // 16)) * (GK * HD) + (k % (GK // 16)) * 1024
        cute.arch.cp_async_shared_global(
            pV + (v_dst + off),
            cute.make_ptr(BFloat16, a_vs[k], cute.AddressSpace.gmem, assumed_align=16),
            16,
            "cg",
            cp_size=szs[k],
        )
    cute.arch.cp_async_commit_group()

    if tidx >= NMMA:
        # ---- helper warps: the append (last CTA of head group 0), signal the data, leave ----
        if (rank == CL - 1) & (hg == 0):
            ht = tidx - NMMA
            for k in cutlass.range_constexpr(2):
                u = ht + 128 * k
                j = u // 32
                kv = (u % 32) // 16
                pp = u % 16
                c_ap = blk0 + j
                page_ap = mPT[cb, c_ap // PG]
                a_src = qkv_base + Int64(((b * M + j) * QS + 1024 + kv * HD + pp * 8) * 2)
                a_dst = (
                    pool_base
                    + (Int64(page_ap) * PAGE_ELEMS + kv * KV_ELEMS + (c_ap % PG) * HD + pp * 8) * 2
                )
                t_src = cute.make_tensor(
                    cute.make_ptr(BFloat16, a_src, cute.AddressSpace.gmem, assumed_align=16),
                    cute.make_layout(8),
                )
                t_dst = cute.make_tensor(
                    cute.make_ptr(BFloat16, a_dst, cute.AddressSpace.gmem, assumed_align=16),
                    cute.make_layout(8),
                )
                t_dst.store(t_src.load())
        cute.arch.cp_async_wait_group(1)
        cute.arch.barrier_arrive(barrier_id=1, number_of_threads=NTHR, aligned=False)
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier_arrive(barrier_id=2, number_of_threads=NTHR, aligned=False)
        # take part in the cluster barrier's second phase (the exit guard), then leave
        cute.arch.cluster_wait()
        cute.arch.cluster_arrive_relaxed()
    else:
        if cutlass.const_expr(KH == 2):
            # ---- MMA warps (two key groups): warp (rt, kg) computes S for its 16 rows over key
            # group kg, then O for the same rows over all keys but only column half kg of d; the
            # two warps of a row tile exchange row maxima / sums and P through shared memory ----
            kg = tidx // TPG
            tg = tidx % TPG
            lane = tidx % 32
            warp_id = tidx // 32
            rt = warp_id % NRT
            thr_mma = tiled_mma.get_slice(tg)
            atom_ld = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16
            )
            atom_ldt = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16
            )
            cp_A = cute.make_tiled_copy_A(atom_ld, tiled_mma).get_slice(tg)
            cp_K = cute.make_tiled_copy_B(atom_ld, tiled_mma).get_slice(tg)
            cp_V = cute.make_tiled_copy_B(atom_ldt, tiled_mma).get_slice(tg)

            sKg = sK[None, None, kg]
            tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
            tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sKg))
            tSsQ = cp_A.partition_S(sQ)
            tSrQ_v = cp_A.retile(tSrQ)
            tSsK = cp_K.partition_S(sKg)
            tSrK_v = cp_K.retile(tSrK)
            acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C((ROWS_C, GK)), Float32)
            C_mn = _mn_view(thr_mma.partition_C(cute.make_identity_tensor((ROWS_C, GK))))
            S_mn = _mn_view(acc_S)
            nr = cute.size(S_mn, mode=[0])
            ncol = cute.size(S_mn, mode=[1])
            m_row = cute.make_rmem_tensor((nr,), Float32)
            l_row = cute.make_rmem_tensor((nr,), Float32)

            # ---- S = Q K^T once every thread's K copies have landed ----
            cute.arch.cp_async_wait_group(1)
            cute.arch.barrier(barrier_id=1, number_of_threads=NTHR)
            acc_S.fill(0.0)
            for k in cutlass.range_constexpr(cute.size(tSsQ.shape[2])):
                cute.copy(cp_A, tSsQ[None, None, k], tSrQ_v[None, None, k])
                cute.copy(cp_K, tSsK[None, None, k], tSrK_v[None, None, k])
                cute.gemm(tiled_mma, acc_S, tSrQ[None, None, k], tSrK[None, None, k], acc_S)

            # ---- softmax (base 2, fp32): row max over both key groups, then P and row sums ----
            if needs_mask:
                for r in cutlass.range_constexpr(nr):
                    first_ok = L - SPAN + C_mn[r, 0][0] % 8  # row i sees keys >= L - 8 + i - 2047
                    thr = (first_ok if first_ok > lo else lo) - kbase - kg * GK
                    for c in cutlass.range_constexpr(ncol):
                        v = S_mn[r, c] * Float32(SCALE_LOG2)
                        S_mn[r, c] = v if C_mn[0, c][1] >= thr else -Float32.inf
            else:
                for r in cutlass.range_constexpr(nr):
                    for c in cutlass.range_constexpr(ncol):
                        S_mn[r, c] = S_mn[r, c] * Float32(SCALE_LOG2)
            for r in cutlass.range_constexpr(nr):
                svals = []
                for c in cutlass.range_constexpr(ncol):
                    svals.append(S_mn[r, c])
                mloc = _quad(_tree(svals, cute.arch.fmax), lambda x, y: cute.arch.fmax(x, y))
                if lane % 4 == 0:
                    sMX[kg, C_mn[r, 0][0]] = mloc
            # both groups' maxima are in (and every Q K^T is done: the K tile is free for P)
            cute.arch.barrier(barrier_id=3, number_of_threads=NMMA)
            for r in cutlass.range_constexpr(nr):
                R = C_mn[r, 0][0]
                mx = cute.arch.fmax(sMX[0, R], sMX[1, R])
                m_use = Float32(0.0) if mx == -Float32.inf else mx  # a row without keys: exp2 -> 0
                pvals = []
                for c in cutlass.range_constexpr(ncol):
                    pv = ex2(S_mn[r, c] - m_use)
                    S_mn[r, c] = pv
                    pvals.append(pv)
                lpart = _quad(_tree(pvals, lambda x, y: x + y), lambda x, y: x + y)
                if lane % 4 == 0:
                    sML[kg, R] = lpart
                m_row[r] = mx
            rP = cute.make_fragment_like(acc_S, BFloat16)
            rP.store(acc_S.load().to(BFloat16))
            sPg = cute.make_tensor(
                pK + cute.assume(kg * GK, divby=GK),
                cute.make_layout((ROWS_C, GK), stride=(P_STRIDE, 1)),
            )
            thr_mma.partition_C(sPg).store(rP.load())

            # ---- O[:, half kg] = P V[:, half kg] over all keys, once V (and every P) is in ----
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier(barrier_id=2, number_of_threads=NTHR)
            for r in cutlass.range_constexpr(nr):
                R = C_mn[r, 0][0]
                l_row[r] = sML[0, R] + sML[1, R]
            sw_atom = cute.make_composed_layout(
                cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
            )
            sVh = cute.make_tensor(  # column half kg of the (SLOTS, HD) V tile (one 64-column atom)
                pV + cute.assume(kg * (SLOTS * 64), divby=SLOTS * 64),
                cute.tile_to_shape(sw_atom, (SLOTS, HD // 2), (0, 1)),
            )
            sVt = cute.composition(sVh, cute.make_layout((HD // 2, SLOTS), stride=(SLOTS, 1)))
            tOrP = thr_mma.make_fragment_A(thr_mma.partition_A(sP))
            tOrVt = thr_mma.make_fragment_B(thr_mma.partition_B(sVt))
            tOsP = cp_A.partition_S(sP)
            tOrP_v = cp_A.retile(tOrP)
            tOsV = cp_V.partition_S(sVt)
            tOrV_v = cp_V.retile(tOrVt)
            acc_O = cute.make_rmem_tensor(thr_mma.partition_shape_C((ROWS_C, HD // 2)), Float32)
            acc_O.fill(0.0)
            for k in cutlass.range_constexpr(cute.size(tOsP.shape[2])):
                cute.copy(cp_A, tOsP[None, None, k], tOrP_v[None, None, k])
                cute.copy(cp_V, tOsV[None, None, k], tOrV_v[None, None, k])
                cute.gemm(tiled_mma, acc_O, tOrP[None, None, k], tOrVt[None, None, k], acc_O)

            # ---- this CTA's partial: o = acc / l, lse = m + log2(l) -> the rows' owners ----
            O_mn = _mn_view(acc_O)
            OC_mn = _mn_view(thr_mma.partition_C(cute.make_identity_tensor((ROWS_C, HD // 2))))
            for r in cutlass.range_constexpr(nr):
                R = OC_mn[r, 0][0]
                lsum = l_row[r]
                has = lsum > Float32(0.0)
                inv = cute.arch.rcp_approx(lsum) if has else Float32(0.0)
                for c in cutlass.range_constexpr(cute.size(O_mn, mode=[1])):
                    O_mn[r, c] = O_mn[r, c] * inv
                if (lane % 4 == 0) & (kg == 0):
                    m_use = Float32(0.0) if m_row[r] == -Float32.inf else m_row[r]
                    sStage[R, HD] = (m_use + lg2(lsum)) if has else -Float32.inf
            sSh = cute.make_tensor(
                sStage.iterator + cute.assume(kg * (HD // 2), divby=HD // 2),
                cute.make_layout((ROWS_C, HD // 2), stride=(OP, 1)),
            )
            thr_mma.partition_C(sSh).store(acc_O.load())
            cute.arch.fence_view_async_shared()
            # both column halves of every row are staged
            cute.arch.barrier(barrier_id=5, number_of_threads=NMMA)
            # wait for the start-of-kernel cluster arrive (every peer is running)
            cute.arch.cluster_wait()
            if lane < 8 // RPC:
                owner = (16 * rt + 8 * kg) // RPC + lane
                if owner != rank:
                    src = sStage.iterator.toint() + (owner * RPC * OP) * 4
                    dst = mapa_u32(sRecv.iterator.toint() + (rank * RPC * OP) * 4, owner)
                    bulk_s2cluster(dst, src, RPC * OP * 4, mapa_u32(mbar.toint(), owner))
            # this CTA's own rows go to its own receive slot by a local copy (same row offsets)
            if (rank * RPC >= 16 * rt + 8 * kg) & (rank * RPC < 16 * rt + 8 * kg + 8):
                own_n = RPC * OP // 4
                for i in cutlass.range_constexpr((own_n + 31) // 32):
                    e = lane + 32 * i
                    if e < own_n:
                        v4 = cute.make_tensor(
                            sStage.iterator + rank * RPC * OP + e * 4, cute.make_layout((4,))
                        )
                        d4 = cute.make_tensor(
                            sRecv.iterator + rank * RPC * OP + e * 4, cute.make_layout((4,))
                        )
                        d4.store(v4.load())
            cute.arch.barrier(barrier_id=4, number_of_threads=NMMA)

        else:
            # ---- MMA warps: key group kg, 16-row tile (tidx % TPG) // 32 ----
            kg = tidx // TPG
            tg = tidx % TPG
            lane = tidx % 32
            thr_mma = tiled_mma.get_slice(tg)
            tSrQ = thr_mma.make_fragment_A(thr_mma.partition_A(sQ))
            acc_O = cute.make_rmem_tensor(thr_mma.partition_shape_C((ROWS_C, HD)), Float32)
            acc_O.fill(0.0)
            atom_ld = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16
            )
            atom_ldt = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16
            )
            cp_Q = cute.make_tiled_copy_A(atom_ld, tiled_mma).get_slice(tg)
            cp_K = cute.make_tiled_copy_B(atom_ld, tiled_mma).get_slice(tg)
            cp_V = cute.make_tiled_copy_B(atom_ldt, tiled_mma).get_slice(tg)
            tSsQ = cp_Q.partition_S(sQ)
            tSrQ_v = cp_Q.retile(tSrQ)
            acc_S = cute.make_rmem_tensor(thr_mma.partition_shape_C((ROWS_C, GK)), Float32)
            C_mn = _mn_view(thr_mma.partition_C(cute.make_identity_tensor((ROWS_C, GK))))
            S_mn = _mn_view(acc_S)
            O_mn = _mn_view(acc_O)
            nr = cute.size(S_mn, mode=[0])
            ncol = cute.size(S_mn, mode=[1])
            m_row = cute.make_rmem_tensor((nr,), Float32)  # row max of this key group (-inf: none)
            l_row = cute.make_rmem_tensor((nr,), Float32)

            # this key group's tile of K / V
            sKt = sK[None, None, kg]
            sVt = cute.composition(sV[None, None, kg], cute.make_layout((HD, GK), stride=(GK, 1)))
            tSrK = thr_mma.make_fragment_B(thr_mma.partition_B(sKt))
            tOrVt = thr_mma.make_fragment_B(thr_mma.partition_B(sVt))
            tSsK = cp_K.partition_S(sKt)
            tSrK_v = cp_K.retile(tSrK)
            tOsV = cp_V.partition_S(sVt)
            tOrV_v = cp_V.retile(tOrVt)

            # ---- S = Q K^T once every thread's K copies have landed ----
            cute.arch.cp_async_wait_group(1)
            cute.arch.barrier(barrier_id=1, number_of_threads=NTHR)
            acc_S.fill(0.0)
            for k in cutlass.range_constexpr(cute.size(tSsQ.shape[2])):
                cute.copy(cp_Q, tSsQ[None, None, k], tSrQ_v[None, None, k])
                cute.copy(cp_K, tSsK[None, None, k], tSrK_v[None, None, k])
                cute.gemm(tiled_mma, acc_S, tSrQ[None, None, k], tSrK[None, None, k], acc_S)

            # ---- one-shot softmax over the tile (base 2, fp32); only the window-start CTA masks ----
            if needs_mask:
                for r in cutlass.range_constexpr(nr):
                    first_ok = L - SPAN + C_mn[r, 0][0] % 8  # row i sees keys >= L - 8 + i - 2047
                    thr = (first_ok if first_ok > lo else lo) - kbase - kg * GK
                    for c in cutlass.range_constexpr(ncol):
                        v = S_mn[r, c] * Float32(SCALE_LOG2)
                        S_mn[r, c] = v if C_mn[0, c][1] >= thr else -Float32.inf
            else:
                for r in cutlass.range_constexpr(nr):
                    for c in cutlass.range_constexpr(ncol):
                        S_mn[r, c] = S_mn[r, c] * Float32(SCALE_LOG2)
            for r in cutlass.range_constexpr(nr):
                svals = []
                for c in cutlass.range_constexpr(ncol):
                    svals.append(S_mn[r, c])
                mx = _quad(_tree(svals, cute.arch.fmax), lambda x, y: cute.arch.fmax(x, y))
                m_use = Float32(0.0) if mx == -Float32.inf else mx  # a row without keys: exp2 -> 0
                pvals = []
                for c in cutlass.range_constexpr(ncol):
                    pv = ex2(S_mn[r, c] - m_use)
                    S_mn[r, c] = pv
                    pvals.append(pv)
                l_row[r] = _quad(_tree(pvals, lambda x, y: x + y), lambda x, y: x + y)
                m_row[r] = mx

            # ---- O = P V (P rounded to bf16) once every thread's V copies have landed ----
            rP = cute.make_fragment_like(acc_S, BFloat16)
            rP.store(acc_S.load().to(BFloat16))
            rPd = cute.logical_divide(rP.layout, (None, None, 2))
            rP_view = cute.make_layout(
                ((rPd.shape[0], rPd.shape[2][0]), rPd.shape[1], rPd.shape[2][1]),
                stride=((rPd.stride[0], rPd.stride[2][0]), rPd.stride[1], rPd.stride[2][1]),
            )
            tOrP = cute.make_tensor(rP.iterator, rP_view)
            cute.arch.cp_async_wait_group(0)
            cute.arch.barrier(barrier_id=2, number_of_threads=NTHR)
            for k in cutlass.range_constexpr(cute.size(tOrP.shape[2])):
                cute.copy(cp_V, tOsV[None, None, k], tOrV_v[None, None, k])
                cute.gemm(tiled_mma, acc_O, tOrP[None, None, k], tOrVt[None, None, k], acc_O)

            O_mn = _mn_view(acc_O)
            OC_mn = _mn_view(thr_mma.partition_C(cute.make_identity_tensor((ROWS_C, HD))))
            tCsS = thr_mma.partition_C(
                cute.make_tensor(sStage.iterator, cute.make_layout((ROWS_C, HD), stride=(OP, 1)))
            )
            if True:
                # ---- this CTA's partial: o = acc / l, lse = m + log2(l) -> the rows' owners ----
                # each warp stages its own 16 rows (LSE in column 128) and sends them with one
                # bulk copy per owner (RPC rows each)
                warp_id = tidx // 32
                for r in cutlass.range_constexpr(nr):
                    R = OC_mn[r, 0][0]
                    lsum = l_row[r]
                    has = lsum > Float32(0.0)
                    inv = cute.arch.rcp_approx(lsum) if has else Float32(0.0)
                    for c in cutlass.range_constexpr(cute.size(O_mn, mode=[1])):
                        O_mn[r, c] = O_mn[r, c] * inv
                    if lane % 4 == 0:
                        m_use = Float32(0.0) if m_row[r] == -Float32.inf else m_row[r]
                        sStage[R, HD] = (m_use + lg2(lsum)) if has else -Float32.inf
                tCsS.store(acc_O.load())
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp()
                # wait for the start-of-kernel cluster arrive (every peer is running)
                cute.arch.cluster_wait()
                if lane < 16 // RPC:
                    owner = (warp_id % NRT) * (16 // RPC) + lane
                    if owner != rank:
                        src = sStage.iterator.toint() + (owner * RPC * OP) * 4
                        dst = mapa_u32(sRecv.iterator.toint() + (rank * RPC * OP) * 4, owner)
                        bulk_s2cluster(dst, src, RPC * OP * 4, mapa_u32(mbar.toint(), owner))
                # this CTA's own rows go to its own receive slot by a local copy (same row offsets)
                if warp_id == (rank * RPC) // 16:
                    own_n = RPC * OP // 4
                    for i in cutlass.range_constexpr((own_n + 31) // 32):
                        e = lane + 32 * i
                        if e < own_n:
                            v4 = cute.make_tensor(
                                sStage.iterator + rank * RPC * OP + e * 4, cute.make_layout((4,))
                            )
                            d4 = cute.make_tensor(
                                sRecv.iterator + rank * RPC * OP + e * 4, cute.make_layout((4,))
                            )
                            d4.store(v4.load())
                cute.arch.barrier(barrier_id=4, number_of_threads=TPG)

        # ---- owner: merge the 16 CTA partials of its RPC rows (fp32, LSE weights) ----
        if tidx < RPC * 32:
            cute.arch.mbarrier_wait(mbar, 0)
            # all of this CTA's incoming rows have landed (so every bulk copy into it is done)
            cute.arch.cluster_arrive_relaxed()
            q = tidx // 32
            cg = tidx % 32
            lmax = -Float32.inf
            for s in cutlass.range_constexpr(CL):
                lmax = cute.arch.fmax(lmax, sRecv[s * RPC + q, HD])
            lmax = Float32(0.0) if lmax == -Float32.inf else lmax
            accv = cute.make_rmem_tensor((4,), Float32)
            accv.fill(0.0)
            wsum = Float32(0.0)
            for s in cutlass.range_constexpr(CL):
                w = ex2(sRecv[s * RPC + q, HD] - lmax)
                wsum = wsum + w
                o_src = cute.local_tile(sRecv[s * RPC + q, None], (4,), (cg,))
                accv.store(accv.load() + o_src.load() * w)
            rden = cute.arch.rcp_approx(wsum if wsum > Float32(0.0) else Float32(1.0))
            Ro = hg * ROWS_C + rank * RPC + q
            o_dst = cute.local_tile(mOut[b, Ro % 8, Ro // 8, None], (4,), (cg,))
            res = cute.make_rmem_tensor((4,), Float32)
            for e in cutlass.range_constexpr(4):
                res[e] = accv[e] * rden
            o_dst.store(res.load().to(BFloat16))
            # no CTA may exit while a peer's bulk copy may still read its staging tile
            cute.arch.cluster_wait()
        else:
            cute.arch.cluster_arrive_relaxed()


@cute.jit
def _launch(mQKV, mPool, mPT, mCB, mSeq, mOut, stream, HS: cutlass.Constexpr):
    hs, kh, gk = CFG[HS]
    rows_c = ROWS // hs
    atom = cute.make_composed_layout(
        cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1))
    )
    sQ_layout = cute.tile_to_shape(atom, (rows_c, HD), (0, 1))
    sKV_layout = cute.tile_to_shape(atom, (gk, HD, kh), (0, 1, 2))
    sV_layout = cute.tile_to_shape(atom, (gk * kh, HD), (0, 1)) if kh == 2 else sKV_layout
    tiled_mma = cute.make_tiled_mma(
        warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
        (rows_c // 16, 1, 1),
        permutation_mnk=(rows_c, 16, 16),
    )

    @cute.struct
    class SharedStorage:
        sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sQ_layout)], 1024]
        sK: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sKV_layout)], 1024]
        sV: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(sKV_layout)], 1024]
        sRecv: cute.struct.Align[cute.struct.MemRange[Float32, rows_c * OP], 128]
        sML: cute.struct.Align[cute.struct.MemRange[Float32, 2 * rows_c], 16]
        sMX: cute.struct.Align[cute.struct.MemRange[Float32, 2 * rows_c], 16]
        mbar: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 8]

    nb = cute.size(mSeq.shape[0])
    _attn_kernel(
        mQKV,
        mPool,
        mPT,
        mCB,
        mSeq,
        mOut,
        sQ_layout,
        sKV_layout,
        sV_layout,
        tiled_mma,
        SharedStorage,
        hs,
        kh,
        gk,
    ).launch(
        grid=[CL, nb * hs, 1],
        block=[NTHR, 1, 1],
        cluster=[CL, 1, 1],
        smem=SharedStorage.size_in_bytes(),
        stream=stream,
        use_pdl=True,
        # two head-group CTAs fit an SM (<= 128 registers, ~108 KB shared memory), so 16-CTA
        # clusters can pack and 8 of them are co-resident
        min_blocks_per_mp=2 if hs == 2 else 1,
        preferred_smem_carveout=100,
    )


_compiled = {}


def _compile(hs):
    nr = cute.sym_int32()
    npg = cute.sym_int32()
    nb = cute.sym_int32()
    mpg = cute.sym_int32()
    pts = cute.sym_int32()
    ntr = cute.sym_int32()  # page-table rows (KV-manager slots), independent of the batch
    f = cute.runtime.make_fake_tensor
    return cute.compile(
        _launch,
        f(BFloat16, (nr, QS), (QS, 1), assumed_align=16),
        f(BFloat16, (npg, 2, 1, PG, HD), (PAGE_ELEMS, KV_ELEMS, KV_ELEMS, HD, 1), assumed_align=16),
        f(Int32, (ntr, mpg), (pts, 1), assumed_align=4),
        f(Int32, (nb,), (1,), assumed_align=4),
        f(Int32, (nb,), (1,), assumed_align=4),
        f(BFloat16, (nb, M, 8, HD), (M * 8 * HD, 8 * HD, HD, 1), assumed_align=16),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        hs,
        options="--enable-tvm-ffi",
    )


#: Two clusters per request (half the rows each) while all of them can be co-resident (two
#: head-group CTAs per SM); one cluster per request beyond that.
MAX_SPLIT_BATCH = 4


def run(qkv, kv_pool, page_table, cache_batch_idx, seqlens, out):
    hs = 2 if seqlens.shape[0] <= MAX_SPLIT_BATCH else 1
    fn = _compiled.get(hs)
    if fn is None:
        fn = _compiled[hs] = _compile(hs)
    fn(qkv, kv_pool, page_table, cache_batch_idx, seqlens, out)


# ======================================================================================================================
# Integration (everything above this line is the original kernel module, unchanged). Below: the cp.async shim,
# eligibility, the views the kernel takes, compile on eager.
# ======================================================================================================================
KF_HEAD_BYTES = 32445
KF_HEAD_MD5 = "5ef0ba70a55152f498dac877b006af77"
SHIM_USED = False


def _install_cp_async_shim():
    """cute.arch.cp_async_shared_global as inline PTX if this CuTe DSL lacks it (a load; no arithmetic)."""
    global SHIM_USED
    if hasattr(cute.arch, "cp_async_shared_global"):
        return

    @dsl_user_op
    def _cp16(dst, src, sz, *, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [
                Int32(dst).ir_value(loc=loc, ip=ip),
                Int64(src).ir_value(loc=loc, ip=ip),
                Int32(sz).ir_value(loc=loc, ip=ip),
            ],
            "cp.async.cg.shared.global [$0], [$1], 16, $2;",
            "r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )

    def cp_async_shared_global(dst, src, nbytes, mode="cg", cp_size=None, **kw):
        assert int(nbytes) == 16 and mode == "cg"
        _cp16(dst.toint(), src.toint(), cp_size if cp_size is not None else Int32(16))

    cute.arch.cp_async_shared_global = cp_async_shared_global
    SHIM_USED = True


_install_cp_async_shim()


def ineligible(
    q, k_cache, v_cache, cache_seqlens, cache_batch_idx, window_size, k_new, v_new, page_table
):
    """None if the kernel takes this block decode call, else why (its fixed geometry and the views it rebuilds)."""
    if tuple(window_size) != (WL, WL):
        return f"window {tuple(window_size)} (the KF window kernel takes ({WL}, {WL}))"
    if q.dim() != 4 or tuple(q.shape[1:]) != (M, 8, HD) or q.dtype != torch.bfloat16:
        return f"q {tuple(q.shape)} {q.dtype} (the KF window kernel takes [B, 8, 8, 128] bf16)"
    for name, t in (("cache_seqlens", cache_seqlens), ("cache_batch_idx", cache_batch_idx)):
        if (
            t is None
            or t.dtype != torch.int32
            or t.dim() != 1
            or t.shape[0] != q.shape[0]
            or t.stride(0) != 1
        ):
            return f"{name} is not a contiguous int32 [B] vector"
    if q.data_ptr() % 16 or k_cache.data_ptr() % 16:
        return "q / pool not 16-byte aligned"
    if (
        page_table is None
        or page_table.dtype != torch.int32
        or page_table.dim() != 2
        or page_table.stride(1) != 1
    ):
        return "no int32 [rows, pages] page table"
    if k_new is None or v_new is None:
        return "no k_new / v_new (the append)"
    e = q.element_size()
    if q.stride() != (M * QS, QS, HD, 1) or k_new.stride(0) != QS or v_new.stride(0) != QS:
        return "q / k_new / v_new are not the [rows, 1280] qkv rows"
    if (
        k_new.data_ptr() != q.data_ptr() + 8 * HD * e
        or v_new.data_ptr() != q.data_ptr() + 9 * HD * e
    ):
        return "k_new / v_new do not follow q in the qkv rows"
    if (
        k_cache.dtype != torch.bfloat16
        or k_cache.dim() != 4
        or tuple(k_cache.shape[1:]) != (PG, 1, HD)
    ):
        return f"cache {tuple(k_cache.shape)} {k_cache.dtype} (the KF window kernel takes bf16 [pages, 32, 1, 128])"
    if k_cache.stride() != (PAGE_ELEMS, HD, KV_ELEMS, 1) or v_cache.stride() != k_cache.stride():
        return "caches are not the K / V planes of an HND pool"
    if v_cache.data_ptr() != k_cache.data_ptr() + KV_ELEMS * e:
        return "V plane does not follow the K plane"
    return None


def compiled():
    return 1 in _compiled and 2 in _compiled


def compile_all():
    for hs in (1, 2):
        if hs not in _compiled:
            _compiled[hs] = _compile(hs)


def kf_window_attention(q, k_cache, v_cache, cache_seqlens, cache_batch_idx, page_table):
    """The kernel on the block decode's arguments (eligibility checked by the caller): out [B, 8, 8, 128]."""
    rows = q.shape[0] * M
    qkv = torch.as_strided(q, (rows, QS), (QS, 1))
    pool = torch.as_strided(
        k_cache, (k_cache.shape[0], 2, 1, PG, HD), (PAGE_ELEMS, KV_ELEMS, KV_ELEMS, HD, 1)
    )
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    run(qkv, pool, page_table, cache_batch_idx, cache_seqlens, out)
    return out
