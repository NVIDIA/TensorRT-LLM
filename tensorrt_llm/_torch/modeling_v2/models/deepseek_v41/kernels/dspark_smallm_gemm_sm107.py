# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 small-M grouped BF16 GEMM ``y[M, G*N] = x[M, G*K] @ w[G*N, K]^T``: an M group (<= 256 rows) per 2-CTA tile,
ascending K from a cleared FP32 accumulator and one RNE rounding, so the bits equal ``F.linear``'s."""

from __future__ import annotations

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.common import OperandMajorMode
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import SmemAllocator

from tensorrt_llm._torch.attention.kernels.blackwell.sparse_mla.kernel import (
    _asm,
    _tma_desc,
    tcgen05_after_thread_sync,
    tcgen05_before_thread_sync,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.kernels._ptx import (
    _fence_proxy_async_smem,
    _sts_v4,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
    mbar_wait,
    tmem_wait_ld,
)

_EVICT_FIRST = (
    0x12F0000000000000  # L2 cache-policy word: evict_first (as the W2G kernel's base stream)
)
_EVICT_LAST = 0x14F0000000000000


@dsl_user_op
def _tma3_2cta(atom, dst, mbar, c0, c1, c2, policy: Int64, *, loc=None, ip=None):
    """One 3D TMA box (``kbs`` K blocks of a K-major tile) into this CTA's shared memory, completing on ``mbar``
    (the pair leader's barrier, shared::cluster), with an L2 cache-policy hint; coordinates in descriptor order."""
    _asm(
        [
            Int32(dst).ir_value(loc=loc, ip=ip),
            _tma_desc(atom, loc, ip),
            Int32(mbar).ir_value(loc=loc, ip=ip),
            Int32(c0).ir_value(loc=loc, ip=ip),
            Int32(c1).ir_value(loc=loc, ip=ip),
            Int32(c2).ir_value(loc=loc, ip=ip),
            Int64(policy).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
        " [$0], [$1, {$3, $4, $5}], [$2], $6;",
        "r, l, r, r, r, r, l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _commit_2cta_mcast(mbar_addr: Int32, mask_u16: Int32, *, loc=None, ip=None):
    _asm(
        [Int32(mbar_addr).ir_value(loc=loc, ip=ip), Int32(mask_u16).ir_value(loc=loc, ip=ip)],
        "{\n.reg .b16 m;\ncvt.u16.u32 m, $1;\n"
        "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [$0], m;\n}",
        "r, r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mapa(smem_addr: Int32, cta_rank: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            [Int32(smem_addr).ir_value(loc=loc, ip=ip), Int32(cta_rank).ir_value(loc=loc, ip=ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r, r, r",
            result=T.i32(),
            loc=loc,
            ip=ip,
            pure=True,
        )
    )


@dsl_user_op
def _tmem_ld8(taddr: Int32, *, loc=None, ip=None):
    i32 = T.i32()
    regs = ", ".join(f"${k}" for k in range(8))
    res = _asm(
        [Int32(taddr).ir_value(loc=loc, ip=ip)],
        f"tcgen05.ld.sync.aligned.32x32b.x8.b32 {{{regs}}}, [$8];",
        ",".join(["=r"] * 8 + ["r"]),
        result=llvm.StructType.get_literal([i32] * 8),
        loc=loc,
        ip=ip,
    )
    return [Uint32(llvm.extractvalue(i32, res, [k], loc=loc, ip=ip)) for k in range(8)]


@dsl_user_op
def _bf16x2(lo: Uint32, hi: Uint32, *, loc=None, ip=None) -> Uint32:
    """Two FP32 accumulator words (bit patterns) rounded to nearest-even BF16, ``lo`` in the low half."""
    return Uint32(
        _asm(
            [Uint32(lo).ir_value(loc=loc, ip=ip), Uint32(hi).ir_value(loc=loc, ip=ip)],
            "{\n.reg .f32 a, b;\nmov.b32 a, $1;\nmov.b32 b, $2;\ncvt.rn.bf16x2.f32 $0, b, a;\n}",
            "=r, r, r",
            result=T.i32(),
            loc=loc,
            ip=ip,
            pure=True,
        )
    )


@dsl_user_op
def _tma_store2(atom, src: Int32, col, row, *, loc=None, ip=None):
    _asm(
        [
            _tma_desc(atom, loc, ip),
            Int32(src).ir_value(loc=loc, ip=ip),
            Int32(col).ir_value(loc=loc, ip=ip),
            Int32(row).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [$0, {$2, $3}], [$1];",
        "l, r, r, r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bulk_commit_wait(*, loc=None, ip=None):
    _asm([], "cp.async.bulk.commit_group;\ncp.async.bulk.wait_group.read 0;", "", loc=loc, ip=ip)


class Sm107SmallMBf16Gemm:
    """A CTA pair owns ``n_sub * n_subt`` weight rows of one group (UMMA N ``n_sub``, ``n_sub * n_subt <= 512`` TMEM
    columns); TMEM columns are a fixed permutation of the weight rows, each output one ascending-K dot product."""

    def __init__(
        self,
        k: int,
        n_sub: int,
        n_subt: int,
        stages: int,
        groups: int = 1,
        use_pdl: bool = True,
        kbs: int = 1,
    ):
        assert k % (64 * kbs) == 0 and k >= 64
        assert n_sub % 16 == 0 and 16 <= n_sub <= 256 and (n_sub // 2) % 8 == 0
        assert n_sub * n_subt <= 512 and n_subt >= 1 and n_sub * n_subt // 2 <= 256
        self.k = k
        self.kbs = kbs
        self.kb = k // (64 * kbs)  # pipeline iterations
        self.n_sub = n_sub
        self.n_subt = n_subt
        self.n_pair = n_sub * n_subt
        self.groups = groups
        self.stages = stages
        self.use_pdl = use_pdl
        # the weights of these stages go before the PDL wait
        self.pre_pdl = min(stages, self.kb)
        # output blocks: 64 columns (SW128 staging) when the pair width allows, else 16 (unswizzled)
        self.bw = 64 if self.n_pair % 64 == 0 else 16
        self.nblk = self.n_pair // self.bw
        cols = 32
        while cols < self.n_pair:
            cols *= 2
        self.tmem_cols = cols
        self.a_bytes = 128 * 64 * 2 * kbs  # one stage of this CTA's token rows
        self.b_bytes = (self.n_pair // 2) * 64 * 2 * kbs  # one stage of this CTA's weight half
        self.stage_bytes = self.a_bytes + self.b_bytes
        assert stages * (self.a_bytes + self.b_bytes) + 2048 <= 232448, "shared memory"
        # the BF16 tile [128 rows x n_pair cols] staged in the (then idle) pipeline buffers
        assert 128 * self.n_pair * 2 <= stages * (self.a_bytes + self.b_bytes)
        # warps 0-3: epilogue; 4: TMA; 5: MMA
        self.tma_warp = 4
        self.mma_warp = 5
        # epilogue plan: the (block, 8-col chunk, TMEM column) list in order
        half, hp = n_sub // 2, self.n_pair // 2
        self.epi_plan = []
        for b in range(self.nblk):
            for g8 in range(self.bw // 8):
                g = b * self.bw + g8 * 8
                if g < hp:
                    j, c = g // half, g % half
                else:
                    j, c = (g - hp) // half, half + (g - hp) % half
                self.epi_plan.append((b, g8, j * n_sub + c))
        self.threads = 32 * 6

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        y_ptr: cute.Pointer,
        M: Int32,
        N: Int32,
        ldx: Int32,
        ldy: Int32,
        pairs: Int32,
        stream: cuda_drv.CUstream,
    ):
        kbt = self.groups * self.k // 64
        hp = self.n_pair // 2
        # 3D views (64-wide K block, rows, K blocks): one box per operand per stage; coordinates (0, row, k-block)
        x_ten = cute.make_tensor(x_ptr, cute.make_layout((M, 64, kbt), stride=(ldx, 1, 64)))
        w_ten = cute.make_tensor(
            w_ptr, cute.make_layout((self.groups * N, 64, self.k // 64), stride=(self.k, 1, 64))
        )
        k128 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, BFloat16)
        a_box = cute.tile_to_shape(k128, (128, 64, self.kbs), (0, 1, 2))
        b_box = cute.tile_to_shape(k128, (hp, 64, self.kbs), (0, 1, 2))
        a_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), x_ten, a_box, (128, 64, self.kbs)
        )
        b_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), w_ten, b_box, (hp, 64, self.kbs)
        )
        mma = utils.sm100.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.TWO,
            (256, self.n_sub),
        )
        y_ten = cute.make_tensor(y_ptr, cute.make_layout((M, self.groups * N), stride=(ldy, 1)))
        if cutlass.const_expr(self.bw == 64):
            y_box = cute.tile_to_shape(k128, (32, 64), (0, 1))
        else:
            y_box = cute.make_layout((32, 16), stride=(16, 1))
        y_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), y_ten, y_box, (32, self.bw)
        )
        m_groups = (M + 255) // 256
        self.kernel(a_atom, b_atom, y_atom, mma, N, pairs).launch(
            grid=[2, pairs * self.groups, m_groups],
            block=[self.threads, 1, 1],
            cluster=[2, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        a_atom: cute.CopyAtom,
        b_atom: cute.CopyAtom,
        y_atom: cute.CopyAtom,
        mma: cute.TiledMma,
        N: Int32,
        pairs: Int32,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        _, by, bz = cute.arch.block_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        is_leader = rank == 0
        grp = by // pairs
        n0 = (by - grp * pairs) * self.n_pair  # first weight row of this pair within its group
        m0 = bz * 256 + rank * 128  # first token row of this CTA

        S = self.stages
        IT = self.kb
        KBS = self.kbs
        NSUBT = self.n_subt
        NSUB = self.n_sub
        HALF = self.n_sub // 2
        HP = self.n_pair // 2
        FULL = 0
        EMPTY = S
        ACC = 2 * S
        NUM_BARS = 2 * S + 1
        TMA_WARP = self.tma_warp
        MMA_WARP = self.mma_warp

        smem = SmemAllocator()
        bars = smem.allocate_array(Int64, NUM_BARS, byte_alignment=8)
        tmem_holder = smem.allocate_array(Int32, 1, byte_alignment=4)
        k128 = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, BFloat16)
        # A: S * KBS slabs of 128 rows; B: S * KBS slabs of HP rows = NSUBT sub-slabs of HALF rows each
        a_layout = cute.tile_to_shape(k128, (128, 64, S * KBS), (0, 1, 2))
        b_layout = cute.tile_to_shape(k128, (HALF, 64, S * KBS * NSUBT), (0, 1, 2))
        sA = smem.allocate_tensor(BFloat16, a_layout.outer, 1024, a_layout.inner)
        sB = smem.allocate_tensor(BFloat16, b_layout.outer, 1024, b_layout.inner)

        if warp == 0:
            if lane == 0:
                for s in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(bars + FULL + s, 1)
                    cute.arch.mbarrier_init(bars + EMPTY + s, 1)
                cute.arch.mbarrier_init(bars + ACC, 1)
                cute.arch.mbarrier_init_fence()
        if warp == MMA_WARP:
            cute.arch.alloc_tmem(self.tmem_cols, tmem_holder, is_two_cta=True)
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=True)
            tcgen05_before_thread_sync()
        if (warp == TMA_WARP) & (lane == 0):
            cpasync.prefetch_descriptor(a_atom)
            cpasync.prefetch_descriptor(b_atom)
            cpasync.prefetch_descriptor(y_atom)
        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()
        tcgen05_after_thread_sync()

        tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_holder)
        tmem_base = cute.make_tensor(tmem_holder, cute.make_layout(1))[0]
        thr_mma = mma.get_slice(rank)
        tCrA = mma.make_fragment_A(thr_mma.partition_A(sA))
        tCrB = mma.make_fragment_B(thr_mma.partition_B(sB))
        tC_layout = mma.make_fragment_C(mma.partition_shape_C((256, NSUB))).layout

        if warp == TMA_WARP:
            if lane == 0:
                a_base = sA.iterator.toint()
                b_base = sB.iterator.toint()
                b_row = grp * N + n0 + rank * HP
                a_kb0 = grp * (self.k // 64)
                wpol = Int64(_EVICT_FIRST)
                xpol = Int64(_EVICT_LAST)
                # weights of the first stages: independent of the predecessor, issued before the PDL wait
                for it in cutlass.range_constexpr(self.pre_pdl):
                    full = _mapa((bars + FULL + it).toint(), Int32(0))
                    if is_leader:
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bars + FULL + it, 2 * self.stage_bytes
                        )
                    _tma3_2cta(
                        b_atom,
                        b_base + it * self.b_bytes,
                        full,
                        Int32(0),
                        b_row,
                        Int32(it * KBS),
                        wpol,
                    )
                if cutlass.const_expr(self.use_pdl):
                    griddepcontrol_wait()
                for it in cutlass.range_constexpr(self.pre_pdl):
                    full = _mapa((bars + FULL + it).toint(), Int32(0))
                    _tma3_2cta(
                        a_atom,
                        a_base + it * self.a_bytes,
                        full,
                        Int32(0),
                        m0,
                        a_kb0 + it * KBS,
                        xpol,
                    )
                for it in cutlass.range(self.pre_pdl, IT, unroll=1):
                    s = it % S
                    if it >= S:
                        mbar_wait((bars + EMPTY + s).toint(), (it // S - 1) & 1)
                    full = _mapa((bars + FULL + s).toint(), Int32(0))
                    if is_leader:
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            bars + FULL + s, 2 * self.stage_bytes
                        )
                    _tma3_2cta(
                        b_atom, b_base + s * self.b_bytes, full, Int32(0), b_row, it * KBS, wpol
                    )
                    _tma3_2cta(
                        a_atom,
                        a_base + s * self.a_bytes,
                        full,
                        Int32(0),
                        m0,
                        a_kb0 + it * KBS,
                        xpol,
                    )
            if cutlass.const_expr(self.use_pdl):
                griddepcontrol_launch_dependents()
        elif warp == MMA_WARP:
            if is_leader:
                # stage 0 clears every accumulator; then ascending K, 16 per UMMA, into the same FP32 accumulators
                mbar_wait((bars + FULL).toint(), 0)
                tcgen05_after_thread_sync()
                for j in cutlass.range_constexpr(NSUBT):
                    tC = cute.make_tensor(tmem_ptr + j * NSUB, tC_layout)
                    mma.set(tcgen05.Field.ACCUMULATE, False)
                    for kb in cutlass.range_constexpr(KBS):
                        for kk in cutlass.range_constexpr(4):
                            cute.gemm(
                                mma,
                                tC,
                                tCrA[None, None, kk, kb],
                                tCrB[None, None, kk, kb * NSUBT + j],
                                tC,
                            )
                            mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    _commit_2cta_mcast((bars + EMPTY).toint(), Int32(0x3))
                for it in cutlass.range(1, IT, unroll=1):
                    s = it % S
                    mbar_wait((bars + FULL + s).toint(), (it // S) & 1)
                    tcgen05_after_thread_sync()
                    for j in cutlass.range_constexpr(NSUBT):
                        tC = cute.make_tensor(tmem_ptr + j * NSUB, tC_layout)
                        for kb in cutlass.range_constexpr(KBS):
                            for kk in cutlass.range_constexpr(4):
                                cute.gemm(
                                    mma,
                                    tC,
                                    tCrA[None, None, kk, s * KBS + kb],
                                    tCrB[None, None, kk, (s * KBS + kb) * NSUBT + j],
                                    tC,
                                )
                    with cute.arch.elect_one():
                        _commit_2cta_mcast((bars + EMPTY + s).toint(), Int32(0x3))
                with cute.arch.elect_one():
                    _commit_2cta_mcast((bars + ACC).toint(), Int32(0x3))
            if cutlass.const_expr(self.use_pdl):
                griddepcontrol_launch_dependents()
        else:
            # epilogue warp w: TMEM lanes w * 32 + lane, every output block
            quarter = warp % 4
            if cutlass.const_expr(self.use_pdl):
                griddepcontrol_wait()
            mbar_wait((bars + ACC).toint(), 0)
            tcgen05_after_thread_sync()
            if cutlass.const_expr(self.use_pdl):
                griddepcontrol_launch_dependents()
            lane_addr = (quarter * 32) << 16
            col_g = grp * N
            BW = self.bw
            BLK_BYTES = 32 * BW * 2
            # staging: [quarter][block] 32 rows x BW cols, at sA (idle after the mainloop)
            stage_q = sA.iterator.toint() + quarter * (self.nblk * BLK_BYTES)
            r8 = lane % 8
            if cutlass.const_expr(BW == 64):
                srow = stage_q + (lane // 8) * 1024 + r8 * 128
            else:
                srow = stage_q + lane * 32
            plan = self.epi_plan
            for c0 in cutlass.range_constexpr(0, len(plan), 4):
                nb = min(4, len(plan) - c0)
                vals = []
                for ci in cutlass.range_constexpr(nb):
                    vals.append(_tmem_ld8(tmem_base + lane_addr + plan[c0 + ci][2]))
                tmem_wait_ld()
                for ci in cutlass.range_constexpr(nb):
                    b = plan[c0 + ci][0]
                    g8 = plan[c0 + ci][1]
                    v = vals[ci]
                    w0 = _bf16x2(v[0], v[1])
                    w1 = _bf16x2(v[2], v[3])
                    w2 = _bf16x2(v[4], v[5])
                    w3 = _bf16x2(v[6], v[7])
                    if cutlass.const_expr(BW == 64):
                        _sts_v4(srow + b * BLK_BYTES + ((g8 ^ r8) * 16), w0, w1, w2, w3)
                    else:
                        _sts_v4(srow + b * BLK_BYTES + g8 * 16, w0, w1, w2, w3)
            _fence_proxy_async_smem()
            cute.arch.sync_warp()
            if lane == 0:
                for b in cutlass.range_constexpr(self.nblk):
                    if n0 + b * BW < N:
                        _tma_store2(
                            y_atom,
                            stage_q + b * BLK_BYTES,
                            col_g + n0 + b * BW,
                            m0 + quarter * 32,
                        )
                _bulk_commit_wait()
            tcgen05_before_thread_sync()

        cute.arch.cluster_arrive_relaxed()
        cute.arch.cluster_wait()
        if warp == MMA_WARP:
            tcgen05_after_thread_sync()
            cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols, is_two_cta=True)


Sm107SmallMBf16Gemm.kernel.set_name_prefix(
    Sm107SmallMBf16Gemm.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# ----------------------------------------------------------------------------------------------- torch launcher
#: Tuned configuration per projection shape ``(N per group, K, groups)``: (n_sub, n_subt, stages, kbs).
CONFIGS = {
    (32768, 1280, 1): (160, 2, 6, 1),  # the draft's wq_b: 103 pairs x 320 rows
    (1024, 4096, 8): (80, 1, 5, 2),  # the draft's grouped wo_a: 8 groups x 13 pairs x 80 rows
}
_COMPILED: dict = {}


def config_for(n: int, k: int, groups: int):
    return CONFIGS.get((n, k, groups))


def supported(x, weight, out, groups: int = 1) -> bool:
    """Whether the layouts fit: BF16 CUDA ``x [M <= 256, groups * K]`` and ``out [M, groups * N]`` with unit column
    stride and 8-element row multiples, contiguous ``weight [groups * N, K]``, 16-byte aligned, a configured shape."""
    import torch

    if not (x.is_cuda and weight.is_cuda and out.is_cuda):
        return False
    if not (x.dtype == weight.dtype == out.dtype == torch.bfloat16):
        return False
    if x.dim() != 2 or weight.dim() != 2 or out.dim() != 2:
        return False
    m, kk = x.shape
    if weight.shape[0] % groups or kk % groups:
        return False
    n, k = weight.shape[0] // groups, weight.shape[1]
    if kk != groups * k or out.shape != (m, groups * n) or config_for(n, k, groups) is None:
        return False
    return (
        0 < m <= 256
        and weight.is_contiguous()
        and x.stride(1) == 1
        and out.stride(1) == 1
        and x.stride(0) % 8 == 0
        and out.stride(0) % 8 == 0
        and all(t.data_ptr() % 16 == 0 for t in (x, weight, out))
    )


def smallm_gemm(x, weight, out, groups: int = 1) -> None:
    """``out[:, g*N:(g+1)*N] = x[:, g*K:(g+1)*K] @ weight[g*N:(g+1)*N].T`` per group g, bit-equal to ``F.linear``;
    compiled per configuration on the first eager call (a capture before it raises)."""
    import torch
    from cutlass.cute.runtime import make_ptr as _make_ptr

    from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL

    m = x.shape[0]
    n, k = weight.shape[0] // groups, weight.shape[1]
    ns, nt, st, kbs = config_for(n, k, groups)
    use_pdl = TRTLLM_ENABLE_PDL
    key = (n, k, groups, use_pdl)
    fn = _COMPILED.get(key)
    pairs = -(-n // (ns * nt))
    args = (
        _make_ptr(BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        _make_ptr(BFloat16, weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        _make_ptr(BFloat16, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        Int32(m),
        Int32(n),
        Int32(x.stride(0)),
        Int32(out.stride(0)),
        Int32(pairs),
        cuda_drv.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
    )
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("compile Sm107SmallMBf16Gemm before CUDA graph capture")
        kern = Sm107SmallMBf16Gemm(k, ns, nt, st, groups=groups, kbs=kbs, use_pdl=use_pdl)
        fn = cute.compile(kern, *args)
        _COMPILED[key] = fn
    fn(*args)
