# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MLA head BMMs (w_uk 64 x [K 192 -> N 512], w_uv 64 x [K 512 -> N 256]) for 33-96 token rows on a
weight-streaming swap-AB tcgen05 kernel designed from its speed-of-light budget.

``y[r, h, n] = bf16(sum_k x[r, h, k] * w[h, n, k])`` (token-major activations / outputs, as the MLA buffers are), FP32
accumulation in TMEM, one BF16 rounding, no K split (deterministic). Per head the weight is tiny (1.5-2 MB) and so is
the head's activation (rows x K), so the binding costs are latency: the kernel issues the CTA's **whole** weight slice
(T tiles x K) before ``griddepcontrol.wait`` (it streams while the PDL predecessor finishes), then one TMA barrier for
the head's activation slice (a 2D view of the token-major buffer: head h's K range is column chunks h * NK + kc), then
the MMAs and a direct BF16 store.

Grid: one CTA per T consecutive 128-row tiles of one head (heads x N / 128 / T CTAs).
"""

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op

from .stream_gemm import ptx


@dsl_user_op
def _sts_u16(addr, v, *, loc=None, ip=None):
    ptx._asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), cutlass.Uint32(v).ir_value(loc=loc, ip=ip)],
        "{\n.reg .b16 h;\ncvt.u16.u32 h, $1;\nst.shared.b16 [$0], h;\n}",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _copy16_s2g(saddr, gaddr, *, loc=None, ip=None):
    """16 bytes from shared to global (one ld.shared.v4 + st.global.v4)."""
    ptx._asm(
        None,
        [Int32(saddr).ir_value(loc=loc, ip=ip), Int64(gaddr).ir_value(loc=loc, ip=ip)],
        "{\n.reg .b32 a, b, c, d;\nld.shared.v4.b32 {a, b, c, d}, [$0];\nst.global.v4.b32 [$1], {a, b, c, d};\n}",
        "r,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts_e4m3_of_bf16(addr, x, *, loc=None, ip=None):
    """One byte e4m3(bf16(x)) into shared memory: x rounded to BF16 (nearest even), widened back exactly, then
    ``cvt.rn.satfinite.e4m3x2.f32`` (stream_gemm's ``st_global_e4m3_of_bf16`` arithmetic = quantCopy's unit-scale
    conversion of the stored BF16 value), so the byte equals the built-in RoPE kernel's q_nope byte."""
    ptx._asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Float32(x).ir_value(loc=loc, ip=ip)],
        "{\n.reg .b16 h, q;\n.reg .f32 f, z;\ncvt.rn.bf16.f32 h, $1;\ncvt.f32.bf16 f, h;\nmov.f32 z, 0f00000000;\n"
        "cvt.rn.satfinite.e4m3x2.f32 q, z, f;\nst.shared.b8 [$0], q;\n}",
        "r,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _copy16_s2g_e4m3(saddr, gaddr, *, loc=None, ip=None):
    """8 staged BF16 values (16 bytes of shared memory) to 8 e4m3 bytes in global memory: each BF16 widened exactly to
    FP32, then ``cvt.rn.satfinite.e4m3x2.f32`` pairwise (quantCopy's unit-scale conversion of the stored BF16)."""
    ptx._asm(
        None,
        [Int32(saddr).ir_value(loc=loc, ip=ip), Int64(gaddr).ir_value(loc=loc, ip=ip)],
        "{\n.reg .b32 a, b, c, d, f0, f1, f2, f3, f4, f5, f6, f7, w0, w1;\n.reg .b16 q0, q1, q2, q3;\n"
        "ld.shared.v4.b32 {a, b, c, d}, [$0];\n"
        "shl.b32 f0, a, 16;\nand.b32 f1, a, 0xffff0000;\nshl.b32 f2, b, 16;\nand.b32 f3, b, 0xffff0000;\n"
        "shl.b32 f4, c, 16;\nand.b32 f5, c, 0xffff0000;\nshl.b32 f6, d, 16;\nand.b32 f7, d, 0xffff0000;\n"
        "cvt.rn.satfinite.e4m3x2.f32 q0, f1, f0;\ncvt.rn.satfinite.e4m3x2.f32 q1, f3, f2;\n"
        "cvt.rn.satfinite.e4m3x2.f32 q2, f5, f4;\ncvt.rn.satfinite.e4m3x2.f32 q3, f7, f6;\n"
        "mov.b32 w0, {q0, q1};\nmov.b32 w1, {q2, q3};\nst.global.v2.b32 [$1], {w0, w1};\n}",
        "r,l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_proxy_async(*, loc=None, ip=None):
    ptx._asm(None, [], "fence.proxy.async.shared::cta;", "", loc=loc, ip=ip)


@dsl_user_op
def _bar_epi(*, loc=None, ip=None):
    ptx._asm(None, [], "bar.sync 1, 128;", "", loc=loc, ip=ip)


TILE_M = 128
KC = 64
EPI_WARPS = 4
MMA_WARP = 4
TMA_WARP = 5
NUM_THREADS = 192
L2_EVICT_FIRST = 0x12F0000000000000


class WsgBmmKernel:
    def __init__(
        self,
        heads: int,
        n: int,
        k: int,
        n_mma: int,
        tiles_per_cta: int,
        use_pdl: bool = True,
        xhs: int = 0,
        yhs: int = 0,
        fp8: bool = False,
    ):
        """xhs / yhs: the activation's / output's head stride in elements (default K / N: dense heads). fp8: also
        store e4m3(bf16(y)) at ``y8_addr`` + the same element offset (one byte per element; the MLA query buffer's
        q_nope rows have the same element strides as fused_q's)."""
        self.fp8 = fp8
        assert n % TILE_M == 0 and k % KC == 0 and n_mma % 16 == 0 and 16 <= n_mma <= 128
        self.heads, self.n, self.k, self.n_mma, self.T = heads, n, k, n_mma, tiles_per_cta
        self.xhs = xhs or k
        self.yhs = yhs or n
        assert self.xhs % KC == 0 and self.xhs >= k and self.yhs % 8 == 0 and self.yhs >= n
        self.tph = n // TILE_M
        assert self.tph % tiles_per_cta == 0
        self.cph = self.tph // tiles_per_cta
        self.nk = k // KC
        self.S = tiles_per_cta * self.nk  # the whole weight slice is resident
        self.use_pdl = use_pdl
        self.wbytes = TILE_M * KC * 2
        self.abytes = n_mma * KC * 2
        self.tmem_cols = 32
        while self.tmem_cols < tiles_per_cta * n_mma:
            self.tmem_cols *= 2
        assert self.tmem_cols <= 512

    @staticmethod
    def smem_bytes(n, k, n_mma, t):
        return t * (k // KC) * TILE_M * KC * 2 + (k // KC) * n_mma * KC * 2 + 2048

    def _setup(self):
        self.tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            (TILE_M, self.n_mma),
        )
        self.mma_tiler = (TILE_M, self.n_mma, KC)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (self.tiled_mma.thr_id.shape,)
        )
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, BFloat16, self.S
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, BFloat16, self.nk
        )

    @cute.jit
    def run(
        self,
        w_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        y_addr: Int64,
        y8_addr: Int64,
        rows: Int32,
        ldx: Int32,
        ldy: Int32,
        stream,
    ):
        """``w`` [heads * N, K] contiguous; ``x`` rows of ``heads * K`` (row stride ``ldx``); ``y`` rows of
        ``heads * N`` (row stride ``ldy``)."""
        self._setup()
        mW = cute.make_tensor(
            w_ptr, cute.make_ordered_layout((self.heads * self.n, self.k), order=(1, 0))
        )
        mX = cute.make_tensor(
            x_ptr, cute.make_layout((rows, self.heads * self.xhs), stride=(ldx, 1))
        )
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), self.tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), self.tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_w, tma_w = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mW, a_smem_layout, self.mma_tiler, self.tiled_mma, self.cluster_layout_vmnk.shape
        )
        tma_atom_x, tma_x = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mX, b_smem_layout, self.mma_tiler, self.tiled_mma, self.cluster_layout_vmnk.shape
        )

        @cute.struct
        class SharedStorage:
            full: cute.struct.MemRange[cutlass.Int64, self.S]
            xfull: cute.struct.MemRange[cutlass.Int64, self.nk]
            accf: cute.struct.MemRange[cutlass.Int64, self.T]
            tmem_holding: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(self.a_smem_layout_staged.outer)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(self.b_smem_layout_staged.outer)], 1024
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            self.tiled_mma,
            tma_atom_w,
            tma_w,
            tma_atom_x,
            tma_x,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            y_addr,
            y8_addr,
            rows,
            ldy,
        ).launch(
            grid=[self.heads * self.cph, 1, 1],
            block=[NUM_THREADS, 1, 1],
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_w: cute.CopyAtom,
        mW: cute.Tensor,
        tma_atom_x: cute.CopyAtom,
        mX: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        y_addr: Int64,
        y8_addr: Int64,
        rows: Int32,
        ldy: Int32,
    ):
        T, S, NK, n_mma = self.T, self.S, self.nk, self.n_mma
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bidx = Int32(bidx)
        head = bidx // Int32(self.cph)
        tt0 = (bidx - head * Int32(self.cph)) * Int32(T)  # first tile of this CTA within the head
        gtile0 = head * Int32(self.tph) + tt0  # its global weight tile

        if warp == TMA_WARP:
            cpasync.prefetch_descriptor(tma_atom_w)
            cpasync.prefetch_descriptor(tma_atom_x)
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        full = storage.full.data_ptr()
        xfull = storage.xfull.data_ptr()
        accf = storage.accf.data_ptr()
        if warp == MMA_WARP:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(full + s, 1)
                for kc in cutlass.range_constexpr(NK):
                    cute.arch.mbarrier_init(xfull + kc, 1)
                for t in cutlass.range_constexpr(T):
                    cute.arch.mbarrier_init(accf + t, 1)
        cute.arch.mbarrier_init_fence()
        if warp == 0:
            cute.arch.alloc_tmem(self.tmem_cols, storage.tmem_holding)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.sync_threads()

        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, T))
        tmem_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding
        )
        tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

        if warp == TMA_WARP:
            thr_mma = tiled_mma.get_slice(0)
            gW = cute.local_tile(mW, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
            gX = cute.local_tile(mX, cute.slice_(self.mma_tiler, (0, None, None)), (None, None))
            tWs, tWg = cpasync.tma_partition(
                tma_atom_w,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(thr_mma.partition_A(gW), 0, 3),
            )
            tXs, tXg = cpasync.tma_partition(
                tma_atom_x,
                0,
                cute.make_layout(1),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(thr_mma.partition_B(gX), 0, 3),
            )
            # The whole weight slice before the dependency wait (immutable data).
            for t in cutlass.range_constexpr(T):
                for kc in cutlass.range_constexpr(NK):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(full + (t * NK + kc), self.wbytes)
                    cute.copy(
                        tma_atom_w,
                        tWg[(None, gtile0 + Int32(t), kc)],
                        tWs[(None, t * NK + kc)],
                        tma_bar_ptr=full + (t * NK + kc),
                        cache_policy=Int64(L2_EVICT_FIRST),
                    )
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            for kc in cutlass.range_constexpr(NK):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(xfull + kc, self.abytes)
                cute.copy(
                    tma_atom_x,
                    tXg[(None, 0, head * Int32(self.xhs // KC) + Int32(kc))],
                    tXs[(None, kc)],
                    tma_bar_ptr=xfull + kc,
                )
            cute.arch.griddepcontrol_launch_dependents()

        if warp == MMA_WARP:
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            num_kphases = cute.size(tCrA, mode=[2])
            for t in cutlass.range_constexpr(T):
                tCtAcc = tCtAcc_base[(None, None, None, t)]
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kc in cutlass.range_constexpr(NK):
                    if cutlass.const_expr(t == 0):
                        cute.arch.mbarrier_wait(xfull + kc, 0)
                    cute.arch.mbarrier_wait(full + (t * NK + kc), 0)
                    for kp in cutlass.range_constexpr(num_kphases):
                        cute.gemm(
                            tiled_mma,
                            tCtAcc,
                            tCrA[(None, None, kp, t * NK + kc)],
                            tCrB[(None, None, kp, kc)],
                            tCtAcc,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(accf + t)

        if warp < EPI_WARPS:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            lane_off = (warp * Int32(32)) << 16
            for t in cutlass.range_constexpr(T):
                cute.arch.mbarrier_wait(accf + t, 0)
                ptx.tcgen05_fence_after()
                taddr = Int32(tCtAcc_base[(None, None, None, t)].iterator.toint()) + lane_off
                vals = ptx.tmem_ld_32x32b(taddr, n_mma)
                # Stage the tile as [row][128 columns] BF16 over this tile's consumed weight stages (the MMAs that read
                # them completed: accf), then write whole rows with 16-byte stores.
                stg = Int32(storage.sA.data_ptr().toint()) + Int32(t * NK * self.wbytes)
                _fence_proxy_async()
                for r in cutlass.range_constexpr(n_mma):
                    _sts_u16(
                        stg + Int32((r * TILE_M) * 2) + tidx * Int32(2), ptx.bf16_bits(vals[r])
                    )
                _bar_epi()
                col0 = head * Int32(self.yhs) + (tt0 + Int32(t)) * Int32(TILE_M)
                for i in cutlass.range_constexpr((n_mma * 16 + 127) // 128):
                    v = tidx + Int32(i * 128)
                    row = v // Int32(16)
                    seg = v - row * Int32(16)
                    if row < rows:
                        _copy16_s2g(
                            stg + (row * Int32(TILE_M) + seg * Int32(8)) * Int32(2),
                            y_addr + Int64(row * ldy + col0 + seg * Int32(8)) * Int64(2),
                        )
                        if cutlass.const_expr(self.fp8):
                            # The same 8 staged values as e4m3 bytes (8 bytes at the same element offset).
                            _copy16_s2g_e4m3(
                                stg + (row * Int32(TILE_M) + seg * Int32(8)) * Int32(2),
                                y8_addr + Int64(row * ldy + col0 + seg * Int32(8)),
                            )
            ptx.tcgen05_fence_before()

        cute.arch.sync_threads()
        if warp == 0:
            ptx.tcgen05_fence_after()
            cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)
