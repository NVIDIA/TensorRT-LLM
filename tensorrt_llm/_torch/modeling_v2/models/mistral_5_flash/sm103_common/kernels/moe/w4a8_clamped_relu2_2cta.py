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
"""SM103 CuTe-DSL 2-CTA cluster (``cta_group::2``) ungated W4A8 MXFP4 clamped-ReLU2 MoE kernel.

Runs one grouped GEMM (FC1 or FC2) per launch across clusters of two CTAs:

- One ``tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale`` per 32-deep K step computes a
  256-row weight m-pair x ``n_tile`` token rows (each CTA streams 128 weight rows via U4->U8
  TMA and gathers ``n_tile / 2`` token rows via ``cp.async``).
- Dynamic MMA N step ``_MMA_N_STEP = 32`` sizes each tile's MMA width to its valid rows rounded
  up to 32, avoiding wasted tensor-core work on partially filled tiles.
- **Direct zero-copy compatibility** with ML5's unshuffled, ungated ``PackedMxfp4Experts``:
  ``inter_local in {1792, 3584, 7168}`` and ``hidden = 1536`` are ALL exact multiples of
  ``PAIR_M = 256``!
- **Zero-SMEM, zero-barrier warp-local epilogues**: Identical warp-local register epilogues to
  the 1-CTA kernel (``epi_floats = 0``), freeing ~19.5 KiB of SMEM per CTA for deeper TMA
  pipelining (8+ stages at ``n_tile = 128`` on SM103's 228 KiB SMEM!).
"""

from __future__ import annotations

import functools
from typing import Optional

import torch

from .w4a8_clamped_relu2_1cta import (
    DEFAULT_HIDDEN,
    KBLK,
    MMA_M,
    SF_STAGE_BYTES,
    SF_VEC,
    num_sms,
    smem_capacity_bytes,
)

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100_utils
    import cutlass.utils.blockscaled_layout as blockscaled_utils
    from cutlass import Float32, Int32, Int64
    from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
    from cutlass.cute.runtime import from_dlpack, make_ptr

    from .ptx_helpers import (
        EVICT_FIRST,
        EVICT_NORMAL,
        bf16x2,
        clamped_relu2_bf16_f32,
        cp_async_4_ca_l2,
        cp_async_16_ca_l2,
        e4m3x4,
        griddepcontrol_launch_dependents,
        griddepcontrol_wait,
        mxfp8_scale,
        rcp_approx,
        shfl_xor_f32,
        shfl_xor_i32,
        stg_u8,
        stg_v4,
    )

    _HAS_CUTEDSL = True
except ImportError:
    cuda = None
    cutlass = None
    cute = None
    utils = None
    sm100_utils = None
    blockscaled_utils = None
    Float32 = None
    Int32 = None
    Int64 = None
    OperandMajorMode = None
    cpasync = None
    tcgen05 = None
    from_dlpack = None
    make_ptr = None
    _HAS_CUTEDSL = False


#: Weight rows per CTA-pair MMA (UMMA M of ``cta_group::2``).
PAIR_M = 2 * MMA_M
#: Power-of-two token tile sizes (UMMA N of the pair; each CTA gathers half; matches RunnerSort512).
SUPPORTED_2CTA_N_TILES = (64, 128, 256)
#: Epilogue warps per CTA.
_EPI_WARPS = 4
#: Token columns loaded per epilogue chunk from TMEM.
_EPI_CHUNK = 32
#: Granularity of dynamic MMA N per tile.
_MMA_N_STEP = 32
#: TMEM columns per 32-row block of scale factors (4 K-blocks per KBLK=128 stage).
_SF_COLS_PER_32 = 4


@functools.cache
def max_pair_ctas() -> int:
    """Even CTA count of the largest co-resident grid of 2-CTA clusters."""
    pairs = num_sms() // 2
    if _HAS_CUTEDSL:
        try:
            hw = utils.HardwareInfo(torch.cuda.current_device())
            pairs = min(pairs, int(hw.get_max_active_clusters(2)))
        except (RuntimeError, ValueError, AttributeError):
            pass
    return 2 * max(1, pairs)


if _HAS_CUTEDSL:

    def _s2t_copy_and_partition_2cta(sSF: cute.Tensor, tSF: cute.Tensor):
        """Build ``tcgen05.cp`` (SMEM -> TMEM, ``cta_group::2``) partitions for a scale tensor."""
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.TWO), cutlass.Float8E8M0FNU
        )
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_compact_s2t_)
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t

    def _i32_arg(t: torch.Tensor):
        return from_dlpack(t.detach(), assumed_align=4).mark_layout_dynamic()

    def _fp4_ptr(t: torch.Tensor):
        return make_ptr(
            cutlass.Float4E2M1FN, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=32
        )

    def _sf_ptr(t: torch.Tensor):
        return make_ptr(
            cutlass.Float8E8M0FNU, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=32
        )

    class W4A8ClampedRelu2Kernel2Cta:
        """2-CTA cluster SM103 W4A8 ungated MoE grouped GEMM (FC1 clamped_relu2+MXFP8 or FC2 BF16).

        Args:
            n_tile: Token rows per tile (pair UMMA N), one of :data:`SUPPORTED_2CTA_N_TILES`.
            inter: Per-rank intermediate dimension (must be divisible by 256 for FC1, 128 for FC2).
            hidden: Latent hidden dimension (default 1536, must be divisible by 256).
            fc1: ``True`` for FC1, ``False`` for FC2.
            clamp_value: Positive tanh clamp value (default 16.0).
            max_stages: Pipeline stage upper bound (auto-clamped to fit device SMEM).
            max_acc_stages: Maximum TMEM accumulator stages (up to what fits beside SF in 512 cols).
            early_weights: FC2 only: weight producer streams before PDL wait.
            smem_capacity: Optional override for SMEM capacity in bytes.
        """

        def __init__(
            self,
            n_tile: int,
            inter: int,
            hidden: int = DEFAULT_HIDDEN,
            fc1: bool = True,
            clamp_value: float = 16.0,
            max_stages: int = 16,
            max_acc_stages: int = 3,
            early_weights: bool = False,
            smem_capacity: Optional[int] = None,
            p2t_shift: int = 0,
            reuse_weights_l2: bool = False,
        ):
            assert n_tile in SUPPORTED_2CTA_N_TILES, f"Unsupported 2-CTA n_tile={n_tile}"
            assert hidden > 0 and hidden % PAIR_M == 0 and hidden % KBLK == 0, f"hidden={hidden}"
            if fc1:
                assert inter > 0 and inter % PAIR_M == 0 and inter % KBLK == 0, f"inter={inter}"
            else:
                assert inter > 0 and inter % KBLK == 0, f"inter={inter}"
            assert clamp_value > 0.0, f"clamp_value must be positive, got {clamp_value}"
            assert p2t_shift >= 0, f"p2t_shift must be non-negative, got {p2t_shift}"

            self.n_tile = int(n_tile)
            self.n_cta = self.n_tile // 2
            self.inter = int(inter)
            self.hidden = int(hidden)
            self.fc1 = bool(fc1)
            self.clamp_value = float(clamp_value)
            self.inv_clamp = 1.0 / self.clamp_value
            self.early_weights = bool(early_weights) and not self.fc1
            self.p2t_shift = int(p2t_shift)
            # When experts span multiple tiles (large-M prefill), keep weights resident in GB300's
            # 128 MB L2 across concurrent tiles of the same expert instead of evicting immediately.
            self.weight_cache_policy = EVICT_NORMAL if reuse_weights_l2 else EVICT_FIRST

            # Warp roles: warps 0..3 epilogue, 4 MMA, 5 weight TMA, 6 forwarder, 7+ gather.
            self.epi_warps = _EPI_WARPS
            self.mma_warp = self.epi_warps
            self.tma_warp = self.epi_warps + 1
            self.xfer_warp = self.epi_warps + 2
            self.gather_warp = self.epi_warps + 3

            # Dynamic MMA N variants (multiples of 32 up to n_tile).
            self.mma_ns = tuple(range(_MMA_N_STEP, self.n_tile + 1, _MMA_N_STEP))

            # Ungated ML5: FC1 weight M = inter (NOT 2 * inter).
            self.m_dim = self.inter if self.fc1 else self.hidden
            self.k_dim = self.hidden if self.fc1 else self.inter
            self.mt = self.m_dim // PAIR_M
            self.kt = self.k_dim // KBLK
            self.mma_tiler = (PAIR_M, self.n_tile, KBLK)

            self.h_stride = self.inter
            self.h_sf_stride = self.inter // SF_VEC
            self.x_sf_stride = self.hidden // SF_VEC

            self.b_stage_bytes = self.n_cta * KBLK
            # Each CTA holds SFB atoms covering all n_tile rows rounded up to 128.
            self.sfb_stage_bytes = ((self.n_tile + 127) // 128) * SF_STAGE_BYTES
            stage_bytes = MMA_M * KBLK + self.b_stage_bytes + SF_STAGE_BYTES + self.sfb_stage_bytes

            self.gather_warps = (self.n_cta + 31) // 32
            self.threads = 32 * (self.gather_warp + self.gather_warps)
            self.epi_n = _EPI_CHUNK

            # Zero epilogue SMEM! Reserve 4096 B for barriers + 1024B alignments + driver overhead.
            cap = smem_capacity_bytes() if smem_capacity is None else int(smem_capacity)
            self.num_stages = max(2, min(int(max_stages), (cap - 4096) // stage_bytes))

            self.sfa_cols = (MMA_M // 32) * _SF_COLS_PER_32
            sf_cols = self.sfa_cols + (self.sfb_stage_bytes // SF_STAGE_BYTES) * 4 * _SF_COLS_PER_32
            self.acc_stages = max(1, min(int(max_acc_stages), (512 - sf_cols) // self.n_tile))
            self.acc_cols = self.acc_stages * self.n_tile
            cols = self.acc_cols + sf_cols
            assert cols <= 512, f"TMEM columns overflow: {cols} > 512"
            self.tmem_cols = 32
            while self.tmem_cols < cols:
                self.tmem_cols *= 2

        @cute.jit
        def __call__(
            self,
            w_ptr: cute.Pointer,
            w_sf_ptr: cute.Pointer,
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
                tcgen05.CtaGroup.TWO,
                self.mma_tiler[:2],
            )
            a_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.Int8, S)
            b_layout = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, S
            )
            sfa_layout = blockscaled_utils.make_smem_layout_sfa(
                tiled_mma, self.mma_tiler, SF_VEC, S
            )
            sfb_layout = blockscaled_utils.make_smem_layout_sfb(
                tiled_mma, self.mma_tiler, SF_VEC, S
            )
            cl = cute.tiled_divide(cute.make_layout((2, 1, 1)), (tiled_mma.thr_id.shape,))
            a = cute.make_tensor(
                w_ptr,
                cute.make_ordered_layout((self.m_dim, self.k_dim, num_experts), order=(1, 0, 2)),
            )
            sfa = cute.make_tensor(
                w_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(a.shape, SF_VEC)
            )
            a_op = sm100_utils.cluster_shape_to_tma_atom_A((2, 1), tiled_mma.thr_id)
            a_one = cute.slice_(a_layout, (None, None, None, 0))
            sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
            tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, a, a_one, self.mma_tiler, tiled_mma, cl.shape, internal_type=cutlass.Int8
            )
            tma_sfa, tSFA = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, sfa, sfa_one, self.mma_tiler, tiled_mma, cl.shape, internal_type=cutlass.Int16
            )
            self.tx_bytes = cute.size_in_bytes(cutlass.Float4E2M1FN, a_one) + cute.size_in_bytes(
                cutlass.Float8E8M0FNU, sfa_one
            )

            @cute.struct
            class SharedStorage:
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
                full: cute.struct.MemRange[cutlass.Int64, S]
                empty: cute.struct.MemRange[cutlass.Int64, S]
                bfull: cute.struct.MemRange[cutlass.Int64, S]
                acc_full: cute.struct.MemRange[cutlass.Int64, self.acc_stages]
                acc_empty: cute.struct.MemRange[cutlass.Int64, self.acc_stages]
                tmem_ready: cutlass.Int64
                tmem_free: cutlass.Int64
                tmem_dealloc: cutlass.Int64
                tmem_holding_buf: cutlass.Int32

            self.shared_storage = SharedStorage
            self.kernel(
                tiled_mma,
                tma_a,
                tA,
                tma_sfa,
                tSFA,
                x_addr,
                x_sf_addr,
                h_addr,
                h_sf_addr,
                y_addr,
                tile_expert,
                tile_limit,
                p2t,
                num_tiles,
                a_layout,
                b_layout,
                sfa_layout,
                sfb_layout,
                cl,
            ).launch(
                grid=(grid_ctas, 1, 1),
                block=[self.threads, 1, 1],
                cluster=(2, 1, 1),
                smem=self.shared_storage.size_in_bytes(),
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=True,
            )

        @cute.kernel
        def kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_sfa: cute.CopyAtom,
            mSFA: cute.Tensor,
            x_addr: Int64,
            x_sf_addr: Int64,
            h_addr: Int64,
            h_sf_addr: Int64,
            y_addr: Int64,
            tile_expert: cute.Tensor,
            tile_limit: cute.Tensor,
            p2t: cute.Tensor,
            num_tiles: cute.Tensor,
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
            rank = Int32(cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()))
            pr = Int32(bid_) // 2
            npairs = Int32(nctas_) // 2

            st = utils.SmemAllocator().allocate(self.shared_storage)
            if warp == self.tma_warp:
                cpasync.prefetch_descriptor(tma_a)
                cpasync.prefetch_descriptor(tma_sfa)
                with cute.arch.elect_one():
                    for i in cutlass.range_constexpr(S):
                        cute.arch.mbarrier_init(st.full.data_ptr() + i, 3)
                        cute.arch.mbarrier_init(st.empty.data_ptr() + i, 1)
                        cute.arch.mbarrier_init(st.bfull.data_ptr() + i, 32 * self.gather_warps)
                    for i in cutlass.range_constexpr(self.acc_stages):
                        cute.arch.mbarrier_init(st.acc_full.data_ptr() + i, 1)
                        cute.arch.mbarrier_init(st.acc_empty.data_ptr() + i, 2 * self.epi_warps)
                    cute.arch.mbarrier_init(st.tmem_ready, 1)
                    cute.arch.mbarrier_init(st.tmem_free, self.epi_warps)
                    cute.arch.mbarrier_init(st.tmem_dealloc, 32)
            cute.arch.mbarrier_init_fence()
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()

            if warp == self.mma_warp:
                cute.arch.alloc_tmem(self.tmem_cols, st.tmem_holding_buf, is_two_cta=True)
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=True)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(st.tmem_ready)

            if cutlass.const_expr(not self.early_weights):
                griddepcontrol_wait()

            nt = Int32(num_tiles[0])
            if warp == self.tma_warp:
                self._produce_weights2(
                    st,
                    tiled_mma,
                    tma_a,
                    mA,
                    tma_sfa,
                    mSFA,
                    a_layout,
                    sfa_layout,
                    cl,
                    tile_expert,
                    nt,
                    pr,
                    npairs,
                    rank,
                )
            elif warp >= self.gather_warp:
                if cutlass.const_expr(self.early_weights):
                    griddepcontrol_wait()
                self._produce_tokens2(
                    st,
                    x_addr,
                    x_sf_addr,
                    h_addr,
                    h_sf_addr,
                    tile_limit,
                    p2t,
                    nt,
                    pr,
                    npairs,
                    rank,
                    warp - self.gather_warp,
                )
            elif warp == self.xfer_warp:
                self._forward(st, nt, pr, npairs)
            elif warp == self.mma_warp:
                self._mma2(
                    st,
                    tiled_mma,
                    a_layout,
                    b_layout,
                    sfa_layout,
                    sfb_layout,
                    tile_limit,
                    nt,
                    pr,
                    npairs,
                    rank,
                )
            elif warp < self.epi_warps:
                if cutlass.const_expr(self.early_weights):
                    griddepcontrol_wait()
                self._epilogue2(
                    st, tiled_mma, tile_limit, h_addr, h_sf_addr, y_addr, nt, pr, npairs, rank, tidx
                )

            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            griddepcontrol_launch_dependents()

        @cute.jit
        def _unit(self, u: Int32):
            c = u // self.mt
            return c, u - c * self.mt

        @cute.jit
        def _tile_n(self, rows: Int32):
            """MMA N for a tile with ``rows`` valid rows: rounded up to ``_MMA_N_STEP``."""
            return cutlass.min(
                Int32(self.n_tile), (rows + (_MMA_N_STEP - 1)) // _MMA_N_STEP * _MMA_N_STEP
            )

        # ------------------------------------------------------------------ weight producer
        @cute.jit
        def _a_partition2(
            self, st, tiled_mma, tma_a, mA, tma_sfa, mSFA, a_layout, sfa_layout, cl, rank: Int32
        ):
            sA = st.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
            sSFA = st.sSFA.get_tensor(sfa_layout)
            thr_mma = tiled_mma.get_slice(rank)
            tiler = cute.slice_(self.mma_tiler, (None, 0, None))
            tCgA = thr_mma.partition_A(cute.local_tile(mA, tiler, (None, None, None)))
            tCgSFA = thr_mma.partition_A(cute.local_tile(mSFA, tiler, (None, None, None)))
            a_cta = cute.make_layout(cute.slice_(cl, (0, 0, None, 0)).shape)
            tAsA, tAgA = cpasync.tma_partition(
                tma_a, 0, a_cta, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
            )
            tAsSFA, tAgSFA = cpasync.tma_partition(
                tma_sfa, 0, a_cta, cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3)
            )
            return tAsA, tAgA, cute.filter_zeros(tAsSFA), cute.filter_zeros(tAgSFA)

        @cute.jit
        def _produce_weights2(
            self,
            st,
            tiled_mma,
            tma_a,
            mA,
            tma_sfa,
            mSFA,
            a_layout,
            sfa_layout,
            cl,
            tile_expert,
            nt: Int32,
            pr: Int32,
            npairs: Int32,
            rank: Int32,
        ):
            S = self.num_stages
            mt = self.mt
            full, empty = st.full.data_ptr(), st.empty.data_ptr()
            tAsA, tAgA, tAsSFA, tAgSFA = self._a_partition2(
                st, tiled_mma, tma_a, mA, tma_sfa, mSFA, a_layout, sfa_layout, cl, rank
            )
            g = Int32(0)
            u = pr
            end = nt * mt
            while u < end:
                c, mp = self._unit(u)
                e = Int32(tile_expert[c])
                for kk in cutlass.range(0, self.kt, 1, unroll=1):
                    s = g % S
                    if g >= S:
                        cute.arch.mbarrier_wait(empty + s, ((g // S) & 1) ^ 1)
                    if rank == 0:
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full + s, 2 * self.tx_bytes)
                    cute.copy(
                        tma_a,
                        tAgA[(None, mp, kk, e)],
                        tAsA[(None, s)],
                        tma_bar_ptr=full + s,
                        cache_policy=Int64(self.weight_cache_policy),
                    )
                    cute.copy(
                        tma_sfa,
                        tAgSFA[(None, mp, kk, e)],
                        tAsSFA[(None, s)],
                        tma_bar_ptr=full + s,
                        cache_policy=Int64(self.weight_cache_policy),
                    )
                    g += 1
                u += npairs

        # ------------------------------------------------------------------ token gather & forward
        @cute.jit
        def _produce_tokens2(
            self,
            st,
            x_addr: Int64,
            x_sf_addr: Int64,
            h_addr: Int64,
            h_sf_addr: Int64,
            tile_limit,
            p2t,
            nt: Int32,
            pr: Int32,
            npairs: Int32,
            rank: Int32,
            gw: Int32,
        ):
            S = self.num_stages
            n_tile = self.n_tile
            n_cta = self.n_cta
            mt = self.mt
            cpl = 32 * (KBLK // 16) // 32  # 8
            bfull, empty = st.bfull.data_ptr(), st.empty.data_ptr()
            lane = cute.arch.lane_idx()
            sb_base = st.sB.data_ptr().toint()
            sfb_base = st.sSFB.data_ptr().toint()
            src = cute.make_rmem_tensor((cpl,), Int64)
            ok = cute.make_rmem_tensor((cpl,), cutlass.Boolean)
            sf_src = cute.make_rmem_tensor((2,), Int64)
            sf_ok = cute.make_rmem_tensor((2,), cutlass.Boolean)
            base = x_addr if self.fc1 else h_addr
            sf_base = x_sf_addr if self.fc1 else h_sf_addr
            row_bytes = self.hidden if self.fc1 else self.h_stride
            sf_row_bytes = self.x_sf_stride if self.fc1 else self.h_sf_stride

            g = Int32(0)
            u = pr
            end = nt * mt
            while u < end:
                c, _mp = self._unit(u)
                row0 = c * n_tile
                lim = Int32(tile_limit[c])
                half = self._tile_n(lim - row0) // 2
                r_first = rank * half + gw * 32
                for i in cutlass.range_constexpr(cpl):
                    idx = lane + 32 * i
                    p = row0 + r_first + idx // 8
                    ok[i] = (p < lim) & (gw * 32 + idx // 8 < half)
                    p_safe = cutlass.min(p, row0 + n_tile - 1)
                    if cutlass.const_expr(self.fc1):
                        tok = Int32(p2t[p_safe])
                        if cutlass.const_expr(self.p2t_shift > 0):
                            tok = tok >> self.p2t_shift
                    else:
                        tok = p_safe
                    src[i] = base + Int64(tok) * row_bytes + Int64((idx % 8) * 16)
                for q in cutlass.range_constexpr(2):
                    p = row0 + gw * 32 + lane + q * n_cta
                    sf_ok[q] = p < lim
                    p_safe = cutlass.min(p, row0 + n_tile - 1)
                    if cutlass.const_expr(self.fc1):
                        tok = Int32(p2t[p_safe])
                        if cutlass.const_expr(self.p2t_shift > 0):
                            tok = tok >> self.p2t_shift
                    else:
                        tok = p_safe
                    sf_src[q] = sf_base + Int64(tok) * sf_row_bytes
                for kk in cutlass.range(0, self.kt, 1, unroll=1):
                    s = g % S
                    if g >= S:
                        cute.arch.mbarrier_wait(empty + s, ((g // S) & 1) ^ 1)
                    b_stage = sb_base + s * self.b_stage_bytes
                    for i in cutlass.range_constexpr(cpl):
                        if ok[i]:
                            idx = lane + 32 * i
                            n = gw * 32 + idx // 8
                            ch = idx % 8
                            dst = b_stage + (n // 8) * 1024 + (n % 8) * 128 + ((ch ^ (n % 8)) * 16)
                            cp_async_16_ca_l2(dst, src[i] + Int64(kk * KBLK))
                    for q in cutlass.range_constexpr(2):
                        if sf_ok[q]:
                            n = gw * 32 + lane + q * n_cta
                            dst = (
                                sfb_base
                                + s * self.sfb_stage_bytes
                                + (n // 128) * SF_STAGE_BYTES
                                + (n % 32) * 16
                                + ((n % 128) // 32) * 4
                            )
                            cp_async_4_ca_l2(dst, sf_src[q] + Int64(kk * (KBLK // SF_VEC)))
                    cute.arch.cp_async_mbarrier_arrive_noinc(bfull + s)
                    g += 1
                u += npairs

        @cute.jit
        def _forward(self, st, nt: Int32, pr: Int32, npairs: Int32):
            S = self.num_stages
            full, bfull = st.full.data_ptr(), st.bfull.data_ptr()
            g = Int32(0)
            u = pr
            end = nt * self.mt
            while u < end:
                for _kk in cutlass.range(0, self.kt, 1, unroll=1):
                    s = g % S
                    cute.arch.mbarrier_wait(bfull + s, (g // S) & 1)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(full + s, Int32(0))
                    g += 1
                u += npairs

        # ------------------------------------------------------------------ MMA warp (leader)
        @cute.jit
        def _mma2(
            self,
            st,
            tiled_mma,
            a_layout,
            b_layout,
            sfa_layout,
            sfb_layout,
            tile_limit,
            nt: Int32,
            pr: Int32,
            npairs: Int32,
            rank: Int32,
        ):
            AS = self.acc_stages
            mt = self.mt
            acc_full, acc_empty = st.acc_full.data_ptr(), st.acc_empty.data_ptr()
            cute.arch.mbarrier_wait(st.tmem_ready, 0)
            acc_ptr = cute.arch.retrieve_tmem_ptr(
                Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_holding_buf
            )
            if rank == 0:
                sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
                sfb_one = cute.slice_(sfb_layout, (None, None, None, 0))
                tCtSFA = cute.make_tensor(
                    cute.recast_ptr(acc_ptr + self.acc_cols, dtype=cutlass.Float8E8M0FNU),
                    blockscaled_utils.make_tmem_layout_sfa(
                        tiled_mma, self.mma_tiler, SF_VEC, sfa_one
                    ),
                )
                tCtSFB = cute.make_tensor(
                    cute.recast_ptr(
                        acc_ptr + self.acc_cols + self.sfa_cols, dtype=cutlass.Float8E8M0FNU
                    ),
                    blockscaled_utils.make_tmem_layout_sfb(
                        tiled_mma, self.mma_tiler, SF_VEC, sfb_one
                    ),
                )
                s2t_sfa, tCsSFA, tCtSFA_s2t = _s2t_copy_and_partition_2cta(
                    st.sSFA.get_tensor(sfa_layout), tCtSFA
                )
                s2t_sfb, tCsSFB, tCtSFB_s2t = _s2t_copy_and_partition_2cta(
                    st.sSFB.get_tensor(sfb_layout), tCtSFB
                )
                sf = (tCtSFA, tCtSFB, s2t_sfa, tCsSFA, tCtSFA_s2t, s2t_sfb, tCsSFB, tCtSFB_s2t)
                g = Int32(0)
                j = Int32(0)
                u = pr
                end = nt * mt
                while u < end:
                    c, _mp = self._unit(u)
                    n_sel = self._tile_n(Int32(tile_limit[c]) - c * self.n_tile)
                    a = j % AS
                    if j >= AS:
                        cute.arch.mbarrier_wait(acc_empty + a, ((j // AS) & 1) ^ 1)
                    for vi in cutlass.range_constexpr(len(self.mma_ns)):
                        if n_sel == self.mma_ns[vi]:
                            g = self._mma_unit(vi, st, a_layout, b_layout, acc_ptr, a, sf, g)
                    with cute.arch.elect_one():
                        tcgen05.commit(acc_full + a, 3, tcgen05.CtaGroup.TWO)
                    j += 1
                    u += npairs

            cute.arch.mbarrier_wait(st.tmem_free, 0)
            cute.arch.mbarrier_arrive(st.tmem_dealloc, rank ^ 1)
            cute.arch.mbarrier_wait(st.tmem_dealloc, 0)
            cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols, is_two_cta=True)

        @cute.jit
        def _mma_unit(
            self,
            vi: cutlass.Constexpr,
            st,
            a_layout,
            b_layout,
            acc_ptr,
            a: Int32,
            sf,
            g: Int32,
        ):
            S = self.num_stages
            nv = self.mma_ns[vi]
            full, empty = st.full.data_ptr(), st.empty.data_ptr()
            tCtSFA, tCtSFB, s2t_sfa, tCsSFA, tCtSFA_s2t, s2t_sfb, tCsSFB, tCtSFB_s2t = sf
            tm = sm100_utils.make_blockscaled_trivial_tiled_mma(
                cutlass.Float4E2M1FN,
                cutlass.Float8E4M3FN,
                OperandMajorMode.K,
                OperandMajorMode.K,
                cutlass.Float8E8M0FNU,
                SF_VEC,
                tcgen05.CtaGroup.TWO,
                (PAIR_M, nv),
            )
            b_outer = b_layout.outer
            b_inner = b_layout.inner
            if cutlass.const_expr(nv != self.n_tile):
                b_v = sm100_utils.make_smem_layout_b(
                    tm, (PAIR_M, nv, KBLK), cutlass.Float8E4M3FN, S
                )
                o = b_v.outer
                b_outer = cute.make_layout(
                    o.shape,
                    stride=(o.stride[0], o.stride[1], o.stride[2], b_layout.outer.stride[3]),
                )
                b_inner = b_v.inner
            tCrA = tm.make_fragment_A(st.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner))
            tCrB = tm.make_fragment_B(st.sB.get_tensor(b_outer, swizzle=b_inner))
            tAcc = cute.make_tensor(
                acc_ptr + a * self.n_tile,
                tm.make_fragment_C(tm.partition_shape_C((PAIR_M, nv))).layout,
            )
            nkp = cute.size(tCrA, mode=[2])
            tm.set(tcgen05.Field.ACCUMULATE, False)
            for _kk in cutlass.range(0, self.kt, 1, unroll=1):
                s = g % S
                cute.arch.mbarrier_wait(full + s, (g // S) & 1)
                cute.copy(s2t_sfa, tCsSFA[(None, None, None, None, s)], tCtSFA_s2t)
                cute.copy(s2t_sfb, tCsSFB[(None, None, None, None, s)], tCtSFB_s2t)
                for kp in cutlass.range_constexpr(nkp):
                    tm.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                    tm.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                    cute.gemm(
                        tm,
                        tAcc[(None, 0, 0)],
                        tCrA[(None, 0, kp, s)],
                        tCrB[(None, 0, kp, s)],
                        tAcc[(None, 0, 0)],
                    )
                    tm.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(empty + s, 3, tcgen05.CtaGroup.TWO)
                g += 1
            return g

        # ------------------------------------------------------------------ zero-SMEM epilogues
        @cute.jit
        def _epi_fc1_ungated_shfl(
            self,
            rAcc,
            tTR_cAcc,
            rcp448: Float32,
            inv_clamp: Float32,
            clamp: Float32,
            h_addr: Int64,
            h_sf_addr: Int64,
            row0: Int32,
            lim: Int32,
            mi: Int32,
            warp: Int32,
            lane: Int32,
        ):
            """Zero-SMEM, zero-barrier ungated FC1 epilogue (each CTA handles m-tile ``mi = 2*mp + rank``)."""
            col_warp = Int64(mi * MMA_M + warp * 32)
            sf_col = Int64(mi * 4 + warp)
            for i in cutlass.range_constexpr(cute.size(rAcc)):
                _r, n = tTR_cAcc[i]
                p = row0 + n
                if p < lim:
                    val = clamped_relu2_bf16_f32(rAcc[i], inv_clamp, clamp)
                    amax = val
                    amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(1)))
                    amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(2)))
                    amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(4)))
                    amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(8)))
                    amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(16)))
                    sf, sc = mxfp8_scale(amax, rcp448)
                    v0 = val * sc
                    v1 = shfl_xor_f32(v0, Int32(1))
                    v2 = shfl_xor_f32(v0, Int32(2))
                    v3 = shfl_xor_f32(v1, Int32(2))
                    p0 = e4m3x4(v0, v1, v2, v3)
                    p1 = shfl_xor_i32(p0, Int32(4))
                    p2 = shfl_xor_i32(p0, Int32(8))
                    p3 = shfl_xor_i32(p1, Int32(8))
                    if (lane & Int32(15)) == Int32(0):
                        stg_v4(
                            h_addr + Int64(p) * self.h_stride + col_warp + Int64(lane),
                            p0,
                            p1,
                            p2,
                            p3,
                        )
                    if lane == Int32(0):
                        stg_u8(h_sf_addr + Int64(p) * self.h_sf_stride + sf_col, sf)

        @cute.jit
        def _epi_fc2_unshuffled_shfl(
            self,
            rAcc,
            tTR_cAcc,
            y_addr: Int64,
            row0: Int32,
            lim: Int32,
            mi: Int32,
            warp: Int32,
            lane: Int32,
        ):
            """Zero-SMEM, zero-barrier unshuffled FC2 BF16 epilogue."""
            col_lane = Int64(mi * MMA_M + warp * 32) + Int64(lane)
            for i in cutlass.range_constexpr(cute.size(rAcc)):
                _r, n = tTR_cAcc[i]
                p = row0 + n
                if p < lim:
                    v0 = rAcc[i]
                    v1 = shfl_xor_f32(v0, Int32(1))
                    b0 = bf16x2(v0, v1)
                    b1 = shfl_xor_i32(b0, Int32(2))
                    b2 = shfl_xor_i32(b0, Int32(4))
                    b3 = shfl_xor_i32(b1, Int32(4))
                    if (lane & Int32(7)) == Int32(0):
                        stg_v4(
                            y_addr + (Int64(p) * self.hidden + col_lane) * 2,
                            b0,
                            b1,
                            b2,
                            b3,
                        )

        @cute.jit
        def _epilogue2(
            self,
            st,
            tiled_mma,
            tile_limit,
            h_addr: Int64,
            h_sf_addr: Int64,
            y_addr: Int64,
            nt: Int32,
            pr: Int32,
            npairs: Int32,
            rank: Int32,
            tidx: Int32,
        ):
            n_tile = self.n_tile
            epi_n = self.epi_n
            AS = self.acc_stages
            mt = self.mt
            acc_full, acc_empty = st.acc_full.data_ptr(), st.acc_empty.data_ptr()
            cute.arch.mbarrier_wait(st.tmem_ready, 0)
            acc_ptr = cute.arch.retrieve_tmem_ptr(
                Float32, alignment=16, ptr_to_buffer_holding_addr=st.tmem_holding_buf
            )
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tAcc_base = cute.make_tensor(
                acc_ptr, tiled_mma.make_fragment_C(cute.append(acc_shape, AS)).layout
            )
            copy_atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(epi_n)), Float32)
            tAcc_epi = cute.flat_divide(tAcc_base[((None, None), 0, 0, None)], (MMA_M, epi_n))
            tiled_t2r = tcgen05.make_tmem_copy(copy_atom, tAcc_epi[(None, None, 0, 0, 0)])
            thr_t2r = tiled_t2r.get_slice(tidx)
            tTR_tAcc = thr_t2r.partition_S(tAcc_epi)
            tTR_cAcc = thr_t2r.partition_D(cute.make_identity_tensor((MMA_M, epi_n)))
            rAcc = cute.make_rmem_tensor(tTR_cAcc.shape, Float32)

            rcp448 = rcp_approx(Float32(448.0))
            inv_clamp = Float32(self.inv_clamp)
            clamp = Float32(self.clamp_value)
            warp = tidx // 32
            lane = tidx % 32

            j = Int32(0)
            u = pr
            end = nt * mt
            while u < end:
                c, mp = self._unit(u)
                mi = 2 * mp + rank
                row0 = c * n_tile
                lim = Int32(tile_limit[c])
                a = j % AS
                cute.arch.mbarrier_wait(acc_full + a, (j // AS) & 1)
                # Dynamic chunk loop (unroll=1) cuts SASS code size by ~4.7x on n_tile=256 FC1
                # (339 KiB -> 71.5 KiB, fitting inside SM103's 128 KiB L1I cache with 0 B spills)
                # and avoids dummy TMEM loads on partially filled tiles.
                live_rows = cutlass.max(Int32(0), cutlass.min(lim - row0, Int32(n_tile)))
                live_chunks = (live_rows + Int32(epi_n - 1)) // Int32(epi_n)
                for ch in cutlass.range(0, live_chunks, 1, unroll=1):
                    n0 = ch * epi_n
                    cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, ch, a)], rAcc)
                    if ch == live_chunks - 1:
                        cute.arch.fence_view_async_tmem_load()
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(acc_empty + a, Int32(0))
                    if cutlass.const_expr(self.fc1):
                        self._epi_fc1_ungated_shfl(
                            rAcc,
                            tTR_cAcc,
                            rcp448,
                            inv_clamp,
                            clamp,
                            h_addr,
                            h_sf_addr,
                            row0 + n0,
                            lim,
                            mi,
                            warp,
                            lane,
                        )
                    else:
                        self._epi_fc2_unshuffled_shfl(
                            rAcc, tTR_cAcc, y_addr, row0 + n0, lim, mi, warp, lane
                        )
                if live_chunks == Int32(0):
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(acc_empty + a, Int32(0))
                j += 1
                u += npairs

            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(st.tmem_free)

    W4A8ClampedRelu2Kernel2Cta.kernel.set_name_prefix(
        W4A8ClampedRelu2Kernel2Cta.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    @functools.cache
    def _compiled_2cta(
        n_tile: int,
        inter: int,
        hidden: int,
        fc1: bool,
        clamp_value: float,
        max_stages: int,
        max_acc_stages: int,
        early_weights: bool,
        p2t_shift: int = 0,
        reuse_weights_l2: bool = False,
    ):
        kernel = W4A8ClampedRelu2Kernel2Cta(
            n_tile=n_tile,
            inter=inter,
            hidden=hidden,
            fc1=fc1,
            clamp_value=clamp_value,
            max_stages=max_stages,
            max_acc_stages=max_acc_stages,
            early_weights=early_weights,
            p2t_shift=p2t_shift,
            reuse_weights_l2=reuse_weights_l2,
        )
        dev = torch.device("cuda")
        i32 = torch.zeros(64, dtype=torch.int32, device=dev)
        dummy = make_ptr(cutlass.Float4E2M1FN, 1 << 20, cute.AddressSpace.gmem, assumed_align=32)
        dummy_sf = make_ptr(
            cutlass.Float8E8M0FNU, 1 << 20, cute.AddressSpace.gmem, assumed_align=32
        )
        a = Int64(1 << 20)
        return cute.compile(
            kernel,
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
            Int32(2),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


def run_w4a8_clamped_relu2_2cta(
    w1: Optional[torch.Tensor],
    w1_sf: Optional[torch.Tensor],
    w2: Optional[torch.Tensor],
    w2_sf: Optional[torch.Tensor],
    x: Optional[torch.Tensor],
    x_sf: Optional[torch.Tensor],
    h: torch.Tensor,
    h_sf: torch.Tensor,
    y: Optional[torch.Tensor],
    tile_expert: torch.Tensor,
    tile_limit: torch.Tensor,
    p2t: torch.Tensor,
    num_tiles: torch.Tensor,
    *,
    n_tile: int = 128,
    clamp_value: float = 16.0,
    max_stages: int = 16,
    max_acc_stages: int = 3,
    early_weights: bool = False,
    grid: Optional[int] = None,
    p2t_shift: int = 0,
    reuse_weights_l2: bool = False,
) -> None:
    """Launch 2-CTA cluster ungated W4A8 FC1 (``w1``) or FC2 (``w2``) on the current stream."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("run_w4a8_clamped_relu2_2cta requires cutlass CuTe-DSL runtime")
    fc1 = w1 is not None
    if fc1 == (w2 is not None):
        raise ValueError("Provide exactly one of (w1, w1_sf) or (w2, w2_sf)")
    w, w_sf = (w1, w1_sf) if fc1 else (w2, w2_sf)
    assert w is not None and w_sf is not None

    num_experts = int(w.shape[0])
    if fc1:
        inter, hidden = int(w.shape[1]), int(w.shape[2]) * 2
    else:
        hidden, inter = int(w.shape[1]), int(w.shape[2]) * 2

    g = int(grid) if grid else max_pair_ctas()
    if g % 2 != 0:
        raise ValueError(f"2-CTA grid must be even, got {g}")

    compiled = _compiled_2cta(
        int(n_tile),
        inter,
        hidden,
        fc1,
        float(clamp_value),
        int(max_stages),
        int(max_acc_stages),
        bool(early_weights) and not fc1,
        int(p2t_shift) if fc1 else 0,
        bool(reuse_weights_l2),
    )
    compiled(
        _fp4_ptr(w),
        _sf_ptr(w_sf),
        Int32(num_experts),
        Int64(x.data_ptr() if x is not None else 0),
        Int64(x_sf.data_ptr() if x_sf is not None else 0),
        Int64(h.data_ptr()),
        Int64(h_sf.data_ptr()),
        Int64(y.data_ptr() if y is not None else 0),
        _i32_arg(tile_expert),
        _i32_arg(tile_limit),
        _i32_arg(p2t),
        _i32_arg(num_tiles),
        Int32(g),
        cuda.CUstream(torch.cuda.current_stream(w.device).cuda_stream),
    )


__all__ = [
    "PAIR_M",
    "SUPPORTED_2CTA_N_TILES",
    "max_pair_ctas",
    "run_w4a8_clamped_relu2_2cta",
]
if _HAS_CUTEDSL:
    __all__.append("W4A8ClampedRelu2Kernel2Cta")
