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
"""SM103 CuTe-DSL 1-CTA ungated W4A8 MXFP4 clamped-ReLU2 MoE grouped GEMM kernel.

Designed specifically for Mistral 5 Flash's unshuffled, ungated ``PackedMxfp4Experts``:

- **Direct zero-copy compatibility** with ``PackedMxfp4Experts``:
  - ``w1_weight``: ``[E_local, inter_local, hidden // 2]`` uint8 (E2M1), **ungated**
    (``M = inter_local``, NOT ``2 * inter_local``) and **unshuffled** (no 32-row shuffle).
  - ``w1_scale_swizzled``: contiguous 128x4 Blackwell MMA layout ``(E_local, inter_local/128,
    hidden/128, 32, 4, 4)``.
  - ``w2_weight``: ``[E_local, hidden, inter_local // 2]`` uint8 (E2M1), unshuffled.
  - ``w2_scale_swizzled``: contiguous 128x4 Blackwell MMA layout ``(E_local, hidden/128,
    inter_local/128, 32, 4, 4)``.
- **Exact divisibility**: ML5 latent ``hidden = 1536`` (``12 * 128``) and ``inter_local in
  {896, 1792, 3584, 7168}`` (all exact multiples of ``MMA_M = KBLK = 128``). Zero tail-K
  or padding complexity.
- **Zero-SMEM, zero-barrier warp-local epilogues**:
  - Because weights are unshuffled and ungated, TMEM epilogue thread ``tidx in 0..127``
    (``warp = tidx // 32``, ``lane = tidx % 32``) holds sequential row ``mi * 128 + 32 * warp + lane``.
  - One 32-lane warp holds **exact 1 MXFP8 scale block (32 consecutive channels)**!
  - **FC1 epilogue**: evaluates BF16-rounded ``clamped_relu2`` in registers -> 5-step warp
    butterfly ``fmax`` -> ``_mxfp8_scale`` -> 4-step shuffle pack into two coalesced 16-byte
    stores per warp (lanes 0 & 16) + 1 scale byte (lane 0). **0 bytes epilogue SMEM, 0 barriers!**
  - **FC2 epilogue**: 3-step warp shuffle packs 8 BF16 values per store across lanes
    ``{0, 8, 16, 24}`` (four 16-byte stores = 64 B/warp = 256 B/CTA). **0 bytes SMEM, 0 barriers!**
- **SM103 scheduling**:
  - Hardware U4 -> U8 TMA unpack (``make_tiled_tma_atom_A(..., internal_type=cutlass.Int8)``)
    with ``EVICT_FIRST`` L2 hints on streamed expert weights.
  - ``cp.async.ca.shared.global.L2::128B`` token gathers + coalesced ``p2t`` warp broadcast.
  - Persistent hybrid **Stream-K FC1** for low-M tiles (``n_tile <= 16``) to eliminate tail waves.
  - Contiguous CTA chunking on FC2 for L2 reuse of ``h`` / ``h_sf``.
  - Full Programmatic Dependent Launch (PDL) overlap (``early_release`` FC1 + ``early_weights`` FC2).
"""

from __future__ import annotations

import functools
from typing import Optional

import torch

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
        bar_sync,
        bf16x2,
        clamped_relu2_bf16_f32,
        cp_async_4_ca_l2,
        cp_async_16_ca_l2,
        e4m3x4,
        griddepcontrol_launch_dependents,
        griddepcontrol_wait,
        ldg_relaxed_f32,
        mbarrier_test_wait_cta,
        mxfp8_scale,
        rcp_approx,
        shfl_idx_i32,
        shfl_xor_f32,
        shfl_xor_i32,
        st_release_gpu_u32,
        stg_relaxed_f32,
        stg_u8,
        stg_v4,
        wait_flag_eq_and_zero_u32,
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


#: Weight rows per MMA (UMMA M).
MMA_M = 128
#: K extent of one pipeline stage (four 32-deep tcgen05 block-scaled MMAs).
KBLK = 128
#: MX block size (elements per UE8M0 scale factor).
SF_VEC = 32
#: Bytes of one 32x4x4 scale-factor atom (128 rows x 4 K-blocks).
SF_STAGE_BYTES = 512
#: Default ML5 latent hidden dimension.
DEFAULT_HIDDEN = 1536
#: Token tile sizes (UMMA N) supported by the 1-CTA kernel.
SUPPORTED_1CTA_N_TILES = (8, 16, 32, 64)

_EPI_WARPS = 4
_MMA_WARP = 4
_TMA_WARP = 5
_GATHER_WARP = 6
_EPI_BAR = 1
_EPI_CHUNK = 32

#: Opt-out env flag for persistent hybrid Stream-K on low-M FC1.
#: Maximum token tile for Stream-K FC1 (single epilogue chunk ``n_tile <= 16``).
_STREAMK_MAX_N_TILE = 16
#: Tail-wave remainder unit limit for single-full-wave Stream-K activation.
_STREAMK_TAIL_REM_MAX = 48


def streamk_fc1_enabled() -> bool:
    """Return True (persistent hybrid Stream-K FC1 is enabled on SM103)."""
    return True


def num_sms(device: Optional[torch.device] = None) -> int:
    """Return SM count of the active (or given) CUDA device."""
    dev = torch.cuda.current_device() if device is None else device
    return int(torch.cuda.get_device_properties(dev).multi_processor_count)


def smem_capacity_bytes(device: Optional[torch.device] = None) -> int:
    """Return per-CTA dynamic shared-memory capacity in bytes."""
    dev = torch.cuda.current_device() if device is None else device
    major, minor = torch.cuda.get_device_capability(dev)
    if _HAS_CUTEDSL:
        return int(utils.get_smem_capacity_in_bytes(f"sm_{major}{minor}"))
    return 228 * 1024


def workspace_bytes_1cta(n_tile: int, grid: Optional[int] = None) -> int:
    """Bytes required for the zero-initialized Stream-K workspace of :func:`run_w4a8_clamped_relu2_1cta`.

    Layout (from base, 128B aligned):
    - ``[0, partials_bytes)``: Stream-K partial FP32 accumulators ``[grid, n_tile * 128]``.
    - ``[flag_off, flag_off + grid * 128)``: 128B-padded per-CTA release flags (self-reset to 0).
    """
    g = int(grid) if grid is not None else num_sms()
    partials_bytes = g * int(n_tile) * MMA_M * 4
    flag_off = ((partials_bytes + 127) // 128) * 128
    # Add 128B alignment headroom so tail-aligned flag base never overlaps partials.
    return flag_off + g * 128 + 128


def _workspace_ptrs(workspace: torch.Tensor, n_tile: int, grid: int) -> tuple[int, int]:
    """Return ``(ws_flag_addr, ws_parts_addr)`` inside ``workspace``."""
    ws_bytes = workspace.numel() * workspace.element_size()
    needed = workspace_bytes_1cta(n_tile, grid)
    if ws_bytes < needed:
        raise ValueError(f"Stream-K workspace too small: {ws_bytes} < {needed} bytes")
    ws_base = workspace.data_ptr()
    # Keep flags at the fixed 128B-aligned tail so a shared buffer stays zeroed across n_tile changes.
    flag_bytes = grid * 128
    ws_flag_addr = ((ws_base + ws_bytes - flag_bytes) // 128) * 128
    ws_parts_addr = ws_flag_addr - grid * n_tile * MMA_M * 4
    assert ws_parts_addr >= ws_base, (ws_parts_addr, ws_base)
    return ws_flag_addr, ws_parts_addr


if _HAS_CUTEDSL:

    def _s2t_copy_and_partition_1cta(sSF: cute.Tensor, tSF: cute.Tensor):
        """Build ``tcgen05.cp`` (SMEM -> TMEM, ``cta_group::1``) partitions for a scale tensor."""
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), cutlass.Float8E8M0FNU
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

    class W4A8ClampedRelu2Kernel1Cta:
        """1-CTA SM103 W4A8 ungated MoE grouped GEMM for ML5 (FC1 clamped_relu2+MXFP8 or FC2 BF16).

        Args:
            n_tile: Token rows per tile (UMMA N), one of :data:`SUPPORTED_1CTA_N_TILES`.
            inter: Per-rank expert intermediate dimension (must be divisible by 128).
            hidden: Latent hidden dimension (default 1536, must be divisible by 128).
            fc1: ``True`` for FC1 (weight ``[E, inter, hidden/2]``, clamped_relu2 + MXFP8 epilogue),
                ``False`` for FC2 (weight ``[E, hidden, inter/2]``, BF16 epilogue).
            clamp_value: Positive tanh clamp value for ``clamped_relu2`` (default 16.0).
            early_weights: FC2 only: prefetch routing and start weight TMA before PDL wait.
            early_release: FC1 only: release dependent FC2 grid immediately after PDL wait.
            streamk_fc1: Enable persistent hybrid Stream-K on FC1 when ``n_tile <= 16``.
            max_stages: Pipeline stage upper bound (auto-clamped to fit device SMEM).
            const_grid: Optional compile-time grid size to fold integer divisions.
            smem_capacity: Override SMEM capacity in bytes (default: active device).
        """

        def __init__(
            self,
            n_tile: int,
            inter: int,
            hidden: int = DEFAULT_HIDDEN,
            fc1: bool = True,
            clamp_value: float = 16.0,
            early_weights: bool = False,
            early_release: bool = False,
            streamk_fc1: bool = False,
            max_stages: int = 16,
            const_grid: int = 0,
            smem_capacity: Optional[int] = None,
            p2t_shift: int = 0,
        ):
            assert n_tile in SUPPORTED_1CTA_N_TILES, f"Unsupported 1-CTA n_tile={n_tile}"
            assert inter > 0 and inter % MMA_M == 0 and inter % KBLK == 0, f"inter={inter}"
            assert hidden > 0 and hidden % MMA_M == 0 and hidden % KBLK == 0, f"hidden={hidden}"
            assert clamp_value > 0.0, f"clamp_value must be positive, got {clamp_value}"
            assert p2t_shift >= 0, f"p2t_shift must be non-negative, got {p2t_shift}"

            self.n_tile = int(n_tile)
            self.inter = int(inter)
            self.hidden = int(hidden)
            self.fc1 = bool(fc1)
            self.clamp_value = float(clamp_value)
            self.inv_clamp = 1.0 / self.clamp_value
            self.early_weights = bool(early_weights) and not self.fc1
            self.early_release = bool(early_release) and self.fc1 and not self.early_weights
            self.p2t_shift = int(p2t_shift)

            # Ungated ML5: FC1 weight has M = inter (NOT 2 * inter!).
            self.m_dim = self.inter if self.fc1 else self.hidden
            self.k_dim = self.hidden if self.fc1 else self.inter
            self.mt = self.m_dim // MMA_M
            self.kt = self.k_dim // KBLK

            # FC2 uses contiguous CTA chunking for L2 reuse of h / h_sf; FC1 uses Stream-K or RR.
            self.contiguous_fc2 = not self.fc1
            self.streamk_fc1 = (
                bool(streamk_fc1)
                and self.fc1
                and self.n_tile <= _STREAMK_MAX_N_TILE
                and self.kt > 1
            )
            self.const_grid = int(const_grid) if const_grid > 0 else 0

            self.mma_tiler = (MMA_M, self.n_tile, KBLK)
            self.sf_mma_tiler = (MMA_M, self.n_tile, KBLK)
            self.h_stride = self.inter
            # inter % 128 == 0 -> (inter // 32) % 4 == 0 automatically, so 4B-aligned cp.async!
            self.h_sf_stride = self.inter // SF_VEC
            self.x_sf_stride = self.hidden // SF_VEC
            self.b_stage_bytes = self.n_tile * KBLK

            self.gather_warps = max(1, self.n_tile // 32)
            self.threads = 32 * (_GATHER_WARP + self.gather_warps)
            self.epi_n = min(self.n_tile, _EPI_CHUNK)

            # Zero epilogue SMEM for BOTH FC1 and FC2!
            # Stage bytes = 128*128 (sA) + n_tile*128 (sB) + 512 (sSFA) + 512 (sSFB).
            stage_bytes = MMA_M * KBLK + self.b_stage_bytes + 2 * SF_STAGE_BYTES
            cap = smem_capacity_bytes() if smem_capacity is None else int(smem_capacity)
            # Reserve 4096 B for mbarrier array, 1024 B operand alignments, and CUTLASS driver overhead.
            self.num_stages = max(2, min(int(max_stages), (cap - 4096) // stage_bytes))

            # TMEM allocation: 2 accumulator stages (2 * n_tile) + SFA (16) + SFB (16).
            self.acc_cols = 2 * self.n_tile
            cols = self.acc_cols + 32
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
            ws_flag_addr: Int64,
            ws_parts_addr: Int64,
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
                tcgen05.CtaGroup.ONE,
                self.mma_tiler[:2],
            )
            a_layout = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, cutlass.Int8, S)
            b_layout = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, S
            )
            sfa_layout = blockscaled_utils.make_smem_layout_sfa(
                tiled_mma, self.sf_mma_tiler, SF_VEC, S
            )
            sfb_layout = blockscaled_utils.make_smem_layout_sfb(
                tiled_mma, self.sf_mma_tiler, SF_VEC, S
            )
            cl = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))
            a = cute.make_tensor(
                w_ptr,
                cute.make_ordered_layout((self.m_dim, self.k_dim, num_experts), order=(1, 0, 2)),
            )
            sfa = cute.make_tensor(
                w_sf_ptr, blockscaled_utils.tile_atom_to_shape_SF(a.shape, SF_VEC)
            )
            a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), tiled_mma.thr_id)
            a_one = cute.slice_(a_layout, (None, None, None, 0))
            sfa_one = cute.slice_(sfa_layout, (None, None, None, 0))
            tma_a, tA = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, a, a_one, self.mma_tiler, tiled_mma, cl.shape, internal_type=cutlass.Int8
            )
            tma_sfa, tSFA = cute.nvgpu.make_tiled_tma_atom_A(
                a_op,
                sfa,
                sfa_one,
                self.sf_mma_tiler,
                tiled_mma,
                cl.shape,
                internal_type=cutlass.Int16,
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
                acc_full: cute.struct.MemRange[cutlass.Int64, 2]
                acc_empty: cute.struct.MemRange[cutlass.Int64, 2]
                tmem_ready: cutlass.Int64
                tmem_free: cutlass.Int64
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
                ws_flag_addr,
                ws_parts_addr,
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
                cluster=(1, 1, 1),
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
            ws_flag_addr: Int64,
            ws_parts_addr: Int64,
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
            bid = Int32(bid_)
            nctas = Int32(nctas_)

            st = utils.SmemAllocator().allocate(self.shared_storage)
            if warp == _TMA_WARP:
                cpasync.prefetch_descriptor(tma_a)
                cpasync.prefetch_descriptor(tma_sfa)
                with cute.arch.elect_one():
                    for i in cutlass.range_constexpr(S):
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

            if cutlass.const_expr(not self.early_weights):
                griddepcontrol_wait()
                if cutlass.const_expr(self.early_release):
                    griddepcontrol_launch_dependents()

            nt = Int32(num_tiles[0])
            if warp == _TMA_WARP:
                self._produce_weights(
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
                    bid,
                    nctas,
                )
            elif warp >= _GATHER_WARP:
                self._produce_tokens(
                    st,
                    x_addr,
                    x_sf_addr,
                    h_addr,
                    h_sf_addr,
                    tile_limit,
                    p2t,
                    nt,
                    bid,
                    nctas,
                    warp - _GATHER_WARP,
                )
            elif warp == _MMA_WARP:
                self._mma(st, tiled_mma, a_layout, b_layout, sfa_layout, sfb_layout, nt, bid, nctas)
            elif warp < _EPI_WARPS:
                if cutlass.const_expr(self.early_weights):
                    griddepcontrol_wait()
                self._epilogue(
                    st,
                    tiled_mma,
                    tile_limit,
                    h_addr,
                    h_sf_addr,
                    y_addr,
                    ws_flag_addr,
                    ws_parts_addr,
                    nt,
                    bid,
                    nctas,
                    tidx,
                )

            if cutlass.const_expr(not self.early_release):
                griddepcontrol_launch_dependents()

        @cute.jit
        def _unit(self, u: Int32):
            c = u // self.mt
            return c, u - c * self.mt

        @cute.jit
        def _cta_chunk(self, nt: Int32, bid: Int32, nctas: Int32):
            total = nt * self.mt
            if cutlass.const_expr(self.const_grid > 0):
                G = self.const_grid
                base = total // G
                rem = total - base * G
            else:
                base = total // nctas
                rem = total - base * nctas
            u_start = bid * base + cutlass.min(bid, rem)
            u_end = (bid + 1) * base + cutlass.min(bid + 1, rem)
            return u_start, u_end

        @cute.jit
        def _cta_k_slice(self, nt: Int32, bid: Int32, nctas: Int32):
            """Hybrid Stream-K-first / round-robin data-parallel-last partition for low-M FC1."""
            total_u = nt * self.mt
            if cutlass.const_expr(self.const_grid > 0):
                G = self.const_grid
                full_waves = total_u // G
                rem_u = total_u - full_waves * G
                sk_units = Int32(0)
                if rem_u > 0:
                    if full_waves >= 2:
                        sk_units = G + rem_u
                    elif full_waves == 1:
                        if rem_u < _STREAMK_TAIL_REM_MAX:
                            sk_units = total_u
                k_sk = sk_units * self.kt
                base = k_sk // G
                rem = k_sk - base * G
            else:
                full_waves = total_u // nctas
                rem_u = total_u - full_waves * nctas
                sk_units = Int32(0)
                if rem_u > 0:
                    if full_waves >= 2:
                        sk_units = nctas + rem_u
                    elif full_waves == 1:
                        if rem_u < _STREAMK_TAIL_REM_MAX:
                            sk_units = total_u
                k_sk = sk_units * self.kt
                base = k_sk // nctas
                rem = k_sk - base * nctas
            k_begin = bid * base + cutlass.min(bid, rem)
            k_end = (bid + 1) * base + cutlass.min(bid + 1, rem)
            return k_begin, k_end, sk_units

        # ------------------------------------------------------------------ weight producer
        @cute.jit
        def _a_partition(self, st, tiled_mma, tma_a, mA, tma_sfa, mSFA, a_layout, sfa_layout, cl):
            sA = st.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
            sSFA = st.sSFA.get_tensor(sfa_layout)
            thr_mma = tiled_mma.get_slice(0)
            tiler = cute.slice_(self.mma_tiler, (None, 0, None))
            sf_tiler = cute.slice_(self.sf_mma_tiler, (None, 0, None))
            tCgA = thr_mma.partition_A(cute.local_tile(mA, tiler, (None, None, None)))
            tCgSFA = thr_mma.partition_A(cute.local_tile(mSFA, sf_tiler, (None, None, None)))
            a_cta = cute.make_layout(cute.slice_(cl, (0, 0, None, 0)).shape)
            tAsA, tAgA = cpasync.tma_partition(
                tma_a, 0, a_cta, cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3)
            )
            tAsSFA, tAgSFA = cpasync.tma_partition(
                tma_sfa, 0, a_cta, cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3)
            )
            return tAsA, tAgA, cute.filter_zeros(tAsSFA), cute.filter_zeros(tAgSFA)

        @cute.jit
        def _produce_weights(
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
            bid: Int32,
            nctas: Int32,
        ):
            S = self.num_stages
            full, empty = st.full.data_ptr(), st.empty.data_ptr()
            tAsA, tAgA, tAsSFA, tAgSFA = self._a_partition(
                st, tiled_mma, tma_a, mA, tma_sfa, mSFA, a_layout, sfa_layout, cl
            )
            s = Int32(0)
            empty_phase = Int32(1)
            g_step = Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas

            if cutlass.const_expr(self.contiguous_fc2):
                u, u_end = self._cta_chunk(nt, bid, nctas)
                if u < u_end:
                    c, mi = self._unit(u)
                    e = Int32(tile_expert[c])
                    while u < u_end:
                        for kk in cutlass.range(0, self.kt, 1, unroll=1):
                            mbarrier_test_wait_cta(empty + s, empty_phase)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(full + s, self.tx_bytes)
                            cute.copy(
                                tma_a,
                                tAgA[(None, mi, kk, e)],
                                tAsA[(None, s)],
                                tma_bar_ptr=full + s,
                                cache_policy=Int64(EVICT_FIRST),
                            )
                            cute.copy(
                                tma_sfa,
                                tAgSFA[(None, mi, kk, e)],
                                tAsSFA[(None, s)],
                                tma_bar_ptr=full + s,
                                cache_policy=Int64(EVICT_FIRST),
                            )
                            s = s + 1
                            if s == S:
                                s = Int32(0)
                                empty_phase = empty_phase ^ 1
                        u = u + 1
                        mi = mi + 1
                        if mi == self.mt:
                            mi = Int32(0)
                            c = c + 1
                            if u < u_end:
                                e = Int32(tile_expert[c])
            elif cutlass.const_expr(self.streamk_fc1):
                k_begin, k_end, sk_units = self._cta_k_slice(nt, bid, nctas)
                k_rem = k_end - k_begin
                end_u = nt * self.mt
                u_sk = k_begin // self.kt
                k0_sk = k_begin - u_sk * self.kt
                u_dp = sk_units + bid
                last_c = Int32(-1)
                e = Int32(0)
                while (k_rem > 0) | (u_dp < end_u):
                    u = Int32(0)
                    k0 = Int32(0)
                    k1 = Int32(self.kt)
                    if k_rem > 0:
                        u = u_sk
                        k0 = k0_sk
                        k_cnt = cutlass.min(k_rem, self.kt - k0)
                        k1 = k0 + k_cnt
                        k_rem = k_rem - k_cnt
                        k0_sk = Int32(0)
                        u_sk = u_sk + 1
                    else:
                        u = u_dp
                        u_dp = u_dp + g_step
                    c, mi = self._unit(u)
                    if c != last_c:
                        e = Int32(tile_expert[c])
                        last_c = c
                    for kk in cutlass.range(k0, k1, 1, unroll=1):
                        mbarrier_test_wait_cta(empty + s, empty_phase)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(full + s, self.tx_bytes)
                        cute.copy(
                            tma_a,
                            tAgA[(None, mi, kk, e)],
                            tAsA[(None, s)],
                            tma_bar_ptr=full + s,
                            cache_policy=Int64(EVICT_FIRST),
                        )
                        cute.copy(
                            tma_sfa,
                            tAgSFA[(None, mi, kk, e)],
                            tAsSFA[(None, s)],
                            tma_bar_ptr=full + s,
                            cache_policy=Int64(EVICT_FIRST),
                        )
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            empty_phase = empty_phase ^ 1
            else:
                u = bid
                end = nt * self.mt
                if u < end:
                    step_c = g_step // self.mt
                    step_mi = g_step - step_c * self.mt
                    last_tile = cute.size(tile_expert) - 1
                    c, mi = self._unit(u)
                    e_next = Int32(tile_expert[cutlass.min(c, last_tile)])
                    while u < end:
                        e = e_next
                        for kk in cutlass.range(0, self.kt, 1, unroll=1):
                            mbarrier_test_wait_cta(empty + s, empty_phase)
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(full + s, self.tx_bytes)
                            cute.copy(
                                tma_a,
                                tAgA[(None, mi, kk, e)],
                                tAsA[(None, s)],
                                tma_bar_ptr=full + s,
                                cache_policy=Int64(EVICT_FIRST),
                            )
                            cute.copy(
                                tma_sfa,
                                tAgSFA[(None, mi, kk, e)],
                                tAsSFA[(None, s)],
                                tma_bar_ptr=full + s,
                                cache_policy=Int64(EVICT_FIRST),
                            )
                            s = s + 1
                            if s == S:
                                s = Int32(0)
                                empty_phase = empty_phase ^ 1
                        u = u + g_step
                        c = c + step_c
                        mi = mi + step_mi
                        if mi >= self.mt:
                            mi = mi - self.mt
                            c = c + 1
                        e_next = Int32(tile_expert[cutlass.min(c, last_tile)])

        # ------------------------------------------------------------------ token gather
        @cute.jit
        def _token_sources_shfl(
            self,
            c: Int32,
            base: Int64,
            sf_base: Int64,
            row_bytes: cutlass.Constexpr,
            sf_row_bytes: cutlass.Constexpr,
            tile_limit,
            p2t,
            lane: Int32,
            r_first: Int32,
            src,
            ok,
        ):
            """Coalesced single-load ``p2t`` broadcast via ``shfl.sync.idx.b32``."""
            n_tile = self.n_tile
            rows_w = min(32, n_tile)
            cpr = KBLK // 16  # 8
            cpl = rows_w * cpr // 32
            row0 = c * n_tile
            lim = Int32(tile_limit[c])
            p_lane = row0 + r_first + lane
            if cutlass.const_expr(self.fc1):
                tok_lane = Int32(p2t[cutlass.min(p_lane, row0 + n_tile - 1)])
                if cutlass.const_expr(self.p2t_shift > 0):
                    tok_lane = tok_lane >> self.p2t_shift
                sf_src = sf_base + Int64(tok_lane) * sf_row_bytes
                for i in cutlass.range_constexpr(cpl):
                    idx = lane + 32 * i
                    r_loc = idx // cpr
                    tok = shfl_idx_i32(tok_lane, Int32(r_loc))
                    src[i] = base + Int64(tok) * row_bytes + Int64((idx % cpr) * 16)
                    ok[i] = row0 + r_first + r_loc < lim
            else:
                sf_src = sf_base + Int64(p_lane) * sf_row_bytes
                for i in cutlass.range_constexpr(cpl):
                    idx = lane + 32 * i
                    r_loc = idx // cpr
                    p = row0 + r_first + r_loc
                    src[i] = base + Int64(p) * row_bytes + Int64((idx % cpr) * 16)
                    ok[i] = p < lim
            sf_ok = (lane < rows_w) & (p_lane < lim)
            return sf_src, sf_ok

        @cute.jit
        def _produce_tokens(
            self,
            st,
            x_addr: Int64,
            x_sf_addr: Int64,
            h_addr: Int64,
            h_sf_addr: Int64,
            tile_limit,
            p2t,
            nt: Int32,
            bid: Int32,
            nctas: Int32,
            gw: Int32,
        ):
            S = self.num_stages
            n_tile = self.n_tile
            rows_w = min(32, n_tile)
            cpr = KBLK // 16
            cpl = rows_w * cpr // 32
            full, empty = st.full.data_ptr(), st.empty.data_ptr()
            lane = cute.arch.lane_idx()
            sb_base = st.sB.data_ptr().toint()
            sfb_base = st.sSFB.data_ptr().toint()
            src = cute.make_rmem_tensor((cpl,), Int64)
            ok = cute.make_rmem_tensor((cpl,), cutlass.Boolean)
            r_first = gw * 32
            base_addr = x_addr if self.fc1 else h_addr
            sf_base = x_sf_addr if self.fc1 else h_sf_addr
            row_bytes = self.hidden if self.fc1 else self.h_stride
            sf_row_bytes = self.x_sf_stride if self.fc1 else self.h_sf_stride
            g_step = Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas

            s = Int32(0)
            empty_phase = Int32(1)
            if cutlass.const_expr(self.contiguous_fc2):
                u, u_end = self._cta_chunk(nt, bid, nctas)
                c = Int32(0)
                mi = Int32(0)
                sf_src = Int64(0)
                sf_ok = cutlass.Boolean(False)
                if u < u_end:
                    c, mi = self._unit(u)
                    sf_src, sf_ok = self._token_sources_shfl(
                        c,
                        base_addr,
                        sf_base,
                        row_bytes,
                        sf_row_bytes,
                        tile_limit,
                        p2t,
                        lane,
                        r_first,
                        src,
                        ok,
                    )
                if cutlass.const_expr(self.early_weights):
                    griddepcontrol_wait()
                while u < u_end:
                    for kk in cutlass.range(0, self.kt, 1, unroll=1):
                        mbarrier_test_wait_cta(empty + s, empty_phase)
                        b_stage = sb_base + s * self.b_stage_bytes
                        for i in cutlass.range_constexpr(cpl):
                            if ok[i]:
                                idx = lane + 32 * i
                                n = r_first + idx // cpr
                                ch = idx % cpr
                                dst = (
                                    b_stage
                                    + (n // 8) * 1024
                                    + (n % 8) * 128
                                    + ((ch ^ (n % 8)) * 16)
                                )
                                cp_async_16_ca_l2(dst, src[i] + Int64(kk * KBLK))
                        if sf_ok:
                            n = r_first + lane
                            dst = sfb_base + s * SF_STAGE_BYTES + (n % 32) * 16 + (n // 32) * 4
                            cp_async_4_ca_l2(dst, sf_src + Int64(kk * (KBLK // SF_VEC)))
                        cute.arch.cp_async_mbarrier_arrive_noinc(full + s)
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            empty_phase = empty_phase ^ 1
                    u = u + 1
                    mi = mi + 1
                    if mi == self.mt:
                        mi = Int32(0)
                        c = c + 1
                        if u < u_end:
                            sf_src, sf_ok = self._token_sources_shfl(
                                c,
                                base_addr,
                                sf_base,
                                row_bytes,
                                sf_row_bytes,
                                tile_limit,
                                p2t,
                                lane,
                                r_first,
                                src,
                                ok,
                            )
            elif cutlass.const_expr(self.streamk_fc1):
                k_begin, k_end, sk_units = self._cta_k_slice(nt, bid, nctas)
                k_rem = k_end - k_begin
                end_u = nt * self.mt
                u_sk = k_begin // self.kt
                k0_sk = k_begin - u_sk * self.kt
                u_dp = sk_units + bid
                last_c = Int32(-1)
                sf_src = Int64(0)
                sf_ok = cutlass.Boolean(False)
                while (k_rem > 0) | (u_dp < end_u):
                    u = Int32(0)
                    k0 = Int32(0)
                    k1 = Int32(self.kt)
                    if k_rem > 0:
                        u = u_sk
                        k0 = k0_sk
                        k_cnt = cutlass.min(k_rem, self.kt - k0)
                        k1 = k0 + k_cnt
                        k_rem = k_rem - k_cnt
                        k0_sk = Int32(0)
                        u_sk = u_sk + 1
                    else:
                        u = u_dp
                        u_dp = u_dp + g_step
                    c = u // self.mt
                    if c != last_c:
                        sf_src, sf_ok = self._token_sources_shfl(
                            c,
                            base_addr,
                            sf_base,
                            row_bytes,
                            sf_row_bytes,
                            tile_limit,
                            p2t,
                            lane,
                            r_first,
                            src,
                            ok,
                        )
                        last_c = c
                    for kk in cutlass.range(k0, k1, 1, unroll=1):
                        mbarrier_test_wait_cta(empty + s, empty_phase)
                        b_stage = sb_base + s * self.b_stage_bytes
                        for i in cutlass.range_constexpr(cpl):
                            if ok[i]:
                                idx = lane + 32 * i
                                n = r_first + idx // cpr
                                ch = idx % cpr
                                dst = (
                                    b_stage
                                    + (n // 8) * 1024
                                    + (n % 8) * 128
                                    + ((ch ^ (n % 8)) * 16)
                                )
                                cp_async_16_ca_l2(dst, src[i] + Int64(kk * KBLK))
                        if sf_ok:
                            n = r_first + lane
                            dst = sfb_base + s * SF_STAGE_BYTES + (n % 32) * 16 + (n // 32) * 4
                            cp_async_4_ca_l2(dst, sf_src + Int64(kk * (KBLK // SF_VEC)))
                        cute.arch.cp_async_mbarrier_arrive_noinc(full + s)
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            empty_phase = empty_phase ^ 1
            else:
                u = bid
                end = nt * self.mt
                step_c = g_step // self.mt
                step_mi = g_step - step_c * self.mt
                c = Int32(0)
                mi = Int32(0)
                sf_src = Int64(0)
                sf_ok = cutlass.Boolean(False)
                if u < end:
                    c, mi = self._unit(u)
                    sf_src, sf_ok = self._token_sources_shfl(
                        c,
                        base_addr,
                        sf_base,
                        row_bytes,
                        sf_row_bytes,
                        tile_limit,
                        p2t,
                        lane,
                        r_first,
                        src,
                        ok,
                    )
                if cutlass.const_expr(self.early_weights):
                    griddepcontrol_wait()
                while u < end:
                    for kk in cutlass.range(0, self.kt, 1, unroll=1):
                        mbarrier_test_wait_cta(empty + s, empty_phase)
                        b_stage = sb_base + s * self.b_stage_bytes
                        for i in cutlass.range_constexpr(cpl):
                            if ok[i]:
                                idx = lane + 32 * i
                                n = r_first + idx // cpr
                                ch = idx % cpr
                                dst = (
                                    b_stage
                                    + (n // 8) * 1024
                                    + (n % 8) * 128
                                    + ((ch ^ (n % 8)) * 16)
                                )
                                cp_async_16_ca_l2(dst, src[i] + Int64(kk * KBLK))
                        if sf_ok:
                            n = r_first + lane
                            dst = sfb_base + s * SF_STAGE_BYTES + (n % 32) * 16 + (n // 32) * 4
                            cp_async_4_ca_l2(dst, sf_src + Int64(kk * (KBLK // SF_VEC)))
                        cute.arch.cp_async_mbarrier_arrive_noinc(full + s)
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            empty_phase = empty_phase ^ 1
                    u = u + g_step
                    c = c + step_c
                    mi = mi + step_mi
                    if mi >= self.mt:
                        mi = mi - self.mt
                        c = c + 1
                    if u < end:
                        sf_src, sf_ok = self._token_sources_shfl(
                            c,
                            base_addr,
                            sf_base,
                            row_bytes,
                            sf_row_bytes,
                            tile_limit,
                            p2t,
                            lane,
                            r_first,
                            src,
                            ok,
                        )

        # ------------------------------------------------------------------ MMA warp
        @cute.jit
        def _mma(
            self,
            st,
            tiled_mma,
            a_layout,
            b_layout,
            sfa_layout,
            sfb_layout,
            nt: Int32,
            bid: Int32,
            nctas: Int32,
        ):
            S = self.num_stages
            full, empty = st.full.data_ptr(), st.empty.data_ptr()
            acc_full, acc_empty = st.acc_full.data_ptr(), st.acc_empty.data_ptr()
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
                blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma, self.sf_mma_tiler, SF_VEC, sfa_one
                ),
            )
            tCtSFB = cute.make_tensor(
                cute.recast_ptr(acc_ptr + self.acc_cols + 16, dtype=cutlass.Float8E8M0FNU),
                blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma, self.sf_mma_tiler, SF_VEC, sfb_one
                ),
            )
            s2t_sfa, tCsSFA, tCtSFA_s2t = _s2t_copy_and_partition_1cta(
                st.sSFA.get_tensor(sfa_layout), tCtSFA
            )
            s2t_sfb, tCsSFB, tCtSFB_s2t = _s2t_copy_and_partition_1cta(
                st.sSFB.get_tensor(sfb_layout), tCtSFB
            )
            tCrA = tiled_mma.make_fragment_A(
                st.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
            )
            tCrB = tiled_mma.make_fragment_B(
                st.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
            )
            nkp = cute.size(tCrA, mode=[2])
            g_step = Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas

            if cutlass.const_expr(self.early_weights):
                griddepcontrol_wait()

            s = Int32(0)
            full_phase = Int32(0)
            a = Int32(0)
            acc_empty_phase = Int32(1)

            if cutlass.const_expr(self.streamk_fc1):
                k_begin, k_end, sk_units = self._cta_k_slice(nt, bid, nctas)
                k_rem = k_end - k_begin
                end_u = nt * self.mt
                u_sk = k_begin // self.kt
                k0_sk = k_begin - u_sk * self.kt
                u_dp = sk_units + bid
                while (k_rem > 0) | (u_dp < end_u):
                    k_cnt = Int32(self.kt)
                    if k_rem > 0:
                        k_cnt = cutlass.min(k_rem, self.kt - k0_sk)
                        k_rem = k_rem - k_cnt
                        k0_sk = Int32(0)
                    else:
                        u_dp = u_dp + g_step
                    mbarrier_test_wait_cta(acc_empty + a, acc_empty_phase)
                    tAcc = tAcc_base[(None, None, None, a)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _kk in cutlass.range(0, k_cnt, 1, unroll=1):
                        mbarrier_test_wait_cta(full + s, full_phase)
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
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            full_phase = full_phase ^ 1
                    with cute.arch.elect_one():
                        tcgen05.commit(acc_full + a)
                    a = a ^ 1
                    if a == 0:
                        acc_empty_phase = acc_empty_phase ^ 1
            else:
                if cutlass.const_expr(self.contiguous_fc2):
                    u, u_end = self._cta_chunk(nt, bid, nctas)
                    u_step = Int32(1)
                else:
                    u = bid
                    u_end = nt * self.mt
                    u_step = g_step
                while u < u_end:
                    mbarrier_test_wait_cta(acc_empty + a, acc_empty_phase)
                    tAcc = tAcc_base[(None, None, None, a)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for _kk in cutlass.range(0, self.kt, 1, unroll=1):
                        mbarrier_test_wait_cta(full + s, full_phase)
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
                        s = s + 1
                        if s == S:
                            s = Int32(0)
                            full_phase = full_phase ^ 1
                    with cute.arch.elect_one():
                        tcgen05.commit(acc_full + a)
                    a = a ^ 1
                    if a == 0:
                        acc_empty_phase = acc_empty_phase ^ 1
                    u = u + u_step

            mbarrier_test_wait_cta(st.tmem_free, Int32(0))
            cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols)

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
            """Zero-SMEM, zero-barrier ungated FC1 ``clamped_relu2`` + MXFP8 requant epilogue.

            Thread ``tidx = warp * 32 + lane`` owns sequential output row
            ``col = mi * 128 + warp * 32 + lane``. Each 32-lane warp is EXACTLY one 32-element
            MXFP8 scale block! Lanes 0 and 16 issue coalesced 16-byte global stores (32 B/warp =
            128 B/CTA); lane 0 writes the single UE8M0 scale byte.
            """
            col_warp = Int64(mi * MMA_M + warp * 32)
            sf_col = Int64(mi * 4 + warp)
            for i in cutlass.range_constexpr(cute.size(rAcc)):
                _r, n = tTR_cAcc[i]
                p = row0 + n
                if p < lim:
                    val = clamped_relu2_bf16_f32(rAcc[i], inv_clamp, clamp)
                    # val >= 0 always (ReLU^2), so abs(val) == val.
                    amax = val
                    amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(1)))
                    amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(2)))
                    amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(4)))
                    amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(8)))
                    amax = cute.arch.fmax(amax, shfl_xor_f32(amax, Int32(16)))
                    sf, sc = mxfp8_scale(amax, rcp448)
                    # Pack 32 contiguous E4M3 bytes: lane 4*q holds bytes [4q..4q+3],
                    # then lanes 0 and 16 gather 16 bytes each ([0..15] and [16..31]).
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
            """Zero-SMEM, zero-barrier unshuffled FC2 BF16 epilogue.

            Thread ``tidx = warp * 32 + lane`` owns sequential hidden column
            ``col = mi * 128 + warp * 32 + lane``. Lanes ``{0, 8, 16, 24}`` each pack 8 contiguous
            BF16 values (16 bytes) via 3 butterfly shuffles and issue coalesced 16-byte stores
            (64 B/warp = 256 B/CTA).
            """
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
        def _epilogue(
            self,
            st,
            tiled_mma,
            tile_limit,
            h_addr: Int64,
            h_sf_addr: Int64,
            y_addr: Int64,
            ws_flag_addr: Int64,
            ws_parts_addr: Int64,
            nt: Int32,
            bid: Int32,
            nctas: Int32,
            tidx: Int32,
        ):
            n_tile = self.n_tile
            epi_n = self.epi_n
            n_chunks = n_tile // epi_n
            acc_full, acc_empty = st.acc_full.data_ptr(), st.acc_empty.data_ptr()
            mbarrier_test_wait_cta(st.tmem_ready, Int32(0))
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

            rcp448 = rcp_approx(Float32(448.0))
            inv_clamp = Float32(self.inv_clamp)
            clamp = Float32(self.clamp_value)
            warp = tidx // 32
            lane = tidx % 32
            g_step = Int32(self.const_grid) if cutlass.const_expr(self.const_grid > 0) else nctas

            a = Int32(0)
            acc_full_phase = Int32(0)

            if cutlass.const_expr(self.contiguous_fc2):
                u, u_end = self._cta_chunk(nt, bid, nctas)
                if u < u_end:
                    c, mi = self._unit(u)
                    row0 = c * n_tile
                    lim = Int32(tile_limit[c])
                    while u < u_end:
                        mbarrier_test_wait_cta(acc_full + a, acc_full_phase)
                        for ch in cutlass.range_constexpr(n_chunks):
                            n0 = ch * epi_n
                            live = row0 + n0 < lim
                            if cutlass.const_expr(ch == n_chunks - 1):
                                cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, ch, a)], rAcc)
                                cute.arch.fence_view_async_tmem_load()
                                cute.arch.sync_warp()
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive(acc_empty + a)
                            elif live:
                                cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, ch, a)], rAcc)
                            if live:
                                self._epi_fc2_unshuffled_shfl(
                                    rAcc, tTR_cAcc, y_addr, row0 + n0, lim, mi, warp, lane
                                )
                        a = a ^ 1
                        if a == 0:
                            acc_full_phase = acc_full_phase ^ 1
                        u = u + 1
                        mi = mi + 1
                        if mi == self.mt:
                            mi = Int32(0)
                            c = c + 1
                            if u < u_end:
                                row0 = c * n_tile
                                lim = Int32(tile_limit[c])
            elif cutlass.const_expr(self.streamk_fc1):
                k_begin, k_end, sk_units = self._cta_k_slice(nt, bid, nctas)
                k_rem = k_end - k_begin
                end_u = nt * self.mt
                u_sk = k_begin // self.kt
                k0_sk = k_begin - u_sk * self.kt
                u_dp = sk_units + bid
                part_stride = Int64(n_tile * MMA_M * 4)
                last_c = Int32(-1)
                row0 = Int32(0)
                lim = Int32(0)
                while (k_rem > 0) | (u_dp < end_u):
                    u = Int32(0)
                    k0 = Int32(0)
                    k1 = Int32(self.kt)
                    if k_rem > 0:
                        u = u_sk
                        k0 = k0_sk
                        k_cnt = cutlass.min(k_rem, self.kt - k0)
                        k1 = k0 + k_cnt
                        k_rem = k_rem - k_cnt
                        k0_sk = Int32(0)
                        u_sk = u_sk + 1
                    else:
                        u = u_dp
                        u_dp = u_dp + g_step
                    c, mi = self._unit(u)
                    if c != last_c:
                        row0 = c * n_tile
                        lim = Int32(tile_limit[c])
                        last_c = c
                    mbarrier_test_wait_cta(acc_full + a, acc_full_phase)
                    cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, 0, a)], rAcc)
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(acc_empty + a)
                    if k0 > 0:
                        part_base = ws_parts_addr + Int64(bid) * part_stride
                        for i in cutlass.range_constexpr(cute.size(rAcc)):
                            r, n = tTR_cAcc[i]
                            if row0 + n < lim:
                                stg_relaxed_f32(part_base + Int64(n * MMA_M + r) * 4, rAcc[i])
                        bar_sync(_EPI_BAR, 128)
                        if tidx == 0:
                            st_release_gpu_u32(ws_flag_addr + Int64(bid) * 128, Int32(1))
                    else:
                        if k1 < self.kt:
                            p1 = bid + 1
                            if tidx == 0:
                                wait_flag_eq_and_zero_u32(ws_flag_addr + Int64(p1) * 128, Int32(1))
                            bar_sync(_EPI_BAR, 128)
                            pb1 = ws_parts_addr + Int64(p1) * part_stride
                            for i in cutlass.range_constexpr(cute.size(rAcc)):
                                r, n = tTR_cAcc[i]
                                if row0 + n < lim:
                                    rAcc[i] = rAcc[i] + ldg_relaxed_f32(
                                        pb1 + Int64(n * MMA_M + r) * 4
                                    )
                        if row0 < lim:
                            self._epi_fc1_ungated_shfl(
                                rAcc,
                                tTR_cAcc,
                                rcp448,
                                inv_clamp,
                                clamp,
                                h_addr,
                                h_sf_addr,
                                row0,
                                lim,
                                mi,
                                warp,
                                lane,
                            )
                    a = a ^ 1
                    if a == 0:
                        acc_full_phase = acc_full_phase ^ 1
            else:
                u = bid
                end = nt * self.mt
                if u < end:
                    step_c = g_step // self.mt
                    step_mi = g_step - step_c * self.mt
                    c, mi = self._unit(u)
                    while u < end:
                        row0 = c * n_tile
                        lim = Int32(tile_limit[c])
                        mbarrier_test_wait_cta(acc_full + a, acc_full_phase)
                        for ch in cutlass.range_constexpr(n_chunks):
                            n0 = ch * epi_n
                            live = row0 + n0 < lim
                            if cutlass.const_expr(ch == n_chunks - 1):
                                cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, ch, a)], rAcc)
                                cute.arch.fence_view_async_tmem_load()
                                cute.arch.sync_warp()
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive(acc_empty + a)
                            elif live:
                                cute.copy(tiled_t2r, tTR_tAcc[(None, None, None, 0, ch, a)], rAcc)
                            if live:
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
                        a = a ^ 1
                        if a == 0:
                            acc_full_phase = acc_full_phase ^ 1
                        u = u + g_step
                        c = c + step_c
                        mi = mi + step_mi
                        if mi >= self.mt:
                            mi = mi - self.mt
                            c = c + 1

            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(st.tmem_free)

    W4A8ClampedRelu2Kernel1Cta.kernel.set_name_prefix(
        W4A8ClampedRelu2Kernel1Cta.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    @functools.cache
    def _compiled_1cta(
        n_tile: int,
        inter: int,
        hidden: int,
        fc1: bool,
        clamp_value: float,
        early_weights: bool,
        early_release: bool,
        streamk_fc1: bool,
        max_stages: int,
        const_grid: int,
        p2t_shift: int = 0,
    ):
        kernel = W4A8ClampedRelu2Kernel1Cta(
            n_tile=n_tile,
            inter=inter,
            hidden=hidden,
            fc1=fc1,
            clamp_value=clamp_value,
            early_weights=early_weights,
            early_release=early_release,
            streamk_fc1=streamk_fc1,
            max_stages=max_stages,
            const_grid=const_grid,
            p2t_shift=p2t_shift,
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
            a,
            a,
            _i32_arg(i32),
            _i32_arg(i32),
            _i32_arg(i32),
            _i32_arg(i32[:1]),
            Int32(const_grid or 1),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )


def run_w4a8_clamped_relu2_1cta(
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
    workspace: Optional[torch.Tensor],
    *,
    n_tile: int,
    max_tiles: int,
    clamp_value: float = 16.0,
    early_weights: bool = False,
    early_release: bool = False,
    max_stages: int = 16,
    use_streamk: Optional[bool] = None,
    grid: Optional[int] = None,
    p2t_shift: int = 0,
) -> None:
    """Launch 1-CTA ungated W4A8 FC1 (``w1`` given) or FC2 (``w2`` given) on the current stream.

    Tensor contracts (zero-copy with ``PackedMxfp4Experts``):
    - ``w1``: ``[E_local, inter_local, hidden // 2]`` uint8 (unshuffled, ungated)
    - ``w1_sf``: 128x4 swizzled ``w1_scale_swizzled`` ``[E_local, inter_local, hidden // 32]`` uint8
    - ``w2``: ``[E_local, hidden, inter_local // 2]`` uint8 (unshuffled)
    - ``w2_sf``: 128x4 swizzled ``w2_scale_swizzled`` ``[E_local, hidden, inter_local // 32]`` uint8
    - ``x``: ``[M, hidden]`` float8_e4m3fn, ``x_sf``: ``[M, hidden // 32]`` uint8 (linear scales)
    - ``h``: ``[max_perm, inter_local]`` float8_e4m3fn, ``h_sf``: ``[max_perm, inter_local // 32]`` uint8
    - ``y``: ``[max_perm, hidden]`` bfloat16
    """
    if not _HAS_CUTEDSL:
        raise RuntimeError("run_w4a8_clamped_relu2_1cta requires cutlass CuTe-DSL runtime")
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

    sms = num_sms(w.device)
    g = int(grid) if grid is not None else sms
    kt = (hidden if fc1 else inter) // KBLK
    sk_default = (
        fc1
        and streamk_fc1_enabled()
        and int(n_tile) <= _STREAMK_MAX_N_TILE
        and kt > 1
        and int(max_tiles) * (inter // MMA_M) > g
        and workspace is not None
    )
    do_streamk = (
        sk_default
        if use_streamk is None
        else (bool(use_streamk) and fc1 and int(n_tile) <= _STREAMK_MAX_N_TILE and kt > 1)
    )
    if do_streamk:
        if g > sms:
            raise ValueError(f"Stream-K FC1 requires grid ({g}) <= num_sms ({sms})")
        if workspace is None:
            raise ValueError("Stream-K FC1 requires a zero-initialized workspace buffer")
        ws_flag_addr, ws_parts_addr = _workspace_ptrs(workspace, int(n_tile), g)
    else:
        ws_flag_addr, ws_parts_addr = 0, 0

    const_g = g if (do_streamk or not fc1) else 0
    compiled = _compiled_1cta(
        int(n_tile),
        inter,
        hidden,
        fc1,
        float(clamp_value),
        bool(early_weights) and not fc1,
        bool(early_release) and fc1,
        do_streamk,
        int(max_stages),
        const_g,
        int(p2t_shift) if fc1 else 0,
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
        Int64(ws_flag_addr),
        Int64(ws_parts_addr),
        _i32_arg(tile_expert),
        _i32_arg(tile_limit),
        _i32_arg(p2t),
        _i32_arg(num_tiles),
        Int32(g),
        cuda.CUstream(torch.cuda.current_stream(w.device).cuda_stream),
    )


__all__ = [
    "DEFAULT_HIDDEN",
    "KBLK",
    "MMA_M",
    "SF_STAGE_BYTES",
    "SF_VEC",
    "SUPPORTED_1CTA_N_TILES",
    "num_sms",
    "run_w4a8_clamped_relu2_1cta",
    "smem_capacity_bytes",
    "streamk_fc1_enabled",
    "workspace_bytes_1cta",
]
if _HAS_CUTEDSL:
    __all__.append("W4A8ClampedRelu2Kernel1Cta")
