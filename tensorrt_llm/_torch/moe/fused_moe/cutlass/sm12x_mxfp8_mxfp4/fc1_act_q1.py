# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from FlashInfer flashinfer/fused_moe/cute_dsl/blackwell_sm12x/kernel_moe_mxfp8_mxfp4_fc1_act_q1.py
# and moe_mxfp8_mxfp4_fc1_act_q1.py at d84335d8 (https://github.com/flashinfer-ai/flashinfer, Apache-2.0):
# adds device-side dynamic split-K (split_k.py) to the swap-AB (8, 128) decode tile; trimmed to that tile,
# SwiGLU, an FP8 q1 and caller-owned outputs; weight scales read from TensorRT-LLM's 128x4-swizzled tensor
# (sf128x4_config.py). The other tiles run FlashInfer's own kernel class with that SF config.
"""fc1 gate/up GEMM + SwiGLU + MXFP8 q1 quantization in one kernel (SM12x MXFP8 x MXFP4 MoE).

``fc1_act_q1`` is FlashInfer's ``cute_dsl_sm12x_fc1_act_q1_mxfp8_mxfp4`` (no autotuning) on TensorRT-LLM's
stored ``w3_w1_weight_scale`` (128x4-swizzled, read in place; ``sf128x4_config.weight_sf_cfg``): the swap-AB
(8, 128) tile runs this file's kernel, FlashInfer's kernel with device-side dynamic split-K (see
split_k.py; at S == 1 it is FlashInfer's schedule, bitwise); the (32, 128) and (64, 128) tiles run
FlashInfer's kernel class unchanged. ``fi_weight_sf=True`` (tests only) takes FlashInfer's own
(E, K/128, 4 * rows) scale layout instead, i.e. the stock kernels. ``load_a_sfa_swap``, ``load_b_sfb_swap``
and ``mma_swap`` are also the fc1 phase of fc12_fused.py.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
import torch
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import kernel_moe_mxfp8_mxfp4_fc1_act_q1 as _fi_k
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_mxfp8_mxfp4_fc1_act_q1 as _fi_op
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils import moe_epilogue, moe_scheduler
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils.sm12x_blockscaled_layout import (
    SF_M_ALIGN,
    UE8M0_PACK_NUM,
)
from flashinfer.tllm_enums import ActivationType
from flashinfer.utils import ceil_div

from . import sf128x4, split_k
from .sf128x4_config import weight_sf_cfg

GRANK_A, GRANK_B = _fi_k.GRANK_A, _fi_k.GRANK_B
ATOM_MNK = _fi_k.ATOM_MNK
is_swapab = _fi_k.is_swapab
unpack = _fi_k.unpack
_DEFAULT_QCFG = _fi_k._DEFAULT_QCFG

# FlashInfer's op surface, unmodified (the caller picks prefill tiles with these).
BK = _fi_op.BK
DEFAULT_EPI = _fi_op.DEFAULT_EPI
epi_tactics = _fi_op.epi_tactics
out_sf_shape = _fi_op.out_sf_shape
select_tile = _fi_op.select_tile


@cute.jit
def load_a_sfa_swap(
    tma_atom_a,
    tma_atom_sfa,
    tma_tensor_a,
    tma_tensor_sfa,
    sU,
    sG,
    sSFU,
    sSFG,
    tile_mnk,
    tile,
    n_gate_off,
    a_full,
    a_empty,
    a_bytes,
    sfa_bytes,
    num_sf_cycles,
    sf_stages,
    kt_per_pack,
    ab_stages,
    a_phase,
    c_begin=0,
):
    i32 = cutlass.Int32
    cluster = cute.make_layout((1, 1, 1))
    multicast = cute.make_layout(cute.slice_(cluster, (0, None, 0)).shape)
    gU_mkl = cute.local_tile(
        tma_tensor_a, cute.slice_(tile_mnk, (None, 0, None)), (None, None, None)
    )
    mG = cute.domain_offset((n_gate_off, 0, 0), tma_tensor_a)
    gG_mkl = cute.local_tile(mG, cute.slice_(tile_mnk, (None, 0, None)), (None, None, None))
    tUsU, tUgU = cpasync.tma_partition(
        tma_atom_a,
        i32(0),
        multicast,
        cute.group_modes(sU, 0, 2),
        cute.group_modes(gU_mkl, 0, 2),
    )
    tGsG, tGgG = cpasync.tma_partition(
        tma_atom_a,
        i32(0),
        multicast,
        cute.group_modes(sG, 0, 2),
        cute.group_modes(gG_mkl, 0, 2),
    )
    gSFU_ml = cute.local_tile(tma_tensor_sfa, (tile_mnk[0], 1), (None, None, None))
    mSFG = cute.domain_offset((n_gate_off, 0, 0), tma_tensor_sfa)
    gSFG_ml = cute.local_tile(mSFG, (tile_mnk[0], 1), (None, None, None))
    tUsSFU, tUgSFU = cpasync.tma_partition(
        tma_atom_sfa,
        i32(0),
        multicast,
        cute.group_modes(sSFU, 0, 2),
        cute.group_modes(gSFU_ml, 0, 2),
    )
    tGsSFG, tGgSFG = cpasync.tma_partition(
        tma_atom_sfa,
        i32(0),
        multicast,
        cute.group_modes(sSFG, 0, 2),
        cute.group_modes(gSFG_ml, 0, 2),
    )
    for sf_cycle in cutlass.range(c_begin, num_sf_cycles):
        for sf_stage in cutlass.range_constexpr(sf_stages):
            for k_in_sf in cutlass.range_constexpr(kt_per_pack):
                local_k_tile = sf_stage * kt_per_pack + k_in_sf
                global_k_tile = sf_cycle * sf_stages * kt_per_pack + local_k_tile
                stage = local_k_tile & (ab_stages - 1)
                cute.arch.mbarrier_wait(a_empty + stage, a_phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(a_full + stage, a_bytes + sfa_bytes)
                cute.copy(
                    tma_atom_a,
                    tUgU[(None, tile.m_block, global_k_tile, tile.group)],
                    tUsU[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                )
                cute.copy(
                    tma_atom_a,
                    tGgG[(None, tile.m_block, global_k_tile, tile.group)],
                    tGsG[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                )
                cute.copy(
                    tma_atom_sfa,
                    tUgSFU[(None, tile.m_block, global_k_tile, tile.group)],
                    tUsSFU[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                )
                cute.copy(
                    tma_atom_sfa,
                    tGgSFG[(None, tile.m_block, global_k_tile, tile.group)],
                    tGsSFG[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                )
                if cutlass.const_expr(stage == ab_stages - 1):
                    a_phase ^= 1
    return a_phase


@cute.jit
def load_b_sfb_swap(
    tma_atom_b,
    tma_atom_sfb,
    tma_tensor_b,
    tma_tensor_sfb,
    sB,
    sSFB,
    tile_mnk,
    tile,
    b_full,
    b_empty,
    b_bytes,
    sfb_bytes,
    num_sf_cycles,
    sf_stages,
    kt_per_pack,
    ab_stages,
    b_phase,
    c_begin=0,
):
    i32 = cutlass.Int32
    cluster = cute.make_layout((1, 1, 1))
    multicast = cute.make_layout(cute.slice_(cluster, (0, None, 0)).shape)
    mB = cute.domain_offset((tile.m_offset, 0), tma_tensor_b)
    gB_nkl = cute.local_tile(mB, cute.slice_(tile_mnk, (0, None, None)), (None, None))
    tBsB, tBgB = cpasync.tma_partition(
        tma_atom_b,
        i32(0),
        multicast,
        cute.group_modes(sB, 0, 2),
        cute.group_modes(gB_nkl, 0, 2),
    )
    sf_m_off = (tile.m_offset + tile.group * i32(SF_M_ALIGN - 1)) & i32(-SF_M_ALIGN)
    mSFB = cute.domain_offset((sf_m_off, 0, 0), tma_tensor_sfb)
    gSFB_nl = cute.local_tile(mSFB, (tile_mnk[1], 1), (None, None, None))
    tBsSFB, tBgSFB = cpasync.tma_partition(
        tma_atom_sfb,
        i32(0),
        multicast,
        cute.group_modes(sSFB, 0, 2),
        cute.group_modes(gSFB_nl, 0, 2),
    )
    for sf_cycle in cutlass.range(c_begin, num_sf_cycles):
        for sf_stage in cutlass.range_constexpr(sf_stages):
            global_sf_stage = sf_cycle * sf_stages + sf_stage
            for k_in_sf in cutlass.range_constexpr(kt_per_pack):
                local_k_tile = sf_stage * kt_per_pack + k_in_sf
                global_k_tile = sf_cycle * sf_stages * kt_per_pack + local_k_tile
                stage = local_k_tile & (ab_stages - 1)
                cute.arch.mbarrier_wait(b_empty + stage, b_phase)
                tx_bytes = b_bytes
                if cutlass.const_expr(k_in_sf == 0):
                    tx_bytes += sfb_bytes
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(b_full + stage, tx_bytes)
                if cutlass.const_expr(k_in_sf == 0):
                    cute.copy(
                        tma_atom_sfb,
                        tBgSFB[(None, tile.n_block, global_sf_stage, 0)],
                        tBsSFB[(None, sf_stage)],
                        tma_bar_ptr=b_full + stage,
                    )
                cute.copy(
                    tma_atom_b,
                    tBgB[(None, tile.n_block, global_k_tile)],
                    tBsB[(None, stage)],
                    tma_bar_ptr=b_full + stage,
                )
                if cutlass.const_expr(stage == ab_stages - 1):
                    b_phase ^= 1
    return b_phase


@cute.jit
def mma_swap(
    tiledmma,
    mma_cfg,
    sf_cfg,
    sU,
    sG,
    sB,
    sSFU,
    sSFG,
    sSFB,
    tile_mn,
    bk,
    acc_dtype,
    a_dtype,
    b_dtype,
    unpack_bits,
    tidx,
    a_full,
    a_empty,
    b_full,
    b_empty,
    num_sf_cycles,
    sf_stages,
    kt_per_pack,
    ab_stages,
    a_phase,
    b_phase,
):
    """FlashInfer's mma_swap without the activation: the caller applies it after the split-K
    reduction, so this returns both (up, gate) accumulators."""
    bm, bn = tile_mn
    thr = tiledmma.get_slice(tidx)
    tCrU = tiledmma.make_fragment_A(thr.partition_A(sU)[None, None, None, 0])
    tCrG = tiledmma.make_fragment_A(thr.partition_A(sG)[None, None, None, 0])
    tCrB = tiledmma.make_fragment_B(thr.partition_B(sB)[None, None, None, 0])
    shape_c = tiledmma.partition_shape_C((bm, bn))
    acc_u = cute.make_rmem_tensor(shape_c, acc_dtype)
    acc_g = cute.make_rmem_tensor(shape_c, acc_dtype)
    s2r_a = mma_cfg.make_s2r_a(tiledmma, a_dtype, False, unpack_bits)
    s2r_b = mma_cfg.make_s2r_b(tiledmma, b_dtype, False)
    thr_a, thr_b = s2r_a.get_slice(tidx), s2r_b.get_slice(tidx)
    tCrU_v, tCrG_v, tCrB_v = thr_a.retile(tCrU), thr_a.retile(tCrG), thr_b.retile(tCrB)
    s2r_sfa = sf_cfg.make_s2r_sf(
        sf_cfg.get_layoutSFA_TV(tiledmma), (cute.size(tiledmma.permutation_mnk[0]), 1)
    )
    s2r_sfb = sf_cfg.make_s2r_sf(
        sf_cfg.get_layoutSFB_TV(tiledmma), (cute.size(tiledmma.permutation_mnk[1]), 1)
    )
    thr_sfa, thr_sfb = s2r_sfa.get_slice(tidx), s2r_sfb.get_slice(tidx)
    tCrSFU = sf_cfg.partition_fragment_SFA(cute.slice_(sSFU, (None, None, 0)), thr, tidx)
    tCrSFU_frg = sf_cfg.make_sfa_ue8m0_view(tCrSFU, bk)
    tCrSFG = sf_cfg.partition_fragment_SFA(cute.slice_(sSFG, (None, None, 0)), thr, tidx)
    tCrSFG_frg = sf_cfg.make_sfa_ue8m0_view(tCrSFG, bk)
    tCrSFB = sf_cfg.partition_fragment_SFB(cute.slice_(sSFB, (None, None, 0)), thr, tidx)
    tCrSFB_frg = sf_cfg.make_sfb_ue8m0_view(tCrSFB, bk)
    k_blocks = cute.size(tCrU_v, mode=[2])

    acc_u.fill(0.0)
    acc_g.fill(0.0)
    for _sf_cycle in cutlass.range(0, num_sf_cycles):
        for sf_stage in cutlass.range_constexpr(sf_stages):
            for k_in_sf in cutlass.range_constexpr(kt_per_pack):
                s = (sf_stage * kt_per_pack + k_in_sf) & (ab_stages - 1)
                cute.arch.mbarrier_wait(a_full + s, a_phase)
                cute.copy(
                    s2r_sfa,
                    thr_sfa.partition_S(cute.slice_(sSFU, (None, None, s))),
                    thr_sfa.retile(tCrSFU),
                )
                cute.copy(
                    s2r_sfa,
                    thr_sfa.partition_S(cute.slice_(sSFG, (None, None, s))),
                    thr_sfa.retile(tCrSFG),
                )
                cute.arch.mbarrier_wait(b_full + s, b_phase)
                if cutlass.const_expr(k_in_sf == 0):
                    cute.copy(
                        s2r_sfb,
                        thr_sfb.partition_S(cute.slice_(sSFB, (None, None, sf_stage))),
                        thr_sfb.retile(tCrSFB),
                    )
                tUsU_s = thr_a.partition_S(sU)[None, None, None, s]
                tGsG_s = thr_a.partition_S(sG)[None, None, None, s]
                tBsB_s = thr_b.partition_S(sB)[None, None, None, s]
                for k in cutlass.range_constexpr(0, k_blocks):
                    cute.copy(s2r_a, tUsU_s[None, None, k], tCrU_v[None, None, k])
                    cute.copy(s2r_a, tGsG_s[None, None, k], tCrG_v[None, None, k])
                    cute.copy(s2r_b, tBsB_s[None, None, k], tCrB_v[None, None, k])
                unpack(tCrU)
                unpack(tCrG)
                for k_block in cutlass.range_constexpr(0, k_blocks):
                    cute.gemm(
                        tiledmma,
                        acc_u,
                        [tCrU[None, None, k_block], tCrSFU_frg[None, None, k_block, 0]],
                        [
                            tCrB[None, None, k_block],
                            tCrSFB_frg[None, None, k_block, k_in_sf],
                        ],
                        acc_u,
                    )
                    cute.gemm(
                        tiledmma,
                        acc_g,
                        [tCrG[None, None, k_block], tCrSFG_frg[None, None, k_block, 0]],
                        [
                            tCrB[None, None, k_block],
                            tCrSFB_frg[None, None, k_block, k_in_sf],
                        ],
                        acc_g,
                    )
                cute.arch.mbarrier_arrive(a_empty + s)
                cute.arch.mbarrier_arrive(b_empty + s)
                if cutlass.const_expr(s == ab_stages - 1):
                    a_phase ^= 1
                    b_phase ^= 1

    return acc_u, acc_g, a_phase, b_phase


class CuteDslSm120MoeMxfp8Mxfp4Fc1ActQ1SplitK:
    """FlashInfer's CuteDslSm120MoeMxfp8Mxfp4Fc1ActQ1 for the swap-AB tile, with dynamic split-K."""

    def __init__(self, cfg, grid_x, qcfg=_DEFAULT_QCFG):
        assert cfg.mma.swap_ab, "split-K fc1_act_q1 serves the swap-AB decode tile only"
        self.cfg = cfg
        self.grid_x = grid_x
        self.qcfg = qcfg
        self.split_max = split_k.MAX_SPLITS
        self.split_min = split_k.MIN_SPLITS
        self.mma = cfg.mma
        self.sf = cfg.load_sf
        bk = cfg.TILE[2]
        group_extent = cfg.TILE[0]
        assert group_extent == GRANK_A, (
            f"bm {group_extent} != grank_a {GRANK_A}: one work item must own "
            f"a whole quant group, or amax would have to reduce across CTAs"
        )
        atoms_m = cfg.TILE[0] // cfg.mma.num_warp_m // ATOM_MNK[0]
        assert atoms_m == 1, (
            f"bm {cfg.TILE[0]} over {cfg.mma.num_warp_m} M-warps gives {atoms_m} atoms per thread in "
            f"M; epi_quant_s2r_stg's mrows=2 slices one atom, so two rows would fold into one amax"
        )
        kt_fine = self.sf.k_tiles_per_pack_a(bk)
        assert kt_fine == 1, (
            f"tile-K {bk} puts {kt_fine} k-tiles in one fine-side SF pack; that side shares the A/B "
            f"ring and needs exactly one"
        )
        kt_per_coarse_cycle = self.sf.sfb_stages(cfg.ab_stage, bk) * self.sf.k_tiles_per_pack_b(bk)
        assert kt_per_coarse_cycle % cfg.ab_stage == 0, (
            f"the A/B ring of {cfg.ab_stage} does not divide the {kt_per_coarse_cycle} k-tiles of one "
            f"coarse-SF cycle; every stage index in the k-loop is a trace-time constant that has to "
            f"repeat with that cycle"
        )

    @cute.jit
    def __call__(
        self,
        gA: cute.Tensor,
        gB_u8: cute.Tensor,
        gSFA_u8: cute.Tensor,
        gSFB_u8: cute.Tensor,
        gD: cute.Tensor,
        gSFQ_u8: cute.Tensor,
        offsets: cute.Tensor,
        gSplit: cute.Tensor,
        gCnt: cute.Tensor,
        stream,
    ):
        cfg = self.cfg
        tiledmma = cfg.mma.make_tiled_mma(cfg.TILE)
        tiled_r2s = cfg.epi.make_tiled_r2s(tiledmma)
        gB_e = cute.recast_tensor(gB_u8, cutlass.Float4E2M1FN)
        E, N2, K = (
            cute.size(gB_e, mode=[0]),
            cute.size(gB_e, mode=[1]),
            cute.size(gB_e, mode=[2]),
        )
        gW = cute.make_tensor(gB_e.iterator, cute.make_layout((N2, K, E), stride=(K, 1, N2 * K)))
        m_padded_sf = cute.size(gSFA_u8, mode=[1])
        sf_dtype = cfg.load_sf.sf_dtype
        # swap-AB: A = weights (U/G halves), B = activations
        t_a, t_b = gW, gA
        tok_ptr = cute.recast_ptr(gSFA_u8.iterator, dtype=sf_dtype)
        wgt_ptr = cute.recast_ptr(gSFB_u8.iterator, dtype=sf_dtype)
        gSFA = cute.make_tensor(wgt_ptr, self.sf.deduce_sfa_layout(N2, K, E))
        gSFB = cute.make_tensor(tok_ptr, self.sf.deduce_sfb_layout(m_padded_sf, K, 1))
        a_layout = cutlass.utils.LayoutEnum.from_tensor(t_a)
        b_layout = cutlass.utils.LayoutEnum.from_tensor(t_b)
        assert a_layout.is_k_major_a() and b_layout.is_k_major_b(), "LoadABConfig is k-major only"
        a_smem = cfg.load_ab.make_smem_layout_a()
        b_smem = cfg.load_ab.make_smem_layout_b()
        epi_smem = cfg.epi.make_smem_layout(cfg.TILE)

        bm, bn, bk = cfg.TILE[0], cfg.TILE[1], cfg.TILE[2]
        sfa_stages = cfg.load_sf.sfa_stages(cfg.ab_stage, bk)
        sfb_stages = cfg.load_sf.sfb_stages(cfg.ab_stage, bk)
        sfa_smem = cfg.load_sf.make_smem_layout_sfa(bm, sfa_stages)
        sfb_smem = cfg.load_sf.make_smem_layout_sfb(bn, sfb_stages)

        tma_atom_a, tma_tensor_a = cfg.load_ab.make_tma_atom_a(t_a, a_smem)
        tma_atom_b, tma_tensor_b = cfg.load_ab.make_tma_atom_b(t_b, b_smem)
        tma_atom_sfa, tma_tensor_sfa = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            gSFA,
            cute.slice_(sfa_smem, (None, None, 0)),
            (bm, 1),
            num_multicast=1,
        )
        tma_atom_sfb, tma_tensor_sfb = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            gSFB,
            cute.slice_(sfb_smem, (None, None, 0)),
            (bn, 1),
            num_multicast=1,
        )

        gate_smem, gate_sf_smem, solo_smem = a_smem, sfa_smem, b_smem
        gate_dtype, solo_dtype = cfg.load_ab.a_smem_dtype, cfg.load_ab.b_smem_dtype
        coarse_sf_smem = sfb_smem
        gate_sf_bytes = cute.size_in_bytes(sf_dtype, cute.slice_(gate_sf_smem, (None, None, 0)))
        coarse_sf_bytes = cute.size_in_bytes(sf_dtype, cute.slice_(coarse_sf_smem, (None, None, 0)))
        self.a_bytes = 2 * cfg.load_ab.tma_bytes_a
        self.sfa_bytes = 2 * gate_sf_bytes
        self.b_bytes = cfg.load_ab.tma_bytes_b
        self.sfb_bytes = coarse_sf_bytes

        epi_empty_bars = cfg.epi.num_empty_barriers
        epi_elems = cute.cosize(epi_smem) if cfg.owns_epi_smem else 0
        # FlashInfer's storage, field for field (its quant exchange buffer is empty at this tile).
        xchg_elems = 0

        @cute.struct
        class SharedStorage:
            xchg: cute.struct.MemRange[cfg.ACC, xchg_elems]
            a_full: cute.struct.MemRange[cfg.I64, cfg.ab_stage]
            a_empty: cute.struct.MemRange[cfg.I64, cfg.ab_stage]
            b_full: cute.struct.MemRange[cfg.I64, cfg.ab_stage]
            b_empty: cute.struct.MemRange[cfg.I64, cfg.ab_stage]
            epi_empty: cute.struct.MemRange[cfg.I64, epi_empty_bars]
            sfull: cute.struct.MemRange[cfg.I64, cfg.sched_stages]
            sempty: cute.struct.MemRange[cfg.I64, cfg.sched_stages]
            work: cute.struct.MemRange[cfg.I32, cfg.sched_stages * cfg.fields]
            sA: cute.struct.Align[cute.struct.MemRange[solo_dtype, cute.cosize(solo_smem)], 128]
            sU: cute.struct.Align[cute.struct.MemRange[gate_dtype, cute.cosize(gate_smem)], 128]
            sG: cute.struct.Align[cute.struct.MemRange[gate_dtype, cute.cosize(gate_smem)], 128]
            sSFU: cute.struct.Align[
                cute.struct.MemRange[cfg.load_sf.sf_dtype, cute.cosize(gate_sf_smem)],
                128,
            ]
            sSFG: cute.struct.Align[
                cute.struct.MemRange[cfg.load_sf.sf_dtype, cute.cosize(gate_sf_smem)],
                128,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[cfg.load_sf.sf_dtype, cute.cosize(coarse_sf_smem)],
                128,
            ]
            sC: cute.struct.Align[cute.struct.MemRange[cfg.epi.out_dtype, epi_elems], 128]

        smem_size = SharedStorage.size_in_bytes()  # type: ignore[attr-defined]
        assert cfg.smem_bytes <= smem_size <= cfg.smem_bytes + cfg.MBAR_RESERVE, (
            f"smem model {cfg.smem_bytes} B vs allocated {smem_size} B"
        )

        self.storage = SharedStorage
        self.kernel(
            tiledmma,
            tiled_r2s,
            tma_atom_a,
            tma_atom_b,
            tma_atom_sfa,
            tma_atom_sfb,
            tma_tensor_a,
            tma_tensor_b,
            tma_tensor_sfa,
            tma_tensor_sfb,
            gD,
            gSFQ_u8,
            offsets,
            gSplit,
            gCnt,
            a_smem,
            b_smem,
            sfa_smem,
            sfb_smem,
            epi_smem,
        ).launch(
            grid=[self.grid_x, 1, 1],
            block=[cfg.threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=cfg.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiledmma,
        tiled_r2s,
        tma_atom_a,
        tma_atom_b,
        tma_atom_sfa,
        tma_atom_sfb,
        tma_tensor_a: cute.Tensor,
        tma_tensor_b: cute.Tensor,
        tma_tensor_sfa: cute.Tensor,
        tma_tensor_sfb: cute.Tensor,
        gD: cute.Tensor,
        gSFQ_u8: cute.Tensor,
        offsets: cute.Tensor,
        gSplit: cute.Tensor,
        gCnt: cute.Tensor,
        a_smem,
        b_smem,
        sfa_smem,
        sfb_smem,
        epi_smem,
    ):
        cfg = self.cfg
        epi_empty_bars = cfg.epi.num_empty_barriers
        i32 = cutlass.Int32
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        bm, bn, bk = cfg.TILE[0], cfg.TILE[1], cfg.TILE[2]
        pm, pn = bn, bm  # swap-AB: tokens are the tile's N
        M, N = cute.size(gD, mode=[0]), cute.size(gD, mode=[1])
        sfq_m_padded = cute.size(gSFQ_u8, mode=[1]) // UE8M0_PACK_NUM
        gSFQ = cute.make_tensor(
            gSFQ_u8.iterator,
            cute.make_layout(
                (cute.size(gSFQ_u8, mode=[0]), sfq_m_padded, UE8M0_PACK_NUM),
                stride=(UE8M0_PACK_NUM * sfq_m_padded, UE8M0_PACK_NUM, 1),
            ),
        )
        K = cute.size(tma_tensor_b, mode=[1])
        num_groups = cute.size(offsets, mode=[0]) - 1
        num_n_blocks = ceil_div(N, pn)
        gD_t = cute.make_tensor(gD.iterator, cute.make_layout((N, M), stride=(1, N)))
        grank_c = self.sf.grank_b
        kt_per_pack_c = self.sf.k_tiles_per_pack_b(bk)
        sf_stages = self.sf.sfb_stages(cfg.ab_stage, bk)
        num_sf_cycles = ceil_div(K, grank_c * self.sf.PACK_NSF * sf_stages)

        smem = cutlass.utils.SmemAllocator()
        stg = smem.allocate(self.storage)
        gate_smem, solo_smem = a_smem, b_smem
        gate_sf_smem, coarse_sf_smem = sfa_smem, sfb_smem
        sA = stg.sA.get_tensor(solo_smem.outer, swizzle=solo_smem.inner)
        sU = stg.sU.get_tensor(gate_smem.outer, swizzle=gate_smem.inner)
        sG = stg.sG.get_tensor(gate_smem.outer, swizzle=gate_smem.inner)
        sSFU = stg.sSFU.get_tensor(gate_sf_smem)
        sSFG = stg.sSFG.get_tensor(gate_sf_smem)
        sSFA = stg.sSFA.get_tensor(coarse_sf_smem)
        if cutlass.const_expr(cfg.epi.HAS_R2S):
            if cutlass.const_expr(cfg.union_smem):
                sC_stages = cute.make_tensor(
                    cute.recast_ptr(stg.sA.data_ptr(), dtype=cfg.epi.out_dtype),
                    epi_smem,
                )
            else:
                sC_stages = stg.sC.get_tensor(epi_smem.outer, swizzle=epi_smem.inner)
            sC = cute.slice_(sC_stages, (None, None, 0))
        a_full, a_empty = stg.a_full.data_ptr(), stg.a_empty.data_ptr()
        b_full, b_empty = stg.b_full.data_ptr(), stg.b_empty.data_ptr()
        epi_empty = stg.epi_empty.data_ptr() if cutlass.const_expr(epi_empty_bars > 0) else None
        sfull, sempty = stg.sfull.data_ptr(), stg.sempty.data_ptr()
        sWork = stg.work.get_tensor(cute.make_layout((cfg.sched_stages, cfg.fields)))

        if warp_idx == 0:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(cfg.ab_stage):
                    cute.arch.mbarrier_init(a_full + s, 1)
                    cute.arch.mbarrier_init(a_empty + s, cfg.mma_threads)
                    cute.arch.mbarrier_init(b_full + s, 1)
                    cute.arch.mbarrier_init(b_empty + s, cfg.mma_threads)
                for s in cutlass.range_constexpr(epi_empty_bars):
                    cute.arch.mbarrier_init(epi_empty + s, cfg.epi.empty_barrier_arrivals)
                for s in cutlass.range_constexpr(cfg.sched_stages):
                    cute.arch.mbarrier_init(sfull + s, 1)
                    cute.arch.mbarrier_init(sempty + s, cfg.num_sched_consumers)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        swap_threads_m = cfg.epi.s2g_threads_n(cfg.TILE)
        swap_n_store = cfg.epi.num_store_threads
        tiled_s2r = cfg.epi.make_tiled_s2r(cfg.TILE)
        split_act = cfg.activation

        if cfg.is_prod_wg(warp_idx):
            cute.arch.setmaxregister_decrease(cfg.reg_prod)

            if warp_idx == cfg.sched_warp:
                # Dynamic split-K: S from the live tile count T (no host sync).
                prod = moe_scheduler.MoeSchedProducer.create(cfg.sched_stages)
                # Count loads and the scheduler's own loads are issued back to back,
                # before either is used, so the count adds no round trip.
                cl = split_k.count_loads(offsets, num_groups)
                sched = moe_scheduler.MoeTileScheduler.create(
                    pm, num_groups, num_n_blocks, self.grid_x, bidx, offsets
                )
                mb_lane = split_k.count_m_blocks_lane(
                    cl[0],
                    cl[1],
                    cl[2],
                    cl[3],
                    cl[4],
                    cl[5],
                    cl[6],
                    cl[7],
                    offsets,
                    num_groups,
                    pm,
                )
                T_k = split_k.warp_total(mb_lane) * num_n_blocks
                has, e, m_tile, n_tile, m_off, m_bnd = sched.get_next_block(offsets)
                S_k = split_k.choose_splits(
                    T_k, self.grid_x, self.split_max, num_sf_cycles, self.split_min
                )
                if S_k == i32(1):
                    while has:
                        prod.publish(
                            sWork,
                            sfull,
                            sempty,
                            moe_scheduler.MoeWorkTile(n_tile, m_tile, e, m_off, m_bnd, i32(1)),
                        )
                        has, e, m_tile, n_tile, m_off, m_bnd = sched.get_next_block(offsets)
                else:
                    # T * S <= grid: CTA bidx owns unit bidx = (tile bidx // S,
                    # slice bidx % S) and nothing else.
                    if bidx < T_k * S_k:
                        sched2 = moe_scheduler.MoeTileScheduler.create(
                            pm, num_groups, num_n_blocks, 1, bidx // S_k, offsets
                        )
                        has2, e, m_tile, n_tile, m_off, m_bnd = sched2.get_next_block(offsets)
                        prod.publish(
                            sWork,
                            sfull,
                            sempty,
                            moe_scheduler.MoeWorkTile(
                                n_tile, m_tile, e, m_off, m_bnd, i32(1) + (S_k << 16)
                            ),
                        )
                prod.publish_sentinel(sWork, sfull, sempty)

            if warp_idx == cfg.load_warp_0:
                cons = moe_scheduler.MoeSchedConsumer.create(cfg.sched_stages)
                tile = cons.get_next_tile(sWork, sfull, sempty)
                a_phase = i32(1)
                while tile.valid != i32(0):
                    c_lo, c_hi = split_k.cycle_range(tile.valid, bidx, num_sf_cycles)
                    a_phase = load_a_sfa_swap(
                        tma_atom_a,
                        tma_atom_sfa,
                        tma_tensor_a,
                        tma_tensor_sfa,
                        sU,
                        sG,
                        sSFU,
                        sSFG,
                        cfg.TILE,
                        tile,
                        N,
                        a_full,
                        a_empty,
                        self.a_bytes,
                        self.sfa_bytes,
                        c_hi,
                        sf_stages,
                        kt_per_pack_c,
                        cfg.ab_stage,
                        a_phase,
                        c_lo,
                    )
                    tile = cons.get_next_tile(sWork, sfull, sempty)

            if warp_idx == cfg.load_warp_1:
                if cutlass.const_expr(cfg.enable_pdl):
                    cute.arch.griddepcontrol_wait()
                cons = moe_scheduler.MoeSchedConsumer.create(cfg.sched_stages)
                tile = cons.get_next_tile(sWork, sfull, sempty)
                b_phase = i32(1)
                while tile.valid != i32(0):
                    c_lo, c_hi = split_k.cycle_range(tile.valid, bidx, num_sf_cycles)
                    b_phase = load_b_sfb_swap(
                        tma_atom_b,
                        tma_atom_sfb,
                        tma_tensor_b,
                        tma_tensor_sfb,
                        sA,
                        sSFA,
                        cfg.TILE,
                        tile,
                        b_full,
                        b_empty,
                        self.b_bytes,
                        self.sfb_bytes,
                        c_hi,
                        sf_stages,
                        kt_per_pack_c,
                        cfg.ab_stage,
                        b_phase,
                        c_lo,
                    )
                    tile = cons.get_next_tile(sWork, sfull, sempty)

        else:
            cute.arch.setmaxregister_increase(cfg.reg_math)
            thr_r2s = tiled_r2s.get_slice(tidx)
            if cutlass.const_expr(cfg.epi.HAS_R2S):
                thr_s2r = tiled_s2r.get_slice(tidx)
            if cutlass.const_expr(cfg.enable_pdl):
                cute.arch.griddepcontrol_wait()
            a_phase, b_phase = i32(0), i32(0)
            cons = moe_scheduler.MoeSchedConsumer.create(cfg.sched_stages)
            tile = cons.get_next_tile(sWork, sfull, sempty)
            while tile.valid != i32(0):
                fin = i32(1)
                c_lo, c_hi = split_k.cycle_range(tile.valid, bidx, num_sf_cycles)
                n_cyc = c_hi - c_lo
                acc, acc_g, a_phase, b_phase = mma_swap(
                    tiledmma,
                    self.mma,
                    self.sf,
                    sU,
                    sG,
                    sA,
                    sSFU,
                    sSFG,
                    sSFA,
                    (bm, bn),
                    bk,
                    cfg.ACC,
                    cfg.load_ab.a_smem_dtype,
                    cfg.load_ab.b_dtype,
                    cfg.load_ab.a_unpack_bits,
                    tidx,
                    a_full,
                    a_empty,
                    b_full,
                    b_empty,
                    n_cyc,
                    sf_stages,
                    kt_per_pack_c,
                    cfg.ab_stage,
                    a_phase,
                    b_phase,
                )
                S_t = split_k.splits_of(tile.valid)
                if S_t > i32(1):
                    fin = split_k.reduce_partials(
                        acc,
                        acc_g,
                        gSplit,
                        gCnt,
                        bidx,
                        S_t,
                        tidx,
                        cfg.mma_threads,
                        cfg.epi_bar_id,
                    )
                split_act(acc, acc_g)
                if cutlass.const_expr(cfg.enable_pdl):
                    next_tile = cons.get_next_tile(sWork, sfull, sempty)
                    if next_tile.valid == i32(0):
                        cute.arch.griddepcontrol_launch_dependents()
                if fin != i32(0):
                    moe_epilogue.store_wg_q1_swap(
                        acc,
                        thr_r2s,
                        thr_s2r,
                        sC,
                        gD_t,
                        gSFQ,
                        tile,
                        (bm, bn),
                        cfg.epi.out_dtype,
                        self.qcfg,
                        cfg.epi_bar_id,
                        cfg.mma_threads,
                        SF_M_ALIGN,
                        UE8M0_PACK_NUM,
                        tidx,
                        swap_threads_m,
                        swap_n_store,
                    )
                if cutlass.const_expr(cfg.enable_pdl):
                    tile = next_tile
                else:
                    tile = cons.get_next_tile(sWork, sfull, sempty)


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def make_args(a_q, a_scale, b_q, b_scale, out_q, out_sf, m_indptr, epi_cfg, tile):
    """FlashInfer's make_args plus the split-K scratch and counters (before the stream)."""
    sf = lambda t: from_dlpack(t.contiguous(), assumed_align=16).mark_layout_dynamic()  # noqa: E731
    epi_cfg.check_output(tile, out_q)
    return (
        from_dlpack(a_q).mark_layout_dynamic(),
        from_dlpack(b_q).mark_layout_dynamic(),
        sf(a_scale),
        sf(b_scale),
        from_dlpack(out_q, assumed_align=16).mark_layout_dynamic(),
        sf(out_sf),
        from_dlpack(m_indptr).mark_layout_dynamic(),
        *_split_args(a_q.device),
        _stream(),
    )


def _split_args(device):
    grid_x = torch.cuda.get_device_properties(device).multi_processor_count
    scratch, counters = split_k.workspace(device, grid_x)
    return (
        from_dlpack(scratch, assumed_align=16).mark_layout_dynamic(),
        from_dlpack(counters, assumed_align=16).mark_layout_dynamic(),
    )


_COMPILED: dict = {}


def fc1_act_q1(
    a_q,
    a_scale,
    b_q,
    b_scale,
    m_indptr,
    *,
    out_q: torch.Tensor,
    out_sf: torch.Tensor,
    swiglu_limit: float | None = None,
    enable_pdl: bool = False,
    tile=None,
    epi=DEFAULT_EPI,
    fi_weight_sf: bool = False,
):
    """FlashInfer's ``cute_dsl_sm12x_fc1_act_q1_mxfp8_mxfp4(..., tune=False, activation=Swiglu,
    out_dtype=float8_e4m3fn)`` into caller-owned, zeroed ``out_q``/``out_sf``; the swap-AB (8, 128)
    tile (FlashInfer's choice at <= 32 rows per expert, or ``tile``) runs the split-K kernel.

    ``b_scale``: TensorRT-LLM's stored ``w3_w1_weight_scale`` (128x4-swizzled UE8M0, any dtype, read in
    place); with ``fi_weight_sf`` (tests only) FlashInfer's (E, K/128, 4 * 2n) uint8 packs instead."""
    m, n, k = int(a_q.shape[0]), int(b_q.shape[1]) // 2, int(b_q.shape[2]) * 2
    num_experts = int(b_q.shape[0])
    props = torch.cuda.get_device_properties(a_q.device)
    grid_x, sm_version = props.multi_processor_count, f"sm_{props.major}{props.minor}"
    if tile is None:
        tile = select_tile(total_rows=m, n=n, k=k, num_experts=num_experts, num_sms=grid_x)
        if epi not in epi_tactics(tile):
            epi = epi_tactics(tile)[0]
    swap = is_swapab(tile)
    if fi_weight_sf and not swap:
        return _fi_op.cute_dsl_sm12x_fc1_act_q1_mxfp8_mxfp4(
            a_q,
            a_scale,
            b_q,
            b_scale,
            m_indptr,
            tile=tuple(tile),
            epi=epi,
            tune=False,
            enable_pdl=enable_pdl,
            activation=ActivationType.Swiglu,
            swiglu_limit=swiglu_limit,
            out_q=out_q,
            out_sf=out_sf,
        )
    swiglu_limit = _fi_op._normalize_swiglu_limit(ActivationType.Swiglu, swiglu_limit)
    _fi_op._check_a_scale_granularity(a_scale, k)
    if fi_weight_sf:
        _fi_op._check_b_scale_granularity(b_scale, k)
    else:
        b_scale = sf128x4.weight_sf_operand(b_scale, num_experts, 2 * n, k)
    out_dtype = torch.float8_e4m3fn
    op = _fi_op._op(
        n, k, tuple(tile), out_dtype, ActivationType.Swiglu, epi, enable_pdl, swiglu_limit
    )
    if (
        out_q.shape != (m, n)
        or out_q.dtype is not out_dtype
        or out_q.device != a_q.device
        or not out_q.is_contiguous()
    ):
        raise ValueError("out_q does not match the Q1 output contract")
    if (
        out_sf.shape != out_sf_shape(m, n, num_experts)
        or out_sf.dtype is not torch.int32
        or out_sf.device != a_q.device
        or not out_sf.is_contiguous()
    ):
        raise ValueError("out_sf does not match the Q1 scale output contract")
    args = (make_args if swap else _fi_k.make_args)(
        a_q,
        a_scale,
        b_q,
        b_scale,
        out_q,
        out_sf.view(torch.uint8),
        m_indptr.to(torch.int32),
        op.cfg.epi,
        op.cfg.TILE,
    )
    key = (op.tactic, op.enable_pdl, op.swiglu_limit, grid_x, sm_version, fi_weight_sf)
    hit = _COMPILED.get(key)
    if hit is None:
        cfg = op.cfg if fi_weight_sf else weight_sf_cfg(op.cfg)
        if swap:
            kernel = CuteDslSm120MoeMxfp8Mxfp4Fc1ActQ1SplitK(cfg, grid_x)
        else:  # FlashInfer's (32, 128) / (64, 128) kernel, unmodified, on the 128x4 weight SF config
            kernel = _fi_k.CuteDslSm120MoeMxfp8Mxfp4Fc1ActQ1(cfg, grid_x)
        hit = cute.compile(kernel, *args)
        _COMPILED[key] = hit
    hit(*args)
    return out_q, out_sf
