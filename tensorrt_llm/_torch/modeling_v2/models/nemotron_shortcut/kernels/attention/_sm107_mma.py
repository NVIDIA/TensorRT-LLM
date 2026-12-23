# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained SM100/SM103/SM107 tcgen05 MMA and TMEM helpers for sparse-attention kernels."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass.cute.nvgpu import tcgen05

try:
    import cutlass.utils.rubin_helpers as sm107_utils
    from cutlass.cute.nvgpu.tcgen05.mma import CollectorOp

    HAS_SM107_HELPERS = True
except ImportError:
    sm107_utils = None
    CollectorOp = None
    HAS_SM107_HELPERS = False


def is_sm107(device: torch.device | int | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    cap = (
        torch.cuda.get_device_capability()
        if device is None
        else torch.cuda.get_device_capability(device)
    )
    return tuple(cap) == (10, 7)


def is_tcgen05_supported(device: torch.device | int | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    cap = (
        torch.cuda.get_device_capability()
        if device is None
        else torch.cuda.get_device_capability(device)
    )
    if tuple(cap) == (10, 7):
        return HAS_SM107_HELPERS
    return tuple(cap) in ((10, 0), (10, 3))


def make_blockscaled_tiled_mma(
    a_dtype,
    b_dtype,
    a_major,
    b_major,
    sf_dtype,
    sf_vec_size: int,
    cta_group: tcgen05.CtaGroup,
    mma_mn: tuple[int, int],
    *,
    sm107: bool,
) -> cute.TiledMma:
    """Build a block-scaled tcgen05 TiledMma for SM100/SM103 (K=64 FP4) or SM107 (K=128 FP4)."""
    if sm107:
        inst_k = 128 if a_dtype.width == 4 and b_dtype.width == 4 else 64
        mma = sm107_utils.make_blockscaled_trivial_tiled_mma(
            a_dtype,
            b_dtype,
            a_major,
            b_major,
            sf_dtype,
            sf_vec_size,
            cta_group,
            (mma_mn[0], mma_mn[1], inst_k),
            a_collector_op=CollectorOp.DISCARD,
            b_collector_op=CollectorOp.DISCARD,
        )
        mma.set(tcgen05.Field.NEGATE_A, False)
        mma.set(tcgen05.Field.NEGATE_B, False)
        return mma
    return sm100_utils.make_blockscaled_trivial_tiled_mma(
        a_dtype, b_dtype, a_major, b_major, sf_dtype, sf_vec_size, cta_group, mma_mn
    )


def tmem_sf_cols(tmem_sf_layout: cute.Layout, sf_dtype) -> int:
    return int(cute.cosize(cute.recast_layout(32, sf_dtype.width, tmem_sf_layout)) & 0x0000FFFF)


def tmem_alloc_cols(total_cols: int, *, sm107: bool) -> int:
    max_cols = int(cute.arch.get_max_tmem_alloc_cols("sm_107")) if sm107 else 512
    if total_cols > max_cols:
        raise ValueError(f"TMEM overflow: required {total_cols} > max {max_cols}")
    if total_cols > 512:
        return max_cols
    cols = 32
    while cols < total_cols:
        cols *= 2
    return cols


def _append_mn_broadcast_mode(smem_layout: cute.Layout) -> cute.Layout:
    mn_dim = cute.get(smem_layout, mode=[0, 0])
    mn_dim = cute.append(mn_dim, cute.make_layout((4,), stride=(0,)))
    layout = cute.append(cute.group_modes(mn_dim, 0), cute.get(smem_layout, mode=[0, 1]))
    layout = cute.append(cute.group_modes(layout, 0), cute.get(smem_layout, mode=[1]))
    layout = cute.append(layout, cute.get(smem_layout, mode=[2]))
    layout = cute.append(layout, cute.get(smem_layout, mode=[3]))
    return layout


def s2t_copy_arch(
    sSF: cute.Tensor,
    tSF: cute.Tensor,
    cta_group: tcgen05.CtaGroup,
    sf_dtype,
    *,
    sm107: bool,
) -> tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
    tCsSF_compact = cute.filter_zeros(sSF)
    tCtSF_compact = cute.filter_zeros(tSF)
    copy_atom_s2t = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(cta_group), sf_dtype)
    tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
    thr_copy_s2t = tiled_copy_s2t.get_slice(0)
    if cutlass.const_expr(sm107):
        tCsSF_src = cute.make_tensor(
            tCsSF_compact.iterator, _append_mn_broadcast_mode(tCsSF_compact.layout)
        )
    else:
        tCsSF_src = tCsSF_compact
    tCsSF_s2t_ = thr_copy_s2t.partition_S(tCsSF_src)
    tCsSF_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_s2t_)
    tCtSF_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
    return tiled_copy_s2t, tCsSF_s2t, tCtSF_s2t


def blockscaled_gemm(
    tiled_mma: cute.TiledMma,
    tCtAcc: cute.Tensor,
    tCrA_k: cute.Tensor,
    tCtSFA_k: cute.Tensor,
    tCrB_k: cute.Tensor,
    tCtSFB_k: cute.Tensor,
    *,
    sm107: bool,
) -> None:
    if cutlass.const_expr(sm107):
        cute.gemm(tiled_mma, tCtAcc, (tCrA_k, tCtSFA_k), (tCrB_k, tCtSFB_k), tCtAcc)
    else:
        tiled_mma.set(tcgen05.Field.SFA, tCtSFA_k.iterator)
        tiled_mma.set(tcgen05.Field.SFB, tCtSFB_k.iterator)
        cute.gemm(tiled_mma, tCtAcc, tCrA_k, tCrB_k, tCtAcc)


def device_sm_count(device: torch.device | int | None = None) -> int:
    if not torch.cuda.is_available():
        return 148
    return int(torch.cuda.get_device_properties(device).multi_processor_count)
