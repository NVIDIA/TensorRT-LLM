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
# Adapted from FlashInfer flashinfer/fused_moe/cute_dsl/blackwell_sm12x/_moe_utils/sm12x_blockscaled_layout.py
# (Sm120SfConfigMxfp8Mxfp4) at d84335d8 (https://github.com/flashinfer-ai/flashinfer, Apache-2.0): a subclass
# whose weight side reads TensorRT-LLM's 128x4-swizzled UE8M0 scales in place (sf128x4.py) instead of
# FlashInfer's (E, K/128, rows) int32 packs. Everything else is FlashInfer's.
"""The SM12x MXFP8 x MXFP4 kernels' SF config with the weight scales in TensorRT-LLM's 128x4 layout.

Every FlashInfer SM12x MXFP8 x MXFP4 kernel (and the in-tree ones built from them) takes its SF layouts from
``cfg.load_sf`` only: the gmem SF tensor (``deduce_sf{a,b}_layout``), the smem SF ring
(``make_smem_layout_sf{a,b}``; the TMA atom is built from both) and the MMA's SF register fragment
(``partition_fragment_SF{A,B}``). ``weight_sf_cfg(cfg)`` swaps that object for this subclass on the weight side
(A for the swap-AB decode tiles, where weights are the MMA's M; B otherwise), so the kernels' code is unchanged:

* gmem: ``sf128x4.weight_sf_layout``, the swizzle as a CuTe layout over the same (row, K word, expert)
  coordinates FlashInfer's (rows, K/128, E) : (1, rows, rows * K/128) layout has;
* smem: ``sf128x4.smem_layout``, the same 128 words per stage in the gmem run's order. The TMA atom maps the
  smem order onto gmem through both layouts: (r // 32 : stride 1 word, r % 32 : stride 4 words), i.e. one
  contiguous 512-byte box per (row tile, K word);
* the SF fragment: the same per-thread shape, always compact column-major. FlashInfer allocates it with
  ``make_rmem_tensor_like`` (stride order of the smem partition), and ``make_sf_ue8m0_view`` reads it as
  column-major: equal for FlashInfer's row-linear smem (per-thread strides increase), not for the permuted
  one, so the fragment's layout is pinned here.

Each MMA therefore reads, per logical (row, K word), the same 4 bytes as from FlashInfer's copy: the outputs are
bitwise those of the FlashInfer-layout path. The weight-row tile must be exactly one 128-row atom (all SM12x
MXFP8 x MXFP4 tiles have 128 weight rows) and start on an atom boundary (tile index * 128, plus the fc1 gate
offset I, a multiple of 128 on every layer the chain takes).
"""

import copy

import cutlass.cute as cute
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils.sm12x_blockscaled_layout import (
    Sm120SfConfigMxfp8Mxfp4,
)

from . import sf128x4


class Sm120SfConfigMxfp8Mxfp4W128x4(Sm120SfConfigMxfp8Mxfp4):
    """``Sm120SfConfigMxfp8Mxfp4`` whose ``weight_side`` ("a" or "b") is TensorRT-LLM's 128x4 swizzle."""

    def __init__(self, grank_a, grank_b, weight_side):
        super().__init__(grank_a, grank_b)
        assert weight_side in ("a", "b"), weight_side
        grank_w = grank_a if weight_side == "a" else grank_b
        assert grank_w * self.PACK_NSF == sf128x4.K_PER_WORD, (
            f"weight SF granularity {grank_w}: one int32 pack must hold the 4 UE8M0 scales of one 128-K word"
        )
        self.weight_side = weight_side

    # ---- gmem
    def _weight_gmem_layout(self, mn, K, L):
        shape, stride = sf128x4.weight_sf_layout(mn, K, L)
        return cute.make_layout(shape, stride=stride)

    def deduce_sfa_layout(self, mn, K, L):
        if self.weight_side == "a":
            return self._weight_gmem_layout(mn, K, L)
        return super().deduce_sfa_layout(mn, K, L)

    def deduce_sfb_layout(self, mn, K, L):
        if self.weight_side == "b":
            return self._weight_gmem_layout(mn, K, L)
        return super().deduce_sfb_layout(mn, K, L)

    # ---- smem (cosize = FlashInfer's: (stages - 1) * stage_stride + 128, so smem_bytes is unchanged)
    def _weight_smem_layout(self, mn, sf_stages):
        assert mn == sf128x4.ROW_ATOM, (
            f"weight-row tile {mn}: the 128x4 swizzle atom is 128 rows, and a TMA box over part of an atom "
            f"is not one contiguous run"
        )
        shape, stride = sf128x4.smem_layout(sf_stages, self._stage_stride(mn))
        return cute.make_layout(shape, stride=stride)

    def make_smem_layout_sfa(self, tile_m, sf_stages):
        if self.weight_side == "a":
            return self._weight_smem_layout(tile_m, sf_stages)
        return super().make_smem_layout_sfa(tile_m, sf_stages)

    def make_smem_layout_sfb(self, tile_n, sf_stages):
        if self.weight_side == "b":
            return self._weight_smem_layout(tile_n, sf_stages)
        return super().make_smem_layout_sfb(tile_n, sf_stages)

    # ---- MMA register fragment: FlashInfer's partition, column-major storage
    def partition_fragment_SFA(self, sf_tensor, thr_mma, tidx):
        if self.weight_side != "a":
            return super().partition_fragment_SFA(sf_tensor, thr_mma, tidx)
        thr_tensor = cute.make_tensor(sf_tensor.iterator, self.thrfrg_SFA(sf_tensor.layout, thr_mma))
        thr_vmnk = thr_mma.thr_layout_vmnk.get_flat_coord(tidx)
        thr_vmk = (thr_vmnk[0], (thr_vmnk[1], thr_vmnk[3]))
        return cute.make_rmem_tensor(self._thr_partition(thr_tensor, thr_vmk).shape, self.sf_dtype)

    def partition_fragment_SFB(self, sf_tensor, thr_mma, tidx):
        if self.weight_side != "b":
            return super().partition_fragment_SFB(sf_tensor, thr_mma, tidx)
        thr_tensor = cute.make_tensor(sf_tensor.iterator, self.thrfrg_SFB(sf_tensor.layout, thr_mma))
        thr_vmnk = thr_mma.thr_layout_vmnk.get_flat_coord(tidx)
        thr_vnk = (thr_vmnk[0], (thr_vmnk[2], thr_vmnk[3]))
        return cute.make_rmem_tensor(self._thr_partition(thr_tensor, thr_vnk).shape, self.sf_dtype)


def weight_sf_cfg(cfg):
    """A shallow copy of a FlashInfer SM12x MXFP8 x MXFP4 kernel config whose weight scales are TensorRT-LLM's
    128x4-swizzled tensor (weights are the MMA's A in the swap-AB decode tiles, its B otherwise)."""
    sf = cfg.load_sf
    assert type(sf) is Sm120SfConfigMxfp8Mxfp4, type(sf)
    out = copy.copy(cfg)
    out.load_sf = Sm120SfConfigMxfp8Mxfp4W128x4(
        sf.grank_a, sf.grank_b, "a" if cfg.mma.swap_ab else "b"
    )
    return out
