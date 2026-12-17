# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Portions Copyright (c) 2025 by FlashInfer team.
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
# Built from FlashInfer's SM12x MXFP8 x MXFP4 MoE kernels (FlashInfer at commit d84335d8,
# https://github.com/flashinfer-ai/flashinfer, Apache-2.0); each section below says which code is FlashInfer's.
# Sections 2 and 4 are proposed upstream: https://github.com/nvchenghaoz/flashinfer, branch
# chenghao/sm12x-moe-fc12-fused.
"""The routed experts at 1..128 rows: one persistent CuTe DSL kernel (fc1 + clamped SwiGLU + MXFP8 q1 + fc2 +
routing-weight scatter) on TensorRT-LLM's stored MXFP4 experts, read in place. It runs right behind the fused router
(``csrc/dsv4FusedRouter.cu``), which writes this kernel's route workspace and the rows' MXFP8 q0 and zero-fills its
output buffer.

Sections, in order:

1. Weight-scale layout: TensorRT-LLM's 128x4-swizzled UE8M0 scales as the kernels' scale operand
   (``weight_sf_operand``, ``weight_sf_cfg``).
2. fc1 split-K: each fc1 tile's K split over 2 or 4 CTAs, chosen on the device (``choose_splits``,
   ``reduce_partials``).
3. fc1 phase: FlashInfer's swap-AB fc1 loaders and MMA loop, with that split-K.
4. The fused kernel (``CuteDslSm120MoeMxfp8Mxfp4Fc12Fused``): the unit scheduler, the per-expert fc1 -> fc2 handoff,
   and its launch ``cute_dsl_sm12x_fc12_fused_mxfp8_mxfp4``.
5. Buffers, workspaces and ``run_fc12``: a launch's route buffers and zero-filled output buffer, the control words and
split-K scratch launches reuse, and ``run_fc12``.
"""

import copy

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import (
    Float32,
    Int32,
    Int64,
    T,
    dsl_user_op,
    extract_mlir_values,
    new_from_mlir_values,
)
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import kernel_moe_mxfp8_mxfp4_fc1_act_q1 as _fi_k
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import (
    kernel_moe_mxfp8_mxfp4_fc2_finalize as fc2k,
)
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_mxfp8_mxfp4_fc1_act_q1 as fc1h
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_mxfp8_mxfp4_fc2_finalize as fc2h
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_mxfp8_q0_route_triton as _fi_route
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils import moe_epilogue, moe_scheduler
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils.moe_epilogue import EpiMethod
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils.sm12x_blockscaled_layout import (
    SF_M_ALIGN,
    UE8M0_PACK_NUM,
    Sm120SfConfigMxfp8Mxfp4,
)
from flashinfer.tllm_enums import ActivationType
from flashinfer.utils import ceil_div

# ======================================================================================================================
# 1. Weight-scale layout
#   TensorRT-LLM's 128x4 swizzle as a CuTe layout (new, index math only).
# ======================================================================================================================
# TensorRT-LLM's 128x4-swizzled UE8M0 expert scales as the SM12x chain's weight-SF operand (index math only).
#
# TensorRT-LLM stores each expert's ``[rows, K/32]`` UE8M0 scale bytes interleaved by ``block_scale_interleave``
# (cpp/tensorrt_llm/kernels/quantization.cuh ``get_sf_out_offset_128x4``), rows padded to 128, columns to 4::
#
#     byte (r, c) = (r / 128) * cols_p * 128 + (c / 4) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + c % 4
#
# which is CUTLASS's block-scaled SF atom ((32, 4), (SFVec, 4)) : ((16, 4), (0, 1)) tiled row-tile-major. The
# FlashInfer kernels consume one int32 word per (weight row r, K step w of 128) = the four bytes c = 4w .. 4w + 3,
# in that order; in the swizzle those four bytes are contiguous (c % 4 is the fastest index), so in int32 words::
#
#     word (e, r, w) = e * rows_p * W + (r / 128) * 128 * W + w * 128 + (r % 32) * 4 + (r % 128) / 32
#
# with W = K / 128. ``weight_sf_layout`` is that map as a CuTe (shape, stride) over the kernels' (rows, W, E)
# coordinates; ``sf128x4_config`` builds the kernels' gmem SF tensor from it, so the kernels read the stored
# tensor in place. For a fixed (row tile, w) the 128 words of the tile are one contiguous 512-byte run, permuted
# within: ``smem_layout`` keeps that permutation in shared memory, so one TMA box of 128 rows is a plain 512-byte
# copy and the MMA's per-row reads go through the same map.


#: Weight rows per swizzle atom: every weight-row tile the kernels load must start on, and span, whole atoms.
ROW_ATOM = 128
#: K elements per int32 SF word (4 UE8M0 scales of 32 elements each).
K_PER_WORD = 128


def _ceil_div(a, b):
    # Also used on CuTe DSL integers inside @cute.jit (only +, // and * on them).
    return (a + b - 1) // b


def weight_sf_layout(rows, k, num_experts):
    """(shape, stride) in int32 words of TensorRT-LLM's swizzled SF over the coordinates (row, K word, expert).

    shape (((32, 4), row_tiles), W, E), stride (((4, 1), 128 * W), 128, rows_p * W). ``rows`` / ``k`` may be
    CuTe DSL integers (dynamic): only +, // and * are applied to them."""
    row_tiles = _ceil_div(rows, ROW_ATOM)
    words = _ceil_div(k, K_PER_WORD)
    shape = (((32, 4), row_tiles), words, num_experts)
    stride = (((4, 1), ROW_ATOM * words), ROW_ATOM, ROW_ATOM * row_tiles * words)
    return shape, stride


def smem_layout(stages: int, stage_stride: int):
    """(shape, stride) of one 128-row weight-SF smem buffer: (((32, 4), 1, stages) : ((4, 1), 128, stage_stride)).

    Logical row r of a stage sits at word (r % 32) * 4 + r // 32: the order the 512-byte gmem run of the row tile
    already has, so the TMA box is a straight copy (FlashInfer's own layout is (128, 1, stages) : (1, 128, ...))."""
    assert stage_stride >= ROW_ATOM
    return ((32, 4), 1, stages), ((4, 1), ROW_ATOM, stage_stride)


def weight_sf_operand(sf: torch.Tensor, num_experts: int, rows: int, k: int) -> torch.Tensor:
    """TensorRT-LLM's stored scale parameter (``w3_w1_weight_scale`` int32 [E, 2I, H/128] or ``w2_weight_scale``
    [E, H, I/128]; any dtype, contiguous, ``num_experts`` swizzled blocks of a [rows, k/32] byte matrix) as the
    kernels' operand: an int32 [E, rows_p, k/128] VIEW (no copy). The kernels take only its data pointer; the
    shape is checked here."""
    if k % K_PER_WORD:
        raise ValueError(
            f"k={k} is not a multiple of {K_PER_WORD}: the swizzle would pad the scale columns"
        )
    if not sf.is_contiguous():
        raise ValueError("expert weight scales must be contiguous")
    rows_p = _ceil_div(rows, ROW_ATOM) * ROW_ATOM
    words = k // K_PER_WORD
    flat = sf.view(torch.uint8).reshape(-1)
    if flat.numel() != num_experts * rows_p * words * 4:
        raise ValueError(
            f"weight scales hold {flat.numel()} bytes, not {num_experts} x {rows_p} x {words} int32 words "
            f"(128x4-swizzled [rows={rows}, k/32={k // 32}] blocks)"
        )
    if flat.data_ptr() % 16:
        raise ValueError("weight scales must be 16-byte aligned (TMA)")
    return flat.view(torch.int32).view(num_experts, rows_p, words)


# ----------------------------------------------------------------------------------------------------------------------
# Adapted from FlashInfer's _moe_utils/sm12x_blockscaled_layout.py (Sm120SfConfigMxfp8Mxfp4): a subclass whose
# weight side reads TensorRT-LLM's scales in place. Everything else is FlashInfer's.
#
# The SM12x MXFP8 x MXFP4 kernels' SF config with the weight scales in TensorRT-LLM's 128x4 layout.
#
# Every FlashInfer SM12x MXFP8 x MXFP4 kernel (and the in-tree ones built from them) takes its SF layouts from
# ``cfg.load_sf`` only: the gmem SF tensor (``deduce_sf{a,b}_layout``), the smem SF ring
# (``make_smem_layout_sf{a,b}``; the TMA atom is built from both) and the MMA's SF register fragment
# (``partition_fragment_SF{A,B}``). ``weight_sf_cfg(cfg)`` swaps that object for this subclass on the weight side
# (A for the swap-AB decode tiles, where weights are the MMA's M; B otherwise), so the kernels' code is unchanged:
#
# * gmem: ``weight_sf_layout``, the swizzle as a CuTe layout over the same (row, K word, expert)
#   coordinates FlashInfer's (rows, K/128, E) : (1, rows, rows * K/128) layout has;
# * smem: ``smem_layout``, the same 128 words per stage in the gmem run's order. The TMA atom maps the
#   smem order onto gmem through both layouts: (r // 32 : stride 1 word, r % 32 : stride 4 words), i.e. one
#   contiguous 512-byte box per (row tile, K word);
# * the SF fragment: the same per-thread shape, always compact column-major. FlashInfer allocates it with
#   ``make_rmem_tensor_like`` (stride order of the smem partition), and ``make_sf_ue8m0_view`` reads it as
#   column-major: equal for FlashInfer's row-linear smem (per-thread strides increase), not for the permuted
#   one, so the fragment's layout is pinned here.
#
# Each MMA therefore reads, per logical (row, K word), the same 4 bytes as from FlashInfer's copy: the outputs are
# bitwise those of the FlashInfer-layout path. The weight-row tile must be exactly one 128-row atom (all SM12x
# MXFP8 x MXFP4 tiles have 128 weight rows) and start on an atom boundary (tile index * 128, plus the fc1 gate
# offset I, a multiple of 128 on every layer the chain takes).


class Sm120SfConfigMxfp8Mxfp4W128x4(Sm120SfConfigMxfp8Mxfp4):
    """``Sm120SfConfigMxfp8Mxfp4`` whose ``weight_side`` ("a" or "b") is TensorRT-LLM's 128x4 swizzle."""

    def __init__(self, grank_a, grank_b, weight_side):
        super().__init__(grank_a, grank_b)
        assert weight_side in ("a", "b"), weight_side
        grank_w = grank_a if weight_side == "a" else grank_b
        assert grank_w * self.PACK_NSF == K_PER_WORD, (
            f"weight SF granularity {grank_w}: one int32 pack must hold the 4 UE8M0 scales of one 128-K word"
        )
        self.weight_side = weight_side

    # ---- gmem
    def _weight_gmem_layout(self, mn, K, L):
        shape, stride = weight_sf_layout(mn, K, L)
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
        assert mn == ROW_ATOM, (
            f"weight-row tile {mn}: the 128x4 swizzle atom is 128 rows, and a TMA box over part of an atom "
            f"is not one contiguous run"
        )
        shape, stride = smem_layout(sf_stages, self._stage_stride(mn))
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
        thr_tensor = cute.make_tensor(
            sf_tensor.iterator, self.thrfrg_SFA(sf_tensor.layout, thr_mma)
        )
        thr_vmnk = thr_mma.thr_layout_vmnk.get_flat_coord(tidx)
        thr_vmk = (thr_vmnk[0], (thr_vmnk[1], thr_vmnk[3]))
        return cute.make_rmem_tensor(self._thr_partition(thr_tensor, thr_vmk).shape, self.sf_dtype)

    def partition_fragment_SFB(self, sf_tensor, thr_mma, tidx):
        if self.weight_side != "b":
            return super().partition_fragment_SFB(sf_tensor, thr_mma, tidx)
        thr_tensor = cute.make_tensor(
            sf_tensor.iterator, self.thrfrg_SFB(sf_tensor.layout, thr_mma)
        )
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


# ======================================================================================================================
# 2. fc1 split-K
#   New code for FlashInfer's SM12x kernels (proposed upstream as _moe_utils/split_k.py).
# ======================================================================================================================
# Device-side dynamic split-K for the SM12x decode fc1_act_q1 swap-AB tile.
#
# At decode a rank has only D = 1..4 experts with tokens, so fc1 has T = 18*D (8,128) tiles on
# 188 persistent CTAs, and each CTA streams its 655 KB of weights through a 2-stage TMA ring at
# ~28 GB/s (the per-CTA rate holds even with the weights already in L2).  The scheduler warp
# counts T on device (no host sync, CUDA-graph safe) and splits every tile's K into
# S slices, one CTA each (S from ``SPLIT_CANDS``, below):
#
#   * S == 1: the original schedule, loads and math (bitwise = the unsplit kernel).
#   * S > 1:  CTA u = bidx works on tile t = u // S, K-cycles [s*C/S, (s+1)*C/S) with
#             s = u % S.  Every slice writes its FP32 (up, gate) accumulators to scratch slot u,
#             fences, and bumps counter[t]; the slice that arrives last resets counter[t] to 0
#             and sums the S slots in slice order 0..S-1 (a fixed order, so the result is
#             run-to-run deterministic), then runs the unchanged SwiGLU + MXFP8 epilogue.
#
# S is the largest count in ``SPLIT_CANDS`` = {2, 4} with S * T <= grid and S <= k_cycles, else 1 (the
# SM120 MoE kernel team's rule: 2 slices where 4 do not fit).  The choice depends only on the live tile count, so it
# follows the per-rank shape (e.g. 18 fc1 tiles/expert at EP4 inter 2304, 9 at EP2xTP2 inter 1152).


#: The split counts S tried, largest fitting wins (none fits: the tile stays whole).
SPLIT_CANDS = (2, 4)
#: FP32 accumulator values per thread a slot can hold (fc1 swap (128 x 8) tile: 2 x 4).
SLOT_VALUES_PER_THREAD = 16
SLOT_THREADS = 256


def make_workspace(device, grid_x: int):
    """(scratch fp32 [grid * slot], counters int32 [grid]): counters start at 0 and every split tile's last CTA
    puts its counter back to 0. Allocated once at load and shared by every layer (one stream orders their
    launches)."""
    scratch = torch.zeros(
        grid_x * SLOT_VALUES_PER_THREAD * SLOT_THREADS, dtype=torch.float32, device=device
    )
    counters = torch.zeros(grid_x, dtype=torch.int32, device=device)
    return scratch, counters


@dsl_user_op
def _addr(tensor: cute.Tensor, *, loc=None, ip=None) -> Int64:
    return Int64(llvm.ptrtoint(T.i64(), tensor.iterator.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def st_f32(addr: Int64, v: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_cg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def atom_add_acqrel_i32(addr: Int64, v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_i32(addr: Int64, v: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
        "st.global.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _bar_red_or_asm(bar_id, nthreads):
    return (
        "{ .reg .pred q, r; setp.ne.s32 q, $1, 0; "
        f"bar.red.or.pred r, {bar_id}, {nthreads}, q; "
        "selp.s32 $0, 1, 0, r; }"
    )


@dsl_user_op
def bar_red_or(flag: Int32, bar_id: int, nthreads: int, *, loc=None, ip=None) -> Int32:
    """Named barrier over nthreads threads; returns 1 on every thread if any flag != 0."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(flag).ir_value(loc=loc, ip=ip)],
            _bar_red_or_asm(bar_id, nthreads),
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


_UNROLL_WINDOWS = 4  # groups 0..127 are counted with independent loads (one round trip)


def count_loads(offsets: cute.Tensor, num_groups):
    """Issue the m-block count's loads (no use yet), so they are in flight together with
    the scheduler's own first lookup.  Finish with count_m_blocks_lane(*loads, ...)."""
    lane = cute.arch.lane_idx()
    ng = Int32(num_groups)
    vals = []
    for w in range(_UNROLL_WINDOWS):
        g = lane + Int32(32 * w)
        vals.append(offsets[cute.min(g, ng)])
        vals.append(offsets[cute.min(g + Int32(1), ng)])
    return vals


@cute.jit
def count_m_blocks_lane(l0, h0, l1, h1, l2, h2, l3, h3, offsets: cute.Tensor, num_groups, pm):
    """Per-lane part of the m-block count from count_loads' values (+ any groups >= 128);
    reduce with warp_total."""
    lane = cute.arch.lane_idx()
    ng = Int32(num_groups)
    p = Int32(pm - 1)
    total = (h0 - l0 + p) // Int32(pm) + (h1 - l1 + p) // Int32(pm)
    total = total + (h2 - l2 + p) // Int32(pm) + (h3 - l3 + p) // Int32(pm)
    base = Int32(32 * _UNROLL_WINDOWS)
    while base < ng:
        g = base + lane
        lo = offsets[cute.min(g, ng)]
        hi = offsets[cute.min(g + Int32(1), ng)]
        total = total + (hi - lo + Int32(pm - 1)) // Int32(pm)
        base = base + Int32(32)
    return total


@dsl_user_op
def warp_total(v: Int32, *, loc=None, ip=None) -> Int32:
    """Sum over the full warp in one instruction (redux.sync, SM80+)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(v).ir_value(loc=loc, ip=ip)],
            "redux.sync.add.s32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def splits_of(valid):
    """S of a published work tile (0 for an unsplit tile)."""
    return (valid >> Int32(16)) & Int32(0xFF)


def cycle_range(valid, bidx, cycles):
    """[lo, hi) K-cycles of this CTA's slice; (0, cycles) for an unsplit tile."""
    S = cute.max(splits_of(valid), Int32(1))
    s = bidx % S
    return (s * cycles) // S, ((s + Int32(1)) * cycles) // S


def choose_splits(T_tiles, grid_x: int, cycles, cands: tuple = SPLIT_CANDS):
    """S = the largest c in ``cands`` (compile-time, ascending) with c * T <= grid and c <= cycles, else 1."""
    # Division-free (it sits on the first tile's critical path).
    S = Int32(1)
    for c in cands:
        fits = (Int32(grid_x) - Int32(c) * T_tiles) | (Int32(cycles) - Int32(c))
        ok = Int32(1) + (fits >> Int32(31))  # 1 if both >= 0 else 0
        S = S + (Int32(c) - S) * ok
    return S


@cute.jit
def reduce_partials(
    acc_u,
    acc_g,
    gScratch: cute.Tensor,
    gCnt: cute.Tensor,
    bidx,
    S,
    tidx,
    nthreads: cutlass.Constexpr,
    bar_id: cutlass.Constexpr,
):
    """All nthreads math threads of a split CTA.  Returns 1 on the CTA that must finish the
    tile (with acc_u / acc_g holding the slice-ordered sum), 0 elsewhere.

    The hand-off is bar.sync -> thread 0 atom.acq_rel.gpu -> bar.red.or, the CUTLASS split-K
    semaphore pattern (release of the CTA's partial stores by cumulativity, acquire of the
    other slices' partials): no per-thread membar.gl before the count or before the slot loads."""
    nv = cute.size(acc_u)
    slot_bytes = 2 * nv * nthreads * 4
    base = _addr(gScratch)
    my = base + Int64(bidx) * Int64(slot_bytes) + Int64(tidx) * Int64(4)
    for i in cutlass.range_constexpr(nv):
        st_f32(my + Int64(i * nthreads * 4), acc_u[i])
        st_f32(my + Int64((nv + i) * nthreads * 4), acc_g[i])
    cute.arch.barrier(barrier_id=bar_id, number_of_threads=nthreads)
    t = bidx // S
    flag = Int32(0)
    if tidx == Int32(0):
        caddr = _addr(gCnt) + Int64(t) * Int64(4)
        old = atom_add_acqrel_i32(caddr, Int32(1))
        if old == S - Int32(1):
            st_i32(caddr, Int32(0))
            flag = Int32(1)
    last = bar_red_or(flag, bar_id, nthreads)
    if last != Int32(0):
        first = base + Int64(t * S) * Int64(slot_bytes) + Int64(tidx) * Int64(4)
        for i in cutlass.range_constexpr(nv):
            acc_u[i] = ld_cg_f32(first + Int64(i * nthreads * 4))
            acc_g[i] = ld_cg_f32(first + Int64((nv + i) * nthreads * 4))
        j = Int32(1)
        while j < S:
            p = first + Int64(j) * Int64(slot_bytes)
            for i in cutlass.range_constexpr(nv):
                acc_u[i] = acc_u[i] + ld_cg_f32(p + Int64(i * nthreads * 4))
                acc_g[i] = acc_g[i] + ld_cg_f32(p + Int64((nv + i) * nthreads * 4))
            j = j + Int32(1)
    return last


# ======================================================================================================================
# 3. fc1 phase
#   Adapted from FlashInfer's kernel_moe_mxfp8_mxfp4_fc1_act_q1.py: the swap-AB (8, 128) decode tile's loaders and
# MMA loop with the split-K of section 2 and the weight scales of section 1. Only what the fused kernel runs as
# its fc1 phase is kept: this target runs no standalone fc1 kernel.
# ======================================================================================================================
# The fc1 phase of the SM12x MXFP8 x MXFP4 decode MoE kernel (section 4): ``load_a_sfa_swap``,
# ``load_b_sfb_swap`` and ``mma_swap`` (the swap-AB (8, 128) tile's TMA loaders and MMA loop, FlashInfer's
# code with device-side split-K), and ``make_args``, FlashInfer's argument pack plus the split-K scratch.


GRANK_A = _fi_k.GRANK_A
unpack = _fi_k.unpack
_DEFAULT_QCFG = _fi_k._DEFAULT_QCFG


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


def make_args(
    a_q,
    a_scale,
    b_q,
    b_scale,
    out_q,
    out_sf,
    m_indptr,
    epi_cfg,
    tile,
    split_scratch,
    split_counters,
):
    """FlashInfer's make_args plus the split-K scratch and counters (``make_workspace``) before the stream."""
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
        from_dlpack(split_scratch, assumed_align=16).mark_layout_dynamic(),
        from_dlpack(split_counters, assumed_align=16).mark_layout_dynamic(),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


# ======================================================================================================================
# 4. The fused fc1 + fc2 kernel
#   New kernel built from FlashInfer's: its fc1 phase is section 3, its fc2 phase FlashInfer's fc2_finalize code
# (imported unchanged as fc2k; load_a_sfa_kacq is its load_a_sfa with a per-SF-cycle acquire). Proposed upstream
# as kernel_moe_mxfp8_mxfp4_fc12_fused.py.
# ======================================================================================================================
# SM12x decode MoE: fc1_act_q1 (swap-AB (8,128) tile, device split-K) and fc2_finalize
# ((32,128) tile, routing-weight scatter) in ONE persistent kernel.
#
# Why: at decode a rank has D = 1..12 active experts, and the two-kernel chain pays a whole
# second kernel (launch, prologue, the PDL wait for fc1's full completion, teardown: 2.6 us at
# D = 0 on an EP4 rank) and starts fc2's weight stream only when fc1's last mainloop ends.
#
# How (one grid of num_SMs CTAs x 384 threads, 1 CTA/SM, warp roles as in both kernels):
#   * ONE atomic work counter.  Units [0, U1) are fc1 units (T1 tiles x S split-K slices,
#     S chosen exactly as fc1_act_q1 does), [U1, U1 + T2) are fc2 tiles.  The scheduler warp of
#     a resident CTA claims units one at a time, so every fc1 unit is held by a running CTA
#     before any fc2 unit is handed out: an fc2 waiter never waits on an unstarted fc1 tile.
#   * fc1 units run fc1_act_q1's code unchanged (loads, mma_swap, split-K reduce, SwiGLU, MXFP8
#     q1/sf1 epilogue), so q1/sf1 are bitwise those of fc1_act_q1.  The CTA that writes a tile's
#     q1/sf1 then releases it: per-thread membar.gl + fence.proxy.async.global, a math-warp
#     barrier, and one atom.release.gpu add on that expert's done counter.
#   * fc2 tiles run fc2_finalize's code unchanged.  Their WEIGHT loader starts at once; only the
#     q1 loader acquire-waits (ld.acquire.gpu) until its expert's counter reaches the expert's
#     fc1 tile count, then fence.proxy.async.global, then TMA.
#   * Both phases share one smem pool (fc1 and fc2 each fill the SM at their own ab_stage); a
#     CTA changes phase once, behind a named barrier its math warps arrive at after their last
#     fc1 epilogue (fence.proxy.async.shared::cta first).
#   * Counters are reset in-kernel, no memset node: the CTA that draws the last claim resets the
#     claim counter, and the last of an expert's fc2 loaders to finish its acquires (both loaders
#     of each of its fc2 tiles count in, acq_rel) resets that expert's.
#   * q1 / sf1 keep a gap of Q1_GAP rows after each expert's rows (expert e's rows start Q1_GAP * e
#     rows later than in the route): an fc2 tile's 32-row TMA copies of q1 and of its scales then
#     read only rows of its own expert, which no other CTA writes during the copy. Rows past the
#     expert's last row (q1: whatever the buffer held, sf1: zero-filled) reach only accumulator rows
#     that the scatter skips (`store_wg_scatter_valid`).


PHASE2_BIT = 24
PREFETCH_BIT = 25
FC2_TILE_M = (
    32  # fc2's tile rows (`cute_dsl_sm12x_fc12_fused_mxfp8_mxfp4` asserts its 32 x 128 tile)
)
Q1_GAP = FC2_TILE_M - 1  # q1 / sf1 rows left free after each expert's rows
TRANS_BAR_ID = 5
# The control words (``make_sync_workspace``), int32, all 0 between launches:
#   [0]                                  the work-claim counter
#   [READ_BASE + e]                      fc2 loaders of expert e past their acquires (2 per fc2 tile)
#   [KDONE_BASE + e * KCOLS_MAX + n]     fc1 m-blocks of expert e whose column tile n is released
MAX_GROUPS = 1024
KCOLS_MAX = 32
READ_BASE = 1
KDONE_BASE = READ_BASE + MAX_GROUPS
SYNC_WORDS = KDONE_BASE + MAX_GROUPS * KCOLS_MAX
#: KACQ (per-SF-cycle fc2 acquire): fc1 releases per (expert, column tile); fc2's q1 loader
#: waits per SF cycle only for the column tiles that cycle reads (its SFA pack spans several),
#: and in no-prefetch launches the weight loader waits only for cycle 0.
#: EARLY_W2: the fc2 weight loader of a CTA that ran an fc1 unit starts its first fc2 tile's
#: weights at once (into the fc1 stages its mainloop has drained), without the expert wait and
#: without the phase barrier; sB/sSFB must not overlap the fc1 epilogue's sC.
#: The split-K slice hand-off uses the acq_rel semaphore form (reduce_partials).
#: nanosleep (ns) between acquire polls.
SLEEP_NS = 32
#: fc2 tiles stream their weights before the acquire only when fc1 has at least this many
#: tiles: at fewer (EP4 D <= 4), that early stream competes with fc1's own weight stream for
#: DRAM and costs more than it saves (8-layer A/B).
PREFETCH_MIN_T1 = 81


# --------------------------------------------------------------------------- PTX helpers
def _asm(ret, args, text, cons, loc, ip):
    return llvm.inline_asm(
        ret,
        args,
        text,
        cons,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_acquire_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.acquire.gpu.s32 $0, [$1];",
            "=r,l",
            loc,
            ip,
        )
    )


@dsl_user_op
def atom_add_release_i32(addr: Int64, v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
            "atom.release.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def atom_add_relaxed_i32(addr: Int64, v: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
            "atom.relaxed.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def fence_proxy_async_shared(*, loc=None, ip=None):
    _asm(None, [], "fence.proxy.async.shared::cta;", "", loc, ip)


@dsl_user_op
def fence_proxy_async_global(*, loc=None, ip=None):
    _asm(None, [], "fence.proxy.async.global;", "", loc, ip)


@dsl_user_op
def nanosleep(ns: int, *, loc=None, ip=None):
    _asm(None, [], f"nanosleep.u32 {int(ns)};", "", loc, ip)


@dsl_user_op
def bar_arrive(bar_id: int, nthreads: int, *, loc=None, ip=None):
    _asm(None, [], f"bar.arrive {int(bar_id)}, {int(nthreads)};", "", loc, ip)


@dsl_user_op
def bar_sync(bar_id: int, nthreads: int, *, loc=None, ip=None):
    _asm(None, [], f"bar.sync {int(bar_id)}, {int(nthreads)};", "", loc, ip)


@dsl_user_op
def vote_all(flag: Int32, *, loc=None, ip=None) -> Int32:
    """1 on every lane if flag != 0 on every lane of the (full) warp."""
    return Int32(
        _asm(
            T.i32(),
            [Int32(flag).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p, q; setp.ne.s32 p, $1, 0; "
            "vote.sync.all.pred q, p, 0xffffffff; selp.s32 $0, 1, 0, q; }",
            "=r,r",
            loc,
            ip,
        )
    )


def is_fc1(valid):
    return (valid & Int32(1)) * (Int32(1) - ((valid >> Int32(PHASE2_BIT)) & Int32(1)))


@cute.jit
def acquire_cols(
    kbase: Int64, c0, ncols: cutlass.Constexpr, nnb, need, sleep_ns: cutlass.Constexpr
):
    """Whole warp: wait until every column tile in [c0, min(c0 + ncols, nnb)) of one expert
    has `need` released fc1 m-blocks (lane l polls column c0 + l with ld.acquire.gpu), then
    bar.warp.sync so the elected lane's TMA is ordered after every lane's acquire."""
    lane = cute.arch.lane_idx()
    col = c0 + lane
    live = Int32(0)
    if lane < Int32(ncols):
        if col < nnb:
            live = Int32(1)
    ok = Int32(1)
    if live != Int32(0):
        seen = ld_acquire_i32(kbase + Int64(col) * Int64(4))
        if seen < need:
            ok = Int32(0)
    allok = vote_all(ok)
    while allok == Int32(0):
        nanosleep(sleep_ns)
        if ok == Int32(0):
            seen2 = ld_acquire_i32(kbase + Int64(col) * Int64(4))
            if seen2 >= need:
                ok = Int32(1)
        allok = vote_all(ok)
    cute.arch.sync_warp()


@cute.jit
def release_reads(sync_base: Int64, kbase: Int64, group, loads, nnb):
    """Whole warp, after its fc2 loader's last acquire on expert `group`: count this loader in; the last of the
    expert's `loads` loaders (activation and weight loader of each of its fc2 tiles) puts the expert's column
    counters [kbase, kbase + nnb) and its read counter back to 0, after every loader that polls them is done.
    Ordering: each loader's polls (its lanes' ld.acquire, then the warp barrier that ends `acquire_cols`) come
    before its acq_rel arrival; the last arrival reads from all of them, and the warp barrier after it orders the
    resetting lanes' stores after that arrival."""
    lane = cute.arch.lane_idx()
    raddr = sync_base + Int64(READ_BASE + group) * Int64(4)
    rd = Int32(0)
    cute.arch.sync_warp()
    if lane == Int32(0):
        rd = atom_add_acqrel_i32(raddr, Int32(1))
    rd = cute.arch.shuffle_sync(rd, Int32(0))
    cute.arch.sync_warp()
    if rd == loads - Int32(1):
        if lane < nnb:
            st_i32(kbase + Int64(lane) * Int64(4), Int32(0))
        if lane == Int32(0):
            st_i32(raddr, Int32(0))


@cute.jit
def load_a_sfa_kacq(
    tma_atom_a,
    tma_atom_sfa,
    tma_tensor_a,
    tma_tensor_sfa,
    sA,
    sSFA,
    tile_mnk,
    tile,
    a_full,
    a_empty,
    a_bytes,
    sfa_bytes,
    num_sf_cycles,
    sf_stages: cutlass.Constexpr,
    kt_per_pack: cutlass.Constexpr,
    ab_stages: cutlass.Constexpr,
    a_phase,
    kbase: Int64,
    need,
    nnb1,
    cols_per_cycle: cutlass.Constexpr,
    sleep_ns: cutlass.Constexpr,
):
    """fc2_finalize's load_a_sfa (same TMA copies, same order) with a per-SF-cycle acquire:
    cycle c's q1 K-tiles and SFA pack read fc1 column tiles [c*cols, (c+1)*cols) only."""
    i32 = cutlass.Int32
    cluster = cute.make_layout((1, 1, 1))
    multicast = cute.make_layout(cute.slice_(cluster, (0, None, 0)).shape)
    mA = cute.domain_offset((tile.m_offset, 0), tma_tensor_a)
    gA_mkl = cute.local_tile(mA, cute.slice_(tile_mnk, (None, 0, None)), (None, None))
    tAsA, tAgA = cpasync.tma_partition(
        tma_atom_a,
        i32(0),
        multicast,
        cute.group_modes(sA, 0, 2),
        cute.group_modes(gA_mkl, 0, 2),
    )
    sf_m_off = (tile.m_offset + tile.group * i32(SF_M_ALIGN - 1)) & i32(-SF_M_ALIGN)
    mSFA = cute.domain_offset((sf_m_off, 0, 0), tma_tensor_sfa)
    gSFA_ml = cute.local_tile(mSFA, (tile_mnk[0], 1), (None, None, None))
    tAsSFA, tAgSFA = cpasync.tma_partition(
        tma_atom_sfa,
        i32(0),
        multicast,
        cute.group_modes(sSFA, 0, 2),
        cute.group_modes(gSFA_ml, 0, 2),
    )
    for sf_cycle in cutlass.range(num_sf_cycles):
        acquire_cols(kbase, sf_cycle * i32(cols_per_cycle), cols_per_cycle, nnb1, need, sleep_ns)
        fence_proxy_async_global()
        for sf_stage in cutlass.range_constexpr(sf_stages):
            global_sf_stage = sf_cycle * sf_stages + sf_stage
            for k_in_sf in cutlass.range_constexpr(kt_per_pack):
                local_k_tile = sf_stage * kt_per_pack + k_in_sf
                global_k_tile = sf_cycle * sf_stages * kt_per_pack + local_k_tile
                stage = local_k_tile & (ab_stages - 1)
                cute.arch.mbarrier_wait(a_empty + stage, a_phase)
                tx_bytes = a_bytes
                if cutlass.const_expr(k_in_sf == 0):
                    tx_bytes += sfa_bytes
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(a_full + stage, tx_bytes)
                if cutlass.const_expr(k_in_sf == 0):
                    cute.copy(
                        tma_atom_sfa,
                        tAgSFA[(None, tile.m_block, global_sf_stage, 0)],
                        tAsSFA[(None, sf_stage)],
                        tma_bar_ptr=a_full + stage,
                    )
                cute.copy(
                    tma_atom_a,
                    tAgA[(None, tile.m_block, global_k_tile)],
                    tAsA[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                )
                if cutlass.const_expr(stage == ab_stages - 1):
                    a_phase ^= 1
    return a_phase


# --------------------------------------------------------------------- work tile + pipe
def q1_rows(tile):
    """`tile` with its row range moved into q1 / sf1, where expert e's rows start Q1_GAP * e rows later."""
    shift = tile.group * Int32(Q1_GAP)
    return FusedWorkTile(
        tile.m_block,
        tile.n_block,
        tile.group,
        tile.m_offset + shift,
        tile.m_boundary + shift,
        tile.valid,
        tile.unit,
    )


@cute.jit
def stage_scatter_meta_valid(sTok, sWt, gTok, gWt, m_base, m_valid, tidx, bm):
    """FlashInfer's stage_scatter_meta, but an invalid slot gets token -1 (skipped) instead of the last valid
    token with weight 0: 0 * a non-finite accumulator would still add NaN to that token."""
    i32 = cutlass.Int32
    assert bm & (bm - 1) == 0, f"bm={bm} is not a power of two, so the mask below is not a modulo"
    slot = tidx & (bm - 1)
    tok = i32(-1)
    wt = cutlass.Float32(0.0)
    if slot < m_valid:
        tok = gTok[m_base + slot]
        wt = gWt[m_base + slot]
    sTok[slot] = tok
    sWt[slot] = wt


@cute.jit
def smem_to_gmem_scatter_valid(thr_s2r, sC, sTok, sWt, gOut, tile_mn, n_base, hidden):
    """FlashInfer's smem_to_gmem_scatter, skipping the rows of invalid slots (token -1)."""
    bm, bn = tile_mn
    f32 = cutlass.Float32
    tDsC = thr_s2r.partition_S(sC)
    tDcD = thr_s2r.partition_S(cute.make_identity_tensor((bm, bn)))
    m_iters, n_iters = cute.size(tDsC, mode=[1]), cute.size(tDsC, mode=[2])
    for mi in cutlass.range_constexpr(m_iters):
        local = tDcD[0, mi, 0][0]
        tok32 = sTok[local]
        tok = tok32.to(cutlass.Int64)
        w = sWt[local].to(f32)
        if tok32 >= cutlass.Int32(0):
            for ni in cutlass.range_constexpr(n_iters):
                src = tDsC[None, mi, ni]
                reg = cute.make_fragment_like(src)
                cute.autovec_copy(src, reg)
                col = n_base + tDcD[0, mi, ni][1]
                base = tok * hidden.to(cutlass.Int64) + col.to(cutlass.Int64)
                v0, v1 = w * reg[0].to(f32), w * reg[1].to(f32)
                v2, v3 = w * reg[2].to(f32), w * reg[3].to(f32)
                v4, v5 = w * reg[4].to(f32), w * reg[5].to(f32)
                v6, v7 = w * reg[6].to(f32), w * reg[7].to(f32)
                moe_epilogue.emit_scatter(gOut, base, v0, v1, v2, v3, v4, v5, v6, v7)


@cute.jit
def store_wg_scatter_valid(
    acc, thr_r2s, thr_s2r, sC, sTok, sWt, gTok, gWt, gOut, tile, tile_mn, hidden, out_dtype, epi_empty, epi_bar_id,
    mma_threads, tidx,
):  # fmt: skip
    """FlashInfer's store_wg_scatter with the two functions above: the rows of a tile past its expert's last row
    (read from the expert's q1 gap) never reach the output."""
    bm, bn = tile_mn
    i32 = cutlass.Int32
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
    moe_epilogue.rmem_to_smem(moe_epilogue.convert_acc(acc, out_dtype), thr_r2s, sC)
    m_base = tile.m_offset + tile.m_block * bm
    stage_scatter_meta_valid(
        sTok, sWt, gTok, gWt, m_base, min(max(tile.m_boundary - m_base, i32(0)), i32(bm)), tidx, bm
    )
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
    smem_to_gmem_scatter_valid(thr_s2r, sC, sTok, sWt, gOut, (bm, bn), tile.n_block * bn, hidden)
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
    cute.arch.mbarrier_arrive(epi_empty)


class FusedWorkTile:
    FIELDS = 7
    VALID = 5

    def __init__(self, m_block, n_block, group, m_offset, m_boundary, valid, unit):
        self.m_block, self.n_block, self.group = m_block, n_block, group
        self.m_offset, self.m_boundary, self.valid = m_offset, m_boundary, valid
        self.unit = unit

    def _fields(self):
        return (
            self.m_block,
            self.n_block,
            self.group,
            self.m_offset,
            self.m_boundary,
            self.valid,
            self.unit,
        )

    def store(self, work, stage):
        for i, v in enumerate(self._fields()):
            work[stage, i] = v

    @staticmethod
    def load(work, stage):
        return FusedWorkTile(*(work[stage, i] for i in range(FusedWorkTile.FIELDS)))

    def __extract_mlir_values__(self):
        vals = []
        for f in self._fields():
            vals.extend(extract_mlir_values(f))
        return vals

    def __new_from_mlir_values__(self, values):
        new_fields, i = [], 0
        for f in self._fields():
            w = len(extract_mlir_values(f))
            new_fields.append(new_from_mlir_values(f, values[i : i + w]))
            i += w
        return FusedWorkTile(*new_fields)


class FusedSchedProducer:
    def __init__(self, stages, sched_iter):
        self.stages, self.sched_iter = stages, sched_iter

    @staticmethod
    def create(stages):
        return FusedSchedProducer(stages, Int32(0))

    def __extract_mlir_values__(self):
        return extract_mlir_values(self.sched_iter)

    def __new_from_mlir_values__(self, values):
        return FusedSchedProducer(self.stages, new_from_mlir_values(self.sched_iter, values))

    @dsl_user_op
    @cute.jit
    def publish(self, work, full, empty, tile, *, loc=None, ip=None):
        stage = self.sched_iter % self.stages
        cute.arch.mbarrier_wait(empty + stage, ((self.sched_iter // self.stages) & 1) ^ 1)
        with cute.arch.elect_one():
            tile.store(work, stage)
            cute.arch.mbarrier_arrive(full + stage)
        self.sched_iter = self.sched_iter + Int32(1)

    @dsl_user_op
    @cute.jit
    def publish_sentinel(self, work, full, empty, *, loc=None, ip=None):
        stage = self.sched_iter % self.stages
        cute.arch.mbarrier_wait(empty + stage, ((self.sched_iter // self.stages) & 1) ^ 1)
        with cute.arch.elect_one():
            work[stage, FusedWorkTile.VALID] = Int32(0)
            cute.arch.mbarrier_arrive(full + stage)


class FusedSchedConsumer:
    def __init__(self, stages, sched_iter):
        self.stages, self.sched_iter = stages, sched_iter

    @staticmethod
    def create(stages):
        return FusedSchedConsumer(stages, Int32(0))

    def __extract_mlir_values__(self):
        return extract_mlir_values(self.sched_iter)

    def __new_from_mlir_values__(self, values):
        return FusedSchedConsumer(self.stages, new_from_mlir_values(self.sched_iter, values))

    @dsl_user_op
    @cute.jit
    def get_next_tile(self, work, full, empty, *, loc=None, ip=None) -> FusedWorkTile:
        stage = self.sched_iter % self.stages
        cute.arch.mbarrier_wait(full + stage, (self.sched_iter // self.stages) & 1)
        tile = FusedWorkTile.load(work, stage)
        cute.arch.sync_warp()
        if tile.valid != Int32(0):
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(empty + stage)
            self.sched_iter = self.sched_iter + Int32(1)
        return tile


def _align(n, a=128):
    return (n + a - 1) // a * a


# ------------------------------------------------------------------------------- kernel
class CuteDslSm120MoeMxfp8Mxfp4Fc12Fused:
    def __init__(self, cfg1, cfg2, grid_x):
        self.cfg1, self.cfg2, self.grid_x = cfg1, cfg2, grid_x
        assert cfg1.mma.swap_ab, "fused kernel: fc1 must use the swap-AB decode tile"
        assert cfg1.threads == cfg2.threads
        assert cfg1.num_sched_consumers == cfg2.num_sched_consumers
        assert cfg1.sched_stages == cfg2.sched_stages
        assert cfg1.mma_threads == cfg2.mma_threads
        assert cfg2.union_smem
        self.sleep_ns = SLEEP_NS
        self.prefetch_min_t1 = PREFETCH_MIN_T1
        self.split_cands = SPLIT_CANDS
        self.qcfg = _DEFAULT_QCFG
        self.sf1, self.sf2 = cfg1.load_sf, cfg2.load_sf
        bk1 = cfg1.TILE[2]
        assert cfg1.TILE[0] == GRANK_A
        assert self.sf1.k_tiles_per_pack_a(bk1) == 1
        kt1 = self.sf1.sfb_stages(cfg1.ab_stage, bk1) * self.sf1.k_tiles_per_pack_b(bk1)
        assert kt1 % cfg1.ab_stage == 0
        bk2 = cfg2.TILE[2]
        assert self.sf2.k_tiles_per_pack_b(bk2) == 1
        kt2 = self.sf2.sfa_stages(cfg2.ab_stage, bk2) * self.sf2.k_tiles_per_pack_a(bk2)
        assert kt2 % cfg2.ab_stage == 0

    @cute.jit
    def __call__(
        self,
        gA1: cute.Tensor,
        gB1_u8: cute.Tensor,
        gSFA1_u8: cute.Tensor,
        gSFB1_u8: cute.Tensor,
        gQ1: cute.Tensor,
        gSFQ_u8: cute.Tensor,
        offsets: cute.Tensor,
        gSplit: cute.Tensor,
        gCnt: cute.Tensor,
        gA2: cute.Tensor,
        gB2_u8: cute.Tensor,
        gSFA2_u8: cute.Tensor,
        gSFB2_u8: cute.Tensor,
        gOut: cute.Tensor,
        gTok: cute.Tensor,
        gWt: cute.Tensor,
        gSync: cute.Tensor,
        stream,
    ):
        c1, c2 = self.cfg1, self.cfg2
        sf_dtype = c1.load_sf.sf_dtype
        # ---------------- fc1 (swap-AB): A = weights (U/G halves), B = activations
        tiledmma1 = c1.mma.make_tiled_mma(c1.TILE)
        tiled_r2s1 = c1.epi.make_tiled_r2s(tiledmma1)
        gB1_e = cute.recast_tensor(gB1_u8, cutlass.Float4E2M1FN)
        E1, N21, K1 = (
            cute.size(gB1_e, mode=[0]),
            cute.size(gB1_e, mode=[1]),
            cute.size(gB1_e, mode=[2]),
        )
        gW1 = cute.make_tensor(
            gB1_e.iterator, cute.make_layout((N21, K1, E1), stride=(K1, 1, N21 * K1))
        )
        m_padded_sf1 = cute.size(gSFA1_u8, mode=[1])
        tok_ptr = cute.recast_ptr(gSFA1_u8.iterator, dtype=sf_dtype)
        wgt_ptr = cute.recast_ptr(gSFB1_u8.iterator, dtype=sf_dtype)
        gSFA1 = cute.make_tensor(wgt_ptr, self.sf1.deduce_sfa_layout(N21, K1, E1))
        gSFB1 = cute.make_tensor(tok_ptr, self.sf1.deduce_sfb_layout(m_padded_sf1, K1, 1))
        a_smem1 = c1.load_ab.make_smem_layout_a()
        b_smem1 = c1.load_ab.make_smem_layout_b()
        epi_smem1 = c1.epi.make_smem_layout(c1.TILE)
        bm1, bn1, bk1 = c1.TILE
        sfa_stages1 = c1.load_sf.sfa_stages(c1.ab_stage, bk1)
        sfb_stages1 = c1.load_sf.sfb_stages(c1.ab_stage, bk1)
        sfa_smem1 = c1.load_sf.make_smem_layout_sfa(bm1, sfa_stages1)
        sfb_smem1 = c1.load_sf.make_smem_layout_sfb(bn1, sfb_stages1)
        tma_atom_a1, tma_tensor_a1 = c1.load_ab.make_tma_atom_a(gW1, a_smem1)
        tma_atom_b1, tma_tensor_b1 = c1.load_ab.make_tma_atom_b(gA1, b_smem1)
        tma_atom_sfa1, tma_tensor_sfa1 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            gSFA1,
            cute.slice_(sfa_smem1, (None, None, 0)),
            (bm1, 1),
            num_multicast=1,
        )
        tma_atom_sfb1, tma_tensor_sfb1 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            gSFB1,
            cute.slice_(sfb_smem1, (None, None, 0)),
            (bn1, 1),
            num_multicast=1,
        )
        gate_sf_bytes = cute.size_in_bytes(sf_dtype, cute.slice_(sfa_smem1, (None, None, 0)))
        coarse_sf_bytes = cute.size_in_bytes(sf_dtype, cute.slice_(sfb_smem1, (None, None, 0)))
        self.a_bytes1 = 2 * c1.load_ab.tma_bytes_a
        self.sfa_bytes1 = 2 * gate_sf_bytes
        self.b_bytes1 = c1.load_ab.tma_bytes_b
        self.sfb_bytes1 = coarse_sf_bytes

        # ---------------- fc2: A = q1, B = weights
        tiledmma2 = c2.mma.make_tiled_mma(c2.TILE)
        tiled_r2s2 = c2.epi.make_tiled_r2s(tiledmma2)
        tiled_s2r2 = c2.epi.make_tiled_s2r(c2.TILE)
        gB2_e = cute.recast_tensor(gB2_u8, cutlass.Float4E2M1FN)
        E2, N2, K2 = (
            cute.size(gB2_e, mode=[0]),
            cute.size(gB2_e, mode=[1]),
            cute.size(gB2_e, mode=[2]),
        )
        gW2 = cute.make_tensor(
            gB2_e.iterator, cute.make_layout((N2, K2, E2), stride=(K2, 1, N2 * K2))
        )
        m_padded_sf2 = cute.size(gSFA2_u8, mode=[1])
        gSFA2 = cute.make_tensor(
            cute.recast_ptr(gSFA2_u8.iterator, dtype=sf_dtype),
            self.sf2.deduce_sfa_layout(m_padded_sf2, K2, 1),
        )
        gSFB2 = cute.make_tensor(
            cute.recast_ptr(gSFB2_u8.iterator, dtype=sf_dtype),
            self.sf2.deduce_sfb_layout(N2, K2, E2),
        )
        a_layout2 = cutlass.utils.LayoutEnum.from_tensor(gA2)
        self.a_is_m_major2 = a_layout2.is_m_major_a()
        a_smem2 = c2.load_ab.make_smem_layout_a()
        b_smem2 = c2.load_ab.make_smem_layout_b()
        epi_smem2 = c2.epi.make_smem_layout(c2.TILE)
        bm2, bn2, bk2 = c2.TILE
        sfa_stages2 = c2.load_sf.sfa_stages(c2.ab_stage, bk2)
        sfb_stages2 = c2.load_sf.sfb_stages(c2.ab_stage, bk2)
        sfa_smem2 = c2.load_sf.make_smem_layout_sfa(bm2, sfa_stages2)
        sfb_smem2 = c2.load_sf.make_smem_layout_sfb(bn2, sfb_stages2)
        tma_atom_a2, tma_tensor_a2 = c2.load_ab.make_tma_atom_a(gA2, a_smem2)
        tma_atom_b2, tma_tensor_b2 = c2.load_ab.make_tma_atom_b(gW2, b_smem2)
        tma_atom_sfa2, tma_tensor_sfa2 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            gSFA2,
            cute.slice_(sfa_smem2, (None, None, 0)),
            (bm2, 1),
            num_multicast=1,
        )
        tma_atom_sfb2, tma_tensor_sfb2 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            gSFB2,
            cute.slice_(sfb_smem2, (None, None, 0)),
            (bn2, 1),
            num_multicast=1,
        )
        self.a_bytes2 = c2.load_ab.tma_bytes_a
        self.sfa_bytes2 = cute.size_in_bytes(sf_dtype, cute.slice_(sfa_smem2, (None, None, 0)))
        self.b_bytes2 = c2.load_ab.tma_bytes_b
        self.sfb_bytes2 = cute.size_in_bytes(sf_dtype, cute.slice_(sfb_smem2, (None, None, 0)))

        # ---------------- one smem pool, fc1 and fc2 views alias it
        sfw = sf_dtype.width
        offs1 = {}
        cur = 0
        regions1 = [
            ("sA", cute.cosize(b_smem1) * c1.load_ab.b_smem_dtype.width // 8),
            ("sU", cute.cosize(a_smem1) * c1.load_ab.a_smem_dtype.width // 8),
            ("sG", cute.cosize(a_smem1) * c1.load_ab.a_smem_dtype.width // 8),
            ("sSFU", cute.cosize(sfa_smem1) * sfw // 8),
            ("sSFG", cute.cosize(sfa_smem1) * sfw // 8),
            ("sSFA", cute.cosize(sfb_smem1) * sfw // 8),
            ("sC", cute.cosize(epi_smem1) * c1.epi.out_dtype.width // 8 if c1.owns_epi_smem else 0),
        ]
        # fc1's epilogue sC first: it then lies under fc2's sA (q1), which the q1 loader
        # fills only after the phase barrier, and clear of sB/sSFB that EARLY_W2 fills
        # during that epilogue.  Every region stays 1024-aligned.
        regions1 = regions1[-1:] + regions1[:-1]
        for name, nbytes in regions1:
            cur = _align(cur, 1024)
            offs1[name] = cur
            cur += nbytes
        end1 = cur
        offs2 = {}
        cur = 0
        for name, nbytes in (
            ("sA", cute.cosize(a_smem2) * c2.load_ab.a_smem_dtype.width // 8),
            ("sB", cute.cosize(b_smem2) * c2.load_ab.b_smem_dtype.width // 8),
            ("sSFB", cute.cosize(sfb_smem2) * sfw // 8),
            ("sSFA", cute.cosize(sfa_smem2) * sfw // 8),
        ):
            # sC + scatter meta overlay sA and may run into sB: keep sA, sB contiguous.
            cur = _align(cur, 1024) if name != "sB" else _align(cur, 128)
            offs2[name] = cur
            cur += nbytes
        end2 = cur
        union_bytes2 = c2.epi.smem_bytes(c2.TILE) + c2.epi.aux_smem_bytes(c2.TILE)
        assert union_bytes2 <= offs2["sSFB"], "fc2 sC + meta must stay inside sA/sB"
        self.offs1, self.offs2 = offs1, offs2
        # EARLY_W2 writes sB/sSFB (fc2) while the math warps still run the fc1 epilogue,
        # which touches only sC (fc1): the byte ranges must be disjoint.
        sz2 = {
            "sB": cute.cosize(b_smem2) * c2.load_ab.b_smem_dtype.width // 8,
            "sSFB": cute.cosize(sfb_smem2) * sfw // 8,
        }
        sc1 = (offs1["sC"], offs1["sC"] + dict(regions1)["sC"])
        rng2 = {k: (offs2[k], offs2[k] + v) for k, v in sz2.items()}
        overlap = any(lo < sc1[1] and sc1[0] < hi for lo, hi in rng2.values())
        assert not overlap, "EARLY_W2 needs sB/sSFB (fc2) disjoint from sC (fc1)"
        assert c1.owns_epi_smem, "EARLY_W2 needs the fc1 epilogue's own sC region"
        pool_bytes = _align(max(end1, end2), 1024)
        epi_empty_bars2 = c2.epi.num_empty_barriers
        assert c1.epi.num_empty_barriers == 0

        @cute.struct
        class SharedStorage:
            a_full1: cute.struct.MemRange[c1.I64, c1.ab_stage]
            a_empty1: cute.struct.MemRange[c1.I64, c1.ab_stage]
            b_full1: cute.struct.MemRange[c1.I64, c1.ab_stage]
            b_empty1: cute.struct.MemRange[c1.I64, c1.ab_stage]
            a_full2: cute.struct.MemRange[c2.I64, c2.ab_stage]
            a_empty2: cute.struct.MemRange[c2.I64, c2.ab_stage]
            b_full2: cute.struct.MemRange[c2.I64, c2.ab_stage]
            b_empty2: cute.struct.MemRange[c2.I64, c2.ab_stage]
            epi_empty2: cute.struct.MemRange[c2.I64, epi_empty_bars2]
            sfull: cute.struct.MemRange[c1.I64, c1.sched_stages]
            sempty: cute.struct.MemRange[c1.I64, c1.sched_stages]
            work: cute.struct.MemRange[c1.I32, c1.sched_stages * FusedWorkTile.FIELDS]
            tdone: cute.struct.MemRange[c1.I64, 1]
            pool: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, pool_bytes], 1024]

        smem_size = SharedStorage.size_in_bytes()  # type: ignore[attr-defined]
        cap = cutlass.utils.SmemAllocator.capacity_in_bytes()
        assert smem_size <= cap, f"fused smem {smem_size} B > {cap} B"
        self.storage = SharedStorage

        self.kernel(
            tiledmma1,
            tiled_r2s1,
            tiledmma2,
            tiled_r2s2,
            tiled_s2r2,
            tma_atom_a1,
            tma_atom_b1,
            tma_atom_sfa1,
            tma_atom_sfb1,
            tma_tensor_a1,
            tma_tensor_b1,
            tma_tensor_sfa1,
            tma_tensor_sfb1,
            tma_atom_a2,
            tma_atom_b2,
            tma_atom_sfa2,
            tma_atom_sfb2,
            tma_tensor_a2,
            tma_tensor_b2,
            tma_tensor_sfa2,
            tma_tensor_sfb2,
            gQ1,
            gSFQ_u8,
            offsets,
            gSplit,
            gCnt,
            gOut,
            gTok,
            gWt,
            gSync,
            a_smem1,
            b_smem1,
            sfa_smem1,
            sfb_smem1,
            epi_smem1,
            a_smem2,
            b_smem2,
            sfa_smem2,
            sfb_smem2,
            epi_smem2,
        ).launch(
            grid=[self.grid_x, 1, 1],
            block=[c1.threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=c1.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiledmma1,
        tiled_r2s1,
        tiledmma2,
        tiled_r2s2,
        tiled_s2r2,
        tma_atom_a1,
        tma_atom_b1,
        tma_atom_sfa1,
        tma_atom_sfb1,
        tma_tensor_a1: cute.Tensor,
        tma_tensor_b1: cute.Tensor,
        tma_tensor_sfa1: cute.Tensor,
        tma_tensor_sfb1: cute.Tensor,
        tma_atom_a2,
        tma_atom_b2,
        tma_atom_sfa2,
        tma_atom_sfb2,
        tma_tensor_a2: cute.Tensor,
        tma_tensor_b2: cute.Tensor,
        tma_tensor_sfa2: cute.Tensor,
        tma_tensor_sfb2: cute.Tensor,
        gQ1: cute.Tensor,
        gSFQ_u8: cute.Tensor,
        offsets: cute.Tensor,
        gSplit: cute.Tensor,
        gCnt: cute.Tensor,
        gOut: cute.Tensor,
        gTok: cute.Tensor,
        gWt: cute.Tensor,
        gSync: cute.Tensor,
        a_smem1,
        b_smem1,
        sfa_smem1,
        sfb_smem1,
        epi_smem1,
        a_smem2,
        b_smem2,
        sfa_smem2,
        sfb_smem2,
        epi_smem2,
    ):
        c1 = self.cfg1
        c2 = self.cfg2
        i32 = cutlass.Int32
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        bm1, bn1, bk1 = c1.TILE
        bm2, bn2, bk2 = c2.TILE
        pm1, pn1 = bn1, bm1  # swap-AB: tokens are the tile's N
        pm2, pn2 = bm2, bn2
        # fc1 geometry (as fc1_act_q1's kernel)
        M1, N1 = cute.size(gQ1, mode=[0]), cute.size(gQ1, mode=[1])
        sfq_m_padded = cute.size(gSFQ_u8, mode=[1]) // UE8M0_PACK_NUM
        gSFQ = cute.make_tensor(
            gSFQ_u8.iterator,
            cute.make_layout(
                (cute.size(gSFQ_u8, mode=[0]), sfq_m_padded, UE8M0_PACK_NUM),
                stride=(UE8M0_PACK_NUM * sfq_m_padded, UE8M0_PACK_NUM, 1),
            ),
        )
        gQ1_t = cute.make_tensor(gQ1.iterator, cute.make_layout((N1, M1), stride=(1, N1)))
        K1 = cute.size(tma_tensor_b1, mode=[1])
        num_groups = cute.size(offsets, mode=[0]) - 1
        nnb1 = ceil_div(N1, pn1)
        kt_per_pack1 = self.sf1.k_tiles_per_pack_b(bk1)
        sf_stages1 = self.sf1.sfb_stages(c1.ab_stage, bk1)
        ncyc1 = ceil_div(K1, self.sf1.grank_b * self.sf1.PACK_NSF * sf_stages1)
        # fc2 geometry (as fc2_finalize's kernel)
        N2 = cute.size(gOut, mode=[1])
        K2 = cute.size(tma_tensor_b2, mode=[1])
        nnb2 = ceil_div(N2, pn2)
        kt_per_pack2 = self.sf2.k_tiles_per_pack_a(bk2)
        sf_stages2 = self.sf2.sfa_stages(c2.ab_stage, bk2)
        ncyc2 = ceil_div(K2, self.sf2.grank_a * self.sf2.PACK_NSF * sf_stages2)
        # fc1 column tiles (pn1 wide) one fc2 SF cycle reads (its K-tiles and its SFA packs)
        kcols2 = sf_stages2 * kt_per_pack2 * bk2 // pn1
        assert kcols2 * pn1 == sf_stages2 * kt_per_pack2 * bk2 and 1 <= kcols2 <= 32
        assert self.sf2.grank_a * self.sf2.PACK_NSF * sf_stages2 == kcols2 * pn1

        smem = cutlass.utils.SmemAllocator()
        stg = smem.allocate(self.storage)
        pool = stg.pool.data_ptr()
        o1, o2 = self.offs1, self.offs2
        # fc1 views
        sA1 = cute.make_tensor(
            cute.recast_ptr(pool + o1["sA"], b_smem1.inner, dtype=c1.load_ab.b_smem_dtype),
            b_smem1.outer,
        )
        sU1 = cute.make_tensor(
            cute.recast_ptr(pool + o1["sU"], a_smem1.inner, dtype=c1.load_ab.a_smem_dtype),
            a_smem1.outer,
        )
        sG1 = cute.make_tensor(
            cute.recast_ptr(pool + o1["sG"], a_smem1.inner, dtype=c1.load_ab.a_smem_dtype),
            a_smem1.outer,
        )
        sSFU1 = cute.make_tensor(
            cute.recast_ptr(pool + o1["sSFU"], dtype=c1.load_sf.sf_dtype), sfa_smem1
        )
        sSFG1 = cute.make_tensor(
            cute.recast_ptr(pool + o1["sSFG"], dtype=c1.load_sf.sf_dtype), sfa_smem1
        )
        sSFA1 = cute.make_tensor(
            cute.recast_ptr(pool + o1["sSFA"], dtype=c1.load_sf.sf_dtype), sfb_smem1
        )
        sC1_stages = cute.make_tensor(
            cute.recast_ptr(pool + o1["sC"], epi_smem1.inner, dtype=c1.epi.out_dtype),
            epi_smem1.outer,
        )
        sC1 = cute.slice_(sC1_stages, (None, None, 0))
        # fc2 views
        sA2 = cute.make_tensor(
            cute.recast_ptr(pool + o2["sA"], a_smem2.inner, dtype=c2.load_ab.a_smem_dtype),
            a_smem2.outer,
        )
        sB2 = cute.make_tensor(
            cute.recast_ptr(pool + o2["sB"], b_smem2.inner, dtype=c2.load_ab.b_smem_dtype),
            b_smem2.outer,
        )
        sSFB2 = cute.make_tensor(
            cute.recast_ptr(pool + o2["sSFB"], dtype=c2.load_sf.sf_dtype), sfb_smem2
        )
        sSFA2 = cute.make_tensor(
            cute.recast_ptr(pool + o2["sSFA"], dtype=c2.load_sf.sf_dtype), sfa_smem2
        )
        sC2_stages = cute.make_tensor(
            cute.recast_ptr(pool + o2["sA"], dtype=c2.epi.out_dtype), epi_smem2
        )
        sC2 = cute.slice_(sC2_stages, (None, None, 0))
        sTok_ptr = cute.recast_ptr(sC2_stages.iterator + cute.cosize(epi_smem2), dtype=c2.I32)
        sTok = cute.make_tensor(sTok_ptr, cute.make_layout(bm2))
        sWt = cute.make_tensor(
            cute.recast_ptr(sTok_ptr + bm2, dtype=cutlass.Float32), cute.make_layout(bm2)
        )

        a_full1, a_empty1 = stg.a_full1.data_ptr(), stg.a_empty1.data_ptr()
        b_full1, b_empty1 = stg.b_full1.data_ptr(), stg.b_empty1.data_ptr()
        a_full2, a_empty2 = stg.a_full2.data_ptr(), stg.a_empty2.data_ptr()
        b_full2, b_empty2 = stg.b_full2.data_ptr(), stg.b_empty2.data_ptr()
        epi_empty2 = stg.epi_empty2.data_ptr()
        sfull, sempty = stg.sfull.data_ptr(), stg.sempty.data_ptr()
        sWork = stg.work.get_tensor(cute.make_layout((c1.sched_stages, FusedWorkTile.FIELDS)))
        tdone = stg.tdone.data_ptr()
        sync_base = _addr(gSync)

        if warp_idx == 0:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(c1.ab_stage):
                    cute.arch.mbarrier_init(a_full1 + s, 1)
                    cute.arch.mbarrier_init(a_empty1 + s, c1.mma_threads)
                    cute.arch.mbarrier_init(b_full1 + s, 1)
                    cute.arch.mbarrier_init(b_empty1 + s, c1.mma_threads)
                for s in cutlass.range_constexpr(c2.ab_stage):
                    cute.arch.mbarrier_init(a_full2 + s, 1)
                    cute.arch.mbarrier_init(a_empty2 + s, c2.mma_threads)
                    cute.arch.mbarrier_init(b_full2 + s, 1)
                    cute.arch.mbarrier_init(b_empty2 + s, c2.mma_threads)
                for s in cutlass.range_constexpr(c2.epi.num_empty_barriers):
                    cute.arch.mbarrier_init(epi_empty2 + s, c2.epi.empty_barrier_arrivals)
                for s in cutlass.range_constexpr(c1.sched_stages):
                    cute.arch.mbarrier_init(sfull + s, 1)
                    cute.arch.mbarrier_init(sempty + s, c1.num_sched_consumers)
                cute.arch.mbarrier_init(tdone, c1.num_math_warps)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        # The phase barrier: math warps + the q1 loader warp (EARLY_W2: the weight loader
        # does not take it).
        trans_threads = c1.mma_threads + 32
        # Everything that calls into the configs is hoisted out of the runtime `if`.
        tiled_s2r1 = c1.epi.make_tiled_s2r(c1.TILE)
        swap_threads_m = c1.epi.s2g_threads_n(c1.TILE)
        swap_n_store = c1.epi.num_store_threads
        split_act = c1.activation
        is_prod = c1.is_prod_wg(warp_idx)

        if is_prod:
            cute.arch.setmaxregister_decrease(c1.reg_prod)

            if warp_idx == c1.sched_warp:
                prod = FusedSchedProducer.create(c1.sched_stages)
                # First claim before the tile counts: its round trip overlaps the wait and their loads.
                old = i32(0)
                if lane == i32(0):
                    old = atom_add_relaxed_i32(sync_base, i32(1))
                # The route (offsets) is the router's output: read it only after the PDL wait.
                if cutlass.const_expr(c1.enable_pdl):
                    cute.arch.griddepcontrol_wait()
                cl = count_loads(offsets, num_groups)
                mb1 = count_m_blocks_lane(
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
                    pm1,
                )
                mb2 = count_m_blocks_lane(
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
                    pm2,
                )
                T1 = warp_total(mb1) * nnb1
                T2 = warp_total(mb2) * nnb2
                S = choose_splits(T1, self.grid_x, ncyc1, self.split_cands)
                U1 = T1 * S
                U = U1 + T2
                fc2_flags = i32(1) + (i32(1) << i32(PHASE2_BIT))
                if T1 >= i32(self.prefetch_min_t1):
                    fc2_flags = fc2_flags + (i32(1) << i32(PREFETCH_BIT))
                # Atomic claims return v; the unit is v.
                claim_off = i32(0)
                last_v = U + i32(self.grid_x - 1)
                did_claim = i32(1)
                u = cute.arch.shuffle_sync(old, i32(0))
                v = u
                tpar = i32(0)
                while u < U:
                    if u < U1:
                        t = u // S
                        sch = moe_scheduler.MoeTileScheduler.create(
                            pm1, num_groups, nnb1, 1, t, offsets
                        )
                        has, e, m_tile, n_tile, m_off, m_bnd = sch.get_next_block(offsets)
                        valid = i32(1)
                        if S > i32(1):
                            valid = i32(1) + (S << i32(16))
                        prod.publish(
                            sWork,
                            sfull,
                            sempty,
                            FusedWorkTile(n_tile, m_tile, e, m_off, m_bnd, valid, u),
                        )
                    else:
                        sch2 = moe_scheduler.MoeTileScheduler.create(
                            pm2, num_groups, nnb2, 1, u - U1, offsets
                        )
                        has2, e2, m_tile2, n_tile2, m_off2, m_bnd2 = sch2.get_next_block(offsets)
                        prod.publish(
                            sWork,
                            sfull,
                            sempty,
                            FusedWorkTile(m_tile2, n_tile2, e2, m_off2, m_bnd2, fc2_flags, u),
                        )
                    # Claim the next unit only once this one's mainloop is done: a CTA busy
                    # with fc1 must not hoard fc2 tiles that idle CTAs could start (and
                    # prefetch weights for) right away.
                    cute.arch.mbarrier_wait(tdone, tpar)
                    tpar = tpar ^ i32(1)
                    old = i32(0)
                    if lane == i32(0):
                        old = atom_add_relaxed_i32(sync_base, i32(1))
                    v = cute.arch.shuffle_sync(old, i32(0))
                    u = v + claim_off
                    did_claim = i32(1)
                # Every claiming CTA ends with exactly one failing claim, so the claim values
                # run 0..last_v: whoever draws last_v is the last claimer of this launch.
                if did_claim != i32(0):
                    if v == last_v:
                        if lane == i32(0):
                            st_i32(sync_base, i32(0))
                prod.publish_sentinel(sWork, sfull, sempty)

            if warp_idx == c1.load_warp_0:
                # fc1: weights (U/G halves); fc2: q1 rows (after the expert's release)
                cons = FusedSchedConsumer.create(c1.sched_stages)
                tile = cons.get_next_tile(sWork, sfull, sempty)
                a_phase = i32(1)
                go = is_fc1(tile.valid)
                while go != i32(0):
                    c_lo, c_hi = cycle_range(tile.valid, tile.unit, ncyc1)
                    a_phase = load_a_sfa_swap(
                        tma_atom_a1,
                        tma_atom_sfa1,
                        tma_tensor_a1,
                        tma_tensor_sfa1,
                        sU1,
                        sG1,
                        sSFU1,
                        sSFG1,
                        c1.TILE,
                        tile,
                        N1,
                        a_full1,
                        a_empty1,
                        self.a_bytes1,
                        self.sfa_bytes1,
                        c_hi,
                        sf_stages1,
                        kt_per_pack1,
                        c1.ab_stage,
                        a_phase,
                        c_lo,
                    )
                    tile = cons.get_next_tile(sWork, sfull, sempty)
                    go = is_fc1(tile.valid)
                bar_sync(TRANS_BAR_ID, trans_threads)
                fence_proxy_async_shared()
                a_phase2, epi_phase = i32(1), i32(1)
                while tile.valid != i32(0):
                    kbase = sync_base + Int64(KDONE_BASE + tile.group * KCOLS_MAX) * Int64(4)
                    need_c = ceil_div(tile.m_boundary - tile.m_offset, pm1)
                    cute.arch.mbarrier_wait(epi_empty2, epi_phase)
                    epi_phase ^= 1
                    a_phase2 = load_a_sfa_kacq(
                        tma_atom_a2,
                        tma_atom_sfa2,
                        tma_tensor_a2,
                        tma_tensor_sfa2,
                        sA2,
                        sSFA2,
                        c2.TILE,
                        q1_rows(tile),
                        a_full2,
                        a_empty2,
                        self.a_bytes2,
                        self.sfa_bytes2,
                        ncyc2,
                        sf_stages2,
                        kt_per_pack2,
                        c2.ab_stage,
                        a_phase2,
                        kbase,
                        need_c,
                        nnb1,
                        kcols2,
                        self.sleep_ns,
                    )
                    release_reads(
                        sync_base,
                        kbase,
                        tile.group,
                        ceil_div(tile.m_boundary - tile.m_offset, pm2) * nnb2 * i32(2),
                        nnb1,
                    )
                    tile = cons.get_next_tile(sWork, sfull, sempty)

            if warp_idx == c1.load_warp_1:
                # fc1: activations (after the PDL wait); fc2: weights (no wait at all)
                cons = FusedSchedConsumer.create(c1.sched_stages)
                tile = cons.get_next_tile(sWork, sfull, sempty)
                b_phase = i32(1)
                go = is_fc1(tile.valid)
                ran_fc1 = go
                if go != i32(0):
                    if cutlass.const_expr(c1.enable_pdl):
                        cute.arch.griddepcontrol_wait()
                while go != i32(0):
                    c_lo, c_hi = cycle_range(tile.valid, tile.unit, ncyc1)
                    b_phase = load_b_sfb_swap(
                        tma_atom_b1,
                        tma_atom_sfb1,
                        tma_tensor_b1,
                        tma_tensor_sfb1,
                        sA1,
                        sSFA1,
                        c1.TILE,
                        tile,
                        b_full1,
                        b_empty1,
                        self.b_bytes1,
                        self.sfb_bytes1,
                        c_hi,
                        sf_stages1,
                        kt_per_pack1,
                        c1.ab_stage,
                        b_phase,
                        c_lo,
                    )
                    tile = cons.get_next_tile(sWork, sfull, sempty)
                    go = is_fc1(tile.valid)
                # EARLY_W2 (no phase barrier here): sB/sSFB are disjoint from the fc1
                # epilogue's sC, and every fc1 stage this CTA loaded was consumed before its
                # mainloop arrived on tdone (which the scheduler waited on before publishing
                # this fc2 tile).
                b_phase2, epi_phase = i32(1), i32(1)
                first_w2 = ran_fc1
                while tile.valid != i32(0):
                    wait_b = i32(1) - ((tile.valid >> i32(PREFETCH_BIT)) & i32(1))
                    if first_w2 != i32(0):
                        wait_b = i32(0)
                    first_w2 = i32(0)
                    kbase_b = sync_base + Int64(KDONE_BASE + tile.group * KCOLS_MAX) * Int64(4)
                    if wait_b != i32(0):
                        # No early weight stream for this launch: wait for the expert too.
                        acquire_cols(
                            kbase_b,
                            i32(0),
                            kcols2,
                            nnb1,
                            ceil_div(tile.m_boundary - tile.m_offset, pm1),
                            self.sleep_ns,
                        )
                    release_reads(
                        sync_base,
                        kbase_b,
                        tile.group,
                        ceil_div(tile.m_boundary - tile.m_offset, pm2) * nnb2 * i32(2),
                        nnb1,
                    )
                    cute.arch.mbarrier_wait(epi_empty2, epi_phase)
                    epi_phase ^= 1
                    b_phase2 = fc2k.load_b_sfb(
                        tma_atom_b2,
                        tma_atom_sfb2,
                        tma_tensor_b2,
                        tma_tensor_sfb2,
                        sB2,
                        sSFB2,
                        c2.TILE,
                        tile,
                        b_full2,
                        b_empty2,
                        self.b_bytes2,
                        self.sfb_bytes2,
                        ncyc2,
                        sf_stages2,
                        kt_per_pack2,
                        c2.ab_stage,
                        b_phase2,
                    )
                    tile = cons.get_next_tile(sWork, sfull, sempty)

        else:
            cute.arch.setmaxregister_increase(c1.reg_math)
            thr_r2s1 = tiled_r2s1.get_slice(tidx)
            thr_s2r1 = tiled_s2r1.get_slice(tidx)
            thr_r2s2 = tiled_r2s2.get_slice(tidx)
            thr_s2r2 = tiled_s2r2.get_slice(tidx)
            cons = FusedSchedConsumer.create(c1.sched_stages)
            tile = cons.get_next_tile(sWork, sfull, sempty)
            go = is_fc1(tile.valid)
            if go != i32(0):
                if cutlass.const_expr(c1.enable_pdl):
                    cute.arch.griddepcontrol_wait()
            a_phase, b_phase = i32(0), i32(0)
            while go != i32(0):
                c_lo, c_hi = cycle_range(tile.valid, tile.unit, ncyc1)
                acc, acc_g, a_phase, b_phase = mma_swap(
                    tiledmma1,
                    c1.mma,
                    self.sf1,
                    sU1,
                    sG1,
                    sA1,
                    sSFU1,
                    sSFG1,
                    sSFA1,
                    (bm1, bn1),
                    bk1,
                    c1.ACC,
                    c1.load_ab.a_smem_dtype,
                    c1.load_ab.b_dtype,
                    c1.load_ab.a_unpack_bits,
                    tidx,
                    a_full1,
                    a_empty1,
                    b_full1,
                    b_empty1,
                    c_hi - c_lo,
                    sf_stages1,
                    kt_per_pack1,
                    c1.ab_stage,
                    a_phase,
                    b_phase,
                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(tdone)
                fin = i32(1)
                S_t = splits_of(tile.valid)
                if S_t > i32(1):
                    fin = reduce_partials(
                        acc,
                        acc_g,
                        gSplit,
                        gCnt,
                        tile.unit,
                        S_t,
                        tidx,
                        c1.mma_threads,
                        c1.epi_bar_id,
                    )
                split_act(acc, acc_g)
                if fin != i32(0):
                    moe_epilogue.store_wg_q1_swap(
                        acc,
                        thr_r2s1,
                        thr_s2r1,
                        sC1,
                        gQ1_t,
                        gSFQ,
                        q1_rows(tile),
                        (bm1, bn1),
                        c1.epi.out_dtype,
                        self.qcfg,
                        c1.epi_bar_id,
                        c1.mma_threads,
                        SF_M_ALIGN,
                        UE8M0_PACK_NUM,
                        tidx,
                        swap_threads_m,
                        swap_n_store,
                    )
                    # release this tile's q1/sf1 to the fc2 tiles of its expert (thread 0's
                    # atom.release after the CTA barrier covers every math thread's q1/sf1
                    # stores by cumulativity, as CUTLASS's semaphore)
                    fence_proxy_async_global()
                    cute.arch.barrier(barrier_id=c1.epi_bar_id, number_of_threads=c1.mma_threads)
                    if tidx == i32(0):
                        atom_add_release_i32(
                            sync_base
                            + Int64(KDONE_BASE + tile.group * KCOLS_MAX + tile.m_block) * Int64(4),
                            i32(1),
                        )
                tile = cons.get_next_tile(sWork, sfull, sempty)
                go = is_fc1(tile.valid)
            fence_proxy_async_shared()
            bar_arrive(TRANS_BAR_ID, trans_threads)
            if cutlass.const_expr(c1.enable_pdl):
                cute.arch.griddepcontrol_wait()
            a_phase2, b_phase2 = i32(0), i32(0)
            while tile.valid != i32(0):
                acc2, a_phase2, b_phase2 = fc2k.mma(
                    tiledmma2,
                    c2.mma,
                    self.sf2,
                    sA2,
                    sB2,
                    sSFA2,
                    sSFB2,
                    (bm2, bn2),
                    bk2,
                    c2.ACC,
                    c2.load_ab.a_dtype,
                    c2.load_ab.b_smem_dtype,
                    self.a_is_m_major2,
                    c2.load_ab.b_unpack_bits,
                    tidx,
                    a_full2,
                    a_empty2,
                    b_full2,
                    b_empty2,
                    ncyc2,
                    sf_stages2,
                    kt_per_pack2,
                    c2.ab_stage,
                    a_phase2,
                    b_phase2,
                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(tdone)
                store_wg_scatter_valid(
                    acc2,
                    thr_r2s2,
                    thr_s2r2,
                    sC2,
                    sTok,
                    sWt,
                    gTok,
                    gWt,
                    gOut,
                    tile,
                    (bm2, bn2),
                    N2,
                    c2.epi.out_dtype,
                    epi_empty2,
                    c2.epi_bar_id,
                    c2.mma_threads,
                    tidx,
                )
                tile = cons.get_next_tile(sWork, sfull, sempty)

        # No exit protocol: the last claimer resets the claim counter, and the last fc2 loader
        # of each expert past its acquires (`release_reads`) resets that expert's read and column counters.


# --------------------------------------------------------------------------- host side


def make_sync_workspace(device) -> torch.Tensor:
    """The kernel's control words: int32 [SYNC_WORDS] zeros. Reused by every launch (launches sharing them run in
    stream order): each launch puts the words it used back to 0."""
    return torch.zeros(SYNC_WORDS, dtype=torch.int32, device=device)


_COMPILED: dict = {}


def cute_dsl_sm12x_fc12_fused_mxfp8_mxfp4(
    a_q,
    a_scale,
    w1,
    w1_scale,
    m_indptr,
    w2,
    w2_scale,
    src_token,
    pair_scales,
    num_tokens: int,
    *,
    out_q: torch.Tensor,
    out_sf: torch.Tensor,
    out: torch.Tensor,
    swiglu_limit,
    sync: torch.Tensor,
    split_scratch: torch.Tensor,
    split_counters: torch.Tensor,
):
    """fc1 (+ SwiGLU + MXFP8 q1) and fc2 (+ routing-weight scatter) in one PDL launch (decode shapes: <= 32 rows
    per expert). ``out_sf`` and ``out`` must start zeroed (the route kernel zero-fills them); ``out_q`` /
    ``out_sf`` hold each expert's rows followed by Q1_GAP free rows (``out_buffers``). w1_scale /
    w2_scale: TensorRT-LLM's stored 128x4-swizzled UE8M0 weight scales, read in place. ``sync`` / ``split_*``: the
    load-time workspaces (``make_sync_workspace``, ``make_workspace``), zero between launches."""
    swiglu_limit = fc1h._normalize_swiglu_limit(ActivationType.Swiglu, swiglu_limit)
    m, n1, k1 = int(a_q.shape[0]), int(w1.shape[1]) // 2, int(w1.shape[2]) * 2
    n2, k2 = int(w2.shape[1]), int(w2.shape[2]) * 2
    num_experts = int(w1.shape[0])
    assert num_experts <= MAX_GROUPS
    w1_scale = weight_sf_operand(w1_scale, num_experts, 2 * n1, k1)
    w2_scale = weight_sf_operand(w2_scale, num_experts, n2, k2)
    props = torch.cuda.get_device_properties(a_q.device)
    grid_x, sm_version = props.multi_processor_count, f"sm_{props.major}{props.minor}"
    tile1 = fc1h.select_tile(total_rows=m, n=n1, k=k1, num_experts=num_experts, num_sms=grid_x)
    tile2 = fc2h.select_tile(total_rows=m, n=n2, num_experts=num_experts, num_sms=grid_x)
    assert tuple(tile1[:2]) == (8, 128) and tuple(tile2[:2]) == (FC2_TILE_M, 128), (tile1, tile2)
    op1 = fc1h._op(
        n1,
        k1,
        tuple(tile1),
        torch.float8_e4m3fn,
        ActivationType.Swiglu,
        EpiMethod.WG_QUANT_SWAP,
        True,
        swiglu_limit,
    )
    op2 = fc2h.CuteDslSm120GroupedMxfp8Mxfp4Fc2FinalizeOp(
        n2, k2, tuple(tile2), EpiMethod.WG_SCATTER, True
    )
    indptr = m_indptr.to(torch.int32)
    args1 = make_args(
        a_q,
        a_scale,
        w1,
        w1_scale,
        out_q,
        out_sf.view(torch.uint8),
        indptr,
        op1.cfg.epi,
        op1.cfg.TILE,
        split_scratch,
        split_counters,
    )
    args2 = fc2k.make_args(
        out_q,
        out_sf,
        w2,
        w2_scale,
        out,
        src_token.to(torch.int32),
        pair_scales.to(torch.float32),
        indptr,
        op2.cfg.epi,
        op2.cfg.TILE,
    )
    sync_t = from_dlpack(sync, assumed_align=16).mark_layout_dynamic()
    args = (*args1[:9], *args2[:7], sync_t, args1[9])
    assert ceil_div(n1, 128) <= KCOLS_MAX, "KACQ: more fc1 column tiles than KCOLS_MAX"
    key = (op1.tactic, op2.tactic, swiglu_limit, grid_x, sm_version)
    hit = _COMPILED.get(key)
    if hit is None:
        hit = cute.compile(
            CuteDslSm120MoeMxfp8Mxfp4Fc12Fused(
                weight_sf_cfg(op1.cfg), weight_sf_cfg(op2.cfg), grid_x
            ),
            *args,
        )
        _COMPILED[key] = hit
    hit(*args)
    return out


# ======================================================================================================================
# 5. Buffers, workspaces and run_fc12
#   New.
# ======================================================================================================================
# Host side of the SM12x decode chain behind the fused router (whose launch writes the route and q0): the route
# buffers and the one zero-filled q1 / sf1 / out buffer of a launch, the kernel's control words and split-K scratch, and
# the fused fc1 + fc2 launch, on TensorRT-LLM's expert storage (the layout ``moe_weights.load_routed_experts`` fills)
# read in place.


def make_route_memory(max_rows: int, num_experts: int, hidden: int, top_k: int, device) -> tuple:
    """One buffer pair holding FlashInfer's route workspace for up to `max_rows` rows (``route_buffers`` views it)."""
    n13, n2 = _fi_route.mxfp8_q0_route_workspace_shapes(max_rows, hidden, top_k, num_experts)
    return torch.empty(n13, dtype=torch.uint16, device=device), torch.empty(
        n2, dtype=torch.int16, device=device
    )


def route_buffers(x: torch.Tensor, top_k: int, num_experts: int, memory: tuple):
    """FlashInfer's route workspace (``Mxfp8Q0RouteWorkspace``) for the rows of `x`, as views of `memory`
    (``make_route_memory``): the buffers the fused router fills (per-expert offsets, each pair's row and weight, the
    rows' MXFP8 q0 and its scales) and the fused kernel reads."""
    ids = torch.empty(x.shape[0], top_k, dtype=torch.int32, device="meta")  # only its shape is read
    return _fi_route.make_mxfp8_q0_route_workspace(x, ids, num_experts, *memory)


def out_buffers(m: int, top_k: int, num_experts: int, inter: int, hidden: int, device):
    """(zeroed, q1, sf1, out), views of one uint8 buffer: the fc1 output codes q1 [m * top_k + Q1_GAP * E, I]
    (E4M3, each expert's rows followed by its gap), their scale words sf1 and the BF16 output [m, H]. `zeroed` is sf1
    and out, the part the route launch zero-fills: fc1 stores only the scale bytes of real K blocks, and fc2 reads a
    word's other bytes as the scales of q1's zero-filled out-of-range columns (0 x a garbage scale can be NaN); fc2
    scatter-adds into out. q1 rows fc1 does not write are read only into accumulator rows the scatter skips."""
    pairs = m * top_k
    q1_rows_n = pairs + Q1_GAP * num_experts
    sf1_shape = fc1h.out_sf_shape(q1_rows_n, inter, num_experts)
    n_q1 = q1_rows_n * inter
    n_sf1 = sf1_shape[0] * sf1_shape[1] * 4
    off_sf1 = _align(n_q1, 256)
    off_out = _align(off_sf1 + n_sf1, 256)
    buf = torch.empty(off_out + m * hidden * 2, dtype=torch.uint8, device=device)
    q1 = buf[:n_q1].view(torch.float8_e4m3fn).view(q1_rows_n, inter)
    sf1 = buf[off_sf1 : off_sf1 + n_sf1].view(torch.int32).view(sf1_shape)
    out = buf[off_out:].view(torch.bfloat16).view(m, hidden)
    return buf[off_sf1:], q1, sf1, out


def make_scratch(device) -> dict:
    """The fused kernel's memory that launches reuse: its control words (``sync``) and its fc1 split-K scratch and
    counters (``split_scratch`` / ``split_counters``), all counters 0 between launches."""
    grid_x = torch.cuda.get_device_properties(device).multi_processor_count
    scratch, counters = make_workspace(device, grid_x)
    return dict(sync=make_sync_workspace(device), split_scratch=scratch, split_counters=counters)


def expert_views(w31: torch.Tensor, w2: torch.Tensor):
    """TensorRT-LLM's int64-packed expert storage as the kernels' uint8 operands (views): w31 [E, 2I, H/16] ->
    [E, 2I, H/2], w2 [E, H, I/16] -> [E, H, I/2]."""
    e, n1, k1 = w31.shape
    _, n2, k2 = w2.shape
    return w31.view(torch.uint8).view(e, n1, k1 * 8), w2.view(torch.uint8).view(e, n2, k2 * 8)


def run_fc12(
    route,
    w31,
    w31_sf,
    w2,
    w2_sf,
    m,
    q1,
    sf1,
    out,
    swiglu_limit,
    sync,
    split_scratch,
    split_counters,
):
    """The fused fc1 + fc2 launch on a routed workspace's tensors (offsets, token_map, token_weights, q_out,
    scale_out)."""
    offsets, token_map, token_weights, a_q, a_sf = route
    w1u, w2u = expert_views(w31, w2)
    cute_dsl_sm12x_fc12_fused_mxfp8_mxfp4(
        a_q, a_sf, w1u, w31_sf, offsets, w2u, w2_sf, token_map, token_weights, m,
        out_q=q1, out_sf=sf1, out=out, swiglu_limit=swiglu_limit, sync=sync, split_scratch=split_scratch,
        split_counters=split_counters,
    )  # fmt: skip
    return out
