# Copyright (c) 2026 by FlashInfer team.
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

"""NVFP4-to-BF16 SW128 shared-memory transform routines."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32
from cutlass.experimental import primitives as prims

from .config import MB_RAW_EMPTY, MB_XF_EMPTY, MB_XF_FULL, Nvfp4PrimsConfig
from .ptx_intrinsics import (
    dequant_chunk16_and_store_sw128,
    ld_shared_b32,
    ld_shared_v4_b32,
    load_v_sep_scale_word,
    mbar_wait,
    sf4_to_bf16x2_pairs,
)


@cute.jit
def transform_half_tile(
    raw_stage_addr: Int32,
    xf_stage_addr: Int32,
    token: Int32,
    slab_in_half: Int32,
    *,
    d_half: cutlass.Constexpr[int],
    is_v: cutlass.Constexpr[bool],
    cfg: cutlass.Constexpr[Nvfp4PrimsConfig],
) -> None:
    """Convert one 64-channel slab of ``token`` from raw NVFP4 into SW128 BF16."""
    slab = Int32(d_half * 2) + slab_in_half
    swz = token & Int32(7)
    dst_row = xf_stage_addr + slab_in_half * Int32(16384) + token * Int32(128)

    if cutlass.const_expr(cfg.interleaved_kv):
        # Hoist payload v4 loads BEFORE scale conversion so all SMEM reads overlap!
        row_addr = raw_stage_addr + (
            (token >> Int32(2)) * Int32(640) + (token & Int32(3)) * Int32(144)
            if cfg.is_nhd_kv
            else token * Int32(144)
        )
        p_base = row_addr + (slab << Int32(5))
        sf_word = ld_shared_b32(row_addr + Int32(128) + (slab << Int32(2)))
        w0, w1, w2, w3 = ld_shared_v4_b32(p_base)
        w4, w5, w6, w7 = ld_shared_v4_b32(p_base + Int32(16))
        sf0, sf1, sf2, sf3 = sf4_to_bf16x2_pairs(sf_word)
        dequant_chunk16_and_store_sw128(w0, w1, w2, w3, sf0, sf1, dst_row, swz, 0)
        dequant_chunk16_and_store_sw128(w4, w5, w6, w7, sf2, sf3, dst_row, swz, 4)
    else:
        row_addr = raw_stage_addr + token * Int32(128)
        sf_stage_addr = raw_stage_addr + Int32(16384)
        if cutlass.const_expr(is_v):
            group_addr = (
                sf_stage_addr + ((token & Int32(-4)) << Int32(4)) + (slab << Int32(4))
            )
            sf_word = load_v_sep_scale_word(group_addr, token & Int32(3))
        else:
            sf_word = ld_shared_b32(
                sf_stage_addr + (token << Int32(4)) + (slab << Int32(2))
            )
        # Conflict-minimized gather4 transform with hoisted payload loads
        flip = slab_in_half ^ (token & Int32(1))
        p_base = row_addr + (slab << Int32(5))
        c0_off = flip << Int32(4)
        c1_off = (flip ^ Int32(1)) << Int32(4)
        w0, w1, w2, w3 = ld_shared_v4_b32(p_base + c0_off)
        w4, w5, w6, w7 = ld_shared_v4_b32(p_base + c1_off)
        sf_sel = Int32(0x3210) ^ (flip * Int32(0x2222))
        sf_ord = cute.arch.inline_ptx(
            "prmt.b32 {$w0}, {$r0}, {$r0}, {$r1};",
            write_only_types=[Int32],
            read_only_args=[sf_word, sf_sel],
        )
        sf0, sf1, sf2, sf3 = sf4_to_bf16x2_pairs(sf_ord)
        seg0_base = flip << Int32(2)
        seg1_base = (flip ^ Int32(1)) << Int32(2)
        s0 = ((seg0_base + Int32(0)) ^ swz) << Int32(4)
        s1 = ((seg0_base + Int32(1)) ^ swz) << Int32(4)
        s2 = ((seg0_base + Int32(2)) ^ swz) << Int32(4)
        s3 = ((seg0_base + Int32(3)) ^ swz) << Int32(4)
        cute.arch.inline_ptx(
            """{
                .reg .b8 b0, b1, b2, b3;
                .reg .b32 o0, o1, o2, o3;
                mov.b32 {b0, b1, b2, b3}, {$r0};
                cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
                cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
                mul.rn.bf16x2 o0, o0, {$r4}; mul.rn.bf16x2 o1, o1, {$r4};
                mul.rn.bf16x2 o2, o2, {$r4}; mul.rn.bf16x2 o3, o3, {$r4};
                st.shared.v4.b32 [{$r6}], {o0, o1, o2, o3};
                mov.b32 {b0, b1, b2, b3}, {$r1};
                cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
                cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
                mul.rn.bf16x2 o0, o0, {$r4}; mul.rn.bf16x2 o1, o1, {$r4};
                mul.rn.bf16x2 o2, o2, {$r4}; mul.rn.bf16x2 o3, o3, {$r4};
                st.shared.v4.b32 [{$r7}], {o0, o1, o2, o3};
                mov.b32 {b0, b1, b2, b3}, {$r2};
                cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
                cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
                mul.rn.bf16x2 o0, o0, {$r5}; mul.rn.bf16x2 o1, o1, {$r5};
                mul.rn.bf16x2 o2, o2, {$r5}; mul.rn.bf16x2 o3, o3, {$r5};
                st.shared.v4.b32 [{$r8}], {o0, o1, o2, o3};
                mov.b32 {b0, b1, b2, b3}, {$r3};
                cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
                cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
                mul.rn.bf16x2 o0, o0, {$r5}; mul.rn.bf16x2 o1, o1, {$r5};
                mul.rn.bf16x2 o2, o2, {$r5}; mul.rn.bf16x2 o3, o3, {$r5};
                st.shared.v4.b32 [{$r9}], {o0, o1, o2, o3};
            }""",
            read_only_args=[
                w0,
                w1,
                w2,
                w3,
                sf0,
                sf1,
                dst_row + s0,
                dst_row + s1,
                dst_row + s2,
                dst_row + s3,
            ],
        )
        t0 = ((seg1_base + Int32(0)) ^ swz) << Int32(4)
        t1 = ((seg1_base + Int32(1)) ^ swz) << Int32(4)
        t2 = ((seg1_base + Int32(2)) ^ swz) << Int32(4)
        t3 = ((seg1_base + Int32(3)) ^ swz) << Int32(4)
        cute.arch.inline_ptx(
            """{
                .reg .b8 b0, b1, b2, b3;
                .reg .b32 o0, o1, o2, o3;
                mov.b32 {b0, b1, b2, b3}, {$r0};
                cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
                cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
                mul.rn.bf16x2 o0, o0, {$r4}; mul.rn.bf16x2 o1, o1, {$r4};
                mul.rn.bf16x2 o2, o2, {$r4}; mul.rn.bf16x2 o3, o3, {$r4};
                st.shared.v4.b32 [{$r6}], {o0, o1, o2, o3};
                mov.b32 {b0, b1, b2, b3}, {$r1};
                cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
                cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
                mul.rn.bf16x2 o0, o0, {$r4}; mul.rn.bf16x2 o1, o1, {$r4};
                mul.rn.bf16x2 o2, o2, {$r4}; mul.rn.bf16x2 o3, o3, {$r4};
                st.shared.v4.b32 [{$r7}], {o0, o1, o2, o3};
                mov.b32 {b0, b1, b2, b3}, {$r2};
                cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
                cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
                mul.rn.bf16x2 o0, o0, {$r5}; mul.rn.bf16x2 o1, o1, {$r5};
                mul.rn.bf16x2 o2, o2, {$r5}; mul.rn.bf16x2 o3, o3, {$r5};
                st.shared.v4.b32 [{$r8}], {o0, o1, o2, o3};
                mov.b32 {b0, b1, b2, b3}, {$r3};
                cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
                cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
                mul.rn.bf16x2 o0, o0, {$r5}; mul.rn.bf16x2 o1, o1, {$r5};
                mul.rn.bf16x2 o2, o2, {$r5}; mul.rn.bf16x2 o3, o3, {$r5};
                st.shared.v4.b32 [{$r9}], {o0, o1, o2, o3};
            }""",
            read_only_args=[
                w4,
                w5,
                w6,
                w7,
                sf2,
                sf3,
                dst_row + t0,
                dst_row + t1,
                dst_row + t2,
                dst_row + t3,
            ],
        )


@cute.jit
def transform_rows_tile_both_halves(
    r_addr: Int32,
    xf_base_addr: Int32,
    xf_slot: Int32,
    xf_empty_phase: Int32,
    raw_slot: Int32,
    token: Int32,
    slab_in_half: Int32,
    mbar_arr,
    *,
    cfg: cutlass.Constexpr[Nvfp4PrimsConfig],
):
    """Transform full K or V rows tile (d_half=0 and d_half=1) with 0-way 16-byte ld.shared scales."""
    row_addr = r_addr + (
        (token >> Int32(2)) * Int32(640) + (token & Int32(3)) * Int32(144)
        if cfg.is_nhd_kv
        else token * Int32(144)
    )
    swz = token & Int32(7)
    # Single 0-way bank-conflict 16-byte ld.shared loads ALL 4 slab scale words at once!
    sfa, sfb, sfc, sfd = ld_shared_v4_b32(row_addr + Int32(128))
    sf_d0 = sfa
    sf_d1 = sfc
    if slab_in_half != Int32(0):
        sf_d0 = sfb
        sf_d1 = sfd

    # d_half = 0: hoist payload loads before XF_EMPTY wait
    p0 = row_addr + (slab_in_half << Int32(5))
    w0, w1, w2, w3 = ld_shared_v4_b32(p0)
    w4, w5, w6, w7 = ld_shared_v4_b32(p0 + Int32(16))
    mbar_wait(mbar_arr.subview(MB_XF_EMPTY + xf_slot).data_ptr(), xf_empty_phase)
    dst_row0 = (
        xf_base_addr
        + xf_slot * Int32(cfg.xf_stage_bytes)
        + slab_in_half * Int32(16384)
        + token * Int32(128)
    )
    sf0, sf1, sf2, sf3 = sf4_to_bf16x2_pairs(sf_d0)
    dequant_chunk16_and_store_sw128(w0, w1, w2, w3, sf0, sf1, dst_row0, swz, 0)
    dequant_chunk16_and_store_sw128(w4, w5, w6, w7, sf2, sf3, dst_row0, swz, 4)
    cute.arch.fence_view_async_shared()
    prims.mbarrier_arrive(mbar_arr.subview(MB_XF_FULL + xf_slot).data_ptr())
    xf_slot = xf_slot + Int32(1)
    if xf_slot == Int32(cfg.num_xf_stages):
        xf_slot = Int32(0)
        xf_empty_phase = xf_empty_phase ^ Int32(1)

    # d_half = 1: hoist payload loads before XF_EMPTY wait; arrive RAW_EMPTY before fence!
    p1 = row_addr + ((Int32(2) + slab_in_half) << Int32(5))
    u0, u1, u2, u3 = ld_shared_v4_b32(p1)
    u4, u5, u6, u7 = ld_shared_v4_b32(p1 + Int32(16))
    mbar_wait(mbar_arr.subview(MB_XF_EMPTY + xf_slot).data_ptr(), xf_empty_phase)
    dst_row1 = (
        xf_base_addr
        + xf_slot * Int32(cfg.xf_stage_bytes)
        + slab_in_half * Int32(16384)
        + token * Int32(128)
    )
    sf0, sf1, sf2, sf3 = sf4_to_bf16x2_pairs(sf_d1)
    dequant_chunk16_and_store_sw128(u0, u1, u2, u3, sf0, sf1, dst_row1, swz, 0)
    dequant_chunk16_and_store_sw128(u4, u5, u6, u7, sf2, sf3, dst_row1, swz, 4)
    # All raw loads (u0..u7) have been consumed -> release RAW_EMPTY BEFORE async fence!
    prims.mbarrier_arrive(mbar_arr.subview(MB_RAW_EMPTY + raw_slot).data_ptr())
    cute.arch.fence_view_async_shared()
    prims.mbarrier_arrive(mbar_arr.subview(MB_XF_FULL + xf_slot).data_ptr())
    xf_slot = xf_slot + Int32(1)
    if xf_slot == Int32(cfg.num_xf_stages):
        xf_slot = Int32(0)
        xf_empty_phase = xf_empty_phase ^ Int32(1)
    return xf_slot, xf_empty_phase
