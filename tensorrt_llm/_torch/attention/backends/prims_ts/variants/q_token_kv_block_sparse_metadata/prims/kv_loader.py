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

"""Work decoding, fragment locator resolution, and raw KV/scale loaders."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32

from .config import Nvfp4PrimsConfig
from .ptx_intrinsics import (
    cp_async_cg_16,
    cp_async_cg_16_zero,
    cp_async_mbarrier_arrive,
    gather4_lane,
)


@cute.jit
def resolve_direct_q1_route(
    route_idx: Int32,
    g_cu_seqlens_q: cute.Pointer,
    g_q1_t2r: cute.Pointer,
    g_q1_pos: cute.Pointer,
    q1_num_rows: Int32,
    q1_block_table_rows: Int32,
    q1_pos_len: Int32,
    q1_block_topk: Int32,
    q1_model_len: Int32,
    q1_fixed_query_len: Int32,
    *,
    is_packed_q1: cutlass.Constexpr[bool],
    is_fixed_q1: cutlass.Constexpr[bool] = False,
):
    """Resolve G=1 direct route -> (q_row, req, visible_tokens, seq_len_kv, q_len)."""
    if cutlass.const_expr(is_packed_q1):
        row = Int32(g_cu_seqlens_q[route_idx])
        row_end = Int32(g_cu_seqlens_q[route_idx + Int32(1)])
        valid_q = (row >= Int32(0)) & (row < q1_num_rows) & (row_end == row + Int32(1))
    else:
        row = route_idx
        valid_q = (row >= Int32(0)) & (row < q1_num_rows)
    req = Int32(-1)
    visible = Int32(0)
    if valid_q:
        pos = Int64(-1)
        if cutlass.const_expr(is_fixed_q1):
            tok_in_req = Int32(0)
            if q1_fixed_query_len == Int32(1):
                req = row
            elif q1_fixed_query_len > Int32(1):
                req = row // q1_fixed_query_len
                tok_in_req = row - req * q1_fixed_query_len
            if (req >= Int32(0)) & (req < q1_pos_len):
                length = Int64(g_q1_pos[req])
                if length > Int64(0):
                    pos = length - Int64(q1_fixed_query_len) + Int64(tok_in_req)
        else:
            req = Int32(g_q1_t2r[row])
            if row < q1_pos_len:
                pos = Int64(g_q1_pos[row])
        if (
            (req >= Int32(0))
            & (req < q1_block_table_rows)
            & (pos >= Int64(0))
            & (pos < Int64(q1_model_len))
        ):
            visible = Int32(pos + Int64(1))
    complete = cute.math.min(visible >> Int32(2), q1_block_topk)
    tail = visible & Int32(3)
    seq_len_kv = cute.math.max(complete * Int32(4) + tail, Int32(1))
    q_len = cutlass.select_(valid_q, Int32(1), Int32(0))
    return row, req, visible, seq_len_kv, q_len


@cute.jit
def decode_tail_split_idx(
    linear_idx: Int32,
    tail_unsplit_n: Int32,
    num_routes: Int32,
    g_seqlens_kv: cute.Pointer,
    *,
    cfg: cutlass.Constexpr[Nvfp4PrimsConfig],
):
    """Decode 1D persistent work index into (route, hk, tail_slot, split_id)."""
    tail_slot = Int32(-1)
    split_id = Int32(0)
    logical_id = linear_idx
    if linear_idx >= tail_unsplit_n:
        t_off = linear_idx - tail_unsplit_n
        tail_slot = t_off >> Int32(1)
        split_id = t_off & Int32(1)
        logical_id = tail_unsplit_n + tail_slot
    if cutlass.const_expr(cfg.num_kv_heads == 1):
        rpos = logical_id
        hk = Int32(0)
    else:
        rpos = logical_id // Int32(cfg.num_kv_heads)
        hk = logical_id - rpos * Int32(cfg.num_kv_heads)
    if cutlass.const_expr(cfg.use_route_order):
        route = Int32(g_seqlens_kv[num_routes + rpos])
    else:
        route = rpos
    return route, hk, tail_slot, split_id


@cute.jit
def resolve_init_work(
    init_work,
    g_seqlens_kv: cute.Pointer,
    g_cu_seqlens_q: cute.Pointer,
    g_q1_t2r: cute.Pointer,
    g_q1_pos: cute.Pointer,
    q1_block_topk: Int32,
    q1_model_len: Int32,
    num_routes: Int32,
    tail_unsplit_n: Int32,
    *,
    cfg: cutlass.Constexpr[Nvfp4PrimsConfig],
):
    """Resolve initial CTA work coordinates AFTER setmaxregister as warp-uniform scalars."""
    if cutlass.const_expr(cfg.is_direct_q1):
        init_route = cute.arch.make_warp_uniform(Int32(init_work[Int32(0)]))
        init_hk = cute.arch.make_warp_uniform(Int32(init_work[Int32(1)]))
        init_seq_kv = cute.arch.make_warp_uniform(Int32(init_work[Int32(2)]))
        init_q1_row = cute.arch.make_warp_uniform(Int32(init_work[Int32(3)]))
        init_q_len = cute.arch.make_warp_uniform(Int32(init_work[Int32(4)]))
        init_split_idx = cute.arch.make_warp_uniform(Int32(init_work[Int32(5)]))
        init_q1_req = cute.arch.make_warp_uniform(Int32(init_work[Int32(6)]))
        init_q1_vis = cute.arch.make_warp_uniform(Int32(init_work[Int32(7)]))
        init_q_off = init_q1_row
    elif cutlass.const_expr(cfg.use_adaptive_wf):
        init_route = cute.arch.make_warp_uniform(Int32(init_work[Int32(0)]))
        init_hk = cute.arch.make_warp_uniform(Int32(init_work[Int32(1)]))
        init_seq_kv = cute.arch.make_warp_uniform(Int32(init_work[Int32(2)]))
        init_q_off = cute.arch.make_warp_uniform(Int32(init_work[Int32(3)]))
        init_q_len = cute.arch.make_warp_uniform(Int32(init_work[Int32(4)]))
        init_split_idx = cute.arch.make_warp_uniform(Int32(init_work[Int32(5)]))
        init_q1_row = Int32(0)
        init_q1_req = cute.arch.make_warp_uniform(
            Int32(init_work[Int32(6)])
        )  # own_sr (active_splits)
        init_q1_vis = cute.arch.make_warp_uniform(
            Int32(init_work[Int32(7)])
        )  # own_sbase in [0, wf_budget)
    elif cutlass.const_expr(cfg.use_tail_split):
        _, _, bid_z = cute.arch.block_idx()
        lin = cute.arch.make_warp_uniform(Int32(bid_z))
        r, hk, tslot, sid = decode_tail_split_idx(
            lin, tail_unsplit_n, num_routes, g_seqlens_kv, cfg=cfg
        )
        init_route = cute.arch.make_warp_uniform(r)
        init_hk = cute.arch.make_warp_uniform(hk)
        init_split_idx = Int32(0)
        init_q1_row = Int32(0)
        init_q1_req = cute.arch.make_warp_uniform(tslot)
        init_q1_vis = cute.arch.make_warp_uniform(sid)
        init_seq_kv = cute.arch.make_warp_uniform(Int32(g_seqlens_kv[init_route]))
        init_q_off = cute.arch.make_warp_uniform(Int32(g_cu_seqlens_q[init_route]))
        init_q_len = cute.arch.make_warp_uniform(
            Int32(g_cu_seqlens_q[init_route + Int32(1)]) - init_q_off
        )
    else:
        bid_x, bid_y, bid_z = cute.arch.block_idx()
        init_split_idx = cute.arch.make_warp_uniform(
            Int32(bid_x) if cfg.use_split_kv else Int32(0)
        )
        init_hk = cute.arch.make_warp_uniform(Int32(bid_y))
        init_rpos = cute.arch.make_warp_uniform(Int32(bid_z))
        if cutlass.const_expr(cfg.use_route_order):
            init_route = cute.arch.make_warp_uniform(
                Int32(g_seqlens_kv[num_routes + init_rpos])
            )
        else:
            init_route = init_rpos
        init_q1_row = Int32(0)
        init_q1_req = Int32(-1)
        init_q1_vis = Int32(0)
        init_seq_kv = cute.arch.make_warp_uniform(Int32(g_seqlens_kv[init_route]))
        init_q_off = cute.arch.make_warp_uniform(Int32(g_cu_seqlens_q[init_route]))
        init_q_len = cute.arch.make_warp_uniform(
            Int32(g_cu_seqlens_q[init_route + Int32(1)]) - init_q_off
        )
    return (
        init_split_idx,
        init_hk,
        init_route,
        init_seq_kv,
        init_q_off,
        init_q_len,
        init_q1_row,
        init_q1_req,
        init_q1_vis,
    )


@cute.jit
def load_tile_fragment_locators(
    route_idx: Int32,
    h_k_idx: Int32,
    tile_idx: Int32,
    frag_in_tile: Int32,
    num_valid_pages: Int32,
    g_page_table: cute.Pointer,
    page_table_stride: Int64,
    # direct Q1 fields (unused when not is_direct_q1):
    q1_row: Int32,
    q1_req: Int32,
    q1_visible: Int32,
    g_q1_block_ids: cute.Pointer,
    q1_block_ids_stride: Int64,
    q1_block_topk: Int32,
    g_q1_block_table: cute.Pointer,
    q1_block_table_stride: Int64,
    q1_block_table_width: Int32,
    *,
    cfg: cutlass.Constexpr[Nvfp4PrimsConfig],
) -> Int32:
    """Resolve 4-token fragment ``frag_in_tile`` (0..31) for tile ``tile_idx``."""
    slot = tile_idx * Int32(32) + frag_in_tile
    if cutlass.const_expr(cfg.is_direct_q1):
        complete = cute.math.min(q1_visible >> Int32(2), q1_block_topk)
        tail = q1_visible & Int32(3)
        logical = Int32(-1)
        if slot < complete:
            cand = Int32(
                g_q1_block_ids[Int64(q1_row) * q1_block_ids_stride + Int64(slot)]
            )
            if (cand >= Int32(0)) & (cand < (q1_visible >> Int32(2))):
                logical = cand
        elif (slot == complete) & (tail > Int32(0)):
            logical = q1_visible >> Int32(2)
        out_loc = Int32(-4) if cfg.is_nhd_kv else Int32(-1)
        if logical >= Int32(0):
            if cutlass.const_expr(cfg.is_pow2_subpages):
                sp = logical >> Int32(cfg.subpage_shift)
                sub = logical & Int32(cfg.subpage_mask)
            else:
                sp = logical // Int32(cfg.subpages_per_page)
                sub = logical - sp * Int32(cfg.subpages_per_page)
            if sp < q1_block_table_width:
                phys = Int32(
                    g_q1_block_table[Int64(q1_req) * q1_block_table_stride + Int64(sp)]
                )
                if phys >= Int32(0):
                    if cutlass.const_expr(cfg.is_nhd_kv):
                        out_loc = phys * Int32(cfg.storage_page_size) + (
                            sub << Int32(2)
                        )
                    else:
                        out_loc = (phys * Int32(cfg.num_kv_heads) + h_k_idx) * Int32(
                            cfg.subpages_per_page
                        ) + sub
        return out_loc

    # Grouped metadata route (G >= 2):
    loc = Int32(-1)
    if slot < num_valid_pages:
        loc = Int32(g_page_table[Int64(route_idx) * page_table_stride + Int64(slot)])
    if cutlass.const_expr(cfg.is_nhd_kv):
        # In NHD, flat_native_kv_tma is False so metadata emits head-unaware
        # loc = phys * subpages + sub. Multiplying by 4 gives exact 3D TMA token
        # coord phys * storage_page_size + sub * 4 with ZERO division (and -1 -> -4 OOB)!
        return cutlass.select_(loc >= Int32(0), loc << Int32(2), Int32(-4))

    if cutlass.const_expr(cfg.interleaved_kv):
        if cutlass.const_expr(cfg.flat_locator_heads > 1):
            # Metadata wrote page * Hkv * subpages + subpage (head 0); add head offset,
            # keeping negative sentinels negative via sign-bit OR.
            return (loc + h_k_idx * Int32(cfg.subpages_per_page)) | (loc >> Int32(31))
        if cutlass.const_expr(cfg.num_kv_heads > 1):
            out_loc = Int32(-1)
            if loc >= Int32(0):
                if cutlass.const_expr(cfg.is_pow2_subpages):
                    phys = loc >> Int32(cfg.subpage_shift)
                    sub = loc & Int32(cfg.subpage_mask)
                else:
                    phys = loc // Int32(cfg.subpages_per_page)
                    sub = loc - phys * Int32(cfg.subpages_per_page)
                out_loc = (phys * Int32(cfg.num_kv_heads) + h_k_idx) * Int32(
                    cfg.subpages_per_page
                ) + sub
            return out_loc
        return loc

    # Separate scales (sep): metadata always emits encoded page * subpages + subpage.
    if cutlass.const_expr(cfg.num_kv_heads == 1):
        return loc
    out_loc = Int32(-1)
    if loc >= Int32(0):
        if cutlass.const_expr(cfg.is_pow2_subpages):
            phys = loc >> Int32(cfg.subpage_shift)
            sub = loc & Int32(cfg.subpage_mask)
        else:
            phys = loc // Int32(cfg.subpages_per_page)
            sub = loc - phys * Int32(cfg.subpages_per_page)
        out_loc = (phys * Int32(cfg.num_kv_heads) + h_k_idx) * Int32(
            cfg.subpages_per_page
        ) + sub
    return out_loc


@cute.jit
def issue_raw_kv_half(
    raw_stage_addr: Int32,
    mbar_addr: Int32,
    sf_mbar_addr: Int32,
    tma_desc_kv: cute.Pointer,
    tma_desc_sf: cute.Pointer,
    sf_ptr: cute.Pointer,
    loc: Int32,
    h_k_idx: Int32,
    lane: Int32,
    ld_rank: Int32,
    *,
    cfg: cutlass.Constexpr[Nvfp4PrimsConfig],
) -> None:
    """Half-tile TMA issue by one of 2 loader warps (ld_rank 0: frags 0..15; 1: 16..31).

    Lanes 0..15 hold the 16 fragments owned by this loader warp.
    - rows: 4 gather4 TMAs per warp (lanes 0, 4, 8, 12) = 9,216 B.
    - sep gather4: 4 payload gather4s + 4 scale gather4s per warp = 9,216 B.
    """
    frag_idx = (ld_rank << Int32(4)) + (lane & Int32(15))
    in_half = lane < Int32(16)
    is_leader4 = in_half & ((lane & Int32(3)) == Int32(0))
    if cutlass.const_expr(cfg.is_nhd_kv):
        if cutlass.const_expr(cfg.interleaved_kv):
            cute.arch.inline_ptx(
                "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                "[{$r0}], [{$r1}, {{$r3}, {$r4}, {$r5}}], [{$r2}];",
                read_only_args=[
                    raw_stage_addr + frag_idx * Int32(640),
                    tma_desc_kv.toint(Int64),
                    mbar_addr,
                    Int32(0),
                    h_k_idx,
                    loc,
                ],
                predicate=in_half,
            )
        else:
            cute.arch.inline_ptx(
                "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                "[{$r0}], [{$r1}, {{$r3}, {$r4}, {$r5}}], [{$r2}];",
                read_only_args=[
                    raw_stage_addr + frag_idx * Int32(512),
                    tma_desc_kv.toint(Int64),
                    mbar_addr,
                    Int32(0),
                    h_k_idx,
                    loc,
                ],
                predicate=in_half,
            )
            # Asynchronous 2x cp.async.cg 16-byte across all 32 lanes (64 tokens = 1,024 B/warp)
            # tracked by cp.async.mbarrier.arrive (zero warp HBM stall, zero TMA contention).
            f_local = lane >> Int32(1)
            f_tok_base = (lane & Int32(1)) << Int32(1)
            loc_l = cute.arch.shuffle_sync(loc, f_local)
            sf_f_idx = (ld_rank << Int32(4)) + f_local
            sf_dst0 = (
                raw_stage_addr
                + Int32(16384)
                + (sf_f_idx << Int32(6))
                + (f_tok_base << Int32(4))
            )
            sf_valid = loc_l >= Int32(0)
            sf_step = Int64(cfg.num_kv_heads * 16)
            sf_tok0 = cutlass.select_(sf_valid, loc_l + f_tok_base, Int32(0))
            sf_a0 = sf_ptr.toint() + (
                Int64(sf_tok0) * Int64(cfg.num_kv_heads) + Int64(h_k_idx)
            ) * Int64(16)
            if sf_valid:
                cp_async_cg_16(sf_dst0, sf_a0)
                cp_async_cg_16(sf_dst0 + Int32(16), sf_a0 + sf_step)
            else:
                cp_async_cg_16_zero(sf_dst0, sf_a0)
                cp_async_cg_16_zero(sf_dst0 + Int32(16), sf_a0)
            cp_async_mbarrier_arrive(sf_mbar_addr)
    elif cutlass.const_expr(cfg.interleaved_kv):
        r1 = cute.arch.shuffle_sync(loc, (lane + Int32(1)) & Int32(31))
        r2 = cute.arch.shuffle_sync(loc, (lane + Int32(2)) & Int32(31))
        r3 = cute.arch.shuffle_sync(loc, (lane + Int32(3)) & Int32(31))
        gather4_lane(
            raw_stage_addr + frag_idx * Int32(576),
            tma_desc_kv,
            mbar_addr,
            loc,
            r1,
            r2,
            r3,
            is_leader4,
        )
    else:
        r1 = cute.arch.shuffle_sync(loc, (lane + Int32(1)) & Int32(31))
        r2 = cute.arch.shuffle_sync(loc, (lane + Int32(2)) & Int32(31))
        r3 = cute.arch.shuffle_sync(loc, (lane + Int32(3)) & Int32(31))
        gather4_lane(
            raw_stage_addr + frag_idx * Int32(512),
            tma_desc_kv,
            mbar_addr,
            loc,
            r1,
            r2,
            r3,
            is_leader4,
        )
        if cutlass.const_expr(not cfg.use_3warp_sep_loader):
            gather4_lane(
                raw_stage_addr + Int32(16384) + frag_idx * Int32(64),
                tma_desc_sf,
                mbar_addr,
                loc,
                r1,
                r2,
                r3,
                is_leader4,
            )


@cute.jit
def issue_raw_sep_scales_full(
    raw_stage_addr: Int32,
    mbar_addr: Int32,
    tma_desc_sf: cute.Pointer,
    loc: Int32,
    h_k_idx: Int32,
    lane: Int32,
    *,
    cfg: cutlass.Constexpr[Nvfp4PrimsConfig],
) -> None:
    """Warp 15 issues all scale TMAs (2,048 B) in parallel with payload Warps 13 & 14."""
    if cutlass.const_expr(cfg.is_nhd_kv):
        cute.arch.inline_ptx(
            "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
            "[{$r0}], [{$r1}, {{$r3}, {$r4}, {$r5}}], [{$r2}];",
            read_only_args=[
                raw_stage_addr + Int32(16384) + lane * Int32(128),
                tma_desc_sf.toint(Int64),
                mbar_addr,
                Int32(0),
                h_k_idx,
                loc,
            ],
        )
    else:
        r1 = cute.arch.shuffle_sync(loc, (lane + Int32(1)) & Int32(31))
        r2 = cute.arch.shuffle_sync(loc, (lane + Int32(2)) & Int32(31))
        r3 = cute.arch.shuffle_sync(loc, (lane + Int32(3)) & Int32(31))
        gather4_lane(
            raw_stage_addr + Int32(16384) + lane * Int32(64),
            tma_desc_sf,
            mbar_addr,
            loc,
            r1,
            r2,
            r3,
            (lane & Int32(3)) == Int32(0),
        )


@cute.jit
def load_membership_keep_word(
    route_idx: Int32,
    tile_idx: Int32,
    q_token_idx: Int32,
    col_base: Int32,
    num_valid_pages: Int32,
    g_memberships: cute.Pointer,
    membership_stride: Int32,
    *,
    cfg: cutlass.Constexpr[Nvfp4PrimsConfig],
) -> Uint32:
    """Return 32-bit (Q128) or 16-bit (Q64) block membership bitmask for this lane."""
    if cutlass.const_expr(cfg.is_direct_q1):
        return Uint32(0xFFFFFFFF)

    if cutlass.const_expr(cfg.query_major_memberships):
        # Query-major layout: [routes, tiles, 8] uint32 bitmasks (G <= 8).
        word = Uint32(0)
        if q_token_idx < Int32(8):
            word = Uint32(
                g_memberships[
                    Int64(route_idx) * Int64(membership_stride)
                    + Int64(tile_idx * Int32(8) + q_token_idx)
                ]
            )
        if cutlass.const_expr(cfg.tile_q == 64):
            # Lanes 0..15 own blocks 0..15 (low 16 bits); lanes 16..31 own 16..31.
            return (word >> Uint32(col_base >> Int32(2))) & Uint32(0xFFFF)
        return word

    # Page-major layout (G=16 -> 2 planes, or G<=8 fallback -> 1 plane):
    # Each plane has plane_words = membership_stride // membership_planes int32 words;
    # each word packs 4 consecutive 4-token blocks' 8-bit masks.
    plane_words = membership_stride // Int32(cfg.membership_planes)
    plane = q_token_idx >> Int32(3)
    q_in_plane = q_token_idx & Int32(7)
    valid_words = (num_valid_pages + Int32(3)) >> Int32(2)
    row_base = Int64(route_idx) * Int64(membership_stride) + Int64(plane) * Int64(
        plane_words
    )
    first_word = tile_idx * Int32(8) + (col_base >> Int32(4))
    n_words = 8 if cfg.tile_q == 128 else 4
    keep = Uint32(0)
    if plane < Int32(cfg.membership_planes):
        for wi in cutlass.range_constexpr(n_words):
            w_idx = first_word + Int32(wi)
            raw = Uint32(0)
            if w_idx < valid_words:
                raw = Uint32(g_memberships[row_base + Int64(w_idx)])
            bits4 = (
                ((raw >> Uint32(q_in_plane)) & Uint32(0x01010101)) * Uint32(0x01020408)
            ) >> Uint32(24)
            keep = keep | (bits4 << Uint32(wi * 4))
    return keep


# ---------------------------------------------------------------------------
# Main Prims QToken-KvBlock-Sparse NVFP4 Attention Kernel
# ---------------------------------------------------------------------------


@cute.jit
def compute_cta_kv_tile_range(
    cur_seq_kv: Int32,
    init_split_idx: Int32,
    slot_or_req: Int32,
    split_or_vis: Int32,
    runtime_splits: Int32,
    *,
    cfg: cutlass.Constexpr[Nvfp4PrimsConfig],
):
    """Compute ``(total_kv_tiles, tile_begin, n_tiles, active_splits)`` for this CTA.

    Handles adaptive water-filling, balanced floor/ceil runtime split-KV for any
    ``runtime_splits >= 2``, persistent Tail-64 2-Split, and unsplit routes.
    """
    total_kv_tiles = (cur_seq_kv + Int32(127)) >> Int32(7)
    tile_begin = Int32(0)
    n_tiles = total_kv_tiles
    active_splits = Int32(1)
    if cutlass.const_expr(cfg.use_adaptive_wf):
        n_tiles = Int32(0)
        if slot_or_req > Int32(0):
            base_t = total_kv_tiles // slot_or_req
            rem_t = total_kv_tiles - base_t * slot_or_req
            tile_begin = init_split_idx * base_t + cute.math.min(init_split_idx, rem_t)
            n_tiles = base_t + cutlass.select_(
                init_split_idx < rem_t, Int32(1), Int32(0)
            )
            active_splits = slot_or_req
    elif cutlass.const_expr(cfg.use_split_kv):
        tile_begin = init_split_idx
        n_tiles = cutlass.select_(init_split_idx < total_kv_tiles, Int32(1), Int32(0))
        active_splits = cute.math.max(total_kv_tiles, Int32(1))
        if total_kv_tiles >= runtime_splits:
            base_t = total_kv_tiles // runtime_splits
            rem_t = total_kv_tiles - base_t * runtime_splits
            first_big = runtime_splits - rem_t
            extra_before = cute.math.max(init_split_idx - first_big, Int32(0))
            tile_begin = init_split_idx * base_t + extra_before
            n_tiles = base_t + cutlass.select_(
                init_split_idx >= first_big, Int32(1), Int32(0)
            )
            active_splits = runtime_splits
    elif cutlass.const_expr(cfg.use_tail_split):
        if slot_or_req >= Int32(0):
            if total_kv_tiles >= Int32(2):
                half_t = (total_kv_tiles + Int32(1)) >> Int32(1)
                if split_or_vis == Int32(0):
                    n_tiles = half_t
                else:
                    tile_begin = half_t
                    n_tiles = total_kv_tiles - half_t
            else:
                n_tiles = cutlass.select_(
                    split_or_vis == Int32(0), total_kv_tiles, Int32(0)
                )
    return total_kv_tiles, tile_begin, n_tiles, active_splits
