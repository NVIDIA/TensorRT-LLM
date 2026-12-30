# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# The numbering of the tiles (the first picks ranked by a ballot per warp and the warp counts) and,
# in the variants for more than 8 rows, an expert's tiles of 8 rows from its row masks are adapted
# from vLLM (Apache-2.0), with TensorRT-LLM changes: ExpertsKernel.route and ExpertsKernel.group in
# https://github.com/vllm-project/vllm/blob/dc2137cd398462c0b1bc5367aeb8d0c56c7ef007/vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/moe/experts.py
"""Kimi K3.1 routed experts: the routing tables of the W4A8 expert GEMMs (``k31_w4a8_moe_gemm``) for a
decode step of up to 8 rows (up to 64 with the wider variants), from the top-16 expert ids, in one small
launch.

One CTA, one thread per pick (row ``t``, slot ``k``; 128 threads = 4 warps for up to 8 rows). A pick of
one of this rank's local experts ``[local_offset, local_offset + local_num)`` gets a permuted row: the
experts become tiles of 8 rows in the order of their first pick, and an expert's rows follow the row
order (a row picks an expert at most once). The variants for more rows (at most 16, 32 or 64: 2, 4 or 8
times the threads, two mask words per expert above 32 rows) keep tiles of 8 rows: an expert that more
than 8 rows picked has a tile per 8 of them (its 1st, 9th, 17th .. pick opens one; the tiles are numbered
in the order of the picks that open them, so an expert's tiles need not be neighbours). Outputs (int32):
``e2p [rows * 16]`` (pick -> permuted row, -1 for another rank's expert), ``p2t`` (permuted row -> row;
only the rows below a tile's limit are written), ``tile_expert`` / ``tile_limit`` (tile -> local expert /
exclusive permuted-row end) and ``num_tiles [1]``; tiles past ``num_tiles`` are not written. The tile
order differs from the TRTLLM-Gen runner's (ascending experts), which only changes where a pick's row
lives.

Every thread does a constant amount of work: the picks OR their row's bit into a per-expert mask in
shared memory (which rows picked the expert: the rows before a pick give its tile of the expert and
its place in that tile), a ballot per warp and the warp counts give a pick that opens a tile its
number, and a per-expert table hands that number to the tile's other picks.

Programmatic dependent launch: the grid clears its masks, waits for the previous grid (the MoE front,
which writes the ids) and releases its dependents right after that wait; they must wait for this grid
before they read the tables (FC1 does). No state between launches: a CUDA graph replays it as is.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

#: Experts per row, rows per tile and the most rows of the smallest variant, and the most local experts of the
#: tables: MAX_LOCAL, or WIDE_MAX_LOCAL for a rank that holds more (every expert under MoE TP only).
TOP_K = 16
TILE = 8
MAX_ROWS = 8
MAX_LOCAL = 512
WIDE_MAX_LOCAL = 1024
#: The most rows of each variant; the widest fills a 1024-thread CTA.
VARIANT_ROWS = (MAX_ROWS, 16, 32, 64)


def _asm(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _iv(value, loc, ip):
    return Int32(value).ir_value(loc=loc, ip=ip)


@dsl_user_op
def _popc(value, *, loc=None, ip=None):
    return Int32(_asm(T.i32(), [_iv(value, loc, ip)], "popc.b32 $0, $1;", "=r,r", loc=loc, ip=ip))


@dsl_user_op
def _ballot(flag, *, loc=None, ip=None):
    """The warp's lanes with a non-zero ``flag`` (bit ``l`` = lane ``l``)."""
    text = "{\n.reg .pred p;\nsetp.ne.b32 p, $1, 0;\nvote.sync.ballot.b32 $0, p, 0xffffffff;\n}"
    return Int32(_asm(T.i32(), [_iv(flag, loc, ip)], text, "=r,r", loc=loc, ip=ip))


@dsl_user_op
def _or_shared(addr, value, *, loc=None, ip=None):
    """Atomic OR into a shared-memory word."""
    _asm(
        None,
        [_iv(addr, loc, ip), _iv(value, loc, ip)],
        "red.shared.or.b32 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


class RouteTablesKernel:
    """The routing tables of one rank for ``rows <= max_rows`` rows and up to ``max_local`` local experts (see the
    module docstring)."""

    def __init__(self, max_rows: int = MAX_ROWS, max_local: int = MAX_LOCAL):
        if max_rows not in VARIANT_ROWS:
            raise ValueError(f"route tables: {max_rows} rows, variants {VARIANT_ROWS}")
        if max_local not in (MAX_LOCAL, WIDE_MAX_LOCAL):
            raise ValueError(f"route tables: {max_local} local experts")
        self.max_local = max_local
        self.picks = max_rows * TOP_K
        self.warps = self.picks // 32
        #: 32-bit row-mask words per local expert, and the tiles one expert can have.
        self.words = (max_rows + 31) // 32
        self.expert_tiles = max_rows // TILE
        assert (self.words * max_local) % self.picks == 0

    @cute.jit
    def __call__(
        self,
        ids: cute.Tensor,
        e2p: cute.Tensor,
        p2t: cute.Tensor,
        tile_expert: cute.Tensor,
        tile_limit: cute.Tensor,
        num_tiles: cute.Tensor,
        rows: Int32,
        local_offset: Int32,
        local_num: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            ids, e2p, p2t, tile_expert, tile_limit, num_tiles, rows, local_offset, local_num
        ).launch(
            grid=(1, 1, 1),
            block=(self.picks, 1, 1),
            smem=4 * ((self.words + self.expert_tiles) * self.max_local + self.warps) + 64,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        ids: cute.Tensor,
        e2p: cute.Tensor,
        p2t: cute.Tensor,
        tile_expert: cute.Tensor,
        tile_limit: cute.Tensor,
        num_tiles: cute.Tensor,
        rows: Int32,
        local_offset: Int32,
        local_num: Int32,
    ):
        i, _, _ = cute.arch.thread_idx()
        lane = i % 32
        warp = i // 32
        row_of = i // TOP_K
        # Shared memory: per local expert the rows that picked it (``words`` mask words each, [0, words
        # max_local)) and its tiles (``groups`` each, from words max_local); then per warp its picks that
        # open a tile.
        words, warps, groups = self.words, self.warps, self.expert_tiles
        tiles_at, firsts_at = words * self.max_local, (words + groups) * self.max_local
        table = cutlass.utils.SmemAllocator().allocate_tensor(
            Int32, cute.make_layout(firsts_at + warps), 16
        )
        for q in cutlass.range_constexpr(tiles_at // self.picks):
            table[(tiles_at // self.picks) * i + q] = Int32(0)
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        picks = rows * TOP_K
        expert = Int32(-1)
        if i < picks:
            expert = Int32(ids[i]) - local_offset
            if (expert < 0) | (expert >= local_num):
                expert = Int32(-1)
        word_of = row_of // 32
        bit_of = row_of % 32
        if expert >= 0:
            _or_shared(
                Int32((table.iterator + expert * words + word_of).toint()), Int32(1) << bit_of
            )
        cute.arch.sync_threads()
        # The rows before this one that picked the expert, and all of them.
        before = Int32(0)
        count = Int32(0)
        for w in cutlass.range_constexpr(words):
            mask = Int32(0)
            if expert >= 0:
                mask = table[expert * words + w]
            count += _popc(mask)
            if cutlass.const_expr(words == 1):
                before += _popc(mask & ((Int32(1) << bit_of) - 1))
            else:
                if w < word_of:
                    before += _popc(mask)
                if w == word_of:
                    before += _popc(mask & ((Int32(1) << bit_of) - 1))
        # The expert's tile of this pick and the pick's place in it: a pick in place 0 opens the tile.
        if cutlass.const_expr(groups == 1):
            group, place = 0, before
        else:
            group, place = before // TILE, before % TILE
        flag = Int32(0)
        if (expert >= 0) & (place == 0):
            flag = Int32(1)
        firsts = _ballot(flag)
        tile = _popc(firsts & ((Int32(1) << lane) - 1))
        if lane == 0:
            table[firsts_at + warp] = _popc(firsts)
        cute.arch.sync_threads()
        total = Int32(0)
        for w in cutlass.range_constexpr(warps):
            in_warp = table[firsts_at + w]
            total += in_warp
            if w < warp:
                tile += in_warp
        if flag == 1:
            table[tiles_at + expert * groups + group] = tile
        cute.arch.sync_threads()
        if i < picks:
            if expert >= 0:
                tile = table[tiles_at + expert * groups + group]
                row = tile * TILE + place
                e2p[i] = row
                p2t[row] = row_of
            else:
                e2p[i] = Int32(-1)
        if flag == 1:
            tile_expert[tile] = expert
            if cutlass.const_expr(groups == 1):
                tile_limit[tile] = tile * TILE + count
            else:
                tile_limit[tile] = tile * TILE + cutlass.min(count - before, Int32(TILE))
        if i == 0:
            num_tiles[0] = total


RouteTablesKernel.kernel.set_name_prefix(
    RouteTablesKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def _i32_arg(t: torch.Tensor):
    return from_dlpack(t.detach(), assumed_align=4).mark_layout_dynamic()


@functools.cache
def _compiled(max_rows: int = MAX_ROWS, max_local: int = MAX_LOCAL):
    dev = torch.device("cuda")
    i32 = torch.zeros(64, dtype=torch.int32, device=dev)
    return cute.compile(
        RouteTablesKernel(max_rows, max_local),
        *(_i32_arg(i32) for _ in range(5)),
        _i32_arg(i32[:1]),
        Int32(1),
        Int32(0),
        Int32(1),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


def variant_rows(rows: int, max_rows: int = MAX_ROWS) -> int:
    """The kernel variant (its most rows) of a ``rows``-row call where calls take up to ``max_rows`` rows: the
    smallest that holds the rows."""
    if not 1 <= rows <= max_rows <= VARIANT_ROWS[-1]:
        raise ValueError(f"route_tables: {rows} rows, at most {min(max_rows, VARIANT_ROWS[-1])}")
    return next(v for v in VARIANT_ROWS if rows <= v)


def max_tiles(rows: int, local_num: int) -> int:
    """Tiles the tables of a ``rows``-row call hold: every pick's expert may be another one; above 8 rows
    there are at most ``local_num`` experts, and the picks beyond one per expert fill a tile per 8."""
    picks = rows * TOP_K
    if rows <= MAX_ROWS or picks <= local_num:
        return picks
    return local_num + -(-(picks - local_num) // TILE)


def buffer_tiles(max_rows: int, local_num: int) -> int:
    """Tiles the tables of any call of up to ``max_rows`` rows hold at most (what the callers' buffers are sized
    for): the tables of an 8-row call hold a tile per pick, which is more than a longer call's where there are
    fewer than 128 local experts."""
    return max(max_tiles(rows, local_num) for rows in (min(max_rows, MAX_ROWS), max_rows))


def route_tables(
    topk_ids: torch.Tensor, local_offset: int, local_num: int, max_rows: int = MAX_ROWS
):
    """``(e2p, p2t, tile_expert, tile_limit, num_tiles)`` of ``topk_ids`` int32 ``[rows <= max_rows, 16]`` for
    the local experts ``[local_offset, local_offset + local_num)``, launched on the current stream. The tables
    hold :func:`max_tiles` tiles of 8 rows (``rows * 16`` for up to 8 rows: the bound of
    ``k31_w4a8_moe_gemm.run_w4a8_moe``'s ``max_tiles``)."""
    rows = topk_ids.shape[0]
    if not 1 <= rows <= max_rows or topk_ids.shape[1] != TOP_K or topk_ids.dtype != torch.int32:
        raise ValueError(f"route_tables: ids {tuple(topk_ids.shape)} {topk_ids.dtype}")
    if not 1 <= local_num <= WIDE_MAX_LOCAL:
        raise ValueError(f"route_tables: {local_num} local experts, at most {WIDE_MAX_LOCAL}")
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    variant = variant_rows(rows, max_rows)
    tiles = max_tiles(rows, local_num)
    i32 = dict(dtype=torch.int32, device=topk_ids.device)
    e2p = torch.empty(rows * TOP_K, **i32)
    p2t = torch.empty(tiles * TILE, **i32)
    tile_expert = torch.empty(tiles, **i32)
    tile_limit = torch.empty(tiles, **i32)
    num_tiles = torch.empty(1, **i32)
    _compiled(variant, MAX_LOCAL if local_num <= MAX_LOCAL else WIDE_MAX_LOCAL)(
        _i32_arg(topk_ids.view(-1)),
        _i32_arg(e2p),
        _i32_arg(p2t),
        _i32_arg(tile_expert),
        _i32_arg(tile_limit),
        _i32_arg(num_tiles),
        Int32(rows),
        Int32(int(local_offset)),
        Int32(int(local_num)),
        cuda.CUstream(torch.cuda.current_stream(topk_ids.device).cuda_stream),
    )
    return e2p, p2t, tile_expert, tile_limit, num_tiles


__all__ = [
    "MAX_LOCAL",
    "MAX_ROWS",
    "TILE",
    "TOP_K",
    "VARIANT_ROWS",
    "WIDE_MAX_LOCAL",
    "RouteTablesKernel",
    "buffer_tiles",
    "max_tiles",
    "route_tables",
    "variant_rows",
]
