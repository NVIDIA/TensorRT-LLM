# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# The numbering of the tiles (the first picks ranked by a ballot per warp and the warp counts) is
# adapted from vLLM (Apache-2.0), with TensorRT-LLM changes: ExpertsKernel.route in
# https://github.com/vllm-project/vllm/blob/dc2137cd398462c0b1bc5367aeb8d0c56c7ef007/vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/moe/experts.py
"""Kimi K3.1 routed experts: the routing tables of the W4A8 expert GEMMs (``k31_w4a8_moe_gemm``) for a
decode step of up to 8 rows, from the top-16 expert ids, in one small launch.

One CTA, one thread per pick (row ``t``, slot ``k``; 128 threads = 4 warps). A pick of one of this
rank's local experts ``[local_offset, local_offset + local_num)`` gets a permuted row: the experts
become tiles of 8 rows in the order of their first pick, and an expert's rows follow the row order (a
row picks an expert at most once). Outputs (int32): ``e2p [rows * 16]`` (pick -> permuted row, -1 for
another rank's expert), ``p2t`` (permuted row -> row; only the rows below a tile's limit are written),
``tile_expert`` / ``tile_limit`` (tile -> local expert / exclusive permuted-row end) and ``num_tiles
[1]``; tiles past ``num_tiles`` are not written. The tile order differs from the TRTLLM-Gen runner's
(ascending experts), which only changes where a pick's row lives.

Every thread does a constant amount of work: the picks OR their row's bit into a per-expert mask in
shared memory (which rows picked the expert: the rows before a pick give its place in the tile, the
lowest row is the first pick), a ballot per warp and the four warp counts give a first pick its tile,
and a per-expert table hands that tile to the expert's other picks.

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

#: Experts per row, rows per tile, the most rows of a call and the most local experts.
TOP_K = 16
TILE = 8
MAX_ROWS = 8
MAX_LOCAL = 512
_PICKS = MAX_ROWS * TOP_K
_WARPS = _PICKS // 32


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
    """The routing tables of one rank for ``rows <= 8`` rows (see the module docstring)."""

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
            block=(_PICKS, 1, 1),
            smem=4 * (2 * MAX_LOCAL + _WARPS) + 64,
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
        # Shared memory: per local expert the rows that picked it [0, MAX_LOCAL) and its tile
        # [MAX_LOCAL, 2 MAX_LOCAL); then the first picks of each warp.
        table = cutlass.utils.SmemAllocator().allocate_tensor(
            Int32, cute.make_layout(2 * MAX_LOCAL + _WARPS), 16
        )
        for q in cutlass.range_constexpr(MAX_LOCAL // _PICKS):
            table[(MAX_LOCAL // _PICKS) * i + q] = Int32(0)
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        picks = rows * TOP_K
        expert = Int32(-1)
        if i < picks:
            expert = Int32(ids[i]) - local_offset
            if (expert < 0) | (expert >= local_num):
                expert = Int32(-1)
        if expert >= 0:
            _or_shared(Int32((table.iterator + expert).toint()), Int32(1) << row_of)
        cute.arch.sync_threads()
        mask = Int32(0)
        if expert >= 0:
            mask = table[expert]
        # The rows before this one that picked the expert, and all of them.
        before = _popc(mask & ((Int32(1) << row_of) - 1))
        count = _popc(mask)
        flag = Int32(0)
        if (expert >= 0) & (before == 0):
            flag = Int32(1)
        firsts = _ballot(flag)
        tile = _popc(firsts & ((Int32(1) << lane) - 1))
        if lane == 0:
            table[2 * MAX_LOCAL + warp] = _popc(firsts)
        cute.arch.sync_threads()
        total = Int32(0)
        for w in cutlass.range_constexpr(_WARPS):
            in_warp = table[2 * MAX_LOCAL + w]
            total += in_warp
            if w < warp:
                tile += in_warp
        if flag == 1:
            table[MAX_LOCAL + expert] = tile
        cute.arch.sync_threads()
        if i < picks:
            if expert >= 0:
                tile = table[MAX_LOCAL + expert]
                row = tile * TILE + before
                e2p[i] = row
                p2t[row] = row_of
            else:
                e2p[i] = Int32(-1)
        if flag == 1:
            tile_expert[tile] = expert
            tile_limit[tile] = tile * TILE + count
        if i == 0:
            num_tiles[0] = total


def _i32_arg(t: torch.Tensor):
    return from_dlpack(t.detach(), assumed_align=4).mark_layout_dynamic()


@functools.cache
def _compiled():
    dev = torch.device("cuda")
    i32 = torch.zeros(64, dtype=torch.int32, device=dev)
    return cute.compile(
        RouteTablesKernel(),
        *(_i32_arg(i32) for _ in range(5)),
        _i32_arg(i32[:1]),
        Int32(1),
        Int32(0),
        Int32(1),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


def route_tables(topk_ids: torch.Tensor, local_offset: int, local_num: int):
    """``(e2p, p2t, tile_expert, tile_limit, num_tiles)`` of ``topk_ids`` int32 ``[rows <= 8, 16]`` for the
    local experts ``[local_offset, local_offset + local_num)``, launched on the current stream. The tables
    hold ``rows * 16`` tiles of 8 rows (the bound of ``k31_w4a8_moe_gemm.run_w4a8_moe``'s ``max_tiles``)."""
    rows = topk_ids.shape[0]
    if not 1 <= rows <= MAX_ROWS or topk_ids.shape[1] != TOP_K or topk_ids.dtype != torch.int32:
        raise ValueError(f"route_tables: ids {tuple(topk_ids.shape)} {topk_ids.dtype}")
    if not 1 <= local_num <= MAX_LOCAL:
        raise ValueError(f"route_tables: {local_num} local experts, at most {MAX_LOCAL}")
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    tiles = rows * TOP_K
    i32 = dict(dtype=torch.int32, device=topk_ids.device)
    e2p = torch.empty(tiles, **i32)
    p2t = torch.empty(tiles * TILE, **i32)
    tile_expert = torch.empty(tiles, **i32)
    tile_limit = torch.empty(tiles, **i32)
    num_tiles = torch.empty(1, **i32)
    _compiled()(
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


__all__ = ["MAX_LOCAL", "MAX_ROWS", "TILE", "TOP_K", "RouteTablesKernel", "route_tables"]
