# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stable tile-8 maps for 88-local-expert Step-5 decode."""

import functools

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64

from tensorrt_llm._torch.kernels.blackwell.moe_decode_front import (
    _below,
    _bit,
    _popc,
    _red_or_shared,
    _st_b32,
    _st_v4,
)
from tensorrt_llm._torch.kernels.blackwell.ptx_helpers import _ld_s32
from tensorrt_llm._torch.kernels.blackwell.utils import (
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)


class Step5Tile8Routing:
    """Build the runner's local permutation in token order from eight distinct IDs per row."""

    def __init__(self, words: int, pdl: bool):
        self.words = words
        self.pdl = pdl

    @cute.jit
    def __call__(
        self,
        ids: Int64,
        rows: Int32,
        first: Int32,
        tables: Int64,
        stride: Int32,
        stream: cuda_drv.CUstream,
    ):
        self.kernel(ids, rows, first, tables, stride).launch(
            grid=[1, 1, 1], block=[256 * self.words, 1, 1], stream=stream, use_pdl=self.pdl
        )

    @cute.kernel
    def kernel(self, ids: Int64, rows: Int32, first: Int32, tables: Int64, stride: Int32):
        t, _, _ = cute.arch.thread_idx()
        tok = t >> 3
        lane = t & 31
        nwords = self.words
        smem = cutlass.utils.SmemAllocator()
        masks = smem.allocate_tensor(Int32, cute.make_layout(96 * nwords), byte_alignment=16)
        base = smem.allocate_tensor(Int32, cute.make_layout(96), byte_alignment=16)
        if t < 96 * nwords:
            masks[t] = Int32(0)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.pdl):
            griddepcontrol_wait()
            griddepcontrol_launch_dependents()
        # Initialize all inverse-map padding, including GEMM1's speculative load slot.
        # A word covers 32 tokens. The largest stride per word fits four int32s per thread.
        if 4 * t < stride:
            pad = Int32(-1)
            _st_v4(tables + Int64(stride + 4 * t) * 4, pad, pad, pad, pad)
        # One bit per token, indexed by local expert. The router emits distinct IDs per row.
        e = Int32(-1)
        if tok < rows:
            e = _ld_s32(ids + Int64(t) * 4) - first
            if (e >= 0) & (e < 88):
                index = (tok >> 5) * 96 + e
                _red_or_shared(masks.iterator.toint() + 4 * index, _bit(tok & 31))
        cute.arch.sync_threads()
        if t < 32:
            # Three neighboring experts per lane cover the padded 88-expert window.
            tiles = cute.make_rmem_tensor(cute.make_layout(3), Int32)
            total = Int32(0)
            for j in cutlass.range_constexpr(3):
                n = Int32(0)
                for w in cutlass.range_constexpr(nwords):
                    n = n + _popc(masks[w * 96 + 3 * lane + j])
                tiles[j] = (n + 7) >> 3
                total = total + tiles[j]
            inclusive = total
            for delta in (1, 2, 4, 8, 16):
                up = cute.arch.shuffle_sync_up(inclusive, delta)
                if lane >= delta:
                    inclusive = inclusive + up
            offset = inclusive - total
            for j in cutlass.range_constexpr(3):
                base[3 * lane + j] = offset << 3
                offset = offset + tiles[j]
            if lane == 31:
                _st_b32(tables + Int64(stride * 4) * 4, inclusive)
                _st_b32(tables + Int64(stride * 4 + 1) * 4, inclusive << 3)
        cute.arch.sync_threads()
        if tok < rows:
            perm = Int32(-1)
            if (e >= 0) & (e < 88):
                # Prefix of earlier tokens within the same expert, independent of CTA scheduling.
                rank = Int32(0)
                count = Int32(0)
                for w in cutlass.range_constexpr(nwords):
                    word = masks[w * 96 + e]
                    count = count + _popc(word)
                    if tok >= 32 * (w + 1):
                        rank = rank + _popc(word)
                    elif tok >= 32 * w:
                        rank = rank + _popc(word & _below(tok & 31))
                perm = base[e] + rank
                _st_b32(tables + Int64(stride + perm) * 4, tok)
                if (rank & 7) == 0:
                    tile = perm >> 3
                    limit = perm + cutlass.min(Int32(8), count - rank)
                    _st_b32(tables + Int64(2 * stride + tile) * 4, e)
                    _st_b32(tables + Int64(3 * stride + tile) * 4, limit)
            _st_b32(tables + Int64(t) * 4, perm)


Step5Tile8Routing.kernel.set_name_prefix(
    Step5Tile8Routing.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def _compile_tile8_tables(device: torch.device, words: int, pdl: bool):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up Step5Tile8Routing before CUDA graph capture")
    stream = cuda_drv.CUstream(torch.cuda.current_stream(device).cuda_stream)
    return cute.compile(
        Step5Tile8Routing(words, pdl), Int64(0), Int32(0), Int32(0), Int64(0), Int32(0), stream
    )


def warmup_tile8_tables(device: torch.device, use_pdl: bool) -> None:
    """Compile the three token mask widths before CUDA graph capture."""
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    for words in (1, 2, 4):
        _compile_tile8_tables(device, words, use_pdl)


def step5_tile8_tables(ids: torch.Tensor, offset: int, use_pdl: bool) -> list[torch.Tensor]:
    """Build the six pre-routed TRT-Gen inputs for up to 128 top-8 rows."""
    rows = ids.shape[0]
    words = 1 if rows <= 32 else 2 if rows <= 64 else 4
    # Each touched expert needs one tile. Each further tile costs at least eight more routes.
    touched = min(88, rows * 8)
    tiles = touched + (rows * 8 - touched) // 8
    # Keep rows aligned and cover GEMM1's speculative read past the last inverse-map slot.
    stride = tiles * 8 + 8
    tables = ids.new_empty((5, stride))
    stream = cuda_drv.CUstream(torch.cuda.current_stream(ids.device).cuda_stream)
    launch = _compile_tile8_tables(ids.device, words, use_pdl)
    launch(
        Int64(ids.data_ptr()),
        Int32(rows),
        Int32(offset),
        Int64(tables.data_ptr()),
        Int32(stride),
        stream,
    )
    return [tables[0], tables[1], tables[2], tables[3], tables[4, :1], tables[4, 1:2]]
