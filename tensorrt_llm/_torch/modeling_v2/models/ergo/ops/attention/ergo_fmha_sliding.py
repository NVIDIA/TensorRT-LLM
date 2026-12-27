# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sliding-window verification attention of many requests per rank on the native trtllm-gen decode FMHA.

One Triton launch writes the BF16 K/V rows to their window pages and the queries to a dense buffer. The
FMHA then reads the TRT-LLM page table and KV lengths directly.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.paged_verify_launch import HEAD_DIM, PAGE, QUERY_ROWS
from ..residual.ergo_gated_residual import _start_row
from .ergo_qk_norm import _HEAD_WARPS, _norm_head
from .ergo_sliding_attention import ergo_sliding_attention, window_pools

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

# Native generation scratch (a 32 MiB block plus metadata); the counters reset after each launch.
WORKSPACE_BYTES = 40 << 20
COUNTER_BYTES = 1 << 20
# Any length past the window selects the sliding-window kernels; the window bounds the work.
MAX_KV_LEN = 1 << 20


@triton.jit
def _append_kernel(
    qkv,
    query,
    pool,
    table,
    lengths,
    qkv_stride,
    table_stride,
    kv_stride,
    QUERY: tl.constexpr,
    KV_HEADS: tl.constexpr,
    Q_WIDTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Program (row, head): copy a K or V head to its page (padding rows write nothing), a q head to `query`."""
    _start_row(USE_PDL)
    row = tl.program_id(0)
    which = tl.program_id(1)
    offs = tl.arange(0, HEAD_DIM)
    if which >= 2 * KV_HEADS:
        col = (which - 2 * KV_HEADS) * HEAD_DIM + offs
        value = tl.load(qkv + row.to(tl.int64) * qkv_stride + col)
        tl.store(query + row.to(tl.int64) * Q_WIDTH + col, value)
    else:
        request = row // QUERY
        pos = tl.load(lengths + request) - QUERY + row % QUERY
        if pos >= 0:
            page = tl.load(
                table + request * table_stride + (which // KV_HEADS) * kv_stride + pos // PAGE
            )
            src = qkv + row.to(tl.int64) * qkv_stride + Q_WIDTH + which * HEAD_DIM + offs
            slot = (page.to(tl.int64) * KV_HEADS + which % KV_HEADS) * PAGE + pos % PAGE
            tl.store(pool + slot * HEAD_DIM + offs, tl.load(src))


@triton.jit
def _append_rows(
    value,
    pool,
    table,
    lengths,
    row,
    kv,
    head,
    offs,
    table_stride,
    kv_stride,
    rows,
    QUERY: tl.constexpr,
    KV_HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE: tl.constexpr,
):
    """Store a [TILE, HEAD_DIM] tile of rows' K or V head to their pages; padding rows store nothing."""
    rows_tile = row * TILE + tl.arange(0, TILE)[:, None]
    request = rows_tile // QUERY
    live = rows_tile < rows
    pos = tl.load(lengths + request, mask=live, other=0) - QUERY + rows_tile % QUERY
    live = live & (pos >= 0)
    page = tl.load(
        table + request * table_stride + kv * kv_stride + pos // PAGE, mask=live, other=0
    )
    slot = (page.to(tl.int64) * KV_HEADS + head) * PAGE + pos % PAGE
    tl.store(pool + slot * HEAD_DIM + offs, value.to(tl.bfloat16), mask=live)


@triton.jit
def _norm_append_kernel(
    qkv,
    query,
    weight,
    eps,
    qkv_stride,
    rows,
    positions,
    pos_stride,
    base,
    pool,
    table,
    lengths,
    table_stride,
    kv_stride,
    QUERY: tl.constexpr,
    HEADS_Q: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Program (four rows, head): `ergo_qk_norm`'s grouped q/k norm and RoPE, with its program and bits.
    Q heads go to `query`, and K heads and raw V heads go to their pages. `qkv` does not change."""
    _start_row(USE_PDL)
    pid = tl.program_id(0)
    programs = HEADS_Q + 2 * KV_HEADS
    row = pid // programs
    head = pid % programs
    offs = tl.arange(0, HEAD_DIM)[None, :]
    if head < HEADS_Q + KV_HEADS:
        normed = _norm_head(
            qkv,
            weight,
            eps,
            qkv_stride,
            rows,
            positions,
            pos_stride,
            base,
            row,
            head,
            tl.arange(0, HEAD_DIM),
            4,
            HEADS_Q,
            HEAD_DIM,
            False,
        )
        if head < HEADS_Q:
            rows_tile = row * 4 + tl.arange(0, 4)[:, None]
            dst = query + rows_tile.to(tl.int64) * (HEADS_Q * HEAD_DIM) + head * HEAD_DIM + offs
            tl.store(dst, normed.to(tl.bfloat16), mask=rows_tile < rows)
        else:
            _append_rows(
                normed,
                pool,
                table,
                lengths,
                row,
                0,
                head - HEADS_Q,
                offs,
                table_stride,
                kv_stride,
                rows,
                QUERY,
                KV_HEADS,
                PAGE,
                HEAD_DIM,
                4,
            )
    else:
        v_head = head - HEADS_Q - KV_HEADS
        rows_tile = row * 4 + tl.arange(0, 4)[:, None]
        src = (
            qkv
            + rows_tile.to(tl.int64) * qkv_stride
            + (HEADS_Q + KV_HEADS + v_head) * HEAD_DIM
            + offs
        )
        value = tl.load(src, mask=rows_tile < rows, other=0)
        _append_rows(
            value,
            pool,
            table,
            lengths,
            row,
            1,
            v_head,
            offs,
            table_stride,
            kv_stride,
            rows,
            QUERY,
            KV_HEADS,
            PAGE,
            HEAD_DIM,
            4,
        )


class FmhaSlidingAttention:
    """Scratch buffers and window pool views of the native FMHA path; `bind` matches `SlidingAttention.bind`."""

    def __init__(
        self, device: torch.device, enable_pdl: bool, *, kv_heads: int = 8, heads: int = 64
    ) -> None:
        from ...kernels.sliding_attention import WINDOW

        self.enable_pdl = enable_pdl
        self.kv_heads = kv_heads
        self.heads = heads
        self.window = WINDOW
        self.scale = 1.0 / math.sqrt(HEAD_DIM)
        with torch.cuda.device(device):
            self.workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
            self.counter = torch.zeros(COUNTER_BYTES, dtype=torch.uint8, device=device)
        self._bindings: WeakKeyDictionary = WeakKeyDictionary()

    def bind(
        self, manager: KVCacheManagerV2, tables: torch.Tensor, lengths: torch.Tensor
    ) -> Callable:
        """Keep only pool views across steps. Each graph has its own table and lengths."""
        if manager not in self._bindings:
            self._bindings[manager] = window_pools(manager, tables, self.kv_heads, self.window)
        pools = self._bindings[manager]

        def attend(
            *,
            q: torch.Tensor,
            output: torch.Tensor,
            local_layer_idx: int,
            qk_norm: tuple[torch.Tensor, float] | None = None,
            rope: tuple[torch.Tensor, float] | None = None,
            **_,
        ) -> torch.Tensor:
            pool, index = pools[local_layer_idx]
            result, _ = ergo_fmha_sliding(
                self,
                q,
                pool,
                tables[index, : lengths.numel()],
                lengths,
                output,
                qk_norm=qk_norm,
                rope=rope,
            )
            return result

        return attend


class ErgoFmhaSliding(OpWrapper):
    """Append the rows' K/V to the window pages, then attend with the native trtllm-gen decode FMHA."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        # A real request holds at least its nine verify keys; padding requests have no KV and no outputs.
        Cell(
            why="a padding request writes nothing beside a block of only new keys",
            spec=dict(length=9, batch=10),
        ),
        Cell(why="ten requests with a cross-page append", spec=dict(length=548, batch=10)),
        Cell(why="twelve requests, only the final window live", spec=dict(length=327680, batch=12)),
        Cell(why="sixteen requests at a page boundary", spec=dict(length=545, batch=16)),
        Cell(
            why="raw rows: q/k norm and RoPE in the append launch",
            spec=dict(length=548, batch=12, fused=True),
        ),
        Cell(
            why="raw rows of ten requests end in a partial four-row tile",
            spec=dict(length=548, batch=10, fused=True),
        ),
        Cell(
            why="sixteen requests, only the final window live",
            spec=dict(length=327680, batch=16),
        ),
        Cell(
            why="raw rows replayed from a CUDA graph captured before the rows and lengths",
            spec=dict(length=700, batch=13, fused=True, graph=True),
        ),
    )

    def __call__(
        self,
        plan: FmhaSlidingAttention,
        qkv: torch.Tensor,
        pool: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
        *,
        qk_norm: tuple[torch.Tensor, float] | None = None,
        rope: tuple[torch.Tensor, float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`qk_norm` (FP32 `[2, head_dim]` q/k weights, eps) and `rope` (row positions, base) mark raw rows.
        The append launch then normalizes and rotates them as `ergo_qk_norm(..., group_rows=True)` does."""
        from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen_prepared_decode import (
            trtllm_gen_gqa_decode,
        )

        rows, q_width = qkv.shape[0], plan.heads * HEAD_DIM
        # The native FMHA reads dense queries.
        query = torch.empty(rows, q_width, dtype=qkv.dtype, device=qkv.device)
        if qk_norm is None:
            _append_kernel[(rows, 2 * plan.kv_heads + plan.heads)](
                qkv,
                query,
                pool,
                table,
                lengths,
                qkv.stride(0),
                table.stride(0),
                table.stride(1),
                QUERY=QUERY_ROWS,
                KV_HEADS=plan.kv_heads,
                Q_WIDTH=q_width,
                HEAD_DIM=HEAD_DIM,
                PAGE=PAGE,
                USE_PDL=plan.enable_pdl,
                launch_pdl=plan.enable_pdl,
                num_warps=1,
            )
        else:
            (weight, eps), (positions, base) = qk_norm, rope
            programs = triton.cdiv(rows, 4) * (plan.heads + 2 * plan.kv_heads)
            _norm_append_kernel[(programs,)](
                qkv,
                query,
                weight,
                eps,
                qkv.stride(0),
                rows,
                positions,
                positions.stride(0),
                base,
                pool,
                table,
                lengths,
                table.stride(0),
                table.stride(1),
                QUERY=QUERY_ROWS,
                HEADS_Q=plan.heads,
                KV_HEADS=plan.kv_heads,
                HEAD_DIM=HEAD_DIM,
                PAGE=PAGE,
                USE_PDL=plan.enable_pdl,
                launch_pdl=plan.enable_pdl,
                num_warps=_HEAD_WARPS,
            )
        trtllm_gen_gqa_decode(
            query.view(rows, plan.heads, HEAD_DIM),
            (pool, pool),
            plan.workspace,
            table,
            lengths,
            MAX_KV_LEN,
            bmm1_scale=plan.scale,
            window_left=plan.window - 1,
            out=out.view(rows, plan.heads, HEAD_DIM),
            q_len_per_req=QUERY_ROWS,
            multi_ctas_kv_counter_buffer=plan.counter,
            uses_shared_paged_kv_idx=False,
        )
        return out, pool

    def is_valid(
        self,
        plan: FmhaSlidingAttention,
        qkv: torch.Tensor,
        pool: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
        *,
        qk_norm: tuple[torch.Tensor, float] | None = None,
        rope: tuple[torch.Tensor, float] | None = None,
    ) -> None:
        assert (qk_norm is None) == (rope is None)
        if qk_norm is not None:
            (weight, _), (positions, _) = qk_norm, rope
            assert (
                weight.dtype == torch.float32
                and weight.shape == (2, HEAD_DIM)
                and weight.is_contiguous()
            )
            assert positions.shape == (qkv.shape[0],) and positions.dtype in (
                torch.int32,
                torch.int64,
            )
        assert qkv.is_cuda and all(t.device == qkv.device for t in (out, pool, table, lengths))
        assert qkv.dtype == out.dtype == pool.dtype == torch.bfloat16
        b = lengths.numel()
        assert 1 <= b <= 16 and plan.heads % plan.kv_heads == 0
        assert qkv.shape == (b * QUERY_ROWS, (plan.heads + 2 * plan.kv_heads) * HEAD_DIM)
        assert out.shape == (b * QUERY_ROWS, plan.heads * HEAD_DIM) and out.is_contiguous()
        assert qkv.stride(1) == 1 and qkv.data_ptr() % 16 == 0 and qkv.stride(0) % 8 == 0
        assert pool.ndim == 4 and pool.shape[1:] == (plan.kv_heads, PAGE, HEAD_DIM)
        assert pool.is_contiguous() and pool.data_ptr() % 128 == 0
        assert lengths.dtype == table.dtype == torch.int32 and lengths.is_contiguous()
        assert table.ndim == 3 and table.shape[:2] == (b, 2) and table.is_contiguous()
        for request, length in enumerate(lengths.tolist()):
            assert 0 <= length <= min(table.size(2) * PAGE, MAX_KV_LEN)
            start = max(0, length - plan.window - QUERY_ROWS + 1)
            live = table[request, :, start // PAGE : (length + PAGE - 1) // PAGE]
            assert ((live >= 0) & (live < pool.size(0))).all()
            assert live.unique().numel() == live.numel()

    def reference(
        self,
        plan: FmhaSlidingAttention,
        qkv: torch.Tensor,
        pool: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
        *,
        qk_norm: tuple[torch.Tensor, float] | None = None,
        rope: tuple[torch.Tensor, float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The native sliding path's reference."""
        return ergo_sliding_attention.reference(
            plan, qkv, pool, table, lengths, out, qk_norm=qk_norm, rope=rope
        )


ergo_fmha_sliding = ErgoFmhaSliding()
