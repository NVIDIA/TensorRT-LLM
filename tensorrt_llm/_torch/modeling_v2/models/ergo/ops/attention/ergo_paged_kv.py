# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Append into the target's unit-scale E4M3 pages and stage selected histories for context."""

from itertools import accumulate

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.paged_kv import append_kv, stage_kv


def _valid_pool(pool: torch.Tensor, table: torch.Tensor, *, head_view: bool = False) -> None:
    assert pool.is_cuda and pool.dtype == torch.float8_e4m3fn
    assert pool.ndim == 4 and pool.shape[2:] == (32, 128)
    if head_view:
        # Consecutive heads of a pool with eight heads per page.
        assert pool.stride() == (8 * 4096, 4096, 128, 1) and pool.size(1) <= 8
    else:
        assert pool.is_contiguous() and pool.size(1) in (1, 2, 8)
    assert table.device == pool.device and table.dtype == torch.int32
    assert table.ndim == 3 and table.size(1) == 2 and table.stride(2) == 1


class ErgoAppendKV(OpWrapper):
    """Append K and V from packed BF16 QKV; never round or write Q."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="retained prefix, clipped values and a ragged final context page",
            spec=dict(ctx=(33,)),
        ),
        Cell(
            why="context plus speculative generation and a padded request",
            spec=dict(ctx=(3, 5), kv_heads=2),
        ),
        Cell(why="append all local heads in attention DP", spec=dict(ctx=(7,), kv_heads=8)),
        Cell(why="uniform decode with no context operands", spec=dict(ctx=())),
        Cell(why="four query heads and a replicated KV head", spec=dict(ctx=(7,), group=4)),
    )

    def __call__(
        self,
        qkv: torch.Tensor,
        pool: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        cu_q: torch.Tensor,
        ctx_q: torch.Tensor,
        ctx_kv: torch.Tensor,
        *,
        context_rows: int,
        gen_q: int,
        max_q: int,
    ) -> torch.Tensor:
        append_kv(
            qkv,
            pool,
            table,
            lengths,
            gen_q=gen_q,
            nctx=ctx_q.numel(),
            context_rows=context_rows,
            tiles=triton.cdiv(max_q, 16),
            cu_q=cu_q,
            ctx_q=ctx_q,
            ctx_kv=ctx_kv,
        )
        return pool

    def is_valid(
        self,
        qkv: torch.Tensor,
        pool: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        cu_q: torch.Tensor,
        ctx_q: torch.Tensor,
        ctx_kv: torch.Tensor,
        *,
        context_rows: int,
        gen_q: int,
        max_q: int,
    ) -> None:
        _valid_pool(pool, table)
        assert qkv.dtype == torch.bfloat16 and qkv.device == pool.device
        assert qkv.ndim == 2 and qkv.stride(1) == 1
        assert (pool.size(1), qkv.size(1)) in ((1, 768), (1, 1280), (2, 2560), (8, 10240))
        assert all(
            t.device == pool.device and t.dtype == torch.int32 and t.ndim == 1 and t.is_contiguous()
            for t in (lengths, cu_q, ctx_q, ctx_kv)
        )
        n = ctx_q.numel()
        assert cu_q.numel() == n + 1 and ctx_kv.shape == ctx_q.shape
        assert (
            0 <= n <= lengths.numel() == table.size(0) and table.size(0) > 0 and table.size(2) > 0
        )
        assert (
            gen_q > 0
            and context_rows >= 0
            and qkv.size(0) == context_rows + (lengths.numel() - n) * gen_q
        )
        assert max_q > 0 and (n == lengths.numel() or max_q >= gen_q)
        q = ctx_q.tolist()
        assert cu_q.tolist() == list(accumulate(q, initial=0)) and sum(q) == context_rows
        assert all(
            0 < rows <= min(max_q, length) for rows, length in zip(q, ctx_kv.tolist(), strict=True)
        )
        visible = ctx_kv.tolist() + lengths[n:].tolist()
        for r, length in enumerate(visible):
            assert 0 <= length <= table.size(2) * 32
            if length > 0 and (r < n or length >= gen_q):
                live = table[r, :, : (length + 31) // 32]
                assert int(live.min()) >= 0 and int(live.max()) < pool.size(0)

    def reference(
        self,
        qkv: torch.Tensor,
        pool: torch.Tensor,
        table: torch.Tensor,
        lengths: torch.Tensor,
        cu_q: torch.Tensor,
        ctx_q: torch.Tensor,
        ctx_kv: torch.Tensor,
        *,
        context_rows: int,
        gen_q: int,
        max_q: int,
    ) -> torch.Tensor:
        expected = pool.clone()
        offsets, qlens, klens = cu_q.tolist(), ctx_q.tolist(), ctx_kv.tolist()
        for r, length in enumerate(lengths.tolist()):
            if r < len(qlens):
                begin, q, length = offsets[r], qlens[r], klens[r]
            else:
                begin, q = context_rows + (r - len(qlens)) * gen_q, gen_q
            if length < q:
                continue
            for j in range(q):
                page, slot = divmod(length - q + j, 32)
                values = (
                    qkv[begin + j, -256 * pool.size(1) :]
                    .reshape(2, pool.size(1), 128)
                    .float()
                    .clamp(-448, 448)
                    .to(pool.dtype)
                )
                for side in (0, 1):
                    expected[int(table[r, side, page]), :, slot] = values[side]
            if r < len(qlens) and q and length % 32:
                expected[int(table[r, 1, (length - 1) // 32]), :, length % 32 :].zero_()
        return expected


class ErgoStageKV(OpWrapper):
    """Stage K and V as BF16 pages, token-major BF16 histories or contiguous FP8 page runs for peer heads."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="all eight KV heads and independent page tables",
            spec=dict(pages=(4, 5), kv_heads=8),
        ),
        Cell(
            why="packed FP8 page runs for separate peer heads",
            spec=dict(pages=(3, 5), kv_heads=8, packed=True),
        ),
        Cell(
            why="FP8 page runs of the heads an owner sends, from a pool view at a later head",
            spec=dict(pages=(3, 5), kv_heads=8, packed=True, first_head=5),
        ),
        Cell(
            why="one sent head gathered into a separate K and V plane",
            spec=dict(pages=(4,), kv_heads=8, packed=True, first_head=6, pair=True),
        ),
        Cell(why="one short history without a shared K/V index", spec=dict(pages=(1,))),
        Cell(
            why="ragged histories across more than one group of eight pages",
            spec=dict(pages=(9, 2), kv_heads=2),
        ),
        Cell(
            why="back-to-back histories with unaligned tails and untouched guard rows",
            spec=dict(pages=(2, 3), lengths=(35, 89)),
        ),
        Cell(
            why="token-major histories of all eight KV heads with unaligned tails",
            spec=dict(pages=(2, 3), lengths=(35, 89), kv_heads=8),
        ),
    )

    def __call__(
        self,
        pool: torch.Tensor,
        table: torch.Tensor,
        requests: torch.Tensor,
        pages: torch.Tensor,
        first: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        max_pages: int,
        compact: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        stage_kv(
            pool,
            table,
            requests,
            pages,
            first,
            k,
            v,
            requests.numel(),
            max_pages,
            pool.size(1),
            128,
            compact,
        )
        return k, v

    def is_valid(
        self,
        pool: torch.Tensor,
        table: torch.Tensor,
        requests: torch.Tensor,
        pages: torch.Tensor,
        first: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        max_pages: int,
        compact: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        _valid_pool(pool, table, head_view=k.dtype == pool.dtype)
        assert (
            requests.ndim == 1
            and requests.numel() > 0
            and pages.shape == requests.shape == first.shape
        )
        assert all(
            t.device == pool.device and t.dtype == torch.int32 and t.is_contiguous()
            for t in (requests, pages, first)
        )
        assert k.shape == v.shape and k.ndim == 4 and k.shape[1:] == pool.shape[1:]
        assert k.device == v.device == pool.device and k.dtype == v.dtype
        if k.dtype == pool.dtype:
            assert compact is None
            assert k.stride() == v.stride() == (4096, k.stride(1), 128, 1)
            # Each head's V run lies between its own K run and the K run of the next head.
            gap = v.data_ptr() - k.data_ptr()
            assert k.size(0) * 4096 <= gap
            assert k.size(1) == 1 or gap <= k.stride(1) - k.size(0) * 4096
        else:
            assert k.dtype == torch.bfloat16 and k.is_contiguous() and v.is_contiguous()
            assert k.untyped_storage().data_ptr() != v.untyped_storage().data_ptr()
        assert 0 < max_pages <= table.size(2) and k.size(0) >= max_pages
        if compact is not None:
            assert all(
                t.shape == pages.shape
                and t.dtype == torch.int32
                and t.device == pool.device
                and t.is_contiguous()
                for t in compact
            )
            starts, counts = (t.tolist() for t in compact)
        else:
            starts, counts = ([32 * n for n in t.tolist()] for t in (first, pages))
        spans = []
        for row, n, start, length in zip(
            requests.tolist(), pages.tolist(), starts, counts, strict=True
        ):
            assert 0 <= row < table.size(0) and 0 < n <= max_pages
            assert (n - 1) * 32 < length <= n * 32 and 0 <= start <= k.size(0) * 32 - length
            live = table[row, :, :n]
            assert int(live.min()) >= 0 and int(live.max()) < pool.size(0)
            spans.append((start, start + length))
        spans.sort()
        assert all(left[1] <= right[0] for left, right in zip(spans, spans[1:]))

    def reference(
        self,
        pool: torch.Tensor,
        table: torch.Tensor,
        requests: torch.Tensor,
        pages: torch.Tensor,
        first: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        max_pages: int,
        compact: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        keys, values = k.clone(), v.clone()
        starts, lengths = compact if compact is not None else (first * 32, pages * 32)
        for r, n, start, count in zip(
            requests.tolist(), pages.tolist(), starts.tolist(), lengths.tolist(), strict=True
        ):
            for side, dst in enumerate((keys, values)):
                indices = table[r, side, :n].long()
                src = pool.view(torch.uint8)[indices].view(pool.dtype).to(k.dtype)
                if compact is None:
                    dst[start // 32 : start // 32 + n] = src
                else:
                    tokens = src.transpose(1, 2).reshape(-1, pool.size(1), 128)
                    dst.view(-1, pool.size(1), 128)[start : start + count] = tokens[:count]
        return keys, values


ergo_append_kv = ErgoAppendKV()
ergo_stage_kv = ErgoStageKV()
