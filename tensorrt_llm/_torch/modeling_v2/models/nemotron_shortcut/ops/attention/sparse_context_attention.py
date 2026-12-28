# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for 2-CTA Blackwell CuTe DSL sparse context attention over decoded f16 K/V."""

from __future__ import annotations

import math

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.attention.sparse_context_attention import (
    _BN,
    _PACK_PROGRAMS,
    _PAD_ROW,
    DEFAULT_CONFIG,
    SparseCtxFmhaSm100,
    _pack_kernel,
    compiled,
    rows_per_item,
    supports,
)


def _validate_kv_scales(kv_scale_quant_orig: torch.Tensor, device: torch.device) -> None:
    """Validate that kv_scale_quant_orig is a packed 1-D FP32 vector on the target device."""
    if (
        kv_scale_quant_orig.ndim != 1
        or kv_scale_quant_orig.shape[0] < 3
        or kv_scale_quant_orig.stride(0) != 1
        or kv_scale_quant_orig.dtype != torch.float32
        or kv_scale_quant_orig.device != device
    ):
        raise ValueError(
            "kv_scale_quant_orig must be a contiguous 1-D FP32 tensor with at least 3 entries "
            "on the query device"
        )


def warm(heads: int, kv_heads: int, head_dim: int, device, **config) -> None:
    """Compile and launch the pack and item kernels once on a synthetic 3-tile item."""
    keys = 2 * _BN + 5
    n = min(4, rows_per_item(heads))
    i32 = dict(dtype=torch.int32, device=device)
    q = torch.zeros(n, heads * kv_heads, head_dim, dtype=torch.bfloat16, device=device)
    kv = torch.zeros(2, keys, kv_heads, head_dim, dtype=torch.float16, device=device)
    zero = torch.zeros(1, **i32)
    sparse_context_attention(
        q,
        kv,
        torch.ones(3, dtype=torch.float32, device=device),
        zero,
        torch.full((1,), n, **i32),
        zero,
        torch.arange(keys, **i32)[None],
        torch.full((1,), keys, **i32),
        torch.full((n, triton.cdiv(keys, 32)), -1, **i32),
        1.0,
        torch.empty_like(q),
        **config,
    )
    torch.cuda.synchronize(device)


class SparseContextAttention(OpWrapper):
    """Run 2-CTA Blackwell sparse context attention over decoded f16 K/V union tiles.

    For every item ``i``, attends context rows ``item_row0[i] .. + item_rows[i]`` over positions
    in ``union[i, :union_count[i]]`` masked by ``bits[r]``, applying second-level K/V scales
    ``kv_scale_quant_orig[1]`` and ``kv_scale_quant_orig[2]``, and writes BF16 ``output``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one KV head: tall items, a prompt and a chunk after a cached prefix, any item order",
            spec=dict(heads=16, kv_heads=1, rows=(70, 45), prefix=(0, 900)),
        ),
        Cell(
            why="two KV heads: one launch per KV head over its query-head columns, partial items",
            spec=dict(heads=4, kv_heads=2, rows=(70, 45), prefix=(0, 900)),
        ),
    )

    note = """
    f16 tensor-core products accumulated in fp32 and an fp32 online softmax whose reference
    maximum may lag (P prescaled by 2^(15 - ceil(max(rescale_threshold, 0))) before rounding to f16
    for P.V; at default rescale_threshold=8.0, P is subnormal from 14.6 nats and zero beyond
    22.2 nats below the reference maximum), keys in ascending position order; tests compare against
    an fp32 reference with an f16-level tolerance.
    """

    def __call__(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        item_row0: torch.Tensor,
        item_rows: torch.Tensor,
        item_kv_base: torch.Tensor,
        union: torch.Tensor,
        union_count: torch.Tensor,
        bits: torch.Tensor,
        softmax_scale: float,
        output: torch.Tensor,
        **config,
    ) -> torch.Tensor:
        _validate_kv_scales(kv_scale_quant_orig, q.device)
        num_items = item_row0.numel()
        if num_items == 0:
            return output
        n, num_heads, head_dim = q.shape
        kv_heads = kv.shape[2]
        heads = num_heads // kv_heads
        rows = rows_per_item(heads)
        q_fp16 = q.to(torch.float16, memory_format=torch.contiguous_format).view(n, -1)
        # Allocate at least one key tile so empty unions (width 0) never produce 0-byte tables.
        tiles_cap = max(1, triton.cdiv(union.shape[1], _BN))
        device = q.device
        k_rows = torch.empty(num_items, tiles_cap * _BN, dtype=torch.int32, device=device)
        v_rows = torch.empty_like(k_rows)
        mask = torch.empty(num_items, tiles_cap * rows * 4, dtype=torch.int32, device=device)
        tiles = torch.empty(num_items, dtype=torch.int32, device=device)
        programs = max(1, min(tiles_cap, triton.cdiv(_PACK_PROGRAMS, num_items)))
        _pack_kernel[(num_items, programs)](
            item_row0,
            item_rows,
            item_kv_base,
            union,
            union.stride(0),
            union_count,
            bits,
            bits.stride(0),
            k_rows,
            v_rows,
            k_rows.stride(0),
            mask,
            mask.stride(0),
            tiles,
            kv_heads,
            kv.shape[1] * kv_heads,
            ROWS=rows,
            BLOCK=_BN,
            num_warps=4,
        )
        kernel = compiled(heads, head_dim, **config)
        out = output.view(n, -1)
        width = heads * head_dim
        scale_log2 = softmax_scale * math.log2(math.e)
        for g in range(kv_heads):
            cols = slice(g * width, (g + 1) * width)
            kernel(
                q_fp16[:, cols],
                out[:, cols],
                kv.data_ptr() + g * head_dim * kv.element_size(),
                item_row0,
                item_rows,
                k_rows,
                v_rows,
                mask,
                tiles,
                kv_scale_quant_orig,
                num_items,
                scale_log2,
            )
        return output

    def reference(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        item_row0: torch.Tensor,
        item_rows: torch.Tensor,
        item_kv_base: torch.Tensor,
        union: torch.Tensor,
        union_count: torch.Tensor,
        bits: torch.Tensor,
        softmax_scale: float,
        output: torch.Tensor,
        **config,
    ) -> torch.Tensor:
        """Compute FP32 sparse attention reference; ``output`` and ``config`` are ignored."""
        del output, config
        n, num_heads, head_dim = q.shape
        kv_heads = kv.shape[2]
        heads = num_heads // kv_heads
        res = torch.zeros(n, num_heads, head_dim, dtype=torch.float32, device=q.device)
        k_scale = kv_scale_quant_orig[1].float()
        v_scale = kv_scale_quant_orig[2].float()
        with true_fp32_matmul():
            for i in range(item_row0.numel()):
                first, count = int(item_row0[i]), int(union_count[i])
                n_rows = int(item_rows[i])
                if count <= 0 or n_rows <= 0:
                    continue
                rows = torch.arange(first, first + n_rows, device=q.device)
                pos = union[i, :count].long()
                keys = kv[0, int(item_kv_base[i]) + pos].float()
                values = kv[1, int(item_kv_base[i]) + pos].float()
                member = (bits[rows][:, pos >> 5] >> (pos & 31)) & 1
                qr = q[rows].float().view(-1, kv_heads, heads, head_dim)
                s = torch.einsum("rgxd,cgd->rgxc", qr, keys) * (softmax_scale * k_scale)
                s = s.masked_fill(member[:, None, None, :] == 0, float("-inf"))
                p = torch.nan_to_num(torch.softmax(s, dim=-1), nan=0.0)
                res[rows] = (torch.einsum("rgxc,cgd->rgxd", p, values) * v_scale).flatten(1, 2)
        return res

    def is_valid(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        item_row0: torch.Tensor,
        item_rows: torch.Tensor,
        item_kv_base: torch.Tensor,
        union: torch.Tensor,
        union_count: torch.Tensor,
        bits: torch.Tensor,
        softmax_scale: float,
        output: torch.Tensor,
        **config,
    ) -> None:
        del softmax_scale, config
        _validate_kv_scales(kv_scale_quant_orig, q.device)
        assert q.ndim == 3 and q.dtype in (torch.float16, torch.bfloat16) and q.stride(2) == 1
        n, num_heads, head_dim = q.shape
        assert (
            kv.ndim == 4
            and kv.shape[0] == 2
            and kv.dtype == torch.float16
            and kv.is_contiguous()
            and kv.data_ptr() % 16 == 0
            and kv.device == q.device
            and kv.shape[3] == head_dim
            and kv.shape[2] > 0
            and num_heads % kv.shape[2] == 0
            and supports(num_heads // kv.shape[2], head_dim)
            and 2 * kv.shape[1] * kv.shape[2] < _PAD_ROW
        ), "SparseContextAttention requires 16-byte aligned contiguous FP16 KV matching q geometry"
        assert (
            output.ndim == 3
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
            and output.data_ptr() % 16 == 0
            and tuple(output.shape) == (n, num_heads, head_dim)
            and output.device == q.device
        ), "SparseContextAttention requires 16-byte aligned contiguous BF16 output matching q"
        for name, vec in (
            ("item_row0", item_row0),
            ("item_rows", item_rows),
            ("item_kv_base", item_kv_base),
            ("union_count", union_count),
        ):
            assert (
                vec.ndim == 1
                and vec.dtype == torch.int32
                and vec.stride(0) == 1
                and vec.device == q.device
            ), f"SparseContextAttention {name} must be a contiguous 1-D int32 tensor"
        num_items = item_row0.numel()
        assert item_rows.numel() == num_items and item_kv_base.numel() == num_items
        assert union_count.shape[0] >= num_items
        assert (
            union.ndim == 2
            and union.dtype == torch.int32
            and union.stride(1) == 1
            and union.device == q.device
            and union.shape[0] >= num_items
        )
        assert (
            bits.ndim == 2
            and bits.dtype == torch.int32
            and bits.stride(1) == 1
            and bits.device == q.device
            and bits.shape[0] >= n
        )
        max_rows = rows_per_item(num_heads // kv.shape[2])
        intervals: list[tuple[int, int]] = []
        for i in range(num_items):
            r0 = int(item_row0[i])
            nrows = int(item_rows[i])
            kv_base = int(item_kv_base[i])
            cnt = int(union_count[i])
            assert 0 <= nrows <= max_rows
            assert 0 <= r0 and r0 + nrows <= n
            assert 0 <= cnt <= union.shape[1]
            if nrows > 0:
                intervals.append((r0, r0 + nrows))
            if cnt > 0:
                pos = union[i, :cnt]
                assert bool((pos >= 0).all())
                assert int((pos >> 5).max()) < bits.shape[1]
                assert 0 <= kv_base + int(pos.min()) and kv_base + int(pos.max()) < kv.shape[1]
        intervals.sort()
        for (_, prev_end), (start, _) in zip(intervals, intervals[1:]):
            assert prev_end <= start, (
                f"SparseContextAttention items must address disjoint rows; overlap at row {start}"
            )


sparse_context_attention = SparseContextAttention()

__all__ = [
    "DEFAULT_CONFIG",
    "SparseContextAttention",
    "SparseCtxFmhaSm100",
    "compiled",
    "rows_per_item",
    "sparse_context_attention",
    "supports",
    "warm",
]
