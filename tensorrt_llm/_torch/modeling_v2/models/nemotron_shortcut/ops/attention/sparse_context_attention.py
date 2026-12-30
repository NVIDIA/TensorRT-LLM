# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sparse context attention over decoded FP16 K/V, with separate or fused union packing."""

from __future__ import annotations

import math
import os

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ... import archs
from ...kernels.attention.fast_cast import fast_bf16_to_fp16_contiguous
from ...kernels.attention.fused_context_union_pack import (
    fused_context_union_pack,
    supports_fused_union_pack,
    warm_fused_union_pack,
)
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

# Enabled by default on Rubin. Disable it to compare against the separate union and pack kernels.
_SM107_FUSED_UNION_PACK = os.environ.get("TLLM_SHORTCUT_SM107_FUSED_UNION_PACK", "1") != "0"


def supports_fused(device: torch.device, rows: int, topk: int) -> bool:
    return (
        _SM107_FUSED_UNION_PACK and archs.is_sm107(device) and supports_fused_union_pack(rows, topk)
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


def warm(
    heads: int, kv_heads: int, head_dim: int, device: torch.device, *, topk: int = 0, **config
) -> None:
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
    if supports_fused(device, rows_per_item(heads), topk):
        warm_fused_union_pack(rows_per_item(heads), topk)
    torch.cuda.synchronize(device)


def _packed_buffers(
    num_items: int, rows: int, capacity: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Empty unions still need a valid table address.
    tiles_cap = max(1, triton.cdiv(capacity, _BN))
    k_rows = torch.empty(num_items, tiles_cap * _BN, dtype=torch.int32, device=device)
    v_rows = torch.empty_like(k_rows)
    mask = torch.empty(num_items, tiles_cap * rows * 4, dtype=torch.int32, device=device)
    tiles = torch.empty(num_items, dtype=torch.int32, device=device)
    return k_rows, v_rows, mask, tiles


def _attend_packed(
    q: torch.Tensor,
    kv: torch.Tensor,
    kv_scale_quant_orig: torch.Tensor,
    item_row0: torch.Tensor,
    item_rows: torch.Tensor,
    k_rows: torch.Tensor,
    v_rows: torch.Tensor,
    mask: torch.Tensor,
    tiles: torch.Tensor,
    softmax_scale: float,
    output: torch.Tensor,
    **config,
) -> torch.Tensor:
    n, num_heads, head_dim = q.shape
    kv_heads = kv.shape[2]
    heads = num_heads // kv_heads
    q_fp16 = fast_bf16_to_fp16_contiguous(q).view(n, -1)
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
            item_row0.numel(),
            scale_log2,
        )
    return output


def _validate_items(
    q: torch.Tensor,
    kv: torch.Tensor,
    kv_scale_quant_orig: torch.Tensor,
    item_row0: torch.Tensor,
    item_rows: torch.Tensor,
    item_kv_base: torch.Tensor,
    output: torch.Tensor,
) -> None:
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
        output.dtype == torch.bfloat16
        and output.is_contiguous()
        and output.data_ptr() % 16 == 0
        and output.shape == q.shape
        and output.device == q.device
    ), "SparseContextAttention requires 16-byte aligned contiguous BF16 output matching q"
    for vec in (item_row0, item_rows, item_kv_base):
        assert vec.ndim == 1 and vec.dtype == torch.int32 and vec.stride(0) == 1
        assert vec.device == q.device and vec.shape == item_row0.shape
    max_rows = rows_per_item(num_heads // kv.shape[2])
    intervals = []
    for first, count in zip(item_row0.tolist(), item_rows.tolist(), strict=True):
        assert 0 <= count <= max_rows and 0 <= first <= first + count <= n
        if count:
            intervals.append((first, first + count))
    intervals.sort()
    for (_, prev_end), (start, _) in zip(intervals, intervals[1:]):
        assert prev_end <= start, (
            f"SparseContextAttention items must address disjoint rows; overlap at row {start}"
        )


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
        kv_heads = kv.shape[2]
        rows = rows_per_item(q.shape[1] // kv_heads)
        k_rows, v_rows, mask, tiles = _packed_buffers(num_items, rows, union.shape[1], q.device)
        tiles_cap = k_rows.shape[1] // _BN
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
        return _attend_packed(
            q,
            kv,
            kv_scale_quant_orig,
            item_row0,
            item_rows,
            k_rows,
            v_rows,
            mask,
            tiles,
            softmax_scale,
            output,
            **config,
        )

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
        _validate_items(q, kv, kv_scale_quant_orig, item_row0, item_rows, item_kv_base, output)
        num_items = item_row0.numel()
        assert (
            union_count.ndim == 1
            and union_count.dtype == torch.int32
            and union_count.stride(0) == 1
            and union_count.device == q.device
            and union_count.shape[0] >= num_items
        )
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
            and bits.shape[0] >= q.shape[0]
        )
        for i in range(num_items):
            kv_base = int(item_kv_base[i])
            cnt = int(union_count[i])
            assert 0 <= cnt <= union.shape[1]
            if cnt > 0:
                pos = union[i, :cnt]
                assert bool((pos >= 0).all())
                assert int((pos >> 5).max()) < bits.shape[1]
                assert 0 <= kv_base + int(pos.min()) and kv_base + int(pos.max()) < kv.shape[1]


class FusedSparseContextAttention(OpWrapper):
    """Pack per-row selections directly into attention tiles without a global union bitmap."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="one KV head, short causal rows and a cached prefix, PDL disabled",
            spec=dict(heads=16, kv_heads=1, rows=(17, 5), prefix=(0, 257), topk=128, pdl=False),
        ),
        Cell(
            why="multiple KV heads, strided queries and a partial last item",
            spec=dict(heads=8, kv_heads=2, rows=(33, 32), prefix=(129, 0), topk=64, pdl=True),
        ),
    )

    def __call__(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        item_row0: torch.Tensor,
        item_rows: torch.Tensor,
        item_kv_base: torch.Tensor,
        indices: torch.Tensor,
        lengths: torch.Tensor,
        max_width: int,
        softmax_scale: float,
        output: torch.Tensor,
        *,
        use_pdl: bool,
    ) -> torch.Tensor:
        _validate_kv_scales(kv_scale_quant_orig, q.device)
        if not item_row0.numel():
            return output
        kv_heads = kv.shape[2]
        rows = rows_per_item(q.shape[1] // kv_heads)
        capacity = min(max_width, rows * indices.shape[1])
        packed = _packed_buffers(item_row0.numel(), rows, capacity, q.device)
        fused_context_union_pack(
            indices,
            lengths,
            item_row0,
            item_rows,
            item_kv_base,
            *packed,
            kv_heads,
            kv.shape[1] * kv_heads,
            rows,
            max_width=max_width,
        )
        return _attend_packed(
            q,
            kv,
            kv_scale_quant_orig,
            item_row0,
            item_rows,
            *packed,
            softmax_scale,
            output,
            use_pdl=use_pdl,
        )

    def reference(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        item_row0: torch.Tensor,
        item_rows: torch.Tensor,
        item_kv_base: torch.Tensor,
        indices: torch.Tensor,
        lengths: torch.Tensor,
        max_width: int,
        softmax_scale: float,
        output: torch.Tensor,
        *,
        use_pdl: bool,
    ) -> torch.Tensor:
        """Attend to each row's selected positions in FP32, without constructing a union."""
        del lengths, max_width, output, use_pdl
        result = torch.zeros_like(q, dtype=torch.float32)
        kv_heads, dim = kv.shape[2:]
        k_scale, v_scale = kv_scale_quant_orig[1:3]
        with true_fp32_matmul():
            for first, count, base in zip(
                item_row0.tolist(), item_rows.tolist(), item_kv_base.tolist(), strict=True
            ):
                for r in range(first, first + count):
                    ids = indices[r]
                    pos = base + torch.unique(ids[ids >= 0]).long()
                    query = q[r].float().reshape(kv_heads, -1, dim)
                    scores = torch.einsum("ghd,pgd->ghp", query, kv[0, pos].float())
                    prob = torch.softmax(scores * (softmax_scale * k_scale), dim=-1)
                    value = torch.einsum("ghp,pgd->ghd", prob, kv[1, pos].float())
                    result[r] = value.flatten(0, 1) * v_scale
        return result

    def is_valid(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_scale_quant_orig: torch.Tensor,
        item_row0: torch.Tensor,
        item_rows: torch.Tensor,
        item_kv_base: torch.Tensor,
        indices: torch.Tensor,
        lengths: torch.Tensor,
        max_width: int,
        softmax_scale: float,
        output: torch.Tensor,
        *,
        use_pdl: bool,
    ) -> None:
        del softmax_scale, use_pdl
        _validate_items(q, kv, kv_scale_quant_orig, item_row0, item_rows, item_kv_base, output)
        assert indices.ndim == 2 and indices.stride(1) == 1
        assert lengths.ndim == 1 and lengths.stride(0) == 1
        assert indices.dtype == lengths.dtype == torch.int32
        assert indices.device == lengths.device == q.device
        assert indices.shape[0] == lengths.numel() == q.shape[0]
        assert supports_fused_union_pack(rows_per_item(q.shape[1] // kv.shape[2]), indices.shape[1])
        assert bool(((lengths >= 0) & (lengths <= max_width)).all())
        assert bool(((indices >= -1) & (indices < lengths[:, None])).all())
        for first, count, base in zip(
            item_row0.tolist(), item_rows.tolist(), item_kv_base.tolist(), strict=True
        ):
            if count:
                # The packer uses the last row to bound all reads for this item.
                extent = int(lengths[first + count - 1])
                assert int(lengths[first : first + count].max()) <= extent
                assert 0 <= base <= base + extent <= kv.shape[1]


sparse_context_attention = SparseContextAttention()
fused_sparse_context_attention = FusedSparseContextAttention()

__all__ = [
    "DEFAULT_CONFIG",
    "FusedSparseContextAttention",
    "SparseContextAttention",
    "SparseCtxFmhaSm100",
    "compiled",
    "fused_sparse_context_attention",
    "rows_per_item",
    "sparse_context_attention",
    "supports",
    "supports_fused",
    "warm",
]
