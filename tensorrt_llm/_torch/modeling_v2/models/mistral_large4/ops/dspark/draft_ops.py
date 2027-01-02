# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark draft block's fused glue on SM103 and SM107: its attention over the paged context
window plus the query block, the latent and query rope tails, and the recurrent Markov head's
per-step input, gate and biased-logit argmax, for the Mistral Large 4 targets' draft (tp4, tp8
and tp16 with their heads per rank, dep with all 64 on each rank's own requests). Each entry's
`reference` is the torch chain it stands in for."""

from __future__ import annotations

import functools

import numpy as np
import torch
import triton

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _dspark_draft_kernels as _kernels,
)

#: The draft latent: 512 content dims and the 64-wide rope key, the MLA latent of the target.
LAT = 512
PE = 64
#: Query rows per CTA of the attention: the smallest row count `tl.dot` takes.
_ATTN_ROWS = 16
#: Key tiles of 64. The 2048-key window splits 32 ways (one tile each) for up to 4 sequences and
#: 8 ways (four tiles each) above, plus one split for the query block's own keys; every split
#: writes fp32 partials the combine merges.
_ATTN_BLOCK_T = 64
_ATTN_SPLITS_FEW = 32
_ATTN_SPLITS_MANY = 8
_ATTN_FEW_SEQUENCES = 4
_ATTN_WARPS = 4
#: At 64 heads (dep) a sequence's 192 query rows take 32-row programs: (rows, key tile, splits,
#: warps, stages) for up to the given number of sequences, selected to reduce redundant KV reads
#: across wider query tiles.
_ATTN_64_HEADS = (
    (2, (16, 128, 16, 4, 2)),
    (4, (32, 64, 8, 8, 3)),
    (8, (32, 32, 8, 4, 3)),
    (None, (32, 128, 2, 8, 3)),
)
#: SM103 has 232,448 B shared memory per SM; a 32x128 key tile needs 233,472 B even at 2 stages,
#: so use a 64-key tile with 2 stages for the 32-row 64-head configs on SM103 while keeping the
#: SM107 table intact.
_ATTN_64_HEADS_SM103 = (
    (4, (16, 128, 16, 4, 2)),
    (8, (32, 64, 8, 8, 2)),
    (12, (32, 32, 4, 4, 2)),
    (16, (32, 32, 8, 4, 3)),
    (24, (32, 32, 2, 4, 2)),
    (None, (32, 32, 4, 4, 3)),
)
#: SM103 (152 SMs) wave-aligned split tables for TP16 (4H), TP8 (8H), and TP4 (16H) draft
#: attention: pick splits so `batch * ceil(block * heads / 16) * (nsplit + 1)` fills a single
#: wave instead of spilling into 2-3 partial waves.
_ATTN_TP_HEADS_SM103: dict[
    int, tuple[tuple[int | None, tuple[int, int, int, int, int | None]], ...]
] = {
    4: (
        (1, (16, 16, 128, 4, 2)),
        (2, (16, 16, 128, 4, None)),
        (4, (16, 32, 32, 4, 2)),
        (None, (16, 64, 16, 4, 2)),
    ),
    8: (
        (1, (16, 16, 128, 4, 2)),
        (2, (16, 32, 64, 4, 3)),
        (4, (16, 64, 16, 4, 2)),
        (None, (16, 64, 8, 4, None)),
    ),
    16: (
        (2, (16, 64, 16, 4, 2)),
        (4, (16, 64, 8, 4, None)),
        (None, (16, 64, 8, 4, None)),
    ),
}
#: The Markov logit add and argmax read the vocabulary in chunks of this many columns.
_ARGMAX_BLOCK = 4096


@functools.lru_cache(maxsize=None)
def _device_capability(device_index: int) -> tuple[int, int]:
    return torch.cuda.get_device_capability(device_index)


def _attn_config(
    batch: int, heads: int, device: torch.device | None = None
) -> tuple[int, int, int, int, int | None]:
    """(rows per program, key tile, window splits, warps, stages or None for Triton's default)."""
    is_sm103 = False
    if device is not None and device.type == "cuda":
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        is_sm103 = _device_capability(dev_idx) < (10, 7)
    if heads == 64:
        table = _ATTN_64_HEADS_SM103 if is_sm103 else _ATTN_64_HEADS
        for most, config in table:
            if most is None or batch <= most:
                return config
    if is_sm103 and heads in _ATTN_TP_HEADS_SM103:
        for most, config in _ATTN_TP_HEADS_SM103[heads]:
            if most is None or batch <= most:
                return config
    splits = _ATTN_SPLITS_FEW if batch <= _ATTN_FEW_SEQUENCES else _ATTN_SPLITS_MANY
    return _ATTN_ROWS, _ATTN_BLOCK_T, splits, _ATTN_WARPS, None


def _rotate(x: torch.Tensor, table: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """The draft's interleaved rope over a `[cos | sin]` table row per position."""
    cos, sin = table[positions.long()].chunk(2, dim=-1)
    if x.ndim == positions.ndim + 2:
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    even, odd = x.float()[..., 0::2], x.float()[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2).to(x.dtype)


class TritonDraftAttention(OpWrapper):
    """`latent = softmax(query @ keys^T * scale) @ keys[..., :512]` over each sequence's keys:
    the last `window` rows of its paged context (rows at or past its length masked) followed
    by the `block` keys of its own query block.

    `query` is `[batch, block, heads, 576]`, `pool` a layer's `[pages, page_size, 576]` view of
    the paged draft context, `page_table[table_rows[b]]` sequence `b`'s pages, `lengths[b]`
    its context length, `block_kv` `[batch, block, 576]`. Returns `[batch, block, heads, 512]`
    bf16.

    Arithmetic: the scores round to bf16 before the fp32 scale, as the bf16 score einsum does;
    the softmax is an online one over the splits, merged in fp32, and the probabilities enter the
    value product as bf16 unnormalized, so the output differs from the reference's normalized
    bf16 probabilities by bf16 rounding.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    note = """
    The window is a multiple of 16 * 64 keys (of 16 * 128 at 64 heads); heads 16 (tp4), 8 (tp8),
    4 (tp16) or 64 (dep); the pool's last dim contiguous. A masked key loads as zero, so pool
    rows past a sequence's length may hold any bits, NaN included. The 16-, 8- and 4-head
    launches share one split table (at 4 heads a sequence's 12 query rows fit inside one 16-row
    CTA with 4 masked tail rows); 64 heads take `_ATTN_64_HEADS` with 32-row programs over fewer,
    longer splits.
    """
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="tp4 small batch (16 heads, 32 splits) over long paged context",
            spec=dict(batch=1, heads=16, block=3, window=2048, page=64, lengths=(17800,)),
        ),
        Cell(
            why="tp8 low-latency batch (8 heads, wave-aligned splits on SM103)",
            spec=dict(
                batch=4, heads=8, block=3, window=2048, page=64, lengths=(1, 2048, 4096, 17800)
            ),
        ),
        Cell(
            why="tp8 larger batch (8 heads, 8 splits) crossing window edges and short contexts",
            spec=dict(
                batch=8,
                heads=8,
                block=3,
                window=2048,
                page=64,
                lengths=(1, 5, 2047, 2048, 2049, 4096, 17800, 300000),
            ),
        ),
        Cell(
            why="tp16 small batch (4 heads, 12 query rows masked inside 16-row CTA)",
            spec=dict(
                batch=4, heads=4, block=3, window=2048, page=64, lengths=(2048, 2049, 300000, 1)
            ),
        ),
        Cell(
            why="dep small batch (64 heads, 16-split config) over long context",
            spec=dict(batch=1, heads=64, block=3, window=2048, page=64, lengths=(17800,)),
        ),
        Cell(
            why="dep max decode batch (64 heads, 2-split 32-row config)",
            spec=dict(
                batch=32,
                heads=64,
                block=3,
                window=2048,
                page=64,
                lengths=(1, 5, 300, 2047, 2048, 2049, 17800, 70000) * 4,
            ),
        ),
    )

    def __call__(
        self,
        query: torch.Tensor,
        pool: torch.Tensor,
        page_table: torch.Tensor,
        table_rows: torch.Tensor,
        lengths: torch.Tensor,
        block_kv: torch.Tensor,
        scale: float,
        window: int,
    ) -> torch.Tensor:
        batch, block, heads, _ = query.shape
        qrows = block * heads
        page = pool.shape[1]
        rows_per, block_t, nsplit, warps, stages = _attn_config(batch, heads, query.device)
        splits = nsplit + 1
        partial_max = query.new_empty((batch, splits, qrows), dtype=torch.float32)
        partial_sum = torch.empty_like(partial_max)
        partial_out = query.new_empty((batch, splits, qrows, LAT), dtype=torch.float32)
        out = query.new_empty((batch, block, heads, LAT))
        grid = (batch, splits, triton.cdiv(qrows, rows_per))
        launch = {} if stages is None else dict(num_stages=stages)
        _kernels.draft_attention_partial_kernel[grid](
            query, pool, pool.stride(0), pool.stride(1), page_table, page_table.stride(0),
            page_table.shape[0], pool.shape[0],
            table_rows, lengths, block_kv, partial_max, partial_sum, partial_out, float(scale),
            page_table.shape[1] * page - 1,
            PAGE=page, WINDOW=window, BLOCK=block, QROWS=qrows, NSPLIT=nsplit,
            BLOCK_T=block_t, ROWS=rows_per, LAT=LAT, PE=PE, num_warps=warps,
            enable_fp_fusion=False, **launch,
        )  # fmt: skip
        _kernels.draft_attention_combine_kernel[(batch * qrows,)](
            partial_max, partial_sum, partial_out, out, QROWS=qrows, SPLITS=splits, LAT=LAT,
            num_warps=4,
        )  # fmt: skip
        return out

    def reference(
        self,
        query: torch.Tensor,
        pool: torch.Tensor,
        page_table: torch.Tensor,
        table_rows: torch.Tensor,
        lengths: torch.Tensor,
        block_kv: torch.Tensor,
        scale: float,
        window: int,
    ) -> torch.Tensor:
        batch, block = query.shape[:2]
        page = pool.shape[1]
        num_table_rows = page_table.shape[0]
        num_pages = pool.shape[0]
        lengths = lengths[:batch].long()
        offsets = torch.arange(window, device=query.device)
        positions = (lengths - window).clamp_min(0)[:, None] + offsets[None, :]
        max_pos = page_table.shape[1] * page - 1
        row_ids = table_rows[:batch].long()
        row_valid = (row_ids >= 0) & (row_ids < num_table_rows)
        safe_rows = row_ids.clamp(0, max(num_table_rows - 1, 0))
        valid = (
            row_valid[:, None]
            & (positions >= 0)
            & (positions < lengths[:, None])
            & (positions <= max_pos)
        )
        table = page_table.index_select(0, safe_rows).long()
        safe = positions.clamp(0, max(max_pos, 0))
        raw_pages = table.gather(1, safe // page)
        valid = valid & (raw_pages >= 0) & (raw_pages < num_pages)
        pages = raw_pages.clamp(0, max(num_pages - 1, 0))
        context = pool[pages, safe % page].masked_fill(~valid.unsqueeze(-1), 0)
        keys = torch.cat((context, block_kv), dim=1)
        key_valid = torch.cat(
            (valid, torch.ones(batch, block, dtype=torch.bool, device=valid.device)), dim=1
        )
        scores = torch.einsum("bshd,btd->bsht", query, keys).float() * scale
        scores = scores.masked_fill(~key_valid[:, None, None, :], float("-inf"))
        probabilities = torch.softmax(scores, dim=-1).to(keys.dtype)
        return torch.einsum("bsht,btc->bshc", probabilities, keys[..., :LAT])

    def is_valid(
        self,
        query: torch.Tensor,
        pool: torch.Tensor,
        page_table: torch.Tensor,
        table_rows: torch.Tensor,
        lengths: torch.Tensor,
        block_kv: torch.Tensor,
        scale: float,
        window: int,
    ) -> None:
        if query.ndim != 4 or query.shape[-1] != LAT + PE or query.dtype != torch.bfloat16:
            raise ValueError(f"query must be bf16 [B, block, H, {LAT + PE}]")
        if not query.is_contiguous():
            raise ValueError("query must be contiguous")
        batch, block, heads, _ = query.shape
        if heads not in (4, 8, 16, 64):
            raise ValueError(f"heads must be 4, 8, 16 or 64, got {heads}")
        if pool.ndim != 3 or pool.shape[-1] != LAT + PE or pool.stride(-1) != 1:
            raise ValueError(f"pool must be [pages, page_size, {LAT + PE}] with unit last stride")
        if tuple(block_kv.shape) != (batch, block, LAT + PE) or not block_kv.is_contiguous():
            raise ValueError(f"block_kv must be contiguous [{batch}, {block}, {LAT + PE}]")
        _, block_t, nsplit, _, _ = _attn_config(batch, heads, query.device)
        if window <= 0 or window % (nsplit * block_t) != 0:
            raise ValueError(f"window ({window}) must be a positive multiple of {nsplit * block_t}")
        if block > block_t:
            raise ValueError(f"block ({block}) must not exceed key tile ({block_t})")


class TritonLatentTail(OpWrapper):
    """For every row and layer `l`: `out[:, l] = [rmsnorm(kv_l[:512]) * weight[l] |
    rope(kv_l[512:])]` with `kv_l = kv[:, l * 576:(l + 1) * 576]`; with `q` and `query`, also
    `query[r, h, 512:] = rope(q[r, h, nope:])` per head. The rope reads the row's position in
    the `[positions, 64]` `[cos | sin]` table.

    The rope is bit-identical to the torch chain; the RMSNorm reduces in fp32 in its own order,
    so it can differ from flashinfer's by one bf16 ulp."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="tp4 draft layer with fused Q rope (16 heads, 1 sequence)",
            spec=dict(rows=3, heads=16, with_q=True),
        ),
        Cell(
            why="tp16 draft layer with fused Q rope (4 heads, 16 sequences)",
            spec=dict(rows=48, heads=4, with_q=True),
        ),
        Cell(
            why="dep draft layer with fused Q rope (64 heads, 32 sequences)",
            spec=dict(rows=96, heads=64, with_q=True),
        ),
        Cell(
            why="context features layer without Q rope (decode accepted tokens)",
            spec=dict(rows=4, heads=None, with_q=False),
        ),
        Cell(
            why="context features layer without Q rope (16384-token prefill step)",
            spec=dict(rows=16384, heads=None, with_q=False),
        ),
    )

    def __call__(
        self,
        kv: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        positions: torch.Tensor,
        table: torch.Tensor,
        out: torch.Tensor,
        q: torch.Tensor | None = None,
        query: torch.Tensor | None = None,
        nope: int = 128,
    ) -> torch.Tensor:
        rows, layers = kv.shape[0], weight.shape[0]
        out_rows = out.view(rows, layers, LAT + PE)
        has_q = q is not None
        heads = query.shape[-2] if has_q else 1
        _kernels.latent_tail_kernel[(rows, layers)](
            kv, kv.stride(0), LAT + PE, weight, out_rows, out_rows.stride(0), out_rows.stride(1),
            q if has_q else kv, q.stride(0) if has_q else 0, query if has_q else out_rows,
            heads * (LAT + PE), positions, table, table.shape[0] - 1, float(eps),
            HEADS=heads, NOPE=nope, QK=nope + PE, LAT=LAT, PE=PE, HAS_Q=has_q, num_warps=4,
            enable_fp_fusion=False,
        )  # fmt: skip
        return out

    def reference(
        self,
        kv: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        positions: torch.Tensor,
        table: torch.Tensor,
        out: torch.Tensor,
        q: torch.Tensor | None = None,
        query: torch.Tensor | None = None,
        nope: int = 128,
    ) -> torch.Tensor:
        rows, layers = kv.shape[0], weight.shape[0]
        out_rows = out.view(rows, layers, LAT + PE)
        positions = positions.reshape(-1)
        for layer in range(layers):
            lat = kv[:, layer * (LAT + PE) : (layer + 1) * (LAT + PE)]
            xf = lat[:, :LAT].float()
            normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
            out_rows[:, layer, :LAT] = (normed * weight[layer].float()).to(kv.dtype)
            out_rows[:, layer, LAT:] = _rotate(lat[:, LAT:], table, positions)
        if q is not None:
            heads = query.shape[-2]
            pe = q.view(rows, heads, -1)[..., nope:]
            query.view(rows, heads, LAT + PE)[..., LAT:] = _rotate(pe, table, positions)
        return out

    def is_valid(
        self,
        kv: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        positions: torch.Tensor,
        table: torch.Tensor,
        out: torch.Tensor,
        q: torch.Tensor | None = None,
        query: torch.Tensor | None = None,
        nope: int = 128,
    ) -> None:
        if (q is None) != (query is None):
            raise ValueError("q and query must be passed together")
        if kv.ndim != 2 or kv.stride(1) != 1 or kv.shape[1] < weight.shape[0] * (LAT + PE):
            raise ValueError("kv must be 2-D with contiguous rows covering layers * 576")
        if weight.ndim != 2 or weight.shape[1] != LAT or not weight.is_contiguous():
            raise ValueError(f"weight must be contiguous [layers, {LAT}]")
        if table.ndim != 2 or table.shape[1] != PE or not table.is_contiguous():
            raise ValueError(f"table must be contiguous [positions, {PE}]")
        if q is not None and query is not None:
            if q.stride(-1) != 1 or not query.is_contiguous() or query.shape[-1] != LAT + PE:
                raise ValueError(
                    "q must have unit last stride and query must be contiguous [..., 576]"
                )


class TritonQueryRopeTail(OpWrapper):
    """For every row and head: ``query[r, h, LAT:] = rope(q[r, h, nope:])``.

    The query-rope half of :class:`TritonLatentTail`, split into its own kernel
    so a draft block's Q path can run on the main stream while its KV path
    (``kv_a`` + ``triton_latent_tail`` with ``q=None``) runs concurrently on an
    auxiliary stream without any write hazard. Bit-identical to the torch chain.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="tp4 draft layer, 1 sequence (3 rows, 16 heads)", spec=dict(rows=3, heads=16)),
        Cell(why="tp16 draft layer, 16 sequences (48 rows, 4 heads)", spec=dict(rows=48, heads=4)),
        Cell(why="dep draft layer, 1 sequence (3 rows, 64 heads)", spec=dict(rows=3, heads=64)),
    )

    def __call__(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        table: torch.Tensor,
        query: torch.Tensor,
        nope: int = 128,
    ) -> torch.Tensor:
        rows = q.shape[0]
        heads = query.shape[-2]
        _kernels.query_rope_tail_kernel[(rows,)](
            q, q.stride(0), query, heads * (LAT + PE), positions, table, table.shape[0] - 1,
            HEADS=heads, NOPE=nope, QK=nope + PE, LAT=LAT, PE=PE, num_warps=4,
            enable_fp_fusion=False,
        )  # fmt: skip
        return query

    def reference(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        table: torch.Tensor,
        query: torch.Tensor,
        nope: int = 128,
    ) -> torch.Tensor:
        rows = q.shape[0]
        heads = query.shape[-2]
        pe = q.view(rows, heads, -1)[..., nope:]
        query.view(rows, heads, LAT + PE)[..., LAT:] = _rotate(pe, table, positions.reshape(-1))
        return query

    def is_valid(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        table: torch.Tensor,
        query: torch.Tensor,
        nope: int = 128,
    ) -> None:
        if q.stride(-1) != 1 or not query.is_contiguous() or query.shape[-1] != LAT + PE:
            raise ValueError(
                f"q needs unit last stride and query must be contiguous [..., {LAT + PE}]"
            )
        if table.ndim != 2 or table.shape[1] != PE or not table.is_contiguous():
            raise ValueError(f"table must be contiguous [positions, {PE}]")


class TritonEmbedDraftBlock(OpWrapper):
    """Build ``[batch, block, hidden]`` draft noise embeddings in one launch.

    Slot 0 is ``embed[anchors[b]]`` (zeros for out-of-vocab sentinels) and
    slots ``1..block-1`` are the learned position-specific mask embeddings
    ``masks[0..block-2]``. Copies only, so bit-identical to the torch chain.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="single sequence draft block", spec=dict(batch=1, block=3)),
        Cell(why="mid-size tp draft block", spec=dict(batch=4, block=3)),
        Cell(why="max dep decode graph draft block", spec=dict(batch=32, block=3)),
    )

    def __call__(
        self,
        anchors: torch.Tensor,
        embed: torch.Tensor,
        masks: torch.Tensor,
        block_size: int,
    ) -> torch.Tensor:
        batch = anchors.shape[0]
        vocab, hidden = embed.shape
        out = embed.new_empty((batch, block_size, hidden))
        if batch == 0 or block_size == 0:
            return out
        hid_block = 1024
        grid = (batch * block_size, triton.cdiv(hidden, hid_block))
        _kernels.embed_draft_block_kernel[grid](
            anchors, embed, masks, out, vocab,
            BLOCK=block_size, HIDDEN=hidden, HID_BLOCK=hid_block, num_warps=4,
        )  # fmt: skip
        return out

    def reference(
        self,
        anchors: torch.Tensor,
        embed: torch.Tensor,
        masks: torch.Tensor,
        block_size: int,
    ) -> torch.Tensor:
        valid = (anchors >= 0) & (anchors < embed.shape[0])
        embedded = torch.nn.functional.embedding(anchors.clamp(0, embed.shape[0] - 1), embed)
        embedded = embedded.masked_fill(~valid.unsqueeze(-1), 0)
        expanded_masks = masks[: block_size - 1].unsqueeze(0).expand(anchors.shape[0], -1, -1)
        return torch.cat((embedded.unsqueeze(1), expanded_masks), dim=1)

    def is_valid(
        self,
        anchors: torch.Tensor,
        embed: torch.Tensor,
        masks: torch.Tensor,
        block_size: int,
    ) -> None:
        if anchors.ndim != 1 or not anchors.is_contiguous():
            raise ValueError("anchors must be contiguous 1-D")
        if embed.ndim != 2 or not embed.is_contiguous():
            raise ValueError("embed must be contiguous [vocab, hidden]")
        if masks.ndim != 2 or not masks.is_contiguous() or masks.shape[1] != embed.shape[1]:
            raise ValueError("masks must be contiguous [>= block_size - 1, hidden]")
        if block_size > 1 and masks.shape[0] < block_size - 1:
            raise ValueError(f"masks has {masks.shape[0]} rows, needs at least {block_size - 1}")


class TritonMarkovInput(OpWrapper):
    """The recurrent Markov head's joint input for one step: `[state | embedding(prev) | hidden]`,
    the embedding zero for a token id off the vocabulary and the state zero when `state` is
    None (the chain's first step). Copies only, so bit-identical to the torch chain."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="1 sequence, first step (zero initial state)", spec=dict(batch=1, first=True)),
        Cell(why="1 sequence, later step (live recurrent state)", spec=dict(batch=1, first=False)),
        Cell(why="16 sequences (tp max batch), later step", spec=dict(batch=16, first=False)),
        Cell(why="32 sequences (dep max batch), first step", spec=dict(batch=32, first=True)),
    )

    def __call__(
        self,
        previous: torch.Tensor,
        embedding: torch.Tensor,
        state: torch.Tensor | None,
        hidden: torch.Tensor,
    ) -> torch.Tensor:
        batch, rank = previous.shape[0], embedding.shape[1]
        out = hidden.new_empty((batch, 2 * rank + hidden.shape[1]))
        _kernels.markov_input_kernel[(batch,)](
            previous, embedding, embedding.shape[0], state if state is not None else out,
            hidden, hidden.stride(0), out,
            HAS_STATE=state is not None, RANK=rank, HIDDEN=hidden.shape[1], HID_BLOCK=2048,
            num_warps=4,
        )  # fmt: skip
        return out

    def reference(
        self,
        previous: torch.Tensor,
        embedding: torch.Tensor,
        state: torch.Tensor | None,
        hidden: torch.Tensor,
    ) -> torch.Tensor:
        valid = (previous >= 0) & (previous < embedding.shape[0])
        rows = torch.nn.functional.embedding(
            previous.clamp(0, embedding.shape[0] - 1), embedding
        ).masked_fill(~valid.unsqueeze(-1), 0)
        if state is None:
            state = torch.zeros_like(rows)
        return torch.cat((state, rows, hidden), dim=-1)

    def is_valid(
        self,
        previous: torch.Tensor,
        embedding: torch.Tensor,
        state: torch.Tensor | None,
        hidden: torch.Tensor,
    ) -> None:
        if previous.ndim != 1 or not previous.is_contiguous():
            raise ValueError("previous must be contiguous 1-D")
        if embedding.ndim != 2 or not embedding.is_contiguous():
            raise ValueError("embedding must be contiguous [vocab, rank]")
        if hidden.ndim != 2 or hidden.stride(1) != 1 or hidden.shape[1] % 2048 != 0:
            raise ValueError("hidden must be 2-D with unit last stride and width divisible by 2048")
        if state is not None and (
            tuple(state.shape) != (previous.shape[0], embedding.shape[1])
            or not state.is_contiguous()
        ):
            raise ValueError("state must be contiguous [batch, rank]")


class TritonMarkovGate(OpWrapper):
    """One recurrent step after the joint projection: `gate, cand, emit = joint.chunk(3)`,
    `state = sigmoid(gate) * state + (1 - sigmoid(gate)) * tanh(cand)` and `tanh(emit)`,
    every op rounded to bf16 as the torch chain rounds it. Returns `(state, tanh(emit))`."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="1 sequence, first step (zero initial state)", spec=dict(batch=1, first=True)),
        Cell(why="1 sequence, later step (live recurrent state)", spec=dict(batch=1, first=False)),
        Cell(why="16 sequences (tp max batch), later step", spec=dict(batch=16, first=False)),
        Cell(why="32 sequences (dep max batch), first step", spec=dict(batch=32, first=True)),
    )

    def __call__(
        self,
        joint: torch.Tensor,
        state: torch.Tensor | None,
        *,
        bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, rank = joint.shape[0], joint.shape[1] // 3
        new_state = joint.new_empty((batch, rank))
        emit = torch.empty_like(new_state)
        _kernels.markov_gate_kernel[(batch,)](
            joint,
            state if state is not None else new_state,
            bias if bias is not None else new_state,
            new_state,
            emit,
            HAS_STATE=state is not None,
            HAS_BIAS=bias is not None,
            RANK=rank,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return new_state, emit

    def reference(
        self,
        joint: torch.Tensor,
        state: torch.Tensor | None,
        *,
        bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if bias is not None:
            joint = joint + bias
        gate, candidate, emitted = joint.chunk(3, dim=-1)
        if state is None:
            state = torch.zeros_like(gate)
        gate = torch.sigmoid(gate)
        return gate * state + (1 - gate) * torch.tanh(candidate), torch.tanh(emitted)

    def is_valid(
        self,
        joint: torch.Tensor,
        state: torch.Tensor | None,
        *,
        bias: torch.Tensor | None = None,
    ) -> None:
        if joint.ndim != 2 or not joint.is_contiguous() or joint.shape[1] % 3 != 0:
            raise ValueError("joint must be contiguous [batch, 3 * rank]")
        rank = joint.shape[1] // 3
        if rank == 0 or (rank & (rank - 1)) != 0:
            raise ValueError(f"rank ({rank}) must be a power of two")
        if state is not None and (
            tuple(state.shape) != (joint.shape[0], rank) or not state.is_contiguous()
        ):
            raise ValueError("state must be contiguous [batch, rank]")
        if bias is not None and (
            bias.ndim != 1 or bias.shape[0] != joint.shape[1] or not bias.is_contiguous()
        ):
            raise ValueError("bias must be contiguous [3 * rank]")


class TritonMarkovLogits(OpWrapper):
    """`out = base + bias` (fp32 base, bf16 bias) written in place into `out` (unless `out` is
    None), and the row's argmax as int64 with torch.argmax's first-index tie-break. Bit-identical
    sums; the argmax matches torch.argmax, including NaN rows."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="1 sequence over the 204800 vocabulary", spec=dict(batch=1)),
        Cell(why="16 sequences (tp max batch) over the 204800 vocabulary", spec=dict(batch=16)),
        Cell(why="32 sequences (dep max batch) over the 204800 vocabulary", spec=dict(batch=32)),
    )

    def __call__(
        self,
        base: torch.Tensor,
        bias: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        softcap: float | None = None,
        use_pdl: bool | None = None,
    ) -> torch.Tensor:
        batch, vocab = bias.shape
        chunks = triton.cdiv(vocab, _ARGMAX_BLOCK)
        part_max = bias.new_empty((batch, chunks), dtype=torch.float32)
        part_idx = bias.new_empty((batch, chunks), dtype=torch.int32)
        tokens = bias.new_empty((batch,), dtype=torch.int64)
        write_out = out is not None
        out_buf = out if write_out else base
        do_softcap = softcap is not None
        cap = float(softcap) if do_softcap else 1.0
        inv_cap = float(np.float32(1.0) / np.float32(cap)) if do_softcap else 1.0
        pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
        _kernels.markov_logits_kernel[(batch, chunks)](
            base, base.stride(0), bias, out_buf, out_buf.stride(0), part_max, part_idx, vocab,
            inv_cap, cap,
            CHUNKS=chunks, BLOCK_V=_ARGMAX_BLOCK, WRITE_OUT=write_out, SOFTCAP=do_softcap,
            USE_PDL=pdl, num_warps=8, enable_fp_fusion=not do_softcap, launch_pdl=pdl,
        )  # fmt: skip
        _kernels.argmax_finish_kernel[(batch,)](
            part_max, part_idx, tokens, CHUNKS=chunks, CHUNKS_P2=triton.next_power_of_2(chunks),
            num_warps=1,
        )  # fmt: skip
        return tokens

    def reference(
        self,
        base: torch.Tensor,
        bias: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        softcap: float | None = None,
        use_pdl: bool | None = None,
    ) -> torch.Tensor:
        del use_pdl
        base_f32 = (
            torch.tanh(base.float() / float(softcap)) * float(softcap)
            if softcap is not None
            else base
        )
        summed = base_f32 + bias
        if out is not None:
            out.copy_(summed)
        return torch.argmax(summed, dim=-1)

    def is_valid(
        self,
        base: torch.Tensor,
        bias: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        softcap: float | None = None,
        use_pdl: bool | None = None,
    ) -> None:
        del use_pdl
        if base.ndim != 2 or bias.ndim != 2 or base.shape != bias.shape:
            raise ValueError("base and bias must have matching 2-D shapes [batch, vocab]")
        if base.stride(1) != 1 or not bias.is_contiguous():
            raise ValueError("base needs unit last stride and bias must be contiguous")
        if out is not None and (out.shape != base.shape or out.stride(1) != 1):
            raise ValueError("out must match base shape with unit last stride")
        if softcap is not None and (not np.isfinite(softcap) or softcap == 0.0):
            raise ValueError(f"softcap must be finite and non-zero, got {softcap!r}")


triton_draft_attention = TritonDraftAttention()
triton_latent_tail = TritonLatentTail()
triton_query_rope_tail = TritonQueryRopeTail()
triton_embed_draft_block = TritonEmbedDraftBlock()
triton_markov_input = TritonMarkovInput()
triton_markov_gate = TritonMarkovGate()
triton_markov_logits = TritonMarkovLogits()
