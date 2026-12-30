# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA indexer scores: weighted-ReLU dots of BF16 query heads against paged region summaries."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.csa_index_scores_fused import triton_csa_index_scores

#: Step-5's sparse indexer: 4 heads per provider group, proxy dim 256, 8-token
#: regions, 32-token pages (4 regions per page), and 1152 regions at
#: `max_seq_len` 9216.
_CHECKPOINT = dict(
    heads_per_group=4,
    proxy_dim=256,
    region_size=8,
    tokens_per_block=32,
    q_dtype=torch.bfloat16,
    weights_dtype=torch.float32,
    positions_dtype=torch.int32,
    table_dtype=torch.int32,
)

#: The decode site's fixed width: `max_seq_len // region_size`.
_DECODE_COLUMNS = 1152
#: Pages per table row at `max_seq_len` 9216 and 32-token pages.
_TABLE_PAGES = 288


def _spec(**overrides) -> dict:
    """A cell spec: this checkpoint's geometry unless the cell says otherwise."""
    return {**_CHECKPOINT, **overrides}


#: Rows gathered per chunk on the per-row-table path: bounds the gathered keys to
#: 2^26 elements (128 MiB in bf16) whatever the row count.
_GATHER_ELEMENTS = 1 << 26


class CsaIndexScores(OpWrapper):
    """Score every complete region a query row can see, per provider group.

    For each query row t, group g and region r, the scorer takes the dot
    product of each BF16 query head with the BF16 region summary. It sums
    ReLU(dot) times the corresponding weight over the four heads of g in
    FP32. A region r is visible when r < positions[t] // region_size. Other
    columns receive negative infinity. The output is group-major [G*T, C].

    The page table is shared for single-request prefill. In decode each row
    uses its own request index. The summary plane can be dense [pages, 4, 256]
    or a strided view selecting the last token in each region.
    """

    ARCHS = frozenset({Arch.SM_103})

    # spec: groups, rows (query rows), layout ("anchor": the last-token slot of a
    # bf16 [pages, 32, 512] k|z plane; "dense": a [pages, 4, 256] BF16 region
    # plane), table ("per_row" with `slots` table rows > requests, or "shared":
    # one row), requests as (first position, rows) segments, num_columns,
    # pool_pages_spare (unmapped pool pages beyond those the requests map; the
    # pool's highest page is always one a request maps).
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode dp: 128 rows x 4 groups, 1152 columns, positions 0..9215",
            spec=_spec(
                groups=4,
                layout="anchor",
                table="per_row",
                slots=160,
                decode_positions="ragged",
                rows=128,
                num_columns=_DECODE_COLUMNS,
                table_pages=_TABLE_PAGES,
                pool_pages_spare=512,
            ),
        ),
        Cell(
            why="decode tp4: 128 rows x 1 group, 1152 columns",
            spec=_spec(
                groups=1,
                layout="anchor",
                table="per_row",
                slots=160,
                decode_positions="ragged",
                rows=128,
                num_columns=_DECODE_COLUMNS,
                table_pages=_TABLE_PAGES,
                pool_pages_spare=512,
            ),
        ),
        Cell(
            why="decode dp: 1 row at position 9215, all 1152 regions visible",
            spec=_spec(
                groups=4,
                layout="anchor",
                table="per_row",
                slots=8,
                segments=((9215, 1),),
                num_columns=_DECODE_COLUMNS,
                table_pages=_TABLE_PAGES,
                pool_pages_spare=64,
            ),
        ),
        Cell(
            why="decode dp on a dense BF16 region plane, 64 rows",
            spec=_spec(
                groups=4,
                layout="dense",
                table="per_row",
                slots=96,
                decode_positions="ragged",
                rows=64,
                num_columns=_DECODE_COLUMNS,
                table_pages=_TABLE_PAGES,
                pool_pages_spare=256,
            ),
        ),
        Cell(
            why="prefill dp: 8192-row chunk at past 1024, shared one-row table",
            spec=_spec(
                groups=4,
                layout="anchor",
                table="shared",
                segments=((1024, 8192),),
                num_columns=_DECODE_COLUMNS,
                table_pages=_TABLE_PAGES,
                pool_pages_spare=64,
            ),
        ),
        Cell(
            why="prefill tp4: 8192 rows from 0, 1023 columns (last position // 8)",
            spec=_spec(
                groups=1,
                layout="anchor",
                table="shared",
                segments=((0, 8192),),
                num_columns=1023,
                table_pages=256,
                pool_pages_spare=64,
            ),
        ),
        Cell(
            why="chunked prefill dp: 512-row chunk at past 8192, 1087 columns",
            spec=_spec(
                groups=4,
                layout="anchor",
                table="shared",
                segments=((8192, 512),),
                num_columns=1087,
                table_pages=_TABLE_PAGES,
                pool_pages_spare=64,
            ),
        ),
        Cell(
            why="per-row tables, 3 requests x 200 rows: 600 rows in 3 gather chunks",
            spec=_spec(
                groups=4,
                layout="anchor",
                table="per_row",
                slots=12,
                segments=((3000, 200), (7, 200), (8900, 200)),
                num_columns=_DECODE_COLUMNS,
                table_pages=_TABLE_PAGES,
                pool_pages_spare=64,
            ),
        ),
        Cell(
            why="dense tp4 decode: 1 row at 9215, 1 group, 1152 columns",
            spec=_spec(
                groups=1,
                layout="dense",
                table="per_row",
                slots=8,
                segments=((9215, 1),),
                num_columns=_DECODE_COLUMNS,
                table_pages=_TABLE_PAGES,
                pool_pages_spare=64,
            ),
        ),
        Cell(
            why="dense tp4 decode: 24 ragged rows, 1 group, 1152 columns",
            spec=_spec(
                groups=1,
                layout="dense",
                table="per_row",
                slots=40,
                decode_positions="ragged",
                rows=24,
                num_columns=_DECODE_COLUMNS,
                table_pages=_TABLE_PAGES,
                pool_pages_spare=256,
            ),
        ),
        Cell(
            why="dense tp4 decode: 128 ragged rows, 1 group, 1152 columns",
            spec=_spec(
                groups=1,
                layout="dense",
                table="per_row",
                slots=160,
                decode_positions="ragged",
                rows=128,
                num_columns=_DECODE_COLUMNS,
                table_pages=_TABLE_PAGES,
                pool_pages_spare=512,
            ),
        ),
        Cell(
            why="dense dp decode: 1 row at 9215, 4 groups, 1152 columns",
            spec=_spec(
                groups=4,
                layout="dense",
                table="per_row",
                slots=8,
                segments=((9215, 1),),
                num_columns=_DECODE_COLUMNS,
                table_pages=_TABLE_PAGES,
                pool_pages_spare=64,
            ),
        ),
        Cell(
            why="dense dp decode: 128 ragged rows, 4 groups, 1152 columns",
            spec=_spec(
                groups=4,
                layout="dense",
                table="per_row",
                slots=160,
                decode_positions="ragged",
                rows=128,
                num_columns=_DECODE_COLUMNS,
                table_pages=_TABLE_PAGES,
                pool_pages_spare=512,
            ),
        ),
        Cell(
            why="dense tp4 prefill: 512 rows from 0, shared table, 63 columns",
            spec=_spec(
                groups=1,
                layout="dense",
                table="shared",
                segments=((0, 512),),
                num_columns=63,
                table_pages=16,
                pool_pages_spare=64,
            ),
        ),
        Cell(
            why="dense tp4 prefill: 8192 rows from 0, shared table, 1023 columns",
            spec=_spec(
                groups=1,
                layout="dense",
                table="shared",
                segments=((0, 8192),),
                num_columns=1023,
                table_pages=256,
                pool_pages_spare=64,
            ),
        ),
        Cell(
            why="dense tp4 chunked prefill: 512 rows at past 8192, 1087 columns",
            spec=_spec(
                groups=1,
                layout="dense",
                table="shared",
                segments=((8192, 512),),
                num_columns=1087,
                table_pages=_TABLE_PAGES,
                pool_pages_spare=64,
            ),
        ),
        Cell(
            why="dense tp4 prefill: 4966 rows at past 1135, shared table, 762 columns",
            spec=_spec(
                groups=1,
                layout="dense",
                table="shared",
                segments=((1135, 4966),),
                num_columns=762,
                table_pages=191,
                pool_pages_spare=64,
            ),
        ),
        Cell(
            why="dense dp prefill: 8192 rows at past 1024, shared table, 1152 columns",
            spec=_spec(
                groups=4,
                layout="dense",
                table="shared",
                segments=((1024, 8192),),
                num_columns=_DECODE_COLUMNS,
                table_pages=_TABLE_PAGES,
                pool_pages_spare=64,
            ),
        ),
        Cell(
            why="dense dp prefill: 512 rows from 0, shared table, 63 columns",
            spec=_spec(
                groups=4,
                layout="dense",
                table="shared",
                segments=((0, 512),),
                num_columns=63,
                table_pages=16,
                pool_pages_spare=64,
            ),
        ),
        Cell(
            why="dense tp4 decode on the measured pool: 84979 pages, last page mapped",
            spec=_spec(
                groups=1,
                layout="dense",
                table="per_row",
                slots=8,
                segments=((9215, 1),),
                num_columns=_DECODE_COLUMNS,
                table_pages=_TABLE_PAGES,
                pool_pages_spare=84691,
            ),
        ),
    )

    note = """
    Metadata consumed: none -- every input is an argument. What a caller passes:
    `q` the indexer's normed and roped `[T, H, 256]` query heads (bf16; any
    strides, e.g. a head view of the q|k|z|w projection), `weights` `[T, H]` the
    per-head weights already multiplied by 0.5 (fp32), `positions` each row's
    absolute position (the token being processed), `block_table` the index
    plane's page table (int32, -1 past each sequence) and `request_indices` the
    table row of each query row. Heads `g*Hg .. g*Hg+Hg-1` form group `g`.

    Preconditions (not checked, data-dependent): every table entry a row's
    visible regions reach is a valid page of `summary_cache` (an entry past the
    pool is an out-of-range gather and a device-side assert; -1 entries are
    clamped to page 0 and only ever feed masked columns); the summaries of every
    visible region were stored; `positions[t] // region_size <= num_columns`
    -- a row whose history is wider than the output loses its regions past
    `num_columns` silently (`test_history_wider_than_the_output_is_truncated`
    pins it). The op raises `ValueError` on every shape mismatch it can see
    (heads not divisible by `num_groups`, weights/positions/request_indices not
    one entry per row, summary width != q's, a per-row table with fewer than
    `num_columns / R` pages), so `is_valid` adds nothing.

    Only completed regions are visible. Columns outside the row's history
    receive negative infinity. A zero-row call returns an empty tensor.
    """

    def __call__(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        summary_cache: torch.Tensor,
        block_table: torch.Tensor,
        request_indices: torch.Tensor,
        positions: torch.Tensor,
        num_groups: int,
        region_size: int,
        num_columns: int,
    ) -> torch.Tensor:
        rows, heads, dim = q.shape
        _, regions_per_page, summary_dim = summary_cache.shape
        if q.dtype != torch.bfloat16 or summary_cache.dtype != torch.bfloat16:
            raise ValueError("CSA queries and region summaries must be BF16")
        if heads % num_groups:
            raise ValueError(f"{heads} q heads do not split into {num_groups} groups")
        if weights.shape != (rows, heads):
            raise ValueError(f"weights must be [{rows}, {heads}], got {tuple(weights.shape)}")
        if positions.shape != (rows,) or request_indices.shape != (rows,):
            raise ValueError("positions and request_indices need one entry per row")
        if summary_dim != dim:
            raise ValueError(f"summary width {summary_dim} != q head dim {dim}")
        table_pages = -(-num_columns // regions_per_page)
        if block_table.dim() != 2 or block_table.shape[1] < table_pages:
            raise ValueError(
                f"block_table must be [rows, >= {table_pages}] for {num_columns} columns "
                f"at {regions_per_page} regions per page, got {tuple(block_table.shape)}"
            )
        per_group = heads // num_groups
        if (
            q.is_cuda
            and q.stride(2) == 1
            and summary_cache.stride(2) == 1
            and block_table.stride(1) == 1
            and positions.is_contiguous()
            and request_indices.is_contiguous()
            and dim >= 16
            and (dim & (dim - 1)) == 0
        ):
            from ...kernels.step5_csa_index_scores_cute import (
                cute_csa_index_scores,
                should_use_cute_csa_index_scores,
            )

            if should_use_cute_csa_index_scores(
                q,
                weights,
                summary_cache,
                block_table,
                request_indices,
                positions,
                num_groups,
                num_columns,
            ):
                return cute_csa_index_scores(
                    q,
                    weights,
                    summary_cache,
                    block_table,
                    request_indices,
                    positions,
                    num_groups=num_groups,
                    region_size=region_size,
                    num_columns=num_columns,
                    fill_oob=True,
                )
            return triton_csa_index_scores(
                q,
                weights,
                summary_cache,
                block_table,
                request_indices,
                positions,
                num_groups=num_groups,
                region_size=region_size,
                num_columns=num_columns,
                fill_oob=True,
            )
        out = torch.zeros(num_groups, rows, num_columns, dtype=torch.float32, device=q.device)
        if rows == 0 or num_columns == 0:
            return out.view(num_groups * rows, num_columns)

        columns = torch.arange(num_columns, device=q.device)
        physical = block_table[:, :table_pages].long()[:, columns // regions_per_page]
        physical = physical.clamp_min(0)
        in_page = columns % regions_per_page
        queries = q.reshape(rows, num_groups, per_group, dim)
        w = weights.float().reshape(rows, num_groups, per_group)

        if block_table.shape[0] == 1:
            keys = summary_cache[physical[0], in_page]
            keys = keys.t()
            for h in range(per_group):
                dots = torch.mm(
                    queries[:, :, h].reshape(rows * num_groups, dim), keys, out_dtype=torch.float32
                ).view(rows, num_groups, num_columns)
                out += (torch.relu(dots) * w[:, :, h, None]).transpose(0, 1)
        else:
            chunk = max(1, _GATHER_ELEMENTS // (num_columns * dim))
            requests = request_indices.long()
            for lo in range(0, rows, chunk):
                hi = min(lo + chunk, rows)
                keys = summary_cache[physical[requests[lo:hi]], in_page]
                keys = keys.transpose(1, 2)
                for h in range(per_group):
                    dots = torch.bmm(queries[lo:hi, :, h], keys, out_dtype=torch.float32)
                    out[:, lo:hi] += (torch.relu(dots) * w[lo:hi, :, h, None]).transpose(0, 1)

        bound = torch.div(positions.long(), region_size, rounding_mode="floor")
        hidden = columns[None, :] >= bound[:, None]
        out.masked_fill_(hidden[None], float("-inf"))
        return out.view(num_groups * rows, num_columns)

    def reference(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        summary_cache: torch.Tensor,
        block_table: torch.Tensor,
        request_indices: torch.Tensor,
        positions: torch.Tensor,
        num_groups: int,
        region_size: int,
        num_columns: int,
    ) -> torch.Tensor:
        """fp32 scores accumulated in float64 and rounded once; `-inf` past each
        row's bound.

        Walks the table page by page (a page's `R` summaries are its regions
        `p*R .. p*R+R-1`) rather than by column, and scores one table row's
        query rows at a time, so neither the column-to-page arithmetic nor the
        per-row gather of `__call__` is shared. Float64 makes every product and
        every partial sum exact or within 2^-53 relative, so this side's error is
        far below one fp32 ulp of the result.
        """
        rows, heads, dim = q.shape
        per_group = heads // num_groups
        regions_per_page = summary_cache.shape[1]
        table_pages = -(-num_columns // regions_per_page)
        shared = block_table.shape[0] == 1
        table_rows = (
            torch.zeros(rows, dtype=torch.long, device=q.device)
            if shared
            else request_indices.long()
        )
        queries = q.double().reshape(rows, num_groups, per_group, dim)
        w = weights.double().reshape(rows, num_groups, per_group)
        scores = torch.zeros(rows, num_groups, num_columns, dtype=torch.float64, device=q.device)
        for row in torch.unique(table_rows).tolist():
            members = (table_rows == row).nonzero().squeeze(1)
            page_ids = block_table[row, :table_pages].long().clamp_min(0)
            logical = summary_cache[page_ids].reshape(table_pages * regions_per_page, dim)
            keys = logical[:num_columns].double()
            dots = torch.einsum("tghd,cd->tghc", queries[members], keys)
            scores[members] = (torch.relu(dots) * w[members][..., None]).sum(dim=2)
        bound = positions.long() // region_size
        visible = torch.arange(num_columns, device=q.device)[None, :] < bound[:, None]
        scores = scores.float().masked_fill(~visible[:, None, :], float("-inf"))
        return scores.transpose(0, 1).reshape(num_groups * rows, num_columns)


csa_index_scores = CsaIndexScores()
