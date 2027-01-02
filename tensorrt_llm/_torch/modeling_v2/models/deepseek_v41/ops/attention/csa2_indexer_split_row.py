# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine's large-batch decode Top-K: block selection over split-row logits, grouped consumer top-k.

Two entries wrapping the engine's CSA2 decode-indexer kernels, and the engine's own dispatch rules for them:

- `csa2_block_select`: the engine's `block_select_`: exact top-k of a decode batch's logits from the split-row
  kernel's 32-column maxima in one launch, and for the candidate source also its candidate publication (replaces
  mask + top-k + finalize and the candidate block maxima + block top-k + expansion).
- `csa2_sparse_logits_topk`: the engine's `sparse_logits_topk_`: a candidate consumer's top-k of its bf16 sparse
  logits ranking 8-column groups first, mapped to positions.

`csa2_indexer_topk_decode` drives both. The rules are the engine's: `split_row_heads` and `block_select_rows` call
`csa2.metadata.split_row_logits_heads` / `block_select_batch`, `consumer_block_topk` restates
`CSA2Indexer._consumer_block_topk`; the tests use the engine's functions as their oracle.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

_NATIVE = 64  # rows of a native index page
# the engine's `indexer._CONSUMER_BLOCK_TOPK_MIN_ROWS`: candidate consumers rank 8-column groups above this many rows
CONSUMER_BLOCK_TOPK_MIN_ROWS = 64


def split_row_heads(
    next_n: int,
    heads: int,
    requests: int,
    width: int,
    top_k: int,
    publish_k: int,
    device: torch.device,
) -> int:
    """The engine's `split_row_logits_heads`: heads per query row when a decode batch of `requests` requests of
    `next_n` rows runs split-row logits over `width` columns, else 0 (six rows per request from four requests, four
    rows where the batch block-selects). `publish_k` is the candidate source's block count when the index owner is
    the candidate source, else 0: the engine decides per owner, and the only layer of that owner which scores paged
    logits is the source itself (the later ones consume its candidates)."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import split_row_logits_heads

    return split_row_logits_heads(next_n, heads, requests, width, top_k, publish_k, device)


def block_select_rows(
    rows: int, width: int, top_k: int, publish_k: int, device: torch.device
) -> bool:
    """The engine's `block_select_batch`: whether a split-row decode batch of `rows` rows over `width` columns selects
    with `csa2_block_select` (`CSA2Indexer._block_select_applies`, whose prior and GVR-emission terms hold in these
    targets: no previous-step Top-K); `publish_k` is the candidate source's block count, else 0."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import block_select_batch

    return block_select_batch(rows, width, top_k, publish_k, device)


def consumer_block_topk(scores: torch.Tensor, top_k: int) -> bool:
    """The engine's `CSA2Indexer._consumer_block_topk`: whether a candidate consumer's decode batch of bf16 sparse
    logits selects with `csa2_sparse_logits_topk`, also on SM107 (the other exact select: same picks, slower)."""
    from tensorrt_llm._torch.attention.kernels.blackwell.paged_mqa_logits.sparse_logits_topk_dsl import (
        sparse_logits_topk_supported,
    )
    from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter

    if scores.shape[0] <= CONSUMER_BLOCK_TOPK_MIN_ROWS:
        return False
    if not (is_blackwell_datacenter() or get_sm_version() == 107):
        return False
    return sparse_logits_topk_supported(scores, top_k)


class Csa2BlockSelect(OpWrapper):
    """Per row the `top_k` largest logits among its columns below `visible` on a backed page (`valid` per 64
    columns), as ascending columns then `-1`; ties lowest column first. `block_max` holds the maxima of every 32
    columns below the row's visible length (-inf past it), as the split-row logits kernel writes them. With
    `publication=(positions [n, cw], block_ids [n, cw // 8], counts [n])` int32 also the candidate source's
    publication of its `publish_blocks` best 8-column blocks (the newest visible block pinned), in
    `publish_candidates`' format (every column written). Returns the picks `[n, top_k]` int32."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="dep8 c7000 FULL layer: 1280 rows, ratio 2 width, 512 picks, unmapped pages",
            spec=dict(rows=1280, width=498304, publish=0),
        ),
        Cell(
            why="Native-only FULL selection at 786,440 columns",
            spec=dict(rows=256, width=786440, publish=0),
        ),
        Cell(
            why="dep8 candidate source: 160 rows, 512 picks, 2048 published blocks",
            spec=dict(rows=160, width=20000, publish=2048),
        ),
        Cell(
            why="dep8 c7000 candidate source: 1280 rows, ratio 1 width, 2048 published blocks",
            spec=dict(rows=1280, width=996600, publish=2048),
        ),
        Cell(
            why="CuTe fallback on a wide candidate source: 160 rows, 2048 published blocks",
            spec=dict(rows=160, width=996600, publish=2048),
        ),
        Cell(
            why="SM107 dep16 decode (K4B): 51 requests x 5 rows, ratio 1 (128-column pages), 512 picks",
            spec=dict(rows=255, width=74560, publish=0, k4=True, ratio=1),
        ),
        Cell(
            why="SM107 K4B, ratio 2 (64-column pages): 53 requests x 5 rows, 512 picks",
            spec=dict(rows=265, width=77184, publish=0, k4=True, ratio=2),
        ),
        Cell(
            why="SM107 K4B candidate source, ratio 1: 53 requests x 5 rows, 2048 published blocks",
            spec=dict(rows=265, width=92184, publish=2048, k4=True, ratio=1),
        ),
        Cell(
            why="SM107 K4B candidate source, ratio 2: 51 requests x 5 rows, 2048 published blocks",
            spec=dict(rows=255, width=89560, publish=2048, k4=True, ratio=2),
        ),
    )
    note = """
    The selection is exact (lowest-column ties), so the picks are compared bit for bit with the masked dense
    top-k. The publication is gated against `publish_candidates` over the same logits: equal counts and the same
    position sets (the test draws logits without ties at the block maxima). The K4B cells are the SM107 dep16
    decode's shapes and run there; the others run on SM103.
    """

    def __call__(
        self,
        logits: torch.Tensor,
        block_max: torch.Tensor,
        valid: torch.Tensor,
        visible: torch.Tensor,
        top_k: int,
        publication: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        publish_blocks: int = 0,
    ) -> torch.Tensor:
        from tensorrt_llm._torch.attention.backends.sparse.csa2.block_select import block_select_

        out = torch.empty(logits.shape[0], top_k, dtype=torch.int32, device=logits.device)
        return block_select_(
            logits,
            block_max,
            valid,
            visible,
            out,
            publication=publication,
            publish_blocks=publish_blocks,
        )

    def reference(
        self,
        logits: torch.Tensor,
        block_max: torch.Tensor,
        valid: torch.Tensor,
        visible: torch.Tensor,
        top_k: int,
        publication: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        publish_blocks: int = 0,
    ) -> torch.Tensor:
        """Mask, stable descending sort (lowest column first among equals), first `top_k`, ascending, -1 padded.
        The publication is not modelled (see `note`)."""
        width = logits.shape[1]
        cols = torch.arange(width, device=logits.device)
        ok = (cols < visible.long().unsqueeze(-1)) & valid[:, cols // _NATIVE]
        score = logits.masked_fill(~ok, float("-inf"))
        order = torch.sort(score, dim=-1, descending=True, stable=True).indices[:, :top_k]
        keep = torch.gather(ok, 1, order)
        big = torch.iinfo(torch.int32).max
        s = torch.where(keep, order, big).sort(dim=-1).values
        return torch.where(s == big, -1, s).to(torch.int32)

    def is_valid(
        self,
        logits: torch.Tensor,
        block_max: torch.Tensor,
        valid: torch.Tensor,
        visible: torch.Tensor,
        top_k: int,
        publication: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        publish_blocks: int = 0,
    ) -> None:
        from tensorrt_llm._torch.attention.backends.sparse.csa2.block_select import (
            block_select_backend,
        )

        rows, width = logits.shape
        publish_k = publish_blocks if publication is not None else 0
        assert block_select_backend(rows, width, top_k, publish_k, logits.device) is not None, (
            "unsupported CSA2 BlockSelect shape or selection size"
        )
        assert logits.dtype == torch.float32 and logits.stride(1) == 1
        assert (
            block_max.dtype == torch.float32
            and block_max.shape[1] >= -(-logits.shape[1] // 256) * 8
        )
        assert valid.dtype == torch.bool and valid.shape[1] >= -(-logits.shape[1] // _NATIVE)
        assert visible.dtype == torch.int32 and visible.shape == (logits.shape[0],)
        if publication is not None:
            assert len(publication) == 3 and publication[0].shape[1] % 32 == 0, (
                "publication is the (positions, block_ids, counts) of `publish_candidates`' width"
            )


class Csa2SparseLogitsTopk(OpWrapper):
    """Per row the `top_k` largest of its leading `counts` bf16 `scores` (ties lowest column first), as
    `positions[row, column]` in increasing column order, `-1` padding last: a candidate consumer's picks from its
    sparse logits (`positions` the source's published positions). Returns `[n, top_k]` int32."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="dep8 consumer: 160 rows of 16384 candidate columns",
            spec=dict(rows=160, width=16384),
        ),
        Cell(
            why="dep32 consumer: 150 rows, short rows", spec=dict(rows=150, width=16384, short=True)
        ),
        Cell(why="dep8 c7000 consumer: 1280 rows", spec=dict(rows=1280, width=16384)),
        Cell(
            why="SM107 grouped top-k above 64 rows: 65 rows, scores tied on a coarse grid",
            spec=dict(rows=65, width=16384, ties=True),
        ),
        Cell(
            why="SM107 dep16 consumer (51 requests x 5 rows): 255 rows, short rows, tied scores",
            spec=dict(rows=255, width=16384, short=True, ties=True),
        ),
        Cell(
            why="SM107 1020 rows (204 requests x 5), tied scores",
            spec=dict(rows=1020, width=16384, ties=True),
        ),
        Cell(
            why="SM107 grouped top-k at 65 rows, short rows, tied scores",
            spec=dict(rows=65, width=16384, short=True, ties=True),
        ),
        Cell(
            why="SM107 dep16 consumer: 255 rows of full candidate counts, tied scores",
            spec=dict(rows=255, width=16384, ties=True),
        ),
        Cell(
            why="SM107 1020 rows, short rows, tied scores",
            spec=dict(rows=1020, width=16384, short=True, ties=True),
        ),
    )
    note = "Exact selection (bf16 ties lowest column first): compared bit for bit with a stable dense sort."

    def __call__(
        self, scores: torch.Tensor, counts: torch.Tensor, positions: torch.Tensor, top_k: int
    ) -> torch.Tensor:
        from tensorrt_llm._torch.attention.kernels.blackwell.paged_mqa_logits.sparse_logits_topk_dsl import (
            sparse_logits_topk_,
        )
        from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

        out = torch.empty(scores.shape[0], top_k, dtype=torch.int32, device=scores.device)
        return sparse_logits_topk_(scores, counts, positions, out, pdl=get_env_enable_pdl())

    def reference(
        self, scores: torch.Tensor, counts: torch.Tensor, positions: torch.Tensor, top_k: int
    ) -> torch.Tensor:
        """Columns past `counts` score -inf; stable descending sort; map the first `top_k` live columns."""
        width = scores.shape[1]
        cols = torch.arange(width, device=scores.device)
        ok = cols < counts.long().unsqueeze(-1)
        s = scores.float().masked_fill(~ok, float("-inf"))
        order = torch.sort(s, dim=-1, descending=True, stable=True).indices[:, :top_k]
        picked = torch.where(
            torch.gather(ok, 1, order), torch.gather(positions[:, :width].long(), 1, order), -1
        )
        big = torch.iinfo(torch.int64).max
        o = torch.where(picked >= 0, picked, big).sort(dim=-1).values
        return torch.where(o == big, -1, o).to(torch.int32)

    def is_valid(
        self, scores: torch.Tensor, counts: torch.Tensor, positions: torch.Tensor, top_k: int
    ) -> None:
        from tensorrt_llm._torch.attention.kernels.blackwell.paged_mqa_logits.sparse_logits_topk_dsl import (
            sparse_logits_topk_supported,
        )

        assert sparse_logits_topk_supported(scores, top_k), (
            "bf16 rows of a multiple of 2048 columns, top_k % 256 == 0"
        )
        assert (
            counts.dtype == torch.int32
            and counts.is_contiguous()
            and counts.numel() == scores.shape[0]
        )
        assert positions.dtype == torch.int32 and positions.shape[0] == scores.shape[0]
        assert positions.shape[1] >= scores.shape[1] and positions.stride(1) == 1


csa2_block_select = Csa2BlockSelect()
csa2_sparse_logits_topk = Csa2SparseLogitsTopk()
