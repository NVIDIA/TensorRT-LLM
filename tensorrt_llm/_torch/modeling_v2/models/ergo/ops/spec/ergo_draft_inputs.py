# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One launch for a decode step's drafter inputs and one for its paged block indices."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

from ...speculative.ergo_draft_book import dflash_paged_prelude_batched, gen_prepare_batched

# The decode graphs of TP8 and DP16 generation workers hold 1-16 requests per rank.
_BATCHES = range(1, 17)


def _input_cells() -> tuple[Cell, ...]:
    cells = [
        Cell(
            why=f"{batch} request(s), {'the trained mask row' if batch % 2 else 'the mask token'}",
            spec={"batch": batch, "trained": batch % 2 == 1},
        )
        for batch in _BATCHES
    ]
    cells += [
        Cell(
            why="a mask token outside the embedding table reads a zero row",
            spec={"batch": 3, "trained": False, "mask_outside": True},
        ),
        Cell(
            why="requests at the context limit cap their query positions",
            spec={"batch": 5, "trained": True, "at_limit": True},
        ),
        Cell(
            why="graph padding requests share the dummy slot",
            spec={"batch": 8, "trained": True, "padding": 3},
        ),
        Cell(
            why="accepted-token rows with a stride wider than the block",
            spec={"batch": 4, "trained": False, "wide_rows": True},
        ),
    ]
    return tuple(cells)


class ErgoDraftInputs(OpWrapper):
    """The drafter's step inputs for 1-16 requests as prepare_1st_drafter_inputs' stock lines make
    them: anchors, query and context positions and the noise block; None for another layout."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = _input_cells()
    note = "Integer arithmetic and copies; FP32 rows round to BF16 as the embedding rounds them."

    def __call__(
        self,
        embedding: torch.nn.Module,
        accepted: torch.Tensor,
        counts: torch.Tensor,
        slots: torch.Tensor,
        lengths: torch.Tensor,
        max_ctx: int,
        mask_id: int,
        trained: torch.Tensor | None,
        block: int,
        tokens_per_request: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        out = gen_prepare_batched(
            embedding,
            accepted,
            counts,
            slots,
            lengths,
            max_ctx,
            mask_id,
            trained,
            block,
            tokens_per_request,
        )
        if out is not None:
            logger.info_once(
                "Drafter inputs of up to 16 requests were built in one launch",
                key="ergo_draft_inputs",
            )
        return out

    def reference(
        self,
        embedding: torch.nn.Module,
        accepted: torch.Tensor,
        counts: torch.Tensor,
        slots: torch.Tensor,
        lengths: torch.Tensor,
        max_ctx: int,
        mask_id: int,
        trained: torch.Tensor | None,
        block: int,
        tokens_per_request: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The stock lines, with the noise block of ``dflash_noise_block_embedding``."""
        device = accepted.device
        bonus = accepted.gather(1, (counts - 1).clamp_min(0).long().unsqueeze(1)).squeeze(1).long()
        start = lengths[slots]
        query = (start + counts.long()).clamp(max=max_ctx).unsqueeze(1) + torch.arange(
            block, dtype=torch.long, device=device
        )
        context = start.unsqueeze(1) + torch.arange(
            tokens_per_request, dtype=torch.long, device=device
        )
        mask = torch.full((1,), mask_id, dtype=torch.long, device=device)
        rows = embedding(torch.cat([bonus, mask]))
        mask_row = rows[-1] if trained is None else trained
        noise = mask_row.expand(bonus.shape[0], block, -1).clone()
        noise[:, 0] = rows[:-1]
        return bonus, query, context, noise

    def is_valid(
        self,
        embedding: torch.nn.Module,
        accepted: torch.Tensor,
        counts: torch.Tensor,
        slots: torch.Tensor,
        lengths: torch.Tensor,
        max_ctx: int,
        mask_id: int,
        trained: torch.Tensor | None,
        block: int,
        tokens_per_request: int,
    ) -> None:
        """The kernel rounds the FP32 table rows to BF16 and reads zeros outside the table, which
        must be what ``embedding`` returns."""
        table = embedding.weight
        rows = embedding(torch.tensor([0, table.shape[0]], device=table.device))
        assert rows.dtype == torch.bfloat16, "the embedding returns BF16 rows"
        assert torch.equal(rows[0], table[0].to(torch.bfloat16)), "rows are the table's, rounded"
        assert not rows[1].any(), "an id outside the table reads a zero row"


def _index_cells() -> tuple[Cell, ...]:
    cells = [Cell(why=f"{batch} request(s)", spec={"batch": batch}) for batch in _BATCHES]
    cells += [
        Cell(why="int32 lengths, rows and positions", spec={"batch": 6, "int32": True}),
        Cell(
            why="lengths on and next to page boundaries",
            spec={"batch": 8, "lengths": (0, 24, 25, 31, 32, 33, 1023, 4096)},
        ),
    ]
    return tuple(cells)


class ErgoDraftPagedIndices(OpWrapper):
    """The int32 tensors of dflash_paged_indices for 1-16 requests in blocks of eight on 32-token
    pages; None for another layout."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = _index_cells()
    note = "Integer arithmetic, exact."

    def __call__(
        self,
        num_ctx: torch.Tensor,
        batch_idx: torch.Tensor,
        query_positions: torch.Tensor,
        block_size: int,
        pages_per_slot: int,
        page_size: int,
    ) -> tuple[torch.Tensor, ...] | None:
        out = dflash_paged_prelude_batched(
            num_ctx, batch_idx, query_positions, block_size, pages_per_slot, page_size
        )
        if out is not None:
            logger.info_once(
                "Paged drafter indices of up to 16 requests were built in one launch",
                key="ergo_draft_paged_indices",
            )
        return out

    def reference(
        self,
        num_ctx: torch.Tensor,
        batch_idx: torch.Tensor,
        query_positions: torch.Tensor,
        block_size: int,
        pages_per_slot: int,
        page_size: int,
    ) -> tuple[torch.Tensor, ...]:
        """``dflash_paged_indices`` with the drafter's block offsets ``0..block_size - 1``."""
        device = query_positions.device
        lengths = num_ctx.to(torch.int32)
        after = lengths + block_size
        indptr = torch.arange(
            0,
            (query_positions.shape[0] + 1) * pages_per_slot,
            pages_per_slot,
            dtype=torch.int32,
            device=device,
        )
        offsets = torch.arange(block_size, dtype=torch.int32, device=device)
        return (
            lengths,
            batch_idx.to(torch.int32),
            after,
            indptr,
            ((after - 1) % page_size) + 1,
            (lengths.view(-1, 1) + offsets).reshape(-1).contiguous(),
            query_positions.reshape(-1).to(torch.int32),
        )

    def is_valid(
        self,
        num_ctx: torch.Tensor,
        batch_idx: torch.Tensor,
        query_positions: torch.Tensor,
        block_size: int,
        pages_per_slot: int,
        page_size: int,
    ) -> None:
        """The kernel's remainder truncates where torch's floors, so no length is negative."""
        assert bool((num_ctx >= 0).all()), "context lengths are not negative"


ergo_draft_inputs = ErgoDraftInputs()
ergo_draft_paged_indices = ErgoDraftPagedIndices()
