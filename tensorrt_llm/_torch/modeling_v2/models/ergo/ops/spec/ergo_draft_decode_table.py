# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expand the drafter's shared page table once per step for its five native GQA decode layers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

from ...speculative import DEP16_MAX_BATCH

if TYPE_CHECKING:
    from tensorrt_llm._torch.speculative.dflash_attention import DFlashTrtllmGenOps


def _cells() -> tuple[Cell, ...]:
    cells = [
        Cell(
            why="TP16: one request, four query heads on one KV head",
            spec={"batch": 1, "heads": 4, "kv_heads": 1},
        )
    ]
    cells += [
        Cell(
            why=f"TP8: {batch} request(s), eight query heads on one KV head",
            spec={"batch": batch, "heads": 8, "kv_heads": 1},
        )
        for batch in range(1, DEP16_MAX_BATCH + 1)
    ]
    cells += [
        Cell(
            why=f"DEP16: {batch} request(s) per rank, 64 query heads on eight KV heads",
            spec={"batch": batch, "heads": 64, "kv_heads": 8},
        )
        for batch in (1, 6, 12, DEP16_MAX_BATCH)
    ]
    cells.append(
        Cell(
            why="TP8: ten requests over layer pools with different page counts",
            spec={"batch": 10, "heads": 8, "kv_heads": 1, "ragged_pools": True},
        )
    )
    return tuple(cells)


class ErgoDraftDecodeTable(OpWrapper):
    """The K/V page table that each native GQA decode layer of the drafter would expand from the
    shared ``table``, made once per step; ``table`` itself for a layout the layers do not share."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = _cells()
    note = "Integer arithmetic, exact. A step's first windowed layer makes it; all five read it."

    def __call__(
        self,
        ops: DFlashTrtllmGenOps,
        query: torch.Tensor,
        pools: list[torch.Tensor] | tuple[torch.Tensor, ...],
        table: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen_prepared_decode import (
            _expand_shared_gqa_block_table,
            _gqa_pool_layout,
            trtllm_gen_batch_decode_with_kv_cache,
        )
        from tensorrt_llm._torch.attention.backends.fmha.utils import pdl_wait_barrier

        batch = lengths.numel()
        if batch == 1 and query.shape == (8, 4, 128):
            heads = 1
        elif 1 <= batch <= DEP16_MAX_BATCH and query.shape == (8 * batch, 8, 128):
            heads = 1
        elif 1 <= batch <= DEP16_MAX_BATCH and query.shape == (8 * batch, 64, 128):
            heads = 8
        else:
            return table
        if (
            ops.batch_decode_with_kv_cache is not trtllm_gen_batch_decode_with_kv_cache
            or query.dtype != torch.bfloat16
            or not isinstance(pools, (list, tuple))
            or len(pools) != 5
            or table.ndim != 2
            or table.shape[0] != batch
            or not table.shape[1]
            or lengths.shape != (batch,)
            or any(
                t.device != query.device or t.dtype != torch.int32 or not t.is_contiguous()
                for t in (table, lengths)
            )
        ):
            return table
        # Pool views may have different page counts and base pointers. The subpage strides must match.
        layout = None
        for pool in pools:
            if pool.shape[1:] != (2, heads, 32, 128) or not pool.is_contiguous():
                return table
            try:
                current = _gqa_pool_layout(query, pool)[1:]
            except ValueError:
                return table
            if layout is not None and current != layout:
                return table
            layout = current
        assert layout is not None
        expanded = _expand_shared_gqa_block_table(table, layout[-2], layout[-1])
        pdl_wait_barrier(expanded)
        logger.info_once(
            "Draft layers share one expanded page table per step", key="ergo_draft_decode_table"
        )
        return expanded

    def reference(
        self,
        ops: DFlashTrtllmGenOps,
        query: torch.Tensor,
        pools: list[torch.Tensor] | tuple[torch.Tensor, ...],
        table: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Page ``p`` maps to K sub-page ``p * m`` and V sub-page ``p * m + v``, from the first pool's
        strides (``ops``, ``query`` and ``lengths`` are not read)."""
        keys, values = pools[0][:, 0], pools[0][:, 1]
        sub = keys[0].numel()
        multiple = keys.stride(0) // sub
        offset = (values.data_ptr() - keys.data_ptr()) // keys.element_size() // sub
        pages = table.to(torch.int32) * multiple
        return torch.stack((pages, pages + offset), dim=1)


ergo_draft_decode_table = ErgoDraftDecodeTable()
