# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expand the drafter's shared page table once per step for its five native GQA decode layers."""

from __future__ import annotations

import weakref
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


def _kv_heads(query: torch.Tensor, batch: int) -> int | None:
    """KV heads per rank of a TP16, TP8 or attention-DP drafter step's query, else None."""
    if batch == 1 and query.shape == (8, 4, 128):
        return 1
    if 1 <= batch <= DEP16_MAX_BATCH and query.shape == (8 * batch, 8, 128):
        return 1
    if 1 <= batch <= DEP16_MAX_BATCH and query.shape == (8 * batch, 64, 128):
        return 8
    return None


def _shared_layout_error(
    ops: DFlashTrtllmGenOps,
    query: torch.Tensor,
    pools: list[torch.Tensor] | tuple[torch.Tensor, ...],
    table: torch.Tensor,
    lengths: torch.Tensor,
) -> str | None:
    """Why the drafter's five layers cannot read one expanded table, or None when they can."""
    from tensorrt_llm._torch.attention.backends.fmha.trtllm_gen_prepared_decode import (
        _gqa_pool_layout,
        trtllm_gen_batch_decode_with_kv_cache,
    )

    if ops.batch_decode_with_kv_cache is not trtllm_gen_batch_decode_with_kv_cache:
        return "the drafter does not decode with trtllm-gen"
    if query.dtype != torch.bfloat16 or not isinstance(pools, (list, tuple)) or len(pools) != 5:
        return "the drafter needs a BF16 query and five layer pools"
    if (table.ndim, lengths.ndim) != (2, 1) or any(
        t.device != query.device or t.dtype != torch.int32 or not t.is_contiguous()
        for t in (table, lengths)
    ):
        return "the page table and lengths must be contiguous int32 on the query's device"
    # Pool views may have different page counts and base pointers. The subpage strides must match.
    layouts = set()
    for pool in pools:
        if pool.shape[1:] != (2, pools[0].shape[2], 32, 128) or not pool.is_contiguous():
            return "each layer pool must be a contiguous [pages, 2, heads, 32, 128] view"
        try:
            layouts.add(_gqa_pool_layout(query, pool)[1:])
        except ValueError as error:
            return str(error)
    return None if len(layouts) == 1 else "the layer pools have different page layouts"


class ErgoDraftDecodeTable(OpWrapper):
    """The K/V page table that each native GQA decode layer of the drafter would expand from the
    shared ``table``, made once per step; ``table`` itself for a batch the layers do not share."""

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
        )
        from tensorrt_llm._torch.attention.backends.fmha.utils import pdl_wait_barrier

        batch = lengths.numel()
        if (
            _kv_heads(query, batch) != pools[0].shape[2]
            or table.shape[0] != batch
            or not table.shape[1]
        ):
            return table
        keys, values = pools[0][:, 0], pools[0][:, 1]
        sub = keys[0].numel()
        offset = (values.data_ptr() - keys.data_ptr()) // keys.element_size() // sub
        expanded = _expand_shared_gqa_block_table(table, keys.stride(0) // sub, offset)
        pdl_wait_barrier(expanded)
        return expanded

    def is_valid(
        self,
        ops: DFlashTrtllmGenOps,
        query: torch.Tensor,
        pools: list[torch.Tensor] | tuple[torch.Tensor, ...],
        table: torch.Tensor,
        lengths: torch.Tensor,
    ) -> None:
        error = _shared_layout_error(ops, query, pools, table, lengths)
        assert error is None, error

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


class DraftDecodeTable:
    """The drafter's decode-table hook: checks its ops and pools once per pool binding, then runs
    `ergo_draft_decode_table`, or returns ``table`` for a binding that failed the check."""

    def __init__(self) -> None:
        self._binding: weakref.ref[torch.Tensor] | None = None
        self._shared = False

    def __call__(
        self,
        ops: DFlashTrtllmGenOps,
        query: torch.Tensor,
        pools: list[torch.Tensor] | tuple[torch.Tensor, ...],
        table: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        # The drafter rebinds its pools (a private arena or the manager's layer views) per manager.
        binding = pools[0] if isinstance(pools, (list, tuple)) and pools else pools
        if self._binding is None or self._binding() is not binding:
            error = _shared_layout_error(ops, query, pools, table, lengths)
            self._binding, self._shared = weakref.ref(binding), error is None
            logger.info(
                "Draft layers share one expanded page table per step"
                if self._shared
                else f"Draft layers expand their own page tables: {error}"
            )
        return ergo_draft_decode_table(ops, query, pools, table, lengths) if self._shared else table
