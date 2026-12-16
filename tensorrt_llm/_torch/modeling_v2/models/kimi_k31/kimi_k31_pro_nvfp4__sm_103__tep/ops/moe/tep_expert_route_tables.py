# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One EP rank's top-16 row and tile maps for SM103 NVFP4 TEP decode and verification."""

from __future__ import annotations

from typing import Set, Tuple

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.decode_front import prerouted_table_sizes

from ....ops.moe.rubin_moe_sort import rubin_moe_sort

#: Kimi K3.1 global expert count and top-k per token.
NUM_EXPERTS = 896
TOP_K = 16
#: Single-CTA decode/verify row cap served by ``runner_sort``.
MAX_ROUTE_TABLE_ROWS = 256
#: Local expert counts across EP = 8, 4, 2, 1.
SUPPORTED_LOCAL_EXPERTS = (112, 224, 448, 896)
#: Valid TRTLLM-Gen NVFP4 runner token tile sizes.
SUPPORTED_TILES = (8, 16, 32, 64, 128, 256)

# Certified (rows, local_experts) -> runner tile sizes across EP = 1, 2, 4, 8.
ROUTE_TILES = {
    (8, 112): (8,),
    (8, 224): (8,),
    (8, 448): (8,),
    (8, 896): (8,),
    (12, 448): (8,),
    (16, 224): (8, 16),
    (16, 896): (8, 16),
    (32, 448): (8, 16),
    (32, 896): (8, 16),
    (48, 448): (8, 16),
    (64, 896): (8, 16, 32),
}

_COMPILED_SORT_KEYS: Set[Tuple[int, int, int, int, bool]] = set()


def supports_route_tables(rows: int, local_experts: int, tile: int) -> bool:
    """Whether ``tep_expert_route_tables`` serves ``(rows, local_experts, tile)``."""
    return (
        1 <= rows <= MAX_ROUTE_TABLE_ROWS
        and local_experts in SUPPORTED_LOCAL_EXPERTS
        and tile in SUPPORTED_TILES
    )


def _sort_cache_key(rows: int, local_experts: int, tile: int) -> Tuple[int, int, int, int, bool]:
    from ....kernels.moe.runner_sort import plan

    ctas, words, lcap, _, stage = plan(rows, local_experts, tile)
    fast = ctas == 1 and stage > 0 and tile >= 8
    return (ctas, words, lcap, stage, fast)


def is_route_tables_compiled(rows: int, local_experts: int, tile: int) -> bool:
    """Whether the CuTe DSL ``runner_sort`` variant for ``(rows, local_experts, tile)`` is compiled."""
    if not IS_CUTLASS_DSL_AVAILABLE or not supports_route_tables(rows, local_experts, tile):
        return False
    return _sort_cache_key(rows, local_experts, tile) in _COMPILED_SORT_KEYS


class TepExpertRouteTables(OpWrapper):
    """Build flat int32 pre-routed tables for ``fp4_block_scale_moe_runner`` on SM103 TEP."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = tuple(
        Cell(
            why=f"{rows} verification rows on expert rank {offset // local_experts}, tile {tile}",
            spec=dict(rows=rows, offset=offset, local_experts=local_experts, tile=tile),
        )
        for (rows, local_experts), tiles in ROUTE_TILES.items()
        for tile in tiles
        for offset in range(0, NUM_EXPERTS, local_experts)
    )
    note = "The runner reads tile maps through the tile count and token rows through the padded row count."

    def __call__(
        self, ids: torch.Tensor, offset: int, local_experts: int, tile: int
    ) -> torch.Tensor:
        from ....kernels.moe.runner_sort import run_runner_sort

        rows = ids.shape[0]
        sizes = prerouted_table_sizes(rows, TOP_K, local_experts, tile)
        flat = torch.empty(sum(sizes), dtype=torch.int32, device=ids.device)
        positions, tokens, experts, limits, count, padded = flat.split(sizes)
        run_runner_sort(
            ids, offset, local_experts, tile, positions, tokens, padded, experts, limits, count
        )
        _COMPILED_SORT_KEYS.add(_sort_cache_key(rows, local_experts, tile))
        return flat

    def reference(
        self, ids: torch.Tensor, offset: int, local_experts: int, tile: int
    ) -> torch.Tensor:
        """Pack the stable expert ordering into the NVFP4 runner's flat table layout."""
        experts, limits, positions, expanded, padded, count = rubin_moe_sort.reference(
            ids, None, NUM_EXPERTS, TOP_K, offset, local_experts, tile
        )
        tokens = expanded // TOP_K
        slack = tokens.new_full((tile,), -1)
        return torch.cat((positions.flatten(), tokens, slack, experts, limits, count, padded))

    def is_valid(self, ids: torch.Tensor, offset: int, local_experts: int, tile: int) -> None:
        assert ids.dim() == 2 and ids.shape[1] == TOP_K and ids.dtype == torch.int32
        assert ids.is_contiguous() and ids.data_ptr() % 16 == 0
        assert supports_route_tables(ids.shape[0], local_experts, tile)
        assert offset in range(0, NUM_EXPERTS, local_experts)
        # One expert bitmap bit encodes each token's unique top-k selection.
        assert not (ids.sort(dim=-1).values.diff(dim=-1) == 0).any()


tep_expert_route_tables = TepExpertRouteTables()

__all__ = [
    "MAX_ROUTE_TABLE_ROWS",
    "NUM_EXPERTS",
    "ROUTE_TILES",
    "SUPPORTED_LOCAL_EXPERTS",
    "SUPPORTED_TILES",
    "TOP_K",
    "TepExpertRouteTables",
    "is_route_tables_compiled",
    "supports_route_tables",
    "tep_expert_route_tables",
]
