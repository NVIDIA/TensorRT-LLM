# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 decode MoE routing plan (``kernels/moe/routing.py``): received top-16 ids -> the expert-path tile maps."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.moe import routing as _routing
from ...kernels.moe.plan import TOP_K, RoutingPlan

#: Local experts per rank at EP16 (896 / 16).
LOCAL_EXPERTS = 56


def _cell(rows: int, tile_n: int, why: str, unused: int = 0) -> Cell:
    return Cell(why=why, spec=dict(rows=rows, tile_n=tile_n, local=LOCAL_EXPERTS, unused=unused))


class K3MoeRoutingPlan(OpWrapper):
    """Fill ``plan`` from ``topk_ids`` int32 ``[R, 16]`` (global expert ids, -1 on unused receive slots): the (row, k)
    pairs whose expert is in ``[local_expert_offset, local_expert_offset + num_local)``, grouped by local expert in
    ascending expanded index ``row * 16 + k``, each expert padded to ``plan.tile_n`` rows. Returns ``plan``.

    Written: ``expert_counts``, ``expert_offsets``, ``expanded_idx_to_permuted_idx[:R * 16]``,
    ``permuted_idx_to_expanded_idx[:total]`` (-1 on padding slots), the tile maps below ``num_non_exiting_tiles``,
    ``num_non_exiting_tiles`` and ``total_num_padded_tokens``; later entries keep their old values."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        _cell(16, 8, "DEP16, one token per rank: one CTA, tile 8"),
        _cell(256, 8, "DEP16, 16 tokens per rank: one CTA"),
        _cell(512, 8, "DEP16, 32 tokens per rank: the last R of tile 8, a 4-CTA cluster"),
        _cell(1024, 16, "DEP16, 64 tokens per rank: tile 16, an 8-CTA cluster"),
        _cell(2048, 32, "DEP16, 128 tokens per rank (MAX_TOKENS_PER_RANK): tile 32"),
        _cell(256, 8, "unused receive slots (expert id -1) between valid rows", unused=5),
    )
    note = """
    No atomics: the plan is the same on every call for the same ids. One launch, no host synchronization; with PDL
    it waits for the producer of `topk_ids` and releases dependents at entry (a dependent that reads the plan still
    waits for this grid).
    """

    def __call__(
        self,
        topk_ids: torch.Tensor,
        local_expert_offset: int,
        num_local: int,
        plan: RoutingPlan,
        enable_pdl: bool = True,
    ) -> RoutingPlan:
        _routing.run(topk_ids, local_expert_offset, num_local, plan, enable_pdl=enable_pdl)
        return plan

    def reference(
        self,
        topk_ids: torch.Tensor,
        local_expert_offset: int,
        num_local: int,
        plan: RoutingPlan,
        enable_pdl: bool = True,
    ) -> dict:
        """The written entries by name (each the prefix the kernel writes), from a stable counting sort."""
        dev = topk_ids.device
        rows = topk_ids.shape[0]
        tile = plan.tile_n
        local = topk_ids.reshape(-1).long() - local_expert_offset
        is_local = (local >= 0) & (local < num_local)
        counts = torch.bincount(local[is_local], minlength=num_local)
        padded = (counts + tile - 1) // tile * tile
        offsets = torch.zeros(num_local + 1, dtype=torch.long, device=dev)
        offsets[1:] = torch.cumsum(padded, 0)
        total = int(offsets[-1])
        expanded = torch.arange(rows * TOP_K, device=dev)[is_local]
        expert = local[is_local]
        order = torch.sort(expert, stable=True).indices
        expanded, expert = expanded[order], expert[order]
        rank = torch.arange(expert.numel(), device=dev) - (torch.cumsum(counts, 0) - counts)[expert]
        permuted = offsets[expert] + rank
        p2e = torch.full((total,), -1, dtype=torch.long, device=dev)
        p2e[permuted] = expanded
        e2p = torch.full((rows * TOP_K,), -1, dtype=torch.long, device=dev)
        e2p[expanded] = permuted
        tiles = padded // tile
        num_tiles = int(tiles.sum())
        tile_expert = torch.repeat_interleave(torch.arange(num_local, device=dev), tiles)
        tile_idx = torch.arange(num_tiles, device=dev)
        mn_limit = torch.minimum((tile_idx + 1) * tile, offsets[tile_expert] + counts[tile_expert])
        i32 = torch.int32
        return {
            "expert_counts": counts.to(i32),
            "expert_offsets": offsets.to(i32),
            "permuted_idx_to_expanded_idx": p2e.to(i32),
            "expanded_idx_to_permuted_idx": e2p.to(i32),
            "tile_idx_to_expert_idx": tile_expert.to(i32),
            "tile_idx_to_mn_limit": mn_limit.to(i32),
            "num_non_exiting_tiles": torch.tensor([num_tiles], dtype=i32, device=dev),
            "total_num_padded_tokens": torch.tensor([total], dtype=i32, device=dev),
        }


k3_moe_routing_plan = K3MoeRoutingPlan()
