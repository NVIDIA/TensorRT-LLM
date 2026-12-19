# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operands of the Kimi K3 decode MoE expert path: the routing plan and the expert weights the routing, FC1, FC2 and
finalize kernels read.

Per call, on one rank, with R = ep_size * max_tokens_per_rank received rows:

  inputs      x [R, 3584] e4m3, x_sf [R, 112] UE8M0 (linear), topk_ids [R, 16] int32 global ids (-1 on unused
              receive slots), topk_w [R, 16] bf16
  routing     RoutingPlan of the (row, k) pairs whose expert is local, grouped by local expert in ascending expanded
              index (row * 16 + k), each expert padded to ``tile_n`` rows
  FC1         act [P, 3072] e4m3 + act_sf [P, 96] UE8M0 (linear), in permuted-row order
  FC2         y [P, 3584] bf16, in permuted-row order
  finalize    out[r] = bf16(sum over k = 0..15 in order, fp32, of topk_w[r, k] * y[e2p[r * 16 + k]]) for every r < R
              (zero when no k is local), written into the combine payload buffer
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

HIDDEN = 3584
INTER = 3072
TOP_K = 16
NUM_EXPERTS = 896
SF_VEC = 32


@dataclass(frozen=True)
class ExpertWeights:
    """This rank's experts [local_expert_offset, local_expert_offset + num_local) in the TRTLLM-Gen layout:
    w3_w1_weight uint8 [E, 6144, 1792] (rows [up; gate] interleaved per row pair, then shuffled in 128-row epilogue
    tiles), w3_w1_weight_scale uint8 [E, 6144, 112] (same row order, 128x4 SF-atom interleaved), w2_weight uint8
    [E, 3584, 1536], w2_weight_scale uint8 [E, 3584, 96]. SiTU-GLU: gate_cap * tanh(g / gate_cap) * sigmoid(g) *
    linear_cap * tanh(u / linear_cap)."""

    w3_w1_weight: torch.Tensor
    w3_w1_weight_scale: torch.Tensor
    w2_weight: torch.Tensor
    w2_weight_scale: torch.Tensor
    local_expert_offset: int
    num_local: int
    gate_cap: float
    linear_cap: float


@dataclass
class RoutingPlan:
    """Routing output, sized for ``max_rows`` received rows (``trtllm::moe_sort`` names and meanings). Each local
    (row, k) pair appears exactly once; FC1 / FC2 / finalize results do not depend on the order within an expert.
    Kernels read only the tile maps, the two index maps and the two counters; padding slots of
    ``permuted_idx_to_expanded_idx`` are guarded by ``tile_idx_to_mn_limit``, and slots past
    ``total_num_padded_tokens`` and tiles past ``num_non_exiting_tiles`` are not read.

    expert_counts                 int32 [E]          local (row, k) pairs per local expert
    expert_offsets                int32 [E + 1]      first permuted row of each expert (multiples of tile_n)
    permuted_idx_to_expanded_idx  int32 [P]          expanded index row * 16 + k
    expanded_idx_to_permuted_idx  int32 [rows * 16]  -1 where the expert is not local or the row is unused
    tile_idx_to_expert_idx        int32 [T]          local expert of each tile_n-row tile, tiles in expert order
    tile_idx_to_mn_limit          int32 [T]          min((t + 1) * tile_n, expert_offsets[e] + expert_counts[e])
    num_non_exiting_tiles         int32 [1]
    total_num_padded_tokens       int32 [1]          expert_offsets[E]
    """

    tile_n: int
    max_rows: int
    expert_counts: torch.Tensor
    expert_offsets: torch.Tensor
    permuted_idx_to_expanded_idx: torch.Tensor
    expanded_idx_to_permuted_idx: torch.Tensor
    tile_idx_to_expert_idx: torch.Tensor
    tile_idx_to_mn_limit: torch.Tensor
    num_non_exiting_tiles: torch.Tensor
    total_num_padded_tokens: torch.Tensor

    @classmethod
    def empty(
        cls, device: torch.device, max_rows: int, num_local: int, tile_n: int
    ) -> "RoutingPlan":
        """A plan for up to ``max_rows`` received rows over ``num_local`` experts."""
        p = max_permuted(max_rows, num_local, tile_n)
        t = p // tile_n
        kw = dict(dtype=torch.int32, device=device)
        return cls(
            tile_n,
            max_rows,
            torch.zeros(num_local, **kw),
            torch.zeros(num_local + 1, **kw),
            torch.full((p,), -1, **kw),
            torch.full((max_rows * TOP_K,), -1, **kw),
            torch.zeros(t, **kw),
            torch.zeros(t, **kw),
            torch.zeros(1, **kw),
            torch.zeros(1, **kw),
        )


def max_permuted(max_rows: int, num_local: int, tile_n: int) -> int:
    # Each row has at most min(16, E) local experts; each expert adds at most tile_n - 1 padding rows.
    return max_rows * min(TOP_K, num_local) + num_local * (tile_n - 1)


def _tile_bounds(num_experts: int) -> tuple:
    # The tile follows the mean rows per expert, R * TOP_K / num_experts: R <= 512 / 1024 at 896 experts.
    return 512 * num_experts // NUM_EXPERTS, 1024 * num_experts // NUM_EXPERTS


def bucket_rows(rows: int, num_experts: int, max_rows: int) -> int:
    """The largest R up to ``max_rows`` that ``tile_n_for`` maps to the same tile_n as ``rows``."""
    r8, r16 = _tile_bounds(num_experts)
    return max(rows, min(r8 if rows <= r8 else r16 if rows <= r16 else max_rows, max_rows))


def tile_n_for(rows: int, num_experts: int = NUM_EXPERTS) -> int:
    """Token rows per FC tile (the N of the swap-AB MMA) for R received rows routed over ``num_experts``."""
    r8, r16 = _tile_bounds(num_experts)
    return 8 if rows <= r8 else 16 if rows <= r16 else 32
