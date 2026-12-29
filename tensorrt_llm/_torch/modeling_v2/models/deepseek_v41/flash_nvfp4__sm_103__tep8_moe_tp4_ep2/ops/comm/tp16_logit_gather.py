# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TP16 low-latency head's logit gather: every rank's BF16 vocabulary shard of the five- or six-row DSpark head,
gathered over a multicast buffer on SM103 (`kernels/tp16_logit_gather.py`)."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.tp16_logit_gather import VOCAB, WIDTH, logical_shard


class Tp16LogitGatherOp(OpWrapper):
    """`(gather, shard)` -> the `[rows, 129280]` BF16 logits: each TP16 rank's `[rows, 8080]` shard at its vocabulary
    shard (`logical_shard`), by the rank's gather (`prepare_tp16_logit_gather`, made at load)."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="TP16 low-latency DSpark verification head: six rows, the token and its five drafts",
            spec=dict(world=16, rows=6),
        ),
        Cell(
            why="TP16 low-latency DSpark draft head: five rows",
            spec=dict(world=16, rows=5),
        ),
    )
    note = """
    A collective: every rank of the group issues the same calls in the same order; the two shapes keep their own slots
    and counters. The gather rejects any other shard shape, dtype or alignment. It moves bits: the test compares bit
    for bit, eager and in CUDA-graph replays. The reference needs the other ranks' shards; the test attaches them as
    `gather.reference_inputs` (rank order). A gather with row flags (`Tp16LogitGather.enable_row_flags`) also ORs
    the ranks' flags on each six-row call; the low-latency decode's non-finite flag test covers that end to end.
    """

    def __call__(self, gather, shard: torch.Tensor) -> torch.Tensor:
        return gather.gather(shard)

    def reference(self, gather, shard: torch.Tensor) -> torch.Tensor:
        """`gather.reference_inputs` (every rank's shard, rank order) placed at their vocabulary shards."""
        out = shard.new_empty((shard.shape[0], VOCAB))
        for rank, part in enumerate(gather.reference_inputs):
            first = logical_shard(rank) * WIDTH
            out[:, first : first + WIDTH] = part
        return out


tp16_logit_gather = Tp16LogitGatherOp()
