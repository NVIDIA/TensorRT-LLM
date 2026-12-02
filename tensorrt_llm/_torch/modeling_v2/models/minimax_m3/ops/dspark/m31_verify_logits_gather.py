# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""N3 P (P-gid + P-cat): the DSpark verify rows' target logits gathered over the TP group, on the MiniMax-M3.1-Flash
tp2 and tp4 ModelCores.

The logits processor's head is the column-parallel BF16 GEMM, an all-gather along the vocab (NCCL along dim 0, then a
concat) and ``.float()``. Here the same NCCL all-gather runs along dim 0 and one strided copy writes the rank-major
shards into the fp32 output: no concat, the same bytes, an exact widening.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.distributed import allgather
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.mapping import Mapping

_VOCAB = 200064  # MiniMax-M3.1-Flash


class M31VerifyLogitsGather(OpWrapper):
    """``shard`` [rows, vocab / tp] BF16, this rank's columns of the head's output -> [rows, vocab] fp32, the shards in
    rank order along the vocab (``torch.cat(shards, -1).float()``): the NCCL all-gather and one strided copy."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = tuple(
        Cell(
            why=f"world {world}, {m} verify rows ({m // 8} K7 requests)",
            spec=dict(world=world, m=m, vocab_shard=_VOCAB // world),
        )
        for world in (2, 4)
        for m in (8, 32, 128, 512)
    )

    note = """
    No floating point arithmetic: a gather and an exact bf16 -> fp32 widening, so the op equals `reference` bit for
    bit.
    """

    def __call__(self, shard: torch.Tensor, mapping: Mapping) -> torch.Tensor:
        tp = mapping.tp_size
        rows, vocab_shard = shard.shape
        gathered = allgather(shard, mapping, dim=0)
        out = torch.empty((rows, tp * vocab_shard), dtype=torch.float32, device=shard.device)
        out.view(rows, tp, vocab_shard).copy_(gathered.view(tp, rows, vocab_shard).transpose(0, 1))
        return out

    def reference(self, shards, mapping: Mapping = None) -> torch.Tensor:
        """``shards``: every rank's ``shard`` in rank order (a collective's reference takes the group's inputs)."""
        return torch.cat([s.float() for s in shards], dim=-1)

    def is_valid(self, shard: torch.Tensor, mapping: Mapping) -> None:
        # The gathered buffer is read as [tp, rows, vocab / tp]: a strided shard would gather other bytes.
        assert shard.dim() == 2 and shard.is_contiguous(), (
            "shard must be a contiguous [rows, vocab / tp]"
        )


m31_verify_logits_gather = M31VerifyLogitsGather()
